# Copyright (c) 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from math import prod
from typing import Any

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice

from nncf.torch.quantization.quantize_functions import ApplyCompressedZeroMask
from nncf.torch.quantization.quantize_functions import _symmetric_lora_update


@triton.jit
def _quantize(values, scale, LEVEL_LOW: tl.constexpr, LEVEL_HIGH: tl.constexpr, LEVELS: tl.constexpr):
    input_low = tl.where(scale > 0, -scale, tl.div_rn(-scale, LEVEL_LOW) * LEVEL_HIGH)
    input_range = tl.abs((2 + 1 / LEVEL_LOW) * scale)
    multiplier = tl.div_rn(LEVELS - 1, input_range)
    clipped = tl.minimum(tl.maximum(values, input_low), input_low + input_range)
    zero_point = libdevice.nearbyint(-input_low * multiplier)
    output = libdevice.nearbyint((clipped - input_low) * multiplier - zero_point)
    return tl.div_rn(output, multiplier), input_low, input_range


@triton.jit
def _forward_kernel(
    weight,
    delta,
    scale,
    adapted,
    output,
    bitmap,
    HAS_BITMAP: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    LEVEL_LOW: tl.constexpr,
    LEVEL_HIGH: tl.constexpr,
    LEVELS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    groups = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offsets = groups[:, None] * GROUP_SIZE + columns[None, :]
    mask = (groups[:, None] < NUM_GROUPS) & (columns[None, :] < GROUP_SIZE)
    original = tl.load(weight + offsets, mask, other=0).to(tl.float32)
    update = tl.load(delta + offsets, mask, other=0).to(tl.float32)
    values = (original + update).to(weight.dtype.element_ty).to(tl.float32)
    if HAS_BITMAP:
        bits = tl.load(bitmap + offsets // 8, mask, other=0)
        values = tl.where(((bits >> (offsets % 8)) & 1) != 0, 0.0, values)
    scales = tl.load(scale + groups, groups < NUM_GROUPS, other=1)[:, None]
    result, _, _ = _quantize(values, scales, LEVEL_LOW, LEVEL_HIGH, LEVELS)
    tl.store(adapted + offsets, values, mask)
    tl.store(output + offsets, result, mask)


@triton.jit
def _backward_kernel(
    grad_output,
    adapted,
    scale,
    grad_input,
    partial_scale,
    bitmap,
    HAS_BITMAP: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    CHUNKS: tl.constexpr,
    LEVEL_LOW: tl.constexpr,
    LEVEL_HIGH: tl.constexpr,
    LEVELS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    groups = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offsets = groups[:, None] * GROUP_SIZE + columns[None, :]
    mask = (groups[:, None] < NUM_GROUPS) & (columns[None, :] < GROUP_SIZE)
    values = tl.load(adapted + offsets, mask, other=0).to(tl.float32)
    gradient = tl.load(grad_output + offsets, mask, other=0).to(tl.float32)
    if HAS_BITMAP:
        bits = tl.load(bitmap + offsets // 8, mask, other=0)
        gradient = tl.where(((bits >> (offsets % 8)) & 1) != 0, 0.0, gradient)
    scales = tl.load(scale + groups, groups < NUM_GROUPS, other=1)[:, None]
    output, input_low, input_range = _quantize(values, scales, LEVEL_LOW, LEVEL_HIGH, LEVELS)
    above = values > input_low + input_range
    below = values < input_low
    inside = (~above) & (~below)
    scale_derivative = tl.div_rn(output - tl.where(inside, values, 0), scales)
    scale_gradient = gradient * scale_derivative
    scale_gradient = tl.sum(tl.where(mask, scale_gradient, 0), axis=1)
    tl.store(grad_input + offsets, gradient * inside, mask)
    tl.store(partial_scale + groups * CHUNKS + tl.program_id(1), scale_gradient, groups < NUM_GROUPS)


class _SymmetricLoraTriton(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        weight: torch.Tensor,
        delta: torch.Tensor,
        scale: torch.Tensor,
        group_size: int,
        level_low: int,
        level_high: int,
        levels: int,
        bitmap: torch.Tensor | None,
    ) -> torch.Tensor:
        num_groups = weight.numel() // group_size
        block = min(1024, triton.next_power_of_2(group_size))
        rows = min(8, 1024 // block)
        chunks = triton.cdiv(group_size, block)
        output = torch.empty_like(weight)
        adapted = torch.empty_like(weight)
        with torch.cuda.device(weight.device):
            _forward_kernel[(triton.cdiv(num_groups, rows), chunks)](
                weight,
                delta,
                scale,
                adapted,
                output,
                bitmap if bitmap is not None else scale,
                bitmap is not None,
                group_size,
                num_groups,
                level_low,
                level_high,
                levels,
                rows,
                block,
                enable_fp_fusion=False,
            )
        ctx.save_for_backward(adapted, scale, bitmap)
        ctx.kernel_args = (group_size, num_groups, chunks, level_low, level_high, levels, rows, block)
        ctx.delta_dtype = delta.dtype
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        adapted, scale, bitmap = ctx.saved_tensors
        group_size, num_groups, chunks, level_low, level_high, levels, rows, block = ctx.kernel_args
        grad_input = torch.empty_like(adapted)
        partial_scale = torch.empty((num_groups, chunks), device=scale.device, dtype=torch.float32)
        with torch.cuda.device(adapted.device):
            _backward_kernel[(triton.cdiv(num_groups, rows), chunks)](
                grad_output.contiguous(),
                adapted,
                scale,
                grad_input,
                partial_scale,
                bitmap if bitmap is not None else scale,
                bitmap is not None,
                group_size,
                num_groups,
                chunks,
                level_low,
                level_high,
                levels,
                rows,
                block,
                enable_fp_fusion=False,
            )
        grad_scale = (partial_scale.sum(dim=1) if chunks > 1 else partial_scale).reshape(scale.shape)
        return grad_input, grad_input.to(ctx.delta_dtype), grad_scale, None, None, None, None, None


def symmetric_quantize_lora_triton(
    weight: torch.Tensor,
    input_shape: tuple[int, ...],
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: torch.Tensor,
    level_low: int,
    level_high: int,
    levels: int,
    eps: float,
    multiplicative: bool = False,
    keep_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply fused symmetric LoRA fake quantization with the reference straight-through gradient."""
    tensors = (weight, lora_a, lora_b, scale)
    if any(not tensor.is_cuda or tensor.device != weight.device for tensor in tensors):
        msg = "Triton LoRA quantization requires all tensors on the same CUDA device."
        raise RuntimeError(msg)
    supported_dtypes = (torch.float32, torch.float16, torch.bfloat16)
    if scale.dtype != torch.float32 or any(tensor.dtype not in supported_dtypes for tensor in tensors[:3]):
        msg = "Triton LoRA quantization requires FP32 scales and FP32, FP16, or BF16 weights and adapters."
        raise RuntimeError(msg)
    if level_low >= 0 or level_high <= 0 or weight.numel() == 0:
        msg = "Triton LoRA quantization requires signed quantization levels and nonempty weights."
        raise RuntimeError(msg)
    if prod(input_shape) != weight.numel() or any(size <= 0 for size in input_shape):
        msg = "Triton LoRA quantization requires a positive quantization shape matching the number of weights."
        raise RuntimeError(msg)
    if scale.numel() == 1:
        group_size = weight.numel()
    elif tuple(scale.shape) == (*input_shape[:-1], 1):
        group_size = input_shape[-1]
    else:
        msg = "Triton LoRA quantization requires per-tensor scales or contiguous last-axis quantization groups."
        raise RuntimeError(msg)
    scale_safe = torch.where(torch.abs(scale) < eps, eps, scale)
    delta = _symmetric_lora_update(weight, lora_a, lora_b, multiplicative)
    if delta.shape != weight.shape:
        msg = "Triton LoRA quantization requires the adapter product to have the same shape as the weights."
        raise RuntimeError(msg)
    if keep_mask is not None and keep_mask.dtype == torch.int32:
        if keep_mask.numel():
            weight = ApplyCompressedZeroMask.apply(weight, keep_mask)
            delta = ApplyCompressedZeroMask.apply(delta, keep_mask)
        keep_mask = None
    return _SymmetricLoraTriton.apply(
        weight.contiguous(), delta.contiguous(), scale_safe.contiguous(), group_size, level_low, level_high, levels,
        keep_mask,
    )
