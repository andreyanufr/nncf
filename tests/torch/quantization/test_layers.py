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

import importlib

import pytest
import torch

from nncf.common.quantization.structs import QuantizationScheme as QuantizationMode
from nncf.errors import ValidationError
from nncf.torch.function_hook.wrapper import register_pre_function_hook
from nncf.torch.function_hook.wrapper import wrap_model
from nncf.torch.quantization.layers import QUANTIZATION_MODULES
from nncf.torch.quantization.layers import PTLoraNLSSpec
from nncf.torch.quantization.layers import PTLoraSpec
from nncf.torch.quantization.layers import PTQuantizerSpec
from nncf.torch.quantization.layers import SymmetricLoraQuantizer
from nncf.torch.quantization.quantize_functions import _triton_symmetric_quantize_lora
from nncf.torch.quantization.quantize_functions import compress_zero_mask
from nncf.torch.quantization.quantize_functions import symmetric_quantize_lora


@pytest.mark.parametrize("registred", list(QUANTIZATION_MODULES.registry_dict.items()))
def test_quantizer_layers_accepts_return_type(registred):
    mode, quantizer_cls = registred

    actual_input = torch.range(0, 10)
    input_ = torch.return_types.max((actual_input, actual_input))

    quantizer_spec = PTQuantizerSpec(
        num_bits=8,
        mode=mode,
        signedness_to_force=True,
        narrow_range=True,
        half_range=True,
        scale_shape=(1,),
        logarithm_scale=False,
    )
    if mode not in [QuantizationMode.ASYMMETRIC, QuantizationMode.SYMMETRIC]:
        shape = actual_input.unsqueeze(dim=0).shape
        lora_spec = PTLoraSpec(0, shape, shape)
        if mode in [QuantizationMode.ASYMMETRIC_LORA_NLS, QuantizationMode.SYMMETRIC_LORA_NLS]:
            lora_spec = PTLoraNLSSpec(0, 0, shape, shape)
        quantizer = quantizer_cls(quantizer_spec, lora_spec)
    else:
        quantizer = quantizer_cls(quantizer_spec)

    visited = False

    def check_types(fn):
        def wrapped(x: torch.Tensor):
            assert isinstance(x, torch.Tensor)
            nonlocal visited
            visited = True
            return fn(x)

        return wrapped

    quantizer._forward_impl = check_types(quantizer._forward_impl)
    quantizer(input_)
    assert visited


@pytest.mark.parametrize(
    "memory_efficient,triton_enabled",
    [
        (True, False),
        pytest.param(False, True, marks=pytest.mark.cuda),
        pytest.param(True, True, marks=pytest.mark.cuda),
    ],
)
@pytest.mark.parametrize(
    "weight_shape,scale_shape,dtype,num_bits,scales_only,autocast",
    [
        ((4, 8), (4, 2, 1), torch.float32, 3, False, False),
        ((4, 8), (4, 2, 1), torch.bfloat16, 2, False, False),
        ((4, 8), (4, 2, 1), torch.float16, 4, False, False),
        ((2, 4, 8), (2, 4, 2, 1), torch.bfloat16, 3, False, False),
        ((4, 8), (1,), torch.float32, 3, False, False),
        ((4, 8), (4, 1), torch.bfloat16, 3, True, False),
        ((4, 8), (4, 2, 1), torch.float16, 3, False, True),
        ((4, 2056), (1,), torch.float32, 3, False, False),
    ],
)
def test_symmetric_lora_optimizations(
    monkeypatch: pytest.MonkeyPatch,
    memory_efficient: bool,
    triton_enabled: bool,
    weight_shape: tuple[int, ...],
    scale_shape: tuple[int, ...],
    dtype: torch.dtype,
    num_bits: int,
    scales_only: bool,
    autocast: bool,
) -> None:
    if triton_enabled and not torch.cuda.is_available():
        pytest.skip("CUDA is required for Triton LoRA quantization")
    device = "cuda" if triton_enabled else "cpu"
    torch.manual_seed(42)
    monkeypatch.setenv("NNCF_SYMMETRIC_LORA_MEMORY_EFFICIENT", "0")
    monkeypatch.setenv("NNCF_SYMMETRIC_LORA_TRITON", "0")
    input_shape = weight_shape if scale_shape == (1,) else (*scale_shape[:-1], weight_shape[-1] // scale_shape[-2])
    if scale_shape == (*weight_shape[:-1], 1):
        input_shape = weight_shape
    qspec = PTQuantizerSpec(num_bits, QuantizationMode.SYMMETRIC_LORA, True, False, False, scale_shape, False)
    quantizer = SymmetricLoraQuantizer(qspec, PTLoraSpec(2, weight_shape, input_shape)).to(device)
    quantizer.lora_A.requires_grad_(not scales_only)
    quantizer.lora_B.requires_grad_(not scales_only)
    with torch.no_grad():
        quantizer.lora_A.normal_()
        quantizer.lora_B.normal_()
        quantizer.scale.uniform_(-2, 2)
    inputs = torch.randn(weight_shape, device=device, dtype=dtype, requires_grad=not scales_only)
    grad_output = torch.randn_like(inputs)
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=autocast):
        expected = quantizer(inputs)
    expected.backward(grad_output)
    tensors = (inputs, *quantizer.get_trainable_params().values())
    expected_grads = [tensor.grad.clone() if tensor.grad is not None else None for tensor in tensors]
    quantizer.zero_grad(set_to_none=True)
    inputs.grad = None
    monkeypatch.setenv("NNCF_SYMMETRIC_LORA_MEMORY_EFFICIENT", str(int(memory_efficient)))
    monkeypatch.setenv("NNCF_SYMMETRIC_LORA_TRITON", str(int(triton_enabled)))
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=autocast):
        actual = quantizer(inputs)
    actual.backward(grad_output)
    torch.testing.assert_close(actual, expected)
    for tensor, expected_grad in zip(tensors, expected_grads):
        torch.testing.assert_close(tensor.grad, expected_grad)


@pytest.mark.parametrize("triton_enabled", [False, pytest.param(True, marks=pytest.mark.cuda)])
def test_symmetric_lora_signed_scale_gradient(monkeypatch: pytest.MonkeyPatch, triton_enabled: bool) -> None:
    if triton_enabled and not torch.cuda.is_available():
        pytest.skip("CUDA is required for Triton LoRA quantization")
    monkeypatch.setenv("NNCF_SYMMETRIC_LORA_TRITON", str(int(triton_enabled)))
    device = "cuda" if triton_enabled else "cpu"
    weight = torch.tensor([[-4.0, 0.375, 4.0]] * 2, device=device, requires_grad=True)
    scale = torch.tensor([[2.0], [-2.0]], device=device, requires_grad=True)
    output = symmetric_quantize_lora(
        weight, weight.shape, torch.ones_like(weight[:1]), torch.zeros_like(scale), scale, -4, 3, 8, 1e-16
    )
    output.backward(torch.tensor([[1.0, 2.0, 4.0]] * 2, device=device))
    torch.testing.assert_close(scale.grad, torch.tensor([[2.125], [-3.375]], device=device))
    torch.testing.assert_close(weight.grad, torch.tensor([[0.0, 2.0, 0.0]] * 2, device=device))


@pytest.mark.parametrize("triton_enabled", [False, pytest.param(True, marks=pytest.mark.cuda)])
def test_multiplicative_lora(monkeypatch: pytest.MonkeyPatch, triton_enabled: bool) -> None:
    if triton_enabled and not torch.cuda.is_available():
        pytest.skip("CUDA is required for Triton LoRA quantization")
    monkeypatch.setenv("NNCF_SYMMETRIC_LORA_TRITON", str(int(triton_enabled)))
    device = "cuda" if triton_enabled else "cpu"
    weight = torch.tensor([[-2.0, 0.0, 2.0]], device=device)
    qspec = PTQuantizerSpec(4, QuantizationMode.SYMMETRIC_LORA, True, False, False, (1,), False)
    quantizer = SymmetricLoraQuantizer(qspec, PTLoraSpec(1, [1, 3], [1, 3])).to(device)
    assert "multiplicative" not in quantizer.get_config()
    quantizer.enable_multiplicative_lora()
    with torch.no_grad():
        quantizer.scale.fill_(4)
        quantizer.lora_A.fill_(1)
    output = quantizer(weight)
    torch.testing.assert_close(output, weight)
    output.square().sum().backward()
    torch.testing.assert_close(quantizer.lora_B.grad, torch.full_like(quantizer.lora_B, 8))
    for logit, gain in ((100, 1.5), (-100, 0.5)):
        with torch.no_grad():
            quantizer.lora_B.fill_(logit)
        torch.testing.assert_close(quantizer(weight), weight * gain)
    restored = SymmetricLoraQuantizer.from_config(quantizer.get_config()).to(device)
    restored.load_state_dict(quantizer.state_dict())
    torch.testing.assert_close(restored(weight), quantizer(weight))


@pytest.mark.parametrize("triton_enabled", [False, pytest.param(True, marks=pytest.mark.cuda)])
def test_symmetric_lora_preserves_compressed_zeros(monkeypatch: pytest.MonkeyPatch, triton_enabled: bool) -> None:
    if triton_enabled and not torch.cuda.is_available():
        pytest.skip("CUDA is required for Triton LoRA quantization")
    monkeypatch.setenv("NNCF_SYMMETRIC_LORA_TRITON", str(int(triton_enabled)))
    device = "cuda" if triton_enabled else "cpu"
    weight = torch.tensor([[0.2, 1.0, -0.2, -1.0]], device=device)
    qspec = PTQuantizerSpec(3, QuantizationMode.SYMMETRIC_LORA, True, False, False, (1, 2, 1), False)
    quantizer = SymmetricLoraQuantizer(qspec, PTLoraSpec(1, [1, 4], [1, 2, 2]), multiplicative=False).to(device)
    with torch.no_grad():
        quantizer.scale.copy_(weight.new_tensor([[[4.0], [-4.0]]]))
        initial = quantizer(weight)
        quantizer.keep_mask = compress_zero_mask(initial)
        assert quantizer.keep_mask.nbytes == 1
        quantizer.scale.mul_(0.5)
        quantizer.lora_B.fill_(1)
    output = quantizer(weight)
    torch.testing.assert_close(output, weight.new_tensor([[0.0, 1.5, 0.0, 0.0]]))
    output[initial == 0].sum().backward()
    for adapter in quantizer.get_adapters().values():
        torch.testing.assert_close(adapter.grad, torch.zeros_like(adapter))
    restored = SymmetricLoraQuantizer.from_config(quantizer.get_config()).to(device)
    restored.load_state_dict(quantizer.state_dict())
    torch.testing.assert_close(restored(weight), output)


@pytest.mark.parametrize("spacing,expected_bytes", [(1, 126), (200, 24), (0, 0)])
def test_load_legacy_lora_keep_mask(spacing: int, expected_bytes: int) -> None:
    weight = torch.ones(1, 1003)
    keep = torch.ones_like(weight, dtype=torch.bool)
    if spacing:
        keep[:, ::spacing] = False
    spec = PTQuantizerSpec(3, QuantizationMode.SYMMETRIC_LORA, True, False, False, (1,), False)
    quantizer = SymmetricLoraQuantizer(spec, PTLoraSpec(1, weight.shape, weight.shape), False, True)
    state = quantizer.state_dict()
    state["keep_mask"] = keep
    quantizer.load_state_dict(state)
    assert quantizer.keep_mask.nbytes == expected_bytes
    with torch.no_grad():
        quantizer.scale.fill_(4)
    weight.requires_grad_()
    output = quantizer(weight)
    torch.testing.assert_close(output, weight * keep)
    output.sum().backward()
    torch.testing.assert_close(weight.grad, keep.float())


def test_symmetric_lora_triton_requires_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NNCF_SYMMETRIC_LORA_TRITON", "1")
    qspec = PTQuantizerSpec(3, QuantizationMode.SYMMETRIC_LORA, True, False, False, (1,), False)
    quantizer = SymmetricLoraQuantizer(qspec, PTLoraSpec(1, [2, 2], [2, 2]))
    with pytest.raises(RuntimeError, match="requires CUDA tensors"):
        quantizer(torch.ones(2, 2))


def test_symmetric_lora_triton_requires_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_triton(name: str) -> None:
        msg = "No module named 'triton'"
        raise ModuleNotFoundError(msg)

    _triton_symmetric_quantize_lora.cache_clear()
    monkeypatch.setattr(importlib, "import_module", missing_triton)
    with pytest.raises(RuntimeError, match="requires Triton"):
        _triton_symmetric_quantize_lora()
    _triton_symmetric_quantize_lora.cache_clear()


@pytest.mark.parametrize("name", ["NNCF_SYMMETRIC_LORA_MEMORY_EFFICIENT", "NNCF_SYMMETRIC_LORA_TRITON"])
def test_symmetric_lora_invalid_optimization(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv(name, "yes")
    with pytest.raises(ValidationError, match="must be '0' or '1'"):
        symmetric_quantize_lora(
            torch.ones(2, 2), (2, 2), torch.ones(1, 2), torch.ones(2, 1), torch.ones(1), -4, 3, 8, 1e-16
        )


def test_symmetric_lora_checkpoint_saved_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NNCF_SYMMETRIC_LORA_TRITON", "0")
    weight = torch.randn(32, 128)
    lora_a = torch.randn(2, 128, requires_grad=True)
    lora_b = torch.randn(32, 2, requires_grad=True)
    scale = torch.ones(32, 1, requires_grad=True)
    original_pointers = {tensor.data_ptr() for tensor in (weight, lora_a, lora_b, scale)}
    saved_bytes = []
    for enabled in (False, True):
        saved = []

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.data_ptr() not in original_pointers:
                saved.append(tensor.numel() * tensor.element_size())
            return tensor

        monkeypatch.setenv("NNCF_SYMMETRIC_LORA_MEMORY_EFFICIENT", str(int(enabled)))
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            symmetric_quantize_lora(weight, weight.shape, lora_a, lora_b, scale, -4, 3, 8, 1e-16)
        saved_bytes.append(sum(saved))
    assert saved_bytes[0] - saved_bytes[1] >= weight.numel() * weight.element_size()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton LoRA quantization")
@pytest.mark.parametrize("memory_efficient", [False, True])
def test_symmetric_lora_triton_function_hook(monkeypatch: pytest.MonkeyPatch, memory_efficient: bool) -> None:
    monkeypatch.setenv("NNCF_SYMMETRIC_LORA_MEMORY_EFFICIENT", str(int(memory_efficient)))
    monkeypatch.setenv("NNCF_SYMMETRIC_LORA_TRITON", "1")
    model = wrap_model(torch.nn.Linear(8, 4, bias=False).cuda())
    model.requires_grad_(False)
    qspec = PTQuantizerSpec(3, QuantizationMode.SYMMETRIC_LORA, True, False, False, (4, 2, 1), False)
    quantizer = SymmetricLoraQuantizer(qspec, PTLoraSpec(2, [4, 8], [4, 2, 4])).cuda()
    register_pre_function_hook(model, "/linear/0", 1, quantizer)
    inputs = torch.randn(2, 8, device="cuda", requires_grad=True)
    expected = torch.nn.functional.linear(inputs, quantizer(model.weight))
    actual = model(inputs)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert inputs.grad is not None
    assert all(parameter.grad is not None for parameter in quantizer.get_trainable_params().values())


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton LoRA quantization")
@pytest.mark.parametrize("memory_efficient", [False, True])
@pytest.mark.parametrize("strided_input", ["weight", "lora_a", "lora_b", "scale", "all"])
def test_symmetric_lora_triton_noncontiguous(
    monkeypatch: pytest.MonkeyPatch, memory_efficient: bool, strided_input: str
) -> None:
    torch.manual_seed(42)
    tensors = {
        "weight": torch.randn(4, 8, device="cuda"),
        "lora_a": torch.randn(2, 8, device="cuda", dtype=torch.bfloat16),
        "lora_b": torch.randn(4, 2, device="cuda", dtype=torch.bfloat16),
        "scale": torch.rand(4, 2, 1, device="cuda") + 0.1,
    }
    for name, tensor in tensors.items():
        if strided_input in (name, "all"):
            tensor = tensor.transpose(0, 1).contiguous().transpose(0, 1)
            assert not tensor.is_contiguous()
        tensors[name] = tensor.detach().requires_grad_()
    weight, lora_a, lora_b, scale = tensors.values()
    args = (weight, (4, 2, 4), lora_a, lora_b, scale, -4, 3, 8, 1e-16)
    grad_output = torch.randn(8, 4, device="cuda").t()
    monkeypatch.setenv("NNCF_SYMMETRIC_LORA_MEMORY_EFFICIENT", "0")
    monkeypatch.setenv("NNCF_SYMMETRIC_LORA_TRITON", "0")
    expected = symmetric_quantize_lora(*args)
    expected_grads = torch.autograd.grad(expected, tuple(tensors.values()), grad_output)
    monkeypatch.setenv("NNCF_SYMMETRIC_LORA_MEMORY_EFFICIENT", str(int(memory_efficient)))
    monkeypatch.setenv("NNCF_SYMMETRIC_LORA_TRITON", "1")
    actual = symmetric_quantize_lora(*args)
    actual_grads = torch.autograd.grad(actual, tuple(tensors.values()), grad_output)
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton LoRA quantization")
@pytest.mark.parametrize("unsupported", ["dtype", "shape", "adapter_shape", "levels"])
def test_symmetric_lora_triton_unsupported(monkeypatch: pytest.MonkeyPatch, unsupported: str) -> None:
    monkeypatch.setenv("NNCF_SYMMETRIC_LORA_MEMORY_EFFICIENT", "0")
    monkeypatch.setenv("NNCF_SYMMETRIC_LORA_TRITON", "1")
    weight = torch.ones(4, 8, device="cuda")
    lora_a = torch.ones(2, 8, device="cuda")
    lora_b = torch.ones(4, 2, device="cuda")
    scale = torch.ones(4, 1, device="cuda")
    input_shape = (4, 8)
    level_low = -4
    if unsupported == "dtype":
        scale = scale.half()
    elif unsupported == "shape":
        scale = torch.ones(1, 8, device="cuda")
    elif unsupported == "adapter_shape":
        lora_b = lora_b[:1]
    elif unsupported == "levels":
        level_low = 0
    with pytest.raises(RuntimeError, match="Triton LoRA quantization requires"):
        symmetric_quantize_lora(weight, input_shape, lora_a, lora_b, scale, level_low, 3, 8, 1e-16)
