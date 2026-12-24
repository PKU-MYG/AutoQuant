"""The one-launch kernel for input transforms and activation quantization against the tensor operations it replaces."""

import warnings

import pytest
import torch
import torch.nn as nn

from auto_quant.algorithms.quantization.act import ActQuantizer, configure_block_actquant, wrap_block_actquant
from auto_quant.algorithms.transforms.rotation.hadamard import online_hadamard
from auto_quant.algorithms.transforms.rotation.online_hadamard import HadamardInput, OnlineHadamardLinear, OnlineHadamardNorm
from auto_quant.kernels import activation_triton as kernel

cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or kernel.triton is None, reason="needs CUDA and Triton"
)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(kernel, "_CHECKED", {})
    monkeypatch.delenv("AQ_ACTIVATION_BACKEND", raising=False)


def _quantizer(bits, clip=0.9):
    quantizer = ActQuantizer()
    quantizer.configure(bits, sym=False, clip_ratio=clip)
    return quantizer


def _rows(rows, n, dtype):
    """Rows of very different ranges, with outliers, an all-zero, a constant and a one-sided one."""
    generator = torch.Generator().manual_seed(n + rows)
    x = torch.randn(rows, n, generator=generator) * torch.randn(n, generator=generator).exp()
    x *= torch.logspace(-12, 3, rows)[:, None]
    x[rows // 4] = 0
    x[rows // 3] = 0.3
    x[rows // 2] = x[rows // 2].abs()
    x[-1, n // 3] *= 1000
    return x.clamp(-6e4, 6e4).to("cuda", dtype)


def _both(monkeypatch, function):
    """The results of the kernel (no fallback) and of the tensor operations."""
    out = []
    for name in ("triton", "torch"):
        monkeypatch.setenv("AQ_ACTIVATION_BACKEND", name)
        out.append(function())
    return out


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("n", [16, 512, 2048, 4096, 8192])
@pytest.mark.parametrize("bits", [None, 4, 8])
def test_every_step_has_the_bits_of_the_tensor_operations(n, dtype, bits, monkeypatch):
    launches = []
    launch = kernel._launch
    monkeypatch.setattr(kernel, "_launch", lambda *a: launches.append(1) or launch(*a))
    x = _rows(37, n, dtype)
    scale = (torch.randn(n, device="cuda") * 0.4).exp() * torch.where(torch.rand(n, device="cuda") < 0.5, -1.0, 1.0)
    shift = torch.randn(n, device="cuda") * 0.1
    quantizer = None if bits is None else _quantizer(bits)
    for d, m in ((None, None), (scale, None), (None, shift), (scale, shift)):
        got, want = _both(monkeypatch, lambda: online_hadamard(x, d, quantizer, m))
        assert got.dtype == dtype and torch.equal(got, want)
    if quantizer is not None:
        got, want = _both(monkeypatch, lambda: quantizer.quantize_rows(x))
        assert torch.equal(got, want) and torch.unique(got[5].float()).numel() <= 2**bits
    # Each of the four kinds is checked and called. With a quantizer the four references launch it alone, once more for
    # its own check, and the last lines call it alone.
    assert len(launches) == (8 if bits is None else 8 + 5 + 1)


@cuda
@pytest.mark.parametrize("bits", [None, 4])
@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("n", [16, 512, 4096])
def test_values_that_are_not_finite_stay_visible(n, turned, bits, monkeypatch):
    if bits is None and not turned:
        pytest.skip("nothing to compute")
    quantizer = None if bits is None else _quantizer(bits)
    run = (lambda x: online_hadamard(x, None, quantizer, None)) if turned else (lambda x: quantizer.quantize_rows(x))
    x = _rows(37, n, torch.float32)
    clean, _ = _both(monkeypatch, lambda: run(x))
    x[3, n // 2], x[8, 1], x[21, n - 1] = float("nan"), float("inf"), float("-inf")
    got, want = _both(monkeypatch, lambda: run(x))
    assert torch.equal(got.isnan(), want.isnan()) and torch.equal(got.nan_to_num(7.0), want.nan_to_num(7.0))
    assert not got[[3, 8, 21]].isfinite().any()
    rest = [i for i in range(37) if i not in (3, 8, 21)]
    assert torch.equal(got[rest], clean[rest])
    # The first call of a kind may meet such rows, too.
    monkeypatch.setattr(kernel, "_CHECKED", {})
    monkeypatch.setenv("AQ_ACTIVATION_BACKEND", "triton")
    assert torch.equal(run(x).nan_to_num(7.0), want.nan_to_num(7.0))


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_rows_of_subnormal_numbers(dtype, monkeypatch):
    """The GPU's division takes subnormal numbers for zeros; as a step they would turn the row into NaN."""
    quantizer, x = _quantizer(4), _rows(37, 512, torch.float32)
    x = x / x.abs().amax(1, keepdim=True).clamp(min=1e-30)
    x = (x * 2.0 ** -torch.linspace(50, 135, 37, device="cuda").round()[:, None]).to(dtype)
    monkeypatch.setenv("AQ_ACTIVATION_BACKEND", "triton")
    for run in (quantizer.quantize_rows, lambda y: online_hadamard(y, None, quantizer)):
        run(_rows(37, 512, dtype))  # the check of the first call asks for equal bits, also where the step is subnormal
    got, want = _both(monkeypatch, lambda: quantizer.quantize_rows(x))
    normal = want.float().abs().masked_fill(want == 0, 1.0).amin(1) >= 2.0**-126
    assert 20 < normal.sum() < 37 and torch.equal(got[normal], want[normal])
    # A subnormal step of the tensor operations is rounded to a multiple of 2^-149, and enters up to 15 times.
    unit = 2.0**-133 if dtype == torch.bfloat16 else 2.0**-149
    assert got[33].any() and ((got.float() - want.float()).abs() <= 8 * unit).all()
    got, want = _both(monkeypatch, lambda: online_hadamard(x, None, quantizer))
    assert got[33].any() and ((got.float() - want.float()).abs() <= 8 * unit).all()


@cuda
@pytest.mark.parametrize("clip", [0.3, 0.9, 1.0])
def test_shapes_strides_and_clip_ratios(clip, monkeypatch):
    x, quantizer = _rows(60, 512, torch.bfloat16), _quantizer(4, clip)
    for y in (x.view(3, 20, 512), x[::2], x[:1], x.view(3, 20, 512).transpose(0, 1)):
        got, want = _both(monkeypatch, lambda: online_hadamard(y, None, quantizer))
        assert got.shape == y.shape and torch.equal(got, want)
        assert torch.equal(got.reshape(-1, 512)[-1:], online_hadamard(y.reshape(-1, 512)[-1:], None, quantizer))
    assert online_hadamard(x[:0]).shape == (0, 512)


@cuda
def test_linears_that_read_one_activation_need_one_launch(monkeypatch):
    launches = []
    launch = kernel._launch
    monkeypatch.setattr(kernel, "_launch", lambda *a: launches.append(1) or launch(*a))
    shared, block = HadamardInput(torch.rand(64) + 0.5), nn.Module()
    for name in ("q_proj", "k_proj", "v_proj"):
        setattr(block, name, OnlineHadamardLinear(nn.Linear(64, 8, bias=False), shared))
    wrap_block_actquant(block)
    block.cuda()
    for a_bits in (16, 4):
        configure_block_actquant(block, a_bits=a_bits)
        for _ in range(2):  # the first call of a kind also launches the kernel for its check
            launches.clear()
            x = torch.randn(5, 64, device="cuda")
            for linear in block.children():
                linear(x)
        assert len(launches) == 1


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_scales_may_have_a_dtype_of_their_own(dtype, monkeypatch):
    x, scale = _rows(37, 512, dtype), (torch.rand(512, device="cuda") + 0.5).bfloat16()
    norm = OnlineHadamardNorm(nn.Identity(), scale)
    got, want = _both(monkeypatch, lambda: norm(x))
    assert torch.equal(got, want) and torch.equal(got, online_hadamard(x, scale.float()))


@cuda
def test_a_different_result_switches_back_to_the_tensor_operations(monkeypatch):
    x = _rows(9, 64, torch.bfloat16)
    monkeypatch.setenv("AQ_ACTIVATION_BACKEND", "torch")
    want = online_hadamard(x)
    launch = kernel._launch
    monkeypatch.setattr(kernel, "_launch", lambda *a: launch(*a) * 2)
    monkeypatch.setenv("AQ_ACTIVATION_BACKEND", "auto")
    with pytest.warns(RuntimeWarning, match="not used for .* different values"):
        assert torch.equal(online_hadamard(x), want)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # reported once
        assert torch.equal(online_hadamard(x), want)
    monkeypatch.setattr(kernel, "_CHECKED", {})
    monkeypatch.setenv("AQ_ACTIVATION_BACKEND", "triton")
    with pytest.raises(RuntimeError, match="not used for"):
        online_hadamard(x)


@cuda
def test_gradients_and_other_settings_use_the_tensor_operations(monkeypatch):
    monkeypatch.setattr(kernel, "_launch", lambda *a: pytest.fail("the kernel has no backward pass"))
    x = torch.randn(4, 64, device="cuda", requires_grad=True)
    online_hadamard(x, None, _quantizer(4)).sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    grouped, symmetric = ActQuantizer(), ActQuantizer()
    grouped.configure(4, groupsize=16)
    symmetric.configure(4, sym=True)
    assert grouped.kernel_options is None and symmetric.kernel_options is None
    for quantizer in (grouped, symmetric):
        quantizer.quantize_rows(x.detach())
    assert not kernel.usable(torch.randn(4, 48, device="cuda")) and not kernel.usable(torch.randn(4, 64).cuda().double())


def test_the_backend_is_a_known_one(monkeypatch):
    assert not kernel.usable(torch.randn(4, 64))  # not on the CPU
    monkeypatch.setenv("AQ_ACTIVATION_BACKEND", "metal")
    with pytest.raises(ValueError, match="AQ_ACTIVATION_BACKEND must be one of"):
        kernel.backend()
