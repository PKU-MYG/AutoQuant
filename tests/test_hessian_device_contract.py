"""Hessian statistics honour the Hessian storage device (CPU offload of H).

Block computation may run on CUDA while ``H`` / ``dXXT`` live on CPU
(``hessian_device=cpu`` or the size heuristic). Every accumulator, including
the statistics hook ``requant_layer`` registers for RTN/AWQ + ReQuant, must
move its inputs to the accumulator device before the products.

No CUDA is needed: inputs are FakeTensors on a fake ``cuda:0`` device, which
enforce PyTorch's device rules without running a kernel. Physical CUDA
execution (and CPU vs CUDA numerical parity) is NOT covered here.

Runs on CPU; no download.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode

from auto_quant.kernels import hessian
from auto_quant.kernels.gptaq import GPTAQ
from auto_quant.kernels.gptq import GPTQ
from auto_quant.kernels.hessian import (
    accumulate_hessian_,
    configure_hessian_device,
    get_residual_arithmetic,
    residual_arithmetic,
)
from auto_quant.kernels.quant_primitives import WeightQuantizer
from auto_quant.kernels.requant import GPTQReQuant, requant_layer

COLS = 8


@pytest.fixture
def cpu_hessians(request, monkeypatch):
    """Select CPU Hessian storage explicitly or via the size heuristic."""
    if request.param == "explicit":
        configure_hessian_device("cpu")
    else:
        configure_hessian_device("auto")
        monkeypatch.setenv("GPTQ_HESSIAN_CPU_MIN_COLS", str(COLS))
    assert hessian.hessian_storage_device(COLS, torch.device("cuda:0")).type == "cpu"
    yield
    configure_hessian_device("auto")


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(COLS, 4, bias=False)

    def forward(self, hidden, attention_mask=None, position_ids=None, position_embeddings=None):
        return self.proj(hidden)


def _captured_requant_hooks(monkeypatch, use_dxxt):
    """Run ``requant_layer``; return its statistics hook and FP-input cache list."""
    captured = []
    real_register = nn.Module.register_forward_pre_hook

    def _register(module, hook, *args, **kwargs):
        captured.append(hook)
        return real_register(module, hook, *args, **kwargs)

    monkeypatch.setattr(nn.Module, "register_forward_pre_hook", _register)
    block = _Block()
    quantizer = WeightQuantizer()
    quantizer.configure(4, perchannel=True, sym=True)
    quantizer.find_params(block.proj.weight.data)
    inps = torch.randn(2, 3, COLS)
    fp_cache = {"proj": [torch.randn(COLS, 3) for _ in range(2)]} if use_dxxt else None
    args = type("Args", (), {"requant_sweeps": 1, "requant_candidates": 1})()
    requant_layer(
        block,
        {"proj": block.proj},
        [["proj"]],
        0,
        {"model.layers.0.proj": quantizer},
        {"model.layers.0.proj": block.proj.weight.data.float().clone()},
        inps,
        None,
        None,
        None,
        args,
        torch.device("cpu"),
        fp_inputs_cache=fp_cache,
    )
    monkeypatch.setattr(nn.Module, "register_forward_pre_hook", real_register)
    assert len(captured) == 1
    return captured[0], (fp_cache or {}).get("proj")


@pytest.mark.parametrize("cpu_hessians", ["explicit", "heuristic"], indirect=True)
@pytest.mark.parametrize("use_dxxt", [False, True], ids=["H", "H+dXXT"])
def test_requant_statistics_hook_accepts_cuda_inputs_with_cpu_hessian(
    cpu_hessians, monkeypatch, use_dxxt
):
    hook, fp_list = _captured_requant_hooks(monkeypatch, use_dxxt)
    with FakeTensorMode(allow_non_fake_inputs=True):
        x = torch.empty(2, 3, COLS, device="cuda:0")
        if fp_list is not None:
            # FP inputs are cached on CPU (acts_device), one entry per forward.
            fp_list.append(torch.empty(COLS, 6, device="cpu"))
        # The hook mutates its CPU accumulators; a device mismatch would raise
        # FakeTensorDeviceMismatchError (cpu vs cuda:0).
        hook(None, (x,))


@pytest.mark.parametrize("cpu_hessians", ["explicit", "heuristic"], indirect=True)
@pytest.mark.parametrize("kind", ["gptq", "gptaq", "gptq+requant"])
def test_gptq_family_accumulators_accept_cuda_inputs_with_cpu_hessian(cpu_hessians, kind):
    layer = nn.Linear(COLS, 4, bias=False)
    with FakeTensorMode(allow_non_fake_inputs=True):
        if kind == "gptq":
            wrapper = GPTQ(layer)
        elif kind == "gptaq":
            wrapper = GPTAQ(layer)
            wrapper.fp_inp = [torch.empty(COLS, 6, device="cpu")]
        else:
            wrapper = GPTQReQuant(layer, use_dxxt=True)
            wrapper.fp_inp = [torch.empty(COLS, 6, device="cpu")]
        x = torch.empty(2, 3, COLS, device="cuda:0")
        wrapper.add_batch(x, None)
        assert wrapper.H.device.type == "cpu"


def _reference_accumulate(H, n, x, dXXT=None, fp=None):
    """The historical GPTQ/GPTAQ/ReQuant accumulation, written out."""
    x = x.unsqueeze(0) if x.dim() == 2 else x
    tmp = x.shape[0] * x.shape[1]
    x = x.reshape(-1, x.shape[-1]).t()
    H *= n / (n + tmp)
    if dXXT is not None:
        dXXT *= n / (n + tmp)
    n += tmp
    x = math.sqrt(2 / n) * x.float()
    H += x.matmul(x.t())
    if dXXT is not None and fp is not None:
        dXXT += (fp.float() * math.sqrt(2 / n) - x).matmul(x.t())
    return n


def _paired_batches():
    generator = torch.Generator().manual_seed(0)
    batches = [torch.randn(b, 5, COLS, generator=generator) for b in (2, 1, 3)]
    fps = [torch.randn(COLS, b * 5, generator=generator) for b in (2, 1, 3)]
    return batches, fps


def test_shared_accumulator_is_bit_exact_with_historical_formula():
    batches, fps = _paired_batches()
    H, dXXT = torch.zeros(COLS, COLS), torch.zeros(COLS, COLS)
    H_ref, dXXT_ref = torch.zeros(COLS, COLS), torch.zeros(COLS, COLS)
    n = n_ref = 0
    with residual_arithmetic("historical"):
        for x, fp in zip(batches, fps):
            n = accumulate_hessian_(H, n, x, dXXT=dXXT, fp_inp=fp)
            n_ref = _reference_accumulate(H_ref, n_ref, x, dXXT_ref, fp)
    assert n == n_ref == 30
    assert torch.equal(H, H_ref)
    assert torch.equal(dXXT, dXXT_ref)


def test_default_accumulator_changes_only_where_the_residual_is_subtracted():
    """Default arithmetic: ``H`` keeps its historical bits, ``dXXT`` is the difference scaled afterwards."""
    assert get_residual_arithmetic() == "corrected"
    batches, fps = _paired_batches()
    H, dXXT = torch.zeros(COLS, COLS), torch.zeros(COLS, COLS)
    H_ref, dXXT_ref, dXXT_old = (torch.zeros(COLS, COLS) for _ in range(3))
    exact = torch.zeros(COLS, COLS, dtype=torch.float64)
    n = n_ref = 0
    for x, fp in zip(batches, fps):
        n = accumulate_hessian_(H, n, x, dXXT=dXXT, fp_inp=fp)
        seen = n_ref
        n_ref = _reference_accumulate(H_ref, n_ref, x, dXXT_old, fp)
        x = x.reshape(-1, COLS).t()
        root = math.sqrt(2 / n_ref)
        dXXT_ref *= seen / n_ref
        dXXT_ref += (root * (fp - x)).matmul((root * x).t())
        exact += (fp.double() - x.double()) @ x.double().t()
    exact *= 2 / n
    assert n == n_ref == 30
    assert torch.equal(H, H_ref)
    assert torch.equal(dXXT, dXXT_ref)
    # One statistic, two roundings: both within float32 of the exact one.
    scale = float(exact.abs().max())
    assert float((dXXT.double() - exact).abs().max()) < 1e-6 * scale
    assert float((dXXT_old.double() - exact).abs().max()) < 1e-6 * scale


def test_requant_layer_statistics_match_gptq_requant_wrapper(monkeypatch):
    """The standalone hook and the GPTQ-family wrapper share one accumulator."""
    configure_hessian_device("auto")
    seen = {}
    real = accumulate_hessian_

    def _spy(H, n, inp, **kwargs):
        out = real(H, n, inp, **kwargs)
        seen["H"] = H.clone()
        return out

    monkeypatch.setattr("auto_quant.kernels.requant.accumulate_hessian_", _spy)
    block = _Block()
    quantizer = WeightQuantizer()
    quantizer.configure(4, perchannel=True, sym=True)
    quantizer.find_params(block.proj.weight.data)
    inps = torch.randn(4, 3, COLS, generator=torch.Generator().manual_seed(1))
    args = type("Args", (), {"requant_sweeps": 0})()
    # sweeps=0 returns before statistics; use one sweep with a no-op solve.
    args.requant_sweeps = 1
    args.requant_candidates = 1
    monkeypatch.setattr(
        "auto_quant.kernels.requant._execute_requant_jobs", lambda jobs, **_: []
    )
    requant_layer(
        block, {"proj": block.proj}, [["proj"]], 0, {"model.layers.0.proj": quantizer},
        {"model.layers.0.proj": block.proj.weight.data.float().clone()},
        inps, None, None, None, args, torch.device("cpu"), forward_batch_size=2,
        context_batch_size=2,
    )
    wrapper = GPTQReQuant(nn.Linear(COLS, 4, bias=False), use_dxxt=False)
    for start in (0, 2):
        wrapper.add_batch(inps[start : start + 2], None)
    assert torch.equal(seen["H"], wrapper.H)
