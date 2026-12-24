"""GPTQ calibration fast paths must not change what GPTQ computes.

Covers, on CPU (no download):

* plain-GPTQ Hessian sharing within a sequential group (q/k/v, an expert's
  gate/up) against one Hessian per linear, single-process and two-rank EP;
* statistics forwards that stop the block early against full forwards, and
  the guards that keep the early stop exact;
* the shape-batched Phase-1 solver for plain GPTQ (and GPTQ+ReQuant) against
  the serial per-linear solve, including Cholesky damping retries, shared
  Hessians and the "plain GPTQ never runs ReQuant" rule;
* calibration batching (``batch_size > 1``, uneven final batch);
* the Qwen3.5 unfused-expert dispatch loop against its previous form.

Bit-exact comparisons are CPU results; CUDA kernels (``bmm`` vs ``mm``,
batched reductions) are not guaranteed to round identically, see
``docs/gptq_calibration_perf.md`` for the GPU validation steps.
"""

from __future__ import annotations

import copy
import logging
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from auto_quant import GPTAQConfig, GPTQConfig
from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.calibration import driver
from auto_quant.calibration.driver import (
    _BlockContext,
    _forward_calibration_batches,
    _make_quantizer,
    _StatisticsPass,
)
from auto_quant.config import ReQuantHParams
from auto_quant.kernels import requant
from auto_quant.kernels.gptq import GPTQ
from auto_quant.kernels.requant import (
    GPTQReQuant,
    _execute_gptq_phase1_shape_batched,
    gptq_phase1_shape_batched,
    gptq_phase1_supports_shape_batch,
)
from test_hybrid_requant import _build

_CPU = torch.device("cpu")


def _config(algorithm="gptq", **overrides):
    config_cls = GPTAQConfig if algorithm == "gptaq" else GPTQConfig
    fields = dict(
        bits=4,
        sym=True,
        group_size=-1,
        act_order=False,
        clip_scale_search=False,
        rotation=RotationConfig(enabled=False),
    )
    fields.update(overrides)
    return config_cls(**fields)


def _windows(n=7, T=6, seed=29):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 32, (n, T), generator=generator)


def _batches(windows, batch_size):
    return [windows[i : i + batch_size] for i in range(0, len(windows), batch_size)]


def _run(model, config, batches, *, env=None, **kwargs):
    with patch.dict(os.environ, env or {}):
        return driver.run_gptq_family(
            model, config, batches, device="cpu", seqlen=batches[0].shape[1], **kwargs
        )


def _assert_same_result(model_a, quantizers_a, model_b, quantizers_b):
    params_b = dict(model_b.named_parameters())
    for name, param in model_a.named_parameters():
        assert torch.equal(param, params_b[name]), name
    assert set(quantizers_a) == set(quantizers_b)
    for key, quantizer in quantizers_a.items():
        assert torch.equal(quantizer.scale, quantizers_b[key].scale), key
        assert torch.equal(quantizer.zero, quantizers_b[key].zero), key


_OFF = {"AUTOQUANT_GPTQ_SHARE_HESSIAN": "0", "AUTOQUANT_STATS_EARLY_STOP": "0"}


# -- Hessian sharing (plain GPTQ) ---------------------------------------------


def test_plain_gptq_solve_leaves_a_shared_hessian_untouched():
    """Damping / the dead-column fix are local, so group members can share ``H``."""
    torch.manual_seed(0)
    X = torch.randn(64, 12)
    X[:, 3] = 0  # dead column
    config = SimpleNamespace(bits=4, sym=True, clip_scale_search=False)
    base = nn.Linear(12, 5, bias=False)
    shared, separate = [], []
    for _ in range(2):
        shared.append(GPTQ(copy.deepcopy(base)))
        separate.append(GPTQ(copy.deepcopy(base)))
    for wrapper in (shared[0], separate[0], separate[1]):
        wrapper.add_batch(X.unsqueeze(0), None)
    H = shared[0].H
    H_before = H.clone()
    shared[1].H = H
    for wrapper in shared + separate:
        wrapper.quantizer = _make_quantizer(config)
        wrapper.fasterquant()
    assert torch.equal(H, H_before)
    for a, b in zip(shared, separate):
        assert torch.equal(a.layer.weight, b.layer.weight)


@pytest.mark.parametrize("solve_intra_parallel", [1, 0], ids=["serial-solve", "batched-solve"])
@pytest.mark.parametrize("batch_size", [1, 2], ids=["bs1", "bs2"])
def test_shared_plain_hessian_matches_one_hessian_per_linear(batch_size, solve_intra_parallel):
    """q/k/v, gate/up of every expert and the shared expert share one Hessian."""
    reference = _build(T=6, n_layers=4, seed=23)
    shared = copy.deepcopy(reference)
    batches = _batches(_windows(), batch_size)
    calls = {"n": 0}
    add_batch = GPTQ.add_batch

    def counting(self, inp, out):
        calls["n"] += 1
        return add_batch(self, inp, out)

    with patch.object(GPTQ, "add_batch", counting):
        reference_q = _run(
            reference,
            _config(),
            batches,
            env={"AUTOQUANT_GPTQ_SHARE_HESSIAN": "0"},
            solve_intra_parallel=solve_intra_parallel,
        )
        per_linear_calls, calls["n"] = calls["n"], 0
        shared_q = _run(shared, _config(), batches, solve_intra_parallel=solve_intra_parallel)
    _assert_same_result(shared, shared_q, reference, reference_q)
    assert calls["n"] < per_linear_calls


def test_two_rank_shared_hessian_matches_single_process_per_linear(tmp_path):
    """DP merges only the first member's Hessian; EP owners solve every member from it."""
    from test_gptq_expert_parallel import _batches as ep_batches
    from test_gptq_expert_parallel import _parallel_worker

    reference = _build(T=4, n_layers=1, seed=23)
    reference_q = _run(reference, _config(), ep_batches(), env=_OFF, expert_parallel_solve="false")
    expected_path = str(tmp_path / "expected.pt")
    torch.save(
        {
            "model": reference.state_dict(),
            "quantizers": {
                key: {"scale": q.scale.cpu(), "zero": q.zero.cpu(), "g_idx": None}
                for key, q in reference_q.items()
            },
        },
        expected_path,
    )
    for name in _OFF:
        assert name not in os.environ  # the workers run the default fast paths
    mp.spawn(
        _parallel_worker,
        args=(2, str(tmp_path / "init"), expected_path, "gptq", None),
        nprocs=2,
        join=True,
    )


class _TwoProjections(nn.Module):
    def __init__(self, same_input: bool):
        super().__init__()
        self.q_proj = nn.Linear(4, 4, bias=False)
        self.k_proj = nn.Linear(4, 4, bias=False)
        self.same_input = same_input

    def forward(self, x, **_kwargs):
        k_in = x if self.same_input else x * 2
        return x + self.q_proj(x) + self.k_proj(k_in)


def _statistics_pass(block, names, *, shared, early_stop, wrapper_cls=GPTQ):
    linears = {name: getattr(block, name) for name in names}
    wrappers = {name: wrapper_cls(module) for name, module in linears.items()}
    stats = _StatisticsPass(linears, [(names, wrappers, shared, False)], early_stop=early_stop)
    return stats, wrappers


def _run_pass(stats, block, bank, batch_size=1):
    ctx = _BlockContext((), {}, batch_size=batch_size)
    try:
        stats.run(block, bank, range(bank.shape[0]), ctx, 0, _CPU)
    finally:
        for handle in stats.handles:
            handle.remove()


def test_shared_group_with_different_inputs_raises():
    torch.manual_seed(0)
    block = _TwoProjections(same_input=False)
    stats, _ = _statistics_pass(block, ["q_proj", "k_proj"], shared=True, early_stop=False)
    with pytest.raises(RuntimeError, match="AUTOQUANT_GPTQ_SHARE_HESSIAN=0"):
        _run_pass(stats, block, torch.randn(2, 3, 4))


def test_shared_group_with_identical_inputs_passes():
    torch.manual_seed(0)
    block = _TwoProjections(same_input=True)
    stats, wrappers = _statistics_pass(block, ["q_proj", "k_proj"], shared=True, early_stop=False)
    _run_pass(stats, block, torch.randn(2, 3, 4))
    assert wrappers["q_proj"].nsamples == 6


# -- Early-stopped statistics forwards -----------------------------------------


@pytest.mark.parametrize(
    "algorithm,overrides",
    [
        ("gptq", {}),
        ("gptaq", {}),
        ("gptq", dict(use_requant=True, requant=ReQuantHParams(num_sweeps=1, num_candidates=2))),
        ("gptq", dict(group_size=4, act_order=True)),
    ],
    ids=["gptq", "gptaq", "gptq+requant", "gptq-grouped-actorder"],
)
@pytest.mark.parametrize("batch_size", [1, 3], ids=["bs1", "bs3"])
def test_early_stopped_statistics_match_full_forwards(algorithm, overrides, batch_size):
    full = _build(T=6, n_layers=4, seed=23)
    early = copy.deepcopy(full)
    batches = _batches(_windows(), batch_size)
    config = _config(algorithm, **overrides)
    moe_calls = {"n": 0}

    def count_moe(_module, _args):
        moe_calls["n"] += 1

    def run(model, env):
        handles = [
            block.mlp.register_forward_pre_hook(count_moe)
            for block in model.model.language_model.layers
        ]
        try:
            return _run(model, config, batches, env=env)
        finally:
            for handle in handles:
                handle.remove()

    full_q = run(full, {"AUTOQUANT_STATS_EARLY_STOP": "0"})
    full_moe, moe_calls["n"] = moe_calls["n"], 0
    early_q = run(early, {})
    _assert_same_result(early, early_q, full, full_q)
    # Attention / shared-expert statistics no longer run the routed experts.
    assert moe_calls["n"] < full_moe


class _CalledTwice(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)

    def forward(self, x, **_kwargs):
        return self.proj(self.proj(x))


def test_early_stop_stays_off_when_a_linear_is_called_twice():
    torch.manual_seed(0)
    block = _CalledTwice()
    bank = torch.randn(4, 3, 4)
    stats, wrappers = _statistics_pass(block, ["proj"], shared=False, early_stop=True)
    _run_pass(stats, block, bank)
    reference = GPTQ(nn.Linear(4, 4, bias=False))
    with torch.no_grad():
        for row in bank:
            first = row.unsqueeze(0)
            reference.add_batch(first, None)
            reference.add_batch(block.proj(first), None)
    assert stats.early_stopped == 0
    assert torch.equal(wrappers["proj"].H, reference.H)


class _SwallowingFallback(nn.Module):
    """Catches ``Exception`` around a projection and calls it again."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.tail = nn.Linear(4, 4, bias=False)

    def forward(self, x, **_kwargs):
        try:
            y = self.proj(x)
        except Exception:  # noqa: BLE001
            y = self.proj(x)
        return self.tail(y)


def test_early_stop_cannot_be_swallowed_by_model_fallbacks():
    torch.manual_seed(0)
    block = _SwallowingFallback()
    bank = torch.randn(4, 3, 4)
    early, early_wrappers = _statistics_pass(block, ["proj"], shared=False, early_stop=True)
    _run_pass(early, block, bank)
    full, full_wrappers = _statistics_pass(block, ["proj"], shared=False, early_stop=False)
    _run_pass(full, block, bank)
    assert early.early_stopped == bank.shape[0] - 1
    assert early_wrappers["proj"].nsamples == full_wrappers["proj"].nsamples
    assert torch.equal(early_wrappers["proj"].H, full_wrappers["proj"].H)


def test_stage_timing_is_logged_per_layer(caplog):
    model = _build(T=6, n_layers=4, seed=23)
    auto_quant_logger = logging.getLogger("auto_quant")  # does not propagate to root
    auto_quant_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="auto_quant"):
            _run(model, _config(), _batches(_windows(), 2))
    finally:
        auto_quant_logger.removeHandler(caplog.handler)
    layer_lines = [r.getMessage() for r in caplog.records if "layer 4/4 done" in r.getMessage()]
    assert layer_lines and "stats=" in layer_lines[0] and "solve=" in layer_lines[0]
    totals = [r.getMessage() for r in caplog.records if "stage totals" in r.getMessage()]
    assert totals and "early-stopped" in totals[0]
    assert "early-stopped 0)" not in totals[0]


# -- Calibration batching ------------------------------------------------------


def test_batch_size_two_matches_batch_size_one():
    """Token-normalized Hessians and resized context make batching transparent.

    Seven windows with ``batch_size=2`` end in an uneven batch of one. Batched
    GEMMs may round differently, so this checks the Hessians numerically and
    the quantized weights to within one grid step on a vanishing fraction.
    """
    windows = _windows(n=7)
    single = _build(T=6, n_layers=4, seed=23)
    batched = copy.deepcopy(single)
    hessians = {}
    original = driver._merge_group_hessians

    def capture(tag):
        def merge(dpc, names, wrappers, shared, collect_dxxt, dev):
            original(dpc, names, wrappers, shared, collect_dxxt, dev)
            hessians.setdefault(tag, []).append(wrappers[names[0]].H.clone())

        return merge

    with patch.object(driver, "_merge_group_hessians", capture("single")):
        single_q = _run(single, _config(), _batches(windows, 1))
    with patch.object(driver, "_merge_group_hessians", capture("batched")):
        batched_q = _run(batched, _config(), _batches(windows, 2))
    assert len(hessians["single"]) == len(hessians["batched"])
    for a, b in zip(hessians["single"], hessians["batched"]):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    params = dict(batched.named_parameters())
    total = differing = 0
    for name, param in single.named_parameters():
        diff = param != params[name]
        total += param.numel()
        differing += int(diff.sum())
    assert differing <= total // 200
    for key, quantizer in single_q.items():
        torch.testing.assert_close(quantizer.scale, batched_q[key].scale, rtol=1e-5, atol=1e-7)


def test_contiguous_bank_rows_are_not_mutated_by_the_block():
    class InPlace(nn.Module):
        def forward(self, x, **_kwargs):
            x.add_(1)
            return x * 2

    bank = torch.arange(24, dtype=torch.float32).reshape(4, 3, 2)
    before = bank.clone()
    ctx = _BlockContext((), {}, batch_size=2)
    _forward_calibration_batches(InPlace(), bank, range(4), ctx, 0, _CPU)
    assert torch.equal(bank, before)
    _forward_calibration_batches(InPlace(), bank, range(4), ctx, 0, _CPU, update=True)
    assert torch.equal(bank, (before + 1) * 2)


# -- Shape-batched Phase-1 solver ----------------------------------------------


def _hessian(cols, seed, *, dead=(), zero=False):
    generator = torch.Generator().manual_seed(seed)
    X = torch.randn(4 * cols, cols, generator=generator)
    for column in dead:
        X[:, column] = 0
    H = 2 * X.T @ X / X.shape[0]
    return torch.zeros_like(H) if zero else H


def _wrappers(kind, base, hessians, quant_config):
    out = []
    for i, H in enumerate(hessians):
        layer = copy.deepcopy(base)
        with torch.no_grad():
            layer.weight.mul_(1 + 0.1 * i)
        if kind == "gptq":
            wrapper = GPTQ(layer)
        else:
            wrapper = GPTQReQuant(layer, use_dxxt=False, use_phase1_dxxt=False)
        wrapper.H = H
        wrapper.quantizer = _make_quantizer(quant_config)
        out.append((f"linear{i}", wrapper))
    return out


def _serial_solve(kind, items, **kwargs):
    for _name, wrapper in items:
        if kind == "gptq":
            wrapper.fasterquant(**kwargs)
        else:
            wrapper.fasterquant(requant_sweeps=0, **kwargs)


@pytest.mark.parametrize("kind", ["gptq", "gptq+requant-wrapper"])
@pytest.mark.parametrize(
    "quant", [dict(sym=True), dict(sym=False), dict(sym=True, clip_scale_search=True)],
    ids=["sym", "asym", "sym-clip"],
)
def test_shape_batched_phase1_matches_serial(kind, quant):
    rows, cols = 24, 40
    torch.manual_seed(1)
    base = nn.Linear(cols, rows, bias=False)
    quant_config = SimpleNamespace(**{"bits": 4, "sym": True, "clip_scale_search": False, **quant})
    shared_H = _hessian(cols, 5)
    hessians = [
        _hessian(cols, 1),
        _hessian(cols, 2, dead=(3, 17)),
        _hessian(cols, 3, zero=True),  # RTN fallback
        shared_H,  # a gate/up pair sharing one H
        shared_H,
    ]
    serial = _wrappers(kind, base, [H.clone() for H in hessians[:3]] + [shared_H, shared_H], quant_config)
    batched = _wrappers(kind, base, hessians, quant_config)
    _serial_solve(kind, serial, blocksize=16)
    gptq_phase1_shape_batched(batched, blocksize=16, device=_CPU)
    for (name, s), (_n, b) in zip(serial, batched):
        assert torch.equal(s.layer.weight, b.layer.weight), name
        assert torch.equal(s.quantizer.scale, b.quantizer.scale), name
        assert b.H is None


@pytest.mark.parametrize("kind", ["gptq", "gptq+requant-wrapper"])
def test_shape_batched_damping_retries_match_serial(kind):
    """Serial retries damp the already-damped H; the batch must do the same."""
    rows, cols = 256, 64
    torch.manual_seed(0)
    base = nn.Linear(cols, rows, bias=False)
    H = _hessian(cols, 7) / 2
    H = H - 1.3 * torch.linalg.eigvalsh(H).min() * torch.eye(cols)  # indefinite
    quant_config = SimpleNamespace(bits=8, sym=True, clip_scale_search=False)
    serial = _wrappers(kind, base, [H.clone()], quant_config)
    batched = _wrappers(kind, base, [H.clone()], quant_config)
    _serial_solve(kind, serial)
    gptq_phase1_shape_batched(batched, device=_CPU)
    assert torch.equal(serial[0][1].layer.weight, batched[0][1].layer.weight)


def test_shared_hessian_is_factorized_once():
    torch.manual_seed(1)
    base = nn.Linear(16, 8, bias=False)
    H = _hessian(16, 1)
    items = _wrappers("gptq", base, [H, H, H, _hessian(16, 2)], SimpleNamespace(bits=4, sym=True))
    with patch.object(requant, "cholesky_inverse_hessian", wraps=requant.cholesky_inverse_hessian) as spy:
        gptq_phase1_shape_batched(items, device=_CPU)
    assert spy.call_count == 2


def test_plain_gptq_shape_batch_never_runs_requant():
    """``config.requant`` keeps its defaults (4 sweeps) even when ReQuant is off."""
    torch.manual_seed(1)
    base = nn.Linear(16, 8, bias=False)
    hessians = [_hessian(16, i) for i in range(3)]
    config = _config(use_requant=False)
    assert config.requant.num_sweeps > 0
    serial = _wrappers("gptq", base, [H.clone() for H in hessians], config)
    batched = _wrappers("gptq", base, hessians, config)
    _serial_solve("gptq", serial)

    def no_requant(*_args, **_kwargs):
        raise AssertionError("plain GPTQ must not run ReQuant")

    with patch.object(requant, "requant_from_config", no_requant):
        assert _execute_gptq_phase1_shape_batched(
            batched, config=config, defer_requant=True, workers=0, device=_CPU
        )
    for (name, s), (_n, b) in zip(serial, batched):
        assert torch.equal(s.layer.weight, b.layer.weight), name
        assert not hasattr(b, "_pending_requant")
    with pytest.raises(ValueError, match="cannot run ReQuant"):
        gptq_phase1_shape_batched(
            _wrappers("gptq", base, hessians[:1], config), requant_sweeps=1, device=_CPU
        )


def test_shape_batched_requant_jobs_match_serial_and_share_statistics():
    torch.manual_seed(1)
    base = nn.Linear(16, 8, bias=False)
    H = _hessian(16, 1)
    config = SimpleNamespace(bits=4, sym=True, clip_scale_search=False)
    serial = _wrappers("rq", base, [H.clone(), H.clone()], config)
    batched = _wrappers("rq", base, [H, H], config)
    for name, wrapper in serial:
        wrapper.fasterquant(requant_sweeps=2, defer_requant=True, linear_name=name)
    gptq_phase1_shape_batched(batched, requant_sweeps=2, defer_requant=True, device=_CPU)
    serial_jobs = [w.take_pending_requant_job() for _n, w in serial]
    batched_jobs = [w.take_pending_requant_job() for _n, w in batched]
    for s, b in zip(serial_jobs, batched_jobs):
        for attr in ("W_orig", "Q_w", "W_int", "scale", "zero", "H_orig"):
            assert torch.equal(getattr(s, attr), getattr(b, attr)), attr
    assert batched_jobs[0].H_orig is batched_jobs[1].H_orig


def test_shape_batch_support_rules():
    layer = nn.Linear(8, 4, bias=False)
    per_channel = SimpleNamespace(bits=4, sym=True, clip_scale_search=False)

    def wrapper(cls, **kwargs):
        w = cls(layer, **kwargs)
        w.quantizer = _make_quantizer(per_channel)
        return w

    assert gptq_phase1_supports_shape_batch(wrapper(GPTQ))
    assert gptq_phase1_supports_shape_batch(wrapper(GPTQReQuant, use_dxxt=False, use_phase1_dxxt=False))
    # Phase-2 dXXT would be dropped by the batch.
    assert not gptq_phase1_supports_shape_batch(
        wrapper(GPTQReQuant, use_dxxt=True, use_phase1_dxxt=False)
    )
    assert not gptq_phase1_supports_shape_batch(wrapper(GPTQ), groupsize=4)
    assert not gptq_phase1_supports_shape_batch(wrapper(GPTQ), actorder=True)
    sixteen = wrapper(GPTQ)
    sixteen.quantizer = _make_quantizer(SimpleNamespace(bits=16, sym=True, clip_scale_search=False))
    assert not gptq_phase1_supports_shape_batch(sixteen)


def test_shape_batch_normalizes_group_size():
    """``group_size`` 0 / None means per-channel, like the driver's ``_group_size``."""
    torch.manual_seed(1)
    base = nn.Linear(16, 8, bias=False)
    for group_size in (0, None):
        items = _wrappers("gptq", base, [_hessian(16, 1), _hessian(16, 2)], SimpleNamespace(bits=4, sym=True))
        config = SimpleNamespace(group_size=group_size, act_order=False, static_groups=False)
        assert _execute_gptq_phase1_shape_batched(
            items, config=config, defer_requant=False, workers=0, device=_CPU
        )


# -- Qwen3.5 unfused-expert dispatch -------------------------------------------


def _reference_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """The dispatch loop before this change (one-hot mask + per-expert ``where``)."""
    final_hidden_states = torch.zeros_like(hidden_states)
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts)
        expert_mask = expert_mask.permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in expert_hit:
        expert_idx = expert_idx[0]
        if expert_idx == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]
        current_hidden_states = self.experts[expert_idx](current_state)
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
    return final_hidden_states


class _MLP(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.gate_proj = nn.Linear(d, h, bias=False)
        self.up_proj = nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)
        self.act_fn = F.silu

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("max_rows", [1 << 15, 20])
@pytest.mark.parametrize("n_tokens", [0, 1, 37])
def test_qwen35_expert_dispatch_matches_previous_loop(n_tokens, max_rows, dtype, monkeypatch):
    qwen35 = pytest.importorskip("auto_quant.modeling.fused_moe.qwen3_5_moe")
    monkeypatch.setattr(qwen35, "_MAX_ROWS", max_rows)
    torch.manual_seed(3)
    E, top_k, d = 8, 3, 16
    module = SimpleNamespace(num_experts=E, experts=nn.ModuleList(_MLP(d, 8) for _ in range(E)).to(dtype))
    hidden = torch.randn(n_tokens, d, dtype=dtype)
    logits = torch.randn(n_tokens, E)
    logits[:, 5] = -1e4  # an expert no token selects
    weights, index = torch.softmax(logits, -1).topk(top_k, dim=-1)
    weights = weights.to(dtype)

    def record(seen):
        def hook(_m, args):
            seen.append(args[0].clone())

        return hook

    outputs, inputs = [], []
    for forward in (_reference_experts_forward, qwen35.LinearQwen3_5MoeSparseMoeBlock.experts_forward):
        seen = []
        handles = [expert.gate_proj.register_forward_pre_hook(record(seen)) for expert in module.experts]
        with torch.no_grad():
            outputs.append(forward(module, hidden, index, weights))
        for handle in handles:
            handle.remove()
        inputs.append(seen)
    assert torch.equal(outputs[0], outputs[1])
    # Same experts, same token order: the expert Hessians see identical inputs.
    assert len(inputs[0]) == len(inputs[1])
    for a, b in zip(*inputs):
        assert torch.equal(a, b)
