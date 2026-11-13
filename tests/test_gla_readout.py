"""Exact Q/K integer-code refinement of Gated Linear Attention (``gla_readout_mse``).

Covers, on CPU:

* the chunked readout, decayed scan and K-side Gram statistics (recurrent
  Eqs. 9-10 and the chunked form) against explicit float64 sums;
* exhaustive W3 forward scoring of the parallel greedy solver: replaying the
  kernel's greedy steps and scoring every legal move of every column of the
  row by a direct causal pair-sum forward gives the same best moves, the same
  acceptance decisions, the same ``dL`` and the same codes (spec's synthetic
  configuration, step budgets, side orders, GQA, stored-weight rounding,
  biases; both Gram paths; every verification mode);
* every greedy step moves every active row once, within the step budget;
* threshold equality and zero curvature keep the code; traced runs (steps
  decided on the host) and untraced runs (the device solve of
  ``auto_quant.kernels.gla_greedy``) take the same decisions and report the
  same counters and losses; rank reduction and window grouping leave the
  decisions unchanged; the channel statistics reach the solver in float64
  without a host round trip;
* ``verify="code"`` re-scoring and ``verify="block"`` checks / rollbacks;
* the post-norm readout metric (``readout_metric="postnorm"``): the weighted / radial K statistics against
  explicit sums, exhaustive W3 scoring of the readout metric and of the normalized state term against
  explicit ``mu* P* diag(w^2) P*`` matrices and state recurrences, the metric as the first-order RMSNorm
  error, its invariance to rescaling, and its options;
* option resolution, the plain-PyTorch GLA model, the Phase-2 pipeline and the CLI.

With CUDA and Triton: the Triton and torch greedy backends give identical codes,
counters and losses end to end (``tests/test_gla_greedy.py`` checks the solver
itself against the NumPy loop it replaced).
"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

import auto_quant  # noqa: F401  (registers model_type "gla")
from auto_quant import GPTQConfig
from auto_quant.calibration import driver, qk_phase2
from auto_quant.config import QKRefineHParams, ReQuantHParams
from auto_quant.kernels import gla_readout as gr
from auto_quant.kernels.gla_greedy import triton_available
from auto_quant.kernels.gla_readout import (
    GLAReadoutData,
    GLAReadoutRefiner,
    decayed_scan,
    gla_chunk_readout,
    gla_readout_refine,
    k_block_statistics,
    k_block_statistics_recurrent,
    reference_readout,
)
from auto_quant.kernels.qk_refine import QKSide, resolve_gla_options, resolve_qk_objective
from auto_quant.modeling.gla import GLAConfig, GLAForCausalLM

F64 = torch.float64


# -- reference problems ------------------------------------------------------------------


def _problem(seed=314159, lengths=(7, 5), D=4, dk=2, dv=3, H=1, Hk=1, bits=3, storage=None, bias=False,
             zero_col=None):
    """Teacher and student with different inputs, values and gates; asymmetric W3 grid per row.

    Each sequence has one readout with zero loss weight whose write still
    updates the state; shorter sequences are padded with ``v = 0, mu = 0``.
    The data carry an output RMSNorm (``eps = 1e-3``, a random positive affine
    weight) and the teacher query energy, which only the post-norm metric uses.
    """
    gen = torch.Generator().manual_seed(seed)
    S, T = len(lengths), max(lengths)

    def r(*shape):
        return torch.randn(*shape, generator=gen, dtype=F64)

    X, Xt = r(S, T, D), r(S, T, D)
    if zero_col is not None:
        X[..., zero_col] = 0
    v, vt = r(S, T, Hk, dv), r(S, T, Hk, dv)
    glog = F.logsigmoid(r(S, T, Hk, dk) + 1.0)
    gt = F.logsigmoid(r(S, T, Hk, dk) + 1.0)
    mu = torch.ones(S, T, dtype=F64)
    for s, n in enumerate(lengths):
        v[s, n:] = 0
        vt[s, n:] = 0
        mu[s, n:] = 0
        mu[s, n // 2] = 0
    Wq, Wk = r(H * dk, D), r(Hk * dk, D)
    maxq = 2 ** bits - 1

    def grid(W):
        lo, hi = W.min(1, keepdim=True).values, W.max(1, keepdim=True).values
        scale = ((hi - lo) / maxq).expand_as(W).contiguous()
        zero = torch.round(-lo / scale[:, :1]).expand_as(W).contiguous()
        return torch.clamp(torch.round(W / scale) + zero, 0, maxq).to(torch.int64), scale, zero

    bq = r(H * dk) if bias else None
    bk = r(Hk * dk) if bias else None
    norm_weight = 0.5 + torch.rand(dv, generator=gen, dtype=F64)
    qs = QKSide(*grid(Wq), H, dk, bias=bq, storage_dtype=storage)
    ks = QKSide(*grid(Wk), Hk, dk, bias=bk, storage_dtype=storage)
    scale = dk ** -0.5
    g = H // Hk
    qt = (Xt @ Wq.t() + (0 if bq is None else bq)).view(S, T, H, dk)
    kt = (Xt @ Wk.t() + (0 if bk is None else bk)).view(S, T, Hk, dk)
    target = reference_readout(qt, kt.repeat_interleave(g, 2), vt.repeat_interleave(g, 2),
                               gt.repeat_interleave(g, 2), scale)
    data = GLAReadoutData(X, v, glog, target, scale, mu, kt, vt, gt, norm_eps=1e-3, norm_weight=norm_weight,
                          teacher_q_energy=qt.pow(2).sum(-1).mean((0, 1)))
    return qs, ks, data, maxq


def _stored(side: QKSide) -> torch.Tensor:
    W = side.dequant(F64)
    return W if side.storage_dtype is None else W.to(side.storage_dtype).to(F64)


def _ref_readout(qs, ks, data) -> torch.Tensor:
    """The student readout ``[S, T, H, dv]`` by the explicit causal pair sum on the stored weights."""
    S, T, _ = data.X.shape
    H, Hk, dk = qs.n_heads, ks.n_heads, qs.head_dim
    g = H // Hk
    q = (data.X @ _stored(qs).t() + (0 if qs.bias is None else qs.bias)).view(S, T, H, dk)
    k = (data.X @ _stored(ks).t() + (0 if ks.bias is None else ks.bias)).view(S, T, Hk, dk)
    return reference_readout(q, k.repeat_interleave(g, 2), data.v.repeat_interleave(g, 2),
                             data.glog.repeat_interleave(g, 2), data.scale)


def _head_mu(data, H) -> torch.Tensor:
    S, T = data.X.shape[:2]
    return data.mu if data.mu.dim() == 3 else data.mu.unsqueeze(-1).expand(S, T, H)


def _ref_loss(qs, ks, data) -> float:
    """Eq. 1 by the explicit causal pair sum on the stored weights."""
    o = _ref_readout(qs, ks, data)
    mu = _head_mu(data, qs.n_heads)
    return float(((data.target - o) ** 2).sum(-1).mul(mu).sum() / (mu.sum() * data.v.shape[-1]))


def _replay(qs, ks, data, trace, maxq, tau, radius, loss=None):
    """Exhaustive W3 forward scoring of the kernel's greedy steps.

    Each record is one row's greedy step. Every legal move of every column of
    that row (codes on the grid, steps ``-R..-1, 1..R``) is scored by ``loss``
    (default :func:`_ref_loss`) at the replayed state; the best one (first
    minimum over columns, then over the candidate order) is committed only when
    it lowers the loss by more than ``tau``. Moves that change nothing (a zero
    curvature column) are not moves for the kernel and are skipped. Rows of one
    channel write different heads, so replaying a step's rows one after another
    scores each of them at the state the kernel saw. Returns ``(max |dL_kernel -
    dL_direct|, mismatches, accepted per side)``; codes end in the replayed state.
    """
    worst, mismatches, accepted = 0.0, 0, {"q": 0, "k": 0}
    steps = [s for s in range(-radius, radius + 1) if s]
    score = loss or _ref_loss
    for rec in trace:
        sd = qs if rec["side"] == "q" else ks
        row = rec["row"]
        L0 = score(qs, ks, data)
        kernel = {(col, s): g for col, cands in rec["candidates"].items() for s, g in cands.items()}
        gains = {}
        for col in range(sd.W_int.shape[1]):
            n0 = int(sd.W_int[row, col])
            for s in steps:
                if 0 <= n0 + s <= maxq:
                    sd.W_int[row, col] = n0 + s
                    gain = score(qs, ks, data) - L0
                    if (col, s) in kernel or abs(gain) > 1e-12:
                        gains[(col, s)] = gain
            sd.W_int[row, col] = n0
        best = min(gains, key=lambda m: (gains[m], m[0], steps.index(m[1]))) if gains else None
        accept = best is not None and gains[best] < -tau
        if set(kernel) != set(gains) or rec["accepted"] != accept or (
                gains and (rec["col"], rec["step"]) != best):
            mismatches += 1
        worst = max([worst] + [abs(kernel[m] - gains[m]) for m in gains if m in kernel])
        if accept:
            sd.W_int[row, best[0]] += best[1]
            accepted[rec["side"]] += 1
    return worst, mismatches, accepted


def _run(qs, ks, data, maxq, **kw):
    options = dict(min_int=0, max_int=maxq, radius=7, tau=1e-12, verify="none", dtype=F64, chunk=3)
    options.update(kw)
    return gla_readout_refine(qs, ks, data, **options)


CONFIGS = {
    "spec": dict(),
    "one_sweep": dict(num_sweeps=1),
    "kq": dict(order="kq"),
    "gqa": dict(H=2, Hk=1, D=5),
    "fp16_storage": dict(storage=torch.float16),
    "bias": dict(bias=True, D=6, H=2, Hk=2),
}


def _split(cfg):
    cfg = dict(cfg)
    run = {key: cfg.pop(key) for key in ("num_sweeps", "order") if key in cfg}
    return cfg, run


# -- primitives ----------------------------------------------------------------------------


@pytest.mark.parametrize("chunk", [1, 3, 4, 32])
def test_chunked_readout_matches_the_explicit_pair_sum(chunk):
    gen = torch.Generator().manual_seed(0)
    B, T, H, dk, dv = 3, 11, 2, 3, 4
    q, k = torch.randn(B, T, H, dk, generator=gen, dtype=F64), torch.randn(B, T, H, dk, generator=gen, dtype=F64)
    v = torch.randn(B, T, H, dv, generator=gen, dtype=F64)
    glog = F.logsigmoid(torch.randn(B, T, H, dk, generator=gen, dtype=F64))
    glog[0, 4, 1] = -float("inf")  # a zero gate: the state is cleared, then written
    ref = reference_readout(q, k, v, glog.clamp_min(gr.GLOG_FLOOR), 0.37)
    out = gla_chunk_readout(q, k, v, glog, 0.37, chunk=chunk, max_elements=64)  # forces batch splits
    assert out.dtype == F64
    assert torch.allclose(out, ref, rtol=0, atol=1e-12)
    out32 = gla_chunk_readout(q.float(), k.float(), v.float(), glog.float(), 0.37, chunk=chunk)
    assert out32.dtype == torch.float32 and torch.allclose(out32.double(), ref, atol=1e-4)


@pytest.mark.parametrize("chunk", [1, 2, 5, 64])
def test_decayed_scan_matches_the_recurrence(chunk):
    gen = torch.Generator().manual_seed(1)
    glog = F.logsigmoid(torch.randn(2, 3, 13, generator=gen, dtype=F64))
    x = torch.randn(2, 3, 13, 4, generator=gen, dtype=F64)
    h = torch.zeros(2, 3, 4, dtype=F64)
    ref = []
    for t in range(13):
        h = glog[..., t, None].exp() * h + x[..., t, :]
        ref.append(h)
    assert torch.allclose(decayed_scan(glog, x, chunk), torch.stack(ref, -2), rtol=0, atol=1e-13)


@pytest.mark.parametrize("postnorm", [False, True])
@pytest.mark.parametrize("chunk", [1, 3, 64])
def test_k_statistics_match_direct_sums_over_explicit_state_directions(chunk, postnorm):
    """Eqs. 9-10; ``postnorm``: with the value weight ``w2`` (``U^T diag(w2) U``) and the radial part
    ``-sum s (F_o F_a^T + F_a F_o^T)``, ``F = U^T A`` per token and query head (two heads per KV head)."""
    gen = torch.Generator().manual_seed(2)
    S, T, G, dv, b = 2, 9, 2, 3, 4
    glog = F.logsigmoid(torch.randn(S, T, G, generator=gen, dtype=F64))
    v = torch.randn(S, T, G, dv, generator=gen, dtype=F64)
    xi = torch.randn(S, T, b, generator=gen, dtype=F64)
    w = torch.rand(S, T, G, generator=gen, dtype=F64)
    rr = torch.randn(S, T, G, dv, generator=gen, dtype=F64)
    w2 = radial = None
    D = torch.eye(dv, dtype=F64)
    if postnorm:
        w2 = 0.5 + torch.rand(dv, generator=gen, dtype=F64)
        D = torch.diag(w2)
        radial = (torch.randn(S, T, G, 2, dv, generator=gen, dtype=F64),
                  torch.randn(S, T, G, 2, dv, generator=gen, dtype=F64), torch.rand(S, T, G, 2, generator=gen, dtype=F64))
    alpha = glog.exp()
    G_ref = torch.zeros(G, b, dtype=F64)
    H_ref = torch.zeros(G, b, b, dtype=F64)
    for s in range(S):
        for t in range(T):
            # U_t = sum_(u<=t) prod_(l=u+1..t) alpha_l v_u xi_u^T, built from scratch per token.
            U = torch.zeros(G, dv, b, dtype=F64)
            for u in range(t + 1):
                decay = alpha[s, u + 1:t + 1].prod(0)
                U += decay[:, None, None] * v[s, u][:, :, None] * xi[s, u][None, None, :]
            G_ref += torch.einsum("gdb,gd->gb", U, rr[s, t])
            H_ref += w[s, t][:, None, None] * U.transpose(-1, -2) @ D @ U
            if radial is not None:
                F_o, F_a = (torch.einsum("gdb,ghd->ghb", U, A[s, t]) for A in radial[:2])
                X = torch.einsum("gh,ghb,ghc->gbc", radial[2][s, t], F_o, F_a)
                H_ref -= X + X.transpose(-1, -2)
    for G_out, H_out in (k_block_statistics_recurrent(glog, v, xi, w, rr, w2, radial),
                         k_block_statistics(glog, v, xi, w, rr, chunk=chunk, w2=w2, radial=radial)):
        assert torch.allclose(G_out, G_ref, rtol=0, atol=1e-12)
        assert torch.allclose(H_out, H_ref, rtol=0, atol=1e-12)


# -- exhaustive W3 scoring ------------------------------------------------------------------


@pytest.mark.parametrize("gram", ["recurrent", "chunked"])
def test_spec_synthetic_check_matches_exhaustive_w3_scoring(gram):
    """Section 7's configuration: lengths 7 and 5, D=4, dk=2, dv=3, seed 314159, tau=1e-12."""
    qs, ks, data, maxq = _problem()
    start = qs.W_int.clone(), ks.W_int.clone()
    res = _run(qs, ks, data, maxq, gram=gram, trace=True)
    final = qs.W_int.clone(), ks.W_int.clone()
    trace = res["trace"]
    # every greedy step scores all 7 other W3 codes of all 4 columns of the row
    assert trace and all(sorted(r["candidates"]) == [0, 1, 2, 3] for r in trace)
    assert all(len(steps) == 7 for r in trace for steps in r["candidates"].values())
    assert res["strategy"] == "parallel_greedy" and res["num_sweeps"] == 4
    qs.W_int.copy_(start[0])
    ks.W_int.copy_(start[1])
    worst, mismatches, accepted = _replay(qs, ks, data, trace, maxq, 1e-12, 7)
    assert mismatches == 0 and worst < 1e-11
    assert accepted["q"] > 0 and accepted["k"] > 0
    assert torch.equal(qs.W_int, final[0]) and torch.equal(ks.W_int, final[1])
    assert res["loss_after"] < res["loss_before"]
    assert abs(res["loss_after"] - _ref_loss(qs, ks, data)) < 1e-12
    assert all(abs(side["drift"]) < 1e-11 for side in res["sides"])


@pytest.mark.parametrize("verify", ["none", "block", "code"])
@pytest.mark.parametrize("gram", ["recurrent", "chunked"])
@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_every_configuration_matches_exhaustive_w3_scoring(name, gram, verify):
    cfg, run = _split(CONFIGS[name])
    qs, ks, data, maxq = _problem(**cfg)
    start = qs.W_int.clone(), ks.W_int.clone()
    res = _run(qs, ks, data, maxq, gram=gram, verify=verify, trace=True, **run)
    final = qs.W_int.clone(), ks.W_int.clone()
    qs.W_int.copy_(start[0])
    ks.W_int.copy_(start[1])
    worst, mismatches, accepted = _replay(qs, ks, data, res["trace"], maxq, 1e-12, 7)
    assert mismatches == 0 and worst < 1e-10
    assert torch.equal(qs.W_int, final[0]) and torch.equal(ks.W_int, final[1])
    assert accepted == {side: res["stats"][side]["accepted"] for side in "qk"}
    stats = res["stats"]
    assert sum(stats[s]["block_rollbacks"] for s in "qk") == 0
    if verify == "block":
        assert sum(stats[s]["block_checks"] for s in "qk") > 0
        assert all(abs(side["block_tracked_gap"]) < 1e-10 for side in res["sides"])


def _per_head_mu(data, H, seed=7):
    gen = torch.Generator().manual_seed(seed)
    S, T = data.mu.shape
    return data.mu.unsqueeze(-1) * (0.1 + 3 * torch.rand(S, T, H, generator=gen, dtype=F64))


@pytest.mark.parametrize("verify", ["none", "block", "code"])
@pytest.mark.parametrize("name", ["spec", "gqa", "bias", "kq"])
def test_per_head_loss_weights_match_exhaustive_w3_scoring(name, verify):
    cfg, run = _split(CONFIGS[name])
    qs, ks, data, maxq = _problem(**cfg)
    data.mu = _per_head_mu(data, qs.n_heads)
    start = qs.W_int.clone(), ks.W_int.clone()
    res = _run(qs, ks, data, maxq, verify=verify, trace=True, **run)
    final = qs.W_int.clone(), ks.W_int.clone()
    qs.W_int.copy_(start[0])
    ks.W_int.copy_(start[1])
    worst, mismatches, accepted = _replay(qs, ks, data, res["trace"], maxq, 1e-12, 7)
    assert mismatches == 0 and worst < 1e-10
    assert torch.equal(qs.W_int, final[0]) and torch.equal(ks.W_int, final[1])
    assert accepted == {side: res["stats"][side]["accepted"] for side in "qk"}
    assert sum(accepted.values()) > 0
    assert abs(res["loss_after"] - _ref_loss(qs, ks, data)) < 1e-10


def test_per_head_weights_equal_over_heads_take_the_per_token_decisions():
    cfg, run = _split(CONFIGS["gqa"])
    outs = []
    for expand in (False, True):
        qs, ks, data, maxq = _problem(**cfg)
        if expand:
            data.mu = data.mu.unsqueeze(-1).expand(*data.mu.shape, qs.n_heads).clone()
        res = _run(qs, ks, data, maxq, **run)
        outs.append((qs.W_int.clone(), ks.W_int.clone(), res["stats"], res["loss_after"]))
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])
    assert outs[0][2] == outs[1][2] and abs(outs[0][3] - outs[1][3]) < 1e-12


def test_misshaped_loss_weights_are_rejected():
    qs, ks, data, maxq = _problem(H=2, Hk=1, D=5)
    data.mu = data.mu.unsqueeze(-1).expand(*data.mu.shape, 3).clone()
    with pytest.raises(ValueError, match="mu shaped"):
        _run(qs, ks, data, maxq)


@pytest.mark.parametrize("metric", ["prenorm", "postnorm"])
@pytest.mark.parametrize("verify", ["none", "block"])
@pytest.mark.parametrize("name", ["gqa", "one_sweep", "fp16_storage"])
def test_trace_and_untraced_runs_take_identical_decisions(name, verify, metric):
    """Traced steps are decided on the host one step at a time; untraced channels run the device solve (row by
    row, counters and model loss rebuilt in step order). Both give the same codes, counters and losses."""
    cfg, run = _split(CONFIGS[name])
    results = []
    for trace in (False, True):
        qs, ks, data, maxq = _problem(**cfg)
        res = _run(qs, ks, data, maxq, trace=trace, verify=verify, readout_metric=metric, **run)
        results.append((qs.W_int.clone(), ks.W_int.clone(), res))
    (q0, k0, r0), (q1, k1, r1) = results
    assert torch.equal(q0, q1) and torch.equal(k0, k1)
    assert r0["stats"] == r1["stats"] and r0["loss_after"] == r1["loss_after"]
    assert [s["model_after"] for s in r0["sides"]] == [s["model_after"] for s in r1["sides"]]
    assert r0["greedy_backend"] == r1["greedy_backend"] == "torch"  # CPU: the torch backend
    assert sum(r0["stats"][s]["accepted"] for s in "qk") > 0


def test_channel_statistics_reach_the_solver_in_float64_on_the_device():
    """``G`` / ``H`` are converted, reduced and divided by ``C`` as tensors on the solver device (no NumPy)."""
    qs, ks, data, maxq = _problem(H=2, Hk=1, D=5)
    seen = []

    def reduce(t):
        seen.append((t.dtype, t.device.type))
        return t

    fetched = []
    fetch = GLAReadoutRefiner._fetch

    def spy(self, Gv, Hm):
        G, HT = fetch(self, Gv, Hm)
        fetched.append((G, HT, Gv, Hm, torch.tensor(self.C, dtype=F64)))
        return G, HT

    with patch.object(GLAReadoutRefiner, "_fetch", spy):
        _run(qs, ks, data, maxq, dtype=torch.float32, reduce=reduce)
    assert fetched and (F64, "cpu") in seen
    for G, HT, Gv, Hm, C in fetched:  # float32 sums -> float64 (exact), / C, H transposed for row access
        assert G.dtype == HT.dtype == F64 and HT.is_contiguous()
        assert torch.equal(G, Gv.double() / C) and torch.equal(HT, (Hm.double() / C).transpose(1, 2))


@pytest.mark.parametrize("num_sweeps", [1, 4])
def test_every_greedy_step_moves_every_active_row_within_the_budget(num_sweeps):
    """ReQuant's parallel greedy: per channel, each step moves every row still descending once; a row's
    rejected best move retires it; at most ``num_sweeps * D`` steps."""
    qs, ks, data, maxq = _problem(seed=11, lengths=(9, 6, 8), D=6, dk=3, dv=4, H=2, Hk=1)
    D = data.X.shape[-1]
    res = _run(qs, ks, data, maxq, radius=1, num_sweeps=num_sweeps, trace=True)
    for side in "qk":
        records = [r for r in res["trace"] if r["side"] == side]
        steps = 0
        for channel in sorted({r["channel"] for r in records}):
            per_row = {}
            for r in records:
                if r["channel"] == channel:
                    per_row.setdefault(r["head"], []).append(r["accepted"])
            for decisions in per_row.values():  # accepted moves, then at most one rejection that retires the row
                n = decisions.count(True)
                assert decisions[:n] == [True] * n and len(decisions) <= n + 1 and n <= num_sweeps * D
            steps += max(d.count(True) for d in per_row.values())
        stats = res["stats"][side]
        assert stats["steps"] == steps and stats["accepted"] == sum(r["accepted"] for r in records)
        assert stats["retired"] == sum(not r["accepted"] for r in records)
    assert res["num_sweeps"] == num_sweeps


@pytest.mark.parametrize("metric", ["prenorm", "postnorm"])
def test_window_groups_of_the_k_statistics_take_the_same_decisions(metric):
    outs = []
    for limit in (gr.STAT_MAX_ELEMENTS, 1):  # all windows at once / one window at a time
        qs, ks, data, maxq = _problem(**DP_PROBLEM)
        with patch.object(gr, "STAT_MAX_ELEMENTS", limit), patch.object(gr, "STATE_MAX_ELEMENTS", max(1, limit)):
            res = _run(qs, ks, data, maxq, state_lambda=0.4, readout_metric=metric)
        outs.append((qs.W_int.clone(), ks.W_int.clone(), res))
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])
    assert outs[1][2]["loss_after"] == pytest.approx(outs[0][2]["loss_after"], rel=1e-12)
    assert outs[0][2]["stats"]["k"]["accepted"] > 0


def test_threshold_equality_keeps_the_code():
    qs, ks, data, maxq = _problem()
    trace = _run(qs, ks, data, maxq, tau=0.0, trace=True)["trace"]
    first = next(i for i, rec in enumerate(trace) if rec["accepted"])
    gain = trace[first]["gain"]  # every earlier step was rejected, so a larger tau reaches the same state
    for tau, accepted in ((-gain, False), (math.nextafter(-gain, 0.0), True)):
        qs, ks, data, maxq = _problem()
        rec = _run(qs, ks, data, maxq, tau=tau, trace=True)["trace"][first]
        assert rec["gain"] == gain and rec["accepted"] is accepted


def test_zero_curvature_keeps_the_code():
    qs, ks, data, maxq = _problem(D=5, zero_col=2)
    q0, k0 = qs.W_int.clone(), ks.W_int.clone()
    trace = _run(qs, ks, data, maxq, tau=0.0, trace=True)["trace"]
    assert trace and all(2 not in rec["candidates"] and rec["col"] != 2 for rec in trace)
    assert any(rec["accepted"] for rec in trace)
    assert torch.equal(qs.W_int[:, 2], q0[:, 2]) and torch.equal(ks.W_int[:, 2], k0[:, 2])


def test_rank_reduction_takes_the_same_decisions():
    outs = []
    for reduce in (None, lambda t: 2 * t):
        qs, ks, data, maxq = _problem(H=2, Hk=1, D=5)
        res = _run(qs, ks, data, maxq, verify="block", reduce=reduce)
        outs.append((qs.W_int.clone(), ks.W_int.clone(), res))
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])
    assert outs[1][2]["C"] == 2 * outs[0][2]["C"]
    assert outs[1][2]["loss_after"] == pytest.approx(outs[0][2]["loss_after"], rel=1e-12)


# -- verification -----------------------------------------------------------------------------


def test_code_verification_rescoring_matches_exhaustive_scoring():
    """A huge bound marks every greedy step uncertain: each is decided by the deployed forward."""
    cfg, run = _split(CONFIGS["gqa"])
    qs, ks, data, maxq = _problem(**cfg)
    start = qs.W_int.clone(), ks.W_int.clone()
    res = _run(qs, ks, data, maxq, verify="code", bound_factor=1e30, trace=True, **run)
    stats = res["stats"]
    assert stats["q"]["verified"] == stats["q"]["scored"] > 0 and stats["k"]["verified"] == stats["k"]["scored"] > 0
    assert stats["q"]["verify_flips"] == stats["k"]["verify_flips"] == 0
    assert all(rec["decided_by"] in ("verified", "no_move") for rec in res["trace"])
    final = qs.W_int.clone(), ks.W_int.clone()
    qs.W_int.copy_(start[0])
    ks.W_int.copy_(start[1])
    worst, mismatches, _ = _replay(qs, ks, data, res["trace"], maxq, 1e-12, 7)
    assert mismatches == 0 and worst < 1e-10
    assert torch.equal(qs.W_int, final[0]) and torch.equal(ks.W_int, final[1])


def test_block_verification_rolls_back_channels_the_deployed_forward_rejects():
    """With the model's gradient negated, every row's moves of a channel raise the deployed loss."""
    qs, ks, data, maxq = _problem(H=2, Hk=1, D=5)
    q0, k0 = qs.W_int.clone(), ks.W_int.clone()
    fetch = GLAReadoutRefiner._fetch

    def negated(self, Gv, Hm):
        G, H = fetch(self, Gv, Hm)
        return -G, H

    with patch.object(GLAReadoutRefiner, "_fetch", negated):
        res = _run(qs, ks, data, maxq, verify="block", tau=0.0)
    stats = res["stats"]
    assert sum(stats[s]["block_rollbacks"] for s in "qk") > 0
    assert sum(stats[s]["accepted"] for s in "qk") == 0
    assert stats["q"]["rolled_back_moves"] + stats["k"]["rolled_back_moves"] > 0
    assert torch.equal(qs.W_int, q0) and torch.equal(ks.W_int, k0)
    assert res["sides"][-1]["deployed_after"] == pytest.approx(res["loss_before"], rel=1e-12)


def test_block_verification_judges_each_row_on_its_own_heads():
    """One forward checks every row of a channel: row 0 (gradient negated) is rolled back, row 1 is kept."""
    qs, ks, data, maxq = _problem(H=2, Hk=2, D=6)
    q0, k0 = qs.W_int.clone(), ks.W_int.clone()
    fetch = GLAReadoutRefiner._fetch

    def first_negated(self, Gv, Hm):
        G, H = fetch(self, Gv, Hm)
        G[0] = -G[0]
        return G, H

    with patch.object(GLAReadoutRefiner, "_fetch", first_negated):
        res = _run(qs, ks, data, maxq, verify="block", tau=0.0)
    dk = qs.W_int.shape[0] // 2
    for side, start in ((qs, q0), (ks, k0)):
        assert torch.equal(side.W_int[:dk], start[:dk])  # head 0: every channel rolled back
    assert not torch.equal(qs.W_int[dk:], q0[dk:]) or not torch.equal(ks.W_int[dk:], k0[dk:])
    stats = res["stats"]
    assert all(stats[s]["block_rollbacks"] > 0 for s in "qk")
    assert sum(stats[s]["accepted"] for s in "qk") > 0
    # The kept heads' forwards became the cached readout and residual: no drift from a fresh forward.
    assert all(abs(side["block_tracked_gap"]) < 1e-10 for side in res["sides"])
    assert res["sides"][-1]["deployed_after"] < res["loss_before"]


def test_float32_block_run_lowers_the_deployed_loss():
    cfg, run = _split(CONFIGS["bias"])
    qs, ks, data, maxq = _problem(**cfg)
    data32 = GLAReadoutData(*(t.float() for t in (data.X, data.v, data.glog, data.target)), data.scale,
                            data.mu.float())
    res = gla_readout_refine(qs, ks, data32, min_int=0, max_int=maxq, radius=2, dtype=torch.float32, **run)
    assert res["verify"] == "block" and res["sides"][-1]["deployed_after"] < res["loss_before"]
    assert _ref_loss(qs, ks, data) < _ref_loss(*_problem(**cfg)[:3])


def _to_device(qs, ks, data, device):
    def move(t):
        return None if t is None else t.to(device)

    sides = [QKSide(move(sd.W_int), move(sd.scale), move(sd.zero), sd.n_heads, sd.head_dim, bias=move(sd.bias),
                    storage_dtype=sd.storage_dtype) for sd in (qs, ks)]
    data = GLAReadoutData(move(data.X), move(data.v), move(data.glog), move(data.target), data.scale, move(data.mu),
                          move(data.teacher_k), move(data.teacher_v), move(data.teacher_glog), norm_eps=data.norm_eps,
                          norm_weight=move(data.norm_weight), teacher_q_energy=data.teacher_q_energy)
    return sides[0], sides[1], data


@pytest.mark.skipif(not (torch.cuda.is_available() and triton_available(torch.device("cuda"))),
                    reason="needs a CUDA device and the triton package")
@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("options", [dict(verify="none"), dict(verify="block"),
                                     dict(verify="block", state_lambda=0.4, order="kq"),
                                     dict(verify="block", state_lambda=0.4, readout_metric="postnorm")])
def test_triton_and_torch_greedy_backends_take_identical_decisions_on_cuda(options, dtype):
    outs = []
    for backend in ("torch", "triton"):
        qs, ks, data, maxq = _problem(**DP_PROBLEM)
        qs, ks, data = _to_device(qs, ks, data, "cuda")
        res = _run(qs, ks, data, maxq, backend=backend, dtype=dtype, radius=2, **options)
        outs.append((qs.W_int.cpu(), ks.W_int.cpu(), res))
    (q0, k0, r0), (q1, k1, r1) = outs
    assert r0["greedy_backend"] == "torch" and r1["greedy_backend"] == "triton"
    assert "greedy_backend_notes" not in r1  # the run-time check found Triton identical
    assert torch.equal(q0, q1) and torch.equal(k0, k1)
    assert r0["stats"] == r1["stats"] and r0["loss_after"] == r1["loss_after"]
    assert [s["model_after"] for s in r0["sides"]] == [s["model_after"] for s in r1["sides"]]
    assert sum(r0["stats"][s]["accepted"] for s in "qk") > 0


# -- options ------------------------------------------------------------------------------------


def test_option_resolution_defaults_and_rejections():
    opts = resolve_gla_options("gla_readout_mse")
    assert (opts.order, opts.tau, opts.verify, opts.bound_factor, opts.readout_metric) == (
        "qk", 0.0, "block", 16.0, "prenorm")
    assert resolve_gla_options("gla_readout_mse", readout_metric="PostNorm").readout_metric == "postnorm"
    assert resolve_gla_options("gla_readout_mse", readout_metric="postnorm", verify="none").verify == "none"
    assert resolve_gla_options("attention_kl") is None
    with pytest.raises(ValueError):
        resolve_gla_options("attention_kl", tau=0.1)
    with pytest.raises(ValueError, match="readout_metric apply only"):
        resolve_gla_options("attention_kl", readout_metric="postnorm")
    for bad in (dict(order="qq"), dict(tau=-1.0), dict(tau=float("nan")), dict(verify="all"),
                dict(bound_factor=-1.0), dict(readout_metric="logits"),
                dict(readout_metric="postnorm", verify="code")):
        with pytest.raises(ValueError):
            resolve_gla_options("gla_readout_mse", **bad)
    assert resolve_qk_objective("gla_readout_mse").objective == "gla_readout_mse"
    with pytest.raises(ValueError):
        resolve_qk_objective("gla_readout_mse", topk=8)
    qs, ks, data, maxq = _problem()
    for bad in (dict(order="x"), dict(verify="x"), dict(gram="x"), dict(tau=-1.0), dict(num_sweeps=0),
                dict(radius=0), dict(max_int=1), dict(min_int=5, max_int=4)):
        with pytest.raises(ValueError):  # max_int=1: the start codes lie outside the code range
            GLAReadoutRefiner(qs, ks, data, **dict(dict(min_int=0, max_int=maxq), **bad))
    with pytest.raises(TypeError):  # the fixed-order sweep's column blocks are gone
        GLAReadoutRefiner(qs, ks, data, min_int=0, max_int=maxq, block=8)
    with pytest.raises(ValueError, match="greedy backend must be one of"):
        GLAReadoutRefiner(qs, ks, data, min_int=0, max_int=maxq, backend="numpy")
    with pytest.raises(ValueError, match="needs a CUDA device"):  # CPU data
        GLAReadoutRefiner(qs, ks, data, min_int=0, max_int=maxq, backend="triton")
    assert GLAReadoutRefiner(qs, ks, data, min_int=0, max_int=maxq).backend == "torch"


# -- GLA model ------------------------------------------------------------------------------------


def _gla(seed=0, layers=2, kv_heads=None, **kw):
    config = GLAConfig(hidden_size=32, num_heads=2, num_kv_heads=kv_heads, num_hidden_layers=layers,
                       vocab_size=64, hidden_ratio=2, tie_word_embeddings=True, **kw)
    torch.manual_seed(seed)
    model = GLAForCausalLM(config).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.attn.q_proj.weight.mul_(8)
            layer.attn.k_proj.weight.mul_(8)
    return model


@pytest.mark.parametrize("kv_heads", [None, 1])
def test_gla_model_readout_matches_the_pair_sum_and_round_trips(kv_heads, tmp_path):
    from transformers import AutoModelForCausalLM

    model = _gla(kv_heads=kv_heads)
    ids = torch.randint(3, 64, (2, 9), generator=torch.Generator().manual_seed(4))
    attn = model.model.layers[0].attn
    X = model.model.layers[0].attn_norm(model.model.embeddings(ids))
    q, k, v, g = attn.streams(X, dtype=F64)
    rep = attn.num_kv_groups
    ref = reference_readout(q, *(t.repeat_interleave(rep, 2) for t in (k, v, g)), attn.scale)
    assert torch.allclose(attn.readout(X).double(), ref, atol=1e-5)
    out = model(input_ids=ids, labels=ids)
    assert torch.isfinite(out.loss)
    model.save_pretrained(tmp_path)
    again = AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    assert type(again) is GLAForCausalLM
    assert torch.equal(again.lm_head.weight, again.model.embeddings.weight)
    assert torch.allclose(again(input_ids=ids).logits, out.logits, atol=1e-6)


@pytest.mark.parametrize("option", [dict(use_short_conv=True), dict(feature_map="relu"), dict(use_gv=True),
                                    dict(use_gk=False), dict(attn={"layers": [0]}), dict(hidden_act="gelu")])
def test_unsupported_gla_options_raise(option):
    with pytest.raises(NotImplementedError):
        _gla(**option)


# -- Phase-2 pipeline ------------------------------------------------------------------------------


def _config(objective="gla_readout_mse", **qk):
    return GPTQConfig(
        bits=3, sym=False, group_size=-1, act_order=False, clip_scale_search=False, use_requant=True,
        requant=ReQuantHParams(num_sweeps=2, qk=QKRefineHParams(mode="alternating", objective=objective, **qk)),
    )


def _batches(n=6, T=12):
    ids = torch.randint(3, 64, (n, T), generator=torch.Generator().manual_seed(1))
    return [ids[i:i + 1] for i in range(n)]


@pytest.mark.parametrize("verify,metric", [("block", None), ("code", None), ("block", "postnorm"),
                                           ("none", "postnorm")])
def test_phase2_pipeline_refines_gla_q_k_on_their_grids(verify, metric):
    model = _gla()
    records = {}
    solve = qk_phase2.GLAReadoutStep.solve

    def spy(step, q_quantizer, k_quantizer):
        before = step.q_lin.weight.detach().clone(), step.k_lin.weight.detach().clone()
        stats = solve(step, q_quantizer, k_quantizer)
        records[step.layer_idx] = (before, (step.q_lin.weight.detach().clone(), step.k_lin.weight.detach().clone()),
                                   dict(stats), q_quantizer, k_quantizer)
        return stats

    with patch.object(qk_phase2.GLAReadoutStep, "solve", spy):
        driver.run_gptq_family(model, _config(verify=verify, rounds=2, readout_metric=metric), _batches(),
                               device="cpu", seqlen=12)
    assert sorted(records) == [0, 1]
    for before, after, stats, qq, kq in records.values():
        assert stats["objective"] == "gla_readout_mse" and stats["verify"] == verify
        assert stats["strategy"] == "parallel_greedy" and stats["num_sweeps"] == 2
        assert stats["readout_metric"] == (metric or "prenorm")
        text = qk_phase2.describe(stats)
        assert "parallel_greedy" in text and f"metric={metric or 'prenorm'}" in text
        # the layer's output RMSNorm reaches the kernel: the exact post-norm MSE is reported under either metric
        assert "exact post-norm MSE" in text and all("postnorm_after" in s for s in stats["sides"])
        assert stats["postnorm_mse_after"] == stats["sides"][-1]["postnorm_after"]
        assert stats["mapping_error"] < 1e-5
        if metric is None:
            assert stats["sides"][-1]["deployed_after"] < stats["loss_before"]
            assert not torch.equal(before[0], after[0]) or not torch.equal(before[1], after[1])
        else:  # the deployed metric decides every kept move (block), or the exact quadratic does (none)
            assert stats["sides"][-1]["deployed_after"] <= stats["loss_before"] * (1 + 1e-5)
        for W, quantizer in ((after[0], qq), (after[1], kq)):
            side, _ = qk_phase2.side_on_grid(W, quantizer, 1, W.shape[0], bias=None, norm=None, device="cpu",
                                             name="w")
            assert torch.allclose(side.dequant(torch.float32), W, atol=1e-6)


def test_pipeline_solve_waits_for_the_gate_projections_and_precedes_o_proj():
    """The student gates the solver uses are the deployed (quantized) ones; o_proj statistics see refined q / k."""
    model = _gla(layers=1)
    fp_o = model.model.layers[0].attn.o_proj.weight.detach().clone()
    events, seen = [], {}
    solve = qk_phase2.GLAReadoutStep.solve
    group = driver._solve_serial_group

    def spy_solve(step, *args):
        attn = step.pair.attn
        seen["gk"] = [attn.gk_proj[i].weight.detach().clone() for i in (0, 1)]
        seen["o"] = attn.o_proj.weight.detach().clone()
        events.append("qk_solve")
        return solve(step, *args)

    def spy_group(session, policy, block, names):
        events.append(tuple(names))
        return group(session, policy, block, names)

    with patch.object(qk_phase2.GLAReadoutStep, "solve", spy_solve), patch.object(driver, "_solve_serial_group",
                                                                                   spy_group):
        driver.run_gptq_family(model, _config(), _batches(), device="cpu", seqlen=12)
    attn = model.model.layers[0].attn
    assert all(torch.equal(w, attn.gk_proj[i].weight) for i, w in enumerate(seen["gk"]))  # final gates
    assert torch.equal(seen["o"], fp_o) and not torch.equal(attn.o_proj.weight, fp_o)  # o_proj quantized later
    # The pending solve runs when the o_proj group starts, before that group's statistics forward.
    solve_at = events.index("qk_solve")
    assert events[solve_at - 2:solve_at] == [("attn.gk_proj.1",), ("attn.o_proj",)]


def test_objective_and_attention_mismatches_are_rejected():
    from transformers import LlamaConfig, LlamaForCausalLM

    llama = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                         num_attention_heads=2, num_key_value_heads=1)).eval()
    with pytest.raises(NotImplementedError, match="Gated Linear Attention"):
        driver.run_gptq_family(llama, _config(), _batches(), device="cpu", seqlen=12)
    with pytest.raises(NotImplementedError):
        driver.run_gptq_family(_gla(layers=1), _config("attention_kl"), _batches(), device="cpu", seqlen=12)


def _cli():
    path = Path(__file__).parents[1] / "scripts" / "run_quantization.py"
    spec = importlib.util.spec_from_file_location("run_quantization_gla_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_and_yaml_round_trip_of_gla_options(tmp_path):
    from auto_quant.config import ExperimentConfig

    cli = _cli()
    argv = ["run_quantization.py", "--pretrained-model", "m", "--quantized-model-dir", str(tmp_path / "o"),
            "--algorithm", "gptq", "--requant", "--requant-qk-mode", "alternating", "--requant-qk-objective",
            "gla_readout_mse", "--requant-qk-order", "kq", "--requant-qk-tau", "1e-6", "--requant-qk-verify",
            "code", "--requant-qk-bound-factor", "4", "--requant-qk-rounds", "3"]
    with patch.object(sys, "argv", argv):
        args = cli.get_args()
    qk = cli._build_standalone_quant_config(args).requant.qk
    assert (str(qk.objective), qk.order, qk.tau, qk.verify, qk.bound_factor, qk.rounds) == (
        "gla_readout_mse", "kq", 1e-6, "code", 4.0, 3)
    assert qk.readout_metric is None
    settings = qk_phase2.joint_qk_settings(cli._build_standalone_quant_config(args), driver="gptq_family")
    assert settings.gla and (settings.order, settings.tau, settings.verify, settings.bound_factor, settings.rounds) == (
        "kq", 1e-6, "code", 4.0, 3)
    assert settings.readout_metric == "prenorm"
    path = tmp_path / "config.yaml"
    cli._experiment_from_args(args).save(str(path))
    with patch.object(sys, "argv", ["run_quantization.py", "--config", str(path)]):
        again = cli._build_standalone_quant_config(cli.get_args()).requant.qk
    assert again == qk
    assert ExperimentConfig.load(str(path)).quant.requant.qk.order == "kq"
    with patch.object(sys, "argv", argv[:argv.index("--requant-qk-objective")] + ["--requant-qk-tau", "0.1"]):
        with pytest.raises((ValueError, SystemExit)):
            qk_phase2.joint_qk_settings(cli._build_standalone_quant_config(cli.get_args()), driver="gptq_family")


def test_cli_and_yaml_round_trip_of_the_postnorm_readout_metric(tmp_path):
    cli = _cli()
    base = ["run_quantization.py", "--pretrained-model", "m", "--quantized-model-dir", str(tmp_path / "o"),
            "--algorithm", "gptq", "--requant", "--requant-qk-mode", "alternating"]
    argv = base + ["--requant-qk-objective", "gla_readout_mse", "--requant-qk-readout-metric", "postnorm"]
    with patch.object(sys, "argv", argv):
        args = cli.get_args()
    qk = cli._build_standalone_quant_config(args).requant.qk
    assert qk.readout_metric == "postnorm"
    settings = qk_phase2.joint_qk_settings(cli._build_standalone_quant_config(args), driver="gptq_family")
    assert settings.gla and settings.readout_metric == "postnorm" and settings.verify == "block"
    path = tmp_path / "config.yaml"
    cli._experiment_from_args(args).save(str(path))
    with patch.object(sys, "argv", ["run_quantization.py", "--config", str(path)]):
        again = cli._build_standalone_quant_config(cli.get_args()).requant.qk
    assert again == qk and again.readout_metric == "postnorm"
    for extra in (["--requant-qk-verify", "code"],):  # the code-verification estimate assumes the pre-norm metric
        with patch.object(sys, "argv", argv + extra):
            with pytest.raises(ValueError, match="postnorm"):
                qk_phase2.joint_qk_settings(cli._build_standalone_quant_config(cli.get_args()), driver="gptq_family")
    # a non-GLA objective rejects the option instead of ignoring it
    with patch.object(sys, "argv", base + ["--requant-qk-readout-metric", "postnorm"]):
        with pytest.raises(ValueError, match="readout_metric"):
            qk_phase2.joint_qk_settings(cli._build_standalone_quant_config(cli.get_args()), driver="gptq_family")


# -- saved-checkpoint refinement ------------------------------------------------------------------


def _gla_checkpoint(tmp_path, bits=3):
    import torch.nn as nn
    from transformers import AutoTokenizer

    from auto_quant.kernels.quant_primitives import WeightQuantizer
    from tests._tiny_lm import write_tiny_checkpoint

    tokenizer = AutoTokenizer.from_pretrained(write_tiny_checkpoint(tmp_path / "tok", layers=1, hidden=16, heads=2,
                                                                    kv_heads=1))
    fp = tmp_path / "fp"
    model = _gla(kv_heads=1)
    model.save_pretrained(fp)
    tokenizer.save_pretrained(fp)
    quantizers = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and ".layers." in name and "gk_proj" not in name:
            q = WeightQuantizer()
            q.configure(bits, perchannel=True, sym=False, clip_scale_search=False, weight_groupsize=-1)
            q.find_params(mod.weight.data)
            mod.weight.data = q.quantize(mod.weight.data)
            quantizers[name] = q
    ptq = tmp_path / "ptq"
    model.save_pretrained(ptq)
    tokenizer.save_pretrained(ptq)
    torch.save(quantizers, ptq / "quantizers.pt")
    return fp, ptq, quantizers


@pytest.fixture
def gla_calibration(monkeypatch):
    from auto_quant.calibration import gla_refinement

    def fake_batches(tokenizer, *, nsamples, seqlen, seed, **_):
        g = torch.Generator().manual_seed(seed)
        return [torch.randint(3, 64, (1, seqlen), generator=g) for _ in range(nsamples)]

    monkeypatch.setattr(gla_refinement, "get_calibration_batches", fake_batches)


@pytest.mark.parametrize("mode", ["independent", "gla_readout_mse"])
def test_refined_gla_checkpoint_changes_only_qk_codes_on_the_grid(tmp_path, gla_calibration, mode):
    from auto_quant.calibration import gla_refinement as glr
    from auto_quant.kernels.requant import _recover_w_int

    fp, ptq, quantizers = _gla_checkpoint(tmp_path)
    out = tmp_path / mode
    settings = glr.GLARefineSettings(mode=mode, nsamples=3, seqlen=16, rounds=2, min_gain_eps=0.0)
    result = glr.refine_gla_checkpoint(str(fp), str(ptq), str(out), settings, "cpu", log=lambda _: None)
    assert result["strategy"] == "parallel_greedy"
    assert result["source_sha256"] == glr.checkpoint_sha256(ptq) != result["output_sha256"]
    assert (out / "quantizers.pt").is_file() and (out / "gla_qk_refinement.json").is_file()
    before, after = glr.load_checkpoint_tensors(ptq), glr.load_checkpoint_tensors(out)
    assert before.keys() == after.keys()
    changed = [k for k in before if not torch.equal(before[k], after[k])]
    assert changed and all(k.endswith(("attn.q_proj.weight", "attn.k_proj.weight")) for k in changed)
    for key in changed:
        q = quantizers[key[: -len(".weight")]]
        codes = _recover_w_int(after[key], q)
        scale, zero = q.expanded_params(codes.shape[1])
        assert torch.equal((codes - zero) * scale, after[key])
    assert result["calibration_tokens"] == 48 and result["refinement_s"] > 0
    breakdown = result["refinement_breakdown_s"]
    assert breakdown["q"] > 0 and breakdown["k"] > 0
    assert result["readout_metric"] == (None if mode == "independent" else "prenorm")
    for layer in result["per_layer"]:
        assert 0 < layer["calib_postnorm_relative_error_before"] < math.inf
        assert 0 < layer["calib_postnorm_relative_error_after"] < math.inf
        if mode == "gla_readout_mse":  # the deployed readout MSE never rises (block verification)
            assert layer["calib_readout_mse_after"] < layer["calib_readout_mse_before"]
            kernel = layer["kernel"]
            assert kernel["strategy"] == "parallel_greedy" and kernel["num_sweeps"] == 2
            # at most rounds * in_features greedy steps per channel: q / k have 8 channels each, hidden 32
            assert all(kernel["stats"][s]["steps"] <= 8 * 2 * 32 for s in "qk")
            assert kernel["stats"]["q"]["accepted"] + kernel["stats"]["k"]["accepted"] > 0
    if mode == "independent":  # ReQuant's greedy moves, counted per projection
        assert sum(layer["q_moves"] + layer["k_moves"] for layer in result["per_layer"]) > 0
    windows = [torch.randint(3, 64, (1, 16), generator=torch.Generator().manual_seed(9)) for _ in range(2)]
    held = glr.heldout_gla_metrics(str(fp), str(out), windows, "cpu")
    assert len(held["per_layer_head_output_mse"]) == 2 and held["heldout_head_output_mse"] > 0
    same = glr.heldout_gla_metrics(str(fp), str(fp), windows, "cpu")
    assert same["heldout_head_output_mse"] == 0 and same["heldout_attention_output_relative_error"] == 0


def test_gla_refinement_matches_the_kernel_on_the_same_layer_inputs(tmp_path, gla_calibration):
    """Layer 0 of the checkpoint run equals a direct kernel call on the same captured streams."""
    from auto_quant.calibration import gla_refinement as glr

    fp, ptq, _ = _gla_checkpoint(tmp_path)
    settings = glr.GLARefineSettings(nsamples=2, seqlen=16)
    result = glr.refine_gla_checkpoint(str(fp), str(ptq), None, settings, "cpu", log=lambda _: None, max_layers=1)
    layer = result["per_layer"][0]
    kernel = layer["kernel"]
    assert kernel["loss_before"] == pytest.approx(layer["calib_readout_mse_before"], rel=1e-5)
    assert kernel["sides"][-1]["deployed_after"] == pytest.approx(layer["calib_readout_mse_after"], rel=1e-5)


# -- single-side solves, the independent greedy arm, budgets, weights, post-norm metric ---------------------


@pytest.mark.parametrize("side,pair", [("q", "qk"), ("k", "kq")])
def test_single_side_order_equals_the_first_phase_of_the_two_side_order(side, pair):
    qs, ks, data, maxq = _problem(seed=11, H=2, Hk=1, D=5)
    q0, k0 = qs.W_int.clone(), ks.W_int.clone()
    single = _run(qs, ks, data, maxq, order=side)
    one = (qs.W_int.clone(), ks.W_int.clone())
    other = k0 if side == "q" else q0
    assert torch.equal(one[1] if side == "q" else one[0], other)  # the opposite side never moves
    qs.W_int.copy_(q0)
    ks.W_int.copy_(k0)
    res = _run(qs, ks, data, maxq, order=pair, trace=True)
    first = [r for r in res["trace"] if r["side"] == side]
    assert first and all(r["side"] == side for r in res["trace"][:len(first)])
    replay_q, replay_k = q0.clone(), k0.clone()
    for r in first:  # the first phase alone reproduces the single-side run
        if r["accepted"]:
            (replay_q if side == "q" else replay_k)[r["row"], r["col"]] = r["code"] + r["step"]
    assert torch.equal(replay_q, one[0]) and torch.equal(replay_k, one[1])
    # same codes after the first phase, so the same exact post-norm MSE after it
    assert single["sides"][0]["postnorm_after"] == pytest.approx(res["sides"][0]["postnorm_after"], rel=1e-12)
    assert single["postnorm_mse_after"] == single["sides"][0]["postnorm_after"]


def _requant_side(seed=5, R=6, D=9, maxq=7):
    gen = torch.Generator().manual_seed(seed)
    W = torch.randn(R, D, generator=gen, dtype=F64)
    lo, hi = W.min(1, keepdim=True).values, W.max(1, keepdim=True).values
    scale = ((hi - lo) / maxq).expand_as(W).contiguous()
    zero = torch.round(-lo / scale[:, :1]).expand_as(W).contiguous()
    codes = torch.clamp(torch.round(W / scale) + zero, 0, maxq).to(torch.int64)
    X = torch.randn(64, D, generator=gen, dtype=F64)
    Xt = X + 0.2 * torch.randn(64, D, generator=gen, dtype=F64)
    H = X.t() @ X / 64
    dXXT = (Xt - X).t() @ X / 64
    return QKSide(codes, scale, zero, 1, R), W, H, dXXT


def _requant_objective(side, codes, W, H, dXXT, beta):
    e = W - (codes.to(F64) - side.zero) * side.scale
    return float(((e @ H) * e).sum() + 2 * beta * (e * (W @ dXXT)).sum()) / e.shape[0]


def _greedy_reference(side, codes, W, H, dXXT, beta, min_gain_eps, *, radius=2, maxq=7, sweeps=4):
    """ReQuant's parallel greedy by direct scoring (float64): rows are independent, so each row runs its own
    sequence of best moves (first minimum over columns, then steps), tracking its loss as ReQuant does."""
    codes = codes.clone()
    R, D = codes.shape

    def row_objective(r):
        return _requant_objective(QKSide(codes[r:r + 1], side.scale[r:r + 1], side.zero[r:r + 1], 1, 1),
                                  codes[r:r + 1], W[r:r + 1], H, dXXT, beta)

    moves = 0
    for r in range(R):
        loss = max(row_objective(r), 1e-12)
        for _ in range(sweeps * D):
            base, best = row_objective(r), None
            for j in range(D):
                n0 = int(codes[r, j])
                for s in [s for s in range(-radius, radius + 1) if s]:
                    if 0 <= n0 + s <= maxq:
                        codes[r, j] = n0 + s
                        gain = row_objective(r) - base
                        if best is None or gain < best[0]:
                            best = (gain, j, s)
                codes[r, j] = n0
            if best is None or not best[0] < -min_gain_eps * loss / D:
                break
            codes[r, best[1]] += best[2]
            loss = max(loss + best[0], 1e-12)
            moves += 1
    return codes, moves


@pytest.mark.parametrize("beta,min_gain_eps", [(0.0, 0.0), (0.3, 0.0), (0.3, 0.2)])
def test_independent_arm_is_requant_parallel_greedy(beta, min_gain_eps):
    """``independent`` mode: each row takes its best (column, step) move per step until none passes ReQuant's
    relative threshold, against a direct float64 replay of that rule."""
    from auto_quant.calibration import gla_refinement as glr

    side, W, H, dXXT = _requant_side()
    # Start up to two codes off round-to-nearest, so every row has moves to make.
    offset = torch.randint(-2, 3, side.W_int.shape, generator=torch.Generator().manual_seed(11))
    side.W_int.copy_((side.W_int + offset).clamp(0, 7))
    start = side.W_int.clone()
    ref, ref_moves = _greedy_reference(side, start, W, H, dXXT, beta, min_gain_eps)
    settings = glr.GLARefineSettings(mode="independent", radius=2, rounds=4, beta=beta, min_gain_eps=min_gain_eps)
    moves = glr._greedy_requant(side, W, H, dXXT, (0, 7), settings)
    assert torch.equal(side.W_int, ref)
    assert moves == ref_moves > 0
    assert _requant_objective(side, ref, W, H, dXXT, beta) < _requant_objective(side, start, W, H, dXXT, beta)
    side.W_int.copy_(start)  # rounds=1: at most in_features steps, so each row makes at most in_features moves
    short, short_moves = _greedy_reference(side, start, W, H, dXXT, beta, min_gain_eps, sweeps=1)
    moves = glr._greedy_requant(side, W, H, dXXT, (0, 7), glr.GLARefineSettings(
        mode="independent", radius=2, rounds=1, beta=beta, min_gain_eps=min_gain_eps))
    assert torch.equal(side.W_int, short) and moves == short_moves


def test_tau_search_matches_a_monotone_count_and_keeps_the_closest_trial():
    from auto_quant.calibration.gla_refinement import search_tau

    def trial(tau):
        return int(5000 * math.exp(-tau)), tau

    (tau, n, payload), hist = search_tau(trial, 1200, 0.01)
    assert abs(n - 1200) <= 36 and payload == tau and len(hist) <= 16
    assert hist[0][0] == 0.01 and all(h[1] == trial(h[0])[0] for h in hist)
    (tau, n, _), hist = search_tau(lambda t: (0 if t > 1 else 100, t), 50, 0.5, max_trials=5)
    assert len(hist) == 5 and n in (0, 100)  # unreachable target: closest of the trials


def test_rmsnorm_weights_are_inverse_teacher_energy_with_mean_one():
    from auto_quant.calibration.gla_refinement import rmsnorm_weights

    target = torch.randn(2, 5, 3, 4, generator=torch.Generator().manual_seed(0))
    target[0, 0, 1] *= 1e-3  # a low-norm readout gets a large weight
    mu = rmsnorm_weights(target, 1e-6)
    assert mu.shape == (2, 5, 3) and mu.dtype == target.dtype
    assert float(mu.double().mean()) == pytest.approx(1.0, rel=1e-6)
    raw = 4 / (target.double().pow(2).sum(-1) + 4e-6)
    assert torch.allclose(mu.double(), raw / raw.mean(), rtol=1e-5)
    assert int(mu.flatten().argmax()) == 1


def test_budgeted_refinement_matches_the_reference_code_counts(tmp_path, gla_calibration):
    import json

    from auto_quant.calibration import gla_refinement as glr

    fp, ptq, _ = _gla_checkpoint(tmp_path)
    proj = tmp_path / "independent"
    glr.refine_gla_checkpoint(str(fp), str(ptq), str(proj), glr.GLARefineSettings(
        mode="independent", nsamples=3, seqlen=16, min_gain_eps=0.0), "cpu", log=lambda _: None)
    budget = glr.load_budget(str(proj / "gla_qk_refinement.json"))
    assert len(budget) == 2 and all(b["q"] + b["k"] > 0 for b in budget)
    with open(proj / "gla_qk_refinement.json", encoding="utf-8") as f:
        assert json.load(f)["strategy"] == "parallel_greedy"
    settings = glr.GLARefineSettings(nsamples=3, seqlen=16, verify="none", weighting="rmsnorm",
                                     budget=str(proj / "gla_qk_refinement.json"))
    result = glr.refine_gla_checkpoint(str(fp), str(ptq), None, settings, "cpu", log=lambda _: None)
    assert result["budget_source"] == settings.budget
    for layer, target in zip(result["per_layer"], budget):
        assert layer["weighting"]["kind"] == "rmsnorm"
        for side in "qk":
            found = layer["kernel"]["budget"][side]
            assert found["budget"] == target[side] and found["code_changes"] == layer["code_changes"][side]
            assert abs(found["code_changes"] - target[side]) <= max(int(0.03 * target[side]), 10) or \
                len(found["trials"]) == settings.budget_max_trials


def test_diagnosis_settings_are_validated():
    from auto_quant.calibration import gla_refinement as glr

    for bad in (dict(mode="independent", weighting="rmsnorm"), dict(mode="independent", budget="x.json"),
                dict(mode="requant_sweep"), dict(rounds=0), dict(mode="independent", rounds=0),
                dict(weighting="unknown"), dict(order="q"), dict(greedy_backend="numpy")):
        with pytest.raises(ValueError):
            glr._check_settings(glr.GLARefineSettings(**bad))
    assert glr.GLARefineSettings().greedy_backend == "auto"
    for removed in ("block", "act_order", "audit", "compare"):  # options of the fixed-order sweep
        with pytest.raises(TypeError):
            glr.GLARefineSettings(**{removed: 1})


def test_heldout_postnorm_readout_error_matches_a_direct_layer0_computation(tmp_path):
    from transformers import AutoModelForCausalLM

    from auto_quant.calibration import gla_refinement as glr

    fp, ptq, _ = _gla_checkpoint(tmp_path)
    windows = [torch.randint(3, 64, (1, 16), generator=torch.Generator().manual_seed(s)) for s in range(5)]
    held = glr.heldout_gla_metrics(str(fp), str(ptq), windows, "cpu")
    same = glr.heldout_gla_metrics(str(fp), str(fp), windows, "cpu")
    assert same["heldout_postnorm_readout_relative_error"] == 0
    assert len(held["per_layer_postnorm_readout_relative_error"]) == 2
    assert held["heldout_postnorm_readout_relative_error"] > 0
    models = [AutoModelForCausalLM.from_pretrained(str(p), dtype=torch.float32).eval() for p in (fp, ptq)]
    xs = []
    hook = models[0].model.layers[0].attn.register_forward_pre_hook(
        lambda m, a, kw: xs.append(a[0] if a else kw["hidden_states"]), with_kwargs=True)
    with torch.no_grad():
        models[0](input_ids=torch.cat(windows))
    hook.remove()
    with torch.no_grad():  # layer 0 reads the (unquantized) embedding in both models
        n_t, n_s = (m.model.layers[0].attn.output_norm(m.model.layers[0].attn.readout(xs[0])) for m in models)
    expected = float((n_s - n_t).double().pow(2).sum() / n_t.double().pow(2).sum())
    assert held["per_layer_postnorm_readout_relative_error"][0] == pytest.approx(expected, rel=1e-3)


# -- recurrent-state surrogate J_lambda -----------------------------------------------------------


def _ref_state_sums(ks, data) -> torch.Tensor:
    """``sum mu ||S*_t - S_t||_F^2`` per KV head by the explicit recurrences (float64, stored K weights)."""
    S, T, _ = data.X.shape
    Hk, dk, dv = ks.n_heads, ks.head_dim, data.v.shape[-1]
    k = (data.X @ _stored(ks).t() + (0 if ks.bias is None else ks.bias)).view(S, T, Hk, dk)
    out = torch.zeros(Hk, dtype=F64)
    for s in range(S):
        St = torch.zeros(Hk, dk, dv, dtype=F64)
        Ss = torch.zeros(Hk, dk, dv, dtype=F64)
        for t in range(T):
            St = data.teacher_glog[s, t].exp().unsqueeze(-1) * St \
                + data.teacher_k[s, t].unsqueeze(-1) * data.teacher_v[s, t].unsqueeze(-2)
            Ss = data.glog[s, t].exp().unsqueeze(-1) * Ss + k[s, t].unsqueeze(-1) * data.v[s, t].unsqueeze(-2)
            out += data.mu[s, t] * (St - Ss).pow(2).sum((-1, -2))
    return out


def _ref_J(qs, ks, data, lam) -> float:
    """Eq. 7 in the kernel's units: readout loss (Eq. 1) plus ``(1/C) sum_p lambda_p sum mu ||E_p||_F^2``."""
    C = float(data.mu.sum()) * qs.n_heads * data.v.shape[-1]
    lam = torch.as_tensor(lam, dtype=F64).expand(ks.n_heads)
    return _ref_loss(qs, ks, data) + float((lam * _ref_state_sums(ks, data)).sum()) / C


@pytest.mark.parametrize("verify", ["none", "block"])
@pytest.mark.parametrize("gram", ["recurrent", "chunked"])
@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_state_surrogate_matches_exhaustive_scoring_of_j_lambda(name, gram, verify):
    """Every K move is scored with the current Q and every Q move with the current K by the exact change of J."""
    cfg, run = _split(CONFIGS[name])
    qs, ks, data, maxq = _problem(**cfg)
    lam = 0.7 if ks.n_heads == 1 else [0.7, 0.2]
    start = qs.W_int.clone(), ks.W_int.clone()
    J0 = _ref_J(qs, ks, data, lam)
    res = _run(qs, ks, data, maxq, gram=gram, verify=verify, trace=True, state_lambda=lam, **run)
    final = qs.W_int.clone(), ks.W_int.clone()
    qs.W_int.copy_(start[0])
    ks.W_int.copy_(start[1])
    worst, mismatches, accepted = _replay(qs, ks, data, res["trace"], maxq, 1e-12, 7,
                                          loss=lambda q, k, d: _ref_J(q, k, d, lam))
    assert mismatches == 0 and worst < 1e-10
    assert torch.equal(qs.W_int, final[0]) and torch.equal(ks.W_int, final[1])
    assert accepted == {side: res["stats"][side]["accepted"] for side in "qk"}
    assert sum(accepted.values()) > 0
    assert res["objective"] == gr.GLA_STATE_OBJECTIVE
    assert res["loss_before"] == pytest.approx(J0, rel=0, abs=1e-10)
    assert res["loss_after"] == pytest.approx(_ref_J(qs, ks, data, lam), rel=0, abs=1e-10)
    assert res["loss_after"] < res["loss_before"]
    assert res["loss_after"] == pytest.approx(res["readout_loss_after"] + res["state_loss_after"], abs=1e-12)
    assert res["readout_loss_after"] == pytest.approx(_ref_loss(qs, ks, data), abs=1e-10)
    assert all(abs(side["drift"]) < 1e-10 for side in res["sides"])
    assert sum(res["stats"][s]["block_rollbacks"] for s in "qk") == 0
    if verify == "block":
        assert all(abs(side["block_tracked_gap"]) < 1e-10 for side in res["sides"])


def test_state_surrogate_reproduces_the_two_token_example():
    """Section 6: x = v = rho = s = 1, alpha = 1/2, k* = q* = 7/5, k = q = 1, offsets {-1, 0, 1}, lambda = 1."""

    def side():
        return QKSide(torch.ones(1, 1, dtype=torch.int64), torch.ones(1, 1, dtype=F64), torch.zeros(1, 1, dtype=F64),
                      1, 1)

    qs, ks = side(), side()
    X = torch.ones(1, 2, 1, dtype=F64)
    v = torch.ones(1, 2, 1, 1, dtype=F64)
    glog = torch.full((1, 2, 1, 1), math.log(0.5), dtype=F64)
    b = torch.tensor([1.0, 1.5], dtype=F64)  # Eq. 4: b_1 = 1, b_2 = 3/2
    target = (49 / 25 * b).view(1, 2, 1, 1)  # o*_t = S*_t q* = (7/5)^2 b_t
    data = GLAReadoutData(X, v, glog, target, 1.0, None, torch.full((1, 2, 1, 1), 7 / 5, dtype=F64), v.clone(),
                          glog.clone())
    res = gla_readout_refine(qs, ks, data, min_int=-8, max_int=8, radius=1, order="kq", tau=0.0,
                             verify="none", dtype=F64, chunk=2, trace=True, state_lambda=1.0)
    Cb = 13 / 8
    assert [r["side"] for r in res["trace"]] == ["k", "k", "q"]
    k_rec, k_stop, q_rec = res["trace"]
    # K under J_1: G / Cb = 34/25, H / Cb = 2, so dJ(+1) = -18 Cb / 25 wins (G / (sH) = 17/25).
    assert k_rec["candidates"][0][1] == pytest.approx(-18 * Cb / 25, abs=1e-12)
    assert k_rec["candidates"][0][-1] == pytest.approx(Cb * (2 + 68 / 25), abs=1e-12)
    assert (k_rec["col"], k_rec["step"]) == (0, 1) and k_rec["accepted"]
    # The second greedy step scores from G <- G - a H: G / Cb = 34/25 - 2 = -16/25, so both moves raise J
    # and the row stops.
    assert k_stop["candidates"][0][1] == pytest.approx(Cb * (2 + 32 / 25), abs=1e-12)
    assert k_stop["candidates"][0][-1] == pytest.approx(18 * Cb / 25, abs=1e-12)
    assert k_stop["code"] == 2 and not k_stop["accepted"]
    assert res["stats"]["k"]["steps"] == 1 and res["stats"]["k"]["retired"] == 1
    # The state loss alone rises by Cb / 5 (the state-only score keeps the code: G / (sH) = 2/5).
    assert res["state_loss_after"] - res["state_loss_before"] == pytest.approx(Cb / 5, abs=1e-12)
    # With S_t = 2 b_t and r_t = -b_t / 25 the Q step has G / (sH) = -1/50 and keeps its code.
    H = 4 * Cb
    assert q_rec["candidates"][0][1] == pytest.approx(H + 2 * H / 50, abs=1e-12)
    assert q_rec["candidates"][0][-1] == pytest.approx(H - 2 * H / 50, abs=1e-12)
    assert not q_rec["accepted"]
    assert int(ks.W_int) == 2 and int(qs.W_int) == 1


@pytest.mark.parametrize("metric", ["prenorm", "postnorm"])
def test_zero_state_weight_takes_the_readout_decisions(metric):
    qs, ks, data, maxq = _problem(seed=3, H=2, Hk=1, D=5)
    q0, k0 = qs.W_int.clone(), ks.W_int.clone()
    plain = _run(qs, ks, data, maxq, verify="block", readout_metric=metric)
    ref = qs.W_int.clone(), ks.W_int.clone()
    qs.W_int.copy_(q0)
    ks.W_int.copy_(k0)
    res = _run(qs, ks, data, maxq, verify="block", state_lambda=0.0, readout_metric=metric)
    assert torch.equal(qs.W_int, ref[0]) and torch.equal(ks.W_int, ref[1])
    assert res["loss_after"] == plain["loss_after"] and res["state_loss_before"] == 0.0
    assert res["state_mse_before"] > 0 and plain["objective"] == "gla_readout_mse"
    assert res["postnorm_mse_after"] == plain["postnorm_mse_after"]


@pytest.mark.parametrize("max_elements", [1, 10 ** 9])
def test_state_error_sums_match_the_explicit_recurrence(max_elements):
    qs, ks, data, _ = _problem(seed=5, H=2, Hk=2, D=5, dk=3)
    S, T, _ = data.X.shape
    k = (data.X @ _stored(ks).t()).view(S, T, 2, 3)
    err, ref = gr.state_error_sums((data.teacher_k, data.teacher_v, data.teacher_glog), (k, data.v, data.glog),
                                   mu=data.mu, chunk=2, max_elements=max_elements)
    assert err.shape == (3, 2) and torch.allclose(err.sum(0), _ref_state_sums(ks, data), rtol=0, atol=1e-12)
    same, _ = gr.state_error_sums((k, data.v, data.glog), (k, data.v, data.glog), chunk=4)
    assert float(same.abs().max()) == 0.0 and float(ref.min()) > 0


def test_state_surrogate_options_are_validated():
    qs, ks, data, maxq = _problem(H=2, Hk=1, D=5)
    for bad in (dict(verify="code"), dict(state_lambda=-1.0), dict(state_lambda=[1.0, 2.0]),
                dict(state_lambda=float("nan"))):
        options = dict(dict(state_lambda=0.5), **bad)
        with pytest.raises(ValueError):
            _run(qs, ks, data, maxq, **options)
    per_head = GLAReadoutData(data.X, data.v, data.glog, data.target, data.scale, _per_head_mu(data, 2),
                              data.teacher_k, data.teacher_v, data.teacher_glog)
    with pytest.raises(ValueError):
        _run(qs, ks, per_head, maxq, state_lambda=0.5)
    no_teacher = GLAReadoutData(data.X, data.v, data.glog, data.target, data.scale, data.mu)
    with pytest.raises(ValueError):
        _run(qs, ks, no_teacher, maxq, state_lambda=0.5)
    _run(qs, ks, no_teacher, maxq)  # the readout objective needs no teacher state


def test_state_surrogate_settings_are_validated():
    from auto_quant.calibration import gla_refinement as glr

    mode = gr.GLA_STATE_OBJECTIVE
    for bad in (dict(mode=mode), dict(mode=mode, state_lambda=1.0, state_eta=1.0), dict(mode=mode, state_lambda=-1.0),
                dict(mode=mode, state_lambda=1.0, verify="code"), dict(mode=mode, state_lambda=1.0, rounds=0),
                dict(mode=mode, state_lambda=1.0, weighting="rmsnorm"), dict(mode="independent", state_lambda=1.0),
                dict(state_eta=1.0)):
        with pytest.raises(ValueError):
            glr._check_settings(glr.GLARefineSettings(**bad))
    glr._check_settings(glr.GLARefineSettings(mode=mode, state_lambda=0.01))
    glr._check_settings(glr.GLARefineSettings(mode=mode, state_eta=1.0, verify="none", readout_metric="prenorm"))


@pytest.mark.parametrize("setting", [dict(state_lambda=0.5), dict(state_lambda=0.05, readout_metric="prenorm"),
                                     dict(state_eta=2.0, readout_metric="prenorm")])
def test_state_surrogate_checkpoint_refinement(tmp_path, gla_calibration, setting):
    from auto_quant.calibration import gla_refinement as glr

    fp, ptq, _ = _gla_checkpoint(tmp_path)
    out = tmp_path / "state"
    settings = glr.GLARefineSettings(mode=gr.GLA_STATE_OBJECTIVE, nsamples=3, seqlen=16, **setting)
    result = glr.refine_gla_checkpoint(str(fp), str(ptq), str(out), settings, "cpu", log=lambda _: None)
    metric = setting.get("readout_metric", "postnorm")  # the state surrogate's default metric is post-norm
    assert result["readout_metric"] == metric
    before, after = glr.load_checkpoint_tensors(ptq), glr.load_checkpoint_tensors(out)
    changed = [k for k in before if not torch.equal(before[k], after[k])]
    assert changed and all(k.endswith(("attn.q_proj.weight", "attn.k_proj.weight")) for k in changed)
    for layer in result["per_layer"]:
        kernel, state = layer["kernel"], layer["state"]
        assert kernel["objective"] == gr.GLA_STATE_OBJECTIVE and kernel["strategy"] == "parallel_greedy"
        assert kernel["readout_metric"] == state["readout_metric"] == metric
        assert kernel["state_lambda"] == state["lambda_per_kv_head"]
        if "state_lambda" in setting:
            assert state["lambda_per_kv_head"] == [setting["state_lambda"]]
        else:
            assert state["lambda_per_kv_head"][0] == pytest.approx(2.0 * state["query_unit_per_kv_head"][0])
        # block verification: the deployed J does not rise (float32 recompute); the kernel's state MSE is the
        # measured (unweighted) one under either metric
        assert kernel["sides"][-1]["deployed_after"] <= kernel["loss_before"] * (1 + 1e-5)
        assert kernel["state_mse_before"] == pytest.approx(layer["calib_state_mse_before"], rel=1e-4)
        assert kernel["state_mse_after"] == pytest.approx(layer["calib_state_mse_after"], rel=1e-4)
        # the kernel's exact post-norm error (mu = 1) and the driver's relative one share their reference sum
        assert kernel["postnorm_mse_before"] > 0
        assert kernel["postnorm_mse_after"] / kernel["postnorm_mse_before"] == pytest.approx(
            layer["calib_postnorm_relative_error_after"] / layer["calib_postnorm_relative_error_before"], rel=1e-3)
        if metric == "prenorm":
            assert state["eta_per_kv_head"][0] * state["query_unit_per_kv_head"][0] == pytest.approx(
                state["lambda_per_kv_head"][0])
            assert kernel["readout_loss_before"] == pytest.approx(layer["calib_readout_mse_before"], rel=1e-4)
        else:  # lambda is dimensionless; u_p only floors a near-empty state
            assert "eta_per_kv_head" not in state
            assert kernel["state_probe_unit"] == pytest.approx(state["query_unit_per_kv_head"], rel=1e-9)


def test_heldout_state_mse_matches_a_direct_layer0_computation(tmp_path):
    from transformers import AutoModelForCausalLM

    from auto_quant.calibration import gla_refinement as glr

    fp, ptq, _ = _gla_checkpoint(tmp_path)
    windows = [torch.randint(3, 64, (1, 16), generator=torch.Generator().manual_seed(s)) for s in range(3)]
    held = glr.heldout_gla_metrics(str(fp), str(ptq), windows, "cpu")
    same = glr.heldout_gla_metrics(str(fp), str(fp), windows, "cpu")
    assert same["heldout_state_mse"] == 0 and same["heldout_state_relative_error"] == 0
    assert len(held["per_layer_state_mse"]) == 2 and held["heldout_state_mse"] > 0
    models = [AutoModelForCausalLM.from_pretrained(str(p), dtype=torch.float32).eval() for p in (fp, ptq)]
    xs = []
    hook = models[0].model.layers[0].attn.register_forward_pre_hook(
        lambda m, a, kw: xs.append(a[0] if a else kw["hidden_states"]), with_kwargs=True)
    with torch.no_grad():
        models[0](input_ids=torch.cat(windows))
    hook.remove()
    states = []
    with torch.no_grad():  # layer 0 reads the (unquantized) embedding in both models
        for m in models:
            _, k, v, g = (t.double() for t in m.model.layers[0].attn.streams(xs[0]))
            S, T, Hk, dk = k.shape
            St, rows = torch.zeros(S, Hk, dk, v.shape[-1], dtype=F64), []
            for t in range(T):
                St = g[:, t].exp().unsqueeze(-1) * St + k[:, t].unsqueeze(-1) * v[:, t].unsqueeze(-2)
                rows.append(St)
            states.append(torch.stack(rows, 1))
    expected = float((states[1] - states[0]).pow(2).sum()) / states[0].numel()
    assert held["per_layer_state_mse"][0] == pytest.approx(expected, rel=1e-3)


# -- post-norm readout metric (readout_metric="postnorm") -------------------------------------------


def _post_metric(data) -> torch.Tensor:
    """``M* = mu* P* diag(w^2) P*`` per (window, token, head) as explicit ``[dv, dv]`` matrices (float64)."""
    o = data.target
    dv = o.shape[-1]
    beta = 1 / (o.pow(2).sum(-1) + dv * data.norm_eps)
    P = torch.eye(dv, dtype=F64) - beta[..., None, None] * o.unsqueeze(-1) * o.unsqueeze(-2)
    w2 = torch.ones(dv, dtype=F64) if data.norm_weight is None else data.norm_weight.pow(2)
    return (dv * beta)[..., None, None] * (P @ torch.diag(w2) @ P)


def _ref_post_loss(qs, ks, data) -> float:
    """The post-norm readout metric by the explicit pair sum: ``(1/C) sum mu r^T M* r``, ``r = o* - o``."""
    r = data.target - _ref_readout(qs, ks, data)
    mu = _head_mu(data, qs.n_heads)
    quad = torch.einsum("stha,sthab,sthb->sth", r, _post_metric(data), r)
    return float((quad * mu).sum() / (mu.sum() * data.v.shape[-1]))


def _ref_post_state_sums(ks, data) -> torch.Tensor:
    """``sum mu nu ||(S* - S) diag(w)||_F^2`` per KV head, ``nu = dv / (||S*||_F^2 + dv eps / u_p)`` and
    ``u_p = rho^2 <||q*||^2> / dk`` (explicit recurrences, float64, stored K weights)."""
    S, T, _ = data.X.shape
    Hk, dk, dv = ks.n_heads, ks.head_dim, data.v.shape[-1]
    unit = data.scale ** 2 * data.teacher_q_energy.view(Hk, -1).mean(1) / dk
    w2 = data.norm_weight.pow(2)
    k = (data.X @ _stored(ks).t() + (0 if ks.bias is None else ks.bias)).view(S, T, Hk, dk)
    out = torch.zeros(Hk, dtype=F64)
    for s in range(S):
        St = torch.zeros(Hk, dk, dv, dtype=F64)
        Ss = torch.zeros(Hk, dk, dv, dtype=F64)
        for t in range(T):
            St = data.teacher_glog[s, t].exp().unsqueeze(-1) * St \
                + data.teacher_k[s, t].unsqueeze(-1) * data.teacher_v[s, t].unsqueeze(-2)
            Ss = data.glog[s, t].exp().unsqueeze(-1) * Ss + k[s, t].unsqueeze(-1) * data.v[s, t].unsqueeze(-2)
            nu = dv / (St.pow(2).sum((-1, -2)) + dv * data.norm_eps / unit)
            out += data.mu[s, t] * nu * ((St - Ss).pow(2) * w2).sum((-1, -2))
    return out


def _ref_J_post(qs, ks, data, lam) -> float:
    """The post-norm readout metric plus ``(1/C) sum_p lambda_p sum mu nu ||E_p diag(w)||_F^2``."""
    C = float(data.mu.sum()) * qs.n_heads * data.v.shape[-1]
    lam = torch.as_tensor(lam, dtype=F64).expand(ks.n_heads)
    return _ref_post_loss(qs, ks, data) + float((lam * _ref_post_state_sums(ks, data)).sum()) / C


def _check_replay(qs, ks, data, res, maxq, loss, start, final):
    worst, mismatches, accepted = _replay(qs, ks, data, res["trace"], maxq, 1e-12, 7, loss=loss)
    assert mismatches == 0 and worst < 1e-10
    assert torch.equal(qs.W_int, final[0]) and torch.equal(ks.W_int, final[1])
    assert accepted == {side: res["stats"][side]["accepted"] for side in "qk"}
    assert sum(accepted.values()) > 0
    assert res["loss_before"] == pytest.approx(loss(*start, data), rel=0, abs=1e-10)
    assert res["loss_after"] == pytest.approx(loss(qs, ks, data), rel=0, abs=1e-10)
    assert res["loss_after"] < res["loss_before"]
    assert all(abs(side["drift"]) < 1e-10 for side in res["sides"])
    assert sum(res["stats"][s]["block_rollbacks"] for s in "qk") == 0
    if res["verify"] == "block":
        assert all(abs(side["block_tracked_gap"]) < 1e-10 for side in res["sides"])


def _start_sides(qs, ks):
    """Copies of the sides with their start codes (to score the start state after a run)."""
    return tuple(dataclasses.replace(sd, W_int=sd.W_int.clone()) for sd in (qs, ks))


@pytest.mark.parametrize("verify", ["none", "block"])
@pytest.mark.parametrize("gram", ["recurrent", "chunked"])
@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_postnorm_metric_matches_exhaustive_w3_scoring(name, gram, verify):
    """Every move is scored by the exact change of the fixed post-norm metric (per-head Q Grams, the
    ``w^2``-weighted K Gram minus its radial part) against explicit ``mu* P* diag(w^2) P*`` matrices."""
    cfg, run = _split(CONFIGS[name])
    qs, ks, data, maxq = _problem(**cfg)
    start = _start_sides(qs, ks)
    res = _run(qs, ks, data, maxq, gram=gram, verify=verify, trace=True, readout_metric="postnorm", **run)
    final = qs.W_int.clone(), ks.W_int.clone()
    assert res["readout_metric"] == "postnorm" and res["objective"] == "gla_readout_mse"
    # the exact post-norm MSE after each side; the last one is the run's
    assert [s["side"] for s in res["sides"]] == list(res["order"]) and all("postnorm_after" in s for s in res["sides"])
    assert res["sides"][-1]["postnorm_after"] == res["postnorm_mse_after"]
    qs.W_int.copy_(start[0].W_int)
    ks.W_int.copy_(start[1].W_int)
    _check_replay(qs, ks, data, res, maxq, _ref_post_loss, start, final)


@pytest.mark.parametrize("verify", ["none", "block"])
@pytest.mark.parametrize("name", ["gqa", "bias", "kq"])
def test_postnorm_metric_with_per_head_weights_matches_exhaustive_w3_scoring(name, verify):
    cfg, run = _split(CONFIGS[name])
    qs, ks, data, maxq = _problem(**cfg)
    data.mu = _per_head_mu(data, qs.n_heads)
    start = _start_sides(qs, ks)
    res = _run(qs, ks, data, maxq, verify=verify, trace=True, readout_metric="postnorm", **run)
    final = qs.W_int.clone(), ks.W_int.clone()
    qs.W_int.copy_(start[0].W_int)
    ks.W_int.copy_(start[1].W_int)
    _check_replay(qs, ks, data, res, maxq, _ref_post_loss, start, final)


@pytest.mark.parametrize("verify", ["none", "block"])
@pytest.mark.parametrize("gram", ["recurrent", "chunked"])
@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_postnorm_state_surrogate_matches_exhaustive_scoring(name, gram, verify):
    """The post-norm readout metric plus the normalized state term (``nu``, value weights ``w^2``): every move's
    model gain is the exact change of that objective; the reported state MSE stays the unweighted one."""
    cfg, run = _split(CONFIGS[name])
    qs, ks, data, maxq = _problem(**cfg)
    lam = 0.7 if ks.n_heads == 1 else [0.7, 0.2]
    start = _start_sides(qs, ks)
    res = _run(qs, ks, data, maxq, gram=gram, verify=verify, trace=True, state_lambda=lam,
               readout_metric="postnorm", **run)
    final = qs.W_int.clone(), ks.W_int.clone()
    qs.W_int.copy_(start[0].W_int)
    ks.W_int.copy_(start[1].W_int)
    loss = lambda q, k, d: _ref_J_post(q, k, d, lam)  # noqa: E731
    _check_replay(qs, ks, data, res, maxq, loss, start, final)
    assert res["objective"] == gr.GLA_STATE_OBJECTIVE
    assert res["loss_after"] == pytest.approx(res["readout_loss_after"] + res["state_loss_after"], abs=1e-12)
    assert res["readout_loss_after"] == pytest.approx(_ref_post_loss(qs, ks, data), abs=1e-10)
    Hk, dk, dv = ks.n_heads, ks.head_dim, data.v.shape[-1]
    raw = float(_ref_state_sums(ks, data).sum()) / (float(data.mu.sum()) * Hk * dk * dv)
    assert res["state_mse_after"] == pytest.approx(raw, rel=1e-10)
    unit = data.scale ** 2 * data.teacher_q_energy.view(Hk, -1).mean(1) / dk
    assert res["state_probe_unit"] == pytest.approx(unit.tolist(), rel=1e-12)


def test_postnorm_metric_is_the_first_order_rmsnorm_error():
    """``r^T M* r`` is the squared error after the per-head RMSNorm (affine weight included) to first order, and a
    rescaled readout (the radial direction) costs nothing when ``eps = 0``."""
    qs, ks, data, maxq = _problem(H=2, Hk=1, D=5)
    ref = GLAReadoutRefiner(qs, ks, data, min_int=0, max_int=maxq, dtype=F64, readout_metric="postnorm")
    delta = torch.randn(data.target.shape, generator=torch.Generator().manual_seed(3), dtype=F64)
    errors = []
    for size in (1e-4, 1e-6):
        exact = ref._postnorm_mse(ref.target + size * delta)
        model = ref._mean_sq(size * delta)
        errors.append(abs(exact / model - 1))
    assert errors[0] < 1e-2 and errors[1] < 1e-4 and errors[1] < errors[0] / 10  # first-order agreement
    flat = GLAReadoutRefiner(qs, ks, dataclasses.replace(data, norm_eps=0.0), min_int=0, max_int=maxq, dtype=F64,
                             readout_metric="postnorm")
    assert float(flat._quad(0.3 * flat.target).abs().max()) < 1e-20
    assert flat._postnorm_mse(1.3 * flat.target) < 1e-20
    assert flat._mean_sq(delta) > 0
    # the pre-norm metric counts the same rescaling in full
    pre = GLAReadoutRefiner(qs, ks, data, min_int=0, max_int=maxq, dtype=F64)
    assert pre._mean_sq(0.3 * pre.target) > 0.01 * pre._mean_sq(pre.target)


def test_postnorm_metric_options_are_validated():
    qs, ks, data, maxq = _problem(H=2, Hk=1, D=5)
    with pytest.raises(ValueError, match="readout_metric must be one of"):
        _run(qs, ks, data, maxq, readout_metric="logits")
    with pytest.raises(ValueError, match="verify='code'"):
        _run(qs, ks, data, maxq, readout_metric="postnorm", verify="code")
    no_norm = dataclasses.replace(data, norm_eps=None, norm_weight=None)
    with pytest.raises(ValueError, match="needs the output RMSNorm's eps"):
        _run(qs, ks, no_norm, maxq, readout_metric="postnorm")
    res = _run(qs, ks, no_norm, maxq)  # the pre-norm metric needs no norm (and reports no post-norm error)
    assert "postnorm_mse_before" not in res and res["readout_metric"] == "prenorm"
    assert all("postnorm_after" not in s for s in res["sides"])
    no_energy = dataclasses.replace(data, teacher_q_energy=None)
    with pytest.raises(ValueError, match="teacher query energy"):
        _run(qs, ks, no_energy, maxq, readout_metric="postnorm", state_lambda=0.5)
    _run(qs, ks, no_energy, maxq, readout_metric="postnorm")  # the readout metric alone needs no query energy
    _run(qs, ks, no_energy, maxq, state_lambda=0.5)  # nor does the pre-norm state term
    _run(qs, ks, dataclasses.replace(data, norm_weight=None), maxq, readout_metric="postnorm", state_lambda=0.5)
    dv = data.v.shape[-1]
    for bad in (dict(norm_weight=torch.ones(dv + 1, dtype=F64)), dict(norm_eps=-1.0), dict(norm_eps=float("nan")),
                dict(teacher_q_energy=torch.ones(3, dtype=F64)), dict(teacher_q_energy=-torch.ones(2, dtype=F64))):
        with pytest.raises(ValueError):
            _run(qs, ks, dataclasses.replace(data, **bad), maxq, readout_metric="postnorm", state_lambda=0.5)


def test_readout_metric_settings_defaults_and_rejections():
    from auto_quant.calibration import gla_refinement as glr

    state, S = gr.GLA_STATE_OBJECTIVE, glr.GLARefineSettings
    assert glr.readout_metric_of(S(mode=state, state_lambda=1.0)) == "postnorm"
    assert glr.readout_metric_of(S()) == "prenorm"
    assert glr.readout_metric_of(S(mode="independent")) is None
    assert glr.readout_metric_of(S(readout_metric="postnorm")) == "postnorm"
    assert glr.readout_metric_of(S(mode=state, state_lambda=1.0, readout_metric="prenorm")) == "prenorm"
    for bad in (dict(readout_metric="logits"), dict(mode="independent", readout_metric="prenorm"),
                dict(mode=state, state_eta=1.0), dict(mode=state, state_lambda=1.0, verify="code"),
                dict(readout_metric="postnorm", weighting="rmsnorm"), dict(readout_metric="postnorm", verify="code"),
                dict(mode=state, state_lambda=1.0, weighting="rmsnorm")):
        with pytest.raises(ValueError):
            glr._check_settings(S(**bad))
    for good in (dict(mode=state, state_eta=1.0, readout_metric="prenorm"), dict(readout_metric="postnorm"),
                 dict(mode=state, state_lambda=0.5), dict(weighting="rmsnorm"), dict(mode="independent")):
        glr._check_settings(S(**good))


# -- data parallel (gloo on CPU; one process per rank) ---------------------------------------------


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _init_gloo(rank: int, world: int, port: int) -> None:
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)


DP_PROBLEM = dict(seed=17, lengths=(7, 5, 6, 4, 7), H=2, Hk=1, D=5)


def _shard_data(data, idx):
    def pick(t):
        return None if t is None else t[idx]

    # the norm and the (global) teacher query energy are not per window
    return GLAReadoutData(pick(data.X), pick(data.v), pick(data.glog), pick(data.target), data.scale, pick(data.mu),
                          pick(data.teacher_k), pick(data.teacher_v), pick(data.teacher_glog), norm_eps=data.norm_eps,
                          norm_weight=data.norm_weight, teacher_q_energy=data.teacher_q_energy)


def _dp_kernel_worker(rank, world, port, out_dir, options):
    import torch.distributed as dist

    from auto_quant.calibration.qk_phase2 import sum_reducer
    from auto_quant.utils.distributed import DPContext, shard_indices

    _init_gloo(rank, world, port)
    try:
        qs, ks, data, maxq = _problem(**DP_PROBLEM)
        idx = torch.tensor(shard_indices(data.X.shape[0], rank, world))
        res = _run(qs, ks, _shard_data(data, idx), maxq, reduce=sum_reducer(DPContext.current(), "cpu"), **options)
        torch.save(dict(q=qs.W_int, k=ks.W_int, res=res), Path(out_dir) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 3])
@pytest.mark.parametrize("options", [dict(verify="block", state_lambda=0.7),
                                     dict(verify="none", state_lambda=0.4, order="kq", gram="recurrent"),
                                     dict(verify="block", num_sweeps=1),
                                     dict(verify="block", state_lambda=0.7, readout_metric="postnorm"),
                                     dict(verify="none", order="kq", gram="recurrent", readout_metric="postnorm")])
def test_data_parallel_kernel_takes_the_single_process_decisions(tmp_path, world, options):
    """Windows split over ranks (uneven for 3), statistics summed by the reducer: same codes, losses, checks (float64)."""
    import torch.multiprocessing as mp

    qs, ks, data, maxq = _problem(**DP_PROBLEM)
    single = _run(qs, ks, data, maxq, **options)
    mp.spawn(_dp_kernel_worker, args=(world, _free_port(), str(tmp_path), options), nprocs=world, join=True)
    for rank in range(world):
        out = torch.load(tmp_path / f"rank{rank}.pt", weights_only=False)
        assert torch.equal(out["q"], qs.W_int) and torch.equal(out["k"], ks.W_int)
        res = out["res"]
        assert res["C"] == pytest.approx(single["C"], rel=1e-14)
        for key in ("loss_before", "loss_after"):
            assert res[key] == pytest.approx(single[key], rel=1e-12, abs=1e-14)
        for side in "qk":
            for key in ("steps", "scored", "accepted", "retired", "block_checks", "block_rollbacks", "code_changes"):
                assert res["stats"][side][key] == single["stats"][side][key]
        if "state_lambda" in options:
            assert res["state_mse_after"] == pytest.approx(single["state_mse_after"], rel=1e-12)
        assert res["postnorm_mse_after"] == pytest.approx(single["postnorm_mse_after"], rel=1e-12)


def _dp_refine_worker(rank, world, port, fp, ptq, out_dir, settings_kw):
    import json

    import torch.distributed as dist

    from auto_quant.calibration import gla_refinement as glr
    from auto_quant.utils.distributed import DPContext

    _init_gloo(rank, world, port)
    try:
        result = glr.refine_gla_checkpoint(fp, ptq, out_dir, glr.GLARefineSettings(**settings_kw), "cpu",
                                           log=lambda _: None, dpc=DPContext.current())
        with open(Path(out_dir).parent / f"{Path(out_dir).name}.rank{rank}.json", "w", encoding="utf-8") as f:
            json.dump(dict(per_layer=result["per_layer"], data_parallel=result["data_parallel"]), f)
    finally:
        dist.destroy_process_group()


def _without_timings(records):
    if isinstance(records, dict):
        return {k: _without_timings(v) for k, v in records.items() if k not in ("timers", "seconds")}
    if isinstance(records, list):
        return [_without_timings(v) for v in records]
    return records


@pytest.mark.parametrize("mode,extra", [("independent", dict(rounds=2, min_gain_eps=0.0)),
                                        (gr.GLA_STATE_OBJECTIVE, dict(state_lambda=0.5)),
                                        (gr.GLA_STATE_OBJECTIVE, dict(state_lambda=0.5, solver_dtype="float64")),
                                        (gr.GLA_STATE_OBJECTIVE, dict(state_lambda=0.05, readout_metric="prenorm",
                                                                      solver_dtype="float64"))])
def test_data_parallel_checkpoint_refinement_matches_one_process(tmp_path, mode, extra):
    import json

    import torch.multiprocessing as mp

    from auto_quant.calibration import gla_refinement as glr

    fp, ptq, _ = _gla_checkpoint(tmp_path)
    tokens = torch.randint(3, 64, (4, 16), generator=torch.Generator().manual_seed(4))
    calib = tmp_path / "calib.pt"
    torch.save(tokens, calib)
    settings_kw = dict(mode=mode, nsamples=4, seqlen=16, calibration_file=str(calib), **extra)
    one = glr.refine_gla_checkpoint(str(fp), str(ptq), str(tmp_path / "one"), glr.GLARefineSettings(**settings_kw),
                                    "cpu", log=lambda _: None)
    assert one["data_parallel"]["world_size"] == 1 and one["data_parallel"]["rank_code_mismatches"] == 0
    mp.spawn(_dp_refine_worker, args=(2, _free_port(), str(fp), str(ptq), str(tmp_path / "two"), settings_kw),
             nprocs=2, join=True)
    two = json.loads((tmp_path / "two" / "gla_qk_refinement.json").read_text())
    dp = two["data_parallel"]
    assert dp["world_size"] == 2 and dp["backend"] == "gloo" and dp["rank_code_mismatches"] == 0
    assert [r["calibration_windows"] for r in dp["ranks"]] == [2, 2]
    assert two["calibration_sha256"] == one["calibration_sha256"]
    assert two["calibration_tokens"] == one["calibration_tokens"] == 64
    ranks = [json.loads((tmp_path / f"two.rank{r}.json").read_text()) for r in range(2)]
    # every rank holds the same (global) records; only its own timings differ
    assert _without_timings(ranks[0]["per_layer"]) == _without_timings(ranks[1]["per_layer"])
    for a, b in zip(one["per_layer"], two["per_layer"]):
        for key in ("calib_readout_mse_before", "calib_state_mse_before", "calib_postnorm_relative_error_before"):
            assert b[key] == pytest.approx(a[key], rel=1e-5)
    w1, w2 = glr.load_checkpoint_tensors(tmp_path / "one"), glr.load_checkpoint_tensors(tmp_path / "two")
    qk = [k for k in w1 if k.endswith(("attn.q_proj.weight", "attn.k_proj.weight"))]
    total = sum(w1[k].numel() for k in qk)
    differ = sum(int((w1[k] != w2[k]).sum()) for k in qk)
    assert all(torch.equal(w1[k], w2[k]) for k in w1 if k not in qk)
    if extra.get("solver_dtype") == "float64":
        assert differ == 0  # float64 kernel statistics: decisions equal up to float64 summation order
    else:
        assert differ <= 0.02 * total  # float32 sums over different window groupings may flip near-ties
    for a, b in zip(one["per_layer"], two["per_layer"]):
        assert b["calib_readout_mse_after"] == pytest.approx(a["calib_readout_mse_after"], rel=1e-2)


def test_global_reductions_over_identical_ranks_leave_the_measurements_unchanged():
    """A reducer that sums ``n`` identical ranks multiplies every sum and count by ``n``: the means do not move."""
    from auto_quant.calibration import gla_refinement as glr

    def four(t):
        return t * 4

    gen = torch.Generator().manual_seed(8)
    target = torch.randn(3, 5, 2, 4, generator=gen)
    assert torch.allclose(glr.rmsnorm_weights(target, 1e-6, four), glr.rmsnorm_weights(target, 1e-6), atol=1e-6)
    q = torch.randn(3, 5, 2, 4, generator=gen)
    assert torch.allclose(glr._teacher_query_energy(q, four), glr._teacher_query_energy(q, None), rtol=1e-12)
    # squared norms in the stream dtype (float32, as before), their mean in float64
    assert torch.allclose(glr._teacher_query_energy(q, None), q.pow(2).sum(-1).double().mean((0, 1)), rtol=1e-12)
    assert glr._rank_totals([1.5, 2], four) == [6.0, 8.0] and glr._rank_totals([1.5, 2], None) == [1.5, 2.0]
