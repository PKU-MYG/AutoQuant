"""ReQuant Phase-2 correctness and reproducibility.

1. An input channel that is zero on every quantized-stream token keeps the
   full teacher contribution: Phase-2 gets the original weight and the
   statistics as collected; Phase-1 stabilization stays in working buffers.
2. A routed expert no calibration token reached on any rank is not refined:
   its Phase-1 weights and quantizers survive exactly.
3. Configuration round trips, paired-cache alignment, activation-quant
   validation, unused reference work and resume identity.

Convention (``n`` aligned tokens, ``W`` original weight, ``Q`` decoded codes,
``X`` full-precision inputs, ``U`` quantized-stream inputs)::

    H = (2/n) U U^T                  C = (2/n) (X - U) U^T
    paired:  G = (W - Q) H + c W C   L(Q) = (2/n) |W U + c (W X - W U) - Q U|^2
    H-only:  G = (W - Q) H           L(Q) = (2/n) |W U - Q U|^2
    dL = d^2 H[j, j] - 2 d G[i, j]   for Q[i, j] <- Q[i, j] + d

``c`` is ``requant.compensation``, by default ``REQUANT_COMPENSATION`` (0.5). Every accepted
move lowers ``L`` for fixed statistics, up to rounding. A solve that is given
``C`` (as collected; it applies ``c`` itself) scores the compensated paired
target, a solve without it the shared-input target ``W U``.
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp

import test_requant_mismatch_policy as t
from auto_quant.algorithms.quantization.act import ActQuantizer, ActQuantWrapper
from auto_quant.calibration import driver
from auto_quant.config import (
    REQUANT_COMPENSATION,
    AutoQuantConfigurationError,
    ExperimentConfig,
    resolve_requant_policy,
)
from auto_quant.kernels import requant as kernel
from auto_quant.kernels.hessian import accumulate_hessian_
from auto_quant.kernels.quant_primitives import WeightQuantizer
from auto_quant.kernels.requant import (
    GPTQReQuant,
    ReQuantConfig,
    _phase2_statistics,
    requant_from_config,
    requant_from_config_batched,
    requant_layer,
)
from auto_quant.modeling.resume_checkpoints import MANIFEST_NAME

#: ``False``: no paired statistic (H-only, target ``W U``); ``True``: paired target ``W U + c (W X - W U)``.
PAIRED = (False, True)
STRATEGIES = ("cyclic", "parallel_greedy")
ALGORITHMS = ("rtn", "gptq", "gptaq")
CPU = torch.device("cpu")


# -- 1. statistics with a zero quantized-stream channel ---------------------------------


def _loss(W, Q, X, U, paired, compensation=REQUANT_COMPENSATION):
    """``L(Q)`` per output row from the data itself, float64. ``X`` / ``U``: ``[tokens, d]``."""
    W, Q, X, U = (v.double() for v in (W, Q, X, U))
    target = ((U + compensation * (X - U)) if paired else U) @ W.T
    return 2.0 * ((target - U @ Q.T) ** 2).mean(dim=0)


def _streams(d=6, tokens=40, dead=(1, 4), seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(tokens, d, generator=g, dtype=torch.float64)
    U = X + 0.3 * torch.randn(tokens, d, generator=g, dtype=torch.float64)
    U[:, list(dead)] = 0.0
    return X, U


def _grid(W, bits=4):
    """Per-row asymmetric grid of ``W`` and its RTN codes, float64."""
    lo, hi = W.min(dim=1, keepdim=True).values.clamp(max=0), W.max(dim=1, keepdim=True).values.clamp(min=0)
    maxq = 2 ** bits - 1
    scale = ((hi - lo) / maxq).expand_as(W).clone()
    zero = torch.round(-lo / scale)
    codes = torch.clamp(torch.round(W / scale) + zero, 0, maxq)
    return scale, zero, codes, maxq


@pytest.mark.parametrize("paired", PAIRED)
def test_candidate_scores_equal_direct_loss_differences_with_a_zero_channel(paired):
    """``dL = d^2 H[j,j] - 2 d G[i,j]`` against the loss recomputed from the data, every single move."""
    X, U = _streams()
    n, d = U.shape
    W = torch.randn(3, d, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    scale, zero, codes, _ = _grid(W)
    Q = (codes - zero) * scale
    H = (2.0 / n) * U.T @ U
    C = (2.0 / n) * (X - U).T @ U
    G = (W - Q) @ H + (REQUANT_COMPENSATION * (W @ C) if paired else 0.0)
    assert bool((H.diagonal() == 0).sum() == 2) and bool(C[1].abs().sum() > 0)  # row of C survives
    base = _loss(W, Q, X, U, paired)
    worst = 0.0
    for i in range(W.shape[0]):
        for j in range(d):
            for k in (-2, -1, 1, 2):
                delta = k * scale[i, j]
                moved = Q.clone()
                moved[i, j] += delta
                direct = (_loss(W, moved, X, U, paired) - base)[i]
                scored = delta ** 2 * H[j, j] - 2.0 * delta * G[i, j]
                worst = max(worst, float((direct - scored).abs()))
                if j in (1, 4):
                    assert float(direct.abs()) < 1e-12  # no evidence: the loss cannot tell
    assert worst < 1e-10, worst


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("paired", PAIRED)
def test_kernel_descends_the_data_loss_and_stops_at_a_single_move_optimum(strategy, paired):
    """float64 kernel on raw statistics: never worse than the start, no improving single move left."""
    X, U = _streams(seed=3)
    n, d = U.shape
    W = torch.randn(4, d, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    scale, zero, codes, maxq = _grid(W)
    start = (codes - zero) * scale
    H = (2.0 / n) * U.T @ U
    C = (2.0 / n) * (X - U).T @ U
    cfg = ReQuantConfig(num_sweeps=60, num_candidates=2, min_gain_eps=0.0, strategy=strategy)
    Q, W_int, moves = requant_from_config(
        W.clone(), start.clone(), codes.clone(), scale, zero, H, C if paired else None, 0, maxq, cfg
    )
    assert torch.equal(Q[:, [1, 4]], start[:, [1, 4]])  # codes on directions without evidence stay
    before, after = _loss(W, start, X, U, paired), _loss(W, Q, X, U, paired)
    assert bool((after <= before + 1e-12).all())
    assert moves > 0 or not paired  # H-only: the RTN start can already be the optimum
    for i in range(W.shape[0]):
        for j in range(d):
            for k in (-2, -1, 1, 2):
                if not 0 <= W_int[i, j] + k <= maxq:
                    continue
                moved = Q.clone()
                moved[i, j] += k * scale[i, j]
                assert float(_loss(W, moved, X, U, paired)[i] - after[i]) > -1e-10, (i, j, k)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_serial_and_batched_solves_agree_with_a_zero_channel(strategy):
    X, U = _streams(seed=5)
    n, d = U.shape
    H = torch.zeros(d, d)
    C = torch.zeros(d, d)
    count = 0
    for rows in (slice(0, 16), slice(16, 40)):
        count = accumulate_hessian_(H, count, U[rows].float(), dXXT=C, fp_inp=X[rows].float().T.contiguous())
    assert torch.equal(C[:, [1, 4]], torch.zeros(d, 2)) and bool(C[[1, 4]].abs().sum() > 0)
    cfg = ReQuantConfig(num_sweeps=4, num_candidates=2, min_gain_eps=0.2, strategy=strategy)
    items = []
    for seed in (7, 8):
        W = torch.randn(4, d, generator=torch.Generator().manual_seed(seed))
        scale, zero, codes, maxq = (v.float() if torch.is_tensor(v) else v for v in _grid(W.double()))
        items.append((W, (codes - zero) * scale, codes, scale, zero))
    serial = [
        requant_from_config(W.clone(), Q.clone(), z.clone(), s, zp, H, C, 0, maxq, cfg)[0]
        for W, Q, z, s, zp in items
    ]
    stacked = [torch.stack([item[k] for item in items]).clone() for k in range(5)]
    batched = requant_from_config_batched(
        *stacked, torch.stack([H, H]), torch.stack([C, C]), 0, maxq, cfg
    )[0]
    for b, (W, start, *_rest) in enumerate(items):
        assert torch.equal(batched[b], serial[b])
        assert bool((_loss(W, serial[b], X, U, True) <= _loss(W, start, X, U, True) + 1e-6).all())
        assert torch.equal(serial[b][:, [1, 4]], start[:, [1, 4]])


def test_phase2_statistics_are_the_raw_ones_and_only_underflow_is_repaired():
    X, U = _streams()
    n = U.shape[0]
    H = ((2.0 / n) * U.T @ U).float()
    C = ((2.0 / n) * (X - U).T @ U).float()
    H2, C2 = _phase2_statistics(H, C)
    assert H2 is H and C2 is C  # shared, not copied, not modified
    # float32 underflow: the diagonal is 0 while cross products of the tiny channel are not.
    Hu, Cu = H.clone(), C.clone()
    Hu[1, 0] = Hu[0, 1] = 1e-30
    Cu[2, 1] = 1e-30
    kept = Hu.clone(), Cu.clone()
    H3, C3 = _phase2_statistics(Hu, Cu)
    assert torch.equal(Hu, kept[0]) and torch.equal(Cu, kept[1])  # inputs untouched
    assert float(H3[1].abs().sum()) == 0 and float(H3[:, 1].abs().sum()) == 0 and float(C3[:, 1].abs().sum()) == 0
    assert torch.equal(C3[1], C[1]) and bool(C3[1].abs().sum() > 0)  # the reference row is kept


def _a4_counterexample(second=-0.03):
    """``W = [1.49, 7]``, ``X = [1, second]`` over 12 tokens; A4 rounds the second input to zero."""
    W = torch.tensor([[1.49, 7.0]])
    X = torch.tensor([1.0, second]).repeat(4, 3, 1)
    act = ActQuantizer()
    act.configure(bits=4, sym=False, clip_ratio=0.9)
    act.find_params(X)
    U = act(X)
    grid = WeightQuantizer()
    grid.configure(4, perchannel=True, sym=True, clip_scale_search=False)
    grid.find_params(W)
    assert float(grid.scale.flatten()[0]) == 1.0  # unit grid
    return W, X, U, grid


def _solve_counterexample(algorithm, strategy, paired=True, second=-0.03, copies=1, workers=1):
    """Refine ``copies`` instances of the counterexample; returns ``(start, final, loss)`` of the first.

    ``paired=False`` is the H-only solve of the same linear: Phase-2 gets no
    reference inputs (GPTAQ's Phase-1 still does).
    """
    W, X, U, grid = _a4_counterexample(second)
    refs = [X[i:i + 2].reshape(-1, 2).T.contiguous() for i in (0, 2)]
    opts = dict(requant_sweeps=4, requant_candidates=2, requant_min_gain_eps=0.2, requant_strategy=strategy)

    def loss(Q):
        return float(_loss(W, Q, X.reshape(-1, 2), U.reshape(-1, 2), paired)[0])

    if algorithm == "rtn":
        block = t._OneLinearBlock(2, 1)
        linear = block.linear()
        linear.weight.data = grid.fake_quantize(W)[0].clone()
        start = linear.weight.data.clone()
        requant_layer(
            block, {"proj": linear}, [["proj"]], 0, {"model.layers.0.proj": grid}, {"model.layers.0.proj": W},
            U, None, None, None, SimpleNamespace(**opts, solve_intra_parallel=1), CPU,
            fp_inputs_cache={"proj": refs} if paired else None, forward_batch_size=2, context_batch_size=2,
            require_paired=paired,
        )
        return start, linear.weight.data.clone(), loss
    solvers = []
    for _ in range(copies):
        linear = t._OneLinearBlock(2, 1).linear()
        linear.weight.data = W.clone()
        gptaq = algorithm == "gptaq"
        solver = GPTQReQuant(linear, use_dxxt=paired or gptaq, use_phase1_dxxt=gptaq, use_phase2_dxxt=paired)
        solver.quantizer = copy.deepcopy(grid)
        if solver.use_dxxt:
            solver.fp_inp = [ref.clone() for ref in refs]
        for i in (0, 2):
            solver.add_batch(U[i:i + 2], None)
        solver.fasterquant(alpha=0.25, defer_requant=True, linear_name="proj", **opts)
        solvers.append(solver)
    start = solvers[0].layer.weight.data.clone()
    kernel._execute_requant_jobs([s._pending_requant for s in solvers], workers=workers, device=CPU)
    finals = [s.layer.weight.data.clone() for s in solvers]
    assert all(torch.equal(final, finals[0]) for final in finals)
    return start, finals[0], loss


def test_a4_counterexample_is_the_reported_one():
    W, X, U, _ = _a4_counterexample()
    assert torch.allclose(U[0, 0], torch.tensor([0.927, 0.0]), atol=1e-6)
    Xf, Uf = X.reshape(-1, 2), U.reshape(-1, 2)
    one, two = torch.tensor([[1.0, 7.0]]), torch.tensor([[2.0, 7.0]])
    # The move 1 -> 2 of the first code that the masked teacher used to take, as reported
    # (coefficients 0.25 and 1), and at the fixed compensation 0.5: it raises the loss at each.
    assert float(_loss(W, one, Xf, Uf, True, 0.25)) == pytest.approx(0.367949, abs=2e-6)
    assert float(_loss(W, two, Xf, Uf, True, 0.25)) == pytest.approx(0.496162, abs=2e-6)
    assert float(_loss(W, one, Xf, Uf, True, 1.0)) == pytest.approx(0.249218, abs=2e-6)
    assert float(_loss(W, two, Xf, Uf, True, 1.0)) == pytest.approx(0.658952, abs=2e-6)
    assert REQUANT_COMPENSATION == 0.5
    assert float(_loss(W, one, Xf, Uf, True)) == pytest.approx(0.325810, abs=2e-6)
    assert float(_loss(W, two, Xf, Uf, True)) == pytest.approx(0.547864, abs=2e-6)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("paired", PAIRED)
def test_zero_activation_channel_keeps_the_teacher_contribution(algorithm, strategy, paired):
    start, final, loss = _solve_counterexample(algorithm, strategy, paired)
    assert loss(final) <= loss(start) + 1e-7, (start, final)
    assert float(final[0, 0]) == 1.0  # 1 -> 2 would raise L under either target
    # The column without evidence keeps its Phase-1 code: RTN's 7, GPTQ's quantized 0.
    assert torch.equal(final[:, 1], start[:, 1])
    assert float(start[0, 1]) == (7.0 if algorithm == "rtn" else 0.0)


@pytest.mark.parametrize("algorithm", ("gptq", "gptaq"))
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_zero_channel_counterexample_serial_and_batched_jobs_agree(algorithm, strategy):
    serial = _solve_counterexample(algorithm, strategy, copies=3, workers=1)[1]
    batched = _solve_counterexample(algorithm, strategy, copies=3, workers=0)[1]
    assert torch.equal(serial, batched) and float(serial[0, 0]) == 1.0


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_beneficial_move_is_still_accepted_next_to_a_zero_channel(algorithm, strategy):
    """Positive control: with ``X_2 = +0.02`` the teacher term favours code 2, and it is taken."""
    W, X, U, _ = _a4_counterexample(0.02)
    assert float(U[0, 0, 1]) == 0.0 and float(U[0, 0, 0]) > 0.85
    start, final, loss = _solve_counterexample(algorithm, strategy, second=0.02)
    assert float(start[0, 0]) == 1.0 and float(final[0, 0]) == 2.0
    assert loss(final) < loss(start) - 0.05
    assert torch.equal(final[:, 1], start[:, 1])


def _shared_group(algorithm, *, act_order, group_size, strategy, seed=0):
    """Two linears of one sequential group solved from one shared ``H`` / ``dXXT`` (channel 2 dead)."""
    d, out = 6, 4
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(3, 2, 5, d, generator=g)
    U = X + 0.3 * torch.randn(3, 2, 5, d, generator=g)
    U[..., 2] = 0.0
    solvers, originals = [], []
    for k in range(2):
        linear = t._OneLinearBlock(d, out).linear()
        linear.weight.data = torch.randn(out, d, generator=g)
        originals.append(linear.weight.data.clone())
        solver = GPTQReQuant(linear, use_dxxt=True, use_phase1_dxxt=algorithm == "gptaq", use_phase2_dxxt=True)
        solver.quantizer = WeightQuantizer()
        solver.quantizer.configure(4, perchannel=True, sym=False, clip_scale_search=False,
                                   weight_groupsize=group_size)
        solvers.append(solver)
    first, second = solvers
    first.fp_inp = [X[b].reshape(-1, d).T.contiguous() for b in range(3)]
    for b in range(3):
        first.add_batch(U[b], None)
    second.H, second.dXXT, second.nsamples = first.H, first.dXXT, first.nsamples
    shared = first.H, first.dXXT
    raw = first.H.clone(), first.dXXT.clone()
    options = dict(
        groupsize=group_size, actorder=act_order, static_groups=act_order and group_size != -1,
        alpha=0.25, requant_sweeps=4, requant_candidates=2, requant_min_gain_eps=0.2,
        requant_strategy=strategy, defer_requant=True,
    )
    return SimpleNamespace(solvers=solvers, originals=originals, X=X.reshape(-1, d), U=U.reshape(-1, d),
                           shared=shared, raw=raw, options=options)


def _quantizer_state(quantizer):
    state = {"scale": quantizer.scale.clone(), "zero": quantizer.zero.clone()}
    if getattr(quantizer, "g_idx", None) is not None:
        state["g_idx"] = quantizer.g_idx.clone()
    return state


@pytest.mark.parametrize("algorithm", ("gptq", "gptaq"))
@pytest.mark.parametrize("act_order", (False, True))
@pytest.mark.parametrize("group_size", (-1, 2))
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_phase1_stabilization_stays_out_of_phase2_and_of_shared_statistics(
    algorithm, act_order, group_size, strategy
):
    fx = _shared_group(algorithm, act_order=act_order, group_size=group_size, strategy=strategy)
    jobs = []
    for k, solver in enumerate(fx.solvers):
        solver.fasterquant(linear_name=f"linear{k}", **fx.options)
        # Neither the dead-column handling, damping nor the act-order permutation touched them.
        assert torch.equal(fx.shared[0], fx.raw[0]) and torch.equal(fx.shared[1], fx.raw[1])
        jobs.append(solver._pending_requant)
    for job, original in zip(jobs, fx.originals):
        inv = slice(None) if job.invperm is None else job.invperm
        assert torch.equal(job.W_orig[:, inv], original)  # the original weight, dead column included
        assert torch.equal(job.H_orig[:, inv][inv], fx.raw[0]) and torch.equal(job.dXXT[:, inv][inv], fx.raw[1])
        if not act_order:  # no per-linear copy: both jobs read the group's storage
            assert job.H_orig.data_ptr() == fx.shared[0].data_ptr()
            assert job.dXXT.data_ptr() == fx.shared[1].data_ptr()
    phase1 = [s.layer.weight.data.clone() for s in fx.solvers]
    grids = [_quantizer_state(s.quantizer) for s in fx.solvers]
    kernel._execute_requant_jobs(jobs, workers=1, device=CPU)
    for solver, original, start, grid in zip(fx.solvers, fx.originals, phase1, grids):
        final = solver.layer.weight.data
        assert torch.equal(final[:, 2], start[:, 2])  # Phase-1 codes where there is no evidence
        before, after = (_loss(original, Q, fx.X, fx.U, True) for Q in (start, final))
        assert bool((after <= before + 1e-5 * (1 + before)).all()), (before, after)
        now = _quantizer_state(solver.quantizer)
        assert now.keys() == grid.keys() and all(torch.equal(now[key], grid[key]) for key in grid)
        assert torch.equal(fx.shared[0], fx.raw[0]) and torch.equal(fx.shared[1], fx.raw[1])


# -- 2. unobserved routed experts ---------------------------------------------------------


def _experts(model):
    return model.model.language_model.layers[0].mlp.experts


def _run_and_observe(config, model, batches, **kwargs):
    """Run the driver; returns quantizers, per-block outcome counts, Phase-2 job names, experts called."""
    counts, jobs, seen = [], [], set()
    real_persist = driver._persist_block
    real_driver, real_kernel = driver._execute_requant_jobs, kernel._execute_requant_jobs

    def persist(session, block):
        counts.append(dict(block.objectives))
        return real_persist(session, block)

    def spy(real):
        def run(pending, **kw):
            jobs.extend(job.name for job in pending)
            return real(pending, **kw)
        return run

    hooks = [
        module.register_forward_pre_hook(lambda _m, args, i=i: seen.add(i) if args[0].shape[0] else None)
        for i, module in enumerate(_experts(model))
    ]
    run = driver.run_rtn if str(config.algorithm) == "rtn" else driver.run_gptq_family
    try:
        with patch.object(driver, "_persist_block", persist), \
                patch.object(driver, "_execute_requant_jobs", spy(real_driver)), \
                patch.object(kernel, "_execute_requant_jobs", spy(real_kernel)):
            quantizers = dict(run(model, config, batches, device="cpu", seqlen=t.T, **kwargs))
    finally:
        for hook in hooks:
            hook.remove()
    return SimpleNamespace(quantizers=quantizers, counts=counts, jobs=jobs, seen=seen)


def _expert_state(model, quantizers, i):
    state = {f"w.{k}": v.clone() for k, v in _experts(model)[i].state_dict().items()}
    for key, quantizer in quantizers.items():
        if f".experts.{i}." in key:
            state.update({f"{key}.{name}": value for name, value in _quantizer_state(quantizer).items()})
    return state


def _same_state(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[key], b[key]) for key in a)


ONE_WINDOW = [torch.full((1, t.T), 3, dtype=torch.long)]  # routes to two of the four experts


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("a_bits", (4, 16))
def test_unobserved_experts_keep_their_phase1_weights_and_quantizers(algorithm, a_bits):
    model = t._build(T=t.T, n_layers=1, seed=5)
    plain = copy.deepcopy(model)
    plain_run = driver.run_rtn if algorithm == "rtn" else driver.run_gptq_family
    plain_q = dict(plain_run(plain, t._toy_config(algorithm, a_bits=a_bits, use_requant=False),
                             None if algorithm == "rtn" else ONE_WINDOW, device="cpu", seqlen=t.T))
    nonzero = [sum(int(p.count_nonzero()) for p in e.parameters()) for e in _experts(plain)]
    run = _run_and_observe(t._toy_config(algorithm, a_bits=a_bits), model, ONE_WINDOW)
    unseen = sorted(set(range(4)) - run.seen)
    assert len(unseen) == 2 and len(run.seen) == 2
    for i in unseen:
        assert _same_state(_expert_state(model, run.quantizers, i), _expert_state(plain, plain_q, i)), i
        assert sum(int(p.count_nonzero()) for p in _experts(model)[i].parameters()) == nonzero[i] > 300
        assert not any(f".experts.{i}." in name for name in run.jobs)  # skipped, not solved
    # Reported apart from the H-only solves of the observed experts, which are still refined.
    per_expert = sum(1 for name in dict(_experts(model)[0].named_modules()) if name.endswith("_proj"))
    assert run.counts[0]["unobserved"] == per_expert * len(unseen)
    assert run.counts[0]["h_only_routed"] == per_expert * len(run.seen)
    for i in run.seen:
        assert sum(f".experts.{i}." in name for name in run.jobs) == per_expert


def test_empty_batches_and_unobserved_linears_never_divide_by_zero():
    H, C = torch.zeros(3, 3), torch.zeros(3, 3)
    assert accumulate_hessian_(H, 0, torch.zeros(1, 0, 3), dXXT=C, fp_inp=torch.zeros(3, 0)) == 0
    assert accumulate_hessian_(H, 0, torch.zeros(0, 3)) == 0 and not H.any()
    count = accumulate_hessian_(H, 0, torch.ones(1, 2, 3), dXXT=C, fp_inp=torch.ones(3, 2))
    kept = H.clone()
    assert accumulate_hessian_(H, count, torch.zeros(1, 0, 3)) == 2 and torch.equal(H, kept)
    with pytest.raises(ValueError, match="same tokens"):  # refused before anything is modified
        accumulate_hessian_(H, count, torch.ones(1, 2, 3), dXXT=C, fp_inp=torch.ones(3, 5))
    assert torch.equal(H, kept)
    # A linear that only ever saw an empty batch: Phase-1 as before, no Phase-2 job.
    linear = t._OneLinearBlock(3, 2).linear()
    original = linear.weight.data.clone()
    solver = GPTQReQuant(linear, use_dxxt=False)
    solver.quantizer = WeightQuantizer()
    solver.quantizer.configure(4, perchannel=True, sym=False, clip_scale_search=False)
    solver.add_batch(torch.zeros(1, 0, 3), None)
    solver.fasterquant(requant_sweeps=4, defer_requant=True)
    assert solver.requant_skipped == "unobserved" and solver._pending_requant is None
    reference = copy.deepcopy(solver.quantizer)
    assert torch.equal(linear.weight.data, reference.fake_quantize(original)[0])


def test_observed_group_with_a_zero_channel_is_solved_not_skipped():
    """A zero channel inside an observed group is not a missing observation."""
    fx = t._boundary_fixture()
    fx.U[..., 0] = 0.0
    solved = t._refine_layer(fx, paired=True, require_paired=True)
    assert solved == {"paired": 1, "residual": 0, "h_only": 0, "h_only_routed": 0, "unobserved": 0}
    assert torch.equal(fx.linear.weight.data[:, 0], fx.rtn[:, 0])  # RTN codes kept, not zeroed
    assert bool(fx.rtn[:, 0].abs().sum() > 0) and not torch.equal(fx.linear.weight.data, fx.rtn)


# Rank 0 gets the first window (experts 0 and 2), rank 1 the second (experts 2 and 3):
# expert 1 is unobserved everywhere, experts 0 and 3 are empty on one rank only.
TWO_SHARDS = [torch.full((1, t.T), 3, dtype=torch.long), torch.full((1, t.T), 2, dtype=torch.long)]


def _unobserved_worker(rank, world, init_file, out, algorithm, expert_parallel):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        model = t._build(T=t.T, n_layers=1, seed=5)
        run = _run_and_observe(t._toy_config(algorithm, a_bits=4), model, TWO_SHARDS,
                               expert_parallel_solve="true" if expert_parallel else "false")
        torch.save(
            {"state": model.state_dict(), "experts": [_expert_state(model, run.quantizers, i) for i in range(4)],
             "counts": run.counts, "jobs": run.jobs, "seen": sorted(run.seen)},
            f"{out}_{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "algorithm, expert_parallel", [("rtn", False), ("rtn", True), ("gptq", False), ("gptaq", True)],
    ids=["rtn-data-parallel", "rtn-expert-parallel", "gptq-data-parallel", "gptaq-expert-parallel"],
)
def test_two_ranks_skip_globally_unobserved_experts_and_refine_locally_empty_ones(
    tmp_path, algorithm, expert_parallel
):
    mp.spawn(
        _unobserved_worker,
        args=(2, str(tmp_path / "init"), str(tmp_path / "res"), algorithm, expert_parallel),
        nprocs=2, join=True,
    )
    ranks = [torch.load(tmp_path / f"res_{r}.pt", weights_only=False) for r in range(2)]
    for name, tensor in ranks[0]["state"].items():
        assert torch.equal(tensor, ranks[1]["state"][name]), name  # same collectives, same result
    seen = [set(res["seen"]) for res in ranks]
    unseen = set(range(4)) - seen[0] - seen[1]
    local_only = seen[0] ^ seen[1]  # empty on one rank, observed on the other
    assert (seen, unseen, local_only) == ([{0, 2}, {2, 3}], {1}, {0, 3})

    plain = t._build(T=t.T, n_layers=1, seed=5)
    plain_run = driver.run_rtn if algorithm == "rtn" else driver.run_gptq_family
    plain_q = dict(plain_run(plain, t._toy_config(algorithm, a_bits=4, use_requant=False),
                             None if algorithm == "rtn" else TWO_SHARDS, device="cpu", seqlen=t.T))
    single = t._build(T=t.T, n_layers=1, seed=5)
    single_run = _run_and_observe(t._toy_config(algorithm, a_bits=4), single, TWO_SHARDS)
    per_expert = sum(1 for name, _ in _experts(plain)[0].named_modules() if name.endswith("_proj"))
    for i in unseen:
        for res in ranks:  # exactly Phase-1, weights and quantizers, on every rank
            assert _same_state(res["experts"][i], _expert_state(plain, plain_q, i)), i
        assert not any(f".experts.{i}." in name for res in ranks for name in res["jobs"])
    for i in local_only:
        solved = [sum(f".experts.{i}." in name for name in res["jobs"]) for res in ranks]
        # Data parallel: every rank solves it from the merged statistics, also the rank
        # without local tokens. Expert parallel: its owner does, wherever the tokens were.
        assert (sorted(solved) == [0, per_expert]) if expert_parallel else (solved == [per_expert] * 2), solved
        assert _same_state(ranks[0]["experts"][i], _expert_state(single, single_run.quantizers, i)), i
        assert not _same_state(ranks[0]["experts"][i], _expert_state(plain, plain_q, i))  # refined
    skipped = [res["counts"][0]["unobserved"] for res in ranks]
    expected = per_expert * len(unseen)
    assert (sum(skipped) == expected) if expert_parallel else (skipped == [expected] * 2), skipped
    assert single_run.counts[0]["unobserved"] == expected


# -- 3. configuration, calibration and resume ---------------------------------------------


def _round_trip(cli, tmp_path, *argv):
    """Parse ``argv``, save the resolved experiment, load it back with no further flags."""
    path = tmp_path / "resolved.yaml"
    cli._experiment_from_args(t._cli_args(cli, *argv)).save(str(path))
    return path, cli._build_standalone_quant_config(t._cli_args(cli, "--config", str(path)))


@pytest.mark.parametrize("alpha", (0.75, 0.0, 1.0))
def test_gptaq_alpha_survives_a_saved_configuration(tmp_path, alpha):
    cli = t._load_cli()
    path, restored = _round_trip(cli, tmp_path, "--algorithm", "gptaq", "--requant", "--alpha", str(alpha))
    assert restored.alpha == alpha
    assert ExperimentConfig.load(str(path)).quant.alpha == alpha
    assert resolve_requant_policy(restored).alpha == alpha
    # Explicit flags still win over the file, zero included.
    for flag in (0.1, 0.0):
        flags = cli._build_standalone_quant_config(t._cli_args(cli, "--config", str(path), "--alpha", str(flag)))
        assert flags.alpha == flag


def test_the_removed_compensation_coefficient_is_refused_not_ignored(tmp_path, capsys):
    """``requant.beta`` no longer exists: the flag and a configuration file that still set it say so."""
    cli = t._load_cli()
    with pytest.raises(SystemExit):
        t._cli_args(cli, "--algorithm", "gptaq", "--requant", "--requant-beta", "0.5")
    assert "requant.beta was removed" in capsys.readouterr().err
    stale = "  algorithm: gptaq\n  use_requant: true\n  requant:\n    beta: 0.5\n"
    with pytest.raises(AutoQuantConfigurationError, match="requant.beta was removed"):
        cli._build_standalone_quant_config(t._cli_args(cli, "--config", _yaml(tmp_path, stale)))
    # A configuration saved by this release carries no such field.
    path, restored = _round_trip(cli, tmp_path, "--algorithm", "gptaq", "--requant")
    assert "beta" not in path.read_text() and not hasattr(restored.requant, "beta")
    assert not hasattr(resolve_requant_policy(restored), "beta")


def test_defaults_are_unregularized_and_shared_by_every_path(tmp_path):
    cli = t._load_cli()
    _path, restored = _round_trip(cli, tmp_path, "--algorithm", "gptaq", "--requant")
    for config in (restored, cli._build_standalone_quant_config(t._cli_args(cli, "--algorithm", "gptaq", "--requant")),
                   ExperimentConfig().quant):
        assert (config.alpha, config.requant.min_gain_eps, str(config.requant.threshold)) == (0.25, 0.2, "exact")
        assert (config.requant.lambda_anchor, config.requant.early_stop_consecutive_cols) == (0.0, 0)
    assert not ExperimentConfig().quant.use_requant  # ReQuant stays opt-in


def _yaml(tmp_path, quant):
    path = tmp_path / "input.yaml"
    path.write_text("pretrained_model: model\noutput_dir: out\nquant:\n" + quant)
    return str(path)


def test_requant_selector_alone_means_rtn_with_refinement(tmp_path):
    cli = t._load_cli()
    args = t._cli_args(cli, "--config", _yaml(tmp_path, "  algorithm: requant\n"))
    config = cli._build_standalone_quant_config(args)
    assert (args.algorithm, args.requant) == ("rtn", True)
    assert str(config.algorithm) == "rtn" and resolve_requant_policy(config).enabled
    again = t._cli_args(cli, "--config", _yaml(tmp_path, "  algorithm: requant\n  use_requant: true\n"))
    assert (again.algorithm, again.requant) == ("rtn", True)
    with pytest.raises(AutoQuantConfigurationError, match="use_requant is false"):
        t._cli_args(cli, "--config", _yaml(tmp_path, "  algorithm: requant\n  use_requant: false\n"))
    plain = t._cli_args(cli, "--config", _yaml(tmp_path, "  algorithm: rtn\n"))
    assert (plain.algorithm, plain.requant) == ("rtn", False)


def test_requant_selector_through_the_python_api(tmp_path):
    from auto_quant import ReQuantConfig as ReQuantPreset
    from auto_quant.config import QuantConfig

    loaded = ExperimentConfig.load(_yaml(tmp_path, "  algorithm: requant\n")).quant
    assert loaded.use_requant and resolve_requant_policy(loaded).enabled
    assert resolve_requant_policy(loaded).algorithm == "rtn"
    assert QuantConfig.new(algorithm="requant").use_requant
    assert not QuantConfig.new(algorithm="rtn").use_requant  # ReQuant stays opt-in
    saved = tmp_path / "saved.yaml"
    ExperimentConfig.load(_yaml(tmp_path, "  algorithm: requant\n")).save(str(saved))
    assert ExperimentConfig.load(str(saved)).quant.use_requant
    for contradiction in (
        lambda: ExperimentConfig.load(_yaml(tmp_path, "  algorithm: requant\n  use_requant: false\n")),
        lambda: QuantConfig.new(algorithm="requant", use_requant=False),
        lambda: loaded.update_with(use_requant=False),
    ):
        with pytest.raises(AutoQuantConfigurationError, match="use_requant is false"):
            contradiction()
    # The preset class refines by default; built with the refinement off it is refused, not run as plain RTN.
    assert resolve_requant_policy(ReQuantPreset()).enabled
    model = t._build(T=t.T, n_layers=1, seed=5)
    pristine = copy.deepcopy(model)
    with pytest.raises(AutoQuantConfigurationError, match="use_requant is false"):
        driver.run_rtn(model, ReQuantPreset(use_requant=False), t._toy_batches(), device="cpu", seqlen=t.T)
    assert t._same_weights(model, pristine)


def test_anchor_and_early_stop_round_trip_and_reach_the_gptaq_solver(tmp_path):
    """The only place a nonzero anchor is exercised: an isolated GPTAQ configuration."""
    cli = t._load_cli()
    quant = ("  algorithm: gptaq\n  use_requant: true\n  requant:\n    lambda_anchor: 0.8\n"
             "    early_stop_consecutive_cols: 37\n")
    args = t._cli_args(cli, "--config", _yaml(tmp_path, quant))
    config = cli._build_standalone_quant_config(args)
    assert (config.requant.lambda_anchor, config.requant.early_stop_consecutive_cols) == (0.8, 37)
    saved = tmp_path / "saved.yaml"
    cli._experiment_from_args(args).save(str(saved))
    again = cli._build_standalone_quant_config(t._cli_args(cli, "--config", str(saved)))
    assert (again.requant.lambda_anchor, again.requant.early_stop_consecutive_cols) == (0.8, 37)
    flags = cli._build_standalone_quant_config(t._cli_args(
        cli, "--config", str(saved), "--requant-lambda-anchor", "0", "--requant-early-stop-consecutive-cols", "0"))
    assert (flags.requant.lambda_anchor, flags.requant.early_stop_consecutive_cols) == (0.0, 0)

    seen = []
    real = driver._execute_requant_jobs

    def spy(pending, **kwargs):
        seen.extend((job.cfg.lambda_anchor, job.cfg.early_stop_consecutive_cols) for job in pending)
        return real(pending, **kwargs)

    run_config = t._toy_config("gptaq", lambda_anchor=0.8, early_stop_consecutive_cols=37)
    with patch.object(driver, "_execute_requant_jobs", spy):
        driver.run_gptq_family(t._build(T=t.T, n_layers=1, seed=5), run_config, t._toy_batches(),
                               device="cpu", seqlen=t.T)
    assert seen and set(seen) == {(0.8, 37)}


def test_rtn_has_no_anchor_and_says_so_before_touching_the_model(tmp_path):
    cli = t._load_cli()
    quant = "  algorithm: rtn\n  use_requant: true\n  requant:\n    lambda_anchor: 0.8\n"
    with pytest.raises(AutoQuantConfigurationError, match="not supported with RTN"):
        cli._build_standalone_quant_config(t._cli_args(cli, "--config", _yaml(tmp_path, quant)))
    model = t._build(T=t.T, n_layers=1, seed=5)
    pristine = copy.deepcopy(model)
    with pytest.raises(AutoQuantConfigurationError, match="not supported with RTN"):
        driver.run_rtn(model, t._toy_config("rtn", lambda_anchor=0.8), t._toy_batches(), device="cpu", seqlen=t.T)
    assert t._same_weights(model, pristine)
    # Plain RTN never refines, so the unused value is not an error there.
    driver.run_rtn(model, t._toy_config("rtn", use_requant=False, lambda_anchor=0.8), None, device="cpu", seqlen=t.T)
    # Early stop is a cyclic ReQuant option of every initialiser.
    seen = []
    real = kernel._execute_requant_jobs

    def spy(pending, **kwargs):
        seen.extend(job.cfg.early_stop_consecutive_cols for job in pending)
        return real(pending, **kwargs)

    with patch.object(kernel, "_execute_requant_jobs", spy):
        driver.run_rtn(t._build(T=t.T, n_layers=1, seed=5), t._toy_config("rtn", early_stop_consecutive_cols=5),
                       t._toy_batches(), device="cpu", seqlen=t.T)
    assert seen and set(seen) == {5}


def _tampered_capture(edit):
    real = driver._capture_fp_block_inputs

    def capture(*args, **kwargs):
        cache = real(*args, **kwargs)
        for items in cache.fp_cache.values():
            if items:
                edit(items)
        return cache

    return patch.object(driver, "_capture_fp_block_inputs", capture)


@pytest.mark.parametrize("algorithm", ("gptq", "gptaq"))
@pytest.mark.parametrize(
    "edit, error",
    [
        (lambda items: items.insert(0, items[-1].clone()), "9 full-precision input batches for 8 statistics"),
        (lambda items: items.pop(), "7 full-precision input batches for 8 statistics"),
        (lambda items: items.__setitem__(3, items[3][:, :-1].clone()), "same tokens"),
    ],
    ids=["duplicate-prepended", "one-missing", "token-count-differs"],
)
def test_misaligned_reference_caches_are_rejected_before_the_solve(algorithm, edit, error):
    model = t._build(T=t.T, n_layers=1, seed=5)
    pristine = copy.deepcopy(model)
    batches = [batch[i:i + 1] for batch in t._toy_batches() for i in range(batch.shape[0])]  # 8 forwards
    with _tampered_capture(edit), pytest.raises((RuntimeError, ValueError), match=error):
        driver.run_gptq_family(model, t._toy_config(algorithm, a_bits=4), batches, device="cpu", seqlen=t.T)
    assert t._same_weights(model, pristine)  # nothing was solved from misaligned statistics
    assert not any(isinstance(m, ActQuantWrapper) for m in model.modules())


def _leftovers(model):
    wrappers = sum(isinstance(m, ActQuantWrapper) for m in model.modules())
    hooks = sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())
    return wrappers, hooks


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("a_bits", (4, 16))
def test_invalid_activation_settings_fail_before_wrapping_and_leave_no_trace(algorithm, a_bits):
    model = t._build(T=t.T, n_layers=2, seed=5)
    pristine = copy.deepcopy(model)
    bad = t._toy_config(algorithm, a_bits=a_bits)
    bad.a_clip_ratio = 1.5
    wraps = algorithm != "rtn" or a_bits < 16  # RTN at A16 installs no wrappers and never reads the ratio
    if wraps:
        with pytest.raises(ValueError, match="clip_ratio"):
            t._run_toy(bad, model=model)
        assert _leftovers(model) == (0, 0) and t._same_weights(model, pristine)
    # The same model then quantizes exactly like a fresh one.
    good = t._toy_config(algorithm, a_bits=a_bits)
    t._run_toy(good, model=model)
    assert _leftovers(model) == (0, 0)
    assert t._same_weights(model, t._run_toy(good, model=copy.deepcopy(pristine)).model)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_a_failure_while_opening_a_block_removes_the_wrappers_it_installed(algorithm):
    model = t._build(T=t.T, n_layers=2, seed=5)
    from auto_quant.modeling.analyzer import ModelAnalyzer

    def broken(self, layer):
        raise RuntimeError("analyzer failed")

    with patch.object(ModelAnalyzer, "get_sequential_groups", broken), \
            pytest.raises(RuntimeError, match="analyzer failed"):
        t._run_toy(t._toy_config(algorithm, a_bits=4), model=model)
    assert _leftovers(model) == (0, 0)


def _capture_calls(config):
    calls = []
    real = driver._capture_fp_block_inputs

    def capture(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    with patch.object(driver, "_capture_fp_block_inputs", capture):
        run = t._run_toy(config)
    return run, len(calls)


@pytest.mark.parametrize("use_requant", (True, False))
def test_gptaq_without_any_consumer_does_no_reference_work(use_requant):
    """``alpha = 0`` and an H-only Phase-2: no FP bank, no capture; a nonzero ``alpha`` keeps both."""
    idle, idle_calls = _capture_calls(
        t._toy_config("gptaq", a_bits=4, alpha=0.0, mismatch="none", use_requant=use_requant)
    )
    assert idle_calls == 0 and idle.session.fp_inps is None
    gptq = t._run_toy(t._toy_config("gptq", a_bits=4, mismatch="none", use_requant=use_requant))
    assert t._same_weights(idle.model, gptq.model)  # exactly GPTQ, as it always was at alpha = 0
    active, active_calls = _capture_calls(
        t._toy_config("gptaq", a_bits=4, alpha=0.25, mismatch="none", use_requant=use_requant)
    )
    assert active_calls > 0 and active.session.fp_inps is not None
    assert all(job.dxxt is None for job in active.jobs)  # Phase-1 correction only
    assert not t._same_weights(active.model, idle.model)
    # ``alpha = 0`` with a paired Phase-2 still captures: Phase-2 is the consumer.
    paired, paired_calls = _capture_calls(t._toy_config("gptaq", a_bits=4, alpha=0.0, mismatch="paired"))
    assert paired_calls > 0 and any(job.dxxt is not None for job in paired.jobs)


def _as_release_before_the_statistics_fix(out, version):
    """Rewrite the manifest identity as ``version`` (2: before requant.mismatch, 3: before the fix) wrote it."""
    path = out / MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    dropped = {"config_effective", "phase2_statistics"} | ({"requant_objective"} if version == 2 else set())
    identity = {k: v for k, v in manifest["run_identity"].items() if k not in dropped}
    manifest["run_identity"] = {**identity, "version": version}
    path.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize(
    "algorithm, first, second",
    [
        # Without a paired linear there is no row constant: ``exact`` computes what ``surrogate`` does.
        ("rtn", {"mismatch": "none", "threshold": "exact"}, {"mismatch": "none", "threshold": "surrogate"}),
        ("rtn", {"mismatch": "none", "threshold": "surrogate"}, {"mismatch": "none", "threshold": "exact"}),
        ("gptaq", {"mismatch": "none", "threshold": "exact"}, {"mismatch": "none", "threshold": "surrogate"}),
        ("gptq", {"mismatch": "none", "threshold": "surrogate"}, {"mismatch": "none", "threshold": "exact"}),
    ],
)
def test_equivalent_h_only_configurations_resume_each_other(t_source, tmp_path, algorithm, first, second):
    """Two spellings of one H-only computation: one effective fingerprint, either resumes the other.

    (``mismatch=none`` is the only H-only selector; there is no configurable coefficient whose zero
    means the same.)
    """
    reference, src = t_source
    a, b = t._toy_config(algorithm, a_bits=4, **first), t._toy_config(algorithm, a_bits=4, **second)
    assert driver._requant_objective_identity(a) == driver._requant_objective_identity(b)
    assert driver._config_fingerprint(a) != driver._config_fingerprint(b)
    assert driver._effective_config_fingerprint(a) == driver._effective_config_fingerprint(b)
    t._disk_run(reference, src, tmp_path / "full", b)
    with pytest.raises(RuntimeError, match="simulated crash"):
        t._disk_run(reference, src, tmp_path / "out", a, crash_at=2)
    resumed = t._disk_run(reference, src, tmp_path / "out", b, resume=True)
    assert resumed.start_layer == 2
    for got, expected in zip(t._saved_layers(tmp_path / "out"), t._saved_layers(tmp_path / "full")):
        assert got.keys() == expected.keys() and all(torch.equal(got[key], expected[key]) for key in got)


def test_effective_fingerprint_separates_what_differs():
    base = t._toy_config("gptaq", a_bits=4, mismatch="none")
    fingerprint = driver._effective_config_fingerprint
    assert fingerprint(base) != fingerprint(t._toy_config("gptaq", a_bits=4, mismatch="paired"))
    assert fingerprint(base) != fingerprint(t._toy_config("gptaq", a_bits=4, mismatch="none", alpha=0.5))
    assert fingerprint(base) != fingerprint(t._toy_config("gptaq", a_bits=4, mismatch="none", num_sweeps=3))
    assert fingerprint(base) != fingerprint(t._toy_config("gptaq", a_bits=4, mismatch="none", calib_act_quant=False))
    paired = t._toy_config("gptq", a_bits=4)
    assert fingerprint(paired) != fingerprint(t._toy_config("gptq", a_bits=4, min_gain_eps=0.3))  # the margin is read
    assert fingerprint(paired) != fingerprint(t._toy_config("gptq", a_bits=4, threshold="surrogate"))  # and its rule
    # RTN fingerprints do not depend on the GPTAQ-only field the shared schema gained.
    rtn = t._toy_config("rtn")
    assert "alpha" not in driver._fingerprint_payload(rtn)
    moved = copy.deepcopy(rtn)
    moved.alpha = 0.9
    assert driver._config_fingerprint(moved) == driver._config_fingerprint(rtn)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("version, use_requant", [(2, True), (3, True), (2, False)],
                         ids=["v2-refining", "v3-refining", "v2-plain"])
def test_checkpoints_from_before_the_fix_are_not_mixed_silently(
    t_source, tmp_path, monkeypatch, algorithm, version, use_requant
):
    """Identities older than the coefficient-free objective (version < 7) are refused, refining or not.

    Their fingerprint covers the removed ``requant.beta``, so nothing can vouch
    for them any more: the variable that used to continue a checkpoint from
    before the statistics fix does not unlock them either.
    """
    reference, src = t_source
    config = t._toy_config(algorithm, a_bits=4, use_requant=use_requant)
    with pytest.raises(RuntimeError, match="simulated crash"):
        t._disk_run(reference, src, tmp_path / "out", config, crash_at=2)
    _as_release_before_the_statistics_fix(tmp_path / "out", version)
    kept = {p.name: p.read_bytes() for p in sorted((tmp_path / "out").rglob("*")) if p.is_file()}
    for vouch in (False, True):
        if vouch:
            monkeypatch.setenv(driver._PRE_FIX_RESUME_ENV, "1")
        with pytest.raises(RuntimeError, match="cannot be resumed") as error:
            t._disk_run(reference, src, tmp_path / "out", config, resume=True)
        message = str(error.value)
        assert f"run identity v{version}" in message and "requant.beta" in message
        assert "Start from an empty checkpoint directory" in message
    assert {p.name: p.read_bytes() for p in sorted((tmp_path / "out").rglob("*")) if p.is_file()} == kept


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_statistics_fix_refusal_concerns_refining_identities_only(t_source, monkeypatch, algorithm):
    """``_pre_fix_resume_problem`` on identities of this release that lack the statistics revision."""
    reference, _src = t_source
    plain = driver._checkpoint_run_identity(reference, t._toy_config(algorithm, use_requant=False), None, t.T, 1)
    assert plain["phase2_statistics"] is None
    assert driver._pre_fix_resume_problem({k: v for k, v in plain.items() if k != "phase2_statistics"}, plain) is None
    current = driver._checkpoint_run_identity(reference, t._toy_config(algorithm, a_bits=4), None, t.T, 1)
    assert current["version"] == driver._RUN_IDENTITY_VERSION == 8
    assert current["phase2_statistics"] == driver._PHASE2_STATISTICS_REVISION
    before = {k: v for k, v in current.items() if k != "phase2_statistics"}
    message = driver._pre_fix_resume_problem(before, current)
    assert "zero on every calibration token" in message and "routed experts" in message
    assert driver._PRE_FIX_RESUME_ENV in message and "Remove the checkpoints" in message
    monkeypatch.setenv(driver._PRE_FIX_RESUME_ENV, "1")  # the user vouches for the committed layers
    assert driver._pre_fix_resume_problem(before, current) is None


@pytest.fixture
def t_source(tmp_path):
    """A full-precision checkpoint on disk for disk-layerwise runs (see the policy tests)."""
    from safetensors.torch import save_file

    reference = t._build(n_layers=t.N_LAYERS, seed=23)
    src = tmp_path / "src"
    src.mkdir()
    save_file({k: v.contiguous() for k, v in reference.state_dict().items()}, str(src / "model.safetensors"))
    return reference, src
