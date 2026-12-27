"""ReQuant ``strategy="parallel_greedy"``: descent, optimality, grid and plumbing checks.

The greedy strategy descends the cyclic solver's objective (reconstruction +
the paired activation-mismatch term ``2 c e.(W dXXT)`` when ``dXXT`` is given,
``c = REQUANT_COMPENSATION`` fixed at 0.5 + optional anchor) with the
quantization grid fixed. These tests check that every accepted move lowers its row's exact
objective by more than the acceptance threshold, that a converged solution has
no acceptable single move left, that codes stay on the fixed grid, and that
the batched / job / driver paths reach the same solver. CPU unless noted.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

import auto_quant.kernels.requant as rq
from auto_quant.algorithms.transforms.rotation import RotationConfig
from auto_quant.config import REQUANT_COMPENSATION, ExperimentConfig, ReQuantHParams, ReQuantStrategy
from auto_quant.kernels.requant import (
    ReQuantConfig,
    _RequantJob,
    _execute_requant_jobs,
    _requant_parallel_greedy,
    normalize_requant_strategy,
    requant_from_config,
    requant_from_config_batched,
    requant_objective,
)

_KS = (-2, -1, 1, 2)


def _problem(rows=32, cols=64, *, seed=0, sym=False, group=None, device="cpu"):
    """Correlated activations with outlier channels, RTN codes on a 4-bit grid."""
    g = torch.Generator().manual_seed(seed)
    tokens = 4 * cols
    X = torch.randn(cols, tokens, generator=g) * (torch.rand(cols, 1, generator=g) * 2 + 0.1)
    X = X + 0.5 * torch.randn(cols, 4, generator=g) @ torch.randn(4, tokens, generator=g)
    X[: max(1, cols // 16)] *= 8.0
    X_q = X + 0.05 * torch.randn(cols, tokens, generator=g)
    H = X_q @ X_q.t() / tokens
    dXXT = (X - X_q) @ X_q.t() / tokens
    W = torch.randn(rows, cols, generator=g) * 0.05
    group = cols if group is None else group
    Wg = W.view(rows, cols // group, group)
    if sym:
        min_int, max_int = -8, 7
        s = Wg.abs().amax(-1, keepdim=True) / 7.5
        z = torch.zeros_like(s)
    else:
        min_int, max_int = 0, 15
        lo, hi = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
        s = (hi - lo) / max_int
        z = torch.round(-lo / s)
    S = s.expand_as(Wg).reshape(rows, cols).contiguous()
    Z = z.expand_as(Wg).reshape(rows, cols).contiguous()
    W_int = torch.clamp(torch.round(W / S) + Z, min_int, max_int)
    Q = (W_int - Z) * S
    p = SimpleNamespace(W=W, Q=Q, W_int=W_int, S=S, Z=Z, H=H, dXXT=dXXT, min_int=min_int, max_int=max_int)
    for k, v in vars(p).items():
        if torch.is_tensor(v):
            setattr(p, k, v.to(device))
    return p


def _cfg(**kw):
    base = dict(num_sweeps=8, num_candidates=2, min_gain_eps=0.0, strategy="parallel_greedy", quiet=True)
    base.update(kw)
    return ReQuantConfig(**base)


def _solve(p, cfg, *, paired=True, **kw):
    """Greedy solve of ``p``; ``paired=False`` withholds ``dXXT`` (the H-only objective)."""
    return _requant_parallel_greedy(
        p.W.clone(), p.Q.clone(), p.W_int.clone(), p.S, p.Z, p.H, p.dXXT if paired else None,
        p.min_int, p.max_int, cfg, **kw,
    )


@pytest.mark.parametrize(
    "paired,lam,eps",
    [(False, 0.0, 0.0), (True, 0.0, 0.2), (True, 0.05, 0.0)],
    ids=["mse", "paired+eps", "paired+anchor"],
)
def test_every_step_lowers_each_moved_rows_exact_objective(paired, lam, eps):
    """Replay the solve step by step: moved rows drop by more than their threshold."""
    p = _problem(seed=1)
    cfg = _cfg(lambda_anchor=lam, min_gain_eps=eps)
    d = p.Q.shape[1]

    def objective(Q):
        return requant_objective(p.W, Q, p.H, p.dXXT if paired else None, Q_anchor=p.Q, lambda_anchor=lam)

    prev_Q, prev_L = p.Q.clone(), objective(p.Q)
    L_start = prev_L.clone()
    for t in range(1, 10_000):
        stats = {}
        Q, _, _ = _solve(p, cfg, paired=paired, max_steps=t, stats=stats)
        if stats["steps"] < t:  # converged before step t
            assert stats["converged"] and torch.equal(Q, prev_Q)
            break
        L = objective(Q)
        changed = Q != prev_Q
        moved = changed.any(dim=1)
        assert moved.any(), f"step {t} applied no move"
        assert int(changed.sum(dim=1).max()) == 1, "a row moved more than one coordinate per step"
        # Unmoved rows are bit-for-bit unchanged; moved rows beat their threshold.
        assert torch.equal(L[~moved], prev_L[~moved])
        threshold = eps * prev_L[moved].clamp_min(1e-12) / d
        tol = 1e-6 * prev_L[moved].abs() + 1e-12
        assert torch.all(prev_L[moved] - L[moved] > threshold - tol), t
        prev_Q, prev_L = Q, L
    else:
        pytest.fail("greedy did not converge")
    assert (L_start - prev_L).sum() > 0


@pytest.mark.parametrize("sym", [False, True], ids=["asym", "sym"])
@pytest.mark.parametrize("eps", [0.0, 0.2])
def test_converged_solution_has_no_acceptable_single_move(sym, eps):
    """At convergence no feasible +-k move (|k| <= K) beats the acceptance threshold."""
    p = _problem(seed=2, sym=sym, group=16)
    stats = {}
    Q, W_int, n_upd = _solve(p, _cfg(min_gain_eps=eps, num_sweeps=50), stats=stats)
    assert stats["converged"] and n_upd > 0

    W, H, dX = p.W.double(), p.H.double(), p.dXXT.double()
    E = W - Q.double()
    G = E @ H + REQUANT_COMPENSATION * (W @ dX)  # the solve applies the fixed compensation
    L = requant_objective(p.W, Q, p.H, p.dXXT)
    d = Q.shape[1]
    eps_row = (eps * L.clamp_min(1e-12) / d).unsqueeze(1)
    tol = 1e-5 * L.abs().unsqueeze(1) / d + 1e-12
    S = p.S.double()
    for k in _KS:
        dq = k * S
        dL = -2.0 * dq * G + dq * dq * H.diagonal()
        feasible = (W_int + k >= p.min_int) & (W_int + k <= p.max_int)
        violation = (dL < -eps_row - tol) & feasible
        assert not violation.any(), f"k={k}: {int(violation.sum())} improving moves left"


@pytest.mark.parametrize("sym", [False, True], ids=["asym", "sym"])
def test_codes_stay_on_the_fixed_grid(sym):
    p = _problem(seed=3, sym=sym, group=16)
    S0, Z0, W_int0 = p.S.clone(), p.Z.clone(), p.W_int.clone()
    Q, W_int, n_upd = _solve(p, _cfg())
    assert torch.equal(p.S, S0) and torch.equal(p.Z, Z0), "quantization parameters changed"
    assert torch.equal(W_int, W_int.round())
    assert int(W_int.min()) >= p.min_int and int(W_int.max()) <= p.max_int
    assert torch.equal(Q, (W_int - p.Z) * p.S)
    changed = int((W_int != W_int0).sum())
    assert 0 < changed <= n_upd


def test_greedy_beats_cyclic_objective_on_a_seeded_problem():
    """Same objective, same budget: greedy reaches a lower total than 4 cyclic sweeps."""
    p = _problem(rows=64, cols=128, seed=4)
    totals = {}
    for strategy in ("cyclic", "parallel_greedy"):
        cfg = _cfg(num_sweeps=4, min_gain_eps=0.2, strategy=strategy)
        Q, _, _ = requant_from_config(
            p.W.clone(), p.Q.clone(), p.W_int.clone(), p.S, p.Z, p.H, p.dXXT,
            p.min_int, p.max_int, cfg,
        )
        totals[strategy] = float(requant_objective(p.W, Q, p.H, p.dXXT).sum())
    start = float(requant_objective(p.W, p.Q, p.H, p.dXXT).sum())
    assert totals["parallel_greedy"] < start
    assert totals["parallel_greedy"] <= totals["cyclic"]


def test_flat_directions_zero_scales_and_out_of_range_codes_are_safe():
    p = _problem(rows=16, cols=32, seed=6)
    p.H[:, 3] = 0
    p.H[3, :] = 0
    p.dXXT[:, 3] = 0
    p.S[:, 5] = 0
    p.W_int[0, 7] = p.max_int + 1
    p.Q = (p.W_int - p.Z) * p.S
    W_int0 = p.W_int.clone()
    Q, W_int, _ = _solve(p, _cfg())
    assert torch.isfinite(Q).all()
    assert torch.equal(W_int[:, 3], W_int0[:, 3]) and torch.equal(W_int[:, 5], W_int0[:, 5])
    inside = torch.ones_like(W_int, dtype=torch.bool)
    inside[0, 7] = False
    assert int(W_int[inside].min()) >= p.min_int and int(W_int[inside].max()) <= p.max_int
    assert int(W_int[0, 7]) == p.max_int + 1 or p.min_int <= int(W_int[0, 7]) <= p.max_int


def test_batched_greedy_matches_per_linear_solves():
    """Rows of stacked linears follow the same trajectory as in a per-linear solve."""
    probs = [_problem(rows=24, cols=48, seed=10 + i) for i in range(4)]
    h_index = torch.tensor([0, 0, 1, 2])  # items 0 and 1 share one H
    H_unique = torch.stack([probs[0].H, probs[2].H, probs[3].H])
    stack = lambda attr: torch.stack([getattr(p, attr).clone() for p in probs])  # noqa: E731
    cfg = _cfg(min_gain_eps=0.2)
    Q_b, W_b, n_b = requant_from_config_batched(
        stack("W"), stack("Q"), stack("W_int"), stack("S"), stack("Z"),
        H_unique, stack("dXXT"), 0, 15, cfg, h_index=h_index,
    )
    for b, p in enumerate(probs):
        Q, W_int, n = requant_from_config(
            p.W.clone(), p.Q.clone(), p.W_int.clone(), p.S, p.Z, H_unique[h_index[b]], p.dXXT,
            0, 15, cfg,
        )
        assert torch.equal(Q_b[b], Q) and torch.equal(W_b[b], W_int), b
        assert int(n_b[b]) == n


def _greedy_jobs(n_jobs=4, rows=16, cols=32, permute=True):
    jobs = []
    g = torch.Generator().manual_seed(21)
    for i in range(n_jobs):
        p = _problem(rows=rows, cols=cols, seed=30 + i)
        mod = nn.Linear(cols, rows, bias=False)
        mod.weight.data.copy_(p.Q)
        jobs.append(
            _RequantJob(
                name=f"mlp.experts.{i}.down_proj", mod=mod,
                W_orig=p.W.clone(), Q_w=p.Q.clone(), W_int=p.W_int.clone(),
                scale=p.S.clone(), zero=p.Z.clone(), H_orig=p.H.clone(), dXXT=p.dXXT.clone(),
                min_int=p.min_int, max_int=p.max_int, cfg=_cfg(min_gain_eps=0.2),
                weight_dtype=mod.weight.dtype,
                invperm=torch.randperm(cols, generator=g) if permute else None,
            )
        )
    return jobs


def test_execute_jobs_batches_greedy_with_act_order_permutation():
    serial = _greedy_jobs()
    batched = copy.deepcopy(serial)
    out_serial = _execute_requant_jobs(serial, workers=1, device=torch.device("cpu"))
    calls = []
    real = rq.requant_from_config_batched

    def spy(*args, **kwargs):
        calls.append(args[1].shape[0])
        return real(*args, **kwargs)

    with patch.object(rq, "requant_from_config_batched", spy):
        out_batched = _execute_requant_jobs(batched, workers=0, device=torch.device("cpu"))
    assert calls == [len(batched)], "greedy jobs with invperm should batch"
    assert out_serial == out_batched
    for js, jb in zip(serial, batched):
        assert torch.equal(js.mod.weight, jb.mod.weight), js.name


def test_strategy_names_are_validated_and_default_to_cyclic():
    assert ReQuantConfig(num_sweeps=1).strategy == "cyclic"
    assert ReQuantHParams().strategy == "cyclic"
    assert ReQuantConfig(num_sweeps=1, strategy=ReQuantStrategy.parallel_greedy).strategy == "parallel_greedy"
    assert ReQuantConfig(num_sweeps=1, strategy="Parallel_Greedy").strategy == "parallel_greedy"
    with pytest.raises(ValueError, match="unknown ReQuant strategy"):
        ReQuantConfig(num_sweeps=1, strategy="random")
    e = ExperimentConfig.new(quant={"requant": {"strategy": "parallel_greedy"}})
    assert normalize_requant_strategy(e.quant.requant.strategy) == "parallel_greedy"
    assert e.asdict()["quant"]["requant"]["strategy"] == "parallel_greedy"


def test_default_strategy_keeps_the_resume_fingerprint():
    """``strategy`` at its default is not part of the fingerprint; ``parallel_greedy`` is.

    Pinned on the one configuration whose fingerprint is still the hash of
    its fields without the later additions: H-only GPTQ + ReQuant under the
    historical margin rule. (The paired objective and the ``exact`` margin,
    both defaults now, are recorded; ``requant.beta`` and the RTN schedule
    option are gone from the schema.)
    """
    import dataclasses
    import hashlib
    import json

    from auto_quant import GPTQConfig
    from auto_quant.calibration.driver import _config_fingerprint, _fingerprint_payload

    def h_only(**requant):
        return GPTQConfig(use_requant=True, requant=ReQuantHParams(mismatch="none", threshold="surrogate", **requant),
                          rotation=RotationConfig(enabled=False, online_compensation=True, tie_gating=True))  # the defaults then

    config = h_only()
    legacy = dataclasses.asdict(config)
    assert "beta" not in legacy["requant"] and "rtn_calibration_schedule" not in legacy["requant"]
    del legacy["requant"]["strategy"]
    del legacy["requant"]["qk"]  # added later, also omitted at its default
    # Added later still, and omitted while the run computes what it did before
    # (H-only, no calibration activation quantization at A16).
    del legacy["requant"]["mismatch"]
    del legacy["requant"]["calib_act_quant"]
    del legacy["requant"]["threshold"]  # the margin rule: omitted at ``surrogate``, the historical one
    # Experimental controls, omitted while they are off.
    for key in ("compensation", "residual_compensation", "compensation_bound", "token_weight", "precision",
                "reference_scope", "reader_weight", "token_mask", "token_mask_ratio",
                "dir_comp", "dir_comp_robust", "dir_comp_top_features", "dir_comp_chunk_features",
                "dir_comp_rounds", "dir_comp_refresh", "cross_layer_val", "cross_layer_val_tokens",
                "cross_layer_val_samples",
                "arithmetic"):  # recorded in the run identity instead (``phase2_residuals``)
        del legacy["requant"][key]
    del legacy["clip_scale_search_dtype"]  # omitted at ``weight``, what the search always did
    # How a rotation is chosen: the transforms themselves are part of the run identity.
    for key in ("required", "scheme", *(key for key in legacy["rotation"] if key.startswith("local_"))):
        del legacy["rotation"][key]
    # The later parts of QuaRot, and the quantization of the K cache, which is off.
    for key in ("cross_head_hadamard", "qk_hadamard"):
        del legacy["rotation"][key]
    for key in ("k_bits", "k_asym", "k_clip_ratio", "k_groupsize"):
        del legacy[key]
    legacy_hash = hashlib.sha256(json.dumps(legacy, sort_keys=True, default=str).encode()).hexdigest()
    assert _config_fingerprint(config) == legacy_hash
    assert _config_fingerprint(h_only(strategy="parallel_greedy")) != legacy_hash
    # The default configuration (paired, ``exact``) omits the default strategy as well.
    default = GPTQConfig(use_requant=True)
    payload = _fingerprint_payload(default)["requant"]
    assert "strategy" not in payload and (payload["mismatch"], str(payload["threshold"])) == ("paired", "exact")
    greedy = GPTQConfig(use_requant=True, requant=ReQuantHParams(strategy="parallel_greedy"))
    assert _fingerprint_payload(greedy)["requant"]["strategy"] == "parallel_greedy"
    assert _config_fingerprint(greedy) != _config_fingerprint(default) != legacy_hash


def test_cyclic_strategy_is_the_unchanged_default_path():
    p = _problem(seed=7)
    default = requant_from_config(
        p.W.clone(), p.Q.clone(), p.W_int.clone(), p.S, p.Z, p.H, p.dXXT, 0, 15,
        ReQuantConfig(num_sweeps=2, num_candidates=2, min_gain_eps=0.2),
    )
    with patch.object(rq, "_parallel_greedy_rows", side_effect=AssertionError("greedy called")):
        explicit = requant_from_config(
            p.W.clone(), p.Q.clone(), p.W_int.clone(), p.S, p.Z, p.H, p.dXXT, 0, 15,
            _cfg(num_sweeps=2, min_gain_eps=0.2, strategy="cyclic"),
        )
    assert torch.equal(default[0], explicit[0]) and default[2] == explicit[2]


def _grid_checked(model, quantizers):
    from auto_quant.export.int4_pack import pack_linear_weight
    from auto_quant.modeling.analyzer import ModelAnalyzer

    analyzer = ModelAnalyzer(model)
    layers = analyzer.get_layers()
    for key, quantizer in quantizers.items():
        _, _, idx, name = key.split(".", 3)
        weight = analyzer.find_block_linears(layers[int(idx)])[name].weight.data
        pack_linear_weight(weight, quantizer)  # raises if a weight left the grid


@pytest.mark.parametrize(
    "algorithm,overrides",
    [("gptq", {}), ("gptq", {"act_order": True}), ("rtn", {})],
    ids=["gptq", "gptq-act-order", "rtn"],
)
def test_parallel_greedy_runs_through_the_calibration_drivers(algorithm, overrides):
    from auto_quant import GPTQConfig, RTNConfig
    from auto_quant.algorithms.transforms.rotation.config import RotationConfig
    from auto_quant.calibration.driver import run_gptq_family, run_rtn
    from test_hybrid_requant import _build

    T = 4
    model = _build(T=T, n_layers=2, seed=5)
    batches = [torch.randint(0, 32, (2, T), generator=torch.Generator().manual_seed(9))]
    config_cls = GPTQConfig if algorithm == "gptq" else RTNConfig
    config = config_cls(
        bits=4, sym=False, group_size=-1, clip_scale_search=False,
        use_requant=True,
        requant=ReQuantHParams(num_sweeps=2, num_candidates=2, strategy="parallel_greedy"),
        rotation=RotationConfig(enabled=False), **overrides,
    )
    updates = []
    real = rq._parallel_greedy_rows

    def spy(*args, **kwargs):
        n_upd, steps = real(*args, **kwargs)
        updates.append(int(n_upd.sum()))
        return n_upd, steps

    with patch.object(rq, "_parallel_greedy_rows", spy):
        if algorithm == "gptq":
            quantizers = run_gptq_family(model, config, batches, device="cpu", seqlen=T, solve_intra_parallel=4)
        else:
            quantizers = run_rtn(model, config, batches, device="cpu", seqlen=T, solve_intra_parallel=4)
    assert updates and sum(updates) > 0, "the greedy solver was not reached"
    _grid_checked(model, quantizers)


_ACCELERATORS = [
    dev
    for dev, ok in (
        ("cuda", torch.cuda.is_available()),
        ("mps", getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()),
    )
    if ok
]


@pytest.mark.skipif(not _ACCELERATORS, reason="needs a CUDA or MPS device")
@pytest.mark.parametrize("device", _ACCELERATORS or ["none"])
def test_accelerator_solve_matches_cpu_quality(device):
    cpu = _problem(rows=64, cols=128, seed=8)
    acc = _problem(rows=64, cols=128, seed=8, device=device)
    cfg = _cfg(min_gain_eps=0.2)
    Q_c, _, _ = _solve(cpu, cfg)
    Q_a, W_a, _ = _solve(acc, cfg)
    assert Q_a.device.type == device
    assert torch.equal(Q_a, (W_a - acc.Z) * acc.S)
    L_c = float(requant_objective(cpu.W, Q_c, cpu.H, cpu.dXXT).sum())
    L_a = float(requant_objective(cpu.W, Q_a.cpu(), cpu.H, cpu.dXXT).sum())
    L_0 = float(requant_objective(cpu.W, cpu.Q, cpu.H, cpu.dXXT).sum())
    assert L_a < L_0
    assert abs(L_a - L_c) <= 1e-3 * abs(L_0 - L_c)
