"""Experimental ReQuant controls: compensation bound, margin rules, token weights, precision.

Every solve here is deterministic (fixed seeds, CPU, float32 statistics) and is
checked against sample-level float64 losses computed from the tokens
themselves, never against the solver's own bookkeeping alone.
"""
from __future__ import annotations

import math

import pytest
import torch

from auto_quant.config import REQUANT_COMPENSATION
from auto_quant.kernels.hessian import accumulate_hessian_, accumulate_target_
from auto_quant.kernels.requant import (
    ReQuantConfig,
    compensation_bound_factor,
    requant_from_config,
    requant_from_config_batched,
    ridge_reducible_loss,
    solver_tally,
)

GAMMA = REQUANT_COMPENSATION


def _problem(seed: int, *, out=6, cols=16, tokens=400, mismatch=1.0, heavy=0, bits=3):
    """A small paired problem: weights, RTN codes, tokens and both statistic forms.

    ``heavy`` tokens get a mismatch 100x larger than the rest (a concentrated,
    mostly unfittable mismatch, as massive activations produce).
    """
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(out, cols, generator=g)
    D = torch.randn(tokens, cols, generator=g)
    M = mismatch * 0.3 * torch.randn(tokens, out, generator=g)
    if heavy:
        M[:heavy] *= 100.0
    T = D @ W.t() + M  # reference target of the linear's output
    maxq = 2 ** (bits - 1) - 1
    scale = (W.abs().amax(dim=1, keepdim=True) / maxq).expand_as(W).contiguous()
    W_int = torch.clamp(torch.round(W / scale), -(maxq + 1), maxq)
    Q = W_int * scale
    H = torch.zeros(cols, cols)
    cross = torch.zeros(out, cols)
    energy = torch.zeros(out)
    n = 0
    for start in range(0, tokens, 100):  # several batches, like a calibration pass
        n = accumulate_target_(H, cross, energy, n, D[start : start + 100], T[start : start + 100], W)
    return dict(W=W, D=D, T=T, M=M, Q=Q, W_int=W_int, scale=scale, zero=torch.zeros_like(W),
                H=H, cross=cross, energy=energy, maxq=maxq, n=tokens)


def _direct_loss(p, Q, comp=None):
    """``(2/n) sum_t (T_c,t - Q D_t)^2`` per row in float64, ``T_c = W D + comp * M``."""
    comp = torch.full((p["W"].shape[0],), GAMMA, dtype=torch.float64) if comp is None else comp.double()
    D, W, M = p["D"].double(), p["W"].double(), p["M"].double()
    target = D @ W.t() + M * comp.unsqueeze(0)
    resid = target - D @ Q.double().t()
    return (2.0 / p["n"]) * resid.square().sum(dim=0)


def _solve(p, **cfg_kwargs):
    cfg = ReQuantConfig(num_sweeps=4, num_candidates=2, strategy="parallel_greedy", quiet=True,
                        **{"min_gain_eps": 0.2, "threshold": "exact", **cfg_kwargs})
    Q, W_int = p["Q"].clone(), p["W_int"].clone()
    with solver_tally() as tally:
        Q, W_int, n = requant_from_config(
            p["W"], Q, W_int, p["scale"], p["zero"], p["H"], None, -(p["maxq"] + 1), p["maxq"], cfg,
            row_energy=p["energy"], cross=p["cross"],
        )
    return Q, W_int, n, tally


# --------------------------------------------------------------------------
#  Statistics
# --------------------------------------------------------------------------
def test_target_statistics_match_sample_level_loss():
    p = _problem(0)
    for Q in (p["Q"], p["W"] + 0.1):
        e = (p["W"] - Q).double()
        stat = (e @ p["H"].double() * e).sum(1) + 2 * GAMMA * (e * p["cross"].double()).sum(1) \
            + GAMMA ** 2 * p["energy"].double()
        assert torch.allclose(stat, _direct_loss(p, Q), rtol=1e-4, atol=1e-6)


def test_token_weights_give_the_weighted_least_squares_statistics():
    p = _problem(1, tokens=300)
    g = torch.Generator().manual_seed(7)
    omega = torch.rand(300, generator=g) + 0.05
    H = torch.zeros(16, 16)
    cross = torch.zeros(6, 16)
    energy = torch.zeros(6)
    n = 0
    for start in range(0, 300, 100):
        sl = slice(start, start + 100)
        n = accumulate_target_(H, cross, energy, n, p["D"][sl], p["T"][sl], p["W"], token_weight=omega[sl])
    D, W, M, w = p["D"].double(), p["W"].double(), p["M"].double(), omega.double()
    k = 2.0 / 300
    assert n == 300
    assert torch.allclose(H.double(), k * (D * w[:, None]).t() @ D, rtol=1e-4, atol=1e-5)
    assert torch.allclose(cross.double(), k * (M * w[:, None]).t() @ D, rtol=1e-4, atol=1e-5)
    assert torch.allclose(energy.double(), k * (M.square() * w[:, None]).sum(0), rtol=1e-4, atol=1e-6)

    # Unit weights are the unweighted statistics, bit for bit.
    H1, c1, e1 = torch.zeros(16, 16), torch.zeros(6, 16), torch.zeros(6)
    accumulate_target_(H1, c1, e1, 0, p["D"], p["T"], p["W"], token_weight=torch.ones(300))
    H0, c0, e0 = torch.zeros(16, 16), torch.zeros(6, 16), torch.zeros(6)
    accumulate_target_(H0, c0, e0, 0, p["D"], p["T"], p["W"])
    assert torch.equal(H1, H0) and torch.equal(c1, c0) and torch.equal(e1, e0)


def test_token_weights_in_paired_statistics():
    g = torch.Generator().manual_seed(3)
    W = torch.randn(5, 8, generator=g)
    X_q = torch.randn(1, 60, 8, generator=g)
    X_fp = X_q + 0.2 * torch.randn(1, 60, 8, generator=g)
    omega = torch.rand(60, generator=g) + 0.1
    H, dXXT, acc = torch.zeros(8, 8), torch.zeros(8, 8), torch.zeros(5)
    n = accumulate_hessian_(H, 0, X_q, dXXT=dXXT, fp_inp=X_fp[0].t(), row_energy=[(acc, W)], token_weight=omega)
    k = 2.0 / 60
    xq, xf, w = X_q[0].double(), X_fp[0].double(), omega.double()
    assert n == 60
    assert torch.allclose(H.double(), k * (xq * w[:, None]).t() @ xq, rtol=1e-4, atol=1e-5)
    assert torch.allclose(dXXT.double(), k * ((xf - xq) * w[:, None]).t() @ xq, rtol=1e-4, atol=1e-5)
    delta = (xf - xq) @ W.double().t()
    assert torch.allclose(acc.double(), k * (delta.square() * w[:, None]).sum(0), rtol=1e-4, atol=1e-6)
    with pytest.raises(ValueError):
        accumulate_hessian_(torch.zeros(8, 8), 0, X_q, token_weight=torch.ones(59))


def test_float64_statistics_follow_the_accumulator_dtype():
    p = _problem(2)
    H = torch.zeros(16, 16, dtype=torch.float64)
    cross = torch.zeros(6, 16, dtype=torch.float64)
    energy = torch.zeros(6, dtype=torch.float64)
    accumulate_target_(H, cross, energy, 0, p["D"], p["T"], p["W"])
    D, M = p["D"].double(), p["M"].double()
    assert H.dtype == torch.float64
    assert torch.allclose(H, (2.0 / p["n"]) * D.t() @ D, rtol=1e-12, atol=1e-12)
    # The float64 residual of float32 operands: T - W D is formed in double.
    resid = p["T"].double() - D @ p["W"].double().t()
    assert torch.allclose(cross, (2.0 / p["n"]) * resid.t() @ D, rtol=1e-10, atol=1e-10)
    assert torch.allclose(resid, M, atol=1e-5)


# --------------------------------------------------------------------------
#  Compensation bound (mode A)
# --------------------------------------------------------------------------
def test_bound_factor_and_edge_cases():
    local = torch.tensor([4.0, 1.0, 0.0, 2.0, -1e-9, 3.0])
    K = torch.tensor([1.0, 4.0, 5.0, 0.0, 2.0, 3.0])
    a = compensation_bound_factor(local, K)
    assert torch.allclose(a, torch.tensor([1.0, 0.5, 0.0, 1.0, 0.0, 1.0]))
    assert bool((a * a * K <= local.clamp_min(0) + 1e-7).all())  # a^2 K <= E0
    with pytest.raises(ValueError):
        compensation_bound_factor(torch.tensor([float("nan")]), torch.tensor([1.0]))
    with pytest.raises(ValueError):
        compensation_bound_factor(torch.tensor([1.0]), torch.tensor([float("inf")]))


def test_bound_is_the_solve_of_the_scaled_target():
    """The bounded solve equals the baseline solve on c -> a c, K -> a^2 K (the target W D + a g M)."""
    p = _problem(4, heavy=3)
    e0 = (p["W"] - p["Q"]).double()
    E0 = (e0 @ p["H"].double() * e0).sum(1)
    K = GAMMA ** 2 * p["energy"].double()
    a = torch.where(K > 0, (E0 / K).sqrt(), torch.ones_like(K)).clamp(max=1.0)
    assert bool((a < 1).any()), "the heavy tokens must trigger the bound"

    Q_b, Z_b, n_b, tally_b = _solve(p, compensation_bound="local")

    scaled = dict(p)
    scaled["cross"] = (p["cross"].double() * a[:, None]).float()
    scaled["energy"] = (p["energy"].double() * a * a).float()
    Q_s, Z_s, n_s, _ = _solve(scaled)
    assert torch.equal(Z_b, Z_s) and torch.equal(Q_b, Q_s) and n_b == n_s

    # Complete square: the bounded objective is the sample-level loss against
    # W D + a g M, nonnegative, and the tally's change is the direct change.
    before = _direct_loss(p, p["Q"], comp=GAMMA * a)
    after = _direct_loss(p, Q_b, comp=GAMMA * a)
    assert bool((after >= 0).all()) and bool((after <= before + 1e-9).all())
    assert math.isclose(tally_b.loss_start, float(before.sum()), rel_tol=1e-4)
    assert math.isclose(tally_b.loss_end, float(after.sum()), rel_tol=1e-4)
    # a^2 K <= E0 and therefore L(e0) <= 4 E0.
    assert bool((a * a * K <= E0 * (1 + 1e-9)).all())
    assert bool((before <= 4 * E0 * (1 + 1e-6) + 1e-12).all())


def test_bound_leaves_rows_within_the_bound_untouched():
    """Rows with K <= E0 (a = 1) follow exactly the baseline trajectory."""
    p = _problem(5, mismatch=0.05)
    p_heavy = _problem(5, mismatch=0.05)
    # Inflate the mismatch of the last two rows only.
    p_heavy["cross"] = p["cross"].clone()
    p_heavy["energy"] = p["energy"].clone()
    p_heavy["cross"][-2:] *= 400.0
    p_heavy["energy"][-2:] *= 160000.0
    e0 = (p["W"] - p["Q"]).double()
    E0 = (e0 @ p["H"].double() * e0).sum(1)
    K = GAMMA ** 2 * p_heavy["energy"].double()
    inside = K <= E0
    assert bool(inside[:-2].all()) and not bool(inside[-2:].any())
    Q_base, Z_base, _, _ = _solve(p_heavy)
    Q_bound, Z_bound, _, _ = _solve(p_heavy, compensation_bound="local")
    assert torch.equal(Z_base[inside], Z_bound[inside])
    assert not torch.equal(Z_base[~inside], Z_bound[~inside])


def test_bound_needs_the_row_energy():
    p = _problem(6)
    cfg = ReQuantConfig(num_sweeps=2, strategy="parallel_greedy", threshold="surrogate",
                        compensation_bound="local", min_gain_eps=0.2)
    with pytest.raises(ValueError, match="row_energy"):
        requant_from_config(p["W"], p["Q"].clone(), p["W_int"].clone(), p["scale"], p["zero"], p["H"],
                            None, -4, 3, cfg, cross=p["cross"])


def test_h_only_solves_ignore_every_experimental_control():
    p = _problem(7)

    def run(**kw):
        cfg = ReQuantConfig(num_sweeps=4, strategy="parallel_greedy", min_gain_eps=0.2, quiet=True, **kw)
        Q, Z = p["Q"].clone(), p["W_int"].clone()
        requant_from_config(p["W"], Q, Z, p["scale"], p["zero"], p["H"], None, -4, 3, cfg)
        return Z

    base = run(threshold="exact")
    for kw in (dict(threshold="surrogate"), dict(threshold="local"), dict(threshold="reducible"),
               dict(threshold="exact", compensation_bound="local")):
        assert torch.equal(run(**kw), base), kw


# --------------------------------------------------------------------------
#  Margin rules (mode C / D)
# --------------------------------------------------------------------------
def test_ridge_reducible_loss_matches_a_dense_solve():
    p = _problem(8)
    C = GAMMA * p["cross"]
    R = ridge_reducible_loss(p["H"], C, 0.01)
    Hd = p["H"].double()
    Hd = Hd + 0.01 * Hd.diagonal().mean() * torch.eye(16, dtype=torch.float64)
    ref = (C.double() @ torch.linalg.inv(Hd) * C.double()).sum(1)
    assert torch.allclose(R, ref, rtol=1e-9, atol=1e-12)
    assert ridge_reducible_loss(torch.zeros(4, 4), torch.ones(2, 4), 0.01).eq(0).all()
    # -R is a lower bound of S(e) = e (H + delta I) e^T + 2 e c^T for every e.
    g = torch.Generator().manual_seed(1)
    for _ in range(20):
        e = torch.randn(6, 16, generator=g, dtype=torch.float64)
        S = (e @ Hd * e).sum(1) + 2 * (e * C.double()).sum(1)
        assert bool((S >= -R - 1e-9).all())


@pytest.mark.parametrize("threshold", ["exact", "surrogate", "local", "reducible"])
@pytest.mark.parametrize("bound", ["none", "local"])
def test_every_rule_descends_the_sample_level_loss(threshold, bound):
    """Whatever the margin rule, accepted moves lower the direct loss the tally reports."""
    p = _problem(9, heavy=4)
    Q, Z, n, tally = _solve(p, threshold=threshold, compensation_bound=bound)
    comp = None
    if bound == "local":
        e0 = (p["W"] - p["Q"]).double()
        E0 = (e0 @ p["H"].double() * e0).sum(1)
        K = GAMMA ** 2 * p["energy"].double()
        comp = GAMMA * torch.where(K > 0, (E0 / K).sqrt(), torch.ones_like(K)).clamp(max=1.0)
    before, after = _direct_loss(p, p["Q"], comp), _direct_loss(p, Q, comp)
    assert bool((after <= before + 1e-7).all())
    assert n > 0
    # Codes stay on the grid and the weights are the decoded codes.
    assert bool(((Z >= -4) & (Z <= 3)).all()) and torch.equal(Q, Z * p["scale"])
    change = float((after - before).sum())
    assert math.isclose(tally.loss_end - tally.loss_start, change, rel_tol=2e-3, abs_tol=1e-6)


def test_margin_rules_order_as_their_references_do():
    """With a concentrated mismatch the exact margin accepts least; strict descent accepts most."""
    p = _problem(10, heavy=4)
    moves = {name: _solve(p, threshold=name)[2] for name in ("exact", "surrogate", "local", "reducible")}
    strict = _solve(p, threshold="exact", min_gain_eps=0.0)[2]
    assert moves["exact"] <= moves["reducible"] <= strict
    assert moves["exact"] <= moves["local"] <= strict
    assert moves["exact"] < strict


def test_local_margin_is_the_fixed_local_error():
    """One step with threshold='local': a row moves iff its best gain beats eps * E0 / d."""
    p = _problem(11, heavy=2)
    eps, d = 0.2, 16
    e0 = (p["W"] - p["Q"]).double()
    E0 = (e0 @ p["H"].double() * e0).sum(1)
    G = e0 @ p["H"].double() + GAMMA * p["cross"].double()
    S, h = p["scale"].double(), p["H"].double().diagonal()
    best = torch.full((6,), float("inf"), dtype=torch.float64)
    for k in (-2, -1, 1, 2):
        z = p["W_int"].double() + k
        dq = k * S
        gain = dq * (dq * h - 2 * G)
        gain[(z < -4) | (z > 3)] = float("inf")
        best = torch.minimum(best, gain.min(dim=1).values)
    expect = best < -(eps * E0 / d)
    cfg = ReQuantConfig(num_sweeps=4, strategy="parallel_greedy", threshold="local", min_gain_eps=eps, quiet=True)
    from auto_quant.kernels.requant import _requant_parallel_greedy

    Z = p["W_int"].clone()
    _requant_parallel_greedy(p["W"], p["Q"].clone(), Z, p["scale"], p["zero"], p["H"], None, -4, 3, cfg,
                             max_steps=1, row_energy=p["energy"], cross=p["cross"])
    assert torch.equal((Z != p["W_int"]).any(dim=1), expect)


# --------------------------------------------------------------------------
#  Serial / batched / precision / strategy
# --------------------------------------------------------------------------
@pytest.mark.parametrize("kw", [
    dict(threshold="exact"),
    dict(threshold="exact", compensation_bound="local"),
    dict(threshold="local"),
    dict(threshold="reducible"),
    dict(threshold="reducible", compensation_bound="local"),
    dict(threshold="surrogate", compensation_bound="local"),
])
def test_batched_solve_matches_serial(kw):
    g = torch.Generator().manual_seed(12)
    out, cols, tokens, B = 5, 12, 300, 3
    X_q = torch.randn(tokens, cols, generator=g)
    X_fp = X_q + 0.3 * torch.randn(tokens, cols, generator=g)
    X_fp[:3] += 30.0 * torch.randn(3, cols, generator=g)  # a few heavy tokens
    Ws = [torch.randn(out, cols, generator=g) for _ in range(B)]
    H, dXXT = torch.zeros(cols, cols), torch.zeros(cols, cols)
    accs = [torch.zeros(out) for _ in range(B)]
    accumulate_hessian_(H, 0, X_q.unsqueeze(0), dXXT=dXXT, fp_inp=X_fp.t(),
                        row_energy=list(zip(accs, Ws)))
    scales = [(W.abs().amax(dim=1, keepdim=True) / 3).expand_as(W).contiguous() for W in Ws]
    ints = [torch.clamp(torch.round(W / s), -4, 3) for W, s in zip(Ws, scales)]
    cfg = ReQuantConfig(num_sweeps=4, strategy="parallel_greedy", min_gain_eps=0.2, quiet=True, **kw)
    serial = []
    for W, s, z, acc in zip(Ws, scales, ints, accs):
        Q, Z = (z * s).clone(), z.clone()
        requant_from_config(W, Q, Z, s, torch.zeros_like(W), H, dXXT, -4, 3, cfg, row_energy=acc)
        serial.append(Z)
    Qb = torch.stack([z * s for z, s in zip(ints, scales)])
    Zb = torch.stack(ints).clone()
    requant_from_config_batched(
        torch.stack(Ws), Qb, Zb, torch.stack(scales), torch.zeros(B, out, cols), H.unsqueeze(0), dXXT.unsqueeze(0),
        -4, 3, cfg, h_index=torch.zeros(B, dtype=torch.long), dxxt_index=torch.zeros(B, dtype=torch.long),
        row_energy=torch.stack(accs),
    )
    assert any(not torch.equal(Z, z) for Z, z in zip(serial, ints)), "the solve must move something"
    for b in range(B):
        assert torch.equal(Zb[b], serial[b]), (kw, b)


def test_float64_solve_keeps_dtype_and_descends():
    p = _problem(13, heavy=3)
    Q32, Z32, _, _ = _solve(p)
    Q64, Z64, n, _ = _solve(p, solve_dtype="float64")
    assert Q64.dtype == torch.float32 and n > 0
    assert torch.equal(Q64, Z64 * p["scale"])
    assert bool((_direct_loss(p, Q64) <= _direct_loss(p, p["Q"]) + 1e-9).all())
    # A well-conditioned toy problem: both precisions take the same decisions.
    assert torch.equal(Z32, Z64)


def test_stored_dtype_solve_with_experimental_controls():
    """bfloat16 weights: the result is exactly representable and the solve still descends."""
    p = _problem(14, heavy=3)
    for kw in (dict(compensation_bound="local"), dict(threshold="reducible"), dict(solve_dtype="float64")):
        cfg = ReQuantConfig(num_sweeps=4, strategy="parallel_greedy", min_gain_eps=0.2, threshold=kw.pop("threshold", "exact"),
                            quiet=True, **kw)
        Q, Z = p["Q"].clone(), p["W_int"].clone()
        Q, Z, n = requant_from_config(p["W"], Q, Z, p["scale"], p["zero"], p["H"], None, -4, 3, cfg,
                                      weight_dtype=torch.bfloat16, row_energy=p["energy"], cross=p["cross"])
        assert n > 0
        assert torch.equal(Q, Q.to(torch.bfloat16).to(torch.float32))
        assert torch.equal(Q, (Z * p["scale"]).to(torch.bfloat16).to(torch.float32))


def test_cyclic_refuses_experimental_controls():
    p = _problem(15)
    for kw in (dict(threshold="local"), dict(threshold="reducible"), dict(compensation_bound="local"),
               dict(solve_dtype="float64")):
        cfg = ReQuantConfig(num_sweeps=1, strategy="cyclic", **kw)
        with pytest.raises(ValueError, match="parallel_greedy"):
            requant_from_config(p["W"], p["Q"].clone(), p["W_int"].clone(), p["scale"], p["zero"], p["H"],
                                None, -4, 3, cfg, row_energy=p["energy"], cross=p["cross"])
    with pytest.raises(ValueError):
        ReQuantConfig(num_sweeps=1, compensation_bound="nope")
    with pytest.raises(ValueError):
        ReQuantConfig(num_sweeps=1, threshold="nope")


# --------------------------------------------------------------------------
#  Configuration and run identity
# --------------------------------------------------------------------------
def _quant_config(**requant):
    from auto_quant.config import QuantConfig

    return QuantConfig().update_with(
        algorithm="rtn", bits=3, use_requant=True,
        requant={"strategy": "parallel_greedy", **requant},
    )


def test_policy_and_identity_record_only_active_controls():
    from auto_quant.calibration.driver import (
        _config_fingerprint,
        _effective_config_fingerprint,
        _requant_objective_identity,
    )
    from auto_quant.config import resolve_requant_policy

    base = _quant_config()
    explicit = _quant_config(compensation_bound="none", token_weight="none", precision="default",
                             reference_scope="default")
    assert _config_fingerprint(base) == _config_fingerprint(explicit)
    assert _effective_config_fingerprint(base) == _effective_config_fingerprint(explicit)
    identity = _requant_objective_identity(base)
    assert "experimental" not in identity and identity["threshold"] == "exact"
    assert resolve_requant_policy(base).experimental() == {}

    seen = {_config_fingerprint(base)}
    for kw in (dict(compensation_bound="local"), dict(token_weight="rmsnorm"), dict(token_weight="rms"),
               dict(token_weight="rmsnorm_sym"), dict(token_weight="mismatch"), dict(token_weight="radial"),
               dict(precision="high"), dict(precision="mixed"), dict(threshold="local"), dict(threshold="reducible"),
               dict(reference_scope="writers"), dict(reference_scope="writers_stream")):
        cfg = _quant_config(**kw)
        fp = _config_fingerprint(cfg)
        assert fp not in seen, kw
        seen.add(fp)
        ident = _requant_objective_identity(cfg)
        key, value = next(iter(kw.items()))
        if key == "threshold":
            assert ident["threshold"] == value
        else:
            assert ident["experimental"] == {key: value}
        assert resolve_requant_policy(cfg).row_constant

    # A scope without a paired linear changes nothing and is not recorded.
    no_pair = _quant_config(mismatch="none", reference_scope="writers_stream")
    assert resolve_requant_policy(no_pair).experimental() == {}
    assert _effective_config_fingerprint(no_pair) == _effective_config_fingerprint(_quant_config(mismatch="none"))

    # A bound without a paired linear changes nothing and is not recorded.
    h_only = _quant_config(mismatch="none", compensation_bound="local")
    assert resolve_requant_policy(h_only).experimental() == {}
    assert _effective_config_fingerprint(h_only) == _effective_config_fingerprint(_quant_config(mismatch="none"))


def test_experimental_controls_need_parallel_greedy():
    from auto_quant.config import QuantConfig, resolve_requant_policy
    from auto_quant.exceptions import AutoQuantConfigurationError

    cfg = QuantConfig().update_with(
        algorithm="rtn", use_requant=True, requant={"strategy": "cyclic", "compensation_bound": "local"}
    )
    with pytest.raises(AutoQuantConfigurationError, match="parallel_greedy"):
        resolve_requant_policy(cfg)


# --------------------------------------------------------------------------
#  Token weights in the calibration driver (RTN + ReQuant)
# --------------------------------------------------------------------------
def _token_weight_run(mode, reference_mode, monkeypatch, *, arm="", kind="native-dense", original=None, **requant):
    import auto_quant.calibration.driver as driver
    from _dependency_models import calibration_batches, clone
    from test_rtn_calibration_schedule import MODELS, STEPS, _config, recorded_run

    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference_mode)
    if arm:
        monkeypatch.setenv("AQ_ABLATION_ARM", arm)
    original = MODELS[kind]() if original is None else original
    batches = calibration_batches(windows=7, steps=STEPS)
    model = clone(original)
    with recorded_run(model) as record:
        driver.run_rtn(model, _config(token_weight=mode, **requant), batches, device="cpu", seqlen=STEPS)
    return original, model, batches, record


def _expected_weights(original, batches, layer, kind, mode):
    from _residual_models import residual_states

    end = residual_states(original, batches)[layer]["r" if kind == "attention" else "y"]
    energy = end.float().square().mean(dim=1).double()
    median = energy.median()  # the lower median of the whole calibration set
    return median / (median + energy) if mode == "rmsnorm" else median / energy


@pytest.mark.parametrize("mode", ["rmsnorm", "rms"])
@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
def test_token_weighted_statistics_of_residual_writers(mode, reference_mode, monkeypatch):
    """Residual writers solve the weighted problem; every other linear keeps its statistics.

    The weights are rebuilt from independent hooks on the original model
    (calibration-wide median, not a batch median: the last batch is uneven)
    and the statistics from a replay of the committed model, in float64.
    """
    from _dependency_models import closed_form, linear_inputs, relative_error
    from _residual_models import expected_sites, residual_states
    from test_rtn_calibration_schedule import EXACT, _named_linears

    original, model, batches, record = _token_weight_run(mode, reference_mode, monkeypatch)
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    s_states, t_states = residual_states(model, batches), residual_states(original, batches)
    weights = {key: linear.weight.detach().double() for linear, key in _named_linears(original).items()}
    sites = {(layer, name): kind for layer, names in expected_sites(original).items() for name, kind in names.items()}
    assert sites and set(sites) <= set(record.jobs)
    for key, stats in record.jobs.items():
        D, W = student[key], weights[key]
        n = D.shape[0]
        if key in sites:
            kind = sites[key]
            omega = _expected_weights(original, batches, key[0], kind, mode)
            assert float(omega.max() / omega.min()) > 1.05, "the toy stream must have unequal token norms"
            end, start = ("r", "h") if kind == "attention" else ("y", "r")
            M = t_states[key[0]][end] - s_states[key[0]][start] - D @ W.t()
            H = (2.0 / n) * (D * omega[:, None]).t() @ D
            cross = (2.0 / n) * (M * omega[:, None]).t() @ D
            energy = (2.0 / n) * (M.square() * omega[:, None]).sum(0)
            assert relative_error(stats["H"], H) < EXACT, key
            assert relative_error(stats["cross"], cross) < EXACT, key
            assert relative_error(stats["energy"], energy) < EXACT, key
            # ... and not the unweighted problem.
            assert relative_error(stats["H"], (2.0 / n) * D.t() @ D) > 10 * EXACT, key
        else:
            H, C, energy = closed_form(D, teacher[key], W)
            assert relative_error(stats["H"], H) < EXACT, key
            assert relative_error(stats["dXXT"], C) < EXACT, key


def _close(got, expected, scale):
    """``got`` equals ``expected`` to the test tolerance, or both vanish against the writer's own statistic.

    The first writer of arm ``R`` has no incoming stream error: its expected
    cross term is zero and the collected one is float32 rounding.
    """
    from test_rtn_calibration_schedule import EXACT

    floor = 1e-3 * float(scale.double().norm())
    return float((got.double() - expected.double()).norm()) <= EXACT * max(float(expected.double().norm()), floor)


@pytest.mark.parametrize("arm", ["R", "W"])
@pytest.mark.parametrize("mode", ["none", "rmsnorm"])
@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
def test_shared_input_readers_with_a_writer_target(arm, mode, reference_mode, monkeypatch):
    """AQ_ABLATION_ARM=R / W: only the residual writers see the reference stream.

    Every other projection is solved against shared inputs (no paired
    statistic). A writer's mismatch is the incoming stream error (``R``:
    reference start state minus student start state) or the full residual
    mismatch (``W``: reference end state minus student start state minus the
    writer's own output on the student input). Checked against an
    independent float64 replay of the committed model, with and without token
    weights.
    """
    from _dependency_models import closed_form, linear_inputs, relative_error
    from _residual_models import expected_sites, residual_states
    from test_rtn_calibration_schedule import EXACT, _named_linears

    original, model, batches, record = _token_weight_run(mode, reference_mode, monkeypatch, arm=arm)
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    s_states, t_states = residual_states(model, batches), residual_states(original, batches)
    weights = {key: linear.weight.detach().double() for linear, key in _named_linears(original).items()}
    sites = {(layer, name): kind for layer, names in expected_sites(original).items() for name, kind in names.items()}
    assert sites and set(sites) <= set(record.jobs) and set(sites) != set(record.jobs)
    differ = 0
    for key, stats in record.jobs.items():
        D, W = student[key], weights[key]
        n = D.shape[0]
        if key not in sites:
            assert stats["dXXT"] is None and stats["cross"] is None, key
            assert relative_error(stats["H"], closed_form(D)[0]) < EXACT, key
            continue
        kind = sites[key]
        end, start = ("r", "h") if kind == "attention" else ("y", "r")
        full = t_states[key[0]][end] - s_states[key[0]][start] - D @ W.t()
        stream_only = t_states[key[0]][end] - s_states[key[0]][start] - teacher[key] @ W.t()
        M = stream_only if arm == "R" else full
        omega = (
            torch.ones(n, dtype=torch.float64) if mode == "none"
            else _expected_weights(original, batches, key[0], kind, mode)
        )
        assert stats["dXXT"] is None, key
        assert relative_error(stats["H"], (2.0 / n) * (D * omega[:, None]).t() @ D) < EXACT, key
        own = D @ W.t()
        assert _close(stats["cross"], (2.0 / n) * (M * omega[:, None]).t() @ D, (2.0 / n) * own.t() @ D), key
        assert _close(stats["energy"], (2.0 / n) * (M.square() * omega[:, None]).sum(0), (2.0 / n) * own.square().sum(0)), key
        differ += relative_error((full * omega[:, None]).t() @ D, (stream_only * omega[:, None]).t() @ D) > 10 * EXACT
    assert differ, "the two writer targets must differ somewhere on the toy model"


@pytest.mark.parametrize("mode", ["none", "rmsnorm"])
@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
def test_stream_error_writers_with_paired_readers(mode, reference_mode, monkeypatch):
    """AQ_ABLATION_ARM=RP: a writer sees the incoming stream error only, every other projection its paired input."""
    from _dependency_models import closed_form, linear_inputs, relative_error
    from _residual_models import expected_sites, residual_states
    from test_rtn_calibration_schedule import EXACT, _named_linears

    original, model, batches, record = _token_weight_run(mode, reference_mode, monkeypatch, arm="RP")
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    s_states, t_states = residual_states(model, batches), residual_states(original, batches)
    weights = {key: linear.weight.detach().double() for linear, key in _named_linears(original).items()}
    sites = {(layer, name): kind for layer, names in expected_sites(original).items() for name, kind in names.items()}
    assert sites and set(sites) <= set(record.jobs) and set(sites) != set(record.jobs)
    for key, stats in record.jobs.items():
        D, W = student[key], weights[key]
        n = D.shape[0]
        if key not in sites:
            H, C, _energy = closed_form(D, teacher[key], W)
            assert stats["cross"] is None, key
            assert relative_error(stats["H"], H) < EXACT, key
            assert relative_error(stats["dXXT"], C) < EXACT, key
            continue
        kind = sites[key]
        end, start = ("r", "h") if kind == "attention" else ("y", "r")
        M = t_states[key[0]][end] - s_states[key[0]][start] - teacher[key] @ W.t()
        omega = (
            torch.ones(n, dtype=torch.float64) if mode == "none"
            else _expected_weights(original, batches, key[0], kind, mode)
        )
        own = D @ W.t()
        assert stats["dXXT"] is None, key
        assert relative_error(stats["H"], (2.0 / n) * (D * omega[:, None]).t() @ D) < EXACT, key
        assert _close(stats["cross"], (2.0 / n) * (M * omega[:, None]).t() @ D, (2.0 / n) * own.t() @ D), key
        assert _close(stats["energy"], (2.0 / n) * (M.square() * omega[:, None]).sum(0), (2.0 / n) * own.square().sum(0)), key


@pytest.mark.parametrize("algorithm", ["gptq", "gptaq"])
def test_stream_error_writers_with_paired_readers_on_the_gptq_family_path(algorithm, monkeypatch):
    """GPTQ / GPTAQ with AQ_ABLATION_ARM=RP: Phase 2 of a reader is paired, a writer has the stream-error target."""
    from _dependency_models import closed_form, linear_inputs, relative_error
    from _residual_models import expected_sites, residual_states
    from test_rtn_calibration_schedule import EXACT, _named_linears

    original, model, batches, jobs = _gptq_family_run(algorithm, "none", monkeypatch, arm="RP")
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    s_states, t_states = residual_states(model, batches), residual_states(original, batches)
    weights = {key: linear.weight.detach().double() for linear, key in _named_linears(original).items()}
    sites = {(layer, name): kind for layer, names in expected_sites(original).items() for name, kind in names.items()}
    assert sites and set(sites) <= set(jobs) and set(sites) != set(jobs)
    for key, stats in jobs.items():
        D, W = student[key], weights[key]
        n = D.shape[0]
        if key not in sites:
            assert stats["cross"] is None, key
            assert relative_error(stats["dXXT"], closed_form(D, teacher[key], W)[1]) < EXACT, key
            continue
        kind = sites[key]
        end, start = ("r", "h") if kind == "attention" else ("y", "r")
        M = t_states[key[0]][end] - s_states[key[0]][start] - teacher[key] @ W.t()
        scale = D @ W.t()
        assert stats["dXXT"] is None, key
        assert _close(stats["cross"], (2.0 / n) * M.t() @ D, (2.0 / n) * scale.t() @ D), key
        assert _close(stats["energy"], (2.0 / n) * M.square().sum(0), (2.0 / n) * scale.square().sum(0)), key


@pytest.mark.parametrize("algorithm", ["gptq", "gptaq"])
@pytest.mark.parametrize("arm", ["R", "W"])
def test_shared_input_readers_on_the_gptq_family_path(algorithm, arm, monkeypatch):
    """GPTQ / GPTAQ with AQ_ABLATION_ARM=R / W: Phase 2 of a reader is shared-input, a writer has its target."""
    from _dependency_models import closed_form, linear_inputs, relative_error
    from _residual_models import expected_sites, residual_states
    from test_rtn_calibration_schedule import EXACT, _named_linears

    original, model, batches, jobs = _gptq_family_run(algorithm, "none", monkeypatch, arm=arm)
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    s_states, t_states = residual_states(model, batches), residual_states(original, batches)
    weights = {key: linear.weight.detach().double() for linear, key in _named_linears(original).items()}
    sites = {(layer, name): kind for layer, names in expected_sites(original).items() for name, kind in names.items()}
    assert sites and set(sites) <= set(jobs) and set(sites) != set(jobs)
    for key, stats in jobs.items():
        D, W = student[key], weights[key]
        n = D.shape[0]
        assert stats["dXXT"] is None, key
        if key not in sites:
            assert stats["cross"] is None, key
            assert relative_error(stats["H"], closed_form(D)[0]) < EXACT, key
            continue
        kind = sites[key]
        end, start = ("r", "h") if kind == "attention" else ("y", "r")
        own = (teacher[key] if arm == "R" else D) @ W.t()
        M = t_states[key[0]][end] - s_states[key[0]][start] - own
        scale = D @ W.t()
        assert _close(stats["cross"], (2.0 / n) * M.t() @ D, (2.0 / n) * scale.t() @ D), key
        assert _close(stats["energy"], (2.0 / n) * M.square().sum(0), (2.0 / n) * scale.square().sum(0)), key


@pytest.mark.parametrize("scope,arm", [("writers_stream", "R"), ("writers", "W"), ("stream_and_readers", "RP")])
@pytest.mark.parametrize("mode", ["none", "mismatch"])
def test_reference_scope_is_the_research_arm(scope, arm, mode, monkeypatch):
    """``requant.reference_scope`` gives the statistics and codes of ``AQ_ABLATION_ARM`` and restores the environment."""
    import os

    _orig, by_arm_model, _batches, by_arm = _token_weight_run(mode, "stream", monkeypatch, arm=arm)
    monkeypatch.delenv("AQ_ABLATION_ARM", raising=False)
    _orig2, by_scope_model, _batches2, by_scope = _token_weight_run(
        mode, "stream", monkeypatch, arm="", original=_orig, reference_scope=scope
    )
    assert "AQ_ABLATION_ARM" not in os.environ
    assert set(by_arm.jobs) == set(by_scope.jobs)
    for key, stats in by_arm.jobs.items():
        other = by_scope.jobs[key]
        for field in ("H", "dXXT", "cross", "energy"):
            a, b = stats[field], other[field]
            assert (a is None) == (b is None), (key, field)
            if a is not None:
                assert torch.equal(a, b), (key, field)
    for (name, a), (_name, b) in zip(by_arm_model.named_parameters(), by_scope_model.named_parameters()):
        assert torch.equal(a, b), name


def test_reference_scope_refuses_another_arm(monkeypatch):
    from auto_quant.exceptions import AutoQuantConfigurationError
    from auto_quant.kernels.requant import reference_scope_arm

    monkeypatch.setenv("AQ_ABLATION_ARM", "U")
    with pytest.raises(AutoQuantConfigurationError, match="reference_scope"):
        with reference_scope_arm("writers_stream"):
            pass
    monkeypatch.setenv("AQ_ABLATION_ARM", "R")
    with reference_scope_arm("writers_stream"):
        pass
    import os

    assert os.environ["AQ_ABLATION_ARM"] == "R"
    with reference_scope_arm("default"):
        assert os.environ["AQ_ABLATION_ARM"] == "R"


@pytest.mark.parametrize("algorithm", ["gptq", "gptaq"])
def test_reference_scope_on_the_gptq_family_path(algorithm, monkeypatch):
    """GPTQ / GPTAQ with ``reference_scope=writers_stream``: the statistics of arm R, Phase 1 untouched."""
    original, _model, _batches, by_arm = _gptq_family_run(algorithm, "none", monkeypatch, arm="R")
    monkeypatch.delenv("AQ_ABLATION_ARM", raising=False)
    _o, _m, _b, by_scope = _gptq_family_run(
        algorithm, "none", monkeypatch, arm="", original=original, reference_scope="writers_stream"
    )
    assert set(by_arm) == set(by_scope)
    for key, stats in by_arm.items():
        for field in ("H", "dXXT", "cross", "energy", "codes"):
            a, b = stats[field], by_scope[key][field]
            assert (a is None) == (b is None), (key, field)
            if a is not None:
                assert torch.equal(a, b), (key, field)


def test_unknown_ablation_arm_is_refused(monkeypatch):
    from auto_quant.kernels.requant import _ablation_arm

    monkeypatch.setenv("AQ_ABLATION_ARM", "w")
    assert _ablation_arm() == "W"
    monkeypatch.setenv("AQ_ABLATION_ARM", "X")
    with pytest.raises(ValueError, match="AQ_ABLATION_ARM"):
        _ablation_arm()


def test_token_weights_do_not_depend_on_the_batch_size(monkeypatch):
    """Calibration-wide weights: batches of 1 and of 4 windows collect the same statistics."""
    import auto_quant.calibration.driver as driver
    from _dependency_models import calibration_batches, clone, relative_error
    from test_rtn_calibration_schedule import MODELS, STEPS, _config, recorded_run

    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", "stream")
    original = MODELS["native-dense"]()
    seen = []
    for batch in (1, 4):
        model = clone(original)
        with recorded_run(model) as record:
            driver.run_rtn(model, _config(token_weight="rmsnorm", num_sweeps=1, min_gain_eps=1e9),
                           calibration_batches(windows=8, steps=STEPS, batch=batch), device="cpu", seqlen=STEPS)
        seen.append(record.jobs)
    assert set(seen[0]) == set(seen[1])
    for key in seen[0]:
        if key[0] != 0:
            continue  # layer 0: both runs read identical inputs (no move is accepted, eps is huge)
        for name in ("H", "cross", "dXXT", "energy"):
            a, b = seen[0][key][name], seen[1][key][name]
            assert (a is None) == (b is None)
            if a is not None:
                assert relative_error(a, b) < 1e-5, (key, name)


def test_paired_only_arm_weights_the_writers_through_their_paired_statistics(monkeypatch):
    """AQ_ABLATION_ARM=U: no residual target, yet o_proj / down_proj are token weighted."""
    from _dependency_models import linear_inputs, relative_error
    from _residual_models import expected_sites
    from test_rtn_calibration_schedule import EXACT, _named_linears

    original, model, batches, record = _token_weight_run("rmsnorm", "stream", monkeypatch, arm="U")
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    weights = {key: linear.weight.detach().double() for linear, key in _named_linears(original).items()}
    sites = {(layer, name): kind for layer, names in expected_sites(original).items() for name, kind in names.items()}
    for key, kind in sites.items():
        stats = record.jobs[key]
        assert stats["cross"] is None and stats["dXXT"] is not None
        omega = _expected_weights(original, batches, key[0], kind, "rmsnorm")
        U, X, n = student[key], teacher[key], student[key].shape[0]
        assert relative_error(stats["H"], (2.0 / n) * (U * omega[:, None]).t() @ U) < EXACT, key
        assert relative_error(stats["dXXT"], (2.0 / n) * ((X - U) * omega[:, None]).t() @ U) < EXACT, key
        delta = (X - U) @ weights[key].t()
        assert relative_error(stats["energy"], (2.0 / n) * (delta.square() * omega[:, None]).sum(0)) < EXACT, key


def test_drop_mismatch_control_solves_shared_input_problems(monkeypatch):
    """AQ_EXP_DROP_MISMATCH=1: statistics as configured, every solve H-only (weighted control)."""
    monkeypatch.setenv("AQ_EXP_DROP_MISMATCH", "1")
    original, model, batches, record = _token_weight_run("rmsnorm", "stream", monkeypatch)
    assert record.jobs
    for key, stats in record.jobs.items():
        assert stats["dXXT"] is None and stats["cross"] is None and stats["energy"] is None, key


def test_token_weights_need_the_reference_stream():
    import auto_quant.calibration.driver as driver
    from _dependency_models import calibration_batches
    from auto_quant.exceptions import AutoQuantConfigurationError
    from test_rtn_calibration_schedule import MODELS, STEPS, _config

    with pytest.raises(AutoQuantConfigurationError, match="reference stream"):
        driver.run_rtn(MODELS["native-dense"](), _config(token_weight="rmsnorm", mismatch="none"),
                       calibration_batches(steps=STEPS), device="cpu", seqlen=STEPS)


def test_default_run_is_unchanged_by_the_experimental_plumbing(monkeypatch):
    """Explicit defaults give the weights of a plain run, bit for bit, in both reference modes."""
    import auto_quant.calibration.driver as driver
    from _dependency_models import calibration_batches, clone
    from test_rtn_calibration_schedule import MODELS, STEPS, _config

    for reference_mode in ("stream", "cache"):
        monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference_mode)
        original, batches = MODELS["native-dense"](), calibration_batches(steps=STEPS)
        plain, explicit = clone(original), clone(original)
        driver.run_rtn(plain, _config(), batches, device="cpu", seqlen=STEPS)
        driver.run_rtn(explicit, _config(token_weight="none", compensation_bound="none", precision="default"),
                       batches, device="cpu", seqlen=STEPS)
        for (name, a), (_, b) in zip(plain.named_parameters(), explicit.named_parameters()):
            assert torch.equal(a, b), name


@pytest.mark.parametrize("requant", [
    dict(compensation_bound="local"),
    dict(threshold="reducible"),
    dict(threshold="local"),
    dict(precision="high"),
    dict(token_weight="rmsnorm", compensation_bound="local"),
])
def test_experimental_runs_stay_on_the_grid_and_descend(requant, monkeypatch):
    """End to end on a toy decoder: codes on their grid, every solve lowers its objective."""
    import auto_quant.calibration.driver as driver
    from _dependency_models import calibration_batches, clone
    from test_rtn_calibration_schedule import MODELS, STEPS, _assert_on_grid, _config, recorded_run
    from auto_quant.kernels.requant import solver_tally

    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", "stream")
    original, batches = MODELS["native-dense"](), calibration_batches(steps=STEPS)
    model = clone(original)
    with solver_tally() as tally, recorded_run(model) as record:
        quantizers = driver.run_rtn(model, _config(**requant), batches, device="cpu", seqlen=STEPS)
    _assert_on_grid(model, quantizers, 4)
    assert tally.moves > 0 and tally.loss_end <= tally.loss_start
    if requant.get("precision") == "high":
        assert all(stats["H"].dtype == torch.float64 for stats in record.jobs.values())


# --------------------------------------------------------------------------
#  Radial projection of the residual-target mismatch
# --------------------------------------------------------------------------
def test_radial_projection_statistics_match_brute_force():
    """cross / energy are those of the target W D + P (T - W D); H is untouched."""
    from auto_quant.kernels.hessian import accumulate_target_

    g = torch.Generator().manual_seed(5)
    tokens, d_in, d_out = 96, 7, 5
    D = torch.randn(tokens, d_in, generator=g, dtype=torch.float64)
    T = torch.randn(tokens, d_out, generator=g, dtype=torch.float64)
    W = torch.randn(d_out, d_in, generator=g, dtype=torch.float64)
    unit = torch.randn(tokens, d_out, generator=g, dtype=torch.float64)
    unit = unit / unit.norm(dim=1, keepdim=True)
    omega = torch.rand(tokens, generator=g, dtype=torch.float64) + 0.1
    for weights in (None, omega):
        H = torch.zeros(d_in, d_in, dtype=torch.float64)
        C = torch.zeros(d_out, d_in, dtype=torch.float64)
        K = torch.zeros(d_out, dtype=torch.float64)
        n = 0
        for sl in (slice(0, 40), slice(40, 96)):
            extra = {} if weights is None else {"token_weight": weights[sl]}
            n = accumulate_target_(H, C, K, n, D[sl], T[sl], W, radial=unit[sl], **extra)
        w = torch.ones(tokens, dtype=torch.float64) if weights is None else weights
        M = T - D @ W.t()
        M = M - unit * (unit * M).sum(1, keepdim=True)
        k = 2.0 / tokens
        assert torch.allclose(H, k * (D * w[:, None]).t() @ D, rtol=1e-12, atol=1e-12)
        assert torch.allclose(C, k * (M * w[:, None]).t() @ D, rtol=1e-12, atol=1e-12)
        assert torch.allclose(K, k * (M.square() * w[:, None]).sum(0), rtol=1e-12, atol=1e-12)
        # The projected mismatch has no component along the direction, token by token.
        assert float((M * unit).sum(1).abs().max()) < 1e-12


def test_radial_projection_removes_a_pure_rescaling_of_the_reference():
    """A target that differs from W D by a multiple of the direction leaves no mismatch."""
    from auto_quant.kernels.hessian import accumulate_target_

    g = torch.Generator().manual_seed(6)
    tokens, d_in, d_out = 64, 6, 4
    D = torch.randn(tokens, d_in, generator=g, dtype=torch.float64)
    W = torch.randn(d_out, d_in, generator=g, dtype=torch.float64)
    end = torch.randn(tokens, d_out, generator=g, dtype=torch.float64)
    unit = end / end.norm(dim=1, keepdim=True)
    alpha = torch.randn(tokens, 1, generator=g, dtype=torch.float64)
    T = D @ W.t() + alpha * end
    H = torch.zeros(d_in, d_in, dtype=torch.float64)
    C = torch.zeros(d_out, d_in, dtype=torch.float64)
    K = torch.zeros(d_out, dtype=torch.float64)
    accumulate_target_(H, C, K, 0, D, T, W, radial=unit)
    assert float(C.abs().max()) < 1e-10 and float(K.abs().max()) < 1e-10
    plain_K = torch.zeros(d_out, dtype=torch.float64)
    accumulate_target_(torch.zeros_like(H), torch.zeros_like(C), plain_K, 0, D, T, W)
    assert float(plain_K.sum()) > 1.0


@pytest.mark.parametrize("mode", ["radial", "rms_radial", "rmsnorm_radial"])
@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
def test_radial_modes_in_the_driver(mode, reference_mode, monkeypatch):
    """Residual writers: projected (and weighted) mismatch; H weighted only by the weight part."""
    from _dependency_models import linear_inputs, relative_error
    from _residual_models import expected_sites, residual_states
    from test_rtn_calibration_schedule import EXACT, _named_linears

    original, model, batches, record = _token_weight_run(mode, reference_mode, monkeypatch)
    student = linear_inputs(model, batches)
    s_states, t_states = residual_states(model, batches), residual_states(original, batches)
    weights = {key: linear.weight.detach().double() for linear, key in _named_linears(original).items()}
    sites = {(layer, name): kind for layer, names in expected_sites(original).items() for name, kind in names.items()}
    assert sites
    for key, kind in sites.items():
        stats = record.jobs[key]
        D, W = student[key], weights[key]
        n = D.shape[0]
        end, start = ("r", "h") if kind == "attention" else ("y", "r")
        ref_end = t_states[key[0]][end]
        base = mode[: -len("_radial")] if mode.endswith("_radial") else None
        omega = torch.ones(n, dtype=torch.float64) if base is None else _expected_weights(
            original, batches, key[0], kind, base)
        unit = ref_end.float()
        unit = (unit / unit.norm(dim=1, keepdim=True)).double()
        M = ref_end - s_states[key[0]][start] - D @ W.t()
        plain_cross = (2.0 / n) * (M * omega[:, None]).t() @ D
        M = M - unit * (unit * M).sum(1, keepdim=True)
        assert relative_error(stats["H"], (2.0 / n) * (D * omega[:, None]).t() @ D) < EXACT, key
        assert relative_error(stats["cross"], (2.0 / n) * (M * omega[:, None]).t() @ D) < EXACT, key
        assert relative_error(stats["energy"], (2.0 / n) * (M.square() * omega[:, None]).sum(0)) < EXACT, key
        assert relative_error(stats["cross"], plain_cross) > 10 * EXACT, key  # the projection did act


def test_radial_projection_needs_a_residual_target(monkeypatch):
    """Paired-only writers (AQ_ABLATION_ARM=U) cannot be projected: refused, not ignored."""
    with pytest.raises(ValueError, match="radial projection needs a residual-target solve"):
        _token_weight_run("rms_radial", "stream", monkeypatch, arm="U")


@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
def test_drop_mismatch_control_without_weights_is_the_shared_input_run(reference_mode, monkeypatch):
    """Paired collection with every mismatch statistic dropped == ``mismatch=none``, bit for bit.

    This is what makes ``AQ_EXP_DROP_MISMATCH=1`` + token weights a matched
    control: the only difference to the shared-input run is the weighting.
    """
    import auto_quant.calibration.driver as driver
    from _dependency_models import calibration_batches, clone
    from test_rtn_calibration_schedule import MODELS, STEPS, _config

    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference_mode)
    original, batches = MODELS["native-dense"](), calibration_batches(steps=STEPS)
    shared, control = clone(original), clone(original)
    driver.run_rtn(shared, _config(mismatch="none"), batches, device="cpu", seqlen=STEPS)
    monkeypatch.setenv("AQ_EXP_DROP_MISMATCH", "1")
    driver.run_rtn(control, _config(mismatch="paired"), batches, device="cpu", seqlen=STEPS)
    moved = 0
    for (name, a), (_, b), (_, c) in zip(shared.named_parameters(), control.named_parameters(),
                                         original.named_parameters()):
        assert torch.equal(a, b), name
        moved += int((a != c).sum())
    assert moved > 1000


# --------------------------------------------------------------------------
#  Mixed precision: float32 products accumulated in float64
# --------------------------------------------------------------------------
def test_mixed_precision_statistics_accumulate_float32_products_in_float64():
    from auto_quant.kernels.hessian import accumulate_hessian_, accumulate_target_, product_dtype

    g = torch.Generator().manual_seed(11)
    tokens, d_in, d_out = 200, 9, 4
    D = torch.randn(tokens, d_in, generator=g)
    T = torch.randn(tokens, d_out, generator=g)
    W = torch.randn(d_out, d_in, generator=g)

    def collect(dtype, product):
        H = torch.zeros(d_in, d_in, dtype=dtype)
        C = torch.zeros(d_out, d_in, dtype=dtype)
        K = torch.zeros(d_out, dtype=dtype)
        n = 0
        with product_dtype(product):
            for sl in (slice(0, 70), slice(70, 200)):
                n = accumulate_target_(H, C, K, n, D[sl], T[sl], W)
        return H, C, K

    exact = collect(torch.float64, None)
    mixed = collect(torch.float64, torch.float32)
    plain = collect(torch.float32, None)
    assert all(t.dtype == torch.float64 for t in mixed)
    for a, b, c in zip(mixed, exact, plain):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-6)
        # Not the float64 products, and not merely the float32 accumulators widened.
        assert not torch.equal(a, b) and not torch.equal(a.float(), c) or a.numel() <= d_out
    # The switch is scoped: afterwards float64 accumulators get float64 products again.
    again = collect(torch.float64, None)
    assert all(torch.equal(a, b) for a, b in zip(again, exact))
    # Hessian accumulator: same contract.
    H64 = torch.zeros(d_in, d_in, dtype=torch.float64)
    with product_dtype(torch.float32):
        accumulate_hessian_(H64, 0, D.t().unsqueeze(0).transpose(1, 2))
    assert H64.dtype == torch.float64
    assert torch.allclose(H64, (2.0 / tokens) * D.double().t() @ D.double(), rtol=1e-5, atol=1e-6)


def test_mixed_precision_run_end_to_end(monkeypatch):
    import auto_quant.calibration.driver as driver
    from _dependency_models import calibration_batches, clone
    from test_rtn_calibration_schedule import MODELS, STEPS, _assert_on_grid, _config, recorded_run

    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", "stream")
    original, batches = MODELS["native-dense"](), calibration_batches(steps=STEPS)
    model = clone(original)
    with recorded_run(model) as record:
        quantizers = driver.run_rtn(model, _config(precision="mixed"), batches, device="cpu", seqlen=STEPS)
    _assert_on_grid(model, quantizers, 4)
    assert all(stats["H"].dtype == torch.float64 for stats in record.jobs.values())
    import auto_quant.kernels.hessian as hessian
    assert hessian._PRODUCT_DTYPE is None  # the switch did not leak out of the run


# --------------------------------------------------------------------------
#  Symmetric token weights: the larger of the two streams' energies
# --------------------------------------------------------------------------
def test_normalised_error_is_bounded_by_the_symmetrically_weighted_error():
    """``|x/|x| - y/|y||^2 <= 4 |x - y|^2 / max(|x|, |y|)^2`` on random pairs of any scale.

    The bound behind the ``*_sym`` weights; the reference-only weight
    ``1/|x|^2`` has no such bound (second half: a large ``y`` breaks it).
    """
    g = torch.Generator().manual_seed(5)
    x = torch.randn(4000, 12, generator=g, dtype=torch.float64) * torch.logspace(-2, 3, 4000, dtype=torch.float64)[:, None]
    y = torch.randn(4000, 12, generator=g, dtype=torch.float64) * torch.logspace(3, -2, 4000, dtype=torch.float64)[:, None]
    # Second half: y close to x (ordinary tokens). First half: |x| << |y| (massive only in y).
    y[2000:] = x[2000:] + 0.1 * torch.randn(2000, 12, generator=g, dtype=torch.float64) * x[2000:].norm(dim=1, keepdim=True)
    nx, ny = x.norm(dim=1), y.norm(dim=1)
    normalised = (x / nx[:, None] - y / ny[:, None]).square().sum(1)
    sym = 4.0 * (x - y).square().sum(1) / torch.maximum(nx, ny).square()
    assert bool((normalised <= sym * (1 + 1e-12)).all())
    assert float((normalised / sym).max()) > 0.2  # not a vacuous bound
    # Reference-only weight: the weighted error is unbounded where only y is large.
    ref_only = (x - y).square().sum(1) / nx.square()
    assert float(ref_only.max()) > 1e6 and float(sym.max()) <= 16.0 + 1e-9


def _expected_sym_weights(original, batches, layer, kind, mode, student_end):
    from _residual_models import residual_states

    end = residual_states(original, batches)[layer]["r" if kind == "attention" else "y"]
    energy = end.float().square().mean(dim=1).double()
    median = energy.median()  # the reference's calibration-wide lower median, as for the plain weights
    both = torch.maximum(energy, student_end.float().square().mean(dim=1).double())
    return (median / (median + both) if mode.startswith("rmsnorm") else median / both), energy, both


@pytest.mark.parametrize("mode", ["rmsnorm_sym", "rms_sym", "rmsnorm_sym_radial"])
@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
def test_symmetric_token_weights_in_the_driver(mode, reference_mode, monkeypatch):
    """Residual writers: weights from ``max(reference, quantized stream under W)`` energies.

    Everything is rebuilt from independent hooks and a float64 replay of the
    committed model; the quantized stream's state is ``start + W D``.
    """
    from _dependency_models import linear_inputs, relative_error
    from _residual_models import expected_sites, residual_states
    from test_rtn_calibration_schedule import EXACT, _named_linears

    original, model, batches, record = _token_weight_run(mode, reference_mode, monkeypatch)
    student = linear_inputs(model, batches)
    s_states, t_states = residual_states(model, batches), residual_states(original, batches)
    weights = {key: linear.weight.detach().double() for linear, key in _named_linears(original).items()}
    sites = {(layer, name): kind for layer, names in expected_sites(original).items() for name, kind in names.items()}
    assert sites
    differs = 0
    for key, kind in sites.items():
        stats = record.jobs[key]
        D, W = student[key], weights[key]
        n = D.shape[0]
        end, start = ("r", "h") if kind == "attention" else ("y", "r")
        ref_end = t_states[key[0]][end]
        M = ref_end - s_states[key[0]][start] - D @ W.t()
        omega, ref_energy, both = _expected_sym_weights(original, batches, key[0], kind, mode, ref_end - M)
        differs += int((both > ref_energy * (1 + 1e-9)).sum())
        if mode.endswith("_radial"):
            unit = ref_end.float()
            unit = (unit / unit.norm(dim=1, keepdim=True)).double()
            M = M - unit * (unit * M).sum(1, keepdim=True)
        assert relative_error(stats["H"], (2.0 / n) * (D * omega[:, None]).t() @ D) < EXACT, key
        assert relative_error(stats["cross"], (2.0 / n) * (M * omega[:, None]).t() @ D) < EXACT, key
        assert relative_error(stats["energy"], (2.0 / n) * (M.square() * omega[:, None]).sum(0)) < EXACT, key
    assert differs > 0, "the quantized stream must carry the larger energy at some token"


def test_symmetric_token_weights_bound_a_token_massive_in_one_stream_only():
    """A token massive only in the quantized stream: reference-only weights keep its full mismatch."""
    from auto_quant.calibration.residual_targets import ResidualSite, ResidualTargets

    g = torch.Generator().manual_seed(3)
    tokens, d_in, d_out = 64, 10, 8
    feat = torch.randn(tokens, d_in, generator=g)
    W = torch.randn(d_out, d_in, generator=g) / d_in ** 0.5
    start = torch.randn(tokens, d_out, generator=g)
    ref_end = start + feat @ W.t() + 0.05 * torch.randn(tokens, d_out, generator=g)
    start[7] += 300.0 * torch.ones(d_out)   # massive in the quantized stream only ("gained")
    ref_end[11] += 300.0 * torch.ones(d_out)  # massive in the reference only ("lost")
    target = ref_end - start
    obj = ResidualTargets.__new__(ResidualTargets)
    site = ResidualSite(name="o", kind="attention", start="h", end="r")
    obj.keep, obj._cursor, obj._teacher = False, 0, [{"r": ref_end}]
    energy = ref_end.square().mean(1)
    obj.median_energy = {"r": float(energy.median())}
    mismatch = target - feat @ W.t()
    b = obj.median_energy["r"]
    for mode in ("rmsnorm", "rmsnorm_sym", "rms", "rms_sym"):
        omega = obj.token_weights(site, mode, feat=feat, target=target, weight=W)
        weighted = omega * mismatch.square().mean(1)
        if mode.endswith("_sym"):
            # Every token's weighted mismatch energy is at most 4 b.
            assert float(weighted.max()) <= 4.0 * b * (1 + 1e-5), mode
        else:
            # The reference sees token 7 as ordinary: its massive mismatch keeps its weight.
            assert float(weighted[7]) > 100.0 * b, mode
            assert int(weighted.argmax()) == 7, mode
        # Both families bound the token that is massive in the reference.
        assert float(weighted[11]) <= 4.0 * b * (1 + 1e-5), mode
    with pytest.raises(ValueError, match="need the projection's input"):
        obj.token_weights(site, "rmsnorm_sym")


@pytest.mark.parametrize("mode", ["rmsnorm_sym", "rms_sym"])
@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
def test_symmetric_token_weights_on_paired_only_writers(mode, reference_mode, monkeypatch):
    """AQ_ABLATION_ARM=U: the writers keep their paired statistics, weighted by both streams' energies.

    The weights are those a residual-target solve of the same projection
    would use (reference end state against ``start_hat + W D``), rebuilt here
    from independent hooks and a float64 replay of the committed model.
    """
    from _dependency_models import closed_form, linear_inputs, relative_error
    from _residual_models import expected_sites, residual_states
    from test_rtn_calibration_schedule import EXACT, _named_linears

    original, model, batches, record = _token_weight_run(mode, reference_mode, monkeypatch, arm="U")
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    s_states = residual_states(model, batches)
    weights = {key: linear.weight.detach().double() for linear, key in _named_linears(original).items()}
    sites = {(layer, name): kind for layer, names in expected_sites(original).items() for name, kind in names.items()}
    assert sites
    differs = 0
    for key, stats in record.jobs.items():
        U, X, W = student[key], teacher[key], weights[key]
        n = U.shape[0]
        assert stats["cross"] is None and stats["dXXT"] is not None, key
        if key not in sites:
            H, C, _energy = closed_form(U, X, W)
            assert relative_error(stats["H"], H) < EXACT, key
            assert relative_error(stats["dXXT"], C) < EXACT, key
            continue
        kind = sites[key]
        start = "h" if kind == "attention" else "r"
        student_end = s_states[key[0]][start] + U @ W.t()
        omega, ref_energy, both = _expected_sym_weights(original, batches, key[0], kind, mode, student_end)
        differs += int((both > ref_energy * (1 + 1e-9)).sum())
        assert relative_error(stats["H"], (2.0 / n) * (U * omega[:, None]).t() @ U) < EXACT, key
        assert relative_error(stats["dXXT"], (2.0 / n) * ((X - U) * omega[:, None]).t() @ U) < EXACT, key
        delta = (X - U) @ W.t()
        assert relative_error(stats["energy"], (2.0 / n) * (delta.square() * omega[:, None]).sum(0)) < EXACT, key
        assert relative_error(stats["H"], closed_form(U)[0]) > 10 * EXACT, key
    assert differs > 0, "the quantized stream must carry the larger energy at some token"


def test_radial_projection_still_needs_a_residual_target_with_symmetric_weights(monkeypatch):
    """Paired-only writers have no residual mismatch to project."""
    with pytest.raises(ValueError, match="radial projection needs a residual-target solve"):
        _token_weight_run("rmsnorm_sym_radial", "stream", monkeypatch, arm="U")


# --------------------------------------------------------------------------
#  Token weights on the GPTQ / GPTAQ path (residual-target arm)
# --------------------------------------------------------------------------
def _gptq_family_run(algorithm, mode, monkeypatch, *, act_order=False, arm="UR", original=None,
                     reference_scope="default", reader_weight="none"):
    """Run GPTQ / GPTAQ + ReQuant on the toy decoder and record every Phase-2 job.

    Job tensors come back in the linear's own column order (a job of an
    ``act_order`` solve stores them permuted). ``arm=""`` are paired-only
    writers, ``requant.reference_scope=paired``, unless a scope is given.
    """
    from unittest.mock import patch

    import auto_quant.calibration.driver as driver
    from auto_quant import GPTAQConfig, GPTQConfig
    from auto_quant.algorithms.transforms.rotation.config import RotationConfig
    from auto_quant.config import ReQuantHParams
    from _dependency_models import calibration_batches, clone
    from test_rtn_calibration_schedule import MODELS, STEPS, _named_linears

    monkeypatch.setenv("AQ_ABLATION_ARM", arm)
    if not arm and reference_scope == "default":
        reference_scope = "paired"
    original = MODELS["native-dense"]() if original is None else original
    batches = calibration_batches(windows=7, steps=STEPS)
    model = clone(original)
    names = _named_linears(model)
    jobs = {}
    real = driver._execute_requant_jobs

    def execute(job_list, **kwargs):
        for job in job_list:
            inv = None if job.invperm is None else job.invperm.cpu()

            def cols(tensor, square=False):
                if tensor is None:
                    return None
                tensor = tensor.detach().double().cpu()
                if inv is not None:
                    tensor = tensor[:, inv]
                    if square:
                        tensor = tensor[inv]
                return tensor.clone()

            jobs[names[driver.unwrap_weight_module(job.mod)]] = {
                "H": cols(job.H_orig, square=True), "dXXT": cols(job.dXXT, square=True), "cross": cols(job.cross),
                "energy": None if job.row_energy is None else job.row_energy.detach().double().cpu().clone(),
                "codes": cols(job.W_int),
            }
        return real(job_list, **kwargs)

    config_cls = GPTAQConfig if algorithm == "gptaq" else GPTQConfig
    config = config_cls(
        bits=3, sym=True, group_size=-1, act_order=act_order, clip_scale_search=False, use_requant=True,
        requant=ReQuantHParams(
            num_sweeps=4, num_candidates=2, strategy="parallel_greedy", threshold="exact", mismatch="paired",
            min_gain_eps=0.2, lambda_anchor=0.0, token_weight=mode, reference_scope=reference_scope,
            reader_weight=reader_weight,
        ),
        rotation=RotationConfig(enabled=False),
    )
    with patch.object(driver, "_execute_requant_jobs", execute):
        driver.run_gptq_family(model, config, batches, device="cpu", seqlen=STEPS)
    return original, model, batches, jobs


@pytest.mark.parametrize("algorithm", ["gptq", "gptaq"])
@pytest.mark.parametrize("mode", ["rmsnorm", "rmsnorm_sym", "rmsnorm_sym_radial"])
@pytest.mark.parametrize("act_order", [False, True])
def test_token_weights_on_the_gptq_family_path(algorithm, mode, act_order, monkeypatch):
    """Residual-target arm of GPTQ / GPTAQ: Phase-2 of a residual writer solves the weighted problem.

    Checked against an independent float64 replay of the committed model. The
    other linears keep their unweighted statistics, and Phase-1 of the first
    writer returns the codes of the unweighted run (its statistics are not
    touched by the weights).
    """
    from _dependency_models import closed_form, linear_inputs, relative_error
    from _residual_models import expected_sites, residual_states
    from test_rtn_calibration_schedule import EXACT, _named_linears

    original, model, batches, jobs = _gptq_family_run(algorithm, mode, monkeypatch, act_order=act_order)
    _same, _plain_model, _batches, plain = _gptq_family_run(
        algorithm, "none", monkeypatch, act_order=act_order, original=original
    )
    student = linear_inputs(model, batches)
    s_states, t_states = residual_states(model, batches), residual_states(original, batches)
    weights = {key: linear.weight.detach().double() for linear, key in _named_linears(original).items()}
    sites = {(layer, name): kind for layer, names in expected_sites(original).items() for name, kind in names.items()}
    assert sites and set(sites) <= set(jobs)
    for key, stats in jobs.items():
        D, W = student[key], weights[key]
        n = D.shape[0]
        if key not in sites:
            assert stats["cross"] is None, key
            assert relative_error(stats["H"], closed_form(D)[0]) < EXACT, key
            continue
        kind = sites[key]
        end, start = ("r", "h") if kind == "attention" else ("y", "r")
        ref_end = t_states[key[0]][end]
        M = ref_end - s_states[key[0]][start] - D @ W.t()
        if "_sym" in mode:
            omega = _expected_sym_weights(original, batches, key[0], kind, mode, ref_end - M)[0]
        else:
            omega = _expected_weights(original, batches, key[0], kind, mode)
        if mode.endswith("_radial"):
            unit = ref_end.float()
            unit = (unit / unit.norm(dim=1, keepdim=True)).double()
            M = M - unit * (unit * M).sum(1, keepdim=True)
        assert stats["dXXT"] is None, key
        assert relative_error(stats["H"], (2.0 / n) * (D * omega[:, None]).t() @ D) < EXACT, key
        assert relative_error(stats["cross"], (2.0 / n) * (M * omega[:, None]).t() @ D) < EXACT, key
        assert relative_error(stats["energy"], (2.0 / n) * (M.square() * omega[:, None]).sum(0)) < EXACT, key
        assert relative_error(stats["H"], closed_form(D)[0]) > 10 * EXACT, key
    first = min(key for key, kind in sites.items() if kind == "attention")
    assert first[0] == 0
    assert torch.equal(jobs[first]["codes"], plain[first]["codes"]), "Phase-1 must not see the token weights"
    assert relative_error(jobs[first]["H"], plain[first]["H"]) > 10 * EXACT


@pytest.mark.parametrize("mode", ["rmsnorm", "rmsnorm_sym_radial"])
def test_gptq_family_reference_only_weights_need_a_residual_target_arm(mode, monkeypatch):
    """Paired-only GPTQ writers: only the symmetric weights (no projection) reach them."""
    from auto_quant.exceptions import AutoQuantConfigurationError

    with pytest.raises(AutoQuantConfigurationError, match="residual-target"):
        _gptq_family_run("gptq", mode, monkeypatch, arm="")


@pytest.mark.parametrize("algorithm", ["gptq", "gptaq"])
@pytest.mark.parametrize("arm", ["", "U"])
@pytest.mark.parametrize("act_order", [False, True])
def test_symmetric_token_weights_on_paired_only_gptq_family_writers(algorithm, arm, act_order, monkeypatch):
    """Paired-only GPTQ / GPTAQ: a writer's Phase-2 scores its paired output, symmetrically weighted.

    ``cross = (2/n) sum_t w_t [W (x_t - d_t)] d_t^T`` with the weights a
    residual-target solve would use; every other linear keeps its unweighted
    paired statistics and Phase-1 of the first writer its codes.
    """
    from _dependency_models import closed_form, linear_inputs, relative_error
    from _residual_models import expected_sites, residual_states
    from test_rtn_calibration_schedule import EXACT, _named_linears

    mode = "rmsnorm_sym"
    original, model, batches, jobs = _gptq_family_run(algorithm, mode, monkeypatch, act_order=act_order, arm=arm)
    _same, _plain_model, _batches, plain = _gptq_family_run(
        algorithm, "none", monkeypatch, act_order=act_order, arm=arm, original=original
    )
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    s_states = residual_states(model, batches)
    weights = {key: linear.weight.detach().double() for linear, key in _named_linears(original).items()}
    sites = {(layer, name): kind for layer, names in expected_sites(original).items() for name, kind in names.items()}
    assert sites and set(sites) <= set(jobs)
    for key, stats in jobs.items():
        U, X, W = student[key], teacher[key], weights[key]
        n = U.shape[0]
        if key not in sites:
            H, C, _energy = closed_form(U, X, W)
            assert stats["cross"] is None and stats["dXXT"] is not None, key
            assert relative_error(stats["H"], H) < EXACT, key
            assert relative_error(stats["dXXT"], C) < EXACT, key
            continue
        kind = sites[key]
        start = "h" if kind == "attention" else "r"
        omega = _expected_sym_weights(original, batches, key[0], kind, mode, s_states[key[0]][start] + U @ W.t())[0]
        M = (X - U) @ W.t()
        assert stats["dXXT"] is None, key
        assert relative_error(stats["H"], (2.0 / n) * (U * omega[:, None]).t() @ U) < EXACT, key
        assert relative_error(stats["cross"], (2.0 / n) * (M * omega[:, None]).t() @ U) < EXACT, key
        assert relative_error(stats["energy"], (2.0 / n) * (M.square() * omega[:, None]).sum(0)) < EXACT, key
        # The unweighted run scores the same paired output through dXXT.
        assert plain[key]["cross"] is None and plain[key]["dXXT"] is not None, key
    first = min(key for key, kind in sites.items() if kind == "attention")
    assert torch.equal(jobs[first]["codes"], plain[first]["codes"]), "Phase-1 must not see the token weights"


# --------------------------------------------------------------------------
#  Diagnostic: selected solves against the shared inputs only
# --------------------------------------------------------------------------
def test_drop_mismatch_at_selects_single_solves(monkeypatch):
    """AQ_EXP_DROP_MISMATCH_AT: only the listed solves lose their mismatch statistics."""
    import auto_quant.calibration.driver as driver
    from auto_quant.kernels.requant import _drops_mismatch, _parse_drop_mismatch_at
    from _dependency_models import calibration_batches, clone
    from _residual_models import expected_sites
    from test_rtn_calibration_schedule import MODELS, STEPS, _config, recorded_run

    entries = _parse_drop_mismatch_at("1:mlp.down_proj, 3+:self_attn.o_proj")
    assert entries == [(1, False, "mlp.down_proj"), (3, True, "self_attn.o_proj")]
    assert _drops_mismatch(entries, 1, "mlp.down_proj") and not _drops_mismatch(entries, 2, "mlp.down_proj")
    assert _drops_mismatch(entries, 5, "self_attn.o_proj") and not _drops_mismatch(entries, 2, "self_attn.o_proj")
    assert _parse_drop_mismatch_at("") == []
    with pytest.raises(ValueError, match="AQ_EXP_DROP_MISMATCH_AT"):
        _parse_drop_mismatch_at("mlp.down_proj")

    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", "stream")
    original, batches = MODELS["native-dense"](), calibration_batches(windows=7, steps=STEPS)
    sites = {(layer, name) for layer, names in expected_sites(original).items() for name in names}
    chosen = (1, "mlp.down_proj")
    assert chosen in sites
    seen = {}
    for label, value in (("plain", ""), ("dropped", "1:mlp.down_proj")):
        monkeypatch.setenv("AQ_EXP_DROP_MISMATCH_AT", value)
        model = clone(original)
        with recorded_run(model) as record:
            driver.run_rtn(model, _config(), batches, device="cpu", seqlen=STEPS)
        seen[label] = record.jobs
    assert set(seen["plain"]) == set(seen["dropped"])
    for key, stats in seen["dropped"].items():
        plain = seen["plain"][key]
        if key == chosen:
            assert stats["cross"] is None and stats["dXXT"] is None and stats["energy"] is None
            assert plain["cross"] is not None
        elif key[0] < chosen[0] or (key[0] == chosen[0] and key not in sites):
            # Solved before the chosen one (or in its block, upstream of it): identical statistics.
            for name in ("H", "cross", "dXXT", "energy"):
                assert (stats[name] is None) == (plain[name] is None), (key, name)
                if stats[name] is not None and key[0] < chosen[0]:
                    assert torch.equal(stats[name], plain[name]), (key, name)


# --------------------------------------------------------------------------
#  Mismatch (Cauchy) token weights
# --------------------------------------------------------------------------
def test_mismatch_token_weights_bound_flipped_tokens_and_keep_consistent_ones():
    """``b / (b + m_t^2)``: a flipped token is bounded, a consistent massive token keeps its weight."""
    from auto_quant.calibration.residual_targets import ResidualSite, ResidualTargets

    g = torch.Generator().manual_seed(5)
    tokens, d_in, d_out = 64, 10, 8
    feat = torch.randn(tokens, d_in, generator=g)
    W = torch.randn(d_out, d_in, generator=g) / d_in ** 0.5
    start = torch.randn(tokens, d_out, generator=g)
    ref_end = start + feat @ W.t() + 0.05 * torch.randn(tokens, d_out, generator=g)
    massive = 300.0 * torch.ones(d_out)
    start[7] += massive                      # massive in the quantized stream only
    ref_end[11] += massive                   # massive in the reference only
    start[20] += massive
    ref_end[20] += massive                   # massive in both streams, in agreement
    target = ref_end - start
    obj = ResidualTargets.__new__(ResidualTargets)
    site = ResidualSite(name="o", kind="attention", start="h", end="r")
    obj.keep, obj._cursor, obj._teacher = False, 0, [{"r": ref_end}]
    b = float(ref_end.square().mean(1).median())
    obj.median_energy = {"r": b}
    mismatch = (target - feat @ W.t()).square().mean(1)
    omega = obj.token_weights(site, "mismatch", feat=feat, target=target, weight=W)
    assert torch.allclose(omega.double(), b / (b + mismatch.double()), rtol=1e-5)
    assert float((omega * mismatch).max()) < b
    assert float(omega[7]) < 1e-3 and float(omega[11]) < 1e-3
    assert float(omega[20]) > 0.9                                  # consistent massive token: kept
    sym = obj.token_weights(site, "rmsnorm_sym", feat=feat, target=target, weight=W)
    assert float(sym[20]) < 1e-3                                   # the symmetric weights drop it
    assert ResidualTargets.reads_student("mismatch") and not ResidualTargets.symmetric("mismatch")
    assert ResidualTargets.weight_base("mismatch") == "mismatch" and not ResidualTargets.projects("mismatch")
    with pytest.raises(ValueError, match="unknown token weight mode"):
        ResidualTargets.weight_base("mismatch_radial")
    with pytest.raises(ValueError, match="need the projection's input"):
        obj.token_weights(site, "mismatch")


def _expected_mismatch_weights(original, batches, layer, kind, mismatch):
    from _residual_models import residual_states

    end = residual_states(original, batches)[layer]["r" if kind == "attention" else "y"]
    median = end.float().square().mean(dim=1).double().median()
    return median / (median + mismatch.float().square().mean(dim=1).double())


@pytest.mark.parametrize("arm", ["", "U"])
@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
def test_mismatch_token_weights_in_the_rtn_driver(arm, reference_mode, monkeypatch):
    """Residual-target (native) and paired-only (U) writers under the mismatch weights."""
    from _dependency_models import linear_inputs, relative_error
    from _residual_models import expected_sites, residual_states
    from test_rtn_calibration_schedule import EXACT, _named_linears

    original, model, batches, record = _token_weight_run("mismatch", reference_mode, monkeypatch, arm=arm)
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    s_states, t_states = residual_states(model, batches), residual_states(original, batches)
    weights = {key: linear.weight.detach().double() for linear, key in _named_linears(original).items()}
    sites = {(layer, name): kind for layer, names in expected_sites(original).items() for name, kind in names.items()}
    assert sites
    for key, kind in sites.items():
        stats = record.jobs[key]
        D, X, W = student[key], teacher[key], weights[key]
        n = D.shape[0]
        end, start = ("r", "h") if kind == "attention" else ("y", "r")
        M = t_states[key[0]][end] - s_states[key[0]][start] - D @ W.t()
        omega = _expected_mismatch_weights(original, batches, key[0], kind, M)
        assert float(omega.max() / omega.min()) > 1.01
        assert relative_error(stats["H"], (2.0 / n) * (D * omega[:, None]).t() @ D) < EXACT, key
        if arm == "U":
            assert stats["cross"] is None
            assert relative_error(stats["dXXT"], (2.0 / n) * ((X - D) * omega[:, None]).t() @ D) < EXACT, key
            paired = (X - D) @ W.t()
            assert relative_error(stats["energy"], (2.0 / n) * (paired.square() * omega[:, None]).sum(0)) < EXACT
        else:
            assert relative_error(stats["cross"], (2.0 / n) * (M * omega[:, None]).t() @ D) < EXACT, key
            assert relative_error(stats["energy"], (2.0 / n) * (M.square() * omega[:, None]).sum(0)) < EXACT, key


@pytest.mark.parametrize("algorithm", ["gptq", "gptaq"])
@pytest.mark.parametrize("arm", ["UR", ""])
def test_mismatch_token_weights_on_the_gptq_family_path(algorithm, arm, monkeypatch):
    """GPTQ / GPTAQ: residual-target (UR) and paired-only writers under the mismatch weights."""
    from _dependency_models import linear_inputs, relative_error
    from _residual_models import expected_sites, residual_states
    from test_rtn_calibration_schedule import EXACT, _named_linears

    original, model, batches, jobs = _gptq_family_run(algorithm, "mismatch", monkeypatch, act_order=True, arm=arm)
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    s_states, t_states = residual_states(model, batches), residual_states(original, batches)
    weights = {key: linear.weight.detach().double() for linear, key in _named_linears(original).items()}
    sites = {(layer, name): kind for layer, names in expected_sites(original).items() for name, kind in names.items()}
    assert sites and set(sites) <= set(jobs)
    for key, kind in sites.items():
        stats = jobs[key]
        D, X, W = student[key], teacher[key], weights[key]
        n = D.shape[0]
        end, start = ("r", "h") if kind == "attention" else ("y", "r")
        M = t_states[key[0]][end] - s_states[key[0]][start] - D @ W.t()
        omega = _expected_mismatch_weights(original, batches, key[0], kind, M)
        scored = M if arm == "UR" else (X - D) @ W.t()
        assert relative_error(stats["H"], (2.0 / n) * (D * omega[:, None]).t() @ D) < EXACT, key
        assert relative_error(stats["cross"], (2.0 / n) * (scored * omega[:, None]).t() @ D) < EXACT, key
        assert relative_error(stats["energy"], (2.0 / n) * (scored.square() * omega[:, None]).sum(0)) < EXACT, key


def test_calibration_wide_median_is_the_same_on_every_rank():
    """``finish_end_energy(gather)``: every rank gets the median of the union, whatever its shard."""
    from auto_quant.calibration.residual_targets import ResidualSite, ResidualTargets

    g = torch.Generator().manual_seed(11)
    states = torch.randn(40, 6, generator=g) * torch.logspace(-1, 2, 40)[:, None]
    shards = [states[:3], states[3:3], states[3:29], states[29:]]            # unequal, one empty
    energies = [ResidualTargets._token_energy(shard) for shard in shards]
    expected = float(torch.cat(energies).double().median())

    def rank(index):
        obj = ResidualTargets.__new__(ResidualTargets)
        obj.sites = {"o": ResidualSite(name="o", kind="attention", start="h", end="r")}
        obj.inputs = False
        obj.median_energy, obj._energy = {}, {}
        if shards[index].shape[0]:
            obj._teacher = [{"r": shards[index]}]
            obj.observe_end_energy()
        return obj

    medians = []
    for index in range(len(shards)):
        obj = rank(index)
        local = torch.cat(obj._energy["r"]) if obj._energy else torch.empty(0)
        assert local.numel() == shards[index].shape[0]
        medians.append(obj.finish_end_energy(gather=lambda mine: [e for e in energies])["r"])
    assert medians == [expected] * len(shards)
    local_medians = {float(e.double().median()) for e in energies if e.numel()}
    assert len(local_medians) == 3 and expected not in local_medians - {expected} and len(local_medians - {expected}) >= 2
    # a different order of the same tokens gives the same value
    shuffled = rank(2)
    assert shuffled.finish_end_energy(gather=lambda mine: [e.flip(0) for e in reversed(energies)])["r"] == expected
    # no observation at all is an error, not a silent default
    empty = rank(1)
    with pytest.raises(RuntimeError, match="no reference token was observed"):
        empty.finish_end_energy()
    # with the branch inputs kept (reader weights) the state a site starts from gets its median too
    both = rank(2)
    both.inputs = True
    both._teacher = [{"h": 2.0 * shards[2], "r": shards[2]}]
    both._energy = {}
    both.observe_end_energy()
    medians = both.finish_end_energy()
    assert set(medians) == {"h", "r"}
    assert medians["h"] == float(ResidualTargets._token_energy(2.0 * shards[2]).double().median())


# --------------------------------------------------------------------------
#  Reader weights: token weights of the paired input-side statistics
# --------------------------------------------------------------------------
def _reader_states(original):
    """``{(layer, name): "h" | "r"}``: input-side projections of a branch that has a residual site."""
    from _residual_models import expected_sites
    from auto_quant.modeling.dependency import projection_site
    from test_rtn_calibration_schedule import _named_linears

    start = {"attention": "h", "mlp": "r", "shared_expert": "r"}
    out = {}
    for layer, sites in expected_sites(original).items():
        branches = {projection_site(name).branch: start[kind] for name, kind in sites.items()}
        for index, name in _named_linears(original).values():
            reader = projection_site(name)
            if index == layer and reader.role == "in" and reader.branch in branches:
                out[(layer, name)] = branches[reader.branch]
    return out


def _expected_reader_weights(original, model, batches, layer, state, mode="mismatch"):
    """The reader weights of ``mode`` from independent hooks on the original and the committed model."""
    from _residual_models import residual_states

    reference = residual_states(original, batches)[layer][state]
    student = residual_states(model, batches)[layer][state]
    ours, theirs = reference.float().square().mean(dim=1).double(), student.float().square().mean(dim=1).double()
    if mode == "energy_ratio":
        return torch.minimum(ours, theirs) / torch.maximum(ours, theirs)
    median = ours.median()
    return median / (median + (reference.float() - student.float()).square().mean(dim=1).double())


@pytest.mark.parametrize("arm", ["", "U", "RP"])
@pytest.mark.parametrize("writer_mode", ["none", "mismatch"])
@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
@pytest.mark.parametrize("reader_mode", ["mismatch", "energy_ratio"])
def test_reader_weights_in_the_rtn_driver(arm, writer_mode, reference_mode, reader_mode, monkeypatch):
    """Paired input-side projections solve the weighted problem; writers keep their own statistics."""
    from _dependency_models import linear_inputs, relative_error
    from _residual_models import expected_sites
    from test_rtn_calibration_schedule import EXACT, _named_linears

    original, model, batches, record = _token_weight_run(
        writer_mode, reference_mode, monkeypatch, arm=arm, bits=3, reader_weight=reader_mode,
    )
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    weights = {key: linear.weight.detach().double() for linear, key in _named_linears(original).items()}
    readers = _reader_states(original)
    assert set(readers.values()) == {"h", "r"} and set(readers) <= set(record.jobs)
    uneven = set()
    for key, state in readers.items():
        stats = record.jobs[key]
        D, X, W = student[key], teacher[key], weights[key]
        n = D.shape[0]
        omega = _expected_reader_weights(original, model, batches, key[0], state, reader_mode)
        assert stats["cross"] is None and stats["dXXT"] is not None, key
        assert relative_error(stats["H"], (2.0 / n) * (D * omega[:, None]).t() @ D) < EXACT, key
        assert relative_error(stats["dXXT"], (2.0 / n) * ((X - D) * omega[:, None]).t() @ D) < EXACT, key
        paired = (X - D) @ W.t()
        assert relative_error(stats["energy"], (2.0 / n) * (paired.square() * omega[:, None]).sum(0)) < EXACT, key
        if key[0] == 0 and state == "h":
            assert torch.equal(omega, torch.ones_like(omega)), "both streams share the first block's input"
        elif float(omega.max() / omega.min()) > 1.01:
            uneven.add(state)
            assert relative_error(stats["H"], (2.0 / n) * D.t() @ D) > 10 * EXACT, key
    assert uneven == {"h", "r"}, "the toy streams must differ unevenly at both branch inputs"
    if writer_mode == "none":
        # The residual writers are not weighted by the readers' option.
        for layer, names in expected_sites(original).items():
            for name in names:
                D = student[(layer, name)]
                assert relative_error(record.jobs[(layer, name)]["H"], (2.0 / D.shape[0]) * D.t() @ D) < EXACT


def test_reader_weights_need_a_verified_site_of_the_branch(monkeypatch):
    """A branch whose output projection is no verified residual site keeps unweighted paired statistics."""
    from _dependency_models import closed_form, linear_inputs, relative_error
    from auto_quant.modeling.dependency import projection_site
    from test_rtn_calibration_schedule import EXACT, _named_linears

    original, model, batches, record = _token_weight_run(
        "none", "stream", monkeypatch, kind="scaled-dense", bits=3, reader_weight="mismatch",
    )
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    weights = {key: linear.weight.detach().double() for linear, key in _named_linears(original).items()}
    readers = _reader_states(original)
    assert readers and set(readers.values()) == {"r"}, "the scaled attention output is no residual site"
    plain = 0
    for key, stats in record.jobs.items():
        if projection_site(key[1]).role != "in":
            continue
        D, X, W = student[key], teacher[key], weights[key]
        n = D.shape[0]
        if key in readers:
            omega = _expected_reader_weights(original, model, batches, key[0], readers[key])
            assert relative_error(stats["H"], (2.0 / n) * (D * omega[:, None]).t() @ D) < EXACT, key
            assert relative_error(stats["dXXT"], (2.0 / n) * ((X - D) * omega[:, None]).t() @ D) < EXACT, key
        else:
            H, C, energy = closed_form(D, X, W)
            assert relative_error(stats["H"], H) < EXACT, key
            assert relative_error(stats["dXXT"], C) < EXACT, key
            assert relative_error(stats["energy"], energy) < EXACT, key
            plain += 1
    assert plain


def test_reader_weights_do_not_depend_on_the_batch_size(monkeypatch):
    """Calibration-wide reader weights: batches of 1 and of 4 windows collect the same statistics."""
    import auto_quant.calibration.driver as driver
    from _dependency_models import calibration_batches, clone, relative_error
    from test_rtn_calibration_schedule import MODELS, STEPS, _config, recorded_run

    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", "stream")
    original = MODELS["native-dense"]()
    seen = []
    for batch in (1, 4):
        model = clone(original)
        with recorded_run(model) as record:
            driver.run_rtn(
                model,
                _config(bits=3, reader_weight="mismatch", token_weight="mismatch", num_sweeps=1, min_gain_eps=1e9),
                calibration_batches(windows=8, steps=STEPS, batch=batch), device="cpu", seqlen=STEPS,
            )
        seen.append(record.jobs)
    assert set(seen[0]) == set(seen[1])
    for key in seen[0]:
        for name in ("H", "cross", "dXXT", "energy"):
            a, b = seen[0][key][name], seen[1][key][name]
            assert (a is None) == (b is None)
            if a is not None:
                assert relative_error(a, b) < 1e-4, (key, name)


def test_reader_weight_is_recorded_and_refused_where_it_weights_nothing():
    from auto_quant.calibration.driver import (
        _config_fingerprint,
        _effective_config_fingerprint,
        _requant_objective_identity,
    )
    from auto_quant.config import resolve_requant_policy
    from auto_quant.exceptions import AutoQuantConfigurationError

    base, explicit = _quant_config(), _quant_config(reader_weight="none")
    assert _config_fingerprint(base) == _config_fingerprint(explicit)
    assert _effective_config_fingerprint(base) == _effective_config_fingerprint(explicit)
    on = _quant_config(reader_weight="mismatch")
    both = _quant_config(reader_weight="mismatch", token_weight="mismatch")
    writers = _quant_config(token_weight="mismatch")
    assert len({_config_fingerprint(cfg) for cfg in (base, on, both, writers)}) == 4
    assert len({_effective_config_fingerprint(cfg) for cfg in (base, on, both, writers)}) == 4
    assert _requant_objective_identity(on)["experimental"] == {"reader_weight": "mismatch"}
    assert _requant_objective_identity(both)["experimental"] == {
        "token_weight": "mismatch", "reader_weight": "mismatch",
    }
    assert resolve_requant_policy(on).effective_reader_weight == "mismatch"
    for kw in (dict(mismatch="none"), dict(reference_scope="writers"), dict(reference_scope="writers_stream")):
        with pytest.raises(AutoQuantConfigurationError, match="reader_weight"):
            resolve_requant_policy(_quant_config(reader_weight="mismatch", **kw))
    scoped = resolve_requant_policy(_quant_config(reader_weight="mismatch", reference_scope="stream_and_readers"))
    assert scoped.experimental() == {"reference_scope": "stream_and_readers", "reader_weight": "mismatch"}


def test_reader_weights_restore_the_response_shared_with_relocated_tokens():
    """Closed form of the paired optimum, ``W (I + gamma dXXT H^-1)``, with ``W = I``.

    Tokens that are massive in the quantized stream only share their input
    direction with the tokens that are massive in both streams; their
    reference inputs are ordinary. Unweighted, they bend the response to that
    direction; with the stream-mismatch weights the consistent tokens get
    their paired target back and ordinary tokens lose nothing.
    """
    from auto_quant.calibration.residual_targets import ResidualTargets

    g = torch.Generator().manual_seed(5)
    d, n_ord, n_both, n_moved = 12, 600, 24, 24

    def ordinary(n):
        return torch.randn(n, d, generator=g, dtype=torch.float64)

    massive = torch.zeros(d, dtype=torch.float64)
    massive[0] = 60.0
    reference = torch.cat([ordinary(n_ord), massive + ordinary(n_both), ordinary(n_moved)])
    student = torch.cat([
        reference[:n_ord] + 0.1 * ordinary(n_ord),      # the same state up to noise
        1.02 * massive + ordinary(n_both),              # massive in both streams
        massive + ordinary(n_moved),                    # massive in the quantized stream only
    ])

    def normed(state):
        return state / state.square().mean(dim=1, keepdim=True).sqrt()

    x, u = normed(reference), normed(student)
    energy = ResidualTargets._token_energy
    median = energy(reference).double().median()
    omega = median / (median + energy(reference - student).double())
    assert float(omega[:n_ord].min()) > 0.9 and float(omega[-n_moved:].max()) < 1e-2

    def optimum(weight):
        H = torch.zeros(d, d, dtype=torch.float64)
        C = torch.zeros(d, d, dtype=torch.float64)
        accumulate_hessian_(H, 0, u, dXXT=C, fp_inp=x.t(), **({} if weight is None else {"token_weight": weight}))
        return torch.eye(d, dtype=torch.float64) + GAMMA * C @ torch.linalg.inv(H)

    def loss(Q, rows):
        target = (1.0 - GAMMA) * u[rows] + GAMMA * x[rows]
        return float((u[rows] @ Q.t() - target).square().sum() / x[rows].square().sum())

    plain, weighted = optimum(None), optimum(omega)
    both, ordinary_rows = slice(n_ord, n_ord + n_both), slice(0, n_ord)
    assert loss(weighted, both) < 0.2 * loss(plain, both)          # measured 0.08
    assert loss(weighted, ordinary_rows) < 1.02 * loss(plain, ordinary_rows)


@pytest.mark.parametrize("algorithm", ["gptq", "gptaq"])
@pytest.mark.parametrize("arm", ["", "UR", "RP"])
@pytest.mark.parametrize("act_order", [False, True])
@pytest.mark.parametrize("reader_mode", ["mismatch", "energy_ratio"])
def test_reader_weights_on_the_gptq_family_path(algorithm, arm, act_order, reader_mode, monkeypatch):
    """Phase-2 of a paired input-side projection solves the weighted problem; the writers keep theirs."""
    from _dependency_models import closed_form, linear_inputs, relative_error
    from _residual_models import expected_sites
    from test_rtn_calibration_schedule import EXACT, _named_linears

    original, model, batches, jobs = _gptq_family_run(
        algorithm, "none", monkeypatch, act_order=act_order, arm=arm, reader_weight=reader_mode,
    )
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    weights = {key: linear.weight.detach().double() for linear, key in _named_linears(original).items()}
    readers = _reader_states(original)
    assert set(readers.values()) == {"h", "r"} and set(readers) <= set(jobs)
    uneven = set()
    for key, state in readers.items():
        stats = jobs[key]
        D, X, W = student[key], teacher[key], weights[key]
        n = D.shape[0]
        omega = _expected_reader_weights(original, model, batches, key[0], state, reader_mode)
        assert stats["cross"] is None and stats["dXXT"] is not None, key
        assert relative_error(stats["H"], (2.0 / n) * (D * omega[:, None]).t() @ D) < EXACT, key
        assert relative_error(stats["dXXT"], (2.0 / n) * ((X - D) * omega[:, None]).t() @ D) < EXACT, key
        paired = (X - D) @ W.t()
        assert relative_error(stats["energy"], (2.0 / n) * (paired.square() * omega[:, None]).sum(0)) < EXACT, key
        if float(omega.max() / omega.min()) > 1.01:
            uneven.add(state)
            assert relative_error(stats["H"], closed_form(D)[0]) > 10 * EXACT, key
    assert uneven == {"h", "r"}, "the toy streams must differ unevenly at both branch inputs"
    if arm == "":
        # Paired-only writers are not weighted by the readers' option.
        for layer, names in expected_sites(original).items():
            for name in names:
                key = (layer, name)
                H, C, _energy = closed_form(student[key], teacher[key], weights[key])
                assert relative_error(jobs[key]["H"], H) < EXACT, key
                assert relative_error(jobs[key]["dXXT"], C) < EXACT, key


@pytest.mark.parametrize("phase1", [False, True])
@pytest.mark.parametrize("act_order", [False, True])
def test_phase2_weights_leave_the_phase1_statistics_and_codes_alone(phase1, act_order):
    """One wrapper, the same batches with and without Phase-2 token weights.

    ``H`` / ``dXXT`` and the Phase-1 codes are equal bit for bit (GPTQ and
    GPTAQ Phase-1); the Phase-2 job holds the token-weighted statistics.
    """
    from auto_quant.kernels.quant_primitives import WeightQuantizer
    from auto_quant.kernels.requant import GPTQReQuant

    g = torch.Generator().manual_seed(21)
    cols, rows, tokens, batch = 12, 6, 160, 40
    U = torch.randn(tokens, cols, generator=g)
    X = U + 0.3 * torch.randn(tokens, cols, generator=g)
    omega = torch.rand(tokens, generator=g) * 0.9 + 0.05

    def run(weighted):
        torch.manual_seed(3)
        layer = torch.nn.Linear(cols, rows, bias=False)
        wrapper = GPTQReQuant(layer, use_dxxt=True, use_phase1_dxxt=phase1, use_phase2_dxxt=True)
        wrapper.quantizer = WeightQuantizer()
        wrapper.quantizer.configure(3, perchannel=True, sym=True, clip_scale_search=False)
        wrapper.track_row_energy([wrapper])
        cursor = {"at": 0}
        if weighted:
            wrapper.enable_phase2_weights(lambda: omega[cursor["at"]:cursor["at"] + batch])
        for start in range(0, tokens, batch):
            cursor["at"] = start
            wrapper.fp_inp = [X[start:start + batch].t().contiguous()]
            wrapper.add_batch(U[start:start + batch].reshape(1, batch, cols), None)
        raw = wrapper.H.clone(), wrapper.dXXT.clone()
        wrapper.fasterquant(
            actorder=act_order, alpha=0.25, requant_sweeps=4, requant_candidates=2,
            requant_min_gain_eps=0.2, defer_requant=True, linear_name="proj", requant_threshold="exact",
        )
        return raw, wrapper._pending_requant, layer.weight.data.clone()

    (H0, C0), plain, codes0 = run(False)
    (H1, C1), weighted, codes1 = run(True)
    assert torch.equal(H0, H1) and torch.equal(C0, C1)
    assert torch.equal(codes0, codes1) and torch.equal(plain.W_int, weighted.W_int)
    back = weighted.invperm if act_order else torch.arange(cols)
    Ud, Xd, w = U.double(), X.double(), omega.double()[:, None]
    W = weighted.W_orig[:, back].double()
    scale = 2.0 / tokens
    assert torch.allclose(weighted.H_orig[back][:, back].double(), scale * (Ud * w).t() @ Ud, rtol=1e-4, atol=1e-5)
    assert torch.allclose(
        weighted.dXXT[back][:, back].double(), scale * ((Xd - Ud) * w).t() @ Ud, rtol=1e-4, atol=1e-5,
    )
    assert torch.allclose(
        weighted.row_energy.double(), scale * (((Xd - Ud) @ W.t()).square() * w).sum(0), rtol=1e-4, atol=1e-6,
    )
    assert torch.allclose(plain.H_orig[back][:, back].double(), scale * Ud.t() @ Ud, rtol=1e-4, atol=1e-5)
    assert not torch.allclose(weighted.H_orig, plain.H_orig, rtol=1e-3, atol=1e-6)


def test_energy_ratio_reader_weights_keep_consistent_massive_tokens(monkeypatch):
    """``energy_ratio``: 1 for a token with the same energy in both streams, however large; the ratio otherwise."""
    from auto_quant.calibration.residual_targets import READER_CLASS_ENV, ResidualTargets

    monkeypatch.delenv(READER_CLASS_ENV, raising=False)
    torch.manual_seed(0)
    reference = torch.randn(1, 6, 8)
    student = reference.clone()
    reference[0, 0] *= 40.0  # massive in both streams: a consistent pair
    student[0, 0] *= 40.0
    student[0, 2] *= 40.0    # gained
    reference[0, 4] *= 40.0  # lost
    student[0, 5] *= 2.0     # an ordinary token with twice the amplitude
    reference[0, 3] = 0.0    # no energy in either stream
    student[0, 3] = 0.0
    targets = object.__new__(ResidualTargets)
    targets.median_energy = {"h": 1.0}
    targets._role = "student"
    targets._now = {"h": student}
    targets.class_counts = {}
    targets._reference = lambda key, like: reference
    weights = targets.input_weights("h", mode="energy_ratio")
    expected = torch.tensor([1.0, 1.0, 1.0 / 1600.0, 1.0, 1.0 / 1600.0, 0.25])
    assert torch.allclose(weights, expected, rtol=1e-5), weights
    # A common rescaling of both streams (or of the model) changes nothing: no scale enters.
    targets._now = {"h": 7.0 * student}
    targets._reference = lambda key, like: 7.0 * reference
    assert torch.allclose(targets.input_weights("h", mode="energy_ratio"), expected, rtol=1e-5)
    with pytest.raises(ValueError, match="unknown reader weight mode"):
        targets.input_weights("h", mode="rms")


def test_reader_class_diagnostic_drops_exactly_the_tokens_massive_in_one_stream(monkeypatch):
    """``AQ_EXP_READER_WEIGHT_CLASS``: weight 0 for a token above ``factor * b`` in exactly one stream, 1 otherwise."""
    import pytest
    import torch

    from auto_quant.calibration.residual_targets import READER_CLASS_ENV, ResidualTargets, reader_class_factor

    torch.manual_seed(0)
    reference = torch.randn(1, 6, 8)
    student = reference + 0.05 * torch.randn(1, 6, 8)
    big = 40.0
    reference[0, 0] *= big  # massive in both streams (the consistent sink)
    student[0, 0] *= big
    student[0, 2] *= big    # gained: massive in the quantized stream only
    reference[0, 4] *= big  # lost: massive in the reference stream only
    targets = object.__new__(ResidualTargets)
    targets.median_energy = {"h": 1.0}
    targets._role = "student"
    targets._now = {"h": student}
    targets.class_counts = {}
    targets._reference = lambda key, like: reference

    monkeypatch.delenv(READER_CLASS_ENV, raising=False)
    plain = targets.input_weights("h")
    gap = (reference - student).square().mean(dim=-1).reshape(-1)
    assert torch.allclose(plain, 1.0 / (1.0 + gap)) and not targets.class_counts

    monkeypatch.setenv(READER_CLASS_ENV, "100")
    assert reader_class_factor() == 100.0
    weights = targets.input_weights("h")
    assert weights.tolist() == [1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    assert targets.class_counts == {"h": [2, 6]}
    targets.input_weights("h")
    assert targets.class_counts == {"h": [4, 12]}

    for bad in ("1", "0.5", "x"):
        monkeypatch.setenv(READER_CLASS_ENV, bad)
        with pytest.raises(ValueError, match=READER_CLASS_ENV):
            reader_class_factor()


@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
def test_reader_class_diagnostic_in_the_rtn_driver(reference_mode, monkeypatch):
    """With the diagnostic, the paired reader statistics are those of the tokens whose class agrees in both streams."""
    from _dependency_models import linear_inputs, relative_error
    from _residual_models import residual_states
    from auto_quant.calibration.residual_targets import READER_CLASS_ENV
    from test_rtn_calibration_schedule import EXACT, _named_linears

    factor = 1.2  # just above the median: the toy streams disagree about the class of some tokens
    monkeypatch.setenv(READER_CLASS_ENV, str(factor))
    original, model, batches, record = _token_weight_run(
        "mismatch", reference_mode, monkeypatch, bits=3, reader_weight="mismatch",
    )
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    weights = {key: linear.weight.detach().double() for linear, key in _named_linears(original).items()}
    reference_states, student_states = residual_states(original, batches), residual_states(model, batches)
    readers = _reader_states(original)
    dropped = kept = 0
    for key, state in readers.items():
        stats = record.jobs[key]
        ref_energy = reference_states[key[0]][state].float().square().mean(dim=1).double()
        stu_energy = student_states[key[0]][state].float().square().mean(dim=1).double()
        threshold = factor * ref_energy.median()
        omega = ((ref_energy > threshold) == (stu_energy > threshold)).double()
        dropped += int((omega == 0).sum())
        kept += int((omega == 1).sum())
        D, X, W = student[key], teacher[key], weights[key]
        n = D.shape[0]
        assert relative_error(stats["H"], (2.0 / n) * (D * omega[:, None]).t() @ D) < EXACT, key
        assert relative_error(stats["dXXT"], (2.0 / n) * ((X - D) * omega[:, None]).t() @ D) < EXACT, key
        paired = (X - D) @ W.t()
        assert relative_error(stats["energy"], (2.0 / n) * (paired.square() * omega[:, None]).sum(0)) < EXACT, key
    assert dropped > 0 and kept > dropped, "the toy streams must disagree about some tokens, not about most"


def test_reader_class_diagnostic_needs_reader_weights(monkeypatch):
    """The diagnostic is refused when the reader weights it controls are off."""
    import pytest

    from auto_quant.calibration.residual_targets import READER_CLASS_ENV

    monkeypatch.setenv(READER_CLASS_ENV, "100")
    with pytest.raises(ValueError, match=READER_CLASS_ENV):
        _token_weight_run("mismatch", "stream", monkeypatch, kind="native-dense", bits=3)


@pytest.mark.parametrize("entry, inner", [("run_gptq_family", "_run_gptq_family"), ("run_rtn", "_run_rtn")])
def test_calibration_entry_points_run_without_autograd(monkeypatch, entry, inner):
    """Both drivers run with autograd off, whatever decorators the entry point carries.

    With it on, every block forward keeps its graph through the in-place writes
    into the activation bank (about 3 GiB per reference batch on an 8B model),
    while the results stay bit-identical: only this check sees it.
    """
    from types import SimpleNamespace

    from auto_quant.calibration import driver

    seen = {}

    def body(*_args, **_kwargs):
        seen["grad"] = torch.is_grad_enabled()
        return {}

    monkeypatch.setattr(driver, inner, body)
    config = SimpleNamespace(requant=SimpleNamespace(enabled=False))
    assert torch.is_grad_enabled()
    getattr(driver, entry)(SimpleNamespace(config=None), config, [])
    assert seen == {"grad": False}
    assert torch.is_grad_enabled()
