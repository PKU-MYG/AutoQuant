"""By default Phase-2 compensates ``REQUANT_COMPENSATION`` (0.5) of the mismatch.

For student inputs ``D``, original weight ``W`` and a solve's reference target
``T`` (the paired output ``W X`` inside a branch, the reference residual sum at a
residual writer), a paired solve fits ``T_c = W D + 0.5 (T - W D)``: the cross
statistic enters scaled by 0.5 and the exact rule's row constant by 0.25.
Checked against the loss recomputed from the samples for both statistic forms,
both strategies, single and batched solves and both margins; the coefficient is
applied exactly once on every path; H-only solves (routed experts,
``mismatch=none``) do not read it; the beta-study research patch's variable is
refused; run records and resume identities carry the coefficient.
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import test_requant_mismatch_policy as t
from auto_quant.calibration import driver
from auto_quant.config import REMOVED_REQUANT_OPTIONS, REQUANT_COMPENSATION, ReQuantHParams, resolve_requant_policy
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.kernels import requant as kernel
from auto_quant.kernels.hessian import accumulate_hessian_, accumulate_target_
from auto_quant.modeling.resume_checkpoints import identity_changes

STRATEGIES = ("parallel_greedy", "cyclic")


def _problem(form, seed=0, d=20, rows=5, tokens=64):
    """Statistics of one linear as the drivers collect them (``form``: ``paired`` or ``residual``)."""
    g = torch.Generator().manual_seed(seed)
    D = torch.randn(tokens, d, generator=g)
    W = torch.randn(rows, d, generator=g) * 0.5
    X = D + 0.3 * torch.randn(tokens, d, generator=g)
    skip = 0.2 * torch.randn(tokens, rows, generator=g)
    H = torch.zeros(d, d)
    energy = torch.zeros(rows)
    if form == "residual":
        T = X @ W.t() + skip  # the reference residual sum minus the quantized stream's own skip
        cross, dXXT = torch.zeros(rows, d), None
        accumulate_target_(H, cross, energy, 0, D, T, W)
    else:
        T = X @ W.t()
        cross, dXXT = None, torch.zeros(d, d)
        accumulate_hessian_(H, 0, D.unsqueeze(0), dXXT=dXXT, fp_inp=X.t(), row_energy=[(energy, W)])
    scale = torch.full_like(W, 0.25)
    codes = torch.clamp(torch.round(W / scale), -8, 7)
    return SimpleNamespace(D=D, W=W, T=T, H=H, dXXT=dXXT, cross=cross, energy=energy,
                           scale=scale, codes=codes, Q=codes * scale)


def _direct(p, Q, compensation=REQUANT_COMPENSATION):
    """``(2/n) |T_c - Q D|^2`` per row in float64 from the samples, ``T_c = W D + c (T - W D)``."""
    D, W, T, Q = (x.double() for x in (p.D, p.W, p.T, Q))
    base = D @ W.t()
    return (2.0 / D.shape[0]) * (base + compensation * (T - base) - D @ Q.t()).pow(2).sum(0)


def _cfg(strategy, eps):
    return kernel.ReQuantConfig(num_sweeps=4, num_candidates=2, lambda_anchor=0.0, min_gain_eps=eps, quiet=True,
                                strategy=strategy, threshold="exact")


def _solve(p, strategy, eps, *, dXXT="as collected", cross="as collected", energy="as collected"):
    dXXT = p.dXXT if dXXT == "as collected" else dXXT
    cross = p.cross if cross == "as collected" else cross
    energy = p.energy if energy == "as collected" else energy
    with kernel.solver_tally() as tally:
        Q, W_int, moves = kernel.requant_from_config(
            p.W, p.Q.clone(), p.codes.clone(), p.scale, torch.zeros_like(p.Q), p.H, dXXT, -8, 7, _cfg(strategy, eps),
            weight_dtype=torch.float32, row_energy=energy, cross=cross)
    return Q, W_int, moves, tally


def _scaled(x, factor):
    return None if x is None else x * factor


def test_one_default_and_no_beta_option():
    assert REQUANT_COMPENSATION == 0.5
    assert kernel.REQUANT_COMPENSATION is REQUANT_COMPENSATION  # one definition, read by the solves
    assert kernel.phase2_compensation() == REQUANT_COMPENSATION
    assert ReQuantHParams().compensation == REQUANT_COMPENSATION
    assert resolve_requant_policy(t._toy_config("rtn")).compensation == REQUANT_COMPENSATION
    names = {f.name for f in dataclasses.fields(ReQuantHParams)}
    assert "compensation" in names and not names & {"beta", "requant_compensation"}
    with pytest.raises(TypeError, match="beta"):
        ReQuantHParams(beta=0.5)
    # Every spelling that still reaches the configuration is refused with what replaced it.
    config = SimpleNamespace(algorithm="gptq", use_requant=True, a_bits=16,
                             requant=SimpleNamespace(num_sweeps=2, mismatch="paired", beta=0.5))
    with pytest.raises(AutoQuantConfigurationError, match="requant.beta was removed") as error:
        resolve_requant_policy(config)
    for text in (str(error.value), REMOVED_REQUANT_OPTIONS["beta"]):
        assert "0.5 of the mismatch by default" in text and "requant.compensation" in text


@pytest.mark.parametrize("eps", [0.2, 0.0])
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("form", ["paired", "residual"])
def test_single_solves_descend_the_compensated_sample_loss(form, strategy, eps):
    p = _problem(form)
    refined, _, moves, tally = _solve(p, strategy, eps)
    start, end = _direct(p, p.Q), _direct(p, refined)
    assert moves > 0 and bool((end <= start + 1e-9).all())
    # requant_objective is the objective the solves descend, from the statistics as collected.
    for Q, direct in ((p.Q, start), (refined, end)):
        objective = kernel.requant_objective(p.W, Q, p.H, p.dXXT, cross=p.cross, row_energy=p.energy)
        assert torch.allclose(objective, direct, rtol=2e-5, atol=1e-9)
    if strategy == "parallel_greedy":  # the greedy solves report their tracked loss
        assert float(start.sum()) == pytest.approx(tally.loss_start, rel=2e-5)
        assert float(end.sum()) == pytest.approx(tally.loss_end, rel=2e-5)
    # Not the full-target loss: the full and the compensated targets disagree here.
    assert not torch.allclose(_direct(p, refined, 1.0), end, rtol=1e-3)


@pytest.mark.parametrize("eps", [0.2, 0.0])
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_batched_solves_equal_the_single_solves(strategy, eps):
    problems = [_problem("paired", seed=s) for s in range(3)]
    singles = [_solve(p, strategy, eps) for p in problems]
    stack = lambda name: torch.stack([getattr(p, name) for p in problems])  # noqa: E731
    with kernel.solver_tally() as tally:
        Q, W_int, moves = kernel.requant_from_config_batched(
            stack("W").clone(), stack("Q").clone(), stack("codes").clone(), stack("scale"), torch.zeros_like(stack("Q")),
            stack("H"), stack("dXXT"), -8, 7, _cfg(strategy, eps), weight_dtype=torch.float32,
            row_energy=stack("energy"))
    for b, (p, (q, w_int, m, single)) in enumerate(zip(problems, singles)):
        assert torch.equal(Q[b], q) and torch.equal(W_int[b], w_int) and int(moves[b]) == m
        end = _direct(p, Q[b])
        assert bool((end <= _direct(p, p.Q) + 1e-9).all())
    if strategy == "parallel_greedy":
        expected = sum(float(_direct(p, Q[b]).sum()) for b, p in enumerate(problems))
        assert tally.loss_end == pytest.approx(expected, rel=2e-5)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("form", ["paired", "residual"])
def test_the_coefficient_enters_exactly_once(form, strategy, monkeypatch):
    """A solve at 0.5 equals a solve at 1.0 fed statistics scaled by hand (0.5, row constant 0.25), bit for bit."""
    p = _problem(form, seed=5)
    reference = _solve(p, strategy, 0.2)
    monkeypatch.setattr(kernel, "REQUANT_COMPENSATION", 1.0)
    by_hand = _solve(p, strategy, 0.2, dXXT=_scaled(p.dXXT, 0.5), cross=_scaled(p.cross, 0.5),
                     energy=_scaled(p.energy, 0.25))
    assert torch.equal(reference[0], by_hand[0]) and reference[2] == by_hand[2]
    # The statistics themselves are never modified by a solve.
    fresh = _problem(form, seed=5)
    for name in ("H", "dXXT", "cross", "energy"):
        a, b = getattr(p, name), getattr(fresh, name)
        assert (a is None and b is None) or torch.equal(a, b)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_batched_coefficient_enters_exactly_once(strategy, monkeypatch):
    problems = [_problem("paired", seed=s) for s in (7, 8)]
    stack = lambda name, f=1.0: torch.stack([getattr(p, name) for p in problems]) * f  # noqa: E731

    def solve():
        return kernel.requant_from_config_batched(
            stack("W"), stack("Q"), stack("codes"), stack("scale"), torch.zeros_like(stack("Q")), stack("H"),
            stack("dXXT", factors["dXXT"]), -8, 7, _cfg(strategy, 0.2), weight_dtype=torch.float32,
            row_energy=stack("energy", factors["energy"]))

    factors = {"dXXT": 1.0, "energy": 1.0}
    reference = solve()
    monkeypatch.setattr(kernel, "REQUANT_COMPENSATION", 1.0)
    factors = {"dXXT": 0.5, "energy": 0.25}
    by_hand = solve()
    assert torch.equal(reference[0], by_hand[0]) and torch.equal(reference[2], by_hand[2])


def test_statistic_helpers_scale_once_and_leave_their_inputs_alone():
    p = _problem("residual", seed=2)
    q = _problem("paired", seed=2)
    cross = p.cross.clone()
    out = kernel._cross_statistic(p.W, None, p.cross)
    assert torch.equal(out, cross * 0.5) and torch.equal(p.cross, cross)
    both = kernel._cross_statistic(q.W, q.dXXT, p.cross)
    assert torch.equal(both, (q.W @ q.dXXT + cross) * 0.5)
    energy = p.energy.clone()
    like = torch.zeros_like(energy)
    constant = kernel._row_loss_constant(_cfg("parallel_greedy", 0.2), p.energy, True, like)
    assert torch.equal(constant, energy * 0.25) and torch.equal(p.energy, energy)
    assert kernel._cross_statistic(p.W, None, None) is None


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_h_only_solves_do_not_read_the_coefficient(strategy, monkeypatch):
    """Routed experts and ``mismatch=none`` (no dXXT, no cross): the same codes at any coefficient."""
    p = _problem("paired", seed=4)
    reference = _solve(p, strategy, 0.2, dXXT=None, cross=None, energy=None)
    monkeypatch.setattr(kernel, "REQUANT_COMPENSATION", 1.0)
    assert torch.equal(_solve(p, strategy, 0.2, dXXT=None, cross=None, energy=None)[0], reference[0])
    monkeypatch.setenv(kernel.RESEARCH_BETA_ENV, "0.5")  # nothing to scale: not refused either
    assert torch.equal(_solve(p, strategy, 0.2, dXXT=None, cross=None, energy=None)[0], reference[0])
    D, W, Q = (x.double() for x in (p.D, p.W, reference[0]))
    expected = (2.0 / D.shape[0]) * (D @ W.t() - D @ Q.t()).pow(2).sum(0)
    assert torch.allclose(kernel.requant_objective(p.W, reference[0], p.H), expected, rtol=2e-5)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("form", ["paired", "residual"])
def test_the_research_patch_variable_is_refused(form, strategy, monkeypatch):
    """Its coefficient would scale the compensated statistics a second time."""
    p = _problem(form)
    monkeypatch.setenv(kernel.RESEARCH_BETA_ENV, "0.5")
    with pytest.raises(RuntimeError, match="second time"):
        _solve(p, strategy, 0.2)
    with pytest.raises(RuntimeError, match=kernel.RESEARCH_BETA_ENV):
        kernel.requant_objective(p.W, p.Q, p.H, p.dXXT, cross=p.cross)
    with pytest.raises(RuntimeError, match="second time"):
        kernel._row_loss_constant(_cfg(strategy, 0.2), p.energy, True, torch.zeros_like(p.energy))


def test_batched_solves_refuse_the_research_patch_variable(monkeypatch):
    p = _problem("paired")
    monkeypatch.setenv(kernel.RESEARCH_BETA_ENV, "1")
    for strategy in STRATEGIES:
        with pytest.raises(RuntimeError, match="second time"):
            kernel.requant_from_config_batched(
                p.W[None].clone(), p.Q[None].clone(), p.codes[None].clone(), p.scale[None], torch.zeros_like(p.Q)[None],
                p.H[None], p.dXXT[None], -8, 7, _cfg(strategy, 0.2), weight_dtype=torch.float32,
                row_energy=p.energy[None])


@pytest.mark.parametrize("algorithm", ("rtn", "gptq", "gptaq"))
def test_run_records_and_identities_carry_the_compensation(algorithm):
    paired, h_only = t._toy_config(algorithm), t._toy_config(algorithm, mismatch="none")
    summary = resolve_requant_policy(paired).summary()
    assert summary["compensation"] == REQUANT_COMPENSATION and summary["mismatch"] == "paired"
    assert resolve_requant_policy(h_only).summary()["compensation"] is None
    assert "compensation=0.5 (default)" in resolve_requant_policy(paired).describe()
    assert "compensation" not in resolve_requant_policy(h_only).describe()
    identity = driver._requant_objective_identity(paired)
    assert identity["compensation"] == REQUANT_COMPENSATION
    assert "compensation=0.5" in driver._describe_objective(identity)
    # Recorded only where it enters: an H-only identity is what it was.
    assert "compensation" not in driver._requant_objective_identity(h_only)
    if algorithm == "gptaq":
        assert summary["alpha"] == 0.25  # GPTAQ's Phase-1 alpha is unchanged
    assert summary["min_gain_eps"] == 0.2


def _run_identity(mismatch):
    model = SimpleNamespace(config=SimpleNamespace(_name_or_path="m", _commit_hash=""))
    config = t._toy_config("gptq", mismatch=mismatch)
    with patch.object(driver, "model_semantics", lambda _model: {}):
        return driver._checkpoint_run_identity(model, config, None, 4, 1, dtype=torch.float32)


def _as_coefficient_free(identity):
    """The same identity as the coefficient-free release (v7) wrote it."""
    saved = dict(identity, version=7)
    saved["requant_objective"] = {k: v for k, v in identity["requant_objective"].items() if k != "compensation"}
    return saved


def test_coefficient_free_checkpoints_that_refined_paired_linears_are_not_resumed():
    current = _run_identity("paired")
    assert current["version"] == driver._RUN_IDENTITY_VERSION == 8
    saved = _as_coefficient_free(current)
    problem = driver._full_compensation_resume_problem(saved, current)
    assert problem and "run identity v7" in problem and "0.5" in problem
    assert "requant_objective" in identity_changes(saved, current)
    hint = driver._identity_hint(saved, current, identity_changes(saved, current))
    assert "compensation=1 (full reference targets)" in hint and "compensation=0.5" in hint
    assert driver._full_compensation_resume_problem(current, current) is None
    # Older identities keep their own refusal.
    older = dict(saved, version=6)
    assert driver._full_compensation_resume_problem(older, current) is None
    assert "requant.beta" in driver._pre_coefficient_free_resume_problem(older, current)


def test_coefficient_free_checkpoints_that_never_read_the_reference_still_resume():
    current = _run_identity("none")
    saved = dict(current, version=7)  # an H-only objective identity is unchanged
    assert driver._full_compensation_resume_problem(saved, current) is None
    assert identity_changes(saved, current) == []


def test_a_resume_from_a_coefficient_free_paired_checkpoint_is_refused(tmp_path):
    current = _run_identity("paired")
    disk_ctx = SimpleNamespace(manifest_path=tmp_path / "manifest.json")
    with patch.object(driver, "_saved_run_identity", lambda _ctx: _as_coefficient_free(current)):
        with pytest.raises(RuntimeError, match="coefficient-free release"):
            driver._reconcile_resume_identity(disk_ctx, current)
    with patch.object(driver, "_saved_run_identity", lambda _ctx: dict(current)):
        assert driver._reconcile_resume_identity(disk_ctx, current) == current  # written by this release
