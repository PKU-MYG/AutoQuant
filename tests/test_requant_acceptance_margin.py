"""The acceptance margin of ReQuant's row solver, on rows small enough to check by hand.

A move is accepted when it changes the row loss ``L_i = (2/n) |(T - Q D)_i|^2`` by

    delta L_i  <  - min_gain_eps * max(L_i, 1e-12) / d

``min_gain_eps = 0`` removes the positive margin, not the refinement: every
strict decrease is accepted, ties and increases are rejected. The row used
here has ``d = 128`` inputs on a unit-scale W4 grid and two tokens. Only the
first input is active, with values ``(1, 0)``, and every code starts at 0, so
the output starts at ``(0, 0)`` and the best move (code 0 -> 1 on the first
input) makes it ``(1, 0)``:

==========  =========  ==========  ===============  =======  =======
target      loss       best move   0.2 cutoff       eps 0.2  eps 0
==========  =========  ==========  ===============  =======  =======
``(1, 26)``  677        -1          -1.0578125       reject   accept
``(.5, 0)``  0.25       0 (tie)     -0.000390625     reject   reject
``(1, 0)``   1          -1          -0.0015625       accept   accept
==========  =========  ==========  ===============  =======  =======

The targets ``T`` above are what the solve fits: by default Phase-2 compensates
``REQUANT_COMPENSATION`` (0.5) of the mismatch, ``T = W D + 0.5 (T_ref - W D)``
for the reference target ``T_ref`` its statistics are collected from. Each
problem is therefore given ``T_ref = W D + (T - W D) / 0.5``; every value
involved is a power-of-two fraction, so the table holds exactly.

Every decision is checked against the loss recomputed in float64 from the
weights as they are stored (BF16), for each way a solve can receive its
target (an explicit residual target, a paired reference input) and each solver
entry (one linear, shape-batched linears), and an explicit zero is followed
from the CLI and a saved config down to the kernel.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

import auto_quant.calibration.driver as driver
import auto_quant.kernels.requant as requant_kernel
from auto_quant.config import REQUANT_COMPENSATION, ReQuantHParams, resolve_requant_policy
from auto_quant.kernels.hessian import accumulate_hessian_, accumulate_target_
from auto_quant.kernels.requant import (
    ReQuantConfig,
    requant_from_config,
    requant_from_config_batched,
    solver_tally,
)

D_IN = 128
W0 = 0.25  # original weight on the active input: rounds to code 0, exact in every float type
TARGETS = {"margin": (1.0, 26.0), "tie": (0.5, 0.0), "clear": (1.0, 0.0)}
#: target -> (initial loss, loss change of the best move)
BY_HAND = {"margin": (677.0, -1.0), "tie": (0.25, 0.0), "clear": (1.0, -1.0)}
#: (target, min_gain_eps) -> accepted?
DECISION = {
    ("margin", 0.2): False, ("margin", 0.0): True,
    ("tie", 0.2): False, ("tie", 0.0): False,
    ("clear", 0.2): True, ("clear", 0.0): True,
}


def _features():
    D = torch.zeros(2, D_IN)
    D[0, 0] = 1.0
    return D


def _reference(T, W):
    """The reference target whose compensated target is ``T``: ``W D + (T - W D) / c``."""
    base = _features() @ W.t()
    return base + (T - base) / REQUANT_COMPENSATION


def _problem(names, form):
    """One output row per target name: ``(W, H, dXXT, cross, energy, T)``.

    ``T`` is the compensated target the solve fits; its statistics are collected
    from ``_reference(T, W)``. ``form="residual"``: that reference target is
    given explicitly (a residual-stream writer). ``form="paired"``: it is
    ``W X`` for reference inputs ``X`` chosen so that ``W X`` is the same
    target (only possible one row at a time, the rows share ``X``).
    """
    D = _features()
    T = torch.tensor([TARGETS[name] for name in names], dtype=torch.float32).t().contiguous()  # [tokens, rows]
    W = torch.zeros(len(names), D_IN)
    W[:, 0] = W0
    reference = _reference(T, W)
    assert torch.equal(D @ W.t() + REQUANT_COMPENSATION * (reference - D @ W.t()), T)  # exact
    H = torch.zeros(D_IN, D_IN)
    energy = torch.zeros(len(names))
    if form == "residual":
        cross = torch.zeros(len(names), D_IN)
        n = accumulate_target_(H, cross, energy, 0, D, reference, W)
        dXXT = None
    else:
        assert len(names) == 1
        X = torch.zeros(2, D_IN)
        X[:, 0] = reference[:, 0] / W0
        dXXT, cross = torch.zeros(D_IN, D_IN), None
        n = accumulate_hessian_(H, 0, D.unsqueeze(0), dXXT=dXXT, fp_inp=X.t(), row_energy=[(energy, W)])
    assert n == 2
    return W, H, dXXT, cross, energy, T


def _grid(rows):
    Q = torch.zeros(rows, D_IN)
    return Q, torch.zeros(rows, D_IN), torch.ones(rows, D_IN), torch.zeros(rows, D_IN)


def _row_loss(stored, T):
    """``(2/n) |(T - Q D)_i|^2`` per row in float64, from the stored weights."""
    out = _features().double() @ stored.double().t()  # [tokens, rows]
    return (2.0 / 2) * (T.double() - out).pow(2).sum(0)


def _config(eps):
    return ReQuantConfig(num_sweeps=4, num_candidates=2, lambda_anchor=0.0, min_gain_eps=eps, quiet=True,
                         strategy="parallel_greedy", threshold="exact")


def _check_row(name, eps, before, after, stored_row):
    loss, change = BY_HAND[name]
    assert float(before) == loss
    cutoff = -eps * max(loss, 1e-12) / D_IN
    accepted = DECISION[(name, eps)]
    assert accepted == (change < cutoff)  # the rule, evaluated by hand
    moved = stored_row.clone()
    moved[0] = 0.0
    assert not moved.any()  # inactive inputs cannot be scored: their codes stay
    if accepted:
        assert float(stored_row[0]) == 1.0 and float(after) == loss + change
    else:
        assert float(stored_row[0]) == 0.0 and float(after) == loss


def test_the_table_above_is_arithmetic():
    """The by-hand numbers, from the tensors: 677, -1 and the cutoff -1.0578125."""
    for name, (loss, change) in BY_HAND.items():
        T = torch.tensor([TARGETS[name]]).t()
        start, moved = torch.zeros(1, D_IN), torch.zeros(1, D_IN)
        moved[0, 0] = 1.0
        assert float(_row_loss(start, T)) == loss
        assert float(_row_loss(moved, T) - _row_loss(start, T)) == change
    assert -0.2 * 677.0 / D_IN == -1.0578125
    assert not (-1.0 < -1.0578125) and (-1.0 < 0.0)


@pytest.mark.parametrize("eps", [0.2, 0.0])
@pytest.mark.parametrize("name", sorted(TARGETS))
@pytest.mark.parametrize("form", ["residual", "paired"])
def test_one_row_decision(form, name, eps):
    W, H, dXXT, cross, energy, T = _problem([name], form)
    Q, codes, scale, zero = _grid(1)
    # The statistics, compensated, reproduce the loss of the start weights exactly.
    e = W - Q
    c = cross if cross is not None else W @ dXXT
    k = REQUANT_COMPENSATION
    assert float((e @ H * e).sum() + 2.0 * k * (e * c).sum() + k * k * energy.sum()) == BY_HAND[name][0]
    with solver_tally() as tally:
        refined, new_codes, _ = requant_from_config(
            W, Q.clone(), codes.clone(), scale, zero, H, dXXT, -8, 7, _config(eps),
            weight_dtype=torch.bfloat16, row_energy=energy, cross=cross,
        )
    stored = refined.to(torch.bfloat16)
    assert torch.equal(stored.float(), new_codes.float() * scale)  # stored weights are grid points
    _check_row(name, eps, _row_loss(Q, T)[0], _row_loss(stored, T)[0], stored[0].float())
    accepted = DECISION[(name, eps)]
    assert tally.moves == int(accepted) and tally.capped == 0 and tally.capped_rows == 0
    # ``steps`` counts the iterations that moved a row: the search ends at the first one that moves none.
    assert tally.steps == int(accepted)
    # The complete row loss is reported at either margin, although a zero margin never reads it.
    assert tally.loss_start == BY_HAND[name][0]
    assert tally.loss_end == BY_HAND[name][0] + (BY_HAND[name][1] if accepted else 0.0)


@pytest.mark.parametrize("eps", [0.2, 0.0])
def test_rows_of_one_solve_are_decided_independently(eps):
    """The three targets as three output rows of one residual solve: each row keeps its own cutoff."""
    names = sorted(TARGETS)
    W, H, dXXT, cross, energy, T = _problem(names, "residual")
    Q, codes, scale, zero = _grid(len(names))
    with solver_tally() as tally:
        refined, _, _ = requant_from_config(
            W, Q.clone(), codes.clone(), scale, zero, H, dXXT, -8, 7, _config(eps),
            weight_dtype=torch.bfloat16, row_energy=energy, cross=cross,
        )
    stored = refined.to(torch.bfloat16).float()
    before, after = _row_loss(Q, T), _row_loss(stored, T)
    for row, name in enumerate(names):
        _check_row(name, eps, before[row], after[row], stored[row])
    assert tally.moves == sum(DECISION[(name, eps)] for name in names)


@pytest.mark.parametrize("eps", [0.2, 0.0])
def test_shape_batched_solves_use_the_same_margin(eps):
    """Linears stacked on a batch dimension (the accelerated path) carry no margin of their own."""
    names = sorted(TARGETS)
    problems = [_problem([name], "paired") for name in names]
    W = torch.stack([p[0] for p in problems])
    H = torch.stack([p[1] for p in problems])
    dXXT = torch.stack([p[2] for p in problems])
    energy = torch.stack([p[4] for p in problems])
    Q, codes, scale, zero = (t.unsqueeze(0).repeat(len(names), 1, 1) for t in _grid(1))
    refined, _, _ = requant_from_config_batched(
        W, Q.clone(), codes.clone(), scale, zero, H, dXXT, -8, 7, _config(eps),
        weight_dtype=torch.bfloat16, row_energy=energy,
    )
    stored = refined.to(torch.bfloat16).float()
    for index, name in enumerate(names):
        T = problems[index][5]
        _check_row(name, eps, _row_loss(Q[index], T)[0], _row_loss(stored[index], T)[0], stored[index, 0])
        alone, _, _ = requant_from_config(
            problems[index][0], Q[index].clone(), codes[index].clone(), scale[index], zero[index],
            problems[index][1], problems[index][2], -8, 7, _config(eps),
            weight_dtype=torch.bfloat16, row_energy=problems[index][4],
        )
        assert torch.equal(alone.float(), refined[index].float())


def test_strict_descent_keeps_the_budget_and_stops_when_nothing_improves():
    """``min_gain_eps = 0``: the 4d step budget is unchanged and an optimal row costs one step."""
    torch.manual_seed(0)
    d, rows, tokens = 24, 6, 40
    D = torch.randn(tokens, d)
    W = torch.randn(rows, d) * 0.5
    T = D @ W.t() + 0.3 * torch.randn(tokens, rows)  # the compensated target the solve fits
    reference = D @ W.t() + (T - D @ W.t()) / REQUANT_COMPENSATION
    scale = torch.full((rows, d), 0.25)
    codes = torch.clamp(torch.round(W / scale), -8, 7)
    Q = codes * scale
    H, cross, energy = torch.zeros(d, d), torch.zeros(rows, d), torch.zeros(rows)
    accumulate_target_(H, cross, energy, 0, D, reference, W)

    def loss(weights):
        return (2.0 / tokens) * (T.double() - D.double() @ weights.double().t()).pow(2).sum(0)

    results = {}
    for eps in (0.2, 0.0):
        with solver_tally() as tally:
            refined, _, _ = requant_from_config(
                W, Q.clone(), codes.clone(), scale, torch.zeros_like(Q), H, None, -8, 7, _config(eps),
                weight_dtype=torch.float32, row_energy=energy, cross=cross,
            )
        results[eps] = (refined, tally)
        assert tally.steps <= 4 * d and tally.capped == 0
        assert bool((loss(refined) <= loss(Q)).all())
    strict, margin = results[0.0], results[0.2]
    assert strict[1].moves > margin[1].moves  # the margin does reject strict decreases here
    assert bool((loss(strict[0]) <= loss(margin[0]) + 1e-9).all())
    # Strict descent ends at a point no single move within the radius improves.
    final = strict[0].double()
    best = loss(final)
    for j in range(d):
        for step in (-2, -1, 1, 2):
            trial = final.clone()
            code = torch.round(trial[:, j] / 0.25) + step
            ok = (code >= -8) & (code <= 7)
            trial[:, j] = torch.where(ok, code * 0.25, trial[:, j])
            assert bool((loss(trial) >= best - 1e-9).all()), (j, step)
    # A second strict solve from there accepts nothing and ends at its first iteration.
    again_codes = torch.round(strict[0] / scale)
    with solver_tally() as tally:
        requant_from_config(
            W, strict[0].clone(), again_codes, scale, torch.zeros_like(Q), H, None, -8, 7, _config(0.0),
            weight_dtype=torch.float32, row_energy=energy, cross=cross,
        )
    assert tally.moves == 0 and tally.steps == 0


# -- an explicit zero from the CLI / a saved config down to the kernel ------------------------


def _seen_margins(run):
    """Every ``min_gain_eps`` the row solver is called with during ``run()``."""
    seen = []
    real = requant_kernel._parallel_greedy_rows

    def rows(*args, **kwargs):
        seen.append(float(args[10].min_gain_eps))
        return real(*args, **kwargs)

    with patch.object(requant_kernel, "_parallel_greedy_rows", rows):
        run()
    return seen


@pytest.mark.parametrize("eps", [0.0, 0.2, 0.05])
@pytest.mark.parametrize("algorithm", ["rtn", "gptq"])
def test_cli_and_saved_config_margin_reaches_the_row_solver(algorithm, eps, tmp_path):
    """``--requant-min-gain-eps 0`` is an explicit zero everywhere: no layer falls back to 0.2."""
    import test_requant_mismatch_policy as t
    from auto_quant.config import ExperimentConfig

    from _dependency_models import calibration_batches
    from _residual_models import build_native_model

    cli = t._load_cli()
    args = t._cli_args(
        cli, "--algorithm", algorithm, "--requant", "--requant-strategy", "parallel_greedy",
        "--requant-min-gain-eps", str(eps), "--bits", "4", "--no-clip-scale-search",
    )
    experiment = cli._experiment_from_args(args)
    assert experiment.quant.requant.min_gain_eps == eps
    path = tmp_path / "config.yaml"
    experiment.save(str(path))
    assert f"min_gain_eps: {eps}" in path.read_text()
    loaded = ExperimentConfig.load(str(path)).quant
    assert loaded.requant.min_gain_eps == eps
    for config in (cli._build_standalone_quant_config(args), loaded):
        policy = resolve_requant_policy(config)
        assert policy.min_gain_eps == eps and policy.summary()["min_gain_eps"] == eps
        assert f"min_gain_eps={eps:g}" in policy.describe()
        assert policy.exact_threshold  # the row constant is collected (and reported) at any margin

    config = cli._build_standalone_quant_config(args)
    model, batches = build_native_model(mlp="moe"), calibration_batches(steps=6)
    runner = driver.run_rtn if algorithm == "rtn" else driver.run_gptq_family
    seen = _seen_margins(lambda: runner(model, config, batches, device="cpu", seqlen=6))
    assert len(seen) >= 8 and set(seen) == {eps}


def test_margin_is_part_of_the_checkpoint_identity():
    """Runs that differ only in the margin cannot resume each other's checkpoints."""
    import test_requant_mismatch_policy as t

    def identity(eps):
        config = t._toy_config("rtn", min_gain_eps=eps, strategy="parallel_greedy")
        return driver._requant_objective_identity(config)

    control, strict = identity(0.2), identity(0.0)
    assert control["min_gain_eps"] == 0.2 and strict["min_gain_eps"] == 0.0
    assert control != strict
    assert {key for key in control if control[key] != strict[key]} == {"min_gain_eps"}
    assert control["threshold"] == strict["threshold"] == "exact"
    gptq = driver._requant_objective_identity(t._toy_config("gptq", strategy="parallel_greedy"))
    former = driver._requant_objective_identity(t._toy_config("gptq", strategy="parallel_greedy", reference_scope="paired"))
    assert "residual_writer:residual_sum" in control["targets"] and gptq["targets"] == control["targets"]
    assert "residual_writer:paired_output" in former["targets"]  # what the GPTQ family did by default before
    assert ReQuantHParams().min_gain_eps == 0.2  # the production default
