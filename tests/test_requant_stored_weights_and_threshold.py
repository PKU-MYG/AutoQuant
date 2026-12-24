"""ReQuant on stored weights, and what the relative margin is relative to.

Convention (``n`` aligned tokens, ``w`` one original weight row, ``q`` its
decoded codes, ``X`` full-precision inputs, ``U`` quantized-stream inputs)::

    H = (2/n) U U^T                  C = (2/n) (X - U) U^T
    L(q) = (2/n) |w U + c w (X - U) - q U|^2 = S(q) + K     (paired: the solve is given C)
    S(q) = e H e^T + 2 c e (w C)^T,  e = w - q
    K    = c^2 (2/n) |w (X - U)|^2 = c^2 row_energy        (independent of q)
    dL   = d^2 H[j, j] - 2 d G[j]     for q[j] <- q[j] + d,  G = e H + c w C

``c = REQUANT_COMPENSATION`` (0.5) is fixed; the statistics and ``row_energy``
are passed as collected and the solve applies ``c`` and ``c^2``. Without ``C``
the solve is H-only: the target is ``w U``, ``L = S = e H e^T`` and ``K = 0``.

1. Stored weights. A float32 solve of a bfloat16 / float16 linear has to score
   the move that is written: ``d = stored(z_new) - stored(z_old)`` with
   ``stored(z) = ((z - zero) * scale).to(weight_dtype)``, not ``k * scale``.
2. Threshold. A move is accepted when ``dL < -min_gain_eps * loss / in``.
   ``surrogate`` (historical, the kernel's default): ``loss = max(S, 1e-12)``;
   ``exact`` (the configuration's default): ``loss = max(S + K, 1e-12)``, the
   complete ``L``.

Every loss asserted here is recomputed from the samples in float64.
"""
from __future__ import annotations

import copy
import functools
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp
import torch.nn as nn

import test_requant_mismatch_policy as t
from auto_quant import RTNConfig
from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.calibration import driver
from auto_quant.config import (
    REQUANT_COMPENSATION,
    AutoQuantConfigurationError,
    ExperimentConfig,
    ReQuantHParams,
    resolve_requant_policy,
)
from auto_quant.kernels import hessian as hessian_kernel
from auto_quant.kernels import requant as kernel
from auto_quant.kernels.hessian import accumulate_hessian_
from auto_quant.kernels.quant_primitives import WeightQuantizer
from auto_quant.kernels.requant import (
    GPTQReQuant,
    ReQuantConfig,
    _StoredMoves,
    requant_from_config,
    requant_from_config_batched,
    requant_layer,
    requant_objective,
    stored_weight_dtype,
)

STRATEGIES = ("cyclic", "parallel_greedy")
LOW = (torch.bfloat16, torch.float16)
CPU = torch.device("cpu")


def _stored(x, dtype):
    return x.to(dtype).to(x.dtype)


def _loss(W, Q, X, U, paired=True):
    """``L`` per output row from the samples, float64: target ``(U + c (X - U)) W^T`` (``W U`` H-only)."""
    W, Q, X, U = (v.double() for v in (W, Q, X, U))
    target = U + REQUANT_COMPENSATION * (X - U) if paired else U
    return 2.0 * ((target @ W.T - U @ Q.T) ** 2).mean(dim=0)


def _stats(X, U, dtype=torch.float32):
    n = U.shape[0]
    X, U = X.double(), U.double()
    return ((2.0 / n) * U.T @ U).to(dtype), ((2.0 / n) * (X - U).T @ U).to(dtype)


def _energy(W, X, U):
    """``(2/n) sum_t [W (X_t - U_t)]^2`` per output row, float64: the row energy as collected.

    The row constant of the compensated loss is ``REQUANT_COMPENSATION ** 2`` times this.
    """
    return 2.0 * (((X.double() - U.double()) @ W.double().T) ** 2).mean(dim=0)


def _problem(dtype, *, out=5, d=12, tokens=64, seed=0, mismatch=0.2, bits=4, gap=1.0):
    """A linear stored in ``dtype`` with its symmetric per-row RTN grid, in float32.

    ``gap`` keeps the quantized-stream inputs ``U`` and moves the reference
    inputs to ``U + gap (X - U)``: a smaller gap between the two streams of
    the same draw (``gap=0.25``: most candidate moves are marginal).
    """
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(out, d, generator=g).to(dtype).float()  # the teacher as the module holds it
    X = torch.randn(tokens, d, generator=g)
    U = X + mismatch * torch.randn(tokens, d, generator=g)
    X = U + gap * (X - U) if gap != 1.0 else X
    maxq = 2 ** (bits - 1) - 1
    scale = (W.abs().amax(dim=1, keepdim=True) / maxq).expand_as(W).contiguous()
    zero = torch.zeros_like(W)
    codes = torch.clamp(torch.round(W / scale), -(maxq + 1), maxq)
    return SimpleNamespace(W=W, X=X, U=U, scale=scale, zero=zero, codes=codes, lo=-(maxq + 1), hi=maxq)


def _solve(p, dtype, strategy, paired, eps, *, threshold="surrogate", solve_dtype=torch.float32, batched=0,
           sweeps=4, radius=2, anchor=0.0):
    """Kernel solve of ``p``; ``paired=False`` withholds ``C`` (H-only), the row energy is always offered."""
    H, C = _stats(p.X, p.U, solve_dtype)
    if not paired:
        C = None
    energy = _energy(p.W, p.X, p.U).to(solve_dtype)
    start = ((p.codes - p.zero) * p.scale).to(solve_dtype)
    cfg = ReQuantConfig(num_sweeps=sweeps, num_candidates=radius, min_gain_eps=eps,
                        strategy=strategy, threshold=threshold, lambda_anchor=anchor, quiet=True)
    args = [v.to(solve_dtype).clone() for v in (p.W, start, p.codes, p.scale, p.zero)]
    if batched:
        stack = [torch.stack([v] * batched) for v in args]
        Q, Z, n = requant_from_config_batched(
            *stack, torch.stack([H] * batched), torch.stack([C] * batched) if paired else None, p.lo, p.hi, cfg,
            weight_dtype=dtype, row_energy=torch.stack([energy] * batched),
        )
        assert all(torch.equal(Q[b], Q[0]) and torch.equal(Z[b], Z[0]) for b in range(batched))
        return Q[0], Z[0], int(n[0])
    Q, Z, n = requant_from_config(*args, H, C, p.lo, p.hi, cfg, weight_dtype=dtype, row_energy=energy)
    return Q, Z, int(n)


# -- 1. stored weights ------------------------------------------------------------------


def test_only_a_dtype_coarser_than_the_solve_is_emulated():
    f32 = torch.float32
    assert stored_weight_dtype(torch.bfloat16, f32) is torch.bfloat16
    assert stored_weight_dtype(torch.float16, f32) is torch.float16
    assert stored_weight_dtype(torch.float32, f32) is None
    assert stored_weight_dtype(torch.float64, f32) is None
    assert stored_weight_dtype(None, f32) is None
    assert stored_weight_dtype(torch.int8, f32) is None
    assert stored_weight_dtype(torch.float32, torch.float64) is torch.float32  # a cast is a cast


def test_the_reported_bfloat16_move_raises_the_stored_loss():
    """The defect: 0.5703125 -> 5/7 is scored as a gain, but bfloat16 stores 0.71484375."""
    assert float(torch.tensor(5 / 7).to(torch.bfloat16)) == 0.71484375
    ideal, actual = 1.0 / 7.0, 0.71484375 - 0.5703125
    assert actual == 0.14453125 and abs(actual - ideal) > 1e-3  # 1.2% of a step


@pytest.mark.parametrize("dtype", LOW, ids=str)
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("eps", (0.0, 0.2))
@pytest.mark.parametrize("paired", (False, True))
def test_low_precision_solve_returns_stored_weights_and_never_raises_their_loss(dtype, strategy, eps, paired):
    for seed in range(4):
        p = _problem(dtype, seed=seed)
        Q, Z, moved = _solve(p, dtype, strategy, paired, eps)
        start = _stored((p.codes - p.zero) * p.scale, dtype)
        # What is returned is what the module will hold, and it decodes the returned codes.
        assert torch.equal(Q, _stored(Q, dtype))
        assert torch.equal(Q, _stored((Z - p.zero) * p.scale, dtype))
        assert int((Z != p.codes).sum()) > 0 or moved == 0
        before, after = _loss(p.W, start, p.X, p.U, paired), _loss(p.W, Q, p.X, p.U, paired)
        # Internal (ideal-grid) loss and stored loss are reported apart; only the latter is deployed.
        assert bool((after <= before * (1 + 1e-5) + 1e-9).all()), (before, after)
        assert bool((Z >= p.lo).all() and (Z <= p.hi).all())


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_ideal_step_scoring_would_have_raised_a_stored_row_loss(strategy):
    """Control on random bfloat16 linears: the legacy arithmetic followed by the cast raises some row.

    (float16 is eight times finer: random draws rarely show it, the
    constructed case below does.) The two streams are close (``gap=0.25``):
    many moves are then marginal, which is where the cast decides the sign
    of a gain.
    """
    dtype, worse = torch.bfloat16, 0
    for seed in range(40):
        p = _problem(dtype, seed=seed, mismatch=0.05, gap=0.25)
        start = _stored((p.codes - p.zero) * p.scale, dtype)
        Q, _, _ = _solve(p, None, strategy, True, 0.0)  # ideal grid, cast afterwards
        legacy = _loss(p.W, _stored(Q, dtype), p.X, p.U)
        fixed = _loss(p.W, _solve(p, dtype, strategy, True, 0.0)[0], p.X, p.U)
        base = _loss(p.W, start, p.X, p.U)
        worse += int((legacy > base * (1 + 1e-5)).sum())
        assert bool((fixed <= base * (1 + 1e-5) + 1e-9).all())
    assert worse > 0  # the fixture is able to show the defect


@pytest.mark.parametrize("dtype", LOW, ids=str)
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("batched", (False, True))
def test_a_constructed_rounding_case_is_rejected_on_stored_weights(dtype, strategy, batched):
    """One weight, one input, ``L(q) = 2 (w - q)^2``, grid step ``1/7``.

    Pick a code whose upper neighbour is stored farther away than one step
    (``Q1' - Q0 > s``) and a target between ``Q0 + s/2`` and ``(Q0 + Q1')/2``:
    the ideal step looks like a gain, the stored move is a loss.
    """
    s = torch.tensor(1.0 / 7.0)
    for z in range(-7, 7):
        q0, q1 = _stored(z * s, dtype), _stored((z + 1) * s, dtype)
        if float(q1 - q0) > float(s) * (1 + 1e-5):
            break
    else:
        pytest.fail("no code with an over-long stored step")
    w = q0 + s / 2 + (q1 - q0 - s) / 4
    assert float(q0 + s / 2) < float(w) < float((q0 + q1) / 2)

    def loss(q):
        return 2.0 * (float(w) - float(q)) ** 2

    assert loss(q1) > loss(q0)  # the stored move raises the loss ...
    assert loss(q0 + s) < loss(q0)  # ... the ideal one would lower it

    def solve(weight_dtype):
        args = [v.view(1, 1).clone() for v in (w, q0, torch.tensor(float(z)), s, torch.tensor(0.0))]
        H = torch.full((1, 1), 2.0)
        cfg = ReQuantConfig(num_sweeps=4, num_candidates=2, min_gain_eps=0.0, strategy=strategy, quiet=True)
        if batched:
            Q, Z, _ = requant_from_config_batched(*[torch.stack([v, v]) for v in args], torch.stack([H, H]), None,
                                                  -8, 7, cfg, weight_dtype=weight_dtype)
            return Q[0], Z[0]
        Q, Z, _ = requant_from_config(*args, H, None, -8, 7, cfg, weight_dtype=weight_dtype)
        return Q, Z

    legacy_Q, legacy_Z = solve(None)
    assert float(legacy_Z) == z + 1 and loss(_stored(legacy_Q, dtype)) > loss(q0)  # internal gain, stored loss
    fixed_Q, fixed_Z = solve(dtype)
    assert float(fixed_Z) == z and float(fixed_Q) == float(q0)


def _reference_descent(p, eps, *, store, threshold, sweeps=4, radius=2, anchor=0.0):
    """Cyclic descent of the paired loss written from the definition, float64, losses from the samples.

    Per column and row: decode each legal step as it is stored, take the
    largest decrease of ``L`` (first of equal ones, order ``-R..-1, 1..R``),
    accept it when it beats ``eps * loss / d`` with ``loss = max(S, 1e-12)`` or
    ``max(S + K, 1e-12)``. With ``anchor`` the scored objective, and with it the
    tracked loss of both rules, gains ``anchor * |q - q_start|^2``.
    """
    W, X, U = p.W.double(), p.X.double(), p.U.double()
    scale, zero, Z = p.scale.double(), p.zero.double(), p.codes.double().clone()
    d = W.shape[1]

    def decode(z, j):
        q = (z - zero[:, j]) * scale[:, j]
        return q if store is None else q.to(torch.float32).to(store).double()

    Q = torch.stack([decode(Z[:, j], j) for j in range(d)], dim=1)
    Q_start = Q.clone()
    K = REQUANT_COMPENSATION ** 2 * _energy(W, X, U)  # the code-independent part of ``_loss``

    def scored(q):
        return _loss(W, q, X, U) + anchor * (q - Q_start).pow(2).sum(dim=1)

    for _ in range(sweeps):
        changed = False
        for j in range(d):
            base = scored(Q)
            tracked = base if threshold == "exact" else base - K
            margin = eps * tracked.clamp_min(1e-12) / d
            best = torch.full((W.shape[0],), float("inf"), dtype=torch.float64)
            pick = torch.zeros(W.shape[0], dtype=torch.float64)
            for k in [k for k in range(-radius, radius + 1) if k]:
                z = Z[:, j] + k
                trial = Q.clone()
                trial[:, j] = decode(z, j)
                gain = scored(trial) - base
                gain[(z < p.lo) | (z > p.hi)] = float("inf")
                better = gain < best
                best, pick = torch.where(better, gain, best), torch.where(better, torch.full_like(pick, k), pick)
            accept = best < -margin
            if bool(accept.any()):
                changed = True
                Z[accept, j] += pick[accept]
                Q[:, j] = torch.where(accept, decode(Z[:, j], j), Q[:, j])
        if not changed:
            break
    return Z


@pytest.mark.parametrize("dtype", (None,) + LOW, ids=str)
@pytest.mark.parametrize("threshold", ("surrogate", "exact"))
@pytest.mark.parametrize("eps", (0.0, 0.2))
def test_cyclic_kernel_follows_the_descent_defined_on_stored_weights(dtype, threshold, eps):
    """float64 kernel against the from-the-definition descent: same codes, ties aside."""
    for seed in range(3):
        p = _problem(dtype or torch.float32, seed=seed, out=3, d=6, tokens=24)
        want = _reference_descent(p, eps, store=dtype, threshold=threshold)
        _, got, _ = _solve(p, dtype, "cyclic", True, eps, threshold=threshold, solve_dtype=torch.float64)
        assert torch.equal(got, want), (seed, got - want)


@pytest.mark.parametrize("threshold", ("surrogate", "exact"))
@pytest.mark.parametrize("batched", (0, 2))
def test_anchor_belongs_to_the_scored_objective_and_to_the_margin_of_both_rules(threshold, batched):
    """``lambda |q - q_start|^2`` is scored and tracked; the complete loss stays nonnegative."""
    moved = 0
    for seed in range(3):
        p = _problem(torch.float32, seed=seed, out=3, d=6, tokens=24, mismatch=0.5, gap=0.25)
        want = _reference_descent(p, 0.2, store=None, threshold=threshold, anchor=0.05)
        _, got, _ = _solve(p, None, "cyclic", True, 0.2, threshold=threshold, solve_dtype=torch.float64,
                           anchor=0.05, batched=batched)
        assert torch.equal(got, want), (seed, got - want)
        free = _reference_descent(p, 0.2, store=None, threshold=threshold)
        moved += int((want != p.codes).sum())
        assert int((want != p.codes).sum()) <= int((free != p.codes).sum())
    assert moved  # the anchored descent still moves


@pytest.mark.parametrize("dtype", LOW, ids=str)
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("threshold", ("surrogate", "exact"))
def test_serial_and_batched_solves_agree_on_stored_weights(dtype, strategy, threshold):
    p = _problem(dtype, seed=7)
    serial = _solve(p, dtype, strategy, True, 0.2, threshold=threshold)
    batched = _solve(p, dtype, strategy, True, 0.2, threshold=threshold, batched=3)
    assert torch.equal(serial[0], batched[0]) and torch.equal(serial[1], batched[1]) and serial[2] == batched[2]


@pytest.mark.parametrize("dtype", LOW, ids=str)
def test_greedy_stored_search_equals_exhaustive_evaluation(dtype):
    """Every legal ``(column, step)`` scored with its decoded displacement; first minimum wins.

    Includes clipped rows, codes whose neighbours decode to the same stored
    value (zero displacement, zero gain) and exact ties.
    """
    g = torch.Generator().manual_seed(3)
    R, d, K = 6, 7, 2
    S = torch.rand(R, d, generator=g) * 0.2 + 0.01
    S[0] = 1e-6  # neighbouring codes collapse onto one stored value around 1.0
    Zero = torch.zeros(R, d)
    Z = torch.randint(-8, 8, (R, d), generator=g).float()
    Z[1] = 7.0   # clipped above
    Z[2] = -8.0  # clipped below
    Zero[0] = -1e6
    Q = _stored((Z - Zero) * S, dtype)
    G = torch.randn(R, d, generator=g)
    G[3] = 0.0   # every move of row 3 costs curvature only: no gain
    G[4] = G[4, 0]  # equal gradients ...
    S[4], Z[4] = 0.125, 0.0  # ... on an exactly representable grid: ties across columns
    Q[4] = 0.0
    curv = torch.ones(R, d)
    bounds = functools.partial(kernel._greedy_move_bounds, min_int=-8, max_int=7, K=K, dtype=torch.int8)
    gain, col, step = _StoredMoves(Q, Z, Zero, S, curv, bounds, K, dtype).best(G)
    for r in range(R):
        best = (float("inf"), 0, 0.0)
        for j in range(d):
            for k in (-2, -1, 1, 2):
                z = Z[r, j] + k
                if not -8 <= float(z) <= 7:
                    continue
                dq = float(_stored((z - Zero[r, j]) * S[r, j], dtype) - Q[r, j])
                value = float(torch.tensor(dq, dtype=torch.float32) * (
                    torch.tensor(dq, dtype=torch.float32) * curv[r, j] - 2.0 * G[r, j]))
                if value < best[0]:
                    best = (value, j, float(k))
        assert float(gain[r]) == pytest.approx(best[0], rel=1e-6, abs=1e-12), r
        if best[0] < 0:
            assert (int(col[r]), float(step[r])) == best[1:], r
    assert float(gain[0]) >= 0.0  # collapsed grid: no displacement, nothing to gain
    assert float(gain[3]) >= 0.0
    assert int(col[4]) == 0  # first of the tied columns


@pytest.mark.parametrize("dtype", LOW, ids=str)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_a_move_that_lowers_the_stored_loss_is_still_taken(dtype, strategy):
    """Positive control: stored-weight scoring does not freeze the solve."""
    p = _problem(dtype, seed=11)
    p.codes = torch.clamp(p.codes + 2.0, p.lo, p.hi)  # a start two steps off
    start = _stored((p.codes - p.zero) * p.scale, dtype)
    Q, Z, moved = _solve(p, dtype, strategy, True, 0.2)
    before, after = _loss(p.W, start, p.X, p.U), _loss(p.W, Q, p.X, p.U)
    assert moved > 0 and bool((after < 0.5 * before).all())


def test_float32_and_float64_weights_keep_the_uniform_step_arithmetic():
    """No emulation for a dtype the solve stores exactly: the legacy path, bit for bit."""
    p = _problem(torch.float32, seed=5)
    for strategy in STRATEGIES:
        for dtype in (torch.float32, torch.float64):
            a = _solve(p, dtype, strategy, True, 0.2)
            b = _solve(p, None, strategy, True, 0.2)
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


class _Bf16Block(nn.Module):
    """``second(h + first(h))``: the reviewer's full-rank bfloat16 counterexample.

    The case was reported at the removed coefficient 0.25 with
    ``first[1, 0] = 0.287109375``, which RTN rounds to zero: ``second`` then
    reads ``U = e_0`` for token 0 and its target was ``second[0] (U + 0.25 (X - U))``,
    0.25 * 0.287109375 above ``second[0, 0]``. ``first[1, 0]`` is that quarter
    here (exact in bfloat16, still rounded to zero), so the paired target
    ``second[0] X`` is the reported number and the move 4/7 -> 5/7 of
    ``second[0, 0]`` is as marginal as it was.
    """

    D = 16

    def __init__(self):
        super().__init__()
        self.first = nn.Linear(self.D, self.D, bias=False)
        self.second = nn.Linear(self.D, self.D, bias=False)
        with torch.no_grad():
            self.first.weight.zero_()
            self.first.weight[1, 0] = 0.25 * 0.287109375
            self.first.weight[1, 2] = 4.25
            self.second.weight.copy_(torch.eye(self.D))
            self.second.weight[0, 0] = 0.5703125
            self.second.weight[0, 1] = 1.0

    def forward(self, h, **kwargs):
        return self.second(h + self.first(h))


class _Bf16Model(nn.Module):
    def __init__(self):
        super().__init__()
        D = _Bf16Block.D
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding.from_pretrained(torch.eye(D))
        self.model.layers = nn.ModuleList([_Bf16Block()])
        self.lm_head = nn.Linear(D, D, bias=False)
        self.config = SimpleNamespace(hidden_size=D, num_attention_heads=1, use_cache=False)

    def forward(self, input_ids, **kwargs):
        return self.lm_head(self.model.layers[0](self.model.embed_tokens(input_ids)))


def _bf16_run(dtype, strategy, eps=0.2):
    torch.manual_seed(0)
    model = _Bf16Model().to(dtype).eval()
    config = RTNConfig(
        bits=4, sym=True, group_size=-1, clip_scale_search=False, a_bits=16, use_requant=strategy is not None,
        rotation=RotationConfig(enabled=False),
        requant=ReQuantHParams(num_sweeps=4, num_candidates=2, mismatch="paired", min_gain_eps=eps,
                               strategy=strategy or "cyclic"),
    )
    driver.run_rtn(model, config, [torch.arange(_Bf16Block.D)[None]], device="cpu", seqlen=_Bf16Block.D)
    return model.model.layers[0]


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16, torch.float32), ids=str)
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("eps", (0.0, 0.2))
def test_rtn_driver_never_raises_the_stored_row_loss_of_the_full_rank_counterexample(dtype, strategy, eps):
    """Through ``run_rtn``: the weights written to a low-precision module, losses from the samples."""
    D = _Bf16Block.D
    teacher = _Bf16Block()
    # Token ``t`` is the one-hot ``e_t``: ``second`` reads ``e_t + first[:, t]`` (rows are tokens).
    X = (torch.eye(D, dtype=torch.float64) + teacher.first.weight.detach().double()).T
    start, final = _bf16_run(dtype, None), _bf16_run(dtype, strategy, eps)
    # RTN + ReQuant collects ``second``'s statistics after ``first`` was refined and written
    # back, so ``second`` is refined against the inputs produced by the final weights of ``first``.
    U = (torch.eye(D, dtype=torch.float64) + final.first.weight.detach().double()).T
    assert int(torch.linalg.matrix_rank(U)) == D  # every direction is observed
    W = teacher.second.weight.detach()
    before = _loss(W, start.second.weight.detach(), X, U)
    after = _loss(W, final.second.weight.detach(), X, U)
    assert bool((after <= before * (1 + 1e-6) + 1e-12).all()), (before - after).min()
    assert final.second.weight.dtype == dtype


def test_rtn_driver_keeps_the_reported_bfloat16_weight():
    """Before the fix both strategies moved 0.5703125 to 0.71484375 (+2.74% row loss)."""
    teacher = _Bf16Block().to(torch.bfloat16)
    assert float(teacher.first.weight.detach()[1, 0]) == 0.25 * 0.287109375  # stored exactly
    for strategy in STRATEGIES:
        final = _bf16_run(torch.bfloat16, strategy)
        assert float(final.first.weight.detach()[1, 0]) == 0.0  # the mismatch: RTN drops it
        assert float(final.second.weight.detach()[0, 0]) == 0.5703125


@pytest.mark.parametrize("dtype", LOW, ids=str)
@pytest.mark.parametrize("phase1", ("gptq", "gptaq"))
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("deferred", (False, True))
def test_gptq_family_wrapper_refines_the_weights_it_stores(dtype, phase1, strategy, deferred):
    """GPTQ / GPTAQ + ReQuant on a low-precision linear: Phase-2 starts from, and never worsens, the stored Phase-1 weights."""
    g = torch.Generator().manual_seed(4)
    d, out, tokens = 10, 6, 48
    linear = nn.Linear(d, out, bias=False).to(dtype)
    W = linear.weight.data.clone()
    X = torch.randn(2, tokens // 2, d, generator=g)
    U = X + 0.15 * torch.randn(2, tokens // 2, d, generator=g)
    opts = dict(requant_candidates=2, requant_min_gain_eps=0.2, requant_strategy=strategy)

    def run(sweeps):
        layer = copy.deepcopy(linear)
        solver = GPTQReQuant(layer, use_dxxt=True, use_phase1_dxxt=phase1 == "gptaq", use_phase2_dxxt=True)
        solver.quantizer = WeightQuantizer()
        solver.quantizer.configure(4, perchannel=True, sym=True, clip_scale_search=False)
        solver.fp_inp = [X[i].T.contiguous() for i in range(2)]
        for i in range(2):
            solver.add_batch(U[i], None)
        solver.fasterquant(alpha=0.25, requant_sweeps=sweeps, defer_requant=deferred, linear_name="proj", **opts)
        if deferred and sweeps:
            kernel._execute_requant_jobs([solver.take_pending_requant_job()], workers=1, device=CPU)
        return layer.weight.data.clone()

    phase1_weight, refined = run(0), run(4)
    assert refined.dtype == dtype
    Xf, Uf = X.reshape(-1, d), U.reshape(-1, d)
    before, after = _loss(W, phase1_weight, Xf, Uf), _loss(W, refined, Xf, Uf)
    assert bool((after <= before * (1 + 1e-5) + 1e-9).all()), (before, after)


# -- 2. the relative margin -------------------------------------------------------------

# The reported cases were stated at the removed coefficient 0.25 with reference inputs
# ``[3.04, 0]``, ``[3.4, 0]`` and ``[3.4, 4]``. Their targets ``U + 0.25 (X - U)`` are listed
# here; each solve is given the reference inputs ``U + (X - U) / REQUANT_COMPENSATION``
# (``_reference_inputs``), whose compensated target is the listed one, so every loss, gain,
# ``S`` and ``K`` is the reported one.
SCALAR_CASES = {
    # X, loss at code 1, loss at code 2, surrogate accepts, exact accepts
    "gain-0.02": ([1.51, 0.0], 0.2601, 0.2401, True, False),
    "small-K": ([1.6, 0.0], 0.36, 0.16, True, True),
    "large-K": ([1.6, 1.0], 1.36, 1.16, True, False),
}


def _reference_inputs(target):
    """``[2, 1]`` reference inputs whose compensated target (``U = [1, 0]``) is ``target``."""
    U = torch.tensor([1.0, 0.0]).view(-1, 1)
    return U + (torch.tensor(target).view(-1, 1) - U) / REQUANT_COMPENSATION


def _scalar(X, threshold, strategy, *, eps=0.2, batched=0):
    X, U = _reference_inputs(X), torch.tensor([1.0, 0.0]).view(-1, 1)
    p = SimpleNamespace(W=torch.ones(1, 1), X=X, U=U, scale=torch.ones(1, 1), zero=torch.zeros(1, 1),
                        codes=torch.ones(1, 1), lo=-8, hi=7)
    Q, Z, _ = _solve(p, None, strategy, True, eps, threshold=threshold, batched=batched)
    return float(Z), p


def test_scalar_cases_are_the_reported_ones():
    """``W = Q = 1``, ``U = [1, 0]``, unit grid, compensated paired target, ``eps = 0.2``."""
    for X, at_one, at_two, _, _ in SCALAR_CASES.values():
        X, U = _reference_inputs(X), torch.tensor([1.0, 0.0]).view(-1, 1)
        one = float(_loss(torch.ones(1, 1), torch.ones(1, 1), X, U))
        two = float(_loss(torch.ones(1, 1), 2 * torch.ones(1, 1), X, U))
        assert one == pytest.approx(at_one, abs=1e-6) and two == pytest.approx(at_two, abs=1e-6)
        # At the start ``e = 0``: the tracked surrogate is 0 and the whole loss is the row constant.
        K = REQUANT_COMPENSATION ** 2 * float(_energy(torch.ones(1, 1), X, U))
        assert K == pytest.approx(at_one, abs=1e-6)
    # Moving 1 -> 2 gains 0.02000; the full margin is 0.2 * 0.2601 = 0.05202.
    assert 0.2601 - 0.2401 == pytest.approx(0.02) and 0.2 * 0.2601 == pytest.approx(0.05202)
    # Two streams with identical H and C but different losses: H and C cannot hold K.
    a, b = (_stats(_reference_inputs(v), torch.tensor([1.0, 0.0]).view(-1, 1)) for v in ([1.6, 0.0], [1.6, 1.0]))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


@pytest.mark.parametrize("case", sorted(SCALAR_CASES))
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("batched", (0, 2))
def test_surrogate_and_exact_margins_on_the_scalar_cases(case, strategy, batched):
    X, _, _, surrogate_moves, exact_moves = SCALAR_CASES[case]
    assert _scalar(X, "surrogate", strategy, batched=batched)[0] == (2.0 if surrogate_moves else 1.0)
    assert _scalar(X, "exact", strategy, batched=batched)[0] == (2.0 if exact_moves else 1.0)
    # A zero margin removes the difference: both take the improving move.
    assert _scalar(X, "surrogate", strategy, eps=0.0, batched=batched)[0] == 2.0
    assert _scalar(X, "exact", strategy, eps=0.0, batched=batched)[0] == 2.0


def test_tracked_surrogate_plus_row_constant_is_the_sample_loss():
    """``S + c^2 row_energy = L`` (the solve applies ``c^2``) and ``S`` alone can be negative."""
    negative = 0
    for seed in range(6):
        p = _problem(torch.float32, seed=seed, mismatch=0.6)
        H, C = _stats(p.X, p.U, torch.float64)
        Q = ((p.codes - p.zero) * p.scale).double()
        S = requant_objective(p.W.double(), Q, H, C)
        energy = _energy(p.W, p.X, p.U)  # as collected
        K = REQUANT_COMPENSATION ** 2 * energy
        assert torch.allclose(S + K, _loss(p.W, Q, p.X, p.U), rtol=1e-10, atol=1e-12)
        assert torch.allclose(requant_objective(p.W.double(), Q, H, C, row_energy=energy), S + K, rtol=1e-12, atol=0)
        assert bool((K >= 0).all())
        negative += int((S < 0).sum())
        # Without the statistic the objective is the H-only loss and has no constant.
        h_only = requant_objective(p.W.double(), Q, H)
        assert torch.allclose(h_only, _loss(p.W, Q, p.X, p.U, paired=False), rtol=1e-10, atol=1e-12)
        assert bool((h_only >= 0).all())
    assert negative > 0  # the historical margin is at its floor on such rows


@pytest.mark.parametrize("batches", ([(64,)], [(3, 16), (1, 16)], [(2, 5), (4, 5), (1, 5)]), ids=("one", "uneven", "ragged"))
def test_row_energy_is_a_token_weighted_average_like_the_hessian(batches, monkeypatch):
    """Uneven batches, an empty batch and token chunking against the float64 sample oracle."""
    monkeypatch.setattr(hessian_kernel, "_ROW_ENERGY_CHUNK_ELEMENTS", 16)  # several chunks per batch
    g = torch.Generator().manual_seed(2)
    d, out = 6, 4
    W = torch.randn(out, d, generator=g)
    H, C, acc, n = torch.zeros(d, d), torch.zeros(d, d), torch.zeros(out), 0
    Xs, Us = [], []
    for shape in batches + [(0, 3)]:  # the last one is empty: no evidence, nothing changes
        X = torch.randn(*shape, d, generator=g)
        U = X + 0.3 * torch.randn(*shape, d, generator=g)
        n = accumulate_hessian_(H, n, U, dXXT=C, fp_inp=X.reshape(-1, d).T.contiguous(), row_energy=[(acc, W)])
        Xs.append(X.reshape(-1, d))
        Us.append(U.reshape(-1, d))
    X, U = torch.cat(Xs), torch.cat(Us)
    assert n == X.shape[0]
    assert torch.allclose(acc.double(), _energy(W, X, U), rtol=1e-5)
    want_H, want_C = _stats(X, U)
    assert torch.allclose(H, want_H, rtol=1e-5, atol=1e-6) and torch.allclose(C, want_C, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="row_energy needs"):
        accumulate_hessian_(H, n, U, row_energy=[(acc, W)])


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_exact_equals_surrogate_where_the_constant_cannot_matter(strategy):
    p = _problem(torch.float32, seed=9, mismatch=0.4)
    same_inputs = copy.copy(p)
    same_inputs.X = p.U.clone()
    # A zero margin, no paired statistic (H-only), identical streams (``K = 0``).
    for case, paired, eps in ((p, True, 0.0), (p, False, 0.2), (same_inputs, True, 0.2)):
        a = _solve(case, None, strategy, paired, eps, threshold="surrogate")
        b = _solve(case, None, strategy, paired, eps, threshold="exact")
        assert torch.equal(a[1], b[1])
    # ... and differs where it does: fewer, larger moves under the complete loss.
    a = _solve(p, None, strategy, True, 0.2, threshold="surrogate")
    b = _solve(p, None, strategy, True, 0.2, threshold="exact")
    assert b[2] < a[2]


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_exact_threshold_without_the_statistic_is_refused(strategy):
    p = _problem(torch.float32, seed=1)
    H, C = _stats(p.X, p.U)
    start = (p.codes - p.zero) * p.scale
    cfg = ReQuantConfig(num_sweeps=1, min_gain_eps=0.2, strategy=strategy, threshold="exact")
    with pytest.raises(ValueError, match="row_energy"):
        requant_from_config(p.W.clone(), start, p.codes.clone(), p.scale, p.zero, H, C, p.lo, p.hi, cfg)
    with pytest.raises(ValueError, match="one value per output row"):
        requant_from_config(p.W.clone(), start, p.codes.clone(), p.scale, p.zero, H, C, p.lo, p.hi, cfg,
                            row_energy=torch.zeros(3))
    with pytest.raises(ValueError, match="unknown ReQuant threshold"):
        ReQuantConfig(num_sweeps=1, threshold="full")
    # H-only (no statistic): nothing to add, nothing required.
    requant_from_config(p.W.clone(), start.clone(), p.codes.clone(), p.scale, p.zero, H, None, p.lo, p.hi, cfg)


def _shared_group(threshold, *, phase1="gptq", act_order=False, strategy="cyclic", eps=0.2, seed=0):
    """Two linears reading one input (distinct weights), statistics collected once on the first."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    d, tokens = 8, 40
    layers = [nn.Linear(d, out, bias=False) for out in (5, 3)]
    weights = [layer.weight.data.clone() for layer in layers]
    X = torch.randn(4, tokens // 4, d, generator=g)
    U = X + 0.5 * torch.randn(4, tokens // 4, d, generator=g)
    X = U + (X - U) / REQUANT_COMPENSATION  # reference inputs whose compensated target is the draw's X
    solvers = [GPTQReQuant(layer, use_dxxt=True, use_phase1_dxxt=phase1 == "gptaq", use_phase2_dxxt=True)
               for layer in layers]
    for solver in solvers:
        solver.quantizer = WeightQuantizer()
        solver.quantizer.configure(4, perchannel=True, sym=True, clip_scale_search=False)
    first = solvers[0]
    first.fp_inp = [X[i].T.contiguous() for i in (0,)] + [X[1:3].reshape(-1, d).T.contiguous(), X[3].T.contiguous()]
    if threshold == "exact":
        first.track_row_energy(solvers)
    for chunk in (U[0], U[1:3], U[3]):  # uneven statistics batches
        first.add_batch(chunk, None)
    solvers[1].H, solvers[1].dXXT, solvers[1].nsamples = first.H, first.dXXT, first.nsamples
    jobs = []
    for solver in solvers:
        solver.fasterquant(alpha=0.25, actorder=act_order, requant_sweeps=4, requant_candidates=2,
                           requant_min_gain_eps=eps, requant_strategy=strategy,
                           requant_threshold=threshold, defer_requant=True, linear_name="proj")
        jobs.append(solver.take_pending_requant_job())
    return SimpleNamespace(jobs=jobs, layers=layers, weights=weights, X=X.reshape(-1, d), U=U.reshape(-1, d))


@pytest.mark.parametrize("phase1", ("gptq", "gptaq"))
@pytest.mark.parametrize("act_order", (False, True))
def test_shared_group_members_get_their_own_row_energy(phase1, act_order):
    """One shared ``H`` / ``dXXT``, one energy per member's weight; the column order is irrelevant."""
    fx = _shared_group("exact", phase1=phase1, act_order=act_order)
    assert fx.jobs[0].H_orig is fx.jobs[1].H_orig or torch.equal(fx.jobs[0].H_orig, fx.jobs[1].H_orig)
    for job, W in zip(fx.jobs, fx.weights):
        assert job.cfg.threshold == "exact"
        assert torch.allclose(job.row_energy.double(), _energy(W, fx.X, fx.U), rtol=1e-5)
    assert not torch.allclose(fx.jobs[0].row_energy[:3], fx.jobs[1].row_energy)
    assert all(job.row_energy is None for job in _shared_group("surrogate", phase1=phase1).jobs)


@pytest.mark.parametrize("phase1", ("gptq", "gptaq"))
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("workers", (1, 2))
def test_wrapper_jobs_apply_the_margin_of_their_threshold(phase1, strategy, workers):
    """Serial and shape-batched job execution; accepted moves and final loss per threshold."""
    final, moved = {}, {}
    for threshold in ("surrogate", "exact"):
        fx = _shared_group(threshold, phase1=phase1, strategy=strategy)
        start = [layer.weight.data.clone() for layer in fx.layers]
        results = dict(kernel._execute_requant_jobs(fx.jobs, workers=workers, device=CPU))
        moved[threshold] = sum(results.values())
        final[threshold] = [layer.weight.data.clone() for layer in fx.layers]
        for W, a, b in zip(fx.weights, start, final[threshold]):
            assert bool((_loss(W, b, fx.X, fx.U) <= _loss(W, a, fx.X, fx.U) * (1 + 1e-5)).all())
    assert 0 < moved["exact"] < moved["surrogate"]
    zero = [_shared_group(th, phase1=phase1, strategy=strategy, eps=0.0) for th in ("surrogate", "exact")]
    for fx in zero:
        kernel._execute_requant_jobs(fx.jobs, workers=workers, device=CPU)
    for a, b in zip(zero[0].layers, zero[1].layers):
        assert torch.equal(a.weight, b.weight)  # a zero margin: one result


def _rtn_layer(X, threshold, strategy, *, eps=0.2, paired=True, forward_batch_size=1):
    """The scalar case through ``requant_layer`` (RTN path), two tokens in ``forward_batch_size`` batches.

    ``paired=False`` offers no reference inputs: the H-only solve of the same linear.
    """
    block = t._OneLinearBlock(1, 1)
    linear = block.linear()
    W = torch.ones(1, 1)
    grid = WeightQuantizer()
    grid.configure(4, perchannel=True, sym=True, clip_scale_search=False)
    grid.find_params(torch.full((1, 1), 7.0))  # unit grid
    assert float(grid.scale.flatten()[0]) == 1.0
    linear.weight.data = W.clone()
    X = _reference_inputs(X).view(2, 1, 1)
    U = torch.tensor([1.0, 0.0]).view(2, 1, 1)
    refs = [X[i:i + forward_batch_size].reshape(-1, 1).T.contiguous() for i in range(0, 2, forward_batch_size)]
    seen = []
    real = kernel._execute_requant_jobs

    def spy(jobs, **kwargs):
        seen.extend((job.cfg.threshold, None if job.row_energy is None else job.row_energy.clone()) for job in jobs)
        return real(jobs, **kwargs)

    args = SimpleNamespace(requant_sweeps=4, requant_candidates=2, requant_min_gain_eps=eps,
                           requant_strategy=strategy, requant_threshold=threshold, solve_intra_parallel=1)
    with patch.object(kernel, "_execute_requant_jobs", spy):
        requant_layer(
            block, {"proj": linear}, [["proj"]], 0, {"model.layers.0.proj": grid}, {"model.layers.0.proj": W},
            U, None, None, None, args, CPU, fp_inputs_cache={"proj": refs} if paired else None,
            forward_batch_size=forward_batch_size, context_batch_size=forward_batch_size, require_paired=paired,
        )
    return float(linear.weight.detach()), seen


@pytest.mark.parametrize("case", sorted(SCALAR_CASES))
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("forward_batch_size", (1, 2))
def test_rtn_refinement_applies_the_margin_of_its_threshold(case, strategy, forward_batch_size):
    X, _, _, surrogate_moves, exact_moves = SCALAR_CASES[case]
    weight, seen = _rtn_layer(X, "surrogate", strategy, forward_batch_size=forward_batch_size)
    assert weight == (2.0 if surrogate_moves else 1.0) and seen == [("surrogate", None)]
    weight, seen = _rtn_layer(X, "exact", strategy, forward_batch_size=forward_batch_size)
    assert weight == (2.0 if exact_moves else 1.0)
    want = float(_energy(torch.ones(1, 1), _reference_inputs(X), torch.tensor([1.0, 0.0]).view(-1, 1)))  # collected
    assert seen[0][0] == "exact" and float(seen[0][1]) == pytest.approx(want, rel=1e-6)
    # A zero margin takes the improving move under both rules; ``exact`` still collects the row
    # constant (the complete row loss is reported at any margin), ``surrogate`` never does.
    weight, seen = _rtn_layer(X, "exact", strategy, eps=0.0)
    assert weight == 2.0 and seen[0][0] == "exact" and float(seen[0][1]) == pytest.approx(want, rel=1e-6)
    assert _rtn_layer(X, "surrogate", strategy, eps=0.0) == (2.0, [("surrogate", None)])
    # Not collected without a paired statistic: there is no constant.
    assert _rtn_layer(X, "exact", strategy, paired=False)[1][0][1] is None


def test_rtn_exact_threshold_needs_the_original_weight_on_every_rank():
    block = t._OneLinearBlock(1, 1)
    linear = block.linear()
    grid = WeightQuantizer()
    grid.configure(4, perchannel=True, sym=True, clip_scale_search=False)
    grid.find_params(torch.full((1, 1), 7.0))
    args = SimpleNamespace(requant_sweeps=1, requant_candidates=1, requant_min_gain_eps=0.2,
                           requant_threshold="exact", solve_intra_parallel=1)
    with pytest.raises(RuntimeError, match="original weight of every paired linear"):
        requant_layer(
            block, {"proj": linear}, [["proj"]], 0, {"model.layers.0.proj": grid}, {},
            torch.ones(1, 1, 1), None, None, None, args, CPU, fp_inputs_cache={"proj": [torch.ones(1, 1)]},
        )
    assert not linear._forward_hooks  # nothing left registered


# -- the drivers ------------------------------------------------------------------------


def _toy(algorithm, threshold, *, eps=0.2, a_bits=4, strategy="cyclic", mismatch="paired", **kwargs):
    """The real driver on the toy MoE model; returns the model and each job's row energy.

    Per job: ``(name, kind, target, threshold, row_energy)`` with ``target`` the
    form of its cross statistic: ``"paired"`` (``dXXT``, target ``W X``),
    ``"residual"`` (``cross``, a residual-sum target) or ``None`` (H-only).
    """
    config = t._toy_config(algorithm, a_bits=a_bits, min_gain_eps=eps, threshold=threshold, strategy=strategy,
                           mismatch=mismatch)
    seen = []
    real_driver, real_kernel = driver._execute_requant_jobs, kernel._execute_requant_jobs

    def record(jobs):
        for job in jobs:
            assert job.dXXT is None or job.cross is None, job.name  # one form of the statistic per job
            target = "paired" if job.dXXT is not None else "residual" if job.cross is not None else None
            seen.append((job.name, t._kind(job.name), target, job.cfg.threshold,
                         None if job.row_energy is None else job.row_energy.clone()))

    def spy_driver(jobs, **kw):
        record(jobs)
        return real_driver(jobs, **kw)

    def spy_kernel(jobs, **kw):
        record(jobs)
        return real_kernel(jobs, **kw)

    with patch.object(driver, "_execute_requant_jobs", spy_driver), \
            patch.object(kernel, "_execute_requant_jobs", spy_kernel):
        run = t._run_toy(config, **kwargs)
    return run.model, seen


@pytest.mark.parametrize("algorithm", ("rtn", "gptq", "gptaq"))
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_drivers_collect_the_row_energy_only_for_paired_linears_under_exact(algorithm, strategy):
    model, jobs = _toy(algorithm, "exact", strategy=strategy)
    assert {kind for _n, kind, *_ in jobs} == {"dense", "shared", "routed"}
    for name, kind, target, threshold, energy in jobs:
        assert (target is not None) == (kind != "routed"), name
        # The verified residual-stream writer is scored against a residual-sum target, no other linear.
        assert (target == "residual") == name.endswith("out_proj"), name
        assert (energy is not None) == (target is not None), name  # routed experts are H-only: K = 0
        if energy is not None:
            assert bool((energy >= 0).all()) and bool(torch.isfinite(energy).all()) and float(energy.sum()) > 0
    surrogate_model, surrogate_jobs = _toy(algorithm, "surrogate", strategy=strategy)
    # Under ``surrogate`` no margin reads the row constant. A paired linear then collects none; a
    # residual-sum target always carries its own (it is accumulated with the target), and the
    # solver leaves it out of the margin.
    for name, _kind, target, threshold, energy in surrogate_jobs:
        assert threshold == "surrogate", name
        assert (energy is not None) == (target == "residual"), name
        if energy is not None:
            cfg = kernel.ReQuantConfig(num_sweeps=1, num_candidates=2, min_gain_eps=0.2, threshold="surrogate")
            assert kernel._row_loss_constant(cfg, energy, True, energy) is None
    assert not t._same_weights(model, surrogate_model)  # the margin differs where K > 0


@pytest.mark.parametrize("algorithm", ("rtn", "gptq", "gptaq"))
def test_exact_with_a_zero_margin_or_without_pairing_is_the_surrogate_run(algorithm):
    # A zero margin: both rules accept every strict decrease, so the weights are the same. The row
    # constant is still collected under ``exact``, which reports the complete row loss at any margin.
    exact_model, exact_jobs = _toy(algorithm, "exact", eps=0.0)
    surrogate_model, _ = _toy(algorithm, "surrogate", eps=0.0)
    assert t._same_weights(exact_model, surrogate_model)
    assert all((energy is not None) == (target is not None) for _n, _k, target, _t, energy in exact_jobs)
    # No pairing: there is no row constant, nothing is collected and the margin is the surrogate one.
    exact_model, exact_jobs = _toy(algorithm, "exact", mismatch="none")
    surrogate_model, _ = _toy(algorithm, "surrogate", mismatch="none")
    assert t._same_weights(exact_model, surrogate_model)
    assert exact_jobs and all(target is None and energy is None for _n, _k, target, _t, energy in exact_jobs)
    for requant in (dict(mismatch="none"), dict(num_sweeps=0)):
        assert not resolve_requant_policy(t._toy_config(algorithm, a_bits=4, threshold="exact", **requant)).exact_threshold
    for requant in ({}, dict(min_gain_eps=0.0)):
        assert resolve_requant_policy(t._toy_config(algorithm, a_bits=4, threshold="exact", **requant)).exact_threshold


def _rank_worker(rank, world, init_file, out, algorithm, expert_parallel):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        model, jobs = _toy(algorithm, "exact", model=t._build(T=t.T, n_layers=2, seed=5),
                           batches=t._toy_batches(), expert_parallel=expert_parallel)
        torch.save({"state": model.state_dict(), "jobs": [(n, k, e) for n, k, _p, _t, e in jobs]}, f"{out}_{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "algorithm, expert_parallel",
    [("rtn", False), ("rtn", True), ("gptq", False), ("gptaq", True)],
    ids=["rtn-data-parallel", "rtn-expert-parallel", "gptq-data-parallel", "gptaq-expert-parallel"],
)
def test_two_ranks_merge_the_row_energy_token_weighted(tmp_path, algorithm, expert_parallel):
    """Each rank folds its shard; the merged energy is the single-process one and the ranks stay in sync."""
    mp.spawn(_rank_worker, args=(2, str(tmp_path / "init"), str(tmp_path / "res"), algorithm, expert_parallel),
             nprocs=2, join=True)
    ranks = [torch.load(tmp_path / f"res_{r}.pt", weights_only=False) for r in range(2)]
    for name, tensor in ranks[0]["state"].items():
        assert torch.equal(tensor, ranks[1]["state"][name]), name
    _, single = _toy(algorithm, "exact")
    for res in ranks:
        for name, kind, energy in res["jobs"]:
            assert (energy is not None) == (kind != "routed"), name
    if expert_parallel:
        # Every linear is solved by exactly one rank, with the merged energy.
        assert sorted(n for res in ranks for n, *_ in res["jobs"]) == sorted(n for n, *_ in single)
    else:
        assert all([n for n, *_ in res["jobs"]] == [n for n, *_ in single] for res in ranks)
        for (name, _k, a), (_n, _k2, b) in zip(ranks[0]["jobs"], ranks[1]["jobs"]):
            assert (a is None and b is None) or torch.equal(a, b), name  # one merged value on both ranks

    def first_block(jobs):
        """Energy of the attention-input group of block 0 (its statistics follow no earlier solve)."""
        out = {}
        for name, _kind, energy in jobs:
            if ".in_proj_" in name and name not in out:
                out[name] = energy
        return out

    want = first_block([(n, k, e) for n, k, _p, _t, e in single])
    got = {}
    for res in ranks:
        for name, energy in first_block(res["jobs"]).items():
            got.setdefault(name, energy)
    assert want and set(got) == set(want)
    for name, energy in want.items():
        # Half the tokens on each rank: the token-weighted merge is the single-process average.
        assert torch.allclose(got[name], energy, rtol=1e-4, atol=1e-8), name


# -- configuration and run identity -----------------------------------------------------


def test_threshold_is_named_the_same_in_python_yaml_cli_and_the_run_summary(tmp_path):
    cli = t._load_cli()
    # The configuration default is the complete row loss; the kernel keeps the historical rule
    # for callers that pass no row energy.
    assert ReQuantHParams().threshold == "exact"
    assert cli._experiment_from_args(t._cli_args(cli)).quant.requant.threshold == "exact"
    assert ReQuantConfig(num_sweeps=1).threshold == "surrogate"
    default = cli._build_standalone_quant_config(t._cli_args(cli, "--algorithm", "gptq", "--requant"))
    summary = resolve_requant_policy(default).summary()
    assert summary["threshold"] == "exact" and summary["requested_threshold"] == "exact"
    assert summary["min_gain_eps"] == 0.2
    args = t._cli_args(cli, "--algorithm", "gptq", "--requant", "--requant-threshold", "surrogate")
    experiment = cli._experiment_from_args(args)
    assert str(experiment.quant.requant.threshold) == "surrogate"
    path = tmp_path / "config.yaml"
    experiment.save(str(path))
    assert "threshold: surrogate" in path.read_text()
    loaded = cli._build_standalone_quant_config(t._cli_args(cli, "--config", str(path)))
    assert str(loaded.requant.threshold) == "surrogate"
    summary = resolve_requant_policy(loaded).summary()
    assert summary["threshold"] == "surrogate" and summary["requested_threshold"] == "surrogate"
    assert summary["min_gain_eps"] == 0.2
    # An explicit CLI value wins over the preset.
    back = cli._build_standalone_quant_config(
        t._cli_args(cli, "--config", str(path), "--requant-threshold", "exact"))
    assert str(back.requant.threshold) == "exact"
    assert resolve_requant_policy(back).summary()["threshold"] == "exact"
    with pytest.raises(AutoQuantConfigurationError, match="requant.threshold must be"):
        resolve_requant_policy(t._toy_config("gptq", threshold="full"))
    # Requested but without effect (no paired linear, so no row constant): reported as what runs.
    idle = resolve_requant_policy(t._toy_config("gptq", threshold="exact", mismatch="none")).summary()
    assert idle["threshold"] == "surrogate" and idle["requested_threshold"] == "exact"
    # A zero margin keeps it in effect: the row constant is still collected and reported.
    zero = resolve_requant_policy(t._toy_config("gptq", threshold="exact", min_gain_eps=0.0)).summary()
    assert (zero["threshold"], zero["requested_threshold"], zero["min_gain_eps"]) == ("exact", "exact", 0.0)


@pytest.mark.parametrize("algorithm", ("rtn", "gptq", "gptaq"))
def test_surrogate_threshold_is_left_out_of_fingerprints_and_the_exact_default_is_recorded(algorithm):
    """``surrogate`` is omitted from fingerprints and identities; ``exact``, the default, is recorded."""
    surrogate = t._toy_config(algorithm, a_bits=4, threshold="surrogate")
    payload = driver._fingerprint_payload(surrogate)
    assert "threshold" not in payload["requant"]
    assert "threshold" not in driver._requant_objective_identity(surrogate)
    exact = t._toy_config(algorithm, a_bits=4)
    assert str(exact.requant.threshold) == "exact"  # nothing requested: the default
    explicit = t._toy_config(algorithm, a_bits=4, threshold="exact")
    assert driver._config_fingerprint(exact) == driver._config_fingerprint(explicit)
    assert driver._config_fingerprint(exact) != driver._config_fingerprint(surrogate)
    assert driver._effective_config_fingerprint(exact) != driver._effective_config_fingerprint(surrogate)
    assert driver._requant_objective_identity(exact)["threshold"] == "exact"
    assert "threshold=exact" in driver._describe_objective(driver._requant_objective_identity(exact))
    # ``exact`` that computes what ``surrogate`` does (no paired linear) is the same effective configuration.
    idle = t._toy_config(algorithm, a_bits=4, threshold="exact", mismatch="none")
    same = t._toy_config(algorithm, a_bits=4, threshold="surrogate", mismatch="none")
    assert driver._effective_config_fingerprint(idle) == driver._effective_config_fingerprint(same)
    assert driver._requant_objective_identity(idle) == driver._requant_objective_identity(same)
    # With a zero margin it still collects and reports the row constant: it stays recorded.
    zero = t._toy_config(algorithm, a_bits=4, threshold="exact", min_gain_eps=0.0)
    assert driver._requant_objective_identity(zero)["threshold"] == "exact"


def _identity(dtype, *, use_requant=True):
    model = SimpleNamespace(config=SimpleNamespace(_name_or_path="m", _commit_hash=""))
    config = t._toy_config("gptq", use_requant=use_requant)
    with patch.object(driver, "model_semantics", lambda _model: {}):
        return driver._checkpoint_run_identity(model, config, None, 4, 1, dtype=dtype)


def test_low_precision_refining_checkpoints_from_before_the_stored_weight_rule(monkeypatch):
    """Not mixed silently with corrected layers; float32 and non-refining runs are not concerned."""
    assert _identity(torch.float32)["phase2_stored_weights"] is None
    assert _identity(torch.bfloat16, use_requant=False)["phase2_stored_weights"] is None
    current = _identity(torch.bfloat16)
    assert current["phase2_stored_weights"] == "actual" and _identity(torch.float16)["phase2_stored_weights"] == "actual"
    before = {k: v for k, v in current.items() if k != "phase2_stored_weights"}
    before["version"] = 4
    from auto_quant.modeling.resume_checkpoints import identity_changes

    assert identity_changes(before, current) == []  # nothing else differs: the generic check passes
    problem = driver._pre_fix_resume_problem(before, current)
    assert problem and "stored weights" in problem and driver._PRE_STORED_WEIGHT_RESUME_ENV in problem
    monkeypatch.setenv(driver._PRE_STORED_WEIGHT_RESUME_ENV, "1")
    assert driver._pre_fix_resume_problem(before, current) is None
    # The variable vouches for the stored-weight rule only: an identity that old also predates
    # the coefficient-free objective, and that refusal has no override.
    assert "requant.beta" in driver._pre_coefficient_free_resume_problem(before, current)
    monkeypatch.delenv(driver._PRE_STORED_WEIGHT_RESUME_ENV)
    assert driver._pre_fix_resume_problem(current, current) is None
    assert driver._pre_coefficient_free_resume_problem(current, current) is None
    # The stored-weight rule does not concern a float32 checkpoint, whatever its identity version.
    f32 = _identity(torch.float32)
    old = dict({k: v for k, v in f32.items() if k != "phase2_stored_weights"}, version=4)
    assert identity_changes(old, f32) == [] and driver._pre_fix_resume_problem(old, f32) is None


def test_experiment_yaml_accepts_and_validates_the_threshold(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("quant:\n  algorithm: gptq\n  use_requant: true\n  requant:\n    threshold: exact\n")
    assert str(ExperimentConfig.load(str(path)).quant.requant.threshold) == "exact"
