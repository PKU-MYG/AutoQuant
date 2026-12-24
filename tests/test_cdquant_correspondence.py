"""What H-only refinement (``requant.mismatch=none``, ``strategy=parallel_greedy``) shares with CDQuant, and what not.

CDQuant (Nair and Suggala, arXiv 2406.17542, Algorithm 1) minimises ``|X (w - a q - b)|^2`` over the codes of a row with
the scale and the offset fixed: every step moves the one code, to the one level, that lowers the loss most, ``d_in`` times.
The solver here descends the same loss by the same steps, all rows at once, and is that algorithm bit for bit when it may
use every level and accepts every gain. The settings of a run differ in the deviations docs/requant.md lists: a move
changes a code by at most ``num_candidates``, a gain has to exceed a margin, there may be ``num_sweeps * d_in`` moves,
``H`` gets no multiple of the identity, and scales and first codes come from RTN, GPTQ or GPTAQ with a clip search on the
weights. That is why results are labelled "CDQuant-style".
"""
from __future__ import annotations

import pytest
import torch

from auto_quant.kernels.requant import ReQuantConfig, requant_from_config


def _row_problem(rows, cols, *, bits, sym, group, seed):
    """Correlated inputs ``X`` [tokens, cols], weights and their rounded codes on a grid with one scale per group."""
    g = torch.Generator().manual_seed(seed)
    mix = torch.eye(cols, dtype=torch.float64) + 0.3 * torch.randn(cols, cols, generator=g, dtype=torch.float64) / cols**0.5
    X = torch.randn(3 * cols, cols, generator=g, dtype=torch.float64) @ mix * torch.logspace(-1, 1, cols, dtype=torch.float64)[torch.randperm(cols, generator=g)]
    w = 0.1 * torch.randn(rows, cols, generator=g, dtype=torch.float64)
    parts = w.view(rows, -1, group)
    if sym:
        low, high = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        a, z = parts.abs().amax(-1, keepdim=True) / high, torch.zeros(rows, cols // group, 1, dtype=torch.float64)
    else:
        low, high = 0, 2**bits - 1
        a = (parts.amax(-1, keepdim=True) - parts.amin(-1, keepdim=True)) / high
        z = (-parts.amin(-1, keepdim=True) / a).round()
    a, z = (t.expand_as(parts).reshape(rows, cols).clone() for t in (a, z))
    return X, w, a, z, (w / a + z).round().clamp(low, high), low, high


def _algorithm_1(X, w, a, b, q, levels, steps):
    """The paper's Algorithm 1 for one row, with a scale and an offset per coordinate (its Section 3.2)."""
    A = X * a  # the loss in terms of the codes: |A (a^-1 (w - b) - q)|^2
    H = A.t() @ A
    q = q.clone()
    gradient, moves = 2 * H @ (q - (w - b) / a), 0
    for _ in range(steps):
        change = levels[None, :] - q[:, None]
        gain = change**2 * H.diagonal()[:, None] + change * gradient[:, None]
        at = int(gain.argmin())
        i, r = at // len(levels), at % len(levels)
        step = levels[r] - q[i]
        if step == 0 or gain[i, r] >= 0:
            break  # the paper's loop would repeat this null step until its last iteration
        gradient += 2 * step * H[i]
        q[i] += step
        moves += 1
    return q, moves


def _ours(X, w, a, z, q, low, high, **options):
    H = 2 / len(X) * X.t() @ X
    config = ReQuantConfig(strategy="parallel_greedy", solve_dtype="float64", **options)
    _weights, codes, moves = requant_from_config(w.clone(), (q - z) * a, q.clone(), a, z, H, None, low, high, config)
    return codes, moves


def _loss(X, w, a, z, q):
    return ((w - (q - z) * a) @ X.t()).square().sum(-1)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("group", (16, 48))
@pytest.mark.parametrize("sym", (True, False))
@pytest.mark.parametrize("bits", (2, 3, 4))
def test_every_level_and_every_gain_is_algorithm_1(bits, sym, group, seed):
    X, w, a, z, q, low, high = _row_problem(8, 48, bits=bits, sym=sym, group=group, seed=seed)
    levels = torch.arange(low, high + 1, dtype=torch.float64)
    expected = [_algorithm_1(X, w[i], a[i], -z[i] * a[i], q[i], levels, X.shape[1]) for i in range(len(w))]
    codes, moves = _ours(X, w, a, z, q, low, high, num_sweeps=1, num_candidates=high - low, min_gain_eps=0.0)
    assert torch.equal(codes, torch.stack([row for row, _ in expected]))
    assert int(moves) == sum(count for _, count in expected) > len(w)


@pytest.mark.parametrize("sym", (True, False))
def test_the_defaults_stop_earlier_at_nearly_the_same_loss(sym):
    """Two steps per side and the 0.2 margin: fewer moves, a loss between the start and Algorithm 1's, close to the latter."""
    X, w, a, z, q, low, high = _row_problem(64, 96, bits=4, sym=sym, group=48, seed=5)
    full, all_moves = _ours(X, w, a, z, q, low, high, num_sweeps=1, num_candidates=high - low, min_gain_eps=0.0)
    ours, moves = _ours(X, w, a, z, q, low, high, num_sweeps=4, num_candidates=2, min_gain_eps=0.2, threshold="exact")
    start, best, reached = (_loss(X, w, a, z, c).sum() for c in (q, full, ours))
    assert best < reached < start and int(moves) < int(all_moves)
    assert (reached - best) / (start - best) < 0.2
