"""Device greedy solver of the GLA Q/K refinement (``auto_quant.kernels.gla_greedy``).

The reference is the NumPy, step-synchronous parallel greedy loop that the kernel ran before the solve moved
to the device (commit ``a86208a``), reproduced below. The device backends must match it bit for bit:

* codes, committed displacements and final linear terms;
* every accepted move's ``dL``;
* the step / scored / accepted / retired / budget-stop counters;
* the model loss summed in the loop's order.

The random problems include:

* zero-curvature columns and codes at both grid edges;
* stored levels that collide (zero displacements);
* exact ties between columns (first index wins);
* curvatures shared by several rows, not exactly symmetric (like float sums);
* positive thresholds and step budgets that stop rows still descending.

On CPU these tests cover the torch backend, row groups, step blocks, backend resolution, and the Triton
check's fallback logic (Triton itself replaced by a stand-in). With CUDA and Triton they also run the Triton
kernel against the same reference, including rows that span several tiles.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from auto_quant.kernels import gla_greedy as gg
from auto_quant.kernels.gla_greedy import (
    GreedyOutcome,
    greedy_solve,
    ksteps_tensor,
    resolve_backend,
    torch_greedy,
    triton_available,
)

F64 = torch.float64
HAS_TRITON = torch.cuda.is_available() and gg.triton is not None
needs_triton = pytest.mark.skipif(not HAS_TRITON, reason="needs a CUDA device and the triton package")


def _numpy_reference(G, Hm, h_index, grid, codes, ks, min_int, max_int, tau, budget):
    """The step-synchronous NumPy loop of ``GLAReadoutRefiner._solve_channel`` at commit a86208a."""
    G, codes = G.copy(), codes.copy()
    P, D = G.shape
    K = len(ks)
    ks_arr = np.asarray(ks, dtype=np.int64)
    cand = codes[..., None] + ks_arr
    legal = (cand >= min_int) & (cand <= max_int)
    new = np.take_along_axis(grid, np.clip(cand - min_int, 0, grid.shape[-1] - 1), -1)
    cur = np.take_along_axis(grid, (codes - min_int)[..., None], -1)
    disp = np.where(legal, new - cur, 0.0)
    u = np.zeros((P, D))
    gains = [[] for _ in range(P)]
    diag = np.einsum("wii->wi", Hm)[h_index]
    live = diag > 0
    ok = legal & live[..., None]
    quad = np.where(ok, disp * disp * diag[..., None], np.inf)
    lin = np.where(ok, 2.0 * disp, 0.0)
    active, steps, scored, accepted, retired, loss = list(range(P)), 0, 0, 0, 0, 0.0
    while active and steps < budget:
        idx = np.asarray(active)
        dL = quad[idx] - lin[idx] * G[idx][..., None]
        flat = dL.reshape(len(active), D * K)
        best = flat.argmin(1)
        moved = []
        for i, p in enumerate(active):
            x = int(best[i])
            if not np.isfinite(flat[i, x]):
                retired += 1
                continue
            scored += 1
            if not flat[i, x] < -tau:
                retired += 1
                continue
            j, kx = divmod(x, K)
            gain = float(flat[i, x])
            step = disp[p, j, kx]
            codes[p, j] += ks[kx]
            u[p, j] += step
            G[p] -= step * Hm[h_index[p], :, j]
            loss += gain
            accepted += 1
            gains[p].append(gain)
            c = codes[p, j] + ks_arr
            lg = (c >= min_int) & (c <= max_int)
            row = grid[p, j]
            disp[p, j] = np.where(lg, row[np.clip(c - min_int, 0, row.shape[-1] - 1)] - row[codes[p, j] - min_int], 0.0)
            ok[p, j] = lg & live[p, j]
            quad[p, j] = np.where(ok[p, j], disp[p, j] * disp[p, j] * diag[p, j], np.inf)
            lin[p, j] = np.where(ok[p, j], 2.0 * disp[p, j], 0.0)
            moved.append(p)
        if moved:
            steps += 1
        active = moved
    counts = dict(steps=steps, accepted=accepted, scored=scored, retired=retired, budget_stops=int(bool(active)))
    return dict(codes=codes, u=u, G=G, gains=gains, counts=counts, loss=loss)


def _problem(seed=0, P=3, W=2, D=9, levels=8, radius=2, dead=(2,), tie=True, storage=None, tiny_row=False,
             min_int=0, gscale=0.6):
    """A random channel: curvatures ``Hm [W, D, D]``, linear terms, stored grids, codes and row -> W map."""
    gen = torch.Generator().manual_seed(seed)

    def r(*shape):
        return torch.randn(*shape, generator=gen, dtype=F64)

    A = r(W, D, D + 3)
    Hm = A @ A.transpose(1, 2) / D + 1e-3 * r(W, D, D)  # not exactly symmetric, like float32 sums
    G = gscale * r(P, D)
    codes = torch.randint(0, levels, (P, D), generator=gen)
    if tie and D >= 2:  # columns 0 and 1 identical: every tie goes to column 0
        Hm[:, :, 1] = Hm[:, :, 0]
        Hm[:, 1, :] = Hm[:, 0, :]
        G[:, 1] = G[:, 0]
        codes[:, 1] = codes[:, 0]
    for j in dead:
        if j < D:
            Hm[:, j, :] = 0
            Hm[:, :, j] = 0
    if D > 4:
        codes[:, 3] = 0
        codes[:, 4] = levels - 1
    scale = 0.05 + 0.2 * torch.rand(P, D, 1, generator=gen, dtype=F64)
    if tiny_row:
        scale[0] = 1e-9  # with fp16 storage every level of row 0 rounds to 0: zero displacements
    zero = torch.randint(1, levels, (P, 1, 1), generator=gen).to(F64)
    grid = (torch.arange(levels, dtype=F64) - zero) * scale  # [P, D, levels]
    if storage is not None:
        grid = grid.to(storage).to(F64)
    h_index = torch.randint(0, W, (P,), generator=gen)
    return dict(G=G, Hm=Hm, codes=codes + min_int, grid=grid, h_index=h_index,
                ks=[k for k in range(-radius, radius + 1) if k], min_int=min_int, max_int=min_int + levels - 1)


CASES = {
    "default": dict(),
    "radius1": dict(radius=1, levels=4),
    "radius3_wide": dict(radius=3, levels=16, P=5, W=5, D=12),
    "tau": dict(tau=0.05),
    "budget1": dict(budget=1),
    "budget3": dict(budget=3),
    "fp16_storage": dict(storage=torch.float16),
    "colliding_levels": dict(storage=torch.float16, tiny_row=True),
    "one_column": dict(D=1, dead=(), tie=False),
    "signed_codes": dict(min_int=-4),
    "small_gradient": dict(gscale=0.02),
}


def _split(case):
    cfg = dict(CASES[case])
    tau = cfg.pop("tau", 0.0)
    budget = cfg.pop("budget", None)
    return cfg, tau, budget


def _solve(pb, tau, budget, device="cpu", backend="torch", strict=False):
    D = pb["G"].shape[1]
    budget = 4 * D if budget is None else budget
    lv = (pb["codes"] - pb["min_int"]).to(device=device, dtype=torch.int32).contiguous()
    G = pb["G"].to(device).clone()
    HT = pb["Hm"].transpose(1, 2).contiguous().to(device)
    out = greedy_solve(pb["grid"].to(device), lv, G, HT, pb["h_index"].to(device), ksteps_tensor(pb["ks"], device),
                       budget, tau, backend=backend, strict=strict)
    return out, lv.cpu() + pb["min_int"], G.cpu(), budget


def _reference(pb, tau, budget):
    return _numpy_reference(pb["G"].numpy(), pb["Hm"].numpy(), pb["h_index"].numpy(), pb["grid"].numpy(),
                            pb["codes"].numpy(), pb["ks"], pb["min_int"], pb["max_int"], tau, budget)


def _assert_matches(out: GreedyOutcome, codes, G, ref, budget):
    assert np.array_equal(codes.numpy(), ref["codes"])
    assert np.array_equal(out.u.cpu().numpy(), ref["u"])  # signed zeros compare equal
    assert np.array_equal(G.numpy(), ref["G"])
    assert out.gains == ref["gains"]
    assert out.counts(budget) == ref["counts"]
    loss = 0.0
    for gain in out.step_major_gains():
        loss += gain
    assert loss == ref["loss"]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("case", sorted(CASES))
def test_torch_backend_reproduces_the_numpy_loop(case, seed):
    cfg, tau, budget = _split(case)
    pb = _problem(seed, **cfg)
    out, codes, G, budget = _solve(pb, tau, budget)
    ref = _reference(pb, tau, budget)
    _assert_matches(out, codes, G, ref, budget)
    assert out.backend == "torch" and out.note is None
    if case.startswith("budget") and seed == 0:
        assert ref["counts"]["budget_stops"] == 1  # the budget cases stop rows that are still descending


def test_reference_problems_exercise_moves_ties_and_retirements():
    """Guard against vacuous comparisons: the default problems move many codes, hit the column-0 tie and retire
    rows by rejection."""
    totals = dict(accepted=0, retired=0)
    tie_moves = 0
    for seed in range(4):
        pb = _problem(seed)
        ref = _reference(pb, 0.0, 4 * pb["G"].shape[1])
        totals["accepted"] += ref["counts"]["accepted"]
        totals["retired"] += ref["counts"]["retired"]
        tie_moves += int((ref["codes"][:, 0] != pb["codes"].numpy()[:, 0]).sum())
    assert totals["accepted"] > 20 and totals["retired"] > 0 and tie_moves > 0


def test_colliding_levels_never_move():
    pb = _problem(3, storage=torch.float16, tiny_row=True)
    out, codes, _, _ = _solve(pb, 0.0, None)
    assert torch.equal(codes[0], pb["codes"][0]) and out.moves[0] == 0


@pytest.mark.parametrize("case", ["default", "radius3_wide", "budget3"])
def test_row_groups_and_step_blocks_take_the_same_decisions(case, monkeypatch):
    cfg, tau, budget = _split(case)
    pb = _problem(5, **cfg)
    base = _solve(pb, tau, budget)
    # (rows per move table, steps per host check): one row per group, a check after every step, odd blocks
    for limit, block in ((1, gg.STEP_BLOCK), (gg.MOVE_TABLE_MAX_ELEMENTS, 1), (2 * 8 * 4 * 9, 3)):
        monkeypatch.setattr(gg, "MOVE_TABLE_MAX_ELEMENTS", limit)
        monkeypatch.setattr(gg, "torch_greedy", lambda *a, _b=block, **k: torch_greedy(*a, step_block=_b, **k))
        out = _solve(pb, tau, budget)
        assert torch.equal(out[1], base[1]) and torch.equal(out[2], base[2])
        assert out[0].gains == base[0].gains and out[0].moves == base[0].moves and out[0].last == base[0].last
        assert torch.equal(out[0].u, base[0].u)
        monkeypatch.undo()


def test_backend_resolution():
    assert resolve_backend("auto", torch.device("cpu")) == "torch"
    assert resolve_backend("torch", torch.device("cpu")) == "torch"
    assert resolve_backend("TORCH ", torch.device("cpu")) == "torch"
    with pytest.raises(ValueError, match="greedy backend must be one of"):
        resolve_backend("numpy", torch.device("cpu"))
    with pytest.raises(ValueError, match="needs a CUDA device"):
        resolve_backend("triton", torch.device("cpu"))
    assert not triton_available(torch.device("cpu"))
    if gg.triton is not None:
        assert resolve_backend("auto", torch.device("cuda")) == "triton"
        assert resolve_backend("auto", torch.device("cuda"), hooks=True) == "torch"
        with pytest.raises(ValueError, match="decide every greedy step on the host"):
            resolve_backend("triton", torch.device("cuda"), hooks=True)


def _wrong_triton(*args):
    u, moves, last, gains = torch_greedy(*args)
    return u + 1.0, moves, last, gains


def _broken_triton(*args):
    raise RuntimeError("compile error (stand-in)")


@pytest.mark.parametrize("stand_in,reason", [(_wrong_triton, "committed displacements differ"),
                                             (_broken_triton, "compile error")])
def test_a_disagreeing_or_failing_triton_result_falls_back_to_torch(stand_in, reason, monkeypatch):
    pb = _problem(1)
    ref = _reference(pb, 0.0, 4 * pb["G"].shape[1])
    monkeypatch.setattr(gg, "_TRITON_CHECKED", {})
    monkeypatch.setattr(gg, "triton_greedy", stand_in)
    with pytest.warns(RuntimeWarning, match=reason):
        out, codes, G, budget = _solve(pb, 0.0, None, backend="triton")
    _assert_matches(out, codes, G, ref, budget)
    assert out.backend == "torch" and reason in out.note
    with pytest.warns(RuntimeWarning, match=reason):  # the shape stays on torch without re-checking
        out, codes, G, budget = _solve(pb, 0.0, None, backend="triton")
    _assert_matches(out, codes, G, ref, budget)
    monkeypatch.setattr(gg, "_TRITON_CHECKED", {})
    with pytest.raises(RuntimeError, match=reason):
        _solve(pb, 0.0, None, backend="triton", strict=True)


def test_an_agreeing_triton_result_is_checked_once_then_used(monkeypatch):
    calls = {"triton": 0, "torch": 0}

    def fake_triton(*args):
        calls["triton"] += 1
        return torch_greedy(*args)

    def counted_torch(*args, **kw):
        calls["torch"] += 1
        return torch_greedy(*args, **kw)

    pb = _problem(2)
    ref = _reference(pb, 0.0, 4 * pb["G"].shape[1])
    monkeypatch.setattr(gg, "_TRITON_CHECKED", {})
    monkeypatch.setattr(gg, "triton_greedy", fake_triton)
    monkeypatch.setattr(gg, "torch_greedy", counted_torch)
    for expected in ({"triton": 1, "torch": 1}, {"triton": 2, "torch": 1}):
        out, codes, G, budget = _solve(pb, 0.0, None, backend="triton")
        _assert_matches(out, codes, G, ref, budget)
        assert out.backend == "triton" and out.note is None and calls == expected


# -- Triton (CUDA) -----------------------------------------------------------------------------------

TRITON_CASES = dict(CASES, multi_tile=dict(P=4, W=2, D=1100), odd_tiles=dict(P=3, W=3, D=257, radius=3, levels=16),
                    multi_tile_budget=dict(P=4, W=2, D=1100, budget=40))


@needs_triton
@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("case", sorted(TRITON_CASES))
def test_triton_backend_reproduces_the_numpy_loop(case, seed, monkeypatch):
    cfg = dict(TRITON_CASES[case])
    tau, budget = cfg.pop("tau", 0.0), cfg.pop("budget", None)
    pb = _problem(seed, **cfg)
    monkeypatch.setattr(gg, "_TRITON_CHECKED", {})
    out, codes, G, budget = _solve(pb, tau, budget, device="cuda", backend="triton", strict=True)
    ref = _reference(pb, tau, budget)
    _assert_matches(out, codes, G, ref, budget)
    assert out.backend == "triton"
    # The checked shape now runs Triton alone: same result again.
    out2, codes2, G2, _ = _solve(pb, tau, budget, device="cuda", backend="triton", strict=True)
    _assert_matches(out2, codes2, G2, ref, budget)


@needs_triton
def test_triton_and_torch_kernels_agree_directly():
    pb = _problem(9, P=4, W=2, D=700, radius=2)
    dev = torch.device("cuda")
    D = pb["G"].shape[1]
    grid = pb["grid"].to(dev)
    HT = pb["Hm"].transpose(1, 2).contiguous().to(dev)
    h_index = pb["h_index"].to(dev)
    diag = torch.diagonal(HT, dim1=1, dim2=2)[h_index]
    ks = ksteps_tensor(pb["ks"], dev)
    quad, lin = gg.move_tables(grid, diag, ks)
    lv0 = (pb["codes"] - pb["min_int"]).to(device=dev, dtype=torch.int32)
    outs = []
    for solver in (gg.torch_greedy, gg.triton_greedy):
        lv, G = lv0.clone(), pb["G"].to(dev).clone()
        outs.append((solver(quad, lin, lv, G, HT, h_index, ks, 4 * D, -0.0), lv, G))
    (ref, lv_r, G_r), (out, lv_o, G_o) = outs
    assert gg._mismatch(ref, out, lv_r, lv_o, G_r, G_o) is None
    assert int(ref[1].sum()) > 0
    assert math.isfinite(float(ref[2].min()))
