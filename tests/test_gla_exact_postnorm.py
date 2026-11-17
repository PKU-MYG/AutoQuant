"""Exact post-norm Q/K selection for GLA (auto_quant.kernels.gla_exact).

Tiny synthetic layers (teacher = the unquantized weights, student = a 3-bit grid with float16 storage):
the cached scores stay within their certified radius of the deployed differences, the lockstep audit
finds no mismatch in float32 and float64 deployed arithmetic (one K tile and width-one tiles), the
absolute-value readout reproduces the chunked readout, and the worked example of the specification
holds. The cached deployed readout used by production rescoring equals ``gla_chunk_readout`` bit for
bit and leaves every decision unchanged. Set ``AUTOQUANT_TEST_DEVICE=cuda`` to run the layers on a GPU.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
import torch

from auto_quant.calibration.gla_refinement import GLA_REFINE_MODES, GLARefineSettings, _check_settings
from auto_quant.kernels.gla_exact import (
    GLA_EXACT_OBJECTIVE,
    GLAExactData,
    GLAExactRefiner,
    _Candidate,
    _DeployedReadout,
    abs_chunk_readout,
    deployed_norm,
)
from auto_quant.kernels.gla_readout import gla_chunk_readout
from auto_quant.kernels.qk_refine import QKSide

ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device(os.environ.get("AUTOQUANT_TEST_DEVICE", "cpu"))


def _side(gen, n_heads, dk, D, storage):
    rows = n_heads * dk
    W = torch.randn(rows, D, generator=gen) * 0.5
    scale = (W.abs().amax(1, keepdim=True) / 3.5).expand(rows, D).contiguous()
    zero = torch.full((rows, D), 4.0)
    W_int = torch.clamp(torch.round(W / scale) + zero, 0, 7)
    side = QKSide(W_int.to(DEVICE), scale.to(DEVICE), zero.to(DEVICE), n_heads, dk, storage_dtype=storage)
    return side, W


def _instance(seed, *, S=2, T=40, D=12, H=2, Hk=1, dk=4, dv=6, storage=torch.float16):
    gen = torch.Generator().manual_seed(seed)
    X = torch.randn(S, T, D, generator=gen)
    v = torch.randn(S, T, Hk, dv, generator=gen)
    glog = -torch.rand(S, T, Hk, dk, generator=gen) * 0.4
    q_side, Wq = _side(gen, H, dk, D, storage)
    k_side, Wk = _side(gen, Hk, dk, D, storage)
    G = H // Hk
    q = (X @ Wq.t()).view(S, T, H, dk)
    k = (X @ Wk.t()).view(S, T, Hk, dk).repeat_interleave(G, dim=2)
    target = gla_chunk_readout(q, k, v.repeat_interleave(G, dim=2), glog.repeat_interleave(G, dim=2), dk ** -0.5)
    weight = 1 + 0.5 * torch.rand(dv, generator=gen)
    data = GLAExactData(X.to(DEVICE), v.to(DEVICE), glog.to(DEVICE), target.to(DEVICE), dk ** -0.5, 1e-6,
                        weight.to(DEVICE))
    return q_side, k_side, data


def _refiner(seed, dtype, cls=GLAExactRefiner, **kw):
    shape = {k: kw.pop(k) for k in ("S", "T", "D", "H", "Hk", "dk", "dv") if k in kw}
    q_side, k_side, data = _instance(seed, **shape)
    opts = dict(min_int=0, max_int=7, radius=2, rounds=2, order="qk", tau=0.0, deploy_dtype=dtype)
    opts.update(kw)
    return cls(q_side, k_side, data, **opts)


class _Checked(GLAExactRefiner):
    """Asserts ``|cached - deployed| <= radius`` for every legal candidate before each production decision."""

    checked = 0
    worst = 0.0

    def _visit(self, side, i, j, rows, N, other, dhat, E, a, legal, coord):
        orc = self._oracle(side, rows, j, N, other, legal)
        dh, ee, lg = dhat.tolist(), E.tolist(), legal.tolist()
        for p in range(rows.numel()):
            for idx, m in enumerate(self.offsets):
                if lg[p][idx]:
                    gap = abs(dh[p][idx] - orc["deltas"][p][m])
                    assert gap <= ee[p][idx], (coord, p, m, dh[p][idx], orc["deltas"][p][m], ee[p][idx])
                    self.checked += 1
                    self.worst = max(self.worst, gap / ee[p][idx])
        return super()._visit(side, i, j, rows, N, other, dhat, E, a, legal, coord)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("shape", [dict(H=2, Hk=1), dict(H=2, Hk=2, T=70)])
def test_cached_scores_within_certified_radius(dtype, shape):
    ref = _refiner(1, dtype, cls=_Checked, rounds=1, **shape)
    ref.refine()
    assert ref.checked > 0


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("tile_bytes", [1, 1 << 40])  # width-one K tiles (flush per column) / one tile (cross-column R5)
def test_lockstep_audit_has_no_mismatch(dtype, tile_bytes):
    ref = _refiner(2, dtype, audit=True, tile_bytes=tile_bytes)
    res = ref.refine()
    au = res["audit"]
    assert au["visits"] > 0 and au["visits"] == res["overall"]["visits"]
    assert au["mismatches"] == 0, au["first_mismatch"]
    assert au["incumbent_loss_mismatches"] == 0
    assert res["loss_after"] <= res["loss_before"]
    assert res["k_tile_width"] == (1 if tile_bytes == 1 else ref.D)
    assert res["forward_cache"]["runs"] > 0  # production rescoring ran on the cached readout the oracle checks
    for side in "qk":
        st = res["stats"][side]
        assert st["case1"] + st["case2"] + st["case3"] == st["visits"]
        assert st["rescored"] <= st["distinct_nonzero"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [dict(H=2, Hk=1, T=70), dict(H=2, Hk=2, T=64)])
@pytest.mark.parametrize("side", ["q", "k"])
def test_cached_deployed_readout_equals_the_reference_bit_for_bit(dtype, shape, side):
    ref = _refiner(8, dtype, **shape)
    other = ref._project_dep("k" if side == "q" else "q")
    max_el = ref.H * ref.T * 32 * ref.dk  # one window per block: several blocks
    fwd = _DeployedReadout(side, other, ref.v_dep, ref.g_dep, ref.scale, ref.G, max_elements=max_el)
    W = ref.W_dep[side]
    for trial in range(3):
        if trial:
            W[trial, trial] += 0.25  # a moved weight
        moving = ref._project_dep(side)
        q, k = (moving, other) if side == "q" else (other, moving)
        v, g = ref.v_dep, ref.g_dep
        if ref.G > 1:
            k, v, g = (t.repeat_interleave(ref.G, dim=2) for t in (k, v, g))
        expect = gla_chunk_readout(q, k, v, g, ref.scale, max_elements=max_el)
        assert torch.equal(fwd.readout(moving), expect)


def test_forward_cache_leaves_every_decision_unchanged():
    runs = []
    for cache in (0, 1 << 40):
        ref = _refiner(9, torch.float32, rounds=1, forward_cache_bytes=cache)
        res = ref.refine()
        runs.append((ref.q_side.W_int.clone(), ref.k_side.W_int.clone(), res))
    (q0, k0, r0), (q1, k1, r1) = runs
    assert r0["forward_cache"]["runs"] == 0 and r1["forward_cache"]["runs"] > 0
    assert torch.equal(q0, q1) and torch.equal(k0, k1)
    assert r0["loss_after"] == r1["loss_after"]
    for side in "qk":
        for key in ("visits", "rescored", "commits", "case1", "case2", "case3"):
            assert r0["stats"][side][key] == r1["stats"][side][key]


def test_float64_bounds_decide_most_visits_from_the_cache():
    res = _refiner(3, torch.float64, rounds=1).refine()
    for side in "qk":
        st = res["stats"][side]
        assert st["case1"] + st["case2"] > 0
        assert st["mean_rescored_per_visit"] < st["mean_distinct_nonzero_per_visit"]


def test_commits_lower_the_deployed_loss_and_codes_stay_on_the_grid():
    ref = _refiner(4, torch.float32, rounds=1)
    start = (ref.q_side.W_int.clone(), ref.k_side.W_int.clone())
    res = ref.refine()
    assert res["loss_after"] < res["loss_before"]
    for side, s0 in zip((ref.q_side, ref.k_side), start):
        assert side.W_int.min() >= 0 and side.W_int.max() <= 7
        assert ((side.W_int - s0).abs() <= 2 * res["sweeps_run"]).all()
    # the deployed copy of the weights equals the write-back path
    assert torch.equal(ref.W_dep["q"], ref.q_side.dequant(torch.float32))
    assert torch.equal(ref.W_dep["k"], ref.k_side.dequant(torch.float32))


def test_candidates_drop_zero_and_duplicate_displacements_keeping_the_smallest_code():
    ref = _refiner(5, torch.float64, rounds=1)
    assert ref.offsets == [-2, -1, 1, 2]
    a = [0.5, 0.0, 0.5, -0.25]
    legal = [True, True, True, True]
    out = ref._candidates(a, legal, [-1.0, 0.0, -1.0, 0.2], [0.1, 0.1, 0.1, 0.1])
    assert [c.m for c in out] == [-2, 2]
    assert isinstance(out[0], _Candidate)
    out = ref._candidates(a, [False, True, True, True], [-1.0, 0.0, -1.0, 0.2], [0.1] * 4)
    assert [c.m for c in out] == [1, 2]


def test_abs_readout_equals_chunk_readout_on_nonnegative_inputs():
    gen = torch.Generator().manual_seed(6)
    q, k = torch.rand(2, 70, 3, 5, generator=gen, dtype=torch.float64), torch.rand(2, 70, 3, 5, generator=gen,
                                                                                    dtype=torch.float64)
    v = torch.rand(2, 70, 3, 4, generator=gen, dtype=torch.float64)
    g = -torch.rand(2, 70, 3, 5, generator=gen, dtype=torch.float64)
    ref = gla_chunk_readout(q, k, v, g, 0.3)
    out = abs_chunk_readout(q, k, v, g, 0.3, 0.0)
    assert torch.allclose(out, ref, rtol=1e-12, atol=0)
    assert (abs_chunk_readout(q, k, v, g, 0.3, 1e-3) >= out).all()
    assert (abs_chunk_readout(q, k, v, g, 0.3, -1e-3) <= out).all()


def test_readout_radius_covers_the_deployed_readout():
    ref = _refiner(7, torch.float32, H=2, Hk=2, T=70)
    ref._refresh_ideal()
    for side in "qk":
        rows = ref._rows(side, 1)
        delta = ref._readout_radius(side, 1, rows)
        q, k = ref._project_dep("q"), ref._project_dep("k")
        o = gla_chunk_readout(q, k, ref.v_dep, ref.g_dep, ref.scale).to(torch.float64)
        err = (o - ref.o64).pow(2).sum(-1).sqrt()
        assert (err <= delta).all()


def test_deployed_norm_matches_the_model_norm():
    from auto_quant.modeling.gla import GLARMSNorm

    norm = GLARMSNorm(6, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.5, 1.5, 6))
    x = torch.randn(3, 5, 2, 6)
    assert torch.equal(deployed_norm(x, 1e-6, norm.weight.detach().float()), norm(x))


def test_settings_keep_the_independent_mode_and_validate_the_exact_mode():
    assert "independent" in GLA_REFINE_MODES and GLA_EXACT_OBJECTIVE in GLA_REFINE_MODES
    _check_settings(GLARefineSettings(mode="independent"))
    _check_settings(GLARefineSettings(mode=GLA_EXACT_OBJECTIVE, exact_audit=True))
    with pytest.raises(ValueError):
        _check_settings(GLARefineSettings(mode="independent", exact_audit=True))


def test_worked_example_of_the_specification():
    pytest.importorskip("mpmath")
    spec = importlib.util.spec_from_file_location("gla_exact_worked_example",
                                                  ROOT / "scripts" / "gla_exact_worked_example.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()  # asserts every number quoted in Section 7
