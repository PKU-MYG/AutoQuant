"""K -> V -> Q sweep of the GLA readout refinement (``order="kvq"``, ``v_side``).

On CPU, float64 unless stated:

* the V-stage statistics ``G`` / ``H`` against explicit unit-weight state responses ``u_(t,j)``;
* exhaustive W3 scoring of every greedy step of the K, V and Q stages: each traced step of a row is
  replayed, and every legal move of the row's columns (all columns on the Q / K sides, the block's on the V
  side) is scored by a direct causal pair-sum forward whose values are projected from the V codes. Best
  moves, acceptance, ``dL`` and final codes must match (GQA, padded windows that write nothing, several V
  blocks, one-sweep budgets, float16 stored weights; ``verify`` none and block);
* the V stage alone changes only V codes; a two-side order with ``v_side`` scores with the V codes' values;
* option and settings validation;
* checkpoint refinement with ``--order kvq`` (``independent`` and ``gla_readout_mse``) changes only q / k / v
  codes, on their grids, and records the V side; the held-out post-norm MSE.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
import torch.nn.functional as F

from auto_quant.kernels import gla_readout as gr
from auto_quant.kernels.gla_readout import GLAReadoutData, GLAReadoutRefiner, gla_readout_refine, reference_readout
from auto_quant.kernels.qk_refine import QKSide
from tests.test_gla_readout import _gla_checkpoint, gla_calibration  # noqa: F401  (fixture)

F64 = torch.float64


def _grid(W, maxq):
    lo, hi = W.min(1, keepdim=True).values, W.max(1, keepdim=True).values
    scale = ((hi - lo) / maxq).expand_as(W).contiguous()
    zero = torch.round(-lo / scale[:, :1]).expand_as(W).contiguous()
    return torch.clamp(torch.round(W / scale) + zero, 0, maxq).to(torch.int64), scale, zero


def _problem(seed=7, lengths=(7, 5), D=6, dk=2, dv=3, H=1, Hk=1, bits=3, storage=None):
    """Teacher (FP weights, its own inputs) and W3 student (q / k / v codes); padding writes nothing.

    Padded tokens have ``write_mask = 0`` (and ``mu = 0``); each window also has one token with ``mu = 0``
    whose write still updates the state.
    """
    gen = torch.Generator().manual_seed(seed)
    S, T = len(lengths), max(lengths)

    def r(*shape):
        return torch.randn(*shape, generator=gen, dtype=F64)

    X, Xt = r(S, T, D), r(S, T, D)
    glog = F.logsigmoid(r(S, T, Hk, dk) + 1.0)
    gt = F.logsigmoid(r(S, T, Hk, dk) + 1.0)
    mask = torch.ones(S, T, dtype=F64)
    mu = torch.ones(S, T, dtype=F64)
    for s, n in enumerate(lengths):
        mask[s, n:] = 0
        mu[s, n:] = 0
        mu[s, n // 2] = 0
    Wq, Wk, Wv = r(H * dk, D), r(Hk * dk, D), r(Hk * dv, D)
    maxq = 2 ** bits - 1
    qs = QKSide(*_grid(Wq, maxq), H, dk, storage_dtype=storage)
    ks = QKSide(*_grid(Wk, maxq), Hk, dk, storage_dtype=storage)
    vs = QKSide(*_grid(Wv, maxq), Hk, dv, storage_dtype=storage)
    scale = dk ** -0.5
    g = H // Hk
    qt = (Xt @ Wq.t()).view(S, T, H, dk)
    kt = (Xt @ Wk.t()).view(S, T, Hk, dk)
    vt = (Xt @ Wv.t()).view(S, T, Hk, dv) * mask[..., None, None]
    target = reference_readout(qt, kt.repeat_interleave(g, 2), vt.repeat_interleave(g, 2),
                               gt.repeat_interleave(g, 2), scale)
    data = GLAReadoutData(X, _values(vs, X, mask), glog, target, scale, mu, write_mask=mask)
    return qs, ks, vs, data, maxq


def _values(vs, X, mask):
    S, T, _ = X.shape
    return (X @ vs.dequant(F64).t()).view(S, T, vs.n_heads, vs.head_dim) * mask[..., None, None]


def _ref_readout(qs, ks, vs, data):
    S, T, _ = data.X.shape
    H, Hk, dk = qs.n_heads, ks.n_heads, qs.head_dim
    g = H // Hk
    q = (data.X @ qs.dequant(F64).t()).view(S, T, H, dk)
    k = (data.X @ ks.dequant(F64).t()).view(S, T, Hk, dk)
    v = _values(vs, data.X, data.write_mask)
    return reference_readout(q, k.repeat_interleave(g, 2), v.repeat_interleave(g, 2),
                             data.glog.repeat_interleave(g, 2), data.scale)


def _ref_loss(qs, ks, vs, data) -> float:
    """Eq. 1 by the explicit causal pair sum on the stored q / k / v weights."""
    o = _ref_readout(qs, ks, vs, data)
    S, T = data.X.shape[:2]
    mu = data.mu.unsqueeze(-1).expand(S, T, qs.n_heads)
    return float(((data.target - o) ** 2).sum(-1).mul(mu).sum() / (mu.sum() * vs.head_dim))


def _replay(qs, ks, vs, data, trace, maxq, tau, radius):
    """Exhaustive scoring of the kernel's traced greedy steps (as ``tests/test_gla_readout._replay``).

    Each record scores every legal move of its row in the record's columns (``cols``: a V block, or all
    columns) at the replayed state. Rows of one step write different readout entries, so scoring them one
    after another sees the state the kernel saw. Returns ``(max |dL_kernel - dL_direct|, mismatches,
    accepted per side)``; the codes end in the replayed state.
    """
    sides = {"q": qs, "k": ks, "v": vs}
    worst, mismatches, accepted = 0.0, 0, {"q": 0, "k": 0, "v": 0}
    steps = [s for s in range(-radius, radius + 1) if s]
    for rec in trace:
        sd, row = sides[rec["side"]], rec["row"]
        L0 = _ref_loss(qs, ks, vs, data)
        kernel = {(col, s): g for col, cands in rec["candidates"].items() for s, g in cands.items()}
        gains = {}
        for col in range(*rec["cols"]):
            n0 = int(sd.W_int[row, col])
            for s in steps:
                if 0 <= n0 + s <= maxq:
                    sd.W_int[row, col] = n0 + s
                    gain = _ref_loss(qs, ks, vs, data) - L0
                    if (col, s) in kernel or abs(gain) > 1e-12:
                        gains[(col, s)] = gain
            sd.W_int[row, col] = n0
        best = min(gains, key=lambda m: (gains[m], m[0], steps.index(m[1]))) if gains else None
        accept = best is not None and gains[best] < -tau
        if set(kernel) != set(gains) or rec["accepted"] != accept or (gains and (rec["col"], rec["step"]) != best):
            mismatches += 1
        worst = max([worst] + [abs(kernel[m] - gains[m]) for m in gains if m in kernel])
        if accept:
            sd.W_int[row, best[0]] += best[1]
            accepted[rec["side"]] += 1
    return worst, mismatches, accepted


def _run(qs, ks, vs, data, maxq, **kw):
    options = dict(min_int=0, max_int=maxq, radius=7, tau=1e-12, verify="none", dtype=F64, chunk=3, order="kvq",
                   v_side=vs)
    options.update(kw)
    return gla_readout_refine(qs, ks, data, **options)


CONFIGS = {
    "spec": dict(),
    "gqa": dict(H=2, Hk=1, D=5),
    "two_kv_heads": dict(H=2, Hk=2, D=5, dv=2),
    "v_blocks": dict(v_block=2),
    "one_sweep": dict(num_sweeps=1),
    "fp16_storage": dict(storage=torch.float16),
}


def _split(cfg):
    cfg = dict(cfg)
    run = {key: cfg.pop(key) for key in ("num_sweeps", "v_block") if key in cfg}
    return cfg, run


# -- V-stage statistics --------------------------------------------------------------------------


@pytest.mark.parametrize("H,Hk", [(1, 1), (2, 1), (2, 2)])
def test_v_statistics_match_explicit_unit_weight_state_responses(H, Hk):
    """``G = sum mu phi r_p`` and ``H = sum mu phi phi^T`` over the query heads of each KV head, with
    ``phi = rho q^T u``, ``u_t = D_t u_(t-1) + x_(t,j) k_t`` restarting per window (masked writes)."""
    qs, ks, vs, data, maxq = _problem(seed=3, H=H, Hk=Hk, D=5)
    data = dataclasses.replace(data, mu=data.mu + 0.5 * torch.rand(data.mu.shape, dtype=F64,
                                                                    generator=torch.Generator().manual_seed(1)))
    ref = GLAReadoutRefiner(qs, ks, data, min_int=0, max_int=maxq, dtype=F64, order="kvq", v_side=vs)
    ref._resync()
    g, dv, dk = H // Hk, vs.head_dim, qs.head_dim
    kh = ref.k.repeat_interleave(g, 2)
    gh = ref.glog.repeat_interleave(g, 2)
    cols = slice(1, 4)
    xw = data.X * data.write_mask.unsqueeze(-1)
    G_out, H_out = ref._v_statistics(kh, gh, xw[..., cols])
    S, T, _ = data.X.shape
    q = ref.q
    k = ref.k
    alpha = ref.glog.exp()
    b = cols.stop - cols.start
    G_ref = torch.zeros(Hk * dv, b, dtype=F64)
    H_ref = torch.zeros(Hk, b, b, dtype=F64)
    for s in range(S):
        u = torch.zeros(Hk, b, dk, dtype=F64)  # u[kv, j]: response of the state rows to a unit V weight
        for t in range(T):
            u = alpha[s, t].unsqueeze(1) * u + xw[s, t, cols][None, :, None] * k[s, t].unsqueeze(1)
            for h in range(H):
                kv = h // g
                phi = data.scale * u[kv] @ q[s, t, h]  # [b]
                G_ref[kv * dv:(kv + 1) * dv] += data.mu[s, t] * ref.r[s, t, h].unsqueeze(1) * phi.unsqueeze(0)
                H_ref[kv] += data.mu[s, t] * torch.outer(phi, phi)
    assert torch.allclose(G_out, G_ref, rtol=0, atol=1e-12)
    assert torch.allclose(H_out, H_ref, rtol=0, atol=1e-12)


# -- exhaustive W3 scoring ------------------------------------------------------------------------


@pytest.mark.parametrize("verify", ["none", "block"])
@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_kvq_sweep_matches_exhaustive_w3_scoring(name, verify):
    cfg, run = _split(CONFIGS[name])
    qs, ks, vs, data, maxq = _problem(**cfg)
    start = [s.W_int.clone() for s in (qs, ks, vs)]
    res = _run(qs, ks, vs, data, maxq, verify=verify, trace=True, **run)
    final = [s.W_int.clone() for s in (qs, ks, vs)]
    assert [s["side"] for s in res["sides"]] == ["k", "v", "q"]
    # the trace runs K, then V, then Q
    order = [r["side"] for r in res["trace"]]
    assert order == sorted(order, key="kvq".index)
    for side, codes in zip((qs, ks, vs), start):
        side.W_int.copy_(codes)
    assert abs(res["loss_before"] - _ref_loss(qs, ks, vs, data)) < 1e-12
    worst, mismatches, accepted = _replay(qs, ks, vs, data, res["trace"], maxq, 1e-12, 7)
    assert mismatches == 0 and worst < 1e-10
    assert all(torch.equal(side.W_int, codes) for side, codes in zip((qs, ks, vs), final))
    assert accepted == {side: res["stats"][side]["accepted"] for side in "qkv"}
    assert accepted["v"] > 0
    assert res["loss_after"] < res["loss_before"]
    assert abs(res["loss_after"] - _ref_loss(qs, ks, vs, data)) < 1e-12
    assert all(abs(side["drift"]) < 1e-11 for side in res["sides"])
    if verify == "block":
        assert res["stats"]["v"]["block_rollbacks"] == 0 and res["stats"]["v"]["deployed_forwards"] > 0
        assert all(abs(side["block_tracked_gap"]) < 1e-11 for side in res["sides"])
    block = run.get("v_block", gr.DEFAULT_V_BLOCK)
    v_records = [r for r in res["trace"] if r["side"] == "v"]
    assert {r["cols"] for r in v_records} <= {(j, min(j + block, qs.W_int.shape[1]))
                                              for j in range(0, qs.W_int.shape[1], block)}
    assert res["v_block"] == block


def test_v_stage_alone_changes_only_v_codes_and_q_scores_with_the_committed_values():
    qs, ks, vs, data, maxq = _problem(seed=11, H=2, Hk=1, D=5)
    q0, k0, v0 = qs.W_int.clone(), ks.W_int.clone(), vs.W_int.clone()
    res = _run(qs, ks, vs, data, maxq, order="v")
    assert torch.equal(qs.W_int, q0) and torch.equal(ks.W_int, k0) and not torch.equal(vs.W_int, v0)
    assert abs(res["loss_after"] - _ref_loss(qs, ks, vs, data)) < 1e-12
    v1 = vs.W_int.clone()
    # A Q-only run with v_side reads the committed V codes' values (not data.v of the start codes).
    res_q = _run(qs, ks, vs, data, maxq, order="q")
    assert torch.equal(vs.W_int, v1)
    assert abs(res_q["loss_before"] - res["loss_after"]) < 1e-12
    assert abs(res_q["loss_after"] - _ref_loss(qs, ks, vs, data)) < 1e-12


def test_float32_block_run_lowers_the_deployed_loss():
    qs, ks, vs, data, maxq = _problem(seed=5, H=2, Hk=1, D=8, lengths=(16, 12))
    data32 = dataclasses.replace(data, **{f.name: getattr(data, f.name).float() for f in dataclasses.fields(data)
                                         if torch.is_tensor(getattr(data, f.name))})
    before = _ref_loss(qs, ks, vs, data)
    res = gla_readout_refine(qs, ks, data32, min_int=0, max_int=maxq, radius=2, dtype=torch.float32, order="kvq",
                             v_side=vs, v_block=3)
    assert res["stats"]["v"]["code_changes"] > 0
    assert _ref_loss(qs, ks, vs, data) < before


# -- validation --------------------------------------------------------------------------------------


def test_kvq_options_are_validated():
    qs, ks, vs, data, maxq = _problem()
    base = dict(min_int=0, max_int=maxq, order="kvq", v_side=vs)
    with pytest.raises(ValueError):
        GLAReadoutRefiner(qs, ks, data, min_int=0, max_int=maxq, order="kvq")  # no v_side
    bad_side = QKSide(vs.W_int[:-1].clone(), vs.scale[:-1].clone(), vs.zero[:-1].clone(), 1, 2)
    for bad in (dict(readout_metric="postnorm"), dict(verify="code"), dict(v_block=0), dict(v_side=bad_side),
                dict(state_lambda=0.1)):
        with pytest.raises(ValueError):
            GLAReadoutRefiner(qs, ks, data, **dict(base, **bad))
    with pytest.raises(ValueError):
        GLAReadoutRefiner(qs, ks, dataclasses.replace(data, write_mask=data.write_mask[:, :-1]), **base)
    GLAReadoutRefiner(qs, ks, data, **base)
    GLAReadoutRefiner(qs, ks, data, **dict(base, verify="none", v_block=1))


def test_kvq_settings_are_validated():
    from auto_quant.calibration import gla_refinement as glr
    from auto_quant.kernels.qk_refine import resolve_gla_options

    for bad in (dict(order="kvq", readout_metric="postnorm"), dict(order="kvq", verify="code"),
                dict(mode=gr.GLA_STATE_OBJECTIVE, order="kvq", state_lambda=0.1),
                dict(mode="gla_exact_postnorm", order="kvq"), dict(order="kvq", v_block=0), dict(order="vkq")):
        with pytest.raises(ValueError):
            glr._check_settings(glr.GLARefineSettings(**bad))
    glr._check_settings(glr.GLARefineSettings(order="kvq"))
    glr._check_settings(glr.GLARefineSettings(order="kvq", verify="none", weighting="rmsnorm"))
    glr._check_settings(glr.GLARefineSettings(mode="independent", order="kvq"))
    with pytest.raises(ValueError):  # the pipeline keeps the two-side orders
        resolve_gla_options("gla_readout_mse", order="kvq")


# -- checkpoint refinement -----------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["independent", "gla_readout_mse"])
def test_kvq_checkpoint_refinement_changes_only_qkv_codes_on_the_grid(tmp_path, gla_calibration, mode):  # noqa: F811
    from auto_quant.calibration import gla_refinement as glr
    from auto_quant.kernels.requant import _recover_w_int

    fp, ptq, quantizers = _gla_checkpoint(tmp_path)
    out = tmp_path / mode
    settings = glr.GLARefineSettings(mode=mode, order="kvq", nsamples=3, seqlen=16, rounds=2, min_gain_eps=0.0,
                                     v_block=8)
    result = glr.refine_gla_checkpoint(str(fp), str(ptq), str(out), settings, "cpu", log=lambda _: None)
    before, after = glr.load_checkpoint_tensors(ptq), glr.load_checkpoint_tensors(out)
    changed = [k for k in before if not torch.equal(before[k], after[k])]
    assert changed and all(k.endswith(("attn.q_proj.weight", "attn.k_proj.weight", "attn.v_proj.weight"))
                           for k in changed)
    assert any(k.endswith("attn.v_proj.weight") for k in changed)
    for key in changed:
        q = quantizers[key[: -len(".weight")]]
        codes = _recover_w_int(after[key], q)
        scale, zero = q.expanded_params(codes.shape[1])
        assert torch.equal((codes - zero) * scale, after[key])
    assert set(result["refinement_breakdown_s"]) >= {"q", "k", "v"}
    for layer in result["per_layer"]:
        assert set(layer["code_changes"]) == {"q", "k", "v"}
        if mode == "gla_readout_mse":  # block verification: the deployed readout MSE never rises
            assert layer["calib_readout_mse_after"] < layer["calib_readout_mse_before"]
            kernel = layer["kernel"]
            assert kernel["order"] == "kvq" and kernel["v_block"] == 8
            assert [s["side"] for s in kernel["sides"]] == ["k", "v", "q"]
            assert kernel["stats"]["v"]["code_changes"] == layer["code_changes"]["v"]
        else:
            assert layer["v_moves"] >= 0
    assert sum(layer["code_changes"]["v"] for layer in result["per_layer"]) > 0
    windows = [torch.randint(3, 64, (1, 16), generator=torch.Generator().manual_seed(9)) for _ in range(2)]
    held = glr.heldout_gla_metrics(str(fp), str(out), windows, "cpu")
    assert held["heldout_postnorm_readout_mse"] > 0 and len(held["per_layer_postnorm_readout_mse"]) == 2
    same = glr.heldout_gla_metrics(str(fp), str(fp), windows, "cpu")
    assert same["heldout_postnorm_readout_mse"] == 0
