"""Independent FP64 masked-attention oracles for the full Q/K objectives."""
import math

import pytest
import torch

from auto_quant.kernels.qk_attention import AttentionState, exact_row_delta, masked_log_probs
from auto_quant.kernels.qk_refine import alternating_qk_refine
from tests.test_qk_refine import DT, _direct_vectors, _make_problem, _mask, _sides


def direct(P, qcodes, kcodes, objective, scaling=None, additive=None):
    q, k = _direct_vectors(P, qcodes, kcodes)
    k = k.repeat_interleave(P.Hq // P.Hk, dim=1)
    scale = P.h ** -0.5 if scaling is None else scaling
    z = q @ k.transpose(-1, -2) * scale
    zt = P.teacher_logits * scale
    mask = _mask(P).expand_as(z).clone()
    if additive is not None:
        mask &= torch.isfinite(additive)
        bias = additive.masked_fill(~torch.isfinite(additive), 0)
        z, zt = z + bias, zt + bias
    rows = mask.any(-1)
    z = z.masked_fill(~mask, -torch.inf)[rows]
    zt = zt.masked_fill(~mask, -torch.inf)[rows]
    lp, lt = z.log_softmax(-1), zt.log_softmax(-1)
    if objective == "attention_kl":
        return (lt.exp() * (lt - lp).nan_to_num()).sum() / rows.sum()
    return 0.5 * (lp.exp() - lt.exp()).square().sum() / rows.sum()


@pytest.mark.parametrize("objective", ["attention_kl", "attention_prob_mse"])
@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("side", ["q", "k"])
def test_deltas_and_derivatives_match_direct_fp64(objective, norm, side):
    valid = torch.tensor([[0, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    P = _make_problem(52, S=2, T=5, d=3, h=4, Hq=4, Hk=2, norm=norm, valid=valid, window=3)
    q, k, c = _sides(P)
    c.scaling = 0.37
    additive = torch.zeros(1, P.Hq, P.T, P.T, dtype=DT)
    additive[:, :, 3, 1] = -torch.inf
    additive[:, :, 4, 2] = -0.8
    c.attention_mask = additive
    state = AttentionState(q, k, c, objective, dtype=DT, tile=2)
    row, columns = 2, [0, 2]
    base = direct(P, q.W_int, k.W_int, objective, c.scaling, additive)
    assert state.initial[objective] == pytest.approx(float(base), abs=1e-12)
    active = q if side == "q" else k
    codes = active.W_int[row, columns] + torch.tensor([-1, 1], dtype=DT)
    candidate = state.candidate(side, row, columns, codes)
    exact = state.delta(side, row, candidate[0])
    qc, kc = q.W_int.clone(), k.W_int.clone()
    (qc if side == "q" else kc)[row, columns] = codes
    expected = direct(P, qc, kc, objective, c.scaling, additive) - base
    assert exact == pytest.approx(float(expected), abs=3e-12)
    # Compare gradient and Fisher/GN matrix to an independent autograd Jacobian.
    def distributions(weight_step):
        codes_new = active.W_int.clone()
        codes_new[row, columns] += weight_step / active.scale[row, columns]
        qv, kv = _direct_vectors(P, codes_new if side == "q" else q.W_int,
                                 codes_new if side == "k" else k.W_int)
        z = qv @ kv.repeat_interleave(P.Hq // P.Hk, 1).transpose(-1, -2) * c.scaling
        mask = _mask(P).expand_as(z) & torch.isfinite(additive)
        z = z + additive.masked_fill(~torch.isfinite(additive), 0)
        return z.masked_fill(~mask, -torch.inf)[mask.any(-1)].softmax(-1)
    zero = torch.zeros(len(columns), dtype=DT, requires_grad=True)
    ps = distributions(zero)
    J = torch.autograd.functional.jacobian(distributions, zero)
    if objective == "attention_prob_mse":
        expected_H = torch.einsum("rub,ruc->bc", J, J) / ps.shape[0]
    else:
        expected_H = torch.einsum("ru,rub,ruc->bc", torch.where(ps > 0, 1 / ps, 0), J, J) / ps.shape[0]
    def loss(a):
        new = active.W_int.clone()
        new[row, columns] += a / active.scale[row, columns]
        return direct(P, new if side == "q" else q.W_int, new if side == "k" else k.W_int,
                      objective, c.scaling, additive)
    expected_g = torch.autograd.functional.jacobian(loss, zero)
    g, H = state.statistics(side, row, columns)
    torch.testing.assert_close(g, expected_g, atol=2e-11, rtol=2e-10)
    torch.testing.assert_close(H, expected_H, atol=2e-11, rtol=2e-10)
    # Staging and scoring did not alter either cache or codes.
    assert torch.equal(q.W_int, P.q_codes) and torch.equal(k.W_int, P.k_codes)
    state.commit(side, row, columns, codes, candidate)
    qv, kv = _direct_vectors(P, q.W_int, k.W_int)
    torch.testing.assert_close(state.y["q"], qv.transpose(0, 1))
    torch.testing.assert_close(state.y["k"], kv.transpose(0, 1))


@pytest.mark.parametrize("objective", ["attention_kl", "attention_prob_mse"])
def test_constant_logit_perturbation_is_free(objective):
    z = torch.tensor([[9., -8., 3.], [1., 2., 3.]], dtype=DT)
    mask = torch.tensor([[1, 1, 0], [0, 0, 0]], dtype=torch.bool)
    lp, p, _ = masked_log_probs(z, mask)
    pt = masked_log_probs(-z, mask)[1]
    delta = exact_row_delta(lp, pt, torch.full_like(z, 1e8), objective)
    torch.testing.assert_close(delta, torch.zeros(2, dtype=DT), atol=1e-15, rtol=0)


@pytest.mark.parametrize("objective", ["attention_kl", "attention_prob_mse"])
def test_scalar_selected_codes_match_exhaustive_oracle(objective):
    P = _make_problem(61, S=2, T=4, d=2, h=2, Hq=2, Hk=1, norm=True)
    q, k, c = _sides(P)
    expected = {"q": q.W_int.clone(), "k": k.W_int.clone()}
    for name in ("q", "k"):
        for row in range(expected[name].shape[0]):
            for col in range(P.d):
                original = float(expected[name][row, col])
                best_m, best = 0, float(direct(P, expected["q"], expected["k"], objective))
                for m in (-1, 1):
                    if not P.min_int <= original + m <= P.max_int:
                        continue
                    expected[name][row, col] = original + m
                    loss = float(direct(P, expected["q"], expected["k"], objective))
                    if loss < best - 1e-12:
                        best_m, best = m, loss
                expected[name][row, col] = original + best_m
    # Block acceptance with one-column blocks enumerates every legal code exactly.
    result = alternating_qk_refine(q, k, c, objective=objective, min_int=P.min_int, max_int=P.max_int,
                                  radius=1, rounds=1, block=1, dtype=DT, tile=2, acceptance="block")
    torch.testing.assert_close(q.W_int, expected["q"], atol=0, rtol=0)
    torch.testing.assert_close(k.W_int, expected["k"], atol=0, rtol=0)
    assert result["objective_after"] <= result["objective_before"]


@pytest.mark.parametrize("objective", ["attention_kl", "attention_prob_mse"])
def test_rejected_blocks_restore_state_before_scalar_fallback(monkeypatch, objective):
    P = _make_problem(72, S=2, T=5, d=3, h=2, Hq=2, Hk=1, norm=True)
    q, k, c = _sides(P)
    original_delta = AttentionState.delta
    seen = []
    # Force the first nonzero proposed block to be rejected; smaller proposals
    # then use the unmodified state. Direct recomputation checks every real score.
    def rejected_first(self, name, row, candidate):
        expected = float(direct(P, q.W_int, k.W_int, objective))
        assert self.metrics()[objective] == pytest.approx(expected, abs=1e-11)
        value = original_delta(self, name, row, candidate)
        seen.append(value)
        return math.inf if len(seen) == 1 else value
    monkeypatch.setattr(AttentionState, "delta", rejected_first)
    result = alternating_qk_refine(q, k, c, objective=objective, min_int=0, max_int=P.max_int,
                                  radius=1, rounds=2, block=3, dtype=DT, tile=2, max_displacement=1,
                                  acceptance="block")
    assert result["counts"]["rejected_blocks"] >= 1
    assert result["counts"]["scalar_enumerations"] > 0
    assert (q.W_int - P.q_codes).abs().max() <= 1
    assert (k.W_int - P.k_codes).abs().max() <= 1
    assert result["objective_after"] == pytest.approx(float(direct(P, q.W_int, k.W_int, objective)), abs=1e-11)
    assert result["objective_after"] <= result["objective_before"]


def test_rejected_sweep_refreshes_both_projection_caches():
    P = _make_problem(64, S=1, T=4, d=2, h=2, Hq=2, Hk=1)
    q, k, c = _sides(P)
    result = alternating_qk_refine(q, k, c, objective="attention_kl", min_int=0, max_int=P.max_int,
                                  radius=1, rounds=1, block=2, dtype=DT, guard=lambda _: False)
    assert torch.equal(q.W_int, P.q_codes) and torch.equal(k.W_int, P.k_codes)
    assert result["objective_after"] == pytest.approx(result["objective_before"], abs=1e-12)


@pytest.mark.parametrize("side", ["q", "k"])
def test_saved_weight_rounding_is_in_exact_candidate(side):
    from auto_quant.kernels.qk_refine import project_side
    P = _make_problem(18, S=2, T=4, d=3, h=2, Hq=2, Hk=1, norm=True)
    q, k, c = _sides(P)
    q.storage_dtype = k.storage_dtype = torch.bfloat16
    state = AttentionState(q, k, c, "attention_prob_mse", dtype=DT, tile=2)
    active = q if side == "q" else k
    row, columns = 0, [0, 2]
    original = active.W_int[row, columns].clone()
    codes = original + torch.tensor([-1, 1], dtype=DT)
    candidate = state.candidate(side, row, columns, codes)
    delta = state.delta(side, row, candidate[0])
    before = state.initial["attention_prob_mse"]
    active.W_int[row, columns] = codes
    direct_y, direct_raw = project_side(active, c.X, c.cos, c.sin, DT)
    torch.testing.assert_close(candidate[0], direct_y[0], atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(candidate[1], direct_raw[0], atol=1e-13, rtol=1e-13)
    state.refresh()
    assert state.metrics()["attention_prob_mse"] - before == pytest.approx(delta, abs=2e-13)


def test_exact_budget_never_commits_partial_scalar_enumeration():
    P = _make_problem(92, S=1, T=3, d=2, h=2, Hq=2, Hk=1)
    q, k, c = _sides(P)
    result = alternating_qk_refine(q, k, c, objective="attention_kl", min_int=0, max_int=P.max_int,
                                  radius=2, rounds=1, block=1, dtype=DT, exact_budget=1, proposal_budget=4,
                                  acceptance="block")
    assert result["counts"]["budget_skipped_scalar_enumerations"] > 0
    assert torch.equal(q.W_int, P.q_codes) and torch.equal(k.W_int, P.k_codes)


def _full_distributed_worker(rank, init_file, output, objective, empty):
    import torch.distributed as dist
    from tests.test_qk_joint_pipeline import _kernel_problem, _shard
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    try:
        q, k, c = _kernel_problem(d=4, h=2, Hq=2, Hk=1)
        bounds = ((0, 4), (4, 4)) if empty else ((0, 2), (2, 4))
        def summed(t):
            value = t.clone()
            dist.all_reduce(value)
            return value
        result = alternating_qk_refine(q, k, _shard(c, *bounds[rank]), objective=objective,
            min_int=-8, max_int=7, radius=1, rounds=1, block=2, dtype=DT,
            proposal_budget=4, exact_budget=32, reduce=summed)
        torch.save(dict(q=q.W_int, k=k.W_int, objective_after=result["objective_after"]), f"{output}_{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("objective", ["attention_kl", "attention_prob_mse"])
@pytest.mark.parametrize("empty", [False, True])
def test_full_objectives_distributed_match_union(tmp_path, objective, empty):
    import torch.multiprocessing as mp
    from tests.test_qk_joint_pipeline import _kernel_problem
    mp.spawn(_full_distributed_worker, args=(str(tmp_path / "init"), str(tmp_path / "res"), objective, empty),
             nprocs=2, join=True)
    q, k, c = _kernel_problem(d=4, h=2, Hq=2, Hk=1)
    result = alternating_qk_refine(q, k, c, objective=objective, min_int=-8, max_int=7, radius=1,
                                  rounds=1, block=2, dtype=DT, proposal_budget=4, exact_budget=32)
    for rank in (0, 1):
        value = torch.load(tmp_path / f"res_{rank}.pt", weights_only=True)
        assert torch.equal(q.W_int, value["q"]) and torch.equal(k.W_int, value["k"])
        assert result["objective_after"] == pytest.approx(value["objective_after"], abs=1e-12)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
@pytest.mark.parametrize("objective", ["attention_kl", "attention_prob_mse"])
def test_mps_proposals_with_cpu_fp64_acceptance(objective):
    P = _make_problem(36, S=2, T=5, d=4, h=2, Hq=2, Hk=1, norm=True)
    q, k, c = _sides(P)
    for side in (q, k):
        for key in ("W_int", "scale", "zero", "bias", "norm_weight"):
            value = getattr(side, key)
            if value is not None:
                setattr(side, key, value.float().to("mps"))
    for key in ("X", "q_ref", "k_ref", "cos", "sin"):
        value = getattr(c, key)
        if value is not None:
            setattr(c, key, value.float().to("mps"))
    result = alternating_qk_refine(q, k, c, objective=objective, min_int=0, max_int=P.max_int, radius=1,
                                  rounds=1, block=2, proposal_budget=4, exact_budget=32, tile=3)
    assert result["acceptance_probability_dtype"] == "float64 on CPU"
    assert math.isfinite(result["objective_after"])
    assert result["objective_after"] <= result["objective_before"] + 1e-10
