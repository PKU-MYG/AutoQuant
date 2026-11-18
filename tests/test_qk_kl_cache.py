"""Cached attention-KL scoring and the relative minimum decrease (CPU FP64, tiny problems).

* cached scoring (Q central-moment brackets, packed exact K / fallback
  steps) takes exactly the decisions of direct scoring: GQA, padding,
  windows, additive masks, attention scaling, storage-dtype rounding, both
  moment orders, with and without ``min_gain_eps``;
* every Q bracket holds the oracle step, through interval and exact
  commits and on zero-range rows; packed K steps equal the direct scorer,
  including the log-sum-exp branch for large tilts;
* equality at ``-tau`` rejects; a straddling bracket is resolved exactly;
* ``tau = max(accept_atol, min_gain_eps * L_A / D_A)`` with ``L_A`` the
  oracle mean KL of the affected heads at the latest committed codes;
* memory / RMSNorm fallbacks, sweep rollback and data-parallel runs keep the
  direct decisions; option conflicts raise before any loading.
"""

from __future__ import annotations

import copy
import math
import sys
from unittest.mock import patch

import pytest
import torch

from auto_quant.calibration import qk_phase2
from auto_quant.kernels.qk_attention import AttentionState
from auto_quant.kernels.qk_kl_cache import SMALL_TILT, ChannelCache
from auto_quant.kernels.qk_refine import alternating_qk_refine, resolve_qk_objective
from tests.test_qk_full_attention import direct
from tests.test_qk_refine import DT, _direct_vectors, _make_problem, _mask, _sides

ATOL = 1e-12
VALID = torch.tensor([[0, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)


def _problem(seed=7, **kw):
    options = dict(S=2, T=7, d=5, h=4, Hq=4, Hk=2, valid=VALID, window=5)
    options.update(kw)
    return _make_problem(seed, **options)


def _additive(P):
    additive = torch.zeros(1, P.Hq, P.T, P.T, dtype=DT)
    additive[:, :, 3, 1] = -torch.inf
    additive[:, :, 5, 2] = -0.8
    additive[:, 1, 6, 4] = 0.6
    return additive


def _configure(case, P):
    def apply(q, k, c):
        if case == "additive_mask_scaling":
            c.attention_mask = _additive(P)
            c.scaling = 0.37
        elif case == "bf16_storage":
            q.storage_dtype = k.storage_dtype = torch.bfloat16
    return apply


def _run(P, configure=None, **options):
    q, k, c = _sides(P)
    if configure is not None:
        configure(q, k, c)
    trace = []
    result = alternating_qk_refine(q, k, c, objective="attention_kl", min_int=P.min_int, max_int=P.max_int,
                                  radius=2, rounds=2, block=4, dtype=DT, tile=2, trace=trace, **options)
    decisions = [(r["side"], r["row"], tuple(r["columns"]), tuple(r["code_offsets"]), r["accepted"]) for r in trace]
    return q.W_int.clone(), k.W_int.clone(), result, trace, decisions


def _head_losses(P, q_codes, k_codes):
    """Oracle KL summed per query head, and the global number of valid query/head rows."""
    q, k = _direct_vectors(P, q_codes, k_codes)
    k = k.repeat_interleave(P.Hq // P.Hk, dim=1)
    z = q @ k.transpose(-1, -2) * P.h ** -0.5
    zt = P.teacher_logits * P.h ** -0.5
    mask = _mask(P).expand_as(z)
    lp = z.masked_fill(~mask, -torch.inf).log_softmax(-1)
    lt = zt.masked_fill(~mask, -torch.inf).log_softmax(-1)
    kl = (lt.exp() * (lt - lp)).masked_fill(~mask, 0)
    return kl.sum((0, 2, 3)), int(mask.any(-1).sum())


# -- equivalence with direct scoring -----------------------------------------------------------


@pytest.mark.parametrize("case", ["gqa_padding_window", "additive_mask_scaling", "bf16_storage"])
@pytest.mark.parametrize("order", [4, 6])
@pytest.mark.parametrize("rho", [0.0, 0.2])
def test_cached_scoring_takes_the_direct_decisions(case, order, rho):
    P = _problem(11)
    reference = _run(P, _configure(case, P), scoring="direct", min_gain_eps=rho)
    cached = _run(P, _configure(case, P), scoring="cached", q_moment_order=order, min_gain_eps=rho)
    assert cached[4] == reference[4]  # every proposal, every decision, in order
    assert torch.equal(cached[0], reference[0]) and torch.equal(cached[1], reference[1])
    assert cached[2]["objective_after"] == pytest.approx(reference[2]["objective_after"], abs=1e-12)
    stats = cached[2]["cache"]
    assert cached[2]["scoring"] == "cached" and cached[2]["q_moment_order"] == order
    assert stats["builds"]["q"] > 0 and stats["builds"]["k"] > 0 and not stats["fallbacks"]
    assert stats["direct_evaluations"] == cached[2]["counts"]["exact_evaluations"] == 0
    assert stats["interval_accepts"] + stats["interval_rejects"] > 0 and stats["cached_exact_evaluations"] > 0
    assert cached[2]["strict_descent_every_code"]
    committed = cached[2]["committed_updates"]
    assert committed["max_certified_delta"] < -ATOL
    assert abs(committed["accounting_error"]) <= committed["accounting_tolerance"] + 1e-12
    for r in cached[3]:  # bracket-only decisions carry no exact value; the others do
        assert math.isnan(r["exact"]) == (r["decided_by"] == "interval")
        assert r["decided_by"] in (("interval", "cached_exact") if r["side"] == "q" else ("cached_exact",))


def test_default_scoring_is_cached_and_matches_direct():
    P = _problem(3)
    default = _run(P)
    assert default[2]["scoring"] == "cached" and default[2]["q_moment_order"] == 4
    assert default[2]["min_gain_eps"] == 0.0
    assert default[4] == _run(P, scoring="direct")[4]


# -- the Q bracket and exact packed steps ------------------------------------------------------


def _oracle(P, q_codes, k_codes):
    return float(direct(P, q_codes, k_codes, "attention_kl"))


@pytest.mark.parametrize("order", [4, 6])
def test_q_bracket_holds_the_exact_step_through_commits(order):
    P = _problem(21)
    q, k, c = _sides(P)
    state = AttentionState(q, k, c, "attention_kl", dtype=DT, tile=2)
    row = 5
    cache = ChannelCache(state, "q", row, order=order, keep_pairs=True, need_loss=False)
    # Query 0 sees only key 0, and padded query 0 of sequence 0 sees nothing: zero-range rows.
    assert bool((cache.C[:, 0] == 0).all())
    codes = P.q_codes.clone()
    current = _oracle(P, codes, P.k_codes)
    rng = torch.Generator().manual_seed(0)
    commits = {"interval": 0, "cached_exact": 0}
    for step in range(16):
        col = step % P.d
        legal = [m for m in (-2, -1, 1, 2) if P.min_int <= codes[row, col] + m <= P.max_int]
        m = legal[int(torch.randint(len(legal), (1,), generator=rng))]
        new = codes.clone()
        new[row, col] += m
        truth = _oracle(P, new, P.k_codes) - current
        x = c.X[:, :, col].to(DT)
        a = state.stored_step("q", row, col, codes[row, col], new[row, col])
        lin, lo, hi, pad = cache.bracket(x * a)
        lower, upper = lin + lo - cache.inc_hi - pad, lin + hi - cache.inc_lo + pad
        assert lower <= truth <= upper
        exact = cache.exact_step(x * a)[0]
        assert exact == pytest.approx(truth, abs=1e-13)
        if step % 4 == 3:
            continue  # leave the incumbent unchanged
        # Commit through either path, including loss-raising moves: later brackets
        # must account for every earlier commit since the anchor.
        if step % 2:
            tau_of = lambda _: -math.inf  # noqa: E731 - certified by the bracket
            expected = "interval"
        else:
            if not exact < upper:
                continue
            tau_of = lambda _: -0.5 * (exact + upper)  # noqa: E731 - bracket straddles -tau
            expected = "cached_exact"
        decision = cache.decide(x, a, tau_of, direct=lambda: pytest.fail("pairs are cached"))
        assert decision.accepted and decision.decided_by == expected
        cache.commit()
        commits[expected] += 1
        codes, current = new, current + truth
        if expected == "cached_exact":
            assert cache.phi == pytest.approx(current - _oracle(P, P.q_codes, P.k_codes), abs=1e-13)
    assert min(commits.values()) > 0


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
def test_packed_k_steps_match_the_direct_scorer_including_large_tilts(storage):
    P = _problem(5)
    q, k, c = _sides(P)
    row = 2  # KV head 0, shared by query heads 0 and 1
    k.scale = k.scale.clone()
    k.scale[row] *= 40  # large stored steps: tilts beyond the expm1 range
    q.storage_dtype = k.storage_dtype = storage
    c.attention_mask = _additive(P)
    state = AttentionState(q, k, c, "attention_kl", dtype=DT, tile=2)
    cache = ChannelCache(state, "k", row, order=4, keep_pairs=True, need_loss=True)
    assert cache.loss0 == pytest.approx(state.affected_loss("k", row), abs=1e-15)
    tilts = []
    for col in range(P.d):
        for m in (-1, 1):
            new = k.W_int[row, col:col + 1] + m
            if not P.min_int <= float(new) <= P.max_int:
                continue
            reference = state.delta("k", row, state.candidate("k", row, [col], new)[0])
            a = state.stored_step("k", row, col, k.W_int[row, col], new)
            shift = c.X[:, :, col].to(DT) * a
            tilts.append(float((cache.cap * shift.abs()).max()))
            assert cache.exact_step(shift)[0] == pytest.approx(reference, abs=1e-13)
    assert max(tilts) > SMALL_TILT > min(tilts)
    assert cache.counts["logsumexp_evaluations"] > 0


def test_threshold_equality_rejects_and_straddling_brackets_are_scored_exactly():
    P = _problem(9)
    q, k, c = _sides(P)
    state = AttentionState(q, k, c, "attention_kl", dtype=DT, tile=2)
    kcache = ChannelCache(state, "k", 1, order=4, keep_pairs=True, need_loss=False)
    for col in range(P.d):
        for m in (-1, 1):
            new = k.W_int[1, col] + m
            if not P.min_int <= float(new) <= P.max_int:
                continue
            x = c.X[:, :, col].to(DT)
            a = state.stored_step("k", 1, col, k.W_int[1, col], new)
            step = kcache.exact_step(x * a)[0]
            if step < 0:
                break
        else:
            continue
        break
    assert step < 0
    tie = kcache.decide(x, a, lambda _: -step, direct=lambda: pytest.fail("pairs are cached"))
    assert not tie.accepted and tie.exact == step and tie.decided_by == "cached_exact"
    below = kcache.decide(x, a, lambda _: -step * (1 - 1e-6), direct=lambda: pytest.fail("pairs are cached"))
    assert below.accepted

    qcache = ChannelCache(state, "q", 6, order=4, keep_pairs=True, need_loss=False)
    x = c.X[:, :, 1].to(DT)
    a = state.stored_step("q", 6, 1, q.W_int[6, 1], q.W_int[6, 1] + 1)
    lin, lo, hi, pad = qcache.bracket(x * a)
    middle = lin + 0.5 * (lo + hi)
    decision = qcache.decide(x, a, lambda _: -middle, direct=lambda: pytest.fail("pairs are cached"))
    assert decision.decided_by == "cached_exact" and decision.lower < middle < decision.upper
    assert decision.accepted == (decision.exact < middle)


def test_moment_cache_without_pairs_resolves_inconclusive_moves_directly():
    P = _problem(9)
    q, k, c = _sides(P)
    state = AttentionState(q, k, c, "attention_kl", dtype=DT, tile=2)
    cache = ChannelCache(state, "q", 6, order=4, keep_pairs=False, need_loss=False)
    assert not cache.pairs and cache.pair_bytes == 0
    x = c.X[:, :, 1].to(DT)
    new = q.W_int[6, 1:2] + 1
    a = state.stored_step("q", 6, 1, q.W_int[6, 1], new)
    reference = state.delta("q", 6, state.candidate("q", 6, [1], new)[0])
    calls = []

    def scorer():
        calls.append(1)
        return None, reference, None

    lin, lo, hi, _ = cache.bracket(x * a)
    decision = cache.decide(x, a, lambda _: -(lin + 0.5 * (lo + hi)), direct=scorer)
    assert calls == [1] and decision.decided_by == "direct" and decision.exact == reference


# -- the relative minimum decrease ----------------------------------------------------------------


@pytest.mark.parametrize("scoring", ["cached", "direct"])
def test_relative_threshold_follows_the_min_gain_eps_rule(scoring):
    P = _problem(7)
    rho = 0.2
    q_codes, k_codes, result, trace, _ = _run(P, scoring=scoring, min_gain_eps=rho)
    codes = {"q": P.q_codes.clone(), "k": P.k_codes.clone()}
    current = _oracle(P, codes["q"], codes["k"])
    width, rep = P.h * P.d, P.Hq // P.Hk
    blocked = 0
    for r in trace:
        per_head, rows = _head_losses(P, codes["q"], codes["k"])
        head = r["row"] // P.h
        heads = [head] if r["side"] == "q" else list(range(head * rep, (head + 1) * rep))
        tau = max(ATOL, rho * float(per_head[heads].sum()) / rows / width)
        (col,), (m,) = r["columns"], r["code_offsets"]
        trial = {name: value.clone() for name, value in codes.items()}
        trial[r["side"]][r["row"], col] += m
        step = _oracle(P, trial["q"], trial["k"]) - current
        if r["decided_by"] == "interval":  # tau of the bracketed L_A: accept vs tau_high, reject vs tau_low
            assert (r["tau"] >= tau - 1e-15) if r["accepted"] else (r["tau"] <= tau + 1e-15)
        else:
            assert r["tau"] == pytest.approx(tau, rel=1e-9, abs=1e-18)
        assert r["accepted"] == (step < -tau)
        blocked += (not r["accepted"]) and step < -ATOL
        if r["accepted"]:
            codes, current = trial, current + step
    assert blocked > 0  # the relative threshold rejected some loss-lowering codes
    assert torch.equal(codes["q"], q_codes) and torch.equal(codes["k"], k_codes)
    assert result["min_gain_eps"] == rho and result["committed_updates"]["max_certified_delta"] < -ATOL


def test_relative_threshold_applies_to_block_acceptance():
    P = _problem(7)
    q, k, c = _sides(P)
    trace = []
    alternating_qk_refine(q, k, c, objective="attention_kl", acceptance="block", min_gain_eps=0.5,
                          min_int=P.min_int, max_int=P.max_int, radius=2, rounds=1, block=4, dtype=DT,
                          tile=2, trace=trace)
    blocks = [r for r in trace if r["kind"] == "block"]
    assert blocks and all(r["tau"] > ATOL for r in blocks)
    assert all(r["exact"] < -r["tau"] for r in blocks if r["accepted"])
    assert any(not r["accepted"] and r["exact"] < -ATOL for r in blocks)


# -- fallbacks, rollback, data parallel -------------------------------------------------------


def test_memory_budget_falls_back_without_changing_decisions():
    P = _problem(11)
    reference = _run(P, scoring="direct")
    small = _run(P, scoring="cached", cache_mb=1e-9)
    assert small[4] == reference[4]
    stats = small[2]["cache"]
    assert stats["fallbacks"]["memory"] > 0 and stats["fallbacks"]["memory_q_pairs"] > 0
    assert stats["builds"]["k"] == 0 and stats["pair_cache_builds"]["q"] == 0 and stats["builds"]["q"] > 0
    # Inconclusive Q brackets and every K proposal went to the direct scorer.
    assert stats["direct_evaluations"] > 0 and stats["cached_exact_evaluations"] == 0
    assert small[2]["counts"]["exact_evaluations"] > stats["direct_evaluations"]


def test_rmsnorm_channels_fall_back_to_direct_scoring():
    """Q/K RMSNorm (Qwen3) makes the logits nonlinear in the code: every channel scores directly."""
    P = _problem(11, norm=True)
    reference = _run(P, scoring="direct")
    cached = _run(P, scoring="cached")
    assert cached[4] == reference[4] and len(cached[4]) > 0
    assert torch.equal(cached[0], reference[0]) and torch.equal(cached[1], reference[1])
    stats = cached[2]["cache"]
    assert stats["fallbacks"] == {"rmsnorm": stats["fallbacks"]["rmsnorm"]} and stats["fallbacks"]["rmsnorm"] > 0
    assert stats["builds"] == {"q": 0, "k": 0} and cached[2]["timers"]["cache_build"] == 0
    assert all(r["decided_by"] == "direct" for r in cached[3])
    assert cached[2]["counts"]["exact_evaluations"] == reference[2]["counts"]["exact_evaluations"] > 0


def test_rolled_back_sweeps_reanchor_the_caches():
    P = _problem(13)

    def guard():
        calls = []
        return lambda name: calls.append(name) or len(calls) != 1  # roll back the first sweep only

    reference = _run(P, scoring="direct", guard=guard())
    cached = _run(P, scoring="cached", guard=guard())
    assert cached[4] == reference[4] and cached[2]["rolled_back_sweeps"] == 1
    assert torch.equal(cached[0], reference[0]) and torch.equal(cached[1], reference[1])
    everything = _run(P, scoring="cached", guard=lambda _: False)
    assert torch.equal(everything[0], P.q_codes) and torch.equal(everything[1], P.k_codes)
    assert everything[2]["objective_after"] == pytest.approx(everything[2]["objective_before"], abs=1e-14)


def test_staged_codes_are_projected_before_any_read():
    P = _problem(4)
    q, k, c = _sides(P)
    state = AttentionState(q, k, c, "attention_kl", dtype=DT, tile=2)
    codes = q.W_int.clone()
    codes[5, 1] = codes[5, 1] + (1 if codes[5, 1] < P.max_int else -1)
    state.stage("q", 5, [1], codes[5, 1:2])
    assert state.metrics()["attention_kl"] == pytest.approx(_oracle(P, codes, P.k_codes), abs=1e-14)


def _distributed_worker(rank, init_file, output):
    import torch.distributed as dist
    from tests.test_qk_joint_pipeline import _kernel_problem, _shard

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    try:
        q, k, c = _kernel_problem(d=4, h=2, Hq=2, Hk=1)

        def summed(t):
            value = t.clone()
            dist.all_reduce(value)
            return value

        alternating_qk_refine(q, k, _shard(c, *((0, 1), (1, 4))[rank]), min_int=-8, max_int=7, radius=1,
                              rounds=1, block=2, dtype=DT, min_gain_eps=0.3, q_moment_order=6, reduce=summed)
        torch.save(dict(q=q.W_int, k=k.W_int), f"{output}_{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_cached_relative_threshold_distributed_matches_union(tmp_path):
    import torch.multiprocessing as mp
    from tests.test_qk_joint_pipeline import _kernel_problem

    mp.spawn(_distributed_worker, args=(str(tmp_path / "init"), str(tmp_path / "res")), nprocs=2, join=True)
    q, k, c = _kernel_problem(d=4, h=2, Hq=2, Hk=1)
    result = alternating_qk_refine(q, k, c, min_int=-8, max_int=7, radius=1, rounds=1, block=2, dtype=DT,
                                  min_gain_eps=0.3, q_moment_order=6)
    assert result["cache"]["builds"]["q"] > 0 and result["cache"]["builds"]["k"] > 0
    for rank in (0, 1):
        value = torch.load(tmp_path / f"res_{rank}.pt", weights_only=True)
        assert torch.equal(q.W_int, value["q"]) and torch.equal(k.W_int, value["k"])


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_mps_cached_scoring_uses_cpu_fp64_caches():
    P = _problem(36, norm=False)
    q, k, c = _sides(P)
    for side in (q, k):
        for key in ("W_int", "scale", "zero", "bias"):
            value = getattr(side, key)
            if value is not None:
                setattr(side, key, value.float().to("mps"))
    for key in ("X", "q_ref", "k_ref", "cos", "sin", "valid"):
        value = getattr(c, key)
        if value is not None:
            setattr(c, key, value.to("mps") if value.dtype == torch.bool else value.float().to("mps"))
    result = alternating_qk_refine(q, k, c, min_int=0, max_int=P.max_int, radius=1, rounds=1, block=2, tile=3)
    assert result["scoring"] == "cached" and result["cache"]["builds"]["k"] > 0
    assert result["objective_after"] <= result["objective_before"] + 1e-10


# -- option resolution and plumbing -------------------------------------------------------------


def test_resolver_defaults():
    kl = resolve_qk_objective()
    assert (kl.scoring, kl.q_moment_order, kl.min_gain_eps) == ("cached", 4, 0.0)
    mse = resolve_qk_objective("attention_prob_mse")
    assert (mse.scoring, mse.q_moment_order, mse.min_gain_eps) == ("direct", None, 0.0)
    block = resolve_qk_objective(acceptance="block", min_gain_eps=0.2)
    assert (block.scoring, block.q_moment_order, block.min_gain_eps) == ("direct", None, 0.2)
    legacy = resolve_qk_objective("logit")
    assert (legacy.scoring, legacy.q_moment_order, legacy.min_gain_eps) == (None, None, None)


@pytest.mark.parametrize("options,match", [
    (dict(objective="attention_prob_mse", scoring="cached"), "needs objective 'attention_kl' with scalar"),
    (dict(acceptance="block", scoring="cached"), "needs objective 'attention_kl' with scalar"),
    (dict(scoring="direct", q_moment_order=6), "applies only to scoring 'cached'"),
    (dict(objective="attention_prob_mse", q_moment_order=4), "applies only to scoring 'cached'"),
    (dict(q_moment_order=5), "must be one of"),
    (dict(scoring="fast"), "unknown scoring"),
    (dict(min_gain_eps=-0.1), "finite and >= 0"),
    (dict(min_gain_eps=math.inf), "finite and >= 0"),
    (dict(objective="logit", scoring="direct"), "apply only to the full objectives"),
    (dict(objective="teacher_topk_kl_surrogate", min_gain_eps=0.2), "apply only to the full objectives"),
])
def test_resolver_rejects_inapplicable_scoring_options(options, match):
    with pytest.raises(ValueError, match=match):
        resolve_qk_objective(**options)


@pytest.mark.parametrize("extra,message", [
    (["--objective", "attention_prob_mse", "--scoring", "cached"], "needs objective 'attention_kl'"),
    (["--scoring", "direct", "--q-moment-order", "6"], "applies only to scoring 'cached'"),
    (["--qk-min-gain-eps", "-1"], "finite and >= 0"),
    (["--objective", "logit", "--qk-min-gain-eps", "0.2"], "apply only to the full objectives"),
    (["--cache-mb", "0"], "--cache-mb must be > 0"),
])
def test_saved_checkpoint_cli_rejects_scoring_conflicts_before_loading(tmp_path, monkeypatch, capsys, extra, message):
    import scripts.refine_qk_checkpoint as cli

    monkeypatch.setattr(cli, "refine_checkpoint", lambda *a, **kw: pytest.fail("must not start refinement"))
    argv = ["--mode", "alternating", "--fp-model", str(tmp_path / "missing-fp"), "--checkpoint",
            str(tmp_path / "missing-ckpt"), "--output-dir", str(tmp_path / "never"), *extra]
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err.split("error:", 1)[1]


def test_saved_checkpoint_cli_passes_scoring_options(tmp_path, monkeypatch):
    import scripts.refine_qk_checkpoint as cli

    seen = {}
    monkeypatch.setattr(cli, "refine_checkpoint", lambda fp, ckpt, out, settings, *a, **kw: seen.update(
        settings=settings) or {})
    cli.main(["--mode", "alternating", "--fp-model", "fp", "--checkpoint", "ckpt", "--scoring", "cached",
              "--q-moment-order", "6", "--qk-min-gain-eps", "0.2", "--cache-mb", "64"])
    settings = seen["settings"]
    assert (settings.scoring, settings.q_moment_order, settings.qk_min_gain_eps, settings.cache_mb) == \
        ("cached", 6, 0.2, 64.0)


def test_pipeline_settings_and_cli_resolve_scoring_options(tmp_path):
    from tests.test_qk_default_objective_and_acceptance import _pipeline_argv
    from tests.test_qk_joint_pipeline import _cli, _config

    settings = qk_phase2.joint_qk_settings(_config(), driver="gptq_family")
    assert (settings.scoring, settings.q_moment_order, settings.min_gain_eps) == ("cached", 4, 0.0)
    settings = qk_phase2.joint_qk_settings(_config(scoring="direct", min_gain_eps=0.3, cache_mb=16),
                                           driver="gptq_family")
    assert (settings.scoring, settings.q_moment_order, settings.min_gain_eps, settings.cache_mb) == \
        ("direct", None, 0.3, 16)
    with pytest.raises(ValueError, match="requant.qk: scoring 'cached' needs"):
        qk_phase2.joint_qk_settings(_config(objective="attention_prob_mse", scoring="cached"), driver="gptq_family")

    cli = _cli()
    argv = _pipeline_argv(tmp_path, "--requant-qk-scoring", "cached", "--requant-qk-q-moment-order", "6",
                          "--requant-qk-min-gain-eps", "0.2", "--requant-qk-cache-mb", "32")
    with patch.object(sys, "argv", argv):
        qk = cli._build_standalone_quant_config(cli.get_args()).requant.qk
    assert (str(qk.scoring), qk.q_moment_order, qk.min_gain_eps, qk.cache_mb) == ("cached", 6, 0.2, 32.0)
    with patch.object(sys, "argv", _pipeline_argv(tmp_path)):
        qk = cli._build_standalone_quant_config(cli.get_args()).requant.qk
    assert (qk.scoring, qk.q_moment_order, qk.min_gain_eps) == (None, None, None)


@pytest.mark.parametrize("options,expected,absent", [
    (dict(), ["scalar acceptance, cached scoring (cache builds q", "fallbacks none)"], []),
    (dict(cache_mb=1e-9), ["cached scoring (cache builds q", "/k0, fallbacks memory=", ",memory_q_pairs="], []),
    (dict(scoring="direct"), ["scalar acceptance, direct scoring] "], ["cache builds"]),
], ids=["cached", "memory-fallback", "direct"])
def test_pipeline_log_reports_the_scoring_and_cache_route(options, expected, absent):
    """The pipeline's per-layer line shows the scorer and the cache route (builds, fallback reasons)."""
    from tests.test_qk_joint_pipeline import _batches, _config, _llama, _Recorder, _run

    model = _llama(layers=1, hidden=16, heads=2, kv_heads=1)
    with _Recorder() as rec:
        _run(model, _config(proposal_budget=4, block=4, **options), _batches(n=2))
    stats = rec.stats[0]
    text = qk_phase2.describe(stats)
    assert stats["scoring"] == options.get("scoring", "cached")
    assert all(part in text for part in expected) and not any(part in text for part in absent), text


def test_benchmark_passes_and_checks_scoring_options(tmp_path):
    import scripts.benchmark_qk_objectives as bench
    from tests.test_qk_default_objective_and_acceptance import _bench_args

    args = _bench_args(tmp_path, "scalar")
    args.min_gain_eps, args.q_moment_order = 0.2, 6
    kl = bench._refine_command(args, tmp_path / "r.json", "attention_kl", block=4, proposal_budget=2, exact_budget=8)
    mse = bench._refine_command(args, tmp_path / "r.json", "attention_prob_mse", block=4, proposal_budget=2,
                                exact_budget=8)
    assert kl[kl.index("--scoring") + 1] == "cached" and kl[kl.index("--q-moment-order") + 1] == "6"
    assert mse[mse.index("--scoring") + 1] == "direct" and "--q-moment-order" not in mse
    assert kl[kl.index("--qk-min-gain-eps") + 1] == mse[mse.index("--qk-min-gain-eps") + 1] == "0.2"
    expected = bench._expected(args, "attention_kl")
    good = {"objective_options": dict(acceptance="scalar", **expected),
            "per_layer": [dict(acceptance="scalar", **expected)]}
    bench.check_acceptance(good, "scalar", "child", **expected)
    for key, value in (("scoring", "direct"), ("min_gain_eps", 0.0), ("q_moment_order", 4)):
        bad = copy.deepcopy(good)
        bad["per_layer"][0][key] = value
        with pytest.raises(ValueError, match=f"ran {key}"):
            bench.check_acceptance(bad, "scalar", "child", **expected)
