"""Default Q/K objective routing and scalar-commit acceptance (CPU, tiny problems).

* the default alternating route (kernel, pipeline config, saved-checkpoint
  CLI) runs the full teacher-to-student attention KL with scalar acceptance
  and never touches the teacher-top-k / logit sweep machinery;
* top-k options next to a full objective, the ambiguous ``softmax`` alias
  and other inapplicable options raise (before any model is loaded) instead
  of changing or silently ignoring the objective; the legacy surrogate still
  runs when named;
* scalar acceptance: every proposed code is scored exactly as a one-code
  change of the latest committed state (FP64 oracle replay), only strict
  decreases are committed, block statistics are reused across commits;
* block acceptance can commit a code that raises the loss (endpoint check
  only); scalar acceptance never does on the same problem;
* the benchmark passes the acceptance mode explicitly and rejects children
  that ran another one.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from unittest.mock import patch

import pytest
import torch

import auto_quant.kernels.qk_attention as qk_attention
import auto_quant.kernels.qk_refine as qk_refine
from auto_quant.calibration import qk_phase2
from auto_quant.kernels.qk_attention import AttentionState
from auto_quant.kernels.qk_refine import alternating_qk_refine, resolve_qk_objective
from tests.test_qk_full_attention import direct
from tests.test_qk_refine import DT, _make_problem, _sides

ATOL = 1e-12
SURROGATE = "teacher_topk_kl_surrogate"


@pytest.fixture
def no_legacy_machinery(monkeypatch):
    """Fail if the teacher-top-k pairs or the legacy (logit / surrogate) sweep run."""
    def boom(*_args, **_kwargs):
        raise AssertionError("legacy top-k / logit machinery must not run on the default route")

    for name in ("_softmax_pairs", "_pair_delta", "_sweep"):
        monkeypatch.setattr(qk_refine, name, boom)


@pytest.fixture
def full_kl_spy(monkeypatch):
    calls = []
    real = qk_attention.refine_attention

    def spy(*args, **kwargs):
        calls.append({key: kwargs.get(key) for key in ("objective", "acceptance", "guard")})
        return real(*args, **kwargs)

    monkeypatch.setattr(qk_attention, "refine_attention", spy)
    return calls


def _problem(seed=3, norm=True):
    valid = torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.bool)
    return _make_problem(seed, S=2, T=5, d=4, h=2, Hq=2, Hk=1, norm=norm, valid=valid, window=4)


def _replay_scalar(P, trace, objective):
    """Re-score every proposal against the oracle loss of the latest committed codes.

    An exactly scored proposal must match the oracle step; a bracket-decided
    one (cached Q scoring) must bracket it, and its decision must be the one
    the oracle step takes.
    """
    codes = {"q": P.q_codes.clone(), "k": P.k_codes.clone()}
    losses = [float(direct(P, codes["q"], codes["k"], objective))]
    for r in trace:
        assert r["kind"] == "single" and r["source"] == "scalar_commit" and len(r["columns"]) == 1
        (col,), (m,) = r["columns"], r["code_offsets"]
        assert m != 0
        trial = {name: c.clone() for name, c in codes.items()}
        trial[r["side"]][r["row"], col] += m
        oracle = float(direct(P, trial["q"], trial["k"], objective)) - losses[-1]
        if r["decided_by"] == "interval":
            assert math.isnan(r["exact"])
            lower, upper = r["interval"]
            assert lower - 1e-12 <= oracle <= upper + 1e-12  # the bracket holds the true step
            assert r["accepted"] == (upper < -r["tau"]) and (r["accepted"] or lower >= -r["tau"])
        else:
            assert r["exact"] == pytest.approx(oracle, abs=1e-11)  # scored against the latest commit
            assert r["accepted"] == (r["exact"] < -r["tau"])
        assert r["tau"] == ATOL
        if r["accepted"]:
            assert oracle < -ATOL
            codes = trial
            losses.append(losses[-1] + oracle)
        else:
            assert oracle > -ATOL - 1e-11  # a rejected code would not have lowered the loss
    assert all(b < a for a, b in zip(losses, losses[1:]))  # strict descent at every commit
    return codes, losses


# -- scalar acceptance -----------------------------------------------------------------------


@pytest.mark.parametrize("objective", ["attention_kl", "attention_prob_mse"])
@pytest.mark.parametrize("norm", [False, True])
def test_scalar_acceptance_commits_one_exactly_verified_code_at_a_time(objective, norm):
    P = _problem(norm=norm)
    q, k, c = _sides(P)
    trace = []
    result = alternating_qk_refine(q, k, c, objective=objective, min_int=P.min_int, max_int=P.max_int,
                                  radius=2, rounds=2, block=4, dtype=DT, tile=2, trace=trace)
    assert result["acceptance"] == "scalar" and result["commit_granularity"] == "one code per commit"
    codes, losses = _replay_scalar(P, trace, objective)
    assert torch.equal(codes["q"], q.W_int) and torch.equal(codes["k"], k.W_int)
    committed = result["committed_updates"]
    assert committed["updates"] == committed["codes"] == len(losses) - 1 > 0
    assert committed["max_codes_per_update"] == 1 and committed["max_certified_delta"] < -ATOL
    assert result["strict_descent_every_code"]
    assert result["objective_after"] == pytest.approx(losses[-1], abs=1e-11)
    assert abs(committed["accounting_error"]) <= committed["accounting_tolerance"] + 1e-11
    # attention_kl scores from the caches; Q/K RMSNorm channels fall back to direct scoring.
    assert result["scoring"] == ("cached" if objective == "attention_kl" else "direct")
    if objective == "attention_kl":
        builds = result["cache"]["builds"]
        assert (builds["q"] + builds["k"] == 0) == norm
        assert (result["cache"]["fallbacks"].get("rmsnorm", 0) > 0) == norm
    assert result["counts"]["accepted_scalar_commits"] == committed["updates"]
    assert result["counts"]["accepted_blocks"] == result["counts"]["scalar_enumerations"] == 0


def test_block_statistics_are_reused_across_scalar_commits(monkeypatch):
    P = _problem()
    q, k, c = _sides(P)
    seen = {"statistics": 0, "delta": 0}
    real_stats, real_delta = AttentionState.statistics, AttentionState.delta

    def statistics(self, *args):
        seen["statistics"] += 1
        return real_stats(self, *args)

    def delta(self, *args):
        seen["delta"] += 1
        return real_delta(self, *args)

    monkeypatch.setattr(AttentionState, "statistics", statistics)
    monkeypatch.setattr(AttentionState, "delta", delta)
    trace = []
    result = alternating_qk_refine(q, k, c, min_int=P.min_int, max_int=P.max_int, radius=2, rounds=1,
                                  block=4, dtype=DT, tile=2, trace=trace)
    counts = result["counts"]
    # One g/H per scheduled block (no splitting); one exact check per proposed code.
    assert seen["statistics"] == counts["statistics_blocks"] == counts["attempted_root_blocks"]
    assert seen["delta"] == counts["exact_evaluations"] == len(trace)
    per_block = {}
    for r in trace:
        if r["accepted"]:
            per_block[(r["side"], r["row"])] = per_block.get((r["side"], r["row"]), 0) + 1
    assert max(per_block.values()) >= 2  # several commits from one block's statistics


def test_block_acceptance_can_commit_a_loss_raising_code_but_scalar_acceptance_cannot():
    # Seed found by search: block acceptance commits a K block whose third code,
    # applied after the first two, raises the exact KL (only the endpoint decreases).
    P = _make_problem(1, S=2, T=5, d=4, h=2, Hq=2, Hk=1, norm=True)
    kw = dict(objective="attention_kl", min_int=P.min_int, max_int=P.max_int, radius=2, rounds=1, block=4,
              dtype=DT, tile=2)
    q, k, c = _sides(P)
    trace = []
    block = alternating_qk_refine(q, k, c, trace=trace, acceptance="block", **kw)
    codes = {"q": P.q_codes.clone(), "k": P.k_codes.clone()}
    raised = []
    for r in trace:
        if not r["accepted"]:
            continue
        current = float(direct(P, codes["q"], codes["k"], "attention_kl"))
        start = codes[r["side"]].clone()
        for col, m in zip(r["columns"], r["code_offsets"]):
            if m:
                codes[r["side"]][r["row"], col] = start[r["row"], col] + m
                new = float(direct(P, codes["q"], codes["k"], "attention_kl"))
                raised += [new - current] if new > current + ATOL else []
                current = new
    assert raised, "expected an accepted block containing a loss-raising code"
    assert block["committed_updates"]["max_codes_per_update"] > 1 and not block["strict_descent_every_code"]
    assert block["objective_after"] < block["objective_before"]  # the endpoint still decreased

    q, k, c = _sides(P)
    trace = []
    scalar = alternating_qk_refine(q, k, c, trace=trace, **kw)  # default acceptance
    _replay_scalar(P, trace, "attention_kl")
    assert scalar["strict_descent_every_code"]


# -- default route and option conflicts --------------------------------------------------------


def test_kernel_default_is_full_kl_with_scalar_acceptance(no_legacy_machinery, full_kl_spy):
    P = _problem()
    q, k, c = _sides(P)
    result = alternating_qk_refine(q, k, c, min_int=P.min_int, max_int=P.max_int, radius=1, rounds=1,
                                  block=4, dtype=DT, tile=2)
    assert full_kl_spy == [dict(objective="attention_kl", acceptance="scalar", guard=None)]
    assert result["objective"] == "attention_kl" and result["objective_after"] < result["objective_before"]


@pytest.mark.parametrize("options,match", [
    (dict(topk=8), "configure only the legacy teacher_topk_kl_surrogate"),
    (dict(objective="attention_kl", temperature=1.0), "configure only the legacy"),
    (dict(objective="attention_prob_mse", topk=32), "configure only the legacy"),
    (dict(proj_weight=0.1), "has no projection term"),
    (dict(objective="logit", acceptance="block"), "acceptance applies only"),
    (dict(objective="logit", topk=4), "has no teacher top-k"),
    (dict(objective="softmax"), "ambiguous legacy alias"),
    (dict(acceptance="endpoint"), "unknown acceptance"),
])
def test_kernel_rejects_conflicting_options_without_touching_codes(no_legacy_machinery, full_kl_spy, options, match):
    P = _problem()
    q, k, c = _sides(P)
    with pytest.raises(ValueError, match=match):
        alternating_qk_refine(q, k, c, min_int=P.min_int, max_int=P.max_int, radius=1, rounds=1, dtype=DT,
                              **options)
    assert full_kl_spy == []
    assert torch.equal(q.W_int, P.q_codes) and torch.equal(k.W_int, P.k_codes)


def test_resolver_defaults_per_objective():
    full = resolve_qk_objective()
    assert (full.objective, full.acceptance, full.guard, full.topk, full.temperature) == \
        ("attention_kl", "scalar", False, None, None)
    surrogate = resolve_qk_objective(SURROGATE)
    assert (surrogate.topk, surrogate.temperature, surrogate.guard, surrogate.acceptance) == (32, 1.0, True, None)
    assert resolve_qk_objective("logit").guard and resolve_qk_objective("attention_kl", guard=True).guard
    assert resolve_qk_objective("attention_prob_mse", acceptance="block").acceptance == "block"


def test_explicit_surrogate_still_runs_its_topk_pairs(monkeypatch):
    P = _make_problem(11)
    q, k, c = _sides(P)
    real, used = qk_refine._softmax_pairs, []
    monkeypatch.setattr(qk_refine, "_softmax_pairs", lambda *a, **kw: used.append(kw["topk"]) or real(*a, **kw))
    out = alternating_qk_refine(q, k, c, objective=SURROGATE, topk=3, min_int=P.min_int, max_int=P.max_int,
                                radius=1, rounds=1, block=2, dtype=DT)
    assert used == [3] and 0 < out["teacher_mass"] <= 1


def test_pipeline_default_reaches_full_kl(no_legacy_machinery, full_kl_spy):
    from tests.test_qk_joint_pipeline import _batches, _config, _llama, _Recorder, _run

    model = _llama(layers=1, hidden=16, heads=2, kv_heads=1)
    config = _config(proposal_budget=4, exact_budget=24, block=4)  # only budgets set; objective left default
    assert qk_phase2.joint_qk_settings(config, driver="gptq_family").acceptance == "scalar"
    with _Recorder() as rec:
        _run(model, config, _batches(n=2))
    assert full_kl_spy == [dict(objective="attention_kl", acceptance="scalar", guard=None)]
    stats = rec.stats[0]
    assert stats["objective"] == "attention_kl" and stats["acceptance"] == "scalar" and not stats["guard_enabled"]
    assert stats["strict_descent_every_code"] and "teacher_mass" not in stats
    assert "scalar acceptance" in qk_phase2.describe(stats)


def _checkpoint_cli_args(tmp_path):
    from tests.test_qk_refinement_runner import _ptq_checkpoint

    fp, ptq, _ = _ptq_checkpoint(tmp_path, bits=4)
    tokens = torch.randint(3, 64, (2, 8), generator=torch.Generator().manual_seed(5))
    torch.save(tokens, tmp_path / "tokens.pt")
    return ["--mode", "alternating", "--fp-model", str(fp), "--checkpoint", str(ptq), "--device", "cpu",
            "--n-samples", "2", "--seq-len", "8", "--rounds", "1", "--radius", "1", "--block", "4",
            "--proposal-budget", "8", "--exact-budget", "48", "--calibration-file", str(tmp_path / "tokens.pt")]


def test_saved_checkpoint_cli_default_reaches_full_kl(tmp_path, no_legacy_machinery, full_kl_spy):
    import scripts.refine_qk_checkpoint as cli

    out = tmp_path / "refined"
    cli.main(_checkpoint_cli_args(tmp_path) + ["--output-dir", str(out)])  # no --objective / --acceptance
    result = json.loads((out / "qk_refinement.json").read_text())
    assert full_kl_spy == [dict(objective="attention_kl", acceptance="scalar", guard=None)] * 2
    assert result["objective"] == "attention_kl"
    assert result["objective_options"] == dict(objective="attention_kl", topk=None, temperature=None,
                                               proj_weight=0.0, guard=False, acceptance="scalar",
                                               scoring="cached", q_moment_order=4, min_gain_eps=0.0)
    for layer in result["per_layer"]:
        assert layer["objective"] == "attention_kl" and layer["acceptance"] == "scalar"
        assert layer["strict_descent_every_code"] and layer["committed_updates"]["max_codes_per_update"] <= 1
        assert "attn_out_err_before" not in layer and "teacher_mass" not in layer
        assert layer["module_objective_after"] <= layer["module_objective_before"]


@pytest.mark.parametrize("extra,message", [
    (["--topk", "8"], "topk configure only the legacy"),
    (["--objective", "attention_kl", "--temperature", "2"], "temperature configure only the legacy"),
    (["--objective", "attention_prob_mse", "--topk", "32", "--temperature", "1"], "topk and temperature configure"),
    (["--proj-weight", "0.5"], "has no projection term"),
    (["--objective", "logit", "--acceptance", "block"], "acceptance applies only"),
    (["--objective", "softmax"], "ambiguous legacy alias"),
], ids=["topk", "temperature", "both", "proj-weight", "acceptance-with-logit", "softmax-alias"])
def test_saved_checkpoint_cli_rejects_conflicts_before_loading(tmp_path, monkeypatch, capsys, extra, message):
    import scripts.refine_qk_checkpoint as cli

    monkeypatch.setattr(cli, "refine_checkpoint", lambda *a, **kw: pytest.fail("must not start refinement"))
    out = tmp_path / "never"
    argv = ["--mode", "alternating", "--fp-model", str(tmp_path / "missing-fp"), "--checkpoint",
            str(tmp_path / "missing-ckpt"), "--output-dir", str(out), *extra]
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2 and not out.exists()
    assert message in capsys.readouterr().err.split("error:", 1)[1]


def test_programmatic_settings_reject_conflicts_before_loading(tmp_path):
    import auto_quant.calibration.qk_refinement as qkr

    settings = qkr.QKRefineSettings(mode="alternating", topk=8)
    with pytest.raises(ValueError, match="configure only the legacy"):  # not a missing-model error
        qkr.refine_checkpoint(str(tmp_path / "missing"), str(tmp_path / "missing"), None, settings, "cpu")


def _pipeline_argv(tmp_path, *extra):
    return ["run_quantization.py", "--pretrained-model", "m", "--quantized-model-dir", str(tmp_path),
            "--algorithm", "gptq", "--requant", "--requant-qk-mode", "alternating", *extra]


def test_pipeline_cli_default_and_conflicts(tmp_path):
    from tests.test_qk_joint_pipeline import _cli

    cli = _cli()
    with patch.object(sys, "argv", _pipeline_argv(tmp_path)):
        qk = cli._build_standalone_quant_config(cli.get_args()).requant.qk
    assert str(qk.objective) == "attention_kl" and qk.acceptance is None and qk.guard is None
    with patch.object(sys, "argv", _pipeline_argv(tmp_path, "--requant-qk-topk", "8")):
        args = cli.get_args()
    with pytest.raises(ValueError, match="configure only the legacy teacher_topk_kl_surrogate"):
        cli._build_standalone_quant_config(args)
    with patch.object(sys, "argv", _pipeline_argv(tmp_path, "--requant-qk-objective", "softmax")):
        with pytest.raises(SystemExit):
            cli.get_args()


def test_old_yaml_softmax_loads_when_unused_and_is_rejected_when_used(tmp_path):
    from auto_quant.config import ExperimentConfig
    from tests.test_qk_joint_pipeline import _cli

    cli = _cli()
    path = tmp_path / "old.yaml"
    # Saved before attention_kl became the default: every config carried objective 'softmax'.
    old_qk = {"objective": "softmax", "topk": 32, "temperature": 1.0, "guard": True}
    ExperimentConfig.new(pretrained_model="m", output_dir=str(tmp_path / "o"),
                         quant={"algorithm": "gptq", "use_requant": True, "requant": {"qk": old_qk}}).save(str(path))
    with patch.object(sys, "argv", ["run_quantization.py", "--config", str(path)]):
        config = cli._build_standalone_quant_config(cli.get_args())
    assert str(config.requant.qk.mode) == "independent"  # nothing reads the objective

    ExperimentConfig.new(pretrained_model="m", output_dir=str(tmp_path / "o"),
                         quant={"algorithm": "gptq", "use_requant": True,
                                "requant": {"qk": {**old_qk, "mode": "alternating"}}}).save(str(path))
    with patch.object(sys, "argv", ["run_quantization.py", "--config", str(path)]):
        with pytest.raises(SystemExit):  # ambiguous: neither reinterpreted as full KL nor run as top-k
            cli._build_standalone_quant_config(cli.get_args())


# -- benchmark -------------------------------------------------------------------------------


def _bench_args(tmp_path, acceptance):
    return argparse.Namespace(fp_model="fp", checkpoint="ckpt", device="cpu", rounds=2, radius=2, tile=8,
                              max_displacement=2, near_zero=1e-10, accept_atol=1e-12, profile_probes=4,
                              n_samples=2, seq_len=8, seed=0, output=tmp_path, acceptance=acceptance,
                              min_gain_eps=0.0, kl_scoring=None, q_moment_order=4)


@pytest.mark.parametrize("acceptance", ["scalar", "block"])
def test_benchmark_passes_and_checks_the_acceptance_mode(tmp_path, acceptance):
    import scripts.benchmark_qk_objectives as bench

    args = _bench_args(tmp_path, acceptance)
    for profile in (True, False):
        for objective in bench.OBJECTIVES:
            command = bench._refine_command(args, tmp_path / "r.json", objective, block=4, proposal_budget=2,
                                            exact_budget=8, profile=profile)
            i = command.index("--acceptance")
            assert command[i + 1] == acceptance and command[command.index("--objective") + 1] == objective
    independent = bench._refine_command(args, tmp_path / "r.json", "independent", block=4, proposal_budget=2,
                                        exact_budget=8)
    assert "--acceptance" not in independent and "--objective" not in independent
    good = {"objective_options": {"acceptance": acceptance}, "per_layer": [{"acceptance": acceptance}]}
    bench.check_acceptance(good, acceptance, "child")
    other = "block" if acceptance == "scalar" else "scalar"
    for bad in ({"objective_options": {"acceptance": other}, "per_layer": [{"acceptance": other}]},
                {"objective_options": {"acceptance": acceptance}, "per_layer": [{"acceptance": other}]},
                {"objective_options": None, "per_layer": [{}]}):  # a run made before acceptance existed
        with pytest.raises(ValueError, match="ran acceptance"):
            bench.check_acceptance(copy.deepcopy(bad), acceptance, "child")
