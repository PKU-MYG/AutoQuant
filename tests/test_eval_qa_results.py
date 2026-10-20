"""lm-eval result handling, coverage, request accounting and the QA configuration.

``run_qa_eval`` runs against controlled harness substitutes (the ``lm_eval``
modules are replaced in ``sys.modules``), which reproduce the result-handling
defects of the gap analysis without the harness installed:

* a task reporting only ``acc_norm`` used to raise ``KeyError('acc,none')``;
* a task raising (or a dataset failing to load) used to vanish from the result,
  leaving an ``acc_avg`` with an unstated denominator;
* a generative task's ``exact_match`` used to be discarded.

Also checked: the historical ``acc_norm`` > ``acc`` preference and flat result,
group results, OOM handling, the request / token counters and throughput
arithmetic, and ``QAConfig`` validation and GPU topology. Runs on CPU.
"""

from __future__ import annotations

import sys
import types
from collections import OrderedDict

import pytest

from eval import qa
from eval.qa import QAConfig, RequestMeter, build_accuracy_report, primary_metric, task_entry, task_performance


def _output(name, metrics, *, effective=10, original=None, subtasks=None):
    results = {name: {"alias": name, **metrics}}
    out = {"results": results, "n-samples": {}, "n-shot": {name: 0}, "versions": {name: 1.0},
           "higher_is_better": {name: {}}}
    leaves = subtasks or {name: effective}
    if subtasks:
        out["group_subtasks"] = {name: list(subtasks)}
        for leaf, count in subtasks.items():
            results[leaf] = {"alias": leaf, "acc,none": 0.5}
    for leaf, count in leaves.items():
        out["n-samples"][leaf] = {"original": original or count, "effective": count}
    return out


class _Instance:
    def __init__(self, args):
        self.args = args


class _HarnessSubstitute:
    """``lm_eval`` modules whose ``simple_evaluate`` runs per-task behaviors."""

    def __init__(self, available, behaviors):
        self.available = list(available)
        self.behaviors = behaviors
        self.calls = []

    def install(self, monkeypatch):
        harness = self

        class HFLM:
            def __init__(self, pretrained, tokenizer, batch_size, **kwargs):
                self.batch_size_per_gpu = batch_size
                self.kwargs = kwargs
                self.max_length = 2048
                self.batch_sizes = {}

            def loglikelihood(self, requests):
                return self._loglikelihood_tokens([((r.args[0], r.args[1]), [1] * 3, [2] * len(r.args[1].split()))
                                                   for r in requests])

            def _loglikelihood_tokens(self, requests):
                return [(-1.0, False) for _ in requests]

            def generate_until(self, requests):
                return ["x" for _ in requests]

        def simple_evaluate(model, tasks, task_manager, **kwargs):
            (name,) = tasks
            harness.calls.append((name, model.batch_size_per_gpu, kwargs))
            return harness.behaviors[name](model)

        class TaskManager:
            def __init__(self, **kwargs):
                self.all_tasks = harness.available

        def pattern_match(patterns, source):
            import fnmatch

            return sorted({m for p in patterns for m in fnmatch.filter(source, p)})

        root = types.ModuleType("lm_eval")
        modules = {
            "lm_eval": root,
            "lm_eval.utils": types.SimpleNamespace(pattern_match=pattern_match),
            "lm_eval.evaluator": types.SimpleNamespace(simple_evaluate=simple_evaluate),
            "lm_eval.models": types.ModuleType("lm_eval.models"),
            "lm_eval.models.huggingface": types.SimpleNamespace(HFLM=HFLM, eval_logger=types.SimpleNamespace(
                setLevel=lambda level: None)),
            "lm_eval.tasks": types.SimpleNamespace(TaskManager=TaskManager),
        }
        root.utils = modules["lm_eval.utils"]
        for name, module in modules.items():
            monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setattr("eval.ppl.pretty_print_metrics", lambda metrics: None)
        return self


def _run(monkeypatch, available, behaviors, tasks=None, **config):
    harness = _HarnessSubstitute(available, behaviors).install(monkeypatch)
    result = qa.run_qa_eval(object(), object(), tasks=tasks or available, config=QAConfig(**config))
    return result, harness


# -- the gap-analysis defects ----------------------------------------------------------------


def test_a_normalized_only_result_is_reported(monkeypatch):
    result, _ = _run(monkeypatch, ["norm"], {"norm": lambda lm: _output("norm", {"acc_norm,none": 0.625})})
    assert dict(result) == {"norm": 62.5, "acc_avg": 62.5}
    assert result.report["tasks"]["norm"]["metric"] == "acc_norm,none"


def test_a_failing_task_is_recorded_with_its_reason_and_the_denominator(monkeypatch):
    def boom(lm):
        raise RuntimeError("backend exploded")

    result, _ = _run(monkeypatch, ["ok", "bad"], {"ok": lambda lm: _output("ok", {"acc,none": 0.8}), "bad": boom})
    assert dict(result) == {"ok": 80.0, "acc_avg": 80.0}
    report = result.report
    assert report["tasks"]["bad"] == {"status": "failed", "reason": "error", "error": "RuntimeError: backend exploded",
                                      "metric": None, "value": None, "percent": None, "batch_size": 4, "attempts": 1}
    coverage = report["coverage"]
    assert coverage["completed"] == ["ok"] and coverage["failed"] == ["bad"] and not coverage["complete"]
    assert report["average"] == {"name": "acc_avg", "value": 80.0, "tasks": ["ok"],
                                 "excluded": {"bad": "failed: error"}}


def test_generative_metrics_are_kept(monkeypatch):
    out = _output("gsm", {"exact_match,strict-match": 0.25, "exact_match_stderr,strict-match": 0.01,
                          "exact_match,flexible-extract": 0.5})
    result, _ = _run(monkeypatch, ["gsm"], {"gsm": lambda lm: out})
    entry = result.report["tasks"]["gsm"]
    assert (entry["metric"], entry["value"], entry["percent"], entry["stderr"]) == (
        "exact_match,strict-match", 0.25, 25.0, 0.01)
    assert entry["metrics"]["exact_match,flexible-extract"] == 0.5
    assert dict(result) == {"gsm": 25.0, "acc_avg": 25.0}


def test_skipped_datasets_and_unmatched_names_are_reported(monkeypatch):
    def missing(lm):
        raise FileNotFoundError("Unable to find data.jsonl")

    result, _ = _run(monkeypatch, ["ok", "gone"], {"ok": lambda lm: _output("ok", {"acc,none": 0.5}), "gone": missing},
                     tasks=["ok", "gone", "typo*"])
    coverage = result.report["coverage"]
    assert coverage["skipped"] == ["gone"] and coverage["unmatched"] == ["typo*"]
    assert result.report["tasks"]["gone"]["reason"] == "dataset unavailable"
    assert dict(result) == {"ok": 50.0, "acc_avg": 50.0}


def test_historical_metric_preference_and_flat_result(monkeypatch):
    behaviors = {
        "both": lambda lm: _output("both", {"acc,none": 0.5, "acc_norm,none": 0.6, "acc_stderr,none": 0.1}),
        "acc": lambda lm: _output("acc", {"acc,none": 0.333333}),
    }
    result, _ = _run(monkeypatch, ["acc", "both"], behaviors)
    assert list(result.items()) == [("acc", 33.33), ("both", 60.0), ("acc_avg", 46.66)]
    assert isinstance(result, OrderedDict)


def test_group_results_sum_their_subtask_samples(monkeypatch):
    out = _output("grp", {"acc,none": 0.7, "acc_norm,none": 0.75}, subtasks={"grp_a": 3, "grp_b": 5})
    result, _ = _run(monkeypatch, ["grp"], {"grp": lambda lm: out})
    entry = result.report["tasks"]["grp"]
    assert entry["examples"] == {"original": 8, "effective": 8}
    assert set(entry["subtasks"]) == {"grp_a", "grp_b"} and entry["percent"] == 75.0


def test_oom_halves_a_fixed_batch_size_and_failure_at_one_is_recorded(monkeypatch):
    state = {"n": 0}

    def flaky(lm):
        state["n"] += 1
        if lm.batch_size_per_gpu > 1:
            raise RuntimeError("CUDA out of memory (simulated)")
        return _output("t", {"acc,none": 0.5})

    def always(lm):
        raise RuntimeError("CUDA out of memory (simulated)")

    result, harness = _run(monkeypatch, ["t", "u"], {"t": flaky, "u": always}, batch_size=4)
    assert [c[1] for c in harness.calls if c[0] == "t"] == [4, 2, 1]
    assert result.report["tasks"]["t"]["batch_size"] == 1 and result.report["tasks"]["t"]["attempts"] == 3
    assert result.report["tasks"]["u"]["reason"] == "out of memory at batch size 1"


def test_task_configuration_reaches_the_harness(monkeypatch):
    _, harness = _run(monkeypatch, ["t"], {"t": lambda lm: _output("t", {"acc,none": 0.5})},
                      limit=0.25, num_fewshot=2, seed=7, apply_chat_template=True)
    kwargs = harness.calls[0][2]
    assert kwargs["limit"] == 0.25 and kwargs["num_fewshot"] == 2 and kwargs["apply_chat_template"] is True
    assert kwargs["fewshot_as_multiturn"] is True and not kwargs["log_samples"]
    assert {kwargs[k] for k in ("random_seed", "numpy_random_seed", "torch_random_seed", "fewshot_random_seed")} == {7}


def test_hf_requests_are_counted(monkeypatch):
    def evaluate(lm):
        lm.loglikelihood([_Instance(("ctx", "a b")), _Instance(("ctx", "c"))])
        return _output("t", {"acc,none": 1.0}, effective=1)

    result, _ = _run(monkeypatch, ["t"], {"t": evaluate})
    perf = result.report["performance"]["tasks"]["t"]
    assert perf["requests"]["loglikelihood"] == 2 and perf["scored_sequences"] == 2
    assert perf["scored_tokens"] == 3 and perf["input_tokens"] == 9
    assert perf["generated_tokens"] is None and perf["examples"] == 1
    assert result.report["performance"]["counts"] == {"completed_tasks": 1, "examples": 1, "requests": 2,
                                                      "scored_tokens": 3, "generated_tokens": None}


# -- parsing rules ----------------------------------------------------------------------------


def test_primary_metric_rules():
    assert primary_metric({"acc,none": 0.1, "acc_norm,none": 0.2}) == "acc_norm,none"
    assert primary_metric({"exact_match,flexible-extract": 0.1, "exact_match,strict-match": 0.2}) == \
        "exact_match,strict-match"
    assert primary_metric({"word_perplexity,none": 9.0, "bits_per_byte,none": 0.5}) == "word_perplexity,none"
    assert primary_metric({"acc_stderr,none": 0.1}) is None


def test_non_fraction_metrics_are_kept_but_not_averaged():
    entries = {"wiki": task_entry("wiki", _output("wiki", {"word_perplexity,none": 12.0})),
               "ok": task_entry("ok", _output("ok", {"acc,none": 0.5}))}
    report = build_accuracy_report(requested=["wiki", "ok"], resolved=["ok", "wiki"], entries=entries, backend="hf")
    assert report["tasks"]["wiki"]["value"] == 12.0 and report["tasks"]["wiki"]["percent"] is None
    assert report["accuracy"] == {"ok": 50.0, "acc_avg": 50.0}
    assert report["average"]["excluded"] == {"wiki": "primary metric word_perplexity,none is not a fraction"}


def test_numpy_scalars_count_as_numbers():
    np = pytest.importorskip("numpy")
    entry = task_entry("t", _output("t", {"acc,none": np.float32(0.5)}))
    assert entry["percent"] == 50.0


# -- request accounting -----------------------------------------------------------------------


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_meter_counts_and_task_throughput():
    clock = _Clock()

    class LM:
        def loglikelihood(self, requests):
            clock.now += 2.0
            return self._loglikelihood_tokens([(("c", "x"), [1, 2], [3, 4, 5]) for _ in requests])

        def _loglikelihood_tokens(self, requests):
            return [(0.0, True)] * len(requests)

    meter = RequestMeter(clock)
    lm = meter.instrument(LM())
    before = meter.snapshot()
    clock.now = 10.0
    lm.loglikelihood([object()] * 4)
    perf = task_performance(2, [{"start": 9.0, "end": 14.0, "meter": meter.delta(before)}])
    assert perf["task_s"] == 5.0 and perf["inference_s"] == 2.0 and perf["other_s"] == 3.0
    assert perf["requests_total"] == 4 and perf["scored_tokens"] == 12 and perf["input_tokens"] == 20
    assert perf["examples_per_s"] == 0.4 and perf["requests_per_s"] == 2.0 and perf["scored_tokens_per_s"] == 6.0
    assert perf["distribution_exact"]


def test_replica_records_share_one_wall_clock_boundary():
    def record(start, end, executed, call):
        return {"start": start, "end": end, "meter": {
            "requests": {"loglikelihood": 10, "loglikelihood_rolling": 0, "generate_until": 0},
            "executed": {"loglikelihood": executed, "loglikelihood_rolling": 0, "generate_until": 0},
            "scored_sequences": executed, "scored_tokens": executed * 2, "input_tokens": executed * 5,
            "generated_tokens": 0, "engine_s": 1.0, "calls": [call]}}

    perf = task_performance(5, [record(0.0, 4.0, 5, ["loglikelihood", 1.0, 3.0]),
                                record(0.5, 5.0, 5, ["loglikelihood", 1.5, 3.5])])
    assert perf["task_s"] == 5.0 and perf["inference_s"] == 2.5
    assert perf["requests_total"] == 10 and perf["executed_per_replica"] == [5, 5] and perf["distribution_exact"]
    assert perf["scored_tokens"] == 20 and perf["requests_per_s"] == 4.0
    lopsided = task_performance(5, [record(0.0, 4.0, 5, ["loglikelihood", 1.0, 3.0]),
                                    record(0.0, 4.0, 4, ["loglikelihood", 1.0, 3.0])])
    assert not lopsided["distribution_exact"]


# -- configuration ----------------------------------------------------------------------------


def test_batch_size_and_limit_parsing():
    assert QAConfig(batch_size="8").batch_size == 8
    assert QAConfig(batch_size="AUTO").batch_size == "auto"
    assert QAConfig().resolved_batch_size == 4
    assert QAConfig(backend="vllm").resolved_batch_size == "auto"
    assert QAConfig(limit=100.0).limit == 100 and QAConfig(limit=0.1).limit == 0.1
    for bad in ({"batch_size": 0}, {"batch_size": "big"}, {"limit": 0}, {"limit": 2.5}, {"num_fewshot": -1}):
        with pytest.raises(ValueError):
            QAConfig(**bad)


def test_vllm_options_are_refused_for_the_hf_backend():
    with pytest.raises(ValueError, match="apply to the vllm backend"):
        QAConfig(tp_size=2)
    with pytest.raises(ValueError, match="apply to the vllm backend"):
        QAConfig(engine_args={"enable_prefix_caching": True})


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, ([0, 1, 2, 3, 4, 5, 6, 7], 8, 1)),  # default: one engine, tensor-parallel over all visible GPUs
        ({"num_gpus": 4}, ([0, 1, 2, 3], 4, 1)),
        ({"gpus": (2, 5)}, ([2, 5], 2, 1)),
        ({"num_gpus": 4, "tp_size": 1}, ([0, 1, 2, 3], 1, 4)),
        ({"num_gpus": 4, "tp_size": 2}, ([0, 1, 2, 3], 2, 2)),
        ({"tp_size": 2}, ([0, 1, 2, 3, 4, 5, 6, 7], 2, 4)),
        ({"dp_size": 4}, ([0, 1, 2, 3, 4, 5, 6, 7], 2, 4)),
        ({"tp_size": 2, "dp_size": 2}, ([0, 1, 2, 3], 2, 2)),
        ({"gpus": (4, 6), "tp_size": 2}, ([4, 6], 2, 1)),
    ],
)
def test_topology(kwargs, expected):
    cfg = QAConfig(backend="vllm", **kwargs)
    assert cfg.topology(visible=8) == expected
    resolved = cfg.with_topology(8)
    assert resolved.topology() == expected and (resolved.tp_size, resolved.dp_size) == expected[1:]


def test_the_default_topology_needs_the_visible_gpu_count():
    with pytest.raises(ValueError, match="all visible"):
        QAConfig(backend="vllm").topology()
    with pytest.raises(RuntimeError, match="visible CUDA GPU"):
        QAConfig(backend="vllm").topology(visible=0)
    with pytest.raises(ValueError, match="dp_size=3"):
        QAConfig(backend="vllm", dp_size=3).topology(visible=8)


@pytest.mark.parametrize("kwargs", [{"num_gpus": 3, "tp_size": 2}, {"num_gpus": 4, "dp_size": 3},
                                    {"gpus": (0, 0)}, {"gpus": (0, 1, 2), "tp_size": 2}, {"tp_size": 0}])
def test_topology_mismatches_are_refused(kwargs):
    with pytest.raises(ValueError):
        QAConfig(backend="vllm", **kwargs)


def test_config_round_trips_through_json():
    cfg = QAConfig(backend="vllm", gpus=(1, 2), tp_size=2, engine_args={"swap_space": 4}, env={"A": "1"})
    assert QAConfig.from_json(cfg.to_json()) == cfg
