"""``run_benchmark`` phases: independent selection, order, isolation and the JSON report.

The PPL / KL and lm-eval functions are replaced by recorders (their numerics
are covered by the eval metric tests); the speed phase runs real CPU workers.
Checked here:

* ``ppl``, ``qa`` and ``speed`` run alone or together; ``both`` keeps the
  historical files and keys (``quant_results.json``, ``summary.json``).
* With ``all`` the phases run in order and the metric model is released before
  the speed workers start; the speed phase times the evaluated checkpoint
  (quantized, or FP in an FP-only run).
* ``summary.json`` holds the resolved configuration, structured metrics, the
  speed report and per-phase durations; a failed speed phase keeps the metrics.
* ``eval_fp`` runs every selected metric phase on the FP model too, including
  accuracy (E5); without it no FP baseline is loaded.
* The CLI speed phase applies the checkpoint's own transforms (and refuses
  tensor parallelism for them) and works from any working directory with
  relative paths (E1, E2).

Runs on CPU; no download.
"""

from __future__ import annotations

import json
import weakref
from collections import OrderedDict

import pytest

import eval.runner as runner
from eval import speed as speed_module
from eval.speed import SpeedConfig
from _tiny_lm import write_tiny_checkpoint


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("runner")
    return write_tiny_checkpoint(root / "quant", seed=1), write_tiny_checkpoint(root / "fp", seed=2)


@pytest.fixture
def events(monkeypatch, tmp_path):
    """Record every phase; keep weak references to the models the runner loads."""
    monkeypatch.setenv("AUTOQUANT_DATA_ROOT", str(tmp_path / "unset"))
    log: list = []
    models: dict = {}
    real_load = runner.load_eval_model

    def _load(path, **kwargs):
        model, cfg = real_load(path, **kwargs)
        role = "fp" if "fp" in str(path) else "quant"
        log.append(f"load:{role}")
        models[role] = weakref.ref(model)
        return model, cfg

    def _role(model):
        return next((r for r, ref in models.items() if ref() is model), "quant")

    def _tag(phase, model):
        role = _role(model)
        return phase if role == "quant" else f"{phase}:{role}"

    def _ppl(model, tokenizer, datasets, **kwargs):
        log.append(_tag("ppl", model))
        return OrderedDict((f"PPL-{d}", 12.5) for d in datasets)

    def _kl(fp, q, tokenizer, datasets, **kwargs):
        log.append(("kl", kwargs["ref_cache_identity"]))
        out = OrderedDict()
        for d in datasets:
            out[f"PPL-{d}"] = 12.5
            out[f"KL-{d}"] = 0.01
        return out

    def _qa(model, tokenizer, **kwargs):
        log.append(_tag("qa", model))
        return OrderedDict(acc_avg=50.0, piqa=50.0)

    def _place(model, placement):
        log.append("place")
        return model

    real_speed = speed_module.run_speed_benchmark

    def _speed(target, cfg, prompts, **kwargs):
        log.append(("speed", kwargs["role"], all(ref() is None for ref in models.values())))
        return real_speed(target, cfg, prompts, **kwargs)

    monkeypatch.setattr(runner, "load_eval_model", _load)
    monkeypatch.setattr(runner, "eval_ppl_datasets", _ppl)
    monkeypatch.setattr(runner, "run_kl_ppl", _kl)
    monkeypatch.setattr(runner, "run_qa_eval", _qa)
    monkeypatch.setattr(runner, "place_model", _place)
    monkeypatch.setattr(speed_module, "run_speed_benchmark", _speed)
    return log


def _speed_cfg(**overrides):
    fields = dict(device_type="cpu", prompt_source="random", num_gpus=2, batch_size=2, num_batches=2,
                  input_len=6, gen_tokens=4, warmup=0, repeats=1, timeout_s=300)
    fields.update(overrides)
    return SpeedConfig(**fields)


def _run(tmp_path, eval_mode, *, quant=None, fp=None, speed=None, **kwargs):
    out = tmp_path / "eval"
    summary = runner.run_benchmark(
        quant_model=str(quant) if quant else None,
        fp_model=str(fp) if fp else None,
        output_dir=out,
        eval_mode=eval_mode,
        eval_datasets=["wikitext2"],
        speed=speed,
        **kwargs,
    )
    return summary, out


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_ppl_only(checkpoints, events, tmp_path):
    quant, _ = checkpoints
    summary, out = _run(tmp_path, "ppl", quant=quant)
    assert events == ["load:quant", "ppl"]
    assert summary["modes"] == ["ppl"] and "speed" not in summary
    assert summary["metrics"] == {"ppl": {"wikitext2": 12.5}}
    assert _read(out / "quant_results.json") == {"PPL-wikitext2": 12.5, "rotation_mode": "quarot"}
    assert not (out / "speed_results.json").exists()
    assert set(summary["phases"]) == {"ppl"}


def test_accuracy_only(checkpoints, events, tmp_path):
    quant, _ = checkpoints
    summary, out = _run(tmp_path, "acc", quant=quant)
    assert events == ["load:quant", "place", "qa"]
    assert summary["metrics"] == {"accuracy": {"acc_avg": 50.0, "piqa": 50.0}}
    assert "PPL-wikitext2" not in _read(out / "quant_results.json")


def test_speed_only_loads_nothing_in_the_eval_process(checkpoints, events, tmp_path):
    quant, _ = checkpoints
    summary, out = _run(tmp_path, "speed", quant=quant, speed=_speed_cfg())
    assert events == [("speed", "quant", True)]
    assert summary["metrics"] == {} and "quant" not in summary
    assert not (out / "quant_results.json").exists()
    report = summary["speed"]
    assert report["parallelism"]["replicas"] == 2
    assert report["checkpoint"]["path"] == str(quant.resolve()) and report["checkpoint"]["role"] == "quant"
    assert _read(out / "speed_results.json") == json.loads(json.dumps(report))


def test_all_runs_phases_in_order_and_frees_models_before_timing(checkpoints, events, tmp_path):
    quant, _ = checkpoints
    cfg = _speed_cfg()
    summary, out = _run(tmp_path, "all", quant=quant, speed=cfg)
    assert events == ["load:quant", "ppl", "place", "qa", ("speed", "quant", True)]
    assert summary["modes"] == ["ppl", "qa", "speed"]
    assert list(summary["phases"]) == ["ppl", "qa", "speed"]
    assert all(phase["seconds"] >= 0 for phase in summary["phases"].values())
    assert summary["metrics"]["ppl"] == {"wikitext2": 12.5}
    assert summary["metrics"]["accuracy"]["acc_avg"] == 50.0
    assert summary["config"]["speed"] == cfg.to_json()
    assert summary["schema"] == "autoquant-eval-report-v1"
    assert summary["environment"]["torch"]
    written = _read(out / "summary.json")
    assert written["speed"]["throughput"]["output_tokens_per_repeat"] == 2 * 2 * 4
    assert written["speed"]["workload"]["batches_per_replica"] == [1, 1]


def test_legacy_both_keeps_result_files_and_keys(checkpoints, events, tmp_path):
    quant, _ = checkpoints
    summary, out = _run(tmp_path, "both", quant=quant)
    assert events == ["load:quant", "ppl", "place", "qa"]
    assert _read(out / "quant_results.json") == {
        "PPL-wikitext2": 12.5,
        "qa": {"acc_avg": 50.0, "piqa": 50.0},
        "rotation_mode": "quarot",
    }
    legacy = {"fp_model", "quant_model", "eval_mode", "eval_datasets", "eval_seq_len", "max_batches",
              "rotate", "eval_fp", "auto_config", "checkpoint_config", "quant"}
    assert legacy <= set(_read(out / "summary.json"))
    assert summary["eval_mode"] == "both"


def test_kl_path_keeps_the_teacher_contract(checkpoints, events, tmp_path):
    quant, fp = checkpoints
    summary, _ = _run(tmp_path, "ppl", quant=quant, fp=fp)
    assert events == ["load:fp", "load:quant", ("kl", "sampled")]
    assert summary["metrics"] == {"ppl": {"wikitext2": 12.5}, "kl": {"wikitext2": 0.01}}


def test_fp_only_speed_measures_the_fp_checkpoint(checkpoints, events, tmp_path):
    _, fp = checkpoints
    summary, out = _run(tmp_path, "ppl,speed", fp=fp, speed=_speed_cfg(num_gpus=1))
    assert events == ["load:fp", "ppl:fp", ("speed", "fp", True)]
    assert summary["speed"]["checkpoint"]["role"] == "fp"
    assert summary["speed"]["checkpoint"]["path"] == str(fp.resolve())
    assert summary["metrics"] == {"ppl": {"wikitext2": 12.5}}
    assert (out / "fp_results.json").exists()


def test_a_failed_speed_phase_keeps_the_metrics(checkpoints, events, tmp_path, monkeypatch):
    quant, _ = checkpoints

    def _boom(*args, **kwargs):
        raise RuntimeError("no GPU free")

    monkeypatch.setattr(speed_module, "run_speed_benchmark", _boom)
    with pytest.raises(RuntimeError, match="no GPU free"):
        _run(tmp_path, "ppl,speed", quant=quant, speed=_speed_cfg())
    written = _read(tmp_path / "eval" / "summary.json")
    assert written["metrics"] == {"ppl": {"wikitext2": 12.5}}
    assert written["speed"]["error"] == "RuntimeError: no GPU free"
    assert written["phases"]["speed"]["failed"] is True
    assert _read(tmp_path / "eval" / "quant_results.json")["PPL-wikitext2"] == 12.5


def test_cli_runs_metrics_and_speed_in_one_invocation(checkpoints, events, tmp_path):
    from eval.__main__ import main

    quant, _ = checkpoints
    out = tmp_path / "cli"
    main([
        "--quant-model", str(quant), "--output-dir", str(out), "--eval-mode", "ppl,speed",
        "--eval-datasets", "wikitext2", "--speed-device", "cpu", "--speed-num-gpus", "2",
        "--speed-prompts", "random", "--speed-batch-size", "2", "--speed-num-batches", "4",
        "--speed-input-len", "6", "--speed-gen-tokens", "3", "--speed-warmup", "0", "--speed-repeats", "2",
    ])
    written = _read(out / "summary.json")
    assert written["modes"] == ["ppl", "speed"]
    assert written["metrics"]["ppl"] == {"wikitext2": 12.5}
    speed = written["speed"]
    assert speed["parallelism"]["replicas"] == 2 and speed["workload"]["batch_size"] == 2
    assert speed["throughput"]["output_tokens_per_repeat"] == 4 * 2 * 3
    assert len(speed["throughput"]["output_tokens_per_s"]["per_repeat"]) == 2
    assert written["config"]["speed"]["num_batches"] == 4


# -- FP baseline (E5) ------------------------------------------------------------------


QA = {"acc_avg": 50.0, "piqa": 50.0}


def test_eval_fp_measures_the_fp_accuracy_baseline(checkpoints, events, tmp_path):
    """QA-only with --eval-fp used to load the FP model and score only the quantized one (E5)."""
    quant, fp = checkpoints
    summary, out = _run(tmp_path, "qa", quant=quant, fp=fp, eval_fp=True)
    assert events == ["load:fp", "place", "qa:fp", "load:quant", "place", "qa"]
    assert summary["fp"] == {"qa": QA} == _read(out / "fp_results.json")
    assert summary["fp_metrics"] == {"accuracy": QA}
    assert summary["metrics"] == {"accuracy": QA}
    assert list(summary["phases"]) == ["fp_qa", "qa"]


def test_eval_fp_with_every_phase(checkpoints, events, tmp_path):
    quant, fp = checkpoints
    summary, out = _run(tmp_path, "all", quant=quant, fp=fp, eval_fp=True, speed=_speed_cfg(num_gpus=1))
    assert events == [
        "load:fp", "ppl:fp", "place", "qa:fp",  # baseline
        "load:fp", "load:quant", ("kl", "sampled"), "place", "qa",  # teacher + quantized
        ("speed", "quant", True),
    ]
    assert _read(out / "fp_results.json") == {"PPL-wikitext2": 12.5, "qa": QA}
    assert summary["fp_metrics"] == {"ppl": {"wikitext2": 12.5}, "accuracy": QA}
    assert summary["metrics"] == {"ppl": {"wikitext2": 12.5}, "kl": {"wikitext2": 0.01}, "accuracy": QA}
    assert list(summary["phases"]) == ["fp_ppl", "fp_qa", "ppl", "qa", "speed"]


def test_no_fp_baseline_without_the_flag(checkpoints, events, tmp_path):
    quant, fp = checkpoints
    summary, out = _run(tmp_path, "qa", quant=quant, fp=fp)
    assert events == ["load:quant", "place", "qa"]
    assert "fp" not in summary and "fp_metrics" not in summary
    assert not (out / "fp_results.json").exists()


def test_an_fp_accuracy_oom_is_recorded_and_the_quant_phase_still_runs(checkpoints, events, tmp_path, monkeypatch):
    import torch

    quant, fp = checkpoints
    real_qa = runner.run_qa_eval

    def _oom_for_fp(model, tokenizer, **kwargs):
        if "fp" in str(model.config._name_or_path):
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return real_qa(model, tokenizer, **kwargs)

    monkeypatch.setattr(runner, "run_qa_eval", _oom_for_fp)
    summary, _ = _run(tmp_path, "qa", quant=quant, fp=fp, eval_fp=True)
    assert summary["fp"] == {"qa": {"skipped": "oom"}}
    assert summary["metrics"] == {"accuracy": QA}


# -- CLI speed: effective transforms (E1) and relative paths (E2) -------------------------


@pytest.fixture(scope="module")
def rotated(tmp_path_factory):
    path = write_tiny_checkpoint(tmp_path_factory.mktemp("cli-rotated") / "quant", seed=3)
    (path / "config.yaml").write_text(
        "quant:\n  bits: 4\n  rotation:\n    enabled: true\n    mode: quarot\n"
        "    online_compensation: true\n",
        encoding="utf-8",
    )
    return path


def _cli_speed(model, out, *extra):
    return [
        "--quant-model", str(model), "--output-dir", str(out), "--eval-mode", "speed",
        "--eval-datasets", "wikitext2", "--speed-device", "cpu", "--speed-prompts", "random",
        "--speed-batch-size", "1", "--speed-num-batches", "2", "--speed-input-len", "4",
        "--speed-gen-tokens", "2", "--speed-warmup", "0", "--speed-repeats", "1", "--no-speed-ttft",
        *extra,
    ]


def test_cli_speed_uses_the_checkpoints_transforms(rotated, events, tmp_path):
    from eval.__main__ import main

    main(_cli_speed(rotated, tmp_path / "replicas", "--speed-num-gpus", "2"))
    report = _read(tmp_path / "replicas" / "summary.json")["speed"]
    assert report["runtime_format"]["online_hadamard_wrappers"] == 2
    assert report["checkpoint"]["restore"]["wrappers"] == ["online Hadamard (down_proj)"]

    with pytest.raises(ValueError, match="tensor parallelism shards"):
        main(_cli_speed(rotated, tmp_path / "tp", "--speed-num-gpus", "2", "--speed-tp-size", "2"))
    assert _read(tmp_path / "tp" / "summary.json")["speed"]["error"].startswith("ValueError")

    main(_cli_speed(rotated, tmp_path / "tp-off", "--speed-num-gpus", "2", "--speed-tp-size", "2", "--no-rotate"))
    report = _read(tmp_path / "tp-off" / "summary.json")["speed"]
    assert report["parallelism"]["model_sharding"] == "tensor_parallel"
    assert report["checkpoint"]["restore"]["rotate"] is False


def test_cli_works_with_relative_paths_from_another_directory(checkpoints, events, tmp_path, monkeypatch):
    import os
    from pathlib import Path

    from eval.__main__ import main

    quant, _ = checkpoints
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    model = os.path.relpath(quant, caller)
    main(_cli_speed(model, "eval-out", "--speed-num-gpus", "2", "--eval-mode", "ppl,speed"))
    written = _read(caller / "eval-out" / "summary.json")
    assert written["modes"] == ["ppl", "speed"]
    assert written["speed"]["checkpoint"]["path"] == str(quant.resolve())
    assert Path(written["speed"]["logs"]) == (caller / "eval-out" / "speed_workers").resolve()
