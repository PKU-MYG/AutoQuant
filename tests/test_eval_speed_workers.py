"""Speed workers end to end on CPU: real subprocesses, real ``generate``.

``device_type="cpu"`` runs every replica (and every tensor-parallel rank, over
gloo) as a CPU process, so the launch, start-signal and result protocol, the
batch distribution and the report are exercised without GPUs. CPU timings are
not GPU speed. Every configuration must generate the same tokens for the same
batch: replicas split the batches, sharding must not change the model.

Also: the public API restores the checkpoint's own inference transforms in
every supported mode and refuses the others before launching, with workers
enforcing the same contract (E1); relative model / work paths work from any
working directory (E2).

Runs on CPU; no download (the model is a tiny saved Llama).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from eval import speed
from eval.checkpoint import EvalCheckpointConfig
from eval.speed import SpeedBenchmarkError, SpeedConfig, random_prompt_batches, run_speed_benchmark
from _tiny_lm import VOCAB, write_tiny_checkpoint


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return write_tiny_checkpoint(tmp_path_factory.mktemp("speed") / "tiny")


def _cfg(**overrides):
    fields = dict(device_type="cpu", batch_size=2, num_batches=4, input_len=8, gen_tokens=6,
                  warmup=1, repeats=2, timeout_s=300)
    fields.update(overrides)
    return SpeedConfig(**fields)


def _prompts(cfg):
    return random_prompt_batches(VOCAB, batch_size=cfg.batch_size, input_len=cfg.input_len,
                                 num_batches=cfg.num_batches)


def _run(checkpoint, tmp_path, cfg, name="work", **kwargs):
    return run_speed_benchmark(checkpoint, cfg, _prompts(cfg), work_dir=tmp_path / name, **kwargs)


def _tokens_by_batch(report_records):
    return {b["batch"]: b["tokens_sha256"] for r in report_records for b in r["batches"]}


def _capture(monkeypatch):
    """Keep the per-repeat replica records the report is built from."""
    records = {}
    real = speed.summarize_speed

    def _keep(plans, cfg, repeat_records, ttft_records=None):
        records["repeats"] = repeat_records
        return real(plans, cfg, repeat_records, ttft_records)

    monkeypatch.setattr(speed, "summarize_speed", _keep)
    return records


@pytest.fixture(scope="module")
def single(checkpoint, tmp_path_factory):
    """One replica, one device: the reference outputs."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        records = _capture(monkeypatch)
        report = _run(checkpoint, tmp_path_factory.mktemp("single"), _cfg(num_gpus=1))
    return report, records["repeats"]


def test_single_replica_report(single, checkpoint):
    report, _ = single
    assert report["schema"] == "autoquant-speed-v1" and report["backend"] == "hf"
    assert report["device_type"] == "cpu"
    assert report["parallelism"]["replicas"] == 1 and report["parallelism"]["model_sharding"] == "none"
    assert report["workload"]["batches_per_replica"] == [4]
    assert report["throughput"]["output_tokens_per_repeat"] == 4 * 2 * 6
    assert report["throughput"]["sequences_per_repeat"] == 8
    assert len(report["throughput"]["output_tokens_per_s"]["per_repeat"]) == 2
    assert report["throughput"]["output_tokens_per_s"]["mean"] > 0
    assert report["latency_ms"]["batch"]["count"] == 8 and report["latency_ms"]["ttft"]["count"] == 4
    assert report["generated_tokens_exact"] is True
    assert report["precision"]["requested_dtype"] == "bfloat16"
    assert report["precision"]["parameter_dtypes"] == {"bfloat16": sum(
        p.numel() for p in __import__("transformers").AutoModelForCausalLM.from_pretrained(checkpoint).parameters()
    )}
    assert report["runtime_format"]["summary"] == "unquantized bfloat16; dense bfloat16 GEMMs (no low-bit kernels)"
    assert report["checkpoint"]["files_unchanged_since_metrics"] is True


def test_replicas_split_batches_and_reproduce_outputs(single, checkpoint, tmp_path, monkeypatch):
    _, reference = single
    records = _capture(monkeypatch)
    report = _run(checkpoint, tmp_path, _cfg(num_gpus=2))
    assert report["parallelism"]["replicas"] == 2 and report["parallelism"]["total_gpus"] == 2
    assert [a["batches"] for a in report["parallelism"]["allocation"]] == [[0, 1], [2, 3]]
    assert report["workload"]["batches_per_replica"] == [2, 2]
    assert [r["replica"] for r in report["per_replica"]] == [0, 1]
    for repeat in records["repeats"]:
        assert sorted(r["replica"] for r in repeat) == [0, 1]
        assert _tokens_by_batch(repeat) == _tokens_by_batch(reference[0])


def test_tensor_parallel_replica_matches_the_unsharded_model(single, checkpoint, tmp_path, monkeypatch):
    _, reference = single
    records = _capture(monkeypatch)
    report = _run(checkpoint, tmp_path, _cfg(num_gpus=2, gpus_per_replica=2))
    par = report["parallelism"]
    assert (par["replicas"], par["gpus_per_replica"], par["model_sharding"]) == (1, 2, "tensor_parallel")
    assert report["workload"]["batches_per_replica"] == [4]
    for repeat in records["repeats"]:
        assert _tokens_by_batch(repeat) == _tokens_by_batch(reference[0])


def test_two_tensor_parallel_replicas(single, checkpoint, tmp_path, monkeypatch):
    _, reference = single
    records = _capture(monkeypatch)
    report = _run(checkpoint, tmp_path, _cfg(num_gpus=4, gpus_per_replica=2))
    assert report["parallelism"]["replicas"] == 2 and report["parallelism"]["total_gpus"] == 4
    assert [a["gpus"] for a in report["parallelism"]["allocation"]] == [[0, 1], [2, 3]]
    assert _tokens_by_batch(records["repeats"][0]) == _tokens_by_batch(reference[0])


def test_a_failing_worker_stops_the_run_with_its_error(checkpoint, tmp_path):
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "config.json").write_text(json.dumps({"model_type": "llama", "vocab_size": VOCAB}), encoding="utf-8")
    with pytest.raises(SpeedBenchmarkError, match="replica 0|replica 1") as info:
        _run(broken, tmp_path, _cfg(num_gpus=2))
    assert "Traceback" in str(info.value) or "exited with" in str(info.value)


def test_a_checkpoint_changed_after_the_metrics_is_refused(checkpoint, tmp_path):
    fingerprint = speed.checkpoint_fingerprint(checkpoint)
    stale = {**fingerprint, "sha256": "0" * 64}
    with pytest.raises(SpeedBenchmarkError, match="changed since the metric phases"):
        _run(checkpoint, tmp_path, _cfg(num_gpus=1), expected_fingerprint=stale)


def test_prompt_shape_must_match_the_workload(checkpoint, tmp_path):
    cfg = _cfg(num_gpus=1)
    with pytest.raises(ValueError, match="prompts are shaped"):
        run_speed_benchmark(checkpoint, cfg, torch.zeros(1, 1, 1, dtype=torch.long), work_dir=tmp_path / "w")


def test_wrapped_checkpoints_are_refused_before_launch(checkpoint, tmp_path, monkeypatch):
    launched = []
    monkeypatch.setattr(speed, "_launch", lambda *a, **k: launched.append(1))
    ckpt = EvalCheckpointConfig(quant_model=str(checkpoint), a_bits=8)
    with pytest.raises(ValueError, match="activation quantization"):
        _run(checkpoint, tmp_path, _cfg(num_gpus=2, gpus_per_replica=2), ckpt_cfg=ckpt)
    assert launched == []


# -- effective checkpoint settings (E1) ---------------------------------------------------


@pytest.fixture(scope="module")
def rotated(tmp_path_factory):
    """A checkpoint whose config.yaml asks for QuaRot online Hadamard compensation."""
    path = write_tiny_checkpoint(tmp_path_factory.mktemp("rotated") / "tiny")
    (path / "config.yaml").write_text(
        "quant:\n  bits: 4\n  rotation:\n    enabled: true\n    mode: quarot\n"
        "    online_compensation: true\n",
        encoding="utf-8",
    )
    return path


def _short(**overrides):
    return _cfg(**{"warmup": 0, "repeats": 1, "measure_ttft": False, "num_batches": 2, **overrides})


def test_the_api_restores_the_checkpoints_own_transforms(rotated, tmp_path):
    """``ckpt_cfg=None`` used to mean "no wrappers" in the support check (E1)."""
    report = _run(rotated, tmp_path, _short(num_gpus=1))
    assert report["runtime_format"]["online_hadamard_wrappers"] == 2  # one per decoder layer
    assert report["checkpoint"]["restore"] == {
        "rotate": True,
        "rotation_mode": "quarot",
        "online_compensation": True,
        "cross_head_hadamard": False,  # a checkpoint of an earlier release: its settings do not mention it
        "qk_hadamard": False,
        "a_bits": 16,
        "k_bits": 16,
        "wrappers": ["online Hadamard (down_proj)"],
    }


def test_the_api_refuses_tensor_parallelism_before_launching(rotated, tmp_path, monkeypatch):
    """The same checkpoint used to run under TP with zero wrappers (E1)."""
    launched = []
    monkeypatch.setattr(speed, "_launch", lambda *a, **k: launched.append(1))
    with pytest.raises(ValueError, match="tensor parallelism shards"):
        _run(rotated, tmp_path, _short(num_gpus=2, gpus_per_replica=2))
    assert launched == []


@pytest.mark.parametrize("gpus_per_replica", [1, 2], ids=["unsharded", "tensor-parallel"])
def test_an_explicit_rotate_override_applies_to_every_mode(rotated, tmp_path, gpus_per_replica):
    report = _run(rotated, tmp_path, _short(num_gpus=gpus_per_replica, gpus_per_replica=gpus_per_replica),
                  rotate=False)
    assert report["checkpoint"]["restore"]["rotate"] is False
    assert report["runtime_format"]["online_hadamard_wrappers"] == 0


def test_an_explicit_config_is_used_as_given(checkpoint, tmp_path):
    ckpt = EvalCheckpointConfig(quant_model=str(checkpoint), rotate=True, online_compensation=True)
    report = _run(checkpoint, tmp_path, _short(num_gpus=1), ckpt_cfg=ckpt)
    assert report["runtime_format"]["online_hadamard_wrappers"] == 2


def test_workers_enforce_the_transform_contract(rotated, tmp_path, monkeypatch):
    """A tensor-parallel worker refuses on its own if the parent check is bypassed."""
    monkeypatch.setattr(speed, "check_speed_support", lambda *a, **k: None)
    with pytest.raises(SpeedBenchmarkError, match="tensor-parallel loading cannot apply"):
        _run(rotated, tmp_path, _short(num_gpus=2, gpus_per_replica=2))


# -- paths relative to the caller (E2) ------------------------------------------------------


@pytest.mark.parametrize("relative_model", [False, True], ids=["absolute-model", "relative-model"])
def test_relative_paths_work_from_another_directory(checkpoint, tmp_path, monkeypatch, relative_model):
    """Specs were written relative to the caller but read relative to the repository (E2)."""
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    model = Path(os.path.relpath(checkpoint, caller)) if relative_model else checkpoint
    cfg = _short(num_gpus=2)
    report = run_speed_benchmark(model, cfg, _prompts(cfg), work_dir=Path("relative_output"))
    work = (caller / "relative_output").resolve()
    assert report["logs"] == str(work)
    assert report["checkpoint"]["path"] == str(checkpoint.resolve())
    assert report["checkpoint"]["source"] == "local"
    spec = json.loads((work / "replica1_rank0.json").read_text(encoding="utf-8"))
    assert Path(spec["model_path"]).is_absolute() and Path(spec["prompts_path"]).is_absolute()
