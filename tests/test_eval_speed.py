"""Speed-benchmark configuration, planning and aggregation (pure functions).

* Configuration validation, GPU resolution against ``CUDA_VISIBLE_DEVICES``
  and the replica / model-sharding layout (replicas x GPUs per replica).
* Batch distribution: every global batch runs exactly once, balanced across
  replicas.
* Aggregation: throughput over the common window (earliest start to latest
  end), latency percentiles, per-replica numbers, repeat spread.
* Runtime-format labelling and the refusal of configurations that would time
  a different model than the evaluated one, from checkpoint settings resolved
  the way the eval loader resolves them (E1).
* Local checkpoints become absolute paths, hub ids stay verbatim (E2).
* The throughput window covers generation only: output checksums run after it
  (E3, deterministic clock).
* Every worker started is stopped and reaped when a later launch step fails
  (E4, fake processes).
* Mode parsing and the CLI -> ``SpeedConfig`` mapping.

Runs on CPU; no model download.
"""

from __future__ import annotations

import json
import sys

import pytest
import torch

from eval import speed
from eval.checkpoint import EvalCheckpointConfig
from eval.runner import parse_eval_modes
from eval.speed import (
    SpeedConfig,
    aggregate_repeat,
    build_prompt_batches,
    describe_runtime_format,
    percentile,
    plan_replicas,
    resolve_speed_devices,
    split_batches,
    summarize_speed,
    worker_layout,
)


# -- modes and configuration -----------------------------------------------------------


@pytest.mark.parametrize(
    "spec,expected",
    [
        ("ppl", ("ppl",)),
        ("qa", ("qa",)),
        ("acc", ("qa",)),
        ("speed", ("speed",)),
        ("both", ("ppl", "qa")),
        ("all", ("ppl", "qa", "speed")),
        ("speed, ppl", ("ppl", "speed")),
        ("both,speed", ("ppl", "qa", "speed")),
        ("ACC,Speed", ("qa", "speed")),
    ],
)
def test_eval_modes_are_independently_selectable(spec, expected):
    assert parse_eval_modes(spec) == expected


@pytest.mark.parametrize("spec", ["", " , ", "ppl,latency", "kl"])
def test_unknown_or_empty_eval_modes_are_rejected(spec):
    with pytest.raises(ValueError):
        parse_eval_modes(spec)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        (dict(backend="trt"), "backend"),
        (dict(sharding="pipeline"), "sharding"),
        (dict(batch_size=0), "batch_size"),
        (dict(num_batches=-1), "num_batches"),
        (dict(gen_tokens=0), "gen_tokens"),
        (dict(repeats=0), "repeats"),
        (dict(warmup=-1), "warmup"),
        (dict(gpus=(0, 0)), "distinct"),
        (dict(gpus=()), "distinct"),
        (dict(dtype="int8"), "dtype"),
        (dict(device_type="cpu", backend="vllm"), "vllm"),
        (dict(vllm_engine_args={"swap_space": 1}), "vllm backend"),
        (dict(backend="vllm", vllm_engine_args={"seed": 1, "tensor_parallel_size": 2}), "seed.*tensor_parallel_size"),
        (dict(device_type="cpu", sharding="layers", gpus_per_replica=2, num_gpus=2), "layer"),
    ],
)
def test_invalid_speed_configs_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        SpeedConfig(**kwargs)


def test_engine_arguments_reach_the_vllm_engine(monkeypatch, tmp_path):
    """Without them the backend cannot run where vLLM's default attention kernels do not."""
    import types

    from eval import speed_worker, vllm_serving
    from eval.__main__ import _parse_args, build_speed_config

    cfg = build_speed_config(_parse_args(["--output-dir", str(tmp_path), "--speed-backend", "vllm", "--speed-vllm-arg",
                                          'attention_config={"backend": "TRITON_ATTN"}', "--speed-vllm-arg", "trust_remote_code=false"]))
    cfg = SpeedConfig.from_json(json.loads(json.dumps(cfg.to_json())))
    seen = {}
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=lambda **kwargs: seen.update(kwargs), SamplingParams=None))
    monkeypatch.setattr(vllm_serving, "plan_vllm", lambda *args, **kwargs: None)
    monkeypatch.setattr(speed_worker, "_checkpoint_config", lambda spec: None)
    speed_worker._VLLMRunner({"model_path": str(tmp_path)}, cfg).load()
    assert seen["attention_config"] == {"backend": "TRITON_ATTN"} and seen["trust_remote_code"] is False
    assert seen["tensor_parallel_size"] == 1 and seen["enable_prefix_caching"] is False


def test_only_a_worker_without_its_last_result_fails_the_benchmark(tmp_path):
    from datetime import timedelta
    from types import SimpleNamespace

    from torch.distributed import TCPStore

    store = TCPStore("127.0.0.1", 0, is_master=True, timeout=timedelta(seconds=30), wait_for_workers=False)
    aborted = {"replica": 0, "rank": 0, "popen": SimpleNamespace(poll=lambda: -6), "log": tmp_path / "log"}
    coordinator = speed._Coordinator(store, [aborted], 60)
    with pytest.raises(speed.SpeedBenchmarkError, match="exited with -6"):
        coordinator._check_workers()
    store.set("final:0:0", "{}")
    coordinator._check_workers()


def test_config_round_trips_through_json():
    cfg = SpeedConfig(gpus=(1, 3), gpus_per_replica=2, batch_size=4, measure_ttft=False)
    again = SpeedConfig.from_json(json.loads(json.dumps(cfg.to_json())))
    assert again == cfg and again.gpus == (1, 3)
    assert cfg.model_sharding == "tensor_parallel" and cfg.total_gpus == 2
    assert SpeedConfig(sharding="layers", gpus_per_replica=2).model_sharding == "layer_split"
    assert SpeedConfig().model_sharding == "none"


# -- GPU allocation ------------------------------------------------------------------------


def test_gpu_indices_map_to_physical_ids_of_the_visible_set():
    cfg = SpeedConfig(gpus=(0, 2))
    assert resolve_speed_devices(cfg, 3, "4,5,7") == [(0, "4"), (2, "7")]
    assert resolve_speed_devices(SpeedConfig(num_gpus=2), 4, None) == [(0, "0"), (1, "1")]
    uuids = "GPU-aaa,GPU-bbb"
    assert resolve_speed_devices(SpeedConfig(gpus=(1,)), 2, uuids) == [(1, "GPU-bbb")]


def test_invisible_gpus_and_missing_cuda_are_reported():
    with pytest.raises(ValueError, match="not visible"):
        resolve_speed_devices(SpeedConfig(gpus=(0, 4)), 4, None)
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_speed_devices(SpeedConfig(), 0, None)
    assert resolve_speed_devices(SpeedConfig(device_type="cpu", num_gpus=2), 0, None)[1][0] == 1


@pytest.mark.parametrize(
    "gpus,per_replica,expected",
    [
        (4, 1, [(0,), (1,), (2,), (3,)]),
        (4, 2, [(0, 1), (2, 3)]),
        (8, 4, [(0, 1, 2, 3), (4, 5, 6, 7)]),
        (2, 2, [(0, 1)]),
    ],
)
def test_replicas_group_gpus_by_shard_width(gpus, per_replica, expected):
    devices = [(i, str(10 + i)) for i in range(gpus)]
    plans = plan_replicas(devices, per_replica, num_batches=8)
    assert [p.gpus for p in plans] == expected
    assert plans[-1].physical == tuple(str(10 + g) for g in expected[-1])


def test_replica_layout_errors():
    devices = [(i, str(i)) for i in range(3)]
    with pytest.raises(ValueError, match="replicas of 2"):
        plan_replicas(devices, 2, num_batches=4)
    with pytest.raises(ValueError, match="idle replicas"):
        plan_replicas(devices, 1, num_batches=2)


# -- batch distribution --------------------------------------------------------------------


@pytest.mark.parametrize("num_batches,replicas", [(8, 4), (10, 4), (5, 5), (7, 2), (1, 1)])
def test_every_batch_runs_exactly_once_and_balanced(num_batches, replicas):
    split = split_batches(num_batches, replicas)
    flat = [b for part in split for b in part]
    assert sorted(flat) == list(range(num_batches))
    sizes = [len(part) for part in split]
    assert max(sizes) - min(sizes) <= 1
    assert all(part == list(range(part[0], part[0] + len(part))) for part in split if part)


def test_uneven_distribution_warns(caplog):
    with caplog.at_level("WARNING", logger="auto_quant.eval"):
        plans = plan_replicas([(0, "0"), (1, "1")], 1, num_batches=3)
    assert [p.batches for p in plans] == [(0, 1), (2,)]
    assert "uneven" in caplog.text


def test_tensor_parallel_replicas_get_one_process_per_gpu_and_own_rendezvous():
    cfg = SpeedConfig(gpus=(0, 1, 2, 3), gpus_per_replica=2)
    plans = plan_replicas([(i, str(i + 4)) for i in range(4)], 2, num_batches=4)
    layout = worker_layout(plans, cfg, ports=[29600, 29601])
    assert [(p["replica"], p["rank"], p["world"]) for p in layout] == [(0, 0, 2), (0, 1, 2), (1, 0, 2), (1, 1, 2)]
    assert layout[1]["env"]["CUDA_VISIBLE_DEVICES"] == "4,5" and layout[2]["env"]["CUDA_VISIBLE_DEVICES"] == "6,7"
    assert layout[1]["env"]["RANK"] == "1" and layout[1]["env"]["MASTER_PORT"] == "29600"
    assert layout[3]["env"]["MASTER_PORT"] == "29601"


@pytest.mark.parametrize(
    "cfg",
    [SpeedConfig(num_gpus=2), SpeedConfig(num_gpus=2, gpus_per_replica=2, sharding="layers"),
     SpeedConfig(num_gpus=2, gpus_per_replica=2, backend="vllm")],
    ids=["replicas", "layer-split", "vllm-tp"],
)
def test_single_process_replicas_clear_inherited_launcher_variables(cfg):
    plans = plan_replicas([(0, "0"), (1, "1")], cfg.gpus_per_replica, num_batches=2)
    layout = worker_layout(plans, cfg)
    assert all(p["world"] == 1 for p in layout)
    for proc in layout:
        assert proc["env"]["RANK"] is None and proc["env"]["WORLD_SIZE"] is None
    assert layout[-1]["env"]["CUDA_VISIBLE_DEVICES"] == ("1" if cfg.gpus_per_replica == 1 else "0,1")


# -- prompts -------------------------------------------------------------------------------


def test_prompt_batches_are_distinct_consecutive_windows():
    corpus = torch.arange(1000).unsqueeze(0)
    batches = build_prompt_batches(corpus, batch_size=2, input_len=5, num_batches=3)
    assert batches.shape == (3, 2, 5)
    assert batches[0, 1].tolist() == [5, 6, 7, 8, 9]
    assert batches[2, 1].tolist() == list(range(25, 30))
    assert len({tuple(row) for row in batches.reshape(-1, 5).tolist()}) == 6


def test_short_corpus_is_reused_cyclically(caplog):
    with caplog.at_level("WARNING", logger="auto_quant.eval"):
        batches = build_prompt_batches(torch.arange(12), batch_size=2, input_len=4, num_batches=3)
    assert batches.reshape(-1).tolist() == list(range(12)) * 2
    assert "cyclically" in caplog.text
    with pytest.raises(ValueError, match="input_len"):
        build_prompt_batches(torch.arange(3), batch_size=1, input_len=4, num_batches=1)


# -- aggregation -----------------------------------------------------------------------------


def _record(replica, start, end, batches, tokens=8, sequences=2):
    return {
        "replica": replica,
        "start": start,
        "end": end,
        "batches": [
            {"batch": b, "latency_s": lat, "output_tokens": tokens, "sequences": sequences} for b, lat in batches
        ],
    }


def test_throughput_uses_the_common_window():
    records = [
        _record(0, 100.0, 101.0, [(0, 0.5), (1, 0.5)]),
        _record(1, 100.1, 102.0, [(2, 0.9), (3, 0.9)]),
    ]
    result = aggregate_repeat(records)
    assert result["wall_s"] == pytest.approx(2.0)
    assert result["output_tokens"] == 32 and result["sequences"] == 8
    assert result["output_tokens_per_s"] == pytest.approx(16.0)
    assert result["sequences_per_s"] == pytest.approx(4.0)
    with pytest.raises(ValueError):
        aggregate_repeat([_record(0, 5.0, 5.0, [(0, 0.1)])])


def test_percentiles_match_numpy_linear_interpolation():
    values = [3.0, 1.0, 4.0, 1.5, 9.0, 2.6]
    import numpy as np

    for q in (0, 50, 90, 99, 100):
        assert percentile(values, q) == pytest.approx(float(np.percentile(values, q)))


def test_summary_reports_repeats_latency_ttft_and_replicas():
    cfg = SpeedConfig(num_gpus=2, batch_size=2, num_batches=4, gen_tokens=4, repeats=2)
    plans = plan_replicas([(0, "0"), (1, "1")], 1, num_batches=4)
    repeats = [
        [_record(0, 0.0, 1.0, [(0, 0.5), (1, 0.5)]), _record(1, 0.0, 1.0, [(2, 0.5), (3, 0.5)])],
        [_record(0, 10.0, 12.0, [(0, 1.0), (1, 1.0)]), _record(1, 10.0, 12.0, [(2, 1.0), (3, 1.0)])],
    ]
    ttft = [_record(0, 20.0, 20.2, [(0, 0.1), (1, 0.1)], tokens=2), _record(1, 20.0, 20.2, [(2, 0.1), (3, 0.1)], tokens=2)]
    summary = summarize_speed(plans, cfg, repeats, ttft)
    tps = summary["throughput"]["output_tokens_per_s"]
    assert tps["per_repeat"] == [32.0, 16.0] and tps["mean"] == 24.0 and tps["min"] == 16.0
    assert summary["throughput"]["sequences_per_s"]["per_repeat"] == [8.0, 4.0]
    assert summary["latency_ms"]["batch"]["count"] == 8
    assert summary["latency_ms"]["batch"]["mean"] == pytest.approx(750.0)
    assert summary["latency_ms"]["ttft"]["mean"] == pytest.approx(100.0)
    assert summary["latency_ms"]["decode_step"] == pytest.approx((750.0 - 100.0) / 3)
    assert summary["generated_tokens_exact"] is True
    assert [r["batches"] for r in summary["per_replica"]] == [[0, 1], [2, 3]]
    assert summary["per_replica"][0]["output_tokens_per_s_mean"] == pytest.approx(12.0)


def test_short_generation_is_flagged():
    cfg = SpeedConfig(batch_size=2, gen_tokens=4, num_batches=1)
    plans = plan_replicas([(0, "0")], 1, num_batches=1)
    summary = summarize_speed(plans, cfg, [[_record(0, 0.0, 1.0, [(0, 0.5)], tokens=7)]])
    assert summary["generated_tokens_exact"] is False


# -- runtime format and support checks ----------------------------------------------------


def test_fake_quant_checkpoints_are_labelled_as_dense_compute():
    fmt = describe_runtime_format(
        backend="hf",
        parameter_dtypes={"bfloat16": 1000, "float32": 10},
        autoquant={"format": "auto_quant", "bits": 4, "group_size": 128, "algorithm": "gptq"},
        online_hadamard=3,
        int4_pack_present=True,
    )
    assert fmt["summary"].startswith("AutoQuant fake-quant W4 g128 values stored as bfloat16")
    assert fmt["kernels"] == "dense bfloat16 GEMMs (no low-bit kernels)"
    assert fmt["low_bit_kernels"] is False and fmt["online_hadamard_wrappers"] == 3
    assert fmt["int4_pack"] == {"present": True, "used": False, "note": fmt["int4_pack"]["note"]}


def test_integrated_low_bit_kernels_are_labelled():
    hf = describe_runtime_format(backend="hf", parameter_dtypes={"int32": 5}, hf_quantization={"quant_method": "gptq"})
    assert hf["low_bit_kernels"] and hf["kernels"].startswith("gptq low-bit kernels (transformers)")
    vllm = describe_runtime_format(backend="vllm", parameter_dtypes={"bfloat16": 0}, vllm_quantization="gptq_marlin")
    assert vllm["kernels"].startswith("gptq_marlin low-bit kernels (vLLM)")
    plain = describe_runtime_format(backend="hf", parameter_dtypes={"float16": 9})
    assert plain["summary"] == "unquantized float16; dense float16 GEMMs (no low-bit kernels)"


def test_autoquant_metadata_is_read_from_sidecars(tmp_path):
    assert speed.autoquant_quant_metadata(tmp_path) is None
    (tmp_path / "config.yaml").write_text("quant:\n  bits: 4\n  group_size: -1\n  algorithm: rtn\n", encoding="utf-8")
    assert speed.autoquant_quant_metadata(tmp_path)["algorithm"] == "rtn"
    (tmp_path / "quant_config.json").write_text(json.dumps({"format": "auto_quant", "bits": 3, "group_size": 64,
                                                            "sym": True, "algorithm": "gptq"}), encoding="utf-8")
    assert speed.autoquant_quant_metadata(tmp_path)["bits"] == 3


@pytest.mark.parametrize(
    "ckpt,expected",
    [
        (dict(rotate=True, online_compensation=True), ["online Hadamard (down_proj)"]),
        (dict(rotate=True, rotation_mode="spinquant"), ["SpinQuant online rotations"]),
        (dict(a_bits=8), ["activation quantization (a_bits=8)"]),
        (dict(rotate=True), []),
        ({}, []),
    ],
)
def test_online_wrappers_are_detected(ckpt, expected):
    assert speed.needs_online_wrappers(EvalCheckpointConfig(quant_model="x", **ckpt)) == expected


def test_tensor_parallel_refuses_checkpoints_with_online_wrappers(tmp_path):
    cfg = SpeedConfig(device_type="cpu", num_gpus=2, gpus_per_replica=2)
    ckpt = EvalCheckpointConfig(quant_model=str(tmp_path), rotate=True, online_compensation=True)
    with pytest.raises(ValueError, match="--speed-sharding layers"):
        speed.check_speed_support(tmp_path, cfg, ckpt)


def test_tensor_parallel_needs_a_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(speed, "_has_tensor_parallel_plan", lambda path: False)
    cfg = SpeedConfig(device_type="cpu", num_gpus=2, gpus_per_replica=2)
    with pytest.raises(ValueError, match="no transformers tensor-parallel plan"):
        speed.check_speed_support(tmp_path, cfg, None)


def test_vllm_backend_needs_vllm_and_no_wrappers(tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _no_vllm(name, *args, **kwargs):
        if name == "vllm":
            raise ImportError("no vllm")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_vllm)
    with pytest.raises(RuntimeError, match="vllm package"):
        speed.check_speed_support(tmp_path, SpeedConfig(backend="vllm"), None)


# -- effective checkpoint settings (E1) and checkpoint source (E2) ----------------------


def _write_yaml(path, rotation=None, **quant):
    import yaml

    path.mkdir(parents=True, exist_ok=True)
    quant = {"bits": 4, **quant}
    if rotation is not None:
        quant["rotation"] = rotation
    (path / "config.yaml").write_text(yaml.safe_dump({"quant": quant}), encoding="utf-8")
    return path


def test_effective_settings_come_from_the_checkpoint_when_not_given(tmp_path):
    ckpt = _write_yaml(tmp_path / "q", {"enabled": True, "mode": "quarot", "online_compensation": True})
    resolved = speed.effective_checkpoint_config(ckpt)
    assert resolved.rotate and resolved.online_compensation
    assert speed.needs_online_wrappers(resolved, ckpt) == ["online Hadamard (down_proj)"]
    # An explicit override wins, as in load_eval_model, and never mutates the caller's config.
    given = EvalCheckpointConfig(quant_model=str(ckpt), rotate=True, online_compensation=True)
    off = speed.effective_checkpoint_config(ckpt, given, rotate=False)
    assert off.rotate is False and given.rotate is True
    assert speed.needs_online_wrappers(off, ckpt) == []


def test_quant_config_sidecar_activation_quantization_counts_as_a_wrapper(tmp_path):
    """The settings in quant_config.json count next to a config.yaml that does not mention them."""
    ckpt = _write_yaml(tmp_path / "q")
    (ckpt / "quant_config.json").write_text(json.dumps({"a_bits": 8}), encoding="utf-8")
    resolved = speed.effective_checkpoint_config(ckpt)
    assert resolved.a_bits == 8
    # Also for a caller whose settings do not name them: the loader restores what is recorded.
    for settings in (resolved, EvalCheckpointConfig(quant_model=str(ckpt))):
        assert speed.needs_online_wrappers(settings, ckpt) == ["activation quantization (a_bits=8)"]
        with pytest.raises(ValueError, match="activation quantization"):
            speed.check_speed_support(ckpt, SpeedConfig(device_type="cpu", num_gpus=2, gpus_per_replica=2), settings)


def test_support_check_resolves_settings_when_none_are_given(tmp_path):
    ckpt = _write_yaml(tmp_path / "q", {"enabled": True, "mode": "spinquant"})
    with pytest.raises(ValueError, match="SpinQuant online rotations"):
        speed.check_speed_support(ckpt, SpeedConfig(device_type="cpu", num_gpus=2, gpus_per_replica=2))


def test_local_checkpoints_resolve_and_hub_ids_stay_verbatim(tmp_path, monkeypatch):
    (tmp_path / "models" / "tiny").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert speed.checkpoint_source("models/tiny") == ("local", str((tmp_path / "models" / "tiny").resolve()))
    assert speed.checkpoint_source("org/hub-model") == ("hub", "org/hub-model")
    assert speed.checkpoint_source(tmp_path / "models" / "tiny")[0] == "local"


# -- timing boundary (E3) ---------------------------------------------------------------


class _Clock:
    """Deterministic stand-in for the ``time`` module of the worker."""

    def __init__(self):
        self.now = 100.0

    def advance(self, seconds):
        self.now += seconds

    def monotonic(self):
        return self.now

    perf_counter = time = monotonic


class _GenerateOneSecond:
    def __init__(self, clock, transfer_s=0.0):
        self.clock, self.transfer_s = clock, transfer_s

    def sync(self):
        pass

    def generate(self, ids, new_tokens):
        self.clock.advance(1.0)
        return torch.arange(ids.shape[0] * new_tokens).reshape(ids.shape[0], new_tokens) + int(ids.sum())

    def tokens(self, output):
        self.clock.advance(self.transfer_s)  # e.g. a device-to-host copy
        return output


def test_output_checksums_are_outside_the_throughput_window(monkeypatch):
    import hashlib

    import eval.speed_worker as worker

    clock = _Clock()
    monkeypatch.setattr(worker, "time", clock)
    real_digest = worker._digest
    digested = []

    def _slow_digest(tokens):
        clock.advance(2.0)
        digested.append(tokens.clone())
        return real_digest(tokens)

    monkeypatch.setattr(worker, "_digest", _slow_digest)
    runner = _GenerateOneSecond(clock, transfer_s=0.5)
    inputs = [torch.ones(2, 3, dtype=torch.long), torch.full((2, 3), 2, dtype=torch.long)]
    record = worker._timed_pass(runner, [4, 5], inputs, 4)

    assert [b["latency_s"] for b in record["batches"]] == [1.0, 1.0]
    assert record["end"] - record["start"] == 2.0  # generation only, not 2 x (1 + 0.5 + 2)
    aggregate = aggregate_repeat([{**record, "replica": 0}])
    assert aggregate["output_tokens_per_s"] == 16 / 2.0
    # Verification still happened, on the real outputs, after the window.
    assert [b["batch"] for b in record["batches"]] == [4, 5]
    for batch, tokens in zip(record["batches"], digested):
        assert batch["output_tokens"] == 8
        assert batch["tokens_sha256"] == hashlib.sha256(tokens.numpy().tobytes()).hexdigest()


def test_aggregate_window_and_batch_latency_are_independent():
    # Replica 1 starts later and has idle time between batches: the window
    # (earliest start .. latest end) is not the sum of batch latencies.
    records = [
        {"replica": 0, "start": 10.0, "end": 12.0, "batches": [
            {"latency_s": 1.0, "output_tokens": 8, "sequences": 2},
            {"latency_s": 1.0, "output_tokens": 8, "sequences": 2}]},
        {"replica": 1, "start": 10.5, "end": 13.0, "batches": [
            {"latency_s": 0.5, "output_tokens": 8, "sequences": 2}]},
    ]
    aggregate = aggregate_repeat(records)
    assert aggregate["wall_s"] == 3.0 and aggregate["output_tokens_per_s"] == 24 / 3.0


# -- worker cleanup on partial launch (E4) ----------------------------------------------


class _FakeProcess:
    def __init__(self, log):
        self.log, self.alive = log, True
        log.append(self)
        self.terminated = self.killed = self.reaped = False

    def poll(self):
        return None if self.alive else 0

    def terminate(self):
        self.terminated, self.alive = True, False

    def kill(self):
        self.killed, self.alive = True, False

    def wait(self, timeout=None):
        self.reaped = True
        return 0


def _three_worker_layout():
    cfg = SpeedConfig(device_type="cpu", num_gpus=3, num_batches=3)
    plans = plan_replicas(resolve_speed_devices(cfg, 0, None), 1, 3)
    return cfg, worker_layout(plans, cfg)


def _fake_popen(monkeypatch, fail_at=None):
    started = []

    def _popen(*args, **kwargs):
        if len(started) == fail_at:
            raise OSError("simulated launch failure")
        return _FakeProcess(started)

    monkeypatch.setattr(speed.subprocess, "Popen", _popen)
    return started


@pytest.mark.parametrize("fail_at", [0, 1, 2])
def test_a_failed_launch_stops_every_started_worker(tmp_path, monkeypatch, fail_at):
    cfg, layout = _three_worker_layout()
    started = _fake_popen(monkeypatch, fail_at)
    with pytest.raises(OSError, match="simulated launch failure"):
        speed._launch(layout, {"config": cfg.to_json()}, tmp_path)
    assert len(started) == fail_at
    assert all(p.terminated and p.reaped for p in started)


@pytest.mark.parametrize("blocked", ["replica1_rank0.json", "replica2_rank0.log"], ids=["spec", "log"])
def test_a_failed_spec_or_log_stops_every_started_worker(tmp_path, monkeypatch, blocked):
    cfg, layout = _three_worker_layout()
    started = _fake_popen(monkeypatch)
    (tmp_path / blocked).mkdir()  # the file cannot be created
    with pytest.raises(OSError):
        speed._launch(layout, {"config": cfg.to_json()}, tmp_path)
    assert len(started) == (1 if blocked.startswith("replica1") else 2)
    assert all(p.terminated and p.reaped for p in started)


def test_a_failure_right_after_launch_stops_every_worker(tmp_path, monkeypatch):
    from _tiny_lm import VOCAB, write_tiny_checkpoint

    ckpt = write_tiny_checkpoint(tmp_path / "tiny")
    started = _fake_popen(monkeypatch)

    class _Broken:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("coordinator setup failed")

    monkeypatch.setattr(speed, "_Coordinator", _Broken)
    cfg = SpeedConfig(device_type="cpu", num_gpus=3, num_batches=3, batch_size=1, input_len=4, gen_tokens=2)
    prompts = speed.random_prompt_batches(VOCAB, batch_size=1, input_len=4, num_batches=3)
    with pytest.raises(RuntimeError, match="coordinator setup failed"):
        speed.run_speed_benchmark(ckpt, cfg, prompts, work_dir=tmp_path / "work")
    assert len(started) == 3 and all(p.terminated and p.reaped for p in started)


def test_stop_reaps_workers_that_ignore_terminate(monkeypatch):
    import subprocess

    class _Stubborn(_FakeProcess):
        def terminate(self):
            self.terminated = True  # keeps running

        def wait(self, timeout=None):
            if self.alive and timeout is not None:
                raise subprocess.TimeoutExpired("worker", timeout)
            self.reaped = True
            return 0

    started = []
    procs = [{"popen": _Stubborn(started)}, {"popen": _FakeProcess(started)}]
    speed._stop(procs, grace_s=0.0)
    assert started[0].killed and all(p.reaped for p in started)


def test_cli_builds_the_speed_config():
    from eval.__main__ import _parse_args, build_speed_config

    args = _parse_args([
        "--quant-model", "q", "--output-dir", "o", "--eval-mode", "ppl,speed",
        "--speed-gpus", "0,2", "--speed-tp-size", "2", "--speed-batch-size", "8",
        "--speed-num-batches", "16", "--speed-input-len", "512", "--speed-gen-tokens", "64",
        "--speed-warmup", "2", "--speed-repeats", "5", "--no-speed-ttft", "--speed-prompts", "random",
    ])
    cfg = build_speed_config(args)
    assert cfg.gpus == (0, 2) and cfg.gpus_per_replica == 2 and cfg.model_sharding == "tensor_parallel"
    assert (cfg.batch_size, cfg.num_batches, cfg.input_len, cfg.gen_tokens) == (8, 16, 512, 64)
    assert (cfg.warmup, cfg.repeats, cfg.measure_ttft, cfg.prompt_source) == (2, 5, False, "random")
    default = build_speed_config(_parse_args(["--quant-model", "q", "--output-dir", "o"]))
    assert default == SpeedConfig()
    layers = build_speed_config(_parse_args([
        "--quant-model", "q", "--output-dir", "o", "--speed-num-gpus", "4",
        "--speed-gpus-per-replica", "2", "--speed-sharding", "layers",
    ]))
    assert layers.total_gpus == 4 and layers.model_sharding == "layer_split"


def test_cli_rejects_bad_modes_and_speed_settings(tmp_path):
    from eval.__main__ import main

    with pytest.raises(SystemExit, match="unknown eval mode"):
        main(["--quant-model", str(tmp_path), "--output-dir", str(tmp_path), "--eval-mode", "ppl,fast"])
    with pytest.raises(SystemExit, match="batch_size"):
        main(["--quant-model", str(tmp_path), "--output-dir", str(tmp_path), "--eval-mode", "speed",
              "--speed-batch-size", "0"])
