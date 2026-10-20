"""Speed benchmark on real GPUs (skipped without the required hardware / packages).

* one GPU: report devices, memory and exact token counts;
* two GPUs as two replicas: batches split, outputs equal to one GPU;
* two GPUs as one tensor-parallel replica (NCCL): outputs equal to one GPU;
* two GPUs as one layer-split replica: outputs equal to one GPU;
* the vLLM backend on one GPU (needs vllm).

Uses the tiny saved Llama of ``_tiny_lm``; no download.
"""

from __future__ import annotations

import importlib.util

import pytest
import torch

from eval import speed
from eval.speed import SpeedConfig, random_prompt_batches, run_speed_benchmark
from _hardware import requires_cuda, requires_cuda_devices
from _tiny_lm import VOCAB, write_tiny_checkpoint


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return write_tiny_checkpoint(tmp_path_factory.mktemp("gpu-speed") / "tiny")


def _cfg(**overrides):
    fields = dict(batch_size=2, num_batches=4, input_len=16, gen_tokens=8, warmup=1, repeats=2, timeout_s=600)
    fields.update(overrides)
    return SpeedConfig(**fields)


def _run(checkpoint, tmp_path, cfg, monkeypatch):
    records = {}
    real = speed.summarize_speed

    def _keep(plans, c, repeat_records, ttft_records=None):
        records["repeats"] = repeat_records
        return real(plans, c, repeat_records, ttft_records)

    monkeypatch.setattr(speed, "summarize_speed", _keep)
    prompts = random_prompt_batches(VOCAB, batch_size=cfg.batch_size, input_len=cfg.input_len,
                                    num_batches=cfg.num_batches)
    report = run_speed_benchmark(checkpoint, cfg, prompts, work_dir=tmp_path / "work")
    tokens = {b["batch"]: b["tokens_sha256"] for r in records["repeats"][0] for b in r["batches"]}
    return report, tokens


@requires_cuda
def test_single_gpu(checkpoint, tmp_path, monkeypatch):
    report, _ = _run(checkpoint, tmp_path, _cfg(), monkeypatch)
    assert report["device_type"] == "cuda" and report["generated_tokens_exact"]
    allocation = report["parallelism"]["allocation"][0]
    assert allocation["devices"][0]["name"] == torch.cuda.get_device_name(0)
    assert allocation["memory"][0]["peak_allocated_gb"] > 0


@requires_cuda_devices(2)
@pytest.mark.parametrize(
    "overrides,shape",
    [
        (dict(num_gpus=2), (2, 1, "none")),
        (dict(num_gpus=2, gpus_per_replica=2), (1, 2, "tensor_parallel")),
        (dict(num_gpus=2, gpus_per_replica=2, sharding="layers"), (1, 2, "layer_split")),
    ],
    ids=["replicas", "tensor-parallel", "layer-split"],
)
def test_two_gpus_match_one(checkpoint, tmp_path, monkeypatch, overrides, shape):
    _, reference = _run(checkpoint, tmp_path / "one", _cfg(), monkeypatch)
    report, tokens = _run(checkpoint, tmp_path / "two", _cfg(**overrides), monkeypatch)
    par = report["parallelism"]
    assert (par["replicas"], par["gpus_per_replica"], par["model_sharding"]) == shape
    assert tokens == reference


@requires_cuda
@pytest.mark.skipif(importlib.util.find_spec("vllm") is None, reason="needs the vllm package")
def test_vllm_backend(checkpoint, tmp_path, monkeypatch):
    report, _ = _run(checkpoint, tmp_path, _cfg(backend="vllm", vllm_enforce_eager=True), monkeypatch)
    assert report["backend"] == "vllm" and report["generated_tokens_exact"]
    assert "vllm" in report["backend_versions"]
