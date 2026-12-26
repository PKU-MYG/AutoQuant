"""Both accuracy backends through the real lm-eval harness, on CPU (skipped without lm-eval).

The vLLM backend runs lm-eval's official ``vllm`` adapter and evaluator in real
worker processes; only the engine is the CPU test double of ``tests/_fake_vllm``
(the checkpoint's transformers model computing prompt log-probabilities and
greedy generations). That checks the integration: task semantics (likelihood
scoring for multiple choice, ``generate_until`` with stop strings for the
generative task), request distribution over replicas, coverage, counters,
engine arguments and worker cleanup. It says nothing about vLLM's kernels,
numerics or speed (``test_eval_qa_vllm_gpu.py``).

Tasks are local (``_lm_eval_tasks``); no download.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("lm_eval")

from eval.qa import QAConfig, run_qa_eval  # noqa: E402
from eval.qa_vllm import run_vllm_qa  # noqa: E402
from _lm_eval_tasks import BOOM_WORD, write_local_tasks  # noqa: E402
from _tiny_lm import write_tiny_checkpoint  # noqa: E402

FAKE_VLLM = Path(__file__).resolve().parent / "_fake_vllm"
TASKS = ["aq_mc", "aq_mc_norm", "aq_gen"]


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("qa-harness")
    return write_tiny_checkpoint(root / "tiny", seed=11), write_local_tasks(root / "data")


@pytest.fixture
def fake_vllm(monkeypatch, tmp_path):
    """Workers import the test double; each engine logs its arguments."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in (str(FAKE_VLLM), os.environ.get("PYTHONPATH")) if p))
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    log = tmp_path / "engines"
    log.mkdir()
    return log


def _vllm(setup, tmp_path, log, tasks=TASKS, **overrides):
    ckpt, data = setup
    fields = dict(backend="vllm", device_type="cpu", dtype="float32", log_samples=True, timeout_s=600,
                  python=sys.executable,
                  env={"AUTOQUANT_FAKE_VLLM_LOG": str(log), "AUTOQUANT_FAKE_VLLM_BOOM": BOOM_WORD[1:]})
    fields.update(overrides)
    name = f"vllm{fields.get('dp_size') or 1}"
    return run_vllm_qa(ckpt, QAConfig(**fields), tasks=tasks, work_dir=tmp_path / name / "work",
                       dataset_root=data, output_dir=tmp_path / name / "lm_eval")


def _hf(setup, tmp_path, tasks=TASKS):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt, data = setup
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    return run_qa_eval(model, tokenizer, tasks=tasks, dataset_root=data, config=QAConfig(log_samples=True),
                       output_dir=tmp_path / "hf" / "lm_eval")


def _samples(directory: Path) -> dict:
    out = {}
    for path in sorted(directory.glob("*.samples.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            doc = json.loads(line)
            out[(doc["task"], doc["doc_id"])] = doc["filtered_resps"]
    return out


def _engines(log: Path) -> list[dict]:
    return [json.loads(line) for p in sorted(log.glob("*.jsonl")) for line in p.read_text().splitlines()]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_hf_and_vllm_adapter_agree(setup, tmp_path, fake_vllm):
    hf = _hf(setup, tmp_path)
    vllm = _vllm(setup, tmp_path, fake_vllm)
    assert dict(vllm) == dict(hf) and set(dict(hf)) == {*TASKS, "acc_avg"}
    for name in TASKS:
        h, v = hf.report["tasks"][name], vllm.report["tasks"][name]
        assert (v["metric"], v["examples"]) == (h["metric"], h["examples"])
        hp, vp = hf.report["performance"]["tasks"][name], vllm.report["performance"]["tasks"][name]
        assert vp["requests"] == hp["requests"] and vp["scored_tokens"] == hp["scored_tokens"]
    assert hf.report["tasks"]["aq_mc_norm"]["metric"] == "acc_norm,none"
    assert hf.report["tasks"]["aq_gen"]["metric"] == "exact_match,none"

    hf_docs, vllm_docs = _samples(tmp_path / "hf" / "lm_eval"), _samples(tmp_path / "vllm1" / "lm_eval")
    assert hf_docs.keys() == vllm_docs.keys() and len(hf_docs) == 3 * 12
    changed = []
    for key, h in hf_docs.items():
        v = vllm_docs[key]
        if key[0] == "aq_gen":
            if h != v:
                changed.append(key)
            continue
        for (h_ll, h_greedy), (v_ll, v_greedy) in zip(h, v, strict=True):
            assert math.isclose(h_ll, v_ll, rel_tol=1e-4, abs_tol=1e-4), (key, h_ll, v_ll)
            assert h_greedy == v_greedy
    assert not changed, f"generations differ: {changed}"

    perf = vllm.report["performance"]
    assert perf["tasks"]["aq_gen"]["generated_tokens"] > 0
    assert perf["throughput"]["generated_tokens_per_s"] > 0 and perf["counts"]["examples"] == 36
    assert hf.report["performance"]["tasks"]["aq_gen"]["generated_tokens"] is None
    assert vllm.report["runtime_format"]["low_bit_kernels"] is False
    assert vllm.report["backend_config"]["effective"]["max_model_len"] == 4096


def test_lm_eval_takes_a_model_with_online_transforms(tmp_path, monkeypatch):
    """Its config.json names a method that only this repository knows. lm-eval 0.4.13 builds transformers' configuration
    of the method from the model it is given, where that is an error; for older releases the test does the same."""
    import torch
    from lm_eval.models import huggingface
    from transformers import AutoTokenizer
    from transformers.quantizers import AutoQuantizationConfig

    from _tiny_lm import write_tiny_rotated_checkpoint
    from auto_quant.algorithms.transforms.rotation.record import mark_set_aside, refuse_rotated_source
    from auto_quant.exceptions import AutoQuantConfigurationError
    from eval.model_loader import load_eval_model

    class LikeNewReleases(huggingface.HFLM):
        def __init__(self, pretrained, **kwargs):
            if isinstance(method := getattr(pretrained.config, "quantization_config", None), dict):
                AutoQuantizationConfig.from_dict(method)
            super().__init__(pretrained=pretrained, **kwargs)

    monkeypatch.setattr(huggingface, "HFLM", LikeNewReleases)
    rotated, _ = write_tiny_rotated_checkpoint(tmp_path / "rotated", seed=11)
    model, _ = load_eval_model(rotated, dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(rotated)
    with pytest.raises(ValueError, match="Unknown quantization type, got auto_quant_online_hadamard"):
        huggingface.HFLM(pretrained=model, tokenizer=tokenizer)
    result = run_qa_eval(model.eval(), tokenizer, tasks=["aq_mc"], dataset_root=write_local_tasks(tmp_path / "data"),
                         config=QAConfig())
    assert result.report["tasks"]["aq_mc"]["examples"]["effective"] == 12
    with pytest.raises(RuntimeError, match="lost"), mark_set_aside(model):
        assert getattr(model.config, "quantization_config", None) is None
        raise RuntimeError("lost")
    with pytest.raises(AutoQuantConfigurationError):  # the mark is back: this is no original to quantize
        refuse_rotated_source(model)


def test_two_replicas_match_one_and_split_every_request(setup, tmp_path, fake_vllm):
    one = _vllm(setup, tmp_path, fake_vllm)
    two = _vllm(setup, tmp_path, fake_vllm, dp_size=2)
    assert dict(two) == dict(one)
    assert _samples(tmp_path / "vllm2" / "lm_eval") == _samples(tmp_path / "vllm1" / "lm_eval")
    for name in TASKS:
        perf = two.report["performance"]["tasks"][name]
        assert perf["distribution_exact"] and len(perf["executed_per_replica"]) == 2
        assert sum(perf["executed_per_replica"]) == perf["requests_total"] == \
            one.report["performance"]["tasks"][name]["requests_total"]
        assert min(perf["executed_per_replica"]) >= perf["requests_total"] // 2
    assert two.report["parallelism"]["replicas"] == 2 and len(two.report["performance"]["replicas"]) == 2
    engines = _engines(fake_vllm)
    assert len(engines) == 3 and len({e["pid"] for e in engines}) == 3  # one engine per replica, built once
    assert not any(_alive(e["pid"]) for e in engines)


def test_failures_skips_and_unknown_names_are_covered(setup, tmp_path, fake_vllm):
    result = _vllm(setup, tmp_path, fake_vllm, tasks=["aq_mc", "aq_boom", "aq_missing", "not_a_task"], dp_size=2)
    report = result.report
    assert report["coverage"] == {
        "requested": ["aq_mc", "aq_boom", "aq_missing", "not_a_task"],
        "resolved": ["aq_boom", "aq_mc", "aq_missing"],
        "unmatched": ["not_a_task"],
        "completed": ["aq_mc"],
        "failed": ["aq_boom"],
        "skipped": ["aq_missing"],
        "complete": False,
    }
    assert "refused a prompt" in report["tasks"]["aq_boom"]["error"]
    assert report["tasks"]["aq_missing"]["reason"] == "dataset unavailable"
    assert report["average"]["tasks"] == ["aq_mc"] and set(dict(result)) == {"aq_mc", "acc_avg"}


def test_engine_arguments_and_environment_reach_the_engine(setup, tmp_path, fake_vllm):
    result = _vllm(setup, tmp_path, fake_vllm, tasks=["aq_mc"], max_num_seqs=8, seed=3, max_length=256,
                   gpu_memory_utilization=0.5, engine_args={"enable_prefix_caching": True})
    (engine,) = _engines(fake_vllm)
    args = engine["args"]
    assert (args["dtype"], args["max_model_len"], args["tensor_parallel_size"], args["max_num_seqs"]) == (
        "float32", 256, 1, 8)
    assert (args["seed"], args["gpu_memory_utilization"], args["enable_prefix_caching"]) == (3, 0.5, True)
    assert engine["flashinfer_sampler"] == "0" and engine["cuda_visible_devices"] is None
    effective = result.report["backend_config"]["effective"]
    assert effective["enable_prefix_caching"] is True and effective["max_num_seqs"] == 8
    assert result.report["performance"]["cache_policy"]["vllm_prefix_caching"] is True
    assert result.report["task_config"]["seeds"]["fewshot_random_seed"] == 3
    assert result.report["versions"]["vllm"] == "0.8.0+autoquant.test.double"


def test_cli_accuracy_only_with_vllm_loads_no_hf_model(setup, tmp_path, fake_vllm, monkeypatch):
    import eval.runner as runner
    from eval.__main__ import main

    def _no_load(*args, **kwargs):
        raise AssertionError("the HF model was loaded")

    monkeypatch.setattr(runner, "load_eval_model", _no_load)
    ckpt, data = setup
    out = tmp_path / "cli"
    monkeypatch.setenv("AUTOQUANT_VLLM_PYTHON", sys.executable)
    main(["--quant-model", str(ckpt), "--output-dir", str(out), "--eval-mode", "qa", "--dataset-root", str(data),
          "--tasks", "aq_mc,aq_gen", "--qa-backend", "vllm", "--qa-device", "cpu", "--qa-dp-size", "2",
          "--qa-dtype", "float32", "--qa-limit", "6", "--qa-vllm-env", f"AUTOQUANT_FAKE_VLLM_LOG={fake_vllm}"])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["accuracy"]["worker_python"] == {"path": sys.executable, "selected_by": "$AUTOQUANT_VLLM_PYTHON"}
    assert summary["accuracy"]["coverage"]["completed"] == ["aq_gen", "aq_mc"]
    assert summary["accuracy"]["tasks"]["aq_mc"]["examples"] == {"original": 12, "effective": 6}
    assert summary["accuracy_performance"]["counts"]["examples"] == 12
    assert summary["accuracy"]["parallelism"]["replicas"] == 2
    assert set(summary["metrics"]["accuracy"]) == {"aq_mc", "aq_gen", "acc_avg"}
    assert json.loads((out / "qa_results.json").read_text())["performance"] == summary["accuracy_performance"]
