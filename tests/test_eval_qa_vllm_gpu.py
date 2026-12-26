"""vLLM accuracy on real GPUs: HF / vLLM parity, replicas, tensor parallelism, throughput.

Skipped unless CUDA, lm-eval and vLLM are available. vLLM may live in another
environment: the conda env named ``vllm``, or ``AUTOQUANT_VLLM_PYTHON`` naming
its interpreter (lm-eval must be installed there too). Checks:

* one GPU (``num_gpus=1``; the default would use every visible GPU),
  bfloat16, the same local tasks and prompts: per-request
  log-likelihoods agree within a bf16 tolerance, at most 10% of the
  multiple-choice predictions change (the changed documents are printed), and
  the generative task scores within 10 points;
* copies with the default rotation, without and with 8-bit activations and keys: with torch.compile and CUDA graphs the
  engine applies everything the eval loader restores, on one GPU and on two, and agrees with the HF eval far more
  closely than an engine that is told to leave it out; ``vllm.LLM(path)`` finds it by itself;
* the speed backend runs the same operations, on one GPU and on two;
* two replicas (2 GPUs): the same metrics as one, every request run once;
* one tensor-parallel engine over 2 GPUs (NCCL): the same predictions as TP=1;
* ``dp_mode="harness"`` (2 GPUs, needs Ray in the worker environment);
* throughput: setup separated from inference, positive request / token rates.

Uses a tiny Llama with a head size vLLM's attention kernels support; no download.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
from pathlib import Path

import pytest

from _hardware import requires_cuda, requires_cuda_devices

pytest.importorskip("lm_eval")
from eval.qa_vllm import conda_env_python  # noqa: E402

if importlib.util.find_spec("vllm") is None and not os.environ.get("AUTOQUANT_VLLM_PYTHON") \
        and conda_env_python() is None:
    pytest.skip("needs vllm here, AUTOQUANT_VLLM_PYTHON or a conda env named vllm", allow_module_level=True)

from eval.qa import QAConfig, run_qa_eval  # noqa: E402
from eval.qa_vllm import resolve_worker_python, run_vllm_qa  # noqa: E402
from _lm_eval_tasks import write_local_tasks  # noqa: E402
from _tiny_lm import VOCAB, write_tiny_checkpoint  # noqa: E402

TASKS = ["aq_mc", "aq_mc_norm", "aq_gen"]


def _engine_args() -> dict:
    """``AUTOQUANT_TEST_VLLM_ARGS``: engine arguments as JSON, for a machine where vLLM's default attention does not run or GPUs are shared."""
    return json.loads(os.environ.get("AUTOQUANT_TEST_VLLM_ARGS") or "{}")


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("qa-gpu")
    ckpt = write_tiny_checkpoint(root / "tiny", seed=11, hidden=256, heads=4, kv_heads=2)
    return ckpt, write_local_tasks(root / "data", docs=64)


def _vllm(setup, out: Path, **overrides):
    ckpt, data = setup
    fields = dict(backend="vllm", dtype="bfloat16", log_samples=True, gpu_memory_utilization=0.3,
                  max_length=512, timeout_s=1800, num_gpus=1, engine_args=_engine_args())
    fields.update(overrides)
    return run_vllm_qa(ckpt, QAConfig(**fields), tasks=TASKS, work_dir=out / "work", dataset_root=data,
                       output_dir=out / "lm_eval")


def _samples(directory: Path) -> dict:
    out = {}
    for path in sorted(directory.glob("*.samples.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            doc = json.loads(line)
            out[(doc["task"], doc["doc_id"])] = doc["filtered_resps"]
    return out


def _predictions(samples: dict) -> dict:
    return {k: max(range(len(v)), key=lambda i: v[i][0]) for k, v in samples.items() if k[0] != "aq_gen"}


@requires_cuda
def test_hf_and_vllm_agree_on_one_gpu(setup, tmp_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt, data = setup
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16).cuda().eval()
    hf = run_qa_eval(model, AutoTokenizer.from_pretrained(ckpt), tasks=TASKS, dataset_root=data,
                     config=QAConfig(log_samples=True), output_dir=tmp_path / "hf")
    del model
    torch.cuda.empty_cache()
    vllm = _vllm(setup, tmp_path / "vllm")

    hf_docs, vllm_docs = _samples(tmp_path / "hf"), _samples(tmp_path / "vllm" / "lm_eval")
    assert hf_docs.keys() == vllm_docs.keys()
    for key, h in hf_docs.items():
        if key[0] == "aq_gen":
            continue
        for (h_ll, _), (v_ll, _) in zip(h, vllm_docs[key], strict=True):
            assert math.isclose(h_ll, v_ll, rel_tol=0.05, abs_tol=0.1), (key, h_ll, v_ll)
    hf_pred, vllm_pred = _predictions(hf_docs), _predictions(vllm_docs)
    changed = sorted(k for k in hf_pred if hf_pred[k] != vllm_pred[k])
    print(f"changed multiple-choice predictions: {len(changed)}/{len(hf_pred)} {changed}")
    assert len(changed) <= 0.1 * len(hf_pred)
    assert abs(vllm.report["tasks"]["aq_gen"]["percent"] - hf.report["tasks"]["aq_gen"]["percent"]) <= 10

    perf = vllm.report["performance"]
    assert perf["durations"]["setup_s"] > 0 and perf["durations"]["inference_s"] > 0
    assert perf["throughput"]["requests_per_s"] > 0 and perf["throughput"]["generated_tokens_per_s"] > 0
    assert vllm.report["runtime_format"]["kernels"].startswith("dense bfloat16")


def _mean_ll_gap(a: dict, b: dict) -> float:
    gaps = [abs(x[0] - y[0]) for k in a if k[0] != "aq_gen" for x, y in zip(a[k], b[k], strict=True)]
    return sum(gaps) / len(gaps)


@pytest.fixture(scope="module", params=[{}, {"a_bits": 8, "k_bits": 8}], ids=["W16", "A8K8"])
def rotated(request, tmp_path_factory, setup):
    """A checkpoint with the default rotation (MLP width 1536 = 12 x 128 and 12 heads: non-symmetric factors), and its HF results."""
    import torch
    from transformers import AutoTokenizer

    from auto_quant.algorithms.transforms.rotation.record import write_settings
    from eval.model_loader import load_eval_model
    from _tiny_lm import write_tiny_rotated_checkpoint

    root = tmp_path_factory.mktemp("rotated")
    path, _ = write_tiny_rotated_checkpoint(root / "model", seed=11, hidden=768, heads=12, kv_heads=6)
    settings = json.loads((path / "quant_config.json").read_text())
    if request.param:
        settings["rotation"]["qk_hadamard"] = True  # R3, part of the default where keys are quantized
        write_settings(path, {**settings, **request.param})
    model, _ = load_eval_model(path, dtype=torch.bfloat16)
    hf = run_qa_eval(model.cuda().eval(), AutoTokenizer.from_pretrained(path), tasks=TASKS, dataset_root=setup[1],
                     config=QAConfig(log_samples=True), output_dir=root / "hf")
    del model
    torch.cuda.empty_cache()
    return path, bool(request.param), hf, _samples(root / "hf")


@pytest.mark.parametrize("ranks", [1, pytest.param(2, marks=requires_cuda_devices(2))])
@requires_cuda
def test_the_engine_applies_what_the_hf_loader_does(rotated, setup, tmp_path, ranks):
    path, quantized, hf, hf_docs = rotated
    vllm = _vllm((path, setup[1]), tmp_path / "vllm", num_gpus=ranks)
    without = run_vllm_qa(path, QAConfig(backend="vllm", dtype="bfloat16", log_samples=True, gpu_memory_utilization=0.3, max_length=512,
                                         num_gpus=1, engine_args=_engine_args()),
                          tasks=TASKS, work_dir=tmp_path / "without", dataset_root=setup[1], output_dir=tmp_path / "wrong", rotate=False)

    record = vllm.report["serving_plan"]
    assert record["vllm_method"] == "auto_quant_online_hadamard"
    assert record["source"]["wrappers"] == {"online_hadamard": 4, "act_quant": 14 * quantized, "key_cache": 2 * quantized}
    (replica,) = record["replicas"]
    assert len(replica["ranks"]) == ranks
    for applied in replica["ranks"]:  # per layer: o_proj, down_proj; the fused linears, H q and Q(H k)
        assert applied["operations"] == applied["fused_kernels"] == (12 if quantized else 4) and applied["rows_per_operation"] > 0
    assert vllm.report["backend_config"]["effective"]["enforce_eager"] is False
    assert vllm.report["runtime_format"]["low_bit_kernels"] is False
    assert all(r["operations"] == 0 or quantized for r in without.report["serving_plan"]["replicas"][0]["ranks"])

    vllm_docs, wrong_docs = _samples(tmp_path / "vllm" / "lm_eval"), _samples(tmp_path / "wrong")
    matched, control = _mean_ll_gap(hf_docs, vllm_docs), _mean_ll_gap(hf_docs, wrong_docs)
    print(f"mean |loglikelihood| gap to the HF loader: {matched:.5f}, without the transforms {control:.5f}")
    assert control > 10 * matched
    hf_pred, vllm_pred = _predictions(hf_docs), _predictions(vllm_docs)
    assert sum(hf_pred[k] != vllm_pred[k] for k in hf_pred) <= 0.1 * len(hf_pred)


@requires_cuda
def test_eager_and_compiled_engines_agree(rotated, setup, tmp_path):
    path, *_ = rotated
    eager, compiled = (_vllm((path, setup[1]), tmp_path / name, enforce_eager=name == "eager") for name in ("eager", "compiled"))
    assert [r["operations"] for r in eager.report["serving_plan"]["replicas"][0]["ranks"]] \
        == [r["operations"] for r in compiled.report["serving_plan"]["replicas"][0]["ranks"]]
    gap = _mean_ll_gap(_samples(tmp_path / "eager" / "lm_eval"), _samples(tmp_path / "compiled" / "lm_eval"))
    assert gap < 0.05


@pytest.mark.skipif(importlib.util.find_spec("vllm") is None, reason="the speed backend runs vLLM in this environment")
@pytest.mark.parametrize("ranks", [1, pytest.param(2, marks=requires_cuda_devices(2))])
@requires_cuda
def test_the_speed_backend_times_the_model_the_hf_loader_builds(rotated, tmp_path, ranks):
    from eval.speed import SpeedConfig, random_prompt_batches, run_speed_benchmark

    path, quantized, *_ = rotated
    cfg = SpeedConfig(backend="vllm", num_gpus=ranks, gpus_per_replica=ranks, batch_size=4, num_batches=2, input_len=64, gen_tokens=8,
                      repeats=1, vllm_gpu_memory_utilization=0.3, vllm_engine_args=_engine_args())
    prompts = random_prompt_batches(VOCAB, batch_size=4, input_len=64, num_batches=2)
    report = run_speed_benchmark(path, cfg, prompts, work_dir=tmp_path / "speed")
    runtime = report["runtime_format"]
    assert len(runtime["serving_plan"]["ranks"]) == ranks and runtime["low_bit_kernels"] is False
    for applied in runtime["serving_plan"]["ranks"]:
        assert applied["operations"] == applied["fused_kernels"] == (12 if quantized else 4) and applied["rows_per_operation"] > 0


@requires_cuda_devices(2)
def test_two_replicas_match_one(setup, tmp_path):
    one = _vllm(setup, tmp_path / "one")
    two = _vllm(setup, tmp_path / "two", num_gpus=2, tp_size=1)
    assert dict(two) == dict(one)
    assert _predictions(_samples(tmp_path / "two" / "lm_eval")) == _predictions(_samples(tmp_path / "one" / "lm_eval"))
    for perf in two.report["performance"]["tasks"].values():
        assert perf["distribution_exact"] and len(perf["executed_per_replica"]) == 2
    physical = [a["physical_gpus"] for a in two.report["parallelism"]["allocation"]]
    assert len({tuple(p) for p in physical}) == 2


@requires_cuda_devices(2)
def test_tensor_parallel_engine(setup, tmp_path):
    tp1 = _vllm(setup, tmp_path / "tp1")
    tp2 = _vllm(setup, tmp_path / "tp2", num_gpus=2)  # the default split: one engine over both GPUs
    assert tp2.report["backend_config"]["effective"]["tensor_parallel_size"] == 2
    assert tp2.report["parallelism"]["replicas"] == 1
    p1, p2 = _predictions(_samples(tmp_path / "tp1" / "lm_eval")), _predictions(_samples(tmp_path / "tp2" / "lm_eval"))
    assert sum(p1[k] != p2[k] for k in p1) <= 0.1 * len(p1)
    assert abs(tp2["acc_avg"] - tp1["acc_avg"]) <= 10


@requires_cuda_devices(2)
def test_harness_data_parallel(setup, tmp_path):
    if subprocess.run([resolve_worker_python(QAConfig(backend="vllm"))[0], "-c", "import ray"], capture_output=True).returncode:
        pytest.skip("needs Ray in the environment of the workers")
    result = _vllm(setup, tmp_path / "harness", num_gpus=2, dp_size=2, dp_mode="harness")
    effective = result.report["backend_config"]["effective"]
    assert effective["data_parallel_size"] == 2 and effective["batch_size"] == "auto"
    assert "Ray actors" in effective["engine_construction"]
    assert result.report["coverage"]["complete"]
