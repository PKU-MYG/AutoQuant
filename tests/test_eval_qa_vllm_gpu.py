"""vLLM accuracy on real GPUs: HF / vLLM parity, replicas, tensor parallelism, throughput.

Skipped unless CUDA, lm-eval and vLLM are available. vLLM may live in another
environment: the conda env named ``vllm``, or ``AUTOQUANT_VLLM_PYTHON`` naming
its interpreter (lm-eval must be installed there too). Checks:

* one GPU (``num_gpus=1``; the default would use every visible GPU),
  bfloat16, the same local tasks and prompts: per-request
  log-likelihoods agree within a bf16 tolerance, at most 10% of the
  multiple-choice predictions change (the changed documents are printed), and
  the generative task scores within 10 points;
* a copy with the default rotation, float32: vLLM's transform method covers exactly the linears
  the eval loader wraps, in front of ``down_proj`` and across the heads, transforms tokens on every
  one and agrees with the HF eval far more closely than the same weights without the transforms;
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
from pathlib import Path

import pytest

from _hardware import requires_cuda, requires_cuda_devices

pytest.importorskip("lm_eval")
from eval.qa_vllm import conda_env_python  # noqa: E402

if importlib.util.find_spec("vllm") is None and not os.environ.get("AUTOQUANT_VLLM_PYTHON") \
        and conda_env_python() is None:
    pytest.skip("needs vllm here, AUTOQUANT_VLLM_PYTHON or a conda env named vllm", allow_module_level=True)

from eval.qa import QAConfig, run_qa_eval  # noqa: E402
from eval.qa_vllm import QABackendError, run_vllm_qa  # noqa: E402
from _lm_eval_tasks import write_local_tasks  # noqa: E402
from _tiny_lm import write_tiny_checkpoint  # noqa: E402

TASKS = ["aq_mc", "aq_mc_norm", "aq_gen"]


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("qa-gpu")
    ckpt = write_tiny_checkpoint(root / "tiny", seed=11, hidden=256, heads=4, kv_heads=2)
    return ckpt, write_local_tasks(root / "data", docs=64)


def _vllm(setup, out: Path, **overrides):
    ckpt, data = setup
    fields = dict(backend="vllm", dtype="bfloat16", log_samples=True, gpu_memory_utilization=0.3,
                  max_length=512, timeout_s=1800, num_gpus=1)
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


@requires_cuda
def test_online_hadamard_is_applied_like_the_hf_loader(setup, tmp_path):
    """A checkpoint with the default rotation (MLP width 1536 = 12 x 128 and 12 heads: non-symmetric
    factors): vLLM agrees with the eval loader's wrappers (HF), the engine reports exact coverage and
    transformed tokens on every layer, and the same weights without the transforms are another model.

    Both engines run in IEEE float32 (``TRITON_F32_DEFAULT=ieee``: vLLM's Triton attention
    otherwise uses TF32 for float32 inputs), so the comparison sees the transform and not
    kernel rounding; the bfloat16 parity of unrotated models is the test above."""
    import shutil

    import torch
    from transformers import AutoTokenizer

    from auto_quant.algorithms.transforms.rotation.record import mark_checkpoint
    from eval.model_loader import load_eval_model
    from _tiny_lm import write_tiny_rotated_checkpoint

    _, data = setup
    rotated, _ = write_tiny_rotated_checkpoint(tmp_path / "rotated", seed=11, hidden=768, heads=12, kv_heads=6)
    silent = tmp_path / "silent"  # the stored weights, without a word on what they need
    shutil.copytree(rotated, silent)
    (silent / "quant_config.json").unlink()
    mark_checkpoint(silent, None)
    tokenizer = AutoTokenizer.from_pretrained(rotated)
    model, _ = load_eval_model(rotated, dtype=torch.float32)
    hf = run_qa_eval(model.cuda().eval(), tokenizer, tasks=TASKS, dataset_root=data,
                     config=QAConfig(log_samples=True), output_dir=tmp_path / "hf")
    del model
    torch.cuda.empty_cache()
    with pytest.raises(ValueError, match="enforce-eager"):
        _vllm((rotated, data), tmp_path / "lazy")
    # a fresh Triton cache: kernels compiled earlier with the TF32 default are not reused
    ieee = {"enforce_eager": True, "dtype": "float32",
            "env": {"TRITON_F32_DEFAULT": "ieee", "TRITON_CACHE_DIR": str(tmp_path / "triton-ieee")}}
    vllm = _vllm((rotated, data), tmp_path / "vllm", **ieee)
    missing = _vllm((silent, data), tmp_path / "missing", **ieee)
    with pytest.raises(QABackendError):  # vLLM does not know the method config.json names
        run_vllm_qa(rotated, QAConfig(backend="vllm", num_gpus=1, gpu_memory_utilization=0.3, max_length=512, **ieee),
                    tasks=TASKS, work_dir=tmp_path / "unknown", dataset_root=data, rotate=False)

    record = vllm.report["online_hadamard"]
    assert record["transformed_linears"] == 4 and record["vllm_method"] == "auto_quant_online_hadamard"
    assert [(t["features"], t["block"], t["linears"], t["factor"], t["factor_symmetric"]) for t in record["transforms"]] \
        == [(768, 64, 2, 12, False), (1536, 1, 2, 12, False)]
    (replica,) = record["replicas"]
    assert replica["coverage"]["coverage"] == "exact" and replica["coverage"]["vllm_layers_transformed"] == 4
    assert replica["coverage"]["layer_kinds"] == ["RowParallelLinear"]
    assert replica["coverage"]["tensor_parallel_sizes"] == [1]
    assert replica["runtime"]["layers"] == 4 and replica["runtime"]["tokens_per_layer"] > 0
    assert "online Hadamard on 4 linears" in vllm.report["runtime_format"]["summary"]
    assert vllm.report["runtime_format"]["low_bit_kernels"] is False
    assert missing.report["online_hadamard"] is None

    hf_docs, vllm_docs = _samples(tmp_path / "hf"), _samples(tmp_path / "vllm" / "lm_eval")
    missing_docs = _samples(tmp_path / "missing" / "lm_eval")
    matched, control = _mean_ll_gap(hf_docs, vllm_docs), _mean_ll_gap(vllm_docs, missing_docs)
    print(f"mean |loglikelihood| gap (float32): vLLM with the transforms vs HF loader {matched:.6f}; "
          f"vLLM without the transforms vs with them {control:.6f}")
    assert control > 20 * matched
    hf_pred, vllm_pred = _predictions(hf_docs), _predictions(vllm_docs)
    changed = sorted(k for k in hf_pred if hf_pred[k] != vllm_pred[k])
    print(f"changed multiple-choice predictions, vLLM with the transforms vs HF loader: {len(changed)}/{len(hf_pred)} "
          f"{changed}")
    assert len(changed) <= 0.02 * len(hf_pred)
    assert abs(vllm.report["tasks"]["aq_gen"]["percent"] - hf.report["tasks"]["aq_gen"]["percent"]) <= 10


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
    result = _vllm(setup, tmp_path / "harness", num_gpus=2, dp_size=2, dp_mode="harness")
    effective = result.report["backend_config"]["effective"]
    assert effective["data_parallel_size"] == 2 and effective["batch_size"] == "auto"
    assert "Ray actors" in effective["engine_construction"]
    assert result.report["coverage"]["complete"]
