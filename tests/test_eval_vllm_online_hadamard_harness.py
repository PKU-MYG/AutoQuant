"""The online Hadamard through the real lm-eval harness and worker processes, on CPU (skipped without lm-eval).

The checkpoint is a tiny model rotated by the real transform with the paired
``down_proj`` Hadamard (MLP width 96 = 12 x 8, a non-symmetric factor). The
vLLM backend runs lm-eval's official ``vllm`` adapter in real worker
processes with the real plugin (:mod:`eval.vllm_online_hadamard_plugin`), the
real worker checks and the real report; only the engine is the CPU test double
of ``tests/_fake_vllm``, whose row-parallel projections compute through the
registered quantization method as vLLM's do.

* With ``--qa-vllm-online-hadamard`` the backend scores the model the eval
  loader evaluates (wrappers restored, HF backend): same metrics, same
  generations, log-likelihoods equal to rounding; they are also those of the
  unrotated model. The report records the plan, exact coverage and the tokens
  each layer transformed.
* Negative control: the same stored weights without the transform (the
  checkpoint evaluated as unrotated) are another model.
* Two replicas each check their own engine and give the results of one.
* The CLI flag reaches the workers.

It says nothing about vLLM's own layers (``test_eval_vllm_online_hadamard_vllm.py``)
or kernels (``test_eval_qa_vllm_gpu.py``).

``AUTOQUANT_TEST_WORKER_PYTHON`` names the interpreter of the worker processes
(default: this one). It needs lm-eval with a ``vllm`` adapter that imports
there; some lm-eval versions also need Ray for that.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("lm_eval")

import torch  # noqa: E402

from eval.qa import QAConfig, run_qa_eval  # noqa: E402
from eval.qa_vllm import run_vllm_qa  # noqa: E402
from eval.vllm_online_hadamard import METHOD_NAME  # noqa: E402
from _lm_eval_tasks import write_local_tasks  # noqa: E402
from _tiny_lm import write_tiny_rotated_checkpoint  # noqa: E402

FAKE_VLLM = Path(__file__).resolve().parent / "_fake_vllm"
WORKER_PYTHON = os.environ.get("AUTOQUANT_TEST_WORKER_PYTHON") or sys.executable
TASKS = ["aq_mc", "aq_mc_norm", "aq_gen"]
OPT_IN = dict(enforce_eager=True, online_hadamard=True)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """``(rotated checkpoint, unrotated copy, task data)``."""
    root = tmp_path_factory.mktemp("oh-harness")
    rotated, original = write_tiny_rotated_checkpoint(root / "rotated", seed=11)
    plain = root / "plain"
    shutil.copytree(rotated, plain)
    (plain / "config.yaml").unlink()
    original.save_pretrained(plain)
    return rotated, plain, write_local_tasks(root / "data")


@pytest.fixture
def fake_vllm(monkeypatch):
    """Workers import the test double."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in (str(FAKE_VLLM), os.environ.get("PYTHONPATH")) if p))
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")


def _vllm(ckpt, data, out: Path, tasks=TASKS, rotate=None, **overrides):
    fields = dict(backend="vllm", device_type="cpu", dtype="float32", log_samples=True, timeout_s=600,
                  python=WORKER_PYTHON)
    fields.update(overrides)
    return run_vllm_qa(ckpt, QAConfig(**fields), tasks=tasks, work_dir=out / "work", dataset_root=data,
                       output_dir=out / "lm_eval", rotate=rotate)


def _hf(ckpt, data, out: Path):
    from transformers import AutoTokenizer

    from eval.model_loader import load_eval_model

    model, _ = load_eval_model(ckpt, dtype=torch.float32)
    return run_qa_eval(model, AutoTokenizer.from_pretrained(ckpt), tasks=TASKS, dataset_root=data,
                       config=QAConfig(log_samples=True), output_dir=out / "lm_eval")


def _samples(directory: Path) -> dict:
    out = {}
    for path in sorted(directory.glob("*.samples.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            doc = json.loads(line)
            out[(doc["task"], doc["doc_id"])] = doc["filtered_resps"]
    return out


def _mean_ll_gap(a: dict, b: dict) -> float:
    gaps = [abs(x[0] - y[0]) for k in a if k[0] != "aq_gen" for x, y in zip(a[k], b[k], strict=True)]
    return sum(gaps) / len(gaps)


def test_the_backend_scores_the_model_the_loader_evaluates(setup, tmp_path, fake_vllm):
    rotated, plain, data = setup
    hf = _hf(rotated, data, tmp_path / "hf")
    with pytest.raises(ValueError, match="--qa-vllm-online-hadamard"):
        _vllm(rotated, data, tmp_path / "refused")
    vllm = _vllm(rotated, data, tmp_path / "vllm", **OPT_IN)
    assert dict(vllm) == dict(hf) and set(dict(hf)) == {*TASKS, "acc_avg"}
    assert vllm.report["coverage"]["complete"] is True

    hf_docs, vllm_docs = _samples(tmp_path / "hf" / "lm_eval"), _samples(tmp_path / "vllm" / "lm_eval")
    assert hf_docs.keys() == vllm_docs.keys() and len(hf_docs) == 3 * 12
    for key, h in hf_docs.items():
        v = vllm_docs[key]
        if key[0] == "aq_gen":
            assert h == v, key
            continue
        for (h_ll, h_greedy), (v_ll, v_greedy) in zip(h, v, strict=True):
            assert math.isclose(h_ll, v_ll, rel_tol=1e-4, abs_tol=1e-4), (key, h_ll, v_ll)
            assert h_greedy == v_greedy

    record = vllm.report["online_hadamard"]
    assert record["transformed_linears"] == 2 and record["width"] == 96 and record["vllm_method"] == METHOD_NAME
    assert record["transform"]["factor"] == 12 and record["transform"]["factor_symmetric"] is False
    (replica,) = record["replicas"]
    coverage, runtime = replica["coverage"], replica["runtime"]
    assert coverage["coverage"] == "exact" and coverage["vllm_layers_transformed"] == 2
    assert coverage["vllm_layers_plain"] == 6  # per block: qkv_proj, o_proj, gate_up_proj
    assert coverage["layer_kinds"] == ["RowParallelLinear"] and coverage["transform_matches_the_loader"] is True
    assert runtime["layers"] == 2 and runtime["tokens_per_layer"] > 0 and runtime["transforms_per_gemm"] == 1
    summary = vllm.report["runtime_format"]["summary"]
    assert "online Hadamard on 2 linears" in summary and vllm.report["runtime_format"]["low_bit_kernels"] is False
    # the worker's engine record keeps a digest of the plan, not the plan
    (replica_file,) = (tmp_path / "vllm" / "work").glob("replica0.json")
    engine = json.loads(replica_file.read_text(encoding="utf-8"))["engine"]
    assert engine["quantization"] == METHOD_NAME
    assert engine["model_args"]["hf_overrides"]["quantization_config_dict_json"].startswith("<plan, sha256 ")

    # the rotated model with its transform is the unrotated model; without it, another one
    original = _vllm(plain, data, tmp_path / "plain")
    missing = _vllm(rotated, data, tmp_path / "missing", rotate=False)
    assert original.report["online_hadamard"] is None and missing.report["online_hadamard"] is None
    original_docs = _samples(tmp_path / "plain" / "lm_eval")
    missing_docs = _samples(tmp_path / "missing" / "lm_eval")
    matched, preserved = _mean_ll_gap(hf_docs, vllm_docs), _mean_ll_gap(original_docs, vllm_docs)
    control = _mean_ll_gap(missing_docs, vllm_docs)
    print(f"mean |loglikelihood| gap: vLLM double with the transform vs HF loader {matched:.3e}, vs the "
          f"unrotated model {preserved:.3e}; without the transform {control:.3e}")
    assert preserved < 1e-3 and control > 0.1 and control > 100 * max(matched, preserved)


def test_each_replica_checks_its_own_engine(setup, tmp_path, fake_vllm):
    rotated, _, data = setup
    one = _vllm(rotated, data, tmp_path / "one", tasks=["aq_mc"], **OPT_IN)
    two = _vllm(rotated, data, tmp_path / "two", tasks=["aq_mc"], dp_size=2, **OPT_IN)
    assert dict(two) == dict(one)
    assert _samples(tmp_path / "two" / "lm_eval") == _samples(tmp_path / "one" / "lm_eval")
    replicas = two.report["online_hadamard"]["replicas"]
    assert len(replicas) == 2 and len({r["coverage"]["engine_pid"] for r in replicas}) == 2
    assert all(r["coverage"]["coverage"] == "exact" and r["runtime"]["tokens_per_layer"] > 0 for r in replicas)
    total = sum(r["runtime"]["tokens_per_layer"] for r in replicas)
    assert total == one.report["online_hadamard"]["replicas"][0]["runtime"]["tokens_per_layer"]


def test_the_cli_flag_reaches_the_workers(setup, tmp_path, fake_vllm, monkeypatch):
    from eval.__main__ import main

    rotated, _, data = setup
    monkeypatch.setenv("AUTOQUANT_VLLM_PYTHON", WORKER_PYTHON)
    base = ["--quant-model", str(rotated), "--eval-mode", "qa", "--dataset-root", str(data), "--tasks", "aq_mc",
            "--qa-backend", "vllm", "--qa-device", "cpu", "--qa-dtype", "float32", "--qa-limit", "6"]
    with pytest.raises(ValueError, match="--qa-vllm-online-hadamard"):
        main([*base, "--output-dir", str(tmp_path / "refused")])
    with pytest.raises(ValueError, match="enforce-eager"):
        main([*base, "--output-dir", str(tmp_path / "lazy"), "--qa-vllm-online-hadamard"])
    out = tmp_path / "cli"
    main([*base, "--output-dir", str(out), "--qa-vllm-online-hadamard", "--qa-enforce-eager", "--qa-tp-size", "1"])
    summary = json.loads((out / "summary.json").read_text())
    accuracy = summary["accuracy"]
    assert accuracy["coverage"]["completed"] == ["aq_mc"]
    assert accuracy["online_hadamard"]["transformed_linears"] == 2
    assert accuracy["online_hadamard"]["replicas"][0]["coverage"]["coverage"] == "exact"
    assert accuracy["backend_config"]["requested"]["online_hadamard"] is True
