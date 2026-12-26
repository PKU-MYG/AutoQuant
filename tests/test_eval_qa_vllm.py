"""The vLLM accuracy backend without lm-eval, vLLM or a GPU.

* CLI flags reach ``QAConfig`` and the adapter / engine arguments; the GPU
  topology (tensor parallelism x replicas, by default one engine
  tensor-parallel over every visible GPU) maps onto physical GPU groups.
* The worker interpreter: this one when it imports vLLM, else the ``vllm``
  conda environment's; a clear error when none imports vLLM and lm-eval.
* Checkpoints needing wrappers the engine does not have (SpinQuant), and settings with
  which it could not prove to have the others, are refused before any worker (or, in the
  runner, any phase) starts; the plan of the others reaches the worker. What is in it:
  ``test_serving_plan.py``.
* The replica exchange runs every request exactly once and propagates a
  replica's failure to the others (in-process ``TCPStore``, threads).
* Worker processes and their process groups are stopped on a crash, a timeout,
  an error posted by the worker and a failed launch.
* The runner evaluates vLLM accuracy from the checkpoint without loading an HF
  model, after releasing the PPL / KL models, and records the report.

The end-to-end path with the real lm-eval adapter is in
``test_eval_qa_harness.py`` (needs lm-eval); real vLLM on GPUs in
``test_eval_qa_vllm_gpu.py``.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import threading
import time
import weakref
from collections import OrderedDict
from datetime import timedelta
from functools import partial
from pathlib import Path

import pytest

import eval.qa_vllm as qa_vllm
import eval.runner as runner
from eval.qa import QAConfig, QAResult, build_accuracy_report, summarize_performance
from eval.qa_vllm_worker import ReplicaGroup, TaskAborted, merge_shares, request_digest
from _tiny_lm import write_tiny_checkpoint


#: The real interpreter probe (the autouse fixture below replaces it for the other tests).
REAL_PROBE = qa_vllm.probe_python


@pytest.fixture(autouse=True)
def _probe_passes(monkeypatch):
    """Worker interpreters here are test scripts; the probe has its own tests."""
    monkeypatch.setattr(qa_vllm, "probe_python", lambda python, env, *a, **k: None)
    monkeypatch.setattr(qa_vllm, "_RESOLVED", {})


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return write_tiny_checkpoint(tmp_path_factory.mktemp("qa-vllm") / "tiny", seed=1)


def _with_config(path: Path, text: str, name: str = "config.yaml") -> Path:
    (path / name).write_text(text, encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def rotated(tmp_path_factory):
    path = write_tiny_checkpoint(tmp_path_factory.mktemp("qa-rot") / "quant", seed=2)
    return _with_config(path, "quant:\n  bits: 4\n  rotation:\n    enabled: true\n    mode: quarot\n"
                              "    online_compensation: true\n")


@pytest.fixture(scope="module")
def w4a4(tmp_path_factory):
    path = write_tiny_checkpoint(tmp_path_factory.mktemp("qa-w4a4") / "quant", seed=3)
    return _with_config(path, "quant:\n  bits: 4\n  a_bits: 4\n")


@pytest.fixture(scope="module")
def sidecar_w4a4(tmp_path_factory):
    path = write_tiny_checkpoint(tmp_path_factory.mktemp("qa-sidecar") / "quant", seed=4)
    return _with_config(path, json.dumps({"a_bits": 4}), "quant_config.json")


# -- CLI and configuration ----------------------------------------------------------------


def _parse(*argv):
    from eval.__main__ import _parse_args, build_qa_config

    return build_qa_config(_parse_args(["--quant-model", "q", "--output-dir", "o", *argv]))


def test_cli_defaults_keep_the_hf_backend():
    cfg = _parse()
    assert cfg.backend == "hf" and cfg.resolved_batch_size == 4
    assert _parse("--lm-eval-batch-size", "16").batch_size == 16
    assert _parse("--qa-batch-size", "auto").batch_size == "auto"


def test_cli_forwards_every_vllm_flag():
    cfg = _parse(
        "--qa-backend", "vllm", "--qa-gpus", "0,1,2,3", "--qa-tp-size", "2", "--qa-dp-size", "2",
        "--qa-limit", "50", "--qa-num-fewshot", "5", "--qa-seed", "3", "--qa-max-length", "2048",
        "--qa-dtype", "float16", "--qa-gpu-memory-utilization", "0.8", "--qa-max-num-seqs", "64",
        "--qa-max-num-batched-tokens", "8192", "--qa-enforce-eager", "--qa-max-batch-size", "32",
        "--qa-vllm-arg", "enable_prefix_caching=false", "--qa-vllm-arg", "kv_cache_dtype=fp8",
        "--qa-vllm-env", "VLLM_LOGGING_LEVEL=DEBUG", "--qa-vllm-python", "/envs/vllm/bin/python",
        "--qa-revision", "abc123", "--qa-apply-chat-template", "--no-qa-fewshot-as-multiturn",
        "--qa-log-samples", "--qa-timeout", "120",
    )
    assert cfg.gpus == (0, 1, 2, 3) and cfg.topology() == ([0, 1, 2, 3], 2, 2)
    assert (cfg.limit, cfg.num_fewshot, cfg.seed, cfg.max_length) == (50, 5, 3, 2048)
    assert (cfg.dtype, cfg.gpu_memory_utilization, cfg.max_num_seqs, cfg.max_num_batched_tokens) == (
        "float16", 0.8, 64, 8192)
    assert cfg.enforce_eager and cfg.log_samples and cfg.apply_chat_template and cfg.multiturn is False
    assert cfg.engine_args == {"enable_prefix_caching": False, "kv_cache_dtype": "fp8"}
    assert cfg.env == {"VLLM_LOGGING_LEVEL": "DEBUG"} and cfg.python == "/envs/vllm/bin/python"
    assert (cfg.revision, cfg.timeout_s, cfg.max_batch_size, cfg.resolved_batch_size) == ("abc123", 120.0, 32, "auto")


@pytest.mark.parametrize("argv, message", [
    (("--qa-tp-size", "2"), "apply to the vllm backend"),
    (("--qa-backend", "vllm", "--qa-num-gpus", "3", "--qa-tp-size", "2"), "cannot be split"),
    (("--qa-backend", "vllm", "--qa-vllm-arg", "novalue"), "KEY=VALUE"),
])
def test_cli_rejects_inconsistent_qa_options(argv, message, tmp_path):
    from eval.__main__ import main

    with pytest.raises(SystemExit, match=message):
        main(["--quant-model", "q", "--output-dir", str(tmp_path), "--eval-mode", "qa", *argv])


def test_adapter_and_engine_arguments(tiny):
    cfg = QAConfig(backend="vllm", num_gpus=4, tp_size=2, max_num_seqs=8, seed=5,
                   engine_args={"enforce_eager": True, "swap_space": 2})
    kwargs = qa_vllm.adapter_kwargs(cfg, str(tiny), str(tiny))
    assert kwargs == {
        "pretrained": str(tiny), "tokenizer": str(tiny), "revision": None, "tokenizer_revision": None,
        "trust_remote_code": True, "dtype": "bfloat16", "tensor_parallel_size": 2, "data_parallel_size": 1,
        "batch_size": "auto", "max_model_len": 4096, "gpu_memory_utilization": 0.9, "enforce_eager": True,
        "seed": 5, "max_num_seqs": 8, "swap_space": 2,
    }
    harness = qa_vllm.adapter_kwargs(QAConfig(backend="vllm", num_gpus=4, dp_size=4, dp_mode="harness",
                                              batch_size=8, max_length=1024), "m", "t")
    assert harness["data_parallel_size"] == 4 and harness["batch_size"] == 8 and harness["max_model_len"] == 1024
    default = qa_vllm.adapter_kwargs(QAConfig(backend="vllm").with_topology(4), str(tiny), str(tiny))
    assert (default["tensor_parallel_size"], default["data_parallel_size"], default["dtype"]) == (4, 1, "bfloat16")


def test_multimodal_checkpoints_get_text_only_media_limits(tmp_path, tiny):
    assert qa_vllm.text_only_mm_limits(tiny) is None
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": {}, "text_config": {}}), encoding="utf-8")
    assert qa_vllm.text_only_mm_limits(tmp_path) == {"image": 0, "video": 0}
    assert qa_vllm.adapter_kwargs(QAConfig(backend="vllm", num_gpus=1), str(tmp_path), "t")["limit_mm_per_prompt"] == {
        "image": 0, "video": 0}


def test_worker_plan_maps_replicas_to_physical_gpu_groups():
    cfg = QAConfig(backend="vllm", gpus=(0, 1, 2, 3), tp_size=2)
    plan = qa_vllm.plan_qa_workers(cfg, 4, "4,5,6,7")
    assert plan == [{"replica": 0, "gpus": [0, 1], "physical": ["4", "5"]},
                    {"replica": 1, "gpus": [2, 3], "physical": ["6", "7"]}]
    harness = qa_vllm.plan_qa_workers(QAConfig(backend="vllm", num_gpus=2, dp_mode="harness"), 2, None)
    assert harness == [{"replica": 0, "gpus": [0, 1], "physical": ["0", "1"]}]
    with pytest.raises(ValueError, match="not visible"):
        qa_vllm.plan_qa_workers(QAConfig(backend="vllm", gpus=(2,)), 2, None)
    with pytest.raises(RuntimeError, match="visible CUDA GPU"):
        qa_vllm.plan_qa_workers(QAConfig(backend="vllm"), 0, None)


def test_by_default_one_engine_is_tensor_parallel_over_every_visible_gpu(tiny, monkeypatch):
    monkeypatch.setattr(qa_vllm, "visible_gpu_count", lambda cfg: 4)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    cfg, workers = qa_vllm.plan_vllm_qa(QAConfig(backend="vllm"), tiny)
    assert (cfg.gpus, cfg.tp_size, cfg.dp_size) == ((0, 1, 2, 3), 4, 1)
    assert workers == [{"replica": 0, "gpus": [0, 1, 2, 3], "physical": ["4", "5", "6", "7"]}]
    assert qa_vllm.adapter_kwargs(cfg, str(tiny), str(tiny))["tensor_parallel_size"] == 4
    cfg, workers = qa_vllm.plan_vllm_qa(QAConfig(backend="vllm", tp_size=1), tiny)
    assert (cfg.tp_size, cfg.dp_size, len(workers)) == (1, 4, 4)


@pytest.mark.parametrize("visible", [3, 8])
def test_a_tensor_parallel_size_the_heads_cannot_take_is_refused(tiny, monkeypatch, visible):
    monkeypatch.setattr(qa_vllm, "visible_gpu_count", lambda cfg: visible)  # tiny: 4 query / 2 key-value heads
    with pytest.raises(ValueError, match=f"tensor parallelism over {visible} GPUs"):
        qa_vllm.plan_vllm_qa(QAConfig(backend="vllm"), tiny)
    qa_vllm.plan_vllm_qa(QAConfig(backend="vllm", num_gpus=2), tiny)


def _stub_probe(monkeypatch, ok: set):
    probed = []

    def probe(python, env, *args, **kwargs):
        probed.append(python)
        return None if python in ok else "cannot import lm_eval (ModuleNotFoundError: No module named 'lm_eval')"

    monkeypatch.setattr(qa_vllm, "probe_python", probe)
    return probed


def _vllm_importable_here(monkeypatch, importable: bool):
    real = qa_vllm.importlib.util.find_spec
    monkeypatch.setattr(qa_vllm.importlib.util, "find_spec",
                        lambda name, *a: (object() if importable else None) if name == "vllm" else real(name, *a))


def test_this_interpreter_runs_the_workers_when_it_imports_vllm(monkeypatch):
    monkeypatch.delenv("AUTOQUANT_VLLM_PYTHON", raising=False)
    _vllm_importable_here(monkeypatch, True)
    monkeypatch.setattr(qa_vllm, "conda_env_python", lambda name="vllm": "/envs/vllm/bin/python")
    probed = _stub_probe(monkeypatch, {sys.executable, "/envs/vllm/bin/python"})
    assert qa_vllm.resolve_worker_python(QAConfig(backend="vllm")) == (sys.executable,
                                                                     "this interpreter (it imports vllm)")
    assert probed == [sys.executable]


def test_otherwise_the_vllm_conda_environment_runs_them(monkeypatch):
    monkeypatch.delenv("AUTOQUANT_VLLM_PYTHON", raising=False)
    _vllm_importable_here(monkeypatch, False)
    monkeypatch.setattr(qa_vllm, "conda_env_python", lambda name="vllm": f"/envs/{name}/bin/python")
    probed = _stub_probe(monkeypatch, {"/envs/vllm/bin/python"})
    cfg = QAConfig(backend="vllm")
    assert qa_vllm.resolve_worker_python(cfg) == ("/envs/vllm/bin/python", "conda environment 'vllm'")
    assert qa_vllm.resolve_worker_python(cfg)[0] == "/envs/vllm/bin/python"
    assert probed == ["/envs/vllm/bin/python"]  # probed once

    # vLLM importable here but lm-eval missing next to it: the conda environment still runs them
    monkeypatch.setattr(qa_vllm, "_RESOLVED", {})
    _vllm_importable_here(monkeypatch, True)
    assert qa_vllm.resolve_worker_python(cfg)[0] == "/envs/vllm/bin/python"


def test_an_explicit_interpreter_wins_and_is_not_replaced(monkeypatch):
    monkeypatch.setattr(qa_vllm, "conda_env_python", lambda name="vllm": "/envs/vllm/bin/python")
    _stub_probe(monkeypatch, {"/x/python", "/env/python", "/envs/vllm/bin/python"})
    monkeypatch.setenv("AUTOQUANT_VLLM_PYTHON", "/env/python")
    assert qa_vllm.resolve_worker_python(QAConfig(backend="vllm")) == ("/env/python", "$AUTOQUANT_VLLM_PYTHON")
    assert qa_vllm.resolve_worker_python(QAConfig(backend="vllm", python="/x/python")) == (
        "/x/python", "--qa-vllm-python")
    with pytest.raises(qa_vllm.QABackendError, match="/broken/python \\(--qa-vllm-python\\): cannot import lm_eval"):
        qa_vllm.resolve_worker_python(QAConfig(backend="vllm", python="/broken/python"))


def test_no_interpreter_with_vllm_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("AUTOQUANT_VLLM_PYTHON", raising=False)
    _vllm_importable_here(monkeypatch, False)
    monkeypatch.setattr(qa_vllm, "conda_env_python", lambda name="vllm": None)
    with pytest.raises(qa_vllm.QABackendError) as info:
        qa_vllm.resolve_worker_python(QAConfig(backend="vllm"))
    message = str(info.value)
    assert "cannot import vllm" in message and "conda environment named 'vllm'" in message
    assert "--qa-vllm-python" in message and "lm-eval" in message


def test_the_probe_imports_the_modules_in_the_worker_environment(tmp_path):
    env = qa_vllm.worker_env(QAConfig(backend="vllm"), sys.executable)
    assert REAL_PROBE(sys.executable, env, modules=("json", "eval.qa_vllm_worker")) is None
    problem = REAL_PROBE(sys.executable, env, modules=("autoquant_no_such_module",))
    assert problem.startswith("cannot import autoquant_no_such_module (ModuleNotFoundError")
    assert REAL_PROBE(str(tmp_path / "missing-python"), env).startswith("cannot run it")
    fake_vllm = str(Path(__file__).resolve().parent / "_fake_vllm")
    env = {**env, "PYTHONPATH": os.pathsep.join([fake_vllm, env["PYTHONPATH"]])}
    assert REAL_PROBE(sys.executable, env, modules=("vllm",)) is None


def _conda_tree(root: Path, name: str, env_vars: dict | None = None) -> Path:
    prefix = root / "envs" / name
    (prefix / "conda-meta").mkdir(parents=True)
    (prefix / "bin").mkdir()
    python = prefix / "bin" / "python"
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    python.chmod(0o755)
    if env_vars is not None:
        (prefix / "conda-meta" / "state").write_text(json.dumps({"env_vars": env_vars}), encoding="utf-8")
    return python


def test_the_vllm_conda_environment_is_found_without_activation(tmp_path, monkeypatch):
    python = _conda_tree(tmp_path / "miniconda3", "vllm")
    monkeypatch.delenv("CONDA_ENVS_PATH", raising=False)
    monkeypatch.delenv("_CONDA_EXE", raising=False)
    monkeypatch.setenv("CONDA_EXE", str(tmp_path / "miniconda3" / "bin" / "conda"))
    assert qa_vllm.conda_env_python("vllm") == str(python)
    # a sibling of this interpreter's environment, without CONDA_EXE
    monkeypatch.setenv("CONDA_EXE", str(tmp_path / "nowhere" / "bin" / "conda"))
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "miniconda3" / "envs" / "autoquant"))
    assert qa_vllm.conda_env_python("vllm") == str(python)
    monkeypatch.setattr(qa_vllm.shutil, "which", lambda name: None)
    assert qa_vllm.conda_env_python("absent") is None


def test_workers_get_the_conda_environment_and_flashinfer_off(tmp_path, monkeypatch):
    python = _conda_tree(tmp_path / "base", "vllm", {"VLLM_USE_FLASHINFER_SAMPLER": "0", "FROM_ENV_VARS": "1"})
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "1")
    env = qa_vllm.worker_env(QAConfig(backend="vllm", num_gpus=2), str(python), ["3", "5"])
    assert env["PATH"].split(os.pathsep)[0] == str(python.parent)
    assert env["CONDA_PREFIX"] == str(python.parent.parent) and env["FROM_ENV_VARS"] == "1"
    assert env["VLLM_USE_FLASHINFER_SAMPLER"] == "0" and env["CUDA_VISIBLE_DEVICES"] == "3,5"
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(Path(qa_vllm.__file__).resolve().parents[1])
    # this interpreter (no env vars of its own): the caller's "1" is still replaced, --qa-vllm-env wins
    assert qa_vllm._interpreter_env(sys.executable) == {}
    assert qa_vllm.worker_env(QAConfig(backend="vllm"), sys.executable)["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
    override = qa_vllm.worker_env(QAConfig(backend="vllm", env={"VLLM_USE_FLASHINFER_SAMPLER": "1"}), sys.executable)
    assert override["VLLM_USE_FLASHINFER_SAMPLER"] == "1"


def test_workers_keep_their_progress_bars(tmp_path, monkeypatch):
    """vLLM divides by the elapsed time of its bar, which a disabled bar does not count."""
    monkeypatch.setenv("TQDM_DISABLE", "1")  # the HF accuracy path sets it in this process
    env = qa_vllm.worker_env(QAConfig(backend="vllm"), sys.executable)
    assert "TQDM_DISABLE" not in env
    ckpt = write_tiny_checkpoint(tmp_path / "tiny", seed=5)
    generate = (
        "import sys\n"
        "from eval.qa_vllm_worker import quiet_harness\n"
        "quiet_harness(progress_bars=True)\n"  # what the worker does first
        "from vllm import LLM, SamplingParams, TokensPrompt\n"
        "out = LLM(sys.argv[1]).generate([TokensPrompt([1, 2, 3])], SamplingParams(0.0, max_tokens=2), use_tqdm=True)\n"
        "assert len(out) == 1\n"
    )
    fake_vllm = str(Path(__file__).resolve().parent / "_fake_vllm")
    paths = {"PYTHONPATH": os.pathsep.join([fake_vllm, env["PYTHONPATH"]])}
    run = partial(subprocess.run, [sys.executable, "-c", generate, str(ckpt)], capture_output=True, text=True)
    done = run(env={**env, **paths})
    assert done.returncode == 0, done.stderr
    assert "ZeroDivisionError" in run(env={**env, **paths, "TQDM_DISABLE": "1"}).stderr


# -- compatibility ----------------------------------------------------------------------------


def _resolved(path, ckpt=None, rotate=None):
    from eval.speed import effective_checkpoint_config

    return effective_checkpoint_config(str(path), ckpt, rotate)


def _plan(path, cfg=None, rotate=None):
    return qa_vllm.plan_vllm_checkpoint(path, _resolved(path, rotate=rotate), cfg or QAConfig(backend="vllm", num_gpus=1))


@pytest.fixture(scope="module")
def spin(tmp_path_factory):
    path = write_tiny_checkpoint(tmp_path_factory.mktemp("qa-spin") / "quant", seed=5)
    return _with_config(path, json.dumps({"online_r4": True}), "spinquant_config.json")


@pytest.mark.parametrize("fixture", ["w4a4", "sidecar_w4a4", "rotated"])
def test_what_the_engine_has_to_apply(fixture, request):
    plan = _plan(request.getfixturevalue(fixture))
    turned = {name for name, spec in plan.linears.items() if spec.size}
    quantized = {spec.quantizer.bits for spec in plan.linears.values() if spec.quantizer is not None}
    assert turned == ({f"layers.{i}.mlp.down_proj" for i in range(2)} if fixture == "rotated" else set())
    assert quantized == (set() if fixture == "rotated" else {4})


def test_spinquant_is_refused(spin):
    with pytest.raises(ValueError, match="cannot evaluate .*SpinQuant"):
        _plan(spin)


def test_plain_and_explicitly_unrotated_checkpoints_need_nothing(tiny, rotated):
    assert _plan(tiny, QAConfig(backend="vllm", num_gpus=2, engine_args={"quantization": "x"})) is None
    assert _plan(rotated, rotate=False) is None


def test_settings_without_proof_are_refused(rotated):
    with pytest.raises(ValueError, match="tensor parallelism over 3 GPUs"):
        _plan(rotated, QAConfig(backend="vllm", num_gpus=3))
    with pytest.raises(ValueError, match="engine arguments quantization cannot be combined"):
        _plan(rotated, QAConfig(backend="vllm", num_gpus=1, engine_args={"quantization": "fp8"}))
    with pytest.raises(ValueError, match="--qa-dp-mode harness"):
        _plan(rotated, QAConfig(backend="vllm", num_gpus=2, dp_size=2, dp_mode="harness"))


def test_run_vllm_qa_refuses_before_any_worker_starts(spin, tmp_path, monkeypatch):
    def _no_launch(*args, **kwargs):
        raise AssertionError("a worker was started")

    monkeypatch.setattr(qa_vllm.subprocess, "Popen", _no_launch)
    with pytest.raises(ValueError, match="SpinQuant"):
        qa_vllm.run_vllm_qa(spin, QAConfig(backend="vllm", device_type="cpu"), tasks=["piqa"],
                            work_dir=tmp_path / "w")
    assert not (tmp_path / "w").exists()


@pytest.mark.parametrize("fixture", ["rotated", "w4a4", "tiny"])
def test_the_plan_reaches_the_worker(fixture, request, tmp_path, monkeypatch):
    monkeypatch.setattr(qa_vllm, "resolve_worker_python", lambda cfg: (cfg.python, "test"))
    worker = tmp_path / "capture.sh"  # python -m eval.qa_vllm_worker <spec.json>
    worker.write_text(f'#!/bin/sh\ncp "$3" "{tmp_path}/spec.json"\nexit 3\n', encoding="utf-8")
    worker.chmod(worker.stat().st_mode | stat.S_IXUSR)
    path = request.getfixturevalue(fixture)
    cfg = QAConfig(backend="vllm", device_type="cpu", python=str(worker), timeout_s=60)
    with pytest.raises(qa_vllm.QABackendError, match="exited with 3"):
        qa_vllm.run_vllm_qa(path, cfg, tasks=["piqa"], work_dir=tmp_path / "w")
    spec = json.loads((tmp_path / "spec.json").read_text(encoding="utf-8"))
    # the worker, which has vLLM, turns it into arguments of the engine
    assert not {"quantization", "hf_overrides", "worker_extension_cls"} & set(spec["adapter"])
    assert spec["adapter"]["enforce_eager"] is False
    plan = _plan(path)
    assert spec.get("serving_plan") == (None if plan is None else json.loads(json.dumps(plan.to_json())))


# -- replica exchange ---------------------------------------------------------------------------


def _store():
    from torch.distributed import TCPStore

    return TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False, timeout=timedelta(seconds=30))


def _client(port):
    from torch.distributed import TCPStore

    return TCPStore("127.0.0.1", port, is_master=False, timeout=timedelta(seconds=30))


def _ranks(world, body):
    master = _store()
    results, errors = [None] * world, [None] * world

    def run(rank):
        group = ReplicaGroup(_client(master.port), rank, world, timeout_s=20)
        try:
            results[rank] = body(group)
        except BaseException as exc:  # noqa: BLE001
            errors[rank] = exc

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    return results, errors


def test_merge_runs_every_request_exactly_once():
    total = 11
    parts = [list(range(total))[rank::3] for rank in range(3)]
    assert merge_shares(parts, total) == list(range(total))
    with pytest.raises(RuntimeError, match="returned 3 results for 4 requests"):
        merge_shares([[0, 3, 6], [1, 4, 7, 10], [2, 5, 8]], total)


def test_replicas_exchange_their_shares():
    requests = [type("R", (), {"args": (f"q{i}", "a"), "doc_id": i, "idx": 0, "task_name": "t"})() for i in range(7)]

    def body(group):
        group.begin_task(0)
        share = requests[group.rank :: group.world]
        parts = group.exchange(request_digest("loglikelihood", requests), [r.args[0] for r in share])
        group.end_task(0)
        return merge_shares(parts, len(requests))

    results, errors = _ranks(3, body)
    assert errors == [None] * 3
    assert results == [[f"q{i}" for i in range(7)]] * 3


def test_a_failed_replica_aborts_the_task_on_the_others():
    def body(group):
        group.begin_task(0)
        try:
            if group.rank == 1:
                group.abort("replica 1: RuntimeError: boom")
                return "failed"
            group.exchange("d", [])
            return "completed"
        except TaskAborted as exc:
            return f"aborted: {exc}"
        finally:
            group.end_task(0)

    results, errors = _ranks(3, body)
    assert errors == [None] * 3
    assert results == ["aborted: replica 1: RuntimeError: boom", "failed", "aborted: replica 1: RuntimeError: boom"]


def test_different_request_lists_are_detected():
    def body(group):
        group.begin_task(0)
        return group.exchange(f"digest-{group.rank}", [])

    _, errors = _ranks(2, body)
    assert all(isinstance(e, RuntimeError) and "different request lists" in str(e) for e in errors)


def test_combined_status_prefers_the_real_failure():
    def run(status, reason=None, error=None):
        return {"name": "t", "status": status, "reason": reason, "error": error, "start": 0.0, "end": 1.0,
                "meter": {"requests": {"loglikelihood": 0, "loglikelihood_rolling": 0, "generate_until": 0},
                          "executed": {"loglikelihood": 0, "loglikelihood_rolling": 0, "generate_until": 0},
                          "scored_sequences": 0, "scored_tokens": 0, "input_tokens": 0, "generated_tokens": 0,
                          "engine_s": 0.0, "calls": []}}

    def record(replica, task):
        return {"replica": replica, "resolved": ["t"], "unmatched": [], "task_config": {}, "tasks": [task],
                "engine": {"enable_prefix_caching": False}, "setup": {"engine_s": 1.0}}

    records = [record(0, run("failed", "aborted", "another replica failed: x")),
               record(1, run("failed", "error", "RuntimeError: boom"))]
    report = qa_vllm.assemble_report(records, tasks=["t"], cfg=QAConfig(backend="vllm", num_gpus=2),
                                     setup_s=1.0, total_s=2.0)
    assert report["tasks"]["t"]["status"] == "failed" and report["tasks"]["t"]["error"] == "RuntimeError: boom"
    assert report["coverage"]["failed"] == ["t"]


# -- worker lifecycle ---------------------------------------------------------------------------


def _script(path: Path, body: str) -> str:
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def _gone(pid: int, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def _child_pids(directory: Path) -> list[int]:
    return [int(p.read_text()) for p in directory.glob("*.pid")]


def _cfg(tmp_path, python, **overrides):
    pids = tmp_path / "pids"
    pids.mkdir(exist_ok=True)
    fields = dict(backend="vllm", device_type="cpu", python=python, env={"PIDS": str(pids)}, timeout_s=60)
    fields.update(overrides)
    return QAConfig(**fields), pids


def test_a_crashed_worker_fails_the_phase_and_its_process_group_is_killed(tiny, tmp_path):
    python = _script(tmp_path / "crash.sh", 'sleep 300 &\necho $! > "$PIDS/$$.pid"\necho "engine init failed" >&2\n'
                                           'exit 3\n')
    cfg, pids = _cfg(tmp_path, python, dp_size=2)
    with pytest.raises(qa_vllm.QABackendError, match="exited with 3") as info:
        qa_vllm.run_vllm_qa(tiny, cfg, tasks=["piqa"], work_dir=tmp_path / "w")
    assert "engine init failed" in str(info.value)
    children = _child_pids(pids)
    assert children and all(_gone(pid) for pid in children)


def test_a_hanging_worker_times_out_and_is_killed(tiny, tmp_path):
    python = _script(tmp_path / "hang.sh", 'sleep 300 &\necho $! > "$PIDS/$$.pid"\necho $$ > "$PIDS/$$.leader.pid"\n'
                                          'wait\n')
    cfg, pids = _cfg(tmp_path, python, timeout_s=1.5)
    started = time.monotonic()
    with pytest.raises(qa_vllm.QABackendError, match="timed out"):
        qa_vllm.run_vllm_qa(tiny, cfg, tasks=["piqa"], work_dir=tmp_path / "w")
    assert time.monotonic() - started < 40
    pids_found = _child_pids(pids) + [int(p.read_text()) for p in pids.glob("*.leader.pid")]
    assert len(pids_found) >= 2 and all(_gone(pid) for pid in pids_found)


def test_an_error_posted_by_the_worker_is_reported(tiny, tmp_path, monkeypatch):
    fake = tmp_path / "site" / "lm_eval"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("raise ImportError('lm-eval test double: not installed here')\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "site"))
    cfg = QAConfig(backend="vllm", device_type="cpu", python=sys.executable, timeout_s=120)
    with pytest.raises(qa_vllm.QABackendError, match="not installed here"):
        qa_vllm.run_vllm_qa(tiny, cfg, tasks=["piqa"], work_dir=tmp_path / "w")


def test_a_failed_launch_stops_the_workers_already_started(tiny, tmp_path, monkeypatch):
    python = _script(tmp_path / "hang.sh", 'echo $$ > "$PIDS/$$.pid"\nexec sleep 300\n')
    cfg, pids = _cfg(tmp_path, python, dp_size=2)
    real = qa_vllm.subprocess.Popen
    started = []

    def popen(*args, **kwargs):
        if started:
            raise OSError("cannot start the second worker")
        started.append(real(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(qa_vllm.subprocess, "Popen", popen)
    with pytest.raises(OSError, match="second worker"):
        qa_vllm.run_vllm_qa(tiny, cfg, tasks=["piqa"], work_dir=tmp_path / "w")
    assert started and started[0].returncode is not None


# -- runner integration ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("qa-runner")
    return write_tiny_checkpoint(root / "quant", seed=1), write_tiny_checkpoint(root / "fp", seed=2)


def _fake_report(backend, tasks):
    entries = {t: {"status": "completed", "metric": "acc,none", "value": 0.5, "percent": 50.0} for t in tasks}
    report = build_accuracy_report(requested=tasks, resolved=tasks, entries=entries, backend=backend)
    report["performance"] = summarize_performance({}, entries, setup_s=1.0, total_s=2.0, cache_policy={},
                                                  warmup_policy="none")
    return report


@pytest.fixture
def events(monkeypatch, tmp_path):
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

    def _ppl(model, tokenizer, datasets, **kwargs):
        role = next((r for r, ref in models.items() if ref() is model), "quant")
        log.append("ppl" if role == "quant" else f"ppl:{role}")
        return OrderedDict((f"PPL-{d}", 12.5) for d in datasets)

    def _kl(fp, q, tokenizer, datasets, **kwargs):
        log.append("kl")
        return OrderedDict((k, v) for d in datasets for k, v in ((f"PPL-{d}", 12.5), (f"KL-{d}", 0.01)))

    def _hf_qa(model, tokenizer, **kwargs):
        log.append("qa:hf")
        return QAResult(_fake_report("hf", ["piqa"]))

    def _vllm(target, cfg, *, tasks, role, tokenizer_source, work_dir, **kwargs):
        log.append(("qa:vllm", role, Path(target).name, Path(tokenizer_source).name,
                    all(ref() is None for ref in models.values())))
        return QAResult(_fake_report("vllm", list(tasks)))

    monkeypatch.setattr(runner, "load_eval_model", _load)
    monkeypatch.setattr(runner, "eval_ppl_datasets", _ppl)
    monkeypatch.setattr(runner, "run_kl_ppl", _kl)
    monkeypatch.setattr(runner, "run_qa_eval", _hf_qa)
    monkeypatch.setattr(runner, "place_model", lambda model, placement: model)
    monkeypatch.setattr(qa_vllm, "run_vllm_qa", _vllm)
    monkeypatch.setattr(qa_vllm, "resolve_worker_python", lambda cfg: (sys.executable, "test"))
    return log


def _run(tmp_path, eval_mode, *, quant=None, fp=None, qa=None, **kwargs):
    out = tmp_path / "eval"
    summary = runner.run_benchmark(
        quant_model=str(quant) if quant else None,
        fp_model=str(fp) if fp else None,
        output_dir=out,
        eval_mode=eval_mode,
        eval_datasets=["wikitext2"],
        qa_tasks=["piqa", "boolq"],
        qa=qa or QAConfig(backend="vllm", device_type="cpu"),
        **kwargs,
    )
    return summary, out


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_vllm_accuracy_alone_loads_no_hf_model(checkpoints, events, tmp_path):
    quant, _ = checkpoints
    summary, out = _run(tmp_path, "qa", quant=quant)
    assert events == [("qa:vllm", "quant", "quant", "quant", True)]
    assert summary["metrics"] == {"accuracy": {"piqa": 50.0, "boolq": 50.0, "acc_avg": 50.0}}
    assert summary["accuracy"]["backend"] == "vllm" and "performance" not in summary["accuracy"]
    assert summary["accuracy_performance"]["durations"]["setup_s"] == 1.0
    assert _read(out / "qa_results.json")["accuracy"] == summary["metrics"]["accuracy"]
    assert _read(out / "quant_results.json") == {"qa": {"piqa": 50.0, "boolq": 50.0, "acc_avg": 50.0},
                                                 "rotation_mode": "quarot"}
    assert summary["config"]["qa"]["backend"] == "vllm" and summary["config"]["lm_eval_batch_size"] == "auto"


def test_vllm_accuracy_starts_after_the_ppl_models_are_released(checkpoints, events, tmp_path):
    quant, fp = checkpoints
    summary, _ = _run(tmp_path, "both", quant=quant, fp=fp)
    assert events == ["load:fp", "load:quant", "kl", ("qa:vllm", "quant", "quant", "quant", True)]
    assert summary["metrics"]["kl"] == {"wikitext2": 0.01} and summary["metrics"]["accuracy"]["acc_avg"] == 50.0
    assert list(summary["phases"]) == ["ppl", "qa"]


def test_vllm_fp_baseline_uses_the_quant_tokenizer(checkpoints, events, tmp_path):
    quant, fp = checkpoints
    summary, out = _run(tmp_path, "both", quant=quant, fp=fp, eval_fp=True)
    assert events == ["load:fp", "ppl:fp", ("qa:vllm", "fp", "fp", "quant", True),
                      "load:fp", "load:quant", "kl", ("qa:vllm", "quant", "quant", "quant", True)]
    assert summary["fp_accuracy"]["backend"] == "vllm" and summary["fp_accuracy_performance"]
    assert summary["fp_metrics"]["accuracy"]["acc_avg"] == 50.0 and (out / "fp_qa_results.json").exists()
    assert list(summary["phases"]) == ["fp_ppl", "fp_qa", "ppl", "qa"]


def test_fp_only_vllm_accuracy(checkpoints, events, tmp_path):
    _, fp = checkpoints
    summary, out = _run(tmp_path, "qa", fp=fp)
    assert events == [("qa:vllm", "fp", "fp", "fp", True)]
    assert summary["metrics"]["accuracy"]["acc_avg"] == 50.0 and _read(out / "fp_results.json")["qa"]["piqa"] == 50.0


def test_unsupported_checkpoints_are_refused_before_any_phase(spin, events, tmp_path):
    with pytest.raises(ValueError, match="SpinQuant"):
        _run(tmp_path, "both", quant=spin)
    assert events == []


def test_no_vllm_interpreter_stops_before_any_phase(checkpoints, events, tmp_path, monkeypatch):
    quant, _ = checkpoints

    def _unavailable(cfg):
        raise qa_vllm.QABackendError("--qa-backend vllm needs a Python that imports vllm, lm_eval")

    monkeypatch.setattr(qa_vllm, "resolve_worker_python", _unavailable)
    with pytest.raises(qa_vllm.QABackendError, match="needs a Python"):
        _run(tmp_path, "both", quant=quant)
    assert events == []


def test_the_hf_backend_still_evaluates_wrapper_needing_checkpoints(rotated, events, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "load_eval_model", lambda path, **kwargs: (events.append("load:quant") or
                                                                          object(), None))
    summary, _ = _run(tmp_path, "qa", quant=rotated, qa=QAConfig())
    assert events == ["load:quant", "qa:hf"] and summary["accuracy"]["backend"] == "hf"


def test_a_failed_vllm_phase_keeps_the_ppl_metrics(checkpoints, events, tmp_path, monkeypatch):
    quant, _ = checkpoints

    def _boom(*args, **kwargs):
        raise qa_vllm.QABackendError("engine init failed")

    monkeypatch.setattr(qa_vllm, "run_vllm_qa", _boom)
    with pytest.raises(qa_vllm.QABackendError):
        _run(tmp_path, "both", quant=quant)
    written = _read(tmp_path / "eval" / "summary.json")
    assert written["metrics"] == {"ppl": {"wikitext2": 12.5}}
    assert written["accuracy"]["error"] == "QABackendError: engine init failed"
    assert written["phases"]["qa"]["failed"] is True


def test_hf_backend_records_its_report_too(checkpoints, events, tmp_path):
    quant, _ = checkpoints
    summary, out = _run(tmp_path, "qa", quant=quant, qa=QAConfig())
    assert events == ["load:quant", "qa:hf"]
    assert summary["accuracy"]["backend"] == "hf" and (out / "qa_results.json").exists()


_PROTOCOL_ONLY_WORKER = '''
import json, os, sys, time
from datetime import timedelta
from pathlib import Path
from torch.distributed import TCPStore

spec = json.loads(Path(sys.argv[-1]).read_text())
store = TCPStore("127.0.0.1", spec["store_port"], is_master=False, timeout=timedelta(seconds=30))
rank = spec["replica"]
store.add("ready", 1)
store.wait(["go"])
record = {"replica": rank, "pid": os.getpid(), "setup": {"engine_s": 0.5, "tasks_s": 0.1}, "engine": {},
          "versions": {}, "resolved": [], "unmatched": list(spec["tasks"]), "task_config": {}, "tasks": []}
Path(f"replica{rank}.json").write_text(json.dumps(record))
store.set(f"done:{rank}", "1")
store.add("done", 1)
open(os.path.join(os.environ["PIDS"], f"{os.getpid()}.pid"), "w").write(str(os.getpid()))
time.sleep(3600)  # an engine that never shuts down
'''


def test_a_worker_that_aborts_after_reporting_does_not_discard_the_results(tiny, tmp_path, caplog):
    """Real engines do this while the interpreter shuts down; it was fatal only if another replica was still running."""
    import sys

    end = "time.sleep(3600)  # an engine that never shuts down\n"
    assert _PROTOCOL_ONLY_WORKER.endswith(end)
    worker = tmp_path / "worker.py"
    worker.write_text(_PROTOCOL_ONLY_WORKER.removesuffix(end) + "time.sleep(2 * rank)\nos.abort()\n", encoding="utf-8")
    python = _script(tmp_path / "py.sh", f'exec "{sys.executable}" "{worker}" "$@"\n')
    cfg, _ = _cfg(tmp_path, python, dp_size=2)
    with caplog.at_level("WARNING", logger=qa_vllm.logger.name):
        result = qa_vllm.run_vllm_qa(tiny, cfg, tasks=["nothing"], work_dir=tmp_path / "w")
    assert result.report["coverage"]["unmatched"] == ["nothing"]
    assert caplog.text.count("exited with -6 after it had written its results") == 2


def test_a_worker_that_never_exits_after_reporting_is_killed(tiny, tmp_path, monkeypatch):
    import sys

    worker = tmp_path / "worker.py"
    worker.write_text(_PROTOCOL_ONLY_WORKER, encoding="utf-8")
    python = _script(tmp_path / "py.sh", f'exec "{sys.executable}" "{worker}" "$@"\n')
    cfg, pids = _cfg(tmp_path, python, timeout_s=600)
    monkeypatch.setattr(qa_vllm, "EXIT_GRACE_S", 1.0)
    started = time.monotonic()
    result = qa_vllm.run_vllm_qa(tiny, cfg, tasks=["nothing"], work_dir=tmp_path / "w")
    assert time.monotonic() - started < 60
    assert result.report["coverage"]["unmatched"] == ["nothing"] and dict(result) == {}
    assert all(_gone(pid) for pid in _child_pids(pids))
