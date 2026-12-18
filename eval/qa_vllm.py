"""Accuracy (lm-eval) with the official vLLM adapter, in fresh worker processes.

:func:`run_vllm_qa` evaluates a checkpoint with lm-eval's ``vllm`` model
(``lm_eval.models.vllm_causallms.VLLM``) loaded straight from the checkpoint
files: the eval process holds no model for it. The runner calls it after the
PPL / KL models are released.

GPU use (:meth:`eval.qa.QAConfig.topology`): ``--qa-gpus`` / ``--qa-num-gpus``,
else every visible GPU; by default one engine is tensor-parallel over all of
them (``tp_size`` = GPUs, one replica).

* ``tp_size`` GPUs shard one engine by tensor parallelism inside vLLM (its
  ranks are one replica, not several);
* ``dp_size`` replicas, ``dp_mode="replicas"`` (default): one worker process
  per GPU group, each with its own engine (adapter ``data_parallel_size=1``)
  and ``CUDA_VISIBLE_DEVICES`` set before it starts. Every replica builds the
  same requests as a single-process run (same tasks, documents, few-shot
  contexts and order), runs an interleaved share of every request call through
  the adapter's own methods and exchanges the results over the parent's
  ``TCPStore``; the merge checks that each request ran exactly once. Engines
  are built once, before a common start signal.
* ``dp_mode="harness"``: one worker with all the GPUs and the adapter's own
  ``data_parallel_size`` (Ray actors). The adapter then forces automatic
  batching and builds the engines inside every request-type call, so engine
  construction is part of the measured inference time (the report says so).

Compatibility: vLLM loads the stored weights as they are. It cannot apply the
online rotations (QuaRot online Hadamard, SpinQuant) or the activation
quantization the eval loader restores, so such checkpoints are refused before
any model or worker starts (:func:`check_vllm_qa_support`). With
``--qa-vllm-online-hadamard`` the QuaRot online Hadamard (``down_proj``) is
applied inside the engine instead (:mod:`eval.vllm_online_hadamard`):
:func:`plan_vllm_online_hadamard` reads the wrapped linears back from the
loader's own restore code, the workers run them through the transform method
of :mod:`eval.vllm_online_hadamard_plugin` and fail the phase unless the engine
transformed exactly those linears during the tasks; it needs
``--qa-enforce-eager`` and ``--qa-tp-size 1``. SpinQuant rotations and
activation quantization stay refused. A dense fake-quant checkpoint runs as
dense weights; ``runtime_format`` states whether vLLM used low-bit kernels and
on how many linears it applied the online Hadamard.

Interpreter (:func:`resolve_worker_python`): vLLM usually lives in another
environment than ``python -m eval``. The workers run ``--qa-vllm-python`` /
``$AUTOQUANT_VLLM_PYTHON`` when given, else this interpreter when it can import
vLLM, else the python of the conda environment named ``vllm``. The chosen
interpreter must import vLLM, lm-eval and this repository's worker module (a
subprocess probe, before any phase runs); otherwise the evaluation stops with
the reasons.

Lifecycle: every worker starts its own process session, which vLLM's engine
and tensor-parallel processes inherit. On success, error, timeout or interrupt
the parent terminates and then kills each worker's whole process group before
reaping it. On Linux a worker also gets SIGTERM if the eval process dies.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Sequence

from eval.qa import (
    VLLM_DEFAULT_MAX_MODEL_LEN,
    QAConfig,
    QAResult,
    _resolve_custom_task_dir,
    build_accuracy_report,
    failed_entry,
    log_coverage,
    summarize_performance,
    task_performance,
)

logger = logging.getLogger("auto_quant.eval")

_REPO_ROOT = Path(__file__).resolve().parents[1]
#: Set in each worker (only ``--qa-vllm-env`` overrides them). FlashInfer's sampler
#: JIT-compiles with nvcc; greedy decoding and prompt log-probabilities never use it.
WORKER_ENV = {"VLLM_USE_FLASHINFER_SAMPLER": "0"}
#: Set in each worker unless the caller's environment already sets them.
WORKER_ENV_DEFAULTS = {
    "TOKENIZERS_PARALLELISM": "false",
    "HF_DATASETS_TRUST_REMOTE_CODE": "1",
    "TQDM_DISABLE": "1",
}
#: Conda environment whose python runs the workers when this interpreter cannot import vLLM.
VLLM_CONDA_ENV = "vllm"
#: Modules the worker interpreter must import.
WORKER_MODULES = ("vllm", "lm_eval", "eval.qa_vllm_worker")


#: Seconds the workers get to exit on their own after reporting ``done``.
EXIT_GRACE_S = 120.0


class QABackendError(RuntimeError):
    """A vLLM accuracy worker failed; the message carries its error and log tail."""


def check_vllm_qa_support(model_path: str | Path, ckpt_cfg, cfg: QAConfig | None = None) -> None:
    """Refuse a checkpoint whose evaluated model needs wrappers vLLM cannot apply.

    ``ckpt_cfg`` is the resolved restore configuration
    (:func:`eval.speed.effective_checkpoint_config`). With
    ``cfg.online_hadamard`` the QuaRot online Hadamard alone passes here and is
    planned, with its engine requirements, by :func:`plan_vllm_online_hadamard`.
    """
    from eval.speed import needs_online_wrappers
    from eval.vllm_online_hadamard import WRAPPER_LABEL

    wrappers = needs_online_wrappers(ckpt_cfg, model_path)
    opted_in = bool(cfg is not None and cfg.online_hadamard)
    refused = [w for w in wrappers if not (opted_in and w == WRAPPER_LABEL)]
    if not refused:
        return
    if WRAPPER_LABEL in refused and len(wrappers) == 1:
        raise ValueError(
            f"--qa-backend vllm cannot evaluate {model_path}: it needs {WRAPPER_LABEL}, which vLLM does "
            "not apply on its own (it loads the stored weights only), so the accuracy would not be that "
            "of the evaluated model. Pass --qa-vllm-online-hadamard (with --qa-enforce-eager and "
            "--qa-tp-size 1) to apply it inside the engine, or use --qa-backend hf (the default)."
        )
    raise ValueError(
        f"--qa-backend vllm cannot evaluate {model_path}: it needs {', '.join(wrappers)}, and vLLM "
        f"does not apply {', '.join(refused)} (it loads the stored weights only), so the accuracy would "
        "not be that of the evaluated model. Use --qa-backend hf (the default)."
    )


def plan_vllm_online_hadamard(model_path: str | Path, ckpt_cfg, cfg: QAConfig):
    """The online Hadamard the workers must apply to ``model_path`` (``None``: the checkpoint has none).

    ``ckpt_cfg`` is the resolved restore configuration and ``cfg`` the QA
    configuration (its topology resolved by :func:`plan_vllm_qa` when the GPUs
    are known). Only with ``cfg.online_hadamard``; raises ``ValueError`` when
    the engine settings cannot apply the transform
    (:func:`eval.vllm_online_hadamard.online_hadamard_refusals`).
    """
    from eval.speed import needs_online_wrappers
    from eval.vllm_online_hadamard import WRAPPER_LABEL, online_hadamard_refusals, plan_online_hadamard

    if not cfg.online_hadamard or WRAPPER_LABEL not in needs_online_wrappers(ckpt_cfg, model_path):
        return None
    problems = online_hadamard_refusals(cfg)
    if problems:
        raise ValueError(
            f"--qa-backend vllm cannot apply the online Hadamard of {model_path}: " + "; ".join(problems)
        )
    return plan_online_hadamard(model_path, ckpt_cfg)


def check_tensor_parallel(model_path: str | Path, tp: int) -> None:
    """Refuse a tensor-parallel size vLLM would reject for a local checkpoint's attention heads."""
    if tp == 1:
        return
    try:
        data = json.loads((Path(str(model_path)) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    text = data.get("text_config") if isinstance(data.get("text_config"), dict) else data
    heads, kv_heads = text.get("num_attention_heads"), text.get("num_key_value_heads")
    bad = isinstance(heads, int) and heads % tp
    if isinstance(kv_heads, int) and kv_heads > 0:
        bad = bad or (kv_heads % tp if tp <= kv_heads else tp % kv_heads)
    if bad:
        raise ValueError(
            f"--qa-backend vllm: tensor parallelism over {tp} GPUs does not divide the attention heads of "
            f"{model_path} ({heads} query / {kv_heads} key-value heads); choose the GPUs with --qa-gpus / "
            "--qa-num-gpus, or split them into replicas with --qa-dp-size / --qa-tp-size"
        )


def visible_gpu_count(cfg: QAConfig) -> int:
    """GPUs the workers can use: CUDA devices visible here, or one slot per requested GPU on cpu."""
    if cfg.device_type != "cuda":
        return (cfg.tp_size or 1) * (cfg.dp_size or 1)
    import torch

    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def plan_vllm_qa(cfg: QAConfig, model_ref: str | Path) -> tuple[QAConfig, list[dict]]:
    """``cfg`` with its GPU topology fixed for the visible GPUs, and the worker processes."""
    visible = visible_gpu_count(cfg)
    resolved = cfg.with_topology(visible)
    workers = plan_qa_workers(resolved, visible, os.environ.get("CUDA_VISIBLE_DEVICES"))
    check_tensor_parallel(model_ref, resolved.topology()[1])
    return resolved, workers


def plan_qa_workers(cfg: QAConfig, visible_count: int, cuda_visible_devices: str | None) -> list[dict]:
    """One entry per worker process: ``{"replica", "gpus", "physical"}``."""
    from eval.speed import visible_physical_ids

    indices, tp, dp = cfg.topology(visible_count)
    if cfg.device_type == "cpu":
        physical = [f"cpu-slot-{i}" for i in indices]
    else:
        if visible_count < 1:
            raise RuntimeError("--qa-backend vllm needs a visible CUDA GPU")
        out_of_range = [i for i in indices if i >= visible_count]
        if out_of_range:
            raise ValueError(
                f"QA GPUs {out_of_range} are not visible: {visible_count} GPU(s) visible "
                f"(indices 0..{visible_count - 1} of CUDA_VISIBLE_DEVICES)"
            )
        ids = visible_physical_ids(cuda_visible_devices, visible_count)
        physical = [ids[i] for i in indices]
    if cfg.dp_mode == "harness":
        return [{"replica": 0, "gpus": indices, "physical": physical}]
    return [
        {"replica": r, "gpus": indices[r * tp : (r + 1) * tp], "physical": physical[r * tp : (r + 1) * tp]}
        for r in range(dp)
    ]


def text_only_mm_limits(model_path: str | Path) -> dict | None:
    """``limit_mm_per_prompt`` disabling the media inputs of a local multimodal checkpoint."""
    config = Path(str(model_path)) / "config.json"
    try:
        data = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    limits = {}
    if isinstance(data, dict) and "vision_config" in data:
        limits.update(image=0, video=0)
    if isinstance(data, dict) and "audio_config" in data:
        limits["audio"] = 0
    return limits or None


def adapter_kwargs(cfg: QAConfig, model_ref: str, tokenizer_ref: str) -> dict:
    """Keyword arguments of lm-eval's ``VLLM`` adapter (the engine arguments go through it)."""
    _, tp, dp = cfg.topology()
    kwargs = {
        "pretrained": model_ref,
        "tokenizer": tokenizer_ref,
        "revision": cfg.revision,
        "tokenizer_revision": cfg.revision,
        "trust_remote_code": True,
        "dtype": cfg.dtype,
        "tensor_parallel_size": tp,
        "data_parallel_size": dp if cfg.dp_mode == "harness" else 1,
        "batch_size": cfg.resolved_batch_size,
        "max_model_len": cfg.max_length or VLLM_DEFAULT_MAX_MODEL_LEN,
        "gpu_memory_utilization": float(cfg.gpu_memory_utilization),
        "enforce_eager": bool(cfg.enforce_eager),
    }
    if cfg.seed is not None:
        kwargs["seed"] = cfg.seed
    for name in ("max_batch_size", "max_num_seqs", "max_num_batched_tokens"):
        if getattr(cfg, name) is not None:
            kwargs[name] = getattr(cfg, name)
    limits = text_only_mm_limits(model_ref)
    if limits:
        kwargs["limit_mm_per_prompt"] = limits
    kwargs.update(cfg.engine_args)
    return kwargs


# -- Worker interpreter ----------------------------------------------------------------------

#: Prints ``AUTOQUANT_PROBE {json}`` last: the modules of ``argv`` that fail to import, and versions.
_PROBE = """
import importlib, importlib.metadata, json, sys
failed, versions = {}, {}
for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
    except BaseException as exc:
        failed[name] = f"{type(exc).__name__}: {exc}"[:400]
for dist in ("vllm", "lm_eval", "torch"):
    try:
        versions[dist] = importlib.metadata.version(dist)
    except Exception:
        versions[dist] = None
print("AUTOQUANT_PROBE " + json.dumps({"failed": failed, "versions": versions, "python": sys.version.split()[0]}))
"""

#: Interpreters that passed the probe, keyed by what the probe depended on.
_RESOLVED: dict[tuple, tuple[str, str]] = {}


def conda_env_python(name: str = VLLM_CONDA_ENV) -> str | None:
    """``bin/python`` of the conda environment ``name`` (found without activating it), if any."""
    dirs = [Path(d) for d in os.environ.get("CONDA_ENVS_PATH", "").split(os.pathsep) if d]
    bases = [Path(os.environ[v]).parent.parent for v in ("CONDA_EXE", "_CONDA_EXE") if os.environ.get(v)]
    prefix = Path(sys.prefix)
    bases.append(prefix.parent.parent if prefix.parent.name == "envs" else prefix)
    dirs += [base / "envs" for base in bases] + [Path.home() / ".conda" / "envs"]
    for directory in dict.fromkeys(dirs):
        python = directory / name / "bin" / "python"
        if python.is_file() and os.access(python, os.X_OK):
            return str(python)
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if conda:  # environments in custom envs_dirs
        try:
            listed = json.loads(subprocess.run([conda, "env", "list", "--json"], capture_output=True, text=True,
                                               timeout=60).stdout)["envs"]
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
            listed = []
        for env in listed:
            python = Path(env) / "bin" / "python"
            if Path(env).name == name and python.is_file():
                return str(python)
    return None


def _interpreter_env(python: str) -> dict:
    """What activating ``python``'s environment sets: its ``bin`` first on ``PATH`` and, for a conda
    environment, ``CONDA_PREFIX`` and its ``conda env config vars``. Nothing for this interpreter."""
    bindir = Path(shutil.which(python) or python).parent
    if bindir == Path(sys.executable).parent:
        return {}
    env = {"PATH": os.pathsep.join(p for p in (str(bindir), os.environ.get("PATH")) if p)}
    prefix = bindir.parent
    if (prefix / "conda-meta").is_dir():
        env.update(CONDA_PREFIX=str(prefix), CONDA_DEFAULT_ENV=prefix.name)
        try:
            state = json.loads((prefix / "conda-meta" / "state").read_text(encoding="utf-8"))
            env.update({str(k): str(v) for k, v in (state.get("env_vars") or {}).items()})
        except (OSError, ValueError, AttributeError):
            pass
    return env


def worker_env(cfg: QAConfig, python: str, physical: Sequence[str] | None = None) -> dict:
    """The environment of a worker (and of the interpreter probe, without ``physical``)."""
    from eval.speed import _DISTRIBUTED_ENV

    env = dict(os.environ)
    for name in _DISTRIBUTED_ENV:
        env.pop(name, None)
    env.update(_interpreter_env(python))
    if physical is not None and cfg.device_type == "cuda":
        env["CUDA_VISIBLE_DEVICES"] = ",".join(physical)
    python_path = [str(_REPO_ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(python_path))
    for name, value in WORKER_ENV_DEFAULTS.items():
        env.setdefault(name, value)
    env.update(WORKER_ENV)
    env.update(cfg.env)
    return env


def probe_python(python: str, env: dict, modules: Sequence[str] = WORKER_MODULES,
                 timeout_s: float = 300.0) -> str | None:
    """``None`` when ``python`` imports every module of ``modules`` under ``env``, else why not."""
    try:
        proc = subprocess.run([python, "-c", _PROBE, *modules], env=env, cwd=str(_REPO_ROOT),
                              capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return f"importing {', '.join(modules)} took longer than {timeout_s:.0f} s"
    except OSError as exc:
        return f"cannot run it ({exc})"
    lines = [line for line in proc.stdout.splitlines() if line.startswith("AUTOQUANT_PROBE ")]
    if proc.returncode != 0 or not lines:
        tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-5:])
        return f"the import probe exited with {proc.returncode}: {tail}"
    result = json.loads(lines[-1].removeprefix("AUTOQUANT_PROBE "))
    if result["failed"]:
        return "; ".join(f"cannot import {name} ({error})" for name, error in result["failed"].items())
    logger.info("QA: %s imports vllm %s, lm-eval %s, torch %s (python %s)", python,
                *(result["versions"].get(k) for k in ("vllm", "lm_eval", "torch")), result["python"])
    return None


def resolve_worker_python(cfg: QAConfig) -> tuple[str, str]:
    """The workers' interpreter and how it was chosen (see the module docstring).

    Raises :class:`QABackendError` with each candidate's problem when none
    imports :data:`WORKER_MODULES`.
    """
    explicit = os.environ.get("AUTOQUANT_VLLM_PYTHON")
    key = (cfg.python, explicit, tuple(sorted(cfg.env.items())), os.environ.get("PYTHONPATH"), sys.executable)
    if key in _RESOLVED:
        return _RESOLVED[key]
    if cfg.python:
        candidates = [(cfg.python, "--qa-vllm-python")]
    elif explicit:
        candidates = [(explicit, "$AUTOQUANT_VLLM_PYTHON")]
    else:
        candidates = []
        try:
            here = importlib.util.find_spec("vllm") is not None
        except (ImportError, ValueError):
            here = False
        if here:
            candidates.append((sys.executable, "this interpreter (it imports vllm)"))
        found = conda_env_python(VLLM_CONDA_ENV)
        if found and found != sys.executable:
            candidates.append((found, f"conda environment '{VLLM_CONDA_ENV}'"))
    problems = []
    for python, origin in candidates:
        problem = probe_python(python, worker_env(cfg, python))
        if problem is None:
            _RESOLVED[key] = (python, origin)
            return python, origin
        problems.append(f"  {python} ({origin}): {problem}")
    if not candidates:
        problems.append(f"  {sys.executable} (this interpreter) cannot import vllm, and no conda environment "
                        f"named '{VLLM_CONDA_ENV}' was found")
    raise QABackendError(
        "--qa-backend vllm needs a Python that imports vllm, lm_eval and this repository:\n"
        + "\n".join(problems)
        + "\nInstall lm-eval next to vLLM (pip install 'lm-eval[vllm]'), or name an interpreter that has "
        "both with --qa-vllm-python or AUTOQUANT_VLLM_PYTHON."
    )


# -- Worker processes ----------------------------------------------------------------------


def _exit_status(proc: dict) -> int | None:
    """Exit code of a worker (negative: killed by that signal), ``None`` while it runs.

    Where ``os.waitid`` exists (Linux) the worker is not reaped, so its pid
    (the id of its process group) stays reserved until :func:`_stop` has
    signalled the group; elsewhere ``poll`` reaps it.
    """
    popen = proc["popen"]
    if popen.returncode is not None or not hasattr(os, "waitid"):
        return popen.poll()
    try:
        info = os.waitid(os.P_PID, popen.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return popen.poll()
    if info is None:
        return None
    return -info.si_status if info.si_code in (os.CLD_KILLED, os.CLD_DUMPED) else info.si_status


def _signal_group(proc: dict, sig: int) -> None:
    """Signal the worker's process group (its vLLM engine / tensor-parallel processes too)."""
    try:
        os.killpg(proc["popen"].pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _stop(processes: list[dict], grace_s: float = 30.0) -> None:
    """Terminate, then kill, every worker's process group and reap the workers.

    The groups are killed even when their leader already exited, because the
    engine processes can outlive it; with ``os.waitid`` the leader is reaped
    only afterwards, so its group id cannot have been reused in between.
    """
    for proc in processes:
        _signal_group(proc, signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline and any(_exit_status(p) is None for p in processes):
        time.sleep(0.1)
    for proc in processes:
        _signal_group(proc, signal.SIGKILL)
    for proc in processes:
        try:
            proc["popen"].wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass


def _log_tail(path: Path, lines: int = 30) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


class _Coordinator:
    """Parent side of the ready / go / done protocol over a ``TCPStore``."""

    def __init__(self, store, processes: list[dict], timeout_s: float):
        self.store = store
        self.processes = processes
        self.deadline = time.monotonic() + timeout_s

    def check(self) -> None:
        for proc in self.processes:
            replica = proc["replica"]
            key = f"error:{replica}"
            if self.store.check([key]):
                raise QABackendError(
                    f"vLLM accuracy worker (replica {replica}) failed:\n"
                    f"{self.store.get(key).decode('utf-8', 'replace')}\nlog {proc['log']}"
                )
            code = _exit_status(proc)
            if code is not None and (code != 0 or not self.store.check([f"done:{replica}"])):
                raise QABackendError(
                    f"vLLM accuracy worker (replica {replica}) exited with {code}; "
                    f"log {proc['log']}:\n{_log_tail(proc['log'])}"
                )
        if time.monotonic() > self.deadline:
            raise QABackendError("vLLM accuracy evaluation timed out (see --qa-timeout)")

    def wait_count(self, key: str, count: int) -> None:
        while self.store.add(key, 0) < count:
            self.check()
            time.sleep(0.05)

    def wait_exit(self) -> None:
        """Let the workers exit after ``done`` (their results are written); :func:`_stop` kills stragglers."""
        deadline = time.monotonic() + EXIT_GRACE_S
        while time.monotonic() < deadline and any(_exit_status(p) is None for p in self.processes):
            self.check()
            time.sleep(0.05)

    def release(self, key: str) -> None:
        self.store.set(key, "1")


def _launch(workers: list[dict], spec: dict, work_dir: Path, python: str, cfg: QAConfig) -> list[dict]:
    """Start one worker per entry; on any failure the started ones are stopped first."""
    processes: list[dict] = []
    shown = ("CUDA_VISIBLE_DEVICES", "CONDA_PREFIX", *WORKER_ENV, *WORKER_ENV_DEFAULTS, *cfg.env)
    try:
        for worker in workers:
            env = worker_env(cfg, python, worker["physical"])
            tag = f"replica{worker['replica']}"
            spec_path = work_dir / f"{tag}.spec.json"
            spec_path.write_text(json.dumps({**spec, "replica": worker["replica"]}, indent=2), encoding="utf-8")
            log_path = work_dir / f"{tag}.log"
            with open(log_path, "wb") as log:
                popen = subprocess.Popen(
                    [python, "-m", "eval.qa_vllm_worker", str(spec_path)],
                    env=env,
                    cwd=str(work_dir),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            processes.append({**worker, "popen": popen, "log": log_path,
                              "env": {k: env.get(k) for k in dict.fromkeys(shown)}})
    except BaseException:
        _stop(processes)
        raise
    return processes


# -- Entry point ----------------------------------------------------------------------------


def run_vllm_qa(
    model_path: str | Path,
    cfg: QAConfig,
    *,
    tasks: Sequence[str],
    work_dir: str | Path,
    tokenizer_source: str | Path | None = None,
    dataset_root: str | Path | None = None,
    role: str = "quant",
    ckpt_cfg=None,
    rotate: bool | None = None,
    expected_fingerprint: dict | None = None,
    output_dir: str | Path | None = None,
) -> QAResult:
    """lm-eval accuracy of ``model_path`` through the official vLLM adapter.

    ``ckpt_cfg`` / ``rotate`` are resolved like the eval loader does
    (:func:`eval.speed.effective_checkpoint_config`) and checked before any
    worker starts, as are the GPU topology (:func:`plan_vllm_qa`) and the
    worker interpreter (:func:`resolve_worker_python`). ``tokenizer_source``
    (default: the checkpoint) is the tokenizer the HF backend would use.
    ``expected_fingerprint``
    (:func:`eval.speed.checkpoint_fingerprint` at run start) refuses a
    checkpoint whose files changed since. ``output_dir`` receives lm-eval's raw
    output per task (default ``<work_dir>/lm_eval``); worker specs and logs stay
    in ``work_dir``.
    """
    from torch.distributed import TCPStore

    from eval.speed import (
        autoquant_quant_metadata,
        checkpoint_fingerprint,
        checkpoint_source,
        describe_runtime_format,
        effective_checkpoint_config,
        restore_settings,
    )

    if cfg.backend != "vllm":
        raise ValueError("run_vllm_qa needs QAConfig(backend='vllm')")
    started = time.monotonic()
    source, model_ref = checkpoint_source(model_path)
    _, tokenizer_ref = checkpoint_source(tokenizer_source or model_path)
    ckpt_cfg = effective_checkpoint_config(model_ref, ckpt_cfg, rotate)
    check_vllm_qa_support(model_ref, ckpt_cfg, cfg)
    requested = cfg
    cfg, workers = plan_vllm_qa(cfg, model_ref)
    hadamard_plan = plan_vllm_online_hadamard(model_ref, ckpt_cfg, cfg)
    python, python_origin = resolve_worker_python(cfg)
    fingerprint = checkpoint_fingerprint(model_ref)
    if expected_fingerprint is not None and fingerprint["sha256"] != expected_fingerprint["sha256"]:
        raise RuntimeError(
            f"{model_ref}: checkpoint files changed since the evaluation started; "
            "the accuracy would not be that of the evaluated checkpoint"
        )

    work_dir = Path(work_dir).expanduser().resolve()
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    raw_dir = Path(output_dir).expanduser().resolve() if output_dir is not None else work_dir / "lm_eval"
    include = _resolve_custom_task_dir(dataset_root)
    _, tp, dp = cfg.topology()

    store = TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False, timeout=timedelta(seconds=cfg.timeout_s))
    spec = {
        "parent_pid": os.getpid(),
        "store_port": store.port,
        "world": len(workers),
        "timeout_s": cfg.timeout_s,
        "config": cfg.to_json(),
        "adapter": adapter_kwargs(cfg, model_ref, tokenizer_ref),
        "tasks": list(tasks),
        "include_path": include,
        "output_dir": str(raw_dir),
    }
    if hadamard_plan is not None:
        spec["online_hadamard"] = {"plan": hadamard_plan.to_json()}
        logger.info(
            "QA: vLLM applies the eval loader's online Hadamard (width %d) to %d linears",
            hadamard_plan.width, len(hadamard_plan.linears),
        )
    logger.info(
        "QA: vLLM adapter, %d replica(s) x %d GPU(s) (dp_mode=%s) with %s (%s); logs in %s",
        dp, tp, cfg.dp_mode, python, python_origin, work_dir,
    )
    processes: list[dict] = []
    try:
        processes = _launch(workers, spec, work_dir, python, cfg)
        coordinator = _Coordinator(store, processes, cfg.timeout_s)
        coordinator.wait_count("ready", len(processes))
        ready = time.monotonic()
        coordinator.release("go")
        coordinator.wait_count("done", len(processes))
        coordinator.wait_exit()
    finally:
        _stop(processes)
    finished = time.monotonic()

    records = [json.loads((work_dir / f"replica{w['replica']}.json").read_text(encoding="utf-8")) for w in workers]
    report = assemble_report(
        records,
        tasks=tasks,
        cfg=cfg,
        setup_s=ready - started,
        total_s=finished - started,
    )
    report["backend_config"]["requested"] = requested.to_json()
    lead = records[0]
    engine = lead["engine"]
    report["role"] = role
    report["checkpoint"] = {
        "path": model_ref,
        "source": source,
        "role": role,
        "tokenizer": tokenizer_ref,
        "revision": cfg.revision,
        "restore": restore_settings(ckpt_cfg, model_ref),
        "fingerprint_sha256": fingerprint["sha256"],
        "files_unchanged_during_qa": checkpoint_fingerprint(model_ref)["sha256"] == fingerprint["sha256"],
    }
    local = Path(model_ref) if source == "local" else None
    report["online_hadamard"] = None
    if hadamard_plan is not None:
        report["online_hadamard"] = {
            **hadamard_plan.summary(),
            "vllm_method": engine.get("quantization"),
            "replicas": [r.get("online_hadamard") for r in records],
        }
    report["runtime_format"] = describe_runtime_format(
        backend="vllm",
        parameter_dtypes={engine.get("dtype") or cfg.dtype: 0},
        autoquant=autoquant_quant_metadata(local) if local else None,
        int4_pack_present=bool(local and (local / "int4" / "int4_manifest.json").is_file()),
        # the transform method runs dense GEMMs: it is not a low-bit kernel format
        vllm_quantization=None if hadamard_plan is not None else engine.get("quantization"),
        online_hadamard=len(hadamard_plan.linears) if hadamard_plan is not None else 0,
    )
    report["parallelism"] = {
        "dp_mode": cfg.dp_mode,
        "replicas": dp,
        "tp_size": tp,
        "total_gpus": dp * tp,
        "worker_processes": len(workers),
        "distribution": "interleaved share of every request call per replica; results exchanged "
        "and merged in request order" if cfg.dp_mode == "replicas" and dp > 1 else
        ("lm-eval data_parallel_size (Ray actors, interleaved requests)" if cfg.dp_mode == "harness" and dp > 1
         else "single engine"),
        "allocation": [
            {
                "replica": w["replica"],
                "gpus": w["gpus"],
                "physical_gpus": w["physical"],
                "environment": p["env"],
                "engine_setup_s": r["setup"]["engine_s"],
                "executed_requests": sum(sum(t["meter"]["executed"].values()) for t in r["tasks"]),
            }
            for w, p, r in zip(workers, processes, records)
        ],
    }
    report["versions"] = lead.get("versions")
    report["worker_python"] = {"path": python, "selected_by": python_origin}
    report["logs"] = str(work_dir)
    report["lm_eval_output"] = str(raw_dir)
    log_coverage(report)
    _log_performance(report)
    return QAResult(report)


def assemble_report(records: list[dict], *, tasks: Sequence[str], cfg: QAConfig, setup_s: float, total_s: float) -> dict:
    """The accuracy report from the replicas' records (one JSON file per worker)."""
    lead = records[0]
    names = lead["resolved"]
    for record in records[1:]:
        if record["resolved"] != names:
            raise QABackendError(f"replicas resolved different task lists: {names} vs {record['resolved']}")
    entries: dict[str, dict] = {}
    perf: dict[str, dict] = {}
    for index, name in enumerate(names):
        runs = [r["tasks"][index] for r in records]
        if all(run["status"] == "completed" for run in runs):
            entry = dict(runs[0]["entry"])
        else:
            failures = [run for run in runs if run["status"] != "completed"]
            first = next((run for run in failures if run["reason"] != "aborted"), failures[0])
            status = "failed" if any(run["status"] == "failed" and run["reason"] != "aborted" for run in failures) \
                else first["status"]
            entry = failed_entry(status, first["reason"], first["error"])
        entries[name] = entry
        examples = (entry.get("examples") or {}).get("effective") if entry["status"] == "completed" else None
        perf[name] = task_performance(examples, runs)
    report = build_accuracy_report(
        requested=list(tasks), resolved=names, entries=entries, unmatched=lead["unmatched"], backend="vllm"
    )
    report["task_config"] = lead["task_config"]
    harness_dp = cfg.dp_mode == "harness" and cfg.topology()[2] > 1
    engine = lead["engine"]
    report["backend_config"] = {
        "requested": cfg.to_json(),
        "resolved": cfg.to_json(),
        "effective": {
            **engine,
            "engine_construction": "inside every request-type call (Ray actors; part of inference_s)"
            if harness_dp
            else "once per replica, before the common start (part of setup_s)",
        },
    }
    report["performance"] = summarize_performance(
        perf,
        entries,
        setup_s=setup_s,
        total_s=total_s,
        cache_policy={
            "lm_eval_response_cache": "off",
            "lm_eval_request_cache": "off",
            "vllm_prefix_caching": engine.get("enable_prefix_caching"),
            "note": "prefix-cache hits, where vLLM serves them, are part of the measured throughput",
        },
        warmup_policy="none: every request is measured"
        + ("; engines are built inside each request-type call" if harness_dp
           else "; engines are built and CUDA graphs captured before the common start"),
    )
    report["performance"]["replicas"] = [
        {
            "replica": r["replica"],
            "engine_setup_s": r["setup"]["engine_s"],
            "task_indexing_s": r["setup"].get("tasks_s"),
            "executed_requests": sum(sum(t["meter"]["executed"].values()) for t in r["tasks"]),
            "engine_s": sum(t["meter"]["engine_s"] or 0.0 for t in r["tasks"]),
        }
        for r in records
    ]
    return report


def _log_performance(report: dict) -> None:
    perf = report["performance"]
    tp = perf["throughput"]
    logger.info(
        "QA (vllm): %s | %d replica(s) x %d GPU(s) | setup %.1f s, tasks %.1f s (inference %.1f s)",
        report["runtime_format"]["summary"],
        report["parallelism"]["replicas"],
        report["parallelism"]["tp_size"],
        perf["durations"]["setup_s"],
        perf["durations"]["tasks_s"],
        perf["durations"]["inference_s"],
    )
    logger.info(
        "QA (vllm): %s examples/s, %s requests/s, %s scored tokens/s, %s generated tokens/s",
        *(f"{v:.1f}" if v is not None else "n/a" for v in (
            tp["examples_per_s"], tp["requests_per_s"], tp["scored_tokens_per_s"], tp["generated_tokens_per_s"]
        )),
    )
