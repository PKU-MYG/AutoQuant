"""lm-eval accuracy: configuration, task results, coverage, request accounting, HF backend.

``QAConfig.backend`` selects the inference engine behind lm-eval:

* ``hf`` (default): lm-eval's ``HFLM`` around the model the runner placed on
  the GPU(s); tasks run one ``simple_evaluate`` call at a time and a fixed
  batch size is halved on out-of-memory errors (:func:`run_qa_eval`).
* ``vllm``: lm-eval's official vLLM adapter, loaded straight from the
  checkpoint in fresh worker processes with their own GPUs
  (:mod:`eval.qa_vllm`).

Both backends use the same task configuration (:meth:`QAConfig.harness_kwargs`),
result parsing (:func:`task_entry`, :func:`build_accuracy_report`) and request
accounting (:class:`RequestMeter`, :func:`task_performance`), so their reports
compare directly.

Every task keeps its own primary metric: ``acc_norm`` when the task defines it,
else ``acc`` (the historical choice), else ``exact_match`` (generative tasks),
else the first metric the task lists; the filter is ``none``, else
``strict-match``, else the first one. ``acc_avg`` is the mean, in percent, of
the completed tasks whose primary metric is a fraction (accuracy, exact match);
the report lists the averaged tasks and why the others are excluded. Failed and
skipped tasks are reported with their reasons, and requested names that match
no task are listed, instead of disappearing.

Only the standard library is imported at module load: the vLLM worker imports
this module under another environment's interpreter.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib.metadata
import inspect
import json
import logging
import math
import numbers
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

logger = logging.getLogger("auto_quant.eval")

QA_REPORT_SCHEMA = "autoquant-qa-v1"
QA_BACKENDS = ("hf", "vllm")
#: ``replicas``: independent engines launched by the eval runner (one per GPU group);
#: ``harness``: the adapter's own ``data_parallel_size`` (Ray actors, one process).
QA_DP_MODES = ("replicas", "harness")
QA_DTYPES = ("auto", "bfloat16", "float16", "float32")
QA_DEVICE_TYPES = ("cuda", "cpu")
HF_DEFAULT_BATCH_SIZE = 4
#: vLLM context length when none is given; bounds the KV-cache reservation, which
#: otherwise follows the model's (often very long) maximum position count.
VLLM_DEFAULT_MAX_MODEL_LEN = 4096

DEFAULT_QA_TASKS = (
    "piqa",
    "hellaswag",
    "arc_easy",
    "arc_challenge",
    "winogrande",
    "openbookqa",
    "social_iqa",
    "boolq",
    "lambada_openai",
    "ceval-valid",
)

_PRIMARY_METRICS = ("acc_norm", "acc", "exact_match", "em", "f1", "mc2", "mc1")
_PRIMARY_FILTERS = ("none", "strict-match", "flexible-extract")
#: Metrics in [0, 1] that the report also gives in percent (and may average).
_FRACTION_METRICS = frozenset(
    {"acc", "acc_norm", "acc_mutual_info", "exact_match", "em", "f1", "mc1", "mc2", "contains"}
)
_REQUEST_METHODS = ("loglikelihood", "loglikelihood_rolling", "generate_until")
_SEED_ARGS = ("random_seed", "numpy_random_seed", "torch_random_seed", "fewshot_random_seed")
_VLLM_ONLY = (
    "gpus", "num_gpus", "tp_size", "dp_size", "dp_mode", "dtype", "gpu_memory_utilization",
    "max_num_seqs", "max_num_batched_tokens", "enforce_eager", "engine_args", "python", "env",
    "revision", "device_type", "timeout_s",
)

PERFORMANCE_DEFINITIONS = {
    "task_s": "per task: earliest process start to latest process end of its simple_evaluate "
    "call (request building, inference, metric computation); tasks run one after another",
    "inference_s": "per task: earliest start to latest end of the request-method calls "
    "(loglikelihood / loglikelihood_rolling / generate_until) over all replicas",
    "examples_per_s": "completed documents (lm-eval effective sample count) / task_s",
    "requests_per_s": "evaluator requests (one per answer choice of a multiple-choice question; "
    "repeats included) / inference_s",
    "scored_tokens_per_s": "continuation tokens whose log-probabilities are summed (rolling windows "
    "included; counted before truncation to the context length) / inference_s",
    "generated_tokens_per_s": "token ids the engine returned for generate_until requests / "
    "inference_s; null where the backend does not expose them (HF)",
    "setup_s": "hf: HFLM wrapping and task indexing; vllm: worker start to the last replica's "
    "ready signal (engine construction, weight loading, KV-cache profiling, CUDA graph capture)",
}


# -- Configuration --------------------------------------------------------------------


def parse_batch_size(value) -> int | str | None:
    """A positive integer, ``"auto"`` / ``"auto:N"``, or ``None`` (backend default)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"QA batch size must be a positive integer or 'auto', got {value!r}")
    if isinstance(value, int):
        if value < 1:
            raise ValueError(f"QA batch size must be positive, got {value}")
        return value
    text = str(value).strip().lower()
    if text.isdigit() and int(text) > 0:
        return int(text)
    if text == "auto":
        return text
    if text.startswith("auto:"):
        try:
            if float(text[5:]) > 0:
                return text
        except ValueError:
            pass
    raise ValueError(f"QA batch size must be a positive integer, 'auto' or 'auto:N', got {value!r}")


def parse_limit(value) -> int | float | None:
    """Documents per task: a count (>= 1) or a fraction in (0, 1); ``None`` = all."""
    if value is None:
        return None
    number = float(value)
    if not number > 0:
        raise ValueError(f"QA limit must be positive, got {value!r}")
    if number >= 1:
        if number != int(number):
            raise ValueError(f"a QA limit >= 1 is a document count, got {value!r}")
        return int(number)
    return number


@dataclass
class QAConfig:
    """Accuracy settings shared by both backends, plus the vLLM engine settings."""

    backend: str = "hf"
    #: Requests per backend call: a positive integer, ``"auto"`` (``"auto:N"`` for HF);
    #: ``None``: 4 for hf, ``auto`` for vllm (the engine schedules its own batches).
    batch_size: int | str | None = None
    max_batch_size: int | None = None
    #: Documents per task: a count (>= 1) or a fraction (< 1); ``None`` = all.
    limit: int | float | None = None
    #: Few-shot examples (``None``: each task's default).
    num_fewshot: int | None = None
    #: One seed for lm-eval's python / numpy / torch / few-shot generators (``None``: lm-eval defaults).
    seed: int | None = None
    apply_chat_template: bool = False
    #: Few-shot examples as chat turns (``None``: follows ``apply_chat_template``).
    fewshot_as_multiturn: bool | None = None
    #: Also write lm-eval's per-document samples.
    log_samples: bool = False
    #: Context length: HF ``max_length`` (``None``: the model's), vLLM ``max_model_len``
    #: (``None``: :data:`VLLM_DEFAULT_MAX_MODEL_LEN`).
    max_length: int | None = None
    # ---- vLLM only ----
    #: Indices of the GPUs visible to the eval process (``cuda:N``); ``None``: the first ``num_gpus``.
    gpus: tuple[int, ...] | None = None
    #: GPUs to use (``None``: ``tp_size x dp_size`` when both are set, else every visible GPU).
    num_gpus: int | None = None
    #: GPUs one engine (replica) is sharded over by tensor parallelism (``None``: GPUs // dp_size,
    #: so by default one engine is tensor-parallel over all the GPUs).
    tp_size: int | None = None
    #: Replicas (``None``: GPUs // tp_size, or 1 without tp_size).
    dp_size: int | None = None
    dp_mode: str = "replicas"
    dtype: str = "bfloat16"
    gpu_memory_utilization: float = 0.9
    max_num_seqs: int | None = None
    max_num_batched_tokens: int | None = None
    enforce_eager: bool = False
    #: Extra ``vllm.LLM`` engine arguments (passed through the adapter's keyword arguments).
    engine_args: dict = field(default_factory=dict)
    #: Interpreter of the worker processes (``None``: ``$AUTOQUANT_VLLM_PYTHON``, else this one
    #: when it can import vLLM, else the ``vllm`` conda environment's; see
    #: :func:`eval.qa_vllm.resolve_worker_python`).
    python: str | None = None
    #: Extra worker environment variables.
    env: dict = field(default_factory=dict)
    #: Hub revision of the checkpoint and its tokenizer.
    revision: str | None = None
    #: ``cpu``: run the replicas without GPUs (a CPU vLLM build or a test double).
    device_type: str = "cuda"
    timeout_s: float = 6 * 3600.0

    def __post_init__(self) -> None:
        for name, value, allowed in (
            ("backend", self.backend, QA_BACKENDS),
            ("dp_mode", self.dp_mode, QA_DP_MODES),
            ("dtype", self.dtype, QA_DTYPES),
            ("device_type", self.device_type, QA_DEVICE_TYPES),
        ):
            if value not in allowed:
                raise ValueError(f"QA {name} must be one of {allowed}, got {value!r}")
        self.batch_size = parse_batch_size(self.batch_size)
        self.limit = parse_limit(self.limit)
        for name in ("max_batch_size", "num_gpus", "tp_size", "dp_size", "max_length", "max_num_seqs",
                     "max_num_batched_tokens"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
                raise ValueError(f"QA {name} must be a positive integer, got {value!r}")
        if self.num_fewshot is not None and (not isinstance(self.num_fewshot, int) or self.num_fewshot < 0):
            raise ValueError(f"QA num_fewshot must be a non-negative integer, got {self.num_fewshot!r}")
        if not 0 < float(self.gpu_memory_utilization) <= 1:
            raise ValueError(f"QA gpu_memory_utilization must be in (0, 1], got {self.gpu_memory_utilization!r}")
        if self.timeout_s <= 0:
            raise ValueError("QA timeout_s must be positive")
        if self.gpus is not None:
            gpus = tuple(int(g) for g in self.gpus)
            if not gpus or min(gpus) < 0 or len(set(gpus)) != len(gpus):
                raise ValueError(f"QA gpus must be distinct non-negative indices, got {self.gpus!r}")
            self.gpus = gpus
        self.engine_args = dict(self.engine_args or {})
        self.env = {str(k): str(v) for k, v in (self.env or {}).items()}
        if self.backend == "hf":
            changed = [name for name in _VLLM_ONLY if getattr(self, name) != _field_default(name)]
            if changed:
                raise ValueError(
                    f"QA options {changed} apply to the vllm backend; the hf backend evaluates "
                    "the model the runner loaded (use --placement / CUDA_VISIBLE_DEVICES for its GPUs)"
                )
        elif self._selected_gpu_count() is not None:
            self.topology()

    @property
    def resolved_batch_size(self) -> int | str:
        if self.batch_size is not None:
            return self.batch_size
        return HF_DEFAULT_BATCH_SIZE if self.backend == "hf" else "auto"

    @property
    def multiturn(self) -> bool:
        return self.apply_chat_template if self.fewshot_as_multiturn is None else bool(self.fewshot_as_multiturn)

    def _selected_gpu_count(self) -> int | None:
        if self.gpus is not None:
            return len(self.gpus)
        if self.num_gpus is not None:
            return self.num_gpus
        if self.tp_size is not None and self.dp_size is not None:
            return self.tp_size * self.dp_size
        return None

    def topology(self, visible: int | None = None) -> tuple[list[int], int, int]:
        """``(GPU indices, GPUs per replica, replicas)`` of the vLLM backend.

        The GPUs are ``gpus``, else the first ``num_gpus``, else ``tp_size x
        dp_size`` when both are set, else all ``visible`` ones. One engine is
        tensor-parallel over all of them unless ``tp_size`` / ``dp_size`` split
        them into replicas.
        """
        total = self._selected_gpu_count()
        if total is None:
            if visible is None:
                raise ValueError("the QA GPUs default to all visible ones; resolve them with with_topology(visible)")
            if visible < 1:
                raise RuntimeError("--qa-backend vllm needs a visible CUDA GPU")
            total = visible
        if self.tp_size is not None:
            tp = self.tp_size
            if total % tp:
                raise ValueError(f"{total} QA GPU(s) cannot be split into replicas of tp_size={tp}")
            dp = total // tp
            if self.dp_size is not None and self.dp_size != dp:
                raise ValueError(
                    f"QA topology mismatch: {total} GPU(s) with tp_size={tp} give {dp} replica(s), "
                    f"but dp_size={self.dp_size}; select tp_size x dp_size GPUs"
                )
        elif self.dp_size is not None:
            dp = self.dp_size
            if total % dp:
                raise ValueError(f"{total} QA GPU(s) cannot be split into dp_size={dp} equal replicas")
            tp = total // dp
        else:
            tp, dp = total, 1
        indices = list(self.gpus) if self.gpus is not None else list(range(total))
        return indices, tp, dp

    def with_topology(self, visible: int) -> "QAConfig":
        """This configuration with its GPUs, ``tp_size`` and ``dp_size`` fixed for ``visible`` GPUs."""
        indices, tp, dp = self.topology(visible)
        return dataclasses.replace(self, gpus=tuple(indices), num_gpus=None, tp_size=tp, dp_size=dp)

    def harness_kwargs(self) -> dict:
        """Task-level ``simple_evaluate`` arguments (identical for both backends)."""
        kwargs: dict[str, Any] = {
            "num_fewshot": self.num_fewshot,
            "limit": self.limit,
            "log_samples": self.log_samples,
            "apply_chat_template": self.apply_chat_template,
            "fewshot_as_multiturn": self.multiturn,
        }
        if self.seed is not None:
            kwargs.update({name: self.seed for name in _SEED_ARGS})
        return kwargs

    def to_json(self) -> dict:
        data = dataclasses.asdict(self)
        data["gpus"] = list(self.gpus) if self.gpus is not None else None
        return data

    @classmethod
    def from_json(cls, data: dict) -> "QAConfig":
        data = dict(data)
        if data.get("gpus") is not None:
            data["gpus"] = tuple(data["gpus"])
        return cls(**data)


def _field_default(name: str):
    f = QAConfig.__dataclass_fields__[name]
    if f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
        return f.default_factory()  # type: ignore[misc]
    return f.default


def task_config_report(cfg: QAConfig, simple_evaluate, include_path: str | None) -> dict:
    """The effective task configuration (lm-eval defaults filled in from its signature)."""
    params = inspect.signature(simple_evaluate).parameters
    harness = cfg.harness_kwargs()
    seeds = {
        name: harness.get(name, params[name].default if name in params else None) for name in _SEED_ARGS
    }
    return {
        "num_fewshot": cfg.num_fewshot,
        "num_fewshot_note": "None = each task's own default (see tasks.<name>.n_shot)",
        "limit": cfg.limit,
        "seeds": seeds,
        "apply_chat_template": cfg.apply_chat_template,
        "fewshot_as_multiturn": cfg.multiturn,
        "log_samples": cfg.log_samples,
        "include_path": include_path,
        "lm_eval_version": package_version("lm_eval"),
    }


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


# -- Task results ---------------------------------------------------------------------


def _number(value) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(float(value))


def task_metrics(entry: dict) -> dict[str, float]:
    """The numeric metrics of one lm-eval results entry (``{"acc,none": 0.81, ...}``)."""
    return {k: float(v) for k, v in (entry or {}).items() if "," in k and _number(v)}


def _filter_rank(key: str) -> int:
    name = key.split(",", 1)[1]
    return _PRIMARY_FILTERS.index(name) if name in _PRIMARY_FILTERS else len(_PRIMARY_FILTERS)


def primary_metric(metrics: dict[str, float]) -> str | None:
    """The reported metric key of a task (see the module docstring for the rule)."""
    keys = [k for k in metrics if not k.split(",", 1)[0].endswith("_stderr")]
    if not keys:
        return None
    for name in _PRIMARY_METRICS:
        named = [k for k in keys if k.split(",", 1)[0] == name]
        if named:
            return min(named, key=lambda k: (_filter_rank(k), named.index(k)))
    return min(keys, key=lambda k: (_filter_rank(k), keys.index(k)))


def _percent(key: str | None, value: float | None) -> float | None:
    if key is None or value is None or key.split(",", 1)[0] not in _FRACTION_METRICS:
        return None
    return round(value * 100, 2)


def _leaf_tasks(name: str, group_subtasks: dict, seen: frozenset = frozenset()) -> list[str]:
    children = group_subtasks.get(name)
    if not children or name in seen:
        return [name]
    out: list[str] = []
    for child in children:
        out.extend(_leaf_tasks(child, group_subtasks, seen | {name}))
    return out


def task_entry(name: str, output: dict) -> dict:
    """Report entry of task (or group) ``name`` from its ``simple_evaluate`` output."""
    results = output.get("results") or {}
    raw = results.get(name) or {}
    metrics = task_metrics(raw)
    key = primary_metric(metrics)
    value = metrics.get(key) if key else None
    leaves = _leaf_tasks(name, output.get("group_subtasks") or {})
    counts = [c for c in ((output.get("n-samples") or {}).get(leaf) for leaf in leaves) if isinstance(c, dict)]
    entry: dict[str, Any] = {
        "status": "completed",
        "metric": key,
        "value": value,
        "percent": _percent(key, value),
        "stderr": metrics.get(f"{key.split(',', 1)[0]}_stderr,{key.split(',', 1)[1]}") if key else None,
        "metrics": metrics,
        "examples": {
            "original": sum(int(c.get("original", 0)) for c in counts),
            "effective": sum(int(c.get("effective", 0)) for c in counts),
        }
        if counts
        else None,
        "n_shot": (output.get("n-shot") or {}).get(name),
        "version": (output.get("versions") or {}).get(name),
        "higher_is_better": (output.get("higher_is_better") or {}).get(name),
    }
    if raw.get("alias") not in (None, name):
        entry["alias"] = raw["alias"]
    if leaves != [name]:
        entry["subtasks"] = {leaf: task_metrics(results.get(leaf) or {}) for leaf in leaves}
    if key is None:
        entry["note"] = "lm-eval reported no numeric metric for this entry (a group without an aggregate?)"
    return entry


def failed_entry(status: str, reason: str, error: str | None = None) -> dict:
    """Report entry of a task that did not complete (``status``: ``failed`` / ``skipped``)."""
    return {"status": status, "reason": reason, "error": error, "metric": None, "value": None, "percent": None}


def is_oom(exc: BaseException) -> bool:
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def _dataset_errors() -> tuple[type, ...]:
    errors: tuple[type, ...] = (ConnectionError, FileNotFoundError, OSError)
    try:
        from datasets.exceptions import DatasetNotFoundError

        errors += (DatasetNotFoundError,)
    except ImportError:
        pass
    try:
        from requests.exceptions import ConnectionError as RequestsConnectionError

        errors += (RequestsConnectionError,)
    except ImportError:
        pass
    return errors


def classify_failure(exc: BaseException) -> tuple[str, str]:
    """``(status, reason)``: ``skipped`` when the task's dataset cannot be loaded, else ``failed``."""
    if is_oom(exc):
        return "failed", "out of memory"
    if isinstance(exc, _dataset_errors()):
        return "skipped", "dataset unavailable"
    return "failed", "error"


def describe_exception(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:2000]


def build_accuracy_report(
    *,
    requested: Sequence[str],
    resolved: Sequence[str],
    entries: dict[str, dict],
    unmatched: Sequence[str] = (),
    backend: str,
) -> dict:
    """Tasks, coverage, ``acc_avg`` (with its denominator) and the historical flat mapping."""
    completed = [n for n in resolved if entries[n]["status"] == "completed"]
    failed = [n for n in resolved if entries[n]["status"] == "failed"]
    skipped = [n for n in resolved if entries[n]["status"] == "skipped"]
    averaged = [n for n in completed if entries[n]["percent"] is not None]
    excluded = {}
    for name in resolved:
        entry = entries[name]
        if name in averaged:
            continue
        if entry["status"] != "completed":
            excluded[name] = f"{entry['status']}: {entry.get('reason')}"
        elif entry["metric"] is None:
            excluded[name] = "no metric"
        else:
            excluded[name] = f"primary metric {entry['metric']} is not a fraction"
    flat: OrderedDict = OrderedDict((n, entries[n]["percent"]) for n in averaged)
    average = round(sum(flat.values()) / len(flat), 2) if flat else None
    if flat:
        flat["acc_avg"] = average
    return {
        "schema": QA_REPORT_SCHEMA,
        "backend": backend,
        "tasks": {n: entries[n] for n in resolved},
        "coverage": {
            "requested": list(requested),
            "resolved": list(resolved),
            "unmatched": list(unmatched),
            "completed": completed,
            "failed": failed,
            "skipped": skipped,
            "complete": not (failed or skipped or unmatched),
        },
        "average": {"name": "acc_avg", "value": average, "tasks": averaged, "excluded": excluded},
        "accuracy": dict(flat),
    }


class QAResult(OrderedDict):
    """The historical flat mapping (``{task: percent, ..., "acc_avg": mean}``) plus the report."""

    def __init__(self, report: dict | None = None):
        super().__init__((report or {}).get("accuracy") or {})
        self.report = report


def log_coverage(report: dict) -> None:
    coverage = report["coverage"]
    for name in coverage["failed"] + coverage["skipped"]:
        entry = report["tasks"][name]
        logger.error("QA task %s %s (%s): %s", name, entry["status"], entry.get("reason"), entry.get("error"))
    if coverage["unmatched"]:
        logger.error("QA task names matching no lm-eval task: %s", coverage["unmatched"])
    logger.info(
        "QA coverage: %d/%d task(s) completed, %d failed, %d skipped, %d unmatched; acc_avg over %s",
        len(coverage["completed"]),
        len(coverage["resolved"]),
        len(coverage["failed"]),
        len(coverage["skipped"]),
        len(coverage["unmatched"]),
        report["average"]["tasks"],
    )


# -- Request accounting ---------------------------------------------------------------


class RequestMeter:
    """Request counts and times of one lm-eval LM in this process.

    Counting rules (:data:`PERFORMANCE_DEFINITIONS`):

    * ``requests``: instances the evaluator passed to each request method; a
      multiple-choice question issues one ``loglikelihood`` request per choice;
    * ``executed``: the instances this process ran (a replica runs a share);
    * ``scored_sequences`` / ``scored_tokens`` / ``input_tokens``: the
      ``(context, continuation)`` pairs reaching ``_loglikelihood_tokens``
      (rolling windows individually), their continuation tokens and their
      context + continuation tokens, before truncation to the context length;
    * ``generated_tokens``: token ids the engine returned for generation
      requests (:meth:`record_generated`); ``None`` where the backend does not
      expose them;
    * ``calls``: ``(method, start, end)`` of every request-method call; with
      replicas the call includes exchanging the shares' results;
    * ``engine_s``: time inside the engine's generate calls, where measured.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic, *, counts_generated: bool = False):
        self.clock = clock
        self.requests = {m: 0 for m in _REQUEST_METHODS}
        self.executed = {m: 0 for m in _REQUEST_METHODS}
        self.scored_sequences = 0
        self.scored_tokens = 0
        self.input_tokens = 0
        self.generated_tokens: int | None = 0 if counts_generated else None
        self.engine_s: float | None = 0.0 if counts_generated else None
        self.calls: list[tuple[str, float, float]] = []

    def instrument(self, lm):
        """Wrap ``lm``'s request methods and ``_loglikelihood_tokens`` on the instance."""
        for name in _REQUEST_METHODS:
            method = getattr(lm, name, None)
            if method is not None:
                setattr(lm, name, self._timed(name, method))
        inner = getattr(lm, "_loglikelihood_tokens", None)
        if inner is not None:
            setattr(lm, "_loglikelihood_tokens", self._scoring(inner))
        return lm

    def _timed(self, name: str, method):
        @functools.wraps(method)
        def call(requests, *args, **kwargs):
            start = self.clock()
            try:
                return method(requests, *args, **kwargs)
            finally:
                self.record_call(name, len(requests), len(requests), start, self.clock())

        return call

    def _scoring(self, method):
        @functools.wraps(method)
        def call(requests, *args, **kwargs):
            self.record_scoring(requests)
            return method(requests, *args, **kwargs)

        return call

    def record_call(self, method: str, requests: int, executed: int, start: float, end: float) -> None:
        self.requests[method] += int(requests)
        self.executed[method] += int(executed)
        self.calls.append((method, start, end))

    def record_scoring(self, requests) -> None:
        for request in requests:
            context, continuation = request[1], request[2]
            self.scored_sequences += 1
            self.scored_tokens += len(continuation)
            self.input_tokens += len(context or ()) + len(continuation)

    def record_generated(self, outputs) -> None:
        if self.generated_tokens is None:
            return
        for output in outputs:
            completions = getattr(output, "outputs", None) or ()
            if completions:
                self.generated_tokens += len(getattr(completions[0], "token_ids", ()) or ())

    def record_engine(self, seconds: float) -> None:
        if self.engine_s is not None:
            self.engine_s += float(seconds)

    def snapshot(self) -> dict:
        return {
            "requests": dict(self.requests),
            "executed": dict(self.executed),
            "scored_sequences": self.scored_sequences,
            "scored_tokens": self.scored_tokens,
            "input_tokens": self.input_tokens,
            "generated_tokens": self.generated_tokens,
            "engine_s": self.engine_s,
            "calls": len(self.calls),
        }

    def delta(self, before: dict) -> dict:
        """Counts since ``before`` (:meth:`snapshot`), with the calls made since."""
        now = self.snapshot()

        def minus(key):
            if now[key] is None or before[key] is None:
                return None
            return now[key] - before[key]

        return {
            "requests": {m: now["requests"][m] - before["requests"][m] for m in _REQUEST_METHODS},
            "executed": {m: now["executed"][m] - before["executed"][m] for m in _REQUEST_METHODS},
            "scored_sequences": minus("scored_sequences"),
            "scored_tokens": minus("scored_tokens"),
            "input_tokens": minus("input_tokens"),
            "generated_tokens": minus("generated_tokens"),
            "engine_s": minus("engine_s"),
            "calls": [list(c) for c in self.calls[before["calls"]:]],
        }


def _rate(count, seconds) -> float | None:
    if count is None or not seconds or seconds <= 0:
        return None
    return count / seconds


def _sum_or_none(values) -> int | float | None:
    values = list(values)
    return None if any(v is None for v in values) else sum(values)


def task_performance(examples: int | None, records: Sequence[dict]) -> dict:
    """Throughput of one task over its processes, against a common wall-time boundary.

    Each record (one per replica process) is ``{"start", "end", "meter"}``:
    ``time.monotonic`` bounds of the task's ``simple_evaluate`` call (one
    host-wide clock) and :meth:`RequestMeter.delta` of the call. Every replica
    receives the full request list, so ``requests`` comes from one record and
    ``executed`` is summed; tensor-parallel ranks inside one engine are not
    separate records.
    """
    task_s = max(r["end"] for r in records) - min(r["start"] for r in records)
    calls = [c for r in records for c in r["meter"]["calls"]]
    inference_s = (max(c[2] for c in calls) - min(c[1] for c in calls)) if calls else 0.0
    requests = dict(records[0]["meter"]["requests"])
    total = sum(requests.values())
    executed = [sum(r["meter"]["executed"].values()) for r in records]
    scored = _sum_or_none(r["meter"]["scored_tokens"] for r in records)
    generated = _sum_or_none(r["meter"]["generated_tokens"] for r in records)
    return {
        "examples": examples,
        "task_s": task_s,
        "inference_s": inference_s,
        "other_s": task_s - inference_s,
        "requests": requests,
        "requests_total": total,
        "executed_per_replica": executed,
        "distribution_exact": sum(executed) == total,
        "scored_sequences": _sum_or_none(r["meter"]["scored_sequences"] for r in records),
        "scored_tokens": scored,
        "input_tokens": _sum_or_none(r["meter"]["input_tokens"] for r in records),
        "generated_tokens": generated if requests.get("generate_until") else (0 if generated is not None else None),
        "engine_s_per_replica": [r["meter"]["engine_s"] for r in records],
        "examples_per_s": _rate(examples, task_s),
        "requests_per_s": _rate(total, inference_s),
        "scored_tokens_per_s": _rate(scored, inference_s),
        "generated_tokens_per_s": _rate(generated, inference_s) if requests.get("generate_until") else None,
    }


def summarize_performance(
    task_perf: dict[str, dict],
    entries: dict[str, dict],
    *,
    setup_s: float,
    total_s: float,
    cache_policy: dict,
    warmup_policy: str,
) -> dict:
    """Run-level accuracy-workload throughput over the completed tasks."""
    done = {n: p for n, p in task_perf.items() if entries[n]["status"] == "completed"}
    tasks_s = sum(p["task_s"] for p in done.values())
    inference_s = sum(p["inference_s"] for p in done.values())
    examples = _sum_or_none(p["examples"] for p in done.values())
    requests = sum(p["requests_total"] for p in done.values())
    scored = _sum_or_none(p["scored_tokens"] for p in done.values())
    generative = [p for p in done.values() if p["requests"].get("generate_until")]
    generated = _sum_or_none(p["generated_tokens"] for p in generative) if generative else None
    generative_s = sum(p["inference_s"] for p in generative)
    return {
        "durations": {
            "setup_s": setup_s,
            "tasks_s": tasks_s,
            "inference_s": inference_s,
            "unfinished_tasks_s": sum(p["task_s"] for n, p in task_perf.items() if n not in done),
            "total_s": total_s,
        },
        "counts": {
            "completed_tasks": len(done),
            "examples": examples,
            "requests": requests,
            "scored_tokens": scored,
            "generated_tokens": generated,
        },
        "throughput": {
            "examples_per_s": _rate(examples, tasks_s),
            "requests_per_s": _rate(requests, inference_s),
            "scored_tokens_per_s": _rate(scored, inference_s),
            "generated_tokens_per_s": _rate(generated, generative_s),
        },
        "tasks": task_perf,
        "cache_policy": cache_policy,
        "warmup_policy": warmup_policy,
        "definitions": PERFORMANCE_DEFINITIONS,
    }


# -- Harness helpers --------------------------------------------------------------------


def _resolve_custom_task_dir(dataset_root: str | Path | None) -> str | None:
    candidates: list[Path] = []
    if dataset_root is not None:
        root = Path(dataset_root)
        candidates.append(root / "lm_eval_configs" / "tasks")
        candidates.append(root / "datasets" / "lm_eval_configs" / "tasks")
    candidates.append(Path.home() / "dataset" / "lm_eval_configs" / "tasks")
    for c in candidates:
        if c.is_dir():
            return str(c.resolve())
    return None


def quiet_harness(*, progress_bars: bool = False) -> None:
    """The harness environment / log levels of the historical HF path.

    ``progress_bars`` keeps them on: vLLM divides by the elapsed time of its bar, 0 for a disabled one.
    """
    os.environ.setdefault("HF_DATASETS_TRUST_REMOTE_CODE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if not progress_bars:
        os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    for name in ("lm_eval", "datasets", "huggingface_hub", "transformers"):
        logging.getLogger(name).setLevel(logging.ERROR)


def match_tasks(patterns: Sequence[str], available: Sequence[str], pattern_match) -> tuple[list[str], list[str]]:
    """``(task names, patterns matching nothing)``; names sorted as lm-eval matches them."""
    names = pattern_match(list(patterns), available)
    unmatched = [p for p in patterns if not pattern_match([p], available)]
    return names, unmatched


def _jsonable(obj):
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return item()
        except (TypeError, ValueError):
            pass
    if isinstance(obj, (set, frozenset, tuple)):
        return list(obj)
    return str(obj)


def write_task_output(directory: str | Path | None, name: str, output: dict) -> None:
    """lm-eval's output of one task (``<name>.json``) and its samples (``<name>.samples.jsonl``)."""
    if directory is None:
        return
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    samples = output.get("samples")
    raw = {k: v for k, v in output.items() if k != "samples"}
    (directory / f"{name}.json").write_text(json.dumps(raw, indent=2, default=_jsonable), encoding="utf-8")
    if samples:
        with open(directory / f"{name}.samples.jsonl", "w", encoding="utf-8") as f:
            for task, docs in samples.items():
                for doc in docs:
                    f.write(json.dumps({"task": task, **doc}, default=_jsonable) + "\n")


# -- HF backend ---------------------------------------------------------------------------


def run_qa_eval(
    model,
    tokenizer,
    *,
    tasks: Sequence[str] = DEFAULT_QA_TASKS,
    batch_size: int | str = HF_DEFAULT_BATCH_SIZE,
    dataset_root: str | Path | None = None,
    config: QAConfig | None = None,
    output_dir: str | Path | None = None,
) -> QAResult:
    """lm-eval accuracy of an in-memory model through ``HFLM`` (the ``hf`` backend).

    Returns the historical flat mapping (per-task percent plus ``acc_avg``) as
    a :class:`QAResult`; its ``report`` holds every task's metrics, coverage
    and failures, the effective configuration and the accuracy-workload
    throughput. ``config`` (default: ``QAConfig(batch_size=batch_size)``)
    supplies the task configuration; ``output_dir`` receives lm-eval's raw
    output per task.
    """
    cfg = config or QAConfig(batch_size=batch_size)
    if cfg.backend != "hf":
        raise ValueError("run_qa_eval is the hf backend; use eval.qa_vllm.run_vllm_qa for vllm")
    try:
        # lm-eval>=0.4.9 lazy-exports only evaluate/simple_evaluate on the
        # top-level package; import tasks/evaluator modules explicitly.
        from lm_eval import utils as lm_eval_utils
        from lm_eval.evaluator import simple_evaluate
        from lm_eval.models.huggingface import HFLM
        from lm_eval.tasks import TaskManager
    except ImportError as exc:
        raise ImportError(
            "lm-eval is required for QA eval. Install with: pip install 'lm-eval>=0.4.4'"
        ) from exc

    import torch

    from auto_quant.algorithms.transforms.rotation.record import mark_set_aside

    try:
        from lm_eval.models.huggingface import eval_logger

        eval_logger.setLevel(logging.ERROR)
    except Exception:
        pass
    quiet_harness()

    started = time.monotonic()
    bs = cfg.resolved_batch_size
    hflm_kwargs: dict[str, Any] = {"pretrained": model, "tokenizer": tokenizer, "batch_size": bs}
    if cfg.max_batch_size is not None:
        hflm_kwargs["max_batch_size"] = cfg.max_batch_size
    if cfg.max_length is not None:
        hflm_kwargs["max_length"] = cfg.max_length
    with mark_set_aside(model):  # which has its online transforms by now
        hflm = HFLM(**hflm_kwargs)
    # Avoid lm-eval trying to resolve a Hub SHA for a local path.
    hflm.pretrained = "local-autoquant"
    meter = RequestMeter()
    meter.instrument(hflm)

    tm_kwargs: dict = {"include_defaults": True}
    custom = _resolve_custom_task_dir(dataset_root)
    if custom is not None:
        tm_kwargs["include_path"] = custom
        logger.info("lm-eval custom tasks from %s", custom)
    task_manager = TaskManager(**tm_kwargs)
    task_names, unmatched = match_tasks(tasks, task_manager.all_tasks, lm_eval_utils.pattern_match)
    if not task_names:
        logger.warning("No lm-eval tasks matched %s", list(tasks))
    setup_s = time.monotonic() - started

    harness = cfg.harness_kwargs()
    entries: OrderedDict[str, dict] = OrderedDict()
    perf: dict[str, dict] = {}
    for task_name in task_names:
        logger.info("Evaluating QA task %s ...", task_name)
        entries[task_name], perf[task_name] = _evaluate_hf_task(
            hflm, task_name, simple_evaluate=simple_evaluate, task_manager=task_manager,
            harness=harness, meter=meter, batch_size=bs, torch=torch, output_dir=output_dir,
        )

    report = build_accuracy_report(
        requested=list(tasks), resolved=task_names, entries=entries, unmatched=unmatched, backend="hf"
    )
    report["task_config"] = task_config_report(cfg, simple_evaluate, custom)
    report["backend_config"] = {
        "requested": cfg.to_json(),
        "effective": {
            "batch_size": bs,
            "detected_batch_sizes": dict(getattr(hflm, "batch_sizes", {}) or {}),
            "max_length": getattr(hflm, "max_length", None),
            "add_bos_token": getattr(hflm, "add_bos_token", None),
            "device": str(getattr(hflm, "device", None)),
            "dtype": str(getattr(model, "dtype", None)).removeprefix("torch."),
            "oom_policy": "a fixed batch size is halved on out-of-memory errors down to 1"
            if isinstance(bs, int)
            else "lm-eval automatic batch size detection",
        },
    }
    report["performance"] = summarize_performance(
        perf,
        entries,
        setup_s=setup_s,
        total_s=time.monotonic() - started,
        cache_policy={
            "lm_eval_response_cache": "off",
            "lm_eval_request_cache": "off",
            "kv_cache": "per batch; nothing is reused across requests",
        },
        warmup_policy="none: every request is measured (the first batches include kernel selection)",
    )
    log_coverage(report)
    result = QAResult(report)
    if result:
        from eval.ppl import pretty_print_metrics

        pretty_print_metrics(result)
    return result


def _evaluate_hf_task(hflm, task_name, *, simple_evaluate, task_manager, harness, meter, batch_size, torch, output_dir):
    """``(entry, performance)`` of one task; a fixed batch size is halved on OOM."""
    auto = isinstance(batch_size, str)
    current = batch_size
    attempts = 0
    while True:
        attempts += 1
        if not auto:
            hflm.batch_size_per_gpu = current
        before = meter.snapshot()
        start = meter.clock()
        try:
            output = simple_evaluate(model=hflm, tasks=[task_name], task_manager=task_manager, **harness)
        except Exception as exc:
            end = meter.clock()
            if is_oom(exc) and not auto and current > 1:
                current = max(1, current // 2)
                logger.warning("OOM on %s; retry batch_size=%d", task_name, current)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            status, reason = classify_failure(exc)
            if reason == "out of memory":
                reason = f"out of memory at batch size {current}" if not auto else reason
            logger.warning("QA task %s %s (%s): %s", task_name, status, reason, exc)
            entry = failed_entry(status, reason, describe_exception(exc))
            entry.update(batch_size=current, attempts=attempts)
            return entry, task_performance(None, [{"start": start, "end": end, "meter": meter.delta(before)}])
        end = meter.clock()
        write_task_output(output_dir, task_name, output)
        entry = task_entry(task_name, output)
        entry.update(batch_size=current, attempts=attempts)
        if entry["percent"] is not None:
            logger.info("%s %s=%.2f%%", task_name, entry["metric"], entry["percent"])
        examples = (entry["examples"] or {}).get("effective")
        return entry, task_performance(examples, [{"start": start, "end": end, "meter": meter.delta(before)}])
