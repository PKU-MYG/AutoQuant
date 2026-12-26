"""Inference-speed benchmark of the evaluated checkpoint (``--eval-mode speed``).

The speed phase runs after the metric phases (PPL / KL, accuracy) of the same
invocation, once their models are freed, in fresh worker processes
(:mod:`eval.speed_worker`, one process per GPU of each replica). Workers load the
same checkpoint with the same restore settings as the metric phases (rotation
and activation-quantization wrappers) and refuse to run if its files changed.
:func:`run_speed_benchmark` resolves those settings itself
(:func:`effective_checkpoint_config`), so direct callers get the same
transforms, and the same backend refusals, as the eval runner.

Parallelism has two independent axes:

* **Replicas** (data parallelism): ``replicas`` full copies of the model, each on
  its own GPU group. The global batches are split across the replicas, which run
  concurrently, so aggregate throughput grows with the replica count while the
  latency of one batch stays that of one replica.
* **Model sharding** (``gpus_per_replica > 1``): one copy of the model is split
  over several GPUs, for models that do not fit on one. ``sharding="tensor"`` is
  tensor parallelism (every layer split across the GPUs, collectives inside each
  layer); ``sharding="layers"`` places whole decoder layers on different GPUs
  (they run one after another; no micro-batching).

GPU allocation = ``replicas x gpus_per_replica``.

Benchmark boundaries, per replica process::

    load + warmup (untimed)                          -> ready
    per repeat: wait for the common start signal; sync GPUs; start clock
                for each assigned batch: sync, t0, generate, sync, t1
                stop clock
                count + checksum the outputs (untimed) -> result
    TTFT pass (optional): same loop with one new token

``generate`` is greedy, with exactly ``gen_tokens`` new tokens after an
``input_len`` prompt (EOS is ignored). The aggregate throughput of a repeat is
the generated tokens of all replicas divided by the window from the earliest
replica start to the latest replica end; the window timestamps come from
``time.monotonic`` (one host-wide monotonic clock: all replicas run on this
host). Generated tokens stay where the backend returns them (device tensors
for ``hf``, host token lists for ``vllm``); counting and checksumming them
happens after the window. Model loading, warmup and the host-to-device copy
of the prompts are outside every timed region.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import shutil
import socket
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Sequence

import torch

logger = logging.getLogger("auto_quant.eval")

SPEED_REPORT_SCHEMA = "autoquant-speed-v1"
BACKENDS = ("hf", "vllm")
#: Engine arguments that the speed options, or the measurement itself, determine.
VLLM_FIXED_ARGS = frozenset({
    "model", "tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size", "dtype", "max_model_len", "max_num_seqs",
    "gpu_memory_utilization", "enforce_eager", "enable_prefix_caching", "seed",
})
SHARDINGS = ("tensor", "layers")
DEVICE_TYPES = ("cuda", "cpu")
DTYPES = ("bfloat16", "float16", "float32")
PROMPT_SOURCES = ("wikitext2", "random")

# Inherited launcher variables would make a worker believe it is part of another job.
_DISTRIBUTED_ENV = (
    "RANK",
    "WORLD_SIZE",
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "ROLE_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
    "TORCHELASTIC_RUN_ID",
)
_REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class SpeedConfig:
    """Speed-benchmark settings (see the module docstring for the parallelism axes)."""

    backend: str = "hf"
    #: Indices of the GPUs visible to the eval process (``cuda:N`` numbering, i.e.
    #: positions in ``CUDA_VISIBLE_DEVICES``); ``None`` selects the first ``num_gpus``.
    gpus: tuple[int, ...] | None = None
    num_gpus: int = 1
    #: GPUs one model copy is sharded over; replicas = GPUs // gpus_per_replica.
    gpus_per_replica: int = 1
    sharding: str = "tensor"
    batch_size: int = 1
    #: Global batches per repeat, split across the replicas.
    num_batches: int = 4
    input_len: int = 128
    gen_tokens: int = 128
    #: Untimed full-length generate calls per replica before the first repeat.
    warmup: int = 1
    #: Timed passes over all batches.
    repeats: int = 3
    measure_ttft: bool = True
    dtype: str = "bfloat16"
    prompt_source: str = "wikitext2"
    #: ``cpu`` runs the replicas as CPU processes: a debugging / test mode, not a GPU measurement.
    device_type: str = "cuda"
    cpu_threads: int = 1
    timeout_s: float = 3600.0
    vllm_max_model_len: int | None = None
    vllm_gpu_memory_utilization: float = 0.9
    vllm_enforce_eager: bool = False
    #: Extra ``vllm.LLM`` engine arguments, like ``QAConfig.engine_args``.
    vllm_engine_args: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, value, allowed in (
            ("backend", self.backend, BACKENDS),
            ("sharding", self.sharding, SHARDINGS),
            ("device_type", self.device_type, DEVICE_TYPES),
            ("dtype", self.dtype, DTYPES),
            ("prompt_source", self.prompt_source, PROMPT_SOURCES),
        ):
            if value not in allowed:
                raise ValueError(f"speed {name} must be one of {allowed}, got {value!r}")
        for name in ("num_gpus", "gpus_per_replica", "batch_size", "num_batches", "input_len",
                     "gen_tokens", "repeats", "cpu_threads"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"speed {name} must be a positive integer, got {value!r}")
        if not isinstance(self.warmup, int) or self.warmup < 0:
            raise ValueError(f"speed warmup must be a non-negative integer, got {self.warmup!r}")
        if self.timeout_s <= 0:
            raise ValueError("speed timeout_s must be positive")
        self.vllm_engine_args = dict(self.vllm_engine_args or {})
        if self.vllm_engine_args and self.backend != "vllm":
            raise ValueError("speed vllm_engine_args apply to the vllm backend")
        fixed = sorted(VLLM_FIXED_ARGS & self.vllm_engine_args.keys())
        if fixed:
            raise ValueError(f"the vLLM engine arguments {fixed} follow from the other speed options")
        if self.gpus is not None:
            gpus = tuple(int(g) for g in self.gpus)
            if not gpus or min(gpus) < 0 or len(set(gpus)) != len(gpus):
                raise ValueError(f"speed gpus must be distinct non-negative indices, got {self.gpus!r}")
            self.gpus = gpus
        if self.device_type == "cpu" and self.backend == "vllm":
            raise ValueError("the vllm speed backend needs CUDA devices")
        if self.device_type == "cpu" and self.sharding == "layers" and self.gpus_per_replica > 1:
            raise ValueError("layer sharding places layers on different GPUs; it needs CUDA devices")

    @property
    def total_gpus(self) -> int:
        return len(self.gpus) if self.gpus is not None else self.num_gpus

    @property
    def model_sharding(self) -> str:
        if self.gpus_per_replica == 1:
            return "none"
        return "tensor_parallel" if self.sharding == "tensor" else "layer_split"

    def to_json(self) -> dict:
        data = dataclasses.asdict(self)
        data["gpus"] = list(self.gpus) if self.gpus is not None else None
        return data

    @classmethod
    def from_json(cls, data: dict) -> "SpeedConfig":
        data = dict(data)
        if data.get("gpus") is not None:
            data["gpus"] = tuple(data["gpus"])
        return cls(**data)


# -- GPU allocation and batch distribution ----------------------------------------


@dataclass(frozen=True)
class ReplicaPlan:
    """One model copy: its devices and the global batches it runs."""

    index: int
    #: Indices of the devices visible to the eval process.
    gpus: tuple[int, ...]
    #: Values for the worker's ``CUDA_VISIBLE_DEVICES`` (physical ids / UUIDs).
    physical: tuple[str, ...]
    batches: tuple[int, ...]

    def to_json(self) -> dict:
        return {
            "replica": self.index,
            "gpus": list(self.gpus),
            "physical_gpus": list(self.physical),
            "batches": list(self.batches),
        }


def visible_physical_ids(cuda_visible_devices: str | None, count: int) -> list[str]:
    """Physical id (as ``CUDA_VISIBLE_DEVICES`` names it) of each visible device index."""
    if cuda_visible_devices is None or not cuda_visible_devices.strip():
        return [str(i) for i in range(count)]
    ids = [part.strip() for part in cuda_visible_devices.split(",") if part.strip()]
    return ids[:count]


def resolve_speed_devices(
    cfg: SpeedConfig, visible_count: int, cuda_visible_devices: str | None
) -> list[tuple[int, str]]:
    """``(visible index, physical id)`` of every device the speed phase uses."""
    indices = list(cfg.gpus) if cfg.gpus is not None else list(range(cfg.num_gpus))
    if cfg.device_type == "cpu":
        return [(i, f"cpu-slot-{i}") for i in indices]
    if visible_count < 1:
        raise RuntimeError("the speed benchmark needs a visible CUDA GPU (or --speed-device cpu for a dry run)")
    out_of_range = [i for i in indices if i >= visible_count]
    if out_of_range:
        raise ValueError(
            f"speed GPUs {out_of_range} are not visible: {visible_count} GPU(s) visible "
            f"(indices 0..{visible_count - 1} of CUDA_VISIBLE_DEVICES)"
        )
    physical = visible_physical_ids(cuda_visible_devices, visible_count)
    return [(i, physical[i]) for i in indices]


def split_batches(num_batches: int, replicas: int) -> list[list[int]]:
    """Balanced contiguous split of the global batch indices over the replicas."""
    base, remainder = divmod(num_batches, replicas)
    out, start = [], 0
    for replica in range(replicas):
        count = base + (1 if replica < remainder else 0)
        out.append(list(range(start, start + count)))
        start += count
    return out


def plan_replicas(
    devices: Sequence[tuple[int, str]], gpus_per_replica: int, num_batches: int
) -> list[ReplicaPlan]:
    """Group the devices into replicas of ``gpus_per_replica`` and assign batches."""
    if len(devices) % gpus_per_replica:
        raise ValueError(
            f"{len(devices)} speed GPU(s) cannot be split into replicas of "
            f"{gpus_per_replica} GPU(s); use a multiple of gpus_per_replica"
        )
    replicas = len(devices) // gpus_per_replica
    if num_batches < replicas:
        raise ValueError(
            f"num_batches ({num_batches}) is smaller than the replica count ({replicas}): "
            "idle replicas would hold GPUs without contributing; raise num_batches or use fewer GPUs"
        )
    if num_batches % replicas:
        logger.warning(
            "speed: %d batches over %d replicas is uneven; the replicas with an extra batch "
            "set the aggregate window",
            num_batches,
            replicas,
        )
    batches = split_batches(num_batches, replicas)
    plans = []
    for replica in range(replicas):
        group = devices[replica * gpus_per_replica : (replica + 1) * gpus_per_replica]
        plans.append(
            ReplicaPlan(
                index=replica,
                gpus=tuple(index for index, _ in group),
                physical=tuple(physical for _, physical in group),
                batches=tuple(batches[replica]),
            )
        )
    return plans


def worker_layout(plans: Sequence[ReplicaPlan], cfg: SpeedConfig, ports: Sequence[int] | None = None) -> list[dict]:
    """Processes to launch: one per replica, or one per GPU for an HF tensor-parallel replica.

    Each entry carries the worker's ``replica``, ``rank``, ``world`` (processes of
    the replica) and the environment overrides it needs (``None`` removes an
    inherited variable).
    """
    per_replica = (
        cfg.gpus_per_replica
        if cfg.backend == "hf" and cfg.sharding == "tensor" and cfg.gpus_per_replica > 1
        else 1
    )
    layout = []
    for replica in plans:
        port = None
        if per_replica > 1:
            port = ports[replica.index] if ports is not None else free_port()
        for rank in range(per_replica):
            env: dict[str, str | None] = {name: None for name in _DISTRIBUTED_ENV}
            if cfg.device_type == "cuda":
                env["CUDA_VISIBLE_DEVICES"] = ",".join(replica.physical)
            if per_replica > 1:
                env.update(
                    MASTER_ADDR="127.0.0.1",
                    MASTER_PORT=str(port),
                    RANK=str(rank),
                    WORLD_SIZE=str(per_replica),
                    LOCAL_RANK=str(rank),
                    LOCAL_WORLD_SIZE=str(per_replica),
                )
            layout.append({"replica": replica.index, "rank": rank, "world": per_replica, "env": env})
    return layout


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# -- Prompts ------------------------------------------------------------------------


def build_prompt_batches(
    corpus: torch.Tensor, *, batch_size: int, input_len: int, num_batches: int
) -> torch.Tensor:
    """``[num_batches, batch_size, input_len]`` consecutive, non-overlapping corpus windows.

    Every sequence of every batch is a different window; a corpus shorter than
    the workload is reused cyclically (with a warning).
    """
    flat = corpus.reshape(-1).to(torch.long)
    need = num_batches * batch_size * input_len
    if flat.numel() < input_len:
        raise ValueError(f"the prompt corpus has {flat.numel()} tokens, fewer than input_len={input_len}")
    if flat.numel() < need:
        logger.warning(
            "speed: the prompt corpus has %d tokens for %d needed; windows are reused cyclically",
            flat.numel(),
            need,
        )
        flat = flat.repeat(-(-need // flat.numel()))
    return flat[:need].reshape(num_batches, batch_size, input_len).clone()


def random_prompt_batches(
    vocab_size: int, *, batch_size: int, input_len: int, num_batches: int, seed: int = 0
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab_size, (num_batches, batch_size, input_len), generator=generator)


# -- Aggregation --------------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile (``numpy.percentile`` default), ``q`` in [0, 100]."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100.0
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _spread(values: Sequence[float]) -> dict:
    return {
        "mean": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "per_repeat": list(values),
    }


def _latency_ms(seconds: Sequence[float]) -> dict | None:
    if not seconds:
        return None
    ms = [s * 1e3 for s in seconds]
    return {
        "count": len(ms),
        "mean": statistics.fmean(ms),
        "p50": percentile(ms, 50),
        "p90": percentile(ms, 90),
        "p99": percentile(ms, 99),
        "max": max(ms),
    }


def aggregate_repeat(records: Sequence[dict]) -> dict:
    """Aggregate one timed pass: ``records`` holds one record per replica.

    A record is ``{"replica", "start", "end", "batches": [{"batch", "latency_s",
    "output_tokens", "sequences"}]}`` with wall-clock ``start`` / ``end`` seconds.
    """
    if not records:
        raise ValueError("no replica records")
    start = min(r["start"] for r in records)
    end = max(r["end"] for r in records)
    wall = end - start
    if wall <= 0:
        raise ValueError(f"non-positive benchmark window ({wall} s)")
    tokens = sum(b["output_tokens"] for r in records for b in r["batches"])
    sequences = sum(b["sequences"] for r in records for b in r["batches"])
    return {
        "wall_s": wall,
        "output_tokens": tokens,
        "sequences": sequences,
        "output_tokens_per_s": tokens / wall,
        "sequences_per_s": sequences / wall,
    }


def summarize_speed(
    plans: Sequence[ReplicaPlan],
    cfg: SpeedConfig,
    repeat_records: Sequence[Sequence[dict]],
    ttft_records: Sequence[dict] | None = None,
) -> dict:
    """Throughput, latency and per-replica numbers from the collected records."""
    repeats = [aggregate_repeat(records) for records in repeat_records]
    batches = [b for records in repeat_records for r in records for b in r["batches"]]
    expected = cfg.batch_size * cfg.gen_tokens
    latency = _latency_ms([b["latency_s"] for b in batches])
    ttft = _latency_ms([b["latency_s"] for r in ttft_records or () for b in r["batches"]])
    per_replica = []
    for plan in plans:
        mine = [r for records in repeat_records for r in records if r["replica"] == plan.index]
        busy = [r["end"] - r["start"] for r in mine]
        tokens = [sum(b["output_tokens"] for b in r["batches"]) for r in mine]
        per_replica.append(
            {
                **plan.to_json(),
                "output_tokens_per_s_mean": statistics.fmean(t / s for t, s in zip(tokens, busy)),
                "busy_s_mean": statistics.fmean(busy),
                "batch_latency_ms_mean": statistics.fmean(
                    b["latency_s"] * 1e3 for r in mine for b in r["batches"]
                ),
            }
        )
    result = {
        "throughput": {
            "output_tokens_per_s": _spread([r["output_tokens_per_s"] for r in repeats]),
            "sequences_per_s": _spread([r["sequences_per_s"] for r in repeats]),
            "wall_s": _spread([r["wall_s"] for r in repeats]),
            "output_tokens_per_repeat": repeats[0]["output_tokens"],
            "sequences_per_repeat": repeats[0]["sequences"],
        },
        "latency_ms": {"batch": latency, "ttft": ttft},
        "generated_tokens_exact": all(b["output_tokens"] == expected for b in batches),
        "per_replica": per_replica,
    }
    if ttft is not None and cfg.gen_tokens > 1:
        result["latency_ms"]["decode_step"] = (latency["mean"] - ttft["mean"]) / (cfg.gen_tokens - 1)
    return result


# -- Checkpoint identity and runtime format -------------------------------------------


def checkpoint_fingerprint(path: str | Path) -> dict:
    """Resolved source, hub revision and weight / config file manifest, plus its digest."""
    from eval.cache_store import digest
    from eval.kl import checkpoint_identity

    identity = checkpoint_identity(None, path)
    return {"identity": identity, "sha256": digest(identity)}


def autoquant_quant_metadata(path: str | Path) -> dict | None:
    """Weight-quantization settings recorded beside an AutoQuant checkpoint, if any."""
    root = Path(path)
    sidecar = root / "quant_config.json"
    if sidecar.is_file():
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        if isinstance(data, dict) and "bits" in data:
            return {k: data.get(k) for k in ("format", "algorithm", "bits", "group_size", "sym")}
    config = root / "config.yaml"
    if config.is_file():
        from eval.checkpoint import _load_yaml_dict

        quant = (_load_yaml_dict(config) or {}).get("quant") or {}
        if isinstance(quant, dict) and "bits" in quant:
            return {
                "format": "fake_quant",
                "algorithm": quant.get("algorithm"),
                "bits": quant.get("bits"),
                "group_size": quant.get("group_size"),
                "sym": quant.get("sym"),
            }
    return None


def describe_runtime_format(
    *,
    backend: str,
    parameter_dtypes: dict[str, int],
    hf_quantization: dict | None = None,
    autoquant: dict | None = None,
    online_hadamard: int = 0,
    act_quant: int = 0,
    key_cache: int = 0,
    int4_pack_present: bool = False,
    vllm_quantization: str | None = None,
) -> dict:
    """What actually executes during the timed passes.

    ``parameter_dtypes`` maps a dtype name to its parameter count. An AutoQuant
    fake-quant checkpoint stores weights on the low-bit grid in a dense dtype, so
    unless an integration supplies low-bit kernels (``hf_quantization`` /
    ``vllm_quantization``) the GEMMs run in that dense dtype. A mark of this
    repository in ``config.json`` names online transforms and supplies none.
    """
    from auto_quant.algorithms.transforms.rotation.record import MARKS

    if (hf_quantization or {}).get("quant_method") in MARKS:
        hf_quantization = None
    if vllm_quantization in MARKS:
        vllm_quantization = None
    dense = max(parameter_dtypes, key=parameter_dtypes.get) if parameter_dtypes else "unknown"
    kernel_quant = vllm_quantization if backend == "vllm" else (hf_quantization or {}).get("quant_method")
    if kernel_quant:
        kernels = f"{kernel_quant} low-bit kernels ({'vLLM' if backend == 'vllm' else 'transformers'})"
    else:
        kernels = f"dense {dense} GEMMs (no low-bit kernels)"
    if autoquant and not kernel_quant:
        group = autoquant.get("group_size")
        weights = (
            f"AutoQuant fake-quant W{autoquant.get('bits')}"
            f"{'' if group in (None, -1) else f' g{group}'} values stored as {dense}"
        )
    elif kernel_quant:
        weights = f"{kernel_quant}-packed weights"
    else:
        weights = f"unquantized {dense}"
    extras = []
    if online_hadamard:
        extras.append(f"online Hadamard on {online_hadamard} linears")
    if act_quant:
        extras.append(f"fake activation quantization on {act_quant} linears")
    if key_cache:
        extras.append(f"fake quantization of the K cache in {key_cache} attentions")
    summary = f"{weights}; {kernels}" + "".join(f"; {e}" for e in extras)
    return {
        "summary": summary,
        "weights": weights,
        "kernels": kernels,
        "low_bit_kernels": bool(kernel_quant),
        "parameter_dtypes": dict(parameter_dtypes),
        "autoquant_quantization": autoquant,
        "hf_quantization_config": hf_quantization,
        "online_hadamard_wrappers": int(online_hadamard),
        "act_quant_wrappers": int(act_quant),
        "key_cache_quantizers": int(key_cache),
        "int4_pack": {
            "present": bool(int4_pack_present),
            "used": False,
            "note": "packed int4 shards are a storage format here; no int4 inference kernels consume them",
        },
    }


def checkpoint_source(model_path: str | Path) -> tuple[str, str]:
    """``("local", absolute path)`` for a local directory, else ``("hub", id)`` verbatim.

    Same rule as ``from_pretrained``: an existing directory (relative to the
    caller's working directory) is local; anything else is a hub model id.
    """
    local = Path(str(model_path)).expanduser()
    if local.is_dir():
        return "local", str(local.resolve())
    return "hub", str(model_path)


def effective_checkpoint_config(model_path: str | Path, ckpt_cfg=None, rotate: bool | None = None):
    """The restore settings :func:`eval.model_loader.load_eval_model` applies to ``model_path``.

    A copy of ``ckpt_cfg``, or the checkpoint's own settings
    (``config.yaml`` / sidecars) when it is ``None``; an explicit ``rotate``
    overrides either, as in the loader.
    """
    from eval.checkpoint import load_eval_checkpoint_config

    cfg = dataclasses.replace(ckpt_cfg) if ckpt_cfg is not None else load_eval_checkpoint_config(model_path)
    if rotate is not None:
        cfg.rotate = bool(rotate)
    return cfg


def needs_online_wrappers(ckpt_cfg, model_path: str | Path | None = None) -> list[str]:
    """Inference-time wrappers the eval loader restores under ``ckpt_cfg`` (resolved settings).

    ``model_path`` adds the quantizers recorded with the checkpoint that
    ``ckpt_cfg`` does not name, as in the loader.
    """
    from auto_quant.algorithms.transforms.rotation.local import LocalRotation

    wrappers = []
    if model_path is not None and LocalRotation.needed_by(model_path):
        wrappers.append("online Hadamard (local rotation)")
    elif ckpt_cfg.rotate and ckpt_cfg.rotation_mode == "spinquant":
        wrappers.append("SpinQuant online rotations")
    elif ckpt_cfg.needs_runtime_hadamard:
        if ckpt_cfg.online_compensation:
            wrappers.append("online Hadamard (down_proj)")
        if ckpt_cfg.cross_head_hadamard:
            wrappers.append("online Hadamard across the attention heads (o_proj)")
    act_quant = ckpt_cfg.act_quant_config
    if model_path is not None:
        from eval.model_loader import effective_act_quant_config

        act_quant = effective_act_quant_config(ckpt_cfg, model_path)
    if act_quant is not None and act_quant.a_bits < 16:
        wrappers.append(f"activation quantization (a_bits={act_quant.a_bits})")
    if act_quant is not None and act_quant.k_bits < 16:
        wrappers.append(f"K cache quantization (k_bits={act_quant.k_bits})")
    return wrappers


def restore_settings(ckpt_cfg, model_path: str | Path) -> dict:
    """The resolved restore settings, for the report."""
    return {
        "rotate": bool(ckpt_cfg.rotate),
        "rotation_mode": ckpt_cfg.rotation_mode,
        "online_compensation": bool(ckpt_cfg.online_compensation),
        "cross_head_hadamard": bool(ckpt_cfg.cross_head_hadamard),
        "qk_hadamard": bool(ckpt_cfg.qk_hadamard),
        "a_bits": int(ckpt_cfg.a_bits),
        "k_bits": int(ckpt_cfg.k_bits),
        "wrappers": needs_online_wrappers(ckpt_cfg, model_path),
    }


def _has_tensor_parallel_plan(model_path: str | Path) -> bool:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(str(model_path), trust_remote_code=True)
    candidates = [config]
    if hasattr(config, "get_text_config"):
        candidates.append(config.get_text_config())
    return any(getattr(c, "base_model_tp_plan", None) for c in candidates)


def check_speed_support(model_path: str | Path, cfg: SpeedConfig, ckpt_cfg=None) -> None:
    """Refuse configurations whose timed model would differ from the evaluated one.

    ``ckpt_cfg`` is the resolved restore configuration
    (:func:`effective_checkpoint_config`; resolved here when ``None``).
    """
    if ckpt_cfg is None:
        ckpt_cfg = effective_checkpoint_config(model_path)
    wrappers = needs_online_wrappers(ckpt_cfg, model_path)
    if cfg.backend == "vllm":
        try:
            import vllm  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("--speed-backend vllm needs the vllm package in this environment") from exc
        from eval.vllm_serving import check_ranks, engine_conflicts, plan_vllm

        plan = plan_vllm(model_path, ckpt_cfg, option="--speed-backend")
        check_ranks(plan, cfg.gpus_per_replica if cfg.sharding == "tensor" else 1)
        if plan is not None:
            engine_conflicts(cfg.vllm_engine_args)
    if cfg.backend == "hf" and cfg.model_sharding == "tensor_parallel":
        if wrappers:
            raise ValueError(
                f"tensor parallelism shards the inputs of the linears that the restored wrappers "
                f"({', '.join(wrappers)}) transform as a whole; use --speed-sharding layers"
            )
        if not _has_tensor_parallel_plan(model_path):
            raise ValueError(
                f"{model_path} has no transformers tensor-parallel plan; use --speed-sharding layers"
            )


# -- Orchestration --------------------------------------------------------------------


class SpeedBenchmarkError(RuntimeError):
    """A speed worker failed; the message carries its error and log tail."""


def _log_tail(path: Path, lines: int = 25) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(text[-lines:])


class _Coordinator:
    """Parent side of the start / result protocol over a ``TCPStore``."""

    def __init__(self, store, processes: list[dict], timeout_s: float):
        self.store = store
        self.processes = processes
        self.deadline = time.monotonic() + timeout_s

    def _check_workers(self) -> None:
        for proc in self.processes:
            key = f"error:{proc['replica']}:{proc['rank']}"
            if self.store.check([key]):
                raise SpeedBenchmarkError(
                    f"speed worker (replica {proc['replica']}, rank {proc['rank']}) failed:\n"
                    f"{self.store.get(key).decode('utf-8', 'replace')}"
                )
            code = proc["popen"].poll()
            if code and self.store.check([f"final:{proc['replica']}:{proc['rank']}"]):  # an engine may abort while the interpreter shuts down
                logger.warning("speed: worker %s:%s exited with %s after its last result; log %s", proc["replica"], proc["rank"], code, proc["log"])
            elif code not in (None, 0):
                raise SpeedBenchmarkError(
                    f"speed worker (replica {proc['replica']}, rank {proc['rank']}) exited with {code}; "
                    f"log {proc['log']}:\n{_log_tail(proc['log'])}"
                )
        if time.monotonic() > self.deadline:
            raise SpeedBenchmarkError("speed benchmark timed out (see --speed-timeout)")

    def wait_count(self, key: str, count: int) -> None:
        while self.store.add(key, 0) < count:
            self._check_workers()
            time.sleep(0.02)

    def collect(self, keys: Sequence[str]) -> list[dict]:
        while not self.store.check(list(keys)):
            self._check_workers()
            time.sleep(0.02)
        return [json.loads(self.store.get(key)) for key in keys]

    def release(self, key: str) -> None:
        self.store.set(key, "1")


def _launch(layout: list[dict], spec: dict, work_dir: Path) -> list[dict]:
    """Start one worker per ``layout`` entry; all paths in ``spec`` are absolute.

    Workers run in ``work_dir`` (absolute; it holds no Python files, so
    nothing there shadows a module, and a hub model id never matches a
    directory of the repository). If any spec, log or process cannot be
    created, the workers already started are stopped and reaped before the
    original error propagates.
    """
    work_dir = Path(work_dir).resolve()
    processes: list[dict] = []
    base_env = dict(os.environ)
    python_path = [str(_REPO_ROOT)] + [p for p in base_env.get("PYTHONPATH", "").split(os.pathsep) if p]
    try:
        for proc in layout:
            env = dict(base_env)
            for name, value in proc["env"].items():
                if value is None:
                    env.pop(name, None)
                else:
                    env[name] = value
            env["PYTHONPATH"] = os.pathsep.join(python_path)
            tag = f"replica{proc['replica']}_rank{proc['rank']}"
            spec_path = work_dir / f"{tag}.json"
            spec_path.write_text(
                json.dumps({**spec, "replica": proc["replica"], "rank": proc["rank"], "world": proc["world"]}),
                encoding="utf-8",
            )
            log_path = work_dir / f"{tag}.log"
            with open(log_path, "wb") as log:
                popen = subprocess.Popen(
                    [sys.executable, "-m", "eval.speed_worker", str(spec_path)],
                    env=env,
                    cwd=str(work_dir),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            processes.append({**proc, "popen": popen, "log": log_path})
    except BaseException:
        _stop(processes)
        raise
    return processes


def _stop(processes: list[dict], grace_s: float = 15.0) -> None:
    """Terminate (then kill) and reap every worker; never raises for a worker already gone."""
    for proc in processes:
        try:
            if proc["popen"].poll() is None:
                proc["popen"].terminate()
        except OSError:
            pass
    deadline = time.monotonic() + grace_s
    for proc in processes:
        try:
            proc["popen"].wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                proc["popen"].kill()
            except OSError:
                pass
            proc["popen"].wait()


def run_speed_benchmark(
    model_path: str | Path,
    cfg: SpeedConfig,
    prompts: torch.Tensor,
    *,
    work_dir: str | Path,
    ckpt_cfg=None,
    rotate: bool | None = None,
    role: str = "quant",
    expected_fingerprint: dict | None = None,
    prompt_source: str | None = None,
) -> dict:
    """Benchmark ``model_path`` with ``cfg`` on ``prompts`` (``[num_batches, B, S]``) and report.

    ``ckpt_cfg`` / ``rotate`` are resolved with
    :func:`effective_checkpoint_config` (the checkpoint's own settings when
    ``ckpt_cfg`` is ``None``), exactly as the eval loader does; the support
    checks and every worker use that one configuration. A local
    ``model_path`` and ``work_dir`` may be relative to the caller's working
    directory; both are resolved before any worker starts.
    ``expected_fingerprint`` (:func:`checkpoint_fingerprint`, taken when the
    metric phases started) makes the workers refuse a checkpoint whose files
    changed since.
    """
    if tuple(prompts.shape) != (cfg.num_batches, cfg.batch_size, cfg.input_len):
        raise ValueError(
            f"prompts are shaped {tuple(prompts.shape)}, expected "
            f"{(cfg.num_batches, cfg.batch_size, cfg.input_len)}"
        )
    source, model_ref = checkpoint_source(model_path)
    ckpt_cfg = effective_checkpoint_config(model_ref, ckpt_cfg, rotate)
    visible = torch.cuda.device_count() if cfg.device_type == "cuda" else 0
    devices = resolve_speed_devices(cfg, visible, os.environ.get("CUDA_VISIBLE_DEVICES"))
    plans = plan_replicas(devices, cfg.gpus_per_replica, cfg.num_batches)
    check_speed_support(model_ref, cfg, ckpt_cfg)
    fingerprint = expected_fingerprint or checkpoint_fingerprint(model_ref)

    work_dir = Path(work_dir).expanduser().resolve()
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    prompts_path = work_dir / "prompts.pt"
    torch.save(prompts.to(torch.long).contiguous(), prompts_path)

    from torch.distributed import TCPStore

    store = TCPStore(
        "127.0.0.1", 0, is_master=True, wait_for_workers=False, timeout=timedelta(seconds=cfg.timeout_s)
    )
    layout = worker_layout(plans, cfg)
    spec = {
        "model_path": model_ref,
        "config": cfg.to_json(),
        "ckpt_cfg": dataclasses.asdict(ckpt_cfg),
        "fingerprint_sha256": fingerprint["sha256"],
        "prompts_path": str(prompts_path),
        "store_port": store.port,
        "batches": {str(p.index): list(p.batches) for p in plans},
    }
    logger.info(
        "speed: %s backend, %d replica(s) x %d GPU(s) (sharding=%s), %d process(es); logs in %s",
        cfg.backend,
        len(plans),
        cfg.gpus_per_replica,
        cfg.model_sharding,
        len(layout),
        work_dir,
    )
    started = time.time()
    processes: list[dict] = []
    try:
        processes = _launch(layout, spec, work_dir)
        coordinator = _Coordinator(store, processes, cfg.timeout_s)
        coordinator.wait_count("ready", len(processes))
        ready_s = time.time() - started
        repeat_records = []
        for repeat in range(cfg.repeats):
            coordinator.release(f"go:{repeat}")
            repeat_records.append(coordinator.collect([f"result:{p.index}:{repeat}" for p in plans]))
        ttft_records = None
        if cfg.measure_ttft:
            coordinator.release("go:ttft")
            ttft_records = coordinator.collect([f"ttft:{p.index}" for p in plans])
        coordinator.release("go:done")
        finals = coordinator.collect([f"final:{p['replica']}:{p['rank']}" for p in processes])
        for proc in processes:
            proc["popen"].wait(timeout=120)
        coordinator._check_workers()
    finally:
        _stop(processes)
    report = build_speed_report(
        model_path=model_ref,
        source=source,
        restore=restore_settings(ckpt_cfg, model_ref),
        role=role,
        cfg=cfg,
        plans=plans,
        repeat_records=repeat_records,
        ttft_records=ttft_records,
        finals=finals,
        fingerprint=fingerprint,
        prompt_source=prompt_source or cfg.prompt_source,
    )
    report["setup_s"] = ready_s
    report["logs"] = str(work_dir)
    log_speed_report(report)
    return report


def build_speed_report(
    *,
    model_path,
    role: str,
    source: str = "local",
    restore: dict | None = None,
    cfg: SpeedConfig,
    plans: Sequence[ReplicaPlan],
    repeat_records,
    ttft_records,
    finals: Sequence[dict],
    fingerprint: dict,
    prompt_source: str,
) -> dict:
    leaders = {f["replica"]: f for f in finals if f.get("rank", 0) == 0}
    runtime = leaders[plans[0].index]["runtime"]
    allocation = []
    for plan in plans:
        ranks = sorted((f for f in finals if f["replica"] == plan.index), key=lambda f: f.get("rank", 0))
        allocation.append(
            {
                **plan.to_json(),
                "devices": [d for f in ranks for d in f.get("devices", [])],
                "memory": [m for f in ranks for m in f.get("memory", [])],
                "load_s": leaders[plan.index].get("load_s"),
                "warmup_s": leaders[plan.index].get("warmup_s"),
            }
        )
    summary = summarize_speed(plans, cfg, repeat_records, ttft_records)
    return {
        "schema": SPEED_REPORT_SCHEMA,
        "checkpoint": {
            "path": str(model_path),
            "source": source,
            "role": role,
            "restore": restore,
            "fingerprint_sha256": fingerprint["sha256"],
            "files_unchanged_since_metrics": all(f.get("fingerprint_ok") for f in finals),
        },
        "backend": cfg.backend,
        "backend_versions": leaders[plans[0].index].get("versions"),
        "device_type": cfg.device_type,
        "precision": {
            "requested_dtype": cfg.dtype,
            "parameter_dtypes": runtime.get("parameter_dtypes"),
        },
        "runtime_format": runtime,
        "parallelism": {
            "replicas": len(plans),
            "gpus_per_replica": cfg.gpus_per_replica,
            "model_sharding": cfg.model_sharding,
            "total_gpus": len(plans) * cfg.gpus_per_replica,
            "allocation": allocation,
        },
        "workload": {
            "batch_size": cfg.batch_size,
            "num_batches": cfg.num_batches,
            "batches_per_replica": [len(p.batches) for p in plans],
            "input_len": cfg.input_len,
            "gen_tokens": cfg.gen_tokens,
            "warmup": cfg.warmup,
            "repeats": cfg.repeats,
            "prompt_source": prompt_source,
            "decoding": "greedy, exactly gen_tokens new tokens (EOS ignored)",
        },
        **summary,
        "timing": {
            "throughput_window": "all replicas start on a common signal; the window ends when the last "
            "replica finishes its last batch (latest end - earliest start)",
            "batch_latency": "device synchronize before and after one generate call of a batch",
            "ttft": "separate pass after the throughput repeats: generate with one new token",
            "clock": "time.monotonic window timestamps (host-wide), perf_counter batch latencies",
            "output_placement": "generated tokens stay where the backend returns them (hf: device "
            "tensors; vllm: host token lists)",
            "excluded": [
                "model load",
                "warmup",
                "prompt host-to-device copy",
                "output token counting and checksums (after the window)",
            ],
        },
        "config": cfg.to_json(),
    }


def log_speed_report(report: dict) -> None:
    throughput = report["throughput"]
    latency = report["latency_ms"]
    par = report["parallelism"]
    logger.info(
        "speed: %s | %d replica(s) x %d GPU(s) (%s) | B=%d x %d batches, in=%d out=%d",
        report["runtime_format"]["summary"],
        par["replicas"],
        par["gpus_per_replica"],
        par["model_sharding"],
        report["workload"]["batch_size"],
        report["workload"]["num_batches"],
        report["workload"]["input_len"],
        report["workload"]["gen_tokens"],
    )
    logger.info(
        "speed: %.1f output tok/s, %.2f seq/s (mean of %d repeats) | batch latency mean %.1f ms "
        "p90 %.1f ms%s",
        throughput["output_tokens_per_s"]["mean"],
        throughput["sequences_per_s"]["mean"],
        len(throughput["output_tokens_per_s"]["per_repeat"]),
        latency["batch"]["mean"],
        latency["batch"]["p90"],
        f" | TTFT mean {latency['ttft']['mean']:.1f} ms" if latency.get("ttft") else "",
    )


def speed_prompts(cfg: SpeedConfig, tokenizer, *, dataset_root=None, use_cache: bool = True) -> torch.Tensor:
    """The prompt batches for ``cfg`` (wikitext-2 test windows, or seeded random ids)."""
    if cfg.prompt_source == "random":
        vocab = len(tokenizer) if tokenizer is not None else None
        if not vocab:
            raise ValueError("random speed prompts need the tokenizer vocabulary size")
        return random_prompt_batches(
            vocab, batch_size=cfg.batch_size, input_len=cfg.input_len, num_batches=cfg.num_batches
        )
    from eval.data import get_test_encoding

    corpus = get_test_encoding(tokenizer, "wikitext2", dataset_root=dataset_root, use_cache=use_cache)
    return build_prompt_batches(
        corpus, batch_size=cfg.batch_size, input_len=cfg.input_len, num_batches=cfg.num_batches
    )


def describe_environment() -> dict[str, Any]:
    import platform

    import transformers

    env: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if torch.cuda.is_available():
        env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return env
