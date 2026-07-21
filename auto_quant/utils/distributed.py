"""Data-parallel helpers for multi-GPU block-wise quantization.

Each rank owns one GPU and a full model replica. Calibration samples are sharded
across ranks; every rank accumulates a partial Hessian on its shard and the
kernels merge them with ``dist.all_reduce`` so the solved weights match a
single-GPU run (up to floating-point summation order). Launch with ``torchrun``::

    torchrun --nproc_per_node=8 scripts/run_quantization.py --config ...

When not launched under ``torchrun`` every helper degrades to the single-process
path (rank 0, world size 1).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch

_EXPERT_ID_RE = re.compile(r"\.experts\.(\d+)\.")


def is_torchrun() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def init_distributed() -> tuple[int, int, int]:
    """Initialize the process group from ``torchrun`` env; return ``(rank, world, local_rank)``.

    No-op returning ``(0, 1, 0)`` when not launched under ``torchrun``.
    """
    import torch.distributed as dist

    if not is_torchrun():
        return 0, 1, 0

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        # Generous timeout: after quantization rank 0 exports + evaluates the full
        # model while the other ranks idle at the final barrier.
        from datetime import timedelta

        dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))
    return dist.get_rank(), dist.get_world_size(), local_rank


def get_rank() -> int:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def get_world_size() -> int:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return 1


def is_main() -> bool:
    return get_rank() == 0


def configure_rank_logging(rank: int | None = None) -> None:
    """Reduce duplicate logging under torchrun.

    Rank 0 keeps normal INFO logs. Non-main ranks still run the same code but
    only emit ERROR-level records to their redirected per-rank log file.
    """
    import logging

    if rank is None:
        rank = get_rank()
    if rank == 0:
        return

    for name in ("auto_quant", "transformers"):
        logging.getLogger(name).setLevel(logging.ERROR)
    logging.getLogger().setLevel(logging.ERROR)


def barrier() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def shard_indices(nsamples: int, rank: int | None = None, world: int | None = None) -> List[int]:
    """Contiguous per-rank slice of ``range(nsamples)`` (balanced remainder)."""
    if rank is None:
        rank = get_rank()
    if world is None:
        world = get_world_size()
    if world <= 1:
        return list(range(nsamples))
    base, rem = divmod(nsamples, world)
    start = rank * base + min(rank, rem)
    count = base + (1 if rank < rem else 0)
    return list(range(start, start + count))


def cleanup_distributed() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def all_reduce_min_int(value: int) -> int:
    """Return the min of ``value`` across all ranks (identity single-process).

    Used to agree on a common disk-layerwise resume point: a rank may have more
    incremental checkpoints than another, so all ranks restart from the earliest
    layer any rank still needs.
    """
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return value
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    buf = torch.tensor([int(value)], dtype=torch.int64, device=device)
    dist.all_reduce(buf, op=dist.ReduceOp.MIN)
    return int(buf.item())


def parse_expert_id(name: str) -> Optional[int]:
    """Return routed-expert index from a module name, or ``None`` if not routed.

    Matches ``...experts.{id}...`` (e.g. ``mlp.experts.17.down_proj``).
    Shared experts / routers do not match and return ``None``.
    """
    m = _EXPERT_ID_RE.search(name)
    return int(m.group(1)) if m else None


def owner_for_linear(name: str, world_size: int) -> int:
    """Rank that owns the quantization solve for ``name``.

    Routed ``experts.{e}`` → ``e % world_size``; everything else → rank 0.
    """
    if world_size <= 1:
        return 0
    eid = parse_expert_id(name)
    if eid is None:
        return 0
    return eid % world_size


def expert_parallel_enabled(pref: Any, world_size: int) -> bool:
    """Resolve ``expert_parallel_solve`` preference to a bool."""
    if pref is True:
        return world_size > 1
    if pref is False or pref is None:
        return False
    p = str(pref).strip().lower()
    if p in ("1", "true", "on", "yes", "expert"):
        return world_size > 1
    if p in ("0", "false", "off", "no", ""):
        return False
    if p == "auto":
        return world_size > 1
    raise ValueError(
        f"expert_parallel_solve must be false|true|auto, got {pref!r}"
    )


def resolve_solve_intra_parallel(
    pref: Any, n_jobs: int, *, cap: int | None = 8
) -> int:
    """Resolve within-rank concurrent solve width / ReQuant batch size.

    Applies to any algorithm's owned linears/groups on this rank (RTN / ReQuant /
    GPTQ / GPTAQ), independent of cross-rank ``expert_parallel_solve``.

    * ``1`` / ``false`` / ``off`` — serial
    * integer ``N > 1`` — up to ``N`` concurrent jobs (or batch chunk size)
    * ``0`` / ``auto`` / ``true`` — ``min(cap, n_jobs)`` when ``cap`` is set
      (default ``8``, used by GPTQ/GPTAQ thread pools); when ``cap is None``
      (ReQuant shape-batching), use all ``n_jobs`` on this rank
    """
    def _auto() -> int:
        if n_jobs <= 1:
            return 1
        if cap is None:
            return n_jobs
        return min(max(1, int(cap)), n_jobs)

    if n_jobs <= 1:
        return 1
    if pref is True:
        return _auto()
    if pref is False or pref is None:
        return 1
    if isinstance(pref, (int, float)):
        n = int(pref)
        if n <= 0:
            return _auto()
        return max(1, min(n, n_jobs))
    p = str(pref).strip().lower()
    if p in ("0", "auto", "on", "true", "yes", "all"):
        return _auto()
    if p in ("1", "false", "off", "no", "serial", ""):
        return 1
    try:
        n = int(p)
    except ValueError as exc:
        raise ValueError(
            f"solve_intra_parallel must be int|auto|true|false, got {pref!r}"
        ) from exc
    if n <= 0:
        return _auto()
    return max(1, min(n, n_jobs))


def _comm_device(device: torch.device | None = None) -> torch.device:
    if device is not None and torch.device(device).type == "cuda":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def broadcast_tensor_(
    tensor: torch.Tensor,
    src: int,
    *,
    group: Any = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """In-place broadcast ``tensor`` from ``src``. No-op when world size is 1.

    For NCCL, temporarily moves the buffer to CUDA if needed, then copies back
    to the original device/dtype storage.
    """
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1):
        return tensor

    backend = dist.get_backend(group)
    work = (
        _comm_device(device)
        if backend == "nccl"
        else torch.device("cpu")
    )
    orig_device = tensor.device
    buf = tensor if tensor.device == work else tensor.to(work)
    # Ensure contiguous for NCCL.
    if not buf.is_contiguous():
        buf = buf.contiguous()
        if tensor.device == work:
            tensor.copy_(buf)
            buf = tensor
    dist.broadcast(buf, src=src, group=group)
    if buf.data_ptr() != tensor.data_ptr() or buf.device != orig_device:
        tensor.copy_(buf.to(orig_device))
    return tensor


def sync_module_weights_(
    modules_by_name: Mapping[str, torch.nn.Module],
    names: Sequence[str],
    name_to_owner: Mapping[str, int],
    *,
    group: Any = None,
    device: torch.device | None = None,
) -> None:
    """Broadcast each module's ``weight`` from its owner rank (no-op if world=1)."""
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1):
        return
    for name in names:
        mod = modules_by_name.get(name)
        if mod is None:
            continue
        mod = getattr(mod, "module", mod)
        if not hasattr(mod, "weight") or mod.weight is None:
            continue
        src = int(name_to_owner[name])
        broadcast_tensor_(mod.weight.data, src, group=group, device=device)


def ensure_quantizer_sync_buffers_(quantizer: Any, weight: torch.Tensor) -> None:
    """Allocate ``scale``/``zero`` to match ``weight`` so a broadcast can land.

    Non-owner ranks skip ``find_params``; their default ``scale`` is a scalar
    zero buffer and cannot receive a per-channel broadcast. Layout mirrors
    :meth:`WeightQuantizer.find_params` for per-channel weights.
    """
    if weight is None:
        return
    gs = int(getattr(quantizer, "weight_groupsize", -1) or -1)
    if gs > 0:
        quantizer.scale = torch.zeros_like(weight, dtype=torch.float32)
        quantizer.zero = torch.zeros_like(quantizer.scale)
        return
    # per-channel: [out, 1, 1, ...] matching find_params reshape
    tail = [1] * (weight.ndim - 1)
    quantizer.scale = torch.zeros((weight.shape[0], *tail), dtype=torch.float32)
    quantizer.zero = torch.zeros_like(quantizer.scale)


def sync_quantizer_state_(
    quantizers: Dict[str, Any],
    qkeys_by_name: Mapping[str, str],
    name_to_owner: Mapping[str, int],
    modules_by_name: Mapping[str, torch.nn.Module] | None = None,
    *,
    group: Any = None,
    device: torch.device | None = None,
) -> None:
    """Broadcast ``scale`` / ``zero`` / ``maxq`` for each named linear's quantizer."""
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1):
        return
    rank = dist.get_rank(group)
    for name, qkey in qkeys_by_name.items():
        q = quantizers.get(qkey)
        if q is None:
            continue
        src = int(name_to_owner[name])
        if rank != src and modules_by_name is not None:
            mod = modules_by_name.get(name)
            if mod is not None:
                mod = getattr(mod, "module", mod)
                if hasattr(mod, "weight") and mod.weight is not None:
                    ensure_quantizer_sync_buffers_(q, mod.weight.data)
        for attr in ("scale", "zero", "maxq"):
            buf = getattr(q, attr, None)
            if buf is None or not torch.is_tensor(buf):
                continue
            broadcast_tensor_(buf, src, group=group, device=device)


def merge_hessian_(
    H: torch.Tensor,
    dXXT: Optional[torch.Tensor],
    n_local: float,
    *,
    device: torch.device,
    group: Any = None,
) -> float:
    """All-reduce a per-rank Hessian into the global Hessian, in place.

    Every rank passes its locally-normalized ``H`` (``= 2/n_local · Σ_local xxᵀ``,
    as produced by the GPTQ/GPTAQ/ReQuant accumulators) and its local token count
    ``n_local``. The reduction reconstructs the single-GPU statistics::

        H_global = Σ_r H_r · n_r / Σ_r n_r          (likewise dXXT)

    so the solved weights match a single-GPU run up to floating-point summation
    order. Returns the global token count ``n_total``.

    This is the single source of truth for DP Hessian merging; both the kernels
    (:func:`auto_quant.kernels.requant.requant_layer`) and the block-wise drivers
    call it. A no-op returning ``float(n_local)`` when not running distributed, so
    callers need no ``if distributed`` branches.
    """
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1):
        return float(n_local)

    backend = dist.get_backend(group)
    reduce_device = _comm_device(device) if backend == "nccl" else H.device
    H_work = H if H.device == reduce_device else H.to(reduce_device)
    dXXT_work = None
    if dXXT is not None:
        dXXT_work = (
            dXXT if dXXT.device == reduce_device else dXXT.to(reduce_device)
        )

    n_buf = torch.tensor(
        [float(n_local)], device=reduce_device, dtype=torch.float64
    )
    H_work.mul_(float(n_local))
    if dXXT_work is not None:
        dXXT_work.mul_(float(n_local))
    dist.all_reduce(n_buf, op=dist.ReduceOp.SUM, group=group)
    dist.all_reduce(H_work, op=dist.ReduceOp.SUM, group=group)
    if dXXT_work is not None:
        dist.all_reduce(dXXT_work, op=dist.ReduceOp.SUM, group=group)
    n_total = float(n_buf.item())
    # A routed MoE expert can receive zero tokens across all ranks; leave H at the
    # summed value (all-zero) so downstream dead-column handling makes it a no-op,
    # matching the single-GPU path instead of raising.
    if n_total > 0:
        H_work.div_(n_total)
        if dXXT_work is not None:
            dXXT_work.div_(n_total)

    if H_work.data_ptr() != H.data_ptr() or H_work.device != H.device:
        H.copy_(H_work.to(H.device))
    if (
        dXXT is not None
        and dXXT_work is not None
        and (
            dXXT_work.data_ptr() != dXXT.data_ptr()
            or dXXT_work.device != dXXT.device
        )
    ):
        dXXT.copy_(dXXT_work.to(dXXT.device))
    return n_total


@dataclass
class DPContext:
    """Data-parallel view shared by the block-wise drivers.

    Wraps ``(rank, world_size, group)`` and exposes the two operations a driver
    needs -- shard the calibration samples across ranks and merge the per-rank
    Hessians -- so the DP handling is uniform (and a no-op single-GPU) rather than
    re-derived in each driver.
    """

    rank: int
    world_size: int
    group: Any = None

    @classmethod
    def current(cls, group: Any = None) -> "DPContext":
        return cls(get_rank(), get_world_size(), group)

    @property
    def enabled(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    def shard(self, nsamples: int) -> List[int]:
        """Contiguous sample indices this rank is responsible for."""
        return shard_indices(nsamples, self.rank, self.world_size)

    def merge_hessian_(
        self,
        H: torch.Tensor,
        dXXT: Optional[torch.Tensor],
        n_local: float,
        *,
        device: torch.device,
    ) -> float:
        return merge_hessian_(H, dXXT, n_local, device=device, group=self.group)

    def owner_for_linear(self, name: str) -> int:
        return owner_for_linear(name, self.world_size)

    def sync_module_weights_(
        self,
        modules_by_name: Mapping[str, torch.nn.Module],
        names: Sequence[str],
        name_to_owner: Mapping[str, int],
        *,
        device: torch.device | None = None,
    ) -> None:
        sync_module_weights_(
            modules_by_name,
            names,
            name_to_owner,
            group=self.group,
            device=device,
        )

    def sync_quantizer_state_(
        self,
        quantizers: Dict[str, Any],
        qkeys_by_name: Mapping[str, str],
        name_to_owner: Mapping[str, int],
        modules_by_name: Mapping[str, torch.nn.Module] | None = None,
        *,
        device: torch.device | None = None,
    ) -> None:
        sync_quantizer_state_(
            quantizers,
            qkeys_by_name,
            name_to_owner,
            modules_by_name=modules_by_name,
            group=self.group,
            device=device,
        )
