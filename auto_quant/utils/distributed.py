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

import logging
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

_EXPERT_ID_RE = re.compile(r"\.experts\.(\d+)\.")
logger = logging.getLogger("auto_quant")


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

        backend = os.environ.get("AUTOQUANT_DIST_BACKEND", "nccl").lower()
        if backend not in ("nccl", "gloo"):
            raise ValueError(
                f"AUTOQUANT_DIST_BACKEND must be nccl or gloo; got {backend!r}"
            )
        dist.init_process_group(backend=backend, timeout=timedelta(hours=2))
        if local_rank == 0:
            logger.info("distributed backend=%s world=%s", backend, dist.get_world_size())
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
    backend = dist.get_backend()
    if backend == "nccl" and torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device("cpu")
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


def _multi_rank() -> bool:
    import torch.distributed as dist

    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def broadcast_object(obj: Any, src: int = 0) -> Any:
    """Return rank ``src``'s ``obj`` on every rank (identity single-process)."""
    import torch.distributed as dist

    if not _multi_rank():
        return obj
    buf = [obj if dist.get_rank() == src else None]
    dist.broadcast_object_list(buf, src=src)
    return buf[0]


def all_gather_objects(obj: Any) -> List[Any]:
    """Every rank's ``obj``, ordered by rank (``[obj]`` single-process)."""
    import torch.distributed as dist

    if not _multi_rank():
        return [obj]
    out: List[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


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


def ensure_quantizer_sync_buffers_(quantizer: Any, weight: torch.Tensor) -> None:
    """Allocate ``scale``/``zero`` (and ``g_idx``) so a broadcast can land.

    Non-owner ranks skip ``find_params``; their default ``scale`` is a scalar
    zero buffer and cannot receive a per-channel broadcast. Layout mirrors
    :class:`~auto_quant.kernels.quant_primitives.WeightQuantizer`: per-channel
    ``[out, 1, ...]`` or compact group-wise ``[out, n_groups]``. A receiver
    that will get act-order groups carries a ``g_idx`` placeholder (set by the
    driver from the shared config), resized here to ``[in_features]``.
    """
    if weight is None:
        return
    shape = _canonical_scale_zero_shape(weight, quantizer)
    quantizer.scale = torch.zeros(shape, dtype=torch.float32)
    quantizer.zero = torch.zeros_like(quantizer.scale)
    if getattr(quantizer, "g_idx", None) is not None:
        quantizer.g_idx = torch.zeros(weight.shape[-1], dtype=torch.long)


def _module_weight(modules_by_name: Mapping[str, torch.nn.Module], name: str):
    mod = modules_by_name.get(name)
    if mod is None:
        return None, None
    mod = getattr(mod, "module", mod)
    if not hasattr(mod, "weight") or mod.weight is None:
        return mod, None
    return mod, mod.weight.data


def _dirty_sync_names(
    modules_by_name: Mapping[str, torch.nn.Module],
    names: Sequence[str],
) -> List[str]:
    """Keep names that exist and have a weight (skip holes / skipped linears)."""
    out: List[str] = []
    seen = set()
    for name in names:
        if name in seen:
            continue
        _, weight = _module_weight(modules_by_name, name)
        if weight is None:
            continue
        seen.add(name)
        out.append(name)
    return out


def _canonical_scale_zero_shape(weight: torch.Tensor, quantizer: Any) -> torch.Size:
    gs = int(getattr(quantizer, "weight_groupsize", -1) or -1)
    if gs > 0:
        # Compact group layout: one entry per (possibly partial) column group.
        return torch.Size((weight.shape[0], -(-weight.shape[-1] // gs)))
    tail = [1] * (weight.ndim - 1)
    return torch.Size((weight.shape[0], *tail))


def _quantizer_plan_entries(
    name: str,
    quantizer: Any,
    weight: torch.Tensor,
    *,
    allocate: bool,
) -> List[Tuple[str, str, torch.Size, torch.dtype]]:
    """Canonical ``(name, attr, shape, dtype)`` so every rank builds the same plan."""
    if quantizer is None:
        return []
    if allocate:
        ensure_quantizer_sync_buffers_(quantizer, weight)
    entries: List[Tuple[str, str, torch.Size, torch.dtype]] = []
    scale_shape = _canonical_scale_zero_shape(weight, quantizer)
    entries.append((name, "scale", scale_shape, torch.float32))
    entries.append((name, "zero", scale_shape, torch.float32))
    if getattr(quantizer, "g_idx", None) is not None:
        # Column indices travel exactly in the float32 payload (< 2**24).
        entries.append((name, "g_idx", torch.Size((weight.shape[-1],)), torch.long))
    maxq = getattr(quantizer, "maxq", None)
    if maxq is None or not torch.is_tensor(maxq):
        quantizer.maxq = torch.tensor(0.0)
    elif maxq.numel() != 1:
        raise RuntimeError(
            f"quantizer.maxq must be scalar, got shape {tuple(maxq.shape)}"
        )
    entries.append((name, "maxq", torch.Size(()), torch.float32))
    return entries


def _build_owner_pack_plan(
    owned_names: Sequence[str],
    modules_by_name: Mapping[str, torch.nn.Module],
    *,
    quantizers: Dict[str, Any] | None,
    qkeys_by_name: Mapping[str, str] | None,
    include_weight: bool,
    include_quantizer: bool,
    allocate_quantizer: bool,
) -> List[Tuple[str, str, torch.Size, torch.dtype, int]]:
    """Plan ``(name, attr, shape, dtype, numel)`` for one owner's packed payload."""
    plan: List[Tuple[str, str, torch.Size, torch.dtype, int]] = []
    for name in owned_names:
        _, weight = _module_weight(modules_by_name, name)
        if weight is None:
            continue
        if include_weight:
            plan.append(
                (
                    name,
                    "weight",
                    torch.Size(weight.shape),
                    weight.dtype,
                    int(weight.numel()),
                )
            )
        if not include_quantizer or quantizers is None or qkeys_by_name is None:
            continue
        qkey = qkeys_by_name.get(name)
        if qkey is None:
            continue
        q = quantizers.get(qkey)
        for name_i, attr, shape, dtype in _quantizer_plan_entries(
            name, q, weight, allocate=allocate_quantizer
        ):
            plan.append((name_i, attr, shape, dtype, int(shape.numel())))
    return plan


def _tensor_for_plan_entry(
    name: str,
    attr: str,
    shape: torch.Size,
    modules_by_name: Mapping[str, torch.nn.Module],
    quantizers: Dict[str, Any] | None,
    qkeys_by_name: Mapping[str, str] | None,
) -> torch.Tensor:
    if attr == "weight":
        _, weight = _module_weight(modules_by_name, name)
        assert weight is not None
        return weight
    assert quantizers is not None and qkeys_by_name is not None
    q = quantizers[qkeys_by_name[name]]
    buf = getattr(q, attr)
    if attr in ("scale", "zero") and tuple(buf.shape) != tuple(shape):
        out = torch.empty(shape, dtype=torch.float32, device=buf.device)
        out.copy_(buf.to(dtype=torch.float32).expand(shape))
        return out
    return buf


def _pack_owner_payload(
    plan: Sequence[Tuple[str, str, torch.Size, torch.dtype, int]],
    modules_by_name: Mapping[str, torch.nn.Module],
    quantizers: Dict[str, Any] | None,
    qkeys_by_name: Mapping[str, str] | None,
    work: torch.device,
) -> torch.Tensor:
    total = sum(numel for *_, numel in plan)
    buf = torch.empty(total, dtype=torch.float32, device=work)
    offset = 0
    for name, attr, shape, _dtype, numel in plan:
        src_t = _tensor_for_plan_entry(
            name, attr, shape, modules_by_name, quantizers, qkeys_by_name
        )
        flat = src_t.detach().to(device=work, dtype=torch.float32).reshape(-1)
        if flat.numel() != numel:
            raise RuntimeError(
                f"pack size mismatch for {name}.{attr}: "
                f"got {flat.numel()}, expect {numel}"
            )
        buf[offset : offset + numel].copy_(flat)
        offset += numel
    return buf


def _unpack_owner_payload(
    buf: torch.Tensor,
    plan: Sequence[Tuple[str, str, torch.Size, torch.dtype, int]],
    modules_by_name: Mapping[str, torch.nn.Module],
    quantizers: Dict[str, Any] | None,
    qkeys_by_name: Mapping[str, str] | None,
) -> None:
    offset = 0
    for name, attr, shape, dtype, numel in plan:
        chunk = buf[offset : offset + numel].reshape(shape).to(dtype=dtype)
        offset += numel
        if attr == "weight":
            _mod, weight = _module_weight(modules_by_name, name)
            assert weight is not None
            weight.copy_(chunk.to(device=weight.device))
            continue
        assert quantizers is not None and qkeys_by_name is not None
        q = quantizers[qkeys_by_name[name]]
        cur = getattr(q, attr, None)
        if cur is None or not torch.is_tensor(cur) or tuple(cur.shape) != tuple(shape):
            setattr(q, attr, chunk.detach().clone())
        else:
            cur.copy_(chunk.to(device=cur.device))


def sync_solved_state_(
    modules_by_name: Mapping[str, torch.nn.Module],
    names: Sequence[str],
    name_to_owner: Mapping[str, int],
    *,
    quantizers: Dict[str, Any] | None = None,
    qkeys_by_name: Mapping[str, str] | None = None,
    include_weight: bool = True,
    include_quantizer: bool = True,
    group: Any = None,
    device: torch.device | None = None,
    label: str | None = None,
) -> None:
    """Packed per-owner broadcast of dirty weights (+ optional quantizer state).

    All ranks must call with the same ordered ``names`` / ownership map. Each
    owner packs its dirty tensors into one float32 buffer and broadcasts once,
    cutting hundreds of NCCL launches down to ``#owners`` (typically
    ``world_size``). No-op when ``world_size == 1``.
    """
    import torch.distributed as dist

    if not (
        dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size(group) > 1
    ):
        return

    dirty = _dirty_sync_names(modules_by_name, names)
    if not dirty:
        return

    include_w = bool(include_weight)
    include_q = bool(
        include_quantizer and quantizers is not None and qkeys_by_name is not None
    )
    if not include_w and not include_q:
        return

    work = _comm_device(device)
    if work.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(work)

    rank = dist.get_rank(group)
    by_owner: Dict[int, List[str]] = defaultdict(list)
    for name in dirty:
        by_owner[int(name_to_owner[name])].append(name)

    tag = label or "ep-sync"
    t0 = time.time()
    nbytes = 0
    logger.debug(
        "%s: begin rank=%d dirty=%d owners=%d weight=%s quantizer=%s",
        tag,
        rank,
        len(dirty),
        len(by_owner),
        include_w,
        include_q,
    )

    for src in sorted(by_owner.keys()):
        owned_names = by_owner[src]
        plan = _build_owner_pack_plan(
            owned_names,
            modules_by_name,
            quantizers=quantizers,
            qkeys_by_name=qkeys_by_name,
            include_weight=include_w,
            include_quantizer=include_q,
            allocate_quantizer=(rank != src),
        )
        if not plan:
            continue
        total = sum(numel for *_, numel in plan)
        nbytes += total * 4
        if rank == src:
            buf = _pack_owner_payload(
                plan, modules_by_name, quantizers, qkeys_by_name, work
            )
        else:
            buf = torch.empty(total, dtype=torch.float32, device=work)
        dist.broadcast(buf, src=src, group=group)
        if rank != src:
            _unpack_owner_payload(
                buf, plan, modules_by_name, quantizers, qkeys_by_name
            )
        del buf

    if work.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(work)
    logger.debug(
        "%s: done rank=%d dirty=%d owners=%d ~%.1fMiB in %.2fs",
        tag,
        rank,
        len(dirty),
        len(by_owner),
        nbytes / (1024 * 1024),
        time.time() - t0,
    )


def sync_module_weights_(
    modules_by_name: Mapping[str, torch.nn.Module],
    names: Sequence[str],
    name_to_owner: Mapping[str, int],
    *,
    group: Any = None,
    device: torch.device | None = None,
) -> None:
    """Broadcast dirty module weights (packed per owner)."""
    sync_solved_state_(
        modules_by_name,
        names,
        name_to_owner,
        include_weight=True,
        include_quantizer=False,
        group=group,
        device=device,
        label="ep-sync-weights",
    )


def sync_quantizer_state_(
    quantizers: Dict[str, Any],
    qkeys_by_name: Mapping[str, str],
    name_to_owner: Mapping[str, int],
    modules_by_name: Mapping[str, torch.nn.Module] | None = None,
    *,
    group: Any = None,
    device: torch.device | None = None,
) -> None:
    """Broadcast dirty quantizer state (packed per owner; needs modules for shapes)."""
    if modules_by_name is None:
        import torch.distributed as dist

        if not (
            dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size(group) > 1
        ):
            return
        for name, qkey in qkeys_by_name.items():
            q = quantizers.get(qkey)
            if q is None:
                continue
            src = int(name_to_owner[name])
            for attr in ("scale", "zero", "maxq"):
                buf = getattr(q, attr, None)
                if buf is None or not torch.is_tensor(buf):
                    continue
                broadcast_tensor_(buf, src, group=group, device=device)
        return

    sync_solved_state_(
        modules_by_name,
        list(qkeys_by_name.keys()),
        name_to_owner,
        quantizers=quantizers,
        qkeys_by_name=qkeys_by_name,
        include_weight=False,
        include_quantizer=True,
        group=group,
        device=device,
        label="ep-sync-quantizers",
    )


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
    reduce_device = (
        _comm_device(device) if backend == "nccl" else torch.device("cpu")
    )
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


def _hessian_stack_chunk_size(H: torch.Tensor) -> int:
    """How many Hessians to ``torch.stack`` at once for a batched all_reduce.

    Stacking every expert Hessian in one go (e.g. 256×2048²×4B = 4 GiB) peaks
    far above the already-resident per-expert ``H`` buffers and OOMs on 24 GB
    cards after a prior layer has fragmented the allocator. Cap the temporary
    stack; each chunk still reduces elementwise, so results match a full stack.
    """
    max_bytes = int(
        os.environ.get(
            "AUTOQUANT_HESSIAN_STACK_MAX_BYTES", str(512 * 1024 * 1024)
        )
    )
    per = max(int(H.numel()) * int(H.element_size()), 1)
    return max(1, max_bytes // per)


def merge_hessians_batched_(
    entries: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor], float]],
    *,
    device: torch.device,
    group: Any = None,
) -> List[float]:
    """Batched :func:`merge_hessian_` for many same-pass Hessians.

    Used after a MoE ``expert_batch`` forward where hundreds of expert groups
    each need an independent DP merge. Same-shaped ``H`` (and optional ``dXXT``)
    are stacked and reduced in chunked NCCL calls per shape bucket — bit-identical
    to calling :func:`merge_hessian_` per entry (elements reduce independently).

    Each entry is ``(H, dXXT|None, n_local)``; ``H`` / ``dXXT`` are updated
    in place. Returns the list of global token counts.
    """
    import torch.distributed as dist

    if not entries:
        return []
    if not (
        dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size(group) > 1
    ):
        return [float(n) for _H, _D, n in entries]
    if len(entries) == 1:
        H, dXXT, n_local = entries[0]
        return [merge_hessian_(H, dXXT, n_local, device=device, group=group)]

    backend = dist.get_backend(group)
    reduce_device = (
        _comm_device(device) if backend == "nccl" else torch.device("cpu")
    )

    buckets: Dict[
        Tuple[Tuple[int, ...], torch.dtype, bool],
        List[int],
    ] = defaultdict(list)
    for idx, (H, dXXT, _n) in enumerate(entries):
        buckets[(tuple(H.shape), H.dtype, dXXT is not None)].append(idx)

    n_totals = [0.0] * len(entries)
    for (_shape, _dtype, has_dxxt), idxs in buckets.items():
        if len(idxs) == 1:
            i = idxs[0]
            H, dXXT, n_local = entries[i]
            n_totals[i] = merge_hessian_(
                H, dXXT, n_local, device=device, group=group
            )
            continue

        chunk_size = _hessian_stack_chunk_size(entries[idxs[0]][0])
        for off in range(0, len(idxs), chunk_size):
            batch = idxs[off : off + chunk_size]
            Hs = [entries[i][0] for i in batch]
            ns = [float(entries[i][2]) for i in batch]
            n_local = torch.tensor(ns, device=reduce_device, dtype=torch.float64)
            scale = n_local.to(dtype=Hs[0].dtype).view(-1, *([1] * Hs[0].ndim))

            H_stack = torch.stack(
                [
                    H if H.device == reduce_device else H.to(reduce_device)
                    for H in Hs
                ],
                dim=0,
            )
            H_stack.mul_(scale)

            dXXT_stack = None
            if has_dxxt:
                dXXTs = [entries[i][1] for i in batch]
                dXXT_stack = torch.stack(
                    [
                        d if d.device == reduce_device else d.to(reduce_device)
                        for d in dXXTs
                    ],
                    dim=0,
                )
                dXXT_stack.mul_(
                    n_local.to(dtype=dXXT_stack.dtype).view(
                        -1, *([1] * dXXTs[0].ndim)
                    )
                )

            dist.all_reduce(n_local, op=dist.ReduceOp.SUM, group=group)
            dist.all_reduce(H_stack, op=dist.ReduceOp.SUM, group=group)
            if dXXT_stack is not None:
                dist.all_reduce(dXXT_stack, op=dist.ReduceOp.SUM, group=group)

            for bi, i in enumerate(batch):
                n_total = float(n_local[bi].item())
                n_totals[i] = n_total
                H = entries[i][0]
                chunk = H_stack[bi]
                if n_total > 0:
                    chunk = chunk / n_total
                H.copy_(chunk.to(device=H.device, dtype=H.dtype))
                if has_dxxt:
                    dXXT = entries[i][1]
                    assert dXXT is not None and dXXT_stack is not None
                    dchunk = dXXT_stack[bi]
                    if n_total > 0:
                        dchunk = dchunk / n_total
                    dXXT.copy_(dchunk.to(device=dXXT.device, dtype=dXXT.dtype))

            del H_stack, dXXT_stack, n_local, scale

    return n_totals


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

    def merge_hessians_batched_(
        self,
        entries: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor], float]],
        *,
        device: torch.device,
    ) -> List[float]:
        return merge_hessians_batched_(
            entries, device=device, group=self.group
        )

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

    def sync_solved_state_(
        self,
        modules_by_name: Mapping[str, torch.nn.Module],
        names: Sequence[str],
        name_to_owner: Mapping[str, int],
        *,
        quantizers: Dict[str, Any] | None = None,
        qkeys_by_name: Mapping[str, str] | None = None,
        include_weight: bool = True,
        include_quantizer: bool = True,
        device: torch.device | None = None,
        label: str | None = None,
    ) -> None:
        sync_solved_state_(
            modules_by_name,
            names,
            name_to_owner,
            quantizers=quantizers,
            qkeys_by_name=qkeys_by_name,
            include_weight=include_weight,
            include_quantizer=include_quantizer,
            group=self.group,
            device=device,
            label=label,
        )
