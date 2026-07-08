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
from dataclasses import dataclass
from typing import Any, List, Optional

import torch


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

    n_buf = torch.tensor([float(n_local)], device=device, dtype=torch.float64)
    H.mul_(float(n_local))
    if dXXT is not None:
        dXXT.mul_(float(n_local))
    dist.all_reduce(n_buf, op=dist.ReduceOp.SUM, group=group)
    dist.all_reduce(H, op=dist.ReduceOp.SUM, group=group)
    if dXXT is not None:
        dist.all_reduce(dXXT, op=dist.ReduceOp.SUM, group=group)
    n_total = float(n_buf.item())
    # A routed MoE expert can receive zero tokens across all ranks; leave H at the
    # summed value (all-zero) so downstream dead-column handling makes it a no-op,
    # matching the single-GPU path instead of raising.
    if n_total > 0:
        H.div_(n_total)
        if dXXT is not None:
            dXXT.div_(n_total)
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
