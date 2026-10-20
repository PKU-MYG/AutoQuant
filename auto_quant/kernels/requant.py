# ReQuant: discrete coordinate descent on integer weight grids (PTQ-agnostic).
# Exports:
#   * ``ReQuantConfig`` / ``requant_from_config`` — packaged core
#   * ``requant`` — same math, flat hyperparameters
#   * ``GPTQReQuant`` / ``FPInputsCache`` — GPTAQ/GPTQ Phase-1 + Phase-2
#   * ``requant_layer`` — block-wise H + ``requant`` after AWQ/RTN
#   * intra-rank multi-expert parallel solve via shape-batched coordinate descent
#     (same-shaped linears stacked on a batch dim; column loop unchanged)

import copy
import functools
import logging
import math
import os
import pprint
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from auto_quant.utils import distributed
from auto_quant.kernels.hessian import (
    cholesky_inverse_hessian,
    gptaq_build_correction_P,
    hessian_block_on_dev,
    hessian_storage_device,
    hessian_workspace_on_cpu,
)
from auto_quant.kernels.quant_primitives import asym_dequant, sym_dequant

logger = logging.getLogger("auto_quant")


#  FPInputsCache: store full-precision sub-layer inputs for dXXT

class FPInputsCache:
    def __init__(self, sequential, device=None, names: Optional[Sequence[str]] = None):
        self.names = (
            list(names)
            if names is not None
            else [name for group in sequential for name in group]
        )
        self.fp_cache = {n: [] for n in self.names}
        self.handles = []
        # Default CPU: unfused MoE has hundreds of linears; GPU cache can OOM.
        # Override via ``acts_device`` (driver passes ``plan.inps_device``).
        self.device = torch.device("cpu") if device is None else torch.device(device)

    def _cache(self, _m, inp, _out, name):
        # Bit-exact with ReQuant/requant.py: native-dtype Linear input, then .t().
        # float() happens in add_batch, not here.
        x = inp[0].detach().to(self.device)
        if x.dim() == 3:
            x = x.reshape(-1, x.shape[-1])
        self.fp_cache[name].append(x.t())

    def add_hook(self, full):
        for name in self.names:
            mod = full.get(name, full.get(name + ".module", None))
            if mod is None:
                continue
            from auto_quant.algorithms.quantization.act import unwrap_weight_module

            weight_mod = unwrap_weight_module(mod)
            if weight_mod is None:
                continue
            self.handles.append(
                weight_mod.register_forward_hook(
                    functools.partial(self._cache, name=name)
                )
            )

    def clear_hook(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def clear_cache(self):
        for name in self.names:
            self.fp_cache[name].clear()


#  Core: vectorised per-row coordinate descent (PTQ-agnostic)

@dataclass
class ReQuantConfig:
    """Hyperparameters for :func:`requant_from_config`.

    ``min_gain_eps`` is the raw relative-gain coefficient. A move is accepted
    when its predicted improvement beats this fraction of the row's current
    average quadratic loss contribution.
    """

    num_sweeps: int
    num_candidates: int = 2
    beta: float = 0.3
    lambda_anchor: float = 0.0
    min_gain_eps: float = 0.0
    early_stop_consecutive_cols: int = 0
    quiet: bool = False
    """Suppress per-sweep INFO logs (used by shape-batched / bulk solves)."""


def resolve_requant_intra_parallel(pref: Any, n_jobs: int) -> int:
    """Deprecated alias: ReQuant auto = all same-shape jobs on this rank."""
    return distributed.resolve_solve_intra_parallel(pref, n_jobs, cap=None)


def _requant_stack_bytes_per_job(job: "_RequantJob") -> int:
    """Approximate peak bytes contributed by one linear in a shape-batch stack."""
    H = job.H_orig
    rows, cols = job.Q_w.shape
    es = max(int(H.element_size()), 4)
    # Stacked: W, Q, W_int, Scale, Zero, H; workspace G ≈ Q; optional dXXT.
    per = int(H.numel()) * es + 6 * rows * cols * es
    if job.dXXT is not None:
        per += int(job.dXXT.numel()) * es
    return max(per, 1)


def resolve_requant_shape_batch_size(
    workers: Any,
    group_jobs: Sequence["_RequantJob"],
    *,
    max_bytes: Optional[int] = None,
) -> int:
    """Solve width for one same-shape ReQuant chunk, capped by stack VRAM budget.

    ``workers`` follows :func:`distributed.resolve_solve_intra_parallel` (``auto``
    means all jobs on this rank). Independently, the temporary ``[B,…]`` stacks
    in :func:`requant_from_config_batched` are limited by
    ``AUTOQUANT_REQUANT_STACK_MAX_BYTES`` (fallback:
    ``AUTOQUANT_HESSIAN_STACK_MAX_BYTES``, default 512 MiB) so uncapped ``auto``
    cannot OOM on wide MoE ranks. Chunking does not change per-linear math.
    """
    n = len(group_jobs)
    if n <= 0:
        return 1
    resolved = distributed.resolve_solve_intra_parallel(workers, n, cap=None)
    if resolved <= 1:
        return 1
    if max_bytes is None:
        max_bytes = int(
            os.environ.get(
                "AUTOQUANT_REQUANT_STACK_MAX_BYTES",
                os.environ.get(
                    "AUTOQUANT_HESSIAN_STACK_MAX_BYTES",
                    str(512 * 1024 * 1024),
                ),
            )
        )
    per = _requant_stack_bytes_per_job(group_jobs[0])
    mem_cap = max(1, int(max_bytes) // per)
    return min(resolved, mem_cap)


@dataclass
class _RequantJob:
    """One owned linear's ReQuant solve (inputs are private copies)."""

    name: str
    mod: nn.Module
    W_orig: torch.Tensor
    Q_w: torch.Tensor
    W_int: torch.Tensor
    scale: torch.Tensor
    zero: torch.Tensor
    H_orig: torch.Tensor
    dXXT: Optional[torch.Tensor]
    min_int: int
    max_int: int
    cfg: ReQuantConfig
    weight_dtype: torch.dtype
    invperm: Optional[torch.Tensor] = None


def _materialize_job_tensors(job: _RequantJob, device: torch.device) -> None:
    """Move parked CPU job tensors onto ``device`` before the solve."""
    device = torch.device(device)
    for attr in ("W_orig", "Q_w", "W_int", "scale", "zero", "H_orig", "dXXT"):
        tensor = getattr(job, attr, None)
        if tensor is not None and torch.is_tensor(tensor) and tensor.device != device:
            setattr(job, attr, tensor.to(device=device, non_blocking=device.type == "cuda"))


def _run_requant_job(
    job: _RequantJob, *, device: Optional[torch.device] = None
) -> Tuple[str, int]:
    if device is not None:
        _materialize_job_tensors(job, device)
    elif job.mod.weight is not None:
        _materialize_job_tensors(job, job.mod.weight.device)
    Q_new, _, n_upd = requant_from_config(
        job.W_orig,
        job.Q_w,
        job.W_int,
        job.scale,
        job.zero,
        job.H_orig,
        job.dXXT,
        job.min_int,
        job.max_int,
        job.cfg,
    )
    if job.invperm is not None:
        Q_new = Q_new[:, job.invperm]
    job.mod.weight.data = Q_new.to(job.weight_dtype)
    return job.name, int(n_upd)


def _job_batch_key(job: _RequantJob) -> tuple:
    """Group key for shape-batched ReQuant (independent linears, same geometry)."""
    cfg = job.cfg
    return (
        tuple(job.Q_w.shape),
        job.Q_w.dtype,
        job.Q_w.device,
        job.min_int,
        job.max_int,
        int(cfg.num_sweeps),
        int(cfg.num_candidates),
        float(cfg.beta),
        float(cfg.lambda_anchor),
        float(cfg.min_gain_eps),
        int(cfg.early_stop_consecutive_cols),
        job.dXXT is not None,
    )


def _run_requant_jobs_batched(
    jobs: Sequence[_RequantJob], *, device: Optional[torch.device] = None
) -> List[Tuple[str, int]]:
    """Solve same-shape jobs with a batch dimension (algorithmically serial-equivalent)."""
    if not jobs:
        return []
    if device is None and jobs[0].mod.weight is not None:
        device = jobs[0].mod.weight.device
    if device is not None:
        for job in jobs:
            _materialize_job_tensors(job, device)
    if len(jobs) == 1:
        return [_run_requant_job(jobs[0])]

    cfg = jobs[0].cfg
    # Early-stop / act-order invperm are per-linear; keep serial for bit-exactness.
    if int(cfg.early_stop_consecutive_cols) > 0 or any(
        job.invperm is not None for job in jobs
    ):
        return [_run_requant_job(job) for job in jobs]

    W_orig = torch.stack([j.W_orig for j in jobs], dim=0)
    Q = torch.stack([j.Q_w for j in jobs], dim=0)
    W_int = torch.stack([j.W_int for j in jobs], dim=0)
    Scale = torch.stack([j.scale for j in jobs], dim=0)
    W_zero = torch.stack([j.zero for j in jobs], dim=0)
    H_orig = torch.stack([j.H_orig for j in jobs], dim=0)
    if jobs[0].dXXT is not None:
        dXXT = torch.stack([j.dXXT for j in jobs], dim=0)
    else:
        dXXT = None

    Q_new, _, n_upds = requant_from_config_batched(
        W_orig,
        Q,
        W_int,
        Scale,
        W_zero,
        H_orig,
        dXXT,
        jobs[0].min_int,
        jobs[0].max_int,
        cfg,
    )
    out: List[Tuple[str, int]] = []
    for b, job in enumerate(jobs):
        qb = Q_new[b]
        if job.invperm is not None:
            qb = qb[:, job.invperm]
        job.mod.weight.data = qb.to(job.weight_dtype)
        out.append((job.name, int(n_upds[b])))
    return out


def _execute_requant_jobs(
    jobs: Sequence[_RequantJob],
    *,
    workers: Any,
    device: torch.device,
) -> List[Tuple[str, int]]:
    """Run owned ReQuant jobs serially or shape-batched on a batch dimension.

    ``workers`` is the raw ``solve_intra_parallel`` preference (int / ``auto`` /
    ``0`` / …). Same-shaped linears are stacked as ``[B, out, in]`` and share
    one column-wise coordinate-descent loop. For ``auto``/``0``, ``B`` prefers
    all same-shaped jobs on this rank, then is capped by the ReQuant stack
    VRAM budget (see :func:`resolve_requant_shape_batch_size`). Chunked solves
    stay equivalent to solving each linear alone.
    """
    if not jobs:
        return []
    device = torch.device(device)
    # Probe with total job count only to decide serial vs batched.
    probe = distributed.resolve_solve_intra_parallel(workers, len(jobs), cap=None)
    if probe <= 1 or len(jobs) <= 1:
        return [_run_requant_job(job, device=device) for job in jobs]

    # Materialize before grouping so batch keys see the compute device.
    for job in jobs:
        _materialize_job_tensors(job, device)

    groups: Dict[tuple, List[Tuple[int, _RequantJob]]] = defaultdict(list)
    for idx, job in enumerate(jobs):
        groups[_job_batch_key(job)].append((idx, job))

    results: List[Tuple[str, int]] = [("", 0)] * len(jobs)
    for key, items in groups.items():
        idxs = [i for i, _ in items]
        group_jobs = [j for _, j in items]
        shape = key[0]
        batch_size = resolve_requant_shape_batch_size(workers, group_jobs)
        logger.debug(
            "requant_layer shape-batched: %d jobs shape=%s on %s (batch_size=%d)",
            len(group_jobs),
            shape,
            device,
            batch_size,
        )
        for start in range(0, len(group_jobs), batch_size):
            chunk_jobs = group_jobs[start : start + batch_size]
            chunk_idxs = idxs[start : start + batch_size]
            for local_i, (name, n_upd) in enumerate(
                _run_requant_jobs_batched(chunk_jobs, device=device)
            ):
                results[chunk_idxs[local_i]] = (name, n_upd)

    return results


def requant_from_config(
    W_orig: torch.Tensor,
    Q: torch.Tensor,
    W_int: torch.Tensor,
    Scale: torch.Tensor,
    W_zero: torch.Tensor,
    H_orig: torch.Tensor,
    dXXT: Optional[torch.Tensor],
    min_int: int,
    max_int: int,
    cfg: ReQuantConfig,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Coordinate descent on integer weight grid; use from any PTQ path.

    Preconditions (caller supplies):
      * ``Q`` / ``W_int`` / ``Scale`` / ``W_zero`` per-channel grid consistent
        with your quantizer; ``H_orig`` undamped Hessian in the same column
        basis as ``Q``.
      * ``dXXT`` is the GPTAQ-side cross term ``(X_fp - X_q) @ X_q.T``.
        This is ``-B`` if the paper defines ``B = (X_q - X_fp) @ X_q.T``.
        Pass ``None`` only when the caller deliberately wants pure weight MSE.
    """
    if cfg.num_sweeps <= 0 or cfg.num_candidates <= 0:
        return Q, W_int, 0

    _, d = Q.shape
    dev, rdtype = Q.device, Q.dtype
    if H_orig.device != dev or H_orig.dtype != rdtype:
        H_orig = H_orig.to(device=dev, dtype=rdtype)
    if dXXT is not None and (dXXT.device != dev or dXXT.dtype != rdtype):
        dXXT = dXXT.to(device=dev, dtype=rdtype)
    if W_orig.device != dev or W_orig.dtype != rdtype:
        W_orig = W_orig.to(device=dev, dtype=rdtype)
    beta = float(cfg.beta)

    E = W_orig - Q
    G = E @ H_orig
    L_row = (G * E).sum(dim=1)
    if dXXT is not None and beta != 0.0:
        # dXXT stores (X_fp - X_q) @ X_q.T, so this adds the -wB term from
        # the paper's gradient when B = (X_q - X_fp) @ X_q.T.
        WB = W_orig @ dXXT
        G.add_(beta * WB)
        # L_row tracks the same effective objective as delta_L:
        #   L_eff = e^T H e + 2*beta * (e . W_orig@dXXT).sum(dim=1) + const(w)
        # so that L_row += best_gain stays exact in GPTAQ mode.
        L_row.add_(2.0 * beta * (E * WB).sum(dim=1))
        del WB
    L_row.clamp_min_(1e-12)

    H_diag = H_orig.diagonal()
    ks_list = [k for k in range(-cfg.num_candidates, cfg.num_candidates + 1) if k != 0]
    if not ks_list:
        return Q, W_int, 0
    ks = torch.tensor(ks_list, device=dev, dtype=rdtype).view(-1, 1)
    pos_inf = torch.tensor(float("inf"), device=dev, dtype=rdtype)
    min_gain_eps = torch.tensor(float(cfg.min_gain_eps), device=dev, dtype=rdtype)

    lam = float(cfg.lambda_anchor)
    Q_anchor = Q.clone() if lam > 0 else None
    total_improved = 0
    early_stop_cols = int(cfg.early_stop_consecutive_cols)

    for sweep in range(cfg.num_sweeps):
        # Keep the update count on-device when early stopping is disabled. The
        # previous per-column ``.item()`` forced a CUDA synchronization for every
        # column even though the count is only needed for end-of-sweep logging.
        sweep_improved = (
            0
            if early_stop_cols > 0
            else torch.zeros((), dtype=torch.int64, device=dev)
        )
        streak = 0
        for j in range(d):
            s_j = Scale[:, j]
            g_j = G[:, j]
            h_jj = H_diag[j]

            if lam > 0 and Q_anchor is not None:
                g_eff = g_j - lam * (Q[:, j] - Q_anchor[:, j])
                h_eff = h_jj + lam
            else:
                g_eff = g_j
                h_eff = h_jj

            dq = ks * s_j.unsqueeze(0)
            delta_L = -2.0 * dq * g_eff.unsqueeze(0) + (dq * dq) * h_eff
            z_new = W_int[:, j].unsqueeze(0) + ks
            delta_L = torch.where(
                (z_new >= min_int) & (z_new <= max_int), delta_L, pos_inf
            )

            best_gain, best_idx = delta_L.min(dim=0)
            eps_row = min_gain_eps * (L_row / d)
            improve = best_gain < -eps_row
            n_updates = improve.sum()
            if early_stop_cols > 0:
                n = int(n_updates.item())
                if n == 0:
                    streak += 1
                    if early_stop_cols <= streak:
                        total_improved += sweep_improved
                        logging.debug("  requant early stop at col-streak=%d", streak)
                        return Q, W_int, total_improved
                    continue
                sweep_improved += n
            else:
                sweep_improved += n_updates
                # Zero-accept columns are a pure no-op for W_int/Q/G; skip the
                # rank-1 ``G`` update (dominant cost for large ``d``).
                if not bool(improve.any().item()):
                    continue

            int_step = ks[best_idx, 0].to(W_int.dtype) * improve.to(W_int.dtype)
            W_int[:, j] += int_step
            Q[:, j] = (
                W_int[:, j].to(s_j.dtype) - W_zero[:, j].to(s_j.dtype)
            ) * s_j
            G.sub_(torch.outer(int_step.to(s_j.dtype) * s_j, H_orig[j, :]))
            accepted_gain = torch.where(
                improve, best_gain, torch.zeros_like(best_gain)
            )
            L_row.add_(accepted_gain).clamp_min_(1e-12)
            streak = 0

        if torch.is_tensor(sweep_improved):
            sweep_improved = int(sweep_improved.item())
        total_improved += sweep_improved
        if not cfg.quiet:
            logging.debug(
                "  requant sweep %d/%d: %d updates",
                sweep + 1, cfg.num_sweeps, sweep_improved,
            )
        if sweep_improved == 0:
            break

    return Q, W_int, total_improved


def requant_from_config_batched(
    W_orig: torch.Tensor,
    Q: torch.Tensor,
    W_int: torch.Tensor,
    Scale: torch.Tensor,
    W_zero: torch.Tensor,
    H_orig: torch.Tensor,
    dXXT: Optional[torch.Tensor],
    min_int: int,
    max_int: int,
    cfg: ReQuantConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch-dim ReQuant for independent same-shaped linears.

    Tensors are shaped ``[B, out_features, in_features]`` (``H`` / ``dXXT`` are
    ``[B, in, in]``). Column-wise coordinate descent matches
    :func:`requant_from_config` applied to each batch element separately: the
    batch dimension has no cross-linear coupling through ``H``.

    Returns ``(Q, W_int, n_updates)`` where ``n_updates`` is ``int64[B]``.
    """
    if W_orig.dim() != 3:
        raise ValueError(
            f"requant_from_config_batched expects [B,n,d] tensors, got {tuple(W_orig.shape)}"
        )
    if cfg.num_sweeps <= 0 or cfg.num_candidates <= 0:
        B = W_orig.shape[0]
        return Q, W_int, torch.zeros(B, dtype=torch.int64, device=Q.device)
    if int(cfg.early_stop_consecutive_cols) > 0:
        raise ValueError(
            "requant_from_config_batched does not support early_stop_consecutive_cols; "
            "use per-linear requant_from_config instead."
        )

    B, n, d = Q.shape
    dev, rdtype = Q.device, Q.dtype
    if H_orig.device != dev or H_orig.dtype != rdtype:
        H_orig = H_orig.to(device=dev, dtype=rdtype)
    if dXXT is not None and (dXXT.device != dev or dXXT.dtype != rdtype):
        dXXT = dXXT.to(device=dev, dtype=rdtype)
    if W_orig.device != dev or W_orig.dtype != rdtype:
        W_orig = W_orig.to(device=dev, dtype=rdtype)
    beta = float(cfg.beta)

    E = W_orig - Q
    # Match serial ``E @ H`` per batch item (batched bmm can differ in fp roundoff
    # enough to flip accept/reject on rare columns).
    G = torch.stack([E[b] @ H_orig[b] for b in range(B)], dim=0)
    L_row = (G * E).sum(dim=2)
    if dXXT is not None and beta != 0.0:
        WB = torch.stack([W_orig[b] @ dXXT[b] for b in range(B)], dim=0)
        G.add_(beta * WB)
        L_row.add_(2.0 * beta * (E * WB).sum(dim=2))
        del WB
    L_row.clamp_min_(1e-12)

    H_diag = H_orig.diagonal(dim1=-2, dim2=-1)  # [B, d]
    ks_list = [k for k in range(-cfg.num_candidates, cfg.num_candidates + 1) if k != 0]
    if not ks_list:
        return Q, W_int, torch.zeros(B, dtype=torch.int64, device=dev)
    K = len(ks_list)
    ks = torch.tensor(ks_list, device=dev, dtype=rdtype).view(K, 1, 1)
    # Hoist once; indexing ``ks_vals[best_idx]`` matches serial ``ks[best_idx, 0]``.
    ks_vals = torch.tensor(ks_list, device=dev, dtype=rdtype)
    pos_inf = torch.tensor(float("inf"), device=dev, dtype=rdtype)
    min_gain_eps = torch.tensor(float(cfg.min_gain_eps), device=dev, dtype=rdtype)

    lam = float(cfg.lambda_anchor)
    Q_anchor = Q.clone() if lam > 0 else None
    total_improved = torch.zeros(B, dtype=torch.int64, device=dev)

    for sweep in range(cfg.num_sweeps):
        sweep_improved = torch.zeros(B, dtype=torch.int64, device=dev)
        for j in range(d):
            s_j = Scale[:, :, j]  # [B, n]
            g_j = G[:, :, j]
            h_jj = H_diag[:, j]  # [B]

            if lam > 0 and Q_anchor is not None:
                g_eff = g_j - lam * (Q[:, :, j] - Q_anchor[:, :, j])
                h_eff = h_jj.unsqueeze(1) + lam
            else:
                g_eff = g_j
                h_eff = h_jj.unsqueeze(1)

            dq = ks * s_j.unsqueeze(0)  # [K, B, n]
            delta_L = -2.0 * dq * g_eff.unsqueeze(0) + (dq * dq) * h_eff.unsqueeze(0)
            z_new = W_int[:, :, j].unsqueeze(0) + ks
            delta_L = torch.where(
                (z_new >= min_int) & (z_new <= max_int), delta_L, pos_inf
            )

            best_gain, best_idx = delta_L.min(dim=0)  # [B, n]
            eps_row = min_gain_eps * (L_row / d)
            improve = best_gain < -eps_row
            sweep_improved += improve.sum(dim=1).to(torch.int64)
            # No accepted update in this column across the whole batch → skip
            # the masked rank-1 ``G`` write (still bit-exact: int_step would be 0).
            if not bool(improve.any().item()):
                continue

            int_step = ks_vals[best_idx].to(W_int.dtype) * improve.to(W_int.dtype)
            W_int[:, :, j] += int_step
            Q[:, :, j] = (
                W_int[:, :, j].to(s_j.dtype) - W_zero[:, :, j].to(s_j.dtype)
            ) * s_j
            # G[b] -= outer(dq_b, H[b,j,:]) — broadcast form of torch.outer
            dq_rows = int_step.to(s_j.dtype) * s_j  # [B, n]
            G.sub_(dq_rows.unsqueeze(-1) * H_orig[:, j, :].unsqueeze(1))
            accepted_gain = torch.where(
                improve, best_gain, torch.zeros_like(best_gain)
            )
            L_row.add_(accepted_gain).clamp_min_(1e-12)

        total_improved += sweep_improved
        n_sweep = int(sweep_improved.sum().item())
        if not cfg.quiet:
            logger.debug(
                "  requant batched sweep %d/%d: %d updates across %d linears",
                sweep + 1,
                cfg.num_sweeps,
                n_sweep,
                B,
            )
        if n_sweep == 0:
            break

    return Q, W_int, total_improved


def requant(
    W_orig: torch.Tensor,
    Q: torch.Tensor,
    W_int: torch.Tensor,
    Scale: torch.Tensor,
    W_zero: torch.Tensor,
    H_orig: torch.Tensor,
    dXXT: Optional[torch.Tensor],
    beta: float,
    min_int: int,
    max_int: int,
    num_candidates: int,
    num_sweeps: int,
    lambda_anchor: float = 0.0,
    min_gain_eps: float = 0.0,
    early_stop_consecutive_cols: int = 0,
):
    """Same as :func:`requant_from_config` with flat hyperparameters."""
    cfg = ReQuantConfig(
        num_sweeps=num_sweeps,
        num_candidates=num_candidates,
        beta=beta,
        lambda_anchor=lambda_anchor,
        min_gain_eps=min_gain_eps,
        early_stop_consecutive_cols=early_stop_consecutive_cols,
    )
    return requant_from_config(
        W_orig, Q, W_int, Scale, W_zero, H_orig, dXXT, min_int, max_int, cfg,
    )


#  GPTQ Phase-1 shape-batched (multi-expert, same geometry)

def gptq_phase1_supports_shape_batch(
    wrapper: "GPTQReQuant",
    *,
    groupsize: int = -1,
    actorder: bool = False,
    static_groups: bool = False,
) -> bool:
    """Whether ``wrapper`` can join a ``[B, out, in]`` Phase-1 batch.

    Requires per-channel ``groupsize=-1``, no act-order, and no GPTAQ Phase-1
    ``P`` correction (routed MoE experts already disable ``dXXT`` / Phase-1 P).
    """
    if not isinstance(wrapper, GPTQReQuant):
        return False
    if groupsize != -1 or actorder or static_groups:
        return False
    if getattr(wrapper, "use_phase1_dxxt", False):
        return False
    if wrapper.H is None:
        return False
    return True


@torch.no_grad()
def gptq_phase1_shape_batched(
    items: Sequence[Tuple[str, "GPTQReQuant"]],
    *,
    blocksize: int = 128,
    percdamp: float = 0.01,
    groupsize: int = -1,
    actorder: bool = False,
    static_groups: bool = False,
    defer_requant: bool = True,
    requant_sweeps: int = 0,
    requant_candidates: int = 2,
    requant_anchor_lambda: float = 0.0,
    requant_beta: float = 0.3,
    requant_min_gain_eps: float = 0.2,
    requant_early_stop_consecutive_cols: int = 0,
    device: Optional[torch.device] = None,
) -> None:
    """GPTQ Phase-1 for independent same-shaped linears on a batch dim.

    Stacks ``W`` / ``Hinv`` as ``[B, out, in]`` / ``[B, in, in]`` and runs the
    column-wise GPTQ update with broadcast outer products — same structure as
    :func:`requant_from_config_batched`. Each batch item matches serial
    :meth:`GPTQReQuant.fasterquant` for ``groupsize=-1``, ``actorder=False``,
    and ``use_phase1_dxxt=False`` (Cholesky/damp still per-item for bit-exact
    retry behaviour).
    """
    if not items:
        return
    if groupsize != -1 or actorder or static_groups:
        raise ValueError(
            "gptq_phase1_shape_batched requires groupsize=-1, actorder=0, "
            "static_groups=0"
        )
    for name, wr in items:
        if not gptq_phase1_supports_shape_batch(
            wr, groupsize=groupsize, actorder=actorder, static_groups=static_groups
        ):
            raise ValueError(f"linear {name!r} cannot join GPTQ Phase-1 shape batch")

    B = len(items)
    wr0 = items[0][1]
    rows, cols = wr0.rows, wr0.columns
    dev = torch.device(device) if device is not None else wr0.dev
    need_requant = int(requant_sweeps) > 0
    defer_requant = bool(defer_requant and need_requant)

    W_list: List[torch.Tensor] = []
    H_list: List[torch.Tensor] = []
    for name, wr in items:
        W = wr.layer.weight.data.to(device=dev, dtype=torch.float32).clone()
        if not wr.quantizer.ready():
            wr.quantizer.find_params(W)
        H = wr.H
        if H.device != dev or H.dtype != torch.float32:
            H = H.to(device=dev, dtype=torch.float32)
        else:
            H = H.clone()
        wr.H = None
        if wr.dXXT is not None:
            wr.dXXT = None
        if (H == 0).all():
            H = torch.eye(cols, device=dev, dtype=torch.float32)
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        if W.shape != (rows, cols):
            raise ValueError(
                f"shape mismatch in Phase-1 batch: {name} has {tuple(W.shape)}, "
                f"expected {(rows, cols)}"
            )
        W_list.append(W)
        H_list.append(H)

    W = torch.stack(W_list, dim=0)  # [B, n, d]
    H_stack = torch.stack(H_list, dim=0)  # [B, d, d]
    del W_list, H_list

    H_undamped = H_stack.clone() if need_requant else None
    W_orig = W.clone() if need_requant else None

    # Per-item damp + Cholesky so retry behaviour matches serial fasterquant.
    Hinv_list: List[torch.Tensor] = []
    for b in range(B):
        Hb = H_stack[b].clone()
        damp_percent = float(percdamp)
        Hinv_b = None
        while 1 > damp_percent > 0:
            try:
                damp = damp_percent * torch.mean(torch.diag(Hb))
                diag = torch.arange(cols, device=Hb.device)
                Hb[diag, diag] += damp
                Hinv_b = cholesky_inverse_hessian(Hb, dev=dev)
                break
            except torch._C._LinAlgError:
                logging.warning("damp_percent=%.5f too low; +0.0015", damp_percent)
                damp_percent += 0.0015
                Hb = H_stack[b].clone()
        if Hinv_b is None or not (0 < damp_percent < 1):
            raise ValueError(f"damp_percent must be in (0,1); got {damp_percent}")
        Hinv_list.append(Hinv_b)
    del H_stack
    Hinv = torch.stack(Hinv_list, dim=0)  # [B, d, d]
    del Hinv_list

    Q = torch.zeros_like(W)
    # Stack per-channel scales once so the column loop stays on-GPU (no Python
    # per-expert quantizer.quantize). Matches STEQuantize / fake_quantize.
    scale_bn = torch.stack(
        [
            wr.quantizer.scale.to(device=dev, dtype=torch.float32).reshape(rows)
            for _n, wr in items
        ],
        dim=0,
    )  # [B, n]
    zero_bn = torch.stack(
        [
            wr.quantizer.zero.to(device=dev, dtype=torch.float32).reshape(rows)
            for _n, wr in items
        ],
        dim=0,
    )
    maxq = items[0][1].quantizer.maxq.to(device=dev, dtype=torch.float32)
    sym0 = bool(items[0][1].quantizer.sym)
    if need_requant:
        W_int = torch.zeros_like(W)
        Scale = torch.zeros_like(W)
        Zero = torch.zeros_like(W)
        maxq_i = int(maxq.item())
        if sym0:
            min_int, max_int = -(maxq_i + 1), maxq_i
        else:
            min_int, max_int = 0, maxq_i
    else:
        W_int = Scale = Zero = None
        min_int = max_int = 0

    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        count = i2 - i1
        W1 = W[:, :, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[:, i1:i2, i1:i2].to(device=dev)
        if need_requant:
            W_int1 = torch.zeros_like(W1)
            Scale1 = torch.zeros_like(W1)
            Zero1 = torch.zeros_like(W1)

        for i in range(count):
            w = W1[:, :, i]  # [B, n]
            d_diag = Hinv1[:, i, i]  # [B]

            if sym0:
                qint = torch.clamp(torch.round(w / scale_bn), -(maxq + 1), maxq)
                q = sym_dequant(qint, scale_bn)
            else:
                qint = torch.clamp(torch.round(w / scale_bn) + zero_bn, 0, maxq)
                q = asym_dequant(qint, scale_bn, zero_bn)
            Q1[:, :, i] = q

            err1 = (w - q) / d_diag.unsqueeze(1)  # [B, n]
            # Batched outer: W1[:,:,i:] -= err1[:, :, None] * Hinv1[:, i, i:][:, None, :]
            Hrow = Hinv1[:, i, i:]  # [B, remaining]
            W1[:, :, i:] -= err1.unsqueeze(2) * Hrow.unsqueeze(1)
            Err1[:, :, i] = err1

            if need_requant:
                W_int1[:, :, i] = qint
                Scale1[:, :, i] = scale_bn
                Zero1[:, :, i] = zero_bn

        Q[:, :, i1:i2] = Q1
        tail = torch.bmm(Err1, Hinv[:, i1:i2, i2:].to(device=dev))
        W[:, :, i2:] -= tail
        if need_requant:
            W_int[:, :, i1:i2] = W_int1
            Scale[:, :, i1:i2] = Scale1
            Zero[:, :, i1:i2] = Zero1

    if need_requant:
        rq_cfg = ReQuantConfig(
            num_sweeps=requant_sweeps,
            num_candidates=requant_candidates,
            beta=requant_beta,
            lambda_anchor=requant_anchor_lambda,
            min_gain_eps=requant_min_gain_eps,
            early_stop_consecutive_cols=requant_early_stop_consecutive_cols,
        )
        for b, (name, wr) in enumerate(items):
            assert H_undamped is not None and W_orig is not None
            assert W_int is not None and Scale is not None and Zero is not None
            H_orig = H_undamped[b].detach().to("cpu").contiguous()
            if defer_requant:
                wr._pending_requant = _RequantJob(
                    name=name or "linear",
                    mod=wr.layer,
                    W_orig=W_orig[b].detach().to("cpu").contiguous(),
                    Q_w=Q[b].detach().to("cpu").contiguous(),
                    W_int=W_int[b].detach().to("cpu").contiguous(),
                    scale=Scale[b].detach().to("cpu").contiguous(),
                    zero=Zero[b].detach().to("cpu").contiguous(),
                    H_orig=H_orig,
                    dXXT=None,
                    min_int=min_int,
                    max_int=max_int,
                    cfg=rq_cfg,
                    weight_dtype=wr.layer.weight.data.dtype,
                    invperm=None,
                )
                wr.layer.weight.data = Q[b].to(wr.layer.weight.data.dtype)
            else:
                Q_b, _, n_improved = requant_from_config(
                    W_orig[b],
                    Q[b],
                    W_int[b],
                    Scale[b],
                    Zero[b],
                    H_orig.to(dev),
                    None,
                    min_int,
                    max_int,
                    rq_cfg,
                )
                logging.debug(
                    "Phase-2 requant (batched-P1 inline) %s: %d updates",
                    name,
                    n_improved,
                )
                wr.layer.weight.data = Q_b.to(wr.layer.weight.data.dtype)
    else:
        for b, (_name, wr) in enumerate(items):
            wr.layer.weight.data = Q[b].to(wr.layer.weight.data.dtype)

    for _name, wr in items:
        if torch.any(torch.isnan(wr.layer.weight.data)):
            raise ValueError(f"NaN in weights after batched GPTQ Phase-1 ({_name})")


def _execute_gptq_phase1_shape_batched(
    items: Sequence[Tuple[str, "GPTQReQuant"]],
    *,
    config,
    defer_requant: bool,
    workers: Any,
    device: torch.device,
) -> bool:
    """Group owned GPTQReQuant linears by shape and run Phase-1 batched.

    Returns ``False`` when the set cannot be shape-batched (caller should fall
    back to ThreadPool / serial). ``workers`` is the raw ``solve_intra_parallel``
    preference; ``0``/``auto`` = all same-shaped jobs on this rank.
    """
    if not items:
        return True
    groupsize = int(getattr(config, "group_size", -1))
    actorder = bool(getattr(config, "act_order", False))
    static_groups = bool(getattr(config, "static_groups", False))
    for name, wr in items:
        if not gptq_phase1_supports_shape_batch(
            wr,
            groupsize=groupsize,
            actorder=actorder,
            static_groups=static_groups,
        ):
            return False

    probe = distributed.resolve_solve_intra_parallel(
        workers, len(items), cap=None
    )
    if probe <= 1:
        return False

    groups: Dict[Tuple[int, int], list] = defaultdict(list)
    for name, wr in items:
        groups[(wr.rows, wr.columns)].append((name, wr))

    rq = getattr(config, "requant", None)
    common = dict(
        blocksize=getattr(config, "block_size", 128),
        percdamp=getattr(config, "damp_percent", 0.01),
        groupsize=groupsize,
        actorder=actorder,
        static_groups=static_groups,
        defer_requant=defer_requant,
        requant_sweeps=getattr(rq, "num_sweeps", 0) if rq is not None else 0,
        requant_candidates=getattr(rq, "num_candidates", 2) if rq is not None else 2,
        requant_anchor_lambda=getattr(rq, "lambda_anchor", 0.0) if rq is not None else 0.0,
        requant_beta=getattr(rq, "beta", 0.3) if rq is not None else 0.3,
        requant_min_gain_eps=getattr(rq, "min_gain_eps", 0.2) if rq is not None else 0.2,
        requant_early_stop_consecutive_cols=(
            getattr(rq, "early_stop_consecutive_cols", 0) if rq is not None else 0
        ),
        device=device,
    )

    for (rows, cols), group_items in groups.items():
        batch_size = distributed.resolve_solve_intra_parallel(
            workers, len(group_items), cap=None
        )
        logger.info(
            "gptq Phase-1 shape-batched: %d linears shape=(%d, %d) on %s "
            "(batch_size=%d)",
            len(group_items),
            rows,
            cols,
            device,
            batch_size,
        )
        for start in range(0, len(group_items), batch_size):
            chunk = group_items[start : start + batch_size]
            gptq_phase1_shape_batched(chunk, **common)
    return True


#  GPTQReQuant: Phase-1 quantisation + Phase-2 ``requant_from_config``

class GPTQReQuant:
    """Phase-1 quantiser + optional Phase-2 coordinate descent (``requant``).

    ``use_dxxt`` controls whether ``dXXT=(FP_X-Q_X)*X_q^T`` is accumulated for
    Phase-2 ReQuant. ``use_phase1_dxxt`` controls whether GPTAQ's Phase-1
    ``P = alpha*(dXXT*Hinv^T).triu(1)*Hinv`` correction is applied.

    Phase-2 uses :func:`requant_from_config`; when ``dXXT=None`` the beta-scaled
    cross term is skipped.
    """

    def __init__(
        self,
        layer,
        use_dxxt: bool = True,
        use_phase1_dxxt: Optional[bool] = None,
    ):
        self.layer = layer
        self.dev = layer.weight.device
        self.rows, self.columns = layer.weight.shape
        self.use_dxxt = use_dxxt
        self.use_phase1_dxxt = use_dxxt if use_phase1_dxxt is None else use_phase1_dxxt
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.dXXT = (
            torch.zeros((self.columns, self.columns), device=self.dev)
            if use_dxxt else None
        )
        self.nsamples = 0
        self.fp_inp = []
        self._pending_requant: Optional[_RequantJob] = None

    def add_batch(self, inp, _out):
        if inp.dim() == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0] * inp.shape[1]
        inp = inp.reshape(-1, inp.shape[-1]).t()

        factor = self.nsamples / (self.nsamples + tmp)
        self.H *= factor
        if self.use_dxxt:
            self.dXXT *= factor
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        if inp.device != self.H.device:
            inp = inp.to(self.H.device)
        self.H += inp.matmul(inp.t())

        if self.use_dxxt and self.fp_inp:
            # dXXT is intentionally (X_fp - X_q) @ X_q.T. ReQuant uses this
            # sign convention directly in G = eH + beta * W @ dXXT.
            fp_row = self.fp_inp[0].float()
            if fp_row.device != inp.device:
                fp_row = fp_row.to(inp.device)
            dX = fp_row * math.sqrt(2 / self.nsamples) - inp
            self.dXXT += dX.matmul(inp.t())
            del self.fp_inp[0]

    def fasterquant(
        self,
        blocksize=128,
        percdamp=0.01,
        groupsize=-1,
        actorder=False,
        static_groups=False,
        export_to_et=False,
        alpha=0.25,
        requant_sweeps=4,
        requant_candidates=2,
        requant_anchor_lambda=0.0,
        requant_beta=0.3,
        requant_min_gain_eps=0.2,
        requant_early_stop_consecutive_cols=0,
        defer_requant: bool = False,
        linear_name: str = "",
        **extra_kwargs,
    ):
        if extra_kwargs:
            raise TypeError(f"unexpected fasterquant kwargs: {sorted(extra_kwargs)}")

        need_requant = requant_sweeps > 0
        # Defer Phase-2 so EP can sync Phase-1 weights/quantizers first, then run
        # ReQuant outside any GPTQ thread pool (bit-exact with inline requant).
        defer_requant = bool(defer_requant and need_requant and not export_to_et)
        self._pending_requant = None
        W = self.layer.weight.data.clone().float()
        if not self.quantizer.ready():
            self.quantizer.find_params(W)

        H = self.H.clone()
        del self.H
        if (H == 0).all():
            H = torch.eye(self.columns, device=H.device, dtype=H.dtype)
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        if self.use_dxxt:
            self.dXXT[:, dead] = 0

        if static_groups:
            groups = []
            for i in range(0, self.columns, groupsize):
                q = copy.deepcopy(self.quantizer)
                q.find_params(W[:, i:(i + groupsize)])
                groups.append(q)

        invperm = None
        if actorder:
            perm = torch.argsort(torch.diag(H), descending=True)
            W = W[:, perm]
            H = H[perm][:, perm]
            if self.use_dxxt:
                self.dXXT = self.dXXT[perm][:, perm]
            invperm = torch.argsort(perm)

        # Undamped H / FP W for Phase-2 (same basis as Phase-1, before damp).
        H_undamped = H.clone() if need_requant else None
        W_orig = W.clone() if need_requant else None

        Q = torch.zeros_like(W)

        damp_percent = percdamp
        while 1 > damp_percent > 0:
            try:
                damp = damp_percent * torch.mean(torch.diag(H))
                diag = torch.arange(self.columns, device=H.device)
                H[diag, diag] += damp
                Hinv = cholesky_inverse_hessian(H, dev=self.dev)
                break
            except torch._C._LinAlgError:
                logging.warning("damp_percent=%.5f too low; +0.0015", damp_percent)
                damp_percent += 0.0015
        if not (0 < damp_percent < 1):
            raise ValueError(f"damp_percent must be in (0,1); got {damp_percent}")

        if self.use_dxxt:
            dXXT_saved = self.dXXT.clone() if need_requant else None
            if self.use_phase1_dxxt:
                dXXT = self.dXXT
                if hessian_workspace_on_cpu(self.columns, self.dev) and dXXT.is_cuda:
                    dXXT = dXXT.cpu()
                P = gptaq_build_correction_P(
                    dXXT, Hinv, alpha, dev=self.dev, cols=self.columns
                )
                del dXXT
            else:
                P = None
            del self.dXXT
        else:
            dXXT_saved = None
            P = None

        has_dXXT_correction = (
            need_requant and dXXT_saved is not None and not (dXXT_saved == 0).all()
        )

        if need_requant:
            W_int = torch.zeros_like(W)
            Scale = torch.zeros_like(W)
            Zero = torch.zeros_like(W)
            maxq_i = int(self.quantizer.maxq.item())
            if self.quantizer.sym:
                min_int, max_int = -(maxq_i + 1), maxq_i
            else:
                min_int, max_int = 0, maxq_i
        else:
            W_int = Scale = Zero = None
            min_int = max_int = 0

        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Hinv1 = hessian_block_on_dev(Hinv[i1:i2, i1:i2], self.dev)
            P1 = (
                hessian_block_on_dev(P[i1:i2, i1:i2], self.dev)
                if P is not None
                else None
            )

            if need_requant:
                W_int1 = torch.zeros_like(W1)
                Scale1 = torch.zeros_like(W1)
                Zero1 = torch.zeros_like(W1)

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if groupsize != -1:
                    if not static_groups:
                        if (i1 + i) % groupsize == 0:
                            self.quantizer.find_params(
                                W[:, (i1 + i):(i1 + i + groupsize)]
                            )
                    else:
                        idx = i1 + i
                        if actorder:
                            idx = perm[idx]
                        self.quantizer = groups[idx // groupsize]

                # Same split as ReQuant/requant.py: Phase-1 error feedback uses
                # ``quantize``; integer grid for Phase-2 comes from ``fake_quantize``.
                q = self.quantizer.quantize(w.unsqueeze(1)).flatten()
                Q1[:, i] = q

                err1 = (w - q) / d
                update = err1.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
                if P1 is not None:
                    update = update - w.unsqueeze(1) @ P1[i, i:].unsqueeze(0)
                W1[:, i:] -= update
                Err1[:, i] = err1

                if need_requant:
                    _, iw, sc = self.quantizer.fake_quantize(w.unsqueeze(1))
                    W_int1[:, i] = iw.flatten()
                    Scale1[:, i] = sc.flatten()
                    zbuf = self.quantizer.zero.to(w.device)
                    if zbuf.shape != sc.shape:
                        zbuf = zbuf.expand_as(sc)
                    Zero1[:, i] = zbuf.flatten()

            Q[:, i1:i2] = Q1
            tail = Err1 @ hessian_block_on_dev(Hinv[i1:i2, i2:], self.dev)
            if P is not None:
                tail = tail - W1 @ hessian_block_on_dev(P[i1:i2, i2:], self.dev)
            W[:, i2:] -= tail

            if need_requant:
                W_int[:, i1:i2] = W_int1
                Scale[:, i1:i2] = Scale1
                Zero[:, i1:i2] = Zero1

        del P

        if need_requant:
            # Park Phase-2 Hessians on CPU between Phase-1 sync and ReQuant.
            H_orig = H_undamped.detach().to("cpu").contiguous()
            del H_undamped
            if dXXT_saved is not None:
                dXXT_saved = dXXT_saved.detach().to("cpu").contiguous()
            dXXT_refine = dXXT_saved if has_dXXT_correction else None
            rq_cfg = ReQuantConfig(
                num_sweeps=requant_sweeps,
                num_candidates=requant_candidates,
                beta=requant_beta,
                lambda_anchor=requant_anchor_lambda,
                min_gain_eps=requant_min_gain_eps,
                early_stop_consecutive_cols=requant_early_stop_consecutive_cols,
            )
            job_invperm = invperm.detach().cpu() if actorder else None
            if defer_requant:
                # Park Phase-2 workspaces on CPU until shape-batched execute.
                self._pending_requant = _RequantJob(
                    name=linear_name or "linear",
                    mod=self.layer,
                    W_orig=W_orig.detach().to("cpu").contiguous(),
                    Q_w=Q.detach().to("cpu").contiguous(),
                    W_int=W_int.detach().to("cpu").contiguous(),
                    scale=Scale.detach().to("cpu").contiguous(),
                    zero=Zero.detach().to("cpu").contiguous(),
                    H_orig=H_orig,
                    dXXT=dXXT_refine,
                    min_int=min_int,
                    max_int=max_int,
                    cfg=rq_cfg,
                    weight_dtype=self.layer.weight.data.dtype,
                    invperm=job_invperm,
                )
                # Publish Phase-1 weights for EP sync; Phase-2 overwrites later.
                if actorder:
                    Q = Q[:, invperm]
                del W_orig, W_int, Scale, Zero, H_orig
                if dXXT_saved is not None:
                    del dXXT_saved
            else:
                eps_mean = (
                    float(requant_min_gain_eps)
                    * float(
                        (
                            torch.diag(H_orig).float().view(1, -1)
                            * (W_orig.cpu() - Q.cpu()).float().pow(2)
                        ).mean().item()
                    )
                )
                logging.debug(
                    "Phase-2 requant: mode=%s sweeps=%d cand=%d alpha=%.3f beta=%.3f "
                    "anchor=%.4g eps_raw=%.4g eps_lrow_mean=%.4g early=%d dXXT=%s",
                    "gptaq" if self.use_phase1_dxxt else "gptq",
                    requant_sweeps, requant_candidates, alpha, rq_cfg.beta,
                    requant_anchor_lambda, requant_min_gain_eps, eps_mean,
                    requant_early_stop_consecutive_cols, has_dXXT_correction,
                )
                Q, W_int, n_improved = requant_from_config(
                    W_orig, Q, W_int, Scale, Zero, H_orig, dXXT_refine,
                    min_int, max_int, rq_cfg,
                )
                logging.debug("Phase-2 requant done: %d updates", n_improved)
                if actorder:
                    Q = Q[:, invperm]
                    W_int = W_int[:, invperm]
                    Scale = Scale[:, invperm]
                    Zero = Zero[:, invperm]
                del W_orig, H_orig
                if dXXT_saved is not None:
                    del dXXT_saved
        elif actorder:
            Q = Q[:, invperm]

        if export_to_et:
            if not need_requant:
                W_int = torch.zeros_like(Q)
                Scale = torch.zeros_like(Q)
                Zero = torch.zeros_like(Q)
                for jc in range(self.columns):
                    col = Q[:, jc:jc + 1]
                    self.quantizer.find_params(col)
                    _, qi, sc = self.quantizer.fake_quantize(col)
                    W_int[:, jc] = qi.flatten()
                    Scale[:, jc] = sc.flatten()
                    zbuf = self.quantizer.zero.to(Q.device)
                    if zbuf.shape != sc.shape:
                        zbuf = zbuf.expand_as(sc)
                    Zero[:, jc] = zbuf.flatten()
            self.layer.register_buffer(
                "int_weight", W_int.reshape(self.layer.weight.shape)
            )
            self.layer.register_buffer("scale", Scale)
            if not self.quantizer.sym:
                self.layer.register_buffer(
                    "zero", Zero.reshape(self.layer.weight.shape)
                )

        self.layer.weight.data = Q.reshape(self.layer.weight.shape).to(
            self.layer.weight.data.dtype
        )
        if torch.any(torch.isnan(self.layer.weight.data)):
            pprint.pprint({
                "bits": self.quantizer.bits,
                "scale": self.quantizer.scale,
                "zero": self.quantizer.zero,
            })
            raise ValueError("NaN in weights")

    def take_pending_requant_job(self) -> Optional[_RequantJob]:
        job = self._pending_requant
        self._pending_requant = None
        return job

    def drop_solve_buffers(self) -> None:
        """Drop Hessian accumulators after merge when this rank will not solve."""
        self.H = None
        self.dXXT = None
        self._pending_requant = None
        self.fp_inp = []

    def free(self, *, empty_cache: bool = False):
        # Drop refs by default; optional empty_cache for explicit stage boundaries.
        self.drop_solve_buffers()
        if empty_cache and torch.cuda.is_available():
            torch.cuda.empty_cache()


#  requant_layer: AWQ / RTN post-processing; collect H and optional dXXT

def _recover_w_int(Q: torch.Tensor, quantizer) -> torch.Tensor:
    """sym:  W_int = round(Q/scale); asym: W_int = round(Q/scale) + zero."""
    dev = Q.device
    scale = quantizer.scale.to(dev).float()
    maxq = int(quantizer.maxq.item())
    Qf = Q.float()
    if quantizer.sym:
        return torch.clamp(torch.round(Qf / scale), -(maxq + 1), maxq)
    zero = quantizer.zero.to(dev).float()
    return torch.clamp(torch.round(Qf / scale) + zero, 0, maxq)


def _resize_batch_context(value, source_batch_size: int, batch_size: int):
    if torch.is_tensor(value):
        if value.ndim > 0 and value.shape[0] == source_batch_size:
            return value[:batch_size]
        return value
    if isinstance(value, tuple):
        return tuple(
            _resize_batch_context(item, source_batch_size, batch_size) for item in value
        )
    if isinstance(value, list):
        return [
            _resize_batch_context(item, source_batch_size, batch_size) for item in value
        ]
    return value


# Leaf roles used to wave-batch independent routed-expert groups. Must stay
# consistent with ``ModelAnalyzer.get_sequential_groups`` (mlp_in vs solo down).
_REQUANT_MLP_IN_LEAVES = frozenset({"gate_proj", "up_proj", "w1", "w3", "ff_proj"})
_REQUANT_MLP_OUT_LEAVES = frozenset({"down_proj", "w2"})


def _is_routed_expert_group(names: Sequence[str]) -> bool:
    return any(".experts." in n for n in names)


def _expert_group_role(names: Sequence[str]) -> str:
    leaves = [n.rsplit(".", 1)[-1] for n in names]
    if any(leaf in _REQUANT_MLP_IN_LEAVES for leaf in leaves):
        return "mlp_in"
    if any(leaf in _REQUANT_MLP_OUT_LEAVES for leaf in leaves):
        return "mlp_out"
    return ",".join(leaves)


def requant_sequential_waves(
    sequential_names: Sequence[Sequence[str]],
) -> List[List[List[str]]]:
    """Partition sequential groups into ReQuant-equivalent collect/requant waves.

    ReQuant's ``requant_layer`` walks ``sequential_names`` in order: collect H
    for one group, requant that group, then the next group (so ``o_proj`` /
    ``down_proj`` see earlier requantized weights). Routed MoE experts do not
    read each other's outputs, so same-role groups (all ``gate/up``, then all
    ``down``) can share one forward without changing that sequential math.
    """
    waves: List[List[List[str]]] = []
    i = 0
    n = len(sequential_names)
    while i < n:
        names = list(sequential_names[i])
        if not _is_routed_expert_group(names):
            waves.append([names])
            i += 1
            continue
        region: List[List[str]] = []
        while i < n and _is_routed_expert_group(sequential_names[i]):
            region.append(list(sequential_names[i]))
            i += 1
        role_order: List[str] = []
        by_role: Dict[str, List[List[str]]] = {}
        for group in region:
            role = _expert_group_role(group)
            if role not in by_role:
                role_order.append(role)
                by_role[role] = []
            by_role[role].append(group)
        for role in role_order:
            waves.append(by_role[role])
    return waves


@torch.no_grad()
def requant_layer(
    layer: nn.Module,
    full: dict,
    sequential_names: Sequence[Sequence[str]],
    layer_idx: int,
    quantizers: dict,
    fp_weights: Optional[dict],
    inps: torch.Tensor,
    attention_mask: Any,
    position_ids: Any,
    position_embeddings: Any,
    args,
    dev: torch.device,
    input_indices: Optional[Sequence[int]] = None,
    group: Optional[Any] = None,
    fp_inputs_cache: Optional[dict] = None,
    expert_parallel_solve: bool = False,
    forward_batch_size: int = 1,
    context_batch_size: int = 1,
):
    """Collect H/dXXT on a quantised block and run ``requant_from_config``.

    Used for AWQ / RTN where H is not accumulated at quant time. ``fp_weights``
    must contain the original full-precision weights keyed by either
    ``model.layers.{layer_idx}.{name}`` or ``name``.

    Matches ReQuant's sequential collect-then-requant: each wave gathers H on
    the current (already requantized earlier-wave) block, applies ReQuant, then
    the next wave forwards again. Routed-expert same-role groups share a wave
    because they do not read each other's outputs.

    When ``expert_parallel_solve`` is True under torchrun, only the owner rank
    for each linear runs the ReQuant solve; weights are broadcast after each
    wave so later waves see the same updated block on every rank.
    """
    sweeps = getattr(args, "requant_sweeps", 0)
    if sweeps <= 0:
        return
    if fp_weights is None:
        logging.warning(
            "requant_layer skipped for layer %d: fp_weights is required so "
            "W_orig is not confused with the already-quantized Q.",
            layer_idx,
        )
        return

    num_candidates = getattr(args, "requant_candidates", 2)
    requant_beta = getattr(args, "requant_beta", None)
    if requant_beta is None:
        requant_beta = 0.3
    min_gain_eps = getattr(args, "requant_min_gain_eps", 0.2)
    percdamp = getattr(args, "percdamp", 0.01)
    nsamples = inps.shape[0]
    sample_indices = range(nsamples) if input_indices is None else input_indices

    world = distributed.get_world_size()
    rank = distributed.get_rank()
    # Prefer top-level solve_intra_parallel; fall back to legacy requant_* name.
    intra_parallel = getattr(
        args,
        "solve_intra_parallel",
        getattr(args, "requant_intra_parallel", 1),
    )
    early_stop_cols = int(
        getattr(args, "requant_early_stop_consecutive_cols", 0) or 0
    )
    sample_indices = list(sample_indices)

    def _forward_wave() -> None:
        for start in range(0, len(sample_indices), forward_batch_size):
            indices = sample_indices[start : start + forward_batch_size]
            batch_size = len(indices)
            layer(
                inps[indices].to(dev),
                attention_mask=_resize_batch_context(
                    attention_mask, context_batch_size, batch_size
                ),
                position_ids=_resize_batch_context(
                    position_ids, context_batch_size, batch_size
                ),
                position_embeddings=_resize_batch_context(
                    position_embeddings, context_batch_size, batch_size
                ),
            )

    def _collect_wave_states(wave: Sequence[Sequence[str]]) -> list:
        # Same H / dXXT hook math as ReQuant/requant.py ``requant_layer``.
        group_states: list = []
        handles = []
        for names in wave:
            first_mod = full.get(names[0]) or full.get(names[0] + ".module")
            if first_mod is None:
                continue
            from auto_quant.algorithms.quantization.act import unwrap_weight_module

            first_mod = unwrap_weight_module(first_mod)
            cols = first_mod.weight.shape[1]
            fp_cache = None if fp_inputs_cache is None else fp_inputs_cache.get(names[0])
            # Routed MoE experts (``mlp.experts.{i}.*``) route a data-dependent
            # token subset, so FP-pass and quant-pass tokens do not align and
            # the dXXT term is undefined. H-only ReQuant (shared expert keeps dXXT).
            if ".experts." in names[0]:
                fp_cache = None
            use_dxxt = fp_cache is not None
            hdev = hessian_storage_device(cols, torch.device(dev))
            state = {
                "names": names,
                "H": torch.zeros(cols, cols, device=hdev),
                "dXXT": torch.zeros(cols, cols, device=hdev) if use_dxxt else None,
                "n_acc": 0,
                "cache_pos": 0,
                "use_dxxt": use_dxxt,
                "fp_cache": fp_cache,
            }
            group_states.append(state)

            def _make_hook(st):
                def _hook(_m, inp, _out):
                    _H = st["H"]
                    _dXXT = st["dXXT"]
                    _use = st["use_dxxt"]
                    x = inp[0].detach()
                    if x.dim() == 2:
                        x = x.unsqueeze(0)
                    tmp = x.shape[0] * x.shape[1]
                    x = x.reshape(-1, x.shape[-1]).t()
                    n_acc = st["n_acc"]
                    factor = n_acc / (n_acc + tmp)
                    _H.mul_(factor)
                    if _use:
                        _dXXT.mul_(factor)
                    n_acc += tmp
                    st["n_acc"] = n_acc
                    x = math.sqrt(2 / n_acc) * x.float()
                    _H.add_(x.matmul(x.t()))
                    if _use:
                        cache = st["fp_cache"]
                        cache_pos = st["cache_pos"]
                        if cache_pos >= len(cache):
                            raise RuntimeError(
                                f"requant_layer layers.{layer_idx}.{st['names'][0]}: "
                                "fp_inputs_cache is shorter than quantized calibration forwards."
                            )
                        fp_x = cache[cache_pos].to(device=x.device, dtype=x.dtype)
                        _dXXT.add_((fp_x * math.sqrt(2 / n_acc) - x).matmul(x.t()))
                        st["cache_pos"] = cache_pos + 1

                return _hook

            handles.append(first_mod.register_forward_hook(_make_hook(state)))

        if group_states:
            _forward_wave()
        for h in handles:
            h.remove()
        return group_states

    def _jobs_from_states(merge_states: list) -> tuple[list[_RequantJob], list[str], dict[str, int]]:
        jobs: list[_RequantJob] = []
        sync_names: list[str] = []
        name_to_owner: dict[str, int] = {}
        for state in merge_states:
            names = state["names"]
            H = state["H"]
            dXXT = state["dXXT"]
            use_dxxt = state["use_dxxt"]

            dead = torch.diag(H) == 0
            H[dead, dead] = 1
            if use_dxxt:
                dXXT[:, dead] = 0
            H_orig = H.clone()
            # Same unused damp as ReQuant/requant.py (H_orig is what the solver sees).
            H.diagonal().add_(percdamp * torch.mean(torch.diag(H)))

            for name in names:
                q_key = f"model.layers.{layer_idx}.{name}"
                if q_key not in quantizers:
                    continue
                quantizer = quantizers[q_key]
                if not quantizer.ready():
                    continue
                mod = full.get(name) or full.get(name + ".module")
                if mod is None:
                    continue
                mod = getattr(mod, "module", mod)

                owner = (
                    distributed.owner_for_linear(name, world)
                    if expert_parallel_solve
                    else rank
                )
                sync_names.append(name)
                name_to_owner[name] = owner
                if expert_parallel_solve and owner != rank:
                    continue

                Q_w = mod.weight.data.to(dtype=torch.float32, copy=True)
                Q_w[:, dead] = 0
                W_orig = fp_weights.get(q_key, fp_weights.get(name, None))
                if W_orig is None:
                    logging.warning(
                        "requant_layer skipped layers.%d.%s: missing FP weight in "
                        "fp_weights under key '%s' or '%s'.",
                        layer_idx, name, q_key, name,
                    )
                    continue
                W_orig = W_orig.to(
                    device=Q_w.device,
                    dtype=Q_w.dtype,
                    copy=True,
                )
                W_orig[:, dead] = 0
                scale = quantizer.scale.to(dev).float()
                zero = quantizer.zero.to(dev).float()
                if scale.shape != Q_w.shape:
                    scale = scale.expand_as(Q_w)
                if zero.shape != Q_w.shape:
                    zero = zero.expand_as(Q_w)
                maxq = int(quantizer.maxq.item())
                W_int = _recover_w_int(Q_w, quantizer)
                min_int = -(maxq + 1) if quantizer.sym else 0
                max_int = maxq

                cfg_rq = ReQuantConfig(
                    num_sweeps=sweeps,
                    num_candidates=num_candidates,
                    beta=requant_beta,
                    lambda_anchor=0.0,
                    min_gain_eps=min_gain_eps,
                    early_stop_consecutive_cols=early_stop_cols,
                    quiet=False,
                )
                jobs.append(
                    _RequantJob(
                        name=name,
                        mod=mod,
                        W_orig=W_orig,
                        Q_w=Q_w,
                        W_int=W_int,
                        scale=scale,
                        zero=zero,
                        H_orig=H_orig,
                        dXXT=dXXT if use_dxxt else None,
                        min_int=min_int,
                        max_int=max_int,
                        cfg=cfg_rq,
                        weight_dtype=mod.weight.dtype,
                    )
                )
        return jobs, sync_names, name_to_owner

    # ReQuant: collect H → requant group → next group. Same-role routed experts
    # share a wave (independent inputs) so MoE still does a handful of forwards.
    for wave in requant_sequential_waves(sequential_names):
        group_states = _collect_wave_states(wave)
        merge_entries = []
        merge_states = []
        for state in group_states:
            merge_entries.append(
                (
                    state["H"],
                    state["dXXT"] if state["use_dxxt"] else None,
                    float(state["n_acc"]),
                )
            )
            merge_states.append(state)
        distributed.merge_hessians_batched_(
            merge_entries, device=dev, group=group
        )

        jobs, sync_names, name_to_owner = _jobs_from_states(merge_states)
        batch_width = distributed.resolve_solve_intra_parallel(
            intra_parallel, len(jobs), cap=None
        )
        if batch_width > 1:
            for job in jobs:
                job.cfg.quiet = True
        results = _execute_requant_jobs(jobs, workers=intra_parallel, device=dev)
        total_updates = 0
        for name, n_upd in results:
            total_updates += n_upd
            if batch_width <= 1:
                logging.debug(
                    "requant_layer layers.%d.%s sweeps=%d beta=%.3f updates=%d",
                    layer_idx, name, sweeps, requant_beta, n_upd,
                )
        if batch_width > 1 and results:
            logger.debug(
                "requant_layer layers.%d: %d linears, %d total updates "
                "(sweeps=%d beta=%.3f shape_batched max_batch=%d)",
                layer_idx,
                len(results),
                total_updates,
                sweeps,
                requant_beta,
                batch_width,
            )

        if expert_parallel_solve and sync_names:
            seen = set()
            uniq_names = []
            for n in sync_names:
                if n not in seen:
                    seen.add(n)
                    uniq_names.append(n)
            distributed.sync_module_weights_(
                full, uniq_names, name_to_owner, group=group, device=dev
            )
