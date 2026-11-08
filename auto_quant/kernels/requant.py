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
import os
import pprint
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from auto_quant.utils import distributed
from auto_quant.kernels.gptq import GPTQ
from auto_quant.kernels.hessian import (
    accumulate_hessian_,
    cholesky_inverse_hessian,
    gptaq_build_correction_P,
    hessian_block_on_dev,
    hessian_storage_device,
    hessian_workspace_on_cpu,
)
from auto_quant.kernels.quant_primitives import (
    act_order_group_index,
    asym_dequant,
    group_param_quantizer,
    sym_dequant,
)
from auto_quant.modeling.block_replay import resize_batch_context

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

    def _cache_pre(self, _m, inp, name):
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
                weight_mod.register_forward_pre_hook(
                    functools.partial(self._cache_pre, name=name)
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

REQUANT_STRATEGIES = ("cyclic", "parallel_greedy")


def normalize_requant_strategy(strategy: Any) -> str:
    """Validate a ReQuant strategy name (``str`` or ``StrEnum``) and return it as ``str``."""
    value = str(getattr(strategy, "value", strategy)).strip().lower()
    if value not in REQUANT_STRATEGIES:
        raise ValueError(
            f"unknown ReQuant strategy {strategy!r}; expected one of {REQUANT_STRATEGIES}"
        )
    return value


@dataclass
class ReQuantConfig:
    """Hyperparameters for :func:`requant_from_config`.

    ``min_gain_eps`` is the raw relative-gain coefficient. A move is accepted
    when its predicted improvement beats this fraction of the row's current
    average quadratic loss contribution.

    ``strategy`` selects the descent order over the same objective:

    * ``"cyclic"`` (default): sweep the columns in order; ``num_sweeps`` passes.
    * ``"parallel_greedy"``: every step applies the best move of each row
      (output channel) at once; ``num_sweeps * in_features`` steps at most,
      usually far fewer since it stops once no row has an acceptable move.
      ``early_stop_consecutive_cols`` is cyclic-only and ignored here.
    """

    num_sweeps: int
    num_candidates: int = 2
    beta: float = 0.3
    lambda_anchor: float = 0.0
    min_gain_eps: float = 0.0
    early_stop_consecutive_cols: int = 0
    quiet: bool = False
    """Suppress per-sweep INFO logs (used by shape-batched / bulk solves)."""
    strategy: str = "cyclic"

    def __post_init__(self) -> None:
        self.strategy = normalize_requant_strategy(self.strategy)


def resolve_requant_intra_parallel(pref: Any, n_jobs: int) -> int:
    """Deprecated alias: ReQuant auto = all same-shape jobs on this rank."""
    return distributed.resolve_solve_intra_parallel(pref, n_jobs, cap=None)


@dataclass
class _RequantJob:
    """One owned linear's ReQuant solve.

    Inputs are private copies, either parked (usually on CPU) or produced on
    the compute device by ``build(job, device)`` right before the job's chunk
    is solved; ``shape`` / ``dtype`` then describe ``Q_w`` until it exists.
    ``H_orig`` / ``dXXT`` may be shared (read-only) by the jobs of one
    sequential group.
    """

    name: str
    mod: nn.Module
    W_orig: Optional[torch.Tensor]
    Q_w: Optional[torch.Tensor]
    W_int: Optional[torch.Tensor]
    scale: Optional[torch.Tensor]
    zero: Optional[torch.Tensor]
    H_orig: Optional[torch.Tensor]
    dXXT: Optional[torch.Tensor]
    min_int: int
    max_int: int
    cfg: ReQuantConfig
    weight_dtype: torch.dtype
    invperm: Optional[torch.Tensor] = None
    build: Optional[Callable[["_RequantJob", torch.device], None]] = None
    shape: Optional[Tuple[int, ...]] = None
    dtype: Optional[torch.dtype] = None


_JOB_TENSOR_ATTRS = ("W_orig", "Q_w", "W_int", "scale", "zero", "H_orig", "dXXT")
# Per-element ``[out, in]`` inputs, stacked to ``[B, out, in]`` by batched solves.
_JOB_ELEMENT_ATTRS = ("W_orig", "Q_w", "W_int", "scale", "zero")


def _job_geometry(job: _RequantJob) -> Tuple[Tuple[int, ...], torch.dtype]:
    if job.Q_w is not None:
        return tuple(job.Q_w.shape), job.Q_w.dtype
    return tuple(job.shape), job.dtype


def _materialize_job_tensors(job: _RequantJob, device: torch.device) -> None:
    """Build a lazy job, or move parked job tensors, onto ``device`` before the solve."""
    device = torch.device(device)
    if job.build is not None:
        build, job.build = job.build, None
        build(job, device)
    for attr in _JOB_TENSOR_ATTRS:
        tensor = getattr(job, attr, None)
        if tensor is not None and torch.is_tensor(tensor) and tensor.device != device:
            setattr(job, attr, tensor.to(device=device, non_blocking=device.type == "cuda"))


def _release_job_tensors(job: _RequantJob) -> None:
    """Drop a solved job's inputs and workspaces; the result lives in ``job.mod``.

    Shared read-only statistics (``H_orig`` / ``dXXT`` of a sequential group)
    are only dereferenced here; their storage is freed once no other job of
    the group still references it.
    """
    for attr in _JOB_TENSOR_ATTRS:
        setattr(job, attr, None)
    job.invperm = None
    job.build = None


def _share_group_statistics(jobs: Sequence[_RequantJob]) -> None:
    """Let the jobs of one sequential group reference one copy of equal ``H`` / ``dXXT``.

    Members of a shared group each park their own copy of the same undamped
    statistics; keeping one (after an exact equality check) halves or thirds
    their host residency and lets batched solves stack them once.
    """
    for attr in ("H_orig", "dXXT"):
        first = None
        for job in jobs:
            tensor = getattr(job, attr)
            if tensor is None:
                continue
            if first is None:
                first = tensor
            elif (
                tensor is not first
                and tensor.shape == first.shape
                and tensor.dtype == first.dtype
                and tensor.device == first.device
                and torch.equal(tensor, first)
            ):
                setattr(job, attr, first)


def _unique_by_identity(tensors: Sequence[torch.Tensor]) -> Tuple[List[torch.Tensor], List[int]]:
    """Distinct tensor objects and, per input, the index of its distinct object."""
    unique: List[torch.Tensor] = []
    position: Dict[int, int] = {}
    index = []
    for tensor in tensors:
        key = id(tensor)
        if key not in position:
            position[key] = len(unique)
            unique.append(tensor)
        index.append(position[key])
    return unique, index


def _chunk_peak_bytes(jobs: Sequence[_RequantJob], device: Optional[torch.device] = None) -> int:
    """Estimated peak ``device`` bytes of solving ``jobs`` as one chunk.

    The largest of three phases of :func:`_stack_job_inputs` /
    :func:`requant_from_config_batched`:

    * stacking: the stacked per-element inputs (``W_orig``, ``Q``,
      ``W_int``, ``Scale``, ``Zero``) and distinct ``H`` / ``dXXT`` matrices,
      while the originals of matrices already on ``device`` are still alive
      (and one lazily built job's inputs);
    * initialization: the stacks plus ``E``, ``G``, one elementwise temporary
      and, with the cross term, ``W @ dXXT``;
    * column sweeps: ``W_orig`` / ``E`` are freed; ``Q_anchor`` (anchor
      penalty) and the per-column ``[K, B, out]`` temporaries remain.

    Plus a few ``[B, out]`` / ``[B, in]`` vectors. ``device=None`` treats
    every original as resident. Allocator rounding and fragmentation are not
    included. ``parallel_greedy`` replaces the column-sweep phase with its own
    working set (``den``, int8 step bounds, compaction copies and chunked
    evaluation temporaries).
    """
    if not jobs:
        return 0
    (rows, cols), dtype = _job_geometry(jobs[0])
    itemsize = torch.empty((), dtype=dtype).element_size()
    element = rows * cols * itemsize
    batch = len(jobs)
    cfg = jobs[0].cfg
    stacked = len(_JOB_ELEMENT_ATTRS) * element * batch
    resident_originals = 0
    for attr in ("H_orig", "dXXT"):
        present = [getattr(job, attr) for job in jobs if getattr(job, attr) is not None]
        unique, _ = _unique_by_identity(present)
        for tensor in unique:
            nbytes = tensor.numel() * tensor.element_size()
            stacked += nbytes
            if device is None or tensor.device == torch.device(device):
                resident_originals += nbytes
    lazy = any(job.build is not None for job in jobs)
    stacking = stacked + resident_originals + lazy * len(_JOB_ELEMENT_ATTRS) * element
    cross = jobs[0].dXXT is not None and float(cfg.beta) != 0.0
    init = stacked + (3 + cross) * element * batch
    if cfg.strategy == "parallel_greedy":
        # ``G`` replaces ``W_orig``; plus ``den`` and the int8 step bounds, a
        # compaction's copies of the surviving half of the working buffers,
        # and the evaluation / gradient-update chunk temporaries.
        bounds = rows * cols * 2 * (1 if int(cfg.num_candidates) <= 127 else 4) * batch
        work = element * batch + bounds
        compaction = (3 * element * batch + bounds) // 2
        chunk = min(rows * batch, max(1, _GREEDY_EVAL_ELEMENTS // cols)) * cols * itemsize
        sweep = stacked - element * batch + work + compaction + 4 * chunk
    else:
        candidates = 2 * int(cfg.num_candidates)
        sweep = stacked - element * batch + (float(cfg.lambda_anchor) > 0) * element * batch
        sweep += 6 * candidates * rows * itemsize * batch
    vectors = 8 * (rows + cols) * itemsize * batch
    return max(stacking, init, sweep) + vectors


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
    _release_job_tensors(job)
    return job.name, int(n_upd)


def _job_batch_key(job: _RequantJob, device: Optional[torch.device] = None) -> tuple:
    """Group key for shape-batched ReQuant (independent linears, same geometry).

    ``device`` is where the job will be solved. Keying on it rather than on
    where the job's tensors are parked lets jobs be grouped before any of
    them is moved to (or built on) the compute device.
    """
    cfg = job.cfg
    shape, dtype = _job_geometry(job)
    return (
        shape,
        dtype,
        torch.device(device) if device is not None else job.Q_w.device,
        job.min_int,
        job.max_int,
        int(cfg.num_sweeps),
        int(cfg.num_candidates),
        float(cfg.beta),
        float(cfg.lambda_anchor),
        float(cfg.min_gain_eps),
        int(cfg.early_stop_consecutive_cols),
        job.dXXT is not None,
        cfg.strategy,
    )


def _stack_job_inputs(jobs: Sequence[_RequantJob], device: torch.device) -> dict:
    """Copy the jobs' inputs straight into stacked ``device`` buffers.

    Each job is built (lazy jobs) or read from its parked copy one at a time
    and its tensors are released right after their copy, so the device holds
    the stacked buffers plus at most one job's lazily built inputs, never a
    second full copy of the chunk. Shared ``H`` / ``dXXT`` matrices are stacked
    once and addressed through ``h_index`` / ``dxxt_index``.
    """
    batch = len(jobs)
    stacks: dict = {}
    names = dict(zip(_JOB_ELEMENT_ATTRS, ("W_orig", "Q", "W_int", "Scale", "W_zero")))
    h_unique, h_index = _unique_by_identity([job.H_orig for job in jobs])
    has_dxxt = jobs[0].dXXT is not None
    if has_dxxt:
        d_unique, d_index = _unique_by_identity([job.dXXT for job in jobs])
    for b, job in enumerate(jobs):
        if job.build is not None:
            _materialize_job_tensors(job, device)
        for attr, key in names.items():
            tensor = getattr(job, attr)
            if key not in stacks:
                stacks[key] = torch.empty(
                    (batch,) + tuple(tensor.shape), dtype=tensor.dtype, device=device
                )
            stacks[key][b].copy_(tensor)
            setattr(job, attr, None)

    def _stack_unique(unique, attr):
        out = torch.empty((len(unique),) + tuple(unique[0].shape), dtype=unique[0].dtype, device=device)
        for u in range(len(unique)):
            out[u].copy_(unique[u])
            # Drop every reference to the copied original before the next one.
            for job in jobs:
                if getattr(job, attr) is unique[u]:
                    setattr(job, attr, None)
            unique[u] = None
        return out

    stacks["H_orig"] = _stack_unique(h_unique, "H_orig")
    stacks["h_index"] = torch.tensor(h_index, dtype=torch.long, device=device)
    stacks["dXXT"] = _stack_unique(d_unique, "dXXT") if has_dxxt else None
    stacks["dxxt_index"] = torch.tensor(d_index, dtype=torch.long, device=device) if has_dxxt else None
    for job in jobs:
        _release_job_tensors(job)
    return stacks


def _run_requant_jobs_batched(
    jobs: Sequence[_RequantJob], *, device: Optional[torch.device] = None
) -> List[Tuple[str, int]]:
    """Solve same-shape jobs with a batch dimension (algorithmically serial-equivalent).

    Only these jobs are built / copied onto ``device`` (directly into the
    stacked buffers), and every job's own tensors are released before the
    solve starts.
    """
    if not jobs:
        return []
    if device is None and jobs[0].mod.weight is not None:
        device = jobs[0].mod.weight.device
    if len(jobs) == 1:
        return [_run_requant_job(jobs[0], device=device)]

    cfg = jobs[0].cfg
    greedy = cfg.strategy == "parallel_greedy"
    # Cyclic: early-stop / act-order invperm are per-linear; keep serial for
    # bit-exactness. Greedy has no column streaks, and each row's trajectory is
    # the same batched or not, so it batches and un-permutes per item.
    if not greedy and (
        int(cfg.early_stop_consecutive_cols) > 0
        or any(job.invperm is not None for job in jobs)
    ):
        return [_run_requant_job(job, device=device) for job in jobs]

    min_int, max_int = jobs[0].min_int, jobs[0].max_int
    invperms = [job.invperm for job in jobs]
    stacks = _stack_job_inputs(jobs, device)
    # ``pop`` hands the only references to the solver, which frees ``W_orig``
    # and its initialization workspaces before the column sweeps.
    Q_new, _, n_upds = requant_from_config_batched(
        stacks.pop("W_orig"),
        stacks.pop("Q"),
        stacks.pop("W_int"),
        stacks.pop("Scale"),
        stacks.pop("W_zero"),
        stacks.pop("H_orig"),
        stacks.pop("dXXT"),
        min_int,
        max_int,
        cfg,
        h_index=stacks.pop("h_index"),
        dxxt_index=stacks.pop("dxxt_index"),
    )
    out: List[Tuple[str, int]] = []
    for b, job in enumerate(jobs):
        Q_b = Q_new[b] if invperms[b] is None else Q_new[b][:, invperms[b].to(Q_new.device)]
        job.mod.weight.data = Q_b.to(job.weight_dtype)
        out.append((job.name, int(n_upds[b])))
    return out


def _requant_chunks(
    jobs: Sequence[_RequantJob],
    width: int,
    max_bytes: Optional[int],
    device: Optional[torch.device] = None,
):
    """Split same-shape jobs into chunks of at most ``width`` jobs / ``max_bytes``.

    ``max_bytes`` bounds :func:`_chunk_peak_bytes` of a chunk on ``device``
    (stacked inputs, distinct Hessians and solve workspaces); a single job
    larger than the budget still forms its own chunk. Statistics of jobs
    waiting for a later chunk stay where they are parked.
    """
    chunk: List[_RequantJob] = []
    for job in jobs:
        if chunk and (
            len(chunk) >= width
            or (max_bytes is not None and _chunk_peak_bytes(chunk + [job], device) > max_bytes)
        ):
            yield chunk
            chunk = []
        chunk.append(job)
    if chunk:
        yield chunk


def _requant_chunk_bytes_from_env() -> Optional[int]:
    raw = os.environ.get("AUTOQUANT_REQUANT_CHUNK_BYTES", "").strip()
    if not raw:
        return None
    value = int(raw)
    if value <= 0:
        raise ValueError(f"AUTOQUANT_REQUANT_CHUNK_BYTES must be positive, got {raw!r}")
    return value


def _execute_requant_jobs(
    jobs: Sequence[_RequantJob],
    *,
    workers: Any,
    device: torch.device,
    max_chunk_bytes: Optional[int] = None,
) -> List[Tuple[str, int]]:
    """Run owned ReQuant jobs serially or shape-batched on a batch dimension.

    ``workers`` is the raw ``solve_intra_parallel`` preference (int / ``auto`` /
    ``0`` / …). Same-shaped linears are stacked as ``[B, out, in]`` and share
    one column-wise coordinate-descent loop. For ``auto``/``0``, ``B`` is all
    jobs of that shape owned by this rank (no artificial cap). Equivalent to
    solving each linear alone; the old ThreadPool + CUDA-stream path is gone.

    Jobs are grouped from their descriptors while still parked (or not yet
    built); only the active chunk reaches ``device``, and every job's tensors
    are released once its chunk's solve inputs exist, so device residency
    follows the chunk. ``max_chunk_bytes`` (default: env
    ``AUTOQUANT_REQUANT_CHUNK_BYTES``) caps a chunk's estimated peak device
    bytes (:func:`_chunk_peak_bytes`); chunking does not change results.
    """
    if not jobs:
        return []
    device = torch.device(device)
    if max_chunk_bytes is None:
        max_chunk_bytes = _requant_chunk_bytes_from_env()
    # Probe with total job count only to decide serial vs batched.
    probe = distributed.resolve_solve_intra_parallel(workers, len(jobs), cap=None)
    if probe <= 1 or len(jobs) <= 1:
        return [_run_requant_job(job, device=device) for job in jobs]

    groups: Dict[tuple, List[Tuple[int, _RequantJob]]] = defaultdict(list)
    for idx, job in enumerate(jobs):
        groups[_job_batch_key(job, device)].append((idx, job))

    results: List[Tuple[str, int]] = [("", 0)] * len(jobs)
    position = {id(job): idx for idx, job in enumerate(jobs)}
    for key, items in groups.items():
        group_jobs = [j for _, j in items]
        shape = key[0]
        # Auto = all same-shaped experts on this rank (e.g. 128), not min(8).
        batch_size = distributed.resolve_solve_intra_parallel(
            workers, len(group_jobs), cap=None
        )
        logger.debug(
            "requant_layer shape-batched: %d jobs shape=%s on %s (batch_size=%d, "
            "max_chunk_bytes=%s)",
            len(group_jobs),
            shape,
            device,
            batch_size,
            max_chunk_bytes,
        )
        for chunk_jobs in _requant_chunks(group_jobs, batch_size, max_chunk_bytes, device):
            chunk_idxs = [position[id(job)] for job in chunk_jobs]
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
    if cfg.strategy == "parallel_greedy":
        return _requant_parallel_greedy(
            W_orig, Q, W_int, Scale, W_zero, H_orig, dXXT, min_int, max_int, cfg
        )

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
    *,
    h_index: Optional[torch.Tensor] = None,
    dxxt_index: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch-dim ReQuant for independent same-shaped linears.

    Tensors are shaped ``[B, out_features, in_features]``. ``H`` / ``dXXT`` are
    ``[B, in, in]``, or ``[U, in, in]`` distinct matrices addressed by
    ``h_index`` / ``dxxt_index`` (``int64[B]``) when linears share them.
    Column-wise coordinate descent matches :func:`requant_from_config` applied
    to each batch element separately: the batch dimension has no cross-linear
    coupling through ``H``. ``W_orig`` and the initialization workspaces are
    released before the column sweeps (when the caller holds no reference).

    Returns ``(Q, W_int, n_updates)`` where ``n_updates`` is ``int64[B]``.
    """
    if W_orig.dim() != 3:
        raise ValueError(
            f"requant_from_config_batched expects [B,n,d] tensors, got {tuple(W_orig.shape)}"
        )
    if cfg.num_sweeps <= 0 or cfg.num_candidates <= 0:
        B = W_orig.shape[0]
        return Q, W_int, torch.zeros(B, dtype=torch.int64, device=Q.device)
    if cfg.strategy == "parallel_greedy":
        return _requant_parallel_greedy_batched(
            W_orig, Q, W_int, Scale, W_zero, H_orig, dXXT, min_int, max_int, cfg,
            h_index=h_index, dxxt_index=dxxt_index,
        )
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

    h_of = h_index.tolist() if h_index is not None else range(B)
    d_of = dxxt_index.tolist() if dxxt_index is not None else range(B)
    E = W_orig - Q
    # Match serial ``E @ H`` per batch item (batched bmm can differ in fp roundoff
    # enough to flip accept/reject on rare columns); write each product in place.
    G = torch.empty_like(E)
    for b in range(B):
        torch.matmul(E[b], H_orig[h_of[b]], out=G[b])
    L_row = (G * E).sum(dim=2)
    if dXXT is not None and beta != 0.0:
        WB = torch.empty_like(E)
        for b in range(B):
            torch.matmul(W_orig[b], dXXT[d_of[b]], out=WB[b])
        G.add_(beta * WB)
        L_row.add_(2.0 * beta * (E * WB).sum(dim=2))
        del WB
    L_row.clamp_min_(1e-12)
    # Not read by the sweeps; frees them unless the caller still holds W_orig.
    del E, W_orig, dXXT

    H_diag = H_orig.diagonal(dim1=-2, dim2=-1)  # [U, d]
    if h_index is not None:
        H_diag = H_diag[h_index]  # [B, d]
    ks_list = [k for k in range(-cfg.num_candidates, cfg.num_candidates + 1) if k != 0]
    if not ks_list:
        return Q, W_int, torch.zeros(B, dtype=torch.int64, device=dev)
    K = len(ks_list)
    ks = torch.tensor(ks_list, device=dev, dtype=rdtype).view(K, 1, 1)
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

            # Match serial: ks[best_idx, 0].to(W_int.dtype) * improve
            ks_vals = torch.tensor(ks_list, device=dev, dtype=rdtype)
            int_step = ks_vals[best_idx].to(W_int.dtype) * improve.to(W_int.dtype)
            W_int[:, :, j] += int_step
            Q[:, :, j] = (
                W_int[:, :, j].to(s_j.dtype) - W_zero[:, :, j].to(s_j.dtype)
            ) * s_j
            # G[b] -= outer(dq_b, H[b,j,:]) — broadcast form of torch.outer
            dq_rows = int_step.to(s_j.dtype) * s_j  # [B, n]
            H_row = H_orig[:, j, :] if h_index is None else H_orig[:, j, :][h_index]
            G.sub_(dq_rows.unsqueeze(-1) * H_row.unsqueeze(1))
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


#  Parallel greedy coordinate descent (``ReQuantConfig.strategy="parallel_greedy"``)
#
# The objective decomposes over rows (output channels): ``H`` / ``dXXT`` couple
# the columns of one row only. With the cyclic solver's half-gradient
# ``G = (W - Q) H + beta * W dXXT`` (anchor folded in, see below), moving
# ``Q[i, j]`` by ``k * s`` (``s = Scale[i, j]``) changes row ``i``'s objective by
#
#     dL(k) = k * (k * den - 2 * num),  num = G[i, j] * s,  den = s^2 * (H[j, j] + lambda)
#
# — exactly the cyclic ``delta_L``. It is a parabola in ``k``, so the best
# integer step in the feasible interval ``[lo, hi]`` (``|k| <= num_candidates``
# and the code stays on the grid) is ``clamp(round(num / den), lo, hi)``: one
# step evaluates every coordinate at once at a cost independent of the
# candidate count, takes each row's best column (Gauss-Southwell) and applies
# all rows' moves together. That is exact because rows do not interact, and an
# accepted move lowers its row's objective by ``-dL > eps_row``. ``G`` then
# changes by one gathered ``H`` row per moved row. A row whose best move is
# rejected never changes again (its gradient, loss and threshold stay fixed),
# so it is retired and the working set compacted as it shrinks.

_GREEDY_EVAL_ELEMENTS = 1 << 24
"""Elements per evaluation chunk (bounds the ``[rows, in]`` temporaries)."""

_GREEDY_COMPACT_FRACTION = 0.5
"""Compact the working rows once at most this fraction of them still moves."""


def requant_objective(
    W_orig: torch.Tensor,
    Q: torch.Tensor,
    H: torch.Tensor,
    dXXT: Optional[torch.Tensor] = None,
    beta: float = 0.0,
    *,
    Q_anchor: Optional[torch.Tensor] = None,
    lambda_anchor: float = 0.0,
) -> torch.Tensor:
    """Per-row objective both ReQuant strategies descend, in float64.

    ``L = e^T H e + 2 beta e.(W_orig dXXT) + lambda |Q - Q_anchor|^2`` with
    ``e = W_orig - Q`` (the solvers drop the per-row constant). Tensors are
    ``[..., out, in]``; ``H`` / ``dXXT`` are ``[..., in, in]``. For checks and
    benchmarks, not for the solve.
    """
    dev = W_orig.device if W_orig.device.type != "mps" else torch.device("cpu")
    W = W_orig.to(device=dev, dtype=torch.float64)
    E = W - Q.to(device=dev, dtype=torch.float64)
    L = ((E @ H.to(device=dev, dtype=torch.float64)) * E).sum(dim=-1)
    if dXXT is not None and beta != 0.0:
        L = L + 2.0 * beta * (E * (W @ dXXT.to(device=dev, dtype=torch.float64))).sum(dim=-1)
    if Q_anchor is not None and lambda_anchor > 0:
        dQ = Q.to(device=dev, dtype=torch.float64) - Q_anchor.to(device=dev, dtype=torch.float64)
        L = L + lambda_anchor * dQ.pow(2).sum(dim=-1)
    return L


def _greedy_move_bounds(z, min_int: int, max_int: int, K: int, dtype: torch.dtype):
    """Feasible integer steps ``[lo, hi]`` of codes ``z``: ``|k| <= K``, ``z + k`` on the grid.

    The cyclic candidate filter as an interval; a code with no feasible step
    gets ``lo = hi = 0`` and never moves.
    """
    lo = torch.clamp(min_int - z, min=-K)
    hi = torch.clamp(max_int - z, max=K)
    empty = lo > hi
    return lo.masked_fill_(empty, 0).to(dtype), hi.masked_fill_(empty, 0).to(dtype)


def _greedy_best_moves_chunk(G, S, den, lo, hi, K: int, den_positive: bool):
    num = G * S
    step = num / den
    if not den_positive:
        # Flat directions (den == 0): dL is linear in k, so the best step is
        # the interval end in the descent direction (none when num == 0).
        step = torch.where(den > 0, step, torch.sign(num) * (K + 1))
    step.round_().clamp_(lo, hi)
    gain = step * den
    gain.sub_(num, alpha=2.0).mul_(step)
    best_gain, col = gain.min(dim=1)
    return best_gain, col, step.gather(1, col.unsqueeze(1)).squeeze(1)


def _greedy_best_moves(G, S, den, lo, hi, *, K: int, den_positive: bool, chunk_rows: int):
    """Best move of every row as ``(gain, column, integer step)``; ``gain >= 0``: none improves."""
    rows = G.shape[0]
    if rows <= chunk_rows:
        return _greedy_best_moves_chunk(G, S, den, lo, hi, K, den_positive)
    parts = [
        _greedy_best_moves_chunk(
            G[i:i + chunk_rows], S[i:i + chunk_rows], den[i:i + chunk_rows],
            lo[i:i + chunk_rows], hi[i:i + chunk_rows], K, den_positive,
        )
        for i in range(0, rows, chunk_rows)
    ]
    return tuple(torch.cat(p) for p in zip(*parts))


def _greedy_apply_gradient(G, local, H_flat, h_rows, dq, chunk_rows: int) -> None:
    """``G[local] -= dq[:, None] * H_flat[h_rows]`` (``local=None``: every row of ``G``).

    Both forms round the update identically, so a row's trajectory does not
    depend on which other rows share its working set (batched == serial).
    """
    n = dq.shape[0]
    for i in range(0, n, chunk_rows):
        j = min(n, i + chunk_rows)
        update = H_flat.index_select(0, h_rows[i:j]).mul_(dq[i:j, None])
        if local is None:
            G[i:j].sub_(update)
        else:
            G.index_add_(0, local[i:j], update, alpha=-1.0)


@torch.no_grad()
def _parallel_greedy_rows(
    Q: torch.Tensor,
    W_int: torch.Tensor,
    Scale: torch.Tensor,
    W_zero: torch.Tensor,
    G: torch.Tensor,
    L_row: torch.Tensor,
    H: torch.Tensor,
    row_h: Optional[torch.Tensor],
    min_int: int,
    max_int: int,
    cfg: ReQuantConfig,
    *,
    max_steps: Optional[int] = None,
    stats: Optional[dict] = None,
) -> Tuple[torch.Tensor, int]:
    """Row-parallel greedy descent on ``[R, in]`` rows.

    ``Q`` / ``W_int`` are written in place at accepted moves. ``G`` (half
    gradient) and ``L_row`` (tracked row objective) are consumed as
    workspaces. ``H`` is ``[U, in, in]``; row ``r`` uses ``H[row_h[r]]``
    (``row_h=None`` when ``U == 1``). Runs until no row has a move beating its
    threshold, or ``num_sweeps * in`` steps (each row moves at most once per
    step, so at most as often as ``num_sweeps`` cyclic sweeps could move it).
    Returns ``(n_updates[R], steps)``.
    """
    R, d = G.shape
    dev, rdtype = G.device, G.dtype
    n_updates = torch.zeros(R, dtype=torch.int64, device=dev)
    K = int(cfg.num_candidates)
    budget = int(cfg.num_sweeps) * d
    if max_steps is not None:
        budget = min(budget, int(max_steps))
    if R == 0 or d == 0 or budget <= 0:
        return n_updates, 0
    lam = float(cfg.lambda_anchor)
    min_gain_eps = float(cfg.min_gain_eps)
    chunk_rows = max(1, _GREEDY_EVAL_ELEMENTS // d)
    bound_dtype = torch.int8 if K <= 127 else torch.int32

    H_flat = H.reshape(-1, d)
    h_eff = H.diagonal(dim1=-2, dim2=-1)
    if lam > 0:
        # Anchor penalty lambda*|Q - Q_anchor|^2 (zero at the start): adds
        # lambda to the curvature and -lambda*(Q - Q_anchor) to G, kept in G.
        h_eff = h_eff + lam

    # Working set: global row ids still descending and their buffers.
    rows = torch.arange(R, device=dev)
    h_base = None if row_h is None else row_h * d
    S = Scale
    den = torch.empty((R, d), dtype=rdtype, device=dev)
    lo = torch.empty((R, d), dtype=bound_dtype, device=dev)
    hi = torch.empty_like(lo)
    for i in range(0, R, chunk_rows):
        j = min(R, i + chunk_rows)
        h = h_eff[0] if row_h is None else h_eff[row_h[i:j]]
        torch.mul(S[i:j], S[i:j], out=den[i:j])
        den[i:j].mul_(h)
        lo[i:j], hi[i:j] = _greedy_move_bounds(W_int[i:j], min_int, max_int, K, bound_dtype)
    den_positive = bool((den > 0).all())

    steps = compactions = 0
    converged = False
    while steps < budget:
        gain, col, step = _greedy_best_moves(
            G, S, den, lo, hi, K=K, den_positive=den_positive, chunk_rows=chunk_rows
        )
        accept = gain < -(min_gain_eps * (L_row / d))
        moved = accept.nonzero().squeeze(1)
        n_moved = int(moved.numel())
        if n_moved == 0:
            converged = True
            break
        steps += 1
        n_work = int(rows.numel())
        if n_moved < n_work:
            local = moved
            col, step, gain = col[moved], step[moved], gain[moved]
            g_rows = rows[moved]
        else:
            local, g_rows = None, rows

        s_sel = Scale[g_rows, col]
        z = W_int[g_rows, col] + step.to(W_int.dtype)
        W_int[g_rows, col] = z
        Q[g_rows, col] = (z.to(rdtype) - W_zero[g_rows, col].to(rdtype)) * s_sel
        dq = step * s_sel
        if h_base is None:
            h_rows = col
        else:
            h_rows = (h_base if local is None else h_base[local]) + col
        _greedy_apply_gradient(G, local, H_flat, h_rows, dq, chunk_rows)
        r = torch.arange(n_work, device=dev) if local is None else local
        if lam > 0:
            G[r, col] -= lam * dq
        lo[r, col], hi[r, col] = _greedy_move_bounds(z, min_int, max_int, K, bound_dtype)
        L_row[r] = (L_row[r] + gain).clamp_min_(1e-12)
        n_updates[g_rows] += 1

        if local is not None and n_moved <= _GREEDY_COMPACT_FRACTION * n_work:
            rows, G, S, den, lo, hi, L_row = (
                t[local] for t in (rows, G, S, den, lo, hi, L_row)
            )
            if h_base is not None:
                h_base = h_base[local]
            compactions += 1

    if stats is not None:
        stats.update(steps=steps, converged=converged, compactions=compactions)
    return n_updates, steps


def _requant_parallel_greedy(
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
    *,
    max_steps: Optional[int] = None,
    stats: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """``strategy="parallel_greedy"`` form of :func:`requant_from_config` (same contract)."""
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
        WB = W_orig @ dXXT
        G.add_(beta * WB)
        L_row.add_(2.0 * beta * (E * WB).sum(dim=1))
        del WB
    L_row.clamp_min_(1e-12)
    del E, W_orig, dXXT

    n_updates, steps = _parallel_greedy_rows(
        Q, W_int, Scale, W_zero, G, L_row, H_orig.unsqueeze(0), None, min_int, max_int, cfg,
        max_steps=max_steps, stats=stats,
    )
    total = int(n_updates.sum().item())
    if not cfg.quiet:
        logger.debug("  requant parallel_greedy: %d updates in %d steps", total, steps)
    return Q, W_int, total


def _requant_parallel_greedy_batched(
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
    *,
    h_index: Optional[torch.Tensor] = None,
    dxxt_index: Optional[torch.Tensor] = None,
    max_steps: Optional[int] = None,
    stats: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``strategy="parallel_greedy"`` form of :func:`requant_from_config_batched`.

    All ``B * out`` rows form one working set (rows of different linears are
    as independent as rows of one), each addressing its linear's ``H``. Every
    row follows the same trajectory as in a per-linear solve.
    """
    B, n, d = Q.shape
    dev, rdtype = Q.device, Q.dtype
    if H_orig.device != dev or H_orig.dtype != rdtype:
        H_orig = H_orig.to(device=dev, dtype=rdtype)
    if dXXT is not None and (dXXT.device != dev or dXXT.dtype != rdtype):
        dXXT = dXXT.to(device=dev, dtype=rdtype)
    if W_orig.device != dev or W_orig.dtype != rdtype:
        W_orig = W_orig.to(device=dev, dtype=rdtype)
    beta = float(cfg.beta)

    h_of = h_index.tolist() if h_index is not None else range(B)
    d_of = dxxt_index.tolist() if dxxt_index is not None else range(B)
    E = W_orig - Q
    # Per-item products, as in the cyclic batched solve (match a serial ``E @ H``).
    G = torch.empty_like(E)
    for b in range(B):
        torch.matmul(E[b], H_orig[h_of[b]], out=G[b])
    L_row = (G * E).sum(dim=2)
    if dXXT is not None and beta != 0.0:
        WB = torch.empty_like(E)
        for b in range(B):
            torch.matmul(W_orig[b], dXXT[d_of[b]], out=WB[b])
        G.add_(beta * WB)
        L_row.add_(2.0 * beta * (E * WB).sum(dim=2))
        del WB
    L_row.clamp_min_(1e-12)
    del E, W_orig, dXXT

    if not Q.is_contiguous():
        Q = Q.contiguous()
    if not W_int.is_contiguous():
        W_int = W_int.contiguous()
    if H_orig.shape[0] == 1:
        row_h = None
    elif h_index is not None:
        row_h = h_index.to(device=dev, dtype=torch.long).repeat_interleave(n)
    else:
        row_h = torch.arange(B, device=dev).repeat_interleave(n)
    n_rows, steps = _parallel_greedy_rows(
        Q.view(B * n, d),
        W_int.view(B * n, d),
        Scale.reshape(B * n, d),
        W_zero.reshape(B * n, d),
        G.view(B * n, d),
        L_row.view(B * n),
        H_orig,
        row_h,
        min_int,
        max_int,
        cfg,
        max_steps=max_steps,
        stats=stats,
    )
    n_updates = n_rows.view(B, n).sum(dim=1)
    if not cfg.quiet:
        logger.debug(
            "  requant parallel_greedy batched: %d updates across %d linears in %d steps",
            int(n_updates.sum().item()), B, steps,
        )
    return Q, W_int, n_updates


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
    strategy: str = "cyclic",
):
    """Same as :func:`requant_from_config` with flat hyperparameters."""
    cfg = ReQuantConfig(
        num_sweeps=num_sweeps,
        num_candidates=num_candidates,
        beta=beta,
        lambda_anchor=lambda_anchor,
        min_gain_eps=min_gain_eps,
        early_stop_consecutive_cols=early_stop_consecutive_cols,
        strategy=strategy,
    )
    return requant_from_config(
        W_orig, Q, W_int, Scale, W_zero, H_orig, dXXT, min_int, max_int, cfg,
    )


#  GPTQ Phase-1 shape-batched (multi-expert, same geometry)

def gptq_phase1_supports_shape_batch(
    wrapper: Any,
    *,
    groupsize: int = -1,
    actorder: bool = False,
    static_groups: bool = False,
) -> bool:
    """Whether ``wrapper`` can join a ``[B, out, in]`` Phase-1 batch.

    Accepts plain :class:`~auto_quant.kernels.gptq.GPTQ` and
    :class:`GPTQReQuant` wrappers solving per-channel (``groupsize=-1``)
    without act-order and with a fitted-per-row, sub-16-bit quantizer. A
    ``GPTQReQuant`` must collect no ``dXXT``: the batch carries neither
    GPTAQ's Phase-1 ``P`` correction nor the Phase-2 cross term (routed MoE
    experts are H-only, see ``_make_group_wrappers``).
    """
    if not isinstance(wrapper, (GPTQ, GPTQReQuant)):
        return False
    if groupsize != -1 or actorder or static_groups:
        return False
    if isinstance(wrapper, GPTQReQuant) and (wrapper.use_dxxt or wrapper.use_phase1_dxxt):
        return False
    quantizer = getattr(wrapper, "quantizer", None)
    if quantizer is None or getattr(quantizer, "bits", 16) >= 16:
        return False
    if not getattr(quantizer, "perchannel", False) or getattr(quantizer, "weight_groupsize", -1) > 0:
        return False
    return wrapper.H is not None


def _phase1_inverse_hessian(
    H: torch.Tensor,
    *,
    percdamp: float,
    dev: torch.device,
    keep_undamped: bool,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """``(Hinv, dead, H_undamped)`` of one Phase-1 Hessian, exactly as a serial solve.

    Repeats the steps of :meth:`GPTQ.fasterquant` / :meth:`GPTQReQuant.fasterquant`
    on ``H``'s storage device: clone, identity for an all-zero ``H``, unit
    diagonal for dead columns, then damping that *accumulates* across
    Cholesky retries (each retry damps the already-damped ``H``). ``H`` itself
    is never modified, so members of a sequential group may share it.
    """
    cols = H.shape[0]
    H = H.clone()
    if (H == 0).all():
        H = torch.eye(cols, device=H.device, dtype=H.dtype)
    dead = torch.diag(H) == 0
    # Same entries as ``H[dead, dead] = 1`` without building index tensors.
    H.diagonal().masked_fill_(dead, 1)
    H_undamped = H.clone() if keep_undamped else None
    damp_percent = percdamp
    Hinv = None
    while 1 > damp_percent > 0:
        try:
            damp = damp_percent * torch.mean(torch.diag(H))
            diag = torch.arange(cols, device=H.device)
            H[diag, diag] += damp
            Hinv = cholesky_inverse_hessian(H, dev=dev)
            break
        except torch._C._LinAlgError:
            logging.warning("damp_percent=%.5f too low; +0.0015", damp_percent)
            damp_percent += 0.0015
    if Hinv is None or not (0 < damp_percent < 1):
        raise ValueError(f"damp_percent must be in (0,1); got {damp_percent}")
    return Hinv, dead, H_undamped


@torch.no_grad()
def gptq_phase1_shape_batched(
    items: Sequence[Tuple[str, Any]],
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
    requant_strategy: str = "cyclic",
) -> None:
    """GPTQ Phase-1 for independent same-shaped linears on a batch dim.

    Stacks ``W`` / ``Hinv`` as ``[B, out, in]`` / ``[B, in, in]`` and runs the
    column-wise GPTQ update with broadcast outer products — same structure as
    :func:`requant_from_config_batched`. Items are plain
    :class:`~auto_quant.kernels.gptq.GPTQ` wrappers (``requant_sweeps`` must
    be 0: plain GPTQ never runs ReQuant) or :class:`GPTQReQuant` wrappers,
    per-channel, no act-order, no ``dXXT``.

    Every item's inverse Hessian is built exactly as a serial solve builds it
    (:func:`_phase1_inverse_hessian`). Items sharing one ``H`` object (the
    members of a sequential group, e.g. an expert's gate/up projections) share
    one factorization. Against the serial column loop the outer products are
    identical; the block tail uses ``bmm`` instead of ``mm``, which is
    bit-identical on CPU (tested) but not guaranteed to be on CUDA.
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
    need_requant = int(requant_sweeps) > 0
    if need_requant and not all(isinstance(wr, GPTQReQuant) for _n, wr in items):
        raise ValueError("plain GPTQ wrappers cannot run ReQuant (requant_sweeps > 0)")
    defer_requant = bool(defer_requant and need_requant)

    B = len(items)
    wr0 = items[0][1]
    rows, cols = wr0.rows, wr0.columns
    dev = torch.device(device) if device is not None else wr0.dev
    q0 = wr0.quantizer
    for name, wr in items:
        if (wr.rows, wr.columns) != (rows, cols):
            raise ValueError(
                f"shape mismatch in Phase-1 batch: {name} has {(wr.rows, wr.columns)}, "
                f"expected {(rows, cols)}"
            )
        if (wr.quantizer.bits, bool(wr.quantizer.sym)) != (q0.bits, bool(q0.sym)):
            raise ValueError(f"quantizer of {name!r} differs from the batch (bits / sym)")

    # One inverse Hessian per distinct statistics tensor. The wrappers drop
    # their references first so each source ``H`` is released once prepared.
    unique_H, h_index = _unique_by_identity([wr.H for _n, wr in items])
    for _name, wr in items:
        wr.H = None
        if getattr(wr, "dXXT", None) is not None:
            wr.dXXT = None
    Hinv_unique: List[torch.Tensor] = []
    dead_unique: List[torch.Tensor] = []
    H_orig_unique: List[Optional[torch.Tensor]] = []
    for u in range(len(unique_H)):
        Hinv_u, dead_u, H_undamped_u = _phase1_inverse_hessian(
            unique_H[u], percdamp=float(percdamp), dev=dev, keep_undamped=need_requant
        )
        unique_H[u] = None
        Hinv_unique.append(Hinv_u)
        dead_unique.append(dead_u.to(dev))
        # Phase-2 Hessians are parked on CPU (one copy per distinct H).
        H_orig_unique.append(
            H_undamped_u.detach().to("cpu").contiguous() if H_undamped_u is not None else None
        )
        del H_undamped_u
    del unique_H

    W_list: List[torch.Tensor] = []
    for b, (_name, wr) in enumerate(items):
        W = wr.layer.weight.data.to(device=dev, dtype=torch.float32).clone()
        if not wr.quantizer.ready():
            wr.quantizer.find_params(W)
        # Same entries as ``W[:, dead] = 0``.
        W.masked_fill_(dead_unique[h_index[b]].unsqueeze(0), 0)
        W_list.append(W)
    W = torch.stack(W_list, dim=0)  # [B, n, d]
    del W_list, dead_unique

    # [B, d, d] on the factorization's device; shared factors are expanded
    # into the same contiguous layout a per-item stack would have.
    if len(Hinv_unique) == B:
        Hinv = torch.stack(Hinv_unique, dim=0)
    else:
        stacked = torch.stack(Hinv_unique, dim=0)
        Hinv = stacked.index_select(0, torch.tensor(h_index, device=stacked.device))
        del stacked
    del Hinv_unique

    W_orig = W.clone() if need_requant else None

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
    maxq = q0.maxq.to(device=dev, dtype=torch.float32)
    sym0 = bool(q0.sym)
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
    del Hinv

    if not need_requant or defer_requant:
        # One host sync for the whole batch instead of one per item.
        if torch.isnan(Q).any():
            bad = [name for b, (name, _wr) in enumerate(items) if torch.isnan(Q[b]).any()]
            raise ValueError(f"NaN in weights after batched GPTQ Phase-1 ({bad})")

    if need_requant:
        rq_cfg = ReQuantConfig(
            num_sweeps=requant_sweeps,
            num_candidates=requant_candidates,
            beta=requant_beta,
            lambda_anchor=requant_anchor_lambda,
            min_gain_eps=requant_min_gain_eps,
            early_stop_consecutive_cols=requant_early_stop_consecutive_cols,
            strategy=requant_strategy,
        )
        for b, (name, wr) in enumerate(items):
            assert W_orig is not None
            assert W_int is not None and Scale is not None and Zero is not None
            H_orig = H_orig_unique[h_index[b]]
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
                if torch.isnan(wr.layer.weight.data).any():
                    raise ValueError(f"NaN in weights after batched GPTQ Phase-1 ({name})")
    else:
        for b, (_name, wr) in enumerate(items):
            wr.layer.weight.data = Q[b].to(wr.layer.weight.data.dtype)


def _shape_batch_groupsize(config) -> int:
    gs = getattr(config, "group_size", -1)
    return -1 if gs is None or gs <= 0 else int(gs)


def _execute_gptq_phase1_shape_batched(
    items: Sequence[Tuple[str, Any]],
    *,
    config,
    defer_requant: bool,
    workers: Any,
    device: torch.device,
) -> bool:
    """Group owned GPTQ / GPTQReQuant linears by shape and run Phase-1 batched.

    Returns ``False`` when the set cannot be shape-batched (caller should fall
    back to ThreadPool / serial). ``workers`` is the raw ``solve_intra_parallel``
    preference; ``0``/``auto`` = all same-shaped jobs on this rank.

    The wrapper type decides Phase-2: ``GPTQReQuant`` items take
    ``config.requant`` sweeps; plain ``GPTQ`` items never run ReQuant, whatever
    ``config.requant`` holds. Mixed sets are not batched.
    """
    if not items:
        return True
    groupsize = _shape_batch_groupsize(config)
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
    if all(isinstance(wr, GPTQReQuant) for _n, wr in items):
        rq = getattr(config, "requant", None)
    elif all(isinstance(wr, GPTQ) for _n, wr in items):
        rq = None
    else:
        return False

    probe = distributed.resolve_solve_intra_parallel(
        workers, len(items), cap=None
    )
    if probe <= 1:
        return False

    groups: Dict[Tuple[int, int], list] = defaultdict(list)
    for name, wr in items:
        groups[(wr.rows, wr.columns)].append((name, wr))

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
        requant_strategy=getattr(rq, "strategy", "cyclic") if rq is not None else "cyclic",
        device=device,
    )

    for (rows, cols), group_items in groups.items():
        batch_size = distributed.resolve_solve_intra_parallel(
            workers, len(group_items), cap=None
        )
        logger.info(
            "gptq Phase-1 shape-batched%s: %d linears shape=(%d, %d) on %s "
            "(batch_size=%d)",
            "" if rq is not None else " (plain)",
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

    ``use_dxxt`` / ``use_phase1_dxxt`` control GPTAQ Phase-1
    ``P = alpha*(dXXT*Hinv^T).triu(1)*Hinv``. They do not feed Phase-2.

    Phase-2 uses :func:`requant_from_config`. ``use_phase2_dxxt`` is set
    whenever ReQuant is on and Phase-1 did not already consume ``dXXT``
    (GPTQ+ReQuant). At ``a_bits < 16`` this is the same-residual act-quant
    term; at A16 AQ is identity and ``dXXT`` is two-stream residual.
    """

    def __init__(
        self,
        layer,
        use_dxxt: bool = True,
        use_phase1_dxxt: Optional[bool] = None,
        use_phase2_dxxt: bool = False,
    ):
        self.layer = layer
        self.dev = layer.weight.device
        self.rows, self.columns = layer.weight.shape
        self.use_dxxt = use_dxxt
        self.use_phase1_dxxt = use_dxxt if use_phase1_dxxt is None else use_phase1_dxxt
        self.use_phase2_dxxt = bool(use_phase2_dxxt)
        hdev = hessian_storage_device(self.columns, self.dev)
        self.H = torch.zeros((self.columns, self.columns), device=hdev)
        self.dXXT = (
            torch.zeros((self.columns, self.columns), device=hdev)
            if use_dxxt else None
        )
        self.nsamples = 0
        self.fp_inp = []
        self._pending_requant: Optional[_RequantJob] = None

    def add_batch(self, inp, _out):
        # dXXT is intentionally (X_fp - X_q) @ X_q.T. ReQuant uses this
        # sign convention directly in G = eH + beta * W @ dXXT.
        self.nsamples = accumulate_hessian_(
            self.H,
            self.nsamples,
            inp,
            dXXT=self.dXXT if self.use_dxxt else None,
            fp_inp=self.fp_inp.pop(0) if self.use_dxxt and self.fp_inp else None,
        )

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
        requant_strategy: str = "cyclic",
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

        dXXT_saved = None
        if self.use_dxxt:
            if need_requant and self.use_phase2_dxxt:
                dXXT_saved = self.dXXT.clone()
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
            P = None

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
        # Grouped solves refit the quantizer per group; keep every group's params.
        if groupsize != -1 and Scale is None:
            Scale = torch.zeros_like(W)
            Zero = torch.zeros_like(W)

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
            if Scale is not None:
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

                q, iw, sc = self.quantizer.fake_quantize(w.unsqueeze(1))
                Q1[:, i] = q.flatten()
                q = q.flatten()

                err1 = (w - q) / d
                update = err1.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
                if P1 is not None:
                    update = update - w.unsqueeze(1) @ P1[i, i:].unsqueeze(0)
                W1[:, i:] -= update
                Err1[:, i] = err1

                if need_requant:
                    W_int1[:, i] = iw.flatten()
                    Scale1[:, i] = sc.flatten()
                    zbuf = self.quantizer.zero.to(w.device)
                    if zbuf.shape != sc.shape:
                        zbuf = zbuf.expand_as(sc)
                    Zero1[:, i] = zbuf.flatten()
                elif Scale is not None:
                    Scale1[:, i] = self.quantizer.scale.to(w.device).flatten()
                    Zero1[:, i] = self.quantizer.zero.to(w.device).flatten()

            Q[:, i1:i2] = Q1
            tail = Err1 @ hessian_block_on_dev(Hinv[i1:i2, i2:], self.dev)
            if P is not None:
                tail = tail - W1 @ hessian_block_on_dev(P[i1:i2, i2:], self.dev)
            W[:, i2:] -= tail

            if need_requant:
                W_int[:, i1:i2] = W_int1
            if Scale is not None:
                Scale[:, i1:i2] = Scale1
                Zero[:, i1:i2] = Zero1

        del P

        group_quantizer = None
        if groupsize != -1:
            group_scale, group_zero = Scale, Zero
            if actorder:
                group_scale = group_scale[:, invperm]
                group_zero = group_zero[:, invperm]
            group_quantizer = group_param_quantizer(
                self.quantizer,
                group_scale,
                group_zero,
                groupsize,
                g_idx=act_order_group_index(
                    invperm, groupsize, actorder, static_groups
                ),
            )

        if need_requant:
            # Park Phase-2 Hessians on CPU between Phase-1 sync and ReQuant.
            H_orig = H_undamped.detach().to("cpu").contiguous()
            del H_undamped
            use_phase2_dxxt = bool(self.use_phase2_dxxt and dXXT_saved is not None)
            dXXT_refine = (
                dXXT_saved.detach().to("cpu").contiguous() if use_phase2_dxxt else None
            )
            if dXXT_saved is not None:
                del dXXT_saved
            rq_cfg = ReQuantConfig(
                num_sweeps=requant_sweeps,
                num_candidates=requant_candidates,
                beta=requant_beta,
                lambda_anchor=requant_anchor_lambda,
                min_gain_eps=requant_min_gain_eps,
                early_stop_consecutive_cols=requant_early_stop_consecutive_cols,
                strategy=requant_strategy,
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
                    "Phase-2 requant: mode=%s strategy=%s sweeps=%d cand=%d alpha=%.3f "
                    "beta=%.3f anchor=%.4g eps_raw=%.4g eps_lrow_mean=%.4g early=%d dXXT=%s",
                    "gptaq" if self.use_phase1_dxxt else "gptq", rq_cfg.strategy,
                    requant_sweeps, requant_candidates, alpha, rq_cfg.beta,
                    requant_anchor_lambda, requant_min_gain_eps, eps_mean,
                    requant_early_stop_consecutive_cols, use_phase2_dxxt,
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

        if group_quantizer is not None:
            self.quantizer = group_quantizer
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
    scale, zero = quantizer.expanded_params(Q.shape[-1], device=dev)
    scale = scale.float()
    maxq = int(quantizer.maxq.item())
    Qf = Q.float()
    if quantizer.sym:
        return torch.clamp(torch.round(Qf / scale), -(maxq + 1), maxq)
    zero = zero.float()
    return torch.clamp(torch.round(Qf / scale) + zero, 0, maxq)


class _GroupStatsHook:
    """Forward hook accumulating one sequential group's ``H`` (and ``dXXT``).

    ``state`` holds the accumulators, the token count and, for ``dXXT``, the
    FP input cache consumed one entry per forward. Accumulation follows the
    storage device of ``state["H"]`` (see :func:`accumulate_hessian_`), so
    CUDA block forwards may feed CPU Hessians.
    """

    def __init__(self, state: dict, layer_idx: int):
        self.state = state
        self.layer_idx = layer_idx

    def __call__(self, _module, inp, _out):
        st = self.state
        fp_x = None
        if st["use_dxxt"]:
            fp_cache = st["fp_cache"]
            cache_pos = st["cache_pos"]
            if cache_pos >= len(fp_cache):
                raise RuntimeError(
                    f"requant_layer layers.{self.layer_idx}.{st['names'][0]}: "
                    "fp_inputs_cache is shorter than quantized calibration forwards."
                )
            fp_x = fp_cache[cache_pos]
            # Each FP entry has exactly one consumer: release it once read.
            fp_cache[cache_pos] = None
            st["cache_pos"] = cache_pos + 1
        st["n_acc"] = accumulate_hessian_(
            st["H"],
            st["n_acc"],
            inp[0].detach(),
            dXXT=st["dXXT"] if st["use_dxxt"] else None,
            fp_inp=fp_x,
        )


@torch.no_grad()
def _build_layer_job_inputs(job: _RequantJob, device, *, W_fp, quantizer, dead, dev) -> None:
    """Build a ``requant_layer`` job's inputs from its module's current weight.

    The weight is read when the job's chunk is solved; nothing else writes it
    before then (every job publishes only its own module).
    """
    Q_w = job.mod.weight.data.to(dtype=torch.float32, copy=True)
    Q_w[:, dead] = 0
    W_orig = W_fp.to(device=Q_w.device, dtype=Q_w.dtype, copy=True)
    W_orig[:, dead] = 0
    scale, zero = quantizer.expanded_params(Q_w.shape[-1], device=dev)
    scale = scale.float()
    zero = zero.float()
    if scale.shape != Q_w.shape:
        scale = scale.expand_as(Q_w)
    if zero.shape != Q_w.shape:
        zero = zero.expand_as(Q_w)
    job.Q_w, job.W_orig = Q_w, W_orig
    job.W_int = _recover_w_int(Q_w, quantizer)
    job.scale, job.zero = scale, zero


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

    When ``expert_parallel_solve`` is True under torchrun, only the owner rank
    for each linear runs the ReQuant solve; weights are broadcast afterward.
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
    nsamples = inps.shape[0]
    sample_indices = range(nsamples) if input_indices is None else input_indices

    # -- Single-pass statistics collection --------------------------------
    # Gather H / dXXT for *every* sequential group in ONE set of block forwards by
    # hooking all groups' first modules at once, instead of re-forwarding the whole
    # block ``nsamples`` times per group. For MoE blocks with hundreds of experts
    # (~2 groups/expert) this turns ``num_groups x nsamples`` forwards into just
    # ``nsamples`` -- the difference between hours and minutes per layer. Experts
    # are independent (one expert's input does not depend on another's weights) and
    # H is collected on the already-RTN-quantized block, so per-group statistics
    # match the per-group re-forwarding scheme.
    group_states: list = []
    handles = []
    for names in sequential_names:
        first_mod = full.get(names[0]) or full.get(names[0] + ".module")
        if first_mod is None:
            group_states.append(None)
            continue
        first_mod = getattr(first_mod, "module", first_mod)
        cols = first_mod.weight.shape[1]
        fp_cache = None if fp_inputs_cache is None else fp_inputs_cache.get(names[0])
        # Routed MoE experts (``mlp.experts.{i}.*``) route a data-dependent token
        # subset, so FP-pass and quant-pass tokens do not align and the dXXT term
        # is undefined. Use H-only ReQuant for them (shared expert keeps dXXT).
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

        handles.append(first_mod.register_forward_hook(_GroupStatsHook(state, layer_idx)))

    try:
        sample_indices = list(sample_indices)
        for start in range(0, len(sample_indices), forward_batch_size):
            indices = sample_indices[start : start + forward_batch_size]
            batch_size = len(indices)
            layer(
                inps[indices].to(dev),
                attention_mask=resize_batch_context(
                    attention_mask, context_batch_size, batch_size
                ),
                position_ids=resize_batch_context(
                    position_ids, context_batch_size, batch_size
                ),
                position_embeddings=resize_batch_context(
                    position_embeddings, context_batch_size, batch_size
                ),
            )
    finally:
        for h in handles:
            h.remove()

    world = distributed.get_world_size()
    rank = distributed.get_rank()
    sync_names: list[str] = []
    name_to_owner: dict[str, int] = {}
    jobs: list[_RequantJob] = []
    # Prefer top-level solve_intra_parallel; fall back to legacy requant_* name.
    intra_parallel = getattr(
        args,
        "solve_intra_parallel",
        getattr(args, "requant_intra_parallel", 1),
    )
    early_stop_cols = int(
        getattr(args, "requant_early_stop_consecutive_cols", 0) or 0
    )
    strategy = normalize_requant_strategy(getattr(args, "requant_strategy", "cyclic"))

    # Packed DP merge: one all_reduce per Hessian shape (not per expert group).
    merge_entries = []
    merge_states = []
    for state in group_states:
        if state is None:
            continue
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

    # -- Per-group ReQuant application ------------------------------------
    # Collect owned jobs first, then solve with shape-batched ReQuant when
    # ``solve_intra_parallel > 1``. H_orig/dXXT are read-only inside the solve.
    for state in merge_states:
        names = state["names"]
        H = state["H"]
        dXXT = state["dXXT"]
        use_dxxt = state["use_dxxt"]

        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        if use_dxxt:
            dXXT[:, dead] = 0
        # ReQuant solves against the undamped H, which the group's jobs share
        # read-only (a damped copy was never read; keeping one doubled residency).
        H_orig = H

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

            W_fp = fp_weights.get(q_key, fp_weights.get(name, None))
            if W_fp is None:
                logging.warning(
                    "requant_layer skipped layers.%d.%s: missing FP weight in "
                    "fp_weights under key '%s' or '%s'.",
                    layer_idx, name, q_key, name,
                )
                continue
            maxq = int(quantizer.maxq.item())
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
                strategy=strategy,
            )
            # Per-linear inputs are built when the job's chunk is solved, so
            # only that chunk's copies exist on the device at once.
            jobs.append(
                _RequantJob(
                    name=name,
                    mod=mod,
                    W_orig=None,
                    Q_w=None,
                    W_int=None,
                    scale=None,
                    zero=None,
                    H_orig=H_orig,
                    dXXT=dXXT if use_dxxt else None,
                    min_int=min_int,
                    max_int=max_int,
                    cfg=cfg_rq,
                    weight_dtype=mod.weight.dtype,
                    build=functools.partial(
                        _build_layer_job_inputs, W_fp=W_fp, quantizer=quantizer, dead=dead, dev=dev
                    ),
                    shape=tuple(mod.weight.shape),
                    dtype=torch.float32,
                )
            )

    # ReQuant auto = all owned same-shape jobs (cap=None); GPTQ path keeps min(8).
    batch_width = distributed.resolve_solve_intra_parallel(
        intra_parallel, len(jobs), cap=None
    )
    if batch_width > 1:
        for job in jobs:
            job.cfg.quiet = True
    # The jobs own the statistics now: drop this function's references to the
    # collection state (the removed hooks hold the rest), so each H / dXXT is
    # freed once its chunk has been stacked and solved.
    del group_states, merge_entries, merge_states
    state = H = dXXT = H_orig = None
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
        # Deduplicate while preserving order (a name appears once per group).
        seen = set()
        uniq_names = []
        for n in sync_names:
            if n not in seen:
                seen.add(n)
                uniq_names.append(n)
        distributed.sync_module_weights_(
            full, uniq_names, name_to_owner, group=group, device=dev
        )
