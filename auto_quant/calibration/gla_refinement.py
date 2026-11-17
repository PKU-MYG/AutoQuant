"""Q/K code refinement of a saved Gated Linear Attention (GLA) checkpoint.

Starts from a fake-quant GLA checkpoint written by ``scripts/run_quantization.py``
with ``--disk-layerwise`` (its ``quantizers.pt`` keeps the fixed scales and
zero-points). Only the integer codes of every ``attn.q_proj`` / ``attn.k_proj``
move, on their fixed grids; every other tensor is copied unchanged. Every mode
sees the same calibration windows, the same student inputs and the same
starting codes, and every mode descends with ReQuant's ``parallel_greedy``
strategy (each step applies the best legal (column, integer step) move of
every independent output row at once; a row stops when its best move no longer
passes the acceptance threshold; at most ``rounds * in_features`` steps per
solve):

* ``independent`` - the original ReQuant Phase-2 objective on ``q_proj`` and
  ``k_proj`` separately, as the pipeline's deferred job builds it (undamped
  ``H = (2/N) X X^T`` of the student inputs, the activation-mismatch term
  ``dXXT``, ReQuant's ``beta`` / ``min_gain_eps``), solved by
  :func:`~auto_quant.kernels.requant.requant_from_config` with
  ``strategy="parallel_greedy"`` and ``num_sweeps = rounds``.
* ``gla_readout_mse`` - :mod:`auto_quant.kernels.gla_readout`: every move is
  scored by the exact change of the teacher-student pre-normalization
  head-readout MSE (current student K scores Q, current student Q scores K)
  and accepted only when it lowers the MSE by more than ``tau``; the rows of
  one output channel (one per head) descend in parallel, the channels of a
  side one after another. ``weighting="rmsnorm"`` weights every (token, head)
  by ``mu = d_v / (||o*||^2 + d_v eps)`` (mean 1 per layer; ``eps`` of the
  per-head output RMSNorm), the first-order weight of an error after that
  norm.

``order="kvq"`` (``independent`` / ``gla_readout_mse``, opt-in) also refines
``attn.v_proj``. ``gla_readout_mse`` then runs the K -> V -> Q sweep: K with the
current Q and V, V's codes with the committed keys (column blocks of
``v_block``, each scored on the readout MSE and checked by the deployed
forward), and Q on the state formed by the committed K and V (module docstring
of :mod:`auto_quant.kernels.gla_readout`). ``independent`` runs ReQuant on
``k_proj``, ``v_proj`` and ``q_proj``, each separately, as above.

* ``gla_state_surrogate`` - the same solver on the recurrent-state surrogate
  ``J_lambda = <lambda ||S*_t - S_t||_F^2 + ||o*_t - o_t||^2>`` (spec "A
  recurrent-state objective for discrete Q/K refinement in GLA", Eq. 7): Q
  moves are scored with the current K by the readout term (the state does
  not depend on Q), K moves with the current Q by the readout and the state
  row they write (teacher state streamed from the teacher's own keys, values
  and gates). ``state_lambda`` sets ``lambda`` directly; ``state_eta`` sets
  ``lambda_p = eta rho^2 <||q*_t||^2> / d_k`` per KV head (teacher queries,
  averaged over the query heads sharing it; pre-norm metric only).

* ``gla_exact_postnorm`` - :mod:`auto_quant.kernels.gla_exact`: exact selection on the
  post-RMSNorm loss (``docs/specs/GLA_QK_EXACT_POSTNORM_REVISED_EN.md``). Cyclic coordinate
  order (sweeps, then sides in ``order``, output channels, input columns; the heads of a side in
  parallel), every legal stored-weight displacement scored by the exact cached difference formula
  with the current opposite projection, smallest code on ties, strict threshold ``tau``.
  Candidates the a-priori deployed-arithmetic bound cannot discard are rescored with the deployed
  forward (``solver_dtype``: the deployed dtype, float32 = the model). ``exact_audit`` adds the
  lockstep oracle (every legal code through the deployed forward at every visit; its time is
  reported as ``audit_s`` and excluded from ``refinement_s``). Single process only.

``readout_metric`` (kernel modes): how the kernel measures a readout error.
``prenorm`` is Eq. 1, the squared error of the head readout before the
per-head RMSNorm. ``postnorm`` is the first-order error after that norm
(affine weight included, output gate excluded): each (token, head) error is
divided by the teacher readout's mean square and loses its component along
the teacher readout, which the norm removes (module docstring of
:mod:`auto_quant.kernels.gla_readout`). With ``postnorm`` the state term is
normalized per token and KV head the same way, so ``state_lambda`` is
dimensionless (``1``: one probe readout per KV head weighs as much as one
query head's readout). Default: ``postnorm`` for ``gla_state_surrogate``,
``prenorm`` for ``gla_readout_mse``. Every layer reports the calibration
post-norm relative error before and after (``calib_postnorm_relative_error_*``)
for every mode.

``budget`` (``gla_readout_mse`` / ``gla_state_surrogate``): a refinement JSON
(this module's ``gla_qk_refinement.json``, e.g. of an ``independent`` run)
whose per-layer ``code_changes`` become per-layer, per-side code-change
targets. Each side then runs one single-side solve per trial threshold, and
``tau`` is searched (bracketing, then log-log interpolation) until the side
changes its target number of codes within ``budget_rtol``; the closest trial
is kept. The search seeds each layer with the previous layer's ``tau``
relative to its loss.

Data parallel (``dpc``, e.g. ``torchrun --nproc_per_node 4``): rank 0 builds
the global calibration windows and broadcasts them; each rank captures and
propagates a contiguous shard (``DPContext.shard``) on its own GPU. Every
statistic that sums over tokens is summed over ranks before it is used: the
ReQuant Hessians ``H`` / ``dXXT`` (token-weighted merge, as the pipeline's
drivers), the kernel's ``C``, ``G``, ``H``, losses, block checks and state
sums (its ``reduce``), the ``rmsnorm`` weight mean, the teacher query energy
(``state_eta``, the post-norm state term's probe energy) and every reported
calibration error. The post-norm metric itself is per token and needs no
reduction. Every rank then takes the
same greedy steps, so the objective, update order, verification and
calibration data are those of the single-GPU run (up to floating-point
summation order); codes are compared across ranks after every layer
(``rank_code_mismatches``, 0 expected; rank 0's codes are kept). Rank 0 writes
the checkpoint and JSON, which add per-rank runtime and peak memory
(``data_parallel``). Without a process group (world size 1) nothing changes.

Teacher (FP) and student (checkpoint, refined so far) hidden states are
carried block by block. Timings separate the shared stream work (capture and
block propagation, identical for every mode) from each mode's refinement:
statistics construction, per-side solve (for the kernel modes split into
statistics construction, greedy steps, residual refresh and verification) and
write-back. Measurements (calibration readout / post-norm / state errors before /
after, the mapping check) are excluded from the refinement time.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import torch

from auto_quant.calibration.data import get_calibration_batches
from auto_quant.calibration.qk_phase2 import _all_reduce_max, sum_reducer
from auto_quant.calibration.qk_refinement import (
    PeakMemory,
    PhaseTimer,
    _capture_streams,
    _forward_all,
    _side_from_checkpoint,
    checkpoint_sha256,
    load_checkpoint_tensors,
    load_quantizers,
    runtime_metadata,
    save_refined_checkpoint,
    token_windows_sha256,
)
from auto_quant.kernels.gla_readout import (
    DEFAULT_BOUND_FACTOR,
    DEFAULT_GLA_ORDER,
    DEFAULT_GLA_VERIFY,
    DEFAULT_STAT_CHUNK,
    DEFAULT_V_BLOCK,
    GLA_ORDERS,
    GLA_READOUT_METRICS,
    GLA_STATE_OBJECTIVE,
    GLA_STRATEGY,
    GLA_V_ORDERS,
    GLAReadoutData,
    GLAReadoutRefiner,
    gla_chunk_readout,
    gla_readout_refine,
    reference_readout,
    state_error_sums,
)
from auto_quant.kernels.gla_exact import (
    DEFAULT_EXACT_TILE_BYTES,
    GLA_EXACT_OBJECTIVE,
    GLAExactData,
    refine_gla_exact,
)
from auto_quant.kernels.gla_greedy import GREEDY_BACKENDS
from auto_quant.kernels.hessian import accumulate_hessian_
from auto_quant.kernels.qk_refine import GLA_QK_OBJECTIVE, QKSide, resolve_gla_options
from auto_quant.kernels.requant import ReQuantConfig, requant_from_config
from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.modeling.gla import is_gla_attention
from auto_quant.utils.distributed import DPContext, all_gather_objects, barrier, broadcast_object, broadcast_tensor_

GLA_REFINE_MODES = ("independent", GLA_QK_OBJECTIVE, GLA_STATE_OBJECTIVE, GLA_EXACT_OBJECTIVE)
#: Modes run by the GLA kernel (:class:`~auto_quant.kernels.gla_readout.GLAReadoutRefiner`).
GLA_KERNEL_MODES = (GLA_QK_OBJECTIVE, GLA_STATE_OBJECTIVE)
#: Loss weights of ``gla_readout_mse``: none (Eq. 1 with ``mu = 1``) or the first-order RMSNorm weights.
GLA_WEIGHTINGS = ("none", "rmsnorm")


@dataclass
class GLARefineSettings:
    mode: str = GLA_QK_OBJECTIVE
    radius: int = 2
    """Largest integer step of one move (ReQuant ``num_candidates``)."""
    rounds: int = 4
    """ReQuant ``num_sweeps`` of the parallel greedy descent: at most ``rounds * in_features`` greedy steps per
    projection (``independent``) or per output channel (kernel modes)."""
    beta: float = 0.3
    """``independent`` only: ReQuant activation-mismatch weight."""
    min_gain_eps: float = 0.2
    """``independent`` only: ReQuant relative acceptance threshold."""
    order: str = DEFAULT_GLA_ORDER
    """``qk`` / ``kq``: the sides of the kernel sweep (``independent``: q_proj and k_proj). ``kvq``
    (``independent`` / ``gla_readout_mse``): also v_proj; the kernel runs K, then V, then Q."""
    v_block: int = DEFAULT_V_BLOCK
    """``gla_readout_mse`` with ``order="kvq"``: input columns per V-stage block (one quadratic, greedy solve
    and deployed check per block; the next block scores against the committed residual)."""
    tau: float = 0.0
    verify: str = DEFAULT_GLA_VERIFY
    bound_factor: float = DEFAULT_BOUND_FACTOR
    chunk: int = DEFAULT_STAT_CHUNK
    weighting: str = "none"
    """``gla_readout_mse``: ``none`` or ``rmsnorm`` (``mu = d_v / (||o*||^2 + d_v eps)`` per token and head, mean 1)."""
    budget: Optional[str] = None
    """Kernel modes: refinement JSON whose per-layer ``code_changes`` are the targets."""
    state_lambda: Optional[float] = None
    """``gla_state_surrogate``: the state weight ``lambda`` of ``J_lambda`` (same for every layer and KV head)."""
    state_eta: Optional[float] = None
    """``gla_state_surrogate`` with ``readout_metric="prenorm"``: ``lambda_p = eta rho^2 <||q*||^2> / d_k`` per layer
    and KV head instead."""
    readout_metric: Optional[str] = None
    """Kernel modes: ``prenorm`` (Eq. 1) or ``postnorm`` (first-order per-head RMSNorm error, normalized state term).
    ``None``: ``postnorm`` for ``gla_state_surrogate``, ``prenorm`` for ``gla_readout_mse``."""
    budget_rtol: float = 0.03
    """Relative tolerance of a matched code-change count (at least 10 codes)."""
    budget_max_trials: int = 16
    """Solves tried per layer and side before the closest one is kept."""
    solver_dtype: str = "float32"
    """Kernel modes: working precision of the kernel (``float64`` for exact single- vs multi-GPU checks)."""
    greedy_backend: str = "auto"
    """Kernel modes: where the greedy solve runs. ``auto`` uses Triton on CUDA and torch elsewhere; ``triton``
    or ``torch`` forces one. Every backend takes the same decisions bit for bit, so this changes runtime only."""
    nsamples: int = 16
    seqlen: int = 1024
    seed: int = 0
    dataset: str = "wikitext2"
    dataset_root: Optional[str] = None
    calibration_file: Optional[str] = None
    exact_audit: bool = False
    """``gla_exact_postnorm``: run the lockstep audit oracle at every visit (excluded from ``refinement_s``)."""
    exact_tile_bytes: int = DEFAULT_EXACT_TILE_BYTES
    """``gla_exact_postnorm``: float64 working-set budget of one K tile (bytes)."""


def readout_metric_of(s: GLARefineSettings) -> Optional[str]:
    """The kernel's readout metric of ``s`` (``None`` for ``independent``, which has no readout objective)."""
    if s.mode not in GLA_KERNEL_MODES:
        return None
    if s.readout_metric is not None:
        return s.readout_metric
    return "postnorm" if s.mode == GLA_STATE_OBJECTIVE else "prenorm"


def _check_settings(s: GLARefineSettings) -> None:
    if s.mode not in GLA_REFINE_MODES:
        raise ValueError(f"mode must be one of {GLA_REFINE_MODES}; got {s.mode!r}")
    if s.readout_metric is not None:
        if s.readout_metric not in GLA_READOUT_METRICS:
            raise ValueError(f"readout_metric must be one of {GLA_READOUT_METRICS}; got {s.readout_metric!r}")
        if s.mode not in GLA_KERNEL_MODES:
            raise ValueError(f"readout_metric applies only to modes {GLA_KERNEL_MODES}")
    if readout_metric_of(s) == "postnorm":
        if s.weighting != "none":
            raise ValueError("weighting='rmsnorm' approximates the post-norm error by a per-token weight; the "
                             "post-norm metric already contains it (use one or the other)")
        if s.verify == "code":
            raise ValueError("readout_metric='postnorm' supports verify 'block' / 'none' (the code-verification "
                             "rounding estimate assumes the pre-norm metric)")
        if s.state_eta is not None:
            raise ValueError("state_eta scales lambda by the teacher query energy of the pre-norm state term; the "
                             "post-norm state term is normalized already (state_lambda is dimensionless): use "
                             "state_lambda, or readout_metric='prenorm' with state_eta")
    if s.mode in GLA_KERNEL_MODES:  # (the pipeline's options: two-side orders only; kvq is checked below)
        resolve_gla_options(GLA_QK_OBJECTIVE, order=s.order if s.order in GLA_ORDERS else None, tau=s.tau,
                            verify=s.verify, bound_factor=s.bound_factor)
    if s.order in GLA_V_ORDERS:
        if s.mode not in ("independent", GLA_QK_OBJECTIVE):
            raise ValueError(f"order {s.order!r} (v_proj refinement) applies only to modes 'independent' and "
                             f"{GLA_QK_OBJECTIVE!r}; got {s.mode!r}")
        if s.mode == GLA_QK_OBJECTIVE:
            if readout_metric_of(s) != "prenorm":
                raise ValueError(f"order {s.order!r}: the V stage scores the pre-norm readout MSE; use "
                                 "readout_metric='prenorm'")
            if s.verify == "code":
                raise ValueError(f"order {s.order!r} supports verify 'block' / 'none'")
    if s.v_block < 1:
        raise ValueError(f"v_block must be >= 1; got {s.v_block}")
    if s.mode == GLA_STATE_OBJECTIVE:
        if (s.state_lambda is None) == (s.state_eta is None):
            raise ValueError(f"mode {GLA_STATE_OBJECTIVE!r} needs exactly one of state_lambda / state_eta")
        value = float(s.state_lambda if s.state_lambda is not None else s.state_eta)
        if not (math.isfinite(value) and value >= 0):
            raise ValueError(f"state_lambda / state_eta must be finite and >= 0; got {value}")
        if s.verify == "code":
            raise ValueError(f"mode {GLA_STATE_OBJECTIVE!r} supports verify 'block' / 'none' "
                             "(code verification re-scores the readout only)")
    elif s.state_lambda is not None or s.state_eta is not None:
        raise ValueError(f"state_lambda / state_eta apply only to mode {GLA_STATE_OBJECTIVE!r}")
    if s.radius < 1 or s.chunk < 1 or s.rounds < 1:
        raise ValueError("radius, chunk and rounds must be >= 1")
    if s.weighting not in GLA_WEIGHTINGS:
        raise ValueError(f"weighting must be one of {GLA_WEIGHTINGS}; got {s.weighting!r}")
    if s.weighting != "none" and s.mode != GLA_QK_OBJECTIVE:
        raise ValueError(f"weighting applies only to mode {GLA_QK_OBJECTIVE!r}")
    if s.budget is not None and s.mode not in GLA_KERNEL_MODES:
        raise ValueError(f"budget applies only to modes {GLA_KERNEL_MODES}")
    if s.order not in (*GLA_ORDERS, *GLA_V_ORDERS):
        raise ValueError(f"order must be one of {(*GLA_ORDERS, *GLA_V_ORDERS)}; got {s.order!r}")
    if not (s.budget_rtol > 0 and s.budget_max_trials >= 1):
        raise ValueError("budget_rtol must be > 0 and budget_max_trials >= 1")
    if not (math.isfinite(s.tau) and s.tau >= 0):
        raise ValueError(f"tau must be finite and >= 0; got {s.tau}")
    if s.solver_dtype not in ("float32", "float64"):
        raise ValueError(f"solver_dtype must be 'float32' or 'float64'; got {s.solver_dtype!r}")
    if s.greedy_backend not in GREEDY_BACKENDS:
        raise ValueError(f"greedy_backend must be one of {GREEDY_BACKENDS}; got {s.greedy_backend!r}")
    if s.exact_audit and s.mode != GLA_EXACT_OBJECTIVE:
        raise ValueError(f"exact_audit applies only to mode {GLA_EXACT_OBJECTIVE!r}")
    if s.exact_tile_bytes < 1:
        raise ValueError("exact_tile_bytes must be >= 1")


def rmsnorm_weights(target: torch.Tensor, eps: float, reduce=None) -> torch.Tensor:
    """Per-(token, head) loss weights ``mu = d_v / (||o*||^2 + d_v eps)``, normalized to mean 1, ``[S, T, H]``.

    After the per-head RMSNorm ``n(o) = o / sqrt(||o||^2 / d_v + eps)`` an error
    ``delta`` of the readout becomes, to first order, ``delta`` scaled by
    ``sqrt(mu)`` (minus its component along ``o*``), so ``mu ||delta||^2``
    approximates the post-norm error energy (affine weight and the radial
    projection ignored). With ``reduce`` (data parallel) the mean is taken over
    every rank's tokens.
    """
    dv = target.shape[-1]
    t = target.detach().to("cpu").to(torch.float64)  # two-step move (MPS has no float64)
    mu = dv / (t.pow(2).sum(-1) + dv * float(eps))
    if reduce is None:
        mean = mu.mean()
    else:
        total, count = _rank_totals([float(mu.sum()), float(mu.numel())], reduce)
        mean = total / count
    return (mu / mean).to(target.dtype).to(target.device)


def _rank_totals(values, reduce) -> List[float]:
    """Python numbers summed over ranks in float64 (unchanged without ``reduce``)."""
    if reduce is None:
        return [float(v) for v in values]
    return [float(v) for v in reduce(torch.tensor([float(v) for v in values], dtype=torch.float64))]


def load_budget(path: str) -> List[Dict[str, int]]:
    """Per-layer code-change targets ``[{"q": n, "k": n}, ...]`` from a refinement JSON (``"v"`` too when the
    JSON refined ``v_proj``)."""
    with open(path, encoding="utf-8") as f:
        record = json.load(f)
    layers = record.get("per_layer")
    if not layers or any("code_changes" not in layer for layer in layers):
        raise ValueError(f"{path}: expected a refinement JSON with per_layer[*].code_changes")
    return [{side: int(n) for side, n in layer["code_changes"].items() if side in "qkv"} for layer in layers]


def search_tau(trial: Callable[[float], tuple], budget: int, tau0: float, *, rtol: float = 0.03,
               max_trials: int = 16):
    """``tau`` whose single-side solve changes ``budget`` codes within ``rtol`` (at least 10 codes).

    ``trial(tau)`` returns ``(n_changed, payload)``. The count falls as ``tau``
    grows: the search brackets the target by factors of 4, then interpolates
    ``log n`` against ``log tau`` (bisection in log space if that leaves the
    bracket). Returns ``((tau, n, payload), [(tau, n), ...])`` of the trial
    closest to the target.
    """
    tol = max(int(rtol * budget), 10)
    hist, best = [], None
    lo = hi = None  # (tau, n): n >= budget at lo, n < budget at hi
    t = float(tau0)
    while True:
        n, payload = trial(t)
        hist.append((t, int(n)))
        if best is None or abs(n - budget) < abs(best[1] - budget):
            best = (t, int(n), payload)
        if abs(n - budget) <= tol or len(hist) >= max_trials:
            break
        if n >= budget:
            lo = (t, n) if lo is None or t > lo[0] else lo
        else:
            hi = (t, n) if hi is None or t < hi[0] else hi
        if lo and hi:
            (t1, n1), (t2, n2) = lo, hi
            if t1 <= 0:
                t = t2 / 4
            else:
                x1, x2, y1, y2 = math.log(t1), math.log(t2), math.log(max(n1, 1)), math.log(max(n2, 1))
                t = math.exp(x1 + (math.log(budget) - y1) * (x2 - x1) / (y2 - y1)) if y1 != y2 else math.sqrt(t1 * t2)
                if not t1 < t < t2:
                    t = math.sqrt(t1 * t2)
        elif lo:
            t = t * 4 if t > 0 else max(tau0, 1e-30)
        else:
            t = t / 4
    return best, hist


def _seed(ratio: Optional[float], loss: float) -> float:
    return ratio * loss if ratio else (loss * 1e-5 if loss > 0 else 1e-6)


def _budgeted_readout(q_side, k_side, data: GLAReadoutData, budget: Dict[str, int], settings: GLARefineSettings,
                      opts: dict, ratio: Dict[str, Optional[float]]) -> dict:
    """A kernel mode with per-side code-change targets: one single-side solve per trial ``tau``.

    Sides run in ``settings.order``; the second side scores against the first
    side's kept codes. The result has the kernel's keys (``timers`` and
    ``seconds`` sum every trial, the search being part of the method) plus
    ``budget`` (per side: target, kept ``tau``, changed codes, trials).
    """
    chosen, runs, search = {}, [], {}
    for side in settings.order:
        sd = {"q": q_side, "k": k_side, "v": opts.get("v_side")}[side]
        if side not in budget:
            raise ValueError(f"the budget JSON has no {side}_proj code changes (order {settings.order!r})")
        start = sd.W_int.clone()
        target = int(budget[side])

        def trial(tau, sd=sd, side=side, start=start):
            sd.W_int.copy_(start)
            res = gla_readout_refine(q_side, k_side, data, order=side, **dict(opts, tau=tau))
            codes = sd.W_int.clone()
            sd.W_int.copy_(start)
            runs.append(res)
            return int((codes != start).sum()), (codes, res)

        loss = GLAReadoutRefiner(q_side, k_side, data, order=side, **opts).deployed_loss()
        if target == 0:  # a threshold no move can pass
            tau = 1e300
            n, (codes, res) = trial(tau)
            hist = [(tau, n)]
        else:
            (tau, n, (codes, res)), hist = search_tau(trial, target, _seed(ratio.get(side), loss),
                                                      rtol=settings.budget_rtol, max_trials=settings.budget_max_trials)
            if loss > 0 and tau > 0:
                ratio[side] = tau / loss
        sd.W_int.copy_(codes)
        chosen[side] = res
        search[side] = dict(budget=target, tau=tau, code_changes=n, trials=hist, loss_scale=loss)
    order = settings.order
    timers: Dict[str, float] = {}
    for res in runs:
        for name, value in res["timers"].items():
            timers[name] = timers.get(name, 0.0) + value
    out = dict(
        objective=chosen[order[0]]["objective"], strategy=chosen[order[0]]["strategy"],
        num_sweeps=chosen[order[0]]["num_sweeps"], order=order, tau={side: search[side]["tau"] for side in order},
        verify=chosen[order[0]]["verify"], loss_before=chosen[order[0]]["loss_before"],
        loss_after=chosen[order[-1]]["loss_after"],
        sides=[entry for side in order for entry in chosen[side]["sides"]],
        stats={side: chosen[side]["stats"][side] for side in order}, timers=timers,
        seconds=sum(res["seconds"] for res in runs), C=chosen[order[0]]["C"], budget=search,
        greedy_backend="+".join(sorted({res["greedy_backend"] for res in runs}, reverse=True)),
        readout_metric=chosen[order[0]]["readout_metric"],
    )
    notes = [n for res in runs for n in res.get("greedy_backend_notes", ())]
    if notes:
        out["greedy_backend_notes"] = sorted(set(notes))
    first, last = chosen[order[0]], chosen[order[-1]]
    if "postnorm_mse_before" in first:
        out.update(postnorm_mse_before=first["postnorm_mse_before"], postnorm_mse_after=last["postnorm_mse_after"])
    if "state_lambda" in first:  # J = readout + state; the first side's run starts, the last side's run ends
        out.update(state_lambda=first["state_lambda"],
                   **{f"{key}_before": first[f"{key}_before"] for key in ("readout_loss", "state_loss", "state_mse")},
                   **{f"{key}_after": last[f"{key}_after"] for key in ("readout_loss", "state_loss", "state_mse")})
    return out


def _greedy_requant(side: QKSide, W_fp: torch.Tensor, H: torch.Tensor, dXXT: Optional[torch.Tensor], bounds,
                    s: GLARefineSettings) -> int:
    """``independent``: ReQuant Phase-2 on one projection with the ``parallel_greedy`` strategy.

    The objective is the pipeline's deferred job's (undamped ``H``, ``dXXT``,
    ``beta``, ``min_gain_eps``; a dead column, ``diag(H) = 0``, gets unit
    curvature and a zero FP weight, as GPTQ treats it). Every step applies the
    best (column, integer step) move of each output row at once (ReQuant's
    Gauss-Southwell choice); a row stops when its best move no longer beats
    ``min_gain_eps`` times its mean per-column loss; at most ``rounds *
    in_features`` steps. Returns the number of accepted moves.
    """
    W_orig = W_fp.float().clone()
    H = H.float().clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W_orig[:, dead] = 0
    dX = None if dXXT is None else dXXT.float().clone()
    if dX is not None:
        dX[:, dead] = 0
    cfg = ReQuantConfig(num_sweeps=s.rounds, num_candidates=s.radius, beta=s.beta, min_gain_eps=s.min_gain_eps,
                        quiet=True, strategy="parallel_greedy")
    _, W_int, n = requant_from_config(W_orig, side.dequant(torch.float32), side.W_int.clone(), side.scale.float(),
                                      side.zero.float(), H, dX, bounds[0], bounds[1], cfg)
    side.W_int.copy_(W_int)
    return int(n)


@torch.no_grad()
def _windows_readout(attn, X: torch.Tensor, chunk: int = 4) -> torch.Tensor:
    """The module's pre-normalization readout ``[S, T, H, dv]`` (float32), ``chunk`` windows at a time."""
    return torch.cat([attn.readout(X[s:s + chunk]) for s in range(0, X.shape[0], chunk)])


@torch.no_grad()
def _student_streams(attn, X: torch.Tensor, chunk: int = 4):
    """Student values and log gates ``(v, glog)`` per KV head (float32)."""
    vs, gs = [], []
    for s in range(0, X.shape[0], chunk):
        _, _, v, g = attn.streams(X[s:s + chunk], dtype=torch.float32)
        vs.append(v)
        gs.append(g)
    return torch.cat(vs), torch.cat(gs)


@torch.no_grad()
def _all_streams(attn, X: torch.Tensor, chunk: int = 4):
    """``(q, k, v, glog)`` of the module's current weights on ``X`` (float32; k / v / gates per KV head)."""
    parts = [attn.streams(X[s:s + chunk], dtype=torch.float32) for s in range(0, X.shape[0], chunk)]
    return tuple(torch.cat(p) for p in zip(*parts))


@torch.no_grad()
def state_mse(attn, X: torch.Tensor, teacher, chunk: int = 4, reduce=None):
    """Recurrent-state error of the module's current weights on ``X`` against the teacher's state streams.

    ``teacher = (k*, v*, glog*)`` (the teacher's own streams, ``[S, T, Hk, .]``).
    Returns ``(err, ref, entries)``: ``sum ||S*_t - S_t||_F^2`` and ``sum
    ||S*_t||_F^2`` over windows, tokens and KV heads (Eq. 2, ``mu = 1``) and the
    number of state entries ``S * T * Hk * dk * dv``; ``err / entries`` is the
    per-entry state MSE, ``err / ref`` the relative error. With ``reduce``
    (data parallel) all three are summed over ranks.
    """
    kt, vt, gt = teacher
    err = ref = 0.0
    for s in range(0, X.shape[0], chunk):
        _, k, v, g = attn.streams(X[s:s + chunk], dtype=torch.float32)
        e, r = state_error_sums((kt[s:s + chunk], vt[s:s + chunk], gt[s:s + chunk]), (k, v, g))
        err, ref = err + float(e.sum()), ref + float(r.sum())
    err, ref, entries = _rank_totals([err, ref, kt.numel() * vt.shape[-1]], reduce)
    return err, ref, int(entries)


def _ratio(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def _sq(t: torch.Tensor) -> float:
    """``sum t^2`` accumulated in float64 on the CPU."""
    return float(t.detach().to("cpu").to(torch.float64).pow(2).sum())


@torch.no_grad()
def readout_mse(attn, X: torch.Tensor, target: torch.Tensor, chunk: int = 4, reduce=None) -> float:
    """Mean squared readout error of the module's current weights on ``X`` against ``target`` (Eq. 1, mu = 1).

    With ``reduce`` (data parallel) the error and the element count are summed over ranks.
    """
    total = 0.0
    for s in range(0, X.shape[0], chunk):
        total += _sq(target[s:s + chunk] - attn.readout(X[s:s + chunk]))
    if reduce is None:
        return total / target.numel()
    total, count = _rank_totals([total, target.numel()], reduce)
    return total / count


@torch.no_grad()
def postnorm_relative_error(attn, X: torch.Tensor, target: torch.Tensor, chunk: int = 4, reduce=None) -> float:
    """``sum ||n(o) - n(o*)||^2 / sum ||n(o*)||^2`` of the module's current weights on ``X`` against ``target``.

    ``n`` is the per-head output RMSNorm with its affine weight, without the output gate (the held-out
    post-norm metric of :func:`heldout_gla_metrics`). With ``reduce`` both sums are summed over ranks.
    """
    err = ref = 0.0
    for s in range(0, X.shape[0], chunk):
        n_t = attn.output_norm(target[s:s + chunk])
        err, ref = err + _sq(attn.output_norm(attn.readout(X[s:s + chunk])) - n_t), ref + _sq(n_t)
    err, ref = _rank_totals([err, ref], reduce)
    return _ratio(err, ref)


@torch.no_grad()
def check_readout_mapping(attn, X: torch.Tensor, prefix: int = 48) -> float:
    """Relative error of the chunked readout vs the explicit causal pair sum on a short prefix."""
    q, k, v, g = attn.streams(X[:1, :prefix], dtype=torch.float32)
    rep = attn.num_heads // attn.num_kv_heads
    k, v, g = (t.repeat_interleave(rep, dim=2) for t in (k, v, g))
    ref = reference_readout(*(t.to("cpu") for t in (q, k, v, g)), attn.scale)
    out = gla_chunk_readout(q, k, v, g, attn.scale).to("cpu").to(torch.float64)
    return float((out - ref).abs().max() / ref.abs().max().clamp_min(1e-30))


def _state_lambda(attn, q_energy: torch.Tensor, settings: GLARefineSettings, metric: str = "prenorm"):
    """``lambda`` per KV head of ``gla_state_surrogate`` and its record.

    ``unit_p = rho^2 <||q*_t||^2> / d_k`` (teacher queries of the heads reading
    KV head ``p``). Pre-norm metric: the weight at which the state term equals
    the readout error of isotropic queries with the teacher's mean energy;
    ``eta = lambda / unit`` is reported for either setting. Post-norm metric:
    ``lambda`` is already dimensionless (the kernel divides each state error
    by the state's energy) and ``unit_p`` only sets the floor of a near-empty
    state, so no ``eta`` is reported.
    """
    groups = attn.num_heads // attn.num_kv_heads
    per_kv = q_energy.view(attn.num_kv_heads, groups).mean(1)
    unit = [float(attn.scale) ** 2 * float(e) / attn.head_k_dim for e in per_kv]
    if settings.state_lambda is not None:
        lam = [float(settings.state_lambda)] * attn.num_kv_heads
    else:
        lam = [float(settings.state_eta) * u for u in unit]
    record = dict(source="state_lambda" if settings.state_lambda is not None else "state_eta", readout_metric=metric,
                  lambda_per_kv_head=lam, query_unit_per_kv_head=unit,
                  teacher_query_energy_per_head=[float(e) for e in q_energy])
    if metric == "prenorm":
        record["eta_per_kv_head"] = [x / u if u > 0 else float("nan") for x, u in zip(lam, unit)]
    return lam, record


def _sync_codes(sides, dpc: DPContext, dev) -> int:
    """Give every rank rank 0's codes; returns how many codes differed on any rank (0 expected)."""
    if not dpc.enabled:
        return 0
    differ = 0
    for side in sides:
        ref = side.W_int.clone()
        broadcast_tensor_(ref, 0, group=dpc.group, device=dev)
        differ += int((ref != side.W_int).sum())
        side.W_int.copy_(ref)
    return int(_rank_totals([differ], sum_reducer(dpc, dev))[0])


def _backend(dpc: DPContext) -> Optional[str]:
    if not dpc.enabled:
        return None
    import torch.distributed as dist

    return str(dist.get_backend(dpc.group))


def _teacher_query_energy(q: torch.Tensor, reduce) -> torch.Tensor:
    """``<||q*_t||^2>`` per query head over every rank's tokens (float64, CPU)."""
    total = q.pow(2).sum(-1).to("cpu").to(torch.float64).sum((0, 1))
    packed = torch.cat([total, torch.tensor([float(q.shape[0] * q.shape[1])], dtype=torch.float64)])
    if reduce is not None:
        packed = reduce(packed)
    return packed[:-1] / packed[-1]


def _load_student(layer, prefix: str, saved: Dict[str, torch.Tensor], dev) -> None:
    for name, param in layer.named_parameters():
        key = prefix + name
        if key in saved:
            param.data.copy_(saved[key].to(dev, torch.float32))


@torch.no_grad()
def refine_gla_checkpoint(
    fp_model_path: str,
    ckpt_dir: str,
    out_dir: Optional[str],
    settings: GLARefineSettings,
    device: str,
    *,
    log: Callable[[str], None] = print,
    mem_poll_s: float = 0.002,
    max_layers: Optional[int] = None,
    dpc: Optional[DPContext] = None,
) -> dict:
    """Refine every GLA layer's q/k codes of ``ckpt_dir``; write the result to ``out_dir``.

    ``dpc`` (default: the current process group, world size 1 without one)
    shards the calibration windows over ranks (module docstring); ``device`` is
    this rank's device. Rank 0 writes the output (its result has
    ``output_sha256``); every rank returns the same per-layer records.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _check_settings(settings)
    dpc = DPContext.current() if dpc is None else dpc
    if not dpc.is_main:
        log = lambda _message: None  # noqa: E731
    gla = settings.mode in GLA_KERNEL_MODES
    exact = settings.mode == GLA_EXACT_OBJECTIVE
    state = settings.mode == GLA_STATE_OBJECTIVE
    metric = readout_metric_of(settings)  # None for independent
    # The refined projections: q / k, plus v_proj for the K -> V -> Q orders.
    use_v = settings.order in GLA_V_ORDERS
    projs = ("q", "k", "v") if use_v else ("q", "k")
    budgets = load_budget(settings.budget) if settings.budget else None
    tau_ratio: Dict[str, Optional[float]] = {s: None for s in projs}  # budget search seed: tau / loss of the last layer
    dev = torch.device(device)
    if exact:
        if dpc.enabled:
            raise NotImplementedError(f"mode {GLA_EXACT_OBJECTIVE!r} runs on one process (no data parallel)")
        # The deployed reference is plain float32 / float64: no TF32 in projections or readout matmuls.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    reduce = sum_reducer(dpc, dev)  # None single-process
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForCausalLM.from_pretrained(fp_model_path, dtype=torch.float32)
    model.eval()
    model.config.use_cache = False
    analyzer = ModelAnalyzer(model)
    quantizers = load_quantizers(ckpt_dir)
    saved = load_checkpoint_tensors(ckpt_dir)
    if settings.calibration_file:
        tokens = torch.load(settings.calibration_file, map_location="cpu", weights_only=True)
        if not torch.is_tensor(tokens) or tokens.ndim != 2 or tuple(tokens.shape) != (settings.nsamples, settings.seqlen):
            raise ValueError("calibration-file must contain an [n_samples, seq_len] integer token tensor")
        batches = list(tokens.to(torch.int64).split(1))
    elif dpc.is_main:
        batches = get_calibration_batches(tokenizer, nsamples=settings.nsamples, seqlen=settings.seqlen,
                                          seed=settings.seed, dataset=settings.dataset,
                                          dataset_root=settings.dataset_root)
    else:
        batches = None
    if dpc.enabled:  # one global set of windows, built once
        batches = broadcast_object(batches if dpc.is_main else None)
    shard = [batches[i] for i in dpc.shard(len(batches))]
    if not shard:
        raise ValueError(f"{len(batches)} calibration windows cannot be shared by {dpc.world_size} ranks")
    layers = analyzer.get_layers()
    n_layers = len(layers) if max_layers is None else min(len(layers), int(max_layers))
    if budgets is not None and len(budgets) < n_layers:
        raise ValueError(f"budget {settings.budget} covers {len(budgets)} layers; {n_layers} are refined")

    timer = PhaseTimer(dev)
    timer.EXCLUDED = ("measure", "audit")  # the exact mode's audit oracle is not part of the refinement
    mem = PeakMemory(dev, mem_poll_s)
    mem.start()
    timer.start()
    hs_t, hs_s, context = _capture_streams(model, analyzer, shard, settings.seqlen, dev, saved)
    timer.lap("capture")
    per_layer, updates = [], {}
    side_s = {s: 0.0 for s in projs}
    kernel_timers: Dict[str, float] = {}
    for li in range(n_layers):
        args, kwargs = context.resized(li, 1)
        layer = layers[li]
        prefix = f"{analyzer.block_path}.{li}."
        layer.to(dev)
        attn = layer.attn
        if not is_gla_attention(attn):
            raise NotImplementedError(f"layer {li}: {type(attn).__name__} is not a Gated Linear Attention layer")
        names = {s: prefix + f"attn.{s}_proj" for s in projs}
        X_t = layer.attn_norm(hs_t)
        timer.lap("propagation")
        target = _windows_readout(attn, X_t)
        timer.lap("construction" if gla or exact else "measure")
        # The teacher's own keys, values and gates stream the reference state S*_t (state term, state MSE).
        teacher_q, *teacher_state = _all_streams(attn, X_t)
        q_energy = _teacher_query_energy(teacher_q, reduce)  # <||q*_t||^2> per query head
        del teacher_q
        timer.lap("construction" if state else "measure")
        record = dict(layer=li, mode=settings.mode)
        if li == 0:
            record["mapping_error"] = _all_reduce_max(check_readout_mapping(attn, X_t), dpc, dev)
            if not record["mapping_error"] <= 1e-3:
                raise RuntimeError(f"chunked GLA readout differs from the pair sum by {record['mapping_error']:.2e}")
            timer.lap("measure")
        fp = {side: getattr(attn, f"{side}_proj").weight.detach().clone() for side in projs}
        _forward_all(layer, hs_t, args, kwargs, dev)
        timer.lap("propagation")

        _load_student(layer, prefix, saved, dev)
        X_s = layer.attn_norm(hs_s)
        timer.lap("propagation")
        q_side, bounds = _side_from_checkpoint(attn.q_proj, quantizers[names["q"]], saved[names["q"] + ".weight"],
                                               attn.num_heads, attn.head_k_dim, None, dev)
        k_side, k_bounds = _side_from_checkpoint(attn.k_proj, quantizers[names["k"]], saved[names["k"] + ".weight"],
                                                 attn.num_kv_heads, attn.head_k_dim, None, dev)
        if bounds != k_bounds:
            raise ValueError(f"{names['q']} and {names['k']} use different code ranges {bounds} / {k_bounds}")
        q_side.storage_dtype = saved[names["q"] + ".weight"].dtype
        k_side.storage_dtype = saved[names["k"] + ".weight"].dtype
        v_side = None
        if use_v:  # v_proj rows: value coordinate p of KV head g is row g * head_v_dim + p
            v_side, v_bounds = _side_from_checkpoint(attn.v_proj, quantizers[names["v"]],
                                                     saved[names["v"] + ".weight"], attn.num_kv_heads,
                                                     attn.head_v_dim, None, dev)
            if v_bounds != bounds:
                raise ValueError(f"{names['v']} uses the code range {v_bounds}, q/k use {bounds}")
            v_side.storage_dtype = saved[names["v"] + ".weight"].dtype
        sides = {"q": q_side, "k": k_side, "v": v_side}
        start_codes = {s: sides[s].W_int.clone() for s in projs}
        timer.lap("construction")
        record["calib_readout_mse_before"] = readout_mse(attn, X_s, target, reduce=reduce)
        record["calib_postnorm_relative_error_before"] = postnorm_relative_error(attn, X_s, target, reduce=reduce)
        err, ref, entries = state_mse(attn, X_s, teacher_state, reduce=reduce)
        record["calib_state_mse_before"], record["calib_state_relative_error_before"] = err / entries, _ratio(err, ref)
        timer.lap("measure")
        H = dXXT = None
        if not gla and not exact:
            d = X_s.shape[-1]
            H = torch.zeros(d, d, device=dev)
            dXXT = torch.zeros(d, d, device=dev)
            n_local = accumulate_hessian_(H, 0, X_s.reshape(-1, d), dXXT=dXXT, fp_inp=X_t.reshape(-1, d).t())
            dpc.merge_hessian_(H, dXXT, n_local, device=dev)  # global token-weighted H / dXXT (no-op single GPU)
            mem.probe()
            timer.lap("construction")

        if gla:
            v, glog = _student_streams(attn, X_s)
            mu = rmsnorm_weights(target, attn.output_norm_eps, reduce) if settings.weighting == "rmsnorm" else None
            norm_w = attn.output_norm_weight
            # The output RMSNorm (post-norm metric / diagnostics) and the global teacher query energy (post-norm
            # state term: the probe energy u_p; already summed over ranks).
            data = GLAReadoutData(X_s, v, glog, target, float(attn.scale), mu, norm_eps=attn.output_norm_eps,
                                  norm_weight=None if norm_w is None else norm_w.detach().float(),
                                  teacher_q_energy=q_energy)
            lam = None
            if state:
                data.teacher_k, data.teacher_v, data.teacher_glog = teacher_state
                lam, record["state"] = _state_lambda(attn, q_energy, settings, metric)
            timer.lap("construction")
            opts = dict(min_int=bounds[0], max_int=bounds[1], radius=settings.radius, num_sweeps=settings.rounds,
                        tau=settings.tau, verify=settings.verify, bound_factor=settings.bound_factor,
                        chunk=settings.chunk, dtype=getattr(torch, settings.solver_dtype), mem_probe=mem.probe,
                        state_lambda=lam, reduce=reduce, backend=settings.greedy_backend, readout_metric=metric)
            if use_v:  # K -> V -> Q: the kernel refines v_proj's codes too (calibration windows are unpadded)
                opts.update(v_side=v_side, v_block=settings.v_block)
            if budgets is None:
                res = gla_readout_refine(q_side, k_side, data, order=settings.order, **opts)
            else:
                res = _budgeted_readout(q_side, k_side, data, budgets[li], settings, opts, tau_ratio)
            timer.lap("refine")
            for name, value in res["timers"].items():
                kernel_timers[name] = kernel_timers.get(name, 0.0) + value
            for side in projs:
                side_s[side] += sum(v for k, v in res["timers"].items() if k.startswith(side + "_"))
            record.update(kernel={k: res[k] for k in ("objective", "strategy", "num_sweeps", "order", "v_block",
                                                       "loss_before",
                                                       "loss_after", "sides", "stats", "timers", "seconds", "C",
                                                       "budget", "tau", "state_lambda", "readout_loss_before",
                                                       "readout_loss_after", "state_loss_before", "state_loss_after",
                                                       "state_mse_before", "state_mse_after", "greedy_backend",
                                                       "greedy_backend_notes", "readout_metric",
                                                       "postnorm_mse_before", "postnorm_mse_after",
                                                       "state_probe_unit") if k in res})
            if mu is not None:
                record["weighting"] = dict(kind=settings.weighting, eps=attn.output_norm_eps,
                                           mu_max=float(mu.max()), mu_min=float(mu.min()))
            del data, v, glog, mu
        elif exact:
            v, glog = _student_streams(attn, X_s)
            norm_w = attn.output_norm_weight
            data = GLAExactData(X_s, v, glog, target, float(attn.scale), attn.output_norm_eps,
                                None if norm_w is None else norm_w.detach().float())
            timer.lap("construction")
            res = refine_gla_exact(q_side, k_side, data, min_int=bounds[0], max_int=bounds[1], radius=settings.radius,
                                   rounds=settings.rounds, order=settings.order, tau=settings.tau,
                                   deploy_dtype=getattr(torch, settings.solver_dtype), audit=settings.exact_audit,
                                   tile_bytes=settings.exact_tile_bytes, log=log, mem_probe=mem.probe)
            timer.lap("refine")
            for name in ("audit", "measure"):  # the oracle and the final loss are not refinement work
                moved = res["audit"]["seconds"] if name == "audit" else res["measure_s"]
                timer.totals["refine"] -= moved
                timer.totals[name] = timer.totals.get(name, 0.0) + moved
            for side in "qk":
                side_s[side] += res["side_s"][side]
            record["exact"] = res
            del data, v, glog
        else:
            # Each projection on its own objective (same inputs X_s, so the same H / dXXT); kvq: k, v, then q.
            for side_name in (settings.order if use_v else projs):
                record[f"{side_name}_moves"] = _greedy_requant(sides[side_name], fp[side_name], H, dXXT, bounds,
                                                               settings)
                timer.lap(f"{side_name}_refine")
            del H, dXXT
        if dpc.enabled:
            record["rank_code_mismatches"] = _sync_codes([sides[s] for s in projs], dpc, dev)
            if record["rank_code_mismatches"]:
                log(f"layer {li}: WARNING {record['rank_code_mismatches']} codes differed between ranks; "
                    "rank 0's codes are kept")
        for side_name in projs:
            name = names[side_name]
            W_new = sides[side_name].dequant(torch.float32).to(saved[name + ".weight"].dtype)
            getattr(attn, f"{side_name}_proj").weight.data.copy_(W_new.float())
            updates[name + ".weight"] = W_new.cpu()
        record["code_changes"] = {s: int((sides[s].W_int != start_codes[s]).sum()) for s in projs}
        timer.lap("write_back")
        record["calib_readout_mse_after"] = readout_mse(attn, X_s, target, reduce=reduce)
        record["calib_postnorm_relative_error_after"] = postnorm_relative_error(attn, X_s, target, reduce=reduce)
        err, ref, entries = state_mse(attn, X_s, teacher_state, reduce=reduce)
        record["calib_state_mse_after"], record["calib_state_relative_error_after"] = err / entries, _ratio(err, ref)
        timer.lap("measure")
        del X_t, X_s, target, q_side, k_side, v_side, sides, fp, teacher_state
        _forward_all(layer, hs_s, args, kwargs, dev)
        layer.to("cpu")
        mem.probe()
        timer.lap("propagation")
        per_layer.append(record)
        taus = ""
        if budgets is not None:
            found = record["kernel"]["budget"]
            taus = " | budget " + " ".join(f"{s}:{found[s]['budget']}->{found[s]['code_changes']} "
                                           f"(tau {found[s]['tau']:.3g}, {len(found[s]['trials'])} trials)"
                                           for s in settings.order)
        lam_note = ""
        if state:
            lam_note = " | lambda " + ",".join(f"{x:.3g}" for x in record["state"]["lambda_per_kv_head"])
            if "eta_per_kv_head" in record["state"]:
                lam_note += " (eta " + ",".join(f"{x:.3g}" for x in record["state"]["eta_per_kv_head"]) + ")"
            else:
                lam_note += f" ({metric})"
        exact_note = ""
        if exact:
            ex = record["exact"]
            exact_note = (f" | rescored/visit q {ex['stats']['q']['mean_rescored_per_visit']:.3f} "
                          f"k {ex['stats']['k']['mean_rescored_per_visit']:.3f} "
                          f"all {ex['overall']['mean_rescored_per_visit']:.3f}")
            if settings.exact_audit:
                au = ex["audit"]
                exact_note += f" | audit visits {au['visits']} mismatches {au['mismatches']}"
        log(f"layer {li:2d}: calib readout MSE {record['calib_readout_mse_before']:.5e} -> "
            f"{record['calib_readout_mse_after']:.5e} | calib post-norm rel "
            f"{record['calib_postnorm_relative_error_before']:.5e} -> "
            f"{record['calib_postnorm_relative_error_after']:.5e} | calib state MSE "
            f"{record['calib_state_mse_before']:.5e} -> "
            f"{record['calib_state_mse_after']:.5e}{lam_note} | code changes "
            + " ".join(f"{s}{record['code_changes'][s]}" for s in projs)
            + f" | {timer.timed_total:.1f}s" + taus + exact_note
            + (" | " + " ".join(f"{k}={v:.1f}" for k, v in record["kernel"]["timers"].items()) if gla else ""))
    mem.stop()

    totals = dict(timer.totals)
    if not gla and not exact:
        side_s = {s: totals.get(f"{s}_refine", 0.0) for s in projs}
    refine_keys = ("construction", "refine", "q_refine", "k_refine", "v_refine", "write_back")
    refinement_s = sum(totals.get(k, 0.0) for k in refine_keys)
    ranks = all_gather_objects(dict(  # [this rank] single-process
        rank=dpc.rank, device=str(dev), calibration_windows=len(shard),
        calibration_tokens=int(hs_t.shape[0] * hs_t.shape[1]), refinement_s=refinement_s,
        end_to_end_s=timer.timed_total, wall_s=sum(totals.values()),
        peak_allocated_bytes=mem.peak if dev.type != "cpu" else None,
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved(dev)) if dev.type == "cuda" else None))

    def _max(key):
        values = [r[key] for r in ranks if r[key] is not None]
        return max(values) if values else None

    result = dict(
        mode=settings.mode,
        strategy=GLA_STRATEGY,
        readout_metric=metric,
        settings=asdict(settings),
        device=str(dev),
        source_checkpoint=str(ckpt_dir),
        source_sha256=checkpoint_sha256(ckpt_dir),
        layers_refined=n_layers,
        refinement_s=refinement_s,
        refinement_breakdown_s=dict(
            construction=totals.get("construction", 0.0),
            **{s: side_s[s] for s in projs},
            kernel_other=(totals.get("refine", 0.0) - sum(side_s.values())) if gla or exact else 0.0,
            write_back=totals.get("write_back", 0.0),
        ),
        refinement_definition=(
            "construction (gla_readout_mse / gla_state_surrogate: teacher readout target, student values / gates, "
            "grids, and for gla_state_surrogate the teacher's key / value / gate streams; independent: grids, H and "
            "dXXT) + per-side solve (gla_readout_mse / gla_state_surrogate: statistics construction + greedy steps "
            "+ residual refresh + verification, summed over every budget-search trial; independent: ReQuant's "
            "parallel greedy descent; gla_exact_postnorm: anchors, deployed-arithmetic bounds, Q directions, K "
            "tiles, cached scoring, decisions, deployed rescoring and incumbent refreshes, cache updates) + kernel "
            "setup / resync + write-back; excludes the shared stream capture / propagation, all measurements and "
            "the gla_exact_postnorm audit oracle (audit_s)"),
        audit_s=totals.get("audit", 0.0),
        exact_summary=_exact_summary(per_layer) if exact else None,
        kernel_timers_s=kernel_timers if gla else None,
        shared_stream_s=dict(capture=totals.get("capture", 0.0), propagation=totals.get("propagation", 0.0)),
        measurement_s=totals.get("measure", 0.0),
        end_to_end_s=timer.timed_total,
        phase_s=totals,
        peak_allocated_bytes=mem.peak if dev.type != "cpu" else None,
        start_allocated_bytes=mem.start_bytes,
        peak_method="cuda max_memory_allocated" if dev.type == "cuda" else
        (f"mps current_allocated_memory sampled every {mem_poll_s * 1e3:.0f} ms + probes" if dev.type == "mps"
         else "not applicable: CPU run; no accelerator memory measured"),
        calibration_tokens=sum(r["calibration_tokens"] for r in ranks),
        calibration_sha256=token_windows_sha256(batches),
        data_parallel=dict(
            world_size=dpc.world_size,
            backend=_backend(dpc),
            definition=("per rank: refinement_s / end_to_end_s as above, wall_s including measurements, peak "
                        "allocated / reserved bytes of its device; top-level timings and peak are rank 0's"),
            max_refinement_s=_max("refinement_s"), max_end_to_end_s=_max("end_to_end_s"), max_wall_s=_max("wall_s"),
            max_peak_allocated_bytes=_max("peak_allocated_bytes"), max_peak_reserved_bytes=_max("peak_reserved_bytes"),
            rank_code_mismatches=sum(layer.get("rank_code_mismatches", 0) for layer in per_layer),
            ranks=ranks),
        budget_source=settings.budget,
        solver_dtype=settings.solver_dtype if gla or exact else "float32",
        runtime=runtime_metadata(dev),
        per_layer=per_layer,
    )
    if out_dir is not None:
        result["output_checkpoint"] = str(out_dir)
    if out_dir is not None and dpc.is_main:
        save_refined_checkpoint(ckpt_dir, out_dir, updates)
        result["output_sha256"] = checkpoint_sha256(out_dir)
        with open(Path(out_dir) / "gla_qk_refinement.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    if dpc.enabled:
        barrier()  # the output exists before any rank returns
    return result


def _exact_summary(per_layer: List[dict]) -> dict:
    """Audit and rescoring totals of ``gla_exact_postnorm`` over the refined layers."""
    out = dict(audit=dict(enabled=False, visits=0, mismatches=0, decision_mismatches=0, code_mismatches=0,
                          oracle_forwards=0, incumbent_checks=0, incumbent_loss_mismatches=0, first_mismatch=None,
                          visits_by_side={"q": 0, "k": 0}, mismatches_by_side={"q": 0, "k": 0}, seconds=0.0))
    sides = {s: dict(visits=0, rescored=0, distinct_nonzero=0, commits=0, case1=0, case2=0, case3=0,
                     candidate_forwards=0, refresh_forwards=0, max_rescored=0) for s in "qk"}
    for layer in per_layer:
        ex = layer["exact"]
        au = ex["audit"]
        a = out["audit"]
        a["enabled"] = a["enabled"] or au["enabled"]
        for key in ("visits", "mismatches", "decision_mismatches", "code_mismatches", "oracle_forwards",
                    "incumbent_checks", "incumbent_loss_mismatches", "seconds"):
            a[key] += au[key]
        for s in "qk":
            a["visits_by_side"][s] += au["visits_by_side"][s]
            a["mismatches_by_side"][s] += au["mismatches_by_side"][s]
            for key in sides[s]:
                if key == "max_rescored":
                    sides[s][key] = max(sides[s][key], ex["stats"][s][key])
                else:
                    sides[s][key] += ex["stats"][s][key]
        if a["first_mismatch"] is None and au["first_mismatch"] is not None:
            a["first_mismatch"] = dict(au["first_mismatch"], layer=layer["layer"])
    for s in "qk":
        v = sides[s]["visits"]
        sides[s]["mean_rescored_per_visit"] = sides[s]["rescored"] / v if v else 0.0
    visits = sum(sides[s]["visits"] for s in "qk")
    rescored = sum(sides[s]["rescored"] for s in "qk")
    out.update(stats=sides, overall=dict(visits=visits, rescored=rescored,
                                         mean_rescored_per_visit=rescored / visits if visits else 0.0))
    return out


@torch.no_grad()
def heldout_gla_metrics(fp_model_path: str, ckpt_dir: str, windows, device: str, *, max_layers=None,
                        saved: Optional[Dict[str, torch.Tensor]] = None) -> dict:
    """Per-layer fidelity of ``ckpt_dir`` (or of the tensors ``saved``) vs the FP model on held-out windows.

    Teacher and student hidden states are propagated block by block, each
    through its own weights. Per layer, with ``o`` the pre-normalization head
    readout:

    * before the RMSNorm: the head-output MSE (Eq. 1 with ``mu = 1``: mean
      over windows, tokens, heads and value channels of ``||o* - o||^2``) and
      its value relative to ``||o*||^2``;
    * after the RMSNorm: the MSE ``||n(o) - n(o*)||^2 / elements`` (same
      element count as before the norm) and ``||n(o) - n(o*)||^2 /
      ||n(o*)||^2`` with ``n`` the per-head output RMSNorm (affine weight
      included, output gate excluded);
    * the attention block's output error after the per-head norm, output gate
      and ``o_proj`` (``||A - A*||^2 / ||A*||^2``);
    * the recurrent state (Eq. 2 of the state surrogate, ``mu = 1``): the
      per-entry MSE ``sum_t ||S*_t - S_t||_F^2 / (windows T Hk dk dv)`` and
      its value relative to ``||S*_t||_F^2``, teacher and student states each
      streamed from their own keys, values and gates.

    Pooled values sum errors and references over layers (the pre-norm ones are
    dominated by the layers with the largest readouts); ``*_mean_over_layers``
    average the per-layer relative errors.
    """
    from transformers import AutoModelForCausalLM

    dev = torch.device(device)
    model = AutoModelForCausalLM.from_pretrained(fp_model_path, dtype=torch.float32)
    model.eval()
    model.config.use_cache = False
    analyzer = ModelAnalyzer(model)
    saved = load_checkpoint_tensors(ckpt_dir) if saved is None else saved
    seqlen = int(windows[0].shape[1])
    hs_t, hs_s, context = _capture_streams(model, analyzer, windows, seqlen, dev, saved)
    mse, rel, norm_rel, norm_mse, out_rel, sums, state_mse_l, state_rel = [], [], [], [], [], [], [], []
    total_err = total_ref = total_norm_err = total_norm_ref = total_out_err = total_out_ref = 0.0
    total_s_err = total_s_ref = 0.0
    count = s_count = 0
    for li, layer in enumerate(analyzer.get_layers()):
        if max_layers is not None and li >= max_layers:
            break
        args, kwargs = context.resized(li, 1)
        prefix = f"{analyzer.block_path}.{li}."
        layer.to(dev)
        attn = layer.attn
        X_t = layer.attn_norm(hs_t)
        o_t = _windows_readout(attn, X_t)
        _, *teacher_state = _all_streams(attn, X_t)
        A_t = torch.cat([attn.finish(o_t[s:s + 4], X_t[s:s + 4]) for s in range(0, X_t.shape[0], 4)])
        _forward_all(layer, hs_t, args, kwargs, dev)
        _load_student(layer, prefix, saved, dev)
        X_s = layer.attn_norm(hs_s)
        o_s = _windows_readout(attn, X_s)
        A_s = torch.cat([attn.finish(o_s[s:s + 4], X_s[s:s + 4]) for s in range(0, X_s.shape[0], 4)])
        err, ref = _sq(o_s - o_t), _sq(o_t)
        norm_err = norm_ref = 0.0
        for s in range(0, o_t.shape[0], 4):
            n_t, n_s = attn.output_norm(o_t[s:s + 4]), attn.output_norm(o_s[s:s + 4])
            norm_err, norm_ref = norm_err + _sq(n_s - n_t), norm_ref + _sq(n_t)
        out_err, out_ref = _sq(A_s - A_t), _sq(A_t)
        s_err, s_ref, s_n = state_mse(attn, X_s, teacher_state)
        state_mse_l.append(s_err / s_n)
        state_rel.append(_ratio(s_err, s_ref))
        total_s_err, total_s_ref, s_count = total_s_err + s_err, total_s_ref + s_ref, s_count + s_n
        n = o_t.numel()
        mse.append(err / n)
        rel.append(err / ref)
        norm_rel.append(norm_err / norm_ref)
        norm_mse.append(norm_err / o_t.numel())
        out_rel.append(out_err / out_ref)
        sums.append(dict(readout_error_squared_sum=err, teacher_readout_squared_sum=ref, elements=n,
                         postnorm_error_squared_sum=norm_err, teacher_postnorm_squared_sum=norm_ref,
                         output_error_squared_sum=out_err, teacher_output_squared_sum=out_ref,
                         state_error_squared_sum=s_err, teacher_state_squared_sum=s_ref, state_entries=s_n))
        total_err, total_ref, total_out_err, total_out_ref = (total_err + err, total_ref + ref,
                                                              total_out_err + out_err, total_out_ref + out_ref)
        total_norm_err, total_norm_ref = total_norm_err + norm_err, total_norm_ref + norm_ref
        count += n
        del X_t, X_s, o_t, o_s, A_t, A_s, teacher_state
        _forward_all(layer, hs_s, args, kwargs, dev)
        layer.to("cpu")
    return dict(
        heldout_head_output_mse=total_err / count,
        heldout_head_output_mse_mean_over_layers=sum(mse) / len(mse),
        heldout_head_output_relative_error=total_err / total_ref,
        heldout_head_output_relative_error_mean_over_layers=sum(rel) / len(rel),
        heldout_postnorm_readout_mse=total_norm_err / count,
        heldout_postnorm_readout_relative_error=total_norm_err / total_norm_ref,
        heldout_postnorm_readout_relative_error_mean_over_layers=sum(norm_rel) / len(norm_rel),
        heldout_attention_output_relative_error=total_out_err / total_out_ref,
        heldout_state_mse=total_s_err / s_count,
        heldout_state_mse_mean_over_layers=sum(state_mse_l) / len(state_mse_l),
        heldout_state_relative_error=_ratio(total_s_err, total_s_ref),
        heldout_state_relative_error_mean_over_layers=sum(state_rel) / len(state_rel),
        per_layer_state_mse=state_mse_l, per_layer_state_relative_error=state_rel,
        per_layer_head_output_mse=mse, per_layer_head_output_relative_error=rel,
        per_layer_postnorm_readout_relative_error=norm_rel, per_layer_postnorm_readout_mse=norm_mse,
        per_layer_attention_output_relative_error=out_rel, per_layer_sums=sums,
        metric=("head-output MSE: sum_layer,window,token,head,channel (o_student - o_teacher)^2 / element count, "
                "pre-normalization readout, each side on its own propagated stream; post-norm readout: per-head "
                "RMSNorm with its affine weight, without the output gate; attention output: after per-head RMSNorm, "
                "swish output gate and o_proj; recurrent state: sum_layer,window,token,KV head ||S*_t - S_t||_F^2 / "
                "state entries, S_t = diag(alpha_t) S_(t-1) + k_t v_t^T streamed from each side's own k, v, gates"),
        heldout_sha256=token_windows_sha256(windows),
        heldout_tokens=int(hs_t.shape[0] * hs_t.shape[1]),
    )
