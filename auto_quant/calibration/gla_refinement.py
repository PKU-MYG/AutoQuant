"""Q/K code refinement of a saved Gated Linear Attention (GLA) checkpoint.

Starts from a fake-quant GLA checkpoint written by ``scripts/run_quantization.py``
with ``--disk-layerwise`` (its ``quantizers.pt`` keeps the fixed scales and
zero-points). Only the integer codes of every ``attn.q_proj`` / ``attn.k_proj``
move, on their fixed grids; every other tensor is copied unchanged. Both arms
see the same calibration windows, the same student inputs and the same
starting codes:

* ``independent`` - the original ReQuant Phase-2 solve on ``q_proj`` and
  ``k_proj`` separately, as the pipeline's deferred job runs it (undamped
  ``H = (2/N) X X^T`` of the student inputs, the activation-mismatch term
  ``dXXT``, act-order column order, ReQuant's ``num_sweeps`` / ``beta`` /
  ``min_gain_eps``).
* ``gla_readout_mse`` - one sweep of :mod:`auto_quant.kernels.gla_readout`:
  every code is chosen by the exact change of the teacher-student
  pre-normalization head-readout MSE (current student K scores Q, current
  student Q scores K) and committed only when it lowers the MSE by more than
  ``tau``. ``weighting="rmsnorm"`` weights every (token, head) by
  ``mu = d_v / (||o*||^2 + d_v eps)`` (mean 1 per layer; ``eps`` of the
  per-head output RMSNorm), the first-order weight of an error after that
  norm.
* ``gla_state_surrogate`` - the same sweep on the recurrent-state surrogate
  ``J_lambda = <lambda ||S*_t - S_t||_F^2 + ||o*_t - o_t||^2>`` (spec "A
  recurrent-state objective for discrete Q/K refinement in GLA", Eq. 7): Q
  visits are scored with the current K by the readout term (the state does
  not depend on Q), K visits with the current Q by the readout and the state
  row they write (teacher state streamed from the teacher's own keys, values
  and gates). ``state_lambda`` sets ``lambda`` directly; ``state_eta`` sets
  ``lambda_p = eta rho^2 <||q*_t||^2> / d_k`` per KV head (teacher queries,
  averaged over the query heads sharing it).
* ``requant_sweep`` - ReQuant's per-projection objective (as ``independent``)
  run as one sweep in the readout solver's coordinate order, with the same
  candidates and stored-weight displacements
  (:func:`~auto_quant.kernels.gla_readout.requant_sweep`). It is the reference
  arm of the matched-budget comparison.

``budget`` (``gla_readout_mse`` / ``requant_sweep``): a refinement JSON (this
module's ``gla_qk_refinement.json``) whose per-layer ``code_changes`` become
per-layer, per-side code-change targets. Each side then runs one sweep per
trial threshold, and ``tau`` is searched (bracketing, then log-log
interpolation) until the side changes its target number of codes within
``budget_rtol``; the closest trial is kept. The search seeds each layer with
the previous layer's ``tau`` relative to its loss.

Data parallel (``dpc``, e.g. ``torchrun --nproc_per_node 4``): rank 0 builds
the global calibration windows and broadcasts them; each rank captures and
propagates a contiguous shard (``DPContext.shard``) on its own GPU. Every
statistic that sums over tokens is summed over ranks before it is used: the
ReQuant Hessians ``H`` / ``dXXT`` (token-weighted merge, as the pipeline's
drivers), the sweep kernel's ``C``, ``G``, ``H``, losses, block checks and
state sums (its ``reduce``), the ``rmsnorm`` weight mean, the teacher query
energy of ``state_eta`` and every reported calibration MSE. Every rank then
takes the same decisions in the same visit order, so the objective, update
order, verification and calibration data are those of the single-GPU run (up
to floating-point summation order); codes are compared across ranks after
every layer (``rank_code_mismatches``, 0 expected; rank 0's codes are kept).
Rank 0 writes the checkpoint and JSON, which add per-rank runtime and peak
memory (``data_parallel``). Without a process group (world size 1) nothing
changes.

Teacher (FP) and student (checkpoint, refined so far) hidden states are
carried block by block. Timings separate the shared stream work (capture and
block propagation, identical for both arms) from each arm's refinement:
statistics construction, per-side solve (for ``gla_readout_mse`` split into
Gram construction, visits, residual refresh and verification) and write-back.
Measurements (calibration readout MSE before / after, the mapping check, the
optional matched-trace comparison) are excluded from the refinement time.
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
    _independent_requant,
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
    GLA_STATE_OBJECTIVE,
    GLAReadoutData,
    GLAReadoutRefiner,
    ReconstructionReference,
    gla_chunk_readout,
    gla_readout_refine,
    is_diagnostic_timer,
    reference_readout,
    requant_sweep,
    state_error_sums,
    stored_weights,
)
from auto_quant.kernels.hessian import accumulate_hessian_
from auto_quant.kernels.qk_refine import GLA_QK_OBJECTIVE, resolve_gla_options
from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.modeling.gla import is_gla_attention
from auto_quant.utils.distributed import DPContext, all_gather_objects, barrier, broadcast_object, broadcast_tensor_

GLA_REFINE_MODES = ("independent", GLA_QK_OBJECTIVE, GLA_STATE_OBJECTIVE, "requant_sweep")
#: Modes run by the sweep kernel (:class:`~auto_quant.kernels.gla_readout.GLAReadoutRefiner`).
GLA_SWEEP_MODES = (GLA_QK_OBJECTIVE, GLA_STATE_OBJECTIVE)
#: Loss weights of ``gla_readout_mse``: none (Eq. 1 with ``mu = 1``) or the first-order RMSNorm weights.
GLA_WEIGHTINGS = ("none", "rmsnorm")


@dataclass
class GLARefineSettings:
    mode: str = GLA_QK_OBJECTIVE
    radius: int = 2
    """Largest integer step of one move (ReQuant ``num_candidates``)."""
    rounds: int = 4
    """``independent`` only: ReQuant ``num_sweeps`` per projection (``gla_readout_mse`` runs one sweep)."""
    beta: float = 0.3
    """``independent``: ReQuant activation-mismatch weight (also the comparison reference's)."""
    min_gain_eps: float = 0.2
    """``independent`` only: ReQuant relative acceptance threshold."""
    act_order: bool = True
    """``independent`` only: sweep columns by descending ``diag(H)`` like the pipeline's jobs."""
    block: int = 256
    """``gla_readout_mse``: columns per statistics block (and per ``verify="block"`` check)."""
    order: str = DEFAULT_GLA_ORDER
    tau: float = 0.0
    verify: str = DEFAULT_GLA_VERIFY
    bound_factor: float = DEFAULT_BOUND_FACTOR
    chunk: int = DEFAULT_STAT_CHUNK
    audit: int = 0
    """``gla_readout_mse``: visits per side and layer whose model ``dL`` is compared with the deployed forward."""
    compare: bool = False
    """``gla_readout_mse``: also score ReQuant's objective at every visit from the solver's state."""
    weighting: str = "none"
    """``gla_readout_mse``: ``none`` or ``rmsnorm`` (``mu = d_v / (||o*||^2 + d_v eps)`` per token and head, mean 1)."""
    budget: Optional[str] = None
    """Sweep modes / ``requant_sweep``: refinement JSON whose per-layer ``code_changes`` are the targets."""
    state_lambda: Optional[float] = None
    """``gla_state_surrogate``: the state weight ``lambda`` of ``J_lambda`` (same for every layer and KV head)."""
    state_eta: Optional[float] = None
    """``gla_state_surrogate``: ``lambda_p = eta rho^2 <||q*||^2> / d_k`` per layer and KV head instead."""
    budget_rtol: float = 0.03
    """Relative tolerance of a matched code-change count (at least 10 codes)."""
    budget_max_trials: int = 16
    """Sweeps tried per layer and side before the closest one is kept."""
    solver_dtype: str = "float32"
    """Sweep modes: working precision of the kernel (``float64`` for exact single- vs multi-GPU checks)."""
    nsamples: int = 16
    seqlen: int = 1024
    seed: int = 0
    dataset: str = "wikitext2"
    dataset_root: Optional[str] = None
    calibration_file: Optional[str] = None


def _check_settings(s: GLARefineSettings) -> None:
    if s.mode not in GLA_REFINE_MODES:
        raise ValueError(f"mode must be one of {GLA_REFINE_MODES}; got {s.mode!r}")
    if s.mode in GLA_SWEEP_MODES:
        resolve_gla_options(GLA_QK_OBJECTIVE, order=s.order, tau=s.tau, verify=s.verify, bound_factor=s.bound_factor)
    if s.mode == GLA_STATE_OBJECTIVE:
        if (s.state_lambda is None) == (s.state_eta is None):
            raise ValueError(f"mode {GLA_STATE_OBJECTIVE!r} needs exactly one of state_lambda / state_eta")
        value = float(s.state_lambda if s.state_lambda is not None else s.state_eta)
        if not (math.isfinite(value) and value >= 0):
            raise ValueError(f"state_lambda / state_eta must be finite and >= 0; got {value}")
        if s.verify == "code" or s.audit:
            raise ValueError(f"mode {GLA_STATE_OBJECTIVE!r} supports verify 'block' / 'none' without audit "
                             "(code verification and audits re-score the readout only)")
    elif s.state_lambda is not None or s.state_eta is not None:
        raise ValueError(f"state_lambda / state_eta apply only to mode {GLA_STATE_OBJECTIVE!r}")
    if s.radius < 1 or s.block < 1 or s.chunk < 1 or s.rounds < 1:
        raise ValueError("radius, block, chunk and rounds must be >= 1")
    if s.weighting not in GLA_WEIGHTINGS:
        raise ValueError(f"weighting must be one of {GLA_WEIGHTINGS}; got {s.weighting!r}")
    if s.weighting != "none" and s.mode != GLA_QK_OBJECTIVE:
        raise ValueError(f"weighting applies only to mode {GLA_QK_OBJECTIVE!r}")
    if s.budget is not None and s.mode == "independent":
        raise ValueError(f"budget applies only to modes {GLA_SWEEP_MODES} and 'requant_sweep'")
    if s.mode == "requant_sweep" and (s.compare or s.audit):
        raise ValueError(f"compare / audit apply only to modes {GLA_SWEEP_MODES}")
    if s.order not in ("qk", "kq"):
        raise ValueError(f"order must be 'qk' or 'kq'; got {s.order!r}")
    if not (s.budget_rtol > 0 and s.budget_max_trials >= 1):
        raise ValueError("budget_rtol must be > 0 and budget_max_trials >= 1")
    if not (math.isfinite(s.tau) and s.tau >= 0):
        raise ValueError(f"tau must be finite and >= 0; got {s.tau}")
    if s.solver_dtype not in ("float32", "float64"):
        raise ValueError(f"solver_dtype must be 'float32' or 'float64'; got {s.solver_dtype!r}")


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
    """Per-layer code-change targets ``[{"q": n, "k": n}, ...]`` from a refinement JSON."""
    with open(path, encoding="utf-8") as f:
        record = json.load(f)
    layers = record.get("per_layer")
    if not layers or any("code_changes" not in layer for layer in layers):
        raise ValueError(f"{path}: expected a refinement JSON with per_layer[*].code_changes")
    return [{side: int(layer["code_changes"][side]) for side in "qk"} for layer in layers]


def search_tau(trial: Callable[[float], tuple], budget: int, tau0: float, *, rtol: float = 0.03,
               max_trials: int = 16):
    """``tau`` whose single sweep changes ``budget`` codes within ``rtol`` (at least 10 codes).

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
    """A sweep mode with per-side code-change targets: one single-side sweep per trial ``tau``.

    Sides run in ``settings.order``; the second side scores against the first
    side's kept codes. The result has the kernel's keys (``timers`` and
    ``seconds`` sum every trial, the search being part of the method) plus
    ``budget`` (per side: target, kept ``tau``, changed codes, trials).
    """
    chosen, runs, search = {}, [], {}
    for side in settings.order:
        sd = q_side if side == "q" else k_side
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
    rows = [row for side in order for row in chosen[side].get("audit_rows", [])]
    errors = [row["error"] / row["eps"] for row in rows if row["eps"] > 0]
    out = dict(
        objective=chosen[order[0]]["objective"], order=order, tau={side: search[side]["tau"] for side in order},
        verify=chosen[order[0]]["verify"], loss_before=chosen[order[0]]["loss_before"],
        loss_after=chosen[order[-1]]["loss_after"],
        sides=[entry for side in order for entry in chosen[side]["sides"]],
        stats={side: chosen[side]["stats"][side] for side in order}, timers=timers,
        seconds=sum(res["seconds"] for res in runs), C=chosen[order[0]]["C"],
        audit=dict(rows=len(rows), max_error=max((row["error"] for row in rows), default=0.0),
                   max_error_over_eps=max(errors, default=0.0),
                   exceed=sum(1 for row in rows if row["error"] > row["eps"])),
        audit_rows=rows, budget=search,
    )
    first, last = chosen[order[0]], chosen[order[-1]]
    if "state_lambda" in first:  # J = readout + state; the first side's run starts, the last side's run ends
        out.update(state_lambda=first["state_lambda"],
                   **{f"{key}_before": first[f"{key}_before"] for key in ("readout_loss", "state_loss", "state_mse")},
                   **{f"{key}_after": last[f"{key}_after"] for key in ("readout_loss", "state_loss", "state_mse")})
    if all("comparison" in chosen[side] for side in order):
        out["comparison"] = dict(chosen[order[0]]["comparison"],
                                 **{side: chosen[side]["comparison"][side] for side in order})
    return out


def _budgeted_requant(sd, W_fp, H, dXXT, bounds, settings: GLARefineSettings, budget: Optional[int],
                      ratio: Dict[str, Optional[float]], side: str) -> dict:
    """``requant_sweep`` of one side, at ``settings.tau`` or with ``tau`` searched to ``budget`` codes."""
    start = sd.W_int.clone()

    def trial(tau):
        sd.W_int.copy_(start)
        res = requant_sweep(sd, W_fp, H, dXXT, beta=settings.beta, min_int=bounds[0], max_int=bounds[1],
                            radius=settings.radius, tau=tau)
        codes = sd.W_int.clone()
        sd.W_int.copy_(start)
        return res["code_changes"], (codes, res)

    if budget is None:
        tau = settings.tau
        n, (codes, res) = trial(tau)
        hist = [(tau, n)]
    else:
        def cpu64(t):  # two-step move (MPS has no float64)
            return t.detach().to("cpu").to(torch.float64)

        e = cpu64(W_fp) - cpu64(stored_weights(sd, start))
        loss = float(((e @ cpu64(H)) * e).sum()) / e.shape[0]
        (tau, n, (codes, res)), hist = search_tau(trial, int(budget), _seed(ratio.get(side), loss),
                                                  rtol=settings.budget_rtol, max_trials=settings.budget_max_trials)
        if loss > 0 and tau > 0:
            ratio[side] = tau / loss
    sd.W_int.copy_(codes)
    return dict(res, tau=tau, budget=budget, trials=hist)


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
def check_readout_mapping(attn, X: torch.Tensor, prefix: int = 48) -> float:
    """Relative error of the chunked readout vs the explicit causal pair sum on a short prefix."""
    q, k, v, g = attn.streams(X[:1, :prefix], dtype=torch.float32)
    rep = attn.num_heads // attn.num_kv_heads
    k, v, g = (t.repeat_interleave(rep, dim=2) for t in (k, v, g))
    ref = reference_readout(*(t.to("cpu") for t in (q, k, v, g)), attn.scale)
    out = gla_chunk_readout(q, k, v, g, attn.scale).to("cpu").to(torch.float64)
    return float((out - ref).abs().max() / ref.abs().max().clamp_min(1e-30))


def _state_lambda(attn, q_energy: torch.Tensor, settings: GLARefineSettings):
    """``lambda`` per KV head of ``gla_state_surrogate`` and its record.

    ``unit_p = rho^2 <||q*_t||^2> / d_k`` (teacher queries of the heads reading
    KV head ``p``) is the weight at which the state term equals the readout
    error of isotropic queries with the teacher's mean energy; ``eta =
    lambda / unit`` is reported for either setting.
    """
    groups = attn.num_heads // attn.num_kv_heads
    per_kv = q_energy.view(attn.num_kv_heads, groups).mean(1)
    unit = [float(attn.scale) ** 2 * float(e) / attn.head_k_dim for e in per_kv]
    if settings.state_lambda is not None:
        lam = [float(settings.state_lambda)] * attn.num_kv_heads
    else:
        lam = [float(settings.state_eta) * u for u in unit]
    return lam, dict(source="state_lambda" if settings.state_lambda is not None else "state_eta",
                     lambda_per_kv_head=lam, eta_per_kv_head=[x / u if u > 0 else float("nan") for x, u in zip(lam, unit)],
                     query_unit_per_kv_head=unit, teacher_query_energy_per_head=[float(e) for e in q_energy])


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


def _to_np64(t: torch.Tensor):
    return t.detach().to("cpu").to(torch.float64).numpy()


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
    gla = settings.mode in GLA_SWEEP_MODES
    state = settings.mode == GLA_STATE_OBJECTIVE
    sweep = settings.mode == "requant_sweep"
    budgets = load_budget(settings.budget) if settings.budget else None
    tau_ratio: Dict[str, Optional[float]] = {"q": None, "k": None}  # budget search seed: tau / loss of the last layer
    dev = torch.device(device)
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
    mem = PeakMemory(dev, mem_poll_s)
    mem.start()
    timer.start()
    hs_t, hs_s, context = _capture_streams(model, analyzer, shard, settings.seqlen, dev, saved)
    timer.lap("capture")
    per_layer, updates = [], {}
    side_s = {"q": 0.0, "k": 0.0}
    kernel_timers: Dict[str, float] = {}
    for li in range(n_layers):
        args, kwargs = context.resized(li, 1)
        layer = layers[li]
        prefix = f"{analyzer.block_path}.{li}."
        layer.to(dev)
        attn = layer.attn
        if not is_gla_attention(attn):
            raise NotImplementedError(f"layer {li}: {type(attn).__name__} is not a Gated Linear Attention layer")
        names = {"q": prefix + "attn.q_proj", "k": prefix + "attn.k_proj"}
        X_t = layer.attn_norm(hs_t)
        timer.lap("propagation")
        target = _windows_readout(attn, X_t)
        timer.lap("construction" if gla else "measure")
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
        fp = {side: getattr(attn, f"{side}_proj").weight.detach().clone() for side in "qk"}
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
        start_codes = (q_side.W_int.clone(), k_side.W_int.clone())
        timer.lap("construction")
        record["calib_readout_mse_before"] = readout_mse(attn, X_s, target, reduce=reduce)
        err, ref, entries = state_mse(attn, X_s, teacher_state, reduce=reduce)
        record["calib_state_mse_before"], record["calib_state_relative_error_before"] = err / entries, _ratio(err, ref)
        timer.lap("measure")
        H = dXXT = None
        if not gla or settings.compare:
            d = X_s.shape[-1]
            H = torch.zeros(d, d, device=dev)
            dXXT = torch.zeros(d, d, device=dev)
            n_local = accumulate_hessian_(H, 0, X_s.reshape(-1, d), dXXT=dXXT, fp_inp=X_t.reshape(-1, d).t())
            dpc.merge_hessian_(H, dXXT, n_local, device=dev)  # global token-weighted H / dXXT (no-op single GPU)
            mem.probe()
        timer.lap("measure" if gla else "construction")

        if gla:
            v, glog = _student_streams(attn, X_s)
            mu = rmsnorm_weights(target, attn.output_norm_eps, reduce) if settings.weighting == "rmsnorm" else None
            data = GLAReadoutData(X_s, v, glog, target, float(attn.scale), mu)
            lam = None
            if state:
                data.teacher_k, data.teacher_v, data.teacher_glog = teacher_state
                lam, record["state"] = _state_lambda(attn, q_energy, settings)
            compare = None
            if settings.compare:
                compare = ReconstructionReference(_to_np64(fp["q"]), _to_np64(fp["k"]), _to_np64(H), _to_np64(dXXT),
                                                  beta=settings.beta)
                del H, dXXT
            timer.lap("construction")
            opts = dict(min_int=bounds[0], max_int=bounds[1], radius=settings.radius, block=settings.block,
                        tau=settings.tau, verify=settings.verify, bound_factor=settings.bound_factor,
                        chunk=settings.chunk, dtype=getattr(torch, settings.solver_dtype), audit=settings.audit,
                        audit_seed=li,
                        mem_probe=mem.probe, compare=compare, state_lambda=lam, reduce=reduce)
            if budgets is None:
                res = gla_readout_refine(q_side, k_side, data, order=settings.order, **opts)
            else:
                res = _budgeted_readout(q_side, k_side, data, budgets[li], settings, opts, tau_ratio)
            timer.lap("refine")
            diagnostic = sum(v for k, v in res["timers"].items() if is_diagnostic_timer(k))
            timer.totals["refine"] -= diagnostic  # audits / comparison are measurements
            timer.totals["measure"] = timer.totals.get("measure", 0.0) + diagnostic
            for name, value in res["timers"].items():
                kernel_timers[name] = kernel_timers.get(name, 0.0) + value
            for side in "qk":
                side_s[side] += sum(v for k, v in res["timers"].items()
                                    if k.startswith(side + "_") and not is_diagnostic_timer(k))
            audit_rows = res.pop("audit_rows", [])
            record.update(kernel={k: res[k] for k in ("objective", "loss_before", "loss_after", "sides", "stats",
                                                       "timers", "seconds", "audit", "C", "budget", "tau",
                                                       "state_lambda", "readout_loss_before", "readout_loss_after",
                                                       "state_loss_before", "state_loss_after", "state_mse_before",
                                                       "state_mse_after") if k in res})
            if mu is not None:
                record["weighting"] = dict(kind=settings.weighting, eps=attn.output_norm_eps,
                                           mu_max=float(mu.max()), mu_min=float(mu.min()))
            if "comparison" in res:
                record["comparison"] = res["comparison"]
            if audit_rows:
                record["audit_rows"] = audit_rows
            del data, v, glog, mu
        elif sweep:
            for side_name in settings.order:
                side, W_fp = (q_side, fp["q"]) if side_name == "q" else (k_side, fp["k"])
                record[f"{side_name}_sweep"] = _budgeted_requant(
                    side, W_fp, H, dXXT, bounds, settings, None if budgets is None else budgets[li][side_name],
                    tau_ratio, side_name)
                timer.lap(f"{side_name}_refine")
            del H, dXXT
        else:
            for side_name, side, W_fp in (("q", q_side, fp["q"]), ("k", k_side, fp["k"])):
                record[f"{side_name}_moves"] = _independent_requant(side, W_fp, H, dXXT, bounds, settings)
                timer.lap(f"{side_name}_refine")
            del H, dXXT
        if dpc.enabled:
            record["rank_code_mismatches"] = _sync_codes([q_side, k_side], dpc, dev)
            if record["rank_code_mismatches"]:
                log(f"layer {li}: WARNING {record['rank_code_mismatches']} codes differed between ranks; "
                    "rank 0's codes are kept")
        for side_name, side in (("q", q_side), ("k", k_side)):
            name = names[side_name]
            W_new = side.dequant(torch.float32).to(saved[name + ".weight"].dtype)
            getattr(attn, f"{side_name}_proj").weight.data.copy_(W_new.float())
            updates[name + ".weight"] = W_new.cpu()
        record["code_changes"] = {s: int((side.W_int != start).sum())
                                  for s, side, start in (("q", q_side, start_codes[0]), ("k", k_side, start_codes[1]))}
        timer.lap("write_back")
        record["calib_readout_mse_after"] = readout_mse(attn, X_s, target, reduce=reduce)
        err, ref, entries = state_mse(attn, X_s, teacher_state, reduce=reduce)
        record["calib_state_mse_after"], record["calib_state_relative_error_after"] = err / entries, _ratio(err, ref)
        timer.lap("measure")
        del X_t, X_s, target, q_side, k_side, fp, teacher_state
        _forward_all(layer, hs_s, args, kwargs, dev)
        layer.to("cpu")
        mem.probe()
        timer.lap("propagation")
        per_layer.append(record)
        taus = ""
        if budgets is not None:
            found = record["kernel"]["budget"] if gla else {s: record[f"{s}_sweep"] for s in settings.order}
            taus = " | budget " + " ".join(f"{s}:{found[s]['budget']}->{found[s]['code_changes']} "
                                           f"(tau {found[s]['tau']:.3g}, {len(found[s]['trials'])} trials)"
                                           for s in settings.order)
        lam_note = ""
        if state:
            lam_note = " | lambda " + ",".join(f"{x:.3g}" for x in record["state"]["lambda_per_kv_head"]) + \
                " (eta " + ",".join(f"{x:.3g}" for x in record["state"]["eta_per_kv_head"]) + ")"
        log(f"layer {li:2d}: calib readout MSE {record['calib_readout_mse_before']:.5e} -> "
            f"{record['calib_readout_mse_after']:.5e} | calib state MSE {record['calib_state_mse_before']:.5e} -> "
            f"{record['calib_state_mse_after']:.5e}{lam_note} | code changes q{record['code_changes']['q']} "
            f"k{record['code_changes']['k']} | {timer.timed_total:.1f}s" + taus
            + (" | " + " ".join(f"{k}={v:.1f}" for k, v in record["kernel"]["timers"].items()) if gla else ""))
    mem.stop()

    totals = dict(timer.totals)
    if not gla:
        side_s = {"q": totals.get("q_refine", 0.0), "k": totals.get("k_refine", 0.0)}
    refine_keys = ("construction", "refine", "q_refine", "k_refine", "write_back")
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
        settings=asdict(settings),
        device=str(dev),
        source_checkpoint=str(ckpt_dir),
        source_sha256=checkpoint_sha256(ckpt_dir),
        layers_refined=n_layers,
        refinement_s=refinement_s,
        refinement_breakdown_s=dict(
            construction=totals.get("construction", 0.0),
            q=side_s["q"],
            k=side_s["k"],
            kernel_other=(totals.get("refine", 0.0) - side_s["q"] - side_s["k"]) if gla else 0.0,
            write_back=totals.get("write_back", 0.0),
        ),
        refinement_definition=(
            "construction (gla_readout_mse / gla_state_surrogate: teacher readout target, student values / gates, "
            "grids, and for gla_state_surrogate the teacher's key / value / gate streams; independent / "
            "requant_sweep: grids, H and dXXT) + per-side solve (gla_readout_mse: Gram construction + visits + "
            "residual refresh + verification, summed over every budget-search trial; independent: ReQuant sweeps; "
            "requant_sweep: its sweeps) + kernel setup / resync + write-back; excludes the shared stream capture / "
            "propagation and all measurements"),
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
        solver_dtype=settings.solver_dtype if gla else "float32",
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
    * after the RMSNorm: ``||n(o) - n(o*)||^2 / ||n(o*)||^2`` with ``n`` the
      per-head output RMSNorm (affine weight included, output gate excluded);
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
    mse, rel, norm_rel, out_rel, sums, state_mse_l, state_rel = [], [], [], [], [], [], []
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
        heldout_postnorm_readout_relative_error=total_norm_err / total_norm_ref,
        heldout_postnorm_readout_relative_error_mean_over_layers=sum(norm_rel) / len(norm_rel),
        heldout_attention_output_relative_error=total_out_err / total_out_ref,
        heldout_state_mse=total_s_err / s_count,
        heldout_state_mse_mean_over_layers=sum(state_mse_l) / len(state_mse_l),
        heldout_state_relative_error=_ratio(total_s_err, total_s_ref),
        heldout_state_relative_error_mean_over_layers=sum(state_rel) / len(state_rel),
        per_layer_state_mse=state_mse_l, per_layer_state_relative_error=state_rel,
        per_layer_head_output_mse=mse, per_layer_head_output_relative_error=rel,
        per_layer_postnorm_readout_relative_error=norm_rel,
        per_layer_attention_output_relative_error=out_rel, per_layer_sums=sums,
        metric=("head-output MSE: sum_layer,window,token,head,channel (o_student - o_teacher)^2 / element count, "
                "pre-normalization readout, each side on its own propagated stream; post-norm readout: per-head "
                "RMSNorm with its affine weight, without the output gate; attention output: after per-head RMSNorm, "
                "swish output gate and o_proj; recurrent state: sum_layer,window,token,KV head ||S*_t - S_t||_F^2 / "
                "state entries, S_t = diag(alpha_t) S_(t-1) + k_t v_t^T streamed from each side's own k, v, gates"),
        heldout_sha256=token_windows_sha256(windows),
        heldout_tokens=int(hs_t.shape[0] * hs_t.shape[1]),
    )
