# ReQuant: discrete coordinate descent on integer weight grids (PTQ-agnostic).
# Exports:
#   * ``ReQuantConfig`` / ``requant_from_config`` — packaged core
#   * ``requant`` — same math, flat hyperparameters
#   * ``GPTQReQuant`` / ``FPInputsCache`` — GPTAQ/GPTQ Phase-1 + Phase-2
#   * ``requant_layer`` — block-wise H + ``requant`` after AWQ/RTN
#   * intra-rank multi-expert parallel solve via shape-batched coordinate descent
#     (same-shaped linears stacked on a batch dim; column loop unchanged)

import contextlib
import functools
import logging
import math
import os
import pprint
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from auto_quant.algorithms.quantization.act import unwrap_weight_module
from auto_quant.config import REQUANT_COMPENSATION
from auto_quant.utils import distributed
from auto_quant.kernels import requant_diag
from auto_quant.kernels.column_solver import ColumnGrids, factorize, solve_columns
from auto_quant.kernels.gptq import GPTQ
from auto_quant.kernels.hessian import (
    _accumulate_row_energy_,
    accumulate_target_,
    accumulate_hessian_,
    cholesky_inverse_hessian,
    get_residual_arithmetic,
    gptaq_build_correction_P,
    hessian_storage_device,
    hessian_workspace_on_cpu,
    normalize_residual_arithmetic,
    product_dtype as hessian_product_dtype,
    residual_arithmetic,
    statistics_dtype,
    target_residual,
)
from auto_quant.kernels.quant_primitives import asym_dequant, replace_weight_, sym_dequant
from auto_quant.kernels.token_mask import CumulativeTokenMask
from auto_quant.modeling.block_replay import resize_batch_context
from auto_quant.utils.host_memory import stored_copy
from auto_quant.utils.last_input import LastInput

logger = logging.getLogger("auto_quant")


def _parse_drop_mismatch_at(text: str) -> List[Tuple[int, bool, str]]:
    """``"16:mlp.down_proj,17+:self_attn.o_proj"`` -> ``[(16, False, name), (17, True, name)]``."""
    entries = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        layer, sep, name = item.partition(":")
        onward = layer.endswith("+")
        if not sep or not name or not layer.rstrip("+").isdigit():
            raise ValueError(f"AQ_EXP_DROP_MISMATCH_AT: expected 'layer:name' or 'layer+:name', got {item!r}")
        entries.append((int(layer.rstrip("+")), onward, name))
    return entries


def _drops_mismatch(entries: List[Tuple[int, bool, str]], layer_idx: int, name: str) -> bool:
    return any(
        name == wanted and (layer_idx >= layer if onward else layer_idx == layer)
        for layer, onward, wanted in entries
    )


@contextlib.contextmanager
def reference_scope_arm(scope: str):
    """Run a calibration with ``requant.reference_scope`` in force.

    The scope is implemented by the research arms ``U``, ``R``, ``W`` and ``RP``; the arm is
    put into ``AQ_ABLATION_ARM`` for the duration of the run, so every site
    (and every worker process) reads one value. A different arm already in
    the environment is a configuration error.
    """
    from auto_quant.config import REFERENCE_SCOPE_ARM
    from auto_quant.exceptions import AutoQuantConfigurationError

    arm = REFERENCE_SCOPE_ARM.get(str(getattr(scope, "value", scope)), "")
    if not arm:
        yield
        return
    previous = os.environ.get("AQ_ABLATION_ARM")
    if previous is not None and previous.strip().upper() not in ("", arm):
        raise AutoQuantConfigurationError(
            f"requant.reference_scope={scope!s} is the research arm {arm}; AQ_ABLATION_ARM={previous!r} "
            "asks for another one. Unset the variable or the option."
        )
    os.environ["AQ_ABLATION_ARM"] = arm
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("AQ_ABLATION_ARM", None)
        else:
            os.environ["AQ_ABLATION_ARM"] = previous


def _ablation_arm() -> str:
    """Research ablation arm override via AQ_ABLATION_ARM ('', 'U', 'R', 'W', 'RP', 'UR', 'S-U', 'S-UR').

    ``R`` and ``W`` solve every projection that is not a residual writer
    against shared inputs. The writers get the incoming stream error only
    (``R``) or the full residual-sum target (``W``, as in ``UR``). ``RP``
    gives the writers the incoming stream error only and leaves every other
    projection its paired-input objective.
    """
    val = os.environ.get("AQ_ABLATION_ARM", "").strip().upper()
    if val not in ("", "U", "R", "W", "RP", "UR", "S-U", "S-UR"):
        raise ValueError(f"Unsupported AQ_ABLATION_ARM={val!r}")
    return val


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
        #: Called with the name of every recorded input.
        self.on_record: Optional[Callable[[str], None]] = None
        # Default CPU: unfused MoE has hundreds of linears; GPU cache can OOM.
        # Override via ``acts_device`` (driver passes ``plan.inps_device``).
        self.device = torch.device("cpu") if device is None else torch.device(device)
        #: Hooks cache only while set. A streaming consumer keeps the hooks
        #: registered and records during its reference forwards only.
        self.recording = True

    def _cache_pre(self, _m, inp, name):
        if not self.recording:
            return
        x = stored_copy(inp[0].detach(), self.device)
        if x.dim() == 3:
            x = x.reshape(-1, x.shape[-1])
        self.fp_cache[name].append(x.t())
        if self.on_record is not None:
            self.on_record(name)

    def add_hook(self, full):
        for name in self.names:
            mod = full.get(name, full.get(name + ".module", None))
            if mod is None:
                continue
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

#: What the relative acceptance margin ``min_gain_eps * loss / in_features`` is
#: a fraction of (:class:`ReQuantConfig`).
REQUANT_THRESHOLDS = ("surrogate", "exact", "local", "reducible")

#: Experimental per-row bounds on the compensated mismatch of a paired solve
#: (:class:`ReQuantConfig`, ``compensation_bound``).
REQUANT_COMPENSATION_BOUNDS = ("none", "local")

#: Arithmetic of a solve: ``float32`` (the drivers' default) or ``float64``.
REQUANT_SOLVE_DTYPES = ("float32", "float64")

# The compensation coefficient (:attr:`ReQuantConfig.compensation`, by default
# ``REQUANT_COMPENSATION`` of :mod:`auto_quant.config`) enters every paired solve
# exactly once, where the solve reads its statistics: :func:`_cross_statistic`
# (single-matrix solves), the two batched solves (``W dXXT`` in place) and
# :func:`_row_loss_constant` (its square).

#: Variable of the beta-study research patch
#: (``docs/assets/experiments/research_beta_sweep.patch``), which scaled these
#: statistics in the coefficient-free build. On top of this build it would
#: scale them a second time, so a solve refuses to run while it is set.
RESEARCH_BETA_ENV = "AQ_RESEARCH_BETA"


def phase2_compensation(compensation: Optional[float] = None) -> float:
    """The coefficient a solve compensates with (``None``: :data:`REQUANT_COMPENSATION`); refused while AQ_RESEARCH_BETA is set."""
    if os.environ.get(RESEARCH_BETA_ENV) is not None:
        raise RuntimeError(
            f"{RESEARCH_BETA_ENV}={os.environ[RESEARCH_BETA_ENV]!r} is set. It belongs to the beta-study "
            "research patch for the coefficient-free build; this build already scales the mismatch by "
            f"requant.compensation (default {REQUANT_COMPENSATION:g}), and the patch would scale it a "
            f"second time. Unset {RESEARCH_BETA_ENV}."
        )
    val = REQUANT_COMPENSATION if compensation is None else float(compensation)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"ReQuant compensation must be a finite float in [0, 1]; got {compensation!r}")
    return val


def normalize_requant_threshold(threshold: Any) -> str:
    """Validate a ReQuant threshold mode (``str`` or ``StrEnum``) and return it as ``str``."""
    value = str(getattr(threshold, "value", threshold)).strip().lower()
    if value not in REQUANT_THRESHOLDS:
        raise ValueError(
            f"unknown ReQuant threshold {threshold!r}; expected one of {REQUANT_THRESHOLDS}"
        )
    return value


def _normalize_choice(what: str, value: Any, choices: Sequence[str]) -> str:
    text = str(getattr(value, "value", value)).strip().lower()
    if text not in choices:
        raise ValueError(f"unknown ReQuant {what} {value!r}; expected one of {tuple(choices)}")
    return text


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

    Every accepted move lowers the objective that is scored. Per output row,
    with ``e = w - q``, ``D`` the inputs the stored weight multiplies and ``T``
    the target of the linear's output (tokens as columns, ``k = 2/n``):

        L = k |T - q D|^2 = S + K,   S = e H e^T + 2 e c^T,   K = k |T - w D|^2 >= 0,

    with ``H = k D D^T`` and the cross statistic ``c = k (T - w D) D^T``
    (plus ``lambda_anchor |Q - Q_start|^2``). ``T`` here is the compensated
    target ``w D + gamma (T_ref - w D)`` of a reference target ``T_ref``, with
    ``gamma = compensation`` (:data:`REQUANT_COMPENSATION` by default). A solve
    gets the statistic of ``T_ref`` in one of three forms and scales it itself:

    * nothing: ``T = w D`` (shared inputs, ``c = 0``, ``K = 0``);
    * ``dXXT = k (X - D) D^T``: the paired target ``T_ref = w X`` of a
      projection inside a branch (``c = gamma * w dXXT``);
    * ``cross``: ``k (T_ref - w D) D^T``, for a projection whose output is
      added to the residual stream; its ``T_ref`` is the reference residual
      sum minus what the quantized stream already carries (see
      :mod:`auto_quant.calibration.residual_targets`), and
      ``c = gamma * cross``.

    ``K`` does not depend on ``q``: it shifts no gain and no minimiser, only
    the size of a *relative* margin. ``threshold`` selects the loss that
    margin is a fraction of:

    * ``"surrogate"`` (the historical rule): ``min_gain_eps * max(S, 1e-12) /
      in_features``. ``S`` is not the loss: it can be far below ``L`` and even
      negative, and the margin then sits at its floor.
    * ``"exact"``: ``min_gain_eps * max(S + K, 1e-12) / in_features``, a
      fraction of the complete nonnegative row loss. It needs ``row_energy =
      K`` per output row, which ``H`` and ``c`` do not determine.

    The two agree when ``min_gain_eps = 0`` (every strict decrease is
    accepted) and when there is no cross statistic (``K = 0``).

    Two further rules are experimental controls (``parallel_greedy`` only).
    Both leave the objective alone and equal ``surrogate`` / ``exact`` on a
    solve without a cross statistic:

    * ``"local"``: ``min_gain_eps * max(E0, 1e-12) / in_features`` with
      ``E0 = e0 H e0^T`` the local quantization error the row starts from, a
      fixed margin that reads neither the cross statistic nor ``K`` (rows
      without a cross statistic keep the tracked rule).
    * ``"reducible"``: ``min_gain_eps * max(S + R, 1e-12) / in_features`` with
      ``R = c (H + delta I)^-1 c^T`` and ``delta = reducible_damp *
      mean(diag H)``: ``-R`` is the ridge-regularised lower bound of ``S``, so
      ``S + R = L - (K - R)`` is the part of the row loss a continuous weight
      could still remove. ``K - R`` (what no weight removes) no longer sets
      the margin.

    ``compensation_bound`` (experimental) limits how much mismatch a row
    compensates. ``"local"`` scales the row's compensated mismatch by

        a = min(1, sqrt(E0 / K)),   a = 1 where K = 0,

    frozen for the whole solve: ``c -> a c`` and ``K -> a^2 K``, which is the
    statistic of the target ``w D + a gamma (T_ref - w D)``.
    The row objective stays a complete square ``(2/n) |T_a - q D|^2 >= 0``,
    ``H`` is unchanged, and the compensated energy never exceeds the local
    quantization error (``a^2 K <= E0``, hence ``L(e0) <= 4 E0``). It needs
    ``row_energy`` whatever the threshold.

    ``solve_dtype="float64"`` (experimental) runs the solve's arithmetic in
    double precision; the stored-dtype emulation is unchanged.

    ``strategy`` selects the descent order over the same objective:

    * ``"cyclic"`` (default): sweep the columns in order; ``num_sweeps`` passes.
    * ``"parallel_greedy"``: every step applies the best move of each row
      (output channel) at once; ``num_sweeps * in_features`` steps at most,
      usually far fewer since it stops once no row has an acceptable move.
      ``early_stop_consecutive_cols`` is cyclic-only and ignored here.
    """

    num_sweeps: int
    num_candidates: int = 2
    lambda_anchor: float = 0.0
    min_gain_eps: float = 0.0
    early_stop_consecutive_cols: int = 0
    quiet: bool = False
    """Suppress per-sweep INFO logs (used by shape-batched / bulk solves)."""
    strategy: str = "cyclic"
    threshold: str = "surrogate"
    compensation: Optional[float] = None
    """``None``: :data:`REQUANT_COMPENSATION`, resolved where a solve reads it (:func:`phase2_compensation`)."""
    compensation_bound: str = "none"
    reducible_damp: float = 0.01
    solve_dtype: str = "float32"

    def __post_init__(self) -> None:
        self.strategy = normalize_requant_strategy(self.strategy)
        self.threshold = normalize_requant_threshold(self.threshold)
        if self.compensation is not None:
            self.compensation = float(self.compensation)
            if not math.isfinite(self.compensation) or not (0.0 <= self.compensation <= 1.0):
                raise ValueError(f"compensation must be a finite float in [0, 1]; got {self.compensation!r}")
        self.compensation_bound = _normalize_choice(
            "compensation bound", self.compensation_bound, REQUANT_COMPENSATION_BOUNDS
        )
        self.solve_dtype = _normalize_choice("solve dtype", self.solve_dtype, REQUANT_SOLVE_DTYPES)
        if not 0.0 < float(self.reducible_damp) < 1.0:
            raise ValueError(f"reducible_damp must be in (0, 1); got {self.reducible_damp!r}")

    @property
    def experimental(self) -> bool:
        """An experimental control is on (``parallel_greedy`` implements them; cyclic refuses)."""
        return (
            self.threshold in ("local", "reducible")
            or self.compensation_bound != "none"
            or self.solve_dtype != "float32"
        )

    @property
    def reads_row_constant(self) -> bool:
        """The solve needs ``row_energy`` of a paired linear (for its margin or its bound)."""
        return self.threshold != "surrogate" or self.compensation_bound != "none"


def _row_loss_constant(
    cfg: ReQuantConfig, row_energy: Optional[torch.Tensor], paired: bool, like: torch.Tensor
) -> Optional[torch.Tensor]:
    """``K = compensation**2 * row_energy`` shaped like the tracked row loss, or ``None``.

    ``row_energy`` is the collected ``(2/n) |T - W D|^2`` of the reference
    target; the solve's constant is that of the compensated target.

    ``threshold="surrogate"`` without a compensation bound never reads it.
    ``threshold="exact"`` with a nonzero margin and a compensation bound need
    it; requesting those without the statistic raises instead of silently
    falling back. The other rules use it for the reported loss when it was
    collected.
    """
    if not cfg.reads_row_constant or not paired:
        return None
    if row_energy is None:
        needed = cfg.compensation_bound != "none" or (
            cfg.threshold == "exact" and float(cfg.min_gain_eps) != 0.0
        )
        if not needed:
            return None  # nothing reads it; the reported loss then leaves the constant out
        raise ValueError(
            "ReQuant threshold='exact' (and every compensation bound) needs the per-row "
            "target energy (2/n) sum_t (T_t - W D_t)^2 of this linear (row_energy); H and the "
            "cross statistic do not determine it. Collect it with the statistics or use "
            "threshold='surrogate' without a bound."
        )
    energy = row_energy.to(device=like.device, dtype=like.dtype)
    compensation = phase2_compensation(cfg.compensation)
    # |c (T - W D)|^2 = c^2 |T - W D|^2; a new tensor, the statistic is shared.
    energy = energy * (compensation * compensation)
    if tuple(energy.shape) != tuple(like.shape):
        raise ValueError(
            f"row_energy is shaped {tuple(energy.shape)}; expected one value per output row "
            f"{tuple(like.shape)}."
        )
    return energy


def compensation_bound_factor(local: torch.Tensor, K_row: torch.Tensor) -> torch.Tensor:
    """``a = min(1, sqrt(E0 / K))`` per row (``compensation_bound="local"``).

    ``local`` is ``E0 = e0 H e0^T`` (clamped at 0: ``H`` is positive
    semidefinite, a negative value is rounding) and ``K_row`` the compensated
    row constant. ``K = 0`` (no mismatch on this row) gives ``a = 1``; ``E0 =
    0`` with ``K > 0`` gives ``a = 0`` (a row that starts exactly on its
    target compensates nothing). Non-finite inputs raise.
    """
    if not bool(torch.isfinite(local).all()) or not bool(torch.isfinite(K_row).all()):
        raise ValueError("compensation bound: non-finite local error or row constant")
    e0 = local.clamp_min(0)
    k = K_row.clamp_min(0)
    ratio = torch.where(k > 0, e0 / torch.where(k > 0, k, torch.ones_like(k)), torch.ones_like(k))
    return ratio.sqrt_().clamp_(max=1.0)


def ridge_reducible_loss(H: torch.Tensor, C: torch.Tensor, damp: float) -> torch.Tensor:
    """``R_i = c_i (H + delta I)^-1 c_i^T`` per row of ``C`` (``[out, in]``), in float64.

    ``delta = damp * mean(diag H)``, the damping convention of GPTQ. ``-R_i``
    is the minimum over real ``e`` of ``e (H + delta I) e^T + 2 e c_i^T``:
    what a continuous, ridge-regularised weight change could take off the
    tracked row objective. An all-zero ``H`` (no input energy) gives 0.
    Returns float64 on ``H``'s device.
    """
    wide = torch.float64 if H.device.type != "mps" else torch.float32
    Hd = H.to(dtype=wide, copy=True)
    mean_diag = Hd.diagonal().mean()
    if float(mean_diag) <= 0.0:
        return torch.zeros(C.shape[0], dtype=wide, device=H.device)
    Hd.diagonal().add_(float(damp) * mean_diag)
    factor = torch.linalg.cholesky(Hd)
    del Hd
    Cd = C.to(dtype=wide)
    out = torch.empty(C.shape[0], dtype=wide, device=H.device)
    # Row chunks bound the float64 right-hand sides ([in, chunk]).
    step = max(1, (1 << 26) // max(1, C.shape[1]))
    for start in range(0, C.shape[0], step):
        rows = Cd[start : start + step]
        sol = torch.cholesky_solve(rows.t().contiguous(), factor)
        out[start : start + step] = (rows * sol.t()).sum(dim=1)
    return out.clamp_min_(0)


@dataclass
class SolverTally:
    """What the greedy row solves inside one :func:`solver_tally` block did.

    ``rows`` rows were solved in ``solves`` (possibly batched) calls taking
    ``steps`` greedy steps in all; ``moves`` code changes were accepted.
    ``max_step_fraction`` is the largest ``steps / budget`` of a call
    (``budget = num_sweeps * in_features``). A call that used its whole budget
    without converging is ``capped``; ``capped_rows`` counts the rows that
    still moved in its last allowed step. ``loss_start`` / ``loss_end`` sum
    the row objective the solves descend, ``(2/n) |T - Q D|^2`` over rows (with
    its move-independent part whenever the row constant was supplied, which
    ``threshold="exact"`` always does), before the first and after the last
    accepted move; the end value is the start plus the scored changes of the
    accepted moves, not a second evaluation.
    """

    solves: int = 0
    rows: int = 0
    moves: int = 0
    steps: int = 0
    capped: int = 0
    capped_rows: int = 0
    max_step_fraction: float = 0.0
    seconds: float = 0.0
    loss_start: float = 0.0
    loss_end: float = 0.0

    def add(self, other: "SolverTally") -> None:
        for name in ("solves", "rows", "moves", "steps", "capped", "capped_rows", "loss_start", "loss_end"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.max_step_fraction = max(self.max_step_fraction, other.max_step_fraction)
        self.seconds += other.seconds

    def summary(self) -> str:
        return (
            "greedy solves=%d rows=%d accepted moves=%d steps=%d (max %.3g of budget) "
            "capped solves=%d rows at cap=%d solve=%.1fs row loss %.6g -> %.6g"
        ) % (
            self.solves, self.rows, self.moves, self.steps, self.max_step_fraction,
            self.capped, self.capped_rows, self.seconds, self.loss_start, self.loss_end,
        )


#: The tally greedy solves report to (``None``: nobody is counting).
_ACTIVE_TALLY: Optional[SolverTally] = None


@contextlib.contextmanager
def solver_tally():
    """Count the greedy row solves run inside the block (single-threaded callers)."""
    global _ACTIVE_TALLY
    previous, tally = _ACTIVE_TALLY, SolverTally()
    _ACTIVE_TALLY = tally
    try:
        yield tally
    finally:
        _ACTIVE_TALLY = previous
        if previous is not None:
            previous.add(tally)


def _cross_statistic(
    W_orig: torch.Tensor,
    dXXT: Optional[torch.Tensor],
    cross: Optional[torch.Tensor],
    *, compensation: Optional[float] = None,
) -> Optional[torch.Tensor]:
    """``c = gamma * (W_orig @ dXXT (+ cross))`` on ``W_orig``'s device and dtype.

    ``None`` without either statistic or when ``gamma == 0``. The result is a
    new tensor; the inputs are not modified.
    """
    if dXXT is None and cross is None:
        return None
    comp = phase2_compensation(compensation)
    if comp == 0.0:
        return None
    out = None
    if dXXT is not None:
        # dXXT stores (X_fp - X_q) @ X_q.T, so this is the -wB term of the
        # paper's gradient when B = (X_q - X_fp) @ X_q.T.
        out = W_orig @ dXXT
    if cross is not None:
        cross = cross.to(device=W_orig.device, dtype=W_orig.dtype)
        out = cross.clone() if out is None else out.add_(cross)
    if out is not None:
        out = out.mul_(comp)  # the compensated target's statistic
    return out


def stored_weight_dtype(weight_dtype: Any, solve_dtype: torch.dtype) -> Optional[torch.dtype]:
    """Storage dtype a solve in ``solve_dtype`` has to emulate, or ``None``.

    The solver works in ``solve_dtype`` (float32 in the drivers) and the
    result is cast to the module's weight dtype. When that dtype is coarser
    (bfloat16 / float16), the cast moves every weight by up to half a unit in
    its last place, a few percent of a 4-bit grid step: a move scored with the
    ideal step ``k * scale`` is then not the move that is stored. For such a
    dtype every candidate is decoded exactly as it will be written,

        stored(z) = ((z - zero) * scale).to(weight_dtype)

    and scored with the displacement ``stored(z_new) - Q`` from the weight
    currently stored. A dtype at least as fine as the solve's is stored
    exactly, and the uniform-step arithmetic is kept as it was.
    """
    if weight_dtype is None:
        return None
    weight_dtype = torch.empty((), dtype=weight_dtype).dtype
    if not weight_dtype.is_floating_point:
        return None
    if torch.finfo(weight_dtype).eps <= torch.finfo(solve_dtype).eps:
        return None
    return weight_dtype


def _as_stored(x: torch.Tensor, store: torch.dtype) -> torch.Tensor:
    """``x`` rounded to ``store`` and back: the value a weight of that dtype holds."""
    return x.to(store).to(x.dtype)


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
    #: ``(2/n) sum_t (T_t - W D_t)^2`` per output row (``threshold="exact"``
    #: on a linear with a cross statistic only; set when the job is created).
    row_energy: Optional[torch.Tensor] = None
    #: ``(2/n) (T - W D) D^T`` (``[out, in]``): the cross statistic of a
    #: residual-target solve, given directly instead of ``dXXT``.
    cross: Optional[torch.Tensor] = None


_JOB_TENSOR_ATTRS = ("W_orig", "Q_w", "W_int", "scale", "zero", "H_orig", "dXXT", "row_energy", "cross")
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
    included. ``parallel_greedy`` replaces the column-sweep phase with the
    buffers of one row block (:data:`_GREEDY_BLOCK_ELEMENTS`). A weight dtype
    coarser than the solve (:func:`stored_weight_dtype`) adds the decoded
    candidates to the per-column temporaries and to the block's buffers.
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
    cross = jobs[0].dXXT is not None or jobs[0].cross is not None
    init = stacked + (3 + cross) * element * batch
    if cfg.strategy == "parallel_greedy":
        # ``G`` replaces ``W_orig``; plus the buffers of one row block: for a
        # stored dtype the displacement, pull and gain of every candidate and
        # what decoding one candidate takes, otherwise ``S``, ``den``, the step
        # bounds and the evaluation temporaries.
        block = min(rows * batch, max(1, _GREEDY_BLOCK_ELEMENTS // cols)) * cols
        candidates = 2 * int(cfg.num_candidates)
        if stored_weight_dtype(jobs[0].weight_dtype, dtype) is not None:
            work = (3 * candidates + 5) * block * itemsize
        else:
            work = 6 * block * itemsize + 2 * block * (1 if candidates <= 254 else 4)
        sweep = stacked + work
    else:
        candidates = 2 * int(cfg.num_candidates)
        sweep = stacked - element * batch + (float(cfg.lambda_anchor) > 0) * element * batch
        stored = stored_weight_dtype(jobs[0].weight_dtype, dtype) is not None
        sweep += (6 + 3 * stored) * candidates * rows * itemsize * batch
    vectors = 8 * (rows + cols) * itemsize * batch
    peak = max(stacking, init, sweep) + vectors
    # A float64 solve works on double copies while the stacked inputs stay alive.
    return 3 * peak if cfg.solve_dtype == "float64" and dtype != torch.float64 else peak


def _run_requant_job(
    job: _RequantJob, *, device: Optional[torch.device] = None
) -> Tuple[str, int]:
    if device is not None:
        _materialize_job_tensors(job, device)
    elif job.mod.weight is not None:
        _materialize_job_tensors(job, job.mod.weight.device)
    requant_diag.set_label(job.name)
    if requant_diag.capture_layer():
        requant_diag.capture_solve(
            job.name, kind="inputs", W_orig=job.W_orig, Q0=job.Q_w.to(job.weight_dtype),
            W_int0=job.W_int.to(torch.int16), scale=job.scale, zero=job.zero, H=job.H_orig,
            dXXT=job.dXXT, cross=job.cross, row_energy=job.row_energy,
            min_int=job.min_int, max_int=job.max_int, invperm=job.invperm,
            weight_dtype=str(job.weight_dtype),
        )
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
        weight_dtype=job.weight_dtype,
        row_energy=job.row_energy,
        cross=job.cross,
    )
    if requant_diag.capture_layer():
        requant_diag.capture_solve(
            job.name, kind="result", Q1=Q_new.to(job.weight_dtype), W_int1=job.W_int.to(torch.int16),
            updates=int(n_upd),
        )
    if job.invperm is not None:
        Q_new = Q_new[:, job.invperm]
    replace_weight_(job.mod, Q_new, job.weight_dtype)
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
        float(cfg.lambda_anchor),
        float(cfg.min_gain_eps),
        int(cfg.early_stop_consecutive_cols),
        job.dXXT is not None,
        cfg.strategy,
        stored_weight_dtype(job.weight_dtype, dtype),
        cfg.threshold,
        None if cfg.compensation is None else float(cfg.compensation),
        cfg.compensation_bound,
        float(cfg.reducible_damp),
        cfg.solve_dtype,
        job.row_energy is not None,
        # A residual-target job owns its ``[out, in]`` cross statistic: it is
        # solved on its own (the batched solvers stack shared ``dXXT`` only).
        id(job) if job.cross is not None else None,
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
    stacks["row_energy"] = (
        torch.stack([job.row_energy.to(device) for job in jobs])
        if jobs[0].row_energy is not None else None
    )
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
    weight_dtype = jobs[0].weight_dtype  # one storage policy per chunk (:func:`_job_batch_key`)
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
        weight_dtype=weight_dtype,
        row_energy=stacks.pop("row_energy"),
    )
    out: List[Tuple[str, int]] = []
    for b, job in enumerate(jobs):
        Q_b = Q_new[b] if invperms[b] is None else Q_new[b][:, invperms[b].to(Q_new.device)]
        replace_weight_(job.mod, Q_b, job.weight_dtype)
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
    if probe <= 1 or len(jobs) <= 1 or requant_diag.enabled() or requant_diag.capture_dir():
        # Per-solve records and captures are per linear: solve one at a time
        # (each row follows the same trajectory batched or not).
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


def _refuse_experimental_cyclic(cfg: ReQuantConfig) -> None:
    if cfg.experimental:
        raise ValueError(
            "the experimental ReQuant controls (threshold 'local' / 'reducible', "
            "compensation_bound, solve_dtype) are implemented for strategy='parallel_greedy' "
            f"only; got strategy={cfg.strategy!r} with threshold={cfg.threshold!r}, "
            f"compensation_bound={cfg.compensation_bound!r}, solve_dtype={cfg.solve_dtype!r}."
        )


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
    *,
    weight_dtype: Optional[torch.dtype] = None,
    row_energy: Optional[torch.Tensor] = None,
    cross: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Coordinate descent on integer weight grid; use from any PTQ path.

    Preconditions (caller supplies):
      * ``Q`` / ``W_int`` / ``Scale`` / ``W_zero`` per-channel grid consistent
        with your quantizer; ``H_orig`` undamped Hessian in the same column
        basis as ``Q``.
      * ``dXXT`` is the GPTAQ-side cross term ``(X_fp - X_q) @ X_q.T``.
        This is ``-B`` if the paper defines ``B = (X_q - X_fp) @ X_q.T``.
        Pass ``None`` only when the caller deliberately wants pure weight MSE.
      * ``weight_dtype`` is the dtype the result will be stored in. When it is
        coarser than ``Q.dtype`` (bfloat16 / float16 weights, float32 solve)
        the solve runs on stored values: ``Q`` is rounded to it on entry,
        every candidate is decoded as it will be written and scored with its
        actual displacement (:func:`stored_weight_dtype`), so the returned
        ``Q`` casts to ``weight_dtype`` without change.
      * ``cross`` (``[out, in]``) is the cross statistic
        ``(2/n) (T - W_orig D) D^T`` of a solve against an explicit target
        ``T`` (:class:`ReQuantConfig`); it is added to what ``dXXT`` gives.
      * ``row_energy`` (``[out]``, original row order) is
        ``(2/n) sum_t (T_t - W_orig D_t)^2`` (for ``dXXT``:
        ``(2/n) sum_t [W_orig (X_t - U_t)]^2``); read by every threshold but
        ``"surrogate"`` and by ``cfg.compensation_bound`` (:class:`ReQuantConfig`).

    ``dXXT``, ``cross`` and ``row_energy`` are passed as collected for the
    reference target; the solve fits the compensated target and scales them
    itself (cross statistic by ``cfg.compensation``, row constant by its
    square). Callers must not scale them.
    """
    if cfg.num_sweeps <= 0 or cfg.num_candidates <= 0:
        return Q, W_int, 0
    if (dXXT is not None or cross is not None) and phase2_compensation(cfg.compensation) == 0.0:
        dXXT = cross = row_energy = None
    if cfg.strategy == "parallel_greedy":
        return _requant_parallel_greedy(
            W_orig, Q, W_int, Scale, W_zero, H_orig, dXXT, min_int, max_int, cfg,
            weight_dtype=weight_dtype, row_energy=row_energy, cross=cross,
        )
    _refuse_experimental_cyclic(cfg)

    _, d = Q.shape
    dev, rdtype = Q.device, Q.dtype
    store = stored_weight_dtype(weight_dtype, rdtype)
    if store is not None:
        Q.copy_(_as_stored(Q, store))
    if H_orig.device != dev or H_orig.dtype != rdtype:
        H_orig = H_orig.to(device=dev, dtype=rdtype)
    if dXXT is not None and (dXXT.device != dev or dXXT.dtype != rdtype):
        dXXT = dXXT.to(device=dev, dtype=rdtype)
    if W_orig.device != dev or W_orig.dtype != rdtype:
        W_orig = W_orig.to(device=dev, dtype=rdtype)

    E = W_orig - Q
    G = E @ H_orig
    L_row = (G * E).sum(dim=1)
    WB = _cross_statistic(W_orig, dXXT, cross, compensation=cfg.compensation)
    if WB is not None:
        # G = e H + c and L_row = e H e^T + 2 e c^T (+ K) track the row loss
        # (2/n) |T - q D|^2, so ``L_row += best_gain`` stays exact.
        G.add_(WB)
        L_row.add_(2.0 * (E * WB).sum(dim=1))
    K_row = _row_loss_constant(cfg, row_energy, WB is not None, L_row)
    del WB
    if K_row is not None:
        L_row.add_(K_row)  # the margin is then a fraction of the complete row loss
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

            z_new = W_int[:, j].unsqueeze(0) + ks
            if store is None:
                dq = ks * s_j.unsqueeze(0)
            else:
                # The weights that would be stored, and how far each is from
                # the one stored now (adjacent steps need not be equal).
                q_new = _as_stored((z_new - W_zero[:, j].unsqueeze(0)) * s_j.unsqueeze(0), store)
                dq = q_new - Q[:, j].unsqueeze(0)
            delta_L = -2.0 * dq * g_eff.unsqueeze(0) + (dq * dq) * h_eff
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
            if store is None:
                Q[:, j] = (
                    W_int[:, j].to(s_j.dtype) - W_zero[:, j].to(s_j.dtype)
                ) * s_j
                G.sub_(torch.outer(int_step.to(s_j.dtype) * s_j, H_orig[j, :]))
            else:
                pick = best_idx.unsqueeze(0)
                moved = dq.gather(0, pick).squeeze(0) * improve.to(rdtype)
                Q[:, j] = torch.where(improve, q_new.gather(0, pick).squeeze(0), Q[:, j])
                G.sub_(torch.outer(moved, H_orig[j, :]))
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
    weight_dtype: Optional[torch.dtype] = None,
    row_energy: Optional[torch.Tensor] = None,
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
            h_index=h_index, dxxt_index=dxxt_index, weight_dtype=weight_dtype,
            row_energy=row_energy,
        )
    if int(cfg.early_stop_consecutive_cols) > 0:
        raise ValueError(
            "requant_from_config_batched does not support early_stop_consecutive_cols; "
            "use per-linear requant_from_config instead."
        )
    _refuse_experimental_cyclic(cfg)

    B, n, d = Q.shape
    dev, rdtype = Q.device, Q.dtype
    store = stored_weight_dtype(weight_dtype, rdtype)
    if store is not None:
        Q.copy_(_as_stored(Q, store))
    if H_orig.device != dev or H_orig.dtype != rdtype:
        H_orig = H_orig.to(device=dev, dtype=rdtype)
    if dXXT is not None and (dXXT.device != dev or dXXT.dtype != rdtype):
        dXXT = dXXT.to(device=dev, dtype=rdtype)
    if W_orig.device != dev or W_orig.dtype != rdtype:
        W_orig = W_orig.to(device=dev, dtype=rdtype)

    h_of = h_index.tolist() if h_index is not None else range(B)
    d_of = dxxt_index.tolist() if dxxt_index is not None else range(B)
    E = W_orig - Q
    # Match serial ``E @ H`` per batch item (batched bmm can differ in fp roundoff
    # enough to flip accept/reject on rare columns); write each product in place.
    G = torch.empty_like(E)
    for b in range(B):
        torch.matmul(E[b], H_orig[h_of[b]], out=G[b])
    L_row = (G * E).sum(dim=2)
    if dXXT is not None and phase2_compensation(cfg.compensation) == 0.0:
        dXXT = row_energy = None
    if dXXT is not None:
        WB = torch.empty_like(E)
        for b in range(B):
            torch.matmul(W_orig[b], dXXT[d_of[b]], out=WB[b])
        WB.mul_(phase2_compensation(cfg.compensation))  # the compensated target's statistic
        G.add_(WB)
        L_row.add_(2.0 * (E * WB).sum(dim=2))
        del WB
    K_row = _row_loss_constant(cfg, row_energy, dXXT is not None, L_row)
    if K_row is not None:
        L_row.add_(K_row)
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
    ks_vals = torch.tensor(ks_list, device=dev, dtype=rdtype)
    ks = ks_vals.view(K, 1, 1)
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

            z_new = W_int[:, :, j].unsqueeze(0) + ks
            if store is None:
                dq = ks * s_j.unsqueeze(0)  # [K, B, n]
            else:
                q_new = _as_stored((z_new - W_zero[:, :, j].unsqueeze(0)) * s_j.unsqueeze(0), store)
                dq = q_new - Q[:, :, j].unsqueeze(0)
            delta_L = -2.0 * dq * g_eff.unsqueeze(0) + (dq * dq) * h_eff.unsqueeze(0)
            delta_L = torch.where(
                (z_new >= min_int) & (z_new <= max_int), delta_L, pos_inf
            )

            best_gain, best_idx = delta_L.min(dim=0)  # [B, n]
            eps_row = min_gain_eps * (L_row / d)
            improve = best_gain < -eps_row
            sweep_improved += improve.sum(dim=1).to(torch.int64)

            # Match serial: ks[best_idx, 0].to(W_int.dtype) * improve
            int_step = ks_vals[best_idx].to(W_int.dtype) * improve.to(W_int.dtype)
            W_int[:, :, j] += int_step
            if store is None:
                Q[:, :, j] = (
                    W_int[:, :, j].to(s_j.dtype) - W_zero[:, :, j].to(s_j.dtype)
                ) * s_j
                dq_rows = int_step.to(s_j.dtype) * s_j  # [B, n]
            else:
                pick = best_idx.unsqueeze(0)
                dq_rows = dq.gather(0, pick).squeeze(0) * improve.to(rdtype)
                Q[:, :, j] = torch.where(improve, q_new.gather(0, pick).squeeze(0), Q[:, :, j])
            # G[b] -= outer(dq_b, H[b,j,:]) — broadcast form of torch.outer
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
# ``G = (W - Q) H + W dXXT`` (anchor folded in, see below), moving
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
# so it is retired and leaves the working set.

_GREEDY_BLOCK_ELEMENTS = 1 << 24
"""Elements (``rows * in``) solved at a time: rows are independent, so blocks of
them run one after another and bound the working memory of a solve."""


def requant_objective(
    W_orig: torch.Tensor,
    Q: torch.Tensor,
    H: torch.Tensor,
    dXXT: Optional[torch.Tensor] = None,
    *,
    cross: Optional[torch.Tensor] = None,
    row_energy: Optional[torch.Tensor] = None,
    Q_anchor: Optional[torch.Tensor] = None,
    lambda_anchor: float = 0.0,
    compensation: Optional[float] = None,
) -> torch.Tensor:
    """Per-row objective both ReQuant strategies descend, in float64.

    ``L = e^T H e + 2 e.c + K + lambda |Q - Q_anchor|^2`` with ``e = W_orig - Q``,
    ``c = gamma (W_orig dXXT + cross)`` and the per-row constant
    ``K = gamma**2 row_energy`` (0 when not given): the statistics are passed as
    collected for the reference target and compensated here as in the solves
    (``gamma = compensation``, default :data:`REQUANT_COMPENSATION`). Tensors are ``[..., out, in]``;
    ``H`` / ``dXXT`` are ``[..., in, in]``, ``cross`` is ``[..., out, in]``. For
    checks and benchmarks, not for the solve.
    """
    dev = W_orig.device if W_orig.device.type != "mps" else torch.device("cpu")
    W = W_orig.to(device=dev, dtype=torch.float64)
    E = W - Q.to(device=dev, dtype=torch.float64)
    L = ((E @ H.to(device=dev, dtype=torch.float64)) * E).sum(dim=-1)
    if dXXT is not None or cross is not None or row_energy is not None:
        c = phase2_compensation(compensation)
    if dXXT is not None:
        L = L + 2.0 * c * (E * (W @ dXXT.to(device=dev, dtype=torch.float64))).sum(dim=-1)
    if cross is not None:
        L = L + 2.0 * c * (E * cross.to(device=dev, dtype=torch.float64)).sum(dim=-1)
    if row_energy is not None:
        L = L + (c * c) * row_energy.to(device=dev, dtype=torch.float64)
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


class _UniformMoves:
    """Best step of each working row while weights are stored as finely as solved.

    Every step ``k`` moves the weight by exactly ``k * scale``, so the closed form
    above applies at a cost independent of the candidate count. ``tensors`` are
    indexed by working row and may be rearranged by the solver; :meth:`best`
    reads the leading ``len(G)`` rows.
    """

    def __init__(self, Q, Z, Zero, S, curv, bounds, K: int):
        self._bounds, self.K = bounds, K
        self.S = S.clone()
        self.den = (S * S).mul_(curv)
        self.lo, self.hi = bounds(Z)
        self.den_positive = bool((self.den > 0).all())
        self.tensors = (self.S, self.den, self.lo, self.hi)

    def best(self, G):
        """``(gain, column, integer step)`` per row; ``gain >= 0``: none improves."""
        n = G.shape[0]
        return _greedy_best_moves_chunk(
            G, self.S[:n], self.den[:n], self.lo[:n], self.hi[:n], self.K, self.den_positive
        )

    def refresh(self, r, col, z, zero, s, q, h) -> None:
        """The codes at ``(r, col)`` are now ``z``."""
        self.lo[r, col], self.hi[r, col] = self._bounds(z)


class _StoredMoves:
    """:class:`_UniformMoves` for weights stored in a coarser dtype (``store``).

    The decoded steps of such a weight are not multiples of its scale, so the
    closed form does not apply: every legal step ``k`` is decoded as it would
    be written and scored with its actual displacement
    ``shift = stored(z + k) - Q``, ``dL = shift * (shift * curv - 2 G)``.

    ``shift`` and ``pull = shift * curv`` change only where a code moves. They
    are kept for all ``2 K`` steps and refreshed there, so a solver step costs
    one subtraction and one product per candidate instead of decoding every
    candidate of every code again; the gains are the same bits. An illegal
    step scores ``+inf``. Candidates lie behind their column in the cyclic
    order (``-K .. -1, 1 .. K``): ``min`` returns the first of equal gains, so
    ties go to the lowest column and there to the first step of that order.
    """

    def __init__(self, Q, Z, Zero, S, curv, bounds, K: int, store: torch.dtype):
        self._bounds, self._store = bounds, store
        candidates = (*range(-K, 0), *range(1, K + 1))
        self.steps = torch.tensor(candidates, dtype=Q.dtype, device=Q.device)
        self.shift = torch.empty((*Q.shape, len(candidates)), dtype=Q.dtype, device=Q.device)
        self.pull = torch.empty_like(self.shift)
        code = Z - Zero
        lo, hi = bounds(Z)
        for i, k in enumerate(candidates):
            shift = _as_stored((code + k) * S, store).sub_(Q)
            pull = shift * curv
            illegal = (lo > k) | (hi < k)
            self.shift[..., i] = shift.masked_fill_(illegal, 1.0)
            self.pull[..., i] = pull.masked_fill_(illegal, float("inf"))
        del code, lo, hi, shift, pull, illegal
        self._gain = torch.empty_like(self.shift)
        self.tensors = (self.shift, self.pull)

    def best(self, G):
        n = G.shape[0]
        gain = torch.sub(self.pull[:n], G.unsqueeze(-1), alpha=2.0, out=self._gain[:n])
        gain, index = gain.mul_(self.shift[:n]).flatten(1).min(dim=1)
        count = self.steps.numel()
        return gain, index.div(count, rounding_mode="floor"), self.steps[index % count]

    def refresh(self, r, col, z, zero, s, q, h) -> None:
        lo, hi = self._bounds(z)
        code = (z.to(q.dtype) - zero).unsqueeze(1)
        shift = _as_stored((code + self.steps) * s.unsqueeze(1), self._store).sub_(q.unsqueeze(1))
        pull = shift * h.unsqueeze(1)
        illegal = (lo.unsqueeze(1) > self.steps) | (hi.unsqueeze(1) < self.steps)
        self.shift[r, col] = shift.masked_fill_(illegal, 1.0)
        self.pull[r, col] = pull.masked_fill_(illegal, float("inf"))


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
    store: Optional[torch.dtype] = None,
    ref_row: Optional[torch.Tensor] = None,
    ref_tracks: bool = False,
    diag: Optional[Any] = None,
) -> Tuple[torch.Tensor, int]:
    """Row-parallel greedy descent on ``[R, in]`` rows.

    ``ref_row`` (``[R]``, experimental thresholds) replaces ``L_row`` as what
    the margin is a fraction of: a fixed value per row (``ref_tracks=False``,
    ``threshold="local"``) or a second tracked quantity that takes every
    accepted gain like ``L_row`` (``ref_tracks=True``, ``"reducible"``). It is
    consumed as a workspace. ``diag`` (a
    :class:`~auto_quant.kernels.requant_diag.SolveDiag`) only observes.

    ``Q`` / ``W_int`` are written in place at accepted moves. ``G`` (half
    gradient) and ``L_row`` (tracked row objective) are consumed as
    workspaces: their rows are rearranged. ``H`` is ``[U, in, in]``; row ``r``
    uses ``H[row_h[r]]`` (``row_h=None`` when ``U == 1``). A row runs until it
    has no move beating its threshold, or for ``num_sweeps * in`` steps (it
    moves once per step, so at most as often as ``num_sweeps`` cyclic sweeps
    could move it). Returns ``(n_updates[R], steps)`` with the steps of the
    row that took most.

    ``store`` (:func:`stored_weight_dtype`): ``Q`` holds weights as stored in
    that dtype; moves are found by :class:`_StoredMoves` and applied with
    their actual displacement.

    On CUDA the rows run as one kernel (:mod:`~auto_quant.kernels.requant_triton`,
    same bits), elsewhere and with ``diag`` or an anchor in :func:`_tensor_greedy_rows`.
    """
    R, d = G.shape
    dev = G.device
    K, budget = int(cfg.num_candidates), int(cfg.num_sweeps) * d
    if max_steps is not None:
        budget = min(budget, int(max_steps))
    if R == 0 or d == 0 or budget <= 0:
        return torch.zeros(R, dtype=torch.int64, device=dev), 0
    lam, eps = float(cfg.lambda_anchor), float(cfg.min_gain_eps)
    tally = _ACTIVE_TALLY
    sum_dtype = torch.float32 if dev.type == "mps" else torch.float64
    start = None if tally is None else L_row.sum(dtype=sum_dtype)
    options = dict(K=K, budget=budget, eps=eps, store=store)

    solved = None
    if dev.type == "cuda" and diag is None and lam == 0:
        from auto_quant.kernels import requant_triton

        def tensor_solver(rows):
            """The given rows solved on copies by the tensor solver."""
            q, z = Q[rows], W_int[rows]
            moves, _, _ = _tensor_greedy_rows(
                q, z, Scale[rows], W_zero[rows], G[rows], L_row[rows], H, None if row_h is None else row_h[rows],
                min_int, max_int, ref_row=None if ref_row is None else ref_row[rows], ref_tracks=ref_tracks, **options,
            )
            return q, z, moves

        if requant_triton.usable(dev, G.dtype, store, min_int, max_int, K):
            solved = requant_triton.descend(
                Q, W_int, Scale, W_zero, G, L_row, H, row_h, H.diagonal(dim1=-2, dim2=-1), min_int, max_int,
                ref=ref_row, tracks=ref_tracks, reference=tensor_solver, **options,
            )
    if solved is not None:
        n_updates, change = solved
        change = change.sum()
        capped_rows = int((n_updates == budget).sum())
    else:
        if os.environ.get("AQ_GREEDY_BACKEND", "").strip().lower() == "triton":
            raise RuntimeError(
                "AQ_GREEDY_BACKEND=triton, but this solve cannot run as a GPU kernel: it needs CUDA and Triton, at most "
                "16 steps per side, no anchor penalty and no solver diagnostics. Use auto or torch."
            )
        n_updates, change, capped_rows = _tensor_greedy_rows(
            Q, W_int, Scale, W_zero, G, L_row, H, row_h, min_int, max_int, lam=lam,
            ref_row=ref_row, ref_tracks=ref_tracks, diag=diag, sum_dtype=sum_dtype, **options,
        )
    steps = int(n_updates.max())
    if stats is not None:
        stats.update(steps=steps, converged=capped_rows == 0)
    if tally is not None:
        tally.loss_start += float(start)
        tally.loss_end += float(start + change)
        tally.solves += 1
        tally.rows += R
        tally.moves += int(n_updates.sum().item())
        tally.steps += steps
        tally.max_step_fraction = max(tally.max_step_fraction, steps / budget)
        if capped_rows:
            tally.capped += 1
            tally.capped_rows += capped_rows
    return n_updates, steps


def _tensor_greedy_rows(
    Q, W_int, Scale, W_zero, G, L_row, H, row_h, min_int: int, max_int: int, *, K: int, budget: int, eps: float,
    store: Optional[torch.dtype], lam: float = 0.0, ref_row: Optional[torch.Tensor] = None, ref_tracks: bool = False,
    diag: Optional[Any] = None, sum_dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """:func:`_parallel_greedy_rows` with tensor operations, all rows together.

    Returns ``(moves per row, sum of the accepted gains, rows that ran out of budget)``.

    The rows are solved in blocks (:data:`_GREEDY_BLOCK_ELEMENTS`). Inside a
    block the rows that still move fill the leading ``n`` slots of every
    working buffer: a rejected row is overwritten by a moving one from the
    tail, so no pass touches a finished row. Neither changes a trajectory: a
    row reads only its own slots.
    """
    R, d = G.shape
    dev, rdtype = G.device, G.dtype
    n_updates = torch.zeros(R, dtype=torch.int64, device=dev)
    loss_change = torch.zeros((), dtype=sum_dtype, device=dev)
    bounds = functools.partial(
        _greedy_move_bounds, min_int=min_int, max_int=max_int, K=K,
        dtype=torch.int8 if K <= 127 else torch.int32,
    )
    H_flat = H.reshape(-1, d)
    h_eff = H.diagonal(dim1=-2, dim2=-1)
    if lam > 0:
        # Anchor penalty lambda*|Q - Q_anchor|^2 (zero at the start): adds
        # lambda to the curvature and -lambda*(Q - Q_anchor) to G, kept in G.
        h_eff = h_eff + lam
    h_diag = h_eff.reshape(-1)

    block_rows = max(1, _GREEDY_BLOCK_ELEMENTS // d)
    slots = torch.arange(min(R, block_rows), device=dev)
    capped_rows = 0
    for start in range(0, R, block_rows):
        part = slice(start, min(R, start + block_rows))
        n = part.stop - start
        # Working set: the global row of every slot and the slot's buffers.
        rows = slots[:n] + start
        g, loss = G[part], L_row[part]
        ref = loss if ref_row is None else ref_row[part]
        h_base = None if row_h is None else row_h[part] * d
        curv = h_eff[0] if row_h is None else h_eff[row_h[part]]
        moves = None  # the previous block's buffers go first
        inputs = (Q[part], W_int[part], W_zero[part], Scale[part], curv, bounds, K)
        moves = _UniformMoves(*inputs) if store is None else _StoredMoves(*inputs, store)
        del curv, inputs
        buffers = [rows, g, loss, *moves.tensors]
        buffers += [t for t in (None if ref_row is None else ref, h_base) if t is not None]
        for step_index in range(budget):
            gain, col, step = moves.best(g[:n])
            margin = eps * (ref[:n] / d)
            accept = gain < -margin
            if diag is not None and step_index == 0:
                diag.first_step(gain, margin, rows)
            moved = accept.nonzero().squeeze(1)
            n_moved = int(moved.numel())
            if n_moved == 0:
                break
            if n_moved < n:
                # A rejected row never changes again (its gradient, loss and
                # threshold are final): the last moving rows take these slots.
                free = accept[:n_moved].logical_not().nonzero().squeeze(1)
                if free.numel():
                    last = moved[n_moved - free.numel():]
                    for t in (*buffers, gain, col, step):
                        t[free] = t[last]
                n = n_moved
                gain, col, step = gain[:n], col[:n], step[:n]
            r, g_rows = slots[:n], rows[:n]
            loss_change += gain.sum(dtype=sum_dtype)
            if diag is not None:
                diag.add_gain(g_rows, gain)

            s_sel = Scale[g_rows, col]
            zero_sel = W_zero[g_rows, col].to(rdtype)
            z = W_int[g_rows, col] + step.to(W_int.dtype)
            W_int[g_rows, col] = z
            q_sel = (z.to(rdtype) - zero_sel) * s_sel
            if store is None:
                dq = step * s_sel
            else:
                q_sel = _as_stored(q_sel, store)
                dq = q_sel - Q[g_rows, col]
            Q[g_rows, col] = q_sel
            h_rows = col if h_base is None else h_base[:n] + col
            g[:n].sub_(H_flat.index_select(0, h_rows).mul_(dq[:, None]))
            if lam > 0:
                g[r, col] -= lam * dq
            moves.refresh(r, col, z, zero_sel, s_sel, q_sel, h_diag[h_rows])
            loss[:n].add_(gain).clamp_min_(1e-12)
            if ref_row is not None and ref_tracks:
                ref[:n].add_(gain).clamp_min_(1e-12)
            n_updates[g_rows] += 1
        else:  # the budget ran out while ``n`` rows still moved
            capped_rows += n
    return n_updates, loss_change, capped_rows


def _greedy_objective_setup(
    cfg: ReQuantConfig,
    E: torch.Tensor,
    G: torch.Tensor,
    L_row: torch.Tensor,
    WB: Optional[torch.Tensor],
    row_energy: Optional[torch.Tensor],
    reducible,
):
    """Finish ``G`` / ``L_row`` of a greedy solve and build its margin reference.

    On entry ``G = e H`` and ``L_row = e H e^T`` (the local quantization
    error ``E0``), ``[..., out, in]`` / ``[..., out]``; ``WB`` is the
    compensated cross statistic or ``None``. Applies the compensation bound
    (scaling ``WB`` in place and the row constant with it), adds the cross
    statistic and the row constant as the baseline solve does, and returns
    ``(ref_row, ref_tracks, bound, K_row, K_unbounded)``; ``ref_row`` is
    ``None`` for ``threshold`` ``surrogate`` / ``exact`` (the margin reads
    ``L_row``). ``reducible(WB)`` returns ``c (H + delta I)^-1 c^T`` per row
    (called only for ``threshold="reducible"`` with a cross statistic).

    With every experimental control off this is exactly the baseline
    arithmetic, in the baseline order.
    """
    local = None
    if WB is not None and (cfg.threshold == "local" or cfg.compensation_bound != "none"):
        local = L_row.clone()
    K_row = _row_loss_constant(cfg, row_energy, WB is not None, L_row)
    K_unbounded = bound = None
    if WB is not None and cfg.compensation_bound == "local":
        K_unbounded = K_row
        bound = compensation_bound_factor(local, K_row)
        WB.mul_(bound.unsqueeze(-1))
        K_row = K_row * bound * bound
    if WB is not None:
        # G = e H + c and L_row = e H e^T + 2 e c^T (+ K) track the row loss
        # (2/n) |T - q D|^2, so ``L_row += best_gain`` stays exact.
        G.add_(WB)
        L_row.add_(2.0 * (E * WB).sum(dim=-1))
    ref_row, ref_tracks = None, False
    if cfg.threshold == "local" and WB is not None:
        ref_row = local.clamp_min(1e-12)
    elif cfg.threshold == "reducible" and WB is not None:
        # S + R: the tracked objective above its ridge-regularised lower bound.
        ref_row = (L_row.to(torch.float64) + reducible(WB).to(L_row.device)).clamp_min_(1e-12).to(L_row.dtype)
        ref_tracks = True
    if K_row is not None and cfg.threshold != "surrogate":
        L_row.add_(K_row)  # the margin of ``exact`` is a fraction of the complete row loss
    L_row.clamp_min_(1e-12)
    return ref_row, ref_tracks, bound, K_row, K_unbounded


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
    weight_dtype: Optional[torch.dtype] = None,
    row_energy: Optional[torch.Tensor] = None,
    cross: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """``strategy="parallel_greedy"`` form of :func:`requant_from_config` (same contract)."""
    _, d = Q.shape
    dev = Q.device
    Q_out = Q
    if cfg.solve_dtype == "float64" and Q.dtype != torch.float64:
        # Experimental: the whole solve in double precision. The copy back below is exact for
        # bfloat16 / float16 weights (``Q`` holds stored values) and rounds float32 ones once.
        Q, Scale, W_zero = Q.double(), Scale.double(), W_zero.double()
    rdtype = Q.dtype
    store = stored_weight_dtype(weight_dtype, Q_out.dtype)
    if store is not None:
        Q.copy_(_as_stored(Q, store))
    if H_orig.device != dev or H_orig.dtype != rdtype:
        H_orig = H_orig.to(device=dev, dtype=rdtype)
    if dXXT is not None and (dXXT.device != dev or dXXT.dtype != rdtype):
        dXXT = dXXT.to(device=dev, dtype=rdtype)
    if W_orig.device != dev or W_orig.dtype != rdtype:
        W_orig = W_orig.to(device=dev, dtype=rdtype)

    E = W_orig - Q
    G = E @ H_orig
    L_row = (G * E).sum(dim=1)
    WB = _cross_statistic(W_orig, dXXT, cross, compensation=cfg.compensation)
    if not cfg.experimental and not requant_diag.enabled():
        # The baseline solve, statement for statement.
        if WB is not None:
            G.add_(WB)
            L_row.add_(2.0 * (E * WB).sum(dim=1))
        K_row = _row_loss_constant(cfg, row_energy, WB is not None, L_row)
        if K_row is not None and cfg.threshold != "surrogate":
            L_row.add_(K_row)
        L_row.clamp_min_(1e-12)
        ref_row, ref_tracks, diag = None, False, None
    else:
        ref_row, ref_tracks, bound, K_row, K_unbounded = _greedy_objective_setup(
            cfg, E, G, L_row, WB, row_energy,
            lambda c: ridge_reducible_loss(H_orig, c, cfg.reducible_damp),
        )
        diag = requant_diag.begin_solve(
            W_orig=W_orig, Q=Q, W_int=W_int, H=H_orig, C=WB, K=K_row, G=G, L_row=L_row,
            cfg=cfg, bound=bound, K_unbounded=K_unbounded,
        )
    del E, W_orig, dXXT, WB, cross

    if stats is None and diag is not None:
        stats = {}
    n_updates, steps = _parallel_greedy_rows(
        Q, W_int, Scale, W_zero, G, L_row, H_orig.unsqueeze(0), None, min_int, max_int, cfg,
        max_steps=max_steps, stats=stats, store=store,
        ref_row=ref_row, ref_tracks=ref_tracks, diag=diag,
    )
    if diag is not None:
        diag.finish(Q, W_int, n_updates, steps, stats)
    total = int(n_updates.sum().item())
    if not cfg.quiet:
        logger.debug("  requant parallel_greedy: %d updates in %d steps", total, steps)
    if Q is not Q_out:
        Q_out.copy_(Q)
    return Q_out, W_int, total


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
    weight_dtype: Optional[torch.dtype] = None,
    row_energy: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``strategy="parallel_greedy"`` form of :func:`requant_from_config_batched`.

    All ``B * out`` rows form one working set (rows of different linears are
    as independent as rows of one), each addressing its linear's ``H``. Every
    row follows the same trajectory as in a per-linear solve.
    """
    B, n, d = Q.shape
    dev = Q.device
    Q_out = Q
    if cfg.solve_dtype == "float64" and Q.dtype != torch.float64:
        Q, Scale, W_zero = Q.double(), Scale.double(), W_zero.double()
    rdtype = Q.dtype
    store = stored_weight_dtype(weight_dtype, Q_out.dtype)
    if store is not None:
        Q.copy_(_as_stored(Q, store))
    if H_orig.device != dev or H_orig.dtype != rdtype:
        H_orig = H_orig.to(device=dev, dtype=rdtype)
    if dXXT is not None and (dXXT.device != dev or dXXT.dtype != rdtype):
        dXXT = dXXT.to(device=dev, dtype=rdtype)
    if W_orig.device != dev or W_orig.dtype != rdtype:
        W_orig = W_orig.to(device=dev, dtype=rdtype)

    h_of = h_index.tolist() if h_index is not None else range(B)
    d_of = dxxt_index.tolist() if dxxt_index is not None else range(B)
    E = W_orig - Q
    # Per-item products, as in the cyclic batched solve (match a serial ``E @ H``).
    G = torch.empty_like(E)
    for b in range(B):
        torch.matmul(E[b], H_orig[h_of[b]], out=G[b])
    L_row = (G * E).sum(dim=2)
    if dXXT is not None and phase2_compensation(cfg.compensation) == 0.0:
        dXXT = row_energy = None
    WB = None
    if dXXT is not None:
        WB = torch.empty_like(E)
        for b in range(B):
            torch.matmul(W_orig[b], dXXT[d_of[b]], out=WB[b])
        WB.mul_(phase2_compensation(cfg.compensation))  # the compensated target's statistic
    ref_row, ref_tracks = None, False
    if not cfg.experimental:
        # The baseline solve, statement for statement.
        if WB is not None:
            G.add_(WB)
            L_row.add_(2.0 * (E * WB).sum(dim=2))
        K_row = _row_loss_constant(cfg, row_energy, dXXT is not None, L_row)
        if K_row is not None and cfg.threshold != "surrogate":
            L_row.add_(K_row)
        L_row.clamp_min_(1e-12)
    else:
        def reducible(c):
            return torch.stack([
                ridge_reducible_loss(H_orig[h_of[b]], c[b], cfg.reducible_damp) for b in range(B)
            ])

        ref_row, ref_tracks, _bound, _K, _K0 = _greedy_objective_setup(
            cfg, E, G, L_row, WB, row_energy, reducible
        )
        if ref_row is not None:
            ref_row = ref_row.reshape(B * n).contiguous()
    del E, W_orig, dXXT, WB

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
        store=store,
        ref_row=ref_row,
        ref_tracks=ref_tracks,
    )
    n_updates = n_rows.view(B, n).sum(dim=1)
    if not cfg.quiet:
        logger.debug(
            "  requant parallel_greedy batched: %d updates across %d linears in %d steps",
            int(n_updates.sum().item()), B, steps,
        )
    if Q is not Q_out:
        Q_out.copy_(Q)
    return Q_out, W_int, n_updates


def requant(
    W_orig: torch.Tensor,
    Q: torch.Tensor,
    W_int: torch.Tensor,
    Scale: torch.Tensor,
    W_zero: torch.Tensor,
    H_orig: torch.Tensor,
    dXXT: Optional[torch.Tensor],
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
        lambda_anchor=lambda_anchor,
        min_gain_eps=min_gain_eps,
        early_stop_consecutive_cols=early_stop_consecutive_cols,
        strategy=strategy,
    )
    return requant_from_config(
        W_orig, Q, W_int, Scale, W_zero, H_orig, dXXT, min_int, max_int, cfg,
    )


#  Phase-2 statistics

def _phase2_statistics(
    H: torch.Tensor, dXXT: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The raw ``(H, dXXT)`` a Phase-2 solve scores against (shared, never modified).

    Phase-2 needs the statistics as collected: the undamped ``H = (2/n) U U^T``
    and ``dXXT = (2/n)(X - U) U^T``, with the original weight. A quantized-stream
    channel ``j`` that is zero on every token has ``H[j, :] = H[:, j] = 0`` and
    ``dXXT[:, j] = 0``, so no move on column ``j`` can be scored and its codes
    stay where Phase-1 left them. Row ``j`` of ``dXXT`` is ``(2/n)(X_j - 0) U^T``
    and generally not zero: the reference still reads ``X_j`` through
    ``W[:, j]``, which is why neither that row nor ``W[:, j]`` may be cleared
    (doing so scored the other columns against the wrong target).

    Only float32 underflow can break the structure above (``H[j, j]``
    underflows to 0 while cross products of the tiny channel do not). Then
    private copies with those entries cleared are returned, so a direction
    without evidence can never move; the inputs themselves are left alone.
    """
    dead = H.diagonal() == 0
    if not bool(dead.any()):
        return H, dXXT
    if bool(H[dead].any()):
        H = H.clone()
        H[dead] = 0
        H[:, dead] = 0
    if dXXT is not None and bool(dXXT[:, dead].any()):
        dXXT = dXXT.clone()
        dXXT[:, dead] = 0
    return H, dXXT


def _observed_cross(cross: Optional[torch.Tensor], H: torch.Tensor) -> Optional[torch.Tensor]:
    """``cross`` (``[out, in]``) without the inputs ``H`` holds no evidence for, as :func:`_phase2_statistics` treats ``dXXT``."""
    if cross is None:
        return None
    dead = H.diagonal() == 0
    if not bool(dead.any()) or not bool(cross[:, dead].any()):
        return cross
    cross = cross.clone()
    cross[:, dead] = 0
    return cross


def _require_finite_statistics(where: str, **statistics: Optional[torch.Tensor]) -> None:
    """Refuse Phase-2 statistics holding NaN / Inf, naming the site and the statistic.

    Nothing downstream would fail on its own: every comparison with a NaN
    gain is false, so the rows it reaches would keep their Phase-1 codes
    without a word. ``H`` is checked on its diagonal, which bounds it
    (``|H_ij| <= sqrt(H_ii H_jj)``; a non-finite token reaches every entry).
    """
    broken = {}
    for name, value in statistics.items():
        if value is None:
            continue
        sample = value.diagonal() if name == "H" else value
        finite = torch.isfinite(sample)
        if not bool(finite.all()):
            broken[name] = f"{int((~finite).sum())} of {sample.numel()}"
    if broken:
        raise FloatingPointError(
            f"{where}: non-finite Phase-2 statistics ("
            + ", ".join(f"{name}: {count} entries" for name, count in broken.items())
            + "). A calibration activation, target or token weight of this site is NaN or infinite, "
            "or overflowed the statistics' dtype."
        )


def _unobserved(wrapper: Any, H: torch.Tensor) -> bool:
    """No calibration token reached ``wrapper``'s linear on any rank.

    Decided from the global token count (``global_samples``, set by the
    data-parallel merge; the local count without one), never from this
    rank's count alone. An observed linear whose inputs are all zero is not
    unobserved: its solve runs and finds nothing to move.
    """
    count = getattr(wrapper, "global_samples", None)
    if count is None:
        count = getattr(wrapper, "nsamples", 0)
    return float(count) == 0.0 and bool((H == 0).all())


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
    """``(Hinv, dead, H_phase2)`` of one Phase-1 Hessian, exactly as a serial solve.

    Repeats the steps of :meth:`GPTQ.fasterquant` / :meth:`GPTQReQuant.fasterquant`
    on ``H``'s storage device: clone, identity for an all-zero ``H``, unit
    diagonal for dead columns, then damping that *accumulates* across
    Cholesky retries (each retry damps the already-damped ``H``). All of that
    happens on a working copy: ``H`` itself is never modified, so members of
    a sequential group may share it, and ``H_phase2`` (with
    ``keep_undamped``) is the raw statistic, not a stabilized copy (see
    :func:`_phase2_statistics`).
    """
    cols = H.shape[0]
    H_undamped = _phase2_statistics(H)[0] if keep_undamped else None
    H = H.clone()
    if (H == 0).all():
        H = torch.eye(cols, device=H.device, dtype=H.dtype)
    dead = torch.diag(H) == 0
    # Same entries as ``H[dead, dead] = 1`` without building index tensors.
    H.diagonal().masked_fill_(dead, 1)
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
    requant_min_gain_eps: float = 0.2,
    requant_early_stop_consecutive_cols: int = 0,
    device: Optional[torch.device] = None,
    requant_strategy: str = "cyclic",
    requant_solve_dtype: str = "float32",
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
    # Unobserved linears (no token on any rank) keep their Phase-1 result.
    skipped = [need_requant and _unobserved(wr, wr.H) for _n, wr in items]
    for (_name, wr), skip in zip(items, skipped):
        wr.requant_skipped = "unobserved" if skip else None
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
        # Phase-2 Hessians are parked on CPU (the raw statistic itself when
        # it already lives there; one copy per distinct H otherwise).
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
        W_list.append(W)
    W = torch.stack(W_list, dim=0)  # [B, n, d]
    # Phase-2 scores against the original weight; only the Phase-1 working
    # copy loses its dead columns.
    W_orig = W.clone() if need_requant and not all(skipped) else None
    for b in range(B):
        # Same entries as ``W[:, dead] = 0``.
        W[b].masked_fill_(dead_unique[h_index[b]].unsqueeze(0), 0)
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
            lambda_anchor=requant_anchor_lambda,
            min_gain_eps=requant_min_gain_eps,
            early_stop_consecutive_cols=requant_early_stop_consecutive_cols,
            strategy=requant_strategy,
            solve_dtype=requant_solve_dtype,
        )
        for b, (name, wr) in enumerate(items):
            assert W_int is not None and Scale is not None and Zero is not None
            if skipped[b]:
                replace_weight_(wr.layer, Q[b])
                continue
            assert W_orig is not None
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
                replace_weight_(wr.layer, Q[b])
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
                    weight_dtype=wr.layer.weight.data.dtype,
                )
                logging.debug(
                    "Phase-2 requant (batched-P1 inline) %s: %d updates",
                    name,
                    n_improved,
                )
                replace_weight_(wr.layer, Q_b)
                if torch.isnan(wr.layer.weight.data).any():
                    raise ValueError(f"NaN in weights after batched GPTQ Phase-1 ({name})")
    else:
        for b, (_name, wr) in enumerate(items):
            replace_weight_(wr.layer, Q[b])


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
        requant_min_gain_eps=getattr(rq, "min_gain_eps", 0.2) if rq is not None else 0.2,
        requant_early_stop_consecutive_cols=(
            getattr(rq, "early_stop_consecutive_cols", 0) if rq is not None else 0
        ),
        requant_strategy=getattr(rq, "strategy", "cyclic") if rq is not None else "cyclic",
        requant_solve_dtype=(
            "float64" if str(getattr(rq, "precision", "default")) in ("high", "mixed") else "float32"
        ),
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

_IN_ORDER = threading.local()


def _in_solve_order(kind: str, statistic: torch.Tensor, perm: Optional[torch.Tensor], device: torch.device) -> torch.Tensor:
    """``statistic`` with its rows and columns in the order ``perm``, on ``device``.

    The members of a sequential group hold one statistics tensor and one order, and are solved one after another: they
    share the result (read-only), which is kept as long as the statistic lives. ``kind`` names the slot.
    """
    memo, device = _IN_ORDER.__dict__.setdefault(kind, LastInput()), torch.device(device)
    found = memo.get(statistic, device)
    if found is None or found[0] is not perm:
        ordered = statistic.detach() if perm is None else statistic.detach()[perm][:, perm]
        found = memo.put(statistic, (perm, ordered.to(device).contiguous()), device)
    return found[1]


class GPTQReQuant:
    """Phase-1 quantiser + optional Phase-2 coordinate descent (``requant``).

    ``use_dxxt`` collects the paired-input statistic ``dXXT = (X - U) U^T``
    (``X`` full-precision inputs, ``U`` quantized-stream inputs, after any
    activation fake-quant). Two independent consumers read it:

    * ``use_phase1_dxxt``: GPTAQ's Phase-1 correction
      ``P = alpha*(dXXT*Hinv^T).triu(1)*Hinv``;
    * ``use_phase2_dxxt``: Phase-2 :func:`requant_from_config`, which scores
      moves against the paired target ``W X``.

    Using it in both is not double counting: Phase-2 gets the original
    weight, the undamped Hessian and the raw statistic (in the solve's column
    order), so its score is a function of the current codes only, whatever
    Phase-1 did to reach them. Phase-1's stabilization (identity for an
    all-zero ``H``, unit diagonal and zeroed weights on dead columns,
    damping) lives in working buffers and never reaches Phase-2 or the
    statistics shared by a sequential group. Columns without evidence keep
    their Phase-1 codes. A linear no token reached on any rank
    (``global_samples == 0``) skips Phase-2 altogether
    (``requant_skipped = "unobserved"``). The driver decides both flags from
    the run's policy, never from the initialiser's name.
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
        #: Statistics batches seen, and how many of them had a paired FP input.
        #: A driver that needs the cross term checks they agree.
        self.batches = 0
        self.paired_batches = 0
        #: Global token count after the data-parallel merge (``None``: not
        #: merged; ``nsamples`` then is the whole count).
        self.global_samples: Optional[float] = None
        #: Why the last solve created no Phase-2 job although asked to
        #: (``"unobserved"``), else ``None``.
        self.requant_skipped: Optional[str] = None
        self._pending_requant: Optional[_RequantJob] = None
        #: ``(2/n) sum_t [W (X_t - U_t)]^2`` per output row of this linear
        #: (``requant.threshold=exact`` on a paired linear), else ``None``.
        self.row_energy: Optional[torch.Tensor] = None
        #: On the wrapper that collects a group's statistics: the group's
        #: ``(row_energy, linear)`` pairs it accumulates (see ``track_row_energy``).
        self._energy_members: List[Tuple[torch.Tensor, nn.Module]] = []
        self.residual_cross: Optional[torch.Tensor] = None
        self.residual_energy: Optional[torch.Tensor] = None
        #: Token-weighted ``H`` of the residual-target statistics (experimental
        #: token weights): Phase-2 scores against it, Phase-1 keeps ``H``.
        self.residual_H: Optional[torch.Tensor] = None
        self.residual_n_acc: int = 0
        #: Compensation of the residual-target solve where its statistics already carry the shares (1), else the run's.
        self.residual_compensation: Optional[float] = None
        #: Experimental reader weights (:meth:`enable_phase2_weights`): the
        #: token-weighted paired statistics Phase-2 scores against. Phase-1
        #: keeps ``H`` / ``dXXT``.
        self.phase2_weight: Optional[Callable[[], torch.Tensor]] = None
        self.phase2_H: Optional[torch.Tensor] = None
        self.phase2_dXXT: Optional[torch.Tensor] = None
        self.phase2_nsamples: int = 0

    def enable_phase2_weights(self, weights: Callable[[], torch.Tensor]) -> None:
        """Collect Phase-2's paired statistics token weighted, next to the Phase-1 ones.

        ``weights()`` returns the weights of the tokens of the statistics
        forward that is running (``[tokens]``). The weighted ``H`` / ``dXXT``
        and the group's row energies (which only Phase-2 reads) are the
        statistics of one weighted least-squares problem; ``H`` / ``dXXT``
        stay, bit for bit, what Phase-1 collects without the option.
        """
        if not (self.use_dxxt and self.use_phase2_dxxt) or self.H is None:
            raise ValueError("Phase-2 token weights need this wrapper to collect the paired statistic for Phase-2")
        self.phase2_weight = weights
        self.phase2_H = torch.zeros_like(self.H)
        self.phase2_dXXT = torch.zeros_like(self.H)
        self.phase2_nsamples = 0

    def track_row_energy(self, members: Sequence["GPTQReQuant"]) -> None:
        """Accumulate the row energy of every linear of this wrapper's group.

        The members of a sequential group read one input, so the wrapper that
        collects their shared ``H`` / ``dXXT`` also folds each member's
        ``[W_member (X - U)]^2`` from the same batches. The weights are read
        at each statistics forward, when the modules still hold the original
        weights of their group.
        """
        if not self.use_dxxt:
            raise ValueError("row energy needs the paired statistic (use_dxxt)")
        self._energy_members = []
        for member in members:
            member.row_energy = torch.zeros(member.rows, device=self.H.device)
            self._energy_members.append((member.row_energy, member.layer))

    def add_batch(self, inp, _out):
        # dXXT is intentionally (X_fp - X_q) @ X_q.T. ReQuant uses this
        # sign convention directly in G = eH + W @ dXXT.
        fp_inp = self.fp_inp.pop(0) if self.use_dxxt and self.fp_inp else None
        self.batches += 1
        self.paired_batches += fp_inp is not None
        energy = (
            [(acc, layer.weight.data) for acc, layer in self._energy_members]
            if self._energy_members and fp_inp is not None else None
        )
        # Reader weights: Phase-2's statistics (and the row energies, which
        # only Phase-2 reads) are folded once more, token weighted.
        weighted = self.phase2_weight is not None and fp_inp is not None
        self.nsamples = accumulate_hessian_(
            self.H,
            self.nsamples,
            inp,
            dXXT=self.dXXT if self.use_dxxt else None,
            fp_inp=fp_inp,
            row_energy=None if weighted else energy,
        )
        if weighted:
            self.phase2_nsamples = accumulate_hessian_(
                self.phase2_H,
                self.phase2_nsamples,
                inp,
                dXXT=self.phase2_dXXT,
                fp_inp=fp_inp,
                row_energy=energy,
                token_weight=self.phase2_weight(),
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
        requant_min_gain_eps=0.2,
        requant_early_stop_consecutive_cols=0,
        defer_requant: bool = False,
        linear_name: str = "",
        requant_strategy: str = "cyclic",
        requant_threshold: str = "surrogate",
        requant_compensation: float = REQUANT_COMPENSATION,
        requant_compensation_bound: str = "none",
        requant_solve_dtype: str = "float32",
        park: Optional[torch.device] = None,
        **extra_kwargs,
    ):
        """Phase-1, then Phase-2 or (``defer_requant``) its job, whose tensors wait on ``park`` (default: the CPU)."""
        if extra_kwargs:
            raise TypeError(f"unexpected fasterquant kwargs: {sorted(extra_kwargs)}")

        need_requant = requant_sweeps > 0
        # Defer Phase-2 so EP can sync Phase-1 weights/quantizers first, then run
        # ReQuant outside any GPTQ thread pool (bit-exact with inline requant).
        defer_requant = bool(defer_requant and need_requant and not export_to_et)
        park = torch.device("cpu" if park is None else park)
        self._pending_requant = None
        self.requant_skipped = None
        W = self.layer.weight.data.clone().float()
        if not self.quantizer.ready():
            self.quantizer.find_params(W)

        # Raw statistics: read-only from here on (a sequential group shares
        # them). Phase-1 stabilizes working copies; Phase-2 gets them as is.
        H_raw = self.H
        del self.H
        dXXT_raw = self.dXXT if self.use_dxxt else None
        if need_requant and _unobserved(self, H_raw):
            # No token reached this linear on any rank: nothing to refine.
            need_requant = defer_requant = False
            self.requant_skipped = "unobserved"

        if need_requant:
            # Before the factorization, which would answer a NaN with ever more damping.
            _require_finite_statistics(
                linear_name or type(self.layer).__name__,
                H=H_raw, dXXT=dXXT_raw if self.use_phase2_dxxt else None, cross=self.residual_cross,
            )
        factor = factorize(H_raw, percdamp=percdamp, actorder=actorder, dev=self.dev)
        dead, perm, invperm = factor.dead, factor.perm, factor.invperm
        # The original weight, before the Phase-1 copy loses its dead columns.
        W_orig = W.clone() if need_requant else None
        W[:, dead] = 0
        dXXT_p1 = dXXT_raw if self.use_phase1_dxxt else None
        if dXXT_p1 is not None and bool(dead.any()) and bool(dXXT_p1[:, dead].any()):
            # Exactly zero already unless float32 underflow hit H's diagonal.
            dXXT_p1 = dXXT_p1.clone()
            dXXT_p1[:, dead] = 0
        grids = ColumnGrids(self.quantizer, W, groupsize=groupsize, static=static_groups, perm=perm)

        H_undamped = dXXT_p2 = None
        if need_requant:
            H_undamped, dXXT_p2 = _phase2_statistics(
                H_raw, dXXT_raw if self.use_phase2_dxxt else None
            )
            if self.residual_H is not None and self.residual_cross is not None:
                # The weighted least-squares problem of the residual target:
                # its own H (Phase-1 above used the unweighted statistics).
                H_undamped = _phase2_statistics(self.residual_H.to(H_raw.device))[0]
            if self.phase2_H is not None and self.use_phase2_dxxt:
                # Reader weights: the weighted paired problem's own statistics
                # (Phase-1 above used the unweighted ones).
                H_undamped, dXXT_p2 = _phase2_statistics(
                    self.phase2_H.to(H_raw.device), self.phase2_dXXT.to(H_raw.device)
                )
            _require_finite_statistics(
                linear_name or type(self.layer).__name__,
                H=H_undamped, dXXT=dXXT_p2, cross=self.residual_cross,
                row_energy=self.residual_energy if self.residual_cross is not None
                else self.row_energy if dXXT_p2 is not None else None,
            )
            self.residual_cross = _observed_cross(self.residual_cross, H_undamped)

        # Everything in the column order of the solve (new tensors; the raw ones stay). No copy
        # otherwise: both phases only read the statistics, and the members of a group share them.
        if actorder:
            W = W[:, perm]
        if dXXT_p1 is not None:
            on_cpu = hessian_workspace_on_cpu(self.columns, self.dev)
            dXXT_p1 = _in_solve_order("dXXT", dXXT_p1, perm, "cpu" if on_cpu else self.dev)
        if need_requant:
            H_undamped = _in_solve_order("H", H_undamped, perm, park)
            if dXXT_p2 is not None:
                dXXT_p2 = _in_solve_order("dXXT", dXXT_p2, perm, park)
            if actorder:
                W_orig = W_orig[:, perm]
                if self.residual_cross is not None:
                    self.residual_cross = self.residual_cross[:, perm]
        del H_raw, dXXT_raw

        P = None
        if dXXT_p1 is not None:
            P = gptaq_build_correction_P(
                dXXT_p1, factor.Hinv, alpha, dev=self.dev, cols=self.columns
            )
        del dXXT_p1
        if self.use_dxxt:
            del self.dXXT

        Q, W_int, Scale, Zero = solve_columns(
            W, factor.Hinv, grids, P=P, blocksize=blocksize, codes=need_requant,
            params=need_requant or (groupsize != -1 and not static_groups),
        )
        maxq_i = int(self.quantizer.maxq.item())
        min_int, max_int = (-(maxq_i + 1), maxq_i) if self.quantizer.sym else (0, maxq_i)
        del P, W, factor
        group_quantizer = grids.solved_quantizer(Scale, Zero, invperm) if groupsize != -1 else None

        if need_requant:
            # The inputs of Phase-2 wait on ``park``: the CPU, unless the jobs run right after this solve.
            H_orig = H_undamped
            use_phase2_dxxt = bool(self.use_phase2_dxxt and dXXT_p2 is not None)
            dXXT_refine = dXXT_p2 if use_phase2_dxxt else None
            del H_undamped, dXXT_p2
            cross_refine = (
                self.residual_cross.detach().to(park).contiguous()
                if self.residual_cross is not None else None
            )
            if cross_refine is not None:
                dXXT_refine = None
                use_phase2_dxxt = False
            rq_cfg = ReQuantConfig(
                num_sweeps=requant_sweeps,
                num_candidates=requant_candidates,
                lambda_anchor=requant_anchor_lambda,
                min_gain_eps=requant_min_gain_eps,
                early_stop_consecutive_cols=requant_early_stop_consecutive_cols,
                strategy=requant_strategy,
                threshold=requant_threshold,
                compensation=(
                    requant_compensation if cross_refine is None or self.residual_compensation is None
                    else self.residual_compensation
                ),
                compensation_bound=requant_compensation_bound,
                solve_dtype=requant_solve_dtype,
            )
            # Per output row, so the column order of the solve does not matter.
            if cross_refine is not None and self.residual_energy is not None:
                row_energy = self.residual_energy.detach().to(park).contiguous()
            else:
                row_energy = (
                    self.row_energy.detach().to(park)
                    if use_phase2_dxxt and self.row_energy is not None else None
                )
            job_invperm = invperm.detach().cpu() if actorder else None
            if defer_requant:
                # Until the shape-batched execute.
                self._pending_requant = _RequantJob(
                    name=linear_name or "linear",
                    mod=self.layer,
                    W_orig=W_orig.detach().to(park).contiguous(),
                    Q_w=Q.detach().to(park).contiguous(),
                    W_int=W_int.detach().to(park).contiguous(),
                    scale=Scale.detach().to(park).contiguous(),
                    zero=Zero.detach().to(park).contiguous(),
                    H_orig=H_orig,
                    dXXT=dXXT_refine,
                    min_int=min_int,
                    max_int=max_int,
                    cfg=rq_cfg,
                    weight_dtype=self.layer.weight.data.dtype,
                    invperm=job_invperm,
                    row_energy=row_energy,
                    cross=cross_refine,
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
                    "anchor=%.4g eps_raw=%.4g eps_lrow_mean=%.4g early=%d dXXT=%s",
                    "gptaq" if self.use_phase1_dxxt else "gptq", rq_cfg.strategy,
                    requant_sweeps, requant_candidates, alpha,
                    requant_anchor_lambda, requant_min_gain_eps, eps_mean,
                    requant_early_stop_consecutive_cols, use_phase2_dxxt,
                )
                requant_diag.set_label(linear_name or "linear")
                Q, W_int, n_improved = requant_from_config(
                    W_orig, Q, W_int, Scale, Zero, H_orig, dXXT_refine,
                    min_int, max_int, rq_cfg,
                    weight_dtype=self.layer.weight.data.dtype,
                    row_energy=row_energy,
                    cross=cross_refine,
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
        replace_weight_(self.layer, Q.reshape(self.layer.weight.shape))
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
        self.row_energy = None
        self._energy_members = []
        self.phase2_weight = None
        self.phase2_H = None
        self.phase2_dXXT = None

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


class StopStatistics(BaseException):
    """Ends a statistics-only block forward once everything it is run for was recorded.

    A ``BaseException`` so model code that catches ``Exception`` around a
    projection (e.g. a kernel fallback) cannot swallow it and repeat the call.
    """


class StopAfterRecording:
    """Decides where the forwards of one collection pass may end.

    A pass runs the block only to record a fixed set of events (inputs of
    projections, residual states: :meth:`expect`). The first forward is always
    complete; if each event happened exactly once in it, later forwards raise
    :class:`StopStatistics` at the last one: nothing the block computes after
    it is read, and what was recorded is the same. The first forward decides: a
    projection called a second time in some later forward only would go unseen.
    """

    def __init__(self):
        self._counts: dict = {}
        self._eligible = self._armed = False
        self.forwards = self.stopped = 0

    def expect(self, events, *, eligible: bool = True) -> None:
        """What a forward records. ``eligible=False``: never stop (the number of
        events depends on the data, or the block's outputs are written back)."""
        self._counts = dict.fromkeys(events, 0)
        self._eligible = eligible and bool(self._counts)

    def seen(self, event) -> None:
        """``event`` was recorded by the running forward (others are ignored)."""
        if event not in self._counts:
            return
        self._counts[event] += 1
        if self._armed and all(self._counts.values()):
            raise StopStatistics

    def forward(self) -> "StopAfterRecording":
        """Context of one block forward: ends it silently where it was stopped."""
        self._counts = dict.fromkeys(self._counts, 0)
        self.forwards += 1
        return self

    def __enter__(self) -> "StopAfterRecording":
        return self

    def __exit__(self, kind, _value, _traceback) -> bool:
        # Not a generator (contextlib.contextmanager): from Python 3.12 on an exception that one swallows stays in a
        # reference cycle, and with it every tensor of the stopped forward until the garbage collector runs.
        if kind is StopStatistics:
            self.stopped += 1
            return True
        if kind is None and self.forwards == 1:
            self._armed = self._eligible and all(count == 1 for count in self._counts.values())
        return False


class _GroupStatsHook:
    """Forward pre-hook accumulating one sequential group's ``H`` (and ``dXXT``).

    ``state`` holds the accumulators, the token count and, for ``dXXT``, the
    FP input cache consumed one entry per forward. Accumulation follows the
    storage device of ``state["H"]`` (see :func:`accumulate_hessian_`), so
    CUDA block forwards may feed CPU Hessians.
    """

    def __init__(
        self, state: dict, layer_idx: int, gate: Optional[dict] = None,
        stop: Optional[StopAfterRecording] = None,
    ):
        self.state = state
        self.layer_idx = layer_idx
        #: ``{"on": bool}`` shared by the hooks of one collection pass: forwards
        #: that are not statistics forwards (a streamed reference forward
        #: through the same modules) switch it off.
        self.gate = gate
        self.stop = stop

    def __call__(self, _module, inp, _out=None):
        if self.gate is not None and not self.gate["on"]:
            return
        self._record(inp)
        if self.stop is not None:
            self.stop.seen(self.state["names"][0])

    def _record(self, inp) -> None:
        st = self.state
        if st.get("site") is not None:
            if "pending" in st:
                raise RuntimeError(
                    f"requant_layer layers.{self.layer_idx}.{st['names'][0]}: called twice in one "
                    "statistics forward; its residual target is defined for one call per forward."
                )
            st["pending"] = inp[0].detach()
            if st.get("skip_only_fp_cache") is not None:
                fp_cache = st["skip_only_fp_cache"]
                pos = st["cache_pos"]
                st["pending_fp_x"] = fp_cache[pos]
                fp_cache[pos] = None
                st["cache_pos"] = pos + 1
            return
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
        if st.get("deferred_weight") is not None:
            # Symmetric token weights read the quantized stream's end state,
            # known only when this forward has ended: fold then.
            if "pending_paired" in st:
                raise RuntimeError(
                    f"requant_layer layers.{self.layer_idx}.{st['names'][0]}: called twice in one "
                    "statistics forward; its token weights are defined for one call per forward."
                )
            st["pending_paired"] = (inp[0].detach(), fp_x)
            return
        token_weight = st["token_weight"]() if st.get("token_weight") is not None else None
        if requant_diag.capture_layer() or requant_diag.token_dir():
            pairs = st.get("row_energy") or ()
            requant_diag.statistics_batch(
                st["names"][0], feat=inp[0].detach(),
                fp_feat=None if fp_x is None else fp_x.t(),
                weight=pairs[0][1] if pairs else None,
                token_weight=token_weight,
            )
        compensated, released = None, None
        if st.get("token_filter") is not None:
            _, compensated, released = st["token_filter"].split(inp[0].detach(), fp_x)
        st["n_acc"] = accumulate_hessian_(
            st["H"],
            st["n_acc"],
            inp[0].detach(),
            dXXT=st["dXXT"] if st["use_dxxt"] else None,
            fp_inp=fp_x,
            row_energy=st.get("row_energy") or None,
            **({} if token_weight is None else {"token_weight": token_weight}),
            **({} if compensated is None else {"compensated": compensated}),
        )
        if released is not None:
            _add_released_(st, released)


def _add_released_(state: dict, released: tuple) -> None:
    """Add the mismatch of tokens a :class:`TokenFilter` released to the statistics, whose ``H`` has counted them."""
    if not released or not released[0].shape[0]:
        return
    n = state["n_acc"]
    if state.get("site") is None:
        scale = math.sqrt(2 / n)
        delta, x = (rows.t().to(state["dXXT"].device) * scale for rows in released)
        state["dXXT"].add_((delta @ x.t()).to(state["dXXT"].dtype))
        for acc, weight in state.get("row_energy") or ():
            _accumulate_row_energy_(acc, weight, delta)
        return
    delta, x, stream = released
    own, share = state["shares"]
    weight = state["weight"].detach().to(device=delta.device, dtype=delta.dtype)
    gap = (delta @ weight.t()).mul_(own).add_(stream, alpha=share)
    state["cross"].add_((gap.t() @ x).mul_(2 / n).to(state["cross"]))
    state["site_energy"].add_((gap.double().square().sum(dim=0) * (2 / n)).to(state["site_energy"]))


def _fold_masked_site_batch(state: dict, residual) -> None:
    """A residual writer under ``requant.token_mask``: target ``W D + own W (X_fp - X_q) + share s``, ``W D`` for masked tokens."""
    site, (own, share) = state["site"], state["shares"]
    feat = state.pop("pending")
    feat = feat.reshape(-1, feat.shape[-1])
    work = statistics_dtype(state["H"])
    weight = state["weight"].detach().to(device=feat.device, dtype=work)
    stream = residual.stream_gap(site).to(work)
    delta, compensated, released = state["token_filter"].split(feat, state.pop("pending_fp_x"), stream)
    compensated = compensated.unsqueeze(1)
    gap = (delta.mul_(compensated) @ weight.t()).mul_(own)
    del delta
    state["n_acc"] = accumulate_target_(
        state["H"], state["cross"], state["site_energy"], state["n_acc"], feat, None, weight,
        residual=gap.add_(stream * compensated, alpha=share),
    )
    _add_released_(state, released)


def _finish_token_filters(group_states, token_mask, layer_idx: int) -> None:
    """Settle the selections of the groups collected together, then mask them for everything that follows."""
    selections = []
    for state in group_states:
        if state is None or state.get("token_filter") is None:
            continue
        tokens, released, described = state.pop("token_filter").finish()
        _add_released_(state, released)
        selections.append((state["names"], tokens, described))
    for names, tokens, described in selections:
        new = token_mask.add(tokens)
        if distributed.is_main():
            logger.info(
                "layer %d %s: token mask: %d tokens selected, %d of them new; %d of %d masked from here on "
                "(%.2f %% of the mismatch energy left out here)",
                layer_idx, "/".join(names), described["selected"], new, len(token_mask), token_mask.mask.numel(),
                100 * described["mismatch_energy_masked"],
            )


def _fold_site_batch(state: dict, residual, layer_idx: int) -> None:
    """Fold the statistics forward that just ended into a residual site's ``H`` / ``cross`` / energy."""
    if "pending" not in state:
        raise RuntimeError(
            f"requant_layer layers.{layer_idx}.{state['names'][0]}: the statistics forward did "
            "not run this projection, so its residual target has no input."
        )
    if state.get("token_filter") is not None:
        _fold_masked_site_batch(state, residual)
        return
    site = state["site"]
    feat, target = residual.target(site, state.pop("pending"))
    shares = state.get("shares")
    # ``T - W D`` once, for the token weights and the statistics alike; the
    # historical control lets each form its own.
    corrected = get_residual_arithmetic() == "corrected"
    gap = None
    if corrected:
        gap = (
            residual.stream_gap(site) if state["stream_only"]
            else target_residual(feat, target, state["weight"], statistics_dtype(state["H"]))
        )
    elif state.get("skip_only_fp_cache") is not None:
        fp_x = state.pop("pending_fp_x")
        W_f = state["weight"].to(device=feat.device, dtype=torch.float32)
        feat_2d = feat.reshape(-1, W_f.shape[1]).float()
        x_f_2d = fp_x.t().to(device=feat.device, dtype=torch.float32)
        tgt_2d = target.reshape(-1, W_f.shape[0]).float()
        target = (tgt_2d - (x_f_2d - feat_2d) @ W_f.t()).reshape_as(target).to(target.dtype)
    if state.get("norm_residual_mode") is not None:
        if corrected:
            gap, token_weight = residual.norm_residual_gap_and_weights(site, state["norm_residual_mode"], gap)
        else:
            target, token_weight = residual.norm_residual_target_and_weights(
                site, state["norm_residual_mode"], feat=feat, target=target, weight=state["weight"]
            )
    else:
        extra = {} if gap is None else {"gap": gap}
        token_weight = (
            state["token_weight"](feat=feat, target=target, weight=state["weight"], **extra)
            if state.get("token_weight") is not None else None
        )
    radial = state["radial"]() if state.get("radial") is not None else None
    if shares is not None:
        # After the weights, which measure the whole mismatch.
        gap = residual.compensated(site, gap, *shares)
    if requant_diag.capture_layer() or requant_diag.token_dir():
        ref_end, student_start = residual.states(site)
        if gap is not None and (state["stream_only"] or shares is not None or state.get("norm_residual_mode") is not None):
            # The records keep the target the solve fits, not the raw residual sum.
            target = (feat @ state["weight"].to(device=feat.device, dtype=feat.dtype).t() + gap).to(target.dtype)
        requant_diag.statistics_batch(
            state["names"][0], feat=feat, target=target, weight=state["weight"],
            ref_end=ref_end, student_start=student_start, token_weight=token_weight,
        )
    extra = {} if gap is None else {"residual": gap}
    if token_weight is not None:
        extra["token_weight"] = token_weight
    if radial is not None:
        extra["radial"] = radial
    state["n_acc"] = accumulate_target_(
        state["H"], state["cross"], state["site_energy"], state["n_acc"], feat, target, state["weight"],
        **extra,
    )


def _fold_weighted_paired_batch(state: dict, source, mode: str, layer_idx: int) -> None:
    """Fold a statistics forward into the paired statistics of a symmetric-weighted writer.

    The writer is scored against its paired output (``W X``), not against the
    residual sum; its tokens are weighted by the two streams' energies of the
    residual sum it writes into, exactly as a residual-target solve of the
    same projection would weight them.
    """
    if "pending_paired" not in state:
        raise RuntimeError(
            f"requant_layer layers.{layer_idx}.{state['names'][0]}: the statistics forward did "
            "not run this projection, so its token weights have no input."
        )
    feat, fp_x = state.pop("pending_paired")
    site = state["deferred_weight"]
    site_feat, target = source.target(site, feat)
    token_weight = source.token_weights(site, mode, feat=site_feat, target=target, weight=state["weight"])
    if requant_diag.capture_layer() or requant_diag.token_dir():
        pairs = state.get("row_energy") or ()
        requant_diag.statistics_batch(
            state["names"][0], feat=feat, fp_feat=None if fp_x is None else fp_x.t(),
            weight=pairs[0][1] if pairs else None, token_weight=token_weight,
        )
    state["n_acc"] = accumulate_hessian_(
        state["H"],
        state["n_acc"],
        feat,
        dXXT=state["dXXT"] if state["use_dxxt"] else None,
        fp_inp=fp_x,
        row_energy=state.get("row_energy") or None,
        token_weight=token_weight,
    )


@torch.no_grad()
def _build_layer_job_inputs(job: _RequantJob, device, *, W_fp, quantizer, dev) -> None:
    """Build a ``requant_layer`` job's inputs from its module's current weight.

    The weight is read when the job's chunk is solved; nothing else writes it
    before then (every job publishes only its own module). Both the start
    codes and the original weight are used as they are: columns whose
    quantized-stream input is always zero keep their Phase-1 codes (no move
    can be scored on them), and the original weight keeps its coefficients
    there, which the paired target still reads.
    """
    Q_w = job.mod.weight.data.to(dtype=torch.float32, copy=True)
    W_orig = W_fp.to(device=Q_w.device, dtype=Q_w.dtype, copy=True)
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
    require_paired: bool = False,
    before_batch: Optional[Callable[[Sequence[int]], None]] = None,
    forward_batch: Optional[Callable[[Sequence[int]], None]] = None,
    residual: Optional[Any] = None,
    token_weight_source: Optional[Any] = None,
    early_stop: bool = False,
    token_mask: Optional[CumulativeTokenMask] = None,
    windows: Optional[Sequence[int]] = None,
):
    """Collect H/dXXT on a quantised block and run ``requant_from_config``.

    ``token_weight_source`` (experimental, with ``args.requant_token_weight``
    other than ``none``): a ``ResidualTargets`` of this block whose reference
    end states weight the tokens of every projection that writes the residual
    stream (its sites), whether that projection is scored against the
    residual sum or against its paired output. It is ``residual`` itself when
    both are given. With ``args.requant_reader_weight`` other than ``none``
    the same object weights the paired statistics of the input-side
    projections of a branch that has a site, by the two streams' states at
    the branch input (``ResidualTargets.input_weights``).

    Used for AWQ / RTN where H is not accumulated at quant time. ``fp_weights``
    must contain the original full-precision weights keyed by either
    ``model.layers.{layer_idx}.{name}`` or ``name``.

    ``fp_inputs_cache`` maps a sequential group's first linear to the list of
    its full-precision inputs (``[features, tokens]`` per block forward, in
    forward order). A group with an entry scores moves against the paired
    target ``W X``; without one it is H-only. The list may be
    complete before the call, or filled by ``before_batch(indices)``, which
    runs right before each statistics forward (streaming: only one batch of
    reference inputs is alive at a time). Consumed entries are released.

    ``forward_batch(indices)`` runs one statistics forward of the bank rows
    ``indices`` through ``layer``. The calibration driver passes its block
    replay, so the statistics forward gets the captured positional and
    keyword arguments like every other pass over the block. Without it the
    block is called with ``inps[indices]`` and those of ``attention_mask`` /
    ``position_ids`` / ``position_embeddings`` that are not ``None``.

    ``residual`` (a :class:`~auto_quant.calibration.residual_targets.ResidualTargets`
    of this block) names the projections that write the residual stream. Such
    a group needs no ``fp_inputs_cache`` entry: it is scored against the
    reference residual sum minus what the quantized stream already carries,
    built after each statistics forward from the states ``residual`` recorded
    in it and in the matching reference forward (``before_batch``, or the
    batches ``residual`` kept).

    ``early_stop``: the statistics forwards write nothing back, so after a
    first complete one they may end at the last hooked projection's input
    (:class:`StopAfterRecording`). Passes with routed experts, and those with a
    residual sum other branches add to, always run the whole block.

    ``token_mask`` (``requant.token_mask``, :mod:`auto_quant.kernels.token_mask`):
    the masked tokens, and those every compensated group selects here, are left out
    of its compensation; the selections are added to the mask before this
    returns. ``windows`` names the calibration window of each entry of
    ``input_indices``. A residual writer then needs its reference inputs too.

    Routed MoE experts (``.experts.`` in the name) are always H-only: the two
    streams route different token subsets, so their inputs cannot be paired.
    With ``require_paired`` every other group that has a quantized linear
    must have an entry; a missing one raises instead of silently dropping the
    cross term.

    Statistics hooks sit on the innermost linear, so with activation
    fake-quant wrappers ``U`` is the input the weight actually sees.

    The solves get the statistics as collected, the original weights and the
    current codes (see :func:`_phase2_statistics`): a column whose input is
    zero on every token keeps its codes. A group no token reached on any
    rank (global count 0 after the data-parallel merge: an unrouted expert)
    is not refined at all; its weights and quantizers stay exactly as
    Phase-1 left them on every rank. A rank without local tokens for a group
    other ranks observed takes part as usual.

    When ``expert_parallel_solve`` is True under torchrun, only the owner rank
    for each linear runs the ReQuant solve; weights are broadcast afterward.

    Returns the number of linears per outcome (this rank's):
    ``{"paired": .., "residual": .., "h_only": .., "h_only_routed": .., "unobserved": ..}``;
    the first four are solved (``residual``: against a residual-sum target),
    ``unobserved`` ones were skipped. ``zero_scale`` is added when token
    weights had no reference scale (``ResidualTargets.zero_scale``): how many
    of the ``h_only`` solves are such fallbacks.

    Statistics holding NaN / Inf raise with the site's name.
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
    min_gain_eps = getattr(args, "requant_min_gain_eps", 0.2)
    threshold = normalize_requant_threshold(getattr(args, "requant_threshold", "surrogate"))
    compensation = phase2_compensation(getattr(args, "requant_compensation", REQUANT_COMPENSATION))
    residual_compensation = getattr(args, "requant_residual_compensation", None)
    compensation_bound = str(getattr(args, "requant_compensation_bound", "none"))
    solve_dtype = str(getattr(args, "requant_solve_dtype", "float32"))
    stats_dtype = (
        torch.float64 if str(getattr(args, "requant_stats_dtype", "float32")) == "float64" else torch.float32
    )
    stats_product_dtype = (
        torch.float32 if str(getattr(args, "requant_stats_product_dtype", None)) == "float32" else None
    )
    # The per-row target energy completes the row loss: the margin reads it
    # (unless it is zero) and the reported losses always do. A compensation
    # bound reads it whatever the margin rule.
    exact_threshold = threshold != "surrogate" or compensation_bound != "none"
    token_weight_mode = str(getattr(args, "requant_token_weight", "none"))
    reader_weight_mode = str(getattr(args, "requant_reader_weight", "none"))
    if reader_weight_mode not in ("none", "mismatch", "energy_ratio"):
        raise ValueError(f"unknown reader weight mode {reader_weight_mode!r}")
    if reader_weight_mode != "mismatch":
        from auto_quant.calibration.residual_targets import READER_CLASS_ENV, reader_class_factor

        if reader_class_factor() is not None:
            raise ValueError(f"{READER_CLASS_ENV} is a control of requant.reader_weight=mismatch, which is off.")
    # One object holds both streams' residual states of the block: its sites
    # weight the residual writers (token_weight), the states those sites start
    # from weight the paired input-side projections (reader_weight).
    reader_source = token_weight_source if reader_weight_mode != "none" else None
    if token_weight_mode == "none":
        token_weight_source = None
    stream_source = token_weight_source if token_weight_source is not None else reader_source
    # Research control: collect as configured, then solve against the shared
    # inputs only (the weighted shared-input control of the token weights).
    drop_mismatch = os.environ.get("AQ_EXP_DROP_MISMATCH", "").strip() == "1"
    # Diagnostic, not a method: the listed solves ("layer:name", zero-based
    # layer, comma separated; "N+:name" from layer N on) score against the
    # shared inputs only, every other solve as configured. Used to attribute a
    # model-level effect to individual solves.
    drop_at = _parse_drop_mismatch_at(os.environ.get("AQ_EXP_DROP_MISMATCH_AT", ""))
    nsamples = inps.shape[0]
    sample_indices = range(nsamples) if input_indices is None else input_indices
    if token_mask is not None:
        windows = list(sample_indices if windows is None else windows)
        if len(windows) != len(sample_indices):
            raise ValueError(f"{len(windows)} calibration windows for {len(sample_indices)} rows of the bank")
        if requant_diag.capture_layer() or requant_diag.token_dir():
            raise NotImplementedError("requant_diag records the statistics of unmasked targets: not with requant.token_mask.")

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
    direct_residuals = normalize_residual_arithmetic(
        getattr(args, "requant_arithmetic", None) or get_residual_arithmetic()
    ) != "historical"
    gate = {"on": True}
    stop = StopAfterRecording()
    #: Linears without a reference scale (solved H-only) and the reference
    #: inputs recorded for them, which nobody reads.
    zero_scale_names: list = []
    unread_caches: list = []
    for names in sequential_names:
        first_mod = full.get(names[0]) or full.get(names[0] + ".module")
        if first_mod is None:
            group_states.append(None)
            continue
        first_mod = unwrap_weight_module(first_mod)
        cols = first_mod.weight.shape[1]
        fp_cache = None if fp_inputs_cache is None else fp_inputs_cache.get(names[0])
        # Routed MoE experts (``mlp.experts.{i}.*``) route a data-dependent token
        # subset, so FP-pass and quant-pass tokens do not align and the dXXT term
        # is undefined. Use H-only ReQuant for them (shared expert keeps dXXT).
        routed = ".experts." in names[0]
        site = None if routed or residual is None else residual.site_for(names)
        if site is not None and f"model.layers.{layer_idx}.{names[0]}" not in quantizers:
            site = None
        weight_site = None
        if token_weight_source is not None and not routed:
            weight_site = token_weight_source.site_for(names)
            if weight_site is not None and f"model.layers.{layer_idx}.{names[0]}" not in quantizers:
                weight_site = None
        arm = _ablation_arm()
        # R / RP: a writer is solved against the incoming stream error only.
        stream_only = arm in ("R", "RP") and site is not None
        # Shares of a writer's own mismatch and of the incoming stream error, where they differ.
        shares = None
        if residual_compensation is not None and site is not None and not stream_only:
            shares = (compensation, float(residual_compensation))
        # Masked tokens are ranked by a writer's own inputs and lose both parts of its target.
        masked_site = token_mask is not None and site is not None
        if masked_site:
            if stream_only or not direct_residuals or site.gated or site.parallel or site.inject is not None:
                for h in handles:
                    h.remove()
                raise NotImplementedError(
                    f"requant_layer layers.{layer_idx}.{names[0]}: requant.token_mask covers residual writers whose output "
                    "is added to the stream as it is: no gate, parallel branch or hyper-connection, "
                    "requant.arithmetic=corrected and no research arm."
                )
            if fp_cache is None:
                for h in handles:
                    h.remove()
                raise RuntimeError(
                    f"requant_layer layers.{layer_idx}.{names[0]}: requant.token_mask ranks the tokens by the inputs of "
                    "both streams, but no full-precision inputs were captured."
                )
            shares = shares or (compensation, compensation)
        skip_only_fp_cache = None
        if arm in ("R", "W") or routed or site is not None:
            if (stream_only or shares is not None) and direct_residuals:
                # Measured from the recorded states (ResidualTargets.stream_gap).
                if not residual.stream_only:
                    for h in handles:
                        h.remove()
                    raise RuntimeError(
                        f"requant_layer layers.{layer_idx}.{names[0]}: the incoming stream error needs the "
                        "reference states this writer's output is added to (ResidualTargets(stream_only=True))."
                    )
                if masked_site:
                    skip_only_fp_cache = fp_cache
                else:
                    unread_caches += [fp_cache] if fp_cache is not None else []
            elif stream_only:
                # The writer's own paired term is taken out of its residual target.
                skip_only_fp_cache = fp_cache
            fp_cache = None
        use_dxxt = fp_cache is not None
        if (
            require_paired
            and arm not in ("R", "W")
            and not routed
            and site is None
            and not use_dxxt
            and any(f"model.layers.{layer_idx}.{name}" in quantizers for name in names)
        ):
            for h in handles:
                h.remove()
            raise RuntimeError(
                f"requant_layer layers.{layer_idx}.{names[0]}: mismatch=paired needs the "
                "group's full-precision inputs, but none were captured. Refusing to fall "
                "back to H-only silently."
            )
        scale_state = None
        if token_weight_source is not None and weight_site is not None:
            if (
                token_weight_source.weight_base(token_weight_mode) is not None
                and not token_weight_source.is_norm_residual(token_weight_mode)
            ):
                scale_state = weight_site.end  # the RMSNorm-aware weights have the norm's own epsilon
        elif reader_source is not None and reader_weight_mode == "mismatch" and use_dxxt and not routed:
            scale_state = reader_source.input_state(names)
        unscaled = scale_state is not None and stream_source.zero_scale(scale_state)
        if unscaled:
            # No reference scale to measure a mismatch against: the documented
            # limit is the H-only problem (ResidualTargets.zero_scale).
            unread_caches += [cache for cache in (fp_cache, skip_only_fp_cache) if cache is not None]
            site = weight_site = fp_cache = skip_only_fp_cache = shares = None
            use_dxxt = stream_only = False
            zero_scale_names += [name for name in names if f"model.layers.{layer_idx}.{name}" in quantizers]
            logger.warning(
                "layer %d %s: the calibration-wide median token energy of reference state %r is 0, so its "
                "mismatch has no scale; refined H-only (unweighted H, compensation cleared)",
                layer_idx, "/".join(names), scale_state,
            )
        hdev = hessian_storage_device(cols, torch.device(dev))
        state = {
            "names": names,
            "H": torch.zeros(cols, cols, device=hdev, dtype=stats_dtype),
            "dXXT": torch.zeros(cols, cols, device=hdev, dtype=stats_dtype) if use_dxxt else None,
            "n_acc": 0,
            "cache_pos": 0,
            "use_dxxt": use_dxxt,
            "fp_cache": fp_cache,
            "routed": routed,
            "site": site,
            "stream_only": stream_only,
            "shares": shares,
            "skip_only_fp_cache": skip_only_fp_cache,
            "norm_residual_mode": (
                token_weight_mode
                if site is not None and token_weight_source is not None
                and token_weight_source.is_norm_residual(token_weight_mode)
                else None
            ),
            "token_weight": (
                functools.partial(token_weight_source.token_weights, weight_site, token_weight_mode)
                if weight_site is not None and token_weight_source.weight_base(token_weight_mode) is not None
                and not (site is not None and token_weight_source.is_norm_residual(token_weight_mode))
                else None
            ),
            # The radial projection acts on an explicit residual target only.
            "radial": (
                functools.partial(token_weight_source.radial_direction, weight_site)
                if weight_site is not None and site is not None
                and token_weight_source.projects(token_weight_mode) else None
            ),
        }
        # Paired input-side projections of a branch with a verified site: the
        # weights are known when the hook fires (the block exposed the state
        # the branch reads before any of its projections ran).
        state["reader_weight"] = (
            reader_source.input_state(names)
            if reader_source is not None and use_dxxt and site is None and weight_site is None and not routed
            else None
        )
        state["zero_scale"] = unscaled
        if state["reader_weight"] is not None:
            state["token_weight"] = functools.partial(
                reader_source.input_weights, state["reader_weight"], mode=reader_weight_mode
            )
        if (
            weight_site is not None and site is None
            and token_weight_source.projects(token_weight_mode)
        ):
            for h in handles:
                h.remove()
            raise ValueError(
                f"layer {layer_idx} {names[0]}: the radial projection needs a residual-target solve "
                "(this writer is scored against its paired output here)."
            )
        state["deferred_weight"] = None
        if token_mask is not None and (use_dxxt or site is not None):
            state["token_filter"] = token_mask.filter(windows, statistics_dtype(state["H"]))
        if (
            weight_site is not None and site is None
            and token_weight_source.weight_base(token_weight_mode) is not None
            and token_weight_source.reads_student(token_weight_mode)
        ):
            # Scored against its paired output, weighted by both streams'
            # states: the quantized stream's end state under the original
            # weight is read once each statistics forward has ended.
            q_key = f"model.layers.{layer_idx}.{names[0]}"
            W_fp = fp_weights.get(q_key, fp_weights.get(names[0], None))
            if W_fp is None:
                for h in handles:
                    h.remove()
                raise RuntimeError(
                    f"requant_layer layers.{layer_idx}.{names[0]}: these token weights need the "
                    "original weight on every rank, but it was not kept on this rank."
                )
            state["weight"] = W_fp
            state["deferred_weight"] = weight_site
        if site is not None:
            # (2/n) (T - W D) D^T and its per-row energy, with the original
            # weight: every rank accumulates its shard, so every rank needs it.
            q_key = f"model.layers.{layer_idx}.{names[0]}"
            W_fp = fp_weights.get(q_key, fp_weights.get(names[0], None))
            if W_fp is None:
                for h in handles:
                    h.remove()
                raise RuntimeError(
                    f"requant_layer layers.{layer_idx}.{names[0]}: a residual-target solve needs "
                    "the original weight on every rank, but it was not kept on this rank."
                )
            state["weight"] = W_fp
            state["cross"] = torch.zeros(W_fp.shape[0], cols, device=hdev, dtype=stats_dtype)
            state["site_energy"] = torch.zeros(W_fp.shape[0], device=hdev, dtype=stats_dtype)
        if exact_threshold and use_dxxt:
            # Per output row of every refined member: (2/n) sum_t [W (X_t - U_t)]^2
            # with the original weight. Every rank accumulates its shard (the
            # merge below needs all of them), so every rank needs the weight.
            energy, pairs = {}, []
            for name in names:
                q_key = f"model.layers.{layer_idx}.{name}"
                if q_key not in quantizers:
                    continue
                W_fp = fp_weights.get(q_key, fp_weights.get(name, None))
                if W_fp is None:
                    for h in handles:
                        h.remove()
                    raise RuntimeError(
                        f"requant_layer layers.{layer_idx}.{name}: requant.threshold=exact needs "
                        "the original weight of every paired linear on every rank to measure its "
                        "row loss, but it was not kept on this rank."
                    )
                energy[name] = torch.zeros(W_fp.shape[0], device=hdev, dtype=stats_dtype)
                pairs.append((energy[name], W_fp))
            state["energy"], state["row_energy"] = energy, pairs
        group_states.append(state)

        handles.append(first_mod.register_forward_pre_hook(_GroupStatsHook(state, layer_idx, gate, stop)))

    sample_indices = list(sample_indices)
    sited = any(state is not None and state["site"] is not None for state in group_states)
    if sited:
        residual.rewind()
    # A weights-only source (its sites are scored against paired outputs
    # here) is stepped through the reference batches like ``residual``.
    reader_weighted = any(
        state is not None and state.get("reader_weight") is not None for state in group_states
    )
    if reader_weighted and sited and reader_source is not residual:
        for h in handles:
            h.remove()
        raise RuntimeError(
            f"requant_layer layers.{layer_idx}: the reader weights and the residual targets of one "
            "collection pass must come from the same ResidualTargets object."
        )
    weights_only = (
        stream_source is not None
        and not (sited and stream_source is residual)
        and any(state is not None and state.get("token_weight") is not None for state in group_states)
    )
    if weights_only:
        stream_source.rewind()
    deferred = [
        state for state in group_states if state is not None and state.get("deferred_weight") is not None
    ]
    # The object whose hooks record the quantized stream's residual states.
    recorder = residual if sited else stream_source if deferred or reader_weighted else None
    events = [state["names"][0] for state in group_states if state is not None]
    eligible = early_stop and not any(state is not None and state["routed"] for state in group_states)
    if recorder is not None:
        # The states the targets and weights of this pass start from.
        sites = [recorder.site_for(state["names"]) for state in group_states if state is not None]
        events += sorted({key for site in sites if site is not None for key in (site.start, site.inject) if key})
        # Parallel branches add to the sum of such a site after its projection ran.
        eligible = eligible and not any(site is not None and (site.parallel or site.gated) for site in sites)
        recorder.on_state["student"] = stop.seen
    stop.expect(events, eligible=eligible)
    if before_batch is None:
        # Complete caches are checked before any statistics forward: one entry
        # per forward, no more and no fewer.
        n_forwards = len(range(0, len(sample_indices), forward_batch_size))
        for state in group_states:
            if state is not None and state["use_dxxt"] and len(state["fp_cache"]) != n_forwards:
                for h in handles:
                    h.remove()
                raise RuntimeError(
                    f"requant_layer layers.{layer_idx}.{state['names'][0]}: "
                    f"{len(state['fp_cache'])} full-precision input batches for "
                    f"{n_forwards} quantized calibration forwards; the streams are not paired."
                )
    stats_products = contextlib.ExitStack()
    stats_products.enter_context(hessian_product_dtype(stats_product_dtype))
    stats_products.enter_context(residual_arithmetic(getattr(args, "requant_arithmetic", None)))
    try:
        for start in range(0, len(sample_indices), forward_batch_size):
            indices = sample_indices[start : start + forward_batch_size]
            batch_size = len(indices)
            if before_batch is not None:
                # Not a statistics forward: the hooks stay registered but idle.
                gate["on"] = False
                try:
                    before_batch(indices)
                finally:
                    gate["on"] = True
            for cache in unread_caches:
                cache.clear()
            with recorder.student() if recorder is not None else contextlib.nullcontext(), stop.forward():
                if forward_batch is not None:
                    forward_batch(indices)
                else:
                    context = {
                        "attention_mask": attention_mask,
                        "position_ids": position_ids,
                        "position_embeddings": position_embeddings,
                    }
                    layer(
                        inps[indices].to(dev),
                        **{
                            key: resize_batch_context(value, context_batch_size, batch_size)
                            for key, value in context.items()
                            if value is not None  # never inject a keyword the block may not take
                        },
                    )
            if sited:
                for state in group_states:
                    if state is not None and state["site"] is not None:
                        _fold_site_batch(state, residual, layer_idx)
                residual.advance()
            for state in deferred:
                _fold_weighted_paired_batch(state, token_weight_source, token_weight_mode, layer_idx)
            if weights_only:
                stream_source.advance()
    finally:
        stats_products.close()
        for h in handles:
            h.remove()
        if recorder is not None:
            recorder.on_state["student"] = None
    for state in group_states:
        if state is not None and state["use_dxxt"] and state["cache_pos"] != len(state["fp_cache"]):
            raise RuntimeError(
                f"requant_layer layers.{layer_idx}.{state['names'][0]}: "
                f"{len(state['fp_cache'])} full-precision input batches for "
                f"{state['cache_pos']} quantized calibration forwards; the streams are not paired."
            )
    if token_mask is not None:
        _finish_token_filters(group_states, token_mask, layer_idx)

    world = distributed.get_world_size()
    rank = distributed.get_rank()
    sync_names: list[str] = []
    name_to_owner: dict[str, int] = {}
    jobs: list[_RequantJob] = []
    objectives = {"paired": 0, "residual": 0, "h_only": 0, "h_only_routed": 0, "unobserved": 0}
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

    # Row energies first: token-weighted like H (the same reduction on a
    # vector), one small all-reduce per paired linear, before the Hessian
    # merge below rescales nothing they depend on.
    for state in group_states:
        if state is None:
            continue
        for acc in (state.get("energy") or {}).values():
            distributed.merge_hessian_(acc, None, float(state["n_acc"]), device=dev, group=group)
        if state["site"] is not None:
            for acc in (state["cross"], state["site_energy"]):
                distributed.merge_hessian_(acc, None, float(state["n_acc"]), device=dev, group=group)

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
    # Global token counts: every rank sees the same numbers, so every rank
    # takes the same skip decisions below (and the same collectives follow).
    n_totals = distributed.merge_hessians_batched_(
        merge_entries, device=dev, group=group
    )

    # -- Per-group ReQuant application ------------------------------------
    # Collect owned jobs first, then solve with shape-batched ReQuant when
    # ``solve_intra_parallel > 1``. H_orig/dXXT are read-only inside the solve.
    for state, n_total in zip(merge_states, n_totals):
        names = state["names"]
        use_dxxt = state["use_dxxt"]
        # No token on any rank (an unrouted expert): there is nothing to
        # refine against. The linears keep their Phase-1 weights and grids.
        unobserved = float(n_total) == 0.0
        _require_finite_statistics(
            f"layer {layer_idx} {'/'.join(names)}",
            H=state["H"], dXXT=state["dXXT"] if use_dxxt else None, cross=state.get("cross"),
            row_energy=state.get("site_energy"),
            **{f"row_energy[{name}]": acc for name, acc in (state.get("energy") or {}).items()},
        )
        # ReQuant solves against the statistics as collected, which the
        # group's jobs share read-only.
        H_orig, dXXT = _phase2_statistics(state["H"], state["dXXT"] if use_dxxt else None)
        cross = _observed_cross(state["cross"], H_orig) if state["site"] is not None else None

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
            mod = unwrap_weight_module(mod)

            owner = (
                distributed.owner_for_linear(name, world)
                if expert_parallel_solve
                else rank
            )
            if unobserved:
                # Not solved and not broadcast: every rank already holds the
                # same Phase-1 weights.
                objectives["unobserved"] += int(not expert_parallel_solve or owner == rank)
                continue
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
                lambda_anchor=0.0,
                min_gain_eps=min_gain_eps,
                early_stop_consecutive_cols=early_stop_cols,
                quiet=False,
                strategy=strategy,
                threshold=threshold,
                # The statistics of a writer with two shares are those of the compensated residual.
                compensation=compensation if state["shares"] is None else 1.0,
                compensation_bound=compensation_bound,
                solve_dtype=solve_dtype,
            )
            site = state["site"]
            objectives[
                "residual" if site is not None
                else "paired" if use_dxxt else "h_only_routed" if state["routed"] else "h_only"
            ] += 1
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
                        _build_layer_job_inputs, W_fp=W_fp, quantizer=quantizer, dev=dev
                    ),
                    shape=tuple(mod.weight.shape),
                    dtype=torch.float32,
                    row_energy=(
                        state["site_energy"] if site is not None
                        else (state.get("energy") or {}).get(name) if use_dxxt else None
                    ),
                    cross=cross,
                )
            )
            if drop_mismatch or _drops_mismatch(drop_at, layer_idx, name) or compensation == 0.0:
                if not drop_mismatch and compensation != 0.0 and (jobs[-1].dXXT is not None or jobs[-1].cross is not None):
                    logger.info(
                        "layer %d: diagnostic AQ_EXP_DROP_MISMATCH_AT solves %s against the shared inputs only",
                        layer_idx, name,
                    )
                jobs[-1].dXXT = jobs[-1].cross = jobs[-1].row_energy = None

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
    state = dXXT = H_orig = None
    started = time.time()
    results = _execute_requant_jobs(jobs, workers=intra_parallel, device=dev)
    if _ACTIVE_TALLY is not None:
        if torch.device(dev).type == "cuda":
            torch.cuda.synchronize(dev)
        _ACTIVE_TALLY.seconds += time.time() - started
    total_updates = 0
    for name, n_upd in results:
        total_updates += n_upd
        if batch_width <= 1:
            logging.debug(
                "requant_layer layers.%d.%s sweeps=%d updates=%d",
                layer_idx, name, sweeps, n_upd,
            )
    if batch_width > 1 and results:
        logger.debug(
            "requant_layer layers.%d: %d linears, %d total updates "
            "(sweeps=%d shape_batched max_batch=%d)",
            layer_idx,
            len(results),
            total_updates,
            sweeps,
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
    if zero_scale_names:
        objectives["zero_scale"] = len(zero_scale_names)
    return objectives
