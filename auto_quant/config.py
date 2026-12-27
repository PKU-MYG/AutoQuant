"""AutoQuant configuration schema.

A small :class:`BaseConfig` mixin gives every config ``new`` / ``load`` /
``save`` / ``asdict`` / ``update_with`` helpers, string-valued options are
:class:`StrEnum` members, and each field is documented with an attribute
docstring instead of an inline comment.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any, ClassVar, Iterable, Optional, Type, TypeVar

from auto_quant.exceptions import AutoQuantConfigurationError

__all__ = [
    "StrEnum",
    "BaseConfig",
    "Algorithm",
    "ReQuantStrategy",
    "ReQuantMismatch",
    "ReQuantThreshold",
    "ReQuantPolicy",
    "REMOVED_REQUANT_OPTIONS",
    "resolve_requant_policy",
    "check_quant_config_supported",
    "parse_calib_act_quant",
    "QKAcceptance",
    "QKObjective",
    "QKRefineMode",
    "QKRefineHParams",
    "ReQuantDirComp",
    "ReQuantDirCompRobust",
    "ReQuantCrossLayerVal",
    "ReQuantHParams",
    "QuantConfig",
    "CalibrationConfig",
    "ExperimentConfig",
    "resolve_requant_selector",
]

C = TypeVar("C", bound="BaseConfig")


class StrEnum(str, Enum):
    """String-valued enum (equivalent to Python 3.11's :class:`enum.StrEnum`)."""

    def __str__(self) -> str:
        return self.value

    def __repr__(self) -> str:
        return f"'{self.value}'"


class Algorithm(StrEnum):
    """Weight-quantization algorithm selector."""

    rtn = "rtn"
    """Round-to-nearest (phase-1)."""

    gptq = "gptq"
    """GPTQ column-wise error feedback (phase-1)."""

    gptaq = "gptaq"
    """GPTAQ activation-aware GPTQ variant (phase-1)."""

    requant = "requant"
    """RTN+ReQuant selector; the CLI normalizes this to ``rtn`` + ``use_requant``."""


class ReQuantStrategy(StrEnum):
    """Order in which ReQuant applies integer moves (same objective either way)."""

    cyclic = "cyclic"
    """Sweep the columns in order, ``num_sweeps`` times (original)."""

    parallel_greedy = "parallel_greedy"
    """Each step applies every output channel's best move at once, until none improves."""


class ReQuantMismatch(StrEnum):
    """Reference of ordinary ReQuant's Phase-2 objective (the same for every initialiser)."""

    paired = "paired"
    """Eligible linears are scored against the reference stream on fresh
    quantized-stream inputs ``U``: a projection inside a branch against its
    paired output ``W X`` (``X`` its full-precision input, through
    ``dXXT = (X - U) U^T``), a projection whose output is added to the residual
    stream against the reference residual sum minus what the quantized stream
    already carries (:mod:`auto_quant.calibration.residual_targets`). Routed
    MoE experts stay H-only (their token sets differ between the two streams)."""

    none = "none"
    """H-only: every linear scores moves against ``W U`` (shared inputs)."""


class ReQuantThreshold(StrEnum):
    """Loss the relative acceptance margin of ordinary ReQuant is a fraction of.

    A move is accepted when its gain beats ``min_gain_eps * loss / in_features``.
    Per output row the scored objective is ``L = S + K`` with
    ``S = e H e^T + 2 e c^T`` (``e = w - q``, ``c`` the cross statistic of the
    row's target) and the move-independent ``K = (2/n) |T - w D|^2``.
    """

    surrogate = "surrogate"
    """``loss = max(S, 1e-12)``: the historical rule. ``S`` omits ``K``, so on a
    linear with a reference target the margin is smaller than the stated
    fraction of the loss, down to "any decrease" where ``S <= 0``."""

    exact = "exact"
    """Default. ``loss = max(S + K, 1e-12)``, the complete nonnegative row loss
    ``(2/n) |T - q D|^2``. Collects one extra value per output row with the
    statistics (no extra ``in x in`` matrix). Equal to ``surrogate`` when
    ``min_gain_eps = 0`` and on H-only linears (``K = 0``)."""

    local = "local"
    """Experimental control (``parallel_greedy``). ``loss = max(E0, 1e-12)`` on a
    linear with a reference target, ``E0 = e0 H e0^T`` the local quantization
    error the row starts from: a fixed margin that reads neither the cross
    statistic nor ``K``. H-only linears keep the tracked rule."""

    reducible = "reducible"
    """Experimental control (``parallel_greedy``). ``loss = max(S + R, 1e-12)``
    with ``R = c (H + delta I)^-1 c^T`` and ``delta = damp_percent-style 0.01 *
    mean(diag H)``: the row loss above its ridge-regularised lower bound, i.e.
    without the part ``K - R`` no weight can remove. Equal to ``exact`` on
    H-only linears."""


class ReQuantCompensationBound(StrEnum):
    """Experimental per-row bound on the mismatch a paired solve compensates."""

    none = "none"
    """Default: every row fits ``W D + compensation (T - W D)``."""

    local = "local"
    """Row ``i`` fits ``W D + a_i compensation (T - W D)`` with
    ``a_i = min(1, sqrt(E0_i / K_i))`` (``1`` where ``K_i = 0``), frozen for
    the solve: its compensated mismatch energy never exceeds its local
    quantization error ``E0_i``. ``H`` is unchanged."""


class ReQuantTokenWeight(StrEnum):
    """Experimental token weights of the Phase-2 statistics of residual-stream writers."""

    none = "none"
    """Default: every calibration token counts the same."""

    rmsnorm = "rmsnorm"
    """``omega_t = b / (b + r_t^2)`` with ``r_t^2`` the mean square of the
    reference residual sum the projection writes into at token ``t`` and ``b``
    its calibration-wide median: tokens whose stream norm is far above the
    median count like their error after the next RMSNorm, the others as
    before."""

    rms = "rms"
    """``omega_t = b / r_t^2``: the first-order error after the next RMSNorm for
    every token (``b`` only fixes the scale, which no decision reads)."""

    radial = "radial"
    """No weight; the mismatch of a residual-target solve loses its component
    along the reference residual sum of its token. A weightless RMSNorm maps
    ``r + a r`` to the same output as ``r``, so to first order that component
    never reaches the next normalised reader, and compensating it spends
    codes on nothing."""

    rmsnorm_radial = "rmsnorm_radial"
    """``rmsnorm`` weights and the ``radial`` projection."""

    rms_radial = "rms_radial"
    """``rms`` weights and the ``radial`` projection: with compensation 1 the
    objective is then an upper bound of the first-order error after the next
    RMSNorm, ``|P_t (Q D_t - T_t)|^2 / r_t^2`` (``P_t`` removes the direction of
    the reference sum), tight when the projection's own error is not radial."""

    rmsnorm_sym = "rmsnorm_sym"
    """``omega_t = b / (b + max(r_t^2, rhat_t^2))``: as ``rmsnorm`` with the
    larger of the two streams' energies, ``rhat_t`` being the quantized
    stream's value of the same residual sum under the original weight (the
    state the solve's mismatch is measured from). For unit vectors
    ``|x/|x| - y/|y||^2 <= 4 |x - y|^2 / max(|x|, |y|)^2``, so the weighted
    mismatch bounds the error after the next normalisation whichever stream
    carries the large norm: a token that is massive in only one of the two
    streams (the reference wrote a massive activation the quantized model did
    not, or the reverse) counts at most like ``4 b``, where the reference-only
    weight would count its whole norm. Residual-target solves only."""

    rms_sym = "rms_sym"
    """``omega_t = b / max(r_t^2, rhat_t^2)``."""

    rmsnorm_sym_radial = "rmsnorm_sym_radial"
    """``rmsnorm_sym`` weights and the ``radial`` projection."""

    rms_sym_radial = "rms_sym_radial"
    """``rms_sym`` weights and the ``radial`` projection."""

    mismatch = "mismatch"
    """``omega_t = b / (b + m_t^2)`` with ``m_t^2`` the mean square of the
    residual-sum mismatch of the token (reference sum minus the quantized
    stream's sum under the original weight) and ``b`` the median token energy
    of the reference sum: one Cauchy reweighting step with scale ``b``. A
    token keeps its weight unless its two streams differ by about a typical
    token's whole energy; no token's weighted mismatch energy exceeds ``b``.
    Unlike the ``*_sym`` weights, a token that is massive in both streams and
    agrees keeps its full weight."""

    norm_residual = "norm_residual"
    """RMSNorm-aware residual objective: exact row-separable
    Gauss-Newton majorizer of ``sum_t ||nu(Y_f,t) - nu(S_q,t + Q x_q,t)||^2``
    around ``y_W,t = S_q,t + W x_q,t`` with ``omega_t = b / (||y_W,t||^2 + d*eps)``
    and tangential directional target ``r_W,t (I - nu_W nu_W^T)(nu(Y_f) - nu_W)``."""

    norm_residual_sym = "norm_residual_sym"
    """As ``norm_residual`` with symmetric denominator ``max(r_W,t^2, r_f,t^2)``."""


class ReQuantTokenMask(StrEnum):
    """Tokens whose mismatch Phase-2 does not compensate (:mod:`auto_quant.kernels.token_mask`)."""

    none = "none"
    """Every token counts (default)."""

    cumulative = "cumulative"
    """Every projection group selects the ``token_mask_ratio`` of all calibration tokens with the largest input
    mismatch ``|x_fp - x_q|^2``. They are left out of its own compensation and of that of every later stage and
    block, of both parts of a residual writer's target. ``H`` keeps every token."""


class ReQuantDirComp(StrEnum):
    """Experimental direction-aware SwiGLU compensation starting from H-only."""

    none = "none"
    """Off (default)."""

    gate = "gate"
    """Direction-aware gate_proj compensation starting from matched H-only Q0."""

    gate_up = "gate_up"
    """Alternating direction-aware gate_proj and refreshed up_proj compensation."""


class ReQuantDirCompRobust(StrEnum):
    """Experimental robust token weighting rho_t = b / (b + ell_t) of ``dir_comp``."""

    none = "none"
    mean = "mean"
    rms = "rms"
    median_pos = "median_pos"
    mismatch = "mismatch"


class ReQuantCrossLayerVal(StrEnum):
    """Experimental cross-layer validation candidate selection."""

    none = "none"
    dir_comp = "dir_comp"
    existing = "existing"


class ReQuantPrecision(StrEnum):
    """Experimental arithmetic of the Phase-2 statistics and solves."""

    default = "default"
    """float32 products and accumulators (float64 row energies), float32 solves."""

    high = "high"
    """float64 products, accumulators and solves."""

    mixed = "mixed"
    """float32 per-batch products accumulated in float64, float64 solves: the
    accumulation and the solver arithmetic at double precision for the cost of
    the default (a float64 product costs a consumer GPU ~35x a float32 one)."""


class ReQuantArithmetic(StrEnum):
    """Where the residual of a reference-stream statistic is formed.

    The two compute the same statistics in exact arithmetic; H-only solves
    form no residual and are identical under both.
    """

    corrected = "corrected"
    """``X_f - X_q`` / ``T - W D`` is subtracted on the operands as recorded and
    scaled afterwards, so equal streams give exactly 0; ``precision=high`` forms
    targets, energies and token weights in float64 as well; direction-aware
    compensation carries its refreshed block output in float32."""

    historical = "historical"
    """The control of historical comparisons, bit for bit what commit 15ffe45
    (and, with ``compensation=1``, the coefficient-free release 203ebe7) computed: both operands are scaled and rounded before the subtraction,
    targets and token weights are float32 whatever ``precision`` says, and the
    refreshed block output of direction-aware compensation is rounded back to
    the model dtype after every chunk. Continues checkpoints written that way."""


class ReQuantReferenceScope(StrEnum):
    """Experimental: which Phase-2 solves read the reference stream.

    The reference-stream objective has three terms: (a) the incoming stream
    error at a residual-stream writer, (b) the writer's own paired input and
    (c) the paired input of every other projection. (b) and (c) are
    regressions on a noisy regressor: least squares answers the noise of the
    quantized input with a smaller coefficient, so the projection responds
    less to the token's own signal. (a) is a regression on the input the
    writer actually has and does not shrink.
    """

    default = "default"
    """The complete objective, whatever the initialiser: (a) + (b) at the residual
    writers, (c) elsewhere."""

    paired = "paired"
    """(b) + (c): every projection, a residual writer included, against its own
    paired output; no residual sum is read. What GPTQ / GPTAQ + ReQuant computed
    before the complete objective became their default as well: it continues
    checkpoints of such a run."""

    writers = "writers"
    """(a) + (b): residual writers are solved against the reference residual sum,
    every other projection against shared inputs."""

    writers_stream = "writers_stream"
    """(a) only: residual writers are solved against their own output on the
    quantized input plus the incoming stream error, every other projection
    against shared inputs."""

    stream_and_readers = "stream_and_readers"
    """(a) + (c): residual writers as in ``writers_stream``, every other
    projection against its paired input."""


#: ``requant.reference_scope`` as the research arm that implements it.
REFERENCE_SCOPE_ARM = {
    ReQuantReferenceScope.paired.value: "U",
    ReQuantReferenceScope.writers.value: "W",
    ReQuantReferenceScope.writers_stream.value: "R",
    ReQuantReferenceScope.stream_and_readers.value: "RP",
}


class ReQuantReaderWeight(StrEnum):
    """Experimental: token weights of the paired-input statistics of a branch's input projections.

    The paired-input objective of a projection that reads the residual stream
    (attention ``q/k/v`` / ``in_proj_*``, MLP ``gate/up``) regresses the
    reference pre-activation on the quantized input. That corrects for a
    *perturbed* input: it presumes the two streams hold the same token state
    up to noise. A token whose state differs between the streams by about a
    typical token's whole energy (a massive activation one stream wrote at a
    position where the other did not) is not such a pair. It still enters
    ``H``, ``dXXT`` and the row energy like every other token, and the
    regression then answers the direction it shares with consistent tokens
    (the tokens that are massive in both streams) with a mixture of both.
    """

    none = "none"
    """Every token counts alike (the default objective)."""

    mismatch = "mismatch"
    """``omega_t = b / (b + m_t^2)``: ``m_t^2`` the mean square of the difference
    of the two streams' states at the branch input (the block input for an
    attention branch, the stored attention sum for an MLP branch) and ``b`` the
    calibration-wide median token energy of the reference state there. The
    weight of ``token_weight=mismatch`` (one Cauchy reweighting step with the
    median token energy as scale), read where the branch reads instead of
    where it writes. ``H``, ``dXXT`` and the row energy of the paired
    statistics are weighted alike; residual writers, shared-input and routed
    solves are untouched, and so are the Phase-1 statistics of GPTQ / GPTAQ."""

    energy_ratio = "energy_ratio"
    """``omega_t = min(e_t, ehat_t) / max(e_t, ehat_t)``: ``e_t`` and ``ehat_t`` the
    mean squares of the token's state at the branch input in the reference and
    in the quantized stream. No scale and no calibration statistic: a token
    keeps its weight when both streams give it the same energy, whatever that
    energy is (a token that is massive in both streams is a consistent pair
    and counts in full), and loses it in proportion when one stream holds a
    massive activation where the other does not. Weighted and scoped as
    ``mismatch``."""


#: Default compensation coefficient of ordinary Phase-2 (``requant.compensation``; the
#: removed ``requant.beta`` / ``--requant-beta`` stay refused). With ``D`` the inputs the
#: stored weight multiplies, ``W`` the original weight and ``T`` a solve's reference target
#: (the paired output ``W X`` of a projection inside a branch, the reference residual sum
#: at a residual writer), a paired solve fits
#:
#:     T_c = W D + compensation * (T - W D),
#:
#: so its cross statistic is ``compensation * c`` and its row constant
#: ``compensation ** 2 * K`` (``c``, ``K`` as collected for ``T``). The solves apply it
#: (:func:`auto_quant.kernels.requant.phase2_compensation`); shared-input (H-only) solves,
#: routed experts and ``mismatch=none``, have neither term and do not change. One default
#: shared by every model and initializer, not tuned per model. ``1`` is the full reference
#: target, which the coefficient-free releases (run identity v7) fitted.
REQUANT_COMPENSATION = 0.5

#: Options of ``quant.requant`` that no longer exist, with what replaced them.
REMOVED_REQUANT_OPTIONS = {
    "beta": (
        "requant.beta was removed. Phase-2 compensates "
        f"{REQUANT_COMPENSATION:g} of the mismatch by default: with requant.mismatch=paired a "
        "projection inside a branch is refined toward its paired reference output and a "
        "projection that writes the residual stream toward the reference residual sum, fitting "
        f"W D + {REQUANT_COMPENSATION:g} (T - W D). requant.compensation selects another strength "
        "of that objective (1: the full reference target); requant.mismatch=none is the "
        "shared-input (H-only) objective that beta=0 selected. Remove the option"
    ),
    "rtn_calibration_schedule": (
        "requant.rtn_calibration_schedule was removed. RTN + ReQuant always collects a "
        "projection's statistics after everything that feeds it was refined and written back "
        "(what dependency_aware selected); the block-wide single_pass collection no longer "
        "exists. Remove the option"
    ),
}


def removed_requant_option_error(name: str, spelled: str | None = None) -> "AutoQuantConfigurationError":
    """The error for the removed ``quant.requant`` option ``name`` (as ``spelled`` by the user)."""
    text = REMOVED_REQUANT_OPTIONS[name]
    if spelled:
        text = f"{spelled}: {text}"
    return AutoQuantConfigurationError(text + ".")


class QKRefineMode(StrEnum):
    """Phase-2 solver of each attention block's ``q_proj`` / ``k_proj``."""

    independent = "independent"
    """Ordinary per-linear ReQuant, like every other linear (original)."""

    alternating = "alternating"
    """Joint refinement of the pair against the teacher (see :class:`QKObjective`)."""


class QKObjective(StrEnum):
    """Objective of the joint (``alternating``) Q/K solver.

    The old alias ``softmax`` is rejected as ambiguous: name the legacy
    surrogate ``teacher_topk_kl_surrogate`` explicitly.
    """

    attention_kl = "attention_kl"
    """Full teacher-to-student attention KL over every visible key, with exact acceptance (default)."""

    attention_prob_mse = "attention_prob_mse"
    """Half squared post-softmax probability error, with exact acceptance."""

    teacher_topk_kl_surrogate = "teacher_topk_kl_surrogate"
    """Legacy: second-order attention KL at the teacher over each query's top-k keys."""

    logit = "logit"
    """Legacy: raw pre-softmax logit MSE (can wreck attention when q/k carry large biases)."""


class QKAcceptance(StrEnum):
    """Acceptance granularity of the full objectives (``attention_kl`` / ``attention_prob_mse``)."""

    scalar = "scalar"
    """Verify every proposed code alone against the latest committed state; commit on a strict decrease (default)."""

    block = "block"
    """Verify and commit a whole proposed block on its endpoint loss (codes inside it may raise the loss)."""


class BaseConfig:
    """Mixin adding construction/serialization helpers to dataclass configs."""

    # Inherited by subclasses. An alias is applied only when the *target* field
    # exists on that subclass, so unused remaps are ignored rather than accepted.
    _FIELD_ALIASES: ClassVar[dict[str, str]] = {
        "gptq_plus_root": "dataset_root",
        "gptq_plus_tie_gating": "tie_gating",
    }

    def __post_init__(self) -> None:
        # A dict for a nested config means the same as in :meth:`new`. Left alone, none of its settings would be seen.
        for each in fields(self):  # type: ignore[arg-type]
            value = getattr(self, each.name)
            if isinstance(value, dict) and each.default_factory is not MISSING:
                setattr(self, each.name, _with_fields(each.default_factory(), value))

    @classmethod
    def new(cls: Type[C], **overrides: Any) -> C:
        """
        Build a config from defaults, applying ``overrides``.

        Nested dataclass fields accept a ``dict`` of sub-field overrides (merged
        recursively). Unknown keys raise unless remapped by ``_FIELD_ALIASES``.

        Args:
            **overrides: Field names and values to apply on top of defaults.

        Returns:
            A new config instance with defaults and ``overrides`` applied.

        Raises:
            AutoQuantConfigurationError: If an override key is not a valid field
                (and has no applicable alias).
        """
        return cls()._merge(overrides)  # type: ignore[call-arg]

    def update_with(self: C, **overrides: Any) -> C:
        """
        Return a copy with ``overrides`` applied, leaving ``self`` untouched.

        Args:
            **overrides: Field names and values to apply on the copy.

        Returns:
            A deep-copied config with ``overrides`` merged in.

        Raises:
            AutoQuantConfigurationError: If an override key is not a valid field
                (and has no applicable alias).
        """
        return self._merge(overrides)

    def asdict(self, exclude: Optional[Iterable[str]] = None) -> dict[str, Any]:
        """
        Convert this config to a plain ``dict`` suitable for YAML / JSON.

        :class:`Enum` values are serialized to their ``.value``. Nested
        dataclasses are converted recursively.

        Args:
            exclude: Optional field names to omit from the result.

        Returns:
            A deep ``dict`` representation of this config.
        """
        out = asdict(self, dict_factory=_dict_factory)  # type: ignore[call-overload]
        for name in exclude or ():
            out.pop(name, None)
        return out

    def save(self, path: str) -> None:
        """
        Serialize this config to a YAML file.

        Args:
            path: Destination file path. Overwrites if it already exists.
        """
        import yaml

        with open(path, "w") as f:
            yaml.safe_dump(self.asdict(), f, sort_keys=False)

    @classmethod
    def load(cls: Type[C], path: str, overrides: Optional[dict[str, Any]] = None) -> C:
        """
        Load a config from a YAML file, then apply optional ``overrides``.

        Args:
            path: Path to a YAML file whose top-level mapping matches this schema.
            overrides: Extra field overrides applied after the file contents.
                Defaults to no extra overrides.

        Returns:
            A config instance built from the file (and ``overrides``, if any).

        Raises:
            AutoQuantConfigurationError: If the file or ``overrides`` contain an
                unknown field (with no applicable alias).
        """
        import yaml

        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        return cls.new(**raw)._merge(overrides or {})

    def _merge(self: C, overrides: dict[str, Any]) -> C:
        """
        Deep-copy ``self`` and apply ``overrides``, including nested dataclasses.

        Legacy keys listed in ``_FIELD_ALIASES`` are rewritten when the alias
        target exists on this class and was not also supplied explicitly. Nested
        :class:`BaseConfig` values are merged via ``_merge``; other dataclasses
        are reconstructed from ``{**asdict(current), **value}``.

        Args:
            overrides: Mapping of field name (or legacy alias) to new value.

        Returns:
            A new config instance; ``self`` is never mutated.

        Raises:
            AutoQuantConfigurationError: If a key is unknown and cannot be aliased.
        """
        result = deepcopy(self)
        valid = {f.name for f in fields(result)}  # type: ignore[arg-type]
        for key, value in overrides.items():
            if key not in valid:
                alias = self._FIELD_ALIASES.get(key)
                if alias is not None and alias in valid and alias not in overrides:
                    key = alias
                else:
                    raise AutoQuantConfigurationError(
                        f"Unknown field {key!r} for {type(self).__name__}"
                    )
            setattr(result, key, _with_fields(getattr(result, key), value))
        return result


def _with_fields(current: Any, value: Any) -> Any:
    """``value``, or the nested config ``current`` with the fields a dict ``value`` names."""
    if not (is_dataclass(current) and isinstance(value, dict)):
        return value
    if isinstance(current, BaseConfig):
        return current._merge(value)
    return type(current)(**{**asdict(current), **value})


def _dict_factory(items: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    """``dataclasses.asdict`` factory that flattens enums to their values."""
    return {k: (v.value if isinstance(v, Enum) else v) for k, v in items}


def _default_rotation() -> Any:
    # Lazy import breaks the config <- rotation.config <- config cycle.
    from auto_quant.algorithms.transforms.rotation.config import RotationConfig

    return RotationConfig()


@dataclass
class QKRefineHParams(BaseConfig):
    """Phase-2 solver for ``q_proj`` / ``k_proj`` (only with ``use_requant``).

    ``mode=independent`` (default) gives them ordinary ReQuant with the
    parent :class:`ReQuantHParams`. ``mode=alternating`` replaces it: right
    after Phase-1 the pair's integer codes are refined together, on the same
    fixed grid, against the full-precision teacher
    (:func:`~auto_quant.kernels.qk_refine.alternating_qk_refine`). Each round
    sweeps Q with K fixed, then K with the updated Q. The default objective is
    the full teacher-to-student attention KL with scalar acceptance: every
    committed code strictly lowers the exact KL. Legacy objectives need
    explicit selection. Options left at ``None`` take the selected
    objective's defaults, and options that do not apply to it are rejected
    (:func:`~auto_quant.kernels.qk_refine.resolve_qk_objective`). With
    ``guard`` a sweep is kept only if the block's attention-output error does
    not rise. None of
    ReQuant's ``num_sweeps``, ``num_candidates``, ``min_gain_eps``,
    ``lambda_anchor`` or ``strategy`` applies to the joint solver, and the
    fields below apply to nothing else.
    """

    mode: QKRefineMode = QKRefineMode.independent
    """``independent`` or ``alternating`` (see the class docstring)."""

    rounds: int = 4
    """Alternating rounds (each one Q sweep and one K sweep); stops early when a round moves nothing."""

    radius: int = 2
    """Largest integer step ``|delta code|`` of one move (each move picks the best legal step)."""

    block: int = 64
    """Columns per exact intra-block refresh of the joint solver (speed only, not the result)."""

    objective: QKObjective = QKObjective.attention_kl
    """``attention_kl`` (default), ``attention_prob_mse``, or the legacy
    ``teacher_topk_kl_surrogate`` / ``logit`` (see :class:`QKObjective`)."""

    topk: Optional[int] = None
    """``teacher_topk_kl_surrogate`` only: teacher keys kept per query (``None``: 32)."""

    temperature: Optional[float] = None
    """``teacher_topk_kl_surrogate`` only: flattening of the teacher weights within the top-k
    (``inf``: uniform; ``None``: 1)."""

    proj_weight: float = 0.0
    """Legacy objectives only: projection-preserving weight, relative to the attention term's curvature (0: off)."""

    guard: Optional[bool] = None
    """Roll back sweeps that raise the block's attention-output error on the calibration tokens
    (``None``: off for the full objectives, whose acceptance loss is the objective itself; on for legacy ones)."""

    acceptance: Optional[QKAcceptance] = None
    """Full objectives only: ``scalar`` (``None``) or ``block`` (see :class:`QKAcceptance`)."""

    tile: int = 32
    max_displacement: Optional[int] = None
    proposal_budget: int = 0
    exact_budget: int = 0
    diagnostic_limit: int = 0
    near_zero: float = 1e-10
    accept_atol: float = 1e-12


def _option(default):
    """A field added to a released configuration: keyword-only, so that positional arguments keep their meaning."""
    return field(default=default, kw_only=True)


@dataclass
class ReQuantHParams(BaseConfig):
    """What Phase-2 (ReQuant) minimises and how it searches.

    With ``x_fp`` / ``x_q`` the input of a projection in the reference / quantized stream, ``r_fp`` / ``r_q`` what its
    output is added to, and ``m_t`` = 0 for a masked token ``t`` and 1 otherwise, a dense projection is refined on

        min_Q  sum_t | (W - Q) x_q,t  +  m_t [ alpha W (x_fp,t - x_q,t)  +  beta (r_fp,t - r_q,t) ] |^2

    (the ``beta`` term at ``o_proj`` and ``down_proj`` only, which write the residual stream).

    * **Core settings**: ``mismatch`` (paired, or H-only without the bracket), ``compensation`` (alpha),
      ``residual_compensation`` (beta), ``token_mask`` with ``token_mask_ratio`` (m), ``strategy`` (order of the moves).
    * **Advanced solver settings**: ``num_sweeps``, ``num_candidates``, ``min_gain_eps``, ``threshold``,
      ``lambda_anchor``, ``early_stop_consecutive_cols``, ``calib_act_quant``.
    * **Experiments and ablations** (docs/advanced.md): ``compensation_bound``, ``token_weight``, ``reader_weight``,
      ``reference_scope``, ``precision``, ``arithmetic``, ``dir_comp*``, ``cross_layer_val*``, ``qk``.

    The defaults are those of the library. The paper's method is ``configs/w3a16/rtn-requant-token-mask.yaml``.
    """

    num_sweeps: int = 4
    """Number of coordinate-descent sweeps over the columns."""

    num_candidates: int = 2
    """``±k`` integer step candidates evaluated per move."""

    mismatch: ReQuantMismatch = ReQuantMismatch.paired
    """``paired`` (default) or ``none`` (H-only); see :class:`ReQuantMismatch`.
    The same for RTN, GPTQ and GPTAQ initialisers."""

    calib_act_quant: Optional[bool] = None
    """Low-bit activation fake-quant on the quantized calibration stream of a
    ReQuant run (``quant.a_bits`` or ``quant.k_bits`` below 16 only; otherwise identity). ``None``
    (auto) enables it, so the statistics see the deployed activations;
    ``False`` calibrates on unquantized activations. The full-precision
    reference stream is never activation-quantized. Evaluation is unaffected."""

    lambda_anchor: float = 0.0
    """Optional anchor ``lambda |Q - Q_start|^2`` pulling codes toward the Phase-1
    solution (GPTQ / GPTAQ + ReQuant only; RTN + ReQuant has no anchor and
    rejects a nonzero value). ``0`` (default, and what every preset and the
    reported experiments use) is the unregularized objective."""

    min_gain_eps: float = 0.2
    """Relative-gain threshold a move must clear to be accepted: its gain must beat
    ``min_gain_eps * loss / in_features``, with ``loss`` chosen by ``threshold``.
    ``0`` accepts every strict decrease of the objective."""

    threshold: ReQuantThreshold = ReQuantThreshold.exact
    """What ``min_gain_eps`` is relative to (:class:`ReQuantThreshold`): ``exact``
    (default; the complete row loss ``(2/n) |T - q D|^2``) or ``surrogate`` (the
    historical rule, which leaves the move-independent part of that loss out).
    The objective and its minimisers are the same; only which improving moves
    count as too small differs. ``local`` and ``reducible`` are experimental
    controls."""

    compensation: float = _option(REQUANT_COMPENSATION)
    """Input mismatch: share alpha of ``W (x_fp - x_q)`` that a paired solve compensates, in [0, 1]
    (default :data:`REQUANT_COMPENSATION`, also for ``None``). While ``residual_compensation`` is unset it is the share
    of the whole mismatch: the solve fits ``W D + alpha (T - W D)``. ``1`` is the full reference target; ``0`` drops
    the cross terms and keeps a weighted ``H``. Also the coefficient of the directional step of ``dir_comp``.
    GPTAQ's ``quant.alpha`` belongs to Phase 1 and is another number, and QuaRot's
    ``rotation.online_compensation`` is no compensation in this sense."""

    residual_compensation: Optional[float] = _option(None)
    """Residual mismatch: share beta of the incoming stream error a residual-stream writer compensates, in [0, 1]. ``None``
    (default): the share ``compensation`` compensates of everything else.

    What a writer's output misses has two parts: its own (its paired input, and the gates and injection weights
    its output is multiplied by) and the error of what that output is added to, ``T - W D = own + stream``. The
    writer fits ``W D + alpha own + beta stream`` with ``alpha = compensation``. No other projection has the
    second part. The paper preset sets 0.25."""

    compensation_bound: ReQuantCompensationBound = _option(ReQuantCompensationBound.none)
    """Experimental (:class:`ReQuantCompensationBound`); ``none`` is the default objective."""

    token_weight: ReQuantTokenWeight = _option(ReQuantTokenWeight.none)
    """Experimental (:class:`ReQuantTokenWeight`); ``none`` is the default objective."""

    precision: ReQuantPrecision = _option(ReQuantPrecision.default)
    """Experimental (:class:`ReQuantPrecision`); ``default`` is float32."""

    arithmetic: ReQuantArithmetic = _option(ReQuantArithmetic.corrected)
    """Order of subtraction and scaling in the reference-stream statistics (:class:`ReQuantArithmetic`)."""

    reference_scope: ReQuantReferenceScope = _option(ReQuantReferenceScope.default)
    """Experimental (:class:`ReQuantReferenceScope`); ``default`` is the path's own objective."""

    reader_weight: ReQuantReaderWeight = _option(ReQuantReaderWeight.none)
    """Experimental (:class:`ReQuantReaderWeight`); ``none`` is the default objective."""

    token_mask: ReQuantTokenMask = _option(ReQuantTokenMask.none)
    """``none`` (default) or ``cumulative`` (:class:`ReQuantTokenMask`); RTN + ReQuant with ``mismatch=paired``.
    Measured with ``compensation=0.5`` and ``residual_compensation=0.25`` (docs/requant.md)."""

    token_mask_ratio: float = _option(0.001)
    """Share of the calibration tokens each projection group selects under ``token_mask=cumulative``, in (0, 1)."""

    dir_comp: ReQuantDirComp = _option(ReQuantDirComp.none)
    """Experimental (:class:`ReQuantDirComp`); ``none`` is off."""

    dir_comp_robust: ReQuantDirCompRobust = _option(ReQuantDirCompRobust.none)
    """Experimental (:class:`ReQuantDirCompRobust`); ``none`` is unweighted."""

    dir_comp_top_features: int = _option(32)
    """Data-driven top-K intermediate features selected per block for direction-aware compensation."""

    dir_comp_chunk_features: int = _option(8)
    """Bounded-memory Hessian chunk size for direction-aware compensation."""

    dir_comp_rounds: int = _option(1)
    """Alternating gate/up rounds when ``dir_comp=gate_up``."""

    dir_comp_refresh: bool = _option(True)
    """Every chunk of features is solved against the block output with the previous chunks'
    moves. When False a projection's chunks all see the output from before its first move."""

    cross_layer_val: ReQuantCrossLayerVal = _option(ReQuantCrossLayerVal.none)
    """Experimental (:class:`ReQuantCrossLayerVal`); ``none`` is off."""

    cross_layer_val_tokens: str = _option("")
    """Path to independent validation token cache for cross-layer selection (never test set)."""

    cross_layer_val_samples: int = _option(64)
    """Number of independent validation windows used by cross-layer selection."""

    early_stop_consecutive_cols: int = 0
    """Stop after this many consecutive no-improvement columns (0 disables; cyclic only)."""

    strategy: ReQuantStrategy = ReQuantStrategy.cyclic
    """``cyclic`` or ``parallel_greedy``. Greedy runs at most ``num_sweeps * in_features``
    steps and stops once no output channel has an acceptable move."""

    qk: QKRefineHParams = field(default_factory=QKRefineHParams)
    """Phase-2 solver of ``q_proj`` / ``k_proj``. The fields above configure ordinary
    ReQuant: every linear, or every linear except ``q_proj`` / ``k_proj`` when
    ``qk.mode=alternating``."""

    def _merge(self, overrides: dict[str, Any]):
        """As :meth:`BaseConfig._merge`; a removed option is refused with what replaced it."""
        for key in overrides:
            if key in REMOVED_REQUANT_OPTIONS:
                raise removed_requant_option_error(key, f"quant.requant.{key}")
        merged = super()._merge(overrides)
        merged._settle()
        return merged

    def __post_init__(self) -> None:
        super().__post_init__()
        self._settle()

    def _settle(self) -> None:
        """``None``, an empty value in YAML, is the default. (``mismatch`` and ``threshold`` have to be named: the policy
        refuses ``None`` for them.)"""
        for each in fields(self):
            if getattr(self, each.name) is None and each.default is not MISSING and each.name not in ("mismatch", "threshold"):
                setattr(self, each.name, each.default)


@dataclass(frozen=True)
class ReQuantPolicy:
    """Effective ordinary Phase-2 policy of one run (:func:`resolve_requant_policy`).

    One policy for every initialiser: what a run does follows from these
    fields, not from the name of its Phase-1 algorithm.
    """

    algorithm: str
    use_requant: bool
    """``quant.use_requant`` as configured."""

    enabled: bool
    """Ordinary ReQuant refinement runs (``use_requant`` and ``num_sweeps > 0``)."""

    mismatch: str
    """Requested ``requant.mismatch``: ``paired`` or ``none``."""

    paired: bool
    """Eligible linears (dense, shared expert) are refined against the reference
    stream. False for ``mismatch=none`` and when nothing is refined."""

    alpha: Optional[float]
    """GPTAQ Phase-1 strength (``None`` for other algorithms). Phase 1 only."""

    a_bits: int
    calib_act_quant: bool
    """The quantized calibration stream is activation fake-quantized."""

    threshold: str = ReQuantThreshold.exact.value
    """Requested ``requant.threshold``: ``exact``, ``surrogate``, ``local`` or ``reducible``."""

    min_gain_eps: float = 0.2

    compensation: float = REQUANT_COMPENSATION
    residual_compensation: Optional[float] = None
    """Share of the incoming stream error the residual writers compensate where it is not ``compensation``
    (0 and ``beta`` are resolved to the scope ``writers_stream`` with ``compensation = beta``)."""
    compensation_bound: str = ReQuantCompensationBound.none.value
    token_weight: str = ReQuantTokenWeight.none.value
    precision: str = ReQuantPrecision.default.value
    reference_scope: str = ReQuantReferenceScope.default.value
    reader_weight: str = ReQuantReaderWeight.none.value
    token_mask: str = ReQuantTokenMask.none.value
    token_mask_ratio: float = 0.001
    dir_comp: str = ReQuantDirComp.none.value
    dir_comp_robust: str = ReQuantDirCompRobust.none.value
    dir_comp_top_features: int = 32
    dir_comp_chunk_features: int = 8
    dir_comp_rounds: int = 1
    dir_comp_refresh: bool = True
    cross_layer_val: str = ReQuantCrossLayerVal.none.value
    cross_layer_val_tokens: str = ""
    cross_layer_val_samples: int = 64
    arithmetic: str = ReQuantArithmetic.corrected.value
    k_bits: int = 16

    @property
    def direction_aware(self) -> bool:
        """Direction-aware compensation refines the MLP input projections."""
        return self.enabled and self.dir_comp != ReQuantDirComp.none.value

    @property
    def compares_paired(self) -> bool:
        """Some candidate of the run is refined against the reference stream."""
        return self.enabled and (self.paired or self.cross_layer_val == ReQuantCrossLayerVal.existing.value)

    @property
    def residual_targets(self) -> bool:
        """The residual writers are refined against sums of the residual stream, not their own paired output."""
        return self.paired and self.reference_scope != ReQuantReferenceScope.paired.value

    @property
    def effective_arithmetic(self) -> str:
        """The residual arithmetic of the run; ``historical`` where no refinement forms a residual.

        Runs without a reference mismatch keep the bits (and the identity)
        they always had, Phase-1 of plain GPTAQ included.
        """
        if self.compares_paired or self.direction_aware:
            return self.arithmetic
        return ReQuantArithmetic.historical.value

    @property
    def effective_reader_weight(self) -> str:
        """Token weights of the paired input-side statistics; ``none`` when nothing is paired."""
        return self.reader_weight if self.enabled and self.paired else ReQuantReaderWeight.none.value

    @property
    def masks_tokens(self) -> bool:
        """Tokens with an extreme mismatch are left out of the compensation, cumulatively."""
        return self.enabled and self.paired and self.token_mask != ReQuantTokenMask.none.value

    @property
    def effective_threshold(self) -> str:
        """The margin rule paired linears use; ``surrogate`` when none is paired."""
        if not (self.enabled and self.paired):
            return ReQuantThreshold.surrogate.value
        return self.threshold

    @property
    def row_constant(self) -> bool:
        """Paired linears collect their per-row mismatch energy with the statistics."""
        return self.enabled and self.paired and (
            self.threshold != ReQuantThreshold.surrogate.value
            or self.compensation_bound != ReQuantCompensationBound.none.value
        )

    @property
    def effective_token_weight(self) -> str:
        """Token weights of the residual-stream writers; ``none`` when nothing is refined."""
        return self.token_weight if self.enabled else ReQuantTokenWeight.none.value

    def experimental(self) -> dict:
        """The experimental controls that are on: :meth:`non_default` without the settings of the objective itself."""
        return {key: value for key, value in self.non_default().items() if key not in OBJECTIVE_SETTINGS}

    def non_default(self) -> dict:
        """What differs from the default computation (empty: nothing), as run identities record it."""
        out = {}
        if self.compares_paired and float(self.compensation) != REQUANT_COMPENSATION:
            out["compensation"] = float(self.compensation)
        if self.direction_aware and float(self.compensation) != REQUANT_COMPENSATION:
            # Its own key: with mismatch=none the coefficient enters nowhere else.
            out["dir_comp_compensation"] = float(self.compensation)
        if self.paired and self.residual_compensation is not None:
            out["residual_compensation"] = float(self.residual_compensation)
        if self.enabled and self.paired and self.compensation_bound != ReQuantCompensationBound.none.value:
            out["compensation_bound"] = self.compensation_bound
        if self.effective_token_weight != ReQuantTokenWeight.none.value:
            out["token_weight"] = self.token_weight
        if self.enabled and self.precision != ReQuantPrecision.default.value:
            out["precision"] = self.precision
        if self.enabled and self.paired and self.reference_scope != ReQuantReferenceScope.default.value:
            # ``paired`` was the default of GPTQ / GPTAQ + ReQuant and is recorded as their targets.
            if self.algorithm == "rtn" or self.residual_targets:
                out["reference_scope"] = self.reference_scope
        if self.effective_reader_weight != ReQuantReaderWeight.none.value:
            out["reader_weight"] = self.reader_weight
        if self.masks_tokens:
            out["token_mask"], out["token_mask_ratio"] = self.token_mask, float(self.token_mask_ratio)
        if self.enabled and self.dir_comp != ReQuantDirComp.none.value:
            out["dir_comp"] = self.dir_comp
            if self.dir_comp_robust != ReQuantDirCompRobust.none.value:
                out["dir_comp_robust"] = self.dir_comp_robust
            out["dir_comp_top_features"] = self.dir_comp_top_features
            if self.dir_comp_chunk_features != _DIR_COMP_CHUNK_FEATURES:
                # The features of a chunk are solved against one refreshed output,
                # so the chunk size is part of the computation.
                out["dir_comp_chunk_features"] = self.dir_comp_chunk_features
            out["dir_comp_rounds"] = self.dir_comp_rounds
            out["dir_comp_refresh"] = self.dir_comp_refresh
        if self.enabled and self.cross_layer_val != ReQuantCrossLayerVal.none.value:
            out["cross_layer_val"] = self.cross_layer_val
            out["cross_layer_val_samples"] = self.cross_layer_val_samples
        return out

    @property
    def staged_rtn(self) -> bool:
        """RTN + ReQuant refines: its blocks are replayed once per dependency stage."""
        return self.algorithm == "rtn" and self.enabled

    @property
    def exact_threshold(self) -> bool:
        """Paired linears measure their margin against the complete row loss.

        False whenever ``exact`` would compute what ``surrogate`` does: no
        refinement or no paired linear (``K = 0``). With a zero margin the
        two rules accept the same moves; the row constant is still collected,
        so the complete row loss a solve starts from and ends at is reported
        for every margin.
        """
        return self.enabled and self.paired and self.threshold == ReQuantThreshold.exact.value

    @property
    def legacy_equivalent(self) -> bool:
        """The run computes what its path did before ``requant.mismatch`` existed.

        Only runs whose Phase-2 never reads the reference stream and whose
        collection order is the historical one: no refinement at all, or
        GPTQ / GPTAQ + ReQuant with ``mismatch=none``. The paired objective
        (residual-sum targets, compensation) and RTN + ReQuant's staged
        collection have no earlier equivalent.
        """
        rtn = self.algorithm == "rtn"
        legacy_calib = self.use_requant and self.a_bits < 16 <= self.k_bits and not rtn
        return self.calib_act_quant == legacy_calib and not self.paired and not self.staged_rtn

    def check_supported(self, config: Any) -> None:
        """Raise for a combination the run would not honour (instead of ignoring it)."""
        # A dataclass cannot tell an omitted ``use_requant`` from ``False``:
        # naming the selector without the refinement is refused, not guessed.
        resolve_requant_selector(getattr(config, "algorithm", "rtn"), self.use_requant)
        anchor = float(getattr(getattr(config, "requant", None), "lambda_anchor", 0.0) or 0.0)
        if self.algorithm == "rtn" and self.enabled and anchor != 0.0:
            raise AutoQuantConfigurationError(
                f"requant.lambda_anchor={anchor:g} is not supported with RTN + ReQuant: its "
                "refinement has no anchor term, so the value would be ignored. Set "
                "requant.lambda_anchor to 0, or use GPTQ / GPTAQ + ReQuant."
            )

    def fallbacks(self) -> list[str]:
        """Why some (or all) linears are not refined against the paired target."""
        if not self.enabled:
            return []
        reasons = []
        if self.paired:
            reasons.append(
                "routed MoE experts are H-only: the reference and quantized streams route "
                "different token subsets to an expert, so its inputs cannot be paired"
            )
        return reasons

    def _reference_targets(self) -> tuple[str, str]:
        """What a paired run fits the branch-internal projections and the residual writers to."""
        scope = ReQuantReferenceScope
        paired, inner, writer = "paired reference output W X", None, None
        if self.reference_scope in (scope.writers.value, scope.writers_stream.value):
            inner = "shared inputs (H-only)"
        if self.reference_scope in (scope.writers_stream.value, scope.stream_and_readers.value):
            writer = "own output plus the incoming stream error"
        elif self.residual_targets:
            writer = "reference residual sum minus the quantized stream's own"
        return inner or paired, writer or paired

    def summary(self) -> dict[str, Any]:
        """Run-summary record of the effective objective and calibration policy."""
        inner, writer = self._reference_targets()
        return {
            "enabled": self.enabled,
            "algorithm": self.algorithm,
            "mismatch": "paired" if self.paired else "none",
            "requested_mismatch": self.mismatch,
            # Reference targets T by where a refined linear sits; a paired solve
            # fits W D + compensation * (T - W D) (H-only solves read no T).
            "compensation": float(self.compensation) if self.paired else None,
            # The share of the incoming stream error among the mismatch of a residual writer.
            "residual_compensation": (
                None if not self.residual_targets else float(self.compensation)
                if self.residual_compensation is None else float(self.residual_compensation)
            ),
            # The coefficient of the directional step of dir_comp (a different objective).
            "dir_comp_compensation": float(self.compensation) if self.direction_aware else None,
            "arithmetic": self.effective_arithmetic,
            "targets": (
                {"branch_internal": inner, "residual_writer": writer, "routed_expert": "shared inputs (H-only)"}
                if self.paired
                else {"all": "shared inputs (H-only)"} if self.enabled else None
            ),
            "alpha": self.alpha,
            "a_bits": self.a_bits,
            "k_bits": self.k_bits,
            "calib_act_quant": self.calib_act_quant,
            "min_gain_eps": self.min_gain_eps,
            "token_mask": self.token_mask if self.masks_tokens else ReQuantTokenMask.none.value,
            "token_mask_ratio": float(self.token_mask_ratio) if self.masks_tokens else None,
            "threshold": self.effective_threshold,
            "requested_threshold": self.threshold,
            "experimental": self.experimental(),
            # When the quantized-stream statistics of a projection are collected
            # relative to the projections that feed it.
            "calibration_order": "dependency" if self.algorithm != "rtn" or self.enabled else None,
            "fallbacks": self.fallbacks(),
        }

    def describe(self) -> str:
        """One line for logs and resume messages."""
        if not self.use_requant:
            return "ReQuant off"
        if not self.paired:
            target = "none (H-only, target W U)"
        elif self.reference_scope != ReQuantReferenceScope.default.value:
            target = "paired (branch-internal: %s; residual writers: %s; routed experts H-only)" % self._reference_targets()
        elif self.residual_targets:
            target = (
                "paired (branch-internal: W X; residual writers: reference residual sum; "
                "routed experts H-only)"
            )
        else:
            target = "paired (W X; routed experts H-only)"
        parts = [f"mismatch={target}"]
        if self.paired:
            default = " (default)" if float(self.compensation) == REQUANT_COMPENSATION else ""
            parts.append(f"compensation={float(self.compensation):g}{default}")
            if self.residual_compensation is not None:
                parts.append(f"residual_compensation={float(self.residual_compensation):g}")
        if self.direction_aware:
            parts.append(f"direction-aware compensation={float(self.compensation):g}")
        if self.compares_paired or self.direction_aware:
            parts.append(f"arithmetic={self.effective_arithmetic}")
        if self.alpha is not None:
            parts.append(f"alpha={self.alpha:g} (Phase 1 only)")
        parts.append(
            f"a_bits={self.a_bits}" + (f", k_bits={self.k_bits}" if self.k_bits < 16 else "") + ", calibration act-quant="
            + ("on" if self.calib_act_quant else "identity" if min(self.a_bits, self.k_bits) >= 16 else "off")
        )
        if self.exact_threshold:
            parts.append("threshold=exact (margin relative to the complete row loss)")
        elif self.enabled and self.paired:
            parts.append(f"threshold={self.threshold}")
        if self.masks_tokens:
            parts.append(f"token_mask={self.token_mask} (top {float(self.token_mask_ratio):g} per projection group)")
        for key, value in self.experimental().items():
            parts.append(f"experimental {key}={value}")
        if self.enabled:
            parts.append(f"min_gain_eps={self.min_gain_eps:g}")
        if not self.enabled:
            parts.append("num_sweeps=0 (no refinement)")
        return f"{self.algorithm}+ReQuant: " + ", ".join(parts)


def _parse_switch(value: Any) -> Optional[bool]:
    """A switch as configured or spelled out in text (``"false"`` is not true); ``None`` when it is neither."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("on", "true", "1", "yes"):
        return True
    if text in ("off", "false", "0", "no"):
        return False
    return None


def parse_calib_act_quant(value: Any) -> Optional[bool]:
    """``requant.calib_act_quant`` as ``None`` (auto), ``True`` or ``False``.

    Accepts the YAML / CLI spellings ``auto`` / ``on`` / ``off`` as well.
    """
    if value is None or str(value).strip().lower() in ("auto", "none", ""):
        return None
    switch = _parse_switch(value)
    if switch is None:
        raise AutoQuantConfigurationError(
            f"requant.calib_act_quant must be auto (null), true or false; got {value!r}"
        )
    return switch


def resolve_requant_selector(algorithm: Any, use_requant: Any = None) -> tuple[str, bool]:
    """``(phase-1 algorithm, use_requant)`` of a configuration file's ``quant`` section.

    ``algorithm: requant`` is the RTN + ReQuant selector: on its own it means
    ``algorithm: rtn`` with ``use_requant: true``. ``use_requant`` is the
    value written next to it, or ``None`` when the file leaves it out; an
    explicit ``false`` contradicts the selector and raises.
    """
    name = str(getattr(algorithm, "value", algorithm)).strip().lower()
    if name != Algorithm.requant.value:
        return name, bool(use_requant)
    if use_requant is not None and not bool(use_requant):
        raise AutoQuantConfigurationError(
            "quant.algorithm: requant selects RTN + ReQuant, but quant.use_requant is false. "
            "Use algorithm: rtn for plain RTN, or drop use_requant: false."
        )
    return Algorithm.rtn.value, True


def check_quant_config_supported(config: Any) -> None:
    """Raise for a ``quant`` field the drivers would not honour, naming the field.

    Called before any model work by the block-wise drivers and by
    ``scripts/run_quantization.py``. A schema field that no driver reads
    (``quant_lm_head``, ``layer_config``) is refused instead of being dropped;
    the numeric fields the solvers read are range-checked here so a bad value
    fails before calibration starts.
    """
    if bool(getattr(config, "quant_lm_head", False)):
        raise AutoQuantConfigurationError(
            "quant.quant_lm_head=true is not supported: the block-wise drivers quantize the "
            "transformer blocks and keep the LM head in full precision, so the field would "
            "be ignored. Remove it or set it to false."
        )
    layer_config = getattr(config, "layer_config", None)
    if layer_config:
        raise AutoQuantConfigurationError(
            f"quant.layer_config is not supported (got overrides for {sorted(layer_config)}): "
            "per-module settings are not implemented, every quantized linear uses quant.bits / "
            "group_size / sym, so the overrides would be ignored. Remove the field; "
            "quant.ignore_layers keeps modules in full precision."
        )
    ignore_layers = getattr(config, "ignore_layers", ())
    if isinstance(ignore_layers, (str, bytes)) or not all(
        isinstance(item, str) and item for item in (ignore_layers or ())
    ):
        raise AutoQuantConfigurationError(
            "quant.ignore_layers must be a list of non-empty module-name substrings; got "
            f"{ignore_layers!r} (a bare string would match its single characters)."
        )
    clip_dtype = getattr(config, "clip_scale_search_dtype", None) or "weight"
    if clip_dtype not in ("weight", "float32"):
        raise AutoQuantConfigurationError(
            f"quant.clip_scale_search_dtype must be 'weight' or 'float32'; got {clip_dtype!r}"
        )
    for name, what in (("a_groupsize", "activation"), ("k_groupsize", "key")):
        size = getattr(config, name, -1)
        if isinstance(size, bool) or not isinstance(size, int) or size == 0 or size < -1:
            raise AutoQuantConfigurationError(
                f"quant.{name} must be -1 (one {what} range per token) or a positive feature-group size; got {size!r}."
            )
    for name, symmetric, asymmetric in (
        ("bits", getattr(config, "sym", True), "quant.sym: false (--w-asym)"),
        ("a_bits", not getattr(config, "a_asym", True), "quant.a_asym: true (--a-asym)"),
        ("k_bits", not getattr(config, "k_asym", False), "quant.k_asym: true (--k-asym)"),
    ):
        bits = getattr(config, name, 16)
        if isinstance(bits, bool) or not isinstance(bits, int) or bits < 1:
            raise AutoQuantConfigurationError(f"quant.{name} must be a positive integer; got {bits!r}.")
        if bits == 1 and symmetric:
            raise AutoQuantConfigurationError(
                f"quant.{name}=1 has no symmetric grid (its levels would be -1 and 0). Use {asymmetric}, or at least 2 bits."
            )
    k_clip = getattr(config, "k_clip_ratio", 1.0)
    if isinstance(k_clip, bool) or not isinstance(k_clip, (int, float)) or not 0.0 < float(k_clip) <= 1.0:
        raise AutoQuantConfigurationError(f"quant.k_clip_ratio must be a number in (0, 1]; got {k_clip!r}.")
    if str(_enum_value(getattr(config, "algorithm", "rtn"))) in (Algorithm.gptq.value, Algorithm.gptaq.value):
        damp = getattr(config, "damp_percent", 0.01)
        if isinstance(damp, bool) or not isinstance(damp, (int, float)) or not 0.0 < float(damp) < 1.0:
            raise AutoQuantConfigurationError(
                f"quant.damp_percent must be a number in (0, 1); got {damp!r}."
            )
        block_size = getattr(config, "block_size", 128)
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
            raise AutoQuantConfigurationError(
                f"quant.block_size must be a positive integer; got {block_size!r}."
            )


#: Settings of the ReQuant objective itself: recorded where they differ from the defaults, but no experiments.
OBJECTIVE_SETTINGS = ("compensation", "residual_compensation", "token_mask", "token_mask_ratio")

#: ``requant.dir_comp_chunk_features`` of runs whose identity does not name it.
_DIR_COMP_CHUNK_FEATURES = 8


def resolve_requant_policy(config: Any) -> ReQuantPolicy:
    """Effective Phase-2 policy of ``config`` (a :class:`QuantConfig` or a namespace like it)."""
    algorithm = str(getattr(config, "algorithm", "rtn"))
    if algorithm == "requant":
        algorithm = "rtn"
    rq = getattr(config, "requant", None)
    use_requant = bool(getattr(config, "use_requant", False))
    sweeps = int(getattr(rq, "num_sweeps", 0) or 0)
    enabled = use_requant and sweeps > 0
    raw = getattr(rq, "mismatch", ReQuantMismatch.paired)
    mismatch = str(raw.value if isinstance(raw, Enum) else raw).strip().lower()
    if raw is None or mismatch not in (ReQuantMismatch.paired.value, ReQuantMismatch.none.value):
        raise AutoQuantConfigurationError(
            f"requant.mismatch must be the string 'paired' or 'none'; got {raw!r}"
        )
    for removed in REMOVED_REQUANT_OPTIONS:
        # A namespace-like config (or an attribute set after construction)
        # still carrying a removed option: refused, never silently ignored.
        if rq is not None and getattr(rq, removed, None) is not None:
            raise removed_requant_option_error(removed, f"requant.{removed}={getattr(rq, removed)!r}")
    raw_threshold = getattr(rq, "threshold", ReQuantThreshold.exact)
    threshold = str(raw_threshold.value if isinstance(raw_threshold, Enum) else raw_threshold).strip().lower()
    if raw_threshold is None or threshold not in tuple(item.value for item in ReQuantThreshold):
        raise AutoQuantConfigurationError(
            "requant.threshold must be one of "
            f"{tuple(item.value for item in ReQuantThreshold)}; got {raw_threshold!r}"
        )

    def choice(field_name, enum):
        raw_value = getattr(rq, field_name, None)
        if raw_value is None:
            return next(iter(enum)).value
        text = str(raw_value.value if isinstance(raw_value, Enum) else raw_value).strip().lower()
        if text not in tuple(item.value for item in enum):
            raise AutoQuantConfigurationError(
                f"requant.{field_name} must be one of {tuple(item.value for item in enum)}; "
                f"got {raw_value!r}"
            )
        return text

    def positive(field_name, default):
        """A count; an explicit 0 is refused instead of silently meaning the default."""
        raw_value = getattr(rq, field_name, None)
        if raw_value is None:
            return default
        try:
            value = int(raw_value)
            exact = float(raw_value) == value
        except (TypeError, ValueError):
            exact = False
        if not exact or value < 1:
            raise AutoQuantConfigurationError(
                f"requant.{field_name} must be a positive integer; got {raw_value!r}"
            )
        return value

    def share(field_name, default):
        raw_value = getattr(rq, field_name, None)
        if raw_value is None:
            return default
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            value = math.nan
        if not 0.0 <= value <= 1.0:
            raise AutoQuantConfigurationError(f"requant.{field_name} must be a finite float in [0, 1]; got {raw_value!r}.")
        return value

    compensation = share("compensation", REQUANT_COMPENSATION)
    residual_compensation = share("residual_compensation", None)
    compensation_bound = choice("compensation_bound", ReQuantCompensationBound)
    token_weight = choice("token_weight", ReQuantTokenWeight)
    precision = choice("precision", ReQuantPrecision)
    arithmetic = choice("arithmetic", ReQuantArithmetic)
    reference_scope = choice("reference_scope", ReQuantReferenceScope)
    reader_weight = choice("reader_weight", ReQuantReaderWeight)
    token_mask = choice("token_mask", ReQuantTokenMask)
    token_mask_ratio = share("token_mask_ratio", 0.001)
    if not 0.0 < token_mask_ratio < 1.0:
        raise AutoQuantConfigurationError(f"requant.token_mask_ratio must be in (0, 1); got {token_mask_ratio!r}.")
    dir_comp = choice("dir_comp", ReQuantDirComp)
    dir_comp_robust = choice("dir_comp_robust", ReQuantDirCompRobust)
    dir_comp_top_features = positive("dir_comp_top_features", 32)
    dir_comp_chunk_features = positive("dir_comp_chunk_features", _DIR_COMP_CHUNK_FEATURES)
    dir_comp_rounds = positive("dir_comp_rounds", 1)
    raw_refresh = getattr(rq, "dir_comp_refresh", None)
    dir_comp_refresh = True if raw_refresh is None else _parse_switch(raw_refresh)
    if dir_comp_refresh is None:
        raise AutoQuantConfigurationError(f"requant.dir_comp_refresh must be true or false; got {raw_refresh!r}.")
    cross_layer_val = choice("cross_layer_val", ReQuantCrossLayerVal)
    cross_layer_val_tokens = str(getattr(rq, "cross_layer_val_tokens", "") or "")
    cross_layer_val_samples = positive("cross_layer_val_samples", 64)
    if enabled and dir_comp != ReQuantDirComp.none.value and algorithm != "rtn":
        raise AutoQuantConfigurationError("requant.dir_comp is implemented for RTN + ReQuant only.")
    if enabled and dir_comp_robust != ReQuantDirCompRobust.none.value and dir_comp == ReQuantDirComp.none.value:
        raise AutoQuantConfigurationError("requant.dir_comp_robust requires requant.dir_comp != none.")
    if enabled and cross_layer_val != ReQuantCrossLayerVal.none.value and algorithm != "rtn":
        raise AutoQuantConfigurationError("requant.cross_layer_val is implemented for RTN + ReQuant only.")
    if enabled and cross_layer_val == ReQuantCrossLayerVal.dir_comp.value and dir_comp == ReQuantDirComp.none.value:
        raise AutoQuantConfigurationError("requant.cross_layer_val=dir_comp requires requant.dir_comp != none.")
    direction_aware = enabled and dir_comp != ReQuantDirComp.none.value
    if direction_aware:
        # Its ordinary solves are the H-only ones whatever ``requant.mismatch`` says.
        ignored = [
            f"requant.{name}={value}" for name, value, unused in (
                ("token_weight", token_weight, token_weight != ReQuantTokenWeight.none.value),
                ("reader_weight", reader_weight, reader_weight != ReQuantReaderWeight.none.value),
                ("reference_scope", reference_scope, reference_scope != ReQuantReferenceScope.default.value),
                ("compensation_bound", compensation_bound, compensation_bound != ReQuantCompensationBound.none.value),
                ("threshold", threshold, threshold in (ReQuantThreshold.local.value, ReQuantThreshold.reducible.value)),
                ("cross_layer_val", cross_layer_val, cross_layer_val == ReQuantCrossLayerVal.existing.value),
            ) if unused
        ]
        if ignored:
            raise AutoQuantConfigurationError(
                f"requant.dir_comp={dir_comp} refines the MLP of blocks solved H-only, so {', '.join(ignored)} "
                "would be ignored. Drop one of the two."
            )
    if enabled and token_weight != ReQuantTokenWeight.none.value:
        if mismatch != ReQuantMismatch.paired.value:
            raise AutoQuantConfigurationError(
                "requant.token_weight reads the reference stream (the residual sums a projection "
                "writes into), which requant.mismatch=none does not run. Use mismatch=paired; the "
                "weighted shared-input control is mismatch=paired with AQ_EXP_DROP_MISMATCH=1."
            )
        if algorithm != "rtn" and token_weight.startswith(ReQuantTokenWeight.norm_residual.value):
            raise AutoQuantConfigurationError(
                f"requant.token_weight={token_weight} is implemented for RTN + ReQuant only (it changes the "
                "target of a residual-sum solve together with its weights)."
            )
    if (
        enabled and cross_layer_val == ReQuantCrossLayerVal.existing.value
        and (
            token_weight not in (ReQuantTokenWeight.none.value, ReQuantTokenWeight.mismatch.value)
            or reader_weight != ReQuantReaderWeight.none.value
        )
    ):
        raise AutoQuantConfigurationError(
            "requant.cross_layer_val=existing chooses between its own three solves (H-only, paired, paired with "
            f"token_weight=mismatch), so requant.token_weight={token_weight} / requant.reader_weight="
            f"{reader_weight} would be ignored."
        )
    if enabled and reader_weight != ReQuantReaderWeight.none.value:
        if mismatch != ReQuantMismatch.paired.value:
            raise AutoQuantConfigurationError(
                "requant.reader_weight weights the paired-input statistics, which "
                "requant.mismatch=none does not collect. Use mismatch=paired."
            )
    if enabled and token_mask != ReQuantTokenMask.none.value:
        conflicts = [
            text for text, bad in (
                (f"quant.algorithm={algorithm}", algorithm != "rtn"),
                (f"requant.mismatch={mismatch}", mismatch != ReQuantMismatch.paired.value),
                ("requant.compensation=0", compensation == 0.0),
                (f"requant.reference_scope={reference_scope}", reference_scope != ReQuantReferenceScope.default.value),
                (f"requant.arithmetic={arithmetic}", arithmetic != ReQuantArithmetic.corrected.value),
                (f"requant.precision={precision}", precision != ReQuantPrecision.default.value),
                (f"requant.token_weight={token_weight}", token_weight != ReQuantTokenWeight.none.value),
                (f"requant.reader_weight={reader_weight}", reader_weight != ReQuantReaderWeight.none.value),
                (f"requant.dir_comp={dir_comp}", direction_aware),
                (f"requant.cross_layer_val={cross_layer_val}", cross_layer_val != ReQuantCrossLayerVal.none.value),
            ) if bad
        ]
        if conflicts:
            raise AutoQuantConfigurationError(
                f"requant.token_mask={token_mask} leaves tokens out of the compensation of RTN + ReQuant with "
                f"requant.mismatch=paired and is not implemented with {', '.join(conflicts)}."
            )
    paired = enabled and mismatch == ReQuantMismatch.paired.value and not direction_aware
    if residual_compensation is not None and enabled:
        reads_sums = paired and reference_scope in (ReQuantReferenceScope.default.value, ReQuantReferenceScope.writers.value)
        if not reads_sums and residual_compensation != (compensation if paired and reference_scope in (
            ReQuantReferenceScope.writers_stream.value, ReQuantReferenceScope.stream_and_readers.value
        ) else 0.0):
            raise AutoQuantConfigurationError(
                f"requant.residual_compensation={residual_compensation:g} would be ignored: it is the share of the incoming "
                "stream error in the residual-sum targets of requant.mismatch=paired. "
                + ("This run has none." if not paired or reference_scope == ReQuantReferenceScope.paired.value else
                   f"With requant.reference_scope={reference_scope} that error is all a writer compensates and "
                   "requant.compensation its share.")
            )
        if not reads_sums or residual_compensation == compensation:
            residual_compensation = None
        elif compensation == 0.0:
            # Nothing but the incoming stream error is left, which has a scope of its own.
            reference_scope, compensation = ReQuantReferenceScope.writers_stream.value, residual_compensation
            residual_compensation = None
        elif cross_layer_val != ReQuantCrossLayerVal.none.value or arithmetic == ReQuantArithmetic.historical.value or (
            token_weight.startswith(ReQuantTokenWeight.norm_residual.value)
        ):
            raise AutoQuantConfigurationError(
                f"requant.residual_compensation={residual_compensation:g} next to requant.compensation={compensation:g} is not "
                "implemented with requant.cross_layer_val, requant.arithmetic=historical or "
                "requant.token_weight=norm_residual*."
            )
    if enabled and reader_weight != ReQuantReaderWeight.none.value and reference_scope in (
        ReQuantReferenceScope.writers.value, ReQuantReferenceScope.writers_stream.value
    ):
        raise AutoQuantConfigurationError(
            f"requant.reader_weight has nothing to weight under requant.reference_scope={reference_scope} (which "
            "requant.compensation=0 next to a requant.residual_compensation stands for, too): every projection that "
            "reads the residual stream is solved against shared inputs there."
        )
    strategy = str(getattr(getattr(rq, "strategy", "cyclic"), "value", getattr(rq, "strategy", "cyclic")))
    if enabled and strategy != ReQuantStrategy.parallel_greedy.value and (
        threshold in (ReQuantThreshold.local.value, ReQuantThreshold.reducible.value)
        or compensation_bound != ReQuantCompensationBound.none.value
        or precision != ReQuantPrecision.default.value
    ):
        raise AutoQuantConfigurationError(
            "the experimental ReQuant controls (threshold local / reducible, compensation_bound, "
            "precision) need requant.strategy=parallel_greedy; got strategy="
            f"{strategy!r}."
        )
    a_bits, k_bits = int(getattr(config, "a_bits", 16)), int(getattr(config, "k_bits", 16))
    requested_calib = parse_calib_act_quant(getattr(rq, "calib_act_quant", None))
    # RTN runs block forwards only when it refines; the GPTQ family always does.
    runs_forwards = enabled if algorithm == "rtn" else use_requant
    return ReQuantPolicy(
        algorithm=algorithm,
        use_requant=use_requant,
        enabled=enabled,
        mismatch=mismatch,
        paired=paired,
        alpha=float(getattr(config, "alpha", 0.25)) if algorithm == "gptaq" else None,
        a_bits=a_bits,
        k_bits=k_bits,
        calib_act_quant=runs_forwards and min(a_bits, k_bits) < 16 and requested_calib is not False,
        threshold=threshold,
        min_gain_eps=float(getattr(rq, "min_gain_eps", 0.2)),
        compensation=compensation,
        residual_compensation=residual_compensation if enabled else None,
        compensation_bound=compensation_bound,
        token_weight=token_weight,
        precision=precision,
        reference_scope=reference_scope,
        reader_weight=reader_weight,
        token_mask=token_mask,
        token_mask_ratio=token_mask_ratio,
        dir_comp=dir_comp,
        dir_comp_robust=dir_comp_robust,
        dir_comp_top_features=dir_comp_top_features,
        dir_comp_chunk_features=dir_comp_chunk_features,
        dir_comp_rounds=dir_comp_rounds,
        dir_comp_refresh=dir_comp_refresh,
        cross_layer_val=cross_layer_val,
        cross_layer_val_tokens=cross_layer_val_tokens,
        cross_layer_val_samples=cross_layer_val_samples,
        arithmetic=arithmetic,
    )


@dataclass
class QuantConfig(BaseConfig):
    """Top-level weight-quantization configuration."""

    bits: int = 4
    """Weight bit-width."""

    group_size: int = -1
    """GPTQ column group size; ``-1`` (or ``<=0``) means per-channel."""

    sym: bool = True
    """Symmetric quantization."""

    algorithm: Algorithm = Algorithm.rtn
    """Which weight-quantization algorithm to run."""

    quant_lm_head: bool = False
    """Also quantize the LM head (kept in full precision by default)."""

    ignore_layers: tuple[str, ...] = ()
    """Substrings of module names to leave in full precision."""

    layer_config: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Optional per-layer overrides keyed by module name."""

    clip_scale_search: bool = True
    """Enable clip-based per-channel scale search (CLI ``--clip-scale-search``).

    When True, phase-1 shrinks per-channel ``xmin``/``xmax`` on a grid and
    keeps the reconstruction-error–optimal scale/zero. Clip is only the
    search step; the quantity selected is the scale. Default matches the CLI
    (enabled when omitted).
    """

    clip_scale_search_chunk: int = 16
    """``(i, j)`` candidates per batched clip-grid step (native dtype; bit-exact)."""

    clip_scale_search_dtype: str = _option("weight")
    """Dtype the clip search compares its candidates' errors in (CLI ``--clip-scale-search-dtype``).

    ``weight`` (default): the weight's own dtype. A bfloat16 error sum only
    resolves relative differences of 2^-8, so close candidates tie and the
    least clipped of them is kept. ``float32``: the same candidate scales with
    their errors summed and compared in float32 (a different RTN grid where
    the default tied; no effect on float32 weights).
    """

    block_size: int = 128
    """GPTQ error-feedback column block size."""
    damp_percent: float = 0.01
    """Hessian damping as a fraction of ``mean(diag(H))``."""

    act_order: bool = False
    """Activation-order (descending Hessian diagonal) column reordering."""

    static_groups: bool = False
    """Precompute group quant params before the GPTQ loop."""

    alpha: float = 0.25
    """GPTAQ Phase-1 correction strength (``algorithm: gptaq`` only; CLI ``--alpha``).
    ``0`` makes Phase-1 plain GPTQ. Phase 1 only."""

    a_bits: int = 16
    """Activation bit-width. ``>=16`` makes ActQuant identity (W4A16). With
    ReQuant and ``<16`` the quantized calibration stream is activation-quantized
    (``requant.calib_act_quant``), so ``H`` and the paired statistic
    ``dXXT = (X - U) U^T`` use the deployed inputs ``U``; ``X`` is the
    full-precision stream at every bit-width. Without ReQuant, ``a_bits`` only
    affects evaluation."""

    a_asym: bool = True
    """Asymmetric per-token activation quantization."""

    a_clip_ratio: float = 0.9
    """Clip ratio for per-token activation ranges (ReQuant default 0.9)."""

    a_groupsize: int = -1
    """Activation group size; ``-1`` is per-token."""

    k_bits: int = _option(16)
    """Bit-width of the keys in the K cache, fake-quantized behind the position embedding
    (:mod:`auto_quant.algorithms.quantization.key_cache`). ``>=16`` leaves them alone. Below, ``rotation.qk_hadamard``
    (the R3 of QuaRot, on by default) rotates queries and keys first. Like ``a_bits`` it acts in the evaluation
    and, with ReQuant, on the quantized calibration stream (``requant.calib_act_quant``). Values are not quantized."""

    k_asym: bool = _option(False)
    """Asymmetric ranges for the keys."""

    k_clip_ratio: float = _option(1.0)
    """Clip ratio of the key ranges."""

    k_groupsize: int = _option(-1)
    """Consecutive features of a token's keys that share a range: ``-1`` all heads together, the size of a head for
    one range per head."""

    use_requant: bool = False
    """Enable the phase-2 ReQuant refinement."""

    requant: ReQuantHParams = field(default_factory=ReQuantHParams)
    """ReQuant phase-2 hyperparameters (used when ``use_requant``)."""

    rotation: Any = field(default_factory=_default_rotation)
    """QuaRot rotation applied before quantization."""

    def _merge(self, overrides: dict[str, Any]):
        """As :meth:`BaseConfig._merge`; a mapping naming ``algorithm: requant`` selects refinement.

        ``algorithm: requant`` is the RTN + ReQuant selector: a mapping (a YAML
        ``quant`` section, keyword overrides) that names it without
        ``use_requant`` enables the refinement, and one that also says
        ``use_requant: false`` is refused (:func:`resolve_requant_selector`).
        """
        merged = super()._merge(overrides)
        if str(_enum_value(merged.algorithm)) == Algorithm.requant.value and (
            "algorithm" in overrides or "use_requant" in overrides
        ):
            _, merged.use_requant = resolve_requant_selector(
                merged.algorithm, overrides.get("use_requant") if "use_requant" in overrides else None
            )
        return merged


def _enum_value(value: Any) -> Any:
    return value.value if isinstance(value, Enum) else value


@dataclass
class CalibrationConfig(BaseConfig):
    """Calibration data / capture configuration."""

    nsamples: int = 128
    """Number of calibration sequences."""

    seqlen: int = 2048
    """Calibration sequence length in tokens."""

    batch_size: int = 1
    """Calibration forward batch size."""

    seed: int = 0
    """Calibration dataset sampling and shuffling seed."""

    dataset: str = "neuralmagic"
    """Calibration corpus name.

    Default ``neuralmagic`` maps to
    ``neuralmagic/LLM_compression_calibration`` (Open-Platypus). Also supports
    ``wikitext2``, ``ultrachat_2k``, and ``numinamath``. Prefer a local
    ``dataset_root`` mirror or the Hugging Face hub.
    """

    collect_moe_routing: bool = True
    """Kept for saved configs; no driver reads it (routing follows the block forward)."""

    fill_uncalibrated_experts: bool = True
    """Kept for saved configs; no driver reads it.

    A routed expert that received no calibration token on any rank keeps its
    own Phase-1 state whatever this says: its weights as Phase-1 wrote them
    (RTN: the rounded weight; GPTQ / GPTAQ: the original weight rounded on the
    grid that driver fits, there is no statistic to feed errors back with),
    its scales, zero points and group indices. Phase-2 skips it. With
    asymmetric grids and ``group_size > 0`` the two drivers fit different
    grids (RTN: the group's own min/max; GPTQ / GPTAQ: a range that contains
    zero), so their unseen experts differ there as their seen ones do.
    """


@dataclass
class ExperimentConfig(BaseConfig):
    """A full, reproducible quantization run.

    Nests quantization and calibration configs plus run metadata so a single
    YAML under ``configs/`` fully describes a run.
    ``scripts/run_quantization.py`` loads it with ``--config`` and writes the
    resolved config back to ``{output_dir}/config.yaml``.
    """

    run_name: str = "autoquant"
    """Human-readable name for the run (used in logs / output naming)."""

    pretrained_model: str = ""
    """Path to the unquantized Hugging Face model directory."""

    dataset_root: str | None = None
    """Offline dataset mirrors root (e.g. ``~/dataset``).

    Must contain mirrors such as ``LLM_compression_calibration`` and
    ``wikitext``. Overrides ``AUTOQUANT_DATA_ROOT`` when set.
    """

    output_dir: str = ""
    """Where the quantized model and run summary are written."""

    backend: str = "standalone"
    """``standalone`` (in-tree driver) is the supported backend."""

    device_map: str = "0"
    """GPU index, comma list (``0,1,2,3``), or ``auto`` for block placement."""

    device: str | None = None
    """[standalone] single device override, e.g. ``cuda:0``."""

    acts_device: str = "auto"
    """Where layer-streamed calibration activations (``inps`` / ``fp_inps``) and
    ``FPInputsCache`` shards live between / during block forwards.

    * ``auto`` — single-GPU: compute device; multi-GPU / offload: CPU (legacy).
    * ``cpu`` — force host RAM.
    * ``cuda`` / ``gpu`` — force the primary CUDA device.
    * ``cuda:N`` — explicit device string.
    """

    hessian_device: str = "auto"
    """Where GPTQ/GPTAQ/ReQuant ``H`` / ``dXXT`` accumulate and where Cholesky
    / GPTAQ ``P`` run.

    * ``auto`` — size heuristic (+ ``GPTQ_HESSIAN_*`` env overrides).
    * ``cpu`` — force CPU.
    * ``cuda`` / ``gpu`` — force the layer compute GPU.
    """

    expert_parallel_solve: str = "false"
    """Shard quantization solve across torchrun ranks by expert id.

    * ``false`` — every rank solves every linear (legacy).
    * ``true`` / ``auto`` — when ``world_size > 1``, rank ``e % world`` owns
      ``experts.{e}.*``; other linears stay on rank 0; weights/quantizers are
      broadcast after each RTN/ReQuant phase or GPTQ/GPTAQ sequential group.
    """

    solve_intra_parallel: int = 1
    """Within-rank parallel solve width for owned experts / linears.

    * ReQuant: shape-batched coordinate descent — same-shaped linears are
      stacked on a batch dim with chunk size ``N`` (not ThreadPool).
      ``0`` / auto = all same-shaped jobs owned by this rank (no cap).
    * GPTQ Phase-1 of routed experts (plain GPTQ, GPTQ+ReQuant, and GPTAQ's
      H-only experts), per-channel without act-order: shape-batched the same
      way. Plain GPTQ never runs ReQuant there.
    * Other GPTQ/GPTAQ expert solves (grouped, act-order): threads + CUDA
      streams; ``0`` / auto = ``min(16, n_groups)``.

    * ``1`` — serial (legacy).
    * ``N > 1`` — parallelize with width / batch size ``N`` on this rank.
    * ``0`` — auto (algorithm-specific; see above).

    Composes with ``expert_parallel_solve`` (shard across GPUs, then parallelize
    the owned shard on each GPU).
    """

    disk_layerwise: bool = False
    """Stream blocks from disk to keep host RAM bounded.

    The model is a meta skeleton; each block is hydrated from the source
    safetensors right before quantization, saved to an incremental per-layer
    checkpoint right after, and released. The final HF checkpoint is assembled
    from those incremental checkpoints (CPU stays at a few GB regardless of
    model size). Compatible with QuaRot rotation via streaming
    rotate-on-hydrate.
    """

    seed: int = 0
    """Random seed for Hadamard sampling / calibration shuffling."""

    eval_ppl: bool = False
    """Run a wikitext-2 perplexity check after quantization."""

    eval_seqlen: int = 2048
    """Token window length for post-quant PPL (independent of calibration seqlen)."""

    eval_max_batches: int = 16
    """PPL eval windows; ``<=0`` evaluates the full wikitext-2 test set."""

    quant: QuantConfig = field(default_factory=QuantConfig)
    """Weight-quantization configuration."""

    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    """Calibration configuration."""
