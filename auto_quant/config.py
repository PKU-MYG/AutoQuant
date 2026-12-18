"""AutoQuant configuration schema.

A small :class:`BaseConfig` mixin gives every config ``new`` / ``load`` /
``save`` / ``asdict`` / ``update_with`` helpers, string-valued options are
:class:`StrEnum` members, and each field is documented with an attribute
docstring instead of an inline comment.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any, ClassVar, Iterable, Optional, Type, TypeVar

from auto_quant.exceptions import AutoQuantConfigurationError

__all__ = [
    "StrEnum",
    "BaseConfig",
    "Algorithm",
    "GPTQImplementation",
    "UPSTREAM_GPTQ_DEFAULTS",
    "is_upstream_gptq",
    "describe_resolved_quant",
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


class GPTQImplementation(StrEnum):
    """Which implementation's semantics the weight quantizer and solver follow."""

    native = "native"
    """AutoQuant's own quantizer and solver (the default; unchanged behaviour)."""

    upstream = "upstream"
    """The original GPTQ implementation (IST-DASLab/gptq at
    2d65066eeb06a5c9ff5184d8cebdf33662c67faf): its unsigned grid with a zero
    point, its range fit without any search, its sequence-normalized Hessian,
    its solver without fallbacks, and its flags with their defaults. See
    :mod:`auto_quant.kernels.gptq_upstream`."""


#: ``quant`` fields a mapping that selects ``gptq_implementation: upstream`` leaves out
#: are set to: the argparse defaults of the reference's ``llama.py`` and the
#: fixed arguments of its ``Quantizer.configure`` call (``mse=False``).
UPSTREAM_GPTQ_DEFAULTS: dict[str, Any] = {
    "sym": False,
    "group_size": -1,
    "block_size": 128,
    "damp_percent": 0.01,
    "act_order": False,
    "static_groups": False,
    "true_sequential": False,
    "clip_scale_search": False,
}


def is_upstream_gptq(config: Any) -> bool:
    """Whether ``config`` selects the original GPTQ implementation's semantics."""
    selected = _enum_value(getattr(config, "gptq_implementation", GPTQImplementation.native.value))
    return str(selected) == GPTQImplementation.upstream.value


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


#: Compensation coefficient of ordinary Phase-2: an implementation constant, not a
#: configuration option (``requant.beta`` / ``--requant-beta`` stay refused). With ``D``
#: the inputs the stored weight multiplies, ``W`` the original weight and ``T`` a solve's
#: reference target (the paired output ``W X`` of a projection inside a branch, the
#: reference residual sum at a residual writer), a paired solve fits
#:
#:     T_c = W D + REQUANT_COMPENSATION * (T - W D),
#:
#: so its cross statistic is ``REQUANT_COMPENSATION * c`` and its row constant
#: ``REQUANT_COMPENSATION ** 2 * K`` (``c``, ``K`` as collected for ``T``). The solves
#: apply it (:func:`auto_quant.kernels.requant.phase2_compensation`); shared-input (H-only)
#: solves, routed experts and ``mismatch=none``, have neither term and do not change. One
#: value shared by every model and initializer, not tuned per model.
REQUANT_COMPENSATION = 0.5

#: Options of ``quant.requant`` that no longer exist, with what replaced them.
REMOVED_REQUANT_OPTIONS = {
    "beta": (
        "requant.beta was removed. Phase-2 compensates a fixed "
        f"{REQUANT_COMPENSATION:g} of the mismatch, an implementation constant that is not "
        "configurable: with requant.mismatch=paired a projection inside a branch is refined "
        "toward its paired reference output and a projection that writes the residual stream "
        "toward the reference residual sum, fitting W D + "
        f"{REQUANT_COMPENSATION:g} (T - W D); requant.mismatch=none is the shared-input (H-only) "
        "objective that beta=0 selected. Remove the option"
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
            current = getattr(result, key)
            if is_dataclass(current) and isinstance(value, dict):
                value = (
                    current._merge(value)
                    if isinstance(current, BaseConfig)
                    else type(current)(**{**asdict(current), **value})
                )
            setattr(result, key, value)
        return result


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


@dataclass
class ReQuantHParams(BaseConfig):
    """Phase-2 ReQuant coordinate-descent hyperparameters."""

    num_sweeps: int = 4
    """Number of coordinate-descent sweeps over the columns."""

    num_candidates: int = 2
    """``±k`` integer step candidates evaluated per move."""

    mismatch: ReQuantMismatch = ReQuantMismatch.paired
    """``paired`` (default) or ``none`` (H-only); see :class:`ReQuantMismatch`.
    The same for RTN, GPTQ and GPTAQ initialisers."""

    calib_act_quant: Optional[bool] = None
    """Low-bit activation fake-quant on the quantized calibration stream of a
    ReQuant run (``quant.a_bits < 16`` only; A16 is always identity). ``None``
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
    count as too small differs."""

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
        return super()._merge(overrides)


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
    """Requested ``requant.threshold``: ``exact`` or ``surrogate``."""

    min_gain_eps: float = 0.2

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
        (residual-sum targets, fixed compensation) and RTN + ReQuant's staged
        collection have no earlier equivalent.
        """
        rtn = self.algorithm == "rtn"
        legacy_calib = self.use_requant and self.a_bits < 16 and not rtn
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

    def summary(self) -> dict[str, Any]:
        """Run-summary record of the effective objective and calibration policy."""
        return {
            "enabled": self.enabled,
            "algorithm": self.algorithm,
            "mismatch": "paired" if self.paired else "none",
            "requested_mismatch": self.mismatch,
            # Reference targets T by where a refined linear sits; a paired solve
            # fits W D + compensation * (T - W D) (H-only solves read no T).
            "compensation": REQUANT_COMPENSATION if self.paired else None,
            "targets": (
                {
                    "branch_internal": "paired reference output W X",
                    "residual_writer": (
                        "reference residual sum minus the quantized stream's own"
                        if self.staged_rtn
                        else "paired reference output W X"
                    ),
                    "routed_expert": "shared inputs (H-only)",
                }
                if self.paired
                else {"all": "shared inputs (H-only)"} if self.enabled else None
            ),
            "alpha": self.alpha,
            "a_bits": self.a_bits,
            "calib_act_quant": self.calib_act_quant,
            "min_gain_eps": self.min_gain_eps,
            "threshold": "exact" if self.exact_threshold else "surrogate",
            "requested_threshold": self.threshold,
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
        elif self.staged_rtn:
            target = (
                "paired (branch-internal: W X; residual writers: reference residual sum; "
                "routed experts H-only)"
            )
        else:
            target = "paired (W X; routed experts H-only)"
        parts = [f"mismatch={target}"]
        if self.paired:
            parts.append(f"compensation={REQUANT_COMPENSATION:g} (fixed)")
        if self.alpha is not None:
            parts.append(f"alpha={self.alpha:g} (Phase 1 only)")
        parts.append(
            f"a_bits={self.a_bits}, calibration act-quant="
            + ("on" if self.calib_act_quant else "identity" if self.a_bits >= 16 else "off")
        )
        if self.exact_threshold:
            parts.append("threshold=exact (margin relative to the complete row loss)")
        elif self.enabled and self.paired:
            parts.append("threshold=surrogate")
        if self.enabled:
            parts.append(f"min_gain_eps={self.min_gain_eps:g}")
        if not self.enabled:
            parts.append("num_sweeps=0 (no refinement)")
        return f"{self.algorithm}+ReQuant: " + ", ".join(parts)


def parse_calib_act_quant(value: Any) -> Optional[bool]:
    """``requant.calib_act_quant`` as ``None`` (auto), ``True`` or ``False``.

    Accepts the YAML / CLI spellings ``auto`` / ``on`` / ``off`` as well.
    """
    if value is None or isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("auto", "none", ""):
        return None
    if text in ("on", "true", "1", "yes"):
        return True
    if text in ("off", "false", "0", "no"):
        return False
    raise AutoQuantConfigurationError(
        f"requant.calib_act_quant must be auto (null), true or false; got {value!r}"
    )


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
    a_groupsize = getattr(config, "a_groupsize", -1)
    if isinstance(a_groupsize, bool) or not isinstance(a_groupsize, int) or a_groupsize == 0 or a_groupsize < -1:
        raise AutoQuantConfigurationError(
            "quant.a_groupsize must be -1 (one activation range per token) or a positive "
            f"feature-group size; got {a_groupsize!r}."
        )
    implementation = str(_enum_value(getattr(config, "gptq_implementation", GPTQImplementation.native.value)))
    if implementation not in (GPTQImplementation.native.value, GPTQImplementation.upstream.value):
        raise AutoQuantConfigurationError(
            f"quant.gptq_implementation must be 'native' or 'upstream'; got {implementation!r}."
        )
    true_sequential = getattr(config, "true_sequential", True)
    if not isinstance(true_sequential, bool):
        raise AutoQuantConfigurationError(
            f"quant.true_sequential must be true or false; got {true_sequential!r}."
        )
    if implementation == GPTQImplementation.native.value and not true_sequential:
        raise AutoQuantConfigurationError(
            "quant.true_sequential=false needs quant.gptq_implementation: upstream. The native schedule "
            "always calibrates a stage on the outputs of the quantized stages before it."
        )
    if implementation == GPTQImplementation.upstream.value:
        _check_upstream_gptq(config)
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


def _check_upstream_gptq(config: Any) -> None:
    """Refuse what the original GPTQ implementation does not define (``gptq_implementation: upstream``)."""
    algorithm = str(_enum_value(getattr(config, "algorithm", "rtn")))
    if algorithm not in (Algorithm.rtn.value, Algorithm.gptq.value):
        raise AutoQuantConfigurationError(
            f"quant.gptq_implementation: upstream supports algorithm rtn or gptq; got {algorithm!r}. "
            "GPTAQ and ReQuant are not part of the reference implementation."
        )
    if bool(getattr(config, "use_requant", False)):
        raise AutoQuantConfigurationError(
            "quant.gptq_implementation: upstream does not run ReQuant: the mode reproduces the reference "
            "initializer, without any post-quantization refinement. Set use_requant: false."
        )
    if bool(getattr(config, "clip_scale_search", False)):
        raise AutoQuantConfigurationError(
            "quant.gptq_implementation: upstream does not use quant.clip_scale_search: the reference's "
            "LLaMA path fits plain min/max ranges (mse=False), and AutoQuant's clip grid is a "
            "different quantizer. Set clip_scale_search: false (a mapping that names "
            "gptq_implementation: upstream does so by default), or use gptq_implementation: native."
        )
    bits = getattr(config, "bits", 4)
    if isinstance(bits, bool) or not isinstance(bits, int) or not 1 <= bits < 16:
        raise AutoQuantConfigurationError(
            f"quant.gptq_implementation: upstream needs 1 <= quant.bits < 16; got {bits!r}."
        )
    a_bits = getattr(config, "a_bits", 16)
    if isinstance(a_bits, bool) or not isinstance(a_bits, int) or a_bits < 16:
        raise AutoQuantConfigurationError(
            "quant.gptq_implementation: upstream quantizes weights only (the reference has no "
            f"activation quantization); got quant.a_bits={a_bits!r}. Set a_bits: 16."
        )
    for name in ("sym", "act_order", "static_groups"):
        if not isinstance(getattr(config, name, False), bool):
            raise AutoQuantConfigurationError(
                f"quant.{name} must be true or false; got {getattr(config, name)!r}."
            )
    group_size = getattr(config, "group_size", -1)
    if bool(getattr(config, "static_groups", False)) and (group_size is None or group_size <= 0):
        raise AutoQuantConfigurationError(
            "quant.static_groups=true needs a positive quant.group_size (the reference would "
            "divide by its groupsize of -1)."
        )


def describe_resolved_quant(config: Any) -> dict[str, Any]:
    """The quantizer, solver and preprocessing a ``quant`` config resolves to.

    Plain values for logs and run summaries: what is actually computed, with
    the couplings and fixed choices of each mode spelled out (for example the
    native rule that act-order forces static groups when weights are grouped).
    """
    upstream = is_upstream_gptq(config)
    algorithm = str(_enum_value(getattr(config, "algorithm", "rtn")))
    bits = int(getattr(config, "bits", 4))
    sym = bool(getattr(config, "sym", True))
    group_size = getattr(config, "group_size", -1)
    group_size = -1 if group_size is None or group_size <= 0 else int(group_size)
    act_order = bool(getattr(config, "act_order", False))
    static = bool(getattr(config, "static_groups", False))
    if upstream:
        quantizer = {
            "implementation": "gptq_upstream (IST-DASLab/gptq 2d65066)",
            "bits": bits,
            "codes": f"unsigned 0..{2**bits - 1} with zero point",
            "range": (
                "symmetric about zero for rows with negative values, zero point "
                f"{2 ** (bits - 1)}, scale = 2*absmax/{2**bits - 1}"
                if sym
                else "asymmetric min/max, zero point round(-min/scale)"
            ),
            "sym": sym,
            "range_includes_zero": True,
            "zero_width_range": "[-1, 1]",
            "range_search": "none (mse=False)",
            "fit_dtype": "float32",
            "rounding": "round half to even, clamp to the code range",
            "group_size": group_size,
        }
    else:
        maxq = 2 ** (bits - 1) - 1 if sym else 2**bits - 1
        clip = bool(getattr(config, "clip_scale_search", False))
        quantizer = {
            "implementation": "native",
            "bits": bits,
            "codes": f"signed {-(maxq + 1)}..{maxq}, no zero point" if sym else f"unsigned 0..{maxq} with zero point",
            "range": f"scale = absmax/{maxq}" if sym else "asymmetric min/max",
            "sym": sym,
            "range_includes_zero": "per-channel fits only (group-wise RTN fits use the group's min/max)",
            "range_search": (
                "clip grid: 25 shrink steps per bound down to 0.52 (grid=50, maxshrink=0.5), "
                "error |q-x|^2.4" if clip else "none"
            ),
            "fit_dtype": "weight dtype for RTN, float32 inside the GPTQ solve",
            "rounding": "round half to even, clamp to the code range",
            "group_size": group_size,
        }
    resolved: dict[str, Any] = {
        "gptq_implementation": GPTQImplementation.upstream.value if upstream else GPTQImplementation.native.value,
        "quantizer": quantizer,
    }
    if algorithm in (Algorithm.gptq.value, Algorithm.gptaq.value):
        native_static = static or (act_order and group_size != -1)
        resolved["solver"] = {
            "algorithm": algorithm,
            "block_size": int(getattr(config, "block_size", 128)),
            "damp_percent": float(getattr(config, "damp_percent", 0.01)),
            "act_order": act_order,
            "static_groups": static if upstream else native_static,
            "static_groups_note": (
                "independent of act_order" if upstream
                else "forced on by act_order when group_size > 0"
            ),
            "true_sequential": bool(getattr(config, "true_sequential", True)) if upstream else True,
            "hessian": (
                "(2/n_sequences) sum x x^T, float32" if upstream else "(2/n_tokens) sum x x^T, float32"
            ),
            "dead_columns": "unit Hessian diagonal, weight column zeroed",
            "empty_hessian": "error" if upstream else "identity (rounds to nearest)",
            "failed_factorization": "error" if upstream else "damping raised by 0.0015 and retried",
            "refinement": "none" if upstream else ("ReQuant" if bool(getattr(config, "use_requant", False)) else "none"),
        }
        if algorithm == Algorithm.gptaq.value:
            resolved["solver"]["alpha"] = float(getattr(config, "alpha", 0.25))
    else:
        resolved["solver"] = {
            "algorithm": algorithm,
            "refinement": "none" if upstream else ("ReQuant" if bool(getattr(config, "use_requant", False)) else "none"),
        }
    rotation = getattr(config, "rotation", None)
    enabled = bool(getattr(rotation, "enabled", False))
    preprocessing: dict[str, Any] = {"rotation": enabled}
    if enabled:
        online = bool(getattr(rotation, "online_compensation", False))
        preprocessing.update(
            mode=str(_enum_value(getattr(rotation, "mode", "quarot"))),
            rotation_seed=int(getattr(rotation, "seed", 0)),
            fuse_layer_norms=bool(getattr(rotation, "fuse_layer_norms", True)),
            residual_rotation_r1=bool(getattr(rotation, "rotate_embeddings", True)),
            headwise_r2_on_v_and_o=bool(getattr(rotation, "rotate_attention", True)),
            down_proj_input_transform=online and bool(getattr(rotation, "rotate_mlp", True)),
            down_proj_runtime_transform="online Hadamard wrapper" if online else "none",
            tie_gating=bool(getattr(rotation, "tie_gating", True)),
        )
    resolved["preprocessing"] = preprocessing
    return resolved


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
    if raw_threshold is None or threshold not in (
        ReQuantThreshold.surrogate.value, ReQuantThreshold.exact.value
    ):
        raise AutoQuantConfigurationError(
            f"requant.threshold must be the string 'surrogate' or 'exact'; got {raw_threshold!r}"
        )
    a_bits = int(getattr(config, "a_bits", 16))
    requested_calib = parse_calib_act_quant(getattr(rq, "calib_act_quant", None))
    # RTN runs block forwards only when it refines; the GPTQ family always does.
    runs_forwards = enabled if algorithm == "rtn" else use_requant
    return ReQuantPolicy(
        algorithm=algorithm,
        use_requant=use_requant,
        enabled=enabled,
        mismatch=mismatch,
        paired=enabled and mismatch == ReQuantMismatch.paired.value,
        alpha=float(getattr(config, "alpha", 0.25)) if algorithm == "gptaq" else None,
        a_bits=a_bits,
        calib_act_quant=runs_forwards and a_bits < 16 and requested_calib is not False,
        threshold=threshold,
        min_gain_eps=float(getattr(rq, "min_gain_eps", 0.2)),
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

    block_size: int = 128
    """GPTQ error-feedback column block size."""
    damp_percent: float = 0.01
    """Hessian damping as a fraction of ``mean(diag(H))``."""

    act_order: bool = False
    """Activation-order (descending Hessian diagonal) column reordering."""

    static_groups: bool = False
    """Precompute group quant params before the GPTQ loop."""

    gptq_implementation: str = GPTQImplementation.native.value
    """``native`` (default) or ``upstream`` (CLI ``--gptq-implementation``).

    ``upstream`` runs RTN / GPTQ with the semantics of the original GPTQ
    implementation (see :class:`GPTQImplementation`). A mapping that names it (a YAML
    ``quant`` section, ``QuantConfig.new(gptq_implementation=...)``) gets that
    implementation's defaults for the fields it leaves out
    (:data:`UPSTREAM_GPTQ_DEFAULTS`: asymmetric ranges, no groups, no
    activation order, dynamic groups, one statistics pass per block); name
    ``sym: true`` etc. to change them. ``act_order``, ``static_groups`` and
    ``true_sequential`` are independent there, as in the reference. Refinements
    (ReQuant, GPTAQ) and ``clip_scale_search`` are refused in this mode.
    """

    true_sequential: bool = True
    """Solve a block one dependency stage at a time (Q/K/V, O, gate/up, down),
    re-running the block after each stage, so every stage is calibrated on the
    outputs of the quantized stages before it. This is the only native
    schedule. ``false`` (``gptq_implementation: upstream`` only, the reference's
    default) collects the statistics of every linear of a block in one pass,
    before any of them is quantized."""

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
        if "gptq_implementation" in overrides and is_upstream_gptq(merged):
            # The mapping selects the reference's semantics: what it leaves out
            # follows the reference, not AutoQuant's defaults.
            for name, value in UPSTREAM_GPTQ_DEFAULTS.items():
                if name not in overrides:
                    setattr(merged, name, value)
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
