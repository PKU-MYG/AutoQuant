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
    "ReQuantStrategy",
    "ReQuantMismatch",
    "ReQuantThreshold",
    "RTNCalibrationSchedule",
    "ReQuantPolicy",
    "DEFAULT_REQUANT_BETA",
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


class ReQuantStrategy(StrEnum):
    """Order in which ReQuant applies integer moves (same objective either way)."""

    cyclic = "cyclic"
    """Sweep the columns in order, ``num_sweeps`` times (original)."""

    parallel_greedy = "parallel_greedy"
    """Each step applies every output channel's best move at once, until none improves."""


class ReQuantMismatch(StrEnum):
    """Reference of ordinary ReQuant's Phase-2 objective (the same for every initialiser)."""

    paired = "paired"
    """Eligible linears score moves against ``W[U + beta (X - U)]``: the paired
    full-precision inputs ``X`` enter through ``dXXT = (X - U) U^T``. Routed MoE
    experts stay H-only (their token sets differ between the two streams)."""

    none = "none"
    """H-only: every linear scores moves against ``W U`` (shared inputs); ``beta`` is unused."""


class ReQuantThreshold(StrEnum):
    """Loss the relative acceptance margin of ordinary ReQuant is a fraction of.

    A move is accepted when its gain beats ``min_gain_eps * loss / in_features``.
    Per output row the scored objective is ``L_beta = S + K`` with
    ``S = e H e^T + 2 beta e (w dXXT)^T`` (``e = w - q``) and the move-independent
    ``K = beta^2 (2/n) |w (X - U)|^2``.
    """

    surrogate = "surrogate"
    """``loss = max(S, 1e-12)``: the historical rule and the default. ``S`` omits
    ``K``, so on a paired linear the margin is smaller than the stated fraction
    of the loss, down to "any decrease" where ``S <= 0``."""

    exact = "exact"
    """``loss = max(S + K, 1e-12)``, the complete nonnegative ``L_beta``. Collects
    one extra value per output row with the statistics (no extra ``in x in``
    matrix). Equal to ``surrogate`` when ``min_gain_eps = 0`` and on H-only
    linears (``K = 0``)."""


DEFAULT_REQUANT_BETA = 0.25
"""Default ``beta`` of ordinary ReQuant on every configuration path (CLI, YAML, Python)."""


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
    ReQuant's ``num_sweeps``, ``num_candidates``, ``beta``, ``min_gain_eps``,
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


class RTNCalibrationSchedule(StrEnum):
    """When RTN + ReQuant collects the quantized-stream statistics of a block.

    Only the timing of the student statistics differs; the objective, the
    solver and the reference stream are the same.
    """

    single_pass = "single_pass"
    """Default, the historical schedule: one set of forwards through the RTN
    block collects every projection's statistics, then all are refined.
    A projection that reads the output of another one of the block is refined
    on the inputs its *unrefined* predecessors produce."""

    dependency_aware = "dependency_aware"
    """The block is refined stage by stage in forward dependency order (input
    projections, then the output projection of each branch; parallel experts
    share a stage). Each stage replays the calibration batches through the
    block as refined so far, so every projection is refined on the inputs its
    finalized predecessors produce. Costs one set of block forwards per stage
    (four for an attention + MLP block) instead of one."""


@dataclass
class ReQuantHParams(BaseConfig):
    """Phase-2 ReQuant coordinate-descent hyperparameters."""

    num_sweeps: int = 4
    """Number of coordinate-descent sweeps over the columns."""

    num_candidates: int = 2
    """``±k`` integer step candidates evaluated per move."""

    beta: float = DEFAULT_REQUANT_BETA
    """Weight of the paired-input cross term: Phase-2 scores moves against the
    target ``W[U + beta (X - U)]`` (``U`` quantized-stream inputs, ``X``
    full-precision inputs). ``0`` is the shared-input objective, ``1`` the
    full reference output; values below 1 damp the correction, which can
    overfit a finite calibration set. Only used with ``mismatch=paired``.
    Independent of GPTAQ's Phase-1 ``alpha``. The default is 0.25 on every
    configuration path (Python / YAML configs that omitted it used 0.3 before)."""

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

    threshold: ReQuantThreshold = ReQuantThreshold.surrogate
    """What ``min_gain_eps`` is relative to (:class:`ReQuantThreshold`): ``surrogate``
    (default; the historical rule, which leaves the move-independent part of
    the paired objective out of the loss) or ``exact`` (the complete
    ``L_beta``). The objective and its minimisers are the same; only which
    improving moves count as too small differs."""

    early_stop_consecutive_cols: int = 0
    """Stop after this many consecutive no-improvement columns (0 disables; cyclic only)."""

    strategy: ReQuantStrategy = ReQuantStrategy.cyclic
    """``cyclic`` or ``parallel_greedy``. Greedy runs at most ``num_sweeps * in_features``
    steps and stops once no output channel has an acceptable move."""

    rtn_calibration_schedule: RTNCalibrationSchedule = RTNCalibrationSchedule.single_pass
    """RTN + ReQuant only (:class:`RTNCalibrationSchedule`): ``single_pass``
    (default, the historical behaviour) or ``dependency_aware`` (statistics of
    each dependency stage are collected after the stages that feed it were
    refined). GPTQ / GPTAQ always calibrate in dependency order and reject
    ``dependency_aware``."""

    qk: QKRefineHParams = field(default_factory=QKRefineHParams)
    """Phase-2 solver of ``q_proj`` / ``k_proj``. The fields above configure ordinary
    ReQuant: every linear, or every linear except ``q_proj`` / ``k_proj`` when
    ``qk.mode=alternating``."""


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

    beta: float
    paired: bool
    """Eligible linears (dense, shared expert) receive the paired-input statistic.
    False for ``mismatch=none`` and for ``beta == 0``, where it would be unused."""

    alpha: Optional[float]
    """GPTAQ Phase-1 strength (``None`` for other algorithms). Independent of ``beta``."""

    a_bits: int
    calib_act_quant: bool
    """The quantized calibration stream is activation fake-quantized."""

    threshold: str = ReQuantThreshold.surrogate.value
    """Requested ``requant.threshold``: ``surrogate`` or ``exact``."""

    min_gain_eps: float = 0.2

    requested_rtn_calibration_schedule: str = RTNCalibrationSchedule.single_pass.value
    """Requested ``requant.rtn_calibration_schedule``."""

    @property
    def rtn_calibration_schedule(self) -> str:
        """Schedule RTN + ReQuant runs: ``dependency_aware`` only when it refines.

        Plain RTN (and ``num_sweeps = 0``) runs no block forward, so there is
        nothing to schedule and the effective value is ``single_pass``.
        """
        if self.algorithm == "rtn" and self.enabled:
            return self.requested_rtn_calibration_schedule
        return RTNCalibrationSchedule.single_pass.value

    @property
    def dependency_aware_rtn(self) -> bool:
        return self.rtn_calibration_schedule == RTNCalibrationSchedule.dependency_aware.value

    @property
    def exact_threshold(self) -> bool:
        """Paired linears measure their margin against the complete ``L_beta``.

        False whenever ``exact`` would compute what ``surrogate`` does: no
        refinement, no paired linear (``K = 0``), or a zero margin. Only then
        is the per-row mismatch energy collected.
        """
        return (
            self.enabled
            and self.paired
            and self.threshold == ReQuantThreshold.exact.value
            and self.min_gain_eps != 0.0
        )

    @property
    def beta_eff(self) -> float:
        """``beta`` on eligible paired linears, 0 on H-only ones."""
        return self.beta if self.paired else 0.0

    @property
    def legacy_equivalent(self) -> bool:
        """The run computes what its path did before ``requant.mismatch`` existed.

        Then: GPTQ + ReQuant used the paired statistic, GPTAQ + ReQuant and
        RTN + ReQuant were H-only, and only the GPTQ / GPTAQ drivers
        activation-quantized the calibration stream. Checkpoint fingerprints
        of such runs are unchanged, so interrupted runs can still resume.
        """
        rtn = self.algorithm == "rtn"
        legacy_calib = self.use_requant and self.a_bits < 16 and not rtn
        legacy_paired = self.enabled and self.algorithm == "gptq" and self.beta != 0.0
        return self.calib_act_quant == legacy_calib and self.paired == legacy_paired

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
        self.check_calibration_schedule()

    def check_calibration_schedule(self) -> None:
        """Raise when ``requant.rtn_calibration_schedule`` is set for a run that cannot use it."""
        if (
            self.algorithm != "rtn"
            and self.requested_rtn_calibration_schedule != RTNCalibrationSchedule.single_pass.value
        ):
            raise AutoQuantConfigurationError(
                f"requant.rtn_calibration_schedule={self.requested_rtn_calibration_schedule} applies "
                f"to RTN + ReQuant only; {self.algorithm.upper()} always solves its groups in "
                "dependency order, so the value would be ignored. Remove it (or set it to "
                "single_pass)."
            )

    def fallbacks(self) -> list[str]:
        """Why some (or all) linears are not refined against the paired target."""
        if not self.enabled:
            return []
        reasons = []
        if self.mismatch == ReQuantMismatch.paired.value and not self.paired:
            reasons.append(
                "beta=0: the paired-input correction has zero weight, so the statistic is "
                "not collected and every linear is H-only"
            )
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
            "beta": self.beta,
            "beta_eff": self.beta_eff,
            "alpha": self.alpha,
            "a_bits": self.a_bits,
            "calib_act_quant": self.calib_act_quant,
            "min_gain_eps": self.min_gain_eps,
            "threshold": "exact" if self.exact_threshold else "surrogate",
            "requested_threshold": self.threshold,
            # When the quantized-stream statistics of a projection are collected
            # relative to the projections that feed it.
            "calibration_order": (
                self.rtn_calibration_schedule if self.algorithm == "rtn" else "dependency"
            ),
            "rtn_calibration_schedule": self.rtn_calibration_schedule if self.algorithm == "rtn" else None,
            "requested_rtn_calibration_schedule": self.requested_rtn_calibration_schedule,
            "fallbacks": self.fallbacks(),
        }

    def describe(self) -> str:
        """One line for logs and resume messages."""
        if not self.use_requant:
            return "ReQuant off"
        target = (
            f"paired (target W[U + {self.beta:g}(X - U)]; routed experts H-only)"
            if self.paired
            else "none (H-only, target W U" + (
                "; beta=0 requested" if self.mismatch == "paired" and self.enabled else ""
            ) + ")"
        )
        parts = [f"mismatch={target}", f"beta={self.beta:g}"]
        if self.alpha is not None:
            parts.append(f"alpha={self.alpha:g} (Phase 1 only)")
        parts.append(
            f"a_bits={self.a_bits}, calibration act-quant="
            + ("on" if self.calib_act_quant else "identity" if self.a_bits >= 16 else "off")
        )
        if self.exact_threshold:
            parts.append("threshold=exact (margin relative to the complete L_beta)")
        if self.dependency_aware_rtn:
            parts.append("rtn_calibration_schedule=dependency_aware")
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
    beta = float(getattr(rq, "beta", DEFAULT_REQUANT_BETA))
    raw_threshold = getattr(rq, "threshold", ReQuantThreshold.surrogate)
    threshold = str(raw_threshold.value if isinstance(raw_threshold, Enum) else raw_threshold).strip().lower()
    if raw_threshold is None or threshold not in (
        ReQuantThreshold.surrogate.value, ReQuantThreshold.exact.value
    ):
        raise AutoQuantConfigurationError(
            f"requant.threshold must be the string 'surrogate' or 'exact'; got {raw_threshold!r}"
        )
    raw_schedule = getattr(rq, "rtn_calibration_schedule", RTNCalibrationSchedule.single_pass)
    schedule = str(raw_schedule.value if isinstance(raw_schedule, Enum) else raw_schedule).strip().lower()
    if raw_schedule is None or schedule not in (
        RTNCalibrationSchedule.single_pass.value, RTNCalibrationSchedule.dependency_aware.value
    ):
        raise AutoQuantConfigurationError(
            "requant.rtn_calibration_schedule must be the string 'single_pass' or "
            f"'dependency_aware'; got {raw_schedule!r}"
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
        beta=beta,
        paired=enabled and mismatch == ReQuantMismatch.paired.value and beta != 0.0,
        alpha=float(getattr(config, "alpha", 0.25)) if algorithm == "gptaq" else None,
        a_bits=a_bits,
        calib_act_quant=runs_forwards and a_bits < 16 and requested_calib is not False,
        threshold=threshold,
        min_gain_eps=float(getattr(rq, "min_gain_eps", 0.2)),
        requested_rtn_calibration_schedule=schedule,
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

    alpha: float = 0.25
    """GPTAQ Phase-1 correction strength (``algorithm: gptaq`` only; CLI ``--alpha``).
    ``0`` makes Phase-1 plain GPTQ. Independent of ``requant.beta``."""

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
