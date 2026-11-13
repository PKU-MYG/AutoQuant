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
    "QKAcceptance",
    "QKObjective",
    "QKRefineMode",
    "QKRefineHParams",
    "ReQuantHParams",
    "QuantConfig",
    "CalibrationConfig",
    "ExperimentConfig",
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

    gla_readout_mse = "gla_readout_mse"
    """Gated Linear Attention layers only: teacher-student pre-normalization head-readout MSE, descended
    with ReQuant's parallel greedy strategy (exact per-move gains, Eq. 4), threshold ``tau`` and numerical
    verification."""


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
    """Alternating rounds (each one Q sweep and one K sweep); stops early when a round moves nothing.
    For ``gla_readout_mse`` it is the greedy budget (ReQuant's ``num_sweeps``): each output channel takes
    at most ``rounds * in_features`` parallel greedy steps."""

    radius: int = 2
    """Largest integer step ``|delta code|`` of one move (each move picks the best legal step)."""

    block: int = 64
    """Columns per exact intra-block refresh of the joint solver (speed only, not the result). Not used
    by ``gla_readout_mse`` (its greedy steps span all columns; ``verify="block"`` checks each channel)."""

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

    order: Optional[str] = None
    """``gla_readout_mse`` only: side order, ``qk`` (``None``; Q with the current K, then K with the
    updated Q) or ``kq``."""

    tau: Optional[float] = None
    """``gla_readout_mse`` only: accept a move only if the readout MSE falls by more than ``tau``
    (mean-MSE units; ``None``: 0, any strict decrease; equality keeps the code)."""

    verify: Optional[str] = None
    """``gla_readout_mse`` only: ``block`` (``None``; check each channel's moves per head with the
    deployed forward, roll back failures), ``code`` (re-score every greedy step the rounding estimate
    does not settle with the deployed forward; practical in float64) or ``none``."""

    bound_factor: Optional[float] = None
    """``gla_readout_mse`` only: multiplier of the rounding estimate that triggers ``verify="code"`` (``None``: 16)."""

    readout_metric: Optional[str] = None
    """``gla_readout_mse`` only: how a readout error is measured. ``prenorm`` (``None``) is the head-readout
    MSE before the per-head output RMSNorm; ``postnorm`` is the first-order error after that norm (its affine
    weight included, the output gate and ``o_proj`` excluded), which divides each (token, head) error by the
    teacher readout's RMS and ignores the radial error the norm removes. ``postnorm`` excludes ``verify="code"``."""


@dataclass
class ReQuantHParams(BaseConfig):
    """Phase-2 ReQuant coordinate-descent hyperparameters."""

    num_sweeps: int = 4
    """Number of coordinate-descent sweeps over the columns."""

    num_candidates: int = 2
    """``±k`` integer step candidates evaluated per move."""

    beta: float = 0.3
    """Activation-aware term strength (weights the dXXT cross term)."""

    lambda_anchor: float = 0.0
    """Anchor regularization pulling codes toward the phase-1 solution."""

    min_gain_eps: float = 0.2
    """Relative-gain threshold a move must clear to be accepted."""

    early_stop_consecutive_cols: int = 0
    """Stop after this many consecutive no-improvement columns (0 disables; cyclic only)."""

    strategy: ReQuantStrategy = ReQuantStrategy.cyclic
    """``cyclic`` or ``parallel_greedy``. Greedy runs at most ``num_sweeps * in_features``
    steps and stops once no output channel has an acceptable move."""

    qk: QKRefineHParams = field(default_factory=QKRefineHParams)
    """Phase-2 solver of ``q_proj`` / ``k_proj``. The fields above configure ordinary
    ReQuant: every linear, or every linear except ``q_proj`` / ``k_proj`` when
    ``qk.mode=alternating``."""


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

    a_bits: int = 16
    """Activation bit-width. ``>=16`` makes ActQuant identity (W4A16).
    ReQuant still collects ``dXXT``: A16 is two-stream residual
    (``fp_inps`` vs ``inps``); ``<16`` is same-residual act-quant."""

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
    """Record MoE router assignments during calibration."""

    fill_uncalibrated_experts: bool = True
    """Quantize experts that received no calibration tokens with RTN."""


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
