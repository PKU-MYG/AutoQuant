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
from typing import Any, Iterable, Optional, Type, TypeVar

from auto_quant.exceptions import AutoQuantConfigurationError

__all__ = [
    "StrEnum",
    "BaseConfig",
    "Algorithm",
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
    gptq = "gptq"
    gptaq = "gptaq"
    requant = "requant"


class BaseConfig:
    """Mixin adding construction/serialization helpers to dataclass configs."""

    @classmethod
    def new(cls: Type[C], **overrides: Any) -> C:
        """Build a config from defaults, applying ``overrides`` (nested-aware)."""
        return cls()._merge(overrides)  # type: ignore[call-arg]

    def update_with(self: C, **overrides: Any) -> C:
        """Return a copy with ``overrides`` applied, leaving ``self`` untouched."""
        return self._merge(overrides)

    def asdict(self, exclude: Optional[Iterable[str]] = None) -> dict[str, Any]:
        out = asdict(self, dict_factory=_dict_factory)  # type: ignore[call-overload]
        for name in exclude or ():
            out.pop(name, None)
        return out

    def save(self, path: str) -> None:
        """Serialize to a YAML file."""
        import yaml

        with open(path, "w") as f:
            yaml.safe_dump(self.asdict(), f, sort_keys=False)

    @classmethod
    def load(cls: Type[C], path: str, overrides: Optional[dict[str, Any]] = None) -> C:
        """Load from a YAML file, then apply optional ``overrides``."""
        import yaml

        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        return cls.new(**raw)._merge(overrides or {})

    #: Accepted legacy YAML/CLI keys remapped onto current field names.
    _FIELD_ALIASES: dict[str, str] = {
        "gptq_plus_root": "dataset_root",
        "gptq_plus_tie_gating": "tie_gating",
    }

    def _merge(self: C, overrides: dict[str, Any]) -> C:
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


def _dict_factory(items):
    return {k: (v.value if isinstance(v, Enum) else v) for k, v in items}


def _default_rotation():
    # Lazy import breaks the config <- rotation.config <- config cycle.
    from auto_quant.algorithms.transforms.rotation.config import RotationConfig

    return RotationConfig()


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
    """Stop after this many consecutive no-improvement columns (0 disables)."""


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

    mse: bool = False
    """Use MSE-optimal clipping when searching quantization params."""

    block_size: int = 128
    """GPTQ error-feedback column block size."""

    damp_percent: float = 0.01
    """Hessian damping as a fraction of ``mean(diag(H))``."""

    act_order: bool = False
    """Activation-order (descending Hessian diagonal) column reordering."""

    static_groups: bool = False
    """Precompute group quant params before the GPTQ loop."""

    use_requant: bool = False
    """Enable the phase-2 ReQuant refinement."""

    requant: ReQuantHParams = field(default_factory=ReQuantHParams)
    """ReQuant phase-2 hyperparameters (used when ``use_requant``)."""

    rotation: Any = field(default_factory=_default_rotation)
    """Hadamard rotation applied before quantization."""


@dataclass
class CalibrationConfig(BaseConfig):
    """Calibration data / capture configuration."""

    nsamples: int = 128
    """Number of calibration sequences."""

    seqlen: int = 2048
    """Calibration sequence length in tokens."""

    batch_size: int = 1
    """Calibration forward batch size."""

    dataset: str = "neuralmagic"
    """Calibration corpus. Default ``neuralmagic`` =
    ``neuralmagic/LLM_compression_calibration`` (Open-Platypus). Also supports
    ``wikitext2`` / ``ultrachat_2k`` / ``numinamath``. Prefer a local
    ``dataset_root`` mirror or HF hub."""

    collect_moe_routing: bool = True
    """Record MoE router assignments during calibration."""

    fill_uncalibrated_experts: bool = True
    """Quantize experts that received no calibration tokens with RTN."""


@dataclass
class ExperimentConfig(BaseConfig):
    """A full, reproducible quantization run.

    Top-level config nesting the quantization and calibration configs plus run
    metadata, so a single YAML under ``configs/`` fully describes a run.
    ``scripts/run_quantization.py`` loads it with ``--config`` and writes the
    resolved config back to ``{output_dir}/config.yaml``.
    """

    run_name: str = "autoquant"
    """Human-readable name for the run (used in logs / output naming)."""

    pretrained_model: str = ""
    """Path to the unquantized HF model directory (e.g. ``/home/mayongge/models/...``)."""

    dataset_root: str | None = None
    """Offline dataset mirrors root (e.g. ``/home/mayongge/dataset``). Must contain
    ``LLM_compression_calibration``, ``wikitext``, etc. Overrides
    ``AUTOQUANT_DATA_ROOT`` when set."""

    output_dir: str = ""
    """Where the quantized model and run summary are written."""

    backend: str = "standalone"
    """``standalone`` (in-tree driver) is the supported backend."""

    device_map: str = "0"
    """GPU index, comma list (``0,1,2,3``), or ``auto`` for block placement."""

    device: str | None = None
    """[standalone] single device override, e.g. ``cuda:0``."""

    disk_layerwise: bool = False
    """Stream blocks from disk: the model is a meta skeleton, each block is
    hydrated from the source safetensors right before quantization, saved to an
    incremental per-layer checkpoint right after, and released. The final HF
    checkpoint is assembled from the incremental checkpoints (CPU stays at a
    few GB regardless of model size). Compatible with Hadamard rotation via
    streaming rotate-on-hydrate."""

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
