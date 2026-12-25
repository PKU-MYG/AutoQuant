"""Resolve eval settings from an AutoQuant output directory."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

logger = logging.getLogger("auto_quant.eval")


@dataclass
class EvalCheckpointConfig:
    """Inference/eval settings inferred from a quantized run directory."""

    quant_model: str
    pretrained_model: str | None = None
    dataset_root: str | None = None
    rotate: bool = False
    rotation_mode: str = "quarot"
    online_compensation: bool = False
    #: Older checkpoints do not mention it, and do not have it.
    cross_head_hadamard: bool = False
    #: Whether queries and keys are rotated before the K cache is quantized (``k_bits`` below 16).
    qk_hadamard: bool = False
    a_bits: int = 16
    a_asym: bool = False
    a_clip_ratio: float = 1.0
    a_groupsize: int = -1
    k_bits: int = 16
    k_asym: bool = False
    k_clip_ratio: float = 1.0
    k_groupsize: int = -1
    eval_seq_len: int = 2048
    eval_max_batches: int | None = 16
    eval_datasets: tuple[str, ...] = ("wikitext2", "ultrachat_2k", "numinamath")

    @property
    def needs_runtime_hadamard(self) -> bool:
        """Whether the weights compute the right function only behind online Hadamard wrappers."""
        if not self.rotate or self.rotation_mode == "spinquant":
            return False
        return bool(self.online_compensation or self.cross_head_hadamard)

    @property
    def act_quant_config(self) -> SimpleNamespace | None:
        """Settings of the activation and K cache quantizers, ``None`` for a checkpoint without either."""
        if min(int(self.a_bits), int(self.k_bits)) >= 16:
            return None
        return SimpleNamespace(
            a_bits=int(self.a_bits),
            a_asym=bool(self.a_asym),
            a_clip_ratio=float(self.a_clip_ratio),
            a_groupsize=int(self.a_groupsize),
            k_bits=int(self.k_bits),
            k_asym=bool(self.k_asym),
            k_clip_ratio=float(self.k_clip_ratio),
            k_groupsize=int(self.k_groupsize),
            qk_hadamard=bool(self.rotate and self.qk_hadamard),
            enable_aq_calibration=True,
        )


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    try:
        import yaml

        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to read %s: %s", path, exc)
        return {}


def _optional_int(raw: dict[str, Any], key: str, default: int | None) -> int | None:
    """Return ``int(raw[key])``, keeping ``default`` only for a missing / null value.

    Zero and negative values are preserved (``eval_max_batches <= 0`` means the
    full test set), unlike an ``or`` fallback that replaces every falsy value.
    """
    value = raw.get(key)
    return default if value is None else int(value)


def _use_rotation(cfg: EvalCheckpointConfig, rotation: dict[str, Any] | None) -> bool:
    """Take over the recorded ``rotation`` of a checkpoint; False if there is no record."""
    if not isinstance(rotation, dict) or "enabled" not in rotation:
        return False
    cfg.rotate = bool(rotation["enabled"])
    cfg.rotation_mode = str(rotation.get("mode") or cfg.rotation_mode)
    if cfg.rotate and cfg.rotation_mode == "online_hadamard":
        raise ValueError(
            f"{cfg.quant_model} was quantized with rotation.mode=online_hadamard, which this version cannot run: without its "
            "transforms the weights compute something else. Use the branch exp/online-hadamard."
        )
    for key in ("online_compensation", "cross_head_hadamard", "qk_hadamard"):
        setattr(cfg, key, bool(rotation.get(key, False)))
    return True


def _use_quantizers(cfg: EvalCheckpointConfig, quant: dict[str, Any]) -> None:
    """Take over the settings of the activation and K cache quantizers from the ``quant`` section of a configuration."""
    for prefix in ("a", "k"):
        for name, kind in (("bits", int), ("asym", bool), ("clip_ratio", float), ("groupsize", int)):
            key = f"{prefix}_{name}"
            setattr(cfg, key, kind(quant.get(key, getattr(cfg, key))))


def use_exported_settings(cfg: EvalCheckpointConfig, exported: dict[str, Any]) -> EvalCheckpointConfig:
    """``cfg`` with the quantizers and the rotation in ``exported``, the contents of a ``quant_config.json``."""
    _use_quantizers(cfg, exported)
    _use_rotation(cfg, exported.get("rotation"))
    return cfg


def load_eval_checkpoint_config(quant_model: str | Path) -> EvalCheckpointConfig:
    """Best-effort load of eval settings from ``config.yaml`` / sidecar JSON.

    The rotation is taken from ``quant_config.json``, if it names one: the export writes it together with the weights.
    Without that file, ``config.json`` tells which online Hadamard transforms the weights need.
    """
    from auto_quant.algorithms.transforms.rotation.record import ONLINE_HADAMARD_METHOD, marked_rotation

    root = Path(quant_model).resolve()
    cfg = EvalCheckpointConfig(quant_model=str(root))
    exported = _read_json(root / "quant_config.json")
    rotation = exported.get("rotation") or marked_rotation(root, ONLINE_HADAMARD_METHOD)

    yaml_path = root / "config.yaml"
    if yaml_path.is_file():
        raw = _load_yaml_dict(yaml_path)
        if raw:
            cfg.pretrained_model = raw.get("pretrained_model") or cfg.pretrained_model
            cfg.dataset_root = raw.get("dataset_root") or cfg.dataset_root
            cfg.eval_seq_len = int(raw.get("eval_seqlen", cfg.eval_seq_len) or cfg.eval_seq_len)
            cfg.eval_max_batches = _optional_int(
                raw, "eval_max_batches", cfg.eval_max_batches
            )
            quant = raw.get("quant") or {}
            _use_rotation(cfg, quant.get("rotation"))
            _use_quantizers(cfg, quant)
            _use_rotation(cfg, rotation)
            logger.info("Loaded eval settings from %s", yaml_path)
            return cfg

    summary = _read_json(root / "run_summary.json")
    if summary:
        cfg.pretrained_model = summary.get("pretrained_model") or cfg.pretrained_model
        cfg.dataset_root = summary.get("dataset_root") or cfg.dataset_root
        cfg.rotate = bool(summary.get("rotate", cfg.rotate))
        cfg.eval_seq_len = int(summary.get("seq_len", cfg.eval_seq_len))
        logger.info("Loaded partial eval settings from run_summary.json")

    if exported:
        _use_quantizers(cfg, exported)
        logger.info("Loaded act-quant settings from quant_config.json")

    # run_summary.json holds the executed configuration, too (runs up to December 2026: only there).
    if not _use_rotation(cfg, rotation or (summary.get("quant_config") or {}).get("rotation")) and cfg.rotate:
        logger.warning(
            "%s is rotated but does not record whether its weights need online Hadamard transforms; assuming they do not.", root
        )

    spin = _read_json(root / "spinquant_config.json")
    if spin:
        cfg.rotate = True
        cfg.rotation_mode = "spinquant"
        logger.info("Detected spinquant_config.json -> rotation_mode=spinquant")

    return cfg
