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
    input_scale_path: str | None = None
    a_bits: int = 16
    a_asym: bool = False
    a_clip_ratio: float = 1.0
    a_groupsize: int = -1
    eval_seq_len: int = 2048
    eval_max_batches: int | None = 16
    eval_datasets: tuple[str, ...] = ("wikitext2", "ultrachat_2k", "numinamath")

    @property
    def needs_runtime_hadamard(self) -> bool:
        """Whether the weights compute the right function only behind online Hadamard wrappers."""
        if not self.rotate or self.rotation_mode == "spinquant":
            return False
        return self.rotation_mode == "online_hadamard" or bool(self.online_compensation)

    @property
    def act_quant_config(self) -> SimpleNamespace | None:
        if int(self.a_bits) >= 16:
            return None
        return SimpleNamespace(
            a_bits=int(self.a_bits),
            a_asym=bool(self.a_asym),
            a_clip_ratio=float(self.a_clip_ratio),
            a_groupsize=int(self.a_groupsize),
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


def load_eval_checkpoint_config(quant_model: str | Path) -> EvalCheckpointConfig:
    """Best-effort load of eval settings from ``config.yaml`` / sidecar JSON."""
    from auto_quant.algorithms.transforms.rotation.config import INPUT_SCALES_NAME

    root = Path(quant_model).resolve()
    cfg = EvalCheckpointConfig(quant_model=str(root))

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
            rot = quant.get("rotation") or {}
            cfg.rotate = bool(rot.get("enabled", cfg.rotate))
            cfg.rotation_mode = str(rot.get("mode", cfg.rotation_mode))
            cfg.online_compensation = bool(
                rot.get("online_compensation", cfg.online_compensation)
            )
            if rot.get("input_scale_path"):  # the copy the export placed next to the weights
                cfg.input_scale_path = str(root / INPUT_SCALES_NAME)
            cfg.a_bits = int(quant.get("a_bits", cfg.a_bits))
            cfg.a_asym = bool(quant.get("a_asym", cfg.a_asym))
            cfg.a_clip_ratio = float(quant.get("a_clip_ratio", cfg.a_clip_ratio))
            cfg.a_groupsize = int(quant.get("a_groupsize", cfg.a_groupsize))
            logger.info("Loaded eval settings from %s", yaml_path)
            return cfg

    summary = _read_json(root / "run_summary.json")
    if summary:
        cfg.pretrained_model = summary.get("pretrained_model") or cfg.pretrained_model
        cfg.dataset_root = summary.get("dataset_root") or cfg.dataset_root
        cfg.rotate = bool(summary.get("rotate", cfg.rotate))
        cfg.eval_seq_len = int(summary.get("seq_len", cfg.eval_seq_len))
        logger.info("Loaded partial eval settings from run_summary.json")

    qcfg = _read_json(root / "quant_config.json")
    if qcfg:
        cfg.a_bits = int(qcfg.get("a_bits", cfg.a_bits))
        cfg.a_asym = bool(qcfg.get("a_asym", cfg.a_asym))
        cfg.a_clip_ratio = float(qcfg.get("a_clip_ratio", cfg.a_clip_ratio))
        cfg.a_groupsize = int(qcfg.get("a_groupsize", cfg.a_groupsize))
        logger.info("Loaded act-quant settings from quant_config.json")

    # run_summary.json records the executed quant config; quant_config.json is written by every export.
    rotation = qcfg.get("rotation") or (summary.get("quant_config") or {}).get("rotation") or {}
    if rotation:
        cfg.rotate = bool(rotation.get("enabled", cfg.rotate))
        cfg.rotation_mode = str(rotation.get("mode", cfg.rotation_mode))
        cfg.online_compensation = bool(rotation.get("online_compensation", cfg.online_compensation))
        if rotation.get("input_scales") or rotation.get("input_scale_path"):
            cfg.input_scale_path = str(root / INPUT_SCALES_NAME)
    elif cfg.rotate:
        logger.warning(
            "%s is rotated but does not record whether down_proj needs its online Hadamard; assuming it does not.", root
        )

    spin = _read_json(root / "spinquant_config.json")
    if spin:
        cfg.rotate = True
        cfg.rotation_mode = "spinquant"
        logger.info("Detected spinquant_config.json -> rotation_mode=spinquant")

    return cfg
