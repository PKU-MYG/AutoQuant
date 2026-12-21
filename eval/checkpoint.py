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
    online_hadamard_fp32: bool = True
    a_bits: int = 16
    a_asym: bool = False
    a_clip_ratio: float = 1.0
    a_groupsize: int = -1
    k_bits: int = 16
    k_asym: bool = False
    k_clip_ratio: float = 0.9
    k_groupsize: int = -1
    v_bits: int = 16
    v_asym: bool = False
    v_clip_ratio: float = 0.9
    v_groupsize: int = -1
    eval_seq_len: int = 2048
    eval_max_batches: int | None = 16
    eval_datasets: tuple[str, ...] = ("wikitext2", "ultrachat_2k", "numinamath")
    from_config_yaml: bool = False

    @property
    def act_quant_config(self) -> SimpleNamespace | None:
        if int(self.a_bits) >= 16 and int(self.k_bits) >= 16 and int(self.v_bits) >= 16:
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
            v_bits=int(self.v_bits),
            v_asym=bool(self.v_asym),
            v_clip_ratio=float(self.v_clip_ratio),
            v_groupsize=int(self.v_groupsize),
            enable_aq_calibration=True,
        )

    @property
    def akv_settings(self) -> dict[str, Any]:
        return {
            "a_bits": int(self.a_bits),
            "a_asym": bool(self.a_asym),
            "a_clip_ratio": float(self.a_clip_ratio),
            "a_groupsize": int(self.a_groupsize),
            "k_bits": int(self.k_bits),
            "k_asym": bool(self.k_asym),
            "k_clip_ratio": float(self.k_clip_ratio),
            "k_groupsize": int(self.k_groupsize),
            "v_bits": int(self.v_bits),
            "v_asym": bool(self.v_asym),
            "v_clip_ratio": float(self.v_clip_ratio),
            "v_groupsize": int(self.v_groupsize),
        }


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
            if "online_hadamard_fp32" in rot and rot["online_hadamard_fp32"] is not None:
                cfg.online_hadamard_fp32 = bool(rot["online_hadamard_fp32"])
            if "a_bits" in quant and quant["a_bits"] is not None:
                cfg.a_bits = int(quant["a_bits"])
            if "a_asym" in quant and quant["a_asym"] is not None:
                cfg.a_asym = bool(quant["a_asym"])
            if "a_clip_ratio" in quant and quant["a_clip_ratio"] is not None:
                cfg.a_clip_ratio = float(quant["a_clip_ratio"])
            if "a_groupsize" in quant and quant["a_groupsize"] is not None:
                cfg.a_groupsize = int(quant["a_groupsize"])
            if "k_bits" in quant and quant["k_bits"] is not None:
                cfg.k_bits = int(quant["k_bits"])
            if "k_asym" in quant and quant["k_asym"] is not None:
                cfg.k_asym = bool(quant["k_asym"])
            if "k_clip_ratio" in quant and quant["k_clip_ratio"] is not None:
                cfg.k_clip_ratio = float(quant["k_clip_ratio"])
            if "k_groupsize" in quant and quant["k_groupsize"] is not None:
                cfg.k_groupsize = int(quant["k_groupsize"])
            if "v_bits" in quant and quant["v_bits"] is not None:
                cfg.v_bits = int(quant["v_bits"])
            if "v_asym" in quant and quant["v_asym"] is not None:
                cfg.v_asym = bool(quant["v_asym"])
            if "v_clip_ratio" in quant and quant["v_clip_ratio"] is not None:
                cfg.v_clip_ratio = float(quant["v_clip_ratio"])
            if "v_groupsize" in quant and quant["v_groupsize"] is not None:
                cfg.v_groupsize = int(quant["v_groupsize"])
            cfg.from_config_yaml = True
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
        if "rotate" in qcfg and qcfg["rotate"] is not None:
            cfg.rotate = bool(qcfg["rotate"])
        if "rotation_mode" in qcfg and qcfg["rotation_mode"] is not None:
            cfg.rotation_mode = str(qcfg["rotation_mode"])
        if "online_compensation" in qcfg and qcfg["online_compensation"] is not None:
            cfg.online_compensation = bool(qcfg["online_compensation"])
        if "online_hadamard_fp32" in qcfg and qcfg["online_hadamard_fp32"] is not None:
            cfg.online_hadamard_fp32 = bool(qcfg["online_hadamard_fp32"])
        for attr, cast in (
            ("a_bits", int),
            ("a_asym", bool),
            ("a_clip_ratio", float),
            ("a_groupsize", int),
            ("k_bits", int),
            ("k_asym", bool),
            ("k_clip_ratio", float),
            ("k_groupsize", int),
            ("v_bits", int),
            ("v_asym", bool),
            ("v_clip_ratio", float),
            ("v_groupsize", int),
        ):
            if attr in qcfg and qcfg[attr] is not None:
                setattr(cfg, attr, cast(qcfg[attr]))
        logger.info("Loaded quant/AKV settings from quant_config.json")

    spin = _read_json(root / "spinquant_config.json")
    if spin:
        cfg.rotate = True
        cfg.rotation_mode = "spinquant"
        logger.info("Detected spinquant_config.json -> rotation_mode=spinquant")

    return cfg
