from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from auto_quant.config import QuantConfig

if TYPE_CHECKING:
    import torch


def export_model(model: "torch.nn.Module", output_dir: str, format: str, quant_config: QuantConfig) -> None:
    """Save a quantized HF model with standard Linear weight keys.

    Unwraps :class:`OnlineHadamardLinear` / :class:`ActQuantWrapper` so
    checkpoints use ``down_proj.weight`` (not nested ``.module.weight``).
    Reloading rotated / W4A4 models must re-wrap for inference.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    from auto_quant.algorithms.transforms.rotation.transform import (
        unwrap_online_hadamard_for_export,
    )

    n_unwrapped = unwrap_online_hadamard_for_export(model)
    if n_unwrapped:
        import logging

        logging.getLogger("auto_quant").info(
            "Unwrapped %d runtime wrappers (OnlineHadamard/ActQuant) before export.",
            n_unwrapped,
        )

    if hasattr(model, "save_pretrained"):
        model.save_pretrained(output_path)
    else:
        import torch

        torch.save(model.state_dict(), output_path / "pytorch_model.bin")

    (output_path / "quant_config.json").write_text(_format_quant_config(format, quant_config), encoding="utf-8")
    _maybe_save_spinquant_config(model, output_path)


def _format_quant_config(format: str, quant_config: QuantConfig) -> str:
    import json

    payload = {
        "format": format,
        "bits": quant_config.bits,
        "group_size": quant_config.group_size,
        "sym": quant_config.sym,
        "algorithm": quant_config.algorithm,
        "a_bits": getattr(quant_config, "a_bits", 16),
        "a_asym": getattr(quant_config, "a_asym", False),
        "a_clip_ratio": getattr(quant_config, "a_clip_ratio", 1.0),
        "a_groupsize": getattr(quant_config, "a_groupsize", -1),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _maybe_save_spinquant_config(model, output_path: Path) -> None:
    """Persist SpinQuant online-rotation flags for reload / PPL restore."""
    import json
    import logging

    cfg = getattr(model, "_spinquant_config", None)
    if cfg is None:
        return
    payload = {
        "r1": bool(getattr(cfg, "r1", True)),
        "r2": bool(getattr(cfg, "r2", True)),
        "r3": bool(getattr(cfg, "r3", False)),
        "r4": bool(getattr(cfg, "r4", False)),
        "online_r1_rotation": bool(getattr(cfg, "online_r1_rotation", False)),
        "random_r3": bool(getattr(cfg, "random_r3", False)),
        "random_r4": bool(getattr(cfg, "random_r4", False)),
        "rotation_size": getattr(cfg, "rotation_size", None),
    }
    (output_path / "spinquant_config.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    logging.getLogger("auto_quant").info(
        "Wrote spinquant_config.json (reload needs restore_spinquant_hooks_for_inference)."
    )
