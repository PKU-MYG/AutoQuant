from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from auto_quant.config import QuantConfig

if TYPE_CHECKING:
    import torch


def export_model(model: "torch.nn.Module", output_dir: str, format: str, quant_config: QuantConfig) -> None:
    """Save a quantized HF model with standard Linear weight keys.

    Unwraps any :class:`OnlineHadamardLinear` wrappers first so checkpoints use
    ``down_proj.weight`` (not ``down_proj.module.weight``). Reloading for
    rotated models must call ``wrap_online_hadamard_for_inference``, or
    ``LocalRotation.of_checkpoint(...).wrap_model()`` where ``config.json``
    asks for online transforms (``eval.model_loader`` does both).

    Qwen3.5 keeps its MTP head (rotation adapter flagged in the config) and,
    when exported from the text-only class, the composite source config and
    vision tensors (see :mod:`auto_quant.modeling.qwen35_mtp`).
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
            "Unwrapped %d OnlineHadamardLinear modules before export.", n_unwrapped
        )

    from auto_quant.modeling.qwen35_mtp import (
        preserve_source_mtp_weights,
        restore_qwen35_source_layout,
        sync_mtp_rotation_config,
    )

    sync_mtp_rotation_config(model)
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(output_path)
    else:
        import torch

        torch.save(model.state_dict(), output_path / "pytorch_model.bin")

    preserve_source_mtp_weights(model, output_path)
    restore_qwen35_source_layout(model, output_path)

    from auto_quant.algorithms.transforms.rotation.local import STATE_FILE
    from auto_quant.algorithms.transforms.rotation.record import mark_checkpoint

    local_rotation = getattr(model, "_local_rotation", None)
    if local_rotation is not None:
        local_rotation.save(output_path)
    else:
        (output_path / STATE_FILE).unlink(missing_ok=True)
    mark_checkpoint(output_path, None if local_rotation is None else local_rotation.describe())

    write_quant_settings(output_path, format, quant_config, local_rotation)
    _maybe_save_spinquant_config(model, output_path)


def write_quant_settings(output_path: Path, format: str, quant_config: QuantConfig, local_rotation=None) -> None:
    """``quant_config.json``: what has to be known to load the weights in ``output_path``, written along with them.

    So are the input scales, without which the weights of ``rotation.mode=online_hadamard`` compute something else.
    """
    import shutil

    from auto_quant.algorithms.transforms.rotation.config import INPUT_SCALES_NAME

    output_path = Path(output_path)
    settings = _format_quant_config(format, quant_config, local_rotation)
    (output_path / "quant_config.json").write_text(settings, encoding="utf-8")
    scales, copy = _input_scale_path(getattr(quant_config, "rotation", None)), output_path / INPUT_SCALES_NAME
    if scales is None:
        copy.unlink(missing_ok=True)
    elif Path(scales).resolve() != copy.resolve():
        shutil.copyfile(scales, copy)


def _input_scale_path(rotation) -> str | None:
    """The file with the scales the exported weights were divided by, if they were."""
    mode = getattr(rotation, "mode", "quarot")
    if not getattr(rotation, "enabled", False) or str(getattr(mode, "value", mode)) != "online_hadamard":
        return None
    return getattr(rotation, "input_scale_path", None)


def _rotation_record(rotation, local_rotation=None) -> dict:
    """The rotation of the exported weights: an online transform that is not restored silently breaks the model."""
    from auto_quant.algorithms.transforms.rotation.local import STATE_FILE

    if local_rotation is not None:
        return {"enabled": True, "scheme": "local", "file": STATE_FILE, **local_rotation.describe()}
    if rotation is None or not getattr(rotation, "enabled", False):
        return {"enabled": False}
    mode = getattr(rotation, "mode", "quarot")
    mode = str(getattr(mode, "value", mode))
    return {
        "enabled": True,
        "mode": mode,
        **({"scheme": "global"} if mode == "quarot" else {}),
        "online_compensation": bool(getattr(rotation, "online_compensation", False)),
        "input_scales": _input_scale_path(rotation) is not None,
        "seed": int(getattr(rotation, "seed", 0)),
    }


def _format_quant_config(format: str, quant_config: QuantConfig, local_rotation=None) -> str:
    import json

    payload = {
        "format": format,
        "bits": quant_config.bits,
        "group_size": quant_config.group_size,
        "sym": quant_config.sym,
        "algorithm": quant_config.algorithm,
        "a_bits": int(getattr(quant_config, "a_bits", 16)),
        "a_asym": bool(getattr(quant_config, "a_asym", True)),
        "a_clip_ratio": float(getattr(quant_config, "a_clip_ratio", 0.9)),
        "a_groupsize": int(getattr(quant_config, "a_groupsize", -1)),
        "rotation": _rotation_record(getattr(quant_config, "rotation", None), local_rotation),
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
