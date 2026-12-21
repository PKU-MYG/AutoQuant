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
    rotated models must call ``wrap_online_hadamard_for_inference``.

    Qwen3.5 keeps its MTP head (rotation adapter flagged in the config) and,
    when exported from the text-only class, the composite source config and
    vision tensors (see :mod:`auto_quant.modeling.qwen35_mtp`).
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    from auto_quant.algorithms.quantization.act import unwrap_akv_quant
    from auto_quant.algorithms.transforms.rotation.transform import (
        unwrap_online_hadamard_for_export,
    )

    akv_removed = unwrap_akv_quant(model)
    n_unwrapped = unwrap_online_hadamard_for_export(model)
    if n_unwrapped or akv_removed["av_removed"] or akv_removed["k_removed"]:
        import logging

        logging.getLogger("auto_quant").info(
            "Unwrapped inference wrappers before export (online_hadamard=%d, act_v=%d, kv=%d).",
            n_unwrapped,
            akv_removed["av_removed"],
            akv_removed["k_removed"],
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

    (output_path / "quant_config.json").write_text(_format_quant_config(format, quant_config), encoding="utf-8")
    _maybe_save_spinquant_config(model, output_path)


def _format_quant_config(format: str, quant_config: QuantConfig) -> str:
    import json

    rot = getattr(quant_config, "rotation", None)
    payload = {
        "format": format,
        "bits": int(quant_config.bits),
        "group_size": int(quant_config.group_size),
        "sym": bool(quant_config.sym),
        "algorithm": str(getattr(quant_config.algorithm, "value", quant_config.algorithm)),
        "clip_scale_search": bool(getattr(quant_config, "clip_scale_search", True)),
        "clip_norm": float(getattr(quant_config, "clip_norm", 2.4)),
        "clip_grid": int(getattr(quant_config, "clip_grid", 50)),
        "clip_maxshrink": float(getattr(quant_config, "clip_maxshrink", 0.5)),
        "clip_search_impl": str(getattr(quant_config, "clip_search_impl", "auto")),
        "fit_dtype": str(getattr(quant_config, "fit_dtype", "native")),
        "a_bits": int(getattr(quant_config, "a_bits", 16)),
        "a_asym": bool(getattr(quant_config, "a_asym", True)),
        "a_clip_ratio": float(getattr(quant_config, "a_clip_ratio", 0.9)),
        "a_groupsize": int(getattr(quant_config, "a_groupsize", -1)),
        "k_bits": int(getattr(quant_config, "k_bits", 16)),
        "k_asym": bool(getattr(quant_config, "k_asym", False)),
        "k_clip_ratio": float(getattr(quant_config, "k_clip_ratio", 0.9)),
        "k_groupsize": int(getattr(quant_config, "k_groupsize", -1)),
        "v_bits": int(getattr(quant_config, "v_bits", 16)),
        "v_asym": bool(getattr(quant_config, "v_asym", False)),
        "v_clip_ratio": float(getattr(quant_config, "v_clip_ratio", 0.9)),
        "v_groupsize": int(getattr(quant_config, "v_groupsize", -1)),
        "rotate": bool(getattr(rot, "enabled", False)) if rot is not None else False,
        "rotation_mode": (
            str(getattr(getattr(rot, "mode", "quarot"), "value", getattr(rot, "mode", "quarot")))
            if rot is not None
            else "quarot"
        ),
        "online_compensation": (
            bool(getattr(rot, "online_compensation", False)) if rot is not None else False
        ),
        "online_hadamard_fp32": (
            bool(getattr(rot, "online_hadamard_fp32", True)) if rot is not None else True
        ),
        "tie_gating": bool(getattr(rot, "tie_gating", True)) if rot is not None else True,
        "rotation_seed": int(getattr(rot, "seed", 0)) if rot is not None else 0,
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
