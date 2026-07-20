"""Export / restore helpers for Meta-compatible SpinQuant rotation checkpoints."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

logger = logging.getLogger("auto_quant.spinquant")


def export_optimized_rotations(
    model: nn.Module,
    path: str | Path,
    *,
    head_dim: Optional[int] = None,
) -> Path:
    """Save Meta-compatible ``R.bin`` with ``R1`` and per-layer ``R2`` keys."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    R1 = getattr(model, "spinquant_R1", None)
    if R1 is None:
        raise RuntimeError("model has no spinquant_R1; run SpinQuant preprocess first")

    shared_r2 = getattr(model, "spinquant_R2_head", None)
    if shared_r2 is not None:
        shared_r2 = shared_r2.detach().cpu()
    if head_dim is None and shared_r2 is not None:
        head_dim = int(shared_r2.shape[0])

    layers = _iter_decoder_layers(model)
    payload: dict[str, torch.Tensor] = {
        "R1": R1.detach().cpu().to(torch.float32),
    }
    for idx, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        R2 = getattr(attn, "spinquant_R2", None)
        if R2 is None:
            R2 = shared_r2
        if R2 is None:
            if head_dim is None:
                raise RuntimeError("cannot export R2: no matrix and head_dim unknown")
            R2 = torch.eye(head_dim, dtype=torch.float32)
        payload[f"model.layers.{idx}.self_attn.R2"] = R2.detach().cpu().to(torch.float32)

    torch.save(payload, path)
    logger.info(
        "[SpinQuant] Wrote optimized rotations (%d keys) -> %s",
        len(payload),
        path,
    )
    return path


def restore_spinquant_hooks_for_inference(
    model: nn.Module,
    config: Any = None,
) -> int:
    """Re-register online R3/R4 hooks after load / for PPL eval.

    Works with standard ``nn.Linear`` fake-quant checkpoints (not only QuantLinear).
    """
    if config is None:
        config = getattr(model, "_spinquant_config", None)
    if config is None:
        return 0
    if not (getattr(config, "r3", False) or getattr(config, "r4", False)):
        return 0

    from auto_quant.algorithms.transforms.rotation.spinquant.inplace.apply import (
        register_spinquant_hooks,
    )
    from auto_quant.algorithms.transforms.rotation.spinquant.preprocessor import (
        remove_spinquant_hooks_from_model,
    )
    from auto_quant.algorithms.transforms.rotation.spinquant.rotation_utils import (
        get_model_arch_info,
    )

    remove_spinquant_hooks_from_model(model)
    info = get_model_arch_info(model)
    handles = register_spinquant_hooks(
        model,
        config,
        head_dim=int(info.get("head_dim") or 0),
        intermediate_size=int(info.get("intermediate_size") or 0),
        r4_rotation_size=int(
            getattr(config, "rotation_size", None) or info.get("intermediate_size") or 0
        ),
    )
    n = len(handles)
    logger.info("[SpinQuant] Restored %d online hook handle(s) for inference", n)
    return n


def _iter_decoder_layers(model: nn.Module):
    try:
        from auto_quant.modeling.analyzer import ModelAnalyzer

        return list(ModelAnalyzer(model).get_layers())
    except Exception:
        pass
    for attr_path in ("model.layers", "layers", "transformer.h", "model.decoder.layers"):
        obj = model
        ok = True
        for part in attr_path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and hasattr(obj, "__iter__"):
            return list(obj)
    return []
