"""Export / restore helpers for Meta-compatible SpinQuant rotation checkpoints."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import torch
import torch.nn as nn

from auto_quant.exceptions import AutoQuantConfigurationError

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


#: What has to be the same for two models to have the same online rotations.
_ONLINE_PARTS = ("r3", "r4", "random_r3", "random_r4", "rotation_size")


def restore_spinquant_hooks_for_inference(
    model: nn.Module,
    config: Any = None,
) -> int:
    """Register the online rotations (R3, R4) that a loaded checkpoint needs; returns the number of hooks.

    ``config``: the contents of its ``spinquant_config.json`` (``spinquant`` in the record of its rotation), or an object
    with these attributes. A model that SpinQuant rotated in this process has its hooks, also behind an export, and keeps
    them. Works with standard ``nn.Linear`` fake-quant checkpoints (not only QuantLinear).
    """
    from auto_quant.algorithms.quantization.key_cache import key_quantizers
    from auto_quant.algorithms.transforms.rotation.spinquant.inplace.apply import (
        register_spinquant_hooks,
    )
    from auto_quant.algorithms.transforms.rotation.spinquant.rotation_utils import (
        get_model_arch_info,
    )
    from auto_quant.modeling.analyzer import ModelAnalyzer

    present = getattr(model, "_spinquant_config", None)
    config = SimpleNamespace(**config) if isinstance(config, Mapping) else config or present
    if not hasattr(config, "r4"):
        raise AutoQuantConfigurationError(
            "Nothing says which rotations of SpinQuant these weights have: the spinquant_config.json of the checkpoint is "
            "missing or was changed. Behind R4 they compute something else without its hooks."
        )
    if present is not None:
        # One that is not mentioned is off: the fields of a RotationConfig do not include the random matrices.
        if any((getattr(config, key, None) or None) != (getattr(present, key, None) or None) for key in _ONLINE_PARTS):
            raise AutoQuantConfigurationError("This model has other online rotations of SpinQuant than those asked for.")
        return 0
    if getattr(config, "r1", True) and getattr(config, "online_r1_rotation", False):
        raise AutoQuantConfigurationError(
            "This checkpoint was made with rotation.spinquant_online_r1, whose hooks in front of the linears no loader "
            "restores: its weights cannot be used. Quantize the model again with R1 folded into the weights (the default)."
        )
    for part, matrix in (("r3", "spinquant_R3_head"), ("r4", "spinquant_R4_matrix")):
        if getattr(config, part, False) and getattr(config, f"random_{part}", False) and getattr(model, matrix, None) is None:
            raise AutoQuantConfigurationError(f"random_{part} of SpinQuant needs its matrix, {matrix}, on the model.")
    if getattr(config, "r3", False) and key_quantizers(model):
        raise AutoQuantConfigurationError("The rotations of SpinQuant have to be restored before the K cache is quantized.")
    model._spinquant_config = config  # for its next export
    if not (getattr(config, "r3", False) or config.r4):
        return 0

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
    analyzer = ModelAnalyzer(model)
    downs = sum(len(analyzer.get_down_projs(block)) for block in analyzer.get_layers()) if config.r4 else 0
    if (found := sum(not isinstance(handle, tuple) for handle in handles)) != downs:
        raise RuntimeError(
            f"Only {found} of {downs} down projections got the online rotation R4 of SpinQuant that is in their weights."
        )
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
