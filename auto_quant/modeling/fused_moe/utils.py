"""Small helpers for fused-MoE unfusing."""

from __future__ import annotations

import gc

import torch
import torch.nn as nn


def _update_parameter(module: nn.Module, name: str, data: torch.Tensor) -> None:
    old_param = getattr(module, name)
    setattr(module, name, nn.Parameter(data, requires_grad=old_param.requires_grad))


def unsupported_meta_device(model: nn.Module) -> bool:
    """True when parameters span meta and real devices (cannot slice weights)."""
    target_device = None
    for param in model.parameters():
        if target_device is None:
            target_device = param.device
        if param.device != target_device:
            if param.device.type == "meta" or target_device.type == "meta":
                return True
    if target_device is not None and target_device.type == "meta":
        return not hasattr(model, "path")
    return False


def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
