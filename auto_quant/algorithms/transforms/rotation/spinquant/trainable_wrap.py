"""Differentiable R1 wrappers used while training SpinQuant rotations.

During Cayley training, R1 must sit in the forward graph. We temporarily replace
target linears with :class:`TrainableR1Linear` so::

    y = (x @ R) @ (W0 @ R).T + b

After training, :func:`fuse_trainable_r1_wrappers` writes ``W0 @ R`` into the
original ``nn.Linear`` and restores the module tree for offline inference /
layer-wise PTQ.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("auto_quant.spinquant")


class TrainableR1Linear(nn.Module):
    """Linear with shared trainable R1: ``y = linear(x @ R; W0 @ R)``."""

    def __init__(self, linear: nn.Linear, R: nn.Parameter) -> None:
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"expected nn.Linear, got {type(linear)}")
        self.linear = linear
        # Hold shared R without re-registering it (already on model.spinquant_R1).
        object.__setattr__(self, "R", R)
        # Keep FP32 master copy of the unrotated weight for W_eff = W0 @ R.
        self.register_buffer("W0", linear.weight.detach().to(torch.float32).clone())
        if linear.bias is not None:
            self.register_buffer("b0", linear.bias.detach().clone())
        else:
            self.b0 = None

    @property
    def weight(self):
        return self.linear.weight

    @property
    def bias(self):
        return self.linear.bias

    @property
    def in_features(self):
        return self.linear.in_features

    @property
    def out_features(self):
        return self.linear.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        R = self.R.to(device=x.device, dtype=x.dtype)
        W0 = self.W0.to(device=x.device, dtype=x.dtype)
        bias = None if self.b0 is None else self.b0.to(device=x.device, dtype=x.dtype)
        return F.linear(x @ R, W0 @ R, bias)

    def fuse_into_linear(self) -> nn.Linear:
        """Write ``W0 @ R`` into ``self.linear`` and return it."""
        with torch.no_grad():
            R = self.R.detach().to(dtype=torch.float32, device=self.W0.device)
            W = (self.W0 @ R).to(dtype=self.linear.weight.dtype)
            self.linear.weight.data.copy_(W)
            if self.linear.bias is not None and self.b0 is not None:
                self.linear.bias.data.copy_(self.b0.to(self.linear.bias.dtype))
        return self.linear


def _iter_r1_targets(model: nn.Module):
    """Yield ``(parent, attr_name, linear)`` for online-R1 target projections.

    Dense: q/k/v + gate/up.  MoE: same plus Linear routers, every expert's
    gate/up (or Mixtral ``w1``/``w3``), and shared-expert inputs.  Bare
    Parameter routers are fused offline after training (not wrapped).
    """
    from auto_quant.modeling.analyzer import ModelAnalyzer

    analyzer = ModelAnalyzer(model)
    targets: list[nn.Linear] = []
    for block in analyzer.get_layers():
        targets.extend(analyzer.get_attn_readers(block))
        targets.extend(analyzer._mlp_input_linears(block))

    id_to_name = {id(mod): name for name, mod in model.named_modules()}
    for linear in targets:
        if not isinstance(linear, nn.Linear):
            continue
        full_name = id_to_name.get(id(linear))
        if not full_name:
            continue
        if "." in full_name:
            parent_path, attr = full_name.rsplit(".", 1)
            parent = model.get_submodule(parent_path)
        else:
            parent, attr = model, full_name
        yield parent, attr, linear


def install_trainable_r1_wrappers(model: nn.Module, R1: nn.Parameter) -> int:
    """Replace R1 target linears with :class:`TrainableR1Linear`. Returns count."""
    n = 0
    for parent, attr, linear in list(_iter_r1_targets(model)):
        if isinstance(linear, TrainableR1Linear):
            continue
        setattr(parent, attr, TrainableR1Linear(linear, R1))
        n += 1
    logger.info("[SpinQuant] Installed %d TrainableR1Linear wrappers for training.", n)
    return n


def fuse_trainable_r1_wrappers(model: nn.Module) -> int:
    """Fuse wrappers back to ``nn.Linear`` with ``W <- W0 @ R``. Returns count."""
    n = 0
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, TrainableR1Linear):
                setattr(module, name, child.fuse_into_linear())
                n += 1
    logger.info("[SpinQuant] Fused %d TrainableR1Linear wrappers into nn.Linear.", n)
    return n
