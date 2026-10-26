"""Per-token activation fake-quant, aligned with ReQuant ``ActQuantWrapper``.

Wrap innermost ``nn.Linear`` so a layer can:

* disable AQ → Linear sees ``X`` (cached as ``X_fp``)
* enable AQ → Linear sees ``fakequant(X)`` (``X_q``)

``dXXT = (X_fp - X_q) X_qᵀ``. At ``a_bits < 16`` this is the same-residual
act-quant term. At ``a_bits >= 16`` AQ is identity and ``dXXT`` is the
two-stream residual (``fp_inps`` vs ``inps``), matching the ReQuant repo.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

from auto_quant.kernels.quant_primitives import (
    AsymSTEQuantize,
    STEQuantize,
    get_minq_maxq,
)

logger = logging.getLogger("auto_quant")


class ActQuantizer(nn.Module):
    """Per-token activation quantizer (symmetric or asymmetric)."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("maxq", torch.tensor(0))
        self.bits = 16
        self.groupsize = -1
        self.sym = False
        self.clip_ratio = 1.0
        self.scale = None
        self.zero = None

    def free(self) -> None:
        self.zero = None
        self.scale = None

    def forward(self, x):
        if self.bits >= 16:
            return x
        x_dtype = x.dtype
        if self.sym:
            return STEQuantize.apply(x, self.scale, self.maxq).to(x_dtype)
        return AsymSTEQuantize.apply(x, self.scale, self.zero, self.maxq).to(x_dtype)

    def configure(
        self,
        bits: int,
        groupsize: int = -1,
        sym: bool = False,
        clip_ratio: float = 1.0,
    ) -> None:
        _, self.maxq = get_minq_maxq(bits, sym)
        self.bits = int(bits)
        self.groupsize = int(groupsize)
        self.sym = bool(sym)
        self.clip_ratio = float(clip_ratio)
        if not (0.0 < self.clip_ratio <= 1.0):
            raise ValueError(f"clip_ratio must be in (0, 1]; got {self.clip_ratio}")

    def find_params(self, x) -> None:
        if self.bits >= 16:
            return
        dev = x.device
        self.maxq = self.maxq.to(dev)
        init_shape = x.shape
        flat = x.reshape(-1, x.shape[-1])
        tmp = torch.zeros(flat.shape[0], device=dev)
        xmin = torch.minimum(flat.min(1)[0], tmp) * self.clip_ratio
        xmax = torch.maximum(flat.max(1)[0], tmp) * self.clip_ratio
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            scale = (xmax / self.maxq).unsqueeze(1).repeat(1, flat.shape[-1])
            scale[xmax == 0] = 1
            self.scale = scale.reshape(init_shape)
            self.zero = torch.zeros_like(self.scale)
            return
        empty = (xmin == 0) & (xmax == 0)
        xmin = xmin.clone()
        xmax = xmax.clone()
        xmin[empty] = -1
        xmax[empty] = 1
        scale = (xmax - xmin) / self.maxq
        zero = torch.round(-xmin / scale)
        self.scale = scale.unsqueeze(1).repeat(1, flat.shape[-1]).reshape(init_shape)
        self.zero = zero.unsqueeze(1).repeat(1, flat.shape[-1]).reshape(init_shape)


class ActQuantWrapper(nn.Module):
    """``y = Linear(AQ(x))`` with optional output AQ (unused unless v_bits < 16)."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module
        self.quantizer = ActQuantizer()
        self.out_quantizer = ActQuantizer()

    @property
    def weight(self):
        return self.module.weight

    @property
    def bias(self):
        return getattr(self.module, "bias", None)

    def forward(self, x):
        x_dtype = x.dtype
        if self.quantizer.bits < 16:
            self.quantizer.find_params(x)
            x = self.quantizer(x).to(x_dtype)
            self.quantizer.free()
        y = self.module(x)
        if self.out_quantizer.bits < 16:
            self.out_quantizer.find_params(y)
            y = self.out_quantizer(y).to(y.dtype)
            self.out_quantizer.free()
        return y


def unwrap_weight_module(mod: nn.Module) -> nn.Module:
    """Walk ``.module`` to the innermost Linear / weight owner."""
    cur = mod
    while hasattr(cur, "module") and isinstance(cur.module, nn.Module):
        cur = cur.module
    return cur


def wrap_block_actquant(block: nn.Module) -> int:
    """Wrap each block Linear (and OnlineHadamard inner Linear) once."""
    from auto_quant.algorithms.transforms.rotation.online_hadamard import (
        OnlineHadamardLinear,
    )

    n = 0
    for name, module in list(block.named_modules()):
        if name.endswith(".module"):
            continue
        if isinstance(module, ActQuantWrapper):
            continue
        if isinstance(module, OnlineHadamardLinear):
            inner = module.module
            if isinstance(inner, nn.Linear):
                module.module = ActQuantWrapper(inner)
                n += 1
        elif isinstance(module, nn.Linear):
            parent, _, leaf = name.rpartition(".")
            owner = block
            if parent:
                for part in parent.split("."):
                    owner = getattr(owner, part)
            setattr(owner, leaf, ActQuantWrapper(module))
            n += 1
    return n


def unwrap_block_actquant(block: nn.Module) -> int:
    """Restore inner Linear from ``ActQuantWrapper`` (keep OnlineHadamard)."""
    from auto_quant.algorithms.transforms.rotation.online_hadamard import (
        OnlineHadamardLinear,
    )

    n = 0
    for name, module in list(block.named_modules()):
        if isinstance(module, OnlineHadamardLinear) and isinstance(
            module.module, ActQuantWrapper
        ):
            module.module = module.module.module
            n += 1
        elif isinstance(module, ActQuantWrapper):
            parent, _, leaf = name.rpartition(".")
            owner = block
            if parent:
                for part in parent.split("."):
                    owner = getattr(owner, part)
            setattr(owner, leaf, module.module)
            n += 1
    return n


def configure_block_actquant(
    block: nn.Module,
    *,
    a_bits: int,
    a_asym: bool = True,
    a_clip_ratio: float = 0.9,
    a_groupsize: int = -1,
) -> int:
    n = 0
    for name, module in block.named_modules():
        if not isinstance(module, ActQuantWrapper):
            continue
        bits = 16 if "lm_head" in name else int(a_bits)
        module.quantizer.configure(
            bits=bits,
            groupsize=a_groupsize,
            sym=not a_asym,
            clip_ratio=a_clip_ratio,
        )
        n += 1
    return n


def disable_act_quant(module: nn.Module) -> dict:
    bits_config = {}
    for name, m in module.named_modules():
        if isinstance(m, ActQuantWrapper):
            bits_config[name] = m.quantizer.bits
            m.quantizer.bits = 16
            if m.out_quantizer.bits != 16:
                bits_config[name + "out"] = m.out_quantizer.bits
                m.out_quantizer.bits = 16
    return bits_config


def enable_act_quant(module: nn.Module, bits_config: dict) -> None:
    for name, m in module.named_modules():
        if isinstance(m, ActQuantWrapper):
            m.quantizer.bits = bits_config[name]
            if name + "out" in bits_config:
                m.out_quantizer.bits = bits_config[name + "out"]


def wrap_actquant_for_inference(model: nn.Module, aq_cfg) -> int:
    """Restore ActQuant wrappers after loading a plain HF checkpoint."""
    from auto_quant.modeling.analyzer import ModelAnalyzer

    analyzer = ModelAnalyzer(model)
    n = 0
    for layer in analyzer.get_layers():
        n += wrap_block_actquant(layer)
        configure_block_actquant(
            layer,
            a_bits=int(getattr(aq_cfg, "a_bits", 16)),
            a_asym=bool(getattr(aq_cfg, "a_asym", True)),
            a_clip_ratio=float(getattr(aq_cfg, "a_clip_ratio", 0.9)),
            a_groupsize=int(getattr(aq_cfg, "a_groupsize", -1)),
        )
    return n
