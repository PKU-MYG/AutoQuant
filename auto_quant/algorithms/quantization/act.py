"""Per-token activation fake-quant, matching GPTQ_plus ``ActQuantWrapper``.

Each forward refits a per-token scale (and zero, if asymmetric) and fake-quantizes
the linear input. ``a_bits >= 16`` is an identity. The online down-projection
Hadamard stays on :class:`OnlineHadamardLinear`; this wrapper only quantizes, and
when both are present the order is Hadamard then activation quant, the same order
as GPTQ_plus (rotate, then quantize, then the linear).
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
        self.register_buffer("scale", torch.zeros(1))
        self.register_buffer("zero", torch.zeros(1))
        self.bits = 16
        self.groupsize = -1
        self.sym = False
        self.clip_ratio = 1.0

    def free(self) -> None:
        self.zero = None
        self.scale = None

    def forward(self, x):
        x_dtype = x.dtype
        if self.bits >= 16:
            return x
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

    def find_params_per_token_groupwise(self, x) -> None:
        init_shape = x.shape
        reshaped_x = x.reshape(
            -1, x.shape[-2], x.shape[-1] // self.groupsize, self.groupsize
        )
        xmax = torch.amax(reshaped_x, dim=3, keepdim=True) * self.clip_ratio
        xmin = torch.amin(reshaped_x, dim=3, keepdim=True) * self.clip_ratio
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            tmp = xmax == 0
            self.scale = xmax / self.maxq
            self.scale[tmp] = 1
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin = xmin.clone()
            xmax = xmax.clone()
            xmin[tmp] = -1
            xmax[tmp] = 1
            self.scale = (xmax - xmin) / self.maxq
            self.zero = torch.round(-xmin / self.scale)
        self.scale = self.scale.repeat(1, 1, 1, self.groupsize).reshape(init_shape)
        self.zero = self.zero.repeat(1, 1, 1, self.groupsize).reshape(init_shape)

    def find_params(self, x) -> None:
        if self.bits >= 16:
            return
        dev = x.device
        self.maxq = self.maxq.to(dev)
        init_shape = x.shape
        if self.groupsize > 0:
            self.find_params_per_token_groupwise(x)
            return
        reshaped_x = x.reshape((-1, x.shape[-1]))
        tmp = torch.zeros(reshaped_x.shape[0], device=dev)
        xmin = torch.minimum(reshaped_x.min(1)[0], tmp) * self.clip_ratio
        xmax = torch.maximum(reshaped_x.max(1)[0], tmp) * self.clip_ratio
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            tmp = xmax == 0
            self.scale = (xmax / self.maxq).unsqueeze(1).repeat(1, reshaped_x.shape[-1])
            self.scale[tmp] = 1
            self.scale = self.scale.reshape(init_shape)
            self.zero = torch.zeros_like(self.scale)
            return
        tmp = (xmin == 0) & (xmax == 0)
        xmin = xmin.clone()
        xmax = xmax.clone()
        xmin[tmp] = -1
        xmax[tmp] = 1
        self.scale = (xmax - xmin) / self.maxq
        self.zero = torch.round(-xmin / self.scale)
        self.scale = (
            self.scale.unsqueeze(1).repeat(1, reshaped_x.shape[-1]).reshape(init_shape)
        )
        self.zero = (
            self.zero.unsqueeze(1).repeat(1, reshaped_x.shape[-1]).reshape(init_shape)
        )


class ActQuantWrapper(nn.Module):
    """``y = Linear(AQ(x))``, with optional output AQ (used for ``v_proj``)."""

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
    """Walk ``.module`` to the innermost weight owner (the ``nn.Linear``)."""
    cur = mod
    seen: set[int] = set()
    while id(cur) not in seen:
        seen.add(id(cur))
        inner = getattr(cur, "module", None)
        if not isinstance(inner, nn.Module):
            break
        cur = inner
    return cur


def wrap_block_actquant(block: nn.Module) -> int:
    """Wrap each block Linear once. Online Hadamard stays outside the quantizer."""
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
    """Restore the inner Linear. Leave ``OnlineHadamardLinear`` in place."""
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
    v_bits: int = 16,
    v_asym: bool = False,
    v_clip_ratio: float = 1.0,
    v_groupsize: int = -1,
) -> int:
    """Match GPTQ_plus ``configure_actquant_from_args`` for one decoder block."""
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
        if "v_proj" in name and int(v_bits) < 16:
            module.out_quantizer.configure(
                bits=int(v_bits),
                groupsize=v_groupsize,
                sym=not v_asym,
                clip_ratio=v_clip_ratio,
            )
        n += 1
    return n


def disable_act_quant(module: nn.Module) -> dict:
    """Turn activation quant off (the FP calibration pass) and return the bits."""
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
    """Restore ActQuant after loading a plain HF checkpoint.

    Call this after the online Hadamard wrappers, so down_proj is Hadamard then AQ.
    """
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
            a_groupsize=int(
                getattr(aq_cfg, "a_groupsize", getattr(aq_cfg, "a_group_size", -1))
            ),
            v_bits=int(getattr(aq_cfg, "v_bits", 16)),
            v_asym=bool(getattr(aq_cfg, "v_asym", False)),
            v_clip_ratio=float(getattr(aq_cfg, "v_clip_ratio", 1.0)),
            v_groupsize=int(getattr(aq_cfg, "v_groupsize", -1)),
        )
    return n
