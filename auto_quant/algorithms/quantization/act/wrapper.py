"""Per-token activation fake-quant, ported from ReQuant / QuaRot.

Runtime order with QuaRot online Hadamard (composition in the driver)::

    OnlineHadamardLinear(ActQuantWrapper(nn.Linear))
    → hadamard → act QDQ → linear
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch
import torch.nn as nn

from auto_quant.kernels.quant_primitives import (
    AsymSTEQuantize,
    STEQuantize,
    asym_quant,
    get_minq_maxq,
    sym_quant,
)

logger = logging.getLogger("auto_quant")

__all__ = [
    "ActQuantizer",
    "ActQuantWrapper",
    "add_actquant",
    "configure_actquant",
    "disable_act_quant",
    "enable_act_quant",
    "find_act_wrappers",
    "unwrap_actquant_for_export",
]


class ActQuantizer(nn.Module):
    """Per-token (optional group-wise) activation quantizer."""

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
        if self.bits == 16:
            return x
        if self.sym:
            return STEQuantize.apply(x, self.scale, self.maxq).to(x_dtype)
        return AsymSTEQuantize.apply(x, self.scale, self.zero, self.maxq).to(x_dtype)

    def quantize(self, x):
        if self.sym:
            return sym_quant(x, self.scale, self.maxq)
        return asym_quant(x, self.scale, self.zero, self.maxq)

    def configure(
        self,
        bits: int,
        groupsize: int = -1,
        sym: bool = False,
        clip_ratio: float = 1.0,
    ) -> None:
        _, self.maxq = get_minq_maxq(bits, sym)
        self.bits = bits
        self.groupsize = groupsize
        self.sym = sym
        self.clip_ratio = clip_ratio
        if not (0.0 < self.clip_ratio <= 1.0):
            raise ValueError("clip_ratio must be in (0, 1]")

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
            xmin[tmp] = -1
            xmax[tmp] = +1
            self.scale = (xmax - xmin) / self.maxq
            self.zero = torch.round(-xmin / self.scale)
        self.scale = self.scale.repeat(1, 1, 1, self.groupsize).reshape(init_shape)
        self.zero = self.zero.repeat(1, 1, 1, self.groupsize).reshape(init_shape)

    def find_params(self, x) -> None:
        if self.bits == 16:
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
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = +1
            self.scale = (xmax - xmin) / self.maxq
            self.zero = torch.round(-xmin / self.scale)
            self.scale = (
                self.scale.unsqueeze(1)
                .repeat(1, reshaped_x.shape[-1])
                .reshape(init_shape)
            )
            self.zero = (
                self.zero.unsqueeze(1)
                .repeat(1, reshaped_x.shape[-1])
                .reshape(init_shape)
            )


class ActQuantWrapper(nn.Module):
    """Wrap a Linear (or nested module) with dynamic input/output act quant."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module
        # Alias Parameter refs so GPTQ/RTN can write ``wrapper.weight.data``.
        self.weight = module.weight
        self.bias = module.bias
        self.quantizer = ActQuantizer()
        self.out_quantizer = ActQuantizer()

    @property
    def in_features(self):
        return getattr(self.module, "in_features", None)

    @property
    def out_features(self):
        return getattr(self.module, "out_features", None)

    def extra_repr(self) -> str:
        s = f"Input Quantizer Bits: {self.quantizer.bits}"
        if self.quantizer.bits < 16:
            s += (
                " (Asymmetric Per-Token)"
                if not self.quantizer.sym
                else " (Symmetric Per-Token)"
            )
        s += f"\nOutput Quantizer Bits: {self.out_quantizer.bits}"
        if self.out_quantizer.bits < 16:
            s += (
                " (Asymmetric Per-Token)"
                if not self.out_quantizer.sym
                else " (Symmetric Per-Token)"
            )
        return s

    def forward(self, x, *args, **kwargs):
        x_dtype = x.dtype
        if self.quantizer.bits < 16:
            self.quantizer.find_params(x)
            x = self.quantizer(x).to(x_dtype)
            self.quantizer.free()
        x = self.module(x, *args, **kwargs).to(x_dtype)
        if self.out_quantizer.bits < 16:
            self.out_quantizer.find_params(x)
            x = self.out_quantizer(x).to(x_dtype)
            self.out_quantizer.free()
        return x


def _is_online_hadamard(module: nn.Module) -> bool:
    cls = type(module)
    return cls.__name__ == "OnlineHadamardLinear" and hasattr(module, "module")


def add_actquant(root: nn.Module) -> int:
    """Insert :class:`ActQuantWrapper` around every ``nn.Linear`` under ``root``.

    When a Linear is already inside :class:`OnlineHadamardLinear`, the ActQuant
    wrapper is nested **inside** so the forward order stays
    ``had → act QDQ → linear``.
    """
    count = 0
    for parent in list(root.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, ActQuantWrapper):
                continue
            if _is_online_hadamard(child):
                inner = child.module
                if isinstance(inner, ActQuantWrapper):
                    continue
                if isinstance(inner, nn.Linear):
                    child.module = ActQuantWrapper(inner)
                    # Keep OnlineHadamardLinear.weight/bias properties working
                    # via its ``module`` attribute (ActQuantWrapper).
                    count += 1
                continue
            if isinstance(child, nn.Linear):
                setattr(parent, child_name, ActQuantWrapper(child))
                count += 1
    return count


def find_act_wrappers(
    module: nn.Module,
    *,
    name: str = "",
) -> dict[str, ActQuantWrapper]:
    """Return ``{dotted_name: ActQuantWrapper}`` under ``module``."""
    if isinstance(module, ActQuantWrapper):
        return {name: module} if name else {"": module}
    out: dict[str, ActQuantWrapper] = {}
    for child_name, child in module.named_children():
        child_path = f"{name}.{child_name}" if name else child_name
        out.update(find_act_wrappers(child, name=child_path))
    return out


def configure_actquant(
    model: nn.Module,
    *,
    a_bits: int = 16,
    a_asym: bool = False,
    a_clip_ratio: float = 1.0,
    a_groupsize: int = -1,
) -> int:
    """Configure input act quantizers on all :class:`ActQuantWrapper`s.

    ``a_bits >= 16`` leaves wrappers installed but inactive (no-op forward).
    ``lm_head`` input quant is forced off.
    """
    if a_bits >= 16:
        return 0
    wrappers = find_act_wrappers(model)
    for name, wrap in wrappers.items():
        layer_bits = 16 if "lm_head" in name else a_bits
        wrap.quantizer.configure(
            bits=layer_bits,
            groupsize=a_groupsize,
            sym=not a_asym,
            clip_ratio=a_clip_ratio,
        )
    logger.info(
        "Configured ActQuantWrapper: a_bits=%s a_asym=%s a_clip_ratio=%s (n=%d)",
        a_bits,
        a_asym,
        a_clip_ratio,
        len(wrappers),
    )
    return len(wrappers)


def configure_actquant_from_config(model: nn.Module, config: Any) -> int:
    """Read ``a_*`` fields from a :class:`~auto_quant.config.QuantConfig`."""
    return configure_actquant(
        model,
        a_bits=int(getattr(config, "a_bits", 16)),
        a_asym=bool(getattr(config, "a_asym", False)),
        a_clip_ratio=float(getattr(config, "a_clip_ratio", 1.0)),
        a_groupsize=int(getattr(config, "a_groupsize", -1)),
    )


def disable_act_quant(module: nn.Module) -> dict[str, int]:
    """Temporarily force act bits to 16 (e.g. FP input capture for GPTAQ)."""
    bits_config: dict[str, int] = {}
    for name, m in module.named_modules():
        if isinstance(m, ActQuantWrapper):
            bits_config[name] = m.quantizer.bits
            m.quantizer.bits = 16
            if m.out_quantizer.bits != 16:
                bits_config[name + "out"] = m.out_quantizer.bits
                m.out_quantizer.bits = 16
    return bits_config


def enable_act_quant(module: nn.Module, bits_config: dict[str, int]) -> None:
    """Restore bits saved by :func:`disable_act_quant`."""
    for name, m in module.named_modules():
        if isinstance(m, ActQuantWrapper):
            if name in bits_config:
                m.quantizer.bits = bits_config[name]
            out_key = name + "out"
            if out_key in bits_config:
                m.out_quantizer.bits = bits_config[out_key]


def unwrap_actquant_for_export(model: nn.Module) -> int:
    """Replace :class:`ActQuantWrapper` with the inner module (for HF save)."""
    count = 0
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, ActQuantWrapper):
                setattr(module, name, child.module)
                count += 1
    return count


def needs_act_quant(config: Any) -> bool:
    return int(getattr(config, "a_bits", 16)) < 16


def install_actquant_for_config(
    root: nn.Module,
    config: Any,
    *,
    configure_now: Optional[bool] = None,
) -> int:
    """Add wrappers when ``a_bits < 16``; configure per ``enable_aq_calibration``.

    ``configure_now`` overrides the config flag when not ``None``.
    """
    if not needs_act_quant(config):
        return 0
    n = add_actquant(root)
    do_cfg = (
        bool(getattr(config, "enable_aq_calibration", True))
        if configure_now is None
        else configure_now
    )
    if do_cfg:
        configure_actquant_from_config(root, config)
    return n


def wrap_actquant_for_inference(model: nn.Module, config: Any) -> int:
    """Install + configure act quant for eval after loading a plain HF checkpoint."""
    if not needs_act_quant(config):
        return 0
    n = add_actquant(model)
    configure_actquant_from_config(model, config)
    return n
