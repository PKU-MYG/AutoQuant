"""Per-token activation and V-cache fake-quant, aligned with QuaRot / REAL-Q.

The range is dynamic: one ``(scale, zero)`` per token (``groupsize = -1``),
or one per token and group of ``groupsize`` consecutive features
(:meth:`ActQuantizer.find_params`). Calibration and evaluation use the same
quantizer, so both see the same grouping.

Wrap innermost ``nn.Linear`` (inside ``OnlineHadamardLinear`` when R4 is
enabled) so:
  * runtime forward applies ``x -> online_hadamard(x) -> A_quant(x) -> Linear -> V_quant(y)``;
  * during ReQuant calibration a block can run with AQ disabled on the FP stream
    and enabled on the quantized stream.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn

from auto_quant.kernels.quant_primitives import (
    AsymSTEQuantize,
    STEQuantize,
    get_minq_maxq,
)

logger = logging.getLogger("auto_quant")


class ActQuantizer(nn.Module):
    """Dynamic activation quantizer (symmetric or asymmetric).

    ``groupsize = -1``: one range per token, over all its features.
    ``groupsize = g > 0``: the features of a token are split into consecutive
    groups ``[0, g), [g, 2g), ...`` and each group gets its own range; when the
    width is not a multiple of ``g`` the last group holds the remaining
    ``width % g`` features. ``g >= width`` is one group, i.e. per token. A
    range always contains 0, as in the per-token case; an all-zero group
    quantizes to zero.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("maxq", torch.tensor(0), persistent=False)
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
        check_act_quant_settings(
            a_clip_ratio=self.clip_ratio,
            a_bits=self.bits,
            a_groupsize=self.groupsize,
        )

    def find_params(self, x) -> None:
        if self.bits >= 16:
            return
        dev = x.device
        self.maxq = self.maxq.to(dev)
        init_shape = x.shape
        width = x.shape[-1]
        flat = x.reshape(-1, width)
        group = int(self.groupsize)
        if 0 < group < width:
            self._find_group_params(flat, group, init_shape)
            return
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

    def _find_group_params(self, flat: torch.Tensor, group: int, init_shape) -> None:
        """Ranges per token and feature group; the per-token rule applied to each group.

        The width is padded with zeros to a multiple of ``group``: a range
        always includes 0, so the padding never changes the min / max of the
        (shorter) last group.
        """
        rows, width = flat.shape
        pad = (-width) % group
        if pad:
            flat = torch.cat([flat, flat.new_zeros(rows, pad)], dim=1)
        grouped = flat.reshape(rows, -1, group)
        zeros = torch.zeros((), device=flat.device, dtype=flat.dtype)
        xmin = torch.minimum(grouped.amin(-1), zeros) * self.clip_ratio
        xmax = torch.maximum(grouped.amax(-1), zeros) * self.clip_ratio

        def per_feature(value: torch.Tensor) -> torch.Tensor:
            return value.repeat_interleave(group, dim=1)[:, :width].reshape(init_shape)

        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            scale = xmax / self.maxq
            scale[xmax == 0] = 1
            self.scale = per_feature(scale)
            self.zero = torch.zeros_like(self.scale)
            return
        empty = (xmin == 0) & (xmax == 0)
        xmin = xmin.clone()
        xmax = xmax.clone()
        xmin[empty] = -1
        xmax[empty] = 1
        scale = (xmax - xmin) / self.maxq
        zero = torch.round(-xmin / scale)
        self.scale = per_feature(scale)
        self.zero = per_feature(zero)


class ActQuantWrapper(nn.Module):
    """``y = VQ(Linear(AQ(x)))`` with optional output AQ (e.g. ``v_proj`` when ``v_bits < 16``)."""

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
            y_dtype = y.dtype
            self.out_quantizer.find_params(y)
            y = self.out_quantizer(y).to(y_dtype)
            self.out_quantizer.free()
        return y


def unwrap_weight_module(mod: nn.Module) -> nn.Module:
    """Walk ``.module`` to the innermost Linear / weight owner."""
    cur = mod
    while hasattr(cur, "module") and isinstance(cur.module, nn.Module):
        cur = cur.module
    return cur


def check_act_quant_settings(
    *,
    a_clip_ratio: float,
    a_bits: int | None = None,
    a_groupsize: int | None = None,
) -> None:
    """Raise ``ValueError`` for activation-quant settings no quantizer accepts.

    Called before a block is wrapped, so a bad setting fails while the model
    is still untouched (``ActQuantizer.configure`` applies the same check).
    """
    if not (0.0 < float(a_clip_ratio) <= 1.0):
        raise ValueError(f"clip_ratio must be in (0, 1]; got {float(a_clip_ratio)}")
    if a_bits is not None and int(a_bits) < 1:
        raise ValueError(f"a_bits must be at least 1; got {a_bits}")
    if a_groupsize is not None and (int(a_groupsize) == 0 or int(a_groupsize) < -1):
        raise ValueError(
            f"a_groupsize must be -1 (one range per token) or a positive feature-group size; got {a_groupsize}"
        )


def _is_v_proj_name(name: str) -> bool:
    clean = name[:-len(".module")] if name.endswith(".module") else name
    leaf = clean.rsplit(".", 1)[-1]
    return leaf == "v_proj"


def wrap_block_actquant(block: nn.Module) -> int:
    """Wrap each block Linear (and OnlineHadamard inner Linear) once.

    Preserves ``OnlineHadamardLinear(ActQuantWrapper(Linear))`` so online
    Hadamard rotation (R4) runs *before* input activation quantization.
    """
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
    seen: set[int] = set()
    for name, module in list(block.named_modules()):
        if isinstance(module, OnlineHadamardLinear) and isinstance(
            module.module, ActQuantWrapper
        ):
            seen.add(id(module.module))
            module.module = module.module.module
            n += 1
        elif isinstance(module, ActQuantWrapper) and id(module) not in seen:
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
    v_clip_ratio: float = 0.9,
    v_groupsize: int = -1,
) -> int:
    """Configure input (A) and ``v_proj`` output (V) quantizers on wrapped linears.

    Every site (including 16-bit no-ops) is reconfigured explicitly so repeated
    calls are idempotent and cannot retain stale low-bit state.
    """
    n = 0
    for name, module in block.named_modules():
        if not isinstance(module, ActQuantWrapper):
            continue
        in_bits = 16 if "lm_head" in name else int(a_bits)
        module.quantizer.configure(
            bits=in_bits,
            groupsize=a_groupsize,
            sym=not a_asym,
            clip_ratio=a_clip_ratio,
        )
        out_bits = int(v_bits) if _is_v_proj_name(name) else 16
        if out_bits < 16 or module.out_quantizer.bits < 16:
            module.out_quantizer.configure(
                bits=out_bits,
                groupsize=v_groupsize,
                sym=not v_asym,
                clip_ratio=v_clip_ratio,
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
    """Restore ActQuant (and V-output) wrappers after loading a plain HF checkpoint."""
    from auto_quant.modeling.analyzer import ModelAnalyzer

    a_bits = int(getattr(aq_cfg, "a_bits", 16))
    a_asym = bool(getattr(aq_cfg, "a_asym", True))
    a_clip_ratio = float(getattr(aq_cfg, "a_clip_ratio", 0.9))
    a_groupsize = int(getattr(aq_cfg, "a_groupsize", -1))
    v_bits = int(getattr(aq_cfg, "v_bits", 16))
    v_asym = bool(getattr(aq_cfg, "v_asym", False))
    v_clip_ratio = float(getattr(aq_cfg, "v_clip_ratio", 0.9))
    v_groupsize = int(getattr(aq_cfg, "v_groupsize", -1))

    check_act_quant_settings(
        a_clip_ratio=a_clip_ratio, a_bits=a_bits, a_groupsize=a_groupsize
    )
    check_act_quant_settings(
        a_clip_ratio=v_clip_ratio, a_bits=v_bits, a_groupsize=v_groupsize
    )

    analyzer = ModelAnalyzer(model)
    n = 0
    for layer in analyzer.get_layers():
        if a_bits < 16 or v_bits < 16:
            wrap_block_actquant(layer)
            n += configure_block_actquant(
                layer,
                a_bits=a_bits,
                a_asym=a_asym,
                a_clip_ratio=a_clip_ratio,
                a_groupsize=a_groupsize,
                v_bits=v_bits,
                v_asym=v_asym,
                v_clip_ratio=v_clip_ratio,
                v_groupsize=v_groupsize,
            )
        else:
            unwrap_block_actquant(layer)
    return n


def describe_akv_settings(cfg: Any) -> dict[str, Any]:
    """Return a JSON-serializable summary of effective A/K/V settings."""
    return {
        "a_bits": int(getattr(cfg, "a_bits", 16)),
        "a_asym": bool(getattr(cfg, "a_asym", True)),
        "a_clip_ratio": float(getattr(cfg, "a_clip_ratio", 0.9)),
        "a_groupsize": int(getattr(cfg, "a_groupsize", -1)),
        "k_bits": int(getattr(cfg, "k_bits", 16)),
        "k_asym": bool(getattr(cfg, "k_asym", False)),
        "k_clip_ratio": float(getattr(cfg, "k_clip_ratio", 0.9)),
        "k_groupsize": int(getattr(cfg, "k_groupsize", -1)),
        "v_bits": int(getattr(cfg, "v_bits", 16)),
        "v_asym": bool(getattr(cfg, "v_asym", False)),
        "v_clip_ratio": float(getattr(cfg, "v_clip_ratio", 0.9)),
        "v_groupsize": int(getattr(cfg, "v_groupsize", -1)),
    }


def restore_akv_quant_for_inference(model: nn.Module, akv_cfg: Any) -> dict[str, int]:
    """Install/reconfigure A (input), V (v_proj output), and K (post-RoPE) wrappers.

    Idempotent: re-calling updates existing wrappers without double-wrapping and
    unwraps disabled sites (``bits >= 16``). Always leaves ``OnlineHadamardLinear``
    outside ``ActQuantWrapper`` so R4 precedes A4.
    """
    from auto_quant.algorithms.quantization.kv import (
        check_kv_quant_settings,
        wrap_kv_quant_for_inference,
    )
    from auto_quant.modeling.analyzer import ModelAnalyzer

    settings = describe_akv_settings(akv_cfg)
    check_act_quant_settings(
        a_clip_ratio=settings["a_clip_ratio"],
        a_bits=settings["a_bits"],
        a_groupsize=settings["a_groupsize"],
    )
    check_kv_quant_settings(
        k_bits=settings["k_bits"],
        k_clip_ratio=settings["k_clip_ratio"],
        k_groupsize=settings["k_groupsize"],
        v_bits=settings["v_bits"],
        v_clip_ratio=settings["v_clip_ratio"],
        v_groupsize=settings["v_groupsize"],
    )

    analyzer = ModelAnalyzer(model)
    a_active = 0
    v_active = 0
    for layer in analyzer.get_layers():
        if settings["a_bits"] < 16 or settings["v_bits"] < 16:
            wrap_block_actquant(layer)
            configure_block_actquant(
                layer,
                a_bits=settings["a_bits"],
                a_asym=settings["a_asym"],
                a_clip_ratio=settings["a_clip_ratio"],
                a_groupsize=settings["a_groupsize"],
                v_bits=settings["v_bits"],
                v_asym=settings["v_asym"],
                v_clip_ratio=settings["v_clip_ratio"],
                v_groupsize=settings["v_groupsize"],
            )
            for mod in layer.modules():
                if isinstance(mod, ActQuantWrapper):
                    if mod.quantizer.bits < 16:
                        a_active += 1
                    if mod.out_quantizer.bits < 16:
                        v_active += 1
        else:
            unwrap_block_actquant(layer)

    k_active = wrap_kv_quant_for_inference(model, akv_cfg)
    return {
        "a_sites": a_active,
        "v_sites": v_active,
        "k_sites": k_active,
    }


def unwrap_akv_quant(model: nn.Module) -> dict[str, int]:
    """Remove all A/V ``ActQuantWrapper`` and K ``QKRotationWrapper`` sites."""
    from auto_quant.algorithms.quantization.kv import unwrap_kv_quant

    av_removed = unwrap_block_actquant(model)
    k_removed = unwrap_kv_quant(model)
    return {"av_removed": av_removed, "k_removed": k_removed}
