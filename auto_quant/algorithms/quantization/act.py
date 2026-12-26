"""Per-token activation fake-quant, aligned with ReQuant ``ActQuantWrapper``.

The range is dynamic: one ``(scale, zero)`` per token (``a_groupsize = -1``),
or one per token and group of ``a_groupsize`` consecutive features
(:meth:`ActQuantizer.find_params`). Calibration and evaluation use the same
quantizer, so both see the same grouping.

Wrap innermost ``nn.Linear`` so a block can run two ways during calibration:

* AQ disabled, on the full-precision stream → the Linear sees ``X`` (``X_fp``);
* AQ enabled, on the quantized stream → the Linear sees ``U = fakequant(u)``
  (``X_q``), the input it will see when deployed.

The quantizer of the K cache (:mod:`~auto_quant.algorithms.quantization.key_cache`)
is switched on and off together with these wrappers.

``dXXT = (X_fp - X_q) X_qᵀ`` pairs the two. ``X_fp`` always comes from the
full-precision stream (original weights, no activation quant), so at any
``a_bits`` the statistic holds the whole mismatch: upstream weight error and,
below 16 bits, activation-quantization error. At ``a_bits >= 16`` AQ is
identity. Whether a ReQuant run quantizes the calibration stream is
``quant.requant.calib_act_quant``; whether Phase-2 uses ``dXXT`` is
``quant.requant.mismatch`` (see :func:`auto_quant.config.resolve_requant_policy`).
"""

from __future__ import annotations

import contextlib
import logging

import torch
import torch.nn as nn

from auto_quant.kernels import activation_triton
from auto_quant.kernels.quant_primitives import (
    AsymSTEQuantize,
    STEQuantize,
    check_grid,
    get_minq_maxq,
)
from auto_quant.utils.last_input import LastInput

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

    @property
    def settings(self) -> tuple:
        """What the quantized value of an input depends on."""
        return self.bits, self.groupsize, self.sym, self.clip_ratio

    @property
    def kernel_options(self) -> dict | None:
        """These settings for :func:`~auto_quant.kernels.activation_triton.process_rows`, ``None`` if it lacks them."""
        if self.sym or self.groupsize > 0 or self.bits > 8:
            return None
        return {"levels": 2**self.bits - 1, "clip": self.clip_ratio}

    def quantize_rows(self, x):
        """``x`` with every token (row) quantized in its own range."""
        options, y = self.kernel_options, None
        if options is not None and activation_triton.usable(x):
            y = activation_triton.process_rows(x, self._quantize_rows, **options)
        return self._quantize_rows(x) if y is None else y

    def _quantize_rows(self, x):
        self.find_params(x)
        y = self(x).to(x.dtype)
        self.free()
        return y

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
        check_act_quant_settings(a_clip_ratio=clip_ratio, a_bits=bits, a_groupsize=groupsize, a_asym=not sym)
        _, self.maxq = get_minq_maxq(bits, sym)
        self.bits = int(bits)
        self.groupsize = int(groupsize)
        self.sym = bool(sym)
        self.clip_ratio = float(clip_ratio)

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
    """``y = Linear(AQ(x))`` with optional output AQ (unused unless v_bits < 16).

    ``memo`` is shared by the wrappers of a block: linears that read the same
    activation with the same settings quantize it once.
    """

    def __init__(self, module: nn.Module, memo: LastInput | None = None) -> None:
        super().__init__()
        self.module = module
        self.quantizer = ActQuantizer()
        self.out_quantizer = ActQuantizer()
        self.memo = LastInput() if memo is None else memo

    @property
    def weight(self):
        return self.module.weight

    @property
    def bias(self):
        return getattr(self.module, "bias", None)

    def input_operation(self) -> tuple | None:
        """See :func:`~auto_quant.algorithms.transforms.rotation.online_hadamard.input_operation`."""
        return (self.memo, self.quantizer.settings, self.quantizer.quantize_rows) if self.quantizer.bits < 16 else None

    def forward(self, x):
        operation = self.input_operation()
        if operation is not None:
            memo, key, function = operation
            y = memo.get(x, key)
            x = memo.put(x, function(x), key) if y is None else y
        return self.compute(x)

    def compute(self, x):
        """The linear on an input that is quantized already."""
        y = self.module(x)
        if self.out_quantizer.bits < 16:
            y = self.out_quantizer.quantize_rows(y)
        return y


def unwrap_weight_module(mod: nn.Module) -> nn.Module:
    """Walk ``.module`` to the innermost Linear / weight owner."""
    cur = mod
    while hasattr(cur, "module") and isinstance(cur.module, nn.Module):
        cur = cur.module
    return cur


def check_act_quant_settings(
    *, a_clip_ratio: float, a_bits: int | None = None, a_groupsize: int | None = None, a_asym: bool = True, prefix: str = "a"
) -> None:
    """Raise ``ValueError`` for activation-quant settings no quantizer accepts.

    Called before a block is wrapped, so a bad setting fails while the model
    is still untouched (``ActQuantizer.configure`` applies the same check).
    ``prefix``: what the settings are called, ``k`` for those of the K cache.
    """
    if not (0.0 < float(a_clip_ratio) <= 1.0):
        raise ValueError(f"clip_ratio must be in (0, 1]; got {float(a_clip_ratio)}")
    if a_bits is not None:
        check_grid(int(a_bits), not a_asym, f"{prefix}_bits", f"{prefix}_asym=true (--{prefix}-asym)")
    if a_groupsize is not None and (int(a_groupsize) == 0 or int(a_groupsize) < -1):
        raise ValueError(
            f"{prefix}_groupsize must be -1 (one range per token) or a positive feature-group size; got {a_groupsize}"
        )


def _keeps_exact_input(block: nn.Module, name: str) -> bool:
    """Whether the linear ``name`` of ``block`` reads its input unquantized at any ``a_bits``.

    In a block with hyper-connections (Qwen4) those are the full-precision linears that gate, mix
    and route: their activations steer every copy of the residual stream. Blocks with a plain
    residual stream quantize the input of every linear.
    """
    from auto_quant.modeling.analyzer import is_control_linear

    return hasattr(block, "attn_hyper_connection") and is_control_linear(name)


def wrap_block_actquant(block: nn.Module) -> int:
    """Wrap each block Linear (and OnlineHadamard inner Linear) once; see :func:`_keeps_exact_input`."""
    from auto_quant.algorithms.transforms.rotation.online_hadamard import (
        OnlineHadamardLinear,
    )

    n, memo = 0, LastInput()
    for name, module in list(block.named_modules()):
        if name.endswith(".module"):
            continue
        if isinstance(module, ActQuantWrapper):
            continue
        if isinstance(module, OnlineHadamardLinear):
            inner = module.module
            if isinstance(inner, nn.Linear):
                module.module = ActQuantWrapper(inner, memo)
                n += 1
        elif isinstance(module, nn.Linear) and not _keeps_exact_input(block, name):
            parent, _, leaf = name.rpartition(".")
            owner = block
            if parent:
                for part in parent.split("."):
                    owner = getattr(owner, part)
            setattr(owner, leaf, ActQuantWrapper(module, memo))
            n += 1
    return n


def unwrap_block_actquant(block: nn.Module) -> int:
    """Restore inner Linear from ``ActQuantWrapper`` (keep OnlineHadamard) and take the quantizer of the K cache away."""
    from auto_quant.algorithms.quantization.key_cache import unwrap_block_key_cache
    from auto_quant.algorithms.transforms.rotation.online_hadamard import (
        OnlineHadamardLinear,
    )

    unwrap_block_key_cache(block)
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


def act_quantizers(module: nn.Module) -> dict[str, ActQuantizer]:
    """Every activation quantizer in ``module``: of what its linears read and return, and of the keys in the cache."""
    from auto_quant.algorithms.quantization.key_cache import key_quantizers

    found = {f"{name} (K cache)": quantizer for name, quantizer in key_quantizers(module).items()}
    for name, child in module.named_modules():
        if isinstance(child, ActQuantWrapper):
            found.update({name: child.quantizer, f"{name} (output)": child.out_quantizer})
    return found


def disable_act_quant(module: nn.Module) -> dict:
    """Let ``module`` run without activation fake-quant; returns what :func:`enable_act_quant` needs to undo it."""
    bits_config = {}
    for name, quantizer in act_quantizers(module).items():
        bits_config[name], quantizer.bits = quantizer.bits, 16
    return bits_config


def enable_act_quant(module: nn.Module, bits_config: dict) -> None:
    for name, quantizer in act_quantizers(module).items():
        quantizer.bits = bits_config[name]


@contextlib.contextmanager
def act_quant_disabled(module: nn.Module):
    """Run the enclosed forwards of ``module`` without activation fake-quant (those of a reference stream)."""
    bits_config = disable_act_quant(module)
    try:
        yield
    finally:
        enable_act_quant(module, bits_config)


def wrap_actquant_for_inference(model: nn.Module, aq_cfg) -> int:
    """Restore ActQuant wrappers after loading a plain HF checkpoint.

    Packed experts are split into linears first: calibration quantized the inputs of
    every routed expert, with or without rotation, so inference has to as well.
    ``k_bits`` below 16 also quantizes the K cache. The model has exactly these quantizers afterwards: 16 bits take
    those away that it had. Returns the number of linears whose inputs are quantized.
    """
    from auto_quant.algorithms.quantization.key_cache import check_key_cache, key_cache_settings, wrap_block_key_cache
    from auto_quant.modeling.analyzer import ModelAnalyzer
    from auto_quant.modeling.moe_unfuse import require_unfused_experts

    inputs, keys, n = {
        "a_bits": int(getattr(aq_cfg, "a_bits", 16)),
        "a_asym": bool(getattr(aq_cfg, "a_asym", True)),
        "a_clip_ratio": float(getattr(aq_cfg, "a_clip_ratio", 0.9)),
        "a_groupsize": int(getattr(aq_cfg, "a_groupsize", -1)),
    }, key_cache_settings(aq_cfg), 0
    # Before anything changes: a model with the quantizers of two settings would be evaluated as one with either.
    check_act_quant_settings(**inputs)
    check_key_cache(ModelAnalyzer(model).get_layers(), **{key: value for key, value in keys.items() if key != "hadamard"})
    if inputs["a_bits"] < 16:
        require_unfused_experts(model, "Activation quantization")
    for layer in ModelAnalyzer(model).get_layers():
        if inputs["a_bits"] < 16:
            wrap_block_actquant(layer)
            n += configure_block_actquant(layer, **inputs)
        else:
            unwrap_block_actquant(layer)
        wrap_block_key_cache(layer, **keys)
    return n
