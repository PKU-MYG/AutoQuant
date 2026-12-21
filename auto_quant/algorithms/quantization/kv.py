"""Post-RoPE Q/K Hadamard rotation and K-cache fake quantization.

Inspired by QuaRot (https://github.com/spcl/QuaRot) and REAL-Q
(https://github.com/QianerPKU/REAL-Q, commit dbf35ae), kept completely
independent at runtime.

Installs a per-instance wrapper around ``apply_rotary_pos_emb`` inside each
attention module's ``forward`` without mutating global module attributes:
  1. Runs the original RoPE call ``q, k = apply_rotary_pos_emb(...)``.
  2. Applies paired head-wise normalized Hadamard rotation to ``q`` and ``k``
     in FP32 (cast back to original dtype), preserving full-precision dot
     products and GQA head counts.
  3. Quantizes ``k`` only (preserving ``q`` precision) with one range per token
     across all KV heads when ``k_groupsize == -1`` (or per feature group of
     size ``k_groupsize`` when positive).

Installation is idempotent, stores no persistent ``state_dict`` entries, and
cleanly restores the original ``forward`` method on uninstall.
"""

from __future__ import annotations

import copy
import functools
import logging
import math
import types
from typing import Any

import torch
import torch.nn as nn

from auto_quant.algorithms.quantization.act import ActQuantizer
from auto_quant.algorithms.transforms.rotation.hadamard import is_pow2, online_hadamard

logger = logging.getLogger("auto_quant")

_WRAPPER_ATTR = "_autoquant_qk_rotation_wrapper"
_ORIG_FWD_ATTR = "_autoquant_qk_orig_forward"
_ROPE_FN_NAME = "apply_rotary_pos_emb"


def check_kv_quant_settings(
    *,
    k_bits: int | None = None,
    k_clip_ratio: float | None = None,
    k_groupsize: int | None = None,
    v_bits: int | None = None,
    v_clip_ratio: float | None = None,
    v_groupsize: int | None = None,
) -> None:
    """Validate K/V cache quantization settings before touching a model."""
    for label, bits in (("k_bits", k_bits), ("v_bits", v_bits)):
        if bits is not None:
            if isinstance(bits, bool) or not isinstance(bits, int) or not (2 <= bits <= 16):
                raise ValueError(
                    f"{label} must be an integer in [2, 16] (16 disables); got {bits!r}."
                )
    for label, ratio in (("k_clip_ratio", k_clip_ratio), ("v_clip_ratio", v_clip_ratio)):
        if ratio is not None:
            if (
                isinstance(ratio, bool)
                or not isinstance(ratio, (int, float))
                or not math.isfinite(float(ratio))
                or not (0.0 < float(ratio) <= 1.0)
            ):
                raise ValueError(
                    f"{label} must be finite and in (0, 1]; got {ratio!r}."
                )
    for label, gs in (("k_groupsize", k_groupsize), ("v_groupsize", v_groupsize)):
        if gs is not None:
            if isinstance(gs, bool) or not isinstance(gs, int) or gs == 0 or gs < -1:
                raise ValueError(
                    f"{label} must be -1 (per-token) or a positive group size; got {gs!r}."
                )


def _copy_func_with_globals(func, new_globals: dict[str, Any]):
    copied = types.FunctionType(
        func.__code__,
        new_globals,
        name=func.__name__,
        argdefs=func.__defaults__,
        closure=func.__closure__,
    )
    copied = functools.update_wrapper(copied, func)
    copied.__module__ = func.__module__
    copied.__kwdefaults__ = copy.copy(func.__kwdefaults__)
    return copied


class QKRotationWrapper(nn.Module):
    """Post-RoPE paired head-wise Hadamard transform + optional K quantization."""

    def __init__(
        self,
        func,
        *,
        head_dim: int,
        k_bits: int = 16,
        k_groupsize: int = -1,
        k_sym: bool = True,
        k_clip_ratio: float = 0.9,
        k_quant_enabled: bool = True,
    ) -> None:
        super().__init__()
        if not is_pow2(int(head_dim)):
            raise ValueError(
                "Post-RoPE Q/K Hadamard rotation requires a power-of-two head_dim; "
                f"got {head_dim}."
            )
        self.func = func
        self.head_dim = int(head_dim)
        self.k_quantizer = ActQuantizer()
        self.k_bits = 16
        self.k_groupsize = -1
        self.k_sym = True
        self.k_clip_ratio = 0.9
        self.k_quant_enabled = False
        self.configure(
            head_dim=self.head_dim,
            k_bits=k_bits,
            k_groupsize=k_groupsize,
            k_sym=k_sym,
            k_clip_ratio=k_clip_ratio,
            k_quant_enabled=k_quant_enabled,
        )

    def configure(
        self,
        *,
        head_dim: int | None = None,
        k_bits: int | None = None,
        k_groupsize: int | None = None,
        k_sym: bool | None = None,
        k_clip_ratio: float | None = None,
        k_quant_enabled: bool | None = None,
    ) -> None:
        if head_dim is not None and int(head_dim) != self.head_dim:
            raise ValueError(
                f"Existing QKRotationWrapper has head_dim={self.head_dim}; "
                f"cannot reconfigure with head_dim={head_dim}."
            )
        if k_bits is not None:
            self.k_bits = int(k_bits)
        if k_groupsize is not None:
            self.k_groupsize = int(k_groupsize)
        if k_sym is not None:
            self.k_sym = bool(k_sym)
        if k_clip_ratio is not None:
            self.k_clip_ratio = float(k_clip_ratio)
        if k_quant_enabled is not None:
            self.k_quant_enabled = bool(k_quant_enabled)

        check_kv_quant_settings(
            k_bits=self.k_bits,
            k_clip_ratio=self.k_clip_ratio,
            k_groupsize=self.k_groupsize,
        )
        self.k_quantizer.configure(
            bits=self.k_bits,
            groupsize=self.k_groupsize,
            sym=self.k_sym,
            clip_ratio=self.k_clip_ratio,
        )

    def forward(self, *args, **kwargs):
        q, k = self.func(*args, **kwargs)
        if q.shape[-1] != self.head_dim or k.shape[-1] != self.head_dim:
            raise ValueError(
                f"QKRotationWrapper expected head_dim={self.head_dim}; "
                f"got q.shape={tuple(q.shape)}, k.shape={tuple(k.shape)}."
            )

        # Paired head-wise Hadamard rotation in FP32 cast back to native dtype.
        # Q precision is preserved; GQA shapes (num_q_heads != num_kv_heads) are untouched.
        q = online_hadamard(q.contiguous(), fp32=True)
        k = online_hadamard(k.contiguous(), fp32=True)

        if not self.k_quant_enabled or self.k_bits >= 16:
            return q, k

        unsqueeze_dim = (
            int(args[5])
            if len(args) > 5
            else int(kwargs.get("unsqueeze_dim", 1))
        )
        k_dtype = k.dtype
        if unsqueeze_dim == 1:
            bsz, num_kv_heads, seq_len, head_dim = k.shape
            k_tok = k.transpose(1, 2).reshape(bsz, seq_len, num_kv_heads * head_dim)
            self.k_quantizer.find_params(k_tok)
            k = (
                self.k_quantizer(k_tok)
                .to(k_dtype)
                .reshape(bsz, seq_len, num_kv_heads, head_dim)
                .transpose(1, 2)
            )
            self.k_quantizer.free()
        elif unsqueeze_dim == 2:
            bsz, seq_len, num_kv_heads, head_dim = k.shape
            k_tok = k.reshape(bsz, seq_len, num_kv_heads * head_dim)
            self.k_quantizer.find_params(k_tok)
            k = (
                self.k_quantizer(k_tok)
                .to(k_dtype)
                .reshape(bsz, seq_len, num_kv_heads, head_dim)
            )
            self.k_quantizer.free()
        else:
            raise ValueError(
                f"Unsupported RoPE unsqueeze_dim={unsqueeze_dim} for K quantization; expected 1 or 2."
            )

        return q, k


def _resolve_attn_module(block: nn.Module) -> nn.Module | None:
    for attr in ("self_attn", "attn", "attention", "self_attention"):
        mod = getattr(block, attr, None)
        if mod is not None:
            return mod
    return None


def install_attn_kv_quant(
    attn: nn.Module,
    *,
    head_dim: int,
    k_bits: int,
    k_asym: bool = False,
    k_clip_ratio: float = 0.9,
    k_groupsize: int = -1,
) -> QKRotationWrapper | None:
    """Install or reconfigure ``QKRotationWrapper`` on one attention module.

    Idempotent: calling again reconfigures the existing wrapper instead of
    stacking a second one. When ``k_bits >= 16``, removes any existing wrapper.
    """
    check_kv_quant_settings(
        k_bits=k_bits,
        k_clip_ratio=k_clip_ratio,
        k_groupsize=k_groupsize,
    )
    if int(k_bits) >= 16:
        remove_attn_kv_quant(attn)
        return None

    existing = getattr(attn, _WRAPPER_ATTR, None)
    if existing is not None:
        if not isinstance(existing, QKRotationWrapper):
            raise TypeError(
                f"{type(attn).__name__}.{_WRAPPER_ATTR} is not a QKRotationWrapper; "
                "refusing to stack an ambiguous patch."
            )
        existing.configure(
            head_dim=head_dim,
            k_bits=k_bits,
            k_groupsize=k_groupsize,
            k_sym=not k_asym,
            k_clip_ratio=k_clip_ratio,
            k_quant_enabled=True,
        )
        return existing

    # Preserve original instance state for clean uninstall.
    had_instance_forward = "forward" in attn.__dict__
    orig_instance_forward = attn.__dict__.get("forward")
    bound_forward = attn.forward
    func = getattr(bound_forward, "__func__", bound_forward)
    while hasattr(func, "__wrapped__"):
        func = func.__wrapped__

    if not hasattr(func, "__globals__") or _ROPE_FN_NAME not in func.__globals__:
        raise NotImplementedError(
            f"K-cache quantization (k_bits={k_bits}) requires '{_ROPE_FN_NAME}' "
            f"in {type(attn).__name__}.forward.__globals__, which was not found."
        )

    method_globals = dict(func.__globals__)
    orig_rope = method_globals[_ROPE_FN_NAME]
    wrapper = QKRotationWrapper(
        orig_rope,
        head_dim=head_dim,
        k_bits=k_bits,
        k_groupsize=k_groupsize,
        k_sym=not k_asym,
        k_clip_ratio=k_clip_ratio,
        k_quant_enabled=True,
    )
    method_globals[_ROPE_FN_NAME] = wrapper
    new_func = _copy_func_with_globals(func, method_globals)

    setattr(attn, _ORIG_FWD_ATTR, (had_instance_forward, orig_instance_forward))
    setattr(attn, _WRAPPER_ATTR, wrapper)
    attn.forward = new_func.__get__(attn, type(attn))
    return wrapper


def remove_attn_kv_quant(attn: nn.Module) -> bool:
    """Restore the original attention ``forward`` and remove the K wrapper."""
    if not hasattr(attn, _WRAPPER_ATTR):
        return False
    orig_state = getattr(attn, _ORIG_FWD_ATTR, None)
    if orig_state is not None:
        had_instance_forward, orig_instance_forward = orig_state
        if had_instance_forward:
            attn.__dict__["forward"] = orig_instance_forward
        else:
            attn.__dict__.pop("forward", None)
        delattr(attn, _ORIG_FWD_ATTR)
    else:
        attn.__dict__.pop("forward", None)
    delattr(attn, _WRAPPER_ATTR)
    return True


def wrap_kv_quant_for_inference(model: nn.Module, kv_cfg) -> int:
    """Install/reconfigure post-RoPE Q/K Hadamard + K4 wrappers on every attention layer."""
    k_bits = int(getattr(kv_cfg, "k_bits", 16))
    k_asym = bool(getattr(kv_cfg, "k_asym", False))
    k_clip_ratio = float(getattr(kv_cfg, "k_clip_ratio", 0.9))
    k_groupsize = int(getattr(kv_cfg, "k_groupsize", -1))

    check_kv_quant_settings(
        k_bits=k_bits,
        k_clip_ratio=k_clip_ratio,
        k_groupsize=k_groupsize,
    )
    if k_bits >= 16:
        unwrap_kv_quant(model)
        return 0

    from auto_quant.modeling.analyzer import ModelAnalyzer

    analyzer = ModelAnalyzer(model)
    head_dim = int(analyzer.head_dim)
    if not is_pow2(head_dim):
        raise ValueError(
            f"K-cache quantization requires a power-of-two head_dim; got {head_dim}."
        )

    layers = analyzer.get_layers()
    if not layers:
        raise NotImplementedError("Cannot install K-cache quantization: model has no decoder layers.")

    installed = 0
    for idx, block in enumerate(layers):
        attn = _resolve_attn_module(block)
        if attn is None:
            raise NotImplementedError(
                f"K-cache quantization (k_bits={k_bits}) is unsupported on layer {idx} "
                f"({type(block).__name__}): no standard self-attention module found."
            )
        install_attn_kv_quant(
            attn,
            head_dim=head_dim,
            k_bits=k_bits,
            k_asym=k_asym,
            k_clip_ratio=k_clip_ratio,
            k_groupsize=k_groupsize,
        )
        installed += 1
    return installed


def unwrap_kv_quant(model: nn.Module) -> int:
    """Remove all ``QKRotationWrapper`` patches installed on ``model``."""
    removed = 0
    for mod in model.modules():
        if hasattr(mod, _WRAPPER_ATTR):
            if remove_attn_kv_quant(mod):
                removed += 1
    return removed


def disable_k_cache_quant(module: nn.Module) -> list[tuple[QKRotationWrapper, bool]]:
    state: list[tuple[QKRotationWrapper, bool]] = []
    for mod in module.modules():
        if isinstance(mod, QKRotationWrapper):
            state.append((mod, mod.k_quant_enabled))
            mod.k_quant_enabled = False
    return state


def enable_k_cache_quant(
    module: nn.Module, state: list[tuple[QKRotationWrapper, bool]]
) -> None:
    del module
    for wrapper, enabled in state:
        wrapper.k_quant_enabled = enabled
