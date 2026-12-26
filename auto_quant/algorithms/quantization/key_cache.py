"""Fake quantization of the K cache, with the rotation QuaRot gives it (R3).

Keys enter the cache behind the position embedding, and there they are quantized: ``quant.k_bits`` with a dynamic range
per token over all heads of the cache, or per group of ``quant.k_groupsize`` consecutive features (the size of a head
gives a range per head). R3 rotates queries and keys by the normalized Hadamard matrix ``H`` of a head's size first. The
scores ``(H q)·(H k) = q·k`` do not see it, so all it changes is what the quantization of a key does. Both follow the
published code (https://github.com/spcl/QuaRot), except that its range per token spans ``hidden_size`` features, which
are those of several tokens where queries share the heads of the keys.

The position embedding is a function that the forward of the attention calls by name. As in the published code, a wrapper
takes the place of that function, in a copy of the forward that belongs to the one attention module.
"""

from __future__ import annotations

import copy
import functools
import types
from typing import Any, Callable

import torch
import torch.nn as nn

from auto_quant.algorithms.quantization.act import ActQuantizer, check_act_quant_settings, unwrap_weight_module
from auto_quant.exceptions import AutoQuantConfigurationError

#: What the attention of the Llama / Qwen family rotates queries and keys with, ``(q, k, cos, sin) -> (q, k)``.
ROTARY = "apply_rotary_pos_emb"
#: The attention of a block that keeps keys in the cache. Linear attention keeps a state of its own.
_ATTENTIONS = ("self_attn", "attn", "attention", "self_attention")


class KeyQuantizer:
    """``(q, k) -> (H q, Q(H k))`` behind the position embedding ``rotary``; ``(q, Q(k))`` without ``hadamard``.

    ``features`` are those of a token's keys, over all heads. Switched off (16 bits, as in the forwards of the
    full-precision reference) it returns what ``rotary`` does.
    """

    def __init__(self, rotary: Callable, hadamard: bool, features: int) -> None:
        self.rotary, self.hadamard, self.features, self.quantizer = rotary, hadamard, features, ActQuantizer()

    def __call__(self, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        q, k = self.rotary(*args, **kwargs)
        if self.quantizer.bits >= 16:
            return q, k
        batch, heads, tokens, size = k.shape
        if kwargs.get("unsqueeze_dim", 1) != 1 or heads * size != self.features:
            raise NotImplementedError(
                "The K cache is quantized where all of a token's keys go through the position embedding, as [batch, heads, "
                f"tokens, head_dim]. Here it gets {tuple(k.shape)} of keys with {self.features} features."
            )
        if self.hadamard:
            q, k = rotated(q), rotated(k)
        rows = self.quantizer.quantize_rows(k.transpose(1, 2).reshape(batch, tokens, heads * size))
        return q, rows.reshape(batch, tokens, heads, size).transpose(1, 2)


def rotated(x: torch.Tensor) -> torch.Tensor:
    """R3: every head of every token of ``x`` ``[..., head_dim]`` times the normalized Hadamard matrix."""
    from auto_quant.algorithms.transforms.rotation.hadamard import online_hadamard

    return online_hadamard(x)


def key_attention(block: nn.Module) -> nn.Module | None:
    """The attention of ``block`` that keeps keys in the cache, or ``None`` (a block with linear attention)."""
    return next((module for name in _ATTENTIONS if isinstance(module := getattr(block, name, None), nn.Module)), None)


def _with_rotary(function: Callable, wrap: Callable[[Callable], Callable]) -> Callable | None:
    """A copy of ``function`` that calls ``wrap(rotary)`` instead of ``rotary``, or ``None`` if it does not call it.

    A decorator holds the function it was given in its closure. It is copied as well, around the copy of that function.
    """
    if not isinstance(function, types.FunctionType):
        return None
    namespace, closure = function.__globals__, function.__closure__
    if ROTARY in function.__code__.co_names and ROTARY in namespace:
        namespace = {**namespace, ROTARY: wrap(namespace[ROTARY])}
    else:
        for index, cell in enumerate(closure or ()):
            try:
                inner = _with_rotary(cell.cell_contents, wrap)
            except ValueError:  # an empty cell
                continue
            if inner is not None:
                closure = (*closure[:index], types.CellType(inner), *closure[index + 1 :])
                break
        else:
            return None
    copied = types.FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, closure)
    copied.__kwdefaults__ = function.__kwdefaults__
    return functools.update_wrapper(copied, function)


#: Where the forward of a module is: accelerate keeps that of one whose inputs it moves under the second name.
_SLOTS = ("forward", "_old_forward")


class _Forward:
    """The forward of ``attention`` that calls ``wrapper``, which is ``wrap(rotary)``, instead of its position embedding.

    A method would do, but a deep copy keeps the functions of the original: a copied model would then go by the quantizers
    of the one it was copied from, whatever becomes of its own.
    """

    __slots__ = ("__func__", "attention", "original", "wrapper")

    def __init__(self, attention: nn.Module, original: Callable, wrap: Callable[[Callable], Callable]) -> None:
        def remember(rotary: Callable) -> Callable:
            self.wrapper = wrap(rotary)
            return self.wrapper

        self.attention, self.original = attention, original
        self.__func__ = _with_rotary(original, remember)

    def __call__(self, *args, **kwargs):
        return self.__func__(self.attention, *args, **kwargs)

    def __deepcopy__(self, memo: dict) -> "_Forward":
        wrapper = copy.deepcopy(self.wrapper, memo)
        return _Forward(copy.deepcopy(self.attention, memo), self.original, lambda rotary: wrapper)


def _forward_with(attention: nn.Module, wrap: Callable[[Callable], Callable]) -> tuple[str, _Forward]:
    """Where the forward of ``attention`` is, and the one that calls ``wrap(rotary)`` to put there."""
    slot = _SLOTS["_old_forward" in attention.__dict__]
    forward = _Forward(attention, getattr(getattr(attention, slot), "__func__", None), wrap)
    if forward.__func__ is None:
        raise AutoQuantConfigurationError(
            f"quant.k_bits below 16 quantizes keys behind the position embedding, and {type(attention).__name__} does not "
            f"apply it with {ROTARY}(q, k, cos, sin)."
        )
    return slot, forward


def replace_rotary(attention: nn.Module, wrap: Callable[[Callable], Callable]):
    """Let ``attention`` call ``wrap(function)`` instead of its position embedding ``function``; returns the wrapper.

    Only this module changes: its forward becomes an attribute of its own (:func:`restore_rotary` takes it away). What
    already took the place of the function, like the R3 of SpinQuant, is the ``function`` that is wrapped.
    """
    slot, forward = _forward_with(attention, wrap)
    attention._forward_before_key_cache = (forward, attention.__dict__.get(slot))
    setattr(attention, slot, forward)
    return forward.wrapper


def restore_rotary(attention: nn.Module) -> None:
    """Undo :func:`replace_rotary`, wherever accelerate moved the forward when it added or removed its hooks since.

    A forward that something else has replaced since is left alone.
    """
    installed, before = attention.__dict__.pop("_forward_before_key_cache")
    for slot in _SLOTS:
        if attention.__dict__.get(slot) is not installed:
            continue
        if before is not None:
            setattr(attention, slot, before)
        elif slot == "forward":
            del attention.forward  # that of the class is back
        else:
            setattr(attention, slot, types.MethodType(type(attention).forward, attention))


def _key_features(attention: nn.Module) -> int:
    projection = getattr(attention, "k_proj", None)
    if projection is None:
        raise AutoQuantConfigurationError(
            f"quant.k_bits below 16 is implemented for attention with a k_proj, which {type(attention).__name__} lacks."
        )
    return unwrap_weight_module(projection).weight.shape[0]


def key_cache_settings(config: Any) -> dict:
    """The arguments of :func:`wrap_block_key_cache` in ``config``, a ``QuantConfig`` or the settings of a checkpoint.

    R3 is ``rotation.qk_hadamard`` of a configuration that rotates, or ``qk_hadamard`` where there is no ``rotation``.
    """
    rotation = getattr(config, "rotation", None)
    if rotation is None:
        hadamard = getattr(config, "qk_hadamard", False)
    else:
        hadamard = getattr(rotation, "enabled", False) and getattr(rotation, "qk_hadamard", False)
    return {
        "k_bits": int(getattr(config, "k_bits", 16)),
        "k_asym": bool(getattr(config, "k_asym", False)),
        "k_clip_ratio": float(getattr(config, "k_clip_ratio", 1.0)),
        "k_groupsize": int(getattr(config, "k_groupsize", -1)),
        "hadamard": bool(hadamard),
    }


def wrap_block_key_cache(
    block: nn.Module, *, k_bits: int, k_asym: bool = False, k_clip_ratio: float = 1.0, k_groupsize: int = -1,
    hadamard: bool = True,
) -> int:
    """Quantize what the attention of ``block`` puts into the K cache; returns the number of quantizers there (0 or 1).

    With these settings and no others: a quantizer from before goes first, and 16 bits put none in its place.
    """
    _check_settings(k_bits=k_bits, k_asym=k_asym, k_clip_ratio=k_clip_ratio, k_groupsize=k_groupsize)
    unwrap_block_key_cache(block)
    attention = key_attention(block)
    if attention is None or int(k_bits) >= 16:
        return 0
    features = _key_features(attention)
    attention._key_quantizer = replace_rotary(attention, lambda rotary: KeyQuantizer(rotary, bool(hadamard), features))
    attention._key_quantizer.quantizer.configure(
        bits=int(k_bits), groupsize=int(k_groupsize), sym=not k_asym, clip_ratio=float(k_clip_ratio)
    )
    return 1


def unwrap_block_key_cache(block: nn.Module) -> int:
    """Undo :func:`wrap_block_key_cache`."""
    attention = key_attention(block)
    wrapper = None if attention is None else attention.__dict__.pop("_key_quantizer", None)
    if wrapper is None:
        return 0
    restore_rotary(attention)
    wrapper.quantizer.bits = 16  # a forward that was put around this one still calls it
    return 1


def key_quantizers(module: nn.Module) -> dict[str, ActQuantizer]:
    """The quantizers of the K cache in ``module``, by the name of their attention."""
    return {
        name: child.__dict__["_key_quantizer"].quantizer for name, child in module.named_modules()
        if "_key_quantizer" in child.__dict__
    }


def _check_settings(*, k_bits: int, k_asym: bool, k_clip_ratio: float, k_groupsize: int) -> None:
    check_act_quant_settings(
        a_bits=k_bits, a_asym=k_asym, a_clip_ratio=k_clip_ratio, a_groupsize=k_groupsize, prefix="k"
    )


def check_key_cache(
    layers, *, k_bits: int, k_asym: bool = False, k_clip_ratio: float = 1.0, k_groupsize: int = -1
) -> None:
    """Refuse a K cache quantization that the attention of a block does not allow, before any block has run."""
    _check_settings(k_bits=k_bits, k_asym=k_asym, k_clip_ratio=k_clip_ratio, k_groupsize=k_groupsize)
    if int(k_bits) >= 16:
        return
    attentions = [attention for attention in map(key_attention, layers) if attention is not None]
    if not attentions:
        raise AutoQuantConfigurationError("quant.k_bits below 16 has nothing to quantize: this model has no K cache.")
    for attention in {type(attention): attention for attention in attentions}.values():
        _key_features(attention)
        _forward_with(attention, lambda rotary: rotary)
