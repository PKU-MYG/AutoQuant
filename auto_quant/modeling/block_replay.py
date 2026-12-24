"""Decoder-block capture / replay contract shared by calibration and evaluation.

Block-wise PTQ and layer-wise evaluation both capture the forward context a
model passes to its decoder blocks and replay one block at a time:

* :func:`block_hidden_states` normalizes what a block call returns (a tensor,
  a tuple whose first entry is the tensor, or a ``ModelOutput``) and validates
  its ``[batch, seq, hidden]`` shape, so a tensor-returning block can never be
  indexed into its first sample by accident.
* :class:`ContextRecorder` collects the forward arguments over all calibration
  batches: one batch's arguments stand for every window, except a tensor whose
  values differ between windows, which is kept per window (:class:`WindowTensor`).
* :class:`BlockContext` holds the captured forward kwargs, swapping the
  per-layer-type ``attention_mask`` for hybrid decoders.
* :func:`capture_per_type_kwargs` discovers those per-type kwargs without
  materializing any decoder block (stand-ins record the kwargs the model
  passes and forward their input unchanged).
* :class:`ModulePlacement` restores each module to the device it came from.
"""

from __future__ import annotations

import copy
import logging
from typing import Iterable, Optional, Sequence

import torch
import torch.nn as nn

from auto_quant.kernels.hessian import cleanup_memory

logger = logging.getLogger("auto_quant")


class StopForward(Exception):
    """Raised by capture wrappers to stop the model forward early."""


def to_device(obj, dev):
    """Move tensors (recursively through tuples/lists/dicts) to ``dev``; pass through the rest.

    ``.to(same_device)`` returns the identical tensor (no copy), so the single-device
    path is unaffected.
    """
    if isinstance(obj, torch.Tensor):
        return obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(to_device(o, dev) for o in obj)
    if isinstance(obj, list):
        return [to_device(o, dev) for o in obj]
    if isinstance(obj, dict):
        return {k: to_device(v, dev) for k, v in obj.items()}
    return obj


def block_hidden_states(output, expected_shape: Sequence[int]) -> torch.Tensor:
    """Return the hidden-state tensor produced by one decoder-block call.

    Accepts the forms decoder blocks return: the tensor itself (current
    transformers), a tuple/list whose first entry is the tensor (older
    releases), or a ``ModelOutput``-like object with ``last_hidden_state``.
    The result must have exactly ``expected_shape`` (the block input's
    ``[batch, seq, hidden]``); anything else raises instead of broadcasting
    into an activation bank.
    """
    hidden = output
    if isinstance(output, (tuple, list)):
        hidden = output[0] if output else None
    elif not torch.is_tensor(output):
        hidden = getattr(output, "last_hidden_state", None)
    if not torch.is_tensor(hidden):
        raise TypeError(
            f"Decoder block returned {type(output).__name__}; expected a hidden-state "
            "tensor, a tuple starting with one, or an output with last_hidden_state."
        )
    if tuple(hidden.shape) != tuple(expected_shape):
        raise ValueError(
            f"Decoder block returned hidden states shaped {tuple(hidden.shape)}; "
            f"expected {tuple(expected_shape)} ([batch, seq, hidden])."
        )
    return hidden


_IMMUTABLE_CONTEXT = (type(None), bool, int, float, complex, str, bytes)


def isolate_mutable_context(value):
    """A replay's private view of captured forward context.

    Tensors and plain scalars are shared (a block does not write into its
    arguments' tensors); containers are rebuilt; any other object, such as a
    ``past_key_values`` cache a block appends to, is deep-copied. Every replay
    of a block therefore starts from the state that was captured, whichever
    stream (reference or quantized) or batch ran before it. An object that
    cannot be copied is passed as it is.
    """
    if torch.is_tensor(value) or isinstance(value, _IMMUTABLE_CONTEXT):
        return value
    if isinstance(value, tuple):
        items = [isolate_mutable_context(item) for item in value]
        # Named tuples keep their type.
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [isolate_mutable_context(item) for item in value]
    if isinstance(value, dict):
        return {key: isolate_mutable_context(item) for key, item in value.items()}
    try:
        return copy.deepcopy(value)
    except Exception:  # noqa: BLE001 - an uncopyable context object is replayed by reference
        return value


def run_block(layer, hidden, extra_args, kwargs, dev) -> torch.Tensor:
    """Forward ``hidden`` (``[batch, seq, hidden]`` or ``[seq, hidden]``) through one block.

    The block gets exactly the captured positional and keyword arguments
    (nothing is added or dropped), with mutable context isolated per call
    (:func:`isolate_mutable_context`).
    """
    # Re-home the captured forward context onto this block's device (needed when
    # blocks are spread across GPUs; a no-op copy-free move on the single-GPU path).
    extra_args = to_device(isolate_mutable_context(extra_args), dev)
    kwargs = to_device(isolate_mutable_context(kwargs), dev)
    if hidden.dim() == 2:
        hidden = hidden.unsqueeze(0)
    output = layer(hidden.to(dev), *extra_args, **kwargs)
    return block_hidden_states(output, hidden.shape)


class WindowTensor:
    """A forward argument that differs between calibration windows: row ``k`` belongs to window ``k``.

    It stands where the argument was in the captured context until the rows of
    the replayed windows are taken (:func:`resize_batch_context`).
    """

    __slots__ = ("bank",)

    def __init__(self, bank: torch.Tensor):
        self.bank = bank


def has_window_tensor(value) -> bool:
    """Whether captured context contains a :class:`WindowTensor`."""
    if isinstance(value, WindowTensor):
        return True
    if isinstance(value, dict):
        value = value.values()
    elif not isinstance(value, (tuple, list)):
        return False
    return any(has_window_tensor(item) for item in value)


def keep_window_tensors(context: dict, recorded: dict) -> dict:
    """``context`` (one batch's kwargs) with every per-window argument taken from ``recorded``."""
    return {key: recorded[key] if has_window_tensor(recorded.get(key)) else value for key, value in context.items()}


def resize_batch_context(value, source_batch_size: int, batch_size: int, rows=None):
    """Captured forward context for ``batch_size`` windows.

    Shared tensors are sliced for a smaller final batch. ``rows`` (the windows
    to replay) selects from arguments kept per window; without it they cannot
    be resolved, and replaying another window's value would be wrong.
    """
    if torch.is_tensor(value):
        if value.ndim > 0 and value.shape[0] == source_batch_size:
            return value[:batch_size]
        return value
    if isinstance(value, WindowTensor):
        if rows is None:
            raise RuntimeError(
                "this model passes its decoder blocks an argument that differs between calibration windows; "
                "the replay has to say which windows it runs."
            )
        return value.bank[list(rows)]
    if isinstance(value, tuple):
        return tuple(
            resize_batch_context(item, source_batch_size, batch_size, rows) for item in value
        )
    if isinstance(value, list):
        return [
            resize_batch_context(item, source_batch_size, batch_size, rows) for item in value
        ]
    if isinstance(value, dict):
        return {
            key: resize_batch_context(item, source_batch_size, batch_size, rows)
            for key, item in value.items()
        }
    return value


def _tensor_leaves(value, path=()):
    """``(path, tensor)`` of every tensor in nested tuples, lists and dicts."""
    if torch.is_tensor(value):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _tensor_leaves(item, (*path, key))
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _tensor_leaves(item, (*path, index))


def _replace_leaves(value, banks: dict, path=()):
    """``value`` with the tensors at the paths of ``banks`` replaced by :class:`WindowTensor`."""
    if path in banks:
        return WindowTensor(banks[path])
    if isinstance(value, dict):
        return {key: _replace_leaves(item, banks, (*path, key)) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        items = [_replace_leaves(item, banks, (*path, index)) for index, item in enumerate(value)]
        return items if isinstance(value, list) else tuple(items)
    return value


def float_context(value, dtype: torch.dtype):
    """Captured forward context with its floating-point tensors (rotary tables, float masks) in ``dtype``."""
    if torch.is_tensor(value):
        return value.to(dtype) if value.is_floating_point() else value
    if isinstance(value, (tuple, list)):
        return type(value)(float_context(item, dtype) for item in value)
    if isinstance(value, dict):
        return {key: float_context(item, dtype) for key, item in value.items()}
    return value


def _same_context(value: torch.Tensor, first: torch.Tensor) -> bool:
    """Equal, where a smaller final batch is compared with the leading part of the first one."""
    if value is first:
        return True
    if value.dim() != first.dim() or any(n > m for n, m in zip(value.shape, first.shape)):
        return False
    return torch.equal(value, first[tuple(slice(n) for n in value.shape)])


class ContextRecorder:
    """Forward arguments of the first decoder block over all calibration batches.

    The first batch's arguments are replayed for every window: masks, positions
    and rotary embeddings of full windows do not depend on the tokens. A tensor
    that does change between batches (the token ids Qwen4's per-layer embedding
    reads) is kept for all ``windows`` instead. Its leading dimension must count
    the windows of a batch; any other change is refused.
    """

    def __init__(self, windows: int):
        self.windows = windows
        self._first = None
        self._leaves: dict = {}
        self._size = 0
        self._kept: list = []  # rows of the batches seen so far
        self._banks: dict = {}

    @property
    def captured(self) -> bool:
        return self._first is not None

    def observe(self, args: tuple, kwargs: dict, size: int, rows=None) -> None:
        """Record one batch of ``size`` windows; ``rows = (batch rows, bank rows)`` of the kept ones."""
        leaves = dict(_tensor_leaves((args, kwargs)))
        if not self.captured:
            self._first, self._leaves, self._size = (args, kwargs), leaves, size
        elif leaves.keys() != self._leaves.keys():
            raise RuntimeError("the decoder blocks are called with different arguments for different windows.")
        else:
            for path, first in self._leaves.items():
                if path not in self._banks and not _same_context(leaves[path], first):
                    self._banks[path] = self._open_bank(path, first, leaves[path], size)
            if rows is not None:
                for path, bank in self._banks.items():
                    bank[rows[1]] = leaves[path][rows[0]].to(bank.device)
        if rows is not None:
            self._kept.append(rows)

    def _open_bank(self, path, first: torch.Tensor, value: torch.Tensor, size: int) -> torch.Tensor:
        counted = value.dim() > 0 and value.shape[0] == size and first.shape[0] == self._size
        if not counted or value.shape[1:] != first.shape[1:]:
            raise RuntimeError(
                f"the decoder-block argument {'.'.join(map(str, path[1:]))!r} differs between calibration "
                f"windows but its shape {tuple(value.shape)} does not start with the {size} window(s) of the "
                "batch, so it cannot be replayed window by window."
            )
        bank = torch.empty((self.windows, *first.shape[1:]), dtype=first.dtype)
        for batch_rows, bank_rows in self._kept:
            bank[bank_rows] = first[batch_rows].to(bank.device)
        return bank

    def context(self) -> tuple[tuple, dict]:
        """``(args, kwargs)`` to replay."""
        if self._first is None:
            return (), {}
        return _replace_leaves(self._first, self._banks) if self._banks else self._first


class BlockContext:
    """Per-block forward kwargs for the calibration re-forwards.

    * Homogeneous full-attention: a single shared block-0 context, returned
      unchanged (bit-identical to the legacy path).
    * Hybrid decoder: swaps the per-layer-type ``attention_mask`` (full-attention
      causal mask vs linear/SSM mask) while keeping ``position_embeddings`` /
      ``position_ids`` shared.

    ``batch_size`` is the number of windows the context was captured with; a
    smaller final batch gets every tensor whose leading dim equals it sliced.
    Arguments kept per window (:class:`WindowTensor`) are resolved by the
    ``rows`` given to :meth:`resized`.
    """

    def __init__(
        self,
        extra_args,
        kwargs,
        per_type=None,
        layer_types=None,
        batch_size=1,
    ):
        self.extra_args = extra_args
        self._kwargs = kwargs
        self.batch_size = batch_size
        self._per_type = per_type
        self._layer_types = layer_types
        self.hybrid = per_type is not None

    def kwargs(self, i):
        if not self.hybrid:
            return self._kwargs
        kw = dict(self._kwargs)
        kw["attention_mask"] = self._per_type.get(self._layer_types[i])
        return kw

    def resized(self, i, batch_size, rows=None):
        """``(args, kwargs)`` of block ``i`` for ``batch_size`` windows, the bank rows ``rows``."""
        return (
            resize_batch_context(self.extra_args, self.batch_size, batch_size, rows),
            resize_batch_context(self.kwargs(i), self.batch_size, batch_size, rows),
        )


_STANDARD_ATTN_ATTRS = {None, "self_attn", "attn", "attention", "self_attention"}


def hybrid_reason(analyzer) -> Optional[str]:
    """Return a human-readable reason if the decoder is hybrid / non-standard-attn.

    A homogeneous full-attention stack returns ``None`` (block-0 forward kwargs can
    be replayed for every block). Hybrid decoders (Qwen3.5-MoE: interleaved
    linear/SSM GatedDeltaNet + full attention) return a description of *why* they
    need per-layer-type forward kwargs.
    """
    layers = analyzer.get_layers()
    if not layers:
        return None
    attn_attrs = set()
    has_conv = False
    for block in layers:
        attr, mod = analyzer.get_attn_module(block)
        attn_attrs.add(attr)
        if mod is not None and any(isinstance(m, nn.Conv1d) for m in mod.modules()):
            has_conv = True

    if len([a for a in attn_attrs if a is not None]) > 1:
        return f"heterogeneous attention modules across blocks ({sorted(str(a) for a in attn_attrs)})"
    non_std = [a for a in attn_attrs if a not in _STANDARD_ATTN_ATTRS]
    if non_std:
        return f"non-standard attention module '{non_std[0]}' (linear/SSM attention)"
    if has_conv:
        return "convolutional SSM / linear-attention layers present"
    layer_types = getattr(analyzer.text_config, "layer_types", None)
    if layer_types and len(set(layer_types)) > 1:
        return f"mixed config.layer_types ({sorted(set(layer_types))})"
    return None


def block_layer_types(analyzer) -> list[str]:
    """Per-block layer-type key (e.g. ``'linear_attention'`` / ``'full_attention'``).

    Prefers the block's own ``layer_type`` attr (Qwen3.5-MoE), then
    ``config.layer_types[i]``, then the attention module attr name.
    """
    layers = analyzer.get_layers()
    cfg_types = getattr(analyzer.text_config, "layer_types", None)
    types: list[str] = []
    for i, block in enumerate(layers):
        t = getattr(block, "layer_type", None)
        if t is None and cfg_types is not None and i < len(cfg_types):
            t = cfg_types[i]
        if t is None:
            attr, _ = analyzer.get_attn_module(block)
            t = str(attr)
        types.append(str(t))
    return types


def _module_device(module: nn.Module) -> Optional[torch.device]:
    for tensor in module.parameters():
        return tensor.device
    for tensor in module.buffers():
        return tensor.device
    return None


class ModulePlacement:
    """Remember each module's device so a temporary move can be undone exactly.

    ``model.to(first_param_device)`` style restores collapse distinct home
    devices (CPU offload, multi-GPU spread) onto one; this records them one
    module at a time instead. Modules on ``meta`` are never moved.
    """

    def __init__(self, modules: Iterable[nn.Module]):
        self._saved = [(module, _module_device(module)) for module in modules]

    def move(self, dev) -> None:
        for module, home in self._saved:
            if home is not None and home.type != "meta":
                module.to(dev)

    def restore(self) -> None:
        for module, home in self._saved:
            if home is not None and home.type != "meta":
                module.to(home)


class _KwargsProbe(nn.Module):
    """Stand-in decoder block that records the forward kwargs it is called with.

    It never runs (or materializes) the wrapped block: it forwards its input
    unchanged and raises :class:`StopForward` once the last needed block is
    reached. Attribute lookups the model makes on a block (``layer_type``,
    ``attention_type``, ...) fall through to the wrapped block.
    """

    def __init__(self, module: nn.Module, on_call):
        super().__init__()
        self.module = module
        self._on_call = on_call

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            inner = self.__dict__.get("_modules", {}).get("module")
            if inner is None:
                raise
            return getattr(inner, name)

    def forward(self, *args, **kwargs):
        self._on_call(args, kwargs)
        return args[0] if args else kwargs.get("hidden_states")


@torch.no_grad()
def capture_per_type_kwargs(model, analyzer, batch, dev, layer_types):
    """Capture the per-layer-type ``attention_mask`` (+ shared forward kwargs).

    Runs ONE forward on a single calibration batch with ``use_cache=False``.
    All full-attention blocks share one causal mask and all linear/SSM blocks
    share one mask (``None`` for unpadded calibration), and the model computes
    every mask before its decoder loop, so recording the kwargs of the first
    block of each type is sufficient. Blocks ``0..last`` are replaced by
    :class:`_KwargsProbe` stand-ins for the duration of the forward, so no
    decoder block is moved, hydrated or executed; only the pre-block modules
    (embeddings, rotary) visit ``dev`` and return to their own devices.

    Returns ``(per_type_mask, shared_kwargs, extra_args)`` where ``shared_kwargs``
    excludes ``attention_mask`` (swapped in per block).
    """
    layers = analyzer.get_layers()
    first_of_type: dict[str, int] = {}
    for i, t in enumerate(layer_types):
        first_of_type.setdefault(t, i)
    last = max(first_of_type.values())
    wanted = {i: t for t, i in first_of_type.items()}

    per_type: dict[str, object] = {}
    shared: dict[str, object] = {}
    box: dict[str, tuple] = {}

    def _make(idx):
        def _record(args, kwargs):
            if idx in wanted:
                per_type[wanted[idx]] = kwargs.get("attention_mask")
                if not shared:
                    shared.update(
                        {k: v for k, v in kwargs.items() if k != "attention_mask"}
                    )
                    box["extra"] = tuple(args[1:])
            if idx == last:
                raise StopForward

        return _record

    originals = [layers[i] for i in range(last + 1)]
    placement = ModulePlacement(analyzer.get_pre_block_modules())
    try:
        for i, block in enumerate(originals):
            layers[i] = _KwargsProbe(block, _make(i))
        placement.move(dev)
        try:
            model(batch.to(dev), use_cache=False)
        except StopForward:
            pass
    finally:
        for i, block in enumerate(originals):
            layers[i] = block
        placement.restore()
        cleanup_memory()
    missing = sorted(set(first_of_type) - set(per_type))
    if missing:
        raise RuntimeError(
            f"Per-layer-type kwarg capture never reached layer types {missing}."
        )
    return per_type, shared, box.get("extra", ())
