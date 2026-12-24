from __future__ import annotations

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.module import _has_any_global_hook

from auto_quant.algorithms.transforms.rotation.hadamard import online_hadamard
from auto_quant.utils.last_input import LastInput


class HadamardInput:
    """``x -> H (scale * (x - shift))`` at runtime, computed once for all linears that read the same activation.

    ``H`` is the normalized Walsh-Hadamard matrix of the last dimension. Without ``scale``
    and ``shift`` this is QuaRot's online transform of ``down_proj`` inputs. A ``quantizer``
    quantizes the transformed rows in the same step. Every row is processed on its own with
    the same operations, so the result does not depend on how rows are batched.
    """

    def __init__(self, scale: torch.Tensor | None = None, shift: torch.Tensor | None = None) -> None:
        self.scale, self.shift = scale, shift
        self.memo = LastInput()

    def __call__(self, x: torch.Tensor, quantizer=None) -> torch.Tensor:
        key = None if quantizer is None else quantizer.settings
        y = self.memo.get(x, key)
        return self.memo.put(x, self.transform(x, quantizer), key) if y is None else y

    def transform(self, x: torch.Tensor, quantizer=None) -> torch.Tensor:
        if any(vector is not None and vector.device != x.device for vector in (self.scale, self.shift)):
            self.scale, self.shift = (None if v is None else v.to(x.device) for v in (self.scale, self.shift))
        return online_hadamard(x, self.scale, quantizer, self.shift)


class OnlineHadamardLinear(nn.Module):
    """Wrap a Linear with a runtime Walsh-Hadamard transform on its input.

    Matches QuaRot's ``online_full_had`` down_proj: the offline weight rotation
    (`apply_exact_had_to_linear(..., output=False)`) is cancelled at inference by
    Hadamard-transforming the activation entering the linear, so the FP output is
    preserved while the (rotated) weight quantizes better.

    ``transform``: the :class:`HadamardInput` this linear shares with the others that
    read the same activation, or the channel scales of one of its own (default: a plain
    one). Behind a ``scale`` the weight holds ``W @ diag(1 / scale) @ H``.
    """

    def __init__(self, module: nn.Linear, transform: HadamardInput | torch.Tensor | None = None) -> None:
        super().__init__()
        self.module = module
        self.transform = transform if isinstance(transform, HadamardInput) else HadamardInput(transform)

    @property
    def weight(self):
        return self.module.weight

    @property
    def bias(self):
        return self.module.bias

    def _quantizer(self):
        """The quantizer of the transformed input, while it is switched on."""
        quantizer = getattr(self.module, "quantizer", None)
        return None if quantizer is None or quantizer.bits >= 16 else quantizer

    def input_operation(self) -> tuple:
        quantizer = self._quantizer()
        key = None if quantizer is None else quantizer.settings
        return self.transform.memo, key, functools.partial(self.transform.transform, quantizer=quantizer)

    def forward(self, x):
        quantizer = self._quantizer()
        x = self.transform(x, quantizer)
        return self.module(x) if quantizer is None else self.module.compute(x)


def input_operation(module: nn.Module):
    """What the wrappers of a linear do to its input, as ``(memo, key, function)``; ``None`` for nothing.

    ``NotImplemented`` for a module that does not say.
    """
    if isinstance(module, nn.Linear):
        return None
    return module.input_operation() if hasattr(module, "input_operation") else NotImplemented


def matrix_product(module: nn.Module):
    """What the linear under ``module`` computes from an input its wrappers have nothing left to do to, as a plain function.

    ``None`` if calling the module does more than that: a hook listens somewhere, or its output is quantized.
    """
    inner = module
    while True:
        listened = inner._forward_hooks or inner._forward_pre_hooks or inner._backward_hooks or inner._backward_pre_hooks
        if listened or "forward" in inner.__dict__:
            return None
        if type(inner) is nn.Linear:
            return None if _has_any_global_hook() else functools.partial(F.linear, weight=inner.weight, bias=inner.bias)
        output = getattr(inner, "out_quantizer", None)
        if output is not None and output.bits < 16 or not isinstance(getattr(inner, "module", None), nn.Module):
            return None
        inner = inner.module


class SharedRows:
    """Runs the input operation common to several linears once, on the rows of all of them.

    An expert reads the rows of the tokens routed to it. Its transform and its activation quantizer
    act on every row alone, so they give the same bits on one large batch and need one launch instead
    of one per expert. If the linears differ in what they do to their input, or do nothing, the rows
    stay as they are and every linear treats its own.

    :meth:`apply` then calls the matrix product itself where nothing else is left to do. With
    hundreds of experts the calls through the wrappers cost more time than the operation.
    """

    def __init__(self, modules) -> None:
        operations = [input_operation(module) for module in modules]
        first = operations[0] if operations else None
        same = isinstance(first, tuple) and all(isinstance(o, tuple) and o[0] is first[0] and o[1] == first[1] for o in operations)
        self.operation = first if same else None
        self.products = {id(m): matrix_product(m) for m, o in zip(modules, operations) if same or o is None}

    def __call__(self, rows: torch.Tensor) -> torch.Tensor:
        """``rows`` as the linears read them."""
        if self.operation is None:
            return rows
        memo, key, function = self.operation
        done = memo.get(rows, key)
        return function(rows) if done is None else done

    def apply(self, module: nn.Module, rows: torch.Tensor) -> torch.Tensor:
        """``module``, one of the linears, on ``rows``, a selection of what a call returned."""
        product = self.products.get(id(module))
        if product is not None:
            return product(rows)
        if self.operation is not None:  # the wrappers find the rows as their own result
            memo, key, _ = self.operation
            memo.put(rows, rows, key)
        return module(rows)

    def close(self) -> None:
        if self.operation is not None:
            self.operation[0].clear()


class OnlineHadamardNorm(nn.Module):
    """Wrap a norm with a runtime Walsh-Hadamard transform on its output.

    One transform serves every linear that reads the norm; each of them holds
    ``W @ H`` (``W @ diag(1 / scale) @ H``), so they compute what they did on the
    untransformed output.
    """

    def __init__(self, module: nn.Module, scale: torch.Tensor | None = None) -> None:
        super().__init__()
        self.module = module
        self.register_buffer("scale", scale, persistent=False)
        for name in ("eps", "variance_epsilon"):  # read from the block's norms by the calibration
            if hasattr(module, name):
                setattr(self, name, getattr(module, name))

    @property
    def weight(self):
        return self.module.weight

    def forward(self, x):
        return online_hadamard(self.module(x), self.scale)
