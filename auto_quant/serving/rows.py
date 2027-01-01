"""What a checkpoint does to the rows of an activation in front of a linear or of the K cache, on one GPU or on several.

A row is a token. In this order: SwiGLU (where a kernel takes it along), the shift and the scales of a local rotation, the
Hadamard transform, the cast to the type of the activation, the fake quantizer. It is the arithmetic of
:func:`~auto_quant.algorithms.transforms.rotation.hadamard.transform_rows` and
:class:`~auto_quant.algorithms.quantization.act.ActQuantizer`, which define it and which the tests compare it with. The
functions here take their settings as numbers and move nothing between the host and the GPU once :meth:`Rows.to` ran, so
CUDA graphs can record them.

**Tensor parallelism.** Every rank of a row-parallel linear holds a slice of the features, and the transform mixes all of
them. It is a Kronecker product, ``H = M ⊗ H_run``: butterflies within runs of consecutive features, all of which lie on
one rank, then the matrix ``M`` of signs across the runs. So a rank

1. applies the butterflies to its own runs (:meth:`Rows.spread`),
2. sends each rank an equal share of the positions of every run, in one all-to-all of float32,
3. holds all runs at its share of the positions, and applies ``M`` there (:meth:`Rows.mix`).

The result is the same sum as on one GPU, with the features in another order: rank ``r`` holds the ``r``-th share of every
run. Moving them back would take a second exchange. Instead the columns of the weight, which the GEMM pairs them with, are
put into that order when it is loaded (:meth:`Rows.columns`). A range per token is the maximum over the ranks.

The shift and the scales of a local rotation, ``H (scale * (x - shift))``, act on the features before any of this, so a rank
takes its slice of them in the order the features arrive in, not in the one they leave in.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Callable

import torch

from auto_quant.algorithms.transforms.rotation.hadamard import get_hadK, matmul_hadU


@dataclasses.dataclass(frozen=True)
class Quantizer:
    """Settings of an :class:`~auto_quant.algorithms.quantization.act.ActQuantizer` below 16 bits."""

    bits: int
    groupsize: int = -1
    sym: bool = False
    clip_ratio: float = 1.0

    @property
    def levels(self) -> int:
        """The largest code."""
        return 2 ** (self.bits - 1) - 1 if self.sym else 2**self.bits - 1


@dataclasses.dataclass(frozen=True)
class Spec:
    """What happens to rows of ``features`` features (of all ranks together).

    ``size``: the Hadamard matrix acts on every ``size`` consecutive features (0: no transform), which it moves in runs of
    ``block``. R4: ``size`` is ``features`` and ``block`` 1. Across the heads: ``block`` is the size of a head. R3: ``size`` is.
    ``scale`` and ``shift``: the names of the vectors ``d`` and ``m`` of ``H (d * (x - m))`` in the state of the plan.
    """

    features: int
    size: int = 0
    block: int = 1
    quantizer: Quantizer | None = None
    scale: str | None = None
    shift: str | None = None

    def __post_init__(self) -> None:
        if (self.scale or self.shift) and not self.size:
            raise ValueError(f"scales and shifts belong to a transform: {self}")
        if self.size and (self.features % self.size or self.size % self.block):
            raise ValueError(f"no whole number of transforms: {self}")


def _twos(n: int) -> int:
    return (n & -n).bit_length() - 1


class Rows:
    """:class:`Spec` on rank ``rank`` of ``ranks``, each of which holds an equal slice of the features.

    ``exchange``: all-to-all over the first dimension. ``maximum``: elementwise maximum over the ranks. ``scale`` and
    ``shift``: the vectors the spec names, of all features. Without them only the layout is known, and no row is processed.
    """

    def __init__(
        self, spec: Spec, ranks: int = 1, rank: int = 0, exchange: Callable | None = None, maximum: Callable | None = None,
        scale: torch.Tensor | None = None, shift: torch.Tensor | None = None,
    ) -> None:
        self.spec, self.ranks, self.rank, self.exchange, self.maximum = spec, ranks, rank, exchange, maximum
        if spec.features % ranks:
            raise ValueError(f"{spec.features} features cannot be split over {ranks} ranks")
        self.width = spec.features // ranks
        self.split = bool(spec.size) and spec.size == spec.features and ranks > 1
        if spec.size and not self.split and self.width % spec.size:
            raise ValueError(f"{ranks} ranks would split transforms of {spec.size} features, {self.width} on each")
        # H = signs (runs x runs) ⊗ butterflies of the stages [first, last) of a run
        self.runs, self.run, self.first, self.last, self.signs, self.norm = 1, self.width, 0, 0, None, 1.0
        if spec.size:
            order = spec.size // spec.block
            factor, k = get_hadK(order)
            inside = _twos(order // k)
            if self.split:
                if order % ranks:
                    raise ValueError(f"a transform of {order} blocks cannot be split over {ranks} ranks")
                inside = min(inside, _twos(order // ranks))
            self.last, self.run = inside, spec.block << inside
            self.runs = spec.size // self.run
            if self.split and self.run % ranks:
                raise ValueError(f"runs of {self.run} features cannot be split over {ranks} ranks")
            if self.runs > 1:
                across = matmul_hadU(torch.eye(order // k >> inside, dtype=torch.float64, device="cpu")).T.sign().contiguous()
                factor = torch.ones(1, 1) if factor is None else factor
                self.signs = torch.kron(factor.to("cpu", torch.float64).contiguous(), across).float().contiguous()
            self.norm = float(1.0 / torch.tensor(order, device="cpu").sqrt())
        #: Features of a run this rank holds after the exchange.
        self.share = self.run // ranks if self.split else self.run
        q = spec.quantizer
        self.group = q.groupsize if q is not None and 0 < q.groupsize < spec.features else self.width
        #: Whether every group of features has a range, which is computed in the type of the activation.
        self.grouped = q is not None and 0 < q.groupsize < spec.features
        #: Whether the range of a row spans the ranks.
        self.shared_range = q is not None and ranks > 1 and not self.grouped
        if q is not None and ranks > 1 and not self.shared_range and (self.share if self.split else self.width) % self.group:
            raise ValueError(
                f"activation groups of {self.group} features do not fit into the {self.share if self.split else self.width} "
                f"consecutive ones that each of {ranks} ranks holds"
            )
        self._constants: dict[tuple, torch.Tensor] = {}
        #: The slices of the vectors for the features that arrive on this rank.
        self.scale, self.shift = self._slice("scale", scale), self._slice("shift", shift)

    def _slice(self, kind: str, vector: torch.Tensor | None) -> torch.Tensor | None:
        name = getattr(self.spec, kind)
        if vector is None:
            return None
        if name is None:
            raise ValueError(f"a {kind} for a transform without one: {self.spec}")
        if vector.shape != (self.spec.features,):
            raise ValueError(f"{name} has the shape {tuple(vector.shape)}, the transform {self.spec.features} features")
        return vector[self.rank * self.width : (self.rank + 1) * self.width].to(torch.float32).contiguous()

    def require_vectors(self) -> None:
        """Refuse to process rows without a vector that the spec names: the result would be that of another model."""
        for kind in ("scale", "shift"):
            if getattr(self.spec, kind) is not None and getattr(self, kind) is None:
                raise RuntimeError(f"the {kind} {getattr(self.spec, kind)} of the transform was not loaded")

    def to(self, device: torch.device) -> "Rows":
        """Put the constants on ``device``: later calls copy nothing from the host."""
        device = torch.device(device)
        if self.signs is not None:
            self.signs = self.signs.to(device)
        self.scale, self.shift = (None if vector is None else vector.to(device) for vector in (self.scale, self.shift))
        if self.spec.quantizer is not None:
            self._level(device)
        return self

    def _level(self, device: torch.device) -> torch.Tensor:
        """The largest code as a tensor: CUDA divides by one, but multiplies with the rounded reciprocal of a number."""
        key = (device.type, device.index)
        if key not in self._constants:
            self._constants[key] = torch.tensor(self.spec.quantizer.levels, device=device)
        return self._constants[key]

    # -- the layout of the weight ------------------------------------------------------------------------------------

    def columns(self) -> torch.Tensor | None:
        """The order the columns of the full weight have to be in before every rank takes its slice; ``None``: as they are."""
        if not self.split:
            return None
        at = torch.arange(self.spec.features, device="cpu").view(self.runs, self.ranks, self.share)
        return at.transpose(0, 1).reshape(-1)

    # -- tensor operations -------------------------------------------------------------------------------------------

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """The rows ``x`` (``[..., width]``) as the linear or the cache gets them."""
        self.require_vectors()
        rows = x.reshape(-1, self.width)
        if not rows.numel():
            return x.clone()
        if self.spec.size:
            y = self.spread(rows)
            rows = self.mix(self.exchange(y) if self.split else y, x.dtype)
        if self.spec.quantizer is not None:
            bounds = self.bounds(rows)
            rows = self.quantize(rows, self.maximum(bounds) if self.shared_range else bounds)
        return rows.view(x.shape)

    def spread(self, rows: torch.Tensor) -> torch.Tensor:
        """Shift, scales and butterflies, as ``[to rank, row, run, position]`` in float32 (one rank: ``[1, row * transform, run, position]``)."""
        y = rows.to(torch.promote_types(rows.dtype, torch.float32))
        if self.shift is not None:
            y = y - self.shift.to(y)
        if self.scale is not None:
            y = y * self.scale.to(y)
        y = y.reshape(-1, self.run).contiguous()
        for stage in range(self.first, self.last):
            y = y.view(-1, 2, self.spec.block << stage)
            y = torch.stack((y[:, 0] + y[:, 1], y[:, 0] - y[:, 1]), 1)
        if self.split:
            y = y.view(-1, self.runs // self.ranks, self.ranks, self.share)
            return y.permute(2, 0, 1, 3).contiguous()
        return y.view(1, -1, self.runs, self.run)

    def mix(self, y: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """The signs across the runs, the norm and the cast; ``y`` is ``[from rank, row, run, position]``."""
        y = y.transpose(0, 1).reshape(-1, self.runs, self.share)
        if self.signs is not None:
            y = self.signs.to(y) @ y
        if self.spec.size:
            y = y / math.sqrt(self.spec.size // self.spec.block)
        return y.to(dtype).reshape(-1, self.width)

    def bounds(self, rows: torch.Tensor) -> torch.Tensor:
        """``[row * group, 2]``: minus the smallest and the largest feature, both at least 0."""
        if pad := -self.width % self.group:
            rows = torch.nn.functional.pad(rows, (0, pad))
        rows = rows.reshape(-1, self.group).to(self.arithmetic(rows.dtype))
        return torch.stack((-rows.amin(1), rows.amax(1)), 1).clamp_min(0.0)

    def arithmetic(self, dtype: torch.dtype) -> torch.dtype:
        """What ``ActQuantizer`` computes in: float32 with a range per token, the type of the activation with one per group."""
        return dtype if self.grouped else torch.promote_types(dtype, torch.float32)

    def quantize(self, rows: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:
        q, levels = self.spec.quantizer, self._level(rows.device)
        low, high = -bounds[:, 0] * q.clip_ratio, bounds[:, 1] * q.clip_ratio
        if q.sym:
            high = torch.maximum(low.abs(), high)
            step = torch.where(high == 0, 1.0, high / levels)
            zero = None
        else:
            empty = (low == 0) & (high == 0)
            low, high = torch.where(empty, -1.0, low), torch.where(empty, 1.0, high)
            step = (high - low) / levels
            zero = torch.round(-low / step)

        def per_feature(value: torch.Tensor) -> torch.Tensor:
            value = value.view(rows.shape[0], -1, 1).expand(-1, -1, self.group)
            return value.reshape(rows.shape[0], -1)[:, : self.width]

        step = per_feature(step)
        code = torch.round(rows / step)
        if zero is None:
            return (step * code.clamp(-(q.levels + 1), q.levels)).to(rows.dtype)
        zero = per_feature(zero)
        return (step * ((code + zero).clamp(0, q.levels) - zero)).to(rows.dtype)

    def describe(self) -> dict:
        """For reports."""
        return {**dataclasses.asdict(self.spec), "ranks": self.ranks, "runs": self.runs, "exchange": self.split}


def is_plain(spec: Spec) -> bool:
    """Whether ``spec`` leaves the rows as they are."""
    return not spec.size and spec.quantizer is None


def power_of_two_above(n: int) -> int:
    return 1 << math.ceil(math.log2(n))
