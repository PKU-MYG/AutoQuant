from __future__ import annotations

import torch
import torch.nn as nn

from auto_quant.algorithms.transforms.rotation.hadamard import online_hadamard


class OnlineHadamardLinear(nn.Module):
    """Wrap a Linear with a runtime Walsh-Hadamard transform on its input.

    Matches QuaRot's ``online_full_had`` down_proj: the offline weight rotation
    (`apply_exact_had_to_linear(..., output=False)`) is cancelled at inference by
    Hadamard-transforming the activation entering the linear, so the FP output is
    preserved while the (rotated) weight quantizes better.

    ``scale`` (one positive factor per input channel) multiplies the activation
    before the transform; the weight then holds ``W @ diag(1 / scale) @ H``.
    """

    def __init__(self, module: nn.Linear, scale: torch.Tensor | None = None) -> None:
        super().__init__()
        self.module = module
        self.register_buffer("scale", scale, persistent=False)

    @property
    def weight(self):
        return self.module.weight

    @property
    def bias(self):
        return self.module.bias

    def forward(self, x):
        x = online_hadamard(x, self.scale)
        return self.module(x)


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
