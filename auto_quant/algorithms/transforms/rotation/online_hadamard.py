import torch
import torch.nn as nn

from auto_quant.algorithms.transforms.rotation.hadamard import online_hadamard


class OnlineHadamardLinear(nn.Module):
    """Wrap a Linear with a runtime Walsh-Hadamard transform on its input.

    Matches QuaRot's ``online_full_had`` down_proj: the offline weight rotation
    (`apply_exact_had_to_linear(..., output=False)`) is cancelled at inference by
    Hadamard-transforming the activation entering the linear, so the FP output is
    preserved while the (rotated) weight quantizes better.
    """

    def __init__(self, module: nn.Module, *, fp32_had: bool = True) -> None:
        super().__init__()
        self.module = module
        self.fp32_had = bool(fp32_had)

    @property
    def weight(self):
        return self.module.weight

    @property
    def bias(self):
        return self.module.bias

    def forward(self, x):
        x = online_hadamard(x, fp32=self.fp32_had)
        return self.module(x)
