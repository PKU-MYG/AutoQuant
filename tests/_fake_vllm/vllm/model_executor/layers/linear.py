"""The linear-layer interface of the test double: a layer computes through its quantization method.

As in vLLM, a layer asks the engine's quantization config for its method when it is built
(``get_quant_method(layer, prefix)``; ``None`` means unquantized) and ``forward`` is
``quant_method.apply(layer, x, bias)``. The classes carry the attributes methods read
(``input_size``, ``output_size``, ``tp_size``); the weights are the transformers model's.
"""

from __future__ import annotations

import torch

WEIGHT_LOADER_V2_SUPPORTED: list[str] = []


def register_weight_loader_v2_supported_method(cls):
    WEIGHT_LOADER_V2_SUPPORTED.append(cls.__name__)
    return cls


class UnquantizedLinearMethod:
    def apply(self, layer, x, bias=None):
        return torch.nn.functional.linear(x, layer.weight, bias)


class LinearBase(torch.nn.Module):
    def __init__(self, input_size: int, output_size: int, *, weight=None, bias=None, quant_config=None,
                 prefix: str = ""):
        super().__init__()
        self.input_size, self.output_size, self.tp_size, self.prefix = int(input_size), int(output_size), 1, prefix
        self.weight, self.bias = weight, bias
        method = quant_config.get_quant_method(self, prefix) if quant_config is not None else None
        self.quant_method = method if method is not None else UnquantizedLinearMethod()

    def forward(self, x):
        return self.quant_method.apply(self, x, self.bias)


class ColumnParallelLinear(LinearBase):
    pass


class MergedColumnParallelLinear(ColumnParallelLinear):
    pass


class QKVParallelLinear(ColumnParallelLinear):
    pass


class RowParallelLinear(LinearBase):
    pass
