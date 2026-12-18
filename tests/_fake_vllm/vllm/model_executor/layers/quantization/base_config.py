from __future__ import annotations


class QuantizationConfig:
    def __init__(self):
        #: fused layer name -> the checkpoint linears it holds; the model fills it in
        self.packed_modules_mapping: dict[str, list[str]] = {}

    def get_quant_method(self, layer, prefix):  # pragma: no cover - interface
        raise NotImplementedError
