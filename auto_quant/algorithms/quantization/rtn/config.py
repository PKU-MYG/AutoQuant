from __future__ import annotations

from dataclasses import dataclass

from auto_quant.config import Algorithm, QuantConfig


@dataclass
class RTNConfig(QuantConfig):
    """Round-to-nearest. Set ``use_requant=True`` for RTN+ReQuant."""

    algorithm: Algorithm = Algorithm.rtn
