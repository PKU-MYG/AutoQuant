from __future__ import annotations

from dataclasses import dataclass

from auto_quant.algorithms.quantization.rtn.config import RTNConfig
from auto_quant.config import Algorithm


@dataclass
class ReQuantConfig(RTNConfig):
    """Standalone RTN + ReQuant preset (RTN phase-1, coordinate-descent phase-2)."""

    algorithm: Algorithm = Algorithm.requant
    use_requant: bool = True
