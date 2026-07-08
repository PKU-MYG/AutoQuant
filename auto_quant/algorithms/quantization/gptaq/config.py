from __future__ import annotations

from dataclasses import dataclass

from auto_quant.algorithms.quantization.gptq.config import GPTQConfig
from auto_quant.config import Algorithm


@dataclass
class GPTAQConfig(GPTQConfig):
    """GPTAQ (GPTQ + dXXT correction). Set ``use_requant=True`` for GPTAQ+ReQuant."""

    algorithm: Algorithm = Algorithm.gptaq
