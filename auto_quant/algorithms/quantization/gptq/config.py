from __future__ import annotations

from dataclasses import dataclass

from auto_quant.config import Algorithm, QuantConfig


@dataclass
class GPTQConfig(QuantConfig):
    """GPTQ. Set ``use_requant=True`` for GPTQ+ReQuant, ``rotation.enabled=False`` to leave the model unrotated."""

    algorithm: Algorithm = Algorithm.gptq
    alpha: float = 0.25
