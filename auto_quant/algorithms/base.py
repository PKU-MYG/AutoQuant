from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Optional, Sequence

from auto_quant.config import QuantConfig

if TYPE_CHECKING:
    import torch


class BaseQuantizer(ABC):
    def __init__(self, model: "torch.nn.Module", config: QuantConfig) -> None:
        self.model = model
        self.config = config

    @abstractmethod
    def quantize(
        self,
        calib_batches: Optional[Sequence] = None,
        device=None,
        seqlen: int = 2048,
        device_map=None,
    ) -> dict[str, Any]:
        raise NotImplementedError
