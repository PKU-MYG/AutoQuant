from __future__ import annotations

from typing import Any, Optional, Sequence

from auto_quant.algorithms.base import BaseQuantizer
from auto_quant.algorithms.registry import register_quantizer


@register_quantizer("rtn")
class RTNQuantizer(BaseQuantizer):
    """Round-to-nearest (and RTN+ReQuant when ``config.use_requant`` is true).

    Plain RTN needs no calibration data; RTN+ReQuant requires ``calib_batches``
    to collect the block Hessian for the Phase-2 coordinate descent.
    """

    def quantize(
        self,
        calib_batches: Optional[Sequence] = None,
        device=None,
        seqlen: int = 2048,
        device_map=None,
        disk_ctx=None,
    ) -> dict[str, Any]:
        from auto_quant.calibration.driver import run_rtn

        return run_rtn(
            self.model, self.config, calib_batches, device=device, seqlen=seqlen,
            device_map=device_map, disk_ctx=disk_ctx,
        )
