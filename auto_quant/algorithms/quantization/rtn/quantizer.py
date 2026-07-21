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
        acts_device: str = "auto",
        hessian_device: str = "auto",
        expert_parallel_solve: str = "false",
        solve_intra_parallel: int = 1,
    ) -> dict[str, Any]:
        from auto_quant.calibration.driver import run_rtn

        return run_rtn(
            self.model, self.config, calib_batches, device=device, seqlen=seqlen,
            device_map=device_map, disk_ctx=disk_ctx,
            acts_device=acts_device, hessian_device=hessian_device,
            expert_parallel_solve=expert_parallel_solve,
            solve_intra_parallel=solve_intra_parallel,
        )
