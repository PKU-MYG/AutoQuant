from __future__ import annotations

from typing import Any, Optional, Sequence

from auto_quant.algorithms.base import BaseQuantizer
from auto_quant.algorithms.registry import register_quantizer


@register_quantizer("gptq")
class GPTQQuantizer(BaseQuantizer):
    """GPTQ (and GPTQ+ReQuant when ``config.use_requant`` is true).

    Uses activation Hessian statistics with block-wise error feedback. The
    per-layer math lives in :mod:`auto_quant.kernels`.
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
        from auto_quant.calibration.driver import run_gptq_family

        if calib_batches is None:
            raise ValueError(f"{self.config.algorithm} requires calibration batches.")
        return run_gptq_family(
            self.model, self.config, calib_batches, device=device, seqlen=seqlen,
            device_map=device_map, disk_ctx=disk_ctx,
            acts_device=acts_device, hessian_device=hessian_device,
            expert_parallel_solve=expert_parallel_solve,
            solve_intra_parallel=solve_intra_parallel,
        )
