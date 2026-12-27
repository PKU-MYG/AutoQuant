from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Optional, Sequence

from auto_quant.algorithms.registry import resolve_quantizer
from auto_quant.config import CalibrationConfig, QuantConfig
from auto_quant.utils.logging import logger

if TYPE_CHECKING:
    import torch


class AutoQuant:
    """Small orchestration class for model quantization.

    The class is intentionally thin: model loading, calibration, quantization, and export
    stay in separate modules so new algorithms can be added without changing this entry point.
    """

    def __init__(
        self,
        model: "torch.nn.Module",
        quant_config: QuantConfig | None = None,
        calibration_config: CalibrationConfig | None = None,
        tokenizer: Any | None = None,
        calib_data: Optional[Sequence] = None,
        device: Any | None = None,
        device_map: Any | None = None,
        disk_ctx: Any | None = None,
        acts_device: str = "auto",
        hessian_device: str = "auto",
        expert_parallel_solve: str = "false",
        solve_intra_parallel: int = 1,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        #: The configuration of the run; :meth:`quantize` notes here what it could not apply (a rotation the model
        #: does not support), and leaves the object it was given as it is.
        self.quant_config = quant_config or QuantConfig()
        self.calibration_config = calibration_config or CalibrationConfig()
        self.calib_data = calib_data
        self.device = device
        # Optional multi-GPU / CPU-offload placement for the block-wise driver.
        # Examples: "0,1,2,3" (spread blocks round-robin), "auto" (all GPUs),
        # "0,cpu" (stream blocks CPU<->GPU0). None -> single-device (``device``).
        self.device_map = device_map
        # Optional DiskLayerwiseContext: blocks hydrated from disk per layer,
        # saved incrementally after quantization, and released again (the model
        # is a ``meta`` skeleton; see auto_quant.modeling.disk_layerwise).
        self.disk_ctx = disk_ctx
        self.acts_device = acts_device
        self.hessian_device = hessian_device
        self.expert_parallel_solve = expert_parallel_solve
        self.solve_intra_parallel = solve_intra_parallel
        #: What :meth:`quantize` loaded for the calibration; ``None`` for windows that were handed over (``calib_data``).
        self._calibrated_on: dict | None = None

    def _build_calib_batches(self):
        """Return a list of token-id batches, or ``None`` if not needed/available."""
        from auto_quant.calibration.data import (
            build_calibration_batches,
            get_calibration_batches,
        )

        seqlen = self.calibration_config.seqlen
        if self.calib_data is not None:
            return build_calibration_batches(
                self.calib_data,
                seqlen=seqlen,
                batch_size=self.calibration_config.batch_size,
            )
        if self.tokenizer is not None:
            model_name = getattr(getattr(self.model, "config", None), "_name_or_path", None)
            if model_name:
                model_name = str(model_name).rstrip("/").split("/")[-1]
            samples = get_calibration_batches(
                self.tokenizer,
                nsamples=self.calibration_config.nsamples,
                seqlen=seqlen,
                model_name=model_name,
                seed=self.calibration_config.seed,
                dataset=self.calibration_config.dataset,
            )
            return build_calibration_batches(
                samples,
                seqlen=seqlen,
                batch_size=self.calibration_config.batch_size,
            )
        return None

    def quantize(self) -> dict[str, Any]:
        self.quant_config = copy.deepcopy(self.quant_config)
        quantizer_cls = resolve_quantizer(self.quant_config.algorithm)
        quantizer = quantizer_cls(self.model, self.quant_config)
        logger.info("Running %s quantization", self.quant_config.algorithm)
        batches = self._build_calib_batches()
        if batches is not None and self.calib_data is None:
            names = ("dataset", "nsamples", "seqlen", "batch_size", "seed")
            self._calibrated_on = {name: getattr(self.calibration_config, name) for name in names}
        return quantizer.quantize(
            calib_batches=batches,
            device=self.device,
            seqlen=self.calibration_config.seqlen,
            device_map=self.device_map,
            disk_ctx=self.disk_ctx,
            acts_device=self.acts_device,
            hessian_device=self.hessian_device,
            expert_parallel_solve=self.expert_parallel_solve,
            solve_intra_parallel=self.solve_intra_parallel,
        )

    def export(self, output_dir: str, format: str = "auto_quant") -> None:
        """Write the quantized checkpoint, with a record of what its weights need at inference and of the
        calibration data that were loaded for it (``quant_config.json``).

        The model stays as it is, with its online rotations. A disk-layerwise run has its results in the files of its
        layers instead, which are assembled.
        """
        if self.disk_ctx is None:
            from auto_quant.export import export_model

            export_model(self.model, output_dir, format=format, quant_config=self.quant_config)
            self._record_calibration(output_dir)
            return
        if self.disk_ctx.save_dir is None:
            raise RuntimeError("Nothing to export: this disk-layerwise run was not given a save_dir to keep its layers in.")
        from auto_quant.modeling.disk_layerwise import assemble_hf_checkpoint

        assemble_hf_checkpoint(
            self.disk_ctx.model_path, self.disk_ctx.save_dir, output_dir, format=format, quant_config=self.quant_config
        )
        self._record_calibration(output_dir)

    def _record_calibration(self, output_dir: str) -> None:
        from auto_quant.algorithms.transforms.rotation.record import update_settings

        if self._calibrated_on is not None:
            update_settings(output_dir, calibration=self._calibrated_on)
