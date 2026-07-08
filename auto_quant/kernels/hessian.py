# Hessian utilities for GPTQ / GPTAQ block quantization.
#
# ``GPTQ_HESSIAN_USE_CPU`` (default ``auto``):
#   * ``auto`` / ``1``: Cholesky + GPTAQ ``P`` on CPU when cols are wide.
#   * ``0``: everything on GPU.

from __future__ import annotations

import gc
import logging
import os

import torch

_DEFAULT_HESSIAN_CPU_MIN_COLS = 16384


def cleanup_memory(verbos: bool = False) -> None:
    """Free Python and CUDA cached memory between blocks."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _hessian_cpu_mode() -> str:
    v = os.environ.get("GPTQ_HESSIAN_USE_CPU", "auto").strip().lower()
    if v in ("0", "false", "no", "off"):
        return "off"
    return "on"


def hessian_workspace_on_cpu(cols: int, dev: torch.device, nbytes: int | None = None) -> bool:
    """Whether ``cols×cols`` Hessian workspaces should use CPU."""
    if _hessian_cpu_mode() == "off":
        return False
    min_cols_cpu = int(
        os.environ.get("GPTQ_HESSIAN_CPU_MIN_COLS", str(_DEFAULT_HESSIAN_CPU_MIN_COLS))
    )
    gpu_max_bytes = int(
        os.environ.get("GPTQ_HESSIAN_GPU_MAX_BYTES", str(2 * 1024 * 1024 * 1024))
    )
    if nbytes is None:
        nbytes = cols * cols * 4
    return cols >= min_cols_cpu or (dev.type == "cuda" and nbytes > gpu_max_bytes)


def hessian_storage_device(cols: int, dev: torch.device) -> torch.device:
    """Device for ``H`` / ``dXXT`` during calibration accumulation."""
    if hessian_workspace_on_cpu(cols, dev):
        return torch.device("cpu")
    return dev


def cholesky_inverse_hessian(H: torch.Tensor, *, dev: torch.device) -> torch.Tensor:
    """Upper Cholesky factor of ``H^{-1}`` after damping on the diagonal of ``H``."""
    cols = H.shape[0]
    nbytes = H.numel() * H.element_size()
    use_cpu = hessian_workspace_on_cpu(cols, dev, nbytes)
    work = torch.device("cpu") if use_cpu else dev
    if H.device != work:
        if use_cpu:
            logging.info(
                "Hessian Cholesky %dx%d (%.2f GiB) on CPU (cols>=%s)",
                cols,
                cols,
                nbytes / (1024**3),
                os.environ.get(
                    "GPTQ_HESSIAN_CPU_MIN_COLS", str(_DEFAULT_HESSIAN_CPU_MIN_COLS)
                ),
            )
        H = H.to(work)

    H = torch.linalg.cholesky(H)
    H = torch.cholesky_inverse(H)
    H = torch.linalg.cholesky(H, upper=True)
    # CUDA's batched Cholesky does not always raise ``LinAlgError`` for
    # ill-conditioned / borderline-PD matrices; it can silently return a factor
    # containing NaN/Inf.  Surface that as a ``LinAlgError`` so the caller's
    # damping-retry loop treats it like a failed factorization and adds more
    # damping (instead of breaking out with a poisoned inverse Hessian).
    if not torch.isfinite(H).all():
        raise torch.linalg.LinAlgError(
            "cholesky_inverse_hessian produced a non-finite factor "
            "(ill-conditioned Hessian); increase damping."
        )
    if not use_cpu and H.device != dev:
        H = H.to(dev)
    return H


def gptaq_build_correction_P(
    dXXT: torch.Tensor,
    Hinv: torch.Tensor,
    alpha: float,
    *,
    dev: torch.device,
    cols: int,
) -> torch.Tensor:
    """``P = alpha * triu(dXXT @ Hinv.T, 1) @ Hinv`` (CPU for wide layers when auto)."""
    nbytes = cols * cols * dXXT.element_size()
    use_cpu = hessian_workspace_on_cpu(cols, dev, nbytes)
    if use_cpu:
        if dXXT.is_cuda:
            dXXT = dXXT.cpu()
        if Hinv.is_cuda:
            Hinv = Hinv.cpu()
        logging.info(
            "GPTAQ correction P %dx%d (%.2f GiB) on CPU",
            cols,
            cols,
            nbytes / (1024**3),
        )
        return alpha * ((dXXT @ Hinv.T).triu_(diagonal=1)) @ Hinv
    dXXT = dXXT.to(dev)
    Hinv = Hinv.to(dev)
    return alpha * ((dXXT @ Hinv.T).triu_(diagonal=1)) @ Hinv


def hessian_block_on_dev(block: torch.Tensor, dev: torch.device) -> torch.Tensor:
    if block.device == dev:
        return block
    return block.to(dev, non_blocking=dev.type == "cuda")
