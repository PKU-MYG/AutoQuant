"""Explicit pytest skips for tests that need hardware this machine may lack.

The guarded tests keep an early return for direct ``python tests/...`` runs;
under pytest these markers report them as skipped instead of passed.
"""

from __future__ import annotations

import pytest
import torch


def _cuda_devices() -> int:
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


requires_cuda = pytest.mark.skipif(_cuda_devices() < 1, reason="needs a CUDA device")


def requires_cuda_devices(count: int):
    """Skip unless ``count`` CUDA devices (and NCCL) are available."""
    return pytest.mark.skipif(
        _cuda_devices() < count or not torch.distributed.is_nccl_available(),
        reason=f"needs {count} CUDA devices with NCCL",
    )
