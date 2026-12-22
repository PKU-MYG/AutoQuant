"""Host memory for the calibration's activation banks."""

from __future__ import annotations

import ctypes
import mmap
import sys

import torch

_MADV_HUGEPAGE = 14  # linux/mman.h
_MIN_BYTES = 1 << 24


def _ask_for_huge_pages(tensor: torch.Tensor) -> bool:
    """``madvise(MADV_HUGEPAGE)`` over the whole pages of ``tensor``; False where that is not possible."""
    if not sys.platform.startswith("linux"):
        return False
    page = mmap.PAGESIZE
    start = -(-tensor.data_ptr() // page) * page
    stop = (tensor.data_ptr() + tensor.numel() * tensor.element_size()) // page * page
    try:
        madvise = ctypes.CDLL(None, use_errno=True).madvise
    except (OSError, AttributeError):
        return False
    madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    return stop > start and madvise(start, stop - start, _MADV_HUGEPAGE) == 0


def host_bank(shape, dtype: torch.dtype, device="cpu") -> torch.Tensor:
    """``torch.empty`` for an activation bank whose batches keep crossing to a GPU and back.

    For every copy the CUDA driver pins the pages it touches. With 4 KiB pages
    that takes several times as long as the copy: 128 MB went to an RTX 4090 in
    60 ms and came back in 66 to 164 ms, against 9 and 16 to 24 ms with 2 MiB
    pages. A bank on the host therefore asks the kernel for transparent huge
    pages before its first use. Where it gets none, it is ordinary memory.
    """
    bank = torch.empty(tuple(shape), dtype=dtype, device=device)
    if bank.device.type == "cpu" and bank.numel() * bank.element_size() >= _MIN_BYTES:
        _ask_for_huge_pages(bank)
    return bank


def stored_copy(tensor: torch.Tensor, device) -> torch.Tensor:
    """``tensor.to(device)``, where a copy that leaves the GPU for the host is a :func:`host_bank`."""
    if tensor.device.type == "cpu" or torch.device(device).type != "cpu":
        return tensor.to(device)
    return host_bank(tensor.shape, tensor.dtype).copy_(tensor)
