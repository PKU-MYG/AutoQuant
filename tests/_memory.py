"""Measure tensor storage allocated inside a block of code (CPU tests).

``LiveTensorBytes`` is a dispatch mode that records every distinct storage
created by an operator inside it and tracks how many of those bytes are
still alive after each operator. ``peak`` is therefore the maximum
simultaneously live allocation made inside the block: views share their
storage and are counted once, tensors created before the block are not
counted, and allocator rounding / fragmentation is not modelled.
"""

from __future__ import annotations

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves


class LiveTensorBytes(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self._live: dict[int, tuple[StorageWeakRef, int]] = {}
        self.peak = 0

    def live(self) -> int:
        total = 0
        for key, (ref, nbytes) in list(self._live.items()):
            if ref.expired():
                del self._live[key]
            else:
                total += nbytes
        return total

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        # In-place / ``out=`` / view results alias an input: not a new allocation.
        inputs = {
            t.untyped_storage().data_ptr()
            for t in tree_leaves((args, kwargs))
            if isinstance(t, torch.Tensor) and t.device.type != "meta"
        }
        out = func(*args, **kwargs)
        for tensor in tree_leaves(out):
            if not isinstance(tensor, torch.Tensor) or tensor.device.type == "meta":
                continue
            storage = tensor.untyped_storage()
            key = storage.data_ptr()
            if key in inputs:
                continue
            if key and (key not in self._live or self._live[key][0].expired()):
                self._live[key] = (StorageWeakRef(storage), storage.nbytes())
        self.peak = max(self.peak, self.live())
        return out
