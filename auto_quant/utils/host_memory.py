"""Host memory for the calibration's activation banks."""

from __future__ import annotations

import ctypes
import mmap
import os
import sys
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import torch

#: ``AUTOQUANT_PIN_BANKS``: ``auto`` (default; within the limits below), ``0`` (never) or ``1`` (whatever the limits say).
PIN_ENV = "AUTOQUANT_PIN_BANKS"
#: Smallest bank worth pinning.
_MIN_PINNED = 1 << 20
#: How much larger the memory given to a bank may be than the bank.
_MAX_ROUNDING = 1.125
#: Share of the host's memory that pinning leaves available to others.
_LEFT_AVAILABLE = 0.25
#: Threads that touch new memory, and the bytes each of them takes at a time.
_TOUCHING, _TOUCHED = 8, 1 << 26
_REGISTER_PORTABLE = 1  # cudaHostRegisterPortable

_MADV_HUGEPAGE, _MADV_NOHUGEPAGE = 14, 15  # linux/mman.h
_MIN_BYTES = 1 << 24
_HUGE_PAGE = 1 << 21

#: Seconds per huge page, over all pages of a bank, that faster copies are worth. Clearing 2 MiB takes well below a
#: millisecond, but where the memory of the host is fragmented the kernel compacts it inside the page fault: 80 ms per page
#: were seen, many minutes per bank.
_SLOWEST_PAGE = 8e-3
#: Seconds per page (mean of a few in a row) at which the rest of a bank is given up at once.
_HOPELESS_PAGE = 40e-3
#: Seconds without another attempt after huge pages were that slow.
_PAUSE = 600.0
_paused_until = float("-inf")


def _ask_for_huge_pages(tensor: torch.Tensor) -> bool:
    """Back the uninitialized ``tensor`` with huge pages; False where it got none, or not all of them in time.

    The pages are touched here, a few at a time, so that the rest can become ordinary ones when they come too slowly.
    """
    global _paused_until
    if not sys.platform.startswith("linux") or time.monotonic() < _paused_until:
        return False
    page = mmap.PAGESIZE
    start = -(-tensor.data_ptr() // page) * page
    stop = (tensor.data_ptr() + tensor.numel() * tensor.element_size()) // page * page
    try:
        madvise = ctypes.CDLL(None, use_errno=True).madvise
    except (OSError, AttributeError):
        return False
    madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    if stop <= start or madvise(start, stop - start, _MADV_HUGEPAGE) != 0:
        return False
    pages = range(-(-start // _HUGE_PAGE) * _HUGE_PAGE, stop, _HUGE_PAGE)
    first = time.perf_counter()
    for few in (pages[at : at + 8] for at in range(0, len(pages), 8)):
        began = time.perf_counter()
        for address in few:
            ctypes.memset(address, 0, 1)
        now = time.perf_counter()
        if now - first > _SLOWEST_PAGE * len(pages) or now - began > _HOPELESS_PAGE * len(few):
            rest = min(few[-1] + _HUGE_PAGE, stop)
            if rest < stop:
                madvise(rest, stop - rest, _MADV_NOHUGEPAGE)
            _paused_until = time.monotonic() + _PAUSE
            return rest >= stop
    return True


def _memory() -> tuple[int, int]:
    """``(total, available)`` bytes of the host; zeros where the kernel does not say."""
    try:
        with open("/proc/meminfo") as f:
            fields = dict(line.split(":", 1) for line in f)
        return tuple(int(fields[key].split()[0]) * 1024 for key in ("MemTotal", "MemAvailable"))
    except (OSError, KeyError, ValueError):
        return 0, 0


def _touch(memory: torch.Tensor) -> None:
    """Fault in the pages of uninitialized ``memory`` (bytes), several threads at a time."""
    def write(first: int) -> None:
        memory[first : first + _TOUCHED : mmap.PAGESIZE] = 0

    pieces = range(0, memory.numel(), _TOUCHED)
    if len(pieces) < 2:
        write(0)
        return
    with ThreadPoolExecutor(min(_TOUCHING, len(pieces), os.cpu_count() or 1)) as threads:
        list(threads.map(write, pieces))


def _unregister(pages: mmap.mmap, address: int, device: torch.device) -> None:
    """Unlock ``pages``, which stay mapped until this returns."""
    with torch.cuda.device(device):
        torch.cuda.cudart().cudaHostUnregister(address)


class _PinnedPool:
    """Page-locked host memory, given out again once no tensor uses it.

    The driver's own page-locked allocation touches the pages in one thread: 0.2 to 1.3 GiB/s were seen beside other jobs.
    Memory touched by several threads first and registered then is ready at about 3 GiB/s.

    A slab is unlocked and unmapped when its last tensor is gone. The pool's own reference keeps it for the next bank.
    """

    def __init__(self):
        #: ``(bytes, use count of their storage while nobody else holds it)``.
        self._slabs: list[tuple[torch.Tensor, int]] = []
        self._lock = threading.Lock()

    @staticmethod
    def _uses(slab: torch.Tensor) -> int:
        return torch._C._storage_Use_Count(slab.untyped_storage()._cdata)

    @staticmethod
    def _register(size: int, device: torch.device) -> torch.Tensor | None:
        """``size`` new page-locked bytes; ``None`` where the system or the driver has no more."""
        try:
            # Pages of its own: a page cannot be registered twice.
            pages = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            memory = (ctypes.c_ubyte * size).from_buffer(pages)  # what the storage of the slab keeps alive
            slab = torch.frombuffer(memory, dtype=torch.uint8)
            _touch(slab)
            runtime = torch.cuda.cudart()
            with torch.cuda.device(device):  # not the current one, where this process may have no context yet
                done = runtime.cudaHostRegister(slab.data_ptr(), size, _REGISTER_PORTABLE) == runtime.cudaError.success
        except (OSError, RuntimeError):
            return None
        if not done:
            return None
        weakref.finalize(memory, _unregister, pages, slab.data_ptr(), device).atexit = False
        return slab

    def take(self, size: int, may_grow, device: torch.device) -> torch.Tensor | None:
        """``size`` bytes for copies to and from ``device``; new ones only if ``may_grow(size)``, if need be after the
        unused ones were given back."""
        with self._lock:
            unused = [slab for slab, idle in self._slabs if size <= slab.numel() <= _MAX_ROUNDING * size and self._uses(slab) <= idle]
            if unused:
                return min(unused, key=torch.Tensor.numel)[:size]
            if not may_grow(size):
                self._slabs = [(slab, idle) for slab, idle in self._slabs if self._uses(slab) > idle]
                if not may_grow(size):
                    return None
            slab = self._register(size, device)
            if slab is None:
                return None
            self._slabs.append((slab, self._uses(slab)))
            return slab[:size]

    def release(self) -> None:
        """Keep nothing for another bank: what no tensor uses goes back to the system now, the rest with its last tensor."""
        with self._lock:
            self._slabs = []


_POOL = _PinnedPool()


def release_unused() -> None:
    """Return the page-locked memory to the system: now, or as soon as the last tensor in it is gone."""
    _POOL.release()


def _pinned(shape: tuple, dtype: torch.dtype, near) -> torch.Tensor | None:
    """A page-locked tensor, or ``None`` where ordinary memory is the better choice."""
    mode = os.environ.get(PIN_ENV, "").strip().lower() or "auto"
    if mode not in ("auto", "0", "1"):
        raise ValueError(f"{PIN_ENV} must be auto, 0 or 1; got {mode!r}")
    size = torch.Size(shape).numel() * dtype.itemsize
    near = torch.device("cpu" if near is None else near)
    if mode == "0" or size < _MIN_PINNED or near.type != "cuda" or not sys.platform.startswith("linux"):
        return None

    def may_grow(more: int) -> bool:
        total, available = _memory()
        return mode == "1" or available - more >= _LEFT_AVAILABLE * total > 0

    memory = _POOL.take(size, may_grow, near)
    return None if memory is None else memory.view(dtype).view(shape)


def host_bank(shape, dtype: torch.dtype, device="cpu", *, near=None) -> torch.Tensor:
    """``torch.empty`` for an activation bank whose batches keep crossing to the GPU ``near`` and back.

    For every copy the CUDA driver pins the pages it touches, which takes several
    times as long as the copy where they are 4 KiB each. A bank on the host is
    therefore page-locked from the start: beside other jobs on the same card
    128 MiB went to it in 17 instead of 35 ms and came back in 22 instead of
    128 ms, on a card with heavy traffic in 100 instead of 306 and 73 instead of
    243 ms. What a block frees is kept for the next one (:class:`_PinnedPool`),
    so nothing may write into it while a copy from it is still under way. Where
    pinning would take too much of the host's memory, the bank asks for
    transparent huge pages, which help almost as much; where it gets none, it is
    ordinary memory.
    """
    shape = tuple(shape)
    if torch.device(device).type == "cpu":
        bank = _pinned(shape, dtype, near)
        if bank is not None:
            return bank
    bank = torch.empty(shape, dtype=dtype, device=device)
    if bank.device.type == "cpu" and bank.numel() * bank.element_size() >= _MIN_BYTES:
        _ask_for_huge_pages(bank)
    return bank


def stored_copy(tensor: torch.Tensor, device) -> torch.Tensor:
    """``tensor.to(device)``, where a copy that leaves the GPU for the host is a :func:`host_bank`."""
    if tensor.device.type == "cpu" or torch.device(device).type != "cpu":
        return tensor.to(device)
    return host_bank(tensor.shape, tensor.dtype, near=tensor.device).copy_(tensor)
