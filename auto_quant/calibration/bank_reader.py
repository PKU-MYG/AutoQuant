"""Batches of an activation bank on the GPU: the next one travels while the GPU works on this one.

A pass over the calibration data reads a bank front to back, some windows at a time. From page-locked host memory
(:mod:`auto_quant.utils.host_memory`) the copy of the windows that follow can run beside the computation, on a stream
of its own. Which windows follow is a guess: as many as in this batch, right behind it, and only once a caller has asked
for two batches in a row. A batch guessed wrong, or written since, is read again: every caller gets what a plain copy
gives. The guess costs the memory of one more batch; it is not made where that would be scarce.
"""

from __future__ import annotations

import os
import weakref
from dataclasses import dataclass

import torch

PREFETCH_ENV = "AUTOQUANT_PREFETCH"

#: A batch is fetched ahead if this many more of its size would fit on the device.
_ROOM = 6


@dataclass
class _Ahead:
    first: int
    stop: int
    batch: torch.Tensor
    #: The rows on the host: their memory must not go back to the system, nor to another bank, before ``copied``.
    source: torch.Tensor
    copied: torch.cuda.Event


class _Reading:
    """How far one bank has been read, and what is on its way."""

    def __init__(self, bank: torch.Tensor):
        self.bank = weakref.ref(bank)
        self.pinned = bank.is_pinned()
        self.stop = -1  # the row behind the last batch
        self.room = False
        self.ahead: _Ahead | None = None


def _room_for(device: torch.device, size: int) -> bool:
    """Whether ``_ROOM`` batches of ``size`` bytes could still be allocated by this process."""
    free, total = torch.cuda.mem_get_info(device)
    reserved, allocated = torch.cuda.memory_reserved(device), torch.cuda.memory_allocated(device)
    limit = getattr(torch.cuda, "get_per_process_memory_fraction", lambda _device: 1.0)(device) * total
    return min(free + reserved, limit) - allocated >= _ROOM * size


class BankReader:
    """Reads rows of host banks onto a GPU, one batch ahead."""

    def __init__(self):
        self._banks: dict[int, _Reading] = {}
        self._streams: dict[torch.device, torch.cuda.Stream] = {}
        #: ``(source, copied)`` of copies that may still be running.
        self._under_way: list[tuple[torch.Tensor, torch.cuda.Event]] = []
        #: Batches that were on the device when they were asked for.
        self.hits = 0

    @staticmethod
    def enabled() -> bool:
        value = os.environ.get(PREFETCH_ENV, "1").strip()
        if value not in ("0", "1"):
            raise ValueError(f"{PREFETCH_ENV} must be 0 or 1; got {value!r}")
        return value == "1"

    def read(self, bank: torch.Tensor, rows: slice, device: torch.device) -> torch.Tensor:
        """``bank[rows]`` as a tensor of its own on ``device``."""
        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())
        self._under_way = [(source, copied) for source, copied in self._under_way if not copied.query()]
        reading = self._banks.get(id(bank))
        if reading is None or reading.bank() is not bank:
            for key in [key for key, state in self._banks.items() if state.bank() is None or key == id(bank)]:
                self._take(self._banks.pop(key))
            reading = self._banks[id(bank)] = _Reading(bank)
        ahead = self._take(reading)
        follows, reading.stop = reading.stop == rows.start, rows.stop
        if ahead is not None and (ahead.first, ahead.stop) == (rows.start, rows.stop) and ahead.batch.device == device:
            batch = ahead.batch
            self.hits += 1
        else:
            batch = bank[rows].to(device)
            size = batch.numel() * batch.element_size()
            reading.room = reading.pinned and self.enabled() and _room_for(device, size)
        if follows and reading.room and rows.stop < bank.shape[0]:
            reading.ahead = self._fetch(bank, rows.stop, min(2 * rows.stop - rows.start, bank.shape[0]), device)
        return batch

    def written(self, bank: torch.Tensor, rows: slice) -> None:
        """The caller is about to write ``bank[rows]``."""
        reading = self._banks.get(id(bank))
        if reading is None or reading.ahead is None:
            return
        ahead = reading.ahead
        if ahead.first < rows.stop and rows.start < ahead.stop:
            ahead.copied.synchronize()
            reading.ahead = None

    def _take(self, reading: _Reading) -> _Ahead | None:
        """What is on its way for ``reading``, also if nobody wants it: usable, or free, once the copy is done."""
        ahead, reading.ahead = reading.ahead, None
        if ahead is not None:
            torch.cuda.current_stream(ahead.batch.device).wait_event(ahead.copied)
            self._under_way.append((ahead.source, ahead.copied))
        return ahead

    def close(self) -> None:
        """Forget all banks, once the copies from them are done."""
        for reading in self._banks.values():
            self._take(reading)
        for _source, copied in self._under_way:
            copied.synchronize()
        self._banks, self._under_way = {}, []

    def _fetch(self, bank, first: int, stop: int, device: torch.device) -> _Ahead | None:
        stream = self._streams.get(device)
        if stream is None:
            stream = self._streams[device] = torch.cuda.Stream(device)
        source = bank[first:stop]
        try:
            batch = torch.empty(source.shape, dtype=source.dtype, device=device)
        except torch.OutOfMemoryError:
            return None
        # The memory may just have been given back by work that is still queued on the current stream.
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            batch.copy_(source, non_blocking=True)
        return _Ahead(first, stop, batch, source, stream.record_event())
