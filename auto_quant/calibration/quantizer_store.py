"""Run-level registry of solved weight quantizers.

In-memory runs keep every quantizer live (the drivers return a plain
``dict``). Disk-layerwise runs already write each block's quantizers into its
layer checkpoint, so after a block is committed its entries are replaced by
references to that file and loaded again only on access. Host memory then
holds the quantizers of the block being solved instead of growing with the
model (``8 / group_size`` bytes per quantized weight for compact groups).
"""

from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch


@dataclass(frozen=True)
class _LayerFileRef:
    path: Path
    key: str  # key inside the layer file's ``quantizers`` dict


def _flat_key(key: str) -> str:
    # Layer checkpoints store keys with OnlineHadamardLinear's ``.module.`` removed.
    return key.replace(".module.", ".")


class QuantizerStore(MutableMapping):
    """``{quantizer key: quantizer}`` whose committed layers may live on disk.

    Reading a persisted entry loads its layer file (memory-mapped; one file
    cached at a time) and returns the stored quantizer, so iterating the
    store visits layer files in order. Use :meth:`to_dict` to materialize
    everything explicitly.
    """

    def __init__(self) -> None:
        self._entries: dict[str, Any] = {}
        self._cached_path: Path | None = None
        self._cached: dict = {}

    def __getitem__(self, key: str):
        value = self._entries[key]
        if isinstance(value, _LayerFileRef):
            return self._load(value)
        return value

    def __setitem__(self, key: str, value) -> None:
        self._entries[key] = value

    def __delitem__(self, key: str) -> None:
        del self._entries[key]

    def __contains__(self, key) -> bool:  # without loading persisted entries
        return key in self._entries

    def __iter__(self):
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def _load(self, ref: _LayerFileRef):
        if ref.path != self._cached_path:
            if not ref.path.is_file():
                raise KeyError(
                    f"{ref.key}: its layer checkpoint {ref.path} is not readable from this "
                    "process (under data parallelism only rank 0 writes layer files)."
                )
            blob = torch.load(ref.path, map_location="cpu", weights_only=False, mmap=True)
            self._cached_path, self._cached = ref.path, blob.get("quantizers", {})
        try:
            return self._cached[ref.key]
        except KeyError:
            raise KeyError(f"{ref.key} is not stored in {ref.path}") from None

    def persist(self, keys: Iterable[str], path: str | Path) -> None:
        """Serve ``keys`` from the layer checkpoint at ``path`` from now on."""
        path = Path(path)
        for key in keys:
            if key in self._entries:
                self._entries[key] = _LayerFileRef(path, _flat_key(key))

    def adopt_layer_file(self, path: str | Path) -> None:
        """Register the quantizers of an already committed layer checkpoint."""
        path = Path(path)
        blob = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        for key in blob.get("quantizers", {}):
            self._entries.setdefault(key, _LayerFileRef(path, key))

    def persisted(self, key: str) -> bool:
        return isinstance(self._entries.get(key), _LayerFileRef)

    def live_count(self) -> int:
        return sum(not isinstance(v, _LayerFileRef) for v in self._entries.values())

    def to_dict(self) -> dict:
        return {key: self[key] for key in self._entries}

    def result(self):
        """What a driver returns: a plain ``dict`` unless entries live on disk."""
        if any(isinstance(v, _LayerFileRef) for v in self._entries.values()):
            return self
        return dict(self._entries)
