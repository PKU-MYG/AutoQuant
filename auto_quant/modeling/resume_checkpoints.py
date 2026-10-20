"""Resume checkpoints of disk-layerwise runs: activation files and committed generations.

A *generation* is a resume boundary ``b`` (after block ``b``) that every rank
reached: the layer checkpoints ``0..b`` exist and, when the algorithm
consumes activations, every rank's activation file for ``b`` is complete.
Rank 0 records generations in ``checkpoint_manifest.json`` (next to
``layers/`` and ``activations/``) only after all ranks have published their
files, so a boundary that some rank never finished is never committed.

Resume walks the committed generations from the newest, validates each one
on every rank (files, sizes, attempt tokens, checksums, the driver's shape /
sample / run-identity checks) and agrees on the newest boundary that is valid
everywhere. Activation files are pruned only after that agreement, and during
a run only after the manifest commit, so the last committed boundary is never
deleted before its successor is durable.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import torch

from auto_quant.utils import tensor_stream
from auto_quant.utils.atomic_io import atomic_write_json

logger = logging.getLogger("auto_quant")

MANIFEST_NAME = "checkpoint_manifest.json"
MANIFEST_FORMAT = "autoquant-disk-layerwise-manifest-v1"

# Per-boundary validation outcome, all-reduced with MIN across ranks.
STATUS_FATAL = 0  # the checkpoint belongs to an incompatible run: stop
STATUS_RETRY = 1  # incomplete / corrupt: try an older committed boundary
STATUS_OK = 2


class ManifestError(RuntimeError):
    """The generation manifest exists but cannot be used."""


@dataclass
class Problem:
    """One reason a resume boundary cannot be used on this rank."""

    message: str
    fatal: bool = False


Validator = Callable[[int, "ActivationCheckpoint"], list]


class ActivationCheckpoint:
    """One rank's activation banks saved after a block.

    Opening reads only the header (stream format) or maps the legacy
    ``torch.save`` payload lazily; tensor data is copied into the caller's
    banks on demand through a bounded staging buffer.
    """

    def __init__(self, path: Optional[Path], header: dict, *, meta=None, payload=None):
        self.path = Path(path) if path is not None else None
        self.header = header
        self._meta = meta
        self._payload = payload

    @classmethod
    def open(cls, path: str | Path) -> "ActivationCheckpoint":
        path = Path(path)
        try:
            meta = tensor_stream.read_tensor_meta(path)
        except tensor_stream.TensorFileError:
            if path.suffix != ".pt":
                raise
            return cls.from_payload(_load_legacy_payload(path), path)
        return cls(path, dict(meta["header"]), meta=meta)

    @classmethod
    def from_payload(cls, payload: dict, path: str | Path | None = None) -> "ActivationCheckpoint":
        """Wrap a legacy ``torch.save`` payload (``inps`` / ``fp_inps`` tensors + metadata)."""
        if not isinstance(payload, dict):
            raise RuntimeError(f"Activation checkpoint {path} is not a dict payload.")
        header = {k: v for k, v in payload.items() if k not in ("inps", "fp_inps")}
        return cls(path, header, payload=payload)

    @property
    def is_legacy(self) -> bool:
        return self._payload is not None

    def get(self, key: str, default=None):
        return self.header.get(key, default)

    def tensor_info(self, name: str):
        """``None`` if absent, else ``(shape, dtype)``; ``dtype`` is ``None`` for non-tensors."""
        if self._payload is not None:
            value = self._payload.get(name)
            if value is None:
                return None
            if not torch.is_tensor(value):
                return (None, None)
            return tuple(value.shape), value.dtype
        return tensor_stream.tensor_spec(self._meta, name)

    def copy_into_(self, name: str, dest: torch.Tensor, *, chunk_bytes: int) -> torch.Tensor:
        if self._payload is not None:
            return dest.copy_(self._payload[name].to(device=dest.device, dtype=dest.dtype))
        return tensor_stream.read_tensor_into_(self.path, self._meta, name, dest, chunk_bytes=chunk_bytes)

    def read(self, name: str) -> Optional[torch.Tensor]:
        """Materialize tensor ``name`` on CPU (``None`` if absent)."""
        if self._payload is not None:
            return self._payload.get(name)
        if tensor_stream.tensor_spec(self._meta, name) is None:
            return None
        return tensor_stream.read_tensor(self.path, self._meta, name)

    def verify(self, *, chunk_bytes: int) -> None:
        """Check stored checksums (legacy payloads carry none)."""
        if self._meta is not None:
            tensor_stream.verify_tensor_file(self.path, self._meta, chunk_bytes=chunk_bytes)


def _load_legacy_payload(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except RuntimeError:
        # Files from the legacy (non-zip) serialization cannot be memory-mapped.
        return torch.load(path, map_location="cpu", weights_only=False)


def read_layer_header(path: Path) -> tuple[Optional[int], Optional[str]]:
    """``(layer_index, attempt)`` of a layer checkpoint (tensors are mapped, not read)."""
    blob = _load_legacy_payload(path)
    if not isinstance(blob, dict):
        return None, None
    return blob.get("layer_index"), blob.get("attempt")


def read_layer_attempt(path: Path) -> Optional[str]:
    """Attempt token stored in a layer checkpoint (tensors are mapped, not read)."""
    return read_layer_header(path)[1]


#: ``Generation.attempt`` of boundaries adopted from a directory written before
#: manifests existed; their activation files carry no attempt token.
LEGACY_ATTEMPT = "legacy"


@dataclass
class Generation:
    """A committed resume boundary."""

    boundary: int
    attempt: str
    activations: Optional[list] = None  # per rank: {"rank", "file", "bytes"}
    final: bool = False

    @property
    def file_attempt(self) -> Optional[str]:
        """Attempt token the generation's activation files must carry (``None``: legacy files)."""
        return None if self.attempt == LEGACY_ATTEMPT else self.attempt

    def entry_for(self, rank: int) -> Optional[dict]:
        for entry in self.activations or ():
            if entry.get("rank") == rank:
                return entry
        return None

    def to_json(self) -> dict:
        return {
            "boundary": self.boundary,
            "attempt": self.attempt,
            "activations": self.activations,
            "final": self.final,
        }

    @classmethod
    def from_json(cls, raw: dict) -> "Generation":
        return cls(
            boundary=int(raw["boundary"]),
            attempt=str(raw.get("attempt") or ""),
            activations=raw.get("activations"),
            final=bool(raw.get("final", False)),
        )


@dataclass
class Manifest:
    """Rank 0's record of committed generations and the layer files they cover."""

    run_identity: Optional[dict]
    world_size: int
    needs_activations: bool
    layers: dict = field(default_factory=dict)  # str(index) -> {"file", "bytes", "attempt"}
    generations: list = field(default_factory=list)  # oldest first

    def to_json(self) -> dict:
        return {
            "format": MANIFEST_FORMAT,
            "run_identity": self.run_identity,
            "world_size": self.world_size,
            "needs_activations": self.needs_activations,
            "layers": self.layers,
            "generations": [g.to_json() for g in self.generations],
        }

    @classmethod
    def from_json(cls, raw: dict) -> "Manifest":
        if raw.get("format") != MANIFEST_FORMAT:
            raise ManifestError(f"unsupported manifest format {raw.get('format')!r}")
        return cls(
            run_identity=raw.get("run_identity"),
            world_size=int(raw.get("world_size", 1)),
            needs_activations=bool(raw.get("needs_activations", True)),
            layers=dict(raw.get("layers") or {}),
            generations=[Generation.from_json(g) for g in raw.get("generations") or ()],
        )

    def generation(self, boundary: int) -> Optional[Generation]:
        for gen in self.generations:
            if gen.boundary == boundary:
                return gen
        return None

    def commit(self, gen: Generation, keep: int) -> None:
        """Append ``gen``, superseding later boundaries, and keep the newest ``keep``."""
        kept = [g for g in self.generations if g.boundary < gen.boundary]
        kept.append(gen)
        self.generations = kept[-keep:]

    def truncate(self, boundary: int, keep: int) -> None:
        """Forget generations and layer records after ``boundary`` (resume adoption)."""
        self.generations = [g for g in self.generations if g.boundary <= boundary][-keep:] if boundary >= 0 else []
        self.layers = {k: v for k, v in self.layers.items() if int(k) <= boundary}


def read_manifest(path: Path) -> Optional[Manifest]:
    """The manifest at ``path``, ``None`` if absent; raises :class:`ManifestError` if unusable."""
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ManifestError(f"cannot read {path}: {exc}") from exc
    return Manifest.from_json(raw)


def write_manifest(path: Path, manifest: Manifest, *, durable: bool) -> None:
    atomic_write_json(manifest.to_json(), path, durable=durable)


def _identity_version(identity: dict) -> int:
    try:
        return int(identity.get("version", 0))
    except (TypeError, ValueError):
        return 0


def identity_changes(saved: Optional[dict], current: Optional[dict]) -> list[str]:
    """Names of identity fields that differ (empty when equal or either is unknown).

    An identity written by an older release (lower ``version``) lacks the
    fields added since; only the fields both record are compared, and
    :func:`unverified_identity_fields` names the rest so callers can warn.
    """
    if saved is None or current is None:
        return []
    keys = set(saved) | set(current)
    if _identity_version(saved) < _identity_version(current):
        keys = (set(saved) & set(current)) - {"version"}
    return sorted(key for key in keys if saved.get(key) != current.get(key))


def unverified_identity_fields(saved: Optional[dict], current: Optional[dict]) -> list[str]:
    """Fields of ``current`` that an older ``saved`` identity cannot confirm."""
    if saved is None or current is None or _identity_version(saved) >= _identity_version(current):
        return []
    return sorted(set(current) - set(saved))


def worst_status(problems: list) -> int:
    if any(p.fatal for p in problems):
        return STATUS_FATAL
    return STATUS_RETRY if problems else STATUS_OK
