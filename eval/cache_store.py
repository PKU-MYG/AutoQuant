"""Versioned, validated entries for derived evaluation caches.

Token encodings, FP reference hidden states and the reference ``lm_head`` are
derived artifacts: an entry is ``{"format", "meta", <payload_key>: value}``,
published atomically through a unique temporary file (concurrent writers of
one key never consume each other's file; readers see a complete entry or
none). Loading checks ``format`` and ``meta``; a missing, unreadable, legacy or
mismatched entry is a cache miss, reported with a diagnostic, and the caller
rebuilds it.

:func:`load_or_build` additionally serializes builders of one key across
processes with an advisory ``flock`` on ``.<entry>.lock`` beside the entry:
the first builder computes and publishes it, later ones wait and load the
published entry instead of recomputing. The kernel drops the lock when its
holder exits, so a crashed builder never blocks others; where ``flock`` is
unavailable (Windows, some network filesystems) builders proceed unlocked
and the last complete write wins.

Resume checkpoints are not derived caches: they use the stricter validation
in :mod:`auto_quant.modeling.disk_layerwise` / the calibration driver.
"""

from __future__ import annotations

import hashlib
import json
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

import torch

from auto_quant.utils.atomic_io import atomic_torch_save

logger = logging.getLogger("auto_quant.eval")


def digest(obj: Any) -> str:
    """SHA-256 of a JSON-serializable identity (keys sorted)."""
    blob = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_entry(
    path: Path,
    *,
    fmt: str,
    meta: dict[str, Any],
    payload_key: str,
    weights_only: bool = False,
    quiet: bool = False,
):
    """Return the payload stored at ``path`` for ``(fmt, meta)``, else ``None``."""
    path = Path(path)
    warn = logger.debug if quiet else logger.warning
    if not path.is_file():
        return None
    try:
        blob = torch.load(path, map_location="cpu", weights_only=weights_only)
    except Exception as exc:  # noqa: BLE001 - any unreadable entry is a miss
        warn("Ignoring unreadable cache entry %s (%s); rebuilding.", path, exc)
        return None
    if not isinstance(blob, dict) or blob.get("format") != fmt:
        warn(
            "Cache entry %s was written by another release (format %r, expected %r); "
            "rebuilding.",
            path,
            blob.get("format") if isinstance(blob, dict) else type(blob).__name__,
            fmt,
        )
        return None
    if blob.get("meta") != meta or payload_key not in blob:
        warn("Cache entry %s does not match this request; rebuilding.", path)
        return None
    return blob[payload_key]


def save_entry(
    path: Path,
    *,
    fmt: str,
    meta: dict[str, Any],
    payload_key: str,
    payload,
) -> Path:
    """Atomically publish ``payload`` at ``path`` with its identity metadata."""
    return atomic_torch_save({"format": fmt, "meta": meta, payload_key: payload}, path)


def lock_path(path: Path) -> Path:
    path = Path(path)
    return path.parent / f".{path.name}.lock"


@contextmanager
def build_lock(path: Path):
    """Hold the exclusive build lock of the cache entry ``path``.

    Yields ``True`` when the lock is held, ``False`` when locking is
    unavailable and the caller proceeds unlocked.
    """
    handle = None
    locked = False
    if fcntl is not None:
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            handle = open(lock_path(path), "a+b")
        except OSError as exc:
            logger.warning("Cannot open build lock for %s (%s); building unlocked.", path, exc)
    try:
        if handle is not None:
            try:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    logger.info("Waiting for a concurrent builder of %s ...", path)
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                locked = True
            except OSError as exc:  # e.g. ENOLCK on some network filesystems
                logger.warning("Cannot lock %s (%s); building unlocked.", path, exc)
        yield locked
    finally:
        if handle is not None:
            if locked:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()


def load_or_build(
    path: Path,
    *,
    fmt: str,
    meta: dict[str, Any],
    payload_key: str,
    build: Callable[[], Any],
    weights_only: bool = False,
) -> tuple[Any, bool]:
    """Return ``(payload, loaded)``: the valid entry at ``path``, or one built once.

    On a miss the build lock is taken and the entry re-read, so when another
    process built it meanwhile it is loaded rather than recomputed; otherwise
    ``build()`` runs and its result is published before the lock is released.
    """
    payload = load_entry(path, fmt=fmt, meta=meta, payload_key=payload_key, weights_only=weights_only)
    if payload is not None:
        return payload, True
    with build_lock(path):
        payload = load_entry(
            path, fmt=fmt, meta=meta, payload_key=payload_key, weights_only=weights_only, quiet=True
        )
        if payload is not None:
            return payload, True
        payload = build()
        save_entry(path, fmt=fmt, meta=meta, payload_key=payload_key, payload=payload)
    return payload, False
