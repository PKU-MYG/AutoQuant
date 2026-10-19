"""Atomic file publication shared by checkpoints and derived caches."""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch

# mkstemp creates owner-only files; published files should get the usual
# umask-derived mode instead (read once, at import, while single-threaded).
_UMASK = os.umask(0)
os.umask(_UMASK)


def checkpoint_fsync_enabled() -> bool:
    """Whether resume checkpoints are flushed to stable storage before publication.

    ``AUTOQUANT_CKPT_FSYNC=0`` disables it (faster on slow network filesystems;
    a process crash is still safe, a power loss may then lose the newest
    committed boundary).
    """
    return os.environ.get("AUTOQUANT_CKPT_FSYNC", "1").strip() not in ("0", "false", "False", "")


def _fsync_directory(directory: Path) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


@contextmanager
def atomic_write(path: str | Path, *, durable: bool = False):
    """Yield a binary file that is published at ``path`` only if the block succeeds.

    Each call writes its own temporary file in the destination directory, so
    concurrent writers of the same path never consume each other's file, and
    readers only ever see a complete payload. The temporary file is removed
    on failure. ``durable`` flushes the data (and the directory entry) to
    stable storage before and after the rename.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            os.fchmod(handle.fileno(), 0o666 & ~_UMASK)
            yield handle
            if durable:
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    if durable:
        _fsync_directory(path.parent)


def atomic_torch_save(obj, path: str | Path, *, durable: bool = False) -> Path:
    """``torch.save`` to ``path`` via a unique temporary file and atomic rename."""
    path = Path(path)
    with atomic_write(path, durable=durable) as handle:
        torch.save(obj, handle)
    return path


def atomic_write_json(obj, path: str | Path, *, durable: bool = False) -> Path:
    """Write ``obj`` as JSON to ``path`` via a unique temporary file and atomic rename."""
    path = Path(path)
    blob = json.dumps(obj, indent=1, sort_keys=True).encode("utf-8")
    with atomic_write(path, durable=durable) as handle:
        handle.write(blob)
    return path
