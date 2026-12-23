"""The n-gram tables of Qwen4's per-layer embedding (PLE), kept in host memory.

One decoder block owns a hashed bi- / tri-gram embedding table that is larger
than the rest of the model's weights (Qwen4-35B-A3B: 41 GB of 114 GB). A token
reads a handful of rows of it, and the official forward looks them up wherever
the table lives, so the table stays on the host while its block visits a GPU:

* disk-layerwise runs read the rows from the memory-mapped shards of the source
  checkpoint (:class:`ShardedNGramEmbedding`). The table is no parameter of the
  model then: it is neither hydrated nor saved with the block, and the export
  copies its shards verbatim;
* a model loaded in memory keeps its table as a parameter that ignores device
  moves (:class:`HostNGramEmbedding`).
"""

from __future__ import annotations

import mmap
from typing import Sequence

import torch
import torch.nn as nn


class HostNGramEmbedding(nn.Embedding):
    """An embedding table that stays where it is when its block is moved."""

    def _apply(self, fn, recurse=True):
        return self


class ShardedNGramEmbedding(nn.Module):
    """Rows of a table stored as consecutive shards (``[rows, dim]`` host tensors, usually memory-mapped).

    The rows of a text are scattered over the whole table, one seek each on a
    disk that has not been read yet. The first lookup therefore reads the
    shards once from front to back; from then on the page cache serves them,
    also for the other processes that map the same files.
    """

    def __init__(self, shards: Sequence[torch.Tensor]):
        super().__init__()
        self.shards = tuple(shards)
        self.ends = torch.tensor([shard.shape[0] for shard in self.shards]).cumsum(0)
        self.num_embeddings, self.embedding_dim = int(self.ends[-1]), self.shards[0].shape[1]
        # The official forward sends the ids to ``weight.device``.
        self.weight = torch.empty(0, self.embedding_dim, dtype=self.shards[0].dtype)
        self._cached = False

    def _read_in_order(self) -> None:
        for shard in self.shards:
            shard.reshape(-1).view(torch.uint8)[:: mmap.PAGESIZE].sum()
        self._cached = True

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if not self._cached:
            self._read_in_order()
        flat = ids.reshape(-1).to("cpu")
        rows = torch.empty((flat.numel(), self.embedding_dim), dtype=self.weight.dtype)
        shard_of = torch.bucketize(flat, self.ends, right=True)
        for index in shard_of.unique().tolist():
            at = (shard_of == index).nonzero(as_tuple=True)[0]
            start = int(self.ends[index]) - self.shards[index].shape[0]
            rows[at] = self.shards[index][flat[at] - start]
        return rows.reshape(*ids.shape, self.embedding_dim)

    def extra_repr(self) -> str:
        return f"{self.num_embeddings}, {self.embedding_dim}, shards={len(self.shards)}"


def _tables(model: nn.Module):
    """``(owner name, owner, table)`` of every n-gram table in ``model``."""
    for name, module in model.named_modules():
        table = getattr(module, "ngram_embedding", None)
        if isinstance(table, nn.Embedding):
            yield name, module, table


def _shard_keys(loader, name: str) -> list[str]:
    whole = loader.resolve(f"{name}.weight")
    if whole is not None:
        return [whole]
    keys = []
    while (key := loader.resolve(f"{name}.shard_{len(keys)}.weight")) is not None:
        keys.append(key)
    return keys


def stream_ngram_tables_(model: nn.Module, loader) -> int:
    """Read the n-gram tables of a ``meta`` model from the shards of ``loader``'s checkpoint; returns how many."""
    tables = list(_tables(model))
    for name, owner, table in tables:
        keys = _shard_keys(loader, f"{name}.ngram_embedding")
        if not keys:
            raise KeyError(f"the source checkpoint has no table for '{name}.ngram_embedding'.")
        sharded = ShardedNGramEmbedding([loader.load(key) for key in keys])
        if (sharded.num_embeddings, sharded.embedding_dim) != (table.num_embeddings, table.embedding_dim):
            raise ValueError(
                f"'{name}.ngram_embedding': {len(keys)} checkpoint shard(s) hold {sharded.num_embeddings} rows of "
                f"{sharded.embedding_dim}, the configuration asks for {table.num_embeddings} of {table.embedding_dim}."
            )
        owner.ngram_embedding = sharded
    return len(tables)


def pin_ngram_tables_(model: nn.Module) -> int:
    """Make the n-gram tables of a loaded model ignore device moves; returns how many are pinned to the host."""
    pinned = 0
    for _name, _owner, table in _tables(model):
        if table.weight.device.type == "cpu":
            table.__class__ = HostNGramEmbedding
            pinned += 1
    return pinned
