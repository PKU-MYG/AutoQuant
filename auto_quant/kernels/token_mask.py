"""Tokens that Phase-2 compensates nowhere from some projection on (``requant.token_mask=cumulative``).

A few calibration tokens carry most of the mismatch ``X_fp - X_q`` of a projection: massive activations that one of the
two streams holds at another position. Once such a token is off it stays off in the residual stream, so a projection
that leaves it out of its own target hands it on to the targets behind it. The cumulative mask keeps it out of all of
them:

* every projection group ranks the tokens of the whole calibration set by ``|x_fp - x_q|^2`` of its input and selects the
  largest ``requant.token_mask_ratio`` of them. Masked tokens take part in the ranking;
* tokens it selected, and those selected by an earlier dependency stage or block, have the target ``W x_q``: neither
  their own mismatch nor the incoming stream error of a residual writer is compensated. ``dXXT`` / ``cross`` and the row
  energies are those of this one target. ``H`` and the token count keep every token;
* the selection joins the mask when the stage is solved. No earlier projection is solved again.

Groups of one dependency stage see the same mask. A token is one position of one calibration window, and of equally large
mismatches the one of the lower ``window * seqlen + position`` counts as larger, so the selection depends neither on the
calibration batches nor on how the windows are spread over ranks.
"""
from __future__ import annotations

import logging
from typing import Optional, Sequence

import torch

from auto_quant.utils import distributed

logger = logging.getLogger("auto_quant")


def _largest(norm: torch.Tensor, tokens: torch.Tensor, count: int) -> torch.Tensor:
    """Indices of the ``count`` largest ``norm``; of equal ones, those of the lowest ``tokens``. A total order, so a choice
    among some tokens is the same whether they are ranked at once or in parts."""
    order = tokens.argsort()
    return order[norm[order].argsort(descending=True, stable=True)[:count]]


class CumulativeTokenMask:
    """The tokens masked so far, ``[windows, positions]`` over the whole calibration set, equal on every rank."""

    def __init__(self, windows: int, seqlen: int, ratio: float):
        self.mask = torch.zeros((int(windows), int(seqlen)), dtype=torch.bool)
        self.ratio = float(ratio)
        #: Tokens one projection group selects.
        self.count = round(self.ratio * self.mask.numel())
        if self.count == 0:
            logger.warning(
                "requant.token_mask_ratio=%g selects none of the %d calibration tokens: nothing will be masked.",
                self.ratio, self.mask.numel(),
            )

    def __len__(self) -> int:
        return int(self.mask.sum())

    def filter(self, windows: Sequence[int], dtype: torch.dtype = torch.float32) -> "TokenFilter":
        """The filter of one projection group whose statistics read the calibration ``windows`` (in this order)."""
        return TokenFilter(self, windows, dtype)

    def add(self, tokens: torch.Tensor) -> int:
        """Mask ``tokens`` (``window * seqlen + position``) from now on; how many of them are new."""
        before = len(self)
        self.mask.view(-1)[tokens.cpu()] = True
        return len(self) - before

    def restore_(self, mask: torch.Tensor) -> None:
        """Continue from a saved :attr:`mask`."""
        if mask.dtype != torch.bool or mask.shape != self.mask.shape:
            raise ValueError(
                f"saved token mask: {mask.dtype} {tuple(mask.shape)}, expected torch.bool {tuple(self.mask.shape)}"
            )
        self.mask.copy_(mask)


class TokenFilter:
    """Splits the statistics batches of one projection group into compensated and masked tokens.

    The selection is known only after the last batch. Everything happens in one pass all the same: the rows of the
    currently largest tokens are held back, and a token that a later one displaces is *released*, i.e. handed to the
    caller to be added to the statistics then. Nothing is ever subtracted from an accumulator, where the dominant
    tokens would leave their rounding behind. At most ``count`` rows are held, none for tokens that are masked already.
    """

    def __init__(self, token_mask: CumulativeTokenMask, windows: Sequence[int], dtype: torch.dtype):
        self._count, self._seqlen, self._dtype = token_mask.count, token_mask.mask.shape[1], dtype
        self._windows = torch.as_tensor(list(windows), dtype=torch.long)
        #: Tokens masked before this group, in collection order.
        self._masked = token_mask.mask[self._windows].reshape(-1)
        self._seen = 0
        self._norm: Optional[torch.Tensor] = None  # of the current selection, masked tokens included
        self._index: Optional[torch.Tensor] = None  # its positions in collection order
        self._first: Optional[torch.Tensor] = None  # token of the first position of each window
        self._rows: Optional[tuple] = None  # its rows, without those of masked tokens
        self._energy = self._masked_energy = 0.0

    def split(
        self, inp: torch.Tensor, fp_inp: torch.Tensor, stream: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor, tuple]:
        """``(delta, keep, released)`` of the next batch.

        ``inp`` holds the quantized-stream inputs (``[..., cols]``), ``fp_inp`` the reference inputs (``[cols, tokens]``)
        and ``stream`` optional further rows of the target (``[tokens, out]``, a writer's incoming stream error).
        ``delta`` is ``x_fp - x_q`` (``[tokens, cols]``), ``keep`` marks the tokens to compensate now and ``released``
        the ``(delta, x_q[, stream])`` rows of earlier tokens that turned out not to be selected.
        """
        x = inp.reshape(-1, inp.shape[-1]).to(self._dtype)
        delta = fp_inp.to(x.device).t().to(self._dtype) - x
        norm = torch.linalg.vector_norm(delta, dim=1)
        new = (delta, x) if stream is None else (delta, x, stream)
        if self._rows is None:
            self._masked, self._first = self._masked.to(x.device), (self._windows * self._seqlen).to(x.device)
            self._norm, self._index = norm[:0], torch.empty(0, dtype=torch.long, device=x.device)
            self._rows = tuple(rows[:0] for rows in new)
        start, held = self._seen, self._norm.numel()
        self._seen += x.shape[0]
        if self._seen > self._masked.numel():
            raise RuntimeError(f"token mask: more than the expected {self._masked.numel()} tokens were collected.")
        masked = self._masked[start : self._seen]
        energy = norm.double().square()
        self._energy = self._energy + energy.sum()
        self._masked_energy = self._masked_energy + energy[masked].sum()

        every = torch.cat([self._norm, norm])
        index = torch.cat([self._index, torch.arange(start, self._seen, device=x.device)])
        chosen = torch.zeros(every.numel(), dtype=torch.bool, device=x.device)
        chosen[_largest(every, self._tokens(index), self._count)] = True
        chosen &= every != 0  # equal streams: no outlier, only a tie of the ranking
        stay, enter = chosen[:held], chosen[held:]
        stored = stay[~self._masked[self._index]]  # of the rows held back so far: the ones that stay
        released = tuple(rows[~stored] for rows in self._rows)
        fresh = enter & ~masked
        self._rows = tuple(torch.cat([rows[stored], added[fresh]]) for rows, added in zip(self._rows, new))
        self._norm = torch.cat([self._norm[stay], norm[enter]])
        self._index = index[chosen]
        return delta, ~(enter | masked), released

    def _tokens(self, index: torch.Tensor) -> torch.Tensor:
        """Positions in collection order as ``window * seqlen + position``."""
        return self._first[index // self._seqlen] + index % self._seqlen

    def finish(self) -> tuple[torch.Tensor, tuple, dict]:
        """``(tokens, released, described)`` once every batch was split; collective under data parallelism.

        ``tokens`` is the selection over the calibration set of all ranks, ``released`` the rows of this rank that are not
        part of it.
        """
        if self._seen != self._masked.numel():
            raise RuntimeError(f"token mask: {self._seen} tokens were collected, expected {self._masked.numel()}.")
        if self._rows is None:  # a rank without a window
            self._norm, self._index, self._rows = torch.empty(0), torch.empty(0, dtype=torch.long), ()
            self._first = self._windows * self._seqlen
        stored = ~self._masked[self._index]
        mine = {
            "tokens": self._tokens(self._index).cpu(), "norm": self._norm.cpu(), "masked": (~stored).cpu(),
            "energy": float(self._energy), "masked_energy": float(self._masked_energy),
        }
        ranks = distributed.all_gather_objects(mine)
        tokens, norm, masked = (torch.cat([part[key] for part in ranks]) for key in ("tokens", "norm", "masked"))
        energy = sum(part["energy"] for part in ranks)
        if energy != energy or energy == float("inf"):
            raise FloatingPointError("token mask: the mismatch of a calibration token is NaN or infinite.")
        released = tuple(rows[:0] for rows in self._rows)
        if tokens.numel() > self._count:  # more than one rank: the largest of all candidates
            best = _largest(norm, tokens, self._count)
            tokens, norm, masked = tokens[best], norm[best], masked[best]
            drop = ~torch.isin(mine["tokens"], tokens).to(stored.device)[stored]
            released = tuple(rows[drop] for rows in self._rows)
        out = sum(part["masked_energy"] for part in ranks) + float(norm[~masked].double().square().sum())
        self._rows = None
        return tokens, released, {
            "selected": int(tokens.numel()), "mismatch_energy_masked": out / energy if energy else 0.0,
        }
