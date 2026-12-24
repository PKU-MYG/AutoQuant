"""Statistics of routed experts: the MLP alone, and as many experts at a time as fit.

A mixture-of-experts block holds one Hessian per routed expert, ``(hidden size)^2`` float32 numbers each: 4.3 GB for
256 experts at a hidden size of 2048, more than everything else a block needs. They can be collected in several
passes over the calibration data, some experts at a time (:func:`split_routed`), and the result is the same bit for
bit: the experts of a block do not feed each other.

A pass gets cheap by :class:`MLPReplay`. Once the linears in front of a block's MLP are final, the input ``z`` of the MLP
is the same in every forward. The first pass over linears of the MLP stores it, the others run the MLP on it: no
attention, and under hyper-connections ``z`` is a quarter of the stream state that would travel from the host. A pass
over routed experts alone runs the router and these experts, and nothing else of the MLP.
"""

from __future__ import annotations

import contextlib
import os
from typing import Callable, Collection, Iterator, Sequence

import torch
import torch.nn as nn

from auto_quant.utils.host_memory import host_bank

BUDGET_VARIABLE = "AUTOQUANT_EXPERT_STATISTICS_MIB"


def statistics_budget(device: torch.device) -> float:
    """Bytes the Hessians of the routed experts may take on ``device`` at a time.

    ``AUTOQUANT_EXPERT_STATISTICS_MIB``, else half of the GPU memory this process could still get.
    """
    wanted = os.environ.get(BUDGET_VARIABLE, "auto").strip().lower() or "auto"
    if wanted != "auto":
        value = float(wanted)
        if not value > 0:
            raise ValueError(f"{BUDGET_VARIABLE} must be positive or 'auto'; got {wanted!r}")
        return value * 2**20
    device = torch.device(device)
    if device.type != "cuda":
        return float("inf")
    free, total = torch.cuda.mem_get_info(device)
    reserved, allocated = torch.cuda.memory_reserved(device), torch.cuda.memory_allocated(device)
    limit = getattr(torch.cuda, "get_per_process_memory_fraction", lambda _device: 1.0)(device) * total
    return max(0.0, min(free + reserved, limit) - allocated) / 2


def split_routed(groups: Sequence, is_routed: Callable, size_of: Callable, budget: float) -> list[list]:
    """``groups`` (independent of each other) in passes whose routed groups take at most ``budget`` bytes each.

    The groups that are not routed go with the first pass; order is kept. A pass holds one routed group at least.
    """
    passes, size = [[group for group in groups if not is_routed(group)]], 0
    for group in groups:
        if not is_routed(group):
            continue
        more = size_of(group)
        if size and size + more > budget:
            passes.append([])
            size = 0
        passes[-1].append(group)
        size += more
    return passes if len(passes) > 1 else [list(groups)]


class MLPReplay:
    """The MLP of one block, replayed from the inputs a complete forward gave it.

    ``rows``: windows of this rank. Only an MLP that is called once per forward with one tensor and nothing else can be
    replayed; with any other the replay is never :attr:`ready` and every forward runs the whole block.
    """

    def __init__(self, mlp: nn.Module, rows: int, device: torch.device, store_device: torch.device):
        self.mlp, self.rows, self.device, self.store_device = mlp, rows, device, store_device
        self._bank: torch.Tensor | None = None
        self._stored: set[int] = set()
        self._usable = True

    @property
    def ready(self) -> bool:
        return self._usable and len(self._stored) == self.rows

    @contextlib.contextmanager
    def recording(self, rows: Sequence[int]) -> Iterator[None]:
        """Store what the forward inside gives the MLP for the windows ``rows``."""
        if not self._usable:
            yield
            return
        calls = []

        def store(_module, args, kwargs):  # before the MLP runs: it may write into its input
            z = args[0] if len(args) == 1 and not kwargs and not calls else None
            calls.append(torch.is_tensor(z) and z.shape[0] == len(rows))
            if calls == [True]:
                if self._bank is None:
                    self._bank = host_bank((self.rows, *z.shape[1:]), z.dtype, self.store_device, near=self.device)
                for at, row in enumerate(rows):
                    self._bank[row].copy_(z[at])

        handle = self.mlp.register_forward_pre_hook(store, with_kwargs=True)
        try:
            yield
        finally:  # a statistics forward may end inside the MLP, by an exception
            handle.remove()
            if calls == [True]:
                self._stored.update(rows)
            else:
                self._usable, self._bank = False, None

    def __call__(self, rows: Sequence[int], experts: Collection[int] | None = None) -> None:
        """Run the MLP on its stored inputs of the windows ``rows``; of an MLP that can, only the routed ``experts``."""
        first = rows[0]
        if list(rows) == list(range(first, first + len(rows))):
            z = self._bank[first : first + len(rows)]
        else:
            z = self._bank[list(rows)]
        z = z.clone() if z.device == self.device else z.to(self.device)
        if experts is not None and hasattr(self.mlp, "run_experts"):
            self.mlp.run_experts(z, experts)
        else:
            self.mlp(z)
