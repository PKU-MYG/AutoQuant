"""Dependency order of the projections of one decoder block.

Block-wise calibration collects a projection's quantized-stream statistics
with every projection that feeds it already quantized, refined and written
back. The order modules were *registered* in says nothing about that: Qwen3.5
``GatedDeltaNet`` registers ``out_proj`` before the four ``in_proj_*`` it
reads, so an order taken from ``named_modules`` solved ``out_proj`` on the
inputs its unquantized predecessors produce.

Two things replace the registration order:

* a declared structure (:func:`projection_site`). A projection belongs to a
  *branch* (the module that owns it) and either reads the branch input
  (``in``: attention ``q/k/v`` and ``in_proj_*``, MLP ``gate/up``) or what the
  branch's ``in`` projections produced (``out``: ``o_proj`` / ``out_proj``,
  ``down_proj``). The experts of one MoE (routed and shared) are parallel
  branches. :func:`order_groups_by_dependency` moves a group behind the
  groups declared to feed it and nothing else;
  :func:`dependency_stages` splits the result into sets that cannot feed
  each other;
* a check of the declaration against the forward that actually runs
  (:class:`ForwardOrderWitness`): during a statistics forward no projection
  that is still to be solved may run before a collected one unless the
  structure rules out that it feeds it. A model whose projections the
  declaration does not know, registered against its forward order, is
  refused instead of being calibrated on stale inputs.
"""
from __future__ import annotations

import dataclasses
import functools
import heapq
import os
import re
from typing import Iterable, Mapping, Optional, Sequence

import torch.nn as nn

from auto_quant.modeling.analyzer import (
    _ATTN_READER_LEAVES,
    _ATTN_WRITER_LEAVES,
    _MLP_IN_PROJ,
    ModelAnalyzer,
)

#: Leaf names of projections that read their branch's input.
IN_LEAVES = frozenset(_ATTN_READER_LEAVES) | frozenset(_MLP_IN_PROJ)
#: Leaf names of projections that read what their branch's ``in`` projections produced.
OUT_LEAVES = frozenset(_ATTN_WRITER_LEAVES) | frozenset(ModelAnalyzer._DOWN_PROJ_NAMES)

# A routed expert (``<moe>.experts.<i>``) or the shared expert of an MoE: these
# branches read the same MoE input and never each other's output.
_PARALLEL_BRANCH_RE = re.compile(r"^(?:(?P<moe>.+)\.)?(?:experts\.\d+|shared_experts?)$")

#: ``AUTOQUANT_FORWARD_ORDER_CHECK=0`` disables :class:`ForwardOrderWitness`.
FORWARD_ORDER_CHECK_ENV = "AUTOQUANT_FORWARD_ORDER_CHECK"


class CalibrationOrderError(RuntimeError):
    """The calibration schedule contradicts the block's forward order."""


@dataclasses.dataclass(frozen=True)
class ProjectionSite:
    """Where a projection sits in its block (:func:`projection_site`)."""

    name: str
    #: Path of the module that owns the projection (``""`` for a block-level linear).
    branch: str
    #: ``"in"``, ``"out"`` or ``""`` (not declared).
    role: str
    #: Path of the MoE whose parallel expert the branch is, else ``None``.
    moe: Optional[str]


@functools.lru_cache(maxsize=None)
def projection_site(name: str) -> ProjectionSite:
    """Branch, role and MoE membership of the projection called ``name`` in its block."""
    path = name[: -len(".module")] if name.endswith(".module") else name
    branch, _, leaf = path.rpartition(".")
    role = "in" if leaf in IN_LEAVES else "out" if leaf in OUT_LEAVES else ""
    match = _PARALLEL_BRANCH_RE.match(branch)
    return ProjectionSite(name, branch, role, (match.group("moe") or "") if match else None)


def feeds(upstream: str, downstream: str) -> bool:
    """The structure declares that ``upstream`` produces (part of) ``downstream``'s input."""
    a, b = projection_site(upstream), projection_site(downstream)
    return a.branch == b.branch and a.role == "in" and b.role == "out"


def may_feed(upstream: str, downstream: str) -> bool:
    """False only where the structure rules out that ``upstream`` feeds ``downstream``.

    Ruled out: two ``in`` projections of one branch (they read one input) and
    projections of different parallel experts of one MoE. Everything else,
    including every projection the declaration does not know, may.
    """
    a, b = projection_site(upstream), projection_site(downstream)
    if a.name == b.name:
        return False
    if a.branch == b.branch:
        return not (a.role == "in" and b.role == "in")
    return not (a.moe is not None and a.moe == b.moe)


def order_groups_by_dependency(groups: Sequence[Sequence[str]]) -> list[list[str]]:
    """``groups`` with every group behind the groups declared to feed it.

    A stable topological order: among the groups that are ready the one that
    came first in ``groups`` is taken, so groups without a declared
    dependency keep their relative order and an already consistent list is
    returned unchanged.
    """
    groups = [list(names) for names in groups]
    readers: dict[str, list[int]] = {}
    for index, names in enumerate(groups):
        for name in names:
            site = projection_site(name)
            if site.role == "in":
                readers.setdefault(site.branch, []).append(index)
    blockers: list[set[int]] = []
    for index, names in enumerate(groups):
        waits: set[int] = set()
        for name in names:
            site = projection_site(name)
            if site.role == "out":
                waits.update(readers.get(site.branch, ()))
        waits.discard(index)
        blockers.append(waits)
    unblocks: dict[int, list[int]] = {}
    for index, waits in enumerate(blockers):
        for other in waits:
            unblocks.setdefault(other, []).append(index)
    remaining = [len(waits) for waits in blockers]
    ready = [index for index, count in enumerate(remaining) if count == 0]
    heapq.heapify(ready)
    ordered: list[list[str]] = []
    while ready:
        index = heapq.heappop(ready)
        ordered.append(groups[index])
        for other in unblocks.get(index, ()):
            remaining[other] -= 1
            if remaining[other] == 0:
                heapq.heappush(ready, other)
    if len(ordered) != len(groups):  # pragma: no cover - a group both "in" and "out" of one branch
        raise CalibrationOrderError("the declared projection roles form a cycle")
    return ordered


def dependency_stages(groups: Sequence[Sequence[str]]) -> list[list[list[str]]]:
    """Split dependency-ordered ``groups`` into stages that can be collected together.

    A group's stage is one past the latest stage of an earlier group that
    :func:`may_feed` it, so no group of a stage can feed another group of the
    same stage, and every group that may feed it lies in an earlier stage.
    Within a stage the groups keep their order.
    """
    sites = [[projection_site(name) for name in names] for names in groups]
    level: list[int] = []
    for index, members in enumerate(sites):
        mine = 0
        for other in range(index):
            if level[other] < mine:
                continue
            if any(may_feed(a.name, b.name) for a in sites[other] for b in members):
                mine = level[other] + 1
        level.append(mine)
    stages: list[list[list[str]]] = [[] for _ in range(max(level, default=-1) + 1)]
    for names, stage in zip(groups, level):
        stages[stage].append(list(names))
    return stages


def forward_order_check_enabled() -> bool:
    return os.environ.get(FORWARD_ORDER_CHECK_ENV, "1").strip().lower() not in ("0", "false", "off", "no")


class ForwardOrderWitness:
    """Checks one block forward against the calibration schedule.

    ``collected`` are the projections whose statistics the forward feeds,
    ``pending`` the ones the schedule solves later (both ``{name: module}``,
    the innermost linear). Used as a context manager around the forward;
    :meth:`check` then raises :class:`CalibrationOrderError` when a pending
    projection ran before a collected one that it :func:`may_feed`: its
    weights are still to change, so the statistics just collected would be
    stale. Projections the forward did not call (an expert no token of the
    batch reached) are not judged.
    """

    def __init__(self, collected: Mapping[str, nn.Module], pending: Mapping[str, nn.Module]):
        self._collected = dict(collected)
        self._pending = {name: module for name, module in pending.items() if name not in self._collected}
        self._first_call: dict[str, int] = {}
        self._handles: list = []

    def _hook(self, name: str):
        def hook(_module, _args):
            self._first_call.setdefault(name, len(self._first_call))

        return hook

    def __enter__(self) -> "ForwardOrderWitness":
        for name, module in (*self._collected.items(), *self._pending.items()):
            self._handles.append(module.register_forward_pre_hook(self._hook(name)))
        return self

    def __exit__(self, *_exc) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def violations(self) -> list[tuple[str, str]]:
        """``(pending, collected)`` pairs the forward ran in the wrong order."""
        called = self._first_call
        early = sorted((called[name], name) for name in self._pending if name in called)
        found = []
        for name in self._collected:
            if name not in called:
                continue
            for position, other in early:
                if position > called[name]:
                    break
                if may_feed(other, name):
                    found.append((other, name))
        return found

    def check(self, where: str = "") -> None:
        found = self.violations()
        if not found:
            return
        shown = "; ".join(f"{pending} runs before {collected}" for pending, collected in found[:4])
        more = f" (and {len(found) - 4} more)" if len(found) > 4 else ""
        raise CalibrationOrderError(
            f"{where}the calibration schedule contradicts the block's forward order: {shown}{more}. "
            "The earlier projection is solved later, so the statistics of the later one would be "
            "collected on inputs that are still to change. Declare the projections' roles in "
            "auto_quant/modeling/dependency.py (IN_LEAVES / OUT_LEAVES) so they are scheduled in "
            f"forward order; {FORWARD_ORDER_CHECK_ENV}=0 disables this check."
        )
