from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass
class ExpertRoutingStats:
    token_count: dict[int, int] = field(default_factory=lambda: defaultdict(int))

    def update(self, expert_ids: "torch.Tensor") -> None:
        expert_ids = expert_ids.detach().cpu().reshape(-1)
        for expert_id in expert_ids.tolist():
            self.token_count[int(expert_id)] += 1

    def missing_experts(self, num_experts: int) -> list[int]:
        return [expert_id for expert_id in range(num_experts) if self.token_count.get(expert_id, 0) == 0]


class MoERoutingCollector:
    """Collect top-k router decisions during calibration.

    This class only records routing coverage. It does not change router decisions or
    force tokens into experts.
    """

    def __init__(self) -> None:
        self.stats: dict[str, ExpertRoutingStats] = defaultdict(ExpertRoutingStats)
        self._handles: list["torch.utils.hooks.RemovableHandle"] = []

    def attach(self, model: "torch.nn.Module") -> None:
        for name, module in model.named_modules():
            if _looks_like_router(module):
                self._handles.append(module.register_forward_hook(self._make_hook(name)))

    def clear(self) -> None:
        self.stats.clear()

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output) -> None:
            expert_ids = _extract_expert_ids(output)
            if expert_ids is not None:
                self.stats[name].update(expert_ids)

        return hook


def _looks_like_router(module: "torch.nn.Module") -> bool:
    class_name = module.__class__.__name__.lower()
    return "router" in class_name or "gate" in class_name


def _extract_expert_ids(output) -> "torch.Tensor | None":
    import torch

    if isinstance(output, tuple):
        for item in reversed(output):
            if isinstance(item, torch.Tensor) and item.dtype in (torch.int32, torch.int64):
                return item
    if isinstance(output, torch.Tensor) and output.dtype in (torch.int32, torch.int64):
        return output
    return None
