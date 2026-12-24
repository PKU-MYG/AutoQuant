from __future__ import annotations

import contextlib
from collections.abc import Collection

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeMLP

from auto_quant.algorithms.transforms.rotation.online_hadamard import SharedRows
from auto_quant.modeling.fused_moe.replace_modules import ReplacementModuleBase
from auto_quant.modeling.fused_moe.utils import _update_parameter, clear_memory, unsupported_meta_device


#: (token, expert) pairs whose activations are held at the same time.
_MAX_ROWS = 1 << 15


def _split_experts(hit, max_rows: int) -> list[list]:
    """Consecutive groups of ``(expert, rows)`` with at most ``max_rows`` rows (or a single expert) each."""
    groups, size = [[]], 0
    for expert, count in hit:
        if groups[-1] and size + count > max_rows:
            groups.append([])
            size = 0
        groups[-1].append((expert, count))
        size += count
    return groups if groups[0] else []


def _expert_outputs(group, rows: torch.Tensor, readers: SharedRows, writers: SharedRows) -> torch.Tensor:
    """What every expert of ``group`` makes of its rows, in one tensor.

    The products are the ones of the loop over the experts (their rounding depends on the shape of the
    operands). What acts on each row alone is done for all rows at once.
    """
    counts = [count for _, count in group]
    gates, ups = [], []
    for (mlp, _), state in zip(group, rows.split(counts)):
        gates.append(readers.apply(mlp.gate_proj, state))
        ups.append(readers.apply(mlp.up_proj, state))
    if rows.device.type == "cpu":
        # Vectorized activations round the last few elements of a tensor differently: every expert keeps its own.
        hidden = torch.cat([mlp.act_fn(gate) * up for (mlp, _), gate, up in zip(group, gates, ups)])
    else:
        hidden = group[0][0].act_fn(torch.cat(gates)) * torch.cat(ups)
    del gates, ups
    hidden = writers(hidden)
    return torch.cat([writers.apply(mlp.down_proj, state) for (mlp, _), state in zip(group, hidden.split(counts))])


def _add_in_order_(total: torch.Tensor, index: torch.Tensor, rows: torch.Tensor, most: int) -> None:
    """``total.index_add_(0, index, rows)`` with the rows of an index added one after the other, first row first.

    No index occurs more than ``most`` times. In bfloat16 every sum is rounded, so their order matters; adding
    the k-th rows of all indices together gives the bits of one ``index_add_`` per expert.
    """
    order = torch.argsort(index, stable=True)
    counts = torch.bincount(index, minlength=total.shape[0])
    first = counts.cumsum(0) - counts
    rows = rows.to(total.dtype)
    for k in range(min(most, rows.shape[0])):
        at = order[(first + k).clamp_max(rows.shape[0] - 1)]
        total += torch.where((counts > k)[:, None], rows[at], 0)


def _selected_experts(experts, hidden_states, top_k_index, only: Collection[int] | None = None):
    """``(token of each row, its slot, output of its expert)``, some experts at a time, in the order of their ids."""
    n_tokens = top_k_index.shape[0]
    if n_tokens == 0:
        return
    with torch.no_grad():
        # Each hit expert's (slot, token) pairs, in the order
        # ``torch.where(one_hot(top_k_index).permute(2, 1, 0)[e])`` yields
        # them (slot-major, then token): a stable sort of the slot-major
        # flattening by expert id. One host sync (the per-expert counts)
        # replaces a nonzero, two tensor-to-int conversions and a
        # ``torch.where`` per hit expert, and no [E, top_k, tokens]
        # one-hot mask is built.
        flat = top_k_index.t().reshape(-1)
        order = torch.argsort(flat, stable=True)
        if only is not None:
            wanted = torch.zeros(len(experts), dtype=torch.bool)
            wanted[list(only)] = True
            order = order[wanted.to(flat.device)[flat[order]]]
        counts = torch.bincount(flat, minlength=len(experts)).tolist()
        sorted_top_k_pos = order // n_tokens
        sorted_token_idx = order % n_tokens

    hit = [
        (experts[expert_idx], count) for expert_idx, count in enumerate(counts[: len(experts)])
        if count and (only is None or expert_idx in only)
    ]
    if not hit:
        return
    # Online rotations and activation quantizers of the experts' inputs run once for all experts: here on
    # the tokens before they are gathered, below on the hidden features of all experts of a group.
    readers = SharedRows([linear for mlp, _ in hit for linear in (mlp.gate_proj, mlp.up_proj)])
    writers = SharedRows([mlp.down_proj for mlp, _ in hit])
    try:
        tokens = readers(hidden_states)
        start = 0
        for group in _split_experts(hit, _MAX_ROWS):
            stop = start + sum(count for _, count in group)
            token_idx, top_k_pos = sorted_token_idx[start:stop], sorted_top_k_pos[start:stop]
            start = stop
            yield token_idx, top_k_pos, _expert_outputs(group, tokens[token_idx], readers, writers)
    finally:
        readers.close()
        writers.close()


class LinearQwen3_5MoeSparseMoeBlock(ReplacementModuleBase):
    def __init__(self, original, config):
        super().__init__(original)
        self.gate = original.gate
        text_config = config.get_text_config()
        self.shared_expert = original.shared_expert
        with torch.device("meta"):
            self.experts = SequentialQwen3_5MoeExperts(text_config, original.experts)
        self.shared_expert_gate = original.shared_expert_gate
        self.num_experts = text_config.num_experts

    @classmethod
    def original_module_class(cls) -> str:
        return "Qwen3_5MoeSparseMoeBlock"

    def _materialize_weights(self) -> None:
        original = self._get_original_module()
        self.experts._materialize_weights(original.experts)
        clear_memory()

    def experts_forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """The weighted sum of the selected experts, as the loop over the experts adds it up."""
        final_hidden_states = torch.zeros_like(hidden_states)
        with contextlib.closing(_selected_experts(self.experts, hidden_states, top_k_index)) as parts:
            for token_idx, top_k_pos, outputs in parts:
                outputs = outputs * top_k_weights[token_idx, top_k_pos, None]
                _add_in_order_(final_hidden_states, token_idx, outputs, top_k_index.shape[1])
        return final_hidden_states

    def run_experts(self, hidden_states: torch.Tensor, only: Collection[int]) -> None:
        """Run the experts ``only`` on the tokens routed to them, for the hooks on their linears.

        They see the same rows as in :meth:`forward`. Nothing else runs but the router, and no output is formed.
        """
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        _, _, selected_experts = self.gate(hidden_states)
        for _ in _selected_experts(self.experts, hidden_states, selected_experts, only):
            pass

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_reshaped = hidden_states.view(-1, hidden_dim)
        shared_expert_output = self.shared_expert(hidden_states_reshaped)
        _, routing_weights, selected_experts = self.gate(hidden_states_reshaped)
        expert_output = self.experts_forward(hidden_states_reshaped, selected_experts, routing_weights)

        shared_expert_output = F.sigmoid(self.shared_expert_gate(hidden_states_reshaped)) * shared_expert_output

        expert_output += shared_expert_output
        return expert_output.reshape(batch_size, sequence_length, hidden_dim)

    @classmethod
    def from_original(cls, original, config, **kwargs):
        return cls(original, config)


class SequentialQwen3_5MoeExperts(torch.nn.ModuleList):
    def __init__(self, config, original):
        super().__init__()
        self.num_experts = original.gate_up_proj.shape[0]
        intermediate_size = config.moe_intermediate_size

        with torch.device("meta"):
            super().__init__([Qwen3_5MoeMLP(config, intermediate_size) for _ in range(self.num_experts)])

    def _materialize_weights(self, original) -> None:
        intermediate_size = original.down_proj.shape[-1]
        if not unsupported_meta_device(original):
            for i in range(self.num_experts):
                gate_up = original.gate_up_proj[i]
                down = original.down_proj[i]

                gate_proj = gate_up[:intermediate_size, :]
                up_proj = gate_up[intermediate_size:, :]

                _update_parameter(self[i].gate_proj, "weight", gate_proj.contiguous())
                _update_parameter(self[i].up_proj, "weight", up_proj.contiguous())
                _update_parameter(self[i].down_proj, "weight", down.contiguous())
            del gate_up, down, gate_proj, up_proj
            original.to_empty(device="meta")
            clear_memory()
