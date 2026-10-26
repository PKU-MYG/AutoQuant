from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeMLP

from auto_quant.modeling.fused_moe.replace_modules import ReplacementModuleBase
from auto_quant.modeling.fused_moe.utils import _update_parameter, clear_memory, unsupported_meta_device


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
        final_hidden_states = torch.zeros_like(hidden_states)
        n_tokens = top_k_index.shape[0]
        if n_tokens == 0:
            return final_hidden_states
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
            counts = torch.bincount(flat, minlength=self.num_experts).tolist()
            sorted_top_k_pos = order // n_tokens
            sorted_token_idx = order % n_tokens

        start = 0
        for expert_idx, count in enumerate(counts[: self.num_experts]):
            if count == 0:
                continue
            top_k_pos = sorted_top_k_pos[start : start + count]
            token_idx = sorted_token_idx[start : start + count]
            start += count
            current_state = hidden_states[token_idx]
            current_hidden_states = self.experts[expert_idx](current_state)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

        return final_hidden_states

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
