"""Per-expert linears for the fused experts of Qwen4.

The MoE block (router, routed experts, gated shared expert) computes what
Qwen3.5-MoE's does and stores its experts in the same layout.
"""

from __future__ import annotations

from auto_quant.modeling.fused_moe.qwen3_5_moe import LinearQwen3_5MoeSparseMoeBlock


class LinearQwen4MoeSparseMoeBlock(LinearQwen3_5MoeSparseMoeBlock):
    @classmethod
    def original_module_class(cls) -> str:
        return "Qwen4MoeTextSparseMoeBlock"


class LinearQwen4ExpSparseMoeBlock(LinearQwen3_5MoeSparseMoeBlock):
    """The preview release of the same architecture (``qwen4_exp``)."""

    @classmethod
    def original_module_class(cls) -> str:
        return "Qwen4ExpTextSparseMoeBlock"
