"""The quantization method ``auto_quant_online_hadamard`` of vLLM (see the package docstring)."""

from __future__ import annotations

import torch
import vllm
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from eval.vllm_hadamard import METHOD, check_record, check_version

#: Architectures with a subclass in :mod:`.models`.
MODELS = ("Qwen3ForCausalLM", "Qwen3_5MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration")


def renamed(architecture: str) -> str:
    return f"OnlineHadamard{architecture}"


@register_quantization_config(METHOD)
class OnlineHadamardConfig(QuantizationConfig):
    """Dense weights everywhere; the transforms are part of the model classes chosen here."""

    def __init__(self, record: dict) -> None:
        super().__init__()
        check_version(vllm.__version__)
        self.record = check_record(record)

    def get_name(self) -> str:
        return METHOD

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]  # of the native transform

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "OnlineHadamardConfig":
        return cls(config.get("rotation"))

    def maybe_update_config(self, model_name, hf_config=None, revision=None) -> None:
        """Select the model class with the transforms. vLLM has read all it wants to know from the original name by now."""
        if self.online_quantization_config is not None:
            raise ValueError(f"{METHOD}: this checkpoint is quantized; vLLM must not quantize it again.")
        names = list(getattr(hf_config, "architectures", None) or [])
        if len(names) == 1 and names[0] in map(renamed, MODELS):
            return
        if len(names) != 1 or names[0] not in MODELS:
            raise ValueError(f"{METHOD}: there are transforms for {', '.join(MODELS)}, not for {names}.")
        hf_config.architectures = [renamed(names[0])]

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        from vllm.model_executor.layers.fused_moe import RoutedExperts
        from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
        from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod, VocabParallelEmbedding

        if isinstance(layer, VocabParallelEmbedding):
            return UnquantizedEmbeddingMethod()
        if isinstance(layer, LinearBase):
            return UnquantizedLinearMethod()
        if isinstance(layer, RoutedExperts):
            from eval.vllm_hadamard.models import HadamardMoEMethod

            return HadamardMoEMethod(layer.moe_config)
        return None
