"""Qwen3 and Qwen3.5-MoE of vLLM with the Hadamard transforms of the checkpoint (see the package docstring)."""

from __future__ import annotations

import torch
import torch.nn as nn
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEActivationFormat
from vllm.model_executor.layers.fused_moe.oracle.unquantized import UnquantizedMoeBackend
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeForCausalLM, Qwen3_5MoeForConditionalGeneration

from eval.vllm_hadamard import METHOD, Hadamard, _native, split_width
from eval.vllm_hadamard.config import OnlineHadamardConfig


class HadamardTritonExperts(TritonExperts):
    """The input of every ``down_proj`` is transformed where the activation function leaves it.

    The backends of FlashInfer compute both products and the activation in one kernel, with no place in between.
    """

    def activation(self, activation, output: torch.Tensor, input: torch.Tensor, **kwargs) -> None:
        super().activation(activation, output, input, **kwargs)
        _native(output, True)


class HadamardMoEMethod(UnquantizedFusedMoEMethod):
    """Dense experts with :class:`HadamardTritonExperts`."""

    def __init__(self, moe) -> None:
        super().__init__(moe)
        if moe.moe_backend not in ("auto", "triton"):
            raise ValueError(f"{METHOD}: the experts need the Triton backend (moe_backend={moe.moe_backend!r} was asked for).")
        standard = FusedMoEActivationFormat.Standard
        ok, reason = HadamardTritonExperts.is_supported_config(HadamardTritonExperts, moe, None, None, standard)
        if not ok or moe.moe_parallel_config.use_batched_activation_format:
            raise ValueError(f"{METHOD}: vLLM's Triton experts do not support this configuration ({reason}).")
        self.unquantized_backend, self.experts_cls = UnquantizedMoeBackend.TRITON, HadamardTritonExperts


def _refuse_unsupported(vllm_config) -> None:
    parallel = vllm_config.parallel_config
    problems = {
        "tensor parallelism (a transform needs the whole vector)": parallel.tensor_parallel_size > 1,
        "pipeline parallelism": parallel.pipeline_parallel_size > 1,
        "expert parallelism": bool(getattr(parallel, "enable_expert_parallel", False)),
        "LoRA": getattr(vllm_config, "lora_config", None) is not None,
        "speculative decoding": getattr(vllm_config, "speculative_config", None) is not None,
    }
    if found := [name for name, present in problems.items() if present]:
        raise NotImplementedError(f"{METHOD} does not support {', '.join(found)}.")


def _transform_output(module: nn.Module, args, output):
    if isinstance(output, tuple):  # vLLM's norms return the residual stream as well
        return (module.online_hadamard(output[0]), *output[1:])
    return module.online_hadamard(output)


def _transform_input(module: nn.Module, args):
    return (module.online_hadamard(args[0]), *args[1:])


def _attach(module: nn.Module, width: int, output: bool) -> int:
    module.online_hadamard = Hadamard(width, device=module.weight.device, dtype=module.weight.dtype)
    if output:
        module.register_forward_hook(_transform_output)
    else:
        module.register_forward_pre_hook(_transform_input)
    return width


def install(layers, record: dict) -> None:
    """Put a transform at every site of ``layers``; raises unless these are exactly the sites of the checkpoint."""
    found: dict[str, dict] = {}

    def count(site: str, width: int) -> None:
        entry = found.setdefault(site, {"width": width, "layers": 0})
        if entry["width"] != width:
            raise RuntimeError(f"{METHOD}: {site} has different widths in different layers")
        entry["layers"] += 1

    for layer in layers:
        for name in ("input_layernorm", "post_attention_layernorm"):
            norm = getattr(layer, name)
            count(name, _attach(norm, norm.weight.numel(), output=True))
        for name in ("self_attn.o_proj", "linear_attn.out_proj", "mlp.down_proj", "mlp.shared_expert.down_proj"):
            module = layer
            for part in name.split("."):
                module = getattr(module, part, None)
            if module is not None:
                count(name, _attach(module, module.input_size, output=False))
        for module in layer.modules():
            if isinstance(module, RoutedExperts):
                method = module.quant_method
                if not isinstance(method, HadamardMoEMethod) or method.experts_cls is not HadamardTritonExperts:
                    raise RuntimeError(f"{METHOD}: vLLM built the experts without the transform")
                width = module.w2_weight.shape[-1]
                if split_width(width)[0] != 1:
                    raise NotImplementedError(f"{METHOD}: experts with {width} channels need a width that is a power of 2")
                count("mlp.experts.down_proj", width)
    if found != record["sites"]:
        raise RuntimeError(f"{METHOD}: the checkpoint needs transforms at {record['sites']}, this model has {found}")


def _with_transforms(base: type[nn.Module]) -> type[nn.Module]:
    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        config = vllm_config.quant_config
        if not isinstance(config, OnlineHadamardConfig):
            raise RuntimeError(f"{type(self).__name__} is for checkpoints with quant_method {METHOD}")
        _refuse_unsupported(vllm_config)
        base.__init__(self, vllm_config=vllm_config, prefix=prefix)
        install(getattr(self, "language_model", self).model.layers, config.record)

    return type(f"OnlineHadamard{base.__name__}", (base,), {"__init__": __init__, "__module__": __name__})


OnlineHadamardQwen3ForCausalLM = _with_transforms(Qwen3ForCausalLM)
OnlineHadamardQwen3_5MoeForCausalLM = _with_transforms(Qwen3_5MoeForCausalLM)
OnlineHadamardQwen3_5MoeForConditionalGeneration = _with_transforms(Qwen3_5MoeForConditionalGeneration)
