"""vLLM quantization method applying QuaRot's online Hadamard transforms (:mod:`eval.vllm_online_hadamard`).

Importing this module registers :data:`eval.vllm_online_hadamard.METHOD_NAME`
with vLLM; nothing in vLLM's installation is edited. The accuracy worker
imports it before it builds the engine; the engine process inherits the
registration when vLLM forks it, and imports this module again when it
unpickles the configuration (spawn).

The method reads its plan from ``hf_overrides[OVERRIDE_KEY]``. A linear layer
whose checkpoint linear is planned gets :class:`OnlineHadamardLinearMethod`:
the dense weights of ``UnquantizedLinearMethod``, the input transformed by
:func:`eval.vllm_online_hadamard.online_transform` before the GEMM. In vLLM's
MLPs that is ``down_proj(act_fn(gate_up_proj(x)))``, where the transform runs
once, on ``SiLU(gate) * up``; in its attentions ``o_proj(attn(q, k, v))``, where it runs
across the heads. Every other layer stays unquantized. A planned
linear fused with unplanned ones, tensor parallelism, another input width and
routed experts are refused (the engine does not start).

While vLLM builds the model the method writes the layer inventory, with the
transforms this process computes, to ``<record_prefix>.inventory.json``; during
inference it counts the calls and tokens of each transformed layer and a
daemon thread writes them to ``<record_prefix>.runtime.json`` once no call
came for :data:`eval.vllm_online_hadamard.QUIET_S` seconds. The worker checks
both files.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

import torch
from vllm.model_executor.layers.linear import (
    LinearBase,
    UnquantizedLinearMethod,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)

from eval.vllm_online_hadamard import (
    METHOD_NAME,
    QUIET_S,
    OnlineHadamardPlan,
    describe_transform,
    inventory_path,
    layer_decision,
    logical_names,
    online_transform,
    runtime_path,
    write_json_atomic,
)

try:  # the routed-expert layer type of this vLLM version
    from vllm.model_executor.layers.fused_moe import RoutedExperts as _ExpertLayer
except ImportError:  # pragma: no cover - older vLLM
    try:
        from vllm.model_executor.layers.fused_moe import FusedMoE as _ExpertLayer
    except ImportError:
        _ExpertLayer = None


class _Recorder:
    """Layer inventory and per-layer transform counters of one engine process."""

    def __init__(self, record_prefix: str | None, plan: OnlineHadamardPlan):
        self.record_prefix = record_prefix
        self.pid = os.getpid()
        self.transforms = [describe_transform(t["features"], t["block"]) for t in plan.transforms]
        self.layers: dict[str, dict] = {}
        self.calls: dict[str, int] = {}
        self.tokens: dict[str, int] = {}
        self.version = 0
        self.written = 0
        self.last_call = 0.0
        self.thread: threading.Thread | None = None

    def add_layer(self, record: dict) -> None:
        self.layers[record["prefix"]] = record
        if self.record_prefix:
            write_json_atomic(inventory_path(self.record_prefix), {
                "pid": self.pid, "method": METHOD_NAME, "transforms": self.transforms,
                "layers": [self.layers[k] for k in sorted(self.layers)],
            })

    def count(self, prefix: str, x: torch.Tensor) -> None:
        self.calls[prefix] = self.calls.get(prefix, 0) + 1
        self.tokens[prefix] = self.tokens.get(prefix, 0) + x.numel() // max(int(x.shape[-1]), 1)
        self.version += 1
        self.last_call = time.monotonic()
        if self.thread is None and self.record_prefix:
            self.thread = threading.Thread(target=self._writer, name="autoquant-online-hadamard-counters",
                                           daemon=True)
            self.thread.start()

    def _writer(self) -> None:
        while True:
            time.sleep(QUIET_S / 2)
            if self.version != self.written and time.monotonic() - self.last_call >= QUIET_S:
                version = self.version
                write_json_atomic(runtime_path(self.record_prefix), {
                    "pid": self.pid, "version": version, "written_at": time.time(),
                    "calls": dict(self.calls), "tokens": dict(self.tokens),
                })
                self.written = version


@register_weight_loader_v2_supported_method
class OnlineHadamardLinearMethod(UnquantizedLinearMethod):
    """Dense weights; the input is Hadamard-transformed per token (``OnlineHadamardLinear``) before the GEMM."""

    def __init__(self, prefix: str, block: int, recorder: _Recorder):
        super().__init__()
        self.prefix = prefix
        self.block = block
        self.recorder = recorder

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        self.recorder.count(self.prefix, x)
        return super().apply(layer, online_transform(x, self.block), bias)


@register_quantization_config(METHOD_NAME)
class OnlineHadamardConfig(QuantizationConfig):
    """The online Hadamard transforms of the planned linears; every weight stays dense."""

    def __init__(self, payload: dict):
        super().__init__()
        if "plan" not in payload:
            raise ValueError(
                "this checkpoint needs QuaRot's online Hadamard transforms, and nothing says which of the model's linears "
                "they act on: evaluate it with python -m eval --qa-backend vllm, which passes the plan to the engine"
            )
        self.plan = OnlineHadamardPlan.from_json(payload["plan"])
        self.record_prefix = payload.get("record_prefix")
        self._recorder: _Recorder | None = None

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state["_recorder"] = None
        return state

    # -- QuantizationConfig interface --------------------------------------------------------

    def get_name(self) -> str:
        return METHOD_NAME

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "OnlineHadamardConfig":
        return cls(config)

    def recorder(self) -> _Recorder:
        if self._recorder is None or self._recorder.pid != os.getpid():
            self._recorder = _Recorder(self.record_prefix, self.plan)
        return self._recorder

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        if isinstance(layer, LinearBase):
            tp_size = int(getattr(layer, "tp_size", 1) or 1)
            input_size = int(getattr(layer, "input_size", 0) or 0)
            block = layer_decision(self.plan, prefix, self.packed_modules_mapping,
                                   tp_size=tp_size, input_size=input_size)
            recorder = self.recorder()
            recorder.add_layer({
                "prefix": prefix, "kind": type(layer).__name__,
                "logical": logical_names(prefix, self.packed_modules_mapping),
                "block": block, "tp_size": tp_size, "input_size": input_size,
                "output_size": int(getattr(layer, "output_size", 0) or 0),
            })
            return UnquantizedLinearMethod() if block is None else OnlineHadamardLinearMethod(prefix, block, recorder)
        if isinstance(layer, VocabParallelEmbedding):  # embeddings and the LM head: untouched, as in the loader
            return UnquantizedEmbeddingMethod()
        if _ExpertLayer is not None and isinstance(layer, _ExpertLayer):
            raise ValueError(f"{prefix}: routed experts are not supported by the online-Hadamard method")
        return None
