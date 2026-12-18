"""The online-Hadamard method on vLLM's own layers, on CPU (skipped where vLLM is not installed).

Builds vLLM's ``Qwen2MLP`` (the MLP class of its Qwen2 and Qwen3 models) with the
method's config in a one-rank vLLM parallel state, as the model loader does
(``packed_modules_mapping`` of ``Qwen3ForCausalLM``, the checkpoint's module
prefixes). No engine and no GPU: this checks where and how the method acts in
vLLM's layer code, not its kernels (``test_eval_qa_vllm_gpu.py``).

* ``down_proj`` gets the transform method, ``gate_up_proj`` the stock one;
* the GEMM of ``down_proj`` receives ``H z`` for the SwiGLU output
  ``z = SiLU(gate) * up``, the transform once, and the MLP output is the eval
  loader's ``OnlineHadamardLinear`` on the same ``z`` bit for bit: float32 and
  bfloat16, prefill and decode shapes, width 96 and the Qwen3-8B width 12288
  (both with the non-symmetric factor 12);
* negative controls: the stock method (no transform) and a second transform
  give another output;
* the inventory and counters the worker checks are written and pass its checks;
* a planned linear fused with an unplanned one, and a layer of another width,
  stop the model from being built.
"""

from __future__ import annotations

import socket
import time

import pytest
import torch

vllm = pytest.importorskip("vllm")
if "test.double" in getattr(vllm, "__version__", ""):
    pytest.skip("the vLLM test double is on the path, not vLLM", allow_module_level=True)
pytest.importorskip("vllm.model_executor.models.qwen2")

import eval.vllm_online_hadamard as oh  # noqa: E402
from eval.vllm_online_hadamard import (  # noqa: E402
    OnlineHadamardPlan,
    check_coverage,
    check_runtime,
    describe_transform,
    online_transform,
    wait_runtime,
)

PREFIX = "model.layers.0.mlp"


@pytest.fixture(scope="module", autouse=True)
def vllm_state():
    """A current vLLM config and a one-rank tensor-parallel group on the CPU."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with set_current_vllm_config(VllmConfig()):
        parallel_state.init_distributed_environment(
            world_size=1, rank=0, distributed_init_method=f"tcp://127.0.0.1:{port}", local_rank=0, backend="gloo")
        parallel_state.ensure_model_parallel_initialized(1, 1)
        yield


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _config(tmp_path, width, linears=(f"{PREFIX}.down_proj",)):
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    from eval.vllm_online_hadamard_plugin import OnlineHadamardConfig

    plan = OnlineHadamardPlan(linears=tuple(linears), width=width, transform=describe_transform(width))
    config = OnlineHadamardConfig.from_config_dict_json(oh.engine_payload(plan, tmp_path / "replica0.hadamard"))
    config.packed_modules_mapping = Qwen3ForCausalLM.packed_modules_mapping  # as configure_quant_config does
    return plan, config


def _mlp(hidden, width, dtype, quant_config, seed=0):
    from vllm.model_executor.models.qwen2 import Qwen2MLP

    mlp = Qwen2MLP(hidden, width, "silu", quant_config=quant_config, prefix=PREFIX)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in mlp.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) / parameter.shape[-1] ** 0.5)
    return mlp.to(dtype).eval()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("hidden, width", [(48, 96), (4096, 12288)])
def test_the_transform_runs_once_between_swiglu_and_the_down_gemm(hidden, width, dtype, tmp_path, monkeypatch):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from eval.vllm_online_hadamard_plugin import OnlineHadamardLinearMethod

    plan, config = _config(tmp_path, width)
    mlp = _mlp(hidden, width, dtype, config)
    assert type(mlp.down_proj.quant_method) is OnlineHadamardLinearMethod
    assert type(mlp.gate_up_proj.quant_method) is UnquantizedLinearMethod
    assert mlp.down_proj.tp_size == 1 and mlp.down_proj.input_size == width

    gemm_inputs, swiglu = [], []
    stock_apply = UnquantizedLinearMethod.apply

    def spy(self, layer, x, bias=None):  # every dense GEMM of the MLP
        gemm_inputs.append((layer, x.detach().clone()))
        return stock_apply(self, layer, x, bias)

    monkeypatch.setattr(UnquantizedLinearMethod, "apply", spy)
    mlp.act_fn.register_forward_hook(lambda module, args, out: swiglu.append(out.detach().clone()))
    tokens = 0
    for rows in (7, 1):  # prefill tokens, one decode token
        x = torch.randn(rows, hidden, generator=torch.Generator().manual_seed(rows)).to(dtype)
        gemm_inputs.clear()
        swiglu.clear()
        with torch.no_grad():
            out = mlp(x)
        tokens += rows
        (z,) = swiglu
        assert z.shape == (rows, width) and z.dtype == dtype
        assert [layer for layer, _ in gemm_inputs] == [mlp.gate_up_proj, mlp.down_proj]
        assert torch.equal(_bits(gemm_inputs[0][1]), _bits(x))  # the fused gate/up GEMM sees the block input
        down_input = gemm_inputs[1][1]
        assert torch.equal(_bits(down_input), _bits(online_transform(z)))
        assert not torch.equal(down_input, z)
        with torch.no_grad():
            gate, up = torch.nn.functional.linear(x, mlp.gate_up_proj.weight).chunk(2, dim=-1)
            assert torch.allclose(z.float(), (torch.nn.functional.silu(gate) * up).float(), rtol=1e-2, atol=1e-3)
            expected = torch.nn.functional.linear(online_transform(z), mlp.down_proj.weight)
            assert torch.equal(_bits(out), _bits(expected))
            missing = torch.nn.functional.linear(z, mlp.down_proj.weight)
            doubled = torch.nn.functional.linear(online_transform(online_transform(z)), mlp.down_proj.weight)
        scale = expected.float().norm()
        assert (missing.float() - expected.float()).norm() > 0.5 * scale
        assert (doubled.float() - expected.float()).norm() > 0.5 * scale
        _loader_output_matches(z, mlp.down_proj.weight, out)

    # what the worker checks: the inventory, then the counters once the engine is quiet
    finished = time.time()
    inventory = oh.read_json(oh.inventory_path(config.record_prefix))
    coverage = check_coverage(plan, inventory)
    assert coverage["coverage"] == "exact" and coverage["layer_kinds"] == ["RowParallelLinear"]
    assert coverage["vllm_layers_transformed"] == 1 and coverage["vllm_layers_plain"] == 1
    by_prefix = {layer["prefix"]: layer for layer in inventory["layers"]}
    assert by_prefix[f"{PREFIX}.gate_up_proj"]["logical"] == [f"{PREFIX}.gate_proj", f"{PREFIX}.up_proj"]
    assert by_prefix[f"{PREFIX}.gate_up_proj"]["kind"] == "MergedColumnParallelLinear"
    runtime = check_runtime(inventory, None, wait_runtime(config.record_prefix, after=finished, timeout_s=20))
    assert runtime["tokens_per_layer"] == tokens and runtime["calls_per_layer"] == {"min": 2, "max": 2}


def _loader_output_matches(z, weight, out):
    """The eval loader's wrapper on the same SwiGLU output (when ``auto_quant`` imports here)."""
    try:
        from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear
    except ImportError:
        return
    linear = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    linear.weight = torch.nn.Parameter(weight.detach().clone())
    with torch.no_grad():
        reference = OnlineHadamardLinear(linear)(z)
    assert torch.equal(_bits(reference), _bits(out))


def test_the_stock_method_is_another_model(tmp_path):
    """The same weights without the method: what vLLM computes for a rotated checkpoint on its own."""
    _, config = _config(tmp_path, 96)
    with_method, stock = _mlp(48, 96, torch.float32, config), _mlp(48, 96, torch.float32, None)
    for a, b in zip(with_method.parameters(), stock.parameters(), strict=True):
        assert torch.equal(a, b)
    x = torch.randn(5, 48, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        transformed, plain = with_method(x), stock(x)
    assert (transformed - plain).norm() > 0.5 * transformed.norm()


def test_layers_the_plan_cannot_cover_stop_the_build(tmp_path):
    _, fused = _config(tmp_path, 96, linears=(f"{PREFIX}.gate_proj",))
    with pytest.raises(ValueError, match="cannot be both transformed and not"):
        _mlp(48, 96, torch.float32, fused)
    _, narrow = _config(tmp_path, 64)  # the plan's width is not the layer's
    with pytest.raises(ValueError, match="96 input features, the plan transforms 64"):
        _mlp(48, 96, torch.float32, narrow)


def test_embeddings_and_the_head_stay_unquantized(tmp_path):
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
        VocabParallelEmbedding,
    )

    _, config = _config(tmp_path, 96)
    embedding = VocabParallelEmbedding(64, 48, quant_config=config)
    head = ParallelLMHead(64, 48, quant_config=config, prefix="lm_head")
    assert type(embedding.quant_method) is UnquantizedEmbeddingMethod
    assert type(head.quant_method) is UnquantizedEmbeddingMethod
    inventory = oh.read_json(oh.inventory_path(config.record_prefix))
    assert inventory is None or not any(layer["transformed"] for layer in inventory["layers"])
