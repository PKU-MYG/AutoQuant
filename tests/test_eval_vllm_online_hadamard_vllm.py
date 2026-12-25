"""The online-Hadamard method on vLLM's own layers, on CPU (skipped where vLLM is not installed).

Builds vLLM's ``LlamaMLP`` (the MLP class of its Llama, Qwen2 and Qwen3 models) and the
output projection of its attentions with the method's config in a one-rank vLLM parallel
state, as the model loader does (``packed_modules_mapping`` of ``Qwen3ForCausalLM``, the
checkpoint's module prefixes). No engine and no GPU: this checks where and how the method acts in
vLLM's layer code, not its kernels (``test_eval_qa_vllm_gpu.py``).

* ``down_proj`` and ``o_proj`` get the transform method, ``gate_up_proj`` the stock one;
* the GEMM of ``down_proj`` receives ``H z`` for the SwiGLU output
  ``z = SiLU(gate) * up``, the transform once, and the MLP output is the eval
  loader's ``OnlineHadamardLinear`` on the same ``z`` bit for bit: float32 and
  bfloat16, prefill and decode shapes, width 96 and the Qwen3-8B width 12288
  (both with the non-symmetric factor 12); ``o_proj`` likewise, across 12 and 32 heads;
* negative controls: the stock method (no transform) and a second transform
  give another output;
* the inventory and counters the worker checks are written and pass its checks;
* a planned linear fused with an unplanned one, and a layer of another width,
  stop the model from being built, and so does a checkpoint without a plan;
* vLLM's own way from a checkpoint to the method (engine arguments, model config,
  quantization config): with the worker's arguments it gets the plan, without them
  it refuses the checkpoint.
"""

from __future__ import annotations

import json
import socket
import time

import pytest
import torch

vllm = pytest.importorskip("vllm")
if "test.double" in getattr(vllm, "__version__", ""):
    pytest.skip("the vLLM test double is on the path, not vLLM", allow_module_level=True)
pytest.importorskip("vllm.model_executor.models.llama")

import eval.vllm_online_hadamard as oh  # noqa: E402
from eval.vllm_online_hadamard import (  # noqa: E402
    METHOD_NAME,
    OnlineHadamardPlan,
    check_coverage,
    check_runtime,
    online_transform,
)

PREFIX = "model.layers.0.mlp"
DOWN, O_PROJ = f"{PREFIX}.down_proj", "model.layers.0.self_attn.o_proj"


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


def _config(tmp_path, linears):
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    from eval.vllm_online_hadamard_plugin import OnlineHadamardConfig

    plan = OnlineHadamardPlan.of(linears)
    config = OnlineHadamardConfig.from_config(oh.engine_payload(plan, tmp_path / "replica0.hadamard"))
    config.packed_modules_mapping = Qwen3ForCausalLM.packed_modules_mapping  # as configure_quant_config does
    return plan, config


def _filled(module, dtype, seed=0):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) / parameter.shape[-1] ** 0.5)
    return module.to(dtype).eval()


def _mlp(hidden, width, dtype, quant_config):
    from vllm.model_executor.models.llama import LlamaMLP

    return _filled(LlamaMLP(hidden, width, "silu", quant_config=quant_config, prefix=PREFIX), dtype)


def _check_records(plan, config, tokens, calls, since):
    """What the worker checks: the inventory, then the counters once the engine is quiet."""
    inventory = oh.read_json(oh.inventory_path(config.record_prefix))
    coverage = check_coverage(plan, inventory)
    assert coverage["coverage"] == "exact" and coverage["layer_kinds"] == ["RowParallelLinear"]
    assert coverage["vllm_layers_transformed"] == len(plan.linears)
    deadline, after = time.monotonic() + 20, None
    while (after is None or after["written_at"] < since) and time.monotonic() < deadline:
        time.sleep(0.1)
        after = oh.read_json(oh.runtime_path(config.record_prefix))
    runtime = check_runtime(inventory, None, after)
    assert runtime["tokens_per_layer"] == tokens and runtime["calls_per_layer"] == {"min": calls, "max": calls}
    return {layer["prefix"]: layer for layer in inventory["layers"]}, coverage


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("hidden, width", [(48, 96), (4096, 12288)])
def test_the_transform_runs_once_between_swiglu_and_the_down_gemm(hidden, width, dtype, tmp_path, monkeypatch):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from eval.vllm_online_hadamard_plugin import OnlineHadamardLinearMethod

    plan, config = _config(tmp_path, {DOWN: (width, 1)})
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
        assert torch.equal(_bits(gemm_inputs[1][1]), _bits(online_transform(z)))
        assert not torch.equal(gemm_inputs[1][1], z)
        with torch.no_grad():
            gate, up = torch.nn.functional.linear(x, mlp.gate_up_proj.weight).chunk(2, dim=-1)
            assert torch.allclose(z.float(), (torch.nn.functional.silu(gate) * up).float(), rtol=1e-2, atol=1e-3)
        _the_transform_matters(z, mlp.down_proj.weight, out, 1)

    layers, coverage = _check_records(plan, config, tokens, 2, time.time())
    assert coverage["vllm_layers_plain"] == 1
    assert layers[f"{PREFIX}.gate_up_proj"]["logical"] == [f"{PREFIX}.gate_proj", f"{PREFIX}.up_proj"]
    assert layers[f"{PREFIX}.gate_up_proj"]["kind"] == "MergedColumnParallelLinear"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("heads, size", [(12, 4), (32, 128)])
def test_the_attention_output_is_mixed_across_the_heads(heads, size, dtype, tmp_path):
    """As in vLLM's attentions: ``o_proj`` on ``(tokens, heads * head_dim)``, the heads side by side."""
    from vllm.model_executor.layers.linear import RowParallelLinear

    from eval.vllm_online_hadamard_plugin import OnlineHadamardLinearMethod

    width = heads * size
    plan, config = _config(tmp_path, {O_PROJ: (width, size)})
    o_proj = _filled(RowParallelLinear(width, 64, bias=False, quant_config=config, prefix=O_PROJ), dtype)
    assert type(o_proj.quant_method) is OnlineHadamardLinearMethod and o_proj.quant_method.block == size
    for rows in (7, 1):
        x = torch.randn(rows, width, generator=torch.Generator().manual_seed(rows)).to(dtype)
        with torch.no_grad():
            out, _ = o_proj(x)
        _the_transform_matters(x, o_proj.weight, out, size)
    _check_records(plan, config, 8, 2, time.time())


def _the_transform_matters(z, weight, out, block):
    """``out`` is the product with the input ``z`` transformed once, as in the eval loader's wrapper, and not with
    it transformed never or twice."""
    linear = torch.nn.functional.linear
    with torch.no_grad():
        expected = linear(online_transform(z, block), weight)
        assert torch.equal(_bits(out), _bits(expected))
        for wrong in (z, online_transform(online_transform(z, block), block)):
            assert (linear(wrong, weight).float() - expected.float()).norm() > 0.5 * expected.float().norm()
    try:
        from auto_quant.algorithms.transforms.rotation.online_hadamard import HadamardInput, OnlineHadamardLinear
    except ImportError:  # auto_quant need not import where vLLM runs
        return
    inner = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    inner.weight = torch.nn.Parameter(weight.detach().clone())
    with torch.no_grad():
        reference = OnlineHadamardLinear(inner, HadamardInput(heads=None if block == 1 else z.shape[-1] // block))(z)
    assert torch.equal(_bits(reference), _bits(out))


def test_the_stock_method_is_another_model(tmp_path):
    """The same weights without the method: what vLLM would compute for a rotated checkpoint on its own."""
    _, config = _config(tmp_path, {DOWN: (96, 1)})
    with_method, stock = _mlp(48, 96, torch.float32, config), _mlp(48, 96, torch.float32, None)
    for a, b in zip(with_method.parameters(), stock.parameters(), strict=True):
        assert torch.equal(a, b)
    x = torch.randn(5, 48, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        transformed, plain = with_method(x), stock(x)
    assert (transformed - plain).norm() > 0.5 * transformed.norm()


def test_layers_the_plan_cannot_cover_stop_the_build(tmp_path):
    from eval.vllm_online_hadamard_plugin import OnlineHadamardConfig

    _, fused = _config(tmp_path, {f"{PREFIX}.gate_proj": (48, 1)})
    with pytest.raises(ValueError, match="cannot be both transformed and not"):
        _mlp(48, 96, torch.float32, fused)
    _, narrow = _config(tmp_path, {DOWN: (64, 1)})  # the plan's width is not the layer's
    with pytest.raises(ValueError, match="96 input features, the plan transforms 64"):
        _mlp(48, 96, torch.float32, narrow)
    # the mark of a checkpoint alone does not say which of vLLM's layers need a transform
    with pytest.raises(ValueError, match="nothing says which"):
        OnlineHadamardConfig.from_config({"quant_method": METHOD_NAME, "rotation": {"online_compensation": True}})


def test_embeddings_and_the_head_stay_unquantized(tmp_path):
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
        VocabParallelEmbedding,
    )

    _, config = _config(tmp_path, {DOWN: (96, 1)})
    embedding = VocabParallelEmbedding(64, 48, quant_config=config)
    head = ParallelLMHead(64, 48, quant_config=config, prefix="lm_head")
    assert type(embedding.quant_method) is UnquantizedEmbeddingMethod
    assert type(head.quant_method) is UnquantizedEmbeddingMethod
    inventory = oh.read_json(oh.inventory_path(config.record_prefix))
    assert inventory is None or all(layer["block"] is None for layer in inventory["layers"])


@pytest.mark.parametrize("marked", [True, False])
def test_vllm_reads_the_plan_instead_of_the_mark(marked, tmp_path):
    """From engine arguments to the method as an engine starts, for an export of this release (``marked`` in its
    config.json) and one of an earlier release (it needs a transform, and only this repository's files say so)."""
    pytest.importorskip("auto_quant")
    from _tiny_lm import write_tiny_rotated_checkpoint
    from vllm.config import LoadConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader.weight_utils import get_quant_config

    import eval.vllm_online_hadamard_plugin  # noqa: F401 - registers the method, as the worker does
    from eval.vllm_online_hadamard import OnlineHadamardPlan, engine_kwargs

    path, _ = write_tiny_rotated_checkpoint(tmp_path / "model")
    config_json = json.loads((path / "config.json").read_text())
    assert config_json["quantization_config"]["quant_method"] == METHOD_NAME
    if not marked:
        del config_json["quantization_config"]
        (path / "config.json").write_text(json.dumps(config_json))
    common = {"model": str(path), "dtype": "float32", "max_model_len": 64, "enforce_eager": True, "skip_tokenizer_init": True}
    plan = OnlineHadamardPlan.of({DOWN: (96, 1), O_PROJ: (48, 4)})
    model_config = EngineArgs(**engine_kwargs(common, plan, tmp_path / "replica0.hadamard")).create_model_config()
    assert model_config.quantization == METHOD_NAME
    config = get_quant_config(model_config, LoadConfig())
    assert config.plan.linears == plan.linears and config.record_prefix == str(tmp_path / "replica0.hadamard")

    stock = EngineArgs(**common).create_model_config()
    if marked:  # the method is known to this process, but nothing gives it a plan
        with pytest.raises(ValueError, match="nothing says which"):
            get_quant_config(stock, LoadConfig())
    else:  # nothing in the checkpoint warns vLLM
        assert stock.quantization is None
