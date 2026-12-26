"""AutoQuant's vLLM method on vLLM's own layers, on 1, 2, 4 and 8 tensor-parallel ranks (skipped where vLLM is not installed).

Every rank is a process on the CPU with vLLM's distributed state over gloo. It builds vLLM's ``LlamaMLP`` (the MLP of its
Llama, Qwen2 and Qwen3 models) and the output projection of an attention with the method, and loads the full weights with the
layers' own weight loaders, as an engine does. No engine and no GPU: this checks where the method acts, how it splits a
transform and the weight behind it, and the collectives. The kernels are compared in ``test_serving_rows.py``, engines in
``test_eval_qa_vllm_gpu.py``.

* On any number of ranks the outputs are those of the linears that the eval loader wraps, with and without quantized inputs;
  without the transform they are not.
* A plan that the model has no place for, a layer of another size, and linears that vLLM fuses although their inputs
  differ stop the model from being built.
* ``vllm.LLM(path)``: the engine arguments of a marked checkpoint contain the plan, nothing has to be passed.
"""

from __future__ import annotations

import importlib.util
import json
import socket

import pytest
import torch

if importlib.util.find_spec("vllm") is None:
    pytest.skip("needs vLLM", allow_module_level=True)

from auto_quant.serving.plan import KeyCache, Plan  # noqa: E402
from auto_quant.serving.rows import Quantizer, Spec  # noqa: E402

HIDDEN, WIDTH, HEADS, HEAD = 48, 768, 32, 4  # 768 = 12 * 64, as 12288 = 12 * 1024 in Qwen3-8B
MLP, O_PROJ = "model.layers.0.mlp", "model.layers.0.self_attn.o_proj"
A8, A4_GROUPS = Quantizer(8, clip_ratio=0.9), Quantizer(4, groupsize=4)


def _plan(quantizer=None, transform=True):
    down, heads = (WIDTH, HEADS * HEAD) if transform else (0, 0)
    linears = {"layers.0.mlp.down_proj": Spec(WIDTH, down, 1, quantizer),
               "layers.0.self_attn.o_proj": Spec(HEADS * HEAD, heads, HEAD if transform else 1, quantizer)}
    if quantizer is not None:
        linears.update({f"layers.0.mlp.{name}": Spec(HIDDEN, quantizer=quantizer) for name in ("gate_proj", "up_proj")})
    return Plan({name: spec for name, spec in linears.items() if spec.size or spec.quantizer}, {})


def _weights():
    generator = torch.Generator().manual_seed(1)
    shapes = {"gate_proj": (WIDTH, HIDDEN), "up_proj": (WIDTH, HIDDEN), "down_proj": (HIDDEN, WIDTH), "o_proj": (HIDDEN, HEADS * HEAD)}
    return {name: torch.randn(shape, generator=generator) / shape[1] ** 0.5 for name, shape in shapes.items()}


def _inputs():
    generator = torch.Generator().manual_seed(2)
    return [(torch.randn(rows, HIDDEN, generator=generator), torch.randn(rows, HEADS * HEAD, generator=generator)) for rows in (7, 1)]


def _on_the_cpu():
    """vLLM registers operations for the device of its platform, a GPU where CUDA is installed."""
    from auto_quant.serving import vllm_plugin

    if not torch._C._dispatch_has_kernel_for_dispatch_key("vllm::auto_quant_rows", "CPU"):
        torch.library.impl("vllm::auto_quant_rows", "CPU", vllm_plugin._rows_op)
        torch.library.impl("vllm::auto_quant_swiglu_rows", "CPU", vllm_plugin._swiglu_op)


def _config(plan):
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    from auto_quant.serving.vllm_plugin import AutoQuantConfig

    config = AutoQuantConfig.from_config({"plan": json.loads(json.dumps(plan.to_json()))})
    config.packed_modules_mapping = Qwen3ForCausalLM.packed_modules_mapping  # as configure_quant_config does
    return config


def _build(plan):
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.models.llama import LlamaMLP

    config = _config(plan)
    mlp = LlamaMLP(HIDDEN, WIDTH, "silu", quant_config=config, prefix=MLP)
    o_proj = RowParallelLinear(HEADS * HEAD, HIDDEN, bias=False, quant_config=config, prefix=O_PROJ)
    weights = _weights()
    fused = mlp.gate_up_proj.weight
    for index, name in enumerate(("gate_proj", "up_proj")):
        fused.weight_loader(fused, weights[name], index)
    mlp.down_proj.weight.weight_loader(mlp.down_proj.weight, weights["down_proj"])
    o_proj.weight.weight_loader(o_proj.weight, weights["o_proj"])
    for layer in (mlp.gate_up_proj, mlp.down_proj, o_proj):
        layer.quant_method.process_weights_after_loading(layer)
    return config, mlp, o_proj


def _rank(rank, ranks, port, directory, jobs):
    """One tensor-parallel rank: the outputs of all jobs, with what the method reports."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import get_tensor_model_parallel_rank, get_tp_group, parallel_state

    torch.set_num_threads(1)
    _on_the_cpu()
    parallel_state.set_custom_all_reduce(False)
    with set_current_vllm_config(VllmConfig()), torch.no_grad():
        parallel_state.init_distributed_environment(
            world_size=ranks, rank=rank, distributed_init_method=f"tcp://127.0.0.1:{port}", local_rank=rank, backend="gloo")
        parallel_state.ensure_model_parallel_initialized(ranks, 1)
        get_tp_group().use_custom_op_call = False
        at, results = get_tensor_model_parallel_rank(), []
        for plan in jobs:
            config, mlp, o_proj = _build(Plan.from_json(plan))
            outputs = []
            for x, heads in _inputs():
                outputs += [mlp(x), o_proj(heads.chunk(ranks, 1)[at])[0]]
            sites = {(s.name, s.role): (s.rows.ranks, int(s.count)) for s in config.sites.values()}
            results.append((outputs, sites, config.verified))
        torch.save(results, f"{directory}/{rank}.pt")
        torch.distributed.barrier()


_ONLY_GLOO = {"CUDA_VISIBLE_DEVICES": "", "VLLM_DISABLE_PYNCCL": "1", "VLLM_ALLREDUCE_USE_SYMM_MEM": "0"}
JOBS = {"transforms": _plan(), "transforms and A8": _plan(A8), "transforms and A4 in groups": _plan(A4_GROUPS), "A8": _plan(A8, False)}


def _expected(plan):
    """The same with the wrappers of the eval loader."""
    from auto_quant.algorithms.quantization.act import ActQuantWrapper
    from auto_quant.algorithms.transforms.rotation.online_hadamard import HadamardInput, OnlineHadamardLinear

    linears = {}
    for name, weight in _weights().items():
        linear = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        linear.weight = torch.nn.Parameter(weight)
        spec = plan.linears.get(f"layers.0.{'self_attn' if name == 'o_proj' else 'mlp'}.{name}")
        if spec is not None and spec.quantizer is not None:
            q = spec.quantizer
            linear = ActQuantWrapper(linear)
            linear.quantizer.configure(bits=q.bits, groupsize=q.groupsize, sym=q.sym, clip_ratio=q.clip_ratio)
        if spec is not None and spec.size:
            linear = OnlineHadamardLinear(linear, HadamardInput(heads=HEADS if name == "o_proj" else None))
        linears[name] = linear
    with torch.no_grad():
        out = []
        for x, heads in _inputs():
            z = torch.nn.functional.silu(linears["gate_proj"](x)) * linears["up_proj"](x)
            out += [linears["down_proj"](z), linears["o_proj"](heads)]
    return out


@pytest.mark.parametrize("ranks", [1, 2, 4, 8])
def test_the_layers_compute_what_the_loader_does(ranks, tmp_path, monkeypatch):
    for name, value in _ONLY_GLOO.items():  # for the ranks: read when they start
        monkeypatch.setenv(name, value)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    plans = {name: plan for name, plan in JOBS.items() if ranks < 8 or "groups" not in name}  # 8 ranks hold 2 features of a run
    jobs = [plan.to_json() for plan in plans.values()]
    torch.multiprocessing.spawn(_rank, args=(ranks, port, str(tmp_path), jobs), nprocs=ranks)
    plain = _expected(Plan({}, {}))
    for rank in range(ranks):
        results = torch.load(tmp_path / f"{rank}.pt", weights_only=False)
        for (name, plan), (outputs, sites, verified) in zip(plans.items(), results, strict=True):
            assert verified and {count for _, count in sites.values()} == {8}, name
            assert sites["layers.0.mlp.down_proj", "row_parallel"][0] == ranks
            assert len(sites) == (2 if name == "transforms" else 3)
            for got, want, other in zip(outputs, _expected(plan), plain, strict=True):
                # with a quantizer a sum rounded otherwise can take the next code
                limit = 1e-5 if name == "transforms" else 0.02
                assert (got - want).norm() < limit * want.norm(), name
                if "transforms" in name:
                    assert (got - other).norm() > 0.5 * want.norm(), name


@pytest.fixture
def one_rank():
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with set_current_vllm_config(VllmConfig()):
        if not parallel_state.model_parallel_is_initialized():
            parallel_state.init_distributed_environment(
                world_size=1, rank=0, distributed_init_method=f"tcp://127.0.0.1:{port}", local_rank=0, backend="gloo")
            parallel_state.ensure_model_parallel_initialized(1, 1)
        yield


def test_a_plan_that_does_not_fit_the_model_stops_it(one_rank):
    down = "layers.0.mlp.down_proj"
    with pytest.raises(ValueError, match="768 input features, the plan 64"):
        _build(Plan({down: Spec(64, 64)}, {}))
    with pytest.raises(ValueError, match="do not all have the same input"):
        _build(Plan({"layers.0.mlp.gate_proj": Spec(HIDDEN, quantizer=A8)}, {}))
    with pytest.raises(RuntimeError, match="no place for 1 of the inputs .* layers.1.mlp.down_proj"):
        _build(Plan({down: Spec(WIDTH, WIDTH), "layers.1.mlp.down_proj": Spec(WIDTH, WIDTH)}, {}))
    with pytest.raises(RuntimeError, match="no place for 1 of the inputs"):  # nobody asked for the keys
        _build(Plan({}, {"layers.0.self_attn": KeyCache(16, 4, True, Quantizer(4, sym=True))}))


def test_layers_outside_the_plan_stay_as_they_are(one_rank):
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, UnquantizedEmbeddingMethod

    config = _config(_plan())
    head = ParallelLMHead(64, HIDDEN, quant_config=config, prefix="lm_head")
    assert isinstance(head.quant_method, UnquantizedEmbeddingMethod)
    tower = RowParallelLinear(WIDTH, HIDDEN, bias=False, quant_config=config, prefix="visual.layers.0.mlp.down_proj")
    assert tower.quant_method.site is None and not config.sites
    with pytest.raises(NotImplementedError, match="draft heads"):
        RowParallelLinear(WIDTH, HIDDEN, bias=False, quant_config=config, prefix="mtp.layers.0.mlp.down_proj")


@pytest.mark.parametrize("quantizers", [{}, {"a_bits": 8}, {"k_bits": 4}])
@pytest.mark.parametrize("rotated", [True, False])
def test_vllm_finds_the_plan_of_a_checkpoint(rotated, quantizers, tmp_path):
    from _tiny_lm import write_tiny_checkpoint, write_tiny_rotated_checkpoint
    from vllm.config import LoadConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader.weight_utils import get_quant_config

    import auto_quant.serving.vllm_plugin as plugin  # an installed AutoQuant is imported by vLLM (entry point)
    from auto_quant.algorithms.transforms.rotation.record import write_settings
    from auto_quant.serving.plan import serving_plan
    from eval.vllm_serving import engine_kwargs

    if rotated:
        path, _ = write_tiny_rotated_checkpoint(tmp_path / "model")
        settings = json.loads((path / "quant_config.json").read_text())
    else:
        path, settings = write_tiny_checkpoint(tmp_path / "model"), {}
    if quantizers:
        write_settings(path, {**settings, **quantizers})
    common = {"model": str(path), "dtype": "float32", "max_model_len": 64, "skip_tokenizer_init": True}
    model_config = EngineArgs(**common).create_model_config()
    if not rotated and not quantizers:
        assert model_config.quantization is None
        return
    assert model_config.quantization in plugin.METHODS and model_config.enforce_eager is False
    assert get_quant_config(model_config, LoadConfig()).plan == serving_plan(path)
    # what the evaluation resolved takes the place of the checkpoint's own settings
    told = EngineArgs(**engine_kwargs(Plan({}, {}), common)).create_model_config()
    assert not get_quant_config(told, LoadConfig()).plan
