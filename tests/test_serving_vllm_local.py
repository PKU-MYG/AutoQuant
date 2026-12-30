"""A local rotation, ``H (d * (x - m))`` and ``W m``, on vLLM's own layers (skipped where vLLM is not installed).

As in ``test_serving_vllm_layers.py`` every rank is a process on the CPU that loads full weights through the layers' own
loaders. The layers are those into which vLLM fuses Qwen4's linears: q, k and v (with fewer keys than ranks), the four parts of
a linear attention's input, gate and up, and the two projections back. None of them has a bias in the architecture.

* On 1, 2 and 4 ranks the outputs are ``transform_rows`` (and the fake quantizer), the stored weight and the constant.
* The experts' constants are one table per rank, numbered as the router does.
* The token index keeps a method type of its own; constants without a place, for a part of a fused linear or on a linear with
  a bias stop the model.
"""

from __future__ import annotations

import hashlib
import importlib.util
import socket
import types

import pytest
import torch

if importlib.util.find_spec("vllm") is None:
    pytest.skip("needs vLLM", allow_module_level=True)

from safetensors.torch import save_file  # noqa: E402
from test_serving_vllm_layers import _ONLY_GLOO, _on_the_cpu, one_rank  # noqa: E402, F401

from auto_quant.serving.plan import Plan, State, state_key  # noqa: E402
from auto_quant.serving.rows import Quantizer, Spec  # noqa: E402

HIDDEN, HEADS, KV_HEADS, HEAD, WIDTH, EXPERTS = 64, 8, 2, 16, 32, 6
ATTENTION, GDN, SHARED, MOE = (f"layers.0.{part}" for part in ("self_attn", "linear_attn", "mlp.shared_expert", "mlp.experts"))
#: name -> (outputs, inputs, scale, shift)
LINEARS = {
    f"{ATTENTION}.q_proj": (2 * HEADS * HEAD, HIDDEN, "in", "in"),  # the queries and their gate
    f"{ATTENTION}.k_proj": (KV_HEADS * HEAD, HIDDEN, "in", "in"),
    f"{ATTENTION}.v_proj": (KV_HEADS * HEAD, HIDDEN, "in", "in"),
    f"{ATTENTION}.o_proj": (HIDDEN, HEADS * HEAD, "out", "out"),
    f"{GDN}.in_proj_qkv": (96, HIDDEN, "in", "in"),
    f"{GDN}.in_proj_z": (64, HIDDEN, "in", "in"),
    f"{GDN}.in_proj_b": (8, HIDDEN, "in", "in"),
    f"{GDN}.in_proj_a": (8, HIDDEN, "in", "in"),
    f"{SHARED}.gate_proj": (WIDTH, HIDDEN, "in", "in"),
    f"{SHARED}.up_proj": (WIDTH, HIDDEN, "in", "in"),
    f"{SHARED}.down_proj": (HIDDEN, WIDTH, None, "down"),
}
FUSED = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"],
         "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"], "in_proj_ba": ["in_proj_b", "in_proj_a"]}


def _random(seed, *shape):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _weights():
    return {name: _random(index, out, features) / features**0.5 for index, (name, (out, features, *_)) in enumerate(LINEARS.items())}


def _state(directory):
    tensors = {f"0000.scale.{key}": _random(50 + i, size).exp() for i, (key, size) in enumerate((("in", HIDDEN), ("out", HEADS * HEAD)))}
    tensors.update({f"0000.mean.{key}": _random(60 + i, size) * 3
                    for i, (key, size) in enumerate((("in", HIDDEN), ("out", HEADS * HEAD), ("down", WIDTH)))})
    tensors.update({state_key(name, "offset"): _random(70 + i, out) * 2 for i, (name, (out, *_)) in enumerate(LINEARS.items())})
    for expert in range(EXPERTS):
        for i, name in enumerate(("gate_proj", "up_proj")):
            tensors[state_key(f"{MOE}.{expert}.{name}", "offset")] = _random(100 + 2 * expert + i, WIDTH)
    file = directory / "online_rotation.safetensors"
    save_file(tensors, file)
    return State(str(file), hashlib.sha256(file.read_bytes()).hexdigest())


def _plan(state, quantizer=None, **changes):
    def spec(features, scale, shift):
        return Spec(features, features, 1, quantizer, scale and f"0000.scale.{scale}", shift and f"0000.mean.{shift}")

    linears = {name: spec(*rest) for name, (_, *rest) in LINEARS.items()}
    return Plan(**{"linears": linears, "keys": {}, "offsets": dict.fromkeys(LINEARS, 1), "state": state, **changes})


def _config(plan):
    from auto_quant.serving.vllm_plugin import LocalRotationConfig

    config = LocalRotationConfig.from_config({"plan": plan.to_json()})
    config.packed_modules_mapping = FUSED
    return config


def _build(config, bias=False):
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear

    def common(name):
        return {"bias": bias, "quant_config": config, "prefix": f"model.{name}"}

    layers = {
        f"{ATTENTION}.qkv_proj": QKVParallelLinear(HIDDEN, HEAD, 2 * HEADS, KV_HEADS, **common(f"{ATTENTION}.qkv_proj")),
        f"{ATTENTION}.o_proj": RowParallelLinear(HEADS * HEAD, HIDDEN, **common(f"{ATTENTION}.o_proj")),
        f"{GDN}.in_proj_qkvz": MergedColumnParallelLinear(HIDDEN, [32, 32, 32, 64], **common(f"{GDN}.in_proj_qkvz")),
        f"{GDN}.in_proj_ba": MergedColumnParallelLinear(HIDDEN, [8, 8], **common(f"{GDN}.in_proj_ba")),
        f"{SHARED}.gate_up_proj": MergedColumnParallelLinear(HIDDEN, [WIDTH] * 2, **common(f"{SHARED}.gate_up_proj")),
        f"{SHARED}.down_proj": RowParallelLinear(WIDTH, HIDDEN, **common(f"{SHARED}.down_proj")),
    }
    shards = {"q_proj": ("q",), "k_proj": ("k",), "v_proj": ("v",), "in_proj_qkv": ((0, 1, 2),), "in_proj_z": (3,),
              "in_proj_b": (0,), "in_proj_a": (1,), "gate_proj": (0,), "up_proj": (1,)}
    weights = _weights()
    for name, layer in layers.items():
        for part in config._parts(name):
            layer.weight.weight_loader(layer.weight, weights[part], *shards.get(part.rsplit(".", 1)[1], ()))
    for _ in range(2):  # vLLM may process weights again
        for layer in layers.values():
            layer.quant_method.process_weights_after_loading(layer)
    return layers


def _input(features):
    return _random(200 + features, 5, features) + 1


def _slices(name, ranks, rank):
    """The outputs of the fused linear ``name`` that a rank has, as columns of its parts side by side."""
    if name.endswith("qkv_proj"):
        kv = min(ranks, KV_HEADS)
        sizes = [(2 * HEADS * HEAD, ranks, rank), *[(KV_HEADS * HEAD, kv, rank * kv // ranks)] * 2]
    else:
        parts = {"in_proj_qkvz": [32, 32, 32, 64], "in_proj_ba": [8, 8], "gate_up_proj": [WIDTH] * 2}[name.rsplit(".", 1)[1]]
        sizes = [(size, ranks, rank) for size in parts]
    start, columns = 0, []
    for size, split, at in sizes:
        columns.append(torch.arange(start, start + size).chunk(split)[at])
        start += size
    return torch.cat(columns)


def _expected(plan, name):
    """What transformers computes: every part of the linear on its own."""
    from auto_quant.algorithms.quantization.act import ActQuantizer
    from auto_quant.algorithms.transforms.rotation.hadamard import transform_rows

    weights, out = _weights(), []
    parent, leaf = name.rsplit(".", 1)
    for part in (f"{parent}.{one}" for one in FUSED.get(leaf, [leaf])):
        spec = plan.linears[part]
        x = transform_rows(_input(spec.features), scale=plan.vector(spec.scale), shift=plan.vector(spec.shift))
        if spec.quantizer is not None:
            quantizer = ActQuantizer()
            quantizer.configure(bits=spec.quantizer.bits, groupsize=-1, sym=spec.quantizer.sym, clip_ratio=1.0)
            quantizer.find_params(x)
            x = quantizer(x)
        out.append(x @ weights[part].T + plan.offsets_of(part)[0])
    return torch.cat(out, 1)


def _rank(rank, ranks, port, directory, jobs):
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
            config = _config(Plan.from_json(plan))
            outputs = {}
            for name, layer in _build(config).items():
                x = _input(config.plan.linears[config._parts(name)[0]].features)
                outputs[name] = layer(x.chunk(ranks, 1)[at] if name.endswith(("o_proj", "down_proj")) else x)[0]
                config.check(layer.quant_method.site)
            results.append((at, outputs, config.complete, sorted(config.loaded_offsets)))
        torch.save(results, f"{directory}/{rank}.pt")
        torch.distributed.barrier()


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_the_layers_compute_the_transform_and_add_the_constant(ranks, tmp_path, monkeypatch):
    for name, value in _ONLY_GLOO.items():
        monkeypatch.setenv(name, value)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    state = _state(tmp_path)
    plans = [_plan(state), _plan(state, Quantizer(8))]
    torch.multiprocessing.spawn(_rank, args=(ranks, port, str(tmp_path), [plan.to_json() for plan in plans]), nprocs=ranks)
    for rank in range(ranks):
        for plan, (at, outputs, complete, loaded) in zip(plans, torch.load(tmp_path / f"{rank}.pt", weights_only=False), strict=True):
            assert complete and loaded == sorted(LINEARS)
            for name, got in outputs.items():
                want = _expected(plan, name)
                if not name.endswith(("o_proj", "down_proj")):
                    want = want[:, _slices(name, ranks, at)]
                assert (got - want).norm() < (0.02 if plan is plans[1] else 1e-5) * want.norm(), (name, ranks, at)


@pytest.mark.parametrize("ranks", [1, 2])
def test_the_table_of_the_experts(ranks, tmp_path):
    from auto_quant.serving.vllm_plugin import RowsMoEMethod, Site

    plan = _plan(_state(tmp_path), linears={}, offsets={f"{MOE}.*.{name}": EXPERTS for name in ("gate_proj", "up_proj")})
    tables = []
    for rank in range(ranks):
        site = Site(MOE, "expert_product", Spec(WIDTH, WIDTH), ranks, rank)
        config = types.SimpleNamespace(plan=plan, device="cpu", loaded_offsets=set())
        method = types.SimpleNamespace(product=site, config=config, offsets=tuple(plan.offsets), moe=types.SimpleNamespace(num_logical_experts=EXPERTS))
        RowsMoEMethod._load_offsets(method)
        assert config.loaded_offsets == set(plan.offsets) and site.offsets.shape == (EXPERTS, 2 * WIDTH // ranks)
        tables.append(site.offsets.chunk(2, 1))
        with pytest.raises(RuntimeError, match="go together"):
            site(torch.zeros(3, 2 * WIDTH // ranks), swiglu=True)
        method.moe.num_logical_experts = EXPERTS + 1
        with pytest.raises(ValueError, match="for 7 experts"):
            RowsMoEMethod._load_offsets(method)
    whole = [torch.cat([table[part] for table in tables], 1) for part in (0, 1)]
    for part, name in enumerate(("gate_proj", "up_proj")):
        assert torch.equal(whole[part], torch.stack(plan.offsets_of(f"{MOE}.*.{name}")))
    if ranks == 1:
        ids, x = torch.tensor([[4, 0], [5, 4]]), _random(1, 4, 2 * WIDTH)
        gate, up = (x + torch.cat(whole, 1)[ids.reshape(-1)]).chunk(2, 1)
        assert torch.allclose(site(x, swiglu=True, experts=ids), Site("x", "y", Spec(WIDTH, WIDTH))(torch.nn.functional.silu(gate) * up), atol=1e-5)


def test_the_token_index_is_not_merged_with_the_projections(one_rank, tmp_path):  # noqa: F811
    from vllm.model_executor.layers.linear import ReplicatedLinear

    config = _config(_plan(_state(tmp_path)))
    qkv = _build(config)[f"{ATTENTION}.qkv_proj"]
    index = ReplicatedLinear(HIDDEN, 24, bias=False, quant_config=config, prefix=f"model.{ATTENTION}.indexer.index_qk_proj")
    assert index.quant_method.site is None and type(index.quant_method) is not type(qkv.quant_method)
    merged = type("Qwen4ExpQSAQKVIndexerLinear", (), {})()
    with pytest.raises(RuntimeError, match="merged the token index"):
        config._linear_method(merged, f"{ATTENTION}.qkv_proj")


def test_constants_without_a_place_stop_the_model(one_rank, tmp_path):  # noqa: F811
    state = _state(tmp_path)
    with pytest.raises(RuntimeError, match="has a bias of its own"):
        _build(_config(_plan(state)), bias=True)
    with pytest.raises(ValueError, match="only .* have a constant"):
        _build(_config(_plan(state, offsets={f"{ATTENTION}.q_proj": 1})))
    config = _config(_plan(state, offsets={**dict.fromkeys(LINEARS, 1), "layers.0.mlp.other": 1}))
    with pytest.raises(RuntimeError, match="no place for the constants behind 1 linears: layers.0.mlp.other"):
        _build(config)
        config.verify()
