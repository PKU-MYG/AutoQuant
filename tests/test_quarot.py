"""QuaRot in every stage of a run: R1 and R2 folded into the weights, R4 and the matrix across the heads online, R3 on the keys.

An online transform has two halves that are only right together: the linear stores ``W M^T``, and its input is
multiplied by ``M`` at run time. A stage that sees one half still runs: a statistic of the raw input, a weight that was
not rotated, a checkpoint loaded without the transform. So every stage is compared with float64 references that share
no code with it:

* the matrices, the rotated weights and the quantized keys are those of the official implementation
  (github.com/spcl/QuaRot, ``fake_quant``, Apache License 2.0), whose formulas are written out here;
* the teacher's inputs of ``down_proj`` are those of the original model, since R1 and R2 cancel in front of it;
* the student's are those of a plain model without wrappers, which holds the finished weights with every ``M`` undone.
"""
from __future__ import annotations

import contextlib
import copy
import functools
import json
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

import auto_quant.kernels.requant as kernel
from auto_quant import AutoQuant, CalibrationConfig, GPTAQConfig, GPTQConfig, RTNConfig
from auto_quant.algorithms.quantization import key_cache
from auto_quant.algorithms.quantization.act import (
    disable_act_quant,
    enable_act_quant,
    unwrap_block_actquant,
    wrap_actquant_for_inference,
)
from auto_quant.algorithms.transforms.rotation import (
    RotationConfig,
    RotationTransform,
    unwrap_online_hadamard_for_export,
    wrap_online_hadamard_for_inference,
)
from auto_quant.algorithms.transforms.rotation.hadamard import (
    apply_exact_had_to_linear,
    online_hadamard,
    rotate_head_inputs,
)
from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear
from auto_quant.algorithms.transforms.rotation.record import ONLINE_HADAMARD_METHOD, marked_rotation
from auto_quant.calibration import driver
from auto_quant.config import REQUANT_COMPENSATION, ReQuantHParams
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.modeling.analyzer import ModelAnalyzer
from eval.model_loader import load_eval_model

from _dependency_models import block_states, closed_form, linear_inputs, relative_error
from _hardware import requires_cuda
from test_gptq_dependency_order import recorded_statistics
from test_rotation_exactness import (
    IDS, _config, _disk_run, _divergence, _loaded, _logits, _model, _same, _stop_after, _tensors,
)
from test_rotation_exactness import messages  # noqa: F401 - a fixture

#: The parts of QuaRot in the weights alone, with one of the two online transforms, and the default: all of it.
OFFLINE = RotationConfig(online_compensation=False, cross_head_hadamard=False)
R4, HEADS, QUAROT = RotationConfig(cross_head_hadamard=False), RotationConfig(online_compensation=False), RotationConfig()
#: 192 = 12 * 16 and 48 = 12 * 4: like the 12288 = 12 * 1024 of Qwen3-8B no powers of two.
SIZES = {
    "qwen3": dict(intermediate_size=192),
    "qwen3_5_moe_text": dict(moe_intermediate_size=48, shared_expert_intermediate_size=192),
    "qwen3 windows": dict(
        intermediate_size=192, use_sliding_window=True, sliding_window=12,
        layer_types=["sliding_attention", "full_attention", "sliding_attention"],
    ),
}
#: Error of a statistic collected in float32, and the least error of one collected in the other coordinates.
EXACT, WRONG = 2e-4, 0.1
#: The first with 4-bit keys: one on the edge of a level can take the other one in float32 (1 of 6400: 1e-3).
EXACT_KEYS = 3e-3


def quarot_matrix(size):
    """``M`` with ``matmul_hadU(x) = M x``: butterflies of neighbours, then the 12 x 12 matrix of ``get_had12``."""
    row = torch.tensor([1.0 if sign == "+" else -1.0 for sign in "+-+---+++-+"], dtype=torch.float64)
    core = torch.ones(12, 12, dtype=torch.float64)
    core[0, 1:], core[1:, 1:] = -1, torch.stack([row.roll(i) for i in range(11)])
    core = core if size % 12 == 0 else core[:1, :1]
    butterflies = torch.ones(1, 1, dtype=torch.float64)
    while len(core) * len(butterflies) < size:
        butterflies = torch.kron(torch.tensor([[1.0, 1], [1, -1]], dtype=torch.float64), butterflies)
    return torch.kron(core, butterflies) / size ** 0.5


def across(heads, size):
    """``M`` of ``online_partial_had``: feature i of every head with feature i of the others."""
    return torch.kron(quarot_matrix(heads), torch.eye(size, dtype=torch.float64))


def online_matrix(name, width, rotation=QUAROT, heads=4):
    """``M`` in front of the linear ``name`` of a model with ``heads`` heads, or ``None``."""
    if name.endswith("down_proj") and rotation.online_compensation:
        return quarot_matrix(width)
    if name.endswith(("self_attn.o_proj", "linear_attn.out_proj")) and rotation.cross_head_hadamard:
        return across(heads, width // heads)
    return None


def _original(kind, dtype=torch.float32, **fields):
    return _model(kind.partition(" ")[0], dtype=dtype, **{**SIZES[kind], **fields})


def _rotated(model, rotation):
    return RotationTransform(copy.deepcopy(rotation)).apply(copy.deepcopy(model), device="cpu")


@torch.no_grad()
def _outputs(model):
    device = next(model.parameters()).device
    return torch.cat([model(ids.to(device)).logits for ids in IDS.split(1)]).cpu()


def _down(name):
    return name.endswith("down_proj")


def _wrapped(model):
    return {name for name, module in model.named_modules() if isinstance(module, OnlineHadamardLinear)}


def _plain_names(model):
    """The tensors of ``model`` under the names they have without wrappers."""
    return {name.replace(".module.", "."): tensor for name, tensor in model.state_dict().items()}


@pytest.fixture
def exact_norms(monkeypatch):
    """transformers computes the norms in float32, which would hide what a rotation adds."""
    def install(model):
        for norm in {type(m) for m in model.modules() if type(m).__name__.endswith("RMSNorm")}:
            monkeypatch.setattr(norm, "forward", lambda self, x: self.weight * x * torch.rsqrt(
                x.square().mean(-1, keepdim=True) + (self.eps if hasattr(self, "eps") else self.variance_epsilon)))
        return model

    return install


# -- the transforms, and those of the official code ------------------------------------------------


@pytest.mark.parametrize("size, heads", ((64, None), (48, None), (192, None), (64, 4), (192, 12), (192, 24)))
def test_both_halves_are_the_matrix_of_quarot(size, heads):
    """In front of ``down_proj``, and across so many ``heads`` in front of ``o_proj``."""
    M, x = quarot_matrix(size) if heads is None else across(heads, size // heads), torch.randn(7, size, dtype=torch.float64)
    assert relative_error(M @ M.T, torch.eye(size)) < 1e-12
    linear = nn.Linear(size, 5, bias=False, dtype=torch.float64)
    weight, want = linear.weight.detach().clone(), linear(x).detach()
    block = 1 if heads is None else size // heads
    apply_exact_had_to_linear(linear) if heads is None else rotate_head_inputs(linear, heads)
    online = functools.partial(online_hadamard, block=block)
    assert relative_error(online(x), x @ M.T) < 1e-12 and relative_error(linear.weight, weight @ M.T) < 1e-12
    assert relative_error(online(x.float()), x @ M.T) < 1e-6
    assert relative_error(linear(online(x)), want) < 1e-12
    assert min(relative_error(linear(x), want), relative_error(online(x) @ weight.T, want)) > WRONG
    if heads is not None:  # with the matrix of a head, R2, it is the one of the whole input
        linear.weight.data = weight.clone()
        rotate_head_inputs(linear, heads, quarot_matrix(block))
        assert relative_error(linear.weight, weight @ quarot_matrix(size).T) < 1e-12


def official_weights(model, R1):
    """What ``fuse_layer_norms`` and ``rotate_model`` (``rotation_utils.py``) make of the weights of a dense model."""
    state = {name: tensor.double() for name, tensor in model.state_dict().items()}
    size, heads = model.model.layers[0].self_attn.head_dim, model.config.num_attention_heads

    def turn(name, scale=None, output=None, had=None):
        weight = state[f"{name}.weight"]
        if scale is not None:  # reads the residual stream behind a norm, whose scale it takes over
            weight = weight * state[f"{scale}.weight"] @ R1
        if output is not None:
            weight = output @ weight
        state[f"{name}.weight"] = weight if had is None else weight @ had.T

    for index in range(len(model.model.layers)):
        block = f"model.layers.{index}"
        for name in ("q_proj", "k_proj"):
            turn(f"{block}.self_attn.{name}", f"{block}.input_layernorm")
        per_head = torch.kron(torch.eye(model.config.num_key_value_heads, dtype=torch.float64), quarot_matrix(size))
        turn(f"{block}.self_attn.v_proj", f"{block}.input_layernorm", output=per_head)
        turn(f"{block}.self_attn.o_proj", output=R1.T, had=quarot_matrix(heads * size))
        for name in ("gate_proj", "up_proj"):
            turn(f"{block}.mlp.{name}", f"{block}.post_attention_layernorm")
        turn(f"{block}.mlp.down_proj", output=R1.T, had=quarot_matrix(model.config.intermediate_size))
    turn("lm_head", "model.norm")
    state["model.embed_tokens.weight"] = state["model.embed_tokens.weight"] @ R1
    norms = ("input_layernorm.weight", "post_attention_layernorm.weight", "model.norm.weight")
    return {name: torch.ones_like(tensor) if name.endswith(norms) else tensor for name, tensor in state.items()}


@pytest.mark.parametrize("kind, heads", (("qwen3", 4), ("llama", 4), ("llama", 12)))
def test_the_rotated_model_is_the_one_of_the_official_code(kind, heads, tmp_path, exact_norms):
    """With its matrices: any orthogonal R1, and the plain Hadamard matrix for R2, which has random signs here."""
    head = {} if kind == "llama" else dict(head_dim=16)
    original = _model(kind, dtype=torch.float64, intermediate_size=192, num_attention_heads=heads,
                      hidden_size=16 * heads, num_key_value_heads=heads // 2, **head)
    want, size = _outputs(exact_norms(original)), 16
    R1 = torch.linalg.qr(torch.randn(16 * heads, 16 * heads, dtype=torch.float64)).Q
    R2 = {f"model.layers.{i}.self_attn.R2": quarot_matrix(size) for i in range(len(original.model.layers))}
    torch.save({"R1": R1, **R2}, tmp_path / "matrices.pt")
    rotated = _rotated(original, RotationConfig(optimized_rotation_path=str(tmp_path / "matrices.pt")))
    weights, official = _plain_names(rotated), official_weights(original, R1)
    assert weights.keys() == official.keys()
    assert max(relative_error(weights[name], tensor) for name, tensor in official.items()) < 1e-12
    # The inputs its ActQuantWrapper hands to these weights.
    seen = {}
    for name in _wrapped(rotated):
        inner = rotated.get_submodule(name).module
        inner.register_forward_pre_hook(lambda _m, args, name=name: seen.__setitem__(name, args[0]))
        x = torch.randn(3, inner.in_features, dtype=torch.float64)
        rotated.get_submodule(name)(x)
        assert relative_error(seen[name], x @ online_matrix(name, inner.in_features, heads=heads).T) < 1e-12, name
    assert {name.rpartition(".")[2] for name in seen} == {"o_proj", "down_proj"} and len(seen) == 2 * len(original.model.layers)
    assert relative_error(_outputs(rotated), want) < 1e-9


@pytest.mark.parametrize("rotation", (OFFLINE, R4, HEADS, QUAROT), ids=("R1+R2", "R4", "heads", "all"))
@pytest.mark.parametrize("kind", SIZES)
def test_no_part_changes_the_model_before_quantization(kind, rotation, exact_norms):
    original = exact_norms(_original(kind, torch.float64))
    want, offline, rotated = _outputs(original), _rotated(original, OFFLINE), _rotated(original, rotation)
    assert relative_error(_outputs(offline), want) < 1e-9 and relative_error(_outputs(rotated), want) < 1e-9
    weights, wrapped, sites = _plain_names(rotated), _wrapped(rotated), set()
    for name, tensor in offline.state_dict().items():  # a matrix is on the inputs of its linears and nowhere else
        linear = name.removesuffix(".weight")
        if (M := online_matrix(linear, tensor.shape[-1], rotation)) is not None:
            sites.add(linear)
            assert relative_error(weights[name], tensor @ M.T) < 1e-12, name
        else:
            assert torch.equal(weights[name], tensor), name
    assert wrapped == sites
    if wrapped:
        assert wrap_online_hadamard_for_inference(rotated) == 0  # no second transform
        assert relative_error(_outputs(rotated), want) < 1e-9
        assert unwrap_online_hadamard_for_export(rotated) == len(wrapped)
        assert relative_error(_outputs(rotated), want) > WRONG  # one half alone
        assert wrap_online_hadamard_for_inference(rotated) == len(wrapped) and _wrapped(rotated) == wrapped
        assert relative_error(_outputs(rotated), want) < 1e-9


def test_tied_embeddings_are_untied_for_r1(exact_norms):
    original = exact_norms(_original("qwen3", torch.float64, tie_word_embeddings=True))
    want, head = _outputs(original), original.lm_head.weight
    for rotation, r1 in ((QUAROT, True), (RotationConfig(tie_gating=True), False)):
        rotated = _rotated(original, rotation)
        assert relative_error(_outputs(rotated), want) < 1e-9
        assert (rotated.lm_head.weight is not rotated.model.embed_tokens.weight) == r1 == (not rotated.config.tie_word_embeddings)
        assert (relative_error(rotated.lm_head.weight, head) > WRONG) == r1
    assert original.config.tie_word_embeddings and original.lm_head.weight is original.model.embed_tokens.weight


@pytest.mark.parametrize("fields, missing, message", (
    (dict(num_attention_heads=14, num_key_value_heads=2), "cross_head_hadamard", "none for 14 heads"),
    (dict(intermediate_size=14 * 11), "online_compensation", "input of down_proj \\(154 features\\)"),
))
def test_a_part_without_a_hadamard_matrix_is_left_out(fields, missing, message, messages, tmp_path):  # noqa: F811
    """There is no such matrix of that size. The rest does not depend on it."""
    import re

    model = _original("qwen3", **fields)
    want = _logits(model)
    calibration = CalibrationConfig(nsamples=len(IDS), seqlen=IDS.shape[1])

    def run(rotation):
        run = AutoQuant(copy.deepcopy(model), _config(rotation, group_size=-1), calibration, calib_data=list(IDS), device="cpu")
        run.quantize()
        return run

    done = run(RotationConfig())
    assert re.search(message, messages.text)
    kept = ({"online_compensation", "cross_head_hadamard"} - {missing}).pop()
    assert getattr(done.quant_config.rotation, kept) and not getattr(done.quant_config.rotation, missing)
    assert {_down(name) for name in _wrapped(done.model)} == {kept == "online_compensation"}
    done.export(str(tmp_path))
    record = json.loads((tmp_path / "quant_config.json").read_text())["rotation"]
    assert record[kept] and not record[missing] and record["r1"] and record["r2"]
    assert _divergence(_logits(_loaded(tmp_path)), want) < 0.01
    if missing == "online_compensation":  # asked for, the rotation comes with R4 or not at all
        with pytest.raises(AutoQuantConfigurationError, match="--no-online-compensation"):
            run(RotationConfig(required=True))
        run(RotationConfig(required=True, online_compensation=False))
    else:
        run(RotationConfig(required=True))


# -- the K cache, with R3 ------------------------------------------------------------------------


def official_keys(q, k, bits, hadamard, asym=False, group=None):
    """``QKRotationWrapper`` and ``ActQuantizer`` of the official code, a range per token over all heads of the keys."""
    H = quarot_matrix(k.shape[-1]).to(k)
    if hadamard:
        q, k = q @ H.T, k @ H.T
    rows = k.transpose(1, 2)
    batch, tokens, heads, size = rows.shape
    x = rows.reshape(batch, tokens, -1, group or heads * size)
    if asym:
        low, high = x.amin(-1, keepdim=True).clamp_max(0), x.amax(-1, keepdim=True).clamp_min(0)
        scale = (high - low) / (2**bits - 1)
        zero = (-low / scale).round()
        x = scale * (((x / scale).round() + zero).clamp(0, 2**bits - 1) - zero)
    else:
        most = 2 ** (bits - 1) - 1
        scale = x.abs().amax(-1, keepdim=True) / most
        x = scale * (x / scale).round().clamp(-most - 1, most)
    return q, x.reshape(batch, tokens, heads, size).transpose(1, 2)


@contextlib.contextmanager
def official_key_cache(model, **settings):
    """The attention of this kind of model with :func:`official_keys` behind the position embedding of its module."""
    attention = next(block.self_attn for block in model.model.layers if hasattr(block, "self_attn"))
    module = sys.modules[type(attention).__module__]
    rotary = module.apply_rotary_pos_emb
    with patch.object(module, "apply_rotary_pos_emb", lambda *a, **k: official_keys(*rotary(*a, **k), **settings)):
        yield


def _stepwise(model, ids):
    """The logits of ``ids`` computed in three parts, with the keys of the earlier ones from the cache."""
    cache, parts = None, []
    with torch.no_grad():
        for part in ids.split((7, 1, ids.shape[1] - 8), dim=1):
            out = model(part, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            parts.append(out.logits)
    return torch.cat(parts, 1)


@pytest.mark.parametrize("settings", (
    dict(hadamard=True), dict(hadamard=False), dict(hadamard=True, asym=True), dict(hadamard=True, group=16),
), ids=("R3", "without", "asymmetric", "per-head"))
@pytest.mark.parametrize("kind", SIZES)
def test_the_keys_in_the_cache_are_quantized_like_those_of_the_official_code(kind, settings):
    model = _original(kind, torch.float64)
    plain, attentions = _outputs(model), [block.self_attn for block in model.model.layers if hasattr(block, "self_attn")]
    with official_key_cache(model, bits=4, **settings):
        want, steps = _outputs(model), _stepwise(model, IDS[:1])
    config = SimpleNamespace(k_bits=4, k_asym=settings.get("asym", False), k_groupsize=settings.get("group", -1),
                             qk_hadamard=settings["hadamard"])
    assert wrap_actquant_for_inference(model, config) == 0 and len(key_cache.key_quantizers(model)) == len(attentions)
    assert relative_error(_outputs(model), want) < 1e-9 and relative_error(want, plain) > 1e-3
    assert relative_error(_stepwise(model, IDS[:1]), steps) < 1e-9
    assert relative_error(steps, want[:1]) < 1e-5  # the recurrence of the linear attention is computed in float32
    bits = disable_act_quant(model)  # as in the forwards of the reference stream
    assert torch.equal(_outputs(model), plain)
    enable_act_quant(model, bits)
    assert relative_error(_outputs(model), want) < 1e-9
    for block in model.model.layers:
        unwrap_block_actquant(block)
    assert torch.equal(_outputs(model), plain) and not any("forward" in attention.__dict__ for attention in attentions)


@pytest.mark.parametrize("kind", SIZES)
def test_the_scores_do_not_see_r3(kind):
    """It does nothing but change the coordinates a key is quantized in, and no online half can get lost."""
    model = _original(kind, torch.float64)
    plain = _outputs(model)
    for block in model.model.layers:
        if hasattr(block, "self_attn"):
            key_cache.replace_rotary(block.self_attn, lambda rotary: lambda *a, **k: tuple(map(key_cache.rotated, rotary(*a, **k))))
    assert relative_error(_outputs(model), plain) < 1e-12


def _rotary(q, k, cos, sin):
    return q + cos, k + sin


#: The name an attention finds its position embedding under. (Set here, the test module would be the namespace.)
apply_rotary_pos_emb = _rotary


def _counted(forward):
    @functools.wraps(forward)
    def call(self, *args, **kwargs):
        self.calls = getattr(self, "calls", 0) + 1
        return forward(self, *args, **kwargs)

    return call


class _Attention(nn.Module):
    def __init__(self, features=8):
        super().__init__()
        self.k_proj = nn.Linear(4, features, bias=False)

    @_counted
    def forward(self, x):
        q, k = apply_rotary_pos_emb(x, x, 0.0, 0.0)
        return q, k


def test_the_forward_of_an_attention_keeps_what_is_around_it():
    """A decorator, which may rename arguments, and the hooks with which accelerate moves a module's inputs."""
    from accelerate.hooks import ModelHook, add_hook_to_module

    x = torch.randn(1, 2, 3, 4, dtype=torch.float64)
    for hooked in (False, True):
        block, seen = SimpleNamespace(), []
        block.self_attn = attention = _Attention()
        if hooked:
            hook = ModelHook()
            hook.pre_forward = lambda module, *args, **kwargs: seen.append(module) or (args, kwargs)
            add_hook_to_module(attention, hook)
        before = attention.forward
        assert key_cache.wrap_block_key_cache(block, k_bits=4) == 1
        q, k = attention(x)
        assert torch.equal(k, official_keys(x, x, 4, True)[1]) or relative_error(k, official_keys(x, x, 4, True)[1]) < 1e-12
        assert relative_error(q, x @ quarot_matrix(4).T) < 1e-12 and attention.calls == 1 and len(seen) == hooked
        assert key_cache.unwrap_block_key_cache(block) == 1 and attention.forward == before
        assert torch.equal(attention(x)[1], x) and attention.calls == 2 and len(seen) == 2 * hooked


def test_attention_that_is_not_understood_is_refused():
    class Other(_Attention):
        def forward(self, x):
            return x, x

    partial = SimpleNamespace(self_attn=_Attention(features=12))  # a part of the keys takes another way to the cache
    key_cache.wrap_block_key_cache(partial, k_bits=4)
    with pytest.raises(NotImplementedError, match="with 12 features"):
        partial.self_attn(torch.randn(1, 2, 3, 4))
    unnamed = _Attention()
    del unnamed.k_proj
    for attention, reason in ((Other(), "does not apply it"), (unnamed, "with a k_proj")):
        with pytest.raises(AutoQuantConfigurationError, match=reason):
            key_cache.check_key_cache([SimpleNamespace(self_attn=attention)], k_bits=4)
        key_cache.check_key_cache([SimpleNamespace(self_attn=attention)], k_bits=16)
    with pytest.raises(AutoQuantConfigurationError, match="no K cache"):
        key_cache.check_key_cache([SimpleNamespace(linear_attn=nn.Linear(4, 4))], k_bits=4)
    for wrong, name in ((dict(k_bits=0), "k_bits"), (dict(k_bits=4, k_groupsize=0), "k_groupsize"), (dict(k_bits=4, k_clip_ratio=0), "clip_ratio")):
        with pytest.raises(ValueError, match=name):
            key_cache.check_key_cache([], **wrong)


# -- calibration, initialization and coordinate descent ----------------------------------------


@contextlib.contextmanager
def recorded_jobs(model):
    """``{(layer, name): tensors}``: what the coordinate descent of every linear starts from, and its result."""
    jobs, solve = {}, kernel._run_requant_job

    def run_job(job, *, device=None):
        kernel._materialize_job_tensors(job, device or job.mod.weight.device)
        names = {module: name for name, module in model.named_modules()}
        layer, name = names[job.mod].replace(".module", "").partition("layers.")[2].split(".", 1)
        seen = jobs[int(layer), name] = {}
        order = slice(None) if job.invperm is None else job.invperm.cpu()  # act_order: the solve permutes the columns
        for key in ("W_orig", "Q_w", "H_orig", "dXXT", "cross"):
            tensor = getattr(job, key)
            seen[key] = None if tensor is None else tensor.detach().to("cpu", copy=True)[:, order]
        for key in ("H_orig", "dXXT"):
            seen[key] = None if seen[key] is None else seen[key][order]
        result = solve(job, device=device)
        seen["Q"] = job.mod.weight.detach().to("cpu", copy=True)
        return result

    with patch.object(kernel, "_run_requant_job", run_job):
        yield jobs


def _settings(algorithm, target, act_order, **fields):
    cls = {"rtn": RTNConfig, "gptq": GPTQConfig, "gptaq": GPTAQConfig}[algorithm]
    fields = dict(dict(bits=4, sym=True, group_size=16), **fields)
    fields.update({} if algorithm == "rtn" else dict(act_order=act_order))
    if target is not None:
        scope = {} if target == "residual" else dict(reference_scope="paired")
        fields.update(use_requant=True, requant=ReQuantHParams(
            strategy="parallel_greedy", mismatch="none" if target == "none" else "paired", **scope))
    return cls(**fields)


def _plain_student(model, like):
    """The finished ``model`` in float64 and without wrappers: ``Q M`` reads what the wrapped ``Q`` reads behind ``M``."""
    state = {name: tensor.double() for name, tensor in _plain_names(model).items()}
    for name, tensor in state.items():
        if (M := online_matrix(name.removesuffix(".weight"), tensor.shape[-1])) is not None:
            state[name] = tensor @ M
    plain = copy.deepcopy(like).double()
    plain.load_state_dict(state)
    return plain


def _correlation_error(got, want, left, right):
    """Error of a ``(2/n) left^T right``, relative to its factors: the product can be small, and zero in the first block."""
    return float((got.double() - want).norm() / ((2.0 / len(right)) * left.norm() * right.norm()).clamp_min(1e-30))


#: No refinement, H-only (CDQuant), dXXT of the paired outputs, and the default: sums of the residual stream for its writers.
CASES = [(algorithm, target) for algorithm in ("rtn", "gptq", "gptaq") for target in (None, "none", "paired", "residual")
         if (algorithm, target) != ("rtn", None)]  # which collects nothing


@pytest.mark.parametrize("device", ("cpu", pytest.param("cuda:0", marks=requires_cuda)))
@pytest.mark.parametrize("k_bits", (16, 4))
@pytest.mark.parametrize("kind", SIZES)
@pytest.mark.parametrize("algorithm, target", CASES)
def test_every_stage_works_in_the_rotated_coordinates(algorithm, target, kind, k_bits, device, tmp_path):
    """With nothing said about the rotation. The K cache is quantized in the student of a refinement, not in the reference."""
    original, exact = _original(kind), EXACT if k_bits == 16 else EXACT_KEYS
    reference, model = _rotated(original, OFFLINE), copy.deepcopy(original)
    config = _settings(algorithm, target, act_order=kind == "qwen3", k_bits=k_bits)
    run = AutoQuant(model, config, CalibrationConfig(nsamples=len(IDS), seqlen=IDS.shape[1]),
                    calib_data=list(IDS), device=device, solve_intra_parallel=1)
    with recorded_statistics() as statistics, recorded_jobs(model) as jobs:
        run.quantize()

    batches, model = list(IDS.split(1)), model.cpu()
    student, reference = _plain_student(model, reference), reference.double()
    quantized = functools.partial(official_key_cache, student, bits=4, hadamard=True) if k_bits == 4 else contextlib.nullcontext
    with quantized() if target else contextlib.nullcontext():  # like all activations: first phases alone see original ones
        raw_u, streams_u = linear_inputs(student, batches), [[block_states(student, ids, i) for ids in batches] for i in range(3)]
    with quantized():
        final_logits = _outputs(student)
    raw_x, streams_x = linear_inputs(reference, batches), [[block_states(reference, ids, i) for ids in batches] for i in range(3)]
    raw_x.update({key: x for key, x in linear_inputs(original.double(), batches).items() if _down(key[1])})
    linears = {key for key in raw_u if not key[1].endswith("shared_expert_gate")}
    assert set(jobs) == (linears if target else set()) and set(statistics) == (set() if algorithm == "rtn" else linears)
    # RTN alone runs no student during calibration.

    def turned(key, x):
        M = online_matrix(key[1], x.shape[1])
        return x if M is None else x @ M.T

    paired = set()
    for key in linears:
        online = online_matrix(key[1], raw_u[key].shape[1]) is not None
        if ".experts." in key[1]:  # the two models route different tokens to it: nothing to pair
            raw_x[key] = None
        u, x = turned(key, raw_u[key]), None if raw_x[key] is None else turned(key, raw_x[key])
        job = jobs.get(key)
        writes, inputs = job is not None and job["cross"] is not None, u
        if writes and "shared_expert" in key[1]:  # its output is multiplied by a gate before it joins the stream
            gate = student.model.layers[key[0]].mlp.shared_expert_gate
            inputs = u * gate(raw_u[key[0], "mlp.shared_expert_gate"]).sigmoid().detach()
        for seen, names, rows in ((statistics.get(key), ("H", "dXXT"), u), (job, ("H_orig", "dXXT"), inputs)):
            if seen is None:
                continue
            H, C, _ = closed_form(rows, x)
            hessian, dXXT = (None if seen[name] is None else seen[name].cpu() for name in names)
            assert relative_error(hessian, H) < exact, key
            if dXXT is not None:
                paired.add(key)
                assert _correlation_error(dXXT, C, x - rows, rows) < exact, key
            if online:
                other, correlation, _ = closed_form(raw_u[key], raw_x[key])
                assert relative_error(hessian, other) > WRONG, key
                assert dXXT is None or relative_error(dXXT, correlation) > WRONG, key

        weight = reference.model.layers[key[0]].get_submodule(key[1]).weight
        stored = turned(key, weight)
        final = dict(model.model.layers[key[0]].named_modules())[key[1]].weight  # through the wrapper
        assert relative_error(final, stored) < 0.8 and (not online or relative_error(final, weight) > 1.1), key
        if job is None:
            continue
        assert relative_error(job["W_orig"], stored) < 1e-6 and relative_error(job["Q_w"], stored) < 0.5, key
        assert torch.equal(job["Q"], final), key
        # The objective from the raw activations: what the linear adds to the stream against the target of the solve.
        ideal = inputs @ stored.T
        missing = torch.zeros_like(ideal) if job["dXXT"] is None else x @ stored.T - ideal
        if writes:  # the reference sum less what the student's stream holds already, a row per token
            states = list(zip(streams_u[key[0]], streams_x[key[0]]))
            start, end = ("r", "y") if _down(key[1]) else ("h", "r")
            missing = torch.cat([(t[end] - s[start]).flatten(0, -2) for s, t in states]) - ideal
            if "shared_expert" in key[1]:  # and the routed experts have added
                missing -= torch.cat([(s[end] - s[start]).flatten(0, -2) for s, _ in states]) - inputs @ final.double().T
            assert _correlation_error(job["cross"], (2.0 / len(u)) * missing.T @ inputs, missing, inputs) < exact, key
        before, after = (float((ideal + REQUANT_COMPENSATION * missing - inputs @ q.double().T).square().sum())
                         for q in (job["Q_w"], job["Q"]))
        assert after < before or torch.equal(job["Q_w"], job["Q"]), key
    sites = {key for key in linears if online_matrix(key[1], 64) is not None and ".experts." not in key[1]}
    assert {key[1].rpartition(".")[2] for key in sites} == {"o_proj", "down_proj"} | ({"out_proj"} if "moe" in kind else set())
    assert sites <= paired if algorithm == "gptaq" or target == "paired" else target == "residual" or not paired
    assert {key for key in sites if key in jobs and jobs[key]["cross"] is not None} == (sites if target == "residual" else set())
    assert not target or any(not torch.equal(jobs[key]["Q_w"], jobs[key]["Q"]) for key in sites)

    # The function of the run: as a plain model, and as the checkpoint it leaves.
    wrap_actquant_for_inference(model.to(device), run.quant_config)
    want = _outputs(model)
    assert relative_error(want, final_logits) < exact
    assert len(key_cache.key_quantizers(model)) == (0 if k_bits == 16 else 1 if "moe" in kind else 3)
    run.export(str(tmp_path))
    assert not any(".module." in name for name in _tensors(tmp_path))
    reloaded, settings = load_eval_model(tmp_path, dtype=torch.float32)
    assert settings.needs_runtime_hadamard and torch.equal(_outputs(reloaded.to(device)), want)
    assert _wrapped(reloaded) == {f"model.layers.{layer}.{name}" for layer, name in linears if online_matrix(name, 64) is not None}


# -- checkpoints -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    path = tmp_path_factory.mktemp("quarot") / "source"
    _model("qwen3", dtype=torch.bfloat16, **SIZES["qwen3"]).save_pretrained(path)
    return path


def _disk(source, out, rotation, **fields):
    from auto_quant.export.exporter import write_quant_settings

    config = _config(rotation, **fields)
    shutil.rmtree(out / "layers", ignore_errors=True)
    write_quant_settings(_disk_run(source, out, config), "fake", config)
    return out


def _memory(source, out, rotation, **fields):
    calibration = CalibrationConfig(nsamples=len(IDS), seqlen=IDS.shape[1])
    run = AutoQuant(_loaded(source), _config(rotation, **fields), calibration, calib_data=list(IDS), device="cpu")
    run.quantize()
    run.export(str(out))
    return out


@pytest.fixture(scope="module")
def finished(source, tmp_path_factory):
    return _disk(source, tmp_path_factory.mktemp("quarot") / "finished", QUAROT)


@pytest.fixture
def checkpoint(finished, tmp_path):
    return shutil.copytree(finished, tmp_path / "checkpoint")


def _json(path):
    return json.loads(path.read_text())


@pytest.mark.parametrize("write", (_memory, _disk))
def test_a_checkpoint_says_what_it_needs(write, source, finished, tmp_path):
    """Weights that are loaded without the transforms run, too, and nothing in their names tells."""
    import transformers
    from transformers.quantizers import auto

    reference, out = _logits(_loaded(source)), tmp_path / "out"
    for rotation in (QUAROT, R4, HEADS):
        write(source, out, rotation)
        assert _same(_tensors(out), _tensors(finished)) == (rotation is QUAROT)
        recorded = _json(out / "quant_config.json")["rotation"]
        assert recorded == {
            "enabled": True, "mode": "quarot", "scheme": "global", "r1": True, "r2": True, "untied_head": False, "seed": 0,
            "online_compensation": rotation is not HEADS, "cross_head_hadamard": rotation is not R4, "qk_hadamard": False,
        }
        assert _json(out / "config.json")["quantization_config"] == {"quant_method": ONLINE_HADAMARD_METHOD, "rotation": recorded}
        assert marked_rotation(out) is None  # that would be a local rotation, with a file of its own
        assert _divergence(_logits(_loaded(out)), reference) < 0.01
        with patch.object(auto.logger, "warning") as warning:  # not caplog: other tests change the level of this logger
            bare = transformers.AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16).eval()
        assert _divergence(_logits(bare), reference) > WRONG and ONLINE_HADAMARD_METHOD in str(warning.call_args_list)
    write(source, out, OFFLINE)  # R1 and R2 are in the weights: any engine runs them
    assert "quantization_config" not in _json(out / "config.json")
    assert _divergence(_logits(_loaded(out)), reference) < 0.01


@pytest.mark.parametrize("write", (_memory, _disk))
def test_a_checkpoint_of_a_tied_model_has_a_head_of_its_own(write, tmp_path):
    """Loading ties what ``config.json`` says is tied, whatever the files hold."""
    source = tmp_path / "source"
    _model("qwen3", tied=True, dtype=torch.bfloat16, **SIZES["qwen3"]).save_pretrained(source)
    assert "lm_head.weight" not in _tensors(source)
    out = write(source, tmp_path / "out", QUAROT)
    assert "lm_head.weight" in _tensors(out) and _json(out / "config.json")["tie_word_embeddings"] is False
    assert _json(out / "quant_config.json")["rotation"]["untied_head"]
    loaded = _loaded(out)
    assert loaded.lm_head.weight is not loaded.model.embed_tokens.weight
    assert _divergence(_logits(loaded), _logits(_loaded(source))) < 0.01


@pytest.mark.parametrize("write", (_memory, _disk))
def test_the_k_cache_is_quantized_after_loading(write, source, tmp_path):
    from auto_quant.serving.plan import serving_plan
    from eval.speed import SpeedConfig, check_speed_support

    out, quantized = write(source, tmp_path / "out", QUAROT, k_bits=4), []
    for file in ("config.yaml", None):  # without it the export's own record counts
        model = _loaded(out)
        assert len(key_cache.key_quantizers(model)) == 3 and len(_wrapped(model)) == 6
        quantized.append(_logits(model))
        if file:
            (out / file).unlink(missing_ok=True)
    recorded = _json(out / "quant_config.json")
    assert recorded["k_bits"] == 4 and recorded["rotation"]["qk_hadamard"] and torch.equal(*quantized)
    config = SimpleNamespace(k_bits=4, qk_hadamard=True)
    plain = _loaded(write(source, tmp_path / "plain", QUAROT))  # RTN on weights alone: the same ones
    assert not torch.equal(_logits(plain), quantized[0])
    wrap_actquant_for_inference(plain, config)
    assert torch.equal(_logits(plain), quantized[0])
    keys = serving_plan(out).keys  # what vLLM is told
    assert len(keys) == 3 and all(key.hadamard and key.quantizer.bits == 4 and key.quantizer.sym for key in keys.values())
    with patch.dict(sys.modules, vllm=SimpleNamespace(__version__="0")):
        check_speed_support(out, SpeedConfig(backend="vllm"))


def test_the_transforms_are_restored_from_either_record(checkpoint):
    want, config = _logits(_loaded(checkpoint)), checkpoint / "config.json"
    (checkpoint / "config.yaml").unlink()
    settings = (checkpoint / "quant_config.json").read_text()
    (checkpoint / "quant_config.json").unlink()
    assert torch.equal(_logits(_loaded(checkpoint)), want)
    (checkpoint / "quant_config.json").write_text(settings)  # as it was written before the mark existed
    config.write_text(json.dumps({k: v for k, v in _json(config).items() if k != "quantization_config"}))
    assert torch.equal(_logits(_loaded(checkpoint)), want)


@pytest.mark.parametrize("rotation, wrapped", ((R4, 3), (OFFLINE, 0)), ids=("R4", "R1+R2"))
def test_a_checkpoint_of_an_earlier_release_is_read_as_it_was_written(source, tmp_path, rotation, wrapped):
    """Its records do not mention the transform across the heads and the K cache. Both are off, whatever the defaults are now."""
    import yaml

    out = _disk(source, tmp_path / "out", rotation)
    want = _logits(_loaded(out))
    path = out / "config.yaml"
    config, recorded = yaml.safe_load(path.read_text()), _json(out / "quant_config.json")
    for section in (config["quant"], recorded):
        for name in [name for name in section if name.startswith("k_")]:
            del section[name]
        section["rotation"] = {name: value for name, value in section["rotation"].items() if name in (
            "enabled", "required", "seed", "mode", "scheme", "online_compensation", "tie_gating", "rotate_attention", "rotate_mlp")}
        assert "cross_head_hadamard" not in section["rotation"] and "qk_hadamard" not in section["rotation"]
    path.write_text(yaml.safe_dump(config))
    (out / "quant_config.json").write_text(json.dumps(recorded))
    plain = {name: value for name, value in _json(out / "config.json").items() if name != "quantization_config"}
    (out / "config.json").write_text(json.dumps(plain))
    for file in ("config.yaml", None):
        model = _loaded(out)
        assert len(_wrapped(model)) == wrapped and not key_cache.key_quantizers(model) and torch.equal(_logits(model), want)
        if file:
            (out / file).unlink()


@pytest.mark.parametrize("tied", (False, True))
def test_a_run_with_the_former_defaults_is_continued_by_name(tied, tmp_path, monkeypatch):
    """Its blocks do not fit the others of a run with the present ones. The message says which options do."""
    former = RotationConfig(online_compensation=False, cross_head_hadamard=False, tie_gating=True)
    _model("qwen3", tied=tied, dtype=torch.bfloat16, **SIZES["qwen3"]).save_pretrained(tmp_path / "source")
    whole = _tensors(_disk_run(tmp_path / "source", tmp_path / "whole", _config(former)))
    with monkeypatch.context() as interrupted, pytest.raises(KeyboardInterrupt):
        interrupted.setattr(driver, "_persist_block", _stop_after(1, driver._persist_block))
        _disk_run(tmp_path / "source", tmp_path / "out", _config(former))
    with pytest.raises(RuntimeError, match="different run") as refusal:
        _disk_run(tmp_path / "source", tmp_path / "out", _config(QUAROT), resume=True)
    message = str(refusal.value)
    assert "--no-online-compensation" in message and "--no-cross-head-hadamard" in message
    assert ("--tie-gating" in message) == tied and "--no-rotate" not in message
    named = RotationConfig(online_compensation=False, cross_head_hadamard=False, tie_gating=tied)
    assert _same(whole, _tensors(_disk_run(tmp_path / "source", tmp_path / "out", _config(named), resume=True)))


@pytest.mark.parametrize("marked", (True, False))
@pytest.mark.parametrize("write", (_memory, _disk))
def test_a_checkpoint_with_online_transforms_is_not_rotated_again(checkpoint, tmp_path, write, marked):
    if not marked:
        config = _json(checkpoint / "config.json")
        del config["quantization_config"]
        (checkpoint / "config.json").write_text(json.dumps(config))
    with pytest.raises(AutoQuantConfigurationError, match="Start from the original checkpoint"):
        write(checkpoint, tmp_path / "again", QUAROT)


def test_packed_weights_say_what_they_need(source, tmp_path):
    from auto_quant.export.int4_runtime import pack_model_from_layer_dir, stale_int4_problem

    out, packed = tmp_path / "out", tmp_path / "int4"
    manifest = packed / "int4_manifest.json"
    for rotation, other in ((QUAROT, OFFLINE), (R4, QUAROT), (OFFLINE, HEADS)):
        pack_model_from_layer_dir(_disk(source, out, rotation, bits=4), packed)
        entry = _json(manifest)["rotation"]
        assert (entry is None) == (rotation is OFFLINE)
        assert entry is None or (entry["online_compensation"], entry["cross_head_hadamard"]) == (True, rotation is QUAROT)
        assert stale_int4_problem(packed, out) is None
        shutil.rmtree(_disk(source, out, other, bits=4) / "layers")
        assert "need different online Hadamard transforms" in stale_int4_problem(packed, out)
        manifest.write_text(json.dumps({k: v for k, v in _json(manifest).items() if k != "rotation"}))
        assert stale_int4_problem(packed, out) is None  # an earlier manifest does not tell
