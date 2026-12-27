"""QuaRot here against the published code itself, on small Llama models (CPU).

    git clone https://github.com/spcl/QuaRot
    AUTOQUANT_QUAROT_DIR=$PWD/QuaRot PYTHONPATH=$PWD:$PWD/tests python -m pytest -q tests/test_quarot_official.py

Skipped without ``AUTOQUANT_QUAROT_DIR``. The modules of its ``fake_quant`` directory run as they are: they rotate a copy
of the model with the same R1, put their wrappers around the linears and their own quantizers on activations and keys.
Only what they need a GPU for is replaced: ``fast_hadamard_transform`` by the definition of the transform, and
``.cuda()`` stays on the CPU. Everything is computed in double precision; what remains is their factor
``1 / torch.tensor(n).sqrt()``, which is one of single precision.

Two choices differ and are set to theirs: R2 has no random signs, and activation ranges are not clipped. Left out of
theirs is the subtraction of the embeddings' mean, which changes the function of a model with RMSNorm.
"""
from __future__ import annotations

import contextlib
import copy
import importlib
import inspect
import math
import os
import re
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import auto_quant.algorithms.transforms.rotation.hadamard as hadamard
from auto_quant.algorithms.quantization.act import wrap_actquant_for_inference
from auto_quant.algorithms.transforms.rotation import RotationTransform
from auto_quant.config import QuantConfig

from _dependency_models import relative_error
from test_quarot import exact_norms  # noqa: F401 - a fixture

CHECKOUT = os.environ.get("AUTOQUANT_QUAROT_DIR")
pytestmark = pytest.mark.skipif(not CHECKOUT, reason="AUTOQUANT_QUAROT_DIR names no checkout of github.com/spcl/QuaRot")
#: Heads, heads of the keys, size of a head, width of the MLP. The factors of the Hadamard matrices are 12, 28 and 172.
MODELS = ((12, 12, 16, 224), (12, 6, 16, 224), (28, 4, 8, 224), (16, 4, 8, 344))
NAMES = ("hadamard_utils", "model_utils", "quant_utils", "rotation_utils", "monkeypatch", "utils")


def hadamard_transform(x, scale=1.0):
    """What the extension of this name computes: butterflies of the last dimension, times ``scale``."""
    size, width = x.shape[-1], 1
    y = x.reshape(-1, size)
    while width < size:
        y = y.view(-1, size // (2 * width), 2, width)
        y = torch.stack((y[:, :, 0] + y[:, :, 1], y[:, :, 0] - y[:, :, 1]), dim=2).reshape(-1, size)
        width *= 2
    return y.reshape(x.shape) * float(scale)


@pytest.fixture
def published(monkeypatch):
    """The modules of the published code, for one test."""
    directory = next((d for d in (Path(CHECKOUT) / "fake_quant", Path(CHECKOUT)) if (d / "rotation_utils.py").is_file()), None)
    assert directory is not None, f"{CHECKOUT} holds no fake_quant/rotation_utils.py"
    extension = types.ModuleType("fast_hadamard_transform")
    extension.hadamard_transform = hadamard_transform
    monkeypatch.setitem(sys.modules, "fast_hadamard_transform", extension)
    for name in NAMES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(directory))
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    modules = types.SimpleNamespace(**{name: importlib.import_module(name) for name in NAMES})
    monkeypatch.setattr(modules.utils, "DEV", torch.device("cpu"))
    monkeypatch.setattr(modules.utils, "cleanup_memory", lambda *args, **kwargs: None)
    yield modules
    for name in NAMES:
        sys.modules.pop(name, None)


def _llama(heads, kv_heads, size, width):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=128, hidden_size=heads * size, intermediate_size=width, num_hidden_layers=2, num_attention_heads=heads,
        num_key_value_heads=kv_heads, max_position_embeddings=64, tie_word_embeddings=False,
    )).double().eval()
    with torch.no_grad():
        for name, tensor in model.named_parameters():
            tensor.copy_(torch.rand_like(tensor) + 0.5 if "norm" in name else 6 * tensor)
    return model


def _ours(model, monkeypatch, settings):
    """``(rotated copy, R1)`` with the default rotation, its R2 without signs, and the quantizers of ``settings``."""
    hidden, drawn, draw = model.config.hidden_size, [], hadamard.random_hadamard_matrix

    def matrices(size, device):
        if size != hidden:
            return hadamard.matmul_hadU(torch.eye(size, dtype=torch.float64)).to(device)
        drawn.append(draw(size, device).double())
        return drawn[-1].clone()

    config = QuantConfig(a_clip_ratio=1.0, **{name: value for name, value in settings.items() if name != "qk_hadamard"})
    config.rotation.qk_hadamard = settings.get("qk_hadamard")
    with monkeypatch.context() as patch:
        patch.setattr(hadamard, "random_hadamard_matrix", matrices)
        rotation = RotationTransform(config.rotation)
        model = rotation.apply(copy.deepcopy(model), device="cpu")
    config.rotation = rotation.config
    assert config.rotation.online_compensation and config.rotation.mixes_heads
    if min(config.a_bits, config.k_bits) < 16:
        wrap_actquant_for_inference(model, config)
    return model, drawn[-1]


@contextlib.contextmanager
def _in_double_precision(monkeypatch):
    """The published code takes its Hadamard products in float32."""
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "float", lambda self, *args, **kwargs: self.double())
        yield


def _theirs(model, code, R1, monkeypatch, settings):
    """What ``main.py`` does with ``--rotate``, up to the quantization of the weights."""
    model, config = copy.deepcopy(model), model.config
    monkeypatch.setattr(code.rotation_utils, "get_orthogonal_matrix", lambda size, mode, device=None: R1)
    fuse = code.rotation_utils.fuse_ln_linear
    for layer in model.model.layers:
        fuse(layer.post_attention_layernorm, [layer.mlp.up_proj, layer.mlp.gate_proj])
        fuse(layer.input_layernorm, [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj])
    fuse(model.model.norm, [model.lm_head])
    for name, tensor in model.named_parameters():
        if "norm" in name:
            nn.init.ones_(tensor)
    with _in_double_precision(monkeypatch):
        code.rotation_utils.rotate_model(model, types.SimpleNamespace(rotate_mode="hadamard"))
    weights = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    code.quant_utils.add_actquant(model)
    for name, layer in code.quant_utils.find_qlayers(model, layers=[code.quant_utils.ActQuantWrapper]).items():
        if "down_proj" in name:
            layer.had_K, layer.K = code.hadamard_utils.get_hadK(config.intermediate_size)
            layer.online_full_had = True
        if "o_proj" in name:
            layer.had_K, layer.K = code.hadamard_utils.get_hadK(config.num_attention_heads)
            layer.online_partial_had, layer.had_dim = True, config.hidden_size // config.num_attention_heads
        layer.quantizer.configure(bits=16 if "lm_head" in name else settings.get("a_bits", 16), groupsize=-1,
                                  sym=not settings.get("a_asym", True), clip_ratio=1.0)
    if settings.get("k_bits", 16) < 16:
        for layer in model.model.layers:
            # They replace a function among the globals of forward, which a decorator of later transformers hides.
            attention = layer.self_attn
            attention.forward = types.MethodType(inspect.unwrap(type(attention).forward), attention)
            code.rotation_utils.add_qk_rotation_wrapper_after_function_call_in_forward(
                attention, code.model_utils.get_rope_function_name(model), config=config, k_bits=settings["k_bits"],
                k_groupsize=settings.get("k_groupsize", -1), k_sym=not settings.get("k_asym", False),
                k_clip_ratio=settings.get("k_clip_ratio", 1.0))
    return model, weights


@torch.no_grad()
def _run(model):
    """What every linear multiplies its weight with, and the logits."""
    seen, hooks = {}, []
    for name, module in model.named_modules():
        if type(module) is nn.Linear:
            hooks.append(module.register_forward_pre_hook(
                lambda _, args, name=name.replace(".module", ""): seen.__setitem__(name, args[0].clone())))
    seen["logits"] = model(torch.randint(0, 128, (2, 24), generator=torch.Generator().manual_seed(5))).logits
    for hook in hooks:
        hook.remove()
    return seen


def test_the_matrix_of_r1_is_theirs(published):
    for size in (64, 192, 224, 344):
        torch.manual_seed(size)
        ours = hadamard.random_hadamard_matrix(size, "cpu").double()
        torch.manual_seed(size)
        assert relative_error(ours, published.hadamard_utils.random_hadamard_matrix(size, "cpu")) < 1e-7


@pytest.mark.parametrize("settings", (
    {}, dict(k_bits=4), dict(k_bits=3, k_asym=True, k_clip_ratio=0.9), dict(a_bits=4, a_asym=False), dict(a_bits=4, k_bits=4),
), ids=("rotation", "K4", "K3-asym-clip", "A4-sym", "A4-K4"))
@pytest.mark.parametrize("shape", MODELS, ids=lambda shape: "-".join(map(str, shape)))
def test_weights_inputs_and_logits_are_those_of_the_published_code(shape, settings, published, monkeypatch, exact_norms):  # noqa: F811
    heads, kv_heads, size, _ = shape
    if settings.get("k_bits", 16) < 16 and kv_heads != heads:
        settings = {**settings, "k_groupsize": size}  # their range per token spans the keys of several tokens here
    original = exact_norms(_llama(*shape))
    ours, R1 = _ours(original, monkeypatch, settings)
    theirs, weights = _theirs(original, published, R1, monkeypatch, settings)
    own = {re.sub(r"(\.module)+\.", ".", name): tensor for name, tensor in ours.state_dict().items()}
    assert {name: error for name, tensor in weights.items() if (error := relative_error(own[name], tensor)) > 1e-6} == {}
    seen = _run(ours)
    with _in_double_precision(monkeypatch):
        expected = _run(theirs)
    assert seen.keys() == expected.keys() and len(expected) == 2 * 7 + 2
    assert {name: error for name, x in expected.items() if (error := relative_error(seen[name], x)) > 1e-6} == {}

    change = relative_error(expected["logits"], _run(original)["logits"])
    assert change > 0.02 if settings else change < 1e-6  # quantized, or the function of the original model
    if "k_bits" in settings:  # R3 is part of it
        without, _ = _ours(original, monkeypatch, {**settings, "qk_hadamard": False})
        assert relative_error(_run(without)["logits"], expected["logits"]) > 0.02


def test_the_definition_of_the_extension():
    matrix = torch.ones(1, 1, dtype=torch.float64)
    for _ in range(4):
        matrix = torch.kron(torch.tensor([[1.0, 1], [1, -1]], dtype=torch.float64), matrix)
    x = torch.randn(3, 5, 16, dtype=torch.float64)
    assert torch.allclose(hadamard_transform(x, 1 / math.sqrt(16)), x @ matrix.T / 4)
