"""Qwen3.5 MTP head under QuaRot rotation, through the real loaders and exports.

The source is a tiny composite Qwen3.5 checkpoint in the official layout
(``model.language_model.*``, ``model.visual.*``, ``lm_head``, 15 ``mtp.*``
tensors) with hybrid attention (3 linear : 1 gated full attention) and every
RMSNorm scale ``1 + w`` drawn from [0.4, 1.6], so a dropped or misplaced norm
fusion changes the logits.

``_reference_mtp`` restates the vLLM / SGLang ``qwen3_5_mtp.py`` forward with
plain torch ops on the source tensors: hidden ``h_t`` is the main model's
final-norm output, the token is ``x[t+1]``, the rope position is ``t`` and the
MTP layer attends causally over its own rows; ``mtp.norm`` output feeds the
shared ``lm_head`` and the next draft step.

Tolerances: the models are float64 but ``Qwen3_5RMSNorm`` and RoPE compute in
float32, so a rotated model reproduces the original logits to ~2e-6 of the
logit scale. Assertions use 1e-5 of the logit scale; an MTP head left in the
source basis is off by O(1). Quantized checks compare the same quantized
weights before and after export, not against full precision.

Runs on CPU; no download.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import auto_quant  # noqa: E402,F401  (installs the MTP head on the Qwen3.5 classes)
from auto_quant import RTNConfig, RotationConfig  # noqa: E402
from auto_quant.calibration import driver  # noqa: E402
from auto_quant.modeling.disk_layerwise import (  # noqa: E402
    DiskLayerwiseContext,
    assemble_hf_checkpoint,
    build_meta_model,
    hydrate_non_block_modules_,
)
from auto_quant.modeling.qwen35_mtp import ROTATION_CONFIG_KEY  # noqa: E402
from auto_quant.utils.checkpoint_files import weight_map  # noqa: E402

HIDDEN = 64
VOCAB = 128
LAYER_TYPES = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
REL_TOL = 1e-5
MTP_KEYS = {
    "mtp.fc.weight",
    "mtp.norm.weight",
    "mtp.pre_fc_norm_hidden.weight",
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.mlp.gate_proj.weight",
    "mtp.layers.0.mlp.up_proj.weight",
    "mtp.layers.0.mlp.down_proj.weight",
    "mtp.layers.0.input_layernorm.weight",
    "mtp.layers.0.post_attention_layernorm.weight",
}


def _rotation(**overrides):
    kwargs = dict(enabled=True, mode="quarot", online_compensation=True, tie_gating=False, seed=0)
    kwargs.update(overrides)
    return RotationConfig(**kwargs)


def _composite_config():
    from transformers import Qwen3_5Config

    return Qwen3_5Config(
        text_config=dict(
            hidden_size=HIDDEN,
            intermediate_size=96,
            num_hidden_layers=len(LAYER_TYPES),
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=VOCAB,
            max_position_embeddings=128,
            mtp_num_hidden_layers=1,
            layer_types=LAYER_TYPES,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [1, 1, 0],
            },
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=HIDDEN,
            num_position_embeddings=16,
            patch_size=16,
            temporal_patch_size=2,
        ),
        tie_word_embeddings=False,
    )


def _write_tokenizer(path: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"[PAD]": 0, "[EOS]": 1, "[BOS]": 2}
    vocab.update({f"w{i}": i for i in range(3, VOCAB)})
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[PAD]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[PAD]", pad_token="[PAD]", eos_token="[EOS]", bos_token="[BOS]"
    ).save_pretrained(path)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """Official-layout composite checkpoint with non-unit norm scales."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForConditionalGeneration,
        Qwen3_5RMSNorm,
    )

    path = tmp_path_factory.mktemp("qwen35_src")
    torch.manual_seed(1234)
    model = Qwen3_5ForConditionalGeneration(_composite_config()).eval()
    norms = {name for name, module in model.named_modules() if isinstance(module, Qwen3_5RMSNorm)}
    with torch.no_grad():
        for name, param in model.named_parameters():
            owner = name.rsplit(".", 1)[0]
            if owner in norms:
                param.uniform_(-0.6, 0.6)  # 1 + w in [0.4, 1.6]
            elif param.dim() >= 2 and not name.startswith("model.visual"):
                param.normal_(0.0, 0.1)
    model.save_pretrained(path)
    _write_tokenizer(path)
    return path


def _source_tensors(path: Path) -> dict[str, torch.Tensor]:
    out = {}
    for shard in sorted(set(weight_map(path).values())):
        with safe_open(str(path / shard), framework="pt") as handle:
            for key in handle.keys():
                out[key] = handle.get_tensor(key).double()
    return out


def _load(path, cls=None, dtype=torch.float64):
    from transformers import AutoConfig, AutoModelForCausalLM

    cls = cls or AutoModelForCausalLM
    return cls.from_pretrained(str(path), config=AutoConfig.from_pretrained(str(path)), dtype=dtype).eval()


def _text_model(model):
    return getattr(model.model, "language_model", None) or model.model


def _ids(seed=0, batch=2, length=10):
    return torch.randint(3, VOCAB, (batch, length), generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def _main_and_mtp(model, ids):
    """Main logits on ``ids[:, :-1]`` and step-0 MTP logits for the same positions."""
    out = model(ids[:, :-1], output_hidden_states=True)
    hidden = out.hidden_states[-1]  # final-norm output = lm_head input
    mtp = model.mtp_logits(hidden.to(model.lm_head.weight.dtype), input_ids=ids[:, 1:])
    return out.logits.double(), mtp.double()


def _rel(got, ref):
    return float((got - ref).abs().max() / ref.abs().max())


# -- reference MTP (vLLM / SGLang qwen3_5_mtp.py forward, plain torch, float64) ---------


def _rms(x, weight, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight)


def _rope(x, positions, rotary_dim, theta):
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim))
    freqs = positions.double()[..., None] * inv_freq
    emb = torch.cat([freqs, freqs], dim=-1)
    cos, sin = emb.cos()[:, None], emb.sin()[:, None]  # [B, 1, T, rot]
    rot, rest = x[..., :rotary_dim], x[..., rotary_dim:]
    half = rotary_dim // 2
    rotated = torch.cat([-rot[..., half:], rot[..., :half]], dim=-1)
    return torch.cat([rot * cos + rotated * sin, rest], dim=-1)


def _reference_mtp(sd, hidden, tokens, positions):
    """Rows ``(hidden[:, i], tokens[:, i])`` at ``positions[:, i]``; returns (logits, mtp.norm output)."""
    cfg = _composite_config().text_config
    heads, kv_heads, head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    p = lambda key: sd[key]  # noqa: E731
    a = _rms(p("model.language_model.embed_tokens.weight")[tokens], p("mtp.pre_fc_norm_embedding.weight"))
    b = _rms(hidden.double(), p("mtp.pre_fc_norm_hidden.weight"))
    z = torch.cat([a, b], dim=-1) @ p("mtp.fc.weight").T

    batch, seq, _ = z.shape
    x = _rms(z, p("mtp.layers.0.input_layernorm.weight"))
    q_gate = (x @ p("mtp.layers.0.self_attn.q_proj.weight").T).view(batch, seq, heads, 2 * head_dim)
    q, gate = q_gate[..., :head_dim], q_gate[..., head_dim:].reshape(batch, seq, heads * head_dim)
    k = (x @ p("mtp.layers.0.self_attn.k_proj.weight").T).view(batch, seq, kv_heads, head_dim)
    v = (x @ p("mtp.layers.0.self_attn.v_proj.weight").T).view(batch, seq, kv_heads, head_dim)
    q = _rms(q, p("mtp.layers.0.self_attn.q_norm.weight")).transpose(1, 2)
    k = _rms(k, p("mtp.layers.0.self_attn.k_norm.weight")).transpose(1, 2)
    v = v.transpose(1, 2)
    rotary_dim = int(head_dim * cfg.rope_parameters["partial_rotary_factor"])
    theta = cfg.rope_parameters["rope_theta"]
    q, k = _rope(q, positions, rotary_dim, theta), _rope(k, positions, rotary_dim, theta)
    k = k.repeat_interleave(heads // kv_heads, dim=1)
    v = v.repeat_interleave(heads // kv_heads, dim=1)
    scores = (q @ k.transpose(-1, -2)) / head_dim**0.5
    scores = scores.masked_fill(torch.ones(seq, seq, dtype=torch.bool).triu(1), float("-inf"))
    attn = (scores.softmax(-1) @ v).transpose(1, 2).reshape(batch, seq, heads * head_dim)
    z = z + (attn * torch.sigmoid(gate)) @ p("mtp.layers.0.self_attn.o_proj.weight").T
    x = _rms(z, p("mtp.layers.0.post_attention_layernorm.weight"))
    mlp = F.silu(x @ p("mtp.layers.0.mlp.gate_proj.weight").T) * (x @ p("mtp.layers.0.mlp.up_proj.weight").T)
    z = z + mlp @ p("mtp.layers.0.mlp.down_proj.weight").T
    out = _rms(z, p("mtp.norm.weight"))
    return out @ p("lm_head.weight").T, out


@torch.no_grad()
def _references(source, ids):
    """Main logits, step-0 MTP logits and the final-norm hidden of the unrotated source."""
    model = _load(source)
    main = model(ids[:, :-1], output_hidden_states=True)
    hidden = main.hidden_states[-1]
    positions = torch.arange(ids.shape[1] - 1).expand(ids.shape[0], -1)
    mtp, _ = _reference_mtp(_source_tensors(source), hidden, ids[:, 1:], positions)
    return main.logits.double(), mtp, hidden


def _assert_matches_reference(model, source, ids):
    ref_main, ref_mtp, _ = _references(source, ids)
    main, mtp = _main_and_mtp(model, ids)
    assert _rel(main, ref_main) < REL_TOL, f"main logits drift {_rel(main, ref_main):.2e}"
    assert _rel(mtp, ref_mtp) < REL_TOL, f"MTP logits drift {_rel(mtp, ref_mtp):.2e}"


# -- loader entry points -------------------------------------------------------------


def test_auto_model_for_causal_lm_loads_mtp_without_vision(source):
    from eval.model_loader import load_eval_model

    sd = _source_tensors(source)
    assert MTP_KEYS == {k for k in sd if k.startswith("mtp.")}
    model = _load(source)
    assert type(model).__name__ == "Qwen3_5ForCausalLM"
    assert not any("visual" in name for name, _ in model.named_parameters())
    state = model.state_dict()
    for key in MTP_KEYS:
        torch.testing.assert_close(state[key].double(), sd[key], rtol=0, atol=0)

    loaded, _ = load_eval_model(source, dtype=torch.float64)
    assert type(loaded).__name__ == "Qwen3_5ForCausalLM" and loaded.mtp is not None

    import importlib.util

    spec = importlib.util.spec_from_file_location("eval_int4_model", ROOT / "scripts" / "eval_int4_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    int4_model = module._load_model(str(source), "")
    assert type(int4_model).__name__ == "Qwen3_5ForCausalLM" and int4_model.mtp is not None


def test_build_meta_model_hydrates_mtp(source):
    model = build_meta_model(source, dtype=torch.float64)
    assert type(model).__name__ == "Qwen3_5ForCausalLM"
    assert all(p.is_meta for p in model.mtp.parameters())
    ctx = DiskLayerwiseContext(source, model, save_dir=None, dtype=torch.float64)
    hydrate_non_block_modules_(model, ctx.loader, device="cpu", dtype=torch.float64)
    sd = _source_tensors(source)
    state = model.mtp.state_dict()
    for key in MTP_KEYS:
        torch.testing.assert_close(state[key[len("mtp.") :]], sd[key], rtol=0, atol=0)


# -- MTP semantics: alignment, positions, cache --------------------------------------


@torch.no_grad()
def test_mtp_alignment_positions_and_cache(source):
    from transformers.cache_utils import DynamicCache

    model = _load(source)
    ids = _ids(1)
    ref_main, ref_mtp, hidden = _references(source, ids)
    _, mtp = _main_and_mtp(model, ids)
    assert _rel(mtp, ref_mtp) < REL_TOL

    # The extraction point is the final-norm output: the last block's raw output differs.
    captured = {}
    handle = model.model.layers[-1].register_forward_hook(lambda m, a, out: captured.setdefault("h", out))
    model.model(ids[:, :-1])
    handle.remove()
    pre_norm = model.mtp_logits(captured["h"], input_ids=ids[:, 1:]).double()
    assert _rel(pre_norm, ref_mtp) > 1e-2

    # Incremental decoding with a dedicated cache: default positions continue from its length.
    cache = DynamicCache()
    steps = [model.mtp_logits(hidden[:, :4], input_ids=ids[:, 1:5], past_key_values=cache)]
    for t in range(4, hidden.shape[1]):
        steps.append(model.mtp_logits(hidden[:, t : t + 1], input_ids=ids[:, t + 1 : t + 2], past_key_values=cache))
    assert cache.get_seq_length() == hidden.shape[1]
    torch.testing.assert_close(torch.cat(steps, 1).double(), mtp, rtol=0, atol=1e-10)

    with pytest.raises(ValueError, match="dedicated to the MTP head"):
        model.mtp_logits(hidden, input_ids=ids[:, 1:], past_key_values=DynamicCache(config=model.config))


@torch.no_grad()
def test_chained_draft_step_and_cache_rollback(source):
    """Step 1 reuses the step-0 output at position t+1; cropping the cache restores step 0."""
    from transformers.cache_utils import DynamicCache

    model = _load(source)
    ids = _ids(2, batch=1)
    _, _, hidden = _references(source, ids)
    sd = _source_tensors(source)
    T = hidden.shape[1]

    cache = DynamicCache()
    out0 = model.mtp_forward(hidden, input_ids=ids[:, 1:], past_key_values=cache)
    draft = model.lm_head(out0[:, -1:]).argmax(-1)
    logits1 = model.mtp_logits(out0[:, -1:], input_ids=draft, past_key_values=cache, spec_step_idx=1)

    positions = torch.arange(T)[None]
    _, ref_out0 = _reference_mtp(sd, hidden, ids[:, 1:], positions)
    rows = torch.cat([hidden, ref_out0[:, -1:]], 1)
    tokens = torch.cat([ids[:, 1:], draft], 1)
    ref_logits, _ = _reference_mtp(sd, rows, tokens, torch.arange(T + 1)[None])
    assert _rel(logits1.double(), ref_logits[:, -1:]) < REL_TOL

    # Speculative rollback: drop the drafted entry, then continue with the next verified row.
    cache = DynamicCache()
    out0 = model.mtp_forward(hidden[:, :-1], input_ids=ids[:, 1:-1], past_key_values=cache)
    draft = model.lm_head(out0[:, -1:]).argmax(-1)
    model.mtp_logits(out0[:, -1:], input_ids=draft, past_key_values=cache, spec_step_idx=1)
    cache.crop(-1)
    assert cache.get_seq_length() == T - 1
    last = model.mtp_logits(hidden[:, -1:], input_ids=ids[:, -1:], past_key_values=cache)
    full = model.mtp_logits(hidden, input_ids=ids[:, 1:])
    torch.testing.assert_close(last, full[:, -1:], rtol=0, atol=1e-10)


# -- rotation, quantization disabled -------------------------------------------------


@pytest.mark.parametrize("cls_name", ["auto", "Qwen3_5ForConditionalGeneration"])
def test_rotation_keeps_main_and_mtp_logits(source, cls_name):
    from transformers.models.qwen3_5 import modeling_qwen3_5

    cls = None if cls_name == "auto" else getattr(modeling_qwen3_5, cls_name)
    model = _load(source, cls)
    ids = _ids(3)
    driver._maybe_rotate(model, SimpleNamespace(rotation=_rotation()), "cpu")
    assert model.mtp.rotation_adapter is not None
    assert torch.count_nonzero(model.mtp.pre_fc_norm_embedding.weight) == 0
    _assert_matches_reference(model, source, ids)

    # The source MTP tensors (what export used to copy) are wrong for the rotated model.
    stale = copy.deepcopy(model)
    stale.mtp = _load(source, cls).mtp
    _, ref_mtp, _ = _references(source, ids)
    _, mtp = _main_and_mtp(stale, ids)
    assert _rel(mtp, ref_mtp) > 0.1


@torch.no_grad()
def test_rotated_chained_step_matches_reference(source):
    from transformers.cache_utils import DynamicCache

    model = _load(source)
    driver._maybe_rotate(model, SimpleNamespace(rotation=_rotation()), "cpu")
    ids = _ids(4, batch=1)
    _, _, ref_hidden = _references(source, ids)
    sd = _source_tensors(source)
    T = ref_hidden.shape[1]

    hidden = model(ids[:, :-1], output_hidden_states=True).hidden_states[-1]
    cache = DynamicCache()
    out0 = model.mtp_forward(hidden, input_ids=ids[:, 1:], past_key_values=cache)
    draft = model.lm_head(out0[:, -1:]).argmax(-1)
    logits1 = model.mtp_logits(out0[:, -1:], input_ids=draft, past_key_values=cache, spec_step_idx=1)

    _, ref_out0 = _reference_mtp(sd, ref_hidden, ids[:, 1:], torch.arange(T)[None])
    rows = torch.cat([ref_hidden, ref_out0[:, -1:]], 1)
    ref_logits, _ = _reference_mtp(sd, rows, torch.cat([ids[:, 1:], draft], 1), torch.arange(T + 1)[None])
    assert _rel(logits1.double(), ref_logits[:, -1:]) < REL_TOL


def _streamed_model(source, save_dir=None, dtype=torch.float64, **kwargs):
    model = build_meta_model(source, dtype=dtype)
    ctx = DiskLayerwiseContext(source, model, save_dir=save_dir, dtype=dtype, **kwargs)
    hydrate_non_block_modules_(model, ctx.loader, device="cpu", dtype=dtype)
    return model, ctx


def test_streaming_rotation_keeps_main_and_mtp_logits(source):
    model, ctx = _streamed_model(source)
    driver._setup_streaming_rotation(model, SimpleNamespace(rotation=_rotation()), torch.device("cpu"), ctx)
    layers = model.model.layers
    for i in range(len(layers)):
        ctx.load_block(layers, i, torch.device("cpu"))
    _assert_matches_reference(model, source, _ids(5))


# -- export / reload -----------------------------------------------------------------


def _wrap_online(model):
    from auto_quant.algorithms.transforms.rotation import wrap_online_hadamard_for_inference

    wrap_online_hadamard_for_inference(model)
    return model


def _eval_load(path, dtype=torch.float64):
    from eval.checkpoint import EvalCheckpointConfig
    from eval.model_loader import load_eval_model

    cfg = EvalCheckpointConfig(quant_model=str(path), rotate=True, online_compensation=True, cross_head_hadamard=True)
    model, _ = load_eval_model(path, dtype=dtype, ckpt_cfg=cfg)
    return model


def _assert_exported_layout(out: Path, source: Path, adapted_mtp: dict[str, torch.Tensor]):
    config = json.loads((out / "config.json").read_text())
    assert config["architectures"] == ["Qwen3_5ForConditionalGeneration"]
    assert config["model_type"] == "qwen3_5" and "vision_config" in config
    assert config["text_config"][ROTATION_CONFIG_KEY] is True
    assert config["text_config"]["mtp_num_hidden_layers"] == 1
    assert not (out / "model.safetensors").exists() or not (out / "model.safetensors.index.json").exists()

    saved = _source_tensors(out)
    src = _source_tensors(source)
    assert {k for k in src if k.startswith("model.visual.")} <= set(saved)
    assert MTP_KEYS | {"mtp.rotation_adapter.rotation", "mtp.rotation_adapter.head_scale"} <= set(saved)
    for key, value in adapted_mtp.items():
        torch.testing.assert_close(saved[key], value.double(), rtol=0, atol=0)
    # The embedding branch is folded into fc, so the source fc must not survive.
    assert not torch.equal(saved["mtp.fc.weight"], src["mtp.fc.weight"])


def _adapted_mtp_state(model) -> dict[str, torch.Tensor]:
    return {f"mtp.{k}": v.detach().clone() for k, v in model.mtp.state_dict().items()}


def test_regular_export_reload_keeps_rotated_mtp(source, tmp_path):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    from auto_quant.export import export_model

    model = _load(source)
    driver._maybe_rotate(model, SimpleNamespace(rotation=_rotation()), "cpu")
    ids = _ids(6)
    before = _main_and_mtp(model, ids)
    adapted = _adapted_mtp_state(model)

    out = tmp_path / "export"
    export_model(model, str(out), "auto_quant", RTNConfig())
    _assert_exported_layout(out, source, adapted)

    for reloaded in (_eval_load(out), _wrap_online(_load(out, Qwen3_5ForConditionalGeneration))):
        assert reloaded.mtp.rotation_adapter is not None
        after = _main_and_mtp(reloaded, ids)
        torch.testing.assert_close(after[0], before[0], rtol=0, atol=1e-12)
        torch.testing.assert_close(after[1], before[1], rtol=0, atol=1e-12)
        _assert_matches_reference(reloaded, source, ids)


def _commit_rotated_layers(source, run_dir):
    """Rotation-only disk-layerwise run: rotate-on-hydrate, save every block, commit."""
    model, ctx = _streamed_model(source, save_dir=run_dir / "layers")
    config = RTNConfig(rotation=_rotation())
    driver._setup_streaming_rotation(model, config, torch.device("cpu"), ctx)
    ctx.plan_resume(len(LAYER_TYPES), needs_activations=False)
    driver._store_settings(SimpleNamespace(model=model, disk_ctx=ctx, config=config))
    layers = model.model.layers
    rotated = []
    for i in range(len(layers)):
        layer = ctx.load_block(layers, i, torch.device("cpu"))
        rotated.append(copy.deepcopy(layer))
        ctx.finalize_block(layers, i, layer, {})
    ctx.checkpoint_boundary(len(layers) - 1, final=True)
    ctx.close()
    for i, layer in enumerate(rotated):
        layers[i] = layer
    return model


def test_disk_layerwise_assemble_reload_keeps_rotated_mtp(source, tmp_path):
    model = _commit_rotated_layers(source, tmp_path / "run")
    ids = _ids(7)
    before = _main_and_mtp(model, ids)
    out = tmp_path / "assembled"
    assemble_hf_checkpoint(source, tmp_path / "run" / "layers", out)
    _assert_exported_layout(out, source, _adapted_mtp_state(model))

    reloaded = _eval_load(out)
    after = _main_and_mtp(reloaded, ids)
    torch.testing.assert_close(after[0], before[0], rtol=0, atol=1e-12)
    torch.testing.assert_close(after[1], before[1], rtol=0, atol=1e-12)
    _assert_matches_reference(reloaded, source, ids)


def test_assembly_never_refills_adapted_mtp_from_source(source, tmp_path):
    _commit_rotated_layers(source, tmp_path / "run")
    path = tmp_path / "run" / "layers" / "non_block.pt"
    payload = torch.load(path, weights_only=False)
    assert payload["mtp"] == {"attached": True, "rotation_adapter": True}
    del payload["state_dict"]["mtp.fc.weight"]
    torch.save(payload, path)
    with pytest.raises(RuntimeError, match="refusing to fall back"):
        assemble_hf_checkpoint(source, tmp_path / "run" / "layers", tmp_path / "assembled")


def test_missing_adapter_tensors_fail_loudly(source, tmp_path):
    from auto_quant.export import export_model

    model = _load(source)
    driver._maybe_rotate(model, SimpleNamespace(rotation=_rotation()), "cpu")
    out = tmp_path / "export"
    export_model(model, str(out), "auto_quant", RTNConfig())
    index = json.loads((out / "model.safetensors.index.json").read_text())
    for shard in set(index["weight_map"].values()):
        with safe_open(str(out / shard), framework="pt") as handle:
            kept = {k: handle.get_tensor(k) for k in handle.keys() if "rotation_adapter" not in k}
        from safetensors.torch import save_file

        save_file(kept, str(out / shard))
    index["weight_map"] = {k: v for k, v in index["weight_map"].items() if "rotation_adapter" not in k}
    (out / "model.safetensors.index.json").write_text(json.dumps(index))
    broken = _load(out)
    ids = _ids(8)
    with pytest.raises(RuntimeError, match="adapter tensors were not loaded"):
        _main_and_mtp(broken, ids)


# -- quantized operation -------------------------------------------------------------


def _rtn(rotation=None):
    return RTNConfig(bits=4, group_size=16, sym=True, rotation=rotation or _rotation())


def _assert_finite_and_equal(before, after, atol):
    for tensor in (*before, *after):
        assert torch.isfinite(tensor).all()
    torch.testing.assert_close(after[0], before[0], rtol=0, atol=atol)
    torch.testing.assert_close(after[1], before[1], rtol=0, atol=atol)


def test_quantized_regular_export_reload(source, tmp_path):
    from auto_quant import AutoQuant

    model = _load(source, dtype=torch.float32)
    sd = _source_tensors(source)
    quant = AutoQuant(model, quant_config=_rtn(), device="cpu")
    quant.quantize()
    ids = _ids(9)
    before = _main_and_mtp(model, ids)
    # The MTP decoder layer stays full precision (only fc / pre_fc_norm_embedding are folded).
    torch.testing.assert_close(
        model.mtp.layers[0].mlp.up_proj.weight.double(), sd["mtp.layers.0.mlp.up_proj.weight"], rtol=0, atol=0
    )
    quant.export(str(tmp_path / "export"))
    after = _main_and_mtp(_eval_load(tmp_path / "export", dtype=torch.float32), ids)
    _assert_finite_and_equal(before, after, atol=1e-5)
    # 4-bit RTN of a random 64-wide model is far from full precision (~0.8 relative),
    # but the source-basis head on the same quantized trunk is about twice as far off.
    _, ref_mtp, _ = _references(source, ids)
    stale = copy.deepcopy(model)
    stale.mtp = _load(source, dtype=torch.float32).mtp
    assert _rel(after[1], ref_mtp) < 0.75 * _rel(_main_and_mtp(stale, ids)[1], ref_mtp)


def test_quantized_disk_layerwise_assemble_reload(source, tmp_path):
    from auto_quant import AutoQuant

    model, ctx = _streamed_model(source, save_dir=tmp_path / "run" / "layers", dtype=torch.float32)
    quantized = {}
    finalize = ctx.finalize_block

    def keep(layers, i, layer, quantizers):
        quantized[i] = copy.deepcopy(layer)
        finalize(layers, i, layer, quantizers)

    ctx.finalize_block = keep
    try:
        AutoQuant(model, quant_config=_rtn(), device="cpu", disk_ctx=ctx).quantize()
    finally:
        ctx.close()
    for i, layer in quantized.items():
        model.model.layers[i] = layer
    ids = _ids(10)
    before = _main_and_mtp(model, ids)

    out = tmp_path / "assembled"
    assemble_hf_checkpoint(source, tmp_path / "run" / "layers", out)
    assert json.loads((out / "config.json").read_text())["text_config"][ROTATION_CONFIG_KEY] is True
    after = _main_and_mtp(_eval_load(out, dtype=torch.float32), ids)
    _assert_finite_and_equal(before, after, atol=1e-5)

    # Same R1 and RTN on both paths: the regular export computes the same logits.
    regular = _load(source, dtype=torch.float32)
    AutoQuant(regular, quant_config=_rtn(), device="cpu").quantize()
    _assert_finite_and_equal(before, _main_and_mtp(regular, ids), atol=1e-4)


def _gptq():
    from auto_quant import GPTQConfig

    return GPTQConfig(bits=4, group_size=16, sym=True, rotation=_rotation())


def _calibration():
    ids = _ids(30, batch=4, length=8)
    return [ids[:2], ids[2:]]


def _gptq_disk_run(source, run_dir, *, resume=False, crash_at=None):
    model, ctx = _streamed_model(source, save_dir=run_dir / "layers", dtype=torch.float32, resume=resume)
    if crash_at is not None:
        load = ctx.load_block

        def crash(layers, i, dev):
            if i == crash_at:
                raise RuntimeError("simulated crash")
            return load(layers, i, dev)

        ctx.load_block = crash
    try:
        driver.run_gptq_family(model, _gptq(), _calibration(), device="cpu", seqlen=8, disk_ctx=ctx)
    finally:
        ctx.close()
    return ctx


def test_disk_layerwise_resume_regenerates_adapted_mtp(source, tmp_path):
    """A resumed run assembles the same checkpoint as an uninterrupted one, even
    when the interrupted run left a pre-fix ``non_block.pt`` (source MTP tensors)."""
    _gptq_disk_run(source, tmp_path / "full")
    assemble_hf_checkpoint(source, tmp_path / "full" / "layers", tmp_path / "full_out")

    with pytest.raises(RuntimeError, match="simulated crash"):
        _gptq_disk_run(source, tmp_path / "resumed", crash_at=2)
    non_block = tmp_path / "resumed" / "layers" / "non_block.pt"
    payload = torch.load(non_block, weights_only=False)
    src = _source_tensors(source)
    legacy = {k: v for k, v in payload["state_dict"].items() if not k.startswith("mtp.")}
    legacy.update({k: src[k].float() for k in MTP_KEYS})
    torch.save({"state_dict": legacy}, non_block)

    ctx = _gptq_disk_run(source, tmp_path / "resumed", resume=True)
    assert ctx.start_layer == 2
    assert torch.load(non_block, weights_only=False)["mtp"]["rotation_adapter"]
    assemble_hf_checkpoint(source, tmp_path / "resumed" / "layers", tmp_path / "resumed_out")

    full, resumed = _source_tensors(tmp_path / "full_out"), _source_tensors(tmp_path / "resumed_out")
    assert full.keys() == resumed.keys()
    for key in full:
        assert torch.equal(full[key], resumed[key]), key
    config = json.loads((tmp_path / "resumed_out" / "config.json").read_text())
    assert config["text_config"][ROTATION_CONFIG_KEY] is True


# -- scripts/run_quantization.py end to end ------------------------------------------


def _run_cli(source, out, tokens, *extra):
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_quantization.py"),
        "--pretrained-model", str(source),
        "--quantized-model-dir", str(out),
        "--algorithm", "gptq",
        "--bits", "4",
        "--group-size", "16",
        "--n-samples", "4",
        "--seq-len", "16",
        "--tokens-cache", str(tokens),
        "--device", "cpu",
        "--rotate",
        "--online-compensation",
        "--no-tie-gating",
        *extra,
    ]
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


def test_run_quantization_cli_regular_and_disk_layerwise(source, tmp_path):
    tokens = tmp_path / "tokens.pt"
    torch.save([_ids(20 + i, batch=1, length=16)[0] for i in range(4)], tokens)
    regular, disk = tmp_path / "regular", tmp_path / "disk"
    _run_cli(source, regular, tokens)
    _run_cli(source, disk, tokens, "--disk-layerwise")

    ids = _ids(11)
    outputs = []
    for out in (regular, disk):
        config = json.loads((out / "config.json").read_text())
        assert config["architectures"] == ["Qwen3_5ForConditionalGeneration"]
        assert config["text_config"][ROTATION_CONFIG_KEY] is True
        from eval.model_loader import load_eval_model

        model, ckpt = load_eval_model(out, dtype=torch.float32)  # rotation flags from config.yaml
        assert ckpt.rotate and ckpt.online_compensation
        assert type(model).__name__ == "Qwen3_5ForCausalLM" and model.mtp.rotation_adapter is not None
        outputs.append(_main_and_mtp(model, ids))
    for tensor in (*outputs[0], *outputs[1]):
        assert torch.isfinite(tensor).all()
    # Both entry points rotate with the same seed and run GPTQ on the same calibration
    # tokens in bfloat16, so they export the same weights (bit-identical on CPU).
    assert _rel(outputs[1][0], outputs[0][0]) < 1e-3
    assert _rel(outputs[1][1], outputs[0][1]) < 1e-3
