"""Qwen3.5-MoE in the 35B-A3B layout: rotation of the official classes, export, reload, activation quantization.

The source is a tiny composite checkpoint with stacked routed experts, hybrid attention (3 linear : 1 gated full),
a vision tower and an MTP tower with separate experts. Everything outside the decoder blocks that reads or writes the
residual stream (embedding, head, vision merger, MTP) has to follow the rotation. Runs on CPU; no download.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import json
from types import SimpleNamespace

import pytest
import torch

from test_qwen35_mtp_rotation import LAYER_TYPES, VOCAB, _ids, _load, _main_and_mtp, _rel, _rotation, _source_tensors, _write_tokenizer

from auto_quant import RTNConfig
from auto_quant.algorithms.quantization.act import ActQuantWrapper, configure_block_actquant, wrap_block_actquant
from auto_quant.algorithms.transforms.rotation.config import INPUT_SCALES_NAME
from auto_quant.algorithms.transforms.rotation.hadamard import random_hadamard_matrix
from auto_quant.algorithms.transforms.rotation.input_scales import (
    balanced_scale,
    compute_input_scales,
    load_input_scales,
    save_input_scales,
)
from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear, OnlineHadamardNorm
from auto_quant.calibration import driver
from auto_quant.modeling.disk_layerwise import (
    DiskLayerwiseContext,
    assemble_hf_checkpoint,
    build_meta_model,
    hydrate_non_block_modules_,
)
from auto_quant.modeling.fused_moe.replace_modules import apply_replacements
from auto_quant.modeling.moe_unfuse import prepare_fused_moe_after_load

HIDDEN, EXPERTS = 64, 4
ONLINE = dict(mode="online_hadamard", online_compensation=False)  # residual stream unrotated, Hadamard at the inputs
REL_TOL = 5e-5  # RMSNorm and RoPE compute in float32
CPU = torch.device("cpu")


def _config():
    from transformers import Qwen3_5MoeConfig

    return Qwen3_5MoeConfig(
        text_config=dict(
            hidden_size=HIDDEN, num_hidden_layers=len(LAYER_TYPES), layer_types=LAYER_TYPES, vocab_size=VOCAB,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=128,
            linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=4,
            num_experts=EXPERTS, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
            mtp_num_hidden_layers=1,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 0]},
        ),
        vision_config=dict(
            depth=1, hidden_size=32, intermediate_size=64, num_heads=4, out_hidden_size=HIDDEN,
            num_position_embeddings=16, patch_size=16, temporal_patch_size=2, deepstack_visual_indexes=[],
        ),
        image_token_id=VOCAB - 1, video_token_id=VOCAB - 2, vision_start_token_id=VOCAB - 3, vision_end_token_id=VOCAB - 4,
        tie_word_embeddings=False,
    )


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as moe

    path = tmp_path_factory.mktemp("qwen35_moe_src")
    torch.manual_seed(7)
    model = moe.Qwen3_5MoeForConditionalGeneration(_config()).eval()
    norms = {name for name, module in model.named_modules() if isinstance(module, moe.Qwen3_5MoeRMSNorm)}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.rsplit(".", 1)[0] in norms:
                param.uniform_(-0.6, 0.6)
            elif name.endswith("merger.linear_fc2.bias") or (param.dim() >= 2 and not name.startswith("model.visual")):
                param.normal_(0.0, 0.1)
    model.save_pretrained(path)
    _write_tokenizer(path)
    return path


def _composite(path, dtype=torch.float64):
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as moe

    model = _load(path, moe.Qwen3_5MoeForConditionalGeneration).to(dtype)
    prepare_fused_moe_after_load(model, False)
    return model


def _text(path):
    model = _load(path).double()
    prepare_fused_moe_after_load(model, False)
    return model


@torch.no_grad()
def _image_logits(model):
    config = model.config
    generator = torch.Generator().manual_seed(3)
    vision = config.vision_config
    pixels = torch.randn(16, vision.in_channels * vision.temporal_patch_size * vision.patch_size**2, generator=generator)
    ids = _ids(11, batch=1, length=20)
    ids[ids >= VOCAB - 4] = 5
    ids[0, 4], ids[0, 5:9], ids[0, 9] = config.vision_start_token_id, config.image_token_id, config.vision_end_token_id
    extra = {}
    if "mm_token_type_ids" in inspect.signature(model.forward).parameters:
        extra["mm_token_type_ids"] = (ids == config.image_token_id).int()
    grid = torch.tensor([[1, 4, 4]])
    return model(input_ids=ids, pixel_values=pixels.to(model.lm_head.weight.dtype), image_grid_thw=grid, **extra).logits.double()


@pytest.fixture(scope="module")
def scales(source, tmp_path_factory):
    """Balanced input scales of the source model, computed from a few token batches."""
    path = tmp_path_factory.mktemp("scales") / "scales.safetensors"
    save_input_scales(compute_input_scales(_text(source), [_ids(s) for s in range(3)]), path)
    return path


def _streamed(source, save_dir=None):
    model = build_meta_model(source, dtype=torch.float64)
    apply_replacements(model)
    ctx = DiskLayerwiseContext(source, model, save_dir=save_dir, dtype=torch.float64)
    hydrate_non_block_modules_(model, ctx.loader, device="cpu", dtype=torch.float64)
    return model, ctx


def _assert_same_model(model, source, tol=REL_TOL):
    ids = _ids(1)
    ref_main, ref_mtp = _main_and_mtp(_text(source), ids)
    main, mtp = _main_and_mtp(model, ids)
    assert _rel(main, ref_main) < tol, f"main logits drift {_rel(main, ref_main):.2e}"
    assert _rel(mtp, ref_mtp) < tol, f"MTP logits drift {_rel(mtp, ref_mtp):.2e}"


@pytest.mark.parametrize("size", [512, 2048])
def test_random_hadamard_is_orthogonal_in_float64(size):
    R = random_hadamard_matrix(size, "cpu")
    assert R.dtype == torch.float64
    assert (R @ R.T - torch.eye(size, dtype=torch.float64)).abs().max() < 1e-13


def test_mtp_tower_has_the_released_layout(source):
    keys = {k for k in _source_tensors(source) if k.startswith("mtp.")}
    assert {f"mtp.layers.0.mlp.experts.{e}.{p}_proj.weight" for e in range(EXPERTS) for p in ("gate", "up", "down")} <= keys
    assert {"mtp.layers.0.mlp.gate.weight", "mtp.layers.0.mlp.shared_expert_gate.weight", "mtp.fc.weight"} <= keys


@pytest.mark.parametrize("online", [False, True])
def test_rotation_keeps_main_and_mtp_logits(source, online):
    model = _text(source)
    driver._maybe_rotate(model, SimpleNamespace(rotation=_rotation(online_compensation=online)), "cpu")
    assert model.mtp.rotation_adapter is not None
    _assert_same_model(model, source)


def test_balanced_scale_reaches_the_cauchy_schwarz_bound():
    torch.manual_seed(0)
    m, c = torch.rand(64).double() + 0.05, torch.rand(64).double() ** 4 + 0.05
    c[5] = 100.0  # a massive channel
    noise = lambda s: float((m / s**2).sum() * (c * s**2).sum())  # noqa: E731
    bound = float((m * c).sqrt().sum() ** 2)
    assert noise(balanced_scale(m, c).double()) < 1.01 * bound < 0.3 * noise(torch.ones(64).double())


@torch.no_grad()
def test_input_scales_follow_the_calibration_moments(source, scales):
    model, batches = _text(source), [_ids(s) for s in range(3)]
    got = load_input_scales(scales)
    assert len(got) == len(LAYER_TYPES) and all(len(block) == 2 + 1 + EXPERTS + 1 for block in got.values())
    linear, seen = model.model.layers[0].linear_attn.out_proj, []
    linear.register_forward_pre_hook(lambda _, args: seen.append(args[0].flatten(0, -2)))
    for ids in batches:
        model(ids)
    x = torch.cat(seen)
    want = (linear.weight.square().sum(0) / linear.weight.square().sum() / x.square().mean(0)) ** 0.25
    want = want / want.square().mean().sqrt()
    assert _rel(got[0]["linear_attn.out_proj"].double(), want) < 0.02  # bfloat16 and the energy floor


@torch.no_grad()
@pytest.mark.parametrize("scaled", [False, True])
def test_online_hadamard_leaves_the_residual_stream_alone(source, scales, scaled):
    """Same hidden states after every block, and nothing outside the blocks changes (embedding, head, MTP, norms)."""
    model, reference = _text(source), _text(source)
    settings = dict(ONLINE, input_scale_path=str(scales) if scaled else None)
    driver._maybe_rotate(model, SimpleNamespace(rotation=_rotation(**settings)), "cpu")
    saved, plain = model.state_dict(), reference.state_dict()
    assert all(torch.equal(saved[k], v) for k, v in plain.items() if not k.startswith("model.layers."))
    for block, ref in zip(model.model.layers, reference.model.layers):
        for attr in ("input_layernorm", "post_attention_layernorm"):
            norm = getattr(block, attr)
            assert isinstance(norm, OnlineHadamardNorm) and norm.eps == getattr(ref, attr).eps
            assert torch.equal(norm.weight, getattr(ref, attr).weight)
        linears = [name for name, m in block.named_modules() if isinstance(m, OnlineHadamardLinear)]
        assert len(linears) == EXPERTS + 2  # routed + shared down_proj, attention output
    ids = _ids(1)
    got = model.model(ids, output_hidden_states=True).hidden_states
    want = reference.model(ids, output_hidden_states=True).hidden_states
    assert max(_rel(a, b) for a, b in zip(got, want)) < REL_TOL
    _assert_same_model(model, source)


@pytest.mark.parametrize("settings", [{}, ONLINE], ids=["quarot", "online_hadamard"])
def test_streaming_rotation_keeps_main_and_mtp_logits(source, settings):
    model, ctx = _streamed(source)
    driver._setup_streaming_rotation(model, SimpleNamespace(rotation=_rotation(**settings)), CPU, ctx)
    layers = model.model.layers
    for i in range(len(layers)):
        ctx.load_block(layers, i, CPU)
    _assert_same_model(model, source)


def test_rotation_keeps_image_inputs(source):
    model = _composite(source)
    reference = _image_logits(model)
    stale = copy.deepcopy(model.model.visual)
    driver._maybe_rotate(model, SimpleNamespace(rotation=_rotation()), "cpu")
    assert _rel(_image_logits(model), reference) < REL_TOL
    model.model.visual = stale  # what a text-only export used to ship
    assert _rel(_image_logits(model), reference) > 1e-2


def test_disk_layerwise_export_keeps_text_mtp_and_image_inputs(source, tmp_path):
    model, ctx = _streamed(source, save_dir=tmp_path / "run" / "layers")
    driver._setup_streaming_rotation(model, SimpleNamespace(rotation=_rotation(online_compensation=False)), CPU, ctx)
    ctx.plan_resume(len(LAYER_TYPES), needs_activations=False)
    driver._store_rotation(SimpleNamespace(model=model, disk_ctx=ctx))
    layers = model.model.layers
    for i in range(len(layers)):
        ctx.finalize_block(layers, i, ctx.load_block(layers, i, CPU), {})
    ctx.checkpoint_boundary(len(layers) - 1, final=True)
    with pytest.raises(RuntimeError, match="unrotated source weights"):
        ctx.load_block(layers, 0, CPU)
    ctx.close()

    out = tmp_path / "assembled"
    assemble_hf_checkpoint(source, tmp_path / "run" / "layers", out)
    saved, src, R1 = _source_tensors(out), _source_tensors(source), ctx.streaming_rotation.R1
    changed = {k for k in src if k.startswith("model.visual.") and not torch.equal(saved[k], src[k])}
    assert changed == {"model.visual.merger.linear_fc2.weight", "model.visual.merger.linear_fc2.bias"}
    for key in changed:
        torch.testing.assert_close(saved[key], R1.T @ src[key], rtol=0, atol=1e-7)
    _assert_same_model(_text(out), source)
    assert _rel(_image_logits(_composite(out)), _image_logits(_composite(source))) < REL_TOL


@pytest.mark.parametrize("scaled", [False, True])
def test_online_hadamard_export_changes_only_block_weights(source, tmp_path, scales, scaled):
    from auto_quant.export.exporter import write_quant_settings
    from eval.model_loader import load_eval_model

    model, ctx = _streamed(source, save_dir=tmp_path / "run" / "layers")
    config = RTNConfig(rotation=_rotation(**ONLINE, input_scale_path=str(scales) if scaled else None))
    driver._setup_streaming_rotation(model, config, CPU, ctx)
    ctx.plan_resume(len(LAYER_TYPES), needs_activations=False)
    driver._store_rotation(SimpleNamespace(model=model, disk_ctx=ctx))
    layers = model.model.layers
    for i in range(len(layers)):
        ctx.finalize_block(layers, i, ctx.load_block(layers, i, CPU), {})
    ctx.checkpoint_boundary(len(layers) - 1, final=True)
    ctx.close()

    out = tmp_path / "assembled"
    assemble_hf_checkpoint(source, tmp_path / "run" / "layers", out)
    write_quant_settings(out, "auto_quant", config)
    sidecar = out / INPUT_SCALES_NAME
    assert sidecar.exists() == scaled
    saved, src = _source_tensors(out), _source_tensors(source)
    assert saved.keys() == src.keys()
    changed = {k for k in src if not torch.equal(saved[k], src[k])}
    assert changed and all(".language_model.layers." in k and "layernorm" not in k for k in changed)
    loaded, settings = load_eval_model(out, dtype=torch.float64)
    assert settings.needs_runtime_hadamard
    _assert_same_model(loaded, source)
    if scaled:
        sidecar.unlink()
        with pytest.raises(FileNotFoundError):  # without them the weights compute something else
            load_eval_model(out, dtype=torch.float64)


def test_only_the_scales_of_the_exported_weights_lie_next_to_them(scales, tmp_path):
    from auto_quant.export.exporter import write_quant_settings
    from eval.checkpoint import load_eval_checkpoint_config

    sidecar = tmp_path / INPUT_SCALES_NAME
    for path in (scales, sidecar):  # the second time the file that lies there already
        write_quant_settings(tmp_path, "auto_quant", RTNConfig(rotation=_rotation(**ONLINE, input_scale_path=str(path))))
        assert sidecar.read_bytes() == scales.read_bytes()
        assert load_eval_checkpoint_config(tmp_path).input_scale_path == str(sidecar)
    for other in (_rotation(**ONLINE), _rotation(), _rotation(enabled=False, input_scale_path=str(scales))):
        sidecar.write_bytes(scales.read_bytes())
        write_quant_settings(tmp_path, "auto_quant", RTNConfig(rotation=other))
        assert not sidecar.exists() and load_eval_checkpoint_config(tmp_path).input_scale_path is None


def test_resume_refuses_changed_input_scales(scales, tmp_path):
    plain, path = RTNConfig(rotation=_rotation(**ONLINE)), tmp_path / "scales.safetensors"
    assert "input_scale_path" not in driver._fingerprint_payload(plain)["rotation"]  # runs from before the field resume
    path.write_bytes(scales.read_bytes())
    config = RTNConfig(rotation=_rotation(**ONLINE, input_scale_path=str(path)))
    before = driver._config_fingerprint(config)
    assert before != driver._config_fingerprint(plain)
    changed = {f"{i}.{name}": scale * 2 for i, block in load_input_scales(path).items() for name, scale in block.items()}
    save_input_scales(changed, path)
    assert driver._config_fingerprint(config) != before


@pytest.mark.parametrize("rotation", [None, {}, ONLINE, "scaled"], ids=["none", "quarot", "online_hadamard", "scaled"])
def test_reload_quantizes_the_inputs_that_calibration_quantized(source, tmp_path, rotation, scales):
    """Rotated and unrotated checkpoints are scored with the activation quantizers their calibration used."""
    from auto_quant.export import export_model
    from eval.model_loader import load_eval_model

    if rotation == "scaled":
        rotation = dict(ONLINE, input_scale_path=str(scales))
    model = _text(source)
    config = RTNConfig(a_bits=4, a_groupsize=32, rotation=None if rotation is None else _rotation(**rotation))
    if rotation is not None:
        driver._maybe_rotate(model, config, "cpu")
    export_model(copy.deepcopy(model), str(tmp_path / "out"), "auto_quant", config)
    loaded, settings = load_eval_model(tmp_path / "out", dtype=torch.float64)
    assert (settings.rotate, settings.needs_runtime_hadamard) == ((rotation is not None,) * 2)
    for block in model.model.layers:
        wrap_block_actquant(block)
        configure_block_actquant(block, a_bits=4, a_asym=config.a_asym, a_clip_ratio=config.a_clip_ratio, a_groupsize=32)
    ids = _ids(1)
    with torch.no_grad():
        assert _rel(loaded(ids).logits, model(ids).logits) < REL_TOL
        assert _rel(loaded(ids).logits, _text(source)(ids).logits) > 1e-2  # the quantizers are active
    wrappers = {name: m for name, m in loaded.model.layers.named_modules() if isinstance(m, ActQuantWrapper)}
    routed = [name for name in wrappers if ".mlp.experts." in name]
    assert len(routed) == 3 * EXPERTS * len(LAYER_TYPES)
    assert {m.quantizer.groupsize for m in wrappers.values()} == {32}


def test_packed_int4_evaluation_restores_the_wrappers(source, tmp_path, scales):
    """The packed weights are those of the transformed model: evaluating them needs its Hadamards and input quantizers."""
    from auto_quant import AutoQuant, CalibrationConfig
    from auto_quant.export.exporter import write_quant_settings
    from auto_quant.export.int4_runtime import apply_int4_dir_to_model, pack_model_from_layer_dir
    from eval.checkpoint import load_eval_checkpoint_config
    from eval.model_loader import load_eval_model, restore_inference_wrappers

    out = tmp_path / "quant"
    model = build_meta_model(source)
    apply_replacements(model)
    ctx = DiskLayerwiseContext(source, model, save_dir=out / "layers", dtype=torch.bfloat16)
    hydrate_non_block_modules_(model, ctx.loader, device="cpu", dtype=torch.bfloat16)
    config = RTNConfig(bits=4, group_size=32, a_bits=4, rotation=_rotation(**ONLINE, input_scale_path=str(scales)))
    ids = _ids(1)
    calibration = CalibrationConfig(nsamples=len(ids), seqlen=ids.shape[1], batch_size=len(ids))
    AutoQuant(model, config, calibration, calib_data=[ids], device="cpu", disk_ctx=ctx).quantize()
    ctx.close()
    assemble_hf_checkpoint(source, out / "layers", out)
    write_quant_settings(out, "auto_quant", config)

    pack_model_from_layer_dir(out, tmp_path / "int4")
    packed = _load(out, dtype=torch.bfloat16)
    apply_int4_dir_to_model(packed, tmp_path / "int4")
    with torch.no_grad():
        want = load_eval_model(out)[0](ids).logits.double()
        assert _rel(packed(ids).logits.double(), want) > 0.1
        restore_inference_wrappers(packed, load_eval_checkpoint_config(out), out)
        assert torch.equal(packed(ids).logits.double(), want)


@pytest.mark.parametrize("algorithm", ["rtn", "gptq"])
def test_requant_solves_the_same_projections_behind_the_online_hadamard(source, scales, algorithm, caplog):
    """No residual target or paired input is lost to the wrappers, and the result stays as close to the source."""
    import logging
    import re

    import test_requant_review_regressions as requant_tests

    def quantize(**options):
        config = requant_tests._config(algorithm, mismatch="paired")
        config = dataclasses.replace(config, bits=8, group_size=32, **options)
        model = _text(source).float()
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="auto_quant"):
            run = driver.run_rtn if algorithm == "rtn" else driver.run_gptq_family
            run(model, config, [_ids(s, batch=1, length=24) for s in range(8)], device="cpu", seqlen=24)
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        jobs = re.findall(r"phase2 jobs: paired=(\d+) residual=(\d+)", caplog.text)
        with torch.no_grad():
            return jobs, _rel(model(_ids(1)).logits.double(), _text(source)(_ids(1)).logits)

    plain, _ = quantize()
    jobs, error = quantize(rotation=_rotation(**ONLINE, input_scale_path=str(scales)))
    assert plain and jobs == plain
    assert error < 0.8  # one missing wrapper alone costs about 1 or more


def test_wrappers_refuse_fused_experts(source, monkeypatch):
    from auto_quant.algorithms.quantization.act import wrap_actquant_for_inference
    from auto_quant.algorithms.transforms.rotation.transform import wrap_online_hadamard_for_inference
    from auto_quant.modeling import moe_unfuse

    model = _load(source)
    monkeypatch.setattr(moe_unfuse, "unfuse_loaded_experts", lambda model: False)
    with pytest.raises(RuntimeError, match="every routed expert"):
        wrap_actquant_for_inference(model, SimpleNamespace(a_bits=4))
    with pytest.raises(RuntimeError, match="every routed expert"):
        wrap_online_hadamard_for_inference(model)


def test_settings_survive_without_config_yaml(tmp_path):
    from auto_quant.export.exporter import _format_quant_config
    from eval.checkpoint import load_eval_checkpoint_config
    from eval.speed import needs_online_wrappers

    config = RTNConfig(a_bits=4, a_groupsize=128, rotation=_rotation(online_compensation=True))
    (tmp_path / "quant_config.json").write_text(_format_quant_config("auto_quant", config))
    got = load_eval_checkpoint_config(tmp_path)
    assert (got.rotate, got.rotation_mode, got.online_compensation, got.a_bits, got.a_groupsize) == (True, "quarot", True, 4, 128)
    (tmp_path / "quant_config.json").unlink()
    (tmp_path / "run_summary.json").write_text(json.dumps({"rotate": True, "quant_config": config.asdict()}))
    assert load_eval_checkpoint_config(tmp_path).online_compensation is True

    (tmp_path / "quant_config.json").write_text(_format_quant_config("auto_quant", RTNConfig(rotation=_rotation(**ONLINE))))
    got = load_eval_checkpoint_config(tmp_path)
    assert got.rotation_mode == "online_hadamard" and got.needs_runtime_hadamard
    assert needs_online_wrappers(got) == ["online Hadamard (every quantized input)"]  # e.g. vLLM must refuse it
