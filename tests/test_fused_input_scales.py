"""``rotation.fuse_input_scales``: the input scales of online_hadamard inside norm gains, up_proj and v_proj.

The reference is always the same run with the same tied scales next to the weights (``fuse_input_scales=False``).
Runs on CPU with a tiny Qwen3 (grouped-query attention) and the tiny Qwen3.5-MoE of the rotation tests; no download.
"""

from __future__ import annotations

import copy
import dataclasses
import json

import pytest
import torch

import test_requant_review_regressions as requant_tests
from test_qwen35_moe_rotation_export import CPU, EXPERTS, ONLINE, _ids, _rel, _rotation, _source_tensors, _text, source  # noqa: F401
from test_qwen35_mtp_rotation import VOCAB, _load, _write_tokenizer

from auto_quant import RTNConfig
from auto_quant.algorithms.quantization.act import configure_block_actquant, wrap_block_actquant
from auto_quant.algorithms.transforms.rotation import fuse_scales
from auto_quant.algorithms.transforms.rotation.config import INPUT_SCALES_NAME
from auto_quant.algorithms.transforms.rotation.input_scales import compute_input_scales, load_input_scales, save_input_scales
from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear, OnlineHadamardNorm
from auto_quant.algorithms.transforms.rotation.record import FUSED_HADAMARD_METHOD
from auto_quant.algorithms.transforms.rotation.transform import rms_norm_scale
from auto_quant.calibration import driver
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.kernels.requant import _recover_w_int
from auto_quant.modeling.analyzer import ModelAnalyzer

FAMILIES = ("qwen3", "qwen3_5_moe")


@pytest.fixture(scope="module")
def dense(tmp_path_factory):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    path = tmp_path_factory.mktemp("qwen3_src")
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(
        hidden_size=64, num_hidden_layers=2, vocab_size=VOCAB, num_attention_heads=8, num_key_value_heads=2, head_dim=16,
        intermediate_size=192, max_position_embeddings=128, tie_word_embeddings=False,  # 192 = 12 x 16, like 12288
    )).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.uniform_(0.2, 2.0) if "layernorm" in name else param.normal_(0.0, 0.1) if param.dim() == 2 else None
    model.to(torch.bfloat16).save_pretrained(path)
    _write_tokenizer(path)
    return path


@pytest.fixture(scope="module")
def paths(source, dense):  # noqa: F811
    return {"qwen3": dense, "qwen3_5_moe": source}


@pytest.fixture(scope="module")
def tied(paths, tmp_path_factory):
    files = {}
    for family, path in paths.items():
        files[family] = str(tmp_path_factory.mktemp(family) / "tied.safetensors")
        save_input_scales(compute_input_scales(_text(path), [_ids(s) for s in range(3)], tied=True), files[family])
    return files


def _scales_left(model) -> list[str]:
    return [
        name for name, module in model.named_modules()
        if isinstance(module, OnlineHadamardNorm) and module.scale is not None
        or isinstance(module, OnlineHadamardLinear) and module.transform.scale is not None
    ]


def _quantize(model, scales, fuse, *, requant=False, a_bits=16, algorithm="rtn", **run_options):
    config = dataclasses.replace(
        requant_tests._config(algorithm, mismatch="paired"), bits=4, group_size=32, a_bits=a_bits, use_requant=requant,
        rotation=_rotation(**ONLINE, input_scale_path=scales, fuse_input_scales=fuse),
    )
    run = driver.run_rtn if algorithm == "rtn" else driver.run_gptq_family
    quantizers = run(model, config, [_ids(s, batch=1, length=24) for s in range(4)], device="cpu", seqlen=24, **run_options)
    for block in model.model.layers:
        wrap_block_actquant(block)
        configure_block_actquant(block, a_bits=a_bits, a_asym=True, a_clip_ratio=0.9, a_groupsize=-1)
    return quantizers


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16], ids=["fp64", "bf16"])
def test_fusing_keeps_the_full_precision_function(paths, tied, family, dtype):
    model = _text(paths[family]).to(dtype)
    want = copy.deepcopy(model)(_ids(1)).logits.double()
    config = RTNConfig(rotation=_rotation(**ONLINE, input_scale_path=tied[family], fuse_input_scales=True))
    driver._maybe_rotate(model, config, "cpu")
    scaled = model(_ids(1)).logits.double()
    assert _scales_left(model)
    assert fuse_scales.fuse_model(model) > 0 and not _scales_left(model)
    assert fuse_scales.fuse_model(model) == 0  # nothing is moved twice
    fused = model(_ids(1)).logits.double()
    if dtype == torch.float64:
        assert _rel(fused, want) < 5e-5 and _rel(fused, scaled) < 5e-6
    else:  # no further from the original than with the scales at run time, up to the noise of bf16
        assert _rel(fused, want) < 1.5 * _rel(scaled, want)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("algorithm, requant, a_bits", [("rtn", False, 16), ("rtn", False, 4), ("rtn", True, 16),
                                                         ("rtn", True, 4), ("gptq", True, 16)])
def test_quantized_model_matches_the_unfused_reference(paths, tied, family, algorithm, requant, a_bits):
    options = dict(requant=requant, a_bits=a_bits, algorithm=algorithm)
    reference, model = _text(paths[family]), _text(paths[family])
    want = _quantize(reference, tied[family], False, **options)
    got = _quantize(model, tied[family], True, **options)
    assert _scales_left(reference) and not _scales_left(model)
    with torch.no_grad():
        logits = reference(_ids(1)).logits
        assert _rel(model(_ids(1)).logits, logits) < 2e-5
        assert _rel(logits, _text(paths[family])(_ids(1)).logits) > 1e-2
    weights, others = ({n.replace(".module", ""): p for n, p in m.named_parameters()} for m in (reference, model))
    assert {n: p.shape for n, p in weights.items()} == {n: p.shape for n, p in others.items()}
    assert want.keys() == got.keys()
    moved = 0
    for key in want:
        a, b = _recover_w_int(weights[key + ".weight"], want[key]), _recover_w_int(others[key + ".weight"], got[key])
        assert torch.equal(a, b), key  # the integer codes
        assert torch.equal(want[key].zero, got[key].zero)
        moved += not torch.equal(want[key].scale, got[key].scale)
    changed = {n.rsplit(".", 2)[-2] for n in weights if not torch.equal(weights[n], others[n])}
    assert changed == {"input_layernorm", "post_attention_layernorm", "up_proj", "v_proj"} | ({"norm"} if family != "qwen3" else set())
    assert moved


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("disk", [False, True], ids=["memory", "disk"])
def test_export_has_no_scales_and_loads_with_plain_transforms(paths, tied, family, disk, tmp_path):
    from auto_quant import AutoQuant, CalibrationConfig
    from auto_quant.export.exporter import write_quant_settings
    from auto_quant.export.int4_runtime import apply_int4_dir_to_model, pack_model_from_layer_dir
    from auto_quant.modeling.disk_layerwise import (
        DiskLayerwiseContext, assemble_hf_checkpoint, build_meta_model, hydrate_non_block_modules_,
    )
    from auto_quant.modeling.fused_moe.replace_modules import apply_replacements
    from eval.model_loader import load_eval_model, restore_inference_wrappers

    src, ids, loaded = paths[family], _ids(1), {}
    for fuse in (False, True):
        out = tmp_path / f"fuse_{fuse}"
        config = RTNConfig(bits=4, group_size=32, rotation=_rotation(**ONLINE, input_scale_path=tied[family], fuse_input_scales=fuse))
        if disk:
            model = build_meta_model(src)
            apply_replacements(model)
            ctx = DiskLayerwiseContext(src, model, save_dir=out / "layers", dtype=torch.bfloat16)
            hydrate_non_block_modules_(model, ctx.loader, device="cpu", dtype=torch.bfloat16)
        else:
            model, ctx = _text(src).to(torch.bfloat16), None
        calibration = CalibrationConfig(nsamples=len(ids), seqlen=ids.shape[1], batch_size=len(ids))
        quant = AutoQuant(model, config, calibration, calib_data=[ids], device="cpu", **({"disk_ctx": ctx} if disk else {}))
        quant.quantize()
        if disk:
            ctx.close()
            assemble_hf_checkpoint(src, out / "layers", out)
            write_quant_settings(out, "auto_quant", config)
        else:
            quant.export(str(out))
        loaded[fuse], settings = load_eval_model(out)
        assert settings.needs_runtime_hadamard and (settings.input_scale_path is None) == fuse
        assert (out / INPUT_SCALES_NAME).exists() == (not fuse)
        marker = json.loads((out / "config.json").read_text()).get("quantization_config")
        assert (marker is not None) == fuse  # an engine that does not know the transforms refuses the checkpoint
    assert not _scales_left(loaded[True])
    with torch.no_grad():
        want, got = (loaded[fuse](ids).logits.double() for fuse in (False, True))
        full = _text(src)(ids).logits
    assert _rel(got, want) < 0.25 * _rel(want, full)  # bf16 rounding, far below the quantization error
    a, b = _source_tensors(tmp_path / "fuse_False"), _source_tensors(tmp_path / "fuse_True")
    assert {k: (v.shape, v.dtype) for k, v in a.items()} == {k: (v.shape, v.dtype) for k, v in b.items()}

    layers = len(loaded[True].model.layers)
    assert marker["quant_method"] == FUSED_HADAMARD_METHOD and marker["rotation"]["a_bits"] == 16
    sites = marker["rotation"]["sites"]
    assert sites["input_layernorm"] == {"width": 64, "layers": layers}
    if family == "qwen3":
        assert sites["mlp.down_proj"] == {"width": 192, "layers": layers} and len(sites) == 4
    else:
        assert sites["mlp.experts.down_proj"] == {"width": 32, "layers": layers}
        assert sites["linear_attn.out_proj"]["layers"] + sites["self_attn.o_proj"]["layers"] == layers
    if disk:  # the packed integers belong to the fused weights as well
        pack_model_from_layer_dir(out, tmp_path / "int4")
        packed = _load(out, dtype=torch.bfloat16)
        apply_int4_dir_to_model(packed, tmp_path / "int4")
        restore_inference_wrappers(packed, settings, out)
        with torch.no_grad():
            assert torch.equal(packed(ids).logits.double(), got)


def test_a_resumed_run_stores_the_same_layers(paths, tied, tmp_path):
    """Finished blocks are fused already: a resumed run must neither load nor scale them again."""
    from auto_quant.modeling.disk_layerwise import DiskLayerwiseContext, build_meta_model, hydrate_non_block_modules_

    config = RTNConfig(bits=4, group_size=32, use_requant=True,
                       rotation=_rotation(**ONLINE, input_scale_path=tied["qwen3"], fuse_input_scales=True))
    src, batches = paths["qwen3"], [_ids(s, batch=1, length=24) for s in range(4)]

    def run(out, crash_at=None, resume=False):
        model = build_meta_model(src)
        ctx = DiskLayerwiseContext(src, model, save_dir=out / "layers", dtype=torch.bfloat16, resume=resume)
        hydrate_non_block_modules_(model, ctx.loader, device="cpu", dtype=torch.bfloat16)
        load = ctx.load_block

        def load_block(layers, i, dev):
            if i == crash_at:
                raise RuntimeError("simulated crash")
            return load(layers, i, dev)

        ctx.load_block = load_block
        try:
            driver.run_rtn(model, config, batches, device="cpu", seqlen=24, disk_ctx=ctx)
        finally:
            ctx.close()
        return ctx.start_layer

    run(tmp_path / "whole")
    with pytest.raises(RuntimeError, match="simulated crash"):
        run(tmp_path / "parts", crash_at=1)
    assert run(tmp_path / "parts", resume=True) == 1
    for i in range(2):
        a, b = (torch.load(tmp_path / out / "layers" / f"layer_{i:04d}.pt", weights_only=False) for out in ("whole", "parts"))
        assert a["state_dict"].keys() == b["state_dict"].keys()
        assert all(torch.equal(value, b["state_dict"][key]) for key, value in a["state_dict"].items())
        assert all(torch.equal(q.scale, b["quantizers"][key].scale) for key, q in a["quantizers"].items())


def _two_ranks(rank, out, path, scales):
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(backend="gloo", init_method=f"file://{out}/init", rank=rank, world_size=2)
    try:
        model = _text(path).to(torch.bfloat16)
        quantizers = _quantize(model, scales, True, requant=True, expert_parallel_solve="true")
        torch.save({"state": model.state_dict(), "scales": {k: quantizers[k].scale for k in quantizers}}, f"{out}/{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_every_rank_fuses_the_experts_the_others_solved(paths, tied, tmp_path):
    torch.multiprocessing.spawn(_two_ranks, args=(str(tmp_path), paths["qwen3_5_moe"], tied["qwen3_5_moe"]), nprocs=2)
    first, second = (torch.load(tmp_path / f"{rank}.pt", weights_only=False) for rank in range(2))
    assert first["scales"].keys() == second["scales"].keys() and any(".experts." in key for key in first["scales"])
    for part in ("state", "scales"):
        assert all(torch.equal(value, second[part][key]) for key, value in first[part].items())


def test_small_gains_survive_the_rounding(source):  # noqa: F811
    """Qwen3.5 stores ``g - 1``: next to ``g = 0`` bfloat16 has steps of 1/256 only."""
    model = _text(source).to(torch.bfloat16)
    norm = model.model.layers[0].input_layernorm
    norm.weight.data[:4] = torch.tensor([-1.0, -0.99609375, -0.9921875, -0.9]).to(norm.weight)
    target = fuse_scales.FoldTarget(norm, (1, 1, norm.weight.numel()), True)
    asked = torch.rand(norm.weight.numel(), dtype=torch.float64) + 0.2
    scale = target.representable(asked)
    assert (scale > 0).all() and scale[0] == 1
    want = rms_norm_scale(norm) * scale.double()
    norm.weight.data = fuse_scales._scaled_norm(target, target.rows(scale), "input_layernorm")
    assert ((rms_norm_scale(norm) - want).abs() <= 1e-6 * want).all()
    with pytest.raises(AutoQuantConfigurationError, match="cannot hold"):
        norm.weight.data[:] = -0.99
        fuse_scales._scaled_norm(target, target.rows(asked), "input_layernorm")


def test_tied_scales_are_equal_where_heads_share_a_parameter(paths, tied):
    dense_scales, hybrid = (load_input_scales(tied[f]) for f in FAMILIES)
    shared = dense_scales[0]["self_attn.o_proj"].view(2, 4, 16)
    assert torch.equal(shared, shared[:, :1].expand_as(shared)) and not torch.equal(shared[0], shared[1])
    linear = hybrid[0]["linear_attn.out_proj"].view(4, 16)
    assert torch.equal(linear, linear[:1].expand_as(linear))
    assert len([name for name in hybrid[0] if ".experts." in name]) == EXPERTS


def test_scales_that_do_not_fit_are_refused_before_quantization(paths, tied, tmp_path):
    untied = str(tmp_path / "untied.safetensors")
    save_input_scales(compute_input_scales(_text(paths["qwen3"]), [_ids(s) for s in range(3)]), untied)
    assert (load_input_scales(untied)[0]["self_attn.o_proj"] != 1).any()
    model = _text(paths["qwen3"])
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises((NotImplementedError, AutoQuantConfigurationError), match="--tied"):
        _quantize(model, untied, True)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    for rotation in (_rotation(**ONLINE, fuse_input_scales=True), _rotation(fuse_input_scales=True)):
        with pytest.raises(AutoQuantConfigurationError, match="fuse_input_scales"):
            driver._rotation_scheme(ModelAnalyzer(model), RTNConfig(rotation=rotation))
    model.config.model_type = "llama"
    with pytest.raises(NotImplementedError, match="llama"):
        fuse_scales.require_support(ModelAnalyzer(model))


def test_a_lost_wrapper_is_an_error(paths, tied):
    model = _text(paths["qwen3"])
    driver._maybe_rotate(model, RTNConfig(rotation=_rotation(**ONLINE, input_scale_path=tied["qwen3"])), "cpu")
    mlp = model.model.layers[0].mlp
    mlp.down_proj = mlp.down_proj.module
    with pytest.raises(RuntimeError, match="lost its online Hadamard"):
        fuse_scales.fuse_model(model)


def test_the_option_enters_the_fingerprint_only_when_it_is_on(tied):
    plain = RTNConfig(rotation=_rotation(**ONLINE, input_scale_path=tied["qwen3"]))
    fused = RTNConfig(rotation=_rotation(**ONLINE, input_scale_path=tied["qwen3"], fuse_input_scales=True))
    assert "fuse_input_scales" not in driver._fingerprint_payload(plain)["rotation"]
    assert driver._config_fingerprint(plain) != driver._config_fingerprint(fused)
