"""What stands next to a text model and reads or writes its residual stream: vision towers and MTP heads.

A rotation of the stream has to reach them, too. The models are tiny and have the layout of the releases: Qwen3.5-MoE
with stacked routed experts, 3 linear : 1 gated full attention, a vision tower and an MTP layer with separate experts.
Everything runs on the CPU without a download.
"""
from __future__ import annotations

import copy
import inspect
import logging
import shutil
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from test_qwen35_mtp_rotation import (
    HIDDEN, LAYER_TYPES, REL_TOL, VOCAB, _composite_config, _ids, _load, _main_and_mtp, _rel, _rotation, _source_tensors,
    _write_tokenizer,
)

from auto_quant import QuantConfig
from auto_quant.algorithms.transforms.rotation import RotationConfig, RotationTransform
from auto_quant.algorithms.transforms.rotation.transform import towers
from auto_quant.calibration import driver
from auto_quant.export import export_model
from auto_quant.modeling.disk_layerwise import (
    NON_BLOCK_FILE, DiskLayerwiseContext, assemble_hf_checkpoint, build_meta_model, hydrate_non_block_modules_,
)
from auto_quant.modeling.fused_moe.replace_modules import apply_replacements
from auto_quant.modeling.moe_unfuse import prepare_fused_moe_after_load

CPU = torch.device("cpu")
#: The rotation without its online transforms: the exported weights alone are the model.
OFFLINE = dict(online_compensation=False, cross_head_hadamard=False)
EXPERTS = 4
IMAGE, VIDEO, START, END = VOCAB - 1, VOCAB - 2, VOCAB - 3, VOCAB - 4
_TOKENS = dict(image_token_id=IMAGE, video_token_id=VIDEO, vision_start_token_id=START, vision_end_token_id=END)
_VISION = dict(
    depth=1, hidden_size=32, intermediate_size=64, num_heads=4, out_hidden_size=HIDDEN, patch_size=16, temporal_patch_size=2,
)
_TEXT = dict(
    hidden_size=HIDDEN, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    vocab_size=VOCAB, max_position_embeddings=128, pad_token_id=0, bos_token_id=1, eos_token_id=1, tie_word_embeddings=False,
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]},
)


def _config(kind):
    import transformers

    if kind == "qwen3_5":
        config = _composite_config()
        for name, value in _TOKENS.items():
            setattr(config, name, value)
        return config
    if kind == "qwen3_5_moe":
        text = _composite_config().text_config.to_dict()
        for name in ("model_type", "architectures", "transformers_version", "intermediate_size"):
            text.pop(name, None)
        text.update(
            num_experts=EXPERTS, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
            mtp_num_hidden_layers=1, tie_word_embeddings=False,
        )
        vision = dict(_VISION, num_position_embeddings=16)
        return transformers.Qwen3_5MoeConfig(text_config=text, vision_config=vision, tie_word_embeddings=False, **_TOKENS)
    if kind == "qwen2_5_vl":
        vision = dict(_VISION, fullatt_block_indexes=[0])
        return transformers.Qwen2_5_VLConfig(text_config=_TEXT, vision_config=vision, tie_word_embeddings=False, **_TOKENS)
    vision = dict(_VISION, depth=2, num_position_embeddings=16, deepstack_visual_indexes=[0, 1])
    text = dict(_TEXT, head_dim=16)
    return transformers.Qwen3VLConfig(text_config=text, vision_config=vision, tie_word_embeddings=False, **_TOKENS)


def _model(kind, dtype=torch.float64):
    """The multimodal class with random weights: no norm scale is one, no bias of the tower's last linear zero."""
    from transformers import AutoModelForImageTextToText

    torch.manual_seed(7)
    model = AutoModelForImageTextToText.from_config(_config(kind)).to(dtype).eval()
    low, high = (-0.6, 0.6) if kind.startswith("qwen3_5") else (0.5, 1.5)  # norms scale by 1 + w or by w
    with torch.no_grad():
        for name, tensor in model.named_parameters():
            if ".visual." not in name or ".linear_fc2." in name or ".mlp.2." in name:
                tensor.uniform_(low, high) if "norm" in name else tensor.normal_(0.0, 0.1)
    prepare_fused_moe_after_load(model, False)
    return model


@torch.no_grad()
def _image_logits(model):
    vision, ids = model.config.vision_config, _ids(11, batch=1, length=20)
    size = getattr(vision, "in_channels", 3) * vision.temporal_patch_size * vision.patch_size**2
    pixels = torch.randn(16, size, generator=torch.Generator().manual_seed(3)).to(model.lm_head.weight.dtype)
    ids[ids >= END] = 5
    ids[0, 4], ids[0, 5:9], ids[0, 9] = START, IMAGE, END
    inputs = dict(input_ids=ids, pixel_values=pixels, image_grid_thw=torch.tensor([[1, 4, 4]]))
    if "mm_token_type_ids" in inspect.signature(model.forward).parameters:
        inputs["mm_token_type_ids"] = (ids == IMAGE).int()
    return model(**inputs).logits.double()


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    """Released layout: the routed experts of the decoder are stacked, those of the MTP layer are not."""
    from transformers import AutoModelForImageTextToText

    found = {}
    for kind in ("qwen3_5", "qwen3_5_moe"):
        found[kind] = tmp_path_factory.mktemp(kind)
        torch.manual_seed(7)
        model = AutoModelForImageTextToText.from_config(_config(kind)).eval()
        with torch.no_grad():
            for name, tensor in model.named_parameters():
                if ".visual." not in name or ".merger.linear_fc2." in name:
                    tensor.uniform_(-0.6, 0.6) if "norm" in name else tensor.normal_(0.0, 0.1)
        model.save_pretrained(found[kind])
        _write_tokenizer(found[kind])
    return found


@pytest.fixture(params=("qwen3_5", "qwen3_5_moe"))
def source(request, sources):
    return sources[request.param]


def _text(path):
    model = _load(path).double()
    prepare_fused_moe_after_load(model, False)
    return model


def _multimodal(path):
    from transformers import AutoModelForImageTextToText

    model = _load(path, AutoModelForImageTextToText).double()
    prepare_fused_moe_after_load(model, False)
    return model


def _assert_same_text_and_mtp(model, source):
    want, got = (_main_and_mtp(each, _ids(1)) for each in (_text(source), model))
    assert _rel(got[0], want[0]) < REL_TOL and _rel(got[1], want[1]) < REL_TOL


def _streamed(source, save_dir=None, dtype=torch.float64):
    model = apply_replacements(build_meta_model(source, dtype=dtype))
    context = DiskLayerwiseContext(source, model, save_dir=save_dir, dtype=dtype)
    hydrate_non_block_modules_(model, context.loader, device="cpu", dtype=dtype)
    return model, context


# -- vision towers ---------------------------------------------------------------------


@pytest.mark.parametrize("kind", ("qwen3_5", "qwen3_5_moe", "qwen2_5_vl", "qwen3_vl"))
def test_rotation_keeps_what_images_say(kind):
    model = _model(kind)
    want, original = _image_logits(model), copy.deepcopy(model.model.visual)
    RotationTransform(RotationConfig()).apply(model, device="cpu")
    assert _rel(_image_logits(model), want) < REL_TOL
    model.model.visual = original  # what an export of the text model alone used to ship
    assert _rel(_image_logits(model), want) > 1e-2


def _llava():
    from transformers import CLIPVisionConfig, LlamaConfig, LlavaConfig, LlavaForConditionalGeneration

    text = {name: value for name, value in _TEXT.items() if name != "rope_parameters"}
    vision = CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, image_size=32, patch_size=16)
    torch.manual_seed(0)
    return LlavaForConditionalGeneration(LlavaConfig(text_config=LlamaConfig(**text), vision_config=vision, image_token_index=IMAGE)).eval()


def test_a_tower_that_is_not_known_leaves_the_stream_unrotated(caplog):
    model = _llava()
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    assert set(towers(before).values()) == {False}
    with pytest.raises(NotImplementedError, match="vision_tower writes into the residual stream, too"):
        RotationTransform(RotationConfig()).apply(model, device="cpu")
    assert all(torch.equal(tensor, before[name]) for name, tensor in model.state_dict().items())
    logger, runs = logging.getLogger("auto_quant"), []
    logger.addHandler(caplog.handler)
    try:
        for rotation in (RotationConfig(enabled=False), RotationConfig()):
            each = copy.deepcopy(model)
            driver.run_rtn(each, QuantConfig(bits=8, group_size=16, rotation=rotation), [_ids(0)], device="cpu", seqlen=10)
            runs.append(each.state_dict())
    finally:
        logger.removeHandler(caplog.handler)
    assert "WITHOUT the rotation that is on by default" in caplog.text
    assert all(torch.equal(tensor, runs[1][name]) for name, tensor in runs[0].items())


def test_spinquant_does_not_rotate_towers():
    with pytest.raises(NotImplementedError, match="not the vectors model.visual puts in their place"):
        RotationTransform(RotationConfig(mode="spinquant")).apply(_model("qwen3_vl"), device="cpu")


def test_the_disk_export_rotates_what_the_text_model_does_not_hold(source, tmp_path, caplog, monkeypatch):
    layers_dir = tmp_path / "run" / "layers"
    model, context = _streamed(source, save_dir=layers_dir)
    config = QuantConfig(rotation=_rotation(**OFFLINE))
    driver._setup_streaming_rotation(model, config, CPU, context)
    context.plan_resume(len(LAYER_TYPES), needs_activations=False)
    driver._store_settings(SimpleNamespace(model=model, disk_ctx=context, config=config))
    layers = model.model.layers
    for index in range(len(layers)):
        context.finalize_block(layers, index, context.load_block(layers, index, CPU), {})
    context.checkpoint_boundary(len(layers) - 1, final=True)
    context.close()
    out = tmp_path / "assembled"
    logger = logging.getLogger("auto_quant")
    monkeypatch.setattr(logger, "handlers", [*logger.handlers, caplog.handler])
    assemble_hf_checkpoint(source, layers_dir, out)
    assert "source" not in caplog.text  # nothing is left in the basis of the source
    saved, before = _source_tensors(out), _source_tensors(source)
    changed = {key for key in before if key.startswith("model.visual.") and not torch.equal(saved[key], before[key])}
    assert changed == {"model.visual.merger.linear_fc2.weight", "model.visual.merger.linear_fc2.bias"}
    assert all(_rel(saved[key], context.streaming_rotation.R1.T @ before[key]) < 1e-6 for key in changed)
    _assert_same_text_and_mtp(_text(out), source)
    assert _rel(_image_logits(_multimodal(out)), _image_logits(_multimodal(source))) < REL_TOL

    # A file from before the towers were rotated, and a draft layer that transformers never builds: both come from the
    # source, and the log says so.
    path = layers_dir / NON_BLOCK_FILE
    payload = torch.load(path, weights_only=False)
    assert payload.pop("vision") is True
    payload["state_dict"] = {key: tensor for key, tensor in payload["state_dict"].items() if key not in changed}
    torch.save(payload, path)
    drafting, name = tmp_path / "drafting", f"model.language_model.layers.{len(layers)}.eh_proj.weight"
    shutil.copytree(source, drafting)
    save_file({**load_file(source / "model.safetensors"), name: torch.ones(2)}, drafting / "model.safetensors", {"format": "pt"})
    assemble_hf_checkpoint(drafting, layers_dir, tmp_path / "old")
    assert "predates the rotation of vision towers" in caplog.text
    assert f"1 tensor(s) behind the last block (e.g. {name})" in caplog.text
    assert all(torch.equal(_source_tensors(tmp_path / "old")[key], before[key]) for key in changed)


def test_the_export_of_a_text_model_restores_a_rotated_tower(sources, tmp_path):
    """``AutoModelForCausalLM`` drops the tower of Qwen3.5; the export takes it from the source again."""
    source, config = sources["qwen3_5"], QuantConfig(rotation=_rotation(**OFFLINE))
    model = _text(source)
    driver._maybe_rotate(model, config, "cpu")
    export_model(model, str(tmp_path), "auto_quant", config)
    assert _rel(_image_logits(_multimodal(tmp_path)), _image_logits(_multimodal(source))) < REL_TOL
    _assert_same_text_and_mtp(_text(tmp_path), source)


def test_an_export_can_take_the_place_of_its_source(sources, tmp_path):
    """And again: by then the tower that is there has been rotated. Before, the export went without the tower."""
    source, config = shutil.copytree(sources["qwen3_5"], tmp_path / "source"), QuantConfig(rotation=_rotation(**OFFLINE))
    model = _text(source)
    driver._maybe_rotate(model, config, "cpu")
    export_model(model, str(tmp_path / "elsewhere"), "auto_quant", config)
    want = _source_tensors(tmp_path / "elsewhere")
    assert any(key.startswith("model.visual.") for key in want)
    for _ in range(3):
        export_model(model, str(source), "auto_quant", config)
        got = _source_tensors(source)
        assert got.keys() == want.keys() and all(torch.equal(got[key], tensor) for key, tensor in want.items())


# -- MTP heads of the MoE ----------------------------------------------------------------


def test_the_mtp_layer_has_the_released_layout(sources):
    from transformers import AutoModelForCausalLM

    path = sources["qwen3_5_moe"]
    keys = {key for key in _source_tensors(path) if key.startswith("mtp.")}
    assert {f"mtp.layers.0.mlp.experts.{e}.{p}_proj.weight" for e in range(EXPERTS) for p in ("gate", "up", "down")} <= keys
    assert {"mtp.layers.0.mlp.gate.weight", "mtp.layers.0.mlp.shared_expert_gate.weight", "mtp.fc.weight"} <= keys
    state = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).state_dict()
    assert keys == {key for key in state if key.startswith("mtp.")}
    assert all(torch.equal(state[key].double(), tensor) for key, tensor in _source_tensors(path).items() if key in keys)


@pytest.mark.parametrize("online", (False, True))
def test_rotation_keeps_main_and_mtp_logits(sources, online):
    source = sources["qwen3_5_moe"]
    model = _text(source)
    driver._maybe_rotate(model, SimpleNamespace(rotation=_rotation(**({} if online else OFFLINE))), "cpu")
    assert model.mtp.rotation_adapter is not None
    _assert_same_text_and_mtp(model, source)


def test_streaming_rotation_keeps_main_and_mtp_logits(source):
    model, context = _streamed(source)
    driver._setup_streaming_rotation(model, SimpleNamespace(rotation=_rotation()), CPU, context)
    for index in range(len(model.model.layers)):
        context.load_block(model.model.layers, index, CPU)
    _assert_same_text_and_mtp(model, source)


def test_the_export_keeps_the_mtp_logits(source, tmp_path):
    config = QuantConfig(rotation=_rotation(**OFFLINE))
    model = _text(source)
    driver._maybe_rotate(model, config, "cpu")
    export_model(model, str(tmp_path), "auto_quant", config)
    _assert_same_text_and_mtp(_text(tmp_path), source)
