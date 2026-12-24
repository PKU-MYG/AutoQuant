"""Whether a rotation may be used on a model, and what a checkpoint of a rotated run needs.

The rotation is on by default, so a model that it changes has to be noticed: by the run, on the model itself
(:mod:`auto_quant.algorithms.transforms.rotation.exactness`). The second part is about checkpoints whose weights work
only behind the online transforms stored next to them: whatever reads one uses these or refuses.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import logging
import shutil
import sys
import types

import pytest
import torch

from auto_quant import AutoQuant, CalibrationConfig
from auto_quant.algorithms.quantization.act import ActQuantWrapper
from auto_quant.algorithms.transforms.rotation import LocalRotation, RotationConfig, RotationTransform, exactness, input_scales
from auto_quant.algorithms.transforms.rotation.local import STATE_FILE
from auto_quant.algorithms.transforms.rotation.online_hadamard import SharedRows
from auto_quant.algorithms.transforms.rotation.record import QUANT_METHOD, marked_rotation
from auto_quant.algorithms.transforms.rotation.transform import StreamingRotation, wrap_online_hadamard_for_inference
from auto_quant.calibration import driver
from auto_quant.config import ExperimentConfig, QuantConfig, ReQuantHParams
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.modeling.disk_layerwise import NON_BLOCK_FILE
from auto_quant.modeling.resume_checkpoints import MANIFEST_NAME

CPU = torch.device("cpu")
IDS = torch.randint(2, 240, (5, 40), generator=torch.Generator().manual_seed(1))
UNROTATED = RotationConfig(enabled=False)
LOCAL = RotationConfig(scheme="local", local_windows=3)
ONLINE = RotationConfig(mode="online_hadamard")

_LINEAR = dict(
    head_dim=16, linear_num_key_heads=4, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
    linear_conv_kernel_dim=4, layer_types=["linear_attention", "linear_attention", "full_attention"],
)
_MOE = dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=64)
_FIELDS = {
    "llama_biases": dict(attention_bias=True, mlp_bias=True),
    "qwen3": dict(head_dim=16),
    "glm4": dict(head_dim=16),
    "arcee": dict(head_dim=16),
    "qwen3_5_text": _LINEAR,
    "qwen3_5_moe_text": {**_LINEAR, **_MOE},
    "qwen2_moe": dict(_MOE, decoder_sparse_step=1),
}


def _model(kind, *, tied=False, dtype=torch.float32, seed=0, packed=False, **fields):
    from transformers import AutoConfig, AutoModelForCausalLM

    from auto_quant.modeling.moe_unfuse import prepare_fused_moe_after_load

    config = AutoConfig.for_model(kind.removesuffix("_biases"), **{
        **dict(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=128, pad_token_id=0, bos_token_id=1, eos_token_id=1,
        ), **_FIELDS.get(kind, {}), "tie_word_embeddings": tied, **fields,
    })
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(config).to(dtype).eval()
    for name, tensor in model.named_parameters():
        if tensor.dim() > 1:
            tensor.data.normal_(0, (1.0 if "embed" in name else tensor.shape[-1]) ** -0.5)
        else:
            tensor.data.uniform_(0.5, 1.5) if "norm" in name else tensor.data.normal_(0, 0.1)
    if not packed:
        prepare_fused_moe_after_load(model, False)
    return model


@torch.no_grad()
def _logits(model):
    return torch.cat([model(IDS[i : i + 1]).logits.float() for i in range(len(IDS))])


def _change(model, reference):
    return float((_logits(model) - reference).norm() / reference.norm())


def _state(model):
    return {name: tensor.clone() for name, tensor in model.state_dict().items()}


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[name], b[name]) for name in a)


@pytest.fixture
def messages(caplog):
    logger = logging.getLogger("auto_quant")
    logger.addHandler(caplog.handler)
    yield caplog
    logger.removeHandler(caplog.handler)


# -- the check -----------------------------------------------------------------------


@pytest.mark.parametrize("tied", (False, True))
@pytest.mark.parametrize("kind", ("llama", "llama_biases", "qwen2", "qwen3", "qwen3_5_text", "qwen3_5_moe_text"))
def test_a_rotation_that_cancels_is_used(kind, tied):
    model = _model(kind, tied=tied)
    want, before = _logits(model), _state(model)
    rotated = RotationTransform(RotationConfig(online_compensation=True)).apply(copy.deepcopy(model), device="cpu")
    assert _change(rotated, want) < 1e-5
    after = {name.replace(".module.", "."): tensor for name, tensor in _state(rotated).items()}
    assert any(not torch.equal(after[name], tensor) for name, tensor in before.items() if ".down_proj." in name)
    assert exactness.find_problem(model, ModelAnalyzer(model), LOCAL, "local", CPU) is None
    assert _same(_state(model), before)


@pytest.mark.parametrize("kind", ("llama", "llama_biases", "qwen2", "qwen3", "qwen3_5_text", "qwen3_5_moe_text"))
def test_the_online_hadamard_of_every_input_is_checked_too(kind, monkeypatch):
    model = _model(kind)
    want, before = _logits(model), _state(model)
    check = lambda: driver._exact_rotation_scheme("global", model, ModelAnalyzer(model), _config(ONLINE), CPU, None)  # noqa: E731
    assert check() == "global"
    transformed = RotationTransform(ONLINE).apply(copy.deepcopy(model), device="cpu")
    assert _change(transformed, want) < 1e-5
    if "moe" in kind:  # without scales one launch serves all experts
        experts = transformed.model.layers[0].mlp.experts
        assert SharedRows([expert.down_proj for expert in experts]).operation is not None

    def forgets_one(analyzer, block, sites=input_scales.online_hadamard_sites):
        found = sites(analyzer, block)
        found[0].readers.popitem()
        return found

    monkeypatch.setattr(input_scales, "online_hadamard_sites", forgets_one)
    with pytest.raises(NotImplementedError, match="online Hadamard transform of the quantized inputs is not exact .* block 0 changes"):
        check()  # never the default, so the run does not go on without it
    with pytest.raises(NotImplementedError, match="is not exact for this model: block 0 changes"):
        RotationTransform(ONLINE).apply(model, device="cpu")
    assert _same(_state(model), before)


@pytest.mark.parametrize(
    "kind, reason",
    [("stablelm", "last norm"), ("nemotron", "last norm"), ("olmo", "last norm"), ("glm4", "block 0 changes"),
     ("qwen2_moe", "packed tensors")],
)
def test_a_rotation_that_changes_the_model_is_refused(kind, reason):
    model = _model(kind)
    want, before = _logits(model), _state(model)
    with pytest.raises(NotImplementedError, match=reason):
        RotationTransform(RotationConfig()).apply(model, device="cpu")
    assert _same(_state(model), before)
    if kind != "olmo":  # whose norm has no weight to merge
        assert _change(RotationTransform(RotationConfig()).apply(model, device="cpu", checked=True), want) > 0.01


@pytest.mark.parametrize("kind, sites, guilty", [
    ("nemotron", "auto", "down_input"), ("arcee", "auto", "down_input"), ("qwen2_moe", "branch_input,branch_output", "branch_output"),
])
def test_a_transform_that_does_not_cancel_is_named(kind, sites, guilty):
    model = _model(kind)
    config = RotationConfig(scheme="local", local_sites=sites)
    problem = exactness.find_problem(model, ModelAnalyzer(model), config, "local", CPU)
    assert problem.endswith(f"because of the site {guilty}")
    with pytest.raises(NotImplementedError, match=guilty):
        AutoQuant(model, QuantConfig(rotation=config), calib_data=list(IDS), device="cpu").quantize()


@pytest.mark.parametrize("tied", (False, True))
@pytest.mark.parametrize("kind", ("llama_biases", "qwen2", "qwen3"))
def test_spinquant_cancels(kind, tied):
    """Its R2 turns the bias of the values, too, and its R1 needs an embedding and a head of their own."""
    model = _model(kind, tied=tied)
    want = _logits(model)
    for options in ({}, dict(spinquant_r3=True, spinquant_r4=True), dict(spinquant_online_r1=True), dict(tie_gating=False)):
        rotated = copy.deepcopy(model)
        RotationTransform(RotationConfig(mode="spinquant", **options)).apply(rotated, device="cpu")
        assert _change(rotated, want) < 1e-5, options
        untied = rotated.lm_head.weight is not rotated.model.embed_tokens.weight
        assert untied == (not tied or "tie_gating" in options)
    if tied:
        with pytest.raises(AutoQuantConfigurationError, match="--no-tie-gating"):
            RotationTransform(RotationConfig(mode="spinquant", spinquant_trainable=True)).apply(model, device="cpu")


@pytest.mark.parametrize("kind", ("stablelm", "glm4", "olmo", "qwen2_moe"))
@pytest.mark.parametrize("padding", (0, 200))
def test_spinquant_is_refused_where_it_changes_the_model(kind, padding):
    model = _model(kind, pad_token_id=padding)
    before = _state(model)
    with pytest.raises(NotImplementedError, match="not exact for this model"):
        RotationTransform(RotationConfig(mode="spinquant")).apply(model, device="cpu")
    assert _same(_state(model), before)
    config = _config(RotationConfig(mode="spinquant"))
    with pytest.raises(NotImplementedError, match="not exact for this model"):
        AutoQuant(model, config, CalibrationConfig(nsamples=5, seqlen=40), calib_data=list(IDS), device="cpu").quantize()


def _rtn(rotation, kind="llama", group_size=16, **fields):
    model = _model(kind, **fields)
    driver.run_rtn(model, _config(rotation, group_size=group_size), list(IDS.split(2)), device="cpu", seqlen=IDS.shape[1])
    return _state(model)


@pytest.mark.parametrize("reason, forward", [
    ("ZeroDivisionError", lambda *a, **k: 1 / 0), ("values that are not finite", lambda block, x, *a, **k: x * float("nan")),
])
def test_a_model_that_cannot_be_checked_is_rotated_only_on_request(reason, forward, monkeypatch, messages):
    plain, rotated = _rtn(UNROTATED), _rtn(RotationConfig(required=True))
    monkeypatch.setattr(exactness, "run_block", forward)
    assert _same(plain, _rtn(RotationConfig()))
    assert "WITHOUT the rotation that is on by default" in messages.text and "could not be checked" in messages.text
    assert reason in messages.text and "Rotating although" not in messages.text
    assert _same(rotated, _rtn(RotationConfig(required=True))) and not _same(plain, rotated)
    assert "Rotating although it could not be checked" in messages.text


def test_a_size_without_a_hadamard_matrix_is_not_rotated(messages):
    size = dict(kind="qwen3", hidden_size=22, group_size=-1)
    assert _same(_rtn(UNROTATED, **size), _rtn(RotationConfig(), **size))
    assert "WITHOUT the rotation" in messages.text and "Hadamard for size 22" in messages.text
    with pytest.raises(NotImplementedError, match="Hadamard for size 22"):
        _rtn(RotationConfig(required=True), **size)


@pytest.mark.parametrize("switches", (
    dict(rotate_embeddings=False), dict(rotate_head=False), dict(rotate_mlp=False, online_compensation=True),
))
def test_switches_that_leave_half_a_rotation_are_refused(switches):
    name = next(iter(switches))
    with pytest.raises(NotImplementedError, match=f"rotation.{name}=false"):
        RotationTransform(RotationConfig(**switches)).apply(_model("llama"), device="cpu")
    if "online_compensation" not in switches:  # nothing reads them where the stream is not rotated
        model = _model("llama", tied=True)
        want = _logits(model)
        assert _change(RotationTransform(RotationConfig(**switches)).apply(model, device="cpu"), want) < 1e-5


@pytest.mark.parametrize("requant, setting", (
    (dict(qk=dict(mode="alternating")), "qk.mode=alternating"), (dict(dir_comp="gate_up"), "dir_comp=gate_up"),
))
def test_solvers_that_do_not_know_the_local_transforms_are_refused(requant, setting):
    config = _config(LOCAL, requant=requant, algorithm="gptq" if "qk" in requant else "rtn")
    run = driver.run_gptq_family if "qk" in requant else driver.run_rtn
    model = _model("qwen3")
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(AutoQuantConfigurationError, match=setting):
        run(model, config, list(IDS.split(2)), device="cpu", seqlen=IDS.shape[1])
    assert all(torch.equal(tensor, before[name]) for name, tensor in model.state_dict().items())
    config.rotation = dataclasses.replace(LOCAL, local_center=False)
    if "dir_comp" in requant:  # its MLP has no offsets then
        run(model, config, list(IDS.split(2)), device="cpu", seqlen=IDS.shape[1])


@pytest.mark.parametrize("mode", ("global", "local", "spinquant"))
def test_the_check_draws_nothing_from_the_generator_of_the_run(mode):
    model = _model("llama")
    before = torch.random.get_rng_state()
    if mode == "spinquant":
        assert exactness.spinquant_problem(model, ModelAnalyzer(model), RotationConfig(mode="spinquant")) is None
    else:
        assert exactness.find_problem(model, ModelAnalyzer(model), RotationConfig(), mode, CPU) is None
    assert torch.equal(before, torch.random.get_rng_state())


def _disk_run(source, out, config, *, run=driver.run_rtn, resume=False, dtype=torch.bfloat16):
    from auto_quant.modeling.disk_layerwise import (
        DiskLayerwiseContext, assemble_hf_checkpoint, build_meta_model, hydrate_non_block_modules_,
    )
    from auto_quant.modeling.fused_moe.replace_modules import apply_replacements

    model = apply_replacements(build_meta_model(source, dtype=dtype))
    context = DiskLayerwiseContext(source, model, save_dir=out / "layers", resume=resume, dtype=dtype)
    hydrate_non_block_modules_(model, context.loader, dtype=dtype)
    try:
        run(model, config, list(IDS.split(2)), device="cpu", seqlen=IDS.shape[1], disk_ctx=context)
    finally:
        context.close()
    assemble_hf_checkpoint(source, out / "layers", out)
    ExperimentConfig(quant=config).save(str(out / "config.yaml"))
    return out


def _config(rotation=None, **fields):
    if (requant := fields.pop("requant", None)) is not None:
        fields.update(use_requant=True, requant=ReQuantHParams(**{"num_sweeps": 2, "num_candidates": 2, **requant}))
    if rotation is not None:
        fields["rotation"] = copy.deepcopy(rotation)
    return QuantConfig(**{"bits": 8, "sym": True, "group_size": 16, **fields})


def _tensors(directory):
    from safetensors.torch import load_file

    return {name: tensor for path in sorted(directory.glob("*.safetensors")) if path.name != STATE_FILE
            for name, tensor in load_file(path).items()}


@pytest.mark.parametrize("disk", (False, True))
@pytest.mark.parametrize("kind", ("stablelm", "glm4"))
def test_the_default_rotation_is_left_out_where_it_changes_the_model(kind, disk, tmp_path, messages):
    """It is on without having been asked for: such a run warns and does what --no-rotate does. Asked for, it stops."""
    model = _model(kind, dtype=torch.bfloat16)
    model.save_pretrained(tmp_path / "source")

    def run(name, rotation):
        config = _config(rotation)
        if disk:
            return _tensors(_disk_run(tmp_path / "source", tmp_path / name, config)), config
        each = copy.deepcopy(model)
        driver.run_rtn(each, config, list(IDS.split(2)), device="cpu", seqlen=IDS.shape[1])
        return _state(each), config

    plain, _ = run("plain", UNROTATED)
    assert "WITHOUT" not in messages.text
    default, config = run("default", RotationConfig(required=False))
    assert _same(plain, default) and not config.rotation.enabled
    assert "WITHOUT the rotation that is on by default" in messages.text and "--no-rotate" in messages.text
    with pytest.raises(NotImplementedError, match="not exact for this model"):
        run("asked", RotationConfig(required=True))


@pytest.mark.parametrize("scheme", ("global", "local"))
def test_the_check_leaves_the_run_as_it_is(scheme, tmp_path, monkeypatch):
    """The weights of a float32 checkpoint are its mapped files, which the check rotates in place in a mapping of its own."""
    _model("llama_biases").save_pretrained(tmp_path / "source")
    config = _config(RotationConfig(scheme=scheme, local_windows=3))
    checked = _tensors(_disk_run(tmp_path / "source", tmp_path / "checked", config, dtype=torch.float32))
    monkeypatch.setattr(exactness, "find_problem", lambda *a, **k: None)
    assert _same(checked, _tensors(_disk_run(tmp_path / "source", tmp_path / "unchecked", config, dtype=torch.float32)))


def test_a_configuration_is_used_for_several_models(messages):
    """The rotation one model does without stays on for the next, and the run says what it did."""
    config = _config(RotationConfig(required=False))
    for kind, rotated in (("stablelm", False), ("llama", True)):
        run = AutoQuant(_model(kind), config, CalibrationConfig(nsamples=5, seqlen=40), calib_data=list(IDS), device="cpu")
        run.quantize()
        assert run.quant_config.rotation.enabled is rotated and config.rotation.enabled


# -- transforms measured on the model --------------------------------------------------


def test_activations_that_are_not_finite_stop_the_fit():
    model = _model("llama")
    model.model.layers[1].mlp.up_proj.weight.data[0, 0] = float("inf")
    with pytest.raises(RuntimeError, match="not finite"):
        AutoQuant(model, _config(LOCAL), CalibrationConfig(nsamples=5, seqlen=40), calib_data=list(IDS), device="cpu").quantize()


# -- checkpoints -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    path = tmp_path_factory.mktemp("rotated") / "source"
    _model("qwen3", dtype=torch.bfloat16).save_pretrained(path)
    return path


@pytest.fixture(scope="module")
def finished(source, tmp_path_factory):
    return _disk_run(source, tmp_path_factory.mktemp("rotated") / "local", _config(LOCAL))


@pytest.fixture
def checkpoint(finished, tmp_path):
    return shutil.copytree(finished, tmp_path / "checkpoint")


def _loaded(path):
    from eval.model_loader import load_eval_model

    return load_eval_model(path)[0]


def _divergence(logits, reference):
    p, q = reference.log_softmax(-1), logits.log_softmax(-1)
    return float((p.exp() * (p - q)).sum(-1).mean())


def test_a_checkpoint_says_that_it_needs_its_transforms(source, checkpoint, caplog):
    import transformers

    reference = _logits(_loaded(source))
    assert _divergence(_logits(_loaded(checkpoint)), reference) < 0.01
    marker = json.loads((checkpoint / "config.json").read_text())["quantization_config"]
    rotation = LocalRotation.load(ModelAnalyzer(_loaded(source)), checkpoint)
    assert marker == {"quant_method": QUANT_METHOD, "rotation": rotation.describe()} and marked_rotation(source) is None
    # Without them it is another model, and transformers says that something is missing.
    logger = logging.getLogger("transformers")
    logger.addHandler(caplog.handler)
    try:
        bare = transformers.AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16).eval()
    finally:
        logger.removeHandler(caplog.handler)
    assert _divergence(_logits(bare), reference) > 0.5 and QUANT_METHOD in caplog.text


@pytest.mark.parametrize("without", ((STATE_FILE,), (STATE_FILE, "config.yaml", "quant_config.json")))
def test_a_checkpoint_without_its_transforms_is_not_evaluated(checkpoint, without, monkeypatch):
    from eval.qa_vllm import check_vllm_qa_support
    from eval.speed import SpeedConfig, check_speed_support, effective_checkpoint_config

    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))

    def engines_refuse():
        with pytest.raises(ValueError, match="wrappers"):
            check_speed_support(checkpoint, SpeedConfig(backend="vllm"))
        with pytest.raises(ValueError, match="does not apply"):
            check_vllm_qa_support(checkpoint, effective_checkpoint_config(checkpoint))

    engines_refuse()
    for name in without:
        (checkpoint / name).unlink(missing_ok=True)
    engines_refuse()
    with pytest.raises(FileNotFoundError, match=STATE_FILE):
        _loaded(checkpoint)


def test_transforms_of_another_run_do_not_fit(source, checkpoint, tmp_path):
    other = _disk_run(source, tmp_path / "other", _config(RotationConfig(scheme="local", local_windows=3, seed=1)))
    shutil.copy(other / STATE_FILE, checkpoint / STATE_FILE)
    with pytest.raises(RuntimeError, match="digest|belong"):
        _loaded(checkpoint)


def test_transforms_measured_on_another_model_are_refused(finished, tmp_path):
    _model("qwen3", dtype=torch.bfloat16, seed=1).save_pretrained(tmp_path / "source")
    config = _config(RotationConfig(scheme="local", local_windows=3, local_state_path=str(finished / STATE_FILE)))
    with pytest.raises(AutoQuantConfigurationError, match="other weights|another model"):
        _disk_run(tmp_path / "source", tmp_path / "out", config)
    assert not list((tmp_path / "out" / "layers").glob("layer_*"))


def test_a_quantized_checkpoint_is_no_original_model(checkpoint, tmp_path):
    with pytest.raises(AutoQuantConfigurationError, match="Start from the original checkpoint"):
        _disk_run(checkpoint, tmp_path / "again", _config(UNROTATED))


def test_packed_weights_keep_their_transforms(source, checkpoint, tmp_path):
    from auto_quant.export.int4_runtime import apply_int4_dir_to_model, pack_model_from_layer_dir
    from eval.checkpoint import load_eval_checkpoint_config
    from eval.model_loader import restore_inference_wrappers
    from transformers import AutoModelForCausalLM

    four = _disk_run(source, tmp_path / "four", _config(LOCAL, bits=4))
    pack_model_from_layer_dir(four, tmp_path / "int4")
    manifest = json.loads((tmp_path / "int4" / "int4_manifest.json").read_text())
    assert manifest["rotation"]["digest"] == marked_rotation(four)["digest"]
    assert (tmp_path / "int4" / STATE_FILE).read_bytes() == (four / STATE_FILE).read_bytes()
    model = AutoModelForCausalLM.from_pretrained(four, dtype=torch.bfloat16).eval()
    for parameter in (p for name, p in model.named_parameters() if name.endswith("proj.weight")):
        parameter.data.zero_()
    assert apply_int4_dir_to_model(model, tmp_path / "int4", dtype=torch.bfloat16)
    restore_inference_wrappers(model, load_eval_checkpoint_config(four), four)
    assert torch.equal(_logits(model), _logits(_loaded(four)))


def test_packed_weights_of_an_earlier_run_are_not_used(source, tmp_path, monkeypatch, capsys):
    """A new run in the same directory replaces the layers and the checkpoint, not what was packed before."""
    from auto_quant.export.int4_runtime import pack_model_from_layer_dir, stale_int4_problem
    from scripts import eval_int4_model

    out = _disk_run(source, tmp_path / "out", _config(UNROTATED, bits=4))
    pack_model_from_layer_dir(out, out / "int4")
    assert stale_int4_problem(out / "int4", out) is None
    _disk_run(source, out, _config(LOCAL, bits=4))
    assert "not packed from the present files" in stale_int4_problem(out / "int4", out)
    monkeypatch.setattr(sys, "argv", ["eval_int4_model.py", "--model-dir", str(out)])
    with pytest.raises(SystemExit):
        eval_int4_model.main()
    assert "Pass --pack to pack them again" in capsys.readouterr().err
    shutil.rmtree(out / "layers")
    assert "rotated differently" in stale_int4_problem(out / "int4", out)
    (out / "int4" / "int4_manifest.json").unlink()
    assert "manifest cannot be read" in stale_int4_problem(out / "int4", out)


def test_the_query_key_refinement_needs_the_original_coordinates(source, checkpoint, tmp_path):
    from auto_quant.calibration.qk_refinement import QKRefineSettings, refine_checkpoint

    with pytest.raises(ValueError, match="rotat"):
        refine_checkpoint(str(source), str(checkpoint), str(tmp_path / "refined"), QKRefineSettings(nsamples=2, seqlen=16), "cpu")


@pytest.mark.parametrize("other", (UNROTATED, RotationConfig()), ids=("unrotated", "global"))
def test_a_run_does_not_inherit_the_transforms_of_an_earlier_one(source, tmp_path, other, messages):
    """The same directory again, for a run that starts from the first block."""
    reference = _logits(_loaded(source))
    for rotation in (LOCAL, other, LOCAL, RotationConfig(), UNROTATED):
        out = _disk_run(source, tmp_path / "out", _config(rotation))
        assert _divergence(_logits(_loaded(out)), reference) < 0.01
        local, turned = rotation is LOCAL, rotation.enabled and rotation is not LOCAL
        assert (out / STATE_FILE).exists() == (out / "layers" / STATE_FILE).exists() == local
        assert (out / "layers" / NON_BLOCK_FILE).exists() == turned and (marked_rotation(out) is not None) == local
    assert "belongs to a run with another rotation" in messages.text


def _stop_after(index, persist):
    def stopping(session, block):
        persist(session, block)
        if block.index == index:
            raise KeyboardInterrupt

    return stopping


@pytest.mark.parametrize("asked", (LOCAL, RotationConfig()), ids=("local", "global"))
def test_a_refused_run_leaves_no_transforms_behind(source, tmp_path, asked, monkeypatch):
    """An unrotated run is interrupted, continued with the rotation by mistake, refused, and continued as it began."""
    whole, persist = _tensors(_disk_run(source, tmp_path / "whole", _config(UNROTATED))), driver._persist_block
    monkeypatch.setattr(driver, "_persist_block", _stop_after(1, persist))
    with pytest.raises(KeyboardInterrupt):
        _disk_run(source, tmp_path / "parts", _config(UNROTATED))
    monkeypatch.setattr(driver, "_persist_block", persist)
    with pytest.raises(RuntimeError, match="different run") as refusal:
        _disk_run(source, tmp_path / "parts", _config(asked), resume=True)
    assert "--no-rotate" in str(refusal.value)
    assert not {STATE_FILE, NON_BLOCK_FILE} & {path.name for path in (tmp_path / "parts" / "layers").iterdir()}
    assert _same(whole, _tensors(_disk_run(source, tmp_path / "parts", _config(UNROTATED), resume=True)))


def test_a_run_with_the_old_value_bias_is_not_continued(tmp_path, monkeypatch):
    """Earlier releases rotated the values of Qwen2 without their bias."""
    _model("qwen2", dtype=torch.bfloat16).save_pretrained(tmp_path / "source")
    monkeypatch.setattr(driver, "_persist_block", _stop_after(1, driver._persist_block))
    with pytest.raises(KeyboardInterrupt):
        _disk_run(tmp_path / "source", tmp_path / "out", _config(RotationConfig()))
    path = tmp_path / "out" / MANIFEST_NAME
    manifest = json.loads(path.read_text())
    assert manifest["run_identity"].pop("rotated_value_bias") is True
    for version in (7, 8):
        manifest["run_identity"]["version"] = version
        path.write_text(json.dumps(manifest))
        with pytest.raises(RuntimeError, match="left out the bias of v_proj"):
            _disk_run(tmp_path / "source", tmp_path / "out", _config(RotationConfig()), resume=True)


def test_what_applies_to_a_run_is_part_of_its_identity(source):
    def fields(kind, config, rotation=None):
        return driver._computed_otherwise(ModelAnalyzer(_model(kind)), config, rotation)

    def rotated(kind, **sizes):
        analyzer, config = ModelAnalyzer(_model(kind, **sizes)), _config(RotationConfig())
        return driver._computed_otherwise(analyzer, config, StreamingRotation(analyzer, config.rotation))

    assert rotated("qwen2") == {"rotated_value_bias": True}
    # No rotation of the values: heads whose size is no power of two, or an output behind a gate for every coordinate.
    assert rotated("qwen2", hidden_size=48) == rotated("qwen3_5_text", attention_bias=True) == {}
    assert fields("qwen2", _config(UNROTATED)) == rotated("llama") == {}
    assert fields("llama", _config(UNROTATED, a_bits=4, requant={})) == {}
    saved = {"version": 8}
    for name, value in (("online_rotation", {"digest": "a"}), ("rotated_value_bias", True), ("unquantized_inputs", "control")):
        problem = driver._computed_otherwise_resume_problem
        assert "Start from an empty checkpoint directory" in problem(saved, {**saved, name: value})
        assert problem({**saved, name: value}, {**saved, name: value}) is None and problem(saved, saved) is None


@pytest.mark.parametrize("sites", ("auto", "branch_input,attention_output,down_input,branch_output"))
def test_an_exported_model_can_be_wrapped_again(source, tmp_path, sites):
    """What --eval-ppl does with the model it holds; every export also cleans up after the one before."""
    from transformers import AutoModelForCausalLM

    reference = _logits(_loaded(source))
    online = RotationConfig(online_compensation=True)
    for rotation in (RotationConfig(scheme="local", local_windows=3, local_sites=sites), RotationConfig(), online, UNROTATED):
        model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16).eval()
        run = AutoQuant(model, _config(rotation), CalibrationConfig(nsamples=5, seqlen=40), calib_data=list(IDS), device="cpu")
        run.quantize()
        want = _logits(model)
        run.export(str(tmp_path))
        if LocalRotation.needed_by(tmp_path):
            assert LocalRotation.of_checkpoint(ModelAnalyzer(model), tmp_path).wrap_model()
        elif rotation is online:
            assert wrap_online_hadamard_for_inference(model) == 3
        assert torch.equal(_logits(model), want) and _divergence(want, reference) < 0.01
        assert torch.equal(_logits(_loaded(tmp_path)), want)
        recorded = json.loads((tmp_path / "quant_config.json").read_text())
        assert recorded["a_groupsize"] == -1 and recorded["rotation"]["enabled"] is rotation.enabled
        assert not (tmp_path / "config.yaml").exists()


def test_loading_splits_experts_that_were_rotated_as_one(tmp_path):
    """Packed experts keep their coordinates. They are linears after loading, but no transform belongs to them."""
    model = _model("qwen3_5_moe_text", dtype=torch.bfloat16, packed=True)
    run = AutoQuant(model, _config(LOCAL), CalibrationConfig(nsamples=5, seqlen=40), calib_data=list(IDS), device="cpu")
    run.quantize()
    want = _logits(model)
    run.export(str(tmp_path / "packed"))
    assert _divergence(_logits(_loaded(tmp_path / "packed")), want) < 0.01  # 2.8 with transforms before the experts
    names = LocalRotation.load(ModelAnalyzer(model), tmp_path / "packed").rewritten
    assert "mlp.shared_expert.up_proj" in names and not any(".experts." in name for name in names)

    split = _model("qwen3_5_moe_text", dtype=torch.bfloat16)
    LocalRotation.random(ModelAnalyzer(split)).apply_model().save(tmp_path / "split")
    with pytest.raises(RuntimeError, match=r"mlp\.experts\.\*\.down_proj.*split its experts first"):
        LocalRotation.load(ModelAnalyzer(_model("qwen3_5_moe_text", packed=True)), tmp_path / "split").wrap_model()


# -- the command line ----------------------------------------------------------------------


@pytest.fixture
def command_line(tmp_path, monkeypatch):
    from test_qwen35_mtp_rotation import _write_tokenizer

    from scripts import run_quantization

    def run(kind, out, *options):
        source = tmp_path / kind
        if not source.exists():
            _model(kind, dtype=torch.bfloat16).save_pretrained(source)
            _write_tokenizer(source)
            torch.save(list(IDS), tmp_path / "tokens.pt")
        command = [
            "run_quantization.py", "--pretrained-model", source, "--quantized-model-dir", out, "--algorithm", "rtn", "--bits", 8,
            "--group-size", 16, "--n-samples", len(IDS), "--seq-len", IDS.shape[1], "--tokens-cache", tmp_path / "tokens.pt",
            "--device", "cpu", *options,
        ]
        monkeypatch.setattr(sys, "argv", [str(part) for part in command])
        run_quantization.main()

    return run_quantization, run


@pytest.mark.parametrize("streamed", ((), ("--disk-layerwise",)), ids=("memory", "disk"))
def test_the_configuration_beside_a_checkpoint_is_the_one_of_its_weights(streamed, command_line, tmp_path, monkeypatch):
    """It says how the weights have to be loaded, whatever happened to runs that came later or to the evaluation."""
    cli, run = command_line
    out = tmp_path / "out"

    def rotation():
        return ExperimentConfig.load(str(out / "config.yaml")).quant.rotation

    run("qwen3", out, *streamed, "--online-compensation")
    want = _logits(_loaded(out))
    assert rotation().enabled and _divergence(want, _logits(_loaded(tmp_path / "qwen3"))) < 0.01
    with monkeypatch.context() as broken, pytest.raises(ZeroDivisionError):
        broken.setattr(AutoQuant, "quantize", lambda self: 1 / 0)
        run("qwen3", out, *streamed, "--no-rotate")
    assert rotation().enabled and torch.equal(_logits(_loaded(out)), want)

    # The default rotation left out, an evaluation that fails, and a copy of the configuration elsewhere.
    monkeypatch.setattr(cli, "eval_wikitext2_ppl", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        run("stablelm", out, *streamed, "--online-compensation", "--eval-ppl", "--save-config", tmp_path / "copy.yaml")
    assert not rotation().enabled and (out / "config.yaml").read_bytes() == (tmp_path / "copy.yaml").read_bytes()
    want = _logits(_loaded(out))
    assert _divergence(want, _logits(_loaded(tmp_path / "stablelm"))) < 0.01
    # Without it, or with a wrong one, the record of the export counts.
    assert json.loads((out / "quant_config.json").read_text())["rotation"] == {"enabled": False}
    (out / "config.yaml").write_text("quant:\n  rotation:\n    enabled: true\n    online_compensation: true\n")
    assert torch.equal(_logits(_loaded(out)), want)


@pytest.mark.parametrize("rotation", (UNROTATED, RotationConfig()), ids=("unrotated", "rotated"))
def test_routed_experts_are_evaluated_with_quantized_activations(tmp_path, rotation):
    model = _model("qwen3_5_moe_text", dtype=torch.bfloat16)
    model.save_pretrained(tmp_path / "source")
    out = _disk_run(tmp_path / "source", tmp_path / "out", _config(rotation, a_bits=4))
    wrapped = [name for name, module in _loaded(out).named_modules() if isinstance(module, ActQuantWrapper)]
    assert sum(".experts." in name for name in wrapped) == 3 * 4 * 3 and sum(".shared_expert." in name for name in wrapped) == 9
