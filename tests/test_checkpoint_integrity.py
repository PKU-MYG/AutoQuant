"""Whether a checkpoint is read as the model that was exported: by whichever path it was written, whatever was in its directory.

Most comparisons are exact. The same weights, transforms and quantizers in the same dtype give the same logits bit for
bit; a transform or a quantizer that is missing, is there twice or belongs to another run changes them, and nothing
else would tell.
"""
from __future__ import annotations

import copy
import functools
import itertools
import json
import shutil
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from auto_quant import AutoQuant, CalibrationConfig
from auto_quant.algorithms.quantization import key_cache
from auto_quant.algorithms.quantization.act import (
    ActQuantizer,
    ActQuantWrapper,
    disable_act_quant,
    wrap_actquant_for_inference,
)
from auto_quant.algorithms.transforms.rotation import RotationConfig, RotationTransform, unwrap_online_hadamard_for_export
from auto_quant.algorithms.transforms.rotation.local import STATE_FILE
from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear
from auto_quant.algorithms.transforms.rotation.record import checkpoint_rotation, checkpoint_settings
from auto_quant.algorithms.transforms.rotation.spinquant import restore_spinquant_hooks_for_inference
from auto_quant.algorithms.transforms.rotation.transform import StreamingRotation
from auto_quant.calibration import driver
from auto_quant.calibration.qk_refinement import load_checkpoint_tensors, require_unrotated, save_refined_checkpoint
from auto_quant.config import ExperimentConfig, QuantConfig, check_quant_config_supported
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.export import export_model
from auto_quant.kernels.quant_primitives import get_minq_maxq
from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.modeling.disk_layerwise import ShardedSafetensorsLoader, assemble_hf_checkpoint
from auto_quant.utils.checkpoint_files import weight_map
from eval.checkpoint import load_eval_checkpoint_config
from eval.model_loader import load_eval_model

from _dependency_models import relative_error
from test_quarot import OFFLINE, QUAROT, R4, SIZES, _json, _original, _outputs, exact_norms  # noqa: F401 - a fixture
from test_rotation_exactness import IDS, LOCAL, UNROTATED, _config, _divergence, _logits, _model, _same, _stop_after, _tensors
from test_rotation_exactness import command_line, messages  # noqa: F401 - fixtures

SPINQUANT = RotationConfig(mode="spinquant")
SPINQUANT_ONLINE = RotationConfig(mode="spinquant", spinquant_r3=True, spinquant_r4=True)
CALIBRATION = CalibrationConfig(nsamples=len(IDS), seqlen=IDS.shape[1])
#: What a checkpoint can need besides its weights: transforms of every kind, and quantizers with and without them.
RUNS = {
    "plain": dict(rotation=UNROTATED),
    "plain A4": dict(rotation=UNROTATED, a_bits=4, a_groupsize=16),
    "R1+R2": dict(rotation=OFFLINE),
    "R4": dict(rotation=R4),
    "QuaRot": dict(rotation=QUAROT),
    "QuaRot K4": dict(rotation=QUAROT, k_bits=4),
    "QuaRot A4 K4": dict(rotation=QUAROT, a_bits=4, k_bits=4),
    "K4 without R3": dict(rotation=RotationConfig(qk_hadamard=False), k_bits=4, k_asym=True),
    "local": dict(rotation=LOCAL),
    "SpinQuant": dict(rotation=SPINQUANT),
    "SpinQuant R3+R4 K4": dict(rotation=SPINQUANT_ONLINE, k_bits=4),
}


def _quantize(model, disk_ctx=None, config=None, **settings):
    config = config or _config(**{"bits": 4, **settings})
    run = AutoQuant(model, config, CALIBRATION, calib_data=list(IDS), device="cpu", disk_ctx=disk_ctx)
    run.quantize()
    return run


@pytest.fixture(scope="module")
def runs():
    """``{name: (the run, its logits)}``: no export changes them, so all tests share them."""
    done = {name: _quantize(_original("qwen3"), **settings) for name, settings in RUNS.items()}
    for run in done.values():
        wrap_actquant_for_inference(run.model, run.quant_config)
    return {name: (run, _logits(run.model)) for name, run in done.items()}


def _read(directory):
    return _logits(load_eval_model(directory, dtype=torch.float32)[0])


def _files(directory):
    return {path.name for path in directory.iterdir()}


def _content(directory):
    """What is in the files of ``directory``. safetensors writes its metadata in any order."""
    from safetensors import safe_open

    def read(path):
        if path.suffix != ".safetensors":
            return path.read_bytes()
        with safe_open(str(path), framework="pt") as handle:
            tensors = ((name, handle.get_tensor(name)) for name in handle.keys())
            return handle.metadata(), {name: (str(tensor.dtype), tensor.tolist()) for name, tensor in tensors}

    return {path.name: read(path) for path in directory.iterdir()}


def _online(model):
    return sum(isinstance(module, OnlineHadamardLinear) for module in model.modules())


# -- the exported model ----------------------------------------------------------------------------


@pytest.mark.parametrize("name", RUNS)
def test_an_export_does_not_change_the_model(name, runs, tmp_path):
    """It computes what it did, with the same modules, also behind an export that failed. So does its checkpoint."""
    run, want = runs[name]
    modules = [(path, id(module)) for path, module in run.model.named_modules()]
    with patch.object(type(run.model), "save_pretrained", side_effect=OSError("disk full")), pytest.raises(OSError, match="disk full"):
        run.export(str(tmp_path / "failed"))
    assert not _files(tmp_path / "failed")
    for out in ("one", "two"):
        run.export(str(tmp_path / out))
        assert [(path, id(module)) for path, module in run.model.named_modules()] == modules
        assert torch.equal(_logits(run.model), want) and torch.equal(_read(tmp_path / out), want)
    one, two = _tensors(tmp_path / "one"), _tensors(tmp_path / "two")
    assert _same(one, two) and not any(".module." in tensor for tensor in one)
    assert _files(tmp_path / "one") == _files(tmp_path / "two")


def test_a_model_without_its_wrappers_says_what_it_needs(tmp_path):
    """Taken off by hand, or never there: a rotated checkpoint that was loaded with transformers alone."""
    from transformers import AutoModelForCausalLM

    for name in ("QuaRot", "R4", "SpinQuant R3+R4 K4", "local"):
        run = _quantize(_original("qwen3"), **RUNS[name])
        want = _logits(run.model)
        run.export(str(tmp_path / name))
        bare = AutoModelForCausalLM.from_pretrained(tmp_path / name, dtype=torch.float32).eval()
        assert _divergence(_logits(bare), want) > 0.1
        config = QuantConfig(bits=4, group_size=16)
        if name == "local":  # whose transforms are not known
            with pytest.raises(AutoQuantConfigurationError, match="load_eval_model"):
                export_model(bare, str(tmp_path / "again"), "auto_quant", config)
            continue
        export_model(bare, str(tmp_path / "again"), "auto_quant", config)
        assert torch.equal(_read(tmp_path / "again"), want)
        if name == "QuaRot":
            assert unwrap_online_hadamard_for_export(run.model) == 6 and _divergence(_logits(run.model), want) > 0.1
            run.export(str(tmp_path / "again"))
            assert torch.equal(_read(tmp_path / "again"), want)


@pytest.mark.parametrize("name", ("plain", "R1+R2", "R4", "QuaRot", "SpinQuant R3+R4 K4"))
def test_the_record_is_that_of_the_model(name, runs, tmp_path, messages):  # noqa: F811
    """Not that of the configuration, which need not have been run."""
    run, want = runs[name]
    for rotation in (UNROTATED, QUAROT, OFFLINE):
        config = copy.deepcopy(run.quant_config)
        config.rotation = copy.deepcopy(rotation)
        export_model(run.model, str(tmp_path), "auto_quant", config)
        assert torch.equal(_read(tmp_path), want), rotation


# -- a directory that is used again ------------------------------------------------------------------


def _every_pair(names):
    """A walk through ``names`` that steps from every one to every other."""
    walk = [name for i in range(len(names)) for j in range(i + 1, len(names)) for name in (names[i], names[j])]
    return [*walk, names[0]]


def test_a_checkpoint_replaces_the_one_before(runs, tmp_path):
    """Every kind behind every other. Sidecars, marks and quantizers of the one before would be found by the loader."""
    walk = _every_pair(list(RUNS))
    assert set(zip(walk, walk[1:])) == set(itertools.permutations(RUNS, 2))
    alone, before = {}, None
    for name in walk:
        run, want = runs[name]
        run.export(str(tmp_path / "used"))
        assert torch.equal(_read(tmp_path / "used"), want), (before, name)
        if name not in alone:
            run.export(str(tmp_path / name))
            alone[name] = _content(tmp_path / name)
        assert _content(tmp_path / "used") == alone[name], (before, name)
        before = name


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    path = tmp_path_factory.mktemp("integrity") / "source"
    _original("qwen3", torch.bfloat16).save_pretrained(path)
    return path


def _memory(source, out, **settings):
    run = _quantize(load_eval_model(source)[0], **settings)
    run.export(str(out))
    return run


def _streamed(source, out, **settings):
    """A disk-layerwise run whose layers are assembled to ``out``, and nothing else."""
    from auto_quant.modeling.disk_layerwise import DiskLayerwiseContext, build_meta_model, hydrate_non_block_modules_

    resume = settings.pop("resume", False)
    model = build_meta_model(source, dtype=torch.bfloat16)
    context = DiskLayerwiseContext(source, model, save_dir=out / "layers", resume=resume, dtype=torch.bfloat16)
    hydrate_non_block_modules_(model, context.loader, dtype=torch.bfloat16)
    try:
        run = _quantize(model, context, **settings)
    finally:
        context.close()
    run.export(str(out))
    return run


def _in_shards(write, *args, **settings):
    """``write`` with the weights in many files."""
    import transformers

    save = transformers.PreTrainedModel.save_pretrained
    small = functools.partialmethod(save, max_shard_size="60KB")
    sharded = functools.partial(assemble_hf_checkpoint, max_shard_bytes=60_000)
    with patch.object(transformers.PreTrainedModel, "save_pretrained", small), \
            patch("auto_quant.modeling.disk_layerwise.assemble_hf_checkpoint", sharded):
        return write(*args, **settings)


@pytest.mark.parametrize("second", (_memory, _streamed))
@pytest.mark.parametrize("first", (_memory, _streamed))
def test_weights_of_the_checkpoint_before_are_not_read(first, second, source, tmp_path):
    """transformers takes a lone file for the weights, other readers an index or every file there is."""
    other, settings, out = dict(rotation=UNROTATED, bits=2), dict(rotation=QUAROT), tmp_path / "out"
    second(source, tmp_path / "alone", **settings)
    want = _logits(load_eval_model(tmp_path / "alone")[0])
    for one, two in ((False, True), (True, False), (True, True)):
        shutil.rmtree(out, ignore_errors=True)
        _in_shards(first, source, out, **other) if one else first(source, out, **other)
        assert ((out / "model.safetensors").is_file(), len(list(out.glob("model-*"))) > 1) == (not one, one)
        shutil.rmtree(out / "layers", ignore_errors=True)
        _in_shards(second, source, out, **settings) if two else second(source, out, **settings)
        assert torch.equal(_logits(load_eval_model(out)[0]), want), (one, two)
        files = weight_map(out)
        assert {path.name for path in out.glob("*.safetensors")} == set(files.values())
        loader = ShardedSafetensorsLoader(out)
        assert _same({name: loader.load(name) for name in files}, _tensors(tmp_path / "alone"))
        loader.close()


def test_a_failed_export_leaves_the_checkpoint_that_was_there(runs, tmp_path):
    (tmp_path / ".checkpoint.partial").mkdir()  # an export that was killed
    (tmp_path / ".checkpoint.partial" / "model.safetensors").write_bytes(b"half")
    runs["QuaRot"][0].export(str(tmp_path))
    before = _content(tmp_path)
    assert ".checkpoint.partial" not in before
    with patch("auto_quant.algorithms.transforms.rotation.record.write_settings", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            runs["local"][0].export(str(tmp_path))
    assert _content(tmp_path) == before


def test_descriptions_of_another_run_are_set_aside(runs, tmp_path, messages):  # noqa: F811
    """The command line writes them, so an export from Python meets those of an earlier run. What is no such file stays."""
    for name in ("notes.txt", "tokenizer.json"):
        (tmp_path / name).write_text("kept")
    shard = tmp_path / "vision.safetensors"  # not the name of a file with the weights of a checkpoint
    shard.write_bytes(b"kept")
    plain, rotated = runs["plain A4"][0], runs["QuaRot A4 K4"][0]
    settings = {"config.yaml": "config.earlier.yaml", "run_summary.json": "run_summary.earlier.json"}
    for file, earlier in settings.items():
        def describe(run):
            if file == "config.yaml":
                ExperimentConfig(quant=run.quant_config).save(str(tmp_path / file))
            else:
                (tmp_path / file).write_text(json.dumps({"quant_config": run.quant_config.asdict()}))

        describe(plain)
        rotated.export(str(tmp_path))
        assert earlier in _files(tmp_path) and file not in _files(tmp_path) and f"renamed to {earlier}" in messages.text
        describe(rotated)
        rotated.export(str(tmp_path))
        assert file in _files(tmp_path) and torch.equal(_read(tmp_path), runs["QuaRot A4 K4"][1])
        (tmp_path / file).unlink()
    (tmp_path / "config.yaml").write_text("services: {a_bits: 4}")  # of another program
    rotated.export(str(tmp_path))
    assert {"config.yaml", "notes.txt", "tokenizer.json", shard.name} <= _files(tmp_path)


def test_a_result_as_the_source_does_not_describe_the_next_one(source, tmp_path):
    """The assembly copies the files next to the source's weights. Those about its quantization are not among them."""
    run = _memory(source, tmp_path / "first", rotation=UNROTATED, bits=8, a_bits=4, k_bits=4)
    ExperimentConfig(quant=run.quant_config).save(str(tmp_path / "first" / "config.yaml"))
    (tmp_path / "first" / "tokenizer.json").write_text("{}")
    _streamed(tmp_path / "first", tmp_path / "second", rotation=UNROTATED)
    assert checkpoint_settings(tmp_path / "second")["a_bits"] == checkpoint_settings(tmp_path / "second")["k_bits"] == 16
    assert "auto_quant_input_quantizers" not in _json(tmp_path / "second" / "config.json")
    assert "tokenizer.json" in _files(tmp_path / "second") and "config.yaml" not in _files(tmp_path / "second")


def test_refined_weights_are_the_ones_that_are_loaded(source, tmp_path):
    """Files of an earlier checkpoint, in the directory of the source or of the result, sort before ``model.safetensors``."""
    name, out = "model.layers.0.self_attn.q_proj.weight", tmp_path / "out"
    for directory in (tmp_path / "checkpoint", out):
        _in_shards(_memory, source, directory, rotation=UNROTATED, bits=2)
    stale = {path.name: path.read_bytes() for path in out.glob("model-*")}
    _memory(source, tmp_path / "checkpoint", rotation=UNROTATED)
    for file, content in stale.items():  # as earlier releases left them
        (tmp_path / "checkpoint" / file).write_bytes(content)
    tensors = load_checkpoint_tensors(tmp_path / "checkpoint")
    assert torch.equal(tensors[name], load_eval_model(tmp_path / "checkpoint")[0].get_parameter(name))
    save_refined_checkpoint(tmp_path / "checkpoint", out, {name: tensors[name] * 2})
    assert torch.equal(load_eval_model(out)[0].get_parameter(name), tensors[name] * 2) and not list(out.glob("model-*"))
    with pytest.raises(KeyError, match="missing from the checkpoint"):
        save_refined_checkpoint(tmp_path / "checkpoint", out, {"other": tensors[name]})
    assert torch.equal(load_eval_model(out)[0].get_parameter(name), tensors[name] * 2)


def test_layers_of_an_earlier_run_are_not_packed_for_a_checkpoint(source, tmp_path):
    """An export from memory replaces the checkpoint and leaves the layer files of a disk-layerwise run."""
    from auto_quant.export.int4_runtime import pack_model_from_layer_dir, stale_int4_problem

    out, packed = tmp_path / "out", tmp_path / "int4"
    _streamed(source, out, rotation=QUAROT)
    pack_model_from_layer_dir(out, packed)
    assert stale_int4_problem(packed, out) is None
    _memory(source, out, rotation=QUAROT, clip_scale_search=False)
    assert "which another run left there" in stale_int4_problem(packed, out)
    with pytest.raises(RuntimeError, match="which another run left there"):
        pack_model_from_layer_dir(out, tmp_path / "again")
    _memory(source, out, rotation=QUAROT)  # the same weights again
    assert stale_int4_problem(packed, out) is None


# -- disk-layerwise runs -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", RUNS)
def test_the_assembly_alone_is_a_complete_checkpoint(name, source, tmp_path):
    """The one that the same run leaves in memory: weights, transforms, quantizers and records."""
    if "SpinQuant" in name:
        pytest.skip("SpinQuant does not run from disk")
    memory, streamed = tmp_path / "memory", tmp_path / "streamed"
    config = _memory(source, memory, **RUNS[name]).quant_config
    _streamed(source, streamed, **RUNS[name])
    assert _same(_tensors(memory), _tensors(streamed))
    assert _json(memory / "quant_config.json") == _json(streamed / "quant_config.json")
    ours, theirs = _json(memory / "config.json"), _json(streamed / "config.json")
    assert all(ours.get(key) == theirs.get(key) for key in ("quantization_config", "auto_quant_input_quantizers", "tie_word_embeddings"))
    assert (memory / STATE_FILE).is_file() == (streamed / STATE_FILE).is_file() == (name == "local")
    want = _read(memory)
    assert torch.equal(_read(streamed), want)
    # Without a further step, and with the function that others call.
    assemble_hf_checkpoint(source, streamed / "layers", tmp_path / "elsewhere", format="other", quant_config=config)
    assert torch.equal(_read(tmp_path / "elsewhere"), want) and _json(tmp_path / "elsewhere" / "quant_config.json")["format"] == "other"


def test_rotated_layers_without_a_record_are_not_assembled(source, tmp_path, messages):  # noqa: F811
    """Those of earlier releases. The run that is resumed, or whoever knows its configuration, supplies it."""
    out, settings = tmp_path / "out", dict(rotation=QUAROT, k_bits=4)
    config = _streamed(source, out, **settings).quant_config
    want, record = _read(out), out / "layers" / "quant_config.json"
    written = record.read_text()
    other = copy.deepcopy(config)
    other.k_bits = 8
    with pytest.raises(RuntimeError, match=r"not the configuration of the run.*differ in k_bits"):
        assemble_hf_checkpoint(source, out / "layers", tmp_path / "again", quant_config=other)
    record.unlink()
    with pytest.raises(RuntimeError, match="Resume the run, which records it"):
        assemble_hf_checkpoint(source, out / "layers", tmp_path / "again")
    assert not (tmp_path / "again").exists() and torch.equal(_read(out), want)
    assemble_hf_checkpoint(source, out / "layers", tmp_path / "again", quant_config=config)
    assert torch.equal(_read(tmp_path / "again"), want)
    _streamed(source, out, resume=True, **settings)
    assert record.read_text() == written and torch.equal(_read(out), want)

    plain = tmp_path / "plain"
    _streamed(source, plain, rotation=UNROTATED, a_bits=4)
    (plain / "layers" / "quant_config.json").unlink()
    assemble_hf_checkpoint(source, plain / "layers", tmp_path / "unrecorded")
    assert "will not say how its weights were quantized" in messages.text
    assert _same(_tensors(plain), _tensors(tmp_path / "unrecorded")) and not (tmp_path / "unrecorded" / "quant_config.json").exists()


def _windows(types, **fields):
    names = {"s": "sliding_attention", "f": "full_attention"}
    return dict(layer_types=[names[t] for t in types], sliding_window=12, use_sliding_window="s" in types, intermediate_size=192, **fields)


@pytest.mark.parametrize("kind, fields", (
    ("qwen3", _windows("fff")), ("qwen3", _windows("sff")), ("qwen3", _windows("fsf")), ("qwen3", _windows("sss")),
    ("qwen2", _windows("sfs")), ("qwen2", _windows("sfs", tie_word_embeddings=True)), ("qwen3_5_text", {}), ("qwen3_5_moe_text", {}),
))
def test_blocks_from_disk_get_the_rotation_of_the_model_in_memory(kind, fields, exact_norms):  # noqa: F811
    """The same matrices from the same seed, whatever attention the blocks have, and with them the same function."""
    original = exact_norms(_model(kind, dtype=torch.float64, **fields))
    want, memory, streamed = _outputs(original), copy.deepcopy(original), copy.deepcopy(original)
    RotationTransform(RotationConfig(seed=5)).apply(memory, device="cpu")
    analyzer = ModelAnalyzer(streamed)
    rotation = StreamingRotation(analyzer, RotationConfig(seed=5), seed=5)
    rotation.apply_non_block("cpu")
    for index, block in enumerate(analyzer.get_layers()):
        rotation.apply_block(block, index, "cpu")
    assert _same(memory.state_dict(), streamed.state_dict()) and _online(memory) == _online(streamed) > 0
    assert relative_error(_outputs(streamed), want) < 1e-9 and torch.equal(_outputs(streamed), _outputs(memory))
    # R2 is in the values of every block, except behind the gate of Qwen3.5.
    without = copy.deepcopy(original)
    RotationTransform(RotationConfig(seed=5, rotate_attention=False)).apply(without, device="cpu")
    values = [(block.self_attn.v_proj.weight, other.self_attn.v_proj.weight) for block, other in
              zip(streamed.model.layers, without.model.layers) if hasattr(block, "self_attn")]
    assert values and {torch.equal(*pair) for pair in values} == {kind not in ("qwen2", "qwen3")}


@pytest.mark.parametrize("algorithm", ("rtn", "gptq", "gptaq"))
@pytest.mark.parametrize("kind, types", (("qwen3", "sff"), ("qwen3", "sss"), ("qwen2", "sfs")))
def test_window_attention_is_quantized_alike_in_memory_and_from_disk(kind, types, algorithm, tmp_path):
    """With coordinate descent for the residual target, so that H, dXXT and the compensation are the same, too."""
    from auto_quant import GPTAQConfig, GPTQConfig, RTNConfig
    from auto_quant.config import ReQuantHParams

    _model(kind, dtype=torch.bfloat16, **_windows(types)).save_pretrained(tmp_path / "source")
    config = {"rtn": RTNConfig, "gptq": GPTQConfig, "gptaq": GPTAQConfig}[algorithm](
        bits=4, group_size=16, k_bits=4, use_requant=True, requant=ReQuantHParams(strategy="parallel_greedy", num_sweeps=2),
    )
    _memory(tmp_path / "source", tmp_path / "memory", config=config)
    _streamed(tmp_path / "source", tmp_path / "streamed", config=config)
    a, b = _tensors(tmp_path / "memory"), _tensors(tmp_path / "streamed")
    assert [name for name in a if not torch.equal(a[name], b[name])] == [] and a.keys() == b.keys()
    recorded = [_json(tmp_path / out / "quant_config.json") for out in ("memory", "streamed")]
    assert recorded[0] == recorded[1] and recorded[0]["rotation"]["r2"] and recorded[0]["k_bits"] == 4
    assert torch.equal(_read(tmp_path / "memory"), _read(tmp_path / "streamed"))


@pytest.mark.parametrize("types, changed", (("fff", False), ("sff", True), ("ffs", True)))
def test_a_run_without_r2_for_windows_is_not_continued(types, changed, tmp_path, monkeypatch):
    """Earlier releases left it out from disk. Their finished checkpoints are valid, their blocks do not fit the new ones."""
    _model("qwen3", dtype=torch.bfloat16, **_windows(types)).save_pretrained(tmp_path / "source")
    with monkeypatch.context() as earlier, pytest.raises(KeyboardInterrupt):
        earlier.setattr(StreamingRotation, "differs_from_earlier_releases", lambda self: False)
        earlier.setattr(driver, "_persist_block", _stop_after(1, driver._persist_block))
        _streamed(tmp_path / "source", tmp_path / "out", rotation=QUAROT)
    if changed:
        with pytest.raises(RuntimeError, match="sliding-window attention"):
            _streamed(tmp_path / "source", tmp_path / "out", rotation=QUAROT, resume=True)
    else:
        _streamed(tmp_path / "source", tmp_path / "out", rotation=QUAROT, resume=True)
        _streamed(tmp_path / "source", tmp_path / "whole", rotation=QUAROT)
        assert _same(_tensors(tmp_path / "out"), _tensors(tmp_path / "whole"))


# -- quantizers of activations and keys --------------------------------------------------------------


@pytest.mark.parametrize("prefix, name", (("", "sym"), ("a_", "a_asym"), ("k_", "k_asym")))
def test_one_bit_needs_an_asymmetric_grid(prefix, name):
    """The levels of the symmetric one would be -1 and 0: it divided by zero and gave NaN everywhere."""
    model = _original("qwen3")
    before = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    for asymmetric in (False, True):
        settings = {f"{prefix}bits": 1, name: asymmetric if prefix else not asymmetric, "rotation": UNROTATED}
        if not asymmetric:
            with pytest.raises(AutoQuantConfigurationError, match=rf"{prefix}bits=1 has no symmetric grid.*--{prefix[:1] or 'w'}-asym"):
                _quantize(model, **settings)
            assert _same(model.state_dict(), before)
            continue
        check_quant_config_supported(_config(**settings))
        run = _quantize(copy.deepcopy(model), **{"bits": 8, **settings})
        wrap_actquant_for_inference(run.model, run.quant_config)
        assert _logits(run.model).isfinite().all()
    for bits in (0, -1):
        with pytest.raises(AutoQuantConfigurationError, match=f"{prefix}bits must be a positive integer"):
            check_quant_config_supported(_config(**{f"{prefix}bits": bits}))


def test_a_refused_setting_changes_no_quantizer():
    with pytest.raises(ValueError, match="no symmetric grid"):
        get_minq_maxq(1, True)
    quantizer = ActQuantizer()
    quantizer.configure(bits=4, groupsize=8, sym=True, clip_ratio=0.9)
    before = quantizer.settings
    for wrong in (dict(bits=1, sym=True), dict(bits=0), dict(bits=4, clip_ratio=0), dict(bits=4, groupsize=0)):
        with pytest.raises(ValueError):
            quantizer.configure(**wrong)
        assert quantizer.settings == before
    model = _original("qwen3")
    wrap_actquant_for_inference(model, SimpleNamespace(a_bits=8, k_bits=4, qk_hadamard=True))
    want = _logits(model)
    for wrong in (dict(k_bits=1), dict(a_bits=4, k_bits=1), dict(a_bits=1, a_asym=False), dict(a_bits=4, k_bits=4, k_groupsize=0)):
        with pytest.raises(ValueError, match="no symmetric grid|k_groupsize"):
            wrap_actquant_for_inference(model, SimpleNamespace(**wrong))
        assert torch.equal(_logits(model), want)


#: Each changes something the one before had, down to a model without quantizers.
SETTINGS = (
    dict(k_bits=4, qk_hadamard=True), dict(k_bits=4, qk_hadamard=False), dict(k_bits=4, k_groupsize=16, qk_hadamard=True),
    dict(k_bits=8, k_asym=True, k_clip_ratio=0.9), dict(), dict(k_bits=4, a_bits=4), dict(a_bits=8, a_groupsize=16), dict(k_bits=2), dict(),
)


@pytest.mark.parametrize("hooked", (False, True))
@pytest.mark.parametrize("kind", ("qwen3", "qwen3_5_moe_text"))
def test_quantizers_that_are_there_are_replaced(kind, hooked):
    """Also with the hooks of accelerate around a module, whenever they came and went."""
    from accelerate.hooks import ModelHook, add_hook_to_module, remove_hook_from_module

    original = _original(kind)
    model, plain = copy.deepcopy(original), _logits(original)
    for step, settings in enumerate(SETTINGS):
        config, fresh = SimpleNamespace(**settings), copy.deepcopy(original)
        if hooked:
            for block in model.model.layers:
                attention = key_cache.key_attention(block)
                if attention is not None:
                    (remove_hook_from_module if step % 3 == 2 else functools.partial(add_hook_to_module, hook=ModelHook()))(attention)
        assert wrap_actquant_for_inference(model, config) == wrap_actquant_for_inference(fresh, config)
        assert len(key_cache.key_quantizers(model)) == len(key_cache.key_quantizers(fresh)) == ("k_bits" in settings) * (1 if "moe" in kind else 3)
        want = _logits(fresh)
        assert torch.equal(_logits(model), want) and torch.equal(want, plain) == (not settings), settings
    assert not any(isinstance(module, ActQuantWrapper) for module in model.modules())


@pytest.mark.parametrize("hooked", (False, True))
def test_a_copy_has_quantizers_of_its_own(hooked):
    """The one of the K cache is called by a function, and those are not copied with a model."""
    from accelerate import dispatch_model

    model, both = _original("qwen3"), SimpleNamespace(a_bits=4, k_bits=2, qk_hadamard=True)
    plain = _logits(model)
    if hooked:
        dispatch_model(model, {"": "cpu"}, force_hooks=True)
    wrap_actquant_for_inference(model, both)
    want, first = _logits(model), copy.deepcopy(model)
    second = copy.deepcopy(first)
    disable_act_quant(first)
    assert torch.equal(_logits(first), plain) and torch.equal(_logits(second), want) and torch.equal(_logits(model), want)
    wrap_actquant_for_inference(model, SimpleNamespace())
    assert torch.equal(_logits(model), plain) and torch.equal(_logits(second), want) and not torch.equal(want, plain)
    wrap_actquant_for_inference(first, both)
    assert torch.equal(_logits(first), want)


@pytest.mark.parametrize("settings", (dict(rotation=UNROTATED), dict(rotation=QUAROT), dict(rotation=UNROTATED, a_bits=8, k_bits=8)))
@pytest.mark.parametrize("left", (dict(k_bits=2), dict(a_bits=2), dict(a_bits=2, k_bits=2, qk_hadamard=True)))
def test_a_run_does_not_calibrate_behind_the_quantizers_of_an_evaluation(left, settings):
    from auto_quant import GPTQConfig

    model = _original("qwen3")
    evaluated = copy.deepcopy(model)
    wrap_actquant_for_inference(evaluated, SimpleNamespace(**left))
    for each in (model, evaluated):
        config = GPTQConfig(bits=4, group_size=16, **settings)
        AutoQuant(each, config, CALIBRATION, calib_data=list(IDS), device="cpu").quantize()
    assert _same(model.state_dict(), evaluated.state_dict()) and torch.equal(_logits(evaluated), _logits(model))


def test_an_export_with_other_quantizers_than_the_model_has_is_announced(runs, tmp_path, messages):  # noqa: F811
    """A sweep over the bits of an evaluation: they are not in the weights, and the checkpoint has those of the run."""
    run, want = runs["QuaRot"]
    model = copy.deepcopy(run.model)
    export_model(model, str(tmp_path), "auto_quant", run.quant_config)
    assert "runs with" not in messages.text
    wrap_actquant_for_inference(model, SimpleNamespace(a_bits=8, k_bits=4, qk_hadamard=True))
    export_model(model, str(tmp_path), "auto_quant", run.quant_config)
    assert "runs with k_bits=4" in messages.text and "runs with a_bits=8" in messages.text
    assert torch.equal(_read(tmp_path), want)


@pytest.mark.parametrize("devices", (("cpu", "cpu"), ("cuda:0", "cuda:1")), ids=("cpu", "cuda"))
@pytest.mark.parametrize("name", RUNS)
def test_a_model_is_evaluated_across_devices(name, devices, runs):
    """As the command line does with several GPUs: hooks of accelerate around a model that has all its wrappers."""
    from accelerate import dispatch_model

    if devices[0] != "cpu" and torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    run, want = runs[name]
    model = copy.deepcopy(run.model)
    places = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.layers.0": 0, "model.layers.1": 1, "model.layers.2": 1,
              "model.norm": 1, "lm_head": 1, **{name: 0 for name in model.state_dict() if "." not in name}}
    model = dispatch_model(model, {part: devices[place] for part, place in places.items()}, force_hooks=True)
    for _ in range(2):  # with the quantizers it had, and with new ones
        got = torch.cat([model(input_ids=row[None].to(devices[0]), use_cache=False).logits.float().cpu() for row in IDS])
        assert torch.equal(got, want) if devices[0] == "cpu" else _divergence(got, want) < 1e-6
        wrap_actquant_for_inference(model, run.quant_config)


# -- records that are missing, incomplete or contradictory ---------------------------------------------


def _changed(file, change):
    def apply(directory):
        content = _json(directory / file)
        change(content)
        (directory / file).write_text(json.dumps(content))
    return apply


def _both(*changes):
    return lambda directory: [change(directory) for change in changes]


def _without(file):
    return lambda directory: (directory / file).unlink()


def _with(file, text):
    return lambda directory: (directory / file).write_text(text)


_RECORD, _CONFIG = "quant_config.json", "config.json"
_UNMARKED = _changed(_CONFIG, lambda c: c.pop("quantization_config"))
_UNLISTED = _changed(_CONFIG, lambda c: c.pop("auto_quant_input_quantizers"))
#: What one record lacks, another one has. The last two are checkpoints of the first version of this feature.
COMPLETE_ENOUGH = {
    "as exported": lambda directory: None,
    "no quant_config.json": _without(_RECORD),
    "no bits": _changed(_RECORD, lambda c: c.pop("k_bits")),
    "no quantizers": _changed(_RECORD, lambda c: [c.pop(name) for name in list(c) if name.startswith("k_")]),
    "no rotation": _changed(_RECORD, lambda c: c.pop("rotation")),
    "config.yaml without the quantizer": _with("config.yaml", "quant: {bits: 4}"),
    "config.yaml says the rotation is off": _with("config.yaml", "quant: {rotation: {enabled: false}}"),
    "config.yaml of another program": _with("config.yaml", "services: [k_bits]"),
    "not listed in config.json": _UNLISTED,
    "nothing in config.json": _both(_UNLISTED, _UNMARKED),
}
CONTRADICTORY = {
    "no rotation": (_changed(_RECORD, lambda c: c.update(rotation={"enabled": False})), "not of one export"),
    "no R4": (_changed(_RECORD, lambda c: c["rotation"].update(online_compensation=False)), "not of one export"),
    "nothing across the heads": (_changed(_RECORD, lambda c: c["rotation"].update(cross_head_hadamard=False)), "not of one export"),
    "no R3": (_changed(_RECORD, lambda c: c["rotation"].update(qk_hadamard=False)), "not of one export"),
    "SpinQuant": (_changed(_RECORD, lambda c: c["rotation"].update(mode="spinquant")), "not of one export"),
    "other bits": (_changed(_RECORD, lambda c: c.update(k_bits=8)), "quant_config.json says k_bits=8, config.json says k_bits=4"),
    "no quantizer": (_changed(_RECORD, lambda c: c.update(k_bits=16)), "k_bits=16"),
    "another range": (_changed(_RECORD, lambda c: c.update(k_groupsize=16)), "k_groupsize=16"),
    "damaged": (_with(_RECORD, '{"k_bits": 4'), "quant_config.json cannot be read"),
    "no object": (_with(_RECORD, "[]"), "holds no JSON object"),
    "damaged config.yaml": (_with("config.yaml", "quant: {k_bits: 4"), "config.yaml cannot be read"),
    "config.yaml with other bits": (_with("config.yaml", "quant: {k_bits: 16}"), "config.yaml says k_bits=16"),
    "run_summary.json with other bits": (_with("run_summary.json", '{"quant_config": {"k_bits": 8}}'), "run_summary.json says k_bits=8"),
    "config.yaml with another quantizer": (_with("config.yaml", "quant: {a_bits: 4}"), "config.yaml says a_bits=4"),
    "R3 without a quantizer": (_both(_without(_RECORD), _UNLISTED), "nothing names its k_bits"),
}


@pytest.fixture
def checkpoint(runs, tmp_path):
    runs["QuaRot K4"][0].export(str(tmp_path / "checkpoint"))
    return tmp_path / "checkpoint"


@pytest.mark.parametrize("case", COMPLETE_ENOUGH)
def test_one_record_makes_up_for_another(case, checkpoint, runs):
    COMPLETE_ENOUGH[case](checkpoint)
    assert torch.equal(_read(checkpoint), runs["QuaRot K4"][1])
    settings = load_eval_checkpoint_config(checkpoint)
    assert (settings.k_bits, settings.k_asym, settings.qk_hadamard, settings.needs_runtime_hadamard) == (4, False, True, True)
    with pytest.raises(ValueError, match="rotat"):
        require_unrotated(checkpoint)


@pytest.mark.parametrize("case", CONTRADICTORY)
def test_records_that_contradict_each_other_are_refused(case, checkpoint):
    """One of them describes another model than the one that was quantized, and nothing tells which."""
    change, reason = CONTRADICTORY[case]
    change(checkpoint)
    for read in (load_eval_checkpoint_config, checkpoint_rotation, _read, require_unrotated):
        with pytest.raises(AutoQuantConfigurationError, match=reason):
            read(checkpoint)


def test_only_unrotated_checkpoints_are_refined_as_such(runs, tmp_path):
    for name, (run, _) in runs.items():
        run.export(str(tmp_path))
        for record in ("quant_config.json", "config.json"):  # either is enough
            (tmp_path / record).rename(tmp_path / "hidden")
            if name.startswith("plain"):
                require_unrotated(tmp_path)
            elif name not in ("R1+R2", "SpinQuant") or record == "config.json":  # only one file names those: they need nothing
                with pytest.raises(ValueError, match="rotat"):
                    require_unrotated(tmp_path)
            (tmp_path / "hidden").rename(tmp_path / record)


def test_quantizers_are_settled_one_by_one(runs, tmp_path):
    """A caller, or a file, that names one of them does not switch the other one off."""
    run, want = runs["QuaRot A4 K4"]
    run.export(str(tmp_path))
    settings = load_eval_checkpoint_config(tmp_path)
    for names in (("a_bits",), ("k_bits",), ("a_bits", "k_bits")):
        partial = copy.deepcopy(settings)
        for name in names:
            setattr(partial, name, 16)
        assert torch.equal(_logits(load_eval_model(tmp_path, dtype=torch.float32, ckpt_cfg=partial)[0]), want)


def test_a_model_loaded_without_its_transforms_is_announced(runs, tmp_path, messages):  # noqa: F811
    runs["QuaRot"][0].export(str(tmp_path))
    model, _ = load_eval_model(tmp_path, dtype=torch.float32, rotate=False)
    assert _divergence(_logits(model), runs["QuaRot"][1]) > 0.1 and "this is not the model that was quantized" in messages.text


# -- SpinQuant ------------------------------------------------------------------------------------


def _as_before(directory):
    """The records earlier releases wrote for SpinQuant: only its own file says which rotations there are."""
    config, record = _json(directory / _CONFIG), _json(directory / _RECORD)
    config = {name: value for name, value in config.items() if name not in ("quantization_config", "auto_quant_input_quantizers")}
    record["rotation"] = {"enabled": True, "mode": "spinquant", "online_compensation": False}
    (directory / _CONFIG).write_text(json.dumps(config))
    (directory / _RECORD).write_text(json.dumps(record))


@pytest.mark.parametrize("case, change", {
    "as exported": lambda directory: None,
    "no spinquant_config.json": _without("spinquant_config.json"),
    "no quant_config.json": _without(_RECORD),
    "earlier release": _as_before,
    "that and its config.yaml": _both(_as_before, _with(
        "config.yaml", "quant: {k_bits: 4, rotation: {enabled: true, mode: spinquant, spinquant_r3: true, spinquant_r4: true}}")),
    "only config.yaml": _both(_as_before, _without("spinquant_config.json"), _with(
        "config.yaml", "quant: {k_bits: 4, rotation: {enabled: true, mode: spinquant, spinquant_r3: true, spinquant_r4: true}}")),
}.items(), ids=lambda value: value if isinstance(value, str) else "")
def test_the_online_rotations_of_spinquant_are_restored(case, change, runs, tmp_path):
    """Nothing did that before: the loader called for them without saying which, and got none."""
    run, want = runs["SpinQuant R3+R4 K4"]
    run.export(str(tmp_path))
    change(tmp_path)
    assert torch.equal(_read(tmp_path), want)


@pytest.mark.parametrize("change, reason", (
    (_both(_as_before, _without("spinquant_config.json")), "Nothing says which rotations"),
    (_changed("spinquant_config.json", lambda c: c.update(r4=False)), "names other rotations of SpinQuant than quant_config.json"),
    (_changed("spinquant_config.json", lambda c: c.update(online_r1_rotation=True)), "names other rotations"),
    (_both(_as_before, _changed("spinquant_config.json", lambda c: c.update(online_r1_rotation=True))), "no loader restores"),
    (_both(_without(_RECORD), _UNMARKED, _with("config.yaml", "quant: {k_bits: 4, rotation: {enabled: true, mode: quarot}}")),
     "Remove the one of the two"),
))
def test_rotations_of_spinquant_that_are_not_known_are_refused(change, reason, runs, tmp_path):
    runs["SpinQuant R3+R4 K4"][0].export(str(tmp_path))
    change(tmp_path)
    with pytest.raises(AutoQuantConfigurationError, match=reason):
        _read(tmp_path)


def test_the_hooks_of_spinquant_are_there_once(runs):
    run, want = runs["SpinQuant R3+R4 K4"]
    assert restore_spinquant_hooks_for_inference(run.model) == 0 and torch.equal(_logits(run.model), want)
    with pytest.raises(AutoQuantConfigurationError, match="other online rotations"):
        restore_spinquant_hooks_for_inference(run.model, {"r1": True, "r2": True, "r3": True, "r4": False})
    fresh = _original("qwen3")
    wrap_actquant_for_inference(fresh, SimpleNamespace(k_bits=4))
    with pytest.raises(AutoQuantConfigurationError, match="before the K cache is quantized"):
        restore_spinquant_hooks_for_inference(fresh, {"r3": True, "r4": False})


def test_an_online_r1_is_not_exported(source, tmp_path, command_line):  # noqa: F811
    """No file holds its hooks. It works in memory, and the command line, which writes a checkpoint, refuses it at once."""
    model = _original("qwen3")
    want = _logits(model)
    run = _quantize(model, rotation=RotationConfig(mode="spinquant", spinquant_online_r1=True), bits=8)
    assert _divergence(_logits(run.model), want) < 0.01
    with pytest.raises(AutoQuantConfigurationError, match="a checkpoint cannot hold them"):
        run.export(str(tmp_path / "out"))
    _, cli = command_line
    with pytest.raises(AutoQuantConfigurationError, match="no checkpoint can hold"):
        cli("qwen3", tmp_path / "cli", "--rotation-mode", "spinquant", "--spinquant-online-r1")


# -- one rotation after another ------------------------------------------------------------------------


@pytest.mark.parametrize("second", (QUAROT, OFFLINE, LOCAL, SPINQUANT), ids=("QuaRot", "R1+R2", "local", "SpinQuant"))
@pytest.mark.parametrize("first", ("R4", "QuaRot", "local", "SpinQuant R3+R4 K4"))
def test_nothing_is_rotated_on_top_of_online_transforms(first, second):
    """The linear would need both, and its checkpoint names one. The quantization alone can be repeated."""
    model = _original("qwen3")
    want = _logits(model)
    run = _quantize(model, **{**RUNS[first], "bits": 8, "k_bits": 16})
    before = {name: tensor.clone() for name, tensor in run.model.state_dict().items()}
    with pytest.raises(AutoQuantConfigurationError, match="has online rotations already"):
        _quantize(run.model, rotation=second)
    assert _same(run.model.state_dict(), before)
    again = _quantize(run.model, rotation=UNROTATED, bits=8)
    assert _divergence(_logits(again.model), want) < 0.01


@pytest.mark.parametrize("second", ("QuaRot", "R1+R2", "local", "SpinQuant", "SpinQuant R3+R4 K4"))
@pytest.mark.parametrize("first", ("R1+R2", "SpinQuant"))
def test_a_rotation_in_the_weights_is_no_obstacle(first, second, tmp_path):
    model = _original("qwen3")
    want = _logits(model)
    run = _quantize(model, **{**RUNS[first], "bits": 8})
    run = _quantize(run.model, **{**RUNS[second], "bits": 8, "k_bits": 16})
    got = _logits(run.model)
    assert _divergence(got, want) < 0.01
    run.export(str(tmp_path))
    assert torch.equal(_read(tmp_path), got)


# -- the command line ----------------------------------------------------------------------------------


@pytest.mark.parametrize("streamed", ((), ("--disk-layerwise",)), ids=("memory", "disk"))
def test_the_command_line_evaluates_what_it_exports(streamed, tmp_path, command_line, monkeypatch):  # noqa: F811
    """With every transform and quantizer once, in a directory that other runs have used."""
    cli, run = command_line
    seen = []
    monkeypatch.setattr(cli, "eval_wikitext2_ppl", lambda model, *a, **k: seen.append(_logits(model)) or 1.0)
    options = {
        "SpinQuant": ("--rotation-mode", "spinquant", "--spinquant-r4", "--spinquant-r3"), "A4": ("--no-rotate", "--a-bits", 4),
        "K4": ("--k-bits", 4), "default": (), "local": ("--rotation-scheme", "local"), "A4 K4": ("--a-bits", 4, "--k-bits", 4),
    }
    for name in ("SpinQuant", "A4", "K4", "default", "local", "A4 K4", "default"):
        if streamed and name == "SpinQuant":
            continue
        run("qwen3", tmp_path / "out", *streamed, *options[name], "--eval-ppl")
        assert torch.equal(_logits(load_eval_model(tmp_path / "out")[0]), seen[-1]), name
    assert not any(torch.equal(a, b) for a, b in itertools.combinations(seen[:-1], 2))
