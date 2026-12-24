"""Regressions of defects found while reviewing the experimental Phase-2 controls.

Each test states one behaviour that was wrong. Toy decoders on CPU; expected losses and statistics are computed
apart from the code under test, from plain forwards of the original and of the finished model.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import datetime
import functools
import gc
import importlib.util
import re
import traceback
import weakref
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

import auto_quant
import auto_quant.calibration.driver as driver
import auto_quant.kernels.dir_comp as dir_comp
import auto_quant.kernels.requant as requant
from auto_quant import RTNConfig
from auto_quant.algorithms.quantization.act import unwrap_weight_module
from auto_quant.algorithms.transforms.rotation.hadamard import apply_exact_had_to_linear
from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear
from auto_quant.config import QuantConfig, ReQuantHParams
from auto_quant.exceptions import AutoQuantConfigurationError

import test_gptq_dependency_order as gptq_tests
import test_rtn_calibration_schedule as rtn_tests
from _dependency_models import MLP, calibration_batches, clone, closed_form, linear_inputs, relative_error
from _memory import LiveTensorBytes
from _residual_models import NativeBlock, build_native_model, residual_states


def _native(layers=2, **kwargs):
    """Blocks that add attention and MLP directly to the residual stream (``mlp="moe"``: a sparse MoE)."""
    return build_native_model(("full_attention",) * layers, **kwargs)


def _config(algorithm="rtn", *, ignore_layers=(), **requant):
    config = rtn_tests._config(bits=3, **requant)
    if algorithm != "rtn":
        config = gptq_tests._config(algorithm, "paired", bits=3, requant=config.requant)
    return dataclasses.replace(config, ignore_layers=ignore_layers)


def _run(model, config, batches=None, **kwargs):
    """Quantize ``model`` in place; a copy of its weights."""
    run = driver.run_rtn if isinstance(config, RTNConfig) else driver.run_gptq_family
    run(model, config, batches or calibration_batches(windows=7), device="cpu", seqlen=rtn_tests.STEPS, **kwargs)
    return _weights(model)


def _weights(model):
    return {name: tensor.clone() for name, tensor in model.state_dict().items()}


def _changed(got, want):
    return {name for name in want if not torch.equal(got[name], want[name])}


def _leftovers(model):
    """Modules a run left a hook or a replaced ``experts_forward`` on."""
    return [
        name for name, module in model.named_modules()
        if module._forward_hooks or module._forward_pre_hooks or "experts_forward" in vars(module)
    ]


@contextlib.contextmanager
def _recorded_jobs(model):
    """``{(layer, name): statistics}`` that every Phase-2 job of a run is solved with."""
    names, jobs = rtn_tests._named_linears(model), {}

    def recording(real):
        def execute(batch, **kwargs):
            for job in batch:
                statistics = dict(H=job.H_orig, dXXT=job.dXXT, cross=job.cross, energy=job.row_energy)
                jobs[names[unwrap_weight_module(job.mod)]] = {
                    key: None if value is None else value.detach().clone() for key, value in statistics.items()
                }
            return real(batch, **kwargs)
        return execute

    with patch.object(driver, "_execute_requant_jobs", recording(driver._execute_requant_jobs)), \
            patch.object(requant, "_execute_requant_jobs", recording(requant._execute_requant_jobs)):
        yield jobs


# -- Direction-aware compensation --


def _rotated(down, kind):
    """``down`` with its features rotated in front of a weight that holds the rotation: the same outputs."""
    if kind == "hadamard":
        apply_exact_had_to_linear(down, had_dim=-1, output=False)
        return OnlineHadamardLinear(down)
    if kind == "scaled_hadamard":
        scale = torch.rand(down.in_features) + 0.5
        down.weight.data = down.weight.data / scale
        apply_exact_had_to_linear(down, had_dim=-1, output=False)
        return OnlineHadamardLinear(down, scale)
    if kind == "hook":
        rotation = torch.linalg.qr(torch.randn(down.in_features, down.in_features))[0]
        down.weight.data = down.weight.data @ rotation
        down.register_forward_pre_hook(lambda _module, args: (args[0] @ rotation,))
    return down


#: The Hadamard matrices of the sizes 20 and 48 are not symmetric.
ROTATIONS = [("none", 16), ("hadamard", 16), ("hadamard", 20), ("hadamard", 48), ("scaled_hadamard", 16), ("hook", 16)]


@pytest.mark.parametrize("kind, features", ROTATIONS)
def test_a_feature_direction_is_what_one_unit_of_the_feature_adds(kind, features):
    torch.manual_seed(0)
    plain = nn.Linear(features, 32)
    down = _rotated(copy.deepcopy(plain), kind)
    weight = unwrap_weight_module(down).weight.data
    directions = dir_comp.feature_directions(down, weight)
    with torch.no_grad():
        added = down(torch.eye(features)) - down(torch.zeros(1, features))
    assert relative_error(directions, added.T) < 1e-5 and relative_error(directions, plain.weight.data) < 1e-5
    assert (directions is weight) == (kind == "none")
    assert len(unwrap_weight_module(down)._forward_pre_hooks) == (kind == "hook")


@pytest.mark.parametrize("refresh", (True, False))
@pytest.mark.parametrize("kind, features", ROTATIONS)
def test_dir_comp_reports_the_loss_of_the_block_it_leaves(kind, features, refresh, monkeypatch):
    """With rotated features, and without the refresh between chunks, it reported another loss."""
    reported, real = [], dir_comp.refine_block_direction_aware
    monkeypatch.setattr(
        dir_comp, "refine_block_direction_aware", lambda *args, **kw: reported.append(real(*args, **kw)) or reported[-1]
    )
    model, batches = _native(h=features), calibration_batches(windows=7)
    for block in model.model.layers:
        block.mlp.down_proj = _rotated(block.mlp.down_proj, kind)
    original = clone(model)
    _run(model, _config(mismatch="none", dir_comp="gate_up", dir_comp_refresh=refresh), batches)
    got, want = residual_states(model, batches), residual_states(original, batches)
    assert len(reported) == len(got)
    for layer, summary in enumerate(reported):
        nu, reference = (
            y / (y.square().sum(-1, keepdim=True) + y.shape[-1] * 1e-6).sqrt()
            for y in (got[layer]["y"], want[layer]["y"])
        )
        loss = float((nu - reference).square().sum(-1).mean())
        assert summary["l_norm_end"] == pytest.approx(loss, rel=1e-6)
        assert summary["total_moves"] > 0 and summary["l_norm_start"] > 1.1 * loss


class _GeluMLP(MLP):
    def forward(self, x):
        return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))


class _ScaledBlock(NativeBlock):
    """A residual multiplier on the MLP branch."""

    def forward(self, hidden_states, position_embeddings, attention_mask=None, **_unused):
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), attention_mask=attention_mask, position_embeddings=position_embeddings
        )
        return hidden_states + 0.22 * self.mlp(self.post_attention_layernorm(hidden_states))


NOT_DESCRIBED = {
    "gelu": "its MLP does not compute down(silu(gate(x)) * up(x))",
    "bias": "its gate_proj / up_proj have a bias",
    "multiplier": "its MLP output is not added to the residual stream as it is",
}


@pytest.mark.parametrize("variant", NOT_DESCRIBED)
def test_dir_comp_leaves_a_block_it_does_not_describe_alone(variant, caplog):
    def build():
        model = _native()
        for block in model.model.layers:
            if variant == "gelu":
                block.mlp.__class__ = _GeluMLP
            elif variant == "bias":
                block.mlp.gate_proj.bias = nn.Parameter(torch.full((block.mlp.gate_proj.out_features,), 0.1))
            else:
                block.__class__ = _ScaledBlock
        return model

    with caplog.at_level("WARNING", logger="auto_quant"):
        kept = _run(build(), _config(mismatch="none", dir_comp="gate"))
    assert not _changed(kept, _run(build(), _config(mismatch="none")))
    warnings = [message for message in caplog.messages if "keeps the H-only codes of this block" in message]
    assert len(warnings) == 2 and all(NOT_DESCRIBED[variant] in message for message in warnings)


@pytest.mark.parametrize("mode, moved", [("gate", {"model.layers.0.mlp.gate_proj.weight"}), ("gate_up", set())])
def test_dir_comp_next_to_an_up_proj_in_full_precision(mode, moved):
    """``gate`` is refined against the up_proj the block runs with; ``gate_up`` needs both quantized."""
    options, name = dict(mismatch="none", ignore_layers=("up_proj",)), "model.layers.0.mlp.up_proj.weight"
    model = _native(1)
    original = _weights(model)
    refined = _run(model, _config(dir_comp=mode, **options))
    assert torch.equal(refined[name], original[name])
    assert _changed(refined, _run(_native(1), _config(**options))) == moved


# -- Options that were ignored, or refused only after the model had been touched --

EXISTING = dict(cross_layer_val="existing")
#: algorithm, research arm, Phase-2 options, message.
REFUSED = {
    "dir_comp-token_weight": ("rtn", "", dict(dir_comp="gate", token_weight="rmsnorm"), "would be ignored"),
    "dir_comp-reader_weight": ("rtn", "", dict(dir_comp="gate", reader_weight="mismatch"), "would be ignored"),
    "dir_comp-reference_scope": ("rtn", "", dict(dir_comp="gate", reference_scope="writers"), "would be ignored"),
    "dir_comp-bound": ("rtn", "", dict(dir_comp="gate", compensation_bound="local"), "would be ignored"),
    "dir_comp-local": ("rtn", "", dict(dir_comp="gate", threshold="local"), "would be ignored"),
    "dir_comp-reducible": ("rtn", "", dict(dir_comp="gate", threshold="reducible"), "would be ignored"),
    "dir_comp-existing": ("rtn", "", dict(dir_comp="gate", **EXISTING), "would be ignored"),
    "existing-token_weight": ("rtn", "", dict(token_weight="rmsnorm", **EXISTING), "between its own three solves"),
    "existing-reader_weight": ("rtn", "", dict(reader_weight="mismatch", **EXISTING), "between its own three solves"),
    "existing-no-tokens": ("rtn", "", EXISTING, "requires --requant-cross-layer-val-tokens"),
    "existing-disk": ("rtn", "", EXISTING, "disk-layerwise run has not loaded"),
    "h_only-token_weight": ("rtn", "", dict(mismatch="none", token_weight="rmsnorm"), "reads the reference stream"),
    "paired-arm-norm_residual": ("rtn", "U", dict(token_weight="norm_residual"), "does not solve"),
    "gptq-norm_residual": ("gptq", "", dict(token_weight="norm_residual"), "for RTN \\+ ReQuant only"),
    "gptaq-norm_residual_sym": ("gptaq", "", dict(token_weight="norm_residual_sym"), "for RTN \\+ ReQuant only"),
    "gptq-token_weight": ("gptq", "", dict(token_weight="rmsnorm", reference_scope="paired"),
                          "requant.token_weight with GPTQ / GPTAQ"),
    "gptaq-precision": ("gptaq", "", dict(precision="mixed"), "requant.precision=mixed is implemented for RTN"),
    "gptq-stale-reader_weight": ("gptq", "S-U", dict(reader_weight="mismatch"), "stale-statistics research arms"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_a_refused_combination_leaves_the_model_untouched(case, monkeypatch):
    algorithm, arm, options, message = REFUSED[case]
    monkeypatch.setenv("AQ_ABLATION_ARM", arm)
    model = _native(1)
    before = _weights(model)
    with patch.object(driver, "_open_session", side_effect=AssertionError("the session was opened")), \
            pytest.raises(AutoQuantConfigurationError, match=message):
        _run(model, _config(algorithm, **options), **(dict(disk_ctx=object()) if case == "existing-disk" else {}))
    assert not _changed(_weights(model), before)


# -- Reference targets: several ranks, sparse MoE, blocks that fail --

#: algorithm, MLP, Phase-2 options.
RANK_CASES = {
    "rtn-existing": ("rtn", "moe", EXISTING),
    "gptq-writers_stream": ("gptq", "moe", dict(reference_scope="writers_stream")),
    "gptaq-stream_and_readers": ("gptaq", "dense", dict(reference_scope="stream_and_readers")),
    "gptq-token_weight": ("gptq", "dense", dict(reference_scope="writers_stream", token_weight="mismatch")),
    # One window: the other rank has nothing to find out with that the MLP output is not added as it is.
    "rtn-one_window": ("rtn", "scaled", {}),
    "gptq-one_window": ("gptq", "scaled", dict(reference_scope="writers_stream")),
}
SEED = 10  # of a model whose first block a paired candidate of cross_layer_val wins
SHARDED = calibration_batches(windows=8, batch=1, seed=5)


def _rank_case(case, expert_parallel="false"):
    """Final weights, the statistics of the residual writers and the leftovers of a run on this rank."""
    algorithm, mlp, options = RANK_CASES[case]
    model, batches = _native(mlp="moe" if mlp == "moe" else "dense", seed=SEED), SHARDED
    if mlp == "scaled":
        batches = SHARDED[:1]
        for block in model.model.layers:
            block.__class__ = _ScaledBlock
    extra = dict(expert_parallel_solve=expert_parallel)
    if options is EXISTING:
        extra["cross_layer_val_batches"] = calibration_batches(windows=4, batch=1, seed=9)
    with _recorded_jobs(model) as jobs:
        weights = _run(model, _config(algorithm, **options), batches, **extra)
    return weights, {key: job for key, job in jobs.items() if job["cross"] is not None}, _leftovers(model)


_one_process = functools.lru_cache(maxsize=None)(_rank_case)


def _rank(rank, directory):
    """Every case in a process group of its own: a failure on one rank does not block the later ones."""
    torch.set_num_threads(4)
    results = {}
    for case in RANK_CASES:
        for expert_parallel in ("false", "true"):
            key = f"{case}-{expert_parallel}"
            dist.init_process_group(
                "gloo", init_method=f"file://{directory}/{key}", rank=rank, world_size=2,
                timeout=datetime.timedelta(seconds=60),
            )
            try:
                results[key] = _rank_case(case, expert_parallel)
            except Exception:
                results[key] = traceback.format_exc()
            finally:
                dist.destroy_process_group()
    torch.save(results, f"{directory}/{rank}.pt")


@pytest.fixture(scope="module")
def two_ranks(tmp_path_factory):
    directory = tmp_path_factory.mktemp("ranks")
    mp.spawn(_rank, args=(str(directory),), nprocs=2, join=True)
    return [torch.load(directory / f"{rank}.pt") for rank in (0, 1)]


@pytest.mark.parametrize("expert_parallel", ("false", "true"))
@pytest.mark.parametrize("case", RANK_CASES)
def test_two_ranks_solve_what_one_process_solves(case, expert_parallel, two_ranks):
    ranks = [results[f"{case}-{expert_parallel}"] for results in two_ranks]
    for result in ranks:
        assert not isinstance(result, str), result
    weights, writers, _ = _one_process(case)
    solved = {**ranks[0][1], **ranks[1][1]}
    assert writers and solved.keys() == writers.keys()
    for key, job in writers.items():
        for name in ("H", "cross", "energy"):
            assert relative_error(solved[key][name], job[name]) < 1e-5, (key, name)
    assert not _changed(ranks[0][0], ranks[1][0]) and not _changed(ranks[0][0], weights)


def test_cross_layer_validation_of_a_sparse_moe():
    """The collectors of its candidates wrap the ``experts_forward`` of one MLP inside each other."""
    weights, writers, leftovers = _one_process("rtn-existing")
    assert {name for _, name in writers} == {"self_attn.o_proj", "mlp.shared_expert.down_proj"} and leftovers == []
    assert _changed(weights, _run(_native(mlp="moe", seed=SEED), _config(mismatch="none"), SHARDED))


@pytest.mark.parametrize("algorithm", ("rtn", "gptq", "gptaq"))
def test_a_gated_shared_expert_is_solved_with_the_hessian_of_its_gated_features(algorithm):
    """It adds ``g * (W v)``, so the statistics of its target belong to the features ``g v``."""
    model, batches = _native(mlp="moe"), calibration_batches(windows=7)
    with _recorded_jobs(model) as jobs:
        _run(model, _config(algorithm, reference_scope="writers_stream"), batches)
    inputs, states = linear_inputs(model, batches), residual_states(model, batches)
    for layer in states:
        key = layer, "mlp.shared_expert.down_proj"
        assert jobs[key]["cross"] is not None
        assert relative_error(jobs[key]["H"], closed_form(inputs[key] * states[layer]["g"])[0]) < rtn_tests.EXACT


class _Interrupted(Exception):
    pass


@pytest.mark.parametrize("algorithm", ("gptq", "gptaq"))
def test_a_block_that_fails_leaves_nothing_on_the_model(algorithm):
    model = _native(mlp="moe")
    with patch.object(driver, "_solve_serial_group", side_effect=_Interrupted), pytest.raises(_Interrupted):
        _run(model, _config(algorithm, reference_scope="writers_stream"))
    assert _leftovers(model) == []


def test_a_configuration_refused_at_a_block_leaves_no_hooks(monkeypatch):
    monkeypatch.setenv("AQ_ABLATION_ARM", "S-U")
    model = _native(1)
    with pytest.raises(ValueError, match="radial projection needs a residual-target solve"):
        _run(model, _config(token_weight="radial"))
    assert _leftovers(model) == []


@pytest.mark.parametrize("reference", ("stream", "cache"))
@pytest.mark.parametrize("scope, read", [
    ("default", True), ("stream_and_readers", True), ("writers", False), ("writers_stream", False),
])
def test_reference_inputs_are_recorded_only_for_solves_that_read_them(scope, read, reference, monkeypatch):
    """Under the ``writers`` scopes everything but the writers is solved on shared inputs."""
    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference)
    recorded, real = set(), requant.FPInputsCache._cache_pre

    def record(self, module, args, name):
        if self.recording:
            recorded.add(name)
        return real(self, module, args, name)

    monkeypatch.setattr(requant.FPInputsCache, "_cache_pre", record)
    _run(_native(1), _config(reference_scope=scope))
    assert bool(recorded) == read, recorded


@pytest.mark.parametrize("arm", ("S-U", "S-UR"))
def test_the_stale_statistics_arms_count_their_jobs(arm, monkeypatch, caplog):
    monkeypatch.setenv("AQ_ABLATION_ARM", arm)
    model = _native()
    with caplog.at_level("INFO", logger="auto_quant"), _recorded_jobs(model) as jobs:
        _run(model, _config("gptq"))
    residual = sum(job["cross"] is not None for job in jobs.values())
    paired = sum(job["dXXT"] is not None for job in jobs.values())
    assert paired and bool(residual) == (arm == "S-UR") and paired + residual == len(jobs)
    total = re.findall(r"phase2 jobs: paired=(\d+) residual=(\d+) h_only=(\d+)", caplog.text)[-1]
    assert tuple(map(int, total)) == (paired, residual, 0)


def test_a_stopped_replay_keeps_nothing_alive(monkeypatch):
    """From Python 3.12 on, what it held stayed until the garbage collector ran."""
    model, stops, inputs, alive = _native(), [], [], []
    real = requant.StopAfterRecording.__init__
    monkeypatch.setattr(requant.StopAfterRecording, "__init__", lambda self: stops.append(self) or real(self))

    def before(_block, args, kwargs):
        alive.append(sum(reference() is not None for reference in inputs))
        inputs.append(weakref.ref(args[0] if args else kwargs["hidden_states"]))

    for block in model.model.layers:
        block.register_forward_pre_hook(before, with_kwargs=True)
    gc.collect()
    gc.disable()
    try:
        _run(model, _config())
    finally:
        gc.enable()
    assert sum(stop.stopped for stop in stops) > 8 and not any(alive)


# -- Solves and searches --


@pytest.mark.parametrize("algorithm", ("rtn", "gptq"))
def test_a_writer_moves_no_code_of_an_input_without_evidence(algorithm):
    """The square of a tiny feature underflows, its product with the residual does not: ``cross`` alone sees it."""
    def down_proj(**requant):
        model = _native(1)
        model.model.layers[0].mlp.up_proj.weight.data[3] *= 1e-30
        config = _config(algorithm, ignore_layers=("up_proj",), min_gain_eps=0.0, **requant)
        return _run(model, config)["model.layers.0.mlp.down_proj.weight"]

    refined, h_only = down_proj(reference_scope="writers_stream"), down_proj(mismatch="none")
    assert torch.equal(refined[:, 3], h_only[:, 3]) and not torch.equal(refined, h_only)


def test_a_strict_triton_backend_does_not_fall_back(monkeypatch):
    monkeypatch.setenv("AQ_GREEDY_BACKEND", "triton")
    with pytest.raises(RuntimeError, match="cannot run as a GPU kernel"):
        _run(_native(1), _config(mismatch="none"))


def test_the_chunk_estimate_covers_a_float64_solve():
    from test_requant_batch_parallel import _make_jobs

    jobs = _make_jobs(n=4, rows=32, cols=64, with_dxxt=True)
    for job in jobs:
        job.cfg = dataclasses.replace(job.cfg, strategy="parallel_greedy", solve_dtype="float64")
    estimate = requant._chunk_peak_bytes(jobs)
    with LiveTensorBytes() as memory:
        requant._run_requant_jobs_batched(jobs, device=torch.device("cpu"))
    assert memory.peak <= estimate


@pytest.mark.parametrize("chunk", (16, 1))
def test_the_clip_search_holds_one_chunk_of_candidates(chunk):
    """At most two float32 values per weight and candidate of the chunk, however many candidates there are."""
    from test_clip_scale_search_chunk import _fit

    weight = torch.randn(64, 2048, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    with LiveTensorBytes() as memory:
        _fit(weight, chunk=chunk, groupsize=32, grid=100, maxshrink=0.8)
    assert memory.peak < 8 * (chunk + 0.5) * weight.numel()


# -- Interfaces --


def test_options_added_to_a_released_configuration_are_keyword_only():
    params = ReQuantHParams(4, 2, "paired", None, 0.0, 0.2, "exact", 64)
    assert params.early_stop_consecutive_cols == 64 and params.compensation == 0.5
    added = (
        "compensation", "compensation_bound", "token_weight", "precision", "arithmetic", "reference_scope",
        "reader_weight", "dir_comp", "dir_comp_robust", "dir_comp_top_features", "dir_comp_chunk_features",
        "dir_comp_rounds", "dir_comp_refresh", "cross_layer_val", "cross_layer_val_tokens", "cross_layer_val_samples",
    )
    assert all(ReQuantHParams.__dataclass_fields__[name].kw_only for name in added)
    assert QuantConfig.__dataclass_fields__["clip_scale_search_dtype"].kw_only


@pytest.fixture(scope="module")
def refine_qk_checkpoint():
    path = Path(auto_quant.__file__).resolve().parents[1] / "scripts" / "refine_qk_checkpoint.py"
    spec = importlib.util.spec_from_file_location("refine_qk_checkpoint", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script.main


@pytest.mark.parametrize("mode, value, message", [
    ("independent", "1.5", "must be in [0, 1]"), ("alternating", "1", "applies to --mode independent"),
], ids=("range", "mode"))
def test_refine_qk_checkpoint_refuses_a_compensation_out_of_place(mode, value, message, refine_qk_checkpoint, capsys):
    with pytest.raises(SystemExit):
        refine_qk_checkpoint(["--mode", mode, "--fp-model", "fp", "--checkpoint", "ptq", "--compensation", value])
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("options, compensation", [((), 0.5), (("--compensation", "1"), 1.0)], ids=("default", "full"))
def test_refine_qk_checkpoint_solves_with_its_compensation(
    options, compensation, refine_qk_checkpoint, tmp_path, monkeypatch
):
    from test_qk_refinement_runner import _ptq_checkpoint, qkr

    fp, ptq, _ = _ptq_checkpoint(tmp_path)
    tokens = tmp_path / "tokens.pt"
    torch.save(torch.randint(3, 64, (4, 16), generator=torch.Generator().manual_seed(0)), tokens)
    solved, real = set(), qkr.requant_from_config

    def solve(*args, **kwargs):
        solved.update(requant.phase2_compensation(arg.compensation) for arg in args if hasattr(arg, "compensation"))
        return real(*args, **kwargs)

    monkeypatch.setattr(qkr, "requant_from_config", solve)
    refine_qk_checkpoint([
        "--mode", "independent", "--fp-model", str(fp), "--checkpoint", str(ptq), "--device", "cpu",
        "--calibration-file", str(tokens), "--n-samples", "4", "--seq-len", "16", *options,
    ])
    assert solved == {compensation}
