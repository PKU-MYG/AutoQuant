"""Block replay, configuration lifecycle, activation groups and offline refinement.

1. RTN + ReQuant statistics forwards replay a block with the context that was
   captured (the shared block replay), like the reference stream and the
   GPTQ family: identical inputs on both streams give ``dXXT = 0``.
2. A YAML / CLI configuration reaches the saved config and the driver whole;
   fields no driver implements are refused by name.
3. ``a_groupsize > 0`` quantizes per token and feature group, in calibration
   and evaluation alike.
4. Offline independent Q/K refinement scores against the statistics as
   collected (no cleared teacher column); plain GPTAQ leaves shared
   statistics alone.
"""
from __future__ import annotations

import copy
from collections import namedtuple
from decimal import Decimal, getcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import yaml

import test_requant_mismatch_policy as t
from auto_quant.algorithms.quantization.act import (
    ActQuantizer,
    ActQuantWrapper,
    check_act_quant_settings,
    configure_block_actquant,
    wrap_block_actquant,
)
from auto_quant.calibration import driver
from auto_quant.calibration import qk_refinement
from auto_quant.calibration.qk_refinement import QKRefineSettings
from auto_quant.config import (
    REQUANT_COMPENSATION,
    AutoQuantConfigurationError,
    ExperimentConfig,
    check_quant_config_supported,
    resolve_requant_policy,
)
from auto_quant.kernels.gptaq import GPTAQ
from auto_quant.kernels.gptq import GPTQ
from auto_quant.kernels.qk_refine import QKSide
from auto_quant.kernels.quant_primitives import WeightQuantizer
from auto_quant.kernels.requant import GPTQReQuant, ReQuantConfig, requant_from_config, requant_layer
from auto_quant.modeling.block_replay import isolate_mutable_context, run_block

D = 16
CPU = torch.device("cpu")
ALGORITHMS = ("rtn", "gptq", "gptaq")


# -- 1. block replay --------------------------------------------------------------------


class _Cache:
    """A ``past_key_values``-like object a block appends to."""

    def __init__(self):
        self.items = []


class _ReplayBlock(nn.Module):
    """One projection (so both streams feed it the same input at A16) and a context-dependent forward."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(D, D, bias=False)
        self.seen = []


class _CachePositionBlock(_ReplayBlock):
    def forward(self, h, cache_position=None, **kwargs):
        self.seen.append((cache_position is not None, tuple(sorted(kwargs))))
        if cache_position is not None:
            h = h * (cache_position.view(1, -1, 1) + 1) * 0.25
        return h + self.proj(h)


class _StrictBlock(_ReplayBlock):
    """Accepts the hidden states and an attention mask, nothing else."""

    def forward(self, h, attention_mask):
        self.seen.append(tuple(attention_mask.shape))
        return h + self.proj(h * attention_mask)


class _PositionalBlock(_ReplayBlock):
    """Context passed positionally: a per-window tensor and a plain flag."""

    def forward(self, h, gain, flag):
        self.seen.append((tuple(gain.shape), flag))
        return h + self.proj(h * gain) * (2.0 if flag else 1.0)


class _CacheBlock(_ReplayBlock):
    """Reads and appends to a mutable cache: a leaked append changes the next replay."""

    def forward(self, h, past_key_values=None, use_cache=False, **kwargs):
        self.seen.append((len(past_key_values.items), use_cache))
        h = h * (1.0 + len(past_key_values.items))
        past_key_values.items.append(1)
        return h + self.proj(h)


class _ReplayModel(nn.Module):
    def __init__(self, block, seed=1):
        super().__init__()
        torch.manual_seed(seed)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(32, D)
        self.model.layers = nn.ModuleList([block])
        self.lm_head = nn.Linear(D, 32, bias=False)
        self.config = SimpleNamespace(hidden_size=D, num_attention_heads=4, use_cache=False)
        self.kind = type(block)  # the layer itself is wrapped while its inputs are captured

    def forward(self, input_ids, **kwargs):
        h = self.model.embed_tokens(input_ids)
        block = self.model.layers[0]
        batch, seq = input_ids.shape
        pos = torch.arange(seq)
        if issubclass(self.kind, _CachePositionBlock):
            out = block(h, cache_position=pos, position_ids=pos[None])
        elif issubclass(self.kind, _StrictBlock):
            out = block(h, attention_mask=torch.linspace(0.5, 1.5, batch * seq).view(batch, seq, 1))
        elif issubclass(self.kind, _PositionalBlock):
            out = block(h, torch.linspace(1.0, 2.0, batch).view(batch, 1, 1), True)
        else:
            out = block(h, past_key_values=_Cache(), use_cache=True)
        return self.lm_head(out)


def _replay(block_cls, algorithm, *, a_bits=16, sizes=(2, 2)):
    torch.manual_seed(3)
    block = block_cls()
    model = _ReplayModel(block)
    tokens = torch.randint(0, 32, (sum(sizes), t.T), generator=torch.Generator().manual_seed(4))
    batches, at = [], 0
    for size in sizes:
        batches.append(tokens[at:at + size])
        at += size
    res = t._run_toy(t._toy_config(algorithm, a_bits=a_bits), model=model, batches=batches)
    return block, res


BLOCKS = (_CachePositionBlock, _StrictBlock, _PositionalBlock, _CacheBlock)


@pytest.mark.parametrize("block_cls", BLOCKS, ids=lambda c: c.__name__.strip("_"))
@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("sizes", ((2, 2), (3, 1)), ids=("even", "uneven"))
def test_identical_streams_give_a_zero_cross_term_whatever_the_block_needs(block_cls, algorithm, sizes):
    """A16, one projection: the reference and the quantized stream feed it the same input.

    Any nonzero ``dXXT`` then comes from replaying the block with a different
    context on the two streams (the RTN statistics forward used to drop
    everything but three keyword arguments).
    """
    block, res = _replay(block_cls, algorithm, sizes=sizes)
    job = res.jobs[0]
    assert job.dxxt is not None and float(job.dxxt.abs().max()) == 0.0
    assert len(block.seen) >= 3  # capture aside: reference, statistics and propagation forwards
    if block_cls is _CachePositionBlock:
        assert all(seen == (True, ("position_ids",)) for seen in block.seen)
    elif block_cls is _CacheBlock:
        # Every replay starts from the captured (empty) cache, whatever ran before it.
        assert all(seen == (0, True) for seen in block.seen)
    elif block_cls is _PositionalBlock:
        assert all(flag is True for _shape, flag in block.seen)
        assert {shape[0] for shape, _flag in block.seen} <= set(sizes)  # resized for the short batch
    else:
        assert {shape[0] for shape in block.seen} <= set(sizes)


@pytest.mark.parametrize("block_cls", BLOCKS, ids=lambda c: c.__name__.strip("_"))
@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_a_real_input_mismatch_still_shows_in_the_cross_term(block_cls, algorithm):
    """Control: with A4 the quantized stream's input differs, and the statistic says so."""
    _, res = _replay(block_cls, algorithm, a_bits=4)
    assert float(res.jobs[0].dxxt.abs().max()) > 1e-4


@pytest.mark.parametrize("reference", ("stream", "cache"))
@pytest.mark.parametrize("block_cls", BLOCKS, ids=lambda c: c.__name__.strip("_"))
def test_rtn_streamed_and_cached_references_replay_the_same_context(reference, block_cls, monkeypatch):
    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference)
    _, res = _replay(block_cls, "rtn", sizes=(3, 1))
    assert float(res.jobs[0].dxxt.abs().max()) == 0.0
    _, res = _replay(block_cls, "rtn", a_bits=4, sizes=(3, 1))
    assert float(res.jobs[0].dxxt.abs().max()) > 1e-4


def test_rtn_and_gptq_see_the_same_statistics_of_a_context_dependent_block():
    """One projection: RTN's first-group statistics equal the GPTQ family's, bit for bit at A4 too."""
    for a_bits in (16, 4):
        rtn = _replay(_CachePositionBlock, "rtn", a_bits=a_bits)[1].jobs[0].dxxt
        gptq = _replay(_CachePositionBlock, "gptq", a_bits=a_bits)[1].jobs[0].dxxt
        assert torch.allclose(rtn, gptq, rtol=1e-6, atol=1e-7)


def test_mutable_context_is_isolated_per_replay_and_tensors_are_shared():
    Pair = namedtuple("Pair", "a b")
    tensor, cache = torch.ones(2), _Cache()
    value = {"t": tensor, "c": cache, "n": [1, (tensor, cache)], "p": Pair(tensor, "x"), "s": None, "f": 1.5}
    out = isolate_mutable_context(value)
    assert out is not value and out["t"] is tensor and out["n"][1][0] is tensor
    assert out["c"] is not cache and out["n"][1][1] is not cache and out["n"] is not value["n"]
    assert isinstance(out["p"], Pair) and out["p"].a is tensor and out["s"] is None and out["f"] == 1.5
    out["c"].items.append(1)
    assert cache.items == []

    class Uncopyable:
        def __deepcopy__(self, memo):
            raise RuntimeError("no copies")

    lock = Uncopyable()
    assert isolate_mutable_context((lock,))[0] is lock  # replayed by reference

    block = _CacheBlock()
    kwargs = {"past_key_values": cache, "use_cache": True}
    first = run_block(block, torch.ones(1, 2, D), (), kwargs, CPU)
    second = run_block(block, torch.ones(1, 2, D), (), kwargs, CPU)
    assert torch.equal(first, second) and cache.items == [] and block.seen == [(0, True), (0, True)]


def test_requant_layer_passes_only_context_the_caller_has():
    """The legacy entry (no replay callback) never injects a keyword a strict block does not take."""

    class Strict(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(2, 1, bias=False)

        def forward(self, x, attention_mask):
            return self.proj(x * attention_mask)

    block = Strict()
    grid = WeightQuantizer()
    grid.configure(4, perchannel=True, sym=True, clip_scale_search=False)
    grid.find_params(block.proj.weight.data)
    W = block.proj.weight.data.clone()
    block.proj.weight.data = grid.fake_quantize(W)[0]
    args = SimpleNamespace(requant_sweeps=2, requant_candidates=2, requant_min_gain_eps=0.2,
                           solve_intra_parallel=1)
    out = requant_layer(block, {"proj": block.proj}, [["proj"]], 0, {"model.layers.0.proj": grid},
                        {"model.layers.0.proj": W}, torch.randn(4, 3, 2), torch.ones(1, 3, 1), None, None, args, CPU)
    assert out["h_only"] == 1


def test_a_failing_statistics_forward_leaves_no_hooks_behind():
    class Failing(_ReplayBlock):
        calls = 0

        def forward(self, h, **kwargs):
            type(self).calls += 1
            if type(self).calls == 6:
                raise RuntimeError("boom")
            return h + self.proj(h)

    block = Failing()

    class Model(_ReplayModel):
        def forward(self, input_ids, **kwargs):
            return self.lm_head(self.model.layers[0](self.model.embed_tokens(input_ids)))

    model = Model(block)
    tokens = torch.randint(0, 32, (4, t.T), generator=torch.Generator().manual_seed(4))
    with pytest.raises(RuntimeError, match="boom"):
        t._run_toy(t._toy_config("rtn", a_bits=4), model=model, batches=[tokens[:2], tokens[2:]])
    assert not block.proj._forward_hooks and not block.proj._forward_pre_hooks
    assert isinstance(block.proj, nn.Linear)  # the activation wrapper is gone too


# -- 2. configuration lifecycle ---------------------------------------------------------

SEVEN = dict(damp_percent=0.05, block_size=64, static_groups=True, ignore_layers=["mlp.gate"],
             quant_lm_head=True, a_groupsize=128, layer_config={"mlp.gate": {"bits": 8}})
FIVE = {k: v for k, v in SEVEN.items() if k not in ("quant_lm_head", "layer_config")}


def _preset(tmp_path, quant, **top):
    path = tmp_path / "preset.yaml"
    path.write_text(yaml.safe_dump(dict(pretrained_model="model", output_dir="out", quant=quant, **top)))
    return str(path)


def test_yaml_fields_without_a_cli_option_reach_the_saved_and_the_executed_config(tmp_path):
    """The five implemented fields of the reported seven: saved config, driver config, round trip."""
    cli = t._load_cli()
    path = _preset(tmp_path, dict(algorithm="gptq", use_requant=True, **FIVE))
    args = t._cli_args(cli, "--config", path)
    saved, executed = cli._experiment_from_args(args).quant, cli._build_standalone_quant_config(args)
    for name, value in FIVE.items():
        assert getattr(saved, name) == value, name
        assert getattr(executed, name) == value, name
    out = tmp_path / "config.yaml"
    cli._experiment_from_args(args).save(str(out))
    again = cli._build_standalone_quant_config(t._cli_args(cli, "--config", str(out)))
    assert again.asdict() == executed.asdict()  # a saved config reproduces the executed one
    # What the run summary records is the executed configuration.
    assert all(executed.asdict()[name] == value for name, value in FIVE.items())
    assert driver._config_fingerprint(executed) != driver._config_fingerprint(
        cli._build_standalone_quant_config(t._cli_args(cli, "--algorithm", "gptq", "--requant")))


@pytest.mark.parametrize("field, value", [("quant_lm_head", True), ("layer_config", {"mlp.gate": {"bits": 8}})])
def test_fields_no_driver_implements_are_refused_by_name(tmp_path, field, value):
    cli = t._load_cli()
    path = _preset(tmp_path, dict(algorithm="gptq", use_requant=True, **{field: value}))
    with pytest.raises(AutoQuantConfigurationError, match=f"quant.{field}"):
        cli._build_standalone_quant_config(t._cli_args(cli, "--config", path))
    # The Python API refuses it too, before the model is touched.
    for algorithm in ALGORITHMS:
        config = t._toy_config(algorithm)
        setattr(config, field, value)
        model = t._build(T=t.T, n_layers=1, seed=5)
        before = copy.deepcopy(model.state_dict())
        with pytest.raises(AutoQuantConfigurationError, match=f"quant.{field}"):
            t._run_toy(config, model=model)
        assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_precedence_is_cli_then_yaml_then_defaults(tmp_path):
    cli = t._load_cli()
    path = _preset(tmp_path, dict(algorithm="gptq", use_requant=True, **FIVE))
    args = t._cli_args(cli, "--config", path, "--damp-percent", "0.2", "--block-size", "32", "--no-static-groups",
                       "--ignore-layers", "--a-groupsize", "-1")
    quant = cli._build_standalone_quant_config(args)
    assert (quant.damp_percent, quant.block_size, quant.static_groups, quant.a_groupsize) == (0.2, 32, False, -1)
    assert tuple(quant.ignore_layers) == ()  # the bare option clears the preset's list
    plain = cli._build_standalone_quant_config(t._cli_args(cli, "--algorithm", "gptq"))
    assert (plain.damp_percent, plain.block_size, plain.static_groups, plain.a_groupsize) == (0.01, 128, False, -1)
    assert tuple(plain.ignore_layers) == () and plain.layer_config == {} and plain.quant_lm_head is False
    named = cli._build_standalone_quant_config(
        t._cli_args(cli, "--algorithm", "gptq", "--ignore-layers", "mlp.gate", "lm_head", "--static-groups"))
    assert tuple(named.ignore_layers) == ("mlp.gate", "lm_head") and named.static_groups is True


def test_zero_false_null_and_nested_values_survive(tmp_path):
    cli = t._load_cli()
    quant = dict(
        algorithm="gptaq", use_requant=True, alpha=0.0, a_bits=8, a_asym=False, act_order=False, clip_scale_search=False,
        requant=dict(num_sweeps=0, min_gain_eps=0.0, calib_act_quant=False, lambda_anchor=0.0,
                     early_stop_consecutive_cols=0, mismatch="none", threshold="exact",
                     qk=dict(proj_weight=0.0, topk=None, proposal_budget=0)),
        rotation=dict(enabled=False, tie_gating=False, spinquant_r1=False),
    )
    path = _preset(tmp_path, quant, device=None, dataset_root=None, eval_ppl=False)
    raw = ExperimentConfig.load(path)
    args = t._cli_args(cli, "--config", path)
    resolved = cli._experiment_from_args(args)
    want, got = raw.asdict(), resolved.asdict()
    for section in ("quant", "calibration"):
        assert got[section] == want[section], {
            k: (want[section][k], got[section].get(k)) for k in want[section] if want[section][k] != got[section].get(k)
        }
    assert (got["device"], got["dataset_root"], got["eval_ppl"]) == (None, None, False)
    executed = cli._build_standalone_quant_config(args)
    assert executed.alpha == 0.0 and executed.a_asym is False and executed.requant.num_sweeps == 0
    assert executed.requant.calib_act_quant is False and executed.rotation.tie_gating is False


def test_activation_symmetry_can_be_selected_on_the_command_line():
    cli = t._load_cli()
    assert cli._build_standalone_quant_config(t._cli_args(cli)).a_asym is True
    assert cli._build_standalone_quant_config(t._cli_args(cli, "--a-asym")).a_asym is True
    assert cli._build_standalone_quant_config(t._cli_args(cli, "--no-a-asym")).a_asym is False
    assert cli._experiment_from_args(t._cli_args(cli, "--no-a-asym")).quant.a_asym is False
    assert cli._build_standalone_quant_config(t._cli_args(cli)).requant.lambda_anchor == 0.0


@pytest.mark.parametrize("field, value, message", [
    ("a_groupsize", 0, "quant.a_groupsize"),
    ("a_groupsize", -4, "quant.a_groupsize"),
    ("damp_percent", 0.0, "quant.damp_percent"),
    ("damp_percent", 1.5, "quant.damp_percent"),
    ("block_size", 0, "quant.block_size"),
    ("ignore_layers", "mlp.gate", "quant.ignore_layers"),
])
def test_values_the_solvers_cannot_use_are_refused_by_name(field, value, message):
    config = t._toy_config("gptq")
    setattr(config, field, value)
    with pytest.raises(AutoQuantConfigurationError, match=message):
        check_quant_config_supported(config)
    check_quant_config_supported(t._toy_config("gptq"))
    # RTN has no Hessian solve: its damping / block size are not read, so not judged.
    rtn = t._toy_config("rtn")
    rtn.damp_percent, rtn.block_size = 0.0, 0
    check_quant_config_supported(rtn)


@pytest.mark.parametrize("use_requant", (False, True))
def test_solver_fields_reach_the_gptq_solve(tmp_path, use_requant):
    """``damp_percent`` / ``block_size`` / ``static_groups`` as the solver receives them."""
    cli = t._load_cli()
    path = _preset(tmp_path, dict(algorithm="gptq", use_requant=use_requant, bits=4, group_size=4, act_order=True,
                                  damp_percent=0.05, block_size=3, static_groups=True, clip_scale_search=False))
    config = cli._build_standalone_quant_config(t._cli_args(cli, "--config", path))
    seen = []
    cls = GPTQReQuant if use_requant else GPTQ
    real = cls.fasterquant

    def spy(self, *args, **kwargs):
        seen.append({k: kwargs.get(k) for k in ("blocksize", "percdamp", "static_groups", "groupsize")})
        return real(self, *args, **kwargs)

    with patch.object(cls, "fasterquant", spy), \
            patch.object(driver, "_execute_gptq_phase1_shape_batched", lambda *a, **k: False):
        t._run_toy(config, n_layers=1)
    assert seen and all(call == dict(blocksize=3, percdamp=0.05, static_groups=True, groupsize=4) for call in seen)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_ignored_layers_stay_in_full_precision(tmp_path, algorithm):
    cli = t._load_cli()
    path = _preset(tmp_path, dict(algorithm=algorithm, use_requant=True, bits=4, clip_scale_search=False,
                                  rotation=dict(enabled=False), ignore_layers=["in_proj_z"]))
    config = cli._build_standalone_quant_config(t._cli_args(cli, "--config", path))
    model = t._build(T=t.T, n_layers=1, seed=5)
    before = copy.deepcopy(model.state_dict())
    run = t._run_toy(config, model=model)
    after = run.model.state_dict()
    kept = [k for k in after if "in_proj_z" in k]
    assert kept and all(torch.equal(after[k], before[k]) for k in kept)
    assert any(not torch.equal(after[k], before[k]) for k in after if "in_proj_qkv" in k)
    assert run.jobs and all("in_proj_z" not in job.name for job in run.jobs)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_activation_group_size_reaches_calibration(tmp_path, algorithm):
    cli = t._load_cli()

    def run(groupsize):
        path = _preset(tmp_path, dict(algorithm=algorithm, use_requant=True, bits=4, clip_scale_search=False,
                                      a_bits=4, a_groupsize=groupsize))
        config = cli._build_standalone_quant_config(t._cli_args(cli, "--config", path))
        seen, real = [], ActQuantizer.configure

        def spy(self, bits, groupsize=-1, **kwargs):
            seen.append(groupsize)
            return real(self, bits, groupsize=groupsize, **kwargs)

        with patch.object(ActQuantizer, "configure", spy):
            model = t._run_toy(config, n_layers=1).model
        return model, seen

    grouped, seen = run(4)
    assert seen and set(seen) == {4}
    per_token, seen = run(-1)
    assert set(seen) == {-1}
    assert not t._same_weights(grouped, per_token)  # the statistics saw other activations


# -- 3. activation feature groups -------------------------------------------------------


def _act(x, groupsize, *, sym, bits=4, clip=1.0):
    quantizer = ActQuantizer()
    quantizer.configure(bits=bits, groupsize=groupsize, sym=sym, clip_ratio=clip)
    quantizer.find_params(x)
    out = quantizer(x)
    return out, quantizer


def _independent_groups(x, groupsize, *, sym, bits=4, clip=1.0):
    """Each feature group quantized on its own by the per-token quantizer."""
    return torch.cat([_act(part, -1, sym=sym, bits=bits, clip=clip)[0] for part in x.split(groupsize, dim=-1)], dim=-1)


@pytest.mark.parametrize("sym", (False, True))
def test_the_reported_group_example_is_quantized_per_group(sym):
    """Small and large features in one token: a shared range erases the small group."""
    x = torch.tensor([[[0.01, 0.03, 0.05, 0.1, 1.0, 2.0, 5.0, 100.0]]])
    per_token, grouped = _act(x, -1, sym=sym)[0], _act(x, 4, sym=sym)[0]
    assert torch.equal(per_token[..., :4], torch.zeros(1, 1, 4))  # the defect: groups were ignored
    assert torch.equal(grouped, _independent_groups(x, 4, sym=sym))
    assert float(grouped[..., 3]) == pytest.approx(0.1) and bool((grouped[..., :4] > 0).all())


@pytest.mark.parametrize("sym", (False, True))
@pytest.mark.parametrize("width, groupsize", [(12, 4), (10, 4), (7, 3), (5, 1), (6, 6), (6, 64)])
@pytest.mark.parametrize("clip", (1.0, 0.9))
def test_group_quantization_equals_independent_per_group_quantization(sym, width, groupsize, clip):
    """Divisible and non-divisible widths (the last group is shorter), every clip ratio."""
    x = torch.randn(3, 5, width, generator=torch.Generator().manual_seed(width + groupsize))
    x[0, 0] = 0.0                      # an all-zero token: every group is empty
    x[1, 1, :groupsize] = 0.0          # one all-zero group
    x[2, 2, :groupsize] = 3.0          # one constant group
    x[2, 3, -1] = 50.0                 # an outlier in the last (possibly short) group
    out, quantizer = _act(x, groupsize, sym=sym, clip=clip)
    assert torch.equal(out, _independent_groups(x, groupsize, sym=sym, clip=clip))
    assert tuple(quantizer.scale.shape) == tuple(x.shape) and bool(torch.isfinite(out).all())
    assert torch.equal(out[0, 0], torch.zeros(width)) and torch.equal(out[1, 1, :groupsize], torch.zeros(min(groupsize, width)))
    if groupsize >= width:
        assert torch.equal(out, _act(x, -1, sym=sym, clip=clip)[0])  # one group is per token


def test_per_token_quantization_is_unchanged_and_groups_differ_from_it():
    x = torch.randn(2, 4, 12, generator=torch.Generator().manual_seed(0)) * torch.logspace(-2, 2, 12)
    for sym in (False, True):
        token = _act(x, -1, sym=sym)[0]
        # The per-token rule written out: one range over the whole feature vector.
        flat = x.reshape(-1, 12)
        lo, hi = flat.amin(1).clamp(max=0), flat.amax(1).clamp(min=0)
        maxq = 2 ** 3 - 1 if sym else 2 ** 4 - 1
        if sym:
            scale = (torch.maximum(lo.abs(), hi) / maxq).unsqueeze(1)
            want = torch.clamp(torch.round(flat / scale), -(maxq + 1), maxq) * scale
        else:
            scale = ((hi - lo) / maxq).unsqueeze(1)
            zero = torch.round(-lo.unsqueeze(1) / scale)
            want = (torch.clamp(torch.round(flat / scale) + zero, 0, maxq) - zero) * scale
        assert torch.allclose(token.reshape(-1, 12), want, rtol=1e-6, atol=1e-7)
        assert not torch.equal(_act(x, 4, sym=sym)[0], token)
        # Smaller groups track their own range: the error cannot grow.
        assert float((_act(x, 4, sym=sym)[0] - x).pow(2).sum()) < float((token - x).pow(2).sum())


@pytest.mark.parametrize("a_asym", (True, False))
def test_calibration_and_evaluation_wrappers_use_the_same_groups(a_asym):
    """One quantizer serves both: the configured block and the restored inference wrappers agree."""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 8) * torch.logspace(-1, 1, 8)

    def block():
        torch.manual_seed(1)
        module = nn.Module()
        module.proj = nn.Linear(8, 4, bias=False)
        return module

    calibration = block()
    wrap_block_actquant(calibration)
    configure_block_actquant(calibration, a_bits=4, a_asym=a_asym, a_clip_ratio=0.9, a_groupsize=4)
    evaluation = block()
    wrap_block_actquant(evaluation)
    settings = SimpleNamespace(a_bits=4, a_asym=a_asym, a_clip_ratio=0.9, a_groupsize=4)
    configure_block_actquant(evaluation, a_bits=settings.a_bits, a_asym=settings.a_asym,
                             a_clip_ratio=settings.a_clip_ratio, a_groupsize=settings.a_groupsize)
    assert isinstance(calibration.proj, ActQuantWrapper) and calibration.proj.quantizer.groupsize == 4
    assert torch.equal(calibration.proj(x), evaluation.proj(x))
    want = calibration.proj.module(_independent_groups(x, 4, sym=not a_asym, clip=0.9))
    assert torch.equal(calibration.proj(x), want)


@pytest.mark.parametrize("groupsize", (0, -2, -128))
def test_invalid_group_sizes_are_refused_before_any_wrapping(groupsize):
    with pytest.raises(ValueError, match="a_groupsize"):
        check_act_quant_settings(a_clip_ratio=0.9, a_bits=4, a_groupsize=groupsize)
    with pytest.raises(ValueError, match="a_groupsize"):
        ActQuantizer().configure(bits=4, groupsize=groupsize)
    for algorithm in ALGORITHMS:
        config = t._toy_config(algorithm, a_bits=4)
        config.a_groupsize = groupsize
        model = t._build(T=t.T, n_layers=1, seed=5)
        with pytest.raises((ValueError, AutoQuantConfigurationError), match="a_groupsize"):
            t._run_toy(config, model=model)
        assert not any(isinstance(m, ActQuantWrapper) for m in model.modules())


# -- 4. offline refinement and shared statistics ----------------------------------------


def _offline_counterexample(first=1.49, **settings):
    """``W = [first, 7]``, ``X = [1, -0.03]``, ``U = [0.927, 0]``, codes ``[1, 7]`` on the unit grid."""
    W = torch.tensor([[first, 7.0]])
    u = torch.tensor([[0.927], [0.0]])
    x = torch.tensor([[1.0], [-0.03]])
    H, C = 2 * u @ u.T, 2 * (x - u) @ u.T
    side = QKSide(W_int=torch.tensor([[1.0, 7.0]]), scale=torch.ones(1, 2), zero=torch.zeros(1, 2),
                  n_heads=1, head_dim=1)
    options = dict(mode="independent", rounds=4, radius=2, min_gain_eps=0.2, act_order=False)
    options.update(settings)

    def loss(codes):
        # The paired objective: the reference output ``W X`` against ``codes U``.
        return float(2 * ((W.double() @ x.double() - codes.double() @ u.double()) ** 2))

    return SimpleNamespace(W=W, H=H, C=C, side=side, settings=QKRefineSettings(**options), loss=loss)


@pytest.mark.parametrize("act_order", (False, True))
def test_offline_independent_refinement_keeps_the_teacher_column_of_a_dead_channel(act_order):
    """Before: the helper cleared ``W[:, 1]`` and ``dXXT[:, 1]`` and returned ``[2, 0]``."""
    fx = _offline_counterexample(act_order=act_order)
    H, C = fx.H.clone(), fx.C.clone()
    before = fx.loss(fx.side.W_int)
    assert before == pytest.approx(0.249218, abs=2e-6)
    moved = qk_refinement._independent_requant(fx.side, fx.W, fx.H, fx.C, (-8, 7), fx.settings)
    assert moved == 0 and fx.side.W_int.tolist() == [[1.0, 7.0]]
    assert fx.loss(fx.side.W_int) == before
    assert torch.equal(fx.H, H) and torch.equal(fx.C, C)  # shared by the q and k solves: untouched
    assert fx.loss(torch.tensor([[2.0, 0.0]])) == pytest.approx(0.658952, abs=2e-6)  # what it used to return


@pytest.mark.parametrize("act_order", (False, True))
def test_offline_independent_refinement_still_moves_a_live_coordinate(act_order):
    fx = _offline_counterexample(first=3.4, act_order=act_order)
    before = fx.loss(fx.side.W_int)
    moved = qk_refinement._independent_requant(fx.side, fx.W, fx.H, fx.C, (-8, 7), fx.settings)
    assert moved == 1 and fx.side.W_int.tolist() == [[3.0, 7.0]]  # the dead channel keeps its code
    assert fx.loss(fx.side.W_int) < 0.2 * before


def test_offline_refinement_has_no_coefficient_option():
    """``beta`` is gone from the offline path: the settings, the kernel config, the solve and both scripts."""
    with pytest.raises(TypeError, match="beta"):
        QKRefineSettings(mode="independent", beta=0.3)
    with pytest.raises(TypeError, match="beta"):
        ReQuantConfig(num_sweeps=1, beta=0.25)
    assert not hasattr(QKRefineSettings(), "beta") and not hasattr(ReQuantConfig(num_sweeps=1), "beta")
    seen = []
    real = qk_refinement.requant_from_config

    def spy(*args, **kwargs):
        seen.append((hasattr(args[9], "beta"), args[6]))
        return real(*args, **kwargs)

    with patch.object(qk_refinement, "requant_from_config", spy):
        fx = _offline_counterexample()
        qk_refinement._independent_requant(fx.side, fx.W, fx.H, fx.C, (-8, 7), QKRefineSettings(mode="independent"))
    # The solve receives the statistic as collected and no coefficient; it applies the fixed
    # compensation (``REQUANT_COMPENSATION``) itself, like every Phase-2 solve.
    assert len(seen) == 1 and seen[0][0] is False and torch.equal(seen[0][1], fx.C)
    for script in ("refine_qk_checkpoint.py", "bench_requant_strategies.py"):
        text = (Path(__file__).parents[1] / "scripts" / script).read_text()
        assert '"--beta"' not in text, script


def test_offline_refinement_scores_stored_weights_of_a_low_precision_checkpoint():
    """A bfloat16 checkpoint: the result decodes to what the saved tensor will hold."""
    g = torch.Generator().manual_seed(0)
    W = torch.randn(4, 6, generator=g).to(torch.bfloat16).float()
    X = torch.randn(32, 6, generator=g)
    U = X + 0.2 * torch.randn(32, 6, generator=g)
    H, C = (2 / 32) * U.T @ U, (2 / 32) * (X - U).T @ U
    scale = (W.abs().amax(1, keepdim=True) / 7).expand_as(W).contiguous()
    codes = torch.clamp(torch.round(W / scale), -8, 7)
    side = QKSide(W_int=codes.clone(), scale=scale, zero=torch.zeros_like(W), n_heads=4, head_dim=1,
                  storage_dtype=torch.bfloat16)

    def loss(weight):
        return 2 * ((X.double() @ W.double().T - U.double() @ weight.double().T) ** 2).mean(0)

    start = side.dequant(torch.float32)
    qk_refinement._independent_requant(side, W, H, C, (-8, 7),
                                       QKRefineSettings(mode="independent", min_gain_eps=0.0, act_order=False))
    final = side.dequant(torch.float32)
    assert torch.equal(final, final.to(torch.bfloat16).float())
    assert bool((loss(final) <= loss(start) * (1 + 1e-5)).all())


def _gptaq_pair(underflow):
    """Two plain GPTAQ linears sharing one ``H`` / ``dXXT`` with a channel that has no curvature."""
    g = torch.Generator().manual_seed(0)
    d = 5
    X = torch.randn(40, d, generator=g)
    U = X + 0.2 * torch.randn(40, d, generator=g)
    U[:, 2] = 0.0
    H, C = (2 / 40) * U.T @ U, (2 / 40) * (X - U).T @ U
    if underflow:
        # float32 underflow: the diagonal is zero while cross terms of the tiny channel survive.
        C[:, 2] = 1e-20
    solvers = []
    for _ in range(2):
        solver = GPTAQ(nn.Linear(d, 3, bias=False))
        solver.quantizer = WeightQuantizer()
        solver.quantizer.configure(4, perchannel=True, sym=True, clip_scale_search=False)
        solver.H, solver.dXXT, solver.nsamples = H, C, 40
        solvers.append(solver)
    return solvers, H, C


@pytest.mark.parametrize("underflow", (False, True))
@pytest.mark.parametrize("act_order", (False, True))
def test_plain_gptaq_never_writes_into_statistics_its_siblings_share(underflow, act_order):
    solvers, H, C = _gptaq_pair(underflow)
    H0, C0 = H.clone(), C.clone()
    solvers[0].fasterquant(actorder=act_order)
    assert torch.equal(H, H0) and torch.equal(C, C0)
    assert solvers[1].dXXT is C and torch.equal(solvers[1].dXXT, C0)  # the sibling's view is intact
    solvers[1].fasterquant(actorder=act_order)
    assert torch.equal(C, C0)
    assert all(bool(torch.isfinite(s.layer.weight).all()) for s in solvers)


def test_shared_statistics_are_not_copied_when_nothing_has_to_change():
    """No unconditional copy of ``dXXT``: the common case reads the shared tensor."""
    solvers, _H, C = _gptaq_pair(underflow=False)
    clones = []
    real = torch.Tensor.clone

    def spy(self, *args, **kwargs):
        if self is C:
            clones.append(1)
        return real(self, *args, **kwargs)

    with patch.object(torch.Tensor, "clone", spy):
        solvers[0].fasterquant()
    assert not clones


# -- a direction with subnormal curvature -----------------------------------------------


def test_a_subnormal_curvature_direction_is_moved_as_a_high_precision_oracle_says():
    """No cutoff on tiny Hessian diagonals: this one has a genuine (tiny) gain, and takes it.

    ``w = [0.051, 0.051]``, ``U = [1, u]``, ``X = [1, 0.25]`` with ``u = 1e-21``,
    grid step 0.01, codes ``[6, 5]``, compensated paired target ``w X``: the
    statistic is collected for the reference input ``X_ref = U + (X - U) / c``
    (``c = REQUANT_COMPENSATION``), so the solve fits exactly ``w X``. With 55
    decimal digits the loss falls by about ``3e-25`` when the second code goes
    5 -> 7, and 7 is the best code of the grid. ``H[1, 1] = 2 u^2`` is subnormal
    in float32.
    """
    getcontext().prec = 55
    u = Decimal("1e-21")
    target = Decimal("0.051") * (1 + Decimal("0.25"))

    def exact(z):
        return 2 * (target - Decimal("0.06") - Decimal("0.01") * z * u) ** 2

    assert Decimal("-4e-25") < exact(7) - exact(5) < Decimal("-2e-25")
    assert min(range(-8, 8), key=exact) == 7
    W = torch.tensor([[0.051, 0.051]])
    U = torch.tensor([[1.0], [1e-21]])
    X = torch.tensor([[1.0], [0.25]])  # the compensated input: the solve fits w X
    X_ref = U + (X - U) / REQUANT_COMPENSATION
    H, C = 2 * U @ U.T, 2 * (X_ref - U) @ U.T
    assert torch.equal(REQUANT_COMPENSATION * C, 2 * (X - U) @ U.T)  # exact: a power-of-two scale
    assert 0.0 < float(H[1, 1]) < float(torch.finfo(torch.float32).tiny)  # subnormal, not zero
    for strategy in ("cyclic", "parallel_greedy"):
        for eps, want in ((0.0, [6.0, 7.0]), (0.2, [6.0, 5.0])):
            cfg = ReQuantConfig(num_sweeps=4, num_candidates=2, min_gain_eps=eps, strategy=strategy)
            codes = torch.tensor([[6.0, 5.0]])
            Q, Z, _ = requant_from_config(W.clone(), codes * 0.01, codes.clone(), torch.full((1, 2), 0.01),
                                          torch.zeros(1, 2), H, C, -8, 7, cfg)
            # Any strict decrease is taken at a zero margin; a 3e-25 gain is below any relative one.
            assert Z.tolist() == [want] and bool(torch.isfinite(Q).all()), (strategy, eps, Z)


# -- effective fingerprint of H-only and paired runs with the joint Q/K solver -----------


@pytest.mark.parametrize("algorithm", ("gptq", "gptaq"))
def test_an_unread_option_does_not_separate_h_only_runs_with_joint_qk_refinement(algorithm):
    """``qk.mode=alternating`` with H-only ordinary ReQuant: nothing reads ``threshold``.

    Without a paired statistic the exact and the surrogate margin are one rule.
    Checked on the result first (bit-identical weights for either
    ``threshold``, other weights with ``mismatch=paired``), then on the
    effective fingerprint that lets such runs resume each other.
    """
    import test_qk_joint_pipeline as joint

    def run(mismatch, threshold):
        config = joint._config(algorithm=algorithm)
        config.requant.mismatch, config.requant.threshold = mismatch, threshold
        model = joint._llama(seed=5)
        joint._run(model, config)
        return config, model.state_dict()

    (c1, a), (c2, b), (c3, d) = run("none", "surrogate"), run("none", "exact"), run("paired", "exact")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], d[k]) for k in a)  # the paired statistic is read
    effective = driver._effective_config_fingerprint
    assert effective(c1) == effective(c2) != effective(c3)
    assert driver._config_fingerprint(c1) != driver._config_fingerprint(c2)  # the literal one keeps every value


# -- zero sweeps ------------------------------------------------------------------------


def test_zero_sweeps_keep_the_calibration_policy_of_their_driver():
    """``--requant`` with ``num_sweeps=0``: no Phase-2; the GPTQ family still calibrates at A4.

    So a Phase-2 ablation at low activation bits compares sweeps 0 and N under
    ``use_requant`` (same Phase-1 calibration), not ``use_requant`` on and off.
    """
    for algorithm in ("gptq", "gptaq"):
        zero = resolve_requant_policy(t._toy_config(algorithm, a_bits=4, num_sweeps=0))
        four = resolve_requant_policy(t._toy_config(algorithm, a_bits=4, num_sweeps=4))
        plain = resolve_requant_policy(t._toy_config(algorithm, a_bits=4, use_requant=False))
        assert not zero.enabled and not zero.paired and not zero.exact_threshold
        assert zero.calib_act_quant and four.calib_act_quant and not plain.calib_act_quant
    rtn = resolve_requant_policy(t._toy_config("rtn", a_bits=4, num_sweeps=0))
    assert not rtn.enabled and not rtn.calib_act_quant  # plain RTN: no block forward at all
