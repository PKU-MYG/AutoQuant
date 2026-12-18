"""The block-wise driver with ``quant.gptq_implementation: upstream`` on a tiny Qwen3.

The reference's ``llama.py`` only knows ``LlamaForCausalLM``; what a model
needs from it is the block loop, restated here as :func:`block_loop` with the
architecture adapter alone changed (every keyword the first block receives is
replayed, so Qwen3's rotary embeddings reach the blocks). The loop is run

* with the reference's own ``GPTQ`` and ``Quantizer`` (needs a checkout, see
  :mod:`auto_quant.utils.gptq_reference`), and
* with the port's classes (always),

and both must give the weights AutoQuant's driver gives, bit for bit, with
and without ``true_sequential``. The tiny model keeps what matters for
Qwen3: grouped-query attention, RMSNorm on Q and K, rotary embeddings.
"""

from __future__ import annotations

import copy
import logging
import os
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from auto_quant import GPTAQConfig, GPTQConfig, RTNConfig
from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.calibration import driver
from auto_quant.config import check_quant_config_supported, describe_resolved_quant
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.kernels.gptq_upstream import GPTQUpstream, make_upstream_quantizer, upstream_rtn
from auto_quant.kernels.requant import _recover_w_int
from auto_quant.utils.gptq_reference import ReferenceUnavailable, load_reference, reference_runtime

SEQUENTIAL = [
    ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"],
    ["self_attn.o_proj"],
    ["mlp.up_proj", "mlp.gate_proj"],
    ["mlp.down_proj"],
]


@pytest.fixture(scope="module")
def reference():
    try:
        return load_reference()
    except ReferenceUnavailable as exc:
        pytest.skip(f"reference GPTQ checkout not available: {exc}")


def tiny_qwen3(seed=0, layers=2):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(config).eval()
    # Uneven input statistics, so that the activation order is a real permutation.
    with torch.no_grad():
        for block in model.model.layers:
            block.input_layernorm.weight.mul_(1 + torch.arange(32) % 4)
            block.post_attention_layernorm.weight.mul_(1 + torch.arange(32) % 3)
    return model


def windows(n=6, length=12, seed=3):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(3, 64, (1, length), generator=generator) for _ in range(n)]


def upstream_config(algorithm="gptq", **fields):
    cls = RTNConfig if algorithm == "rtn" else GPTQConfig
    return cls.new(gptq_implementation="upstream", rotation=RotationConfig(enabled=False), **fields)


@torch.no_grad()
def block_loop(model, batches, make_wrapper, make_quantizer, *, true_sequential, **flags):
    """The reference's ``llama_sequential`` loop with a generic first-block capture."""
    use_cache = model.config.use_cache
    model.config.use_cache = False  # as the reference: no key/value cache between calls
    layers = model.model.layers
    captured = {"inputs": [], "kwargs": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            captured["inputs"].append(inp)
            captured["kwargs"] = kwargs
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in batches:
        try:
            model(batch)
        except ValueError:
            pass
    layers[0] = layers[0].module
    inps, kwargs = torch.cat(captured["inputs"]), captured["kwargs"]
    outs = torch.zeros_like(inps)

    def forward(layer, j):
        out = layer(inps[j].unsqueeze(0), **kwargs)
        return out[0] if isinstance(out, tuple) else out

    for layer in layers:
        full = {name: module for name, module in layer.named_modules() if isinstance(module, nn.Linear)}
        sequential = SEQUENTIAL if true_sequential else [list(full)]
        for names in sequential:
            wrappers = {}
            for name in names:
                wrappers[name] = make_wrapper(full[name])
                wrappers[name].quantizer = make_quantizer()
            handles = [
                full[name].register_forward_hook(
                    lambda _m, inp, out, name=name: wrappers[name].add_batch(inp[0].data, out.data)
                )
                for name in names
            ]
            for j in range(len(inps)):
                outs[j] = forward(layer, j)
            for handle in handles:
                handle.remove()
            for name in names:
                with reference_runtime():
                    wrappers[name].fasterquant(**flags)
        for j in range(len(inps)):
            outs[j] = forward(layer, j)
        inps, outs = outs, inps
    model.config.use_cache = use_cache


def run_driver(model, config, batches, env=None):
    with patch.dict(os.environ, env or {}):
        return driver.run_gptq_family(model, config, batches, device="cpu", seqlen=batches[0].shape[1])


def assert_same_weights(a, b):
    params = dict(b.named_parameters())
    for name, param in a.named_parameters():
        assert torch.equal(param, params[name]), name


_CASES = [
    # bits, sym, group_size, act_order, static_groups
    (4, False, -1, False, False),  # the reference's defaults
    (3, True, -1, True, False),
    # All four (act_order, static_groups) pairs at one group size; with the two
    # schedules below: the eight combinations.
    (3, True, 8, False, False),
    (3, True, 8, False, True),
    (3, True, 8, True, False),  # dynamic groups under act-order: g_idx
    (3, True, 8, True, True),
    (3, False, 16, True, True),
]


@pytest.mark.parametrize("true_sequential", [False, True], ids=["one-pass", "true-sequential"])
@pytest.mark.parametrize("bits,sym,group_size,act_order,static_groups", _CASES)
@pytest.mark.parametrize("implementation", ["port", "reference"])
def test_driver_matches_the_block_loop(
    request, implementation, bits, sym, group_size, act_order, static_groups, true_sequential
):
    base, batches = tiny_qwen3(), windows()
    flags = dict(percdamp=0.01, groupsize=group_size, actorder=act_order, static_groups=static_groups)
    expected = copy.deepcopy(base)
    if implementation == "reference":
        reference = request.getfixturevalue("reference")

        def make_quantizer():
            quantizer = reference.Quantizer()
            quantizer.configure(bits, perchannel=True, sym=sym, mse=False)
            return quantizer

        block_loop(expected, batches, reference.GPTQ, make_quantizer, true_sequential=true_sequential, **flags)
    else:
        block_loop(
            expected, batches, GPTQUpstream, lambda: make_upstream_quantizer(bits, sym=sym),
            true_sequential=true_sequential, **flags,
        )

    model = copy.deepcopy(base)
    config = upstream_config(
        bits=bits, sym=sym, group_size=group_size, act_order=act_order,
        static_groups=static_groups, true_sequential=true_sequential,
    )
    quantizers = run_driver(model, config, batches)
    assert_same_weights(model, expected)

    # Every block linear exactly once; embeddings and the LM head untouched.
    assert len(quantizers) == 2 * 7
    assert torch.equal(model.model.embed_tokens.weight, base.model.embed_tokens.weight)
    assert torch.equal(model.lm_head.weight, base.lm_head.weight)
    # Exported parameters reproduce the stored weights, also through a nontrivial permutation.
    for index, block in enumerate(model.model.layers):
        for name, module in block.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            quantizer = quantizers[driver._quantizer_key(index, name)]
            assert int(quantizer.maxq) == 2**bits - 1 and not quantizer.sym
            scale, zero = quantizer.expanded_params(module.in_features)
            codes = _recover_w_int(module.weight.data, quantizer)
            assert codes.min() >= 0 and codes.max() <= 2**bits - 1
            assert torch.equal(scale * (codes - zero), module.weight.data), name
            dynamic = act_order and not static_groups and group_size != -1
            assert (quantizer.g_idx is not None) == dynamic
            if dynamic:
                assert not torch.equal(quantizer.g_idx, torch.arange(module.in_features) // group_size)


def test_schedules_differ_and_one_pass_reads_the_unquantized_block():
    base, batches = tiny_qwen3(), windows()
    one_pass, sequential = copy.deepcopy(base), copy.deepcopy(base)
    run_driver(one_pass, upstream_config(bits=3, sym=True, true_sequential=False), batches)
    run_driver(sequential, upstream_config(bits=3, sym=True, true_sequential=True), batches)
    first = lambda model: model.model.layers[0]  # noqa: E731
    # Q/K/V read the block input in both schedules ...
    assert torch.equal(first(one_pass).self_attn.q_proj.weight, first(sequential).self_attn.q_proj.weight)
    # ... but O reads attention computed with quantized Q/K/V only when true-sequential.
    assert not torch.equal(first(one_pass).self_attn.o_proj.weight, first(sequential).self_attn.o_proj.weight)


@pytest.mark.parametrize("true_sequential", [False, True])
def test_exact_fast_paths_do_not_change_the_result(true_sequential):
    """Sharing a group's Hessian and stopping statistics forwards early are exact."""
    base, batches = tiny_qwen3(), windows()
    config = upstream_config(bits=3, sym=True, group_size=8, act_order=True, true_sequential=true_sequential)
    results = []
    for share in ("1", "0"):
        for stop in ("1", "0"):
            model = copy.deepcopy(base)
            run_driver(model, config, batches, {"AUTOQUANT_GPTQ_SHARE_HESSIAN": share, "AUTOQUANT_STATS_EARLY_STOP": stop})
            results.append(model)
    for other in results[1:]:
        assert_same_weights(results[0], other)


def test_upstream_mode_uses_the_reference_solver_not_the_native_one(monkeypatch):
    """No path of the upstream mode reaches the native kernel or its batched solver."""
    from auto_quant.kernels import gptq as native_kernel

    def refuse(*_args, **_kwargs):
        raise AssertionError("native GPTQ kernel used in gptq_implementation: upstream")

    monkeypatch.setattr(native_kernel.GPTQ, "fasterquant", refuse)
    monkeypatch.setattr(native_kernel.GPTQ, "add_batch", refuse)
    monkeypatch.setattr(driver, "_execute_gptq_phase1_shape_batched", refuse)
    model, batches = tiny_qwen3(), windows()
    run_driver(model, upstream_config(bits=3, sym=True, group_size=8), batches)


def test_batched_calibration_changes_only_the_summation_order():
    base = tiny_qwen3()
    singles = windows(n=6)
    batched = [torch.cat(singles[i : i + 4]) for i in range(0, 6, 4)]
    config = upstream_config(bits=4, sym=True)
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    run_driver(a, config, singles)
    run_driver(b, config, batched)
    diff = max(
        float((p.detach() - q.detach()).abs().max()) for (_n, p), (_m, q) in zip(a.named_parameters(), b.named_parameters())
    )
    changed = sum(
        int((p != q).sum()) for (_n, p), (_m, q) in zip(a.named_parameters(), b.named_parameters())
    )
    total = sum(p.numel() for p in a.parameters())
    # Same Hessians up to float32 summation order: at most a few rounding ties flip.
    assert changed <= 0.02 * total, (changed, total, diff)


def test_native_act_order_forces_static_groups_but_upstream_does_not():
    base, batches = tiny_qwen3(layers=1), windows()
    native = GPTQConfig(
        bits=3, sym=True, group_size=8, act_order=True, static_groups=False,
        clip_scale_search=False, rotation=RotationConfig(enabled=False),
    )
    quantizers = run_driver(copy.deepcopy(base), native, batches)
    assert all(q.g_idx is None for q in quantizers.values())  # static groups: contiguous
    assert describe_resolved_quant(native)["solver"]["static_groups"] is True
    upstream = upstream_config(bits=3, sym=True, group_size=8, act_order=True, static_groups=False)
    quantizers = run_driver(copy.deepcopy(base), upstream, batches)
    assert all(q.g_idx is not None for q in quantizers.values())
    assert describe_resolved_quant(upstream)["solver"]["static_groups"] is False


# -- RTN -------------------------------------------------------------------------


@pytest.mark.parametrize("sym,group_size", [(False, -1), (True, -1), (True, 8)])
def test_upstream_rtn_through_the_driver(sym, group_size):
    base = tiny_qwen3()
    model = copy.deepcopy(base)
    config = upstream_config("rtn", bits=3, sym=sym, group_size=group_size)
    quantizers = driver.run_rtn(model, config, None, device="cpu", seqlen=12)
    assert len(quantizers) == 14
    originals = dict(base.named_modules())
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or name == "lm_head":
            continue
        expected, codes = upstream_rtn(
            originals[name].weight.data, make_upstream_quantizer(3, sym=sym, weight_groupsize=group_size)
        )
        assert torch.equal(module.weight.data, expected), name
        assert codes.min() >= 0 and codes.max() <= 7
    assert torch.equal(model.lm_head.weight, base.lm_head.weight)
    assert torch.equal(model.model.embed_tokens.weight, base.model.embed_tokens.weight)


def test_upstream_rtn_matches_the_reference_nearest_path(reference):
    """``--nearest``: asymmetric per-channel ranges fitted on the stored weight."""
    base = tiny_qwen3().to(torch.bfloat16)
    model = copy.deepcopy(base)
    driver.run_rtn(model, upstream_config("rtn", bits=3), None, device="cpu", seqlen=12)
    originals = dict(base.named_modules())
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or name == "lm_head":
            continue
        weight = originals[name].weight.data
        quantizer = reference.Quantizer()
        quantizer.configure(3, perchannel=True, sym=False, mse=False)
        quantizer.find_params(weight, weight=True)
        expected = reference.quantize(weight, quantizer.scale, quantizer.zero, quantizer.maxq).to(weight.dtype)
        assert torch.equal(module.weight.data, expected), name


# -- selection, defaults and refusals ----------------------------------------------


def test_naming_the_mode_selects_the_reference_defaults():
    config = GPTQConfig.new(gptq_implementation="upstream", bits=3)
    assert (config.sym, config.group_size, config.act_order, config.static_groups) == (False, -1, False, False)
    assert (config.true_sequential, config.clip_scale_search) == (False, False)
    assert (config.block_size, config.damp_percent) == (128, 0.01)
    explicit = GPTQConfig.new(gptq_implementation="upstream", bits=3, sym=True, group_size=128, act_order=True)
    assert (explicit.sym, explicit.group_size, explicit.act_order, explicit.static_groups) == (True, 128, True, False)
    # Native defaults are what they were.
    native = GPTQConfig()
    assert (native.gptq_implementation, native.sym, native.clip_scale_search, native.true_sequential) == (
        "native", True, True, True,
    )
    check_quant_config_supported(native)


@pytest.mark.parametrize(
    "config,match",
    [
        (lambda: GPTQConfig(gptq_implementation="upstream"), "clip_scale_search"),
        (lambda: GPTQConfig.new(gptq_implementation="upstream", use_requant=True), "ReQuant"),
        (lambda: GPTAQConfig.new(gptq_implementation="upstream"), "rtn or gptq"),
        (lambda: GPTQConfig.new(gptq_implementation="upstream", static_groups=True), "group_size"),
        (lambda: GPTQConfig.new(gptq_implementation="upstream", bits=16), "bits"),
        (lambda: GPTQConfig(true_sequential=False), "true_sequential"),
        (lambda: GPTQConfig(gptq_implementation="upstream"), "gptq_implementation"),
    ],
)
def test_unsupported_combinations_are_refused(config, match):
    with pytest.raises(AutoQuantConfigurationError, match=match):
        check_quant_config_supported(config())


def test_activation_quantization_is_refused():
    with pytest.raises(AutoQuantConfigurationError, match="a_bits"):
        check_quant_config_supported(upstream_config(a_bits=4))


@pytest.mark.parametrize("ranks,expert_parallel", [(2, False), (1, True)])
def test_more_than_one_rank_is_refused(ranks, expert_parallel):
    """The reference accumulates and solves in one process; nothing is merged across ranks."""
    from types import SimpleNamespace

    session = SimpleNamespace(dpc=SimpleNamespace(world_size=ranks, is_main=True), ep_solve=expert_parallel)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    with pytest.raises(AutoQuantConfigurationError, match="one process"):
        driver._prepare_upstream_runtime(session, upstream_config(bits=3))
    assert torch.backends.cuda.matmul.allow_tf32 == tf32  # refused before anything is changed
    driver._prepare_upstream_runtime(session, GPTQConfig())  # the native implementation is not restricted
    assert torch.backends.cuda.matmul.allow_tf32 == tf32


def test_refused_before_the_model_is_touched():
    base, batches = tiny_qwen3(layers=1), windows(n=2)
    model = copy.deepcopy(base)
    with pytest.raises(AutoQuantConfigurationError):
        run_driver(model, GPTQConfig.new(gptq_implementation="upstream", use_requant=True), batches)
    assert_same_weights(model, base)


def test_resolved_configuration_is_logged(caplog):
    model, batches = tiny_qwen3(layers=1), windows(n=2)
    config = upstream_config(bits=3, sym=True, group_size=8, act_order=True)
    with caplog.at_level(logging.INFO, logger="auto_quant"):
        run_driver(model, config, batches)
    text = caplog.text
    assert "resolved quantizer" in text and "unsigned 0..7 with zero point" in text
    assert "resolved solver" in text and "'true_sequential': False" in text
    assert "resolved preprocessing" in text and "'rotation': False" in text
    assert "'empty_hessian': 'error'" in text


def test_unobserved_linear_is_an_error_in_upstream_mode(monkeypatch):
    """Nothing is rounded to nearest behind the user's back."""
    model, batches = tiny_qwen3(layers=1), windows(n=2)
    monkeypatch.setattr(GPTQUpstream, "add_batch", lambda self, inp, out: None)
    from auto_quant.kernels.gptq_upstream import UpstreamSolveError

    with pytest.raises(UpstreamSolveError, match="empty"):
        run_driver(model, upstream_config(bits=3, sym=True), batches)


# -- command line -------------------------------------------------------------------


def _cli():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "scripts" / "run_quantization.py"
    spec = importlib.util.spec_from_file_location("run_quantization_upstream_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve(cli, tmp_path, *options):
    import sys

    argv = ["run_quantization.py", "--pretrained-model", "m", "--quantized-model-dir", str(tmp_path / "out")]
    with patch.object(sys, "argv", argv + list(options)):
        args = cli.get_args()
    return args, cli._build_standalone_quant_config(args), cli._experiment_from_args(args)


def test_cli_native_defaults_are_unchanged(tmp_path):
    cli = _cli()
    args, config, experiment = _resolve(cli, tmp_path)
    assert (args.act_order, args.clip_scale_search, args.w_asym, args.group_size) == (True, True, False, -1)
    assert (config.gptq_implementation, config.sym, config.act_order, config.clip_scale_search) == (
        "native", True, True, True,
    )
    assert (config.static_groups, config.true_sequential) == (False, True)
    assert experiment.quant.rotation.seed == experiment.calibration.seed == 0
    _args, config, _exp = _resolve(cli, tmp_path, "--w-asym")
    assert config.sym is False
    _args, config, _exp = _resolve(cli, tmp_path, "--no-sym")
    assert config.sym is False


def test_cli_compat_takes_the_reference_defaults(tmp_path):
    cli = _cli()
    args, config, _exp = _resolve(cli, tmp_path, "--gptq-implementation", "upstream", "--bits", "3")
    assert config.gptq_implementation == "upstream"
    assert (config.sym, config.group_size, config.act_order, config.static_groups) == (False, -1, False, False)
    assert (config.true_sequential, config.clip_scale_search) == (False, False)
    assert (config.block_size, config.damp_percent) == (128, 0.01)
    assert args.w_asym is True


def test_cli_compat_options_are_independent(tmp_path):
    cli = _cli()
    options = ["--gptq-implementation", "upstream", "--bits", "3", "--sym", "--group-size", "128"]
    for act_order in (False, True):
        for static in (False, True):
            for sequential in (False, True):
                flags = [
                    "--act-order" if act_order else "--no-act-order",
                    "--static-groups" if static else "--no-static-groups",
                    "--true-sequential" if sequential else "--no-true-sequential",
                ]
                _args, config, _exp = _resolve(cli, tmp_path, *options, *flags)
                assert (config.sym, config.group_size) == (True, 128)
                assert (config.act_order, config.static_groups, config.true_sequential) == (
                    act_order, static, sequential,
                )
                assert driver._static_groups(config) is static


def test_cli_rejects_what_the_mode_does_not_define(tmp_path):
    cli = _cli()
    for options in (
        ["--gptq-implementation", "upstream", "--clip-scale-search"],
        ["--gptq-implementation", "upstream", "--requant"],
        ["--gptq-implementation", "upstream", "--algorithm", "gptaq"],
        ["--no-true-sequential"],
    ):
        with pytest.raises(AutoQuantConfigurationError):
            _resolve(cli, tmp_path, *options)
    with pytest.raises(SystemExit):
        _resolve(cli, tmp_path, "--sym", "--w-asym")


def test_cli_rotation_seed_is_separate_from_the_calibration_seed(tmp_path):
    cli = _cli()
    _args, _config, experiment = _resolve(cli, tmp_path, "--seed", "7", "--rotate")
    assert (experiment.quant.rotation.seed, experiment.calibration.seed, experiment.seed) == (7, 7, 7)
    _args, config, experiment = _resolve(cli, tmp_path, "--seed", "7", "--rotation-seed", "0", "--rotate")
    assert (experiment.quant.rotation.seed, experiment.calibration.seed) == (0, 7)
    assert config.rotation.seed == 0


def test_yaml_preset_selects_the_mode_and_keeps_its_values(tmp_path):
    import sys

    import yaml

    cli = _cli()
    preset = tmp_path / "upstream.yaml"
    preset.write_text(
        yaml.safe_dump(
            {
                "pretrained_model": "m",
                "output_dir": str(tmp_path / "out"),
                "quant": {
                    "algorithm": "gptq", "gptq_implementation": "upstream", "bits": 3, "sym": True,
                    "group_size": 128, "act_order": True, "true_sequential": True,
                },
                "calibration": {"nsamples": 256, "dataset": "wikitext2"},
            }
        )
    )
    with patch.object(sys, "argv", ["run_quantization.py", "--config", str(preset)]):
        args = cli.get_args()
    config = cli._build_standalone_quant_config(args)
    assert (config.gptq_implementation, config.sym, config.group_size) == ("upstream", True, 128)
    assert (config.act_order, config.static_groups, config.true_sequential) == (True, False, True)
    assert config.clip_scale_search is False
    # Naming the mode again on the command line does not reset the preset's values.
    with patch.object(sys, "argv", ["run_quantization.py", "--config", str(preset), "--gptq-implementation", "upstream"]):
        args = cli.get_args()
    config = cli._build_standalone_quant_config(args)
    assert (config.sym, config.group_size, config.act_order, config.true_sequential) == (True, 128, True, True)
    # A command-line option still wins over the preset.
    with patch.object(sys, "argv", ["run_quantization.py", "--config", str(preset), "--no-act-order"]):
        args = cli.get_args()
    assert cli._build_standalone_quant_config(args).act_order is False


@pytest.mark.parametrize("name, expected", [
    ("w3-reference-defaults", dict(sym=False, group_size=-1, act_order=False, static_groups=False,
                                   true_sequential=False)),
    ("w3-sym-g128", dict(sym=True, group_size=128, act_order=True, static_groups=True, true_sequential=True)),
])
def test_shipped_profiles_resolve_as_written(name, expected):
    """``configs/gptq_upstream``: each file is its own resolved configuration, without refinement."""
    import sys
    from pathlib import Path

    cli = _cli()
    preset = Path(__file__).resolve().parents[1] / "configs" / "gptq_upstream" / f"{name}.yaml"
    with patch.object(sys, "argv", ["run_quantization.py", "--config", str(preset)]):
        args = cli.get_args()
    config = cli._build_standalone_quant_config(args)
    assert (config.gptq_implementation, config.algorithm, config.bits) == ("upstream", "gptq", 3)
    assert {field: getattr(config, field) for field in expected} == expected
    assert (config.block_size, config.damp_percent, config.clip_scale_search) == (128, 0.01, False)
    assert config.use_requant is False and config.a_bits == 16 and config.rotation.enabled is False


# ---------------------------------------------------------------------------
# Run identity, export and resume
# ---------------------------------------------------------------------------


def _native_twin(**fields):
    """The native solver with the fields an upstream configuration resolves to."""
    resolved = dict(clip_scale_search=False, act_order=False, static_groups=False, block_size=128, damp_percent=0.01)
    return GPTQConfig.new(rotation=RotationConfig(enabled=False), **{**resolved, **fields})


def test_fingerprint_keeps_native_runs_and_separates_upstream_runs():
    """Checkpoints written before the two fields existed stay resumable; the modes never mix."""
    payload = driver._fingerprint_payload(GPTQConfig())
    assert "gptq_implementation" not in payload and "true_sequential" not in payload

    one_pass = upstream_config(bits=3, sym=True, group_size=8)
    sequential = upstream_config(bits=3, sym=True, group_size=8, true_sequential=True)
    native = _native_twin(bits=3, sym=True, group_size=8)
    payload = driver._fingerprint_payload(one_pass)
    assert payload["gptq_implementation"] == "upstream" and payload["true_sequential"] is False
    for fingerprint in (driver._config_fingerprint, driver._effective_config_fingerprint):
        assert len({fingerprint(config) for config in (one_pass, sequential, native)}) == 3
        assert fingerprint(one_pass) == fingerprint(upstream_config(bits=3, sym=True, group_size=8))


def test_run_identity_separates_the_implementations():
    from auto_quant.modeling.resume_checkpoints import identity_changes

    model, batches = tiny_qwen3(layers=1), windows(n=2)

    def identity(config):
        return driver._checkpoint_run_identity(model, config, batches, batches[0].shape[1], 1)

    one_pass = identity(upstream_config(bits=3, sym=True, group_size=8))
    assert identity_changes(one_pass, identity(upstream_config(bits=3, sym=True, group_size=8))) == []
    for other in (
        upstream_config(bits=3, sym=True, group_size=8, true_sequential=True),
        _native_twin(bits=3, sym=True, group_size=8),
    ):
        assert identity_changes(one_pass, identity(other)) == ["config", "config_effective"]


@pytest.mark.parametrize("static_groups", [False, True], ids=["dynamic", "static"])
def test_export_and_reload_keep_grids_codes_and_column_groups(tmp_path, static_groups):
    """Stored weight, scale, zero and ``g_idx`` survive the checkpoint, the quantizer file and int4 packing."""
    import json

    from transformers import AutoModelForCausalLM

    from auto_quant.export.exporter import export_model
    from auto_quant.export.int4_pack import (
        dequant_linear_entry,
        entry_from_dict,
        entry_to_dict,
        pack_linear_weight,
        unpack_asym_int4,
    )

    model, batches = tiny_qwen3(), windows()
    config = upstream_config(bits=4, sym=True, group_size=8, act_order=True, static_groups=static_groups)
    quantizers = run_driver(model, config, batches)
    solved = {name: module.weight.data.clone() for name, module in model.named_modules() if isinstance(module, nn.Linear)}

    export_model(model, str(tmp_path / "checkpoint"), "hf", config)
    sidecar = json.loads((tmp_path / "checkpoint" / "quant_config.json").read_text())
    assert sidecar["gptq_implementation"] == "upstream" and sidecar["codes"] == "unsigned 0..15 with zero point"
    assert sidecar["gptq_reference"].endswith("2d65066eeb06a5c9ff5184d8cebdf33662c67faf")
    assert (sidecar["act_order"], sidecar["static_groups"], sidecar["true_sequential"]) == (True, static_groups, False)
    assert (sidecar["bits"], sidecar["group_size"], sidecar["sym"]) == (4, 8, True)

    torch.save(dict(quantizers), tmp_path / "quantizers.pt")
    stored = torch.load(tmp_path / "quantizers.pt", weights_only=False)
    reloaded = AutoModelForCausalLM.from_pretrained(tmp_path / "checkpoint", dtype=torch.float32)

    permuted = 0
    for index, block in enumerate(reloaded.model.layers):
        for name, module in block.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            key = driver._quantizer_key(index, name)
            before, after = quantizers[key], stored[key]
            weight = module.weight.data
            assert torch.equal(weight, solved[f"model.layers.{index}.{name}"]), key
            assert torch.equal(after.scale, before.scale) and torch.equal(after.zero, before.zero), key
            assert after.scale.shape == (module.out_features, module.in_features // 8)  # one grid per row and group
            contiguous = torch.arange(module.in_features) // 8
            if static_groups:
                assert after.g_idx is None  # groups are the original contiguous columns
                column_group = contiguous
            else:
                # Groups were formed in solve order: the map back to original columns is stored.
                assert torch.equal(after.g_idx, before.g_idx)
                column_group = after.g_idx
                assert sorted(torch.bincount(column_group).tolist()) == [8] * (module.in_features // 8)
                permuted += int(not torch.equal(column_group, contiguous))
            scale, zero = after.expanded_params(module.in_features)
            assert torch.equal(scale, after.scale[:, column_group]) and torch.equal(zero, after.zero[:, column_group])
            codes = _recover_w_int(weight, after)
            assert torch.equal(scale * (codes - zero), weight), key

            # Packed codes: unsigned nibbles, the zero point and the column map travel with them.
            entry = entry_from_dict(entry_to_dict(pack_linear_weight(weight, after)))
            assert not entry.sym and entry.bits == 4 and entry.group_size == 8
            assert torch.equal(unpack_asym_int4(entry.packed, module.in_features).float(), codes)
            assert torch.equal(entry.zero.float(), after.zero)
            assert (entry.g_idx is None) == (static_groups or torch.equal(column_group, contiguous))
            if entry.g_idx is not None:
                assert torch.equal(entry.g_idx.long(), column_group)
            # The packed format keeps scales in bfloat16: equal up to that rounding, nothing else.
            unpacked = dequant_linear_entry(entry, torch.float32)
            assert torch.equal(unpacked, (codes - zero) * scale.to(torch.bfloat16).float()), key
            assert torch.allclose(unpacked, weight, rtol=2.0**-8, atol=0)
    assert static_groups or permuted > 0  # the dynamic case really exercises a non-contiguous map


@pytest.mark.parametrize("true_sequential", [False, True], ids=["one-pass", "true-sequential"])
def test_disk_layerwise_run_matches_in_memory_and_resumes_only_its_own_mode(tmp_path, true_sequential):
    """Layer files of an upstream run: same weights as in memory, resumable, never continued by another mode."""
    from test_checkpoint_generations import _assert_same_layers, _crash, _layer_states, _run, _write_source
    from test_disk_layerwise_resume import N_LAYERS, _batches

    reference, src = _write_source(tmp_path)
    fields = dict(bits=4, sym=True, group_size=4, act_order=True)
    config = upstream_config(true_sequential=true_sequential, **fields)

    in_memory = copy.deepcopy(reference)
    driver.run_gptq_family(in_memory, config, _batches(), device="cpu", seqlen=4)
    full = tmp_path / "full"
    _run(reference, src, full, config=config)
    states = _layer_states(full)
    for index, block in enumerate(in_memory.model.language_model.layers):
        expected = block.state_dict()
        assert states[index].keys() == expected.keys()
        for key, tensor in states[index].items():
            assert torch.equal(tensor, expected[key]), (index, key)

    # The stored quantizers describe the stored weights, block by block.
    described = 0
    for index in range(N_LAYERS):
        blob = torch.load(full / "layers" / f"layer_{index:04d}.pt", weights_only=False)
        for key, quantizer in blob["quantizers"].items():
            weight = blob["state_dict"][key.split(f"model.layers.{index}.", 1)[1] + ".weight"]
            scale, zero = quantizer.expanded_params(weight.shape[-1])
            assert torch.equal(scale * (_recover_w_int(weight, quantizer) - zero), weight), key
            assert quantizer.g_idx is not None  # act-order with dynamic groups
            described += 1
    assert described > 0

    out = tmp_path / "out"
    _crash(reference, src, out, crash_at=2, config=config)
    for other in (
        upstream_config(true_sequential=not true_sequential, **fields),
        _native_twin(**fields),
    ):
        with pytest.raises(RuntimeError, match="different run .*config"):
            _run(reference, src, out, resume=True, config=other)
    resumed, _ = _run(reference, src, out, resume=True, config=config)
    assert resumed.start_layer == 2
    _assert_same_layers(out, full)
