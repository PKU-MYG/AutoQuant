"""Qwen4 support: wide gated residual stream, per-window block arguments, n-gram table on the host.

The first part needs no Qwen4 classes; the second runs a tiny random model of
the official ones (transformers >= 5.26) through quantization and export.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from auto_quant.algorithms.transforms.rotation import RotationConfig
from auto_quant.calibration import driver
from auto_quant.calibration.residual_targets import ResidualTargets, find_residual_sites
from auto_quant.config import QKRefineHParams, QuantConfig, ReQuantHParams
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.modeling.block_replay import BlockContext, ContextRecorder, WindowTensor, has_window_tensor
from auto_quant.modeling.ngram_embedding import ShardedNGramEmbedding, pin_ngram_tables_
from auto_quant.modeling.resume_checkpoints import MANIFEST_NAME

CPU = torch.device("cpu")


# -- block arguments that differ between windows -------------------------------


def _record(batches, windows, kept=None):
    """Record ``(args, kwargs)`` per batch; ``kept(start, size)`` gives the rows this rank keeps."""
    recorder, start = ContextRecorder(windows), 0
    for args, kwargs, size in batches:
        rows = (slice(0, size), slice(start, start + size)) if kept is None else kept(start, size)
        recorder.observe(args, kwargs, size, rows)
        start += size
    return recorder.context()


def test_arguments_that_agree_are_shared_and_the_others_kept_per_window():
    ids = torch.arange(20).reshape(5, 4)
    cos = torch.rand(1, 4, 2)
    batches = [
        ((), {"position_embeddings": (cos, cos + 1), "ids": ids[a:b], "mask": torch.ones(b - a, 4), "n": 3}, b - a)
        for a, b in ((0, 2), (2, 4), (4, 5))
    ]
    args, kwargs = _record(batches, 5)
    assert kwargs["position_embeddings"][0] is cos and kwargs["n"] == 3
    assert isinstance(kwargs["ids"], WindowTensor) and torch.equal(kwargs["ids"].bank, ids)
    context = BlockContext(args, kwargs, batch_size=2)
    _, got = context.resized(0, 2, [3, 1])
    assert torch.equal(got["ids"], ids[[3, 1]]) and got["mask"].shape == (2, 4)
    _, last = context.resized(0, 1, range(4, 5))
    assert torch.equal(last["ids"], ids[4:]) and last["mask"].shape == (1, 4)


def test_a_difference_that_shows_late_keeps_the_earlier_windows():
    ids = torch.tensor([[1, 2], [1, 2], [1, 2], [7, 2]])
    _, kwargs = _record([((), {"nested": {"ids": ids[i : i + 1]}}, 1) for i in range(4)], 4)
    assert torch.equal(kwargs["nested"]["ids"].bank, ids)


def test_a_rank_keeps_the_arguments_of_its_own_windows():
    ids = torch.arange(12).reshape(6, 2)
    # Global batches of two; this rank owns windows 3..5. The first batch only provides the context.
    owned = {0: None, 2: (slice(1, 2), slice(0, 1)), 4: (slice(0, 2), slice(1, 3))}
    _, kwargs = _record([((ids[i : i + 2],), {}, 2) for i in (0, 2, 4)], 3, kept=lambda start, size: owned[start])
    args, _ = _record([((ids[i : i + 2],), {}, 2) for i in (0, 2, 4)], 3, kept=lambda start, size: owned[start])
    assert torch.equal(args[0].bank, ids[3:]) and kwargs == {}


def test_a_changing_argument_without_a_window_dimension_is_refused():
    recorder = ContextRecorder(2)
    recorder.observe((), {"position_ids": torch.zeros(3, 1, 4)}, 1, (slice(0, 1), slice(0, 1)))
    with pytest.raises(RuntimeError, match="position_ids"):
        recorder.observe((), {"position_ids": torch.ones(3, 1, 4)}, 1, (slice(0, 1), slice(1, 2)))


def test_a_smaller_last_batch_is_compared_with_the_leading_part():
    ids = torch.arange(4).expand(3, 2, 4)  # [axes, windows, tokens], as multimodal position ids
    _, kwargs = _record([((), {"position_ids": ids}, 2), ((), {"position_ids": ids[:, :1]}, 1)], 3)
    assert not has_window_tensor(kwargs)


def test_replaying_per_window_arguments_needs_the_windows():
    _, kwargs = _record([((), {"ids": torch.tensor([[i]])}, 1) for i in range(2)], 2)
    with pytest.raises(RuntimeError, match="which windows"):
        BlockContext((), kwargs).resized(0, 1)


# -- the n-gram table -----------------------------------------------------------


def test_sharded_table_returns_the_rows_of_the_whole_table():
    table = torch.randn(23, 5, dtype=torch.bfloat16)
    sharded = ShardedNGramEmbedding(table.split([7, 1, 9, 6]))
    ids = torch.randint(0, 23, (2, 11, 3))
    ids[0, 0] = torch.tensor([0, 7, 22])
    assert torch.equal(sharded(ids), table[ids]) and torch.equal(sharded(ids[:1]), table[ids[:1]])
    assert not list(sharded.parameters()) and not sharded.state_dict()
    assert (sharded.num_embeddings, sharded.embedding_dim) == (23, 5)


def test_a_pinned_table_ignores_moves_of_its_block():
    block = nn.Module()
    block.ngram_embedding, block.proj = nn.Embedding(4, 2), nn.Linear(2, 2)
    weight = block.ngram_embedding.weight
    assert pin_ngram_tables_(block) == 1
    block.to_empty(device="meta")
    assert block.proj.weight.is_meta and block.ngram_embedding.weight is weight
    assert "ngram_embedding.weight" in block.state_dict()


# -- hyper-connections -----------------------------------------------------------

HIDDEN, COPIES = 12, 4


class Hyper(nn.Module):
    """The interface of Qwen4's gated residual: ``(input of the sub-block, stream, injection weights)``."""

    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(HIDDEN * COPIES, HIDDEN * COPIES, bias=False)
        self.inject = nn.Linear(HIDDEN * COPIES, COPIES, bias=False)

    def forward(self, stream):
        mixed = (torch.sigmoid(self.gate(stream)) * stream).unflatten(-1, (COPIES, HIDDEN)).mean(-2)
        return mixed, stream, 2 * torch.sigmoid(self.inject(stream))


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.v_proj, self.o_proj = nn.Linear(HIDDEN, 10, bias=False), nn.Linear(10, HIDDEN, bias=False)

    def forward(self, x):
        return self.o_proj(torch.tanh(self.v_proj(x)).cumsum(1) / 4)


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(HIDDEN, 8, bias=False), nn.Linear(HIDDEN, 8, bias=False)
        self.down_proj = nn.Linear(8, HIDDEN, bias=False)

    def forward(self, x):
        return self.down_proj(torch.sigmoid(self.gate_proj(x)) * self.up_proj(x))


class SharedExpertMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList([Expert() for _ in range(2)])
        self.shared_expert, self.shared_expert_gate = Expert(), nn.Linear(HIDDEN, 1, bias=False)

    def experts_forward(self, x):
        return sum(expert(x) for expert in self.experts)

    def forward(self, x):
        flat = x.reshape(-1, HIDDEN)
        out = self.experts_forward(flat)
        out += torch.sigmoid(self.shared_expert_gate(flat)) * self.shared_expert(flat)
        return out.reshape(x.shape)


class HyperBlock(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.self_attn, self.mlp = Attention(), mlp
        self.attn_hyper_connection, self.mlp_hyper_connection = Hyper(), Hyper()

    def forward(self, hidden_states, **_kwargs):
        for connection, branch in ((self.attn_hyper_connection, self.self_attn), (self.mlp_hyper_connection, self.mlp)):
            mixed, stream, weights = connection(hidden_states)
            hidden_states = stream + (branch(mixed).unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)
        return hidden_states


class HyperModel(nn.Module):
    def __init__(self, mlp=Expert, blocks=1):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([HyperBlock(mlp()) for _ in range(blocks)])
        self.config = type("Config", (), {"hidden_size": HIDDEN, "hc_count": COPIES, "num_attention_heads": 1})()


@pytest.mark.parametrize("mlp", [Expert, SharedExpertMoE])
def test_residual_targets_minimise_the_error_of_every_copy_of_the_stream(mlp):
    """``|Q D - T|^2`` equals the summed error of the stored stream up to a constant of ``Q``."""
    torch.manual_seed(0)
    model = HyperModel(mlp).double()
    analyzer, block = ModelAnalyzer(model), model.model.layers[0]
    student = copy.deepcopy(block)
    for parameter in student.parameters():
        parameter.data += 0.05 * torch.randn_like(parameter)
    linears = analyzer.find_block_linears(student)
    residual = ResidualTargets(analyzer, student, linears, list(linears), work_dtype=torch.float64)
    writer = "mlp.down_proj" if mlp is Expert else "mlp.shared_expert.down_proj"
    assert {name: site.inject for name, site in residual.sites.items()} == {"self_attn.o_proj": "a", writer: "m"}
    x, x_ref = torch.randn(2, 6, HIDDEN * COPIES).double().unbind(0)
    x, x_ref = x[None], (x + 0.1 * x_ref)[None]
    errors = residual.probe(lambda: student(x))
    assert max(errors.values()) < 1e-12 and not residual.dropped

    with torch.no_grad():
        reference = {}
        handle = block.mlp_hyper_connection.register_forward_pre_hook(lambda _m, a: reference.__setitem__("r", a[0]))
        reference["y"] = block(x_ref)
        handle.remove()
    for name, site in residual.sites.items():
        seen = {}
        module = linears[name]
        handle = module.register_forward_pre_hook(lambda _m, a: seen.__setitem__("in", a[0]))
        with torch.no_grad():
            weights = {k: v.clone() for k, v in student.state_dict().items()}
            student.load_state_dict(block.state_dict())
            with residual.teacher():
                student(x_ref)
            student.load_state_dict(weights)
            with residual.student():
                student(x)
        handle.remove()
        data, target = residual.target(site, seen["in"])
        original, constants = module.weight.data.clone(), []
        for _ in range(4):
            module.weight.data = original + 0.1 * torch.randn_like(original)
            state = {}
            hook = student.mlp_hyper_connection.register_forward_pre_hook(lambda _m, a: state.__setitem__("r", a[0]))
            with torch.no_grad():
                state["y"] = student(x)
            hook.remove()
            direct = (state[site.end] - reference[site.end]).square().sum()
            constants.append(float(direct - (data @ module.weight.data.t() - target).square().sum()))
        module.weight.data = original
        assert min(constants) > 0 and max(constants) - min(constants) < 1e-10 * max(constants)
    residual.close()


def test_plain_residual_blocks_have_no_injection():
    from _residual_models import build_native_model

    model = build_native_model(["full_attention"])
    analyzer = ModelAnalyzer(model)
    layer = analyzer.get_layers()[0]
    sites = find_residual_sites(analyzer, layer, list(analyzer.find_block_linears(layer)))
    assert sites and all(site.inject is None and not site.scaled for site in sites.values())
    assert analyzer.stream_size == analyzer.hidden_size


def _quant_config(**overrides):
    requant = overrides.pop("requant", None)
    # Without the rotation: most tests read the exports with the official classes, which have no online transforms.
    fields = dict(
        bits=4, group_size=16, sym=True, algorithm="rtn", use_requant=requant is not None,
        rotation=RotationConfig(enabled=False),
    )
    if requant is not None:
        fields["requant"] = ReQuantHParams(**requant)
    return QuantConfig(**{**fields, **overrides})


@pytest.mark.parametrize(
    "requant",
    [dict(token_weight="rmsnorm"), dict(reader_weight="mismatch"), dict(dir_comp="gate")],
    ids=lambda options: next(iter(options)),
)
def test_options_of_a_plain_residual_stream_are_refused(requant):
    model = HyperModel()
    before = copy.deepcopy(model.state_dict())
    batches = [torch.zeros(1, 4, dtype=torch.long)]
    with pytest.raises(AutoQuantConfigurationError, match="hyper-connections"):
        driver.run_rtn(model, _quant_config(requant=requant), batches, device="cpu", seqlen=4)
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())


def test_global_rotation_cross_layer_validation_and_joint_qk_are_refused():
    model = HyperModel()
    with pytest.raises(AutoQuantConfigurationError, match="gate of its own"):
        config = _quant_config(rotation=RotationConfig(enabled=True, scheme="global"))
        driver.run_rtn(model, config, [torch.zeros(1, 4, dtype=torch.long)], device="cpu", seqlen=4)
    with pytest.raises(AutoQuantConfigurationError, match="cross_layer_val=existing"):
        driver._check_hyper_connections(ModelAnalyzer(model), _quant_config(requant=dict(cross_layer_val="existing")))
    with pytest.raises(AutoQuantConfigurationError, match="qk.mode"):
        config = _quant_config(algorithm="gptq", requant=dict(qk=QKRefineHParams(mode="alternating")))
        driver._check_hyper_connections(ModelAnalyzer(model), config)


@pytest.mark.parametrize(
    "name,skipped",
    [
        ("attn_hyper_connection.input_mix_weight_up", True), ("mlp_hyper_connection.block_inject_weight", True),
        ("ple.key_proj", True), ("self_attn.indexer.index_qk_proj", True), ("mlp.shared_expert_gate", True),
        ("self_attn.q_proj", False), ("linear_attn.in_proj_b", False), ("mlp.experts.3.down_proj", False),
        ("mlp.simple_proj", False), ("mlp.shared_expert.up_proj", False),
    ],
)
def test_control_projections_stay_in_full_precision(name, skipped):
    assert driver._skip(name, QuantConfig()) is skipped


# -- the official classes ----------------------------------------------------------


def _official():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen4MoeForCausalLM"):
        pytest.skip("this transformers release has no Qwen4")
    return transformers


IDS = torch.randint(2, 240, (5, 40), generator=torch.Generator().manual_seed(1))
IDS[:, 17] = 1  # an end-of-text token restarts the n-grams


@pytest.fixture(scope="module")
def source(tmp_path_factory) -> Path:
    _official()
    from _qwen4_models import build_checkpoint

    return build_checkpoint(tmp_path_factory.mktemp("qwen4") / "source")


def _official_logits(path) -> torch.Tensor:
    model = _official().AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        return torch.cat([model(IDS[i : i + 1]).logits.float() for i in range(len(IDS))])


def _streamed(source, out, resume=False):
    from auto_quant.modeling.disk_layerwise import DiskLayerwiseContext, build_meta_model, hydrate_non_block_modules_
    from auto_quant.modeling.fused_moe.replace_modules import apply_replacements

    model = apply_replacements(build_meta_model(source))
    context = DiskLayerwiseContext(source, model, save_dir=out / "layers", resume=resume)
    hydrate_non_block_modules_(model, context.loader, dtype=torch.bfloat16)
    return model, context


def _quantize(source, out, *, batch_size=2, resume=False, run=driver.run_rtn, **overrides):
    from auto_quant.modeling.disk_layerwise import assemble_hf_checkpoint

    model, context = _streamed(source, out, resume)
    batches = list(IDS.split(batch_size))
    try:
        quantizers = run(model, _quant_config(**overrides), batches, device="cpu", seqlen=IDS.shape[1], disk_ctx=context)
    finally:
        context.close()
    assemble_hf_checkpoint(source, out / "layers", out)
    return quantizers


def _tensors(path) -> dict:
    from auto_quant.modeling.disk_layerwise import ShardedSafetensorsLoader

    loader = ShardedSafetensorsLoader(path)
    return {key: loader.load(key) for key in loader.weight_map}


def test_layerwise_evaluation_equals_the_official_forward(source):
    from eval.layerwise import get_hidden_states
    from eval.model_loader import load_eval_model

    model, _ = load_eval_model(source)
    hidden, windows = get_hidden_states(model, IDS.reshape(1, -1), seq_len=IDS.shape[1], device=CPU)
    assert torch.equal(windows, IDS)
    with torch.no_grad():
        assert torch.equal(model.lm_head(hidden).float(), _official_logits(source))


def test_streamed_blocks_compute_what_the_official_ones_do(source, tmp_path):
    model, context = _streamed(source, tmp_path)
    analyzer = ModelAnalyzer(model)
    official = _official().AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16).eval()
    expected = []
    for block in official.model.layers:
        block.register_forward_hook(lambda _m, _a, out: expected.append(out))
    with torch.no_grad():
        official(IDS)
    bank, args, kwargs = driver._capture_block_inputs(model, analyzer, [IDS[:3], IDS[3:]], IDS.shape[1], CPU)
    replay = driver._build_block_context(model, analyzer, [IDS[:3], IDS[3:]], CPU, args, kwargs)
    assert bank.shape == (5, 40, 256) and torch.equal(replay.kwargs(0)["ple_input_ids"].bank, IDS)
    for i in range(len(expected)):
        layer = context.load_block(analyzer.get_layers(), i, CPU)
        driver._forward_calibration_batches(layer, bank, range(5), replay, i, CPU, update=True)
        # One matrix per expert projection instead of stacked ones: equal up to bfloat16 rounding.
        assert (bank.float() - expected[i].float()).abs().max() <= 0.02 * expected[i].float().abs().max()


REQUANT = {"rtn": None, "h_only": dict(mismatch="none"), "paired": dict(mismatch="paired")}


@pytest.mark.parametrize("name", REQUANT)
def test_quantized_export_changes_the_quantized_projections_only(source, tmp_path, name):
    quantizers = _quantize(source, tmp_path, requant=REQUANT[name])
    before, after = _tensors(source), _tensors(tmp_path)
    assert before.keys() == after.keys()
    changed = {key for key in before if not torch.equal(before[key], after[key])}
    leaves = {
        "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.in_proj_b.weight",
        "linear_attn.in_proj_a.weight", "linear_attn.out_proj.weight", "self_attn.q_proj.weight",
        "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight",
        "mlp.shared_expert.down_proj.weight", "mlp.experts.gate_up_proj", "mlp.experts.down_proj",
    }
    expected = {key for key in before if key.partition(".layers.")[2].partition(".")[2] in leaves and "mtp" not in key}
    assert changed == expected
    # 5 blocks x (6 experts + shared expert) x 3, four linear-attention blocks x 5, one full-attention block x 4.
    assert len(quantizers) == 5 * 7 * 3 + 4 * 5 + 4
    for key in changed:
        assert after[key].dtype == torch.bfloat16
        groups = after[key].float().reshape(-1, 16)
        assert all(len(row.unique()) <= 16 for row in groups[:64])


@pytest.mark.parametrize("name", ["rtn", "paired"])
def test_int4_packs_reproduce_the_export(source, tmp_path, name):
    from auto_quant.export.int4_runtime import apply_int4_dir_to_model, pack_model_from_layer_dir

    quantizers = _quantize(source, tmp_path, requant=REQUANT[name])
    packs = pack_model_from_layer_dir(tmp_path, tmp_path / "int4")
    model, export = (_official().AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16) for path in (source, tmp_path))
    assert apply_int4_dir_to_model(model, packs) == len(quantizers)
    export = export.state_dict()
    assert all(torch.equal(value, export[key]) for key, value in model.state_dict().items())


def test_refinement_lowers_the_divergence_from_the_original(source, tmp_path):
    reference = _official_logits(source).log_softmax(-1)

    def divergence(name):
        _quantize(source, tmp_path / name, requant=REQUANT[name])
        logits = _official_logits(tmp_path / name).log_softmax(-1)
        return float((reference.exp() * (reference - logits)).sum(-1).mean())

    values = {name: divergence(name) for name in REQUANT}
    assert values["paired"] < values["h_only"] < values["rtn"]


def test_results_do_not_depend_on_the_calibration_batch_size(source, tmp_path):
    """Every window is replayed with its own token ids, whatever batch it is in."""
    _quantize(source, tmp_path / "one", batch_size=1, requant=None)
    first, context = _streamed(source, tmp_path / "ctx")
    analyzer = ModelAnalyzer(first)
    banks = []
    for size in (1, 5):
        batches = list(IDS.split(size))
        bank, args, kwargs = driver._capture_block_inputs(first, analyzer, batches, IDS.shape[1], CPU)
        replay = driver._build_block_context(first, analyzer, batches, CPU, args, kwargs)
        for i in range(2):
            layer = context.load_block(analyzer.get_layers(), i, CPU)
            driver._forward_calibration_batches(layer, bank, range(5), replay, i, CPU, update=True)
        banks.append(bank)
    assert (banks[0].float() - banks[1].float()).abs().max() <= 0.02 * banks[0].float().abs().max()


@pytest.mark.parametrize("reference", ["stream", "cache"])
def test_cached_and_streamed_references_agree(source, tmp_path, monkeypatch, reference):
    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference)
    _quantize(source, tmp_path / reference, requant=REQUANT["paired"])
    monkeypatch.delenv("AUTOQUANT_RTN_REFERENCE")
    _quantize(source, tmp_path / "default", requant=REQUANT["paired"])
    one, two = _tensors(tmp_path / reference), _tensors(tmp_path / "default")
    assert all(torch.equal(one[key], two[key]) for key in one)


def _interrupt(monkeypatch, source, out, **options):
    """A run of these options that stops when its third block has been written."""
    persist = driver._persist_block

    def interrupted(session, block):
        persist(session, block)
        if block.index == 2:
            raise KeyboardInterrupt

    with monkeypatch.context() as patched, pytest.raises(KeyboardInterrupt):
        patched.setattr(driver, "_persist_block", interrupted)
        _quantize(source, out, **options)


def test_interrupted_run_resumes_bit_for_bit(source, tmp_path, monkeypatch):
    _quantize(source, tmp_path / "whole", requant=REQUANT["paired"])
    _interrupt(monkeypatch, source, tmp_path / "parts", requant=REQUANT["paired"])
    _quantize(source, tmp_path / "parts", resume=True, requant=REQUANT["paired"])
    one, two = _tensors(tmp_path / "whole"), _tensors(tmp_path / "parts")
    assert all(torch.equal(one[key], two[key]) for key in one)


def test_a_refinement_that_quantized_the_control_inputs_is_not_continued(source, tmp_path, monkeypatch):
    """With 4-bit activations, earlier releases calibrated the gates, mixers and routers on quantized inputs, too."""
    options = dict(a_bits=4, requant=REQUANT["paired"])
    _quantize(source, tmp_path / "whole", **options)
    _interrupt(monkeypatch, source, tmp_path / "parts", **options)
    path = tmp_path / "parts" / MANIFEST_NAME
    written = path.read_text()
    earlier = json.loads(written)
    assert earlier["run_identity"].pop("unquantized_inputs") == "control"
    path.write_text(json.dumps(earlier))
    with pytest.raises(RuntimeError, match="also quantized the activations that the gates"):
        _quantize(source, tmp_path / "parts", resume=True, **options)
    path.write_text(written)
    _quantize(source, tmp_path / "parts", resume=True, **options)
    one, two = _tensors(tmp_path / "whole"), _tensors(tmp_path / "parts")
    assert all(torch.equal(one[key], two[key]) for key in one)


def test_a_gptq_run_of_the_former_default_continues_with_its_objective(source, tmp_path, monkeypatch):
    """GPTQ + ReQuant compared paired outputs only until every initialiser got the complete objective."""
    former = dict(run=driver.run_gptq_family, algorithm="gptq", requant=dict(mismatch="paired", reference_scope="paired"))
    _quantize(source, tmp_path / "whole", **former)
    _interrupt(monkeypatch, source, tmp_path / "parts", **former)
    with pytest.raises(RuntimeError, match="--requant-reference-scope paired"):
        _quantize(source, tmp_path / "parts", resume=True, **{**former, "requant": dict(mismatch="paired")})
    _quantize(source, tmp_path / "parts", resume=True, **former)
    one, two = _tensors(tmp_path / "whole"), _tensors(tmp_path / "parts")
    assert all(torch.equal(one[key], two[key]) for key in one)


@pytest.mark.parametrize("algorithm", ["gptq", "gptaq"])
def test_gptq_family_runs(source, tmp_path, algorithm):
    quantizers = _quantize(
        source, tmp_path, run=driver.run_gptq_family, algorithm=algorithm, requant=dict(mismatch="paired")
    )
    assert len(quantizers) == 129 and _tensors(tmp_path).keys() == _tensors(source).keys()
    assert torch.isfinite(_official_logits(tmp_path)).all()


def test_missing_table_shard_is_reported(source, tmp_path):
    from auto_quant.modeling.disk_layerwise import DiskLayerwiseContext, build_meta_model

    for item in source.iterdir():
        (tmp_path / item.name).symlink_to(item)
    index = json.loads((source / "model.safetensors.index.json").read_text())
    index["weight_map"] = {k: v for k, v in index["weight_map"].items() if "shard_3" not in k}
    (tmp_path / "model.safetensors.index.json").unlink()
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="3 checkpoint shard"):
        DiskLayerwiseContext(tmp_path, build_meta_model(tmp_path), save_dir=None)


def test_in_memory_runs_are_refused_by_the_command_line(source):
    from scripts.run_quantization import _require_streaming_for_qwen4

    with pytest.raises(SystemExit, match="disk-layerwise"):
        _require_streaming_for_qwen4(source)
