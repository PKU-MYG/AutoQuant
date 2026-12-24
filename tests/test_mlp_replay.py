"""Routed experts in several passes, on the replayed MLP: fewer Hessians at a time, equal bits."""
from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from auto_quant.calibration import driver
from auto_quant.kernels.quant_primitives import replace_weight_
from auto_quant.modeling import analyzer
from auto_quant.calibration.mlp_replay import BUDGET_VARIABLE, MLPReplay, split_routed, statistics_budget
from auto_quant.modeling.fused_moe.qwen3_5_moe import LinearQwen3_5MoeSparseMoeBlock
from test_residual_compensation import _config, _run, models  # noqa: F401  (the fixture)


def _counted_run(model, config, batches):
    """``(weights and grids, Phase-2 statistics, calls)`` of a run: forwards of blocks, MLPs, and of some experts alone."""
    model = copy.deepcopy(model)
    calls = {"block": 0, "mlp": 0, "part": 0}
    for block in model.model.layers:
        block.register_forward_pre_hook(lambda *_: calls.__setitem__("block", calls["block"] + 1))
        block.mlp.register_forward_pre_hook(lambda *_: calls.__setitem__("mlp", calls["mlp"] + 1))
    run_experts = LinearQwen3_5MoeSparseMoeBlock.run_experts

    def counted(self, hidden_states, only):
        calls["part"] += 1
        assert 0 < len(only) <= self.num_experts
        run_experts(self, hidden_states, only)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(LinearQwen3_5MoeSparseMoeBlock, "run_experts", counted)
        done, jobs = _run(model, config, batches)
    return done.state_dict(), jobs, calls


def _assert_same(one, other):
    assert one[0].keys() == other[0].keys() and one[1].keys() == other[1].keys()
    for name, tensor in one[0].items():
        assert torch.equal(tensor, other[0][name]), name
    for key, job in one[1].items():
        for part in ("H_orig", "dXXT", "cross", "row_energy"):
            a, b = getattr(job, part), getattr(other[1][key], part)
            assert (a is None and b is None) or torch.equal(a, b), (key, part)


@pytest.mark.parametrize("a_bits", (16, 4))
@pytest.mark.parametrize("algorithm", ("rtn", "gptq", "gptaq"))
@pytest.mark.parametrize("kind", ("moe", "qwen4"))
def test_passes_and_replays_change_no_bit(models, kind, algorithm, a_bits, monkeypatch):
    model, batches = models(kind)
    config = _config(algorithm, a_bits=a_bits)
    with monkeypatch.context() as patch:  # as before there were replays: one pass, every forward a complete one
        patch.setenv(BUDGET_VARIABLE, "1e6")
        patch.setattr(driver, "_expert_replay", lambda *_: None)
        plain = _counted_run(model, config, batches)
    monkeypatch.setenv(BUDGET_VARIABLE, "1e6")
    replayed = _counted_run(model, config, batches)
    monkeypatch.setenv(BUDGET_VARIABLE, "1e-6")  # one expert per pass
    split = _counted_run(model, config, batches)
    _assert_same(plain, replayed)
    _assert_same(plain, split)
    plain, replayed, split = plain[2], replayed[2], split[2]
    assert replayed["block"] < plain["block"] and replayed["mlp"] + replayed["part"] == plain["mlp"]
    assert split["block"] == replayed["block"], "every further pass runs the MLP alone"
    assert split["mlp"] + split["part"] > plain["mlp"]
    if kind == "qwen4":
        assert split["mlp"] == replayed["mlp"], "and of the MLP the experts it is about"


@pytest.mark.parametrize("a_bits", (16, 4))
@pytest.mark.parametrize("algorithm,refined", (("rtn", "paired"), ("gptq", None), ("gptq", "none"), ("gptq", "paired"), ("gptaq", "paired")))
@pytest.mark.parametrize("kind", ("moe", "dense", "qwen4"))
def test_the_inputs_of_linear_attention_share_their_statistics(models, kind, algorithm, refined, a_bits, monkeypatch):
    """``in_proj_*`` read one tensor: one group and one pass instead of four, and the same bits."""
    model, batches = models(kind)
    config = _config(algorithm, a_bits=a_bits, **({} if refined is None else {"mismatch": refined}))
    config.use_requant = refined is not None
    together = _counted_run(model, config, batches)
    apart = {name for name in analyzer._ATTN_IN_PROJ if not name.startswith("in_proj")}
    monkeypatch.setattr(analyzer, "_ATTN_IN_PROJ", apart)
    separate = _counted_run(model, config, batches)
    _assert_same(together, separate)
    assert together[2]["block"] <= separate[2]["block"]
    if algorithm != "rtn":  # the stages of RTN already collected all of them in one pass
        assert together[2]["block"] < separate[2]["block"]


def test_dense_blocks_have_nothing_to_split(models, monkeypatch):
    model, batches = models("dense")
    monkeypatch.setenv(BUDGET_VARIABLE, "1e-6")
    split = _counted_run(model, _config("gptq"), batches)
    monkeypatch.setattr(driver, "_expert_replay", lambda *_: pytest.fail("no routed experts here"))
    _assert_same(split, _counted_run(model, _config("gptq"), batches))


def test_split_routed():
    routed, size = (lambda name: name.startswith("e")), (lambda name: 10)
    groups = ["shared", "e0", "e1", "e2", "other", "e3"]
    assert split_routed(groups, routed, size, 40) == [groups]
    assert split_routed(groups, routed, size, 1e9) == [groups]
    assert split_routed(groups, routed, size, 20) == [["shared", "other", "e0", "e1"], ["e2", "e3"]]
    assert split_routed(groups, routed, size, 0) == [["shared", "other", "e0"], ["e1"], ["e2"], ["e3"]]
    assert split_routed(["shared"], routed, size, 0) == [["shared"]]


def test_the_budget_can_be_given(monkeypatch):
    cpu = torch.device("cpu")
    monkeypatch.delenv(BUDGET_VARIABLE, raising=False)
    assert statistics_budget(cpu) == float("inf")
    monkeypatch.setenv(BUDGET_VARIABLE, "1500")
    assert statistics_budget(cpu) == 1500 * 2**20
    for wrong in ("0", "-3", "much"):
        monkeypatch.setenv(BUDGET_VARIABLE, wrong)
        with pytest.raises(ValueError):
            statistics_budget(cpu)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_automatic_budget_is_half_of_what_is_left(monkeypatch):
    monkeypatch.delenv(BUDGET_VARIABLE, raising=False)
    dev = torch.device("cuda:0")
    before = statistics_budget(dev)
    held = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
    after = statistics_budget(dev)
    del held
    assert 0 < after < before <= torch.cuda.mem_get_info(dev)[1] / 2


class _Branch(nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, z, scale=1.0):
        self.seen.append(z.clone())
        out = z * scale
        z.zero_()  # a branch may write into its input
        return out


def test_a_replay_gives_the_stored_inputs_back():
    cpu, branch = torch.device("cpu"), _Branch()
    replay = MLPReplay(branch, 5, cpu, cpu)
    x = torch.randn(5, 3, 4, dtype=torch.bfloat16)
    for rows in ([0, 1], [2, 3], [4]):
        assert not replay.ready
        with replay.recording(rows):
            branch(x[rows])
    assert replay.ready
    branch.seen.clear()
    for _ in range(2):
        for rows in ([0, 1], [4], [3, 2]):
            replay(rows)
    assert all(torch.equal(a, x[rows]) for a, rows in zip(branch.seen, 2 * ([0, 1], [4], [3, 2])))


@pytest.mark.parametrize("call", (
    lambda m, x: (m(x), m(x)), lambda m, x: m(x, scale=2.0), lambda m, x: m(x, 2.0), lambda m, x: None, lambda m, x: m(x[:1]),
))
def test_other_calls_are_never_replayed(call):
    cpu, branch = torch.device("cpu"), _Branch()
    replay = MLPReplay(branch, 2, cpu, cpu)
    with replay.recording([0, 1]):
        call(branch, torch.randn(2, 3, 4))
    with replay.recording([0, 1]):
        branch(torch.randn(2, 3, 4))
    assert not replay.ready


@pytest.mark.parametrize("device", ("cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))))
def test_a_slice_of_fused_experts_is_replaced_in_place_on_a_gpu(device):
    fused = torch.randn(3, 8, 4, device=device, dtype=torch.bfloat16)
    module, alone = nn.Linear(4, 8, bias=False), nn.Linear(4, 8, bias=False, device=device)
    module.weight = nn.Parameter(fused[1], requires_grad=False)
    before, values = fused.clone(), torch.randn(8, 4, device=device)
    replace_weight_(module, values)
    replace_weight_(alone, values, torch.bfloat16)
    want = values.to(torch.bfloat16)
    assert torch.equal(module.weight, want) and torch.equal(alone.weight, want) and alone.weight.dtype == torch.bfloat16
    shares = module.weight.untyped_storage().data_ptr() == fused.untyped_storage().data_ptr()
    assert shares == (device == "cuda")
    assert torch.equal(fused[0], before[0]) and torch.equal(fused[2], before[2])
    assert alone.weight.untyped_storage().nbytes() == 8 * 4 * 2
