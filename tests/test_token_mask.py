"""``requant.token_mask=cumulative``: extreme-mismatch tokens leave the compensation of every later projection.

* the statistics of a group are those of one target, ``W x_q`` for masked tokens, whatever the batches; ``H`` keeps
  every token;
* a run's selections and statistics equal closed forms on whole-model forwards that never use the calibration driver;
* the mask only grows, survives an interruption, does not depend on the number of ranks and is part of the identity.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp
import yaml

import auto_quant.calibration.driver as driver
import test_calibration_order_resume as resume
from _dependency_models import calibration_batches, clone, linear_inputs
from _residual_models import build_native_model, expected_sites, residual_states
from auto_quant.config import resolve_requant_policy
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.kernels.requant import _add_released_, _fold_site_batch, _GroupStatsHook
from auto_quant.kernels.token_mask import CumulativeTokenMask
from test_rtn_calibration_schedule import _config, recorded_run

ALPHA, BETA, RATIO = 0.5, 0.25, 0.04
MASKED = dict(token_mask="cumulative", token_mask_ratio=RATIO, compensation=ALPHA, residual_compensation=BETA)
WINDOWS, STEPS = 7, 16


def _mask(windows, seqlen, ratio, already=None):
    token_mask = CumulativeTokenMask(windows, seqlen, ratio)
    if already is not None:
        token_mask.mask.view(-1)[already] = True
    return token_mask


# -- one projection group -------------------------------------------------------------------


@pytest.mark.parametrize("ratio", (0.02, 0.3))
@pytest.mark.parametrize("sizes", ((2, 2, 2), (1, 4, 1), (6,)))
def test_statistics_are_those_of_one_masked_target(sizes, ratio):
    g, cols, out, seqlen = torch.Generator().manual_seed(5), 12, 7, 100
    n = 6 * seqlen
    x = torch.randn(n, cols, generator=g)
    fp = x + 0.1 * torch.randn(n, cols, generator=g) * torch.where(torch.rand(n, 1, generator=g) < 0.03, 1e2, 1.0)
    stream, weight = 0.3 * torch.randn(n, out, generator=g), torch.randn(out, cols, generator=g)
    earlier = torch.rand(n, generator=g) < 0.4
    token_mask = _mask(6, seqlen, ratio, earlier)
    writer = {
        "names": ["w"], "site": SimpleNamespace(), "shares": (ALPHA, BETA), "weight": weight, "n_acc": 0,
        "H": torch.zeros(cols, cols), "cross": torch.zeros(out, cols), "site_energy": torch.zeros(out),
        "token_filter": token_mask.filter(range(6)),
    }
    paired = {
        "names": ["p"], "H": torch.zeros(cols, cols), "dXXT": torch.zeros(cols, cols), "n_acc": 0, "cache_pos": 0,
        "use_dxxt": True, "fp_cache": [rows.t() for rows in fp.split([s * seqlen for s in sizes])],
        "row_energy": [(torch.zeros(out), weight)], "token_filter": token_mask.filter(range(6)),
    }
    hook, blocks = _GroupStatsHook(paired, 0), [s * seqlen for s in sizes]
    for a, b, s in zip(x.split(blocks), fp.split(blocks), stream.split(blocks)):
        writer["pending"], writer["pending_fp_x"] = a[None], b.t()
        _fold_site_batch(writer, SimpleNamespace(stream_gap=lambda _site, s=s: s), 0)
        hook(None, (a[None],))
    x, delta, s = x.double(), (fp - x).double(), stream.double()
    # Masked tokens take part in the ranking.
    chosen = delta.square().sum(1).topk(round(ratio * n)).indices
    assert 0 < int(earlier[chosen].sum()) < len(chosen)
    left_out = earlier.clone()
    left_out[chosen] = True
    energy = delta.square().sum(1)
    share = float(energy[left_out].sum() / energy.sum())
    for state in (writer, paired):
        tokens, released, described = state["token_filter"].finish()
        _add_released_(state, released)
        assert sorted(tokens.tolist()) == sorted(chosen.tolist())
        assert described["mismatch_energy_masked"] == pytest.approx(share, rel=1e-5)
    delta[left_out], s[left_out] = 0, 0
    own = delta @ weight.double().t()
    gap = ALPHA * own + BETA * s
    for got, want in (
        (writer["H"], x.t() @ x), (writer["cross"], gap.t() @ x), (writer["site_energy"], gap.square().sum(0)),
        (paired["H"], x.t() @ x), (paired["dXXT"], delta.t() @ x), (paired["row_energy"][0][0], own.square().sum(0)),
    ):
        torch.testing.assert_close(got.double(), 2 / n * want, rtol=2e-5, atol=2e-6)


def test_a_masked_token_falls_back_to_the_local_objective():
    """All tokens masked: no cross statistic and no energy are left, so the row loss is ``(W - Q) H (W - Q)^T``."""
    x, fp, weight = torch.randn(40, 6), torch.randn(40, 6), torch.randn(3, 6)
    token_mask = _mask(2, 20, 0.1, torch.ones(40, dtype=torch.bool))
    state = {
        "names": ["p"], "H": torch.zeros(6, 6), "dXXT": torch.zeros(6, 6), "n_acc": 0, "cache_pos": 0, "use_dxxt": True,
        "fp_cache": [fp.t()], "row_energy": [(torch.zeros(3), weight)], "token_filter": token_mask.filter([0, 1]),
    }
    _GroupStatsHook(state, 0)(None, (x[None],))
    tokens, released, described = state["token_filter"].finish()
    assert len(tokens) == 4 and released[0].shape[0] == 0 and described["mismatch_energy_masked"] == pytest.approx(1.0)
    assert not state["dXXT"].any() and not state["row_energy"][0][0].any()
    torch.testing.assert_close(state["H"], 2 / 40 * x.t() @ x)


def test_a_token_is_a_window_and_a_position():
    token_mask = _mask(3, 4, 0.25)
    x = torch.zeros(12, 2)
    fp = x.clone()
    for row, size in ((1, 5.0), (4, 4.0), (11, 3.0), (6, 1.0)):
        fp[row] = size
    group = token_mask.filter([2, 0, 1])  # rows 0-3 are window 2, 4-7 window 0, 8-11 window 1
    group.split(x[None], fp.t())
    tokens, _, _ = group.finish()
    assert token_mask.add(tokens) == 3 == len(token_mask)
    assert token_mask.mask.nonzero().tolist() == [[0, 0], [1, 3], [2, 1]]
    assert token_mask.add(tokens) == 0
    # Equal streams select nobody.
    group = token_mask.filter([0, 1, 2])
    _, keep, _ = group.split(x[None], x.t())
    assert group.finish()[0].numel() == 0 and keep.tolist() == (~token_mask.mask.view(-1)).tolist()


def _select(x, fp, seqlen, ratio, sizes, order, already=None, device="cpu"):
    """The selection over windows collected in ``order`` and batches of ``sizes`` windows, and the statistics rows it keeps."""
    token_mask = _mask(len(order), seqlen, ratio, already)
    group, rows = token_mask.filter(order), torch.cat([torch.arange(w * seqlen, (w + 1) * seqlen) for w in order])
    kept = []
    for part in rows.split([size * seqlen for size in sizes]):
        delta, keep, released = group.split(x[part][None].to(device), fp[part].t().to(device))
        kept += [delta[keep], released[0]]
    tokens, released, _ = group.finish()
    return sorted(tokens.tolist()), torch.cat([*kept, released[0]]).cpu()


@pytest.mark.parametrize("device", ("cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))))
def test_equal_mismatches_are_ranked_by_token_whatever_the_batches(device):
    windows, seqlen, ratio = 6, 50, 0.1
    count, g = round(windows * seqlen * ratio), torch.Generator().manual_seed(3)
    size = torch.randint(0, 4, (windows * seqlen,), generator=g).float()  # four values: the boundary is always a tie
    x = torch.zeros(windows * seqlen, 3)
    fp = torch.cat([size[:, None], x[:, 1:]], 1)
    already = torch.rand(windows * seqlen, generator=g) < 0.3
    want = sorted(sorted(range(len(size)), key=lambda t: (-size[t], t))[:count])
    assert size[want].min() > 0 and int((size == size[want].min()).sum()) > int((size[want] == size[want].min()).sum())
    left = already.clone()
    left[want] = True
    for sizes in ((6,), (1,) * 6, (2, 2, 2), (4, 2), (1, 3, 2)):
        for order in (range(6), (5, 2, 0, 1, 4, 3)):
            tokens, rows = _select(x, fp, seqlen, ratio, sizes, list(order), already, device)
            assert tokens == want, (sizes, order)
            assert rows.shape[0] == int((~left).sum()) and rows.sum() == size[~left].sum()


@pytest.mark.parametrize("split", (([0, 1, 2], [3, 4, 5]), ([4, 1], [0, 5, 3, 2]), ([0], [1, 2], [3, 4, 5]), ([0, 1, 2, 3, 4, 5], [])))
def test_equal_mismatches_are_ranked_by_token_whatever_the_ranks(split, monkeypatch):
    from auto_quant.utils import distributed

    g = torch.Generator().manual_seed(3)
    size = torch.randint(0, 4, (300,), generator=g).float()
    x, fp = torch.zeros(300, 2), torch.stack([size, torch.zeros(300)], 1)
    whole, rest = _select(x, fp, 50, 0.1, (6,), list(range(6)))

    def finish(windows, gather):
        monkeypatch.setattr(distributed, "all_gather_objects", gather)
        group, rows = _mask(6, 50, 0.1).filter(windows), []
        for w in windows:
            delta, keep, released = group.split(x[w * 50 : (w + 1) * 50][None], fp[w * 50 : (w + 1) * 50].t())
            rows += [delta[keep], released[0]]
        tokens, released, _ = group.finish()
        return sorted(tokens.tolist()), sum(float(r.sum()) for r in (*rows, *released[:1]))

    parts = []
    for windows in split:
        finish(windows, lambda mine: parts.append(mine) or [mine])
    results = [finish(windows, lambda mine: parts) for windows in split]
    assert all(tokens == whole for tokens, _ in results)
    assert sum(kept for _, kept in results) == float(rest.sum())


def test_fewer_mismatches_than_the_mask_selects():
    """Tokens both streams agree on are never selected, not even to fill the share up."""
    x, fp = torch.zeros(80, 2), torch.zeros(80, 2)
    fp[[7, 61], 0] = 1.0
    for sizes in ((4,), (1, 1, 1, 1), (3, 1)):
        tokens, rows = _select(x, fp, 20, 0.1, sizes, [0, 1, 2, 3])
        assert tokens == [7, 61] and rows.shape[0] == 78 and not rows.any()


def test_unusable_statistics_are_refused():
    token_mask = _mask(2, 4, 0.25)
    group = token_mask.filter([0, 1])
    group.split(torch.zeros(1, 4, 2), torch.ones(2, 4))
    with pytest.raises(RuntimeError, match="4 tokens were collected, expected 8"):
        group.finish()
    group.split(torch.zeros(1, 4, 2), torch.full((2, 4), float("nan")))
    with pytest.raises(FloatingPointError, match="NaN or infinite"):
        group.finish()
    with pytest.raises(ValueError, match="saved token mask"):
        token_mask.restore_(torch.zeros(2, 5, dtype=torch.bool))


# -- a run ----------------------------------------------------------------------------------


@pytest.fixture
def selections(monkeypatch):
    """``[(layer, names, tokens masked before, selected tokens)]`` of every group, in solving order."""
    seen, real = [], driver.requant_layer

    def layer_call(layer, full, groups, index, *args, token_mask=None, **kwargs):
        before = None if token_mask is None else token_mask.mask.clone()
        real_add = CumulativeTokenMask.add

        def add(self, tokens):
            seen.append((index, stage.pop(0), before, tokens.clone()))
            return real_add(self, tokens)

        stage = [list(names) for names in groups]
        with monkeypatch.context() as patch:
            patch.setattr(CumulativeTokenMask, "add", add)
            return real(layer, full, groups, index, *args, token_mask=token_mask, **kwargs)

    monkeypatch.setattr(driver, "requant_layer", layer_call)
    return seen


def _calibration():
    return calibration_batches(windows=WINDOWS, steps=STEPS)


def _run(original, batches=None, **requant):
    model = clone(original)
    with recorded_run(model) as record:
        quantizers = driver.run_rtn(model, _config(**requant), batches or _calibration(), device="cpu", seqlen=STEPS)
    return model, record, quantizers


@pytest.mark.parametrize("reference", ("stream", "cache"))
def test_a_run_solves_the_masked_problems(monkeypatch, selections, reference):
    """Every selection and statistic against closed forms on the finished model (committed predecessors only)."""
    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference)
    original, batches = build_native_model(("full_attention",) * 3, mlp="dense"), _calibration()
    model, record, _ = _run(original, **MASKED)
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    after, before = residual_states(model, batches), residual_states(original, batches)
    weights = {name: p.detach().double() for name, p in original.named_parameters()}
    n = WINDOWS * STEPS
    count, masked, checked = round(RATIO * n), torch.zeros(n, dtype=torch.bool), 0
    assert [len(names) for _, names, _, _ in selections] == [3, 1, 2, 1] * 3
    for layer, names, mask_before, tokens in selections:
        assert torch.equal(mask_before.view(-1), masked), (layer, names)  # nothing earlier is revisited
        x, delta = student[layer, names[0]], teacher[layer, names[0]] - student[layer, names[0]]
        want = delta.square().sum(1).topk(count).indices if delta.any() else torch.empty(0, dtype=torch.long)
        assert sorted(tokens.tolist()) == sorted(want.tolist()), (layer, names)
        masked[tokens] = True
        delta[masked] = 0
        site = expected_sites(original)[layer].get(names[0])
        for name in names:
            job, W = record.jobs[layer, name], weights[f"model.layers.{layer}.{name}.weight"]
            gap = delta @ W.t()
            if site is not None:
                key = "h" if site == "attention" else "r"
                error = before[layer][key] - after[layer][key]
                error[masked] = 0
                gap = ALPHA * gap + BETA * error
                torch.testing.assert_close(job["cross"], 2 / n * gap.t() @ x, rtol=2e-3, atol=3e-5)
            else:
                torch.testing.assert_close(job["dXXT"], 2 / n * delta.t() @ x, rtol=2e-3, atol=3e-5)
            torch.testing.assert_close(job["energy"], 2 / n * gap.square().sum(0), rtol=2e-3, atol=3e-5)
            torch.testing.assert_close(job["H"], 2 / n * x.t() @ x, rtol=2e-3, atol=3e-5)
            checked += 1
    assert checked == 21 and count < int(masked.sum()) < n


def test_reference_modes_batches_and_repeats_agree(monkeypatch):
    original, runs = build_native_model(mlp="dense"), []
    for reference in ("stream", "cache", "stream"):
        monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference)
        runs.append(_run(original, **MASKED)[0].state_dict())
    for name, tensor in runs[0].items():
        assert all(torch.equal(tensor, other[name]) for other in runs[1:]), name


def test_without_the_mask_nothing_changes(selections):
    original = build_native_model(mlp="dense")
    plain = _run(original, compensation=ALPHA, residual_compensation=BETA)[0].state_dict()
    off = _run(original, compensation=ALPHA, residual_compensation=BETA, token_mask="none", token_mask_ratio=0.5)[0]
    assert all(torch.equal(tensor, plain[name]) for name, tensor in off.state_dict().items()) and not selections
    masked = _run(original, **MASKED)[0].state_dict()
    assert any(not torch.equal(tensor, plain[name]) for name, tensor in masked.items()) and selections


def test_a_gated_shared_expert_is_refused():
    with pytest.raises(NotImplementedError, match="requant.token_mask covers residual writers"):
        _run(build_native_model(mlp="moe"), **MASKED)


# -- interruption ---------------------------------------------------------------------------


@pytest.fixture
def interrupted(tmp_path, monkeypatch):
    """A full run and one stopped before its last block, with the final mask of the full run."""
    monkeypatch.setitem(resume.RUNS, "masked", ("native-dense", lambda: resume._config("rtn", **MASKED), None))
    reference, src, config, _ = resume._case(tmp_path, "masked")
    masks, real = [], driver._open_session
    monkeypatch.setattr(driver, "_open_session", lambda *a, **k: masks.append(real(*a, **k)) or masks[-1])
    resume._run(reference, src, tmp_path / "full", config)
    resume._crash(reference, src, tmp_path / "out", config)
    full, crashed = (opened.token_mask.mask.clone() for opened in masks)
    assert 0 < int(crashed.sum()) < int(full.sum())
    return SimpleNamespace(
        run=lambda config=config: resume._run(reference, src, tmp_path / "out", config, resume=True),
        out=tmp_path / "out", full=tmp_path / "full", mask=full, sessions=masks,
    )


def test_an_interrupted_run_continues_with_its_mask(interrupted):
    ctx = interrupted.run()
    assert ctx.start_layer == 2
    resume._assert_same_layers(interrupted.out, interrupted.full)
    assert torch.equal(interrupted.sessions[-1].token_mask.mask, interrupted.mask)


def test_a_boundary_without_its_mask_is_not_continued(interrupted, monkeypatch):
    """Without the mask of its newest boundary a run goes back instead of starting that block with an empty one."""
    real = driver.ActivationCheckpoint.tensor_info
    monkeypatch.setattr(
        driver.ActivationCheckpoint, "tensor_info",
        lambda self, name: None if name == "token_mask" and self.get("layer_index") == 1 else real(self, name),
    )
    assert interrupted.run().start_layer == 1
    resume._assert_same_layers(interrupted.out, interrupted.full)


@pytest.mark.parametrize("change", (
    dict(token_mask="none"), dict(token_mask_ratio=2 * RATIO), dict(residual_compensation=0.5),
))
def test_another_mask_does_not_continue_a_checkpoint(interrupted, change):
    with pytest.raises(RuntimeError, match="different run"):
        interrupted.run(resume._config("rtn", **(MASKED | change)))


def test_fingerprints():
    """An unused ratio is no difference, and runs without a mask keep the fingerprints they had."""
    def prints(**requant):
        config = _config(**requant)
        return driver._config_fingerprint(config), driver._effective_config_fingerprint(config)

    assert prints() == prints(token_mask_ratio=0.5)
    assert "token_mask" not in driver._fingerprint_payload(_config())["requant"]
    assert len({prints(), prints(token_mask="cumulative"), prints(token_mask="cumulative", token_mask_ratio=0.01)}) == 3


# -- settings -------------------------------------------------------------------------------


@pytest.mark.parametrize("requant", (
    dict(mismatch="none"), dict(compensation=0.0), dict(reference_scope="paired"), dict(arithmetic="historical"),
    dict(precision="mixed"), dict(token_weight="mismatch"), dict(reader_weight="mismatch"), dict(dir_comp="gate"),
))
def test_what_the_mask_does_not_cover_is_refused(requant):
    with pytest.raises(AutoQuantConfigurationError, match="requant.token_mask=cumulative"):
        resolve_requant_policy(_config(token_mask="cumulative", **requant))


def test_settings_are_checked(monkeypatch):
    for ratio in (0.0, 1.0, -0.1, float("nan"), "many"):
        with pytest.raises(AutoQuantConfigurationError, match="token_mask_ratio"):
            resolve_requant_policy(_config(token_mask="cumulative", token_mask_ratio=ratio))
    config = _config(token_mask="cumulative")
    config.algorithm = "gptq"
    with pytest.raises(AutoQuantConfigurationError, match="quant.algorithm=gptq"):
        resolve_requant_policy(config)
    assert not resolve_requant_policy(_config(token_mask="cumulative", use_requant=False)).masks_tokens
    policy = resolve_requant_policy(_config(token_mask="cumulative", residual_compensation=0.25))
    assert policy.masks_tokens and policy.token_mask_ratio == 0.001
    recorded = {"residual_compensation": 0.25, "token_mask": "cumulative", "token_mask_ratio": 0.001}
    assert policy.non_default() == recorded and policy.experimental() == policy.summary()["experimental"] == {}
    assert {name: policy.summary()[name] for name in recorded} == recorded and "experimental" not in policy.describe()
    monkeypatch.setenv("AQ_ABLATION_ARM", "W")
    with pytest.raises(AutoQuantConfigurationError, match="AQ_ABLATION_ARM"):
        _run(build_native_model(mlp="dense"), **MASKED)


def test_preset_and_command_line_name_the_same_run(monkeypatch):
    import scripts.run_quantization as cli

    preset = Path(cli.__file__).parents[1] / "configs/w3a16/rtn-requant-token-mask.yaml"

    def config(*argv):
        monkeypatch.setattr(sys, "argv", ["run_quantization.py", *argv])
        return cli._experiment_from_args(cli.get_args())

    from_preset = config("--config", str(preset)).quant
    from_options = config(
        "--pretrained-model", "m", "--quantized-model-dir", "out", "--algorithm", "rtn", "--bits", "3",
        "--group-size", "128", "--requant",
        "--requant-strategy", "parallel_greedy", "--requant-residual-compensation", "0.25",
        "--requant-token-mask", "cumulative", "--no-cross-head-hadamard",
    ).quant
    for quant in (from_preset, from_options):
        policy = resolve_requant_policy(quant)
        assert (policy.token_mask, policy.token_mask_ratio) == ("cumulative", 0.001)
        assert (policy.compensation, policy.residual_compensation) == (0.5, 0.25)
        assert quant.rotation.enabled and quant.rotation.online_compensation and quant.clip_scale_search
    preset_run, options_run = (driver._effective_fingerprint_payload(quant) for quant in (from_preset, from_options))
    assert preset_run.pop("act_order") is not options_run.pop("act_order")  # GPTQ only
    assert preset_run == options_run
    assert config("--config", str(preset), "--requant-token-mask", "none").quant.requant.token_mask == "none"


# -- rotation -------------------------------------------------------------------------------


@pytest.mark.parametrize("streamed", (False, True), ids=("memory", "disk"))
def test_r4_is_in_force_in_quantization_and_evaluation(streamed, tmp_path, monkeypatch):
    """The statistics are those of R4-rotated ``down_proj`` inputs, and the evaluation loads the transforms again."""
    from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear
    from eval.checkpoint import load_eval_checkpoint_config
    from eval.model_loader import load_eval_model
    from test_checkpoint_integrity import _quantize
    from test_quarot import R4, _disk, _original
    from test_rotation_exactness import _logits

    settings = dict(requant=MASKED | dict(strategy="parallel_greedy"))
    masks, real, wrapped = [], driver._open_session, []

    def opened(*args, **kwargs):
        masks.append(real(*args, **kwargs))
        return masks[-1]

    real_stage = driver.requant_layer

    def stage(layer, *args, **kwargs):
        wrapped.append(sum(isinstance(module, OnlineHadamardLinear) for module in layer.modules()))
        return real_stage(layer, *args, **kwargs)

    monkeypatch.setattr(driver, "_open_session", opened)
    monkeypatch.setattr(driver, "requant_layer", stage)
    out, model = tmp_path / "out", _original("qwen3")
    if streamed:
        model.save_pretrained(tmp_path / "source")
        _disk(tmp_path / "source", out, R4, **settings)
    else:
        run = _quantize(model, rotation=R4, **settings)
        run.export(str(out))
    assert wrapped and set(wrapped) == {1} and len(masks[0].token_mask) > 0
    config = load_eval_checkpoint_config(out)
    assert config.rotate and config.online_compensation and not config.cross_head_hadamard and config.needs_runtime_hadamard
    loaded, _ = load_eval_model(out, dtype=torch.float32)
    online = [name for name, module in loaded.named_modules() if isinstance(module, OnlineHadamardLinear)]
    assert len(online) == loaded.config.num_hidden_layers and all(name.endswith("mlp.down_proj") for name in online)
    if not streamed:
        assert torch.equal(_logits(loaded), _logits(run.model))


# -- ranks ----------------------------------------------------------------------------------


def _rank(rank, init_file, out_dir):
    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    try:
        # One rank holds the outliers: its share of the selection is not half.
        g = torch.Generator().manual_seed(2)
        x, scale = torch.randn(5, 8, 6, generator=g), torch.ones(5, 8, 1)
        scale[0], scale[4, 3] = 20.0, 30.0
        delta, weight = scale * torch.randn(5, 8, 6, generator=g), torch.randn(3, 6, generator=g)
        windows = [0, 1, 2] if rank == 0 else [3, 4]
        token_mask = _mask(5, 8, 0.2, torch.tensor([1, 39]))
        state = {
            "names": ["p"], "H": torch.zeros(6, 6), "dXXT": torch.zeros(6, 6), "n_acc": 0, "cache_pos": 0,
            "use_dxxt": True, "fp_cache": [(x + delta)[w].t() for w in windows],
            "row_energy": [(torch.zeros(3), weight)], "token_filter": token_mask.filter(windows),
        }
        hook = _GroupStatsHook(state, 0)
        for w in windows:
            hook(None, (x[w][None],))
        tokens, released, described = state["token_filter"].finish()
        _add_released_(state, released)
        model = clone(build_native_model(("full_attention",) * 2, mlp="dense"))
        os.environ["AUTOQUANT_RTN_REFERENCE"] = "stream"
        sessions, real = [], driver._open_session
        driver._open_session = lambda *a, **k: sessions.append(real(*a, **k)) or sessions[-1]
        driver.run_rtn(
            model, _config(**MASKED), calibration_batches(windows=WINDOWS, steps=STEPS, batch=1), device="cpu",
            seqlen=STEPS, expert_parallel_solve="true",
        )
        torch.save({
            "tokens": tokens, "energy": described["mismatch_energy_masked"], "dXXT": state["dXXT"] * state["n_acc"],
            "row_energy": state["row_energy"][0][0] * state["n_acc"], "x": x, "delta": delta, "weight": weight,
            "mask": sessions[0].token_mask.mask, "state": model.state_dict(), "shard": sessions[0].local_js,
        }, os.path.join(out_dir, f"{rank}.pt"))
    finally:
        dist.destroy_process_group()


def test_two_ranks_select_over_the_whole_calibration_set(monkeypatch):
    with tempfile.TemporaryDirectory() as out_dir:
        mp.spawn(_rank, args=(os.path.join(out_dir, "init"), out_dir), nprocs=2, join=True)
        one, two = (torch.load(os.path.join(out_dir, f"{rank}.pt"), weights_only=False) for rank in range(2))
    x, delta = (one[key].reshape(40, 6).double() for key in ("x", "delta"))
    energy = delta.square().sum(1)
    want = energy.topk(8).indices
    assert sorted(one["tokens"].tolist()) == sorted(two["tokens"].tolist()) == sorted(want.tolist())
    left_out = torch.zeros(40, dtype=torch.bool)
    left_out[want] = left_out[1] = left_out[39] = True
    assert one["energy"] == two["energy"] == pytest.approx(float(energy[left_out].sum() / energy.sum()), rel=1e-5)
    delta[left_out] = 0
    torch.testing.assert_close((one["dXXT"] + two["dXXT"]).double(), 2 * delta.t() @ x, rtol=1e-4, atol=1e-4)
    mine = delta @ one["weight"].double().t()
    torch.testing.assert_close((one["row_energy"] + two["row_energy"]).double(), 2 * mine.square().sum(0), rtol=1e-4, atol=1e-4)
    # A whole run: both ranks end with one mask and one model, the mask that a single process finds.
    assert sorted(one["shard"] + two["shard"]) == list(range(WINDOWS)) and one["shard"] and two["shard"]
    assert torch.equal(one["mask"], two["mask"])
    assert all(torch.equal(tensor, two["state"][name]) for name, tensor in one["state"].items())
    sessions, real = [], driver._open_session
    monkeypatch.setattr(driver, "_open_session", lambda *a, **k: sessions.append(real(*a, **k)) or sessions[-1])
    alone, _, _ = _run(
        build_native_model(("full_attention",) * 2, mlp="dense"),
        batches=calibration_batches(windows=WINDOWS, steps=STEPS, batch=1), **MASKED,
    )
    assert torch.equal(sessions[0].token_mask.mask, one["mask"])
    for name, tensor in alone.state_dict().items():
        torch.testing.assert_close(tensor, one["state"][name], rtol=1e-5, atol=1e-5)
