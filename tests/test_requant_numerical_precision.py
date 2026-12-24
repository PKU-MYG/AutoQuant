"""Numerical precision and coefficient propagation of the reference-stream statistics (CPU).

* the residual of a paired or explicit-target statistic is formed before it is
  scaled: exactly 0 for equal streams, accurate near 0, independent of how the
  stream is cut into batches; ``historical`` is the previous arithmetic bit for bit
* no reference scale (zero median energy): the H-only problem, never NaN weights
* NaN / Inf statistics are refused with the site's name
* ``requant.compensation`` reaches direction-aware compensation, once, and is
  part of the identity of such a run
"""
from __future__ import annotations

import copy
import logging
import math
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from auto_quant import GPTQConfig
from auto_quant.algorithms.quantization.act import ActQuantWrapper
from auto_quant.algorithms.transforms.rotation import RotationConfig
from auto_quant.calibration import driver
from auto_quant.calibration.driver import (
    _checkpoint_run_identity,
    _config_fingerprint,
    _effective_config_fingerprint,
    _identity_hint,
    run_gptq_family,
    run_rtn,
)
from auto_quant.calibration.residual_targets import ResidualTargets
from auto_quant.config import QuantConfig, ReQuantHParams, resolve_requant_policy
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.kernels import dir_comp
from auto_quant.kernels.cross_layer_val import CrossLayerValidator
from auto_quant.kernels.hessian import (
    accumulate_hessian_,
    accumulate_target_,
    get_residual_arithmetic,
    residual_arithmetic,
)
from auto_quant.kernels.requant import _require_finite_statistics
from auto_quant.modeling.resume_checkpoints import identity_changes
from test_requant_compensation_gamma import _tiny_qwen3_and_batches

F32, F64 = torch.float32, torch.float64


# -- operands ------------------------------------------------------------------

def _operands(n=400, d_in=48, d_out=20, seed=3, gap=0.1, spike=1.0):
    """``(X_q, X_f, W, T, omega)``, tokens in rows; bfloat16 streams like a real run."""
    gen = torch.Generator().manual_seed(seed)
    X_q = torch.randn(n, d_in, generator=gen)
    X_q[0] *= spike
    X_f = X_q + gap * torch.randn(n, d_in, generator=gen)
    W = (0.1 * torch.randn(d_out, d_in, generator=gen)).bfloat16()
    T = X_q @ W.float().t() + gap * torch.randn(n, d_out, generator=gen)
    omega = torch.rand(n, generator=gen) * 0.9 + 0.1
    return X_q, X_f, W, T, omega


def _paired(X_q, X_f, W, omega, dtype, cuts=(), order=None, row_energy=True):
    d_in = X_q.shape[1]
    H, dXXT = torch.zeros(d_in, d_in, dtype=dtype), torch.zeros(d_in, d_in, dtype=dtype)
    energy, n = torch.zeros(W.shape[0], dtype=dtype), 0
    for idx in _batches(X_q.shape[0], cuts, order):
        n = accumulate_hessian_(
            H, n, X_q[idx], dXXT=dXXT, fp_inp=X_f[idx].t(),
            row_energy=[(energy, W)] if row_energy else None,
            token_weight=None if omega is None else omega[idx],
        )
    return H, dXXT, energy


def _explicit(X_q, T, W, omega, dtype, cuts=(), order=None, **extra):
    H = torch.zeros(X_q.shape[1], X_q.shape[1], dtype=dtype)
    cross, energy, n = torch.zeros(W.shape, dtype=dtype), torch.zeros(W.shape[0], dtype=dtype), 0
    for idx in _batches(X_q.shape[0], cuts, order):
        n = accumulate_target_(
            H, cross, energy, n, X_q[idx], T[idx], W,
            token_weight=None if omega is None else omega[idx],
            **{key: value[idx] for key, value in extra.items()},
        )
    return H, cross, energy


def _batches(n, cuts, order):
    index = torch.arange(n) if order is None else order
    edges = [0, *cuts, n]
    return [index[a:b] for a, b in zip(edges, edges[1:])]


def _exact(X_q, omega, residual):
    """``((2/n) sum w x x', (2/n) sum w r x', (2/n) sum w r^2)`` in float64 from float64 operands."""
    n = X_q.shape[0]
    x, r = X_q.double(), residual.double()
    w = (torch.ones(n) if omega is None else omega).double().unsqueeze(1)
    return (2 / n) * x.t() @ (w * x), (2 / n) * r.t() @ (w * x), (2 / n) * (w * r.square()).sum(dim=0)


def _rel(got, want):
    return float((got.double() - want.double()).norm() / want.double().norm())


# -- the residual is formed first ------------------------------------------------

@pytest.mark.parametrize("dtype", [F32, F64])
@pytest.mark.parametrize("weighted", [False, True])
def test_equal_streams_leave_exactly_nothing_to_compensate(dtype, weighted):
    X_q, _, W, _, omega = _operands(spike=4096.0)
    omega = omega if weighted else None
    H, dXXT, energy = _paired(X_q, X_q, W, omega, dtype, cuts=(87, 207))
    assert not dXXT.any() and not energy.any()
    # A target the weight reproduces exactly (one power of two per output: no product is rounded).
    W_unit = 0.5 * torch.eye(W.shape[0], W.shape[1])
    H_t, cross, energy = _explicit(X_q, X_q @ W_unit.t(), W_unit, omega, dtype, cuts=(87, 207))
    assert not cross.any() and not energy.any()
    assert H.any() and torch.equal(H, H_t.t()) or _rel(H, H_t) < 1e-6


def test_historical_arithmetic_left_rounding_noise_there():
    """The control: scaling first rounds the two equal operands differently."""
    X_q, _, W, _, omega = _operands(spike=4096.0)
    with residual_arithmetic("historical"):
        _, dXXT, energy = _paired(X_q, X_q, W, omega, F32, cuts=(87, 207))
    assert dXXT.any() and energy.any()
    assert get_residual_arithmetic() == "corrected"  # the context restored it


@pytest.mark.parametrize("gap,spike", [(1e-3, 1.0), (1e-3, 1e3), (1.0, 1e3), (0.1, 1.0)])
def test_float32_statistics_near_zero_and_at_high_magnitude(gap, spike):
    X_q, X_f, W, T, omega = _operands(gap=gap, spike=spike)
    want = _exact(X_q, omega, X_f.double() - X_q.double())
    energy_want = _exact(X_q, omega, (X_f.double() - X_q.double()) @ W.double().t())[2]
    H, dXXT, energy = _paired(X_q, X_f, W, omega, F32, cuts=(87, 207))
    assert _rel(H, want[0]) < 1e-6 and _rel(dXXT, want[1]) < 2e-6 and _rel(energy, energy_want) < 2e-6

    # Explicit target: T and W D are recorded in float32 at the size of the outputs, so
    # their own rounding bounds what the difference can still resolve ...
    want = _exact(X_q, omega, T.double() - X_q.double() @ W.double().t())
    _, cross, energy = _explicit(X_q, T, W, omega, F32, cuts=(87, 207))
    with residual_arithmetic("historical"):
        _, cross_old, energy_old = _explicit(X_q, T, W, omega, F32, cuts=(87, 207))
    assert _rel(cross, want[1]) <= 1.05 * _rel(cross_old, want[1]) + 1e-7
    assert _rel(energy, want[2]) <= 1.05 * _rel(energy_old, want[2]) + 1e-7
    # ... unless the caller constructed the residual itself.
    M = gap * torch.randn(T.shape, generator=torch.Generator().manual_seed(9))
    want = _exact(X_q, omega, M)
    _, cross, energy = _explicit(X_q, T, W, omega, F32, cuts=(87, 207), residual=M)
    assert _rel(cross, want[1]) < 2e-6 and _rel(energy, want[2]) < 2e-6


@pytest.mark.parametrize("arithmetic", ["corrected", "historical"])
def test_batches_and_their_order_do_not_matter(arithmetic):
    X_q, X_f, W, T, omega = _operands(gap=0.01, spike=100.0)
    n = X_q.shape[0]
    order = torch.randperm(n, generator=torch.Generator().manual_seed(1))
    # What float32 can resolve: the statistics of the operands' magnitudes, not of their small difference.
    x_abs, t_abs = X_q.abs(), (X_q.abs() @ W.float().abs().t()).maximum(T.abs())
    paired_scale = _exact(x_abs, omega, x_abs)[0], _exact(x_abs, omega, x_abs @ W.float().abs().t())[2]
    target_scale = _exact(x_abs, omega, t_abs)
    scales = (paired_scale[0], *paired_scale, *target_scale)
    with residual_arithmetic(arithmetic):
        one = _paired(X_q, X_f, W, omega, F32) + _explicit(X_q, T, W, omega, F32)
        for cuts, perm in (((1, 2, 190), None), ((87, 207), None), ((133, 134, 399), order)):
            cut = _paired(X_q, X_f, W, omega, F32, cuts, perm) + _explicit(X_q, T, W, omega, F32, cuts, perm)
            for a, b, scale in zip(cut, one, scales):
                assert float((a.double() - b.double()).norm()) < 2e-6 * float(scale.norm())
            if arithmetic == "corrected":  # relative to the small difference itself
                assert max(_rel(a, b) for a, b in zip(cut[:3], one[:3])) < 2e-6


def _historical_paired(H, dXXT, energies, n_acc, inp, fp_inp, token_weight):
    """``accumulate_hessian_`` of commit 15ffe45, written out (float32, one device)."""
    inp = inp.reshape(-1, inp.shape[-1]).t()
    tmp = inp.shape[1]
    factor = n_acc / (n_acc + tmp)
    H.mul_(factor); dXXT.mul_(factor)
    for acc, _ in energies:
        acc.mul_(factor)
    n_acc += tmp
    inp = math.sqrt(2 / n_acc) * inp.float()
    root = None
    if token_weight is not None:
        root = token_weight.reshape(1, -1).to(F32).sqrt()
        inp = inp * root
    H.add_(inp.matmul(inp.t()))
    fp_row = fp_inp.to(F32)
    if root is not None:
        fp_row = fp_row * root
    delta = fp_row * math.sqrt(2 / n_acc) - inp
    dXXT.add_(delta.matmul(inp.t()))
    for acc, weight in energies:
        acc.add_((weight.to(F32) @ delta).double().square().sum(dim=1).to(acc.dtype))
    return n_acc


def _historical_target(H, cross, energy, n_acc, feat, target, weight, token_weight, radial=None):
    """``accumulate_target_`` of commit 15ffe45, written out (float32, one device)."""
    tmp = feat.shape[0]
    factor = n_acc / (n_acc + tmp)
    H.mul_(factor); cross.mul_(factor); energy.mul_(factor)
    n_acc += tmp
    scale = math.sqrt(2 / n_acc)
    feat = feat.to(F32) * scale
    residual = target.to(F32) * scale
    if token_weight is not None:
        root = token_weight.reshape(-1, 1).to(F32).sqrt()
        feat, residual = feat * root, residual * root
    H.add_(feat.t().matmul(feat))
    residual.sub_(feat.matmul(weight.to(F32).t()))
    if radial is not None:
        residual.sub_(radial * (radial * residual).sum(dim=1, keepdim=True))
    cross.add_(residual.t().matmul(feat))
    energy.add_(residual.double().square().sum(dim=0).to(energy.dtype))
    return n_acc


@pytest.mark.parametrize("weighted", [False, True])
def test_historical_arithmetic_is_the_previous_code_bit_for_bit(weighted):
    X_q, X_f, W, T, omega = _operands(gap=0.01, spike=1000.0)
    X_q, X_f, T = X_q.bfloat16(), X_f.bfloat16(), T.bfloat16()
    omega = omega if weighted else None
    radial = F.normalize(torch.randn(T.shape, generator=torch.Generator().manual_seed(2)), dim=1)
    d_in, d_out = X_q.shape[1], W.shape[0]
    want_p = [torch.zeros(d_in, d_in), torch.zeros(d_in, d_in), torch.zeros(d_out)]
    want_t = [torch.zeros(d_in, d_in), torch.zeros(d_out, d_in), torch.zeros(d_out)]
    want_r = [torch.zeros(d_in, d_in), torch.zeros(d_out, d_in), torch.zeros(d_out)]
    n = 0
    for idx in _batches(X_q.shape[0], (87, 207), None):
        w = None if omega is None else omega[idx]
        _historical_paired(want_p[0], want_p[1], [(want_p[2], W)], n, X_q[idx], X_f[idx].t(), w)
        _historical_target(*want_t, n, X_q[idx], T[idx], W, w)
        n = _historical_target(*want_r, n, X_q[idx], T[idx], W, w, radial[idx])
    with residual_arithmetic("historical"):
        got = (
            _paired(X_q, X_f, W, omega, F32, (87, 207)) + _explicit(X_q, T, W, omega, F32, (87, 207))
            + _explicit(X_q, T, W, omega, F32, (87, 207), radial=radial)
        )
    for a, b in zip(got, want_p + want_t + want_r):
        assert torch.equal(a, b)


def test_the_two_arithmetics_share_the_hessian_bit_for_bit():
    X_q, X_f, W, T, omega = _operands(gap=0.3)
    new = _paired(X_q, X_f, W, omega, F32, (100,)) + _explicit(X_q, T, W, omega, F32, (100,))
    with residual_arithmetic("historical"):
        old = _paired(X_q, X_f, W, omega, F32, (100,)) + _explicit(X_q, T, W, omega, F32, (100,))
    assert torch.equal(new[0], old[0]) and torch.equal(new[3], old[3])


def test_target_statistics_check_the_residual():
    X_q, _, W, T, _ = _operands()
    acc = lambda: (torch.zeros(48, 48), torch.zeros(20, 48), torch.zeros(20), 0)  # noqa: E731
    with pytest.raises(ValueError, match="target or a directly constructed residual"):
        accumulate_target_(*acc(), X_q, None, W)
    with pytest.raises(ValueError, match="same tokens"):
        accumulate_target_(*acc(), X_q, None, W, residual=T[:-1])
    with pytest.raises(ValueError, match="residual arithmetic"):
        with residual_arithmetic("exact"):
            pass


# -- no reference scale ------------------------------------------------------------

def _targets(end: torch.Tensor, median: float, *, start=None) -> ResidualTargets:
    obj = ResidualTargets.__new__(ResidualTargets)
    obj.keep, obj._cursor, obj._role, obj.class_counts = False, 0, "student", {}
    obj._teacher = [{"y": end, "h": end}]
    obj._now = {} if start is None else {"h": start}
    obj.median_energy = {"y": median, "h": median}
    obj.norm_eps = 1e-6
    return obj


@pytest.mark.parametrize("mode", ["mismatch", "rmsnorm", "rmsnorm_sym", "rms"])
def test_token_weights_without_a_reference_scale_are_one(mode):
    end, feat = torch.zeros(5, 8), torch.ones(5, 2)
    target = torch.zeros(5, 8)
    target[3:] = 1.0  # 0/0 for three tokens, 0/m^2 for two
    obj, site = _targets(end, 0.0), SimpleNamespace(end="y", name="mlp.down_proj")
    assert obj.zero_scale("y")
    omega = obj.token_weights(site, mode, feat=feat, target=target, weight=torch.zeros(8, 2))
    assert torch.equal(omega, torch.ones(5))


def test_a_silent_token_does_not_dominate_the_rms_weights():
    end = torch.ones(5, 8)
    end[2] = 0.0
    obj = _targets(end, 1.0)
    omega = obj.token_weights(SimpleNamespace(end="y", name="x"), "rms")
    assert torch.equal(omega, torch.ones(5))  # was 1 / 1e-30 for the silent token


def test_reader_weights_without_a_reference_scale_are_one():
    obj = _targets(torch.zeros(5, 8), 0.0, start=torch.cat([torch.zeros(3, 8), torch.ones(2, 8)]))
    assert torch.equal(obj.input_weights("h"), torch.ones(5))


def test_a_non_finite_reference_energy_is_refused():
    obj = _targets(torch.ones(5, 8), 1.0)
    obj.label, obj.median_energy = "layer 7: ", {}
    obj.sites, obj.inputs = {"mlp.down_proj": SimpleNamespace(start="r", end="y")}, False
    obj._energy = {"y": [torch.tensor([1.0, float("nan"), float("inf")])]}
    with pytest.raises(FloatingPointError, match=r"layer 7: .*'y': 2 of 3"):
        obj.finish_end_energy()


def _greedy(**requant) -> QuantConfig:
    options = dict(num_sweeps=2, num_candidates=2, strategy="parallel_greedy", threshold="exact", min_gain_eps=0.2)
    return QuantConfig(
        algorithm="rtn", bits=3, group_size=16, sym=True, clip_scale_search=False, use_requant=True,
        requant=ReQuantHParams(**{**options, **requant}), rotation=RotationConfig(enabled=False),
    )


def _refined(config, base, batches, run=run_rtn):
    model = copy.deepcopy(base)
    run(model, config, batches, device="cpu", seqlen=16)
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def _same(a, b):
    return all(torch.equal(a[name], b[name]) for name in a)


@pytest.fixture(scope="module")
def tiny():
    return _tiny_qwen3_and_batches()


@pytest.fixture
def without_scale(monkeypatch):
    """Every calibration-wide median energy reads 0."""
    finish = ResidualTargets.finish_end_energy

    def zero(self, *args, **kwargs):
        self.median_energy = dict.fromkeys(finish(self, *args, **kwargs), 0.0)
        return self.median_energy

    monkeypatch.setattr(ResidualTargets, "finish_end_energy", zero)


@pytest.mark.parametrize("arithmetic", ["corrected", "historical"])
def test_a_block_without_a_reference_scale_is_refined_h_only(tiny, without_scale, caplog, arithmetic):
    base, batches = tiny
    h_only = _refined(_greedy(mismatch="none"), base, batches)
    with caplog.at_level(logging.INFO, logger="auto_quant"):
        got = _refined(
            _greedy(token_weight="mismatch", reader_weight="mismatch", arithmetic=arithmetic), base, batches
        )
    assert _same(got, h_only)
    text = caplog.text
    assert "refined H-only (unweighted H, compensation cleared)" in text
    assert "h_only because the reference state has no scale (zero median energy)=14" in text


def test_only_the_writers_fall_back_when_only_they_are_weighted(tiny, without_scale, caplog):
    base, batches = tiny
    with caplog.at_level(logging.INFO, logger="auto_quant"):
        _refined(_greedy(token_weight="mismatch"), base, batches)
    assert "phase2 jobs: paired=10 residual=0 h_only=4" in caplog.text


def test_gptq_family_falls_back_as_well(tiny, without_scale, caplog):
    base, batches = tiny

    def config(**requant):
        options = dict(num_sweeps=2, strategy="parallel_greedy", threshold="exact")
        return GPTQConfig(bits=3, group_size=16, sym=True, use_requant=True, requant=ReQuantHParams(**{**options, **requant}))

    h_only = _refined(config(mismatch="none"), base, batches, run_gptq_family)
    with caplog.at_level(logging.INFO, logger="auto_quant"):
        got = _refined(config(token_weight="mismatch", reader_weight="mismatch"), base, batches, run_gptq_family)
    assert _same(got, h_only)
    assert "(zero median energy)=14" in caplog.text


def test_direction_aware_mismatch_weights_without_a_scale_keep_the_h_only_codes(tiny, monkeypatch, caplog):
    base, batches = tiny
    capture = dir_comp._capture_block_mlp_streams

    def silent_reference(*args, **kwargs):
        streams = capture(*args, **kwargs)
        streams["Y_f"].zero_()
        return streams

    monkeypatch.setattr(dir_comp, "_capture_block_mlp_streams", silent_reference)
    got = _refined(
        _greedy(mismatch="none", dir_comp="gate_up", dir_comp_robust="mismatch", dir_comp_top_features=4), base, batches
    )
    assert _same(got, _refined(_greedy(mismatch="none"), base, batches))
    assert "keeps the H-only codes" in caplog.text


# -- NaN / Inf ---------------------------------------------------------------------

def test_non_finite_statistics_name_their_site():
    H = torch.eye(4)
    _require_finite_statistics("layer 3 mlp.down_proj", H=H, dXXT=None, cross=torch.zeros(2, 4))
    cross = torch.zeros(2, 4)
    cross[1, 2] = float("nan")
    with pytest.raises(FloatingPointError, match=r"layer 3 mlp.down_proj: .*cross: 1 of 8 entries"):
        _require_finite_statistics("layer 3 mlp.down_proj", H=H, cross=cross)


@pytest.mark.parametrize("requant", [
    {"mismatch": "none"}, {"mismatch": "paired"}, {"mismatch": "paired", "token_weight": "mismatch"},
    {"mismatch": "none", "dir_comp": "gate"},
])
def test_a_run_stops_at_a_non_finite_activation(tiny, requant):
    base, batches = copy.deepcopy(tiny[0]), tiny[1]
    with torch.no_grad():
        base.model.embed_tokens.weight[int(batches[1][0, 3])] = float("inf")
    with pytest.raises(FloatingPointError, match="layer 0"):
        _refined(_greedy(**requant), base, batches)


@pytest.mark.parametrize("algorithm", ["gptq", "gptaq"])
@pytest.mark.parametrize("mismatch", ["none", "paired"])
def test_a_refined_gptq_run_names_the_linear_before_it_factorizes(tiny, algorithm, mismatch, monkeypatch):
    """The factorization would answer the NaN with ever more damping, and complain about a matrix that is not definite."""
    base, batches = copy.deepcopy(tiny[0]), tiny[1]
    with torch.no_grad():
        base.model.embed_tokens.weight[int(batches[1][0, 3])] = float("inf")
    monkeypatch.setattr("auto_quant.kernels.requant.factorize", None)
    config = replace(_greedy(mismatch=mismatch), algorithm=algorithm)
    with pytest.raises(FloatingPointError, match="q_proj|k_proj|v_proj"):
        _refined(config, base, batches, run_gptq_family)


# -- float64 statistics --------------------------------------------------------------

def test_high_precision_forms_targets_and_weights_in_float64(tiny, monkeypatch):
    base, batches = tiny
    seen = set()
    target, weights = ResidualTargets.target, ResidualTargets.token_weights

    def spy_target(self, *args, **kwargs):
        out = target(self, *args, **kwargs)
        seen.add(("target", out[0].dtype, out[1].dtype))
        return out

    def spy_weights(self, *args, **kwargs):
        out = weights(self, *args, **kwargs)
        seen.add(("weights", out.dtype))
        return out

    monkeypatch.setattr(ResidualTargets, "target", spy_target)
    monkeypatch.setattr(ResidualTargets, "token_weights", spy_weights)
    _refined(_greedy(token_weight="mismatch", precision="high"), base, batches)
    assert seen == {("target", F64, F64), ("weights", F64)}
    for options in ({"precision": "mixed"}, {}, {"precision": "high", "arithmetic": "historical"}):
        seen.clear()
        _refined(_greedy(token_weight="mismatch", **options), base, batches)
        assert seen == {("target", F32, F32), ("weights", F32)}


# -- the reference streams ----------------------------------------------------------------

@pytest.mark.parametrize("requant,held_out", [
    (dict(mismatch="none", dir_comp="gate_up", dir_comp_top_features=4, dir_comp_chunk_features=2), False),
    (dict(mismatch="none", dir_comp="gate", dir_comp_top_features=4, dir_comp_chunk_features=2,
          cross_layer_val="dir_comp"), True),
    (dict(cross_layer_val="existing"), True),
])
def test_reference_streams_carry_no_activation_quantization(tiny, monkeypatch, requant, held_out):
    """``a_bits=4``: directional errors and candidates are measured against the original model.

    The block's activation quantizers belong to the quantized stream; they are on again afterwards.
    """
    base, batches = tiny
    seen, expected = {}, {}
    capture, select = dir_comp._capture_block_mlp_streams, CrossLayerValidator.select_candidate

    def bits(layer):
        return {module.quantizer.bits for module in layer.modules() if isinstance(module, ActQuantWrapper)}

    def spy_capture(layer, info, linears, weights, index, *args, **kwargs):
        out = capture(layer, info, linears, weights, index, *args, **kwargs)
        seen["calibration", index] = out["Y_f"].clone()
        assert bits(layer) == {4}
        return out

    def spy_select(self, *, layer_idx, layer, **kwargs):
        out = select(self, layer_idx=layer_idx, layer=layer, **kwargs)
        seen["validation", layer_idx] = self.val_fp_inps.clone()
        assert bits(layer) == {4}
        return out

    monkeypatch.setattr(dir_comp, "_capture_block_mlp_streams", spy_capture)
    monkeypatch.setattr(CrossLayerValidator, "select_candidate", spy_select)
    held_out = {"cross_layer_val_batches": batches[:2]} if held_out else {}
    run_rtn(copy.deepcopy(base), _greedy(**requant).update_with(a_bits=4), batches, device="cpu", seqlen=16, **held_out)

    hooks = [
        layer.register_forward_hook(
            lambda _m, _a, out, index=index: expected.setdefault(index, []).append(out[0] if isinstance(out, tuple) else out)
        )
        for index, layer in enumerate(base.model.layers)
    ]
    with torch.no_grad():
        for batch in batches:
            base(batch)
    for hook in hooks:
        hook.remove()
    assert {stream for stream, _ in seen} == (
        ({"validation"} if held_out else set()) | ({"calibration"} if "dir_comp" in requant else set())
    )
    for (stream, index), states in seen.items():
        want = torch.cat(expected[index][: 2 if stream == "validation" else None])
        assert torch.equal(states.reshape(want.shape), want), (stream, index)


# -- the incoming stream error alone ------------------------------------------------------

@pytest.mark.parametrize("scope", ["writers_stream", "stream_and_readers"])
@pytest.mark.parametrize("reference", ["stream", "cache"])
@pytest.mark.parametrize("kind,dtype", [("native-dense", F32), ("native-dense", torch.bfloat16), ("native-moe", F32)])
def test_the_incoming_stream_error_is_measured_where_it_enters(scope, reference, kind, dtype, monkeypatch):
    """The residual of such a writer is what the streams differ by before its output is added, and nothing else.

    Checked against independent hooks on whole-model forwards in float64. Its own output cancels from
    the residual: a parallel site's gate, which differs between the streams, must not enter, and the first
    block's attention output (equal streams) has exactly nothing to compensate, in BF16 as well.
    """
    from _dependency_models import linear_inputs
    from _residual_models import expected_sites, residual_states
    from test_requant_experimental_modes import _token_weight_run
    from test_rtn_calibration_schedule import MODELS

    original = MODELS[kind]().to(dtype)
    original, model, batches, record = _token_weight_run(
        "none", reference, monkeypatch, original=original, reference_scope=scope
    )
    student, s_states, t_states = linear_inputs(model, batches), *(residual_states(m, batches) for m in (model, original))
    checked = set()
    for layer, sites in expected_sites(original).items():
        ours, theirs = s_states[layer], t_states[layer]
        for name, site in sites.items():
            stats, D = record.jobs[layer, name], student[layer, name]
            start = "h" if site == "attention" else "r"
            gap = theirs[start] - ours[start]
            if site == "shared_expert":
                gap, D = gap + theirs["Z"] - ours["Z"], D * ours["g"]
            H, cross, energy = _exact(D, None, gap)
            if not gap.any():
                assert not stats["cross"].any() and not stats["energy"].any()
            else:
                assert _rel(stats["cross"], cross) < 2e-6 and _rel(stats["energy"], energy) < 2e-6
            assert _rel(stats["H"], H) < 1e-6
            checked.add((site, bool(gap.any())))
    assert ("attention", False) in checked and ("attention", True) in checked
    assert ("shared_expert" if kind == "native-moe" else "mlp", True) in checked


def test_the_incoming_stream_error_has_the_statistics_precision(tiny, monkeypatch):
    base, batches = tiny
    seen, gap = set(), ResidualTargets.stream_gap

    def spy(self, site):
        out = gap(self, site)
        seen.add(out.dtype)
        return out

    monkeypatch.setattr(ResidualTargets, "stream_gap", spy)
    for precision, dtype in (("default", F32), ("mixed", F32), ("high", F64)):
        seen.clear()
        _refined(_greedy(reference_scope="writers_stream", precision=precision), base, batches)
        assert seen == {dtype}


# -- direction-aware compensation --------------------------------------------------------

def _dir_comp(gamma, mode="gate", **requant):
    options = dict(dir_comp_top_features=4, dir_comp_chunk_features=2)
    return _greedy(mismatch="none", dir_comp=mode, compensation=gamma, **{**options, **requant})


@pytest.mark.parametrize("mode", ["gate", "gate_up"])
def test_the_configured_coefficient_reaches_every_directional_step(tiny, monkeypatch, caplog, mode):
    base, batches = tiny
    used = {}
    secant = dir_comp.vectorless_secant_stats

    def spy(**kwargs):
        used.setdefault("gamma", set()).add(kwargs["gamma"])
        return secant(**kwargs)

    monkeypatch.setattr(dir_comp, "vectorless_secant_stats", spy)
    results = {}
    for gamma in (0.0, 0.125, 0.25, 0.5):
        used.clear()
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="auto_quant"):
            results[gamma] = _refined(_dir_comp(gamma, mode), base, batches)
        assert used["gamma"] == {gamma}
        assert f"dir_comp({mode}, robust=none, gamma={gamma:g})" in caplog.text
        assert f"direction-aware compensation={gamma:g}" in caplog.text
    h_only = _refined(_greedy(mismatch="none"), base, batches)
    assert _same(results[0.0], h_only)  # nothing to compensate
    assert not _same(results[0.25], results[0.5]) and not _same(results[0.5], h_only)
    assert _same(results[0.5], _refined(_greedy(
        mismatch="none", dir_comp=mode, dir_comp_top_features=4, dir_comp_chunk_features=2), base, batches))


def test_the_coefficient_enters_the_directional_step_once():
    """c is proportional to gamma and the compensated energy to gamma^2 while the step is not clipped."""
    gen = torch.Generator().manual_seed(4)
    T, d, C, eps = 64, 32, 6, 1e-6
    y0 = torch.randn(T, d, generator=gen) * 5
    Yf = y0 + 0.2 * torch.randn(T, d, generator=gen)
    e_t = dir_comp.rms_normalize_dir(Yf, eps) - dir_comp.rms_normalize_dir(y0, eps)
    y2 = y0.double().square().sum(-1) + d * eps
    ye = (y0.double() * e_t).sum(-1)
    D = torch.randn(d, C, generator=gen)
    a0, u0 = torch.randn(T, C, generator=gen), torch.randn(T, C, generator=gen)
    af = a0 + 0.5 * torch.randn(T, C, generator=gen)
    stats = {
        g: dir_comp.vectorless_gate_stats(y0, e_t, y2, ye, af, a0, u0, D, eps=eps, gamma=g) for g in (0.125, 0.25, 0.5)
    }
    (w, c, ell, p2, ep) = stats[0.5]
    free = 0.5 * ep < p2  # not clipped at 1
    assert free.any()
    for g in (0.125, 0.25):
        assert torch.equal(stats[g][0], w)
        torch.testing.assert_close(stats[g][1][free], c[free] * g / 0.5, rtol=1e-12, atol=0)
        torch.testing.assert_close(stats[g][2][free], ell[free] * (g / 0.5) ** 2, rtol=1e-12, atol=0)


def test_direction_aware_compensation_has_no_default_coefficient():
    with pytest.raises(TypeError, match="gamma"):
        dir_comp.refine_block_direction_aware(
            None, None, {}, {}, {}, 0, None, None, [], None, batch_size=1, dev=torch.device("cpu")
        )


def test_the_refreshed_block_output_keeps_small_contributions(tiny, monkeypatch):
    """The tracked output follows the moved features; per-chunk bfloat16 rounding loses part of them."""
    base, batches = tiny
    capture, streams, summaries = dir_comp._capture_block_mlp_streams, [], []

    def keep_streams(layer, mlp_info, *args, **kwargs):
        out = capture(layer, mlp_info, *args, **kwargs)
        weights = [mlp_info[name].weight.data.clone() for name in ("gate", "up", "down")]
        streams.append(({k: v.clone() for k, v in out.items()}, weights, mlp_info))
        return out

    refine = dir_comp.refine_block_direction_aware

    def keep_summary(*args, **kwargs):
        out = refine(*args, **kwargs)
        kept, (gate, up, down), info = streams[-1]
        x = kept["x_q"].double()

        def mlp(g, u):
            return F.silu(x @ g.double().t()) * (x @ u.double().t())

        moved = mlp(info["gate"].weight.data, info["up"].weight.data) - mlp(gate, up)
        y = kept["y_0"].double() + moved @ down.double().t()
        nu = dir_comp.rms_normalize_dir
        want = float((nu(kept["Y_f"], info["eps"]) - nu(y, info["eps"])).square().sum() / x.shape[0])
        summaries.append((out["total_moves"], out["l_norm_end"], want))
        return out

    monkeypatch.setattr(dir_comp, "_capture_block_mlp_streams", keep_streams)
    monkeypatch.setattr(dir_comp, "refine_block_direction_aware", keep_summary)
    errors = {}
    for arithmetic in ("corrected", "historical"):
        summaries.clear()
        _refined(_dir_comp(0.5, "gate_up", dir_comp_top_features=16, arithmetic=arithmetic), base, batches)
        assert any(moves for moves, _, _ in summaries)
        errors[arithmetic] = max(abs(got - want) / want for _, got, want in summaries)
    assert errors["corrected"] < 1e-5 < errors["historical"]


# -- configuration, identity, resume --------------------------------------------------------

def _identity(config, batches=()):
    model = SimpleNamespace(config=None)
    return _checkpoint_run_identity(model, config, batches, 16, 1, dtype=torch.bfloat16)


@pytest.fixture
def plain_identity(monkeypatch):
    monkeypatch.setattr(driver, "model_semantics", lambda model: None)


def test_the_directional_coefficient_is_part_of_the_run(plain_identity):
    default, quarter = _dir_comp(0.5), _dir_comp(0.25)
    assert "dir_comp_compensation" not in resolve_requant_policy(default).experimental()
    policy = resolve_requant_policy(quarter)
    assert policy.experimental()["dir_comp_compensation"] == 0.25
    assert "compensation" not in policy.experimental()  # nothing is paired
    assert policy.summary()["dir_comp_compensation"] == 0.25 and policy.summary()["compensation"] is None
    assert "direction-aware compensation=0.25" in policy.describe()
    assert _effective_config_fingerprint(quarter) != _effective_config_fingerprint(default)
    changed = identity_changes(_identity(default), _identity(quarter))
    assert {"config", "config_effective", "requant_objective"} <= set(changed)
    # A release that ignored the coefficient recorded none: refused, and the reason is given.
    old = _identity(quarter)
    old["requant_objective"] = dict(old["requant_objective"])
    old["requant_objective"]["experimental"] = {
        k: v for k, v in old["requant_objective"]["experimental"].items() if k != "dir_comp_compensation"
    }
    changed = identity_changes(old, _identity(quarter))
    assert changed == ["requant_objective"]
    hint = _identity_hint(old, _identity(quarter), changed)
    assert "ran the directional step with the default coefficient 0.5" in hint


def test_a_coefficient_nobody_reads_is_not_part_of_the_run():
    for requant in ({"mismatch": "none"},):
        a, b = _greedy(compensation=0.25, **requant), _greedy(**requant)
        assert resolve_requant_policy(a).experimental() == {}
        assert _effective_config_fingerprint(a) == _effective_config_fingerprint(b)
    # Validation candidates are paired even where the run's own mismatch is none.
    clv = _greedy(mismatch="none", cross_layer_val="existing", compensation=0.25)
    assert resolve_requant_policy(clv).experimental()["compensation"] == 0.25


def test_the_chunk_size_is_part_of_the_run():
    base, chunk = _dir_comp(0.5, dir_comp_chunk_features=8), _dir_comp(0.5, dir_comp_chunk_features=4)
    assert "dir_comp_chunk_features" not in resolve_requant_policy(base).experimental()
    assert resolve_requant_policy(chunk).experimental()["dir_comp_chunk_features"] == 4
    assert _effective_config_fingerprint(base) != _effective_config_fingerprint(chunk)


@pytest.mark.parametrize("field", [
    "dir_comp_top_features", "dir_comp_chunk_features", "dir_comp_rounds", "cross_layer_val_samples",
])
@pytest.mark.parametrize("value", [0, -1, 1.5])
def test_an_explicit_zero_is_not_the_default(field, value):
    with pytest.raises(AutoQuantConfigurationError, match=field):
        resolve_requant_policy(_greedy(**{field: value}))


def test_arithmetic_is_recorded_where_a_residual_is_formed(plain_identity):
    for requant, formed in (
        ({"mismatch": "none"}, False), ({"mismatch": "paired"}, True), ({"mismatch": "none", "dir_comp": "gate"}, True),
        ({"mismatch": "none", "cross_layer_val": "existing"}, True), ({"mismatch": "paired", "num_sweeps": 0}, False),
    ):
        new, old = _greedy(**requant), _greedy(arithmetic="historical", **requant)
        assert _config_fingerprint(new) == _config_fingerprint(old)
        assert ("phase2_residuals" in _identity(new)) is formed
        assert "phase2_residuals" not in _identity(old)  # equal to what earlier checkpoints carry
        changed = identity_changes(_identity(old), _identity(new))
        assert changed == (["phase2_residuals"] if formed else [])
        if formed:
            hint = _identity_hint(_identity(old), _identity(new), changed)
            assert "requant.arithmetic=historical" in hint
            assert "scales and rounds both streams before subtracting them (historical), this run subtracts" in hint
        assert resolve_requant_policy(new).effective_arithmetic == ("corrected" if formed else "historical")
    with pytest.raises(AutoQuantConfigurationError, match="arithmetic"):
        resolve_requant_policy(_greedy(arithmetic="exact"))


def test_h_only_runs_are_identical_under_both_arithmetics(tiny):
    base, batches = tiny
    assert _same(
        _refined(_greedy(mismatch="none"), base, batches),
        _refined(_greedy(mismatch="none", arithmetic="historical"), base, batches),
    )


def test_the_session_sets_the_arithmetic_of_the_run(tiny, monkeypatch):
    base, batches = tiny
    seen = []
    layer = driver.requant_layer

    def spy(*args, **kwargs):
        seen.append(get_residual_arithmetic())
        return layer(*args, **kwargs)

    monkeypatch.setattr(driver, "requant_layer", spy)
    for arithmetic in ("corrected", "historical"):
        seen.clear()
        _refined(_greedy(arithmetic=arithmetic), base, batches)
        assert set(seen) == {arithmetic}
        # The choice ends with the run: nothing later in the process inherits it.
        assert get_residual_arithmetic() == "corrected"
    # Without a residual (H-only) the run keeps the old bits, and does not leave that behind either.
    _refined(_greedy(mismatch="none"), base, batches)
    assert get_residual_arithmetic() == "corrected"


def test_command_line_options_reach_the_policy(monkeypatch):
    from scripts import run_quantization as cli

    argv = [
        "run_quantization.py", "--pretrained-model", "m", "--quantized-model-dir", "out",
        "--algorithm", "rtn", "--bits", "3", "--requant",
        "--requant-strategy", "parallel_greedy", "--requant-mismatch", "none", "--requant-dir-comp", "gate_up",
        "--requant-compensation", "0.125", "--requant-arithmetic", "historical",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    config = cli._experiment_from_args(cli.get_args()).quant
    policy = resolve_requant_policy(config)
    assert policy.experimental()["dir_comp_compensation"] == 0.125
    assert policy.effective_arithmetic == "historical"
