"""Ordinary ReQuant applies one Phase-2 objective to every initialiser.

Convention (``n`` calibration tokens, ``U`` quantized-stream inputs after any
activation fake-quant, ``X`` full-precision inputs, both ``[features, n]``)::

    H = (2/n) U U^T                C = dXXT = (2/n) (X - U) U^T
    G = (W - Q) H + beta_eff W C
    L_beta(Q) = (2/n) || W [U + beta_eff (X - U)] - Q U ||_F^2

``beta_eff = beta`` on eligible paired linears (``requant.mismatch=paired``:
dense linears and the shared expert), 0 on H-only ones (``mismatch=none``,
``beta=0``, routed experts). GPTAQ's Phase-1 ``alpha`` never enters Phase-2.

What Phase-2 guarantees: every accepted move lowers the objective it scores,
``L_beta`` (plus the anchor when one is set). Only ``beta_eff = 1`` without
an anchor makes that the full reference-output loss ``L_1``; for any other
``beta`` a move can lower ``L_beta`` and raise ``L_1``, whatever ``alpha``
was (see ``test_interpolated_descent_can_raise_the_full_reference_loss``).
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from auto_quant import GPTAQConfig, GPTQConfig, RTNConfig
from auto_quant.algorithms.quantization.act import ActQuantizer, ActQuantWrapper
from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.calibration import driver
from auto_quant.config import (
    DEFAULT_REQUANT_BETA,
    AutoQuantConfigurationError,
    ExperimentConfig,
    ReQuantHParams,
    resolve_requant_policy,
)
from auto_quant.kernels import requant as requant_kernel
from auto_quant.kernels.hessian import accumulate_hessian_
from auto_quant.kernels.quant_primitives import WeightQuantizer
from auto_quant.kernels.requant import (
    GPTQReQuant,
    ReQuantConfig,
    requant_from_config,
    requant_layer,
    requant_objective,
)
from auto_quant.modeling.resume_checkpoints import MANIFEST_NAME
from test_disk_layerwise_resume import N_LAYERS, _context, _streamed
from test_hybrid_requant import _build

BETAS = (0.0, 0.25, 1.0)
T = 4


# -- statistics and the kernel objective ---------------------------------------


def _streams(seed=0, d=10, n=96, mismatch=0.3):
    """Quantized-stream inputs ``U`` and full-precision inputs ``X``, ``[d, n]`` float64."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(d, n, generator=g, dtype=torch.float64)
    U = X + mismatch * torch.randn(d, n, generator=g, dtype=torch.float64)
    return U, X


def _stats(U, X):
    n = U.shape[1]
    return (2.0 / n) * U @ U.T, (2.0 / n) * (X - U) @ U.T


def _loss(W, Q, U, X, beta):
    """``L_beta`` per output row, straight from the data (float64)."""
    W, Q, U, X = (t.double() for t in (W, Q, U, X))
    residual = W @ (U + beta * (X - U)) - Q @ U
    return (2.0 / U.shape[1]) * residual.pow(2).sum(dim=1)


def _grid(W, bits=4):
    """Symmetric per-row grid and round-to-nearest codes of ``W``."""
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    scale = (W.abs().amax(dim=1, keepdim=True) / hi).expand_as(W).clone()
    codes = torch.clamp(torch.round(W / scale), lo, hi)
    return scale, codes, lo, hi


def test_accumulated_statistics_follow_the_documented_convention():
    U, X = _streams(seed=1, d=6, n=30)
    H, C = torch.zeros(6, 6), torch.zeros(6, 6)
    n = 0
    for start, stop in ((0, 12), (12, 18), (18, 30)):  # uneven batches
        n = accumulate_hessian_(
            H, n, U[:, start:stop].T.float().reshape(1, -1, 6), dXXT=C, fp_inp=X[:, start:stop].float()
        )
    H_ref, C_ref = _stats(U, X)
    assert n == 30
    # float32 accumulation of O(1) entries.
    assert torch.allclose(H.double(), H_ref, rtol=1e-5, atol=1e-5)
    assert torch.allclose(C.double(), C_ref, rtol=1e-5, atol=1e-5)


def test_paired_inputs_of_different_token_counts_are_refused():
    """Unmatched tokens (routed experts) are never paired by position."""
    H, C = torch.zeros(6, 6), torch.zeros(6, 6)
    with pytest.raises(ValueError, match="same tokens"):
        accumulate_hessian_(H, 0, torch.randn(1, 5, 6), dXXT=C, fp_inp=torch.randn(6, 4))


def _direct_descent(W, codes, scale, U, X, beta, *, K, sweeps, eps, lo, hi):
    """Cyclic coordinate descent whose candidate scores are direct loss differences.

    No Hessian, no gradient: every candidate is scored by evaluating ``L_beta``
    on the data before and after the move. The acceptance rule is the
    kernel's (``gain < -eps * L_row / d`` with the running row statistic,
    which omits the code-independent ``beta^2 |W (X - U)|^2`` and is clamped).
    """
    codes = codes.clone()
    rows, d = W.shape
    n = U.shape[1]
    target = W @ (U + beta * (X - U))
    constant = (2.0 / n) * (beta * W @ (X - U)).pow(2).sum(dim=1)
    row_loss = lambda r: (2.0 / n) * (target[r] - (codes[r] * scale[r]) @ U).pow(2).sum()  # noqa: E731
    L_row = torch.stack([row_loss(r) for r in range(rows)]) - constant
    L_row.clamp_(min=1e-12)
    for _ in range(sweeps):
        moved = 0
        for j in range(d):
            for r in range(rows):
                before = row_loss(r)
                best_gain, best_k = None, 0
                for k in [k for k in range(-K, K + 1) if k != 0]:
                    if not lo <= codes[r, j] + k <= hi:
                        continue
                    codes[r, j] += k
                    gain = row_loss(r) - before
                    codes[r, j] -= k
                    if best_gain is None or gain < best_gain:
                        best_gain, best_k = gain, k
                if best_gain is not None and best_gain < -eps * L_row[r] / d:
                    codes[r, j] += best_k
                    L_row[r] = torch.clamp(L_row[r] + best_gain, min=1e-12)
                    moved += 1
        if moved == 0:
            break
    return codes


@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("eps", (0.0, 0.2))
def test_kernel_scores_are_direct_loss_differences(beta, eps):
    """The kernel takes exactly the moves a direct evaluation of ``L_beta`` takes."""
    U, X = _streams(seed=2, d=8, n=64)
    g = torch.Generator().manual_seed(3)
    W = torch.randn(5, 8, generator=g, dtype=torch.float64)
    scale, codes, lo, hi = _grid(W)
    H, C = _stats(U, X)

    expected = _direct_descent(W, codes, scale, U, X, beta, K=2, sweeps=3, eps=eps, lo=lo, hi=hi)
    Q, W_int, updates = requant_from_config(
        W, codes * scale, codes.clone(), scale, torch.zeros_like(W), H, C, lo, hi,
        ReQuantConfig(num_sweeps=3, num_candidates=2, beta=beta, min_gain_eps=eps),
    )
    # Float64 on both sides: decisions agree exactly (no candidate is a near tie).
    assert torch.equal(W_int, expected)
    assert updates == int((expected != codes).sum()) or updates >= int((expected != codes).sum())
    assert torch.equal(Q, W_int * scale)
    # ... and the kernel's objective differs from the data loss by a per-row constant.
    for Q_a, Q_b in ((codes * scale, Q),):
        scored = requant_objective(W, Q_b, H, C, beta) - requant_objective(W, Q_a, H, C, beta)
        direct = _loss(W, Q_b, U, X, beta) - _loss(W, Q_a, U, X, beta)
        assert torch.allclose(scored, direct, rtol=1e-9, atol=1e-9)
        assert (direct <= 1e-12).all()


@pytest.mark.parametrize("strategy", ("cyclic", "parallel_greedy"))
def test_no_statistic_is_beta_zero_and_identical_streams_make_beta_irrelevant(strategy):
    U, X = _streams(seed=4, d=8, n=64)
    g = torch.Generator().manual_seed(5)
    W = torch.randn(5, 8, generator=g, dtype=torch.float64)
    scale, codes, lo, hi = _grid(W)
    H, C = _stats(U, X)

    def solve(dXXT, beta):
        _, W_int, _ = requant_from_config(
            W, codes * scale, codes.clone(), scale, torch.zeros_like(W), H, dXXT, lo, hi,
            ReQuantConfig(num_sweeps=3, num_candidates=2, beta=beta, min_gain_eps=0.2, strategy=strategy),
        )
        return W_int

    h_only = solve(None, 0.25)
    assert torch.equal(solve(C, 0.0), h_only)  # H-only is beta_eff = 0
    assert torch.equal(solve(None, 1.0), h_only)  # beta is unused without the statistic
    identical = torch.zeros_like(C)  # X == U
    assert torch.equal(solve(identical, 0.25), h_only)
    assert torch.equal(solve(identical, 1.0), h_only)
    assert not torch.equal(solve(C, 1.0), h_only)  # 30% mismatch: the reference matters


@pytest.mark.parametrize("strategy", ("cyclic", "parallel_greedy"))
def test_interpolated_descent_can_raise_the_full_reference_loss(strategy):
    """Unit grid, ``w = 1``, ``X = 2``, ``U = 1``, code ``q = 2``, ``beta = 0.25``.

    ``L_beta(q) = 2 (1.25 - q)^2`` and ``L_1(q) = 2 (2 - q)^2``: moving to
    ``q = 1`` lowers the interpolated loss (1.125 -> 0.125) and raises the
    full reference-output loss (0 -> 2). Nothing in the move depends on
    GPTAQ's ``alpha``: Phase-2 sees codes, ``W``, ``H``, ``C`` and ``beta``.
    So ``alpha = beta`` gives no monotonicity guarantee for ``L_1``.
    """
    W = torch.tensor([[1.0]], dtype=torch.float64)
    U = torch.tensor([[1.0]], dtype=torch.float64)
    X = torch.tensor([[2.0]], dtype=torch.float64)
    H, C = _stats(U, X)
    assert H.item() == 2.0 and C.item() == 2.0
    scale, zero = torch.ones_like(W), torch.zeros_like(W)
    start = torch.tensor([[2.0]], dtype=torch.float64)

    def solve(beta):
        Q, W_int, _ = requant_from_config(
            W, start.clone(), start.clone(), scale, zero, H, C, -8, 7,
            ReQuantConfig(num_sweeps=2, num_candidates=2, beta=beta, min_gain_eps=0.2, strategy=strategy),
        )
        return Q

    Q = solve(0.25)
    assert Q.item() == 1.0
    assert _loss(W, start, U, X, 0.25).item() == pytest.approx(1.125)
    assert _loss(W, Q, U, X, 0.25).item() == pytest.approx(0.125)  # the scored objective falls
    assert _loss(W, start, U, X, 1.0).item() == 0.0
    assert _loss(W, Q, U, X, 1.0).item() == pytest.approx(2.0)  # the full reference loss rises
    # beta = 1 scores the full reference output: the optimal code stays.
    assert solve(1.0).item() == 2.0
    assert not hasattr(ReQuantConfig(num_sweeps=1), "alpha")


def test_anchor_descends_the_augmented_objective():
    """With ``lambda_anchor`` the scored objective is ``L_beta + lambda |Q - Q_start|^2``."""
    U, X = _streams(seed=6, d=8, n=64)
    g = torch.Generator().manual_seed(7)
    W = torch.randn(5, 8, generator=g, dtype=torch.float64)
    scale, codes, lo, hi = _grid(W)
    H, C = _stats(U, X)
    start = codes * scale
    lam = 0.5 * float(H.diagonal().mean())

    def solve(lambda_anchor):
        Q, _, _ = requant_from_config(
            W, start.clone(), codes.clone(), scale, torch.zeros_like(W), H, C, lo, hi,
            ReQuantConfig(num_sweeps=3, num_candidates=2, beta=1.0, min_gain_eps=0.0, lambda_anchor=lambda_anchor),
        )
        return Q

    anchored, free = solve(lam), solve(0.0)
    augmented = lambda Q: _loss(W, Q, U, X, 1.0) + lam * (Q - start).pow(2).sum(dim=1)  # noqa: E731
    assert (augmented(anchored) <= augmented(start) + 1e-12).all()
    assert torch.allclose(
        requant_objective(W, anchored, H, C, 1.0, Q_anchor=start, lambda_anchor=lam)
        - requant_objective(W, start, H, C, 1.0, Q_anchor=start, lambda_anchor=lam),
        augmented(anchored) - augmented(start),
        rtol=1e-9, atol=1e-9,
    )
    # The anchor changes the solution, and the free solve reaches a lower L_1.
    assert not torch.equal(anchored, free)
    assert _loss(W, free, U, X, 1.0).sum() < _loss(W, anchored, U, X, 1.0).sum()


# -- GPTQ / GPTAQ Phase-1 followed by Phase-2 (real wrapper) ---------------------


def _wrapper_job(alpha, beta, *, phase1, phase2=True, act_order=False, seed=8):
    """Run Phase-1 of one linear and return its deferred Phase-2 job."""
    U, X = _streams(seed=seed, d=12, n=160)
    torch.manual_seed(seed)
    layer = nn.Linear(12, 6, bias=False)
    original = layer.weight.data.clone()
    wrapper = GPTQReQuant(layer, use_dxxt=True, use_phase1_dxxt=phase1, use_phase2_dxxt=phase2)
    wrapper.quantizer = WeightQuantizer()
    wrapper.quantizer.configure(4, perchannel=True, sym=False, clip_scale_search=False)
    for start in range(0, 160, 40):
        wrapper.fp_inp = [X[:, start:start + 40].float()]
        wrapper.add_batch(U[:, start:start + 40].T.float().reshape(1, 40, 12), None)
    assert wrapper.paired_batches == wrapper.batches == 4
    wrapper.fasterquant(
        actorder=act_order, alpha=alpha, requant_sweeps=4, requant_candidates=2, requant_beta=beta,
        requant_min_gain_eps=0.2, defer_requant=True, linear_name="proj",
    )
    return SimpleNamespace(
        job=wrapper._pending_requant, layer=layer, original=original, U=U, X=X,
        phase1=layer.weight.data.clone(),
    )


@pytest.mark.parametrize("alpha", (0.0, 0.25, 1.0))
@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("act_order", (False, True))
def test_phase2_descends_the_objective_it_scores_for_any_alpha(alpha, beta, act_order):
    """After GPTAQ Phase-1 at any ``alpha``, Phase-2 lowers ``L_beta``; ``L_1`` only for ``beta = 1``."""
    run = _wrapper_job(alpha, beta, phase1=True, act_order=act_order)
    job = run.job
    H, C = _stats(run.U, run.X)
    back = job.invperm if act_order else torch.arange(12)
    # Phase-2 gets the original weight, the undamped Hessian and the raw statistic,
    # all in the solve's column order (float32 accumulation tolerance).
    assert torch.equal(job.W_orig[:, back], run.original)
    assert torch.allclose(job.H_orig[back][:, back].double(), H, rtol=1e-4, atol=1e-4)
    assert torch.allclose(job.dXXT[back][:, back].double(), C, rtol=1e-4, atol=1e-4)
    assert job.cfg.beta == beta

    before = _loss(run.original, run.phase1, run.U, run.X, beta)
    requant_kernel._execute_requant_jobs([job], workers=1, device=torch.device("cpu"))
    after = _loss(run.original, run.layer.weight.data, run.U, run.X, beta)
    # float32 solve against float64 evaluation; accepted gains are >= 0.2 L_row / d.
    assert (after <= before + 1e-4 * (before.abs() + 1.0)).all()


@pytest.mark.parametrize("beta", BETAS)
def test_alpha_selects_the_start_and_never_the_phase2_objective(beta):
    jobs = {alpha: _wrapper_job(alpha, beta, phase1=True).job for alpha in (0.0, 0.25, 1.0)}
    reference = jobs[0.0]
    for alpha in (0.25, 1.0):
        for name in ("W_orig", "H_orig", "dXXT", "scale", "zero"):
            assert torch.equal(getattr(jobs[alpha], name), getattr(reference, name)), (alpha, name)
        assert not torch.equal(jobs[alpha].W_int, reference.W_int)  # a different Phase-1 start


@pytest.mark.parametrize("beta", BETAS)
def test_gptaq_with_alpha_zero_is_gptq_at_the_same_beta(beta):
    gptaq = _wrapper_job(0.0, beta, phase1=True)
    gptq = _wrapper_job(0.25, beta, phase1=False)  # alpha is unused by GPTQ
    assert torch.equal(gptaq.phase1, gptq.phase1)
    for run in (gptaq, gptq):
        requant_kernel._execute_requant_jobs([run.job], workers=1, device=torch.device("cpu"))
    assert torch.equal(gptaq.layer.weight.data, gptq.layer.weight.data)


def test_phase2_flag_alone_decides_whether_the_statistic_reaches_the_job():
    assert _wrapper_job(0.25, 0.25, phase1=True, phase2=True).job.dXXT is not None
    assert _wrapper_job(0.25, 0.25, phase1=True, phase2=False).job.dXXT is None
    assert _wrapper_job(0.25, 0.25, phase1=False, phase2=True).job.dXXT is not None


# -- a fixture built to cross decision boundaries --------------------------------


class _OneLinearBlock(nn.Module):
    """A block with one quantized linear, optionally named like a routed expert."""

    def __init__(self, d, out, name="proj"):
        super().__init__()
        self.path = name.split(".")
        owner = self
        for part in self.path[:-1]:
            child = nn.Module()
            setattr(owner, part, child)
            owner = child
        setattr(owner, self.path[-1], nn.Linear(d, out, bias=False))

    def linear(self):
        module = self
        for part in self.path:
            module = getattr(module, part)
        return module

    def forward(self, x, attention_mask=None, position_ids=None, position_embeddings=None):
        return self.linear()(x)


def _orthogonal_inputs(d, n, seed):
    """``[n, d]`` inputs with ``(2/n) U^T U = 2 I``: the coordinates decouple."""
    g = torch.Generator().manual_seed(seed)
    basis, _ = torch.linalg.qr(torch.randn(n, d, generator=g, dtype=torch.float64))
    return (basis * n ** 0.5).float()


def _boundary_fixture(name="proj", gamma=1.0, seed=11, wrap_act_quant=False):
    """One linear whose reference inputs are ``X = (1 + gamma) U``.

    With decoupled coordinates the ``L_beta`` optimum on the grid is
    ``clamp(round((1 + beta gamma) w / s))`` per weight, so the paired target
    crosses rounding boundaries by construction and the H-only optimum is RTN.
    """
    d, out, n = 6, 4, 48
    torch.manual_seed(seed)
    block = _OneLinearBlock(d, out, name)
    linear = block.linear()
    original = linear.weight.data.clone()
    quantizer = WeightQuantizer()
    quantizer.configure(4, perchannel=True, sym=True, clip_scale_search=False)
    quantizer.find_params(original)
    rtn, _, _ = quantizer.fake_quantize(original)
    linear.weight.data = rtn.clone()
    if wrap_act_quant:
        wrapped = ActQuantWrapper(linear)
        wrapped.quantizer.configure(bits=4, sym=False, clip_ratio=0.9)
        setattr(block, name, wrapped)
    U = _orthogonal_inputs(d, n, seed).reshape(4, n // 4, d)
    X = (1.0 + gamma) * U
    scale = quantizer.expanded_params(d)[0].float().expand_as(original)
    return SimpleNamespace(
        block=block, linear=linear, name=name, original=original, rtn=rtn, quantizer=quantizer,
        U=U, X=X, scale=scale, gamma=gamma, d=d,
    )


def _predicted(fx, beta):
    codes = torch.clamp(torch.round((1.0 + beta * fx.gamma) * fx.original / fx.scale), -8, 7)
    return codes * fx.scale


def _refine_layer(fx, beta, *, paired, require_paired=False, fp_inputs="default", jobs=None):
    """``requant_layer`` (the RTN + ReQuant path) on the fixture, in two forward batches."""
    if fp_inputs == "default":
        fp_inputs = (
            {fx.name: [fx.X[i:i + 2].reshape(-1, fx.d).T.contiguous() for i in (0, 2)]} if paired else None
        )
    args = SimpleNamespace(
        requant_sweeps=4, requant_candidates=2, requant_beta=beta, requant_min_gain_eps=0.0,
        requant_strategy="cyclic", solve_intra_parallel=1,
    )
    real = requant_kernel._execute_requant_jobs

    def spy(pending, **kwargs):
        if jobs is not None:
            jobs.extend((job.name, job.H_orig, job.dXXT) for job in pending)
        return real(pending, **kwargs)

    with patch.object(requant_kernel, "_execute_requant_jobs", spy):
        return requant_layer(
            fx.block, {fx.name: getattr(fx.block, fx.name, None) or fx.linear}, [[fx.name]], 0,
            {f"model.layers.0.{fx.name}": fx.quantizer}, {f"model.layers.0.{fx.name}": fx.original},
            fx.U, None, None, None, args, torch.device("cpu"),
            fp_inputs_cache=fp_inputs, forward_batch_size=2, context_batch_size=2,
            require_paired=require_paired,
        )


@pytest.mark.parametrize("beta", BETAS)
def test_rtn_refinement_reaches_the_paired_optimum_only_with_the_cross_term(beta):
    fx = _boundary_fixture()
    assert not torch.equal(_predicted(fx, 0.25), fx.rtn)  # boundaries are crossed by construction
    solved = _refine_layer(fx, beta, paired=True, require_paired=True)
    assert solved == {"paired": 1, "h_only": 0, "h_only_routed": 0, "unobserved": 0}
    assert torch.equal(fx.linear.weight.data, _predicted(fx, beta))

    fx = _boundary_fixture()
    solved = _refine_layer(fx, beta, paired=False)
    assert solved == {"paired": 0, "h_only": 1, "h_only_routed": 0, "unobserved": 0}
    assert torch.equal(fx.linear.weight.data, fx.rtn)  # H-only: RTN is already optimal


@pytest.mark.parametrize("phase1", (False, True), ids=("gptq", "gptaq"))
@pytest.mark.parametrize("beta", BETAS)
def test_gptq_family_refinement_reaches_the_paired_optimum_only_with_the_cross_term(phase1, beta):
    """Same fixture through the GPTQ / GPTAQ wrapper: Phase-1 is RTN here (diagonal ``H`` and ``C``)."""
    fx = _boundary_fixture()
    for phase2 in (True, False):
        layer = nn.Linear(fx.d, fx.original.shape[0], bias=False)
        layer.weight.data = fx.original.clone()
        wrapper = GPTQReQuant(layer, use_dxxt=True, use_phase1_dxxt=phase1, use_phase2_dxxt=phase2)
        wrapper.quantizer = WeightQuantizer()
        wrapper.quantizer.configure(4, perchannel=True, sym=True, clip_scale_search=False)
        for i in (0, 2):
            wrapper.fp_inp = [fx.X[i:i + 2].reshape(-1, fx.d).T.contiguous()]
            wrapper.add_batch(fx.U[i:i + 2], None)
        wrapper.fasterquant(
            alpha=1.0, requant_sweeps=4, requant_candidates=2, requant_beta=beta,
            requant_min_gain_eps=0.0, defer_requant=True, linear_name="proj",
        )
        assert torch.equal(layer.weight.data, fx.rtn)
        requant_kernel._execute_requant_jobs([wrapper._pending_requant], workers=1, device=torch.device("cpu"))
        expected = _predicted(fx, beta) if phase2 else fx.rtn
        assert torch.equal(layer.weight.data, expected)


def test_missing_or_incomplete_reference_inputs_raise_instead_of_falling_back():
    fx = _boundary_fixture()
    with pytest.raises(RuntimeError, match="Refusing to fall back to H-only"):
        _refine_layer(fx, 0.25, paired=True, require_paired=True, fp_inputs={})
    one_batch = {fx.name: [fx.X[0:2].reshape(-1, fx.d).T.contiguous()]}
    fx = _boundary_fixture()
    # A complete cache is checked before the first statistics forward.
    with pytest.raises(RuntimeError, match="1 full-precision input batches for 2 quantized calibration forwards"):
        _refine_layer(fx, 0.25, paired=True, fp_inputs=one_batch)
    assert torch.equal(fx.linear.weight.data, fx.rtn)
    fx = _boundary_fixture()
    extra = {fx.name: [fx.X[i:i + 2].reshape(-1, fx.d).T.contiguous() for i in (0, 2, 0)]}
    with pytest.raises(RuntimeError, match="not paired"):
        _refine_layer(fx, 0.25, paired=True, fp_inputs=extra)
    assert torch.equal(fx.linear.weight.data, fx.rtn)  # nothing was solved


def test_routed_experts_stay_h_only_even_when_reference_inputs_are_offered():
    fx = _boundary_fixture(name="mlp.experts.0.down_proj")
    jobs = []
    solved = _refine_layer(fx, 1.0, paired=True, require_paired=True, jobs=jobs)
    assert solved == {"paired": 0, "h_only": 0, "h_only_routed": 1, "unobserved": 0}
    assert [(name, dxxt is None) for name, _, dxxt in jobs] == [(fx.name, True)]
    assert torch.equal(fx.linear.weight.data, fx.rtn)


def test_statistics_use_the_inputs_after_activation_fake_quant():
    """``U`` is what the weight sees: hooks sit inside the activation quantizer."""
    fx = _boundary_fixture(wrap_act_quant=True)
    jobs = []
    _refine_layer(fx, 0.25, paired=True, require_paired=True, jobs=jobs)
    (_, H, C), = jobs
    quantizer = ActQuantizer()
    quantizer.configure(bits=4, sym=False, clip_ratio=0.9)
    seen = []
    for i in (0, 2):
        batch = fx.U[i:i + 2]
        quantizer.find_params(batch)
        seen.append(quantizer(batch).reshape(-1, fx.d).T)
    U = torch.cat(seen, dim=1).double()
    X = fx.X.reshape(-1, fx.d).T.double()
    assert not torch.allclose(U, fx.U.reshape(-1, fx.d).T.double(), atol=1e-3)  # A4 changed the inputs
    H_ref, C_ref = _stats(U, X)
    assert torch.allclose(H.double(), H_ref, rtol=1e-4, atol=1e-4)
    assert torch.allclose(C.double(), C_ref, rtol=1e-4, atol=1e-4)


# -- the real drivers on the hybrid MoE fixture ----------------------------------


def _toy_batches(seed=1, windows=8, batch=2):
    tokens = torch.randint(0, 32, (windows, T), generator=torch.Generator().manual_seed(seed))
    return [tokens[i:i + batch] for i in range(0, windows, batch)]


def _toy_config(algorithm, *, a_bits=16, alpha=0.25, use_requant=True, **requant):
    common = dict(
        bits=4, sym=False, group_size=-1, a_bits=a_bits, use_requant=use_requant, clip_scale_search=False,
        requant=ReQuantHParams(**{"num_sweeps": 2, "num_candidates": 2, **requant}),
        rotation=RotationConfig(enabled=False),
    )
    if algorithm == "rtn":
        return RTNConfig(**common)
    if algorithm == "gptq":
        return GPTQConfig(**common)
    return GPTAQConfig(**common, alpha=alpha)


def _kind(name):
    return "routed" if ".experts." in name else "shared" if "shared_expert" in name else "dense"


def _run_toy(config, *, n_layers=2, seed=5, batches=None, model=None, expert_parallel=False):
    """Run the real driver; returns the model, every Phase-2 job and the captured session."""
    model = model if model is not None else _build(T=T, n_layers=n_layers, seed=seed)
    jobs, sessions = [], []
    real_driver, real_kernel = driver._execute_requant_jobs, requant_kernel._execute_requant_jobs
    real_persist = driver._persist_block

    def record(pending):
        for job in pending:
            jobs.append(SimpleNamespace(
                name=job.name, kind=_kind(job.name), beta=job.cfg.beta,
                dxxt=None if job.dXXT is None else job.dXXT.clone(),
                start=None if job.W_int is None else job.W_int.clone(),
            ))

    def spy_driver(pending, **kwargs):
        record(pending)
        return real_driver(pending, **kwargs)

    def spy_kernel(pending, **kwargs):
        record(pending)
        return real_kernel(pending, **kwargs)

    def spy_persist(session, block):
        sessions.append(session)
        return real_persist(session, block)

    run = driver.run_rtn if str(config.algorithm) == "rtn" else driver.run_gptq_family
    with patch.object(driver, "_execute_requant_jobs", spy_driver), \
            patch.object(requant_kernel, "_execute_requant_jobs", spy_kernel), \
            patch.object(driver, "_persist_block", spy_persist):
        run(
            model, config, batches or _toy_batches(), device="cpu", seqlen=T,
            expert_parallel_solve="true" if expert_parallel else "false",
        )
    return SimpleNamespace(model=model, jobs=jobs, session=sessions[-1] if sessions else None)


def _same_weights(a, b):
    return all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


@pytest.mark.parametrize("algorithm", ("rtn", "gptq", "gptaq"))
@pytest.mark.parametrize("a_bits", (16, 4))
def test_every_initialiser_gets_the_same_phase2_statistic_policy(algorithm, a_bits):
    paired = _run_toy(_toy_config(algorithm, a_bits=a_bits, mismatch="paired", beta=0.25))
    kinds = {kind: [job for job in paired.jobs if job.kind == kind] for kind in ("dense", "shared", "routed")}
    assert all(kinds.values()), {kind: len(found) for kind, found in kinds.items()}
    assert all(job.dxxt is not None for job in kinds["dense"] + kinds["shared"])
    assert all(job.dxxt is None for job in kinds["routed"])  # never paired by position
    assert all(job.beta == 0.25 for job in paired.jobs)
    assert not any(isinstance(m, ActQuantWrapper) for m in paired.model.modules())

    none = _run_toy(_toy_config(algorithm, a_bits=a_bits, mismatch="none", beta=0.25))
    assert [job.name for job in none.jobs] == [job.name for job in paired.jobs]
    assert all(job.dxxt is None for job in none.jobs)

    zero = _run_toy(_toy_config(algorithm, a_bits=a_bits, mismatch="paired", beta=0.0))
    assert all(job.dxxt is None for job in zero.jobs)  # an unused statistic is not collected
    assert _same_weights(zero.model, none.model)
    if algorithm == "rtn":
        assert none.session.fp_inps is None and zero.session.fp_inps is None  # no unused FP bank
        assert paired.session.fp_inps is not None


@pytest.mark.parametrize("algorithm", ("rtn", "gptq", "gptaq"))
def test_first_group_statistic_is_zero_without_activation_quant_and_not_with_it(algorithm):
    """Block 0's input group reads identical streams at A16; A4 quantizes one of them."""
    a16 = _run_toy(_toy_config(algorithm, a_bits=16), n_layers=1)
    a4 = _run_toy(_toy_config(algorithm, a_bits=4), n_layers=1)
    first16 = next(job for job in a16.jobs if job.dxxt is not None)
    first4 = next(job for job in a4.jobs if job.name == first16.name)
    assert first16.dxxt.abs().max().item() == 0.0
    assert first4.dxxt.abs().max().item() > 0.0
    assert any(job.dxxt.abs().max().item() > 0.0 for job in a16.jobs if job.dxxt is not None)


@pytest.mark.parametrize("a_bits", (16, 4))
@pytest.mark.parametrize("mismatch", ("paired", "none"))
def test_driver_gptaq_with_alpha_zero_is_gptq_at_the_same_beta(a_bits, mismatch):
    gptq = _run_toy(_toy_config("gptq", a_bits=a_bits, mismatch=mismatch, beta=0.25))
    gptaq = _run_toy(_toy_config("gptaq", a_bits=a_bits, alpha=0.0, mismatch=mismatch, beta=0.25))
    assert _same_weights(gptq.model, gptaq.model)


def test_driver_alpha_and_beta_are_independent():
    runs = {
        (alpha, beta): _run_toy(_toy_config("gptaq", a_bits=4, alpha=alpha, beta=beta), n_layers=1)
        for alpha in (0.0, 1.0) for beta in (0.0, 1.0)
    }
    start = {key: run.jobs[0].start for key, run in runs.items()}  # Phase-1 codes of the first job
    assert torch.equal(start[0.0, 0.0], start[0.0, 1.0]) and torch.equal(start[1.0, 0.0], start[1.0, 1.0])
    assert not torch.equal(start[0.0, 1.0], start[1.0, 1.0])  # alpha moves Phase-1 ...
    assert not _same_weights(runs[1.0, 0.0].model, runs[1.0, 1.0].model)  # ... beta moves Phase-2
    assert runs[1.0, 1.0].jobs[0].beta == 1.0 and runs[1.0, 0.0].jobs[0].dxxt is None


def _reference_output(model, batches):
    """Last-block outputs of the untouched full-precision model."""
    outputs = []
    last = model.model.language_model.layers[-1]
    handle = last.register_forward_hook(
        lambda _m, _i, out: outputs.append((out[0] if isinstance(out, tuple) else out).detach().clone())
    )
    try:
        with torch.no_grad():
            for batch in batches:
                model(batch)
    finally:
        handle.remove()
    return torch.cat(outputs)


@pytest.mark.parametrize("a_bits", (16, 4))
def test_rtn_reference_stream_is_the_full_precision_model(a_bits):
    """The reference bank is advanced through the original weights without activation quant."""
    pristine = _build(T=T, n_layers=3, seed=5)
    batches = _toy_batches()
    expected = _reference_output(copy.deepcopy(pristine), batches)
    run = _run_toy(_toy_config("rtn", a_bits=a_bits), model=copy.deepcopy(pristine), batches=batches)
    assert torch.allclose(run.session.fp_inps, expected, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(run.session.inps, expected, rtol=1e-3, atol=1e-3)
    assert not _same_weights(run.model, pristine)


@pytest.mark.parametrize("a_bits", (16, 4))
@pytest.mark.parametrize("beta", (0.25, 1.0))
def test_rtn_streamed_reference_matches_the_cached_reference(a_bits, beta, monkeypatch):
    config = _toy_config("rtn", a_bits=a_bits, beta=beta)
    streamed = _run_toy(config)
    with patch.object(driver, "_capture_fp_block_inputs", wraps=driver._capture_fp_block_inputs) as capture:
        assert _same_weights(_run_toy(config).model, streamed.model)
        assert capture.call_count == 0  # streaming holds one batch, not the block's cache
        monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", "cache")
        cached = _run_toy(config)
        assert capture.call_count == 2
    assert _same_weights(cached.model, streamed.model)
    assert not _same_weights(streamed.model, _run_toy(_toy_config("rtn", a_bits=a_bits, mismatch="none")).model)


@pytest.mark.parametrize("algorithm", ("rtn", "gptq", "gptaq"))
def test_h_only_refinement_does_no_reference_work(algorithm):
    config = _toy_config(algorithm, a_bits=4, mismatch="none")
    with patch.object(driver, "_capture_fp_block_inputs", wraps=driver._capture_fp_block_inputs) as capture, \
            patch.object(driver, "_StreamedReference", wraps=driver._StreamedReference) as stream, \
            patch.object(driver, "_capture_calibration", wraps=driver._capture_calibration) as calibration:
        _run_toy(config)
    # GPTAQ still needs the statistic for Phase-1; RTN and GPTQ need nothing.
    assert (capture.call_count > 0) == (algorithm == "gptaq")
    assert stream.call_count == 0
    assert calibration.call_args.kwargs["keep_fp"] == (algorithm == "gptaq")


@pytest.mark.parametrize("algorithm", ("rtn", "gptq", "gptaq"))
def test_activation_wrappers_are_removed_when_refinement_fails(algorithm):
    model = _build(T=T, n_layers=2, seed=5)
    target = requant_kernel if algorithm == "rtn" else driver
    with patch.object(target, "_execute_requant_jobs", side_effect=RuntimeError("solver failed")):
        with pytest.raises(RuntimeError, match="solver failed"):
            run = driver.run_rtn if algorithm == "rtn" else driver.run_gptq_family
            run(model, _toy_config(algorithm, a_bits=4), _toy_batches(), device="cpu", seqlen=T)
    assert not any(isinstance(m, ActQuantWrapper) for m in model.modules())


def test_failed_reference_forward_restores_quantized_weights_and_quantizers():
    model = _build(T=T, n_layers=1, seed=5)
    pristine = copy.deepcopy(model)
    real, calls = driver._forward_bank_batch, []

    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("reference forward failed")
        return real(*args, **kwargs)

    seen = {}
    real_stream = driver._StreamedReference

    def stream(session, block, fp_weights, groups):
        seen["reference"] = real_stream(session, block, fp_weights, groups)
        seen["layer"] = block.layer
        return seen["reference"]

    with patch.object(driver, "_forward_bank_batch", failing), patch.object(driver, "_StreamedReference", stream):
        with pytest.raises(RuntimeError, match="reference forward failed"):
            driver.run_rtn(model, _toy_config("rtn", a_bits=4), _toy_batches(), device="cpu", seqlen=T)
    reference = seen["reference"]
    assert reference.swaps and reference.act_quantizers
    # The block holds its RTN weights (not the original ones the reference forward swapped in).
    assert all(module.weight.data is not original for module, original in reference.swaps)
    assert not _same_weights(model, pristine)
    assert all(quantizer.bits == 4 for quantizer in reference.act_quantizers)
    assert not reference.cache.handles and not any(reference.cache.fp_cache.values())
    assert not any(isinstance(m, ActQuantWrapper) for m in model.modules())


def test_gptq_family_refuses_a_missing_reference_capture():
    with patch.object(driver, "_fp_cache_names", return_value=[]):
        with pytest.raises(RuntimeError, match="full-precision inputs\\s+were not captured"):
            _run_toy(_toy_config("gptaq"), n_layers=1)


# -- configuration paths ----------------------------------------------------------


def _load_cli():
    path = Path(__file__).parents[1] / "scripts" / "run_quantization.py"
    spec = importlib.util.spec_from_file_location("run_quantization_mismatch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cli_args(cli, *extra):
    argv = ["run_quantization.py", "--pretrained-model", "model", "--quantized-model-dir", "out", *extra]
    with patch.object(sys, "argv", argv):
        return cli.get_args()


def test_beta_default_is_shared_by_python_yaml_and_cli(tmp_path):
    cli = _load_cli()
    assert ReQuantHParams().beta == DEFAULT_REQUANT_BETA == 0.25
    assert str(ReQuantHParams().mismatch) == "paired" and ReQuantHParams().calib_act_quant is None
    args = _cli_args(cli, "--requant")
    assert args.requant_beta == 0.25 and args.requant_mismatch == "paired"
    assert args.requant_calib_act_quant == "auto"
    assert cli._build_standalone_quant_config(args).requant.beta == 0.25

    preset = tmp_path / "preset.yaml"
    preset.write_text(
        "pretrained_model: model\noutput_dir: out\nquant:\n  algorithm: gptq\n  use_requant: true\n",
        encoding="utf-8",
    )
    loaded = ExperimentConfig.load(str(preset))
    assert loaded.quant.requant.beta == 0.25 and str(loaded.quant.requant.mismatch) == "paired"
    args = _cli_args(cli, "--config", str(preset))
    assert (args.requant_beta, args.requant_mismatch, args.requant_calib_act_quant) == (0.25, "paired", "auto")


def test_explicit_overrides_round_trip_through_yaml_and_cli(tmp_path):
    cli = _load_cli()
    preset = tmp_path / "preset.yaml"
    preset.write_text(
        "pretrained_model: model\noutput_dir: out\nquant:\n  algorithm: gptaq\n  a_bits: 4\n"
        "  use_requant: true\n  requant:\n    beta: 0\n    mismatch: none\n    calib_act_quant: off\n",
        encoding="utf-8",
    )
    loaded = ExperimentConfig.load(str(preset))
    assert loaded.quant.requant.beta == 0 and loaded.quant.requant.calib_act_quant is False  # zero is honoured
    policy = resolve_requant_policy(loaded.quant)
    assert (policy.mismatch, policy.paired, policy.calib_act_quant) == ("none", False, False)

    args = _cli_args(cli, "--config", str(preset))
    assert (args.requant_beta, args.requant_mismatch, args.requant_calib_act_quant) == (0, "none", "off")
    # Explicit flags win over the preset, one at a time; alpha (CLI only) stays independent of beta.
    args = _cli_args(
        cli, "--config", str(preset), "--requant-mismatch", "paired", "--requant-beta", "1", "--alpha", "0.5"
    )
    assert (args.requant_beta, args.requant_mismatch, args.requant_calib_act_quant) == (1.0, "paired", "off")
    config = cli._build_standalone_quant_config(args)
    policy = resolve_requant_policy(config)
    assert (policy.paired, policy.beta_eff, policy.alpha, policy.calib_act_quant) == (True, 1.0, 0.5, False)

    saved = tmp_path / "resolved.yaml"
    cli._experiment_from_args(args).save(str(saved))
    again = ExperimentConfig.load(str(saved)).quant.requant
    assert (again.beta, str(again.mismatch), again.calib_act_quant) == (1.0, "paired", False)
    args = _cli_args(cli, "--config", str(saved))
    assert (args.requant_beta, args.requant_mismatch, args.requant_calib_act_quant) == (1.0, "paired", "off")


@pytest.mark.parametrize(
    "algorithm, a_bits, requant, expected",
    [
        # (paired, calibration act-quant, computes what the path did before the switch existed)
        ("rtn", 16, {}, (True, False, False)),
        ("rtn", 4, {}, (True, True, False)),
        ("rtn", 16, {"mismatch": "none"}, (False, False, True)),
        ("rtn", 4, {"mismatch": "none"}, (False, True, False)),
        ("rtn", 4, {"mismatch": "none", "calib_act_quant": False}, (False, False, True)),
        ("rtn", 4, {"beta": 0.0, "calib_act_quant": "off"}, (False, False, True)),
        ("gptq", 16, {}, (True, False, True)),
        ("gptq", 4, {}, (True, True, True)),
        ("gptq", 4, {"calib_act_quant": True}, (True, True, True)),
        ("gptq", 4, {"calib_act_quant": False}, (True, False, False)),
        ("gptq", 16, {"mismatch": "none"}, (False, False, False)),
        ("gptq", 16, {"beta": 0.0}, (False, False, True)),
        ("gptq", 16, {"mismatch": "none", "beta": 0.0}, (False, False, True)),
        ("gptaq", 16, {}, (True, False, False)),
        ("gptaq", 4, {"mismatch": "none"}, (False, True, True)),
        ("gptaq", 16, {"beta": 0.0}, (False, False, True)),
        ("gptaq", 4, {"mismatch": "none", "calib_act_quant": False}, (False, False, False)),
    ],
)
def test_effective_policy_and_which_runs_reproduce_earlier_behaviour(algorithm, a_bits, requant, expected):
    config = _toy_config(algorithm, a_bits=a_bits, **requant)
    policy = resolve_requant_policy(config)
    assert (policy.paired, policy.calib_act_quant, policy.legacy_equivalent) == expected
    assert policy.beta_eff == (policy.beta if policy.paired else 0.0)
    payload = driver._fingerprint_payload(config)["requant"]
    if policy.legacy_equivalent:
        # The fingerprint is what it was before the fields existed: old checkpoints resume.
        assert "mismatch" not in payload and "calib_act_quant" not in payload
    else:
        assert payload["mismatch"] == ("paired" if policy.paired else "none")
        assert payload["calib_act_quant"] == policy.calib_act_quant


def test_policy_edge_cases():
    off = resolve_requant_policy(_toy_config("gptaq", a_bits=4, use_requant=False))
    assert not off.enabled and not off.paired and not off.calib_act_quant and off.legacy_equivalent
    assert "mismatch" not in driver._fingerprint_payload(_toy_config("rtn", use_requant=False))["requant"]
    assert resolve_requant_policy(_toy_config("gptaq", alpha=0.7)).alpha == 0.7
    assert resolve_requant_policy(_toy_config("gptq")).alpha is None
    for bad in ("full", "", None, True):
        with pytest.raises(AutoQuantConfigurationError, match="'paired' or 'none'"):
            resolve_requant_policy(_toy_config("gptq", mismatch=bad))
    with pytest.raises(AutoQuantConfigurationError, match="calib_act_quant"):
        resolve_requant_policy(_toy_config("gptq", calib_act_quant="sometimes"))
    summary = resolve_requant_policy(_toy_config("gptaq", a_bits=4)).summary()
    assert summary["mismatch"] == "paired" and summary["alpha"] == 0.25 and summary["beta_eff"] == 0.25
    assert summary["calib_act_quant"] is True and "routed MoE experts are H-only" in summary["fallbacks"][0]
    zero = resolve_requant_policy(_toy_config("gptq", beta=0.0)).summary()
    assert zero["mismatch"] == "none" and zero["requested_mismatch"] == "paired" and "beta=0" in zero["fallbacks"][0]
    json.dumps(summary)


# -- resume -------------------------------------------------------------------------


@pytest.fixture
def source(tmp_path):
    """A full-precision checkpoint on disk for disk-layerwise runs."""
    reference = _build(n_layers=N_LAYERS, seed=23)
    src = tmp_path / "src"
    src.mkdir()
    save_file({k: v.contiguous() for k, v in reference.state_dict().items()}, str(src / "model.safetensors"))
    return reference, src


def _disk_run(reference, src, out, config, *, resume=False, crash_at=None):
    model = _streamed(reference)
    ctx = _context(src, model, out, resume=resume)
    if crash_at is not None:
        real_load = ctx.load_block

        def load(layers, i, dev):
            if i == crash_at:
                raise RuntimeError("simulated crash")
            return real_load(layers, i, dev)

        ctx.load_block = load
    run = driver.run_rtn if str(config.algorithm) == "rtn" else driver.run_gptq_family
    run(model, config, _toy_batches(), device="cpu", seqlen=T, disk_ctx=ctx)
    return ctx


def _saved_layers(out):
    return [
        torch.load(out / "layers" / f"layer_{i:04d}.pt", weights_only=False)["state_dict"] for i in range(N_LAYERS)
    ]


@pytest.mark.parametrize("a_bits", (16, 4))
def test_paired_rtn_resumes_both_streams_bit_for_bit(source, tmp_path, a_bits):
    reference, src = source
    config = _toy_config("rtn", a_bits=a_bits)
    _disk_run(reference, src, tmp_path / "full", config)
    with pytest.raises(RuntimeError, match="simulated crash"):
        _disk_run(reference, src, tmp_path / "out", config, crash_at=2)
    resumed = _disk_run(reference, src, tmp_path / "out", config, resume=True)
    assert resumed.start_layer == 2
    for got, expected in zip(_saved_layers(tmp_path / "out"), _saved_layers(tmp_path / "full")):
        assert got.keys() == expected.keys()
        assert all(torch.equal(got[key], expected[key]) for key in got)


@pytest.mark.parametrize(
    "algorithm, before, after",
    [
        ("gptaq", {"mismatch": "none"}, {"mismatch": "paired"}),
        ("rtn", {"mismatch": "none"}, {"mismatch": "paired"}),
        ("gptq", {"mismatch": "paired"}, {"mismatch": "none"}),
        ("gptq", {"calib_act_quant": None}, {"calib_act_quant": False}),
    ],
)
def test_resume_under_another_objective_is_refused_with_an_explanation(
    source, tmp_path, algorithm, before, after
):
    reference, src = source
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="simulated crash"):
        _disk_run(reference, src, out, _toy_config(algorithm, a_bits=4, **before), crash_at=2)
    with pytest.raises(RuntimeError, match="different run") as error:
        _disk_run(reference, src, out, _toy_config(algorithm, a_bits=4, **after), resume=True)
    message = str(error.value)
    assert "requant_objective" in message and "The ReQuant objective differs" in message
    assert "mismatch=" in message and "calibration act-quant=" in message


def _as_previous_release(out):
    """Rewrite the manifest identity as the release before ``requant.mismatch`` wrote it."""
    path = out / MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    dropped = ("requant_objective", "config_effective", "phase2_statistics")  # added by v3 / v4
    identity = {k: v for k, v in manifest["run_identity"].items() if k not in dropped}
    manifest["run_identity"] = {**identity, "version": 2}
    path.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize(
    "algorithm, requant",
    [("gptq", {}), ("gptaq", {"mismatch": "none"}), ("rtn", {"mismatch": "none", "calib_act_quant": False})],
)
def test_checkpoints_of_the_previous_release_resume_under_the_same_objective(
    source, tmp_path, algorithm, requant, monkeypatch
):
    """Same configuration fingerprint as before ``requant.mismatch`` existed.

    Such a checkpoint also predates the Phase-2 statistics fix, so it is
    resumed only when the user vouches that its layers were not affected
    (``tests/test_requant_phase2_correctness.py`` covers the refusal).
    """
    reference, src = source
    config = _toy_config(algorithm, a_bits=4, beta=0.3, **requant)
    assert resolve_requant_policy(config).legacy_equivalent
    _disk_run(reference, src, tmp_path / "full", config)
    with pytest.raises(RuntimeError, match="simulated crash"):
        _disk_run(reference, src, tmp_path / "out", config, crash_at=2)
    _as_previous_release(tmp_path / "out")
    with pytest.raises(RuntimeError, match=driver._PRE_FIX_RESUME_ENV):
        _disk_run(reference, src, tmp_path / "out", config, resume=True)
    monkeypatch.setenv(driver._PRE_FIX_RESUME_ENV, "1")
    resumed = _disk_run(reference, src, tmp_path / "out", config, resume=True)
    assert resumed.start_layer == 2
    for got, expected in zip(_saved_layers(tmp_path / "out"), _saved_layers(tmp_path / "full")):
        assert all(torch.equal(got[key], expected[key]) for key in got)


def test_previous_release_checkpoint_with_another_beta_explains_the_default_change(source, tmp_path):
    reference, src = source
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="simulated crash"):
        _disk_run(reference, src, out, _toy_config("gptq", beta=0.3), crash_at=2)
    _as_previous_release(out)
    with pytest.raises(RuntimeError, match="different run") as error:
        _disk_run(reference, src, out, _toy_config("gptq"), resume=True)  # beta omitted: 0.25 now
    message = str(error.value)
    assert "predates requant.mismatch" in message and "defaults to 0.25" in message
    assert "requant.mismatch=none" in message and "requant.calib_act_quant=false" in message


# -- two ranks ----------------------------------------------------------------------


def _rank_worker(rank, world, init_file, out, algorithm, expert_parallel):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        run = _run_toy(_two_rank_config(algorithm), model=_build(T=T, n_layers=2, seed=5),
                       batches=_toy_batches(), **({"expert_parallel": True} if expert_parallel else {}))
        torch.save(
            {
                "state": run.model.state_dict(),
                "jobs": [(job.name, job.kind, job.dxxt is not None) for job in run.jobs],
                "fp_rows": None if run.session.fp_inps is None else run.session.fp_inps.shape[0],
            },
            f"{out}_{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def _two_rank_config(algorithm):
    return _toy_config(algorithm, a_bits=4, beta=0.25)


@pytest.mark.parametrize(
    "algorithm, expert_parallel",
    [("rtn", False), ("rtn", True), ("gptq", False), ("gptaq", False), ("gptaq", True)],
    ids=["rtn-data-parallel-streamed", "rtn-expert-parallel-cached", "gptq-data-parallel",
         "gptaq-data-parallel", "gptaq-expert-parallel"],
)
def test_two_ranks_refine_against_the_paired_target_and_stay_in_sync(tmp_path, algorithm, expert_parallel):
    import torch.multiprocessing as mp

    mp.spawn(
        _rank_worker,
        args=(2, str(tmp_path / "init"), str(tmp_path / "res"), algorithm, expert_parallel),
        nprocs=2,
        join=True,
    )
    ranks = [torch.load(tmp_path / f"res_{r}.pt", weights_only=False) for r in range(2)]
    for name, tensor in ranks[0]["state"].items():
        assert torch.equal(tensor, ranks[1]["state"][name]), name  # identical on every rank
    solved = [job for res in ranks for job in res["jobs"]]
    assert solved and all(paired == (kind != "routed") for _name, kind, paired in solved)
    assert {kind for _name, kind, _paired in solved} == {"dense", "shared", "routed"}
    if expert_parallel:
        # Every linear is solved by exactly one rank.
        names = [name for res in ranks for name, _kind, _paired in res["jobs"]]
        single = _run_toy(_two_rank_config(algorithm))
        assert sorted(names) == sorted(job.name for job in single.jobs)
    assert all(res["fp_rows"] == 4 for res in ranks)  # each rank keeps its half of the reference bank
    # The merged statistics are the single-process ones up to summation order, so
    # nearly every code agrees (not asserted bit for bit: a tie can flip).
    single = _run_toy(_two_rank_config(algorithm)).model.state_dict()
    differing = sum(int((ranks[0]["state"][k] != v).sum()) for k, v in single.items())
    assert differing <= 0.02 * sum(v.numel() for v in single.values()), differing


# -- joint Q/K refinement keeps its own reference inputs -----------------------------


def test_joint_qk_refinement_runs_with_h_only_ordinary_requant():
    """``mismatch=none`` drops the statistic of ordinary ReQuant, not the joint solver's teacher inputs."""
    import test_qk_joint_pipeline as joint
    from auto_quant.calibration import qk_phase2

    def run(mismatch):
        config = joint._config()
        config.requant.mismatch = mismatch
        model = joint._llama(seed=5)
        captured, solved = [], []
        real_capture, real_solve = driver._capture_fp_block_inputs, qk_phase2.JointQKStep.solve

        def capture(layer, linears, groups, *args, **kwargs):
            captured.append([list(names) for names in groups])
            return real_capture(layer, linears, groups, *args, **kwargs)

        def solve(step, *args):
            solved.append(tuple(step.names))
            return real_solve(step, *args)

        jobs = []
        real_execute = driver._execute_requant_jobs

        def execute(pending, **kwargs):
            jobs.extend((job.name, job.dXXT is not None) for job in pending)
            return real_execute(pending, **kwargs)

        with patch.object(driver, "_capture_fp_block_inputs", capture), \
                patch.object(qk_phase2.JointQKStep, "solve", solve), \
                patch.object(driver, "_execute_requant_jobs", execute):
            joint._run(model, config)
        return SimpleNamespace(model=model, captured=captured, solved=solved, jobs=jobs)

    paired, none = run("paired"), run("none")
    assert none.solved == paired.solved and none.solved  # q_proj / k_proj were refined jointly
    assert all(not has for _name, has in none.jobs) and all(has for _name, has in paired.jobs)
    assert [name for name, _ in none.jobs] == [name for name, _ in paired.jobs]
    assert not any(name.endswith(joint.QK) for name, _ in none.jobs)  # never by ordinary ReQuant
    # Only the joint solver's group is captured when nothing else reads reference inputs.
    assert all(len(groups) == 1 and any(n.endswith("q_proj") for n in groups[0]) for groups in none.captured)
    assert all(len(groups) > 1 for groups in paired.captured)
