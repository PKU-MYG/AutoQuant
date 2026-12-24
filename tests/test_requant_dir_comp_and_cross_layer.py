"""Deterministic CPU (and optional CUDA) regression tests of the experimental objectives:
- RMSNorm-aware residual objective (norm_residual / norm_residual_sym)
- Exact SwiGLU midpoint decomposition
- Direction-aware gate/up compensation (vectorless identity, derivative limit,
  4*gamma^2 energy bound, BF16 stored-weight gain exactness, fixed grid)
- Robust weighting consistency across H, h, K
- Cross-layer validation Gain_next exactness and H-only fallback
- Bit-exact invariance when all new options are disabled (baseline parity & fingerprints)
"""
from __future__ import annotations

import copy
import math
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from auto_quant.algorithms.transforms.rotation import RotationConfig
from auto_quant.calibration.driver import (
    _config_fingerprint,
    _effective_config_fingerprint,
    run_rtn,
)
from auto_quant.config import (
    QuantConfig,
    ReQuantCrossLayerVal,
    ReQuantDirComp,
    ReQuantDirCompRobust,
    ReQuantHParams,
    ReQuantStrategy,
    ReQuantTokenWeight,
    resolve_requant_policy,
)
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.kernels.cross_layer_val import compute_cross_layer_gain
from auto_quant.kernels.dir_comp import (
    compute_robust_weights,
    rms_normalize_dir,
    silu_derivative,
    solve_dircomp_rows_parallel_greedy,
    swiglu_midpoint_decomposition,
    vectorless_gate_stats,
    vectorless_up_stats,
)

#: These tests are about the unrotated model (the rotation is on by default).
NO_ROTATION = RotationConfig(enabled=False)


# -- Tiny Qwen3/Llama-like SwiGLU Transformer for end-to-end deterministic tests --

class _TinyRMSNorm(nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (x32 * rms).to(x.dtype) * self.weight


class _TinyAttn(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        scale = 1.0 / math.sqrt(q.shape[-1])
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        T = x.shape[1]
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        return self.o_proj(torch.matmul(attn, v))


class _TinyMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyDecoderLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, eps: float = 1e-6):
        super().__init__()
        self.input_layernorm = _TinyRMSNorm(hidden, eps)
        self.self_attn = _TinyAttn(hidden)
        self.post_attention_layernorm = _TinyRMSNorm(hidden, eps)
        self.mlp = _TinyMLP(hidden, inter)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        h = hidden_states + self.self_attn(self.input_layernorm(hidden_states))
        return h + self.mlp(self.post_attention_layernorm(h))


class _TinyModel(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 32, inter: int = 48, n_layers: int = 3, eps: float = 1e-6, dtype=torch.bfloat16):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_TinyDecoderLayer(hidden, inter, eps) for _ in range(n_layers)])
        self.norm = _TinyRMSNorm(hidden, eps)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 32, inter: int = 48, n_layers: int = 3, eps: float = 1e-6, dtype=torch.bfloat16):
        super().__init__()
        self.config = type(
            "Cfg", (),
            {"hidden_size": hidden, "num_hidden_layers": n_layers, "vocab_size": vocab, "model_type": "qwen3", "rms_norm_eps": eps},
        )()
        self.model = _TinyModel(vocab, hidden, inter, n_layers, eps, dtype)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.to(dtype)

    def forward(self, input_ids: torch.Tensor):
        return self.lm_head(self.model(input_ids))


def _make_tiny_model(seed: int = 0, dtype=torch.bfloat16, n_layers: int = 3):
    torch.manual_seed(seed)
    m = _TinyCausalLM(vocab=64, hidden=32, inter=48, n_layers=n_layers, eps=1e-5, dtype=dtype)
    # Inject strong directional scale variation on one feature to test outlier robustness
    with torch.no_grad():
        m.model.layers[0].mlp.down_proj.weight[:, 0] *= 8.0
        m.model.layers[1].mlp.down_proj.weight[:, 0] *= 8.0
    return m


# -- Unit Tests: Sections 5.3, 5.4, 5.5, 5.6 --

def test_swiglu_midpoint_decomposition_exact():
    torch.manual_seed(0)
    gf = torch.randn(128, 64, dtype=torch.float64) * 3.0
    uf = torch.randn(128, 64, dtype=torch.float64) * 5.0
    gq = gf + torch.randn_like(gf) * 2.0
    uq = uf + torch.randn_like(uf) * 2.0
    dz, tg, tu = swiglu_midpoint_decomposition(gf, uf, gq, uq)
    assert torch.allclose(dz, tg + tu, atol=1e-12, rtol=1e-12)


def test_vectorless_secant_matches_direct_and_obeys_energy_bound():
    torch.manual_seed(1)
    T, d, C = 64, 32, 8
    eps = 1e-6
    gamma = 0.5
    y0 = torch.randn(T, d) * 10.0
    Yf = torch.randn(T, d) * 10.0
    # Inject massive activation spikes on both student-only and teacher-only tokens
    y0[0] *= 1000.0
    Yf[1] *= 1000.0
    y0[2] *= 1000.0
    Yf[2] *= 1000.0

    nu_f = rms_normalize_dir(Yf, eps)
    nu_0 = rms_normalize_dir(y0, eps)
    e_t = nu_f - nu_0
    y2 = y0.to(torch.float64).pow(2).sum(dim=-1) + d * eps
    ye = (y0.to(torch.float64) * (nu_f - nu_0)).sum(dim=-1)
    D = torch.randn(d, C) * 0.5
    af = torch.randn(T, C) * 2.0
    a0 = af + torch.randn(T, C) * 1.5
    u0 = torch.randn(T, C) * 3.0
    # Test exact zero delta_a edge case
    a0[5, 0] = af[5, 0]
    a0[6, 1] = af[6, 1] + 1e-9

    w, c, ell, p2, ep = vectorless_gate_stats(y0, e_t, y2, ye, af, a0, u0, D, eps=eps, gamma=gamma)
    assert torch.isfinite(w).all() and torch.isfinite(c).all() and torch.isfinite(ell).all()
    assert (w >= 0).all()

    # Check exact energy bound w_t c_t^2 <= gamma^2 ||e_t||^2 <= 4 * gamma^2
    e2_tok = (nu_f - nu_0).pow(2).sum(dim=-1, keepdim=True)
    assert (ell <= (gamma ** 2) * e2_tok + 1e-12).all()
    assert (ell <= 4.0 * (gamma ** 2) + 1e-12).all()

    # Check vectorless p2 and ep against direct nu(y0 + d_j * dz) - nu(y0)
    for j in range(C):
        dz = u0[:, j].to(torch.float64) * (F.silu(af[:, j].to(torch.float64)) - F.silu(a0[:, j].to(torch.float64)))
        y_pert = y0.to(torch.float64) + dz.unsqueeze(1) * D[:, j].to(torch.float64).unsqueeze(0)
        p_dir = rms_normalize_dir(y_pert, eps) - nu_0
        p2_dir = p_dir.pow(2).sum(dim=-1)
        ep_dir = (p_dir * (nu_f - nu_0)).sum(dim=-1)
        assert torch.allclose(p2[:, j], p2_dir, atol=1e-12, rtol=1e-11)
        assert torch.allclose(ep[:, j], ep_dir, atol=1e-12, rtol=1e-11)

    # Check continuous derivative limit matches finite difference at da = 1e-5
    a_pert = a0.clone()
    a_pert[10, 0] = af[10, 0] + 1e-5
    w_fd, _, _, _, _ = vectorless_gate_stats(y0, e_t, y2, ye, af, a_pert, u0, D, eps=eps, gamma=gamma)
    a_zero = a0.clone()
    a_zero[10, 0] = af[10, 0]
    w_lim, c_lim, ell_lim, _, _ = vectorless_gate_stats(y0, e_t, y2, ye, af, a_zero, u0, D, eps=eps, gamma=gamma)
    assert abs(float(w_fd[10, 0] - w_lim[10, 0])) / max(float(w_lim[10, 0]), 1e-12) < 1e-3
    assert float(c_lim[10, 0]) == 0.0 and float(ell_lim[10, 0]) == 0.0
    assert float(w_lim[10, 0]) > 0.0


def test_vectorless_up_stats_and_derivative_limit():
    torch.manual_seed(2)
    T, d, C = 32, 16, 4
    eps = 1e-6
    y0 = torch.randn(T, d) * 5.0
    Yf = torch.randn(T, d) * 5.0
    nu_f, nu_0 = rms_normalize_dir(Yf, eps), rms_normalize_dir(y0, eps)
    e_t = (nu_f - nu_0).float()
    y2 = y0.to(torch.float64).pow(2).sum(dim=-1) + d * eps
    ye = (y0.to(torch.float64) * (nu_f - nu_0)).sum(dim=-1)
    D = torch.randn(d, C)
    a_cur = torch.randn(T, C)
    uf = torch.randn(T, C)
    u0 = uf + torch.randn(T, C) * 0.5
    u0[0, 0] = uf[0, 0]
    w, c, ell, p2, ep = vectorless_up_stats(y0, e_t, y2, ye, a_cur, uf, u0, D, eps=eps, gamma=0.5)
    assert torch.isfinite(w).all() and (w >= 0).all()
    assert (ell <= 1.0 + 1e-12).all()
    assert float(c[0, 0]) == 0.0 and float(w[0, 0]) >= 0.0


def test_robust_weights_and_bf16_gain_exactness():
    torch.manual_seed(3)
    N, d, C = 256, 32, 4
    X = torch.randn(N, d, dtype=torch.float64)
    w_raw = torch.rand(N, C, dtype=torch.float64) * 2.0 + 0.05
    c_raw = torch.randn(N, C, dtype=torch.float64) * 0.4
    c_raw[0, :] *= 20.0  # outlier token
    ell = w_raw * c_raw * c_raw
    mismatch_w = torch.rand(N, dtype=torch.float64).clamp(0.01, 1.0)

    for mode in ("none", "mean", "rms", "median_pos", "mismatch"):
        rho = compute_robust_weights(ell, mode, mismatch_w=mismatch_w)
        assert (rho > 0).all() and (rho <= 1.0 + 1e-12).all()
        w_eff = rho * w_raw
        H = torch.zeros(C, d, d, dtype=torch.float64)
        h = torch.zeros(C, d, dtype=torch.float64)
        K = (w_eff * c_raw * c_raw).mean(dim=0)
        for j in range(C):
            xw = X * w_eff[:, j : j + 1].sqrt()
            H[j] = (2.0 / N) * (xw.t() @ xw)
            h[j] = (2.0 / N) * (X.t() @ (w_eff[:, j] * c_raw[:, j]))

        scale = torch.full((C, d), 0.13, dtype=torch.float64)
        zero = torch.zeros((C, d), dtype=torch.float64)
        W_int = torch.randint(-4, 4, (C, d)).to(torch.float64)
        Q0 = ((W_int - zero) * scale).to(torch.bfloat16).to(torch.float64)

        # Verify predicted coordinate gain matches exact float64 objective difference under BF16 storage
        for j in range(C):
            for col in range(0, d, 4):
                for k in (-2, -1, 1, 2):
                    zn = int(W_int[j, col].item()) + k
                    if zn < -4 or zn > 3:
                        continue
                    q_new = torch.tensor((zn - 0.0) * float(scale[j, col]), dtype=torch.float64).to(torch.bfloat16).to(torch.float64).item()
                    delta = q_new - float(Q0[j, col].item())
                    pred_gain = delta * float(h[j, col].item()) - 0.5 * delta * delta * float(H[j, col, col].item())
                    exact_L_new = float((w_eff[:, j] * (delta * X[:, col] - c_raw[:, j]).pow(2)).mean().item())
                    exact_gain = float(K[j].item()) - exact_L_new
                    assert abs(pred_gain - exact_gain) < 1e-11
                    assert not ((pred_gain > 1e-12 and exact_gain < -1e-12) or (pred_gain < -1e-12 and exact_gain > 1e-12))

        # Solve via exact reuse of _parallel_greedy_rows and confirm objective decreases strictly when moves > 0
        Q_new, W_int_new, n_upd, _ = solve_dircomp_rows_parallel_greedy(
            Q0, W_int, scale, zero, H, h, K, -4, 3,
            num_sweeps=4, num_candidates=2, min_gain_eps=0.2, weight_dtype=torch.bfloat16,
        )
        # Stored BF16 invariance
        assert torch.equal(Q_new, Q_new.to(torch.bfloat16).to(torch.float64))
        assert ((W_int_new >= -4) & (W_int_new <= 3)).all()
        for j in range(C):
            v = Q_new[j] - Q0[j]
            L_after = float((w_eff[:, j] * (X @ v - c_raw[:, j]).pow(2)).mean().item())
            if int(n_upd[j].item()) > 0:
                assert L_after < float(K[j].item())


def test_cross_layer_gain_exactness():
    torch.manual_seed(4)
    T, d = 64, 32
    Yf = torch.randn(T, d, dtype=torch.float64) * 10.0
    Y0 = Yf + torch.randn(T, d, dtype=torch.float64) * 2.0
    Yc = Yf + torch.randn(T, d, dtype=torch.float64) * 1.0
    nu_f = rms_normalize_dir(Yf, 1e-6)
    nu_0 = rms_normalize_dir(Y0, 1e-6)
    nu_c = rms_normalize_dir(Yc, 1e-6)
    m = compute_cross_layer_gain(nu_f, nu_0, nu_c)
    assert abs(m["gain_formula"] - m["gain_direct"]) < 1e-13
    assert m["gain_formula"] > 0


def test_cross_layer_validator_falls_back_to_h_only_when_worse():
    from auto_quant.calibration.driver import _build_block_context, _capture_block_inputs
    from auto_quant.kernels.cross_layer_val import (
        CrossLayerValidator,
        snapshot_block_weights,
    )
    from auto_quant.modeling.analyzer import ModelAnalyzer

    torch.manual_seed(17)
    model = _make_tiny_model(seed=17, dtype=torch.float32, n_layers=3)
    analyzer = ModelAnalyzer(model)
    val_batches = [torch.randint(0, 64, (2, 16))]
    val_inps, val_ea, val_kw = _capture_block_inputs(
        model, analyzer, val_batches, 16, torch.device("cpu"),
        inps_device=torch.device("cpu"),
    )
    val_ctx = _build_block_context(model, analyzer, val_batches, torch.device("cpu"), val_ea, val_kw)
    clv = CrossLayerValidator(val_inps, val_ctx, batch_size=2)
    layer0 = model.model.layers[0]
    layer1 = model.model.layers[1]
    linears0 = {n: m for n, m in layer0.named_modules() if isinstance(m, nn.Linear)}
    fp_weights = {f"model.layers.0.{k}": v.weight.data.detach().cpu().clone() for k, v in linears0.items()}
    h_only_snap = snapshot_block_weights(linears0)

    # Create a deliberately degraded candidate that corrupts layer0 weights
    with torch.no_grad():
        for mod in linears0.values():
            mod.weight.data.add_(torch.randn_like(mod.weight.data) * 0.5)
    bad_snap = snapshot_block_weights(linears0)

    winner, rec = clv.select_candidate(
        layer_idx=0,
        layer=layer0,
        next_layer=layer1,
        analyzer=analyzer,
        linears=linears0,
        fp_weights=fp_weights,
        candidates={"h_only": h_only_snap, "bad_cand": bad_snap},
        dev=torch.device("cpu"),
    )
    assert winner == "h_only"
    assert rec["next"]["bad_cand"]["gain_formula"] < 0.0
    for name, mod in linears0.items():
        assert torch.equal(mod.weight.data.detach().cpu(), h_only_snap[name])


def test_the_log_counts_the_jobs_of_the_candidate_that_was_kept(caplog):
    """``cross_layer_val=existing``: a block that keeps a paired candidate is not reported as H-only."""
    import logging
    import re

    torch.manual_seed(5)
    model = _make_tiny_model(seed=5, dtype=torch.float32, n_layers=3)
    batches = [torch.randint(0, 64, (4, 16)) for _ in range(4)]
    config = QuantConfig(
        algorithm="rtn", bits=3, group_size=16, sym=True, use_requant=True, rotation=NO_ROTATION,
        requant=ReQuantHParams(strategy="parallel_greedy", num_sweeps=2, cross_layer_val="existing"),
    )
    with caplog.at_level(logging.INFO, logger="auto_quant"):
        run_rtn(model, config, batches, device="cpu", seqlen=16, cross_layer_val_batches=batches[:2])
    winners = re.findall(r"cross_layer_val winner=(\w+)", caplog.text)
    counts = re.findall(r"phase2 jobs: paired=(\d+) residual=(\d+) h_only=(\d+)", caplog.text)
    assert len(winners) == 3 and set(winners) != {"h_only"}, winners
    for winner, (paired, residual, h_only) in zip(winners, counts):
        assert (int(paired) + int(residual) > 0) == (winner != "h_only"), (winner, paired, residual, h_only)


@pytest.mark.parametrize("options", (
    dict(cross_layer_val="existing"),
    dict(mismatch="paired", dir_comp="gate", dir_comp_top_features=6, dir_comp_chunk_features=2),
), ids=("cross_layer_val", "dir_comp"))
def test_a_cached_reference_leaves_modes_with_their_own_reference_alone(options, monkeypatch):
    """The reference bank advances once per block, and the H-only start gets no reference inputs."""
    torch.manual_seed(5)
    batches = [torch.randint(0, 64, (4, 16)) for _ in range(4)]
    config = QuantConfig(
        algorithm="rtn", bits=3, group_size=16, sym=True, use_requant=True, rotation=NO_ROTATION,
        requant=ReQuantHParams(strategy="parallel_greedy", num_sweeps=2, min_gain_eps=0.2, **options),
    )
    validation = {"cross_layer_val_batches": batches[:2]} if "cross_layer_val" in options else {}
    runs = {}
    for reference in ("stream", "cache"):
        monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference)
        runs[reference] = _make_tiny_model(seed=5, dtype=torch.float32, n_layers=3)
        run_rtn(runs[reference], config, batches, device="cpu", seqlen=16, **validation)
    for (name, streamed), cached in zip(runs["stream"].named_parameters(), runs["cache"].parameters()):
        assert torch.equal(streamed, cached), name


def test_direction_aware_compensation_refuses_several_processes(monkeypatch):
    """Its statistics are not merged: every rank would keep the weights of its own share of the data."""
    from auto_quant.calibration import driver
    from auto_quant.exceptions import AutoQuantConfigurationError

    monkeypatch.setattr(driver.dp, "get_world_size", lambda: 2)
    config = QuantConfig(
        algorithm="rtn", bits=3, group_size=16, sym=True, use_requant=True, rotation=NO_ROTATION,
        requant=ReQuantHParams(strategy="parallel_greedy", mismatch="none", dir_comp="gate"),
    )
    with pytest.raises(AutoQuantConfigurationError, match="dir_comp runs in one process"):
        run_rtn(_make_tiny_model(), config, [torch.randint(0, 64, (2, 16))], device="cpu", seqlen=16)


def test_a_streamed_reference_refuses_a_missing_original_weight():
    """Under expert-parallel solve a rank keeps only its own experts: the forward would use quantized ones."""
    from types import SimpleNamespace

    from auto_quant.calibration import driver

    linears = {"mlp.experts.0.gate_proj": nn.Linear(4, 4, bias=False), "mlp.experts.1.gate_proj": nn.Linear(4, 4, bias=False)}
    keys = [f"model.layers.0.{name}" for name in linears]
    session = SimpleNamespace(quantizers=dict.fromkeys(keys))
    block = SimpleNamespace(index=0, dev=torch.device("cpu"), linears=linears, layer=nn.ModuleDict())
    with pytest.raises(RuntimeError, match=r"experts\.1\.gate_proj: a streamed reference forward needs its original weight"):
        driver._StreamedReference(session, block, {keys[0]: linears["mlp.experts.0.gate_proj"].weight.data}, [])


def test_norm_residual_target_bounded_under_massive_outliers():
    from auto_quant.calibration.residual_targets import ResidualSite, ResidualTargets

    torch.manual_seed(19)
    T, d = 128, 32
    W = torch.randn(d, d) * 0.1
    X_q = torch.randn(T, d)
    X_f = X_q + torch.randn(T, d) * 0.05
    S_q = torch.randn(T, d) * 2.0
    S_f = S_q + torch.randn(T, d) * 0.1
    # Inject massive activations on student-only, teacher-only, and both
    S_q[0] *= 1000.0
    S_f[1] *= 1000.0
    S_q[2] *= 1000.0
    S_f[2] *= 1000.0

    Y_f = S_f + X_f @ W.t()
    target = Y_f - S_q  # residual target W X_f + (S_f - S_q)
    rt = ResidualTargets.__new__(ResidualTargets)
    rt.norm_eps = 1e-6
    rt.median_energy = {"y": float(Y_f.pow(2).mean(dim=-1).median().item())}
    rt._reference_end = lambda _site: Y_f
    site = ResidualSite(name="mlp.down_proj", kind="mlp", start="r", end="y")

    for mode in ("norm_residual", "norm_residual_sym"):
        U, w = rt.norm_residual_target_and_weights(
            site, mode, feat=X_q, target=target, weight=W,
        )
        assert torch.isfinite(U).all() and torch.isfinite(w).all()
        assert (w > 0).all()
        med_w = float(w.median().item())
        # Student-only and two-sided massive spikes strongly downweighted
        assert float(w[0].item()) < 1e-4 * med_w
        assert float(w[2].item()) < 1e-4 * med_w
        if mode == "norm_residual_sym":
            # Symmetric variant also downweights teacher-only massive spikes
            assert float(w[1].item()) < 1e-4 * med_w


def test_config_validation_and_fingerprint_invariance():
    from auto_quant import GPTQConfig

    base = QuantConfig(
        bits=3, group_size=16, sym=True, algorithm="rtn", use_requant=True, rotation=NO_ROTATION,
        requant=ReQuantHParams(strategy=ReQuantStrategy.parallel_greedy, num_sweeps=2),
    )
    # Exact commit 471243d2 historical resume fingerprint must stay bit-exact!
    legacy_cfg = GPTQConfig(
        use_requant=True, requant=ReQuantHParams(mismatch="none", threshold="surrogate"), rotation=NO_ROTATION,
    )
    assert _config_fingerprint(legacy_cfg) == "9862ec1ffbd07d3aad7c87582172677a9b05e09033ef6b6e4e38975d4a70fd9b"
    # Default new options must keep experimental() empty and fingerprints invariant
    pol = resolve_requant_policy(base)
    assert pol.experimental() == {}
    assert pol.dir_comp == "none" and pol.cross_layer_val == "none"

    # Invalid combinations refused explicitly
    with pytest.raises(AutoQuantConfigurationError):
        resolve_requant_policy(base.update_with(requant={"dir_comp_robust": "mean"}))
    with pytest.raises(AutoQuantConfigurationError):
        resolve_requant_policy(base.update_with(requant={"cross_layer_val": "dir_comp"}))
    with pytest.raises(AutoQuantConfigurationError):
        resolve_requant_policy(base.update_with(algorithm="gptq", requant={"dir_comp": "gate"}))

    # Turning on dir_comp / cross_layer_val changes effective fingerprint
    c_dc = base.update_with(requant={"dir_comp": "gate", "dir_comp_robust": "mean"})
    assert _effective_config_fingerprint(c_dc) != _effective_config_fingerprint(base)
    assert _config_fingerprint(c_dc) != _config_fingerprint(base)


def test_end_to_end_bit_exact_baseline_and_all_new_modes_cpu():
    torch.manual_seed(7)
    batches = [torch.randint(0, 64, (2, 16)) for _ in range(2)]
    val_batches = [torch.randint(0, 64, (2, 16))]

    base_model = _make_tiny_model(seed=11, dtype=torch.bfloat16, n_layers=3)

    # 1. Bit-exact parity: disabling all new options matches standard H-only / paired bit for bit
    cfg_h1 = QuantConfig(
        bits=3, group_size=16, sym=True, algorithm="rtn", use_requant=True, rotation=NO_ROTATION,
        requant=ReQuantHParams(
            strategy=ReQuantStrategy.parallel_greedy, mismatch="none",
            num_sweeps=2, num_candidates=2, min_gain_eps=0.2,
        ),
    )
    m_h1 = copy.deepcopy(base_model)
    m_h2 = copy.deepcopy(base_model)
    q_h1 = run_rtn(m_h1, cfg_h1, batches, device="cpu", seqlen=16)
    q_h2 = run_rtn(
        m_h2,
        cfg_h1.update_with(requant={"dir_comp": "none", "cross_layer_val": "none", "token_weight": "none"}),
        batches, device="cpu", seqlen=16,
    )
    for (n1, p1), (n2, p2) in zip(m_h1.named_parameters(), m_h2.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)

    # 2. A4: RMSNorm-aware residual objective (both variants)
    for tw in (ReQuantTokenWeight.norm_residual, ReQuantTokenWeight.norm_residual_sym):
        m_a4 = copy.deepcopy(base_model)
        cfg_a4 = cfg_h1.update_with(requant={"mismatch": "paired", "token_weight": tw})
        run_rtn(m_a4, cfg_a4, batches, device="cpu", seqlen=16)
        for p in m_a4.parameters():
            assert torch.isfinite(p).all()

    # 3. A5 (dir_comp=gate), A6 (+robust), A7 (gate_up) — verify scales/zeros unchanged from H-only!
    for dc, rob in [("gate", "none"), ("gate", "mean"), ("gate", "rms"), ("gate", "median_pos"), ("gate", "mismatch"), ("gate_up", "mean")]:
        m_dc = copy.deepcopy(base_model)
        cfg_dc = cfg_h1.update_with(requant={
            "mismatch": "none", "dir_comp": dc, "dir_comp_robust": rob,
            "dir_comp_top_features": 6, "dir_comp_chunk_features": 2, "dir_comp_rounds": 1,
        })
        q_dc = run_rtn(m_dc, cfg_dc, batches, device="cpu", seqlen=16)
        for k in q_h1:
            assert torch.equal(q_dc[k].scale, q_h1[k].scale)
            assert torch.equal(q_dc[k].zero, q_h1[k].zero)
        # Non-MLP projections must stay bit-identical to H-only on block 0
        for p_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            assert torch.equal(
                getattr(m_dc.model.layers[0].self_attn, p_name).weight,
                getattr(m_h1.model.layers[0].self_attn, p_name).weight,
            )

    # 4. A8 (cross_layer_val=dir_comp) and A9 (cross_layer_val=existing)
    m_a8 = copy.deepcopy(base_model)
    cfg_a8 = cfg_h1.update_with(requant={
        "mismatch": "none", "dir_comp": "gate_up", "dir_comp_robust": "mean",
        "dir_comp_top_features": 6, "dir_comp_chunk_features": 2,
        "cross_layer_val": ReQuantCrossLayerVal.dir_comp,
    })
    run_rtn(m_a8, cfg_a8, batches, device="cpu", seqlen=16, cross_layer_val_batches=val_batches)
    for p in m_a8.parameters():
        assert torch.isfinite(p).all()

    m_a9 = copy.deepcopy(base_model)
    cfg_a9 = cfg_h1.update_with(requant={
        "mismatch": "paired",
        "cross_layer_val": ReQuantCrossLayerVal.existing,
    })
    run_rtn(m_a9, cfg_a9, batches, device="cpu", seqlen=16, cross_layer_val_batches=val_batches)
    for p in m_a9.parameters():
        assert torch.isfinite(p).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_end_to_end_new_modes_cuda_deterministic():
    """Deterministic CUDA regression test verifying A1 baseline parity, A4, A5/A6/A7, A8, A9 on GPU."""
    torch.manual_seed(23)
    torch.cuda.manual_seed_all(23)
    batches = [torch.randint(0, 64, (2, 16)) for _ in range(2)]
    val_batches = [torch.randint(0, 64, (2, 16))]
    base_model = _make_tiny_model(seed=29, dtype=torch.bfloat16, n_layers=3)

    cfg_h1 = QuantConfig(
        bits=3, group_size=16, sym=True, algorithm="rtn", use_requant=True, rotation=NO_ROTATION,
        requant=ReQuantHParams(
            strategy=ReQuantStrategy.parallel_greedy, mismatch="none",
            num_sweeps=2, num_candidates=2, min_gain_eps=0.2,
        ),
    )
    m_h1 = copy.deepcopy(base_model)
    m_h2 = copy.deepcopy(base_model)
    q_h1 = run_rtn(m_h1, cfg_h1, batches, device="cuda:0", seqlen=16)
    q_h2 = run_rtn(
        m_h2,
        cfg_h1.update_with(requant={"dir_comp": "none", "cross_layer_val": "none", "token_weight": "none"}),
        batches, device="cuda:0", seqlen=16,
    )
    for (n1, p1), (n2, p2) in zip(m_h1.named_parameters(), m_h2.named_parameters()):
        assert n1 == n2 and torch.equal(p1.cpu(), p2.cpu())

    for label, rq_ov, vb in [
        ("A4", {"mismatch": "paired", "token_weight": ReQuantTokenWeight.norm_residual}, None),
        ("A4_sym", {"mismatch": "paired", "token_weight": ReQuantTokenWeight.norm_residual_sym}, None),
        ("A5", {"mismatch": "none", "dir_comp": "gate", "dir_comp_robust": "none", "dir_comp_top_features": 6, "dir_comp_chunk_features": 2}, None),
        ("A6", {"mismatch": "none", "dir_comp": "gate", "dir_comp_robust": "mean", "dir_comp_top_features": 6, "dir_comp_chunk_features": 2}, None),
        ("A7", {"mismatch": "none", "dir_comp": "gate_up", "dir_comp_robust": "mean", "dir_comp_top_features": 6, "dir_comp_chunk_features": 2}, None),
        ("A8", {"mismatch": "none", "dir_comp": "gate_up", "dir_comp_robust": "mean", "dir_comp_top_features": 6, "dir_comp_chunk_features": 2, "cross_layer_val": "dir_comp"}, val_batches),
        ("A9", {"mismatch": "paired", "cross_layer_val": "existing"}, val_batches),
    ]:
        m = copy.deepcopy(base_model)
        q = run_rtn(m, cfg_h1.update_with(requant=rq_ov), batches, device="cuda:0", seqlen=16, cross_layer_val_batches=vb)
        for p in m.parameters():
            assert torch.isfinite(p).all(), f"{label} produced non-finite weight"
        if label in ("A5", "A6", "A7", "A8"):
            for k in q_h1:
                assert torch.equal(q[k].scale.cpu(), q_h1[k].scale.cpu())
                assert torch.equal(q[k].zero.cpu(), q_h1[k].zero.cpu())
