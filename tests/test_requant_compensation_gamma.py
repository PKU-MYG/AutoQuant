from __future__ import annotations

import copy
import os
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from auto_quant.algorithms.transforms.rotation import RotationConfig
from auto_quant.calibration.driver import _config_fingerprint, run_rtn
from auto_quant import GPTQConfig
from auto_quant.config import (
    QuantConfig,
    REQUANT_COMPENSATION,
    ReQuantHParams,
    resolve_requant_policy,
)
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.kernels.hessian import accumulate_hessian_, accumulate_target_
from auto_quant.kernels.requant import (
    ReQuantConfig,
    requant_from_config,
    requant_from_config_batched,
    requant_objective,
)


def _tiny_qwen3_and_batches():
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
    )
    model = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    batches = [torch.randint(0, 128, (1, 16)) for _ in range(4)]
    return model, batches


def _run_rtn(base_model, batches, *, mismatch="paired", token_weight="none",
             reference_scope="default", compensation=0.5, extra_env=None):
    model = copy.deepcopy(base_model)
    rq = ReQuantHParams(
        num_sweeps=2,
        num_candidates=2,
        lambda_anchor=0.0,
        min_gain_eps=0.2,
        strategy="parallel_greedy",
        threshold="exact",
        mismatch=mismatch,
        token_weight=token_weight,
        reference_scope=reference_scope,
        compensation=compensation,
    )
    qcfg = QuantConfig(
        algorithm="rtn",
        bits=3,
        group_size=16,
        sym=True,
        clip_scale_search=False,
        use_requant=True,
        requant=rq,
        rotation=RotationConfig(enabled=False),
    )
    old_env = {}
    extra_env = extra_env or {}
    for k, v in extra_env.items():
        old_env[k] = os.environ.get(k)
        os.environ[k] = v
    try:
        run_rtn(model, qcfg, batches, device="cpu", seqlen=16)
    finally:
        for k, prev in old_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def test_weighted_gamma_objective_exactness_and_batch_parity():
    torch.manual_seed(7)
    n_tok, d_in, d_out = 48, 32, 24
    W = torch.randn(d_out, d_in) * 0.25
    scale = (W.abs().amax(dim=1, keepdim=True) / 3.0).clamp_min(1e-4).expand_as(W)
    zero = torch.zeros_like(W)
    W_int = torch.clamp(torch.round(W / scale), -4, 3).to(torch.int32)
    Q0 = (W_int.float() * scale).to(torch.bfloat16).float()

    X_q = torch.randn(n_tok, d_in)
    M = torch.randn(n_tok, d_out) * 0.5
    T = X_q @ W.t() + M
    omega = torch.rand(n_tok) * 2.0 + 0.1

    H = torch.zeros(d_in, d_in)
    cross = torch.zeros(d_out, d_in)
    energy = torch.zeros(d_out)
    accumulate_target_(H, cross, energy, 0, X_q, T, W, token_weight=omega)

    for gamma in (0.0, 0.125, 0.25, 0.5, 1.0):
        direct = (
            (2.0 / n_tok)
            * (
                omega.double().unsqueeze(1)
                * ((X_q.double() @ (W.double() - Q0.double()).t() + gamma * M.double()) ** 2)
            ).sum(dim=0)
        )
        got = requant_objective(W, Q0, H, cross=cross, row_energy=energy, compensation=gamma)
        assert torch.allclose(got, direct, rtol=1e-5, atol=1e-5), f"gamma={gamma}: max diff={(got-direct).abs().max()}"

        for strat in ("parallel_greedy", "cyclic"):
            cfg = ReQuantConfig(
                num_sweeps=2,
                num_candidates=2,
                min_gain_eps=0.0,
                strategy=strat,
                threshold="exact",
                compensation=gamma,
            )
            Q_out, _, n_upd = requant_from_config(
                W, Q0.clone(), W_int.clone(), scale, zero, H, None, -4, 3, cfg,
                weight_dtype=torch.bfloat16, row_energy=energy, cross=cross,
            )
            loss_before = requant_objective(W, Q0, H, cross=cross, row_energy=energy, compensation=gamma)
            loss_after = requant_objective(W, Q_out, H, cross=cross, row_energy=energy, compensation=gamma)
            assert (loss_after <= loss_before + 1e-6).all()
            if gamma == 0.0:
                Q_honly, _, n_honly = requant_from_config(
                    W, Q0.clone(), W_int.clone(), scale, zero, H, None, -4, 3,
                    ReQuantConfig(num_sweeps=2, num_candidates=2, min_gain_eps=0.0, strategy=strat, threshold="exact"),
                    weight_dtype=torch.bfloat16,
                )
                assert torch.equal(Q_out, Q_honly) and n_upd == n_honly

    # Verify batched vs serial parity with dXXT for gamma in {0.0, 0.125, 0.25, 0.5}
    X_f = X_q + 0.15 * torch.randn_like(X_q)
    H2 = torch.zeros(d_in, d_in)
    dXXT = torch.zeros(d_in, d_in)
    re_acc = torch.zeros(d_out)
    accumulate_hessian_(H2, 0, X_q, dXXT=dXXT, fp_inp=X_f.t(), row_energy=[(re_acc, W)], token_weight=omega)
    for gamma in (0.0, 0.125, 0.25, 0.5):
        for strat in ("parallel_greedy", "cyclic"):
            cfg = ReQuantConfig(
                num_sweeps=2, num_candidates=2, min_gain_eps=0.2,
                strategy=strat, threshold="exact", compensation=gamma,
            )
            Qs, Wis, ns = requant_from_config(
                W, Q0.clone(), W_int.clone(), scale, zero, H2, dXXT, -4, 3, cfg,
                weight_dtype=torch.bfloat16, row_energy=re_acc,
            )
            Qb, Wib, nb = requant_from_config_batched(
                W.unsqueeze(0), Q0.clone().unsqueeze(0), W_int.clone().unsqueeze(0),
                scale.unsqueeze(0), zero.unsqueeze(0), H2.unsqueeze(0), dXXT.unsqueeze(0),
                -4, 3, cfg, row_energy=re_acc.unsqueeze(0), weight_dtype=torch.bfloat16,
            )
            assert torch.equal(Qs, Qb[0]) and torch.equal(Wis, Wib[0]) and ns == int(nb[0])


def test_tiny_qwen3_bit_exact_reproduction_and_reader_writer_scope():
    base, batches = _tiny_qwen3_and_batches()

    # 1. Unweighted gamma=0 reproduces A1 (mismatch=none) bit-for-bit
    sd_a1 = _run_rtn(base, batches, mismatch="none", token_weight="none", compensation=0.5)
    sd_b0_g0 = _run_rtn(base, batches, mismatch="paired", token_weight="none", compensation=0.0)
    for k in sd_a1:
        assert torch.equal(sd_a1[k], sd_b0_g0[k]), f"A1 vs unweighted gamma=0 mismatch on {k}"

    # 2. gamma=0.5 explicitly matches A2, A3, A4 default behavior bit-for-bit
    for tw in ("none", "mismatch", "norm_residual_sym"):
        sd_def = _run_rtn(base, batches, mismatch="paired", token_weight=tw, compensation=REQUANT_COMPENSATION)
        sd_exp = _run_rtn(base, batches, mismatch="paired", token_weight=tw, compensation=0.5)
        for k in sd_def:
            assert torch.equal(sd_def[k], sd_exp[k]), f"gamma=0.5 mismatch for token_weight={tw} on {k}"

    # 3. Weighted gamma=0 (B1 mismatch & B5 norm_residual_sym) matches AQ_EXP_DROP_MISMATCH=1 bit-for-bit
    for tw in ("mismatch", "norm_residual_sym"):
        sd_g0 = _run_rtn(base, batches, mismatch="paired", token_weight=tw, compensation=0.0)
        sd_drop = _run_rtn(
            base, batches, mismatch="paired", token_weight=tw, compensation=0.5,
            extra_env={"AQ_EXP_DROP_MISMATCH": "1"},
        )
        for k in sd_g0:
            assert torch.equal(sd_g0[k], sd_drop[k]), f"gamma=0 vs AQ_EXP_DROP_MISMATCH=1 mismatch for {tw} on {k}"
        # Layer 0 attn readers have identical inputs to A1 -> bit-exact match
        for rname in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
            k0 = f"model.layers.0.{rname}.weight"
            assert torch.equal(sd_g0[k0], sd_a1[k0]), f"layer 0 attn reader {k0} should match A1"

    # 4. Experiment B (reference_scope=writers) keeps q/k/v/gate/up strictly H-only on layer 0
    for tw in ("mismatch", "norm_residual_sym"):
        sd_c = _run_rtn(
            base, batches, mismatch="paired", token_weight=tw,
            reference_scope="writers", compensation=0.25,
        )
        for rname in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
            k0 = f"model.layers.0.{rname}.weight"
            assert torch.equal(sd_c[k0], sd_a1[k0]), f"C({tw}) layer 0 reader {k0} was not strictly H-only!"


def test_compensation_fingerprint_and_validation():
    legacy_cfg = GPTQConfig(
        use_requant=True, requant=ReQuantHParams(mismatch="none", threshold="surrogate"),
        rotation=RotationConfig(enabled=False),
    )
    assert _config_fingerprint(legacy_cfg) == "9862ec1ffbd07d3aad7c87582172677a9b05e09033ef6b6e4e38975d4a70fd9b"

    def paired(g):
        return QuantConfig(algorithm="rtn", use_requant=True, requant=ReQuantHParams(mismatch="paired", compensation=g))

    f0 = _config_fingerprint(paired(0.0))
    f125 = _config_fingerprint(paired(0.125))
    f25 = _config_fingerprint(paired(0.25))
    f5 = _config_fingerprint(paired(0.5))
    assert len({f0, f125, f25, f5}) == 4

    assert resolve_requant_policy(paired(0.25)).experimental()["compensation"] == 0.25
    assert "compensation" not in resolve_requant_policy(paired(0.5)).experimental()

    for bad in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(AutoQuantConfigurationError):
            resolve_requant_policy(paired(bad))
