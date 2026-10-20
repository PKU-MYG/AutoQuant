"""Experiment 5: real LLM linear-layer block — Exp1/3/4 on cached activations."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch

from .exp1_equality import _run_case
from .exp3_ranking import RankingResult, _precision_improving, _sample_candidates
from .exp4_trajectory import run_algorithm
from .llm_block import DEFAULT_MODEL_PATH, load_llama_weight_block
from .math_pq import (
    A_from_Q,
    gauss_newton_blocks,
    hessian_trace_ratio,
    kendall_tau,
    local_model,
    optimal_P,
    phi_Q,
    profiled_Hqq,
    quantize_symmetric_matrix,
    spearman,
)


def _ranking_on_block(
    X: torch.Tensor,
    Y: torch.Tensor,
    Q: torch.Tensor,
    S: float,
    bits: int,
    n_single: int = 1500,
    n_double: int = 1500,
    n_group: int = 400,
    k: int = 50,
    seed: int = 0,
) -> dict:
    A = A_from_Q(Q, S)
    P = optimal_P(X, Y, A)
    blocks = gauss_newton_blocks(X, Y, P, Q, S)
    H_til = profiled_Hqq(blocks)
    g = blocks.g_q
    R_H = hessian_trace_ratio(blocks.H_qq, H_til)
    phi0 = float(phi_Q(X, Y, Q, S))
    cands = _sample_candidates(
        Q, bits=bits, n_single=n_single, n_double=n_double, n_group=n_group, seed=seed
    )
    raw_s, prof_s, exact_s = [], [], []
    for Qc in cands:
        dQ = (Qc - Q).reshape(-1)
        raw_s.append(float(local_model(g, blocks.H_qq, dQ)))
        prof_s.append(float(local_model(g, H_til, dQ)))
        exact_s.append(float(phi_Q(X, Y, Qc, S) - phi0))
    raw_t = torch.tensor(raw_s, dtype=torch.float64)
    prof_t = torch.tensor(prof_s, dtype=torch.float64)
    exact_t = torch.tensor(exact_s, dtype=torch.float64)
    fr = int(((raw_t > 0) & (exact_t < 0)).sum())
    n_imp = int((exact_t < 0).sum())
    best = float(exact_t.min())
    regret_raw = float(exact_t[int(torch.argmin(raw_t))] - best)
    regret_prof = float(exact_t[int(torch.argmin(prof_t))] - best)
    sp_raw, sp_prof = spearman(raw_t, exact_t), spearman(prof_t, exact_t)
    result = RankingResult(
        n_candidates=len(cands),
        spearman_raw=sp_raw,
        spearman_prof=sp_prof,
        kendall_raw=kendall_tau(raw_t, exact_t),
        kendall_prof=kendall_tau(prof_t, exact_t),
        precision_at_k_raw=_precision_improving(raw_t, exact_t, k),
        precision_at_k_prof=_precision_improving(prof_t, exact_t, k),
        regret_raw=regret_raw,
        regret_prof=regret_prof,
        false_reject_count=fr,
        false_reject_rate=fr / max(n_imp, 1),
        mean_raw_minus_prof=float((raw_t - prof_t).mean()),
        R_H=R_H,
        passed=(sp_prof >= sp_raw - 1e-9) and (R_H > 0.05),
        note="real LLM block",
    )
    return {
        **asdict(result),
        "n_improving": n_imp,
        "phi0": phi0,
        "raw_scores": raw_s,
        "prof_scores": prof_s,
        "exact_scores": exact_s,
        "evals_Hqq": torch.linalg.eigvalsh(blocks.H_qq).tolist(),
        "evals_Htil": torch.linalg.eigvalsh(H_til).tolist(),
        "evals_comp": torch.linalg.eigvalsh(blocks.H_qq - H_til).tolist(),
    }


def run_experiment5(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    device: str = "cuda",
    bits: int = 2,
    d_block: int = 64,
    m_rows: int = 256,
    n_tokens: int = 1024,
    layer_idx: int = 0,
    module: str = "mlp.down_proj",
    n_traj_steps: int = 40,
) -> dict:
    block = load_llama_weight_block(
        model_path=model_path,
        layer_idx=layer_idx,
        module=module,
        d_block=d_block,
        m_rows=m_rows,
        n_tokens=n_tokens,
        device=device,
    )
    from .exp1_equality import _ensure_full_column_rank_Q

    X, W = block.X, block.W
    Y = X @ W.T
    Q, S = quantize_symmetric_matrix(W, bits=bits)
    Q = _ensure_full_column_rank_Q(Q, X.shape[1], bits, seed=0)

    # Exp1 on real block (pinv for numerical safety on RTN codes)
    eq = _run_case("llm_block_full_rank", X, Y, Q, S, pinv=True, eps_tol=1e-8)

    # Spectrum / R_H
    A = A_from_Q(Q, S)
    P = optimal_P(X, Y, A)
    blocks = gauss_newton_blocks(X, Y, P, Q, S)
    H_til = profiled_Hqq(blocks)
    R_H = hessian_trace_ratio(blocks.H_qq, H_til)

    ranking = _ranking_on_block(X, Y, Q, S, bits=bits, seed=0)

    # Smaller traj on real data (neighbors=2*m*d can be large: 2*256*64=32768)
    # Use a further reduced sub-block for trajectory
    d_t, m_t = min(16, d_block), min(32, m_rows)
    X_t, W_t = X[:, :d_t], W[:m_t, :d_t]
    Y_t = X_t @ W_t.T
    Q_t, S_t = quantize_symmetric_matrix(W_t, bits=bits)
    trajs = []
    for name, mode in [
        ("fixed_P", "fixed_P"),
        ("alt_Hqq", "alt_Hqq"),
        ("profiled", "profiled"),
        ("oracle", "oracle"),
    ]:
        trajs.append(run_algorithm(name, X_t, Y_t, Q_t, S_t, bits, n_traj_steps, mode))

    go = (R_H > 0.05) and (ranking["spearman_prof"] >= ranking["spearman_raw"] - 1e-9) and eq.passed

    return {
        "block_meta": {
            "name": block.name,
            "X_shape": list(X.shape),
            "W_shape": list(W.shape),
            "S": S,
            "model_path": str(model_path),
        },
        "exp1": asdict(eq),
        "R_H": R_H,
        "ranking": {k: v for k, v in ranking.items() if k not in ("raw_scores", "prof_scores", "exact_scores")},
        "ranking_scores": {
            "raw": ranking["raw_scores"],
            "prof": ranking["prof_scores"],
            "exact": ranking["exact_scores"],
        },
        "spectrum": {
            "H_qq": ranking["evals_Hqq"],
            "H_til": ranking["evals_Htil"],
            "H_comp": ranking["evals_comp"],
        },
        "trajectories": trajs,
        "passed": go,
        "go_nogo": {
            "R_H": R_H,
            "spearman_gap": ranking["spearman_prof"] - ranking["spearman_raw"],
            "precision_gap": (ranking["precision_at_k_prof"] or 0)
            - (ranking["precision_at_k_raw"] or 0),
            "false_reject_rate": ranking["false_reject_rate"],
            "eps_eq": eq.eps_eq,
        },
    }
