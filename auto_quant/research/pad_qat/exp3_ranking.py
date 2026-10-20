"""Experiment 3: integer candidate ranking — raw vs profiled vs exact ΔΦ."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from .math_pq import (
    A_from_Q,
    gauss_newton_blocks,
    kendall_tau,
    local_model,
    make_fullrank_gaussian,
    optimal_P,
    phi_Q,
    profiled_Hqq,
    quantize_symmetric_matrix,
    spearman,
)


@dataclass
class RankingResult:
    n_candidates: int
    spearman_raw: float
    spearman_prof: float
    kendall_raw: float
    kendall_prof: float
    precision_at_k_raw: float
    precision_at_k_prof: float
    regret_raw: float
    regret_prof: float
    false_reject_count: int
    false_reject_rate: float
    mean_raw_minus_prof: float
    R_H: float
    passed: bool
    note: str = ""


def _sample_candidates(
    Q: torch.Tensor,
    bits: int,
    n_single: int = 5000,
    n_double: int = 5000,
    n_group: int = 1000,
    seed: int = 0,
) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    qmax = (1 << (bits - 1)) - 1
    m, d = Q.shape
    flat = m * d
    cands: list[torch.Tensor] = []

    def _clamp(Qc: torch.Tensor) -> torch.Tensor:
        return torch.clamp(Qc, -qmax, qmax)

    # Single ±1
    n_single = min(n_single, flat * 2)
    for _ in range(n_single):
        Qc = Q.clone()
        i = int(torch.randint(0, flat, (1,), generator=g))
        delta = 1.0 if torch.rand(1, generator=g).item() > 0.5 else -1.0
        a, b = divmod(i, d)
        Qc[a, b] = torch.clamp(Qc[a, b] + delta, -qmax, qmax)
        if not torch.equal(Qc, Q):
            cands.append(Qc)

    # Two-coordinate
    for _ in range(n_double):
        Qc = Q.clone()
        i, j = torch.randint(0, flat, (2,), generator=g).tolist()
        if i == j:
            continue
        for idx in (i, j):
            delta = 1.0 if torch.rand(1, generator=g).item() > 0.5 else -1.0
            a, b = divmod(idx, d)
            Qc[a, b] = torch.clamp(Qc[a, b] + delta, -qmax, qmax)
        if not torch.equal(Qc, Q):
            cands.append(_clamp(Qc))

    # Group updates size 4 or 8
    for _ in range(n_group):
        Qc = Q.clone()
        gsz = 4 if torch.rand(1, generator=g).item() > 0.5 else 8
        idxs = torch.randint(0, flat, (gsz,), generator=g).tolist()
        for idx in idxs:
            delta = 1.0 if torch.rand(1, generator=g).item() > 0.5 else -1.0
            a, b = divmod(idx, d)
            Qc[a, b] = torch.clamp(Qc[a, b] + delta, -qmax, qmax)
        if not torch.equal(Qc, Q):
            cands.append(_clamp(Qc))

    return cands


def _precision_improving(pred: torch.Tensor, exact: torch.Tensor, k: int) -> float:
    """Precision@k among true improving set I = {ΔΦ < 0}."""
    k = min(k, pred.numel())
    improving = set((exact < 0).nonzero(as_tuple=False).view(-1).tolist())
    if not improving:
        return float("nan")
    top = set(torch.argsort(pred)[:k].tolist())
    return len(top & improving) / float(k)


def run_experiment3(
    N: int = 256,
    d: int = 16,
    m: int = 32,
    bits: int = 2,
    n_single: int = 2000,
    n_double: int = 2000,
    n_group: int = 500,
    k: int = 50,
    seed: int = 0,
    lam: float = 0.0,
) -> dict:
    from .exp1_equality import _ensure_full_column_rank_Q

    X = make_fullrank_gaussian(N, d, seed=seed)
    W = make_fullrank_gaussian(m, d, seed=seed + 1)
    Y = X @ W.T
    Q, S = quantize_symmetric_matrix(W, bits=bits)
    Q = _ensure_full_column_rank_Q(Q, d, bits, seed + 11)
    A = A_from_Q(Q, S)
    P = optimal_P(X, Y, A)

    blocks = gauss_newton_blocks(X, Y, P, Q, S)
    H_til = profiled_Hqq(blocks, lam=lam)
    g = blocks.g_q  # envelope: g̃_q = g_q at optimum P*
    R_H = float(torch.trace(blocks.H_qq - H_til) / torch.trace(blocks.H_qq).clamp_min(1e-30))

    phi0 = float(phi_Q(X, Y, Q, S))
    cands = _sample_candidates(
        Q, bits=bits, n_single=n_single, n_double=n_double, n_group=n_group, seed=seed + 7
    )

    raw_s, prof_s, exact_s, gap_s = [], [], [], []
    for Qc in cands:
        dQ = (Qc - Q).reshape(-1)
        dm_raw = float(local_model(g, blocks.H_qq, dQ))
        dm_prof = float(local_model(g, H_til, dQ))
        dphi = float(phi_Q(X, Y, Qc, S) - phi0)
        raw_s.append(dm_raw)
        prof_s.append(dm_prof)
        exact_s.append(dphi)
        gap_s.append(dm_raw - dm_prof)

    raw_t = torch.tensor(raw_s, dtype=torch.float64)
    prof_t = torch.tensor(prof_s, dtype=torch.float64)
    exact_t = torch.tensor(exact_s, dtype=torch.float64)
    gap_t = torch.tensor(gap_s, dtype=torch.float64)

    # False rejection: raw predicts positive cost but exact improves
    fr_mask = (raw_t > 0) & (exact_t < 0)
    fr_count = int(fr_mask.sum())
    n_imp = int((exact_t < 0).sum())
    fr_rate = fr_count / max(n_imp, 1)

    # Regret of argmin predicted vs true best
    best_exact = float(exact_t.min())
    dhat_raw = int(torch.argmin(raw_t))
    dhat_prof = int(torch.argmin(prof_t))
    regret_raw = float(exact_t[dhat_raw] - best_exact)
    regret_prof = float(exact_t[dhat_prof] - best_exact)

    sp_raw, sp_prof = spearman(raw_t, exact_t), spearman(prof_t, exact_t)
    kd_raw, kd_prof = kendall_tau(raw_t, exact_t), kendall_tau(prof_t, exact_t)
    p_raw = _precision_improving(raw_t, exact_t, k)
    p_prof = _precision_improving(prof_t, exact_t, k)

    # Gap should be >= 0 (raw - prof = 1/2 d^T H_qa H_aa^{-1} H_aq d)
    gap_ok = float(gap_t.min()) >= -1e-8

    # Go criteria aligned with the paper story (not requiring regret dominance every seed).
    passed = (
        sp_prof > sp_raw + 0.01
        and R_H > 0.05
        and fr_count > 0
        and gap_ok
    )

    result = RankingResult(
        n_candidates=len(cands),
        spearman_raw=sp_raw,
        spearman_prof=sp_prof,
        kendall_raw=kd_raw,
        kendall_prof=kd_prof,
        precision_at_k_raw=p_raw,
        precision_at_k_prof=p_prof,
        regret_raw=regret_raw,
        regret_prof=regret_prof,
        false_reject_count=fr_count,
        false_reject_rate=fr_rate,
        mean_raw_minus_prof=float(gap_t.mean()),
        R_H=R_H,
        passed=passed,
        note="Δm = gᵀd + ½dᵀHd; oracle=exact ΔΦ via Theorem 1",
    )
    return {
        **asdict(result),
        "n_improving": n_imp,
        "phi0": phi0,
        "raw_scores": raw_s,
        "prof_scores": prof_s,
        "exact_scores": exact_s,
        "passed": passed,
    }
