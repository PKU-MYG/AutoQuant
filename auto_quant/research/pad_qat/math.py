"""Core PAD-QAT math for affine-profiled discrete codes.

Loss (single output channel / row):
    L(s, b, q) = ||s * X @ q + b * 1 - y||^2

Profiled objective:
    Φ(q) = min_{s,b} L(s, b, q)

Affine-irreducible (Schur) Hessian on codes:
    H̃_qq = H_qq - H_qa H_aa^{-1} H_aq
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class AffinePoint:
    s: torch.Tensor  # scalar
    b: torch.Tensor  # scalar
    q: torch.Tensor  # (d,)


@dataclass
class HessianBlocks:
    H_qq: torch.Tensor  # (d, d)
    H_aa: torch.Tensor  # (2, 2) for [s, b]
    H_qa: torch.Tensor  # (d, 2)
    H_aq: torch.Tensor  # (2, d)


def _as_f64(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tuple(t.to(dtype=torch.float64) for t in tensors)


def residual_loss(X: torch.Tensor, y: torch.Tensor, s: torch.Tensor, b: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """L(s,b,q) = ||s Xq + b - y||^2."""
    X, y, s, b, q = _as_f64(X, y, s, b, q)
    pred = s * (X @ q) + b
    r = pred - y
    return torch.dot(r, r)


def optimal_affine(X: torch.Tensor, y: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form least-squares (s*, b*) for fixed q."""
    X, y, q = _as_f64(X, y, q)
    z = X @ q  # (N,)
    ones = torch.ones_like(z)
    A = torch.stack([z, ones], dim=1)  # (N, 2)
    # Solve A^T A θ = A^T y with a tiny ridge for rank-deficient z≈const.
    ata = A.T @ A
    ata = ata + 1e-12 * torch.eye(2, dtype=ata.dtype, device=ata.device)
    theta = torch.linalg.solve(ata, A.T @ y)
    return theta[0], theta[1]


def affine_profile_phi(X: torch.Tensor, y: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Φ(q) = min_{s,b} L(s,b,q)."""
    s, b = optimal_affine(X, y, q)
    return residual_loss(X, y, s, b, q)


def grad_q_at_affine(
    X: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    b: torch.Tensor,
    q: torch.Tensor,
) -> torch.Tensor:
    """∇_q L(s,b,q) = 2 s X^T r. At a*(q) this equals ∇Φ by the envelope theorem."""
    X, y, s, b, q = _as_f64(X, y, s, b, q)
    z = X @ q
    r = s * z + b - y
    return 2.0 * s * (X.T @ r)


def analytic_hessians(X: torch.Tensor, y: torch.Tensor, s: torch.Tensor, b: torch.Tensor, q: torch.Tensor) -> HessianBlocks:
    """Exact second derivatives of L at (s,b,q)."""
    X, y, s, b, q = _as_f64(X, y, s, b, q)
    z = X @ q
    r = s * z + b - y
    xtx = X.T @ X  # (d, d)

    # H_qq = 2 s^2 X^T X  (r has no second deriv w.r.t. q)
    H_qq = (2.0 * (s * s)) * xtx

    # H_aa for a=[s,b]
    H_ss = 2.0 * torch.dot(z, z)
    H_bb = 2.0 * torch.tensor(float(z.numel()), dtype=z.dtype, device=z.device)
    H_sb = 2.0 * torch.sum(z)
    H_aa = torch.stack(
        [
            torch.stack([H_ss, H_sb]),
            torch.stack([H_sb, H_bb]),
        ]
    )

    # H_qa columns: ∂²L / ∂q ∂s , ∂²L / ∂q ∂b
    # H_sq = 2 s X^T z + 2 X^T r
    # H_bq = 2 s X^T 1
    ones = torch.ones_like(z)
    H_qs = 2.0 * s * (X.T @ z) + 2.0 * (X.T @ r)
    H_qb = 2.0 * s * (X.T @ ones)
    H_qa = torch.stack([H_qs, H_qb], dim=1)  # (d, 2)
    H_aq = H_qa.T
    return HessianBlocks(H_qq=H_qq, H_aa=H_aa, H_qa=H_qa, H_aq=H_aq)


def profiled_hessian_qq(blocks: HessianBlocks, ridge: float = 1e-12) -> torch.Tensor:
    """Schur complement H̃_qq = H_qq - H_qa H_aa^{-1} H_aq."""
    H_aa = blocks.H_aa + ridge * torch.eye(2, dtype=blocks.H_aa.dtype, device=blocks.H_aa.device)
    return blocks.H_qq - blocks.H_qa @ torch.linalg.solve(H_aa, blocks.H_aq)


def finite_diff_hessian_phi(
    X: torch.Tensor,
    y: torch.Tensor,
    q: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Central finite-difference Hessian of Φ(q) (float64)."""
    X, y, q = _as_f64(X, y, q)
    d = q.numel()
    H = torch.zeros(d, d, dtype=torch.float64, device=q.device)
    eye = torch.eye(d, dtype=torch.float64, device=q.device)
    for i in range(d):
        for j in range(i, d):
            e_i, e_j = eye[i], eye[j]
            f_pp = affine_profile_phi(X, y, q + eps * e_i + eps * e_j)
            f_pm = affine_profile_phi(X, y, q + eps * e_i - eps * e_j)
            f_mp = affine_profile_phi(X, y, q - eps * e_i + eps * e_j)
            f_mm = affine_profile_phi(X, y, q - eps * e_i - eps * e_j)
            val = (f_pp - f_pm - f_mp + f_mm) / (4.0 * eps * eps)
            H[i, j] = val
            H[j, i] = val
    return H


def relative_frobenius(a: torch.Tensor, b: torch.Tensor) -> float:
    num = torch.linalg.norm(a - b, ord="fro")
    den = torch.linalg.norm(a, ord="fro").clamp_min(1e-30)
    return float(num / den)


def hessian_trace_ratio(H_qq: torch.Tensor, H_til: torch.Tensor) -> float:
    """R_H = tr(H_qq - H̃_qq) / tr(H_qq). Returns nan if tr(H_qq) is degenerate."""
    tr_h = torch.trace(H_qq)
    if abs(float(tr_h)) < 1e-18:
        return float("nan")
    return float(torch.trace(H_qq - H_til) / tr_h)


def spearman_rank(x: torch.Tensor, y: torch.Tensor) -> float:
    """Spearman correlation via rank transform + Pearson."""
    x, y = _as_f64(x, y)

    def _rank(v: torch.Tensor) -> torch.Tensor:
        order = torch.argsort(v)
        ranks = torch.empty_like(v)
        ranks[order] = torch.arange(v.numel(), dtype=v.dtype, device=v.device)
        # average ties
        vals, inv, counts = torch.unique(v, return_inverse=True, return_counts=True)
        for k, c in enumerate(counts.tolist()):
            if c > 1:
                idx = (inv == k).nonzero(as_tuple=False).view(-1)
                ranks[idx] = ranks[idx].mean()
        return ranks

    rx, ry = _rank(x), _rank(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = torch.sqrt((rx * rx).sum() * (ry * ry).sum()).clamp_min(1e-30)
    return float((rx * ry).sum() / denom)


def kendall_tau(x: torch.Tensor, y: torch.Tensor) -> float:
    """O(n^2) Kendall tau-b (fine for small candidate sets)."""
    x, y = _as_f64(x, y)
    n = x.numel()
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            prod = dx * dy
            if prod > 0:
                conc += 1
            elif prod < 0:
                disc += 1
    denom = conc + disc
    if denom == 0:
        return 0.0
    return (conc - disc) / denom


def precision_at_k(pred_scores: torch.Tensor, true_scores: torch.Tensor, k: int) -> float:
    """Fraction of top-k by pred that are in top-k by true (lower score = better move)."""
    k = min(k, pred_scores.numel())
    pred_top = set(torch.argsort(pred_scores)[:k].tolist())
    true_top = set(torch.argsort(true_scores)[:k].tolist())
    return len(pred_top & true_top) / float(k)


def false_rejection_rate(
    pred_scores: torch.Tensor,
    true_scores: torch.Tensor,
    true_topk: int,
    pred_keep: int,
) -> float:
    """Share of true top moves rejected when keeping only pred_keep by predicted score."""
    true_top = set(torch.argsort(true_scores)[:true_topk].tolist())
    pred_kept = set(torch.argsort(pred_scores)[:pred_keep].tolist())
    rejected = true_top - pred_kept
    return len(rejected) / max(len(true_top), 1)
