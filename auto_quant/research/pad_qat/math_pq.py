"""PAD-QAT math in the paper P–Q formulation.

Loss:
    L(P, Q) = ||Y - X P (S Q)^T||_F^2
    A = S * Q   (S > 0 scalar scale)

Profiled objective:
    Φ(Q) = min_P L(P, Q)

Closed form (Theorem 1):
    P* = (X^T X)^{-1} X^T Y A (A^T A)^{-1}
    Φ(Q) = ||Y (I - Π_A)||_F^2 ,  Π_A = A(A^T A)^{-1} A^T
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def f64(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tuple(t.to(dtype=torch.float64, device=tensors[0].device) for t in tensors)


def frobenius_sq(t: torch.Tensor) -> torch.Tensor:
    return torch.sum(t * t)


def make_fullrank_gaussian(
    n: int,
    d: int,
    seed: int,
    cond_scale: float = 1.0,
) -> torch.Tensor:
    """Random matrix with exact column rank d (N>=d). cond_scale>1 worsens conditioning."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, dtype=torch.float64, generator=g)
    # QR to guarantee full column rank, then re-scale singular values
    Qm, _ = torch.linalg.qr(X, mode="reduced")
    s = torch.logspace(0.0, -cond_scale, d, dtype=torch.float64)
    R = torch.diag(s) @ (torch.randn(d, d, dtype=torch.float64, generator=g) / (d**0.5))
    return Qm @ R


def quantize_symmetric_matrix(W: torch.Tensor, bits: int) -> tuple[torch.Tensor, float]:
    """Symmetric uniform RTN on whole matrix; returns (Q integer float64, scalar S)."""
    qmax = (1 << (bits - 1)) - 1
    scale = float(W.abs().max().clamp_min(1e-12) / qmax)
    Q = torch.clamp(torch.round(W / scale), -qmax, qmax).to(torch.float64)
    return Q, scale


def A_from_Q(Q: torch.Tensor, S: float) -> torch.Tensor:
    return float(S) * Q.to(torch.float64)


def gram_inv(G: torch.Tensor, ridge: float = 0.0, pinv: bool = False) -> torch.Tensor:
    G = G.to(torch.float64)
    if pinv:
        return torch.linalg.pinv(G, hermitian=True)
    if ridge > 0:
        G = G + ridge * torch.eye(G.shape[0], dtype=G.dtype, device=G.device)
    return torch.linalg.inv(G)


def optimal_P(
    X: torch.Tensor,
    Y: torch.Tensor,
    A: torch.Tensor,
    ridge: float = 0.0,
    pinv: bool = False,
) -> torch.Tensor:
    """P* = (X^T X)^{-1} X^T Y A (A^T A)^{-1}."""
    X, Y, A = f64(X, Y, A)
    try:
        XtX_inv = gram_inv(X.T @ X, ridge=ridge, pinv=pinv)
        AtA_inv = gram_inv(A.T @ A, ridge=ridge, pinv=pinv)
    except Exception:
        XtX_inv = gram_inv(X.T @ X, ridge=ridge, pinv=True)
        AtA_inv = gram_inv(A.T @ A, ridge=ridge, pinv=True)
    return XtX_inv @ (X.T @ Y @ A) @ AtA_inv


def projector_A(A: torch.Tensor, ridge: float = 0.0, pinv: bool = False) -> torch.Tensor:
    """Π_A = A (A^T A)^{-1} A^T."""
    A = A.to(torch.float64)
    AtA_inv = gram_inv(A.T @ A, ridge=ridge, pinv=pinv)
    return A @ AtA_inv @ A.T


def loss_left(X: torch.Tensor, Y: torch.Tensor, P: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """||Y - X P A^T||_F^2."""
    X, Y, P, A = f64(X, Y, P, A)
    return frobenius_sq(Y - X @ P @ A.T)


def loss_right(Y: torch.Tensor, A: torch.Tensor, ridge: float = 0.0, pinv: bool = False) -> torch.Tensor:
    """||Y (I - Π_A)||_F^2."""
    Y, A = f64(Y, A)
    Pi = projector_A(A, ridge=ridge, pinv=pinv)
    return frobenius_sq(Y - Y @ Pi)


def phi_Q(
    X: torch.Tensor,
    Y: torch.Tensor,
    Q: torch.Tensor,
    S: float,
    ridge: float = 0.0,
    pinv: bool = True,
) -> torch.Tensor:
    """Φ(Q) = min_P L(P,Q) via closed form / projector identity.

    Defaults to ``pinv=True`` so integer candidates that make A rank-deficient
    still evaluate the attainable infimum on all real P (paper boundary note).
    """
    A = A_from_Q(Q, S)
    return loss_right(Y, A, ridge=ridge, pinv=pinv)


def matrix_stats(P: torch.Tensor) -> dict[str, float]:
    P = P.to(torch.float64)
    s = torch.linalg.svdvals(P)
    smin = float(s[-1])
    smax = float(s[0])
    det = float(torch.det(P))
    kappa = smax / max(smin, 1e-30)
    return {"sigma_min": smin, "sigma_max": smax, "kappa": kappa, "abs_det": abs(det)}


# ---------------------------------------------------------------------------
# Gauss–Newton blocks for L = ||vec(Y) - vec(X P A^T)||^2 , A = S Q
# ---------------------------------------------------------------------------


@dataclass
class GNBlocks:
    """Blocks over vec(P) (affine) and vec(Q) (discrete)."""

    H_aa: torch.Tensor  # (d^2, d^2)
    H_qq: torch.Tensor  # (m d, m d)
    H_aq: torch.Tensor  # (d^2, m d)
    g_q: torch.Tensor  # (m d,)
    J_a: torch.Tensor  # (N m, d^2)
    J_q: torch.Tensor  # (N m, m d)


def _kron_jac_P(X: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """J_P = ∂vec(XPA^T)/∂vec(P) = A ⊗ X."""
    return torch.kron(A, X)


def _jac_Q(X: torch.Tensor, P: torch.Tensor, S: float, m: int, d: int) -> torch.Tensor:
    """J_Q = ∂vec(X P (S Q)^T)/∂vec(Q).

    Ŷ = X (P S) Q^T = M_xq @ Q^T with M_xq = X @ (P*S).
    vec(M_xq Q^T) = (I_m ⊗ M_xq) vec(Q^T) = (I_m ⊗ M_xq) K_{d,m} vec(Q).
    """
    M = X @ (P * float(S))  # (N, d)
    # Build K_{d,m}: vec(Q^T) = K vec(Q), Q is (m,d)
    # For column-major/torch row-major vec is row-stack: vec(Q) stacks rows.
    # torch.reshape is row-major: vec(Q)[a*d + b] = Q[a,b]
    # vec(Q^T)[b*m + a] = Q[a,b]
    eye_m = torch.eye(m, dtype=X.dtype, device=X.device)
    J_via_QT = torch.kron(eye_m, M)  # (N m, d m) maps vec(Q^T)
    # Commutation K such that vec(Q^T) = K vec(Q), K is (d*m, m*d)
    K = torch.zeros(d * m, m * d, dtype=X.dtype, device=X.device)
    for a in range(m):
        for b in range(d):
            # Q[a,b] at index a*d+b in vec(Q); at b*m+a in vec(Q^T)
            K[b * m + a, a * d + b] = 1.0
    return J_via_QT @ K


def hessian_blocks(
    X: torch.Tensor,
    Y: torch.Tensor,
    P: torch.Tensor,
    Q: torch.Tensor,
    S: float,
) -> GNBlocks:
    """Exact Hessian blocks of L=||Y - X P (S Q)^T||_F^2 at (P,Q).

    Uses row-major ``vec`` consistent with ``tensor.reshape(-1)``.
        H_aa[u d + v, u' d + v'] = 2 (X^T X)_{u u'} (A^T A)_{v v'}
        H_qq is block-diagonal over rows of Q
        H_aq is the exact mixed Hessian (not only Gauss–Newton)
    """
    X, Y, P, Q = f64(X, Y, P, Q)
    d = X.shape[1]
    m = Q.shape[0]
    A = A_from_Q(Q, S)
    S = float(S)
    XtX = X.T @ X
    AtA = A.T @ A
    R = X @ P @ A.T - Y

    # Row-major: H_aa = 2 kron(XtX, AtA)
    H_aa = 2.0 * torch.kron(XtX, AtA)

    G = 2.0 * (S * S) * (P.T @ XtX @ P)
    H_qq = torch.zeros(m * d, m * d, dtype=X.dtype, device=X.device)
    for j in range(m):
        H_qq[j * d : (j + 1) * d, j * d : (j + 1) * d] = G

    g_rows = 2.0 * S * (P.T @ (X.T @ R))  # (d, m)
    g_q = g_rows.T.reshape(-1)

    # Exact mixed Hessian via ∂g_q/∂P (vectorized).
    # g_rows = 2 S^2 P^T XtX P Q^T - 2 S P^T X^T Y
    # Differentiate w.r.t. P with autograd on a thin wrapper (d<=64, m<=256 is OK).
    P_var = P.detach().clone().requires_grad_(True)
    XtY = X.T @ Y

    def _g_flat(P_):
        g_r = 2.0 * (S * S) * (P_.T @ XtX @ P_ @ Q.T) - 2.0 * S * (P_.T @ XtY)
        return g_r.T.reshape(-1)

    # Jacobian: (m d, d, d) -> (m d, d d)
    from torch.autograd.functional import jacobian

    J = jacobian(_g_flat, P_var.detach())
    H_qa = J.reshape(m * d, d * d)  # ∂g_q / ∂vec(P)
    H_aq = H_qa.T

    return GNBlocks(
        H_aa=H_aa,
        H_qq=H_qq,
        H_aq=H_aq,
        g_q=g_q.detach(),
        J_a=torch.empty(0),
        J_q=torch.empty(0),
    )


# Backwards-compatible alias used by experiments
gauss_newton_blocks = hessian_blocks


def profiled_Hqq(blocks: GNBlocks, lam: float = 1e-10) -> torch.Tensor:
    """H̃_qq = H_qq - H_qa (H_aa + λI)^{-1} H_aq."""
    H_aa = blocks.H_aa
    d2 = H_aa.shape[0]
    # Scale-aware ridge: λ * tr(H_aa)/d2
    tr = float(torch.trace(H_aa).abs().clamp_min(1e-30))
    ridge = max(lam, 1e-12 * tr / d2)
    H_aa_reg = H_aa + ridge * torch.eye(d2, dtype=H_aa.dtype, device=H_aa.device)
    H_qa = blocks.H_aq.T
    try:
        corr = H_qa @ torch.linalg.solve(H_aa_reg, blocks.H_aq)
    except Exception:
        corr = H_qa @ torch.linalg.lstsq(H_aa_reg, blocks.H_aq).solution
    return blocks.H_qq - corr


def local_model(g: torch.Tensor, H: torch.Tensor, dvec: torch.Tensor) -> torch.Tensor:
    return torch.dot(g, dvec) + 0.5 * dvec @ H @ dvec


def hessian_trace_ratio(H_qq: torch.Tensor, H_til: torch.Tensor) -> float:
    tr = torch.trace(H_qq)
    if abs(float(tr)) < 1e-30:
        return float("nan")
    return float(torch.trace(H_qq - H_til) / tr)


def spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.to(torch.float64)
    y = y.to(torch.float64)

    def _rank(v: torch.Tensor) -> torch.Tensor:
        order = torch.argsort(v)
        ranks = torch.empty_like(v)
        ranks[order] = torch.arange(v.numel(), dtype=v.dtype)
        vals, inv, counts = torch.unique(v, return_inverse=True, return_counts=True)
        for k, c in enumerate(counts.tolist()):
            if c > 1:
                idx = (inv == k).nonzero(as_tuple=False).view(-1)
                ranks[idx] = ranks[idx].mean()
        return ranks

    rx, ry = _rank(x), _rank(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = torch.sqrt((rx * rx).sum() * (ry * ry).sum()).clamp_min(1e-30)
    return float((rx * ry).sum() / den)


def kendall_tau(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.to(torch.float64), y.to(torch.float64)
    n = x.numel()
    # For large n use subsampled O(n log n) approx via ranking pairs on permutation
    if n > 3000:
        # Kendall-tau from ranks via formula on ties-free subsample
        idx = torch.randperm(n)[:3000]
        x, y = x[idx], y[idx]
        n = x.numel()
    conc = disc = 0
    for i in range(n):
        dx = x[i] - x[i + 1 :]
        dy = y[i] - y[i + 1 :]
        prod = dx * dy
        conc += int((prod > 0).sum())
        disc += int((prod < 0).sum())
    den = conc + disc
    return 0.0 if den == 0 else (conc - disc) / den
