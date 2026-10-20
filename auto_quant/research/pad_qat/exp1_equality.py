"""Experiment 1: exact profile equality (Theorem 1) + boundary cases."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from .math_pq import (
    A_from_Q,
    frobenius_sq,
    loss_left,
    loss_right,
    make_fullrank_gaussian,
    matrix_stats,
    optimal_P,
    quantize_symmetric_matrix,
)


@dataclass
class Exp1CaseResult:
    name: str
    eps_eq: float
    eps_grad: float
    L_left: float
    L_right: float
    sigma_min_P: float
    kappa_P: float
    abs_det_P: float
    rank_X: int
    rank_A: int
    passed: bool
    note: str = ""


def _ranks(X: torch.Tensor, A: torch.Tensor) -> tuple[int, int]:
    rX = int(torch.linalg.matrix_rank(X, tol=1e-10))
    rA = int(torch.linalg.matrix_rank(A, tol=1e-10))
    return rX, rA


def _run_case(
    name: str,
    X: torch.Tensor,
    Y: torch.Tensor,
    Q: torch.Tensor,
    S: float,
    ridge: float = 0.0,
    pinv: bool = False,
    eps_tol: float = 1e-8,
) -> Exp1CaseResult:
    A = A_from_Q(Q, S)
    P = optimal_P(X, Y, A, ridge=ridge, pinv=pinv)
    L_l = float(loss_left(X, Y, P, A))
    L_r = float(loss_right(Y, A, ridge=ridge, pinv=pinv))
    eps_eq = abs(L_l - L_r) / max(L_l, L_r, 1e-12)

    # First-order stationarity: ||X^T (X P A^T - Y) A|| / ||X^T Y A||
    resid = X @ P @ A.T - Y
    num = frobenius_sq(X.T @ resid @ A).sqrt()
    den = frobenius_sq(X.T @ Y @ A).sqrt() + 1e-12
    eps_grad = float(num / den)

    st = matrix_stats(P)
    rX, rA = _ranks(X, A)
    # Equality on all real P should hold even if P* singular (use pinv or ridge).
    passed = eps_eq < eps_tol and eps_grad < 1e-6
    return Exp1CaseResult(
        name=name,
        eps_eq=eps_eq,
        eps_grad=eps_grad,
        L_left=L_l,
        L_right=L_r,
        sigma_min_P=st["sigma_min"],
        kappa_P=st["kappa"],
        abs_det_P=st["abs_det"],
        rank_X=rX,
        rank_A=rA,
        passed=passed,
        note="inv" if not pinv else "pinv",
    )


def _ensure_full_column_rank_Q(Q: torch.Tensor, d: int, bits: int, seed: int) -> torch.Tensor:
    """Perturb integer codes until rank(Q)=d (needed for invertible A^T A)."""
    g = torch.Generator().manual_seed(seed)
    qmax = (1 << (bits - 1)) - 1
    Qc = Q.clone()
    for t in range(64):
        if int(torch.linalg.matrix_rank(Qc.to(torch.float64), tol=1e-8)) >= d:
            return Qc
        # flip a few random entries
        idx = torch.randint(0, Qc.numel(), (max(4, d),), generator=g)
        flat = Qc.reshape(-1)
        for i in idx.tolist():
            flat[i] = torch.clamp(flat[i] + (1.0 if torch.rand(1, generator=g).item() > 0.5 else -1.0), -qmax, qmax)
        Qc = flat.reshape_as(Q)
    return Qc


def _base_problem(
    N: int = 256,
    d: int = 16,
    m: int = 32,
    bits: int = 2,
    seed: int = 0,
    x_cond: float = 0.0,
    a_mode: str = "full",  # full | ill | rankdef
):
    X = make_fullrank_gaussian(N, d, seed=seed, cond_scale=x_cond)
    W = make_fullrank_gaussian(m, d, seed=seed + 1, cond_scale=0.0)
    Y = X @ W.T
    Q, S = quantize_symmetric_matrix(W, bits=bits)

    if a_mode == "ill":
        # Keep integer Q full-rank, but make A ill-conditioned via tiny per-col scales
        Q = _ensure_full_column_rank_Q(Q, d, bits, seed + 11)
        # Represent ill-conditioning by using a column-wise scale vector absorbed into A
        # through a modified S_col applied outside — here shrink half of Q columns gently.
        Q = Q.clone().to(torch.float64)
        Q[:, d // 2 :] = Q[:, d // 2 :] * 1e-3
    elif a_mode == "rankdef":
        Q = Q.clone()
        Q[:, -1] = 0.0
    else:
        Q = _ensure_full_column_rank_Q(Q, d, bits, seed + 11)

    A = A_from_Q(Q, S)
    return X, Y, W, Q, S, A


def run_experiment1(bits: int = 2) -> dict:
    cases = []
    # 1) Normal full rank
    X, Y, W, Q, S, A = _base_problem(bits=bits, seed=0, x_cond=0.0, a_mode="full")
    cases.append(_run_case("full_rank", X, Y, Q, S, pinv=False, eps_tol=1e-8))

    # 2) X ill-conditioned
    X, Y, W, Q, S, A = _base_problem(bits=bits, seed=1, x_cond=6.0, a_mode="full")
    cases.append(_run_case("X_illcond", X, Y, Q, S, pinv=False, eps_tol=1e-6))

    # 3) A ill-conditioned
    X, Y, W, Q, S, A = _base_problem(bits=bits, seed=2, x_cond=0.0, a_mode="ill")
    try:
        cases.append(_run_case("A_illcond_inv", X, Y, Q, S, pinv=False, eps_tol=1e-4))
    except Exception as e:  # noqa: BLE001
        cases.append(
            Exp1CaseResult(
                name="A_illcond_inv",
                eps_eq=float("nan"),
                eps_grad=float("nan"),
                L_left=float("nan"),
                L_right=float("nan"),
                sigma_min_P=float("nan"),
                kappa_P=float("nan"),
                abs_det_P=float("nan"),
                rank_X=int(torch.linalg.matrix_rank(X)),
                rank_A=int(torch.linalg.matrix_rank(A_from_Q(Q, S))),
                passed=False,
                note=f"inv_failed: {type(e).__name__}",
            )
        )
    cases.append(_run_case("A_illcond_pinv", X, Y, Q, S, pinv=True, eps_tol=1e-8))

    # 4) A rank-deficient: inv may fail — use pinv; equality still holds on all real P
    X, Y, W, Q, S, A = _base_problem(bits=bits, seed=3, x_cond=0.0, a_mode="rankdef")
    try:
        cases.append(_run_case("A_rankdef_inv", X, Y, Q, S, pinv=False, eps_tol=1e-3))
    except Exception as e:  # noqa: BLE001
        cases.append(
            Exp1CaseResult(
                name="A_rankdef_inv",
                eps_eq=float("nan"),
                eps_grad=float("nan"),
                L_left=float("nan"),
                L_right=float("nan"),
                sigma_min_P=float("nan"),
                kappa_P=float("nan"),
                abs_det_P=float("nan"),
                rank_X=int(torch.linalg.matrix_rank(X)),
                rank_A=int(torch.linalg.matrix_rank(A)),
                passed=False,
                note=f"inv_failed: {type(e).__name__}",
            )
        )
    cases.append(_run_case("A_rankdef_pinv", X, Y, Q, S, pinv=True, eps_tol=1e-8))

    # Primary go metric: full_rank case
    primary = cases[0]
    return {
        "bits": bits,
        "primary": asdict(primary),
        "cases": [asdict(c) for c in cases],
        "passed": bool(primary.passed and primary.eps_eq < 1e-8),
        "scatter_left": [c.L_left for c in cases if c.L_left == c.L_left],
        "scatter_right": [c.L_right for c in cases if c.L_right == c.L_right],
    }
