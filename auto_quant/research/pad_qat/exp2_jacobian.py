"""Experiment 2: fully compensable vs non-compensable Jacobian construction."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from .math_pq import hessian_trace_ratio


@dataclass
class TauResult:
    tau: float
    R_H: float
    lambda_min_Htil: float
    lambda_min_H_minus_Htil: float
    R_H_d_mean: float
    gamma_comp_d_mean: float
    identity_err: float  # mean |R_H(d) - gamma_comp(d)|
    passed: bool


def _orthonormal_columns(n: int, p: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    M = torch.randn(n, p, dtype=torch.float64, generator=g)
    Q, _ = torch.linalg.qr(M, mode="reduced")
    return Q[:, :p]


def run_experiment2(
    n: int = 128,
    p_a: int = 8,
    p_q: int = 16,
    taus: tuple[float, ...] = (0.0, 0.3, 1.0, 3.0),
    seed: int = 0,
) -> dict:
    J_a = _orthonormal_columns(n, p_a, seed=seed)
    # C with J_a^T C = 0
    g = torch.Generator().manual_seed(seed + 1)
    raw = torch.randn(n, p_q, dtype=torch.float64, generator=g)
    C = raw - J_a @ (J_a.T @ raw)
    C, _ = torch.linalg.qr(C, mode="reduced")
    C = C[:, :p_q]

    B = torch.randn(p_a, p_q, dtype=torch.float64, generator=g) / (p_a**0.5)

    # Random probe directions
    D = torch.randn(p_q, 32, dtype=torch.float64, generator=g)
    D = D / torch.linalg.norm(D, dim=0, keepdim=True).clamp_min(1e-30)

    results: list[TauResult] = []
    for tau in taus:
        J_q = J_a @ B + float(tau) * C
        H_qq = J_q.T @ J_q
        # Exact profiled: J_q^T (I - Pi_{Ja}) J_q = tau^2 C^T C
        Pi = J_a @ J_a.T
        H_til = J_q.T @ (torch.eye(n, dtype=torch.float64) - Pi) @ J_q
        H_til_closed = (float(tau) ** 2) * (C.T @ C)
        closed_err = float(torch.linalg.norm(H_til - H_til_closed, ord="fro"))

        R_H = hessian_trace_ratio(H_qq, H_til)
        evals_til = torch.linalg.eigvalsh(H_til)
        evals_comp = torch.linalg.eigvalsh(H_qq - H_til)
        lmin_til = float(evals_til[0])
        lmin_comp = float(evals_comp[0])

        r_list, g_list = [], []
        for i in range(D.shape[1]):
            d = D[:, i]
            dH = float(d @ H_qq @ d)
            dHt = float(d @ H_til @ d)
            r_hd = 1.0 - dHt / max(dH, 1e-30)
            Jqd = J_q @ d
            g_comp = float(torch.sum((Pi @ Jqd) ** 2) / torch.sum(Jqd**2).clamp_min(1e-30))
            r_list.append(r_hd)
            g_list.append(g_comp)
        r_t = torch.tensor(r_list)
        g_t = torch.tensor(g_list)
        id_err = float((r_t - g_t).abs().mean())

        # Pass criteria per case
        psd_ok = lmin_til >= -1e-10 and lmin_comp >= -1e-10
        if tau == 0.0:
            case_ok = psd_ok and abs(R_H - 1.0) < 1e-8 and float(torch.linalg.norm(H_til)) < 1e-8
        elif tau >= 3.0:
            case_ok = psd_ok and R_H < 0.2
        else:
            case_ok = psd_ok and id_err < 1e-8 and closed_err < 1e-8

        results.append(
            TauResult(
                tau=float(tau),
                R_H=R_H,
                lambda_min_Htil=lmin_til,
                lambda_min_H_minus_Htil=lmin_comp,
                R_H_d_mean=float(r_t.mean()),
                gamma_comp_d_mean=float(g_t.mean()),
                identity_err=id_err,
                passed=case_ok,
            )
        )

    return {
        "cases": [asdict(r) for r in results],
        "passed": all(r.passed for r in results),
        "note": "J_q = J_a B + τ C; H̃ = τ² CᵀC; R_H(d)=γ_comp(d)",
    }
