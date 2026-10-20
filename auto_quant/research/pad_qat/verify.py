"""PAD-QAT minimal verification suite (experiments 1–3 + real LLM slice)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from .llm_slice import (
    DEFAULT_MODEL_PATH,
    LLMSlice,
    load_llama_linear_slice,
    make_synthetic_slice,
    restrict_slice,
)
from .math import (
    affine_profile_phi,
    analytic_hessians,
    false_rejection_rate,
    finite_diff_hessian_phi,
    grad_q_at_affine,
    hessian_trace_ratio,
    kendall_tau,
    optimal_affine,
    precision_at_k,
    profiled_hessian_qq,
    relative_frobenius,
    residual_loss,
    spearman_rank,
)


@dataclass
class Exp1Result:
    name: str
    eps_eq: float
    R_H: float
    tr_H_qq: float
    tr_H_til: float
    passed: bool
    note: str = ""


@dataclass
class Exp2Result:
    name: str
    compensable_raw_pred: float
    compensable_prof_pred: float
    compensable_exact_dphi: float
    noncomp_raw_pred: float
    noncomp_prof_pred: float
    noncomp_exact_dphi: float
    passed: bool
    note: str = ""


@dataclass
class Exp3Result:
    name: str
    n_candidates: int
    spearman_raw: float
    spearman_prof: float
    kendall_raw: float
    kendall_prof: float
    precision_at_k_raw: float
    precision_at_k_prof: float
    false_reject_raw: float
    false_reject_prof: float
    passed: bool
    note: str = ""


@dataclass
class SuiteResult:
    exp1_synthetic: Exp1Result
    exp2_jacobian: Exp2Result
    exp3_ranking: Exp3Result
    exp1_llm: Exp1Result | None = None
    exp3_llm: Exp3Result | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        def _c(x):
            return None if x is None else asdict(x)

        return {
            "exp1_synthetic": _c(self.exp1_synthetic),
            "exp2_jacobian": _c(self.exp2_jacobian),
            "exp3_ranking": _c(self.exp3_ranking),
            "exp1_llm": _c(self.exp1_llm),
            "exp3_llm": _c(self.exp3_llm),
            "meta": self.meta,
        }


def _exp1_profile_equality(slice_: LLMSlice, fd_dim: int = 12, eps: float = 1e-5) -> Exp1Result:
    """Theorem-1 check: FD Hessian of Φ ≈ Schur H̃_qq (on a coordinate subset)."""
    # Restrict columns AND rebuild y=Xw so the subproblem stays consistent.
    d = min(fd_dim, slice_.q.numel())
    if slice_.q.numel() > d:
        idx = torch.argsort(slice_.w_fp.abs(), descending=True)[:d]
        sub = restrict_slice(slice_, idx, tag=f"top{d}")
    else:
        sub = slice_
    X, y, q = sub.X, sub.y, sub.q.clone()

    s, b = optimal_affine(X, y, q)
    blocks = analytic_hessians(X, y, s, b, q)
    H_til = profiled_hessian_qq(blocks)
    H_fd = finite_diff_hessian_phi(X, y, q, eps=eps)
    eps_eq = relative_frobenius(H_fd, H_til)
    R_H = hessian_trace_ratio(blocks.H_qq, H_til)
    passed = eps_eq < 1e-4
    return Exp1Result(
        name=f"exp1:{sub.name}",
        eps_eq=eps_eq,
        R_H=R_H,
        tr_H_qq=float(torch.trace(blocks.H_qq)),
        tr_H_til=float(torch.trace(H_til)),
        passed=passed,
        note="FD Φ Hessian vs Schur H̃_qq; pass if eps_eq < 1e-4",
    )


def _make_compensable_direction(X: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Direction in q that is first-order absorbable by rescaling s (≈ parallel to q)."""
    # dq ∝ q  ⇒  X(q+dq) ≈ (1+α) Xq , absorbed into s.
    if torch.linalg.norm(q) < 1e-12:
        return torch.nn.functional.normalize(torch.ones_like(q), dim=0)
    return torch.nn.functional.normalize(q, dim=0)


def _make_noncompensable_direction(X: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Direction orthogonal to q in the X^T X inner product (not a pure rescale)."""
    g = torch.randn_like(q)
    # Gram-Schmidt vs q in Euclidean first; then refine vs Xq direction in activation space.
    g = g - (torch.dot(g, q) / torch.dot(q, q).clamp_min(1e-30)) * q
    z = X @ q
    Xg = X @ g
    # Remove component in span{z} from Xg by adjusting g ≈ least-change
    # Project g so Xg ⊥ z: g <- g - α v where v solves roughly.
    if torch.dot(z, z) > 1e-18:
        # Use X^T z direction
        v = X.T @ z
        proj = torch.dot(Xg, z) / torch.dot(z, z)
        # X(g - β v) · z = Xg·z - β (Xv)·z = 0
        xv_z = torch.dot(X @ v, z)
        if abs(float(xv_z)) > 1e-18:
            beta = torch.dot(Xg, z) / xv_z
            g = g - beta * v
    nrm = torch.linalg.norm(g)
    if nrm < 1e-12:
        g = torch.randn_like(q)
        g = g - (torch.dot(g, q) / torch.dot(q, q).clamp_min(1e-30)) * q
        nrm = torch.linalg.norm(g).clamp_min(1e-30)
    return g / nrm


def _quadratic_pred(H: torch.Tensor, dq: torch.Tensor) -> float:
    return float(0.5 * dq @ H @ dq)


def _local_model_pred(g: torch.Tensor, H: torch.Tensor, dq: torch.Tensor) -> float:
    """Second-order model: gᵀΔq + ½ Δqᵀ H Δq."""
    return float(torch.dot(g, dq) + 0.5 * dq @ H @ dq)


def _exp2_jacobian(slice_: LLMSlice, step: float = 0.05) -> Exp2Result:
    """Compensable vs non-compensable: raw H_qq over-penalizes compensable moves."""
    X, y, q = slice_.X, slice_.y, slice_.q
    s, b = optimal_affine(X, y, q)
    blocks = analytic_hessians(X, y, s, b, q)
    H_til = profiled_hessian_qq(blocks)
    phi0 = affine_profile_phi(X, y, q)

    d_comp = _make_compensable_direction(X, q)
    d_non = _make_noncompensable_direction(X, q)
    dq_c = step * d_comp * (torch.linalg.norm(q).clamp_min(1.0))
    dq_n = step * d_non * (torch.linalg.norm(q).clamp_min(1.0))

    raw_c = _quadratic_pred(blocks.H_qq, dq_c)
    prof_c = _quadratic_pred(H_til, dq_c)
    exact_c = float(affine_profile_phi(X, y, q + dq_c) - phi0)

    raw_n = _quadratic_pred(blocks.H_qq, dq_n)
    prof_n = _quadratic_pred(H_til, dq_n)
    exact_n = float(affine_profile_phi(X, y, q + dq_n) - phi0)

    # Pass: on compensable, |prof - exact| << |raw - exact| (relative)
    err_raw_c = abs(raw_c - exact_c)
    err_prof_c = abs(prof_c - exact_c)
    # And profiled should be much smaller than raw for compensable
    ratio_ok = prof_c < 0.25 * raw_c + 1e-12
    better_ok = err_prof_c < err_raw_c + 1e-12
    passed = bool(ratio_ok and better_ok)

    return Exp2Result(
        name=f"exp2:{slice_.name}",
        compensable_raw_pred=raw_c,
        compensable_prof_pred=prof_c,
        compensable_exact_dphi=exact_c,
        noncomp_raw_pred=raw_n,
        noncomp_prof_pred=prof_n,
        noncomp_exact_dphi=exact_n,
        passed=passed,
        note="Compensable: H̃ should << H_qq and track exact ΔΦ better",
    )


def _sample_continuous_candidates(
    X: torch.Tensor,
    q: torch.Tensor,
    n: int,
    step: float,
    seed: int = 1,
) -> list[torch.Tensor]:
    """Small continuous moves: 1/3 compensable (∥q), 1/3 noncompensable, 1/3 random."""
    g = torch.Generator(device=q.device).manual_seed(seed)
    cands: list[torch.Tensor] = []
    n_comp = n // 3
    n_non = n // 3
    n_rand = n - n_comp - n_non
    scale = step * float(torch.linalg.norm(q).clamp_min(1.0))

    d_comp = _make_compensable_direction(X, q)
    for _ in range(n_comp):
        sign = 1.0 if torch.rand(1, generator=g).item() > 0.5 else -1.0
        mag = scale * (0.5 + torch.rand(1, generator=g).item())
        cands.append(q + sign * mag * d_comp)

    for _ in range(n_non):
        d_non = _make_noncompensable_direction(X, q)
        # re-draw residual noise
        d_non = d_non + 0.05 * torch.randn(q.shape, dtype=q.dtype, generator=g)
        d_non = d_non / torch.linalg.norm(d_non).clamp_min(1e-30)
        sign = 1.0 if torch.rand(1, generator=g).item() > 0.5 else -1.0
        mag = scale * (0.5 + torch.rand(1, generator=g).item())
        cands.append(q + sign * mag * d_non)

    for _ in range(n_rand):
        d = torch.randn(q.shape, dtype=q.dtype, generator=g)
        d = d / torch.linalg.norm(d).clamp_min(1e-30)
        mag = scale * (0.5 + torch.rand(1, generator=g).item())
        cands.append(q + mag * d)
    return cands


def _exp3_ranking(slice_: LLMSlice, n_cand: int = 64, k: int = 8) -> Exp3Result:
    """Rank small continuous candidates with local models vs exact ΔΦ.

    Score = gᵀΔq + ½ΔqᵀHΔq, with shared g=∇Φ and H ∈ {H_qq, H̃_qq}.
    """
    X, y, q = slice_.X, slice_.y, slice_.q
    s0, b0 = optimal_affine(X, y, q)
    blocks = analytic_hessians(X, y, s0, b0, q)
    H_til = profiled_hessian_qq(blocks)
    g = grad_q_at_affine(X, y, s0, b0, q)
    phi0 = affine_profile_phi(X, y, q)
    L0 = residual_loss(X, y, s0, b0, q)

    step = 0.02
    cands = _sample_continuous_candidates(X, q, n=n_cand, step=step, seed=42)
    raw_scores, prof_scores, exact_dphi = [], [], []

    for qc in cands:
        dq = qc - q
        raw_scores.append(_local_model_pred(g, blocks.H_qq, dq))
        prof_scores.append(_local_model_pred(g, H_til, dq))
        exact_dphi.append(float(affine_profile_phi(X, y, qc) - phi0))

    raw_t = torch.tensor(raw_scores, dtype=torch.float64)
    prof_t = torch.tensor(prof_scores, dtype=torch.float64)
    exact_t = torch.tensor(exact_dphi, dtype=torch.float64)

    sp_raw = spearman_rank(raw_t, exact_t)
    sp_prof = spearman_rank(prof_t, exact_t)
    kd_raw = kendall_tau(raw_t, exact_t)
    kd_prof = kendall_tau(prof_t, exact_t)
    p_raw = precision_at_k(raw_t, exact_t, k)
    p_prof = precision_at_k(prof_t, exact_t, k)
    fr_raw = false_rejection_rate(raw_t, exact_t, true_topk=k, pred_keep=k)
    fr_prof = false_rejection_rate(prof_t, exact_t, true_topk=k, pred_keep=k)

    # Discrete compensable trap rate: frozen-a ΔL large while ΔΦ≈0
    qmax = (1 << (slice_.bits - 1)) - 1
    disc_traps = 0
    disc_n = 0
    for alpha in (-0.2, -0.1, 0.1, 0.2, 0.3):
        qc = torch.clamp(torch.round(q * (1.0 + alpha)), -float(qmax), float(qmax))
        if torch.equal(qc, q):
            continue
        disc_n += 1
        dphi = float(affine_profile_phi(X, y, qc) - phi0)
        dL = float(residual_loss(X, y, s0, b0, qc) - L0)
        if dL > 1e-8 and abs(dphi) < 0.05 * abs(dL):
            disc_traps += 1

    passed = (sp_prof >= sp_raw - 1e-9) and (sp_prof > 0.95) and (p_prof >= p_raw - 1e-9)
    return Exp3Result(
        name=f"exp3:{slice_.name}",
        n_candidates=len(cands),
        spearman_raw=sp_raw,
        spearman_prof=sp_prof,
        kendall_raw=kd_raw,
        kendall_prof=kd_prof,
        precision_at_k_raw=p_raw,
        precision_at_k_prof=p_prof,
        false_reject_raw=fr_raw if disc_n == 0 else disc_traps / disc_n,
        false_reject_prof=fr_prof,
        passed=passed,
        note="score=gᵀΔq+½ΔqᵀHΔq; false_reject_raw=fraction of discrete compensable traps",
    )


def run_all_experiments(
    model_path: str = DEFAULT_MODEL_PATH,
    skip_llm: bool = False,
    device: str = "cpu",
    bits: int = 2,
    layer_idx: int = 0,
    module: str = "mlp.down_proj",
    out_channel: int = 0,
    out_json: str | Path | None = None,
) -> SuiteResult:
    t0 = time.time()
    syn = make_synthetic_slice(n=96, d=24, bits=bits, seed=0)

    exp1_s = _exp1_profile_equality(syn, fd_dim=10, eps=1e-5)
    exp2 = _exp2_jacobian(syn, step=0.05)
    exp3_s = _exp3_ranking(syn, n_cand=80, k=10)

    exp1_llm = exp3_llm = None
    llm_meta: dict[str, Any] = {}
    if not skip_llm:
        llm = load_llama_linear_slice(
            model_path=model_path,
            layer_idx=layer_idx,
            module=module,
            out_channel=out_channel,
            n_tokens=512,
            seq_len=128,
            bits=bits,
            seed=0,
            device=device,
        )
        # Ranking on a consistent top-|w| block; Exp1 further shrinks for FD.
        d_keep = 64
        if llm.q.numel() > d_keep:
            idx = torch.argsort(llm.w_fp.abs(), descending=True)[:d_keep]
            llm_block = restrict_slice(llm, idx, tag=f"top{d_keep}")
        else:
            llm_block = llm
        llm_meta = {
            "llm_slice": llm.name,
            "llm_block": llm_block.name,
            "X_shape": list(llm.X.shape),
            "block_shape": list(llm_block.X.shape),
            "scale_rtn": llm.scale_rtn,
            "phi_block": float(affine_profile_phi(llm_block.X, llm_block.y, llm_block.q)),
        }
        exp1_llm = _exp1_profile_equality(llm_block, fd_dim=10, eps=1e-5)
        exp3_llm = _exp3_ranking(llm_block, n_cand=80, k=10)

    result = SuiteResult(
        exp1_synthetic=exp1_s,
        exp2_jacobian=exp2,
        exp3_ranking=exp3_s,
        exp1_llm=exp1_llm,
        exp3_llm=exp3_llm,
        meta={
            "bits": bits,
            "device": device,
            "model_path": model_path,
            "layer_idx": layer_idx,
            "module": module,
            "out_channel": out_channel,
            "skip_llm": skip_llm,
            "elapsed_sec": time.time() - t0,
            **llm_meta,
        },
    )
    if out_json is not None:
        path = Path(out_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result.to_dict(), indent=2))
    return result


def print_report(result: SuiteResult) -> None:
    def _p(title: str, d: dict[str, Any] | None):
        print(f"\n=== {title} ===")
        if d is None:
            print("  (skipped)")
            return
        for k, v in d.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.6g}")
            else:
                print(f"  {k}: {v}")

    data = result.to_dict()
    _p("Exp1 synthetic (profile equality)", data["exp1_synthetic"])
    _p("Exp2 compensable vs noncompensable", data["exp2_jacobian"])
    _p("Exp3 candidate ranking (synthetic)", data["exp3_ranking"])
    _p("Exp1 LLM slice", data["exp1_llm"])
    _p("Exp3 LLM ranking", data["exp3_llm"])
    print("\n=== meta ===")
    for k, v in data["meta"].items():
        print(f"  {k}: {v}")

    flags = [
        result.exp1_synthetic.passed,
        result.exp2_jacobian.passed,
        result.exp3_ranking.passed,
    ]
    if result.exp1_llm is not None:
        flags.append(result.exp1_llm.passed)
    if result.exp3_llm is not None:
        flags.append(result.exp3_llm.passed)
    print("\nALL_PASSED:" if all(flags) else "\nSOME_FAILED:", all(flags))
