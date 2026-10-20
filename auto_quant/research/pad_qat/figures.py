"""Save the four paper figures for PAD-QAT verification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def _plt():
    import matplotlib.pyplot as plt

    return plt


def save_all_figures(suite: dict[str, Any], out_dir: str | Path) -> list[str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    paths: list[str] = []

    # Figure 1: Theorem-1 equality scatter
    exp1 = suite.get("exp1", {})
    xs = exp1.get("scatter_right") or []
    ys = exp1.get("scatter_left") or []
    if suite.get("exp5"):
        e = suite["exp5"]["exp1"]
        xs = list(xs) + [e["L_right"]]
        ys = list(ys) + [e["L_left"]]
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    if xs:
        lo = min(min(xs), min(ys))
        hi = max(max(xs), max(ys))
        ax.plot([lo, hi], [lo, hi], color="0.5", lw=1, label="y=x")
        ax.scatter(xs, ys, s=36, c="#1f4e79", zorder=3)
    ax.set_xlabel(r"$\|Y(I-\Pi_{SQ})\|_F^2$")
    ax.set_ylabel(r"$\|Y-XP^*(SQ)^\top\|_F^2$")
    ax.set_title("Figure 1: Theorem 1 numerical equality")
    ax.legend(frameon=False)
    fig.tight_layout()
    p = out / "fig1_theorem1_equality.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p))

    # Figure 2: curvature spectrum (prefer real LLM block)
    spec = None
    if suite.get("exp5") and suite["exp5"].get("spectrum"):
        spec = suite["exp5"]["spectrum"]
    if spec:
        h = torch.tensor(spec["H_qq"])
        ht = torch.tensor(spec["H_til"])
        hc = torch.tensor(spec["H_comp"])
        # plot largest 64 eigs for readability
        def topk(v, k=64):
            v = torch.sort(v, descending=True).values
            return v[: min(k, v.numel())].numpy()

        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.plot(topk(h), label=r"$\lambda_i(H_{qq})$", lw=1.8)
        ax.plot(topk(ht), label=r"$\lambda_i(\widetilde H_{qq})$", lw=1.8)
        ax.plot(topk(hc), label=r"$\lambda_i(H_{qq}-\widetilde H_{qq})$", lw=1.8)
        ax.set_xlabel("eigenvalue index (desc)")
        ax.set_ylabel("value")
        ax.set_title("Figure 2: curvature spectrum (LLM block)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        p = out / "fig2_curvature_spectrum.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths.append(str(p))

    # Figure 3: predicted vs exact ΔΦ
    scores = None
    title_suffix = "synthetic"
    if suite.get("exp5") and suite["exp5"].get("ranking_scores"):
        scores = suite["exp5"]["ranking_scores"]
        title_suffix = "LLM block"
    elif suite.get("exp3") and suite["exp3"].get("exact_scores"):
        scores = {
            "raw": suite["exp3"]["raw_scores"],
            "prof": suite["exp3"]["prof_scores"],
            "exact": suite["exp3"]["exact_scores"],
        }
    if scores:
        exact = torch.tensor(scores["exact"])
        raw = torch.tensor(scores["raw"])
        prof = torch.tensor(scores["prof"])
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), sharey=True)
        for ax, pred, name in [
            (axes[0], raw, r"$\Delta m_{\mathrm{raw}}$"),
            (axes[1], prof, r"$\Delta m_{\mathrm{prof}}$"),
        ]:
            ax.scatter(pred.numpy(), exact.numpy(), s=8, alpha=0.35, c="#1f4e79")
            lims = [
                float(min(pred.min(), exact.min())),
                float(max(pred.max(), exact.max())),
            ]
            ax.plot(lims, lims, color="0.5", lw=1)
            ax.set_xlabel(name)
            ax.set_ylabel(r"$\Delta\Phi_{\mathrm{exact}}$")
        fig.suptitle(f"Figure 3: prediction vs exact ({title_suffix})")
        fig.tight_layout()
        p = out / "fig3_pred_vs_exact.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths.append(str(p))

    # Figure 4: optimization trajectories
    traj_src = None
    if suite.get("exp5") and suite["exp5"].get("trajectories"):
        traj_src = suite["exp5"]["trajectories"]
    elif suite.get("exp4") and suite["exp4"].get("trajectories"):
        traj_src = suite["exp4"]["trajectories"]
    if traj_src:
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
        for tr in traj_src:
            hs = tr["history"]
            evals = [h["evals"] for h in hs]
            phis = [h["phi"] for h in hs]
            times = [h["time_s"] for h in hs]
            axes[0].plot(evals, phis, label=tr["name"], lw=1.8)
            axes[1].plot(times, phis, label=tr["name"], lw=1.8)
        axes[0].set_xlabel("candidate evaluations")
        axes[1].set_xlabel("wall-clock time (s)")
        for ax in axes:
            ax.set_ylabel(r"$\Phi(Q_t)$")
            ax.legend(frameon=False, fontsize=8)
        axes[0].set_title("Figure 4a: vs evals")
        axes[1].set_title("Figure 4b: vs time")
        fig.tight_layout()
        p = out / "fig4_optimization_trajectory.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths.append(str(p))

    return paths
