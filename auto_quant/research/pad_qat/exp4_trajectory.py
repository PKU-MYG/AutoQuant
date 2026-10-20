"""Experiment 4: small-scale integer optimization trajectories."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import torch

from .math_pq import (
    A_from_Q,
    gauss_newton_blocks,
    local_model,
    make_fullrank_gaussian,
    optimal_P,
    phi_Q,
    profiled_Hqq,
    quantize_symmetric_matrix,
)


@dataclass
class TrajPoint:
    step: int
    evals: int
    phi: float
    time_s: float


def _single_coord_neighbors(Q: torch.Tensor, bits: int) -> list[torch.Tensor]:
    qmax = (1 << (bits - 1)) - 1
    m, d = Q.shape
    out = []
    for a in range(m):
        for b in range(d):
            for delta in (+1.0, -1.0):
                Qc = Q.clone()
                v = Qc[a, b] + delta
                if -qmax <= v <= qmax:
                    Qc[a, b] = v
                    out.append(Qc)
    return out


def _select_by_score(
    Q: torch.Tensor,
    neighbors: list[torch.Tensor],
    score_fn,
) -> tuple[torch.Tensor | None, int]:
    """Return best neighbor under score_fn(Qc)->float (lower better), and #evals."""
    best_Q, best_s = None, float("inf")
    for Qc in neighbors:
        s = score_fn(Qc)
        if s < best_s:
            best_s, best_Q = s, Qc
    return best_Q, len(neighbors)


def run_algorithm(
    name: str,
    X: torch.Tensor,
    Y: torch.Tensor,
    Q0: torch.Tensor,
    S: float,
    bits: int,
    n_steps: int,
    mode: str,
) -> list[dict]:
    """mode: fixed_P | alt_Hqq | profiled | oracle."""
    Q = Q0.clone()
    P = optimal_P(X, Y, A_from_Q(Q, S))
    hist: list[TrajPoint] = []
    evals = 0
    t0 = time.perf_counter()
    hist.append(TrajPoint(0, 0, float(phi_Q(X, Y, Q, S)), 0.0))

    for step in range(1, n_steps + 1):
        neighbors = _single_coord_neighbors(Q, bits)
        phi0 = float(phi_Q(X, Y, Q, S))

        if mode == "oracle":
            # Exact Φ for every single-coordinate neighbor
            def score(Qc):
                return float(phi_Q(X, Y, Qc, S))

            Qc, n_ev = _select_by_score(Q, neighbors, score)
            evals += n_ev
            if Qc is None or float(phi_Q(X, Y, Qc, S)) >= phi0 - 1e-15:
                break
            Q = Qc
            P = optimal_P(X, Y, A_from_Q(Q, S))

        elif mode == "fixed_P":
            # Score with frozen P via exact L(P,Q') (not re-opt P for selection)
            A0 = A_from_Q(Q, S)

            def score(Qc):
                from .math_pq import loss_left

                return float(loss_left(X, Y, P, A_from_Q(Qc, S)))

            Qc, n_ev = _select_by_score(Q, neighbors, score)
            evals += n_ev
            if Qc is None:
                break
            # Accept only if frozen-P loss decreases; then optionally keep P fixed
            from .math_pq import loss_left

            if float(loss_left(X, Y, P, A_from_Q(Qc, S))) >= float(loss_left(X, Y, P, A0)) - 1e-15:
                break
            Q = Qc
            # P stays fixed (true fixed-P coordinate descent)

        elif mode == "alt_Hqq":
            blocks = gauss_newton_blocks(X, Y, P, Q, S)
            g, H = blocks.g_q, blocks.H_qq

            def score(Qc):
                d = (Qc - Q).reshape(-1)
                return float(local_model(g, H, d))

            Qc, n_ev = _select_by_score(Q, neighbors, score)
            evals += n_ev
            if Qc is None:
                break
            # Accept if exact Φ improves after re-optimizing P
            if float(phi_Q(X, Y, Qc, S)) >= phi0 - 1e-15:
                # reject this step's pick: try next-best? for simplicity stop if best model move fails
                # Fall back: scan exact among model-top5
                scores = []
                for Nb in neighbors:
                    d = (Nb - Q).reshape(-1)
                    scores.append((float(local_model(g, H, d)), Nb))
                scores.sort(key=lambda t: t[0])
                accepted = False
                for _, Nb in scores[:10]:
                    evals += 1
                    if float(phi_Q(X, Y, Nb, S)) < phi0 - 1e-15:
                        Q = Nb
                        accepted = True
                        break
                if not accepted:
                    break
            else:
                Q = Qc
            P = optimal_P(X, Y, A_from_Q(Q, S))

        elif mode == "profiled":
            blocks = gauss_newton_blocks(X, Y, P, Q, S)
            H_til = profiled_Hqq(blocks)
            g = blocks.g_q

            def score(Qc):
                d = (Qc - Q).reshape(-1)
                return float(local_model(g, H_til, d))

            Qc, n_ev = _select_by_score(Q, neighbors, score)
            evals += n_ev
            if Qc is None:
                break
            if float(phi_Q(X, Y, Qc, S)) >= phi0 - 1e-15:
                scores = []
                for Nb in neighbors:
                    d = (Nb - Q).reshape(-1)
                    scores.append((float(local_model(g, H_til, d)), Nb))
                scores.sort(key=lambda t: t[0])
                accepted = False
                for _, Nb in scores[:10]:
                    evals += 1
                    if float(phi_Q(X, Y, Nb, S)) < phi0 - 1e-15:
                        Q = Nb
                        accepted = True
                        break
                if not accepted:
                    break
            else:
                Q = Qc
            P = optimal_P(X, Y, A_from_Q(Q, S))
        else:
            raise ValueError(mode)

        hist.append(
            TrajPoint(step, evals, float(phi_Q(X, Y, Q, S)), time.perf_counter() - t0)
        )

    return {"name": name, "mode": mode, "history": [asdict(h) for h in hist]}


def run_experiment4(
    N: int = 256,
    d: int = 8,
    m: int = 16,
    bits: int = 2,
    n_steps: int = 80,
    seed: int = 0,
) -> dict:
    from .exp1_equality import _ensure_full_column_rank_Q

    # Slightly smaller than Exp1 for trajectory cost (neighbors = 2md)
    X = make_fullrank_gaussian(N, d, seed=seed)
    W = make_fullrank_gaussian(m, d, seed=seed + 1)
    Y = X @ W.T
    Q0, S = quantize_symmetric_matrix(W, bits=bits)
    Q0 = _ensure_full_column_rank_Q(Q0, d, bits, seed + 11)

    trajs = []
    for name, mode in [
        ("fixed_P", "fixed_P"),
        ("alt_Hqq", "alt_Hqq"),
        ("profiled", "profiled"),
        ("oracle", "oracle"),
    ]:
        trajs.append(run_algorithm(name, X, Y, Q0, S, bits, n_steps, mode))

    # Summary: phi after same eval budget as profiled final
    prof_evals = trajs[2]["history"][-1]["evals"]
    def phi_at_budget(tr, budget):
        pts = [h for h in tr["history"] if h["evals"] <= budget]
        return pts[-1]["phi"] if pts else tr["history"][0]["phi"]

    summary = {
        t["name"]: {
            "final_phi": t["history"][-1]["phi"],
            "steps": t["history"][-1]["step"],
            "evals": t["history"][-1]["evals"],
            "phi_at_profiled_budget": phi_at_budget(t, prof_evals),
        }
        for t in trajs
    }
    passed = (
        summary["profiled"]["final_phi"] <= summary["fixed_P"]["final_phi"] + 1e-12
        and summary["profiled"]["final_phi"] <= summary["alt_Hqq"]["final_phi"] + 1e-12
        and abs(summary["profiled"]["final_phi"] - summary["oracle"]["final_phi"])
        <= abs(summary["fixed_P"]["final_phi"] - summary["oracle"]["final_phi"]) + 1e-12
    )
    return {"trajectories": trajs, "summary": summary, "passed": passed, "S": S}
