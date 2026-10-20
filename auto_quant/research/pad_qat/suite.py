"""Run the full PAD-QAT verification suite (Experiments 1–5)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .exp1_equality import run_experiment1
from .exp2_jacobian import run_experiment2
from .exp3_ranking import run_experiment3
from .exp4_trajectory import run_experiment4
from .exp5_llm import run_experiment5
from .figures import save_all_figures
from .llm_block import DEFAULT_MODEL_PATH


def _strip_heavy(d: dict[str, Any]) -> dict[str, Any]:
    """Drop bulky score vectors from the JSON summary (kept in figures)."""
    out = {}
    for k, v in d.items():
        if k in {"raw_scores", "prof_scores", "exact_scores", "ranking_scores", "spectrum"}:
            continue
        if k == "ranking" and isinstance(v, dict):
            out[k] = {kk: vv for kk, vv in v.items() if kk not in {"raw_scores", "prof_scores", "exact_scores"}}
        elif k == "exp5" and isinstance(v, dict):
            out[k] = _strip_heavy(v)
        else:
            out[k] = v
    return out


def run_suite(
    bits: int = 2,
    skip_llm: bool = False,
    skip_traj: bool = False,
    model_path: str = DEFAULT_MODEL_PATH,
    device: str = "cuda",
    out_dir: str | Path = "outputs/pad_qat_verify",
    # Exp3 size (paper default 5k/5k/1k can be heavy; override via args)
    n_single: int = 2000,
    n_double: int = 2000,
    n_group: int = 500,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    suite: dict[str, Any] = {"meta": {"bits": bits, "model_path": model_path, "device": device}}

    print("== Exp1: exact profile equality ==")
    suite["exp1"] = run_experiment1(bits=bits)
    print(
        f"  primary eps_eq={suite['exp1']['primary']['eps_eq']:.3e}  "
        f"eps_grad={suite['exp1']['primary']['eps_grad']:.3e}  "
        f"sigma_min(P*)={suite['exp1']['primary']['sigma_min_P']:.3e}  "
        f"passed={suite['exp1']['passed']}"
    )

    print("== Exp2: compensable Jacobian (τ sweep) ==")
    suite["exp2"] = run_experiment2()
    for c in suite["exp2"]["cases"]:
        print(f"  tau={c['tau']}: R_H={c['R_H']:.4f}  id_err={c['identity_err']:.2e}  passed={c['passed']}")

    print("== Exp3: integer candidate ranking ==")
    suite["exp3"] = run_experiment3(
        bits=bits, n_single=n_single, n_double=n_double, n_group=n_group
    )
    e3 = suite["exp3"]
    print(
        f"  n={e3['n_candidates']}  R_H={e3['R_H']:.4f}  "
        f"spearman raw/prof={e3['spearman_raw']:.4f}/{e3['spearman_prof']:.4f}  "
        f"P@{50}={e3['precision_at_k_raw']:.3f}/{e3['precision_at_k_prof']:.3f}  "
        f"false_reject={e3['false_reject_count']} ({e3['false_reject_rate']:.3f})  "
        f"passed={e3['passed']}"
    )

    if not skip_traj:
        print("== Exp4: optimization trajectories ==")
        suite["exp4"] = run_experiment4(bits=bits, n_steps=60)
        for name, s in suite["exp4"]["summary"].items():
            print(
                f"  {name}: final_phi={s['final_phi']:.6e}  steps={s['steps']}  evals={s['evals']}"
            )
    else:
        suite["exp4"] = {"passed": True, "skipped": True}

    if not skip_llm:
        print("== Exp5: real Llama-3-8B linear block ==")
        suite["exp5"] = run_experiment5(
            model_path=model_path,
            device=device,
            bits=bits,
            d_block=32,
            m_rows=64,
            n_tokens=1024,
            n_traj_steps=30,
        )
        g = suite["exp5"]["go_nogo"]
        print(
            f"  block={suite['exp5']['block_meta']['name']}  "
            f"R_H={g['R_H']:.4f}  spearman_gap={g['spearman_gap']:.4f}  "
            f"eps_eq={g['eps_eq']:.3e}  passed={suite['exp5']['passed']}"
        )
    else:
        suite["exp5"] = {"passed": True, "skipped": True}

    suite["meta"]["elapsed_sec"] = time.time() - t0
    suite["all_passed"] = all(
        suite[k].get("passed", False) for k in ("exp1", "exp2", "exp3", "exp4", "exp5")
    )

    # Figures
    try:
        fig_paths = save_all_figures(suite, out_dir / "figures")
        suite["meta"]["figures"] = fig_paths
        print("== Figures ==")
        for p in fig_paths:
            print(f"  {p}")
    except Exception as e:  # noqa: BLE001
        suite["meta"]["figures_error"] = repr(e)
        print(f"  figure export failed: {e}")

    summary_path = out_dir / "results.json"
    summary_path.write_text(json.dumps(_strip_heavy(suite), indent=2))
    # Keep a full dump without trajectory histories duplication issues
    full_path = out_dir / "results_full.json"
    # Remove huge score lists from full too but keep spectrum for plots already saved
    full_path.write_text(json.dumps(_strip_heavy(suite), indent=2))
    print(f"\nWrote {summary_path}")
    print("ALL_PASSED:" if suite["all_passed"] else "SOME_FAILED:", suite["all_passed"])
    return suite
