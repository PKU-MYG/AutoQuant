"""PAD-QAT paper-math smoke tests (no LLM load)."""

from __future__ import annotations

from auto_quant.research.pad_qat.exp1_equality import run_experiment1
from auto_quant.research.pad_qat.exp2_jacobian import run_experiment2
from auto_quant.research.pad_qat.exp3_ranking import run_experiment3


def test_exp1_theorem1_equality():
    r = run_experiment1(bits=2)
    assert r["passed"], r["primary"]
    assert r["primary"]["eps_eq"] < 1e-8


def test_exp2_tau_extremes():
    r = run_experiment2()
    assert r["passed"], r["cases"]
    by_tau = {c["tau"]: c for c in r["cases"]}
    assert abs(by_tau[0.0]["R_H"] - 1.0) < 1e-8


def test_exp3_ranking_smoke():
    r = run_experiment3(bits=2, n_single=200, n_double=200, n_group=50, k=20)
    assert r["R_H"] > 0
    assert r["spearman_prof"] >= r["spearman_raw"] - 1e-9
