#!/usr/bin/env python3
"""Recompute the published beta-free ReQuant results from the measurement file.

Every table in ``docs/experimental_results.md`` and every number in the README's
*Experimental Results* section is produced by this script from
``docs/assets/experiments/beta_free_results.json``, which stores, for each run, the
summed next-token NLL of every evaluation window. Nothing is read from a model or a
GPU, and nothing beyond the Python standard library is needed.

    python scripts/experiments/beta_free_analysis.py            # Markdown tables
    python scripts/experiments/beta_free_analysis.py --json out.json

Definitions (fixed before the large-model scores were read):

* PPL of a run: ``exp(sum of window NLL sums / sum of predicted tokens)``.
* A paired comparison ``x - y`` takes, for every window, the difference of the two
  runs' mean NLL per predicted token; its mean is the NLL difference (nats per token)
  and its standard error is the window standard deviation over ``sqrt(n)``. Intervals
  are Student-t intervals; a family of ``k`` comparisons gets Bonferroni-adjusted
  (simultaneous) intervals, and Holm-adjusted p-values. Windows of one document stream
  are not independent, so these intervals describe window-to-window variation, not
  sampling of new text.
* Beta-free minus beta at a fixed margin: a family of three (beta 0, 0.25, 0.5); the
  beta-1 research endpoint is a consistency check, not a fourth comparison.
* Margin 0.0 minus margin 0.2 at a fixed target: a family of five targets per model.
* A tuned beta is the one with the lowest validation NLL among the four; it is then
  compared once on test.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "docs" / "assets" / "experiments" / "beta_free_results.json"
BETAS = ("beta0", "beta025", "beta05", "beta1")
BETA_VALUE = {"beta0": 0.0, "beta025": 0.25, "beta05": 0.5, "beta1": 1.0}
MARGINS = (("m02", 0.2), ("m00", 0.0))
PRIMARY_MODELS = ("qwen35-35b", "llama31-8b")


# --------------------------------------------------------------------------- Student t
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the regularized incomplete beta function (modified Lentz)."""
    tiny, eps = 1e-300, 1e-16
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 10000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        step = d * c
        h *= step
        if abs(step - 1.0) < eps:
            return h
    raise ArithmeticError("incomplete beta: no convergence")


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: int) -> float:
    """P(|T| >= |t|) for Student's t with df degrees of freedom."""
    return _betai(df / 2.0, 0.5, df / (df + t * t))


def t_quantile(q: float, df: int) -> float:
    """Upper quantile: the t with P(T <= t) = q, for 0.5 < q < 1 (bisection)."""
    lo, hi = 0.0, 1.0
    while 1.0 - 0.5 * t_two_sided_p(hi, df) < q:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 1.0 - 0.5 * t_two_sided_p(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------- data
def load(path: Path = DATA) -> dict:
    data = json.loads(Path(path).read_text())
    runs = {}
    for rec in data["runs"]:
        runs[(rec["model_key"], rec["run"])] = rec
        for split in ("test2048", "valid2048", "heldout1024", "calibration"):
            s = rec.get(split)
            if s and "window_nll_sum" in s:
                per = s["tokens_per_window"]
                nll = sum(s["window_nll_sum"]) / (per * len(s["window_nll_sum"]))
                if abs(nll - s["nll"]) > 1e-9 or len(s["window_nll_sum"]) != s["windows"]:
                    raise ValueError(f"{rec['model_key']}/{rec['run']}/{split}: window scores do not reproduce the stored NLL")
    data["index"] = runs
    return data


def run(data, model, name):
    return data["index"].get((model, name))


def ppl(rec, split="test2048"):
    return None if rec is None or split not in rec else math.exp(rec[split]["nll"])


BOOTSTRAP_RESAMPLES = 20_000
BOOTSTRAP_SEED = 20261216


def _percentile(sorted_values, q):
    """Linear-interpolation percentile (0 <= q <= 1) of an ascending list."""
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (pos - lo) * (sorted_values[hi] - sorted_values[lo])


def bootstrap_interval(d, x_run, y_run, split, k, level):
    """Percentile bootstrap of the mean window difference, simultaneous over k (deterministic)."""
    rng = random.Random(f"{BOOTSTRAP_SEED}:{x_run}:{y_run}:{split}")
    n = len(d)
    means = sorted(sum(rng.choices(d, k=n)) / n for _ in range(BOOTSTRAP_RESAMPLES))
    tail = (1.0 - level) / (2.0 * k)
    return [_percentile(means, tail), _percentile(means, 1.0 - tail)]


def paired(x: dict, y: dict, split: str, k: int = 1, level: float = 0.95, bootstrap: bool = False) -> dict:
    """x minus y over the windows of one split; simultaneous over k comparisons."""
    a, b = x[split], y[split]
    if a["windows"] != b["windows"] or a["tokens_per_window"] != b["tokens_per_window"]:
        raise ValueError("paired comparison needs the same windows")
    per = a["tokens_per_window"]
    d = [(u - v) / per for u, v in zip(a["window_nll_sum"], b["window_nll_sum"])]
    n = len(d)
    mean = sum(d) / n
    var = sum((z - mean) ** 2 for z in d) / (n - 1)
    se = math.sqrt(var / n)
    q = t_quantile(1.0 - (1.0 - level) / (2.0 * k), n - 1)
    t = mean / se if se > 0 else 0.0
    out = {"x": x["run"], "y": y["run"], "split": split, "windows": n, "nll_diff": mean, "se": se,
           "ci": [mean - q * se, mean + q * se], "family": k, "level": level, "t": t,
           "p": t_two_sided_p(t, n - 1) if se > 0 else 1.0,
           "ppl_diff": math.exp(a["nll"]) - math.exp(b["nll"]),
           "share_of_windows_x_worse": sum(z > 0 for z in d) / n}
    if bootstrap:
        out["bootstrap_ci"] = bootstrap_interval(d, x["run"], y["run"], split, k, level) if se > 0 else [mean, mean]
    return out


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


# --------------------------------------------------------------------------- analyses
def beta_rows(data, model):
    rows = {}
    for tag, margin in MARGINS:
        free = run(data, model, f"free-{tag}")
        arms = {b: run(data, model, f"{b}-{tag}") for b in BETAS}
        if free is None or any(v is None or "test2048" not in v for v in arms.values()):
            rows[tag] = {"margin": margin, "complete": False}
            continue
        test = {b: ppl(arms[b]) for b in BETAS}
        best = min(BETAS, key=lambda b: test[b])
        comps = [paired(free, arms[b], "test2048", k=3, bootstrap=True) for b in ("beta0", "beta025", "beta05")]
        for c, h in zip(comps, holm([c["p"] for c in comps])):
            c["holm_p"] = h
        b1 = arms["beta1"]
        validation = None
        if all("valid2048" in arms[b] for b in BETAS) and "valid2048" in free:
            valid = {b: arms[b]["valid2048"]["nll"] for b in BETAS}
            chosen = min(BETAS, key=lambda b: valid[b])
            validation = {"valid_ppl": {b: math.exp(v) for b, v in valid.items()}, "free_valid_ppl": ppl(free, "valid2048"),
                          "chosen": chosen, "free_minus_chosen": paired(free, arms[chosen], "test2048", bootstrap=True)}
        rows[tag] = {
            "margin": margin, "complete": True, "test_ppl": test, "free_ppl": ppl(free),
            "best_beta": best, "gap_to_best": ppl(free) - test[best],
            "free_minus_beta": {c["y"].split("-")[0]: c for c in comps},
            "beta1_minus_beta0": paired(b1, arms["beta0"], "test2048"),
            "beta1_equals_free": {"weights_identical": bool(b1.get("weights_sha256")) and b1.get("weights_sha256") == free.get("weights_sha256"),
                                  "max_window_nll_sum_diff": max(abs(u - v) for u, v in zip(b1["test2048"]["window_nll_sum"], free["test2048"]["window_nll_sum"]))},
            "validation": validation,
        }
    return rows


def margin_rows(data, model):
    out = {}
    for target in ("free",) + BETAS:
        x, y = run(data, model, f"{target}-m00"), run(data, model, f"{target}-m02")
        if x is None or y is None:
            continue
        out[target] = {"test": paired(x, y, "test2048", k=5, bootstrap=True),
                       "calibration": paired(x, y, "calibration", k=5) if "window_nll_sum" in x.get("calibration", {}) else None,
                       "m02": {"ppl": ppl(y), "quantize_s": y.get("quantize_wall_seconds"), "solver": y.get("solver"), "note": y.get("note")},
                       "m00": {"ppl": ppl(x), "quantize_s": x.get("quantize_wall_seconds"), "solver": x.get("solver"), "note": x.get("note")}}
    return out


CAUSAL = (("staged collection: beta 1 minus beta 0 (paired targets)", "D", "C"),
          ("block-wide collection: beta 1 minus beta 0", "B", "A"),
          ("block-wide collection: beta 0.25 minus beta 0", "hist025", "A"),
          ("beta 1: block-wide minus staged collection", "B", "D"),
          ("beta 0: block-wide minus staged collection", "A", "C"),
          ("earlier linear-attention order minus corrected order (staged, beta 1)", "G", "D"),
          ("residual-sum targets (beta-free) minus paired targets (staged, beta 1)", "free-m02", "D"),
          ("beta-free minus shared input (staged, beta 0)", "free-m02", "C"),
          ("beta-free minus shared input (block-wide, beta 0)", "free-m02", "A"),
          ("beta-free minus the earlier default (block-wide, beta 0.25)", "free-m02", "hist025"),
          ("beta-free minus RTN only", "free-m02", "rtn"))


def causal_rows(data, model):
    out = []
    for label, xa, ya in CAUSAL:
        x, y = run(data, model, xa), run(data, model, ya)
        if x is None or y is None or "window_nll_sum" not in x.get("heldout1024", {}) or "window_nll_sum" not in y.get("heldout1024", {}):
            continue
        out.append({"label": label, "x": xa, "y": ya, **paired(x, y, "heldout1024")})
    return out


def analyse(data):
    res = {}
    present = {k[0] for k in data["index"]}
    for model in [m for m in PRIMARY_MODELS if m in present] + sorted(present - set(PRIMARY_MODELS)):
        res[model] = {"beta": beta_rows(data, model), "margin": margin_rows(data, model), "causal": causal_rows(data, model)}
    return res


# --------------------------------------------------------------------------- Markdown
NAMES = {"qwen35-35b": "Qwen3.5-35B-A3B", "llama31-8b": "Llama-3.1-8B-Instruct", "qwen3-0.6b": "Qwen3-0.6B (debugging only)"}
TARGET = {"free": "beta-free (release)", "beta0": "β = 0", "beta025": "β = 0.25", "beta05": "β = 0.5", "beta1": "β = 1 (research build)"}


def f4(x):
    return "—" if x is None else f"{x:.4f}"


def ci(c):
    return f"[{c['ci'][0]:+.5f}, {c['ci'][1]:+.5f}]"


def bci(c):
    b = c.get("bootstrap_ci")
    return "—" if b is None else f"[{b[0]:+.5f}, {b[1]:+.5f}]"


def pfmt(p):
    return f"{p:.2g}" if p < 0.001 else f"{p:.3f}"


RUN_ORDER = ("rtn", "rtn-prod", "bf16", "A", "B", "hist025", "C", "D", "G", "free-m02", "free-m00",
             "beta0-m02", "beta025-m02", "beta05-m02", "beta1-m02", "beta0-m00", "beta025-m00", "beta05-m00", "beta1-m00")


def _runs(data, model):
    recs = [r for (m, _), r in data["index"].items() if m == model]
    rank = {n: i for i, n in enumerate(RUN_ORDER)}
    return sorted(recs, key=lambda r: (rank.get(r["run"], 99), r["run"]))


def _code(r):
    c = r.get("code") or {}
    commit = c.get("commit")
    if not commit:  # the original BF16 checkpoint: nothing was quantized
        return "—"
    if commit.startswith("release "):  # parity runs of the release repository: "release <sha>"
        out = f"release `{commit.split()[1][:7]}`"
    else:
        out = f"`{commit[:7]}`"
    if c.get("research_patch_sha256"):
        out += " + β patch"
    if c.get("local_edit"):
        out += " + order control"
    return out


# Rows of the main table (margin 0.2): run, objective, statistics collection.
MAIN_ROWS = (
    ("A", "shared input (β = 0)", "block-wide"),
    ("hist025", "mismatch-weighted, β = 0.25 (earlier default)", "block-wide"),
    ("B", "paired target `W X` (β = 1)", "block-wide"),
    ("C", "shared input (β = 0)", "staged"),
    ("D", "paired target `W X` (β = 1)", "staged"),
    ("beta0-m02", "shared input (β = 0)", "staged"),
    ("beta025-m02", "mismatch-weighted, β = 0.25", "staged"),
    ("beta05-m02", "mismatch-weighted, β = 0.5", "staged"),
    ("free-m02", "beta-free (release)", "staged"),
)
# Rows of the historical table (1,024-token windows): run, collection, target, beta.
HIST_ROWS = (
    ("rtn", "—", "— (RTN only)", "—"),
    ("A", "block-wide", "shared input `W U` at every linear", "0"),
    ("hist025", "block-wide", "`W[U + β(X − U)]` at every non-routed linear", "0.25"),
    ("B", "block-wide", "paired `W X` at every non-routed linear", "1"),
    ("C", "staged", "shared input `W U` at every linear", "0"),
    ("D", "staged", "paired `W X` at every non-routed linear", "1"),
    ("G", "staged, earlier linear-attention order", "paired `W X` at every non-routed linear", "1"),
    ("free-m02", "staged", "`W X` inside branches, residual sum at residual writers", "—"),
)


def _bold(text, on):
    return f"**{text}**" if on else text


def _baseline(data, model):
    """RTN-only reference: the release build's RTN run when present, else the earlier one."""
    return run(data, model, "rtn-prod") or run(data, model, "rtn")


def sections(data, res) -> dict:
    """Named Markdown tables: {key: (title, body)}."""
    S = {}

    L = ["| Model | Precision | Initializer | ReQuant objective | Statistics | Code | Baseline PPL ↓ | ReQuant PPL ↓ | ΔPPL ↓ | Relative Improvement |",
         "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for model in PRIMARY_MODELS:
        base = _baseline(data, model)
        if model not in res or base is None or "test2048" not in base:
            continue
        rows = [(r, obj, coll) for name, obj, coll in MAIN_ROWS if (r := run(data, model, name)) and "test2048" in r]
        best = min(ppl(r) for r, _, _ in rows)
        for r, obj, coll in rows:
            delta = ppl(r) - ppl(base)
            rel = -delta / ppl(base)
            flag = " (regression)" if delta > 0 else ""
            L.append(f"| {NAMES[model]} | W4A16 g128 | RTN | {obj} | {coll} | {_code(r)} | {ppl(base):.4f} | "
                     f"{_bold(f'{ppl(r):.4f}', ppl(r) == best)} | {delta:+.4f}{flag} | {100 * rel:+.2f}% |")
    S["main"] = ("Main results (margin 0.2, WikiText-2 test, 2,048-token windows)", "\n".join(L))

    L = ["| Model | Objective | Margin | PPL ↓ | Accepted Updates | Time (s) ↓ |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    short = {"free": "beta-free (release)", "beta0": "β = 0 (shared input)", "beta025": "β = 0.25", "beta05": "β = 0.5"}
    for model in PRIMARY_MODELS:
        for t in ("free", "beta0", "beta025", "beta05"):
            m = res.get(model, {}).get("margin", {}).get(t)
            if not m:
                continue
            for tag, margin in MARGINS:
                o, other = m[tag], m["m00" if tag == "m02" else "m02"]
                note = " †" if o["note"] else ""
                ppl_cell = _bold(f"{o['ppl']:.4f}", o["ppl"] < other["ppl"])
                time_cell = _bold(f"{o['quantize_s']:,.0f}", o["quantize_s"] < other["quantize_s"])
                L.append(f"| {NAMES[model]} | {short[t]} | {margin:.1f} | {ppl_cell} | {o['solver']['moves']:,} | {time_cell}{note} |")
    S["margin_summary"] = ("Margin 0.2 against margin 0.0 (README table)", "\n".join(L))

    for key, models in (("hist", list(res)), ("hist_primary", [m for m in PRIMARY_MODELS if m in res])):
        L = ["| Model | Run | Code | Statistics collection | Target | β | Test PPL, 1,024-token windows ↓ | Δ vs RTN |",
             "| --- | --- | --- | --- | --- | ---: | ---: | ---: |"]
        for model in models:
            rows = [(r, coll, tgt, b) for name, coll, tgt, b in HIST_ROWS if (r := run(data, model, name)) and "heldout1024" in r]
            if len(rows) < 3:
                continue
            rtn_ppl = ppl(run(data, model, "rtn"), "heldout1024")
            best = min(ppl(r, "heldout1024") for r, *_ in rows)
            for r, coll, tgt, b in rows:
                v = ppl(r, "heldout1024")
                delta = "—" if r["run"] == "rtn" else f"{v - rtn_ppl:+.4f}" + (" (regression)" if v > rtn_ppl else "")
                L.append(f"| {NAMES[model]} | `{r['run']}` | {_code(r)} | {coll} | {tgt} | {b} | {_bold(f'{v:.4f}', v == best)} | {delta} |")
        S[key] = ("Historical controls (test tokens in 1,024-token windows)", "\n".join(L))

    L = ["| Model | Run | Quantization wall time (s) | Solver (s) | Outside the solver (s) | Accepted updates | Peak allocated / reserved (MiB) | Checkpoint (bytes) |",
         "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for model in PRIMARY_MODELS:
        for name, label in (("rtn", "RTN only"), ("rtn-prod", "RTN only (release)"), ("hist025", "earlier default (β = 0.25, block-wide)"),
                            ("free-m02", "beta-free, margin 0.2"), ("free-m00", "beta-free, margin 0.0")):
            r = run(data, model, name)
            if r is None or r.get("quantize_wall_seconds") is None:
                continue
            q, s_, m = r["quantize_wall_seconds"], r.get("solver") or {}, r.get("peak_memory") or {}
            solve = s_.get("solve_seconds")
            mem = f"{m['torch_max_allocated_mib']:,} / {m['torch_max_reserved_mib']:,}" if "torch_max_allocated_mib" in m else "—"
            size = r.get("checkpoint_bytes")
            L.append(f"| {NAMES[model]} | {label} | {q:,.0f} | {'—' if solve is None else f'{solve:,.0f}'} | "
                     f"{'—' if solve is None else f'{q - solve:,.0f}'} | {s_['moves']:,} | {mem} | {'—' if size is None else f'{size:,}'} |"
                     if s_ else
                     f"| {NAMES[model]} | {label} | {q:,.0f} | — | — | — | {mem} | {'—' if size is None else f'{size:,}'} |")
    S["efficiency"] = ("Cost of refinement (one RTX 4090 per run)", "\n".join(L))

    L = ["| Model | Run | Code | What it is | Test PPL (2,048) | Test PPL (1,024) | Validation PPL |",
         "|---|---|---|---|---:|---:|---:|"]
    for model in res:
        for r in _runs(data, model):
            L.append(f"| {NAMES[model]} | `{r['run']}` | {_code(r)} | {r['label']} | {f4(ppl(r))} | {f4(ppl(r, 'heldout1024'))} | {f4(ppl(r, 'valid2048'))} |")
    S["runs"] = ("Runs and perplexity", "\n".join(L))

    L = ["| Model | Run | Quantization s | Solver s | Accepted updates | Steps | Largest step-budget fraction | Rows at budget | Summed row loss before → after | Peak torch allocated / reserved (MiB) | GPU memory polled / before the run (MiB) | Weights SHA-256 |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for model in res:
        for r in _runs(data, model):
            s_, m = r.get("solver") or {}, r.get("peak_memory") or {}
            q = r.get("quantize_wall_seconds")
            mem = f"{m['torch_max_allocated_mib']:,} / {m['torch_max_reserved_mib']:,}" if "torch_max_allocated_mib" in m else "—"
            dev = f"{m['device_polled_mib']:,} / {m.get('device_baseline_mib', 0):,}" if "device_polled_mib" in m else "—"
            note = " †" if r.get("note") else ""
            L.append(f"| {NAMES[model]} | `{r['run']}` | {'—' if q is None else f'{q:,.0f}'}{note} | "
                     + (f"{s_['solve_seconds']:,.1f} | {s_['moves']:,} | {s_['steps']:,} | {s_['max_step_fraction']:g} | {s_['rows_at_cap']:,} | "
                        f"{s_['row_loss_start']:,.6g} → {s_['row_loss_end']:,.6g}" if s_ else "— | — | — | — | — | —")
                     + f" | {mem} | {dev}{note} | {('`' + r['weights_sha256'][:12] + '`') if r.get('weights_sha256') else '—'} |")
    L.append("\n† shared its GPU with another job: its wall time and polled GPU memory are inflated. "
             "Summed row loss: the calibration objective summed over every refined row of the run (it depends on β, so compare it only within a β).")
    S["cost"] = ("Run time, solver totals and memory", "\n".join(L))

    L = ["| Model | Margin | β = 0 | β = 0.25 | β = 0.5 | β = 1 | Beta-free | Beta-free − best β |",
         "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for model in res:
        for tag, margin in MARGINS:
            r = res[model]["beta"][tag]
            if not r["complete"]:
                continue
            best = r["best_beta"]
            cells = [_bold(f4(r["test_ppl"][b]), b == best) for b in BETAS]
            L.append(f"| {NAMES[model]} | {margin:.1f} | " + " | ".join(cells) + f" | {f4(r['free_ppl'])} | {r['gap_to_best']:+.4f} (β = {BETA_VALUE[best]:g}) |")
    S["beta_ppl"] = ("Test perplexity at each β (2,048-token windows)", "\n".join(L))

    L = ["| Model | Margin | Against β | PPL diff | NLL diff | Simultaneous 95% t interval | Bootstrap interval | Holm p | Windows where beta-free is worse |",
         "|---|---:|---:|---:|---:|---|---|---:|---:|"]
    for model in res:
        for tag, margin in MARGINS:
            r = res[model]["beta"][tag]
            if r["complete"]:
                for b, c in r["free_minus_beta"].items():
                    L.append(f"| {NAMES[model]} | {margin:.1f} | {BETA_VALUE[b]:g} | {c['ppl_diff']:+.4f} | {c['nll_diff']:+.5f} | {ci(c)} | "
                             f"{bci(c)} | {pfmt(c['holm_p'])} | {100 * c['share_of_windows_x_worse']:.0f}% |")
    S["beta_paired"] = ("Beta-free minus β at a fixed margin (paired over test windows, family of three)", "\n".join(L))

    L = ["| Model | Margin | Validation PPL at β = 0 / 0.25 / 0.5 / 1 | Beta-free validation PPL | Chosen β | Test PPL diff (beta-free − chosen) | NLL diff, 95% t interval | Bootstrap interval |",
         "|---|---:|---|---:|---:|---:|---|---|"]
    for model in res:
        for tag, margin in MARGINS:
            r = res[model]["beta"][tag]
            if r["complete"] and r["validation"] is not None:
                v = r["validation"]
                c = v["free_minus_chosen"]
                L.append(f"| {NAMES[model]} | {margin:.1f} | " + " / ".join(f"{v['valid_ppl'][b]:.4f}" for b in BETAS)
                         + f" | {v['free_valid_ppl']:.4f} | {BETA_VALUE[v['chosen']]:g} | {c['ppl_diff']:+.4f} | {c['nll_diff']:+.5f} {ci(c)} | {bci(c)} |")
    S["beta_validation"] = ("β chosen on the validation split, compared once on test", "\n".join(L))

    L = ["| Model | Margin | Checkpoints identical (SHA-256 over every tensor) | Largest window NLL-sum difference | β = 1 minus β = 0: PPL, NLL [95%] |",
         "|---|---:|---|---:|---|"]
    for model in res:
        for tag, margin in MARGINS:
            r = res[model]["beta"][tag]
            if r["complete"]:
                e, c = r["beta1_equals_free"], r["beta1_minus_beta0"]
                L.append(f"| {NAMES[model]} | {margin:.1f} | {'yes' if e['weights_identical'] else 'NO'} | {e['max_window_nll_sum_diff']:g} | {c['ppl_diff']:+.4f}, {c['nll_diff']:+.5f} {ci(c)} |")
    S["beta_consistency"] = ("β = 1 of the research build against the release build", "\n".join(L))

    L = ["| Model | Target | Test PPL 0.2 → 0.0 | Test NLL diff, t interval | Bootstrap interval | Calibration NLL diff, t interval | Summed row loss after refinement 0.2 → 0.0 | Accepted updates 0.2 → 0.0 | Steps 0.2 → 0.0 | Solver s 0.2 → 0.0 | Quantization s 0.2 → 0.0 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for model in res:
        for t, m in res[model]["margin"].items():
            c, k = m["test"], m["calibration"]
            s2, s0 = m["m02"]["solver"] or {}, m["m00"]["solver"] or {}
            note = " †" if m["m02"]["note"] or m["m00"]["note"] else ""
            L.append(f"| {NAMES[model]} | {TARGET[t]} | {m['m02']['ppl']:.4f} → {m['m00']['ppl']:.4f} | {c['nll_diff']:+.5f} {ci(c)} | {bci(c)} | "
                     + (f"{k['nll_diff']:+.5f} {ci(k)}" if k else "—")
                     + f" | {s2.get('row_loss_end', 0):,.6g} → {s0.get('row_loss_end', 0):,.6g}"
                     + f" | {s2.get('moves', 0):,} → {s0.get('moves', 0):,} | {s2.get('steps', 0):,} → {s0.get('steps', 0):,}"
                     + f" | {s2.get('solve_seconds', 0):,.0f} → {s0.get('solve_seconds', 0):,.0f} | {m['m02']['quantize_s']:,.0f} → {m['m00']['quantize_s']:,.0f}{note} |")
    L.append("\nIntervals: simultaneous 95% over the five targets of a model. † The margin-0.2 run shared its GPU with another job; its wall time is not comparable.")
    S["margin"] = ("Margin 0.0 minus margin 0.2 at a fixed target", "\n".join(L))

    L = ["| Model | Comparison | NLL diff [95%] | PPL diff |", "|---|---|---|---:|"]
    for model in res:
        for c in res[model]["causal"]:
            L.append(f"| {NAMES[model]} | {c['label']} (`{c['x']}` − `{c['y']}`) | {c['nll_diff']:+.5f} {ci(c)} | {c['ppl_diff']:+.4f} |")
    S["causal"] = ("Historical and causal controls (test tokens in 1,024-token windows, 95%)", "\n".join(L))

    L = ["| Model | Margin | Release run | Development run | Checkpoints identical | Solver totals identical | Largest window NLL-sum difference |",
         "|---|---:|---|---|---|---|---:|"]
    for model in res:
        for tag, margin in MARGINS:
            x, y = run(data, model, f"rq-free-{tag}"), run(data, model, f"free-{tag}")
            if x is None or y is None:
                continue
            same = bool(x.get("weights_sha256")) and x.get("weights_sha256") == y.get("weights_sha256")
            keys = ("solves", "rows", "moves", "steps", "row_loss_start", "row_loss_end")
            solver_same = all((x.get("solver") or {}).get(k) == (y.get("solver") or {}).get(k) for k in keys)
            diff = max(abs(u - v) for u, v in zip(x["test2048"]["window_nll_sum"], y["test2048"]["window_nll_sum"]))
            L.append(f"| {NAMES[model]} | {margin:.1f} | {_code(x)} | {_code(y)} | {'yes' if same else 'NO'} (`{(x.get('weights_sha256') or '')[:12]}`) | "
                     f"{'yes' if solver_same else 'NO'} | {diff:g} |")
    if len(L) > 2:
        S["parity"] = ("Release parity on the debugging model", "\n".join(L))
    return S


def markdown(data, res) -> str:
    return "\n\n".join(f"### {t}\n\n{b}" for t, b in sections(data, res).values()) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=DATA, help="measurement file (default: %(default)s)")
    ap.add_argument("--json", type=Path, help="also write the computed statistics to this file")
    ap.add_argument("--section", help="print one table only: main, margin_summary, hist, hist_primary, efficiency, runs, "
                                      "cost, beta_ppl, beta_paired, beta_validation, beta_consistency, margin, causal or parity")
    a = ap.parse_args()
    data = load(a.data)
    res = analyse(data)
    if a.section:
        print(sections(data, res)[a.section][1])
    else:
        print(markdown(data, res), end="")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
