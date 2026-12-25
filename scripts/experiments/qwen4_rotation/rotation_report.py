"""Tables of the rotation study: rotation_report.py [OUT_DIR]   (reads the scores and block errors of ablation.json and controls.json, and layers.json of diag_rot.py)

rotation_results.csv                 every strategy on every set, with paired differences to R7 and to R0 (95 % Student intervals and paired bootstrap over windows)
layerwise_rotation_diagnostics.csv   per block: errors of single layers under each transform (diag_rot.py), and errors of the hidden states of each strategy
rotation_tables.md                   the tables of QWEN4_ROTATION_ABLATION.md
"""

import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from settings import HERE, RESULTS, WORK

out = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
POSITIONS, SEQ = 2047, 2048
plan, controls = (json.loads((HERE / name).read_text()) for name in ("ablation.json", "controls.json"))
plan["groups"] += controls["groups"]
runs, controls_out = WORK / plan["out"], WORK / controls["out"]
SETS = {
    "wt2_val": "WikiText-2 validation",
    "wt2_test": "WikiText-2 test",
    "ultrachat": "UltraChat",
    "numinamath": "NuminaMath",
}
MEANING = {
    "R0": "no rotation",
    "R1": "structured rotation of the stream (branch inputs and outputs)",
    "R2": "after the mixing (branch inputs)",
    "R3": "before the attention output projection",
    "R4": "before down_proj",
    "R5": "R2 + R4",
    "R6": "R2 + R3 + R4, random signs",
    "R7a": "R6 with fitted scales",
    "R7b": "R6 with mean subtracted",
    "R7": "R6 with fitted scales and mean subtracted",
    "F_split": "BF16, 4 instead of 2 windows per forward",
    "F_reround": "BF16, every weight rounded twice more",
    "F_R7": "R7's transforms, nothing quantized",
    "BF16": "original model",
}


# Scores of the same model from another evaluator stand in where chunk_eval.py has none: "R7_A16=/path/NAME.{set}.pt,R7_A4=...".
ELSEWHERE = dict(pair.split("=", 1) for pair in os.environ.get("QWEN4_OTHER_SCORES", "").split(",") if pair)


# The unquantized models (F_...) are scored on the first windows of the validation set only.
def score(s, name):
    path = (controls_out if s.startswith("F_") else runs) / "scores" / f"{s}.{name}.pt"
    other = Path(ELSEWHERE[s].format(set=name)) if s in ELSEWHERE else path
    return path if path.exists() or not other.exists() else other


def load(s, name):
    return torch.load(score(s, name))["windows"].numpy()


def interval(d):
    m, h = d.mean(), stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    rng = np.random.default_rng(0)
    b = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return m, m - h, m + h, *np.quantile(b, [0.025, 0.975])


def split(stream):
    group = next((g["name"] for g in plan["groups"] if stream in g["streams"]), stream)
    return group, next((g["streams"][stream] for g in plan["groups"] if stream in g["streams"]), 16)


streams = ["BF16", *(s for g in plan["groups"] for s in g["streams"])]
order = ["BF16", "R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7a", "R7b", "R7", "F_split", "F_reround", "F_R7"]
streams.sort(key=lambda s: (order.index(split(s)[0]), -split(s)[1]))
out.mkdir(parents=True, exist_ok=True)
lines = []

# -- scores ---------------------------------------------------------------------------------------------------------------------------------------------
rows, found = [], {}
for name in plan["sets"]:
    for s in streams:
        if not score(s, name).exists():
            continue
        w = load(s, name)
        group, bits = split(s)
        n = len(w)
        r = {
            "set": name,
            "strategy": group,
            "meaning": MEANING[group],
            "weight_bits": 16 if group == "BF16" or group.startswith("F_") else 4,
            "activation_bits": bits,
            "windows": n,
            "ppl": math.exp(w[:, 0].sum() / n / POSITIONS),
            "nll": w[:, 0].sum() / n / POSITIONS,
            "kl": w[:, 1].sum() / n / POSITIONS,
            "kl20": w[:, 2].sum() / n / SEQ,
            "top1_agreement": 100 * w[:, 3].sum() / n / POSITIONS if group != "BF16" else 100.0,
            "top1_accuracy": 100 * w[:, 4].sum() / n / POSITIONS,
            "scored_by": "chunk_eval.py" if score(s, name).is_relative_to(WORK) else "other evaluator",
        }
        for ref in ("R7", "R0"):
            other = f"{ref}_A{bits}"
            if group in ("BF16", ref) or group.startswith("F_") or not score(other, name).exists():
                continue
            v = load(other, name)
            for label, c in (("nll", 0), ("kl", 1)):
                for part, value in zip(
                    ("", "_low", "_high", "_boot_low", "_boot_high"), interval((w[:, c] - v[:, c]) / POSITIONS)
                ):
                    r[f"d_{label}_vs_{ref}{part}"] = value
        rows.append(r)
        found[name, s] = r
fields = list(dict.fromkeys(k for r in rows for k in r))
with open(out / "rotation_results.csv", "w", newline="") as f:
    t = csv.DictWriter(f, fields, lineterminator="\n")
    t.writeheader()
    t.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def cell(r, label, ref="R7"):
    return (
        "–"
        if f"d_{label}_vs_{ref}" not in r
        else f"{r[f'd_{label}_vs_{ref}']:+.4f} [{r[f'd_{label}_vs_{ref}_low']:+.4f}, {r[f'd_{label}_vs_{ref}_high']:+.4f}]"
    )


for name in plan["sets"]:
    here = [r for r in rows if r["set"] == name]
    if len(here) < 2:
        continue
    for bits in (16, 4):
        lines += [
            f"**{SETS[name]}, {here[0]['windows']} windows, W4A{bits}** (BF16: PPL {here[0]['ppl']:.4f})",
            "",
            "| | Strategy | PPL | KL | KL@20 | top-1 | ΔNLL to R7 | ΔKL to R7 |",
            "|---|---|---:|---:|---:|---:|---|---|",
        ]
        lines += [
            f"| {r['strategy']} | {r['meaning']} | {r['ppl']:.4f} | {r['kl']:.4f} | {r['kl20']:.4f} | {r['top1_agreement']:.2f} | {cell(r, 'nll')} | {cell(r, 'kl')} |"
            for r in here
            if r["weight_bits"] == 4 and r["activation_bits"] == bits
        ] + [""]
    controls = [r for r in here if r["strategy"].startswith("F_")]
    if controls:
        n = controls[0]["windows"]
        original = math.exp(load("BF16", name)[:n, 0].sum() / n / POSITIONS)

        def noise(s, c):
            return "{:+.4f} [{:+.4f}, {:+.4f}]".format(
                *interval((load(s, name)[:, c] - load("F_reround", name)[:, c]) / POSITIONS)[:3]
            )

        lines += [
            f"**{SETS[name]}, first {n} windows, not quantized** (original model: PPL {original:.4f})",
            "",
            "| Control | PPL | KL | KL@20 | top-1 | ΔNLL to rounding | ΔKL to rounding |",
            "|---|---:|---:|---:|---:|---|---|",
        ]
        lines += [
            f"| {r['meaning']} | {r['ppl']:.4f} | {r['kl']:.4f} | {r['kl20']:.4f} | {r['top1_agreement']:.2f} | {'–' if r['strategy'] == 'F_reround' else noise(r['strategy'], 0)} | {'–' if r['strategy'] == 'F_reround' else noise(r['strategy'], 1)} |"
            for r in controls
        ] + [""]

# -- hidden states --------------------------------------------------------------------------------------------------------------------------------------------
layer = []


def add(block, kind, what, where, transform, metric, value):
    return layer.append((block, kind, what, where, transform, metric, value))


diag = json.loads((RESULTS / "layers.json").read_text())
kinds = {b["block"]: b["type"] for b in diag}
states = {}
for s in streams:
    f = (controls_out if s.startswith("F_") else runs) / "blocks" / f"{s}_00.pt"
    if not f.exists():
        continue
    group, bits = split(s)
    blocks = torch.load(f)
    for i, e in blocks.items():
        error, norm = e["error"].double(), e["norm"].double()
        values = {
            "state_error": float((error.sum() / norm.sum()).sqrt()),
            "state_error_median_token": float((error / norm).sqrt().median()),
            "direction_error": float(e["direction"].double().mean()),
            "routing_agreement": float(e["shared"].double().mean() / 8),
        }
        states[s, i] = values
        for metric, value in values.items():
            add(i, kinds[i], "stream after the block", "16 validation windows", f"{group} A{bits}", metric, value)
marks = [0, 9, 19, 29, 39]
have = [s for s in streams if (s, 39) in states]
lines += [
    "**Relative error of the stream after block n** (16 validation windows)",
    "",
    "| Strategy | " + " | ".join(str(m + 1) for m in marks) + " | routing agreement, mean |",
    "|---|" + "---:|" * (len(marks) + 1),
]
lines += [
    f"| {split(s)[0]}{'' if split(s)[0].startswith('F_') else f' A{split(s)[1]}'} | "
    + " | ".join(f"{states[s, m]['state_error']:.4f}" for m in marks)
    + f" | {100 * np.mean([states[s, i]['routing_agreement'] for i in range(40)]):.1f} |"
    for s in have
] + [""]

# -- single layers -----------------------------------------------------------------------------------------------------------------------------------------------
SITE = {
    "z_attn": "attention input",
    "attn_out": "attention output",
    "z_mlp": "MLP input",
    "z_mlp_shared": "MLP input",
    "u_shared": "u of the shared expert",
    "shared_u": "u of the shared expert",
}
TRANSFORM = {"none": "none", "had": "Hadamard", "hads": "Hadamard with signs", "eq": "Hadamard with fitted scales"}


def mean(v):
    return float(np.exp(np.mean(np.log(np.maximum(v, 1e-30)))))


pool = {}


def record(block, site, measured):
    for t, label in TRANSFORM.items():
        if t not in measured:
            continue
        m = measured[t]
        for metric, key in (("activation_error_4bit", "a4"), ("peak_over_rms", "peak"), ("kurtosis", "kurt")):
            add(block["block"], block["type"], site, "", label, metric, m[key])
            pool.setdefault((site, "", label, metric), []).append(m[key])
        for reader, w in m["w"].items():
            for metric, key in (
                ("weight_error_4bit", "w4"),
                ("output_error_w4", "out_w"),
                ("output_error_a4", "out_a"),
                ("output_error_w4a4", "out_wa"),
            ):
                add(block["block"], block["type"], site, reader, label, metric, w[key])
                pool.setdefault((site, reader, label, metric), []).append(w[key])


for block in diag:
    for site, v in block["sites"].items():
        record(block, SITE.get(site, site), v["measured"])
    for site, experts in block["experts"].items():  # a sample of the routed experts: geometric means over them
        items = [v["measured"] for v in experts.values() if "measured" in v]
        if not items:
            continue
        joined = {
            t: {
                **{k: mean([m[t][k] for m in items]) for k in ("a4", "peak", "kurt")},
                "w": {
                    r: {k: mean([m[t]["w"][r][k] for m in items]) for k in ("w4", "out_w", "out_a", "out_wa")}
                    for r in items[0][t]["w"]
                },
            }
            for t in TRANSFORM
            if t in items[0]
        }
        record(block, f"{site} of the routed experts", joined)
with open(out / "layerwise_rotation_diagnostics.csv", "w", newline="") as f:
    t = csv.writer(f, lineterminator="\n")
    t.writerow(["block", "attention", "site", "reader", "transform", "metric", "value"])
    t.writerows((*r[:-1], f"{r[-1]:.6g}") for r in layer)
lines += [
    "**Single layers, 40 blocks, held-out tokens** (geometric means; activation error 4 bit asymmetric, relative energy; output error of the layer, relative energy)",
    "",
    "| Input | A4 error: none → signs → scales | peak / rms | Reader | output error W4: none → signs → scales | output error W4+A4 |",
    "|---|---|---|---|---|---|",
]


def three(site, reader, metric, digits=4):
    return " → ".join(
        f"{mean(pool[site, reader, TRANSFORM[t], metric]):.{digits}f}"
        for t in ("none", "hads", "eq")
        if (site, reader, TRANSFORM[t], metric) in pool
    )


seen = set()
for site, reader, label, metric in sorted(pool, key=lambda k: list(dict.fromkeys(s for s, *_ in pool)).index(k[0])):
    if reader and metric == "output_error_w4a4" and (site, reader) not in seen:
        first = not any(s == site for s, _ in seen)
        seen.add((site, reader))
        lines.append(
            f"| {site if first else ''} | {three(site, '', 'activation_error_4bit') if first else ''} | {three(site, '', 'peak_over_rms', 1) if first else ''} | `{reader}` | {three(site, reader, 'output_error_w4')} | {three(site, reader, 'output_error_w4a4')} |"
        )
(out / "rotation_tables.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(len(rows), "scores,", len(layer), "diagnostic rows")
