"""WORK/results/equivalence.json -> WORK/results/numerical_equivalence.csv (one line per measured quantity and pair) and a summary."""

import csv
import json

from settings import RESULTS

d = json.loads((RESULTS / "equivalence.json").read_text())
rows = []


def add(level, block, kind, item, pair, m):
    if not isinstance(m, dict):
        m = {"value": m}
    rows.append(
        {
            "level": level,
            "block": block,
            "block_type": kind,
            "item": item,
            "compared": pair,
            "max_abs_error": m.get("max_abs"),
            "relative_l2_error": m.get("rel_l2"),
            "cosine": None if m.get("one_minus_cos") is None else 1 - m["one_minus_cos"],
            "one_minus_cosine": m.get("one_minus_cos"),
            "bits_equal": m.get("equal"),
            "kl": m.get("kl"),
            "top1_agreement": m.get("top1"),
            "router_top8_agreement": m.get("top8", m.get("overlap")),
            "value": m.get("value"),
        }
    )


def leaf(x):
    return isinstance(x, dict) and any(isinstance(v, (int, float, bool)) for v in x.values())


LEVEL = {
    "linears": "1 linear",
    "modules": "2-4 module",
    "stream": "6 consecutive blocks",
    "routing": "3 routing",
    "gates": "4 gates",
    "decode": "8 decoding",
}


def level_of(section, item):
    if section != "modules":
        return LEVEL[section]
    if "attn" in item and "hyper" not in item:
        return "2 attention"
    if "hyper" in item or "inject" in item:
        return "4 hyper-connection"
    if "expert" in item or item.startswith("mlp"):
        return "3 experts"
    if "block" in item:
        return "5 block"
    return "2-4 module"


def walk(section, block, kind, item, x):
    if leaf(x):  # a record of one pair, or numbers per pair
        if "rel_l2" in x or "kl" in x:
            return add(
                level_of(section, item[0] if item else section),
                block,
                kind,
                ".".join(item[:-1]) or section,
                item[-1] if item else "",
                x,
            )
        for k, v in x.items():
            add(level_of(section, item[0] if item else section), block, kind, ".".join(item) or section, k, v)
        return
    if isinstance(x, dict):
        for k, v in x.items():
            walk(section, block, kind, item + [k], v)


for b, r in d["blocks"].items():
    for section in ("linears", "modules", "stream", "routing", "gates", "decode"):
        walk(section, int(b), r["type"], [], r.get(section, {}))
for pair, m in d["logits"].items():
    add("7 logits", "", "", "logits", pair, m)
for name, m in d["scores"].items():
    add("7 perplexity", "", "", "ppl", name, m["ppl"])
for name, m in d["scores"].items():
    add("7 perplexity", "", "", "nll", name, m["nll"])
for pair, m in d["decode_logits"].items():
    add("8 decoding", "", "", "logits", pair, m)
with open(RESULTS / "numerical_equivalence.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print(len(rows), "rows")
worst = {}
for r in rows:
    if r["relative_l2_error"] is None:
        continue
    key = (r["level"], r["compared"])
    v = r["relative_l2_error"]
    if key not in worst or v > worst[key][0]:
        worst[key] = (v, r["block"], r["item"])
for key in sorted(worst):
    print(f"{key[0]:22s} {key[1]:36s} worst rel L2 {worst[key][0]:.2e}  block {worst[key][1]} {worst[key][2]}")
