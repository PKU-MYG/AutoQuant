#!/usr/bin/env python3
"""Weight outlier stats for Qwen3.5 linear_attn vs full_attn projections."""

from __future__ import annotations

import argparse
import json
import re
import statistics as S
from collections import defaultdict

import torch
from safetensors import safe_open


PROJ_RE = re.compile(
    r"model\.language_model\.layers\.(\d+)\."
    r"(linear_attn\.(?:in_proj_[a-z]+|out_proj)|self_attn\.(?:q|k|v|o)_proj)\.weight$"
)


def tensor_stats(W: torch.Tensor) -> dict:
    absW = W.abs()
    flat = absW.flatten()
    g_max = flat.max().item()
    g_mean = flat.mean().item()
    g_median = flat.median().item()
    g_std = flat.std().item()
    g_p99 = torch.quantile(flat, 0.99).item()
    thr6 = g_mean + 6 * g_std
    frac_6sigma = (flat > thr6).float().mean().item()
    if g_std > 0:
        z = (W - W.mean()) / g_std
        kurt = (z.pow(4).mean() - 3).item()
    else:
        kurt = 0.0
    row_max = absW.max(dim=1).values
    row_med = absW.median(dim=1).values.clamp(min=1e-12)
    row_ratio = row_max / row_med
    return {
        "shape": tuple(W.shape),
        "max": g_max,
        "mean_abs": g_mean,
        "median_abs": g_median,
        "p99_abs": g_p99,
        "max/median": g_max / max(g_median, 1e-12),
        "p99/median": g_p99 / max(g_median, 1e-12),
        "frac_>6sigma": frac_6sigma,
        "kurtosis": kurt,
        "chan_ratio_p95": torch.quantile(row_ratio, 0.95).item(),
        "chan_ratio_max": row_ratio.max().item(),
        "frac_chan_ratio>20": (row_ratio > 20).float().mean().item(),
    }


def load_tensors(model_dir: str, key_filter) -> dict[str, torch.Tensor]:
    idx = json.load(open(f"{model_dir}/model.safetensors.index.json"))
    wm = idx["weight_map"]
    shard_keys: dict[str, list[str]] = defaultdict(list)
    for k, shard in wm.items():
        if key_filter(k):
            shard_keys[shard].append(k)
    out: dict[str, torch.Tensor] = {}
    for shard, keys in shard_keys.items():
        with safe_open(f"{model_dir}/{shard}", framework="pt", device="cpu") as f:
            for k in keys:
                if k in f.keys():
                    out[k] = f.get_tensor(k).float()
    return out


def summarize_module(name: str, stats: list[dict]) -> None:
    keys = [
        "max", "mean_abs", "median_abs", "p99_abs", "max/median", "p99/median",
        "frac_>6sigma", "kurtosis", "chan_ratio_p95", "chan_ratio_max",
        "frac_chan_ratio>20",
    ]
    print(f"\n=== {name} (n={len(stats)}) ===")
    print(f"  shape example: {stats[0]['shape']}")
    for k in keys:
        vals = [s[k] for s in stats]
        print(f"  {k:22s}: mean={S.fmean(vals):.4g}  median={S.median(vals):.4g}  max={max(vals):.4g}")


def pool(stats: list[dict]) -> dict:
    return {
        "n_tensors": len(stats),
        "max_abs_mean": S.fmean(s["max"] for s in stats),
        "max_abs_max": max(s["max"] for s in stats),
        "max/median_mean": S.fmean(s["max/median"] for s in stats),
        "p99/median_mean": S.fmean(s["p99/median"] for s in stats),
        "frac_6sigma_mean": S.fmean(s["frac_>6sigma"] for s in stats),
        "kurtosis_mean": S.fmean(s["kurtosis"] for s in stats),
        "chan_ratio_p95_mean": S.fmean(s["chan_ratio_p95"] for s in stats),
        "frac_hot_chan_mean": S.fmean(s["frac_chan_ratio>20"] for s in stats),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        default="/home/mayongge/models/Qwen3.5-35B-A3B",
    )
    args = parser.parse_args()

    tensors = load_tensors(args.model_dir, lambda k: PROJ_RE.match(k) is not None)
    print(f"Loaded {len(tensors)} projection weight tensors from {args.model_dir}")

    agg: dict[str, list[dict]] = defaultdict(list)
    for name, W in sorted(tensors.items()):
        mod = PROJ_RE.match(name).group(2)
        st = tensor_stats(W)
        st["layer"] = int(PROJ_RE.match(name).group(1))
        agg[mod].append(st)

    for gname, prefix in [("LINEAR ATTENTION", "linear_attn"), ("FULL ATTENTION", "self_attn")]:
        print("\n" + "=" * 60)
        print(gname)
        print("=" * 60)
        for mod in sorted(k for k in agg if k.startswith(prefix)):
            summarize_module(mod, agg[mod])

    lin_stats = [s for m in agg for s in agg[m] if m.startswith("linear_attn")]
    full_stats = [s for m in agg for s in agg[m] if m.startswith("self_attn")]
    print("\n" + "=" * 60)
    print("POOLED COMPARISON")
    print("=" * 60)
    for label, d in [("linear_attn (all proj)", pool(lin_stats)), ("full_attn (all proj)", pool(full_stats))]:
        print(f"\n{label}:")
        for k, v in d.items():
            print(f"  {k}: {v:.4g}" if isinstance(v, float) else f"  {k}: {v}")

    print("\nTOP-10 by max/median:")
    ranked = sorted(
        [(n, tensor_stats(tensors[n])["max/median"]) for n in tensors],
        key=lambda x: -x[1],
    )
    for name, score in ranked[:10]:
        s = tensor_stats(tensors[name])
        short = name.split("layers.")[1]
        print(f"  {score:7.1f}x  {short}  max={s['max']:.4g}")


if __name__ == "__main__":
    main()
