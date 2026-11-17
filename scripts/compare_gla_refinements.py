#!/usr/bin/env python
"""Compare two GLA Q/K refinements of the same start, e.g. a 1-GPU run against a 4-GPU data-parallel run.

  python scripts/compare_gla_refinements.py --reference RUN/state_1gpu --candidate RUN/state_4gpu \\
      [--reference-eval RUN/eval/state_1gpu.json --candidate-eval RUN/eval/state_4gpu.json] [--output cmp.json]

Both directories are outputs of ``scripts/refine_gla_checkpoint.py``. The script

* checks that both runs used the same mode, start checkpoint (``source_sha256``), global calibration windows
  (``calibration_sha256``, ``calibration_tokens``) and settings;
* counts the q/k codes that differ (both checkpoints keep the start's fixed grids, so equal stored weights
  are equal codes), per layer and in total;
* lists per layer the code changes and the calibration readout / post-norm / state errors of both runs;
* reports runtime (refinement, end-to-end, wall) and peak memory per GPU (max over ranks) of both runs, and
  ``rank_code_mismatches`` of a data-parallel run;
* with the eval JSONs of ``scripts/eval_gla_checkpoint.py``: WikiText-2 PPL and the held-out state / readout
  errors side by side.

Exit status 1 when the runs do not share their start, calibration windows or settings.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auto_quant.calibration.qk_refinement import load_checkpoint_tensors  # noqa: E402

#: Settings that may differ between the compared runs without changing the problem.
FREE_SETTINGS = ("solver_dtype",)
EVAL_KEYS = ("wikitext2_ppl", "heldout_state_mse", "heldout_state_relative_error",
             "heldout_head_output_relative_error", "heldout_postnorm_readout_relative_error",
             "heldout_attention_output_relative_error")
#: Refined projections (v_proj too with --order kvq).
QK = re.compile(r"\.(\d+)\.attn\.([qkv])_proj\.weight$")


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def _runtime(record):
    dp = record.get("data_parallel") or {}
    gib = 1024 ** 3

    def mem(key, fallback=None):
        value = dp.get(key, record.get(fallback) if fallback else None)
        return None if value is None else value / gib

    return dict(
        world_size=dp.get("world_size", 1), backend=dp.get("backend"), device=record.get("device"),
        hardware=(record.get("runtime") or {}).get("hardware"),
        refinement_s=dp.get("max_refinement_s", record.get("refinement_s")),
        end_to_end_s=dp.get("max_end_to_end_s", record.get("end_to_end_s")),
        wall_s=dp.get("max_wall_s"),
        peak_allocated_gib_per_gpu=mem("max_peak_allocated_bytes", "peak_allocated_bytes"),
        peak_reserved_gib_per_gpu=mem("max_peak_reserved_bytes"),
        rank_code_mismatches=dp.get("rank_code_mismatches"),
        ranks=dp.get("ranks"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, help="refined checkpoint directory (e.g. the 1-GPU run)")
    parser.add_argument("--candidate", required=True, help="refined checkpoint directory (e.g. the 4-GPU run)")
    parser.add_argument("--reference-eval", default=None)
    parser.add_argument("--candidate-eval", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    runs = {name: _load(os.path.join(path, "gla_qk_refinement.json"))
            for name, path in (("reference", args.reference), ("candidate", args.candidate))}
    ref, cand = runs["reference"], runs["candidate"]
    problems = []
    for key in ("mode", "source_sha256", "calibration_sha256", "calibration_tokens", "layers_refined"):
        if ref.get(key) != cand.get(key):
            problems.append(f"{key}: {ref.get(key)!r} != {cand.get(key)!r}")
    for key in sorted(set(ref["settings"]) | set(cand["settings"])):
        if key not in FREE_SETTINGS and ref["settings"].get(key) != cand["settings"].get(key):
            problems.append(f"settings.{key}: {ref['settings'].get(key)!r} != {cand['settings'].get(key)!r}")

    weights = {name: load_checkpoint_tensors(path) for name, path in
               (("reference", args.reference), ("candidate", args.candidate))}
    per_layer, total, differ = {}, 0, 0
    for key, a in weights["reference"].items():
        match = QK.search(key)
        if match is None:
            continue
        b = weights["candidate"][key]
        n = int((a != b).sum())
        layer, side = int(match.group(1)), match.group(2)
        per_layer.setdefault(layer, {})[f"{side}_codes_differ"] = n
        per_layer[layer][f"{side}_codes"] = a.numel()
        total, differ = total + a.numel(), differ + n
    others = [k for k in weights["reference"] if QK.search(k) is None
              and not weights["reference"][k].equal(weights["candidate"][k])]
    if others:
        problems.append(f"{len(others)} non-q/k tensors differ, e.g. {others[0]}")

    rows, worst = [], {}
    for lr, lc in zip(ref["per_layer"], cand["per_layer"]):
        row = dict(layer=lr["layer"], **per_layer.get(lr["layer"], {}))
        for key in ("calib_readout_mse_before", "calib_readout_mse_after", "calib_postnorm_relative_error_before",
                    "calib_postnorm_relative_error_after", "calib_state_mse_before", "calib_state_mse_after"):
            if key in lr and key in lc:
                row[key] = (lr[key], lc[key])
                worst[key] = max(worst.get(key, 0.0), _rel(lr[key], lc[key]))
        row["code_changes"] = (lr["code_changes"], lc["code_changes"])
        rows.append(row)

    summary = dict(
        problems=problems,
        codes_compared=total, codes_differ=differ, codes_identical_fraction=1 - differ / max(total, 1),
        max_relative_difference=worst,
        code_changes={name: {s: sum(layer["code_changes"].get(s, 0) for layer in run["per_layer"]) for s in "qk"}
                      for name, run in runs.items()},
        runtime={name: _runtime(run) for name, run in runs.items()},
        per_layer=rows,
    )
    evals = {name: _load(path) for name, path in (("reference", args.reference_eval),
                                                  ("candidate", args.candidate_eval)) if path}
    if evals:
        summary["eval"] = {name: {k: e.get(k) for k in EVAL_KEYS + ("heldout_windows_sha256",)}
                           for name, e in evals.items()}

    print(f"mode {ref['mode']} | start {ref['source_sha256'][:12]} | calibration {ref['calibration_sha256'][:12]} "
          f"({ref['calibration_tokens']} tokens)")
    print("problems: " + ("; ".join(problems) if problems else "none (same start, calibration windows, settings)"))
    print(f"q/k codes identical: {total - differ} / {total} ({summary['codes_identical_fraction']:.6f}); "
          f"differing: {differ}")
    print("max relative difference over layers: " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    print(f"\n{'run':10s} {'GPUs':>4s} {'refine s':>9s} {'end-to-end s':>13s} {'wall s':>8s} "
          f"{'peak alloc GiB/GPU':>19s} {'peak reserved GiB/GPU':>22s} {'code changes q/k':>17s} {'rank mismatches':>16s}")
    for name, rt in summary["runtime"].items():
        cc = summary["code_changes"][name]

        def fmt(value, spec):
            return format(value, spec) if value is not None else "-".rjust(int(re.match(r"\d*", spec).group() or 0))

        print(f"{name:10s} {rt['world_size']:4d} {fmt(rt['refinement_s'], '9.1f')} {fmt(rt['end_to_end_s'], '13.1f')} "
              f"{fmt(rt['wall_s'], '8.1f')} {fmt(rt['peak_allocated_gib_per_gpu'], '19.2f')} "
              f"{fmt(rt['peak_reserved_gib_per_gpu'], '22.2f')} {cc['q']:>8d}/{cc['k']:<8d} "
              f"{fmt(rt['rank_code_mismatches'], '16d')}")
    if evals:
        print(f"\n{'run':10s} " + " ".join(f"{k:>24s}" for k in EVAL_KEYS))
        for name, e in summary["eval"].items():
            print(f"{name:10s} " + " ".join(f"{e[k]:24.6e}" if e.get(k) is not None else f"{'-':>24s}"
                                             for k in EVAL_KEYS))
        if len(evals) == 2 and evals["reference"].get("heldout_windows_sha256") != \
                evals["candidate"].get("heldout_windows_sha256"):
            print("WARNING: the two evaluations used different held-out windows")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
