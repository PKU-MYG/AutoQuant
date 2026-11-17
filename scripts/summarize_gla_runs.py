#!/usr/bin/env python
"""Side-by-side table of GLA refinements of one start checkpoint (held-out MSEs, refinement time, PPL).

  python scripts/summarize_gla_runs.py --start-eval RUN/eval/start.json \\
      --run independent_kvq RUN/independent_kvq RUN/eval/independent_kvq.json \\
      --run readout_kq RUN/readout_kq RUN/eval/readout_kq.json \\
      --run readout_kvq RUN/readout_kvq RUN/eval/readout_kvq.json [--output RUN/summary.json]

Each ``--run NAME DIR EVAL`` is an output directory of ``scripts/refine_gla_checkpoint.py`` (its
``gla_qk_refinement.json``) and the ``scripts/eval_gla_checkpoint.py`` JSON of that directory.
``--start-eval`` (optional) is the evaluation of the unrefined start checkpoint.

The table lists per run: mode, order, code changes per projection, refinement time (``refinement_s``,
which excludes the shared stream capture / propagation and all measurements), the held-out head-readout
MSE before the per-head RMSNorm (``heldout_head_output_mse``), the MSE and relative error after it
(``heldout_postnorm_readout_mse``, ``heldout_postnorm_readout_relative_error``) and WikiText-2 PPL.

Checks (exit status 1 if any fails): every run refined the same start (``source_sha256``) on the same
calibration windows (``calibration_sha256``, tokens, seed, sample count, length, dataset) and layers;
every evaluation used the same held-out windows, PPL length, split and window count; each evaluation is
of its run's output checkpoint (``sha256 == output_sha256``) and the start evaluation of the start.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

CALIBRATION_KEYS = ("source_sha256", "calibration_sha256", "calibration_tokens", "layers_refined")
CALIBRATION_SETTINGS = ("seed", "nsamples", "seqlen", "dataset", "calibration_file")
EVAL_MATCH = ("heldout_windows_sha256", "seq_len", "split", "max_batches")


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _fmt(value, spec):
    return "-" if value is None else format(value, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", nargs=3, action="append", required=True, metavar=("NAME", "DIR", "EVAL"),
                        help="run name, refined checkpoint directory, its eval_gla_checkpoint.py JSON")
    parser.add_argument("--start-eval", default=None, help="eval_gla_checkpoint.py JSON of the start checkpoint")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    runs = []
    for name, path, eval_path in args.run:
        refine = _load(os.path.join(path, "gla_qk_refinement.json"))
        runs.append(dict(name=name, dir=path, refine=refine, eval=_load(eval_path)))
    start = _load(args.start_eval) if args.start_eval else None

    problems = []
    first = runs[0]["refine"]
    for run in runs[1:]:
        ref = run["refine"]
        for key in CALIBRATION_KEYS:
            if ref.get(key) != first.get(key):
                problems.append(f"{run['name']}: {key} {ref.get(key)!r} != {first.get(key)!r} ({runs[0]['name']})")
        for key in CALIBRATION_SETTINGS:
            if ref["settings"].get(key) != first["settings"].get(key):
                problems.append(f"{run['name']}: settings.{key} {ref['settings'].get(key)!r} != "
                                f"{first['settings'].get(key)!r} ({runs[0]['name']})")
    evals = [(run["name"], run["eval"]) for run in runs] + ([("start", start)] if start else [])
    for name, ev in evals[1:]:
        for key in EVAL_MATCH:
            if ev.get(key) != evals[0][1].get(key):
                problems.append(f"eval {name}: {key} {ev.get(key)!r} != {evals[0][1].get(key)!r} ({evals[0][0]})")
    for run in runs:
        if run["eval"].get("sha256") != run["refine"].get("output_sha256"):
            problems.append(f"eval {run['name']}: checkpoint sha256 {run['eval'].get('sha256')!r} is not the run's "
                            f"output {run['refine'].get('output_sha256')!r}")
    if start is not None and start.get("sha256") != first.get("source_sha256"):
        problems.append(f"start eval: checkpoint sha256 {start.get('sha256')!r} is not the runs' start "
                        f"{first.get('source_sha256')!r}")

    rows = []
    if start is not None:
        rows.append(dict(run="start", mode="-", order="-", code_changes={}, refinement_s=None,
                         **{k: start.get(k) for k in ("heldout_head_output_mse", "heldout_postnorm_readout_mse",
                                                      "heldout_postnorm_readout_relative_error", "wikitext2_ppl")}))
    for run in runs:
        ref, ev = run["refine"], run["eval"]
        sides = list(ref["per_layer"][0]["code_changes"])
        rows.append(dict(
            run=run["name"], mode=ref["mode"], order=ref["settings"].get("order"),
            code_changes={s: sum(layer["code_changes"][s] for layer in ref["per_layer"]) for s in sides},
            refinement_s=ref.get("refinement_s"), refinement_breakdown_s=ref.get("refinement_breakdown_s"),
            **{k: ev.get(k) for k in ("heldout_head_output_mse", "heldout_postnorm_readout_mse",
                                      "heldout_postnorm_readout_relative_error", "wikitext2_ppl")}))

    base = rows[0].get("wikitext2_ppl") if start is not None else None
    print(f"start {first.get('source_sha256', '')[:12]} | calibration {first.get('calibration_sha256', '')[:12]} "
          f"({first.get('calibration_tokens')} tokens, seed {first['settings'].get('seed')}) | held-out windows "
          f"{(evals[0][1].get('heldout_windows_sha256') or '')[:12]}")
    print("problems: " + ("; ".join(problems) if problems else
                          "none (same start, calibration windows and evaluation data)"))
    header = ("| run | mode | order | code changes | refine s | held-out pre-norm MSE | held-out post-norm MSE | "
              "post-norm rel. error | WikiText-2 PPL |" + (" ΔPPL vs start |" if base is not None else ""))
    print()
    print(header)
    print("|" + "---|" * (header.count("|") - 1))
    for row in rows:
        changes = " ".join(f"{s}:{n}" for s, n in row["code_changes"].items()) or "-"
        ppl = row.get("wikitext2_ppl")
        line = (f"| {row['run']} | {row['mode']} | {row['order']} | {changes} | {_fmt(row['refinement_s'], '.1f')} | "
                f"{_fmt(row['heldout_head_output_mse'], '.5e')} | {_fmt(row['heldout_postnorm_readout_mse'], '.5e')} | "
                f"{_fmt(row['heldout_postnorm_readout_relative_error'], '.5e')} | {_fmt(ppl, '.4f')} |")
        if base is not None:
            line += f" {_fmt(None if ppl is None else ppl - base, '+.4f')} |"
        print(line)
    print("\nrefinement time per projection (s):")
    for row in rows:
        if row.get("refinement_breakdown_s"):
            print(f"  {row['run']}: " + ", ".join(f"{k} {v:.1f}" for k, v in row["refinement_breakdown_s"].items()))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(dict(problems=problems, rows=rows), f, indent=2)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
