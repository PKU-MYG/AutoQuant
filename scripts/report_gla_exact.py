#!/usr/bin/env python
"""Print the gla_exact_postnorm audit and the timed comparison with independent ReQuant.

Inputs are the result JSONs of ``scripts/refine_gla_checkpoint.py`` (``--result-json`` or the
output directory's ``gla_qk_refinement.json``) and of ``scripts/eval_gla_checkpoint.py --output``:

  python scripts/report_gla_exact.py --audit-json audit.json \\
      --independent-json independent.json --exact-json exact.json \\
      --independent-eval independent_eval.json --exact-eval exact_eval.json [--start-eval start_eval.json]

The audit block reports, for the audit run: visits (one visit = one stored weight of one head),
production / oracle mismatches of the commit-or-keep decision and of the resulting integer code, the
first differing coordinate, the consistency of the incumbent losses carried by production, and the
mean number of candidates the production solver rescored directly per visit (distinct non-zero stored
displacements; visits decided from the cache count 0; the oracle's evaluations are excluded). The
table compares total refinement time (``refinement_s``: the solver with cache construction, refreshes
and production fallbacks, audit oracle disabled) and WikiText-2 perplexity. The script checks that
the runs share the source checkpoint, the calibration windows, the seed, the refined layers and the
evaluation settings, and exits non-zero if they do not.
"""

from __future__ import annotations

import argparse
import json
import sys


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _exact(result):
    ex = result.get("exact_summary")
    if ex is None:
        raise SystemExit(f"{result.get('mode')!r} run has no exact_summary (expected mode gla_exact_postnorm)")
    return ex


def _fmt(x, spec):
    return "-" if x is None else format(x, spec)


def _calib_post(result):
    layers = result["per_layer"]
    before = sum(layer["calib_postnorm_relative_error_before"] for layer in layers) / len(layers)
    after = sum(layer["calib_postnorm_relative_error_after"] for layer in layers) / len(layers)
    return before, after


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audit-json", required=True)
    parser.add_argument("--independent-json", required=True)
    parser.add_argument("--exact-json", required=True)
    parser.add_argument("--independent-eval", required=True)
    parser.add_argument("--exact-eval", required=True)
    parser.add_argument("--start-eval", default=None, help="eval JSON of the GPTQ W3 starting checkpoint")
    args = parser.parse_args()

    audit, ind, exa = _load(args.audit_json), _load(args.independent_json), _load(args.exact_json)
    ev_ind, ev_exa = _load(args.independent_eval), _load(args.exact_eval)
    ev_start = _load(args.start_eval) if args.start_eval else None
    problems = []

    runs = dict(audit=audit, independent=ind, exact=exa)
    for key in ("source_sha256", "calibration_sha256", "calibration_tokens", "layers_refined"):
        values = {name: r.get(key) for name, r in runs.items()}
        if len(set(map(str, values.values()))) != 1:
            problems.append(f"{key} differs: {values}")
    for key in ("nsamples", "seqlen", "seed", "dataset", "dataset_root", "calibration_file", "radius", "order"):
        values = {name: r["settings"].get(key) for name, r in runs.items()}
        if len(set(map(str, values.values()))) != 1:
            problems.append(f"settings.{key} differs: {values}")
    for key in ("rounds", "tau", "solver_dtype"):
        values = {name: r["settings"].get(key) for name, r in runs.items() if name != "independent"}
        if len(set(map(str, values.values()))) != 1:
            problems.append(f"settings.{key} differs between the audit and the timed exact run: {values}")
    if audit["mode"] != "gla_exact_postnorm" or exa["mode"] != "gla_exact_postnorm" or ind["mode"] != "independent":
        problems.append(f"modes: audit {audit['mode']}, exact {exa['mode']}, independent {ind['mode']}")
    if not audit["settings"].get("exact_audit"):
        problems.append("the audit run was not run with --audit")
    if exa["settings"].get("exact_audit"):
        problems.append("the timed exact run had the audit oracle enabled")
    evals = dict(independent=ev_ind, exact=ev_exa, **({"start": ev_start} if ev_start else {}))
    for key in ("seq_len", "split", "max_batches", "dtype"):
        values = {name: e.get(key) for name, e in evals.items()}
        if len(set(map(str, values.values()))) != 1:
            problems.append(f"eval {key} differs: {values}")
    for name, r, e in (("independent", ind, ev_ind), ("exact", exa, ev_exa)):
        if r.get("output_sha256") and e.get("sha256") and r["output_sha256"] != e["sha256"]:
            problems.append(f"{name}: eval checkpoint hash {e['sha256'][:12]} != refinement output "
                            f"{r['output_sha256'][:12]}")
    # The audit run applies the production decisions, so it must reproduce the timed run exactly (deterministic
    # arithmetic, and an oracle without side effects).
    la_all, le_all = audit.get("per_layer", []), exa.get("per_layer", [])
    counters = ("visits", "rescored", "commits", "case1", "case2", "case3")
    try:
        reproduced = len(la_all) == len(le_all) > 0 and all(
            la["code_changes"] == le["code_changes"] and la["exact"]["loss_after"] == le["exact"]["loss_after"]
            and all(la["exact"]["stats"][s][k] == le["exact"]["stats"][s][k] for s in "qk" for k in counters)
            for la, le in zip(la_all, le_all))
    except (KeyError, TypeError):  # not two gla_exact_postnorm runs (reported above)
        reproduced = False
    if not reproduced:
        problems.append("the audit run's codes / decision counts / final deployed loss differ from the timed exact "
                        "run's (non-deterministic arithmetic or an oracle side effect)")

    ex = _exact(audit)
    au = ex["audit"]
    s = audit["settings"]
    print("== Lockstep audit: gla_exact_postnorm vs deployed-forward oracle ==")
    print(f"layers refined {audit['layers_refined']} | calibration {s['nsamples']} x {s['seqlen']} tokens, seed "
          f"{s['seed']} (sha {audit['calibration_sha256'][:12]}) | radius {s['radius']} | rounds {s['rounds']} | "
          f"order {s['order']} | tau {s['tau']} | deployed {s['solver_dtype']}")
    print(f"visits: Q {au['visits_by_side']['q']}  K {au['visits_by_side']['k']}  overall {au['visits']}")
    print(f"mismatches: {au['mismatches']} (decision {au['decision_mismatches']}, integer code "
          f"{au['code_mismatches']}); by side Q {au['mismatches_by_side']['q']} K {au['mismatches_by_side']['k']}")
    print("first differing coordinate: " + (json.dumps(au["first_mismatch"]) if au["first_mismatch"] else "none"))
    print(f"incumbent deployed losses carried by production: {au['incumbent_checks']} checked, "
          f"{au['incumbent_loss_mismatches']} differ from the oracle's fresh evaluation")
    print(f"oracle deployed forwards (excluded from the counts below): {au['oracle_forwards']} | oracle time "
          f"{au['seconds']:.1f}s")
    print("audit run reproduces the timed run's codes, decision counts and final deployed loss: "
          + ("yes" if reproduced else "NO"))
    st = ex["stats"]
    print("directly rescored candidates per visit (distinct non-zero stored displacements, zero-fallback visits "
          "included, oracle excluded):")
    for name, key in (("Q", "q"), ("K", "k")):
        v = st[key]
        print(f"  {name}: {v['mean_rescored_per_visit']:.4f}  ({v['rescored']} / {v['visits']} visits; "
              f"distinct non-zero displacements {v['distinct_nonzero'] / max(1, v['visits']):.3f}/visit; "
              f"cases keep-by-bound {v['case1']}, commit-by-bound {v['case2']}, rescored {v['case3']}; "
              f"max {v['max_rescored']}; commits {v['commits']})")
    print(f"  overall: {ex['overall']['mean_rescored_per_visit']:.4f}  ({ex['overall']['rescored']} / "
          f"{ex['overall']['visits']} visits)")

    exs = _exact(exa)
    print("\n== Timed runs (same checkpoint, Q/K scope, calibration windows and seed; audit oracle off) ==")
    caches = [layer["exact"].get("forward_cache", {}) for layer in exa["per_layer"]]
    print(f"timed gla_exact_postnorm cached deployed readout: {sum(c.get('runs', 0) for c in caches)} runs, "
          f"{sum(c.get('fallback_runs', 0) for c in caches)} uncached (memory limit)")
    print("timed gla_exact_postnorm rescored candidates per visit: "
          f"Q {exs['stats']['q']['mean_rescored_per_visit']:.4f}  K {exs['stats']['k']['mean_rescored_per_visit']:.4f}"
          f"  overall {exs['overall']['mean_rescored_per_visit']:.4f}")
    rows = []
    if ev_start:
        rows.append(("GPTQ W3 start", None, ev_start.get("wikitext2_ppl"), None, None))
    for name, r, e in (("independent ReQuant", ind, ev_ind), ("gla_exact_postnorm", exa, ev_exa)):
        changes = {k: sum(layer["code_changes"][k] for layer in r["per_layer"]) for k in "qk"}
        rows.append((name, r["refinement_s"], e.get("wikitext2_ppl"), changes, _calib_post(r)))
    header = (f"| {'method':<22} | {'refinement_s':>12} | {'WikiText-2 PPL':>14} | {'code changes q/k':>17} | "
              f"{'calib post-norm rel err':>27} |")
    print(header)
    print("|" + "|".join("-" * (len(c)) for c in header.split("|")[1:-1]) + "|")
    for name, secs, ppl, changes, post in rows:
        ch = "-" if changes is None else f"{changes['q']}/{changes['k']}"
        po = "-" if post is None else f"{post[0]:.4e} -> {post[1]:.4e}"
        print(f"| {name:<22} | {_fmt(secs, '12.1f')} | {_fmt(ppl, '14.4f')} | {ch:>17} | {po:>27} |")
    print(f"WikiText-2 {ev_exa.get('split')} split, seq_len {ev_exa.get('seq_len')}, float32 model; refinement_s = "
          "solver incl. cache construction, refreshes and production fallbacks + write-back (excludes stream "
          "capture, measurements and the audit oracle)")
    if problems:
        print("\nCONSISTENCY PROBLEMS:", *problems, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
