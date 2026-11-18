#!/usr/bin/env python
"""Check refined checkpoints against their start checkpoint, and against each other.

Q/K refinement may change only the integer codes of ``q_proj`` / ``k_proj``.
For every refined checkpoint this checks that:

* it has the start's tensor keys, shapes and dtypes;
* every non-q/k tensor is bitwise unchanged and ``quantizers.pt`` is identical;
* every q/k weight is on the start's quantization grid (codes recovered with
  the start's quantizers dequantize back to the stored weight exactly).

It also counts the q/k codes that differ between every pair of refined
checkpoints (e.g. ``--scoring direct`` vs ``cached``, or a repeated run).
``--max-differing-fraction F`` fails when a pair differs in more than
``F`` times the codes the pair changed from the start (``0``: the refined
checkpoints must be identical).

  python scripts/check_qk_checkpoints.py START REFINED [REFINED ...] \\
      [--max-differing-fraction 0.01] [--output check.json]

Exit status 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from auto_quant.calibration.qk_refinement import load_checkpoint_tensors, load_quantizers  # noqa: E402
from auto_quant.kernels.requant import _recover_w_int  # noqa: E402

QK = re.compile(r"\.self_attn\.([qk])_proj\.weight$")


def _sha256(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def check(start: str, refined, max_differing_fraction=None) -> dict:
    """Report for ``refined`` checkpoints against ``start``; ``report["problems"]`` lists violations."""
    base = load_checkpoint_tensors(start)
    quantizers = load_quantizers(start)
    quantizers_sha = _sha256(os.path.join(start, "quantizers.pt"))
    report, problems, codes, changed = {}, [], {}, {}
    for path in refined:
        new = load_checkpoint_tensors(path)
        sha = _sha256(os.path.join(path, "quantizers.pt"))
        r = dict(missing=sorted(set(base) - set(new)), extra=sorted(set(new) - set(base)), non_qk_tensors=0,
                 non_qk_changed=[], qk_tensors=0, qk_codes_changed={"q": 0, "k": 0}, qk_elements={"q": 0, "k": 0},
                 dtype_or_shape_changes=[], off_grid=[], quantizers_identical=sha is not None and sha == quantizers_sha)
        codes[path] = {}
        for key, w0 in base.items():
            if key not in new:
                continue
            w1 = new[key]
            if w1.dtype != w0.dtype or w1.shape != w0.shape:
                r["dtype_or_shape_changes"].append(key)
                continue
            match = QK.search(key)
            if match is None:
                r["non_qk_tensors"] += 1
                if not torch.equal(w0, w1):
                    r["non_qk_changed"].append(key)
                continue
            side = match.group(1)
            r["qk_tensors"] += 1
            r["qk_codes_changed"][side] += int((w0 != w1).sum())
            r["qk_elements"][side] += w0.numel()
            q = quantizers[key[: -len(".weight")]]
            c = _recover_w_int(w1.float(), q)
            scale, zero = q.expanded_params(c.shape[1])
            if not torch.equal(((c - zero) * scale).to(w1.dtype), w1):
                r["off_grid"].append(key)
            codes[path][key] = c
        for field in ("missing", "extra", "non_qk_changed", "dtype_or_shape_changes", "off_grid"):
            if r[field]:
                problems.append(f"{path}: {field}: {r[field][:3]}{' ...' if len(r[field]) > 3 else ''}")
        if not r["quantizers_identical"]:
            problems.append(f"{path}: quantizers.pt missing or different from the start's")
        changed[path] = r["qk_codes_changed"]["q"] + r["qk_codes_changed"]["k"]
        report[path] = r
    pairs = {}
    paths = list(codes)
    for i, a in enumerate(paths):
        for b in paths[i + 1:]:
            keys = codes[a].keys() & codes[b].keys()
            n = sum(int((codes[a][k] != codes[b][k]).sum()) for k in keys)
            limit = None if max_differing_fraction is None else max_differing_fraction * max(changed[a], changed[b])
            pairs[f"{a} vs {b}"] = dict(differing_codes=n, limit=limit)
            if limit is not None and n > limit:
                problems.append(f"{a} vs {b}: {n} q/k codes differ (limit {limit:g})")
    return dict(start=start, refined=report, pairs=pairs, problems=problems, passed=not problems)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("start", help="checkpoint the refinements started from (with quantizers.pt)")
    parser.add_argument("refined", nargs="+", help="refined checkpoints")
    parser.add_argument("--max-differing-fraction", type=float, default=None,
                        help="fail when two refined checkpoints differ in more than this fraction of the codes "
                             "they changed (0: identical); default: report only")
    parser.add_argument("--output", default=None, help="write the full report as JSON")
    args = parser.parse_args(argv)
    if args.max_differing_fraction is not None and not args.max_differing_fraction >= 0:
        parser.error("--max-differing-fraction must be >= 0")
    result = check(args.start, args.refined, args.max_differing_fraction)
    for path, r in result["refined"].items():
        print(f"{path}: non-q/k changed {len(r['non_qk_changed'])}/{r['non_qk_tensors']}, q/k codes changed "
              f"q {r['qk_codes_changed']['q']} k {r['qk_codes_changed']['k']}, off-grid {len(r['off_grid'])}, "
              f"quantizers identical {r['quantizers_identical']}")
    for pair, p in result["pairs"].items():
        print(f"{pair}: {p['differing_codes']} q/k codes differ" + ("" if p["limit"] is None else f" (limit {p['limit']:g})"))
    for problem in result["problems"]:
        print(f"FAIL {problem}")
    print("PASS" if result["passed"] else "FAIL")
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
