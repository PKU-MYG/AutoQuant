"""Code counts and displacement sizes of every arm's q/k codes against the GPTQ start (CPU).

Per arm and side: changed codes, |code step| histogram, stored-weight displacement norms
(||W_arm - W_start||_F / ||W_start||_F and / ||W_fp - W_start||_F, i.e. relative to the quantization error),
and the change of the weight error ||W_arm - W_fp||_F against ||W_start - W_fp||_F; per layer as well.
Arms: every subdirectory of ``$GLA_RUN`` holding a ``gla_qk_refinement.json`` (or ``--arms``).

usage: python edits.py [--arms a,b,...]   -> $GLA_OUT/edits.json (and a table on stdout)
"""

import argparse
import os

import torch

from common import FP, RUN, arm_dir, dump, load_tensors, n_layers, qk_key
from auto_quant.calibration.qk_phase2 import side_on_grid
from auto_quant.calibration.qk_refinement import load_checkpoint_tensors, load_quantizers


def refined_arms():
    return sorted(d for d in os.listdir(RUN) if os.path.isfile(os.path.join(RUN, d, "gla_qk_refinement.json")))


def codes(weight, quantizer):
    side, _ = side_on_grid(weight, quantizer, 1, weight.shape[0], bias=None, norm=None, device="cpu")
    return side.W_int


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=None, help="comma list (default: every refined subdirectory of $GLA_RUN)")
    ap.add_argument("--start", default="start")
    args = ap.parse_args()
    names = args.arms.split(",") if args.arms else refined_arms()
    L = n_layers()
    quant = load_quantizers(arm_dir(args.start))
    start = load_tensors(args.start)
    fp = load_checkpoint_tensors(FP)
    codes0 = {qk_key(li, s): codes(start[qk_key(li, s)], quant[qk_key(li, s)[:-len(".weight")]])
              for li in range(L) for s in "qk"}
    out = {}
    for name in names:
        t = load_tensors(name)
        res = {s: dict(changed=0, steps={}, disp_sq=0.0, w_sq=0.0, qerr0_sq=0.0, qerr_sq=0.0) for s in "qk"}
        per_layer = []
        for li in range(L):
            row = {}
            for s in "qk":
                key = qk_key(li, s)
                step = codes(t[key], quant[key[:-len(".weight")]]) - codes0[key]
                W0, W1, Wf = (x.to(torch.float64) for x in (start[key], t[key], fp[key]))
                r = res[s]
                ch = int((step != 0).sum())
                r["changed"] += ch
                for v, c in zip(*torch.unique(step[step != 0], return_counts=True)):
                    r["steps"][int(v)] = r["steps"].get(int(v), 0) + int(c)
                d, w, e0, e1 = (float(((W1 - W0) ** 2).sum()), float((W0 ** 2).sum()),
                                float(((W0 - Wf) ** 2).sum()), float(((W1 - Wf) ** 2).sum()))
                r["disp_sq"] += d
                r["w_sq"] += w
                r["qerr0_sq"] += e0
                r["qerr_sq"] += e1
                row[s] = dict(changed=ch, disp_rel_w=(d / w) ** 0.5, disp_rel_qerr=(d / e0) ** 0.5,
                              weight_error_ratio=(e1 / e0) ** 0.5)
            per_layer.append(row)
        out[name] = dict(
            total={s: dict(changed=r["changed"], steps=dict(sorted(r["steps"].items())),
                           frac_two_step=sum(c for v, c in r["steps"].items() if abs(v) == 2) / max(r["changed"], 1),
                           disp_rel_w=(r["disp_sq"] / r["w_sq"]) ** 0.5,
                           disp_rel_qerr=(r["disp_sq"] / r["qerr0_sq"]) ** 0.5,
                           weight_error_ratio=(r["qerr_sq"] / r["qerr0_sq"]) ** 0.5) for s, r in res.items()},
            per_layer=per_layer)
        tq, tk = out[name]["total"]["q"], out[name]["total"]["k"]
        print(f"{name:24s} changed q {tq['changed']:8d} k {tk['changed']:8d} | 2-step q {tq['frac_two_step']:.2f} "
              f"k {tk['frac_two_step']:.2f} | |dW|/|W| q {tq['disp_rel_w']:.4f} k {tk['disp_rel_w']:.4f} | "
              f"|dW|/|qerr| q {tq['disp_rel_qerr']:.3f} k {tk['disp_rel_qerr']:.3f} | |W-Wfp| ratio q "
              f"{tq['weight_error_ratio']:.3f} k {tk['weight_error_ratio']:.3f}")
    print(dump("edits.json", out))


if __name__ == "__main__":
    main()
