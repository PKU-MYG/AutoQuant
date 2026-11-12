"""Does each layer's refinement generalize, under the condition it was fitted in?

For a refined arm every layer L is evaluated on the arm's own propagated stream (the student input its
refinement saw, upstream layers refined), with layer L's q/k codes either at the GPTQ start or refined;
everything else is identical. Reported on the arm's calibration tokens (rebuilt from its recorded settings and
checked against its ``calibration_sha256``) and on the first 8 held-out test windows: the pre-normalization
readout error (relative to the teacher), the error after the output RMSNorm and after ``o_proj``.

usage: python generalization.py [--device cuda:0] ARM [ARM ...]   -> $GLA_OUT/generalization_ARM.json
"""

import argparse

import torch

from common import FP, arm_dir, calibration_batches, default_device, dump, load_model, n_layers, \
    refinement_record, tokenizer, windows
from stages import capture, stage_outputs
from auto_quant.calibration.qk_refinement import token_windows_sha256

torch.set_grad_enabled(False)


def errors(attn, x, ref):
    o, n, _, a = stage_outputs(attn, x)
    o_t, n_t, a_t = ref

    def sq(t):
        return float(t.double().pow(2).sum())

    return dict(pre=sq(o - o_t) / sq(o_t), norm=sq(n - n_t) / sq(n_t), out=sq(a - a_t) / sq(a_t))


def run(arm, fp, start, tok, device):
    record = refinement_record(arm)
    if record is None:
        raise SystemExit(f"{arm_dir(arm)} has no gla_qk_refinement.json")
    calib = calibration_batches(record["settings"], tok)
    sha = token_windows_sha256(calib)
    if record.get("calibration_sha256") and sha != record["calibration_sha256"]:
        raise SystemExit(f"{arm}: rebuilt calibration windows differ from the refinement's (sha256 mismatch)")
    sets = {"calibration": torch.cat(calib), "heldout": torch.cat(windows(8, tok=tok))}
    layers = list(range(n_layers()))
    refined = load_model(arm_dir(arm), device)
    res = dict(arm=arm, calibration_sha256=sha, per_layer=[])
    data = {name: (capture(fp, ids, layers), capture(refined, ids, layers)) for name, ids in sets.items()}
    for li in layers:
        row = {}
        for name, (xt, xa) in data.items():
            o_t, n_t, _, a_t = stage_outputs(fp.model.layers[li].attn, xt[li])
            ref = (o_t, n_t, a_t)
            e0 = errors(start.model.layers[li].attn, xa[li], ref)
            e1 = errors(refined.model.layers[li].attn, xa[li], ref)
            row[name] = dict(start=e0, refined=e1, change={k: e1[k] / e0[k] - 1 for k in e0})
        res["per_layer"].append(row)
        c, h = row["calibration"]["change"], row["heldout"]["change"]
        print(f"{arm} layer {li:2d}: pre-norm calib {c['pre']:+.1%} held-out {h['pre']:+.1%} | after RMSNorm "
              f"calib {c['norm']:+.1%} held-out {h['norm']:+.1%} | o_proj calib {c['out']:+.1%} held-out "
              f"{h['out']:+.1%}", flush=True)
    del refined, data
    print(dump(f"generalization_{arm}.json", res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--start", default="start")
    ap.add_argument("arms", nargs="+")
    args = ap.parse_args()
    tok = tokenizer()
    fp, start = load_model(FP, args.device), load_model(arm_dir(args.start), args.device)
    for arm in args.arms:
        run(arm, fp, start, tok, args.device)


if __name__ == "__main__":
    main()
