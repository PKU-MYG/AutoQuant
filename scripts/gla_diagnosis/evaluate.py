"""Evaluate checkpoints and q/k hybrids on identical windows.

Per spec: per-token NLL on every non-overlapping 2048-token WikiText-2 test window (saved for paired
comparisons; its mean is the pipeline's log PPL) and the held-out per-layer readout metrics before and after
the output RMSNorm on the first 8 test windows (``heldout_gla_metrics``).

A spec is ``NAME=BASE[;LAYERS:SIDES:DONOR]...``:
  BASE / DONOR  an arm (``start``, ``indep``, ``gla``, any subdirectory of ``$GLA_RUN``) or a checkpoint dir;
  LAYERS        ``0`` / ``1-5`` / ``all`` / comma list;  SIDES ``q``, ``k`` or ``qk``.
e.g. ``gla_rev_L0=gla;0:qk:start`` is the gla_readout_mse checkpoint with layer 0's q/k codes of the start.

Outputs that exist for the same spec and are newer than every checkpoint they read are kept (``FORCE=1``
re-evaluates). ``NWIN=n`` limits the PPL windows (smoke tests only).

usage: python evaluate.py [--device cuda:0] SPEC [SPEC ...]   -> $GLA_OUT/eval/NAME.json, $GLA_OUT/nll/NAME.pt
"""

import argparse
import json
import os
import time

import torch

import common
from common import arm_dir, default_device, dump, load_model, load_tensors, n_layers, set_qk, window_nll, windows

torch.set_grad_enabled(False)
_cache = {}


def tensors(arm):
    if arm not in _cache:
        _cache[arm] = load_tensors(arm)
    return _cache[arm]


def layers_of(text, total):
    if text == "all":
        return list(range(total))
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    if any(not 0 <= li < total for li in out):
        raise SystemExit(f"layers {text!r} outside 0..{total - 1}")
    return out


def parse(spec, total):
    name, sep, rest = spec.partition("=")
    if not sep or not name:
        raise SystemExit(f"bad spec {spec!r}; expected NAME=BASE[;LAYERS:SIDES:DONOR]...")
    base, *mods = rest.split(";")
    out = []
    for m in mods:
        layers, sides, donor = m.split(":")
        if not sides or set(sides) - set("qk"):
            raise SystemExit(f"bad sides {sides!r} in {spec!r}")
        out.append((layers_of(layers, total), sides, donor))
    return name, base, out


def hybrid_tensors(base, mods):
    t = dict(tensors(base))
    for layers, sides, donor in mods:
        d = tensors(donor)
        for li in layers:
            for s in sides:
                key = common.qk_key(li, s)
                t[key] = d[key]
    return t


def fresh(name, base, mods):
    """Outputs exist for the same spec and are newer than every checkpoint it reads."""
    ev, nl = os.path.join(common.OUT, "eval", f"{name}.json"), os.path.join(common.OUT, "nll", f"{name}.pt")
    if os.environ.get("FORCE") == "1" or not (os.path.isfile(ev) and os.path.isfile(nl)):
        return False
    with open(ev, encoding="utf-8") as f:
        old = json.load(f)
    if old.get("base") != base or old.get("mods") != [dict(layers=ly, sides=s, donor=d) for ly, s, d in mods]:
        return False
    ckpts = [os.path.join(arm_dir(a), "model.safetensors") for a in [base] + [d for _, _, d in mods]]
    return all(os.path.getmtime(c) < os.path.getmtime(ev) for c in ckpts if os.path.isfile(c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=default_device())
    ap.add_argument("specs", nargs="+")
    args = ap.parse_args()
    total = n_layers()
    specs = [parse(s, total) for s in args.specs]
    import auto_quant.calibration.gla_refinement as gr

    wins = held = None
    for name, base, mods in specs:
        if fresh(name, base, mods):
            print(f"{name}: up-to-date outputs exist; skipping (FORCE=1 re-evaluates)", flush=True)
            continue
        if wins is None:
            wins = windows(int(os.environ.get("NWIN", "0")) or None)
            held = wins[:8]
        start = time.perf_counter()
        t = hybrid_tensors(base, mods)
        model = load_model(arm_dir(base), args.device)
        set_qk(model, t, range(total))
        nll = window_nll(model, wins, torch.device(args.device))
        del model
        os.makedirs(os.path.join(common.OUT, "nll"), exist_ok=True)
        torch.save(nll.to(torch.float32), os.path.join(common.OUT, "nll", f"{name}.pt"))
        held_res = gr.heldout_gla_metrics(common.FP, arm_dir(base), held, args.device, saved=t)
        res = dict(name=name, base=base, mods=[dict(layers=ly, sides=s, donor=d) for ly, s, d in mods],
                   ppl=common.ppl(nll), mean_nll=float(nll.mean()), windows=int(nll.shape[0]),
                   tokens=int(nll.numel()), seconds=time.perf_counter() - start,
                   **{k: v for k, v in held_res.items() if k != "per_layer_sums"})
        dump(os.path.join("eval", f"{name}.json"), res)
        print(f"{name}: PPL {res['ppl']:.4f} | held-out readout rel. error pre-norm "
              f"{res['heldout_head_output_relative_error']:.4e} post-norm "
              f"{res['heldout_postnorm_readout_relative_error']:.4e} | attn-out rel "
              f"{res['heldout_attention_output_relative_error']:.4e} ({res['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
