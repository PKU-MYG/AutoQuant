"""Where does the local (pre-normalization) gain disappear?

Per layer and arm, the student's attention block is followed stage by stage against the FP teacher: raw
readout ``o`` -> per-head RMSNorm (affine) -> swish output gate -> ``o_proj``. Inputs are either common (the FP
model's own layer input, identical for every arm) or each arm's own propagated input. Layer 0's input is the
(unquantized) embedding, so there both coincide.

For each stage: error energy, its increase over the reference arm (the GPTQ start), and the attribution of
that *increase* to teacher-norm deciles, token positions and the (token, head) pairs that carry it. The raw
readout error is split into its radial part (along the teacher readout; removed by the RMSNorm) and its
angular part.

usage: python stages.py [--windows 8] [--layers 0,1,3,6,12,18,23] [--arms start,indep,gla] [--device cuda:0]
       -> $GLA_OUT/stages.json
"""

import argparse
import sys

import torch
import torch.nn.functional as F

from common import FP, arm_dir, default_device, dump, load_model, windows

POS = [(0, 1), (1, 2), (2, 4), (4, 16), (16, 128), (128, 1024), (1024, 1 << 30)]
torch.set_grad_enabled(False)


def capture(model, ids, layers, batch=2):
    """Each listed layer's attention input (after ``attn_norm``) under ``model``'s own propagation."""
    dev = next(model.parameters()).device
    xs = {li: [] for li in layers}
    hooks = [model.model.layers[li].attn.register_forward_pre_hook(lambda m, a, li=li: xs[li].append(a[0].clone()))
             for li in layers]
    try:
        for s in range(0, ids.shape[0], batch):
            model(input_ids=ids[s:s + batch].to(dev))
    finally:
        for h in hooks:
            h.remove()
    return {li: torch.cat(xs[li]) for li in layers}


def stage_outputs(attn, x):
    """Raw readout, norm only, norm + gate (per head) and ``o_proj`` output for the input ``x`` ``[B, T, D]``."""
    B, T, _ = x.shape
    o = attn.readout(x)  # [B, T, H, dv] float32
    n = attn.output_norm(o)
    if attn.use_output_gate:
        g = attn.g_proj(x).view(B, T, attn.num_heads, attn.head_v_dim)
        ng = (n.float() * F.silu(g.float())).to(o.dtype)
    else:
        ng = n
    a = attn.o_proj(ng.reshape(B, T, -1))
    return o, n, ng, a


def groups(err_arm, err_ref, keys):
    """Share of the increase ``err_arm - err_ref`` and of ``err_arm`` per group (``keys``: int labels)."""
    inc = (err_arm - err_ref).double()
    tot_inc, tot = float(inc.sum()), float(err_arm.double().sum())
    out = []
    for k in range(int(keys.max()) + 1):
        sel = keys == k
        out.append(dict(increase_share=float(inc[sel].sum()) / tot_inc if tot_inc else None,
                        error_share=float(err_arm[sel].double().sum()) / tot,
                        increase_per_element=float(inc[sel].mean()) if sel.any() else None))
    return out


def concentration(err_arm, err_ref):
    inc = (err_arm - err_ref).double().flatten()
    tot = float(inc.sum())
    srt = inc.sort(descending=True).values
    cum = srt.cumsum(0)
    n = srt.numel()
    return dict(top_0p1pct=float(cum[max(1, n // 1000) - 1]) / tot, top_1pct=float(cum[max(1, n // 100) - 1]) / tot,
                frac_elements_worse=float((inc > 0).double().mean()), total_increase=tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--layers", default="0,1,3,6,12,18,23")
    ap.add_argument("--arms", default="start,indep,gla", help="comma list; the first is the reference")
    ap.add_argument("--device", default=default_device())
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    names = args.arms.split(",")
    ref_name = names[0]
    dev = torch.device(args.device)
    ids = torch.cat(windows(args.windows))
    fp = load_model(FP, dev)
    xs_t = capture(fp, ids, layers)
    teacher = {li: stage_outputs(fp.model.layers[li].attn, xs_t[li]) for li in layers}
    arms = {}
    own = {}
    for name in names:
        arms[name] = load_model(arm_dir(name), dev)
        own[name] = capture(arms[name], ids, layers)
    T = ids.shape[1]
    pos = torch.zeros(T, dtype=torch.long)
    for b, (lo, hi) in enumerate(POS):
        pos[lo:min(hi, T)] = b
    result = dict(windows=args.windows, tokens=int(ids.numel()), layers=layers, arms=names, reference=ref_name,
                  position_buckets=[f"{lo}-{min(hi, T) - 1}" for lo, hi in POS if lo < T], per_layer={})
    for li in layers:
        o_t, n_t, g_t, a_t = (t.to("cpu") for t in teacher[li])
        nt = o_t.double().norm(dim=-1)  # [B, T, H]
        u = o_t.double() / nt.unsqueeze(-1).clamp_min(1e-30)
        dec_edges = torch.quantile(nt.flatten(), torch.linspace(0, 1, 11, dtype=nt.dtype))
        dec = torch.bucketize(nt, dec_edges[1:-1], right=True).clamp(0, 9)
        tok_norm = nt.min(-1).values  # per token: smallest head readout
        tdec_edges = torch.quantile(tok_norm.flatten(), torch.linspace(0, 1, 11, dtype=nt.dtype))
        tdec = torch.bucketize(tok_norm, tdec_edges[1:-1], right=True).clamp(0, 9)
        posk = pos.view(1, T, 1).expand_as(nt)
        te = dict(raw=float((o_t.double() ** 2).sum()), norm=float((n_t.double() ** 2).sum()),
                  gate=float((g_t.double() ** 2).sum()), out=float((a_t.double() ** 2).sum()))
        layer_res = dict(teacher_norm_deciles=[float(x) for x in dec_edges], teacher_energy=te)
        for mode in ("common", "own"):
            if li == 0 and mode == "own":
                continue  # identical to common at layer 0 (embedding input)
            errs, summary = {}, {}
            for name, m in arms.items():
                x = xs_t[li] if mode == "common" else own[name][li]
                o, n, ng, a = (t.to("cpu") for t in stage_outputs(m.model.layers[li].attn, x))
                e = (o - o_t).double()
                par = (e * u).sum(-1)
                ee = dict(raw=(e ** 2).sum(-1), radial=par ** 2, norm=((n - n_t).double() ** 2).sum(-1),
                          gate=((ng - g_t).double() ** 2).sum(-1), out=((a - a_t).double() ** 2).sum(-1))
                ee["angular"] = ee["raw"] - ee["radial"]
                cos = F.cosine_similarity(o.double(), o_t.double(), dim=-1)
                ratio = o.double().norm(dim=-1) / nt.clamp_min(1e-30)
                errs[name] = ee
                summary[name] = dict(
                    rel=dict(raw=float(ee["raw"].sum()) / te["raw"], radial=float(ee["radial"].sum()) / te["raw"],
                             angular=float(ee["angular"].sum()) / te["raw"], norm=float(ee["norm"].sum()) / te["norm"],
                             gate=float(ee["gate"].sum()) / te["gate"], out=float(ee["out"].sum()) / te["out"]),
                    per_pair=dict(mean_rel_magnitude_error=float((ratio - 1).abs().mean()),
                                  mean_one_minus_cos=float((1 - cos).mean()),
                                  mean_angle_sq=float(torch.arccos(cos.clamp(-1, 1)).pow(2).mean()),
                                  sign_flips=int((cos < 0).sum()), pairs=int(cos.numel()),
                                  sign_flips_at_pos0=int((cos[:, 0] < 0).sum())))
            attrib = {}
            for name in names[1:]:
                a_res = {}
                for stage in ("raw", "radial", "angular", "norm", "gate"):
                    a_res[stage] = dict(by_teacher_norm_decile=groups(errs[name][stage], errs[ref_name][stage], dec),
                                        by_position=groups(errs[name][stage], errs[ref_name][stage], posk),
                                        concentration=concentration(errs[name][stage], errs[ref_name][stage]))
                a_res["out"] = dict(
                    by_token_min_head_norm_decile=groups(errs[name]["out"], errs[ref_name]["out"], tdec),
                    by_position=groups(errs[name]["out"], errs[ref_name]["out"], pos.view(1, T).expand_as(tok_norm)),
                    concentration=concentration(errs[name]["out"], errs[ref_name]["out"]))
                attrib[name] = a_res
            layer_res[mode] = dict(summary=summary, increase_vs_reference=attrib)
        result["per_layer"][str(li)] = layer_res
        print(f"layer {li} done", file=sys.stderr, flush=True)
    print(dump("stages.json", result))


if __name__ == "__main__":
    main()
