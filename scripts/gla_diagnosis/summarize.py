"""Collect the diagnosis outputs into ``$GLA_OUT/summary.md`` and ``$GLA_OUT/summary.json``.

Every section is optional: it appears when its inputs exist. Arm / hybrid names are those ``run_all.sh`` uses;
evaluations are discovered from ``$GLA_OUT/eval/*.json`` (plain arms: no ``mods``; hybrids: ``base`` + ``mods``).

usage: python summarize.py
"""

import json
import os

import torch

from common import OUT, RUN, arm_dir, dump, load_json, n_layers, paired

#: Plain arms in display order (others found in eval/ follow alphabetically).
ARM_ORDER = ["start", "indep", "gla", "projection_tau0", "readout_at_proj", "weighted_at_proj", "readout_at_indep",
             "readout_tau0_n16", "weighted_tau0", "readout_tau0_n64"]
#: (b, a, question): paired dNLL b - a on every test window.
PAIRS = [("gla", "indep", "headline: gla_readout_mse - independent ReQuant (same start, calibration, eval, seed)"),
         ("readout_at_proj", "projection_tau0", "objective at matched code counts (readout - projection)"),
         ("weighted_at_proj", "readout_at_proj", "RMSNorm loss weights at matched counts"),
         ("weighted_at_proj", "projection_tau0", "weighted readout - projection at matched counts"),
         ("readout_at_indep", "indep", "readout objective at independent ReQuant's per-layer counts"),
         ("readout_at_indep", "readout_at_proj", "readout objective: independent's counts vs projection's"),
         ("readout_tau0_n16", "readout_at_proj", "readout objective: strict descent (no budget) vs projection's counts"),
         ("weighted_tau0", "readout_tau0_n16", "RMSNorm loss weights, strict descent"),
         ("weighted_tau0", "weighted_at_proj", "weighted objective: strict descent vs projection's counts"),
         ("gla", "readout_tau0_n16", "verify=block (gla arm) vs verify=none, same tau-0 sweep"),
         ("readout_tau0_n64", "readout_tau0_n16", "4x calibration tokens (tau 0, one sweep)"),
         ("projection_tau0", "indep", "projection objective, one sweep vs independent ReQuant (4 rounds)")]
REFINED_SAME_CALIBRATION_EXCEPT = {"readout_tau0_n64"}


def nll(name):
    p = os.path.join(OUT, "nll", f"{name}.pt")
    return torch.load(p).double() if os.path.exists(p) else None


def ci(p):
    return f"{p['delta_nll']:+.5f} [{p['ci95'][0]:+.5f}, {p['ci95'][1]:+.5f}]"


def calib(arm, L):
    """Calibration readout MSE change from the arm's refinement JSON: layer 0 and the mean over layers 1..L-1."""
    r = load_json(os.path.join(arm_dir(arm), "gla_qk_refinement.json"))
    if not r or "per_layer" not in r:
        return None
    ch = [x["calib_readout_mse_after"] / x["calib_readout_mse_before"] - 1 for x in r["per_layer"]]
    rest = ch[1:] or [0.0]
    return dict(layer0=ch[0], mean_rest=sum(rest) / len(rest), per_layer=ch,
                code_changes=sum(x["code_changes"]["q"] + x["code_changes"]["k"] for x in r["per_layer"]))


def provenance(lines, out):
    """Every refined arm must come from the same start checkpoint and (but the n64 arm) the same calibration."""
    rows, src, cal = [], set(), set()
    for d in sorted(os.listdir(RUN)):
        r = load_json(os.path.join(RUN, d, "gla_qk_refinement.json"))
        if not r:
            continue
        s = r["settings"]
        rows.append(f"| {d} | {s['mode']} | {s.get('weighting', 'none')} | {s['order']} | {s['tau']:g} | "
                    f"{s['verify']} | {s['nsamples']}x{s['seqlen']} seed {s['seed']} | "
                    f"{r.get('calibration_sha256', '')[:12]} | {r.get('source_sha256', '')[:12]} | "
                    f"{'yes' if s.get('budget') else ''} |")
        out.setdefault("provenance", {})[d] = dict(settings=s, calibration_sha256=r.get("calibration_sha256"),
                                                   source_sha256=r.get("source_sha256"))
        src.add(r.get("source_sha256"))
        if d not in REFINED_SAME_CALIBRATION_EXCEPT:
            cal.add(r.get("calibration_sha256"))
    if rows:
        ok = len(src) == 1 and len(cal) == 1
        out["provenance_ok"] = ok
        lines += ["## Provenance", "",
                  ("All refined arms read the same start checkpoint and (except "
                   f"{', '.join(sorted(REFINED_SAME_CALIBRATION_EXCEPT))}) the same calibration windows."
                   if ok else "**WARNING: refined arms differ in start checkpoint or calibration windows.**"), "",
                  "| arm dir | mode | weighting | order | tau | verify | calibration | calib sha256 | start sha256 | "
                  "budgeted |", "|---|---|---|---|---|---|---|---|---|---|"] + rows + [""]


def eval_rows(lines, out, names, ref_name, gap, gap_label, L):
    ref = nll(ref_name)
    lines += [f"| arm | PPL | dNLL vs {ref_name} [95% CI] | share of {gap_label} | held-out readout rel. error "
              "pre-norm (pooled / mean over layers) | post-norm (pooled / mean over layers) | attn-output rel. | "
              "code changes | calib readout MSE change: layer 0 / mean of the rest |",
              "|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        e, x = load_json(os.path.join(OUT, "eval", f"{n}.json")), nll(n)
        if e is None or x is None:
            lines.append(f"| {n} | (missing) | | | | | | | |")
            continue
        p = paired(ref, x) if n != ref_name and ref is not None else None
        share = p["delta_nll"] / gap if p and gap else None
        c = None if e.get("mods") else calib(e["base"], L)
        out.setdefault("evals", {})[n] = dict(
            ppl=e["ppl"], paired_vs_reference=p, reference=ref_name, share_of_gap=share,
            heldout_head_output_mse=e["heldout_head_output_mse"],
            heldout_head_output_relative_error=e["heldout_head_output_relative_error"],
            heldout_postnorm_readout_relative_error=e.get("heldout_postnorm_readout_relative_error"),
            heldout_attention_output_relative_error=e["heldout_attention_output_relative_error"],
            calibration=c)
        post = (f"{e['heldout_postnorm_readout_relative_error']:.3e} / "
                f"{e['heldout_postnorm_readout_relative_error_mean_over_layers']:.3e}"
                if "heldout_postnorm_readout_relative_error" in e else "")
        pre = f"{e['heldout_head_output_relative_error']:.3e}"
        if "heldout_head_output_relative_error_mean_over_layers" in e:
            pre += f" / {e['heldout_head_output_relative_error_mean_over_layers']:.3e}"
        dnll = "" if p is None else ci(p)
        sh = "" if share is None else f"{share:.0%}"
        changes = "" if c is None else str(c["code_changes"])
        cal = "" if c is None else f"{c['layer0']:+.1%} / {c['mean_rest']:+.1%}"
        lines.append(f"| {n} | {e['ppl']:.4f} | {dnll} | {sh} | {pre} | {post} | "
                     f"{e['heldout_attention_output_relative_error']:.4e} | {changes} | {cal} |")
    lines.append("")


def main():
    lines, out = [], {}
    L = n_layers()
    evals = {}
    edir = os.path.join(OUT, "eval")
    for f in sorted(os.listdir(edir)) if os.path.isdir(edir) else []:
        e = load_json(os.path.join(edir, f))
        evals[e["name"]] = e
    plain = [n for n in ARM_ORDER if n in evals and not evals[n]["mods"]]
    plain += sorted(n for n, e in evals.items() if not e["mods"] and n not in plain)
    provenance(lines, out)

    base, top = nll("start"), nll("gla")
    gap = float((top - base).mean()) if base is not None and top is not None else None
    if plain:
        lines += ["## Arms (WikiText-2 PPL on every 2048-token test window; held-out metrics on windows 0-7)", ""]
        eval_rows(lines, out, plain, "start", gap, "gla's dNLL", L)
    gla_h = [n for n, e in evals.items() if e["mods"] and e["base"] == "gla"]
    if gla_h:
        lines += ["## Causal reverts: gla_readout_mse with layer groups / sides from another arm", "",
                  "Share = fraction of gla's dNLL vs the start that remains.", ""]
        eval_rows(lines, out, ["gla"] + gla_h, "start", gap, "gla's dNLL", L)

    rows = []
    for b, a, what in PAIRS:
        xa, xb = nll(a), nll(b)
        if xa is None or xb is None:
            continue
        p = paired(xa, xb)
        out.setdefault("pairwise", {})[f"{b} - {a}"] = p
        rows.append(f"| {b} - {a} | {what} | {ci(p)} | {p['frac_windows_worse']:.0%} |")
    if rows:
        lines += ["## Paired comparisons (all test windows, mean NLL per token, window bootstrap 95% CI)", "",
                  "| b - a | question | dNLL [95% CI] | windows where b is worse |", "|---|---|---|---|"] + rows + [""]

    proj, rap = nll("projection_tau0"), nll("readout_at_proj")
    matched = [n for n, e in evals.items() if e["mods"] and e["base"] in ("readout_at_proj", "weighted_at_proj")]
    if proj is not None and rap is not None and matched:
        mgap = float((rap - proj).mean())
        lines += ["## Matched-budget hybrids: readout_at_proj / weighted_at_proj with layer groups / sides from "
                  "projection_tau0", "",
                  f"Share = remaining fraction of the matched gap readout_at_proj - projection_tau0 = {mgap:+.5f}.", ""]
        eval_rows(lines, out, [n for n in ("readout_at_proj", "weighted_at_proj") if n in evals] + matched,
                  "projection_tau0", mgap, "matched gap", L)

    st = load_json(os.path.join(OUT, "stages.json"))
    if st:
        names, ref = st["arms"], st["reference"]
        last = names[-1]
        lines += [f"## Stage errors on held-out windows: relative error {' / '.join(names)}", "",
                  f"raw = pre-norm readout; radial / angular = its split ({ref} -> {last}); norm = after the per-head "
                  f"RMSNorm; out = after gate and o_proj. Increase = {last}'s error energy minus {ref}'s at the norm "
                  "stage (out stage: deciles of the token's smallest head norm).", "",
                  "| layer | inputs | raw | radial | angular | norm | out | norm-stage increase: lowest decile / "
                  "top decile / pos 0 / pos 0-15 | pairs worse | out-stage increase: lowest decile / pos 0-15 | "
                  f"sign flips {ref} -> {last} |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for li in st["layers"]:
            d = st["per_layer"][str(li)]
            for inp in ("common", "own"):
                if inp not in d:
                    continue
                sm = d[inp]["summary"]
                r = [sm[a]["rel"] for a in names]

                def f(k):
                    return " / ".join(f"{x[k]:.2e}" for x in r)
                n, o = d[inp]["increase_vs_reference"][last]["norm"], d[inp]["increase_vs_reference"][last]["out"]
                nd, npos = n["by_teacher_norm_decile"], n["by_position"]
                od, opos = o["by_token_min_head_norm_decile"], o["by_position"]

                def sh(x):
                    return "" if x is None else f"{x:.0%}"
                lines.append(
                    f"| {li} | {inp} | {f('raw')} | {r[0]['radial']:.2e} -> {r[-1]['radial']:.2e} | "
                    f"{r[0]['angular']:.2e} -> {r[-1]['angular']:.2e} | {f('norm')} | {f('out')} | "
                    f"{sh(nd[0]['increase_share'])} / {sh(nd[9]['increase_share'])} / "
                    f"{sh(npos[0]['increase_share'])} / "
                    f"{sh(sum(x['increase_share'] or 0.0 for x in npos[:4]))} | "
                    f"{n['concentration']['frac_elements_worse']:.0%} | {sh(od[0]['increase_share'])} / "
                    f"{sh(sum(x['increase_share'] or 0.0 for x in opos[:4]))} | "
                    f"{sm[ref]['per_pair']['sign_flips']} -> {sm[last]['per_pair']['sign_flips']} |")
        lines.append("")

    h, q = L // 2, (3 * L) // 4
    groups = [(g, s) for g, s in (("0", slice(0, 1)), ("1", slice(1, 2)), (f"2-{h - 1}", slice(2, h)),
                                  (f"{h}-{q - 1}", slice(h, q)), (f"{q}-{L - 1}", slice(q, L))) if s.start < s.stop]
    for f in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:
        if not (f.startswith("generalization_") and f.endswith(".json")):
            continue
        g = load_json(os.path.join(OUT, f))
        if "generalization" not in out:
            out["generalization"] = {}
            lines += ["## Per-layer generalization (own propagated stream; refined vs start codes at that layer)", "",
                      "Change of the error from refining the layer, on the calibration tokens vs held-out windows "
                      "(error-weighted over the layer group).", "",
                      "| arm | layers | pre-norm calib | pre-norm held-out | after RMSNorm calib | after RMSNorm "
                      "held-out | after o_proj calib | after o_proj held-out |", "|---|---|---|---|---|---|---|---|"]
        out["generalization"][g["arm"]] = g["per_layer"]
        for name, sl in groups:
            sel = g["per_layer"][sl]

            def agg(split, k):  # sum refined / sum start - 1
                return sum(r[split]["refined"][k] for r in sel) / sum(r[split]["start"][k] for r in sel) - 1
            lines.append(f"| {g['arm']} | {name} | " + " | ".join(
                f"{agg(sp, k):+.1%}" for k in ("pre", "norm", "out") for sp in ("calibration", "heldout")) + " |")
    if "generalization" in out:
        lines.append("")

    edits = load_json(os.path.join(OUT, "edits.json"))
    if edits:
        lines += ["## Edits vs the start", "", "| arm | changed Q | changed K | 2-step share Q / K | "
                  "||dW||/||W|| Q / K | ||W-Wfp|| / GPTQ's Q / K |", "|---|---|---|---|---|---|"]
        for n, r in edits.items():
            q_, k_ = r["total"]["q"], r["total"]["k"]
            lines.append(f"| {n} | {q_['changed']} | {k_['changed']} | {q_['frac_two_step']:.2f} / "
                         f"{k_['frac_two_step']:.2f} | {q_['disp_rel_w']:.3f} / {k_['disp_rel_w']:.3f} | "
                         f"{q_['weight_error_ratio']:.3f} / {k_['weight_error_ratio']:.3f} |")
        lines.append("")

    reps = {}
    rdir = os.path.join(OUT, "replay")
    files = sorted(os.listdir(rdir)) if os.path.isdir(rdir) else []
    for f in files:
        r = load_json(os.path.join(rdir, f))
        reps[r["layer"]] = dict(runs={k: dict(summary=v["summary"], rollbacks=v["rollbacks"],
                                              codes_match_arm_checkpoint=v["codes_match_arm_checkpoint"])
                                      for k, v in r["runs"].items()},
                                f32_vs_f64_code_differences=r["float32_vs_float64_code_differences"])
    if reps:
        lines += ["## Replay vs exhaustive direct-forward scoring", "",
                  "| layer | trace | side | visits | formula != optimum (choice / accept) | formula max excess | "
                  "ReQuant != optimum (choice / accept) | ReQuant max / mean excess | mean optimum gain | "
                  "max abs(model - direct) | codes match the arm |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for li, rr in sorted(reps.items()):
            for trace, run in rr["runs"].items():
                for s, sm in run["summary"].items():
                    m = run["codes_match_arm_checkpoint"]
                    lines.append(
                        f"| {li} | {trace} | {s} | {sm['visits']} | {sm['formula_vs_optimum_choice_disagree']} / "
                        f"{sm['formula_vs_optimum_acceptance_disagree']} | {sm['formula_max_excess']:.3g} | "
                        f"{sm['requant_vs_optimum_choice_disagree']} / "
                        f"{sm['requant_vs_optimum_acceptance_disagree']} | {sm['requant_max_excess']:.3g} / "
                        f"{sm['requant_mean_excess']:.3g} | {sm['mean_optimum_gain']:.3g} | "
                        f"{sm['max_abs_model_minus_direct']:.3g} | {'' if m is None else m[s]} |")
        lines += ["", "### Random visits only (uniform over the run's visits)", "",
                  "| layer | trace | side | visits | formula != optimum | ReQuant != optimum | ReQuant moves | "
                  "of which raise the readout loss | optimum moves | ReQuant excess / optimum gain (sums) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for li in sorted(reps):
            full = load_json(os.path.join(rdir, f"layer{li}.json"))
            for trace, run in full["runs"].items():
                for s in "qk":
                    rs = [r for r in run["rows"] if r["side"] == s and r["kind"] == "random"]
                    if not rs:
                        continue
                    rq = [r for r in rs if r["requant_step"] != 0]
                    up = sum(r["exact"][str(r["requant_step"])] > 0 for r in rq)
                    ratio = sum(r["requant_excess"] for r in rs) / max(sum(-r["optimum_gain"] for r in rs), 1e-300)
                    rand = dict(visits=len(rs), formula_ne_opt=sum(r["formula_step"] != r["optimum_step"] for r in rs),
                                requant_ne_opt=sum(r["requant_step"] != r["optimum_step"] for r in rs),
                                requant_moves=len(rq), requant_moves_raising_loss=up,
                                optimum_moves=sum(r["optimum_step"] != 0 for r in rs), excess_over_gain=ratio)
                    reps[li]["runs"][trace].setdefault("random_only", {})[s] = rand
                    lines.append(f"| {li} | {trace} | {s} | {len(rs)} | {rand['formula_ne_opt']} | "
                                 f"{rand['requant_ne_opt']} | {len(rq)} | {up} | {rand['optimum_moves']} | "
                                 f"{ratio:.2f} |")
        lines.append("")
        out["replay"] = reps

    text = "\n".join(lines) + "\n"
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    dump("summary.json", out)
    print(text)


if __name__ == "__main__":
    main()
