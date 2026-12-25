#!/usr/bin/env python3
"""40-layer streaming mechanistic, MoE routing, and weight shrinkage diagnostics for Qwen3.5-35B-A3B.

Streams one decoder block at a time (teacher + student) on 1 GPU (~6 GiB VRAM peak) over
held-out WikiText-2 validation windows (16 x 2048 = 32,768 tokens), rotating the teacher
block-by-block with identical QuaRot R1+R2 (online_compensation=False, seed=0) on CUDA.

Measures per layer (distinguishing linear_attention vs full_attention):
  - Massive activation max_abs, top-0.1% energy share, relocation counts (>1000 and >5000).
  - Attention writer & gated shared_expert.down_proj: E_local, U, R, signed cross terms,
    top-0.1% mismatch energy share.
  - MoE routing agreement: Top-1 match, Top-8 overlap fraction, Top-8 Jaccard,
    routed-expert sum MSE ||Z_f - Z_q||^2, shared-expert output MSE, gate MSE.
  - Ordinary-token vs massive-token normalized directional error ||nu(Y_f) - nu(Y_q)||^2.
  - Per-module-class weight shrinkage (<Q,W>/||W||^2) and weight NMSE (||W-Q||^2/||W||^2):
    attn_readers, attn_writer, shared_readers, shared_writer, routed_readers, routed_writers.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

SNAP = Path("/home/mayongge/requant_qwen35_35b_a3b_20261223/src/8263d376")
if str(SNAP) not in sys.path:
    sys.path.insert(0, str(SNAP))

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.algorithms.transforms.rotation.transform import StreamingRotation
from auto_quant.calibration.text_data import get_dataset_texts
from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.modeling.block_replay import BlockContext, block_layer_types, capture_per_type_kwargs
from auto_quant.modeling.disk_layerwise import (
    ShardedSafetensorsLoader,
    build_meta_model,
    hydrate_module_,
    hydrate_non_block_modules_,
    release_module_,
)
from auto_quant.modeling.fused_moe import replace_modules as rm

STUDY = Path("/home/mayongge/requant_qwen35_35b_a3b_20261223")
CACHE_TOK = STUDY / "cache" / "qwen35_val_16x2048.pt"


def get_val_windows(fp_model: Path, n_win: int = 16, seq_len: int = 2048) -> torch.Tensor:
    if CACHE_TOK.is_file():
        return torch.load(CACHE_TOK, map_location="cpu", weights_only=True)
    tok = AutoTokenizer.from_pretrained(str(fp_model), trust_remote_code=True)
    texts = get_dataset_texts(tok, "wikitext2", "validation", datasets_root=Path("/home/mayongge/dataset"))
    enc = tok("\n\n".join(texts), return_tensors="pt").input_ids[0]
    n_avail = enc.numel() // seq_len
    w = enc[: min(n_avail, n_win) * seq_len].view(-1, seq_len).contiguous()
    CACHE_TOK.parent.mkdir(parents=True, exist_ok=True)
    torch.save(w, CACHE_TOK)
    return w


def nu(y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    y = y.float()
    d = y.shape[-1]
    return y / torch.sqrt(y.square().sum(dim=-1, keepdim=True) + d * eps)


def top_share(e: torch.Tensor, frac: float = 0.001) -> float:
    tot = float(e.sum().item())
    if tot <= 0.0 or e.numel() == 0:
        return 0.0
    k = max(1, int(round(e.numel() * frac)))
    return float(torch.topk(e, k).values.sum().item() / tot)


def classify_linear(name: str) -> str:
    if ".experts." in name:
        return "routed_writers" if name.endswith("down_proj") else "routed_readers"
    if ".shared_expert." in name:
        return "shared_writer" if name.endswith("down_proj") else "shared_readers"
    if name.endswith(("out_proj", "o_proj")):
        return "attn_writer"
    return "attn_readers"


@torch.no_grad()
def run_diagnostics(fp_dir: Path, q_dir: Path, out_dir: Path, name: str, seed: int = 0) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    windows = get_val_windows(fp_dir, n_win=16, seq_len=2048)
    n_win, seq_len = windows.shape

    fp_loader = ShardedSafetensorsLoader(fp_dir)
    q_loader = ShardedSafetensorsLoader(q_dir)

    fp_model = build_meta_model(fp_dir, dtype=torch.bfloat16)
    q_model = build_meta_model(q_dir, dtype=torch.bfloat16)
    rm.apply_replacements(fp_model)
    rm.apply_replacements(q_model)

    hydrate_non_block_modules_(fp_model, fp_loader, dtype=torch.bfloat16)
    hydrate_non_block_modules_(q_model, q_loader, dtype=torch.bfloat16)

    fp_an = ModelAnalyzer(fp_model)
    q_an = ModelAnalyzer(q_model)

    # Prepare streaming QuaRot R1+R2 (online_compensation=False, exact same seed as quant)
    rot_cfg = RotationConfig(
        enabled=True, mode="quarot", online_compensation=False, seed=seed, tie_gating=False
    )
    stream_rot = StreamingRotation(fp_an, rot_cfg, seed=seed)
    stream_rot.apply_non_block(dev)

    # Capture per-layer-type kwargs (linear_attention vs full_attention)
    layer_types = block_layer_types(q_an)
    per_type, _, _ = capture_per_type_kwargs(q_model, q_an, windows[:1], dev, layer_types)
    rotary_q = q_model.model.rotary_emb.to(dev)
    pos_ids_1 = torch.arange(seq_len, device=dev).unsqueeze(0)

    # Embed initial streams (teacher rotated by R1, student already saved rotated)
    embed_f = fp_an.get_embed_layer().to(dev)
    embed_q = q_an.get_embed_layer().to(dev)
    bs = 4
    h_f = torch.empty((n_win, seq_len, fp_model.config.hidden_size), dtype=torch.bfloat16, device="cpu")
    h_q = torch.empty_like(h_f)
    for s in range(0, n_win, bs):
        e = min(n_win, s + bs)
        ids = windows[s:e].to(dev)
        h_f[s:e] = embed_f(ids).cpu()
        h_q[s:e] = embed_q(ids).cpu()
    embed_f.to("cpu")
    embed_q.to("cpu")
    pos_emb_1 = rotary_q(h_q[:1].to(dev), pos_ids_1)
    torch.cuda.empty_cache()

    fp_layers = fp_an.get_layers()
    q_layers = q_an.get_layers()
    eps = float(getattr(fp_model.config, "rms_norm_eps", 1e-6))

    layer_rows = []
    shrink_agg = {}

    for lidx in range(len(fp_layers)):
        tl = time.time()
        ltype = layer_types[lidx]
        fl = fp_layers[lidx]
        ql = q_layers[lidx]
        hydrate_module_(fl, fp_loader, f"model.layers.{lidx}.", device=dev, dtype=torch.bfloat16)
        hydrate_module_(ql, q_loader, f"model.layers.{lidx}.", device=dev, dtype=torch.bfloat16)
        stream_rot.apply_block(fl, lidx, dev)

        # 1. Weight shrinkage & NMSE by module class
        f_lins = fp_an.find_block_linears(fl)
        q_lins = q_an.find_block_linears(ql)
        cls_stats = {}
        for lname, fm in f_lins.items():
            if lname.endswith("shared_expert_gate") or lname not in q_lins:
                continue
            cls = classify_linear(lname)
            w_f = fm.weight.detach().float()
            w_q = q_lins[lname].weight.detach().float()
            ww = float((w_f * w_f).sum().item())
            qw = float((w_q * w_f).sum().item())
            ee = float(((w_f - w_q).square()).sum().item())
            d = cls_stats.setdefault(cls, [0.0, 0.0, 0.0])
            d[0] += qw; d[1] += ww; d[2] += ee
            a = shrink_agg.setdefault(cls, [0.0, 0.0, 0.0])
            a[0] += qw; a[1] += ww; a[2] += ee
            if cls in ("attn_readers", "attn_writer"):
                key2 = f"{ltype}_{cls}"
                a2 = shrink_agg.setdefault(key2, [0.0, 0.0, 0.0])
                a2[0] += qw; a2[1] += ww; a2[2] += ee

        layer_shrink = {
            k: {"shrink": round(v[0] / max(v[1], 1e-30), 6), "nmse": round(v[2] / max(v[1], 1e-30), 6)}
            for k, v in cls_stats.items()
        }

        # 2. Forward hooks for teacher & student (attention writer, shared_expert, router top-8, routed sum Z)
        attn_w_name = "linear_attn.out_proj" if ltype == "linear_attention" else "self_attn.o_proj"
        f_aw = f_lins[attn_w_name]
        q_aw = q_lins[attn_w_name]
        f_se = f_lins["mlp.shared_expert.down_proj"]
        q_se = q_lins["mlp.shared_expert.down_proj"]

        f_cap, q_cap = {}, {}
        handles = [
            f_aw.register_forward_pre_hook(lambda _m, inp: f_cap.__setitem__("aw_x", inp[0].detach())),
            q_aw.register_forward_pre_hook(lambda _m, inp: q_cap.__setitem__("aw_x", inp[0].detach())),
            fl.post_attention_layernorm.register_forward_pre_hook(lambda _m, inp: f_cap.__setitem__("r", inp[0].detach())),
            ql.post_attention_layernorm.register_forward_pre_hook(lambda _m, inp: q_cap.__setitem__("r", inp[0].detach())),
            f_se.register_forward_pre_hook(lambda _m, inp: f_cap.__setitem__("se_x", inp[0].detach())),
            q_se.register_forward_pre_hook(lambda _m, inp: q_cap.__setitem__("se_x", inp[0].detach())),
            fl.mlp.shared_expert_gate.register_forward_hook(lambda _m, _i, out: f_cap.__setitem__("g", torch.sigmoid(out.detach()))),
            ql.mlp.shared_expert_gate.register_forward_hook(lambda _m, _i, out: q_cap.__setitem__("g", torch.sigmoid(out.detach()))),
        ]
        # Intercept experts_forward for Z and top-8 routing indices
        orig_f_ef = fl.mlp.experts_forward
        orig_q_ef = ql.mlp.experts_forward
        def _wrap_ef(orig, box):
            def wrapped(flat, index, weights):
                box["idx"] = index.detach()
                out = orig(flat, index, weights)
                # The MoE forward adds the gated shared output to this tensor in place right after the call.
                box["Z"] = out.detach().clone()
                return out
            return wrapped
        fl.mlp.experts_forward = _wrap_ef(orig_f_ef, f_cap)
        ql.mlp.experts_forward = _wrap_ef(orig_q_ef, q_cap)

        W_aw_f = f_aw.weight.detach().float()
        W_aw_q = q_aw.weight.detach().float()
        W_se_f = f_se.weight.detach().float()
        W_se_q = q_se.weight.detach().float()

        # Accumulators over all 16*2048 = 32,768 tokens
        aw_e_loc2 = aw_u2 = aw_r2 = aw_eu = aw_er = aw_ur = 0.0
        se_e_loc2 = se_u2 = se_r2 = se_eu = se_er = se_ur = 0.0
        z_mse = sh_mse = g_mse = 0.0
        top1_eq = ov8_sum = jacc_sum = 0.0
        dir_all_sum = dir_ord_sum = dir_mass_sum = 0.0
        n_tok = n_ord = n_mass = 0
        reloc_1k_t = reloc_1k_s = reloc_1k_both = 0
        reloc_5k_t = reloc_5k_s = reloc_5k_both = 0
        max_f = max_q = 0.0
        aw_m2_chunks = []
        se_m2_chunks = []
        y_mse_sum = 0.0

        mask_1 = per_type.get(ltype)
        next_hf = torch.empty_like(h_f)
        next_hq = torch.empty_like(h_q)

        try:
            for s in range(0, n_win, bs):
                e = min(n_win, s + bs)
                b = e - s
                hf_b = h_f[s:e].to(dev)
                hq_b = h_q[s:e].to(dev)
                pe_b = tuple(x.expand(b, -1, -1) for x in pos_emb_1)
                kw = {"position_embeddings": pe_b}
                if mask_1 is not None:
                    kw["attention_mask"] = mask_1.expand(b, *mask_1.shape[1:]) if mask_1.dim() >= 2 else mask_1

                yf_b = fl(hf_b, **kw)
                yq_b = ql(hq_b, **kw)
                if isinstance(yf_b, tuple): yf_b = yf_b[0]
                if isinstance(yq_b, tuple): yq_b = yq_b[0]
                next_hf[s:e] = yf_b.detach().cpu()
                next_hq[s:e] = yq_b.detach().cpu()

                T = b * seq_len
                n_tok += T
                # Attention writer decomposition: E_loc = (W-Q)X_q, U = W(X_f-X_q), R = h_f - h_q
                xf_aw = f_cap["aw_x"].reshape(T, -1).float()
                xq_aw = q_cap["aw_x"].reshape(T, -1).float()
                eloc = xq_aw @ (W_aw_f - W_aw_q).t()
                u_aw = (xf_aw - xq_aw) @ W_aw_f.t()
                r_aw = (hf_b.reshape(T, -1).float() - hq_b.reshape(T, -1).float())
                aw_e_loc2 += float(eloc.square().sum().item())
                aw_u2 += float(u_aw.square().sum().item())
                aw_r2 += float(r_aw.square().sum().item())
                aw_eu += float((eloc * u_aw).sum().item())
                aw_er += float((eloc * r_aw).sum().item())
                aw_ur += float((u_aw * r_aw).sum().item())
                aw_m2_chunks.append((u_aw + r_aw).square().mean(dim=-1).cpu())

                # Shared expert decomposition: D_q = g_q * x_q, D_f = g_f * x_f, R = (r_f-r_q) + (Z_f-Z_q)
                gf = f_cap["g"].reshape(T, 1).float()
                gq = q_cap["g"].reshape(T, 1).float()
                df_se = gf * f_cap["se_x"].reshape(T, -1).float()
                dq_se = gq * q_cap["se_x"].reshape(T, -1).float()
                eloc_s = dq_se @ (W_se_f - W_se_q).t()
                u_se = (df_se - dq_se) @ W_se_f.t()
                zf = f_cap["Z"].reshape(T, -1).float()
                zq = q_cap["Z"].reshape(T, -1).float()
                rf = f_cap["r"].reshape(T, -1).float()
                rq = q_cap["r"].reshape(T, -1).float()
                r_se = (rf - rq) + (zf - zq)
                se_e_loc2 += float(eloc_s.square().sum().item())
                se_u2 += float(u_se.square().sum().item())
                se_r2 += float(r_se.square().sum().item())
                se_eu += float((eloc_s * u_se).sum().item())
                se_er += float((eloc_s * r_se).sum().item())
                se_ur += float((u_se * r_se).sum().item())
                se_m2_chunks.append((u_se + r_se).square().mean(dim=-1).cpu())

                # MoE routing & branch errors
                z_mse += float((zf - zq).square().sum().item())
                sh_mse += float((df_se @ W_se_f.t() - dq_se @ W_se_q.t()).square().sum().item())
                g_mse += float((gf - gq).square().sum().item())
                idx_f = f_cap["idx"].reshape(T, -1)
                idx_q = q_cap["idx"].reshape(T, -1)
                k_top = idx_f.shape[-1]
                top1_eq += float((idx_f[:, 0] == idx_q[:, 0]).float().sum().item())
                # Exact set overlap of top-k experts per token
                ov = (idx_f.unsqueeze(2) == idx_q.unsqueeze(1)).any(dim=2).float().sum(dim=1)
                ov8_sum += float((ov / k_top).sum().item())
                jacc_sum += float((ov / (2 * k_top - ov)).sum().item())

                # Output directional error & massive activations
                yf_2d = yf_b.reshape(T, -1).float()
                yq_2d = yq_b.reshape(T, -1).float()
                y_mse_sum += float((yf_2d - yq_2d).square().sum().item())
                inf_f = yf_2d.abs().amax(dim=-1)
                inf_q = yq_2d.abs().amax(dim=-1)
                max_f = max(max_f, float(inf_f.max().item()))
                max_q = max(max_q, float(inf_q.max().item()))
                t1k, s1k = inf_f > 1000.0, inf_q > 1000.0
                t5k, s5k = inf_f > 5000.0, inf_q > 5000.0
                reloc_1k_t += int((t1k & ~s1k).sum().item())
                reloc_1k_s += int((~t1k & s1k).sum().item())
                reloc_1k_both += int((t1k & s1k).sum().item())
                reloc_5k_t += int((t5k & ~s5k).sum().item())
                reloc_5k_s += int((~t5k & s5k).sum().item())
                reloc_5k_both += int((t5k & s5k).sum().item())

                d_err = (nu(yf_2d, eps) - nu(yq_2d, eps)).square().sum(dim=-1)
                dir_all_sum += float(d_err.sum().item())
                is_mass = t1k | s1k
                n_mass += int(is_mass.sum().item())
                n_ord += int((~is_mass).sum().item())
                if is_mass.any():
                    dir_mass_sum += float(d_err[is_mass].sum().item())
                if (~is_mass).any():
                    dir_ord_sum += float(d_err[~is_mass].sum().item())
        finally:
            for h in handles:
                h.remove()
            fl.mlp.experts_forward = orig_f_ef
            ql.mlp.experts_forward = orig_q_ef

        h_f, h_q = next_hf, next_hq
        release_module_(fl)
        release_module_(ql)
        torch.cuda.empty_cache()

        d_model = fp_model.config.hidden_size
        denom = n_tok * d_model
        row = {
            "layer": lidx,
            "layer_type": ltype,
            "y_mse_per_tok": round(y_mse_sum / n_tok, 4),
            "dir_err_all": round(dir_all_sum / n_tok, 6),
            "dir_err_ord": round(dir_ord_sum / max(n_ord, 1), 6),
            "dir_err_mass1k": round(dir_mass_sum / max(n_mass, 1), 6) if n_mass > 0 else 0.0,
            "max_abs_fp": round(max_f, 2),
            "max_abs_q": round(max_q, 2),
            "mass1k": {"both": reloc_1k_both, "t_only": reloc_1k_t, "s_only": reloc_1k_s},
            "mass5k": {"both": reloc_5k_both, "t_only": reloc_5k_t, "s_only": reloc_5k_s},
            "routing": {
                "top1_agree": round(top1_eq / n_tok, 5),
                "overlap8": round(ov8_sum / n_tok, 5),
                "jaccard8": round(jacc_sum / n_tok, 5),
                "routed_sum_mse": round(z_mse / denom, 6),
                "shared_out_mse": round(sh_mse / denom, 6),
                "gate_mse": round(g_mse / n_tok, 6),
            },
            "attn_writer": {
                "e_loc2": round(aw_e_loc2 / denom, 6), "u2": round(aw_u2 / denom, 6), "r2": round(aw_r2 / denom, 6),
                "dot_eu": round(aw_eu / denom, 6), "dot_er": round(aw_er / denom, 6), "dot_ur": round(aw_ur / denom, 6),
                "top01_m_share": round(top_share(torch.cat(aw_m2_chunks)), 5),
            },
            "shared_writer": {
                "e_loc2": round(se_e_loc2 / denom, 6), "u2": round(se_u2 / denom, 6), "r2": round(se_r2 / denom, 6),
                "dot_eu": round(se_eu / denom, 6), "dot_er": round(se_er / denom, 6), "dot_ur": round(se_ur / denom, 6),
                "top01_m_share": round(top_share(torch.cat(se_m2_chunks)), 5),
            },
            "weight_shrinkage": layer_shrink,
        }
        layer_rows.append(row)
        if lidx in (0, 3, 15, 19, 27, 35, 39):
            print(
                f"  L{lidx:02d} ({ltype[:6]:6s}) ({time.time()-tl:.1f}s) "
                f"L_dir={row['dir_err_all']:.5f} ord={row['dir_err_ord']:.5f} "
                f"ov8={row['routing']['overlap8']:.4f} maxF={max_f:.0f}/maxQ={max_q:.0f} "
                f"top01_aw={row['attn_writer']['top01_m_share']:.3f} top01_se={row['shared_writer']['top01_m_share']:.3f}",
                flush=True,
            )

    summary = {
        "mean_dir_err_all": round(sum(r["dir_err_all"] for r in layer_rows) / len(layer_rows), 6),
        "final_dir_err_all": layer_rows[-1]["dir_err_all"],
        "final_dir_err_ord": layer_rows[-1]["dir_err_ord"],
        "mean_routing_top1": round(sum(r["routing"]["top1_agree"] for r in layer_rows) / len(layer_rows), 5),
        "mean_routing_overlap8": round(sum(r["routing"]["overlap8"] for r in layer_rows) / len(layer_rows), 5),
        "mean_routing_jaccard8": round(sum(r["routing"]["jaccard8"] for r in layer_rows) / len(layer_rows), 5),
        "mean_aw_top01_linear": round(sum(r["attn_writer"]["top01_m_share"] for r in layer_rows if r["layer_type"] == "linear_attention") / 30, 5),
        "mean_aw_top01_full": round(sum(r["attn_writer"]["top01_m_share"] for r in layer_rows if r["layer_type"] == "full_attention") / 10, 5),
        "mean_se_top01": round(sum(r["shared_writer"]["top01_m_share"] for r in layer_rows) / len(layer_rows), 5),
        "max_abs_fp": max(r["max_abs_fp"] for r in layer_rows),
        "max_abs_q": max(r["max_abs_q"] for r in layer_rows),
        "total_reloc5k_t_only": sum(r["mass5k"]["t_only"] for r in layer_rows),
        "total_reloc5k_s_only": sum(r["mass5k"]["s_only"] for r in layer_rows),
        "weight_shrinkage_global": {
            k: {"shrink": round(v[0] / max(v[1], 1e-30), 6), "nmse": round(v[2] / max(v[1], 1e-30), 6)}
            for k, v in sorted(shrink_agg.items())
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    payload = {"name": name, "model": str(q_dir), "fp_model": str(fp_dir), "n_tokens": n_win * seq_len, "summary": summary, "layers": layer_rows}
    out_p = out_dir / "mechanistic_diag.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[q35-mech] DONE {name} in {summary['elapsed_s']}s -> {out_p}", flush=True)
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fp-model", default="/share/models/Qwen3.5-35B-A3B")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run_diagnostics(Path(args.fp_model), Path(args.model), Path(args.out_dir), args.name, args.seed)


if __name__ == "__main__":
    main()
