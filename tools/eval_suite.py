#!/usr/bin/env python3
"""Verified layerwise evaluation suite: per-window NLL, pooled PPL, Full-vocab KL, and KL@20.

Uses AutoQuant's eval.model_loader (restoring ActQuant & OnlineHadamard wrappers)
and eval.layerwise.get_hidden_states so large models never need full-model VRAM.
Caches teacher post-norm hidden states & lm_head once per (FP model, corpus, seq_len).
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from eval.data import get_test_encoding, eval_windows
from eval.layerwise import get_hidden_states
from eval.model_loader import load_eval_model
from auto_quant.modeling.analyzer import ModelAnalyzer
import gc
def cleanup_memory(): gc.collect(); torch.cuda.empty_cache()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()


def load_eval_windows(tokenizer, corpus: str, split: str, seq_len: int, dataset_root: Path):
    if corpus == "wikitext2" and split == "validation":
        from auto_quant.calibration.text_data import get_dataset_texts
        texts = get_dataset_texts(tokenizer, "wikitext2", "validation", datasets_root=dataset_root)
        enc = tokenizer("\n\n".join(texts), return_tensors="pt").input_ids[0]
        n = enc.numel() // seq_len
        return enc[: n * seq_len].view(n, seq_len).contiguous()
    if split != "test":
        raise ValueError(f"Unsupported split {split} for corpus {corpus}")
    ids = get_test_encoding(tokenizer, corpus, dataset_root=dataset_root, use_cache=True)
    toks = eval_windows(ids, seq_len, max_batches=None)
    return toks.contiguous()


def get_or_build_ref_hidden(
    fp_model_path: Path,
    corpus: str,
    split: str,
    seq_len: int,
    windows: torch.Tensor,
    ref_cache_dir: Path,
    device: torch.device,
):
    cfg_sha = sha256_file(fp_model_path / "config.json")[:12]
    win_sha = hash_tensor(windows)[:12]
    tag = f"{fp_model_path.name}_{cfg_sha}_{corpus}_{split}_L{seq_len}_W{windows.shape[0]}_{win_sha}"
    hidden_path = ref_cache_dir / f"{tag}_hidden.pt"
    head_path = ref_cache_dir / f"{fp_model_path.name}_{cfg_sha}_lm_head.pt"
    ref_cache_dir.mkdir(parents=True, exist_ok=True)
    lock_p = ref_cache_dir / f".{tag}.lock"
    with open(lock_p, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if hidden_path.is_file() and head_path.is_file():
            ref_hidden = torch.load(hidden_path, map_location="cpu", weights_only=True)
            head_state = torch.load(head_path, map_location="cpu", weights_only=True)
            return ref_hidden, head_state, str(hidden_path)
        model, _ = load_eval_model(fp_model_path, dtype=torch.bfloat16, device_map="cpu")
        ref_hidden, _ = get_hidden_states(model, windows.reshape(1, -1), seq_len=seq_len, device=device)
        lm_head = ModelAnalyzer(model).get_lm_head()
        head_state = {k: v.detach().cpu().clone() for k, v in lm_head.state_dict().items()}
        tmp_h = hidden_path.with_suffix(".pt.tmp")
        torch.save(ref_hidden, tmp_h)
        os.replace(tmp_h, hidden_path)
        if not head_path.is_file():
            tmp_l = head_path.with_suffix(".pt.tmp")
            torch.save(head_state, tmp_l)
            os.replace(tmp_l, head_path)
        del model
        cleanup_memory()
        return ref_hidden, head_state, str(hidden_path)

@torch.no_grad()
def score_windows(
    q_hidden: torch.Tensor,
    ref_hidden: torch.Tensor | None,
    windows: torch.Tensor,
    q_lm_head: torch.nn.Module,
    ref_lm_head: torch.nn.Module | None,
    device: torch.device,
    chunk_size: int = 32,
    top_k: int = 20,
    is_self_ref: bool = False,
):
    q_lm_head = q_lm_head.to(device)
    if ref_lm_head is not None and not is_self_ref:
        ref_lm_head = ref_lm_head.to(device)

    per_window = []
    total_nll = 0.0
    total_targets = 0
    total_full_kl = 0.0
    total_topk_kl = 0.0
    total_kl_tokens = 0
    total_topk_tokens = 0

    for i in range(windows.shape[0]):
        qh = q_hidden[i].to(device)
        rh = ref_hidden[i].to(device) if (ref_hidden is not None and not is_self_ref) else None
        ids = windows[i].to(device)
        seq_len = qh.shape[0]
        n_pred = seq_len - 1

        win_nll = 0.0
        win_full_kl = 0.0
        win_topk_kl = 0.0

        for start in range(0, seq_len, chunk_size):
            end = min(seq_len, start + chunk_size)
            q_logits = q_lm_head(qh[start:end]).float()
            # Next-token NLL on positions < seq_len - 1
            pred_end = min(end, n_pred)
            if pred_end > start:
                n_sub = pred_end - start
                loss = F.cross_entropy(q_logits[:n_sub], ids[start + 1 : pred_end + 1], reduction="sum")
                win_nll += float(loss.item())

            if is_self_ref:
                pass
            elif rh is not None and ref_lm_head is not None:
                r_logits = ref_lm_head(rh[start:end]).float()
                # Full-vocab teacher->student KL over valid prediction positions (0..seq_len-2)
                if pred_end > start:
                    n_sub = pred_end - start
                    r_logp = F.log_softmax(r_logits[:n_sub], dim=-1)
                    q_logp = F.log_softmax(q_logits[:n_sub], dim=-1)
                    r_p = r_logp.exp()
                    fkl = (r_p * (r_logp - q_logp)).sum(dim=-1).sum()
                    win_full_kl += float(fkl.item())
                # Top-20 KL (matching eval/layerwise.py definition: all seq_len positions, renormalized top-20)
                r_topk, idx = r_logits.topk(top_k, dim=-1, sorted=False)
                q_g = q_logits.gather(-1, idx)
                tkl = F.kl_div(F.log_softmax(q_g, dim=-1), F.softmax(r_topk, dim=-1), reduction="none").sum(dim=-1).sum()
                win_topk_kl += float(tkl.item())
                del r_logits
            del q_logits

        w_hash = hash_tensor(windows[i])[:16]
        per_window.append({
            "window_id": i,
            "token_hash": w_hash,
            "valid_targets": n_pred,
            "nll_sum": win_nll,
            "mean_nll": win_nll / n_pred,
            "full_kl_sum": 0.0 if is_self_ref else win_full_kl,
            "full_kl_mean": 0.0 if is_self_ref else (win_full_kl / n_pred),
            "kl20_sum": 0.0 if is_self_ref else win_topk_kl,
            "kl20_mean": 0.0 if is_self_ref else (win_topk_kl / seq_len),
        })
        total_nll += win_nll
        total_targets += n_pred
        total_full_kl += 0.0 if is_self_ref else win_full_kl
        total_topk_kl += 0.0 if is_self_ref else win_topk_kl
        total_kl_tokens += n_pred
        total_topk_tokens += seq_len

    q_lm_head.cpu()
    if ref_lm_head is not None and not is_self_ref:
        ref_lm_head.cpu()
    cleanup_memory()

    mean_nll = total_nll / max(total_targets, 1)
    ppl = math.exp(mean_nll)
    full_kl = 0.0 if is_self_ref else (total_full_kl / max(total_kl_tokens, 1))
    kl20 = 0.0 if is_self_ref else (total_topk_kl / max(total_topk_tokens, 1))
    return {
        "windows": int(windows.shape[0]),
        "seq_len": int(windows.shape[1]),
        "valid_targets": int(total_targets),
        "nll_sum": total_nll,
        "mean_nll": mean_nll,
        "ppl": ppl,
        "full_vocab_kl": full_kl,
        "kl_at_20": kl20,
        "window_tokens_sha256": hash_tensor(windows),
        "per_window": per_window,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--fp-model-path", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--dataset-root", default="/home/mayongge/dataset")
    ap.add_argument("--ref-cache-dir", default="/share/requant_124_study_20261217/ref_cache")
    ap.add_argument("--specs", default="wikitext2:test:2048,wikitext2:test:1024,wikitext2:validation:2048,ultrachat_2k:test:2048,numinamath:test:2048")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--is-bf16-ref", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    model_path = Path(args.model_path).resolve()
    fp_path = Path(args.fp_model_path).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_root = Path(args.dataset_root).resolve()
    ref_cache_dir = Path(args.ref_cache_dir).resolve()
    dev = torch.device(args.device)

    tokenizer = AutoTokenizer.from_pretrained(str(fp_path), trust_remote_code=True)
    model, ckpt_cfg = load_eval_model(model_path, dtype=torch.bfloat16, device_map="cpu")
    q_lm_head = ModelAnalyzer(model).get_lm_head()

    summary = {
        "model_path": str(model_path),
        "fp_model_path": str(fp_path),
        "is_bf16_ref": bool(args.is_bf16_ref),
        "restore_cfg": {
            "rotate": bool(ckpt_cfg.rotate),
            "rotation_mode": str(ckpt_cfg.rotation_mode),
            "online_compensation": bool(ckpt_cfg.online_compensation),
            "a_bits": int(ckpt_cfg.a_bits),
        },
        "metrics": {},
    }

    import copy
    for spec in [s.strip() for s in args.specs.split(",") if s.strip()]:
        corpus, split, seq_s = spec.split(":")
        seq_len = int(seq_s)
        ts = time.time()
        windows = load_eval_windows(tokenizer, corpus, split, seq_len, ds_root)
        q_hidden, _ = get_hidden_states(model, windows.reshape(1, -1), seq_len=seq_len, device=dev)
        ref_hidden = None
        ref_lm_head = None
        ref_cache_path = None
        if not args.is_bf16_ref:
            ref_hidden, head_state, ref_cache_path = get_or_build_ref_hidden(
                fp_path, corpus, split, seq_len, windows, ref_cache_dir, dev
            )
            ref_lm_head = copy.deepcopy(q_lm_head).cpu()
            ref_lm_head.load_state_dict(head_state)
        else:
            # Also save as ref cache for downstream quant runs!
            cfg_sha = sha256_file(fp_path / "config.json")[:12]
            win_sha = hash_tensor(windows)[:12]
            tag = f"{fp_path.name}_{cfg_sha}_{corpus}_{split}_L{seq_len}_W{windows.shape[0]}_{win_sha}"
            ref_cache_dir.mkdir(parents=True, exist_ok=True)
            hp = ref_cache_dir / f"{tag}_hidden.pt"
            lp = ref_cache_dir / f"{fp_path.name}_{cfg_sha}_lm_head.pt"
            if not hp.is_file():
                tmp = hp.with_suffix(".pt.tmp")
                torch.save(q_hidden, tmp)
                os.replace(tmp, hp)
            if not lp.is_file():
                tmp = lp.with_suffix(".pt.tmp")
                torch.save({k: v.detach().cpu().clone() for k, v in q_lm_head.state_dict().items()}, tmp)
                os.replace(tmp, lp)
            ref_cache_path = str(hp)

        res = score_windows(
            q_hidden, ref_hidden, windows, q_lm_head, ref_lm_head, dev, is_self_ref=args.is_bf16_ref
        )
        res["corpus"] = corpus
        res["split"] = split
        res["ref_cache_path"] = ref_cache_path
        res["elapsed_s"] = round(time.time() - ts, 2)
        ev_file = out_dir / f"eval_{corpus}_{split}_L{seq_len}.json"
        ev_file.write_text(json.dumps(res, indent=2) + "\n")
        key = f"{corpus}:{split}:L{seq_len}"
        summary["metrics"][key] = {
            k: v for k, v in res.items() if k != "per_window"
        }
        summary["metrics"][key]["evidence_path"] = str(ev_file)
        print(
            f"[EVAL] {key}: W={res['windows']} targets={res['valid_targets']} "
            f"mean_nll={res['mean_nll']:.6f} PPL={res['ppl']:.6f} "
            f"full_KL={res['full_vocab_kl']:.6e} KL@20={res['kl_at_20']:.6e} ({res['elapsed_s']}s)",
            flush=True,
        )
        del q_hidden, ref_hidden, ref_lm_head
        cleanup_memory()

    summary["total_eval_s"] = round(time.time() - t0, 2)
    summary["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3) if dev.type == "cuda" else 0.0
    summary["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved(dev) / (1024**3), 3) if dev.type == "cuda" else 0.0
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[EVAL DONE] {out_dir / 'eval_summary.json'} ({summary['total_eval_s']}s)", flush=True)


if __name__ == "__main__":
    main()
