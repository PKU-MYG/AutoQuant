#!/usr/bin/env python3
"""Layerwise WikiText-2 test PPL + Full-vocabulary KL(BF16 || Quantized) + KL@20.

Reloads exported checkpoints through AutoQuant's official `eval.model_loader.load_eval_model`,
verifies restored inference wrappers (QuaRot R4 OnlineHadamard, LocalRotation, ActQuant, KeyCache),
and caches FP BF16 teacher hidden states & lm_head once per model.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

import auto_quant
from auto_quant.algorithms.quantization.act import ActQuantWrapper
from auto_quant.algorithms.quantization.key_cache import key_quantizers
from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear
from auto_quant.modeling.analyzer import ModelAnalyzer
from eval.data import eval_windows, get_test_encoding
from eval.layerwise import get_hidden_states
from eval.model_loader import load_eval_model

assert Path(auto_quant.__file__).resolve().is_relative_to(REPO_ROOT.resolve()), f"Wrong auto_quant: {auto_quant.__file__}"


def cleanup_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()


def load_eval_windows(tokenizer, corpus: str, split: str, seq_len: int, dataset_root: Path) -> torch.Tensor:
    if split != "test":
        raise ValueError(f"Unsupported split {split!r}")
    ids = get_test_encoding(tokenizer, corpus, dataset_root=dataset_root, use_cache=True)
    return eval_windows(ids, seq_len, max_batches=None).contiguous()


def count_wrappers(model) -> dict[str, int]:
    n_oh = sum(1 for _, m in model.named_modules() if isinstance(m, OnlineHadamardLinear))
    has_local = int(getattr(model, "_local_rotation", None) is not None)
    n_aq = sum(1 for _, m in model.named_modules() if isinstance(m, ActQuantWrapper))
    n_kq = len(key_quantizers(model))
    n_tensors = sum(1 for p in model.state_dict().values() if p.dim() > 0)
    return {
        "online_hadamard": n_oh,
        "local_rotation": has_local,
        "act_quant": n_aq,
        "key_cache": n_kq,
        "state_tensors": n_tensors,
    }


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
) -> dict:
    q_lm_head = q_lm_head.to(device)
    if ref_lm_head is not None and not is_self_ref:
        ref_lm_head = ref_lm_head.to(device)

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

        for start in range(0, seq_len, chunk_size):
            end = min(seq_len, start + chunk_size)
            q_logits = q_lm_head(qh[start:end]).float()
            pred_end = min(end, n_pred)
            if pred_end > start:
                n_sub = pred_end - start
                loss = F.cross_entropy(q_logits[:n_sub], ids[start + 1 : pred_end + 1], reduction="sum")
                total_nll += float(loss.item())

            if not is_self_ref and rh is not None and ref_lm_head is not None:
                r_logits = ref_lm_head(rh[start:end]).float()
                if pred_end > start:
                    n_sub = pred_end - start
                    r_logp = F.log_softmax(r_logits[:n_sub], dim=-1)
                    q_logp = F.log_softmax(q_logits[:n_sub], dim=-1)
                    r_p = r_logp.exp()
                    fkl = (r_p * (r_logp - q_logp)).sum(dim=-1).sum()
                    total_full_kl += float(fkl.item())
                r_topk, idx = r_logits.topk(top_k, dim=-1, sorted=False)
                q_g = q_logits.gather(-1, idx)
                tkl = F.kl_div(F.log_softmax(q_g, dim=-1), F.softmax(r_topk, dim=-1), reduction="none").sum(dim=-1).sum()
                total_topk_kl += float(tkl.item())
                del r_logits
            del q_logits

        total_targets += n_pred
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
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--fp-model-path", required=True)
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--ref-cache-dir", required=True)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--is-bf16-ref", action="store_true")
    ap.add_argument("--expect-online-hadamard", type=int, default=None)
    ap.add_argument("--expect-act-quant-min", type=int, default=None)
    args = ap.parse_args()

    out_file = Path(args.output_file).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model_path).resolve()
    fp_path = Path(args.fp_model_path).resolve()
    ds_root = Path(args.dataset_root).resolve()
    ref_cache_dir = Path(args.ref_cache_dir).resolve()
    dev = torch.device(args.device)

    t0 = time.time()
    if dev.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    tokenizer = AutoTokenizer.from_pretrained(str(fp_path), trust_remote_code=True)
    t_load0 = time.time()
    model, ckpt_cfg = load_eval_model(model_path, dtype=torch.bfloat16, device_map="cpu")
    load_s = round(time.time() - t_load0, 3)

    wrappers = count_wrappers(model)
    if args.expect_online_hadamard is not None and wrappers["online_hadamard"] != args.expect_online_hadamard:
        raise RuntimeError(
            f"OnlineHadamard count mismatch: expected {args.expect_online_hadamard}, got {wrappers['online_hadamard']}"
        )
    if args.expect_act_quant_min is not None and wrappers["act_quant"] < args.expect_act_quant_min:
        raise RuntimeError(
            f"ActQuant count too low: expected >= {args.expect_act_quant_min}, got {wrappers['act_quant']}"
        )

    q_lm_head = ModelAnalyzer(model).get_lm_head()
    windows = load_eval_windows(tokenizer, "wikitext2", "test", args.seq_len, ds_root)
    q_hidden, _ = get_hidden_states(model, windows.reshape(1, -1), seq_len=args.seq_len, device=dev)

    ref_hidden = None
    ref_lm_head = None
    ref_cache_path = None
    if not args.is_bf16_ref:
        ref_hidden, head_state, ref_cache_path = get_or_build_ref_hidden(
            fp_path, "wikitext2", "test", args.seq_len, windows, ref_cache_dir, dev
        )
        ref_lm_head = copy.deepcopy(q_lm_head).cpu()
        ref_lm_head.load_state_dict(head_state)
    else:
        cfg_sha = sha256_file(fp_path / "config.json")[:12]
        win_sha = hash_tensor(windows)[:12]
        tag = f"{fp_path.name}_{cfg_sha}_wikitext2_test_L{args.seq_len}_W{windows.shape[0]}_{win_sha}"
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

    metrics = score_windows(
        q_hidden, ref_hidden, windows, q_lm_head, ref_lm_head, dev, is_self_ref=args.is_bf16_ref
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    result = {
        "model_path": str(model_path),
        "fp_model_path": str(fp_path),
        "is_bf16_ref": bool(args.is_bf16_ref),
        "reload_verified": True,
        "load_s": load_s,
        "eval_s": round(time.time() - t0, 3),
        "wrappers": wrappers,
        "restore_cfg": {
            "rotate": bool(ckpt_cfg.rotate),
            "rotation_mode": str(ckpt_cfg.rotation_mode),
            "online_compensation": bool(ckpt_cfg.online_compensation),
            "cross_head_hadamard": bool(ckpt_cfg.cross_head_hadamard),
            "a_bits": int(ckpt_cfg.a_bits),
            "a_asym": bool(ckpt_cfg.a_asym),
            "a_clip_ratio": float(ckpt_cfg.a_clip_ratio),
        },
        "ref_cache_path": ref_cache_path,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3) if dev.type == "cuda" else 0.0,
        **metrics,
    }
    out_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"[LM_EVAL] PPL={result['ppl']:.6f} Full_KL={result['full_vocab_kl']:.6f} "
        f"KL@20={result['kl_at_20']:.6f} wrappers={wrappers} ({result['eval_s']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
