#!/usr/bin/env python3
"""GPTQ_plus-style benchmark: PPL (+KL vs FP) and full lm-eval QA.

Runs on 8 GPUs via GPTQ_plus ``distribute_model``. Must be launched with
cwd / ``PYTHONPATH`` pointing at GPTQ_plus-main so local ``./datasets`` resolve.

Example::

    cd /home/mayongge/GPTQ_plus-main
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 MODEL_DEVICE_MAP=cpu \\
      python /home/mayongge/AutoQuant-MoE/scripts/run_gptq_style_benchmark.py \\
        --fp-model ./modelzoo/Qwen3/Qwen3.5-35B-A3B \\
        --quant-model /home/mayongge/AutoQuant-MoE/outputs/qwen35-35b-rtn-rq-norotate \\
        --output-dir /home/mayongge/AutoQuant-MoE/outputs/qwen35-35b-rtn-rq-norotate/gptq_bench \\
        --eval-mode both
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import os
import sys
from collections import OrderedDict
from pathlib import Path

import torch


def _setup_gptq_plus(gptq_root: Path) -> None:
    root = str(gptq_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    os.chdir(root)


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gptq-plus-root", default="/home/mayongge/GPTQ_plus-main")
    p.add_argument("--fp-model", required=True, help="Full-precision HF model path")
    p.add_argument("--quant-model", default=None, help="Quantized HF checkpoint (fake-quant)")
    p.add_argument("--output-dir", required=True)
    p.add_argument(
        "--eval-mode",
        default="both",
        choices=("ppl", "qa", "both"),
        help="ppl: PPL(+KL); qa: lm-eval tasks; both: all",
    )
    p.add_argument(
        "--eval-datasets",
        default="wikitext2,ultrachat_2k,numinamath",
    )
    p.add_argument("--eval-seq-len", type=int, default=2048)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--cache-dir", default=None, help="Default: <gptq-plus>/cache")
    p.add_argument("--lm-eval-batch-size", type=int, default=1)
    p.add_argument(
        "--skip-fp",
        action="store_true",
        help="Skip FP run (still loads FP briefly for KL refs if quant is evaluated)",
    )
    p.add_argument(
        "--skip-quant",
        action="store_true",
        help="Only run FP benchmark",
    )
    p.add_argument(
        "--ppl-chunk-size",
        type=int,
        default=16,
        help="Chunk size for FP self-PPL CE (matches eval_fp_lm_tasks)",
    )
    return p.parse_args()


def _dispatch(model) -> None:
    from utils import dist_utils

    n_gpu = torch.cuda.device_count()
    if n_gpu <= 0:
        raise RuntimeError("No CUDA devices visible")
    if n_gpu == 1:
        model.cuda()
        logging.info("Model on single GPU")
    else:
        logging.info("dispatch_model across %d GPUs", n_gpu)
        dist_utils.distribute_model(model)


def _free_model(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_analyzer(model_path: str, seq_len: int):
    from utils import model_utils

    logging.info("Loading model from %s (MODEL_DEVICE_MAP=%s)", model_path, os.environ.get("MODEL_DEVICE_MAP", "cpu"))
    analyzer = model_utils.ModelAnalyzer(model_path, seq_len)
    analyzer.model.eval()
    _dispatch(analyzer.model)
    return analyzer


def _nsamples_from_loader(testenc, eval_seq_len: int) -> int:
    return int(testenc.input_ids.numel() // eval_seq_len)


@torch.no_grad()
def _clone_lm_head(src, device: torch.device, dtype=torch.float32) -> "torch.nn.Linear":
    """Fresh nn.Linear with copied weights (no Accelerate hooks)."""
    import torch.nn as nn

    weight = src.weight.detach().to(device=device, dtype=dtype)
    bias = None
    if getattr(src, "bias", None) is not None:
        bias = src.bias.detach().to(device=device, dtype=dtype)
    head = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None, device=device, dtype=dtype)
    with torch.no_grad():
        head.weight.copy_(weight)
        if bias is not None:
            head.bias.copy_(bias)
    return head.eval()


@torch.no_grad()
def _ppl_from_hidden(
    model,
    hidden_list,
    input_ids,
    ppl_chunk_size: int,
    head_dev: torch.device,
) -> float:
    """PPL from pre-lm_head hidden states (chunked CE on a hook-free lm_head)."""
    # Use cuda:0 for head math; do not move the dispatched model.lm_head.
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    lm_head = _clone_lm_head(model.lm_head, device)
    nlls = []
    chunk_size = max(1, int(ppl_chunk_size))
    for logits, ids in zip(hidden_list, input_ids):
        hidden = logits.detach().to(device=device, dtype=torch.float32)
        labels = ids.detach().to(device)
        chunk_nlls = []
        for start in range(0, max(0, hidden.shape[0] - 1), chunk_size):
            end = min(hidden.shape[0] - 1, start + chunk_size)
            if end <= start:
                continue
            chunk_logits = lm_head(hidden[start:end])
            chunk_labels = labels[start + 1 : end + 1]
            chunk_loss = torch.nn.functional.cross_entropy(
                chunk_logits, chunk_labels, reduction="none"
            )
            chunk_nlls.append(chunk_loss.float())
            del chunk_logits, chunk_labels, chunk_loss
        if chunk_nlls:
            nlls.append(torch.cat(chunk_nlls).mean().unsqueeze(0))
        del hidden, labels, chunk_nlls
    del lm_head
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return float(torch.exp(torch.cat(nlls).mean()).item())


@torch.no_grad()
def _cache_fp_refs_and_ppl(
    args_ns,
    analyzer,
    datasets: list[str],
    cache_dir: Path,
    ppl_chunk_size: int,
    compute_ppl: bool,
) -> tuple[dict, object, dict]:
    """One FP forward per dataset: cache refs for KL and optionally compute FP PPL.

    Matches ``eval_fp_lm_tasks.run_kl_ppl_eval`` for PPL, and writes the same
    ``ref_logits`` cache files that ``eval_utils.get_ref_logits`` expects.
    """
    from utils import data_utils, eval_utils, model_utils, memory_utils

    args_ns.cache_dir = str(cache_dir)
    args_ns.rotate = False
    args_ns.model_name = os.path.basename(os.path.abspath(args_ns.model.rstrip("/")))
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "ref_logits").mkdir(parents=True, exist_ok=True)

    model = analyzer.model
    orig_device = next(model.parameters()).device
    model_parallel = model_utils.model_uses_hf_device_map(model)
    head_dev = (
        model_utils.module_primary_device(model.lm_head)
        if model_parallel
        else torch.device("cuda")
    )
    fwd_dev = torch.device("cuda")

    test_loader_dict, ref_logits_dict = {}, {}
    fp_ppl = OrderedDict()
    for name in datasets:
        test_loader = data_utils.get_loaders(
            name,
            split="test",
            tokenizer=analyzer.tokenizer,
            seq_len=args_ns.eval_seq_len,
            num_samples=1,
        )
        test_loader_dict[name] = test_loader
        cache_path = Path(eval_utils.ref_logits_cache_path(args_ns, name))

        if cache_path.is_file():
            logging.info("[FP] Loading cached reference logits for %s...", name)
            ref_logits = torch.load(cache_path, map_location="cpu", weights_only=False)
            # Still need input_ids for PPL labels
            input_ids = test_loader.input_ids
            nsamples = input_ids.numel() // args_ns.eval_seq_len
            input_ids = input_ids[:, : nsamples * args_ns.eval_seq_len].view(
                nsamples, args_ns.eval_seq_len
            )
        else:
            logging.info("[FP] Generating reference logits for %s...", name)
            ref_logits, input_ids = eval_utils._get_logits(
                args_ns, analyzer, test_loader, fwd_dev
            )
            ref_logits = ref_logits.cpu()
            torch.save(ref_logits, cache_path)
            memory_utils.cleanup_memory()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        ref_logits_dict[name] = ref_logits
        logging.info(
            "[FP] ref logits ready for %s: shape=%s nsamples≈%d",
            name,
            tuple(ref_logits.shape),
            ref_logits.shape[0],
        )
        if compute_ppl:
            ppl = _ppl_from_hidden(
                model, ref_logits, input_ids, ppl_chunk_size, head_dev
            )
            fp_ppl[f"PPL-{name}"] = ppl
            logging.info("[FP] PPL-%s = %.4f", name, ppl)

    # Plain CPU lm_head for later KL (no Accelerate hooks).
    orig_lm_head = _clone_lm_head(model.lm_head, torch.device("cpu"))
    memory_utils.cleanup_memory()
    return {"loaders": test_loader_dict, "refs": ref_logits_dict}, orig_lm_head, fp_ppl


@torch.no_grad()
def _quant_kl_ppl(args_ns, analyzer, orig_lm_head, loaders, refs, datasets: list[str]) -> dict:
    """Quant PPL + top-20 KL vs FP refs (GPTQ_plus metric) with hook-free lm_heads."""
    import torch.nn.functional as F
    from utils import eval_utils, memory_utils

    model = analyzer.model
    fwd_dev = torch.device("cuda")
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    q_head = _clone_lm_head(model.lm_head, device)
    # orig_lm_head is already a plain nn.Linear on CPU
    fp_head = orig_lm_head.to(device=device, dtype=torch.float32).eval()
    chunk_size = 16

    out = OrderedDict()
    for name in datasets:
        logging.info("[Quant] KL&PPL on %s", name)
        logits_list, input_ids_list = eval_utils._get_logits(
            args_ns, analyzer, loaders[name], fwd_dev
        )
        logits_list = logits_list.cpu()
        memory_utils.cleanup_memory()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        ref_logits_list = refs[name]
        kl_acc = 0.0
        nlls = []
        n = 0
        for logits, ref_logits, input_ids in zip(logits_list, ref_logits_list, input_ids_list):
            hidden_q = logits.to(device=device, dtype=torch.float32)
            hidden_r = ref_logits.to(device=device, dtype=torch.float32)
            labels = input_ids.to(device)
            chunk_nlls = []
            for start in range(0, max(0, hidden_q.shape[0] - 1), chunk_size):
                end = min(hidden_q.shape[0] - 1, start + chunk_size)
                if end <= start:
                    continue
                q_logits = q_head(hidden_q[start:end])
                chunk_labels = labels[start + 1 : end + 1]
                chunk_nlls.append(
                    F.cross_entropy(q_logits, chunk_labels, reduction="none").float()
                )
                r_logits = fp_head(hidden_r[start:end])
                r_top, indices = r_logits.topk(20, dim=-1, sorted=False)
                q_top = q_logits.gather(-1, indices)
                kl_acc += float(
                    F.kl_div(
                        F.log_softmax(q_top, dim=-1),
                        F.softmax(r_top, dim=-1),
                        reduction="none",
                    )
                    .float()
                    .sum(-1)
                    .mean()
                    .item()
                )
                n += 1
                del q_logits, r_logits, r_top, indices, q_top, chunk_labels
            if chunk_nlls:
                nlls.append(torch.cat(chunk_nlls).mean().unsqueeze(0))
            del hidden_q, hidden_r, labels, chunk_nlls

        ppl = float(torch.exp(torch.cat(nlls).mean()).item())
        kl_loss = kl_acc / max(n, 1)
        out[f"PPL-{name}"] = ppl
        out[f"KL-{name}"] = kl_loss
        logging.info("[Quant] %s: PPL=%.4f KL=%.4e", name, ppl, kl_loss)
        del logits_list, input_ids_list, nlls
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    del q_head, fp_head
    return out


def _run_qa(model, tokenizer, batch_size: int, tag: str) -> dict:
    from utils import eval_utils

    logging.info("[%s] lm-eval QA tasks (batch_size=%d)", tag, batch_size)
    # eval_utils.qa_eval logs a table; capture by re-implementing thin wrapper that returns dict
    import lm_eval
    from lm_eval import utils as lm_eval_utils
    from lm_eval.models.huggingface import HFLM

    os.environ.setdefault("TQDM_DISABLE", "1")
    hflm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    hflm.pretrained = getattr(model.config, "_name_or_path", "local-model")

    tasks = [
        "piqa",
        "hellaswag",
        "arc_easy",
        "arc_challenge",
        "winogrande",
        "openbookqa",
        "social_iqa",
        "boolq",
        "lambada_openai",
        "ceval-valid",
    ]
    custom = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "GPTQ_plus-main", "datasets", "lm_eval_configs", "tasks")
    )
    # Prefer GPTQ_plus cwd-relative path
    custom2 = os.path.abspath(os.path.join(os.getcwd(), "datasets", "lm_eval_configs", "tasks"))
    tm_kwargs = {"include_defaults": True}
    for d in (custom2, custom):
        if os.path.isdir(d):
            tm_kwargs["include_path"] = d
            break
    task_manager = lm_eval.tasks.TaskManager(**tm_kwargs)
    task_names = lm_eval_utils.pattern_match(tasks, task_manager.all_tasks)

    results = {}
    for task_name in task_names:
        logging.info("[%s] Evaluating %s ...", tag, task_name)
        hflm.batch_size_per_gpu = batch_size
        try:
            result = lm_eval.simple_evaluate(
                hflm, tasks=[task_name], task_manager=task_manager
            )["results"][task_name]
        except Exception as e:  # noqa: BLE001
            logging.warning("[%s] skip %s: %s", tag, task_name, e)
            continue
        acc = round(result.get("acc_norm,none", result.get("acc,none", 0.0)) * 100, 2)
        results[task_name] = acc
        logging.info("[%s] %s acc=%.2f%%", tag, task_name, acc)
    if results:
        results["acc_avg"] = round(sum(results.values()) / len(results), 2)
    return results


def _save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logging.info("Wrote %s", path)


def main() -> None:
    args = _parse_args()
    gptq_root = Path(args.gptq_plus_root)
    _setup_gptq_plus(gptq_root)
    os.environ.setdefault("MODEL_DEVICE_MAP", "cpu")

    from utils.log_utils import init_logging

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    init_logging(str(out_dir / "logs"))
    logging.info("CUDA_VISIBLE_DEVICES=%s n_gpu=%d", os.environ.get("CUDA_VISIBLE_DEVICES"), torch.cuda.device_count())

    datasets = [x.strip() for x in args.eval_datasets.split(",") if x.strip()]
    cache_dir = Path(args.cache_dir or (gptq_root / "cache"))

    # Namespace compatible with eval_utils / data_utils
    class NS:
        pass

    ns = NS()
    ns.eval_seq_len = args.eval_seq_len
    ns.eval_datasets = datasets
    ns.cache_dir = str(cache_dir)
    ns.rotate = False
    ns.model = args.fp_model
    ns.model_name = os.path.basename(os.path.abspath(args.fp_model.rstrip("/")))

    summary = {
        "fp_model": args.fp_model,
        "quant_model": args.quant_model,
        "eval_datasets": datasets,
        "eval_seq_len": args.eval_seq_len,
        "n_gpu": torch.cuda.device_count(),
    }

    ref_pack = None
    orig_lm_head = None

    # ---- FP ----
    need_fp_load = (not args.skip_fp) or (
        args.quant_model and not args.skip_quant and args.eval_mode in ("ppl", "both")
    )
    if need_fp_load:
        analyzer = _load_analyzer(args.fp_model, args.seq_len)
        fp_metrics = {}
        if args.eval_mode in ("ppl", "both"):
            want_ppl = not args.skip_fp
            want_refs = bool(args.quant_model) and not args.skip_quant
            if want_ppl or want_refs:
                ref_pack, orig_lm_head, fp_ppl = _cache_fp_refs_and_ppl(
                    ns,
                    analyzer,
                    datasets,
                    cache_dir,
                    args.ppl_chunk_size,
                    compute_ppl=want_ppl,
                )
                if want_ppl:
                    fp_metrics.update(fp_ppl)
                if orig_lm_head is not None:
                    orig_lm_head.cpu()
        if not args.skip_fp and args.eval_mode in ("qa", "both"):
            fp_metrics["qa"] = _run_qa(
                analyzer.model, analyzer.tokenizer, args.lm_eval_batch_size, "FP"
            )
        if not args.skip_fp:
            summary["fp"] = fp_metrics
            _save(out_dir / "fp_results.json", fp_metrics)
        _free_model(analyzer.model)
        del analyzer
        gc.collect()

    # ---- Quant ----
    if args.quant_model and not args.skip_quant:
        analyzer = _load_analyzer(args.quant_model, args.seq_len)
        q_metrics = {}
        if args.eval_mode in ("ppl", "both"):
            if ref_pack is None or orig_lm_head is None:
                logging.info("Reloading FP to build KL reference caches...")
                fp_an = _load_analyzer(args.fp_model, args.seq_len)
                ref_pack, orig_lm_head, _ = _cache_fp_refs_and_ppl(
                    ns,
                    fp_an,
                    datasets,
                    cache_dir,
                    args.ppl_chunk_size,
                    compute_ppl=False,
                )
                orig_lm_head.cpu()
                _free_model(fp_an.model)
                del fp_an
                gc.collect()
            q_metrics.update(
                _quant_kl_ppl(
                    ns,
                    analyzer,
                    orig_lm_head,
                    ref_pack["loaders"],
                    ref_pack["refs"],
                    datasets,
                )
            )
        if args.eval_mode in ("qa", "both"):
            q_metrics["qa"] = _run_qa(
                analyzer.model, analyzer.tokenizer, args.lm_eval_batch_size, "Quant"
            )
        summary["quant"] = q_metrics
        _save(out_dir / "quant_results.json", q_metrics)
        _free_model(analyzer.model)

    _save(out_dir / "summary.json", summary)
    logging.info("Done. Summary:\n%s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
