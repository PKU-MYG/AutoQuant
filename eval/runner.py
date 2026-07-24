"""High-level FP / quant benchmark orchestration."""

from __future__ import annotations

import json
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval.distribute import cleanup_memory, place_model
from eval.kl import eval_kl_ppl
from eval.ppl import eval_ppl_datasets, pretty_print_metrics
from eval.qa import DEFAULT_QA_TASKS, run_qa_eval

logger = logging.getLogger("auto_quant.eval")


def _load_act_quant_config(path: str):
    """Best-effort load of ``a_*`` fields from ``quant_config.json`` beside the ckpt."""
    cfg_path = Path(path) / "quant_config.json"
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    if int(data.get("a_bits", 16)) >= 16:
        return None
    from types import SimpleNamespace

    return SimpleNamespace(
        a_bits=int(data.get("a_bits", 16)),
        a_asym=bool(data.get("a_asym", False)),
        a_clip_ratio=float(data.get("a_clip_ratio", 1.0)),
        a_groupsize=int(data.get("a_groupsize", -1)),
        enable_aq_calibration=True,
    )


def _load_model(path: str, dtype=torch.bfloat16, *, rotate: bool = False):
    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=dtype,
        device_map="cpu",
        trust_remote_code=True,
    )
    model.eval()
    if rotate:
        try:
            from auto_quant.modeling.moe_unfuse import prepare_fused_moe_after_load

            prepare_fused_moe_after_load(model, False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("MoE unfuse skipped: %s", exc)
        from auto_quant.algorithms.transforms.rotation.transform import (
            wrap_online_hadamard_for_inference,
        )

        n = wrap_online_hadamard_for_inference(model)
        logger.info("Restored OnlineHadamard on %d down_proj layers", n)
    aq_cfg = _load_act_quant_config(path)
    if aq_cfg is not None:
        from auto_quant.algorithms.quantization.act import wrap_actquant_for_inference

        n_aq = wrap_actquant_for_inference(model, aq_cfg)
        logger.info(
            "Restored ActQuant on %d linears (a_bits=%s a_asym=%s)",
            n_aq,
            aq_cfg.a_bits,
            aq_cfg.a_asym,
        )
    return model


def run_benchmark(
    *,
    fp_model: str | None = None,
    quant_model: str | None = None,
    dataset_root: str | None = None,
    output_dir: str | Path,
    eval_mode: str = "both",
    eval_datasets: Sequence[str] = ("wikitext2", "ultrachat_2k", "numinamath"),
    eval_seq_len: int = 2048,
    max_batches: int | None = None,
    qa_tasks: Sequence[str] = DEFAULT_QA_TASKS,
    lm_eval_batch_size: int = 4,
    placement: str = "auto",
    skip_fp: bool = False,
    skip_quant: bool = False,
    rotate: bool = False,
) -> dict:
    """Run PPL / KL / QA on FP and/or quantized HF checkpoints.

    Parameters
    ----------
    eval_mode:
        ``ppl`` (PPL only), ``qa`` (lm-eval only), or ``both``.
        When both FP and quant are present and mode includes PPL, also reports
        top-20 KL(fp || quant).
    rotate:
        If True, re-wrap ``OnlineHadamardLinear`` on the quant checkpoint
        (required after export of rotated models).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {
        "fp_model": fp_model,
        "quant_model": quant_model,
        "eval_mode": eval_mode,
        "eval_datasets": list(eval_datasets),
        "eval_seq_len": eval_seq_len,
        "rotate": rotate,
    }

    tokenizer_src = quant_model or fp_model
    if tokenizer_src is None:
        raise ValueError("Provide at least one of fp_model / quant_model")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src, trust_remote_code=True)

    fp = None
    need_fp = (fp_model and not skip_fp) or (
        fp_model and quant_model and not skip_quant and eval_mode in ("ppl", "both")
    )
    if need_fp:
        logger.info("Loading FP model from %s", fp_model)
        fp = _load_model(fp_model)
        place_model(fp, placement)

        fp_metrics: OrderedDict = OrderedDict()
        if not skip_fp and eval_mode in ("ppl", "both"):
            # Self-PPL on FP (no KL yet).
            fp_metrics.update(
                eval_ppl_datasets(
                    fp,
                    tokenizer,
                    eval_datasets,
                    seq_len=eval_seq_len,
                    max_batches=max_batches,
                    dataset_root=dataset_root,
                )
            )
        if not skip_fp and eval_mode in ("qa", "both"):
            fp_metrics["qa"] = run_qa_eval(
                fp,
                tokenizer,
                tasks=qa_tasks,
                batch_size=lm_eval_batch_size,
                dataset_root=dataset_root,
            )
        if not skip_fp:
            summary["fp"] = {k: (dict(v) if isinstance(v, OrderedDict) else v) for k, v in fp_metrics.items()}
            _save(out / "fp_results.json", summary["fp"])
            pretty_print_metrics(
                {k: v for k, v in fp_metrics.items() if not isinstance(v, dict)}
            )

    if quant_model and not skip_quant:
        logger.info("Loading quant model from %s", quant_model)
        need_kl = fp is not None and eval_mode in ("ppl", "both")
        if fp is not None and not need_kl:
            del fp
            fp = None
            cleanup_memory()

        q = _load_model(quant_model, rotate=rotate)
        place_model(q, placement)
        q_metrics: OrderedDict = OrderedDict()

        if eval_mode in ("ppl", "both"):
            if fp is not None:
                q_metrics.update(
                    eval_kl_ppl(
                        fp,
                        q,
                        tokenizer,
                        eval_datasets,
                        seq_len=eval_seq_len,
                        max_batches=max_batches,
                        dataset_root=dataset_root,
                    )
                )
            else:
                q_metrics.update(
                    eval_ppl_datasets(
                        q,
                        tokenizer,
                        eval_datasets,
                        seq_len=eval_seq_len,
                        max_batches=max_batches,
                        dataset_root=dataset_root,
                    )
                )
        if eval_mode in ("qa", "both"):
            # Drop FP before QA to free VRAM.
            if fp is not None:
                del fp
                fp = None
                cleanup_memory()
            q_metrics["qa"] = run_qa_eval(
                q,
                tokenizer,
                tasks=qa_tasks,
                batch_size=lm_eval_batch_size,
                dataset_root=dataset_root,
            )

        summary["quant"] = {
            k: (dict(v) if isinstance(v, OrderedDict) else v) for k, v in q_metrics.items()
        }
        _save(out / "quant_results.json", summary["quant"])
        del q
        cleanup_memory()

    if fp is not None:
        del fp
        cleanup_memory()

    _save(out / "summary.json", summary)
    logger.info("Wrote eval summary to %s", out / "summary.json")
    return summary


def _save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
