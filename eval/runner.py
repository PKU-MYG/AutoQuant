"""Benchmark orchestration — FlexRound ``eval/bench/run_eval.py`` layout.

Flow when ``fp_model`` + ``quant_model`` are set (default quant eval):
  1. Load FP + quant on CPU
  2. ``run_kl_ppl`` (layer-wise; metrics are quant PPL + KL only)
  3. ``del fp``; empty CUDA cache
  4. Place **quant** on GPU for lm-eval Acc only

With ``speed`` in ``eval_mode`` the W4A16 export is prepared up front, the fake-quant
reference for the int4 consistency check is taken layer-wise before QA, and after the quant
model is freed the int4 model is benchmarked on one GPU, followed by the optional ``bf16_hf``
baseline on the original model (see :mod:`eval.speed`).
"""

from __future__ import annotations

import json
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import torch

from eval.checkpoint import EvalCheckpointConfig, load_eval_checkpoint_config
from eval.data import get_test_encoding
from eval.distribute import cleanup_memory, place_model
from eval.kl import run_kl_ppl
from eval.local_datasets import resolve_eval_datasets
from eval.model_loader import load_eval_model
from eval.ppl import eval_ppl_datasets, pretty_print_metrics
from eval.qa import DEFAULT_QA_TASKS, run_qa_eval
from eval.speed import SpeedConfig

logger = logging.getLogger("auto_quant.eval")

EVAL_MODES = ("ppl", "qa", "speed")
_EVAL_MODE_ALIASES = {"both": ("ppl", "qa"), "all": EVAL_MODES}


def parse_eval_mode(spec: str) -> frozenset[str]:
    """``"ppl,speed"`` -> ``{"ppl", "speed"}``; ``both`` = ppl,qa and ``all`` = ppl,qa,speed."""
    modes: set[str] = set()
    for part in (p.strip() for p in spec.split(",")):
        if not part:
            continue
        if part in _EVAL_MODE_ALIASES:
            modes.update(_EVAL_MODE_ALIASES[part])
        elif part in EVAL_MODES:
            modes.add(part)
        else:
            raise ValueError(f"unknown eval mode {part!r}; use {', '.join(EVAL_MODES + tuple(_EVAL_MODE_ALIASES))}")
    if not modes:
        raise ValueError("empty eval mode")
    return frozenset(modes)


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
    rotate: bool | None = None,
    auto_config: bool = True,
    allow_hub_fallback: bool = True,
    use_cache: bool = True,
    eval_fp: bool = False,
    speed: SpeedConfig | None = None,
) -> dict:
    modes = parse_eval_mode(eval_mode)
    need_ppl = "ppl" in modes
    need_qa = "qa" in modes
    need_speed = "speed" in modes
    if need_speed:
        speed = speed or SpeedConfig()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    explicit_full_set = max_batches is not None and max_batches <= 0
    if explicit_full_set:
        max_batches = None

    eval_datasets = resolve_eval_datasets(
        list(eval_datasets),
        dataset_root=dataset_root,
        allow_hub_fallback=allow_hub_fallback,
    )

    ckpt_cfg: EvalCheckpointConfig | None = None
    if quant_model and auto_config:
        ckpt_cfg = load_eval_checkpoint_config(quant_model)
        if dataset_root is None and ckpt_cfg.dataset_root:
            dataset_root = ckpt_cfg.dataset_root
            logger.info("auto_config: dataset_root=%s", dataset_root)
        if rotate is None:
            rotate = ckpt_cfg.rotate
            logger.info(
                "auto_config: rotate=%s rotation_mode=%s online_comp=%s",
                ckpt_cfg.rotate,
                ckpt_cfg.rotation_mode,
                ckpt_cfg.online_compensation,
            )
        if max_batches is None and not explicit_full_set and ckpt_cfg.eval_max_batches is not None:
            mb = ckpt_cfg.eval_max_batches
            max_batches = None if mb is not None and mb <= 0 else mb
        if eval_seq_len == 2048 and ckpt_cfg.eval_seq_len != 2048:
            eval_seq_len = ckpt_cfg.eval_seq_len

    summary: dict = {
        "fp_model": fp_model,
        "quant_model": quant_model,
        "eval_mode": eval_mode,
        "eval_datasets": list(eval_datasets),
        "eval_seq_len": eval_seq_len,
        "max_batches": max_batches,
        "rotate": rotate,
        "eval_fp": eval_fp,
        "auto_config": auto_config,
    }
    if ckpt_cfg is not None:
        summary["checkpoint_config"] = {
            "pretrained_model": ckpt_cfg.pretrained_model,
            "rotation_mode": ckpt_cfg.rotation_mode,
            "online_compensation": ckpt_cfg.online_compensation,
            "a_bits": ckpt_cfg.a_bits,
            "a_asym": ckpt_cfg.a_asym,
        }

    tokenizer_src = quant_model or fp_model
    if tokenizer_src is None:
        raise ValueError("Provide at least one of fp_model / quant_model")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src, trust_remote_code=True)

    need_kl = bool(fp_model and need_ppl and quant_model and not skip_quant)

    # ---- FP-only (no quant) ----
    if fp_model and (not quant_model or skip_quant):
        if need_speed:
            raise ValueError("speed eval needs --quant-model (it benchmarks the int4 export of the quant checkpoint)")
        logger.info("FP-only eval from %s", fp_model)
        fp, _ = load_eval_model(fp_model, rotate=False)
        fp_metrics: OrderedDict = OrderedDict()
        if need_ppl:
            fp_metrics.update(
                eval_ppl_datasets(
                    fp,
                    tokenizer,
                    eval_datasets,
                    seq_len=eval_seq_len,
                    max_batches=max_batches,
                    dataset_root=dataset_root,
                    layerwise=True,
                    use_cache=use_cache,
                )
            )
        if need_qa:
            place_model(fp, placement)
            fp_metrics["qa"] = run_qa_eval(
                fp,
                tokenizer,
                tasks=qa_tasks,
                batch_size=lm_eval_batch_size,
                dataset_root=dataset_root,
            )
        summary["fp"] = {
            k: (dict(v) if isinstance(v, OrderedDict) else v) for k, v in fp_metrics.items()
        }
        _save(out / "fp_results.json", summary["fp"])
        del fp
        cleanup_memory()
        _save(out / "summary.json", summary)
        return summary

    if not quant_model or skip_quant:
        raise ValueError("quant_model is required for quantized evaluation")

    bf16_model = None
    if need_speed:
        from eval.speed import check_speed_support, prepare_w4a16_checkpoint, resolve_bf16_model

        speed_ckpt_cfg = ckpt_cfg or load_eval_checkpoint_config(quant_model)
        check_speed_support(quant_model, speed_ckpt_cfg)
        if "bf16_hf" in speed.modes:
            bf16_model = resolve_bf16_model(fp_model, speed_ckpt_cfg.pretrained_model)
        w4a16_dir, w4a16_meta = prepare_w4a16_checkpoint(quant_model, speed)

    # Optional FP baseline (off by default; FlexRound does not do this).
    if eval_fp and fp_model and not skip_fp:
        logger.info("eval_fp=1: FP baseline from %s", fp_model)
        fp_base, _ = load_eval_model(fp_model, rotate=False)
        fp_metrics = OrderedDict()
        if need_ppl:
            fp_metrics.update(
                eval_ppl_datasets(
                    fp_base,
                    tokenizer,
                    eval_datasets,
                    seq_len=eval_seq_len,
                    max_batches=max_batches,
                    dataset_root=dataset_root,
                    layerwise=True,
                    use_cache=use_cache,
                )
            )
        summary["fp"] = dict(fp_metrics)
        _save(out / "fp_results.json", summary["fp"])
        del fp_base
        cleanup_memory()

    # ---- FlexRound layout: load FP (teacher) + quant on CPU ----
    fp = None
    if need_kl:
        logger.info("Loading FP teacher on CPU: %s", fp_model)
        fp, _ = load_eval_model(fp_model, rotate=False)

    q = None
    if need_ppl or need_qa or (need_speed and speed.needs_fake_quant):
        logger.info("Loading quant model on CPU: %s", quant_model)
        q, q_cfg = load_eval_model(quant_model, ckpt_cfg=ckpt_cfg, rotate=rotate)
    q_metrics: OrderedDict = OrderedDict()

    # ---- KL + quant PPL (layer-wise; never full-model GPU) ----
    if need_ppl:
        if need_kl:
            assert fp is not None
            q_metrics.update(
                run_kl_ppl(
                    fp,
                    q,
                    tokenizer,
                    eval_datasets,
                    seq_len=eval_seq_len,
                    max_batches=max_batches,
                    dataset_root=dataset_root,
                    use_cache=use_cache,
                    fp_model_path=fp_model,
                )
            )
            del fp
            fp = None
            cleanup_memory()
        else:
            q_metrics.update(
                eval_ppl_datasets(
                    q,
                    tokenizer,
                    eval_datasets,
                    seq_len=eval_seq_len,
                    max_batches=max_batches,
                    dataset_root=dataset_root,
                    layerwise=True,
                    use_cache=use_cache,
                )
            )

    if fp is not None:
        del fp
        cleanup_memory()

    # ---- Speed: fake-quant reference while the quant model is still on CPU ----
    speed_corpus = speed_ref = None
    if need_speed:
        from eval.speed import fake_quant_reference

        speed_corpus = get_test_encoding(tokenizer, "wikitext2", dataset_root=dataset_root, use_cache=use_cache)
        if speed.check_windows > 0:
            speed_ref = fake_quant_reference(
                q, speed_corpus, windows=speed.check_windows, seq_len=eval_seq_len
            )

    # ---- Acc: full quant on GPU only (FlexRound q_model.to(device)) ----
    if need_qa:
        try:
            logger.info("Moving quantized model to GPU for lm-eval ...")
            place_model(q, placement)
            q_metrics["qa"] = run_qa_eval(
                q,
                tokenizer,
                tasks=qa_tasks,
                batch_size=lm_eval_batch_size,
                dataset_root=dataset_root,
            )
        except torch.OutOfMemoryError as exc:
            logger.warning(
                "QA skipped (need a mostly-free GPU for full-model Acc): %s. "
                "PPL/KL results are kept. Retry with EVAL_MODE=qa when the card is free.",
                exc,
            )
            q.cpu()
            cleanup_memory()
            q_metrics["qa"] = OrderedDict({"skipped": "oom"})

    if need_ppl or need_qa:
        summary["quant"] = {
            k: (dict(v) if isinstance(v, OrderedDict) else v) for k, v in q_metrics.items()
        }
        summary["quant"]["rotation_mode"] = q_cfg.rotation_mode
        _save(out / "quant_results.json", summary["quant"])
        pretty_print_metrics(
            {k: v for k, v in q_metrics.items() if not isinstance(v, dict)}
        )
    del q
    cleanup_memory()

    # ---- Speed: real int4 model on one GPU, then the original model as bf16_hf baseline ----
    if need_speed:
        from eval.speed import run_speed_eval

        summary["speed"] = run_speed_eval(
            quant_model=quant_model,
            w4a16_dir=w4a16_dir,
            meta=w4a16_meta,
            corpus=speed_corpus,
            cfg=speed,
            reference=speed_ref,
            bf16_model=bf16_model,
            placement=placement,
        )
        _save(out / "speed_results.json", summary["speed"])

    _save(out / "summary.json", summary)
    logger.info("Wrote eval summary to %s", out / "summary.json")
    return summary


def _save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
