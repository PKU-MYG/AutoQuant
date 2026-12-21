"""Benchmark orchestration — FlexRound ``eval/bench/run_eval.py`` layout.

Flow when ``fp_model`` + ``quant_model`` are set (default quant eval):
  1. Load FP + quant on CPU
  2. ``run_kl_ppl`` (layer-wise; metrics are quant PPL + KL only)
  3. ``del fp``; empty CUDA cache
  4. Accuracy (lm-eval): ``qa.backend="hf"`` places **quant** on GPU for
     ``HFLM``; ``"vllm"`` frees it first and evaluates the checkpoint with the
     official vLLM adapter in fresh worker processes (:mod:`eval.qa_vllm`),
     so a vLLM accuracy-only run loads no HF model at all
  5. ``del quant``; speed benchmark of the same checkpoint in fresh worker
     processes (:mod:`eval.speed`), when ``speed`` is selected

Every phase is optional (``eval_mode``); ``summary.json`` holds the resolved
configuration, the metrics, the speed report and per-phase durations. The
accuracy report of the evaluated model (per-task metrics, coverage, effective
backend configuration) is ``summary["accuracy"]`` and its workload throughput
``summary["accuracy_performance"]`` (both also in ``qa_results.json``),
separate from the generation-speed benchmark in ``summary["speed"]``. With
``eval_fp`` the selected PPL / accuracy phases also run on the FP model first
(``fp_results.json``, ``summary["fp_metrics"]``, ``summary["fp_accuracy"]``),
independently of the KL teacher.
"""

from __future__ import annotations

import json
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch

from eval.checkpoint import EvalCheckpointConfig, load_eval_checkpoint_config
from eval.distribute import cleanup_memory, place_model
from eval.kl import run_kl_ppl
from eval.local_datasets import resolve_eval_datasets
from eval.model_loader import load_eval_model
from eval.ppl import eval_ppl_datasets, pretty_print_metrics
from eval.qa import DEFAULT_QA_TASKS, QAConfig, run_qa_eval

logger = logging.getLogger("auto_quant.eval")

#: Selectable phases; ``qa`` is the lm-eval accuracy benchmark.
EVAL_MODES = ("ppl", "qa", "speed")
_EVAL_MODE_ALIASES = {
    "acc": ("qa",),
    "accuracy": ("qa",),
    "both": ("ppl", "qa"),
    "all": EVAL_MODES,
}
REPORT_SCHEMA = "autoquant-eval-report-v1"


@dataclass
class EvalSettings:
    """Effective eval settings after merging checkpoint defaults with explicit args."""

    dataset_root: str | None
    eval_datasets: list[str]
    eval_seq_len: int
    max_batches: int | None
    rotate: bool | None
    ckpt_cfg: EvalCheckpointConfig | None = None


def resolve_eval_settings(
    *,
    quant_model: str | None,
    dataset_root: str | None,
    eval_datasets: Sequence[str],
    eval_seq_len: int,
    max_batches: int | None,
    rotate: bool | None,
    auto_config: bool,
    allow_hub_fallback: bool,
) -> EvalSettings:
    """Apply checkpoint defaults first, then resolve datasets with the effective root.

    Explicit arguments stay authoritative: a caller-supplied ``dataset_root``,
    ``rotate`` or ``max_batches`` (``<= 0`` = full test set) overrides the
    checkpoint's ``config.yaml``. ``max_batches=None`` in the result means the
    full test set.
    """
    explicit_full_set = max_batches is not None and max_batches <= 0
    if explicit_full_set:
        max_batches = None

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
            max_batches = None if mb <= 0 else mb
        if eval_seq_len == 2048 and ckpt_cfg.eval_seq_len != 2048:
            eval_seq_len = ckpt_cfg.eval_seq_len

    resolved_datasets = resolve_eval_datasets(
        list(eval_datasets),
        dataset_root=dataset_root,
        allow_hub_fallback=allow_hub_fallback,
    )
    return EvalSettings(
        dataset_root=dataset_root,
        eval_datasets=resolved_datasets,
        eval_seq_len=eval_seq_len,
        max_batches=max_batches,
        rotate=rotate,
        ckpt_cfg=ckpt_cfg,
    )


def parse_eval_modes(spec: str | Sequence[str]) -> tuple[str, ...]:
    """``"ppl,speed"`` -> ``("ppl", "speed")`` (canonical order: ppl, qa, speed).

    ``qa`` (aliases ``acc`` / ``accuracy``) is the lm-eval accuracy benchmark;
    ``both`` = ppl,qa (the historical default) and ``all`` = ppl,qa,speed.
    """
    parts = spec.split(",") if isinstance(spec, str) else list(spec)
    modes: set[str] = set()
    for part in (p.strip().lower() for p in parts):
        if not part:
            continue
        if part in _EVAL_MODE_ALIASES:
            modes.update(_EVAL_MODE_ALIASES[part])
        elif part in EVAL_MODES:
            modes.add(part)
        else:
            raise ValueError(
                f"unknown eval mode {part!r}; use a comma list of "
                f"{', '.join(EVAL_MODES + tuple(_EVAL_MODE_ALIASES))}"
            )
    if not modes:
        raise ValueError("no eval mode selected")
    return tuple(m for m in EVAL_MODES if m in modes)


def _structured_metrics(results: dict) -> dict:
    """``{"ppl": {dataset: value}, "kl": {...}, "accuracy": {...}}`` from flat results."""
    out: dict = {}
    ppl = {k[len("PPL-"):]: v for k, v in results.items() if k.startswith("PPL-")}
    kl_full = {k[len("KL-full-"):]: v for k, v in results.items() if k.startswith("KL-full-")}
    kl_top20 = {k[len("KL-top20-"):]: v for k, v in results.items() if k.startswith("KL-top20-")}
    kl = {
        k[len("KL-"):]: v
        for k, v in results.items()
        if k.startswith("KL-") and not k.startswith("KL-full-") and not k.startswith("KL-top")
    }
    if ppl:
        out["ppl"] = ppl
    if kl:
        out["kl"] = kl
    if kl_full:
        out["kl_full"] = kl_full
    if kl_top20:
        out["kl_top20"] = kl_top20
    if "qa" in results:
        out["accuracy"] = results["qa"]
    return out


def _parent_gpu_allocated_gb() -> list[float]:
    if not torch.cuda.is_available():
        return []
    return [torch.cuda.memory_allocated(i) / 2**30 for i in range(torch.cuda.device_count())]


def _run_speed_phase(
    summary: dict,
    out: Path,
    *,
    speed,
    target: str,
    role: str,
    ckpt_cfg: EvalCheckpointConfig | None,
    rotate: bool | None,
    fingerprint: dict,
    tokenizer,
    dataset_root,
    use_cache: bool,
) -> None:
    """Timing phase: fresh worker processes after every metric model was freed."""
    from eval.speed import run_speed_benchmark, speed_prompts

    cleanup_memory()
    leftover = _parent_gpu_allocated_gb()
    if leftover and max(leftover) > 0.5:
        logger.warning(
            "speed: the eval process still holds %s GiB per GPU; speed workers share those GPUs",
            [round(x, 2) for x in leftover],
        )
    started = time.time()
    try:
        prompts = speed_prompts(speed, tokenizer, dataset_root=dataset_root, use_cache=use_cache)
        report = run_speed_benchmark(
            target,
            speed,
            prompts,
            work_dir=out / "speed_workers",
            ckpt_cfg=ckpt_cfg,
            rotate=rotate,
            role=role,
            expected_fingerprint=fingerprint,
        )
    except Exception as exc:
        summary["speed"] = {"error": f"{type(exc).__name__}: {exc}", "config": speed.to_json()}
        summary["phases"]["speed"] = {"seconds": time.time() - started, "failed": True}
        _save(out / "summary.json", summary)
        raise
    report["parent_gpu_allocated_gb"] = leftover
    summary["speed"] = report
    summary["phases"]["speed"] = {"seconds": time.time() - started}
    _save(out / "speed_results.json", report)


def _record_accuracy(summary: dict, out: Path, result, *, baseline: bool) -> None:
    """Accuracy report (``[fp_]accuracy``) and its throughput (``[fp_]accuracy_performance``)."""
    report = getattr(result, "report", None)
    if report is None:
        return
    prefix = "fp_" if baseline else ""
    summary[f"{prefix}accuracy"] = {k: v for k, v in report.items() if k != "performance"}
    summary[f"{prefix}accuracy_performance"] = report.get("performance")
    _save(out / f"{prefix}qa_results.json", report)


def _run_qa_phase(model, tokenizer, *, placement, qa_tasks, qa: QAConfig, dataset_root, label: str,
                  output_dir: Path | None = None) -> dict:
    """lm-eval accuracy of ``model`` on the GPU (hf backend); an OOM is recorded, not raised."""
    try:
        logger.info("Moving %s model to GPU for lm-eval ...", label)
        place_model(model, placement)
        return run_qa_eval(
            model,
            tokenizer,
            tasks=qa_tasks,
            batch_size=qa.resolved_batch_size,
            dataset_root=dataset_root,
            config=qa,
            output_dir=output_dir,
        )
    except torch.OutOfMemoryError as exc:
        logger.warning(
            "QA of the %s model skipped (need a mostly-free GPU for full-model Acc): %s. "
            "PPL/KL results are kept. Retry with EVAL_MODE=qa when the card is free.",
            label,
            exc,
        )
        model.cpu()
        cleanup_memory()
        return OrderedDict({"skipped": "oom"})


def _run_vllm_qa_phase(
    summary: dict,
    out: Path,
    *,
    qa: QAConfig,
    target: str,
    role: str,
    baseline: bool,
    ckpt_cfg: EvalCheckpointConfig | None,
    rotate: bool | None,
    qa_tasks,
    tokenizer_src: str,
    dataset_root,
    fingerprint: dict | None,
):
    """Accuracy through the vLLM adapter in fresh workers, after the metric models were freed."""
    from eval.qa_vllm import run_vllm_qa

    phase = "fp_qa" if baseline else "qa"
    cleanup_memory()
    leftover = _parent_gpu_allocated_gb()
    if leftover and max(leftover) > 0.5:
        logger.warning(
            "QA: the eval process still holds %s GiB per GPU; the vLLM engines share those GPUs",
            [round(x, 2) for x in leftover],
        )
    started = time.time()
    try:
        result = run_vllm_qa(
            target,
            qa,
            tasks=qa_tasks,
            work_dir=out / "qa_workers" / role,
            tokenizer_source=tokenizer_src,
            dataset_root=dataset_root,
            role=role,
            ckpt_cfg=ckpt_cfg,
            rotate=rotate,
            expected_fingerprint=fingerprint,
            output_dir=out / "lm_eval" / role,
        )
    except Exception as exc:
        prefix = "fp_" if baseline else ""
        summary[f"{prefix}accuracy"] = {"error": f"{type(exc).__name__}: {exc}", "backend": "vllm",
                                        "config": qa.to_json()}
        summary["phases"][phase] = {"seconds": time.time() - started, "failed": True}
        _save(out / "summary.json", summary)
        raise
    _record_accuracy(summary, out, result, baseline=baseline)
    summary["phases"][phase] = {"seconds": time.time() - started}
    return result


def _check_vllm_targets(targets, qa: QAConfig) -> None:
    """Refuse, before any phase runs, what the vLLM accuracy backend cannot run: checkpoints that
    need online wrappers, a GPU split vLLM would reject, and no interpreter importing vLLM + lm-eval."""
    import eval.qa_vllm as qa_vllm
    from eval.speed import checkpoint_source, effective_checkpoint_config

    for path, ckpt, rotate_override in targets:
        _, ref = checkpoint_source(path)
        qa_vllm.check_vllm_qa_support(ref, effective_checkpoint_config(ref, ckpt, rotate_override))
        qa_vllm.plan_vllm_qa(qa, ref)
    qa_vllm.resolve_worker_python(qa)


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
    lm_eval_batch_size: int | str = 4,
    placement: str = "auto",
    skip_fp: bool = False,
    skip_quant: bool = False,
    rotate: bool | None = None,
    auto_config: bool = True,
    allow_hub_fallback: bool = True,
    use_cache: bool = True,
    eval_fp: bool = False,
    ref_cache_identity: str = "auto",
    fp_model_generation: str | None = None,
    kl_top_k: int = 0,
    kl_position_mask: str = "next_token",
    speed=None,
    qa: QAConfig | None = None,
) -> dict:
    """Run PPL / KL, accuracy (QA) and / or speed and write ``summary.json`` under ``output_dir``.

    ``eval_mode`` selects the phases (see :func:`parse_eval_modes`). They run in
    order ppl -> qa -> speed; the speed phase (:class:`eval.speed.SpeedConfig`
    ``speed``, default settings when omitted) starts after the metric models are
    freed and measures the evaluated checkpoint: the quantized model, or the FP
    model in an FP-only run.

    ``qa`` (:class:`eval.qa.QAConfig`; default: the hf backend with
    ``lm_eval_batch_size``) selects the accuracy backend and its settings.
    A ``vllm`` accuracy phase refuses checkpoints that need online rotation or
    activation-quantization wrappers before any phase runs.

    ``ref_cache_identity`` / ``fp_model_generation`` select how FP reference
    caches identify the teacher (see :func:`eval.kl.checkpoint_identity`).
    The runner loads the teacher itself from ``fp_model`` and never modifies
    it, so ``auto`` means ``sampled`` here (file identity plus sampled
    weights), or ``generation`` when a label is given.
    """
    from eval.speed import SpeedConfig, checkpoint_fingerprint, describe_environment

    modes = parse_eval_modes(eval_mode)
    need_ppl = "ppl" in modes
    need_qa = "qa" in modes
    need_speed = "speed" in modes
    if need_speed and speed is None:
        speed = SpeedConfig()
    if qa is None:
        qa = QAConfig(batch_size=lm_eval_batch_size)
    hf_qa = need_qa and qa.backend == "hf"
    vllm_qa = need_qa and qa.backend == "vllm"
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    settings = resolve_eval_settings(
        quant_model=quant_model,
        dataset_root=dataset_root,
        eval_datasets=eval_datasets,
        eval_seq_len=eval_seq_len,
        max_batches=max_batches,
        rotate=rotate,
        auto_config=auto_config,
        allow_hub_fallback=allow_hub_fallback,
    )
    ckpt_cfg = settings.ckpt_cfg
    dataset_root = settings.dataset_root
    eval_datasets = settings.eval_datasets
    eval_seq_len = settings.eval_seq_len
    max_batches = settings.max_batches
    rotate = settings.rotate

    summary: dict = {
        "schema": REPORT_SCHEMA,
        "fp_model": fp_model,
        "quant_model": quant_model,
        "eval_mode": eval_mode,
        "modes": list(modes),
        "eval_datasets": list(eval_datasets),
        "eval_seq_len": eval_seq_len,
        "max_batches": max_batches,
        "rotate": rotate,
        "eval_fp": eval_fp,
        "auto_config": auto_config,
        "config": {
            "fp_model": fp_model,
            "quant_model": quant_model,
            "dataset_root": dataset_root,
            "eval_datasets": list(eval_datasets),
            "eval_seq_len": eval_seq_len,
            "max_batches": max_batches,
            "qa_tasks": list(qa_tasks),
            "lm_eval_batch_size": qa.resolved_batch_size,
            "qa": qa.to_json() if need_qa else None,
            "placement": placement,
            "rotate": rotate,
            "use_cache": use_cache,
            "eval_fp": eval_fp,
            "ref_cache_identity": ref_cache_identity,
            "fp_model_generation": fp_model_generation,
            "speed": speed.to_json() if need_speed else None,
        },
        "environment": describe_environment(),
        "phases": {},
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
    fp_only = bool(fp_model and (not quant_model or skip_quant))
    if not fp_only and (not quant_model or skip_quant):
        raise ValueError("quant_model is required for quantized evaluation")

    # The speed phase times the evaluated checkpoint; pin its files now so the
    # workers can refuse a checkpoint rewritten while the metrics ran.
    speed_target = fp_model if fp_only else quant_model
    speed_fingerprint = checkpoint_fingerprint(speed_target) if need_speed else None

    # vLLM accuracy loads each checkpoint from its files: refuse unsupported
    # transforms now (not after hours of PPL) and pin the files.
    qa_fingerprints: dict = {}
    if vllm_qa:
        targets = [(fp_model, None, False)] if fp_only else [(quant_model, ckpt_cfg, rotate)]
        if not fp_only and eval_fp and fp_model and not skip_fp:
            targets.append((fp_model, None, False))
        _check_vllm_targets(targets, qa)
        qa_fingerprints = {path: checkpoint_fingerprint(path) for path, _, _ in targets}

    def _vllm_qa(target: str, role: str, baseline: bool, ckpt: EvalCheckpointConfig | None, rotate_override):
        return _run_vllm_qa_phase(
            summary,
            out,
            qa=qa,
            target=target,
            role=role,
            baseline=baseline,
            ckpt_cfg=ckpt,
            rotate=rotate_override,
            qa_tasks=qa_tasks,
            tokenizer_src=tokenizer_src,
            dataset_root=dataset_root,
            fingerprint=qa_fingerprints.get(target),
        )

    def _speed(role: str, ckpt: EvalCheckpointConfig | None, rotate_override: bool | None) -> None:
        _run_speed_phase(
            summary,
            out,
            speed=speed,
            target=speed_target,
            role=role,
            ckpt_cfg=ckpt,
            rotate=rotate_override,
            fingerprint=speed_fingerprint,
            tokenizer=tokenizer,
            dataset_root=dataset_root,
            use_cache=use_cache,
        )

    # ---- FP-only (no quant) ----
    if fp_only:
        logger.info("FP-only eval from %s", fp_model)
        fp_metrics: OrderedDict = OrderedDict()
        if need_ppl or hf_qa:
            fp, _ = load_eval_model(fp_model, rotate=False)
            if need_ppl:
                started = time.time()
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
                summary["phases"]["ppl"] = {"seconds": time.time() - started}
            if hf_qa:
                started = time.time()
                place_model(fp, placement)
                fp_metrics["qa"] = run_qa_eval(
                    fp,
                    tokenizer,
                    tasks=qa_tasks,
                    batch_size=qa.resolved_batch_size,
                    dataset_root=dataset_root,
                    config=qa,
                    output_dir=out / "lm_eval" / "fp",
                )
                _record_accuracy(summary, out, fp_metrics["qa"], baseline=False)
                summary["phases"]["qa"] = {"seconds": time.time() - started}
            del fp
            cleanup_memory()
        if vllm_qa:
            _save(out / "summary.json", summary)
            fp_metrics["qa"] = _vllm_qa(fp_model, "fp", False, None, False)
        if need_ppl or need_qa:
            summary["fp"] = {
                k: (dict(v) if isinstance(v, OrderedDict) else v) for k, v in fp_metrics.items()
            }
            _save(out / "fp_results.json", summary["fp"])
        summary["metrics"] = _structured_metrics(summary.get("fp", {}))
        if need_speed:
            _save(out / "summary.json", summary)
            _speed("fp", None, False)
        _save(out / "summary.json", summary)
        return summary

    # Optional FP baseline (off by default; FlexRound does not do this): the
    # selected metric phases on the FP model, separate from the KL teacher.
    if eval_fp and fp_model and not skip_fp and (need_ppl or need_qa):
        logger.info("eval_fp=1: FP baseline from %s", fp_model)
        fp_base = load_eval_model(fp_model, rotate=False)[0] if need_ppl or hf_qa else None
        fp_metrics = OrderedDict()
        if need_ppl:
            started = time.time()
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
            summary["phases"]["fp_ppl"] = {"seconds": time.time() - started}
        if hf_qa:
            started = time.time()
            fp_metrics["qa"] = _run_qa_phase(
                fp_base,
                tokenizer,
                placement=placement,
                qa_tasks=qa_tasks,
                qa=qa,
                dataset_root=dataset_root,
                label="FP",
                output_dir=out / "lm_eval" / "fp",
            )
            _record_accuracy(summary, out, fp_metrics["qa"], baseline=True)
            summary["phases"]["fp_qa"] = {"seconds": time.time() - started}
        del fp_base
        cleanup_memory()
        if vllm_qa:
            _save(out / "summary.json", summary)
            fp_metrics["qa"] = _vllm_qa(fp_model, "fp", True, None, False)
        summary["fp"] = {k: (dict(v) if isinstance(v, OrderedDict) else v) for k, v in fp_metrics.items()}
        summary["fp_metrics"] = _structured_metrics(summary["fp"])
        _save(out / "fp_results.json", summary["fp"])

    # ---- FlexRound layout: load FP (teacher) + quant on CPU ----
    fp = None
    if need_kl:
        logger.info("Loading FP teacher on CPU: %s", fp_model)
        fp, _ = load_eval_model(fp_model, rotate=False)

    q = None
    q_cfg = ckpt_cfg
    if need_ppl or hf_qa:
        logger.info("Loading quant model on CPU: %s", quant_model)
        q, q_cfg = load_eval_model(quant_model, ckpt_cfg=ckpt_cfg, rotate=rotate)
    q_metrics: OrderedDict = OrderedDict()

    kl_details: dict = {}
    # ---- KL + quant PPL (layer-wise; never full-model GPU) ----
    if need_ppl:
        started = time.time()
        if need_kl:
            import inspect as _inspect

            assert fp is not None
            kl_kwargs = dict(
                seq_len=eval_seq_len,
                max_batches=max_batches,
                dataset_root=dataset_root,
                use_cache=use_cache,
                fp_model_path=fp_model,
                ref_cache_identity=_runner_teacher_identity(
                    ref_cache_identity, fp_model_generation
                ),
                fp_model_generation=fp_model_generation,
            )
            sig = _inspect.signature(run_kl_ppl)
            has_varkw = any(
                p.kind == _inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if has_varkw or "top_k" in sig.parameters:
                kl_kwargs["top_k"] = int(kl_top_k)
            if has_varkw or "kl_position_mask" in sig.parameters:
                kl_kwargs["kl_position_mask"] = kl_position_mask
            if has_varkw or "details_out" in sig.parameters:
                kl_kwargs["details_out"] = kl_details
            q_metrics.update(
                run_kl_ppl(
                    fp,
                    q,
                    tokenizer,
                    eval_datasets,
                    **kl_kwargs,
                )
            )
            for ds_name, det in kl_details.items():
                q_metrics[f"KL-full-{ds_name}"] = det["kl_full"]
                q_metrics[f"KL-top{det['top_k']}-{ds_name}"] = det["kl_topk"]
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
        summary["phases"]["ppl"] = {"seconds": time.time() - started}

    if fp is not None:
        del fp
        cleanup_memory()

    # ---- Acc (hf): full quant on GPU only (FlexRound q_model.to(device)) ----
    if hf_qa:
        started = time.time()
        q_metrics["qa"] = _run_qa_phase(
            q,
            tokenizer,
            placement=placement,
            qa_tasks=qa_tasks,
            qa=qa,
            dataset_root=dataset_root,
            label="quantized",
            output_dir=out / "lm_eval" / "quant",
        )
        _record_accuracy(summary, out, q_metrics["qa"], baseline=False)
        summary["phases"]["qa"] = {"seconds": time.time() - started}

    if q_cfg is None:
        from eval.speed import effective_checkpoint_config

        q_cfg = effective_checkpoint_config(quant_model, None, rotate)

    restored_akv = getattr(q, "_autoquant_restored_akv", None) if q is not None else None
    restored_oh = (
        getattr(q, "_autoquant_restored_online_hadamard", None) if q is not None else None
    )

    def _quant_results() -> None:
        summary["quant"] = {
            k: (dict(v) if isinstance(v, OrderedDict) else v) for k, v in q_metrics.items()
        }
        summary["quant"]["rotation_mode"] = q_cfg.rotation_mode
        runtime_settings = {
            "rotation_mode": q_cfg.rotation_mode,
            "online_compensation": bool(q_cfg.online_compensation),
            "online_hadamard_fp32": bool(getattr(q_cfg, "online_hadamard_fp32", True)),
            "akv_settings": q_cfg.akv_settings,
        }
        if restored_akv is not None:
            runtime_settings["akv_sites"] = restored_akv["sites"]
        if restored_oh is not None:
            runtime_settings["down_proj_online_hadamard_count"] = int(restored_oh)
        summary["runtime_settings"] = runtime_settings
        if kl_details:
            summary["kl_details"] = kl_details
        _save(out / "quant_results.json", summary["quant"])
        summary["metrics"] = _structured_metrics(summary["quant"])

    if q is not None:
        _quant_results()
        pretty_print_metrics(
            {k: v for k, v in q_metrics.items() if not isinstance(v, dict)}
        )
        del q
        cleanup_memory()

    # ---- Acc (vllm): the checkpoint in fresh engine processes, models freed ----
    if vllm_qa:
        _save(out / "summary.json", summary)  # PPL / KL survive a failed accuracy phase
        q_metrics["qa"] = _vllm_qa(quant_model, "quant", False, ckpt_cfg, rotate)
        _quant_results()
    summary["metrics"] = _structured_metrics(summary.get("quant", {}))

    # ---- Speed: separate timing phase in fresh processes ----
    if need_speed:
        _save(out / "summary.json", summary)  # metrics survive a failed speed phase
        _speed("quant", ckpt_cfg, rotate)

    _save(out / "summary.json", summary)
    logger.info("Wrote eval summary to %s", out / "summary.json")
    return summary


def _runner_teacher_identity(requested: str, generation: str | None) -> str:
    """Identity contract for a teacher the runner loaded, unmodified, from its files."""
    if requested != "auto":
        return requested
    return "generation" if generation else "sampled"


def _save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
