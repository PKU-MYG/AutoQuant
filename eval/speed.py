"""Inference-speed validation for real W4A16 (int4) Qwen3.5-MoE checkpoints.

``python -m eval --eval-mode speed`` (alone or combined with ``ppl`` / ``qa``) loads the
packed int4 checkpoint exported from the fake-quant model (:mod:`auto_quant.export.int4_checkpoint`;
exported on demand) on one GPU and reports the platform's inference metrics
(``code/backend`` ``_evaluate_inference_benchmark``) per decode path:

  ttft_ms     prefill + first token
  tps         generated tokens / end-to-end generate time
  latency_ms  end-to-end time of one generate call
  memory_gb   peak allocated GiB (summed over visible GPUs)

plus decode-only throughput (``decode_tok_s``) and, at batch 1, achieved weight bandwidth.

Decode paths (``SpeedConfig.modes``):
  w4a16_graph           fused int4 decode step + StaticCache + CUDA graph (deployed path)
  w4a16_static          same fused step without the CUDA graph
  w4a16_graph_hflayers  HF decoder-layer step + StaticCache + CUDA graph
  w4a16_hf              int4 kernels through HF ``generate`` (DynamicCache, eager)
  bf16_hf               original bf16 model (``--fp-model`` or ``pretrained_model`` from the
                        checkpoint config) through HF ``generate`` (``--placement``)

The run passes only if every enabled check passes:
  export_exact        the packed int4 weights reproduce the fake-quant weights bit-exactly
  int4_vs_fake_quant  int4 runtime vs fake-quant bf16 model on the same wikitext-2 windows
                      (PPL, full-vocab KL, top-1 agreement)
  fused_vs_reference  teacher-forced on the reference's greedy tokens, the fused CUDA-graph
                      decode step vs the eager HF decoder-layer step on its own StaticCache
"""

from __future__ import annotations

import gc
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

logger = logging.getLogger("auto_quant.eval")

SUPPORTED_MODEL_TYPES = ("qwen3_5_moe", "qwen3_5_moe_text")
W4A16_MODES = ("w4a16_graph", "w4a16_static", "w4a16_graph_hflayers", "w4a16_hf")
SPEED_MODES = W4A16_MODES + ("bf16_hf",)
PLATFORM_KEYS = ("ttft_ms", "tps", "latency_ms", "memory_gb")


@dataclass(frozen=True)
class SpeedTolerances:
    """Pass limits, calibrated on Qwen3.5-35B-A3B on RTX 4090 (fla and torch GatedDeltaNet).

    Clean runs: int4 vs fake-quant PPL rel diff 0.3-0.4%, KL ~6e-3, top-1 ~0.972;
    fused vs reference decode KL 0.8-3e-3, top-1 >= 0.977. Injected fused-decode bugs:
    dropping the newest key in the attention layers gives KL 1.5-3e-2 (top-1 0.93 at B=4),
    a stale conv state gives KL > 2.
    """

    ppl_rel: float = 0.01
    kl_mean: float = 0.02
    top1_min: float = 0.95
    decode_kl_mean: float = 0.007
    decode_top1_min: float = 0.95


@dataclass
class SpeedConfig:
    w4a16_model: str | None = None
    export_device: str = "cuda"
    modes: tuple[str, ...] = ("w4a16_graph", "w4a16_hf")
    batch_sizes: tuple[int, ...] = (1,)
    prompt_lens: tuple[int, ...] = (128, 1024)
    gen_tokens: int = 64
    runs: int = 5
    warmup: int = 2
    check_windows: int = 4
    check_decode_tokens: int = 64
    tolerances: SpeedTolerances = field(default_factory=SpeedTolerances)

    def __post_init__(self) -> None:
        unknown = [m for m in self.modes if m not in SPEED_MODES]
        if unknown:
            raise ValueError(f"unknown speed modes {unknown}; choose from {SPEED_MODES}")
        if not self.modes:
            raise ValueError("no speed modes given")
        if self.gen_tokens < 2:
            raise ValueError("gen_tokens must be >= 2 (decode throughput needs at least one decode step)")
        if self.runs < 1 or self.warmup < 0:
            raise ValueError("runs must be >= 1 and warmup >= 0")
        if not self.batch_sizes or not self.prompt_lens:
            raise ValueError("batch_sizes and prompt_lens must be non-empty")

    @property
    def needs_fake_quant(self) -> bool:
        return self.check_windows > 0


# ---------------------------------------------------------------------------
# Timing / memory helpers
# ---------------------------------------------------------------------------


def sync_all() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def reset_peak_memory() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)


def peak_memory_gb() -> float:
    return sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 1024**3


def free_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def allocated_gb() -> list[float]:
    return [torch.cuda.memory_allocated(i) / 1024**3 for i in range(torch.cuda.device_count())]


def prompt_batch(corpus: torch.Tensor, batch: int, length: int, device) -> torch.Tensor:
    """``batch`` consecutive ``length``-token rows from the start of ``corpus``."""
    flat = corpus.reshape(-1)
    if flat.numel() < batch * length:
        raise ValueError(f"corpus has {flat.numel()} tokens, need {batch * length}")
    return flat[: batch * length].view(batch, length).to(device)


def _cache_len(prompt_len: int, new_tokens: int) -> int:
    return (prompt_len + new_tokens + 255) // 256 * 256


def active_decode_bytes(model) -> int:
    """Bytes read per decoded token at batch 1 (gpt-fast ``model_size``, MoE-aware)."""
    from auto_quant.export.w4a16_runtime import W4A16SparseMoeBlock

    total = 0
    for _, mod in model.named_modules():
        if isinstance(mod, torch.nn.Embedding):
            continue
        tensors = list(mod.named_parameters(recurse=False)) + list(mod.named_buffers(recurse=False))
        nbytes = sum(t.numel() * t.element_size() for _, t in tensors if t is not None)
        if isinstance(mod, W4A16SparseMoeBlock):
            expert = sum(
                t.numel() * t.element_size() for n, t in tensors if n in ("w13", "w13_scales", "w2", "w2_scales")
            )
            nbytes += expert * ((mod.top_k + 1) / (mod.num_experts + 1) - 1)
        total += nbytes
    return int(total)


def gated_deltanet_backend() -> str:
    """``fla`` when transformers picked up flash-linear-attention's Triton kernels, else ``torch``."""
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe

    return "fla" if modeling_qwen3_5_moe.chunk_gated_delta_rule is not None else "torch"


def enable_fla(deps_dir: str | Path) -> None:
    """Make Qwen3.5 GatedDeltaNet use flash-linear-attention installed (``pip --target``) in ``deps_dir``.

    transformers caches ``is_flash_linear_attention_available`` on first use and the Qwen3.5
    modeling module binds the kernels when imported, so this must run before that import.
    """
    import importlib
    import sys

    from transformers.utils import import_utils

    if "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe" in sys.modules:
        raise RuntimeError("enable_fla must run before transformers' Qwen3.5-MoE modeling module is imported")
    sys.path.insert(0, str(deps_dir))
    importlib.invalidate_caches()
    import_utils.is_flash_linear_attention_available.cache_clear()
    if gated_deltanet_backend() != "fla":
        raise RuntimeError(f"transformers did not pick up fla from {deps_dir} (needs CUDA and fla >= 0.2.2)")


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------


@torch.no_grad()
def bench_hf_generate(model, input_ids, gen_tokens: int, runs: int, warmup: int) -> dict:
    kw = dict(do_sample=False, use_cache=True, pad_token_id=0)
    for _ in range(warmup):
        model.generate(input_ids, max_new_tokens=8, min_new_tokens=8, **kw)
    ttfts, totals, out = [], [], None
    for _ in range(runs):
        sync_all()
        t0 = time.perf_counter()
        model.generate(input_ids, max_new_tokens=1, min_new_tokens=1, **kw)
        sync_all()
        ttfts.append(time.perf_counter() - t0)
    for _ in range(runs):
        sync_all()
        t0 = time.perf_counter()
        out = model.generate(input_ids, max_new_tokens=gen_tokens, min_new_tokens=gen_tokens, **kw)
        sync_all()
        totals.append(time.perf_counter() - t0)
    ttft, total = sum(ttfts) / runs, sum(totals) / runs
    B = input_ids.shape[0]
    decode_s = max(total - ttft, 1e-9)
    return {
        "ttft_ms": ttft * 1e3,
        "latency_ms": total * 1e3,
        "tps": B * gen_tokens / total,
        "decode_tok_s": B * (gen_tokens - 1) / decode_s,
        "decode_ms_per_step": decode_s / (gen_tokens - 1) * 1e3,
        "tokens": out[:, input_ids.shape[1]:].cpu(),
    }


@torch.no_grad()
def bench_static(
    model, input_ids, gen_tokens: int, runs: int, warmup: int, cuda_graph: bool, fused: bool | None = None
) -> dict:
    from auto_quant.export.static_decode import StaticCacheDecoder

    B, S = input_ids.shape
    dec = StaticCacheDecoder(
        model, batch_size=B, max_cache_len=_cache_len(S, gen_tokens), cuda_graph=cuda_graph, fused=fused
    )
    t0 = time.perf_counter()
    dec.capture()
    capture_s = time.perf_counter() - t0
    for _ in range(warmup):
        dec.generate(input_ids, gen_tokens)
    timings, toks = [], None
    for _ in range(runs):
        toks, t = dec.generate(input_ids, gen_tokens)
        timings.append(t)
    prefill = sum(t["prefill_s"] for t in timings) / runs
    decode = sum(t["decode_s"] for t in timings) / runs
    total = prefill + decode
    res = {
        "ttft_ms": prefill * 1e3,
        "latency_ms": total * 1e3,
        "tps": B * gen_tokens / total,
        "decode_tok_s": B * (gen_tokens - 1) / decode,
        "decode_ms_per_step": decode / (gen_tokens - 1) * 1e3,
        "prefill_tok_s": B * S / prefill,
        "capture_s": capture_s,
        "tokens": toks.cpu(),
    }
    del dec
    free_cuda()
    return res


def _bench_w4a16_mode(model, input_ids, mode: str, cfg: SpeedConfig) -> dict:
    args = (model, input_ids, cfg.gen_tokens, cfg.runs, cfg.warmup)
    if mode == "w4a16_hf":
        return bench_hf_generate(*args)
    if mode == "w4a16_graph_hflayers":
        return bench_static(*args, cuda_graph=True, fused=False)
    return bench_static(*args, cuda_graph=mode == "w4a16_graph")


# ---------------------------------------------------------------------------
# Correctness checks
# ---------------------------------------------------------------------------


class LogitStats:
    """Running agreement of ``test`` logits against ``ref`` logits (rows = positions)."""

    def __init__(self) -> None:
        self.n = 0
        self.top1 = 0
        self.kl_sum = 0.0
        self.kl_max = 0.0
        self.max_abs = 0.0

    def update(self, ref: torch.Tensor, test: torch.Tensor) -> None:
        ref = ref.float().reshape(-1, ref.shape[-1])
        test = test.float().reshape(-1, test.shape[-1])
        lp_ref = F.log_softmax(ref, dim=-1)
        kl = (lp_ref.exp() * (lp_ref - F.log_softmax(test, dim=-1))).sum(-1)
        self.n += kl.numel()
        self.top1 += int((ref.argmax(-1) == test.argmax(-1)).sum())
        self.kl_sum += float(kl.sum())
        self.kl_max = max(self.kl_max, float(kl.max()))
        self.max_abs = max(self.max_abs, float((ref - test).abs().max()))

    def result(self) -> dict:
        n = max(self.n, 1)
        return {
            "tokens": self.n,
            "top1_agreement": self.top1 / n,
            "kl_mean": self.kl_sum / n,
            "kl_max": self.kl_max,
            "max_abs_logit_diff": self.max_abs,
        }


@dataclass
class FakeQuantReference:
    """Post-norm hidden states of the fake-quant model on ``windows`` plus its ``lm_head``."""

    hidden: torch.Tensor
    windows: torch.Tensor
    lm_head_weight: torch.Tensor


@torch.no_grad()
def fake_quant_reference(model, corpus: torch.Tensor, *, windows: int, seq_len: int) -> FakeQuantReference:
    """Layer-wise forward of the CPU fake-quant model (one decoder block on GPU at a time)."""
    from auto_quant.modeling.analyzer import ModelAnalyzer
    from eval.layerwise import get_hidden_states

    logger.info("speed: fake-quant reference on %d x %d wikitext-2 tokens", windows, seq_len)
    hidden, win = get_hidden_states(model, corpus, seq_len=seq_len, max_batches=windows)
    head = ModelAnalyzer(model).get_lm_head()
    if head is None or getattr(head, "bias", None) is not None:
        raise RuntimeError("speed: expected a bias-free lm_head on the fake-quant model")
    return FakeQuantReference(hidden, win, head.weight.detach().cpu().clone())


@torch.no_grad()
def compare_to_fake_quant(model, ref: FakeQuantReference, *, chunk: int = 128) -> dict:
    """Teacher-forced logits of the int4 runtime vs the fake-quant model on ``ref.windows``."""
    device = model.lm_head.weight.device
    w_int4 = model.lm_head.weight
    w_ref = ref.lm_head_weight.to(device)
    if torch.equal(w_ref, w_int4):
        w_ref = w_int4
    stats = LogitStats()
    nll_int4 = nll_ref = 0.0
    ntok = 0
    for i in range(ref.windows.shape[0]):
        ids = ref.windows[i : i + 1].to(device)
        h_int4 = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        h_ref = ref.hidden[i].to(device)
        seq = ids.shape[1]
        for s in range(0, seq - 1, chunk):
            e = min(s + chunk, seq - 1)
            labels = ids[0, s + 1 : e + 1]
            logits_int4 = F.linear(h_int4[s:e], w_int4).float()
            logits_ref = F.linear(h_ref[s:e], w_ref).float()
            nll_int4 += float(F.cross_entropy(logits_int4, labels, reduction="sum"))
            nll_ref += float(F.cross_entropy(logits_ref, labels, reduction="sum"))
            stats.update(logits_ref, logits_int4)
            ntok += e - s
        del h_int4, h_ref
    ppl_int4, ppl_ref = math.exp(nll_int4 / ntok), math.exp(nll_ref / ntok)
    return {
        "windows": int(ref.windows.shape[0]),
        "seq_len": int(ref.windows.shape[1]),
        "ppl_int4": ppl_int4,
        "ppl_fake_quant": ppl_ref,
        "ppl_rel_diff": abs(ppl_int4 / ppl_ref - 1.0),
        **stats.result(),
    }


@torch.no_grad()
def teacher_forced_compare(ref_decoder, test_decoder, input_ids: torch.Tensor, steps: int) -> dict:
    """Prefill both decoders, then feed both the reference's greedy token for ``steps`` steps.

    Decoders need ``prefill(ids) -> logits [B, V]`` and ``step_logits(token [B, 1]) -> logits``.
    Only decode-step logits are compared; both decoders share the prefill code path.
    """
    token = ref_decoder.prefill(input_ids).argmax(-1, keepdim=True)
    test_decoder.prefill(input_ids)
    stats = LogitStats()
    for _ in range(steps):
        ref_logits = ref_decoder.step_logits(token)
        stats.update(ref_logits, test_decoder.step_logits(token))
        token = ref_logits.argmax(-1, keepdim=True)
    return stats.result()


@torch.no_grad()
def compare_decode_paths(model, input_ids: torch.Tensor, steps: int) -> dict:
    """Fused CUDA-graph decode step vs the eager HF decoder-layer step (each with its own cache)."""
    from auto_quant.export.static_decode import StaticCacheDecoder

    B, S = input_ids.shape
    max_len = _cache_len(S, steps + 1)
    ref = StaticCacheDecoder(model, batch_size=B, max_cache_len=max_len, cuda_graph=False, fused=False)
    fast = StaticCacheDecoder(model, batch_size=B, max_cache_len=max_len, cuda_graph=True, fused=True)
    fast.capture()
    res = teacher_forced_compare(ref, fast, input_ids, steps)
    del ref, fast
    free_cuda()
    return res


# ---------------------------------------------------------------------------
# Checkpoint handling
# ---------------------------------------------------------------------------


def check_speed_support(quant_model: str | Path, ckpt_cfg) -> None:
    """Raise unless the W4A16 runtime can run ``quant_model`` (weight-only Qwen3.5-MoE)."""
    from eval.model_loader import _load_act_quant_config

    cfg_path = Path(quant_model) / "config.json"
    model_type = json.loads(cfg_path.read_text(encoding="utf-8")).get("model_type")
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"speed eval needs a Qwen3.5-MoE checkpoint (the W4A16 runtime only implements "
            f"Qwen3_5Moe); {quant_model} has model_type={model_type!r}"
        )
    aq = ckpt_cfg.act_quant_config if ckpt_cfg is not None else None
    aq = aq or _load_act_quant_config(quant_model)
    if aq is not None:
        raise ValueError(
            f"speed eval runs the weight-only W4A16 runtime, but {quant_model} quantizes "
            f"activations (a_bits={aq.a_bits})"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("speed eval needs a CUDA GPU")


def resolve_bf16_model(fp_model: str | None, pretrained_model: str | None) -> str:
    """Original model for the ``bf16_hf`` baseline: ``--fp-model``, else the checkpoint's ``pretrained_model``."""
    src = fp_model or pretrained_model
    if not src:
        raise ValueError(
            "speed mode bf16_hf benchmarks the original model: pass --fp-model or set "
            "pretrained_model in the quant checkpoint's config.yaml"
        )
    if Path(src).is_absolute() and not Path(src).exists():
        raise ValueError(f"speed mode bf16_hf: original model {src} does not exist")
    return str(src)


def default_w4a16_dir(quant_model: str | Path) -> Path:
    src = Path(quant_model).resolve()
    return src.with_name(src.name + "-w4a16")


def prepare_w4a16_checkpoint(quant_model: str | Path, cfg: SpeedConfig) -> tuple[Path, dict]:
    """Return ``(dir, metadata)`` of the W4A16 export of ``quant_model``, exporting it if missing."""
    from auto_quant.export.int4_checkpoint import METADATA_FILE, export_w4a16_checkpoint

    out = Path(cfg.w4a16_model).resolve() if cfg.w4a16_model else default_w4a16_dir(quant_model)
    if not (out / METADATA_FILE).is_file():
        logger.info("speed: no W4A16 checkpoint at %s; exporting from %s (device=%s)", out, quant_model, cfg.export_device)
        export_w4a16_checkpoint(quant_model, out, device=cfg.export_device, strict=False)
    meta = json.loads((out / METADATA_FILE).read_text(encoding="utf-8"))
    logger.info("speed: W4A16 checkpoint %s (exact_match=%s)", out, meta.get("exact_match"))
    return out, meta


def export_check(meta: dict, quant_model: str | Path) -> dict:
    source = meta.get("source")
    source_ok = source is not None and Path(source).resolve() == Path(quant_model).resolve()
    exact = bool(meta.get("exact_match"))
    return {"exact_match": exact, "source": source, "source_matches": source_ok, "passed": exact and source_ok}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _log_result(r: dict) -> None:
    logger.info(
        "speed %-20s B=%d S=%-5d TTFT %.1f ms | decode %.1f tok/s | TPS %.1f | latency %.1f ms | mem %.2f GiB",
        r["mode"], r["batch_size"], r["prompt_len"], r["ttft_ms"], r["decode_tok_s"], r["tps"],
        r["latency_ms"], r["memory_gb"],
    )


@torch.no_grad()
def run_bf16_speed(model, corpus: torch.Tensor, cfg: SpeedConfig) -> list[dict]:
    """HF ``generate`` on an already placed bf16 model."""
    device = model.get_input_embeddings().weight.device
    results = []
    for B in cfg.batch_sizes:
        for S in cfg.prompt_lens:
            ids = prompt_batch(corpus, B, S, device)
            free_cuda()
            reset_peak_memory()
            r = bench_hf_generate(model, ids, cfg.gen_tokens, cfg.runs, cfg.warmup)
            r.pop("tokens")
            r["memory_gb"] = peak_memory_gb()
            r.update(mode="bf16_hf", batch_size=B, prompt_len=S, gen_tokens=cfg.gen_tokens)
            results.append(r)
            _log_result(r)
    return results


def run_bf16_baseline(
    model_path: str, corpus: torch.Tensor, cfg: SpeedConfig, placement: str = "auto"
) -> tuple[list[dict], str | None]:
    """Load the original model, place it with ``placement`` and benchmark it; ``(results, skip reason)``."""
    from eval.distribute import place_model
    from eval.model_loader import load_eval_model

    logger.info("speed: bf16_hf baseline from %s", model_path)
    model, _ = load_eval_model(model_path, rotate=False)
    try:
        place_model(model, placement)
        return run_bf16_speed(model, corpus, cfg), None
    except torch.OutOfMemoryError as exc:
        logger.warning("speed: bf16_hf baseline skipped (OOM; the bf16 model needs ~65 GiB of GPU memory): %s", exc)
        return [], "oom"
    finally:
        del model
        free_cuda()
        left = allocated_gb()
        if max(left) > 0.5:
            logger.warning("speed: %s GiB still allocated per GPU after freeing the bf16 model",
                           [round(x, 2) for x in left])


@torch.no_grad()
def run_w4a16_speed(
    w4a16_dir: str | Path,
    corpus: torch.Tensor,
    cfg: SpeedConfig,
    reference: FakeQuantReference | None = None,
    device: str = "cuda:0",
) -> dict:
    """Load the W4A16 model on ``device``; benchmark its decode paths and run the checks."""
    from auto_quant.export.w4a16_runtime import load_w4a16_model

    free_cuda()
    left = allocated_gb()
    if max(left) > 0.5:
        logger.warning("speed: %s GiB already allocated per GPU before loading the W4A16 model",
                       [round(x, 2) for x in left])
    reset_peak_memory()
    t0 = time.perf_counter()
    model = load_w4a16_model(w4a16_dir, device)
    active = active_decode_bytes(model)
    out: dict = {
        "load_s": time.perf_counter() - t0,
        "weights_gb": torch.cuda.memory_allocated(device) / 1024**3,
        "active_decode_gb": active / 1e9,
        "results": [],
        "decode_checks": [],
    }
    modes = [m for m in cfg.modes if m in W4A16_MODES]
    for B in cfg.batch_sizes:
        for S in cfg.prompt_lens:
            ids = prompt_batch(corpus, B, S, device)
            for mode in modes:
                free_cuda()
                reset_peak_memory()
                r = _bench_w4a16_mode(model, ids, mode, cfg)
                r.pop("tokens")
                r["memory_gb"] = peak_memory_gb()
                if B == 1:
                    r["bandwidth_gb_s"] = active * r["decode_tok_s"] / 1e9
                r.update(mode=mode, batch_size=B, prompt_len=S, gen_tokens=cfg.gen_tokens)
                out["results"].append(r)
                _log_result(r)
            if cfg.check_decode_tokens > 0:
                c = compare_decode_paths(model, ids, cfg.check_decode_tokens)
                c.update(batch_size=B, prompt_len=S)
                out["decode_checks"].append(c)
                logger.info(
                    "speed fused_vs_reference B=%d S=%d: top1 %.4f | KL mean %.2e max %.2e",
                    B, S, c["top1_agreement"], c["kl_mean"], c["kl_max"],
                )
    if reference is not None:
        out["int4_vs_fake_quant"] = compare_to_fake_quant(model, reference)
    del model
    free_cuda()
    return out


def speedups_vs_bf16(results: list[dict]) -> list[dict]:
    by_key: dict = {}
    for r in results:
        by_key.setdefault((r["batch_size"], r["prompt_len"]), {})[r["mode"]] = r
    rows = []
    for (B, S), group in by_key.items():
        base = group.get("bf16_hf")
        if base is None:
            continue
        for mode, r in group.items():
            if mode == "bf16_hf":
                continue
            rows.append({
                "mode": mode,
                "batch_size": B,
                "prompt_len": S,
                "tps_x": r["tps"] / base["tps"],
                "decode_x": r["decode_tok_s"] / base["decode_tok_s"],
                "ttft_x": base["ttft_ms"] / r["ttft_ms"],
                "memory_x": base["memory_gb"] / r["memory_gb"],
            })
    return rows


def judge_checks(meta: dict, quant_model: str | Path, w4a16: dict, tol: SpeedTolerances) -> dict:
    checks = {"export_exact": export_check(meta, quant_model)}
    c = w4a16.get("int4_vs_fake_quant")
    if c is not None:
        checks["int4_vs_fake_quant"] = {
            **c,
            "passed": c["ppl_rel_diff"] <= tol.ppl_rel and c["kl_mean"] <= tol.kl_mean and c["top1_agreement"] >= tol.top1_min,
        }
    cases = w4a16.get("decode_checks") or []
    if cases:
        checks["fused_vs_reference"] = {
            "cases": cases,
            "passed": all(
                x["kl_mean"] <= tol.decode_kl_mean and x["top1_agreement"] >= tol.decode_top1_min for x in cases
            ),
        }
    return checks


def run_speed_eval(
    *,
    quant_model: str | Path,
    w4a16_dir: str | Path,
    meta: dict,
    corpus: torch.Tensor,
    cfg: SpeedConfig,
    reference: FakeQuantReference | None = None,
    bf16_model: str | None = None,
    placement: str = "auto",
) -> dict:
    """W4A16 benchmarks and checks on one GPU, then the optional ``bf16_hf`` baseline."""
    w4a16 = run_w4a16_speed(w4a16_dir, corpus, cfg, reference)
    bf16_results, bf16_skipped = [], None
    if "bf16_hf" in cfg.modes:
        if bf16_model is None:
            raise ValueError("speed mode bf16_hf needs bf16_model (see resolve_bf16_model)")
        bf16_results, bf16_skipped = run_bf16_baseline(bf16_model, corpus, cfg, placement)
    results = w4a16["results"] + bf16_results
    checks = judge_checks(meta, quant_model, w4a16, cfg.tolerances)
    first_mode = next((m for m in cfg.modes if m in W4A16_MODES), cfg.modes[0])
    headline = next((r for r in results if r["mode"] == first_mode), None)
    summary = {
        "w4a16_model": str(w4a16_dir),
        "gpu": torch.cuda.get_device_name(0),
        "gated_deltanet_kernels": gated_deltanet_backend(),
        "config": asdict(cfg),
        "load_s": w4a16["load_s"],
        "weights_gb": w4a16["weights_gb"],
        "active_decode_gb": w4a16["active_decode_gb"],
        "platform": (
            {"mode": headline["mode"], "batch_size": headline["batch_size"], "prompt_len": headline["prompt_len"],
             **{k: headline[k] for k in PLATFORM_KEYS}}
            if headline is not None
            else None
        ),
        "results": results,
        "speedup_vs_bf16": speedups_vs_bf16(results),
        "checks": checks,
        "passed": all(c["passed"] for c in checks.values()),
    }
    if "bf16_hf" in cfg.modes:
        summary["bf16_model"] = bf16_model
    if bf16_skipped:
        summary["bf16_hf_skipped"] = bf16_skipped
    for name, c in checks.items():
        logger.info("speed check %-20s %s", name, "PASS" if c["passed"] else "FAIL")
    logger.info("speed: %s", "PASSED" if summary["passed"] else "FAILED")
    return summary
