"""Layer-wise forward for PPL / KL.

Aligned with FlexRound ``eval/bench/kl_ppl_eval.py`` and ReQuant
``utils/eval_utils._get_logits``:

  * ``model.cpu()``; shuttle **one** decoder block to GPU at a time
  * activation buffers ``inps``/``outs`` on GPU (same as FlexRound/ReQuant)
  * return post-norm hidden on CPU
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.modeling.block_replay import (
    BlockContext,
    ModulePlacement,
    block_hidden_states,
    block_layer_types,
    capture_per_type_kwargs,
    hybrid_reason,
)
from eval.distribute import cleanup_memory

logger = logging.getLogger("auto_quant.eval")

_REPLAY_KWARGS = ("attention_mask", "position_ids", "position_embeddings", "cache_position")


class _CaptureDone(Exception):
    """Stops the model forward once block-0 inputs have been captured."""


def _detach_to(value, device: torch.device):
    """Detach a captured forward kwarg (tensor or tuple/list of tensors) onto ``device``."""
    if torch.is_tensor(value):
        return value.detach().to(device)
    if isinstance(value, (tuple, list)) and value and torch.is_tensor(value[0]):
        return type(value)(t.detach().to(device) if torch.is_tensor(t) else t for t in value)
    return value


def _pick_act_device(
    *,
    preferred: torch.device,
    n: int,
    seq_len: int,
    hidden_size: int,
    dtype: torch.dtype,
) -> torch.device:
    """FlexRound keeps ``inps`` on CUDA; fall back to CPU if the card is nearly full."""
    if preferred.type != "cuda" or not torch.cuda.is_available():
        return torch.device("cpu")
    bytes_per = torch.tensor([], dtype=dtype).element_size()
    # inps + outs + one layer slack
    need = 2 * n * seq_len * hidden_size * bytes_per + 2 * (1024**3)
    free, _ = torch.cuda.mem_get_info()
    if free < need:
        logger.warning(
            "GPU free %.1f GiB < ~%.1f GiB needed for layerwise acts; "
            "using CPU activations (slower). Free the card for FlexRound-speed eval.",
            free / (1024**3),
            need / (1024**3),
        )
        return torch.device("cpu")
    return preferred


@torch.no_grad()
def get_hidden_states(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    seq_len: int,
    max_batches: int | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return post-norm hidden states (CPU) and windowed ``input_ids``.

    Inputs are validated before the model is touched; ``config.use_cache``,
    the block-0 capture wrapper and module placement are restored on every
    exit, including failures.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    n = input_ids.numel() // seq_len
    if n < 1:
        raise ValueError(f"Not enough tokens ({input_ids.numel()}) for seq_len={seq_len}")
    windows = input_ids[:, : n * seq_len].view(n, seq_len)
    if max_batches is not None and max_batches > 0:
        windows = windows[:max_batches]
        n = int(windows.shape[0])

    analyzer = ModelAnalyzer(model)
    norm = analyzer.get_norm_before_head()
    if norm is None:
        raise RuntimeError("Could not locate final RMSNorm for layer-wise eval")
    use_cache = getattr(model.config, "use_cache", False)
    model.config.use_cache = False
    try:
        hidden = _layerwise_hidden_states(model, analyzer, norm, windows, device)
    finally:
        model.config.use_cache = use_cache
    return hidden, windows.cpu()


def _layerwise_hidden_states(model, analyzer, norm, windows, device) -> torch.Tensor:
    layers = analyzer.get_layers()
    n, seq_len = int(windows.shape[0]), int(windows.shape[1])
    model.cpu()
    model.eval()

    dtype = next(model.parameters()).dtype
    hidden_size = analyzer.hidden_size
    act_device = _pick_act_device(
        preferred=device, n=n, seq_len=seq_len, hidden_size=hidden_size, dtype=dtype
    )
    # Layer compute still prefers CUDA when available (one block at a time).
    compute = device if device.type == "cuda" and torch.cuda.is_available() else act_device
    if compute.type == "cuda":
        free, _ = torch.cuda.mem_get_info()
        if free < 1.5 * (1024**3):
            logger.warning(
                "GPU free %.1f GiB too low for even one layer; full CPU layerwise.",
                free / (1024**3),
            )
            compute = torch.device("cpu")
            act_device = compute

    # FlexRound / ReQuant: corpus activations on compute device when VRAM allows.
    inps = torch.zeros((n, seq_len, hidden_size), dtype=dtype, device=act_device)
    cache: dict[str, Any] = {"i": 0}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            if hasattr(module, "attention_type"):
                self.attention_type = module.attention_type

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp.detach().to(act_device)
            cache["i"] += 1
            for k in _REPLAY_KWARGS:
                if k in kwargs:
                    cache[k] = _detach_to(kwargs[k], act_device)
            raise _CaptureDone

    block0 = layers[0]
    placement = ModulePlacement([*analyzer.get_pre_block_modules(), block0])
    try:
        placement.move(compute)
        layers[0] = Catcher(block0)
        for i in range(n):
            try:
                model(windows[i : i + 1].to(compute), use_cache=False)
            except _CaptureDone:
                pass
    finally:
        layers[0] = block0
        placement.restore()
        cleanup_memory()

    outs = torch.zeros_like(inps)
    layer_kwargs = {k: cache[k] for k in _REPLAY_KWARGS if k in cache}
    ctx = BlockContext((), layer_kwargs)
    reason = hybrid_reason(analyzer)
    if reason is not None:
        # Hybrid stacks (e.g. Qwen3.5 linear + full attention) pass a different
        # attention_mask to each layer type, so block 0's mask must not be
        # replayed everywhere. Reuse the calibration per-type capture, which
        # records kwargs without materializing any decoder block.
        layer_types = block_layer_types(analyzer)
        per_type, _, _ = capture_per_type_kwargs(
            model, analyzer, windows[:1], compute, layer_types
        )
        per_type = {t: _detach_to(mask, act_device) for t, mask in per_type.items()}
        ctx = BlockContext((), layer_kwargs, per_type, layer_types)
        logger.info(
            "Hybrid decoder detected (%s); replaying per-layer-type attention masks "
            "(types: %s).",
            reason,
            sorted(set(layer_types)),
        )

    for i in tqdm(range(len(layers)), ncols=80, desc="Forwarding layers"):
        layer = layers[i].to(compute)
        try:
            block_kwargs = ctx.kwargs(i)
            for j in range(n):
                kw = {
                    k: (v.to(compute) if torch.is_tensor(v) else v)
                    if not isinstance(v, (tuple, list))
                    else type(v)(t.to(compute) if torch.is_tensor(t) else t for t in v)
                    for k, v in block_kwargs.items()
                }
                hidden = inps[j].unsqueeze(0).to(compute)
                out = block_hidden_states(layer(hidden, **kw), hidden.shape)
                outs[j] = out[0].detach().to(act_device)
        finally:
            layers[i] = layer.cpu()
        del layer
        cleanup_memory()
        inps, outs = outs, inps

    # Write normalized windows into one preallocated CPU bank instead of
    # concatenating a list (which briefly holds two full copies).
    hidden_bank = None
    norm.to(compute)
    try:
        for i in range(n):
            hs = norm(inps[i : i + 1].to(compute)).detach()
            if hidden_bank is None:
                hidden_bank = torch.empty((n, *hs.shape[1:]), dtype=hs.dtype)
            hidden_bank[i] = hs[0].cpu()
    finally:
        norm.cpu()
        cleanup_memory()
    return hidden_bank


KL_POSITION_MASKS = frozenset({"next_token", "all_tokens"})


def tokenwise_kl_from_logits(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
) -> torch.Tensor:
    """Return ``KL(teacher || student)`` per token in FP32 (nats).

    Upcasting to FP32 before ``log_softmax`` avoids BF16 rounding drift and
    spurious negative KL on close distributions.
    """
    log_teacher = F.log_softmax(teacher_logits.float(), dim=-1)
    log_student = F.log_softmax(student_logits.float(), dim=-1)
    return (log_teacher.exp() * (log_teacher - log_student)).sum(dim=-1)


def _finalize_kl(kl_sum: float, kl_tokens: int, *, label: str) -> float:
    mean_kl = kl_sum / max(kl_tokens, 1)
    if mean_kl < -1e-6:
        raise RuntimeError(
            f"{label} became materially negative ({mean_kl:.3e}); "
            "reference/student logits are invalid."
        )
    if mean_kl < 0.0:
        logger.warning("Clamping aggregate %s %.3e to 0.0 (FP32 round-off).", label, mean_kl)
        return 0.0
    return float(mean_kl)


@torch.no_grad()
def ppl_from_hidden(
    hidden: torch.Tensor,
    input_ids: torch.Tensor,
    lm_head: nn.Module,
    *,
    device: torch.device | None = None,
    chunk_size: int = 16,
) -> float:
    """Teacher-forced PPL from post-norm hidden states + ``lm_head`` (FP32, token-weighted)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lm_head = lm_head.to(device)
    nll_sum = 0.0
    nll_tokens = 0
    try:
        for i in tqdm(range(hidden.shape[0]), ncols=80, desc="PPL from hidden"):
            h = hidden[i].to(device)
            labels = input_ids[i].to(device)
            seq_len = int(h.shape[0])
            for start in range(0, max(0, seq_len - 1), chunk_size):
                end = min(seq_len - 1, start + chunk_size)
                if end <= start:
                    continue
                logits = lm_head(h[start:end]).float()
                loss = F.cross_entropy(
                    logits, labels[start + 1 : end + 1], reduction="none"
                )
                nll_sum += float(loss.double().sum().item())
                nll_tokens += int(end - start)
                del logits, loss
            del h, labels
            cleanup_memory()
    finally:
        lm_head.cpu()
        cleanup_memory()
    return float(math.exp(nll_sum / max(nll_tokens, 1)))


@torch.no_grad()
def ppl_kl_metrics_from_hidden(
    q_hidden: torch.Tensor,
    ref_hidden: torch.Tensor,
    input_ids: torch.Tensor,
    q_lm_head: nn.Module,
    ref_lm_head: nn.Module,
    *,
    device: torch.device | None = None,
    top_k: int = 20,
    chunk_size: int = 16,
    kl_position_mask: str = "next_token",
) -> dict[str, Any]:
    """Compute FP32 token-weighted PPL, full-vocabulary KL, and teacher-top-k KL.

    All reductions sum exact per-token losses in FP64 divided by exact token
    counts, so partial chunks are weighted accurately and results are invariant
    to ``chunk_size``.
    """
    mask_mode = str(kl_position_mask).strip().lower()
    if mask_mode not in KL_POSITION_MASKS:
        raise ValueError(
            f"kl_position_mask must be one of {sorted(KL_POSITION_MASKS)}; "
            f"got {kl_position_mask!r}."
        )
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # lm_head needs ~vocab*hidden; fall back to CPU if the card is full (e.g. sweep).
    if device.type == "cuda" and torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if free < 2 * (1024**3):
            logger.warning(
                "GPU free %.1f GiB < 2 GiB; running PPL&KL lm_head on CPU.",
                free / (1024**3),
            )
            device = torch.device("cpu")
    q_lm_head = q_lm_head.to(device)
    ref_lm_head = ref_lm_head.to(device)

    nll_sum = 0.0
    nll_tokens = 0
    kl_full_sum = 0.0
    kl_topk_sum = 0.0
    kl_tokens = 0
    nsamples = int(q_hidden.shape[0])
    seq_len = int(q_hidden.shape[1]) if q_hidden.dim() >= 2 else 0
    topk_k = int(top_k) if int(top_k) > 0 else 20

    try:
        for i in tqdm(range(nsamples), ncols=80, desc="PPL&KL"):
            q_h = q_hidden[i].to(device)
            ref_h = ref_hidden[i].to(device)
            labels = input_ids[i].to(device)
            win_len = int(q_h.shape[0])
            nll_limit = max(0, win_len - 1)
            kl_limit = nll_limit if mask_mode == "next_token" else win_len
            eval_limit = max(nll_limit, kl_limit)

            for start in range(0, eval_limit, chunk_size):
                end = min(eval_limit, start + chunk_size)
                if end <= start:
                    continue
                q_logits = q_lm_head(q_h[start:end]).float()
                ref_logits = ref_lm_head(ref_h[start:end]).float()

                nll_end = min(end, nll_limit)
                if nll_end > start:
                    n_nll = nll_end - start
                    loss = F.cross_entropy(
                        q_logits[:n_nll],
                        labels[start + 1 : nll_end + 1],
                        reduction="none",
                    )
                    nll_sum += float(loss.double().sum().item())
                    nll_tokens += n_nll
                    del loss

                kl_end = min(end, kl_limit)
                if kl_end > start:
                    n_kl = kl_end - start
                    q_slice = q_logits[:n_kl]
                    r_slice = ref_logits[:n_kl]
                    kl_full_vec = tokenwise_kl_from_logits(q_slice, r_slice)
                    kl_full_sum += float(kl_full_vec.double().sum().item())

                    k_eff = min(topk_k, int(r_slice.shape[-1]))
                    ref_topk, indices = r_slice.topk(k_eff, dim=-1, sorted=False)
                    q_gather = q_slice.gather(-1, indices)
                    kl_topk_vec = tokenwise_kl_from_logits(q_gather, ref_topk)
                    kl_topk_sum += float(kl_topk_vec.double().sum().item())
                    kl_tokens += n_kl
                    del kl_full_vec, ref_topk, indices, q_gather, kl_topk_vec

                del q_logits, ref_logits
            del q_h, ref_h, labels
            cleanup_memory()
    finally:
        q_lm_head.cpu()
        ref_lm_head.cpu()
        cleanup_memory()

    mean_nll = nll_sum / max(nll_tokens, 1)
    ppl = float(math.exp(mean_nll))
    kl_full = _finalize_kl(kl_full_sum, kl_tokens, label="full-vocabulary KL")
    kl_topk = _finalize_kl(kl_topk_sum, kl_tokens, label=f"top-{topk_k} KL")
    return {
        "ppl": ppl,
        "mean_nll": float(mean_nll),
        "kl_full": kl_full,
        "kl_topk": kl_topk,
        "top_k": topk_k,
        "windows": nsamples,
        "seq_len": seq_len,
        "nll_tokens": nll_tokens,
        "kl_tokens": kl_tokens,
        "kl_position_mask": mask_mode,
    }


@torch.no_grad()
def ppl_kl_from_hidden(
    q_hidden: torch.Tensor,
    ref_hidden: torch.Tensor,
    input_ids: torch.Tensor,
    q_lm_head: nn.Module,
    ref_lm_head: nn.Module,
    *,
    device: torch.device | None = None,
    top_k: int = 20,
    chunk_size: int = 16,
    kl_position_mask: str = "next_token",
) -> tuple[float, float]:
    """Quant PPL + KL (full-vocab when ``top_k <= 0``, else renormalized teacher top-k)."""
    details = ppl_kl_metrics_from_hidden(
        q_hidden,
        ref_hidden,
        input_ids,
        q_lm_head,
        ref_lm_head,
        device=device,
        top_k=top_k if int(top_k) > 0 else 20,
        chunk_size=chunk_size,
        kl_position_mask=kl_position_mask,
    )
    primary_kl = details["kl_full"] if int(top_k) <= 0 else details["kl_topk"]
    return details["ppl"], primary_kl
