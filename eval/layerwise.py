"""Layer-wise forward for PPL / KL.

Aligned with FlexRound ``eval/bench/kl_ppl_eval.py`` and ReQuant
``utils/eval_utils._get_logits``:

  * ``model.cpu()``; shuttle **one** decoder block to GPU at a time
  * activation buffers ``inps``/``outs`` on GPU (same as FlexRound/ReQuant)
  * return post-norm hidden on CPU
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.modeling.block_replay import (
    BlockContext,
    ContextRecorder,
    ModulePlacement,
    block_hidden_states,
    block_layer_types,
    capture_per_type_kwargs,
    has_window_tensor,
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
    norm = analyzer.get_final_module()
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
    hidden_size = analyzer.stream_size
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
    recorder = ContextRecorder(n)

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            if hasattr(module, "attention_type"):
                self.attention_type = module.attention_type

        def forward(self, inp, **kwargs):
            i = cache["i"]
            inps[i] = inp.detach().to(act_device)
            cache["i"] += 1
            recorder.observe(
                (),
                {k: _detach_to(v, act_device) for k, v in kwargs.items() if k in _REPLAY_KWARGS or torch.is_tensor(v)},
                1,
                (slice(0, 1), slice(i, i + 1)),
            )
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
    # Other arguments than the known ones matter only if they change with the window (Qwen4's PLE token ids).
    layer_kwargs = {
        k: v for k, v in recorder.context()[1].items() if k in _REPLAY_KWARGS or has_window_tensor(v)
    }
    ctx = BlockContext((), layer_kwargs)
    reason = hybrid_reason(analyzer)
    if reason is not None:
        # Hybrid stacks (e.g. Qwen3.5 linear + full attention) pass a different
        # attention_mask to each layer type, so block 0's mask must not be
        # replayed everywhere. Reuse the calibration per-type capture, which
        # records kwargs without materializing any decoder block.
        layer_types = block_layer_types(analyzer)
        if has_window_tensor(layer_kwargs.get("attention_mask")):
            raise RuntimeError("attention masks that differ between windows are not supported in a hybrid decoder.")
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
            for j in range(n):
                _, block_kwargs = ctx.resized(i, 1, [j])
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


@torch.no_grad()
def ppl_from_hidden(
    hidden: torch.Tensor,
    input_ids: torch.Tensor,
    lm_head: nn.Module,
    *,
    device: torch.device | None = None,
    chunk_size: int = 16,
) -> float:
    """Teacher-forced PPL from post-norm hidden states + ``lm_head``."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lm_head = lm_head.to(device)
    nlls: list[torch.Tensor] = []
    for i in tqdm(range(hidden.shape[0]), ncols=80, desc="PPL from hidden"):
        h = hidden[i].to(device)
        labels = input_ids[i].to(device)
        chunk_nlls = []
        for start in range(0, max(0, h.shape[0] - 1), chunk_size):
            end = min(h.shape[0] - 1, start + chunk_size)
            if end <= start:
                continue
            logits = lm_head(h[start:end])
            loss = F.cross_entropy(logits, labels[start + 1 : end + 1], reduction="none")
            chunk_nlls.append(loss.float())
            del logits, loss
        nlls.append(torch.cat(chunk_nlls).mean().unsqueeze(0))
        del h, labels, chunk_nlls
        cleanup_memory()
    ppl = float(torch.exp(torch.cat(nlls).mean()).item())
    lm_head.cpu()
    cleanup_memory()
    return ppl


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
) -> tuple[float, float]:
    """Quant PPL + top-k KL (chunked lm_head, same as FlexRound bench)."""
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

    nlls: list[torch.Tensor] = []
    kl_sum = 0.0
    nsamples = q_hidden.shape[0]

    for i in tqdm(range(nsamples), ncols=80, desc="PPL&KL"):
        q_h = q_hidden[i].to(device)
        ref_h = ref_hidden[i].to(device)
        labels = input_ids[i].to(device)

        chunk_nlls = []
        for start in range(0, max(0, q_h.shape[0] - 1), chunk_size):
            end = min(q_h.shape[0] - 1, start + chunk_size)
            if end <= start:
                continue
            logits = q_lm_head(q_h[start:end])
            loss = F.cross_entropy(logits, labels[start + 1 : end + 1], reduction="none")
            chunk_nlls.append(loss.float())
            del logits, loss
        nlls.append(torch.cat(chunk_nlls).mean().unsqueeze(0))

        kl_chunks = []
        for start in range(0, q_h.shape[0], chunk_size):
            end = min(q_h.shape[0], start + chunk_size)
            q_logits = q_lm_head(q_h[start:end])
            ref_logits = ref_lm_head(ref_h[start:end])
            ref_topk, indices = ref_logits.topk(top_k, dim=-1, sorted=False)
            q_gather = q_logits.gather(-1, indices)
            loss = F.kl_div(
                F.log_softmax(q_gather, dim=-1),
                F.softmax(ref_topk, dim=-1),
                reduction="none",
            )
            kl_chunks.append(loss.float().sum(-1).mean())
            del q_logits, ref_logits, ref_topk, indices, q_gather, loss
        kl_sum += float(torch.stack(kl_chunks).mean())
        del q_h, ref_h, labels, chunk_nlls, kl_chunks
        cleanup_memory()

    ppl = float(torch.exp(torch.cat(nlls).mean()).item())
    kl = kl_sum / max(nsamples, 1)
    q_lm_head.cpu()
    ref_lm_head.cpu()
    cleanup_memory()
    return ppl, kl
