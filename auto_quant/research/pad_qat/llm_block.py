"""Load a real Llama linear weight block + matching activations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

DEFAULT_MODEL_PATH = "/share/models/Meta-Llama-3-8B"


@dataclass
class WeightBlock:
    name: str
    X: torch.Tensor  # (N, d_block)
    W: torch.Tensor  # (m_rows, d_block)


@torch.no_grad()
def load_llama_weight_block(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    layer_idx: int = 0,
    module: str = "mlp.down_proj",
    d_block: int = 64,
    m_rows: int = 256,
    n_tokens: int = 1024,
    seq_len: int = 128,
    seed: int = 0,
    device: str = "cuda",
    row_offset: int = 0,
    col_offset: int = 0,
) -> WeightBlock:
    """Capture module inputs and slice W[row:row+m, col:col+d]."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    model_path = str(model_path)
    if not Path(model_path).exists():
        raise FileNotFoundError(model_path)

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.float16, low_cpu_mem_usage=True
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True
        )
    model.eval()
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model.to(dev)

    mod = model.model.layers[layer_idx]
    for p in module.split("."):
        mod = getattr(mod, p)
    W_full = mod.weight.detach().float().cpu()  # (out, in)

    captured: list[torch.Tensor] = []

    def _hook(_m, inputs, _out):
        x = inputs[0].detach().float().cpu().reshape(-1, inputs[0].shape[-1])
        captured.append(x)

    handle = mod.register_forward_hook(_hook)
    texts = [
        "The quick brown fox jumps over the lazy dog. " * 20,
        "Quantization maps continuous weights to discrete codes with a scale. " * 16,
        "Transformer MLP down-projections mix high-dimensional activations. " * 16,
        "Calibration tokens from prose approximate the activation covariance. " * 16,
    ]
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=seq_len)
    enc = {k: v.to(dev) for k, v in enc.items()}
    try:
        _ = model(**enc)
    finally:
        handle.remove()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not captured:
        raise RuntimeError("no activations captured")
    X_all = torch.cat(captured, dim=0).to(torch.float64)
    if X_all.shape[0] > n_tokens:
        idx = torch.randperm(X_all.shape[0])[:n_tokens]
        X_all = X_all[idx]

    out_f, in_f = W_full.shape
    r0 = min(row_offset, max(0, out_f - m_rows))
    c0 = min(col_offset, max(0, in_f - d_block))
    W = W_full[r0 : r0 + m_rows, c0 : c0 + d_block].to(torch.float64)
    X = X_all[:, c0 : c0 + d_block]

    # Ensure full column rank numerically via tiny jitter if needed
    if int(torch.linalg.matrix_rank(X, tol=1e-8)) < d_block:
        X = X + 1e-6 * torch.randn_like(X)

    return WeightBlock(
        name=f"llama3-8b.L{layer_idx}.{module}.r{r0}:{r0+m_rows}.c{c0}:{c0+d_block}",
        X=X,
        W=W,
    )
