"""Load a real LLM linear-weight / activation slice for PAD-QAT checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


DEFAULT_MODEL_PATH = "/share/models/Meta-Llama-3-8B"


@dataclass
class LLMSlice:
    name: str
    X: torch.Tensor  # (N, d_in)
    y: torch.Tensor  # (N,)  target for one output channel
    w_fp: torch.Tensor  # (d_in,) fp weight row
    q: torch.Tensor  # integer codes (float64 stored)
    bits: int
    scale_rtn: float = 1.0


def _quantize_symmetric(w: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric uniform quant; returns (codes as float, scale)."""
    qmax = (1 << (bits - 1)) - 1
    scale = w.abs().max().clamp_min(1e-12) / qmax
    codes = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return codes.to(torch.float64), scale.to(torch.float64)


def restrict_slice(slice_: LLMSlice, idx: torch.Tensor, tag: str | None = None) -> LLMSlice:
    """Restrict to input columns ``idx`` and rebuild a consistent target y=Xw."""
    X = slice_.X[:, idx]
    w = slice_.w_fp[idx]
    q = slice_.q[idx]
    y = X @ w
    name = slice_.name if tag is None else f"{slice_.name}.{tag}"
    return LLMSlice(
        name=name,
        X=X,
        y=y,
        w_fp=w,
        q=q,
        bits=slice_.bits,
        scale_rtn=slice_.scale_rtn,
    )


@torch.no_grad()
def load_llama_linear_slice(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    layer_idx: int = 0,
    module: str = "mlp.down_proj",
    out_channel: int = 0,
    n_tokens: int = 512,
    seq_len: int = 128,
    bits: int = 2,
    seed: int = 0,
    device: str = "cuda",
) -> LLMSlice:
    """Read one real Llama linear row + its module input activations.

    Loads ``/share/models/Meta-Llama-3-8B`` (or ``model_path``), runs a short
    calib forward, and hooks the chosen layer module's inputs.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    model_path = str(model_path)
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Prefer dtype= (transformers>=4.56); fall back for older versions.
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
    model.eval()
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model.to(dev)

    layer = model.model.layers[layer_idx]
    mod = layer
    for p in module.split("."):
        mod = getattr(mod, p)
    if not hasattr(mod, "weight"):
        raise AttributeError(f"Module {module} has no weight")

    weight = mod.weight.detach().float().cpu()  # (out, in)
    if not (0 <= out_channel < weight.shape[0]):
        raise IndexError(f"out_channel={out_channel} out of range for {tuple(weight.shape)}")

    captured: list[torch.Tensor] = []

    def _hook(_module, inputs, _output):
        x = inputs[0].detach().float().cpu()
        captured.append(x.reshape(-1, x.shape[-1]))

    handle = mod.register_forward_hook(_hook)
    texts = [
        "The quick brown fox jumps over the lazy dog. " * 16,
        "In mathematics, quantization maps continuous values onto a discrete codebook. " * 12,
        "Large language models stack transformer blocks with attention and MLP projections. " * 12,
        "WikiText calibration samples are often used for post-training weight quantization. " * 12,
    ]
    enc = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=seq_len,
    )
    enc = {k: v.to(dev) for k, v in enc.items()}
    try:
        _ = model(**enc)
    finally:
        handle.remove()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not captured:
        raise RuntimeError(f"Failed to capture activations for {module}")

    X_all = torch.cat(captured, dim=0).to(torch.float64)
    if X_all.shape[0] > n_tokens:
        idx = torch.randperm(X_all.shape[0])[:n_tokens]
        X = X_all[idx]
    else:
        X = X_all

    w_row = weight[out_channel].to(torch.float64)
    y = X @ w_row
    codes, scale = _quantize_symmetric(w_row, bits=bits)

    return LLMSlice(
        name=f"llama3-8b.L{layer_idx}.{module}.out{out_channel}.W{bits}",
        X=X,
        y=y,
        w_fp=w_row,
        q=codes,
        bits=bits,
        scale_rtn=float(scale),
    )


def make_synthetic_slice(
    n: int = 64,
    d: int = 16,
    bits: int = 2,
    seed: int = 0,
) -> LLMSlice:
    """Random (X, w) slice with RTN codes — for unit tests without HF weights."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, dtype=torch.float64, generator=g)
    w = torch.randn(d, dtype=torch.float64, generator=g)
    y = X @ w
    q, scale = _quantize_symmetric(w, bits=bits)
    return LLMSlice(name="synthetic", X=X, y=y, w_fp=w, q=q, bits=bits, scale_rtn=float(scale))
