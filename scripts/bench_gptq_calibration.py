#!/usr/bin/env python
"""Micro-benchmarks for the GPTQ calibration fast paths (CPU or one GPU).

Each benchmark times an optimized path against the path it replaces on the
same inputs and reports whether the results are bit-identical; on CUDA a
mismatch is reported (with its size), not hidden, because batched kernels
may round differently from their per-item counterparts.

  phase1    serial ``GPTQ.fasterquant`` per expert linear vs the shape-batched
            Phase-1 solve (plain GPTQ, gate/up pairs sharing one Hessian)
  stats     statistics forwards of a q/k/v group through an attention + MoE
            block: full forwards vs early-stopped forwards
  dispatch  Qwen3.5 unfused-expert dispatch: per-expert ``torch.where`` loop
            vs one sorted pass (needs ``transformers`` with ``qwen3_5_moe``)

Examples (shapes of one Qwen3-30B-A3B-like layer):

  python scripts/bench_gptq_calibration.py phase1 --device cuda:0 \\
      --experts 128 --rows 768 --cols 2048 --batch 0
  python scripts/bench_gptq_calibration.py stats --device cuda:0 \\
      --experts 128 --hidden 2048 --tokens 4096 --batches 8
  python scripts/bench_gptq_calibration.py dispatch --device cuda:0 \\
      --experts 256 --hidden 2048 --tokens 8192 --top-k 8
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auto_quant.calibration.driver import (  # noqa: E402
    _BlockContext,
    _make_quantizer,
    _StatisticsPass,
)
from auto_quant.kernels.gptq import GPTQ  # noqa: E402
from auto_quant.kernels.requant import gptq_phase1_shape_batched  # noqa: E402


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed(fn, device, repeats):
    """Median wall-clock seconds of ``repeats`` runs (after one warm-up)."""
    result = fn()
    times = []
    for _ in range(repeats):
        _sync(device)
        start = time.perf_counter()
        result = fn()
        _sync(device)
        times.append(time.perf_counter() - start)
    return result, statistics.median(times)


def _report(name, baseline_s, optimized_s, identical, detail=""):
    print(
        f"{name}: baseline {baseline_s * 1e3:.1f} ms, optimized {optimized_s * 1e3:.1f} ms, "
        f"speedup x{baseline_s / max(optimized_s, 1e-12):.2f}, "
        f"bit-identical={identical}{(' ' + detail) if detail else ''}"
    )


# -- phase1 ---------------------------------------------------------------------


def bench_phase1(args, device):
    torch.manual_seed(0)
    quant = SimpleNamespace(bits=args.bits, sym=not args.asym, clip_scale_search=args.clip_scale_search)
    hessians = []
    for _ in range(args.experts):
        X = torch.randn(args.cols, args.samples, device=device)
        hessians.append(2 * X @ X.T / args.samples)
    weights = [torch.randn(args.rows, args.cols, device=device) * 0.02 for _ in range(2 * args.experts)]

    def make():
        items = []
        for i, weight in enumerate(weights):
            layer = nn.Linear(args.cols, args.rows, bias=False, device=device)
            layer.weight.data.copy_(weight)
            wrapper = GPTQ(layer)
            wrapper.H = hessians[i // 2]  # gate/up of one expert share H
            wrapper.quantizer = _make_quantizer(quant)
            items.append((f"experts.{i // 2}.{'gate' if i % 2 == 0 else 'up'}_proj", wrapper))
        return items

    def serial():
        items = make()
        for _name, wrapper in items:
            wrapper.fasterquant(blocksize=args.blocksize)
        return items

    def batched():
        items = make()
        size = len(items) if args.batch <= 0 else args.batch
        for start in range(0, len(items), size):
            gptq_phase1_shape_batched(items[start : start + size], blocksize=args.blocksize, device=device)
        return items

    serial_items, serial_s = _timed(serial, device, args.repeats)
    batched_items, batched_s = _timed(batched, device, args.repeats)
    mismatched = total = 0
    worst_steps = 0.0
    for (_n, s), (_m, b) in zip(serial_items, batched_items):
        diff = (s.layer.weight.data - b.layer.weight.data).abs()
        mismatched += int((diff > 0).sum())
        total += diff.numel()
        worst_steps = max(worst_steps, float((diff / s.quantizer.scale.reshape(-1, 1)).max()))
    _report(
        f"phase1 [{2 * args.experts} x ({args.rows}, {args.cols}), {args.bits}-bit]",
        serial_s,
        batched_s,
        mismatched == 0,
        f"(mismatched {mismatched}/{total}, worst {worst_steps:.2f} grid steps)",
    )


# -- stats ----------------------------------------------------------------------


class _Expert(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.gate_proj = nn.Linear(d, h, bias=False)
        self.up_proj = nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Block(nn.Module):
    """Attention + top-k MoE, the shape of a MoE decoder block."""

    def __init__(self, d, heads, experts, top_k, h):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.router = nn.Linear(d, experts, bias=False)
        self.experts = nn.ModuleList(_Expert(d, h) for _ in range(experts))
        self.heads, self.top_k = heads, top_k

    def forward(self, x, **_kwargs):
        B, T, D = x.shape
        shape = (B, T, self.heads, D // self.heads)
        q, k, v = (proj(x).view(shape).transpose(1, 2) for proj in (self.q_proj, self.k_proj, self.v_proj))
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + self.o_proj(attn)
        flat = x.reshape(-1, D)
        weights, index = torch.softmax(self.router(flat), -1).topk(self.top_k, dim=-1)
        out = torch.zeros_like(flat)
        for e in index.unique().tolist():
            token, slot = (index == e).nonzero(as_tuple=True)
            out.index_add_(0, token, weights[token, slot, None] * self.experts[e](flat[token]))
        return x + out.view(B, T, D)


def bench_stats(args, device):
    torch.manual_seed(0)
    seq = args.tokens // args.batch_size
    block = _Block(args.hidden, args.heads, args.experts, args.top_k, args.moe_hidden).to(device).eval()
    bank = torch.randn(args.batches * args.batch_size, seq, args.hidden, device=device)
    names = ["q_proj", "k_proj", "v_proj"]
    ctx = _BlockContext((), {}, batch_size=args.batch_size)

    def run(early_stop):
        wrappers = {name: GPTQ(getattr(block, name)) for name in names}
        for name in names[1:]:
            wrappers[name].H = None
        stats = _StatisticsPass(
            {name: getattr(block, name) for name in names},
            [(names, wrappers, True, False)],
            early_stop=early_stop,
        )
        try:
            with torch.no_grad():
                stats.run(block, bank, range(bank.shape[0]), ctx, 0, device)
        finally:
            for handle in stats.handles:
                handle.remove()
        return wrappers["q_proj"].H, stats.early_stopped

    (full_H, _), full_s = _timed(lambda: run(False), device, args.repeats)
    (early_H, stopped), early_s = _timed(lambda: run(True), device, args.repeats)
    _report(
        f"stats [q/k/v of attention+MoE({args.experts} experts), {args.batches} batches]",
        full_s,
        early_s,
        torch.equal(full_H, early_H),
        f"(early-stopped {stopped}/{args.batches} forwards)",
    )


# -- dispatch -------------------------------------------------------------------


def _previous_dispatch(self, hidden_states, top_k_index, top_k_weights):
    final_hidden_states = torch.zeros_like(hidden_states)
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in expert_hit:
        expert_idx = expert_idx[0]
        if expert_idx == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current = self.experts[expert_idx](hidden_states[token_idx])
        current = current * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current.to(final_hidden_states.dtype))
    return final_hidden_states


def bench_dispatch(args, device):
    from auto_quant.modeling.fused_moe.qwen3_5_moe import LinearQwen3_5MoeSparseMoeBlock

    torch.manual_seed(0)
    dtype = getattr(torch, args.dtype)
    module = SimpleNamespace(
        num_experts=args.experts,
        experts=nn.ModuleList(_Expert(args.hidden, args.moe_hidden) for _ in range(args.experts)).to(device, dtype),
    )
    hidden = torch.randn(args.tokens, args.hidden, device=device, dtype=dtype)
    weights, index = torch.softmax(torch.randn(args.tokens, args.experts, device=device), -1).topk(args.top_k, -1)
    weights = weights.to(dtype)
    with torch.no_grad():
        old, old_s = _timed(lambda: _previous_dispatch(module, hidden, index, weights), device, args.repeats)
        new, new_s = _timed(
            lambda: LinearQwen3_5MoeSparseMoeBlock.experts_forward(module, hidden, index, weights),
            device,
            args.repeats,
        )
    _report(
        f"dispatch [{args.experts} experts, top-{args.top_k}, {args.tokens} tokens, {args.dtype}]",
        old_s,
        new_s,
        torch.equal(old, new),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bench", choices=["phase1", "stats", "dispatch", "all"])
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--experts", type=int, default=16)
    # phase1
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--cols", type=int, default=512)
    parser.add_argument("--samples", type=int, default=2048, help="tokens behind each synthetic Hessian")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--asym", action="store_true")
    parser.add_argument("--clip-scale-search", action="store_true")
    parser.add_argument("--blocksize", type=int, default=128)
    parser.add_argument("--batch", type=int, default=0, help="phase1 linears per batched solve (0 = all)")
    # stats / dispatch
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--moe-hidden", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=2048, help="tokens per forward")
    parser.add_argument("--batch-size", type=int, default=2, help="stats: windows per forward")
    parser.add_argument("--batches", type=int, default=4, help="stats: forwards per pass")
    parser.add_argument("--dtype", default="float32", help="dispatch dtype (float32 / bfloat16 / float16)")
    args = parser.parse_args()
    device = torch.device(args.device)
    print(f"device={device} torch={torch.__version__} threads={torch.get_num_threads()}")
    for name, fn in (("phase1", bench_phase1), ("stats", bench_stats), ("dispatch", bench_dispatch)):
        if args.bench in (name, "all"):
            fn(args, device)


if __name__ == "__main__":
    main()
