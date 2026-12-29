#!/usr/bin/env python3
"""Standalone AWQ benchmark adapter (Lin et al., MLSys 2024, mit-han-lab/llm-awq).

Algorithm implemented (strictly standalone AWQ — NO GPTQ, NO QuaRot rotation):
  1. Per-channel activation salience collection on the exact same WikiText-2 train
     512 x 2048 calibration windows (seed=0).
  2. Auto-Scale (`auto_scale_block`, n_grid=20): grid search alpha in {0/20..19/20},
     s = x_mean^alpha / sqrt(max * min), folding 1/s into preceding RMSNorm/Linear
     and s into downstream Linear columns (exact mathematical invariance verified).
  3. Auto-Clip (`auto_clip_block`, n_grid=20, max_shrink=0.5): per-group optimal clipping
     minimizing ||W x - Q_c(W) x||_2^2 (skipping q_proj / k_proj per mit-han-lab/llm-awq).
  4. Symmetric per-group RTN quantization (group_size=128, minq=-2^(b-1), maxq=2^(b-1)-1)
     matching AutoQuant's symmetric weight grid for apples-to-apples comparison.
  5. Optional W4A4 activation quant metadata: when --a-bits < 16, records identical
     AutoQuant per-token asymmetric ActQuant settings in config.yaml + quant_config.json
     so eval.model_loader and vllm_plugin apply the exact same activation quantizer.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import yaml
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from auto_quant.calibration.data import build_calibration_batches, get_calibration_batches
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
from auto_quant.modeling.moe_unfuse import patch_fused_moe_loading, prepare_fused_moe_after_load
from auto_quant.modeling.ngram_embedding import pin_ngram_tables_


ADAPTER_VERSION = "standalone-awq-mlsys2024-v1"


def pseudo_quantize_tensor_sym(
    w: torch.Tensor,
    n_bit: int,
    q_group_size: int = 128,
    max_val_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric per-group RTN matching AutoQuant's get_minq_maxq(n_bit, sym=True)."""
    org_shape = w.shape
    org_dtype = w.dtype
    wf = w.float()
    if q_group_size > 0:
        assert org_shape[-1] % q_group_size == 0, f"in_features {org_shape[-1]} not divisible by {q_group_size}"
        wf = wf.reshape(-1, q_group_size)
    min_q = -(2 ** (n_bit - 1))
    max_q = 2 ** (n_bit - 1) - 1
    if max_val_override is not None:
        max_val = max_val_override.reshape(wf.shape[0], 1).float().clamp(min=1e-5)
    else:
        max_val = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-5)
    scales = max_val / float(max_q)
    q = torch.clamp(torch.round(wf / scales), min_q, max_q)
    dq = (q * scales).reshape(org_shape).to(org_dtype)
    return dq


@torch.no_grad()
def _search_group_scale(
    layers: list[nn.Linear],
    x_mean: torch.Tensor,
    x_sample: torch.Tensor,
    n_bit: int,
    group_size: int,
    n_grid: int = 20,
    device: torch.device = torch.device("cuda:0"),
) -> torch.Tensor:
    """Grid-search AWQ per-channel scales minimizing sum_l ||W_l X - Q(W_l * s)/s X||_2^2."""
    x_m = x_mean.to(device=device, dtype=torch.float32).clamp(min=1e-4)
    xs = x_sample.to(device=device, dtype=torch.float32)
    weights = [l.weight.data.to(device=device, dtype=torch.float32) for l in layers]
    ref_outs = [xs @ w.t() for w in weights]

    best_err = float("inf")
    best_scales = torch.ones_like(x_m)
    for ratio_i in range(n_grid):
        ratio = ratio_i / float(n_grid)
        scales = x_m.pow(ratio).clamp(min=1e-4)
        denom = (scales.max() * scales.min()).sqrt().clamp(min=1e-6)
        scales = (scales / denom).clamp(min=1e-4, max=1e4)
        inv_s = 1.0 / scales
        total_err = 0.0
        for w, ref in zip(weights, ref_outs):
            w_s = w * scales.view(1, -1)
            w_q = pseudo_quantize_tensor_sym(w_s, n_bit=n_bit, q_group_size=group_size)
            w_eff = w_q * inv_s.view(1, -1)
            out_q = xs @ w_eff.t()
            total_err += float((ref - out_q).pow(2).mean().item())
        if total_err < best_err:
            best_err = total_err
            best_scales = scales.clone()
    return best_scales


@torch.no_grad()
def _fold_rmsnorm_to_linears(norm: nn.Module, linears: list[nn.Linear], scales: torch.Tensor) -> None:
    from auto_quant.algorithms.transforms.rotation.transform import rms_norm_scale_style

    s = scales.to(device=norm.weight.device, dtype=torch.float32)
    style = rms_norm_scale_style(norm)
    if style == "unit_plus":
        norm.weight.data = ((1.0 + norm.weight.data.float()) / s - 1.0).to(norm.weight.dtype)
    else:
        norm.weight.data = (norm.weight.data.float() / s).to(norm.weight.dtype)
    for fc in linears:
        sf = scales.to(device=fc.weight.device, dtype=torch.float32)
        fc.weight.data = (fc.weight.data.float() * sf.view(1, -1)).to(fc.weight.dtype)


@torch.no_grad()
def _fold_linear_to_linear(prev_fc: nn.Linear, next_fc: nn.Linear, scales: torch.Tensor) -> None:
    s_prev = scales.to(device=prev_fc.weight.device, dtype=torch.float32)
    prev_fc.weight.data = (prev_fc.weight.data.float() / s_prev.view(-1, 1)).to(prev_fc.weight.dtype)
    if prev_fc.bias is not None:
        prev_fc.bias.data = (prev_fc.bias.data.float() / s_prev).to(prev_fc.bias.dtype)
    s_next = scales.to(device=next_fc.weight.device, dtype=torch.float32)
    next_fc.weight.data = (next_fc.weight.data.float() * s_next.view(1, -1)).to(next_fc.weight.dtype)


@torch.no_grad()
def _auto_clip_linear(
    fc: nn.Linear,
    x_sample: torch.Tensor,
    n_bit: int,
    group_size: int,
    n_grid: int = 20,
    max_shrink: float = 0.5,
    oc_batch: int = 256,
    device: torch.device = torch.device("cuda:0"),
) -> torch.Tensor:
    """Official llm-awq auto_clip_layer: per-(out_channel, group) optimal symmetric clip max_val."""
    w = fc.weight.data.to(device=device, dtype=torch.float32)
    out_features, in_features = w.shape
    n_groups = in_features // group_size
    xs = x_sample.to(device=device, dtype=torch.float32)
    n_tok = min(xs.shape[0], 512)
    if xs.shape[0] > n_tok:
        step = max(1, xs.shape[0] // n_tok)
        xs = xs[::step][:n_tok]
    x_g = xs.reshape(xs.shape[0], n_groups, group_size).permute(1, 0, 2).contiguous()

    best_max_all = torch.empty((out_features, n_groups), device=device, dtype=torch.float32)
    for oc_start in range(0, out_features, oc_batch):
        oc_end = min(out_features, oc_start + oc_batch)
        wb = w[oc_start:oc_end].reshape(oc_end - oc_start, n_groups, group_size)
        org_out = torch.einsum("gtf,bgf->gtb", x_g, wb)
        org_max = wb.abs().amax(dim=-1)
        best_err = torch.full((oc_end - oc_start, n_groups), float("inf"), device=device, dtype=torch.float32)
        best_max = org_max.clone()

        for i_s in range(int(max_shrink * n_grid)):
            shrink = 1.0 - i_s / float(n_grid)
            cur_max = (org_max * shrink).clamp(min=1e-5)
            cur_w = torch.clamp(wb, -cur_max.unsqueeze(-1), cur_max.unsqueeze(-1))
            q_w = pseudo_quantize_tensor_sym(
                cur_w.reshape(-1, group_size), n_bit=n_bit, q_group_size=group_size, max_val_override=cur_max.reshape(-1, 1)
            ).reshape_as(wb)
            cur_out = torch.einsum("gtf,bgf->gtb", x_g, q_w)
            err = (org_out - cur_out).pow(2).mean(dim=1).t()
            improved = err < best_err
            best_err = torch.where(improved, err, best_err)
            best_max = torch.where(improved, cur_max, best_max)
        best_max_all[oc_start:oc_end] = best_max
    return best_max_all


def _is_norm_module(m: nn.Module) -> bool:
    return hasattr(m, "weight") and m.weight is not None and m.weight.dim() == 1 and "norm" in type(m).__name__.lower()


def _detect_scale_groups(layer: nn.Module) -> list[dict[str, Any]]:
    """Detect mathematically invariant AWQ scale-folding groups for Llama / Qwen3.5 / Qwen4 blocks."""
    groups: list[dict[str, Any]] = []
    in_norm = getattr(layer, "input_layernorm", None)
    attn = getattr(layer, "self_attn", None) or getattr(layer, "linear_attn", None)
    if in_norm is not None and _is_norm_module(in_norm) and attn is not None:
        in_projs = []
        for pname in ("q_proj", "k_proj", "v_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "in_proj_qkvz", "in_proj_ba"):
            mod = getattr(attn, pname, None)
            if isinstance(mod, nn.Linear) and mod.in_features == in_norm.weight.numel():
                in_projs.append((f"attn.{pname}", mod))
        if in_projs:
            groups.append({
                "kind": "norm_to_linears",
                "name": "input_layernorm->attn_in",
                "prev": in_norm,
                "quant_linears": [m for _, m in in_projs],
                "fold_linears": [m for _, m in in_projs],
                "input_linear": in_projs[0][1],
            })
        v_proj = getattr(attn, "v_proj", None)
        o_proj = getattr(attn, "o_proj", None)
        if isinstance(v_proj, nn.Linear) and isinstance(o_proj, nn.Linear) and v_proj.out_features == o_proj.in_features:
            groups.append({
                "kind": "linear_to_linear",
                "name": "v_proj->o_proj",
                "prev": v_proj,
                "next": o_proj,
                "quant_linears": [o_proj],
                "fold_linears": [o_proj],
                "input_linear": o_proj,
            })

    post_norm = getattr(layer, "post_attention_layernorm", None)
    mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
    if post_norm is not None and _is_norm_module(post_norm) and mlp is not None:
        gate_proj = getattr(mlp, "gate_proj", None)
        up_proj = getattr(mlp, "up_proj", None)
        down_proj = getattr(mlp, "down_proj", None)
        if isinstance(gate_proj, nn.Linear) and isinstance(up_proj, nn.Linear):
            if gate_proj.in_features == post_norm.weight.numel():
                groups.append({
                    "kind": "norm_to_linears",
                    "name": "post_attn_norm->mlp_in",
                    "prev": post_norm,
                    "quant_linears": [gate_proj, up_proj],
                    "fold_linears": [gate_proj, up_proj],
                    "input_linear": gate_proj,
                })
            if isinstance(down_proj, nn.Linear) and up_proj.out_features == down_proj.in_features:
                groups.append({
                    "kind": "linear_to_linear",
                    "name": "up_proj->down_proj",
                    "prev": up_proj,
                    "next": down_proj,
                    "quant_linears": [down_proj],
                    "fold_linears": [down_proj],
                    "input_linear": down_proj,
                })
        else:
            all_fold: list[nn.Linear] = []
            quant_in: list[nn.Linear] = []
            router = getattr(mlp, "gate", None) or getattr(mlp, "router", None)
            if isinstance(router, nn.Linear) and router.in_features == post_norm.weight.numel():
                all_fold.append(router)
            se_gate = getattr(mlp, "shared_expert_gate", None)
            if isinstance(se_gate, nn.Linear) and se_gate.in_features == post_norm.weight.numel():
                all_fold.append(se_gate)
            shared = getattr(mlp, "shared_expert", None) or getattr(mlp, "shared_experts", None)
            if shared is not None:
                sg = getattr(shared, "gate_proj", None)
                su = getattr(shared, "up_proj", None)
                sd = getattr(shared, "down_proj", None)
                for m in (sg, su):
                    if isinstance(m, nn.Linear) and m.in_features == post_norm.weight.numel():
                        all_fold.append(m)
                        quant_in.append(m)
                if isinstance(su, nn.Linear) and isinstance(sd, nn.Linear) and su.out_features == sd.in_features:
                    groups.append({
                        "kind": "linear_to_linear",
                        "name": "shared_up->shared_down",
                        "prev": su,
                        "next": sd,
                        "quant_linears": [sd],
                        "fold_linears": [sd],
                        "input_linear": sd,
                    })
            experts = getattr(mlp, "experts", None)
            if isinstance(experts, nn.ModuleList):
                for idx, ex in enumerate(experts):
                    eg = getattr(ex, "gate_proj", None)
                    eu = getattr(ex, "up_proj", None)
                    ed = getattr(ex, "down_proj", None)
                    for m in (eg, eu):
                        if isinstance(m, nn.Linear) and m.in_features == post_norm.weight.numel():
                            all_fold.append(m)
                            quant_in.append(m)
                    if isinstance(eu, nn.Linear) and isinstance(ed, nn.Linear) and eu.out_features == ed.in_features:
                        groups.append({
                            "kind": "linear_to_linear",
                            "name": f"expert{idx}_up->down",
                            "prev": eu,
                            "next": ed,
                            "quant_linears": [ed],
                            "fold_linears": [ed],
                            "input_linear": ed,
                        })
            if quant_in:
                groups.insert(len(groups), {
                    "kind": "norm_to_linears",
                    "name": "post_attn_norm->moe_in",
                    "prev": post_norm,
                    "quant_linears": quant_in[:16],
                    "fold_linears": all_fold,
                    "input_linear": quant_in[0],
                })
    return groups


def _skip_quant_linear(name: str, mod: nn.Linear, group_size: int) -> bool:
    from auto_quant.modeling.analyzer import is_control_linear

    if is_control_linear(name):
        return True
    low = name.lower()
    if any(tok in low for tok in ("lm_head", "embed", "shared_expert_gate", "mtp.")):
        return True
    if low.endswith(".gate") or low.endswith(".router") or ".mlp.gate" in low:
        return True
    if mod.in_features % group_size != 0:
        return True
    return False


def _skip_clip_linear(name: str) -> bool:
    leaf = name.rsplit(".", 1)[-1]
    return leaf in ("q_proj", "k_proj")


def run_self_test() -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    class MiniRMSNorm(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight

    class MiniBlock(nn.Module):
        def __init__(self, d=256, inter=512):
            super().__init__()
            self.post_attention_layernorm = MiniRMSNorm(d)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(d, inter, bias=False)
            self.mlp.up_proj = nn.Linear(d, inter, bias=False)
            self.mlp.down_proj = nn.Linear(inter, d, bias=False)
        def forward(self, x):
            h = self.post_attention_layernorm(x)
            return self.mlp.down_proj(torch.nn.functional.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h))

    blk = MiniBlock().to(dev)
    x = torch.randn(64, 256, device=dev)
    x[:, :4] *= 100.0
    y_ref = blk(x).detach().clone()

    s1 = torch.rand(256, device=dev) + 0.5
    s2 = torch.rand(512, device=dev) + 0.5
    _fold_rmsnorm_to_linears(blk.post_attention_layernorm, [blk.mlp.gate_proj, blk.mlp.up_proj], s1)
    _fold_linear_to_linear(blk.mlp.up_proj, blk.mlp.down_proj, s2)
    y_folded = blk(x).detach()
    drift = float((y_ref - y_folded).abs().max().item())
    assert drift < 1e-4, f"Scale folding broke mathematical invariance: max_abs_diff={drift}"

    blk_rtn = MiniBlock().to(dev)
    blk_awq = MiniBlock().to(dev)
    blk_awq.load_state_dict(blk_rtn.state_dict())
    y_true = blk_rtn(x).detach()

    for fc in (blk_rtn.mlp.gate_proj, blk_rtn.mlp.up_proj, blk_rtn.mlp.down_proj):
        fc.weight.data = pseudo_quantize_tensor_sym(fc.weight.data, 3, 128)
    err_rtn = float((y_true - blk_rtn(x)).pow(2).mean().item())

    h_in = blk_awq.post_attention_layernorm(x).detach()
    s_in = _search_group_scale([blk_awq.mlp.gate_proj, blk_awq.mlp.up_proj], h_in.abs().mean(0), h_in, 3, 128, 20, dev)
    _fold_rmsnorm_to_linears(blk_awq.post_attention_layernorm, [blk_awq.mlp.gate_proj, blk_awq.mlp.up_proj], s_in)
    h_in2 = blk_awq.post_attention_layernorm(x).detach()
    h_mid = (torch.nn.functional.silu(blk_awq.mlp.gate_proj(h_in2)) * blk_awq.mlp.up_proj(h_in2)).detach()
    s_mid = _search_group_scale([blk_awq.mlp.down_proj], h_mid.abs().mean(0), h_mid, 3, 128, 20, dev)
    _fold_linear_to_linear(blk_awq.mlp.up_proj, blk_awq.mlp.down_proj, s_mid)
    for fc, act in [(blk_awq.mlp.gate_proj, h_in2), (blk_awq.mlp.up_proj, h_in2), (blk_awq.mlp.down_proj, h_mid / s_mid)]:
        mv = _auto_clip_linear(fc, act, 3, 128, 20, 0.5, 256, dev)
        fc.weight.data = pseudo_quantize_tensor_sym(fc.weight.data, 3, 128, max_val_override=mv)
    err_awq = float((y_true - blk_awq(x)).pow(2).mean().item())
    assert err_awq < err_rtn * 0.5, f"AWQ should dramatically beat RTN on salient channels: awq={err_awq} vs rtn={err_rtn}"
    print(f"[AWQ SELF-TEST PASS] fold_drift={drift:.2e}, W3_G128 MSE: RTN={err_rtn:.4e} -> AWQ={err_awq:.4e} ({err_rtn/err_awq:.2f}x better)")


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--pretrained-model", default="")
    ap.add_argument("--quantized-model-dir", default="")
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--a-bits", type=int, default=16)
    ap.add_argument("--a-asym", action="store_true", default=True)
    ap.add_argument("--a-clip-ratio", type=float, default=0.9)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--n-samples", type=int, default=512)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", default="wikitext2")
    ap.add_argument("--dataset-root", default=None)
    ap.add_argument("--tokens-cache", default=None)
    ap.add_argument("--n-grid", type=int, default=20)
    ap.add_argument("--scale-sample-tokens", type=int, default=2048)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert args.pretrained_model and args.quantized_model_dir
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    out_dir = Path(args.quantized_model_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    if dev.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)

    t_all = time.time()

    t0 = time.time()
    moe_patched = patch_fused_moe_loading(args.pretrained_model)
    model = AutoModelForCausalLM.from_pretrained(
        args.pretrained_model,
        config=AutoConfig.from_pretrained(args.pretrained_model, trust_remote_code=True),
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    prepare_fused_moe_after_load(model, moe_patched)
    pin_ngram_tables_(model)
    gc_cfg = getattr(model, "generation_config", None)
    if gc_cfg is not None and not getattr(gc_cfg, "do_sample", False):
        if getattr(gc_cfg, "temperature", None) not in (None, 1.0) or getattr(gc_cfg, "top_p", None) not in (None, 1.0):
            gc_cfg.do_sample = True
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model, trust_remote_code=True)
    model_load_s = round(time.time() - t0, 3)

    t0 = time.time()
    model_name = Path(args.pretrained_model).resolve().name
    raw = get_calibration_batches(
        tokenizer,
        nsamples=args.n_samples,
        seqlen=args.seq_len,
        seed=args.seed,
        model_name=model_name,
        dataset=args.dataset,
        dataset_root=args.dataset_root,
        tokens_cache=args.tokens_cache,
    )
    calib_batches = build_calibration_batches(raw, seqlen=args.seq_len, batch_size=args.batch_size, device="cpu")
    calib_load_s = round(time.time() - t0, 3)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_quant0 = time.time()
    analyzer = ModelAnalyzer(model)
    layers = analyzer.get_layers()
    n_samples_total = sum(int(b.shape[0]) for b in calib_batches)
    hidden_size = analyzer.stream_size
    dtype = next(model.parameters()).dtype

    inps = torch.zeros((n_samples_total, args.seq_len, hidden_size), dtype=dtype, device="cpu")
    recorder = ContextRecorder(n_samples_total)
    pos = [0]

    class _CatchDone(Exception):
        pass

    class _Catcher(nn.Module):
        def __init__(self, mod):
            super().__init__()
            self.mod = mod
            if hasattr(mod, "attention_type"):
                self.attention_type = mod.attention_type
        def forward(self, inp, **kwargs):
            bs = int(inp.shape[0])
            s0 = pos[0]
            inps[s0 : s0 + bs] = inp.detach().cpu()
            pos[0] = s0 + bs
            recorder.observe(
                (),
                {k: (v.detach().cpu() if torch.is_tensor(v) else (tuple(t.detach().cpu() if torch.is_tensor(t) else t for t in v) if isinstance(v, (tuple, list)) else v))
                 for k, v in kwargs.items() if k in ("attention_mask", "position_ids", "position_embeddings", "cache_position") or torch.is_tensor(v)},
                bs,
                (slice(0, bs), slice(s0, s0 + bs)),
            )
            raise _CatchDone

    use_cache = getattr(model.config, "use_cache", False)
    model.config.use_cache = False
    block0 = layers[0]
    placement = ModulePlacement([*analyzer.get_pre_block_modules(), block0])
    try:
        placement.move(dev)
        layers[0] = _Catcher(block0)
        for batch in calib_batches:
            try:
                model(batch.to(dev), use_cache=False)
            except _CatchDone:
                pass
    finally:
        layers[0] = block0
        placement.restore()
        gc.collect()
        torch.cuda.empty_cache()

    layer_kwargs = {k: v for k, v in recorder.context()[1].items() if k in ("attention_mask", "position_ids", "position_embeddings", "cache_position") or has_window_tensor(v)}
    ctx = BlockContext((), layer_kwargs)
    reason = hybrid_reason(analyzer)
    if reason is not None:
        layer_types = block_layer_types(analyzer)
        per_type, _, _ = capture_per_type_kwargs(model, analyzer, calib_batches[0], dev, layer_types)
        per_type = {t: (m.detach().cpu() if torch.is_tensor(m) else m) for t, m in per_type.items()}
        ctx = BlockContext((), layer_kwargs, per_type, layer_types)

    outs = torch.zeros_like(inps)
    t_calib_fwd = 0.0
    t_auto_scale = 0.0
    t_auto_clip = 0.0
    t_rtn = 0.0
    n_quantized_linears = 0
    n_scaled_groups = 0

    for li in range(len(layers)):
        tl0 = time.time()
        layer = layers[li].to(dev)
        named_linears = {
            n: m for n, m in layer.named_modules()
            if isinstance(m, nn.Linear) and not _skip_quant_linear(n, m, args.group_size)
        }
        act_sum: dict[str, torch.Tensor] = {}
        act_cnt: dict[str, int] = {}
        act_samples: dict[str, list[torch.Tensor]] = {n: [] for n in named_linears}
        tok_per_batch = max(1, args.scale_sample_tokens // max(1, (n_samples_total + args.batch_size - 1) // args.batch_size))

        hooks = []
        for name, mod in named_linears.items():
            def _make_hook(nm):
                def _hook(_m, inp, _out):
                    x = inp[0].detach()
                    flat = x.reshape(-1, x.shape[-1])
                    if flat.shape[0] == 0:
                        return
                    s = flat.abs().float().sum(dim=0)
                    if nm not in act_sum:
                        act_sum[nm] = s
                        act_cnt[nm] = flat.shape[0]
                    else:
                        act_sum[nm] += s
                        act_cnt[nm] += flat.shape[0]
                    if sum(t.shape[0] for t in act_samples[nm]) < args.scale_sample_tokens:
                        step = max(1, flat.shape[0] // tok_per_batch)
                        act_samples[nm].append(flat[::step][:tok_per_batch].to(dtype=torch.float16, device="cpu"))
                return _hook
            hooks.append(mod.register_forward_hook(_make_hook(name)))

        tf0 = time.time()
        with torch.no_grad():
            for s0 in range(0, n_samples_total, args.batch_size):
                s1 = min(n_samples_total, s0 + args.batch_size)
                _, bkw = ctx.resized(li, s1 - s0, list(range(s0, s1)))
                kw = {
                    k: (v.to(dev) if torch.is_tensor(v) else (type(v)(t.to(dev) if torch.is_tensor(t) else t for t in v) if isinstance(v, (tuple, list)) else v))
                    for k, v in bkw.items()
                }
                h = inps[s0:s1].to(dev)
                _ = block_hidden_states(layer(h, **kw), h.shape)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_calib_fwd += time.time() - tf0
        for hk in hooks:
            hk.remove()

        mod_to_name = {m: n for n, m in named_linears.items()}

        ts0 = time.time()
        scale_groups = _detect_scale_groups(layer)
        col_scales: dict[int, torch.Tensor] = {}
        for grp in scale_groups:
            inp_mod = grp["input_linear"]
            nm = mod_to_name.get(inp_mod)
            if nm is None or nm not in act_sum or not act_samples[nm]:
                continue
            x_mean = act_sum[nm] / max(act_cnt[nm], 1)
            x_samp = torch.cat(act_samples[nm], dim=0)[: args.scale_sample_tokens]
            scales = _search_group_scale(
                grp["quant_linears"], x_mean, x_samp, args.bits, args.group_size, args.n_grid, dev
            )
            if grp["kind"] == "norm_to_linears":
                _fold_rmsnorm_to_linears(grp["prev"], grp["fold_linears"], scales)
            else:
                _fold_linear_to_linear(grp["prev"], grp["next"], scales)
            for fc in grp["fold_linears"]:
                col_scales[id(fc)] = scales.detach().cpu()
            n_scaled_groups += 1
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_auto_scale += time.time() - ts0

        for name, mod in named_linears.items():
            max_val_override = None
            if not _skip_clip_linear(name) and act_samples.get(name):
                tc0 = time.time()
                x_samp = torch.cat(act_samples[name], dim=0)[:512].float()
                if id(mod) in col_scales:
                    x_samp = x_samp / col_scales[id(mod)].view(1, -1)
                max_val_override = _auto_clip_linear(mod, x_samp, args.bits, args.group_size, args.n_grid, 0.5, 256, dev)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t_auto_clip += time.time() - tc0
            tr0 = time.time()
            mod.weight.data = pseudo_quantize_tensor_sym(
                mod.weight.data, args.bits, args.group_size, max_val_override=max_val_override
            )
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t_rtn += time.time() - tr0
            n_quantized_linears += 1

        tf1 = time.time()
        with torch.no_grad():
            for s0 in range(0, n_samples_total, args.batch_size):
                s1 = min(n_samples_total, s0 + args.batch_size)
                _, bkw = ctx.resized(li, s1 - s0, list(range(s0, s1)))
                kw = {
                    k: (v.to(dev) if torch.is_tensor(v) else (type(v)(t.to(dev) if torch.is_tensor(t) else t for t in v) if isinstance(v, (tuple, list)) else v))
                    for k, v in bkw.items()
                }
                h = inps[s0:s1].to(dev)
                out = block_hidden_states(layer(h, **kw), h.shape)
                outs[s0:s1] = out.detach().cpu()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_calib_fwd += time.time() - tf1

        layers[li] = layer.cpu()
        inps, outs = outs, inps
        del act_sum, act_cnt, act_samples
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[AWQ] layer {li+1}/{len(layers)} done in {time.time()-tl0:.1f}s (linears={len(named_linears)}, groups={len(scale_groups)})", flush=True)

    model.config.use_cache = use_cache
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    quant_compute_s = round(time.time() - t_quant0, 3)

    t_exp0 = time.time()
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))

    cfg_yaml = {
        "pretrained_model": str(args.pretrained_model),
        "dataset_root": str(args.dataset_root) if args.dataset_root else None,
        "output_dir": str(out_dir),
        "seed": args.seed,
        "quant": {
            "algorithm": "awq_standalone",
            "bits": args.bits,
            "group_size": args.group_size,
            "w_asym": False,
            "a_bits": args.a_bits,
            "a_asym": bool(args.a_asym),
            "a_clip_ratio": float(args.a_clip_ratio),
            "rotation": {"enabled": False},
        },
        "calibration": {
            "dataset": args.dataset,
            "nsamples": args.n_samples,
            "seqlen": args.seq_len,
            "batch_size": args.batch_size,
        },
    }
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg_yaml, sort_keys=False), encoding="utf-8")

    from auto_quant.algorithms.transforms.rotation.record import write_settings
    qcfg = {
        "format": "auto_quant",
        "adapter": ADAPTER_VERSION,
        "algorithm": "awq_standalone",
        "bits": args.bits,
        "group_size": args.group_size,
        "sym": True,
        "a_bits": args.a_bits,
        "a_groupsize": -1,
        "a_asym": bool(args.a_asym),
        "a_clip_ratio": float(args.a_clip_ratio),
        "k_bits": 16,
        "k_groupsize": -1,
        "k_asym": False,
        "k_clip_ratio": 1.0,
        "rotation": {"enabled": False},
    }
    write_settings(out_dir, qcfg)
    export_s = round(time.time() - t_exp0, 3)

    total_e2e_s = round(time.time() - t_all, 3)
    peak_vram_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3) if dev.type == "cuda" else 0.0
    peak_ram_gb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2), 3)
    ckpt_gb = round(_dir_size_bytes(out_dir) / (1024**3), 3)

    timing = {
        "adapter": ADAPTER_VERSION,
        "method": "AWQ" if args.a_bits >= 16 else f"AWQ+RTN-A{args.a_bits}",
        "bits": args.bits,
        "a_bits": args.a_bits,
        "group_size": args.group_size,
        "sym": True,
        "n_grid": args.n_grid,
        "quantized_linears": n_quantized_linears,
        "scaled_groups": n_scaled_groups,
        "model_load_s": model_load_s,
        "calib_load_s": calib_load_s,
        "rotation_s": 0.0,
        "calib_forward_s": round(t_calib_fwd, 3),
        "phase1_s": round(t_auto_scale + t_auto_clip + t_rtn, 3),
        "awq_auto_scale_s": round(t_auto_scale, 3),
        "awq_auto_clip_s": round(t_auto_clip, 3),
        "awq_rtn_s": round(t_rtn, 3),
        "phase2_s": None,
        "quant_compute_s": quant_compute_s,
        "export_s": export_s,
        "total_end_to_end_s": total_e2e_s,
        "peak_gpu_vram_gb": peak_vram_gb,
        "peak_cpu_ram_gb": peak_ram_gb,
        "checkpoint_size_gb": ckpt_gb,
        "gpu_count": 1,
        "gpu_type": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "gpu_hours": round(total_e2e_s / 3600.0, 4),
        "quant_gpu_hours": round(quant_compute_s / 3600.0, 4),
    }
    (out_dir / "timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    print("[AWQ DONE]", json.dumps(timing, indent=2), flush=True)


if __name__ == "__main__":
    main()
