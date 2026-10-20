"""Single-GPU W4A16 inference runtime for Qwen3.5-MoE checkpoints from ``int4_checkpoint``.

The HF ``Qwen3_5MoeForCausalLM`` skeleton is built on the meta device; every quantized
``nn.Linear`` becomes :class:`W4A16Linear` and every sparse-MoE block becomes
:class:`W4A16SparseMoeBlock` (router + shared-expert gate in one matmul, shared expert
folded in as expert ``E`` so routed + shared experts run in one fused int4 kernel pair).
Weights then stream from the packed safetensors straight onto the GPU; nothing is ever
dequantized to bf16.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from auto_quant.export.int4_checkpoint import FORMAT_NAME, METADATA_FILE
from auto_quant.kernels.qwen35_decode import moe_route
from auto_quant.kernels.w4a16 import fused_moe_w4a16, hadamard_transform, w4a16_linear

logger = logging.getLogger("auto_quant")

ATTN_IMPLEMENTATION = "autoquant_gqa_sdpa"


class W4A16Linear(nn.Module):
    """Bias-free linear with packed int4 weight and per-output-channel fp32 scale."""

    def __init__(self, in_features: int, out_features: int, has_zero: bool = False, input_hadamard: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.input_hadamard = input_hadamard
        meta = torch.device("meta")
        self.register_buffer("qweight", torch.empty(out_features, in_features // 2, dtype=torch.uint8, device=meta))
        self.register_buffer("scales", torch.empty(out_features, dtype=torch.float32, device=meta))
        self.register_buffer(
            "qzeros", torch.empty(out_features, dtype=torch.uint8, device=meta) if has_zero else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_hadamard:
            x = hadamard_transform(x)
        return w4a16_linear(x, self.qweight, self.scales, self.qzeros)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"asym={self.qzeros is not None}, input_hadamard={self.input_hadamard}"
        )


class W4A16SparseMoeBlock(nn.Module):
    """Drop-in for ``Qwen3_5MoeSparseMoeBlock`` with int4 routed + shared experts."""

    def __init__(self, config, hadamard_down: bool):
        super().__init__()
        E, H, I = config.num_experts, config.hidden_size, config.moe_intermediate_size
        if config.shared_expert_intermediate_size != I:
            raise NotImplementedError(
                "folding the shared expert needs shared_expert_intermediate_size == moe_intermediate_size"
            )
        self.num_experts = E
        self.top_k = config.num_experts_per_tok
        self.intermediate = I
        self.hadamard_down = hadamard_down
        meta = torch.device("meta")
        dt = getattr(config, "dtype", None) or torch.bfloat16
        # Row E is shared_expert_gate; expert id E is the shared expert.
        self.register_buffer("router_weight", torch.empty(E + 1, H, dtype=dt, device=meta))
        self.register_buffer("w13", torch.empty(E + 1, 2 * I, H // 2, dtype=torch.uint8, device=meta))
        self.register_buffer("w13_scales", torch.empty(E + 1, 2 * I, dtype=torch.float32, device=meta))
        self.register_buffer("w2", torch.empty(E + 1, H, I // 2, dtype=torch.uint8, device=meta))
        self.register_buffer("w2_scales", torch.empty(E + 1, H, dtype=torch.float32, device=meta))

    def materialize(self, device: torch.device) -> None:
        for name, buf in list(self._buffers.items()):
            if buf is not None and buf.is_meta:
                self._buffers[name] = torch.empty(buf.shape, dtype=buf.dtype, device=device)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shape = hidden_states.shape
        x = hidden_states.reshape(-1, shape[-1])
        logits = F.linear(x, self.router_weight)
        ids, weights = moe_route(logits, self.num_experts, self.top_k, has_shared=True)
        out = fused_moe_w4a16(
            x, self.w13, self.w13_scales, self.w2, self.w2_scales, ids, weights,
            hadamard_down=self.hadamard_down,
        )
        return out.view(shape)


def _gqa_sdpa_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    """SDPA that avoids ``repeat_kv`` for single-token decode with a mask.

    HF's sdpa path materializes the KV heads ``num_heads / num_kv_heads`` times whenever a
    mask is given; for a 1-token query we instead fold the query heads of each KV group into
    the query-length axis so the cache is read once.
    """
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if query.shape[2] == 1 and attention_mask is not None and query.shape[1] != key.shape[1]:
        B, Hq, _, D = query.shape
        Hkv = key.shape[1]
        q = query.reshape(B, Hkv, Hq // Hkv, D)
        mask = attention_mask[:, :, :, : key.shape[-2]]
        out = F.scaled_dot_product_attention(q, key, value, attn_mask=mask, scale=scaling)
        return out.reshape(B, Hq, 1, D).transpose(1, 2).contiguous(), None
    return sdpa_attention_forward(
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
    )


def register_attention() -> str:
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    AttentionInterface.register(ATTN_IMPLEMENTATION, _gqa_sdpa_attention)
    AttentionMaskInterface.register(ATTN_IMPLEMENTATION, sdpa_mask)
    return ATTN_IMPLEMENTATION


def _set_submodule(root: nn.Module, path: str, new: nn.Module) -> None:
    parent, _, attr = path.rpartition(".")
    setattr(root.get_submodule(parent) if parent else root, attr, new)


def _assign(model: nn.Module, name: str, tensor: torch.Tensor) -> None:
    mod_path, _, attr = name.rpartition(".")
    mod = model.get_submodule(mod_path)
    if attr in mod._parameters:
        mod._parameters[attr] = nn.Parameter(tensor, requires_grad=False)
    elif attr in mod._buffers:
        mod._buffers[attr] = tensor
    else:
        raise KeyError(f"{name}: no parameter/buffer {attr!r} on {type(mod).__name__}")


_MOE_KEY_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.(.+)$")


def _load_moe_tensor(block: W4A16SparseMoeBlock, rel: str, t: torch.Tensor) -> None:
    E, I = block.num_experts, block.intermediate
    if rel == "gate.weight":
        block.router_weight[:E].copy_(t)
    elif rel == "shared_expert_gate.weight":
        block.router_weight[E:].copy_(t)
    elif rel == "experts.gate_up_qweight":
        block.w13[:E].copy_(t)
    elif rel == "experts.gate_up_scales":
        block.w13_scales[:E].copy_(t)
    elif rel == "experts.down_qweight":
        block.w2[:E].copy_(t)
    elif rel == "experts.down_scales":
        block.w2_scales[:E].copy_(t)
    elif rel in ("shared_expert.gate_proj.qweight", "shared_expert.up_proj.qweight"):
        rows = slice(0, I) if ".gate_proj." in rel else slice(I, 2 * I)
        block.w13[E, rows].copy_(t)
    elif rel in ("shared_expert.gate_proj.scales", "shared_expert.up_proj.scales"):
        rows = slice(0, I) if ".gate_proj." in rel else slice(I, 2 * I)
        block.w13_scales[E, rows].copy_(t)
    elif rel == "shared_expert.down_proj.qweight":
        block.w2[E].copy_(t)
    elif rel == "shared_expert.down_proj.scales":
        block.w2_scales[E].copy_(t)
    else:
        raise KeyError(f"unsupported MoE tensor mlp.{rel} (fused int4 MoE needs symmetric int4 experts)")


_MOE_TENSORS_PER_LAYER = 12

FUSED_PROJ_ATTR = "_aq_fused_proj"
_FUSE_GROUPS = (
    ("linear_attn", ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")),
    ("self_attn", ("q_proj", "k_proj", "v_proj")),
)


@torch.no_grad()
def fuse_w4a16_projections(model: nn.Module) -> int:
    """Concatenate the int4 input projections of each token mixer into one weight.

    Decode then runs a single matvec per mixer; the original modules keep row views of the
    fused buffers (no extra memory), so the HF prefill path is unchanged. The fused
    ``(qweight, scales, out_sizes)`` triple is stored as a plain attribute so it is not
    counted twice in ``named_buffers``.
    """
    n = 0
    for layer in model.model.layers:
        for attr, names in _FUSE_GROUPS:
            mixer = getattr(layer, attr, None)
            if mixer is None or getattr(mixer, FUSED_PROJ_ATTR, None) is not None:
                continue
            mods = [getattr(mixer, name, None) for name in names]
            if not all(isinstance(m, W4A16Linear) and m.qzeros is None and not m.input_hadamard for m in mods):
                continue
            qweight = torch.cat([m.qweight for m in mods])
            scales = torch.cat([m.scales for m in mods])
            off = 0
            for m in mods:
                m._buffers["qweight"] = qweight[off : off + m.out_features]
                m._buffers["scales"] = scales[off : off + m.out_features]
                off += m.out_features
            object.__setattr__(mixer, FUSED_PROJ_ATTR, (qweight, scales, tuple(m.out_features for m in mods)))
            n += 1
    return n


@torch.no_grad()
def load_w4a16_model(
    ckpt_dir: str | Path,
    device: str | torch.device = "cuda",
    *,
    num_layers: int | None = None,
):
    """Load a W4A16 checkpoint as a ``Qwen3_5MoeForCausalLM`` on one GPU.

    ``num_layers`` truncates the decoder (debugging on GPUs without room for all layers).
    """
    from transformers import AutoConfig, GenerationConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeForCausalLM,
        Qwen3_5MoeSparseMoeBlock,
        Qwen3_5MoeTextRotaryEmbedding,
    )

    ckpt_dir = Path(ckpt_dir)
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    meta = json.loads((ckpt_dir / METADATA_FILE).read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT_NAME:
        raise ValueError(f"{ckpt_dir}: unsupported format {meta.get('format')!r}")
    weight_map: dict[str, str] = json.loads(
        (ckpt_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]

    text_cfg = AutoConfig.from_pretrained(ckpt_dir).get_text_config(decoder=True)
    if num_layers is not None:
        text_cfg.num_hidden_layers = num_layers
        text_cfg.layer_types = text_cfg.layer_types[:num_layers]
    text_cfg.dtype = torch.bfloat16
    text_cfg._attn_implementation = register_attention()
    hadamard = bool(meta.get("online_hadamard"))

    src_prefix = "model.language_model." if any(k.startswith("model.language_model.") for k in weight_map) else "model."

    def local_name(name: str) -> str | None:
        if name.startswith(src_prefix):
            name = "model." + name[len(src_prefix):]
        elif not name.startswith("lm_head."):
            return None
        m = re.match(r"^model\.layers\.(\d+)\.", name)
        if m is not None and int(m.group(1)) >= text_cfg.num_hidden_layers:
            return None
        return name

    names = {ln: k for k, ln in ((k, local_name(k)) for k in weight_map) if ln is not None}

    t0 = time.perf_counter()
    with torch.device("meta"):
        model = Qwen3_5MoeForCausalLM(text_cfg)
    moe_paths: list[str] = []
    for path, mod in list(model.named_modules()):
        if any(path.startswith(p + ".") for p in moe_paths):
            continue
        if isinstance(mod, Qwen3_5MoeSparseMoeBlock):
            block = W4A16SparseMoeBlock(text_cfg, hadamard_down=hadamard)
            block.materialize(device)
            _set_submodule(model, path, block)
            moe_paths.append(path)
        elif isinstance(mod, nn.Linear) and f"{path}.qweight" in names:
            if mod.bias is not None:
                raise NotImplementedError(f"{path}: biased int4 linears are not supported")
            _set_submodule(model, path, W4A16Linear(mod.in_features, mod.out_features, f"{path}.qzeros" in names))

    by_file: dict[str, list[str]] = {}
    for ln, k in names.items():
        by_file.setdefault(weight_map[k], []).append(ln)
    moe_loaded: dict[int, int] = {}
    for fname in sorted(by_file):
        with safe_open(str(ckpt_dir / fname), framework="pt", device=str(device)) as f:
            for ln in by_file[fname]:
                t = f.get_tensor(names[ln])
                m = _MOE_KEY_RE.match(ln)
                if m is not None:
                    _load_moe_tensor(model.model.layers[int(m.group(1))].mlp, m.group(2), t)
                    moe_loaded[int(m.group(1))] = moe_loaded.get(int(m.group(1)), 0) + 1
                else:
                    _assign(model, ln, t)

    incomplete = [i for i in range(text_cfg.num_hidden_layers) if moe_loaded.get(i, 0) != _MOE_TENSORS_PER_LAYER]
    if incomplete:
        raise KeyError(f"MoE tensors incomplete for layers {incomplete[:5]} (got {[moe_loaded.get(i) for i in incomplete[:5]]})")
    model.model.rotary_emb = Qwen3_5MoeTextRotaryEmbedding(text_cfg, device=device)
    leftover = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if leftover:
        raise KeyError(f"{len(leftover)} tensors missing from checkpoint, e.g. {leftover[:5]}")
    fuse_w4a16_projections(model)

    try:
        model.generation_config = GenerationConfig.from_pretrained(ckpt_dir)
    except OSError:
        pass
    model.eval()
    logger.info(
        "loaded W4A16 model (%d layers, online_hadamard=%s) on %s in %.1fs; %.2f GB allocated",
        text_cfg.num_hidden_layers, hadamard, device, time.perf_counter() - t0,
        torch.cuda.memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0,
    )
    return model
