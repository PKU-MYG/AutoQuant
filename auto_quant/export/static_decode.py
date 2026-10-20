"""Greedy generation for Qwen3.5-MoE with a StaticCache and a CUDA-graph decode step.

Follows gpt-fast's ``decode_one_token`` + ``torch.compile(mode="reduce-overhead")`` recipe
without compiling: one decode step (embed -> 40 decoder layers -> norm -> lm_head ->
argmax) is captured once into a CUDA graph and replayed per generated token. All cache
updates in ``StaticCache`` are in-place device ops (``index_copy_`` / ``copy_`` /
``cumulative_length.add_``), so a replay advances the cache by exactly one position.
Prefill runs eagerly through the regular HF forward into the same static buffers.

With ``fused=True`` (W4A16 models) the decode step bypasses the HF decoder-layer forward
and runs the fused kernels from :mod:`auto_quant.kernels.qwen35_decode` on the same
modules and cache tensors; ``fused=False`` keeps the HF layer forward (reference path).
"""

from __future__ import annotations

import time

import torch

from auto_quant.kernels.qwen35_decode import (
    conv1d_update_silu,
    decode_attention,
    deltanet_decode,
    gated_rmsnorm,
    qk_norm_rope,
    rmsnorm,
)
from auto_quant.kernels.w4a16 import w4a16_linear


class StaticCacheDecoder:
    def __init__(
        self,
        model,
        batch_size: int,
        max_cache_len: int,
        cuda_graph: bool = True,
        fused: bool | None = None,
    ):
        from transformers import StaticCache

        from auto_quant.export.w4a16_runtime import FUSED_PROJ_ATTR

        self.model = model
        self.text = model.model
        self.config = self.text.config
        self.layer_types = list(self.config.layer_types)
        self.full_idx = self.layer_types.index("full_attention")
        self.device = model.lm_head.weight.device
        self.batch_size = batch_size
        self.max_cache_len = max_cache_len
        self.cache = StaticCache(config=self.config, max_cache_len=max_cache_len)
        self.kv_positions = torch.arange(max_cache_len, device=self.device)
        self.static_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=self.device)
        self.use_cuda_graph = cuda_graph
        mixers = [l.linear_attn if hasattr(l, "linear_attn") else l.self_attn for l in self.text.layers]
        fusable = all(getattr(m, FUSED_PROJ_ATTR, None) is not None for m in mixers)
        if fused and not fusable:
            raise ValueError("fused decode needs a W4A16 model with fused projections")
        self.fused = fusable if fused is None else fused
        self._proj_attr = FUSED_PROJ_ATTR
        self.graph: torch.cuda.CUDAGraph | None = None
        self.static_logits: torch.Tensor | None = None
        self.static_next: torch.Tensor | None = None

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Reset the cache, run the prompt, return last-position logits ``[B, V]``."""
        if input_ids.shape[0] != self.batch_size:
            raise ValueError(f"batch {input_ids.shape[0]} != decoder batch {self.batch_size}")
        self.cache.reset()
        out = self.text(input_ids=input_ids, past_key_values=self.cache, use_cache=True)
        return self.model.lm_head(out.last_hidden_state[:, -1])

    def _step(self, ids: torch.Tensor) -> torch.Tensor:
        return self._fused_step(ids) if self.fused else self._hf_step(ids)

    def _hf_step(self, ids: torch.Tensor) -> torch.Tensor:
        cache = self.cache
        pos = cache.layers[self.full_idx].cumulative_length.clone()
        hidden = self.text.embed_tokens(ids)
        position_ids = pos.view(1, 1).expand(ids.shape[0], 1)
        position_embeddings = self.text.rotary_emb(hidden, position_ids)
        mask = (self.kv_positions <= pos).view(1, 1, 1, -1).expand(ids.shape[0], 1, 1, -1)
        for i, layer in enumerate(self.text.layers):
            hidden = layer(
                hidden,
                position_embeddings=position_embeddings,
                attention_mask=mask if self.layer_types[i] == "full_attention" else None,
                position_ids=position_ids,
                past_key_values=cache,
            )
        hidden = self.text.norm(hidden)
        return self.model.lm_head(hidden[:, -1])

    def _linear_attn(self, mod, h: torch.Tensor, layer_cache) -> torch.Tensor:
        B = h.shape[0]
        qweight, scales, (n_qkv, n_z, n_b, _) = getattr(mod, self._proj_attr)
        proj = w4a16_linear(h, qweight, scales)
        mixed = proj[:, :n_qkv]
        z = proj[:, n_qkv : n_qkv + n_z].view(B, mod.num_v_heads, mod.head_v_dim)
        b = proj[:, n_qkv + n_z : n_qkv + n_z + n_b]
        a = proj[:, n_qkv + n_z + n_b :]
        qkv = conv1d_update_silu(mixed, layer_cache.conv_states, mod.conv1d.weight)
        core = deltanet_decode(qkv, a, b, mod.A_log, mod.dt_bias, layer_cache.recurrent_states, mod.num_k_heads)
        eps = getattr(mod.norm, "variance_epsilon", None) or mod.norm.eps  # HF or fla FusedRMSNormGated
        y = gated_rmsnorm(core, z, mod.norm.weight, eps)
        return mod.out_proj(y.view(B, -1))

    def _full_attn(self, mod, h, cos, sin, layer_cache, pos) -> torch.Tensor:
        B = h.shape[0]
        D = mod.head_dim
        qweight, scales, (n_q, n_k, _) = getattr(mod, self._proj_attr)
        proj = w4a16_linear(h, qweight, scales)
        qg = proj[:, :n_q].view(B, -1, 2 * D)
        k = proj[:, n_q : n_q + n_k].view(B, -1, D)
        v = proj[:, n_q + n_k :].view(B, -1, D)
        q = qk_norm_rope(qg[:, :, :D], mod.q_norm.weight, cos, sin, mod.q_norm.eps)
        qk_norm_rope(k, mod.k_norm.weight, cos, sin, mod.k_norm.eps, cache=layer_cache.keys, pos=pos)
        layer_cache.values.index_copy_(2, pos, v.unsqueeze(2))
        layer_cache.cumulative_length.add_(1)
        o = decode_attention(q, layer_cache.keys, layer_cache.values, pos, qg[:, :, D:], mod.scaling)
        return mod.o_proj(o.view(B, -1))

    def _fused_step(self, ids: torch.Tensor) -> torch.Tensor:
        text, cache = self.text, self.cache
        B = ids.shape[0]
        pos = cache.layers[self.full_idx].cumulative_length.clone()
        x = text.embed_tokens(ids)
        cos, sin = text.rotary_emb(x, pos.view(1, 1).expand(B, 1))
        cos, sin = cos.reshape(B, -1), sin.reshape(B, -1)
        x = x.view(B, -1)
        layers = text.layers
        h = rmsnorm(x, layers[0].input_layernorm.weight, layers[0].input_layernorm.eps)
        for i, layer in enumerate(layers):
            if self.layer_types[i] == "linear_attention":
                a = self._linear_attn(layer.linear_attn, h, cache.layers[i])
            else:
                a = self._full_attn(layer.self_attn, h, cos, sin, cache.layers[i], pos)
            norm = layer.post_attention_layernorm
            x, h = rmsnorm(a, norm.weight, norm.eps, residual=x)
            m = layer.mlp(h)
            norm = layers[i + 1].input_layernorm if i + 1 < len(layers) else text.norm
            x, h = rmsnorm(m, norm.weight, norm.eps, residual=x)
        return self.model.lm_head(h)

    @torch.no_grad()
    def capture(self, warmup_steps: int = 3) -> None:
        """Warm up (Triton autotune, lazy cache init) and capture one decode step."""
        dummy = torch.zeros(self.batch_size, 8, dtype=torch.long, device=self.device)
        self.prefill(dummy)
        stream = torch.cuda.Stream(self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(warmup_steps):
                self._step(self.static_ids)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        if not self.use_cuda_graph:
            return
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.static_logits = self._step(self.static_ids)
            self.static_next = self.static_logits.argmax(dim=-1, keepdim=True)
        self.graph = graph
        torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def step_logits(self, token: torch.Tensor) -> torch.Tensor:
        """Advance the cache by ``token [B, 1]`` and return the next-token logits ``[B, V]``.

        With a captured graph the result is the graph's static output buffer, overwritten by
        the next step.
        """
        self.static_ids.copy_(token)
        if self.graph is not None:
            self.graph.replay()
            return self.static_logits
        return self._step(self.static_ids)

    @torch.no_grad()
    def decode_one(self, token: torch.Tensor) -> torch.Tensor:
        self.static_ids.copy_(token)
        if self.graph is not None:
            self.graph.replay()
            return self.static_next
        return self._step(self.static_ids).argmax(dim=-1, keepdim=True)

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int) -> tuple[torch.Tensor, dict]:
        """Greedy-decode ``max_new_tokens``; returns ``(tokens [B, N], timing)``."""
        if input_ids.shape[1] + max_new_tokens > self.max_cache_len:
            raise ValueError("prompt + max_new_tokens exceeds max_cache_len")
        if self.use_cuda_graph and self.graph is None:
            self.capture()
        out = torch.empty(self.batch_size, max_new_tokens, dtype=torch.long, device=self.device)
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        nxt = self.prefill(input_ids).argmax(dim=-1, keepdim=True)
        out[:, :1] = nxt
        torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()
        for i in range(1, max_new_tokens):
            nxt = self.decode_one(nxt)
            out[:, i : i + 1] = nxt
        torch.cuda.synchronize(self.device)
        t2 = time.perf_counter()
        steps = max_new_tokens - 1
        return out, {
            "prefill_s": t1 - t0,
            "decode_s": t2 - t1,
            "decode_steps": steps,
            "decode_tok_s_per_seq": steps / (t2 - t1) if steps else 0.0,
        }
