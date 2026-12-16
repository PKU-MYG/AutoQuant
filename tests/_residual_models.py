"""Toy decoders whose blocks add their branches to the residual stream directly.

``_dependency_models`` scales and shifts the attention output before the
residual addition on purpose (its blocks must *not* pass for direct residual
writers). The blocks here do what Llama / Qwen3 / Qwen3.5 blocks do:

    r = h + attention(norm1(h))
    y = r + mlp(norm2(r))

with the same branches, registration orders and adversarial keyword handling
as ``_dependency_models``. :class:`GatedMoE` is the AutoQuant sparse-MoE
replacement block in miniature: the shared expert runs first, the routed sum
comes from an ``experts_forward`` method, and the sigmoid-gated shared output
is added to it **in place**.
"""
from __future__ import annotations

import torch

import _dependency_models as dm


class NativeBlock(dm.Block):
    """``_dependency_models.Block`` with plain residual additions."""

    def forward(self, hidden_states, position_embeddings, attention_mask=None, **_unused):
        residual = hidden_states
        x = self.input_layernorm(hidden_states)
        if self.layer_type == "linear_attention":
            x = self.linear_attn(x, attention_mask=attention_mask)
        else:
            x = self.self_attn(x, attention_mask=attention_mask, position_embeddings=position_embeddings)
        hidden_states = residual + x
        residual = hidden_states
        x = self.mlp(self.post_attention_layernorm(hidden_states))
        return residual + x


class GatedMoE(dm.MoE):
    """Routed sum from ``experts_forward``; gated shared output added in place."""

    def experts_forward(self, flat, index, weights):
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            token, slot = (index == e).nonzero(as_tuple=True)
            if token.numel():
                out.index_add_(0, token, weights[token, slot].unsqueeze(-1) * expert(flat[token]))
        return out

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        shared = self.shared_expert(flat)  # first, although registered last
        weights, index = self.gate(flat)
        out = self.experts_forward(flat, index, weights)
        shared = torch.sigmoid(self.shared_expert_gate(flat)) * shared
        out += shared
        return out.reshape(x.shape)


def build_native_model(layer_types=("linear_attention", "full_attention"), *, mlp="dense", **kwargs):
    """``_dependency_models.build_model`` with native residual blocks (same weights for a seed)."""
    model = dm.build_model(layer_types, mlp=mlp, **kwargs)
    for block in model.model.layers:
        block.__class__ = NativeBlock
        if mlp == "moe":
            block.mlp.__class__ = GatedMoE
    return model


def expected_sites(model):
    """``{layer: {name: kind}}``: the projections that write the residual stream directly.

    Stated from the block definitions, not through the analyzer: the
    attention output of a :class:`NativeBlock` (``_dependency_models.Block``
    rescales it, so it is not one), a dense ``mlp.down_proj``, and the gated
    shared expert of a :class:`GatedMoE`.
    """
    sites: dict = {}
    for layer, block in enumerate(model.model.layers):
        found = sites.setdefault(layer, {})
        if isinstance(block, NativeBlock):
            found["linear_attn.out_proj" if block.layer_type == "linear_attention" else "self_attn.o_proj"] = "attention"
        if isinstance(block.mlp, GatedMoE):
            found["mlp.shared_expert.down_proj"] = "shared_expert"
        elif type(block.mlp) is dm.MLP:
            found["mlp.down_proj"] = "mlp"
    return sites


@torch.no_grad()
def residual_states(model, batches):
    """``h`` / ``r`` / ``y`` of every block in whole-model forwards, by independent hooks.

    ``{layer: {"h": [tokens, d], "r": .., "y": ..}}`` in float64, batches
    concatenated in order. For :class:`GatedMoE` blocks also ``"Z"`` (the
    routed sum before the in-place addition) and ``"g"`` (the sigmoid gate).
    """
    seen: dict = {}
    handles = []
    for index, block in enumerate(model.model.layers):
        store = seen.setdefault(index, {key: [] for key in ("h", "r", "y")})

        def flat(t):
            return t.detach().reshape(-1, t.shape[-1]).to(torch.float64).clone()

        handles.append(block.register_forward_pre_hook(lambda _m, args, store=store: store["h"].append(flat(args[0]))))
        handles.append(
            block.post_attention_layernorm.register_forward_pre_hook(
                lambda _m, args, store=store: store["r"].append(flat(args[0]))
            )
        )
        handles.append(block.register_forward_hook(lambda _m, _a, out, store=store: store["y"].append(flat(out))))
        if isinstance(block.mlp, GatedMoE):
            store["Z"], store["g"] = [], []
            inner = block.mlp.experts_forward

            def wrapped(*args, inner=inner, store=store, **kwargs):
                out = inner(*args, **kwargs)
                store["Z"].append(flat(out))
                return out

            block.mlp.experts_forward = wrapped
            handles.append(_Unwrap(block.mlp))
            handles.append(
                block.mlp.shared_expert_gate.register_forward_hook(
                    lambda _m, _a, out, store=store: store["g"].append(torch.sigmoid(flat(out)))
                )
            )
    try:
        for batch in batches:
            model(batch)
    finally:
        for handle in handles:
            handle.remove()
    return {index: {key: torch.cat(parts) for key, parts in store.items()} for index, store in seen.items()}


class _Unwrap:
    def __init__(self, mlp):
        self.mlp = mlp

    def remove(self):
        del self.mlp.experts_forward
