"""Gated Linear Attention (GLA) language model in plain PyTorch.

Loads checkpoints written by flash-linear-attention (``fla``), e.g.
``fla-hub/gla-340M-15B``, without ``fla`` or Triton. Parameter names, the
gate parameterization, the per-head output normalization and the MLP follow
``fla.layers.gla.GatedLinearAttention`` / ``fla.models.gla``:

* ``q = q_proj(x)``, ``k = k_proj(x)``, ``v = v_proj(x)`` (no bias, no feature
  map, no short convolution: the affine Q/K case);
* forget gate ``log alpha = logsigmoid(gk_proj(x)) / gate_logit_normalizer``
  (``gk_proj`` is a low-rank ``Linear -> Linear(bias)``), optionally clamped;
* readout ``S_t = diag(alpha_t) S_(t-1) + k_t v_t^T``, ``o_t = scale * S_t^T q_t``
  with ``scale = head_k_dim ** -0.5`` and ``S_0 = 0`` per sequence
  (:func:`~auto_quant.kernels.gla_readout.gla_chunk_readout`);
* per-head RMSNorm of ``o`` times ``swish(g_proj(x))`` (``g_norm_swish_gate``),
  then ``o_proj``.

Unsupported options (short convolution, Q/K feature maps, value gates, hybrid
softmax-attention layers, recurrent caching) raise instead of silently
changing the computation. Importing this module registers ``model_type="gla"``
with the ``transformers`` auto classes unless another implementation (``fla``)
already did.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from auto_quant.kernels.gla_readout import gla_chunk_readout


class GLAConfig(PretrainedConfig):
    model_type = "gla"
    keys_to_ignore_at_inference = ["past_key_values"]
    attribute_map = {"num_attention_heads": "num_heads"}

    def __init__(
        self,
        attn_mode: str = "chunk",
        hidden_size: int = 2048,
        expand_k: float = 0.5,
        expand_v: float = 1.0,
        hidden_ratio: Optional[int] = 4,
        intermediate_size: Optional[int] = None,
        num_hidden_layers: int = 24,
        num_heads: int = 4,
        num_kv_heads: Optional[int] = None,
        feature_map: Optional[str] = None,
        use_short_conv: bool = False,
        conv_size: int = 4,
        use_output_gate: bool = True,
        clamp_min: Optional[float] = None,
        hidden_act: str = "swish",
        max_position_embeddings: int = 2048,
        elementwise_affine: Optional[bool] = True,
        norm_eps: float = 1e-6,
        use_gk: bool = True,
        use_gv: bool = False,
        attn: Optional[dict] = None,
        use_cache: bool = True,
        pad_token_id: Optional[int] = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        initializer_range: float = 0.02,
        fuse_norm: bool = True,
        fuse_swiglu: bool = True,
        fuse_cross_entropy: bool = True,
        vocab_size: int = 32000,
        gate_logit_normalizer: float = 16.0,
        gate_low_rank_dim: int = 16,
        **kwargs,
    ):
        self.attn_mode = attn_mode
        self.hidden_size = hidden_size
        self.expand_k = expand_k
        self.expand_v = expand_v
        self.hidden_ratio = hidden_ratio
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.feature_map = feature_map
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.use_output_gate = use_output_gate
        self.clamp_min = clamp_min
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.elementwise_affine = elementwise_affine
        self.norm_eps = norm_eps
        self.use_gk = use_gk
        self.use_gv = use_gv
        self.attn = attn
        self.use_cache = use_cache
        self.initializer_range = initializer_range
        self.fuse_norm = fuse_norm
        self.fuse_swiglu = fuse_swiglu
        self.fuse_cross_entropy = fuse_cross_entropy
        self.vocab_size = vocab_size
        self.gate_logit_normalizer = gate_logit_normalizer
        self.gate_low_rank_dim = gate_low_rank_dim
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


def _check_supported(config: GLAConfig) -> None:
    unsupported = []
    if config.use_short_conv:
        unsupported.append("use_short_conv=True")
    if config.feature_map is not None:
        unsupported.append(f"feature_map={config.feature_map!r}")
    if config.use_gv:
        unsupported.append("use_gv=True")
    if not config.use_gk:
        unsupported.append("use_gk=False")
    if config.attn is not None:
        unsupported.append("hybrid softmax-attention layers (attn)")
    if config.hidden_act not in ("swish", "silu"):
        unsupported.append(f"hidden_act={config.hidden_act!r}")
    if unsupported:
        raise NotImplementedError("auto_quant.modeling.gla does not implement " + ", ".join(unsupported))


class GLARMSNorm(nn.Module):
    """``x / sqrt(mean(x^2) + eps) * weight``, computed in float32 (fla ``RMSNorm``)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size)) if elementwise_affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.weight is not None:
            y = y * self.weight.float()
        return y.to(dtype)


class GLARMSNormSwishGate(GLARMSNorm):
    """``RMSNorm(o) * swish(g)`` (fla ``FusedRMSNormSwishGate``)."""

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        y = super().forward(x).float()
        return (y * F.silu(g.float())).to(x.dtype)


class GatedLinearAttention(nn.Module):
    """fla's ``GatedLinearAttention`` (chunk mode), affine Q/K only."""

    def __init__(self, config: GLAConfig, layer_idx: Optional[int] = None):
        super().__init__()
        _check_supported(config)
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads or config.num_heads
        if self.num_heads % self.num_kv_heads:
            raise ValueError("num_heads must be a multiple of num_kv_heads")
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.key_dim = int(config.hidden_size * config.expand_k)
        self.value_dim = int(config.hidden_size * config.expand_v)
        if self.key_dim % self.num_heads or self.value_dim % self.num_heads:
            raise ValueError("key / value dims must be divisible by num_heads")
        self.head_k_dim = self.key_dim // self.num_heads
        self.head_v_dim = self.value_dim // self.num_heads
        self.key_dim_per_group = self.key_dim // self.num_kv_groups
        self.value_dim_per_group = self.value_dim // self.num_kv_groups
        self.scale = self.head_k_dim ** -0.5
        self.gate_logit_normalizer = float(config.gate_logit_normalizer)
        self.clamp_min = config.clamp_min
        self.use_output_gate = config.use_output_gate

        self.q_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.key_dim_per_group, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.value_dim_per_group, bias=False)
        if self.use_output_gate:
            self.g_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.gk_proj = nn.Sequential(
            nn.Linear(self.hidden_size, config.gate_low_rank_dim, bias=False),
            nn.Linear(config.gate_low_rank_dim, self.key_dim_per_group, bias=True),
        )
        self.o_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        affine = bool(config.elementwise_affine) if config.elementwise_affine is not None else True
        self.fuse_norm_and_gate = config.fuse_norm and self.use_output_gate
        if self.fuse_norm_and_gate:
            self.g_norm_swish_gate = GLARMSNormSwishGate(self.head_v_dim, config.norm_eps, affine)
        else:
            self.g_norm = GLARMSNorm(self.head_v_dim, config.norm_eps, affine)

    def streams(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                dtype: Optional[torch.dtype] = None):
        """``(q, k, v, log_alpha)`` as the readout uses them, ``[B, T, heads, dim]`` (k/v/gate per KV head).

        ``dtype`` computes the projections in that precision from the (unwrapped) weights.
        """
        B, T, _ = hidden_states.shape
        if dtype is None:
            lin = lambda module, x: module(x)  # noqa: E731
        else:
            hidden_states = hidden_states.to(dtype)

            def lin(module, x):
                inner = getattr(module, "module", module)
                bias = None if inner.bias is None else inner.bias.to(dtype)
                return F.linear(x, inner.weight.to(dtype), bias)

        q = lin(self.q_proj, hidden_states).view(B, T, self.num_heads, self.head_k_dim)
        k = lin(self.k_proj, hidden_states).view(B, T, self.num_kv_heads, self.head_k_dim)
        v = lin(self.v_proj, hidden_states)
        if attention_mask is not None:
            # fla: left-padding positions write nothing into the state.
            v = v * attention_mask[:, -T:, None].to(v.dtype)
        v = v.view(B, T, self.num_kv_heads, self.head_v_dim)
        gk = lin(self.gk_proj[1], lin(self.gk_proj[0], hidden_states))
        glog = F.logsigmoid(gk.float()) / self.gate_logit_normalizer
        if self.clamp_min is not None:
            glog = torch.clamp_min(glog, self.clamp_min)
        return q, k, v, glog.view(B, T, self.num_kv_heads, self.head_k_dim)

    def readout(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Pre-normalization head readout ``o`` (float32), ``[B, T, heads, head_v_dim]``."""
        q, k, v, glog = self.streams(hidden_states, attention_mask)
        rep = self.num_kv_groups
        if rep > 1:
            k, v, glog = (t.repeat_interleave(rep, dim=2) for t in (k, v, glog))
        return gla_chunk_readout(q, k, v, glog, self.scale)

    @property
    def output_norm_eps(self) -> float:
        """``eps`` of the per-head output RMSNorm."""
        return float((self.g_norm_swish_gate if self.fuse_norm_and_gate else self.g_norm).eps)

    @property
    def output_norm_weight(self) -> Optional[torch.Tensor]:
        """Affine weight ``[head_v_dim]`` of the per-head output RMSNorm (``None`` without one)."""
        return (self.g_norm_swish_gate if self.fuse_norm_and_gate else self.g_norm).weight

    def output_norm(self, o: torch.Tensor) -> torch.Tensor:
        """The per-head output RMSNorm (with its affine weight) of the readout ``o``, without the output gate."""
        return GLARMSNorm.forward(self.g_norm_swish_gate if self.fuse_norm_and_gate else self.g_norm, o)

    def finish(self, o: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        """Per-head output normalization, output gate and ``o_proj`` applied to the readout ``o``."""
        B, T = hidden_states.shape[:2]
        o = o.to(hidden_states.dtype)
        if self.use_output_gate:
            g = self.g_proj(hidden_states).view(B, T, self.num_heads, self.head_v_dim)
            if self.fuse_norm_and_gate:
                o = self.g_norm_swish_gate(o, g)
            else:
                o = (self.g_norm(o).float() * F.silu(g.float())).to(o.dtype)
        else:
            o = self.g_norm(o)
        return self.o_proj(o.reshape(B, T, self.value_dim))

    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                past_key_values=None, use_cache: bool = False, output_attentions: bool = False, **kwargs):
        if use_cache and past_key_values is not None:
            raise NotImplementedError("auto_quant.modeling.gla does not implement recurrent caching")
        return self.finish(self.readout(hidden_states, attention_mask), hidden_states), None, None


class GLAMLP(nn.Module):
    def __init__(self, config: GLAConfig):
        super().__init__()
        intermediate = config.intermediate_size
        if intermediate is None:
            ratio = config.hidden_ratio or 4
            intermediate = int(config.hidden_size * ratio * 2 / 3)
            intermediate = 256 * ((intermediate + 256 - 1) // 256)
        self.gate_proj = nn.Linear(config.hidden_size, intermediate, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GLABlock(nn.Module):
    def __init__(self, config: GLAConfig, layer_idx: int):
        super().__init__()
        self.attn_norm = GLARMSNorm(config.hidden_size, config.norm_eps)
        self.attn = GatedLinearAttention(config, layer_idx)
        self.mlp_norm = GLARMSNorm(config.hidden_size, config.norm_eps)
        self.mlp = GLAMLP(config)

    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, **kwargs):
        residual = hidden_states
        hidden_states = self.attn(self.attn_norm(hidden_states), attention_mask=attention_mask)[0]
        residual = residual + hidden_states
        return residual + self.mlp(self.mlp_norm(residual))


class GLAPreTrainedModel(PreTrainedModel):
    config_class = GLAConfig
    config: GLAConfig
    base_model_prefix = "model"
    _no_split_modules = ["GLABlock"]

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, GLARMSNorm) and module.weight is not None:
            nn.init.ones_(module.weight)


class GLAModel(GLAPreTrainedModel):
    def __init__(self, config: GLAConfig):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList([GLABlock(config, i) for i in range(config.num_hidden_layers)])
        self.norm = GLARMSNorm(config.hidden_size, config.norm_eps)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings

    def set_input_embeddings(self, value):
        self.embeddings = value

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, **kwargs):
        hidden_states = self.embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask=attention_mask)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden_states))


class GLAForCausalLM(GLAPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embeddings.weight"}

    def __init__(self, config: GLAConfig):
        super().__init__(config)
        self.model = GLAModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embeddings

    def set_input_embeddings(self, value):
        self.model.embeddings = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, labels=None, **kwargs):
        hidden = self.model(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds)
        logits = self.lm_head(hidden.last_hidden_state)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                   labels[:, 1:].reshape(-1), ignore_index=-100)
        return CausalLMOutputWithPast(loss=loss, logits=logits)


def is_gla_attention(module: nn.Module) -> bool:
    """True for a GLA layer exposing the readout interface (this module's or a compatible one)."""
    return all(hasattr(module, attr) for attr in ("streams", "readout", "finish", "head_k_dim", "head_v_dim",
                                                   "num_heads", "num_kv_heads", "scale"))


def register_gla() -> bool:
    """Register ``model_type="gla"`` with the auto classes; ``False`` if another implementation owns it."""
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        AutoConfig.register(GLAConfig.model_type, GLAConfig)
    except ValueError:
        return False
    AutoModelForCausalLM.register(GLAConfig, GLAForCausalLM)
    return True


register_gla()
