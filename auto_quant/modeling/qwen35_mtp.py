"""Qwen3.5 multi-token prediction (MTP) head on the official classes.

Current transformers ignores ``mtp.*`` checkpoint keys on the dense and MoE
``ForCausalLM`` classes (what ``AutoModelForCausalLM`` builds from a Qwen3.5
checkpoint) and on their ``ForConditionalGeneration`` counterparts, so the head
is lost on load and on ``save_pretrained``. This module registers the head on
all four classes (parameter names stay ``mtp.*``), keeps it consistent with the
QuaRot R1 rotation of the main model, and restores the source checkpoint layout
on export.

MTP computation (vLLM / SGLang ``qwen3_5_mtp.py``). For position ``t`` with
main-model output ``h_t`` and the next token ``x[t+1]``::

    a_t = pre_fc_norm_embedding(embed_tokens(x[t+1]))
    b_t = pre_fc_norm_hidden(h_t)
    y_t = layers[k](fc([a_t, b_t]), rope position t)   # own KV cache
    o_t = norm(y_t);  logits_t = lm_head(o_t)          # predicts x[t+2]

``h_t`` is the main model's output after its final norm, i.e. the lm_head
input (``last_hidden_state``, ``hidden_states[-1]``). Draft step ``k > 0``
feeds ``o_t`` back as ``h`` with the drafted token at position ``t + k``.
``embed_tokens`` and ``lm_head`` are shared with the main model.

Rotation. With ``N_w(x) = n(x) (1 + w)`` (unit RMS norm ``n``), QuaRot folds
the final-norm scale ``D_f = diag(1 + w_f)`` into the head and rotates the
residual stream by an orthogonal ``R``::

    E' = E R,   lm_head' = W D_f R,   h'_t = n(h_t) R      (final norm -> unit)

so the main logits ``h'_t lm_head'^T = n(h_t) D_f W^T`` are unchanged. The
MTP reads ``n(h_t) D_f`` inside ``pre_fc_norm_hidden`` and writes ``o_t``
for ``W``; neither is reachable from the rotated interfaces with a diagonal
norm, because ``D_f`` sits before a nonlinearity in the rotated basis. The MTP
therefore keeps its original basis and converts at its three interfaces:

* hidden input: ``n(h_t) D_f = (h'_t R^T) D_f`` (:meth:`Qwen3_5MTPRotationAdapter.to_mtp`);
* embedding: ``n(e R) = n(e) R``, so ``(1 + w_e)`` and ``R`` fold exactly into
  the embedding half of ``fc`` (``W_e <- W_e D_e R``, norm weight -> 0);
* output: ``o'_t = o_t D_f^{-1} R`` gives ``o'_t lm_head'^T = o_t W^T``
  (:meth:`Qwen3_5MTPRotationAdapter.to_head`).

``o'_t`` lives in the same space as ``h'_t``, so chained draft steps map back
to the original ``o_t`` exactly. Before quantization the adapted head
computes the original MTP logits up to floating-point rounding.
"""

from __future__ import annotations

import copy
import functools
import json
import logging
import math
import os
from pathlib import Path

import torch
import torch.nn as nn

from auto_quant.utils.checkpoint_files import WEIGHTS_FILE, WEIGHTS_INDEX, weight_map

logger = logging.getLogger("auto_quant")

_INSTALL_FLAG = "_autoquant_mtp_installed"

#: Config key (text config) of checkpoints whose MTP head carries the rotation adapter.
ROTATION_CONFIG_KEY = "autoquant_mtp_rotation"

# Composite Qwen3.5 checkpoints whose layout :func:`restore_qwen35_source_layout` restores.
_COMPOSITE_MODEL_TYPE = "qwen3_5"


def install_qwen35_mtp_support() -> None:
    """Register the MTP head on the dense and MoE Qwen3.5 ``ForCausalLM`` / ``ForConditionalGeneration`` classes."""
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as moe
    except Exception as exc:  # noqa: BLE001
        logger.debug("Qwen3.5 MTP support not installed: %s", exc)
        return
    for cls in (
        qwen.Qwen3_5ForCausalLM,
        qwen.Qwen3_5ForConditionalGeneration,
        moe.Qwen3_5MoeForCausalLM,
        moe.Qwen3_5MoeForConditionalGeneration,
    ):
        _install_on(cls)


def _mtp_layer_classes(text_config):
    """Decoder layer and RMSNorm of the MTP tower: those of the main model."""
    if int(getattr(text_config, "num_experts", 0) or 0) > 0:
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as moe

        return _moe_mtp_layer, moe.Qwen3_5MoeRMSNorm
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    return qwen.Qwen3_5DecoderLayer, qwen.Qwen3_5RMSNorm


def _moe_mtp_layer(config, layer_idx: int) -> nn.Module:
    """MoE decoder layer whose experts are separate MLPs (``mlp.experts.N.gate_proj``).

    The release stacks the experts of the main model but not those of the MTP tower.
    """
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as moe

    from auto_quant.modeling.fused_moe.qwen3_5_moe import LinearQwen3_5MoeSparseMoeBlock

    class _SparseMoeBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = int(config.num_experts)
            self.gate = moe.Qwen3_5MoeTopKRouter(config)
            self.experts = nn.ModuleList(
                [moe.Qwen3_5MoeMLP(config, config.moe_intermediate_size) for _ in range(self.num_experts)]
            )
            self.shared_expert = moe.Qwen3_5MoeMLP(config, config.shared_expert_intermediate_size)
            self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

        experts_forward = LinearQwen3_5MoeSparseMoeBlock.experts_forward
        forward = LinearQwen3_5MoeSparseMoeBlock.forward

    stacked = copy.copy(config)
    stacked.num_experts = 1  # placeholder block, replaced below
    stacked.num_experts_per_tok = 1
    layer = moe.Qwen3_5MoeDecoderLayer(stacked, layer_idx)
    layer.mlp = _SparseMoeBlock()
    return layer


def _install_on(cls) -> None:
    if cls.__dict__.get(_INSTALL_FLAG, False):
        return
    original_init = cls.__init__
    original_init_weights = cls._init_weights

    @functools.wraps(original_init)
    def _init(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        attach_qwen35_mtp(self)

    def _init_weights(self, module):
        if isinstance(module, Qwen3_5MTPRotationAdapter):
            # Only reached when a flagged checkpoint lacks the adapter tensors:
            # NaN makes the head refuse to run instead of using garbage.
            from transformers import initialization as init

            init.constant_(module.rotation, float("nan"))
            init.constant_(module.head_scale, float("nan"))
            return
        original_init_weights(self, module)

    cls.__init__ = _init
    cls._init_weights = _init_weights
    cls.mtp_forward = mtp_forward
    cls.mtp_logits = mtp_logits
    setattr(cls, _INSTALL_FLAG, True)


def _text_config(config):
    return getattr(config, "text_config", None) or config


def mtp_num_hidden_layers(config) -> int:
    """Read ``mtp_num_hidden_layers`` from the text tower or the top config."""
    for owner in (getattr(config, "text_config", None), config):
        if owner is None:
            continue
        value = getattr(owner, "mtp_num_hidden_layers", None)
        if value is None and isinstance(owner, dict):
            value = owner.get("mtp_num_hidden_layers")
        if value is not None:
            return int(value)
    return 0


def _has_rotation_flag(config) -> bool:
    for owner in (getattr(config, "text_config", None), config):
        if owner is not None and getattr(owner, ROTATION_CONFIG_KEY, False):
            return True
    return False


def attach_qwen35_mtp(model: nn.Module) -> bool:
    """Add ``model.mtp`` when the config declares MTP layers.

    The module is added after the official ``__init__`` so parameter names are
    ``mtp.*``, matching the released checkpoint. Weights stay full precision:
    quantization only walks the text decoder blocks. Checkpoints exported
    after rotation also carry ``mtp.rotation_adapter.*``.
    """
    if getattr(model, "mtp", None) is not None:
        return True
    config = getattr(model, "config", None)
    n_layers = mtp_num_hidden_layers(config)
    if n_layers <= 0:
        return False
    adapter = _has_rotation_flag(config)
    model.mtp = Qwen3_5MultiTokenPredictor(_text_config(config), n_layers, rotation_adapter=adapter)
    logger.info(
        "Attached Qwen3.5 MTP head (%d layer(s)%s) on %s; exported as mtp.* in full precision.",
        n_layers,
        ", rotation adapter" if adapter else "",
        type(model).__name__,
    )
    return True


class Qwen3_5MTPRotationAdapter(nn.Module):
    """Coordinate conversion between the lm_head input space and the MTP basis.

    ``rotation`` is the residual rotation ``R`` applied to the lm_head input;
    ``head_scale`` is the final-norm scale ``1 + w_f`` fused into the lm_head.
    See the module docstring for the equations.
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.rotation = nn.Parameter(torch.eye(hidden_size), requires_grad=False)
        self.head_scale = nn.Parameter(torch.ones(hidden_size), requires_grad=False)
        self._checked = False

    def check_loaded(self) -> None:
        """Raise once if the adapter tensors were never loaded (non-finite)."""
        if self._checked:
            return
        if not (torch.isfinite(self.rotation).all() and torch.isfinite(self.head_scale).all()):
            raise RuntimeError(
                "mtp.rotation_adapter holds non-finite values: the checkpoint is flagged "
                f"'{ROTATION_CONFIG_KEY}' but its adapter tensors were not loaded."
            )
        self._checked = True

    def _factors(self, x: torch.Tensor):
        dtype = torch.promote_types(x.dtype, torch.float32)
        rotation = self.rotation.to(device=x.device, dtype=dtype)
        scale = self.head_scale.to(device=x.device, dtype=dtype)
        return dtype, rotation, scale

    def to_mtp(self, x: torch.Tensor) -> torch.Tensor:
        """lm_head-space hidden ``h' = n(h) R`` -> ``n(h) D_f`` in the MTP basis."""
        dtype, rotation, scale = self._factors(x)
        return ((x.to(dtype) @ rotation.T) * scale).to(x.dtype)

    def to_head(self, x: torch.Tensor) -> torch.Tensor:
        """MTP output ``o`` -> ``o D_f^{-1} R``, read by the fused, rotated lm_head."""
        dtype, rotation, scale = self._factors(x)
        return ((x.to(dtype) / scale) @ rotation).to(x.dtype)


class Qwen3_5MultiTokenPredictor(nn.Module):
    """Official dense MTP tower: pre-norms, fusion linear, full-attention block, norm.

    Checkpoint keys (one layer)::

        mtp.fc.weight
        mtp.norm.weight
        mtp.pre_fc_norm_hidden.weight
        mtp.pre_fc_norm_embedding.weight
        mtp.layers.0.self_attn.{q,k,v,o}_proj.weight
        mtp.layers.0.self_attn.{q,k}_norm.weight
        mtp.layers.0.mlp.{gate,up,down}_proj.weight
        mtp.layers.0.{input,post_attention}_layernorm.weight

    plus ``mtp.rotation_adapter.{rotation,head_scale}`` after rotation. The MTP
    layers index their own KV cache from 0, separate from the main model's.
    """

    def __init__(self, text_config, num_layers: int, rotation_adapter: bool = False):
        super().__init__()
        DecoderLayer, RMSNorm = _mtp_layer_classes(text_config)
        hidden = int(text_config.hidden_size)
        self.num_layers = int(num_layers)
        self.fc = nn.Linear(hidden * 2, hidden, bias=False)
        self.norm = RMSNorm(hidden, eps=text_config.rms_norm_eps)
        self.pre_fc_norm_hidden = RMSNorm(hidden, eps=text_config.rms_norm_eps)
        self.pre_fc_norm_embedding = RMSNorm(hidden, eps=text_config.rms_norm_eps)

        # Full-attention layers 0..num_layers-1 of a dedicated MTP cache.
        layer_config = copy.deepcopy(text_config)
        layer_config.layer_types = ["full_attention"] * self.num_layers
        layer_config.num_hidden_layers = self.num_layers
        self.layer_config = layer_config
        self.layers = nn.ModuleList(
            [DecoderLayer(layer_config, idx) for idx in range(self.num_layers)]
        )
        self.rotation_adapter = Qwen3_5MTPRotationAdapter(hidden) if rotation_adapter else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        spec_step_idx: int = 0,
        past_key_values=None,
        rotary_emb: nn.Module | None = None,
    ) -> torch.Tensor:
        """Return the MTP output in the lm_head input space (see :func:`mtp_forward`)."""
        if inputs_embeds.shape[:2] != hidden_states.shape[:2]:
            raise ValueError(
                "MTP hidden states and token embeddings must share batch and sequence length, "
                f"got {tuple(hidden_states.shape)} and {tuple(inputs_embeds.shape)}."
            )
        if rotary_emb is None:
            raise ValueError("MTP forward needs the text tower rotary embedding.")
        cached_layers = len(getattr(past_key_values, "layers", ()) or ())
        if cached_layers > self.num_layers:
            raise ValueError(
                f"MTP forward got a cache with {cached_layers} layers; pass a cache dedicated "
                f"to the MTP head (e.g. DynamicCache()), not the main model's cache."
            )

        if self.rotation_adapter is not None:
            self.rotation_adapter.check_loaded()
            hidden_states = self.rotation_adapter.to_mtp(hidden_states)
        embeds = self.pre_fc_norm_embedding(inputs_embeds)
        hidden = self.pre_fc_norm_hidden(hidden_states)
        hidden = self.fc(torch.cat([embeds, hidden], dim=-1))

        batch, seq = hidden.shape[:2]
        if position_ids is None:
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(seq, device=hidden.device) + past_seen
            position_ids = position_ids.view(1, 1, -1).expand(4, batch, -1)
        elif position_ids.ndim == 1:
            position_ids = position_ids.view(1, 1, -1).expand(4, batch, -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            rope_position_ids = position_ids[1:]
        else:
            text_position_ids = None
            rope_position_ids = position_ids

        from transformers.masking_utils import create_causal_mask

        causal_mask = create_causal_mask(
            config=self.layer_config,
            inputs_embeds=hidden,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=text_position_ids,
        )
        position_embeddings = rotary_emb(hidden, rope_position_ids)
        layer = self.layers[int(spec_step_idx) % self.num_layers]
        hidden = layer(
            hidden,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask,
            position_ids=text_position_ids,
            past_key_values=past_key_values,
        )
        hidden = self.norm(hidden)
        if self.rotation_adapter is not None:
            hidden = self.rotation_adapter.to_head(hidden)
        return hidden


def _text_model(model: nn.Module) -> nn.Module:
    inner = model.model
    return getattr(inner, "language_model", None) or inner


def mtp_forward(
    self,
    hidden_states: torch.Tensor,
    input_ids: torch.LongTensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    spec_step_idx: int = 0,
    past_key_values=None,
) -> torch.Tensor:
    """MTP output hidden states, in the space ``lm_head`` reads.

    Alignment (vLLM / SGLang): ``hidden_states[:, i]`` is the main model's
    final-norm output at position ``p_i`` (``outputs.hidden_states[-1]``) or a
    previous MTP output; ``input_ids[:, i]`` is the token at ``p_i + 1``.
    ``position_ids`` are the positions ``p_i`` of the hidden states; by
    default ``past + arange(seq)`` with ``past`` the length of
    ``past_key_values``, a cache dedicated to the MTP head (``DynamicCache()``).
    The result at ``i`` predicts the token at ``p_i + 2`` and is the
    ``hidden_states`` input of the next draft step (``spec_step_idx + 1``,
    position ``p_i + 1``).
    """
    mtp = getattr(self, "mtp", None)
    if mtp is None:
        raise RuntimeError(
            f"This {type(self).__name__} has no MTP head. "
            "Set text_config.mtp_num_hidden_layers > 0 and keep the mtp.* weights."
        )
    language = _text_model(self)
    if inputs_embeds is None:
        if input_ids is None:
            raise ValueError("mtp_forward requires input_ids or inputs_embeds.")
        inputs_embeds = language.embed_tokens(input_ids)
    return mtp(
        hidden_states,
        inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        spec_step_idx=spec_step_idx,
        past_key_values=past_key_values,
        rotary_emb=language.rotary_emb,
    )


def mtp_logits(
    self,
    hidden_states: torch.Tensor,
    input_ids: torch.LongTensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    spec_step_idx: int = 0,
    past_key_values=None,
) -> torch.Tensor:
    """Draft logits of the MTP head (:func:`mtp_forward` followed by the shared ``lm_head``).

    Not used by the default single-token ``generate`` path; there is no
    speculative-decoding loop here.
    """
    draft = mtp_forward(
        self,
        hidden_states,
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        spec_step_idx=spec_step_idx,
        past_key_values=past_key_values,
    )
    return self.lm_head(draft.to(dtype=self.lm_head.weight.dtype))


@torch.no_grad()
def rotate_qwen35_mtp(
    model: nn.Module,
    *,
    head_rotation: torch.Tensor | None,
    head_scale: torch.Tensor | None,
    embed_rotation: torch.Tensor | None,
    device=None,
) -> bool:
    """Make the MTP head consistent with a rotated, final-norm-fused main model.

    ``head_rotation`` (``R``) and ``head_scale`` (``1 + w_f``) are what was
    applied to the lm_head input (``lm_head' = W diag(head_scale) R``);
    ``embed_rotation`` is the rotation applied to the embedding table. The
    embedding branch is folded into ``mtp.fc``; the hidden input and the
    output go through :class:`Qwen3_5MTPRotationAdapter`. Returns whether the
    head changed.
    """
    mtp = getattr(model, "mtp", None)
    if mtp is None:
        if mtp_num_hidden_layers(getattr(model, "config", None)) > 0 and head_rotation is not None:
            logger.warning(
                "%s declares MTP layers but holds no MTP head; exported mtp.* tensors keep "
                "the source basis and do not match the rotated model.",
                type(model).__name__,
            )
        return False
    if head_rotation is None and head_scale is None and embed_rotation is None:
        return False
    if mtp.rotation_adapter is not None:
        raise NotImplementedError("The MTP head is already rotation-adapted; rotating it twice is unsupported.")

    from auto_quant.algorithms.transforms.rotation.transform import (
        _reset_rms_norm_to_identity,
        rms_norm_scale,
    )

    fc = mtp.fc.weight
    hidden = fc.shape[0]
    dev = torch.device(device) if device is not None else fc.device
    if embed_rotation is not None:
        # n(e R) = n(e) R, so (1 + w_e) and R fold into the embedding columns.
        w_emb = fc.data[:, :hidden].to(device=dev, dtype=torch.float64)
        w_emb = w_emb * rms_norm_scale(mtp.pre_fc_norm_embedding).to(dev)
        w_emb = w_emb @ embed_rotation.to(device=dev, dtype=torch.float64)
        fc.data = torch.cat([w_emb.to(device=fc.device, dtype=fc.dtype), fc.data[:, hidden:]], dim=1)
        _reset_rms_norm_to_identity(mtp.pre_fc_norm_embedding)

    rotation = (
        torch.eye(hidden, dtype=torch.float64)
        if head_rotation is None
        else head_rotation.to(device="cpu", dtype=torch.float64)
    )
    scale = (
        torch.ones(hidden, dtype=torch.float64)
        if head_scale is None
        else head_scale.to(device="cpu", dtype=torch.float64)
    )
    if not torch.isfinite(scale).all() or bool((scale == 0).any()):
        raise ValueError(
            "The fused final-norm scale (1 + w) has zero or non-finite channels; the MTP "
            "output cannot be expressed through the rotated lm_head."
        )
    spread = float(scale.abs().min() / scale.abs().max())
    if spread < 1e-3:
        logger.warning("Final-norm scale spans %.1e; MTP output conversion may lose precision.", spread)
    adapter = Qwen3_5MTPRotationAdapter(hidden).to(device=fc.device, dtype=fc.dtype)
    adapter.rotation.data = rotation.to(device=fc.device, dtype=fc.dtype)
    adapter.head_scale.data = scale.to(device=fc.device, dtype=fc.dtype)
    mtp.rotation_adapter = adapter
    logger.info("Adapted the Qwen3.5 MTP head to the rotated main model (embedding fold + rotation adapter).")
    return True


def mtp_rotation_adapted(model: nn.Module) -> bool:
    mtp = getattr(model, "mtp", None)
    return mtp is not None and mtp.rotation_adapter is not None


def sync_mtp_rotation_config(model: nn.Module) -> None:
    """Record in the config whether ``mtp.rotation_adapter`` exists (read on reload)."""
    config = getattr(model, "config", None)
    if config is None or getattr(model, "mtp", None) is None:
        return
    target = _text_config(config)
    if mtp_rotation_adapted(model):
        setattr(target, ROTATION_CONFIG_KEY, True)
    elif hasattr(target, ROTATION_CONFIG_KEY):
        delattr(target, ROTATION_CONFIG_KEY)


def set_rotation_flag_in_config_dict(config: dict) -> dict:
    """Set :data:`ROTATION_CONFIG_KEY` in a ``config.json`` payload (text config if nested)."""
    target = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    target[ROTATION_CONFIG_KEY] = True
    return config


def _local_source_dir(model: nn.Module, output_dir: Path) -> Path | None:
    source = getattr(getattr(model, "config", None), "_name_or_path", None)
    if not source:
        return None
    source_dir = Path(str(source))
    if not source_dir.is_dir():
        return None
    try:
        if source_dir.resolve() == output_dir.resolve():
            return None
    except OSError:
        return None
    return source_dir


def note_export(model: nn.Module, output_dir: str | Path) -> None:
    """An export in the place of its source: what the model does not hold is there in the basis of the model from now on."""
    source = getattr(getattr(model, "config", None), "_name_or_path", None)
    if source and Path(str(source)).resolve() == Path(output_dir).resolve():
        model._source_basis = getattr(model, "_residual_rotation", None)


def preserve_source_mtp_weights(model: nn.Module, output_dir: str | Path) -> int:
    """Copy ``mtp.*`` tensors that ``save_pretrained`` did not write.

    Qwen3.5, dense and MoE, saves them itself once the MTP module is attached,
    and a model that holds the head never falls back to the source tensors,
    which would not match a rotation-adapted head. For a model without the
    head they are copied verbatim, so that the exported checkpoint still
    matches the official weight map.
    """
    output_dir = Path(output_dir)
    source_dir = _local_source_dir(model, output_dir)
    if source_dir is None:
        return 0
    missing = _missing_source_keys(source_dir, output_dir, lambda key: key.startswith("mtp."))
    if not missing:
        return 0
    if getattr(model, "mtp", None) is not None:
        raise RuntimeError(
            f"The exported checkpoint lacks {len(missing)} mtp.* tensor(s) of the attached MTP head "
            f"(e.g. {missing[0]}); refusing to fill them from the source checkpoint."
        )
    return _copy_source_tensors(source_dir, output_dir, missing, "mtp.safetensors")


def restore_qwen35_source_layout(model: nn.Module, output_dir: str | Path) -> bool:
    """Give a ``Qwen3_5ForCausalLM`` export the composite source config and towers.

    ``AutoModelForCausalLM`` builds the text-only class from a composite
    Qwen3.5 checkpoint, so ``save_pretrained`` writes a ``qwen3_5_text``
    config. This restores the source ``config.json`` (architecture, vision
    config, token ids) with the exported text config nested under
    ``text_config``, and copies the tensors the text model never held
    (``model.visual.*``), the ones writing into a rotated residual stream in
    its basis, matching the disk-layerwise assembly.
    """
    output_dir = Path(output_dir)
    source_dir = _local_source_dir(model, output_dir)
    if source_dir is None:
        return False
    try:
        source_config = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
        saved_config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if source_config.get("model_type") != _COMPOSITE_MODEL_TYPE or not isinstance(
        source_config.get("text_config"), dict
    ):
        return False
    if saved_config.get("model_type") == _COMPOSITE_MODEL_TYPE:
        return False  # the composite class saved its own config

    merged = dict(source_config)
    text = {k: v for k, v in saved_config.items() if k not in ("architectures", "transformers_version")}
    merged["text_config"] = text
    for key in ("tie_word_embeddings", "dtype", "transformers_version"):
        if key in saved_config:
            merged[key] = saved_config[key]
    (output_dir / "config.json").write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    towers = _missing_source_keys(source_dir, output_dir, lambda key: key.startswith("model.visual."))
    if towers:
        rotation = getattr(model, "_residual_rotation", None)
        if rotation is getattr(model, "_source_basis", None):  # by an export that took the place of the source
            rotation = None
        _copy_source_tensors(source_dir, output_dir, towers, "visual.safetensors", residual_rotation=rotation)
    logger.info(
        "Restored the composite Qwen3.5 config (%s) and %d vision tensor(s) in %s.",
        merged.get("architectures"),
        len(towers),
        output_dir,
    )
    return True


def _missing_source_keys(source_dir: Path, output_dir: Path, select) -> list[str]:
    saved = weight_map(output_dir)
    return [key for key in weight_map(source_dir) if select(key) and key not in saved]


def _copy_source_tensors(
    source_dir: Path, output_dir: Path, keys: list[str], shard_name: str, residual_rotation: torch.Tensor | None = None
) -> int:
    source_map = weight_map(source_dir)
    tensors: dict[str, torch.Tensor] = {}
    by_shard: dict[str, list[str]] = {}
    for key in keys:
        by_shard.setdefault(source_map[key], []).append(key)
    from safetensors import safe_open

    for shard, shard_keys in by_shard.items():
        with safe_open(str(source_dir / shard), framework="pt", device="cpu") as handle:
            for key in shard_keys:
                tensors[key] = handle.get_tensor(key)
    if residual_rotation is not None:
        from auto_quant.algorithms.transforms.rotation.transform import rotated_vision_writers

        tensors.update(rotated_vision_writers(tensors, tensors.__getitem__, residual_rotation))

    from safetensors.torch import save_file

    save_file(tensors, str(output_dir / shard_name))
    _add_keys_to_index(output_dir, {key: shard_name for key in tensors}, tensors)
    logger.info("Copied %d source tensor(s) into %s.", len(tensors), output_dir / shard_name)
    return len(tensors)


#: Name a lone ``model.safetensors`` takes once extra shards are indexed.
_INDEXED_SINGLE_SHARD = "model-00001-of-00001.safetensors"


def _add_keys_to_index(output_dir: Path, new_map: dict[str, str], tensors: dict[str, torch.Tensor]) -> None:
    """Add ``new_map`` to the shard index, creating it for a single-file checkpoint.

    transformers loads a lone ``model.safetensors`` in preference to the
    index, so that file is renamed to an indexed shard first.
    """
    index_file = output_dir / WEIGHTS_INDEX
    single = output_dir / WEIGHTS_FILE
    if index_file.is_file():
        payload = json.loads(index_file.read_text(encoding="utf-8"))
    else:
        payload = {"metadata": {"total_size": _file_nbytes(single)}, "weight_map": {}}
    files = payload.setdefault("weight_map", {})
    metadata = payload.setdefault("metadata", {})
    if single.is_file():
        keys = _safetensors_keys(single)
        os.replace(single, output_dir / _INDEXED_SINGLE_SHARD)
        files.update(dict.fromkeys(keys, _INDEXED_SINGLE_SHARD))
    files.update(new_map)
    added = sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
    metadata["total_size"] = int(metadata.get("total_size", 0)) + int(added)
    index_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _safetensors_keys(path: Path) -> list[str]:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return list(handle.keys())


_DTYPE_BYTES = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2, "I16": 2, "U16": 2}


def _file_nbytes(path: Path) -> int:
    """Tensor bytes in a safetensors file, read from its header."""
    if not path.is_file():
        return 0
    with open(path, "rb") as handle:
        header = json.loads(handle.read(int.from_bytes(handle.read(8), "little")))
    total = 0
    for key, info in header.items():
        if key == "__metadata__":
            continue
        total += math.prod(info["shape"]) * _DTYPE_BYTES.get(info["dtype"], 1)
    return total
