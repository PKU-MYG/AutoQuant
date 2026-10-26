"""Keep Qwen3.5 multi-token prediction on the official generation class.

``Qwen3_5ForConditionalGeneration`` in current transformers ignores ``mtp.*``
checkpoint keys, so ``save_pretrained`` drops the MTP head and the quantized
model can no longer draft the extra token. This module registers that head on
the official class (parameter names stay ``mtp.*``) and copies any MTP tensors
the in-memory module does not own.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

import torch
import torch.nn as nn

logger = logging.getLogger("auto_quant")

_INSTALL_FLAG = "_autoquant_mtp_installed"


def install_qwen35_mtp_support() -> None:
    """Register the MTP head on ``Qwen3_5ForConditionalGeneration``."""
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5ForConditionalGeneration,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("Qwen3.5 MTP support not installed: %s", exc)
        return
    if getattr(Qwen3_5ForConditionalGeneration, _INSTALL_FLAG, False):
        return

    original_init = Qwen3_5ForConditionalGeneration.__init__

    def _init(self, config):
        original_init(self, config)
        attach_qwen35_mtp(self)

    Qwen3_5ForConditionalGeneration.__init__ = _init
    Qwen3_5ForConditionalGeneration.mtp_logits = mtp_logits
    setattr(Qwen3_5ForConditionalGeneration, _INSTALL_FLAG, True)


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


def attach_qwen35_mtp(model: nn.Module) -> bool:
    """Add ``model.mtp`` when the config declares MTP layers.

    The module is added after the official ``__init__`` so parameter names are
    ``mtp.*``, matching the released checkpoint. Weights stay full precision:
    quantization only walks the text decoder blocks.
    """
    if getattr(model, "mtp", None) is not None:
        return True
    n_layers = mtp_num_hidden_layers(getattr(model, "config", None))
    if n_layers <= 0:
        return False
    text = getattr(model.config, "text_config", None) or model.config
    model.mtp = Qwen3_5MultiTokenPredictor(text, n_layers)
    logger.info(
        "Attached Qwen3.5 MTP head (%d layer(s)) on %s; exported as mtp.* in full precision.",
        n_layers,
        type(model).__name__,
    )
    return True


class Qwen3_5MultiTokenPredictor(nn.Module):
    """Official dense MTP tower: pre-norm, fusion linear, full-attention block, norm.

    Checkpoint keys (one layer)::

        mtp.fc.weight
        mtp.norm.weight
        mtp.pre_fc_norm_hidden.weight
        mtp.pre_fc_norm_embedding.weight
        mtp.layers.0.self_attn.{q,k,v,o}_proj.weight
        mtp.layers.0.self_attn.{q,k}_norm.weight
        mtp.layers.0.mlp.{gate,up,down}_proj.weight
        mtp.layers.0.{input,post_attention}_layernorm.weight
    """

    def __init__(self, text_config, num_layers: int):
        super().__init__()
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5DecoderLayer,
            Qwen3_5RMSNorm,
        )

        hidden = int(text_config.hidden_size)
        self.num_layers = int(num_layers)
        self.fc = nn.Linear(hidden * 2, hidden, bias=False)
        self.norm = Qwen3_5RMSNorm(hidden, eps=text_config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(hidden, eps=text_config.rms_norm_eps)
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(hidden, eps=text_config.rms_norm_eps)

        layer_config = copy.deepcopy(text_config)
        types = list(getattr(text_config, "layer_types", None) or [])
        start = int(text_config.num_hidden_layers)
        if len(types) < start + self.num_layers:
            types.extend(["full_attention"] * (start + self.num_layers - len(types)))
        for idx in range(self.num_layers):
            types[start + idx] = "full_attention"
        layer_config.layer_types = types
        self.layers = nn.ModuleList(
            [Qwen3_5DecoderLayer(layer_config, start + idx) for idx in range(self.num_layers)]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        spec_step_idx: int = 0,
        past_key_values=None,
        rotary_emb: nn.Module | None = None,
        text_config=None,
    ) -> torch.Tensor:
        if inputs_embeds.shape[:2] != hidden_states.shape[:2]:
            raise ValueError(
                "MTP hidden states and token embeddings must share batch and sequence length, "
                f"got {tuple(hidden_states.shape)} and {tuple(inputs_embeds.shape)}."
            )
        if rotary_emb is None or text_config is None:
            raise ValueError("MTP forward needs the text tower rotary embedding and text config.")

        embeds = self.pre_fc_norm_embedding(inputs_embeds)
        hidden = self.pre_fc_norm_hidden(hidden_states)
        hidden = self.fc(torch.cat([embeds, hidden], dim=-1))

        if position_ids is None:
            position_ids = torch.arange(hidden.shape[1], device=hidden.device)
            position_ids = position_ids.view(1, 1, -1).expand(4, hidden.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            rope_position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids if position_ids.ndim == 2 else None
            rope_position_ids = position_ids

        from transformers.masking_utils import create_causal_mask

        causal_mask = create_causal_mask(
            config=text_config,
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
        return self.norm(hidden)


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
    """Logits of the next drafted token from the official MTP head.

    ``hidden_states`` are the main decoder outputs. ``input_ids`` (or
    ``inputs_embeds``) are the tokens concatenated with those states, the same
    pairing vLLM uses for ``mtp.fc``. The returned logits predict the following
    token and are not used by the default single-token ``generate`` path.
    """
    mtp = getattr(self, "mtp", None)
    if mtp is None:
        raise RuntimeError(
            "This Qwen3_5ForConditionalGeneration has no MTP head. "
            "Set text_config.mtp_num_hidden_layers > 0 and keep the mtp.* weights."
        )
    language = self.model.language_model
    if inputs_embeds is None:
        if input_ids is None:
            raise ValueError("mtp_logits requires input_ids or inputs_embeds.")
        inputs_embeds = language.embed_tokens(input_ids)
    draft = mtp(
        hidden_states,
        inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        spec_step_idx=spec_step_idx,
        past_key_values=past_key_values,
        rotary_emb=language.rotary_emb,
        text_config=language.config,
    )
    return self.lm_head(draft.to(dtype=self.lm_head.weight.dtype))


def preserve_source_mtp_weights(model: nn.Module, output_dir: str | Path) -> int:
    """Copy ``mtp.*`` tensors that ``save_pretrained`` did not write.

    Dense Qwen3.5 already saves them once the MTP module is attached. MoE
    checkpoints keep per-expert MTP tensors that this class does not rebuild;
    those are copied verbatim so the exported checkpoint still matches the
    official weight map.
    """
    output_dir = Path(output_dir)
    source = getattr(getattr(model, "config", None), "_name_or_path", None)
    if not source:
        return 0
    source_dir = Path(str(source))
    if not source_dir.is_dir():
        return 0
    try:
        if source_dir.resolve() == output_dir.resolve():
            return 0
    except OSError:
        return 0

    source_map = _read_weight_map(source_dir)
    missing = [key for key in source_map if key.startswith("mtp.") and key not in _read_weight_map(output_dir)]
    if not missing:
        return 0

    tensors: dict[str, torch.Tensor] = {}
    by_shard: dict[str, list[str]] = {}
    for key in missing:
        by_shard.setdefault(source_map[key], []).append(key)
    from safetensors import safe_open

    for shard, keys in by_shard.items():
        with safe_open(str(source_dir / shard), framework="pt", device="cpu") as handle:
            for key in keys:
                tensors[key] = handle.get_tensor(key)

    shard_name = "mtp.safetensors"
    from safetensors.torch import save_file

    save_file(tensors, str(output_dir / shard_name))
    _add_keys_to_index(output_dir, {key: shard_name for key in tensors}, tensors)
    logger.info("Copied %d source MTP tensor(s) into %s.", len(tensors), output_dir / shard_name)
    return len(tensors)


def _read_weight_map(model_dir: Path) -> dict[str, str]:
    index_file = model_dir / "model.safetensors.index.json"
    if index_file.is_file():
        return json.loads(index_file.read_text(encoding="utf-8")).get("weight_map", {})
    single = model_dir / "model.safetensors"
    if not single.is_file():
        return {}
    from safetensors import safe_open

    with safe_open(str(single), framework="pt", device="cpu") as handle:
        return {key: single.name for key in handle.keys()}


def _add_keys_to_index(output_dir: Path, new_map: dict[str, str], tensors: dict[str, torch.Tensor]) -> None:
    index_file = output_dir / "model.safetensors.index.json"
    if index_file.is_file():
        payload = json.loads(index_file.read_text(encoding="utf-8"))
        weight_map = payload.setdefault("weight_map", {})
        metadata = payload.setdefault("metadata", {})
    else:
        weight_map = _read_weight_map(output_dir)
        metadata = {"total_size": _file_nbytes(output_dir / "model.safetensors")}
        payload = {"metadata": metadata, "weight_map": weight_map}
    weight_map.update(new_map)
    added = sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
    metadata["total_size"] = int(metadata.get("total_size", 0)) + int(added)
    index_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _file_nbytes(path: Path) -> int:
    if not path.is_file():
        return 0
    from safetensors import safe_open

    total = 0
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            tensor = handle.get_tensor(key)
            total += tensor.numel() * tensor.element_size()
    return total
