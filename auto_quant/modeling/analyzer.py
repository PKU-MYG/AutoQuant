from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

# Leaf names that share the same input activation and can therefore share a
# Hessian inside one sequential group (GPTAQ copies H/dXXT across the group).
_ATTN_IN_PROJ = {
    "q_proj", "k_proj", "v_proj", "query", "key", "value", "qkv_proj", "att_proj",
    # Linear attention (GatedDeltaNet): all of them read the input of the module.
    "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "in_proj_ba",
}
_MLP_IN_PROJ = {"gate_proj", "up_proj", "w1", "w3", "ff_proj"}

# Attention-submodule attribute names (full attention or linear / SSM attention).
_ATTN_MODULE_ATTRS = ("self_attn", "linear_attn", "attn", "attention", "self_attention", "mixer")

# Leaf names of linears that *read* the residual stream inside the attention
# sub-block (rotate their input by R1, fuse the preceding norm into them).
# Covers dense q/k/v as well as GatedDeltaNet-style linear attention in-projections.
_ATTN_READER_LEAVES = {
    "q_proj", "k_proj", "v_proj", "query", "key", "value", "qkv_proj", "att_proj",
    "in_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "in_proj_ba",
}
# Leaf names of linears that *write* the residual stream (rotate their output by R1).
_ATTN_WRITER_LEAVES = {"o_proj", "out_proj", "dense", "wo", "proj_out"}

# Common attribute paths to the decoder block ``ModuleList`` across architectures.
# ``language_model`` variants cover multimodal ForConditionalGeneration wrappers
# (e.g. Qwen3.5-MoE) whose text decoder is nested under ``model.language_model``.
_COMMON_BLOCK_PATHS = (
    "model.layers",
    "model.language_model.layers",
    "language_model.model.layers",
    "language_model.layers",
    "model.decoder.layers",
    "transformer.h",
    "transformer.blocks",
    "model.transformer.blocks",
    "gpt_neox.layers",
    "model.transformer.h",
)

# Candidate paths (relative to the model root) for the pre/post-block modules that
# also live on the rotated residual stream.  Checked in order; first hit wins.
_EMBED_PATHS = ("model.embed_tokens", "model.language_model.embed_tokens",
                "language_model.model.embed_tokens", "language_model.embed_tokens")
_NORM_PATHS = ("model.norm", "model.language_model.norm",
               "language_model.model.norm", "language_model.norm")
_LM_HEAD_PATHS = ("lm_head", "model.lm_head", "language_model.lm_head")
# What a hyper-connection model has instead of a final norm: it mixes the copies of
# the residual stream into the input of the head.
#: Modules of a hyper-connection model that mix, weight or route: the projections that gate the
#: copies of the residual stream, those of the n-gram embedding and the sparse-attention index.
CONTROL_MODULES = frozenset(
    {"attn_hyper_connection", "mlp_hyper_connection", "hyper_connection_mixer", "ple", "index_qk_proj"}
)
#: Leaf names of MoE routers and gating linears (``mlp.gate``, ``mlp.shared_expert_gate``, ...).
GATE_LEAVES = frozenset({"gate", "router", "shared_expert_gate"})
_FINAL_MIXER_PATHS = ("model.hyper_connection_mixer", "model.language_model.hyper_connection_mixer",
                      "language_model.model.hyper_connection_mixer", "language_model.hyper_connection_mixer")


def is_control_linear(name: str) -> bool:
    """Whether the linear ``name`` routes, gates or mixes; such linears stay in full precision."""
    parts = name.split(".")
    return parts[-1] in GATE_LEAVES or not CONTROL_MODULES.isdisjoint(parts)


class ModelAnalyzer:
    """Locates decoder blocks and quantizable linears architecture-generically.

    The analyzer is architecture-generic: it auto-detects the decoder block list
    and groups in-projections (q/k/v, gate/up) that share an input so GPTAQ can
    reuse a single Hessian per group. MoE expert linears are grouped per expert.
    """

    def __init__(self, model: nn.Module, block_path: Optional[str] = None) -> None:
        self.model = model
        self.block_path = block_path or self._detect_block_path(model)
        if self.block_path is None:
            raise ValueError(
                "Could not locate the decoder block ModuleList. Pass block_path explicitly, "
                f"e.g. one of {_COMMON_BLOCK_PATHS}."
            )

    @staticmethod
    def _get_submodule(model: nn.Module, path: str) -> Optional[nn.Module]:
        cur = model
        for part in path.split("."):
            if not hasattr(cur, part):
                return None
            cur = getattr(cur, part)
        return cur

    @classmethod
    def _detect_block_path(cls, model: nn.Module) -> Optional[str]:
        for path in _COMMON_BLOCK_PATHS:
            mod = cls._get_submodule(model, path)
            if isinstance(mod, nn.ModuleList) and len(mod) > 0:
                return path
        # Fallback: first ModuleList whose children look like repeated blocks.
        best = None
        for name, mod in model.named_modules():
            if isinstance(mod, nn.ModuleList) and len(mod) > 1:
                if best is None or len(mod) > len(best[1]):
                    best = (name, mod)
        return best[0] if best is not None else None

    def get_layers(self) -> nn.ModuleList:
        return self._get_submodule(self.model, self.block_path)

    def get_block_parent(self) -> nn.Module:
        parent_path = self.block_path.rsplit(".", 1)[0]
        if parent_path == self.block_path:
            return self.model
        return self._get_submodule(self.model, parent_path)

    def get_pre_block_modules(self) -> list[nn.Module]:
        """Sibling modules of the block list (embeddings, rotary, pre-norm)."""
        parent = self.get_block_parent()
        leaf = self.block_path.rsplit(".", 1)[-1]
        pre = []
        for name, child in parent.named_children():
            if name == leaf:
                continue
            pre.append(child)
        return pre

    @staticmethod
    def find_block_linears(block: nn.Module) -> dict[str, nn.Linear]:
        from auto_quant.algorithms.quantization.act import ActQuantWrapper
        from auto_quant.algorithms.transforms.rotation.online_hadamard import (
            OnlineHadamardLinear,
        )

        wrappers = (ActQuantWrapper, OnlineHadamardLinear)
        out: dict[str, nn.Module] = {}
        for name, module in block.named_modules():
            if name.endswith(".module"):
                continue
            if isinstance(module, wrappers) or isinstance(module, nn.Linear):
                out[name] = module
        return out

    @staticmethod
    def find_fused_expert_params(block: nn.Module) -> dict[str, tuple]:
        """Detect fused MoE expert weights (3-D params, e.g. ``[num_experts, in, out]``).

        Newer ``transformers`` MoE models pack all experts into a single module
        with stacked weight tensors instead of per-expert ``nn.Linear``. Such
        weights cannot be quantized by the standard per-linear path and need an
        explicit unfuse/refuse adapter.
        """
        out: dict[str, tuple] = {}
        for name, param in block.named_parameters():
            if param.dim() == 3 and "expert" in name.lower():
                out[name] = tuple(param.shape)
        return out

    # ------------------------------------------------------------------
    # Structural accessors used by QuaRot-style rotation (Llama / Qwen dense).
    # ------------------------------------------------------------------

    @staticmethod
    def _maybe(module: nn.Module, path: str):
        cur = module
        for part in path.split("."):
            if not hasattr(cur, part):
                return None
            cur = getattr(cur, part)
        return cur

    @property
    def config(self):
        return getattr(self.model, "config", None)

    @property
    def text_config(self):
        """Config carrying the decoder dims.

        Multimodal wrappers (e.g. Qwen3.5-MoE ForConditionalGeneration) nest the
        text-tower dims under ``config.text_config``; fall back to the top config.
        """
        cfg = self.config
        return getattr(cfg, "text_config", None) or cfg

    @property
    def hidden_size(self) -> int:
        return self.text_config.hidden_size

    @property
    def stream_size(self) -> int:
        """Width of what the decoder blocks pass on: under hyper-connections ``hc_count`` copies of the hidden size."""
        return self.hidden_size * int(getattr(self.text_config, "hc_count", None) or 1)

    @property
    def num_attention_heads(self) -> int:
        return self.text_config.num_attention_heads

    @property
    def head_dim(self) -> int:
        return getattr(
            self.text_config,
            "head_dim",
            self.hidden_size // self.num_attention_heads,
        )

    @property
    def tie_word_embeddings(self) -> bool:
        # tie_word_embeddings usually stays on the *top* config for wrappers.
        cfg = self.config
        val = getattr(cfg, "tie_word_embeddings", None)
        if val is None:
            val = getattr(self.text_config, "tie_word_embeddings", False)
        return bool(val)

    @staticmethod
    def _first_maybe(model, paths):
        for path in paths:
            mod = ModelAnalyzer._maybe(model, path)
            if mod is not None:
                return mod
        return None

    def get_embed_layer(self):
        return self._first_maybe(self.model, _EMBED_PATHS)

    def get_lm_head(self):
        return self._first_maybe(self.model, _LM_HEAD_PATHS)

    def get_norm_before_head(self):
        return self._first_maybe(self.model, _NORM_PATHS)

    def get_final_module(self):
        """The module between the last block and the head: the final norm, or the mixer of a hyper-connection model."""
        return self._first_maybe(self.model, (*_NORM_PATHS, *_FINAL_MIXER_PATHS))

    def get_hyper_connections(self, block: nn.Module) -> Optional[tuple[nn.Module, nn.Module]]:
        """``(attention, mlp)`` hyper-connections of ``block``, or ``None`` for a plain residual stream.

        Each reads the wide stream and returns the sub-block's input, the stream
        itself and, per token, the weights the sub-block's output is added to
        the copies of the stream with (Qwen4).
        """
        pair = (self._maybe(block, "attn_hyper_connection"), self._maybe(block, "mlp_hyper_connection"))
        return pair if all(isinstance(module, nn.Module) for module in pair) else None

    @property
    def has_hyper_connections(self) -> bool:
        """Whether the decoder passes on several gated copies of the residual stream (Qwen4)."""
        layers = self.get_layers()
        return bool(len(layers)) and self.get_hyper_connections(layers[0]) is not None

    def get_input_linears(self, block: nn.Module) -> dict[str, dict[str, nn.Module]]:
        """The linears that read the input of a branch, by name: ``{"attention": ..., "mlp": ...}``.

        q / k / v or the input projections of a linear attention, and the input projections of the
        MLP, of every routed expert and of the shared expert. Routers, gates and the other control
        projections (:func:`is_control_linear`) read the same activation and are not listed.
        """
        attn, _ = self.get_attn_module(block)
        mlp = next((name for name in ("mlp", "block_sparse_moe") if self._maybe(block, name) is not None), None)
        out: dict[str, dict[str, nn.Module]] = {"attention": {}, "mlp": {}}
        for name, module in self.find_block_linears(block).items():
            top, _, rest = name.partition(".")
            leaf = name.rsplit(".", 1)[-1]
            if not rest or is_control_linear(name):
                continue
            if top == attn and leaf in _ATTN_READER_LEAVES:
                out["attention"][name] = module
            elif top == mlp and leaf not in self._DOWN_PROJ_NAMES:
                out["mlp"][name] = module
        return out

    def get_output_linears(self, block: nn.Module) -> dict[str, nn.Module]:
        """The output projection of the attention, by name (also behind activation or rotation wrappers)."""
        attn, _ = self.get_attn_module(block)
        return {
            name: module for name, module in self.find_block_linears(block).items()
            if name.startswith(f"{attn}.") and name.rsplit(".", 1)[-1] in _ATTN_WRITER_LEAVES
        }

    def get_layernorms(self, block: nn.Module) -> list:
        return [
            self._maybe(block, "input_layernorm"),
            self._maybe(block, "post_attention_layernorm"),
        ]

    # Attribute names of the MLP down-projection across architectures
    # (Llama/Qwen ``down_proj``; Mixtral-style experts use ``w2``).
    _DOWN_PROJ_NAMES = ("down_proj", "w2")

    def _mlp(self, block: nn.Module):
        """The MLP / MoE sub-block (``mlp`` or ``block_sparse_moe``)."""
        return self._maybe(block, "mlp") or self._maybe(block, "block_sparse_moe")

    def get_down_proj_owners(self, block: nn.Module) -> list[tuple[nn.Module, str, nn.Module]]:
        """Return ``(owner, attr_name, down_proj)`` for every down projection.

        Dense MLPs expose a single ``mlp.down_proj``.  MoE blocks expose one per
        routed expert (``mlp.experts.N.down_proj``) plus, when present, the
        always-on shared expert (``mlp.shared_expert.down_proj``).  Returning the
        owner + attribute name lets the online-Hadamard wrapper swap each module
        in place regardless of how deeply it is nested.
        """
        mlp = self._mlp(block)
        owners: list[tuple[nn.Module, str, nn.Module]] = []
        if mlp is None:
            return owners
        for _, mod in mlp.named_modules():
            for attr in self._DOWN_PROJ_NAMES:
                child = getattr(mod, attr, None)
                if (
                    child is not None
                    and isinstance(child, nn.Module)
                    and not isinstance(child, nn.ModuleList)
                ):
                    owners.append((mod, attr, child))
        return owners

    def get_down_projs(self, block: nn.Module) -> list[nn.Module]:
        return [down for _, _, down in self.get_down_proj_owners(block)]

    def _mlp_input_linears(self, block: nn.Module) -> list[nn.Linear]:
        """MLP-side linears that read the (post-attn-norm) residual stream.

        Dense: ``gate_proj`` + ``up_proj``.  MoE: the router (``mlp.gate``), every
        routed expert's ``gate_proj``/``up_proj``, and the shared expert's
        projections (+ ``shared_expert_gate``).  All of them read the same rotated
        residual, so QuaRot rotates every one by R1 and fuses the preceding
        RMSNorm scale into each -- otherwise routing/expert outputs diverge.
        """
        mlp = self._mlp(block)
        if mlp is None:
            return []
        downs = {id(d) for _, _, d in self.get_down_proj_owners(block)}
        out: list[nn.Linear] = []
        for _, mod in mlp.named_modules():
            if isinstance(mod, nn.Linear) and id(mod) not in downs:
                out.append(mod)
        return out

    def get_attn_module(self, block: nn.Module):
        """Return ``(attr_name, module)`` of the attention sub-block, or ``(None, None)``.

        Handles both classic ``self_attn`` and linear/SSM attention (e.g.
        ``linear_attn`` = Qwen3.5 GatedDeltaNet).
        """
        for attr in _ATTN_MODULE_ATTRS:
            mod = getattr(block, attr, None)
            if isinstance(mod, nn.Module):
                return attr, mod
        return None, None

    def get_attn_readers(self, block: nn.Module) -> list[nn.Linear]:
        """Attention linears that read the input-norm'd residual (rotate input by R1).

        Dense: q/k/v.  Linear attention (GatedDeltaNet): in_proj_qkv/z/b/a.  Matched
        by leaf name, with an ``in_features == hidden`` fallback so unknown in-proj
        names are still caught (never a residual writer -- those go through
        :meth:`get_attn_writers`).
        """
        _, attn = self.get_attn_module(block)
        if attn is None:
            return []
        hidden = self.hidden_size
        readers: list[nn.Linear] = []
        for name, mod in attn.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            leaf = name.rsplit(".", 1)[-1]
            if leaf in _ATTN_WRITER_LEAVES:
                continue
            if leaf in _ATTN_READER_LEAVES or mod.in_features == hidden:
                readers.append(mod)
        return readers

    def get_attn_writer_owners(self, block: nn.Module) -> list[tuple[nn.Module, str, nn.Module]]:
        """``(owner, attribute, projection)`` of the attention output projection(s), like :meth:`get_down_proj_owners`."""
        _, attn = self.get_attn_module(block)
        if attn is None:
            return []
        return [
            (owner, attr, child)
            for owner in attn.modules()
            for attr, child in owner.named_children()
            if attr in _ATTN_WRITER_LEAVES
        ]

    def get_attn_head_outputs(self, block: nn.Module) -> list[tuple[nn.Module, str, nn.Module, int]]:
        """``(owner, attribute, projection, heads)`` of the output projections that read several heads side by side.

        The heads of a GatedDeltaNet are those of its values. A mixer without heads has none of them.
        """
        name, attn = self.get_attn_module(block)
        heads = getattr(attn, "num_v_heads", None)
        if heads is None and name not in ("linear_attn", "mixer"):
            heads = getattr(self.text_config, "num_attention_heads", None)
        if heads is None or int(heads) < 2:
            return []
        return [(owner, attr, child, int(heads)) for owner, attr, child in self.get_attn_writer_owners(block)]

    def get_attn_writers(self, block: nn.Module) -> list[nn.Linear]:
        """Attention linears that write the residual (rotate output by R1).

        Dense: o_proj.  Linear attention: out_proj.  Matched by leaf name.
        """
        _, attn = self.get_attn_module(block)
        if attn is None:
            return []
        writers: list[nn.Linear] = []
        for name, mod in attn.named_modules():
            if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] in _ATTN_WRITER_LEAVES:
                writers.append(mod)
        return writers

    def get_router_params(self, block: nn.Module) -> list[nn.Parameter]:
        """Bare ``nn.Parameter`` MoE routers on the residual stream.

        Some MoE blocks (e.g. Qwen3.5 ``Qwen3_5MoeTopKRouter``) store the router as
        a raw ``weight`` Parameter of shape ``[num_experts, hidden]`` instead of an
        ``nn.Linear``.  Such routers read the residual and MUST be rotated by R1 /
        have the preceding norm fused in, otherwise expert selection changes under
        rotation.  ``nn.Linear`` routers are handled by :meth:`_mlp_input_linears`.
        """
        mlp = self._mlp(block)
        if mlp is None:
            return []
        hidden = self.hidden_size
        params: list[nn.Parameter] = []
        for _, mod in mlp.named_modules():
            if isinstance(mod, nn.Linear):
                continue
            cls = mod.__class__.__name__.lower()
            weight = getattr(mod, "weight", None)
            if (
                isinstance(weight, nn.Parameter)
                and weight.dim() == 2
                and weight.shape[1] == hidden
                and ("rout" in cls or "gate" in cls)
            ):
                params.append(weight)
        return params

    def get_input_module_groups(self, block: nn.Module) -> list[list[nn.Linear]]:
        return [self.get_attn_readers(block), self._mlp_input_linears(block)]

    def get_output_module_groups(self, block: nn.Module) -> list[list[nn.Linear]]:
        return [self.get_attn_writers(block), self.get_down_projs(block)]

    def get_down_proj(self, block: nn.Module):
        """Single down projection (dense) or the first one (MoE).

        Prefer :meth:`get_down_projs` for MoE-correct iteration; this single-value
        accessor is kept for dense callers / diagnostics.
        """
        downs = self.get_down_projs(block)
        return downs[0] if downs else None

    def get_v_proj(self, block: nn.Module):
        return self._maybe(block, "self_attn.v_proj")

    def get_o_proj(self, block: nn.Module):
        return self._maybe(block, "self_attn.o_proj")

    def is_gated_attention(self, block: nn.Module) -> bool:
        """True when ``q_proj`` fuses an output gate (out == 2 * heads * head_dim).

        Qwen3.5 full attention sets ``attn_output_gate``: every channel of the
        attention output is multiplied by its own token-dependent ``sigmoid(gate)``
        before ``o_proj``.  An offline R2 (V into ``o_proj``) would have to commute
        with all these diagonal matrices, which only permutations and per-channel
        scalings do, so a Hadamard R2 changes the function.
        """
        q = self._maybe(block, "self_attn.q_proj")
        if q is None:
            return False
        expected = self.num_attention_heads * self.head_dim
        return q.out_features == 2 * expected

    def rotates_values(self, block: nn.Module) -> bool:
        """Whether an R2 fits between ``v_proj`` and ``o_proj`` of ``block``: it has both, and no gate behind the values."""
        return (
            self.get_v_proj(block) is not None
            and self.get_o_proj(block) is not None
            and not self.is_gated_attention(block)
        )

    def is_moe(self, block: nn.Module) -> bool:
        """True when the block routes through more than one down projection."""
        return len(self.get_down_proj_owners(block)) > 1

    def supports_rotation(self) -> bool:
        block = self.get_layers()[0]
        lns = self.get_layernorms(block)
        return (
            self.get_embed_layer() is not None
            and self.get_lm_head() is not None
            and self.get_norm_before_head() is not None
            and all(ln is not None for ln in lns)
            and len(self.get_down_projs(block)) > 0
        )

    def get_sequential_groups(self, block: nn.Module) -> list[list[str]]:
        """Shared-input groups of ``block`` in dependency order.

        The groups of :meth:`get_registration_groups`, each behind the groups
        that feed it (input projections before the output projection of their
        branch; see :mod:`auto_quant.modeling.dependency`). Calibration solves
        them in this order, so a group's quantized-stream statistics are
        collected after everything upstream of it was written back.
        """
        from auto_quant.modeling.dependency import order_groups_by_dependency

        return order_groups_by_dependency(self.get_registration_groups(block))

    def get_registration_groups(self, block: nn.Module) -> list[list[str]]:
        """Group linears that share an input activation, in module registration order.

        Members of a group read the same activation (GPTAQ-safe grouping); the
        order of the groups is whatever ``named_modules`` yields and need not
        be the order the block's forward runs them in.
        """
        linears = self.find_block_linears(block)
        groups: dict[tuple, list[str]] = {}
        order: list[tuple] = []
        for name in linears:
            if "." in name:
                parent, leaf = name.rsplit(".", 1)
            else:
                parent, leaf = "", name
            if leaf in _ATTN_IN_PROJ:
                key = (parent, "attn_in")
            elif leaf in _MLP_IN_PROJ:
                key = (parent, "mlp_in")
            else:
                key = (name, "solo")
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(name)
        return [groups[k] for k in order]
