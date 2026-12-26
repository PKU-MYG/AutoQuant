"""What the inputs of a checkpoint's linears and its K cache need at inference, for engines other than transformers.

The plan is not derived from the settings a second time. :func:`serving_plan` lets the HF loader restore its wrappers
(:func:`eval.model_loader.restore_inference_wrappers`) on a copy of the model without weights, and writes down what they do.
Whatever the evaluation applies is in the plan, and nothing else is.

Names are those of the decoder layers, ``layers.3.mlp.down_proj``, as engines put other prefixes in front of them. The
experts of a layer share one entry, ``layers.3.mlp.experts.*.down_proj``, since engines compute them together.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping

from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.serving.rows import Quantizer, Spec

PLAN_SCHEMA = "autoquant-serving-plan-v1"
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
_EXPERT = re.compile(r"(\.experts)\.\d+\.")


def layer_name(name: str) -> str | None:
    """``layers.<n>.<rest>`` of a module in a decoder layer, ``None`` for any other (an image tower, a draft head)."""
    found = _LAYER.search(name)
    if found is None or {"mtp", "visual", "vision_model", "vision_tower"} & set(name[: found.start()].split(".")):
        return None
    return f"layers.{found[1]}.{found[2]}"


@dataclasses.dataclass(frozen=True)
class KeyCache:
    """The quantizer of the keys of one attention, and whether queries and keys are rotated before it (R3)."""

    features: int
    head: int
    hadamard: bool
    quantizer: Quantizer

    def queries(self, heads: int) -> Spec:
        return Spec(heads * self.head, self.head if self.hadamard else 0)

    def keys(self, heads: int) -> Spec:
        quantizer = self.quantizer
        if quantizer.groupsize >= self.features:  # one range per token, also where ranks hold copies of a head
            quantizer = dataclasses.replace(quantizer, groupsize=-1)
        return Spec(heads * self.head, self.head if self.hadamard else 0, quantizer=quantizer)


def _spec(cls, data: Mapping[str, Any]):
    data = dict(data)
    if data.get("quantizer") is not None:
        data["quantizer"] = Quantizer(**data["quantizer"])
    return cls(**data)


@dataclasses.dataclass(frozen=True)
class Plan:
    """``linears``: what happens to the input of each. ``keys``: by the name of the attention."""

    linears: dict[str, Spec]
    keys: dict[str, KeyCache]
    source: dict = dataclasses.field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.linears or self.keys)

    def to_json(self) -> dict:
        def grouped(entries: dict) -> list[dict]:
            groups: dict = {}
            for name, value in entries.items():
                groups.setdefault(value, []).append(name)
            return [{**dataclasses.asdict(value), "names": names} for value, names in groups.items()]

        return {"schema": PLAN_SCHEMA, "linears": grouped(self.linears), "keys": grouped(self.keys), "source": dict(self.source)}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Plan":
        if data.get("schema") != PLAN_SCHEMA:
            raise ValueError(f"unknown serving plan schema {data.get('schema')!r}")

        def entries(kind, groups) -> dict:
            return {
                name: _spec(kind, {key: value for key, value in group.items() if key != "names"})
                for group in groups for name in group["names"]
            }

        return cls(entries(Spec, data["linears"]), entries(KeyCache, data["keys"]), dict(data.get("source") or {}))

    @functools.cached_property
    def digest(self) -> str:
        """Of what the plan does, whatever it was read from and in which order."""
        content = {
            kind: {name: dataclasses.asdict(value) for name, value in getattr(self, kind).items()} for kind in ("linears", "keys")
        }
        return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:16]

    @functools.cached_property
    def layers(self) -> set[int]:
        return {int(name.split(".")[1]) for name in (*self.linears, *self.keys)}

    def summary(self) -> dict:
        """For reports: the transforms and quantizers with the number of places each acts on."""
        data = self.to_json()
        for kind in ("linears", "keys"):
            data[kind] = [{**group, "names": len(group["names"])} for group in data[kind]]
        return {**data, "digest": self.digest}


def _meta_model(path: Path):
    """The model of the checkpoint as :func:`eval.model_loader.load_eval_model` builds it, without weights."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    from auto_quant.modeling.qwen35_mtp import install_qwen35_mtp_support

    install_qwen35_mtp_support()
    config = AutoConfig.from_pretrained(str(path), trust_remote_code=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    return model.eval()


def _quantizer(quantizer) -> Quantizer | None:
    if quantizer is None or quantizer.bits >= 16:
        return None
    return Quantizer(int(quantizer.bits), int(quantizer.groupsize), bool(quantizer.sym), float(quantizer.clip_ratio))


def _linear_spec(name: str, module) -> Spec | None:
    """What the wrappers ``module`` of one linear do to its input."""
    from auto_quant.algorithms.quantization.act import ActQuantWrapper, unwrap_weight_module
    from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear

    features, size, block = int(unwrap_weight_module(module).in_features), 0, 1
    inner = module
    if isinstance(inner, OnlineHadamardLinear):
        transform, inner = inner.transform, inner.module
        if transform.scale is not None or transform.shift is not None:
            raise AutoQuantConfigurationError(f"{name}: a transform with scales or shifts is not supported outside transformers.")
        size, block = features, 1 if transform.heads is None else features // int(transform.heads)
    quantizer = None
    if isinstance(inner, ActQuantWrapper):
        if inner.out_quantizer.bits < 16:
            raise AutoQuantConfigurationError(f"{name}: a quantized output is not supported outside transformers.")
        quantizer, inner = _quantizer(inner.quantizer), inner.module
    if inner is not unwrap_weight_module(module):
        raise AutoQuantConfigurationError(f"{name}: {type(inner).__name__} is not supported outside transformers.")
    return Spec(features, size, block, quantizer) if size or quantizer is not None else None


def serving_plan(path: str | Path, ckpt_cfg=None) -> Plan:
    """The plan of the checkpoint in the directory ``path``, an empty one if its weights are all it needs.

    ``ckpt_cfg``: the settings to restore, if they are not those recorded with the checkpoint. SpinQuant and the rotations
    of ``rotation.scheme=local`` are refused: their transforms are not in the plan's vocabulary.
    """
    from auto_quant.algorithms.quantization.act import ActQuantWrapper
    from auto_quant.algorithms.transforms.rotation.local import LocalRotation
    from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear
    from auto_quant.algorithms.transforms.rotation.record import checkpoint_rotation, needs_online_transforms
    from eval.checkpoint import load_eval_checkpoint_config
    from eval.model_loader import effective_act_quant_config, restore_inference_wrappers

    path = Path(path)
    if not (path / "config.json").is_file():
        raise AutoQuantConfigurationError(f"{path} is no local checkpoint directory. Download the checkpoint and give its directory.")
    ckpt_cfg = ckpt_cfg or load_eval_checkpoint_config(path)
    recorded = checkpoint_rotation(path) or {}
    # Like the evaluation, not only with a mark: which of SpinQuant's parts are online is known to its loader alone.
    spinquant = ckpt_cfg.rotate and ckpt_cfg.rotation_mode == "spinquant"
    spinquant = spinquant or recorded.get("mode") == "spinquant" and needs_online_transforms(recorded)
    if LocalRotation.needed_by(path) or recorded.get("scheme") == "local" or spinquant:
        raise AutoQuantConfigurationError(
            f"{path} needs the online transforms of {'SpinQuant' if spinquant else 'rotation.scheme=local'}, which only the "
            "loaders of this repository apply (transformers). Of the rotations with online transforms, vLLM gets QuaRot's."
        )
    if not ckpt_cfg.needs_runtime_hadamard and effective_act_quant_config(ckpt_cfg, path) is None:
        return Plan({}, {}, {"checkpoint": path.name})
    model = _meta_model(path)
    restore_inference_wrappers(model, ckpt_cfg, path)

    linears: dict[str, Spec] = {}
    keys: dict[str, KeyCache] = {}
    wrappers = {"online_hadamard": 0, "act_quant": 0, "key_cache": 0}  # an entry stands for all experts of a layer
    inside: tuple[str, ...] = ()
    for full, module in model.named_modules():
        if inside and full.startswith(inside):
            continue
        name = layer_name(full)
        if isinstance(module, (OnlineHadamardLinear, ActQuantWrapper)):
            inside = (full + ".",)
            if name is None:
                raise AutoQuantConfigurationError(f"{full} is wrapped, but it is in no decoder layer.")
            shared, spec = _EXPERT.sub(r"\1.*.", name), _linear_spec(full, module)
            if spec is None:
                continue
            wrappers["online_hadamard"] += bool(spec.size)
            wrappers["act_quant"] += spec.quantizer is not None
            if linears.setdefault(shared, spec) != spec:
                raise AutoQuantConfigurationError(f"{full}: the experts of its layer do not all have the same input.")
        wrapper = module.__dict__.get("_key_quantizer")
        if wrapper is not None and (quantizer := _quantizer(wrapper.quantizer)) is not None:
            keys[name] = KeyCache(int(wrapper.features), int(module.head_dim), bool(wrapper.hadamard), quantizer)
            wrappers["key_cache"] += 1
    if not (linears or keys):
        raise AutoQuantConfigurationError(f"{path} needs transforms or quantizers at inference, but the loader restored none.")
    return Plan(linears, keys, {"checkpoint": path.name, "wrappers": wrappers})
