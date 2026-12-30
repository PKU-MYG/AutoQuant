"""What the inputs of a checkpoint's linears and its K cache need at inference, for engines other than transformers.

The plan is not derived from the settings a second time. :func:`serving_plan` lets the HF loader restore its wrappers
(:func:`eval.model_loader.restore_inference_wrappers`) on a copy of the model without weights, and writes down what they do.
Whatever the evaluation applies is in the plan, and nothing else is.

Names are those of the decoder layers, ``layers.3.mlp.down_proj``, as engines put other prefixes in front of them. The
experts of a layer share one entry, ``layers.3.mlp.experts.*.down_proj``, since engines compute them together.

A local rotation (``rotation.scheme=local``) computes ``H (d * (x - m))`` and adds the constant ``W m`` behind the linear. Its
vectors stay in the file of the checkpoint that holds them. The plan names them, with the hash of the file: what is read by
the workers of an engine is what was planned.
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
#: A plan with the vectors of a local rotation, which a reader of the first schema would leave out.
STATE_SCHEMA = "autoquant-serving-plan-v2"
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


def _fields(value) -> dict:
    """A spec for JSON and digests. Those without vectors read as they did before there were any."""
    data = dataclasses.asdict(value)
    return {key: item for key, item in data.items() if item is not None or key not in ("scale", "shift")}


@dataclasses.dataclass(frozen=True)
class State:
    """The file with the vectors a plan names, and its SHA-256."""

    file: str
    sha256: str

    def tensors(self) -> dict:
        """The contents, read once per process. Refuses another file than the one that was planned with."""
        return _read_state(self.file, self.sha256)


@functools.lru_cache(maxsize=2)
def _read_state(file: str, sha256: str) -> dict:
    from safetensors.torch import load

    data = Path(file).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise RuntimeError(f"{file} changed after the serving plan was made: its online transforms are not those of the plan")
    return load(data)


def _spec(cls, data: Mapping[str, Any]):
    data = dict(data)
    if data.get("quantizer") is not None:
        data["quantizer"] = Quantizer(**data["quantizer"])
    return cls(**data)


@dataclasses.dataclass(frozen=True)
class Plan:
    """``linears``: what happens to the input of each. ``keys``: by the name of the attention.

    ``offsets``: the linears to whose output a constant is added, with the number of linears an entry stands for (the
    experts of a layer have a constant each). ``state``: where the constants, the scales and the shifts are.
    """

    linears: dict[str, Spec]
    keys: dict[str, KeyCache]
    source: dict = dataclasses.field(default_factory=dict)
    offsets: dict[str, int] = dataclasses.field(default_factory=dict)
    state: State | None = None

    def __post_init__(self) -> None:
        if self.state is None and (self.offsets or any(spec.scale or spec.shift for spec in self.linears.values())):
            raise ValueError("a plan with scales, shifts or offsets needs the file that holds them")

    def __bool__(self) -> bool:
        return bool(self.linears or self.keys or self.offsets)

    def vector(self, name: str | None):
        """The vector ``name`` of the state, ``None`` for no name."""
        if name is None:
            return None
        tensors = self.state.tensors()
        if name not in tensors:
            raise RuntimeError(f"{self.state.file} has no {name}, which the serving plan names")
        return tensors[name]

    def offsets_of(self, name: str) -> list:
        """The constants behind the linear ``name``, or behind each of the experts it stands for, in their order."""
        count = self.offsets[name]
        names = [name] if "*" not in name else [name.replace("*", str(expert)) for expert in range(count)]
        return [self.vector(state_key(one, "offset")) for one in names]

    def to_json(self) -> dict:
        def grouped(entries: dict) -> list[dict]:
            groups: dict = {}
            for name, value in entries.items():
                groups.setdefault(value, []).append(name)
            return [{**_fields(value), "names": names} for value, names in groups.items()]

        data = {"schema": PLAN_SCHEMA, "linears": grouped(self.linears), "keys": grouped(self.keys), "source": dict(self.source)}
        if self.state is not None:
            data.update(schema=STATE_SCHEMA, offsets=dict(self.offsets), state=dataclasses.asdict(self.state))
        return data

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Plan":
        if data.get("schema") not in (PLAN_SCHEMA, STATE_SCHEMA):
            raise ValueError(f"unknown serving plan schema {data.get('schema')!r}")

        def entries(kind, groups) -> dict:
            return {
                name: _spec(kind, {key: value for key, value in group.items() if key != "names"})
                for group in groups for name in group["names"]
            }

        state = data.get("state")
        return cls(
            entries(Spec, data["linears"]), entries(KeyCache, data["keys"]), dict(data.get("source") or {}),
            dict(data.get("offsets") or {}), None if state is None else State(**state),
        )

    @functools.cached_property
    def digest(self) -> str:
        """Of what the plan does, whatever it was read from and in which order."""
        content = {
            kind: {name: _fields(value) for name, value in getattr(self, kind).items()} for kind in ("linears", "keys")
        }
        if self.state is not None:  # the contents of the file, wherever it is
            content.update(offsets=self.offsets, state=self.state.sha256)
        return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:16]

    @functools.cached_property
    def layers(self) -> set[int]:
        return {int(name.split(".")[1]) for name in (*self.linears, *self.keys, *self.offsets)}

    def summary(self) -> dict:
        """For reports: the transforms and quantizers with the number of places each acts on."""
        data = self.to_json()
        for kind in ("linears", "keys"):
            groups: dict = {}
            for group in data[kind]:  # the vectors differ from place to place, their presence does not
                names = len(group.pop("names"))
                group.update({key: True for key in ("scale", "shift") if key in group})
                entry = groups.setdefault(json.dumps(group, sort_keys=True), {**group, "names": 0})
                entry["names"] += names
            data[kind] = list(groups.values())
        if self.state is not None:
            data["offsets"] = sum(self.offsets.values())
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


def state_key(name: str, kind: str) -> str:
    """The tensor of a local rotation's file that is the ``kind`` (``scale``, ``mean``, ``offset``) of ``layers.<n>.<rest>``."""
    _, index, rest = name.split(".", 2)
    return f"{int(index):04d}.{kind}.{rest}"


class _Vectors:
    """The names, in the file of a local rotation, of the vectors that its online transforms hold."""

    def __init__(self, model, path: Path) -> None:
        from auto_quant.algorithms.transforms.rotation.local import OUTPUT_HOOK, STATE_FILE

        rotation = getattr(model, "_local_rotation", None)
        self.names, self.offsets, self.placed, self.state = {}, {}, set(), None
        if rotation is None:
            return
        for name, module in model.named_modules():
            if OUTPUT_HOOK in module.__dict__:
                raise AutoQuantConfigurationError(
                    f"{name}: transformed outputs (branch_output in rotation.local_sites) are not supported outside transformers."
                )
        for kind, blocks in (("scale", rotation.scales), ("mean", rotation.means)):
            for index, group in blocks.items():
                self.names.update({id(vector): f"{index:04d}.{kind}.{key}" for key, vector in group.items()})
        self.offsets = {f"layers.{index}.{key}": vector for index, group in rotation.offsets.items() for key, vector in group.items()}
        file = path / STATE_FILE
        self.state = State(str(file.resolve()), hashlib.sha256(file.read_bytes()).hexdigest())
        stored = self.state.tensors()  # what the workers will read has to be what the loader restored
        for vector, name in ((v, self.names[id(v)]) for b in (rotation.scales, rotation.means) for g in b.values() for v in g.values()):
            if name not in stored or not stored[name].equal(vector):
                raise AutoQuantConfigurationError(f"{file}: {name} is not the vector that the loader restored.")

    def name(self, where: str, vector) -> str | None:
        if vector is None:
            return None
        if id(vector) not in self.names:
            raise AutoQuantConfigurationError(f"{where}: a transform with scales or shifts of its own is not supported outside transformers.")
        return self.names[id(vector)]

    def offset(self, name: str, linear) -> bool:
        """Whether a constant that is not in the stored weights is added behind ``linear``."""
        added = linear.bias is not None and "bias" not in linear._parameters
        if added != (name in self.offsets):
            # A linear with a bias of its own keeps the sum in its stored bias.
            if not added and linear.bias is not None:
                self.placed.add(name)
                return False
            raise AutoQuantConfigurationError(f"{name}: the constant behind this linear is not the one of the local rotation.")
        if added:
            if self.offsets[name].shape != (linear.out_features,):
                raise AutoQuantConfigurationError(f"{name}: a constant of the shape {tuple(self.offsets[name].shape)}.")
            self.placed.add(name)
        return added


def _linear_spec(name: str, module, vectors: _Vectors) -> Spec | None:
    """What the wrappers ``module`` of one linear do to its input."""
    from auto_quant.algorithms.quantization.act import ActQuantWrapper, unwrap_weight_module
    from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear

    features, size, block, scale, shift = int(unwrap_weight_module(module).in_features), 0, 1, None, None
    inner = module
    if isinstance(inner, OnlineHadamardLinear):
        transform, inner = inner.transform, inner.module
        scale, shift = vectors.name(name, transform.scale), vectors.name(name, transform.shift)
        size, block = features, 1 if transform.heads is None else features // int(transform.heads)
    quantizer = None
    if isinstance(inner, ActQuantWrapper):
        if inner.out_quantizer.bits < 16:
            raise AutoQuantConfigurationError(f"{name}: a quantized output is not supported outside transformers.")
        quantizer, inner = _quantizer(inner.quantizer), inner.module
    if inner is not unwrap_weight_module(module):
        raise AutoQuantConfigurationError(f"{name}: {type(inner).__name__} is not supported outside transformers.")
    return Spec(features, size, block, quantizer, scale, shift) if size or quantizer is not None else None


def serving_plan(path: str | Path, ckpt_cfg=None) -> Plan:
    """The plan of the checkpoint in the directory ``path``, an empty one if its weights are all it needs.

    ``ckpt_cfg``: the settings to restore, if they are not those recorded with the checkpoint. SpinQuant and the transformed
    outputs of a local rotation are refused: they are not in the plan's vocabulary.
    """
    from auto_quant.algorithms.quantization.act import ActQuantWrapper, unwrap_weight_module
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
    local = LocalRotation.needed_by(path)
    if recorded.get("scheme") == "local" and needs_online_transforms(recorded) and not local:
        raise AutoQuantConfigurationError(f"{path} was quantized with a local rotation, but the file with its transforms is missing.")
    if spinquant and not local:
        raise AutoQuantConfigurationError(
            f"{path} needs the online transforms of SpinQuant, which only the loaders of this repository apply (transformers). "
            "Of the rotations with online transforms, vLLM gets QuaRot's and the local ones."
        )
    if not local and not ckpt_cfg.needs_runtime_hadamard and effective_act_quant_config(ckpt_cfg, path) is None:
        return Plan({}, {}, {"checkpoint": path.name})
    model = _meta_model(path)
    restore_inference_wrappers(model, ckpt_cfg, path)
    vectors, offsets = _Vectors(model, path), {}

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
            shared, spec = _EXPERT.sub(r"\1.*.", name), _linear_spec(full, module, vectors)
            if vectors.offset(name, unwrap_weight_module(module)):
                offsets[shared] = offsets.get(shared, 0) + 1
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
    if left := sorted(vectors.offsets.keys() - vectors.placed):
        raise AutoQuantConfigurationError(f"{path}: no transformed linear for the constants of {', '.join(left[:4])}.")
    for shared, count in offsets.items():
        # Engines number the experts from 0: all of them have a constant, or the table of a layer has holes.
        if "*" in shared and any(shared.replace("*", str(expert)) not in vectors.offsets for expert in range(count)):
            raise AutoQuantConfigurationError(f"{shared}: only some of the experts have a constant behind them.")
    if not (linears or keys):
        raise AutoQuantConfigurationError(f"{path} needs transforms or quantizers at inference, but the loader restored none.")
    return Plan(linears, keys, {"checkpoint": path.name, "wrappers": wrappers}, offsets, vectors.state)
