"""Rotations around the quantized linears of a model whose residual stream cannot be rotated.

QuaRot rotates the residual stream once and folds the rotation into every weight that reads or
writes it. That needs a stream on which only linears and RMSNorms act. Qwen4 passes on four copies
``x_b`` of the stream, and the input of each branch is

    z = mean_b sigmoid(gate_b(x)) * (1 + w_b) * rms_norm(x_b),        x_b <- x_b + a_b(x) F(z),

with a gate for every coordinate that changes with the token. A rotation ``R`` can only be carried
through if ``R diag(g) = diag(g) R`` for all gates ``g``, which leaves permutations and signs.

Between the gates and the quantized linears nothing has to commute. For any invertible ``S`` and any
fixed vector ``m``

    W z = (W S^-1) S (z - m) + W m,

so ``W S^-1`` is what is stored and quantized, ``S (z - m)`` is computed at runtime, once for all
linears that read ``z``, and ``W m`` is a constant bias. Here ``S = H diag(d)`` with the normalized
Walsh-Hadamard matrix ``H`` (``n log2 n`` additions, no matrix) and a diagonal ``d``. Routers, gates,
the token index, the hyper-connections and the n-gram embedding keep reading the original ``z``, bit for
bit.

Sites (``rotation.local_sites``):

``branch_input``
    ``z`` of the attention and of the MLP / MoE branch: one transform for q / k / v or all input
    projections of a linear attention, one for the input projections of all experts.
``attention_output``
    The input of ``o_proj`` / ``out_proj``, behind the output gate. The transform acts on one token
    at a time behind every state of the attention, so caches and recurrent states do not change.
``down_input``
    The hidden activation ``act(gate) * up`` of every expert (QuaRot's transform of ``down_proj``).
    Its diagonal is folded into the rows of ``up_proj``. The routed experts share one online ``H`` for
    the rows of all of them and have no ``m``; a shared expert or a dense MLP has one.
``branch_output``
    The output of both branches: writers store ``H W`` and the sum is transformed back before it is
    added to the stream. With ``branch_input`` this is the exact equivalent of rotating the stream
    and undoing the rotation around its gates. Off by default (no gain on Qwen4).

White rounding errors of weights and activations leave the noise power

    J(S, m) = tr(S E[(x - m)(x - m)^T] S^T) * ||W S^-1||_F^2

in the output, whatever their bit widths. For every ``S`` it is smallest for ``m = E[x]``
(``rotation.local_center``): the constant part of an activation costs neither range nor weight error.
Over the diagonals it is then smallest for

    |d_j| = (||W_:j|| / std(x_j))^(1/2)

(``rotation.local_equalize``), which balances the features against the weights that read them. The
moments come from the original model on the first calibration windows, so they depend neither on the
quantization method nor on its bit widths.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable

import torch
import torch.nn as nn

from auto_quant.algorithms.transforms.rotation.hadamard import (
    get_hadK,
    is_pow2,
    matmul_hadU,
    online_hadamard,
)
from auto_quant.algorithms.transforms.rotation.online_hadamard import HadamardInput, OnlineHadamardLinear
from auto_quant.algorithms.transforms.rotation.record import marked_rotation
from auto_quant.exceptions import AutoQuantConfigurationError

if TYPE_CHECKING:
    from auto_quant.modeling.analyzer import ModelAnalyzer

logger = logging.getLogger("auto_quant")

SITES = ("branch_input", "attention_output", "down_input", "branch_output")
#: What ``rotation.local_sites=auto`` selects.
DEFAULT_SITES = ("branch_input", "attention_output", "down_input")
#: Activations with an online diagonal, by block.
_ONLINE = ("attention_input", "mlp_input", "attention_output")
#: File of a checkpoint that holds the transforms, and its format.
STATE_FILE = "online_rotation.safetensors"
_FORMAT = "auto_quant.local_rotation.v2"
#: Attribute of a module whose output is transformed: the handle of the hook that does it.
OUTPUT_HOOK = "_auto_quant_output_transform"
#: Largest factor between a diagonal entry and the geometric mean of its vector: a feature that was
#: nearly silent during calibration must not dominate its token when it fires.
MAX_SCALE = 16.0
#: Second moments of an expert that saw few tokens are averaged with this many of a flat spectrum.
_PRIOR_ROWS = 64
#: Values of weights that are transformed in one step.
_ROTATED_TOGETHER = 1 << 24


def parse_sites(value) -> tuple[str, ...]:
    """The sites of ``rotation.local_sites`` in canonical order."""
    names = value.split(",") if isinstance(value, str) else list(value)
    names = [str(name).strip() for name in names if str(name).strip()]
    if names in ([], ["auto"]):
        return DEFAULT_SITES
    unknown = sorted(set(names) - set(SITES))
    if unknown:
        raise AutoQuantConfigurationError(f"rotation.local_sites: unknown {unknown}; choose from {list(SITES)}")
    return tuple(name for name in SITES if name in names)


def balance(weight_energy: torch.Tensor, input_energy: torch.Tensor) -> torch.Tensor:
    """``(||W_:j||^2 / input_energy_j)^(1/4)`` relative to its geometric mean, within ``MAX_SCALE``.

    In float32, the precision of the online product: weights are divided by exactly these numbers.
    """
    tiny = torch.finfo(torch.float64).tiny
    logs = []
    for energy in (weight_energy.double(), input_energy.double()):
        logs.append(energy.clamp_min(max(1e-12 * float(energy.mean()), tiny)).log())
    log = 0.25 * (logs[0] - logs[1])
    return (log - log.mean()).clamp(-math.log(MAX_SCALE), math.log(MAX_SCALE)).exp().float()


def _innermost(module: nn.Module) -> nn.Linear:
    while not isinstance(module, nn.Linear):
        module = module.module
    return module


def _replace(block: nn.Module, name: str, module: nn.Module) -> None:
    parent, _, leaf = name.rpartition(".")
    setattr(block.get_submodule(parent) if parent else block, leaf, module)


def _column_energy(weight: torch.Tensor) -> torch.Tensor:
    return weight.float().pow(2).sum(0).double()


class _Moments:
    """First and second moments of the features a few modules read, in float64."""

    def __init__(self) -> None:
        self.rows: dict[str, int] = {}
        self._sums: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._handles: list = []

    def watch(self, key: str, module: nn.Module) -> None:
        self.rows[key] = 0

        def hook(_module, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            x = x.detach().reshape(-1, x.shape[-1]).float()
            total = (x.sum(0).double(), x.pow(2).sum(0).double())
            self._sums[key] = tuple(a + b for a, b in zip(self._sums[key], total)) if key in self._sums else total
            self.rows[key] += x.shape[0]

        self._handles.append(module.register_forward_pre_hook(hook, with_kwargs=True))

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def not_finite(self) -> str | None:
        return next((key for key, sums in self._sums.items() if not all(torch.isfinite(s).all() for s in sums)), None)

    def mean(self, key: str) -> torch.Tensor:
        """In float32, the precision of the online subtraction."""
        return (self._sums[key][0] / self.rows[key]).float()

    def energy(self, key: str, center: torch.Tensor | None = None) -> torch.Tensor:
        """``E[(x_j - center_j)^2]``."""
        first, second = (total / self.rows[key] for total in self._sums[key])
        if center is None:
            return second
        center = center.to(second)
        return (second - 2 * center * first + center.pow(2)).clamp_min(0)


class LocalRotation:
    """The online transforms of one model and the weight changes that cancel them.

    By block, ``scales`` and ``means`` hold ``d`` and ``m`` of the activations ``attention_input``,
    ``mlp_input`` and ``attention_output``, and of a hidden activation under the name of the down projection
    that reads it (there the weights absorb ``d``, and ``m`` is the mean of the scaled activation).
    ``offsets`` holds ``W m`` of every linear behind a centered activation, in the precision of its weight.
    Built with random signs (:meth:`random`), fitted block by block (:meth:`fit`), or read from a checkpoint
    (:meth:`load`).

    Offers the interface the disk-layerwise loader expects of a streaming rotation: :meth:`apply_block`
    right after a block was read.
    """

    def __init__(self, analyzer: "ModelAnalyzer", sites: Iterable[str]) -> None:
        self.analyzer = analyzer
        self.sites = parse_sites(sites)
        self.scales: dict[int, dict[str, torch.Tensor]] = {}
        self.means: dict[int, dict[str, torch.Tensor]] = {}
        self.offsets: dict[int, dict[str, torch.Tensor]] = {}
        #: How the transforms were made (seed, calibration windows); informative.
        self.origin: dict = {}
        #: Of a stored rotation: the linears whose weights were rewritten (``None``: all it applies to).
        self.rewritten: set[str] | None = None
        self._applied: set[int] = set()

    # -- making one ---------------------------------------------------------------------

    @classmethod
    def random(cls, analyzer: "ModelAnalyzer", sites: Iterable[str] = DEFAULT_SITES, seed: int = 0) -> "LocalRotation":
        """Orthogonal transforms: a random sign for every feature, then ``H`` (``down_input``: ``H`` alone)."""
        rotation = cls(analyzer, sites)
        for index, block in enumerate(analyzer.get_layers()):
            groups = rotation.groups(block)
            rotation._check(groups, index)
            rotation.scales[index] = {
                key: _random_signs(_innermost(next(iter(groups[key].values()))).in_features, seed, index, key)
                for key in _ONLINE if key in groups
            }
        rotation.origin = {"seed": int(seed), "equalized": False, "centered": False}
        return rotation

    @torch.no_grad()
    def fit(self, block: nn.Module, index: int, run: Callable[[], None], *, equalize: bool = True, center: bool = True) -> None:
        """Choose ``m`` and ``|d|`` of one block from what its original linears read in ``run()``."""
        groups, downs, moments = self.groups(block), self._down_names(block), _Moments()
        for key in ("attention_input", "attention_output"):
            if key in groups:
                moments.watch(key, next(iter(groups[key].values())))
        moments.watch("mlp_input", self.analyzer._mlp(block))
        for name, module in downs.items():
            moments.watch(name, module)
        try:
            run()
        finally:
            moments.close()
        if (broken := moments.not_finite()) is not None:
            raise RuntimeError(
                f"block {index}: the activations of the original model at {broken} are not finite on the calibration "
                "windows, so nothing can be fitted to them."
            )
        scales, means = self.scales.setdefault(index, {}), self.means.setdefault(index, {})
        for key in _ONLINE:
            if key not in groups or not moments.rows[key]:
                continue
            mean = moments.mean(key) if center else None
            if equalize:
                weight = 0.0
                for name, module in groups[key].items():
                    # An expert's projections read the tokens routed to it only.
                    down = next((down for down in downs if down.rpartition(".")[0] == name.rpartition(".")[0]), None)
                    share = moments.rows[down] / moments.rows[key] if key == "mlp_input" and down else 1.0
                    weight = weight + share * _column_energy(_innermost(module).weight.data)
                scales[key] = scales[key].sign() * balance(weight, moments.energy(key, mean)).cpu()
            if center:
                means[key] = mean.cpu()
        for name, module in groups.get("down_input", {}).items():
            rows = moments.rows[name]
            mean = moments.mean(name) if center and rows and self.may_center("down_input", name) else None
            if equalize:
                weight = _column_energy(_innermost(module).weight.data)
                energy = moments.energy(name, mean) if rows else torch.ones_like(weight)
                scales[name] = balance(weight, (rows * energy + _PRIOR_ROWS * energy.mean()) / (rows + _PRIOR_ROWS)).cpu()
            if mean is not None:
                means[name] = mean.cpu() * scales[name] if equalize else mean.cpu()
        self._fit_offsets(block, index)

    @staticmethod
    def may_center(key: str, name: str) -> bool:
        """Whether the activation ``key``, read by the down projection ``name``, can have a mean of its own."""
        return key != "down_input" or not _is_routed(name)

    def _fit_offsets(self, block: nn.Module, index: int) -> None:
        self.offsets[index] = self.offsets_of(block, index)

    def offsets_of(self, block: nn.Module, index: int) -> dict[str, torch.Tensor]:
        """``W m`` of the original ``block`` for the numbers the online subtraction uses, as the rewritten linears add it."""
        scales, means, offsets = self.scales.get(index, {}), self.means.get(index, {}), {}
        folded = self._folded(block, index)
        for key, group in self.groups(block).items():
            for name, module in group.items():
                mean = means.get(name if key == "down_input" else key)
                if mean is None:
                    continue
                linear = _innermost(module)
                weight = linear.weight.data.double()
                if key == "down_input" and name in scales:
                    weight = weight / scales[name].to(weight)
                offset = weight @ mean.to(weight)
                if name in folded:
                    offset = offset * folded[name].to(offset)
                if "branch_output" in self.sites and key != "mlp_input" and key != "attention_input":
                    offset = matmul_hadU(offset)
                offsets[name] = offset.to(linear.weight.dtype).cpu()
        return offsets

    def belongs_to(self, block: nn.Module, index: int) -> bool:
        """Whether the constants ``W m`` are those of the original weights in ``block``, up to the rounding of their format.

        Scales cancel with any weights; a constant measured on other weights adds an error to every token.
        """
        stored, own = self.offsets.get(index, {}), self.offsets_of(block, index)
        for name in stored.keys() | own.keys():
            if name not in stored or name not in own:
                return False
            a, b = stored[name], own[name]
            if a.shape != b.shape:
                return False
            unit = max(torch.finfo(a.dtype).eps, torch.finfo(b.dtype).eps)
            a, b = a.double(), b.double()
            if not ((a - b).abs() <= unit * b.abs() + 1e-9 * b.abs().max()).all():
                return False
        return True

    # -- where ----------------------------------------------------------------------------

    def _down_names(self, block: nn.Module) -> dict[str, nn.Module]:
        names = {id(module): name for name, module in self.analyzer.find_block_linears(block).items()}
        return {names[id(down)]: down for down in self.analyzer.get_down_projs(block) if id(down) in names}

    def groups(self, block: nn.Module) -> dict[str, dict[str, nn.Module]]:
        """``{activation: {name: linear}}``: the linears of ``block`` whose input is transformed."""
        analyzer, out = self.analyzer, {}
        if "branch_input" in self.sites:
            inputs = analyzer.get_input_linears(block)
            out["attention_input"], out["mlp_input"] = inputs["attention"], inputs["mlp"]
        if "attention_output" in self.sites:
            out["attention_output"] = analyzer.get_output_linears(block)
        if "down_input" in self.sites:
            out["down_input"] = self._down_names(block)
        return {key: group for key, group in out.items() if group}

    def _check(self, groups: dict, index: int) -> None:
        for key, group in groups.items():
            sizes = {_innermost(module).in_features for module in group.values()}
            if key != "down_input" and len(sizes) != 1:
                raise AutoQuantConfigurationError(f"block {index}: the linears of {key} read inputs of sizes {sorted(sizes)}")
            for size in sizes:
                try:
                    get_hadK(size)
                except ValueError:
                    raise AutoQuantConfigurationError(
                        f"block {index}: there is no Hadamard transform of size {size} for {key}. Leave this site out of "
                        "rotation.local_sites, or switch the rotation off (--no-rotate)."
                    ) from None
        if "branch_output" in self.sites and not is_pow2(self.analyzer.hidden_size):
            raise AutoQuantConfigurationError("rotation.local_sites=branch_output needs a hidden size that is a power of two")

    def _folded(self, block: nn.Module, index: int) -> dict[str, torch.Tensor]:
        """``{up projection: d}``: u = act(gate) * up, so a factor on u_j is a factor on row j of ``up_proj``."""
        scales = self.scales.get(index, {}) if "down_input" in self.sites else {}
        return {name.rpartition(".")[0] + ".up_proj": scales[name] for name in self._down_names(block) if name in scales}

    # -- weights ----------------------------------------------------------------------------

    @torch.no_grad()
    def rotate_weights(self, block: nn.Module, index: int) -> None:
        """Rewrite ``block`` in place: ``W <- W diag(1/d) H`` behind every transformed input, each weight rounded once."""
        groups, scales, rows = self.groups(block), self.scales.get(index, {}), self._folded(block, index)
        jobs = [
            (_innermost(module), scales.get(key), rows.pop(name, None))
            for key in _ONLINE for name, module in groups.get(key, {}).items()
        ]
        jobs += [(_innermost(module), scales.get(name), None) for name, module in groups.get("down_input", {}).items()]
        self._rewrite(jobs)
        for name, d in rows.items():  # their input stays as it is
            linear = _innermost(block.get_submodule(name))
            weight = _wide(linear.weight.data)
            linear.weight.data.copy_(weight * d.to(weight)[:, None])
            if linear.bias is not None:
                linear.bias.data.copy_(_wide(linear.bias.data) * d.to(weight))
        if "branch_output" in self.sites:
            for module in (*self.analyzer.get_output_linears(block).values(), *self._down_names(block).values()):
                linear = _innermost(module)
                linear.weight.data.copy_(matmul_hadU(_wide(linear.weight.data).t()).t())
                if linear.bias is not None:
                    linear.bias.data.copy_(matmul_hadU(_wide(linear.bias.data)))
        for name, offset in self.offsets.get(index, {}).items():
            linear = _innermost(block.get_submodule(name))
            if linear.bias is not None:  # a linear with a bias of its own keeps the sum
                linear.bias.data.copy_(_wide(linear.bias.data) + _wide(offset.to(linear.bias.device)))

    @staticmethod
    def _rewrite(jobs) -> None:
        """``W <- diag(rows) W diag(1/d) H`` for every ``(linear, d, rows)``, ``None`` for a factor of one.

        Weights of one shape are transformed together (a block may have hundreds of experts). Every row of a
        weight is processed on its own, so that changes no bit.
        """
        alike: dict[tuple, list] = {}
        for job in jobs:
            alike.setdefault((job[0].weight.shape, job[0].weight.device, job[0].weight.dtype), []).append(job)
        for (shape, *_), group in alike.items():
            size = max(1, _ROTATED_TOGETHER // max(1, shape.numel())) if is_pow2(shape[1]) else 1
            for start in range(0, len(group), size):
                part = group[start : start + size]
                work = torch.stack([_wide(linear.weight.data) for linear, _, _ in part])
                if any(d is not None for _, d, _ in part):
                    work /= torch.stack([work.new_ones(shape[1]) if d is None else d.to(work) for _, d, _ in part])[:, None, :]
                work = matmul_hadU(work)
                if any(rows is not None for _, _, rows in part):
                    work *= torch.stack([work.new_ones(shape[0]) if rows is None else rows.to(work) for _, _, rows in part])[:, :, None]
                for (linear, _, rows), weight in zip(part, work):
                    linear.weight.data.copy_(weight)
                    if rows is not None and linear.bias is not None:
                        linear.bias.data.copy_(_wide(linear.bias.data) * rows.to(weight))

    # -- transforms -----------------------------------------------------------------------------

    def wrap(self, block: nn.Module, index: int, only: set[str] | None = None) -> int:
        """Install the online transforms on a block with rewritten weights (of the linears ``only``); returns their number."""
        groups, scales, means = self.groups(block), self.scales.get(index, {}), self.means.get(index, {})
        if only is not None:
            groups = {key: {name: m for name, m in group.items() if kind_of(name) in only} for key, group in groups.items()}
        writers = list(self.analyzer.get_output_linears(block)) if "branch_output" in self.sites else []
        for name, offset in self.offsets.get(index, {}).items():
            linear = _innermost(block.get_submodule(name))
            if linear.bias is None:
                # Not a parameter: the state of the model keeps the names it had, the offsets have their own file.
                del linear.bias
                linear.register_buffer("bias", offset.to(linear.weight.device, linear.weight.dtype), persistent=False)
        count = 0
        for key, group in groups.items():
            shared = HadamardInput(scales.get(key), means.get(key))
            for name, module in group.items():
                if isinstance(module, OnlineHadamardLinear):
                    raise RuntimeError(f"block {index}: the input of {name} is transformed already")
                own = key == "down_input" and name in means
                _replace(block, name, OnlineHadamardLinear(module, HadamardInput(None, means[name]) if own else shared))
                count += 1
        if "branch_output" in self.sites:
            for module in (*(block.get_submodule(name) for name in writers), self.analyzer._mlp(block)):
                setattr(module, OUTPUT_HOOK, module.register_forward_hook(_transform_output))
        return count

    def wrap_model(self) -> int:
        """Install the online transforms on a loaded checkpoint whose weights are rewritten already; returns their number.

        Experts that were packed tensors when the model was rotated kept their coordinates, although loading may have
        split them into linears since. A model that has these transforms, like one that was only exported, keeps them.
        """
        model = self.analyzer.model
        present = getattr(model, "_local_rotation", None)
        if present is not None and any(isinstance(module, OnlineHadamardLinear) for module in model.modules()):
            if present.digest() != self.digest():
                raise RuntimeError("this model has the online transforms of another checkpoint")
            return 0
        missing = (self.rewritten or set()) - self.linears()
        if missing:
            raise RuntimeError(
                f"the weights of {sorted(missing)} are stored in rotated coordinates, but this model has no such linears: "
                "split its experts first (prepare_fused_moe_after_load)"
            )
        count = sum(self.wrap(block, index, self.rewritten) for index, block in enumerate(self.analyzer.get_layers()))
        model._local_rotation = self  # for its next export
        return count

    def has_rotated(self, index: int) -> bool:
        return index in self._applied

    def apply_block(self, block: nn.Module, index: int, device=None) -> None:
        """Rotate a block with its original weights (once)."""
        if index in self._applied:
            return
        if not self.belongs_to(block, index):
            raise AutoQuantConfigurationError(
                f"block {index}: the online transforms were measured on other weights (their constants W m are not those of "
                "this model). Measure them on this model: leave rotation.local_state_path (--rotation-state) out."
            )
        self.rotate_weights(block, index)
        self.wrap(block, index)
        self._applied.add(index)

    def apply_model(self, device=None) -> "LocalRotation":
        """Rotate a model held in memory, one block at a time on ``device``."""
        for index, block in enumerate(self.analyzer.get_layers()):
            home = next(block.parameters()).device
            block.to(device or home)
            self.apply_block(block, index)
            block.to(home)
        return self

    # -- state --------------------------------------------------------------------------------------

    def _tensors(self) -> dict[str, torch.Tensor]:
        kinds = {"scale": self.scales, "mean": self.means, "offset": self.offsets}
        tensors = {
            f"{index:04d}.{kind}.{name}": vector
            for kind, blocks in kinds.items() for index, group in blocks.items() for name, vector in group.items()
        }
        return {name: tensors[name].detach().cpu().contiguous() for name in sorted(tensors)}

    def digest(self) -> str:
        h = hashlib.sha256(json.dumps([_FORMAT, list(self.sites)]).encode())
        for name, vector in self._tensors().items():
            h.update(f"{name} {vector.dtype} ".encode() + vector.view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def linears(self) -> set[str]:
        """The linears of the model whose input is transformed (:func:`kind_of`)."""
        groups = (self.groups(block) for block in self.analyzer.get_layers())
        return {kind_of(name) for group in groups for linears in group.values() for name in linears}

    def describe(self) -> dict:
        """What the run identity and the checkpoint record: runs with equal descriptions rotate equally."""
        return {"format": _FORMAT, "sites": list(self.sites), "digest": self.digest()}

    def save(self, directory: str | Path) -> Path:
        """Write the transforms to ``directory``; a checkpoint without them cannot be evaluated."""
        from safetensors.torch import save_file

        path = Path(directory) / STATE_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "format": _FORMAT, "sites": ",".join(self.sites), "blocks": str(len(self.analyzer.get_layers())),
            "digest": self.digest(), "origin": json.dumps(self.origin, sort_keys=True),
            "linears": ",".join(sorted(self.linears() if self.rewritten is None else self.rewritten)),
        }
        temporary = path.with_name(f".{path.name}.tmp")
        save_file(self._tensors(), str(temporary), metadata=metadata)
        temporary.replace(path)
        return path

    @classmethod
    def load(cls, analyzer: "ModelAnalyzer", path: str | Path) -> "LocalRotation":
        """The rotation stored in ``path`` (the file or the directory that holds it)."""
        from safetensors import safe_open

        path = Path(path)
        path = path / STATE_FILE if path.is_dir() else path
        with safe_open(str(path), framework="pt") as f:
            metadata = f.metadata() or {}
            if metadata.get("format") != _FORMAT:
                raise RuntimeError(f"{path}: unknown format {metadata.get('format')!r}")
            tensors = {name: f.get_tensor(name) for name in f.keys()}
        if int(metadata["blocks"]) != len(analyzer.get_layers()):
            raise RuntimeError(f"{path} describes {metadata['blocks']} blocks, the model has {len(analyzer.get_layers())}")
        rotation = cls(analyzer, metadata["sites"])
        kinds = {"scale": rotation.scales, "mean": rotation.means, "offset": rotation.offsets}
        for name, vector in tensors.items():
            index, kind, key = name.split(".", 2)
            kinds[kind].setdefault(int(index), {})[key] = vector
        rotation.origin = json.loads(metadata.get("origin", "{}"))
        if "linears" in metadata:
            rotation.rewritten = set(filter(None, metadata["linears"].split(",")))
        if rotation.digest() != metadata["digest"]:
            raise RuntimeError(f"{path} is damaged: its contents do not match its digest")
        return rotation

    @staticmethod
    def stored_in(directory: str | Path) -> bool:
        return (Path(directory) / STATE_FILE).is_file()

    @staticmethod
    def needed_by(directory: str | Path) -> bool:
        """Whether the checkpoint in ``directory`` cannot be used without online transforms."""
        return marked_rotation(directory) is not None or LocalRotation.stored_in(directory)

    @classmethod
    def of_checkpoint(cls, analyzer: "ModelAnalyzer", directory: str | Path) -> "LocalRotation":
        """The transforms of an assembled or exported checkpoint, which must be the ones its ``config.json`` names."""
        marker, path = marked_rotation(directory), Path(directory) / STATE_FILE
        if marker is None:
            raise RuntimeError(
                f"{path} does not belong to this checkpoint: its config.json asks for no online transforms. Remove the "
                "file, or restore the config.json of the run that wrote it."
            )
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} is missing: the weights of this checkpoint are stored in the coordinates of its online "
                "transforms and cannot be used without them."
            )
        rotation = cls.load(analyzer, directory)
        if rotation.digest() != marker.get("digest"):
            raise RuntimeError(f"{path} belongs to another checkpoint: its digest is not the one config.json names")
        return rotation


def stored_description(path: str | Path) -> dict:
    """:meth:`LocalRotation.describe` of a saved rotation, from the header of its file."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        metadata = f.metadata() or {}
    return {"format": metadata.get("format"), "sites": metadata.get("sites", "").split(","), "digest": metadata.get("digest")}


def kind_of(name: str) -> str:
    """The name of a module with ``*`` for every number: ``mlp.experts.*.up_proj`` for all experts of all blocks."""
    return re.sub(r"(^|\.)\d+(?=\.|$)", r"\1*", name)


def _is_routed(name: str) -> bool:
    """A linear of a routed expert: the experts share one online transform for the rows of all of them."""
    return re.search(r"(^|\.)experts\.\d+\.", name) is not None


def _random_signs(size: int, *place) -> torch.Tensor:
    """The signs of one activation; those of the others do not depend on which sites are transformed."""
    seed = int.from_bytes(hashlib.sha256("/".join(map(str, place)).encode()).digest()[:8], "little") >> 1
    return (torch.randint(0, 2, (size,), generator=torch.Generator().manual_seed(seed)) * 2 - 1).float()


def _wide(weight: torch.Tensor) -> torch.Tensor:
    return weight.to(torch.promote_types(weight.dtype, torch.float32))


def _transform_output(_module, _args, output):
    if isinstance(output, tuple):
        return (online_hadamard(output[0]), *output[1:])
    return online_hadamard(output)
