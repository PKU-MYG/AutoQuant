"""Whether a rotation cancels on a model, checked on the model itself before the rotation is used.

A Hadamard rotation changes nothing only if everything between the place where it is applied and the place where
it is undone commutes with it. The names of the modules do not tell: a ``LayerNorm`` subtracts the mean, a norm
behind a branch scales every coordinate, fused experts are no linears and keep their old coordinates, an MLP
without a gate cannot absorb a scale. So the first decoder block of every structure is copied to the CPU in
float32 and run on a few tokens, once as it is and once rotated. A rotation that cancels leaves rounding errors;
one that does not changes what the block computes.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
from typing import TYPE_CHECKING, Callable

import torch
import torch.nn as nn

from auto_quant.algorithms.quantization.key_cache import key_attention, replace_rotary, rotated
from auto_quant.algorithms.transforms.rotation.hadamard import has_hadamard
from auto_quant.algorithms.transforms.rotation.local import LocalRotation, kind_of
from auto_quant.algorithms.transforms.rotation.transform import StreamingRotation, _fuse_ln_linears, towers
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.modeling.block_replay import float_context, run_block
from auto_quant.modeling.ngram_embedding import HostNGramEmbedding, ShardedNGramEmbedding

if TYPE_CHECKING:
    from auto_quant.algorithms.transforms.rotation.config import RotationConfig
    from auto_quant.modeling.analyzer import ModelAnalyzer

logger = logging.getLogger("auto_quant")

#: Tokens of the probe.
PROBE_TOKENS = 32
#: Largest relative change of what a block adds to its input. Float32 rounding gives about 1e-6.
TOLERANCE = 1e-3
_CPU = torch.device("cpu")


def rotation_name(config: "RotationConfig", scheme: str = "global") -> str:
    """The rotation of a run, for messages."""
    return "the rotation around the quantized linears" if scheme == "local" else "the rotation of the residual stream"


def _rotate_queries_and_keys(block: nn.Module) -> None:
    attention = key_attention(block)
    if attention is not None:
        replace_rotary(attention, lambda rotary: lambda *args, **kwargs: tuple(map(rotated, rotary(*args, **kwargs))))


class CannotCheck(RuntimeError):
    """The original block did not run on the CPU, or its output is not finite, so there is nothing to compare with."""


def probe_tokens(analyzer: "ModelAnalyzer") -> torch.Tensor:
    """``[1, PROBE_TOKENS]`` token ids, scattered over the vocabulary."""
    return ((torch.arange(PROBE_TOKENS) * 7919 + 13) % analyzer.get_embed_layer().weight.shape[0])[None]


def representatives(analyzer: "ModelAnalyzer") -> list[int]:
    """The first block of every structure (module types, shapes and biases; experts count once)."""
    first: dict[frozenset, int] = {}
    for index, block in enumerate(analyzer.get_layers()):
        parts = set()
        for name, module in block.named_modules():
            weight = getattr(module, "weight", None)
            shape = tuple(weight.shape) if torch.is_tensor(weight) else None
            parts.add((kind_of(name), type(module), shape, getattr(module, "bias", None) is None))
        first.setdefault(frozenset(parts), index)
    return sorted(first.values())


def original_block(block: nn.Module, index: int, disk_ctx=None, dtype: torch.dtype = torch.float32) -> nn.Module:
    """A copy of block ``index`` with its original weights on the CPU; it shares the tables that live on the host."""
    from auto_quant.modeling.disk_layerwise import ShardedSafetensorsLoader, hydrate_module_

    memo: dict = {}
    tables = [
        name for name, module in block.named_modules() if isinstance(module, (HostNGramEmbedding, ShardedNGramEmbedding))
    ]
    for table in map(block.get_submodule, tables):
        memo.update({id(t): t for t in (*getattr(table, "shards", ()), *table.parameters(recurse=False))})
    for tensor in (*block.parameters(), *block.buffers()):
        if not tensor.is_meta and id(tensor) not in memo:
            moved = tensor.detach().to(_CPU, dtype if tensor.is_floating_point() else tensor.dtype, copy=True)
            memo[id(tensor)] = nn.Parameter(moved, requires_grad=False) if isinstance(tensor, nn.Parameter) else moved
    # deepcopy consults the memo by id; the originals stay alive in `block`.
    copied = copy.deepcopy(block, memo)
    if any(p.is_meta for p in copied.parameters()):
        # A mapping of the files of its own: the rotation changes weights in place, and the run still reads them.
        loader = ShardedSafetensorsLoader(disk_ctx.model_path)
        hydrate_module_(copied, loader, f"{disk_ctx.block_prefix}.{index}.", _CPU, dtype)
    for table in map(copied.get_submodule, tables):
        table._cached = True  # a few rows do not need the whole table read first
        table.register_forward_hook(lambda _module, _args, rows: rows.to(dtype))
    return copied.eval()


class _Probe:
    """The forward of single blocks on the probe tokens."""

    def __init__(self, analyzer: "ModelAnalyzer", first: torch.Tensor, context, disk_ctx=None) -> None:
        self.analyzer, self.context, self.disk_ctx = analyzer, context, disk_ctx
        self.x = first.detach().to(_CPU, torch.float32).view(1, -1, first.shape[-1])

    def run(self, block: nn.Module, index: int, x: torch.Tensor) -> torch.Tensor:
        args, kwargs = float_context(self.context.resized(index, 1, [0]), torch.float32)
        return run_block(block, x, args, kwargs, _CPU)

    def change(self, index: int, rotate: Callable[[nn.Module], None], R1: torch.Tensor | None = None) -> float | str:
        """Relative change of the update of block ``index`` by ``rotate`` (or why the rotated block does not run)."""
        block = original_block(self.analyzer.get_layers()[index], index, self.disk_ctx)
        try:
            before = self.run(block, index, self.x)
        except Exception as error:  # noqa: BLE001 - e.g. an attention kernel without a CPU path
            raise CannotCheck(f"block {index} does not run on the CPU: {type(error).__name__}: {error}") from error
        if not torch.isfinite(before).all():
            raise CannotCheck(f"block {index} returns values that are not finite")
        try:
            rotate(block)
            after = self.run(block, index, self.x if R1 is None else (self.x.double() @ R1).float())
        except Exception as error:  # noqa: BLE001 - whatever it is, this rotation does not fit this block
            return f"{type(error).__name__}: {error}"
        if R1 is not None:
            after = (after.double() @ R1.T).float()
        update = (before - self.x).norm()
        return float((after - before).norm() / update) if update > 0 else 0.0


def _describe(analyzer: "ModelAnalyzer", index: int, change: float | str) -> str:
    block = analyzer.get_layers()[index]
    packed = " (its experts are packed tensors, not linears)" if analyzer.find_fused_expert_params(block) else ""
    if isinstance(change, str):
        return f"block {index}{packed} cannot be rotated ({change})"
    return f"block {index}{packed} changes what it adds to its input by {100 * change:.2g} % in float32"


def _inexact(change: float | str) -> bool:
    return isinstance(change, str) or not change <= TOLERANCE


def _towers(analyzer: "ModelAnalyzer", disk_ctx=None) -> dict[str, bool]:
    """:func:`towers` of the model and of the checkpoint its export takes the other tensors from."""
    names = [name for name, _ in analyzer.model.named_parameters() if not name.startswith(f"{analyzer.block_path}.")]
    if disk_ctx is not None:
        names += [key for key in disk_ctx.loader.weight_map if not key.startswith(f"{disk_ctx.block_prefix}.")]
    return towers(names)


@torch.no_grad()
def global_problem(
    analyzer: "ModelAnalyzer", config: "RotationConfig", first: torch.Tensor, context, disk_ctx=None
) -> str | None:
    """Why the rotation of the residual stream is not exact on this model, or ``None``.

    ``first`` is the input of the first block for :func:`probe_tokens`, ``context`` what the blocks are called with.
    """
    probe = _Probe(analyzer, first, context, disk_ctx)
    try:
        rotation = StreamingRotation(analyzer, config, seed=config.seed)
    except ValueError as error:  # no Hadamard matrix of this size
        return str(error)
    R1 = None if rotation.skip_r1 else rotation.R1
    if R1 is not None:
        if not (config.rotate_embeddings and config.rotate_head):
            return "rotation.rotate_embeddings=false or rotation.rotate_head=false leaves an end of the residual stream unrotated"
        if (tower := next((name for name, known in _towers(analyzer, disk_ctx).items() if not known), None)) is not None:
            return f"{tower} writes into the residual stream, too, and which of its layers does so is not known"
        embedded = analyzer.get_embed_layer().weight[probe_tokens(analyzer)[0]].to(_CPU, torch.float32)[None]
        factor = (probe.x * embedded).sum() / embedded.pow(2).sum()
        if (probe.x - factor * embedded).norm() > 1e-2 * probe.x.norm():
            return "its first block does not read the token embeddings themselves"
        norm = copy.deepcopy(analyzer.get_norm_before_head()).to(_CPU, torch.float32)
        reader = nn.Linear(R1.shape[0], 8, bias=False, device="meta")  # draws nothing from the generator of the run
        reader.weight = nn.Parameter(torch.randn(8, R1.shape[0], generator=torch.Generator().manual_seed(0)))
        before = reader(norm(probe.x))
        try:
            _fuse_ln_linears(norm, [reader])
            reader.weight.data = (reader.weight.data.double() @ R1).float()
            after = reader(norm((probe.x.double() @ R1).float()))
        except Exception as error:  # noqa: BLE001 - whatever it is, this norm cannot be merged into its readers
            return f"its last norm ({type(norm).__name__}) cannot be rotated ({type(error).__name__}: {error})"
        if not (after - before).norm() <= TOLERANCE * before.norm():
            return f"its last norm ({type(norm).__name__}) does not commute with a rotation"
    for index in representatives(analyzer):
        change = probe.change(index, lambda block, index=index: rotation.apply_block(block, index, _CPU), R1)
        if _inexact(change):
            return _describe(analyzer, index, change)
    return None


@torch.no_grad()
def local_problem(
    analyzer: "ModelAnalyzer", config: "RotationConfig", first: torch.Tensor, context, disk_ctx=None
) -> str | None:
    """Why the rotation around the quantized linears is not exact on this model, or ``None``.

    Tried with arbitrary scales and means: whether they cancel does not depend on their values.
    """
    probe = _Probe(analyzer, first, context, disk_ctx)
    rotation = LocalRotation.random(analyzer, config.local_sites, config.seed)
    draw = torch.Generator().manual_seed(1)

    def rotate(block: nn.Module, index: int, sites: tuple[str, ...]) -> None:
        trial = copy.copy(rotation)
        trial.sites, trial.scales, trial.means, trial.offsets = sites, {index: {}}, {index: {}}, {}
        for key, group in trial.groups(block).items():
            for name, module in group.items() if key == "down_input" else [(key, next(iter(group.values())))]:
                size = getattr(module, "in_features", None) or module.module.in_features
                if config.local_equalize or key != "down_input":
                    signs = rotation.scales[index].get(name, torch.ones(size)).sign()
                    spread = torch.exp(torch.rand(size, generator=draw) - 0.5) if config.local_equalize else 1.0
                    trial.scales[index][name] = signs * spread
                if config.local_center and trial.may_center(key, name):
                    trial.means[index][name] = 0.1 * torch.randn(size, generator=draw)
        trial.offsets[index] = trial.offsets_of(block, index)
        trial.rotate_weights(block, index)
        trial.wrap(block, index)

    for index in representatives(analyzer):
        change = probe.change(index, lambda block, index=index: rotate(block, index, rotation.sites))
        if _inexact(change):
            wrong = [
                site for site in rotation.sites
                if _inexact(probe.change(index, lambda block, index=index, site=site: rotate(block, index, (site,))))
            ]
            return _describe(analyzer, index, change) + (f", because of the site {' and '.join(wrong)}" if wrong else "")
    return None


@torch.no_grad()
def qk_problem(
    analyzer: "ModelAnalyzer", config: "RotationConfig", first: torch.Tensor, context, disk_ctx=None
) -> str | None:
    """Why rotating queries and keys behind the position embedding (R3) changes what this model computes, or ``None``.

    Attention scores are products of the two. Something else might read them, though, or act on them feature by feature.
    """
    if not has_hadamard(analyzer.head_dim):
        return f"no Hadamard matrix is known for attention heads of {analyzer.head_dim} features"
    probe = _Probe(analyzer, first, context, disk_ctx)
    for index in representatives(analyzer):
        change = probe.change(index, _rotate_queries_and_keys)
        if _inexact(change):
            return _describe(analyzer, index, change)
    return None


@torch.no_grad()
def spinquant_problem(model: nn.Module, analyzer: "ModelAnalyzer", config: "RotationConfig") -> str | None:
    """Why SpinQuant's rotations are not exact on ``model`` (in memory), or ``None``.

    They are applied to a small float32 copy: the first block of every structure, and the vocabulary of the probe.
    """
    from auto_quant.algorithms.transforms.rotation.transform import RotationTransform

    tied = config.tie_gating and analyzer.tie_word_embeddings
    if config.spinquant_r1 and not config.spinquant_online_r1 and not tied and (parts := _towers(analyzer)):
        return f"R1 rotates the token embeddings, but not the vectors {next(iter(parts))} puts in their place"
    layers, tokens = analyzer.get_layers(), probe_tokens(analyzer)[0]
    kept = representatives(analyzer)
    memo: dict = {id(layers): nn.ModuleList(original_block(layers[index], index) for index in kept)}
    for tensor in (analyzer.get_embed_layer().weight, analyzer.get_lm_head().weight, analyzer.get_lm_head().bias):
        if tensor is not None and id(tensor) not in memo:  # one tensor if they are tied
            memo[id(tensor)] = nn.Parameter(tensor[tokens.to(tensor.device)].to(_CPU, torch.float32), requires_grad=False)
    small = copy.deepcopy(model, memo).to(_CPU, torch.float32)
    parts = type(analyzer)(small)
    parts.get_embed_layer().num_embeddings = parts.get_lm_head().out_features = PROBE_TOKENS
    parts.get_embed_layer().padding_idx = None  # it may lie outside the vocabulary of the probe

    def logits() -> torch.Tensor:
        return small(input_ids=torch.arange(PROBE_TOKENS)[None], use_cache=False).logits.float()

    try:
        before = logits()
    except Exception as error:  # noqa: BLE001 - e.g. an attention kernel without a CPU path
        logger.warning("SpinQuant could not be checked on this model (%s: %s).", type(error).__name__, error)
        return None
    try:
        untrained = dataclasses.replace(config, spinquant_trainable=False, optimized_rotation_path=None)
        RotationTransform(untrained).apply(small, device=_CPU, checked=True)
        change = float((logits() - before).norm() / before.norm())
    except Exception as error:  # noqa: BLE001 - whatever it is, these rotations do not fit this model
        return f"its blocks cannot be rotated ({type(error).__name__}: {error})"
    if change <= TOLERANCE:
        return None
    return f"a model of its block{'s' if len(kept) > 1 else ''} {', '.join(map(str, kept))} changes its logits by {100 * change:.2g} % in float32"


def find_problem(
    model, analyzer: "ModelAnalyzer", config: "RotationConfig", scheme: str, device, disk_ctx=None, *, asked: bool = False
) -> str | None:
    """Why the rotation ``scheme`` (``global``, ``local`` or ``queries_keys``) should not be used on ``model``, or ``None``.

    It must be exact. Where that cannot be checked, because the original blocks do not run on the CPU, a rotation the
    user ``asked`` for goes on with a warning (the layout of the model is a known one); the default rotation does not.
    """
    from auto_quant.calibration.driver import _build_block_context, _capture_block_inputs

    tokens = [probe_tokens(analyzer)]
    try:
        first, args, kwargs = _capture_block_inputs(model, analyzer, tokens, PROBE_TOKENS, device, inps_device=_CPU)
        context = _build_block_context(model, analyzer, tokens, device, args, kwargs)
        check = {"global": global_problem, "local": local_problem, "queries_keys": qk_problem}[scheme]
        return check(analyzer, config, first, context, disk_ctx)
    except AutoQuantConfigurationError:
        raise
    except Exception as error:  # noqa: BLE001 - see above
        unchecked = f"it could not be checked ({type(error).__name__}: {error})"
        if not asked:
            return unchecked
        logger.warning("Rotating although %s.", unchecked)
        return None
