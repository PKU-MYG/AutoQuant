"""Input sites of ``mode=online_hadamard`` and their balanced channel scales.

Behind a full Hadamard transform every weight group and every input carries the average energy of all channels, so the
output error of quantizing the weights and that of quantizing the input are both proportional to

    (sum_j |W_j|^2 / s_j^2) * (sum_j E[x_j^2] s_j^2)

when channel ``j`` of the input is first multiplied by ``s_j`` (and column ``W_j`` divided by it). By Cauchy-Schwarz
the product is at least ``(sum_j |W_j| sqrt(E[x_j^2]))^2``, which ``s_j = (|W_j|^2 / E[x_j^2])^(1/4)`` reaches.
Without the scale a few massive channels set the error of all others.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn

#: Energies are floored at this share of their mean: a channel that calibration hardly excited gets no extreme scale.
_ENERGY_FLOOR = 1e-3
#: A site with fewer calibration tokens (an expert the router never picks) keeps the scale 1.
_MIN_TOKENS = 32


@dataclass
class HadamardSite:
    """One online Hadamard: ``owner.attr`` is the norm or linear that gets the wrapper."""

    name: str
    owner: nn.Module
    attr: str
    readers: dict[str, nn.Module]
    params: list[nn.Parameter] = field(default_factory=list)

    @property
    def module(self) -> nn.Module:
        return getattr(self.owner, self.attr)

    @property
    def is_norm(self) -> bool:
        return self.attr.endswith("layernorm")

    @property
    def weights(self) -> list[torch.Tensor]:
        """Everything that reads the transformed input, MoE routers without a Linear included."""
        return [linear.weight for linear in self.readers.values()] + self.params


def online_hadamard_sites(analyzer, block: nn.Module) -> list[HadamardSite]:
    """The norms (one transform for all their readers), the attention output projection and every ``down_proj``."""
    names = {id(module): name for name, module in block.named_modules()}
    named = lambda linears: {names[id(linear)]: linear for linear in linears}  # noqa: E731
    sites = [
        HadamardSite("input_layernorm", block, "input_layernorm", named(analyzer.get_attn_readers(block))),
        HadamardSite(
            "post_attention_layernorm", block, "post_attention_layernorm",
            named(analyzer._mlp_input_linears(block)), list(analyzer.get_router_params(block)),
        ),
    ]
    for owner, attr, linear in (*analyzer.get_attn_writer_owners(block), *analyzer.get_down_proj_owners(block)):
        name = f"{names[id(owner)]}.{attr}"
        sites.append(HadamardSite(name, owner, attr, {name: linear}))
    return sites


def balanced_scale(weight_energy: torch.Tensor, input_energy: torch.Tensor, tie=None) -> torch.Tensor:
    """``(|W_j|^2 / E[x_j^2])^(1/4)``, normalised to mean square 1.

    ``tie`` averages the energies of channels that have to share a scale: the best one under this constraint.
    Rounded to bfloat16 before the weights are divided by it: a wrapper cast to any dtype still cancels them exactly.
    """
    m, c = (e.double() + _ENERGY_FLOOR * e.double().mean() for e in (weight_energy, input_energy))
    if tie is not None:
        m, c = tie(m), tie(c)
    if not (m.min() > 0 and c.min() > 0):  # all-zero weight or input: nothing to balance
        return torch.ones_like(m, dtype=torch.bfloat16)
    scale = (m / c) ** 0.25
    return (scale / scale.square().mean().sqrt()).to(torch.bfloat16)


@torch.no_grad()
def compute_input_scales(model: nn.Module, batches, tied: bool = False) -> dict[str, torch.Tensor]:
    """Balanced scale of every online Hadamard of a full-precision ``model`` (experts unfused), from token batches.

    The readers of a norm share its scale. Each counts with unit energy times the share of tokens it sees, so the scale
    minimises the sum of their relative errors. Routers and gates stay in full precision and do not count.

    ``tied``: scales that the parameters of the model can hold (:mod:`.fuse_scales`, ``rotation.fuse_input_scales``).
    """
    from auto_quant.algorithms.transforms.rotation.fuse_scales import fold_target, require_support
    from auto_quant.calibration.driver import _skip
    from auto_quant.modeling.analyzer import ModelAnalyzer

    analyzer = ModelAnalyzer(model)
    if tied:
        require_support(analyzer)
    sites, targets = {}, {}
    for i, block in enumerate(analyzer.get_layers()):
        for site in online_hadamard_sites(analyzer, block):
            sites[f"{i}.{site.name}"] = site
            if tied:
                targets[f"{i}.{site.name}"] = fold_target(analyzer, block, site)
    energy: dict[str, torch.Tensor] = {}
    tokens: Counter = Counter()

    def see(key, _module, args, output=None):
        x = (args[0] if output is None else output).detach()
        x = x.reshape(-1, x.shape[-1]).float()
        tokens[key] += x.shape[0]
        energy[key] = energy.get(key, 0) + x.square().sum(0).double()

    def count(key, _module, args):
        tokens[key] += args[0].shape[:-1].numel()

    handles = []
    for key, site in sites.items():
        if not site.is_norm:
            handles.append(site.module.register_forward_pre_hook(partial(see, key)))
            continue
        handles.append(site.module.register_forward_hook(partial(see, key)))
        for name, linear in site.readers.items():
            handles.append(linear.register_forward_pre_hook(partial(count, f"{key}/{name}")))
    try:
        device = next(model.parameters()).device
        for batch in batches:
            model(input_ids=batch.to(device), use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()

    scales = {}
    for key, site in sites.items():
        width = site.weights[0].shape[1]
        if tokens[key] < _MIN_TOKENS:
            scales[key] = torch.ones(width, dtype=torch.bfloat16)
            continue
        wanted = torch.zeros(width, dtype=torch.float64)
        for name, linear in site.readers.items():
            if _skip(name, None):
                continue
            column = linear.weight.float().square().sum(0).double().cpu()
            share = tokens[f"{key}/{name}"] / tokens[key] if site.is_norm else 1.0
            wanted += share * column / column.sum().clamp_min(torch.finfo(torch.float64).tiny)
        target = targets.get(key)
        scales[key] = balanced_scale(wanted, energy[key].cpu() / tokens[key], None if target is None else target.tie)
        if target is not None and target.is_norm:
            scales[key] = target.representable(scales[key])
    return scales


def save_input_scales(scales: dict[str, torch.Tensor], path) -> None:
    from safetensors.torch import save_file

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file({key: scale.contiguous() for key, scale in scales.items()}, str(path), metadata={"format": "pt"})


def load_input_scales(path) -> dict[int, dict[str, torch.Tensor]] | None:
    """``{block index: {module name inside the block: scale}}`` of a scale file (``None`` without a path)."""
    if path is None:
        return None
    from safetensors.torch import load_file

    scales: dict[int, dict[str, torch.Tensor]] = {}
    for key, scale in load_file(str(path)).items():
        index, _, name = key.partition(".")
        scales.setdefault(int(index), {})[name] = scale
    return scales
