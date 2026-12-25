"""Input scales of ``mode=online_hadamard`` inside the parameters of the model (``rotation.fuse_input_scales``).

An input ``x`` that is multiplied by ``s`` before its Hadamard transform was written by some parameter just before, channel by
channel. Multiplying that parameter by ``s`` instead leaves a plain transform and no scale at run time:

=========================  ============================================  ===========================================
site                       computes its input as                         ``s`` goes into
=========================  ============================================  ===========================================
both norm outputs          ``g * rms(h)``                               the norm gains ``g``
every ``down_proj``        ``act(G h) * (U h)``                         the rows of ``up_proj``
``self_attn.o_proj``       ``[sigmoid(gate) *] softmax(..) (V h)``     the rows of ``v_proj``
``linear_attn.out_proj``   ``g * rms(a) * silu(z)``                     the gains ``g`` of ``linear_attn.norm``
=========================  ============================================  ===========================================

Attention heads that read the same value head, and all heads of a GatedDeltaNet, share the parameter: their scales have to
be equal (:func:`FoldTarget.tie`). A row of a quantized linear takes ``s`` in its step: the integer codes and zero points stay.

The scales are balanced on the original model, act during calibration like any others, and are moved when a finished block
is stored (:func:`fuse_block`).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from auto_quant.exceptions import AutoQuantConfigurationError

#: Models whose blocks compute what the table above says, checked in ``tests/test_fused_input_scales.py``.
SUPPORTED_MODELS = ("qwen3", "qwen3_5_moe", "qwen3_5_moe_text")
#: Largest relative difference between a stored gain and ``g * s``: float32 scales, not the rounding of the gain itself.
_GAIN_TOLERANCE = 1e-5


def innermost(module: nn.Module) -> nn.Module:
    """The norm or linear under the wrappers of rotation and activation quantization."""
    while isinstance(getattr(module, "module", None), nn.Module):
        module = module.module
    return module


@dataclass
class FoldTarget:
    """The parameter that writes the input channels of a site: its row ``(k, d)`` writes the channels ``(k, :, d)``."""

    module: nn.Module
    #: ``(groups, repeats, channels)``: the channels of the site, those along ``repeats`` share a row.
    layout: tuple[int, int, int]
    is_norm: bool

    def tie(self, values: torch.Tensor) -> torch.Tensor:
        """``values`` (one per channel of the site) averaged over the channels that share a row."""
        grouped = values.reshape(self.layout)
        return grouped.mean(1, keepdim=True).expand_as(grouped).reshape(-1)

    def rows(self, scale: torch.Tensor) -> torch.Tensor:
        """The factor of each row, from the scale of each channel."""
        grouped = scale.reshape(self.layout)
        if not torch.equal(grouped, grouped[:, :1].expand_as(grouped)):
            raise AutoQuantConfigurationError(
                "These input scales differ between attention heads that share a value head, so no parameter can hold them. "
                "Balance them with scripts/balance_input_scales.py --tied."
            )
        return grouped[:, 0].reshape(-1)

    def stored(self, gain: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """The weight of a norm with these gains; never a zero for a gain that is none."""
        from auto_quant.algorithms.transforms.rotation.transform import rms_norm_scale_style

        if rms_norm_scale_style(self.module) == "direct":
            return gain.to(dtype)
        weight = (gain - 1).to(dtype)
        # ``1 + weight`` has no fine steps next to 0: take the smallest gain there is.
        smallest = torch.tensor(torch.finfo(dtype).eps / 2 - 1, dtype=dtype, device=weight.device)
        return torch.where((weight == -1) & (gain > 0), smallest, weight)

    def representable(self, scale: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """The scale next to ``scale`` (tied) whose product with the gains can be stored in ``dtype``.

        Weights divided by it cancel the rounding of the gains. Without this a small gain of a zero-centred norm
        (``1 + weight``) would come out wrong by several percent.
        """
        from auto_quant.algorithms.transforms.rotation.transform import rms_norm_scale_style

        offset = 0 if rms_norm_scale_style(self.module) == "direct" else 1
        # The gains of a run in ``dtype``; a run in a wider type can store any product.
        gain = self.module.weight.detach().cpu().to(dtype).double() + offset
        factor = self.rows(scale).double().cpu()
        back = self.stored(gain * factor, dtype).double() + offset
        factor = torch.where((gain != 0) & (back != 0), back / gain, 1.0)
        groups, repeats, channels = self.layout
        return factor.view(groups, 1, channels).expand(self.layout).reshape(-1).float()


def fold_target(analyzer, block: nn.Module, site) -> FoldTarget:
    """Where the scale of ``site`` (:class:`~.input_scales.HadamardSite`) can go."""
    width = site.weights[0].shape[1]
    if site.is_norm:
        return FoldTarget(innermost(site.module), (1, 1, width), True)
    if hasattr(site.owner, "up_proj"):
        return FoldTarget(innermost(site.owner.up_proj), (1, 1, width), False)
    if site.attr == "out_proj":
        norm = innermost(site.owner.norm)
        channels = norm.weight.numel()
        return FoldTarget(norm, (1, width // channels, channels), True)
    values = innermost(site.owner.v_proj)
    channels = analyzer.head_dim
    groups = values.weight.shape[0] // channels
    return FoldTarget(values, (groups, width // (groups * channels), channels), False)


def require_support(analyzer) -> None:
    kind = getattr(analyzer.text_config, "model_type", None)
    if kind not in SUPPORTED_MODELS:
        raise NotImplementedError(
            f"rotation.fuse_input_scales knows the blocks of {', '.join(SUPPORTED_MODELS)}, not of {kind!r}. "
            "Without it the scales stay next to the weights."
        )


@torch.no_grad()
def check_scales(analyzer, block: nn.Module, scales: dict[str, torch.Tensor]) -> None:
    """Refuse, before anything is quantized, scales that :func:`fuse_block` could not move."""
    from auto_quant.algorithms.transforms.rotation.input_scales import online_hadamard_sites

    require_support(analyzer)
    for site in online_hadamard_sites(analyzer, block):
        target = fold_target(analyzer, block, site)
        factor = target.rows(scales[site.name])
        if target.is_norm:
            _scaled_norm(target, factor, site.name)


def _scaled_norm(target: FoldTarget, factor: torch.Tensor, name: str) -> torch.Tensor:
    from auto_quant.algorithms.transforms.rotation.transform import rms_norm_scale, rms_norm_scale_style

    weight = target.module.weight
    wanted = rms_norm_scale(target.module) * factor.to(weight.device).double()
    stored = target.stored(wanted, weight.dtype)
    got = stored.double() + (rms_norm_scale_style(target.module) != "direct")
    if ((got - wanted).abs() > _GAIN_TOLERANCE * wanted.abs()).any():
        raise AutoQuantConfigurationError(
            f"{name}: the norm cannot hold these input scales in {weight.dtype}. Balance them on this model with "
            "scripts/balance_input_scales.py --tied, which takes the rounding of its gains into account."
        )
    return stored


def _scaled_linear(linear: nn.Linear, factor: torch.Tensor, quantizer) -> None:
    from auto_quant.kernels.requant import _recover_w_int

    weight = linear.weight
    factor = factor.to(weight.device)
    if linear.bias is not None:
        linear.bias.data = (linear.bias.double() * factor).to(linear.bias.dtype)
    if quantizer is None or int(quantizer.bits) >= 16:
        weight.data = (weight.double() * factor.double()[:, None]).to(weight.dtype)
        return
    codes = _recover_w_int(weight.data, quantizer)
    scale = quantizer.scale
    scaled = scale.double() * factor.to(scale.device).double()[:, None]
    # A step that another rank solved arrives in float32 even if it is a bfloat16 number: round it as its owner does.
    if torch.equal(scale.to(weight.dtype).to(scale.dtype), scale):
        scaled = scaled.to(weight.dtype)
    quantizer.scale = scaled.to(scale.dtype)
    step, zero = quantizer.expanded_params(weight.shape[-1], device=weight.device)
    working = torch.promote_types(weight.dtype, torch.float32)
    # The same codes on the new grid, rounded once, as every reader of the quantizer computes them.
    weight.data = ((codes.to(working) - (0 if quantizer.sym else zero.to(working))) * step.to(working)).to(weight.dtype)


@torch.no_grad()
def fuse_block(analyzer, block: nn.Module, quantizer_of=None) -> int:
    """Move the input scales in the wrappers of ``block`` into its parameters; returns how many there were.

    ``quantizer_of(name)`` is the weight quantizer of the linear with that name in the block, or ``None``.
    The block computes the same function before and after, up to the rounding of the scaled weights.
    """
    from auto_quant.algorithms.transforms.rotation.input_scales import online_hadamard_sites
    from auto_quant.algorithms.transforms.rotation.online_hadamard import (
        HadamardInput,
        OnlineHadamardLinear,
        OnlineHadamardNorm,
    )

    names = {id(module): name.replace(".module", "") for name, module in block.named_modules()}
    work, wrappers = [], []
    for site in online_hadamard_sites(analyzer, block):
        wrapper = site.module
        while not isinstance(wrapper, (OnlineHadamardLinear, OnlineHadamardNorm)):
            wrapper = getattr(wrapper, "module", None)
            if wrapper is None:
                raise RuntimeError(f"{site.name} has lost its online Hadamard: its input scale would be dropped")
        scale = wrapper.scale if site.is_norm else wrapper.transform.scale
        if scale is None:
            continue
        target = fold_target(analyzer, block, site)
        factor = target.rows(scale)
        work.append((target, factor, _scaled_norm(target, factor, site.name) if target.is_norm else None))
        wrappers.append(wrapper)
    # Everything was accepted: from here on the block changes.
    for target, factor, stored in work:
        if target.is_norm:
            target.module.weight.data = stored
        else:
            _scaled_linear(target.module, factor, quantizer_of and quantizer_of(names[id(target.module)]))
    plain = HadamardInput()  # shared: an MoE block runs it for all experts at once
    for wrapper in wrappers:
        if isinstance(wrapper, OnlineHadamardNorm):
            wrapper.scale = None
        else:
            wrapper.transform = plain
    return len(work)


def fuse_model(model: nn.Module) -> int:
    """:func:`fuse_block` for the blocks of a model that still hold scales (one that was rotated but not quantized)."""
    from auto_quant.modeling.analyzer import ModelAnalyzer

    analyzer = ModelAnalyzer(model)
    return sum(fuse_block(analyzer, block) for block in analyzer.get_layers())


def site_record(scales: dict[int, dict[str, torch.Tensor]]) -> dict:
    """``{site: {"width", "layers"}}`` of a model, its routed experts as one site: what an engine has to transform."""
    import re

    record: dict[str, dict] = {}
    for sites in scales.values():
        widths = {re.sub(r"\.experts\.\d+\.", ".experts.", name): scale.numel() for name, scale in sites.items()}
        for name, width in widths.items():
            entry = record.setdefault(name, {"width": width, "layers": 0})
            if entry["width"] != width:
                raise ValueError(f"{name} has {width} channels in one block and {entry['width']} in another")
            entry["layers"] += 1
    return dict(sorted(record.items()))
