"""QuaRot / SpinQuant rotation.

Fuses RMSNorm scales into the following linears and rotates the weights of
RMSNorm causal LMs (Llama / Qwen2 / Qwen3.5 / Gemma-family dense and MoE).
Applied to the FP model *before* quantization. The transform is
output-preserving in full precision (all rotations cancel) and improves the
quantizability of the weights.

The default ``mode='quarot'`` follows the published method (https://github.com/spcl/QuaRot):

* R1, a random Hadamard matrix on the residual stream, folded into the weights
  that read and write it;
* R2, one per block and the same for each of its heads, between ``v_proj`` and
  ``o_proj``, folded into the two. An output gate rules it out;
* across the heads, a Hadamard matrix in front of ``o_proj``: one half in the
  weight, the other an online transform of its input. With R2 it is the full
  Hadamard matrix of that input;
* R4, a Hadamard matrix in front of ``down_proj``, half in the weight, half online;
* R3, on queries and keys behind the position embedding, online and only for a
  quantized K cache (:mod:`auto_quant.algorithms.quantization.key_cache`).

It differs from the published code in two choices that change no function: R2 has
random signs like R1, and the mean of the embeddings stays where it is.
"""

from __future__ import annotations

import dataclasses
import inspect
import logging
import re
from typing import TYPE_CHECKING, Literal, Optional

from auto_quant.algorithms.transforms.rotation.config import RotationConfig, check_mode
from auto_quant.exceptions import AutoQuantConfigurationError

if TYPE_CHECKING:
    import torch

logger = logging.getLogger("auto_quant")

# RMSNorm scale semantics:
#   * ``direct``    — Llama / Qwen2 / Qwen3:     y = RMS(x) * weight          (identity: weight=1)
#   * ``unit_plus`` — Qwen3.5 / Gemma-family:    y = RMS(x) * (1 + weight)    (identity: weight=0)
RmsNormScaleStyle = Literal["direct", "unit_plus"]

# Class-name substrings that are known to use ``(1 + weight)`` (checked case-insensitively).
# Source inspection is preferred; this is the fallback when ``forward`` is not readable.
_UNIT_PLUS_RMSNORM_NAME_HINTS = (
    "qwen3_5",
    "qwen3.5",
    "qwen3next",
    "gemma",  # Gemma / VaultGemma / RecurrentGemma / T5Gemma / ...
)


def _resolve_device(model, device):
    import torch

    if device is not None:
        return torch.device(device)
    return next(model.parameters()).device


def rms_norm_scale_style(layernorm) -> RmsNormScaleStyle:
    """Detect whether ``layernorm`` applies ``weight`` or ``(1 + weight)``.

    Multi-model rotation needs this: folding the wrong scale into the following
    Linear silently destroys FP equivalence (observed as PPL exploding to 1e7+
    on Qwen3.5 when Llama-style fuse was used).
    """
    # 1) Prefer reading the forward body (works for HF modules and local copies).
    try:
        src = inspect.getsource(layernorm.forward)
    except (OSError, TypeError):
        src = ""
    if src:
        # Match ``(1.0 + self.weight...)`` / ``(1 + self.weight...)`` as used by
        # Qwen3.5 / Gemma; avoid matching unrelated ``1 +`` arithmetic.
        if re.search(r"\(\s*1(?:\.0)?\s*\+\s*self\.weight", src):
            return "unit_plus"
        if re.search(r"self\.weight\s*\*\s*|^\s*return\s+self\.weight\s*\*", src, re.M):
            return "direct"

    # 2) Class-name fallback for torchscript / C++ / hub kernels without source.
    name = layernorm.__class__.__name__.lower()
    if any(h in name for h in _UNIT_PLUS_RMSNORM_NAME_HINTS):
        return "unit_plus"
    return "direct"


def rms_norm_scale(layernorm) -> "torch.Tensor":
    """Per-channel multiplicative scale applied *after* unit RMSNorm."""
    w = layernorm.weight.double()
    if rms_norm_scale_style(layernorm) == "unit_plus":
        return 1.0 + w
    return w


def _reset_rms_norm_to_identity(layernorm) -> None:
    """Reset the norm parameter so its post-RMS scale becomes 1 everywhere."""
    if rms_norm_scale_style(layernorm) == "unit_plus":
        layernorm.weight.data.zero_()  # 1 + 0 = 1
    else:
        layernorm.weight.data.fill_(1.0)


def _fuse_ln_into_weight(layernorm, weight) -> None:
    """Fold the RMSNorm scale into a following weight (Linear.weight or bare Parameter).

    ``weight`` reads the residual as ``x @ weightᵀ`` (rows = out features, cols =
    hidden), so scaling columns by the norm's per-channel scale is exact.  Does NOT
    reset the norm scale -- the caller resets it once *after* every reader is fused.
    """
    dtype = weight.dtype
    weight.data = (weight.data.double() * rms_norm_scale(layernorm)).to(dtype)


def _fuse_ln_linears(layernorm, linears, params=()) -> None:
    """Fuse a norm's scale/bias into all of its readers, then reset to identity.

    ``linears`` are ``nn.Linear`` readers; ``params`` are bare ``nn.Parameter``
    readers (e.g. an MoE router weight).  Every reader of this norm MUST be passed
    so no scale is lost when the norm parameter is reset.
    """
    import torch

    # Materialize once -- callers may pass generators.
    linears = list(linears)
    params = list(params)
    scale = rms_norm_scale(layernorm)
    style = rms_norm_scale_style(layernorm)
    logger.debug(
        "Fusing %s RMSNorm (%s) into %d Linear + %d Parameter readers.",
        layernorm.__class__.__name__, style, len(linears), len(params),
    )

    for linear in linears:
        dtype = linear.weight.dtype
        W_ = linear.weight.data.double()
        linear.weight.data = (W_ * scale).to(dtype)
        if getattr(layernorm, "bias", None) is not None:
            if linear.bias is None:
                linear.bias = torch.nn.Parameter(
                    torch.zeros(linear.out_features, dtype=torch.float64)
                )
            linear.bias.data = linear.bias.data.double() + torch.matmul(
                W_, layernorm.bias.double()
            )
            linear.bias.data = linear.bias.data.to(dtype)
    for param in params:
        _fuse_ln_into_weight(layernorm, param)
    _reset_rms_norm_to_identity(layernorm)


def _fuse_layer_norms(analyzer) -> None:
    for block in analyzer.get_layers():
        input_ln, post_ln = analyzer.get_layernorms(block)
        attn_readers = analyzer.get_attn_readers(block)
        mlp_readers = analyzer._mlp_input_linears(block)
        router_params = analyzer.get_router_params(block)
        # input_layernorm feeds the attention readers (q/k/v or GatedDeltaNet
        # in_proj_*).  Only fuse+reset when we actually found its readers, so a
        # missing/heterogeneous layout never silently zeroes the norm scale.
        if input_ln is not None and attn_readers:
            _fuse_ln_linears(input_ln, attn_readers)
        # post_attention_layernorm feeds every MLP/MoE reader: router (Linear or
        # bare Parameter), expert gate/up, shared expert, shared_expert_gate.
        if post_ln is not None and (mlp_readers or router_params):
            _fuse_ln_linears(post_ln, mlp_readers, params=router_params)
    _fuse_ln_linears(analyzer.get_norm_before_head(), [analyzer.get_lm_head()])


#: Rows rotated together. An embedding and its product in float64 at once took
#: 9.3 GiB on Qwen3-8B, more than anything after it.
_ROTATE_ROWS = 16384


def _compact(R1):
    """``R1``, or only its signs where the fast Hadamard product applies (:func:`times_random_hadamard`)."""
    from auto_quant.algorithms.transforms.rotation.hadamard import random_hadamard_signs

    signs = random_hadamard_signs(R1)
    return R1 if signs is None else signs


def _times_r1(X, R1, *, output=False):
    """``X @ R1``, with ``output`` ``R1.T @ X``, in float64; ``R1`` is the matrix or its signs (:func:`_compact`)."""
    from auto_quant.algorithms.transforms.rotation.hadamard import times_random_hadamard

    X = X.double()
    if R1.ndim == 2:
        return R1.T @ X if output else X @ R1
    return times_random_hadamard(X.t(), R1).t() if output else times_random_hadamard(X, R1)


def _rotated_input(weight, R1):
    """``weight @ R1`` computed in float64, rounded to the dtype of ``weight``."""
    if weight.shape[0] <= _ROTATE_ROWS:
        return _times_r1(weight, R1).to(weight.dtype)
    rotated = weight.new_empty(weight.shape)
    for out, rows in zip(rotated.split(_ROTATE_ROWS), weight.split(_ROTATE_ROWS)):
        out.copy_(_times_r1(rows, R1).to(weight.dtype))
    return rotated


def _rotate_in_place_input(W, R1) -> None:
    W.weight.data = _rotated_input(W.weight.data, R1)


def _rotate_param_input(param, R1) -> None:
    """R1-rotate a bare residual-reading Parameter (e.g. an MoE router weight)."""
    param.data = _rotated_input(param.data, R1)


def _rotate_in_place_output(W, R1) -> None:
    dtype = W.weight.dtype
    W.weight.data = _times_r1(W.weight.data, R1, output=True).to(dtype).contiguous()
    if W.bias is not None:
        W.bias.data = _times_r1(W.bias.data, R1, output=True).to(dtype)


#: Linears of a vision tower whose output enters the residual stream of the text model (names of Qwen2-VL to Qwen3.5).
_VISION_WRITER = re.compile(r"(?:^|\.)visual\.(?:merger|deepstack_merger_list\.\d+)\.(?:linear_fc2|mlp\.2)\.(?:weight|bias)$")
#: Parts of a multimodal model that turn pictures or sound into vectors for the text model, by the name of the part.
_TOWER = re.compile(r"(?:^|_)(?:visual|vision|image|video|audio|speech|multi_?modal|mm)(?:_|$)")


def towers(names) -> dict[str, bool]:
    """The towers the tensors ``names`` belong to, and whether :func:`rotated_vision_writers` knows their last linear."""
    found: dict[str, bool] = {}
    for name in names:
        parts = name.split(".")
        depth = next((i for i, part in enumerate(parts) if _TOWER.search(part)), None)
        if depth is not None:
            tower = ".".join(parts[: depth + 1])
            found[tower] = found.get(tower, False) or _VISION_WRITER.search(name) is not None
    return found


def rotated_vision_writers(names, load, R1) -> dict:
    """The vision-tower tensors among ``names`` that write into the residual stream, as ``R1.T @ W``.

    Image features replace token embeddings, so they have to be rotated like them. A text-only model class never
    holds the vision tower: its export takes these tensors from the source checkpoint, where they are still in the
    original basis.
    """
    writers = {name: load(name) for name in names if _VISION_WRITER.search(name)}
    return {name: _times_r1(w, R1, output=True).to(w.dtype).contiguous() for name, w in writers.items()}


def _rotate_vision_writers_(model, R1, device) -> None:
    """In-place :func:`rotated_vision_writers` for a model that holds its vision tower."""
    for name, module in model.named_modules():
        if _VISION_WRITER.search(f"{name}.weight"):
            _staged(module, device, lambda m=module: _rotate_in_place_output(m, R1.to(device)))


def _staged(module, device, fn) -> None:
    """Run ``fn`` with ``module`` on ``device``, then return it to its home device.

    The model may be CPU-resident (multi-GPU / offload can't fit a large model in
    one GPU), so a module is moved to the compute device only for its rotation.
    """
    home = next(module.parameters()).device
    if home != device:
        module.to(device)
    fn()
    if home != device:
        module.to(home)


def _untie_head(analyzer) -> None:
    """Give ``lm_head`` a weight of its own if it shares the one of the embeddings, and let the configuration say so."""
    import torch

    if analyzer.tie_word_embeddings:
        head = analyzer.get_lm_head()
        head.weight = torch.nn.Parameter(head.weight.data.clone())
        for config in (analyzer.model.config, analyzer.text_config):
            config.tie_word_embeddings = False
        logger.info("Untied lm_head from embeddings to enable rotation.")


def available_rotation(analyzer, config: RotationConfig) -> RotationConfig:
    """``config`` as this model can have it: without the online transforms that need a Hadamard matrix there is none of.

    The rest of the rotation does not depend on them, so it stays, with a warning. A ``required`` rotation has R4 or
    fails; the transform across the heads is for the models whose number of heads allows it.
    """
    from auto_quant.algorithms.transforms.rotation.hadamard import has_hadamard, is_pow2

    config = dataclasses.replace(config)  # settles switches that were assigned after construction
    layers, down, heads = analyzer.get_layers(), config.online_compensation, config.mixes_heads
    tied = analyzer.tie_word_embeddings
    applied = {
        "scheme": "global",
        "r1": not (tied and config.tie_gating),
        "r2": bool(config.rotate_attention and is_pow2(analyzer.head_dim)) and any(map(analyzer.rotates_values, layers)),
        "untied_head": tied and not config.tie_gating,
    }
    if down:
        widths = {module.weight.shape[-1] for block in layers for module in analyzer.get_down_projs(block)}
        if missing := sorted(width for width in widths if not has_hadamard(width)):
            problem = f"no Hadamard matrix is known for the input of down_proj ({', '.join(map(str, missing))} features)"
            if config.required:
                raise AutoQuantConfigurationError(
                    f"rotation.online_compensation, the R4 of QuaRot, is not available for this model: {problem}. "
                    "--no-online-compensation (rotation.online_compensation=false) rotates it without."
                )
            logger.warning("Rotating WITHOUT R4, which is on by default: %s.", problem)
            down = False
    if heads:
        found = {
            (count, module.weight.shape[-1])
            for block in layers for _, _, module, count in analyzer.get_attn_head_outputs(block)
        }
        if missing := sorted(pair for pair in found if pair[1] % pair[0] or not has_hadamard(pair[0])):
            logger.warning(
                "Rotating without the Hadamard transform across the attention heads: there is none for %s.",
                ", ".join(f"{count} heads ({width} features)" for count, width in missing),
            )
        heads = bool(found) and not missing
    config = dataclasses.replace(config, online_compensation=down, cross_head_hadamard=heads)
    config.applied = applied
    return config


def describe_rotation(config: RotationConfig, k_bits: int = 16) -> str:
    """One line on what a run applies, given what :func:`available_rotation` returned."""
    parts = {
        "R1 (residual stream)": config.applied["r1"],
        "R2 (values, per head)": config.applied["r2"],
        "R3 (queries and keys)": config.qk_hadamard if k_bits < 16 else None,
        "R4 (down_proj)": config.online_compensation,
        "across the attention heads (o_proj)": config.cross_head_hadamard,
    }
    said = {True: "on", False: "off", None: "not needed without K cache quantization"}
    head = "; lm_head gets a weight of its own, since R1 cannot act on tied embeddings" if config.applied["untied_head"] else ""
    return ", ".join(f"{name} {said[state]}" for name, state in parts.items()) + head


def _rotate_attention_outputs(o_proj, outputs, R2, head_dim) -> None:
    """The input side of the attention output projections: R2 (``None``: without) in ``o_proj``, the Hadamard matrix
    across the heads in ``outputs``, given as ``[(projection, heads)]``."""
    from auto_quant.algorithms.transforms.rotation.hadamard import apply_exact_had_to_linear, rotate_head_inputs

    for projection, heads in outputs:
        rotate_head_inputs(projection, heads, R2 if projection is o_proj else None)
    if R2 is not None and not any(projection is o_proj for projection, _ in outputs):
        apply_exact_had_to_linear(o_proj, had_dim=head_dim, output=False, R2=R2)


def draw_rotations(analyzer, config: RotationConfig):
    """``(R1, [R2 of every block])`` in float64 on the CPU, with ``None`` for a block whose values cannot be rotated.

    Every way to run a model takes its matrices from here, so that one seed means one rotation: R1 is drawn first, also
    where it is not applied, then an R2 for each block that gets one, in the order of the blocks. The draws come from the
    CPU generator and depend neither on the device that applies them nor on whether the weights are there already.
    """
    import torch

    from auto_quant.algorithms.transforms.rotation.hadamard import is_pow2, random_hadamard_matrix

    learned, cpu = None, torch.device("cpu")
    if config.optimized_rotation_path is not None:
        learned = torch.load(config.optimized_rotation_path, map_location="cpu")

    def matrix(name: str, size: int):
        drawn = random_hadamard_matrix(size, cpu) if learned is None else learned[name]
        return drawn.to(device=cpu, dtype=torch.float64)

    R1 = matrix("R1", analyzer.hidden_size)
    possible = config.rotate_attention and is_pow2(analyzer.head_dim)
    return R1, [
        # See rotates_values for why an output gate rules R2 out.
        matrix(f"model.layers.{idx}.self_attn.R2", analyzer.head_dim) if possible and analyzer.rotates_values(block) else None
        for idx, block in enumerate(analyzer.get_layers())
    ]


def _rotate_model(
    analyzer,
    config: RotationConfig,
    device,
    *,
    skip_r1: bool = False,
    compute_devices=None,
):
    """Rotate every block (and embed/head unless ``skip_r1``); returns R1 (fp64, CPU)."""
    import threading

    import torch

    from auto_quant.algorithms.transforms.rotation.hadamard import apply_exact_had_to_linear

    head_dim = analyzer.head_dim
    # Every matrix is drawn before the first is applied, so the parallel apply
    # below is bit-identical to the single-GPU path.
    R1_cpu, R2s = draw_rotations(analyzer, config)
    R1_apply = R1_cpu if skip_r1 else _compact(R1_cpu)

    # Single-threaded: resolve each block's module references. All analyzer
    # traversal + RNG happens before the parallel workers below, which stay
    # pure tensor math (no shared analyzer state, no RNG touched from threads).
    plans = []
    for block, R2_cpu in zip(analyzer.get_layers(), R2s):
        plans.append(
            {
                "block": block,
                # Residual readers (rotate input by R1): attention q/k/v OR
                # linear-attn in_proj_*, and every MLP/MoE reader (expert gate/up,
                # shared, gates).  Bare-Parameter routers (Qwen3.5 TopKRouter.weight)
                # read the residual too and must be rotated.
                "input_mods": [] if skip_r1 else [m for grp in analyzer.get_input_module_groups(block) for m in grp],
                "router_params": [] if skip_r1 else list(analyzer.get_router_params(block)),
                # Residual writers (rotate output by R1): attention o_proj/out_proj
                # and every down projection (dense or per-expert + shared).
                "output_mods": [] if skip_r1 else [m for grp in analyzer.get_output_module_groups(block) for m in grp],
                # down_proj input-side exact Hadamard (matched by the online
                # wrapper); one per expert (+ shared) on MoE blocks.
                "down_projs": list(analyzer.get_down_projs(block)) if config.online_compensation else [],
                "v_proj": analyzer.get_v_proj(block),
                "o_proj": analyzer.get_o_proj(block),
                "R2_cpu": R2_cpu,
                # Attention output projections whose input is mixed across the
                # heads, undone by an online wrapper as well.
                "head_outputs": [
                    (module, heads) for _, _, module, heads in analyzer.get_attn_head_outputs(block)
                ] if config.mixes_heads else [],
            }
        )

    def _apply_one(plan, dev, R1_dev) -> None:
        for W in plan["input_mods"]:
            _rotate_in_place_input(W, R1_dev)
        for param in plan["router_params"]:
            _rotate_param_input(param, R1_dev)
        for W in plan["output_mods"]:
            _rotate_in_place_output(W, R1_dev)
        for down in plan["down_projs"]:
            apply_exact_had_to_linear(down, had_dim=-1, output=False)
        R2 = None if plan["R2_cpu"] is None else plan["R2_cpu"].to(dev)
        if R2 is not None:
            apply_exact_had_to_linear(plan["v_proj"], had_dim=head_dim, output=True, R2=R2)
        _rotate_attention_outputs(plan["o_proj"], plan["head_outputs"], R2, head_dim)

    # Pre-block R1 rotation of the (large) embedding + head, staged on ``device``.
    if not skip_r1:
        R1_primary = R1_apply.to(device)
        if config.rotate_embeddings:
            emb = analyzer.get_embed_layer()
            _staged(emb, device, lambda: _rotate_in_place_input(emb, R1_primary))
        if config.rotate_head:
            head = analyzer.get_lm_head()
            _staged(head, device, lambda: _rotate_in_place_input(head, R1_primary))

    gpus = [torch.device(d) for d in (compute_devices or []) if torch.device(d).type == "cuda"]

    if len(gpus) <= 1:
        # Single-GPU (or CPU): stage each block on ``device`` in turn.
        R1_dev = R1_apply.to(device)
        for plan in plans:
            _staged(plan["block"], device, lambda p=plan: _apply_one(p, device, R1_dev))
        return R1_cpu

    # Multi-GPU: one worker thread per GPU, blocks assigned round-robin. Each
    # block is rotated on its GPU independently (weights mutated in place; R1/R2
    # are read-only per device) then returned to its home device. PyTorch releases
    # the GIL during CUDA copies/kernels, so the GPUs run concurrently.
    logger.info("Rotating %d blocks across %d GPUs: %s", len(plans), len(gpus), [str(g) for g in gpus])
    R1_by_dev = {g: R1_apply.to(g) for g in gpus}
    k = len(gpus)
    errors: list = []

    def _worker(t: int) -> None:
        g = gpus[t]
        try:
            with torch.cuda.device(g), torch.no_grad():
                for i in range(t, len(plans), k):
                    _staged(plans[i]["block"], g, lambda i=i, g=g: _apply_one(plans[i], g, R1_by_dev[g]))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(t,), daemon=True) for t in range(k)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]
    return R1_cpu


def _rotate_mtp_head(model, config: RotationConfig, R1, head_scale, device) -> None:
    """Adapt a Qwen3.5 MTP head to the R1 / final-norm fusion of the main model."""
    from auto_quant.modeling.qwen35_mtp import rotate_qwen35_mtp

    rotate_qwen35_mtp(
        model,
        head_rotation=R1 if config.rotate_head else None,
        head_scale=head_scale,
        embed_rotation=R1 if config.rotate_embeddings else None,
        device=device,
    )


def _wrap_online_hadamard(analyzer, *, down_proj: bool, cross_head: bool) -> int:
    return sum(
        _wrap_block_online_hadamard(analyzer, block, down_proj=down_proj, cross_head=cross_head)
        for block in analyzer.get_layers()
    )


def _wrap_block_online_hadamard(analyzer, block, *, down_proj: bool, cross_head: bool) -> int:
    """Put the online halves of the rotations in front of the linears of a block that hold the other half.

    ``down_proj``: R4, at the down projection of a dense MLP, or at those of the experts and the shared expert of an MoE.
    They share one transform, which lets an MoE block run it for all experts at once. ``cross_head``: across the
    attention heads, at the output projection.
    """
    from auto_quant.algorithms.transforms.rotation.online_hadamard import (
        HadamardInput,
        OnlineHadamardLinear,
    )

    count, transform = 0, HadamardInput()
    sites = [(*owned, transform) for owned in analyzer.get_down_proj_owners(block)] if down_proj else []
    if cross_head:
        for owner, attr, linear, heads in analyzer.get_attn_head_outputs(block):
            sites.append((owner, attr, linear, HadamardInput(heads=heads)))
    for owner, attr, linear, transform in sites:
        if not isinstance(linear, OnlineHadamardLinear):
            setattr(owner, attr, OnlineHadamardLinear(linear, transform))
            count += 1
    return count


def wrap_online_hadamard_for_inference(
    model: "torch.nn.Module", *, down_proj: Optional[bool] = None, cross_head: Optional[bool] = None
) -> int:
    """Put the online Hadamard transforms back after loading a rotated checkpoint; returns their number.

    A checkpoint holds standard Linear / fused-expert weights. After
    unfuse, call this so the Hadamard matrices in the weights are cancelled at runtime:
    ``down_proj`` (R4) and ``cross_head`` (in front of the attention output projection)
    as ``rotation.online_compensation`` and ``rotation.cross_head_hadamard`` of the checkpoint
    say. Left out, they are what :func:`unwrap_online_hadamard_for_export` took off ``model``, those of the rotation that
    was applied to it in this process, or what the mark in its ``config.json`` says; a checkpoint without the mark is older
    than ``cross_head`` and has R4. A linear that has its transform keeps it: a model is never transformed twice, and one
    that was only exported still has them all.
    """
    from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear
    from auto_quant.algorithms.transforms.rotation.record import ONLINE_HADAMARD_METHOD, hadamard_sites, loaded_mark
    from auto_quant.modeling.analyzer import ModelAnalyzer
    from auto_quant.modeling.moe_unfuse import require_unfused_experts

    marker = loaded_mark(model)
    if marker is not None and marker["quant_method"] != ONLINE_HADAMARD_METHOD:
        raise AutoQuantConfigurationError(
            f"This checkpoint has other online transforms than QuaRot's ({marker['quant_method']}). "
            "eval.model_loader.restore_inference_wrappers finds out which."
        )
    require_unfused_experts(model, "The online Hadamard")
    if down_proj is None and cross_head is None and any(isinstance(m, OnlineHadamardLinear) for m in model.modules()):
        return 0  # it still has them
    known, applied = getattr(model, "_exported_hadamard", None), getattr(model, "_applied_rotation", None)
    if known is None and applied is not None:
        known = {"down_proj": applied.online_compensation, "cross_head": applied.mixes_heads}
    known = known or (marker and hadamard_sites(marker.get("rotation"))) or {"down_proj": True, "cross_head": False}
    return _wrap_online_hadamard(
        ModelAnalyzer(model),
        down_proj=known["down_proj"] if down_proj is None else bool(down_proj),
        cross_head=known["cross_head"] if cross_head is None else bool(cross_head),
    )


def unwrap_online_hadamard_for_export(model: "torch.nn.Module") -> int:
    """Replace ``OnlineHadamardLinear`` wrappers with the inner ``nn.Linear``, for good.

    The model computes something else until :func:`wrap_online_hadamard_for_inference`, which finds out here what to
    put back. ``export_model`` does without: it takes the wrappers off only while it writes
    (:func:`auto_quant.export.exporter.plain_linears`).
    """
    from auto_quant.algorithms.transforms.rotation.local import OUTPUT_HOOK
    from auto_quant.algorithms.transforms.rotation.online_hadamard import (
        OnlineHadamardLinear,
    )

    count, found = 0, {"down_proj": False, "cross_head": False}
    for module in model.modules():
        if (handle := module.__dict__.pop(OUTPUT_HOOK, None)) is not None:
            handle.remove()
        for name, child in list(module.named_children()):
            if isinstance(child, OnlineHadamardLinear):
                setattr(module, name, child.module)
                found["down_proj" if child.transform.heads is None else "cross_head"] = True
                count += 1
    if count:
        model._exported_hadamard = found
    return count


def online_hadamard_sites(model: "torch.nn.Module") -> dict[str, bool]:
    """Which of QuaRot's online transforms the weights of ``model`` need, told by the model (:func:`.record.hadamard_sites`).

    They are in front of its linears. If there are none, :func:`unwrap_online_hadamard_for_export` took them away, or the
    model was loaded without them from a checkpoint whose ``config.json`` names them, or it needs none.
    """
    from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear
    from auto_quant.algorithms.transforms.rotation.record import hadamard_sites, loaded_mark
    from auto_quant.modeling.analyzer import ModelAnalyzer

    transforms = [module.transform for module in model.modules() if isinstance(module, OnlineHadamardLinear)]
    if not transforms:
        marker = loaded_mark(model) or {"rotation": {"enabled": False}}
        return dict(getattr(model, "_exported_hadamard", None) or hadamard_sites(marker.get("rotation")))
    if any(transform.scale is not None or transform.shift is not None for transform in transforms):
        raise AutoQuantConfigurationError(
            "The model has scaled online transforms, but not the LocalRotation they belong to: nothing could store them."
        )
    analyzer = ModelAnalyzer(model)
    layers = analyzer.get_layers()
    places = {
        "down_proj": sum(len(analyzer.get_down_proj_owners(block)) for block in layers),
        "cross_head": sum(len(analyzer.get_attn_head_outputs(block)) for block in layers),
    }
    heads = sum(transform.heads is not None for transform in transforms)
    found = {"down_proj": len(transforms) - heads, "cross_head": heads}
    for site, count in found.items():
        if count not in (0, places[site]):
            raise AutoQuantConfigurationError(
                f"Only {count} of {places[site]} linears have the online Hadamard transform of rotation."
                f"{'online_compensation' if site == 'down_proj' else 'cross_head_hadamard'}: no checkpoint can say which."
            )
    return {site: count > 0 for site, count in found.items()}


def refuse_second_rotation(model: "torch.nn.Module") -> None:
    """No rotation on top of online transforms: a linear would get two of them, of which a checkpoint could name one.

    A rotation that is folded into the weights is no obstacle.
    """
    from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear

    applied, spinquant = getattr(model, "_applied_rotation", None), getattr(model, "_spinquant_config", None)
    if (
        getattr(model, "_local_rotation", None) is not None
        or applied is not None and applied.needs_runtime_hadamard
        or any(getattr(spinquant, part, False) for part in ("r3", "r4", "online_r1_rotation"))
        or any(isinstance(module, OnlineHadamardLinear) for module in model.modules())
    ):
        raise AutoQuantConfigurationError(
            "This model has online rotations already. Start from the original model, or quantize it with the rotation it "
            "has: rotation.enabled=false (--no-rotate)."
        )


def _fuse_block_layer_norms(analyzer, block) -> None:
    input_ln, post_ln = analyzer.get_layernorms(block)
    attn_readers = analyzer.get_attn_readers(block)
    mlp_readers = analyzer._mlp_input_linears(block)
    router_params = analyzer.get_router_params(block)
    if input_ln is not None and attn_readers:
        _fuse_ln_linears(input_ln, attn_readers)
    if post_ln is not None and (mlp_readers or router_params):
        _fuse_ln_linears(post_ln, mlp_readers, params=router_params)


class StreamingRotation:
    """Hadamard rotation compatible with disk-layerwise streaming.

    Builds global R1 / per-block R2 up front (seeded, identical across DP ranks),
    applies embed/head + final-norm fuse once, then fuses+rotates each block
    immediately after it is hydrated from the source checkpoint.
    """

    def __init__(self, analyzer, config: RotationConfig, *, seed: int = 0):
        import torch

        self.config = config
        self.analyzer = analyzer
        self.skip_r1 = bool(config.tie_gating and analyzer.tie_word_embeddings)
        self.head_dim = analyzer.head_dim
        self.rotate_down, self.mix_heads = config.online_compensation, config.mixes_heads
        self._non_block_done = False
        self._rotated_blocks: set[int] = set()

        # Seed so every DP rank draws the same matrices without broadcasting.
        rng_state = torch.random.get_rng_state()
        torch.manual_seed(seed)
        try:
            self.R1, self.R2s = draw_rotations(analyzer, config)
        finally:
            torch.random.set_rng_state(rng_state)
        self._R1_apply = self.R1 if self.skip_r1 else _compact(self.R1)

    def differs_from_earlier_releases(self) -> bool:
        """Whether earlier releases gave the values of this model other matrices when its blocks were read from disk.

        They went by ``layer_types``: attention with a sliding window got no R2, and the blocks behind it got other
        matrices than from the same seed in memory. The result was a valid rotation, but not this one.
        """
        text = self.analyzer.text_config
        types, gated = getattr(text, "layer_types", None) or [], bool(getattr(text, "attn_output_gate", False))
        now = [R2 is not None for R2 in self.R2s]
        if not any(now):
            return False
        before = [not gated and (i >= len(types) or str(types[i]) == "full_attention") for i in range(len(now))]
        return any(new and (not old or sum(now[:i]) != sum(before[:i])) for i, (new, old) in enumerate(zip(now, before)))

    def apply_non_block(self, device) -> None:
        """Fuse final norm into lm_head, R1-rotate embed / head and adapt an MTP head (once)."""
        import torch

        if self._non_block_done:
            return
        analyzer = self.analyzer
        config = self.config
        with torch.no_grad():
            if self.skip_r1:
                logger.info(
                    "Streaming rotation (tie-gating): skipping LN fusion + R1 on "
                    "embed/head; per-block R2 + online Hadamard transforms only."
                )
            else:
                _untie_head(analyzer)
                head_scale = None
                if config.fuse_layer_norms:
                    norm = analyzer.get_norm_before_head()
                    head_scale = rms_norm_scale(norm).clone()
                    _fuse_ln_linears(norm, [analyzer.get_lm_head()])
                R1 = self._R1_apply.to(device)
                if config.rotate_embeddings:
                    emb = analyzer.get_embed_layer()
                    _staged(emb, device, lambda: _rotate_in_place_input(emb, R1))
                if config.rotate_head:
                    head = analyzer.get_lm_head()
                    _staged(head, device, lambda: _rotate_in_place_input(head, R1))
                _rotate_mtp_head(analyzer.model, config, self.R1, head_scale, device)
                _rotate_vision_writers_(analyzer.model, R1, device)
        self._non_block_done = True
        logger.info(
            "Streaming rotation: non-block transform done (skip_r1=%s, online: down_proj=%s, across heads=%s).",
            self.skip_r1, self.rotate_down, self.mix_heads,
        )

    def has_rotated(self, idx: int) -> bool:
        return idx in self._rotated_blocks

    def apply_block(self, block, idx: int, device) -> None:
        """Fuse LN + R1/R2 + optional online Hadamard wrap for one hydrated block."""
        import torch

        from auto_quant.algorithms.transforms.rotation.hadamard import (
            apply_exact_had_to_linear,
        )
        from auto_quant.algorithms.transforms.rotation.online_hadamard import (
            OnlineHadamardLinear,
        )

        if idx in self._rotated_blocks:
            return
        # Already wrapped => this block was rotated earlier in the run.
        if any(isinstance(module, OnlineHadamardLinear) for module in block.modules()):
            self._rotated_blocks.add(idx)
            return

        analyzer = self.analyzer
        config = self.config
        with torch.no_grad():
            if not self.skip_r1 and config.fuse_layer_norms:
                _fuse_block_layer_norms(analyzer, block)

            R1 = None if self.skip_r1 else self._R1_apply.to(device)
            R2 = self.R2s[idx]
            if R2 is not None:
                R2 = R2.to(device)

            def _apply():
                if R1 is not None:
                    for W in [m for grp in analyzer.get_input_module_groups(block) for m in grp]:
                        _rotate_in_place_input(W, R1)
                    for param in analyzer.get_router_params(block):
                        _rotate_param_input(param, R1)
                    for W in [m for grp in analyzer.get_output_module_groups(block) for m in grp]:
                        _rotate_in_place_output(W, R1)
                if self.rotate_down:
                    for down in analyzer.get_down_projs(block):
                        apply_exact_had_to_linear(down, had_dim=-1, output=False)
                if R2 is not None:
                    apply_exact_had_to_linear(
                        analyzer.get_v_proj(block), had_dim=self.head_dim, output=True, R2=R2
                    )
                outputs = [(module, heads) for _, _, module, heads in analyzer.get_attn_head_outputs(block)]
                _rotate_attention_outputs(
                    analyzer.get_o_proj(block), outputs if self.mix_heads else [], R2, self.head_dim
                )

            _staged(block, device, _apply)
            _wrap_block_online_hadamard(analyzer, block, down_proj=self.rotate_down, cross_head=self.mix_heads)
        self._rotated_blocks.add(idx)


def _assert_spinquant_supported(analyzer) -> None:
    """SpinQuant supports dense and MoE full-attention stacks; rejects hybrid/SSM."""
    if not analyzer.supports_rotation():
        raise NotImplementedError(
            "SpinQuant currently supports RMSNorm causal LMs with the Llama/Qwen "
            "layout (dense or MoE). This model is not supported."
        )
    layers = analyzer.get_layers()
    std_attrs = {None, "self_attn", "attn", "attention", "self_attention"}
    attn_attrs = set()
    for block in layers:
        attr, _ = analyzer.get_attn_module(block)
        attn_attrs.add(attr)
    named = [a for a in attn_attrs if a is not None]
    if len(named) > 1:
        raise NotImplementedError(
            "SpinQuant does not support hybrid attention "
            f"({sorted(str(a) for a in named)}); use mode='quarot'."
        )
    non_std = [a for a in named if a not in std_attrs]
    if non_std:
        raise NotImplementedError(
            f"SpinQuant does not support attention module '{non_std[0]}'; "
            "use mode='quarot'."
        )


# Backward-compatible alias used by scripts/tests.
_assert_dense_spinquant_supported = _assert_spinquant_supported


def rotation_config_to_spinquant_config(config: RotationConfig, *, device=None):
    """Map public :class:`RotationConfig` onto :class:`SpinQuantConfig`."""
    from auto_quant.algorithms.transforms.rotation.spinquant.preprocessor import (
        SpinQuantConfig,
    )

    if foreign := [name for name in ("cross_head_hadamard", "qk_hadamard") if getattr(config, name)]:
        raise AutoQuantConfigurationError(
            f"rotation.{' and rotation.'.join(foreign)} belong to rotation.mode=quarot. SpinQuant rotates queries and "
            "keys with rotation.spinquant_r3 and has no transform across the attention heads."
        )
    enable_r4 = bool(config.spinquant_r4 or config.online_compensation)
    return SpinQuantConfig(
        r1=bool(config.spinquant_r1),
        r2=bool(config.spinquant_r2),
        r3=bool(config.spinquant_r3),
        r4=enable_r4,
        rotation_size=config.spinquant_rotation_size,
        trainable_rotation=bool(config.spinquant_trainable),
        online_r1_rotation=bool(config.spinquant_online_r1),
        fuse_rmsnorm=bool(config.fuse_layer_norms),
        untie_embeddings=not bool(config.tie_gating),
        optimized_rotation_path=config.optimized_rotation_path,
        iters=int(config.spinquant_train_iters),
        lr=float(config.spinquant_train_lr),
        device=None if device is None else str(device),
    )


def _calib_batches_to_dataloader(batches):
    """Wrap token-id batches into a tiny iterable of HF-style dicts."""
    import torch

    class _Loader:
        def __iter__(self):
            for batch in batches:
                if not torch.is_tensor(batch):
                    batch = torch.as_tensor(batch, dtype=torch.long)
                if batch.dim() == 1:
                    batch = batch.unsqueeze(0)
                yield {"input_ids": batch, "attention_mask": torch.ones_like(batch)}

        def __len__(self):
            return len(batches)

    return _Loader()


class RotationTransform:
    """Apply Hadamard rotation to an FP causal LM, in place."""

    def __init__(self, config: RotationConfig) -> None:
        self.config = config

    def apply(
        self,
        model: "torch.nn.Module",
        device=None,
        compute_devices=None,
        calib_batches=None,
        *,
        checked: bool = False,
    ) -> "torch.nn.Module":
        """Rotate ``model``, after a check that the rotation is exact on it (``checked``: the caller made it)."""
        import torch

        from auto_quant.algorithms.transforms.rotation import exactness
        from auto_quant.modeling.analyzer import ModelAnalyzer

        check_mode(self.config.mode)
        refuse_second_rotation(model)
        if self.config.mode == "spinquant":
            return self._apply_spinquant(
                model, device=device, calib_batches=calib_batches, checked=checked
            )

        analyzer = ModelAnalyzer(model)
        if not analyzer.supports_rotation():
            raise NotImplementedError(
                "Rotation currently supports RMSNorm causal LMs with the Llama/Qwen "
                "layout (input_layernorm/post_attention_layernorm, self_attn.*, and "
                "either a dense mlp.{gate,up,down}_proj or a Qwen2-MoE mlp with "
                "experts/shared_expert). This model is not supported."
            )

        dev = _resolve_device(model, device)
        self.config = available_rotation(analyzer, self.config)
        if not checked:
            problem = exactness.find_problem(model, analyzer, self.config, "global", dev, asked=True)
            if problem is not None:
                name = exactness.rotation_name(self.config)
                raise NotImplementedError(f"{name[0].upper()}{name[1:]} is not exact for this model: {problem}.")
        # NOTE: use no_grad (not inference_mode).  Weights mutated under
        # inference_mode become "inference tensors" that later fail with
        # "Inference tensors do not track version counter" when the rotated model
        # is reused for a normal forward (e.g. PPL eval or a later quantization pass).
        # For tied-embedding models, skip LN fusion and the entire R1 residual
        # rotation (embed/head/attn-mlp in&out), keeping only the R2 (OV) rotation
        # + the online Hadamard transforms, so the same rotated model is quantized.
        tie_gated = bool(self.config.tie_gating and analyzer.tie_word_embeddings)
        head_scale = None
        with torch.no_grad():
            if tie_gated:
                logger.info(
                    "Tie-gating active (tied embeddings): skipping LN fusion + "
                    "R1 residual rotation; applying only R2 (OV) + online Hadamard transforms."
                )
            else:
                # Fusing LN scales into following linears requires untied
                # embeddings (rotating embed and head independently by R1).
                _untie_head(analyzer)
                if self.config.fuse_layer_norms:
                    head_scale = rms_norm_scale(analyzer.get_norm_before_head()).clone()
                    _fuse_layer_norms(analyzer)

            rng_state = torch.random.get_rng_state()
            torch.manual_seed(self.config.seed)
            try:
                R1 = _rotate_model(
                    analyzer,
                    self.config,
                    dev,
                    skip_r1=tie_gated,
                    compute_devices=compute_devices,
                )
            finally:
                torch.random.set_rng_state(rng_state)
            if not tie_gated and R1 is not None:
                _rotate_mtp_head(model, self.config, R1, head_scale, dev)
                _rotate_vision_writers_(model, _compact(R1), dev)
                # The export rotates source tensors this class does not hold.
                earlier = getattr(model, "_residual_rotation", None)
                model._residual_rotation = (
                    _compact(R1) if earlier is None else _times_r1(_times_r1(torch.eye(len(R1)), earlier), R1.cpu())
                )
            n = _wrap_online_hadamard(
                analyzer, down_proj=self.config.online_compensation, cross_head=self.config.mixes_heads
            )
        # What an export records, whatever configuration it is given.
        model._applied_rotation, model._spinquant_config = self.config, None
        logger.info(
            "Applied QuaRot rotation (mode=%s) + online Hadamard transforms in front of %d linears.",
            self.config.mode, n,
        )
        return model

    def _apply_spinquant(
        self,
        model: "torch.nn.Module",
        device=None,
        calib_batches=None,
        *,
        checked: bool = False,
    ) -> "torch.nn.Module":
        import torch

        from auto_quant.algorithms.transforms.rotation import exactness
        from auto_quant.algorithms.transforms.rotation.spinquant.preprocessor import (
            SpinQuantPreprocessor,
        )
        from auto_quant.modeling.analyzer import ModelAnalyzer

        analyzer = ModelAnalyzer(model)
        _assert_spinquant_supported(analyzer)
        if getattr(model, "mtp", None) is not None:
            raise NotImplementedError(
                "SpinQuant does not adapt the Qwen3.5 MTP head to its rotations; use mode='quarot'."
            )
        problem = None if checked else exactness.spinquant_problem(model, analyzer, self.config)
        if problem is not None:
            raise NotImplementedError(f"SpinQuant is not exact for this model: {problem}.")

        sq_cfg = rotation_config_to_spinquant_config(self.config, device=device)
        if sq_cfg.r1 and not sq_cfg.online_r1_rotation and self.config.tie_gating and analyzer.tie_word_embeddings:
            # One matrix cannot be both the rotated embedding and the rotated head.
            if sq_cfg.trainable_rotation or sq_cfg.optimized_rotation_path:
                raise AutoQuantConfigurationError(
                    "This model ties its head to the embedding, which SpinQuant's R1 has to rotate separately. "
                    "Untie them with --no-tie-gating (rotation.tie_gating=false)."
                )
            logger.info("Tie-gating active (tied embeddings): SpinQuant without RMSNorm fusion and R1.")
            sq_cfg = dataclasses.replace(sq_cfg, r1=False, fuse_rmsnorm=False)
        logger.info(
            "Applying SpinQuant rotation (R1=%s R2=%s R3=%s R4=%s online_r1=%s "
            "trainable=%s optimized=%s).",
            sq_cfg.r1,
            sq_cfg.r2,
            sq_cfg.r3,
            sq_cfg.r4,
            sq_cfg.online_r1_rotation,
            sq_cfg.trainable_rotation,
            bool(sq_cfg.optimized_rotation_path),
        )

        dataloader = None
        if sq_cfg.trainable_rotation:
            if not calib_batches:
                raise ValueError(
                    "spinquant_trainable=True requires calibration batches "
                    "(pass calib data or use scripts/optimize_spinquant_rotation.py)."
                )
            dataloader = _calib_batches_to_dataloader(calib_batches)

        rng_state = torch.random.get_rng_state()
        torch.manual_seed(self.config.seed)
        try:
            if sq_cfg.trainable_rotation:
                with torch.enable_grad():
                    SpinQuantPreprocessor(model, sq_cfg).preprocess(dataloader)
            else:
                with torch.no_grad():
                    SpinQuantPreprocessor(model, sq_cfg).preprocess(None)
        finally:
            torch.random.set_rng_state(rng_state)

        model._applied_rotation, model._spinquant_config = None, sq_cfg
        return model
