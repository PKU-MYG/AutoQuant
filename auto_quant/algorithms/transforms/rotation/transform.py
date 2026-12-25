"""QuaRot / SpinQuant rotation.

Fuses RMSNorm scales into the following linears and rotates the weights of
RMSNorm causal LMs (Llama / Qwen2 / Qwen3.5 / Gemma-family dense and MoE),
followed by wrapping ``down_proj`` with a runtime online Hadamard. Applied to
the FP model *before* quantization. The transform is output-preserving in full
precision (all rotations cancel) and improves the quantizability of the weights.

The default ``mode='quarot'`` is the in-tree QuaRot path. ``mode='online_hadamard'``
rotates no residual stream at all: every quantized linear reads its input through
a runtime Hadamard (:func:`_hadamard_block_inputs`).
"""

from __future__ import annotations

import dataclasses
import inspect
import logging
import re
from typing import TYPE_CHECKING, Literal, Optional

from auto_quant.algorithms.transforms.rotation.config import RotationConfig, RotationMode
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

    from auto_quant.algorithms.transforms.rotation.hadamard import (
        apply_exact_had_to_linear,
        is_pow2,
        random_hadamard_matrix,
    )

    hidden = analyzer.hidden_size
    head_dim = analyzer.head_dim
    cpu = torch.device("cpu")

    # Rotation matrices come from the CPU RNG (``random_hadamard_matrix`` draws
    # ``torch.randint`` on CPU, then moves the result), so they do not depend on
    # which GPU runs the matmuls.  Building R1 + every R2 up front, in block
    # order, reproduces the exact draw sequence of the single-GPU path, so the
    # parallel apply below is bit-identical to it.  R1 is drawn even when
    # ``skip_r1`` so the per-block R2 draw order is preserved.
    if config.optimized_rotation_path is not None:
        ckpt = torch.load(config.optimized_rotation_path, map_location="cpu")
        R1_cpu = ckpt["R1"].to(device=cpu, dtype=torch.float64)
    else:
        ckpt = None
        R1_cpu = random_hadamard_matrix(hidden, cpu).to(torch.float64)
    R1_apply = R1_cpu if skip_r1 else _compact(R1_cpu)

    layers = analyzer.get_layers()
    can_r2 = config.rotate_attention and is_pow2(head_dim)
    rotate_down = config.rotate_mlp and config.online_compensation

    # Single-threaded: resolve each block's module references and draw its R2.
    # All analyzer traversal + RNG happens here so the parallel workers below stay
    # pure tensor math (no shared analyzer state, no RNG touched from threads).
    plans = []
    for idx, block in enumerate(layers):
        v_proj = analyzer.get_v_proj(block)
        o_proj = analyzer.get_o_proj(block)
        # head-wise R2 on value/output projections; see is_gated_attention for why
        # an output gate rules it out.
        do_r2 = bool(
            can_r2
            and v_proj is not None
            and o_proj is not None
            and not analyzer.is_gated_attention(block)
        )
        R2_cpu = None
        if do_r2:
            if ckpt is not None:
                R2_cpu = ckpt[f"model.layers.{idx}.self_attn.R2"].to(device=cpu, dtype=torch.float64)
            else:
                R2_cpu = random_hadamard_matrix(head_dim, cpu).to(torch.float64)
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
                "down_projs": list(analyzer.get_down_projs(block)) if rotate_down else [],
                "v_proj": v_proj,
                "o_proj": o_proj,
                "R2_cpu": R2_cpu,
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
        if plan["R2_cpu"] is not None:
            R2 = plan["R2_cpu"].to(dev)
            apply_exact_had_to_linear(plan["v_proj"], had_dim=head_dim, output=True, R2=R2)
            apply_exact_had_to_linear(plan["o_proj"], had_dim=head_dim, output=False, R2=R2)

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


def _wrap_down_proj_online_hadamard(analyzer) -> int:
    return sum(_wrap_block_down_proj_online_hadamard(analyzer, block) for block in analyzer.get_layers())


def _hadamard_block_inputs(analyzer, block, scales: dict | None = None, fusible: bool = False) -> int:
    """Give every quantized linear of ``block`` a Hadamard-transformed input; returns the number of wrappers.

    :attr:`RotationMode.online_hadamard`: ``x`` becomes ``x @ diag(scale) @ H`` at run time and all weights that read
    it become ``W @ diag(1 / scale) @ H``, so the block computes the same function of the same residual stream.
    ``fusible``: only with scales that the parameters of the block can take over later.
    """
    from auto_quant.algorithms.transforms.rotation.hadamard import matmul_hadU
    from auto_quant.algorithms.transforms.rotation.input_scales import online_hadamard_sites

    if analyzer.find_fused_expert_params(block):
        raise RuntimeError("The online Hadamard needs one nn.Linear per routed expert; unfuse the stacked experts.")
    if fusible:
        from auto_quant.algorithms.transforms.rotation.fuse_scales import check_scales

        check_scales(analyzer, block, scales)
    for site in online_hadamard_sites(analyzer, block):
        for weight in site.weights:
            W = weight.data.double()
            if scales is not None:
                W = W / scales[site.name].to(W)
            weight.data = matmul_hadU(W).to(weight.dtype)
    return _wrap_block_inputs_online_hadamard(analyzer, block, scales)


def _wrap_block_inputs_online_hadamard(analyzer, block, scales: dict | None = None) -> int:
    """The runtime half of :func:`_hadamard_block_inputs` (all a reloaded checkpoint needs)."""
    from auto_quant.algorithms.transforms.rotation.input_scales import online_hadamard_sites
    from auto_quant.algorithms.transforms.rotation.online_hadamard import (
        HadamardInput,
        OnlineHadamardLinear,
        OnlineHadamardNorm,
    )

    count, plain = 0, HadamardInput()  # shared: an MoE block runs it for all experts at once
    for site in online_hadamard_sites(analyzer, block):
        if isinstance(site.module, (OnlineHadamardLinear, OnlineHadamardNorm)):
            continue
        scale = None if scales is None else scales[site.name].to(site.module.weight.device)
        if site.is_norm:
            wrapper = OnlineHadamardNorm(site.module, scale)
        else:
            wrapper = OnlineHadamardLinear(site.module, plain if scale is None else scale)
        setattr(site.owner, site.attr, wrapper)
        count += 1
    return count


def _wrap_block_down_proj_online_hadamard(analyzer, block) -> int:
    """Wrap the down projections of a block: one in a dense MLP, one per expert plus the shared one in an MoE.

    They share one transform, which lets an MoE block run it for all experts at once.
    """
    from auto_quant.algorithms.transforms.rotation.online_hadamard import (
        HadamardInput,
        OnlineHadamardLinear,
    )

    count, transform = 0, HadamardInput()
    for owner, attr, down in analyzer.get_down_proj_owners(block):
        if not isinstance(down, OnlineHadamardLinear):
            setattr(owner, attr, OnlineHadamardLinear(down, transform))
            count += 1
    return count


def wrap_online_hadamard_for_inference(model: "torch.nn.Module", mode: str = "quarot", input_scale_path=None) -> int:
    """Restore the online Hadamard wrappers of a rotated checkpoint: every ``down_proj``, with
    ``mode="online_hadamard"`` also both norms and the attention output projection of each block
    (and the input scales the weights were divided by).

    Disk-layerwise assemble writes standard Linear / fused-expert weights. After
    unfuse, call this so the Hadamard held by the weights is cancelled at runtime.
    """
    from auto_quant.modeling.analyzer import ModelAnalyzer
    from auto_quant.modeling.moe_unfuse import require_unfused_experts

    require_unfused_experts(model, "The online Hadamard")
    analyzer = ModelAnalyzer(model)
    if mode == RotationMode.online_hadamard:
        from auto_quant.algorithms.transforms.rotation.input_scales import load_input_scales

        scales = load_input_scales(input_scale_path)
        return sum(
            _wrap_block_inputs_online_hadamard(analyzer, block, None if scales is None else scales[i])
            for i, block in enumerate(analyzer.get_layers())
        )
    return _wrap_down_proj_online_hadamard(analyzer)


def unwrap_online_hadamard_for_export(model: "torch.nn.Module") -> int:
    """Replace ``OnlineHadamardLinear`` / ``OnlineHadamardNorm`` wrappers with the module they hold.

    HF ``save_pretrained`` otherwise writes ``down_proj.module.weight``, which
    fails to reload as a plain ``down_proj.weight``. Callers that still need
    FP-equivalent forward after export should re-wrap with
    :func:`wrap_online_hadamard_for_inference`.
    """
    from auto_quant.algorithms.transforms.rotation.local import OUTPUT_HOOK
    from auto_quant.algorithms.transforms.rotation.online_hadamard import (
        OnlineHadamardLinear,
        OnlineHadamardNorm,
    )

    count = 0
    for module in model.modules():
        if (handle := module.__dict__.pop(OUTPUT_HOOK, None)) is not None:
            handle.remove()
        for name, child in list(module.named_children()):
            if isinstance(child, (OnlineHadamardLinear, OnlineHadamardNorm)):
                setattr(module, name, child.module)
                count += 1
    return count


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

        from auto_quant.algorithms.transforms.rotation.hadamard import (
            is_pow2,
            random_hadamard_matrix,
        )

        self.config = config
        self.analyzer = analyzer
        self.online_inputs = config.mode == RotationMode.online_hadamard
        self.skip_r1 = self.online_inputs or bool(config.tie_gating and analyzer.tie_word_embeddings)
        self.head_dim = analyzer.head_dim
        self.rotate_down = bool(config.rotate_mlp and config.online_compensation)
        self._non_block_done = False
        self._rotated_blocks: set[int] = set()
        if self.online_inputs:  # nothing random: every input goes through the plain Hadamard matrix
            from auto_quant.algorithms.transforms.rotation.input_scales import load_input_scales

            self.input_scales = load_input_scales(config.input_scale_path)
            self.R1, self.R2s = None, [None] * len(analyzer.get_layers())
            return

        n_layers = len(analyzer.get_layers())
        hidden = analyzer.hidden_size
        cpu = torch.device("cpu")
        # Match full-model RNG order: R1 first, then R2 for each block in order.
        # Seed so every DP rank draws the same matrices without broadcasting.
        rng_state = torch.random.get_rng_state()
        torch.manual_seed(seed)
        try:
            if config.optimized_rotation_path is not None:
                ckpt = torch.load(config.optimized_rotation_path, map_location="cpu")
                self.R1 = ckpt["R1"].to(device=cpu, dtype=torch.float64)
            else:
                ckpt = None
                self.R1 = random_hadamard_matrix(hidden, cpu).to(torch.float64)
            self._R1_apply = self.R1 if self.skip_r1 else _compact(self.R1)

            can_r2 = config.rotate_attention and is_pow2(self.head_dim)
            layer_types = getattr(analyzer.text_config, "layer_types", None)
            gated = bool(getattr(analyzer.text_config, "attn_output_gate", False))
            self.R2s: list = []
            for idx in range(n_layers):
                is_full = True
                if layer_types is not None and idx < len(layer_types):
                    is_full = str(layer_types[idx]) == "full_attention"
                # R2 is independent of skip_r1 (tie-gating keeps OV rotation).
                # When layer_types is unknown, still reserve an R2 slot but apply_block
                # skips if v/o are missing or attention is gated.
                do_r2 = bool(can_r2 and is_full and not gated)
                R2 = None
                if do_r2:
                    if ckpt is not None:
                        R2 = ckpt[f"model.layers.{idx}.self_attn.R2"].to(
                            device=cpu, dtype=torch.float64
                        )
                    else:
                        R2 = random_hadamard_matrix(self.head_dim, cpu).to(torch.float64)
                self.R2s.append(R2)
        finally:
            torch.random.set_rng_state(rng_state)

    def apply_non_block(self, device) -> None:
        """Fuse final norm into lm_head, R1-rotate embed / head and adapt an MTP head (once)."""
        import torch

        if self._non_block_done:
            return
        if self.online_inputs:
            logger.info("Streaming online Hadamard: embed / final norm / head keep their basis.")
            self._non_block_done = True
            return
        analyzer = self.analyzer
        config = self.config
        with torch.no_grad():
            if self.skip_r1:
                logger.info(
                    "Streaming rotation (tie-gating): skipping LN fusion + R1 on "
                    "embed/head; per-block R2 + down_proj Hadamard only."
                )
            else:
                if analyzer.tie_word_embeddings:
                    head = analyzer.get_lm_head()
                    head.weight = torch.nn.Parameter(head.weight.data.clone())
                    analyzer.model.config.tie_word_embeddings = False
                    logger.info("Untied lm_head from embeddings to enable rotation.")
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
            "Streaming rotation: non-block transform done (skip_r1=%s, online=%s).",
            self.skip_r1, self.rotate_down,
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
        if self.online_inputs:
            with torch.no_grad():
                scales = None if self.input_scales is None else self.input_scales[idx]
                _staged(
                    block, device,
                    lambda: _hadamard_block_inputs(self.analyzer, block, scales, self.config.fuse_input_scales),
                )
            self._rotated_blocks.add(idx)
            return
        # Already wrapped => this block was rotated earlier in the run.
        downs = self.analyzer.get_down_projs(block)
        if downs and isinstance(downs[0], OnlineHadamardLinear):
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
                    v_proj = analyzer.get_v_proj(block)
                    o_proj = analyzer.get_o_proj(block)
                    if (
                        v_proj is not None
                        and o_proj is not None
                        and not analyzer.is_gated_attention(block)
                    ):
                        apply_exact_had_to_linear(
                            v_proj, had_dim=self.head_dim, output=True, R2=R2
                        )
                        apply_exact_had_to_linear(
                            o_proj, had_dim=self.head_dim, output=False, R2=R2
                        )

            _staged(block, device, _apply)
            if self.rotate_down:
                _wrap_block_down_proj_online_hadamard(analyzer, block)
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
        if not checked:
            problem = exactness.find_problem(model, analyzer, self.config, "global", dev, asked=True)
            if problem is not None:
                name = exactness.rotation_name(self.config)
                raise NotImplementedError(f"{name[0].upper()}{name[1:]} is not exact for this model: {problem}.")
        if self.config.mode == RotationMode.online_hadamard:
            from auto_quant.algorithms.transforms.rotation.input_scales import load_input_scales

            scales = load_input_scales(self.config.input_scale_path)
            blocks, fusible = analyzer.get_layers(), self.config.fuse_input_scales
            with torch.no_grad():
                for i, block in enumerate(blocks):
                    of_block = None if scales is None else scales[i]
                    _staged(block, dev, lambda b=block, s=of_block: _hadamard_block_inputs(analyzer, b, s, fusible))
            logger.info(
                "Online Hadamard on every quantized input of %d blocks (input scales: %s); residual stream unrotated.",
                len(blocks), self.config.input_scale_path,
            )
            return model
        # NOTE: use no_grad (not inference_mode).  Weights mutated under
        # inference_mode become "inference tensors" that later fail with
        # "Inference tensors do not track version counter" when the rotated model
        # is reused for a normal forward (e.g. PPL eval or a later quantization pass).
        # For tied-embedding models, skip LN fusion and the entire R1 residual
        # rotation (embed/head/attn-mlp in&out), keeping only the R2 (OV) rotation
        # + down_proj online Hadamard, so the same rotated model is quantized.
        tie_gated = bool(self.config.tie_gating and analyzer.tie_word_embeddings)
        head_scale = None
        with torch.no_grad():
            if tie_gated:
                logger.info(
                    "Tie-gating active (tied embeddings): skipping LN fusion + "
                    "R1 residual rotation; applying only R2 (OV) + down_proj Hadamard."
                )
            else:
                # Fusing LN scales into following linears requires untied
                # embeddings (rotating embed and head independently by R1).
                if analyzer.tie_word_embeddings:
                    head = analyzer.get_lm_head()
                    head.weight = torch.nn.Parameter(head.weight.data.clone())
                    model.config.tie_word_embeddings = False
                    logger.info("Untied lm_head from embeddings to enable rotation.")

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
                model._residual_rotation = _compact(R1)  # the export rotates source tensors this class does not hold
            n = _wrap_down_proj_online_hadamard(analyzer) if self.config.online_compensation else 0
        logger.info(
            "Applied QuaRot rotation (mode=%s) + online Hadamard on %d down_proj layers.",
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

        model._spinquant_config = sq_cfg
        return model
