"""Hadamard / SpinQuant rotation.

Fuses RMSNorm scales into the following linears and rotates the weights of
RMSNorm causal LMs (Llama / Qwen2 dense and MoE), followed by wrapping
``down_proj`` with a runtime online Hadamard. Applied to the FP model *before*
quantization. The transform is output-preserving in full precision (all
rotations cancel) and improves the quantizability of the weights.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

from auto_quant.algorithms.transforms.rotation.config import RotationConfig

if TYPE_CHECKING:
    import torch

logger = logging.getLogger("auto_quant")


def _resolve_device(model, device):
    import torch

    if device is not None:
        return torch.device(device)
    return next(model.parameters()).device


def _fuse_ln_into_weight(layernorm, weight) -> None:
    """Fold the RMSNorm scale into a following weight (Linear.weight or bare Parameter).

    ``weight`` reads the residual as ``x @ weightᵀ`` (rows = out features, cols =
    hidden), so scaling columns by the norm's per-channel scale is exact.  Does NOT
    reset the norm scale -- the caller resets it once *after* every reader is fused.
    """
    dtype = weight.dtype
    weight.data = (weight.data.double() * layernorm.weight.double()).to(dtype)


def _fuse_ln_linears(layernorm, linears, params=()) -> None:
    """Fuse a norm's scale/bias into all of its readers, then reset the norm to 1.

    ``linears`` are ``nn.Linear`` readers; ``params`` are bare ``nn.Parameter``
    readers (e.g. an MoE router weight).  Every reader of this norm MUST be passed
    so no scale is lost when the norm weight is reset to 1.
    """
    import torch

    for linear in linears:
        dtype = linear.weight.dtype
        W_ = linear.weight.data.double()
        linear.weight.data = (W_ * layernorm.weight.double()).to(dtype)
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
    layernorm.weight.data.fill_(1.0)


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


def _rotate_in_place_input(W, R1) -> None:
    dtype = W.weight.dtype
    W.weight.data = (W.weight.data.double() @ R1).to(dtype)


def _rotate_param_input(param, R1) -> None:
    """R1-rotate a bare residual-reading Parameter (e.g. an MoE router weight)."""
    dtype = param.dtype
    param.data = (param.data.double() @ R1).to(dtype)


def _rotate_in_place_output(W, R1) -> None:
    import torch

    dtype = W.weight.dtype
    W.weight.data = torch.matmul(R1.T, W.weight.data.double()).to(dtype)
    if W.bias is not None:
        W.bias.data = torch.matmul(R1.T, W.bias.data.double()).to(dtype)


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
) -> None:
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
        # head-wise R2 on value/output projections.  Skipped for gated attention
        # (Qwen3.5 attn_output_gate packs a gate into q_proj, breaking the plain
        # head-wise reshape R2 assumes).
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
        R1_primary = R1_cpu.to(device)
        if config.rotate_embeddings:
            emb = analyzer.get_embed_layer()
            _staged(emb, device, lambda: _rotate_in_place_input(emb, R1_primary))
        if config.rotate_head:
            head = analyzer.get_lm_head()
            _staged(head, device, lambda: _rotate_in_place_input(head, R1_primary))

    gpus = [torch.device(d) for d in (compute_devices or []) if torch.device(d).type == "cuda"]

    if len(gpus) <= 1:
        # Single-GPU (or CPU): stage each block on ``device`` in turn.
        R1_dev = R1_cpu.to(device)
        for plan in plans:
            _staged(plan["block"], device, lambda p=plan: _apply_one(p, device, R1_dev))
        return

    # Multi-GPU: one worker thread per GPU, blocks assigned round-robin. Each
    # block is rotated on its GPU independently (weights mutated in place; R1/R2
    # are read-only per device) then returned to its home device. PyTorch releases
    # the GIL during CUDA copies/kernels, so the GPUs run concurrently.
    logger.info("Rotating %d blocks across %d GPUs: %s", len(plans), len(gpus), [str(g) for g in gpus])
    R1_by_dev = {g: R1_cpu.to(g) for g in gpus}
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


def _wrap_down_proj_online_hadamard(analyzer) -> int:
    from auto_quant.algorithms.transforms.rotation.online_hadamard import (
        OnlineHadamardLinear,
    )

    count = 0
    for block in analyzer.get_layers():
        # Dense: one (mlp, "down_proj").  MoE: one owner per expert + shared.
        for owner, attr, down in analyzer.get_down_proj_owners(block):
            if not isinstance(down, OnlineHadamardLinear):
                setattr(owner, attr, OnlineHadamardLinear(down))
                count += 1
    return count


class RotationTransform:
    """Apply Hadamard rotation to an FP causal LM, in place."""

    def __init__(self, config: RotationConfig) -> None:
        self.config = config

    def apply(self, model: "torch.nn.Module", device=None, compute_devices=None) -> "torch.nn.Module":
        import torch

        from auto_quant.modeling.analyzer import ModelAnalyzer

        if self.config.mode == "spinquant":
            return self._apply_spinquant(model, device)

        analyzer = ModelAnalyzer(model)
        if not analyzer.supports_rotation():
            raise NotImplementedError(
                "Rotation currently supports RMSNorm causal LMs with the Llama/Qwen "
                "layout (input_layernorm/post_attention_layernorm, self_attn.*, and "
                "either a dense mlp.{gate,up,down}_proj or a Qwen2-MoE mlp with "
                "experts/shared_expert). This model is not supported."
            )

        dev = _resolve_device(model, device)
        # NOTE: use no_grad (not inference_mode).  Weights mutated under
        # inference_mode become "inference tensors" that later fail with
        # "Inference tensors do not track version counter" when the rotated model
        # is reused for a normal forward (e.g. PPL eval or a later quantization pass).
        # For tied-embedding models, skip LN fusion and the entire R1 residual
        # rotation (embed/head/attn-mlp in&out), keeping only the R2 (OV) rotation
        # + down_proj online Hadamard, so the same rotated model is quantized.
        tie_gated = bool(self.config.gptq_plus_tie_gating and analyzer.tie_word_embeddings)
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
                    _fuse_layer_norms(analyzer)

            _rotate_model(analyzer, self.config, dev, skip_r1=tie_gated, compute_devices=compute_devices)
            n = _wrap_down_proj_online_hadamard(analyzer) if self.config.online_compensation else 0
        logger.info(
            "Applied Hadamard rotation (mode=%s) + online Hadamard on %d down_proj layers.",
            self.config.mode, n,
        )
        return model

    def _apply_spinquant(self, model: "torch.nn.Module", device=None) -> "torch.nn.Module":
        raise NotImplementedError(
            "SpinQuant rotation mode is not available in the standalone backend. "
            "Use rotation mode='hadamard' (QuaRot) instead."
        )
