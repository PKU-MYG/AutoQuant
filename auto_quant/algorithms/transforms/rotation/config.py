from __future__ import annotations

from dataclasses import dataclass

from auto_quant.config import BaseConfig, StrEnum


class RotationMode(StrEnum):
    """Which rotation implementation to apply before quantization."""

    hadamard = "hadamard"
    """In-tree Hadamard rotation path (default)."""

    spinquant = "spinquant"
    """Delegate to the backend's SpinQuant preprocessor (fixed-Hadamard)."""


@dataclass
class RotationConfig(BaseConfig):
    """Hadamard / SpinQuant rotation applied to the FP model pre-quantization."""

    enabled: bool = False
    """Master switch for the rotation transform."""

    mode: RotationMode = RotationMode.hadamard
    """Rotation implementation (see :class:`RotationMode`)."""

    fuse_layer_norms: bool = True
    """Fold RMSNorm scales into the following linears before rotating."""

    rotate_embeddings: bool = True
    """Apply R1 to the embedding table."""

    rotate_attention: bool = True
    """Apply R1/R2 to the attention projections."""

    rotate_mlp: bool = True
    """Apply R1 (and the down_proj Hadamard) to the MLP/MoE projections."""

    rotate_head: bool = True
    """Apply R1 to the LM head."""

    optimized_rotation_path: str | None = None
    """Path to a checkpoint of learned R1/R2 matrices (None = random Hadamard)."""

    online_compensation: bool = True
    """Wrap ``down_proj`` with a runtime online Hadamard so its input-side
    rotation is applied at inference time. When False the down_proj Hadamard is
    skipped and the export needs no hooks."""

    gptq_plus_tie_gating: bool = True
    """For tied-embedding models, skip LN fusion and the R1 residual rotation,
    keeping only R2 (OV) + the down_proj online Hadamard, so the same rotated
    model is quantized. When False, untie the head and apply the full rotation
    (LN fusion + R1 + R2)."""

    spinquant_r1: bool = True
    """SpinQuant: apply the R1 residual/hidden rotation."""

    spinquant_r2: bool = True
    """SpinQuant: apply the R2 head-dim (v/o) rotation."""

    spinquant_r3: bool = False
    """SpinQuant: apply the online R3 (post-RoPE Q/K) rotation."""

    spinquant_r4: bool = False
    """SpinQuant: apply the online R4 (down_proj input) rotation."""

    spinquant_online_r1: bool = False
    """Keep R1 online (forward hooks) instead of fusing it offline. Offline R1
    stays serializable through ``save_pretrained``; online R1 does not."""

    spinquant_rotation_size: int | None = None
    """Power-of-two block-rotation size override (None = full dims)."""
