from __future__ import annotations

from dataclasses import dataclass

from auto_quant.config import BaseConfig, StrEnum


class RotationMode(StrEnum):
    """Which rotation implementation to apply before quantization."""

    quarot = "quarot"
    """QuaRot Hadamard rotation path (default)."""

    spinquant = "spinquant"
    """SpinQuant path (R1–R4 via SpinQuantPreprocessor; dense + MoE; hybrid unsupported)."""


@dataclass
class RotationConfig(BaseConfig):
    """QuaRot / SpinQuant rotation applied to the FP model pre-quantization."""

    enabled: bool = False
    """Master switch for the rotation transform."""

    seed: int = 0
    """Seed used to construct random Hadamard matrices."""

    mode: RotationMode = RotationMode.quarot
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

    online_hadamard_fp32: bool = True
    """Run the online ``down_proj`` Hadamard in FP32 (cast back to activation
    dtype). Set False to match REAL-Q's ``fp32_had=False`` native-dtype path."""

    tie_gating: bool = True
    """For tied-embedding models, skip LN fusion and the R1 residual rotation,
    keeping only R2 (OV) + the down_proj online Hadamard. When False, untie the
    head and apply the full rotation (LN fusion + R1 + R2)."""

    spinquant_r1: bool = True
    """SpinQuant: apply the R1 residual/hidden rotation."""

    spinquant_r2: bool = True
    """SpinQuant: apply the R2 head-dim (v/o) rotation."""

    spinquant_r3: bool = False
    """SpinQuant: apply the online R3 (post-RoPE Q/K) rotation."""

    spinquant_r4: bool = False
    """SpinQuant: apply the online R4 (down_proj input) rotation.

    When ``online_compensation`` is True and ``mode=spinquant``, R4 is also
    enabled even if this flag is False (QuaRot-style down_proj compensation).
    """

    spinquant_online_r1: bool = False
    """Keep R1 online (forward hooks) instead of fusing it offline. Offline R1
    stays serializable through ``save_pretrained``; online R1 does not."""

    spinquant_rotation_size: int | None = None
    """Power-of-two block-rotation size override (None = full dims)."""

    spinquant_trainable: bool = False
    """Learn R1/R2 with Cayley SGD before fusing (requires calibration batches)."""

    spinquant_train_iters: int = 200
    """Cayley training iterations when ``spinquant_trainable`` is True."""

    spinquant_train_lr: float = 1e-4
    """SGDG learning rate for trainable SpinQuant rotations."""
