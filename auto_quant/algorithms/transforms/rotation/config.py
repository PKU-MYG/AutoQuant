from __future__ import annotations

from dataclasses import dataclass

from auto_quant.config import BaseConfig, StrEnum


#: Input scales of a ``mode=online_hadamard`` checkpoint, next to its weights (:attr:`RotationConfig.input_scale_path`).
INPUT_SCALES_NAME = "online_hadamard_scales.safetensors"


class RotationMode(StrEnum):
    """Which rotation implementation to apply before quantization."""

    quarot = "quarot"
    """QuaRot Hadamard rotation path (default)."""

    spinquant = "spinquant"
    """SpinQuant path (R1–R4 via SpinQuantPreprocessor; dense + MoE; hybrid unsupported)."""

    online_hadamard = "online_hadamard"
    """The residual stream keeps its basis and every RMSNorm its gains. The input of each quantized linear goes
    through a Hadamard transform at run time instead: both norm outputs, the attention output projection and every
    ``down_proj``. Embedding, head, vision tower and MTP head stay untouched; inference always needs the wrappers."""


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

    input_scale_path: str | None = None
    """``mode=online_hadamard``: safetensors file with one scale per input channel of every online Hadamard, written by
    ``scripts/balance_input_scales.py``. The input is multiplied by it before the transform and the weights are divided
    by it. It moves noise between weights and activations and does not change the full-precision function (None = 1)."""

    online_compensation: bool = True
    """Wrap ``down_proj`` with a runtime online Hadamard so its input-side
    rotation is applied at inference time. When False the down_proj Hadamard is
    skipped and the export needs no hooks. ``mode=online_hadamard`` ignores it."""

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

    @property
    def needs_runtime_hadamard(self) -> bool:
        """Whether the exported weights compute the right function only behind online Hadamard wrappers."""
        if self.mode == RotationMode.online_hadamard:
            return True
        return self.mode == RotationMode.quarot and bool(self.online_compensation)
