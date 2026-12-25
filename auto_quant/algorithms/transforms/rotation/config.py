from __future__ import annotations

from dataclasses import dataclass

from auto_quant.config import BaseConfig, StrEnum
from auto_quant.exceptions import AutoQuantConfigurationError


class RotationMode(StrEnum):
    """Which rotation implementation to apply before quantization."""

    quarot = "quarot"
    """QuaRot Hadamard rotation path (default)."""

    spinquant = "spinquant"
    """SpinQuant path (R1–R4 via SpinQuantPreprocessor; dense + MoE; hybrid unsupported)."""


def check_mode(mode) -> None:
    """Refuse a mode this version does not have, instead of rotating in another way than the configuration says."""
    name = str(getattr(mode, "value", mode))
    if name not in {known.value for known in RotationMode}:
        where = " It is an experiment on the branch exp/online-hadamard." if name == "online_hadamard" else ""
        raise AutoQuantConfigurationError(f"rotation.mode={name} is not available in this version.{where}")


class RotationScheme(StrEnum):
    """Where QuaRot's Hadamard rotations act (``mode=quarot``)."""

    auto = "auto"
    """``global`` where it is exact, ``local`` for models with hyper-connections (Qwen4)."""

    rotate_stream = "global"
    """Rotate the residual stream and fold the rotation into the weights around it."""

    around_linears = "local"
    """Rotate the inputs of the quantized linears only, with online transforms
    (:mod:`~auto_quant.algorithms.transforms.rotation.local`). Needs no symmetry of the residual stream;
    a gated MLP without a norm before ``down_proj`` where ``down_input`` is among the sites."""


@dataclass
class RotationConfig(BaseConfig):
    """QuaRot / SpinQuant rotation applied to the FP model pre-quantization."""

    enabled: bool = True
    """Master switch for the rotation transform. A model without a supported
    rotation is quantized unrotated, with a warning, unless ``required`` is set."""

    required: bool = False
    """Fail instead of leaving a model unrotated that has no supported rotation
    (set by an explicit ``--rotate`` or ``rotation.enabled: true``)."""

    seed: int = 0
    """Seed used to construct random Hadamard matrices."""

    mode: RotationMode = RotationMode.quarot
    """Rotation implementation (see :class:`RotationMode`)."""

    scheme: RotationScheme = RotationScheme.auto
    """Where the rotations act (see :class:`RotationScheme`)."""

    local_sites: str = "auto"
    """``scheme=local``: comma-separated activations to transform, of
    ``branch_input``, ``attention_output``, ``down_input`` and ``branch_output``
    (``auto``: the first three)."""

    local_equalize: bool = True
    """``scheme=local``: balance the features of a transformed input against the
    weights that read them, on the original model's activations. False: random signs."""

    local_center: bool = True
    """``scheme=local``: subtract the original model's mean activation from a
    transformed input; what the weights make of it is added as a constant bias."""

    local_windows: int = 32
    """``local_equalize``, ``local_center``: leading calibration windows the
    activations are measured on."""

    local_state_path: str | None = None
    """``scheme=local``: take the transforms from this file (``online_rotation.safetensors``
    of an earlier run) instead of measuring them, so several runs rotate alike."""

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

    online_compensation: bool = False
    """R4: wrap ``down_proj`` with a runtime online Hadamard so its input-side
    rotation is applied at inference time (CLI ``--online-compensation``). When
    False, as by default on the command line, only the offline rotations R1 and R2
    act and the export runs without hooks in any engine. ``scheme=local`` ignores
    it and transforms the input of ``down_proj`` anyway."""

    tie_gating: bool = True
    """For tied-embedding models, skip LN fusion and the R1 residual rotation,
    keeping only R2 (OV) and, with ``online_compensation``, the down_proj online
    Hadamard. When False, untie the head and apply the full rotation (LN fusion +
    R1 + R2)."""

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

    def _merge(self, overrides):
        # A few configurations of December 2026 name this field of another mode, unset.
        return super()._merge({k: v for k, v in overrides.items() if k != "input_scale_path" or v is not None})

    @property
    def needs_runtime_hadamard(self) -> bool:
        """Whether the exported weights compute the right function only behind online Hadamard wrappers.

        ``scheme=auto`` depends on the model; this is the answer for one with a plain residual stream.
        """
        if self.scheme == RotationScheme.around_linears:
            return True
        return self.mode == RotationMode.quarot and bool(self.online_compensation)
