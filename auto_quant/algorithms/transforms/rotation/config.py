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

    input_scale_path: str | None = None
    """``mode=online_hadamard``: safetensors file with one scale per input channel of every online Hadamard, written by
    ``scripts/balance_input_scales.py``. The input is multiplied by it before the transform and the weights are divided
    by it. It moves noise between weights and activations and does not change the full-precision function (None = 1)."""

    fuse_input_scales: bool = False
    """``mode=online_hadamard``: move the input scales into norm gains, ``up_proj`` and ``v_proj`` when a quantized block is
    stored (:mod:`~auto_quant.algorithms.transforms.rotation.fuse_scales`). The checkpoint then has no scale file and needs
    plain Hadamard transforms only. ``input_scale_path`` has to hold tied scales (``balance_input_scales.py --tied``)."""

    online_compensation: bool = False
    """R4: wrap ``down_proj`` with a runtime online Hadamard so its input-side
    rotation is applied at inference time (CLI ``--online-compensation``). When
    False, as by default on the command line, only the offline rotations R1 and R2
    act and the export runs without hooks in any engine. ``scheme=local`` and
    ``mode=online_hadamard`` ignore it: they transform the input of ``down_proj`` anyway."""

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

    @property
    def needs_runtime_hadamard(self) -> bool:
        """Whether the exported weights compute the right function only behind online Hadamard wrappers.

        ``scheme=auto`` depends on the model; this is the answer for one with a plain residual stream.
        """
        if self.mode == RotationMode.online_hadamard or self.scheme == RotationScheme.around_linears:
            return True
        return self.mode == RotationMode.quarot and bool(self.online_compensation)
