from __future__ import annotations

from dataclasses import dataclass

from auto_quant.config import BaseConfig, StrEnum, _option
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


#: Switches of QuaRot's online rotations. ``None``, their default, is on with ``mode=quarot`` and off otherwise.
_ONLINE_SWITCHES = ("online_compensation", "cross_head_hadamard", "qk_hadamard")


@dataclass
class RotationConfig(BaseConfig):
    """QuaRot / SpinQuant rotation applied to the FP model pre-quantization.

    The default is QuaRot as published: R1 on the residual stream and R2 per head on the values, both folded into the
    weights, and online Hadamard transforms in front of ``down_proj`` (R4), across the heads in front of ``o_proj``
    and, if the K cache is quantized, on queries and keys (R3).
    """

    enabled: bool = True
    """Master switch for the rotation transform. A model without a supported
    rotation is quantized unrotated, with a warning, unless ``required`` is set."""

    required: bool = False
    """Fail instead of leaving a model unrotated that has no supported rotation, or R4 out
    where no Hadamard matrix fits ``down_proj`` (set by an explicit ``--rotate``)."""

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
    """R2 (values, where nothing gates them on their way to ``o_proj``) and ``cross_head_hadamard``; False leaves
    both out. R1 acts on the attention projections either way."""

    rotate_mlp: bool = True
    """Former second switch of R4, kept for configurations that name it: with ``mode=quarot``, False turns
    ``online_compensation`` off, which alone is read. R1 acts on the MLP / MoE projections either way."""

    rotate_head: bool = True
    """Apply R1 to the LM head."""

    optimized_rotation_path: str | None = None
    """Path to a checkpoint of learned R1/R2 matrices (None = random Hadamard)."""

    online_compensation: bool | None = None
    """R4, and the only setting that decides about it: rotate the input of every ``down_proj`` by a Hadamard matrix.
    The weight holds one half, an online transform in front of the linear is the other (CLI ``--no-r4`` to leave it
    out). It has nothing to do with ReQuant's ``requant.compensation``.
    ``None`` becomes True with ``mode=quarot`` and False with ``mode=spinquant``, which has ``spinquant_r4``.
    ``scheme=local`` ignores it and transforms the input of ``down_proj`` anyway."""

    cross_head_hadamard: bool | None = _option(None)
    """Mix the attention heads in front of the output projection (``o_proj``, ``out_proj`` of a GatedDeltaNet)
    with an online Hadamard transform across them, whose inverse the weight holds (CLI
    ``--no-cross-head-hadamard``). R2 and it are the full Hadamard matrix QuaRot puts in front of ``o_proj``.
    ``None`` becomes True with ``mode=quarot``, the only mode that has it. A model whose number of heads has no
    Hadamard matrix (14, for example) is rotated without it. ``scheme=local`` has ``attention_output`` instead."""

    qk_hadamard: bool | None = _option(None)
    """R3: rotate queries and keys behind the position embedding by one Hadamard matrix, which the attention scores
    do not see, so that a key is quantized in rotated coordinates. Acts only while the K cache is quantized
    (``quant.k_bits`` < 16; CLI ``--no-qk-hadamard`` quantizes the keys as they are). ``None`` becomes True with
    ``mode=quarot``; ``mode=spinquant`` has ``spinquant_r3``."""

    #: No setting, and no field: what a run found that the model gets. ``scheme`` (``global`` or ``local``) and, with the
    #: first, ``r1``, ``r2`` (not if every attention gates its output) and ``untied_head`` (R1 on tied embeddings).
    applied = None

    tie_gating: bool = False
    """For tied-embedding models, skip LN fusion and the R1 residual rotation,
    keeping R2 and the online transforms (R4, across the heads, R3). When False,
    untie the head and apply the full rotation: the checkpoint then stores an
    ``lm_head`` of its own (CLI ``--tie-gating`` to keep the embeddings tied)."""

    spinquant_r1: bool = True
    """SpinQuant: apply the R1 residual/hidden rotation."""

    spinquant_r2: bool = True
    """SpinQuant: apply the R2 head-dim (v/o) rotation."""

    spinquant_r3: bool = False
    """SpinQuant: apply the online R3 (post-RoPE Q/K) rotation."""

    spinquant_r4: bool = False
    """SpinQuant: apply the online R4 (down_proj input) rotation.

    ``online_compensation=True`` together with ``mode=spinquant`` asks for it, too.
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

    def __post_init__(self) -> None:
        super().__post_init__()
        self._settle_online()

    def _settle_online(self) -> None:
        """The switches of the online rotations nobody set: on with QuaRot, whose parts they are."""
        quarot = self.mode == RotationMode.quarot
        for name in _ONLINE_SWITCHES:
            if getattr(self, name) is None:
                setattr(self, name, quarot)
        if quarot and not self.rotate_mlp:
            self.online_compensation = False

    def _merge(self, overrides):
        # A few configurations of December 2026 name this field of another mode, unset.
        overrides = {k: v for k, v in overrides.items() if k != "input_scale_path" or v is not None}
        if str(overrides.get("mode", self.mode)) != str(self.mode):  # defaults of the other mode
            overrides = {**dict.fromkeys(_ONLINE_SWITCHES), **overrides}
        merged = super()._merge(overrides)
        merged._settle_online()
        return merged

    @property
    def rotates_down_input(self) -> bool:
        """Former name of ``online_compensation`` for reading, with the value it always had. Not used in this repository."""
        return bool(self.online_compensation and self.rotate_mlp)

    @property
    def mixes_heads(self) -> bool:
        """An online Hadamard transform across the heads in front of the attention output projection."""
        return bool(self.cross_head_hadamard and self.rotate_attention)

    @property
    def needs_runtime_hadamard(self) -> bool:
        """Whether the exported weights compute the right function only behind online Hadamard wrappers.

        ``scheme=auto`` depends on the model; this is the answer for one with a plain residual stream. R3 is not
        in the weights: it belongs to the quantization of the K cache.
        """
        if self.scheme == RotationScheme.around_linears:
            return True
        return self.mode == RotationMode.quarot and bool(self.online_compensation or self.mixes_heads)
