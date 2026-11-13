"""Joint Q/K refinement as the Phase-2 solver of ``q_proj`` / ``k_proj`` in the GPTQ-family driver.

With ``quant.requant.qk.mode=alternating`` the attention input group
(``q_proj``, ``k_proj``, ``v_proj``) of every block is solved as::

    statistics (one forward, H / dXXT shared by the group)
    -> GPTQ Phase-1 of q, k, v (q / k create no ReQuant job)
    -> ordinary ReQuant of v                       (``requant.strategy``)
    -> joint alternating refinement of q / k codes (this module)
    -> next group (o_proj statistics see the final q / k / v)

The joint objective (``requant.qk.objective``) compares the student's
attention with the teacher's:

* ``attention_kl`` (default): the full teacher-to-student attention KL over
  every visible key. Block statistics propose moves and every proposed code is
  verified exactly against the latest committed state (``acceptance=scalar``,
  default) or a whole block at once (``acceptance=block``);
* ``attention_prob_mse``: half squared post-softmax probability error, same
  solver;
* ``teacher_topk_kl_surrogate`` (legacy, explicit only): the second-order
  expansion of the attention KL at the teacher, ``sum_heads sum_t sum_(u in
  top-k) p*_tu (delta_tu - mean_p* delta_t)^2`` with ``delta = q.k - q*.k*``
  (scaled), over each query's ``topk`` largest teacher probabilities;
* ``logit`` (legacy, explicit only): the raw squared error of the pre-softmax
  logits over the visible token pairs (the original objective; with large
  q / k biases it trades the attention pattern for row-constant logit error).

* ``gla_readout_mse`` (Gated Linear Attention layers only, explicit): the
  teacher-student pre-normalization head-readout MSE, descended with ReQuant's
  parallel greedy strategy in ``requant.qk.order`` (``qk``: Q with the current
  K, then K with the updated Q): every move's gain is exact (Eq. 4 with
  stored-weight displacements), each step applies the best move of every
  head's row of one output channel, and a move is accepted only when the MSE
  falls by more than ``requant.qk.tau`` (mean-MSE units); at most
  ``requant.qk.rounds * in_features`` steps per channel. The statistics and
  the greedy solve stay on the device; on CUDA each channel's solve is one
  Triton launch. ``requant.qk.readout_metric="postnorm"`` measures the
  readout error to first order after the per-head output RMSNorm instead
  (the metric is the teacher's, so moves are still scored exactly). See
  :mod:`auto_quant.kernels.gla_readout`, :mod:`auto_quant.kernels.gla_greedy`
  and :class:`GLAReadoutStep`.

The old alias ``softmax`` is rejected as ambiguous. ``proj_weight`` (legacy
objectives) adds a term that keeps the projections near the teacher's. With
``guard`` (default for the legacy objectives, off for the full ones) each
sweep is kept only if the attention block's output error on the calibration
windows does not rise (student inputs and the block's current weights vs the
full-precision block on the full-precision stream); a rejected sweep is rolled
back.

The vectors are:

* student ``q`` / ``k``: the quantized projections applied to the inputs the
  student's ``q_proj`` / ``k_proj`` actually receive in this run (captured
  during the group's statistics forward), with bias, optional per-head
  RMSNorm and RoPE;
* teacher ``q*`` / ``k*``: the full-precision projections (weights cloned
  before Phase-1) applied to the full-precision stream's inputs of the same
  windows (``FPInputsCache``, captured before anything in the block is
  quantized).

Under QuaRot both streams are the rotated model: rotation is applied to the
model before calibration (or on hydrate when streaming), so teacher and
student inputs and weights share the rotated basis and the online
``down_proj`` Hadamard runs in both forwards. ``q.k`` is invariant to the
residual rotation, so the objective is the unrotated model's.

Data parallel: each rank keeps its calibration shard. The solver's token sums
(per column block: half-gradient and Gram; RMSNorm path: candidate deltas;
the guard's error sums) are all-reduced, every rank takes the same decisions
and applies them to its own tokens, and a checksum confirms that every rank
ends with the same codes. No rank's result is broadcast over another's.
"""

from __future__ import annotations

import copy
import logging
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from auto_quant.algorithms.quantization.act import unwrap_weight_module
from auto_quant.kernels.gla_readout import (
    DEFAULT_BOUND_FACTOR,
    DEFAULT_GLA_ORDER,
    DEFAULT_GLA_READOUT_METRIC,
    DEFAULT_GLA_VERIFY,
    GLAReadoutData,
    gla_chunk_readout,
    gla_readout_refine,
    reference_readout,
)
from auto_quant.kernels.qk_refine import (
    DEFAULT_QK_ACCEPTANCE,
    DEFAULT_QK_OBJECTIVE,
    FULL_QK_OBJECTIVES,
    GLA_QK_OBJECTIVE,
    QKCalibration,
    QKSide,
    alternating_qk_refine,
    normalize_qk_mode,
    project_dense,
    qk_logit_loss,
    qk_objective_label,
    resolve_gla_options,
    resolve_qk_objective,
)
from auto_quant.kernels.requant import _recover_w_int

logger = logging.getLogger("auto_quant")

#: Working precision of the joint solver (tests may switch to ``torch.float64``).
KERNEL_DTYPE = torch.float32
#: Largest relative error tolerated when attention rebuilt from the solver's
#: q / k formula is compared with the attention module (fp32).
MAPPING_TOLERANCE = 1e-3
_FUSED_ATTENTION_LEAVES = {"qkv_proj", "query", "key", "att_proj", "query_key_value", "Wqkv", "c_attn"}


@dataclass(frozen=True)
class JointQKSettings:
    """Resolved joint-solver settings (see :func:`joint_qk_settings`)."""

    rounds: int
    radius: int
    block: int
    objective: str = DEFAULT_QK_OBJECTIVE
    topk: Optional[int] = None
    temperature: Optional[float] = None
    proj_weight: float = 0.0
    guard: bool = False
    acceptance: Optional[str] = DEFAULT_QK_ACCEPTANCE
    tile: int = 32
    max_displacement: Optional[int] = None
    proposal_budget: int = 0
    exact_budget: int = 0
    diagnostic_limit: int = 0
    near_zero: float = 1e-10
    accept_atol: float = 1e-12
    order: str = DEFAULT_GLA_ORDER
    """``gla_readout_mse`` only: side order of the greedy solve."""
    tau: float = 0.0
    """``gla_readout_mse`` only: minimum readout-MSE decrease of an accepted move (mean-MSE units)."""
    verify: str = DEFAULT_GLA_VERIFY
    bound_factor: float = DEFAULT_BOUND_FACTOR
    readout_metric: str = DEFAULT_GLA_READOUT_METRIC
    """``gla_readout_mse`` only: ``prenorm`` (head-readout MSE) or ``postnorm`` (first-order post-RMSNorm error)."""

    @property
    def gla(self) -> bool:
        return self.objective == GLA_QK_OBJECTIVE


def _qk_hparams(config):
    return getattr(getattr(config, "requant", None), "qk", None)


def joint_qk_requested(config) -> bool:
    qk = _qk_hparams(config)
    return qk is not None and normalize_qk_mode(qk.mode) == "alternating"


def joint_qk_settings(config, *, driver: str) -> Optional[JointQKSettings]:
    """Validated joint Q/K settings of ``config``, or ``None`` when the mode is ``independent``.

    Raises for combinations whose semantics the joint solver does not
    reproduce, instead of falling back to ordinary ReQuant silently.
    """
    if not joint_qk_requested(config):
        return None
    qk = _qk_hparams(config)
    if not bool(getattr(config, "use_requant", False)):
        raise ValueError(
            "requant.qk.mode=alternating replaces ReQuant Phase-2 of q_proj / k_proj and "
            "needs ReQuant enabled (use_requant / --requant)."
        )
    algorithm = str(getattr(config, "algorithm", ""))
    if driver != "gptq_family" or algorithm not in ("gptq", "gptaq"):
        raise NotImplementedError(
            "requant.qk.mode=alternating is implemented for the GPTQ / GPTAQ + ReQuant "
            f"driver; got algorithm={algorithm!r}. Use requant.qk.mode=independent."
        )
    if int(getattr(config, "a_bits", 16)) < 16:
        raise NotImplementedError(
            "requant.qk.mode=alternating models full-precision q_proj / k_proj inputs "
            "(A16). With a_bits < 16 ReQuant aligns same-residual quantized activations, "
            "which the joint objective does not reproduce; W4A4 is not supported."
        )
    rotation = getattr(config, "rotation", None)
    if rotation is not None and getattr(rotation, "enabled", False):
        mode = str(getattr(rotation, "mode", "quarot"))
        if mode != "quarot":
            raise NotImplementedError(
                f"requant.qk.mode=alternating is validated with QuaRot rotation only; got {mode!r}."
            )
    try:
        options = resolve_qk_objective(
            getattr(qk, "objective", None), topk=getattr(qk, "topk", None),
            temperature=getattr(qk, "temperature", None), proj_weight=getattr(qk, "proj_weight", 0.0),
            guard=getattr(qk, "guard", None), acceptance=getattr(qk, "acceptance", None))
        gla = resolve_gla_options(options.objective, order=getattr(qk, "order", None), tau=getattr(qk, "tau", None),
                                  verify=getattr(qk, "verify", None), bound_factor=getattr(qk, "bound_factor", None),
                                  readout_metric=getattr(qk, "readout_metric", None))
    except ValueError as err:
        raise ValueError(f"requant.qk: {err}") from err
    gla_fields = {} if gla is None else dict(order=gla.order, tau=gla.tau, verify=gla.verify,
                                             bound_factor=gla.bound_factor, readout_metric=gla.readout_metric)
    settings = JointQKSettings(
        int(qk.rounds), int(qk.radius), int(qk.block),
        objective=options.objective, topk=options.topk, temperature=options.temperature,
        proj_weight=options.proj_weight, guard=options.guard, acceptance=options.acceptance,
        **{key: getattr(qk, key, field.default) for key, field in JointQKSettings.__dataclass_fields__.items()
           if key in ("tile", "max_displacement", "proposal_budget", "exact_budget", "diagnostic_limit", "near_zero", "accept_atol")},
        **gla_fields,
    )
    if settings.rounds < 1 or settings.radius < 1 or settings.block < 1:
        raise ValueError(f"requant.qk rounds / radius / block must be >= 1; got {settings}")
    return settings


# -- Attention geometry ----------------------------------------------------------


@dataclass
class QKPair:
    """The ``q_proj`` / ``k_proj`` of one attention module, as the solver sees it."""

    q: str
    k: str
    attn: nn.Module
    n_heads: int
    n_kv: int
    head_dim: int
    window: Optional[int]

    @property
    def names(self) -> Tuple[str, str]:
        return self.q, self.k


def _norm_params(norm) -> Tuple[Optional[torch.Tensor], float]:
    if norm is None:
        return None, 1e-6
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
    return norm.weight.detach(), float(eps)


def find_qk_pair(layer: nn.Module, linears: Dict[str, nn.Module], names: Sequence[str]) -> Optional[QKPair]:
    """The pair this sequential group holds, ``None`` if it holds neither projection.

    Raises when the group's attention projections cannot be refined jointly
    (fused QKV, only one of the pair quantized, gated or partial projections).
    """
    leaves = {name.rsplit(".", 1)[-1]: name for name in names}
    has_q, has_k = "q_proj" in leaves, "k_proj" in leaves
    if not (has_q or has_k):
        fused = sorted(_FUSED_ATTENTION_LEAVES & set(leaves))
        if fused:
            raise NotImplementedError(
                f"requant.qk.mode=alternating needs separate q_proj / k_proj; group {list(names)} "
                f"uses fused attention projections {fused}."
            )
        return None
    if has_q != has_k:
        raise ValueError(
            f"requant.qk.mode=alternating needs q_proj and k_proj quantized together; group "
            f"{list(names)} holds only one of them (check ignore_layers)."
        )
    q, k = leaves["q_proj"], leaves["k_proj"]
    parent = q.rsplit(".", 1)[0] if "." in q else ""
    if (k.rsplit(".", 1)[0] if "." in k else "") != parent:
        raise ValueError(f"{q} and {k} belong to different modules")
    attn = layer.get_submodule(parent) if parent else layer
    if _is_gla(attn):
        raise NotImplementedError(
            f"{parent or 'the attention module'} is Gated Linear Attention; its q_proj / k_proj take "
            f"requant.qk.objective={GLA_QK_OBJECTIVE} (the softmax-attention objectives do not apply)."
        )
    q_lin = unwrap_weight_module(linears[q])
    k_lin = unwrap_weight_module(linears[k])
    head_dim = getattr(attn, "head_dim", None)
    cfg = getattr(attn, "config", None)
    if head_dim is None and cfg is not None:
        head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    if not head_dim:
        raise NotImplementedError(f"cannot determine the head size of {parent or 'the attention module'}")
    head_dim = int(head_dim)

    def _count(cfg_name, attrs, fallback):
        for source, names_ in ((cfg, (cfg_name,)), (attn, attrs)):
            for attr in names_:
                value = getattr(source, attr, None) if source is not None else None
                if isinstance(value, int) and value > 0:
                    return value
        return fallback

    n_heads = _count("num_attention_heads", ("num_heads", "n_heads", "num_attention_heads"),
                     q_lin.out_features // head_dim)
    n_kv = _count("num_key_value_heads", ("num_key_value_heads", "num_kv_heads", "n_kv_heads"),
                  k_lin.out_features // head_dim)
    if q_lin.out_features != n_heads * head_dim or k_lin.out_features != n_kv * head_dim or n_heads % n_kv:
        raise NotImplementedError(
            f"{q} / {k} have {q_lin.out_features} / {k_lin.out_features} outputs, expected "
            f"{n_heads} x {head_dim} / {n_kv} x {head_dim} (gated or non-standard attention is not "
            "supported by requant.qk.mode=alternating)."
        )
    if q_lin.in_features != k_lin.in_features:
        raise NotImplementedError(f"{q} and {k} read different input sizes")
    window = getattr(attn, "sliding_window", None)
    window = int(window) if window else None
    return QKPair(q, k, attn, n_heads, n_kv, head_dim, window)


def _rope_tables(kwargs: dict, head_dim: int, T: int, device):
    pe = kwargs.get("position_embeddings")
    if pe is None:
        return None, None
    cos, sin = pe
    cos = cos.to(device=device, dtype=torch.float32)
    sin = sin.to(device=device, dtype=torch.float32)
    if cos.dim() == 2:
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    if cos.shape[-1] != head_dim or cos.shape[-2] != T:
        raise NotImplementedError(
            f"RoPE tables are shaped {tuple(cos.shape)}; requant.qk.mode=alternating supports "
            f"full rotate-half RoPE over head_dim={head_dim} and seqlen={T}."
        )
    # Every calibration window spans positions 0..T-1: one table serves all of them.
    return cos[:1].contiguous(), sin[:1].contiguous()


def _float_mask(mask, device):
    if mask is None or not torch.is_tensor(mask):
        return mask
    mask = mask.to(device)
    return mask.float() if mask.is_floating_point() else mask


@torch.no_grad()
def attention_mapping_error(pair: QKPair, X: torch.Tensor, cos, sin, attention_mask, weights) -> float:
    """Relative error of attention rebuilt from the solver's q / k formula vs the module.

    ``X`` (``[1, T, d]``) is one window's attention input. ``weights`` holds
    the q / k projection weights and biases to rebuild with (the module's
    current ones). Runs a float32 copy of the module, so head layout, GQA,
    bias, RMSNorm, RoPE, the causal / sliding-window mask and the softmax
    scale are all checked against what the model really computes.
    """
    attn = copy.deepcopy(pair.attn).float()
    X = X.float()
    try:
        ref = attn(hidden_states=X, position_embeddings=None if cos is None else (cos, sin),
                   attention_mask=_float_mask(attention_mask, X.device))[0]
    except TypeError as exc:
        raise NotImplementedError(
            f"{type(pair.attn).__name__} does not take the Hugging Face attention arguments "
            "(hidden_states, position_embeddings, attention_mask); requant.qk.mode=alternating "
            "cannot verify it."
        ) from exc
    h, T = pair.head_dim, X.shape[1]
    q_norm, k_norm = _norm_params(getattr(attn, "q_norm", None)), _norm_params(getattr(attn, "k_norm", None))
    q, _ = project_dense(X, weights["q_w"], weights["q_b"], pair.n_heads, h, cos, sin, torch.float32,
                         norm_weight=q_norm[0], norm_eps=q_norm[1])
    k, _ = project_dense(X, weights["k_w"], weights["k_b"], pair.n_kv, h, cos, sin, torch.float32,
                         norm_weight=k_norm[0], norm_eps=k_norm[1])
    rep = pair.n_heads // pair.n_kv
    v = attn.v_proj(X).view(1, T, pair.n_kv, h).permute(2, 0, 1, 3)  # [Hk, 1, T, h]
    k = k.repeat_interleave(rep, 0)
    v = v.repeat_interleave(rep, 0)
    logits = torch.matmul(q[:, 0], k[:, 0].transpose(-1, -2)) * float(getattr(attn, "scaling", h ** -0.5))
    t = torch.arange(T, device=X.device)
    visible = t.unsqueeze(1) >= t.unsqueeze(0)
    if pair.window is not None:
        visible &= (t.unsqueeze(1) - t.unsqueeze(0)) < pair.window
    from auto_quant.kernels.qk_attention import masked_log_probs, visible_mask
    calib = QKCalibration(X, q.permute(1, 2, 0, 3), k.permute(1, 2, 0, 3), cos, sin,
                          window=pair.window, attention_mask=attention_mask)
    probs = torch.zeros_like(logits)
    for head in range(pair.n_heads):
        visible, bias = visible_mask(calib, 0, head, 0, T, device=X.device, dtype=X.dtype)
        probs[head] = masked_log_probs(logits[head] + bias, visible)[1]
    out = torch.matmul(probs, v[:, 0]).permute(1, 0, 2).reshape(1, T, pair.n_heads * h)
    out = attn.o_proj(out)
    return float((out - ref).abs().max() / ref.abs().max().clamp_min(1e-30))


# -- Grid ------------------------------------------------------------------------


def side_on_grid(
    weight: torch.Tensor,
    quantizer,
    n_heads: int,
    head_dim: int,
    *,
    bias: Optional[torch.Tensor],
    norm,
    device,
    name: str = "weight",
) -> Tuple[QKSide, Tuple[int, int]]:
    """Integer codes and expanded grid of a fake-quantized projection, plus its code range.

    Raises unless ``(codes - zero) * scale`` reproduces ``weight`` bit for bit
    in its dtype, i.e. unless the weight really is on the quantizer's grid.
    """
    W = weight.detach().to(device=device, dtype=torch.float32)
    W_int = _recover_w_int(W, quantizer)
    scale, zero = quantizer.expanded_params(W.shape[1], device=device)
    scale = scale.float().expand_as(W).contiguous()
    maxq = int(quantizer.maxq.item())
    if quantizer.sym:
        zero = torch.zeros_like(W)
        bounds = (-(maxq + 1), maxq)
    else:
        zero = zero.float().expand_as(W).contiguous()
        bounds = (0, maxq)
    norm_weight, norm_eps = _norm_params(norm)
    side = QKSide(
        W_int, scale, zero, n_heads, head_dim,
        bias=None if bias is None else bias.detach().to(device=device, dtype=torch.float32),
        norm_weight=None if norm_weight is None else norm_weight.to(device=device, dtype=torch.float32),
        norm_eps=norm_eps,
    )
    rebuilt = side.dequant(torch.float32).to(weight.dtype)
    mismatched = int((rebuilt != weight.detach().to(device)).sum())
    if mismatched:
        raise ValueError(
            f"{mismatched} entries of {name} are not reproduced by its quantizer grid; "
            "the weights and quantizer do not belong together"
        )
    return side, bounds


# -- Distributed helpers ---------------------------------------------------------


def _comm(dpc, device):
    import torch.distributed as dist

    from auto_quant.utils.distributed import _comm_device

    return _comm_device(device) if dist.get_backend(dpc.group) == "nccl" else torch.device("cpu")


def sum_reducer(dpc, device) -> Optional[Callable[[torch.Tensor], torch.Tensor]]:
    """``reduce(t)``: ``t`` summed over every rank (identical result everywhere); ``None`` single-process.

    The returned tensor may share storage with ``t``.
    """
    if dpc is None or not dpc.enabled:
        return None
    import torch.distributed as dist

    comm = _comm(dpc, device)

    def reduce(t: torch.Tensor) -> torch.Tensor:
        buf = t.contiguous() if t.device == comm else t.to(comm)
        dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=dpc.group)
        return buf if buf.device == t.device else buf.to(t.device)

    return reduce


def _all_reduce_max(value: float, dpc, device) -> float:
    if dpc is None or not dpc.enabled:
        return value
    import torch.distributed as dist

    buf = torch.tensor([value], dtype=torch.float64, device=_comm(dpc, device))
    dist.all_reduce(buf, op=dist.ReduceOp.MAX, group=dpc.group)
    return float(buf.item())


def assert_ranks_agree(codes: Sequence[torch.Tensor], dpc, device, label: str) -> None:
    """Raise unless every rank holds the same integer codes (exact checksum)."""
    if dpc is None or not dpc.enabled:
        return
    import torch.distributed as dist

    sums = []
    for W_int in codes:
        flat = W_int.detach().reshape(-1).to(torch.float64)
        weights = (torch.arange(flat.numel(), device=flat.device, dtype=torch.float64) % 9973) + 1
        sums.extend([flat.sum(), (flat * weights).sum()])
    comm = _comm(dpc, device)
    digest = torch.stack(sums).to(comm)
    gathered = [torch.empty_like(digest) for _ in range(dpc.world_size)]
    dist.all_gather(gathered, digest, group=dpc.group)
    if any(not torch.equal(g, gathered[0]) for g in gathered):
        raise RuntimeError(f"{label}: ranks finished joint Q/K refinement with different codes")


# -- Attention-output guard -------------------------------------------------------


def module_attention(attn: nn.Module, kwargs_for: Callable[[int], dict]) -> Callable[[torch.Tensor], torch.Tensor]:
    """``forward(X)``: the attention module's output (after ``o_proj``) for windows ``X`` ``[B, T, d]``.

    ``kwargs_for(B)`` returns the module's ``position_embeddings`` /
    ``attention_mask`` for a batch of ``B`` windows.
    """

    def forward(X: torch.Tensor) -> torch.Tensor:
        kwargs = kwargs_for(X.shape[0])
        return attn(hidden_states=X, position_embeddings=kwargs.get("position_embeddings"),
                    attention_mask=kwargs.get("attention_mask"))[0]

    return forward


@torch.no_grad()
def attention_output(forward, X: torch.Tensor, *, chunk: int = 8, out_device=None) -> torch.Tensor:
    """``forward`` applied to the windows ``X`` (``[S, T, d]``) in chunks, stacked on ``out_device``."""
    out = None
    for s0 in range(0, X.shape[0], chunk):
        o = forward(X[s0:s0 + chunk])
        if out is None:
            out = torch.empty(X.shape[0], *o.shape[1:], dtype=o.dtype, device=out_device or o.device)
        out[s0:s0 + chunk] = o
    return out


def _square_sum(t: torch.Tensor) -> float:
    # float32 on the device (MPS has no float64), accumulated in float64 on the host.
    return float(t.float().square().sum().cpu().double())


class AttentionOutputGuard:
    """Keeps a joint Q/K sweep only if the attention block's output error does not rise.

    The error is ``sum ||O - O*||^2 / sum ||O*||^2`` over the calibration
    windows (of every rank with ``reduce``): ``O`` is ``forward`` of the
    student inputs ``X`` with the sides' current codes written into
    ``projections`` (the block's other weights as they are), ``O*`` the
    full-precision teacher's output. Called by the solver after every sweep
    that moved codes; returns whether to keep it. ``start`` / ``best`` /
    ``log`` record the errors.
    """

    def __init__(self, forward, projections, sides, X, target, *, reduce=None, chunk: int = 8):
        if X.shape[0] != target.shape[0]:
            raise ValueError("the guard's inputs and teacher outputs hold different numbers of windows")
        self.forward, self.projections, self.sides = forward, projections, sides
        self.X, self.target, self.reduce, self.chunk = X, target, reduce, chunk
        self.ref = self._total(sum(_square_sum(target[s0:s0 + chunk]) for s0 in range(0, X.shape[0], chunk)))
        self.log: list = []
        self.start = self.best = self.error()

    def _total(self, value: float) -> float:
        if self.reduce is None:
            return value
        return float(self.reduce(torch.tensor([value], dtype=torch.float64))[0])

    @torch.no_grad()
    def error(self) -> float:
        for side, lin in zip(self.sides, self.projections):
            lin.weight.data.copy_(side.dequant(torch.float32).to(lin.weight.dtype))
        num = 0.0
        for s0 in range(0, self.X.shape[0], self.chunk):
            o = self.forward(self.X[s0:s0 + self.chunk])
            num += _square_sum(o.float() - self.target[s0:s0 + self.chunk].to(o.device).float())
        return self._total(num) / max(self.ref, 1e-300)

    def __call__(self, side: str) -> bool:
        err = self.error()
        keep = err <= self.best
        self.log.append(dict(side=side, error=err, best=self.best, kept=keep))
        if keep:
            self.best = err
        return keep


# -- One block ---------------------------------------------------------------------


class JointQKStep:
    """Joint Q/K refinement of one attention block inside the pipeline.

    Usage per block (see the driver's ``_solve_serial_group``):

    1. :meth:`prepare` before the group's statistics forward: clones the FP
       q / k (and, for the guard, v) weights, keeps the FP stream's inputs and
       checks the solver's attention formula against the module;
    2. :meth:`capture_student` around the statistics forward: records the
       inputs ``q_proj`` / ``k_proj`` receive in the student;
    3. :meth:`solve` after Phase-1 and the group's other Phase-2 (every rank,
       with those weights and the quantizers synchronized): teacher vectors
       (and, for the guard, the FP block's attention output), joint
       refinement, write-back.
    """

    #: Softmax attention solves right after its group (``o_proj`` statistics follow).
    deferrable = False

    def defers_past(self, names: Sequence[str]) -> bool:
        return False

    def __init__(self, pair: QKPair, linears, settings: JointQKSettings, *, layer_idx, dev, store_device, dpc):
        self.pair = pair
        self.q_lin = unwrap_weight_module(linears[pair.q])
        self.k_lin = unwrap_weight_module(linears[pair.k])
        self.settings = settings
        self.layer_idx = layer_idx
        self.dev = torch.device(dev)
        self.store_device = torch.device(store_device)
        self.dpc = dpc
        self._fp_inputs: Optional[list] = None
        self._fp_weights: Optional[dict] = None
        self._student: Optional[torch.Tensor] = None
        self._rows = 0
        self._ctx = None
        self.cos = self.sin = None
        self.stats: dict = {}

    @property
    def names(self) -> Tuple[str, str]:
        return self.pair.names

    def _v_linear(self) -> Optional[nn.Module]:
        v = getattr(self.pair.attn, "v_proj", None)
        return None if v is None else unwrap_weight_module(v)

    @torch.no_grad()
    def prepare(self, fp_inputs: Sequence[torch.Tensor], ctx, n_rows: int, seqlen: int) -> None:
        """Before Phase-1: FP weights, FP-stream inputs (``FPInputsCache`` entries) and RoPE."""
        settings, attn = self.settings, self.pair.attn
        has_norm = getattr(attn, "q_norm", None) is not None or getattr(attn, "k_norm", None) is not None
        if has_norm and (settings.objective == "teacher_topk_kl_surrogate" or settings.proj_weight):
            raise NotImplementedError(
                f"layer {self.layer_idx}: {type(attn).__name__} normalizes q / k per head (RMSNorm); "
                f"requant.qk.objective={settings.objective} / proj_weight={settings.proj_weight} support "
                "linear q / k projections only. Use objective=attention_kl (default), or the legacy "
                "objective=logit with proj_weight=0."
            )
        self._fp_weights = {
            "q_w": self.q_lin.weight.detach().clone(),
            "q_b": None if self.q_lin.bias is None else self.q_lin.bias.detach().clone(),
            "k_w": self.k_lin.weight.detach().clone(),
            "k_b": None if self.k_lin.bias is None else self.k_lin.bias.detach().clone(),
        }
        if settings.guard:
            v_lin = self._v_linear()
            if v_lin is None:
                raise NotImplementedError(
                    f"layer {self.layer_idx}: requant.qk.guard needs the attention module's v_proj; "
                    "disable the guard for this model."
                )
            # Before Phase-1 of the group: still the FP weight.
            self._fp_weights["v_w"] = v_lin.weight.detach().clone()
        self._ctx = ctx
        self._fp_inputs = list(fp_inputs)
        cached = sum(x.shape[-1] for x in self._fp_inputs)
        if cached != n_rows * seqlen:
            raise RuntimeError(
                f"layer {self.layer_idx}: the FP input cache holds {cached} tokens for "
                f"{self.pair.q}, expected {n_rows} x {seqlen}"
            )
        _, kwargs = ctx.resized(self.layer_idx, 1)
        self.cos, self.sin = _rope_tables(kwargs, self.pair.head_dim, seqlen, self.dev)
        error = 0.0
        if self._fp_inputs:
            X1 = self._fp_inputs[0][:, :seqlen].t().unsqueeze(0).to(self.dev)
            error = attention_mapping_error(
                self.pair, X1, self.cos, self.sin, kwargs.get("attention_mask"),
                {k: (None if v is None else v.float()) for k, v in self._fp_weights.items()},
            )
        error = _all_reduce_max(error, self.dpc, self.dev)
        self.stats["mapping_error"] = error
        if not error <= MAPPING_TOLERANCE:
            raise NotImplementedError(
                f"layer {self.layer_idx}: attention rebuilt from the joint Q/K solver's formula "
                f"differs from {type(self.pair.attn).__name__} by {error:.2e} (relative). This "
                "attention variant (mask, scaling, normalization, gating or rotary layout) is "
                "not supported by requant.qk.mode=alternating."
            )
        self._rows = n_rows
        self._seqlen = seqlen
        d = self.q_lin.in_features
        self._student = torch.empty(n_rows, seqlen, d, dtype=self.q_lin.weight.dtype, device=self.store_device)
        self._filled = 0

    @contextmanager
    def capture_student(self):
        """Record ``q_proj``'s inputs (shared with ``k_proj``) during the statistics forward."""
        T = self._seqlen

        def hook(_module, args):
            if not args:
                return
            x = args[0].detach()
            x = x.reshape(-1, T, x.shape[-1])
            stop = self._filled + x.shape[0]
            if stop > self._rows:
                raise RuntimeError(f"layer {self.layer_idx}: {self.pair.q} was called more often than expected")
            self._student[self._filled:stop].copy_(x)
            self._filled = stop

        handle = self.q_lin.register_forward_pre_hook(hook)
        try:
            yield
        finally:
            handle.remove()
        if self._filled != self._rows:
            raise RuntimeError(
                f"layer {self.layer_idx}: captured {self._filled}/{self._rows} student windows for {self.pair.q}"
            )

    def _forward(self) -> Callable[[torch.Tensor], torch.Tensor]:
        return module_attention(self.pair.attn, lambda B: self._ctx.resized(self.layer_idx, B)[1])

    @contextmanager
    def _fp_attention(self):
        """The attention module with its FP q / k / v weights (restored on exit)."""
        w = self._fp_weights
        lins = [(self.q_lin, w["q_w"]), (self.k_lin, w["k_w"]), (self._v_linear(), w["v_w"])]
        saved = [lin.weight.detach().clone() for lin, _ in lins]
        try:
            for lin, fp in lins:
                lin.weight.data.copy_(fp)
            yield
        finally:
            for (lin, _), old in zip(lins, saved):
                lin.weight.data.copy_(old)

    @torch.no_grad()
    def _teacher(self, dtype, *, outputs: bool = False):
        """Head-major ``(q*, k*)``, ``[heads, S, T, h]``, from the FP inputs and FP weights.

        With ``outputs``, also the FP attention block's output ``[S, T, hidden]``
        (module dtype, on the store device) for the guard; otherwise ``None``.
        """
        pair, T = self.pair, self._seqlen
        attn = pair.attn
        q_norm, k_norm = _norm_params(getattr(attn, "q_norm", None)), _norm_params(getattr(attn, "k_norm", None))
        S = self._rows
        q_ref = torch.empty(pair.n_heads, S, T, pair.head_dim, dtype=dtype, device=self.dev)
        k_ref = torch.empty(pair.n_kv, S, T, pair.head_dim, dtype=dtype, device=self.dev)
        w = self._fp_weights
        forward = self._forward() if outputs else None
        chunks = []
        row = 0
        with self._fp_attention() if outputs else nullcontext():
            while self._fp_inputs:
                xt = self._fp_inputs.pop(0)  # [d, B*T]; released as soon as it is projected
                X = xt.t().to(device=self.dev).reshape(-1, T, xt.shape[0])
                B = X.shape[0]
                q_ref[:, row:row + B] = project_dense(X, w["q_w"], w["q_b"], pair.n_heads, pair.head_dim,
                                                      self.cos, self.sin, dtype,
                                                      norm_weight=q_norm[0], norm_eps=q_norm[1])[0]
                k_ref[:, row:row + B] = project_dense(X, w["k_w"], w["k_b"], pair.n_kv, pair.head_dim,
                                                      self.cos, self.sin, dtype,
                                                      norm_weight=k_norm[0], norm_eps=k_norm[1])[0]
                if outputs:
                    chunks.append(attention_output(forward, X.to(self.q_lin.weight.dtype),
                                                   out_device=self.store_device))
                row += B
        target = None
        if outputs:
            target = torch.cat(chunks) if chunks else torch.empty(0, device=self.store_device)
        return q_ref, k_ref, target

    @torch.no_grad()
    def _objective(self, X, q_ref, k_ref, reduce, chunk: int = 8) -> Tuple[float, int]:
        """Global ``(F, pairs)`` of the modules' current q / k weights (as stored)."""
        pair, attn = self.pair, self.pair.attn
        q_norm, k_norm = _norm_params(getattr(attn, "q_norm", None)), _norm_params(getattr(attn, "k_norm", None))
        total, pairs = 0.0, 0
        for s0 in range(0, X.shape[0], chunk):
            Xc = X[s0:s0 + chunk]
            q, _ = project_dense(Xc, self.q_lin.weight, self.q_lin.bias, pair.n_heads, pair.head_dim,
                                 self.cos, self.sin, torch.float32, norm_weight=q_norm[0], norm_eps=q_norm[1])
            k, _ = project_dense(Xc, self.k_lin.weight, self.k_lin.bias, pair.n_kv, pair.head_dim,
                                 self.cos, self.sin, torch.float32, norm_weight=k_norm[0], norm_eps=k_norm[1])
            f, p = qk_logit_loss(q, k, q_ref[:, s0:s0 + chunk], k_ref[:, s0:s0 + chunk], window=pair.window)
            total += f
            pairs += p
        both = torch.tensor([total, float(pairs)], dtype=torch.float64)
        if reduce is not None:
            both = reduce(both)
        return float(both[0]), int(both[1])

    @torch.no_grad()
    def solve(self, q_quantizer, k_quantizer) -> dict:
        """Refine the Phase-1 q / k codes jointly and write the weights back (call on every rank)."""
        started = time.perf_counter()
        pair = self.pair
        reduce = sum_reducer(self.dpc, self.dev)
        attn = pair.attn
        q_side, q_bounds = side_on_grid(
            self.q_lin.weight, q_quantizer, pair.n_heads, pair.head_dim, bias=self.q_lin.bias,
            norm=getattr(attn, "q_norm", None), device=self.dev, name=pair.q)
        k_side, k_bounds = side_on_grid(
            self.k_lin.weight, k_quantizer, pair.n_kv, pair.head_dim, bias=self.k_lin.bias,
            norm=getattr(attn, "k_norm", None), device=self.dev, name=pair.k)
        if q_bounds != k_bounds:
            raise ValueError(f"{pair.q} and {pair.k} use different code ranges {q_bounds} / {k_bounds}")
        dtype = KERNEL_DTYPE
        settings = self.settings
        if settings.objective in FULL_QK_OBJECTIVES:
            q_side.storage_dtype = self.q_lin.weight.dtype
            k_side.storage_dtype = self.k_lin.weight.dtype
        q_ref, k_ref, target = self._teacher(dtype, outputs=settings.guard)
        X = self._student.to(self.dev)
        self._student = None
        F0, n_pairs = self._objective(X, q_ref, k_ref, reduce)
        guard = None
        if settings.guard:
            guard = AttentionOutputGuard(self._forward(), (self.q_lin, self.k_lin), (q_side, k_side), X, target,
                                         reduce=reduce)
        result = alternating_qk_refine(
            q_side, k_side,
            QKCalibration(X, q_ref.permute(1, 2, 0, 3), k_ref.permute(1, 2, 0, 3), self.cos, self.sin,
                          window=pair.window,
                          scaling=float(getattr(pair.attn, "scaling", pair.head_dim ** -0.5)),
                          attention_mask=self._ctx.resized(self.layer_idx, 1)[1].get("attention_mask")),
            min_int=q_bounds[0], max_int=q_bounds[1], radius=settings.radius,
            rounds=settings.rounds, block=settings.block, dtype=dtype, reduce=reduce,
            objective=settings.objective, topk=settings.topk, temperature=settings.temperature,
            proj_weight=settings.proj_weight, guard=guard, acceptance=settings.acceptance,
            tile=settings.tile, max_displacement=settings.max_displacement,
            proposal_budget=settings.proposal_budget, exact_budget=settings.exact_budget,
            diagnostic_limit=settings.diagnostic_limit, near_zero=settings.near_zero, accept_atol=settings.accept_atol,
        )
        for side, lin in ((q_side, self.q_lin), (k_side, self.k_lin)):
            lin.weight.data.copy_(side.dequant(torch.float32).to(lin.weight.dtype))
        assert_ranks_agree([q_side.W_int, k_side.W_int], self.dpc, self.dev, f"layer {self.layer_idx}")
        F1, _ = self._objective(X, q_ref, k_ref, reduce)
        self._fp_weights = None
        self._ctx = None
        h = pair.head_dim
        self.stats.update(
            objective=qk_objective_label(settings.objective), logit_sum_before=F0, logit_sum_after=F1, pairs=n_pairs,
            logit_mse_before=F0 / (h * max(n_pairs, 1)), logit_mse_after=F1 / (h * max(n_pairs, 1)),
            rounds=result["rounds"], seconds=time.perf_counter() - started,
        )
        self.stats.update(acceptance=settings.acceptance, guard_enabled=settings.guard)
        for key in ("objective_before", "objective_after", "proxy_accuracy", "counts", "initial_metrics", "final_metrics",
                    "commit_granularity", "committed_updates", "strict_descent_every_code"):
            if key in result:
                self.stats[key] = result[key]
        if settings.objective == "logit":
            self.stats.update(objective_before=F0, objective_after=F1)
        if "teacher_mass" in result:
            self.stats["teacher_mass"] = result["teacher_mass"]
        if guard is not None:
            self.stats.update(attn_out_err_before=guard.start, attn_out_err_after=guard.best,
                              rolled_back=sum(1 for g in guard.log if not g["kept"]), guard=guard.log)
        return self.stats


def _is_gla(module: nn.Module) -> bool:
    from auto_quant.modeling.gla import is_gla_attention

    return is_gla_attention(module)


# -- Gated Linear Attention ---------------------------------------------------------


@dataclass
class GLAPair:
    """The ``q_proj`` / ``k_proj`` of one GLA layer (affine Q/K projections)."""

    q: str
    k: str
    attn: nn.Module
    n_heads: int
    n_kv: int
    head_k_dim: int
    head_v_dim: int
    scale: float

    @property
    def names(self) -> Tuple[str, str]:
        return self.q, self.k


def find_gla_pair(layer: nn.Module, linears: Dict[str, nn.Module], names: Sequence[str]) -> Optional[GLAPair]:
    """The GLA pair this sequential group holds, ``None`` if it holds neither projection."""
    leaves = {name.rsplit(".", 1)[-1]: name for name in names}
    has_q, has_k = "q_proj" in leaves, "k_proj" in leaves
    if not (has_q or has_k):
        return None
    if has_q != has_k:
        raise ValueError(
            f"requant.qk.objective={GLA_QK_OBJECTIVE} needs q_proj and k_proj quantized together; group "
            f"{list(names)} holds only one of them (check ignore_layers)."
        )
    q, k = leaves["q_proj"], leaves["k_proj"]
    parent = q.rsplit(".", 1)[0] if "." in q else ""
    if (k.rsplit(".", 1)[0] if "." in k else "") != parent:
        raise ValueError(f"{q} and {k} belong to different modules")
    attn = layer.get_submodule(parent) if parent else layer
    if not _is_gla(attn):
        raise NotImplementedError(
            f"requant.qk.objective={GLA_QK_OBJECTIVE} applies to Gated Linear Attention layers with affine "
            f"Q/K projections; {parent or 'the attention module'} is {type(attn).__name__}."
        )
    q_lin, k_lin = unwrap_weight_module(linears[q]), unwrap_weight_module(linears[k])
    H, Hk, dk, dv = int(attn.num_heads), int(attn.num_kv_heads), int(attn.head_k_dim), int(attn.head_v_dim)
    if q_lin.out_features != H * dk or k_lin.out_features != Hk * dk or H % Hk or q_lin.in_features != k_lin.in_features:
        raise NotImplementedError(
            f"{q} / {k} have {q_lin.out_features} / {k_lin.out_features} outputs, expected {H} x {dk} / {Hk} x {dk}"
        )
    return GLAPair(q, k, attn, H, Hk, dk, dv, float(attn.scale))


class GLAReadoutStep(JointQKStep):
    """``gla_readout_mse`` Phase-2 refinement of one GLA layer's q / k codes.

    Same pipeline contract as :class:`JointQKStep` (``prepare`` before the
    group's statistics forward, ``capture_student`` around it, ``solve`` after
    the group's Phase-1 / other Phase-2). The teacher target is the FP layer's
    pre-normalization readout on the FP stream's inputs (FP q / k / v / gate
    weights, cloned before Phase-1). The student keeps its own frozen inputs,
    values and gates (the module's current ``v_proj`` / ``gk_proj``) and only
    the q / k codes move, on their fixed grids. The per-head output RMSNorm
    (not quantized) supplies the post-norm metric (``readout_metric="postnorm"``)
    and, with either metric, the exact calibration post-norm MSE the stats report.
    """

    _TEACHER_MODULES = ("q_proj", "k_proj", "v_proj", "gk_proj")
    #: The solve waits for the gate projections' groups (see :meth:`defers_past`).
    deferrable = True

    def defers_past(self, names: Sequence[str]) -> bool:
        """True if group ``names`` holds only this layer's output / forget gate projections.

        Their inputs are the attention input, independent of the readout, so
        they can be quantized before the solve; the solve then sees the
        deployed forget gates. Any other group (``o_proj`` onward) needs the
        refined q / k first.
        """
        parent = self.pair.q.rsplit(".", 1)[0] + "." if "." in self.pair.q else ""
        gates = (parent + "g_proj", parent + "gk_proj")
        return bool(names) and all(n == gates[0] or n == gates[1] or n.startswith(gates[1] + ".") for n in names)

    @torch.no_grad()
    def prepare(self, fp_inputs: Sequence[torch.Tensor], ctx, n_rows: int, seqlen: int) -> None:
        attn = self.pair.attn
        self._fp_weights = {name: p.detach().clone() for name, p in attn.named_parameters()
                            if name.split(".", 1)[0] in self._TEACHER_MODULES}
        self._ctx = ctx
        self._fp_inputs = list(fp_inputs)
        cached = sum(x.shape[-1] for x in self._fp_inputs)
        if cached != n_rows * seqlen:
            raise RuntimeError(
                f"layer {self.layer_idx}: the FP input cache holds {cached} tokens for "
                f"{self.pair.q}, expected {n_rows} x {seqlen}"
            )
        error = 0.0
        if self._fp_inputs:
            # Chunked readout vs the explicit causal pair sum on a short prefix of the first window.
            X1 = self._fp_inputs[0][:, :min(seqlen, 48)].t().unsqueeze(0).to(self.dev)
            q, k, v, g = attn.streams(X1, dtype=torch.float32)
            rep = self.pair.n_heads // self.pair.n_kv
            k, v, g = (t.repeat_interleave(rep, dim=2) for t in (k, v, g))
            ref = reference_readout(*(t.to("cpu") for t in (q, k, v, g)), self.pair.scale)
            out = _to_cpu64(gla_chunk_readout(q, k, v, g, self.pair.scale))
            error = float((out - ref).abs().max() / ref.abs().max().clamp_min(1e-30))
        error = _all_reduce_max(error, self.dpc, self.dev)
        self.stats["mapping_error"] = error
        if not error <= MAPPING_TOLERANCE:
            raise RuntimeError(f"layer {self.layer_idx}: chunked GLA readout differs from the pair sum by {error:.2e}")
        self._rows = n_rows
        self._seqlen = seqlen
        d = self.q_lin.in_features
        self._student = torch.empty(n_rows, seqlen, d, dtype=self.q_lin.weight.dtype, device=self.store_device)
        self._filled = 0

    @contextmanager
    def _teacher_weights(self):
        params = dict(self.pair.attn.named_parameters())
        saved = {name: params[name].detach().clone() for name in self._fp_weights}
        try:
            for name, fp in self._fp_weights.items():
                params[name].data.copy_(fp)
            yield
        finally:
            for name, old in saved.items():
                params[name].data.copy_(old)

    @torch.no_grad()
    def _readout_streams(self, X: torch.Tensor, *, teacher: bool, chunk: int = 8):
        """Teacher readout ``[S, T, H, dv]`` (``teacher``) or student ``(v, glog)`` for windows ``X``."""
        attn, pair = self.pair.attn, self.pair
        rep = pair.n_heads // pair.n_kv
        outs = []
        with self._teacher_weights() if teacher else nullcontext():
            for s0 in range(0, X.shape[0], chunk):
                q, k, v, g = attn.streams(X[s0:s0 + chunk].to(self.dev), dtype=KERNEL_DTYPE)
                if teacher:
                    k, v, g = (t.repeat_interleave(rep, dim=2) for t in (k, v, g))
                    outs.append(gla_chunk_readout(q, k, v, g, pair.scale))
                else:
                    outs.append((v, g))
        if teacher:
            return torch.cat(outs)
        return torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs])

    def _output_norm(self) -> Tuple[Optional[float], Optional[torch.Tensor]]:
        """``(eps, weight)`` of the layer's per-head output RMSNorm, ``(None, None)`` if the module exposes none.

        The post-norm metric needs them; without them only the pre-norm metric runs.
        """
        attn = self.pair.attn
        eps = getattr(attn, "output_norm_eps", None)
        if eps is None:
            if self.settings.readout_metric == "postnorm":
                raise NotImplementedError(
                    f"layer {self.layer_idx}: requant.qk.readout_metric=postnorm needs the per-head output RMSNorm "
                    f"(output_norm_eps / output_norm_weight), which {type(attn).__name__} does not expose")
            return None, None
        weight = getattr(attn, "output_norm_weight", None)
        return float(eps), None if weight is None else weight.detach().float()

    @torch.no_grad()
    def solve(self, q_quantizer, k_quantizer) -> dict:
        started = time.perf_counter()
        pair, settings = self.pair, self.settings
        reduce = sum_reducer(self.dpc, self.dev)
        q_side, q_bounds = side_on_grid(self.q_lin.weight, q_quantizer, pair.n_heads, pair.head_k_dim,
                                        bias=self.q_lin.bias, norm=None, device=self.dev, name=pair.q)
        k_side, k_bounds = side_on_grid(self.k_lin.weight, k_quantizer, pair.n_kv, pair.head_k_dim,
                                        bias=self.k_lin.bias, norm=None, device=self.dev, name=pair.k)
        if q_bounds != k_bounds:
            raise ValueError(f"{pair.q} and {pair.k} use different code ranges {q_bounds} / {k_bounds}")
        q_side.storage_dtype = self.q_lin.weight.dtype
        k_side.storage_dtype = self.k_lin.weight.dtype
        T = self._seqlen
        fp = torch.cat([xt.t().reshape(-1, T, xt.shape[0]) for xt in self._fp_inputs])
        self._fp_inputs = None
        target = self._readout_streams(fp, teacher=True)
        del fp
        X = self._student.to(self.dev)
        self._student = None
        v, glog = self._readout_streams(X, teacher=False)
        norm_eps, norm_w = self._output_norm()
        data = GLAReadoutData(X, v, glog, target, pair.scale, norm_eps=norm_eps, norm_weight=norm_w)
        result = gla_readout_refine(
            q_side, k_side, data, min_int=q_bounds[0], max_int=q_bounds[1], radius=settings.radius,
            num_sweeps=settings.rounds, order=settings.order, tau=settings.tau, verify=settings.verify,
            bound_factor=settings.bound_factor, dtype=KERNEL_DTYPE, reduce=reduce,
            readout_metric=settings.readout_metric,
        )
        for side, lin in ((q_side, self.q_lin), (k_side, self.k_lin)):
            lin.weight.data.copy_(side.dequant(torch.float32).to(lin.weight.dtype))
        assert_ranks_agree([q_side.W_int, k_side.W_int], self.dpc, self.dev, f"layer {self.layer_idx}")
        self._fp_weights = None
        self._ctx = None
        self.stats.update(result)
        self.stats.update(objective=GLA_QK_OBJECTIVE, seconds=time.perf_counter() - started)
        return self.stats


def _to_cpu64(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to("cpu").to(torch.float64)


def describe(stats: dict) -> str:
    if stats.get("objective") == GLA_QK_OBJECTIVE:
        q, k = stats["stats"]["q"], stats["stats"]["k"]
        metric = stats.get("readout_metric", "prenorm")
        post = ""
        if "postnorm_mse_before" in stats:  # exact post-norm MSE of the calibration readout (either metric)
            post = f" | exact post-norm MSE {stats['postnorm_mse_before']:.5e} -> {stats['postnorm_mse_after']:.5e}"
        return (
            f"[{GLA_QK_OBJECTIVE}, {stats['strategy']} ({stats.get('greedy_backend', 'torch')}) order={stats['order']} "
            f"tau={stats['tau']:g} verify={stats['verify']} metric={metric}] readout loss "
            f"{stats['loss_before']:.5e} -> {stats['loss_after']:.5e}{post} | "
            f"moves q{q['accepted']} k{k['accepted']} in steps q{q['steps']} k{k['steps']} | rolled-back channel "
            f"rows q{q['block_rollbacks']} k{k['block_rollbacks']} | re-scored steps q{q['verified']} "
            f"k{k['verified']} | {stats['seconds']:.1f}s"
        )
    moves = " ".join(f"r{r['round']}:q{r['q_moves']}/k{r['k_moves']}" for r in stats.get("rounds", ()))
    text = f"[{stats.get('objective', 'logit')}"
    text += f", {stats['acceptance']} acceptance] " if stats.get("acceptance") else "] "
    if "teacher_mass" in stats:
        text += f"top-k mass {stats['teacher_mass']:.3f} | "
    if "attn_out_err_before" in stats:
        text += (f"attn out err {stats['attn_out_err_before']:.4e} -> {stats['attn_out_err_after']:.4e} "
                 f"({stats['rolled_back']} sweeps rolled back) | ")
    return (
        text + f"logit MSE {stats['logit_mse_before']:.4e} -> {stats['logit_mse_after']:.4e} "
        f"| {moves} | {stats['seconds']:.1f}s"
    )
