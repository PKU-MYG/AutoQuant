"""Alternating Q/K refinement on ReQuant's fixed grid.

Independent ReQuant refines ``q_proj`` and ``k_proj`` separately, each against
its own output reconstruction error. This module refines their integer codes
against the error of the pre-softmax attention logits they produce together:

    F = sum_heads sum_{(t, u) visible} (q_hat_t . k_hat_u - q*_t . k*_u)^2

``q_hat`` / ``k_hat`` are the student vectors as they enter the dot product
(after bias, optional per-head RMSNorm, and RoPE) computed from the inputs the
quantized layer actually receives; ``q*`` / ``k*`` come from the teacher.
``F / head_dim`` is the summed squared error of the scaled logits.

A round sweeps Q with K fixed, then K with the updated Q. With one side
frozen, ``F`` is a sum over active tokens ``t`` of
``y_t' H_t y_t - 2 y_t' b_t`` with ``H_t = sum_{u in I(t)} v_u v_u'`` and
``b_t = sum_{u in I(t)} v_u v*_u' y*_t`` (``v`` the frozen vectors, ``I(t)``
the positions visible to ``t``). No ``T x T`` score matrix is formed: a
weight row's direction ``d_t = O_t e_i`` (RoPE rotation of the basis vector)
has at most two nonzeros, so ``d_t' H_t`` and ``d_t' J_t`` are causal running
sums of ``v_{u,k} v_u`` over the support ``k`` of ``d_t``.

Within a row the scan is sequential (an accepted move changes the residual
seen by the next column); query heads (Q sweep) or key heads (K sweep) are
independent and are processed together. Columns are scanned in blocks: one
token-weighted Gram ``X_J diag(omega) X_J'`` per block gives the exact effect
of an accepted move on the later columns of that block, and the residual is
refreshed once per block. ``omega`` depends only on the frozen side and the
row direction, so query heads sharing a key head (GQA) share one Gram, and
the next block's Gram is queued while the CPU scans the current one. A row
and its RoPE partner (same two-dimensional support) are visited back to back
and reuse the running sums. Codes move only on the fixed grid
``(code - zero) * scale`` within ``[-radius, radius]`` of the current code and
inside ``[min_int, max_int]``; a move is accepted only on a strict decrease.

Per-head Q/K RMSNorm (Qwen3 ``q_norm`` / ``k_norm``) is supported through the
exact scalar scorer of the normalized row (:class:`_NormedRowState`); it is
O(tokens) per candidate and column with no block shortcut (the row objective
is not quadratic), so it is much slower than the linear path.

The default objective of :func:`alternating_qk_refine` is ``attention_kl``,
the full teacher-to-student attention KL over every visible key, solved in
:mod:`auto_quant.kernels.qk_attention`. The raw logit error above
(``objective="logit"``) and the surrogate below are legacy objectives that run
only when named explicitly.

``objective="teacher_topk_kl_surrogate"`` (formerly the ambiguous alias
``softmax``, which is now rejected) replaces the raw logit error by a
softmax-aware surrogate: the second-order expansion of ``KL(p* || softmax)``
at the teacher,

    F = (1/h) sum_heads sum_t sum_{u in U(t)} p*_tu (delta_tu - dbar_t)^2,
    dbar_t = sum_u p*_tu delta_tu / sum_u p*_tu,

over each query's top-``topk`` teacher keys ``U(t)``. Per-query constant
errors (which the softmax ignores, and which dominate the raw error when q/k
carry large biases) cost nothing, and errors count by the teacher's
attention. ``temperature`` flattens the weights within ``U(t)`` (``inf``:
uniform, i.e. row-centred error over the top-k keys). The Q sweep is exact
per query (per-head curvature). For the K sweep the centring couples the keys
of a query, and the token-diagonal curvature ``sum_t p*_tu (q_t . d_u)^2``
majorizes it: every accepted K move still lowers ``F`` by at least its
predicted amount (``q`` / ``k`` sweep predictions: exact / upper bound).

``proj_weight`` adds a projection-preserving term to either objective,
``mu * kappa_i * sum_t (raw_ti - raw*_ti)^2`` per row ``i`` of the active
side, where ``kappa_i`` is the mean curvature of the attention term along that
row (so ``mu`` is dimensionless). ``guard(side)`` is called after every sweep
that moved codes and returns whether to keep it; a rejected sweep is rolled
back.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

QK_MODES = ("independent", "alternating")
#: Full teacher-to-student attention objectives (every visible key, exact acceptance).
FULL_QK_OBJECTIVES = ("attention_kl", "attention_prob_mse")
#: Head-readout error of Gated Linear Attention layers (exact Eq. 4 code selection,
#: :mod:`auto_quant.kernels.gla_readout`): the pre-normalization MSE, or with ``readout_metric="postnorm"``
#: the first-order error after the per-head RMSNorm. Applies to GLA layers only and is never a default.
GLA_QK_OBJECTIVE = "gla_readout_mse"
#: Every selectable objective. The default comes first; the legacy ones need explicit selection.
QK_OBJECTIVES = (*FULL_QK_OBJECTIVES, "teacher_topk_kl_surrogate", "logit", GLA_QK_OBJECTIVE)
DEFAULT_QK_OBJECTIVE = "attention_kl"
#: Acceptance granularity of the full objectives: verify and commit one code
#: at a time (strict descent at every committed code) or a whole block at once.
QK_ACCEPTANCE = ("scalar", "block")
DEFAULT_QK_ACCEPTANCE = "scalar"
#: Values the legacy teacher-top-k surrogate uses when ``topk`` / ``temperature`` are unset.
SURROGATE_TOPK, SURROGATE_TEMPERATURE = 32, 1.0
_AMBIGUOUS_SOFTMAX = (
    "Q/K objective 'softmax' is an ambiguous legacy alias: it named the teacher-top-k quadratic "
    "surrogate, not a full softmax objective. Select 'teacher_topk_kl_surrogate' to run that "
    "surrogate, or 'attention_kl' (the default) for the full teacher-to-student attention KL."
)


def qk_objective_label(objective) -> str:
    """Result label of ``objective`` (the canonical, unambiguous name)."""
    return normalize_qk_objective(objective)


def normalize_qk_mode(mode) -> str:
    value = str(getattr(mode, "value", mode))
    if value not in QK_MODES:
        raise ValueError(f"unknown Q/K refinement mode {value!r}; expected one of {QK_MODES}")
    return value


def normalize_qk_objective(objective) -> str:
    """Canonical objective name; ``None`` selects the default (``attention_kl``).

    The old ``softmax`` alias is rejected rather than reinterpreted, so a
    configuration written for the legacy surrogate cannot silently switch
    objective in either direction.
    """
    value = DEFAULT_QK_OBJECTIVE if objective is None else str(getattr(objective, "value", objective))
    if value == "softmax":
        raise ValueError(_AMBIGUOUS_SOFTMAX)
    if value not in QK_OBJECTIVES:
        raise ValueError(f"unknown Q/K objective {value!r}; expected one of {QK_OBJECTIVES}")
    return value


@dataclass(frozen=True)
class QKObjectiveOptions:
    """Resolved objective options of the joint (``alternating``) solver.

    ``topk`` / ``temperature`` are set only for ``teacher_topk_kl_surrogate``
    and ``acceptance`` only for the full objectives. ``guard`` is the legacy
    attention-output sweep rollback.
    """

    objective: str
    topk: Optional[int]
    temperature: Optional[float]
    proj_weight: float
    guard: bool
    acceptance: Optional[str]

    @property
    def full(self) -> bool:
        return self.objective in FULL_QK_OBJECTIVES


def resolve_qk_objective(objective=None, *, topk=None, temperature=None, proj_weight=0.0, guard=None,
                         acceptance=None) -> QKObjectiveOptions:
    """Validate the joint solver's objective options and fill in the objective's defaults.

    ``None`` means "not given". Options that do not apply to the selected
    objective raise instead of being ignored. In particular, ``topk`` /
    ``temperature`` with a full objective neither switch the objective to the
    top-k surrogate nor pass silently. Defaults:

    * full objectives: ``acceptance="scalar"``, no guard;
    * ``teacher_topk_kl_surrogate``: ``topk=32``, ``temperature=1``, guard;
    * ``logit``: guard.
    """
    objective = normalize_qk_objective(objective)
    proj_weight = 0.0 if proj_weight is None else float(proj_weight)
    if not proj_weight >= 0:
        raise ValueError(f"proj_weight must be >= 0; got {proj_weight}")
    if objective == GLA_QK_OBJECTIVE:
        given = [name for name, value in (("topk", topk), ("temperature", temperature), ("acceptance", acceptance))
                 if value is not None]
        if proj_weight:
            given.append("proj_weight")
        if guard:
            given.append("guard")
        if given:
            raise ValueError(f"{', '.join(given)} do not apply to objective {GLA_QK_OBJECTIVE!r} (exact readout-MSE "
                             "steps with its own threshold tau and verification)")
        return QKObjectiveOptions(objective, None, None, 0.0, False, None)
    full = objective in FULL_QK_OBJECTIVES
    if objective == "teacher_topk_kl_surrogate":
        topk = SURROGATE_TOPK if topk is None else int(topk)
        temperature = SURROGATE_TEMPERATURE if temperature is None else float(temperature)
        if topk < 1 or not temperature > 0:
            raise ValueError(f"teacher_topk_kl_surrogate needs topk >= 1 and temperature > 0; "
                             f"got topk={topk}, temperature={temperature}")
    else:
        given = [name for name, value in (("topk", topk), ("temperature", temperature)) if value is not None]
        if given:
            what = "uses every visible key" if full else "has no teacher top-k"
            raise ValueError(
                f"{' and '.join(given)} configure only the legacy teacher_topk_kl_surrogate objective; "
                f"objective {objective!r} {what}. Remove them, or select "
                "objective 'teacher_topk_kl_surrogate' explicitly."
            )
    if full:
        if proj_weight:
            raise ValueError(f"objective {objective!r} has no projection term; proj_weight must be 0")
        acceptance = DEFAULT_QK_ACCEPTANCE if acceptance is None else str(getattr(acceptance, "value", acceptance))
        if acceptance not in QK_ACCEPTANCE:
            raise ValueError(f"unknown acceptance {acceptance!r}; expected one of {QK_ACCEPTANCE}")
        guard = False if guard is None else bool(guard)
    else:
        if acceptance is not None:
            raise ValueError(f"acceptance applies only to the full objectives {FULL_QK_OBJECTIVES}; "
                             f"objective {objective!r} has its own acceptance rule")
        guard = True if guard is None else bool(guard)
    return QKObjectiveOptions(objective, topk, temperature, proj_weight, guard, acceptance)


@dataclass(frozen=True)
class GLAReadoutOptions:
    """Resolved options of ``gla_readout_mse`` (see :mod:`auto_quant.kernels.gla_readout`)."""

    order: str
    tau: float
    verify: str
    bound_factor: float
    readout_metric: str = "prenorm"
    """``prenorm`` (the head-readout MSE, Eq. 1) or ``postnorm`` (first-order error after the per-head RMSNorm)."""


def resolve_gla_options(objective, *, order=None, tau=None, verify=None, bound_factor=None,
                        readout_metric=None) -> Optional[GLAReadoutOptions]:
    """GLA readout options of ``objective`` (``None`` for other objectives); inapplicable ones raise.

    Defaults: ``order="qk"`` (Q, then K), ``tau=0`` (in the readout metric's
    mean units: any strict decrease), ``verify="block"``, ``bound_factor=16``,
    ``readout_metric="prenorm"``. ``postnorm`` excludes ``verify="code"``,
    whose rounding estimate assumes the pre-norm metric.
    """
    from auto_quant.kernels.gla_readout import (
        DEFAULT_BOUND_FACTOR,
        DEFAULT_GLA_ORDER,
        DEFAULT_GLA_READOUT_METRIC,
        DEFAULT_GLA_VERIFY,
        GLA_ORDERS,
        GLA_READOUT_METRICS,
        GLA_VERIFY,
    )

    objective = normalize_qk_objective(objective)
    if objective != GLA_QK_OBJECTIVE:
        given = [name for name, value in (("order", order), ("tau", tau), ("verify", verify),
                                          ("bound_factor", bound_factor), ("readout_metric", readout_metric))
                 if value is not None]
        if given:
            raise ValueError(f"{', '.join(given)} apply only to objective {GLA_QK_OBJECTIVE!r}; got {objective!r}")
        return None
    order = DEFAULT_GLA_ORDER if order is None else str(getattr(order, "value", order)).lower()
    verify = DEFAULT_GLA_VERIFY if verify is None else str(getattr(verify, "value", verify)).lower()
    metric = (DEFAULT_GLA_READOUT_METRIC if readout_metric is None
              else str(getattr(readout_metric, "value", readout_metric)).strip().lower())
    tau = 0.0 if tau is None else float(tau)
    bound_factor = DEFAULT_BOUND_FACTOR if bound_factor is None else float(bound_factor)
    if order not in GLA_ORDERS:
        raise ValueError(f"order must be one of {GLA_ORDERS}; got {order!r}")
    if verify not in GLA_VERIFY:
        raise ValueError(f"verify must be one of {GLA_VERIFY}; got {verify!r}")
    if not (tau >= 0 and tau < float("inf")):
        raise ValueError(f"tau must be finite and >= 0 (mean-MSE units); got {tau}")
    if not (bound_factor >= 0 and bound_factor < float("inf")):
        raise ValueError(f"bound_factor must be finite and >= 0; got {bound_factor}")
    if metric not in GLA_READOUT_METRICS:
        raise ValueError(f"readout_metric must be one of {GLA_READOUT_METRICS}; got {readout_metric!r}")
    if metric == "postnorm" and verify == "code":
        raise ValueError("readout_metric='postnorm' supports verify 'block' / 'none' (the code-verification rounding "
                         "estimate assumes the pre-norm metric)")
    return GLAReadoutOptions(order, tau, verify, bound_factor, metric)


@dataclass
class QKSide:
    """One projection (``q_proj`` or ``k_proj``) on its fixed quantization grid.

    ``W_int`` holds the integer codes, ``[n_heads * head_dim, in_features]``,
    and is updated in place. ``scale`` / ``zero`` are expanded to the same
    shape (one entry per weight, group-wise values repeated). Output row
    ``a * head_dim + i`` is dimension ``i`` of head ``a``.
    """

    W_int: torch.Tensor
    scale: torch.Tensor
    zero: torch.Tensor
    n_heads: int
    head_dim: int
    bias: Optional[torch.Tensor] = None
    norm_weight: Optional[torch.Tensor] = None
    norm_eps: float = 1e-6
    storage_dtype: Optional[torch.dtype] = None

    def dequant(self, dtype: torch.dtype) -> torch.Tensor:
        weight = (self.W_int.to(dtype) - self.zero.to(dtype)) * self.scale.to(dtype)
        return weight if self.storage_dtype is None else weight.to(self.storage_dtype).to(dtype)


@dataclass
class QKCalibration:
    """Calibration tokens for one attention layer.

    ``X`` is ``[S, T, in_features]``: the inputs of ``q_proj`` / ``k_proj`` in
    the quantized model. ``q_ref`` / ``k_ref`` are the teacher vectors as they
    enter the dot product, ``[S, T, heads, head_dim]``. ``cos`` / ``sin`` are
    the rotate-half RoPE tables, ``[S or 1, T, head_dim]`` (``None``: no
    rotation). ``valid`` (``[S, T]`` bool) drops padding. Query ``t`` sees key
    ``u`` when ``u <= t`` and, with ``window``, ``t - u < window``.
    """

    X: torch.Tensor
    q_ref: torch.Tensor
    k_ref: torch.Tensor
    cos: Optional[torch.Tensor] = None
    sin: Optional[torch.Tensor] = None
    valid: Optional[torch.Tensor] = None
    window: Optional[int] = None
    scaling: Optional[float] = None
    attention_mask: Optional[torch.Tensor] = None


def rotate_half_rope(x: torch.Tensor, cos: Optional[torch.Tensor], sin: Optional[torch.Tensor]) -> torch.Tensor:
    """HF ``apply_rotary_pos_emb`` on ``[..., S, T, H, h]`` with ``cos``/``sin`` ``[S|1, T, h]``."""
    if cos is None:
        return x
    c = cos.unsqueeze(-2)
    s = sin.unsqueeze(-2)
    x1, x2 = x.chunk(2, dim=-1)
    return x * c + torch.cat((-x2, x1), dim=-1) * s


def _rms_normalize(raw: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return raw * torch.rsqrt(raw.pow(2).mean(-1, keepdim=True) + eps) * weight.to(raw.dtype)


def project_dense(
    X: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    n_heads: int,
    head_dim: int,
    cos,
    sin,
    dtype: torch.dtype,
    *,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(y, raw)``, both ``[heads, S, T, h]``, of a dense projection of ``X`` ``[S, T, d]``.

    The one formula for the dot-product vectors (bias, optional per-head
    RMSNorm, rotate-half RoPE): the student sides use it through
    :func:`project_side`, the pipeline uses it for the teacher's ``q*`` / ``k*``
    and to check it against the attention module.
    """
    S, T, d = X.shape
    raw = torch.matmul(X.reshape(S * T, d).to(dtype), weight.to(dtype).t())
    if bias is not None:
        raw = raw + bias.to(dtype)
    raw = raw.view(S, T, n_heads, head_dim)
    pre = raw if norm_weight is None else _rms_normalize(raw, norm_weight, norm_eps)
    y = rotate_half_rope(pre, cos, sin)
    return y.permute(2, 0, 1, 3).contiguous(), raw.permute(2, 0, 1, 3).contiguous()


def project_side(side: QKSide, X: torch.Tensor, cos, sin, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(y, raw)``, both ``[heads, S, T, h]``: dot-product vectors and raw projections."""
    return project_dense(
        X, side.dequant(dtype), side.bias, side.n_heads, side.head_dim, cos, sin, dtype,
        norm_weight=side.norm_weight, norm_eps=side.norm_eps,
    )


def _visibility_mask(T: int, window: Optional[int], device) -> torch.Tensor:
    t = torch.arange(T, device=device)
    mask = t.unsqueeze(1) >= t.unsqueeze(0)
    if window is not None:
        mask &= (t.unsqueeze(1) - t.unsqueeze(0)) < int(window)
    return mask


@torch.no_grad()
def qk_logit_loss(
    q: torch.Tensor,
    k: torch.Tensor,
    q_ref: torch.Tensor,
    k_ref: torch.Tensor,
    *,
    valid: Optional[torch.Tensor] = None,
    window: Optional[int] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[float, int]:
    """Direct ``(F, pairs)``: summed squared logit error over visible pairs.

    Inputs are head-major ``[heads, S, T, h]``. Evaluation only (one
    ``[rep, T, T]`` block per sequence and key head); the refinement never
    calls this. The masked logit MSE per pair is ``F / (h * pairs)``.
    """
    Hq, S, T, h = q.shape
    Hk = k.shape[0]
    rep = Hq // Hk
    mask = _visibility_mask(T, window, q.device)
    total, pairs = 0.0, 0
    for s in range(S):
        m = mask if valid is None else mask & valid[s].unsqueeze(1) & valid[s].unsqueeze(0)
        n_pairs = int(m.sum())
        if n_pairs == 0:
            continue
        for g in range(Hk):
            qs = q[g * rep:(g + 1) * rep, s].to(dtype)
            qr = q_ref[g * rep:(g + 1) * rep, s].to(dtype)
            diff = torch.matmul(qs, k[g, s].to(dtype).t()) - torch.matmul(qr, k_ref[g, s].to(dtype).t())
            total += float((diff.square() * m).sum(-1).cpu().double().sum())
        pairs += n_pairs * Hq
    return total, pairs


@dataclass
class _SoftmaxPairs:
    """Each query's top-k teacher keys for the softmax objective (query heads ``Hq``, tokens ``N = S*T``).

    ``idx`` ``[Hq, N, k]``: flat token index ``s*T + u`` of key ``u`` (same
    sequence); ``w``: teacher probabilities ``p*_tu`` (0 for padding / masked
    slots), ``wsum`` ``[Hq, N]`` their sum; ``delta``: the current student
    minus teacher unscaled logit of every pair (refreshed at sweep start,
    updated at every row commit).
    """

    idx: torch.Tensor
    w: torch.Tensor
    wsum: torch.Tensor
    mass: float
    delta: Optional[torch.Tensor] = None


@torch.no_grad()
def _softmax_pairs(q_ref, k_ref, *, topk, temperature, valid, window, h) -> _SoftmaxPairs:
    """Top-k teacher keys and weights per query from head-major teacher vectors ``[H, S, T, h]``."""
    Hq, S, T, _ = q_ref.shape
    rep = Hq // k_ref.shape[0]
    kk = min(int(topk), T)
    N = S * T
    dev, dt = q_ref.device, q_ref.dtype
    idx = torch.empty(Hq, N, kk, dtype=torch.long, device=dev)
    w = torch.empty(Hq, N, kk, dtype=dt, device=dev)
    base_mask = _visibility_mask(T, window, dev)
    mass = 0.0
    tau = float(temperature)
    for s in range(S):
        z = torch.matmul(q_ref[:, s], k_ref[:, s].repeat_interleave(rep, 0).transpose(-1, -2)) * h ** -0.5
        m = base_mask if valid is None else base_mask & valid[s].unsqueeze(1) & valid[s].unsqueeze(0)
        z = z.masked_fill(~m, float("-inf"))
        top = z.amax(-1, keepdim=True)
        top = torch.where(torch.isfinite(top), top, torch.zeros_like(top))
        p = torch.exp(z - top)
        p = p / p.sum(-1, keepdim=True).clamp_min(torch.finfo(dt).tiny)
        vals, ind = p.topk(kk, dim=-1)
        if tau != 1.0:
            got = vals.sum(-1, keepdim=True)
            base = (vals > 0).to(dt) if tau == float("inf") else vals.clamp_min(0) ** (1.0 / tau)
            vals = got * base / base.sum(-1, keepdim=True).clamp_min(torch.finfo(dt).tiny)
        idx[:, s * T:(s + 1) * T] = ind + s * T
        w[:, s * T:(s + 1) * T] = vals
        mass += float(vals.sum())
    queries = Hq * (N if valid is None else int(valid.sum()))
    return _SoftmaxPairs(idx, w, w.sum(-1), mass / max(queries, 1))


@torch.no_grad()
def _pair_delta(pairs: _SoftmaxPairs, q_y, k_y, q_ref, k_ref) -> torch.Tensor:
    """``q_hat . k_hat - q* . k*`` at every pair, as ``dq . k_hat + q* . dk`` (no large-logit cancellation)."""
    Hq, S, T, h = q_y.shape
    rep = Hq // k_y.shape[0]
    kk = pairs.idx.shape[-1]
    out = torch.empty_like(pairs.w)
    for s in range(S):
        ind = (pairs.idx[:, s * T:(s + 1) * T] - s * T).reshape(Hq, T * kk, 1).expand(-1, -1, h)
        k_s = k_y[:, s].repeat_interleave(rep, 0)
        dk_s = (k_y[:, s] - k_ref[:, s]).repeat_interleave(rep, 0)
        k_sel = torch.gather(k_s, 1, ind).view(Hq, T, kk, h)
        dk_sel = torch.gather(dk_s, 1, ind).view(Hq, T, kk, h)
        dq = (q_y[:, s] - q_ref[:, s]).unsqueeze(2)
        out[:, s * T:(s + 1) * T] = (dq * k_sel).sum(-1) + (q_ref[:, s].unsqueeze(2) * dk_sel).sum(-1)
    return out


def _softmax_row_terms(pairs: _SoftmaxPairs, side_name: str, support, coef, v_flat, S: int, T: int, scale: float,
                       n_kv: int):
    """``(rho, omega, dv)`` of one row under the softmax objective.

    ``v_flat`` is the frozen side, ``[Hk, N, h]`` (keys, Q sweep) or ``[Hq, N, h]``
    (queries, K sweep). Q sweep: ``rho`` / ``omega`` ``[Hq, N]``, exact (per-head
    curvature ``Var_p*(d_t . k_u)``). K sweep: ``[Hk, N]``; ``omega`` is the
    majorizing ``sum_t p*_tu (q_t . d_u)^2``. ``dv`` ``[Hq, N, k]`` is the change
    of each pair's unscaled logit per unit raw change of the row output.
    """
    idx, w, delta = pairs.idx, pairs.w, pairs.delta
    Hq, N, _ = idx.shape
    rep = Hq // n_kv
    n = len(support)
    cf = coef.expand(S, T, n).reshape(N, n)
    inv = 1.0 / pairs.wsum.clamp_min(torch.finfo(w.dtype).tiny)
    dbar = (w * delta).sum(-1) * inv
    dv = torch.empty_like(delta)
    if side_name == "q":
        ksup = v_flat[:, :, support]  # [Hk, N, n]
        rho = torch.empty(Hq, N, dtype=w.dtype, device=w.device)
        omega = torch.empty_like(rho)
        for a in range(Hq):
            dva = (ksup[a // rep][idx[a]] * cf.unsqueeze(1)).sum(-1)  # d_t . k_u, [N, k]
            ctr = dva - ((w[a] * dva).sum(-1) * inv[a]).unsqueeze(-1)
            rho[a] = scale * (w[a] * (delta[a] - dbar[a].unsqueeze(-1)) * ctr).sum(-1)
            omega[a] = scale * (w[a] * ctr.square()).sum(-1)
            dv[a] = dva
        return rho, omega, dv
    rho = torch.zeros(n_kv, N, dtype=w.dtype, device=w.device)
    omega = torch.zeros_like(rho)
    for a in range(Hq):
        qs = v_flat[a][:, support]  # [N, n] frozen query coordinates
        dva = (cf[idx[a]] * qs.unsqueeze(1)).sum(-1)  # q_t . d_u, [N, k]
        flat = idx[a].reshape(-1)
        rho[a // rep].index_add_(0, flat, (scale * w[a] * (delta[a] - dbar[a].unsqueeze(-1)) * dva).reshape(-1))
        omega[a // rep].index_add_(0, flat, (scale * w[a] * dva.square()).reshape(-1))
        dv[a] = dva
    return rho, omega, dv


def _commit_pairs(pairs: _SoftmaxPairs, side_name: str, shift: torch.Tensor, dv: torch.Tensor) -> None:
    """Exact pair-logit update after a row commit (``shift``: raw change per active head and token)."""
    Hq = dv.shape[0]
    if side_name == "q":
        pairs.delta.addcmul_(shift.unsqueeze(-1), dv)
        return
    rep = Hq // shift.shape[0]
    for a in range(Hq):
        pairs.delta[a].addcmul_(shift[a // rep][pairs.idx[a]], dv[a])


def _projection_terms(rho, omega, yT, yrT, support, coef, mu, act_mask, reduce, ra_omega):
    """Add ``mu * kappa * sum_t (raw_t - raw*_t)^2`` of the row to ``(rho, omega)``.

    ``kappa`` (one per curvature row of ``omega``) is the mean attention
    curvature of the row over the active tokens; a token sum, so it is
    reduced across ranks.
    """
    G, S, T, ra, _ = yT.shape
    A, N = G * ra, S * T
    diff = ((yT[..., support] - yrT[..., support]) * coef.unsqueeze(-2)).sum(-1)  # [G, S, T, ra]
    diff = diff.permute(0, 3, 1, 2).reshape(A, N)
    count = float(N) if act_mask is None else float(act_mask.sum())
    stats = torch.cat((omega.sum(1), torch.tensor([count], dtype=omega.dtype, device=omega.device)))
    if reduce is not None:
        stats = reduce(stats)
    kappa = mu * stats[:-1] / stats[-1].clamp_min(1.0)  # [rows of omega]
    k_rho = kappa.repeat_interleave(ra_omega) if ra_omega > 1 else kappa
    if act_mask is not None:
        diff = diff * act_mask
    rho = rho + k_rho.unsqueeze(1) * diff
    omega = omega + kappa.unsqueeze(1) * (1.0 if act_mask is None else act_mask)
    return rho, omega


def _visible_sum(P: torch.Tensor, *, reverse: bool, window: Optional[int], dim: int = -2) -> torch.Tensor:
    """Sum of ``P`` over the positions ``u`` visible from each ``t`` along time dim ``dim``.

    Forward (Q sweep): ``u <= t``; reverse (K sweep): ``u >= t``; with a
    window only ``|t - u| < window``. Sequences live on separate dims, so the
    sums restart at sequence boundaries.
    """
    if reverse:
        P = P.flip(dim)
    C = P.cumsum(dim)
    T = C.shape[dim]
    if window is not None and int(window) < T:
        w = int(window)
        C = torch.cat((C.narrow(dim, 0, w), C.narrow(dim, w, T - w) - C.narrow(dim, 0, T - w)), dim=dim)
    if reverse:
        C = C.flip(dim)
    return C


def _rotary_directions(h: int, cos, sin, dtype, device) -> List[Tuple[List[int], Optional[torch.Tensor]]]:
    """Per raw dimension ``i``: support of ``O_t e_i`` and its coefficients ``[S|1, T, n]``."""
    if cos is None:
        ones = torch.ones(1, 1, 1, dtype=dtype, device=device)
        return [([i], ones) for i in range(h)]
    eye = torch.eye(h, dtype=dtype, device=device)
    c = cos.to(dtype)
    s = sin.to(dtype)
    out = []
    for i in range(h):
        e = eye[i]
        x1, x2 = e.chunk(2)
        D = e * c + torch.cat((-x2, x1)) * s  # [S|1, T, h]
        support = torch.nonzero(D.abs().amax(dim=(0, 1)) > 0).flatten().tolist()
        out.append((support, D[..., support].contiguous()))
    return out


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _legal_bounds(z: np.ndarray, min_int: int, max_int: int, radius: int) -> Tuple[np.ndarray, np.ndarray]:
    lo = np.maximum(-radius, min_int - z)
    hi = np.minimum(radius, max_int - z)
    empty = lo > hi
    lo[empty] = 0.0
    hi[empty] = 0.0
    return lo, hi


def _scan_block(
    g: np.ndarray,
    gram: np.ndarray,
    s: np.ndarray,
    z: np.ndarray,
    min_int: int,
    max_int: int,
    radius: int,
    trace: Optional[list],
    trace_ids: Optional[tuple],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
    """Sequential coordinate scan over one column block for every active head.

    ``g`` ``[A, B]`` is the half-gradient (``x_j . rho``) at block entry,
    ``gram`` ``[A, B, B]`` the token-weighted Gram ``X_J diag(omega) X_J'``
    (its diagonal is the curvature ``c_j``). An accepted ``a`` at column ``j``
    adds ``a * gram[:, j', j]`` to the later columns' ``g``.
    """
    A, B = g.shape
    lo, hi = _legal_bounds(z, min_int, max_int, radius)
    diag = np.ascontiguousarray(np.diagonal(gram, axis1=1, axis2=2))
    ok_all = (diag > 0) & (s > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        neg_inv = np.where(ok_all, -1.0 / np.where(ok_all, s * diag, 1.0), 0.0)  # -1 / (s c)
    m_out = a_out = None
    pred = 0.0
    for jj in range(B):
        c = diag[:, jj]
        sj = s[:, jj]
        gj = g[:, jj]
        ok = ok_all[:, jj]
        m = np.clip(np.rint(gj * neg_inv[:, jj]), lo[:, jj], hi[:, jj])
        a = sj * m
        dF = a * (2.0 * gj + a * c)
        acc = (dF < 0) & (m != 0) & ok
        if trace is not None:
            side, rows, j0 = trace_ids
            for r in range(A):
                trace.append((side, int(rows[r]), j0 + jj, int(m[r]) if ok[r] else 0,
                              float(dF[r]) if ok[r] else 0.0, bool(acc[r])))
        if not acc.any():
            continue
        if m_out is None:
            m_out = np.zeros((A, B))
            a_out = np.zeros((A, B))
        a = np.where(acc, a, 0.0)
        m_out[:, jj] = np.where(acc, m, 0.0)
        a_out[:, jj] = a
        pred += float(dF[acc].sum())
        if jj + 1 < B:
            g[:, jj + 1:] += a[:, None] * gram[:, jj + 1:, jj]
    return m_out, a_out, pred


class _Timers:
    def __init__(self, device: torch.device):
        self.device = device
        self.totals: Dict[str, float] = {}
        self._t = None

    def start(self):
        _sync(self.device)
        self._t = time.perf_counter()

    def lap(self, name: str):
        _sync(self.device)
        now = time.perf_counter()
        self.totals[name] = self.totals.get(name, 0.0) + now - self._t
        self._t = now


def _scan_row_linear(
    side: QKSide,
    rows: torch.Tensor,
    rho: torch.Tensor,
    omega: torch.Tensor,
    Xt: torch.Tensor,
    ra: int,
    *,
    min_int: int,
    max_int: int,
    radius: int,
    block: int,
    timers: _Timers,
    trace: Optional[list],
    side_name: str,
    mem_probe=None,
    reduce=None,
) -> Tuple[Optional[torch.Tensor], int, float]:
    """Scan one row of every active head; returns ``(shift [A, N], moves, predicted dF)``.

    ``rho`` is ``[A, N]``; ``omega`` is ``[G, N]`` (``A = G * ra``): the
    curvature weights depend only on the frozen moments and the row
    direction, so the ``ra`` heads that share a frozen key head (Q sweep
    under GQA) share one block Gram. ``shift[a, t]`` is the accumulated raw
    change of the row's output at token ``t`` (``sum_j a_j X_jt``); the
    caller commits it along ``d_t``.

    ``reduce`` (data-parallel) sums a tensor over every rank's tokens. The
    block's half-gradient and Gram are token sums, so they are reduced (one
    packed collective per block) before the scan: every rank then scores
    the same global statistics and takes the same decisions, and only
    applies them to its own tokens.
    """
    A, N = rho.shape
    G = omega.shape[0]
    d = Xt.shape[0]
    rows_cpu = rows.cpu().numpy()
    s_np = side.scale[rows].cpu().double().numpy()
    z_np = side.W_int[rows].cpu().double().numpy()
    m_row = None
    shift = None
    moves = 0
    pred = 0.0
    def block_gram(j0):
        # Independent of rho: queued one block ahead so the GPU builds it while the CPU scans.
        XJ = Xt[j0:min(d, j0 + block)]
        return torch.matmul(omega.unsqueeze(1) * XJ.unsqueeze(0), XJ.t())  # [G, B, B]

    gram_next = block_gram(0)
    for j0 in range(0, d, block):
        j1 = min(d, j0 + block)
        XJ = Xt[j0:j1]
        g = torch.matmul(rho, XJ.t())
        gram = gram_next
        if reduce is not None:
            packed = reduce(torch.cat((g.reshape(-1), gram.reshape(-1))))
            g, gram = packed[:g.numel()].view_as(g), packed[g.numel():].view_as(gram)
        if mem_probe is not None:
            mem_probe()
        g_np = g.cpu().double().numpy()
        gram_np = gram.cpu().double().numpy()
        if ra > 1:
            gram_np = np.repeat(gram_np, ra, axis=0)
        del gram
        if j1 < d:
            gram_next = block_gram(j1)
        m_blk, a_blk, pr = _scan_block(
            g_np, gram_np, s_np[:, j0:j1], z_np[:, j0:j1], min_int, max_int, radius,
            trace, (side_name, rows_cpu, j0),
        )
        timers.lap("score")
        if m_blk is None:
            continue
        a_t = torch.from_numpy(a_blk).to(dtype=Xt.dtype).to(Xt.device)
        delta = torch.matmul(a_t, XJ)
        rho.view(G, ra, N).addcmul_(omega.unsqueeze(1), delta.view(G, ra, N))
        shift = delta if shift is None else shift.add_(delta)
        if m_row is None:
            m_row = np.zeros((A, d))
        m_row[:, j0:j1] = m_blk
        moves += int(np.count_nonzero(m_blk))
        pred += pr
        timers.lap("refresh")
    if m_row is not None:
        upd = torch.from_numpy(m_row).to(dtype=torch.float32).to(side.W_int.device)
        side.W_int[rows] = side.W_int[rows] + upd.to(side.W_int.dtype)
    return shift, moves, pred


def _frozen_row_moments(v, v_ref, support, coef, *, reverse, window):
    """``d_t' H_t`` and ``d_t' J_t`` (``[G, S, T, h]``) for one row direction."""
    dH = dJ = None
    for n, k in enumerate(support):
        vk = v[..., k]  # [G, rf, S, T]
        Pk = _visible_sum(torch.einsum("grsth,grst->gsth", v, vk), reverse=reverse, window=window)
        Rk = _visible_sum(torch.einsum("grsth,grst->gsth", v_ref, vk), reverse=reverse, window=window)
        if coef is not None:
            cn = coef[..., n:n + 1]
            Pk = Pk * cn
            Rk = Rk * cn
        dH = Pk if dH is None else dH.add_(Pk)
        dJ = Rk if dJ is None else dJ.add_(Rk)
    return dH, dJ


@torch.no_grad()
def _sweep(
    side: QKSide,
    y_act: torch.Tensor,
    y_ref_act: torch.Tensor,
    v: torch.Tensor,
    v_ref: torch.Tensor,
    Xt: torch.Tensor,
    directions,
    calib: QKCalibration,
    *,
    reverse: bool,
    min_int: int,
    max_int: int,
    radius: int,
    block: int,
    timers: _Timers,
    trace: Optional[list],
    side_name: str,
    mem_probe=None,
    raw_act: Optional[torch.Tensor] = None,
    callback=None,
    reduce=None,
    pairs: Optional[_SoftmaxPairs] = None,
    proj_weight: float = 0.0,
) -> Tuple[int, float]:
    """One sweep over the rows of ``side`` with the other side frozen.

    ``y_act`` / ``y_ref_act`` are ``[G, ra, S, T, h]`` views of the active
    side's student / teacher vectors (updated in place at row ends); ``v`` /
    ``v_ref`` the frozen side's, ``[G, rf, S, T, h]``. Active head ``(g, r)``
    is projection head ``g * ra + r``. ``reduce``: see :func:`_scan_row_linear`.
    ``pairs`` selects the softmax objective (else the logit objective);
    ``proj_weight`` adds the projection-preserving term.
    """
    G, ra, S, T, h = y_act.shape
    A, N = G * ra, S * T
    valid = calib.valid
    act_mask = None
    if valid is not None:
        vm = valid.to(v.dtype)[None, None, :, :, None]
        v = v * vm
        v_ref = v_ref * vm
        act_mask = valid.reshape(1, N).to(v.dtype)
    heads = torch.arange(A, device=Xt.device) * h
    moves = 0
    pred = 0.0
    normed = None
    if side.norm_weight is not None:
        normed = _NormedRowState(side, y_act, raw_act, calib, v, v_ref, y_ref_act, reverse=reverse)
    else:
        if pairs is not None:
            # Frozen side flat per projection head: keys [G, N, h] (Q sweep) or queries [Hq, N, h] (K sweep).
            v_flat = v.reshape(G * v.shape[1], N, h)
        # Token-major copies: the per-row reductions over heads become batched matmuls.
        vT = v.permute(0, 2, 3, 1, 4).contiguous()  # [G, S, T, rf, h]
        vrT = v_ref.permute(0, 2, 3, 1, 4).contiguous()
        yT = y_act.permute(0, 2, 3, 1, 4).contiguous()  # [G, S, T, ra, h]
        yrT = y_ref_act.permute(0, 2, 3, 1, 4).contiguous()
    cache: Dict[tuple, Tuple[torch.Tensor, torch.Tensor]] = {}
    timers.start()
    for i in _row_order(directions):
        support, coef = directions[i]
        if normed is not None:
            dH, dJ = _frozen_row_moments(v, v_ref, support, coef, reverse=reverse, window=calib.window)
            moves_i, pred_i = normed.scan_row(
                i, support, coef, dH, dJ, Xt, heads + i, min_int=min_int, max_int=max_int,
                radius=radius, timers=timers, trace=trace, side_name=side_name, reduce=reduce,
            )
            moves += moves_i
            pred += pred_i
            if callback is not None:
                callback("row", side_name, i)
            continue
        if pairs is not None:
            rho, omega, dv = _softmax_row_terms(pairs, side_name, support, coef, v_flat, S, T, 1.0 / h, G)
            if act_mask is not None:
                rho = rho * act_mask
                omega = omega * act_mask
            ra_omega = ra if omega.shape[0] == G else 1
            if proj_weight:
                rho, omega = _projection_terms(rho, omega, yT, yrT, support, coef, proj_weight, act_mask, reduce,
                                               ra_omega)
            if mem_probe is not None:
                mem_probe()
            timers.lap("prepare")
            shift, n_mv, pr = _scan_row_linear(
                side, heads + i, rho, omega, Xt, ra_omega, min_int=min_int, max_int=max_int, radius=radius,
                block=block, timers=timers, trace=trace, side_name=side_name, mem_probe=mem_probe,
                reduce=reduce,
            )
            if shift is not None:
                _commit_pairs(pairs, side_name, shift, dv)
                shift = shift.view(G, ra, S, T).permute(0, 2, 3, 1)
                for n, k in enumerate(support):
                    yT[..., k] += shift * coef[..., n].unsqueeze(-1)
            del dv
            moves += n_mv
            pred += pr
            timers.lap("refresh")
            if callback is not None:
                y_act.copy_(yT.permute(0, 3, 1, 2, 4))
                callback("row", side_name, i)
            continue
        # Visible running sums of v_{u,k} v_u and v_{u,k} v*_u for the k in the
        # row's support, stacked [G, S, T, n, h]; a row and its RoPE partner
        # share them (consecutive in the order).
        key = tuple(support)
        if key not in cache:
            cache.clear()
            if vT.shape[3] == 1:
                vk = vT[:, :, :, 0, support].unsqueeze(-1)  # [G, S, T, n, 1]
                Pt = vk * vT[:, :, :, 0, :].unsqueeze(-2)
                Rt = vk * vrT[:, :, :, 0, :].unsqueeze(-2)
            else:
                vk = vT[..., support].transpose(-1, -2)  # [G, S, T, n, rf]
                Pt = torch.matmul(vk, vT)
                Rt = torch.matmul(vk, vrT)
            cache[key] = (_visible_sum(Pt, reverse=reverse, window=calib.window, dim=2),
                          _visible_sum(Rt, reverse=reverse, window=calib.window, dim=2))
        Pt, Rt = cache[key]
        c = coef.unsqueeze(-2)  # [S|1, T, 1, n]
        # rho_t = d_t' H_t y_t - d_t' J_t y*_t with d_t = sum_n c_n e_{k_n}
        rho = ((torch.matmul(yT, Pt.transpose(-1, -2)) - torch.matmul(yrT, Rt.transpose(-1, -2))) * c).sum(-1)
        # omega_t = d_t' H_t d_t
        omega = (Pt[..., support] * (coef.unsqueeze(-1) * coef.unsqueeze(-2))).sum((-1, -2))  # [G, S, T]
        omega = omega.expand(G, S, T).reshape(G, N)
        rho = rho.permute(0, 3, 1, 2).reshape(A, N)
        if act_mask is not None:
            rho = rho * act_mask
            omega = omega * act_mask
        else:
            omega = omega.contiguous()
        if proj_weight:
            rho, omega = _projection_terms(rho, omega, yT, yrT, support, coef, proj_weight, act_mask, reduce, ra)
        if mem_probe is not None:
            mem_probe()
        timers.lap("prepare")
        shift, n_mv, pr = _scan_row_linear(
            side, heads + i, rho, omega, Xt, ra, min_int=min_int, max_int=max_int, radius=radius,
            block=block, timers=timers, trace=trace, side_name=side_name, mem_probe=mem_probe,
            reduce=reduce,
        )
        if shift is not None:
            shift = shift.view(G, ra, S, T).permute(0, 2, 3, 1)  # [G, S, T, ra]
            for n, k in enumerate(support):
                yT[..., k] += shift * coef[..., n].unsqueeze(-1)
        moves += n_mv
        pred += pr
        timers.lap("refresh")
        if callback is not None:
            y_act.copy_(yT.permute(0, 3, 1, 2, 4))
            callback("row", side_name, i)
    if normed is None:
        y_act.copy_(yT.permute(0, 3, 1, 2, 4))
    return moves, pred


def _row_order(directions) -> List[int]:
    """Rows in an order that puts each row next to its RoPE partner (shared support)."""
    order, seen = [], set()
    for i, (support, _) in enumerate(directions):
        if i in seen:
            continue
        order.append(i)
        seen.add(i)
        for k in support:
            if k not in seen and set(directions[k][0]) == set(support):
                order.append(k)
                seen.add(k)
    return order


class _NormedRowState:
    """Exact row scorer for per-head RMSNorm before RoPE (Qwen3 ``q_norm`` / ``k_norm``).

    For row ``i`` the dot-product vector of token ``t`` as a function of the raw
    value ``xi`` of that row is ``(u_t + xi w_t) / sqrt(beta_t + xi^2 / h)``
    with ``u_t = O_t(gamma * z_t^(-i))``, ``w_t = gamma_i O_t e_i`` and
    ``beta_t = eps + |z_t^(-i)|^2 / h``. Its conditional objective
    ``phi_t(xi)`` needs five scalars per token: ``u'Hu``, ``w'Hu``, ``w'Hw``,
    ``u'b`` and ``w'b``. They come from ``H_t y_t`` and ``b_t`` (kept per
    token and refreshed exactly after each row, since a row change moves
    ``y_t`` within ``span(y_t, d_t)``) and from the row moments ``d_t' H_t``,
    ``d_t' J_t``.
    """

    def __init__(self, side, y_act, raw_act, calib, v, v_ref, y_ref_act, *, reverse):
        if raw_act is None:
            raise ValueError("the RMSNorm scorer needs the raw projections")
        self.side = side
        self.y = y_act
        self.raw = raw_act
        self.y_ref = y_ref_act
        self.calib = calib
        G, ra, S, T, h = y_act.shape
        self.h = h
        self.gamma = side.norm_weight.to(y_act.dtype)
        self.eps = float(side.norm_eps)
        # H_t y_t and b_t = J_t y*_t for every active token, built once per
        # sweep in token chunks (prefix sums of h x h moments, no T x T matrix).
        self.Hy = _apply_visible_moments(v, v, y_act, reverse=reverse, window=calib.window)
        self.b = _apply_visible_moments(v, v_ref, y_ref_act, reverse=reverse, window=calib.window)
        valid = calib.valid
        self.mask = None if valid is None else valid.to(y_act.dtype)

    def scan_row(self, i, support, coef, dH, dJ, Xt, rows, *, min_int, max_int, radius, timers, trace, side_name,
                 reduce=None):
        side, h = self.side, self.h
        G, ra, S, T, _ = self.y.shape
        A, N = G * ra, S * T
        y, raw, gamma = self.y, self.raw, self.gamma
        xi = raw[..., i].clone()  # [G, ra, S, T]
        zsq = raw.square().sum(-1) - xi.square()
        beta = self.eps + zsq / h
        n_cur = torch.sqrt(beta + xi.square() / h)
        # d_t (dense) and w_t = gamma_i d_t
        d = torch.zeros(coef.shape[:-1] + (h,) if coef is not None else (1, 1, h), dtype=y.dtype, device=y.device)
        for n, k in enumerate(support):
            d[..., k] = 1.0 if coef is None else coef[..., n]
        gi = gamma[i]
        Hd = dH.unsqueeze(1)  # [G, 1, S, T, h] = (H_t d_t)'
        Jd = dJ.unsqueeze(1)
        wHw = gi * gi * (Hd * d).sum(-1)  # [G, 1, S, T]
        wHy = gi * (Hd * y).sum(-1)  # [G, ra, S, T]
        yHy = (self.Hy * y).sum(-1)
        wb = gi * (Jd * self.y_ref).sum(-1)
        yb = (self.b * y).sum(-1)
        # u = n y - xi w  =>  u'Hu, w'Hu, u'b in terms of the cached products
        uHu = n_cur.square() * yHy - 2 * n_cur * xi * wHy + xi.square() * wHw
        wHu = n_cur * wHy - xi * wHw
        ub = n_cur * yb - xi * wb
        coeffs = [uHu, wHu, wHw.expand_as(uHu), ub, wb.expand_as(uHu), beta]
        coeffs = [c.reshape(A, N).cpu().double() for c in coeffs]
        xi_flat = xi.reshape(A, N).cpu().double()
        mask = None if self.mask is None else self.mask.reshape(1, N).cpu().double()
        timers.lap("prepare")

        def phi(x):
            den = coeffs[5].unsqueeze(-1) + x.square() / h  # x [A, N, M]
            val = (coeffs[0].unsqueeze(-1) + 2 * x * coeffs[1].unsqueeze(-1) + x.square() * coeffs[2].unsqueeze(-1)) / den
            val = val - 2 * (coeffs[3].unsqueeze(-1) + x * coeffs[4].unsqueeze(-1)) / torch.sqrt(den)
            if mask is not None:
                val = val * mask.unsqueeze(-1)
            return val

        s_all = side.scale[rows].cpu().double()
        z_all = side.W_int[rows].cpu().double()
        X64 = Xt.cpu().double()
        offsets = torch.arange(-radius, radius + 1, dtype=torch.float64)
        cur = phi(xi_flat.unsqueeze(-1)).squeeze(-1)  # [A, N]
        m_row = torch.zeros_like(s_all)
        moves = 0
        pred = 0.0
        d_cols = Xt.shape[0]
        for j in range(d_cols):
            s = s_all[:, j]
            z = z_all[:, j]
            lo = torch.maximum(torch.full_like(z, -radius), min_int - z)
            hi = torch.minimum(torch.full_like(z, radius), max_int - z)
            empty = lo > hi
            lo = torch.where(empty, torch.zeros_like(lo), lo)
            hi = torch.where(empty, torch.zeros_like(hi), hi)
            legal = (offsets >= lo.unsqueeze(1)) & (offsets <= hi.unsqueeze(1)) & (offsets != 0) & (s > 0).unsqueeze(1)
            x = X64[j]  # [N]
            cand = xi_flat.unsqueeze(-1) + (s.unsqueeze(1) * offsets).unsqueeze(1) * x.view(1, N, 1)
            dF = (phi(cand) - cur.unsqueeze(-1)).sum(1)  # [A, M]
            if reduce is not None:
                dF = reduce(dF)  # token sum over every rank: identical decisions everywhere
            dF = torch.where(legal, dF, torch.full_like(dF, float("inf")))
            best = dF.argmin(1)
            dbest = dF.gather(1, best.unsqueeze(1)).squeeze(1)
            acc = dbest < 0
            if trace is not None:
                for r in range(A):
                    m_r = int(offsets[best[r]]) if torch.isfinite(dbest[r]) else 0
                    trace.append((side_name, int(rows[r]), j, m_r, float(dbest[r]) if torch.isfinite(dbest[r]) else 0.0,
                                  bool(acc[r])))
            if not bool(acc.any()):
                continue
            m = torch.where(acc, offsets[best], torch.zeros_like(s))
            a = s * m
            xi_flat = xi_flat + a.unsqueeze(1) * x.unsqueeze(0)
            cur = phi(xi_flat.unsqueeze(-1)).squeeze(-1)
            m_row[:, j] = m
            z_all[:, j] = z + m
            moves += int(acc.sum())
            pred += float(dbest[acc].sum())
        timers.lap("score")
        if moves:
            upd = m_row.to(side.W_int.dtype).to(side.W_int.device)
            side.W_int[rows] = side.W_int[rows] + upd
            xi_new = xi_flat.to(y.dtype).to(y.device).reshape(G, ra, S, T)
            self._commit_row(i, d, xi_new, xi, n_cur, Hd)
        timers.lap("refresh")
        return moves, pred

    def _commit_row(self, i, d, xi_new, xi_old, n_old, Hd):
        """Write back the raw row, the normalized vectors and ``H_t y_t``."""
        h = self.h
        gi = self.gamma[i]
        beta = n_old.square() - xi_old.square() / h
        n_new = torch.sqrt(beta + xi_new.square() / h)
        # y(xi) = (u + xi w)/n with u = n_old y_old - xi_old w, w = gi d:
        # y_new = (n_old / n_new) y_old + gi (xi_new - xi_old) / n_new d
        alpha = (n_old / n_new).unsqueeze(-1)
        beta_d = (gi * (xi_new - xi_old) / n_new).unsqueeze(-1)
        self.y.mul_(alpha).add_(beta_d * d)
        self.Hy.mul_(alpha).add_(beta_d * Hd)
        self.raw[..., i] = xi_new


def _apply_visible_moments(v, w, y, *, reverse, window):
    """``(sum_{u in I(t)} v_u w_u') y_t`` for every token, ``[G, ra, S, T, h]``.

    ``v`` / ``w`` are ``[G, rf, S, T, h]`` (summed over ``rf``). One head and
    sequence at a time holds ``T`` running ``h x h`` prefix sums; no ``T x T``
    matrix is formed.
    """
    G, _, S, T, _ = v.shape
    out = torch.empty_like(y)
    for g in range(G):
        for s in range(S):
            vv, ww, yy = v[g, :, s], w[g, :, s], y[g, :, s]
            if reverse:
                vv, ww, yy = vv.flip(-2), ww.flip(-2), yy.flip(-2)
            C = torch.einsum("rth,rtk->thk", vv, ww).cumsum(0)
            if window is not None and int(window) < T:
                wnd = int(window)
                C = torch.cat((C[:wnd], C[wnd:] - C[: T - wnd]), dim=0)
            o = torch.einsum("thk,rtk->rth", C, yy)
            out[g, :, s] = o.flip(-2) if reverse else o
    return out


@torch.no_grad()
def alternating_qk_refine(
    q: QKSide,
    k: QKSide,
    calib: QKCalibration,
    *,
    min_int: int,
    max_int: int,
    radius: int,
    rounds: int,
    block: int = 64,
    dtype: torch.dtype = torch.float32,
    trace: Optional[list] = None,
    mem_probe=None,
    callback=None,
    reduce=None,
    objective: Optional[str] = None,
    proj_weight: float = 0.0,
    topk: Optional[int] = None,
    temperature: Optional[float] = None,
    guard=None,
    acceptance: Optional[str] = None,
    tile: int = 32,
    max_displacement: Optional[int] = None,
    proposal_budget: int = 0,
    exact_budget: int = 0,
    proposal_seed: int = 0,
    diagnostic_limit: int = 0,
    near_zero: float = 1e-10,
    accept_atol: float = 1e-12,
) -> Dict[str, object]:
    """Alternating Q/K sweeps; updates ``q.W_int`` / ``k.W_int`` in place.

    ``objective`` defaults to ``attention_kl``: full teacher-to-student
    attention KL over every visible key, with exact acceptance
    (:func:`~auto_quant.kernels.qk_attention.refine_attention`; ``acceptance``
    ``"scalar"`` by default commits one verified code at a time). The legacy
    objectives run only when named: ``teacher_topk_kl_surrogate`` (with
    ``topk`` / ``temperature``) and ``logit`` (``proj_weight=0`` and no guard
    is the original solver); see the module docstring and
    :func:`resolve_qk_objective`, which rejects options that do not apply to
    the selected objective. With a guard, a side whose last sweep was
    rejected is skipped until the other side has changed (the sweep is
    deterministic, so it would propose the same moves again).

    Each round runs one Q sweep (K frozen) and one K sweep (updated Q
    frozen); it stops early when a round accepts no move. Returns per-round
    accepted moves, the predicted change of ``F`` per sweep, and the time
    spent preparing rows, scoring candidates and refreshing residuals.

    ``trace`` (a list) receives ``(side, row, col, offset, dF, accepted)`` for
    every scanned coordinate; ``callback(event, side, row)`` runs after each
    row commit (``"row"``) and each sweep (``"sweep"``, row ``-1``) with the
    current dot-product vectors in ``callback.state`` (tests).

    ``reduce`` makes the solve data-parallel: ``calib`` holds this rank's
    sequences, and ``reduce(t)`` must return the sum of ``t`` over all ranks
    (identical on every rank, e.g. an all-reduce). Every token sum the
    decisions depend on goes through it, so all ranks take the decisions a
    single process would take on the union of their sequences (up to the
    summation order) and finish with identical codes. A rank may hold no
    sequences; it still joins every reduction.
    """
    device = calib.X.device
    S, T, d = calib.X.shape
    h = q.head_dim
    if k.head_dim != h or q.n_heads % k.n_heads:
        raise ValueError("q/k head shapes are incompatible")
    options = resolve_qk_objective(objective, topk=topk, temperature=temperature, proj_weight=proj_weight,
                                   guard=guard is not None, acceptance=acceptance)
    objective, topk, temperature = options.objective, options.topk, options.temperature
    if options.full:
        from auto_quant.kernels.qk_attention import refine_attention

        return refine_attention(
            q, k, calib, objective=objective, acceptance=options.acceptance, min_int=min_int, max_int=max_int,
            radius=radius, rounds=rounds, block=block, dtype=dtype, trace=trace,
            mem_probe=mem_probe, callback=callback, reduce=reduce, guard=guard,
            tile=tile, max_displacement=max_displacement, proposal_budget=proposal_budget,
            exact_budget=exact_budget, proposal_seed=proposal_seed, diagnostic_limit=diagnostic_limit,
            near_zero=near_zero, accept_atol=accept_atol,
        )
    proj_weight = options.proj_weight
    if (objective != "logit" or proj_weight) and (q.norm_weight is not None or k.norm_weight is not None):
        raise NotImplementedError(
            "the teacher_topk_kl_surrogate objective and the projection term support linear q/k "
            "projections only (no per-head q/k RMSNorm)"
        )
    G, rep = k.n_heads, q.n_heads // k.n_heads
    # One working copy of the inputs, column-major; ``X`` is a view of it.
    Xt = calib.X.reshape(S * T, d).to(dtype).t().contiguous()
    X = Xt.t().view(S, T, d)
    cos = None if calib.cos is None else calib.cos.to(dtype)
    sin = None if calib.sin is None else calib.sin.to(dtype)
    directions = _rotary_directions(h, cos, sin, dtype, device)
    q_ref = calib.q_ref.to(dtype).permute(2, 0, 1, 3).contiguous()
    k_ref = calib.k_ref.to(dtype).permute(2, 0, 1, 3).contiguous()
    timers = _Timers(device)
    pairs = None
    if objective == "teacher_topk_kl_surrogate":
        pairs = _softmax_pairs(q_ref, k_ref, topk=topk, temperature=temperature, valid=calib.valid,
                               window=calib.window, h=h)
    extra = dict(pairs=pairs, proj_weight=proj_weight)
    history: List[Dict[str, float]] = []
    stale = {"q": False, "k": False}

    def guarded(name, side, run):
        # Run one sweep; with a guard, roll it back unless the guard keeps it.
        if guard is not None and stale[name]:
            return 0, 0.0, None
        snapshot = side.W_int.clone() if guard is not None else None
        n_mv, pr = run()
        if guard is None or n_mv == 0:
            return n_mv, pr, None
        if guard(name):
            stale["k" if name == "q" else "q"] = False
            return n_mv, pr, False
        side.W_int.copy_(snapshot)
        stale[name] = True
        return 0, 0.0, True

    def q_sweep():
        q_y, q_raw = project_side(q, X, cos, sin, dtype)
        k_y, _ = project_side(k, X, cos, sin, dtype)
        if pairs is not None:
            pairs.delta = _pair_delta(pairs, q_y, k_y, q_ref, k_ref)
        out = _sweep(
            q, q_y.view(G, rep, S, T, h), q_ref.view(G, rep, S, T, h),
            k_y.view(G, 1, S, T, h), k_ref.view(G, 1, S, T, h), Xt, directions, calib,
            reverse=False, min_int=min_int, max_int=max_int, radius=radius, block=block,
            timers=timers, trace=trace, side_name="q", mem_probe=mem_probe,
            raw_act=q_raw.view(G, rep, S, T, h) if q.norm_weight is not None else None,
            callback=_bind(callback, q_y, k_y), reduce=reduce, **extra,
        )
        if callback is not None:
            callback.state = (q_y, k_y)
            callback("sweep", "q", -1)
        return out

    def k_sweep():
        q_y, _ = project_side(q, X, cos, sin, dtype)
        k_y, k_raw = project_side(k, X, cos, sin, dtype)
        if pairs is not None:
            pairs.delta = _pair_delta(pairs, q_y, k_y, q_ref, k_ref)
        out = _sweep(
            k, k_y.view(G, 1, S, T, h), k_ref.view(G, 1, S, T, h),
            q_y.view(G, rep, S, T, h), q_ref.view(G, rep, S, T, h), Xt, directions, calib,
            reverse=True, min_int=min_int, max_int=max_int, radius=radius, block=block,
            timers=timers, trace=trace, side_name="k", mem_probe=mem_probe,
            raw_act=k_raw.view(G, 1, S, T, h) if k.norm_weight is not None else None,
            callback=_bind(callback, q_y, k_y), reduce=reduce, **extra,
        )
        if callback is not None:
            callback.state = (q_y, k_y)
            callback("sweep", "k", -1)
        return out

    for rnd in range(int(rounds)):
        nq, pq, q_rej = guarded("q", q, q_sweep)
        nk, pk, k_rej = guarded("k", k, k_sweep)
        entry = dict(round=rnd + 1, q_moves=nq, k_moves=nk, q_pred_dF=pq, k_pred_dF=pk)
        if guard is not None:
            entry.update(q_rejected=q_rej, k_rejected=k_rej)
        history.append(entry)
        if nq + nk == 0:
            break
    result = dict(rounds=history, timers=dict(timers.totals))
    if pairs is not None:
        result["teacher_mass"] = pairs.mass
        pairs.delta = None
    return result


def _bind(callback, q_y, k_y):
    """Expose the live head-major ``(q_y, k_y)`` to a test callback."""
    if callback is not None:
        callback.state = (q_y, k_y)
    return callback
