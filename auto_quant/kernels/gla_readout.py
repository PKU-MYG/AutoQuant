"""Exact Q/K integer-code refinement of Gated Linear Attention against the teacher readout MSE.

One GLA head computes ``q_t = W_Q x_t + b_Q``, ``k_t = W_K x_t + b_K``,
``S_t = diag(alpha_t) S_(t-1) + k_t v_t^T`` (``S_0 = 0`` per sequence) and the
pre-normalization readout ``o_t = rho S_t^T q_t``. With the layer inputs,
values and gates frozen, the readout is affine in any single Q or K weight,
so a finite integer move changes the mean squared readout error

    L = (1/C) sum_(window, head, t) mu_t ||o*_t - o_t||^2,   C = sum mu_t d_v

(``mu_t`` per token, or ``mu_(t,h)`` per token and query head) by the exact
quadratic ``dL(m) = a^2 H_jj - 2 a G_j`` (Eq. 4), where ``a`` is the weight
displacement. The solver here (one sweep in the configured side order,
``"qk"`` or ``"kq"``; ``"q"`` / ``"k"`` sweep one side only, the other side's
current codes being the opposite projection) visits every code of the active
side once, block by block (one output channel, ``block`` consecutive input
columns):

* Q side, current K: ``y_t = rho z_(t,c)`` with the state row
  ``z_(t,c) = alpha_(t,c) z_(t-1,c) + k_(t,c) v_t``; Eq. 8 gives
  ``G = (1/C) sum mu (y.r) xi`` and ``H = (1/C) sum mu |y|^2 xi xi^T``.
* K side, current Q: ``U_t = alpha U_(t-1) + v_t xi_t^T`` and
  ``P_t = U_t^T U_t`` by the rank-one recurrence of Eq. 9; Eq. 10 gives
  ``G = (1/C) sum mu lambda U^T r`` and ``H = (1/C) sum mu lambda^2 P`` with
  ``lambda = rho q_(t,c)`` (summed over the query heads sharing the K row).
  ``gram="recurrent"`` runs Eqs. 9-10 token by token; ``gram="chunked"``
  (default) accumulates the same sums chunk by chunk with matrix products
  (identical in exact arithmetic, see :func:`k_block_statistics`).
* Each visit scores every legal code of the coordinate by Eq. 4 with the
  displacement between the two *stored* weights (Section 7), picks the minimum
  with ReQuant's tie rule (candidate order ``-R..-1, 1..R``; the first minimum
  wins) and commits it only when ``dL < -tau`` (``tau`` in mean-MSE units;
  equality keeps the code; ``H_jj = 0`` keeps the code). A commit updates
  ``G <- G - a H[:, j]`` (Eq. 7), so later visits score against the latest
  committed state. At block exit the residual is refreshed once:
  ``r -= delta y`` (Q) or by the ``eta`` replay ``eta_t = alpha eta_(t-1) +
  delta_t v_t``, ``r -= lambda eta`` (K).

Numerical verification (Section 7, ``verify``). The deployed forward
computation is :func:`gla_chunk_readout` on the stored weights in the working
``dtype``, the same function the GLA model runs.

* ``"block"`` (default) certifies descent at block granularity: at the exit
  of a block with commits, one deployed forward of all the layer's heads
  scores every row block (query head on the Q side, KV head on the K side)
  on its own heads, and keeps a row block's moves only if its deployed loss
  falls by more than ``tau`` per committed move (else that row block is
  rolled back). The same forward then becomes the kept heads' readout and
  residual (the "stream a new student forward pass" refresh of Section 4), so
  the residual never drifts from the deployed one.
* ``"code"`` certifies every visit: a visit whose choice or acceptance the
  intervals ``dL +- eps`` do not settle is re-scored by the deployed forward
  at the current committed state. ``eps = bound_factor * u * (a^2 H_jj +
  2|a| sqrt(H_jj Lambda) + 2 sqrt(Lambda L) h/H)`` (``u`` the working unit
  roundoff, ``Lambda`` the mean energy of teacher and student readouts, ``L``
  the current loss, ``h`` the heads the row feeds) is a first-order estimate,
  not a worst-case bound: the first two terms cover the rounding of Eq. 4's
  statistics, the last the deployed forward's own rounding. In float64 both
  are tiny and few visits need a forward. In float32 on real layers the last
  term exceeds most single-code gains (the deployed loss changes by rounding
  noise alone when any code moves), so nearly every visit is re-scored; use
  ``"block"`` there.
* ``"none"`` trusts Eq. 4.

``audit`` samples visits and records the model ``dL``, the deployed ``dL``
and ``eps`` for each.

Recurrent-state surrogate (``state_lambda``, objective ``gla_state_surrogate``).
Given the teacher's own state streams (``GLAReadoutData.teacher_k`` /
``teacher_v`` / ``teacher_glog``), the solver minimizes Eq. 7's

    J = (1/C) sum_(window, t) mu_t [ sum_h ||o*_(t,h) - o_(t,h)||^2
                                     + sum_p lambda_S,p ||S*_(t,p) - S_(t,p)||_F^2 ]

(``p`` the KV heads: each state loss is counted once and every query head's
readout loss is summed; ``lambda_S`` one weight or one per KV head; the same
``C`` as the readout loss, so ``lambda_S = 0`` is the readout objective). The
state does not depend on Q, so a Q visit is scored by the readout term alone
(Eq. 9, current K, as above). A K visit of channel ``c`` (current Q) adds the
error of the state row it writes, ``eps_t = z*_(t,c) - z_(t,c)`` (teacher and
student rows streamed from their own gates, keys and values by
:func:`state_rows`), to the statistics above: ``rr += mu lambda_S eps`` and
``w += mu lambda_S``, i.e. Eq. 11's ``G^K = <U^T (lambda_S eps + rho q_c r)>``
and ``H^K = <(lambda_S + rho^2 q_c^2) U^T U>``. Commits update ``G <- G - a
H[:, j]`` as before; at block exit ``eps -= eta`` with the readout's ``eta``
replay (``E_t <- E_t - a e_c b_t^T``), or, with ``verify="block"``, each KV
head's deployed state change ``(lambda_S,p / C) sum mu (||eps_new||^2 -
||eps_old||^2)`` (state rows of the stored-weight projection) is added to its
heads' readout change before the keep / roll-back decision. ``verify="code"``
and ``audit`` re-score the readout only and are rejected with the state term;
its loss weights must be per token.

:func:`requant_sweep` runs ReQuant's per-projection objective in the same
coordinate order with the same candidates and stored-weight displacements
(one sweep, ``dE < -tau``); it is the reference arm of the matched-budget
comparison (``auto_quant.calibration.gla_refinement``).

Data parallel: ``reduce`` sums the token statistics (``C``, ``L``, ``G``,
``H``, deployed loss changes) over ranks, so every rank takes the same
decisions.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from auto_quant.kernels.qk_refine import QKSide

FP64 = torch.float64
GLA_ORDERS = ("qk", "kq")
#: Orders the solver accepts: both sides (``GLA_ORDERS``) or one side only.
GLA_SWEEP_ORDERS = (*GLA_ORDERS, "q", "k")
GLA_VERIFY = ("block", "code", "none")
GLA_GRAM = ("chunked", "recurrent")
DEFAULT_GLA_ORDER = "qk"
DEFAULT_GLA_VERIFY = "block"
DEFAULT_BOUND_FACTOR = 16.0
#: Chunk length of the decayed scans and the chunked K statistics.
DEFAULT_STAT_CHUNK = 128
#: Log-gates below this are treated as a zero gate (``exp`` underflows in float32).
GLOG_FLOOR = -120.0
#: Elements of the pairwise intra-chunk decay tensor materialized at once.
READOUT_MAX_ELEMENTS = 1 << 25
#: Columns scored per vectorized visit step (speed only; decisions do not depend on it).
VISIT_WINDOW = 32
#: Objective name of the recurrent-state surrogate ``J_lambda`` (readout MSE plus ``lambda_S`` times the state MSE).
GLA_STATE_OBJECTIVE = "gla_state_surrogate"
#: State entries (``S * T * heads * channels * dv``) materialized per channel group by :func:`state_error_sums`.
STATE_MAX_ELEMENTS = 1 << 26

Reducer = Optional[Callable[[torch.Tensor], torch.Tensor]]


# -- Readout ------------------------------------------------------------------------


def _decay_matrix(cum: torch.Tensor) -> torch.Tensor:
    """``W[..., t, u] = exp(cum_t - cum_u)`` for ``u <= t``, else 0 (``cum``: ``[..., L]``)."""
    L = cum.shape[-1]
    upper = torch.ones(L, L, dtype=torch.bool, device=cum.device).triu(1)
    diff = cum.unsqueeze(-1) - cum.unsqueeze(-2)
    return diff.masked_fill_(upper, float("-inf")).exp_()


def decayed_scan(glog: torch.Tensor, x: torch.Tensor, chunk: int = 64) -> torch.Tensor:
    """``h_t = exp(glog_t) h_(t-1) + x_t`` with ``h_0 = 0`` along dim -2 of ``x``.

    ``x`` is ``[..., T, F]``, ``glog`` ``[..., T]`` (``<= 0``). Chunks of
    ``chunk`` steps are solved with a decay matrix, chunk ends are carried
    sequentially; every decay factor is ``exp`` of a non-positive number.
    """
    T, width = x.shape[-2:]
    batch = x.shape[:-2]
    L = max(1, min(int(chunk), T))
    n = -(-T // L)
    pad = n * L - T
    g = glog.to(x.dtype).clamp_min(GLOG_FLOOR)
    if pad:
        g = F.pad(g, (0, pad))
        x = F.pad(x, (0, 0, 0, pad))
    g = g.reshape(*batch, n, L)
    cum = g.cumsum(-1)
    out = _decay_matrix(cum) @ x.reshape(*batch, n, L, width)
    if n > 1:
        E = cum.exp().unsqueeze(-1)
        state = out[..., 0, L - 1, :]
        for i in range(1, n):
            out[..., i, :, :] += E[..., i, :, :] * state.unsqueeze(-2)
            state = out[..., i, L - 1, :]
    return out.reshape(*batch, n * L, width)[..., :T, :]


def _chunk_readout(q, k, v, glog, scale: float, L: int, dtype) -> torch.Tensor:
    B, T, H, dk = q.shape
    dv = v.shape[-1]
    n = -(-T // L)
    pad = n * L - T
    q, k, v, g = (t.to(dtype).transpose(1, 2) for t in (q, k, v, glog))
    g = g.clamp_min(GLOG_FLOOR)
    if pad:
        q, k, v, g = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v, g))
    q = q.reshape(B, H, n, L, dk)
    k = k.reshape(B, H, n, L, dk)
    v = v.reshape(B, H, n, L, dv)
    cum = g.reshape(B, H, n, L, dk).cumsum(-2)
    upper = torch.ones(L, L, dtype=torch.bool, device=q.device).triu(1)
    pair = (cum.unsqueeze(-2) - cum.unsqueeze(-3)).masked_fill_(upper[..., None], float("-inf")).exp_()
    pair.mul_(q.unsqueeze(-2)).mul_(k.unsqueeze(-3))
    o = pair.sum(-1) @ v  # intra-chunk pairs
    del pair
    qe = q * cum.exp()
    kd = k * (cum[..., L - 1:, :] - cum).exp()
    dend = cum[..., L - 1, :].exp()
    S = torch.zeros(B, H, dk, dv, dtype=dtype, device=q.device)
    for i in range(n):
        if i:
            o[:, :, i] += qe[:, :, i] @ S
        S = dend[:, :, i, :, None] * S + kd[:, :, i].transpose(-1, -2) @ v[:, :, i]
    o = (o * scale).reshape(B, H, n * L, dv)[:, :, :T]
    return o.transpose(1, 2)


def gla_chunk_readout(q, k, v, glog, scale: float, *, chunk: int = 32,
                      max_elements: int = READOUT_MAX_ELEMENTS) -> torch.Tensor:
    """GLA readout ``o_t = scale * S_t^T q_t``, ``S_t = diag(exp(glog_t)) S_(t-1) + k_t v_t^T``, ``S_0 = 0``.

    ``q`` / ``k`` / ``glog`` are ``[B, T, H, dk]``, ``v`` ``[B, T, H, dv]``
    (K, V, gates already expanded to the query heads). Computed in float32, or
    float64 when any input is float64; returns ``[B, T, H, dv]``. This is the
    forward the GLA model runs (``auto_quant.modeling.gla``) and the deployed
    computation the refinement verifies against.
    """
    dtype = FP64 if FP64 in (q.dtype, k.dtype, v.dtype, glog.dtype) else torch.float32
    B, T, H, dk = q.shape
    L = max(1, min(int(chunk), T))
    rows = max(1, int(max_elements) // max(1, H * T * L * dk))
    out = torch.empty(B, T, H, v.shape[-1], dtype=dtype, device=q.device)
    for b0 in range(0, B, rows):
        sl = slice(b0, b0 + rows)
        out[sl] = _chunk_readout(q[sl], k[sl], v[sl], glog[sl], scale, L, dtype)
    return out


def reference_readout(q, k, v, glog, scale: float) -> torch.Tensor:
    """Explicit causal pair sum in float64 (Section 7's reference; for tests).

    ``o_t = scale * sum_(u<=t) [sum_c q_tc k_uc prod_(l=u+1..t) alpha_lc] v_u``.
    """
    q, k, v = q.to(FP64), k.to(FP64), v.to(FP64)
    alpha = glog.to(FP64).exp()
    B, T, H, _ = q.shape
    out = torch.zeros(B, T, H, v.shape[-1], dtype=FP64, device=q.device)
    for t in range(T):
        prod = torch.ones_like(q[:, 0])
        for u in range(t, -1, -1):
            out[:, t] += (q[:, t] * k[:, u] * prod).sum(-1, keepdim=True) * v[:, u]
            prod = prod * alpha[:, u]
    return out * scale


# -- Recurrent state ------------------------------------------------------------------


def state_rows(k_c: torch.Tensor, v: torch.Tensor, glog_c: torch.Tensor, chunk: int = DEFAULT_STAT_CHUNK) -> torch.Tensor:
    """State rows ``z_t = alpha_(t,c) z_(t-1) + k_(t,c) v_t`` (``z_0 = 0`` per sequence), i.e. ``S_t^T e_c``.

    ``k_c`` / ``glog_c``: ``[S, T, G]`` (one key channel per KV head) or
    ``[S, T, G, n]`` (``n`` channels); ``v``: ``[S, T, G, dv]``. Returns
    ``[S, T, G, dv]`` or ``[S, T, G, n, dv]``.
    """
    multi = k_c.dim() == 4
    kc = k_c if multi else k_c.unsqueeze(-1)
    gc = glog_c if multi else glog_c.unsqueeze(-1)
    x = kc.unsqueeze(-1) * v.unsqueeze(3)  # [S, T, G, n, dv]
    z = decayed_scan(gc.permute(0, 2, 3, 1), x.permute(0, 2, 3, 1, 4), chunk).permute(0, 3, 1, 2, 4)
    return z if multi else z.squeeze(3)


@torch.no_grad()
def state_error_sums(teacher, student, *, mu: Optional[torch.Tensor] = None, chunk: int = DEFAULT_STAT_CHUNK,
                     max_elements: int = STATE_MAX_ELEMENTS) -> Tuple[torch.Tensor, torch.Tensor]:
    """Recurrent-state error of a student against a teacher, per key channel and KV head (Eq. 2).

    ``teacher`` / ``student``: ``(k, v, glog)`` streams, each from its own
    inputs, ``k`` / ``glog`` ``[S, T, Hk, dk]``, ``v`` ``[S, T, Hk, dv]``;
    ``mu`` ``[S, T]`` token weights (``None``: ones). Returns ``(err, ref)``,
    float64 on the CPU, ``[dk, Hk]``: ``err[c, p] = sum_(s,t) mu_t ||S*_t[c] -
    S_t[c]||^2`` (row ``c`` of KV head ``p``'s state) and ``ref[c, p] = sum
    mu_t ||S*_t[c]||^2``; ``err.sum()`` is ``sum mu ||E_t||_F^2``. Channels
    are processed in groups of at most ``max_elements`` state entries.
    """
    kt, vt, gt = teacher
    ks, vs, gs = student
    S, T, Hk, dk = kt.shape
    if tuple(ks.shape) != tuple(kt.shape) or tuple(vs.shape) != tuple(vt.shape):
        raise ValueError(f"teacher / student streams differ in shape: k {tuple(kt.shape)} / {tuple(ks.shape)}, "
                         f"v {tuple(vt.shape)} / {tuple(vs.shape)}")
    group = max(1, int(max_elements) // max(1, S * T * Hk * vt.shape[-1]))
    w = None if mu is None else mu.reshape(S, T, 1, 1)
    err = torch.zeros(dk, Hk, dtype=FP64)
    ref = torch.zeros(dk, Hk, dtype=FP64)
    for c0 in range(0, dk, group):
        cs = slice(c0, min(dk, c0 + group))
        zt = state_rows(kt[..., cs], vt, gt[..., cs], chunk)  # [S, T, Hk, n, dv]
        zs = state_rows(ks[..., cs], vs, gs[..., cs], chunk)
        e, r = (zt - zs).pow(2).sum(-1), zt.pow(2).sum(-1)  # [S, T, Hk, n]
        del zt, zs
        if w is not None:
            e, r = e * w, r * w
        err[cs] = _to_cpu64(e).sum((0, 1)).t()
        ref[cs] = _to_cpu64(r).sum((0, 1)).t()
    return err, ref


# -- Calibration data -----------------------------------------------------------------


@dataclass
class GLAReadoutData:
    """Frozen calibration streams of one GLA layer.

    ``X`` ``[S, T, D]``: the inputs ``q_proj`` / ``k_proj`` receive in the
    student. ``v`` ``[S, T, Hk, dv]``: student values, zero where the model
    writes nothing into the state. ``glog`` ``[S, T, Hk, dk]``: student
    log forget gates (``<= 0``). ``target`` ``[S, T, H, dv]``: the teacher's
    pre-normalization readout. ``mu`` ``[S, T]`` (per token) or ``[S, T, H]``
    (per token and query head): loss weights (``None``: all ones); a token
    with ``mu = 0`` still writes the state. ``scale``: ``rho``.

    ``teacher_k`` ``[S, T, Hk, dk]``, ``teacher_v`` ``[S, T, Hk, dv]``,
    ``teacher_glog`` ``[S, T, Hk, dk]``: the teacher's keys, values and log
    gates on its own inputs, which stream the reference state ``S*_t`` of the
    state surrogate (needed only with ``state_lambda``).
    """

    X: torch.Tensor
    v: torch.Tensor
    glog: torch.Tensor
    target: torch.Tensor
    scale: float
    mu: Optional[torch.Tensor] = None
    teacher_k: Optional[torch.Tensor] = None
    teacher_v: Optional[torch.Tensor] = None
    teacher_glog: Optional[torch.Tensor] = None


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _to_cpu64(t: torch.Tensor) -> torch.Tensor:
    # Two-step move: MPS float32 -> CPU float64 in one call is unreliable on some torch builds.
    return t.detach().to("cpu").to(FP64)


def _total(t: torch.Tensor, reduce: Reducer) -> torch.Tensor:
    t = _to_cpu64(t)
    return t if reduce is None else _to_cpu64(reduce(t))


# -- K-side statistics (Eqs. 9-10) -------------------------------------------------------


def k_block_statistics_recurrent(glog, v, xi, w, rr) -> Tuple[torch.Tensor, torch.Tensor]:
    """Eqs. 9-10 token by token for one channel and column block (summed over windows).

    ``glog`` ``[S, T, G]`` (this channel's log gate per KV head), ``v``
    ``[S, T, G, dv]``, ``xi`` ``[S, T, b]``, ``w`` ``[S, T, G]`` (``mu sum_h
    lambda_h^2``), ``rr`` ``[S, T, G, dv]`` (``mu sum_h lambda_h r_h``).
    Returns ``(G, H)`` without the ``1/C`` factor: ``[G, b]``, ``[G, b, b]``.
    """
    S, T, Gk, dv = v.shape
    b = xi.shape[-1]
    alpha = glog.clamp_min(GLOG_FLOOR).exp()
    U = torch.zeros(S, Gk, dv, b, dtype=v.dtype, device=v.device)
    P = torch.zeros(S, Gk, b, b, dtype=v.dtype, device=v.device)
    Gs = torch.zeros(Gk, b, dtype=v.dtype, device=v.device)
    Hs = torch.zeros(Gk, b, b, dtype=v.dtype, device=v.device)
    for t in range(T):
        a = alpha[:, t]
        vt = v[:, t]
        x = xi[:, t]
        ell = torch.einsum("sgdb,sgd->sgb", U, vt)  # U_(t-1)^T v_t, before U is overwritten
        U = a[..., None, None] * U + vt.unsqueeze(-1) * x[:, None, None, :]
        cross = torch.einsum("sgb,sc->sgbc", ell, x)
        P = (a * a)[..., None, None] * P + a[..., None, None] * (cross + cross.transpose(-1, -2)) \
            + vt.pow(2).sum(-1)[..., None, None] * (x[:, :, None] * x[:, None, :])[:, None]
        Gs += torch.einsum("sgdb,sgd->gb", U, rr[:, t])
        Hs += torch.einsum("sg,sgbc->gbc", w[:, t], P)
    return Gs, Hs


class KChannelChunks:
    """Chunked Eqs. 9-10 for one K channel (all KV heads, all windows).

    Within a chunk of ``L`` tokens with incoming state ``U_in``,
    ``U_t = E_t U_in + sum_(u<=t) W_tu v_u xi_u^T`` (``E_t``, ``W_tu``:
    products of this channel's gates). Summing ``w_t U_t^T U_t`` and
    ``U_t^T rr_t`` over the chunk gives exactly the Eq. 9/10 sums:

    * ``(sum w E^2) U_in^T U_in``;
    * ``M diag(beta) Xi + (...)^T`` with ``M = U_in^T V^T``,
      ``beta_u = sum_(t>=u) w_t E_t W_tu``;
    * ``Xi^T [(V V^T) o (W^T diag(w) W)] Xi`` (intra-chunk pairs);
    * ``U_in^T sum_t E_t rr_t + Xi^T gamma``,
      ``gamma_u = sum_(t>=u) W_tu <v_u, rr_t>``;

    and the carry ``U_out = E_L U_in + V^T diag(W_(L,.)) Xi``.
    """

    def __init__(self, glog, v, VV, w, L: int):
        S, T, Gk, dv = v.shape
        self.S, self.T, self.G, self.dv, self.L = S, T, Gk, dv, L
        self.n = -(-T // L)
        self.pad = self.n * L - T
        g = glog.clamp_min(GLOG_FLOOR).permute(0, 2, 1)  # [S, G, T]
        wc = w.permute(0, 2, 1)
        if self.pad:
            g = F.pad(g, (0, self.pad))
            wc = F.pad(wc, (0, self.pad))
        cum = g.reshape(S, Gk, self.n, L).cumsum(-1)
        self.W = _decay_matrix(cum)  # [S, G, n, L(t), L(u)]
        self.E = cum.exp()  # [S, G, n, L]
        self.Elast = self.E[..., L - 1]  # [S, G, n]
        self.Wlast = self.W[..., L - 1, :]  # [S, G, n, L]
        wc = wc.reshape(S, Gk, self.n, L)
        self.coef = (wc * self.E * self.E).sum(-1)  # [S, G, n]
        self.beta = (self.W * (wc * self.E).unsqueeze(-1)).sum(-2)  # [S, G, n, L]
        self.K = VV * (self.W.transpose(-1, -2) @ (wc.unsqueeze(-1) * self.W))  # [S, G, n, L, L]
        self.Vc = self._chunks(v.permute(0, 2, 1, 3))  # [S, G, n, L, dv]

    def _chunks(self, t: torch.Tensor) -> torch.Tensor:
        """``[S, G, T, F]`` (or ``[S, T, F]``) -> ``[S, (G,) n, L, F]`` with zero padding."""
        if self.pad:
            t = F.pad(t, (0, 0, 0, self.pad))
        return t.reshape(*t.shape[:-2], self.n, self.L, t.shape[-1])

    def block(self, xi: torch.Tensor, rr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(G, H)`` of columns ``xi`` (``[S, T, b]``) without ``1/C``: ``[G, b]``, ``[G, b, b]``."""
        Xc = self._chunks(xi)  # [S, n, L, b]
        R = self._chunks(rr.permute(0, 2, 1, 3))  # [S, G, n, L, dv]
        delta = torch.einsum("sgnld,sgnl,snlb->sgndb", self.Vc, self.Wlast, Xc)
        U = torch.empty_like(delta)
        U[:, :, 0] = 0
        for i in range(1, self.n):
            U[:, :, i] = self.Elast[:, :, i - 1, None, None] * U[:, :, i - 1] + delta[:, :, i - 1]
        del delta
        H = torch.einsum("sgn,sgndb,sgndc->gbc", self.coef, U, U)
        M = torch.einsum("sgndb,sgnld->sgnbl", U, self.Vc)
        H2 = torch.einsum("sgnbl,sgnl,snlc->gbc", M, self.beta, Xc)
        H = H + H2 + H2.transpose(-1, -2)
        H = H + torch.einsum("snlb,sgnlc->gbc", Xc, self.K @ Xc.unsqueeze(1))
        G = torch.einsum("sgndb,sgnd->gb", U, (self.E.unsqueeze(-1) * R).sum(-2))
        gamma = (self.W * (R @ self.Vc.transpose(-1, -2))).sum(-2)  # [S, G, n, L(u)]
        G = G + torch.einsum("sgnl,snlb->gb", gamma, Xc)
        return G, H


def k_block_statistics(glog, v, xi, w, rr, *, chunk: int = 64, VV=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chunked form of :func:`k_block_statistics_recurrent` (same arguments, same sums)."""
    L = max(1, min(int(chunk), v.shape[1]))
    if VV is None:
        VV = k_value_gram(v, L)
    return KChannelChunks(glog, v, VV, w, L).block(xi, rr)


def k_value_gram(v: torch.Tensor, L: int) -> torch.Tensor:
    """Per-chunk value Gram ``V V^T``, ``[S, G, n, L, L]`` (``v``: ``[S, T, G, dv]``)."""
    S, T, Gk, dv = v.shape
    n = -(-T // L)
    vc = v.permute(0, 2, 1, 3)
    if n * L - T:
        vc = F.pad(vc, (0, 0, 0, n * L - T))
    vc = vc.reshape(S, Gk, n, L, dv)
    return vc @ vc.transpose(-1, -2)


# -- Solver -----------------------------------------------------------------------------


@dataclass
class _RowTables:
    """Per-channel visit tables: row indices, current codes ``[P, D]``, displacements / legality ``[P, D, K]``."""

    r_idx: torch.Tensor
    codes: np.ndarray
    disp: np.ndarray
    legal: np.ndarray
    stored: Optional[np.ndarray] = None
    """``compare`` only: current stored weights of the rows ``[P, D]``."""


@dataclass
class ReconstructionReference:
    """ReQuant's per-projection objective, scored at every visit for comparison only.

    ``E(w) = e^T H e + 2 beta e^T (W* dXXT)`` per row with ``e = w* - w``
    (:func:`~auto_quant.kernels.requant.requant_from_config`): ``W_q`` /
    ``W_k`` the FP weights, ``H`` the input Gram of the student inputs,
    ``dXXT`` the activation-mismatch term (``None``: plain weight MSE). Its
    choice at a visit is its minimizing legal code under strict descent (the
    same candidate order and stored-weight displacements), evaluated from the
    readout solver's state; the solver never acts on it.
    """

    W_q: np.ndarray
    W_k: np.ndarray
    H: np.ndarray
    dXXT: Optional[np.ndarray] = None
    beta: float = 0.0


def _check_option(name: str, value: str, allowed: Sequence[str]) -> str:
    value = str(getattr(value, "value", value)).strip().lower()
    if value not in allowed:
        raise ValueError(f"{name} must be one of {tuple(allowed)}; got {value!r}")
    return value


class GLAReadoutRefiner:
    """One sweep of exact Q/K code refinement of one GLA layer (see the module docstring)."""

    def __init__(
        self,
        q_side: QKSide,
        k_side: QKSide,
        data: GLAReadoutData,
        *,
        min_int: int,
        max_int: int,
        radius: int = 2,
        block: int = 64,
        order: str = DEFAULT_GLA_ORDER,
        tau: float = 0.0,
        verify: str = DEFAULT_GLA_VERIFY,
        bound_factor: float = DEFAULT_BOUND_FACTOR,
        chunk: int = DEFAULT_STAT_CHUNK,
        gram: str = "chunked",
        dtype: torch.dtype = torch.float32,
        reduce: Reducer = None,
        trace: bool = False,
        audit: int = 0,
        audit_seed: int = 0,
        mem_probe: Optional[Callable[[], None]] = None,
        compare: Optional["ReconstructionReference"] = None,
        state_lambda: Optional[Union[float, Sequence[float]]] = None,
    ):
        self.order = _check_option("order", order, GLA_SWEEP_ORDERS)
        self.verify = _check_option("verify", verify, GLA_VERIFY)
        self.gram = _check_option("gram", gram, GLA_GRAM)
        if int(radius) < 1 or int(block) < 1 or int(chunk) < 1:
            raise ValueError(f"radius / block / chunk must be >= 1; got {radius} / {block} / {chunk}")
        if not (math.isfinite(float(tau)) and float(tau) >= 0):
            raise ValueError(f"tau must be a finite number >= 0 (mean-MSE units); got {tau}")
        if not float(bound_factor) >= 0:
            raise ValueError(f"bound_factor must be >= 0; got {bound_factor}")
        self.q_side, self.k_side = q_side, k_side
        self.min_int, self.max_int = int(min_int), int(max_int)
        self.radius, self.block, self.chunk = int(radius), int(block), int(chunk)
        self.tau, self.bound_factor = float(tau), float(bound_factor)
        self.dtype, self.reduce = dtype, reduce
        self.trace_on, self.mem_probe = trace, mem_probe
        X = data.X
        self.dev = X.device
        self.X = X.to(dtype)
        S, T, D = self.X.shape
        self.S, self.T, self.D = S, T, D
        self.H, self.Hk, self.dk = q_side.n_heads, k_side.n_heads, q_side.head_dim
        if k_side.head_dim != self.dk or self.H % self.Hk:
            raise ValueError("q / k sides need the same head size and n_heads divisible by n_kv_heads")
        self.groups = self.H // self.Hk
        self.v = data.v.to(device=self.dev, dtype=dtype)
        self.glog = data.glog.to(device=self.dev, dtype=dtype).clamp_min(GLOG_FLOOR)
        self.target = data.target.to(device=self.dev, dtype=dtype)
        self.dv = self.v.shape[-1]
        if (tuple(self.v.shape) != (S, T, self.Hk, self.dv) or tuple(self.glog.shape) != (S, T, self.Hk, self.dk)
                or tuple(self.target.shape) != (S, T, self.H, self.dv)):
            raise ValueError(
                f"GLA streams are shaped X {tuple(X.shape)}, v {tuple(self.v.shape)}, glog "
                f"{tuple(self.glog.shape)}, target {tuple(self.target.shape)}; expected v [S, T, {self.Hk}, dv], "
                f"glog [S, T, {self.Hk}, {self.dk}], target [S, T, {self.H}, dv]")
        for side in (q_side, k_side):
            if tuple(side.W_int.shape) != (side.n_heads * self.dk, D):
                raise ValueError(f"codes shaped {tuple(side.W_int.shape)}, expected [{side.n_heads * self.dk}, {D}]")
        mu = (torch.ones(S, T, dtype=dtype, device=self.dev) if data.mu is None
              else data.mu.to(device=self.dev, dtype=dtype))
        self.mu_per_head = mu.dim() == 3
        if tuple(mu.shape) != ((S, T, self.H) if self.mu_per_head else (S, T)):
            raise ValueError(f"mu shaped {tuple(mu.shape)}; expected [S, T] or [S, T, {self.H}]")
        # ``self.mu`` is always [S, T, H]; ``self._mu_tok`` ([S, T, 1]) is the per-token weight when there is one.
        self._mu_tok = None if self.mu_per_head else mu.unsqueeze(-1)
        self.mu = mu if self.mu_per_head else self._mu_tok.expand(S, T, self.H)
        self.scale = float(data.scale)
        self.ks = [k for k in range(-self.radius, self.radius + 1) if k != 0]
        self.unit = float(torch.finfo(dtype).eps) / 2
        self.C = (float(_total(mu.sum(), reduce)) * self.dv if self.mu_per_head
                  else float(_total(mu.sum(), reduce)) * self.H * self.dv)
        if not self.C > 0:
            raise ValueError("no scored readout (sum of mu is 0)")
        self._init_state(data, state_lambda, int(audit))
        self.timers: Dict[str, float] = {}
        self.records: List[dict] = []
        self.stats = {side: dict(visits=0, scored=0, accepted=0, uncertain=0, verified=0, verify_flips=0,
                                 deployed_forwards=0, block_checks=0, block_rollbacks=0, rolled_back_moves=0,
                                 code_changes=0, model_gain=0.0) for side in ("q", "k")}
        self.audit_rows: List[dict] = []
        self._dep: Optional[torch.Tensor] = None  # verify="block": deployed readout of the committed state
        self._audit_cols: Dict[str, Dict[Tuple[int, int], List[int]]] = {}
        for side, keys in self._audit_plan(int(audit), int(audit_seed)).items():
            index: Dict[Tuple[int, int], List[int]] = {}
            for p, c, col in sorted(keys):
                index.setdefault((p, c), []).append(col)
            self._audit_cols[side] = index
        self.compare = compare
        if compare is not None:
            for side, W in (("q", compare.W_q), ("k", compare.W_k)):
                if tuple(W.shape) != tuple((q_side if side == "q" else k_side).W_int.shape):
                    raise ValueError(f"compare: FP {side} weight shaped {tuple(W.shape)}")
        self.comparison = {side: dict(visits=0, differ=0, readout_only=0, reconstruction_only=0, both_differ=0)
                           for side in ("q", "k")}
        self._t = None
        self._excluded = 0.0

    def _init_state(self, data: GLAReadoutData, state_lambda, audit: int) -> None:
        """State-surrogate setup: ``lambda_S`` per KV head and the teacher's state streams (module docstring)."""
        self.state_on = state_lambda is not None
        self.objective = GLA_STATE_OBJECTIVE if self.state_on else "gla_readout_mse"
        self._zt = self._eps_c = self._serr = None
        if not self.state_on:
            return
        lam = torch.as_tensor(state_lambda, dtype=FP64).flatten()
        if lam.numel() == 1:
            lam = lam.expand(self.Hk)
        if lam.numel() != self.Hk or not bool(torch.isfinite(lam).all()) or bool((lam < 0).any()):
            raise ValueError(f"state_lambda must be one finite value >= 0 or one per KV head ({self.Hk}); "
                             f"got {state_lambda}")
        if self.mu_per_head:
            raise ValueError("the state surrogate needs per-token loss weights (mu [S, T])")
        if self.verify == "code" or audit > 0:
            raise ValueError("verify='code' and audit score the readout only; the state surrogate supports "
                             "verify 'block' or 'none' without audit")
        streams = (data.teacher_k, data.teacher_v, data.teacher_glog)
        if any(t is None for t in streams):
            raise ValueError("the state surrogate needs the teacher's state streams (teacher_k / teacher_v / "
                             "teacher_glog)")
        S, T, Hk, dk, dv = self.S, self.T, self.Hk, self.dk, self.dv
        self.tk, self.tv, self.tglog = (t.to(device=self.dev, dtype=self.dtype) for t in streams)
        self.tglog = self.tglog.clamp_min(GLOG_FLOOR)
        if (tuple(self.tk.shape) != (S, T, Hk, dk) or tuple(self.tv.shape) != (S, T, Hk, dv)
                or tuple(self.tglog.shape) != (S, T, Hk, dk)):
            raise ValueError(f"teacher streams shaped k {tuple(self.tk.shape)}, v {tuple(self.tv.shape)}, glog "
                             f"{tuple(self.tglog.shape)}; expected [S, T, {Hk}, {dk}] / [S, T, {Hk}, {dv}]")
        self.lam_state = [float(x) for x in lam]
        self._lam_cpu = lam.clone()  # [Hk] float64
        self._w_state = self._mu_tok * lam.to(device=self.dev, dtype=self.dtype)  # [S, T, Hk]: mu lambda_S

    # -- recurrent-state term --------------------------------------------------------------

    def _state_row_error(self, c: int, k_c: torch.Tensor) -> torch.Tensor:
        """``eps = z*_(.,c) - z_(.,c)``, ``[S, T, Hk, dv]``: state row ``c`` of the student keys ``k_c`` vs the teacher's."""
        return self._zt - state_rows(k_c, self.v, self.glog[..., c], self.chunk)

    def _row_error_sums(self, eps: torch.Tensor) -> torch.Tensor:
        """``sum mu ||eps||^2`` per KV head (``[Hk]``, float64 on the CPU, over windows and ranks)."""
        return self._rank_sum((eps.pow(2).sum(-1) * self._mu_tok).sum(1))

    def _state_sums(self, k: torch.Tensor) -> torch.Tensor:
        """``[dk, Hk]``: ``sum mu ||S*_t[c] - S_t[c]||^2`` of the student keys ``k`` (``[S, T, Hk, dk]``), over ranks."""
        err, _ = state_error_sums((self.tk, self.tv, self.tglog), (k, self.v, self.glog), mu=self._mu_tok[..., 0],
                                  chunk=self.chunk)
        return _total(err, self.reduce)

    def _state_loss(self, sums: torch.Tensor) -> float:
        """State term of ``J`` (``(1/C) sum_p lambda_S,p sum mu ||E_p||_F^2``) from :meth:`_state_sums`."""
        return float((sums * self._lam_cpu).sum()) / self.C

    def _state_mse(self, sums: torch.Tensor) -> float:
        """Per-entry state MSE ``sum mu ||E||_F^2 / (sum mu * Hk * dk * dv)`` (Eq. 2 divided by ``dk dv``)."""
        return float(sums.sum()) / (self.C / (self.H * self.dv) * self.Hk * self.dk * self.dv)

    # -- bookkeeping ------------------------------------------------------------------

    def _lap(self, name: Optional[str]) -> None:
        """Close the current timing lap as ``name``; diagnostic time (``compare``) is not charged to it."""
        _sync(self.dev)
        now = time.perf_counter()
        if name is not None and self._t is not None:
            self.timers[name] = self.timers.get(name, 0.0) + now - self._t - self._excluded
        if self._excluded:
            self.timers["compare"] = self.timers.get("compare", 0.0) + self._excluded
        self._excluded = 0.0
        self._t = now
        if self.mem_probe is not None:
            self.mem_probe()

    def _audit_plan(self, count: int, seed: int) -> Dict[str, set]:
        plan: Dict[str, set] = {"q": set(), "k": set()}
        if count <= 0:
            return plan
        gen = torch.Generator().manual_seed(seed)
        for side, heads in (("q", self.H), ("k", self.Hk)):
            total = heads * self.dk * self.D
            picks = torch.randperm(total, generator=gen)[:min(count, total)].tolist()
            plan[side] = {(p // (self.dk * self.D), (p // self.D) % self.dk, p % self.D) for p in picks}
        return plan

    # -- projections and deployed forward ----------------------------------------------

    def _weights(self, side: QKSide, rows) -> torch.Tensor:
        W_int = side.W_int[rows]
        W = (W_int.to(self.dtype) - side.zero[rows].to(self.dtype)) * side.scale[rows].to(self.dtype)
        return W if side.storage_dtype is None else W.to(side.storage_dtype).to(self.dtype)

    def _project(self, side: QKSide, rows) -> torch.Tensor:
        out = self.X @ self._weights(side, rows).t()
        if side.bias is not None:
            out = out + side.bias[rows].to(self.dtype)
        return out

    def _project_side(self, side: QKSide) -> torch.Tensor:
        rows = torch.arange(side.n_heads * self.dk, device=self.dev)
        return self._project(side, rows).view(self.S, self.T, side.n_heads, self.dk)

    def _channel_proj(self, side: QKSide, rows) -> torch.Tensor:
        """Projection ``[S, T, P]`` of one channel's stored rows (block checks and channel-end updates use this one
        path, always on all ``P`` rows, so an unchanged row projects to the same values)."""
        return self._project(side, rows)

    def _heads(self, side: str, p: int) -> List[int]:
        return [p] if side == "q" else list(range(p * self.groups, (p + 1) * self.groups))

    def _rank_sum(self, per: torch.Tensor) -> torch.Tensor:
        """``per`` (``[S, ...]``) summed over its windows and over ranks, in float64 on the CPU.

        The windows are summed before the reduction, so ranks holding different
        numbers of windows reduce tensors of the same shape.
        """
        return _total(_to_cpu64(per).sum(0, keepdim=True), self.reduce)[0]

    def _readout(self, q: torch.Tensor, k: torch.Tensor, kv: Sequence[int]) -> torch.Tensor:
        """Deployed readout of the query heads ``q`` (``[S, T, h, dk]``) reading the KV heads ``kv``."""
        idx = torch.tensor(list(kv), device=self.dev)
        v = self.v.index_select(2, idx)
        g = self.glog.index_select(2, idx)
        if k.shape[2] != q.shape[2]:
            rep = q.shape[2] // k.shape[2]
            k, v, g = (t.repeat_interleave(rep, dim=2) for t in (k, v, g))
        return gla_chunk_readout(q, k, v, g, self.scale)

    def _full_readout(self) -> torch.Tensor:
        return self._readout(self.q, self.k.repeat_interleave(self.groups, dim=2),
                             [h // self.groups for h in range(self.H)])

    def _mean_sq(self, t: torch.Tensor) -> float:
        """``(1/C) sum mu |t|^2`` over ranks (``t``: ``[S, T, heads, dv]``)."""
        per = (t.pow(2).sum(-1) * self.mu).sum(dim=(1, 2))
        return float(self._rank_sum(per)) / self.C

    def deployed_loss(self) -> float:
        """``L`` (``J`` with the state term) of the sides' current stored weights by the deployed forward."""
        q, k = self._project_side(self.q_side), self._project_side(self.k_side)
        loss = self._mean_sq(self.target - self._readout(q, k.repeat_interleave(self.groups, dim=2),
                                                          [h // self.groups for h in range(self.H)]))
        return loss + self._state_loss(self._state_sums(k)) if self.state_on else loss

    def _resync(self) -> None:
        self.q = self._project_side(self.q_side)
        self.k = self._project_side(self.k_side)
        self.out = self._full_readout()
        self.r = self.target - self.out

    def _head_output(self, side: str, p: int, override: Optional[Tuple[int, int, int]] = None):
        """``(readout, heads)``: deployed readout of the query heads affected by row block ``p`` of ``side``.

        ``override = (row, col, code)`` substitutes one code (candidate scoring).
        """
        dk, g = self.dk, self.groups
        if side == "q":
            heads, kv = [p], [p // g]
        else:
            heads, kv = list(range(p * g, (p + 1) * g)), [p]
        q_rows = torch.tensor([h * dk + c for h in heads for c in range(dk)], device=self.dev)
        k_rows = torch.tensor([kv[0] * dk + c for c in range(dk)], device=self.dev)
        saved = None
        target_side = self.q_side if side == "q" else self.k_side
        if override is not None:
            row, col, code = override
            saved = int(target_side.W_int[row, col])
            target_side.W_int[row, col] = code
        try:
            q = self._project(self.q_side, q_rows).view(self.S, self.T, len(heads), dk)
            k = self._project(self.k_side, k_rows).view(self.S, self.T, 1, dk)
        finally:
            if saved is not None:
                target_side.W_int[override[0], override[1]] = saved
        self.stats[side]["deployed_forwards"] += 1
        return self._readout(q, k, kv), heads

    def _deployed_gain(self, side: str, p: int, base: torch.Tensor, heads, row: int, col: int, code: int) -> float:
        """Deployed ``L(candidate) - L(current)`` of one code of row ``row`` (``base``: current readout)."""
        cand, _ = self._head_output(side, p, (row, col, code))
        target = self.target[:, :, heads]
        diff = base - cand
        per = ((diff * (2 * target - base - cand)).sum(-1) * self.mu[:, :, heads]).sum(dim=(1, 2))
        return float(self._rank_sum(per)) / self.C

    # -- block statistics ----------------------------------------------------------------

    def _blocks(self):
        for j0 in range(0, self.D, self.block):
            yield j0, min(self.D, j0 + self.block)

    def _fetch(self, Gv: torch.Tensor, Hm: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        """``(G, H) / C`` summed over ranks, as float64 arrays (one transfer)."""
        packed = _total(torch.cat([Gv.reshape(-1), Hm.reshape(-1)]), self.reduce) / self.C
        n = Gv.numel()
        return packed[:n].view(Gv.shape).numpy(), packed[n:].view(Hm.shape).numpy()

    def _q_channel(self, c: int) -> torch.Tensor:
        """``y = rho z_(.,c)`` per KV head, ``[S, T, Hk, dv]`` (state row written by the current K, V, gates)."""
        x = self.k[..., c].unsqueeze(-1) * self.v  # [S, T, Hk, dv]
        z = decayed_scan(self.glog[..., c].permute(0, 2, 1), x.permute(0, 2, 1, 3), self.chunk)
        return self.scale * z.permute(0, 2, 1, 3)

    def _run_q(self) -> None:
        S, T, Hk, g, dk = self.S, self.T, self.Hk, self.groups, self.dk
        for c in range(dk):
            self._lap(None)
            y = self._q_channel(c)  # [S, T, Hk, dv]
            ysq = y.pow(2).sum(-1)  # [S, T, Hk]
            # Eq. 8 weights per KV head (per-token mu) or per query head (per-head mu)
            weight = self.mu * ysq.repeat_interleave(g, dim=2) if self.mu_per_head else self._mu_tok * ysq
            rows = [h * dk + c for h in range(self.H)]
            tables = self._row_tables(self.q_side, rows)
            self._lap("q_build")
            for j0, j1 in self._blocks():
                xi = self.X[..., j0:j1]
                Hm = torch.einsum("stg,sti,stj->gij", weight, xi, xi)  # Eq. 8
                e = (y.unsqueeze(3) * self.r.view(S, T, Hk, g, self.dv)).sum(-1).view(S, T, self.H)
                Gv = torch.einsum("sth,sti->hi", e * self.mu, xi)
                Gv, Hm = self._fetch(Gv, Hm)
                if not self.mu_per_head:
                    Hm = np.repeat(Hm, g, axis=0)
                self._lap("q_build")
                u = self._visit_block("q", rows, tables, j0, j1, Gv, Hm, c)
                if u is not None and self.verify != "block":  # block mode re-streams r from the forward
                    delta = xi @ torch.from_numpy(u).to(device=self.dev, dtype=self.dtype).t()  # [S, T, H]
                    self.r.view(S, T, Hk, g, self.dv).sub_(delta.view(S, T, Hk, g, 1) * y.unsqueeze(3))
                    self._lap("q_refresh")
            if self.verify != "block":  # block checks keep the cached projections current
                self.q[..., c] = self._channel_proj(self.q_side, rows)
            self._lap("q_refresh")

    def _run_k(self) -> None:
        S, T, Hk, g, dk, dv = self.S, self.T, self.Hk, self.groups, self.dk, self.dv
        self._lap(None)
        L = max(1, min(self.chunk, T))
        VV = k_value_gram(self.v, L) if self.gram == "chunked" else None
        self._lap("k_build")
        for c in range(dk):
            self._lap(None)
            lam = (self.scale * self.q[..., c]).view(S, T, Hk, g)
            if self.mu_per_head:  # mu sum_h lambda_h^2 over the query heads sharing the KV head
                mu_g = self.mu.view(S, T, Hk, g)
                weight = (mu_g * lam.pow(2)).sum(-1)  # [S, T, Hk]
            else:
                weight = self._mu_tok * lam.pow(2).sum(-1)  # [S, T, Hk]
            gc = self.glog[..., c]  # [S, T, Hk]
            if self.state_on:  # Eq. 11: curvature weight lambda_S + rho^2 q_c^2, state row error of the current K
                weight = weight + self._w_state
                self._zt = state_rows(self.tk[..., c], self.tv, self.tglog[..., c], self.chunk)
                self._eps_c = self._state_row_error(c, self.k[..., c])
            chunks = KChannelChunks(gc, self.v, VV, weight, L) if self.gram == "chunked" else None
            rows = [p * dk + c for p in range(Hk)]
            tables = self._row_tables(self.k_side, rows)
            self._lap("k_build")
            for j0, j1 in self._blocks():
                xi = self.X[..., j0:j1]
                if self.mu_per_head:
                    rr = (mu_g.unsqueeze(-1) * lam.unsqueeze(-1) * self.r.view(S, T, Hk, g, dv)).sum(3)
                else:
                    rr = (lam.unsqueeze(-1) * self.r.view(S, T, Hk, g, dv)).sum(3) * self._mu_tok.unsqueeze(-1)
                if self.state_on:  # Eq. 11: G^K = <U^T (lambda_S eps + rho q_c r)>
                    rr = rr + self._w_state.unsqueeze(-1) * self._eps_c
                if chunks is not None:
                    Gv, Hm = chunks.block(xi, rr)
                else:
                    Gv, Hm = k_block_statistics_recurrent(gc, self.v, xi, weight, rr)
                Gv, Hm = self._fetch(Gv, Hm)
                self._lap("k_build")
                u = self._visit_block("k", rows, tables, j0, j1, Gv, Hm, c)
                if u is not None and self.verify != "block":
                    delta = xi @ torch.from_numpy(u).to(device=self.dev, dtype=self.dtype).t()  # [S, T, Hk]
                    eta = decayed_scan(gc.permute(0, 2, 1), (delta.unsqueeze(-1) * self.v).permute(0, 2, 1, 3),
                                       self.chunk).permute(0, 2, 1, 3)  # [S, T, Hk, dv]
                    self.r.view(S, T, Hk, g, dv).sub_(lam.unsqueeze(-1) * eta.unsqueeze(3))
                    if self.state_on:  # Section 5: E_t <- E_t - a e_c b_t^T (row c of every KV head)
                        self._eps_c.sub_(eta)
                    self._lap("k_refresh")
            if self.verify != "block":
                self.k[..., c] = self._channel_proj(self.k_side, rows)
            if self.state_on:  # this channel's state error of the committed keys
                self._serr[c] = self._row_error_sums(self._state_row_error(c, self.k[..., c]))
                self._zt = self._eps_c = None
            self._lap("k_refresh")

    # -- visits --------------------------------------------------------------------------

    def _row_tables(self, sd: QKSide, rows: List[int]) -> "_RowTables":
        """Codes, legal moves and stored-weight displacements of whole rows (one transfer per channel)."""
        r_idx = torch.tensor(rows, device=self.dev)
        codes0 = sd.W_int.index_select(0, r_idx)  # [P, D]
        cand = codes0.unsqueeze(-1) + torch.tensor(self.ks, device=self.dev, dtype=codes0.dtype)  # [P, D, K]
        sc = sd.scale.index_select(0, r_idx).to(self.dtype).unsqueeze(-1)
        zp = sd.zero.index_select(0, r_idx).to(self.dtype).unsqueeze(-1)

        def stored(n):
            w = (n.to(self.dtype) - zp) * sc
            return w if sd.storage_dtype is None else w.to(sd.storage_dtype).to(self.dtype)

        # Section 7: the displacement of a move is the difference of the two stored weights.
        disp = (_to_cpu64(stored(cand)) - _to_cpu64(stored(codes0.unsqueeze(-1)))).numpy()
        legal = ((cand >= self.min_int) & (cand <= self.max_int)).cpu().numpy()
        current = _to_cpu64(stored(codes0.unsqueeze(-1)).squeeze(-1)).numpy() if self.compare is not None else None
        return _RowTables(r_idx, codes0.cpu().numpy().astype(np.int64), disp, legal, current)

    def _visit_block(self, side: str, rows: List[int], tables: "_RowTables", j0: int, j1: int,
                     G: np.ndarray, Hm: np.ndarray, channel: int) -> Optional[np.ndarray]:
        """Visit every coordinate ``(p, j)`` of the block; returns the committed displacements ``u``.

        Row blocks ``p`` (query heads on the Q side, KV heads on the K side) do
        not interact, so each one is visited column by column on its own. A
        run of columns whose best move is certainly rejected is settled in one
        vectorized step; every commit (Eq. 7) and every uncertain or audited
        visit is handled individually, against the latest ``G``.
        """
        sd = self.q_side if side == "q" else self.k_side
        st = self.stats[side]
        P, b = G.shape
        codes, ks_arr = tables.codes, np.asarray(self.ks)
        entry = codes[:, j0:j1].copy()
        u = np.zeros((P, b))
        committed: List[List[float]] = [[] for _ in range(P)]
        diag = np.einsum("pii->pi", Hm)
        tau, check = self.tau, self.verify == "code" and self.bound_factor > 0
        frac = len(self._heads(side, 0)) / self.H
        audits = self._audit_cols.get(side, {})
        ref = self._compare_block(side, rows, tables, j0, j1) if self.compare is not None else None
        for p in range(P):
            audit_cols = [c - j0 for c in audits.get((p, channel), ()) if j0 <= c < j1]
            j = 0
            while j < b:
                # Score a window of the remaining columns against the current G; a commit
                # changes G, so only the columns up to the first flagged one are settled.
                e = min(b, j + VISIT_WINDOW)
                a = tables.disp[p, j0 + j:j0 + e]  # [m, K]
                h = diag[p, j:e]
                ok = tables.legal[p, j0 + j:j0 + e] & (h > 0)[:, None]
                dL = np.where(ok, a * a * h[:, None] - 2.0 * a * G[p, j:e, None], np.inf)
                m = dL.shape[0]
                ar = np.arange(m)
                best = dL.argmin(1)  # first minimum: ReQuant's candidate order -R..-1, 1..R
                dbest = dL[ar, best]
                flag = dbest < -tau
                if check:
                    eps = self._eps(a, h[:, None], frac)
                    lo = dL - eps
                    hi_best = dbest + eps[ar, best]
                    plaus = ok & (lo <= np.minimum(hi_best, -tau)[:, None]) & (lo < -tau)
                    count = plaus.sum(1)
                    uncertain = ~((count == 0) | ((count == 1) & plaus[ar, best] & (hi_best < -tau)))
                    flag |= uncertain
                for c in audit_cols:
                    if j <= c < e:
                        flag[c - j] = True
                if self.trace_on:
                    flag[:] = True
                hits = np.flatnonzero(flag)
                stop = int(hits[0]) if hits.size else m
                st["visits"] += stop
                st["scored"] += int(ok[:stop].any(1).sum())
                ref_step = self._compare_run(side, ref, p, j, stop, a, tables.legal[p, j0 + j:j0 + e]) \
                    if ref is not None else None
                if stop == m:
                    j = e
                    continue
                i, jj = stop, j + stop
                col = j0 + jj
                st["visits"] += 1
                j = jj + 1
                if not ok[i].any():
                    if self.trace_on:
                        self._record(side, p, rows[p], col, channel, codes[p, col], None, 0.0, False, "no_move", dL[i])
                    if ref is not None:
                        self._compare_visit(side, 0, ref_step)
                    continue
                st["scored"] += 1
                k_best, acc, decided = int(best[i]), bool(dbest[i] < -tau), "model"
                audit = jj in audit_cols
                if check and uncertain[i]:
                    st["uncertain"] += 1
                    candidates = [int(x) for x in np.flatnonzero(plaus[i])]
                    gains = self._verify_codes(side, sd, p, rows[p], tables, j0, jj, candidates)
                    k_new = min(candidates, key=lambda x: (gains[x], x))
                    acc_new = gains[k_new] < -tau
                    st["verified"] += 1
                    if (k_new, acc_new) != (k_best, acc) and (acc or acc_new):
                        st["verify_flips"] += 1
                    for x, gv in gains.items():
                        self._audit_row(side, p, col, float(dL[i, x]), gv, float(eps[i, x]), "verify")
                    k_best, acc, decided, audit = k_new, acc_new, "verified", False
                if audit:
                    gv = self._verify_codes(side, sd, p, rows[p], tables, j0, jj, [k_best], "audit")[k_best]
                    e = float(self._eps(a[i, k_best], h[i], frac))
                    self._audit_row(side, p, col, float(dL[i, k_best]), gv, e, "audit")
                if self.trace_on:
                    self._record(side, p, rows[p], col, channel, codes[p, col], self.ks[k_best],
                                 float(dL[i, k_best]), acc, decided, dL[i])
                if ref is not None:
                    self._compare_visit(side, self.ks[k_best] if acc else 0, ref_step)
                if acc:
                    step = a[i, k_best]
                    codes[p, col] += ks_arr[k_best]
                    u[p, jj] += step
                    G[p] -= step * Hm[p, :, jj]  # Eq. 7
                    if ref is not None:
                        ref["G"][p] -= step * ref["H"][jj]
                    gain = float(dL[i, k_best])
                    self.L_model += gain
                    st["accepted"] += 1
                    st["model_gain"] += gain
                    committed[p].append(gain)
        self._lap(f"{side}_visit")
        if self.verify == "block" and any(committed):
            self._check_block(side, sd, rows, tables, j0, j1, entry, committed, u, channel)
            self._lap(f"{side}_verify")
        if ref is not None:  # committed displacements after any rollback (exact differences of stored weights)
            tables.stored[:, j0:j1] = ref["entry"] + u
        changed = codes[:, j0:j1] != entry
        if changed.any():
            c_idx = torch.arange(j0, j1, device=self.dev)
            sd.W_int[tables.r_idx.unsqueeze(1), c_idx.unsqueeze(0)] = torch.from_numpy(codes[:, j0:j1].copy()).to(sd.W_int)
            st["code_changes"] += int(changed.sum())
        return u if np.any(u != 0) else None

    # -- matched-trace comparison (diagnostic; its time is excluded from the timers) --------

    def _compare_block(self, side, rows, tables, j0, j1) -> dict:
        """Block-entry gradient of :class:`ReconstructionReference` for the block's rows."""
        started = time.perf_counter()
        cmp = self.compare
        W = (cmp.W_q if side == "q" else cmp.W_k)[rows]
        Gx = (W - tables.stored) @ cmp.H[:, j0:j1]
        if cmp.dXXT is not None and cmp.beta:
            Gx += cmp.beta * (W @ cmp.dXXT[:, j0:j1])
        ref = dict(G=Gx, H=cmp.H[j0:j1, j0:j1], diag=np.diagonal(cmp.H)[j0:j1].copy(),
                   entry=tables.stored[:, j0:j1].copy())
        self._excluded += time.perf_counter() - started
        return ref

    def _compare_run(self, side, ref, p, j, stop, a, legal) -> Optional[int]:
        """Score the reference on the columns this pass settles; returns its step at the individual column."""
        started = time.perf_counter()
        upto = min(stop + 1, a.shape[0])
        aa = a[:upto]
        dX = np.where(legal[:upto], aa * aa * ref["diag"][j:j + upto, None] - 2.0 * aa * ref["G"][p, j:j + upto, None],
                      np.inf)
        best = dX.argmin(1)
        steps = np.where(dX[np.arange(upto), best] < 0, np.asarray(self.ks)[best], 0)
        moved = int(np.count_nonzero(steps[:stop]))  # the readout kept every one of these codes
        stats = self.comparison[side]
        stats["visits"] += stop
        stats["differ"] += moved
        stats["reconstruction_only"] += moved
        self._excluded += time.perf_counter() - started
        return int(steps[stop]) if stop < upto else None

    def _compare_visit(self, side, readout_step: int, ref_step: int) -> None:
        stats = self.comparison[side]
        stats["visits"] += 1
        if readout_step != ref_step:
            stats["differ"] += 1
            key = "reconstruction_only" if readout_step == 0 else "readout_only" if ref_step == 0 else "both_differ"
            stats[key] += 1

    def _verify_codes(self, side, sd, p, row, tables, j0, jj, candidates, purpose: str = "verify") -> Dict[int, float]:
        """Deployed ``L(candidate) - L(current)`` of candidate moves (indices into ``ks``) at column ``j0 + jj``.

        ``purpose="audit"`` (diagnostic) is timed as ``{side}_audit``, apart from verification.
        """
        self._lap(f"{side}_visit")
        if jj:
            # The block's earlier commits of this row are on the device only at block exit.
            sd.W_int[row, j0:j0 + jj] = torch.from_numpy(tables.codes[p, j0:j0 + jj].copy()).to(sd.W_int)
        col = j0 + jj
        base, heads = self._head_output(side, p)
        gains = {x: self._deployed_gain(side, p, base, heads, row, col, int(tables.codes[p, col]) + self.ks[x])
                 for x in candidates}
        self._lap(f"{side}_{purpose}")
        if purpose == "audit":  # diagnostic forwards are not part of the solver's work
            self.stats[side]["deployed_forwards"] -= 1 + len(candidates)
            self.stats[side]["audit_forwards"] = self.stats[side].get("audit_forwards", 0) + 1 + len(candidates)
        return gains

    def _eps(self, a, h, frac: float):
        """Rounding estimate of a model ``dL`` versus the deployed forward (module docstring)."""
        deployed = 2.0 * math.sqrt(self._energy * max(self.L_model, 0.0)) * frac
        return self.bound_factor * self.unit * (a * a * h + 2.0 * np.abs(a) * np.sqrt(h * self._energy) + deployed)

    def _check_block(self, side, sd, rows, tables, j0, j1, entry, committed, u, channel) -> None:
        """``verify="block"``: keep a row block's moves only if the deployed loss falls by more than ``tau`` per move.

        One deployed forward of every head of the layer (the computation the
        model runs) checks all of the block's row blocks with commits; row
        blocks do not interact, so each is judged on its own heads.
        ``self._dep`` is the deployed readout of the committed state (the full
        forward at side start): a kept row block's forward becomes its heads'
        readout and residual, a rolled-back one keeps the old readout,
        projection and codes.
        """
        st = self.stats[side]
        checked = [p for p, gains in enumerate(committed) if gains]
        st["block_checks"] += len(checked)
        cache = self.q if side == "q" else self.k
        old = cache[..., channel].clone()  # [S, T, P]
        for p in checked:
            sd.W_int[rows[p], j0:j1] = torch.from_numpy(tables.codes[p, j0:j1].copy()).to(sd.W_int)
        new = self._channel_proj(sd, tables.r_idx)
        idx = torch.tensor(checked, device=self.dev)
        cache[..., channel].index_copy_(2, idx, new.index_select(2, idx))
        before = self._dep
        after = self._full_readout()
        st["deployed_forwards"] += 1
        per = (((before - after) * (2 * self.target - before - after)).sum(-1) * self.mu).sum(1)
        change = self._rank_sum(per) / self.C  # [H]
        state_change = eps_new = None
        if side == "k" and self.state_on:
            # J's state term: K row block p changes only row `channel` of KV head p's state.
            eps_new = self._state_row_error(channel, new)
            diff = eps_new - self._eps_c
            per_s = ((diff * (eps_new + self._eps_c)).sum(-1) * self._mu_tok).sum(1)  # [S, Hk]
            state_change = self._rank_sum(per_s) * self._lam_cpu / self.C  # [Hk]
            del diff
        kept = []
        for p in checked:
            heads, gains = self._heads(side, p), committed[p]
            delta = float(change[heads].sum())
            if state_change is not None:
                delta += float(state_change[p])
            if delta < -self.tau * len(gains):
                kept.extend(heads)
                self.L_dep += delta
                if eps_new is not None:
                    self._eps_c[:, :, p] = eps_new[:, :, p]
                continue
            cache[:, :, p, channel] = old[:, :, p]
            tables.codes[p, j0:j1] = entry[p]
            u[p] = 0.0
            self.L_model -= sum(gains)
            st["accepted"] -= len(gains)
            st["model_gain"] -= sum(gains)
            st["block_rollbacks"] += 1
            st["rolled_back_moves"] += len(gains)
            sd.W_int[rows[p], j0:j1] = torch.from_numpy(entry[p].copy()).to(sd.W_int)
        if kept:
            h_idx = torch.tensor(kept, device=self.dev)
            kept_out = after.index_select(2, h_idx)
            self._dep.index_copy_(2, h_idx, kept_out)
            self.r.index_copy_(2, h_idx, self.target.index_select(2, h_idx) - kept_out)

    def _record(self, side, p, row, col, channel, code, step, gain, accepted, decided, dL) -> None:
        self.records.append(dict(side=side, head=p, row=row, col=col, channel=channel, code=int(code),
                                 step=step, gain=gain, accepted=bool(accepted), decided_by=decided,
                                 candidates={self.ks[i]: float(dL[i]) for i in range(len(self.ks)) if np.isfinite(dL[i])}))

    def _audit_row(self, side, p, col, model, deployed, eps, kind) -> None:
        self.audit_rows.append(dict(side=side, head=p, col=col, kind=kind, model=model, deployed=deployed,
                                    eps=eps, error=abs(model - deployed)))

    # -- driver --------------------------------------------------------------------------

    @torch.no_grad()
    def run(self) -> dict:
        started = time.perf_counter()
        self._lap(None)
        self._resync()
        readout = readout_start = self._mean_sq(self.r)
        self.L_start = readout_start
        if self.state_on:
            self._serr = self._state_sums(self.k)
            state_start = self._serr.clone()
            self.L_start += self._state_loss(self._serr)
        self.L_model = self.L_start
        sides = []
        self._lap("setup")
        for side in self.order:
            self._energy = (self._mean_sq(self.target) + self._mean_sq(self.out))
            # The full forward of the side-start state, kept current by the block checks (aliases self.out).
            self._dep = self.out if self.verify == "block" else None
            before = self.L_dep = self.L_model
            (self._run_q if side == "q" else self._run_k)()
            self._lap(None)
            self._resync()
            deployed = readout = self._mean_sq(self.r)
            if self.state_on:
                if side == "k":  # Q never changes the state
                    self._serr = self._state_sums(self.k)
                deployed += self._state_loss(self._serr)
            self._lap("resync")
            sides.append(dict(side=side, model_before=before, model_after=self.L_model, deployed_after=deployed,
                              drift=self.L_model - deployed))
            if self.state_on:
                sides[-1].update(readout_after=readout, state_after=self._state_loss(self._serr))
            if self.verify == "block":
                # Sum of the kept blocks' deployed changes vs a fresh full-layer forward of the final weights.
                sides[-1].update(block_tracked=self.L_dep, block_tracked_gap=self.L_dep - deployed)
            self._dep = None
            # The next side starts from the deployed loss of the committed weights.
            self.L_model = deployed
        errors = [row["error"] / row["eps"] for row in self.audit_rows if row["eps"] > 0]
        result = dict(
            objective=self.objective, order=self.order, tau=self.tau, verify=self.verify,
            bound_factor=self.bound_factor, radius=self.radius, block=self.block, chunk=self.chunk,
            gram=self.gram, dtype=str(self.dtype).replace("torch.", ""), loss_before=self.L_start,
            loss_after=self.L_model, sides=sides, stats=self.stats, timers=dict(self.timers),
            seconds=time.perf_counter() - started, C=self.C,
            diagnostic_seconds=sum(v for k, v in self.timers.items() if is_diagnostic_timer(k)),
            audit=dict(rows=len(self.audit_rows),
                       max_error=max((row["error"] for row in self.audit_rows), default=0.0),
                       max_error_over_eps=max(errors, default=0.0),
                       exceed=sum(1 for row in self.audit_rows if row["error"] > row["eps"])),
        )
        if self.state_on:
            # J = readout_loss + state_loss (both / C); state_mse is the unweighted per-entry state MSE (Eq. 2 / dk dv).
            result.update(state_lambda=self.lam_state, readout_loss_before=readout_start, readout_loss_after=readout,
                          state_loss_before=self._state_loss(state_start), state_loss_after=self._state_loss(self._serr),
                          state_mse_before=self._state_mse(state_start), state_mse_after=self._state_mse(self._serr))
        if self.compare is not None:
            result["comparison"] = dict(
                reference="ReQuant projection objective e^T H e + 2 beta e^T W* dXXT, strict descent, scored "
                          "from the readout solver's state at every visit",
                beta=self.compare.beta, **{side: dict(v, differ_fraction=v["differ"] / max(1, v["visits"]))
                                            for side, v in self.comparison.items()})
        if self.trace_on:
            result["trace"] = self.records
        result["audit_rows"] = self.audit_rows
        return result


#: Timers of diagnostics (audits, the matched-trace comparison); not part of the refinement work.
def is_diagnostic_timer(name: str) -> bool:
    return name == "compare" or name.endswith("_audit")


def gla_readout_refine(q_side: QKSide, k_side: QKSide, data: GLAReadoutData, **kwargs) -> dict:
    """Run :class:`GLAReadoutRefiner` (one sweep); codes of ``q_side`` / ``k_side`` are updated in place."""
    return GLAReadoutRefiner(q_side, k_side, data, **kwargs).run()


# -- ReQuant's per-projection objective in the same coordinate order ---------------------


def stored_weights(side: QKSide, codes: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Stored weights of integer ``codes`` (same shape as ``side.W_int``) in ``dtype``, rounded to the storage dtype."""
    w = (codes.to(dtype) - side.zero.to(dtype)) * side.scale.to(dtype)
    return w if side.storage_dtype is None else w.to(side.storage_dtype).to(dtype)


@torch.no_grad()
def requant_sweep(side: QKSide, W_fp: torch.Tensor, H: torch.Tensor, dXXT: Optional[torch.Tensor] = None, *,
                  beta: float = 0.0, min_int: int, max_int: int, radius: int = 2, tau: float = 0.0,
                  dtype: torch.dtype = torch.float32) -> dict:
    """One sweep of ReQuant's per-projection objective in the readout solver's coordinate order.

    Per row ``E(w) = e^T H e + 2 beta e^T (W* dXXT)`` with ``e = w* - w`` (``w``
    the stored weights; :class:`ReconstructionReference`). Rows do not
    interact, so columns are visited in ascending order for all rows at once
    (the order :class:`GLAReadoutRefiner` visits a row). Each visit scores the
    legal steps ``-R..-1, 1..R`` by ``dE = a^2 H_jj - 2 a G_j`` with the
    displacement ``a`` between the two stored weights (stored weights computed
    in ``dtype`` as the readout solver does, the objective in float64 on the
    CPU), picks the first minimum and commits it when ``dE < -tau``;
    ``G <- G - a H[j]``. ``side.W_int`` is updated in place.

    Returns the number of changed codes, the mean per-row objective ``E``
    before / after and the seconds spent.
    """
    started = time.perf_counter()
    ks = [k for k in range(-int(radius), int(radius) + 1) if k != 0]
    codes0 = side.W_int.detach()
    cand = codes0.unsqueeze(-1) + torch.tensor(ks, device=codes0.device, dtype=codes0.dtype)  # [R, D, K]
    cur = _to_cpu64(stored_weights(side, codes0, dtype))
    disp = (_to_cpu64(_stored_cand(side, cand, dtype)) - cur.unsqueeze(-1)).numpy()
    legal = ((cand >= int(min_int)) & (cand <= int(max_int))).cpu().numpy()
    Hn = _to_cpu64(H).numpy()
    W = _to_cpu64(W_fp).numpy()
    e = W - cur.numpy()
    G = e @ Hn
    lin = None
    if dXXT is not None and beta:
        lin = float(beta) * (W @ _to_cpu64(dXXT).numpy())
        G += lin

    def objective() -> float:
        value = float(np.einsum("rd,de,re->", e, Hn, e))
        if lin is not None:
            value += 2.0 * float((e * lin).sum())
        return value / e.shape[0]

    loss_before = objective()
    diag = np.diagonal(Hn).copy()
    codes = codes0.cpu().numpy().astype(np.int64)
    start = codes.copy()
    ks_arr, rows = np.asarray(ks), np.arange(codes.shape[0])
    for j in range(codes.shape[1]):
        if not diag[j] > 0:
            continue  # zero curvature keeps the code (as the readout solver)
        a = disp[:, j, :]
        dE = np.where(legal[:, j, :], a * a * diag[j] - 2.0 * a * G[:, j:j + 1], np.inf)
        best = dE.argmin(1)  # first minimum: candidate order -R..-1, 1..R
        acc = dE[rows, best] < -float(tau)
        if acc.any():
            step = a[acc, best[acc]]
            codes[acc, j] += ks_arr[best[acc]]
            e[acc, j] -= step
            G[acc] -= step[:, None] * Hn[j][None, :]
    side.W_int.copy_(torch.from_numpy(codes).to(side.W_int))
    loss_after = objective()
    return dict(code_changes=int((codes != start).sum()), objective_before=loss_before, objective_after=loss_after,
                seconds=time.perf_counter() - started)


def _stored_cand(side: QKSide, cand: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Stored weights of candidate codes ``[R, D, K]`` (per-row / per-column grids broadcast over ``K``)."""
    w = (cand.to(dtype) - side.zero.to(dtype).unsqueeze(-1)) * side.scale.to(dtype).unsqueeze(-1)
    return w if side.storage_dtype is None else w.to(side.storage_dtype).to(dtype)
