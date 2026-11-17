"""Exact Q/K integer-code refinement of Gated Linear Attention against the teacher readout MSE.

One GLA head computes ``q_t = W_Q x_t + b_Q``, ``k_t = W_K x_t + b_K``,
``S_t = diag(alpha_t) S_(t-1) + k_t v_t^T`` (``S_0 = 0`` per sequence) and the
pre-normalization readout ``o_t = rho S_t^T q_t``. With the layer inputs,
values and gates frozen, the readout is affine in any single Q or K weight,
so a finite integer move changes the mean squared readout error

    L = (1/C) sum_(window, head, t) mu_t ||o*_t - o_t||^2,   C = sum mu_t d_v

(``mu_t`` per token, or ``mu_(t,h)`` per token and query head) by the exact
quadratic ``dL(m) = a^2 H_jj - 2 a G_j`` (Eq. 4), where ``a`` is the weight
displacement.

Solver: ReQuant's ``parallel_greedy`` strategy
(:func:`~auto_quant.kernels.requant.requant_from_config`) on this objective.
The sides run in the configured order (``"qk"``: all of Q with the current K,
then all of K with the updated Q; ``"kq"``; ``"kvq"`` adds a V stage between
K and Q, see below; ``"q"`` / ``"k"`` / ``"v"`` run one side only, the other
sides' current codes being fixed). The
output channels of one head share its readout, so a side solves its channels
``c`` one after another; the rows of one channel (query heads on the Q side,
KV heads on the K side) write different heads and do not interact. With the
opposite side and the other channels fixed, the objective is exactly quadratic
in a row's displacements over all ``D`` input columns, with

* Q side, current K: ``y_t = rho z_(t,c)`` with the state row
  ``z_(t,c) = alpha_(t,c) z_(t-1,c) + k_(t,c) v_t``; Eq. 8 gives
  ``G = (1/C) sum mu (y.r) xi`` and ``H = (1/C) sum mu |y|^2 xi xi^T``.
* K side, current Q: ``U_t = alpha U_(t-1) + v_t xi_t^T`` and
  ``P_t = U_t^T U_t`` by the rank-one recurrence of Eq. 9; Eq. 10 gives
  ``G = (1/C) sum mu lambda U^T r`` and ``H = (1/C) sum mu lambda^2 P`` with
  ``lambda = rho q_(t,c)`` (summed over the query heads sharing the K row).
  ``gram="recurrent"`` runs Eqs. 9-10 token by token; ``gram="chunked"``
  (default) accumulates the same sums chunk by chunk with matrix products
  (identical in exact arithmetic, see :func:`k_block_statistics`). Both are
  summed over groups of windows of at most ``STAT_MAX_ELEMENTS`` temporaries.

Every greedy step scores each active row's legal moves (steps ``-R..-1,
1..R``, codes on the grid) in every column by Eq. 4 with the displacement
between the two *stored* weights (Section 7), takes the row's best move (first
minimum over columns, then over the candidate order; ``H_jj = 0`` columns never
move) and applies the accepted moves of all rows together. A move is accepted
only when ``dL < -tau`` (``tau`` in mean-MSE units; equality keeps the code).
A row whose best move is rejected is retired: its statistics no longer change,
so it would be rejected again. An accepted move updates ``G <- G - a H[:, j]``
(Eq. 7), so the next step scores against the committed state. A channel stops
when no row moves or after ``num_sweeps * D`` steps (each row moves at most
once per step, as often as ``num_sweeps`` cyclic sweeps at most could move
it). At channel end the residual is refreshed once: ``r -= delta y`` (Q) or by
the ``eta`` replay ``eta_t = alpha eta_(t-1) + delta_t v_t``, ``r -= lambda
eta`` (K). ReQuant picks a column's step as ``clamp(round(num / den))``; with
stored-weight displacements the best of the ``2R`` candidates is taken
instead, which is the same step on an exact grid (ties aside).

K -> V -> Q sweep (``order="kvq"``, opt-in; needs ``v_side``, the codes of
``v_proj``). The K stage is the K side above with the current Q and V. The V
stage then refines ``v_proj``'s codes with the committed keys and the current
Q, and the Q stage runs the Q side above on the state written by the committed
K and V (``_resync`` re-projects both). The readout is linear in V: a weight
``W_V[p, j]`` of KV head ``g`` (row ``g * d_v + p``) moves only readout
coordinate ``p`` of the query heads reading ``g``, along

    u_(0,j) = 0,   u_(t,j) = D_(t,g) u_(t-1,j) + x_(t,j) k_(t,g),
    d_(t,h,j) = rho (q_(t,h)^T u_(t,j)) e_p

(``D`` the diagonal forget gate, the recurrence restarting with every window;
``x_(t,j)`` is zero for a token that writes nothing, ``write_mask``). The
scalar ``phi_(t,h,j) = rho q_(t,h)^T u_(t,j)`` is the GLA readout of the values
``x_(t,j)`` with the current Q, K and gates, so the directions are streamed by
:func:`gla_chunk_readout`, a group of windows and a block of input columns at
a time, and never stored. Per block of ``v_block`` input columns (in order),

    G_(g d_v + p, j) = (1/C) sum_(t, h in g) mu phi_(t,h,j) r_(t,h,p),
    H^g_(j l)       = (1/C) sum_(t, h in g) mu phi_(t,h,j) phi_(t,h,l),

one curvature per KV head shared by its ``d_v`` value rows. Value rows write
different readout coordinates and never interact, so all ``Hk d_v`` rows of a
block descend together with the same parallel greedy rule, step candidates,
stored-weight displacements, tie rule and threshold as the Q / K channels
(``G <- G - a H[:, j]`` after every accepted move, at most ``num_sweeps * b``
steps for ``b`` columns). The next block scores against the committed
residual: ``verify="block"`` checks each moved row on its own readout
coordinate with one deployed forward (rolling back a row whose deployed loss
does not fall by more than ``tau`` per move) and takes that forward as the
residual; ``verify="none"`` subtracts the readout of the value change ``X_b
u^T``, which is exact because the readout is linear in V. The V stage scores
the pre-norm readout MSE (Eq. 1) and supports neither the state surrogate nor
``verify="code"``.

Numerical verification (Section 7, ``verify``). The deployed forward
computation is :func:`gla_chunk_readout` on the stored weights in the working
``dtype``, the same function the GLA model runs.

* ``"block"`` (default) certifies descent per channel: after a channel's
  greedy solve, one deployed forward of all the layer's heads scores every row
  with moves on its own heads, and keeps a row's moves only if its deployed
  loss falls by more than ``tau`` per accepted move (else that row's channel
  is rolled back). The same forward then becomes the kept heads' readout and
  residual (the "stream a new student forward pass" refresh of Section 4), so
  the residual never drifts from the deployed one.
* ``"code"`` certifies every greedy step: a row's step whose choice or
  acceptance the intervals ``dL +- eps`` over all its legal moves do not
  settle is re-scored by the deployed forward at the current committed state
  (every plausible move). ``eps = bound_factor * u * (a^2 H_jj + 2|a|
  sqrt(H_jj Lambda) + 2 sqrt(Lambda L) h/H)`` (``u`` the working unit
  roundoff, ``Lambda`` the mean energy of teacher and student readouts, ``L``
  the current loss, ``h`` the heads the row feeds) is a first-order estimate,
  not a worst-case bound: the first two terms cover the rounding of Eq. 4's
  statistics, the last the deployed forward's own rounding. In float64 both
  are tiny and few steps need a forward. In float32 on real layers the last
  term exceeds most single-code gains (the deployed loss changes by rounding
  noise alone when any code moves), so nearly every step is re-scored, each
  over many moves; use ``"block"`` there.
* ``"none"`` trusts Eq. 4.

Recurrent-state surrogate (``state_lambda``, objective ``gla_state_surrogate``).
Given the teacher's own state streams (``GLAReadoutData.teacher_k`` /
``teacher_v`` / ``teacher_glog``), the solver minimizes Eq. 7's

    J = (1/C) sum_(window, t) mu_t [ sum_h ||o*_(t,h) - o_(t,h)||^2
                                     + sum_p lambda_S,p ||S*_(t,p) - S_(t,p)||_F^2 ]

(``p`` the KV heads: each state loss is counted once and every query head's
readout loss is summed; ``lambda_S`` one weight or one per KV head; the same
``C`` as the readout loss, so ``lambda_S = 0`` is the readout objective). The
state does not depend on Q, so a Q move is scored by the readout term alone
(Eq. 9, current K, as above). A K move of channel ``c`` (current Q) adds the
error of the state row it writes, ``eps_t = z*_(t,c) - z_(t,c)`` (teacher and
student rows streamed from their own gates, keys and values by
:func:`state_rows`), to the statistics above: ``rr += mu lambda_S eps`` and
``w += mu lambda_S``, i.e. Eq. 11's ``G^K = <U^T (lambda_S eps + rho q_c r)>``
and ``H^K = <(lambda_S + rho^2 q_c^2) U^T U>``, still exactly quadratic in the
row's displacements. Moves update ``G <- G - a H[:, j]`` as before; at channel
end ``eps -= eta`` with the readout's ``eta`` replay (``E_t <- E_t - a e_c
b_t^T``), or, with ``verify="block"``, each KV head's deployed state change
``(lambda_S,p / C) sum mu (||eps_new||^2 - ||eps_old||^2)`` (state rows of the
stored-weight projection) is added to its heads' readout change before the
keep / roll-back decision. ``verify="code"`` re-scores the readout only and is
rejected with the state term; its loss weights must be per token.

Post-norm readout metric (``readout_metric="postnorm"``; default ``"prenorm"``,
Eq. 1). The layer feeds each head's readout through the per-head RMSNorm
``n(o) = w * o / sigma(o)``, ``sigma(o)^2 = |o|^2 / d_v + eps``, before the
output gate and ``o_proj``. To first order at the teacher readout,
``n(o) - n(o*) = sigma*^-1 diag(w) P* (o - o*)`` with ``P* = I - beta* o* o*^T``
and ``beta* = 1 / (|o*|^2 + d_v eps)``: the norm divides an error by the
readout's RMS and deletes its component along ``o*``, which only rescales the
head. The pre-norm MSE weights each (token, head) by ``|o*|^2`` and counts that
radial part. On GLA layer 0, where readout norms span three orders of
magnitude, it is dominated by a few high-norm tokens and their rescaling. The
post-norm metric scores the readout error with the fixed per-(token, head)
matrix ``M* = mu* P* diag(w^2) P*``, ``mu* = d_v beta*``:

    L = (1/C) sum_(window, t, h) mu_t r_(t,h)^T M*_(t,h) r_(t,h),   r = o* - o,

the mean squared post-norm error per readout entry, to first order. ``M*``
depends on the teacher only, so a finite move is still scored exactly
(``dL = a^2 H_jj - 2 a G_j``) and verified on the same objective. Q side: per
query head, ``G = (1/C) sum mu (y^T M* r) xi`` and ``H = (1/C) sum mu (y^T M* y)
xi xi^T``. K side: ``rr = mu sum_h lambda_h M*_h r_h``, and the curvature
``sum U^T (sum_h mu lambda_h^2 M*_h) U`` is the ``w^2``-weighted Gram of the
pre-norm statistics minus a rank-two radial part per token and head,
``mu lambda^2 mu* beta* (F_o F_a^T + F_a F_o^T)`` with ``F_o = U^T o*`` and
``F_a = U^T (w^2 o* - (beta*/2) (o*^T w^2 o*) o*)``. ``verify="code"`` (whose
rounding estimate assumes Eq. 1) is rejected with this metric. Note: in a
float32 run, columns whose readout change is nearly radial lose digits in the
subtraction; block verification judges every row on the deployed metric.

With the post-norm metric the state term is normalized the same way:

    (1/C) sum_(window, t) mu_t sum_p lambda_p nu_(t,p) ||(S*_(t,p) - S_(t,p)) diag(w)||_F^2,
    nu_(t,p) = d_v / (||S*_(t,p)||_F^2 + d_v eps / u_p),   u_p = rho^2 <||q*||^2> / d_k.

Read the states with a random probe query ``xi`` (mean 0, covariance
``<||q*||^2> / d_k I``, the teacher's mean query energy). The probe readout's
post-norm error is about ``d_v ||E diag(w)||_F^2 / ||S*||_F^2`` (ratio of the
expectations; the probe's own radial projection is dropped). ``lambda`` is
then dimensionless: at ``lambda_p = 1`` one probe readout per KV head counts
as much as one query head's readout. The pre-norm state term weighted states
by ``||S*_t||^2``, which grows along each window. ``u_p`` (and ``eps``) only set
the floor of a near-empty state. ``GLAReadoutData.teacher_q_energy`` supplies
``<||q*||^2>``.

Data parallel: ``reduce`` sums the token statistics (``C``, ``L``, ``G``,
``H``, deployed loss changes) over ranks, so every rank takes the same
decisions. The metric, ``nu`` and the radial vectors are per token; the
caller reduces ``teacher_q_energy``.

Execution: a channel's ``G`` and ``H`` stay on the device in float64
(converted, summed over ranks and divided by ``C`` there) and the greedy
solve runs there too (:mod:`auto_quant.kernels.gla_greedy`). There is no
round trip through host memory and no NumPy loop. With ``backend="auto"``
(default) a CUDA run uses one Triton launch per channel (one program per row);
elsewhere, or as the fallback, a PyTorch loop steps all rows together with
one host synchronization per block of steps. Both reproduce the float64
arithmetic, tie-breaking and counters of the previous NumPy loop bit for bit.
Every rank solves the same reduced problem itself (deterministic, so no
broadcast is needed). Traces and ``verify="code"`` decide each step on the
host and always use the PyTorch step functions.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from auto_quant.kernels.gla_greedy import (
    apply_moves,
    best_moves,
    greedy_solve,
    ksteps_tensor,
    move_tables,
    resolve_backend,
    step_scores,
)
from auto_quant.kernels.qk_refine import QKSide

FP64 = torch.float64
GLA_ORDERS = ("qk", "kq")
#: Orders that also refine ``v_proj`` (``v_side``): the K -> V -> Q sweep. Saved-checkpoint refinement only.
GLA_V_ORDERS = ("kvq",)
#: Orders the solver accepts: the sweeps (``GLA_ORDERS``, ``GLA_V_ORDERS``) or one side only.
GLA_SOLVE_ORDERS = (*GLA_ORDERS, *GLA_V_ORDERS, "q", "k", "v")
#: Input columns per V-stage block (one quadratic and one ``verify="block"`` check per block).
DEFAULT_V_BLOCK = 128
GLA_VERIFY = ("block", "code", "none")
GLA_GRAM = ("chunked", "recurrent")
#: How the readout term measures an error: Eq. 1 (``prenorm``) or the first-order per-head RMSNorm metric.
GLA_READOUT_METRICS = ("prenorm", "postnorm")
DEFAULT_GLA_READOUT_METRIC = "prenorm"
#: The solver's update strategy (ReQuant's ``parallel_greedy``; the only one).
GLA_STRATEGY = "parallel_greedy"
DEFAULT_GLA_ORDER = "qk"
DEFAULT_GLA_VERIFY = "block"
DEFAULT_BOUND_FACTOR = 16.0
#: Greedy steps per channel are capped at ``num_sweeps * D`` (ReQuant's ``num_sweeps`` default).
DEFAULT_GLA_NUM_SWEEPS = 4
#: Chunk length of the decayed scans and the chunked K statistics.
DEFAULT_STAT_CHUNK = 128
#: Log-gates below this are treated as a zero gate (``exp`` underflows in float32).
GLOG_FLOOR = -120.0
#: Elements of the pairwise intra-chunk decay tensor materialized at once.
READOUT_MAX_ELEMENTS = 1 << 25
#: Approximate elements of the K-statistics temporaries per group of windows (all ``D`` columns at once).
STAT_MAX_ELEMENTS = 1 << 26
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
                     max_elements: int = STATE_MAX_ELEMENTS,
                     value_weight: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Recurrent-state error of a student against a teacher, per key channel and KV head (Eq. 2).

    ``teacher`` / ``student``: ``(k, v, glog)`` streams, each from its own
    inputs, ``k`` / ``glog`` ``[S, T, Hk, dk]``, ``v`` ``[S, T, Hk, dv]``;
    ``mu`` ``[S, T]`` token weights or ``[S, T, Hk]`` weights per token and KV
    head (``None``: ones); ``value_weight`` ``[dv]`` weights each value
    channel's squared entries (``None``: ones). Returns ``(err, ref)``,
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
    if mu is not None and mu.dim() == 3 and tuple(mu.shape) != (S, T, Hk):
        raise ValueError(f"state weights shaped {tuple(mu.shape)}; expected [S, T] or [S, T, {Hk}]")
    w = None if mu is None else (mu.reshape(S, T, 1, 1) if mu.dim() == 2 else mu.reshape(S, T, Hk, 1))
    err = torch.zeros(dk, Hk, dtype=FP64)
    ref = torch.zeros(dk, Hk, dtype=FP64)
    for c0 in range(0, dk, group):
        cs = slice(c0, min(dk, c0 + group))
        zt = state_rows(kt[..., cs], vt, gt[..., cs], chunk)  # [S, T, Hk, n, dv]
        zs = state_rows(ks[..., cs], vs, gs[..., cs], chunk)
        if value_weight is None:
            e, r = (zt - zs).pow(2).sum(-1), zt.pow(2).sum(-1)  # [S, T, Hk, n]
        else:
            e, r = ((zt - zs).pow(2) * value_weight).sum(-1), (zt.pow(2) * value_weight).sum(-1)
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

    ``norm_eps`` and ``norm_weight`` ``[dv]``: the per-head output RMSNorm's
    ``eps`` and affine weight (``None``: no affine weight). The post-norm
    readout metric needs them, and any run that has them reports the
    calibration post-norm error. ``teacher_q_energy`` ``[H]``: ``<||q*_t||^2>``
    per query head over every rank's tokens. It sets the probe energy of the
    post-norm state term.

    ``write_mask`` ``[S, T]``: 1 where a token writes the state, 0 where the
    model writes nothing (``None``: every token writes). Used only with a
    ``v_side``: the refiner then computes the values from ``v_proj``'s codes as
    ``write_mask * W_V x`` instead of taking ``v``.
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
    norm_eps: Optional[float] = None
    norm_weight: Optional[torch.Tensor] = None
    teacher_q_energy: Optional[torch.Tensor] = None
    write_mask: Optional[torch.Tensor] = None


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


def k_block_statistics_recurrent(glog, v, xi, w, rr, w2=None, radial=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Eqs. 9-10 token by token for one channel and the input columns ``xi`` (summed over windows).

    ``glog`` ``[S, T, G]`` (this channel's log gate per KV head), ``v``
    ``[S, T, G, dv]``, ``xi`` ``[S, T, b]``, ``w`` ``[S, T, G]`` (``mu sum_h
    lambda_h^2``), ``rr`` ``[S, T, G, dv]`` (``mu sum_h lambda_h r_h``).
    Returns ``(G, H)`` without the ``1/C`` factor: ``[G, b]``, ``[G, b, b]``.

    Post-norm metric (module docstring): ``w2`` ``[dv]`` turns ``U^T U`` into
    ``U^T diag(w2) U``. ``radial = (A_o, A_a, s)`` (``[S, T, G, h, dv]`` twice,
    ``[S, T, G, h]``) subtracts ``sum s (F_o F_a^T + F_a F_o^T)`` with
    ``F = U_t^T A_t``, per token and query head ``h`` of the group.
    """
    S, T, Gk, dv = v.shape
    b = xi.shape[-1]
    alpha = glog.clamp_min(GLOG_FLOOR).exp()
    vw = v if w2 is None else v * w2
    U = torch.zeros(S, Gk, dv, b, dtype=v.dtype, device=v.device)
    P = torch.zeros(S, Gk, b, b, dtype=v.dtype, device=v.device)
    Gs = torch.zeros(Gk, b, dtype=v.dtype, device=v.device)
    Hs = torch.zeros(Gk, b, b, dtype=v.dtype, device=v.device)
    for t in range(T):
        a = alpha[:, t]
        vt = v[:, t]
        x = xi[:, t]
        ell = torch.einsum("sgdb,sgd->sgb", U, vw[:, t])  # U_(t-1)^T diag(w2) v_t, before U is overwritten
        U = a[..., None, None] * U + vt.unsqueeze(-1) * x[:, None, None, :]
        cross = torch.einsum("sgb,sc->sgbc", ell, x)
        vsq = vt.pow(2).sum(-1) if w2 is None else (vt * vw[:, t]).sum(-1)
        P = (a * a)[..., None, None] * P + a[..., None, None] * (cross + cross.transpose(-1, -2)) \
            + vsq[..., None, None] * (x[:, :, None] * x[:, None, :])[:, None]
        Gs += torch.einsum("sgdb,sgd->gb", U, rr[:, t])
        Hs += torch.einsum("sg,sgbc->gbc", w[:, t], P)
        if radial is not None:
            A_o, A_a, s = radial
            F_o = torch.einsum("sgdb,sghd->sghb", U, A_o[:, t])
            F_a = torch.einsum("sgdb,sghd->sghb", U, A_a[:, t])
            X = torch.einsum("sgh,sghb,sghc->gbc", s[:, t], F_o, F_a)
            Hs -= X + X.transpose(-1, -2)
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

    Post-norm metric: a value-channel weight ``w2`` replaces every value inner
    product of the curvature by ``<., diag(w2) .>`` (``U_in^T D U_in``,
    ``M = U_in^T D V^T`` and ``V D V^T`` from :func:`k_value_gram`; ``G`` is
    unchanged). The radial part needs ``F_t = U_t^T A_t`` for per-token vectors
    ``A_t``, which is ``E_t U_in^T A_t + Xi^T (W_t. o (V A_t))`` per chunk
    (:meth:`_radial`).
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

    def block(self, xi: torch.Tensor, rr: torch.Tensor, w2: Optional[torch.Tensor] = None,
              radial=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(G, H)`` of columns ``xi`` (``[S, T, b]``) without ``1/C``: ``[G, b]``, ``[G, b, b]``.

        ``w2`` / ``radial``: the post-norm metric (as in :func:`k_block_statistics_recurrent`; ``VV`` must then
        be the ``w2``-weighted Gram).
        """
        Xc = self._chunks(xi)  # [S, n, L, b]
        R = self._chunks(rr.permute(0, 2, 1, 3))  # [S, G, n, L, dv]
        delta = torch.einsum("sgnld,sgnl,snlb->sgndb", self.Vc, self.Wlast, Xc)
        U = torch.empty_like(delta)
        U[:, :, 0] = 0
        for i in range(1, self.n):
            U[:, :, i] = self.Elast[:, :, i - 1, None, None] * U[:, :, i - 1] + delta[:, :, i - 1]
        del delta
        Uw = U if w2 is None else U * w2.unsqueeze(-1)  # diag(w2) U_in: the curvature's value inner product
        H = torch.einsum("sgn,sgndb,sgndc->gbc", self.coef, Uw, U)
        M = torch.einsum("sgndb,sgnld->sgnbl", Uw, self.Vc)
        del Uw
        H2 = torch.einsum("sgnbl,sgnl,snlc->gbc", M, self.beta, Xc)
        H = H + H2 + H2.transpose(-1, -2)
        H = H + torch.einsum("snlb,sgnlc->gbc", Xc, self.K @ Xc.unsqueeze(1))
        G = torch.einsum("sgndb,sgnd->gb", U, (self.E.unsqueeze(-1) * R).sum(-2))
        gamma = (self.W * (R @ self.Vc.transpose(-1, -2))).sum(-2)  # [S, G, n, L(u)]
        G = G + torch.einsum("sgnl,snlb->gb", gamma, Xc)
        if radial is not None:
            H = H - self._radial(U, Xc, *radial)
        return G, H

    def _radial(self, U, Xc, A_o, A_a, s) -> torch.Tensor:
        """``sum_t s_t (F_o F_a^T + F_a F_o^T)`` with ``F = U_t^T A_t`` (``A`` ``[S, T, G, h, dv]``, ``s``
        ``[S, T, G, h]``): ``[G, b, b]``."""
        F_ = []
        for A in (A_o, A_a):
            Ac = self._chunks(A.permute(0, 2, 3, 1, 4))  # [S, G, h, n, L, dv]
            # E_t U_in^T A_t (incoming state) + sum_(u<=t) W_tu <v_u, A_t> xi_u (this chunk's writes)
            Fc = torch.einsum("sghnld,sgndb->sghnlb", Ac, U) * self.E[:, :, None, :, :, None]
            AV = torch.einsum("sghnld,sgnud->sghnlu", Ac, self.Vc) * self.W.unsqueeze(2)
            F_.append(Fc + torch.einsum("sghnlu,snub->sghnlb", AV, Xc))
            del Ac, Fc, AV
        sc = self._chunks(s.permute(0, 2, 3, 1).unsqueeze(-1)).squeeze(-1)  # [S, G, h, n, L]
        X = torch.einsum("sghnl,sghnlb,sghnlc->gbc", sc, F_[0], F_[1])
        return X + X.transpose(-1, -2)


def k_block_statistics(glog, v, xi, w, rr, *, chunk: int = 64, VV=None, w2=None,
                       radial=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chunked form of :func:`k_block_statistics_recurrent` (same arguments, same sums)."""
    L = max(1, min(int(chunk), v.shape[1]))
    if VV is None:
        VV = k_value_gram(v, L, w2)
    return KChannelChunks(glog, v, VV, w, L).block(xi, rr, w2, radial)


def k_value_gram(v: torch.Tensor, L: int, w2: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Per-chunk value Gram ``V V^T`` (``V diag(w2) V^T`` with ``w2``), ``[S, G, n, L, L]`` (``v``: ``[S, T, G, dv]``)."""
    S, T, Gk, dv = v.shape
    n = -(-T // L)
    vc = v.permute(0, 2, 1, 3)
    if n * L - T:
        vc = F.pad(vc, (0, 0, 0, n * L - T))
    vc = vc.reshape(S, Gk, n, L, dv)
    return vc @ (vc if w2 is None else vc * w2).transpose(-1, -2)


# -- Solver -----------------------------------------------------------------------------


@dataclass
class _RowTables:
    """One channel's rows on the solver device.

    * ``r_idx``: the row indices.
    * ``lv`` (int32 ``[P, D]``): the current levels ``code - min_int``.
    * ``grid`` (float64 ``[P, D, levels]``): the stored weight of every grid level.
    * ``cols``: the input columns the tables cover (all of them on the Q / K sides; one block on the V side).
    """

    r_idx: torch.Tensor
    lv: torch.Tensor
    grid: torch.Tensor
    cols: slice = slice(None)


def _check_option(name: str, value: str, allowed: Sequence[str]) -> str:
    value = str(getattr(value, "value", value)).strip().lower()
    if value not in allowed:
        raise ValueError(f"{name} must be one of {tuple(allowed)}; got {value!r}")
    return value


class GLAReadoutRefiner:
    """Parallel greedy Q/K code refinement of one GLA layer (see the module docstring)."""

    def __init__(
        self,
        q_side: QKSide,
        k_side: QKSide,
        data: GLAReadoutData,
        *,
        min_int: int,
        max_int: int,
        radius: int = 2,
        num_sweeps: int = DEFAULT_GLA_NUM_SWEEPS,
        order: str = DEFAULT_GLA_ORDER,
        tau: float = 0.0,
        verify: str = DEFAULT_GLA_VERIFY,
        bound_factor: float = DEFAULT_BOUND_FACTOR,
        chunk: int = DEFAULT_STAT_CHUNK,
        gram: str = "chunked",
        dtype: torch.dtype = torch.float32,
        reduce: Reducer = None,
        trace: bool = False,
        mem_probe: Optional[Callable[[], None]] = None,
        state_lambda: Optional[Union[float, Sequence[float]]] = None,
        backend: str = "auto",
        readout_metric: str = DEFAULT_GLA_READOUT_METRIC,
        v_side: Optional[QKSide] = None,
        v_block: int = DEFAULT_V_BLOCK,
    ):
        self.order = _check_option("order", order, GLA_SOLVE_ORDERS)
        self.verify = _check_option("verify", verify, GLA_VERIFY)
        self.gram = _check_option("gram", gram, GLA_GRAM)
        self.readout_metric = _check_option("readout_metric", readout_metric, GLA_READOUT_METRICS)
        self.norm_metric = self.readout_metric == "postnorm"
        if int(radius) < 1 or int(num_sweeps) < 1 or int(chunk) < 1:
            raise ValueError(f"radius / num_sweeps / chunk must be >= 1; got {radius} / {num_sweeps} / {chunk}")
        if not (math.isfinite(float(tau)) and float(tau) >= 0):
            raise ValueError(f"tau must be a finite number >= 0 (mean-MSE units); got {tau}")
        if not float(bound_factor) >= 0:
            raise ValueError(f"bound_factor must be >= 0; got {bound_factor}")
        if int(min_int) > int(max_int):
            raise ValueError(f"empty code range [{min_int}, {max_int}]")
        self.q_side, self.k_side = q_side, k_side
        self.min_int, self.max_int = int(min_int), int(max_int)
        self.radius, self.num_sweeps, self.chunk = int(radius), int(num_sweeps), int(chunk)
        self.tau, self.bound_factor = float(tau), float(bound_factor)
        self.dtype, self.reduce = dtype, reduce
        self.trace_on, self.mem_probe = trace, mem_probe
        X = data.X
        self.dev = X.device
        # float64 statistics and the greedy solve stay on the device unless it lacks float64 (MPS: the CPU).
        self.sdev = self.dev if self.dev.type in ("cpu", "cuda") else torch.device("cpu")
        self.hooks = bool(trace) or (self.verify == "code" and float(bound_factor) > 0)
        self.backend = resolve_backend(backend, self.sdev, hooks=self.hooks)
        self.backend_strict = str(backend).strip().lower() == "triton"
        self.backend_notes: List[str] = []
        self.backends_used: set = set()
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
        for name, side in (("q", q_side), ("k", k_side)):
            if tuple(side.W_int.shape) != (side.n_heads * self.dk, D):
                raise ValueError(f"codes shaped {tuple(side.W_int.shape)}, expected [{side.n_heads * self.dk}, {D}]")
            if bool(((side.W_int < self.min_int) | (side.W_int > self.max_int)).any()):
                raise ValueError(f"{name} codes lie outside the code range [{self.min_int}, {self.max_int}]")
        self._init_values(data, v_side, v_block)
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
        self._ks_t = ksteps_tensor(self.ks, self.sdev)
        self.unit = float(torch.finfo(dtype).eps) / 2
        self.C = (float(_total(mu.sum(), reduce)) * self.dv if self.mu_per_head
                  else float(_total(mu.sum(), reduce)) * self.H * self.dv)
        if not self.C > 0:
            raise ValueError("no scored readout (sum of mu is 0)")
        self._init_norm(data)
        self._init_state(data, state_lambda)
        if self.v_on and self.state_on:
            raise ValueError("the V stage scores the readout MSE only; the state surrogate does not support it")
        self.timers: Dict[str, float] = {}
        self.records: List[dict] = []
        sides = ("q", "k", "v") if self.v_side is not None else ("q", "k")
        self.stats = {side: dict(steps=0, scored=0, accepted=0, retired=0, budget_stops=0, uncertain=0, verified=0,
                                 verify_flips=0, deployed_forwards=0, block_checks=0, block_rollbacks=0,
                                 rolled_back_moves=0, code_changes=0, model_gain=0.0) for side in sides}
        self._dep: Optional[torch.Tensor] = None  # verify="block": deployed readout of the committed state
        self._t = None

    def _init_values(self, data: GLAReadoutData, v_side: Optional[QKSide], v_block) -> None:
        """``v_proj``'s codes (``v_side``): with them the values are the projection of their stored weights
        (``write_mask * W_V x``), and orders containing ``v`` refine them (module docstring)."""
        self.v_side = v_side
        self.v_on = "v" in self.order
        self.v_block = int(v_block)
        self._wmask = None
        if v_side is None:
            if self.v_on:
                raise ValueError(f"order {self.order!r} refines v_proj and needs its codes (v_side)")
            return
        if self.v_block < 1:
            raise ValueError(f"v_block must be >= 1; got {v_block}")
        rows = self.Hk * self.dv
        if tuple(v_side.W_int.shape) != (rows, self.D):
            raise ValueError(f"v codes shaped {tuple(v_side.W_int.shape)}, expected [{rows}, {self.D}]")
        if bool(((v_side.W_int < self.min_int) | (v_side.W_int > self.max_int)).any()):
            raise ValueError(f"v codes lie outside the code range [{self.min_int}, {self.max_int}]")
        if data.write_mask is not None:
            mask = data.write_mask.to(device=self.dev, dtype=self.dtype)
            if tuple(mask.shape) != (self.S, self.T):
                raise ValueError(f"write_mask shaped {tuple(mask.shape)}; expected [{self.S}, {self.T}]")
            self._wmask = mask
        if self.v_on:
            if self.norm_metric:
                raise ValueError("the V stage scores the pre-norm readout MSE; use readout_metric='prenorm'")
            if self.verify == "code":
                raise ValueError("the V stage supports verify 'block' (deployed check per block) or 'none'")
        self.v = self._values()

    def _init_norm(self, data: GLAReadoutData) -> None:
        """Per-head output RMSNorm: its parameters (true post-norm error) and the post-norm metric (module docstring).

        The metric is stored as ``beta* = 1 / (|o*|^2 + d_v eps)`` per (window, token, head) (``mu* = d_v beta*``;
        a zero teacher readout with ``eps = 0`` gets a zero metric) and ``w^2`` per value channel.
        """
        self._norm_eps = None if data.norm_eps is None else float(data.norm_eps)
        self._norm_w = self._nw2 = self._nbeta = None
        if self._norm_eps is not None:
            if not (math.isfinite(self._norm_eps) and self._norm_eps >= 0):
                raise ValueError(f"norm_eps must be a finite number >= 0; got {data.norm_eps}")
            if data.norm_weight is not None:
                w = data.norm_weight.detach().to(device=self.dev, dtype=self.dtype).flatten()
                if w.numel() != self.dv or not bool(torch.isfinite(w).all()):
                    raise ValueError(f"norm_weight must hold {self.dv} finite values (one per value channel); got "
                                     f"shape {tuple(data.norm_weight.shape)}")
                self._norm_w = w
        if not self.norm_metric:
            return
        if self._norm_eps is None:
            raise ValueError("readout_metric='postnorm' needs the output RMSNorm's eps (GLAReadoutData.norm_eps)")
        if self.verify == "code":
            raise ValueError("verify='code' estimates the rounding of the pre-norm metric only; use verify 'block' or "
                             "'none' with readout_metric='postnorm'")
        self._nw2 = (torch.ones(self.dv, dtype=self.dtype, device=self.dev) if self._norm_w is None
                     else self._norm_w * self._norm_w)
        den = self.target.pow(2).sum(-1) + self.dv * self._norm_eps
        self._nbeta = torch.where(den > 0, 1.0 / den, torch.zeros_like(den))  # [S, T, H]

    def _init_state(self, data: GLAReadoutData, state_lambda) -> None:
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
        if self.verify == "code":
            raise ValueError("verify='code' scores the readout only; the state surrogate supports verify 'block' or "
                             "'none'")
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
        # Per-token weight of the state term ([S, T, 1] or [S, T, Hk]) and its value-channel weight.
        self._state_tok, self._state_vw = self._mu_tok, None
        if self.norm_metric:  # nu_(t,p) = d_v / (||S*_(t,p)||_F^2 + d_v eps / u_p), value channels weighted by w^2
            if data.teacher_q_energy is None:
                raise ValueError("the post-norm state term needs the teacher query energy per query head "
                                 "(GLAReadoutData.teacher_q_energy)")
            qe = torch.as_tensor(data.teacher_q_energy, dtype=FP64).detach().cpu().flatten()
            if qe.numel() != self.H or not bool(torch.isfinite(qe).all()) or bool((qe < 0).any()):
                raise ValueError(f"teacher_q_energy must hold {self.H} finite values >= 0 (one per query head); "
                                 f"got {data.teacher_q_energy}")
            unit = self.scale ** 2 * qe.view(Hk, self.groups).mean(1) / dk  # u_p = rho^2 <||q*||^2> / d_k
            floor = torch.where(unit > 0, dv * self._norm_eps / unit, torch.full_like(unit, math.inf))
            den = self._teacher_state_energy() + floor.to(device=self.dev, dtype=self.dtype)
            nu = torch.where(den > 0, dv / den, torch.zeros_like(den))  # [S, T, Hk]
            self._state_tok, self._state_vw = self._mu_tok * nu, self._nw2
            self.state_probe_unit = [float(x) for x in unit]
        self._w_state = self._state_tok * lam.to(device=self.dev, dtype=self.dtype)  # [S, T, Hk]: mu (nu) lambda_S

    def _teacher_state_energy(self) -> torch.Tensor:
        """``||S*_(t,p)||_F^2`` per window, token and KV head (``[S, T, Hk]``; teacher rows in channel groups)."""
        S, T, Hk, dv = self.S, self.T, self.Hk, self.dv
        group = max(1, STATE_MAX_ELEMENTS // max(1, S * T * Hk * dv))
        energy = torch.zeros(S, T, Hk, dtype=self.dtype, device=self.dev)
        for c0 in range(0, self.dk, group):
            cs = slice(c0, min(self.dk, c0 + group))
            energy += state_rows(self.tk[..., cs], self.tv, self.tglog[..., cs], self.chunk).pow(2).sum((-1, -2))
        return energy

    # -- recurrent-state term --------------------------------------------------------------

    def _state_row_error(self, c: int, k_c: torch.Tensor) -> torch.Tensor:
        """``eps = z*_(.,c) - z_(.,c)``, ``[S, T, Hk, dv]``: state row ``c`` of the student keys ``k_c`` vs the teacher's."""
        return self._zt - state_rows(k_c, self.v, self.glog[..., c], self.chunk)

    def _row_error_sums(self, eps: torch.Tensor) -> torch.Tensor:
        """``sum mu (nu) ||eps (w)||^2`` per KV head (``[Hk]``, float64 on the CPU, over windows and ranks)."""
        sq = eps.pow(2) if self._state_vw is None else eps.pow(2) * self._state_vw
        return self._rank_sum((sq.sum(-1) * self._state_tok).sum(1))

    def _state_sums(self, k: torch.Tensor, weighted: bool = True) -> torch.Tensor:
        """``[dk, Hk]``: ``sum mu ||S*_t[c] - S_t[c]||^2`` of the student keys ``k`` (``[S, T, Hk, dk]``), over ranks.

        ``weighted``: with the weights of ``J``'s state term (``nu`` and ``w^2`` under the post-norm metric);
        otherwise the plain sums of the state MSE.
        """
        if weighted:
            mu = self._state_tok[..., 0] if self._state_tok.shape[-1] == 1 else self._state_tok
            vw = self._state_vw
        else:
            mu, vw = self._mu_tok[..., 0], None
        err, _ = state_error_sums((self.tk, self.tv, self.tglog), (k, self.v, self.glog), mu=mu, chunk=self.chunk,
                                  value_weight=vw)
        return _total(err, self.reduce)

    def _state_loss(self, sums: torch.Tensor) -> float:
        """State term of ``J`` (``(1/C) sum_p lambda_S,p sum mu (nu) ||E_p (w)||_F^2``) from :meth:`_state_sums`."""
        return float((sums * self._lam_cpu).sum()) / self.C

    def _state_mse(self, sums: torch.Tensor) -> float:
        """Per-entry state MSE ``sum mu ||E||_F^2 / (sum mu * Hk * dk * dv)`` (Eq. 2 divided by ``dk dv``)."""
        return float(sums.sum()) / (self.C / (self.H * self.dv) * self.Hk * self.dk * self.dv)

    # -- bookkeeping ------------------------------------------------------------------

    def _lap(self, name: Optional[str]) -> None:
        """Close the current timing lap as ``name``."""
        _sync(self.dev)
        now = time.perf_counter()
        if name is not None and self._t is not None:
            self.timers[name] = self.timers.get(name, 0.0) + now - self._t
        self._t = now
        if self.mem_probe is not None:
            self.mem_probe()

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

    def _values(self) -> torch.Tensor:
        """Student values ``[S, T, Hk, dv]`` of ``v_side``'s stored weights (zero where a token writes nothing)."""
        rows = torch.arange(self.Hk * self.dv, device=self.dev)
        v = self._project(self.v_side, rows).view(self.S, self.T, self.Hk, self.dv)
        return v if self._wmask is None else v * self._wmask[..., None, None]

    def _heads(self, side: str, p: int) -> List[int]:
        """Query heads whose readout row ``p`` of ``side`` changes (a V row: one coordinate of each)."""
        if side == "q":
            return [p]
        kv = p // self.dv if side == "v" else p
        return list(range(kv * self.groups, (kv + 1) * self.groups))

    def _rank_sum(self, per: torch.Tensor) -> torch.Tensor:
        """``per`` (``[S, ...]``) summed over its windows and over ranks, in float64 on the CPU.

        The windows are summed before the reduction, so ranks holding different
        numbers of windows reduce tensors of the same shape.
        """
        return _total(_to_cpu64(per).sum(0, keepdim=True), self.reduce)[0]

    def _readout(self, q: torch.Tensor, k: torch.Tensor, kv: Sequence[int],
                 values: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Deployed readout of the query heads ``q`` (``[S, T, h, dk]``) reading the KV heads ``kv``.

        ``values`` (``[S, T, Hk, dv]``) replaces the current values ``self.v``.
        """
        idx = torch.tensor(list(kv), device=self.dev)
        v = (self.v if values is None else values).index_select(2, idx)
        g = self.glog.index_select(2, idx)
        if k.shape[2] != q.shape[2]:
            rep = q.shape[2] // k.shape[2]
            k, v, g = (t.repeat_interleave(rep, dim=2) for t in (k, v, g))
        return gla_chunk_readout(q, k, v, g, self.scale)

    def _full_readout(self, values: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self._readout(self.q, self.k.repeat_interleave(self.groups, dim=2),
                             [h // self.groups for h in range(self.H)], values)

    # -- readout metric (Eq. 1, or the post-norm metric M* of the module docstring) ------------
    # Arguments are readout-shaped ``[S, T, H, dv]`` (every query head; ``M*`` is the teacher's per head).

    def _proj(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(P* t, mu*)``: ``t`` without its component along the teacher readout, and ``mu* = d_v beta*``."""
        o, beta = self.target, self._nbeta
        return t - (beta * (o * t).sum(-1)).unsqueeze(-1) * o, beta * self.dv

    def _quad(self, t: torch.Tensor) -> torch.Tensor:
        """``t^T M t`` per (window, token, head): ``|t|^2`` or ``mu* |w P* t|^2``."""
        if not self.norm_metric:
            return t.pow(2).sum(-1)
        p, mu_n = self._proj(t)
        return mu_n * (p.pow(2) * self._nw2).sum(-1)

    def _bilinear(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """``x^T M y`` per (window, token, head)."""
        if not self.norm_metric:
            return (x * y).sum(-1)
        px, mu_n = self._proj(x)
        py, _ = self._proj(y)
        return mu_n * (px * py * self._nw2).sum(-1)

    def _metric(self, t: torch.Tensor) -> torch.Tensor:
        """``M* t = mu* P* (w^2 o P* t)`` (post-norm metric only)."""
        p, mu_n = self._proj(t)
        return mu_n.unsqueeze(-1) * self._proj(p * self._nw2)[0]

    def _postnorm_mse(self, out: torch.Tensor) -> float:
        """Exact mean squared post-norm error ``(1/C) sum mu |n(o*) - n(o)|^2`` of the readout ``out`` (over ranks).

        ``n`` is the per-head RMSNorm with its affine weight (no output gate), the error the post-norm metric
        approximates to first order; reported whenever the norm's ``eps`` is known.
        """
        eps, tiny = self._norm_eps, torch.finfo(self.dtype).tiny

        def norm(o):  # a zero readout with eps = 0 maps to 0 (not 0/0)
            o = o * torch.rsqrt((o.pow(2).mean(-1, keepdim=True) + eps).clamp_min(tiny))
            return o if self._norm_w is None else o * self._norm_w

        per = torch.zeros(self.S, dtype=self.dtype, device=self.dev)
        for s0 in range(0, self.S, 8):
            sl = slice(s0, s0 + 8)
            err = (norm(self.target[sl]) - norm(out[sl])).pow(2).sum(-1)
            per[sl] = (err * self.mu[sl]).sum(dim=(1, 2))
        return float(self._rank_sum(per)) / self.C

    def _mean_sq(self, t: torch.Tensor) -> float:
        """``(1/C) sum mu t^T M t`` over ranks (``t``: ``[S, T, H, dv]``; ``|t|^2`` for Eq. 1)."""
        per = (self._quad(t) * self.mu).sum(dim=(1, 2))
        return float(self._rank_sum(per)) / self.C

    def deployed_loss(self) -> float:
        """``L`` (``J`` with the state term) of the sides' current stored weights by the deployed forward."""
        if self.v_side is not None:
            self.v = self._values()
        q, k = self._project_side(self.q_side), self._project_side(self.k_side)
        loss = self._mean_sq(self.target - self._readout(q, k.repeat_interleave(self.groups, dim=2),
                                                          [h // self.groups for h in range(self.H)]))
        return loss + self._state_loss(self._state_sums(k)) if self.state_on else loss

    def _resync(self) -> None:
        if self.v_side is not None:  # the state of the committed values (K -> V -> Q: what the Q stage scores with)
            self.v = self._values()
        self.q = self._project_side(self.q_side)
        self.k = self._project_side(self.k_side)
        self.out = self._full_readout()
        self.r = self.target - self.out

    def _head_output(self, side: str, p: int, override: Optional[Tuple[int, int, int]] = None):
        """``(readout, heads)``: deployed readout of the query heads affected by row ``p`` of ``side``.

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

    # -- channel statistics --------------------------------------------------------------

    def _solver64(self, t: torch.Tensor) -> torch.Tensor:
        """``t`` in float64 on the solver device (two steps off MPS, see :func:`_to_cpu64`)."""
        return t.detach().to(self.sdev).to(FP64)

    def _fetch(self, Gv: torch.Tensor, Hm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(G, HT)``: ``G / C`` and the transposed curvature ``HT[w, j] = H[w, :, j] / C``.

        Both are summed over ranks and kept in float64 on the solver device, using one reduction and no host
        transfer. These are the same values as summing in host memory: the float64 conversion is exact, and
        the reduction and the division are the same operations.
        """
        packed = self._solver64(torch.cat([Gv.reshape(-1), Hm.reshape(-1)]))
        if self.reduce is not None:
            packed = self.reduce(packed)
        # A tensor divisor: CUDA turns division by a Python scalar into a multiply by its reciprocal (1 ulp off).
        packed = packed / torch.tensor(self.C, dtype=FP64, device=packed.device)
        n = Gv.numel()
        return packed[:n].view(Gv.shape).clone(), packed[n:].view(Hm.shape).transpose(1, 2).contiguous()

    def _weighted_gram(self, weight: torch.Tensor) -> torch.Tensor:
        """``sum_(s,t) w_(s,t,i) x_(s,t) x_(s,t)^T`` for every ``i`` (``weight``: ``[S, T, W]``): ``[W, D, D]``."""
        X = self.X.reshape(-1, self.D)
        w = weight.reshape(-1, weight.shape[-1])
        return torch.stack([(X * w[:, i:i + 1]).t() @ X for i in range(w.shape[1])])

    def _k_statistics(self, glog_c, VV, weight, rr, L: int, radial=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Eqs. 9-10 of one channel over every input column, ``(G, H)`` without ``1/C`` (``[Hk, D]``,
        ``[Hk, D, D]``); the windows are summed a group at a time, every term being a sum over windows.

        Post-norm metric: ``VV`` is the ``w^2``-weighted value Gram and ``radial = (o*, a, s)`` the per-token
        radial vectors and weights (``[S, T, Hk, g, dv]`` twice, ``[S, T, Hk, g]``; module docstring).
        """
        n = -(-self.T // L)
        per_window = self.Hk * self.D * (self.D if VV is None else n * (self.dv + L))
        if radial is not None and VV is not None:  # F_o, F_a and their chunked temporaries
            per_window += 4 * self.H * self.T * self.D
        group = max(1, STAT_MAX_ELEMENTS // max(1, per_window))
        G = H = None
        for s0 in range(0, self.S, group):
            sl = slice(s0, s0 + group)
            rad = None if radial is None else tuple(t[sl] for t in radial)
            if VV is None:
                Gs, Hs = k_block_statistics_recurrent(glog_c[sl], self.v[sl], self.X[sl], weight[sl], rr[sl],
                                                      w2=self._nw2, radial=rad)
            else:
                Gs, Hs = KChannelChunks(glog_c[sl], self.v[sl], VV[sl], weight[sl], L).block(
                    self.X[sl], rr[sl], w2=self._nw2, radial=rad)
            G, H = (Gs, Hs) if G is None else (G + Gs, H + Hs)
        return G, H

    def _q_channel(self, c: int) -> torch.Tensor:
        """``y = rho z_(.,c)`` per KV head, ``[S, T, Hk, dv]`` (state row written by the current K, V, gates)."""
        x = self.k[..., c].unsqueeze(-1) * self.v  # [S, T, Hk, dv]
        z = decayed_scan(self.glog[..., c].permute(0, 2, 1), x.permute(0, 2, 1, 3), self.chunk)
        return self.scale * z.permute(0, 2, 1, 3)

    def _run_q(self) -> None:
        S, T, Hk, g, dk, dv = self.S, self.T, self.Hk, self.groups, self.dk, self.dv
        # Row h's curvature: its own Gram (per-head mu, or the post-norm metric, which is the teacher's per
        # head) or its KV head's (per-token mu, Eq. 1).
        h_index = torch.arange(self.H, device=self.sdev)
        if not (self.mu_per_head or self.norm_metric):
            h_index = torch.div(h_index, g, rounding_mode="floor")
        for c in range(dk):
            self._lap(None)
            y = self._q_channel(c)  # [S, T, Hk, dv]
            rows = [h * dk + c for h in range(self.H)]
            tables = self._row_tables(self.q_side, rows)
            if self.norm_metric:  # G = <mu (y^T M* r) xi>, H = <mu (y^T M* y) xi xi^T> per query head
                yh = y.repeat_interleave(g, dim=2)  # [S, T, H, dv]
                weight = self.mu * self._quad(yh)
                e = self._bilinear(yh, self.r)
                del yh
            else:
                ysq = y.pow(2).sum(-1)  # [S, T, Hk]
                # Eq. 8 weights per KV head (per-token mu) or per query head (per-head mu)
                weight = self.mu * ysq.repeat_interleave(g, dim=2) if self.mu_per_head else self._mu_tok * ysq
                e = (y.unsqueeze(3) * self.r.view(S, T, Hk, g, dv)).sum(-1).view(S, T, self.H)
            Gv = torch.einsum("sth,sti->hi", e * self.mu, self.X)  # Eq. 8
            Gv, HT = self._fetch(Gv, self._weighted_gram(weight))
            self._lap("q_build")
            u = self._solve_channel("q", rows, tables, Gv, HT, h_index, c)
            if u is not None and self.verify != "block":  # block mode re-streams r from the forward
                delta = self.X @ u.to(device=self.dev, dtype=self.dtype).t()  # [S, T, H]
                self.r.view(S, T, Hk, g, dv).sub_(delta.view(S, T, Hk, g, 1) * y.unsqueeze(3))
            if self.verify != "block":  # block checks keep the cached projections current
                self.q[..., c] = self._channel_proj(self.q_side, rows)
            self._lap("q_refresh")

    def _run_k(self) -> None:
        S, T, Hk, g, dk, dv = self.S, self.T, self.Hk, self.groups, self.dk, self.dv
        self._lap(None)
        L = max(1, min(self.chunk, T))
        VV = k_value_gram(self.v, L, self._nw2) if self.gram == "chunked" else None
        h_index = torch.arange(Hk, device=self.sdev)
        radial = None
        if self.norm_metric:  # P* D P* = D - beta* (o* a^T + a o*^T), a = D o* - (beta*/2)(o*^T D o*) o*
            o = self.target.view(S, T, Hk, g, dv)
            do = o * self._nw2
            beta = self._nbeta.view(S, T, Hk, g)
            a_vec = do - (0.5 * beta * (o * do).sum(-1)).unsqueeze(-1) * o
            del do
        self._lap("k_build")
        for c in range(dk):
            self._lap(None)
            lam = (self.scale * self.q[..., c]).view(S, T, Hk, g)
            if self.norm_metric:
                # H: sum_h mu lambda_h^2 U^T M*_h U, the w^2 Gram weighted by mu lambda^2 mu* minus the radial part
                # mu lambda^2 mu* beta* (F_o F_a^T + F_a F_o^T); G: rr = mu sum_h lambda_h M*_h r_h.
                mu_g = self.mu.reshape(S, T, Hk, g)
                coef = mu_g * lam.pow(2) * (self.dv * beta)  # [S, T, Hk, g]
                weight = coef.sum(-1)  # [S, T, Hk]
                rr = (mu_g.unsqueeze(-1) * lam.unsqueeze(-1) * self._metric(self.r).view(S, T, Hk, g, dv)).sum(3)
                radial = (o, a_vec, coef * beta)
            elif self.mu_per_head:  # mu sum_h lambda_h^2 over the query heads sharing the KV head
                mu_g = self.mu.view(S, T, Hk, g)
                weight = (mu_g * lam.pow(2)).sum(-1)  # [S, T, Hk]
                rr = (mu_g.unsqueeze(-1) * lam.unsqueeze(-1) * self.r.view(S, T, Hk, g, dv)).sum(3)
            else:
                weight = self._mu_tok * lam.pow(2).sum(-1)  # [S, T, Hk]
                rr = (lam.unsqueeze(-1) * self.r.view(S, T, Hk, g, dv)).sum(3) * self._mu_tok.unsqueeze(-1)
            gc = self.glog[..., c]  # [S, T, Hk]
            if self.state_on:  # Eq. 11: G^K = <U^T (lambda_S eps + rho q_c r)>, H^K weight lambda_S + rho^2 q_c^2
                weight = weight + self._w_state
                self._zt = state_rows(self.tk[..., c], self.tv, self.tglog[..., c], self.chunk)
                self._eps_c = self._state_row_error(c, self.k[..., c])
                # post-norm: the state term's value inner product is weighted by w^2 too (nu is in _w_state)
                eps_w = self._eps_c if self._state_vw is None else self._eps_c * self._state_vw
                rr = rr + self._w_state.unsqueeze(-1) * eps_w
                del eps_w
            rows = [p * dk + c for p in range(Hk)]
            tables = self._row_tables(self.k_side, rows)
            Gv, HT = self._fetch(*self._k_statistics(gc, VV, weight, rr, L, radial))
            self._lap("k_build")
            u = self._solve_channel("k", rows, tables, Gv, HT, h_index, c)
            if u is not None and self.verify != "block":
                delta = self.X @ u.to(device=self.dev, dtype=self.dtype).t()  # [S, T, Hk]
                eta = decayed_scan(gc.permute(0, 2, 1), (delta.unsqueeze(-1) * self.v).permute(0, 2, 1, 3),
                                   self.chunk).permute(0, 2, 1, 3)  # [S, T, Hk, dv]
                self.r.view(S, T, Hk, g, dv).sub_(lam.unsqueeze(-1) * eta.unsqueeze(3))
                if self.state_on:  # Section 5: E_t <- E_t - a e_c b_t^T (row c of every KV head)
                    self._eps_c.sub_(eta)
            if self.verify != "block":
                self.k[..., c] = self._channel_proj(self.k_side, rows)
            if self.state_on:  # this channel's state error of the committed keys
                self._serr[c] = self._row_error_sums(self._state_row_error(c, self.k[..., c]))
                self._zt = self._eps_c = None
            self._lap("k_refresh")

    def _v_statistics(self, kh: torch.Tensor, gh: torch.Tensor, xb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """V-stage ``(G, H)`` of the input columns ``xb`` (``[S, T, b]``, writes masked) without ``1/C``.

        ``phi_(t,h,j) = rho q_(t,h)^T u_(t,j)`` is the readout of the values ``x_(t,j)`` (the same for every
        head) with the current Q, keys ``kh`` and log gates ``gh`` (both expanded to the query heads), streamed
        a group of windows at a time. Returns ``G`` ``[Hk * dv, b]`` (row ``g * dv + p``: ``sum mu phi_j
        r_p`` over the query heads of KV head ``g``) and ``H`` ``[Hk, b, b]`` (``sum mu phi_j phi_l`` over the
        same heads, shared by the KV head's ``dv`` rows).
        """
        S, T, H, Hk, g, dv = self.S, self.T, self.H, self.Hk, self.groups, self.dv
        b = xb.shape[-1]
        group = max(1, STAT_MAX_ELEMENTS // max(1, T * H * (b + dv)))
        Gs = Hs = None
        for s0 in range(0, S, group):
            sl = slice(s0, s0 + group)
            phi = gla_chunk_readout(self.q[sl], kh[sl], xb[sl].unsqueeze(2).expand(-1, -1, H, -1), gh[sl],
                                    self.scale)  # [s, T, H, b]
            wphi = phi * self.mu[sl].unsqueeze(-1)
            G_part = torch.einsum("sthj,sthp->hpj", wphi, self.r[sl])  # [H, dv, b]
            H_part = torch.einsum("sthj,sthl->hjl", wphi, phi)  # [H, b, b]
            Gs, Hs = (G_part, H_part) if Gs is None else (Gs + G_part, Hs + H_part)
            del phi, wphi
        # (einsum outputs may be permuted views: reshape, not view)
        return Gs.reshape(Hk, g, dv, b).sum(1).reshape(Hk * dv, b), Hs.reshape(Hk, g, b, b).sum(1)

    def _run_v(self) -> None:
        """V stage: ``v_proj``'s codes, one block of input columns after another (module docstring)."""
        S, T, Hk, g, dv, D = self.S, self.T, self.Hk, self.groups, self.dv, self.D
        self._lap(None)
        P = Hk * dv
        rows = list(range(P))
        # Row g * dv + p writes value coordinate p of KV head g. The coordinates of one KV head move their
        # readout coordinate along the same directions phi, so they share that KV head's curvature.
        h_index = torch.div(torch.arange(P, device=self.sdev), dv, rounding_mode="floor")
        kh = self.k.repeat_interleave(g, dim=2)  # the committed keys (K stage) and the gates, per query head
        gh = self.glog.repeat_interleave(g, dim=2)
        xw = self.X if self._wmask is None else self.X * self._wmask.unsqueeze(-1)
        self._lap("v_build")
        for block, j0 in enumerate(range(0, D, self.v_block)):
            self._lap(None)
            cols = slice(j0, min(D, j0 + self.v_block))
            xb = xw[..., cols]
            tables = self._row_tables(self.v_side, rows, cols)
            Gv, HT = self._fetch(*self._v_statistics(kh, gh, xb))
            self._lap("v_build")
            u = self._solve_channel("v", rows, tables, Gv, HT, h_index, block)
            if u is not None and self.verify != "block":  # block checks re-stream r from the deployed forward
                dval = (xb @ u.to(device=self.dev, dtype=self.dtype).t()).reshape(S, T, Hk, dv)
                self.r.sub_(self._full_readout(dval))  # the readout is linear in the values
                self.v = self._values()
            self._lap("v_refresh")
        del kh, gh, xw

    # -- greedy solve ----------------------------------------------------------------------

    def _row_tables(self, sd: QKSide, rows: List[int], cols: slice = slice(None)) -> "_RowTables":
        """Levels and stored grid weights of rows (their columns ``cols``), built on the device (no host
        transfer)."""
        r_idx = torch.tensor(rows, device=self.dev)
        lv = (sd.W_int.index_select(0, r_idx)[:, cols] - self.min_int).to(device=self.sdev, dtype=torch.int32)
        sc = sd.scale.index_select(0, r_idx)[:, cols].to(self.dtype).unsqueeze(-1)
        zp = sd.zero.index_select(0, r_idx)[:, cols].to(self.dtype).unsqueeze(-1)
        levels = torch.arange(self.min_int, self.max_int + 1, device=self.dev).to(self.dtype)
        # Section 7: a move's displacement is the difference of the two stored weights.
        w = (levels - zp) * sc  # [P, D, levels]
        grid = self._solver64(w if sd.storage_dtype is None else w.to(sd.storage_dtype).to(self.dtype))
        return _RowTables(r_idx, lv.contiguous(), grid, cols)

    def _codes(self, sd: QKSide, lv: torch.Tensor) -> torch.Tensor:
        """Integer codes of the levels ``lv``, in ``sd.W_int``'s dtype and device."""
        return lv.to(device=sd.W_int.device, dtype=sd.W_int.dtype) + self.min_int

    def _solve_channel(self, side: str, rows: List[int], tables: "_RowTables", G: torch.Tensor, HT: torch.Tensor,
                       h_index: torch.Tensor, channel: int) -> Optional[torch.Tensor]:
        """ReQuant's parallel greedy descent of one channel's rows. Returns the committed displacements ``u``.

        ``G`` ``[P, D]`` and ``HT`` ``[W, D, D]`` are the channel's exact quadratic, float64 on the solver
        device. Row ``p`` uses ``HT[h_index[p]]``, the transpose of its curvature. Every step scores each
        active row's legal moves over all columns and takes its best one: the first minimum over columns,
        then over the candidates ``-R..-1, 1..R``. The accepted moves of all rows are applied together; a row
        whose best move is rejected is retired. At most ``num_sweeps * D`` steps.

        Without hooks the solve runs on the device
        (:func:`~auto_quant.kernels.gla_greedy.greedy_solve`). The counters and the model loss are rebuilt in
        the step-synchronous loop's order, so they equal the hooked loop's.
        """
        sd = {"q": self.q_side, "k": self.k_side, "v": self.v_side}[side]
        st = self.stats[side]
        budget = self.num_sweeps * G.shape[1]
        entry = tables.lv.clone()
        if self.hooks:
            u, committed = self._greedy_hooks(side, sd, rows, tables, G, HT, h_index, channel)
        else:
            out = greedy_solve(tables.grid, tables.lv, G, HT, h_index, self._ks_t, budget, self.tau,
                               backend=self.backend, strict=self.backend_strict)
            for key, value in out.counts(budget).items():
                st[key] += value
            for gain in out.step_major_gains():  # summed in the step-synchronous loop's order
                self.L_model += gain
                st["model_gain"] += gain
            self.backends_used.add(out.backend)
            if out.note and out.note not in self.backend_notes:
                self.backend_notes.append(out.note)
            u, committed = out.u, out.gains
        self._lap(f"{side}_solve")
        if self.verify == "block" and any(committed):
            check = self._check_block_v if side == "v" else self._check_block
            check(side, sd, rows, tables, entry, committed, u, channel)
            self._lap(f"{side}_verify")
        # Final codes of every row (code verification may have written intermediate ones), in the tables' columns.
        sd.W_int[:, tables.cols].index_copy_(0, tables.r_idx, self._codes(sd, tables.lv))
        st["code_changes"] += int((tables.lv != entry).sum())
        return u if bool((u != 0).any()) else None

    def _greedy_hooks(self, side, sd, rows, tb, G, HT, h_index, channel):
        """The step-synchronous loop, deciding every row's step on the host (traces, ``verify="code"``).

        Uses the same step functions as the device solve. Returns ``(u, committed)``, where ``committed``
        holds the model gains of each row's accepted moves.
        """
        st = self.stats[side]
        P, D = G.shape
        K = len(self.ks)
        diag = torch.diagonal(HT, dim1=1, dim2=2)[h_index]  # H_jj of each row
        quad_all, lin_all = move_tables(tb.grid, diag, self._ks_t)
        u = torch.zeros(P, D, dtype=FP64, device=self.sdev)
        committed: List[List[float]] = [[] for _ in range(P)]
        tau, check = self.tau, self.verify == "code" and self.bound_factor > 0
        frac = len(self._heads(side, 0)) / self.H
        col0 = tb.cols.start or 0  # traces record global input columns (a V block starts at col0)
        diag_h = diag.cpu().numpy() if check else None
        active = list(range(P))
        steps, budget = 0, self.num_sweeps * D
        while active and steps < budget:
            quad, lin, dL = step_scores(quad_all, lin_all, tb.lv, G)  # Eq. 4 for every move of every row
            val, best = best_moves(dL)  # first minimum: columns in order, then candidates -R..-1, 1..R
            val_h, best_h, dL_h = val.tolist(), best.tolist(), dL.cpu().numpy()
            codes = tb.lv.cpu().numpy().astype(np.int64) + self.min_int
            ok_h = torch.isfinite(quad).cpu().numpy() if check else None
            disp_h = (lin * 0.5).cpu().numpy() if check else None
            x, acc, moved = list(best_h), [False] * P, []
            for p in active:
                if not math.isfinite(val_h[p]):  # no legal move with curvature
                    st["retired"] += 1
                    if self.trace_on:
                        self._record(side, p, rows[p], channel, None, None, None, 0.0, False, "no_move", dL_h[p],
                                     col0)
                    continue
                st["scored"] += 1
                flat = dL_h[p].reshape(-1)
                xi = best_h[p]
                ok_move, decided = bool(flat[xi] < -tau), "model"
                if check:
                    xi, ok_move, decided = self._check_code(side, sd, p, rows[p], codes, dL_h[p], ok_h[p], disp_h[p],
                                                            diag_h[p], xi, ok_move, frac)
                j, kx = divmod(xi, K)
                gain = float(flat[xi])
                if self.trace_on:
                    self._record(side, p, rows[p], channel, j, int(codes[p, j]), self.ks[kx], gain, ok_move, decided,
                                 dL_h[p], col0)
                if not ok_move:
                    st["retired"] += 1
                    continue
                self.L_model += gain
                st["accepted"] += 1
                st["model_gain"] += gain
                committed[p].append(gain)
                x[p], acc[p] = xi, True
                moved.append(p)
            if moved:
                steps += 1
                apply_moves(tb.lv, G, u, HT, h_index, lin, torch.tensor(x, device=self.sdev),
                            torch.tensor(acc, device=self.sdev), self._ks_t)
            active = moved
        st["steps"] += steps
        if active:  # rows still descending when the step budget ran out
            st["budget_stops"] += 1
        return u, committed

    def _check_code(self, side, sd, p, row, codes, dL, ok, disp, h, x, acc, frac):
        """``verify="code"``: settle row ``p``'s step by the intervals ``dL +- eps``, else by the deployed forward.

        * ``dL`` / ``ok`` / ``disp`` ``[D, K]``: the row's model gains, its legal moves and their
          displacements.
        * ``h`` ``[D]``: the row's curvatures.
        * ``x`` / ``acc``: the model's flat move index and decision.
        * ``codes`` ``[P, D]``: the channel's current codes.

        Returns ``(move, accept, decided_by)``.
        """
        st = self.stats[side]
        tau = self.tau
        eps = self._eps(disp, h[:, None], frac)  # [D, K]
        lo = dL - eps
        hi_best = float(dL.flat[x] + eps.flat[x])
        plaus = ok & (lo <= min(hi_best, -tau)) & (lo < -tau)
        count = int(plaus.sum())
        if count == 0 or (count == 1 and bool(plaus.flat[x]) and hi_best < -tau):
            return x, acc, "model"
        st["uncertain"] += 1
        candidates = [int(c) for c in np.flatnonzero(plaus)]
        gains = self._verify_moves(side, sd, p, row, codes, candidates)
        x_new = min(candidates, key=lambda c: (gains[c], c))
        acc_new = bool(gains[x_new] < -tau)
        st["verified"] += 1
        if (x_new, acc_new) != (x, acc) and (acc or acc_new):
            st["verify_flips"] += 1
        return x_new, acc_new, "verified"

    def _verify_moves(self, side, sd, p, row, codes, candidates) -> Dict[int, float]:
        """Deployed ``L(move) - L(current)`` of moves of row ``p`` (flat indices into ``[D, K]``)."""
        self._lap(f"{side}_solve")
        sd.W_int[row] = torch.from_numpy(codes[p].copy()).to(sd.W_int)  # the row's moves so far
        base, heads = self._head_output(side, p)
        K = len(self.ks)
        gains = {c: self._deployed_gain(side, p, base, heads, row, c // K, int(codes[p, c // K]) + self.ks[c % K])
                 for c in candidates}
        self._lap(f"{side}_verify")
        return gains

    def _eps(self, a, h, frac: float):
        """Rounding estimate of a model ``dL`` versus the deployed forward (module docstring)."""
        deployed = 2.0 * math.sqrt(self._energy * max(self.L_model, 0.0)) * frac
        return self.bound_factor * self.unit * (a * a * h + 2.0 * np.abs(a) * np.sqrt(h * self._energy) + deployed)

    def _check_block(self, side, sd, rows, tables, entry, committed, u, channel) -> None:
        """``verify="block"``: keep a row's moves of this channel only if the deployed loss falls by more than ``tau``
        per move.

        One deployed forward of every head of the layer (the computation the
        model runs) checks all of the channel's rows with moves; rows do not
        interact, so each is judged on its own heads. ``self._dep`` is the
        deployed readout of the committed state (the full forward at side
        start): a kept row's forward becomes its heads' readout and residual,
        a rolled-back one keeps the old readout, projection and codes.
        """
        st = self.stats[side]
        checked = [p for p, gains in enumerate(committed) if gains]
        st["block_checks"] += len(checked)
        cache = self.q if side == "q" else self.k
        old = cache[..., channel].clone()  # [S, T, P]
        idx = torch.tensor(checked, device=self.dev)
        sd.W_int.index_copy_(0, tables.r_idx.index_select(0, idx),
                             self._codes(sd, tables.lv.index_select(0, idx.to(self.sdev))))
        new = self._channel_proj(sd, tables.r_idx)
        cache[..., channel].index_copy_(2, idx, new.index_select(2, idx))
        before = self._dep
        after = self._full_readout()
        st["deployed_forwards"] += 1
        # |t - after|_M^2 - |t - before|_M^2 = (before - after)^T M (2 t - before - after), per head
        per = (self._bilinear(before - after, 2 * self.target - before - after) * self.mu).sum(1)
        change = self._rank_sum(per) / self.C  # [H]
        state_change = eps_new = None
        if side == "k" and self.state_on:
            # J's state term: K row p changes only row `channel` of KV head p's state.
            eps_new = self._state_row_error(channel, new)
            prod = (eps_new - self._eps_c) * (eps_new + self._eps_c)
            if self._state_vw is not None:
                prod = prod * self._state_vw
            per_s = (prod.sum(-1) * self._state_tok).sum(1)  # [S, Hk]
            state_change = self._rank_sum(per_s) * self._lam_cpu / self.C  # [Hk]
            del prod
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
            tables.lv[p] = entry[p]
            u[p] = 0.0
            self.L_model -= sum(gains)
            st["accepted"] -= len(gains)
            st["model_gain"] -= sum(gains)
            st["block_rollbacks"] += 1
            st["rolled_back_moves"] += len(gains)
            sd.W_int[rows[p]] = self._codes(sd, entry[p])
        if kept:
            h_idx = torch.tensor(kept, device=self.dev)
            kept_out = after.index_select(2, h_idx)
            self._dep.index_copy_(2, h_idx, kept_out)
            self.r.index_copy_(2, h_idx, self.target.index_select(2, h_idx) - kept_out)

    def _check_block_v(self, side, sd, rows, tables, entry, committed, u, block) -> None:
        """``verify="block"`` of one V block: keep a value row's moves only if the deployed loss falls by more
        than ``tau`` per move.

        One deployed forward with the block's new codes checks every moved row. Row ``g * dv + p`` changes
        only readout coordinate ``p`` of the query heads of KV head ``g``, so it is judged on that coordinate
        of those heads alone. A kept row's coordinate of the forward becomes the readout and residual; a
        rolled-back row keeps its old codes, values and readout (``self._dep``: the deployed readout of the
        committed state, kept current block by block).
        """
        st = self.stats[side]
        S, T, Hk, g, dv = self.S, self.T, self.Hk, self.groups, self.dv
        checked = [p for p, gains in enumerate(committed) if gains]
        st["block_checks"] += len(checked)
        codes = sd.W_int[:, tables.cols]  # a view: writes reach the side's codes
        idx = torch.tensor(checked, device=self.dev)
        codes.index_copy_(0, tables.r_idx.index_select(0, idx),
                          self._codes(sd, tables.lv.index_select(0, idx.to(self.sdev))))
        old, new = self.v, self._values()
        before = self._dep
        after = self._full_readout(new)
        st["deployed_forwards"] += 1
        # |t - after|^2 - |t - before|^2 = (before - after) (2 t - before - after), per readout coordinate
        per = (before - after) * (2 * self.target - before - after) * self.mu.unsqueeze(-1)  # [S, T, H, dv]
        per = per.reshape(S, T, Hk, g, dv).sum(dim=(1, 3))  # [S, Hk, dv]: coordinate p of KV head g's heads
        change = (self._rank_sum(per) / self.C).reshape(-1)  # [Hk * dv], one entry per value row
        keep = torch.zeros(Hk * dv, dtype=torch.bool)
        for p in checked:
            gains = committed[p]
            delta = float(change[p])
            if delta < -self.tau * len(gains):
                keep[p] = True
                self.L_dep += delta
                continue
            tables.lv[p] = entry[p]
            u[p] = 0.0
            self.L_model -= sum(gains)
            st["accepted"] -= len(gains)
            st["model_gain"] -= sum(gains)
            st["block_rollbacks"] += 1
            st["rolled_back_moves"] += len(gains)
            codes[rows[p]] = self._codes(sd, entry[p])
        mask = keep.to(self.dev).view(1, 1, Hk, dv)
        self.v = torch.where(mask, new, old)
        self._dep.copy_(torch.where(mask.repeat_interleave(g, dim=2), after, before))
        self.r.copy_(self.target - self._dep)

    def _record(self, side, p, row, channel, col, code, step, gain, accepted, decided, dL, col0: int = 0) -> None:
        """Trace one row's greedy step; ``candidates`` maps column -> {step: model dL} over its legal moves.

        Columns are the layer's input columns: ``dL`` covers columns ``col0 ..`` (``cols``; a V block).
        """
        candidates = {}
        for j in range(dL.shape[0]):
            finite = np.flatnonzero(np.isfinite(dL[j]))
            if finite.size:
                candidates[col0 + j] = {self.ks[x]: float(dL[j, x]) for x in finite}
        self.records.append(dict(side=side, head=p, row=row, channel=channel,
                                 col=None if col is None else col0 + col, code=code, step=step, gain=gain,
                                 accepted=bool(accepted), decided_by=decided, candidates=candidates,
                                 cols=(col0, col0 + dL.shape[0])))

    # -- driver --------------------------------------------------------------------------

    @torch.no_grad()
    def run(self) -> dict:
        started = time.perf_counter()
        self._lap(None)
        self._resync()
        readout = readout_start = self._mean_sq(self.r)
        post_start = None if self._norm_eps is None else self._postnorm_mse(self.out)
        self.L_start = readout_start
        if self.state_on:
            self._serr = self._state_sums(self.k)
            state_start = self._serr.clone()
            # the unweighted state sums (equal to J's under Eq. 1) for the reported state MSE
            raw_start = self._state_sums(self.k, weighted=False) if self.norm_metric else state_start
            self.L_start += self._state_loss(self._serr)
        self.L_model = self.L_start
        sides = []
        self._lap("setup")
        for side in self.order:
            self._energy = (self._mean_sq(self.target) + self._mean_sq(self.out))
            # The full forward of the side-start state, kept current by the block checks (aliases self.out).
            self._dep = self.out if self.verify == "block" else None
            before = self.L_dep = self.L_model
            {"q": self._run_q, "k": self._run_k, "v": self._run_v}[side]()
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
                # Sum of the kept rows' deployed changes vs a fresh full-layer forward of the final weights.
                sides[-1].update(block_tracked=self.L_dep, block_tracked_gap=self.L_dep - deployed)
            if self._norm_eps is not None:  # exact post-norm MSE after this side, under either metric
                sides[-1]["postnorm_after"] = self._postnorm_mse(self.out)
                self._lap("measure")
            self._dep = None
            # The next side starts from the deployed loss of the committed weights.
            self.L_model = deployed
        self._lap(None)
        post_end = None if self._norm_eps is None else sides[-1]["postnorm_after"]  # the final readout
        if self.state_on:
            raw_end = self._state_sums(self.k, weighted=False) if self.norm_metric else self._serr
        self._lap("measure")
        result = dict(
            objective=self.objective, strategy=GLA_STRATEGY, num_sweeps=self.num_sweeps, order=self.order,
            tau=self.tau, verify=self.verify, bound_factor=self.bound_factor, radius=self.radius, chunk=self.chunk,
            gram=self.gram, dtype=str(self.dtype).replace("torch.", ""), loss_before=self.L_start,
            loss_after=self.L_model, sides=sides, stats=self.stats, timers=dict(self.timers),
            seconds=time.perf_counter() - started, C=self.C, readout_metric=self.readout_metric,
            # the backend whose results were used ("triton+torch" if a Triton check failed for some shape)
            greedy_backend="+".join(sorted(self.backends_used, reverse=True)) or self.backend,
        )
        if post_start is not None:
            # exact per-entry post-norm (RMSNorm with its affine weight, no gate) MSE of the calibration readout
            result.update(postnorm_mse_before=post_start, postnorm_mse_after=post_end)
        if self.backend_notes:
            result["greedy_backend_notes"] = list(self.backend_notes)
        if self.v_on:
            result["v_block"] = self.v_block
        if self.state_on:
            # J = readout_loss + state_loss (both / C, in the readout metric's units); state_mse is the unweighted
            # per-entry state MSE (Eq. 2 / dk dv).
            result.update(state_lambda=self.lam_state, readout_loss_before=readout_start, readout_loss_after=readout,
                          state_loss_before=self._state_loss(state_start), state_loss_after=self._state_loss(self._serr),
                          state_mse_before=self._state_mse(raw_start), state_mse_after=self._state_mse(raw_end))
            if self.norm_metric:
                result["state_probe_unit"] = self.state_probe_unit
        if self.trace_on:
            result["trace"] = self.records
        return result


def gla_readout_refine(q_side: QKSide, k_side: QKSide, data: GLAReadoutData, **kwargs) -> dict:
    """Run :class:`GLAReadoutRefiner`; codes of ``q_side`` / ``k_side`` (and ``v_side``) are updated in place."""
    return GLAReadoutRefiner(q_side, k_side, data, **kwargs).run()
