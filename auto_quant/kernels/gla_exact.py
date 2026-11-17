"""Exact Q/K integer-code selection for the GLA post-RMSNorm loss.

Implements ``docs/specs/GLA_QK_EXACT_POSTNORM_REVISED_EN.md`` (corrected 15 Nov 2026) for the
``q_proj`` / ``k_proj`` codes of one Gated Linear Attention layer. The objective is the exact
post-norm loss (R0) with unit weights and ``C = S T H d_v``::

    F = (1/C) sum_(s,t,h) || n(o_(s,t,h)) - y*_(s,t,h) ||^2,   n(o) = w * o / sqrt(eps + ||o||^2 / d_v),

with ``y*`` the teacher's normalized head output (the norm of the teacher readout, computed in the
deployed arithmetic) and ``o`` the student's pre-norm readout.

**Coordinate order.** ``rounds`` sweeps; each sweep visits the sides in ``order`` (``qk``: all Q
channels, then all K channels); each side visits its output channels ``i = 0 .. d_k - 1``; each
channel visits the input columns ``j = 0 .. D - 1`` in order. One visit edits the stored weight
``(row, j)`` of channel ``i`` of every head of that side at once (query heads for Q, KV heads for K).
Different heads of one side touch disjoint loss rows (Section 8.2, *Concurrency*), so this is the
sequential order with the heads' decisions taken independently. A sweep without a commit ends the
descent.

**Selection rule (S).** For every legal offset ``m`` (``|m| <= radius``, code within the grid) the
displacement ``a_m = w_stored(N + m) - w_stored(N)`` comes from the decoded stored values (the
checkpoint's storage dtype). Offsets with ``a_m = 0`` tie with the incumbent and are never committed;
offsets with equal ``a_m`` tie exactly and are represented by the smallest offset. The minimiser
with the smallest code is selected and committed only if its loss change is ``< -tau`` (strict).

**Exact cached scores.** Every non-zero displacement is scored by the difference formula (R3) on the
row statistics of Lemma 1, kept in float64:

* Q, channel ``i`` (Proposition Q): one direction ``z_r = rho S_t^T e_i`` per row, the five direction
  scalars, the step ``a_m x_(t,j)``, and after a commit the update (R5) of ``(A, B, P, g_z, g_z^W)``
  with the step ``a x_(t,j)`` (the numerical form of (R7)).
* K, channel ``i`` (Proposition K): tiles of ``b`` columns with the recurrent directions ``U_t`` (R8),
  ``kappa_r = rho q_(t,h,i)``, the products ``g, g^W, p`` (R9), the per-token Grams ``K^I, K^W``
  (R10), and after a commit (R1) on ``(A, B, P)`` followed by (R5) with the cross-column Gram column
  on every remaining column of the tile; the committed displacements stay pending per token (R11)
  and are flushed into the readouts at the tile's end. ``b`` follows the memory budget
  ``tile_bytes`` (one RTX 4090: the default 1 GiB).

The anchor readouts ``o`` and the projections are recomputed from the stored weights at the start
of every run (one side, one channel), so the carried statistics never drift across runs.

**Deployed arithmetic (Proposition 3).** The reference is the deployed forward: the stored weights
cast to ``deploy_dtype`` (float32 = the model's arithmetic), ``F.linear`` projections, the chunked
readout :func:`~auto_quant.kernels.gla_readout.gla_chunk_readout` and the per-head RMSNorm of
``auto_quant.modeling.gla`` in that dtype, with the squared error to ``y*`` summed in float64 per
query head. Every evaluation runs all heads of the layer with fixed shapes, so a head's loss does not
depend on the codes of the other heads (each output element's reduction order is fixed by the
shapes). For each candidate the cached score ``D_m`` carries a radius ``E_m`` with
``|D_m - D_ref(m)| <= E_m`` (``E_0 = 0``). The radius combines

* the deployed readout error, bounded per row by an absolute-value readout of the same chunk
  algorithm (inputs inflated by the projection error ``gamma_D |X||W|^T`` and by the run's largest
  possible weight movement, decay factors inflated by the cumulative-sum and ``exp`` errors, minus
  the plain absolute readout), valid for every state reachable within the run;
* the float64 anchor and direction errors, accumulated over the commits of the run;
* the RMSNorm's own rounding and its Lipschitz constant ``||D||_2 / s_min`` (Section 9.2);
* the float64 rounding of the cached statistics (first order, envelope-tracked, factor 2) and of
  the reference's own float64 loss sums.

The rule (R12) keeps every candidate with ``lower <= best_upper`` and ``lower < -tau``. Case 1 (none)
keeps the incumbent, case 2 (one, upper ``< -tau``) commits it, case 3 rescores the members with the
deployed forward in increasing order of the lower bound, recomputing the set after each, and decides
on the rescored values. A deployed evaluation of the incumbent is refreshed lazily after a commit
that was not rescored. In float32 the a-priori bound is wide (Section 9.3), so nearly every
candidate is rescored; in float64 it decides most visits from the cache.

**GPU operators.** The cached scores of every offset of every head of a visit are one batched
evaluation of (R3) over ``[heads, offsets, rows]``. The Q directions are built once per channel and
only their products move, by (R5), after a commit. The K Grams ``K^I, K^W`` of a tile are built
once, and after a commit the products of every remaining column of the tile are updated with the
committed column's Gram column. The displacements and legality of every column are computed once per
run, and the row layouts of the statistics are rebuilt only after a commit. Deployed rescoring scores
one candidate per head per forward, since the head losses are independent, through
:class:`_DeployedReadout`. That class caches every part of the deployed readout that does not depend
on the moving projection and reproduces ``gla_chunk_readout`` bit for bit. The audit oracle calls
``gla_chunk_readout`` itself.

**Lockstep audit** (``audit=True``). At every visit, before the production decision and from the
same pre-commit state, an oracle scores the incumbent and every legal code through the deployed
forward (``2 radius + 1`` evaluations of all heads) and applies (S). The production solver then
decides on its own; the two outcomes (commit or keep, and the resulting code) are compared per head
and the production decision is applied. The oracle's evaluations are excluded from the production
counts and timers.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from auto_quant.kernels.gla_readout import GLOG_FLOOR, READOUT_MAX_ELEMENTS, decayed_scan, gla_chunk_readout
from auto_quant.kernels.qk_refine import QKSide

FP64 = torch.float64
GLA_EXACT_OBJECTIVE = "gla_exact_postnorm"
#: Block length of the deployed chunked readout (``gla_chunk_readout``'s default).
READOUT_CHUNK = 32
#: Block length of ``decayed_scan`` (the float64 directions).
SCAN_CHUNK = 64
DEFAULT_EXACT_TILE_BYTES = 1 << 30
#: Memory allowed for the per-run cache of the deployed readout (:class:`_DeployedReadout`).
DEFAULT_FORWARD_CACHE_BYTES = 4 << 30
UNIT_ROUNDOFF = {torch.float32: 2.0 ** -24, torch.float64: 2.0 ** -53}
U64 = 2.0 ** -53
#: Allowance for one ``exp`` / ``rsqrt`` evaluation, in units of the unit round-off (CUDA: at most 2 ulp).
FUNC_ULPS = 8.0
#: Relative slack for quantities that are themselves evaluated in float64.
SLACK = 1e-12


def gamma(n: float, u: float) -> float:
    """``gamma_n = n u / (1 - n u)``."""
    nu = float(n) * u
    return math.inf if nu >= 1 else nu / (1 - nu)


@dataclass
class GLAExactData:
    """Frozen calibration streams of one GLA layer (all float32).

    ``X`` ``[S, T, D]``: the student inputs of ``q_proj`` / ``k_proj``. ``v`` ``[S, T, Hk, dv]`` and
    ``glog`` ``[S, T, Hk, dk]``: student values and log forget gates. ``target`` ``[S, T, H, dv]``: the
    teacher's pre-norm readout. ``scale``: ``rho``. ``norm_eps`` / ``norm_weight`` ``[dv]``: the
    per-head output RMSNorm.
    """

    X: torch.Tensor
    v: torch.Tensor
    glog: torch.Tensor
    target: torch.Tensor
    scale: float
    norm_eps: float
    norm_weight: Optional[torch.Tensor] = None


# -- helpers ---------------------------------------------------------------------------------


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _host64(t: torch.Tensor) -> List:
    # Two-step move: MPS float32 -> CPU float64 in one call is unreliable on some torch builds.
    return t.detach().to("cpu").to(FP64).tolist()


def deployed_norm(o: torch.Tensor, eps: float, weight: Optional[torch.Tensor]) -> torch.Tensor:
    """The per-head output RMSNorm of ``auto_quant.modeling.gla`` in ``o``'s dtype (same operations)."""
    y = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps)
    return y if weight is None else y * weight


def _abs_chunk(q, k, v, g, scale: float, L: int, gam: float) -> torch.Tensor:
    B, T, H, dk = q.shape
    dv = v.shape[-1]
    n = -(-T // L)
    pad = n * L - T
    q, k, v, g = (t.to(FP64).transpose(1, 2) for t in (q, k, v, g))
    g = g.clamp_min(GLOG_FLOOR)
    if pad:
        q, k, v, g = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v, g))
    q = q.reshape(B, H, n, L, dk)
    k = k.reshape(B, H, n, L, dk)
    v = v.reshape(B, H, n, L, dv)
    cum = g.reshape(B, H, n, L, dk).cumsum(-2)
    A = -cum
    AL = A[..., L - 1:, :]
    if gam:
        q = q * torch.exp(gam * A)
        k = k * torch.exp(gam * (AL + A))
    upper = torch.ones(L, L, dtype=torch.bool, device=q.device).triu(1)
    pair = (cum.unsqueeze(-2) - cum.unsqueeze(-3)).masked_fill_(upper[..., None], float("-inf")).exp_()
    pair.mul_(q.unsqueeze(-2)).mul_(k.unsqueeze(-3))
    o = pair.sum(-1) @ v
    del pair
    qe = q * cum.exp()
    kd = k * (cum[..., L - 1:, :] - cum).exp()
    dend = cum[..., L - 1, :].exp()
    if gam:
        dend = dend * torch.exp(gam * AL[..., 0, :])
    S = torch.zeros(B, H, dk, dv, dtype=FP64, device=q.device)
    for i in range(n):
        if i:
            o[:, :, i] += qe[:, :, i] @ S
        S = dend[:, :, i, :, None] * S + kd[:, :, i].transpose(-1, -2) @ v[:, :, i]
    o = (o * scale).reshape(B, H, n * L, dv)[:, :, :T]
    return o.transpose(1, 2)


def abs_chunk_readout(q, k, v, glog, scale: float, gam: float, *, chunk: int = READOUT_CHUNK,
                      max_elements: int = READOUT_MAX_ELEMENTS) -> torch.Tensor:
    """The chunked readout of non-negative ``q, k, v`` in float64 with inflated (``gam > 0``) or deflated
    (``gam < 0``) decay factors.

    Same blocks as :func:`gla_chunk_readout`. With ``A_t = -sum_(l <= t in the block) g_l`` and ``A_L``
    the block total, ``q_t`` is multiplied by ``exp(gam A_t)``, ``k_u`` by ``exp(gam (A_L + A_u))`` and
    every block-end decay by ``exp(gam A_L)``. Every term is non-negative, so the float64 result has
    relative error at most ``gamma_N`` (no cancellation).
    """
    B, T, H, dk = q.shape
    L = max(1, min(int(chunk), T))
    rows = max(1, int(max_elements) // max(1, H * T * L * dk))
    out = torch.empty(B, T, H, v.shape[-1], dtype=FP64, device=q.device)
    for b0 in range(0, B, rows):
        sl = slice(b0, b0 + rows)
        out[sl] = _abs_chunk(q[sl], k[sl], v[sl], glog[sl], scale, L, gam)
    return out


class _DeployedReadout:
    """``gla_chunk_readout`` of one run with the opposite projection fixed: the same bits at a lower cost.

    Within a run only the moving projection changes (Q run: q; K run: k), and the deployed readout is
    evaluated for every rescored candidate. This class runs the operations of
    :func:`~auto_quant.kernels.gla_readout.gla_chunk_readout` (the same windows per block, chunk,
    operation order, shapes and layouts) and computes the tensors that do not depend on the moving
    projection once per run:

    * the masked decay exponentials ``exp(cum_t - cum_u)`` of every block (moving Q), or their products
      with the fixed queries ``exp(.) * q`` (moving K; the reference evaluates ``(exp(.) * q) * k`` in
      this order);
    * ``exp(cum)`` (moving Q) or the inter-chunk queries ``q * exp(cum)`` (moving K), the key decays
      ``exp(cum_L - cum)`` and the block-end decays;
    * for a moving Q, the chunk-boundary states, which depend only on k, v and the gates.

    Element-wise products are exactly rounded, and every reduction and matmul sees the shapes and
    layouts of the reference, so the readout equals ``gla_chunk_readout`` bit for bit. The lockstep
    audit checks this at every visit, because its oracle calls the reference function.
    """

    def __init__(self, moving: str, other: torch.Tensor, v: torch.Tensor, glog: torch.Tensor, scale: float,
                 G: int, *, chunk: int = READOUT_CHUNK, max_elements: int = READOUT_MAX_ELEMENTS):
        self.moving, self.G, self.scale = moving, int(G), scale
        if self.G > 1:  # the reference expands K, V and the gates to the query heads with repeat_interleave
            v, glog = (t.repeat_interleave(self.G, dim=2) for t in (v, glog))
            if moving == "q":
                other = other.repeat_interleave(self.G, dim=2)
        self.dtype = FP64 if FP64 in (other.dtype, v.dtype, glog.dtype) else torch.float32
        B, T, H, dk = other.shape
        dv = v.shape[-1]
        self.shape = (B, T, H, dk, dv)
        L = max(1, min(int(chunk), T))
        n = -(-T // L)
        self.L, self.n, self.pad = L, n, n * L - T
        rows = max(1, int(max_elements) // max(1, H * T * L * dk))
        dev = other.device
        upper = torch.ones(L, L, dtype=torch.bool, device=dev).triu(1)
        self.blocks = []
        for b0 in range(0, B, rows):
            sl = slice(b0, b0 + rows)
            b = min(rows, B - b0)
            f, vb = self._arrange(other[sl], b), self._arrange(v[sl], b)
            g = glog[sl].to(self.dtype).transpose(1, 2).clamp_min(GLOG_FLOOR)
            if self.pad:
                g = F.pad(g, (0, 0, 0, self.pad))
            cum = g.reshape(b, H, n, L, dk).cumsum(-2)
            E = (cum.unsqueeze(-2) - cum.unsqueeze(-3)).masked_fill_(upper[..., None], float("-inf")).exp_()
            blk = dict(sl=sl, b=b, v=vb, dend=cum[..., L - 1, :].exp())
            if moving == "q":
                kd = f * (cum[..., L - 1:, :] - cum).exp()
                states = [None] * n
                S = torch.zeros(b, H, dk, dv, dtype=self.dtype, device=dev)
                for i in range(n):
                    if i:
                        states[i] = S
                    S = blk["dend"][:, :, i, :, None] * S + kd[:, :, i].transpose(-1, -2) @ vb[:, :, i]
                blk.update(E=E, k=f, cexp=cum.exp(), states=states)
                del kd, S
            else:
                blk.update(Eq=E.mul_(f.unsqueeze(-2)), qe=f * cum.exp(), kdec=(cum[..., L - 1:, :] - cum).exp())
            self.blocks.append(blk)
        self.buf = torch.empty(min(rows, B), H, n, L, L, dk, dtype=self.dtype, device=dev)

    def _arrange(self, t: torch.Tensor, b: int) -> torch.Tensor:
        """``[b, T, H, d]`` -> ``[b, H, n, L, d]`` exactly as the reference arranges its inputs."""
        t = t.to(self.dtype).transpose(1, 2)
        if self.pad:
            t = F.pad(t, (0, 0, 0, self.pad))
        return t.reshape(b, t.shape[1], self.n, self.L, t.shape[-1])

    @staticmethod
    def nbytes(B: int, T: int, H: int, dk: int, dv: int, esize: int, *, chunk: int = READOUT_CHUNK,
               max_elements: int = READOUT_MAX_ELEMENTS) -> int:
        """Upper estimate of the cache (pair products, buffer, decays and states)."""
        L = max(1, min(int(chunk), T))
        n = -(-T // L)
        rows = max(1, int(max_elements) // max(1, H * T * L * dk))
        pair = H * n * L * L * dk
        return esize * ((B + min(rows, B)) * pair + 4 * B * H * n * L * (dk + dv) + B * H * n * dk * dv)

    def readout(self, moving: torch.Tensor) -> torch.Tensor:
        """The deployed readout ``[B, T, H, dv]`` for the moving projection ``[B, T, P, dk]``."""
        B, T, H, dk, dv = self.shape
        n, L = self.n, self.L
        x_all = moving if (self.moving == "q" or self.G == 1) else moving.repeat_interleave(self.G, dim=2)
        out = torch.empty(B, T, H, dv, dtype=self.dtype, device=moving.device)
        for blk in self.blocks:
            b = blk["b"]
            x = self._arrange(x_all[blk["sl"]], b)
            pair = self.buf[:b]
            if self.moving == "q":
                torch.mul(blk["E"], x.unsqueeze(-2), out=pair)
                pair.mul_(blk["k"].unsqueeze(-3))
            else:
                torch.mul(blk["Eq"], x.unsqueeze(-3), out=pair)
            o = pair.sum(-1) @ blk["v"]
            if self.moving == "q":
                qe = x * blk["cexp"]
                for i in range(1, n):
                    o[:, :, i] += qe[:, :, i] @ blk["states"][i]
            else:
                qe, kd, dend, vb = blk["qe"], x * blk["kdec"], blk["dend"], blk["v"]
                S = torch.zeros(b, H, dk, dv, dtype=self.dtype, device=moving.device)
                for i in range(n):
                    if i:
                        o[:, :, i] += qe[:, :, i] @ S
                    S = dend[:, :, i, :, None] * S + kd[:, :, i].transpose(-1, -2) @ vb[:, :, i]
            o = (o * self.scale).reshape(b, H, n * L, dv)[:, :, :T]
            out[blk["sl"]] = o.transpose(1, 2)
        return out


def _r3(A, B, P, dA, dB, dP, eps: float, d: int):
    """(R3): the exact row-loss difference from the state scalars and the increments."""
    sig = eps + A / d
    x = dA / (d * sig)
    onepx = torch.maximum(1 + x, eps / sig)  # 1 + x = sigma(a) / sigma >= eps / sigma
    sq = onepx.sqrt()
    return (dB - x * B) / (sig * onepx) - (2 / sig.sqrt()) * (dP - x * P / (1 + sq)) / sq


def _phi(A, B, P, eps: float, d: int):
    """(R2) without ``||y*||^2``: ``B / sigma - 2 P / sqrt(sigma)``."""
    sig = eps + A / d
    return B / sig - 2 * P / sig.sqrt()


@dataclass
class _Candidate:
    m: int
    index: int
    lower: float
    upper: float


# -- refiner -----------------------------------------------------------------------------------


class GLAExactRefiner:
    """Exact post-norm Q/K code selection with deployed rescoring and an optional lockstep audit."""

    def __init__(self, q_side: QKSide, k_side: QKSide, data: GLAExactData, *, min_int: int, max_int: int,
                 radius: int = 2, rounds: int = 1, order: str = "qk", tau: float = 0.0,
                 deploy_dtype: torch.dtype = torch.float32, audit: bool = False,
                 tile_bytes: int = DEFAULT_EXACT_TILE_BYTES,
                 forward_cache_bytes: int = DEFAULT_FORWARD_CACHE_BYTES,
                 log: Optional[Callable[[str], None]] = None,
                 mem_probe: Optional[Callable[[], None]] = None, progress_every: int = 16):
        if order not in ("qk", "kq"):
            raise ValueError(f"order must be 'qk' or 'kq'; got {order!r}")
        if radius < 1 or rounds < 1:
            raise ValueError("radius and rounds must be >= 1")
        if not (math.isfinite(tau) and tau >= 0):
            raise ValueError(f"tau must be finite and >= 0; got {tau}")
        if deploy_dtype not in UNIT_ROUNDOFF:
            raise ValueError(f"deploy_dtype must be float32 or float64; got {deploy_dtype}")
        if q_side.bias is not None or k_side.bias is not None:
            raise NotImplementedError("projection biases are not supported (GLA q/k projections have none)")
        self.q_side, self.k_side = q_side, k_side
        self.min_int, self.max_int = int(min_int), int(max_int)
        self.radius, self.rounds, self.order, self.tau = int(radius), int(rounds), order, float(tau)
        self.dep = deploy_dtype
        self.audit = bool(audit)
        self.tile_bytes = int(tile_bytes)
        self.forward_cache_bytes = int(forward_cache_bytes)
        self.log = log or (lambda _m: None)
        self.mem_probe = mem_probe
        self.progress_every = max(1, int(progress_every))
        self.offsets = [m for m in range(-self.radius, self.radius + 1) if m != 0]

        X = data.X
        self.dev = X.device
        self.S, self.T, self.D = X.shape
        self.H, self.dk = q_side.n_heads, q_side.head_dim
        self.Hk = k_side.n_heads
        if self.H % self.Hk or k_side.head_dim != self.dk:
            raise ValueError("query heads must be a multiple of KV heads with the same head dim")
        self.G = self.H // self.Hk
        self.dv = data.v.shape[-1]
        self.kv_index = torch.arange(self.H, device=self.dev) // self.G

        # Deployed constants: the scale and eps as the deployed dtype rounds them.
        self.scale = float(data.scale)
        self.rho = float(torch.tensor(self.scale, dtype=self.dep))
        self.eps_py = float(data.norm_eps)
        self.eps = float(torch.tensor(self.eps_py, dtype=self.dep))
        if not self.eps > 0:
            raise ValueError("the output RMSNorm needs eps > 0 (assumption A4)")

        self.X_dep = X.to(self.dep)
        self.X64 = X.to(FP64)
        self.Xabs64 = self.X64.abs()
        self.v_dep, self.g_dep = data.v.to(self.dep), data.glog.to(self.dep)
        self.v64 = data.v.to(FP64)
        self.vabs64 = self.v64.abs()
        self.g64 = data.glog.to(FP64).clamp_min(GLOG_FLOOR)
        self.w_dep = None if data.norm_weight is None else data.norm_weight.to(self.dep)
        w64 = (torch.ones(self.dv, dtype=FP64, device=self.dev) if data.norm_weight is None
               else data.norm_weight.to(FP64))
        self.w64, self.W64 = w64, w64 * w64
        self.Dmax = float(w64.abs().max())
        ystar = deployed_norm(data.target.to(self.dep), self.eps_py, self.w_dep)
        self.ystar64 = ystar.to(FP64)
        self.c64 = self.ystar64 * w64
        self.ysq = self.ystar64.pow(2).sum(-1)  # [S, T, H]
        self.cn = self.c64.pow(2).sum(-1).sqrt()
        self.C = float(self.S * self.T * self.H * self.dv)
        self.x_inf = self.Xabs64.amax(dim=(0, 1))  # [D]: max_t |x_(t,j)|

        # Error constants (Sections 9.2-9.3, corrected).
        u = UNIT_ROUNDOFF[self.dep]
        self.L = max(1, min(READOUT_CHUNK, self.T))
        n = -(-self.T // self.L)
        N = self.dk + self.L + 2 * n + 10
        self.N_readout = N
        self.P_dep = (1 + gamma(N, u)) * (1 + FUNC_ULPS * u) ** (n + 1) * (1 + 4 * gamma(N, U64))
        self.plain_factor = 1 - 4 * gamma(N, U64)
        self.gam_inf = gamma(self.L + 1, u) + 4 * gamma(self.L + 1, U64)
        self.gam_plain = -4 * gamma(self.L + 1, U64)
        g64D = gamma(self.D, U64)
        self.gD = (gamma(self.D, u) + 2 * g64D) * (1 + 2 * g64D)
        self.gD64 = g64D * (1 + 2 * g64D)
        eps_n = (1 - gamma(self.dv + 2, u)) ** -0.5 * (1 + FUNC_ULPS * u) * (1 + u) ** 2 - 1
        self.nu = eps_n * self.Dmax * math.sqrt(self.dv) * (1 + SLACK)
        n64 = -(-self.T // SCAN_CHUNK)
        A64 = self._block_abs_max(SCAN_CHUNK)
        self.f_u = ((1 + 4 * gamma(SCAN_CHUNK + 2 * n64 + 10, U64)) * math.exp(2 * gamma(SCAN_CHUNK + 1, U64) * A64)
                    * (1 + FUNC_ULPS * U64) ** (n64 + 1) - 1)
        self.n_terms = self.S * self.T * self.dv + self.G + 8

        self.W_dep = {"q": q_side.dequant(torch.float32).to(self.dep).contiguous(),
                      "k": k_side.dequant(torch.float32).to(self.dep).contiguous()}
        self.L0: List[Optional[float]] = [None] * self.H
        self.timers: Dict[str, float] = {}
        self._t: Optional[float] = None
        self.stats = {side: dict(visits=0, rescored=0, commits=0, case1=0, case2=0, case3=0,
                                 candidate_forwards=0, refresh_forwards=0, distinct_nonzero=0, max_rescored=0)
                      for side in "qk"}
        self.audit_rec = dict(enabled=self.audit, visits=0, mismatches=0, decision_mismatches=0, code_mismatches=0,
                              first_mismatch=None, oracle_forwards=0, incumbent_checks=0,
                              incumbent_loss_mismatches=0,
                              visits_by_side={"q": 0, "k": 0}, mismatches_by_side={"q": 0, "k": 0})
        self.audit_s = 0.0
        self.measure_s = 0.0
        self.side_s = {"q": 0.0, "k": 0.0}
        self.sweeps_run = 0
        self._cache: Dict = {}
        self._fwd: Optional[_DeployedReadout] = None
        self._grid_host: Optional[dict] = None
        self._gc_cache: Dict[Tuple[int, ...], torch.Tensor] = {}
        self._x_inf_h = self.x_inf.tolist()
        self.forward_cache = dict(runs=0, fallback_runs=0, bytes=0)

    # -- bookkeeping ---------------------------------------------------------------------------

    def _block_abs_max(self, L: int) -> float:
        T = self.T
        n = -(-T // L)
        g = self.g64
        if n * L - T:
            g = F.pad(g, (0, 0, 0, 0, 0, n * L - T))
        return float((-g).reshape(self.S, n, L, self.Hk, self.dk).sum(2).max()) if T else 0.0

    def _lap(self, name: Optional[str]) -> None:
        _sync(self.dev)
        now = time.perf_counter()
        if name is not None and self._t is not None:
            self.timers[name] = self.timers.get(name, 0.0) + now - self._t
        self._t = now

    def _offsets(self, dtype: torch.dtype) -> torch.Tensor:
        key = ("offsets", dtype)
        if key not in self._cache:
            self._cache[key] = torch.tensor(self.offsets, dtype=dtype, device=self.dev)
        return self._cache[key]

    def _side(self, side: str) -> QKSide:
        return self.q_side if side == "q" else self.k_side

    def _rows(self, side: str, i: int) -> torch.Tensor:
        P = self.H if side == "q" else self.Hk
        return torch.arange(P, device=self.dev) * self.dk + i

    def _heads(self, side: str, p: int) -> List[int]:
        return [p] if side == "q" else list(range(p * self.G, (p + 1) * self.G))

    def _stored32(self, sd: QKSide, rows: torch.Tensor, cols, codes: torch.Tensor) -> torch.Tensor:
        """Stored values of ``codes`` at ``(rows, cols)`` in float32 (the write-back's ``dequant`` path)."""
        zero, scale = sd.zero[rows][:, cols], sd.scale[rows][:, cols]
        w = (codes.to(torch.float32) - zero.to(torch.float32)) * scale.to(torch.float32)
        return w if sd.storage_dtype is None else w.to(sd.storage_dtype).to(torch.float32)

    # -- deployed forward ----------------------------------------------------------------------------

    def _project_dep(self, side: str) -> torch.Tensor:
        sd = self._side(side)
        return F.linear(self.X_dep, self.W_dep[side]).view(self.S, self.T, sd.n_heads, self.dk)

    def _deployed_losses(self, side: str, other: torch.Tensor, reference: bool = False) -> List[float]:
        """Per-query-head deployed loss ``(1/C) sum ||n_dep(o) - y*||^2`` of the current ``W_dep`` (float64).

        Production uses the run's cached readout (:class:`_DeployedReadout`, bitwise the reference).
        ``reference=True`` (the audit oracle and the final measurement) calls ``gla_chunk_readout``.
        """
        moving = self._project_dep(side)
        fwd = self._fwd
        if not reference and fwd is not None and fwd.moving == side:
            o = fwd.readout(moving)
        else:
            q, k = (moving, other) if side == "q" else (other, moving)
            v, g = self.v_dep, self.g_dep
            if self.G > 1:
                k, v, g = (t.repeat_interleave(self.G, dim=2) for t in (k, v, g))
            o = gla_chunk_readout(q, k, v, g, self.scale)
        e = deployed_norm(o, self.eps_py, self.w_dep).to(FP64) - self.ystar64
        return [x / self.C for x in _host64(e.pow(2).sum(dim=(0, 1, 3)))]

    def _forward_with(self, side: str, other: torch.Tensor, rows: torch.Tensor, j: int,
                      assign: Dict[int, int], codes: torch.Tensor, reference: bool = False) -> List[float]:
        """Deployed losses with ``code`` written at ``(rows[p], j)`` for every ``p -> code`` in ``assign``."""
        sd, Wd = self._side(side), self.W_dep[side]
        if not assign:
            return self._deployed_losses(side, other, reference)
        ps = sorted(assign)
        idx = rows[ps]
        new_codes = torch.tensor([assign[p] for p in ps], dtype=codes.dtype, device=self.dev)
        vals = self._stored32(sd, idx, [j], new_codes.unsqueeze(-1))[:, 0].to(self.dep)
        saved = Wd[idx, j].clone()
        Wd[idx, j] = vals
        try:
            return self._deployed_losses(side, other, reference)
        finally:
            Wd[idx, j] = saved

    def _group_delta(self, side: str, p: int, losses: Sequence[float], base: Sequence[float]) -> float:
        heads = self._heads(side, p)
        return sum(losses[h] for h in heads) - sum(base[h] for h in heads)

    # -- ideal state and run setup ---------------------------------------------------------------------

    def _refresh_ideal(self) -> None:
        """float64 projections and anchor readout of the current stored weights."""
        self.Wq64 = self.q_side.dequant(torch.float32).to(FP64)
        self.Wk64 = self.k_side.dequant(torch.float32).to(FP64)
        self.q64 = (self.X64 @ self.Wq64.t()).view(self.S, self.T, self.H, self.dk)
        self.k64 = (self.X64 @ self.Wk64.t()).view(self.S, self.T, self.Hk, self.dk)
        k, v, g = self._expand(self.k64), self._expand(self.v64), self._expand(self.g64)
        self.o64 = gla_chunk_readout(self.q64, k, v, g, self.rho)

    def _expand(self, t: torch.Tensor) -> torch.Tensor:
        return t if self.G == 1 else t.repeat_interleave(self.G, dim=2)

    def _move_bound(self, side: str, rows: torch.Tensor) -> torch.Tensor:
        """``[S, T, P]``: the largest change of channel ``i``'s projection over the run (each column moves once,
        at most ``radius`` codes from its start)."""
        sd = self._side(side)
        N = sd.W_int[rows]  # [P, D]
        w0 = self._stored32(sd, rows, slice(None), N)
        dmax = torch.zeros_like(w0, dtype=FP64)
        for m in self.offsets:
            code = N + m
            legal = (code >= self.min_int) & (code <= self.max_int)
            wm = self._stored32(sd, rows, slice(None), code.clamp(self.min_int, self.max_int))
            dmax = torch.maximum(dmax, torch.where(legal, (wm.to(FP64) - w0.to(FP64)).abs(), 0.0))
        return (self.Xabs64 @ dmax.t()) * (1 + 2 * self.gD64)

    def _readout_radius(self, side: str, i: int, rows: torch.Tensor) -> torch.Tensor:
        """``delta_dep`` ``[S, T, H]``: a bound on ``||o_dep - o||`` per row for every state of this run."""
        Qabs = (self.Xabs64 @ self.Wq64.abs().t()).view(self.S, self.T, self.H, self.dk) * (1 + 2 * self.gD64)
        Kabs = (self.Xabs64 @ self.Wk64.abs().t()).view(self.S, self.T, self.Hk, self.dk) * (1 + 2 * self.gD64)
        qa, ka = self.q64.abs(), self.k64.abs()
        qbar, kbar = qa + self.gD * Qabs, ka + self.gD * Kabs
        qpl, kpl = (qa - self.gD64 * Qabs).clamp_min(0), (ka - self.gD64 * Kabs).clamp_min(0)
        move = self._move_bound(side, rows)
        if side == "q":
            qbar[..., i] += move * (1 + self.gD)
            qpl[..., i] = (qpl[..., i] - move).clamp_min(0)
        else:
            kbar[..., i] += move * (1 + self.gD)
            kpl[..., i] = (kpl[..., i] - move).clamp_min(0)
        va, g = self._expand(self.vabs64), self._expand(self.g64)
        r_inf = abs_chunk_readout(qbar, self._expand(kbar), va, g, self.rho, self.gam_inf)
        r_inf.mul_(self.P_dep)
        r_pl = abs_chunk_readout(qpl, self._expand(kpl), va, g, self.rho, self.gam_plain)
        r_pl.mul_(self.plain_factor)
        # + an absolute allowance for gradual underflow (the relative model above excludes subnormals)
        tiny = 1e-30 if self.dep == torch.float32 else 1e-290
        delta = (r_inf - r_pl).clamp_min(0).pow(2).sum(-1).sqrt() * (1 + SLACK) + tiny
        self.Qabs, self.Kabs = Qabs, Kabs
        return delta

    def _anchor_triple(self) -> None:
        o = self.o64
        self.A = o.pow(2).sum(-1)
        self.B = (o * o * self.W64).sum(-1)
        self.Pt = (o * self.c64).sum(-1)
        self.env = self.A.sqrt()
        self.envB = self.B.sqrt()

    def _scan(self, gi: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """``h_t = alpha_(t,i) h_(t-1) + x_t`` per window and KV head; ``gi`` ``[S, T, Hk]``, ``x`` ``[S, T, Hk, F]``."""
        out = decayed_scan(gi.permute(0, 2, 1), x.permute(0, 2, 1, 3), SCAN_CHUNK)
        return out.permute(0, 2, 1, 3)

    # -- run state ---------------------------------------------------------------------------------

    def _begin_run(self, side: str, other: torch.Tensor) -> None:
        """Cache the deployed readout of this run (the opposite projection is fixed during a run)."""
        self._fwd = None
        esize = torch.finfo(self.dep).bits // 8
        need = _DeployedReadout.nbytes(self.S, self.T, self.H, self.dk, self.dv, esize)
        if 0 < need <= self.forward_cache_bytes:
            self._fwd = _DeployedReadout(side, other, self.v_dep, self.g_dep, self.scale, self.G)
            self.forward_cache["runs"] += 1
            self.forward_cache["bytes"] = max(self.forward_cache["bytes"], need)
        else:
            self.forward_cache["fallback_runs"] += 1
        # Production keeps its incumbent losses on one evaluation path: they are re-evaluated lazily in this run.
        self.L0 = [None] * self.H

    def _end_run(self) -> None:
        self._fwd = None
        self._grid_host = None

    def _grid(self, sd: QKSide, rows: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Incumbent codes, legal mask and stored displacements of every column and offset of this run.

        A column keeps its codes until it is visited, so these are the values each visit would compute,
        from the element-wise operations of :meth:`_stored32`. Host copies avoid a transfer per visit.
        """
        N = sd.W_int[rows]  # [P, D] (a copy)
        codes = N[..., None] + self._offsets(N.dtype)  # [P, D, M]
        legal = (codes >= self.min_int) & (codes <= self.max_int)
        zero = sd.zero[rows].to(torch.float32)[..., None]
        scale = sd.scale[rows].to(torch.float32)[..., None]

        def stored(c):
            w = (c.to(torch.float32) - zero) * scale
            return w if sd.storage_dtype is None else w.to(sd.storage_dtype).to(torch.float32)

        w0 = stored(N[..., None]).to(FP64)
        wm = stored(codes.clamp(self.min_int, self.max_int)).to(FP64)
        a = torch.where(legal, wm - w0, 0.0)  # [P, D, M]
        self._grid_host = dict(N=[[int(x) for x in r] for r in N.tolist()], a=a.tolist(), legal=legal.tolist())
        return dict(N=N, a=a, legal=legal)

    # -- per-visit scoring ---------------------------------------------------------------------------

    def _to_rows(self, side: str, t: torch.Tensor) -> torch.Tensor:
        """``[S, T, H, ...]`` -> ``[P, N, ...]`` (Q: per query head; K: per KV head, rows of its query heads)."""
        if side == "q":
            return t.movedim(2, 0).reshape(self.H, self.S * self.T, *t.shape[3:])
        t = t.reshape(self.S, self.T, self.Hk, self.G, *t.shape[3:]).movedim(2, 0)
        return t.reshape(self.Hk, self.S * self.T * self.G, *t.shape[4:])

    def _score(self, s: Dict[str, torch.Tensor], step: torch.Tensor, du: torch.Tensor, nupd: torch.Tensor):
        """Cached scores and radii ``[P, M]`` (float64) of every offset.

        ``s``: row tensors ``[P, N]`` (``A, B, P, g, gW, p, Gam, GamW, env, envB, cn, ysq, base``);
        ``step`` ``[P, M, N]`` the readout step along the row direction; ``du`` ``[P, N]`` the direction error
        per unit step; ``nupd`` ``[P]`` the commits carried since the last re-anchor.
        """
        eps, d, C = self.eps, self.dv, self.C
        A, B, Pv = s["A"][:, None], s["B"][:, None], s["P"][:, None]
        g, gW, p = s["g"][:, None], s["gW"][:, None], s["p"][:, None]
        Gam, GamW = s["Gam"][:, None], s["GamW"][:, None]
        dA = 2 * step * g + step * step * Gam
        dB = 2 * step * gW + step * step * GamW
        dP = step * p
        dl = _r3(A, B, Pv, dA, dB, dP, eps, d)
        dhat = dl.sum(-1) / C

        Am, Bm, Pm = (A + dA).clamp_min(0), (B + dB).clamp_min(0), Pv + dP
        sig_m, sig_0 = eps + Am / d, eps + A / d
        ysq = s["ysq"][:, None]
        l_m = (_phi(Am, Bm, Pm, eps, d) + ysq).clamp_min(0) * (1 + SLACK)
        l_0 = (_phi(A, B, Pv, eps, d) + ysq).clamp_min(0) * (1 + SLACK)
        base = s["base"][:, None]
        astep = step.abs()
        dt_m = base + astep * du[:, None]

        def omega(norm2, dt):
            smin = (eps + ((norm2.sqrt() * (1 - SLACK) - dt).clamp_min(0)) ** 2 / d).sqrt()
            return self.Dmax * dt / smin + self.nu

        om_m, om_0 = omega(Am, dt_m), omega(A, base)

        key = tuple(nupd.tolist())
        gc = self._gc_cache.get(key)
        if gc is None:
            if len(self._gc_cache) > 4096:
                self._gc_cache.clear()
            gc = torch.tensor([gamma(self.dv + 8 + 4 * k, U64) for k in key], dtype=FP64,
                              device=self.dev)[:, None, None]
            self._gc_cache[key] = gc
        env, envB, cn = s["env"][:, None], s["envB"][:, None], s["cn"][:, None]
        envA_m = env + astep * Gam.sqrt()
        envB_m = envB + astep * GamW.sqrt()

        def e_phi(eA, eB, eP, Bx, Px, sig):
            return (eB / sig + 2 * eP / sig.sqrt() + eA * (Bx / sig ** 2 + Px.abs() / sig ** 1.5) / d
                    + 16 * U64 * (Bx / sig + 2 * Px.abs() / sig.sqrt()))

        e_m = e_phi(gc * envA_m ** 2, gc * envB_m ** 2, gc * cn * envA_m, Bm, Pm, sig_m)
        e_0 = e_phi(gc * env ** 2, gc * envB ** 2, gc * cn * env, B, Pv, sig_0)
        e_cache = 2 * (e_m + e_0)
        # |l_dep - l_ref| <= 2 sqrt(l_ref) omega + omega^2, with sqrt(l_ref) <= sqrt(l_cached) + sqrt(cache error)
        e_row = (2 * (l_m.sqrt() + (2 * e_m).sqrt()) * om_m + om_m * om_m
                 + 2 * (l_0.sqrt() + (2 * e_0).sqrt()) * om_0 + om_0 * om_0)
        lplus_m = ((l_m.sqrt() + om_m) ** 2).sum(-1) / C
        lplus_0 = ((l_0.sqrt() + om_0) ** 2).sum(-1) / C
        n_rows = step.shape[-1]
        E = ((e_row + e_cache).sum(-1) / C * (1 + SLACK) + gamma(n_rows + 2, U64) * dl.abs().sum(-1) / C
             + gamma(self.n_terms, U64) * (lplus_m + lplus_0) + 4 * U64 * dhat.abs() + 1e-300)
        return dhat, E

    # -- decision (Proposition 3) ---------------------------------------------------------------------

    def _candidates(self, a: List[float], legal: List[bool], dhat: List[float], E: List[float]) -> List[_Candidate]:
        out, seen = [], set()
        for idx, m in enumerate(self.offsets):  # ascending offsets: the first of equal displacements is the smallest code
            if not legal[idx] or a[idx] == 0.0 or a[idx] in seen:
                continue
            seen.add(a[idx])
            out.append(_Candidate(m, idx, dhat[idx] - E[idx], dhat[idx] + E[idx]))
        return out

    def _visit(self, side: str, i: int, j: int, rows: torch.Tensor, N: torch.Tensor, other: torch.Tensor,
               dhat: torch.Tensor, E: torch.Tensor, a: torch.Tensor, legal: torch.Tensor, coord: dict) -> Dict[int, int]:
        """Decide every head of one visit; returns ``{p: offset}`` of the commits (production decisions)."""
        tau = self.tau
        P = rows.numel()
        dh_l, E_l = _host64(torch.stack([dhat, E]))  # the run's grid already holds codes and displacements
        host = self._grid_host
        a_l = [host["a"][p][j] for p in range(P)]
        lg_l = [host["legal"][p][j] for p in range(P)]
        N_l = [host["N"][p][j] for p in range(P)]
        st = self.stats[side]
        oracle = None
        if self.audit:
            self._lap("scoring")
            oracle = self._oracle(side, rows, j, N, other, legal)
            self._lap("audit")
        cands = [self._candidates(a_l[p], [bool(x) for x in lg_l[p]], dh_l[p], E_l[p]) for p in range(P)]
        hbest, plan, resc, outcome = [0.0] * P, {}, [dict() for _ in range(P)], {}
        for p in range(P):
            st["visits"] += 1
            st["distinct_nonzero"] += len(cands[p])
            hb = min([0.0] + [c.upper for c in cands[p]])
            hbest[p] = hb
            U = [c for c in cands[p] if c.lower <= hb and c.lower < -tau]
            if not U:
                st["case1"] += 1
                outcome[p] = (False, 0, None)
            elif len(U) == 1 and U[0].upper < -tau:
                st["case2"] += 1
                outcome[p] = (True, U[0].m, None)
            else:
                st["case3"] += 1
                plan[p] = sorted(U, key=lambda c: (c.lower, c.m))
        self._lap("decision")
        while plan:
            need = {}
            for p in list(plan):
                nxt = next((c for c in plan[p] if c.m not in resc[p] and c.lower <= hbest[p] and c.lower < -tau), None)
                if nxt is None:
                    del plan[p]
                else:
                    need[p] = nxt
            if not need:
                break
            if any(self.L0[h] is None for p in need for h in self._heads(side, p)):
                self.L0 = list(self._forward_with(side, other, rows, j, {}, N))
                st["refresh_forwards"] += 1
            losses = self._forward_with(side, other, rows, j, {p: N_l[p] + c.m for p, c in need.items()}, N)
            st["candidate_forwards"] += 1
            for p, c in need.items():
                delta = self._group_delta(side, p, losses, self.L0)
                resc[p][c.m] = (delta, losses)
                hbest[p] = min(hbest[p], delta)
        for p in range(P):
            if p in outcome:
                continue
            m_dag = min(resc[p], key=lambda m: (resc[p][m][0], m))
            delta, losses = resc[p][m_dag]
            outcome[p] = (delta < -tau, m_dag, losses if delta < -tau else None)
        commits = {}
        for p in range(P):
            n_resc = len(resc[p])
            st["rescored"] += n_resc
            st["max_rescored"] = max(st["max_rescored"], n_resc)
            do, m, losses = outcome[p]
            if do:
                commits[p] = m
                st["commits"] += 1
                for h in self._heads(side, p):
                    self.L0[h] = None if losses is None else losses[h]
        self._lap("rescoring")
        if oracle is not None:
            self._compare(side, coord, N_l, outcome, oracle, P)
        return commits

    # -- lockstep audit ----------------------------------------------------------------------------

    def _oracle(self, side: str, rows: torch.Tensor, j: int, N: torch.Tensor, other: torch.Tensor,
                legal: torch.Tensor) -> dict:
        """Independent deployed scoring of the incumbent and every legal code of every head of this visit."""
        P = rows.numel()
        N_l = [int(x) for x in N.tolist()]
        base = self._forward_with(side, other, rows, j, {}, N, reference=True)
        fwd = 1
        lg = legal.tolist()
        delta = [dict() for _ in range(P)]
        for idx, m in enumerate(self.offsets):
            assign = {p: N_l[p] + m for p in range(P) if lg[p][idx]}
            if not assign:
                continue
            losses = self._forward_with(side, other, rows, j, assign, N, reference=True)
            fwd += 1
            for p in assign:
                delta[p][m] = self._group_delta(side, p, losses, base)
        rec = self.audit_rec
        rec["oracle_forwards"] += fwd
        for h in range(self.H):  # incumbent losses carried by production vs the oracle's fresh evaluation
            if self.L0[h] is not None:
                rec["incumbent_checks"] += 1
                rec["incumbent_loss_mismatches"] += int(self.L0[h] != base[h])
        decisions = []
        for p in range(P):
            if delta[p]:
                m = min(delta[p], key=lambda k: (delta[p][k], k))
                decisions.append((delta[p][m] < -self.tau, m, delta[p][m]))
            else:
                decisions.append((False, 0, None))
        return dict(decisions=decisions, deltas=delta)

    def _compare(self, side: str, coord: dict, N_l: List[int], outcome: dict, oracle: dict, P: int) -> None:
        rec = self.audit_rec
        for p in range(P):
            rec["visits"] += 1
            rec["visits_by_side"][side] += 1
            o_do, o_m, o_delta = oracle["decisions"][p]
            p_do, p_m, _ = outcome[p]
            o_code = N_l[p] + (o_m if o_do else 0)
            p_code = N_l[p] + (p_m if p_do else 0)
            dmis, cmis = o_do != p_do, o_code != p_code
            if dmis:
                rec["decision_mismatches"] += 1
            if cmis:
                rec["code_mismatches"] += 1
            if dmis or cmis:
                rec["mismatches"] += 1
                rec["mismatches_by_side"][side] += 1
                if rec["first_mismatch"] is None:
                    rec["first_mismatch"] = dict(coord, head=p, row=int(coord["channel"] + p * self.dk),
                                                 incumbent_code=N_l[p], production=dict(commit=p_do, code=p_code),
                                                 oracle=dict(commit=o_do, code=o_code, delta=o_delta,
                                                             deltas={str(k): v for k, v in oracle["deltas"][p].items()}))

    # -- runs ------------------------------------------------------------------------------------

    def _run_q(self, i: int, coord: dict) -> int:
        rows = self._rows("q", i)
        self._refresh_ideal()
        self._anchor_triple()
        delta = self._readout_radius("q", i, rows)
        # The Q directions z_r = rho S_t^T e_i depend on the channel only: built once, reused by every column.
        zrow = self._scan(self.g64[..., i], self.k64[..., i, None] * self.v64)  # [S, T, Hk, dv]
        z = self.rho * zrow.index_select(2, self.kv_index)  # [S, T, H, dv]
        o, c, W = self.o64, self.c64, self.W64
        rowsd = dict(g=(z * o).sum(-1), gW=(z * W * o).sum(-1), p=(z * c).sum(-1), Gam=z.pow(2).sum(-1),
                     GamW=(z * z * W).sum(-1))
        del z, zrow
        kabs = self.Kabs[..., i]  # [S, T, Hk]
        zabs = self._scan(self.g64[..., i], kabs[..., None] * self.vabs64).pow(2).sum(-1).sqrt()
        zeta = (self.rho * (self.f_u + self.gD64 * (1 + self.f_u)) * zabs.index_select(2, self.kv_index)
                * (1 + SLACK))
        other = self._project_dep("k")
        self._begin_run("q", other)
        drift = torch.zeros_like(self.A)
        nupd = torch.zeros(self.H, dtype=torch.long)
        sd = self.q_side
        R = lambda t: self._to_rows("q", t)  # noqa: E731
        grid = self._grid(sd, rows)
        fixed = dict(p=R(rowsd["p"]), Gam=R(rowsd["Gam"]), GamW=R(rowsd["GamW"]), cn=R(self.cn), ysq=R(self.ysq))
        zeta_r = R(zeta)
        live = None  # row layout of the statistics a commit changes
        self._lap("setup")
        commits = 0
        for j in range(self.D):
            N, a, legal = grid["N"][:, j], grid["a"][:, j], grid["legal"][:, j]  # [H], [H, M], [H, M]
            step = a[:, :, None] * self.X64[:, :, j].reshape(1, 1, -1)  # [H, M, S*T]
            if live is None:
                live = dict(A=R(self.A), B=R(self.B), P=R(self.Pt), g=R(rowsd["g"]), gW=R(rowsd["gW"]),
                            env=R(self.env), envB=R(self.envB), base=R(2 * delta + drift))
            dhat, E = self._score({**fixed, **live}, step, zeta_r, nupd)
            self._lap("scoring")
            got = self._visit("q", i, j, rows, N, other, dhat, E, a, legal, dict(coord, column=j))
            for p, m in got.items():
                sd.W_int[rows[p], j] = N[p] + m
                self.W_dep["q"][rows[p], j] = self._stored32(sd, rows[p:p + 1], [j], (N[p:p + 1] + m)[:, None])[0, 0].to(self.dep)
                step_r = a[p, self.offsets.index(m)] * self.X64[:, :, j]  # [S, T]
                h = p
                gz, gwz, pz, Gz, GWz = (rowsd[k][..., h] for k in ("g", "gW", "p", "Gam", "GamW"))
                self.A[..., h] += 2 * step_r * gz + step_r * step_r * Gz
                self.B[..., h] += 2 * step_r * gwz + step_r * step_r * GWz
                self.Pt[..., h] += step_r * pz
                rowsd["g"][..., h] += step_r * Gz
                rowsd["gW"][..., h] += step_r * GWz
                self.env[..., h] += step_r.abs() * Gz.sqrt()
                self.envB[..., h] += step_r.abs() * GWz.sqrt()
                drift[..., h] += step_r.abs() * zeta[..., h]
                nupd[h] += 1
                commits += 1
            if got:
                live = None
                self._lap("commit")
        self._end_run()
        return commits

    def _tile_width(self) -> int:
        """Largest K tile whose float64 working set (directions, scan buffers, products, Grams) fits ``tile_bytes``."""
        def need(b):
            return 8 * self.S * self.T * (b * self.Hk * self.dv * (4 + self.G) + 11 * b * self.H
                                          + 2 * b * b * (self.Hk + self.H))
        b = 1
        while b < self.D and need(b + 1) <= self.tile_bytes:
            b += 1
        return b

    def _run_k(self, i: int, coord: dict) -> int:
        rows = self._rows("k", i)
        self._refresh_ideal()
        delta = self._readout_radius("k", i, rows)
        kappa = self.rho * self.q64[..., i]  # [S, T, H]
        vabs = self._scan(self.g64[..., i], self.vabs64).pow(2).sum(-1).sqrt()  # [S, T, Hk]
        xi = (self.rho * (self.q64[..., i].abs() * self.f_u + self.gD64 * self.Qabs[..., i])
              * vabs.index_select(2, self.kv_index) * (1 + SLACK))
        other = self._project_dep("q")
        self._begin_run("k", other)
        drift = torch.zeros(self.S, self.T, self.H, dtype=FP64, device=self.dev)
        sd = self.k_side
        R = lambda t: self._to_rows("k", t)  # noqa: E731
        b = self._tile_width()
        self.k_tile_width = b
        gi = self.g64[..., i]
        o_idx = self.kv_index
        k2 = kappa * kappa
        grid = self._grid(sd, rows)
        fixed = dict(cn=R(self.cn), ysq=R(self.ysq))
        xi_r = R(xi)
        nrow = self.S * self.T * self.G
        M = len(self.offsets)
        commits = 0
        self._lap("setup")
        for J0 in range(0, self.D, b):
            J = list(range(J0, min(self.D, J0 + b)))
            nb = len(J)
            self._anchor_triple()
            xJ = self.X64[:, :, J]  # [S, T, nb]
            U = self._scan(gi, (xJ[:, :, None, :, None] * self.v64[:, :, :, None, :]).reshape(
                self.S, self.T, self.Hk, nb * self.dv)).reshape(self.S, self.T, self.Hk, nb, self.dv)
            KI = torch.einsum("sthbd,sthcd->sthbc", U, U)
            KW = torch.einsum("sthbd,sthcd->sthbc", U * self.W64, U)
            Uh = U if self.G == 1 else U.index_select(2, o_idx)
            KIh = KI if self.G == 1 else KI.index_select(2, o_idx)
            KWh = KW if self.G == 1 else KW.index_select(2, o_idx)
            o = self.o64
            kap = kappa[..., None]
            gt = kap * torch.einsum("sthbd,sthd->sthb", Uh, o)
            gWt = kap * torch.einsum("sthbd,sthd->sthb", Uh, o * self.W64)
            pt = kap * torch.einsum("sthbd,sthd->sthb", Uh, self.c64)
            Gt = k2[..., None] * torch.diagonal(KIh, dim1=-2, dim2=-1)  # [S, T, H, nb]: Gamma of every column
            GWt = k2[..., None] * torch.diagonal(KWh, dim1=-2, dim2=-1)
            tile = dict(p=R(pt), Gam=R(Gt), GamW=R(GWt))  # [Hk, rows, nb]
            theta = torch.zeros(self.Hk, nb, dtype=FP64, device=self.dev)
            nupd = torch.zeros(self.Hk, dtype=torch.long)
            live = None  # row layout of the statistics a commit changes (incl. every column's g, g^W)
            self._lap("setup")
            for jj, j in enumerate(J):
                N, a, legal = grid["N"][:, j], grid["a"][:, j], grid["legal"][:, j]  # [Hk], [Hk, M], [Hk, M]
                step = a[:, :, None].expand(self.Hk, M, nrow)
                if live is None:
                    live = dict(A=R(self.A), B=R(self.B), P=R(self.Pt), env=R(self.env), envB=R(self.envB),
                                base=R(2 * delta + drift), g=R(gt), gW=R(gWt))
                s = dict(fixed, A=live["A"], B=live["B"], P=live["P"], env=live["env"], envB=live["envB"],
                         base=live["base"], g=live["g"][..., jj], gW=live["gW"][..., jj], p=tile["p"][..., jj],
                         Gam=tile["Gam"][..., jj], GamW=tile["GamW"][..., jj])
                dhat, E = self._score(s, step, xi_r * self._x_inf_h[j], nupd)
                self._lap("scoring")
                got = self._visit("k", i, j, rows, N, other, dhat, E, a, legal, dict(coord, column=j))
                for p, m in got.items():
                    sd.W_int[rows[p], j] = N[p] + m
                    self.W_dep["k"][rows[p], j] = self._stored32(sd, rows[p:p + 1], [j], (N[p:p + 1] + m)[:, None])[0, 0].to(self.dep)
                    av = self._grid_host["a"][p][j][self.offsets.index(m)]
                    hs = self._heads("k", p)
                    gj, gwj, pj = gt[..., hs, jj], gWt[..., hs, jj], pt[..., hs, jj]
                    Gj, GWj = Gt[..., hs, jj], GWt[..., hs, jj]
                    self.A[..., hs] += 2 * av * gj + av * av * Gj  # (R1) first
                    self.B[..., hs] += 2 * av * gwj + av * av * GWj
                    self.Pt[..., hs] += av * pj
                    kk = k2[..., hs].unsqueeze(-1)  # [S, T, |hs|, 1]
                    # (R5) with the Gram column: K[..., l, jj] for every column l of the tile
                    gt[..., hs, :] += av * kk * KIh[..., jj][..., hs, :]
                    gWt[..., hs, :] += av * kk * KWh[..., jj][..., hs, :]
                    self.env[..., hs] += abs(av) * Gj.sqrt()
                    self.envB[..., hs] += abs(av) * GWj.sqrt()
                    drift[..., hs] += abs(av) * self._x_inf_h[j] * xi[..., hs]
                    theta[p, jj] += av
                    nupd[p] += 1
                    commits += 1
                if got:
                    live = None
                    self._lap("commit")
            if bool((theta != 0).any()):  # (R11): flush the pending key displacements into the readouts
                th = theta.index_select(0, o_idx)  # [H, nb]
                coef = kappa[..., None] * th  # [S, T, H, nb]
                upd = torch.einsum("sthb,sthbd->sthd", coef, Uh)
                drift += gamma(nb + 3, U64) * (self.o64.pow(2).sum(-1).sqrt()
                                               + (coef.abs() * torch.diagonal(KIh, dim1=-2, dim2=-1).sqrt()).sum(-1))
                self.o64 = self.o64 + upd
                self._lap("commit")
            del U, KI, KW, Uh, KIh, KWh, gt, gWt, pt, Gt, GWt, tile, live
            if self.mem_probe is not None:
                self.mem_probe()
        self._end_run()
        return commits

    # -- driver ---------------------------------------------------------------------------------

    def deployed_loss(self) -> float:
        return sum(self._deployed_losses("q", self._project_dep("k"), reference=True))

    def refine(self) -> dict:
        t0 = time.perf_counter()
        self._lap(None)
        self.L0 = list(self._deployed_losses("q", self._project_dep("k")))
        loss_before = sum(self.L0)
        self._lap("setup")
        for sweep in range(self.rounds):
            sweep_commits = 0
            for side in self.order:
                P = self.H if side == "q" else self.Hk
                for i in range(self.dk):
                    coord = dict(sweep=sweep, side=side, channel=i)
                    t_run, audit0 = time.perf_counter(), self.timers.get("audit", 0.0)
                    n = self._run_q(i, coord) if side == "q" else self._run_k(i, coord)
                    self.side_s[side] += time.perf_counter() - t_run - (self.timers.get("audit", 0.0) - audit0)
                    sweep_commits += n
                    if (i + 1) % self.progress_every == 0 or i + 1 == self.dk:
                        st = self.stats[side]
                        self.log(f"  sweep {sweep} {side} channel {i + 1}/{self.dk} ({P} heads): commits {st['commits']}"
                                 f", rescored/visit {st['rescored'] / max(1, st['visits']):.3f}"
                                 + (f", audit mismatches {self.audit_rec['mismatches']}" if self.audit else "")
                                 + f", {time.perf_counter() - t0:.0f}s")
            self.sweeps_run = sweep + 1
            if sweep_commits == 0:
                break
        self._lap("setup")
        loss_after = self.deployed_loss()
        self._lap("measure")
        self.audit_s = self.timers.pop("audit", 0.0)
        self.measure_s = self.timers.pop("measure", 0.0)
        return self.result(loss_before, loss_after)

    def result(self, loss_before: float, loss_after: float) -> dict:
        per_side = {}
        tot = dict(visits=0, rescored=0)
        for side in "qk":
            st = dict(self.stats[side])
            st["mean_rescored_per_visit"] = st["rescored"] / st["visits"] if st["visits"] else 0.0
            st["mean_distinct_nonzero_per_visit"] = st["distinct_nonzero"] / st["visits"] if st["visits"] else 0.0
            per_side[side] = st
            tot["visits"] += st["visits"]
            tot["rescored"] += st["rescored"]
        tot["mean_rescored_per_visit"] = tot["rescored"] / tot["visits"] if tot["visits"] else 0.0
        audit = dict(self.audit_rec, seconds=self.audit_s)
        return dict(
            objective=GLA_EXACT_OBJECTIVE, deploy_dtype=str(self.dep).replace("torch.", ""), radius=self.radius,
            rounds=self.rounds, sweeps_run=self.sweeps_run, order=self.order, tau=self.tau,
            loss_before=loss_before, loss_after=loss_after, C=self.C, stats=per_side, overall=tot, audit=audit,
            timers=dict(self.timers), seconds=sum(self.timers.values()), measure_s=self.measure_s,
            side_s=dict(self.side_s),
            k_tile_width=getattr(self, "k_tile_width", None), readout_depth=self.N_readout,
            forward_cache=dict(self.forward_cache, limit_bytes=self.forward_cache_bytes),
            rescore_definition=("directly rescored candidates per visit: distinct non-zero stored displacements "
                                "evaluated by the production deployed forward (visits decided from the cache count "
                                "0); incumbent refreshes and the audit oracle's evaluations are excluded"),
        )


def refine_gla_exact(q_side: QKSide, k_side: QKSide, data: GLAExactData, **kwargs) -> dict:
    """Run :class:`GLAExactRefiner` on one layer; the sides' codes are updated in place."""
    return GLAExactRefiner(q_side, k_side, data, **kwargs).refine()
