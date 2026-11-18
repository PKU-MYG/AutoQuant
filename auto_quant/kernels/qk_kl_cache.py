"""Cached one-code scoring for the full attention-KL Q/K solver.

The scalar acceptance loop of :mod:`qk_attention` changes one integer code of
one projection output channel ``i`` at a time, with the other projection
frozen. Without Q/K RMSNorm the stored-weight change moves the logits
affinely (docs/qk_attention_objectives.md, "Cached scoring"):

* Q channel: the raw output moves by ``y_t = sum_j x_tj (w_j - w_j^0)`` at
  every query ``t``, and each logit of that query by ``y_t * beta_tu`` with
  ``beta_tu = scale * (R_t e_i) . k_u``;
* K channel: the shift lives at the key, ``eta_ru = beta_ru * y_u`` with
  ``beta_ru = scale * q_r . (R_u e_i)``, for every query head sharing the
  KV head.

Relative to an anchor with student probabilities ``p0`` and teacher ``pi``,
the exact change of the mean KL over ``N`` valid query/head rows is

    Phi(y) = (1/N) sum_r [ log sum_u p0_ru exp(eta_ru) - sum_u pi_ru eta_ru ],

and a move's exact step is ``Phi(y + a x_j) - Phi(y)``: the teacher entropy
cancels and every visible key contributes.

:class:`ChannelCache` anchors one output channel at the latest committed
state, once per statistics block:

* ``pairs``: ``p0`` and ``beta`` of every visible query/key pair of the
  affected heads, in FP64, packed per query chunk (each chunk keeps only its
  causal/window key range). They give the exact step without any QK matrix
  product: ``log1p(sum_u p0 expm1(eta) / mass)`` for small tilts and a
  log-sum-exp otherwise. K is always scored this way.
* Q only, ``moments``: with one ``y_t`` per query row, ``b = beta - mu``,
  ``g = mu - E_pi beta``, ``C = max |b|`` and ``c_k = E_p0 b^k / k!``,
  ``Z(y) = E_p0 exp(y b)`` satisfies ``P <= Z <= P + E`` with
  ``P = 1 + sum_{k=2}^{n-1} c_k y^k`` and ``E = exp(|y| C) c_n |y|^n`` for
  even ``n`` (Lagrange remainder), and ``Z >= 1`` (Jensen). Hence
  ``log A <= log Z <= log A + log1p(E / A)`` with ``A = max(1, P)``, a
  bracket on each row potential ``g y + log Z``. ``n = 4`` by default,
  ``6`` on request. The step bracket subtracts the incumbent's bracket, so
  it accounts for every code accepted since the anchor. It decides the move
  unless it straddles ``-tau``; then the step is scored exactly from the
  pairs, or by the caller's direct scorer when the pairs were not kept.

All sums that decisions depend on go through ``reduce`` (data parallel).
Every interval is widened by a relative FP64 rounding allowance plus an
optional absolute ``interval_atol``.

The cache measures the step of the stored weights in FP64 from the anchor's
projections. The direct scorer recomputes the projections and logits in the
solver dtype, so with FP32 projections its step also carries FP32 rounding of
the logits and the two scorers can decide near-threshold moves differently;
in FP64 both agree up to FP64 rounding.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import torch

FP64 = torch.float64
ROUNDING = 1024 * torch.finfo(FP64).eps
"""Relative allowance for FP64 rounding in the interval sums and moments."""
SMALL_TILT = 1.0
"""Largest ``|eta|`` handled by the ``expm1`` / ``log1p`` evaluator; larger tilts use log-sum-exp."""
CHUNKS_PER_SEQUENCE = 8
"""Query chunks per sequence: more chunks waste fewer masked pairs, fewer launch fewer kernels."""


def score_device(device: torch.device) -> torch.device:
    """FP64 scoring device (MPS has no FP64)."""
    return torch.device("cpu") if device.type == "mps" else device


@dataclass
class _Chunk:
    lo: int
    hi: int
    klo: int
    khi: int
    p0: Optional[torch.Tensor] = None
    beta: Optional[torch.Tensor] = None
    mass: Optional[torch.Tensor] = None


def chunk_geometry(T: int, tile: int, window: Optional[int]) -> List[_Chunk]:
    """Query chunks (multiples of the attention tile) and the keys they can see."""
    rows = tile * max(1, -(-T // (CHUNKS_PER_SEQUENCE * tile)))
    chunks = []
    for lo in range(0, T, rows):
        hi = min(lo + rows, T)
        # visible_mask enforces causality (u <= t) and the window (t - u < window).
        klo = max(0, lo - int(window) + 1) if window is not None else 0
        chunks.append(_Chunk(lo, hi, klo, hi))
    return chunks


def pair_bytes(state, name: str, row: int) -> int:
    """FP64 bytes of the packed ``p0`` / ``beta`` of one output channel."""
    S, T = state.X.shape[:2]
    heads = len(state.heads(name, row))
    entries = sum(heads * S * (c.hi - c.lo) * (c.khi - c.klo)
                  for c in chunk_geometry(T, state.tile, state.calib.window))
    return 2 * 8 * entries


@dataclass
class Decision:
    accepted: bool
    decided_by: str
    """``interval``, ``cached_exact`` or ``direct``."""
    tau: float
    lower: Optional[float] = None
    upper: Optional[float] = None
    exact: Optional[float] = None
    candidate: Optional[tuple] = None
    extra: dict = field(default_factory=dict)


class ChannelCache:
    """Anchor of one Q or K output channel for exact one-code KL steps.

    ``keep_pairs=False`` (Q only) streams the moments without keeping the
    packed pairs; an inconclusive bracket then goes to the direct scorer.
    """

    def __init__(self, state, name: str, row: int, *, order: int, keep_pairs: bool, need_loss: bool,
                 interval_atol: float = 0.0):
        if order not in (4, 6):
            raise ValueError(f"moment order must be 4 or 6; got {order}")
        self.name, self.row, self.order = name, row, order
        self.reduce = state.summed
        self.N = float(state.rows)
        self.interval_atol = float(interval_atol)
        side = state.sides[name]
        hd = side.head_dim
        head = row // hd
        rep = state.sides["q"].n_heads // state.sides["k"].n_heads
        heads = list(state.heads(name, row))
        nh = len(heads)
        S, T = state.X.shape[:2]
        dev = score_device(state.X.device)
        scale = hd ** -0.5 if state.calib.scaling is None else float(state.calib.scaling)
        self.device = dev
        self.chunks = chunk_geometry(T, state.tile, state.calib.window)
        chunk_rows = self.chunks[0].hi - self.chunks[0].lo if self.chunks else 1
        # .to(dev).to(FP64): a direct MPS -> CPU float64 cast is unreliable.
        direction = state.direction(name, row).to(dev).to(FP64)  # [S, T, h]
        if name == "q":
            other = state.y["k"][head // rep].to(dev).to(FP64)  # [S, T, h]
        else:
            other = state.y["q"][heads[0]:heads[-1] + 1].to(dev).to(FP64)  # [nh, S, T, h]
        def zeros(*shape):
            return torch.zeros(*shape, device=dev, dtype=FP64)

        if keep_pairs:
            for c in self.chunks:
                shape = (nh, S, c.hi - c.lo, c.khi - c.klo)
                c.p0, c.beta = zeros(*shape), zeros(*shape)
        if name == "q":
            self.g, self.C, self.tmean, self.cap = zeros(S, T), zeros(S, T), zeros(S, T), zeros(S, T)
            self.c = [zeros(S, T) for _ in range(order - 1)]  # c_2 .. c_order
        else:
            self.bstar, self.cap = zeros(S, T), zeros(S, T)  # teacher statistic; max |beta| per key
        loss = zeros(())
        underflow = zeros(())
        for t in state.tiles(name, row):
            s, lo, hi = t.sequence, t.start, t.end
            c = self.chunks[lo // chunk_rows]
            if t.visible[:, :c.klo].any() or t.visible[:, c.khi:].any():
                raise AssertionError("visible key outside the causal/window chunk range")
            vis = t.visible[:, c.klo:c.khi]
            if name == "q":
                beta = direction[s, lo:hi] @ other[s, c.klo:c.khi].T * scale
            else:
                beta = other[t.head - heads[0], s, lo:hi] @ direction[s, c.klo:c.khi].T * scale
            beta = beta.masked_fill(~vis, 0)
            p = t.p[:, c.klo:c.khi]
            pi = t.teacher_p[:, c.klo:c.khi]
            # A visible pair whose FP64 probability underflowed would drop out of the packed sums.
            underflow += (vis & (p == 0)).sum()
            if need_loss:
                loss += (t.teacher_p * (t.teacher_logp - t.logp).masked_fill(~t.visible, 0)).sum()
            if name == "q":
                mass = p.sum(-1)
                weight = p / torch.where(mass > 0, mass, torch.ones_like(mass))[:, None]
                mu = (weight * beta).sum(-1)
                tm = (pi * beta).sum(-1)
                b = (beta - mu[:, None]).masked_fill(~vis, 0)
                self.g[s, lo:hi] = mu - tm
                self.tmean[s, lo:hi] = tm
                self.C[s, lo:hi] = b.abs().amax(-1)
                self.cap[s, lo:hi] = beta.abs().amax(-1)
                term = weight
                for k in range(1, order + 1):
                    term = term * b / k
                    if k >= 2:
                        self.c[k - 2][s, lo:hi] = term.sum(-1)
            else:
                self.bstar[s, c.klo:c.khi] += (pi * beta).sum(0)
                self.cap[s, c.klo:c.khi] = torch.maximum(self.cap[s, c.klo:c.khi], beta.abs().amax(0))
            if keep_pairs:
                c.p0[t.head - heads[0], s, lo - c.lo:hi - c.lo] = p
                c.beta[t.head - heads[0], s, lo - c.lo:hi - c.lo] = beta
        totals = self.reduce(torch.stack((loss, underflow))).tolist()
        self.loss0 = totals[0] / self.N if need_loss else None
        """Mean loss of the affected rows at the anchor (relative threshold only)."""
        self.underflow = int(totals[1])
        self.pairs = keep_pairs and self.underflow == 0
        if self.pairs:
            for c in self.chunks:
                c.mass = c.p0.sum(-1)
        else:
            for c in self.chunks:
                c.p0 = c.beta = None
        self.pair_bytes = sum(2 * c.p0.numel() * 8 for c in self.chunks) if self.pairs else 0
        # Incumbent: the shift since the anchor, its exact row log-partitions
        # (when known) and exact potential, and the Q potential bracket.
        self.y = zeros(S, T)
        self.L = [zeros(nh, S, c.hi - c.lo) for c in self.chunks] if self.pairs else None
        self.phi: Optional[float] = 0.0
        self.lin, self.lin_pad = 0.0, 0.0
        self.inc_lo, self.inc_hi = 0.0, 0.0
        self.counts = dict(interval_accepts=0, interval_rejects=0, cached_exact_evaluations=0,
                           incumbent_evaluations=0, logsumexp_evaluations=0, direct_evaluations=0)
        self.widths: List[float] = []
        self._trial = None

    # -- exact ------------------------------------------------------------------------------

    def _partitions(self, shift: torch.Tensor) -> List[torch.Tensor]:
        """Exact per-row ``log sum_u p0 exp(eta) - log sum_u p0`` for a shift ``[S, T]``."""
        tilt = float((self.cap * shift.abs()).max()) if shift.numel() else 0.0
        small = tilt <= SMALL_TILT
        if not small:
            self.counts["logsumexp_evaluations"] += 1
        out = []
        for c in self.chunks:
            if self.name == "q":
                eta = c.beta * shift[None, :, c.lo:c.hi, None]
            else:
                eta = c.beta * shift[None, :, None, c.klo:c.khi]
            safe = torch.where(c.mass > 0, c.mass, torch.ones_like(c.mass))
            if small:
                rows = torch.log1p((c.p0 * torch.expm1(eta)).sum(-1) / safe)
            else:
                rows = torch.logsumexp(torch.log(c.p0) + eta, -1) - torch.log(safe)
                rows = torch.where(c.mass > 0, rows, torch.zeros_like(rows))
            out.append(rows)
        return out

    def _linear(self, shift: torch.Tensor) -> torch.Tensor:
        return (shift * (self.tmean if self.name == "q" else self.bstar)).sum()

    def exact_step(self, d: torch.Tensor):
        """``(step, Phi(incumbent), trial row log-partitions)`` from the packed pairs."""
        if self.L is None:
            self.L = self._partitions(self.y)
            self.counts["incumbent_evaluations"] += 1
        trial = self._partitions(self.y + d)
        self.counts["cached_exact_evaluations"] += 1
        nonlinear = sum((new - old).sum() for new, old in zip(trial, self.L))
        incumbent = sum(rows.sum() for rows in self.L) - self._linear(self.y)
        step, phi = (self.reduce(torch.stack((nonlinear - self._linear(d), incumbent))) / self.N).tolist()
        return step, phi, trial

    # -- Q moment bracket -------------------------------------------------------------------

    def bracket(self, d: torch.Tensor):
        """Q only: ``(linear step, lower, upper, pad)`` of the trial potential, or None if nonfinite."""
        y = self.y + d
        sq = y * y
        if self.order == 4:
            c2, c3, c4 = self.c
            poly = sq * (c2 + y * c3)
            rem = c4 * sq * sq
        else:
            c2, c3, c4, c5, c6 = self.c
            poly = sq * (c2 + y * (c3 + y * (c4 + y * c5)))
            rem = c6 * sq * sq * sq
        extra = poly.clamp_min(0)
        lo = torch.log1p(extra)
        # rem = 0 on zero-range rows: avoid inf * 0 when exp(|y| C) overflows.
        tail = torch.where(rem > 0, torch.exp(y.abs() * self.C) * rem, torch.zeros_like(rem))
        hi = lo + torch.log1p(tail / (1 + extra))
        lin = self.g * d
        drift = self.C * y.abs()  # rounding of the centring (first central moment ~ eps * C)
        sums = self.reduce(torch.stack((lin.sum(), lo.sum(), hi.sum(),
                                        lin.abs().sum() + lo.sum() + hi.sum() + drift.sum()))) / self.N
        lin, lo, hi, magnitude = sums.tolist()
        if not all(math.isfinite(v) for v in (lin, lo, hi, magnitude)):
            return None
        return lin, lo, hi, ROUNDING * magnitude + self.interval_atol

    def _loss_bounds(self):
        """Bracket of the affected rows' mean loss at the incumbent (relative threshold)."""
        if self.loss0 is None:
            return None, None
        if self.phi is not None:
            return self.loss0 + self.phi, self.loss0 + self.phi
        base = self.loss0 + self.lin
        return base + self.inc_lo - self.lin_pad, base + self.inc_hi + self.lin_pad

    # -- decision ---------------------------------------------------------------------------

    def decide(self, x: torch.Tensor, a: float, tau_of: Callable[[Optional[float]], float],
               direct: Callable[[], tuple]) -> Decision:
        """Accept iff the step is certified below ``-tau``; stage it for :meth:`commit`.

        ``x`` is the input column ``[S, T]`` (FP64, scoring device), ``a`` the
        stored-weight displacement of the move, ``tau_of(loss)`` the threshold
        for the affected mean loss (``None`` when unknown), and ``direct()``
        the caller's deployed-projection scorer ``(candidate, step, loss)``.
        """
        d = x * a
        box = None
        if self.name == "q":
            box = self.bracket(d)
            if box is not None:
                lin, lo, hi, pad = box
                lower = lin + lo - self.inc_hi - pad
                upper = lin + hi - self.inc_lo + pad
                self.widths.append(upper - lower)
                loss_lo, loss_hi = self._loss_bounds()
                tau_lo, tau_hi = tau_of(loss_lo), tau_of(loss_hi)
                if upper < -tau_hi:
                    self.counts["interval_accepts"] += 1
                    self._trial = ("interval", d, box, None, None)
                    return Decision(True, "interval", tau_hi, lower, upper)
                if lower >= -tau_lo:
                    self.counts["interval_rejects"] += 1
                    return Decision(False, "interval", tau_lo, lower, upper)
        bounds = {} if box is None else dict(lower=lower, upper=upper)
        if self.pairs:
            step, phi, rows = self.exact_step(d)
            tau = tau_of(None if self.loss0 is None else self.loss0 + phi)
            accepted = math.isfinite(step) and step < -tau
            if accepted:
                self._trial = ("cached_exact", d, box, rows, phi + step)
            return Decision(accepted, "cached_exact", tau, exact=step, **bounds)
        self.counts["direct_evaluations"] += 1
        candidate, step, loss = direct()
        tau = tau_of(loss)
        accepted = math.isfinite(step) and step < -tau
        if accepted:
            self._trial = ("direct", d, box, None, None)
        return Decision(accepted, "direct", tau, exact=step, candidate=candidate, **bounds)

    def commit(self):
        """Move the incumbent to the staged accepted trial."""
        how, d, box, rows, phi = self._trial
        self._trial = None
        self.y = self.y + d
        if box is not None:
            lin, lo, hi, pad = box
            self.lin += lin
            self.lin_pad += pad
            self.inc_lo, self.inc_hi = lo - pad, hi + pad
        elif self.name == "q":
            # No finite bracket for the new incumbent: later brackets cannot decide.
            self.inc_lo, self.inc_hi = -math.inf, math.inf
        self.L = rows
        self.phi = phi
