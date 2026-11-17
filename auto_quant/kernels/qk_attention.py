"""Full-distribution Q/K refinement, with quadratic proposals and exact acceptance.

The legacy logit and teacher-top-k solvers live in qk_refine. Here a block is
one projection output row and a few input columns. Statistics use the CURRENT
student distribution, including the derivative of Q/K RMSNorm. Attention is
query-tiled; every tile contains ALL keys, never teacher-top-k keys. Only
projection vectors and block g/H survive a tile. Rejected candidates never
mutate codes or projection caches.

The statistics block and the acceptance granularity are separate choices:

* ``acceptance="scalar"`` (default): one g/H per block proposes each
  column's move in turn, using the block curvature to account for the moves
  already committed in the block. Every proposed code is then scored exactly,
  as a one-code change of the LATEST committed state, and committed alone
  only on a strict decrease. Every committed update is therefore one code and
  lowers the exact loss.
* ``acceptance="block"``: the whole proposed block is scored once and
  committed together on a decrease of its endpoint. Individual codes in an
  accepted block can raise the loss. A rejected block is split, down to exact
  enumeration of single codes.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

import numpy as np
import torch

from .qk_kl_cache import ChannelCache, pair_bytes
from .qk_refine import (
    DEFAULT_QK_CACHE_MB,
    FULL_QK_OBJECTIVES,
    QK_ACCEPTANCE,
    QKCalibration,
    QKSide,
    project_dense,
    project_side,
    resolve_qk_scoring,
    rotate_half_rope,
)

FULL_OBJECTIVES = FULL_QK_OBJECTIVES


def visible_mask(calib, sequence, head, start, end, *, device, dtype):
    """Boolean visibility + finite additive bias; fully masked queries are invalid.

    A 2D mask is a padding mask [S,T]. A 4D mask is [S or 1,H or 1,T,T],
    with True meaning visible, or a floating additive mask. -inf and the
    source dtype's negative maximum denote masked keys. Causality and the
    sliding window are always enforced, including when an SDPA mask is None.
    """
    T = calib.X.shape[1]
    t = torch.arange(start, end, device=device)[:, None]
    u = torch.arange(T, device=device)[None, :]
    visible = u <= t
    if calib.window is not None:
        visible &= t - u < calib.window
    if calib.valid is not None:
        valid = calib.valid[sequence].to(device=device, dtype=torch.bool)
        visible &= valid[start:end, None] & valid[None, :]
    bias = torch.zeros(end - start, T, device=device, dtype=dtype)
    mask = calib.attention_mask
    if mask is not None:
        if mask.ndim == 2:
            valid = mask[sequence if mask.shape[0] > 1 else 0].to(device=device, dtype=torch.bool)
            visible &= valid[start:end, None] & valid[None, :]
        elif mask.ndim == 4:
            m = mask[sequence if mask.shape[0] > 1 else 0,
                     head if mask.shape[1] > 1 else 0, start:end, :T].to(device)
            if m.dtype == torch.bool:
                visible &= m
            elif m.is_floating_point():
                visible &= torch.isfinite(m) & (m > torch.finfo(m.dtype).min / 2)
                bias = m.to(dtype).masked_fill(~visible, 0)
            else:
                raise ValueError("4D attention masks must be boolean or floating additive masks")
        else:
            raise ValueError("expected a 2D padding mask or 4D attention mask")
    return visible, bias


def masked_log_probs(z, visible):
    """Zero probability on invalid rows, avoiding NaNs from softmax(all -inf)."""
    rows = visible.any(-1)
    masked = z.masked_fill(~visible, -torch.inf)
    masked = torch.where(rows[:, None], masked, torch.zeros_like(masked))
    logp = masked.log_softmax(-1).masked_fill(~visible, -torch.inf)
    return logp, logp.exp(), rows


def exact_row_delta(logp, teacher_p, eta, objective):
    """Exact loss change per row, including row-constant shift invariance.

    Center eta before logsumexp to avoid cancellation for large constant
    offsets. Invalid entries have logp=-inf and eta=0; invalid rows return 0.
    The logsumexp(logp) subtraction also removes normalization roundoff.
    """
    visible = torch.isfinite(logp)
    rows = visible.any(-1)
    lp = torch.where(rows[:, None], logp, torch.zeros_like(logp))
    shift = eta.gather(-1, visible.to(torch.int64).argmax(-1, keepdim=True))
    e = (eta - shift).masked_fill(~visible, 0)
    lse = torch.logsumexp(lp + e, -1) - torch.logsumexp(lp, -1)
    if objective == "attention_kl":
        delta = lse - (teacher_p * e).sum(-1)
    elif objective == "attention_prob_mse":
        p = logp.exp()
        # expm1 retains precision when the proposed probability change is tiny.
        dp = p * torch.expm1(e - lse[:, None])
        # Extreme logits can make 0*inf indeterminate. Recompute those entries.
        if not torch.isfinite(dp).all():
            pp = (lp + e).softmax(-1).masked_fill(~visible, 0)
            dp = pp - p
        delta = ((p - teacher_p) * dp).sum(-1) + 0.5 * dp.square().sum(-1)
    else:
        raise ValueError(objective)
    return torch.where(rows, delta, torch.zeros_like(delta))


@dataclass
class AttentionTile:
    sequence: int
    head: int
    start: int
    end: int
    z: torch.Tensor
    z_teacher: torch.Tensor
    visible: torch.Tensor
    logp: torch.Tensor
    p: torch.Tensor
    teacher_logp: torch.Tensor
    teacher_p: torch.Tensor
    rows: torch.Tensor


def attention_tiles(q, k, q_teacher, k_teacher, calib, *, tile=32, heads=None, precise=True):
    """Head-major [H,S,T,h] vectors; logits in projection precision.

    Acceptance probabilities and reductions use FP64 (on CPU for MPS, which
    does not support FP64). Proposal statistics use solver dtype.
    This precision choice is shared by both objectives and recorded.
    """
    Hq, S, T, h = q.shape
    rep = Hq // k.shape[0]
    scale = h ** -0.5 if calib.scaling is None else float(calib.scaling)
    score_dtype = torch.float64 if precise else q.dtype
    score_device = torch.device("cpu") if precise and q.device.type == "mps" else q.device
    for head in range(Hq) if heads is None else heads:
        kh = head // rep
        for s in range(S):
            for start in range(0, T, tile):
                end = min(start + tile, T)
                visible, bias = visible_mask(calib, s, head, start, end, device=q.device, dtype=q.dtype)
                z = (q[head, s, start:end] @ k[kh, s].T) * scale + bias
                zt = (q_teacher[head, s, start:end] @ k_teacher[kh, s].T) * scale + bias
                visible = visible.to(score_device)
                lp, p, rows = masked_log_probs(z.to(score_device).to(score_dtype), visible)
                lt, pt, _ = masked_log_probs(zt.to(score_device).to(score_dtype), visible)
                yield AttentionTile(s, head, start, end, z, zt, visible, lp, p, lt, pt, rows)


def attention_metrics(q, k, q_teacher, k_teacher, calib, *, tile=32, reduce=None):
    """Sums and denominators, not means of unequally sized windows/heads."""
    dtype = torch.float64
    score_device = torch.device("cpu") if q.device.type == "mps" else q.device
    sums = torch.zeros(5, device=score_device, dtype=dtype)
    for t in attention_tiles(q, k, q_teacher, k_teacher, calib, tile=tile):
        dlog = (t.teacher_logp - t.logp).masked_fill(~t.visible, 0)
        sums[0] += (t.teacher_p * dlog).sum()
        sums[1] += 0.5 * (t.p - t.teacher_p).square().sum()
        sums[2] += (t.z.to(score_device).to(dtype) - t.z_teacher.to(score_device).to(dtype)).square().masked_fill(~t.visible, 0).sum()
        sums[3] += t.rows.sum()
        sums[4] += t.visible.sum()
    if reduce is not None:
        sums = reduce(sums)
    kl, mse, logit, rows, pairs = sums.tolist()
    if rows <= 0:
        raise ValueError("attention calibration has no valid query/head rows")
    return dict(attention_kl=kl / rows, attention_prob_mse=mse / rows,
                logit_mse=logit / pairs, rows=int(rows), pairs=int(pairs))


class AttentionState:
    """Current projections plus a disposable block proposal workspace."""

    def __init__(self, q, k, calib, objective, *, dtype=torch.float32, tile=32, reduce=None):
        self.sides = {"q": q, "k": k}
        self.calib, self.objective, self.dtype, self.tile = calib, objective, dtype, tile
        self.reduce = reduce
        self.X = calib.X.to(dtype)
        self.q_teacher = calib.q_ref.permute(2, 0, 1, 3).to(dtype)
        self.k_teacher = calib.k_ref.permute(2, 0, 1, 3).to(dtype)
        self.y, self.raw = {}, {}
        self._stale = set()  # (side, head) whose codes changed since its projection was computed
        self.refresh()
        self.initial = self.metrics()
        if not all(math.isfinite(self.initial[key]) for key in FULL_OBJECTIVES):
            raise ValueError("nonfinite starting attention distribution/loss")
        self.rows = self.initial["rows"]

    def summed(self, value):
        return value if self.reduce is None else self.reduce(value)

    def refresh(self):
        for name, side in self.sides.items():
            self.y[name], self.raw[name] = project_side(side, self.X, self.calib.cos, self.calib.sin, self.dtype)
        self._stale.clear()

    def sync(self):
        """Recompute the projections of heads whose codes were staged by :meth:`stage`."""
        while self._stale:
            name, head = self._stale.pop()
            row = head * self.sides[name].head_dim
            y, raw = self.candidate(name, row, [], self.sides[name].W_int.new_zeros(0))
            self.y[name][head].copy_(y)
            self.raw[name][head].copy_(raw)

    def metrics(self):
        self.sync()
        return attention_metrics(self.y["q"], self.y["k"], self.q_teacher, self.k_teacher,
                                 self.calib, tile=self.tile, reduce=self.reduce)

    def heads(self, name, row):
        head = row // self.sides[name].head_dim
        rep = self.sides["q"].n_heads // self.sides["k"].n_heads
        return [head] if name == "q" else range(head * rep, (head + 1) * rep)

    def tiles(self, name, row, *, precise=True):
        self.sync()
        return attention_tiles(self.y["q"], self.y["k"], self.q_teacher, self.k_teacher,
                               self.calib, tile=self.tile, heads=self.heads(name, row), precise=precise)

    def direction(self, name, row):
        """d(norm+RoPE)/d(raw_i), including the RMS denominator derivative."""
        self.sync()
        side = self.sides[name]
        head, i = divmod(row, side.head_dim)
        raw = self.raw[name][head]
        e = torch.zeros_like(raw)
        e[..., i] = 1
        if side.norm_weight is not None:
            inv = torch.rsqrt(raw.square().mean(-1, keepdim=True) + side.norm_eps)
            e = (e * inv - raw * raw[..., i:i+1] * inv.pow(3) / side.head_dim)
            e *= side.norm_weight.to(self.dtype)
        return rotate_half_rope(e.unsqueeze(2), self.calib.cos, self.calib.sin).squeeze(2)

    def statistics(self, name, row, columns):
        side = self.sides[name]
        head = row // side.head_dim
        direction = self.direction(name, row)
        B = len(columns)
        g = self.X.new_zeros(B)
        H = self.X.new_zeros(B, B)
        scale = side.head_dim ** -0.5 if self.calib.scaling is None else self.calib.scaling
        rep = self.sides["q"].n_heads // self.sides["k"].n_heads
        for t in self.tiles(name, row, precise=False):
            s, lo, hi = t.sequence, t.start, t.end
            p, pt = t.p.to(self.dtype), t.teacher_p.to(self.dtype)
            if name == "q":
                base = (direction[s, lo:hi] @ self.y["k"][head // rep, s].T) * scale
                features = self.X[s, lo:hi, columns]
                centered = base - (p * base).sum(-1, keepdim=True)
                if self.objective == "attention_kl":
                    residual = ((p - pt) * base).sum(-1)
                    curvature = (p * centered.square()).sum(-1)
                else:
                    j = p * centered
                    residual = ((p - pt) * j).sum(-1)
                    curvature = j.square().sum(-1)
                g += features.T @ residual
                H += features.T @ (curvature[:, None] * features)
                continue
            else:
                base = (self.y["q"][t.head, s, lo:hi] @ direction[s].T) * scale
                features = self.X[s, :, columns]
                f = base[..., None] * features[None, :, :]
            centered = f - (p[..., None] * f).sum(1, keepdim=True)
            if self.objective == "attention_kl":
                g += torch.einsum("tu,tub->b", p - pt, f)
                H += torch.einsum("tu,tub,tuc->bc", p, centered, centered)
            else:
                j = p[..., None] * centered
                g += torch.einsum("tu,tub->b", p - pt, j)
                H += torch.einsum("tub,tuc->bc", j, j)
        return self.summed(g) / self.rows, self.summed(H) / self.rows

    def candidate(self, name, row, columns, new_codes):
        """Recompute a staged HEAD from its actual stored weights, including norm.

        The matrix multiply is from scratch to avoid accumulated cache drift.
        storage_dtype models the saved checkpoint's weight rounding exactly.
        """
        side = self.sides[name]
        head, i = divmod(row, side.head_dim)
        sl = slice(head * side.head_dim, (head + 1) * side.head_dim)
        codes = side.W_int[sl].to(self.dtype).clone()
        codes[i, columns] = new_codes.to(self.dtype)
        weight = (codes - side.zero[sl].to(self.dtype)) * side.scale[sl].to(self.dtype)
        if side.storage_dtype is not None:
            weight = weight.to(side.storage_dtype).to(self.dtype)
        bias = None if side.bias is None else side.bias[sl]
        y, raw = project_dense(self.X, weight, bias, 1, side.head_dim, self.calib.cos,
                               self.calib.sin, self.dtype, norm_weight=side.norm_weight, norm_eps=side.norm_eps)
        return y[0], raw[0]

    def delta(self, name, row, candidate):
        head = row // self.sides[name].head_dim
        scale = self.sides[name].head_dim ** -0.5 if self.calib.scaling is None else self.calib.scaling
        rep = self.sides["q"].n_heads // self.sides["k"].n_heads
        score_dtype = torch.float64
        score_device = torch.device("cpu") if self.X.device.type == "mps" else self.X.device
        delta = torch.zeros((), device=score_device, dtype=score_dtype)
        for t in self.tiles(name, row):
            s, lo, hi = t.sequence, t.start, t.end
            # Difference of recomputed logits, not the linearized f @ step.
            if name == "q":
                new = candidate[s, lo:hi] @ self.y["k"][head // rep, s].T
            else:
                new = self.y["q"][t.head, s, lo:hi] @ candidate[s].T
            # Include finite attention bias in both rounded logits, as the forward does.
            _, bias = visible_mask(self.calib, s, t.head, lo, hi, device=self.X.device, dtype=self.dtype)
            eta = (new * scale + bias).to(score_device).to(score_dtype) - t.z.to(score_device).to(score_dtype)
            delta += exact_row_delta(t.logp, t.teacher_p, eta, self.objective).sum()
        return float(self.summed(delta) / self.rows)

    def commit(self, name, row, columns, codes, candidate):
        """Write codes and the head's projection (computed from ALL current codes of the head)."""
        self.sides[name].W_int[row, columns] = codes.to(self.sides[name].W_int.dtype)
        head = row // self.sides[name].head_dim
        self.y[name][head].copy_(candidate[0])
        self.raw[name][head].copy_(candidate[1])
        self._stale.discard((name, head))

    def stage(self, name, row, columns, codes):
        """Write codes now; recompute the head's projection when it is next read."""
        self.sides[name].W_int[row, columns] = codes.to(self.sides[name].W_int.dtype)
        self._stale.add((name, row // self.sides[name].head_dim))

    def stored_step(self, name, row, col, old, new):
        """Change of the saved weight (storage-dtype rounding included) for a code change."""
        side = self.sides[name]
        codes = torch.cat((old.reshape(1), new.reshape(1))).to(self.dtype)
        weight = (codes - side.zero[row, col].to(self.dtype)) * side.scale[row, col].to(self.dtype)
        if side.storage_dtype is not None:
            weight = weight.to(side.storage_dtype).to(self.dtype)
        before, after = weight.tolist()
        return after - before

    def affected_loss(self, name, row):
        """Objective of the rows a change of ``row`` affects, on the global mean scale (FP64)."""
        score_device = torch.device("cpu") if self.X.device.type == "mps" else self.X.device
        total = torch.zeros((), device=score_device, dtype=torch.float64)
        for t in self.tiles(name, row):
            if self.objective == "attention_kl":
                total += (t.teacher_p * (t.teacher_logp - t.logp).masked_fill(~t.visible, 0)).sum()
            else:
                total += 0.5 * (t.p - t.teacher_p).square().sum()
        return float(self.summed(total) / self.rows)


def proxy_summary(records, near_zero):
    """Signed comparison excludes deltas below the stated absolute threshold."""
    result = {"near_zero_absolute_mean_loss_delta": near_zero}
    for kind in ("single", "block"):
        items = [r for r in records if r["kind"] == kind]
        # Bracket-only decisions (cached Q scoring) have no exact delta to compare.
        bracket_only = sum(r.get("decided_by") == "interval" for r in items)
        finite = [r for r in items if math.isfinite(r["predicted"]) and math.isfinite(r["exact"])]
        active = [r for r in finite if abs(r["exact"]) > near_zero and abs(r["predicted"]) > near_zero]
        errors = np.array([abs(r["predicted"] - r["exact"]) for r in finite])
        relative = [abs(r["predicted"] - r["exact"]) / abs(r["exact"])
                    for r in finite if abs(r["exact"]) > near_zero]
        percentiles = lambda a: dict(zip(("p50", "p90", "p99", "max"),
                                        np.percentile(a, [50, 90, 99, 100]).tolist())) if len(a) else {}
        result[kind] = dict(count=len(items), bracket_only=bracket_only,
                            nonfinite=len(items) - len(finite) - bracket_only,
                            sign_compared=len(active),
                            sign_disagreements=sum((r["predicted"] < 0) != (r["exact"] < 0) for r in active),
                            near_zero_excluded=len(finite) - len(active),
                            absolute_error=percentiles(errors), relative_error=percentiles(relative))
    return result


@torch.no_grad()
def refine_attention(q: QKSide, k: QKSide, calib: QKCalibration, *, objective, min_int, max_int,
                     radius, rounds, block=16, dtype=torch.float32, tile=32, max_displacement=None,
                     proposal_budget=0, exact_budget=0, proposal_seed=0, diagnostic_limit=0,
                     near_zero=1e-10, accept_atol=1e-12, trace=None, mem_probe=None, callback=None,
                     reduce=None, guard=None, acceptance="scalar", scoring=None, q_moment_order=None,
                     min_gain_eps=0.0, cache_mb=DEFAULT_QK_CACHE_MB, interval_atol=0.0):
    """Budgeted same-row coordinate descent with block statistics and exact acceptance.

    acceptance: ``"scalar"`` verifies and commits every proposed code alone
    against the latest committed state (strict descent at every committed
    code); ``"block"`` accepts a whole proposed block on one endpoint check,
    with exact scalar fallback (see the module docstring).
    block: columns sharing one g/H (statistics granularity in both modes).
    proposal_budget: root blocks per side/round (0 = full sweep); a seeded
    uniform schedule gives both objectives identical opportunities.
    exact_budget: maximum exact candidate verifications per side/round (0 =
    unlimited), including rejected proposals, scalar fallback and diagnostics.
    max_displacement: distance from starting codes, default radius*rounds.
    Block mode: single-column blocks enumerate all legal moves, a truncated
    enumeration never commits, and blocks without a useful proposal also fall
    back to scalar search. Scalar mode verifies only proposed moves; columns
    whose model predicts no decrease are not evaluated, and ``diagnostic_limit``
    is unused because every proposal is already an exact one-code observation.

    Minimum decrease: a code (scalar) or block update is accepted only when
    ``loss_before - loss_after > tau`` with
    ``tau = max(accept_atol, min_gain_eps * L_A / D_A)``, as in ReQuant's
    ``min_gain_eps * L_row / d_in``. ``L_A`` is the current mean loss
    (global ``N``) of the affected rows: one query head for Q, every query
    head sharing the KV head for K; ``D_A = head_dim * in_features``.
    ``min_gain_eps=0`` (default) keeps the absolute threshold ``accept_atol``
    and skips the ``L_A`` bookkeeping. Equality rejects.

    scoring (scalar acceptance + ``attention_kl``; see :mod:`qk_kl_cache`):
    ``"cached"`` (default there) anchors each statistics block's channel at
    the committed state. K moves are scored exactly from the cached
    probabilities and logit directions of every visible pair; Q moves are
    decided by a central-moment bracket of order ``q_moment_order`` (4, or
    6) and scored exactly only when it straddles ``-tau``. Channels with
    Q/K RMSNorm, and pair caches above ``cache_mb`` MiB, use the direct
    scorer (``scoring="direct"``: recompute the candidate projection and all
    of its logits for every proposal). ``interval_atol`` widens every
    bracket by an absolute allowance (mean-loss units) on top of the FP64
    rounding allowance.
    """
    if objective not in FULL_OBJECTIVES:
        raise ValueError(objective)
    if acceptance not in QK_ACCEPTANCE:
        raise ValueError(f"unknown acceptance {acceptance!r}; expected one of {QK_ACCEPTANCE}")
    scoring, q_moment_order = resolve_qk_scoring(objective, acceptance, scoring, q_moment_order)
    rho = float(min_gain_eps)
    if not (math.isfinite(rho) and rho >= 0):
        raise ValueError(f"min_gain_eps must be finite and >= 0; got {min_gain_eps}")
    if not cache_mb > 0 or not interval_atol >= 0:
        raise ValueError("cache_mb must be positive and interval_atol nonnegative")
    if min(radius, rounds, block, tile) < 1 or min(proposal_budget, exact_budget, diagnostic_limit) < 0:
        raise ValueError("positive radius/rounds/block/tile and nonnegative budgets required")
    if near_zero <= 0 or accept_atol < 0:
        raise ValueError("near_zero must be positive and accept_atol nonnegative")
    displacement = radius * rounds if max_displacement is None else max_displacement
    if displacement < 0:
        raise ValueError("max_displacement must be nonnegative")
    device = calib.X.device
    score_device = torch.device("cpu") if device.type == "mps" else device
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()
    sync()
    started = time.perf_counter()
    state = AttentionState(q, k, calib, objective, dtype=dtype, tile=tile, reduce=reduce)
    sync()
    prepared = time.perf_counter() - started
    anchors = {name: side.W_int.detach().cpu().clone() for name, side in state.sides.items()}
    diagnostics, history = [], []
    counts = dict(rejected_blocks=0, accepted_blocks=0, scalar_enumerations=0, exact_evaluations=0,
                  root_weight_coordinates=0,
                  budget_skipped_scalar_enumerations=0,
                  attempted_root_blocks=0, budget_exhaustions=0, no_op_blocks=0,
                  statistics_blocks=0, accepted_scalar_commits=0, rejected_scalar_proposals=0,
                  scalar_no_proposal=0)
    probe_count = 0
    # Committed updates of kept sweeps: their count, codes, largest size and
    # deltas. A delta is exact, or (cached Q) only certified by a bracket.
    committed = dict(updates=0, codes=0, max_codes_per_update=0, exact_delta_sum=0.0, max_exact_delta=None,
                     interval_updates=0, interval_delta_lower_sum=0.0, interval_delta_upper_sum=0.0,
                     max_certified_delta=None)
    rolled_back_sweeps = 0
    cache_stats = dict(builds={"q": 0, "k": 0}, pair_cache_builds={"q": 0, "k": 0}, fallbacks={},
                       interval_accepts=0, interval_rejects=0, cached_exact_evaluations=0,
                       incumbent_evaluations=0, logsumexp_evaluations=0, direct_evaluations=0,
                       max_pair_cache_mb=0.0, interval_width=dict(count=0, sum=0.0, max=0.0),
                       build_seconds={"q": 0.0, "k": 0.0}, score_seconds={"q": 0.0, "k": 0.0})
    width = {name: side.head_dim * side.W_int.shape[1] for name, side in (("q", q), ("k", k))}

    def threshold(name, loss):
        """tau for the affected rows' current mean loss (``None``: unknown or unused)."""
        if not rho or loss is None:
            return accept_atol
        return max(accept_atol, rho * loss / width[name])

    def record(kind, name, row, columns, predicted, exact, accepted=False, source="proposal", offsets=None,
               **extra):
        item = dict(kind=kind, side=name, row=row, columns=list(columns), predicted=float(predicted),
                    exact=math.nan if exact is None else float(exact), accepted=accepted, source=source,
                    code_offsets=None if offsets is None else [int(m) for m in offsets], **extra)
        diagnostics.append(item)
        if trace is not None:
            trace.append(item)
        return item

    for round_idx in range(rounds):
        rd = {"round": round_idx + 1}
        for name, side in state.sides.items():
            remaining = exact_budget or math.inf
            before = side.W_int.clone() if guard is not None else None
            moved, predicted_total = 0, 0.0
            sweep = dict(updates=0, codes=0, max_codes=0, exact=0.0, max_exact=-math.inf, interval_updates=0,
                         interval_lo=0.0, interval_hi=0.0, max_certified=-math.inf)
            loss = None  # direct scoring with min_gain_eps: exact mean loss of the affected rows

            def legal(code, anchor):
                lo = max(min_int - code, -radius, anchor - displacement - code)
                hi = min(max_int - code, radius, anchor + displacement - code)
                # Zero wins ties, and it is always a candidate.
                return sorted(range(lo, hi + 1), key=lambda m: (abs(m), m))

            def verify(row, columns, codes):
                nonlocal remaining
                if remaining <= 0:
                    return None
                remaining -= 1
                counts["exact_evaluations"] += 1
                candidate = state.candidate(name, row, columns, codes)
                delta = state.delta(name, row, candidate[0])
                if mem_probe is not None:
                    mem_probe()
                return candidate, delta

            def commit(row, columns, codes, candidate, exact, predicted, n_codes, bounds=None):
                """Commit codes; ``exact`` is the exact delta, or None with certified ``bounds``."""
                nonlocal moved, predicted_total, loss
                if candidate is None:
                    state.stage(name, row, columns, codes)
                else:
                    state.commit(name, row, columns, codes, candidate)
                moved += n_codes
                predicted_total += predicted
                sweep["updates"] += 1
                sweep["codes"] += n_codes
                sweep["max_codes"] = max(sweep["max_codes"], n_codes)
                if exact is not None:
                    sweep["exact"] += exact
                    sweep["max_exact"] = max(sweep["max_exact"], exact)
                    sweep["max_certified"] = max(sweep["max_certified"], exact)
                    if loss is not None:
                        loss += exact
                else:
                    sweep["interval_updates"] += 1
                    sweep["interval_lo"] += bounds[0]
                    sweep["interval_hi"] += bounds[1]
                    sweep["max_certified"] = max(sweep["max_certified"], bounds[1])

            def block_model(row, columns):
                """Block g/H at the committed state, starting codes, scales and legal moves."""
                counts["statistics_blocks"] += 1
                gt, Ht = state.statistics(name, row, columns)
                original = side.W_int[row, columns].clone()
                B = len(columns)
                # One accelerator-to-host transfer per block; no per-coordinate
                # GPU scalar reads while scanning legal codes and updating g.
                payload = torch.cat((gt, Ht.flatten(), original.to(dtype), side.scale[row, columns].to(dtype)))
                host = payload.cpu().double().numpy()
                g, H = host[:B], host[B:B+B*B].reshape(B, B)
                original_host, scales = host[B+B*B:B+B*B+B], host[-B:]
                legal_moves = [legal(int(original_host[j]), int(anchors[name][row, col])) for j, col in enumerate(columns)]
                return g, H, original, scales, legal_moves

            def make_cache(row):
                """Anchor of ``row`` at the committed state, or None for direct scoring."""
                if scoring != "cached":
                    return None
                if side.norm_weight is not None:
                    cache_stats["fallbacks"]["rmsnorm"] = cache_stats["fallbacks"].get("rmsnorm", 0) + 1
                    return None
                keep = pair_bytes(state, name, row) <= cache_mb * 2**20
                if reduce is not None:  # every rank must take the same route
                    keep = float(state.summed(torch.tensor(float(not keep), dtype=torch.float64,
                                                          device=score_device))) == 0
                if not keep and name == "k":
                    cache_stats["fallbacks"]["memory"] = cache_stats["fallbacks"].get("memory", 0) + 1
                    return None
                begin = time.perf_counter()
                cache = ChannelCache(state, name, row, order=q_moment_order, keep_pairs=keep,
                                     need_loss=bool(rho), interval_atol=interval_atol)
                cache_stats["build_seconds"][name] += time.perf_counter() - begin
                cache_stats["builds"][name] += 1
                if keep and not cache.pairs:
                    cache_stats["fallbacks"]["underflow"] = cache_stats["fallbacks"].get("underflow", 0) + 1
                    if name == "k":
                        return None
                elif not keep:
                    cache_stats["fallbacks"]["memory_q_pairs"] = cache_stats["fallbacks"].get("memory_q_pairs", 0) + 1
                if cache.pairs:
                    cache_stats["pair_cache_builds"][name] += 1
                    cache_stats["max_pair_cache_mb"] = max(cache_stats["max_pair_cache_mb"], cache.pair_bytes / 2**20)
                return cache

            def close_cache(cache):
                if cache is None:
                    return
                for key, value in cache.counts.items():
                    cache_stats[key] += value
                widths = cache_stats["interval_width"]
                for w in cache.widths:
                    widths["count"] += 1
                    widths["sum"] += w
                    widths["max"] = max(widths["max"], w)

            def solve_scalar(row, columns):
                """Scalar acceptance: block statistics propose, each code is verified alone."""
                nonlocal remaining, loss
                if remaining <= 0:
                    return
                g, H, original, scales, legal_moves = block_model(row, columns)
                # Anchored lazily, at the first proposal: blocks without one cost nothing more.
                cache, anchored, xcols = None, False, None
                loss = None
                work = g.copy()  # block gradient at the latest committed state
                try:
                    for j, col in enumerate(columns):
                        best_m, best_score = 0, 0.0
                        for m in legal_moves[j]:
                            a = m * scales[j]
                            score = a * work[j] + 0.5 * a * a * H[j, j]
                            if math.isfinite(score) and score < best_score:
                                best_m, best_score = m, score
                        if not best_m:
                            counts["scalar_no_proposal"] += 1
                            continue
                        if remaining <= 0:
                            return  # verification budget exhausted; every commit so far was verified alone
                        # No earlier commit in this block touched this column, so
                        # its committed code is still original[j].
                        codes = original[j:j+1] + best_m
                        if not anchored:
                            anchored = True
                            cache = make_cache(row)
                            if cache is not None:
                                xcols = state.X[:, :, columns].to(cache.device).to(torch.float64)
                            elif rho:
                                loss = state.affected_loss(name, row)
                        if cache is None:
                            candidate, exact = verify(row, [col], codes)
                            tau = threshold(name, loss)
                            accepted = math.isfinite(exact) and exact < -tau
                            record("single", name, row, [col], best_score, exact, accepted, source="scalar_commit",
                                   offsets=[best_m], decided_by="direct", tau=tau)
                            if accepted:
                                commit(row, [col], codes, candidate, exact, best_score, 1)
                        else:
                            remaining -= 1

                            def direct():
                                counts["exact_evaluations"] += 1
                                candidate = state.candidate(name, row, [col], codes)
                                step = state.delta(name, row, candidate[0])
                                if mem_probe is not None:
                                    mem_probe()
                                return candidate, step, state.affected_loss(name, row) if rho else None

                            begin = time.perf_counter()
                            a = state.stored_step(name, row, col, original[j], codes)
                            decision = cache.decide(xcols[:, :, j], a, lambda value: threshold(name, value), direct)
                            cache_stats["score_seconds"][name] += time.perf_counter() - begin
                            accepted = decision.accepted
                            record("single", name, row, [col], best_score, decision.exact, accepted,
                                   source="scalar_commit", offsets=[best_m], decided_by=decision.decided_by,
                                   tau=decision.tau, interval=None if decision.lower is None
                                   else [decision.lower, decision.upper])
                            if accepted:
                                cache.commit()
                                commit(row, [col], codes, decision.candidate, decision.exact, best_score, 1,
                                       bounds=(decision.lower, decision.upper))
                        if accepted:
                            counts["accepted_scalar_commits"] += 1
                            work += best_m * scales[j] * H[:, j]
                        else:
                            counts["rejected_scalar_proposals"] += 1
                finally:
                    close_cache(cache)

            def solve(row, columns):
                nonlocal probe_count
                if remaining <= 0:
                    return
                g, H, original, scales, legal_moves = block_model(row, columns)
                if len(columns) == 1:
                    moves = [m for m in legal_moves[0] if m]
                    if len(moves) > remaining:
                        counts["budget_skipped_scalar_enumerations"] += 1
                        return  # never commit a partial scalar enumeration
                    counts["scalar_enumerations"] += 1
                    best, best_delta, best_code, best_prediction = None, -threshold(name, loss), None, 0.0
                    best_record = None
                    for m in moves:
                        a = m * scales[0]
                        predicted = a * g[0] + 0.5 * a * a * H[0, 0]
                        codes = original + m
                        candidate, exact = verify(row, columns, codes)
                        item = record("single", name, row, columns, predicted, exact, source="enumeration", offsets=[m])
                        if math.isfinite(exact) and exact < best_delta:
                            best, best_delta, best_code, best_prediction = candidate, exact, codes, predicted
                            best_record = item
                    if best is not None:
                        commit(row, columns, best_code, best, best_delta, best_prediction, 1)
                        best_record["accepted"] = True
                    return
                work = g.copy()
                offsets = np.zeros(len(columns), dtype=np.int64)
                predicted = 0.0
                for j, col in enumerate(columns):
                    best_m, best_score = 0, 0.0
                    for m in legal_moves[j]:
                        a = m * scales[j]
                        score = a * work[j] + 0.5 * a * a * H[j, j]
                        if math.isfinite(score) and score < best_score:
                            best_m, best_score = m, score
                    offsets[j] = best_m
                    a = best_m * scales[j]
                    predicted += best_score
                    work += a * H[:, j]
                nonzero = np.flatnonzero(offsets)
                # Independent one-code probes quantify the local model away from
                # fallback-only (rejection-biased) samples. They do not commit.
                for j in nonzero:
                    if probe_count >= diagnostic_limit or remaining <= 1:
                        break
                    col = columns[j]
                    a = offsets[j] * scales[j]
                    pred = a * g[j] + 0.5 * a * a * H[j, j]
                    _, exact = verify(row, [col], original[j:j+1] + int(offsets[j]))
                    record("single", name, row, [col], pred, exact, source="probe", offsets=[offsets[j]])
                    probe_count += 1
                if len(nonzero):
                    codes = original + torch.as_tensor(offsets, device=device, dtype=original.dtype)
                    checked = verify(row, columns, codes)
                    if checked is None:
                        return
                    candidate, exact = checked
                    tau = threshold(name, loss)
                    accepted = math.isfinite(exact) and exact < -tau
                    record("block", name, row, columns, predicted, exact, accepted, offsets=offsets, tau=tau)
                    if accepted:
                        commit(row, columns, codes, candidate, exact, predicted, len(nonzero))
                        counts["accepted_blocks"] += 1
                        return
                    counts["rejected_blocks"] += 1
                else:
                    counts["no_op_blocks"] += 1
                # All failed proposal state is local. Rebuild statistics from the
                # committed projections after each smaller successful block.
                midpoint = len(columns) // 2
                solve(row, columns[:midpoint])
                solve(row, columns[midpoint:])

            d = side.W_int.shape[1]
            n_colblocks = (d + block - 1) // block
            total = side.W_int.shape[0] * n_colblocks
            schedule = range(total)
            if proposal_budget and proposal_budget < total:
                rng = random.Random(proposal_seed + 2 * round_idx + (name == "k"))
                schedule = rng.sample(range(total), proposal_budget)
            for idx in schedule:
                if remaining <= 0:
                    counts["budget_exhaustions"] += 1
                    break
                row, column_block = divmod(idx, n_colblocks)
                columns = list(range(column_block * block, min((column_block + 1) * block, d)))
                counts["attempted_root_blocks"] += 1
                counts["root_weight_coordinates"] += len(columns)
                if acceptance == "scalar":
                    solve_scalar(row, columns)
                else:
                    loss = state.affected_loss(name, row) if rho else None
                    solve(row, columns)
                if callback is not None:
                    state.sync()
                    callback.state = (state.y["q"], state.y["k"])
                    callback("row", name, row)
            state.sync()
            if guard is not None and moved and not guard(name):
                side.W_int.copy_(before)
                state.refresh()
                rd[name + "_rejected"] = True
                rolled_back_sweeps += 1
                moved, predicted_total = 0, 0.0
                rd[name + "_exact_dF"] = 0.0
            else:
                committed["updates"] += sweep["updates"]
                committed["codes"] += sweep["codes"]
                committed["max_codes_per_update"] = max(committed["max_codes_per_update"], sweep["max_codes"])
                committed["exact_delta_sum"] += sweep["exact"]
                committed["interval_updates"] += sweep["interval_updates"]
                committed["interval_delta_lower_sum"] += sweep["interval_lo"]
                committed["interval_delta_upper_sum"] += sweep["interval_hi"]
                for key, value in (("max_exact_delta", sweep["max_exact"]), ("max_certified_delta", sweep["max_certified"])):
                    if value > -math.inf:
                        committed[key] = value if committed[key] is None else max(committed[key], value)
                rd[name + "_exact_dF"] = sweep["exact"]
                if sweep["interval_updates"]:
                    rd[name + "_interval_dF"] = [sweep["interval_lo"], sweep["interval_hi"]]
            rd[name + "_moves"] = int(moved)
            rd[name + "_pred_dF"] = predicted_total
            if callback is not None:
                callback.state = (state.y["q"], state.y["k"])
                callback("sweep", name, -1)
        history.append(rd)
        if not proposal_budget and not rd["q_moves"] and not rd["k_moves"]:
            break
    final = state.metrics()
    code_changes = {}
    for name, side in state.sides.items():
        displacement_codes = side.W_int.detach().cpu() - anchors[name]
        code_changes[name] = dict(changed=int(torch.count_nonzero(displacement_codes)), total=side.W_int.numel(),
                                  max_displacement=int(displacement_codes.abs().max()))
    sync()
    elapsed = time.perf_counter() - started
    # Every kept commit was a certified decrease of the latest committed state,
    # so the committed deltas add up to the end-to-end change: exactly for
    # exactly scored commits, within the brackets for bracket-only ones (up to
    # roundoff, and to the projection-dtype rounding of the final metrics).
    lo_sum, hi_sum = committed["interval_delta_lower_sum"], committed["interval_delta_upper_sum"]
    committed["accounting_error"] = ((final[objective] - state.initial[objective])
                                     - committed["exact_delta_sum"] - 0.5 * (lo_sum + hi_sum))
    committed["accounting_tolerance"] = 0.5 * (hi_sum - lo_sum)
    cache_stats["interval_width"]["mean"] = (cache_stats["interval_width"]["sum"] / cache_stats["interval_width"]["count"]
                                             if cache_stats["interval_width"]["count"] else None)
    return dict(objective=objective, acceptance=acceptance, scoring=scoring, q_moment_order=q_moment_order,
                min_gain_eps=rho, accept_atol=accept_atol, cache=cache_stats if scoring == "cached" else None,
                commit_granularity="one code per commit" if acceptance == "scalar" else "proposed block per commit",
                committed_updates=committed, rolled_back_sweeps=rolled_back_sweeps,
                strict_descent_every_code=bool(committed["max_codes_per_update"] <= 1 and rolled_back_sweeps == 0),
                rounds=history, timers={"prepare": prepared, "solve_and_verify": elapsed-prepared,
                                        "cache_build": sum(cache_stats["build_seconds"].values()),
                                        "cache_score": sum(cache_stats["score_seconds"].values())},
                objective_before=state.initial[objective], objective_after=final[objective],
                initial_metrics=state.initial, final_metrics=final, counts=counts,
                max_displacement=displacement,
                code_changes=code_changes,
                acceptance_probability_dtype="float64 on CPU" if device.type == "mps" else "float64",
                proxy_accuracy=proxy_summary(diagnostics, near_zero), proposal_diagnostics=diagnostics)
