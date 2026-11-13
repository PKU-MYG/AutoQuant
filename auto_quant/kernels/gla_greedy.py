"""Parallel greedy integer-code descent of independent quadratic rows (ReQuant ``parallel_greedy``), on device.

The problem is one output channel of a GLA side (:mod:`auto_quant.kernels.gla_readout`). Each row ``p`` has:

* codes on the level grid ``lv = code - min_int`` in ``0..LV-1``;
* stored weights ``grid[p, j, level]``;
* a linear term ``G[p]``;
* a curvature matrix ``Hm[h_index[p]]``. Its transpose is passed as ``HT``, ``HT[w, j] = Hm[w, :, j]``.

Moving column ``j`` by ``s`` in ``ksteps`` (``-R..-1, 1..R``) displaces the stored weight by
``a = grid[p, j, lv + s] - grid[p, j, lv]``. It changes the objective by ``dL = a^2 H_jj - 2 a G_j`` (Eq. 4).
Columns with ``H_jj <= 0`` and moves off the grid are not moves. A row whose best ``dL`` is not finite has
no move and retires.

Every step takes each active row's best move: the first minimum of ``dL``, columns first and then
``ksteps``. The move is accepted when ``dL < -tau`` and updates ``G <- G - a Hm[:, j]`` (Eq. 7). A row whose
best move is rejected retires. A channel takes at most ``budget`` steps.

Rows never interact, so no row's moves depend on another's. Row ``p`` moves at steps ``1..m_p`` and then
retires or reaches the budget. Running all rows step by step and running each row on its own take the same
decisions, and the channel takes ``max_p m_p`` steps. Two backends implement the solve, with identical
float64 arithmetic:

* ``"torch"``: all rows step together. There is one host synchronization per ``STEP_BLOCK`` steps (a step
  without moves ends the solve) instead of one per step. It runs on any device that supports float64; the
  caller moves the problem off MPS.
* ``"triton"`` (CUDA): one kernel launch per channel. Each program runs one row's whole descent, so no
  step needs the host.

Both match the step-synchronous NumPy loop of commit ``a86208a`` exactly:

* every product and difference is rounded on its own (the Triton kernel is compiled without FMA
  contraction);
* ties go to the smallest flat index (column, then candidate);
* the move tables evaluate ``a = new - cur``, ``a * a * H_jj`` and ``2 a`` in the same order.

``auto`` uses Triton when it can and otherwise falls back to torch. The first channel of each problem shape
runs both backends and compares every output bit for bit; a mismatch or a compile error falls back to torch
with a warning (``strict`` raises instead).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

try:  # Triton ships with PyTorch's Linux CUDA wheels; elsewhere the torch backend runs.
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - environments without Triton (CPU-only, macOS)
    triton = None
    tl = None

FP64 = torch.float64
GREEDY_BACKENDS = ("auto", "triton", "torch")
#: Steps the torch backend runs between two host checks for a step without moves.
STEP_BLOCK = 32
#: Elements of one move table (``rows * D * LV * K``) built at once; more rows are solved in groups.
MOVE_TABLE_MAX_ELEMENTS = 1 << 25
#: Tile of the Triton kernel (moves scanned per tile, columns per ``G`` update tile).
TRITON_BLOCK = 1024

#: Result of the Triton bit-exactness check per problem shape: ``None`` passed, else the reason it failed.
_TRITON_CHECKED: Dict[tuple, Optional[str]] = {}


def triton_available(device: torch.device) -> bool:
    """Whether the Triton backend can run on ``device``."""
    return triton is not None and torch.device(device).type == "cuda"


def resolve_backend(requested: str, device: torch.device, *, hooks: bool = False) -> str:
    """The backend that runs: ``"triton"`` or ``"torch"``.

    ``hooks``: the caller decides every step on the host (traces, ``verify="code"``), so steps run through
    :func:`step_scores` / :func:`apply_moves`; only ``"auto"`` and ``"torch"`` allow it.
    """
    value = str(requested).strip().lower()
    if value not in GREEDY_BACKENDS:
        raise ValueError(f"greedy backend must be one of {GREEDY_BACKENDS}; got {requested!r}")
    if value == "torch":
        return "torch"
    available = triton_available(device)
    if value == "triton":
        if not available:
            raise ValueError("greedy backend 'triton' needs a CUDA device and the triton package")
        if hooks:
            raise ValueError("traces and verify='code' decide every greedy step on the host; "
                             "use greedy backend 'auto' or 'torch'")
        return "triton"
    return "triton" if available and not hooks else "torch"


# -- shared float64 arithmetic ------------------------------------------------------------------


def move_tables(grid: torch.Tensor, diag: torch.Tensor, ksteps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(quad, lin)``, ``[P, D, LV, K]``: ``a^2 H_jj`` and ``2 a`` of every move from every level.

    ``grid`` ``[P, D, LV]``: stored weights of the levels; ``diag`` ``[P, D]``: ``H_jj`` of each row.
    Moves off the grid and columns with ``H_jj <= 0`` get ``quad = inf``, ``lin = 0``.
    """
    P, D, LV = grid.shape
    K = ksteps.numel()
    cand = torch.arange(LV, device=grid.device).unsqueeze(1) + ksteps.to(grid.device, torch.int64).unsqueeze(0)
    legal = (cand >= 0) & (cand < LV)  # [LV, K]
    new = grid.gather(2, cand.clamp(0, LV - 1).reshape(1, 1, LV * K).expand(P, D, LV * K)).view(P, D, LV, K)
    disp = torch.where(legal, new - grid.unsqueeze(-1), 0.0)  # Section 7: difference of the two stored weights
    ok = legal & (diag > 0)[:, :, None, None]
    quad = torch.where(ok, disp * disp * diag[:, :, None, None], math.inf)
    lin = torch.where(ok, 2.0 * disp, 0.0)
    return quad, lin


def step_scores(quad_all: torch.Tensor, lin_all: torch.Tensor, lv: torch.Tensor,
                G: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(quad, lin, dL)``, ``[P, D, K]``: the current moves' tables and Eq. 4, ``dL = quad - lin * G``."""
    P, D, _, K = quad_all.shape
    idx = lv.long().view(P, D, 1, 1).expand(P, D, 1, K)
    quad = quad_all.gather(2, idx).view(P, D, K)
    lin = lin_all.gather(2, idx).view(P, D, K)
    return quad, lin, quad - lin * G.unsqueeze(-1)


def best_moves(dL: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(val, x)`` per row: the minimum of ``dL`` and its first flat index (``j * K + k``)."""
    flat = dL.reshape(dL.shape[0], -1)
    n = flat.shape[1]
    val = flat.amin(1)
    pos = torch.arange(n, device=flat.device)
    x = torch.where(flat == val.unsqueeze(1), pos, n).amin(1).clamp_(max=n - 1)  # NaN rows: any valid index
    return val, x


def apply_moves(lv: torch.Tensor, G: torch.Tensor, u: torch.Tensor, HT: torch.Tensor, h_index: torch.Tensor,
                lin: torch.Tensor, x: torch.Tensor, acc: torch.Tensor, ksteps: torch.Tensor) -> None:
    """Commit move ``x`` of every row with ``acc``: ``lv``, ``u += a`` and ``G <- G - a Hm[:, j]`` (Eq. 7).

    Rows without ``acc`` move by ``a = 0``, which leaves their values unchanged.
    """
    P, D, K = lin.shape
    rows = torch.arange(P, device=G.device)
    j = torch.div(x, K, rounding_mode="floor")
    k = x - j * K
    a = torch.where(acc, lin.reshape(P, -1).gather(1, x.unsqueeze(1)).squeeze(1) * 0.5, 0.0)
    G.sub_(HT.reshape(-1, D).index_select(0, h_index * D + j) * a.unsqueeze(1))
    u[rows, j] += a
    lv[rows, j] += torch.where(acc, ksteps.to(lv.device)[k], 0).to(lv.dtype)


# -- backends -------------------------------------------------------------------------------------


def torch_greedy(quad_all, lall, lv, G, HT, h_index, ksteps, budget: int, ntau: float, step_block: int = STEP_BLOCK):
    """All rows step together. Returns ``(u, moves, last, gains)``; ``lv`` and ``G`` are updated in place.

    ``moves[p]``: accepted moves of row ``p`` (at steps ``1..moves[p]``); ``last[p]``: its best ``dL`` at its
    last step (the rejection unless it reached the budget); ``gains[p, s]``: the accepted move's ``dL`` at
    step ``s < moves[p]``.
    """
    P, D = G.shape
    dev = G.device
    u = torch.zeros(P, D, dtype=FP64, device=dev)
    gains = torch.empty(P, max(1, budget), dtype=FP64, device=dev)
    moves = torch.zeros(P, dtype=torch.int64, device=dev)
    last = torch.full((P,), math.inf, dtype=FP64, device=dev)
    active = torch.ones(P, dtype=torch.bool, device=dev)
    done = 0
    while done < budget:
        for _ in range(min(int(step_block), budget - done)):
            _, lin, dL = step_scores(quad_all, lall, lv, G)
            val, x = best_moves(dL)
            acc = (val < ntau) & (val > -math.inf) & active  # a non-finite best move is no move
            gains[:, done] = val
            apply_moves(lv, G, u, HT, h_index, lin, x, acc, ksteps)
            moves += acc
            last = torch.where(active, val, last)
            active = acc
            done += 1
        if not bool(active.any()):  # a step without moves: every row retired
            break
    return u, moves, last, gains


if triton is not None:

    @triton.jit
    def _greedy_rows_kernel(G, HT, hidx, qall, lall, lv, ksteps, u, gains, moves, last, ntau_ptr,
                            D, LV, budget, K: tl.constexpr, BLOCK: tl.constexpr):
        """One program per row: the row's whole descent, with the arithmetic of :func:`torch_greedy`."""
        p = tl.program_id(0).to(tl.int64)
        g_row = G + p * D
        u_row = u + p * D
        lv_row = lv + p * D
        tab = p * D * LV * K
        ht = HT + tl.load(hidx + p) * D * D
        ntau = tl.load(ntau_ptr)
        pos_inf = tl.load(last + p)  # pre-filled with +inf (float64)
        n = tl.load(moves + p)  # pre-filled with 0 (int32)
        DK = D * K
        best_val = pos_inf
        best_idx = n * 0
        go = n < budget
        while go:
            # Eq. 4 over every move; the first minimum over the flat index (column, then candidate).
            best_val = pos_inf
            best_idx = n * 0
            for start in range(0, DK, BLOCK):
                f = start + tl.arange(0, BLOCK)
                m = f < DK
                j = f // K
                lvl = tl.load(lv_row + j, mask=m, other=0)
                off = tab + (j * LV + lvl) * K + f % K
                q = tl.load(qall + off, mask=m, other=float("inf"))
                lin = tl.load(lall + off, mask=m, other=0.0)
                g = tl.load(g_row + j, mask=m, other=0.0)
                dl = q - lin * g
                tmin = tl.min(dl, axis=0)
                tidx = tl.min(tl.where(dl == tmin, f, DK), axis=0)
                better = tmin < best_val  # strict: an equal minimum keeps the earlier tile
                best_idx = tl.where(better, tidx, best_idx)
                best_val = tl.where(better, tmin, best_val)
            accept = (best_val < ntau) & (best_val > -pos_inf)
            if accept:
                jj = best_idx // K
                kk = best_idx % K
                lvl1 = tl.load(lv_row + jj)
                a = tl.load(lall + tab + (jj * LV + lvl1) * K + kk) * 0.5
                for start in range(0, D, BLOCK):  # Eq. 7: G <- G - a Hm[:, j]
                    i = start + tl.arange(0, BLOCK)
                    mi = i < D
                    col = tl.load(ht + jj * D + i, mask=mi, other=0.0)
                    gv = tl.load(g_row + i, mask=mi, other=0.0)
                    tl.store(g_row + i, gv - col * a, mask=mi)
                tl.store(u_row + jj, tl.load(u_row + jj) + a)
                tl.store(lv_row + jj, lvl1 + tl.load(ksteps + kk))
                tl.store(gains + p * budget + n, best_val)
                n += 1
                tl.debug_barrier()  # the next scan reads G / lv written by other threads
            go = accept & (n < budget)
        tl.store(moves + p, n)
        tl.store(last + p, best_val)


def triton_greedy(quad_all, lall, lv, G, HT, h_index, ksteps, budget: int, ntau: float):
    """:func:`torch_greedy` as one Triton launch (CUDA); same arguments and outputs."""
    if triton is None:
        raise RuntimeError("the triton package is not available")
    P, D, LV, K = quad_all.shape
    dev = G.device
    for name, t in (("lv", lv), ("G", G)):
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous (updated in place)")
    if lv.dtype != torch.int32:
        raise ValueError("lv must be int32")
    u = torch.zeros(P, D, dtype=FP64, device=dev)
    gains = torch.empty(P, max(1, budget), dtype=FP64, device=dev)
    moves = torch.zeros(P, dtype=torch.int32, device=dev)
    last = torch.full((P,), math.inf, dtype=FP64, device=dev)
    ntau_t = torch.tensor([ntau], dtype=FP64, device=dev)
    ks32 = ksteps.to(device=dev, dtype=torch.int32).contiguous()
    _greedy_rows_kernel[(P,)](
        G, HT.contiguous(), h_index.to(device=dev, dtype=torch.int64).contiguous(), quad_all.contiguous(),
        lall.contiguous(), lv, ks32, u, gains, moves, last, ntau_t, D, LV, max(1, budget),
        K=K, BLOCK=TRITON_BLOCK, num_warps=4, enable_fp_fusion=False)
    return u, moves.to(torch.int64), last, gains


def _mismatch(ref, out, lv_ref, lv_out, G_ref, G_out) -> Optional[str]:
    """Why two backends' results differ (``None``: identical bit for bit; signed zeros compare equal)."""
    u_r, m_r, last_r, gains_r = ref
    u_o, m_o, last_o, gains_o = out
    if not torch.equal(m_r, m_o):
        return "accepted moves per row differ"
    if not torch.equal(lv_ref, lv_out):
        return "final codes differ"
    if not torch.equal(u_r, u_o):
        return "committed displacements differ"
    if not torch.equal(G_ref, G_out):
        return "final linear terms differ"
    fin = torch.isfinite(last_r)
    if not torch.equal(fin, torch.isfinite(last_o)) or not torch.equal(last_r[fin], last_o[fin]):
        return "final best scores differ"
    steps = int(m_r.max()) if m_r.numel() else 0
    mask = torch.arange(steps, device=m_r.device).unsqueeze(0) < m_r.unsqueeze(1)
    if not torch.equal(gains_r[:, :steps][mask], gains_o[:, :steps][mask]):
        return "accepted gains differ"
    return None


@dataclass
class GreedyOutcome:
    """One channel's solve.

    * ``u`` ``[P, D]``: the committed float64 displacements.
    * ``moves``: accepted moves per row, at steps ``1..moves[p]``.
    * ``last``: each row's best ``dL`` at its last step.
    * ``gains``: the accepted moves' ``dL`` per row, in order.
    * ``backend``: the backend whose result was used.
    * ``note``: why ``auto`` fell back to torch, if it did.
    """

    u: torch.Tensor
    moves: List[int]
    last: List[float]
    gains: List[List[float]]
    backend: str
    note: Optional[str] = None

    @property
    def steps(self) -> int:
        return max(self.moves, default=0)

    def counts(self, budget: int) -> Dict[str, int]:
        """The step-synchronous loop's counters.

        ``scored`` counts rows with a finite best move at a step; ``retired`` counts rows whose best move was
        rejected or that had none. ``budget_stops`` is 1 when rows were still moving at the budget.
        """
        retiring = [m < budget for m in self.moves]
        return dict(
            steps=self.steps,
            accepted=sum(self.moves),
            scored=sum(self.moves) + sum(1 for r, x in zip(retiring, self.last) if r and math.isfinite(x)),
            retired=sum(retiring),
            budget_stops=int(self.steps == budget and budget > 0),
        )

    def step_major_gains(self) -> List[float]:
        """Accepted gains in the step-synchronous loop's order (step by step, rows in order)."""
        return [g[s] for s in range(self.steps) for g in self.gains if s < len(g)]


def greedy_solve(grid: torch.Tensor, lv: torch.Tensor, G: torch.Tensor, HT: torch.Tensor, h_index: torch.Tensor,
                 ksteps: torch.Tensor, budget: int, tau: float, *, backend: str = "torch",
                 strict: bool = False) -> GreedyOutcome:
    """Solve one channel (module docstring); ``lv`` (int32 ``[P, D]``) and ``G`` (``[P, D]``) are updated in place.

    ``backend`` is ``"torch"`` or ``"triton"`` (see :func:`resolve_backend`). The first Triton solve of each
    problem shape is checked against torch bit for bit; on a mismatch or a compile error the torch result is
    used, with a warning (``strict``: an error).
    """
    if backend not in ("torch", "triton"):
        raise ValueError(f"backend must be 'torch' or 'triton' here; got {backend!r}")
    P, D, LV = grid.shape
    K = int(ksteps.numel())
    ntau = -float(tau)
    diag = torch.diagonal(HT, dim1=1, dim2=2)[h_index]  # H_jj (the transpose has the same diagonal)
    group = max(1, MOVE_TABLE_MAX_ELEMENTS // max(1, D * LV * K))
    parts, used, note = [], backend, None
    for r0 in range(0, P, group):
        sl = slice(r0, min(P, r0 + group))
        quad_all, lin_all = move_tables(grid[sl], diag[sl], ksteps)
        lv_g, G_g, h_g = lv[sl], G[sl], h_index[sl]
        args = (HT, h_g, ksteps, budget, ntau)
        if used == "triton":
            key = (G.device.index, lv_g.shape[0], D, LV, K, HT.shape[0])
            if key not in _TRITON_CHECKED:
                lv_t, G_t = lv_g.clone(), G_g.clone()
                ref = torch_greedy(quad_all, lin_all, lv_g, G_g, *args)
                try:
                    reason = _mismatch(ref, triton_greedy(quad_all, lin_all, lv_t, G_t, *args), lv_g, lv_t, G_g, G_t)
                except Exception as exc:  # compile or launch failure: the torch result stands
                    reason = f"{type(exc).__name__}: {exc}"
                _TRITON_CHECKED[key] = reason
                if reason is not None:
                    note = _fallback(reason, strict)
                    used = "torch"
                parts.append(ref)
                continue
            if _TRITON_CHECKED[key] is not None:
                note = _fallback(_TRITON_CHECKED[key], strict)
                used = "torch"
        solver = triton_greedy if used == "triton" else torch_greedy
        parts.append(solver(quad_all, lin_all, lv_g, G_g, *args))
        del quad_all, lin_all
    u = torch.cat([part[0] for part in parts])
    moves = [int(m) for m in torch.cat([part[1] for part in parts]).tolist()]
    last = [float(x) for x in torch.cat([part[2] for part in parts]).tolist()]
    gains: List[List[float]] = []
    for part in parts:  # one transfer per group: the accepted steps only
        m = moves[len(gains):len(gains) + part[3].shape[0]]
        g = part[3][:, :max(m)].cpu() if max(m) else None
        gains.extend(g[i, :n].tolist() if n else [] for i, n in enumerate(m))
    return GreedyOutcome(u=u, moves=moves, last=last, gains=gains, backend=used, note=note)


def _fallback(reason: str, strict: bool) -> str:
    message = f"Triton greedy backend disagrees with the torch backend or failed ({reason}); using torch"
    if strict:
        raise RuntimeError(message)
    warnings.warn(message, RuntimeWarning, stacklevel=3)
    return message


def ksteps_tensor(ks: Sequence[int], device) -> torch.Tensor:
    """The candidate steps ``-R..-1, 1..R`` as an int32 tensor on ``device``."""
    return torch.tensor(list(ks), dtype=torch.int32, device=device)
