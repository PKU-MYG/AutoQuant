"""Direction-aware SwiGLU error compensation (``requant.dir_comp``).

Starts from the matched H-only quantized block Q0 = (Q_g0, Q_u0, D_q) and
refines data-driven top-K intermediate features of gate_proj (and optionally
alternating up_proj with refreshed intermediate activations) against bounded
directional secant projections onto the RMSNorm sphere:

    nu(y) = y / sqrt(||y||^2 + d * eps)
    e_t   = nu(Y_f,t) - nu(y_0,t)
    p_t   = nu(y_0,t + d_j * Delta_z_t) - nu(y_0,t)
    alpha = clip(gamma * <e_t, p_t> / ||p_t||^2, 0, 1)
    c_t   = alpha * Delta_a_t
    w_t   = ||p_t||^2 / Delta_a_t^2   (continuous derivative limit as Delta_a -> 0)

``d_j`` is what one unit of feature j adds to the block output: column j of
D_q, or of D_q T when the features are rotated by T on their way to the weight
(:func:`feature_directions`). A block that does not compute
``y = s + D (silu(G x) * U x)`` is left as the H-only solve made it.

Every statistic is accumulated via exact vectorless inner products (never
materializing [tokens, hidden] perturbations per feature) and bounded-memory
feature chunks (never allocating a separate Hessian for all intermediate
features simultaneously). Coordinate updates reuse ``_parallel_greedy_rows``
with actual stored-weight displacements while keeping scales, zero points,
and group assignments strictly fixed.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from auto_quant.algorithms.quantization.act import act_quant_disabled, unwrap_weight_module
from auto_quant.calibration.residual_targets import PROBE_TOLERANCE
from auto_quant.kernels.hessian import get_residual_arithmetic
from auto_quant.kernels.requant import (
    ReQuantConfig,
    _parallel_greedy_rows,
    _recover_w_int,
    stored_weight_dtype,
)
from auto_quant.utils.host_memory import host_bank

logger = logging.getLogger("auto_quant")

_DERIV_THRESH = 1e-6


def get_block_rms_norm_eps(analyzer, layer: nn.Module, default: float = 1e-6) -> float:
    """Read RMSNorm epsilon from the block's post-attention/input norm (no hard-coding)."""
    norms = analyzer.get_layernorms(layer)
    for norm in reversed(norms):
        if norm is None:
            continue
        for attr in ("variance_epsilon", "eps"):
            val = getattr(norm, attr, None)
            if val is not None:
                return float(val)
    return float(default)


def find_swiglu_mlp(analyzer, layer: nn.Module, linears: dict[str, nn.Module]) -> Optional[dict[str, Any]]:
    """Locate a standard SwiGLU MLP (gate_proj, up_proj, down_proj) in ``layer``."""
    mlp = analyzer._mlp(layer)
    if mlp is None:
        return None
    mlp_attr = None
    for name, child in layer.named_children():
        if child is mlp:
            mlp_attr = name
            break
    if mlp_attr is None:
        return None
    gate_name = f"{mlp_attr}.gate_proj"
    up_name = f"{mlp_attr}.up_proj"
    down_name = f"{mlp_attr}.down_proj"
    gate_mod = linears.get(gate_name) or linears.get(gate_name + ".module")
    up_mod = linears.get(up_name) or linears.get(up_name + ".module")
    down_mod = linears.get(down_name) or linears.get(down_name + ".module")
    if gate_mod is None or up_mod is None or down_mod is None:
        return None
    gate_lin = unwrap_weight_module(gate_mod)
    up_lin = unwrap_weight_module(up_mod)
    down_lin = unwrap_weight_module(down_mod)
    if (
        gate_lin.weight.shape != up_lin.weight.shape
        or down_lin.weight.shape[1] != gate_lin.weight.shape[0]
        or down_lin.weight.shape[0] != gate_lin.weight.shape[1]
    ):
        return None
    # Verify post-attention norm exists so residual skip S_q is well-defined
    norms = analyzer.get_layernorms(layer)
    if len(norms) < 2 or norms[1] is None:
        return None
    return {
        "mlp": mlp,
        "post_attn_norm": norms[1],
        "gate_name": gate_name,
        "up_name": up_name,
        "down_name": down_name,
        "gate": gate_lin,
        "up": up_lin,
        "down": down_lin,
        "eps": get_block_rms_norm_eps(analyzer, layer),
    }


class _InputKnown(Exception):
    """Ends the call of a linear once the input of its weight has been seen."""


def _weight_input(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """What the weight inside ``module`` is multiplied with when ``module`` is called on ``x``."""
    seen = []

    def stop(_module, args):
        seen.append(args[0])
        raise _InputKnown

    # Registered last: it sees what wrappers and earlier hooks have made of ``x``.
    handle = unwrap_weight_module(module).register_forward_pre_hook(stop)
    try:
        module(x)
    except _InputKnown:
        pass
    finally:
        handle.remove()
    return seen[0]


@torch.no_grad()
def feature_directions(down: nn.Module, weight: torch.Tensor) -> torch.Tensor:
    """``[hidden, features]``: what one unit of each feature adds to the output of ``down``.

    These are the columns of its ``weight``, unless the features are rotated before the weight
    sees them (QuaRot's online Hadamard, SpinQuant's R4). The weight then holds the rotated
    columns, and the directions are ``weight @ T`` for the rotation ``T``.
    """
    n, dev = weight.shape[1], weight.device
    with act_quant_disabled(down):
        probe = torch.arange(1, n + 1, dtype=torch.float32, device=dev).unsqueeze(0) / n
        if torch.equal(_weight_input(down, probe), probe):
            return weight
        directions = torch.empty_like(weight)
        for start in range(0, n, 1024):
            unit = torch.zeros(min(n - start, 1024), n, device=dev)
            unit.diagonal(offset=start).fill_(1.0)
            directions[:, start : start + 1024] = weight @ _weight_input(down, unit).to(weight.dtype).t()
        return directions


#: Largest relative error of ``D (silu(G x) * U x)`` against the output of the block's MLP. The
#: model computes it in its own dtype: bfloat16 rounding stays below 1%, another activation does not.
_MLP_TOLERANCE = 0.05


@torch.no_grad()
def _why_not_swiglu(layer: nn.Module, mlp_info: dict[str, Any], directions: torch.Tensor, forward: Callable) -> str:
    """Why the block does not compute ``y = s + D (silu(G x) * U x)``; empty if it does.

    ``forward()`` runs one batch through the block; activation fake-quant is off for it.
    """
    gate, up, down = mlp_info["gate"], mlp_info["up"], mlp_info["down"]
    if gate.bias is not None or up.bias is not None:
        return "its gate_proj / up_proj have a bias"
    seen = {}

    def keep_input(key):
        return lambda _m, args: seen.__setitem__(key, args[0].detach())

    def keep_output(key):
        return lambda _m, _args, out: seen.__setitem__(
            key, (out[0] if isinstance(out, (tuple, list)) else out).detach()
        )

    handles = [
        gate.register_forward_pre_hook(keep_input("x")),
        mlp_info["post_attn_norm"].register_forward_pre_hook(keep_input("s")),
        mlp_info["mlp"].register_forward_hook(keep_output("mlp")),
        layer.register_forward_hook(keep_output("y")),
    ]
    try:
        with act_quant_disabled(layer):
            forward()
    finally:
        for handle in handles:
            handle.remove()
    if set(seen) != {"x", "s", "mlp", "y"}:
        return "its forward does not run the gate_proj, the MLP and the norm before it"

    def error(got, want):
        return float((got.float() - want.float()).norm()) / max(float(want.float().norm()), 1e-30)

    x, work = seen["x"], directions.dtype
    x = x.reshape(-1, x.shape[-1]).to(work)
    z = F.silu(x @ gate.weight.data.to(x).t()) * (x @ up.weight.data.to(x).t())
    out = z @ directions.t()
    if down.bias is not None:
        out = out + down.bias.data.to(out)
    off = error(out, seen["mlp"].reshape(out.shape))
    if not off <= _MLP_TOLERANCE:
        return f"its MLP does not compute down(silu(gate(x)) * up(x)) (relative error {off:.3g})"
    off = error(seen["s"] + seen["mlp"], seen["y"])
    if not off <= PROBE_TOLERANCE:
        return f"its MLP output is not added to the residual stream as it is (relative error {off:.3g})"
    return ""


def rms_normalize_dir(y: torch.Tensor, eps: float) -> torch.Tensor:
    """Directional map nu(y) = y / sqrt(||y||^2 + d * eps) in float64."""
    y64 = y.to(torch.float64)
    d = y64.shape[-1]
    r = torch.sqrt(y64.pow(2).sum(dim=-1, keepdim=True) + d * float(eps))
    return y64 / r


def silu_derivative(a: torch.Tensor) -> torch.Tensor:
    """Exact derivative d/da SiLU(a) = sigmoid(a) * (1 + a * (1 - sigmoid(a)))."""
    sig = torch.sigmoid(a)
    return sig * (1.0 + a * (1.0 - sig))


def swiglu_midpoint_decomposition(
    g_f: torch.Tensor, u_f: torch.Tensor, g_q: torch.Tensor, u_q: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact SwiGLU decomposition:
    Delta_z = 0.5*(u_f + u_q)*(SiLU(g_f) - SiLU(g_q)) + 0.5*(SiLU(g_f) + SiLU(g_q))*(u_f - u_q).
    Returns (delta_z, gate_term, up_term).
    """
    sg_f = F.silu(g_f)
    sg_q = F.silu(g_q)
    delta_z = sg_f * u_f - sg_q * u_q
    gate_term = 0.5 * (u_f + u_q) * (sg_f - sg_q)
    up_term = 0.5 * (sg_f + sg_q) * (u_f - u_q)
    return delta_z, gate_term, up_term


def vectorless_secant_stats(
    *,
    y0: torch.Tensor,        # [T, d] float32
    e_t: torch.Tensor,       # [T, d] float32  nu(Y_f) - nu(y0)
    y2: torch.Tensor,        # [T] float64     ||y0||^2 + d*eps
    ye: torch.Tensor,        # [T] float64     <y0, e_t>
    D_chunk: torch.Tensor,   # [d, C] float32
    delta_var: torch.Tensor, # [T, C] float64  Delta_a (gate) or Delta_u (up)
    delta_z: torch.Tensor,   # [T, C] float64  induced Delta_z
    dz_dvar: Optional[torch.Tensor],  # [T, C] float64  exact derivative d(z)/d(var) at current state
    eps: float,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact vectorless computation of (w_t, c_t, ell_t, ||p_t||^2, <e_t, p_t>).

    ``dz_dvar=None``: the caller reads ``ell`` only. The derivative limit is the weight of tokens whose
    ``c_t`` and therefore ``ell_t`` are 0, so it is left out.

    Never materializes [T, C, d] vectors. Uses the cancellation-free identity
    1/r1 - 1/r0 = -delta2 / (r0 * r1 * (r0 + r1)) and continuous derivative
    limit when |delta_var| <= 1e-6. Applies ``gamma`` strictly once inside alpha_t.
    """
    d = y0.shape[-1]
    e2 = float(d) * float(eps)

    if D_chunk.shape[1] <= 64 or y0.dtype == torch.float64:
        yd = y0.to(torch.float64) @ D_chunk.to(torch.float64)
        ed = e_t.to(torch.float64) @ D_chunk.to(torch.float64)
    else:
        yd = (y0 @ D_chunk).to(torch.float64)        # [T, C]
        ed = (e_t @ D_chunk).to(torch.float64)       # [T, C]
    dd = D_chunk.to(torch.float64).pow(2).sum(dim=0).unsqueeze(0)  # [1, C]

    y2c = y2.unsqueeze(1)
    yec = ye.unsqueeze(1)
    r0 = torch.sqrt(y2c)
    delta2 = delta_z * (2.0 * yd + delta_z * dd)
    r1 = torch.sqrt((y2c + delta2).clamp_min(e2))
    A = -delta2 / (r0 * r1 * (r0 + r1))
    B = delta_z / r1
    p2 = (A * A * (y2c - e2) + 2.0 * A * B * yd + B * B * dd).clamp_min(0.0)
    ep = A * yec + B * ed

    small = delta_var.abs() <= _DERIV_THRESH
    w = p2 / delta_var.pow(2).clamp_min(1e-30)
    if dz_dvar is not None:
        # Continuous derivative limit: ||J_nu(y0) d_j||^2 = (1/r0^2)(dd - (yd^2/r0^2)(1 + e2/r0^2))
        q_norm2 = (dd - (yd * yd / y2c) * (1.0 + e2 / y2c)).clamp_min(0.0) / y2c
        w = torch.where(small, (dz_dvar * dz_dvar) * q_norm2, w)
    alpha = torch.where(
        (p2 > 1e-30) & (~small),
        (float(gamma) * ep / p2.clamp_min(1e-30)).clamp(0.0, 1.0),
        torch.zeros_like(p2),
    )
    c = torch.where(small, torch.zeros_like(delta_var), alpha * delta_var)
    ell = w * c * c
    return w, c, ell, p2, ep


def vectorless_gate_stats(
    y0: torch.Tensor,
    e_t: torch.Tensor,
    y2: torch.Tensor,
    ye: torch.Tensor,
    a_f: torch.Tensor,
    a_0: torch.Tensor,
    u_0: torch.Tensor,
    D_chunk: torch.Tensor,
    *,
    eps: float,
    gamma: float,
    energy_only: bool = False,
):
    af64 = a_f.to(torch.float64)
    a064 = a_0.to(torch.float64)
    u064 = u_0.to(torch.float64)
    da = af64 - a064
    dz = u064 * (F.silu(af64) - F.silu(a064))
    dz_da = None if energy_only else u064 * silu_derivative(a064)
    return vectorless_secant_stats(
        y0=y0, e_t=e_t, y2=y2, ye=ye, D_chunk=D_chunk,
        delta_var=da, delta_z=dz, dz_dvar=dz_da, eps=eps, gamma=gamma,
    )


def vectorless_up_stats(
    y0: torch.Tensor,
    e_t: torch.Tensor,
    y2: torch.Tensor,
    ye: torch.Tensor,
    a_cur: torch.Tensor,
    u_f: torch.Tensor,
    u_0: torch.Tensor,
    D_chunk: torch.Tensor,
    *,
    eps: float,
    gamma: float,
    energy_only: bool = False,
):
    ac64 = a_cur.to(torch.float64)
    uf64 = u_f.to(torch.float64)
    u064 = u_0.to(torch.float64)
    du = uf64 - u064
    sa = F.silu(ac64)
    dz = sa * du
    return vectorless_secant_stats(
        y0=y0, e_t=e_t, y2=y2, ye=ye, D_chunk=D_chunk,
        delta_var=du, delta_z=dz, dz_dvar=None if energy_only else sa, eps=eps, gamma=gamma,
    )


def compute_robust_weights(
    ell: torch.Tensor,           # [T, C] float64
    mode: str,
    *,
    scale_b: Optional[torch.Tensor] = None,  # [C] float64 for streaming mean/rms/median_pos
    mismatch_w: Optional[torch.Tensor] = None,  # [T] float64 for mode == "mismatch"
) -> torch.Tensor:
    """Robust token weights rho_t in (0, 1] (``requant.dir_comp_robust``)."""
    if mode == "none":
        return torch.ones_like(ell)
    if mode == "mismatch":
        if mismatch_w is None:
            raise ValueError("dir_comp_robust='mismatch' requires residual mismatch weights")
        return mismatch_w.to(device=ell.device, dtype=torch.float64).unsqueeze(1).expand_as(ell)
    if scale_b is None:
        if mode == "mean":
            scale_b = ell.mean(dim=0)
        elif mode == "rms":
            scale_b = ell.pow(2).mean(dim=0).sqrt()
        elif mode == "median_pos":
            bs = []
            for j in range(ell.shape[1]):
                pos = ell[:, j][ell[:, j] > 0]
                bs.append(float(pos.median().item()) if pos.numel() > 0 else 0.0)
            scale_b = torch.tensor(bs, device=ell.device, dtype=torch.float64)
        else:
            raise ValueError(f"Unknown dir_comp_robust mode: {mode!r}")
    b = scale_b.to(device=ell.device, dtype=torch.float64).unsqueeze(0)
    return torch.where(b > 0, b / (b + ell), torch.ones_like(ell))


@torch.no_grad()
def solve_dircomp_rows_parallel_greedy(
    Q_rows: torch.Tensor,        # [C, d_in] float64 (current weights of selected features)
    W_int_rows: torch.Tensor,    # [C, d_in] float64 (integer codes of selected features)
    Scale_rows: torch.Tensor,    # [C, d_in] float64 (fixed scales)
    Zero_rows: torch.Tensor,     # [C, d_in] float64 (fixed zero points)
    H_chunk: torch.Tensor,       # [C, d_in, d_in] float64 = (2/n) sum w_eff x x^T
    h_chunk: torch.Tensor,       # [C, d_in] float64       = (2/n) sum w_eff c x
    K_chunk: torch.Tensor,       # [C] float64             = (1/n) sum w_eff c^2
    min_int: int,
    max_int: int,
    *,
    num_sweeps: int = 4,
    num_candidates: int = 2,
    min_gain_eps: float = 0.2,
    weight_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Solve C selected feature rows via exact reuse of ``_parallel_greedy_rows``.

    Minimizes L_j(v) = 0.5 v^T H_j v - h_j^T v + K_j (with v = q_j - q0_j)
    using actual stored-weight displacements for ``weight_dtype`` while
    keeping scales, zero points, and group assignments fixed.
    """
    C, d_in = Q_rows.shape
    dev = H_chunk.device
    store = stored_weight_dtype(weight_dtype, torch.float64)
    Q = Q_rows.to(device=dev, dtype=torch.float64, copy=True)
    if store is not None:
        Q = Q.to(store).to(torch.float64)
    W_int = W_int_rows.to(device=dev, dtype=torch.float64, copy=True)
    S = Scale_rows.to(device=dev, dtype=torch.float64)
    Z0 = Zero_rows.to(device=dev, dtype=torch.float64)
    G = h_chunk.to(device=dev, dtype=torch.float64, copy=True)
    # _parallel_greedy_rows tracks 2*L(v) so L_row0 = 2*K_chunk keeps exact margin parity
    L_row = (2.0 * K_chunk.to(device=dev, dtype=torch.float64)).clamp_min(1e-12)
    row_h = torch.arange(C, device=dev, dtype=torch.long) if C > 1 else None
    cfg = ReQuantConfig(
        num_sweeps=num_sweeps,
        num_candidates=num_candidates,
        lambda_anchor=0.0,
        min_gain_eps=min_gain_eps,
        quiet=True,
        strategy="parallel_greedy",
        threshold="exact",
        solve_dtype="float64",
    )
    n_updates, steps = _parallel_greedy_rows(
        Q, W_int, S, Z0, G, L_row, H_chunk, row_h,
        min_int, max_int, cfg, store=store,
    )
    return Q, W_int, n_updates, int(steps)


def _to_device(bank: torch.Tensor, rows, dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """``bank[rows]`` on ``dev`` in ``dtype``, sent as it is stored.

    ``tensor.to(dev, dtype)`` of a host tensor converts before it copies: a
    bfloat16 bank would cross the bus as float32. Widening is exact on either
    side.
    """
    return bank[rows].to(dev).to(dtype)


@torch.no_grad()
def _capture_block_mlp_streams(
    layer: nn.Module,
    mlp_info: dict[str, Any],
    linears: dict[str, nn.Module],
    fp_weights: dict[str, torch.Tensor],
    layer_idx: int,
    inps: torch.Tensor,
    fp_inps: torch.Tensor,
    local_rows: Sequence[int],
    forward_bank_batch: Callable,
    batch_size: int,
    dev: torch.device,
) -> dict[str, torch.Tensor]:
    """Capture (x_q, x_f, Y_f, y_0) of this block, ``[tokens, hidden]`` (freed right after the block).

    Attention runs once for teacher and once for student; subsequent SwiGLU
    feature passes reuse (x_q, x_f, Y_f) directly with zero extra attention work.
    The teacher forwards write their outputs into ``fp_inps`` (this advances the
    bank); ``Y_f`` is that bank, not a copy of it, and must not be written.
    """
    n_win = len(local_rows)
    seqlen = inps.shape[1]
    hidden = inps.shape[2]
    N = n_win * seqlen
    dtype = inps.dtype

    x_q_buf, x_f_buf, y_0_buf = (host_bank((N, hidden), dtype, near=dev) for _ in range(3))

    rec: dict[str, torch.Tensor] = {}
    gate_lin = mlp_info["gate"]

    def _on_gate_in(_m, args):
        if args:
            rec["x"] = args[0].detach()

    def _on_block_out(_m, _args, out):
        t = out[0] if isinstance(out, (tuple, list)) else out
        rec["y"] = t.detach()

    def _record(bank, *, update: bool, **buffers) -> None:
        offset = 0
        for start in range(0, n_win, batch_size):
            indices = local_rows[start : start + batch_size]
            cnt = len(indices) * seqlen
            rec.clear()
            forward_bank_batch(layer, bank, indices, update=update)
            for key, buffer in buffers.items():
                buffer[offset : offset + cnt].copy_(rec[key].reshape(cnt, hidden))
            offset += cnt

    h1 = gate_lin.register_forward_pre_hook(_on_gate_in)
    h2 = layer.register_forward_hook(_on_block_out)

    # The original weights, swapped in for the teacher pass
    swaps = []
    for name, mod in linears.items():
        w = fp_weights.get(f"model.layers.{layer_idx}.{name}")
        if w is not None:
            swaps.append((unwrap_weight_module(mod), w))

    try:
        # Pass A: Student block forwards (with current matched H-only weights)
        _record(inps, update=False, x=x_q_buf, y=y_0_buf)

        # Pass B: Teacher block forwards (restoring FP weights and activations temporarily, advancing fp_inps!)
        saved_q = [m.weight.data for m, _ in swaps]
        try:
            for m, w_fp in swaps:
                m.weight.data = w_fp
            with act_quant_disabled(layer):
                _record(fp_inps, update=True, x=x_f_buf)
        finally:
            for (m, _), w_q in zip(swaps, saved_q):
                m.weight.data = w_q
    finally:
        h1.remove()
        h2.remove()

    rows = list(local_rows)
    contiguous = rows == list(range(rows[0], rows[0] + n_win)) if rows else True
    Y_f = fp_inps[rows[0] : rows[0] + n_win] if rows and contiguous else fp_inps[rows]
    return {"x_q": x_q_buf, "x_f": x_f_buf, "Y_f": Y_f.reshape(N, hidden), "y_0": y_0_buf}


class _BlockOutput:
    """The block's output for every calibration token under the current weights.

    The bank keeps the output from before the first move. A solved chunk changes
    it by ``dz @ down.T``, ``dz`` being the change of the chunk's features. The
    first pass after the solve computes ``dz`` and keeps it on the device
    ([tokens, chunk]); every pass adds the changes to its batch in the order of
    the solves and rounds each sum to ``dtype``. These are the values of a bank
    that is rewritten after every solve, but the output crosses the bus only as
    captured, once per pass.

    When the kept changes exceed ``max_bytes``, the next pass writes the outputs
    it returns to a bank that replaces them.
    """

    def __init__(self, bank: torch.Tensor, dtype: torch.dtype, load: Callable, *, max_bytes: int = 1 << 30, near=None):
        self._bank, self._dtype, self._load, self._max_bytes, self._near = bank, dtype, load, max_bytes, near
        #: Per solve: dz of all tokens, the columns of down_proj, and the function that gives dz until it is known.
        self._changes: list[list] = []
        self._rewritten: Optional[torch.Tensor] = None

    def add(self, change: Callable[[torch.Tensor], torch.Tensor], down: torch.Tensor) -> None:
        """A chunk was solved: ``change(x)`` is the change of its features at MLP inputs ``x``."""
        self._changes.append([None, down, change])

    def read(self, rows: slice, inputs: Callable[[], torch.Tensor]) -> torch.Tensor:
        """The output of the tokens ``rows``; ``inputs()`` are their MLP inputs, asked for after a solve only."""
        y = self._load(self._bank, rows)
        work = y.dtype
        for entry in self._changes:
            kept, down, change = entry
            if change is None:
                dz = kept[rows].clone()
            else:
                dz = change(inputs())
                if kept is None:
                    kept = entry[0] = dz.new_empty((self._bank.shape[0], dz.shape[1]))
                kept[rows] = dz
            y = (y + dz @ down.t()).to(self._dtype).to(work)
        if self._rewritten is not None:
            self._rewritten[rows].copy_(y)
        return y

    def end_pass(self) -> None:
        """Every token has been read once since the last call."""
        for entry in self._changes:
            entry[2] = None
        if self._rewritten is not None:
            self._bank, self._rewritten, self._changes = self._rewritten, None, []
        elif sum(kept.numel() * kept.element_size() for kept, _, _ in self._changes) > self._max_bytes:
            same = self._bank.dtype == self._dtype
            self._rewritten = self._bank if same else host_bank(self._bank.shape, self._dtype, near=self._near)


def _feature_change(is_gate: bool, Q_g: torch.Tensor, Q_u: torch.Tensor, dq: torch.Tensor):
    """``x -> change of the features silu(Q_g x) * (Q_u x)`` when ``Q_g`` (or ``Q_u``) moves by ``dq``."""

    def change(xb: torch.Tensor) -> torch.Tensor:
        gqb = xb @ Q_g.t()
        uqb = xb @ Q_u.t()
        if is_gate:
            g_new = gqb + xb @ dq.t()
            return uqb * (F.silu(g_new) - F.silu(gqb))
        u_new = uqb + xb @ dq.t()
        return F.silu(gqb) * (u_new - uqb)

    return change


@torch.no_grad()
def refine_block_direction_aware(
    layer: nn.Module,
    analyzer,
    linears: dict[str, nn.Module],
    quantizers: dict[str, Any],
    fp_weights: dict[str, torch.Tensor],
    layer_idx: int,
    inps: torch.Tensor,
    fp_inps: torch.Tensor,
    local_rows: Sequence[int],
    forward_bank_batch: Callable,
    *,
    batch_size: int,
    dev: torch.device,
    mode: str = "gate",          # "gate" or "gate_up"
    robust: str = "none",        # "none", "mean", "rms", "median_pos", "mismatch"
    top_features: int = 32,
    chunk_features: int = 8,
    rounds: int = 1,
    refresh: bool = True,
    num_sweeps: int = 4,
    num_candidates: int = 2,
    min_gain_eps: float = 0.2,
    gamma: float,
    product_dtype: torch.dtype = torch.float32,
    on_after_gate: Optional[Callable[[], None]] = None,
) -> dict[str, Any]:
    """Run streaming direction-aware SwiGLU compensation on one block starting from H-only Q0.

    ``gamma`` is the run's compensation coefficient (``requant.compensation``),
    applied once, in the directional step ``alpha`` of gate and up alike. It has
    no default here: a caller that forgets it must fail, not run another one.

    ``product_dtype``: dtype of the projections and matrix products (the sums
    are float64 in any case); float64 for ``requant.precision=high``.

    With ``refresh=False`` every chunk of a projection is solved against the
    block output from before that projection's first move; the next projection
    and the reported losses see all moves.

    A block that is not a bias-free SiLU gated MLP added directly to the residual
    stream keeps its H-only codes (summary keys ``skipped``, ``reason``). With
    activation quantization the reported losses leave out the quantizer at the
    input of ``down_proj``.

    The block output refreshed after every chunk stays in float32. Under the
    historical residual arithmetic it is rounded back to the model dtype each
    time, which drops the part of a chunk's contribution below half a unit in
    the last place of the residual stream.

    ``robust="mismatch"`` with a zero median token energy of the reference
    output has no scale to weight a mismatch against: the block keeps its
    H-only codes (summary key ``zero_scale``).

    ``on_after_gate`` (optional callback, used by A8 cross-layer validation):
    invoked right after the gate_proj stage completes so the caller can snapshot
    the gate-only candidate before alternating up_proj updates begin.

    The token streams stay on the host and cross to ``dev`` once per pass, so
    passes are shared: a chunk's move is added to the refreshed output by the
    next pass that reads it, and the teacher's pre-activations of the selected
    features are computed for all chunks in the first one.
    """
    gamma = float(gamma)
    if not (math.isfinite(gamma) and 0.0 <= gamma <= 1.0):
        raise ValueError(f"layer {layer_idx}: dir_comp gamma must be a finite float in [0, 1]; got {gamma!r}")
    work = product_dtype
    t0 = time.time()
    mlp_info = find_swiglu_mlp(analyzer, layer, linears)
    if mlp_info is None:
        logger.info("layer %d: dir_comp skipped (no standard SwiGLU MLP detected)", layer_idx)
        return {"skipped": True}

    gate_key = f"model.layers.{layer_idx}.{mlp_info['gate_name']}"
    up_key = f"model.layers.{layer_idx}.{mlp_info['up_name']}"
    if gate_key not in quantizers or (mode == "gate_up" and up_key not in quantizers):
        logger.info("layer %d: dir_comp skipped (gate/up quantizer missing)", layer_idx)
        return {"skipped": True}

    D_q = feature_directions(mlp_info["mlp"].down_proj, mlp_info["down"].weight.data.to(device=dev, dtype=work))
    reason = _why_not_swiglu(
        layer, mlp_info, D_q, lambda: forward_bank_batch(layer, inps, local_rows[:1], update=False)
    )
    if reason:
        logger.warning("layer %d: dir_comp keeps the H-only codes of this block: %s", layer_idx, reason)
        return {"skipped": True, "layer": layer_idx, "reason": reason}

    eps = mlp_info["eps"]
    gate_lin = mlp_info["gate"]
    up_lin = mlp_info["up"]
    weight_dtype = gate_lin.weight.dtype
    d_inter, d_in = gate_lin.weight.shape

    # Step 1: Capture block MLP streams once (and advance fp_inps once for this block)
    streams = _capture_block_mlp_streams(
        layer, mlp_info, linears, fp_weights, layer_idx,
        inps, fp_inps, local_rows, forward_bank_batch, batch_size, dev,
    )
    x_q_cpu = streams["x_q"]
    x_f_cpu = streams["x_f"]
    Y_f_cpu = streams["Y_f"]
    N = x_q_cpu.shape[0]
    tok_batch = max(1, batch_size * inps.shape[1])

    def _load(bank: torch.Tensor, rows: slice) -> torch.Tensor:
        return _to_device(bank, rows, dev, work)

    output = _BlockOutput(
        streams["y_0"], torch.float32 if get_residual_arithmetic() == "corrected" else streams["y_0"].dtype, _load,
        near=dev,
    )

    def _token_batches():
        """The token batches of one pass; each must read ``output`` once."""
        for s0 in range(0, N, tok_batch):
            yield slice(s0, min(N, s0 + tok_batch))
        output.end_pass()

    def _direction(yf: torch.Tensor, y: torch.Tensor):
        """``(e_t, ||y_t||^2 + d eps, <y_t, e_t>)`` of a batch; everything float64."""
        y2 = y.pow(2).sum(dim=-1) + d_in * float(eps)
        e = rms_normalize_dir(yf, eps).sub_(y / torch.sqrt(y2).unsqueeze(1))
        return e, y2, (y * e).sum(dim=-1)

    W_g_fp = fp_weights[gate_key].to(device=dev, dtype=work)
    # An up_proj kept in full precision is its own reference.
    W_u_fp = fp_weights.get(up_key, up_lin.weight.data).to(device=dev, dtype=work)

    def _feature_stats(is_gate, ycb, eb, y2b, yeb, tfb, gqb, uqb, D_c, **options):
        if is_gate:
            return vectorless_gate_stats(ycb, eb, y2b, yeb, tfb, gqb, uqb, D_c, eps=eps, gamma=gamma, **options)
        return vectorless_up_stats(ycb, eb, y2b, yeb, gqb, tfb, uqb, D_c, eps=eps, gamma=gamma, **options)

    def _measure_l_norm() -> float:
        total = torch.zeros((), device=dev, dtype=torch.float64)
        for rows in _token_batches():
            yf = _load(Y_f_cpu, rows).to(torch.float64)
            total += _direction(yf, output.read(rows, lambda: _load(x_q_cpu, rows)).to(torch.float64))[0].pow(2).sum()
        return float(total) / N

    def _score_features(target_kind: str, reference_energy: Optional[list] = None):
        """Streaming Pass 1; its temporaries are a few ``[tokens of a batch, d_inter]`` matrices.

        Returns the mean energy of all d_inter features, their mean square, and
        the directional loss of the current output, which the pass has at hand.
        ``reference_energy`` collects the token energies of the reference output.
        """
        is_gate = target_kind == "gate"
        W_fp = W_g_fp if is_gate else W_u_fp
        Q_g_cur = gate_lin.weight.data.to(device=dev, dtype=work)
        Q_u_cur = up_lin.weight.data.to(device=dev, dtype=work)
        K_all = torch.zeros(d_inter, device=dev, dtype=torch.float64)
        ell2_all = torch.zeros(d_inter, device=dev, dtype=torch.float64)
        total = torch.zeros((), device=dev, dtype=torch.float64)
        score_chunk = 1024

        for rows in _token_batches():
            xb = _load(x_q_cpu, rows)
            ycb = output.read(rows, lambda: xb)
            yfb = _load(Y_f_cpu, rows)
            if reference_energy is not None:
                reference_energy.append(yfb.pow(2).mean(dim=-1))
            eb, y2b, yeb = _direction(yfb.to(torch.float64), ycb.to(torch.float64))
            total += eb.pow(2).sum()
            eb = eb.to(work)
            gq = xb @ Q_g_cur.t()
            uq = xb @ Q_u_cur.t()
            tf = _load(x_f_cpu, rows) @ W_fp.t()
            for c0 in range(0, d_inter, score_chunk):
                c = slice(c0, min(d_inter, c0 + score_chunk))
                _, _, ell_b, _, _ = _feature_stats(
                    is_gate, ycb, eb, y2b, yeb, tf[:, c], gq[:, c], uq[:, c], D_q[:, c], energy_only=True
                )
                K_all[c] += ell_b.sum(dim=0)
                ell2_all[c] += ell_b.pow(2).sum(dim=0)
        return K_all.div_(N), ell2_all.div_(N), float(total) / N

    # The first pass also gives the directional loss before dir_comp and, if
    # robust == "mismatch", the reference residual median energy
    b_res = 0.0
    ref_ms: Optional[list] = [] if robust == "mismatch" else None
    scores = _score_features("gate", ref_ms)
    l_norm_start = scores[2]
    if robust == "mismatch":
        energies = torch.cat(ref_ms).cpu()
        broken = int((~torch.isfinite(energies)).sum())
        if broken:
            raise FloatingPointError(
                f"layer {layer_idx}: {broken} of {N} calibration tokens have a NaN or infinite reference "
                "output energy, so no token can be weighted against it (dir_comp_robust=mismatch)."
            )
        b_res = float(energies.median().item())
        if not b_res > 0.0:
            logger.warning(
                "layer %d: the calibration-wide median token energy of the reference output is 0, so its "
                "mismatch has no scale; dir_comp(%s, robust=%s) keeps the H-only codes",
                layer_idx, mode, robust,
            )
            return {
                "layer": layer_idx, "mode": mode, "robust": robust, "gamma": gamma,
                "zero_scale": True, "total_moves": 0, "elapsed_s": round(time.time() - t0, 2), "stages": [],
            }

    def _run_proj_stage(target_kind: str, scores) -> dict[str, Any]:
        """Select the top-K features by ``scores`` and solve them in bounded chunks."""
        is_gate = target_kind == "gate"
        mod_lin = gate_lin if is_gate else up_lin
        q_obj = quantizers[gate_key if is_gate else up_key]
        max_int = int(q_obj.maxq.item())
        min_int = -(max_int + 1) if q_obj.sym else 0
        W_fp = W_g_fp if is_gate else W_u_fp

        K_all, ell2_all, _ = scores
        broken = int((~torch.isfinite(K_all)).sum())
        if broken:
            raise FloatingPointError(
                f"layer {layer_idx} {target_kind}_proj: the directional statistics of {broken} of {d_inter} "
                "features are NaN or infinite. A calibration activation or block output is not finite."
            )
        k_sel = min(int(top_features), d_inter)
        top_vals, top_idx = torch.topk(K_all, k_sel)
        active = top_vals > 1e-15
        selected = top_idx[active].tolist()
        if not selected:
            return {"selected": 0, "moves": 0, "K_total": float(K_all.sum().item())}

        # Expand fixed scales/zeros/codes ONLY for selected rows (tiny: [k_sel, d_in])
        scale_full, zero_full = q_obj.expanded_params(d_in, device=dev)
        scale_full = scale_full.float().expand(d_inter, d_in)
        zero_full = zero_full.float().expand(d_inter, d_in)
        Q_full_cur = mod_lin.weight.data.to(device=dev, dtype=torch.float32)
        W_int_full = _recover_w_int(Q_full_cur, q_obj)

        total_moves = 0
        unseen = []  # refresh=False: the moves no pass of this stage has seen
        retained_list = []
        ess_list = []
        top01_e_list = []
        top01_g_list = []

        # Pass 2: Bounded-memory chunked Hessian accumulation & solve
        c_width = max(1, int(chunk_features))
        chunks = [
            torch.tensor(selected[p0 : p0 + c_width], device=dev, dtype=torch.long)
            for p0 in range(0, len(selected), c_width)
        ]
        # The teacher's pre-activations of the selected features do not depend
        # on any move: the first pass below computes them for every chunk.
        small = N * len(selected) * torch.finfo(work).bits // 8 <= 1 << 30
        teacher_pre = [torch.empty((N, idx_t.numel()), dtype=work, device=dev if small else "cpu") for idx_t in chunks]
        teacher_ready = False

        def _teacher_pre(chunk: int, rows: slice) -> torch.Tensor:
            if not teacher_ready:
                xfb = _load(x_f_cpu, rows)
                for buffer, idx_t in zip(teacher_pre, chunks):
                    buffer[rows].copy_(xfb @ W_fp[idx_t].t())
            return teacher_pre[chunk][rows].to(dev)

        for chunk, idx_t in enumerate(chunks):
            C = idx_t.numel()
            wide = C <= 64
            D_c = D_q[:, idx_t]                     # [d_in, C]
            Q_g_c = gate_lin.weight.data[idx_t].to(dev, dtype=work)
            Q_u_c = up_lin.weight.data[idx_t].to(dev, dtype=work)

            # If refreshing the output between chunks (or for median_pos), compute exact scale_b on the current output
            scale_b: Optional[torch.Tensor] = None
            if robust in ("mean", "rms", "median_pos"):
                if chunk == 0 and not refresh and robust in ("mean", "rms"):
                    scale_b = K_all[idx_t] if robust == "mean" else ell2_all[idx_t].sqrt()
                else:
                    # Streaming pass over this tiny chunk to get exact robust scale b against the live output
                    ell_sum = torch.zeros(C, device=dev, dtype=torch.float64)
                    ell_sq = torch.zeros(C, device=dev, dtype=torch.float64)
                    ell_buf = [] if robust == "median_pos" else None
                    for rows in _token_batches():
                        xb = _load(x_q_cpu, rows)
                        ycb = output.read(rows, lambda: xb)
                        y = ycb.to(torch.float64)
                        eb, y2b, yeb = _direction(_load(Y_f_cpu, rows).to(torch.float64), y)
                        _, _, ell_b, _, _ = _feature_stats(
                            is_gate, y if wide else ycb, eb if wide else eb.to(work), y2b, yeb,
                            _teacher_pre(chunk, rows), xb @ Q_g_c.t(), xb @ Q_u_c.t(), D_c, energy_only=True,
                        )
                        ell_sum += ell_b.sum(dim=0)
                        ell_sq += ell_b.pow(2).sum(dim=0)
                        if ell_buf is not None:
                            ell_buf.append(ell_b.to(torch.float32))
                    teacher_ready = True
                    if robust == "mean":
                        scale_b = ell_sum / N
                    elif robust == "rms":
                        scale_b = (ell_sq / N).sqrt()
                    else:
                        full_ell = torch.cat(ell_buf, dim=0).cpu()
                        bs = []
                        for j in range(C):
                            pos = full_ell[:, j][full_ell[:, j] > 0]
                            bs.append(float(pos.median().item()) if pos.numel() > 0 else 0.0)
                        scale_b = torch.tensor(bs, device=dev, dtype=torch.float64)

            # Bounded-memory accumulators: ONLY C Hessians alive simultaneously!
            H_chunk = torch.zeros((C, d_in, d_in), device=dev, dtype=torch.float64)
            h_chunk = torch.zeros((C, d_in), device=dev, dtype=torch.float64)
            K_chunk = torch.zeros((C,), device=dev, dtype=torch.float64)
            K_raw_chunk = torch.zeros((C,), device=dev, dtype=torch.float64)
            ell_eff_sq = torch.zeros((C,), device=dev, dtype=torch.float64)
            ell_eff_samples = []
            grad_mag_samples = []

            for rows in _token_batches():
                xb = _load(x_q_cpu, rows)
                ycb = output.read(rows, lambda: xb)
                y = ycb.to(torch.float64)
                yf = _load(Y_f_cpu, rows).to(torch.float64)
                eb, y2b, yeb = _direction(yf, y)
                wb, cb, ell_b, _, _ = _feature_stats(
                    is_gate, y if wide else ycb, eb if wide else eb.to(work), y2b, yeb,
                    _teacher_pre(chunk, rows), xb @ Q_g_c.t(), xb @ Q_u_c.t(), D_c,
                )

                mismatch_w = None
                if robust == "mismatch":
                    mismatch_w = (b_res / (b_res + (yf - y).pow(2).mean(dim=-1))).clamp(0.0, 1.0)
                del y, yf, eb
                rho = compute_robust_weights(ell_b, robust, scale_b=scale_b, mismatch_w=mismatch_w)
                w_eff = (rho * wb).clamp_min(0.0)
                ell_eff = rho * ell_b

                K_raw_chunk += ell_b.sum(dim=0)
                K_chunk += ell_eff.sum(dim=0)
                ell_eff_sq += ell_eff.pow(2).sum(dim=0)
                ell_eff_samples.append(ell_eff.to(torch.float32))
                grad_mag_samples.append((w_eff * cb).abs().to(torch.float32))

                # Accumulate H_j and h_j per feature in chunk (GEMM in ``work`` -> f64 sum for speed & accuracy)
                wc = (w_eff * cb).to(work)  # [T, C]
                h_chunk += (wc.t() @ xb).to(torch.float64)
                sw = w_eff.sqrt().to(work)  # [T, C]
                for j in range(C):
                    xw = xb * sw[:, j : j + 1]
                    H_chunk[j] += (xw.t() @ xw).to(torch.float64)
            teacher_ready = True

            H_chunk.mul_(2.0 / N)
            h_chunk.mul_(2.0 / N)
            K_chunk.div_(N)

            # Diagnostic concentration & ESS stats
            e_all_c = torch.cat(ell_eff_samples, dim=0).cpu().to(torch.float64)
            g_all_c = torch.cat(grad_mag_samples, dim=0).cpu().to(torch.float64)
            k01 = max(1, int(0.001 * N))
            for j in range(C):
                tot_raw = float(K_raw_chunk[j].item())
                tot_eff = float(K_chunk[j].item() * N)
                retained_list.append(tot_eff / max(tot_raw, 1e-30))
                ess_list.append((tot_eff * tot_eff) / max(float(ell_eff_sq[j].item()), 1e-30))
                top01_e_list.append(float(e_all_c[:, j].topk(k01).values.sum().item() / max(tot_eff, 1e-30)))
                g_tot = float(g_all_c[:, j].sum().item())
                top01_g_list.append(float(g_all_c[:, j].topk(k01).values.sum().item() / max(g_tot, 1e-30)))

            # Solve chunk via exact reuse of _parallel_greedy_rows
            Q_c_old = mod_lin.weight.data[idx_t].to(dev, dtype=torch.float64)
            Q_c_new, _, n_upds, _ = solve_dircomp_rows_parallel_greedy(
                Q_c_old, W_int_full[idx_t], scale_full[idx_t], zero_full[idx_t],
                H_chunk, h_chunk, K_chunk, min_int, max_int,
                num_sweeps=num_sweeps, num_candidates=num_candidates,
                min_gain_eps=min_gain_eps, weight_dtype=weight_dtype,
            )
            chunk_moves = int(n_upds.sum().item())
            total_moves += chunk_moves

            if chunk_moves > 0:
                Q_c_new_stored = Q_c_new.to(weight_dtype)
                dq_c = Q_c_new_stored.to(work) - mod_lin.weight.data[idx_t].to(dev, dtype=work)
                mod_lin.weight.data[idx_t] = Q_c_new_stored.to(mod_lin.weight.device)
                change = (_feature_change(is_gate, Q_g_c, Q_u_c, dq_c), D_c)
                if refresh:  # the passes from here on see the moved features
                    output.add(*change)
                else:
                    unseen.append(change)

            del H_chunk, h_chunk, K_chunk, e_all_c, g_all_c

        for change in unseen:
            output.add(*change)
        return {
            "selected": len(selected),
            "selected_ids": selected[:16],
            "moves": total_moves,
            "moves_per_selected_row": total_moves / max(len(selected), 1),
            "K_total_all_features": float(K_all.sum().item()),
            "K_top_capture_frac": float(K_all[selected].sum().item() / max(float(K_all.sum().item()), 1e-30)),
            "retained_energy_mean": sum(retained_list) / max(len(retained_list), 1),
            "top01_energy_conc_mean": sum(top01_e_list) / max(len(top01_e_list), 1),
            "top01_grad_conc_mean": sum(top01_g_list) / max(len(top01_g_list), 1),
            "ess_mean": sum(ess_list) / max(len(ess_list), 1),
        }

    n_rounds = max(1, int(rounds)) if mode == "gate_up" else 1
    stages = [(r, kind) for r in range(n_rounds) for kind in (("gate", "up") if mode == "gate_up" else ("gate",))]
    stage_logs = []
    for at, (r_idx, kind) in enumerate(stages):
        stats = _run_proj_stage(kind, scores)
        if r_idx == 0 and kind == "gate" and on_after_gate is not None:
            on_after_gate()
        stats["round"] = r_idx
        stats["proj"] = kind
        stage_logs.append(stats)
        settled = kind == "up" and stats["moves"] == 0 and stage_logs[-2]["moves"] == 0
        if settled or at + 1 == len(stages):
            stats["l_norm_after"] = _measure_l_norm()
            break
        # The next stage's scoring pass reads the output this stage leaves
        scores = _score_features(stages[at + 1][1])
        stats["l_norm_after"] = scores[2]

    l_norm_end = stage_logs[-1]["l_norm_after"]
    elapsed = time.time() - t0
    tot_moves = sum(s["moves"] for s in stage_logs)
    summary = {
        "layer": layer_idx,
        "mode": mode,
        "robust": robust,
        "gamma": gamma,
        "l_norm_start": l_norm_start,
        "l_norm_end": l_norm_end,
        "l_norm_gain": l_norm_start - l_norm_end,
        "total_moves": tot_moves,
        "elapsed_s": round(elapsed, 2),
        "stages": stage_logs,
    }
    logger.info(
        "layer %d: dir_comp(%s, robust=%s, gamma=%g) done in %.1fs: moves=%d L_norm %.6f -> %.6f (gain %+.3e)",
        layer_idx, mode, robust, gamma, elapsed, tot_moves, l_norm_start, l_norm_end, l_norm_start - l_norm_end,
    )
    del streams, output, x_q_cpu, x_f_cpu, Y_f_cpu
    return summary
