"""Research diagnostics of ordinary ReQuant solves and of their statistics.

Everything here is off unless an environment variable turns it on, and none
of it changes a result: the records are computed from copies, in float64,
next to the solve.

``AQ_REQUANT_DIAG_DIR``
    Directory for per-solve records. Every greedy solve writes
    ``L<layer>.<linear>.pt`` (per-row tensors) and appends one line to
    ``summary.jsonl``. Shape-batched solves are run one linear at a time
    while it is set (each row's trajectory is the same either way).
``AQ_REQUANT_DIAG_EIG``
    ``1`` adds the eigenvalues of ``H`` (float64) to the records of the
    layers listed in ``AQ_REQUANT_DIAG_EIG_LAYERS`` (comma separated; empty:
    every layer).
``AQ_REQUANT_CAPTURE_DIR`` / ``AQ_REQUANT_CAPTURE_LAYERS`` / ``AQ_REQUANT_CAPTURE_BATCHES``
    Save the operands of the statistics of the listed (zero-based) layers for
    the first ``N`` statistics forwards (default 8), exactly as the
    accumulation receives them, plus each solve's inputs and result.
``AQ_REQUANT_TOKEN_DIR`` / ``AQ_REQUANT_TOKEN_BATCHES``
    Save per-token scalars of every statistic for the first ``N`` statistics
    forwards (default 4): input energy, mismatch energy and, at a residual
    site, the reference and quantized stream energies.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Optional

import torch

_STATE: dict = {"layer": None, "label": None, "batch": {}, "stage": None}


def _env(name: str) -> Optional[str]:
    value = os.environ.get(name, "").strip()
    return value or None


def diag_dir() -> Optional[str]:
    return _env("AQ_REQUANT_DIAG_DIR")


def enabled() -> bool:
    return diag_dir() is not None


def set_layer(index: Optional[int]) -> None:
    """The decoder block the following statistics and solves belong to."""
    _STATE["layer"] = index
    _STATE["batch"] = {}


def set_label(label: Optional[str]) -> None:
    """Name of the linear the next serial solve refines."""
    _STATE["label"] = label


def current_layer() -> Optional[int]:
    return _STATE["layer"]


def _layer_list(name: str) -> Optional[set]:
    raw = _env(name)
    if raw is None:
        return None
    return {int(item) for item in raw.split(",") if item.strip()}


def phase2_compensation_of(cfg: Any) -> float:
    """The coefficient a solve with ``cfg`` compensates with (resolved where the solve resolves it)."""
    from auto_quant.kernels.requant import phase2_compensation  # imports this module

    return phase2_compensation(getattr(cfg, "compensation", None))


def _tag() -> str:
    layer = _STATE["layer"]
    label = _STATE["label"] or "unnamed"
    return ("L%02d" % layer if layer is not None else "Lxx") + "." + label.replace("/", "_")


def _wide(device: torch.device) -> torch.dtype:
    return torch.float32 if device.type == "mps" else torch.float64


# --------------------------------------------------------------------------
#  Per-solve records
# --------------------------------------------------------------------------
class SolveDiag:
    """Float64 record of one greedy solve (see the module docstring).

    Built from the solve's inputs before its first step; :meth:`finish`
    recomputes the row objective from the final weights and compares it with
    what the solve tracked. ``C`` is the cross statistic the solve uses
    (compensated and, with a compensation bound, scaled); ``K`` likewise.
    """

    def __init__(
        self,
        *,
        W_orig: torch.Tensor,
        Q: torch.Tensor,
        W_int: torch.Tensor,
        H: torch.Tensor,
        C: Optional[torch.Tensor],
        K: Optional[torch.Tensor],
        G: torch.Tensor,
        L_row: torch.Tensor,
        cfg: Any,
        bound: Optional[torch.Tensor] = None,
        K_unbounded: Optional[torch.Tensor] = None,
    ):
        from auto_quant.kernels.requant import ridge_reducible_loss

        self.started = time.time()
        self.tag = _tag()
        self.cfg = cfg
        dev = Q.device
        wide = _wide(dev)
        self.wide = wide
        rows, d = Q.shape
        self.rows, self.d = rows, d
        self.H = H.to(wide)
        self.W = W_orig.to(wide)
        self.C = None if C is None else C.to(wide)
        self.K = torch.zeros(rows, dtype=wide, device=dev) if K is None else K.to(wide).clone()
        E = self.W - Q.to(wide)
        G_true = E @ self.H
        E0 = (G_true * E).sum(dim=1)
        X0 = torch.zeros_like(E0)
        if self.C is not None:
            X0 = 2.0 * (E * self.C).sum(dim=1)
            G_true = G_true + self.C
        rec: dict = {
            "E0": E0, "X0": X0, "K": self.K.clone(),
            "L0": E0 + X0 + self.K,
            "L0_tracked": L_row.to(wide).clone(),
            "has_cross": self.C is not None,
        }
        # Float32 start gradient of the solve against its float64 value.
        diff = (G.to(wide) - G_true).abs()
        scale = G_true.abs().amax(dim=1).clamp_min(1e-300)
        rec["G0_max_abs_err_rel"] = diff.amax(dim=1) / scale
        rec["G0_norm"] = G_true.norm(dim=1)
        if bound is not None:
            rec["bound"] = bound.to(wide).clone()
        if K_unbounded is not None:
            rec["K_unbounded"] = K_unbounded.to(wide).clone()
        diag = self.H.diagonal()
        rec["H_trace"] = float(diag.sum())
        rec["H_diag_max"] = float(diag.max())
        rec["H_diag_min"] = float(diag.min())
        rec["H_zero_cols"] = int((diag <= 0).sum())
        if self.C is not None:
            for key, damp in (("R_damp1e-2", 1e-2), ("R_damp1e-6", 1e-6)):
                try:
                    rec[key] = ridge_reducible_loss(self.H, self.C, damp)
                except Exception as exc:  # a failed factorisation is a finding, not a crash
                    rec[key + "_error"] = repr(exc)
        eig_layers = _layer_list("AQ_REQUANT_DIAG_EIG_LAYERS")
        if _env("AQ_REQUANT_DIAG_EIG") == "1" and (
            eig_layers is None or _STATE["layer"] in eig_layers
        ):
            try:
                rec["H_eigvals"] = torch.linalg.eigvalsh(self.H).to(torch.float64).cpu()
            except Exception as exc:
                rec["H_eigvals_error"] = repr(exc)
        self.rec = rec
        self.W_int0 = W_int.to(torch.int16).clone()
        self.gain_sum = torch.zeros(rows, dtype=wide, device=dev)
        self.first = None

    # -- called from the row solver ------------------------------------
    def first_step(self, gain: torch.Tensor, margin: torch.Tensor, rows: torch.Tensor) -> None:
        """Best gain and margin of the rows ``rows`` (one block of the solve) before their first move."""
        if self.first is None:
            self.first = tuple(torch.zeros_like(self.gain_sum) for _ in range(2))
        for record, value in zip(self.first, (gain, margin)):
            record[rows] = value.to(self.wide)

    def add_gain(self, rows: torch.Tensor, gain: torch.Tensor) -> None:
        self.gain_sum.index_add_(0, rows, gain.to(self.wide))

    # -- after the solve -------------------------------------------------
    def finish(self, Q: torch.Tensor, W_int: torch.Tensor, n_updates: torch.Tensor, steps: int, stats: dict) -> None:
        rec = self.rec
        E = self.W - Q.to(self.wide)
        G_true = E @ self.H
        E1 = (G_true * E).sum(dim=1)
        X1 = torch.zeros_like(E1)
        if self.C is not None:
            X1 = 2.0 * (E * self.C).sum(dim=1)
        moved = W_int.to(torch.int16) - self.W_int0
        rec.update(
            E1=E1, X1=X1, L1=E1 + X1 + self.K,
            L1_tracked=rec["L0_tracked"] + self.gain_sum,
            gain_sum=self.gain_sum,
            moves=n_updates.to(torch.int32),
            changed=(moved != 0).sum(dim=1).to(torch.int32),
            displacement=moved.abs().sum(dim=1).to(torch.int32),
            steps=int(steps),
            converged=bool(stats.get("converged", False)),
        )
        if self.first is not None:
            rec["gain_first"], rec["margin_first"] = self.first
        out_dir = diag_dir()
        os.makedirs(out_dir, exist_ok=True)
        payload = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in rec.items()}
        payload["cfg"] = {
            "threshold": self.cfg.threshold,
            "min_gain_eps": float(self.cfg.min_gain_eps),
            "compensation": phase2_compensation_of(self.cfg),
            "compensation_bound": getattr(self.cfg, "compensation_bound", "none"),
            "solve_dtype": getattr(self.cfg, "solve_dtype", "float32"),
            "num_sweeps": int(self.cfg.num_sweeps),
            "num_candidates": int(self.cfg.num_candidates),
        }
        payload["shape"] = (self.rows, self.d)
        payload["seconds"] = time.time() - self.started
        torch.save(payload, os.path.join(out_dir, self.tag + ".pt"))

        def total(key):
            value = payload.get(key)
            return None if value is None else float(value.double().sum())

        def med(key):
            value = payload.get(key)
            return None if value is None else float(value.double().median())

        L0, L1 = payload["L0"].double(), payload["L1"].double()
        err = (payload["L1_tracked"].double() - L1).abs()
        line = {
            "tag": self.tag,
            "layer": _STATE["layer"],
            "linear": _STATE["label"],
            "rows": self.rows,
            "cols": self.d,
            "steps": int(steps),
            "converged": payload["converged"],
            "moves": int(payload["moves"].sum()),
            "changed_frac": float(payload["changed"].double().sum() / (self.rows * self.d)),
            "E0": total("E0"), "X0": total("X0"), "K": total("K"), "L0": total("L0"),
            "E1": total("E1"), "X1": total("X1"), "L1": total("L1"),
            "K_unbounded": total("K_unbounded"),
            "R_damp1e-2": total("R_damp1e-2"), "R_damp1e-6": total("R_damp1e-6"),
            "bound_median": med("bound"),
            "bound_min": None if "bound" not in payload else float(payload["bound"].min()),
            "K_over_E0_median": float((payload["K"].double() / payload["E0"].double().clamp_min(1e-300)).median()),
            "L1_tracked_abs_err_max": float(err.max()),
            "L1_tracked_rel_err_max": float((err / L1.abs().clamp_min(1e-300)).max()),
            "L1_tracked_err_over_reduction": float(err.sum() / (L0 - L1).abs().sum().clamp_min(1e-300)),
            "G0_rel_err_max": float(payload["G0_max_abs_err_rel"].max()),
            "H_trace": payload["H_trace"], "H_diag_max": payload["H_diag_max"],
            "H_diag_min": payload["H_diag_min"], "H_zero_cols": payload["H_zero_cols"],
            "has_cross": payload["has_cross"],
            "seconds": payload["seconds"],
            "cfg": payload["cfg"],
        }
        if "H_eigvals" in payload:
            ev = payload["H_eigvals"].double().clamp_min(0)
            top = float(ev.max())
            line.update({
                "eig_max": top,
                "eig_min": float(ev.min()),
                "eig_rank_1e-6": int((ev > 1e-6 * top).sum()),
                "eig_rank_1e-10": int((ev > 1e-10 * top).sum()),
                "eig_participation": float(ev.sum() ** 2 / (ev.square().sum()).clamp_min(1e-300)),
                "eig_top1_share": float(top / ev.sum().clamp_min(1e-300)),
                "eig_top8_share": float(ev.topk(min(8, ev.numel())).values.sum() / ev.sum().clamp_min(1e-300)),
            })
        with open(os.path.join(out_dir, "summary.jsonl"), "a") as fh:
            fh.write(json.dumps(line) + "\n")
        self.H = self.W = self.C = None


def begin_solve(**kwargs) -> Optional[SolveDiag]:
    """A :class:`SolveDiag` when records are on, else ``None``."""
    if not enabled():
        return None
    return SolveDiag(**kwargs)


# --------------------------------------------------------------------------
#  Operand capture and per-token scalars of the statistics
# --------------------------------------------------------------------------
def _batch_index(key: str) -> int:
    """Count the statistics forwards of ``key`` within the current layer (0-based)."""
    counts = _STATE["batch"]
    index = counts.get(key, 0)
    counts[key] = index + 1
    return index


def capture_dir() -> Optional[str]:
    return _env("AQ_REQUANT_CAPTURE_DIR")


def capture_layer() -> bool:
    out = capture_dir()
    if out is None or _STATE["layer"] is None:
        return False
    layers = _layer_list("AQ_REQUANT_CAPTURE_LAYERS")
    return layers is None or _STATE["layer"] in layers


def token_dir() -> Optional[str]:
    return _env("AQ_REQUANT_TOKEN_DIR")


def statistics_batch(name: str, **tensors) -> None:
    """One statistics forward of the group led by ``name`` (operands as accumulated).

    ``feat`` (``[tokens, in]``) is always given. A branch-internal group adds
    ``fp_feat``; a residual site adds ``target`` and the stream states
    ``ref_end`` / ``student_start``; ``weight`` is the original weight where
    the mismatch is ``weight @ (fp_feat - feat)``. Saved for the first batches
    only (see the module docstring); nothing is kept in memory.
    """
    cap, tok = capture_layer(), token_dir() is not None
    if not (cap or tok):
        return
    layer = _STATE["layer"]
    index = _batch_index(name)
    stem = "L%02d.%s.b%03d" % (layer if layer is not None else -1, name, index)
    if cap and index < int(_env("AQ_REQUANT_CAPTURE_BATCHES") or 8):
        out = capture_dir()
        os.makedirs(out, exist_ok=True)
        payload: dict = {}
        ref_end, start = tensors.get("ref_end"), tensors.get("student_start")
        for key, value in tensors.items():
            if not torch.is_tensor(value) or key == "weight":
                continue
            value = value.detach()
            if key == "target" and ref_end is not None and start is not None:
                plain = (ref_end.float() - start.float()).reshape(value.shape)
                if torch.equal(plain, value.float()):
                    payload["target_is_ref_end_minus_student_start"] = True
                    continue  # rebuilt offline from the two states, bit for bit
            if value.dtype == torch.float32:
                # A float32 copy of a bfloat16 activation is stored as bfloat16 (lossless).
                low = value.to(torch.bfloat16)
                if torch.equal(low.float(), value):
                    value = low
            payload[key] = value.to("cpu")
        torch.save(payload, os.path.join(out, stem + ".pt"))
    if tok and index < int(_env("AQ_REQUANT_TOKEN_BATCHES") or 4):
        out = token_dir()
        os.makedirs(out, exist_ok=True)
        feat = tensors["feat"]
        feat = feat.reshape(-1, feat.shape[-1]).float()
        scal = {"feat_sq": feat.square().sum(dim=1)}
        if tensors.get("fp_feat") is not None:
            fp = tensors["fp_feat"].reshape(-1, feat.shape[-1]).float().to(feat.device)
            delta = fp - feat
            scal["fp_feat_sq"] = fp.square().sum(dim=1)
            scal["delta_sq"] = delta.square().sum(dim=1)
            weight = tensors.get("weight")
            if weight is not None:
                w = weight.detach().to(device=feat.device, dtype=torch.float32)
                acc = torch.zeros(feat.shape[0], dtype=torch.float64, device=feat.device)
                step = max(1, (1 << 25) // max(1, w.shape[0]))
                for start in range(0, feat.shape[0], step):
                    acc[start : start + step] = (delta[start : start + step] @ w.t()).double().square().sum(dim=1)
                scal["mismatch_sq"] = acc
        if tensors.get("target") is not None:
            target = tensors["target"].reshape(feat.shape[0], -1).float()
            weight = tensors.get("weight")
            if weight is not None:
                w = weight.detach().to(device=feat.device, dtype=torch.float32)
                resid = target - feat @ w.t()
                scal["mismatch_sq"] = resid.double().square().sum(dim=1)
                scal["wd_sq"] = (feat @ w.t()).double().square().sum(dim=1)
            scal["target_sq"] = target.double().square().sum(dim=1)
        for key in ("ref_end", "student_start", "ref_start"):
            if tensors.get(key) is not None:
                state = tensors[key].reshape(feat.shape[0], -1).float()
                scal[key + "_sq"] = state.double().square().sum(dim=1)
        if tensors.get("ref_end") is not None and tensors.get("student_start") is not None:
            pass
        if tensors.get("token_weight") is not None:
            scal["token_weight"] = tensors["token_weight"].reshape(-1).double()
        torch.save({k: v.detach().to("cpu", torch.float32) for k, v in scal.items()},
                   os.path.join(out, stem + ".pt"))


def capture_solve(name: str, **tensors) -> None:
    """Inputs or result of the solve of ``name`` (captured layers only)."""
    if not capture_layer():
        return
    out = capture_dir()
    os.makedirs(out, exist_ok=True)
    layer = _STATE["layer"]
    stem = "L%02d.%s.%s" % (layer if layer is not None else -1, name, tensors.pop("kind", "solve"))
    payload = {
        key: (value.detach().to("cpu") if torch.is_tensor(value) else value)
        for key, value in tensors.items()
        if value is not None
    }
    torch.save(payload, os.path.join(out, stem + ".pt"))
