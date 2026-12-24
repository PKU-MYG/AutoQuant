"""Cross-layer validation candidate selector (``requant.cross_layer_val``).

Compares candidate quantized weight states for block l (always retaining
matched H-only Q0 as fallback) by executing actual forward passes on
independent validation windows through block l and then through the SAME
frozen subsequent FP Transformer block F_next = layers[l + 1] (or identity
for the final block l = L - 1):

    L_next(Q)      = (1/n_val) sum_t ||nu(F_next(Y_Q)_t) - nu(F_next(Y_f)_t)||^2
    e_next         = nu(F_next(Y_f)) - nu(F_next(Y_0))
    s_next(C)      = nu(F_next(Y_C)) - nu(F_next(Y_0))
    Gain_next(C)   = (1/n_val) sum_t (2 <e_next, s_next(C)> - ||s_next(C)||^2)
                   = L_next(Q_0) - L_next(Q_C)

Validation windows are strictly disjoint from the final test set.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn

from auto_quant.algorithms.quantization.act import act_quant_disabled, unwrap_weight_module
from auto_quant.kernels.dir_comp import get_block_rms_norm_eps, rms_normalize_dir
from auto_quant.modeling.block_replay import run_block as _run_block
from auto_quant.utils.host_memory import host_bank

logger = logging.getLogger("auto_quant")


def snapshot_block_weights(linears: Mapping[str, nn.Module]) -> dict[str, torch.Tensor]:
    """Snapshot all linear weights of a block on CPU (lightweight, ~450 MiB/candidate)."""
    snap: dict[str, torch.Tensor] = {}
    for name, mod in linears.items():
        w = unwrap_weight_module(mod).weight.data
        snap[name] = w.detach().to("cpu", copy=True)
    return snap


def restore_block_weights(linears: Mapping[str, nn.Module], snap: Mapping[str, torch.Tensor]) -> None:
    """Restore a candidate weight snapshot into ``linears`` in place."""
    for name, w_cpu in snap.items():
        mod = unwrap_weight_module(linears[name])
        mod.weight.data.copy_(w_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype))


#: Most tokens whose float64 rows are alive at once in :func:`directional_gains`.
_METRIC_TOKENS = 512


def _token_gains(nu_f: torch.Tensor, nu_0: torch.Tensor, nu_c: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Per token: the loss of Q0, the loss of QC and the gain of QC over Q0."""
    e_next = nu_f - nu_0
    s_next = nu_c - nu_0
    return (
        e_next.pow(2).sum(dim=-1),
        (nu_f - nu_c).pow(2).sum(dim=-1),
        2.0 * (e_next * s_next).sum(dim=-1) - s_next.pow(2).sum(dim=-1),
    )


def _mean_gain(loss_0: torch.Tensor, loss_c: torch.Tensor, gain: torch.Tensor) -> dict[str, float]:
    mean_0, mean_c = float(loss_0.mean().item()), float(loss_c.mean().item())
    return {
        "loss_0": mean_0,
        "loss_c": mean_c,
        "gain_formula": float(gain.mean().item()),
        "gain_direct": mean_0 - mean_c,
    }


def compute_cross_layer_gain(
    nu_f: torch.Tensor,  # [T, d] float64
    nu_0: torch.Tensor,  # [T, d] float64
    nu_c: torch.Tensor,  # [T, d] float64
) -> dict[str, float]:
    """Compute exact L_next(Q0), L_next(QC), and Gain_next(C)."""
    return _mean_gain(*_token_gains(nu_f, nu_0, nu_c))


def directional_gains(
    teacher: torch.Tensor, outputs: Mapping[str, torch.Tensor], fallback: str, eps: float
) -> dict[str, dict[str, float]]:
    """:func:`compute_cross_layer_gain` of every block output ``[..., d]`` against ``fallback``.

    The float64 directions of at most ``_METRIC_TOKENS`` tokens exist at a time;
    those of a whole validation set are 4.3 GB per output (64 windows of 2,048
    tokens, 4,096 features). The per-token values, and the means taken over
    all of them together, are bit for bit those of one pass.
    """
    d = teacher.shape[-1]
    teacher = teacher.reshape(-1, d)
    outputs = {name: y.reshape(-1, d) for name, y in outputs.items()}
    tokens = teacher.shape[0]
    count = max(1, math.ceil(tokens / _METRIC_TOKENS))
    edges = [tokens * k // count for k in range(count + 1)]
    parts: dict[str, list] = {name: [] for name in outputs}
    for a, b in zip(edges, edges[1:]):
        nu_f = rms_normalize_dir(teacher[a:b], eps)
        nu_0 = rms_normalize_dir(outputs[fallback][a:b], eps)
        for name, y in outputs.items():
            nu_c = nu_0 if name == fallback else rms_normalize_dir(y[a:b], eps)
            parts[name].append(_token_gains(nu_f, nu_0, nu_c))
    return {name: _mean_gain(*(torch.cat(column) for column in zip(*rows))) for name, rows in parts.items()}


class CrossLayerValidator:
    """Propagates an independent validation stream alongside calibration and selects
    among candidate block weight states using the frozen subsequent block F_next.
    """

    def __init__(
        self,
        val_inps: torch.Tensor,      # [N_val, seqlen, hidden] on CPU
        val_ctx: Any,                # BlockContext matching val_inps batch_size
        batch_size: int,
        device: Any = None,          # the GPU the blocks run on
    ):
        self.val_inps = host_bank(val_inps.shape, val_inps.dtype, near=device).copy_(val_inps)
        self.val_fp_inps = host_bank(val_inps.shape, val_inps.dtype, near=device).copy_(val_inps)
        self.val_ctx = val_ctx
        self.batch_size = max(1, int(batch_size))
        self.n_samples = int(val_inps.shape[0])
        self.history: list[dict[str, Any]] = []

    @torch.no_grad()
    def _run_through_block(
        self,
        block: nn.Module,
        inps_cpu: torch.Tensor,
        layer_idx: int,
        dev: torch.device,
    ) -> torch.Tensor:
        out_cpu = host_bank(inps_cpu.shape, inps_cpu.dtype, near=dev)
        for s0 in range(0, self.n_samples, self.batch_size):
            s1 = min(self.n_samples, s0 + self.batch_size)
            extra_args, kwargs = self.val_ctx.resized(layer_idx, s1 - s0, range(s0, s1))
            out = _run_block(block, inps_cpu[s0:s1], extra_args, kwargs, dev)
            out_cpu[s0:s1].copy_(out)
        return out_cpu

    @torch.no_grad()
    def select_candidate(
        self,
        *,
        layer_idx: int,
        layer: nn.Module,
        next_layer: Optional[nn.Module],
        analyzer,
        linears: Mapping[str, nn.Module],
        fp_weights: Mapping[str, torch.Tensor],
        candidates: Mapping[str, Mapping[str, torch.Tensor]],
        dev: torch.device,
        fallback_name: str = "h_only",
    ) -> tuple[str, dict[str, Any]]:
        """Evaluate all candidates on independent validation windows through block l
        and frozen F_next = next_layer (or identity on final block), select the best
        improving candidate (or fallback_name), commit it to ``layer``, and advance
        the validation streams.
        """
        if fallback_name not in candidates:
            raise ValueError(f"CrossLayerValidator requires fallback candidate {fallback_name!r}")
        t0 = time.time()
        eps_local = get_block_rms_norm_eps(analyzer, layer)
        eps_next = get_block_rms_norm_eps(analyzer, next_layer) if next_layer is not None else eps_local

        # 1. Forward teacher validation stream through original FP weights (and activations) of block l
        fp_snap = {
            name: fp_weights[f"model.layers.{layer_idx}.{name}"]
            for name in linears
            if f"model.layers.{layer_idx}.{name}" in fp_weights
        }
        restore_block_weights(linears, fp_snap)
        with act_quant_disabled(layer):
            Y_f = self._run_through_block(layer, self.val_fp_inps, layer_idx, dev)

        # 2. Forward each candidate through block l on current student val_inps
        Y_cands: dict[str, torch.Tensor] = {}
        for cname, csnap in candidates.items():
            restore_block_weights(linears, csnap)
            Y_cands[cname] = self._run_through_block(layer, self.val_inps, layer_idx, dev)

        # 3. Compute local directional gains on validation windows
        local_metrics = directional_gains(Y_f, Y_cands, fallback_name, eps_local)

        # 4. Forward Y_f and Y_cands through the SAME frozen subsequent block F_next
        if next_layer is not None:
            orig_dev = next(iter(next_layer.parameters())).device
            if orig_dev != dev:
                next_layer.to(dev)
            order = [fallback_name] + [cname for cname in Y_cands if cname != fallback_name]
            try:
                Z_f = self._run_through_block(next_layer, Y_f, layer_idx + 1, dev)
                Z_cands = {c: self._run_through_block(next_layer, Y_cands[c], layer_idx + 1, dev) for c in order}
            finally:
                if orig_dev != dev:
                    next_layer.to(orig_dev)
            next_metrics = directional_gains(Z_f, Z_cands, fallback_name, eps_next)
            del Z_f, Z_cands
        else:
            # Final layer: F_next = Id (normalized output feeds final RMSNorm + LM head)
            next_metrics = {k: dict(v) for k, v in local_metrics.items()}

        # 5. Select candidate maximizing Gain_next > 0, else fallback to H-only
        winner = fallback_name
        best_gain = 0.0
        for cname, m in next_metrics.items():
            if cname == fallback_name:
                continue
            if m["gain_formula"] > best_gain:
                best_gain = m["gain_formula"]
                winner = cname

        # 6. Commit winner weights and advance validation streams
        restore_block_weights(linears, candidates[winner])
        self.val_fp_inps.copy_(Y_f)
        self.val_inps.copy_(Y_cands[winner])

        record = {
            "layer": layer_idx,
            "has_next_block": next_layer is not None,
            "winner": winner,
            "best_gain_next": best_gain,
            "elapsed_s": round(time.time() - t0, 2),
            "local": local_metrics,
            "next": next_metrics,
        }
        self.history.append(record)
        cand_str = ", ".join(
            f"{k}: loc={local_metrics[k]['gain_formula']:+.3e} next={next_metrics[k]['gain_formula']:+.3e}"
            for k in candidates
            if k != fallback_name
        )
        logger.info(
            "layer %d: cross_layer_val winner=%s (%.1fs; %s)",
            layer_idx, winner, record["elapsed_s"], cand_str,
        )
        return winner, record
