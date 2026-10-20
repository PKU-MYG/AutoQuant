# GPTQ weight quantization.
# Based on QuaRot (https://github.com/spcl/QuaRot) and the GPTQ paper/repo.
# Optional Phase-2 ReQuant parks on the same Phase-1 Q / H (no class switch).

from __future__ import annotations

import copy
import logging
import math
import pprint

import torch

from auto_quant.kernels.hessian import (
    cholesky_inverse_hessian,
    hessian_block_on_dev,
)


class GPTQ:
    def __init__(self, layer, use_dxxt: bool = False):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data.clone()
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        # Same as ReQuant GPTQReQuant: accumulate H on the linear's device.
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.use_dxxt = bool(use_dxxt)
        self.dXXT = (
            torch.zeros((self.columns, self.columns), device=self.dev)
            if self.use_dxxt
            else None
        )
        self.nsamples = 0
        self.fp_inp = []
        self._pending_requant = None

    def add_batch(self, inp, out):
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        # Normalize by tokens so batched and one-window-at-a-time collection
        # produce the same Hessian, including uneven final batches.
        tmp = inp.shape[0] * inp.shape[1]
        inp = inp.reshape((-1, inp.shape[-1]))
        inp = inp.t()
        factor = self.nsamples / (self.nsamples + tmp)
        self.H *= factor
        if self.use_dxxt:
            self.dXXT *= factor
        self.nsamples += tmp
        # ReQuant GPTQReQuant.add_batch: float on the activation device, then GEMM.
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        if inp.device != self.H.device:
            inp = inp.to(self.H.device)
        self.H += inp.matmul(inp.t())
        if self.use_dxxt and self.fp_inp:
            fp_row = self.fp_inp[0].float()
            if fp_row.device != inp.device:
                fp_row = fp_row.to(inp.device)
            dX = fp_row * math.sqrt(2 / self.nsamples) - inp
            self.dXXT += dX.matmul(inp.t())
            del self.fp_inp[0]

    def fasterquant(
        self,
        blocksize=128,
        percdamp=0.01,
        groupsize=-1,
        actorder=False,
        static_groups=False,
        export_to_et=False,
        requant_sweeps=0,
        requant_candidates=2,
        requant_anchor_lambda=0.0,
        requant_beta=0.3,
        requant_min_gain_eps=0.2,
        requant_early_stop_consecutive_cols=0,
        defer_requant: bool = False,
        linear_name: str = "",
    ):
        W = self.layer.weight.data.clone()
        W = W.float()
        Scale = self.layer.weight.data.clone()
        Scale = Scale.float()
        W_int = self.layer.weight.data.clone()
        W_int = W_int.float()

        if not self.quantizer.ready():
            self.quantizer.find_params(W)

        need_requant = requant_sweeps > 0
        defer_requant = bool(defer_requant and need_requant and not export_to_et)
        self._pending_requant = None

        # Clone: shared q/k/v Hessians must not be damped in place (ReQuant).
        H = self.H.clone()
        del self.H
        if (H == 0).all():  # Fall back to RTN if no calibration data is provided
            H = torch.eye(self.columns, device=H.device, dtype=H.dtype)
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        if self.use_dxxt:
            self.dXXT[:, dead] = 0

        if static_groups:
            groups = []
            for i in range(0, self.columns, groupsize):
                quantizer = copy.deepcopy(self.quantizer)
                quantizer.find_params(W[:, i : (i + groupsize)])
                groups.append(quantizer)

        invperm = None
        if actorder:
            perm = torch.argsort(torch.diag(H), descending=True)
            W = W[:, perm]
            H = H[perm][:, perm]
            if self.use_dxxt:
                self.dXXT = self.dXXT[perm][:, perm]
            invperm = torch.argsort(perm)

        # Undamped H / FP W for Phase-2, same column basis as Phase-1 Q.
        H_undamped = H.clone() if need_requant else None
        W_orig = W.clone() if need_requant else None
        dXXT_saved = (
            self.dXXT.clone() if (need_requant and self.use_dxxt) else None
        )
        if self.dXXT is not None:
            del self.dXXT
            self.dXXT = None

        Losses = torch.zeros_like(W)
        Q = torch.zeros_like(W)
        Zero = torch.zeros_like(W) if need_requant else None
        if need_requant:
            maxq_i = int(self.quantizer.maxq.item())
            if self.quantizer.sym:
                min_int, max_int = -(maxq_i + 1), maxq_i
            else:
                min_int, max_int = 0, maxq_i
        else:
            min_int = max_int = 0

        damp_percent = percdamp
        damp_auto_increment = 0.0015
        while 1 > damp_percent > 0:
            try:
                damp = damp_percent * torch.mean(torch.diag(H))
                diag = torch.arange(self.columns, device=H.device)
                H[diag, diag] += damp

                Hinv = cholesky_inverse_hessian(H, dev=self.dev)
                break
            except torch._C._LinAlgError:
                logging.warning(
                    f"Quantization: Current `damp_percent = {damp_percent:.5f}` is too low, "
                    f"auto-incrementing by `{damp_auto_increment:.5f}`"
                )
                damp_percent += damp_auto_increment

        if not (0 < damp_percent < 1):
            raise ValueError(
                f"Quantization: `damp_percent` must between 0 and 1. current is {damp_percent}"
            )

        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            W_int1 = torch.zeros_like(W1)
            Scale1 = torch.zeros_like(W1).to(Scale.dtype)
            Zero1 = torch.zeros_like(W1) if need_requant else None
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)
            Hinv1 = hessian_block_on_dev(Hinv[i1:i2, i1:i2], self.dev)

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if groupsize != -1:
                    if not static_groups:
                        if (i1 + i) % groupsize == 0:
                            self.quantizer.find_params(
                                W[:, (i1 + i) : (i1 + i + groupsize)]
                            )
                    else:
                        idx = i1 + i
                        if actorder:
                            idx = perm[idx]
                        self.quantizer = groups[idx // groupsize]

                q, int_weight, scale = self.quantizer.fake_quantize(w.unsqueeze(1))
                Q1[:, i] = q.flatten()
                q = q.flatten()
                W_int1[:, i] = int_weight.flatten()
                Scale1[:, i] = scale.flatten()
                if need_requant:
                    zbuf = self.quantizer.zero.to(w.device)
                    if zbuf.shape != scale.shape:
                        zbuf = zbuf.expand_as(scale)
                    Zero1[:, i] = zbuf.flatten()

                Losses1[:, i] = (w - q) ** 2 / d**2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            Q[:, i1:i2] = Q1
            W_int[:, i1:i2] = W_int1
            Scale[:, i1:i2] = Scale1
            if need_requant:
                Zero[:, i1:i2] = Zero1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(hessian_block_on_dev(Hinv[i1:i2, i2:], self.dev))

        if self.dev.type == "cuda":
            torch.cuda.synchronize()

        if need_requant:
            from auto_quant.kernels.requant import ReQuantConfig, _RequantJob, requant_from_config

            has_dXXT = dXXT_saved is not None and not (dXXT_saved == 0).all()
            dXXT_refine = dXXT_saved if has_dXXT else None
            rq_cfg = ReQuantConfig(
                num_sweeps=requant_sweeps,
                num_candidates=requant_candidates,
                beta=requant_beta,
                lambda_anchor=requant_anchor_lambda,
                min_gain_eps=requant_min_gain_eps,
                early_stop_consecutive_cols=requant_early_stop_consecutive_cols,
            )
            job_invperm = invperm.detach().cpu() if actorder else None
            if defer_requant:
                self._pending_requant = _RequantJob(
                    name=linear_name or "linear",
                    mod=self.layer,
                    W_orig=W_orig.detach().to("cpu").contiguous(),
                    Q_w=Q.detach().to("cpu").contiguous(),
                    W_int=W_int.detach().to("cpu").contiguous(),
                    scale=Scale.detach().to("cpu").contiguous(),
                    zero=Zero.detach().to("cpu").contiguous(),
                    H_orig=H_undamped.detach().to("cpu").contiguous(),
                    dXXT=(
                        dXXT_refine.detach().to("cpu").contiguous()
                        if dXXT_refine is not None
                        else None
                    ),
                    min_int=min_int,
                    max_int=max_int,
                    cfg=rq_cfg,
                    weight_dtype=self.layer.weight.data.dtype,
                    invperm=job_invperm,
                )
                if actorder:
                    Q = Q[:, invperm]
                del W_orig, H_undamped
                if dXXT_saved is not None:
                    del dXXT_saved
            else:
                Q, W_int, _n_upd = requant_from_config(
                    W_orig, Q, W_int, Scale, Zero, H_undamped, dXXT_refine,
                    min_int, max_int, rq_cfg,
                )
                if actorder:
                    Q = Q[:, invperm]
                    W_int = W_int[:, invperm]
                    Scale = Scale[:, invperm]
                    Zero = Zero[:, invperm]
                del W_orig, H_undamped
                if dXXT_saved is not None:
                    del dXXT_saved
        elif actorder:
            Q = Q[:, invperm]

        if export_to_et:
            self.layer.register_buffer("int_weight", W_int.reshape(self.layer.weight.shape))
            self.layer.register_buffer("scale", Scale)
        self.layer.weight.data = Q.reshape(self.layer.weight.shape).to(
            self.layer.weight.data.dtype
        )
        if torch.any(torch.isnan(self.layer.weight.data)):
            logging.warning("NaN in weights")

            pprint.pprint(
                {
                    "bits": self.quantizer.bits,
                    "scale": self.quantizer.scale,
                    "zero": self.quantizer.zero,
                }
            )
            raise ValueError("NaN in weights")

    def take_pending_requant_job(self):
        job = self._pending_requant
        self._pending_requant = None
        return job

    def drop_solve_buffers(self) -> None:
        self.H = None
        self.dXXT = None
        self._pending_requant = None
        self.fp_inp = []

    def free(self):
        # Drop refs only; gc / empty_cache belong at layer or stage boundaries.
        self.drop_solve_buffers()
        self.Losses = None
