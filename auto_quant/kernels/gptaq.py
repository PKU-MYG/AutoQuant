# GPTAQ: extends GPTQ with the dXXT = (X_fp - X_q) @ X_q^T activation-aware
# correction term.

import copy
import logging
import pprint

import torch

from auto_quant.kernels.hessian import (
    accumulate_hessian_,
    cholesky_inverse_hessian,
    gptaq_build_correction_P,
    hessian_block_on_dev,
    hessian_storage_device,
    hessian_workspace_on_cpu,
)
from auto_quant.kernels.quant_primitives import (
    act_order_group_index,
    group_param_quantizer,
)


class GPTAQ:
    def __init__(self, layer):
        self.layer = layer
        self.dev = self.layer.weight.device
        self.rows, self.columns = layer.weight.shape
        hdev = hessian_storage_device(self.columns, self.dev)
        self.H = torch.zeros((self.columns, self.columns), device=hdev)
        self.dXXT = torch.zeros((self.columns, self.columns), device=hdev)
        self.nsamples = 0
        self.fp_inp = []

    def add_batch(self, inp, out):
        # Token-level count: for [B, T, d] use B*T (aligned with GPTQReQuant.add_batch).
        self.nsamples = accumulate_hessian_(
            self.H,
            self.nsamples,
            inp,
            dXXT=self.dXXT,
            fp_inp=self.fp_inp.pop(0) if self.fp_inp else None,
        )

    def fasterquant(
        self,
        blocksize=128,
        percdamp=0.01,
        groupsize=-1,
        actorder=False,
        static_groups=False,
        alpha=0.25,
    ):
        W = self.layer.weight.data.clone()
        W = W.float()

        if not self.quantizer.ready():
            self.quantizer.find_params(W)

        # IMPORTANT: H can be aliased by sibling modules in grouped quantization.
        # Clone to keep each module's damping/dead-fix local.
        H = self.H.clone()
        del self.H
        if (H == 0).all():  # Fall back to RTN if no calibration data is provided
            H = torch.eye(self.columns, device=H.device, dtype=H.dtype)
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        # ``dXXT`` may be shared with the sibling linears of a sequential group
        # (and with their Phase-2 jobs): never write into it. Its columns on
        # ``dead`` are already zero unless float32 underflow hid a channel;
        # only then is a private copy cleared.
        if bool(dead.any()) and bool(self.dXXT[:, dead].any()):
            self.dXXT = self.dXXT.clone()
            self.dXXT[:, dead] = 0

        if static_groups:
            groups = []
            for i in range(0, self.columns, groupsize):
                quantizer = copy.deepcopy(self.quantizer)
                quantizer.find_params(W[:, i : (i + groupsize)])
                groups.append(quantizer)

        if actorder:
            perm = torch.argsort(torch.diag(H), descending=True)
            W = W[:, perm]
            H = H[perm][:, perm]
            self.dXXT = self.dXXT[perm][:, perm]
            invperm = torch.argsort(perm)

        Q = torch.zeros_like(W)
        # Grouped solves refit the quantizer per group; keep every group's params.
        if groupsize != -1:
            Scale = torch.zeros_like(W)
            Zero = torch.zeros_like(W)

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

        dXXT = self.dXXT
        del self.dXXT
        if hessian_workspace_on_cpu(self.columns, self.dev) and dXXT.is_cuda:
            dXXT = dXXT.cpu()
        P = gptaq_build_correction_P(dXXT, Hinv, alpha, dev=self.dev, cols=self.columns)
        del dXXT

        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Hinv1 = hessian_block_on_dev(Hinv[i1:i2, i1:i2], self.dev)
            P1 = hessian_block_on_dev(P[i1:i2, i1:i2], self.dev)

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
                    Scale[:, i1 + i] = self.quantizer.scale.flatten()
                    Zero[:, i1 + i] = self.quantizer.zero.flatten()

                q = self.quantizer.quantize(w.unsqueeze(1)).flatten()
                Q1[:, i] = q

                err1 = (w - q) / d
                W1[:, i:] -= (
                    err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                    - w.unsqueeze(1).matmul(P1[i, i:].unsqueeze(0))
                )
                Err1[:, i] = err1

            Q[:, i1:i2] = Q1

            h_tail = hessian_block_on_dev(Hinv[i1:i2, i2:], self.dev)
            p_tail = hessian_block_on_dev(P[i1:i2, i2:], self.dev)
            W[:, i2:] -= Err1.matmul(h_tail) - W1.matmul(p_tail)

        if actorder:
            Q = Q[:, invperm]

        if groupsize != -1:
            if actorder:
                Scale = Scale[:, invperm]
                Zero = Zero[:, invperm]
            self.quantizer = group_param_quantizer(
                self.quantizer,
                Scale,
                Zero,
                groupsize,
                g_idx=act_order_group_index(
                    invperm if actorder else None, groupsize, actorder, static_groups
                ),
            )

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

    def free(self):
        # Drop refs only; gc / empty_cache belong at layer or stage boundaries.
        self.H = None
        self.dXXT = None
