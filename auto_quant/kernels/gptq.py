# GPTQ weight quantization.
# Based on QuaRot (https://github.com/spcl/QuaRot) and the GPTQ paper/repo.

import copy
import logging
import pprint

import torch

from auto_quant.kernels.hessian import (
    accumulate_hessian_,
    cholesky_inverse_hessian,
    hessian_block_on_dev,
    hessian_storage_device,
)
from auto_quant.kernels.quant_primitives import (
    act_order_group_index,
    group_param_quantizer,
)


class GPTQ:
    def __init__(self, layer):
        self.layer = layer
        self.dev = self.layer.weight.device
        self.rows, self.columns = layer.weight.shape
        hdev = hessian_storage_device(self.columns, self.dev)
        self.H = torch.zeros((self.columns, self.columns), device=hdev)
        self.nsamples = 0

    def add_batch(self, inp, out):
        # Token-normalized, accumulated on the Hessian storage device.
        self.nsamples = accumulate_hessian_(self.H, self.nsamples, inp)

    def fasterquant(
        self,
        blocksize=128,
        percdamp=0.01,
        groupsize=-1,
        actorder=False,
        static_groups=False,
        export_to_et=False,
    ):
        W = self.layer.weight.data.clone()
        W = W.float()
        # Per-column scales / codes are only consumed by grouped solves and
        # ``export_to_et``; per-channel solves skip their bookkeeping.
        track_scale = groupsize != -1 or export_to_et
        Scale = torch.zeros_like(W) if track_scale else None
        W_int = torch.zeros_like(W) if export_to_et else None
        # Grouped solves refit the quantizer per group; keep every group's zero.
        Zero = torch.zeros_like(W) if groupsize != -1 else None

        if not self.quantizer.ready():
            self.quantizer.find_params(W)

        # ``H`` can be shared by the members of a sequential group (identical
        # inputs); damping and the dead-column fix below must stay local.
        H = self.H.clone()
        del self.H
        if (H == 0).all():  # Fall back to RTN if no calibration data is provided
            H = torch.eye(self.columns, device=H.device, dtype=H.dtype)
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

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
            invperm = torch.argsort(perm)

        Q = torch.zeros_like(W)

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
            W_int1 = torch.zeros_like(W1) if W_int is not None else None
            Scale1 = torch.zeros_like(W1) if Scale is not None else None
            Zero1 = torch.zeros_like(W1) if Zero is not None else None
            Err1 = torch.zeros_like(W1)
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
                if W_int1 is not None:
                    W_int1[:, i] = int_weight.flatten()
                if Scale1 is not None:
                    Scale1[:, i] = scale.flatten()
                if Zero1 is not None:
                    Zero1[:, i] = self.quantizer.zero.to(scale).expand_as(scale).flatten()

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            Q[:, i1:i2] = Q1
            if W_int is not None:
                W_int[:, i1:i2] = W_int1
            if Scale is not None:
                Scale[:, i1:i2] = Scale1
            if Zero is not None:
                Zero[:, i1:i2] = Zero1

            W[:, i2:] -= Err1.matmul(hessian_block_on_dev(Hinv[i1:i2, i2:], self.dev))

        if self.dev.type == "cuda":
            torch.cuda.synchronize()

        if actorder:
            Q = Q[:, invperm]

        if groupsize != -1:
            group_scale, group_zero = Scale, Zero
            if actorder:
                group_scale = group_scale[:, invperm]
                group_zero = group_zero[:, invperm]
            self.quantizer = group_param_quantizer(
                self.quantizer,
                group_scale,
                group_zero,
                groupsize,
                g_idx=act_order_group_index(
                    invperm if actorder else None, groupsize, actorder, static_groups
                ),
            )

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

    def free(self):
        # Drop refs only; gc / empty_cache belong at layer or stage boundaries.
        self.H = None
