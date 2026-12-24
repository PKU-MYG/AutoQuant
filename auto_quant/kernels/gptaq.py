# GPTAQ: extends GPTQ with the dXXT = (X_fp - X_q) @ X_q^T activation-aware
# correction term.

import logging
import pprint

import torch

from auto_quant.kernels.column_solver import ColumnGrids, factorize, solve_columns
from auto_quant.kernels.hessian import (
    accumulate_hessian_,
    gptaq_build_correction_P,
    hessian_storage_device,
    hessian_workspace_on_cpu,
)
from auto_quant.kernels.quant_primitives import replace_weight_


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
        W = self.layer.weight.data.clone().float()
        if not self.quantizer.ready():
            self.quantizer.find_params(W)

        # ``H`` and ``dXXT`` can be shared by the members of a sequential group (and with their
        # Phase-2 jobs): never write into them.
        factor = factorize(self.H, percdamp=percdamp, actorder=actorder, dev=self.dev)
        del self.H
        dead, perm, invperm = factor.dead, factor.perm, factor.invperm
        W[:, dead] = 0
        # The columns of ``dXXT`` on ``dead`` are already zero unless float32 underflow hid a
        # channel; only then is a private copy cleared.
        dXXT = self.dXXT
        del self.dXXT
        if bool(dead.any()) and bool(dXXT[:, dead].any()):
            dXXT = dXXT.clone()
            dXXT[:, dead] = 0
        grids = ColumnGrids(self.quantizer, W, groupsize=groupsize, static=static_groups, perm=perm)
        if actorder:
            W = W[:, perm]
            dXXT = dXXT[perm][:, perm]
        if hessian_workspace_on_cpu(self.columns, self.dev) and dXXT.is_cuda:
            dXXT = dXXT.cpu()
        P = gptaq_build_correction_P(dXXT, factor.Hinv, alpha, dev=self.dev, cols=self.columns)
        del dXXT
        Q, _, Scale, Zero = solve_columns(
            W, factor.Hinv, grids, P=P, blocksize=blocksize, params=groupsize != -1 and not static_groups,
        )
        if actorder:
            Q = Q[:, invperm]
        self.quantizer = grids.solved_quantizer(Scale, Zero, invperm)

        replace_weight_(self.layer, Q.reshape(self.layer.weight.shape))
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
