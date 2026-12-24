# GPTQ weight quantization.
# Based on QuaRot (https://github.com/spcl/QuaRot) and the GPTQ paper/repo.

import logging
import pprint

import torch

from auto_quant.kernels.column_solver import ColumnGrids, factorize, solve_columns
from auto_quant.kernels.hessian import accumulate_hessian_, hessian_storage_device
from auto_quant.kernels.quant_primitives import replace_weight_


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
        W = self.layer.weight.data.clone().float()
        if not self.quantizer.ready():
            self.quantizer.find_params(W)
        # ``H`` can be shared by the members of a sequential group (identical inputs): the
        # factor is computed from a copy, once for all of them.
        factor = factorize(self.H, percdamp=percdamp, actorder=actorder, dev=self.dev)
        del self.H
        W[:, factor.dead] = 0
        grids = ColumnGrids(self.quantizer, W, groupsize=groupsize, static=static_groups, perm=factor.perm)
        if actorder:
            W = W[:, factor.perm]
        Q, W_int, Scale, Zero = solve_columns(
            W, factor.Hinv, grids, blocksize=blocksize, codes=export_to_et,
            params=export_to_et or (groupsize != -1 and not static_groups),
        )
        if actorder:
            Q = Q[:, factor.invperm]
        self.quantizer = grids.solved_quantizer(Scale, Zero, factor.invperm)

        if export_to_et:
            self.layer.register_buffer("int_weight", W_int.reshape(self.layer.weight.shape))
            self.layer.register_buffer("scale", Scale)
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
