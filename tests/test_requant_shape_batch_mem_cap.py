"""ReQuant shape-batch width must respect stack VRAM budget without changing math."""

from __future__ import annotations

import copy
import os
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

from auto_quant.kernels.requant import (
    ReQuantConfig,
    _RequantJob,
    _execute_requant_jobs,
    resolve_requant_shape_batch_size,
)


def _make_jobs(n: int, rows: int = 32, cols: int = 64, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    jobs = []
    for i in range(n):
        W = torch.randn(rows, cols, generator=g, dtype=torch.float32)
        scale = (torch.rand(rows, cols, generator=g) * 0.05 + 0.01).to(dtype=torch.float32)
        zero = torch.zeros_like(scale)
        W_int = torch.clamp(torch.round(W / scale), -8, 7).to(dtype=torch.float32)
        Q = W_int * scale
        X = torch.randn(cols, cols * 2, generator=g, dtype=torch.float32)
        H = (X @ X.t()) / X.shape[1]
        mod = nn.Linear(cols, rows, bias=False)
        mod.weight.data.copy_(Q)
        cfg = ReQuantConfig(num_sweeps=2, num_candidates=2, min_gain_eps=0.2, quiet=True)
        jobs.append(
            _RequantJob(
                name=f"mlp.experts.{i}.down_proj",
                mod=mod,
                W_orig=W.clone(),
                Q_w=Q.clone(),
                W_int=W_int.clone(),
                scale=scale.clone(),
                zero=zero.clone(),
                H_orig=H.clone(),
                dXXT=None,
                min_int=-8,
                max_int=7,
                cfg=copy.deepcopy(cfg),
                weight_dtype=mod.weight.dtype,
            )
        )
    return jobs


class TestRequantShapeBatchMemCap(unittest.TestCase):
    def test_tiny_budget_forces_batch_size_one(self):
        jobs = _make_jobs(8, rows=64, cols=128)
        self.assertEqual(resolve_requant_shape_batch_size("auto", jobs, max_bytes=1), 1)
        self.assertEqual(
            resolve_requant_shape_batch_size("auto", jobs, max_bytes=1 << 40),
            8,
        )
        self.assertEqual(resolve_requant_shape_batch_size(4, jobs, max_bytes=1), 1)

    def test_mem_cap_chunking_matches_serial(self):
        jobs = _make_jobs(6, rows=24, cols=48, seed=3)
        serial = [copy.deepcopy(j) for j in jobs]
        capped = [copy.deepcopy(j) for j in jobs]
        serial_out = _execute_requant_jobs(serial, workers=1, device=torch.device("cpu"))
        with patch.dict(os.environ, {"AUTOQUANT_REQUANT_STACK_MAX_BYTES": "1"}):
            capped_out = _execute_requant_jobs(
                capped, workers="auto", device=torch.device("cpu")
            )
        self.assertEqual([n for _, n in serial_out], [n for _, n in capped_out])
        for s, c in zip(serial, capped):
            self.assertTrue(torch.equal(s.mod.weight.data, c.mod.weight.data))


if __name__ == "__main__":
    unittest.main()
