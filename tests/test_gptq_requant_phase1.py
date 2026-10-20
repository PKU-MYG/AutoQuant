"""GPTQ+ReQuant must reuse GPTQ Phase-1, then park Phase-2 on that Q/H."""

from __future__ import annotations

import os
import sys
import unittest

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auto_quant.kernels.gptq import GPTQ
from auto_quant.kernels.quant_primitives import WeightQuantizer
from auto_quant.kernels.requant import FPInputsCache, _run_requant_job


def _quantizer():
    q = WeightQuantizer()
    q.configure(bits=4, perchannel=True, sym=False, clip_scale_search=True)
    return q


class GPTQRequantPhase1Test(unittest.TestCase):
    def test_deferred_requant_publishes_same_phase1_as_gptq(self):
        torch.manual_seed(0)
        linear = nn.Linear(32, 16, bias=False)
        W0 = linear.weight.data.clone()
        H = torch.eye(32) * 4 + 0.25
        X = torch.randn(8, 32)

        gptq = GPTQ(linear)
        gptq.quantizer = _quantizer()
        gptq.H = H.clone()
        gptq.nsamples = 8
        gptq.fasterquant(blocksize=8, actorder=True, static_groups=True)
        q_gptq = linear.weight.data.clone()

        linear.weight.data.copy_(W0)
        gptq_rq = GPTQ(linear, use_dxxt=True)
        gptq_rq.quantizer = _quantizer()
        gptq_rq.H = H.clone()
        gptq_rq.nsamples = 8
        gptq_rq.fp_inp = [X.t().contiguous()]
        gptq_rq.add_batch(X.unsqueeze(0), None)
        # Restore a known Hessian so Phase-1 matches the GPTQ-only solve.
        gptq_rq.H = H.clone()
        gptq_rq.nsamples = 8
        gptq_rq.fasterquant(
            blocksize=8,
            actorder=True,
            static_groups=True,
            requant_sweeps=4,
            requant_candidates=2,
            requant_beta=0.25,
            requant_min_gain_eps=0.2,
            defer_requant=True,
            linear_name="proj",
        )
        self.assertTrue(
            torch.equal(linear.weight.data, q_gptq),
            "deferred ReQuant must write the same Phase-1 weights as GPTQ",
        )
        job = gptq_rq.take_pending_requant_job()
        self.assertIsNotNone(job)
        self.assertEqual(job.name, "proj")
        self.assertIsNotNone(job.invperm)

        _run_requant_job(job, device=torch.device("cpu"))
        self.assertFalse(torch.equal(linear.weight.data, q_gptq))

    def test_fp_cache_uses_forward_hook_on_linear_input(self):
        linear = nn.Linear(8, 4, bias=False)
        seen = []

        class _Wrap(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.module = inner

            def forward(self, x):
                seen.append(x.clone())
                return self.module(x + 1)

        wrap = _Wrap(linear)
        cache = FPInputsCache([["proj"]], device="cpu", names=["proj"])
        cache.add_hook({"proj": wrap})
        x = torch.randn(2, 8)
        wrap(x)
        cache.clear_hook()
        self.assertEqual(len(cache.fp_cache["proj"]), 1)
        # Hook is on wrap.module (the Linear), so the cached input is x+1.
        cached = cache.fp_cache["proj"][0]
        self.assertEqual(tuple(cached.shape), (8, 2))
        self.assertTrue(torch.allclose(cached.t(), (x + 1).float()))
        self.assertFalse(torch.allclose(cached.t(), seen[0].float()))


if __name__ == "__main__":
    unittest.main()
