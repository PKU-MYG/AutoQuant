"""Bit-exact pipeline checks against /home/mayongge/ReQuant (same tensors)."""

from __future__ import annotations

import os
import sys
import unittest

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from types import SimpleNamespace

from auto_quant.kernels.gptq import GPTQ
from auto_quant.kernels.quant_primitives import WeightQuantizer
from auto_quant.kernels.requant import (
    GPTQReQuant,
    ReQuantConfig,
    requant_from_config as aq_requant,
    requant_layer as aq_requant_layer,
    requant_sequential_waves,
)


def _load_requant_repo():
    rq_root = os.path.abspath(os.path.join(ROOT, "..", "ReQuant"))
    if not os.path.isdir(rq_root):
        return None
    sys.path.insert(0, rq_root)
    import importlib

    rq = importlib.import_module("requant")
    qu = importlib.import_module("utils.quant_utils")
    return rq, qu


class PipelineBitExactTest(unittest.TestCase):
    def test_add_batch_matches_requant_repo(self):
        loaded = _load_requant_repo()
        if loaded is None:
            self.skipTest("ReQuant repo not found")
        rq, _qu = loaded

        torch.manual_seed(0)
        linear = nn.Linear(16, 8, bias=False)
        X_fp = torch.randn(2, 4, 16)
        X_q = X_fp + 0.05 * torch.randn_like(X_fp)

        aq = GPTQ(linear, use_dxxt=True)
        ref = rq.GPTQReQuant(linear, use_dxxt=True, use_phase1_dxxt=False)
        fp = X_fp.reshape(-1, 16).t().contiguous()
        aq.fp_inp = [fp.clone()]
        ref.fp_inp = [fp.clone()]
        aq.add_batch(X_q, None)
        ref.add_batch(X_q, None)
        self.assertTrue(torch.equal(aq.H, ref.H))
        self.assertTrue(torch.equal(aq.dXXT, ref.dXXT))
        self.assertEqual(aq.nsamples, ref.nsamples)

    def test_phase1_q_matches_requant_repo(self):
        loaded = _load_requant_repo()
        if loaded is None:
            self.skipTest("ReQuant repo not found")
        rq, qu = loaded

        torch.manual_seed(1)
        linear = nn.Linear(24, 12, bias=False)
        W0 = linear.weight.data.clone()
        H = torch.eye(24) * 3.0 + 0.1

        aq_q = WeightQuantizer()
        aq_q.configure(bits=4, perchannel=True, sym=False, clip_scale_search=True)
        rq_q = qu.WeightQuantizer()
        rq_q.configure(bits=4, perchannel=True, sym=False, mse=True)
        aq_q.find_params(W0.float())
        rq_q.find_params(W0.float())
        self.assertTrue(torch.equal(aq_q.scale, rq_q.scale))
        self.assertTrue(torch.equal(aq_q.zero, rq_q.zero))

        aq = GPTQ(linear, use_dxxt=False)
        aq.quantizer = aq_q
        aq.H = H.clone()
        aq.nsamples = 4
        aq.fasterquant(blocksize=8, actorder=True, static_groups=True)
        q_aq = linear.weight.data.clone()

        linear.weight.data.copy_(W0)
        ref = rq.GPTQReQuant(linear, use_dxxt=False, use_phase1_dxxt=False)
        ref.quantizer = rq_q
        ref.H = H.clone()
        ref.nsamples = 4
        ref.fasterquant(
            blocksize=8,
            actorder=True,
            static_groups=True,
            requant_sweeps=0,
        )
        self.assertTrue(torch.equal(q_aq, linear.weight.data))

    def test_requant_solver_still_bit_exact(self):
        loaded = _load_requant_repo()
        if loaded is None:
            self.skipTest("ReQuant repo not found")
        rq, _qu = loaded

        torch.manual_seed(2)
        rows, cols = 16, 32
        W = torch.randn(rows, cols)
        Q = torch.randn(rows, cols)
        W_int = torch.randint(0, 15, (rows, cols)).float()
        Scale = torch.rand(rows, cols) * 0.1 + 0.01
        Zero = torch.randint(0, 8, (rows, cols)).float()
        H = torch.eye(cols) * 2 + 0.05 * torch.randn(cols, cols)
        H = H @ H.T
        dXXT = 0.01 * torch.randn(cols, cols)
        cfg_aq = ReQuantConfig(num_sweeps=2, num_candidates=2, beta=0.25, min_gain_eps=0.2)
        cfg_rq = rq.ReQuantConfig(
            num_sweeps=2, num_candidates=2, beta=0.25, min_gain_eps=0.2
        )
        q1, z1, n1 = aq_requant(W.clone(), Q.clone(), W_int.clone(), Scale.clone(), Zero.clone(), H.clone(), dXXT.clone(), 0, 15, cfg_aq)
        q2, z2, n2 = rq.requant_from_config(W.clone(), Q.clone(), W_int.clone(), Scale.clone(), Zero.clone(), H.clone(), dXXT.clone(), 0, 15, cfg_rq)
        self.assertTrue(torch.equal(q1, q2))
        self.assertTrue(torch.equal(z1, z2))
        self.assertEqual(n1, n2)

    def test_sequential_waves_match_requant_order(self):
        sequential = [
            ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            ["self_attn.o_proj"],
            ["mlp.experts.0.gate_proj", "mlp.experts.0.up_proj"],
            ["mlp.experts.0.down_proj"],
            ["mlp.experts.1.gate_proj", "mlp.experts.1.up_proj"],
            ["mlp.experts.1.down_proj"],
            ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"],
            ["mlp.shared_expert.down_proj"],
        ]
        waves = requant_sequential_waves(sequential)
        self.assertEqual(
            waves,
            [
                [["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]],
                [["self_attn.o_proj"]],
                [
                    ["mlp.experts.0.gate_proj", "mlp.experts.0.up_proj"],
                    ["mlp.experts.1.gate_proj", "mlp.experts.1.up_proj"],
                ],
                [
                    ["mlp.experts.0.down_proj"],
                    ["mlp.experts.1.down_proj"],
                ],
                [["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"]],
                [["mlp.shared_expert.down_proj"]],
            ],
        )

    def test_gptq_requant_fasterquant_matches_requant_repo(self):
        loaded = _load_requant_repo()
        if loaded is None:
            self.skipTest("ReQuant repo not found")
        rq, qu = loaded

        torch.manual_seed(3)
        linear = nn.Linear(20, 10, bias=False)
        W0 = linear.weight.data.clone()
        H = torch.eye(20) * 2.5 + 0.08
        X_fp = torch.randn(3, 5, 20)
        X_q = X_fp + 0.03 * torch.randn_like(X_fp)
        fp = X_fp.reshape(-1, 20).t().contiguous()

        aq_q = WeightQuantizer()
        aq_q.configure(bits=4, perchannel=True, sym=False, clip_scale_search=True)
        rq_q = qu.WeightQuantizer()
        rq_q.configure(bits=4, perchannel=True, sym=False, mse=True)
        aq_q.find_params(W0.float())
        rq_q.find_params(W0.float())
        self.assertTrue(torch.equal(aq_q.scale, rq_q.scale))
        self.assertTrue(torch.equal(aq_q.zero, rq_q.zero))

        aq = GPTQReQuant(linear, use_dxxt=True, use_phase1_dxxt=True)
        aq.quantizer = aq_q
        aq.H = H.clone()
        aq.nsamples = 0
        aq.fp_inp = [fp.clone()]
        aq.add_batch(X_q, None)
        aq.fasterquant(
            blocksize=8,
            actorder=True,
            static_groups=True,
            alpha=0.25,
            requant_sweeps=2,
            requant_candidates=2,
            requant_beta=0.3,
            requant_min_gain_eps=0.2,
        )
        q_aq = linear.weight.data.clone()

        linear.weight.data.copy_(W0)
        ref = rq.GPTQReQuant(linear, use_dxxt=True, use_phase1_dxxt=True)
        ref.quantizer = rq_q
        ref.H = H.clone()
        ref.nsamples = 0
        ref.fp_inp = [fp.clone()]
        ref.add_batch(X_q, None)
        ref.fasterquant(
            blocksize=8,
            actorder=True,
            static_groups=True,
            alpha=0.25,
            requant_sweeps=2,
            requant_candidates=2,
            requant_beta=0.3,
            requant_min_gain_eps=0.2,
        )
        self.assertTrue(torch.equal(q_aq, linear.weight.data))

    def test_requant_layer_matches_requant_repo(self):
        loaded = _load_requant_repo()
        if loaded is None:
            self.skipTest("ReQuant repo not found")
        rq, qu = loaded

        class TinyBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(8, 8, bias=False)
                self.fc2 = nn.Linear(8, 8, bias=False)

            def forward(
                self,
                hidden_states,
                attention_mask=None,
                position_ids=None,
                position_embeddings=None,
            ):
                return self.fc2(self.fc1(hidden_states))

        torch.manual_seed(4)
        src = TinyBlock()
        aq_block = TinyBlock()
        rq_block = TinyBlock()
        aq_block.load_state_dict(src.state_dict())
        rq_block.load_state_dict(src.state_dict())

        sequential = [["fc1"], ["fc2"]]
        inps = torch.randn(3, 4, 8)
        fp_weights = {
            "model.layers.0.fc1": src.fc1.weight.data.float().clone(),
            "model.layers.0.fc2": src.fc2.weight.data.float().clone(),
        }
        aq_quantizers = {}
        rq_quantizers = {}
        for name, mod in (("fc1", src.fc1), ("fc2", src.fc2)):
            aq_q = WeightQuantizer()
            aq_q.configure(bits=4, perchannel=True, sym=False, clip_scale_search=False)
            rq_q = qu.WeightQuantizer()
            rq_q.configure(bits=4, perchannel=True, sym=False, mse=False)
            W = mod.weight.data.float()
            aq_q.find_params(W)
            rq_q.find_params(W)
            q, _, _ = aq_q.fake_quantize(W)
            getattr(aq_block, name).weight.data = q.to(mod.weight.dtype)
            getattr(rq_block, name).weight.data = q.to(mod.weight.dtype)
            key = f"model.layers.0.{name}"
            aq_quantizers[key] = aq_q
            rq_quantizers[key] = rq_q

        fp_cache = {"fc1": [], "fc2": []}
        for j in range(inps.shape[0]):
            x = inps[j].unsqueeze(0)
            fp_cache["fc1"].append(x.reshape(-1, 8).t().contiguous())
            fp_cache["fc2"].append(src.fc1(x).reshape(-1, 8).t().contiguous())

        args = SimpleNamespace(
            requant_sweeps=2,
            requant_candidates=2,
            requant_beta=0.3,
            requant_min_gain_eps=0.2,
            requant_early_stop_consecutive_cols=0,
            percdamp=0.01,
        )
        full_aq = {"fc1": aq_block.fc1, "fc2": aq_block.fc2}
        full_rq = {"fc1": rq_block.fc1, "fc2": rq_block.fc2}
        aq_requant_layer(
            aq_block,
            full_aq,
            sequential,
            0,
            aq_quantizers,
            fp_weights,
            inps,
            None,
            None,
            None,
            args,
            torch.device("cpu"),
            fp_inputs_cache=fp_cache,
            forward_batch_size=1,
            context_batch_size=1,
        )
        rq.requant_layer(
            rq_block,
            full_rq,
            sequential,
            0,
            rq_quantizers,
            fp_weights,
            inps,
            None,
            None,
            None,
            args,
            torch.device("cpu"),
            fp_inputs_cache=fp_cache,
        )
        self.assertTrue(torch.equal(aq_block.fc1.weight.data, rq_block.fc1.weight.data))
        self.assertTrue(torch.equal(aq_block.fc2.weight.data, rq_block.fc2.weight.data))


if __name__ == "__main__":
    unittest.main()
