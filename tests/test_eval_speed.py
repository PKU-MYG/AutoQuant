"""CPU tests for ``eval.speed`` / speed-mode wiring (no model weights needed)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.checkpoint import EvalCheckpointConfig
from eval.runner import parse_eval_mode
from eval.speed import (
    LogitStats,
    SpeedConfig,
    SpeedTolerances,
    check_speed_support,
    default_w4a16_dir,
    export_check,
    judge_checks,
    prompt_batch,
    resolve_bf16_model,
    speedups_vs_bf16,
    teacher_forced_compare,
)


class ParseEvalModeTest(unittest.TestCase):
    def test_aliases_and_combinations(self):
        self.assertEqual(parse_eval_mode("ppl"), {"ppl"})
        self.assertEqual(parse_eval_mode("both"), {"ppl", "qa"})
        self.assertEqual(parse_eval_mode("all"), {"ppl", "qa", "speed"})
        self.assertEqual(parse_eval_mode("ppl, speed"), {"ppl", "speed"})
        self.assertEqual(parse_eval_mode("both,speed"), {"ppl", "qa", "speed"})

    def test_rejects_unknown_and_empty(self):
        with self.assertRaises(ValueError):
            parse_eval_mode("ppl,latency")
        with self.assertRaises(ValueError):
            parse_eval_mode(" , ")


class SpeedConfigTest(unittest.TestCase):
    def test_validation(self):
        with self.assertRaises(ValueError):
            SpeedConfig(modes=("w4a16_graph", "vllm"))
        with self.assertRaises(ValueError):
            SpeedConfig(gen_tokens=1)

    def test_needs_fake_quant(self):
        self.assertTrue(SpeedConfig().needs_fake_quant)
        self.assertFalse(SpeedConfig(check_windows=0).needs_fake_quant)
        self.assertFalse(SpeedConfig(check_windows=0, modes=("w4a16_graph", "bf16_hf")).needs_fake_quant)


class LogitStatsTest(unittest.TestCase):
    def test_identical_logits(self):
        x = torch.randn(5, 32)
        s = LogitStats()
        s.update(x, x.clone())
        r = s.result()
        self.assertEqual(r["tokens"], 5)
        self.assertEqual(r["top1_agreement"], 1.0)
        self.assertAlmostEqual(r["kl_mean"], 0.0, places=6)
        self.assertEqual(r["max_abs_logit_diff"], 0.0)

    def test_matches_torch_kl_and_counts_flips(self):
        torch.manual_seed(0)
        ref = torch.randn(2, 3, 50)
        test = ref + 0.3 * torch.randn_like(ref)
        test[0, 0] = ref[0, 0]
        test[0, 0, ref[0, 0].argmax()] -= 100.0  # force one top-1 flip
        s = LogitStats()
        s.update(ref, test)
        r = s.result()
        lp_ref = torch.log_softmax(ref.reshape(-1, 50), -1)
        lp_test = torch.log_softmax(test.reshape(-1, 50), -1)
        kl = torch.nn.functional.kl_div(lp_test, lp_ref, log_target=True, reduction="none").sum(-1)
        self.assertAlmostEqual(r["kl_mean"], float(kl.mean()), places=5)
        self.assertAlmostEqual(r["kl_max"], float(kl.max()), places=5)
        flips = int((ref.reshape(-1, 50).argmax(-1) != test.reshape(-1, 50).argmax(-1)).sum())
        self.assertGreaterEqual(flips, 1)
        self.assertAlmostEqual(r["top1_agreement"], 1 - flips / 6)


class _FakeDecoder:
    """Logits = embedding row of the last fed token (+ optional per-step perturbation)."""

    def __init__(self, table: torch.Tensor, noise: float = 0.0):
        self.table = table
        self.noise = noise
        self.fed: list[torch.Tensor] = []

    def prefill(self, ids: torch.Tensor) -> torch.Tensor:
        self.fed = []
        return self.table[ids[:, -1]]

    def step_logits(self, token: torch.Tensor) -> torch.Tensor:
        self.fed.append(token.clone())
        return self.table[token[:, 0]] + self.noise * len(self.fed)


class TeacherForcedCompareTest(unittest.TestCase):
    def test_feeds_reference_greedy_tokens_to_both(self):
        torch.manual_seed(0)
        table = torch.randn(16, 16)
        ref, test = _FakeDecoder(table), _FakeDecoder(table, noise=1e-3)
        ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
        r = teacher_forced_compare(ref, test, ids, steps=5)
        self.assertEqual(r["tokens"], 10)
        self.assertEqual(r["top1_agreement"], 1.0)
        self.assertEqual(len(ref.fed), 5)
        for a, b in zip(ref.fed, test.fed):
            self.assertTrue(torch.equal(a, b))
        expected = table[ids[:, -1]].argmax(-1, keepdim=True)
        self.assertTrue(torch.equal(ref.fed[0], expected))
        self.assertTrue(torch.equal(ref.fed[1], table[expected[:, 0]].argmax(-1, keepdim=True)))


class ChecksTest(unittest.TestCase):
    def test_export_check(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(export_check({"exact_match": True, "source": d}, d)["passed"])
            self.assertFalse(export_check({"exact_match": False, "source": d}, d)["passed"])
            other = export_check({"exact_match": True, "source": "/elsewhere"}, d)
            self.assertFalse(other["source_matches"])
            self.assertFalse(other["passed"])

    def test_judge_checks_uses_tolerances(self):
        tol = SpeedTolerances()
        with tempfile.TemporaryDirectory() as d:
            meta = {"exact_match": True, "source": d}
            good = {"ppl_rel_diff": 0.001, "kl_mean": 1e-3, "top1_agreement": 0.99}
            case_ok = {"kl_mean": 1e-4, "top1_agreement": 1.0}
            case_bad = {"kl_mean": 0.5, "top1_agreement": 0.6}
            checks = judge_checks(meta, d, {"int4_vs_fake_quant": good, "decode_checks": [case_ok]}, tol)
            self.assertTrue(all(c["passed"] for c in checks.values()))
            checks = judge_checks(
                meta, d, {"int4_vs_fake_quant": {**good, "ppl_rel_diff": 0.2}, "decode_checks": [case_ok, case_bad]}, tol
            )
            self.assertFalse(checks["int4_vs_fake_quant"]["passed"])
            self.assertFalse(checks["fused_vs_reference"]["passed"])
            checks = judge_checks(meta, d, {"decode_checks": []}, tol)
            self.assertEqual(set(checks), {"export_exact"})

    def test_speedups(self):
        row = dict(batch_size=1, prompt_len=128)
        results = [
            {**row, "mode": "bf16_hf", "tps": 10.0, "decode_tok_s": 12.0, "ttft_ms": 200.0, "memory_gb": 60.0},
            {**row, "mode": "w4a16_graph", "tps": 200.0, "decode_tok_s": 240.0, "ttft_ms": 100.0, "memory_gb": 20.0},
            {**row, "prompt_len": 1024, "mode": "w4a16_graph", "tps": 1.0, "decode_tok_s": 1.0, "ttft_ms": 1.0,
             "memory_gb": 1.0},
        ]
        (s,) = speedups_vs_bf16(results)
        self.assertEqual((s["mode"], s["prompt_len"]), ("w4a16_graph", 128))
        self.assertAlmostEqual(s["tps_x"], 20.0)
        self.assertAlmostEqual(s["decode_x"], 20.0)
        self.assertAlmostEqual(s["ttft_x"], 2.0)
        self.assertAlmostEqual(s["memory_x"], 3.0)


class SupportTest(unittest.TestCase):
    def _ckpt(self, d: str, model_type: str) -> str:
        Path(d, "config.json").write_text(json.dumps({"model_type": model_type}))
        return d

    def test_rejects_non_qwen35_moe(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "Qwen3.5-MoE"):
                check_speed_support(self._ckpt(d, "llama"), EvalCheckpointConfig(quant_model=d))

    def test_rejects_activation_quant(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "weight-only"):
                check_speed_support(self._ckpt(d, "qwen3_5_moe"), EvalCheckpointConfig(quant_model=d, a_bits=8))

    def test_resolve_bf16_model(self):
        with tempfile.TemporaryDirectory() as fp, tempfile.TemporaryDirectory() as pre:
            self.assertEqual(resolve_bf16_model(fp, pre), fp)
            self.assertEqual(resolve_bf16_model(None, pre), pre)
        self.assertEqual(resolve_bf16_model(None, "Qwen/Qwen3.5-35B-A3B"), "Qwen/Qwen3.5-35B-A3B")
        with self.assertRaisesRegex(ValueError, "--fp-model"):
            resolve_bf16_model(None, None)
        with self.assertRaisesRegex(ValueError, "does not exist"):
            resolve_bf16_model(None, "/nonexistent/Qwen3.5-35B-A3B")

    def test_default_dir_and_prompt_batch(self):
        self.assertEqual(default_w4a16_dir("/a/b/run").name, "run-w4a16")
        corpus = torch.arange(100).unsqueeze(0)
        ids = prompt_batch(corpus, 2, 10, "cpu")
        self.assertEqual(ids.tolist()[1], list(range(10, 20)))
        with self.assertRaises(ValueError):
            prompt_batch(corpus, 4, 30, "cpu")


if __name__ == "__main__":
    unittest.main()
