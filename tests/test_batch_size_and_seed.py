"""Regression tests for calibration batching and deterministic rotation seeds."""

from __future__ import annotations

import copy
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from auto_quant.algorithms.transforms.rotation import RotationConfig
from auto_quant.algorithms.transforms.rotation.transform import RotationTransform
from auto_quant.calibration.data import build_calibration_batches
from auto_quant.calibration.driver import (
    _BlockContext,
    _forward_calibration_batches,
    _make_quantizer,
)
from auto_quant.kernels.gptq import GPTQ


class _IdentityBlock(nn.Module):
    def forward(self, hidden, *args, **kwargs):
        return (hidden,)


class _RotationAnalyzer:
    tie_word_embeddings = False
    head_dim = 2

    def supports_rotation(self):
        return True

    def get_layers(self):
        return []

    def rotates_values(self, block):
        return True


class BatchSizeAndSeedTest(unittest.TestCase):
    def test_build_calibration_batches_handles_incomplete_final_batch(self):
        samples = [torch.arange(6) + 10 * i for i in range(5)]
        batches = build_calibration_batches(samples, seqlen=6, batch_size=2)

        self.assertEqual([tuple(batch.shape) for batch in batches], [(2, 6), (2, 6), (1, 6)])
        torch.testing.assert_close(torch.cat(batches), torch.stack(samples))

    def test_forward_batches_resize_context_and_preserve_windows(self):
        activations = torch.randn(5, 4, 3)
        expected = activations.clone()
        context = _BlockContext(
            (),
            {
                "attention_mask": torch.ones(2, 1, 4, 4),
                "position_ids": torch.arange(4).unsqueeze(0),
            },
            batch_size=2,
        )

        _forward_calibration_batches(
            _IdentityBlock(),
            activations,
            range(5),
            context,
            0,
            torch.device("cpu"),
            update=True,
        )
        torch.testing.assert_close(activations, expected)
        _, final_kwargs = context.resized(0, 1)
        self.assertEqual(final_kwargs["attention_mask"].shape[0], 1)
        self.assertEqual(final_kwargs["position_ids"].shape[0], 1)

    def test_gptq_hessian_is_batch_size_invariant(self):
        torch.manual_seed(4)
        windows = torch.randn(5, 7, 8)
        sequential = GPTQ(nn.Linear(8, 4, bias=False))
        grouped = GPTQ(copy.deepcopy(sequential.layer))

        for window in windows:
            sequential.add_batch(window.unsqueeze(0), None)
        grouped.add_batch(windows[:2], None)
        grouped.add_batch(windows[2:4], None)
        grouped.add_batch(windows[4:], None)

        self.assertEqual(sequential.nsamples, grouped.nsamples)
        torch.testing.assert_close(sequential.H, grouped.H, rtol=1e-6, atol=1e-6)
        quant_config = SimpleNamespace(bits=4, sym=True, clip_scale_search=False)
        sequential.quantizer = _make_quantizer(quant_config)
        grouped.quantizer = _make_quantizer(quant_config)
        sequential.fasterquant(actorder=False)
        grouped.fasterquant(actorder=False)
        torch.testing.assert_close(sequential.layer.weight, grouped.layer.weight, rtol=0, atol=0)
        torch.testing.assert_close(
            sequential.quantizer.scale, grouped.quantizer.scale, rtol=0, atol=0
        )

    def test_rotation_seed_is_deterministic_and_rng_is_restored(self):
        draws = []

        def draw_rotation(*args, **kwargs):
            draws.append(torch.randint(0, 2**20, (4,)))

        models = [nn.Linear(2, 2) for _ in range(3)]
        rng_before = torch.random.get_rng_state()
        with (
            patch("auto_quant.modeling.analyzer.ModelAnalyzer", return_value=_RotationAnalyzer()),
            patch(
                "auto_quant.algorithms.transforms.rotation.transform._rotate_model",
                side_effect=draw_rotation,
            ),
            patch(
                "auto_quant.algorithms.transforms.rotation.transform._wrap_online_hadamard",
                return_value=0,
            ),
        ):
            config = RotationConfig(enabled=True, fuse_layer_norms=False, seed=17, online_compensation=True)
            RotationTransform(config).apply(models[0], device="cpu", checked=True)
            RotationTransform(config).apply(models[1], device="cpu", checked=True)
            RotationTransform(
                RotationConfig(enabled=True, fuse_layer_norms=False, seed=18, online_compensation=True)
            ).apply(models[2], device="cpu", checked=True)

        torch.testing.assert_close(draws[0], draws[1])
        self.assertFalse(torch.equal(draws[0], draws[2]))
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))

    def test_cli_accepts_seed(self):
        from auto_quant.config import ExperimentConfig

        script_path = Path(__file__).parents[1] / "scripts" / "run_quantization.py"
        spec = importlib.util.spec_from_file_location("run_quantization", script_path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)

        argv = [
            "run_quantization.py",
            "--pretrained-model",
            "model",
            "--quantized-model-dir",
            "output",
            "--seed",
            "23",
        ]
        with patch.object(sys, "argv", argv):
            self.assertEqual(module.get_args().seed, 23)

        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            ExperimentConfig.new(
                pretrained_model="model",
                output_dir="output",
                seed=31,
            ).save(str(config_path))
            with patch.object(
                sys, "argv", ["run_quantization.py", "--config", str(config_path)]
            ):
                self.assertEqual(module.get_args().seed, 31)


if __name__ == "__main__":
    unittest.main()
