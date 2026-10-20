"""CLI / config act_order defaults must keep MoE shape-batch available."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from auto_quant import GPTQConfig
from auto_quant.config import ExperimentConfig
from auto_quant.kernels.requant import gptq_phase1_supports_shape_batch


def _load_run_quantization():
    script_path = Path(__file__).parents[1] / "scripts" / "run_quantization.py"
    spec = importlib.util.spec_from_file_location("run_quantization", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestActOrderCliDefault(unittest.TestCase):
    def test_cli_default_matches_quant_config(self):
        module = _load_run_quantization()
        argv = [
            "run_quantization.py",
            "--pretrained-model",
            "model",
            "--quantized-model-dir",
            "output",
            "--algorithm",
            "gptq",
        ]
        with patch.object(sys, "argv", argv):
            args = module.get_args()
        self.assertFalse(args.act_order)
        self.assertFalse(GPTQConfig().act_order)

    def test_cli_act_order_flag_enables(self):
        module = _load_run_quantization()
        argv = [
            "run_quantization.py",
            "--pretrained-model",
            "model",
            "--quantized-model-dir",
            "output",
            "--algorithm",
            "gptq",
            "--act-order",
        ]
        with patch.object(sys, "argv", argv):
            args = module.get_args()
        self.assertTrue(args.act_order)

    def test_yaml_act_order_true_still_applies(self):
        module = _load_run_quantization()
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            ExperimentConfig.new(
                pretrained_model="model",
                output_dir="output",
                quant={"algorithm": "gptq", "act_order": True},
            ).save(str(config_path))
            with patch.object(
                sys, "argv", ["run_quantization.py", "--config", str(config_path)]
            ):
                args = module.get_args()
        self.assertTrue(args.act_order)

    def test_shape_batch_gate_rejects_act_order(self):
        wr = MagicMock()
        wr.H = object()
        wr.use_phase1_dxxt = False
        # MagicMock is not GPTQReQuant — gate checks isinstance first.
        from auto_quant.kernels.requant import GPTQReQuant

        self.assertFalse(
            gptq_phase1_supports_shape_batch(
                wr, groupsize=-1, actorder=True, static_groups=False
            )
        )
        # Real class instance with H set should pass only when actorder=False.
        real = GPTQReQuant.__new__(GPTQReQuant)
        real.H = object()
        real.use_phase1_dxxt = False
        self.assertTrue(
            gptq_phase1_supports_shape_batch(
                real, groupsize=-1, actorder=False, static_groups=False
            )
        )
        self.assertFalse(
            gptq_phase1_supports_shape_batch(
                real, groupsize=-1, actorder=True, static_groups=False
            )
        )


if __name__ == "__main__":
    unittest.main()
