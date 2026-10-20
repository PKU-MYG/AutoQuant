"""Legacy QuantConfig YAML keys must remap onto ``clip_scale_search``."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auto_quant.config import ExperimentConfig, QuantConfig
from auto_quant.exceptions import AutoQuantConfigurationError


class QuantConfigAliasTest(unittest.TestCase):
    def test_w_clip_alias(self):
        cfg = QuantConfig.new(w_clip=False)
        self.assertFalse(cfg.clip_scale_search)

    def test_mse_alias(self):
        cfg = QuantConfig.new(mse=False)
        self.assertFalse(cfg.clip_scale_search)

    def test_explicit_clip_scale_search_wins(self):
        cfg = QuantConfig.new(w_clip=False, clip_scale_search=True)
        self.assertTrue(cfg.clip_scale_search)

    def test_nested_experiment_yaml_quant_block(self):
        cfg = ExperimentConfig.new(quant={"algorithm": "gptq", "w_clip": False})
        self.assertEqual(cfg.quant.algorithm, "gptq")
        self.assertFalse(cfg.quant.clip_scale_search)

    def test_unknown_field_still_rejected(self):
        with self.assertRaises(AutoQuantConfigurationError):
            QuantConfig.new(not_a_real_field=True)


if __name__ == "__main__":
    unittest.main()
