"""GPTQ (vLLM Marlin) export of a fake-quant checkpoint: packing layout and a tiny end-to-end run."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auto_quant.export.gptq_checkpoint import (  # noqa: E402
    METADATA_FILE,
    export_gptq_checkpoint,
    pack_gptq_int4,
    unpack_gptq_int4,
)
from auto_quant.kernels.quant_primitives import WeightQuantizer  # noqa: E402


def _fake_quant(w: torch.Tensor) -> tuple[torch.Tensor, WeightQuantizer]:
    qz = WeightQuantizer()
    qz.configure(4, perchannel=True, sym=True)
    qz.find_params(w)
    q = torch.clamp(torch.round(w / qz.scale), -8, 7)
    return (q * qz.scale).to(torch.bfloat16), qz


def _write_checkpoint(root: Path, *, rotated: bool = False) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    E, H, I, N = 2, 32, 16, 24
    tensors, quantizers = {}, {}
    w, qz = _fake_quant(torch.randn(N, H))
    tensors["model.layers.0.self_attn.q_proj.weight"] = w
    quantizers["model.layers.0.self_attn.q_proj"] = qz
    gate_up, down = [], []
    for e in range(E):
        g, qg = _fake_quant(torch.randn(I, H))
        u, qu = _fake_quant(torch.randn(I, H))
        d, qd = _fake_quant(torch.randn(H, I))
        gate_up.append(torch.cat([g, u]))
        down.append(d)
        for p, q in (("gate_proj", qg), ("up_proj", qu), ("down_proj", qd)):
            quantizers[f"model.layers.0.mlp.experts.{e}.{p}"] = q
    tensors["model.layers.0.mlp.experts.gate_up_proj"] = torch.stack(gate_up)
    tensors["model.layers.0.mlp.experts.down_proj"] = torch.stack(down)
    tensors["model.norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
    tensors["mtp.fc.weight"] = torch.zeros(H, H, dtype=torch.bfloat16)
    save_file(tensors, str(root / "model-00001-of-00001.safetensors"))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}})
    )
    torch.save(quantizers, root / "quantizers.pt")
    (root / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe"}))
    (root / "config.yaml").write_text(f"quant:\n  rotation:\n    enabled: {str(rotated).lower()}\n")
    return tensors


class PackTest(unittest.TestCase):
    def test_round_trip_and_layout(self):
        codes = torch.randint(0, 16, (24, 64), dtype=torch.uint8)
        q = pack_gptq_int4(codes)
        self.assertEqual((q.dtype, tuple(q.shape)), (torch.int32, (8, 24)))
        self.assertTrue(torch.equal(unpack_gptq_int4(q), codes))
        n, i, j = 5, 3, 6
        self.assertEqual((int(q[i, n]) >> (4 * j)) & 0xF, int(codes[n, 8 * i + j]))


class ExportTest(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d, "src"), Path(d, "out")
            src.mkdir()
            tensors = _write_checkpoint(src)
            meta = export_gptq_checkpoint(src, out)
            self.assertTrue(meta["exact_match"])
            cfg = json.loads((out / "config.json").read_text())
            self.assertEqual(cfg["quantization_config"]["quant_method"], "gptq")
            self.assertEqual(cfg["quantization_config"]["group_size"], -1)
            self.assertTrue((out / METADATA_FILE).is_file())
            index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
            self.assertNotIn("mtp.fc.weight", index)
            self.assertNotIn("model.layers.0.mlp.experts.gate_up_proj", index)
            out_t = {}
            for fname in set(index.values()):
                with safe_open(str(out / fname), framework="pt") as f:
                    out_t.update({k: f.get_tensor(k) for k in f.keys()})
            self.assertTrue(torch.equal(out_t["model.norm.weight"], tensors["model.norm.weight"]))

            def dequant(base):
                codes = unpack_gptq_int4(out_t[base + ".qweight"]).float() - 8
                self.assertTrue(torch.all(out_t[base + ".qzeros"] == 0x77777777))
                return codes * out_t[base + ".scales"].float().t()

            I = 16
            refs = {
                "model.layers.0.self_attn.q_proj": tensors["model.layers.0.self_attn.q_proj.weight"],
                "model.layers.0.mlp.experts.1.gate_proj": tensors["model.layers.0.mlp.experts.gate_up_proj"][1, :I],
                "model.layers.0.mlp.experts.1.up_proj": tensors["model.layers.0.mlp.experts.gate_up_proj"][1, I:],
                "model.layers.0.mlp.experts.0.down_proj": tensors["model.layers.0.mlp.experts.down_proj"][0],
            }
            for base, ref in refs.items():
                self.assertEqual(out_t[base + ".scales"].shape[0], 1)
                torch.testing.assert_close(dequant(base), ref.float(), rtol=1e-2, atol=1e-3, msg=base)

    def test_rejects_rotated(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d, "src")
            src.mkdir()
            _write_checkpoint(src, rotated=True)
            with self.assertRaisesRegex(NotImplementedError, "rotated"):
                export_gptq_checkpoint(src, Path(d, "out"))


if __name__ == "__main__":
    unittest.main()
