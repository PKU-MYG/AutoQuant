"""Checkpoint-level Q/K refinement on tiny saved models (CPU)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import auto_quant.calibration.qk_refinement as qkr
from auto_quant.kernels.quant_primitives import WeightQuantizer
from auto_quant.kernels.requant import _recover_w_int
from tests._tiny_lm import write_tiny_checkpoint


def _ptq_checkpoint(tmp_path, bits=3):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    fp = write_tiny_checkpoint(tmp_path / "fp", layers=2, hidden=32, heads=4, kv_heads=2)
    model = AutoModelForCausalLM.from_pretrained(fp, dtype=torch.float32)
    quantizers = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and ".layers." in name:
            q = WeightQuantizer()
            q.configure(bits, perchannel=True, sym=False, clip_scale_search=False, weight_groupsize=-1)
            q.find_params(mod.weight.data)
            mod.weight.data = q.quantize(mod.weight.data)
            quantizers[name] = q
    ptq = tmp_path / "ptq"
    model.save_pretrained(ptq)
    AutoTokenizer.from_pretrained(fp).save_pretrained(ptq)
    torch.save(quantizers, ptq / "quantizers.pt")
    return fp, ptq, quantizers


@pytest.fixture
def calibration(monkeypatch):
    def fake_batches(tokenizer, *, nsamples, seqlen, seed, **_):
        g = torch.Generator().manual_seed(seed)
        return [torch.randint(3, 64, (1, seqlen), generator=g) for _ in range(nsamples)]

    monkeypatch.setattr(qkr, "get_calibration_batches", fake_batches)


@pytest.mark.parametrize("mode,objective", [("alternating", "teacher_topk_kl_surrogate"), ("alternating", "logit"),
                                            ("independent", "attention_kl")],
                         ids=["alternating-surrogate-guard", "alternating-logit", "independent"])
def test_refined_checkpoint_changes_only_qk_codes_on_the_grid(tmp_path, calibration, mode, objective):
    fp, ptq, quantizers = _ptq_checkpoint(tmp_path)
    out = tmp_path / mode
    guard = objective == "teacher_topk_kl_surrogate"
    settings = qkr.QKRefineSettings(mode=mode, rounds=2, nsamples=4, seqlen=16, min_gain_eps=0.0,
                                    objective=objective, guard=guard)
    result = qkr.refine_checkpoint(str(fp), str(ptq), str(out), settings, "cpu", log=lambda _: None)

    assert result["source_sha256"] == qkr.checkpoint_sha256(ptq) != result["output_sha256"]
    assert (out / "quantizers.pt").is_file() and (out / "qk_refinement.json").is_file()
    before = qkr.load_checkpoint_tensors(ptq)
    after = qkr.load_checkpoint_tensors(out)
    assert before.keys() == after.keys()
    changed = [k for k in before if not torch.equal(before[k], after[k])]
    assert changed and all(k.endswith(("q_proj.weight", "k_proj.weight")) for k in changed)
    for key in changed:
        q = quantizers[key[: -len(".weight")]]
        codes = _recover_w_int(after[key], q)
        scale, zero = q.expanded_params(codes.shape[1])
        assert torch.equal((codes - zero) * scale, after[key])  # still on the fixed grid
    if mode == "alternating":
        for layer in result["per_layer"]:
            if guard:  # the guarded default never raises the block's attention-output error
                assert layer["attn_out_err_after"] <= layer["attn_out_err_before"]
                assert 0 < layer["teacher_mass"] <= 1
            else:  # the original objective strictly decreases
                assert layer["calib_logit_mse_after"] <= layer["calib_logit_mse_before"] * (1 + 1e-6)
        assert sum(r["q_moves"] + r["k_moves"] for layer in result["per_layer"] for r in layer["rounds"]) > 0
    assert result["refinement_wall_s"] > 0 and result["calibration_tokens"] == 64

    windows = [torch.randint(3, 64, (1, 16), generator=torch.Generator().manual_seed(9)) for _ in range(2)]
    held = qkr.heldout_logit_mse(str(fp), str(out), windows, "cpu")
    assert len(held["per_layer"]) == 2 and held["heldout_logit_mse"] > 0
    attn = qkr.heldout_attention_metrics(str(fp), str(out), windows, "cpu")
    assert len(attn["per_layer_kl"]) == len(attn["per_layer_attn_out_err"]) == 2
    assert attn["mean_kl"] >= 0 and attn["mean_attn_out_err"] > 0
    assert attn["per_layer_logit_mse"] == pytest.approx(held["per_layer"], rel=1e-4)


def test_checkpoint_without_persisted_quantizers_is_rejected(tmp_path, calibration):
    fp, ptq, _ = _ptq_checkpoint(tmp_path)
    (ptq / "quantizers.pt").unlink()
    with pytest.raises(FileNotFoundError, match="disk-layerwise"):
        qkr.refine_checkpoint(str(fp), str(ptq), None, qkr.QKRefineSettings(nsamples=2, seqlen=8), "cpu")


@pytest.mark.parametrize("arch", ["qwen2", "qwen3"])
def test_qk_extraction_reproduces_the_attention_module(arch):
    """Head layout, GQA, bias, RoPE and (Qwen3) per-head RMSNorm as the module computes them."""
    if arch == "qwen2":
        from transformers import Qwen2Config as Config
        from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention as Attention
        from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding as Rotary
    else:
        from transformers import Qwen3Config as Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention as Attention
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding as Rotary
    cfg = Config(vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    attn = Attention(cfg, layer_idx=0).eval()
    for p in attn.parameters():
        nn.init.normal_(p, std=0.3)
    X = torch.randn(1, 12, 32)
    cos, sin = Rotary(cfg)(X, torch.arange(12).unsqueeze(0))
    with torch.no_grad():
        assert qkr.check_attention_mapping(attn, X, cos, sin, None) < 1e-5


@pytest.mark.parametrize("objective", ["attention_kl", "attention_prob_mse"])
def test_saved_checkpoint_cli_selects_full_objective(tmp_path, objective):
    import json
    import subprocess
    import sys
    from pathlib import Path

    fp, ptq, _ = _ptq_checkpoint(tmp_path, bits=4)
    tokens = torch.randint(3, 64, (2, 8), generator=torch.Generator().manual_seed(5))
    token_file = tmp_path / "tokens.pt"
    torch.save(tokens, token_file)
    output = tmp_path / "refined"
    script = Path(__file__).parents[1] / "scripts/refine_qk_checkpoint.py"
    subprocess.run([sys.executable, str(script), "--mode", "alternating", "--objective", objective,
                    "--fp-model", str(fp), "--checkpoint", str(ptq), "--output-dir", str(output),
                    "--device", "cpu", "--n-samples", "2", "--seq-len", "8", "--rounds", "1",
                    "--radius", "1", "--block", "4", "--proposal-budget", "8", "--exact-budget", "48",
                    "--calibration-file", str(token_file), "--no-guard"], check=True, capture_output=True, text=True)
    result = json.loads((output / "qk_refinement.json").read_text())
    assert result["objective"] == result["settings"]["objective"] == objective
    assert result["peak_allocated_bytes"] is None
    assert result["calibration_sha256"] == qkr.token_windows_sha256(list(tokens.split(1)))
    for layer in result["per_layer"]:
        assert layer["objective"] == objective
        assert layer["objective_after"] <= layer["objective_before"] + 1e-12
        assert layer["module_objective_after"] <= layer["module_objective_before"]
        assert layer["counts"]["attempted_root_blocks"] <= 16
    original, refined = qkr.load_checkpoint_tensors(ptq), qkr.load_checkpoint_tensors(output)
    assert all(torch.equal(original[key], refined[key]) for key in original
               if not key.endswith(("q_proj.weight", "k_proj.weight")))


def test_output_metric_matches_each_models_own_full_forward(tmp_path):
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    fp, ptq, _ = _ptq_checkpoint(tmp_path)
    saved = qkr.load_checkpoint_tensors(ptq)
    # Nonidentical embeddings expose accidental reuse of the teacher stream.
    saved["model.embed_tokens.weight"] = saved["model.embed_tokens.weight"] * 0.7 + 0.01
    save_file(saved, str(ptq / "model.safetensors"))
    windows = [torch.randint(3, 64, (1, 8), generator=torch.Generator().manual_seed(seed)) for seed in (12, 33)]
    captured = []
    for checkpoint in (fp, ptq):
        model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32).eval()
        outputs = [[] for _ in model.model.layers]
        hooks = [layer.self_attn.register_forward_hook(
            lambda _mod, _args, out, i=i: outputs[i].append(out[0].detach().clone()))
            for i, layer in enumerate(model.model.layers)]
        with torch.no_grad():
            for window in windows:
                model(window)
        for hook in hooks:
            hook.remove()
        captured.append([torch.cat(v) for v in outputs])
    teacher, student = captured
    error = sum(qkr._square_sum(s - t) for s, t in zip(student, teacher))
    energy = sum(qkr._square_sum(t) for t in teacher)
    result = qkr.heldout_attention_metrics(str(fp), str(ptq), windows, "cpu")
    assert result["heldout_attention_output_relative_squared_error"] == pytest.approx(error / energy, rel=2e-5)


def test_mapping_with_padding_window_and_nonstandard_scale():
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3RotaryEmbedding

    cfg = Qwen3Config(hidden_size=16, head_dim=4, num_attention_heads=4, num_key_value_heads=2,
                      num_hidden_layers=1, sliding_window=3, layer_types=["sliding_attention"])
    cfg._attn_implementation = "sdpa"
    attn = Qwen3Attention(cfg, layer_idx=0).eval()
    attn.scaling = 0.37
    X = torch.randn(1, 7, 16)
    positions = torch.arange(7)
    visible = (positions[:, None] >= positions[None, :]) & (positions[:, None] - positions[None, :] < 3)
    visible[:, 0] = False
    visible[0] = False
    mask = torch.zeros(1, 1, 7, 7).masked_fill(~visible, -torch.inf)
    cos, sin = Qwen3RotaryEmbedding(cfg)(X, positions[None])
    assert qkr.check_attention_mapping(attn, X, cos, sin, mask) < 1e-5
