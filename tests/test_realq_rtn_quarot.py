"""End-to-end CPU tests for REAL-Q-aligned RTN, QuaRot R4, A4KV4, and FP32 PPL/KL metrics.

Covers:
  * Full-precision R1 + R2 + R4 equivalence on a tiny Qwen3 GQA model (and R4 off control)
  * Pure RTN independence of calibration samples and separate rotation/calibration seeds
  * A4/K4/V4 placement, wrapper order (OnlineHadamard -> ActQuant -> Linear -> V-out),
    post-RoPE paired head-wise Q/K Hadamard, one K range across KV heads per token,
    preserved Q precision and GQA shapes, idempotent installation, cleanup, and reload
  * Standard export and disk-layerwise reload logit parity (direct vs reloaded)
  * CLI/YAML override survival including explicit false and zero values
  * Explicit rejection of unsupported backends (vLLM QA, vLLM speed, HF TP, SpinQuant R3 + K4)
  * Independently computed FP32 PPL, full-vocabulary KL, and separately renormalized
    teacher-top-20 KL across partial chunks and both KL position masks
"""

from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from auto_quant import AutoQuant, CalibrationConfig, RTNConfig
from auto_quant.algorithms.quantization.act import (
    ActQuantWrapper,
    restore_akv_quant_for_inference,
    unwrap_akv_quant,
)
from auto_quant.algorithms.quantization.kv import QKRotationWrapper
from auto_quant.algorithms.transforms.rotation import RotationConfig
from auto_quant.algorithms.transforms.rotation.hadamard import online_hadamard
from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear
from auto_quant.algorithms.transforms.rotation.transform import (
    RotationTransform,
    unwrap_online_hadamard_for_export,
    wrap_online_hadamard_for_inference,
)
from auto_quant.config import ExperimentConfig, check_quant_config_supported
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.modeling.disk_layerwise import (
    DiskLayerwiseContext,
    assemble_hf_checkpoint,
    build_meta_model,
    hydrate_non_block_modules_,
)
from eval.checkpoint import load_eval_checkpoint_config
from eval.layerwise import ppl_from_hidden, ppl_kl_from_hidden, ppl_kl_metrics_from_hidden
from eval.model_loader import load_eval_model
from eval.qa_vllm import check_vllm_qa_support
from eval.speed import SpeedConfig, check_speed_support, needs_online_wrappers


def _make_tiny_qwen3(seed: int = 0, dtype: torch.dtype = torch.float32) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,  # GQA: 4 Q heads, 2 KV heads
        head_dim=8,  # power of two
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg)
    if dtype != torch.float32:
        # Match HF from_pretrained(dtype=...) semantics: cast weights while keeping
        # rotary_emb inv_freq buffers in FP32.
        for param in model.parameters():
            param.data = param.data.to(dtype=dtype)
    model.eval()
    return model


@torch.no_grad()
def test_full_precision_r4_equivalence_and_control():
    base = _make_tiny_qwen3(seed=11, dtype=torch.float32)
    input_ids = torch.tensor([[1, 5, 12, 3, 27, 8, 19, 4]], dtype=torch.long)
    ref_logits = base(input_ids).logits

    # Aligned R1 + R2 + R4 (online_compensation=True, tie_gating=False)
    r4_model = copy.deepcopy(base)
    rot_on = RotationConfig(
        enabled=True,
        mode="quarot",
        seed=0,
        tie_gating=False,
        online_compensation=True,
        online_hadamard_fp32=True,
    )
    RotationTransform(rot_on).apply(r4_model, device="cpu")
    # Every down_proj is wrapped with OnlineHadamardLinear and its weight is rotated by H.
    for idx, layer in enumerate(r4_model.model.layers):
        assert isinstance(layer.mlp.down_proj, OnlineHadamardLinear), f"layer {idx} missing R4 wrapper"
        assert not torch.allclose(
            layer.mlp.down_proj.weight, base.model.layers[idx].mlp.down_proj.weight
        )
    r4_logits = r4_model(input_ids).logits
    max_diff = (r4_logits - ref_logits).abs().max().item()
    assert max_diff < 1e-4, f"FP R4 equivalence failed: max_diff={max_diff}"

    # Control: R4 disabled (online_compensation=False) -> no OnlineHadamardLinear wrappers, still FP-equivalent.
    ctrl_model = copy.deepcopy(base)
    rot_off = RotationConfig(
        enabled=True,
        mode="quarot",
        seed=0,
        tie_gating=False,
        online_compensation=False,
    )
    RotationTransform(rot_off).apply(ctrl_model, device="cpu")
    for idx, layer in enumerate(ctrl_model.model.layers):
        assert isinstance(layer.mlp.down_proj, nn.Linear), f"layer {idx} should not wrap R4 when disabled"
        # Check R4 offline weight differs from control by exact Hadamard transform
        expected_r4 = online_hadamard(layer.mlp.down_proj.weight.data, fp32=True)
        torch.testing.assert_close(
            r4_model.model.layers[idx].mlp.down_proj.weight.data,
            expected_r4,
            rtol=1e-5,
            atol=1e-5,
        )
    ctrl_logits = ctrl_model(input_ids).logits
    assert (ctrl_logits - ref_logits).abs().max().item() < 1e-4


@torch.no_grad()
def test_pure_rtn_independent_of_calibration_and_separate_seeds():
    base = _make_tiny_qwen3(seed=5, dtype=torch.bfloat16)
    m_a = copy.deepcopy(base)
    m_b = copy.deepcopy(base)

    def _cfg(rot_seed: int) -> RTNConfig:
        return RTNConfig(
            bits=2,
            group_size=16,
            sym=True,
            clip_scale_search=True,
            clip_norm=2.4,
            clip_grid=50,
            clip_maxshrink=0.5,
            use_requant=False,
            rotation=RotationConfig(
                enabled=True,
                mode="quarot",
                seed=rot_seed,
                tie_gating=False,
                online_compensation=True,
            ),
        )

    batches_a = [torch.randint(0, 64, (1, 16))]
    batches_b = [torch.randint(0, 64, (1, 16))]
    AutoQuant(
        m_a,
        quant_config=_cfg(0),
        calibration_config=CalibrationConfig(nsamples=1, seqlen=16, seed=1),
        calib_data=batches_a,
        device="cpu",
    ).quantize()
    AutoQuant(
        m_b,
        quant_config=_cfg(0),
        calibration_config=CalibrationConfig(nsamples=1, seqlen=16, seed=99),
        calib_data=batches_b,
        device="cpu",
    ).quantize()

    # Pure RTN with same rotation seed and different calibration data/seed is bit-identical.
    for (ka, va), (kb, vb) in zip(m_a.state_dict().items(), m_b.state_dict().items()):
        assert ka == kb
        assert torch.equal(va, vb), f"pure RTN differed on {ka} across calibration samples"
    assert hasattr(m_a, "_autoquant_rtn_diagnostics")
    diag = m_a._autoquant_rtn_diagnostics
    assert diag["bits"] == 2
    assert diag["clip_search_backends"]["symmetric_union_exact"] == 14  # 2 layers * 7 linears
    assert set(diag["aggregate"]["code_histogram"].keys()) == {"-2", "-1", "0", "1"}

    # Changing rotation_seed changes rotated/quantized weights.
    m_c = copy.deepcopy(base)
    AutoQuant(
        m_c,
        quant_config=_cfg(7),
        calibration_config=CalibrationConfig(nsamples=1, seqlen=16, seed=1),
        calib_data=batches_a,
        device="cpu",
    ).quantize()
    diffs = sum(
        not torch.equal(m_a.state_dict()[k], m_c.state_dict()[k])
        for k in m_a.state_dict()
    )
    assert diffs > 0


@torch.no_grad()
def test_akv_wrapper_order_gqa_k_range_idempotence_cleanup_and_reload():
    model = _make_tiny_qwen3(seed=21, dtype=torch.bfloat16)
    base_state_keys = list(model.state_dict().keys())

    # Apply QuaRot + RTN W3A4KV4 (symmetric, clip 0.9, G16)
    qcfg = RTNConfig(
        bits=3,
        group_size=16,
        sym=True,
        clip_scale_search=True,
        a_bits=4,
        a_asym=False,
        a_clip_ratio=0.9,
        a_groupsize=-1,
        k_bits=4,
        k_asym=False,
        k_clip_ratio=0.9,
        k_groupsize=-1,
        v_bits=4,
        v_asym=False,
        v_clip_ratio=0.9,
        v_groupsize=-1,
        use_requant=False,
        rotation=RotationConfig(
            enabled=True,
            mode="quarot",
            seed=0,
            tie_gating=False,
            online_compensation=True,
            online_hadamard_fp32=True,
        ),
    )
    aq = AutoQuant(model, quant_config=qcfg, device="cpu")
    aq.quantize()

    # Install AKV wrappers; verify wrapper order and idempotence.
    sites1 = restore_akv_quant_for_inference(model, qcfg)
    sites2 = restore_akv_quant_for_inference(model, qcfg)
    assert sites1 == sites2 == {"a_sites": 14, "v_sites": 2, "k_sites": 2}

    for layer in model.model.layers:
        # down_proj must be OnlineHadamardLinear(ActQuantWrapper(Linear)) -> xH BEFORE A4!
        assert isinstance(layer.mlp.down_proj, OnlineHadamardLinear)
        assert isinstance(layer.mlp.down_proj.module, ActQuantWrapper)
        assert isinstance(layer.mlp.down_proj.module.module, nn.Linear)
        assert layer.mlp.down_proj.module.quantizer.bits == 4
        assert layer.mlp.down_proj.module.quantizer.sym is True
        assert layer.mlp.down_proj.module.out_quantizer.bits == 16

        # v_proj must quantize BOTH input (A4) and output (V4)
        assert isinstance(layer.self_attn.v_proj, ActQuantWrapper)
        assert layer.self_attn.v_proj.quantizer.bits == 4
        assert layer.self_attn.v_proj.out_quantizer.bits == 4
        assert layer.self_attn.v_proj.out_quantizer.sym is True

        # q_proj/k_proj/o_proj must NOT quantize outputs
        assert layer.self_attn.q_proj.out_quantizer.bits == 16
        assert layer.self_attn.k_proj.out_quantizer.bits == 16
        assert layer.self_attn.o_proj.out_quantizer.bits == 16

        # Post-RoPE QKRotationWrapper installed on self_attn
        qk_wrap = getattr(layer.self_attn, "_autoquant_qk_rotation_wrapper", None)
        assert isinstance(qk_wrap, QKRotationWrapper)
        assert qk_wrap.k_bits == 4 and qk_wrap.k_sym is True and qk_wrap.k_groupsize == -1

    # Verify Q precision is preserved and K uses ONE range across KV heads per token + preserves GQA shapes.
    qk_wrap = model.model.layers[0].self_attn._autoquant_qk_rotation_wrapper
    q_in = torch.randn(2, 4, 5, 8, dtype=torch.bfloat16)
    k_in = torch.randn(2, 2, 5, 8, dtype=torch.bfloat16)
    # Give head 0 large magnitude and head 1 small magnitude to confirm shared per-token range across KV heads.
    k_in[:, 0] *= 10.0
    k_in[:, 1] *= 0.1
    cos = torch.ones(2, 5, 8, dtype=torch.bfloat16)
    sin = torch.zeros(2, 5, 8, dtype=torch.bfloat16)
    q_out, k_out = qk_wrap(q_in, k_in, cos, sin)
    assert q_out.shape == q_in.shape and k_out.shape == k_in.shape
    # Q is only Hadamard-rotated (unquantized): exact match with online_hadamard(q_in)
    torch.testing.assert_close(q_out, online_hadamard(q_in, fp32=True), rtol=0, atol=0)
    # K was quantized with ONE range across both KV heads per token -> head 1 small values quantize to 0.
    k_rot = online_hadamard(k_in, fp32=True)
    assert not torch.equal(k_out, k_rot)
    # Verify exact match against manual single-range-across-KV-heads per-token symmetric 4-bit quant
    k_tok = k_rot.transpose(1, 2).reshape(2, 5, 16)
    ref_q = copy.deepcopy(qk_wrap.k_quantizer)
    ref_q.find_params(k_tok)
    k_expected = ref_q(k_tok).to(k_rot.dtype).reshape(2, 5, 2, 8).transpose(1, 2)
    assert torch.equal(k_out, k_expected)

    # Direct logits BEFORE export
    input_ids = torch.tensor([[2, 7, 13, 19, 23, 29, 31, 37]], dtype=torch.long)
    direct_logits = model(input_ids).logits

    # Export (must cleanly unwrap all inference wrappers) and reload via eval.model_loader
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "ckpt"
        aq.export(str(out_dir))
        # Verify state_dict keys are clean HF keys (no .module or wrapper buffers)
        reloaded_raw = Qwen3ForCausalLM.from_pretrained(str(out_dir), dtype=torch.bfloat16)
        assert set(reloaded_raw.state_dict().keys()) == set(base_state_keys)

        # Save ExperimentConfig YAML too and verify eval reload produces bit-identical logits
        ExperimentConfig(
            pretrained_model=str(out_dir),
            output_dir=str(out_dir),
            eval_max_batches=0,
            quant=qcfg,
        ).save(str(out_dir / "config.yaml"))

        reloaded, ckpt_cfg = load_eval_model(out_dir, dtype=torch.bfloat16)
        assert ckpt_cfg.rotate is True
        assert ckpt_cfg.online_compensation is True
        assert ckpt_cfg.a_bits == 4 and ckpt_cfg.a_asym is False
        assert ckpt_cfg.k_bits == 4 and ckpt_cfg.k_asym is False
        assert ckpt_cfg.v_bits == 4 and ckpt_cfg.v_asym is False
        assert ckpt_cfg.eval_max_batches == 0
        reloaded_logits = reloaded(input_ids).logits
        assert torch.equal(direct_logits, reloaded_logits), (
            f"direct vs reloaded A4KV4 logits differed: "
            f"max_diff={(direct_logits - reloaded_logits).abs().max().item()}"
        )

        # Also test reload from quant_config.json alone (without config.yaml)
        (out_dir / "config.yaml").unlink()
        reloaded_json, ckpt_json = load_eval_model(out_dir, dtype=torch.bfloat16)
        assert ckpt_json.rotate is True and ckpt_json.online_compensation is True
        assert ckpt_json.a_bits == 4 and ckpt_json.k_bits == 4 and ckpt_json.v_bits == 4
        assert torch.equal(direct_logits, reloaded_json(input_ids).logits)

        # Cleanup removes all wrappers cleanly
        removed = unwrap_akv_quant(reloaded_json)
        n_oh = unwrap_online_hadamard_for_export(reloaded_json)
        assert removed == {"av_removed": 14, "k_removed": 2}
        assert n_oh == 2
        for layer in reloaded_json.model.layers:
            assert not hasattr(layer.self_attn, "_autoquant_qk_rotation_wrapper")
            assert isinstance(layer.mlp.down_proj, nn.Linear)
            assert isinstance(layer.self_attn.v_proj, nn.Linear)


@torch.no_grad()
def test_disk_layerwise_export_and_reload_matches_direct():
    base = _make_tiny_qwen3(seed=33, dtype=torch.bfloat16)
    input_ids = torch.tensor([[3, 6, 9, 12, 15, 18, 21, 24]], dtype=torch.long)

    qcfg = RTNConfig(
        bits=2,
        group_size=16,
        sym=True,
        clip_scale_search=True,
        clip_maxshrink=0.8,
        a_bits=4,
        a_asym=False,
        k_bits=4,
        k_asym=False,
        v_bits=4,
        v_asym=False,
        use_requant=False,
        rotation=RotationConfig(
            enabled=True,
            mode="quarot",
            seed=0,
            tie_gating=False,
            online_compensation=True,
        ),
    )

    with tempfile.TemporaryDirectory() as td:
        src_dir = Path(td) / "src"
        base.save_pretrained(src_dir)

        # Direct in-memory quantization
        direct = copy.deepcopy(base)
        AutoQuant(direct, quant_config=qcfg, device="cpu").quantize()
        restore_akv_quant_for_inference(direct, qcfg)
        direct_logits = direct(input_ids).logits

        # Disk-layerwise streaming quantization + assembly + reload
        out_dir = Path(td) / "disk_out"
        layers_dir = out_dir / "layers"
        meta_model = build_meta_model(src_dir, dtype=torch.bfloat16)
        disk_ctx = DiskLayerwiseContext(
            src_dir, meta_model, save_dir=layers_dir, dtype=torch.bfloat16
        )
        hydrate_non_block_modules_(meta_model, disk_ctx.loader, device="cpu", dtype=torch.bfloat16)
        try:
            AutoQuant(meta_model, quant_config=qcfg, device="cpu", disk_ctx=disk_ctx).quantize()
        finally:
            disk_ctx.close()
        assemble_hf_checkpoint(src_dir, layers_dir, out_dir)
        from auto_quant.export.exporter import _format_quant_config

        (out_dir / "quant_config.json").write_text(
            _format_quant_config("auto_quant", qcfg), encoding="utf-8"
        )
        ExperimentConfig(
            pretrained_model=str(src_dir),
            output_dir=str(out_dir),
            disk_layerwise=True,
            eval_max_batches=0,
            quant=qcfg,
        ).save(str(out_dir / "config.yaml"))

        reloaded, _ = load_eval_model(out_dir, dtype=torch.bfloat16)
        reloaded_logits = reloaded(input_ids).logits
        assert torch.equal(direct_logits, reloaded_logits), (
            f"disk_layerwise vs direct logits differed: "
            f"max_diff={(direct_logits - reloaded_logits).abs().max().item()}"
        )


def test_cli_yaml_overrides_preserve_false_zero_and_separate_seeds():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_run_quant_mod",
        Path(__file__).resolve().parents[1] / "scripts" / "run_quantization.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    with tempfile.TemporaryDirectory() as td:
        preset_path = Path(td) / "preset.yaml"
        preset_path.write_text(
            """run_name: test-preset
seed: 0
eval_max_batches: 0
quant:
  algorithm: rtn
  bits: 2
  group_size: 128
  sym: true
  clip_scale_search: true
  clip_norm: 2.4
  clip_grid: 50
  clip_maxshrink: 0.8
  a_bits: 4
  a_asym: false
  k_bits: 4
  k_asym: false
  v_bits: 4
  v_asym: false
  rotation:
    enabled: true
    mode: quarot
    seed: 0
    tie_gating: false
    online_compensation: true
    online_hadamard_fp32: false
calibration:
  dataset: wikitext2
  nsamples: 256
  seqlen: 2048
  seed: 42
""",
            encoding="utf-8",
        )
        orig_argv = sys.argv
        try:
            # 1) YAML explicit false/zero and separate seeds survive unmodified.
            sys.argv = [
                "run_quantization.py",
                "--config",
                str(preset_path),
                "--pretrained-model",
                "/tmp/m",
                "--quantized-model-dir",
                str(Path(td) / "out1"),
            ]
            args = mod.get_args()
            exp = mod._experiment_from_args(args)
            assert exp.eval_max_batches == 0
            assert exp.quant.clip_maxshrink == 0.8
            assert exp.quant.a_asym is False
            assert exp.quant.k_bits == 4 and exp.quant.k_asym is False
            assert exp.quant.v_bits == 4 and exp.quant.v_asym is False
            assert exp.quant.rotation.tie_gating is False
            assert exp.quant.rotation.online_compensation is True
            assert exp.quant.rotation.online_hadamard_fp32 is False
            assert exp.quant.rotation.seed == 0
            assert exp.calibration.seed == 42

            # 2) Explicit CLI false/zero/seed overrides beat YAML preset.
            sys.argv = [
                "run_quantization.py",
                "--config",
                str(preset_path),
                "--pretrained-model",
                "/tmp/m",
                "--quantized-model-dir",
                str(Path(td) / "out2"),
                "--no-online-compensation",
                "--no-clip-scale-search",
                "--rotation-seed",
                "0",
                "--calib-seed",
                "7",
                "--k-bits",
                "16",
                "--v-bits",
                "16",
            ]
            args2 = mod.get_args()
            exp2 = mod._experiment_from_args(args2)
            assert exp2.quant.rotation.online_compensation is False
            assert exp2.quant.clip_scale_search is False
            assert exp2.quant.rotation.seed == 0
            assert exp2.calibration.seed == 7
            assert exp2.quant.k_bits == 16 and exp2.quant.v_bits == 16
        finally:
            sys.argv = orig_argv


def test_unsupported_backends_rejected_explicitly():
    # 1) SpinQuant R3 + K4 conflict rejected at config validation
    bad_cfg = RTNConfig(
        k_bits=4,
        rotation=RotationConfig(enabled=True, mode="spinquant", spinquant_r3=True),
    )
    try:
        check_quant_config_supported(bad_cfg)
        raise AssertionError("Expected AutoQuantConfigurationError for SpinQuant R3 + k_bits=4")
    except AutoQuantConfigurationError:
        pass

    # 2) vLLM QA and HF tensor-parallel speed explicitly reject KV4 checkpoints
    with tempfile.TemporaryDirectory() as td:
        ckpt_dir = Path(td)
        (ckpt_dir / "quant_config.json").write_text(
            json.dumps({"a_bits": 16, "k_bits": 4, "v_bits": 4}), encoding="utf-8"
        )
        ckpt_cfg = load_eval_checkpoint_config(ckpt_dir)
        wrappers = needs_online_wrappers(ckpt_cfg, ckpt_dir)
        assert any("K-cache" in w for w in wrappers)
        assert any("V-cache" in w for w in wrappers)
        try:
            check_vllm_qa_support(ckpt_dir, ckpt_cfg)
            raise AssertionError("Expected ValueError for vLLM QA on KV4 checkpoint")
        except ValueError as exc:
            assert "K-cache" in str(exc) and "V-cache" in str(exc)

        try:
            check_speed_support(
                ckpt_dir,
                SpeedConfig(backend="hf", sharding="tensor", gpus=(0, 1), gpus_per_replica=2),
                ckpt_cfg,
            )
            raise AssertionError("Expected ValueError for HF TP speed on KV4 checkpoint")
        except ValueError as exc:
            assert "K-cache" in str(exc)


@torch.no_grad()
def test_independent_fp32_ppl_and_full_vs_top20_kl_partial_chunks():
    torch.manual_seed(99)
    n_win, seq_len, hidden_dim, vocab = 3, 25, 16, 40  # 25 % 7 != 0 -> partial final chunks!
    ref_h = torch.randn(n_win, seq_len, hidden_dim, dtype=torch.bfloat16)
    q_h = ref_h + 0.35 * torch.randn_like(ref_h)
    input_ids = torch.randint(0, vocab, (n_win, seq_len), dtype=torch.long)

    ref_head = nn.Linear(hidden_dim, vocab, bias=False, dtype=torch.bfloat16)
    q_head = copy.deepcopy(ref_head)

    # Independent ground-truth calculation in FP32 / FP64
    ref_logits = ref_head(ref_h).float()
    q_logits = q_head(q_h).float()
    ref_nll = F.cross_entropy(
        q_logits[:, :-1, :].reshape(-1, vocab),
        input_ids[:, 1:].reshape(-1),
        reduction="mean",
    )
    expected_ppl = math.exp(float(ref_nll.item()))

    def _manual_kl(student: torch.Tensor, teacher: torch.Tensor) -> float:
        lp = F.log_softmax(teacher.float(), dim=-1)
        lq = F.log_softmax(student.float(), dim=-1)
        return float((lp.exp() * (lp - lq)).sum(dim=-1).double().mean().item())

    for mask_mode, sl in (("next_token", slice(None, -1)), ("all_tokens", slice(None))):
        r_s = ref_logits[:, sl, :]
        q_s = q_logits[:, sl, :]
        exp_kl_full = _manual_kl(q_s, r_s)
        top_vals, top_idx = r_s.topk(20, dim=-1, sorted=False)
        exp_kl_top20 = _manual_kl(q_s.gather(-1, top_idx), top_vals)

        # Must be invariant across chunk sizes including non-dividing partial chunks!
        for chunk in (4, 7, 16, 64):
            det = ppl_kl_metrics_from_hidden(
                q_h,
                ref_h,
                input_ids,
                q_head,
                ref_head,
                device=torch.device("cpu"),
                top_k=20,
                chunk_size=chunk,
                kl_position_mask=mask_mode,
            )
            assert det["nll_tokens"] == n_win * (seq_len - 1)
            assert det["kl_tokens"] == (n_win * (seq_len - 1) if mask_mode == "next_token" else n_win * seq_len)
            assert math.isclose(det["ppl"], expected_ppl, rel_tol=1e-6, abs_tol=1e-6)
            assert math.isclose(det["kl_full"], exp_kl_full, rel_tol=1e-6, abs_tol=1e-6)
            assert math.isclose(det["kl_topk"], exp_kl_top20, rel_tol=1e-6, abs_tol=1e-6)
            # Full-vocab KL != renormalized top-20 KL on perturbed logits
            assert abs(det["kl_full"] - det["kl_topk"]) > 1e-3

            ppl_only = ppl_from_hidden(
                q_h, input_ids, q_head, device=torch.device("cpu"), chunk_size=chunk
            )
            assert math.isclose(ppl_only, expected_ppl, rel_tol=1e-6, abs_tol=1e-6)
            ppl_f, kl_f = ppl_kl_from_hidden(
                q_h, ref_h, input_ids, q_head, ref_head,
                device=torch.device("cpu"), top_k=0, chunk_size=chunk, kl_position_mask=mask_mode
            )
            assert math.isclose(ppl_f, expected_ppl, rel_tol=1e-6)
            assert math.isclose(kl_f, exp_kl_full, rel_tol=1e-6)


if __name__ == "__main__":
    test_full_precision_r4_equivalence_and_control()
    print("ok: FP R4 equivalence and control")
    test_pure_rtn_independent_of_calibration_and_separate_seeds()
    print("ok: pure RTN calibration independence & separate seeds")
    test_akv_wrapper_order_gqa_k_range_idempotence_cleanup_and_reload()
    print("ok: AKV wrapper order, GQA K range, idempotence, cleanup & reload")
    test_disk_layerwise_export_and_reload_matches_direct()
    print("ok: disk_layerwise export & reload parity")
    test_cli_yaml_overrides_preserve_false_zero_and_separate_seeds()
    print("ok: CLI/YAML overrides (false/zero/seeds)")
    test_unsupported_backends_rejected_explicitly()
    print("ok: unsupported backends rejected")
    test_independent_fp32_ppl_and_full_vs_top20_kl_partial_chunks()
    print("ok: FP32 PPL & full/top20 KL partial chunks")
    print("ALL REALQ RTN QUAROT TESTS PASSED")


def test_compute_rtn_quant_stats_fp32_fit_floor_hit_matches_scale_dtype():
    """Floor-hit detection must evaluate min_scale in scale.dtype (fit_dtype), not storage dtype."""
    from auto_quant.kernels.quant_primitives import WeightQuantizer, compute_rtn_quant_stats

    g = torch.Generator().manual_seed(7)
    w_bf16 = torch.randn((32, 256), generator=g, dtype=torch.bfloat16) * 0.05
    q = WeightQuantizer()
    q.configure(
        bits=2,
        perchannel=True,
        sym=True,
        clip_scale_search=True,
        norm=2.4,
        grid=50,
        maxshrink=0.5,
        weight_groupsize=128,
        clip_scale_search_chunk=16,
        clip_search_impl="auto",
    )
    w_fp32 = w_bf16.float()
    q.find_params(w_fp32)
    q_w, qint, _ = q.fake_quantize(w_fp32)
    st = compute_rtn_quant_stats(w_bf16, q_w.to(torch.bfloat16), qint, q)
    # Most Gaussian W2 G128 groups with maxshrink=0.5 hit the floor scale (fac_last=0.52).
    assert st["total_groups"] == 64
    assert st["floor_hit_groups"] >= 50, f"Expected majority floor hits in FP32 fit, got {st}"


def test_configure_block_actquant_skips_v_configure_when_v_bits_is_16():
    """Keeping v_bits=16 must not invoke out_quantizer.configure unnecessarily, while resetting <16."""
    from unittest.mock import patch
    from auto_quant.algorithms.quantization.act import (
        ActQuantizer,
        configure_block_actquant,
        wrap_block_actquant,
    )

    m = _make_tiny_qwen3()
    block = m.model.layers[0]
    wrap_block_actquant(block)

    seen_gs = []
    real_cfg = ActQuantizer.configure

    def spy(self, bits, groupsize=-1, **kwargs):
        seen_gs.append((bits, groupsize))
        return real_cfg(self, bits, groupsize=groupsize, **kwargs)

    with patch.object(ActQuantizer, "configure", spy):
        configure_block_actquant(block, a_bits=4, a_groupsize=8, v_bits=16, v_groupsize=-1)
    assert seen_gs and all(gs == 8 for _, gs in seen_gs)

    # Enabling v_bits=4 then disabling back to 16 must reset v_proj.out_quantizer cleanly.
    configure_block_actquant(block, a_bits=4, a_groupsize=-1, v_bits=4, v_groupsize=-1)
    assert block.self_attn.v_proj.out_quantizer.bits == 4
    configure_block_actquant(block, a_bits=4, a_groupsize=-1, v_bits=16, v_groupsize=-1)
    assert block.self_attn.v_proj.out_quantizer.bits == 16
