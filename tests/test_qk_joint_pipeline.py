"""Joint Q/K refinement as the q_proj / k_proj Phase-2 solver inside the GPTQ pipeline.

``quant.requant.qk.mode=alternating``: q_proj / k_proj get GPTQ Phase-1 and
then the joint solver, while every other linear keeps ordinary ReQuant
(``requant.strategy``), all within one block-wise run. Covers, on CPU with
tiny generated Llama models and synthetic calibration ids:

* q / k never enter ordinary ReQuant; the other projections do, with the
  requested strategy;
* the joint solve finishes before ``o_proj`` statistics, which see the
  refined q / k;
* refined weights stay on their Phase-1 grids; the reported logit objective
  matches a direct float64 oracle and decreases (``objective=logit``); the
  guard's attention-output error matches an oracle and never rises, and the
  legacy surrogate's options reach the kernel when it is named explicitly
  (the default objective is ``attention_kl``);
* ``independent`` (the default) is the unchanged path;
* QuaRot: teacher and student share the rotated basis and the online
  ``down_proj`` compensation;
* data parallel (gloo, two processes): the decisions use every rank's
  shard, all ranks end identical, and match a single process;
* CLI / YAML round trip, validation, fingerprints and disk-layerwise resume.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

from auto_quant import GPTAQConfig, GPTQConfig
from auto_quant.algorithms.quantization.act import unwrap_weight_module
from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.calibration import driver, qk_phase2
from auto_quant.config import QKRefineHParams, ReQuantHParams
from auto_quant.kernels.qk_refine import QKCalibration, QKSide, alternating_qk_refine, project_dense
from auto_quant.kernels.requant import _recover_w_int

T = 12
QK = ("self_attn.q_proj", "self_attn.k_proj")
OTHERS = ("self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def _llama(seed=0, layers=2, hidden=64, heads=4, kv_heads=2, bias=False):
    config = LlamaConfig(
        vocab_size=64, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
        num_attention_heads=heads, num_key_value_heads=kv_heads, max_position_embeddings=64,
        attention_bias=bias,
    )
    torch.manual_seed(seed)
    model = LlamaForCausalLM(config).eval()
    with torch.no_grad():  # larger q / k weights: logits that quantization visibly perturbs
        for layer in model.model.layers:
            for name in ("q_proj", "k_proj"):
                getattr(layer.self_attn, name).weight.mul_(8)
    return model


def _batches(n=6, seed=1, batch_size=1):
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(3, 64, (n, T), generator=generator)
    return [ids[i:i + batch_size] for i in range(0, n, batch_size)]


def _config(mode="alternating", *, strategy="parallel_greedy", rotate=False, algorithm="gptq", group_size=-1,
            **qk):
    cls = GPTAQConfig if algorithm == "gptaq" else GPTQConfig
    return cls(
        bits=3, sym=True, group_size=group_size, act_order=True, clip_scale_search=False, use_requant=True,
        requant=ReQuantHParams(num_sweeps=2, strategy=strategy, qk=QKRefineHParams(mode=mode, **qk)),
        rotation=RotationConfig(enabled=rotate, seed=0),
    )


def _run(model, config, batches=None, **kwargs):
    batches = batches or _batches()
    return driver.run_gptq_family(model, config, batches, device="cpu", seqlen=T, **kwargs)


class _Recorder:
    """Spies on the joint step: Phase-1 / final q, k weights, teacher, student, stats."""

    def __init__(self):
        self.phase1, self.final, self.teacher, self.student, self.stats = {}, {}, {}, {}, {}
        self.events = []
        self._solve = qk_phase2.JointQKStep.solve
        self._teacher = qk_phase2.JointQKStep._teacher

    def __enter__(self):
        recorder = self

        def solve(step, *args):
            i = step.layer_idx
            recorder.events.append(("qk", i))
            recorder.phase1[i] = (step.q_lin.weight.detach().clone(), step.k_lin.weight.detach().clone())
            recorder.student[i] = step._student.detach().clone()
            stats = recorder._solve(step, *args)
            recorder.final[i] = (step.q_lin.weight.detach().clone(), step.k_lin.weight.detach().clone())
            recorder.stats[i] = dict(stats)
            return stats

        def teacher(step, dtype, **kwargs):
            out = recorder._teacher(step, dtype, **kwargs)
            recorder.teacher[step.layer_idx] = tuple(t.detach().clone() for t in out[:2])  # (q*, k*)
            return out

        self._patches = [
            patch.object(qk_phase2.JointQKStep, "solve", solve),
            patch.object(qk_phase2.JointQKStep, "_teacher", teacher),
        ]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self._patches:
            p.stop()


def _on_grid(weight, quantizer) -> bool:
    codes = _recover_w_int(weight.float(), quantizer)
    scale, zero = quantizer.expanded_params(weight.shape[1])
    rebuilt = ((codes - (0 if quantizer.sym else zero)) * scale).to(weight.dtype)
    return torch.equal(rebuilt, weight)


def _job_spy(record):
    real = driver._execute_requant_jobs

    def spy(jobs, **kwargs):
        record.extend((job.name, job.cfg.strategy) for job in jobs)
        return real(jobs, **kwargs)

    return patch.object(driver, "_execute_requant_jobs", spy)


# -- 1, 2: which solver each linear gets ---------------------------------------------------


@pytest.mark.parametrize("algorithm", ["gptq", "gptaq"])
def test_joint_mode_takes_q_k_out_of_ordinary_requant_only(algorithm):
    jobs = []
    with _job_spy(jobs), _Recorder() as rec:
        _run(_llama(), _config(algorithm=algorithm))
    names = [name for name, _ in jobs]
    assert not any(name.endswith(("q_proj", "k_proj")) for name in names)
    assert sorted(names) == sorted(OTHERS * 2)  # every other linear of both layers, once
    assert {strategy for _, strategy in jobs} == {"parallel_greedy"}
    assert sorted(rec.stats) == [0, 1]  # q / k went through the joint solver instead

    jobs.clear()
    with _job_spy(jobs):
        _run(_llama(), _config("independent", strategy="cyclic", algorithm=algorithm))
    assert sorted(name for name, _ in jobs) == sorted((QK + OTHERS) * 2)
    assert {strategy for _, strategy in jobs} == {"cyclic"}


def test_q_k_phase1_creates_no_requant_job_and_v_matches_the_independent_run():
    calls = []
    real = driver._fasterquant

    def spy(wrapper, config, **kwargs):
        calls.append((kwargs["linear_name"], kwargs.get("phase2", True)))
        return real(wrapper, config, **kwargs)

    joint, independent = _llama(), _llama()
    with patch.object(driver, "_fasterquant", spy):
        _run(joint, _config())
    assert {name for name, phase2 in calls if not phase2} == set(QK)
    _run(independent, _config("independent"))
    a, b = joint.model.layers[0].self_attn, independent.model.layers[0].self_attn
    # Layer 0's v_proj sees the same inputs and statistics in both runs: same ordinary ReQuant.
    assert torch.equal(a.v_proj.weight, b.v_proj.weight)
    assert not torch.equal(a.q_proj.weight, b.q_proj.weight)


# -- 3: order ---------------------------------------------------------------------------


def test_joint_solve_finishes_before_o_proj_statistics_which_see_the_refined_q_k():
    o_inputs = {}
    real_collect = driver._collect_statistics

    def collect(session, block, group_states, *, early_stop):
        names = tuple(group_states[0][0])
        rec.events.append(("stats", block.index, names))
        handle = None
        if "self_attn.o_proj" in names:
            seen = o_inputs.setdefault(block.index, [])
            module = unwrap_weight_module(block.linears["self_attn.o_proj"])
            handle = module.register_forward_pre_hook(lambda _m, args: seen.append(args[0].detach().clone()))
        try:
            return real_collect(session, block, group_states, early_stop=early_stop)
        finally:
            if handle is not None:
                handle.remove()

    model = _llama()
    batches = _batches()
    with _Recorder() as rec, patch.object(driver, "_collect_statistics", collect):
        _run(model, _config(), batches)
    for i in (0, 1):
        order = [e for e in rec.events if e[1] == i]
        qkv = order.index(("stats", i, ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")))
        assert qkv < order.index(("qk", i)) < order.index(("stats", i, ("self_attn.o_proj",)))

    # o_proj's statistics inputs are the attention outputs of the final (refined) q / k / v.
    final = []
    handle = model.model.layers[0].self_attn.o_proj.register_forward_pre_hook(
        lambda _m, args: final.append(args[0].detach().clone()))
    with torch.no_grad():
        for ids in batches:
            model(ids)
    handle.remove()
    torch.testing.assert_close(torch.cat(o_inputs[0]), torch.cat(final), rtol=1e-5, atol=1e-6)


# -- 4, 5: grid and objective ----------------------------------------------------------------


@pytest.mark.parametrize("group_size", [-1, 16], ids=["per-channel", "group16-act-order"])
def test_refined_q_k_stay_on_their_phase1_grid_and_move(group_size):
    model = _llama()
    with _Recorder() as rec:
        quantizers = _run(model, _config(group_size=group_size))
    for i, layer in enumerate(model.model.layers):
        for j, name in enumerate(QK):
            weight = layer.get_submodule(name).weight.data
            quantizer = quantizers[f"model.layers.{i}.{name}"]
            assert _on_grid(rec.phase1[i][j], quantizer)
            assert _on_grid(weight, quantizer)
            assert torch.equal(weight, rec.final[i][j])
        assert not torch.equal(rec.phase1[i][0], rec.final[i][0])  # Q codes moved


def _oracle_logits(attn, normed, cos, sin, Wq, Wk):
    B = normed.shape[0]
    h = attn.head_dim
    q = (normed @ Wq.double().t()).view(B, T, -1, h).transpose(1, 2)
    k = (normed @ Wk.double().t()).view(B, T, -1, h).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    k = repeat_kv(k, q.shape[1] // k.shape[1])
    return q @ k.transpose(-1, -2)


def test_reported_objective_matches_a_direct_oracle_and_decreases():
    fp = _llama(seed=2)
    model = copy.deepcopy(fp)
    batches = _batches()
    with _Recorder() as rec:
        _run(model, _config(rounds=3, objective="logit", guard=False), batches)
    # Layer 0: student and teacher inputs are both the embeddings' normalized hidden states.
    teacher_model = copy.deepcopy(fp).double()
    layer = teacher_model.model.layers[0]
    attn = layer.self_attn
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    F = {"phase1": 0.0, "final": 0.0}
    pairs = 0
    for ids in batches:
        with torch.no_grad():
            hidden = teacher_model.model.embed_tokens(ids)
            normed = layer.input_layernorm(hidden)
            pos = torch.arange(T).unsqueeze(0)
            cos, sin = teacher_model.model.rotary_emb(hidden, pos)
            ref = _oracle_logits(attn, normed, cos, sin, attn.q_proj.weight, attn.k_proj.weight)
            for key, (Wq, Wk) in (("phase1", rec.phase1[0]), ("final", rec.final[0])):
                diff = _oracle_logits(attn, normed, cos, sin, Wq, Wk) - ref
                F[key] += float((diff.square() * causal).sum())
        pairs += int(causal.sum()) * attn.config.num_attention_heads
    stats = rec.stats[0]
    assert stats["pairs"] == pairs
    assert stats["objective_before"] == pytest.approx(F["phase1"], rel=1e-4)
    assert stats["objective_after"] == pytest.approx(F["final"], rel=1e-4)
    assert F["final"] < F["phase1"]
    predicted = sum(r["q_pred_dF"] + r["k_pred_dF"] for r in stats["rounds"])
    assert predicted == pytest.approx(F["final"] - F["phase1"], rel=1e-3)
    for i in (0, 1):
        assert rec.stats[i]["objective_after"] < rec.stats[i]["objective_before"]
        assert rec.stats[i]["mapping_error"] < 1e-4


def _attention_out(attn, normed, cos, sin):
    return attn(hidden_states=normed, position_embeddings=(cos, sin), attention_mask=None)[0]


def test_guard_error_matches_an_oracle_and_explicit_surrogate_options_reach_the_kernel():
    fp = _llama(seed=2, bias=True)
    model = copy.deepcopy(fp)
    batches = _batches()
    calls = []
    real = qk_phase2.alternating_qk_refine

    def spy(*args, **kwargs):
        calls.append({key: kwargs.get(key) for key in ("objective", "topk", "temperature", "proj_weight")})
        assert isinstance(kwargs.get("guard"), qk_phase2.AttentionOutputGuard)
        return real(*args, **kwargs)

    with _Recorder() as rec, patch.object(qk_phase2, "alternating_qk_refine", spy):
        _run(model, _config(rounds=3, objective="teacher_topk_kl_surrogate", topk=5, proj_weight=0.25), batches)
    assert calls == [dict(objective="teacher_topk_kl_surrogate", topk=5, temperature=1.0, proj_weight=0.25)] * 2
    # Layer 0: student inputs are the teacher's (embeddings), v_proj is final when the guard
    # runs and o_proj is still full precision (quantized by a later group).
    teacher = copy.deepcopy(fp).double()
    attn_t = teacher.model.layers[0].self_attn
    attn_s = copy.deepcopy(attn_t)
    attn_s.v_proj.weight.data.copy_(model.model.layers[0].self_attn.v_proj.weight.double())
    err = {"phase1": [0.0, 0.0], "final": [0.0, 0.0]}
    for ids in batches:
        with torch.no_grad():
            hidden = teacher.model.embed_tokens(ids)
            normed = teacher.model.layers[0].input_layernorm(hidden)
            cos, sin = teacher.model.rotary_emb(hidden, torch.arange(T).unsqueeze(0))
            ref = _attention_out(attn_t, normed, cos, sin)
            for key, (Wq, Wk) in (("phase1", rec.phase1[0]), ("final", rec.final[0])):
                attn_s.q_proj.weight.data.copy_(Wq.double())
                attn_s.k_proj.weight.data.copy_(Wk.double())
                err[key][0] += float((_attention_out(attn_s, normed, cos, sin) - ref).square().sum())
                err[key][1] += float(ref.square().sum())
    stats = rec.stats[0]
    assert stats["attn_out_err_before"] == pytest.approx(err["phase1"][0] / err["phase1"][1], rel=1e-4)
    assert stats["attn_out_err_after"] == pytest.approx(err["final"][0] / err["final"][1], rel=1e-4)
    for i in (0, 1):
        s = rec.stats[i]
        assert s["objective"] == "teacher_topk_kl_surrogate" and 0 < s["teacher_mass"] <= 1
        assert s["attn_out_err_after"] <= s["attn_out_err_before"]
        kept = [g["error"] for g in s["guard"] if g["kept"]]
        assert s["attn_out_err_after"] == (kept[-1] if kept else s["attn_out_err_before"])
        assert s["rolled_back"] == sum(1 for r in s["rounds"] for side in "qk" if r[f"{side}_rejected"])
        assert "attn out err" in qk_phase2.describe(s)


def test_softmax_objective_rejects_per_head_qk_norm_but_logit_with_guard_runs():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg).eval()
    with pytest.raises(NotImplementedError, match="RMSNorm"):
        _run(copy.deepcopy(model), _config(objective="teacher_topk_kl_surrogate"))
    with _Recorder() as rec:
        _run(model, _config(objective="logit"))
    assert rec.stats[0]["attn_out_err_after"] <= rec.stats[0]["attn_out_err_before"]


# -- 6: default path ---------------------------------------------------------------------------


def test_independent_mode_is_the_unchanged_default_path():
    default_cfg = GPTQConfig(
        bits=3, sym=True, group_size=-1, act_order=True, clip_scale_search=False, use_requant=True,
        requant=ReQuantHParams(num_sweeps=2, strategy="parallel_greedy"), rotation=RotationConfig(enabled=False),
    )
    assert str(default_cfg.requant.qk.mode) == "independent"
    a, b = _llama(), _llama()
    qa = _run(a, default_cfg)
    calls = []
    real = driver._fasterquant

    def spy(wrapper, config, **kwargs):
        calls.append(kwargs.get("phase2", True))
        return real(wrapper, config, **kwargs)

    with patch.object(driver, "find_qk_pair", side_effect=AssertionError("joint path used")), \
            patch.object(qk_phase2.JointQKStep, "__init__", side_effect=AssertionError("joint path used")), \
            patch.object(driver, "_fasterquant", spy):
        qb = _run(b, _config("independent", rounds=9, radius=5))  # unused joint settings
    assert calls and all(calls)
    for (name, pa), pb in zip(a.state_dict().items(), b.state_dict().values()):
        assert torch.equal(pa, pb), name
    assert set(qa) == set(qb)
    for key in qa:
        assert torch.equal(qa[key].scale, qb[key].scale) and torch.equal(qa[key].zero, qb[key].zero)


# -- 7: QuaRot -----------------------------------------------------------------------------


def _fp_vectors(fp, batches):
    """Unrotated FP model: per layer, (q*, k*) after RoPE, head-major ``[H, S, T, h]``."""
    out = {}
    handles = []
    for i, layer in enumerate(fp.model.layers):
        store = out.setdefault(i, {"q": [], "k": []})
        for name in ("q", "k"):
            handles.append(getattr(layer.self_attn, f"{name}_proj").register_forward_hook(
                lambda _m, _a, o, s=store[name]: s.append(o.detach().clone())))
    with torch.no_grad():
        for ids in batches:
            fp(ids)
    for handle in handles:
        handle.remove()
    h = fp.model.layers[0].self_attn.head_dim
    pos = torch.arange(T).unsqueeze(0)
    cos, sin = fp.model.rotary_emb(torch.zeros(1, T, 1), pos)
    result = {}
    for i, store in out.items():
        q = torch.cat(store["q"]).view(-1, T, fp.config.num_attention_heads, h).transpose(1, 2)
        k = torch.cat(store["k"]).view(-1, T, fp.config.num_key_value_heads, h).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        result[i] = (q.permute(1, 0, 2, 3), k.permute(1, 0, 2, 3))  # [H, S, T, h]
    return result


def test_quarot_teacher_and_student_use_the_rotated_model_consistently():
    fp = _llama(seed=3)
    model = copy.deepcopy(fp)
    batches = _batches()
    with _Recorder() as rec:
        _run(model, _config(rotate=True), batches)
    # The teacher comes from the rotated FP stream (rotated inputs x rotated FP weights,
    # online down_proj Hadamard included): q / k are those of the unrotated model.
    expected = _fp_vectors(fp, batches)
    for i in (0, 1):
        q_ref, k_ref = rec.teacher[i]
        torch.testing.assert_close(q_ref, expected[i][0], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(k_ref, expected[i][1], rtol=1e-4, atol=1e-4)
        assert rec.stats[i]["mapping_error"] < 1e-4
        # Default objective: full attention KL, scalar acceptance, no guard.
        assert rec.stats[i]["objective"] == "attention_kl" and rec.stats[i]["acceptance"] == "scalar"
        assert rec.stats[i]["objective_after"] <= rec.stats[i]["objective_before"]
    # The student inputs are what q_proj receives in the final rotated, quantized model.
    seen = {}
    handles = [layer.self_attn.q_proj.register_forward_pre_hook(
        lambda _m, args, i=i: seen.setdefault(i, []).append(args[0].detach().clone()))
        for i, layer in enumerate(model.model.layers)]
    with torch.no_grad():
        for ids in batches:
            model(ids)
    for handle in handles:
        handle.remove()
    for i in (0, 1):
        torch.testing.assert_close(rec.student[i], torch.cat(seen[i]), rtol=1e-5, atol=1e-6)


def test_quarot_streaming_disk_layerwise_matches_in_memory_rotation(tmp_path):
    from auto_quant.modeling.disk_layerwise import DiskLayerwiseContext

    fp = _llama(seed=4)
    src = _save_source(fp, tmp_path)
    in_memory = copy.deepcopy(fp)
    _run(in_memory, _config(rotate=True))
    streamed = _streamed(fp)
    ctx = DiskLayerwiseContext(src, streamed, save_dir=tmp_path / "out" / "layers", dtype=torch.float32)
    with _Recorder() as rec:
        _run(streamed, _config(rotate=True), disk_ctx=ctx)
    assert sorted(rec.stats) == [0, 1]
    state = in_memory.state_dict()
    for i, layer_state in _saved_layers(tmp_path / "out", 2).items():
        for name in QK:
            torch.testing.assert_close(layer_state[f"{name}.weight"], state[f"model.layers.{i}.{name}.weight"])


# -- explicit validation -------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides,error,match",
    [
        ({"use_requant": False}, ValueError, "needs ReQuant enabled"),
        ({"a_bits": 4}, NotImplementedError, "W4A4 is not supported"),
        ({"rotation": RotationConfig(enabled=True, mode="spinquant")}, NotImplementedError, "QuaRot"),
    ],
    ids=["no-requant", "w4a4", "spinquant"],
)
def test_unsupported_combinations_are_rejected(overrides, error, match):
    config = _config()
    for key, value in overrides.items():
        setattr(config, key, value)
    with pytest.raises(error, match=match):
        _run(_llama(layers=1), config)


@pytest.mark.parametrize("qk,match", [
    ({"objective": "teacher_topk_kl_surrogate", "topk": 0}, "topk >= 1 and temperature > 0"),
    ({"objective": "teacher_topk_kl_surrogate", "temperature": 0.0}, "topk >= 1 and temperature > 0"),
    ({"objective": "logit", "proj_weight": -1.0}, "proj_weight must be >= 0"),
    ({"topk": 8}, "configure only the legacy teacher_topk_kl_surrogate"),
    ({"temperature": 2.0}, "configure only the legacy teacher_topk_kl_surrogate"),
    ({"proj_weight": 0.5}, "has no projection term"),
    ({"objective": "logit", "acceptance": "block"}, "acceptance applies only to the full objectives"),
    ({"objective": "softmax"}, "ambiguous legacy alias"),
], ids=["topk", "temperature", "proj-weight", "topk-with-full-kl", "temperature-with-full-kl",
        "proj-with-full-kl", "acceptance-with-logit", "softmax-alias"])
def test_invalid_joint_objective_settings_are_rejected(qk, match):
    with pytest.raises(ValueError, match=match):
        qk_phase2.joint_qk_settings(_config(**qk), driver="gptq_family")


def test_rtn_requant_rejects_joint_mode():
    from auto_quant import RTNConfig

    config = RTNConfig(bits=3, use_requant=True, rotation=RotationConfig(enabled=False),
                       requant=ReQuantHParams(qk=QKRefineHParams(mode="alternating")))
    with pytest.raises(NotImplementedError, match="GPTQ / GPTAQ"):
        driver.run_rtn(_llama(layers=1), config, _batches(), device="cpu", seqlen=T)


def test_gated_or_fused_attention_is_rejected():
    from test_hybrid_requant import FullAttn

    attn = FullAttn(16)
    layer = torch.nn.Module()
    layer.self_attn = attn
    linears = {f"self_attn.{n}": getattr(attn, n) for n in ("q_proj", "k_proj", "v_proj")}
    with pytest.raises(NotImplementedError, match="gated"):
        qk_phase2.find_qk_pair(layer, linears, list(linears))
    with pytest.raises(ValueError, match="only one of them"):
        qk_phase2.find_qk_pair(layer, linears, ["self_attn.q_proj", "self_attn.v_proj"])
    with pytest.raises(NotImplementedError, match="fused"):
        qk_phase2.find_qk_pair(layer, {"self_attn.qkv_proj": attn.v_proj}, ["self_attn.qkv_proj"])
    assert qk_phase2.find_qk_pair(layer, linears, ["self_attn.v_proj"]) is None


def test_mapping_check_catches_a_wrong_attention_assumption():
    model = _llama(layers=1)
    attn = model.model.layers[0].self_attn
    pair = qk_phase2.find_qk_pair(model.model.layers[0], {n: model.model.layers[0].get_submodule(n) for n in QK},
                                  list(QK))
    X = torch.randn(1, T, 64)
    cos, sin = model.model.rotary_emb(X, torch.arange(T).unsqueeze(0))
    weights = {"q_w": attn.q_proj.weight, "q_b": None, "k_w": attn.k_proj.weight, "k_b": None}
    assert qk_phase2.attention_mapping_error(pair, X, cos, sin, None, weights) < 1e-5
    pair.window = 4  # the module attends to everything causal; a window would be wrong
    assert qk_phase2.attention_mapping_error(pair, X, cos, sin, None, weights) > 1e-2


# -- 8: data parallel ------------------------------------------------------------------------


def _kernel_problem(seed=0, S=4, d=12, Hq=4, Hk=2, h=4):
    g = torch.Generator().manual_seed(seed)
    dt = torch.float64
    X = torch.randn(S, T, d, generator=g, dtype=dt)
    pos = torch.arange(T, dtype=dt)
    inv = 1.0 / (10000 ** (torch.arange(0, h, 2, dtype=dt) / h))
    emb = torch.cat([pos[:, None] * inv[None]] * 2, dim=-1)
    cos, sin = emb.cos()[None], emb.sin()[None]

    def side(H):
        W = torch.randn(H * h, d, generator=g, dtype=dt)
        scale = W.abs().amax(1, keepdim=True) / 7
        codes = torch.clamp(torch.round(W / scale + 0.4 * torch.randn(W.shape, generator=g, dtype=dt)), -8, 7)
        ref = project_dense(X, W, None, H, h, cos, sin, dt)[0].permute(1, 2, 0, 3)
        return QKSide(codes, scale.expand_as(W).contiguous(), torch.zeros_like(W), H, h), ref

    q, q_ref = side(Hq)
    k, k_ref = side(Hk)
    return q, k, QKCalibration(X, q_ref, k_ref, cos, sin)


def _refine(q, k, calib, reduce=None, objective="logit", **options):
    trace = []
    out = alternating_qk_refine(q, k, calib, min_int=-8, max_int=7, radius=2, rounds=2,
                                dtype=torch.float64, trace=trace, reduce=reduce, objective=objective, **options)
    return {"q": q.W_int, "k": k.W_int, "moves": [(r["q_moves"], r["k_moves"]) for r in out["rounds"]],
            "trace": [(s, r, c, m, acc) for s, r, c, m, _dF, acc in trace]}


def _shard(calib, lo, hi):
    return QKCalibration(calib.X[lo:hi], calib.q_ref[lo:hi], calib.k_ref[lo:hi], calib.cos, calib.sin)


def _kernel_worker(rank, world, init_file, out, bounds, options):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        q, k, calib = _kernel_problem()

        def reduce(t):
            t = t.contiguous().clone()
            dist.all_reduce(t)
            return t

        lo, hi = bounds[rank]
        torch.save(_refine(q, k, _shard(calib, lo, hi), reduce, **options), f"{out}_{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("options", [{}, {"objective": "teacher_topk_kl_surrogate", "topk": 5, "proj_weight": 0.3}],
                         ids=["logit", "surrogate-proj"])
@pytest.mark.parametrize("bounds", [((0, 2), (2, 4)), ((0, 4), (4, 4))], ids=["even", "empty-rank"])
def test_data_parallel_kernel_takes_the_single_process_decisions(tmp_path, bounds, options):
    mp.spawn(_kernel_worker, args=(2, str(tmp_path / "init"), str(tmp_path / "res"), bounds, options),
             nprocs=2, join=True)
    ranks = [torch.load(tmp_path / f"res_{r}.pt", weights_only=False) for r in range(2)]
    q, k, calib = _kernel_problem()
    single = _refine(q, k, calib, **options)
    for res in ranks:
        assert torch.equal(res["q"], single["q"]) and torch.equal(res["k"], single["k"])
        assert res["trace"] == single["trace"] and res["moves"] == single["moves"]
    q, k, calib = _kernel_problem()
    shard_only = _refine(q, k, _shard(calib, 0, 2), **options)  # what rank 0 alone would decide
    assert shard_only["trace"] != single["trace"]


def _two_rank_config():
    """``_config()`` at the ``beta`` this fixture was written with.

    The test below asks for bit-equal codes between two ranks and one
    process. The merged statistics differ from the single-process ones in
    summation order, so a near tie can flip: at the current default
    (``beta=0.25``) one does on this fixture, before and after the default
    changed. ``beta=0.3`` keeps the comparison on the fixture it was built on;
    the default is covered, with the tie traced, by
    ``test_two_ranks_at_the_default_beta_agree_and_differ_from_one_process_only_by_summation_order``.
    """
    config = _config()
    config.requant.beta = 0.3
    return config


def _pipeline_worker(rank, world, init_file, out, ep):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        qk_phase2.KERNEL_DTYPE = torch.float64
        model = _llama(seed=5)
        steps = []
        real_solve = qk_phase2.JointQKStep.solve

        def solve(step, *args):
            steps.append(step._rows)  # this rank's calibration windows
            return real_solve(step, *args)

        with patch.object(qk_phase2.JointQKStep, "solve", solve):
            _run(model, _two_rank_config(), _batches(n=4), expert_parallel_solve="true" if ep else "false")
        torch.save({"state": model.state_dict(), "rows": steps}, f"{out}_{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("ep", [False, True], ids=["data-parallel", "expert-parallel-owner"])
def test_two_rank_pipeline_uses_all_shards_and_ends_identical(tmp_path, ep):
    mp.spawn(_pipeline_worker, args=(2, str(tmp_path / "init"), str(tmp_path / "res"), ep), nprocs=2, join=True)
    ranks = [torch.load(tmp_path / f"res_{r}.pt", weights_only=False) for r in range(2)]
    assert [res["rows"] for res in ranks] == [[2, 2], [2, 2]]  # each rank solved on its own half
    for name, tensor in ranks[0]["state"].items():
        assert torch.equal(tensor, ranks[1]["state"][name]), name  # identical on every rank
    with patch.object(qk_phase2, "KERNEL_DTYPE", torch.float64):
        single = _llama(seed=5)
        _run(single, _two_rank_config(), _batches(n=4))
        rank0_only = _llama(seed=5)
        _run(rank0_only, _two_rank_config(), _batches(n=4)[:2])
    state = single.state_dict()
    for i in (0, 1):
        for name in QK:
            key = f"model.layers.{i}.{name}.weight"
            assert torch.equal(ranks[0]["state"][key], state[key]), key
    key = "model.layers.0.self_attn.q_proj.weight"
    assert not torch.equal(ranks[0]["state"][key], rank0_only.state_dict()[key])


# The same pipeline at the default ``beta`` (0.25), with the two questions kept apart:
# do the ranks agree with each other, and what makes two ranks differ from one process.


def _record_statistics(log, inject=None):
    """Spy on every Phase-1 solve: log its (merged) statistics, optionally replace them first."""
    real = driver._fasterquant

    def fasterquant(wrapper, config, **kwargs):
        if inject is not None:
            H, dXXT = inject[len(log)]
            wrapper.H = H.clone()
            if dXXT is not None and getattr(wrapper, "dXXT", None) is not None:
                wrapper.dXXT = dXXT.clone()
        dXXT = getattr(wrapper, "dXXT", None)
        log.append((wrapper.H.clone(), None if dXXT is None else dXXT.clone()))
        return real(wrapper, config, **kwargs)

    return patch.object(driver, "_fasterquant", fasterquant)


def _default_beta_worker(rank, world, init_file, out, mode):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        qk_phase2.KERNEL_DTYPE = torch.float64
        model, statistics = _llama(seed=5), []
        with _record_statistics(statistics):
            _run(model, _config(mode), _batches(n=4))
        torch.save({"state": model.state_dict(), "statistics": statistics}, f"{out}_{rank}.pt")
    finally:
        dist.destroy_process_group()


def _calibration_logit_error(state, windows):
    reference, model = _llama(seed=5), _llama(seed=5)
    model.load_state_dict(state)
    with torch.no_grad():
        return float(sum((model(ids).logits - reference(ids).logits).pow(2).sum() for ids in windows) ** 0.5)


@pytest.mark.parametrize("mode", ["alternating", "independent"])
def test_two_ranks_at_the_default_beta_agree_and_differ_from_one_process_only_by_summation_order(tmp_path, mode):
    """Rank agreement is exact; world size enters through the merged statistics' rounding alone.

    The merged ``H`` is the single-process one up to float32 summation order
    (one ulp here). GPTQ Phase-1 rounds error-compensated weights, so a
    weight within that perturbation of a rounding boundary can take the
    other code: in alternating mode on this fixture one does (layer 1
    ``q_proj``: ``w / scale = 0.5000038`` against ``0.4999993``), and its row
    then differs downstream. That is a tie, not a rank-dependent decision:
    one process given the merged statistics reproduces the two-rank model bit
    for bit. Bit equality with the plain single-process run is therefore
    asserted only where no tie is crossed (the ``beta=0.3`` fixture above).
    """
    from auto_quant.config import DEFAULT_REQUANT_BETA

    assert _config(mode).requant.beta == DEFAULT_REQUANT_BETA == 0.25  # the default, not pinned
    mp.spawn(_default_beta_worker, args=(2, str(tmp_path / "init"), str(tmp_path / "res"), mode),
             nprocs=2, join=True)
    ranks = [torch.load(tmp_path / f"res_{r}.pt", weights_only=False) for r in range(2)]

    # 1. Agreement between ranks: the same statistics and the same model, exactly.
    for name, tensor in ranks[0]["state"].items():
        assert torch.equal(tensor, ranks[1]["state"][name]), name
    assert len(ranks[0]["statistics"]) == len(ranks[1]["statistics"]) == 14
    for (H0, C0), (H1, C1) in zip(ranks[0]["statistics"], ranks[1]["statistics"]):
        assert torch.equal(H0, H1) and (C0 is None) == (C1 is None) and (C0 is None or torch.equal(C0, C1))

    # 2. Sensitivity to the world size. One process sees the same tokens ...
    with patch.object(qk_phase2, "KERNEL_DTYPE", torch.float64):
        single, single_statistics = _llama(seed=5), []
        with _record_statistics(single_statistics):
            _run(single, _config(mode), _batches(n=4))
        replay, replayed = _llama(seed=5), []
        with _record_statistics(replayed, inject=ranks[0]["statistics"]):
            _run(replay, _config(mode), _batches(n=4))
    # ... and its first statistics are the merged ones up to summation order in
    # float32 (measured: 2.4e-7 absolute at max |H| = 4.2, one ulp).
    H_single, H_merged = single_statistics[0][0], ranks[0]["statistics"][0][0]
    assert float((H_single - H_merged).abs().max()) <= 1e-6 * float(H_single.abs().max())
    # Given the merged statistics, one process makes every decision the two ranks made.
    for name, tensor in ranks[0]["state"].items():
        assert torch.equal(tensor, replay.state_dict()[name]), name
    # A crossed tie changes codes, not quality (measured: 3.4% lower error in
    # alternating mode, none crossed in independent mode).
    windows = _batches(n=4)
    one = _calibration_logit_error(single.state_dict(), windows)
    two = _calibration_logit_error(ranks[0]["state"], windows)
    assert abs(two - one) <= 0.1 * one, (one, two)


# -- 9: configuration, fingerprints, resume ----------------------------------------------------


def _cli():
    path = Path(__file__).parents[1] / "scripts" / "run_quantization.py"
    spec = importlib.util.spec_from_file_location("run_quantization_qk_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_and_yaml_round_trip(tmp_path):
    from auto_quant.config import ExperimentConfig

    cli = _cli()
    argv = ["run_quantization.py", "--pretrained-model", "m", "--quantized-model-dir", str(tmp_path / "o"),
            "--algorithm", "gptq", "--requant", "--requant-strategy", "parallel_greedy", "--rotate",
            "--requant-qk-mode", "alternating", "--requant-qk-rounds", "3", "--requant-qk-radius", "1",
            "--requant-qk-block", "32", "--requant-qk-objective", "teacher_topk_kl_surrogate", "--requant-qk-topk", "8",
            "--requant-qk-temperature", "2", "--requant-qk-proj-weight", "0.5", "--no-requant-qk-guard"]
    with patch.object(sys, "argv", argv):
        args = cli.get_args()
    config = cli._build_standalone_quant_config(args)
    assert config.requant.qk == QKRefineHParams(mode="alternating", rounds=3, radius=1, block=32,
                                                objective="teacher_topk_kl_surrogate", topk=8, temperature=2.0,
                                                proj_weight=0.5, guard=False)
    plain = argv[:argv.index("--requant-qk-objective")] + ["--no-requant-qk-guard"]
    with patch.object(sys, "argv", plain):  # no objective given: full KL, nothing legacy
        qk = cli._build_standalone_quant_config(cli.get_args()).requant.qk
    assert str(qk.objective) == "attention_kl" and qk.topk is None and qk.temperature is None
    with patch.object(sys, "argv", plain + ["--requant-qk-objective", "logit"]):
        assert str(cli._build_standalone_quant_config(cli.get_args()).requant.qk.objective) == "logit"
    assert str(config.requant.strategy) == "parallel_greedy" and config.rotation.enabled
    path = tmp_path / "config.yaml"
    cli._experiment_from_args(args).save(str(path))
    loaded = ExperimentConfig.load(str(path))
    assert str(loaded.quant.requant.qk.mode) == "alternating" and loaded.quant.requant.qk.rounds == 3
    with patch.object(sys, "argv", ["run_quantization.py", "--config", str(path)]):
        again = cli._build_standalone_quant_config(cli.get_args())
    assert again.requant.qk == config.requant.qk
    assert str(again.requant.strategy) == "parallel_greedy"
    # An old YAML without the field keeps the original behavior.
    ExperimentConfig.new(pretrained_model="m", output_dir="o").save(str(path))
    with patch.object(sys, "argv", ["run_quantization.py", "--config", str(path)]):
        old = cli._build_standalone_quant_config(cli.get_args())
    assert str(old.requant.qk.mode) == "independent"


@pytest.mark.parametrize("objective", ["attention_kl", "attention_prob_mse"])
def test_full_objective_pipeline_and_cli_options(objective, tmp_path):
    model = _llama(layers=1, hidden=16, heads=2, kv_heads=1)
    with _Recorder() as rec:
        _run(model, _config(objective=objective, guard=False, rounds=1, radius=1,
                           block=4, proposal_budget=4, exact_budget=32, tile=6), _batches(n=2))
    assert rec.stats[0]["objective"] == objective
    assert rec.stats[0]["objective_after"] <= rec.stats[0]["objective_before"] + 1e-10
    cli = _cli()
    argv = ["run_quantization.py", "--pretrained-model", "m", "--quantized-model-dir", str(tmp_path),
            "--algorithm", "gptq", "--requant", "--requant-qk-mode", "alternating",
            "--requant-qk-objective", objective, "--requant-qk-tile", "16",
            "--requant-qk-max-displacement", "3", "--requant-qk-proposal-budget", "7",
            "--requant-qk-exact-budget", "40", "--requant-qk-near-zero", "1e-9",
            "--requant-qk-accept-atol", "1e-11"]
    with patch.object(sys, "argv", argv):
        config = cli._build_standalone_quant_config(cli.get_args())
    qk = config.requant.qk
    assert str(qk.objective) == objective and qk.tile == 16 and qk.max_displacement == 3
    assert qk.proposal_budget == 7 and qk.exact_budget == 40
    assert qk.near_zero == 1e-9 and qk.accept_atol == 1e-11


@pytest.mark.parametrize(
    "extra,error",
    [([], ValueError), (["--requant", "--algorithm", "rtn"], NotImplementedError),
     (["--requant", "--a-bits", "4"], NotImplementedError)],
    ids=["no-requant", "rtn", "w4a4"],
)
def test_cli_rejects_unsupported_joint_combinations(tmp_path, extra, error):
    cli = _cli()
    argv = ["run_quantization.py", "--pretrained-model", "m", "--quantized-model-dir", str(tmp_path),
            "--requant-qk-mode", "alternating", *extra]
    with patch.object(sys, "argv", argv):
        args = cli.get_args()
    with pytest.raises(error):
        cli._build_standalone_quant_config(args)


def test_fingerprint_covers_joint_settings_but_not_the_default():
    from auto_quant.calibration.driver import _config_fingerprint

    base = _config("independent")
    assert _config_fingerprint(base) == _config_fingerprint(_config("independent", rounds=7, radius=3, block=8))
    joint = _config("alternating")
    assert _config_fingerprint(joint) != _config_fingerprint(base)
    assert _config_fingerprint(joint) != _config_fingerprint(_config("alternating", rounds=5))
    for option in ({"objective": "logit"}, {"objective": "teacher_topk_kl_surrogate"}, {"acceptance": "block"},
                   {"guard": True}):
        assert _config_fingerprint(joint) != _config_fingerprint(_config("alternating", **option))


def _save_source(model, tmp_path):
    from safetensors.torch import save_file

    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(src / "model.safetensors"))
    return src


def _streamed(reference):
    model = copy.deepcopy(reference)
    for block in model.model.layers:
        block.to_empty(device="meta")
    return model


def _saved_layers(out, n):
    return {i: torch.load(out / "layers" / f"layer_{i:04d}.pt", weights_only=False)["state_dict"] for i in range(n)}


def test_disk_layerwise_resume_reproduces_the_joint_run_and_rejects_another_mode(tmp_path):
    from auto_quant.modeling.disk_layerwise import DiskLayerwiseContext

    fp = _llama(seed=6, layers=3)
    src = _save_source(fp, tmp_path)
    out = tmp_path / "out"
    expected = copy.deepcopy(fp)
    expected_q = _run(expected, _config())

    model = _streamed(fp)
    ctx = DiskLayerwiseContext(src, model, save_dir=out / "layers", dtype=torch.float32)
    real_load = ctx.load_block

    def crash(layers, i, dev):
        if i == 2:
            raise RuntimeError("simulated crash")
        return real_load(layers, i, dev)

    ctx.load_block = crash
    with pytest.raises(RuntimeError, match="simulated crash"):
        _run(model, _config(), disk_ctx=ctx)

    other = _streamed(fp)
    rejected = DiskLayerwiseContext(src, other, save_dir=out / "layers", dtype=torch.float32, resume=True)
    with pytest.raises(RuntimeError, match="different run .*config"):
        _run(other, _config("independent"), disk_ctx=rejected)

    model = _streamed(fp)
    resumed = DiskLayerwiseContext(src, model, save_dir=out / "layers", dtype=torch.float32, resume=True)
    quantizers = _run(model, _config(), disk_ctx=resumed)
    assert resumed.start_layer == 2
    state = expected.state_dict()
    for i, layer_state in _saved_layers(out, 3).items():
        for key, tensor in layer_state.items():
            assert torch.equal(tensor, state[f"model.layers.{i}.{key}"]), (i, key)
    for key in expected_q:
        assert torch.equal(quantizers[key].scale, expected_q[key].scale), key
