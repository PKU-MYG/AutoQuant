"""QuaRot's R4, the online Hadamard in front of ``down_proj``, in every stage of a run.

R4 has two halves that are only right together: ``down_proj`` stores ``W M^T``, and its input is multiplied by ``M`` at
run time. A stage that sees one half still runs: a statistic of the raw input, a weight that was not rotated, a
checkpoint loaded without the transform. So every stage is compared with float64 references that share no code with it:

* ``M`` is the matrix of the official implementation (github.com/spcl/QuaRot, ``fake_quant/hadamard_utils.py``);
* the teacher's inputs of ``down_proj`` are those of the original model, since R1 and R2 cancel in front of it;
* the student's are those of a plain model without wrappers, which holds the finished weights with ``M`` undone.
"""
from __future__ import annotations

import contextlib
import copy
import json
import shutil
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

import auto_quant.kernels.requant as kernel
from auto_quant import AutoQuant, CalibrationConfig, GPTAQConfig, GPTQConfig, RTNConfig
from auto_quant.algorithms.transforms.rotation import (
    RotationConfig,
    RotationTransform,
    unwrap_online_hadamard_for_export,
    wrap_online_hadamard_for_inference,
)
from auto_quant.algorithms.transforms.rotation.hadamard import apply_exact_had_to_linear, online_hadamard
from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear
from auto_quant.algorithms.transforms.rotation.record import ONLINE_HADAMARD_METHOD, marked_rotation
from auto_quant.config import REQUANT_COMPENSATION, ReQuantHParams
from auto_quant.exceptions import AutoQuantConfigurationError
from eval.model_loader import load_eval_model

from _dependency_models import block_states, closed_form, linear_inputs, relative_error
from _hardware import requires_cuda
from test_gptq_dependency_order import recorded_statistics
from test_rotation_exactness import IDS, _config, _disk_run, _divergence, _loaded, _logits, _model, _same, _tensors

R12, R4 = RotationConfig(), RotationConfig(online_compensation=True)
#: 192 = 12 * 16 and 48 = 12 * 4: like the 12288 = 12 * 1024 of Qwen3-8B no powers of two.
SIZES = {
    "qwen3": dict(intermediate_size=192),
    "qwen3_5_moe_text": dict(moe_intermediate_size=48, shared_expert_intermediate_size=192),
}
#: Error of a statistic collected in float32, and the least error of one collected in the other coordinates.
EXACT, WRONG = 2e-4, 0.1


def quarot_matrix(size):
    """``M`` with ``matmul_hadU(x) = M x``: butterflies of neighbours, then the 12 x 12 matrix of ``get_had12``."""
    row = torch.tensor([1.0 if sign == "+" else -1.0 for sign in "+-+---+++-+"], dtype=torch.float64)
    core = torch.ones(12, 12, dtype=torch.float64)
    core[0, 1:], core[1:, 1:] = -1, torch.stack([row.roll(i) for i in range(11)])
    core = core if size % 12 == 0 else core[:1, :1]
    butterflies = torch.ones(1, 1, dtype=torch.float64)
    while len(core) * len(butterflies) < size:
        butterflies = torch.kron(torch.tensor([[1.0, 1], [1, -1]], dtype=torch.float64), butterflies)
    return torch.kron(core, butterflies) / size ** 0.5


def _original(kind, dtype=torch.float32):
    return _model(kind, dtype=dtype, **SIZES[kind])


def _rotated(model, rotation):
    return RotationTransform(copy.deepcopy(rotation)).apply(copy.deepcopy(model), device="cpu")


@torch.no_grad()
def _outputs(model):
    device = next(model.parameters()).device
    return torch.cat([model(ids.to(device)).logits for ids in IDS.split(1)]).cpu()


def _down(name):
    return name.endswith("down_proj")


# -- the transform -------------------------------------------------------------------------


@pytest.mark.parametrize("size", (64, 48, 192))
def test_both_halves_are_the_matrix_of_quarot(size):
    M, x = quarot_matrix(size), torch.randn(7, size, dtype=torch.float64)
    assert relative_error(M @ M.T, torch.eye(size)) < 1e-12
    linear = nn.Linear(size, 5, bias=False, dtype=torch.float64)
    weight, want = linear.weight.detach().clone(), linear(x).detach()
    apply_exact_had_to_linear(linear)
    assert relative_error(online_hadamard(x), x @ M.T) < 1e-12 and relative_error(linear.weight, weight @ M.T) < 1e-12
    assert relative_error(online_hadamard(x.float()), x @ M.T) < 1e-6
    assert relative_error(linear(online_hadamard(x)), want) < 1e-12
    assert min(relative_error(linear(x), want), relative_error(online_hadamard(x) @ weight.T, want)) > WRONG


@pytest.mark.parametrize("kind", SIZES)
def test_r4_changes_nothing_before_quantization(kind, monkeypatch):
    original = _original(kind, torch.float64)
    for norm in {type(m) for m in original.modules() if type(m).__name__.endswith("RMSNorm")}:
        # transformers computes them in float32, which would hide what the rotation adds.
        monkeypatch.setattr(norm, "forward", lambda self, x: self.weight * x * torch.rsqrt(
            x.square().mean(-1, keepdim=True) + (self.eps if hasattr(self, "eps") else self.variance_epsilon)))
    want, plain, rotated = _outputs(original), _rotated(original, R12), _rotated(original, R4)
    print("R1 + R2", relative_error(_outputs(plain), want), "with R4", relative_error(_outputs(rotated), want))
    assert relative_error(_outputs(plain), want) < 1e-9 and relative_error(_outputs(rotated), want) < 1e-9
    weights = {name.replace(".module.", "."): tensor for name, tensor in rotated.state_dict().items()}
    wrapped = {name for name, module in rotated.named_modules() if isinstance(module, OnlineHadamardLinear)}
    assert wrapped == {name for name, module in plain.named_modules() if isinstance(module, nn.Linear) and _down(name)}
    for name, tensor in plain.state_dict().items():  # R4 is on the inputs of down_proj and nowhere else
        if name.removesuffix(".weight") in wrapped:
            assert relative_error(weights[name], tensor @ quarot_matrix(tensor.shape[1]).T) < 1e-12
        else:
            assert torch.equal(weights[name], tensor), name
    assert wrap_online_hadamard_for_inference(rotated) == 0  # no second transform
    assert relative_error(_outputs(rotated), want) < 1e-9
    assert unwrap_online_hadamard_for_export(rotated) == len(wrapped)
    assert relative_error(_outputs(rotated), want) > WRONG  # one half alone


# -- calibration, initialization and coordinate descent ----------------------------------------


@contextlib.contextmanager
def recorded_jobs(model):
    """``{(layer, name): tensors}``: what the coordinate descent of every linear starts from, and its result."""
    jobs, solve = {}, kernel._run_requant_job

    def run_job(job, *, device=None):
        kernel._materialize_job_tensors(job, device or job.mod.weight.device)
        names = {module: name for name, module in model.named_modules()}
        layer, name = names[job.mod].removesuffix(".module").partition("layers.")[2].split(".", 1)
        seen = jobs[int(layer), name] = {}
        order = slice(None) if job.invperm is None else job.invperm.cpu()  # act_order: the solve permutes the columns
        for key in ("W_orig", "Q_w", "H_orig", "dXXT", "cross"):
            tensor = getattr(job, key)
            seen[key] = None if tensor is None else tensor.detach().to("cpu", copy=True)[:, order]
        for key in ("H_orig", "dXXT"):
            seen[key] = None if seen[key] is None else seen[key][order]
        result = solve(job, device=device)
        seen["Q"] = job.mod.weight.detach().to("cpu", copy=True)
        return result

    with patch.object(kernel, "_run_requant_job", run_job):
        yield jobs


def _settings(algorithm, target, act_order):
    cls = {"rtn": RTNConfig, "gptq": GPTQConfig, "gptaq": GPTAQConfig}[algorithm]
    fields = dict(bits=4, sym=True, group_size=16, rotation=copy.deepcopy(R4))
    fields.update({} if algorithm == "rtn" else dict(act_order=act_order))
    if target is not None:
        scope = {} if target == "residual" else dict(reference_scope="paired")
        fields.update(use_requant=True, requant=ReQuantHParams(
            strategy="parallel_greedy", mismatch="none" if target == "none" else "paired", **scope))
    return cls(**fields)


def _plain_student(model, like):
    """The finished ``model`` in float64 and without wrappers: ``Q M`` reads what the wrapped ``Q`` reads behind ``M``."""
    state = {name.replace(".module.", "."): tensor.double() for name, tensor in model.state_dict().items()}
    for name in state:
        if name.endswith("down_proj.weight"):
            state[name] = state[name] @ quarot_matrix(state[name].shape[1])
    plain = copy.deepcopy(like).double()
    plain.load_state_dict(state)
    return plain


def _correlation_error(got, want, left, right):
    """Error of a ``(2/n) left^T right``, relative to its factors: the product can be small, and zero in the first block."""
    return float((got.double() - want).norm() / ((2.0 / len(right)) * left.norm() * right.norm()).clamp_min(1e-30))


#: No refinement, H-only, dXXT of the paired outputs, and the default: sums of the residual stream for its writers.
CASES = [(algorithm, target) for algorithm in ("rtn", "gptq", "gptaq") for target in (None, "none", "paired", "residual")
         if (algorithm, target) != ("rtn", None)]  # which collects nothing


@pytest.mark.parametrize("device", ("cpu", pytest.param("cuda:0", marks=requires_cuda)))
@pytest.mark.parametrize("kind", SIZES)
@pytest.mark.parametrize("algorithm, target", CASES)
def test_every_stage_works_in_the_rotated_coordinates(algorithm, target, kind, device, tmp_path):
    original = _original(kind)
    reference, model = _rotated(original, R12), copy.deepcopy(original)
    config = _settings(algorithm, target, act_order=kind == "qwen3")
    run = AutoQuant(model, config, CalibrationConfig(nsamples=len(IDS), seqlen=IDS.shape[1]),
                    calib_data=list(IDS), device=device, solve_intra_parallel=1)
    with recorded_statistics() as statistics, recorded_jobs(model) as jobs:
        run.quantize()

    batches, model = list(IDS.split(1)), model.cpu()
    student, reference = _plain_student(model, reference), reference.double()
    raw_u, raw_x = linear_inputs(student, batches), linear_inputs(reference, batches)
    raw_x.update({key: x for key, x in linear_inputs(original.double(), batches).items() if _down(key[1])})
    linears = {key for key in raw_u if not key[1].endswith("shared_expert_gate")}
    assert set(jobs) == (linears if target else set()) and set(statistics) == (set() if algorithm == "rtn" else linears)

    def turned(key, x):
        return x @ quarot_matrix(x.shape[1]).T if _down(key[1]) else x

    paired = set()
    for key in linears:
        if ".experts." in key[1]:  # the two models route different tokens to it: nothing to pair
            raw_x[key] = None
        u, x = turned(key, raw_u[key]), None if raw_x[key] is None else turned(key, raw_x[key])
        job = jobs.get(key)
        writes, inputs = job is not None and job["cross"] is not None, u
        if writes and "shared_expert" in key[1]:  # its output is multiplied by a gate before it joins the stream
            gate = student.model.layers[key[0]].mlp.shared_expert_gate
            inputs = u * gate(raw_u[key[0], "mlp.shared_expert_gate"]).sigmoid().detach()
        for seen, names, rows in ((statistics.get(key), ("H", "dXXT"), u), (job, ("H_orig", "dXXT"), inputs)):
            if seen is None:
                continue
            H, C, _ = closed_form(rows, x)
            hessian, dXXT = (None if seen[name] is None else seen[name].cpu() for name in names)
            assert relative_error(hessian, H) < EXACT, key
            if dXXT is not None:
                paired.add(key)
                assert _correlation_error(dXXT, C, x - rows, rows) < EXACT, key
            if _down(key[1]):
                other, correlation, _ = closed_form(raw_u[key], raw_x[key])
                assert relative_error(hessian, other) > WRONG, key
                assert dXXT is None or relative_error(dXXT, correlation) > WRONG, key

        weight = reference.model.layers[key[0]].get_submodule(key[1]).weight
        stored = turned(key, weight)
        final = dict(model.model.layers[key[0]].named_modules())[key[1]].weight  # through the wrapper
        assert relative_error(final, stored) < 0.8 and (not _down(key[1]) or relative_error(final, weight) > 1.2), key
        if job is None:
            continue
        assert relative_error(job["W_orig"], stored) < 1e-6 and relative_error(job["Q_w"], stored) < 0.5, key
        assert torch.equal(job["Q"], final), key
        # The objective from the raw activations: what the linear adds to the stream against the target of the solve.
        ideal = inputs @ stored.T
        missing = torch.zeros_like(ideal) if job["dXXT"] is None else x @ stored.T - ideal
        if writes:  # the reference sum less what the student's stream holds already, a row per token
            states = [(block_states(student, ids, key[0]), block_states(reference, ids, key[0])) for ids in batches]
            start, end = ("r", "y") if _down(key[1]) else ("h", "r")
            missing = torch.cat([(t[end] - s[start]).flatten(0, -2) for s, t in states]) - ideal
            if "shared_expert" in key[1]:  # and the routed experts have added
                missing -= torch.cat([(s[end] - s[start]).flatten(0, -2) for s, _ in states]) - inputs @ final.double().T
            assert _correlation_error(job["cross"], (2.0 / len(u)) * missing.T @ inputs, missing, inputs) < EXACT, key
        before, after = (float((ideal + REQUANT_COMPENSATION * missing - inputs @ q.double().T).square().sum())
                         for q in (job["Q_w"], job["Q"]))
        assert after < before or torch.equal(job["Q_w"], job["Q"]), key
    downs = {key for key in linears if _down(key[1]) and ".experts." not in key[1]}
    assert downs <= paired if algorithm == "gptaq" or target == "paired" else target == "residual" or not paired
    assert {key for key in downs if key in jobs and jobs[key]["cross"] is not None} == (downs if target == "residual" else set())
    assert not target or any(not torch.equal(jobs[key]["Q_w"], jobs[key]["Q"]) for key in downs)

    # The function of the run: as a plain model, and as the checkpoint it leaves.
    want = _outputs(model.to(device))
    assert relative_error(want, _outputs(student)) < EXACT
    run.export(str(tmp_path))
    assert not any(".module." in name for name in _tensors(tmp_path))
    reloaded, settings = load_eval_model(tmp_path, dtype=torch.float32)
    assert settings.needs_runtime_hadamard and torch.equal(_outputs(reloaded.to(device)), want)
    wrapped = [name for name, module in reloaded.named_modules() if isinstance(module, OnlineHadamardLinear)]
    assert len(wrapped) == sum(_down(name) for _, name in linears) and all(_down(name) for name in wrapped)


# -- checkpoints -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    path = tmp_path_factory.mktemp("quarot") / "source"
    _model("qwen3", dtype=torch.bfloat16, **SIZES["qwen3"]).save_pretrained(path)
    return path


def _disk(source, out, rotation, **fields):
    from auto_quant.export.exporter import write_quant_settings

    config = _config(rotation, **fields)
    shutil.rmtree(out / "layers", ignore_errors=True)
    write_quant_settings(_disk_run(source, out, config), "fake", config)
    return out


def _memory(source, out, rotation, **fields):
    calibration = CalibrationConfig(nsamples=len(IDS), seqlen=IDS.shape[1])
    run = AutoQuant(_loaded(source), _config(rotation, **fields), calibration, calib_data=list(IDS), device="cpu")
    run.quantize()
    run.export(str(out))
    return out


@pytest.fixture(scope="module")
def finished(source, tmp_path_factory):
    return _disk(source, tmp_path_factory.mktemp("quarot") / "r4", R4)


@pytest.fixture
def checkpoint(finished, tmp_path):
    return shutil.copytree(finished, tmp_path / "checkpoint")


@pytest.mark.parametrize("write", (_memory, _disk))
def test_a_checkpoint_says_that_it_needs_r4(write, source, finished, tmp_path):
    """Weights that are loaded without the transform run, too, and nothing in their names tells."""
    import transformers
    from transformers.quantizers import auto

    reference, out = _logits(_loaded(source)), write(source, tmp_path / "out", R4)
    assert _same(_tensors(out), _tensors(finished))
    config = json.loads((out / "config.json").read_text())
    recorded = json.loads((out / "quant_config.json").read_text())["rotation"]
    assert recorded["enabled"] and recorded["mode"] == "quarot" and recorded["online_compensation"]
    assert config["quantization_config"] == {"quant_method": ONLINE_HADAMARD_METHOD, "rotation": recorded}
    assert marked_rotation(out) is None  # that would be a local rotation, with a file of its own
    assert _divergence(_logits(_loaded(out)), reference) < 0.01
    with patch.object(auto.logger, "warning") as warning:  # not caplog: other tests change the level of this logger
        bare = transformers.AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16).eval()
    assert _divergence(_logits(bare), reference) > WRONG and ONLINE_HADAMARD_METHOD in str(warning.call_args_list)
    write(source, out, R12)  # R1 and R2 are in the weights: any engine runs them
    assert "quantization_config" not in json.loads((out / "config.json").read_text())
    assert _divergence(_logits(_loaded(out)), reference) < 0.01


def test_r4_is_restored_from_either_record(checkpoint):
    want, config = _logits(_loaded(checkpoint)), checkpoint / "config.json"
    (checkpoint / "config.yaml").unlink()
    settings = (checkpoint / "quant_config.json").read_text()
    (checkpoint / "quant_config.json").unlink()
    assert torch.equal(_logits(_loaded(checkpoint)), want)
    (checkpoint / "quant_config.json").write_text(settings)  # as it was written before the mark existed
    config.write_text(json.dumps({k: v for k, v in json.loads(config.read_text()).items() if k != "quantization_config"}))
    assert torch.equal(_logits(_loaded(checkpoint)), want)


@pytest.mark.parametrize("marked", (True, False))
@pytest.mark.parametrize("write", (_memory, _disk))
def test_a_checkpoint_with_r4_is_not_rotated_again(checkpoint, tmp_path, write, marked):
    if not marked:
        config = json.loads((checkpoint / "config.json").read_text())
        del config["quantization_config"]
        (checkpoint / "config.json").write_text(json.dumps(config))
    with pytest.raises(AutoQuantConfigurationError, match="Start from the original checkpoint"):
        write(checkpoint, tmp_path / "again", R4)


def test_packed_weights_say_that_they_need_r4(source, tmp_path):
    from auto_quant.export.int4_runtime import pack_model_from_layer_dir, stale_int4_problem

    out, packed = tmp_path / "out", tmp_path / "int4"
    manifest = packed / "int4_manifest.json"
    for rotation, other in ((R4, R12), (R12, R4)):
        pack_model_from_layer_dir(_disk(source, out, rotation, bits=4), packed)
        entry = json.loads(manifest.read_text())["rotation"]
        assert (entry is not None and entry["online_compensation"]) == (rotation is R4)
        assert stale_int4_problem(packed, out) is None
        shutil.rmtree(_disk(source, out, other, bits=4) / "layers")
        assert "needs the online Hadamard" in stale_int4_problem(packed, out)
        manifest.write_text(json.dumps({k: v for k, v in json.loads(manifest.read_text()).items() if k != "rotation"}))
        assert stale_int4_problem(packed, out) is None  # an earlier manifest does not tell
