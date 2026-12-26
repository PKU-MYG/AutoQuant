"""The complete Phase-2 objective of the residual writers, for every initialiser and kind of residual stream.

A writer's output is multiplied by what its block multiplies it with (a shared expert's gate ``g``, hyper-connection weights
``a_b``) and added to the stream, next to a parallel branch ``Z``. With the original weight ``W``, the reference stream
unmarked and the quantized one with a hat, the difference of the two streams behind the block's addition is, along
``u = a_hat / |a_hat|``,

    own    = (u . a) g W V - |a_hat| g_hat W V_hat,
    stream = sum_b u_b (s_b - s_b_hat) + (u . a) Z - |a_hat| Z_hat,

and a solve with ``requant.compensation = alpha`` and ``requant.residual_compensation = beta`` minimises

    (2/n) sum_t omega_t |Q D_t - (W D_t + alpha own_t + beta stream_t)|^2,    D = |a_hat| g_hat V_hat.

The reference below replays both finished models in float64 and builds each term from these definitions. It shares no code
with the pipeline, whose statistics are collected while the block is being refined.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

import _residual_models as rm
import auto_quant.kernels.requant as kernel
from auto_quant.algorithms.quantization import act
from auto_quant.algorithms.transforms.rotation import RotationConfig
from auto_quant.algorithms.transforms.rotation.hadamard import matmul_hadU
from auto_quant.calibration import driver
from auto_quant.config import QuantConfig, ReQuantHParams, resolve_requant_policy
from auto_quant.exceptions import AutoQuantConfigurationError

ALGORITHMS = ("rtn", "gptq", "gptaq")
KINDS = ("dense", "moe", "qwen4")


def _tokens(vocab, windows=5, length=24):
    ids = torch.randint(2, vocab, (windows, length), generator=torch.Generator().manual_seed(7))
    return ids


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """``kind -> (float32 model, calibration batches)``; every test works on copies."""
    made = {}

    def make(kind):
        if kind in made:
            return made[kind]
        if kind == "qwen4":
            transformers = pytest.importorskip("transformers")
            if not hasattr(transformers, "Qwen4MoeForCausalLM"):
                pytest.skip("this transformers release has no Qwen4")
            from _qwen4_models import build_checkpoint
            from auto_quant.modeling.fused_moe.replace_modules import apply_replacements, materialize_model_, release_original_module_

            path = build_checkpoint(tmp_path_factory.mktemp("qwen4") / "source", num_hidden_layers=4, layer_types=[
                "linear_attention", "linear_attention", "linear_attention", "full_attention"])
            model = apply_replacements(transformers.AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval())
            materialize_model_(model)
            release_original_module_(model)
            made[kind] = model, list(_tokens(240).split(2))
        else:
            model = rm.build_native_model(("linear_attention", "full_attention"), mlp=kind, d=32, h=16)
            made[kind] = model, list(_tokens(rm.dm.VOCAB, length=16).split(2))
        return made[kind]

    return make


def _config(algorithm="rtn", *, bits=3, a_bits=16, rotated=False, **requant):
    options = dict(num_sweeps=2, strategy="parallel_greedy", threshold="exact", min_gain_eps=0.2)
    extra = {} if algorithm == "rtn" else dict(block_size=16, act_order=True, static_groups=True)
    return QuantConfig(
        algorithm=algorithm, bits=bits, a_bits=a_bits, group_size=16, sym=True, clip_scale_search=False, use_requant=True,
        requant=ReQuantHParams(**{**options, **requant}),
        rotation=RotationConfig(enabled=rotated, scheme="local", local_windows=3), **extra,
    )


def _run(model, config, batches):
    """The quantized copy of ``model`` and the statistics of every solved job: ``{(block, name): job}``."""
    model, jobs, block = copy.deepcopy(model), {}, [None]
    execute, set_layer = kernel._execute_requant_jobs, driver.requant_diag.set_layer

    def spy(batch, **kwargs):
        for job in batch:
            back = slice(None) if job.invperm is None else job.invperm
            copied = {
                key: None if (value := getattr(job, key)) is None else value.detach().double().clone()
                for key in ("H_orig", "dXXT", "cross", "row_energy")
            }
            for key in ("H_orig", "dXXT"):
                if copied[key] is not None:
                    copied[key] = copied[key][back][:, back]
            if copied["cross"] is not None:
                copied["cross"] = copied["cross"][:, back]
            jobs[block[0], job.name] = SimpleNamespace(cfg=job.cfg, **copied)
        return execute(batch, **kwargs)

    def in_block(index):
        block[0] = index
        return set_layer(index)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kernel, "_execute_requant_jobs", spy)
        patch.setattr(driver, "_execute_requant_jobs", spy)
        patch.setattr(driver.requant_diag, "set_layer", in_block)
        run = driver.run_rtn if config.algorithm == "rtn" else driver.run_gptq_family
        run(model, config, batches, device="cpu", seqlen=batches[0].shape[1])
    return model, jobs


# -- the reference ----------------------------------------------------------------------------------------------------------


@torch.no_grad()
def _pieces(model, batches, a_bits=16):
    """``{(block, writer): pieces of its sum}`` of a float64 replay: ``s`` [n, B, d], ``a`` [n, B], ``Z``, ``g``, ``V``.

    With ``a_bits`` the projections' inputs are quantized as in deployment.
    """
    model, seen, handles = copy.deepcopy(model).double(), {}, []
    for module in model.modules():
        if hasattr(module, "ngram_embedding"):  # the pipeline pins this table: no ``.double()`` reaches it
            module.ngram_embedding = torch.nn.Embedding.from_pretrained(module.ngram_embedding.weight.detach().double())
    if a_bits < 16:
        for block in model.model.layers:
            act.wrap_block_actquant(block)
            act.configure_block_actquant(block, a_bits=a_bits)

    def keep(slot, key, value, *shape):
        seen.setdefault(slot, {}).setdefault(key, []).append(value.detach().double().reshape(*shape).clone())

    for index, block in enumerate(model.model.layers):
        attention = "linear_attn.out_proj" if getattr(block, "linear_attn", None) is not None else "self_attn.o_proj"
        gated = hasattr(block.mlp, "shared_expert_gate")
        mlp = "mlp.shared_expert.down_proj" if gated else "mlp.down_proj"
        for name, connection in ((attention, "attn_hyper_connection"), (mlp, "mlp_hyper_connection")):
            slot = index, name
            if hasattr(block, connection):
                def on_connection(_m, args, out, slot=slot):
                    copies = out[2].shape[-1]
                    keep(slot, "s", args[0], -1, copies, args[0].shape[-1] // copies)
                    keep(slot, "a", out[2], -1, copies)

                handles.append(getattr(block, connection).register_forward_hook(on_connection))
            else:
                reads = block if name == attention else block.post_attention_layernorm
                handles.append(reads.register_forward_pre_hook(
                    lambda _m, args, slot=slot: keep(slot, "s", args[0], -1, 1, args[0].shape[-1])
                ))
            handles.append(act.unwrap_weight_module(block.get_submodule(name)).register_forward_pre_hook(
                lambda _m, args, slot=slot: keep(slot, "V", args[0], -1, args[0].shape[-1])
            ))
        if gated:
            slot, inner = (index, mlp), block.mlp.experts_forward

            def routed(*args, slot=slot, inner=inner, **kwargs):
                out = inner(*args, **kwargs)
                keep(slot, "Z", out, -1, out.shape[-1])
                return out

            block.mlp.experts_forward = routed
            handles.append(block.mlp.shared_expert_gate.register_forward_hook(
                lambda _m, _a, out, slot=slot: keep(slot, "g", torch.sigmoid(out), -1, 1)
            ))
    for batch in batches:
        model(batch)
    for handle in handles:
        handle.remove()
    pieces = {}
    for slot, parts in seen.items():
        parts = {key: torch.cat(values) for key, values in parts.items()}
        parts.setdefault("a", torch.ones(parts["s"].shape[:2], dtype=torch.float64))
        parts.setdefault("g", torch.ones(len(parts["s"]), 1, dtype=torch.float64))
        parts.setdefault("Z", torch.zeros(len(parts["s"]), parts["s"].shape[-1], dtype=torch.float64))
        pieces[slot] = SimpleNamespace(**parts)
    return pieces


def _problem(f, q, W, alpha, beta, weighted=False, read=None):
    """``D``, the compensated residual and the token weights of the writer with original weight ``W``.

    ``q.V`` is what the quantized weight multiplies; ``read`` is the same thing in the coordinates of ``W``, if they differ.
    """
    W, read = W.detach().double(), q.V if read is None else read
    size = q.a.norm(dim=1, keepdim=True)
    u = q.a / size
    along = (u * f.a).sum(1, keepdim=True)
    own = along * f.g * (f.V @ W.t()) - size * q.g * (read @ W.t())
    stream = (u[..., None] * (f.s - q.s)).sum(1) + along * f.Z - size * q.Z
    omega = torch.ones(len(own), dtype=torch.float64)
    if weighted:
        ends = [p.s + p.a[..., None] * (p.Z + p.g * (v @ W.t()))[:, None] for p, v in ((f, f.V), (q, read))]
        energy = ends[0].square().mean((1, 2)).sort().values
        median = energy[(len(energy) - 1) // 2]
        omega = median / (median + (ends[0] - ends[1]).square().mean((1, 2)))
    return size * q.g * q.V, alpha * own + beta * stream, omega


def _off(got, want):
    difference, scale = float((got - want).abs().max()), float(want.abs().max())
    return difference / scale if scale else difference  # the first block's stream carries no error at all


SHARES = {
    "complete": dict(), "own_only": dict(residual_compensation=0.0), "stream_only": dict(compensation=0.0, residual_compensation=0.25),
    "both": dict(compensation=0.25, residual_compensation=0.75),
    "weighted": dict(token_weight="mismatch"), "weighted_both": dict(compensation=0.25, residual_compensation=0.5, token_weight="mismatch"),
    "a4": dict(a_bits=4), "a4_both": dict(a_bits=4, compensation=0.5, residual_compensation=0.25),
}


@pytest.mark.parametrize("shares", SHARES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_writers_solve_the_written_objective(models, algorithm, kind, shares):
    original, batches = models(kind)
    options = SHARES[shares]
    quantized, jobs = _run(original, _config(algorithm, **options), batches)
    alpha = options.get("compensation", 0.5)
    beta = options.get("residual_compensation", alpha)
    reference, student = _pieces(original, batches), _pieces(quantized, batches, options.get("a_bits", 16))
    assert len(reference) == 2 * len(original.model.layers)
    for (index, name), f in reference.items():
        job, W = jobs[index, name], original.model.layers[index].get_submodule(name).weight
        D, residual, omega = _problem(f, student[index, name], W, alpha, beta, "token_weight" in options)
        k = 2 / len(D)
        shown = job.cfg.compensation
        assert _off(job.H_orig, k * (D * omega[:, None]).t() @ D) < 2e-5
        assert _off(job.cross * shown, k * (residual * omega[:, None]).t() @ D) < 5e-4
        assert _off(job.row_energy * shown**2, k * (omega[:, None] * residual.square()).sum(0)) < 5e-4
    writers = {name for _, name in reference}
    for (index, name), job in jobs.items():
        if name in writers:
            continue
        routed = ".experts." in name
        assert job.cross is None and (job.dXXT is None) == (routed or alpha == 0.0)
        assert job.dXXT is None or job.cfg.compensation == alpha


def _hadamard(n):
    """The matrix a row is multiplied with. Sylvester's from its definition, entry (i, j) is the parity of the common bits
    of i and j; other sizes take the library's, checked to be orthogonal."""
    if n & (n - 1):
        S = matmul_hadU(torch.eye(n, dtype=torch.float64))
        assert _off(S @ S.t(), torch.eye(n, dtype=torch.float64)) < 1e-12
        return S
    common = torch.arange(n)[:, None] & torch.arange(n)
    parity = sum((common >> bit) & 1 for bit in range(n.bit_length())) % 2
    return (1 - 2 * parity).double() / n**0.5


@torch.no_grad()
def _readers(model, batches):
    """What the innermost linear of every projection but the writers and routed experts reads, in float64."""
    model, seen, handles = copy.deepcopy(model).double(), {}, []
    for module in model.modules():
        if hasattr(module, "ngram_embedding"):
            module.ngram_embedding = torch.nn.Embedding.from_pretrained(module.ngram_embedding.weight.detach().double())
    for index, block in enumerate(model.model.layers):
        for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
                     "mlp.gate_proj", "mlp.up_proj", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"):
            try:
                linear = act.unwrap_weight_module(block.get_submodule(name))
            except AttributeError:
                continue
            handles.append(linear.register_forward_pre_hook(
                lambda _m, args, slot=(index, name): seen.setdefault(slot, []).append(args[0].reshape(-1, args[0].shape[-1]).clone())
            ))
    for batch in batches:
        model(batch)
    for handle in handles:
        handle.remove()
    return {slot: torch.cat(rows) for slot, rows in seen.items()}


@pytest.mark.parametrize("shares", ("complete", "weighted_both", "a4_both"))
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_a_rotation_changes_the_coordinates_of_the_objective_and_nothing_else(models, algorithm, kind, shares):
    """With ``S = H diag(d)`` in front of a linear the pipeline has to solve the same problem for ``Q S``: inputs ``S (x - m)``,
    hence ``S H S^T`` and ``S dXXT S^T``, targets and token weights as without a rotation."""
    original, batches = models(kind)
    options = SHARES[shares]
    quantized, jobs = _run(original, _config(algorithm, rotated=True, **options), batches)
    rotation = quantized._local_rotation
    alpha = options.get("compensation", 0.5)
    beta = options.get("residual_compensation", alpha)
    reference, student = _pieces(original, batches), _pieces(quantized, batches, options.get("a_bits", 16))
    for (index, name), f in reference.items():
        job, q, W = jobs[index, name], student[index, name], original.model.layers[index].get_submodule(name).weight
        S, scales, means = _hadamard(W.shape[1]), rotation.scales[index], rotation.means[index]
        if "down_proj" in name:  # diag(d) is folded into up_proj: the transform reads d u
            read = (q.V @ S.t() + means[name]) / scales[name]
        else:
            read = q.V @ S.t() / scales["attention_output"] + means["attention_output"]
        D, residual, omega = _problem(f, q, W, alpha, beta, "token_weight" in options, read)
        k = 2 / len(D)
        assert _off(job.H_orig, k * (D * omega[:, None]).t() @ D) < 2e-5
        assert _off(job.cross * job.cfg.compensation, k * (residual * omega[:, None]).t() @ D) < 5e-4
        assert _off(job.row_energy * job.cfg.compensation**2, k * (omega[:, None] * residual.square()).sum(0)) < 5e-4
    if "a_bits" in options or "token_weight" in options:
        return
    wanted, got = _readers(original, batches), _readers(quantized, batches)
    assert wanted and set(wanted) == set(got)
    for (index, name), x in wanted.items():
        job, S = jobs[index, name], _hadamard(x.shape[1])
        site = "mlp_input" if name.startswith("mlp") else "attention_input"
        z = (x - rotation.means[index][site]) * rotation.scales[index][site] @ S
        k = 2 / len(z)
        H, dXXT = (k * left.t() @ got[index, name] for left in (got[index, name], z - got[index, name]))
        assert _off(job.H_orig, H) < 2e-5
        assert float((job.dXXT - dXXT).abs().max()) < 2e-5 * float(H.abs().max())  # zero in the first block


@pytest.mark.parametrize("kind", KINDS)
def test_the_complete_loss_is_the_error_of_the_stream(models, kind):
    """With both shares 1 the loss of any ``Q`` is the summed error of every copy of the stream, up to a constant."""
    original, batches = models(kind)
    quantized, jobs = _run(original, _config("gptq", compensation=1.0), batches)
    reference, student = _pieces(original, batches), _pieces(quantized, batches)
    generator = torch.Generator().manual_seed(0)
    for (index, name), f in reference.items():
        q, job, W = student[index, name], jobs[index, name], original.model.layers[index].get_submodule(name).weight.detach().double()
        target = f.s + f.a[..., None] * (f.Z + f.g * (f.V @ W.t()))[:, None]
        constants, direct = [], []
        for _ in range(4):
            Q = W + 0.2 * W.std() * torch.randn(W.shape, generator=generator, dtype=torch.float64)
            state = q.s + q.a[..., None] * (q.Z + q.g * (q.V @ Q.t()))[:, None]
            direct.append(float(2 / len(q.V) * (target - state).square().sum()))
            e = W - Q
            loss = ((e @ job.H_orig) * e).sum() + 2 * (e * job.cross).sum() + job.row_energy.sum()
            constants.append(direct[-1] - float(loss))
        assert max(constants) - min(constants) < 1e-4 * (max(direct) - min(direct))
        assert min(constants) > -1e-4 * max(direct)
        if kind != "qwen4":  # one copy of the stream: a writer reaches all of it
            assert max(constants) < 1e-4 * max(direct)


def test_the_outputs_of_the_block_are_kept_once(models, monkeypatch):
    """A cached reference refers to the bank for the sum behind the block; only the sums inside it are copied."""
    from auto_quant.calibration import residual_targets

    original, batches = models("qwen4")
    copies, entries = [], []
    stored_copy, close = residual_targets.stored_copy, residual_targets.ResidualTargets.close
    monkeypatch.setattr(residual_targets, "stored_copy", lambda *args: copies.append(1) or stored_copy(*args))

    def spy(self):
        entries.append([{key: value.clone() for key, value in entry.items()} for entry in self._teacher])
        close(self)

    monkeypatch.setattr(residual_targets.ResidualTargets, "close", spy)
    _run(original, _config("gptq"), batches)
    kept = [entry for entry in entries if entry]
    assert len(kept) == len(original.model.layers) and all(set(state) == {"r", "y"} for block in kept for state in block)
    assert len(copies) == sum(len(block) for block in kept)
    seen = []
    for block in original.model.layers:
        block.register_forward_hook(lambda _m, _a, out: seen.append((out[0] if isinstance(out, tuple) else out).detach().clone()))
    for batch in batches:
        original(batch)
    outputs = [torch.cat(seen[index :: len(original.model.layers)]) for index in range(len(original.model.layers))]
    for want, block in zip(outputs, kept):
        assert torch.equal(torch.cat([state["y"] for state in block]), want)


# -- what the options are resolved to ------------------------------------------------------------------------------------------


def _equal(one, two):
    one, two = one.state_dict(), two.state_dict()
    return all(torch.equal(one[key], two[key]) for key in one)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_equal_configurations_give_equal_bits(models, monkeypatch, algorithm, kind):
    original, batches = models(kind)

    def weights(**options):
        return _run(original, _config(algorithm, **options), batches)[0]

    default = weights()
    assert _equal(default, weights(residual_compensation=0.5))
    alone = weights(compensation=0.0, residual_compensation=0.25)
    assert _equal(alone, weights(reference_scope="writers_stream", compensation=0.25))
    assert not _equal(default, alone) and not _equal(default, weights(residual_compensation=0.0))
    paired = weights(reference_scope="paired")
    assert not _equal(default, paired)
    monkeypatch.setenv("AQ_ABLATION_ARM", "UR")
    assert _equal(default, weights())
    monkeypatch.setenv("AQ_ABLATION_ARM", "U")
    assert _equal(paired, weights())


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_every_initialiser_has_the_complete_objective(algorithm):
    policy = resolve_requant_policy(_config(algorithm))
    assert policy.residual_targets and policy.compensation == 0.5 and policy.residual_compensation is None
    assert not policy.experimental() and "residual sum" in policy.describe()
    assert policy.summary()["targets"]["residual_writer"].startswith("reference residual sum")
    assert policy.summary()["residual_compensation"] == 0.5
    paired = resolve_requant_policy(_config(algorithm, reference_scope="paired"))
    assert not paired.residual_targets and paired.summary()["residual_compensation"] is None
    assert paired.summary()["targets"]["residual_writer"] == "paired reference output W X"


def test_shares_are_canonical():
    resolve = lambda **options: resolve_requant_policy(_config("gptq", **options))  # noqa: E731
    assert resolve(compensation=0.25, residual_compensation=0.25) == resolve(compensation=0.25)
    assert resolve(compensation=0.0, residual_compensation=0.25) == resolve(compensation=0.25, reference_scope="writers_stream")
    both = resolve(compensation=0.25, residual_compensation=0.75)
    assert both.experimental() == {"compensation": 0.25, "residual_compensation": 0.75}
    assert resolve(residual_compensation=0.0).experimental() == {"residual_compensation": 0.0}
    assert resolve(mismatch="none", residual_compensation=0.0) == resolve(mismatch="none")
    assert resolve(reference_scope="paired", residual_compensation=0.0) == resolve(reference_scope="paired")


@pytest.mark.parametrize("options,message", [
    (dict(residual_compensation=1.5), "finite float"), (dict(residual_compensation="x"), "finite float"),
    (dict(residual_compensation=0.5, mismatch="none"), "would be ignored"),
    (dict(residual_compensation=0.5, reference_scope="paired"), "would be ignored"),
    (dict(residual_compensation=0.25, reference_scope="writers_stream"), "all a writer compensates"),
    (dict(residual_compensation=0.25, arithmetic="historical"), "not implemented"),
    (dict(residual_compensation=0.25, token_weight="norm_residual"), "not implemented"),
    # Without the paired share only the writers read a target, so nothing is left for these weights.
    (dict(compensation=0.0, residual_compensation=0.5, reader_weight="mismatch"), "nothing to weight"),
], ids=lambda value: value if isinstance(value, str) else "-".join(value))
def test_shares_that_would_not_be_honoured_are_refused(options, message):
    with pytest.raises(AutoQuantConfigurationError, match=message):
        resolve_requant_policy(_config("rtn", **options))


# -- run identity ----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_identities_name_the_targets(algorithm, monkeypatch):
    def identity(**options):
        config = _config(algorithm, **options)
        with driver.reference_scope_arm(resolve_requant_policy(config).reference_scope):
            return driver._config_fingerprint(config), driver._effective_config_fingerprint(config), driver._requant_objective_identity(config)

    default, paired = identity(), identity(reference_scope="paired")
    assert "residual_writer:residual_sum" in default[2]["targets"] and "residual_writer:paired_output" in paired[2]["targets"]
    if algorithm != "rtn":  # what these runs were before the option existed
        assert paired[:2] == default[:2] and "experimental" not in paired[2]
        monkeypatch.setenv("AQ_ABLATION_ARM", "UR")
        assert identity()[2] == paired[2]  # an arm is recorded by its name
        monkeypatch.delenv("AQ_ABLATION_ARM")
    else:
        assert paired[2]["experimental"] == {"reference_scope": "paired"}
    assert identity(residual_compensation=0.5) == default
    split, stream = identity(residual_compensation=0.25), identity(compensation=0.0, residual_compensation=0.25)
    assert split[2]["experimental"] == {"residual_compensation": 0.25} and split[0] != default[0]
    same = identity(compensation=0.25, reference_scope="writers_stream")
    assert stream[1:] == same[1:] and stream[0] != same[0]
    assert identity(compensation=0.0)[0] not in (stream[0], default[0])


@pytest.mark.parametrize("algorithm", ("gptq", "gptaq"))
def test_a_changed_default_is_explained(algorithm):
    batches = [torch.zeros(1, 4, dtype=torch.long)]
    model = SimpleNamespace(config=None)
    old, new = (
        driver._checkpoint_run_identity(model, config, batches, 4, 1)
        for config in (_config(algorithm, reference_scope="paired"), _config(algorithm))
    )
    changed = driver.identity_changes(old, new)
    assert changed == ["requant_objective"]
    assert "--requant-reference-scope paired" in driver._identity_hint(old, new, changed, _config(algorithm))
    assert "--requant-reference-scope" not in driver._identity_hint(new, new, [], _config(algorithm))
    rotated = _config(algorithm, reference_scope="paired")
    rotated.rotation = RotationConfig()
    current = driver._checkpoint_run_identity(model, rotated, batches, 4, 1)
    hint = driver._identity_hint(old, current, driver.identity_changes(old, current), rotated)
    assert "--no-rotate" in hint and "--requant-reference-scope" not in hint
    # Parts of the rotation that were not on by default, or did not exist, until 25 December 2026.
    for former, options in (
        (dict(online_compensation=False, cross_head_hadamard=False), "--no-online-compensation --no-cross-head-hadamard"),
        (dict(cross_head_hadamard=False), "--no-cross-head-hadamard"),
        (dict(online_compensation=False, cross_head_hadamard=False, tie_gating=True),
         "--no-online-compensation --tie-gating --no-cross-head-hadamard"),
    ):
        rotated.rotation = RotationConfig(**former)
        before = driver._checkpoint_run_identity(model, rotated, batches, 4, 1)
        rotated.rotation = RotationConfig()
        hint = driver._identity_hint(before, current, driver.identity_changes(before, current), rotated)
        assert f": {options} (" in hint and "--no-rotate" not in hint
