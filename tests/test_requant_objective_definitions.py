"""Every Phase-2 objective of RTN + ReQuant against its written definition.

The reference shares no code with the pipeline. It replays both streams in float64 on copies of a small Qwen3 model
(the student with the weights the solver was called with), builds mismatch and token weights from the text of
``auto_quant.config`` and evaluates the loss token by token. The pipeline runs in float32, so the comparison stops at
float32 rounding. For every solved projection it checks

* ``H``, the cross statistic and the compensation energy (weights once, squared mismatch, no gamma in them),
* that gamma enters once in the linear and squared in the constant term: the quadratic form with gamma applied by the
  reference equals the token-wise loss ``(2/n) sum_t omega_t [(W - Q) x_t + gamma m_t]^2``,
* that no row's loss grew, that the codes stayed on the fixed grid, and
* the stopping rule: no single step of the final codes gains more than ``eps * L / d``.
"""
from __future__ import annotations

import copy
import sys

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

import auto_quant.kernels.dir_comp as dir_comp
import auto_quant.kernels.requant as kernel
from auto_quant.algorithms.transforms.rotation import RotationConfig
from auto_quant.calibration.driver import run_rtn
from auto_quant.config import QuantConfig, ReQuantHParams

#: The state a branch input reads / the states a residual writer adds to and is matched against.
READERS = {
    "self_attn.q_proj": "h", "self_attn.k_proj": "h", "self_attn.v_proj": "h", "mlp.gate_proj": "r", "mlp.up_proj": "r",
}
WRITERS = {"self_attn.o_proj": ("h", "r"), "mlp.down_proj": ("r", "y")}
F64 = torch.float64
ROUNDING = 5e-6


def _model():
    torch.manual_seed(3)
    config = Qwen3Config(
        vocab_size=64, hidden_size=48, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, head_dim=12, max_position_embeddings=64,
    )
    model = Qwen3ForCausalLM(config).float().eval()
    with torch.no_grad():  # some tokens carry a much larger state than the median one
        model.model.embed_tokens.weight[:4] *= 12
    return model


def _forward(model, layer, x):
    """States ``h`` / ``r`` / ``y`` and every projection's input (``[tokens, d]``), and the block's output."""
    seen, hooks = {}, []
    for name in (*READERS, *WRITERS):
        hooks.append(layer.get_submodule(name).register_forward_pre_hook(
            lambda _m, args, name=name: seen.__setitem__(name, args[0].clone())
        ))
    hooks.append(layer.self_attn.register_forward_hook(lambda _m, _a, out: seen.__setitem__("attention", out[0].clone())))
    position = torch.arange(x.shape[1])[None]
    out = layer(x, attention_mask=None, position_ids=position, position_embeddings=model.model.rotary_emb(x, position))
    for hook in hooks:
        hook.remove()
    seen["h"], seen["y"] = x, out[0] if isinstance(out, tuple) else out
    seen["r"] = x + seen.pop("attention")
    return {key: value.reshape(-1, value.shape[-1]) for key, value in seen.items()}, seen["y"]


def _median(values):
    return values.sort().values[(values.numel() - 1) // 2]


def _energy(states):
    return states.square().mean(-1)


def _direction(states, eps):
    return states / (states.square().sum(-1, keepdim=True) + states.shape[-1] * eps).sqrt()


def _writer_problem(mode, reference, m, start, eps):
    """``(omega, mismatch)`` of a residual writer for ``requant.token_weight=mode`` (``m``: reference sum - student sum)."""
    ones, energy = torch.ones(len(m), dtype=F64), _energy(reference)
    b, student = _median(energy), _energy(reference - m)
    if mode.startswith("norm_residual"):
        size = reference.shape[-1]
        r_f, r_w = ((s.square().sum(-1) + size * eps).sqrt() for s in (reference, reference - m))
        nu = _direction(reference - m, eps)
        error = _direction(reference, eps) - nu
        largest = torch.maximum(r_w, r_f) if mode.endswith("_sym") else r_w
        # One common factor is free: the median token's squared norm keeps the weights near 1.
        return (b * size + size * eps) / largest.square(), r_w[:, None] * (error - (error * nu).sum(-1, keepdim=True) * nu)
    if mode.endswith("radial"):
        unit = reference / reference.norm(dim=-1, keepdim=True)
        m = m - (m * unit).sum(-1, keepdim=True) * unit
    omega = {
        "none": ones, "radial": ones,
        "rmsnorm": b / (b + energy), "rmsnorm_radial": b / (b + energy), "rms": b / energy,
        "rmsnorm_sym": b / (b + torch.maximum(energy, student)), "rms_sym": b / torch.maximum(energy, student),
        "mismatch": b / (b + _energy(m)),
    }[mode]
    return omega, m


def _off(got, want):
    difference, scale = (got.double() - want.double()).abs().max(), want.abs().max()
    return float(difference / scale) if scale > 0 else float(difference)


class _Reference:
    def __init__(self, model, batches, requant):
        self.model, self.requant = model, requant
        self.teacher, self.student = copy.deepcopy(model).double(), copy.deepcopy(model).double()
        self.x_f = self.x_q = torch.cat([self.teacher.model.embed_tokens(batch) for batch in batches])
        self.block, self.checked = 0, set()

    def streams(self, index):
        """Both streams' states in block ``index`` with the student's current weights."""
        def student(at):
            self.student.model.layers[at].load_state_dict(self.model.model.layers[at].state_dict())
            return _forward(self.student, self.student.model.layers[at], self.x_q)

        while self.block < index:
            self.x_q = student(self.block)[1]
            self.x_f = _forward(self.teacher, self.teacher.model.layers[self.block], self.x_f)[1]
            self.block += 1
        return _forward(self.teacher, self.teacher.model.layers[index], self.x_f)[0], student(index)[0]

    def problem(self, name, W, f, q, eps):
        """``(kind, omega, m)``: the loss is ``(2/n) sum_t omega_t [(W - Q) x_t + gamma m_t]^2``."""
        options, x = self.requant, q[name]
        scope, ones = str(options.reference_scope), torch.ones(len(x), dtype=F64)
        if str(options.mismatch) == "none" or (name in READERS and scope in ("writers", "writers_stream")):
            return "shared", ones, None
        if name in READERS:
            ours, theirs = q[READERS[name]], f[READERS[name]]
            b = _median(_energy(theirs))
            omega = {
                "none": ones,
                "mismatch": b / (b + _energy(theirs - ours)),
                "energy_ratio": torch.minimum(_energy(ours), _energy(theirs)) / torch.maximum(_energy(ours), _energy(theirs)),
            }[str(options.reader_weight)]
            return "reader", omega, (f[name] - x) @ W.t()
        start, end = WRITERS[name]
        stream_only = scope in ("writers_stream", "stream_and_readers")
        m = f[start] - q[start] if stream_only else f[end] - q[start] - x @ W.t()
        return "writer", *_writer_problem(str(options.token_weight), f[end], m, q[start], eps)

    def solve(self, jobs, solver, quantizers, **keywords):
        index = next(
            i for i, layer in enumerate(self.model.model.layers) if any(m is jobs[0].mod for m in layer.modules())
        )
        f, q = self.streams(index)
        layer, original = self.model.model.layers[index], self.teacher.model.layers[index]
        before = {
            job.name: (job.mod.weight.double(), job.cfg, job.min_int, job.max_int, *(
                None if s is None else s.double() for s in (job.H_orig, job.dXXT, job.cross, job.row_energy)
            )) for job in jobs
        }
        results = solver(jobs, **keywords)
        for name, (start, cfg, low, high, H, dXXT, cross, energy) in before.items():
            W, final = original.get_submodule(name).weight, layer.get_submodule(name).weight.double()
            x, n = q[name], len(q[name])
            kind, omega, m = self.problem(name, W, f, q, layer.post_attention_layernorm.variance_epsilon)
            gamma = 0.0 if m is None else self.requant.compensation
            m = torch.zeros(n, len(W), dtype=F64) if m is None else m
            H_ref, C_ref = 2 / n * (x * omega[:, None]).t() @ x, 2 / n * (m * omega[:, None]).t() @ x
            assert _off(H, H_ref) < ROUNDING, name
            if gamma == 0.0:  # nothing is compensated: the H-only problem itself
                assert dXXT is None and cross is None and energy is None, name
            else:
                assert (dXXT is None) != (cross is None) and cfg.compensation == gamma, name
                assert _off(cross if dXXT is None else W @ dXXT, C_ref) < ROUNDING, name
                assert _off(energy, 2 / n * (omega[:, None] * m.square()).sum(0)) < ROUNDING, name

            def loss(Q):
                return 2 / n * (omega[:, None] * (x @ (W - Q).t() + gamma * m).square()).sum(0)

            initial, reached = loss(start), loss(final)
            E = W - final
            quadratic = ((E @ H) * E).sum(1)
            if gamma:
                quadratic += 2 * gamma * (E * (cross if dXXT is None else W @ dXXT)).sum(1) + gamma**2 * energy
            assert _off(quadratic / reached, torch.ones(len(W), dtype=F64)) < ROUNDING, name
            assert bool((reached <= initial * (1 + 1e-9)).all()), name

            scale, zero = (t.double() for t in quantizers[f"model.layers.{index}.{name}"].expanded_params(final.shape[1]))
            codes = torch.round(final / scale) + zero
            assert float((((codes - zero) * scale - final) / scale).abs().max()) < 1e-6, name
            gradient, best = E @ H_ref + gamma * C_ref, torch.zeros(len(W), dtype=F64)
            for k in (-2, -1, 1, 2):
                step, legal = k * scale, (codes + k >= low) & (codes + k <= high)
                gain = step * (2 * gradient - step * H_ref.diagonal())
                best = torch.maximum(best, torch.where(legal, gain, 0).amax(1))
            assert bool((best <= cfg.min_gain_eps * reached / final.shape[1] * (1 + 1e-3)).all()), name
            self.checked.add(kind)
        return results

    def direction(self, layer, rows, H, h, K):
        """One chunk of direction-aware rows: ``omega_t (e x_t - alpha_t gap_t)^2``, alpha the clipped damped projection."""
        f, q = self.streams(next(i for i, candidate in enumerate(self.model.model.layers) if candidate is layer))
        original = self.teacher.model.layers[self.block].mlp
        eps = float(layer.post_attention_layernorm.variance_epsilon)
        x, n = q["mlp.gate_proj"], len(q["mlp.gate_proj"])
        gate, up, down = (layer.mlp.get_submodule(p).weight.double() for p in ("gate_proj", "up_proj", "down_proj"))
        nu_q = _direction(q["y"], eps)
        error = _direction(f["y"], eps) - nu_q
        rho = torch.ones(n, dtype=F64)
        if str(self.requant.dir_comp_robust) == "mismatch":
            b = _median(_energy(f["y"]))
            rho = b / (b + _energy(f["y"] - q["y"]))
        for c, row in enumerate(rows.double()):
            kind, j = next(
                (kind, int(hit)) for kind, weight in (("gate", gate), ("up", up))
                for hit in (weight == row).all(1).nonzero()
            )
            g, u = x @ gate[j], x @ up[j]
            W = (original.gate_proj if kind == "gate" else original.up_proj).weight[j]
            gap = f["mlp.gate_proj"] @ W - (g if kind == "gate" else u)
            moved = u * (F.silu(g + gap) - F.silu(g)) if kind == "gate" else F.silu(g) * gap
            p = _direction(q["y"] + moved[:, None] * down[:, j], eps) - nu_q
            size = p.square().sum(-1)
            alpha = (self.requant.compensation * (error * p).sum(-1) / size.clamp_min(1e-300)).clamp(0, 1)
            omega, target = rho * size / gap.square().clamp_min(1e-300), alpha * gap
            assert _off(H[c], 2 / n * (x * omega[:, None]).t() @ x) < ROUNDING
            assert _off(h[c], 2 / n * (omega * target) @ x) < ROUNDING
            assert float(K[c]) == pytest.approx(float((omega * target.square()).mean()), rel=ROUNDING)
            self.checked.add(kind)


PAIRED = {"mismatch": "paired", "compensation": 0.25}
DIRECTION = {"mismatch": "none", "dir_comp_top_features": 8, "dir_comp_chunk_features": 4, "compensation": 0.25}
OBJECTIVES = {
    "h-only": {"mismatch": "none"},
    **{f"paired-gamma-{gamma}": {**PAIRED, "compensation": gamma} for gamma in (0.0, 0.125, 0.5, 1.0)},
    **{f"scope-{scope}": {**PAIRED, "reference_scope": scope} for scope in ("writers", "writers_stream", "stream_and_readers")},
    **{f"weights-{mode}": {**PAIRED, "token_weight": mode} for mode in (
        "mismatch", "rmsnorm", "rms", "rmsnorm_sym", "rms_sym", "radial", "rmsnorm_radial", "norm_residual",
        "norm_residual_sym",
    )},
    **{f"readers-{mode}": {**PAIRED, "token_weight": "mismatch", "reader_weight": mode} for mode in ("mismatch", "energy_ratio")},
    "direction-gate": {**DIRECTION, "dir_comp": "gate"},
    "direction-gate-mismatch": {**DIRECTION, "dir_comp": "gate", "dir_comp_robust": "mismatch"},
    "direction-gate-up-mismatch": {**DIRECTION, "dir_comp": "gate_up", "dir_comp_robust": "mismatch"},
}


@pytest.mark.parametrize("name", OBJECTIVES)
def test_objective_matches_its_definition(name, monkeypatch):
    options = dict(num_sweeps=40, num_candidates=2, strategy="parallel_greedy", threshold="exact", min_gain_eps=0.2)
    requant = ReQuantHParams(**{**options, **OBJECTIVES[name]})
    model = _model()
    torch.manual_seed(9)
    batches = [torch.randint(0, 64, (4, 32)) for _ in range(12)]
    with torch.no_grad():
        reference = _Reference(model, batches, requant)
        solver, refine, solve_rows = (
            kernel._execute_requant_jobs, dir_comp.refine_block_direction_aware, dir_comp.solve_dircomp_rows_parallel_greedy
        )
        block = {}

        def jobs(jobs, **keywords):
            return reference.solve(jobs, solver, sys._getframe(1).f_locals["quantizers"], **keywords)

        def direction(layer, *args, **keywords):
            block["layer"] = layer
            return refine(layer, *args, **keywords)

        def rows(Q, W_int, scale, zero, H, h, K, *args, **keywords):
            reference.direction(block["layer"], Q, H, h, K)
            return solve_rows(Q, W_int, scale, zero, H, h, K, *args, **keywords)

        monkeypatch.setattr(kernel, "_execute_requant_jobs", jobs)
        monkeypatch.setattr(dir_comp, "refine_block_direction_aware", direction)
        monkeypatch.setattr(dir_comp, "solve_dircomp_rows_parallel_greedy", rows)
        config = QuantConfig(algorithm="rtn", bits=3, group_size=16, sym=True, use_requant=True, requant=requant,
                             rotation=RotationConfig(enabled=False))
        run_rtn(model, config, batches, device="cpu", seqlen=32)
    scoped = requant.reference_scope in ("writers", "writers_stream")
    assert reference.checked == (
        {"shared", "gate"} | ({"up"} if "up" in name else set()) if name.startswith("direction") else {"shared"} if name == "h-only"
        else {"shared", "writer"} if scoped else {"reader", "writer"}
    )
