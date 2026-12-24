"""The performance paths of ReQuant compute what the plain ones compute, bit for bit (CPU).

Each optimized path is compared with a direct statement of the same arithmetic,
or a run with the shortcut with the run without it:

* the row solver (row blocks, kept candidate buffers, moving rows packed to the
  front) with a loop over single rows that decodes every candidate every step;
* the symmetric clip search (distinct scales only) with the nested grid;
* statistics forwards that end behind their last recording with complete ones;
* direction-aware compensation: how often its token streams are read, and the
  refreshed block output with a bank that is rewritten after every solve.

Runs on CPU; no download.
"""

from __future__ import annotations

import copy
import itertools

import pytest
import torch

from auto_quant.algorithms.transforms.rotation import RotationConfig
from auto_quant.calibration.driver import run_rtn
from auto_quant.config import QuantConfig, ReQuantHParams
from auto_quant.kernels import dir_comp
from auto_quant.kernels import requant as kernel
from auto_quant.kernels.quant_primitives import WeightQuantizer
from test_clip_scale_search_chunk import _nested_search_groupwise, _nested_search_perchannel
from test_requant_compensation_gamma import _tiny_qwen3_and_batches
from test_requant_dir_comp_and_cross_layer import _make_tiny_model


# --------------------------------------------------------------------- solver
def _rows(seed, *, rows, cols, hessians, store, dtype):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(rows, cols, generator=g) * 0.05
    S = (W.abs().amax(1, keepdim=True) / 3 * (1 + 0.3 * torch.rand(rows, cols, generator=g))).to(dtype)
    Zero = torch.zeros(rows, cols, dtype=dtype)
    Z = torch.clamp(torch.round(W / S.float()), -4, 3).to(dtype)
    Z[0] = 3.0  # clipped above
    X = torch.randn(hessians, 3 * cols, cols, generator=g) @ (
        torch.eye(cols) + 0.2 * torch.randn(cols, cols, generator=g)
    )
    H = (X.transpose(1, 2) @ X * (2 / (3 * cols))).to(dtype)
    Q = (Z - Zero) * S
    if store is not None:
        Q = Q.to(store).to(dtype)
    which = torch.arange(rows) % hessians
    E = W.to(dtype) - Q
    G = torch.stack([E[r] @ H[which[r]] for r in range(rows)])
    C = torch.randn(rows, cols, generator=g).to(dtype) * 0.01
    loss = ((G * E).sum(1) + 2 * (E * C).sum(1)).abs() + 1e-3
    return Q, Z, S, Zero, G + C, loss, H, (which if hessians > 1 else None)


def _plain_greedy(Q, Z, S, Zero, G, loss, H, which, *, K, eps, lam, budget, store, ref=None, tracks=False):
    """One row after the other: score every legal step of every code, take the first best while it pays."""
    updates, steps = [], 0
    candidates = (*range(-K, 0), *range(1, K + 1))
    for r in range(Q.shape[0]):
        h = H[0 if which is None else which[r]]
        curv = h.diagonal() + lam if lam > 0 else h.diagonal()
        reference = loss[r : r + 1] if ref is None else ref[r : r + 1]
        count = 0
        while count < budget:
            gains = []
            for k in candidates:
                code = Z[r] + k
                if store is None:
                    num, den = G[r] * S[r], S[r] * S[r] * curv
                    gain = (k * den - 2.0 * num) * k
                else:
                    shift = ((code - Zero[r]) * S[r]).to(store).to(Q.dtype) - Q[r]
                    gain = (shift * curv - 2.0 * G[r]) * shift
                gains.append(gain.masked_fill((code < -4) | (code > 3), float("inf")))
            table = torch.stack(gains, dim=1).flatten()
            first = table.tolist().index(float(table.min()))
            gain, column, k = table[first : first + 1], first // len(candidates), candidates[first % len(candidates)]
            if not bool(gain < -(eps * (reference / Q.shape[1]))):
                break
            Z[r, column] += k
            new = (Z[r, column] - Zero[r, column]) * S[r, column]
            if store is None:
                moved = k * S[r, column]
            else:
                new = new.to(store).to(Q.dtype)
                moved = new - Q[r, column]
            Q[r, column] = new
            G[r] -= h[column] * moved
            if lam > 0:
                G[r, column] -= lam * moved
            loss[r : r + 1].add_(gain).clamp_min_(1e-12)
            if ref is not None and tracks:
                reference.add_(gain).clamp_min_(1e-12)
            count += 1
        updates.append(count)
        steps = max(steps, count)
    return torch.tensor(updates), steps


@pytest.mark.parametrize("store", (None, torch.bfloat16, torch.float16), ids=str)
@pytest.mark.parametrize("dtype", (torch.float32, torch.float64), ids=str)
@pytest.mark.parametrize("hessians", (1, 3))
def test_row_solver_takes_the_moves_of_the_definition(monkeypatch, store, dtype, hessians):
    moved = capped = 0
    for seed, K, lam, (budget_sweeps, limit), margin in itertools.product(
        range(2), (1, 2, 3), (0.0, 0.3), ((4, None), (4, 3)), ("exact", "fixed", "tracked")
    ):
        problem = _rows(seed, rows=11, cols=9, hessians=hessians, store=store, dtype=dtype)
        which = problem[-1]

        def solve(run):
            Q, Z, S, Zero, G, loss, H = (t.clone() for t in problem[:-1])
            ref = None if margin == "exact" else loss * 0.5
            n, steps = run(Q, Z, S, Zero, G, loss, H, ref)
            return Q, Z, n, steps

        budget = budget_sweeps * 9 if limit is None else limit
        want = solve(lambda Q, Z, S, Zero, G, loss, H, ref: _plain_greedy(
            Q, Z, S, Zero, G, loss, H, which, K=K, eps=0.2, lam=lam, budget=budget, store=store,
            ref=ref, tracks=margin == "tracked",
        ))
        moved += int(want[2].sum())
        capped += int((want[2] == budget).sum())
        cfg = kernel.ReQuantConfig(
            num_sweeps=budget_sweeps, num_candidates=K, lambda_anchor=lam, min_gain_eps=0.2, quiet=True,
            strategy="parallel_greedy",
        )
        for elements in (1, 4 * 9, 1 << 24):  # one row, four rows and all rows at a time
            monkeypatch.setattr(kernel, "_GREEDY_BLOCK_ELEMENTS", elements)
            got = solve(lambda Q, Z, S, Zero, G, loss, H, ref: kernel._parallel_greedy_rows(
                Q, Z, S, Zero, G, loss, H, which, -4, 3, cfg, max_steps=limit, store=store,
                ref_row=ref, ref_tracks=margin == "tracked",
            ))
            case = (seed, K, lam, limit, margin, elements)
            assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1]), case
            assert torch.equal(got[2], want[2]) and got[3] == want[3], case
    assert moved > 500 and capped  # rows of very different length, some cut by the budget


# ---------------------------------------------------------------- clip search
def _groups(dtype):
    g = torch.Generator().manual_seed(5)
    w = torch.randn(16, 64, generator=g) * 0.05
    w[0] = w[0].abs() + 0.01            # one-sided
    w[1] = -w[1].abs() - 0.01
    w[2] = 0.0                          # nothing to scale
    w[3] = 0.25                         # constant
    w[4] *= 1e-6                        # below the scale floor
    w[5, ::7] *= 40                     # outliers
    w[6] = torch.where(w[6] > 0, 1.0, -1.0)  # |min| == max: ties between grid pairs
    w[7] = (w[7] * 20).round() / 20     # few distinct values: ties between scales
    w[8] *= 1e4
    return w.to(dtype)


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16, torch.float32), ids=str)
@pytest.mark.parametrize("group", (-1, 8, 32))
@pytest.mark.parametrize("bits,grid,shrink", ((3, 50, 0.5), (4, 20, 1.0), (2, 10, 0.05)))
def test_distinct_scales_find_the_optimum_of_the_nested_grid(dtype, group, bits, grid, shrink):
    w = _groups(dtype)

    def configured(search):
        q = WeightQuantizer()
        q.configure(bits, perchannel=True, sym=True, clip_scale_search=search, weight_groupsize=group,
                    grid=grid, maxshrink=shrink)
        return q

    got = configured(True)
    got.find_params(w.clone())
    want = configured(False)
    want.find_params(w.clone())  # the unclipped range, where the nested search starts
    if group > 0:
        x = w.reshape(w.shape[0], -1, group)
        low, high = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
        want.scale, want.zero = (t.reshape(x.shape[0], -1, 1).expand_as(x).clone() for t in (want.scale, want.zero))
        _nested_search_groupwise(want, x, low, high)
        assert torch.equal(got.scale.reshape(x.shape[0], -1, 1).expand_as(x), want.scale)
    else:
        zeros = torch.zeros(w.shape[0])  # float32 ranges, as find_params takes them
        want.scale, want.zero = want.scale.flatten().clone(), want.zero.flatten().clone()
        _nested_search_perchannel(want, w, torch.minimum(w.min(1)[0], zeros), torch.maximum(w.max(1)[0], zeros))
        assert torch.equal(got.scale.flatten(), want.scale)
    assert torch.count_nonzero(got.zero) == 0


# ------------------------------------------------- cross-layer validation
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32), ids=str)
@pytest.mark.parametrize("tokens", (1, 2, 511, 512, 513, 1025, 4096))
def test_cross_layer_metrics_do_not_depend_on_the_chunks(tokens, dtype):
    """``directional_gains`` against the metrics of one pass over the whole set."""
    from auto_quant.kernels.cross_layer_val import compute_cross_layer_gain, directional_gains
    from auto_quant.kernels.dir_comp import rms_normalize_dir

    g = torch.Generator().manual_seed(tokens)
    teacher = torch.randn(1, tokens, 96, generator=g) * 40
    teacher[0, 0, 3] = 9000.0  # a massive activation
    outputs = {
        name: (teacher + noise * torch.randn(teacher.shape, generator=g)).to(dtype)
        for name, noise in (("near", 0.5), ("h_only", 1.0), ("far", 3.0))
    }
    teacher = teacher.to(dtype)
    nu = {name: rms_normalize_dir(y.reshape(-1, 96), 1e-6) for name, y in {"teacher": teacher, **outputs}.items()}
    expected = {name: compute_cross_layer_gain(nu["teacher"], nu["h_only"], nu[name]) for name in outputs}
    got = directional_gains(teacher, outputs, "h_only", 1e-6)
    assert got == expected and list(got) == list(outputs)
    assert got["h_only"]["gain_formula"] == 0.0 and got["near"]["gain_formula"] > 0 > got["far"]["gain_formula"]


# ------------------------------------------------------ statistics forwards
def _quantized(model, batches, **options):
    model = copy.deepcopy(model)
    requant = ReQuantHParams(**{
        "num_sweeps": 2, "num_candidates": 2, "strategy": "parallel_greedy", "threshold": "exact",
        "min_gain_eps": 0.2, **options,
    })
    config = QuantConfig(algorithm="rtn", bits=3, group_size=16, sym=True, use_requant=True, requant=requant,
                         rotation=RotationConfig(enabled=False))
    held_out = {} if requant.cross_layer_val == "none" else {"cross_layer_val_batches": batches[:1]}
    run_rtn(model, config, batches, device="cpu", seqlen=16, **held_out)
    return {name: value.clone() for name, value in model.state_dict().items()}


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[name], b[name]) for name in a)


OBJECTIVES = {
    "h_only": {"mismatch": "none"},
    "paired": {},
    "mismatch": {"token_weight": "mismatch", "compensation": 0.25},
    "symmetric": {"token_weight": "rms_sym"},
    "readers": {"token_weight": "mismatch", "reader_weight": "mismatch"},
    "writers": {"token_weight": "mismatch", "reference_scope": "writers"},
    "existing": {"cross_layer_val": "existing"},
}


@pytest.mark.parametrize("name", sorted(OBJECTIVES))
def test_statistics_forwards_end_early_with_the_same_result(monkeypatch, name):
    """Fewer MLP outputs are computed, the weights are the same bits."""
    model, batches = _tiny_qwen3_and_batches()
    model = model.to(torch.bfloat16)
    produced = {"down_proj": 0}
    linear = torch.nn.Linear.forward

    def counting(module, x):
        produced["down_proj"] += module.weight.shape == down_shape
        return linear(module, x)

    down_shape = model.model.layers[0].mlp.down_proj.weight.shape
    monkeypatch.setattr(torch.nn.Linear, "forward", counting)
    early = _quantized(model, batches, **OBJECTIVES[name])
    fewer, produced["down_proj"] = produced["down_proj"], 0

    expect = kernel.StopAfterRecording.expect
    monkeypatch.setattr(
        kernel.StopAfterRecording, "expect", lambda self, events, *, eligible=True: expect(self, events, eligible=False)
    )
    complete = _quantized(model, batches, **OBJECTIVES[name])
    assert _same(early, complete)
    assert 0 < fewer < produced["down_proj"]


def test_a_forward_stops_only_when_every_recording_happened_exactly_once():
    def forwards(sequence, expected=("a", "b"), eligible=True):
        stop = kernel.StopAfterRecording()
        stop.expect(expected, eligible=eligible)
        lengths = []
        for events in sequence:
            done = []
            with stop.forward():
                for event in events:
                    stop.seen(event)
                    done.append(event)
            lengths.append(len(done))
        return lengths, stop.stopped

    # The event that ends a forward is recorded before it stops there.
    assert forwards(["abc", "abc", "bac"]) == ([3, 1, 1], 2)
    assert forwards(["abc", "abc"], eligible=False) == ([3, 3], 0)
    assert forwards(["ab", "acab"]) == ([2, 3], 1)
    assert forwards(["aab", "aab"]) == ([3, 3], 0)  # recorded twice: which one is last is not known
    assert forwards(["ac", "abc"]) == ([2, 3], 0)   # never recorded: a conditional path
    assert forwards(["abc", "abc"], expected=()) == ([3, 3], 0)


def test_errors_of_a_stopped_pass_still_surface():
    stop = kernel.StopAfterRecording()
    stop.expect(["a"])
    with stop.forward():
        stop.seen("a")
    with pytest.raises(ValueError, match="broken"):
        with stop.forward():
            raise ValueError("broken")


# ----------------------------------------------------------- direction-aware
@pytest.mark.parametrize("mode,robust", (("gate", "none"), ("gate", "mismatch"), ("gate_up", "rms")))
def test_direction_aware_passes_read_the_teacher_inputs_twice_per_projection(monkeypatch, mode, robust):
    """Scoring and the first chunk; more chunks add no transfer of the teacher's inputs.

    Of the reference output there is one pass per projection for scoring, one or two per chunk, and one for the final
    loss: the loss before a projection comes out of its scoring pass.
    """
    model = _make_tiny_model(seed=11).to(torch.bfloat16)
    torch.manual_seed(7)
    batches = [torch.randint(0, 64, (2, 16)) for _ in range(3)]
    banks, reads = [], []  # ``banks`` keeps every bank alive: ``reads`` names them by id
    capture, load = dir_comp._capture_block_mlp_streams, dir_comp._to_device

    def keep(*args, **kwargs):
        streams = capture(*args, **kwargs)
        banks.append(dict(streams))
        return streams

    def count(bank, rows, dev, dtype):
        assert bank.dtype == torch.bfloat16
        reads.append((id(bank), rows.stop - rows.start))
        return load(bank, rows, dev, dtype)

    monkeypatch.setattr(dir_comp, "_capture_block_mlp_streams", keep)
    monkeypatch.setattr(dir_comp, "_to_device", count)
    options = {"mismatch": "none", "dir_comp": mode, "dir_comp_robust": robust, "dir_comp_top_features": 8}
    student = {}
    for chunk in (2, 8):
        banks.clear(), reads.clear()
        _quantized(model, batches, dir_comp_chunk_features=chunk, **options)
        assert banks
        passes = [
            tuple(sum(n for owner, n in reads if owner == id(held[key])) / held[key].shape[0] for key in ("x_f", "x_q", "Y_f"))
            for held in banks
        ]
        projections = 2 if mode == "gate_up" else 1
        assert {teacher for teacher, _student, _reference in passes} == {2 * projections}
        per_chunk = 2 if robust == "rms" else 1  # its token scale is measured first
        assert {reference for *_, reference in passes} == {projections * (1 + per_chunk * 8 // chunk) + 1}
        student[chunk] = sum(count for _teacher, count, _reference in passes)
    assert student[2] > student[8]  # every chunk does read the student's


def _reference_passes(bank, moves, inputs, dtype):
    """The outputs every pass reads if the bank is rewritten after each solve; ``moves[k]`` precede pass ``k``."""
    y, passes = bank.float(), []
    for batch in moves:
        for change, down in batch:
            y = (y + change(inputs) @ down.t()).to(dtype).float()
        passes.append(y.clone())
    return passes


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("max_bytes", (0, 700, 1 << 30))
def test_the_refreshed_output_equals_a_bank_rewritten_after_every_solve(dtype, max_bytes):
    """Kept changes, and a bank rewritten once they grow too large, give the same bits; new inputs are read once per solve."""
    g = torch.Generator().manual_seed(2)
    tokens, hidden, batch = 48, 24, 16
    bank = (torch.randn(tokens, hidden, generator=g) * 3).to(torch.bfloat16)
    kept = bank.clone()
    inputs = torch.randn(tokens, hidden, generator=g).to(torch.bfloat16).float()
    moves = [[]]
    for k in range(6):
        gate, up = torch.randn(4, hidden, generator=g), torch.randn(4, hidden, generator=g)
        change = dir_comp._feature_change(k % 2 == 0, gate, up, 0.1 * torch.randn(4, hidden, generator=g))
        moves.append([(change, 0.02 * torch.randn(hidden, 4, generator=g))])
        if k % 3 == 2:
            moves.append([])  # a pass without a new solve
    loads, asked = [], []

    def load(held, rows):
        loads.append(held.dtype)
        return held[rows].float()

    output = dir_comp._BlockOutput(bank, dtype, load, max_bytes=max_bytes)
    for want, batch_moves in zip(_reference_passes(bank, moves, inputs, dtype), moves):
        for change, down in batch_moves:
            output.add(change, down)
        for start in range(0, tokens, batch):
            rows = slice(start, start + batch)

            def mlp_inputs():
                asked.append(start)
                return inputs[rows]

            assert torch.equal(output.read(rows, mlp_inputs), want[rows])
        output.end_pass()
    assert len(loads) == len(moves) * tokens // batch
    assert len(asked) == 6 * tokens // batch
    if max_bytes == 1 << 30:
        assert set(loads) == {torch.bfloat16} and torch.equal(bank, kept)
    else:
        assert loads[-1] == dtype


@pytest.mark.parametrize("stats", (dir_comp.vectorless_gate_stats, dir_comp.vectorless_up_stats))
def test_scoring_needs_no_derivative_limit(stats):
    """``energy_only`` leaves out the weight of tokens that do not contribute; the energies keep their bits."""
    g = torch.Generator().manual_seed(5)
    tokens, hidden, features, eps = 96, 32, 80, 1e-6
    y = torch.randn(tokens, hidden, generator=g) * 2
    e = dir_comp.rms_normalize_dir(y + 0.2 * torch.randn(tokens, hidden, generator=g), eps) - dir_comp.rms_normalize_dir(y, eps)
    y2 = y.double().square().sum(-1) + hidden * eps
    ye = (y.double() * e).sum(-1)
    down = torch.randn(hidden, features, generator=g)
    now, other = torch.randn(tokens, features, generator=g), torch.randn(tokens, features, generator=g)
    step = torch.randn(tokens, features, generator=g)
    step[::3] = 0.0
    step[1::3] *= 1e-7  # inside the limit
    teacher = now.double() + step.double()
    # gate: (teacher gate, gate, up); up: (gate, teacher up, up)
    values = (teacher, now, other) if stats is dir_comp.vectorless_gate_stats else (other, teacher, now)
    full = stats(y, e.float(), y2, ye, *values, down, eps=eps, gamma=0.5)
    short = stats(y, e.float(), y2, ye, *values, down, eps=eps, gamma=0.5, energy_only=True)
    small = step.abs() <= 1e-6
    assert small.any() and (full[2][~small] > 0).any()
    assert torch.equal(full[2], short[2]) and torch.equal(full[1], short[1])
    assert not full[2][small].any() and full[0][small].any()  # weight without energy


def test_host_banks_cross_in_their_own_dtype():
    bank = torch.randn(4, 3).to(torch.bfloat16)
    seen = []

    class Recording(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if func is torch.Tensor.to:
                seen.append(args[1])
            return super().__torch_function__(func, types, args, kwargs or {})

    out = dir_comp._to_device(bank.as_subclass(Recording), slice(1, 3), torch.device("cpu"), torch.float32)
    assert seen == [torch.device("cpu"), torch.float32]  # moved first, widened there
    assert torch.equal(out.as_subclass(torch.Tensor), bank[1:3].float())


def _paired_config(**options):
    from auto_quant.config import QuantConfig, ReQuantHParams

    return QuantConfig(
        algorithm="rtn", bits=3, group_size=16, sym=True, use_requant=True,
        requant=ReQuantHParams(strategy="parallel_greedy", num_sweeps=2, min_gain_eps=0.2, **options),
        rotation=RotationConfig(enabled=False),
    )


def test_the_cached_reference_keeps_only_what_a_stage_reads(monkeypatch):
    """One teacher pass per block; no inputs of a projection that is solved against its residual sum."""
    from auto_quant.calibration import driver
    from test_requant_compensation_gamma import _tiny_qwen3_and_batches

    model, batches = _tiny_qwen3_and_batches()
    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", "cache")
    kept, streamed = [], []
    capture, stream = driver._capture_fp_block_inputs, driver._StreamedReference.__call__

    def spy(layer, linears, sequential, *args, **kwargs):
        cache = capture(layer, linears, sequential, *args, **kwargs)
        kept.append({name: len(entries) for name, entries in cache.fp_cache.items()})
        return cache

    monkeypatch.setattr(driver, "_capture_fp_block_inputs", spy)
    monkeypatch.setattr(driver._StreamedReference, "__call__", lambda *a: streamed.append(1) or stream(*a))
    driver.run_rtn(model, _paired_config(token_weight="mismatch"), batches, device="cpu", seqlen=batches[0].shape[1])
    assert all(set(entry) == {"self_attn.q_proj", "mlp.gate_proj"} for entry in kept), kept
    assert len(kept) == len(model.model.layers) and not streamed


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("options", (
    dict(token_weight="mismatch"), dict(token_weight="rmsnorm"), dict(reader_weight="mismatch"), dict(),
), ids=("mismatch", "rmsnorm", "readers", "unweighted"))
def test_cached_and_streamed_reference_agree_on_a_gpu(options, monkeypatch):
    """Token energies of kept states are measured on the GPU, like those of a streamed batch."""
    from auto_quant.calibration.driver import run_rtn
    from test_requant_compensation_gamma import _tiny_qwen3_and_batches

    runs = {}
    for reference in ("stream", "cache"):
        monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference)
        model, batches = _tiny_qwen3_and_batches()
        model = model.to(torch.bfloat16)
        run_rtn(model, _paired_config(**options), batches, device="cuda:0", seqlen=batches[0].shape[1])
        runs[reference] = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    for name, value in runs["stream"].items():
        assert torch.equal(value, runs["cache"][name]), name


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
@pytest.mark.parametrize("rows", (1, 37, 128, 200))
def test_a_large_weight_is_rotated_in_row_blocks(dtype, rows, monkeypatch):
    """An embedding never lies on the GPU in float64 as a whole; its rotated values do not change."""
    from auto_quant.algorithms.transforms.rotation import transform
    from auto_quant.algorithms.transforms.rotation.hadamard import random_hadamard_matrix

    torch.manual_seed(3)
    rotation = random_hadamard_matrix(64, torch.device("cpu")).to(torch.float64)
    weight = torch.randn(200, 64, dtype=torch.float32).to(dtype)
    want = (weight.double() @ rotation).to(dtype)
    monkeypatch.setattr(transform, "_ROTATE_ROWS", rows)
    embedding = torch.nn.Embedding(200, 64, dtype=dtype)
    embedding.weight.data = weight.clone()
    transform._rotate_in_place_input(embedding, rotation)
    assert embedding.weight.dtype == dtype and torch.equal(embedding.weight.data, want)
    parameter = torch.nn.Parameter(weight.clone())
    transform._rotate_param_input(parameter, rotation)
    assert torch.equal(parameter.data, want)


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
@pytest.mark.parametrize("size", (16, 64, 1024))
def test_the_fast_hadamard_product_rotates_like_the_dense_one(dtype, size):
    """Two products with sqrt(n) x sqrt(n) factors give the same rotated weights and biases."""
    from auto_quant.algorithms.transforms.rotation import transform
    from auto_quant.algorithms.transforms.rotation.hadamard import random_hadamard_matrix

    torch.manual_seed(5)
    rotation = random_hadamard_matrix(size, torch.device("cpu")).to(torch.float64)
    signs = transform._compact(rotation)
    assert signs.ndim == 1
    spread = lambda *shape: (torch.randn(shape) * 10 ** torch.empty(shape).uniform_(-6, 0)).to(dtype)  # noqa: E731
    reader, writer = torch.nn.Linear(size, 96, dtype=dtype), torch.nn.Linear(96, size, dtype=dtype)
    into, out_of, bias = spread(96, size), spread(size, 96), spread(size)
    reader.weight.data, writer.weight.data, writer.bias.data = into.clone(), out_of.clone(), bias.clone()
    transform._rotate_in_place_input(reader, signs)
    transform._rotate_in_place_output(writer, signs)
    assert torch.equal(reader.weight.data, (into.double() @ rotation).to(dtype))
    assert torch.equal(writer.weight.data, (rotation.T @ out_of.double()).to(dtype))
    assert torch.equal(writer.bias.data, (rotation.T @ bias.double()).to(dtype))
    assert reader.weight.data.is_contiguous() and writer.weight.data.is_contiguous()


def test_only_an_exact_hadamard_matrix_loses_its_product():
    """A learned rotation, a size with an irrational scale and a changed entry keep the dense product."""
    from auto_quant.algorithms.transforms.rotation import transform
    from auto_quant.algorithms.transforms.rotation.hadamard import random_hadamard_matrix

    torch.manual_seed(5)
    cpu = torch.device("cpu")
    learned = torch.linalg.qr(torch.randn(64, 64, dtype=torch.float64)).Q
    changed = random_hadamard_matrix(64, cpu).to(torch.float64)
    changed[3, 5] *= -1
    for matrix in (learned, changed, random_hadamard_matrix(128, cpu).to(torch.float64)):
        assert transform._compact(matrix) is matrix
