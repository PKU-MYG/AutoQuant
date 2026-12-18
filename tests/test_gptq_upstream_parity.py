"""``quant.gptq_implementation: upstream`` against the original GPTQ implementation.

The reference is IST-DASLab/gptq at 2d65066eeb06a5c9ff5184d8cebdf33662c67faf.
Tests marked ``reference`` run its ``gptq.py`` / ``quant.py`` from a local
checkout named by ``AUTOQUANT_GPTQ_UPSTREAM_DIR`` and are skipped without one
(see :mod:`auto_quant.utils.gptq_reference`). The other tests need nothing:
closed forms of the grid, stored results of the reference
(``tests/fixtures/gptq_upstream_2d65066.pt``, written by
``scripts/gptq_upstream_parity.py --write-fixture``) and the properties that
make the mode a parity mode (no fallback, no damping retry).

Three levels, as in the reference comparison plan:

1. the update rule alone: one float32 weight, one Hessian, one grid and the
   same flags for the reference, the port and AutoQuant's native solver;
2. each implementation with its own quantizer;
3. the complete paths, from raw inputs to the stored weight.

Everything is float32 on CPU, where the comparison is bit for bit.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from auto_quant.kernels.gptq import GPTQ
from auto_quant.kernels.gptq_upstream import (
    GPTQUpstream,
    UpstreamSolveError,
    make_upstream_quantizer,
    upstream_add_batch_,
    upstream_fasterquant,
    upstream_quantize,
    upstream_rtn,
)
from auto_quant.kernels.hessian import accumulate_hessian_
from auto_quant.kernels.quant_primitives import WeightQuantizer
from auto_quant.kernels.requant import _recover_w_int
from auto_quant.utils.gptq_reference import (
    ReferenceUnavailable,
    compare_solutions,
    load_reference,
    reference_solve,
)

FIXTURE = Path(__file__).parent / "fixtures" / "gptq_upstream_2d65066.pt"


@pytest.fixture(scope="module")
def reference():
    try:
        return load_reference()
    except ReferenceUnavailable as exc:
        pytest.skip(f"reference GPTQ checkout not available: {exc}")


def make_problem(rows=6, columns=40, sequences=5, tokens=24, seed=0, dead=()):
    """A weight with every kind of row and inputs with uneven column energy.

    Rows 1..4 are all-positive, all-negative, all-zero and constant; the
    column energies differ by up to 25x, so the activation order is a real
    permutation; ``dead`` columns never receive a nonzero input.
    """
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(rows, columns, generator=generator)
    weight[1] = weight[1].abs() + 0.01
    weight[2] = -weight[2].abs() - 0.01
    weight[3] = 0
    weight[4] = 0.37
    gain = 1 + (torch.arange(columns) * 7 % 5).float()
    inputs = [
        torch.randn(1, tokens, columns, generator=generator) * gain for _ in range(sequences)
    ]
    for batch in inputs:
        batch[..., list(dead)] = 0
    return weight, inputs


def port_solve(weight, *, hessian=None, inputs=None, bits, sym, mse=False, grid=None, **flags):
    """The port on one weight, returned in the layout of ``reference_solve``."""
    rows, columns = weight.shape
    if hessian is None:
        hessian = torch.zeros(columns, columns)
        count = 0
        for batch in inputs:
            count = upstream_add_batch_(hessian, count, batch)
    quantizer = make_upstream_quantizer(bits, sym=sym, mse=mse)
    if grid is not None:
        quantizer.scale, quantizer.zero = grid[0].clone(), grid[1].clone()
    solve = upstream_fasterquant(weight, hessian.clone(), quantizer, **flags)
    return {
        "weight": solve.weight.to(weight.dtype),
        "scale": solve.scale,
        "zero": solve.zero,
        "codes": solve.codes,
        "perm": solve.perm,
        "hessian": hessian,
    }


# -- the grid -----------------------------------------------------------------


def test_symmetric_w3_grid_closed_forms():
    """Unsigned codes 0..7 with zero point 4; the range always contains zero."""
    weight = torch.tensor(
        [
            [-0.5, 0.25, 1.4, -1.0],  # mixed signs: [-absmax, absmax]
            [0.2, 0.7, 1.4, 0.35],  # all positive: [0, max], zero point still 4
            [-0.2, -0.7, -1.4, -0.35],  # all negative: [-absmax, absmax]
            [0.0, 0.0, 0.0, 0.0],  # zero width: [-1, 1]
        ]
    )
    quantizer = make_upstream_quantizer(3, sym=True)
    quantizer.find_params(weight)
    assert int(quantizer.maxq) == 7
    assert torch.equal(quantizer.zero.flatten(), torch.full((4,), 4.0))
    # float32 arithmetic, as the quantizer computes it: (xmax - xmin) / maxq.
    high, low = torch.tensor([1.4, 1.4, 1.4, 1.0]), torch.tensor([-1.4, 0.0, -1.4, -1.0])
    assert torch.equal(quantizer.scale.flatten(), (high - low) / 7)
    # The signed QuaRot-style grid has a different step for the same range.
    native = WeightQuantizer()
    native.configure(3, perchannel=True, sym=True)
    native.find_params(weight)
    assert torch.allclose(native.scale.flatten()[0] / quantizer.scale.flatten()[0], torch.tensor(7 / 6))
    q, codes, _scale = quantizer.fake_quantize(weight)
    assert codes.min() >= 0 and codes.max() <= 7
    # Representable values: scale * (code - 4), i.e. [-8/7, 6/7] * absmax for mixed signs.
    assert math.isclose(float(q[0].max()), 6 / 7 * 1.4, rel_tol=1e-6)
    # An all-positive row can only use codes 4..7.
    assert codes[1].min() >= 4
    assert torch.equal(q[3], torch.zeros(4))


def test_asymmetric_grid_includes_zero_and_rounds_the_zero_point():
    weight = torch.tensor([[0.2, 0.7, 1.4, 0.35], [-0.3, 0.1, 0.9, -0.05]])
    quantizer = make_upstream_quantizer(4, sym=False)
    quantizer.find_params(weight)
    high, low = torch.tensor([1.4, 0.9]), torch.tensor([0.0, -0.3])  # zero is always inside
    assert torch.equal(quantizer.scale.flatten(), (high - low) / 15)
    assert torch.equal(quantizer.zero.flatten(), torch.tensor([0.0, 4.0]))  # round(0.3 / 0.08) = 4


def test_group_ranges_are_one_fit_per_row_and_column_group():
    weight, _ = make_problem(columns=40)
    grouped = make_upstream_quantizer(3, sym=True, weight_groupsize=16)
    grouped.find_params(weight)
    assert grouped.scale.shape == (6, 3)  # two full groups and a short one
    for k in range(3):
        single = make_upstream_quantizer(3, sym=True)
        single.find_params(weight[:, 16 * k : 16 * (k + 1)])
        assert torch.equal(grouped.scale[:, k : k + 1], single.scale)
        assert torch.equal(grouped.zero[:, k : k + 1], single.zero)


@pytest.mark.parametrize("mse", [False, True], ids=["minmax", "mse"])
@pytest.mark.parametrize("sym", [True, False], ids=["sym", "asym"])
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_quantizer_matches_reference(reference, bits, sym, mse):
    weight, _ = make_problem(rows=8, columns=48, seed=bits)
    theirs = reference.Quantizer()
    theirs.configure(bits, perchannel=True, sym=sym, mse=mse)
    theirs.find_params(weight, weight=True)
    ours = make_upstream_quantizer(bits, sym=sym, mse=mse)
    ours.find_params(weight)
    assert torch.equal(ours.scale, theirs.scale)
    assert torch.equal(ours.zero, theirs.zero)
    assert torch.equal(ours.maxq, theirs.maxq)
    expected = reference.quantize(weight, theirs.scale, theirs.zero, theirs.maxq)
    assert torch.equal(upstream_quantize(weight, ours.scale, ours.zero, ours.maxq), expected)
    assert torch.equal(ours.fake_quantize(weight)[0], expected)
    # RTN of the reference (``--nearest``): fit on the whole weight, then quantize.
    assert torch.equal(upstream_rtn(weight, make_upstream_quantizer(bits, sym=sym, mse=mse))[0], expected)
    # Column groups: the reference fits ``W[:, i:i + groupsize]``.
    grouped = make_upstream_quantizer(bits, sym=sym, mse=mse, weight_groupsize=16)
    grouped.find_params(weight)
    for k in range(3):
        theirs.find_params(weight[:, 16 * k : 16 * (k + 1)], weight=True)
        assert torch.equal(grouped.scale[:, k : k + 1], theirs.scale)
        assert torch.equal(grouped.zero[:, k : k + 1], theirs.zero)


# -- Hessian -------------------------------------------------------------------


def test_hessian_counts_sequences_and_is_proportional_to_the_native_one(reference):
    weight, inputs = make_problem(sequences=6, tokens=32)
    columns = weight.shape[1]
    theirs = reference.GPTQ(nn.Linear(columns, weight.shape[0], bias=False))
    ours = torch.zeros(columns, columns)
    native = torch.zeros(columns, columns)
    count = tokens = 0
    for batch in inputs:
        theirs.add_batch(batch, None)
        count = upstream_add_batch_(ours, count, batch)
        tokens = accumulate_hessian_(native, tokens, batch)
    assert count == theirs.nsamples == 6 and tokens == 6 * 32
    assert torch.equal(ours, theirs.H)
    # AutoQuant normalizes by tokens: the same matrix up to the factor seq_len.
    assert torch.allclose(ours, native * 32, rtol=1e-5, atol=1e-6 * float(ours.abs().max()))
    # Batching sequences changes only the summation order.
    batched = torch.zeros(columns, columns)
    count = 0
    for start in range(0, 6, 4):
        count = upstream_add_batch_(batched, count, torch.cat(inputs[start : start + 4]))
    assert count == 6
    assert torch.allclose(batched, ours, rtol=1e-5, atol=1e-6 * float(ours.abs().max()))


def test_solve_is_invariant_to_the_hessian_scale():
    """A global factor of ``H`` cancels in the update; a power of four is exact."""
    weight, inputs = make_problem()
    hessian = torch.zeros(40, 40)
    count = 0
    for batch in inputs:
        count = upstream_add_batch_(hessian, count, batch)
    flags = dict(bits=3, sym=True, blocksize=16, groupsize=8, actorder=True, static_groups=True)
    base = port_solve(weight, hessian=hessian, **flags)
    exact = port_solve(weight, hessian=hessian * 4096.0, **flags)
    assert torch.equal(base["weight"], exact["weight"])
    # 1 / seq_len for seq_len = 2048 is not a power of four: equal decisions here,
    # but only up to rounding in general.
    scaled = port_solve(weight, hessian=hessian / 2048.0, **flags)
    assert torch.equal(base["codes"], scaled["codes"])


# -- level 1: the update rule with a shared grid --------------------------------


@pytest.mark.parametrize("dead", [(), (7,)], ids=["no-dead", "dead-column"])
@pytest.mark.parametrize("actorder", [False, True], ids=["natural", "act-order"])
@pytest.mark.parametrize("blocksize", [128, 16, 12], ids=["one-block", "b16", "b12"])
def test_update_rule_with_shared_grid(reference, blocksize, actorder, dead):
    weight, inputs = make_problem(dead=dead)
    theirs = reference.Quantizer()
    theirs.configure(3, perchannel=True, sym=True, mse=False)
    theirs.find_params(weight, weight=True)
    grid = (theirs.scale, theirs.zero)
    flags = dict(blocksize=blocksize, percdamp=0.01, groupsize=-1, actorder=actorder)
    expected = reference_solve(reference, weight, inputs=inputs, bits=3, sym=True, grid=grid, **flags)
    hessian = expected["hessian"]

    ours = port_solve(weight, hessian=hessian, bits=3, sym=True, grid=grid, **flags)
    report = compare_solutions("port", weight, expected, ours, hessian)
    assert report["weight_bit_identical"] and report["code_mismatches"] == 0, report

    # AutoQuant's native solver, given the same grid (its asymmetric quantizer
    # evaluates the same formula) and the same Hessian, takes the same steps.
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    layer.weight.data = weight.clone()
    native = GPTQ(layer)
    native.H = hessian.clone()
    native.quantizer = WeightQuantizer()
    native.quantizer.configure(3, perchannel=True, sym=False)
    native.quantizer.scale, native.quantizer.zero = grid[0].clone(), grid[1].clone()
    native.fasterquant(**flags)
    assert torch.equal(layer.weight.data, expected["weight"])


# -- level 2: each native quantizer ---------------------------------------------


def test_native_and_reference_grids_give_different_solutions(reference):
    """The signed AutoQuant grid is a different quantizer, not a relabelling."""
    weight, inputs = make_problem()
    flags = dict(blocksize=16, percdamp=0.01, groupsize=-1, actorder=False)
    expected = reference_solve(reference, weight, inputs=inputs, bits=3, sym=True, **flags)
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    layer.weight.data = weight.clone()
    native = GPTQ(layer)
    native.H = expected["hessian"].clone()
    native.quantizer = WeightQuantizer()
    native.quantizer.configure(3, perchannel=True, sym=True)
    native.fasterquant(**flags)
    mixed = 0  # a mixed-sign row
    assert torch.allclose(native.quantizer.scale[mixed] / expected["scale"][mixed, 0], torch.tensor(7 / 6))
    assert not torch.equal(layer.weight.data[mixed], expected["weight"][mixed])
    # Values the reference grid reaches and the signed one does not: -4 * step
    # of the signed grid is -4/3 absmax, the reference stops at -8/7 absmax.
    absmax = float(weight[mixed].abs().max())
    assert float(expected["weight"][mixed].min()) >= -8 / 7 * absmax - 1e-6
    assert float(expected["weight"][mixed].max()) <= 6 / 7 * absmax + 1e-6


# -- level 3: complete paths -----------------------------------------------------

_COMPLETE = [
    # bits, sym, groupsize, blocksize, actorder, static_groups, dead
    (3, True, -1, 128, False, False, ()),
    (3, False, -1, 128, False, False, ()),  # the reference's defaults (asymmetric)
    (4, False, -1, 16, True, False, (7,)),
    (3, True, 8, 16, False, False, ()),  # dynamic groups
    (3, True, 8, 16, False, True, ()),  # static groups
    (3, True, 8, 16, True, False, ()),  # dynamic groups of solve positions
    (3, True, 8, 16, True, True, ()),  # static groups, act-order
    (3, True, 8, 12, True, False, (7,)),  # groups straddle solver blocks, dead column
    (3, True, 8, 12, True, True, (3, 20)),
    (2, True, 16, 12, True, True, (7,)),  # short last group (40 columns)
    (4, False, 16, 16, True, False, ()),
]


@pytest.mark.parametrize("bits,sym,groupsize,blocksize,actorder,static_groups,dead", _COMPLETE)
def test_complete_path_matches_reference(reference, bits, sym, groupsize, blocksize, actorder, static_groups, dead):
    weight, inputs = make_problem(dead=dead, seed=bits + groupsize)
    flags = dict(
        blocksize=blocksize, percdamp=0.01, groupsize=groupsize, actorder=actorder, static_groups=static_groups
    )
    expected = reference_solve(reference, weight, inputs=inputs, bits=bits, sym=sym, **flags)

    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    layer.weight.data = weight.clone()
    wrapper = GPTQUpstream(layer)
    for batch in inputs:
        wrapper.add_batch(batch, None)
    assert torch.equal(wrapper.H, expected["hessian"])
    wrapper.quantizer = make_upstream_quantizer(bits, sym=sym)
    wrapper.fasterquant(**flags)

    assert torch.equal(layer.weight.data, expected["weight"])
    assert wrapper.solve_record["dead_columns"] == len(dead)
    # The exported quantizer describes every column: scale, zero point, group
    # map (dynamic act-order groups are not contiguous) and the codes.
    scale, zero = wrapper.quantizer.expanded_params(weight.shape[1])
    assert torch.equal(scale.expand_as(weight), expected["scale"])
    assert torch.equal(zero.expand_as(weight), expected["zero"])
    codes = _recover_w_int(layer.weight.data, wrapper.quantizer)
    assert torch.equal(codes, expected["codes"])
    assert torch.equal(scale * (codes - zero), layer.weight.data)
    dynamic_act_order = actorder and not static_groups and groupsize != -1
    assert (wrapper.quantizer.g_idx is not None) == dynamic_act_order
    if dynamic_act_order:
        assert torch.equal(wrapper.quantizer.g_idx, torch.argsort(expected["perm"]) // groupsize)
        assert not torch.equal(wrapper.quantizer.g_idx, torch.arange(weight.shape[1]) // groupsize)
    if dead:
        # Dead columns are zeroed before they are quantized, so they hold the
        # grid's representation of zero.
        zero_code = torch.clamp(torch.round(torch.zeros(()) / scale) + zero, 0, 2**bits - 1)
        assert torch.equal(codes[:, list(dead)], zero_code.expand_as(weight)[:, list(dead)])


def test_stored_low_precision_weight_keeps_its_codes(reference):
    """bfloat16 storage, as in a model: reloaded codes and grid are unchanged."""
    weight, inputs = make_problem()
    weight = weight.to(torch.bfloat16)
    flags = dict(blocksize=16, percdamp=0.01, groupsize=8, actorder=True, static_groups=False)
    expected = reference_solve(reference, weight, inputs=inputs, bits=3, sym=True, **flags)
    layer = nn.Linear(40, 6, bias=False, dtype=torch.bfloat16)
    layer.weight.data = weight.clone()
    wrapper = GPTQUpstream(layer)
    for batch in inputs:
        wrapper.add_batch(batch, None)
    wrapper.quantizer = make_upstream_quantizer(3, sym=True)
    wrapper.fasterquant(**flags)
    assert layer.weight.dtype == torch.bfloat16
    assert torch.equal(layer.weight.data, expected["weight"])
    state = copy.deepcopy(wrapper.quantizer.state_dict())
    reloaded = make_upstream_quantizer(3, sym=True, weight_groupsize=8)
    reloaded.scale, reloaded.zero, reloaded.g_idx = state["scale"], state["zero"], state["g_idx"]
    assert torch.equal(_recover_w_int(layer.weight.data, reloaded), expected["codes"])


# -- parity runs do not change the algorithm silently ---------------------------


def test_empty_hessian_is_an_error_not_rtn():
    weight, _ = make_problem()
    with pytest.raises(UpstreamSolveError, match="empty"):
        upstream_fasterquant(weight, torch.zeros(40, 40), make_upstream_quantizer(3, sym=True))
    layer = nn.Linear(40, 6, bias=False)
    wrapper = GPTQUpstream(layer)
    wrapper.quantizer = make_upstream_quantizer(3, sym=True)
    before = layer.weight.data.clone()
    with pytest.raises(UpstreamSolveError):
        wrapper.fasterquant()
    assert torch.equal(layer.weight.data, before)


def test_failed_factorization_is_an_error_not_more_damping():
    weight = torch.randn(3, 4, generator=torch.Generator().manual_seed(0))
    indefinite = torch.tensor(
        [[1.0, 3.0, 0.0, 0.0], [3.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    with pytest.raises(UpstreamSolveError, match="not raised automatically"):
        upstream_fasterquant(weight, indefinite, make_upstream_quantizer(3, sym=True))


def test_sixteen_bits_is_rejected():
    with pytest.raises(ValueError, match="not quantized"):
        make_upstream_quantizer(16, sym=True)


# -- stored reference results (no checkout needed) ------------------------------


def test_stored_reference_results():
    """The port reproduces results the reference produced when the fixture was written.

    The fixture was written on another machine than most test runs (arm64 /
    Accelerate), and the solve goes through LAPACK, whose rounding differs
    between platforms. What must hold everywhere:

    * a grid fitted from the original weights (per output channel, static
      groups) is elementwise arithmetic: scales and zero points are equal bit
      for bit;
    * a dynamic group is fitted from weights the error feedback has already
      moved, so its scale carries the LAPACK rounding (measured between arm64
      and x86-64: 2.3e-7 relative);
    * the fixture cases were chosen with every rounding decision at least
      ``margin`` away from a tie, so the integer codes are equal in both
      situations and the weights agree to float32 rounding.
    """
    if not FIXTURE.is_file():
        pytest.skip(f"{FIXTURE} is missing")
    blob = torch.load(FIXTURE, map_location="cpu", weights_only=True)
    assert blob["commit"] == "2d65066eeb06a5c9ff5184d8cebdf33662c67faf"
    for case in blob["cases"]:
        flags = case["flags"]
        ours = port_solve(
            case["weight"], hessian=case["hessian"], bits=case["bits"], sym=case["sym"], **flags
        )
        dynamic_groups = flags["groupsize"] > 0 and not flags["static_groups"]
        if dynamic_groups:
            assert torch.allclose(ours["scale"], case["scale"], rtol=1e-5, atol=0), case["name"]
        else:
            assert torch.equal(ours["scale"], case["scale"]), case["name"]
        assert torch.equal(ours["zero"], case["zero"]), case["name"]
        assert torch.equal(ours["codes"], case["codes"]), case["name"]
        assert torch.allclose(ours["weight"], case["solved"], rtol=1e-5, atol=1e-6), case["name"]


def test_first_mismatch_reports_where_and_on_which_grid():
    """A difference is reported with the weight, both columns, both grids, codes and results."""
    from auto_quant.utils.gptq_reference import compare_solutions

    torch.manual_seed(0)
    original = torch.randn(3, 6)
    scale, zero = torch.full((3, 1), 0.5), torch.full((3, 1), 4.0)
    codes = torch.clamp(torch.round(original / scale) + zero, 0, 7)
    perm = torch.tensor([4, 2, 0, 5, 1, 3])  # solve order: column 4 first, column 3 last
    reference = {"weight": scale * (codes - zero), "scale": scale, "zero": zero, "codes": codes, "perm": perm}
    assert compare_solutions("layers.0.q", original, reference, dict(reference), torch.eye(6))["first_mismatch"] is None

    other = codes.clone()
    other[1, 3] += 1  # solved last
    other[2, 2] -= 1  # solved second: the earlier one, reported
    candidate = {"weight": scale * (other - zero), "scale": scale, "zero": zero, "codes": other}
    report = compare_solutions("layers.0.q", original, reference, candidate, torch.eye(6))
    first = report["first_mismatch"]
    assert report["code_mismatches"] == 2 and not report["weight_bit_identical"]
    assert (first["layer"], first["row"], first["column"], first["permuted_column"]) == ("layers.0.q", 2, 2, 1)
    assert first["original_weight"] == float(original[2, 2])
    assert first["reference"] == {"scale": 0.5, "zero": 4.0, "code": float(codes[2, 2]), "weight": float(reference["weight"][2, 2])}
    assert first["candidate"]["code"] == float(codes[2, 2]) - 1
    assert first["candidate"]["weight"] == float(reference["weight"][2, 2]) - 0.5
    assert report["output_error_candidate"] > report["output_error_reference"] > 0
