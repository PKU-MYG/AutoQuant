"""The column solve of GPTQ / GPTAQ (``kernels/column_solver.py``) against the textbook loop, bit for bit."""

import copy
import itertools
import warnings

import pytest
import torch
import torch.nn as nn

from auto_quant.kernels import column_solver
from auto_quant.kernels.column_solver import ColumnGrids, factorize, fit_groups, solve_block, solve_columns
from auto_quant.kernels.gptaq import GPTAQ
from auto_quant.kernels.gptq import GPTQ
from auto_quant.kernels.hessian import cholesky_inverse_hessian, gptaq_build_correction_P
from auto_quant.kernels.quant_primitives import WeightQuantizer
from auto_quant.kernels.requant import GPTQReQuant

DEVICES = [
    pytest.param("cpu", id="cpu"),
    pytest.param("cuda", id="cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")),
]


def _quantizer(bits=4, sym=True, clip=False, perchannel=True):
    quantizer = WeightQuantizer()
    quantizer.configure(bits, perchannel=perchannel, sym=sym, clip_scale_search=clip)
    return quantizer


def _problem(rows, columns, device, *, dead=False, seed=0, dtype=torch.float32):
    """A weight with outliers and the statistics of correlated inputs of very different sizes: ``(W, H, dXXT)``."""
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(rows, columns, generator=g) * 0.02 * (1 + 4 * (torch.rand(rows, columns, generator=g) > 0.97))
    x = torch.randn(3 * columns, columns, generator=g) @ (torch.eye(columns) + 0.2 * torch.randn(columns, columns, generator=g))
    x = x * torch.logspace(-1.5, 1, columns)[torch.randperm(columns, generator=g)]
    u = x + 0.1 * x.std(0) * torch.randn(x.shape, generator=g)
    if dead:
        u[:, ::29] = 0
    scale = 2 / len(x)
    return W.to(device, dtype), (scale * u.T @ u).to(device), (scale * (x - u).T @ u).to(device)


def _textbook(W, H, quantizer, *, groupsize, static, actorder, blocksize, dXXT=None, alpha=0.25, percdamp=0.01):
    """GPTQ as published: one quantizer call and one rank-one update per column."""
    W, H, columns = W.clone().float(), H.clone(), W.shape[1]
    quantizer = copy.deepcopy(quantizer)
    quantizer.find_params(W)
    dead = H.diagonal() == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    groups = []
    if static:
        for first in range(0, columns, groupsize):
            groups.append(copy.deepcopy(quantizer))
            groups[-1].find_params(W[:, first : first + groupsize])
    perm = torch.argsort(H.diagonal(), descending=True) if actorder else torch.arange(columns, device=W.device)
    W, H = W[:, perm], H[perm][:, perm]
    # ``torch.diag`` copies: a mean over the strided view of the diagonal can differ in its last bit.
    H.diagonal().add_(percdamp * torch.diag(H).mean())
    Hinv = cholesky_inverse_hessian(H, dev=W.device)
    P = None
    if dXXT is not None:
        dXXT = dXXT.clone()
        dXXT[:, dead] = 0
        P = gptaq_build_correction_P(dXXT[perm][:, perm], Hinv, alpha, dev=W.device, cols=columns)
    Q, codes, scales, zeros = (torch.zeros_like(W) for _ in range(4))
    for start in range(0, columns, blocksize):
        stop = min(start + blocksize, columns)
        block, errors = W[:, start:stop].clone(), torch.zeros_like(W[:, start:stop])
        for i in range(stop - start):
            column, w = start + i, block[:, i]
            if groupsize != -1 and static:
                quantizer = groups[int(perm[column]) // groupsize]
            elif groupsize != -1 and column % groupsize == 0:
                quantizer.find_params(W[:, column : column + groupsize])
            q, code, scale = quantizer.fake_quantize(w.unsqueeze(1))
            Q[:, column], codes[:, column], scales[:, column] = q.flatten(), code.flatten(), scale.flatten()
            zeros[:, column] = quantizer.zero.flatten()
            errors[:, i] = (w - q.flatten()) / Hinv[column, column]
            update = errors[:, i : i + 1] @ Hinv[column : column + 1, column:stop]
            if P is not None:
                update = update - w.unsqueeze(1) @ P[column : column + 1, column:stop]
            block[:, i:] -= update
        tail = errors @ Hinv[start:stop, stop:]
        if P is not None:
            tail = tail - block @ P[start:stop, stop:]
        W[:, stop:] -= tail
    return Q, codes, scales, zeros, perm


def _same(a, b):
    return a.shape == b.shape and torch.equal(a, b) and torch.equal(torch.signbit(a), torch.signbit(b))


GROUPS = [(-1, False), (32, True), (32, False), (48, True), (48, False), (128, False)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("corrected", (False, True), ids=("gptq", "gptaq"))
@pytest.mark.parametrize("sym", (True, False), ids=("sym", "asym"))
@pytest.mark.parametrize("groupsize, static", GROUPS)
def test_the_solve_is_the_textbook_loop(device, corrected, sym, groupsize, static):
    for (columns, blocksize), actorder, (bits, clip) in itertools.product(
        ((200, 128), (200, 50), (128, 128)), (True, False), ((2, True), (4, False), (8, False))
    ):
        W, H, dXXT = _problem(13, columns, device, dead=blocksize == 128, seed=bits)
        quantizer = _quantizer(bits, sym, clip)
        want = _textbook(
            W, H, quantizer, groupsize=groupsize, static=static, actorder=actorder, blocksize=blocksize,
            dXXT=dXXT if corrected else None,
        )
        quantizer.find_params(W.float())
        factor = factorize(H, percdamp=0.01, actorder=actorder, dev=W.device)
        w = W.clone().float()
        w[:, factor.dead] = 0
        grids = ColumnGrids(quantizer, w, groupsize=groupsize, static=static, perm=factor.perm)
        perm = want[-1]
        if corrected:
            dXXT = dXXT.clone()
            dXXT[:, factor.dead] = 0
        P = gptaq_build_correction_P(dXXT[perm][:, perm], factor.Hinv, 0.25, dev=W.device, cols=columns) if corrected else None
        got = solve_columns(w[:, perm], factor.Hinv, grids, P=P, blocksize=blocksize, codes=True, params=True)
        for name, a, b in zip(("Q", "codes", "scale", "zero"), got, want):
            assert _same(a, b), (name, columns, blocksize, actorder, bits)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("wrapper", ("gptq", "gptaq", "requant"))
@pytest.mark.parametrize("groupsize, static", GROUPS)
@pytest.mark.parametrize("actorder", (True, False))
def test_every_wrapper_publishes_the_textbook_solution(device, wrapper, groupsize, static, actorder):
    W, H, dXXT = _problem(9, 200, device, dead=True)
    layer = nn.Linear(200, 9, bias=False).to(device)
    layer.weight.data = W.clone()
    solver = {"gptq": GPTQ, "gptaq": GPTAQ, "requant": GPTQReQuant}[wrapper](layer)
    solver.H, solver.quantizer, solver.nsamples = H, _quantizer(), 600
    before = H.clone(), dXXT.clone()
    if wrapper != "gptq":
        solver.dXXT = dXXT
    options = {"requant_sweeps": 0} if wrapper == "requant" else {}
    solver.fasterquant(groupsize=groupsize, static_groups=static, actorder=actorder, **options)
    Q, _codes, scale, zero, perm = _textbook(
        W, H, _quantizer(), groupsize=groupsize, static=static, actorder=actorder, blocksize=128,
        dXXT=None if wrapper == "gptq" else dXXT,
    )
    back = torch.argsort(perm)
    assert _same(layer.weight.data, Q[:, back])
    assert torch.equal(H, before[0]) and torch.equal(dXXT, before[1]), "the shared statistics were changed"
    solved = solver.quantizer
    if groupsize == -1:
        assert _same(solved.scale.expand(-1, 200), scale[:, back])
        return
    index = solved.g_idx if solved.g_idx is not None else torch.arange(200, device=W.device) // groupsize
    assert (solved.g_idx is not None) == (actorder and not static)
    assert solved.weight_groupsize == groupsize
    assert _same(solved.scale[:, index], scale[:, back]) and _same(solved.zero[:, index], zero[:, back])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sym, clip", list(itertools.product((True, False), (True, False))))
def test_groups_are_fitted_together_as_one_by_one(device, sym, clip, monkeypatch):
    W, _, _ = _problem(11, 300, device)
    for together in (column_solver._FIT_TOGETHER, 1, 11 * 32 * 3):
        monkeypatch.setattr(column_solver, "_FIT_TOGETHER", together)
        scale, zero = fit_groups(_quantizer(4, sym, clip), W, 32)
        assert scale.shape == zero.shape == (11, 10)
        for group in range(10):
            alone = _quantizer(4, sym, clip)
            alone.find_params(W[:, 32 * group : 32 * (group + 1)])
            assert _same(alone.scale.flatten(), scale[:, group]) and _same(alone.zero.flatten(), zero[:, group])


def test_a_grid_per_tensor_or_without_columns_to_stack():
    """``perchannel=False`` has one grid per group: the rows of a group cannot be searched as separate rows."""
    W, _, _ = _problem(4, 96, "cpu")
    scale, zero = fit_groups(_quantizer(perchannel=False), W, 32)
    for group in range(3):
        alone = _quantizer(perchannel=False)
        alone.find_params(W[:, 32 * group : 32 * (group + 1)])
        assert _same(alone.scale.reshape(-1, 1).expand(4, 1).flatten(), scale[:, group])


def test_one_factor_for_the_members_of_a_group(monkeypatch):
    calls = []
    original = column_solver.cholesky_inverse_hessian
    monkeypatch.setattr(column_solver, "cholesky_inverse_hessian", lambda *a, **k: calls.append(1) or original(*a, **k))
    _, H, _ = _problem(4, 64, "cpu")
    cpu = torch.device("cpu")
    first = factorize(H, percdamp=0.01, actorder=True, dev=cpu)
    assert factorize(H, percdamp=0.01, actorder=True, dev=cpu) is first and len(calls) == 1
    assert factorize(H, percdamp=0.02, actorder=True, dev=cpu) is not first and len(calls) == 2
    assert factorize(H, percdamp=0.02, actorder=False, dev=cpu).perm is None and len(calls) == 3
    kept = factorize(H, percdamp=0.02, actorder=False, dev=cpu)
    H.mul_(2)  # changed in place: another Hessian
    assert factorize(H, percdamp=0.02, actorder=False, dev=cpu) is not kept and len(calls) == 4
    memo = column_solver._LOCAL.memo
    del H
    assert memo._value is None, "the factor outlives its Hessian"


def test_the_damping_grows_until_the_factorization_succeeds(caplog):
    x = torch.randn(3, 40, generator=torch.Generator().manual_seed(0))
    H = x.T @ x  # rank 3
    H[0, 1] += 0.4  # and not even symmetric positive semidefinite
    H[1, 0] += 0.4
    factor = factorize(H, percdamp=1e-7, actorder=False, dev=torch.device("cpu"))
    assert torch.isfinite(factor.Hinv).all()
    with pytest.raises(ValueError, match="damp_percent"):
        factorize(H, percdamp=0.0, actorder=False, dev=torch.device("cpu"))


def test_no_evidence_is_round_to_nearest():
    W, H, _ = _problem(6, 64, "cpu")
    layer = nn.Linear(64, 6, bias=False)
    layer.weight.data = W.clone()
    solver = GPTQ(layer)
    solver.quantizer = _quantizer()
    solver.fasterquant(groupsize=32, static_groups=True)
    for group in range(2):
        columns = slice(32 * group, 32 * (group + 1))
        alone = _quantizer()
        alone.find_params(W[:, columns])
        assert torch.equal(layer.weight.data[:, columns], alone.fake_quantize(W[:, columns])[0])


def test_sixteen_bits_have_no_grid():
    W, H, _ = _problem(4, 32, "cpu")
    quantizer = _quantizer(16)
    factor = factorize(H, percdamp=0.01, actorder=False, dev=torch.device("cpu"))
    with pytest.raises(ValueError, match="16-bit"):
        solve_columns(W, factor.Hinv, ColumnGrids(quantizer, W))


# -- the GPU kernel -------------------------------------------------------------------------------------------------

needs_kernel = pytest.mark.skipif(
    not torch.cuda.is_available() or column_solver.triton is None, reason="needs CUDA and Triton"
)


def _block(rows, n, *, sym=True, corrected=False, seed=0, bits=4, device="cuda"):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(rows, n, generator=g)
    H = torch.triu(torch.randn(n, n, generator=g) * 0.1) + torch.diag(1 + torch.rand(n, generator=g))
    P = torch.randn(n, n, generator=g) * 0.02 if corrected else None
    S = torch.rand(rows, n, generator=g) * 0.3 + 0.1
    high = 2 ** (bits - 1) - 1 if sym else 2**bits - 1
    Z = torch.zeros(rows, n) if sym else torch.randint(0, high + 1, (rows, n), generator=g).float()
    return *(None if t is None else t.to(device) for t in (W, H, P, S, Z)), -(high + 1) if sym else 0, high, sym


@needs_kernel
@pytest.mark.parametrize("n", (1, 2, 3, 31, 64, 100, 128, 200))
@pytest.mark.parametrize("corrected", (False, True))
@pytest.mark.parametrize("sym", (True, False))
def test_the_kernel_has_the_bits_of_the_tensor_operations(n, corrected, sym, monkeypatch):
    monkeypatch.setenv("AQ_COLUMN_BACKEND", "triton")
    for rows, seed in ((1, 0), (7, 1), (900, 2)):
        problem = _block(rows, n, sym=sym, corrected=corrected, seed=seed)
        before = [t.clone() if torch.is_tensor(t) else t for t in problem]
        got = solve_block(*problem)
        want = column_solver._solve_by_tensors(*problem)
        for name, a, b in zip(got._fields, got, want):
            assert _same(a, b), (name, rows)
        assert all(torch.equal(a, b) for a, b in zip(problem, before) if torch.is_tensor(a)), "an argument was changed"
    assert column_solver._CHECKED[(0, n, corrected, sym)] is None


@needs_kernel
def test_ties_extreme_ratios_and_non_finite_values(monkeypatch):
    monkeypatch.setenv("AQ_COLUMN_BACKEND", "triton")
    W, H, _, S, Z, low, high, sym = _block(64, 32)
    S[:] = 0.25
    W[:32] = (torch.arange(32 * 32).reshape(32, 32) % 40 - 20).to(W) * 0.125  # ties at every second value
    W[40, 3], W[41, 5], W[42, 7], W[43, 0] = 1e30, -1e30, 1e-42, -0.0
    solve_block(W, H, None, S, Z, low, high, sym)  # passes the check
    W[44, 9], W[45, 9] = float("inf"), float("nan")
    got, want = (f(W, H, None, S, Z, low, high, sym) for f in (solve_block, column_solver._solve_by_tensors))
    for a, b in zip(got, want):
        assert torch.equal(torch.isnan(a), torch.isnan(b))
        assert _same(a.nan_to_num(7.0), b.nan_to_num(7.0))


@needs_kernel
@pytest.mark.parametrize("sym", (True, False))
def test_rows_of_subnormal_numbers(sym, monkeypatch):
    """The GPU's division takes subnormal numbers for zeros; as steps they would turn the row into NaN."""
    monkeypatch.setenv("AQ_COLUMN_BACKEND", "triton")
    W, H, P, S, Z, low, high, sym = _block(64, 32, sym=sym, corrected=True)
    solve_block(W, H, P, S, Z, low, high, sym)  # passes the check, which asks for equal bits
    small = 2.0 ** -torch.linspace(40, 130, 64, device="cuda").round()[:, None]
    problem = W * small, H, P, S * small, Z, low, high, sym
    assert (problem[3] < 2.0**-126).any()
    got, want = solve_block(*problem), column_solver._solve_by_tensors(*problem)
    assert torch.equal(got.codes, want.codes) and got.codes.unique().numel() > 8
    normal = small[:, 0] > 2.0**-100
    for a, b in zip(got, want):
        assert a.isfinite().all() and _same(a[normal], b[normal])
        assert ((a - b).abs()[~normal] <= 2.0**-143).all()  # some units of the smallest subnormal number


@needs_kernel
def test_a_wrong_kernel_is_noticed_and_replaced(monkeypatch):
    monkeypatch.setattr(column_solver, "_CHECKED", {})
    launch = column_solver._launch

    def wrong(*args):
        block = launch(*args)
        block.codes[-1, -1] += 1
        return block

    monkeypatch.setattr(column_solver, "_launch", wrong)
    problem = _block(5, 16)
    monkeypatch.setenv("AQ_COLUMN_BACKEND", "triton")
    with pytest.raises(RuntimeError, match="different codes"):
        solve_block(*problem)
    monkeypatch.setattr(column_solver, "_CHECKED", {})
    monkeypatch.setenv("AQ_COLUMN_BACKEND", "auto")
    with pytest.warns(RuntimeWarning, match="different codes"):
        got = solve_block(*problem)
    assert all(_same(a, b) for a, b in zip(got, column_solver._solve_by_tensors(*problem)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # said once
        solve_block(*problem)


@needs_kernel
def test_the_tensor_operations_can_be_asked_for(monkeypatch):
    monkeypatch.setenv("AQ_COLUMN_BACKEND", "torch")
    monkeypatch.setattr(column_solver, "_launch", None)
    solve_block(*_block(5, 16))
    monkeypatch.setenv("AQ_COLUMN_BACKEND", "cuda")
    with pytest.raises(ValueError, match="AQ_COLUMN_BACKEND"):
        solve_block(*_block(5, 16))
