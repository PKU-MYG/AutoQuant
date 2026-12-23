"""The one-kernel GPU descent (requant_triton) gives the bits of the tensor solver, or it is not used."""

import pytest
import torch

from auto_quant.kernels import requant as rq
from auto_quant.kernels import requant_triton as rt

F32, F64, BF16, F16 = torch.float32, torch.float64, torch.bfloat16, torch.float16
needs_kernel = pytest.mark.skipif(
    not torch.cuda.is_available() or rt.triton is None, reason="needs CUDA and Triton",
)


def _problem(rows, d, hessians, dtype, store, *, seed, bits=3, zero=False, dead=0, loss_scale=1.0):
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(seed)
    rand = lambda *shape: torch.randn(*shape, device=dev, generator=gen)
    H = torch.empty(hessians, d, d, dtype=dtype, device=dev)
    for h in H:
        spread = torch.logspace(-1.5, 0.7, d, device=dev)[torch.randperm(d, device=dev, generator=gen)]
        x = rand(d, 2 * d) * spread[:, None]
        x += 0.4 * rand(d, 16) @ rand(16, 2 * d)
        x[torch.randperm(d, device=dev, generator=gen)[:dead]] = 0
        h.copy_(x @ x.T / d)
    row_h = None if hessians == 1 else torch.arange(rows, device=dev) % hessians
    W = (0.03 * rand(rows, d)).to(dtype)
    low, high = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    groups = torch.arange(d, device=dev) // 128
    scale = torch.stack([W[:, groups == g].abs().amax(1) for g in range(int(groups[-1]) + 1)], 1) / (high + 0.5)
    S = scale[:, groups]
    Z0 = (torch.randint(-1, 2, scale.shape, device=dev, generator=gen).to(dtype) * zero)[:, groups]
    Z = (torch.round(W / S) + Z0).clamp(low, high)
    Q = (Z - Z0) * S
    Q = Q if store is None else Q.to(store).to(dtype)
    E = W - Q
    G = torch.stack([E[r] @ H[0 if row_h is None else int(row_h[r])] for r in range(rows)])
    C = 0.25 * rand(rows, d).to(dtype) * G.abs().mean()
    L = ((G * E).sum(1) + 2 * (C * E).sum(1)).clamp_min(1e-12) * loss_scale + 0.1 * G.abs().mean()
    return dict(Q=Q, W_int=Z, Scale=S, W_zero=Z0, G=G + C, L_row=L, H=H, row_h=row_h, min_int=low, max_int=high)


def _config():
    return rq.ReQuantConfig(
        num_sweeps=4, num_candidates=2, min_gain_eps=0.2, lambda_anchor=0.0, strategy="parallel_greedy",
    )


def _solve(solver, problem, ref=None, **options):
    """``solver`` on copies: (weights, codes, moves)."""
    p = {k: v.clone() if torch.is_tensor(v) else v for k, v in problem.items()}
    moves = solver(p, None if ref is None else ref.clone(), **options)
    return p["Q"], p["W_int"], moves


def _tensor(p, ref, *, tracks=False, **options):
    return rq._tensor_greedy_rows(*p.values(), ref_row=ref, ref_tracks=tracks, **options)[0]


def _kernel(p, ref, *, tracks=False, **options):
    H = p["H"]
    args = [*p.values()][:8] + [H.diagonal(dim1=-2, dim2=-1), p["min_int"], p["max_int"]]
    return rt._launch(*args, ref=ref, tracks=tracks, **options)[0]


@needs_kernel
@pytest.mark.parametrize("dtype, store", [(F32, BF16), (F32, None), (F32, F16), (F64, BF16), (F64, F32), (F64, None)])
def test_same_bits_as_the_tensor_solver(dtype, store):
    case = 0
    for rows, d, hessians in ((48, 512, 1), (19, 1100, 3), (1, 1024, 1)):
        for K in (1, 2, 3):
            problem = _problem(
                rows, d, hessians, dtype, store, seed=case, zero=case % 2 == 1, dead=5 * (case % 3 == 0),
                loss_scale=(1.0, 8.0)[case % 2],
            )
            tracks = case % 4 == 3
            ref = None if case % 4 < 2 else 0.5 * problem["L_row"]
            budget = 40 if case == 4 else 4 * d
            options = dict(K=K, eps=(0.2, 0.0, 1.0)[case % 3], budget=budget, store=store, tracks=tracks)
            want = _solve(_tensor, problem, ref, **options)
            assert int(want[2].sum()) > 0
            for _ in range(6):  # a race between the threads of a row would not show every time
                got = _solve(_kernel, problem, ref, **options)
                for name, a, b in zip(("weights", "codes", "moves"), want, got):
                    assert torch.equal(a, b), (case, name)
            case += 1


def _transposed(x):
    """The same matrix, stored column by column (as a rotated ``v_proj`` weight is)."""
    out = x.t().contiguous().t()
    assert torch.equal(out, x) and not out.is_contiguous()
    return out


@needs_kernel
@pytest.mark.parametrize("dtype, store", [(F32, BF16), (F32, None), (F64, F32)])
@pytest.mark.parametrize("names", [("W_int",), ("Q", "W_int", "Scale", "W_zero", "G")])
def test_the_memory_layout_of_the_operands_does_not_matter(dtype, store, names):
    problem = _problem(48, 512, 1, dtype, store, seed=21, zero=True, loss_scale=8.0)
    options = dict(K=2, eps=0.2, budget=4 * 512, store=store)
    want = _solve(_tensor, problem, None, **options)
    assert int(want[2].sum()) > 0
    p = {k: v.clone() if torch.is_tensor(v) else v for k, v in problem.items()}
    p.update({name: _transposed(p[name]) for name in names})
    moves = _kernel(p, None, **options)
    for name, a, b in zip(("weights", "codes", "moves"), want, (p["Q"], p["W_int"], moves)):
        assert torch.equal(a, b), name


@needs_kernel
def test_the_entry_point_checks_once_and_reports_the_same_solve(monkeypatch):
    problem = _problem(200, 640, 1, F32, BF16, seed=11, loss_scale=8.0)
    cfg = _config()
    launches = []
    real = rt._launch
    monkeypatch.setattr(rt, "_launch", lambda *a, **k: launches.append(a[4].shape[0]) or real(*a, **k))
    monkeypatch.setattr(rt, "_CHECKED", {})
    results = {}
    for backend in ("torch", "triton", "triton"):
        monkeypatch.setenv("AQ_GREEDY_BACKEND", backend)
        p = {k: v.clone() if torch.is_tensor(v) else v for k, v in problem.items()}
        stats = {}
        with rq.solver_tally() as tally:
            moves, steps = rq._parallel_greedy_rows(*p.values(), cfg, store=BF16, stats=stats)
        results.setdefault(backend, []).append((p["Q"], p["W_int"], moves, steps, stats, tally))
    assert launches == [rt._CHECK_ROWS, 200, 200]  # one sample, then the solves
    (q, z, moves, steps, stats, tally), = results["torch"]
    for got in results["triton"]:
        assert torch.equal(q, got[0]) and torch.equal(z, got[1]) and torch.equal(moves, got[2])
        assert (steps, stats) == got[3:5]
        for field in ("solves", "rows", "moves", "steps", "capped", "capped_rows", "max_step_fraction", "loss_start"):
            assert getattr(tally, field) == getattr(got[5], field), field
        assert got[5].loss_end == pytest.approx(tally.loss_end, rel=1e-12)


@needs_kernel
def test_a_kernel_that_disagrees_is_not_used(monkeypatch):
    problem = _problem(80, 512, 1, F32, BF16, seed=12)
    cfg = _config()
    real = rt._launch

    def broken(*args, **kwargs):
        out = real(*args, **kwargs)
        args[1][0, 0] += 1  # one wrong code
        return out

    def solve(backend):
        monkeypatch.setenv("AQ_GREEDY_BACKEND", backend)
        p = {k: v.clone() if torch.is_tensor(v) else v for k, v in problem.items()}
        rq._parallel_greedy_rows(*p.values(), cfg, store=BF16)
        return p["Q"], p["W_int"]

    want = solve("torch")
    monkeypatch.setattr(rt, "_launch", broken)
    monkeypatch.setattr(rt, "_CHECKED", {})
    with pytest.warns(RuntimeWarning, match="different codes"):
        got = solve("auto")
    assert all(torch.equal(a, b) for a, b in zip(want, got))
    assert all(torch.equal(a, b) for a, b in zip(want, solve("auto")))  # no second try
    monkeypatch.setattr(rt, "_CHECKED", {})
    with pytest.raises(RuntimeError, match="different codes"):
        solve("triton")


def test_other_devices_and_requests_keep_the_tensor_solver(monkeypatch):
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    monkeypatch.setattr(rt, "triton", object())
    monkeypatch.delenv("AQ_GREEDY_BACKEND", raising=False)
    assert rt.usable(cuda, F32, BF16, -4, 3, 2)
    assert not rt.usable(cpu, F32, BF16, -4, 3, 2)
    assert not rt.usable(cuda, F16, None, -4, 3, 2)
    assert not rt.usable(cuda, F32, BF16, 0, 1 << 20, 2)  # codes would not fit the kernel's int16
    monkeypatch.setenv("AQ_GREEDY_BACKEND", "torch")
    assert not rt.usable(cuda, F32, BF16, -4, 3, 2)
    monkeypatch.setenv("AQ_GREEDY_BACKEND", "fast")
    with pytest.raises(ValueError, match="AQ_GREEDY_BACKEND"):
        rt.backend()
    monkeypatch.delenv("AQ_GREEDY_BACKEND")
    monkeypatch.setattr(rt, "triton", None)
    assert not rt.usable(cuda, F32, BF16, -4, 3, 2)
