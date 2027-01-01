"""The arithmetic of the vLLM plugin on activations: that of the HF evaluation, on one rank and split over several."""

import threading

import pytest
import torch
import torch.nn.functional as F

from auto_quant.algorithms.quantization.act import ActQuantizer
from auto_quant.algorithms.transforms.rotation.hadamard import transform_rows
from auto_quant.serving import rows_triton
from auto_quant.serving.rows import Quantizer, Rows, Spec

CUDA = torch.cuda.is_available() and rows_triton.triton is not None
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton"))]
A4, A8 = Quantizer(4, clip_ratio=0.9), Quantizer(8, clip_ratio=0.9)
K4 = Quantizer(4, sym=True)

SPECS = {
    "R4 of Qwen3-8B": Spec(12288, 12288),
    "R4 of Llama-3 8B": Spec(14336, 14336, quantizer=A8),
    "R4 of an expert": Spec(512, 512, quantizer=A4),
    "heads of Qwen3-8B": Spec(4096, 4096, 128, A8),
    "heads of Qwen3.5-35B": Spec(4096, 4096, 256, A4),
    "20 heads": Spec(1280, 1280, 64, A4),
    "R4, groups": Spec(12288, 12288, quantizer=Quantizer(4, 64, clip_ratio=0.9)),
    "no transform": Spec(6144, quantizer=A4),
    "no transform, groups": Spec(4096, quantizer=Quantizer(4, 128, True, 1.0)),
    "keys with R3": Spec(1024, 128, quantizer=K4),
    "keys with R3, asymmetric, per head": Spec(512, 256, quantizer=Quantizer(8, 256)),
    "queries": Spec(4096, 128),
    "branch input of Qwen4": Spec(2048, 2048, scale="d", shift="m"),
    "branch input of Qwen4, A4": Spec(2048, 2048, quantizer=A4, scale="d", shift="m"),
    "attention output of Qwen4, A4": Spec(4096, 4096, quantizer=A4, scale="d", shift="m"),
    "attention output of Qwen4": Spec(4096, 4096, scale="d", shift="m"),
    "down input of a shared expert, A4": Spec(512, 512, quantizer=A4, shift="m"),
    "scales, 12 runs": Spec(12288, 12288, scale="d"),
}


def vectors(spec: Spec) -> dict:
    """The vectors that ``spec`` names, as a local rotation has them: scales of both signs up to 16, any shift."""
    generator = torch.Generator().manual_seed(9)
    scale = (torch.randn(spec.features, generator=generator) * 1.2).clamp(-2.7, 2.7).exp()
    scale = scale * (torch.randint(0, 2, scale.shape, generator=generator) * 2 - 1)
    shift = torch.randn(spec.features, generator=generator) * 0.5
    return {**({"scale": scale} if spec.scale else {}), **({"shift": shift} if spec.shift else {})}


def activation(rows: int, width: int, device: str, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, width, generator=generator) * torch.logspace(-3, 2, rows)[:, None]
    x[:, 5] *= 80  # a massive feature
    x[1] = 0
    return x.to(torch.bfloat16).to(device)


def reference(spec: Spec, x: torch.Tensor) -> torch.Tensor:
    """What the wrappers of the HF evaluation compute, as tensor operations."""
    if spec.scale or spec.shift:
        x = transform_rows(x, block=spec.block, **{name: vector.to(x.device) for name, vector in vectors(spec).items()})
    elif spec.size:
        x = transform_rows(x.reshape(-1, spec.size), block=spec.block).view(x.shape)
    if spec.quantizer is not None:
        q = ActQuantizer()
        q.configure(spec.quantizer.bits, spec.quantizer.groupsize, spec.quantizer.sym, spec.quantizer.clip_ratio)
        x = q._quantize_rows(x)
    return x


def close(a: torch.Tensor, b: torch.Tensor, spec: Spec) -> bool:
    """Equal, but for sums in another order: a rounding of bf16, or for a few features the neighbouring code."""
    a, b = a.float(), b.float()
    scale = b.abs().amax(1, keepdim=True).clamp_min(1e-30)
    wrong = (a - b).abs() / scale
    if spec.quantizer is None:
        return bool(wrong.max() < 2**-7)
    step = 2.6 / spec.quantizer.levels
    return bool(wrong.max() < step) and bool((wrong > 2**-6).float().mean() < 0.02)


class Ranks:
    """Collectives between threads, each of which plays a rank."""

    def __init__(self, size: int) -> None:
        self.size, self.barrier, self.sent, self.volume = size, threading.Barrier(size, timeout=300), [None] * size, 0

    def _all(self, rank, value):
        if value.is_cuda:
            torch.cuda.synchronize()
        self.sent[rank] = value
        self.barrier.wait()
        values = list(self.sent)
        self.barrier.wait()
        return values

    def rows(self, spec: Spec, rank: int) -> Rows:
        def exchange(x):
            if rank == 0:
                self.volume += x.numel() * x.element_size()
            return torch.stack([other[rank] for other in self._all(rank, x)])

        return Rows(spec, self.size, rank, exchange, lambda x: torch.stack(self._all(rank, x)).amax(0), **vectors(spec))

    def run(self, function) -> list:
        results, errors = [None] * self.size, []

        def play(rank):
            try:
                results[rank] = function(rank)
            except Exception as error:  # noqa: BLE001
                errors.append(error)
                self.barrier.abort()

        threads = [threading.Thread(target=play, args=(rank,)) for rank in range(self.size)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        if errors:
            raise next((e for e in errors if not isinstance(e, threading.BrokenBarrierError)), errors[0])
        return results


def compute(rows: Rows, x: torch.Tensor, **options) -> torch.Tensor:
    if x.is_cuda:
        assert rows_triton.supported(rows)
        count = torch.zeros((), dtype=torch.int64, device=x.device)
        y = rows_triton.process(rows.to(x.device), x, count, **options)
        assert int(count) == x.shape[0]
        return y
    return rows(x)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", SPECS)
def test_one_rank_computes_what_the_hf_evaluation_does(name, device):
    spec = SPECS[name]
    x = activation(70, spec.features, device)
    y, expected = compute(Rows(spec, **vectors(spec)), x), reference(spec, x)
    assert y.dtype == x.dtype and y.shape == x.shape
    # The butterflies are the same operations. The product with a 12 x 12 matrix may add in another order.
    assert torch.equal(y, expected) if Rows(spec).signs is None else close(y, expected, spec)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ranks", [2, 4, 8])
@pytest.mark.parametrize("name", SPECS)
def test_ranks_together_compute_what_one_does(name, ranks, device):
    spec = SPECS[name]
    x = activation(33, spec.features, device)
    if name == "20 heads" and ranks == 8:
        with pytest.raises(ValueError, match="cannot be split over 8 ranks"):
            Rows(spec, ranks)
        return
    if spec.features // ranks < spec.size < spec.features:  # fewer heads of keys than ranks: vLLM gives every rank a whole one
        with pytest.raises(ValueError, match="would split transforms"):
            Rows(spec, ranks)
        return
    if spec.quantizer is not None and 0 < spec.quantizer.groupsize and Rows(Spec(spec.features, spec.size, spec.block), ranks).split:
        share = Rows(Spec(spec.features, spec.size, spec.block), ranks).share
        if share % spec.quantizer.groupsize:
            with pytest.raises(ValueError, match="do not fit"):
                Rows(spec, ranks)
            return
    group = Ranks(ranks)
    parts = group.run(lambda rank: compute(group.rows(spec, rank), x.chunk(ranks, 1)[rank].contiguous()))
    expected = compute(Rows(spec, **vectors(spec)), x)
    columns = Rows(spec, ranks).columns()
    if columns is None:
        assert group.volume == 0
    else:  # every position of the full activation is on exactly one rank, and one exchange brought it there
        assert torch.equal(columns.sort().values, torch.arange(spec.features))
        assert group.volume == x.shape[0] * spec.features // ranks * 4
        expected = expected[:, columns.to(device)]
    assert close(torch.cat(parts, 1), expected, spec)


@pytest.mark.parametrize("ranks", [1, 2, 4, 8])
@pytest.mark.parametrize("name", ["R4 of Qwen3-8B", "heads of Qwen3-8B", "R4 of an expert"])
def test_the_split_product_is_the_one_of_the_unrotated_weight(name, ranks):
    """``sum_r W'[:, columns_r] (H x)_r = W x`` for ``W' = W H^T``: the transform is orthogonal and the columns fit."""
    spec = Spec(SPECS[name].features, SPECS[name].size, SPECS[name].block)
    x = torch.randn(3, spec.features, dtype=torch.float64)
    weight = torch.randn(5, spec.features, dtype=torch.float64)
    rotated = transform_rows(weight, block=spec.block)
    columns = Rows(spec, ranks).columns()
    stored = rotated if columns is None else rotated[:, columns]
    group = Ranks(ranks)
    parts = group.run(lambda rank: group.rows(spec, rank)(x.chunk(ranks, 1)[rank]) @ stored.chunk(ranks, 1)[rank].T)
    torch.testing.assert_close(sum(parts), x @ weight.T, rtol=1e-6, atol=1e-5)  # the norm is a float32


@pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("name", ["R4 of Qwen3-8B", "R4 of an expert", "down input of a shared expert, A4"])
def test_swiglu_in_the_same_launch(name, ranks):
    spec = SPECS[name]
    gate, up = activation(40, spec.features, "cuda", 1), activation(40, spec.features, "cuda", 2)
    group = Ranks(ranks)
    parts = group.run(lambda rank: compute(
        group.rows(spec, rank), torch.cat([gate.chunk(ranks, 1)[rank], up.chunk(ranks, 1)[rank]], 1), swiglu=True))
    product = (F.silu(gate.float()).to(gate.dtype).float() * up.float()).to(gate.dtype)
    columns = Rows(spec, ranks).columns()
    expected = compute(Rows(spec, **vectors(spec)), product)
    assert close(torch.cat(parts, 1), expected if columns is None else expected[:, columns.cuda()], spec)


@pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("name", ["R4 of Qwen3-8B", "heads of Qwen3.5-35B", "keys with R3", "attention output of Qwen4, A4"])
def test_the_only_row_of_a_decode_step(name, ranks):
    """Triton turns a size of 1 into a constant of the kernel."""
    spec, group = SPECS[name], Ranks(ranks)
    x = activation(2, spec.features, "cuda")
    several = group.run(lambda rank: compute(group.rows(spec, rank), x.chunk(ranks, 1)[rank]))
    one = group.run(lambda rank: compute(group.rows(spec, rank), x[:1].chunk(ranks, 1)[rank]))
    assert all(torch.equal(a[:1], b) for a, b in zip(several, one))


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_the_split_product_of_a_local_rotation(ranks):
    """``sum_r W'[:, columns_r] (H d (x - m))_r + W m = W x`` for ``W' = W diag(1/d) H``."""
    spec = Spec(4096, 4096, scale="d", shift="m")
    d, m = (vectors(spec)[name].double() for name in ("scale", "shift"))
    x, weight = torch.randn(3, 4096, dtype=torch.float64), torch.randn(5, 4096, dtype=torch.float64)
    stored = transform_rows(weight / d)
    if (columns := Rows(spec, ranks).columns()) is not None:
        stored = stored[:, columns]
    group = Ranks(ranks)
    parts = group.run(lambda rank: group.rows(spec, rank)(x.chunk(ranks, 1)[rank]) @ stored.chunk(ranks, 1)[rank].T)
    torch.testing.assert_close(sum(parts) + weight @ m, x @ weight.T, rtol=1e-5, atol=1e-4)
    without = sum(parts)
    assert (without - x @ weight.T).norm() > 0.1 * (x @ weight.T).norm()  # the constant is no detail


def test_vectors_that_are_missing_or_do_not_fit():
    spec = SPECS["branch input of Qwen4"]
    x = activation(3, 2048, "cpu")
    assert Rows(spec, 2).columns() is not None  # the layout needs none
    with pytest.raises(RuntimeError, match="the shift m of the transform was not loaded"):
        Rows(spec, scale=torch.ones(2048))(x)
    with pytest.raises(ValueError, match="has the shape"):
        Rows(spec, scale=torch.ones(1024))
    with pytest.raises(ValueError, match="without one"):
        Rows(Spec(2048, 2048), shift=torch.ones(2048))
    with pytest.raises(ValueError, match="belong to a transform"):
        Spec(2048, scale="d")


@pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")
@pytest.mark.parametrize("ids", [torch.int32, torch.int64])
@pytest.mark.parametrize("name", ["R4 of an expert", "R4 of Qwen3-8B"])
def test_the_constants_of_the_experts_in_front_of_the_swiglu(name, ids):
    spec = SPECS[name]
    gate, up = activation(40, spec.features, "cuda", 1), activation(40, spec.features, "cuda", 2)
    table = torch.randn(7, 2 * spec.features, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16).cuda()
    experts = torch.arange(40, device="cuda", dtype=ids) * 3 % 7
    both = (torch.cat([gate, up], 1).float() + table[experts.long()].float()).to(gate.dtype)
    a, b = both.chunk(2, 1)
    expected = compute(Rows(spec), (F.silu(a.float()).to(a.dtype).float() * b.float()).to(a.dtype))
    found = compute(Rows(spec), torch.cat([gate, up], 1), swiglu=True, offsets=(table, experts.view(20, 2)))
    assert close(found, expected, spec)
    with pytest.raises(ValueError, match="do not fit"):
        compute(Rows(spec), torch.cat([gate, up], 1), swiglu=True, offsets=(table, experts[:5]))


def test_the_rows_of_an_empty_batch_and_leading_dimensions():
    rows = Rows(SPECS["heads of Qwen3-8B"])
    assert rows(torch.empty(0, 4096)).shape == (0, 4096)
    x = activation(6, 4096, "cpu")
    assert torch.equal(rows(x.view(2, 3, 4096)).view(6, 4096), rows(x))
