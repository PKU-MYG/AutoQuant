# Walsh-Hadamard transform utilities.
# Based on QuaRot (https://github.com/spcl/QuaRot). The transform here is the
# pure-torch ``matmul_hadU`` path (no fast_hadamard_transform CUDA dependency)
# used for BOTH the offline weight rotation and the online runtime rotation, so
# the two always cancel exactly regardless of device.

import math
from pathlib import Path
from typing import Optional

import torch

_HAD_MAT_PATH = Path(__file__).parent / "had_mat.pt"
_had_mat_cache = None


def is_pow2(n: int) -> bool:
    return (n & (n - 1) == 0) and (n > 0)


def _load_had_mat():
    global _had_mat_cache
    if _had_mat_cache is None:
        _had_mat_cache = torch.load(_HAD_MAT_PATH)
    return _had_mat_cache


def get_hadK(n: int, transpose: bool = False):
    if is_pow2(n):
        return None, 1
    had_mat = _load_had_mat()
    k_list = sorted(had_mat.keys())  # match smaller left-side Hadamard
    for k in k_list:
        if n % k == 0 and is_pow2(n // k):
            hadK = had_mat[k]
            hadK = hadK.T if transpose else hadK
            return hadK, k
    raise ValueError(f"Can't find appropriate Hadamard for size {n}!")


def has_hadamard(n: int) -> bool:
    """Whether :func:`matmul_hadU` has a Hadamard matrix of order ``n``."""
    try:
        get_hadK(n)
    except ValueError:
        return False
    return True


def matmul_hadU(X: torch.Tensor, transpose: bool = False, block: int = 1) -> torch.Tensor:
    """Normalized Walsh-Hadamard transform along the last dim of ``X``.

    ``block`` > 1 transforms runs of so many consecutive features as one, ``H ⊗ I_block``: with the features of
    attention heads side by side and ``block`` the size of a head, it mixes the heads and no features within a head.
    """
    n, rest = divmod(X.shape[-1], block)
    if rest:
        raise ValueError(f"{X.shape[-1]} features are no whole number of blocks of {block}")
    hadK, K = get_hadK(n, transpose)
    if X.numel() == 0:
        return X.clone()
    input = X.clone().reshape(-1, n, block)
    output = input.clone()
    while input.shape[1] > K:
        input = input.view(input.shape[0], input.shape[1] // 2, 2, input.shape[2])
        output = output.view(input.shape)
        output[:, :, 0, :] = input[:, :, 0, :] + input[:, :, 1, :]
        output[:, :, 1, :] = input[:, :, 0, :] - input[:, :, 1, :]
        output = output.view(input.shape[0], input.shape[1], -1)
        (input, output) = (output, input)
    del output
    if K > 1:
        input = hadK.view(1, K, K).to(input) @ input
    return input.view(X.shape) / math.sqrt(n)


def random_hadamard_matrix(size: int, device) -> torch.Tensor:
    Q = torch.randint(low=0, high=2, size=(size,)).to(torch.float64)
    Q = Q * 2 - 1
    Q = torch.diag(Q)
    return matmul_hadU(Q).to(device)


def random_hadamard_signs(R: torch.Tensor) -> Optional[torch.Tensor]:
    """Signs ``s`` with ``R == diag(s) @ H / sqrt(n)`` if ``R`` is a :func:`random_hadamard_matrix`, else ``None``.

    Sizes that are no power of 4 are refused: there ``1 / sqrt(n)`` rounds every product, so
    :func:`times_random_hadamard` could differ from ``X @ R`` in the last bit.
    """
    n = R.shape[0]
    if not is_pow2(n) or n.bit_length() % 2 == 0:
        return None
    signs = R[:, 0].sign()
    return signs if torch.equal(matmul_hadU(torch.diag(signs)), R) else None


def times_random_hadamard(X: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """``X @ R`` for the matrix ``R`` of :func:`random_hadamard_signs`.

    ``H_n`` is the Kronecker product of two ``H_r`` with ``r = sqrt(n)``: two small products take
    ``4 n r`` operations per row instead of ``2 n^2`` (32 times fewer for ``n = 4096``). Every factor
    is 1, -1 or a power of two, so as with the dense product only sums can round. In float64 both
    give the same values for rows of float32 / bfloat16 weights of ordinary spread; for a row whose
    entries span more than about ten orders of magnitude the two may round a sum differently.
    """
    root = math.isqrt(signs.numel())
    H = matmul_hadU(torch.eye(root, dtype=X.dtype, device=X.device)).sign()
    return ((H @ (X * signs).reshape(-1, root, root) @ H) / root).reshape(X.shape)


def hadamard_matrix(size: int, device) -> torch.Tensor:
    Q = torch.eye(size)
    return matmul_hadU(Q).to(device)


def transform_rows(
    x: torch.Tensor, scale: Optional[torch.Tensor] = None, shift: Optional[torch.Tensor] = None, block: int = 1
) -> torch.Tensor:
    """:func:`online_hadamard` as tensor operations, on any device.

    The vLLM accuracy backend loads this file alone and calls it (:mod:`eval.vllm_online_hadamard`): the file imports
    nothing of the package at its top level.
    """
    dtype = x.dtype
    x = x.to(torch.promote_types(dtype, torch.float32))
    if shift is not None:
        x = x - shift.to(x.dtype)
    if scale is not None:
        x = x * scale.to(x.dtype)
    return matmul_hadU(x, block=block).to(dtype)


def online_hadamard(
    x: torch.Tensor, scale: Optional[torch.Tensor] = None, quantizer=None, shift: Optional[torch.Tensor] = None,
    block: int = 1,
) -> torch.Tensor:
    """Runtime Hadamard transform on activations (matches the offline weight rotation).

    ``shift`` is subtracted from the features and ``scale`` multiplies them before the transform, in the same
    float32 pass (float64 inputs are transformed in float64). A ``quantizer`` (:class:`~auto_quant.algorithms.quantization.act.ActQuantizer`)
    then quantizes every row. On CUDA all of it is one kernel launch with the same bits
    (:mod:`auto_quant.kernels.activation_triton`), except for a transform of whole ``block``s (:func:`matmul_hadU`),
    which the kernel does not have.
    """
    from auto_quant.kernels import activation_triton

    if block > 1:
        y = transform_rows(x, scale, shift, block)
        return y if quantizer is None else quantizer.quantize_rows(y)
    options = {} if quantizer is None else quantizer.kernel_options
    if options is None:
        return quantizer.quantize_rows(online_hadamard(x, scale, None, shift))

    def by_tensor_operations(rows: torch.Tensor) -> torch.Tensor:
        rows = transform_rows(rows, scale, shift)
        return rows if quantizer is None else quantizer.quantize_rows(rows)

    y = None
    if activation_triton.usable(x):
        y = activation_triton.process_rows(x, by_tensor_operations, scale=scale, shift=shift, hadamard=True, **options)
    return by_tensor_operations(x) if y is None else y


@torch.no_grad()
def apply_exact_had_to_linear(module, had_dim: int = -1, output: bool = False, R2=None) -> None:
    """Fuse an exact Hadamard (or ``R2``) into a Linear weight (QuaRot)."""
    assert isinstance(module, torch.nn.Linear)
    in_features, out_features = module.in_features, module.out_features
    if had_dim != -1:
        assert is_pow2(had_dim), "Hadamard dimension must be a power of 2!"

    W_ = module.weight.data
    dtype = W_.dtype
    dev = W_.device
    W_ = W_.to(torch.promote_types(dtype, torch.float32))

    if had_dim == -1:
        if output:
            W_ = matmul_hadU(W_.t()).t()
        else:
            W_ = matmul_hadU(W_)
    else:
        hadK = hadamard_matrix(had_dim, W_.device).to(torch.float64)
        if R2 is not None:
            hadK = R2.to(device=W_.device, dtype=torch.float64)
        if output:
            W_ = W_.t()
            transposed_shape = W_.shape
            temp = W_.reshape(-1, transposed_shape[-1] // had_dim, had_dim)
            temp = temp.to(torch.float64) @ hadK
            W_ = temp.reshape(transposed_shape).t()
        else:
            init_shape = W_.shape
            temp = W_.reshape(-1, init_shape[-1] // had_dim, had_dim)
            temp = temp.to(torch.float64) @ hadK
            W_ = temp.reshape(init_shape)
    module.weight.data = W_.to(device=dev, dtype=dtype)
    if output and module.bias is not None:
        # W x + b is rotated as a whole.
        b = module.bias.data.to(torch.promote_types(dtype, torch.float32))
        b = matmul_hadU(b) if had_dim == -1 else (b.reshape(-1, had_dim).to(torch.float64) @ hadK).reshape(-1)
        module.bias.data = b.to(device=dev, dtype=module.bias.dtype)


@torch.no_grad()
def rotate_head_inputs(module, heads: int, R2: Optional[torch.Tensor] = None) -> None:
    """Fuse the cross-head Hadamard, behind ``R2`` if there is one, into the input side of an attention output projection.

    The projection reads the outputs of ``heads`` heads side by side. ``W`` becomes ``W (I ⊗ R2) (H ⊗ I)^T``, rounded to
    its dtype once; the values ``v`` already come as ``(I ⊗ R2)^T v`` (R2 in ``v_proj``), and ``H ⊗ I`` acts on them at
    runtime (:class:`~auto_quant.algorithms.transforms.rotation.online_hadamard.HadamardInput`). For heads of a power-of-two
    size and an R2 without signs, the two together are the full Hadamard matrix that QuaRot fuses into ``o_proj``.
    """
    W = module.weight.data
    size = W.shape[-1] // heads
    rows = W.to(torch.float64)
    if R2 is not None:
        rows = (rows.reshape(-1, heads, size) @ R2.to(rows)).reshape(W.shape)
    module.weight.data = matmul_hadU(rows, block=size).to(W.dtype)
