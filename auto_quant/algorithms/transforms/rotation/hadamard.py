# Walsh-Hadamard transform utilities.
# Based on QuaRot (https://github.com/spcl/QuaRot). The transform here is the
# pure-torch ``matmul_hadU`` path (no fast_hadamard_transform CUDA dependency)
# used for BOTH the offline weight rotation and the online runtime rotation, so
# the two always cancel exactly regardless of device.

import math
from pathlib import Path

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


def matmul_hadU(X: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    """Normalized Walsh-Hadamard transform along the last dim of ``X``."""
    n = X.shape[-1]
    hadK, K = get_hadK(n, transpose)
    input = X.clone().view(-1, n, 1)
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
    return input.view(X.shape) / torch.tensor(n).sqrt()


def random_hadamard_matrix(size: int, device) -> torch.Tensor:
    Q = torch.randint(low=0, high=2, size=(size,)).to(torch.float64)
    Q = Q * 2 - 1
    Q = torch.diag(Q)
    return matmul_hadU(Q).to(device)


def hadamard_matrix(size: int, device) -> torch.Tensor:
    Q = torch.eye(size)
    return matmul_hadU(Q).to(device)


def online_hadamard(x: torch.Tensor, *, fp32: bool = True) -> torch.Tensor:
    """Runtime Hadamard transform on activations (matches the offline weight rotation)."""
    dtype = x.dtype
    if fp32:
        return matmul_hadU(x.float()).to(dtype)
    return matmul_hadU(x).to(dtype)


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
    W_ = W_.float()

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
