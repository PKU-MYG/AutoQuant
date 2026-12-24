"""Time and bits of the GPU kernel against the tensor operations it replaces: bench_kernel.py [TOKENS]"""

import os
import statistics
import sys
import time

import torch
import triton

from auto_quant.algorithms.quantization.act import ActQuantizer
from auto_quant.algorithms.transforms.rotation.hadamard import orthonormal_hadamard
from auto_quant.kernels import activation_triton as kernel

os.environ["AQ_ACTIVATION_BACKEND"] = "torch"  # for the reference; the kernel is called directly below
tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
quantizer = ActQuantizer()
quantizer.configure(4, sym=False, clip_ratio=0.9)
#: Name -> subtract means, multiply with scales, transform, levels of the 4-bit quantizer.
STEPS = {
    "H": (False, False, True, 0),
    "H s (x - m)": (True, True, True, 0),
    "A4": (False, False, False, 15),
    "A4 H s (x - m)": (True, True, True, 15),
}


def tensor_operations(x, mean, scale, hadamard, levels):
    if hadamard:
        y = x.float() if mean is None else x.float() - mean
        x = orthonormal_hadamard(y if scale is None else y * scale).to(x.dtype)
    return quantizer.quantize_rows(x) if levels else x


def milliseconds(run, turns):
    """Median and best of some turns; the one before them, which may compile, is not counted."""
    spent = []
    for _ in range(turns + 1):
        torch.cuda.synchronize()
        started = time.perf_counter()
        run()
        torch.cuda.synchronize()
        spent.append(1e3 * (time.perf_counter() - started))
    return f"{statistics.median(spent[1:]):.3f} / {min(spent[1:]):.3f}"


print(f"torch {torch.__version__}, triton {triton.__version__}, {torch.cuda.get_device_name(0)}")
print("| Rows x features | Steps | Kernel, ms (median / best) | Tensor operations, ms | Same bits |\n|---|---|---:|---:|---|")
torch.manual_seed(0)
for rows, n in ((8 * tokens, 512), (tokens, 2048), (tokens, 4096), (1, 2048)):
    x = (torch.randn(rows, n, device="cuda") * torch.exp(torch.randn(n, device="cuda"))).to(torch.bfloat16)
    x[rows // 2, 7] = 900  # an outlier, and a row of zeros where there is more than one
    if rows > 1:
        x[rows // 3] = 0
    means, scales = 0.1 * torch.randn(n, device="cuda"), torch.exp(0.3 * torch.randn(n, device="cuda"))
    for name, (shifted, scaled, hadamard, levels) in STEPS.items():
        vectors = means if shifted else None, scales if scaled else None

        def launch():
            return kernel._launch(x, *vectors, hadamard, levels, 0.9)

        def replaced():
            return tensor_operations(x, *vectors, hadamard, levels)

        same = torch.equal(
            launch(), torch.cat([tensor_operations(part, *vectors, hadamard, levels) for part in x.split(4096)])
        )
        print(
            f"| {rows} x {n} | `{name}` | {milliseconds(launch, 60)} | {milliseconds(replaced, 15)} | {'yes' if same else 'NO'} |",
            flush=True,
        )
