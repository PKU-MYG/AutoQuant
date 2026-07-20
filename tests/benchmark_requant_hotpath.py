"""Small ReQuant synchronization benchmark; no model download required."""

from __future__ import annotations

import statistics
import time
from typing import NamedTuple

import torch
import torch.nn as nn

from auto_quant.calibration.driver import _fp_cache_names
from auto_quant.kernels.requant import (
    FPInputsCache,
    ReQuantConfig,
    requant_from_config,
)
from test_requant_performance_paths import _requant_inputs


_MIB = 1024**2
_REPEAT_COUNT = 3
_PROJECTION_NAMES = ("gate_proj", "up_proj", "down_proj")
_MIN_QUANTIZED_VALUE = -8
_MAX_QUANTIZED_VALUE = 7


class _CacheMeasurement(NamedTuple):
    elapsed_seconds: float
    hook_count: int
    cached_bytes: int


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _run_requant_once(inputs, config, device):
    W_orig, Q, W_int, scale, zero, H = (
        tensor.to(device=device, copy=True) for tensor in inputs
    )
    _synchronize(device)
    started = time.perf_counter()
    result = requant_from_config(
        W_orig,
        Q,
        W_int,
        scale,
        zero,
        H,
        None,
        _MIN_QUANTIZED_VALUE,
        _MAX_QUANTIZED_VALUE,
        config,
    )
    _synchronize(device)
    return result, time.perf_counter() - started


def _run_requant_repeated(inputs, config, device, repeats=_REPEAT_COUNT):
    elapsed_samples = []
    result = None
    for _ in range(repeats):
        result, elapsed = _run_requant_once(inputs, config, device)
        elapsed_samples.append(elapsed)
    return result, statistics.median(elapsed_samples)


def _assert_exact_parity(optimized, compatibility) -> None:
    optimized_weights, optimized_integers, optimized_updates = optimized
    compatibility_weights, compatibility_integers, compatibility_updates = (
        compatibility
    )
    assert torch.equal(optimized_weights, compatibility_weights)
    assert torch.equal(optimized_integers, compatibility_integers)
    assert optimized_updates == compatibility_updates


def _benchmark_fp_cache(device: torch.device, experts: int = 16):
    routed = [
        f"mlp.experts.{expert}.{proj}"
        for expert in range(experts)
        for proj in _PROJECTION_NAMES
    ]
    shared = [
        f"mlp.shared_expert.{proj}"
        for proj in _PROJECTION_NAMES
    ]
    all_names = routed + shared
    sequential = [[name] for name in all_names]
    modules = {
        name: nn.Linear(64, 64, bias=False, device=device)
        for name in all_names
    }
    x = torch.randn(256, 64, device=device)

    @torch.no_grad()
    def measure(names):
        cache = FPInputsCache(sequential, device="cpu", names=names)
        cache.add_hook(modules)
        hook_count = len(cache.handles)
        try:
            _synchronize(device)
            started = time.perf_counter()
            for module in modules.values():
                module(x)
            _synchronize(device)
            elapsed = time.perf_counter() - started
            cached_bytes = sum(
                tensor.numel() * tensor.element_size()
                for entries in cache.fp_cache.values()
                for tensor in entries
            )
            return _CacheMeasurement(elapsed, hook_count, cached_bytes)
        finally:
            cache.clear_hook()
            cache.clear_cache()

    full = measure(all_names)
    filtered = measure(_fp_cache_names(sequential))
    print(
        f"fp_cache experts={experts} full_hooks={full.hook_count} "
        f"filtered_hooks={filtered.hook_count} "
        f"full_cache={full.cached_bytes / _MIB:.1f}MiB "
        f"filtered_cache={filtered.cached_bytes / _MIB:.1f}MiB "
        f"full={full.elapsed_seconds:.4f}s "
        f"filtered={filtered.elapsed_seconds:.4f}s"
    )


def _benchmark_requant(device: torch.device) -> None:
    inputs = _requant_inputs(rows=128, cols=512)
    optimized_config = ReQuantConfig(
        num_sweeps=2,
        num_candidates=2,
        min_gain_eps=0.2,
        early_stop_consecutive_cols=0,
    )
    compatibility_config = ReQuantConfig(
        num_sweeps=2,
        num_candidates=2,
        min_gain_eps=0.2,
        early_stop_consecutive_cols=inputs[1].shape[1] + 1,
    )

    # Warm both control-flow paths before timing to avoid first-run kernel costs.
    _run_requant_once(inputs, optimized_config, device)
    _run_requant_once(inputs, compatibility_config, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    compatibility, compatibility_seconds = _run_requant_repeated(
        inputs, compatibility_config, device
    )
    optimized, optimized_seconds = _run_requant_repeated(
        inputs, optimized_config, device
    )
    _assert_exact_parity(optimized, compatibility)

    peak_mib = (
        torch.cuda.max_memory_allocated(device) / _MIB
        if device.type == "cuda"
        else 0.0
    )
    speedup = compatibility_seconds / optimized_seconds
    print(
        f"device={device} compatibility={compatibility_seconds:.4f}s "
        f"optimized={optimized_seconds:.4f}s speedup={speedup:.2f}x "
        f"peak_cuda={peak_mib:.1f}MiB parity=exact"
    )


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    _benchmark_requant(device)
    _benchmark_fp_cache(device)


if __name__ == "__main__":
    main()
