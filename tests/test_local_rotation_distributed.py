"""Qwen4 with the default rotation on two ranks.

The transforms are chosen, checked and measured once, the statistics of the two shards are merged, and the
experts are solved on both ranks: transforms, weights and grids are those of a single process, bit for bit.
"""
from __future__ import annotations

import os
import tempfile

import pytest
import torch
import torch.multiprocessing as mp

from auto_quant.calibration import driver
from test_local_rotation import IDS, METHODS, _config, _load, _official, source  # noqa: F401 (source is a fixture)


def _quantized(path, method, a_bits, expert_parallel="false"):
    """Weights after an in-memory run (its linears wrapped by their transforms), the transforms, and the scheme that was chosen.

    One thread: how a matrix product is split among threads decides how it rounds (5 threads give other codes here than 1, 2, 3, 4 or 6).
    """
    run, fields = METHODS[method]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model, chosen, real = _load(path, torch.bfloat16), [], driver._exact_rotation_scheme
    driver._exact_rotation_scheme = lambda *args, **kwargs: chosen.append(real(*args, **kwargs)) or chosen[-1]
    try:
        run(model, _config(a_bits=a_bits, **fields), list(IDS.split(1)), device="cpu", seqlen=IDS.shape[1], expert_parallel_solve=expert_parallel)
    finally:
        driver._exact_rotation_scheme = real
        torch.set_num_threads(threads)
    return {"scheme": chosen, "transforms": model._local_rotation.digest(), "state": {name: value.detach().clone() for name, value in model.state_dict().items()}}


def _worker(rank, init_file, out_dir, path, method, a_bits):
    import torch.distributed as dist

    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    try:
        torch.save(_quantized(path, method, a_bits, "true"), os.path.join(out_dir, f"rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("method,a_bits", [("rtn", 16), ("rtn+requant", 4), ("gptq+requant", 16), ("gptaq+requant", 4)])
def test_two_ranks_reproduce_the_single_process_run(source, method, a_bits):  # noqa: F811
    _official()
    with tempfile.TemporaryDirectory() as out_dir:
        mp.spawn(_worker, args=(os.path.join(out_dir, "init"), out_dir, source, method, a_bits), nprocs=2, join=True)
        ranks = [torch.load(os.path.join(out_dir, f"rank{rank}.pt"), weights_only=False) for rank in range(2)]
    single, original = _quantized(source, method, a_bits), _load(source, torch.bfloat16).state_dict()
    assert ranks[0]["scheme"] == ranks[1]["scheme"] == single["scheme"] == ["local"]
    for rank in ranks:
        assert rank["transforms"] == single["transforms"] and rank["state"].keys() == single["state"].keys()
        for name, value in single["state"].items():
            assert torch.equal(rank["state"][name], value), name
    # The quantized linears have moved into their wrappers; everything else is untouched.
    wrapped = {name for name in single["state"] if name not in original}
    assert len(wrapped) == 129 and all(name.endswith("_proj.module.weight") or ".in_proj_" in name for name in wrapped)
    assert all(torch.equal(single["state"][name], original[name]) for name in single["state"] if name in original)
