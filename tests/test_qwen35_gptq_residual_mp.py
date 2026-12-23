"""Verification suite for Qwen3.5-35B-A3B hybrid-attention GatedMoE ReQuant:
1. Exact FP64 Phase-2 statistics parity for GPTQ/GPTAQ residual-aware ReQuant & Mismatch
   on gated parallel shared_expert.down_proj + linear_attn.out_proj + self_attn.o_proj.
2. Post-routed-expert ordering verification (shared_expert.down_proj sees committed Z_hat).
3. 1-rank vs 2-rank distributed parity (CPU Gloo & CUDA NCCL) across RTN/GPTQ/GPTAQ arms.
4. Qwen3.5 QuaRot rotation tests.
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for p in (str(REPO_ROOT), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import _dependency_models as dm
import _residual_models as rm
from auto_quant import GPTAQConfig, GPTQConfig, RTNConfig
from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.calibration import driver as drv
from auto_quant.config import ReQuantHParams


def _batches(seed: int = 17, n: int = 4, seqlen: int = 16, vocab: int = dm.VOCAB):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (2, seqlen), generator=g) for _ in range(n)]


def _make_cfg(algorithm: str, *, mismatch: str = "paired", token_weight: str = "none",
              reference_scope: str = "default", compensation: float = 0.5, use_requant: bool = True):
    rq = ReQuantHParams(
        num_sweeps=2,
        num_candidates=2,
        strategy="parallel_greedy",
        threshold="exact",
        min_gain_eps=0.2,
        lambda_anchor=0.0,
        mismatch=mismatch,
        token_weight=token_weight,
        reference_scope=reference_scope,
        compensation=compensation,
    )
    common = dict(
        bits=3,
        sym=True,
        group_size=16,
        clip_scale_search=False,
        rotation=RotationConfig(enabled=False),
        use_requant=use_requant,
        requant=rq,
    )
    if algorithm == "rtn":
        return RTNConfig(**common)
    if algorithm == "gptq":
        return GPTQConfig(block_size=16, damp_percent=0.01, act_order=False, **common)
    if algorithm == "gptaq":
        return GPTAQConfig(block_size=16, damp_percent=0.01, alpha=0.25, act_order=False, **common)
    raise ValueError(algorithm)


def test_gptq_gptaq_gated_moe_residual_exact_fp64():
    """Verify gated+parallel shared_expert.down_proj & linear/full attn writers in GPTQ/GPTAQ."""
    batches = _batches(seed=19, n=4, seqlen=16, vocab=dm.VOCAB)
    for algorithm in ("gptq", "gptaq"):
        for token_weight in ("none", "mismatch"):
            orig = rm.build_native_model(
                layer_types=("linear_attention", "full_attention"),
                mlp="moe",
                d=32, h=16, n_exp=4, top_k=2,
                seed=11,
            )
            model = copy.deepcopy(orig)
            captured = {}
            solve_order = {0: [], 1: []}

            real_exec = drv._execute_requant_jobs
            real_solve_serial = drv._solve_serial_group
            real_solve_exp = drv._solve_expert_stage

            def spy_serial(session, policy, block, names):
                solve_order[block.index].append(tuple(names))
                return real_solve_serial(session, policy, block, names)

            def spy_exp(session, policy, block, groups):
                solve_order[block.index].append(("EXPERTS", len(groups)))
                return real_solve_exp(session, policy, block, groups)

            layer_ref = [0]
            real_qblock = drv._quantize_gptq_block
            def spy_qblock(session, policy, block):
                layer_ref[0] = block.index
                return real_qblock(session, policy, block)

            def spy_exec(jobs, **kwargs):
                for j in jobs:
                    captured[(layer_ref[0], j.name)] = {
                        "H": j.H_orig.detach().double().clone(),
                        "cross": None if j.cross is None else j.cross.detach().double().clone(),
                        "energy": None if j.row_energy is None else j.row_energy.detach().double().clone(),
                    }
                return real_exec(jobs, **kwargs)

            old_arm = os.environ.get("AQ_ABLATION_ARM")
            os.environ["AQ_ABLATION_ARM"] = "UR"
            drv._execute_requant_jobs = spy_exec
            drv._solve_serial_group = spy_serial
            drv._solve_expert_stage = spy_exp
            drv._quantize_gptq_block = spy_qblock
            try:
                cfg = _make_cfg(algorithm, mismatch="paired", token_weight=token_weight)
                drv.run_gptq_family(model, cfg, batches, device="cpu", seqlen=16)
            finally:
                drv._execute_requant_jobs = real_exec
                drv._solve_serial_group = real_solve_serial
                drv._solve_expert_stage = real_solve_exp
                drv._quantize_gptq_block = real_qblock
                if old_arm is None:
                    os.environ.pop("AQ_ABLATION_ARM", None)
                else:
                    os.environ["AQ_ABLATION_ARM"] = old_arm

            # 1. Verify shared_expert.down_proj solved strictly AFTER routed experts on every layer
            for lidx in (0, 1):
                order = solve_order[lidx]
                exp_positions = [i for i, x in enumerate(order) if x[0] == "EXPERTS"]
                se_pos = [i for i, x in enumerate(order) if x == ("mlp.shared_expert.down_proj",)]
                assert len(exp_positions) == 2 and len(se_pos) == 1, f"unexpected order L{lidx}: {order}"
                assert se_pos[0] > max(exp_positions), (
                    f"L{lidx}: shared_expert.down_proj solved BEFORE routed experts! order={order}"
                )

            # 2. Independent FP64 ground truth on the committed model inputs & states
            s_inputs = dm.linear_inputs(model, batches)
            s_states = rm.residual_states(model, batches)
            t_states = rm.residual_states(orig, batches)
            orig_weights = {
                (lidx, name): mod.weight.detach().double()
                for lidx, blk in enumerate(orig.model.layers)
                for name, mod in blk.named_modules()
                if isinstance(mod, torch.nn.Linear)
            }
            sites = rm.expected_sites(orig)
            for lidx, smap in sites.items():
                for name, kind in smap.items():
                    stats = captured[(lidx, name)]
                    assert stats["cross"] is not None, f"Missing residual cross on L{lidx} {name}"
                    W = orig_weights[(lidx, name)]
                    D_raw = s_inputs[(lidx, name)]  # [N, in]
                    n = D_raw.shape[0]
                    if kind == "attention":
                        D = D_raw
                        T = t_states[lidx]["r"] - s_states[lidx]["h"]
                        ref_end = t_states[lidx]["r"]
                    else:
                        assert kind == "shared_expert"
                        g = s_states[lidx]["g"]  # [N, 1]
                        D = D_raw * g
                        T = t_states[lidx]["y"] - s_states[lidx]["r"] - s_states[lidx]["Z"]
                        ref_end = t_states[lidx]["y"]
                    M = T - D @ W.t()
                    if token_weight == "mismatch":
                        b = float(ref_end.square().mean(dim=-1).median())
                        m2 = M.square().mean(dim=-1)
                        omega = b / (b + m2)
                    else:
                        omega = torch.ones(n, dtype=torch.float64)
                    H_ref = (2.0 / n) * (D * omega[:, None]).t() @ D
                    C_ref = (2.0 / n) * (M * omega[:, None]).t() @ D
                    E_ref = (2.0 / n) * (M.square() * omega[:, None]).sum(dim=0)
                    err_H = dm.relative_error(stats["H"], H_ref)
                    err_C = dm.relative_error(stats["cross"], C_ref)
                    err_E = dm.relative_error(stats["energy"], E_ref)
                    assert err_H < 1e-4, f"{algorithm}/{token_weight} L{lidx} {name} err_H={err_H}"
                    assert err_C < 1e-4, f"{algorithm}/{token_weight} L{lidx} {name} err_C={err_C}"
                    assert err_E < 1e-4, f"{algorithm}/{token_weight} L{lidx} {name} err_E={err_E}"
            print(f"[PASS] exact FP64 GatedMoE residual stats: {algorithm} token_weight={token_weight}")


def _mp_worker(rank, world, init_file, out_path, backend, algorithm, kwargs, arm, device_ids):
    if backend == "nccl":
        torch.cuda.set_device(device_ids[rank])
        dev = f"cuda:{device_ids[rank]}"
    else:
        dev = "cpu"
    dist.init_process_group(backend=backend, init_method=f"file://{init_file}", rank=rank, world_size=world)
    old_arm = os.environ.get("AQ_ABLATION_ARM")
    if arm:
        os.environ["AQ_ABLATION_ARM"] = arm
    else:
        os.environ.pop("AQ_ABLATION_ARM", None)
    try:
        model = rm.build_native_model(
            layer_types=("linear_attention", "full_attention"),
            mlp="moe",
            d=32, h=16, n_exp=4, top_k=2,
            seed=23,
        )
        batches = _batches(seed=29, n=4, seqlen=16, vocab=dm.VOCAB)
        cfg = _make_cfg(algorithm, **kwargs)
        if algorithm == "rtn":
            drv.run_rtn(model, cfg, batches, device=dev, seqlen=16, expert_parallel_solve="true")
        else:
            drv.run_gptq_family(model, cfg, batches, device=dev, seqlen=16, expert_parallel_solve="true")
        if rank == 0:
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(state, out_path)
    finally:
        if old_arm is None:
            os.environ.pop("AQ_ABLATION_ARM", None)
        else:
            os.environ["AQ_ABLATION_ARM"] = old_arm
        dist.destroy_process_group()


def test_single_vs_two_rank_parity(backend: str = "nccl"):
    cases = [
        ("rtn", dict(mismatch="paired", token_weight="none"), ""),
        ("rtn", dict(mismatch="paired", token_weight="mismatch"), ""),
        ("rtn", dict(mismatch="paired", token_weight="none"), "U"),
        ("rtn", dict(mismatch="paired", token_weight="none", reference_scope="writers_stream", compensation=0.25), ""),
        ("gptq", dict(mismatch="paired", token_weight="none"), "UR"),
        ("gptq", dict(mismatch="paired", token_weight="mismatch"), "UR"),
        ("gptaq", dict(mismatch="paired", token_weight="none"), "UR"),
        ("gptaq", dict(mismatch="paired", token_weight="mismatch"), "UR"),
    ]
    device_ids = [0, 1] if backend == "nccl" else [0, 0]
    dev0 = "cuda:0" if backend == "nccl" else "cpu"
    for algorithm, kwargs, arm in cases:
        old_arm = os.environ.get("AQ_ABLATION_ARM")
        if arm:
            os.environ["AQ_ABLATION_ARM"] = arm
        else:
            os.environ.pop("AQ_ABLATION_ARM", None)
        try:
            ref_model = rm.build_native_model(
                layer_types=("linear_attention", "full_attention"),
                mlp="moe",
                d=32, h=16, n_exp=4, top_k=2,
                seed=23,
            )
            batches = _batches(seed=29, n=4, seqlen=16, vocab=dm.VOCAB)
            cfg = _make_cfg(algorithm, **kwargs)
            if algorithm == "rtn":
                drv.run_rtn(ref_model, cfg, batches, device=dev0, seqlen=16)
            else:
                drv.run_gptq_family(ref_model, cfg, batches, device=dev0, seqlen=16)
            ref_state = {k: v.detach().cpu() for k, v in ref_model.state_dict().items()}
        finally:
            if old_arm is None:
                os.environ.pop("AQ_ABLATION_ARM", None)
            else:
                os.environ["AQ_ABLATION_ARM"] = old_arm

        with tempfile.TemporaryDirectory() as td:
            init_file = str(Path(td) / "dist_init")
            out_path = str(Path(td) / "rank0.pt")
            mp.spawn(
                _mp_worker,
                args=(2, init_file, out_path, backend, algorithm, kwargs, arm, device_ids),
                nprocs=2,
                join=True,
            )
            mp_state = torch.load(out_path, map_location="cpu", weights_only=False)

        max_diff = 0.0
        n_diff_tensors = 0
        for k, v0 in ref_state.items():
            v1 = mp_state[k]
            d = float((v0.float() - v1.float()).abs().max())
            if d > 0:
                n_diff_tensors += 1
            max_diff = max(max_diff, d)
        assert max_diff < 1e-4, f"1-rank vs 2-rank ({backend}) mismatch for {algorithm} {kwargs} arm={arm}: max_diff={max_diff}"
        print(f"[PASS] 1-rank vs 2-rank ({backend}) parity: {algorithm:5s} arm={arm or '-':2s} tw={kwargs.get('token_weight','none'):8s} scope={kwargs.get('reference_scope','default'):14s} max_diff={max_diff:.3e} diff_tensors={n_diff_tensors}")


def test_existing_qwen35_rotation():
    import test_qwen35_rotation as tqr
    tqr.test_analyzer_qwen35_layout()
    tqr.test_qwen35_rotation_output_preserving()
    tqr.test_qwen35_streaming_rotation_output_preserving()
    print("[PASS] existing test_qwen35_rotation (layout + rotation + streaming rotation)")


if __name__ == "__main__":
    test_existing_qwen35_rotation()
    test_gptq_gptaq_gated_moe_residual_exact_fp64()
    test_single_vs_two_rank_parity("gloo")
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        test_single_vs_two_rank_parity("nccl")
    print("ALL QWEN3.5 RESIDUAL & MULTI-GPU PARITY TESTS PASSED!")
