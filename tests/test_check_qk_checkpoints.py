"""scripts/check_qk_checkpoints.py on tiny refined checkpoints (CPU)."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil

from safetensors.torch import load_file, save_file

import auto_quant.calibration.qk_refinement as qkr
from tests.test_qk_refinement_runner import _ptq_checkpoint, calibration  # noqa: F401  (fixture)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _checker():
    spec = importlib.util.spec_from_file_location("check_qk_checkpoints",
                                                  os.path.join(ROOT, "scripts", "check_qk_checkpoints.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _refine(fp, ptq, out, scoring):
    settings = qkr.QKRefineSettings(mode="alternating", rounds=1, nsamples=4, seqlen=16, scoring=scoring)
    qkr.refine_checkpoint(str(fp), str(ptq), str(out), settings, "cpu", log=lambda _: None)
    return out


def _edit(src, dst, key_suffix, change):
    """Copy checkpoint ``src`` to ``dst`` with ``change`` applied to the first tensor named ``*key_suffix``."""
    shutil.copytree(src, dst)
    (path,) = [os.path.join(dst, f) for f in os.listdir(dst) if f.endswith(".safetensors")]
    tensors = load_file(path)
    key = next(k for k in sorted(tensors) if k.endswith(key_suffix))
    tensors[key] = change(tensors[key].clone())
    save_file(tensors, path, metadata={"format": "pt"})
    return dst


def test_checker_passes_refinements_and_counts_differences(tmp_path, calibration, capsys):  # noqa: F811
    check = _checker()
    fp, ptq, _ = _ptq_checkpoint(tmp_path, bits=4)
    cached = _refine(fp, ptq, tmp_path / "cached", None)
    direct = _refine(fp, ptq, tmp_path / "direct", "direct")
    output = tmp_path / "check.json"
    assert check.main([str(ptq), str(cached), str(direct), "--max-differing-fraction", "0",
                       "--output", str(output)]) == 0  # FP64-equivalent tiny problem: identical decisions
    report = json.loads(output.read_text())
    assert report["passed"] and not report["problems"]
    r = report["refined"][str(cached)]
    assert r["qk_codes_changed"]["q"] + r["qk_codes_changed"]["k"] > 0
    assert not r["non_qk_changed"] and not r["off_grid"] and r["quantizers_identical"]
    assert r["non_qk_tensors"] > 0 and r["qk_tensors"] == 4
    assert report["pairs"][f"{cached} vs {direct}"]["differing_codes"] == 0
    assert "PASS" in capsys.readouterr().out


def test_checker_rejects_non_qk_changes_off_grid_codes_and_divergent_runs(tmp_path, calibration):  # noqa: F811
    check = _checker()
    fp, ptq, quantizers = _ptq_checkpoint(tmp_path, bits=4)
    refined = _refine(fp, ptq, tmp_path / "refined", None)

    mlp = _edit(refined, tmp_path / "mlp", "mlp.down_proj.weight", lambda w: w + 1e-3)
    result = check.check(str(ptq), [str(mlp)])
    assert not result["passed"] and any("non_qk_changed" in p for p in result["problems"])

    off = _edit(refined, tmp_path / "off", "self_attn.q_proj.weight", lambda w: w + 1e-4)
    result = check.check(str(ptq), [str(off)])
    assert not result["passed"] and any("off_grid" in p for p in result["problems"])

    def one_step(w):  # move one q code by one grid step: still on the grid, but a different run
        key = next(k for k in sorted(quantizers) if k.endswith("self_attn.q_proj"))
        scale, _ = quantizers[key].expanded_params(w.shape[1])
        w[0, 0] += scale[0, 0].to(w.dtype)
        return w

    moved = _edit(refined, tmp_path / "moved", "self_attn.q_proj.weight", one_step)
    assert check.check(str(ptq), [str(refined), str(moved)])["passed"]  # report only by default
    result = check.check(str(ptq), [str(refined), str(moved)], max_differing_fraction=0)
    assert not result["passed"] and result["pairs"][f"{refined} vs {moved}"]["differing_codes"] == 1

    os.remove(tmp_path / "refined" / "quantizers.pt")
    result = check.check(str(ptq), [str(refined)])
    assert not result["passed"] and any("quantizers.pt" in p for p in result["problems"])
