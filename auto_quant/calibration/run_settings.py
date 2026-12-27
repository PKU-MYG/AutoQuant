"""What a run does, by name, for its log and ``run_summary.json``."""
from __future__ import annotations

from typing import Any

from auto_quant.config import ReQuantReferenceScope, resolve_requant_policy


def _state(on: Any) -> str:
    return "enabled" if on else "disabled"


def _rotation_settings(rotation, k_bits: int) -> dict[str, str]:
    if rotation is None or not rotation.enabled:
        return {"Rotation": "none"}
    applied = rotation.applied or {}
    r3 = _state(rotation.qk_hadamard) if k_bits < 16 else f"inactive (K{k_bits})"
    if applied.get("scheme") == "local":
        return {"Rotation": f"QuaRot, around the quantized linears (sites: {rotation.local_sites})", "R3": r3}
    if str(rotation.mode) == "spinquant":
        r4 = rotation.spinquant_r4 or rotation.online_compensation
        return {
            "Rotation": "SpinQuant", "R1": _state(rotation.spinquant_r1), "R2": _state(rotation.spinquant_r2),
            "R3": _state(rotation.spinquant_r3), "R4": _state(r4),
        }
    r1 = _state(applied.get("r1", True)) + (" (lm_head gets a weight of its own)" if applied.get("untied_head") else "")
    return {
        "Rotation": "QuaRot", "R1": r1, "R2": _state(applied.get("r2", rotation.rotate_attention)), "R3": r3,
        "R4": _state(rotation.online_compensation), "Cross-head Hadamard": _state(rotation.mixes_heads),
    }


def effective_settings(config) -> dict[str, str]:
    """The settings of a run with ``config`` that are in force.

    ``config`` as the driver executes it: behind the check of the rotation it no longer has what the model does not get.
    """
    policy = resolve_requant_policy(config)
    if policy.a_bits < 16:
        activations = f"A{policy.a_bits}" + ("" if policy.calib_act_quant or not policy.enabled else " (at evaluation only)")
    else:
        activations = "A16"
    group_size = int(getattr(config, "group_size", -1))
    keys = f"K{policy.k_bits}" if policy.k_bits < 16 else ""
    out = {
        "Quantization": policy.algorithm.upper() + (f" (alpha {policy.alpha:g})" if policy.alpha is not None else ""),
        "Weight precision": f"W{config.bits}{activations}{keys}",
        "Group size": str(group_size) if group_size > 0 else "one group per output channel",
        **_rotation_settings(getattr(config, "rotation", None), policy.k_bits),
        "Clip-scale search": _state(getattr(config, "clip_scale_search", True)),
        "ReQuant": _state(policy.enabled),
    }
    if not policy.enabled:
        return out
    out["Solver"] = str(getattr(config.requant, "strategy", "cyclic"))
    if policy.paired:
        # This scope compensates nothing but the incoming stream error, by ``compensation``.
        stream_only = policy.reference_scope == ReQuantReferenceScope.writers_stream.value
        beta = policy.compensation if policy.residual_compensation is None else policy.residual_compensation
        out["Input mismatch compensation (alpha)"] = "none" if stream_only else f"{float(policy.compensation):g}"
        out["Residual mismatch compensation (beta)"] = f"{float(beta):g}" if policy.residual_targets else "none"
        out["Token mask"] = policy.token_mask
        if policy.masks_tokens:
            out["Token mask ratio"] = f"{float(policy.token_mask_ratio):g}"
    else:
        out["Mismatch compensation"] = "none (local reconstruction only)"
    qk = getattr(config.requant, "qk", None)
    if qk is not None and str(qk.mode) != "independent":
        out["Joint Q/K refinement"] = str(qk.objective)
    if policy.experimental():
        out["Experimental"] = ", ".join(f"{key}={value}" for key, value in policy.experimental().items())
    return out
