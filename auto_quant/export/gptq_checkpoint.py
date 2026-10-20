"""Export a fake-quant AutoQuant checkpoint to a GPTQ checkpoint that vLLM serves with Marlin.

Input: an AutoQuant output directory holding the fake-quant HF safetensors (weights already
equal ``q * scale``) plus ``quantizers.pt``; weight-only, symmetric 4-bit, per-output-channel,
not rotated (vLLM has no online Hadamard). Every quantized linear ``X.weight [N, K]`` becomes
the GPTQ (``checkpoint_format: gptq``, ``desc_act: false``, ``group_size: -1``) tensors

* ``X.qweight``: ``int32 [K // 8, N]``, nibble ``j`` of row ``i`` = code of input ``8i + j``,
  code ``u = q + 8``;
* ``X.scales``: ``[1, N]`` per-output-channel scale (``scale_dtype``; bf16 by default because
  vLLM casts scales to the bf16 activation dtype, so fp16 would round twice);
* ``X.qzeros``: ``int32 [1, N // 8]``, every nibble 7 (GPTQ v1 stores ``zero - 1``; ignored by
  vLLM for symmetric weights but required to be present).

Fused MoE experts (``<p>.experts.gate_up_proj [E, 2I, H]`` / ``down_proj [E, H, I]``) are split
into per-expert ``<p>.experts.{e}.{gate,up,down}_proj.*`` as in Qwen's GPTQ-Int4 releases.
Everything else (embeddings, norms, router, conv1d, lm_head, vision tower) is copied unchanged,
and ``quantization_config`` is added to ``config.json``.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open

from auto_quant.export.int4_checkpoint import (
    _COPY_SUFFIXES,
    _SKIP_FILES,
    ExportStats,
    _hf_block_prefix,
    _index_quantizers,
    _quant_codes,
    _scale_vec,
    _ShardWriter,
)

logger = logging.getLogger("auto_quant")

FORMAT_NAME = "autoquant-gptq-v1"
METADATA_FILE = "autoquant_gptq.json"
PACK = 8


def pack_gptq_int4(codes: torch.Tensor) -> torch.Tensor:
    """``uint8 [N, K]`` codes in ``[0, 15]`` -> GPTQ ``int32 [K // 8, N]``."""
    n, k = codes.shape
    if k % PACK:
        raise ValueError(f"input dim {k} is not a multiple of {PACK}")
    c = codes.t().reshape(k // PACK, PACK, n).to(torch.int64)
    shifts = (torch.arange(PACK, device=codes.device, dtype=torch.int64) * 4).view(1, PACK, 1)
    packed = (c << shifts).sum(dim=1)
    return torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)


def unpack_gptq_int4(qweight: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`pack_gptq_int4`: ``int32 [K // 8, N]`` -> ``uint8 [N, K]``."""
    k8, n = qweight.shape
    shifts = (torch.arange(PACK, device=qweight.device, dtype=torch.int32) * 4).view(1, PACK, 1)
    codes = (qweight.unsqueeze(1) >> shifts) & 0xF
    return codes.reshape(k8 * PACK, n).t().to(torch.uint8).contiguous()


def _sym_qzeros(n: int) -> torch.Tensor:
    if n % PACK:
        raise ValueError(f"output dim {n} is not a multiple of {PACK}")
    return torch.full((1, n // PACK), 0x77777777, dtype=torch.int32)


def _check_supported(src_dir: Path) -> None:
    cfg_path = src_dir / "config.yaml"
    if not cfg_path.exists():
        return
    import yaml

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    quant = cfg.get("quant") or {}
    if (quant.get("rotation") or {}).get("enabled"):
        raise NotImplementedError(
            f"{src_dir} is rotated; vLLM cannot apply the online Hadamard / rotation hooks, "
            "so only non-rotated checkpoints can be exported to GPTQ"
        )
    a_bits = int(quant.get("a_bits", 16) or 16)
    if a_bits < 16:
        raise NotImplementedError(f"{src_dir} quantizes activations (a_bits={a_bits}); GPTQ is weight-only")


@torch.no_grad()
def export_gptq_checkpoint(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    drop_prefixes: tuple[str, ...] = ("mtp.",),
    device: str | torch.device = "cpu",
    scale_dtype: torch.dtype = torch.bfloat16,
    max_shard_gb: float = 5.0,
    strict: bool = True,
) -> dict:
    """Write the GPTQ form of the fake-quant checkpoint in ``src_dir`` to ``out_dir``.

    ``strict`` raises if any recovered code does not reproduce the fake-quant bf16 weight.
    """
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    _check_supported(src_dir)
    index_path = src_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"{index_path} not found (run the quantization export first)")
    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    quantizers = torch.load(src_dir / "quantizers.pt", map_location="cpu", weights_only=False)
    if not all(bool(q.sym) for q in quantizers.values()):
        raise NotImplementedError("GPTQ export supports symmetric quantizers only")
    dense_q, expert_q = _index_quantizers(quantizers, _hf_block_prefix(weight_map))
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = _ShardWriter(out_dir, int(max_shard_gb * (1 << 30)))
    stats = ExportStats()
    dev = torch.device(device)
    seen_dense: set[str] = set()
    seen_experts: set[str] = set()
    t0 = time.perf_counter()

    def add_linear(base: str, w: torch.Tensor, scale: torch.Tensor, qz, name: str) -> None:
        codes, _ = _quant_codes(w, scale, qz, stats, name)
        writer.add(base + ".qweight", pack_gptq_int4(codes))
        writer.add(base + ".scales", scale.to(scale_dtype).unsqueeze(0))
        writer.add(base + ".qzeros", _sym_qzeros(w.shape[0]))

    by_file: dict[str, list[str]] = {}
    for name, fname in weight_map.items():
        by_file.setdefault(fname, []).append(name)

    for fname in sorted(by_file):
        with safe_open(str(src_dir / fname), framework="pt", device="cpu") as f:
            for name in sorted(by_file[fname]):
                if name.startswith(drop_prefixes):
                    stats.dropped += 1
                    continue
                if name in dense_q:
                    qz = dense_q[name]
                    add_linear(name[: -len(".weight")], f.get_tensor(name).to(dev), _scale_vec(qz).to(dev), qz, name)
                    seen_dense.add(name)
                    stats.dense += 1
                    continue
                prefix, _, leaf = name.rpartition(".")
                if prefix in expert_q and leaf in ("gate_up_proj", "down_proj"):
                    projs = expert_q[prefix]
                    w = f.get_tensor(name).to(dev)
                    E = w.shape[0]
                    parts = ("gate_proj", "up_proj") if leaf == "gate_up_proj" else ("down_proj",)
                    for p in parts:
                        if len(projs.get(p, {})) != E:
                            raise KeyError(f"{prefix}.{p}: expected {E} expert quantizers, got {len(projs.get(p, {}))}")
                    for e in range(E):
                        chunks = w[e].chunk(len(parts), dim=0)
                        for p, we in zip(parts, chunks):
                            qz = projs[p][e]
                            add_linear(f"{prefix}.{e}.{p}", we, _scale_vec(qz).to(dev), qz, f"{name}[{e}].{p}")
                    seen_experts.add(name)
                    stats.expert_tensors += 1
                    continue
                writer.add(name, f.get_tensor(name))
                stats.copied += 1
        logger.info("packed %s (%.0fs)", fname, time.perf_counter() - t0)

    missing = sorted(set(dense_q) - seen_dense)
    expected_expert = {f"{p}.{leaf}" for p in expert_q for leaf in ("gate_up_proj", "down_proj")}
    missing += sorted(expected_expert - seen_experts)
    if missing:
        raise KeyError(f"{len(missing)} quantized tensors not found in checkpoint, e.g. {missing[:3]}")
    if strict and (stats.mismatched or stats.clipped):
        raise ValueError(
            f"codes do not reproduce the fake-quant checkpoint: {stats.mismatched} mismatched / "
            f"{stats.clipped} clipped of {stats.total_elems} (max abs err {stats.max_abs_err:.3g}); "
            f"worst {sorted(stats.worst, key=lambda x: -x[1])[:3]}"
        )
    writer.finalize()
    stats.out_bytes = writer.total_bytes

    for p in src_dir.iterdir():
        if p.is_file() and (p.suffix in _COPY_SUFFIXES or p.name == "LICENSE") and p.name not in _SKIP_FILES:
            shutil.copy2(p, out_dir / p.name)
    quant_cfg = {
        "quant_method": "gptq",
        "checkpoint_format": "gptq",
        "bits": 4,
        "group_size": -1,
        "sym": True,
        "desc_act": False,
        "lm_head": False,
    }
    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"] = quant_cfg
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    meta = {
        "format": FORMAT_NAME,
        "quantization_config": quant_cfg,
        "scale_dtype": str(scale_dtype).removeprefix("torch."),
        "dropped_prefixes": list(drop_prefixes),
        "num_dense_quantized": stats.dense,
        "num_fused_expert_tensors": stats.expert_tensors,
        "num_copied": stats.copied,
        "total_bytes": stats.out_bytes,
        "exact_match": stats.mismatched == 0 and stats.clipped == 0,
        "source": str(src_dir.resolve()),
    }
    (out_dir / METADATA_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info(
        "GPTQ export: %d dense + %d fused expert tensors packed, %d copied, %d dropped, %.2f GB in %.0fs",
        stats.dense, stats.expert_tensors, stats.copied, stats.dropped,
        stats.out_bytes / 1e9, time.perf_counter() - t0,
    )
    return meta
