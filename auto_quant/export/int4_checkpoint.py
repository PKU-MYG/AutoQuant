"""Export a fake-quant AutoQuant checkpoint to real packed W4A16 safetensors.

Input: an AutoQuant output directory holding the fake-quant HF safetensors (weights
already equal ``q * scale``) plus ``quantizers.pt``. Output: a directory with the same
tensor names except every quantized linear weight ``X.weight`` is replaced by

* ``X.qweight``: ``uint8 [N, K // 2]``, low nibble = column ``2j``, high = ``2j + 1``,
  each nibble the unsigned code ``u = q + 8`` (symmetric) or ``u = q`` (asymmetric);
* ``X.scales``: ``fp32 [N]`` per-output-channel scale;
* ``X.qzeros``: ``uint8 [N]`` zero point (asymmetric only).

Fused MoE experts (``<p>.experts.gate_up_proj [E, 2I, H]`` / ``<p>.experts.down_proj
[E, H, I]``) become ``<p>.experts.gate_up_qweight`` / ``gate_up_scales`` and
``down_qweight`` / ``down_scales`` with a leading expert dimension. Everything else
(embeddings, norms, router, conv1d, lm_head, ...) is copied unchanged.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from auto_quant.kernels.w4a16 import pack_uint4

logger = logging.getLogger("auto_quant")

FORMAT_NAME = "autoquant-w4a16-v1"
METADATA_FILE = "autoquant_w4a16.json"

_QUANT_LAYER_RE = re.compile(r"^(?:model\.language_model|model)\.layers\.(\d+)\.(.+)$")
_EXPERT_RE = re.compile(r"^(.*\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)$")
_COPY_SUFFIXES = (".json", ".jinja", ".txt", ".yaml", ".model")
_SKIP_FILES = {"model.safetensors.index.json"}


@dataclass
class ExportStats:
    dense: int = 0
    expert_tensors: int = 0
    copied: int = 0
    dropped: int = 0
    mismatched: int = 0
    clipped: int = 0
    total_elems: int = 0
    out_bytes: int = 0
    max_abs_err: float = 0.0
    worst: list[tuple[str, int]] = field(default_factory=list)


def _hf_block_prefix(weight_names) -> str:
    for name in weight_names:
        if name.startswith("model.language_model.layers."):
            return "model.language_model.layers"
    return "model.layers"


def _scale_vec(quantizer) -> torch.Tensor:
    scale = quantizer.scale
    if scale.ndim != 2 or scale.shape[1] != 1:
        raise NotImplementedError(
            f"only per-output-channel scales are supported (group_size=-1), got scale {tuple(scale.shape)}"
        )
    return scale[:, 0].float()


def _index_quantizers(quantizers: dict, block_prefix: str):
    """Map quantizer keys to HF tensor names: dense ``X.weight`` and fused experts."""
    dense: dict[str, object] = {}
    experts: dict[str, dict[str, dict[int, object]]] = {}
    for key, qz in quantizers.items():
        if int(qz.bits) != 4:
            raise ValueError(f"{key}: only 4-bit quantizers are supported, got {qz.bits}")
        key = key.removesuffix(".module")
        m = _QUANT_LAYER_RE.match(key)
        if m is None:
            raise KeyError(f"unexpected quantizer key {key!r}")
        name = f"{block_prefix}.{m.group(1)}.{m.group(2)}"
        em = _EXPERT_RE.match(name)
        if em is not None:
            experts.setdefault(em.group(1), {}).setdefault(em.group(3), {})[int(em.group(2))] = qz
        else:
            dense[name + ".weight"] = qz
    return dense, experts


def _quant_codes(w: torch.Tensor, scale: torch.Tensor, quantizer, stats: ExportStats, name: str):
    """Recover unsigned codes (``uint8``, shaped like ``w``) and zero points from fake-quant ``w``.

    Checks the exact bf16 round trip and records mismatches / clipping in ``stats``.
    """
    maxq = int(quantizer.maxq)
    wf = w.float()
    s = scale.to(wf.device).unsqueeze(-1)
    q = torch.nan_to_num(torch.round(wf / s), nan=0.0)
    if quantizer.sym:
        lo, hi = -(maxq + 1), maxq
        zero = None
    else:
        zero = quantizer.zero[:, 0].float().to(wf.device).unsqueeze(-1)
        q = q + zero
        lo, hi = 0, maxq
    clipped = int(((q < lo) | (q > hi)).sum())
    q.clamp_(lo, hi)
    recon = ((q - zero) * s if zero is not None else q * s).to(w.dtype)
    bad = int((recon != w).sum())
    if bad:
        stats.max_abs_err = max(stats.max_abs_err, float((recon.float() - wf).abs().max()))
        stats.worst.append((name, bad))
    stats.mismatched += bad
    stats.clipped += clipped
    stats.total_elems += w.numel()
    codes = q + (maxq + 1) if quantizer.sym else q
    zeros = None if zero is None else zero[..., 0].to(torch.uint8)
    return codes.to(torch.uint8), zeros


def _encode(w: torch.Tensor, scale: torch.Tensor, quantizer, stats: ExportStats, name: str):
    """Recover integer codes from fake-quant ``w`` and check the exact bf16 round trip."""
    codes, zeros = _quant_codes(w, scale, quantizer, stats, name)
    return pack_uint4(codes), zeros


class _ShardWriter:
    def __init__(self, out_dir: Path, max_shard_bytes: int):
        self.out_dir = out_dir
        self.max_shard_bytes = max_shard_bytes
        self.buffer: dict[str, torch.Tensor] = {}
        self.buffer_bytes = 0
        self.shards: list[tuple[str, list[str]]] = []
        self.total_bytes = 0

    def add(self, name: str, tensor: torch.Tensor) -> None:
        tensor = tensor.detach().to("cpu").contiguous()
        nbytes = tensor.numel() * tensor.element_size()
        if self.buffer and self.buffer_bytes + nbytes > self.max_shard_bytes:
            self.flush()
        self.buffer[name] = tensor
        self.buffer_bytes += nbytes
        self.total_bytes += nbytes

    def flush(self) -> None:
        if not self.buffer:
            return
        fname = f"model-{len(self.shards) + 1:05d}.safetensors"
        save_file(self.buffer, str(self.out_dir / fname), metadata={"format": "pt"})
        self.shards.append((fname, list(self.buffer)))
        self.buffer, self.buffer_bytes = {}, 0

    def finalize(self) -> dict[str, str]:
        self.flush()
        n = len(self.shards)
        weight_map: dict[str, str] = {}
        for i, (fname, names) in enumerate(self.shards, start=1):
            final = f"model-{i:05d}-of-{n:05d}.safetensors"
            (self.out_dir / fname).rename(self.out_dir / final)
            weight_map.update({k: final for k in names})
        index = {"metadata": {"total_size": self.total_bytes}, "weight_map": weight_map}
        (self.out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
        return weight_map


def _online_hadamard_targets(src_dir: Path) -> list[str]:
    cfg_path = src_dir / "config.yaml"
    if not cfg_path.exists():
        return []
    import yaml

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    rot = (cfg.get("quant") or {}).get("rotation") or {}
    if rot.get("enabled") and rot.get("online_compensation", True):
        return ["mlp.experts.down_proj", "mlp.shared_expert.down_proj"]
    return []


@torch.no_grad()
def export_w4a16_checkpoint(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    drop_prefixes: tuple[str, ...] = ("mtp.",),
    device: str | torch.device = "cpu",
    max_shard_gb: float = 5.0,
    strict: bool = True,
) -> dict:
    """Pack the fake-quant checkpoint in ``src_dir`` into W4A16 safetensors in ``out_dir``.

    ``strict`` raises if any dequantized weight differs from the fake-quant bf16 weight,
    i.e. the packed checkpoint must reproduce the evaluated model bit-exactly.
    """
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    index_path = src_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"{index_path} not found (run the quantization export first)")
    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    quantizers = torch.load(src_dir / "quantizers.pt", map_location="cpu", weights_only=False)
    block_prefix = _hf_block_prefix(weight_map)
    dense_q, expert_q = _index_quantizers(quantizers, block_prefix)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = _ShardWriter(out_dir, int(max_shard_gb * (1 << 30)))
    stats = ExportStats()
    dev = torch.device(device)
    seen_dense: set[str] = set()
    seen_experts: set[str] = set()
    t0 = time.perf_counter()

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
                    w = f.get_tensor(name).to(dev)
                    scale = _scale_vec(qz).to(dev)
                    packed, zeros = _encode(w, scale, qz, stats, name)
                    base = name[: -len(".weight")]
                    writer.add(base + ".qweight", packed)
                    writer.add(base + ".scales", scale)
                    if zeros is not None:
                        writer.add(base + ".qzeros", zeros)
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
                        if not all(projs[p][e].sym for e in range(E)):
                            raise NotImplementedError(f"{prefix}.{p}: fused MoE kernels need symmetric experts")
                    scale = torch.stack(
                        [torch.cat([_scale_vec(projs[p][e]) for p in parts]) for e in range(E)]
                    ).to(dev)
                    packed, _ = _encode(w, scale, projs[parts[0]][0], stats, name)
                    stem = "gate_up" if leaf == "gate_up_proj" else "down"
                    writer.add(f"{prefix}.{stem}_qweight", packed)
                    writer.add(f"{prefix}.{stem}_scales", scale)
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
            f"packed weights do not reproduce the fake-quant checkpoint: {stats.mismatched} mismatched / "
            f"{stats.clipped} clipped of {stats.total_elems} (max abs err {stats.max_abs_err:.3g}); "
            f"worst {sorted(stats.worst, key=lambda x: -x[1])[:3]}"
        )
    writer.finalize()
    stats.out_bytes = writer.total_bytes

    for p in src_dir.iterdir():
        if p.is_file() and p.suffix in _COPY_SUFFIXES and p.name not in _SKIP_FILES:
            shutil.copy2(p, out_dir / p.name)
        elif p.is_file() and p.name == "LICENSE":
            shutil.copy2(p, out_dir / p.name)

    any_q = next(iter(quantizers.values()))
    meta = {
        "format": FORMAT_NAME,
        "bits": 4,
        "sym": bool(any_q.sym),
        "group_size": -1,
        "packing": "uint8 [N, K/2]; low nibble = column 2j, high nibble = column 2j+1; "
        "code u = q + 8 (sym) or q (asym, with qzeros); w = (u - zero) * scales[n]",
        "online_hadamard": _online_hadamard_targets(src_dir),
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
        "W4A16 export: %d dense + %d fused expert tensors packed, %d copied, %d dropped, %.2f GB in %.0fs",
        stats.dense, stats.expert_tensors, stats.copied, stats.dropped,
        stats.out_bytes / 1e9, time.perf_counter() - t0,
    )
    return meta
