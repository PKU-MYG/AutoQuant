"""Quant PPL + top-20 KL — FlexRound ``eval/bench/kl_ppl_eval.run_kl_ppl`` style.

Per dataset:
  1. FP on CPU → load/build ``ref_logits`` cache + copy ``lm_head``
  2. Quant on CPU → layer-wise hidden states
  3. Chunked PPL & KL on GPU (lm_head only)
  4. Free per-dataset tensors

Never places the full FP model on GPU. Reported metrics are quantized only.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import os
import re
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from auto_quant.calibration.data import resolve_cache_dir, resolve_data_root
from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.utils.fingerprint import model_semantics
from eval import cache_store
from eval.data import eval_windows, get_test_encoding, tokenizer_fingerprint
from eval.distribute import cleanup_memory
from eval.layerwise import (
    get_hidden_states,
    ppl_kl_from_hidden,
    ppl_kl_metrics_from_hidden,
)
from eval.ppl import pretty_print_metrics

logger = logging.getLogger("auto_quant.eval")


# Bump when the cached payload, the hidden-state computation or the teacher
# identity changes so stale entries written by older code are rebuilt instead
# of reused. v4: identities of in-memory teachers include the model class and
# effective configuration (:func:`model_semantics`).
_REF_CACHE_FORMAT = "autoquant-ref-cache-v4"
_CHECKPOINT_FILE_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".json", ".model")
_PARAMETER_HASH_CHUNK_BYTES = 64 * 2**20
# ``identity`` modes accepted by :func:`checkpoint_identity`.
IDENTITY_MODES = ("auto", "strict", "sampled", "generation")


def _model_cache_tag(model=None, path: str | Path | None = None) -> str:
    """Human-readable cache file prefix; identity comes from :func:`checkpoint_identity`."""
    if path is not None:
        name = Path(str(path)).name
    else:
        name = getattr(getattr(model, "config", None), "_name_or_path", None) or "fp"
        name = Path(str(name)).name
    return re.sub(r"[^\w.\-]+", "_", name)[:80] or "fp"


_digest = cache_store.digest


def _sample_positions(param: torch.Tensor, samples_per_tensor: int) -> torch.Tensor:
    """Flat indices ``0, step, 2*step, ...`` (at most ``samples_per_tensor``)."""
    numel = param.numel()
    step = max(1, numel // samples_per_tensor)
    return torch.arange(0, numel, step)[:samples_per_tensor]


def _parameter_sample_digest(model: nn.Module, samples_per_tensor: int = 64) -> str:
    """Digest of strided samples from every parameter (an approximate identity).

    Samples are gathered by index, so a large non-contiguous parameter is never
    copied into a contiguous temporary just to read a few values.
    """
    h = hashlib.sha256()
    for name, param in model.named_parameters():
        if param.device.type == "meta":
            continue
        data = param.detach()
        flat = _sample_positions(data, samples_per_tensor)
        if data.dim() == 0:
            sample = data.reshape(1)
        else:
            index = torch.unravel_index(flat.to(data.device), tuple(data.shape))
            sample = data[index]
        sample = sample.to(device="cpu", dtype=torch.float32)
        h.update(f"{name}|{tuple(param.shape)}|{param.dtype}|".encode("utf-8"))
        h.update(sample.numpy().tobytes())
    return h.hexdigest()


def _tensor_bytes_chunks(tensor: torch.Tensor):
    """Yield the raw bytes of ``tensor`` as bounded buffers.

    A contiguous CPU tensor is read in place (no copy); others are copied to
    CPU one chunk of at most :data:`_PARAMETER_HASH_CHUNK_BYTES` (or one row)
    at a time.
    """
    data = tensor.detach()
    if data.dim() == 0:
        data = data.reshape(1)
    if data.numel() == 0:
        return
    row_bytes = max(1, data[0].numel() * data.element_size())
    rows = max(1, _PARAMETER_HASH_CHUNK_BYTES // row_bytes)
    in_place = data.device.type == "cpu" and data.is_contiguous()
    for chunk in data.split(rows, dim=0):
        if not in_place:
            chunk = chunk.to("cpu").contiguous()
        if chunk.numel():
            yield memoryview(chunk.reshape(-1).view(torch.uint8).numpy())


def _tensor_digest(kind: str, name: str, tensor: torch.Tensor) -> bytes:
    h = hashlib.sha256()
    h.update(f"{kind}|{name}|{tuple(tensor.shape)}|{tensor.dtype}|".encode("utf-8"))
    for blob in _tensor_bytes_chunks(tensor):
        h.update(blob)
    return h.digest()


def model_content_digest(model: nn.Module, *, workers: int | None = None) -> str:
    """Exact digest of every parameter and buffer value (full read of the model).

    Each tensor is hashed in bounded chunks (contiguous CPU tensors without a
    copy) on a small thread pool (``hashlib`` releases the GIL); the result
    combines the per-tensor digests in module order. Cost is linear in
    model size, so compute it once per run (see :func:`run_kl_ppl`) rather
    than per dataset.
    """
    tensors = [("param", n, t) for n, t in model.named_parameters()]
    tensors += [("buffer", n, t) for n, t in model.named_buffers()]
    tensors = [entry for entry in tensors if entry[2].device.type != "meta"]
    if workers is None:
        workers = min(8, os.cpu_count() or 1)
    h = hashlib.sha256()
    h.update(b"autoquant-content-v2|")
    if workers > 1 and len(tensors) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            digests = list(pool.map(lambda entry: _tensor_digest(*entry), tensors))
    else:
        digests = [_tensor_digest(*entry) for entry in tensors]
    for digest in digests:
        h.update(digest)
    return h.hexdigest()


def checkpoint_identity(
    model=None,
    path: str | Path | None = None,
    *,
    identity: str = "auto",
    generation: str | None = None,
) -> dict[str, Any]:
    """Identity of a reference checkpoint for keying and validating caches.

    Always includes the resolved source (local directory or hub id), the hub
    revision when known and a manifest of local weight / config files (name,
    size, mtime). How the parameter values are covered is an explicit
    contract chosen by ``identity`` (it is part of the identity, so entries
    built under different contracts never mix):

    * ``"strict"``: :func:`model_content_digest` of every parameter / buffer.
      Correct for any teacher, including one modified in memory.
    * ``"sampled"``: a digest of strided parameter samples. The caller
      asserts the in-memory teacher is unmodified since it was loaded from
      the identified files / revision (the eval runner does this for the
      teacher it loads itself); a change to an unsampled element keeps the
      identity.
    * ``"generation"``: the caller-managed ``generation`` label identifies
      the teacher's state (bump it whenever the teacher changes); sampled
      parameters are included as a sanity check.
    * ``"auto"`` (default): ``"generation"`` when a label is given, else
      ``"strict"``. It never assumes an unmodified teacher.

    With a ``model``, every mode also includes
    :func:`~auto_quant.utils.fingerprint.model_semantics` (class and
    effective configuration). Behavior outside the model's config is not
    visible to any mode: forward hooks, patched ``forward`` methods, wrapper
    modules that keep parameter names, or process-wide backend flags. A
    teacher changed that way must use ``identity="generation"`` with a label
    that names the change.
    """
    if identity not in IDENTITY_MODES:
        raise ValueError(f"identity must be one of {IDENTITY_MODES}, got {identity!r}")
    if identity == "generation" and not generation:
        raise ValueError("identity='generation' needs a non-empty generation label")
    config = getattr(model, "config", None)
    source = path if path is not None else getattr(config, "_name_or_path", None)
    result: dict[str, Any] = {"source": str(source) if source else None}
    if source:
        local = Path(str(source)).expanduser()
        if local.is_dir():
            local = local.resolve()
            result["source"] = str(local)
            files = []
            for entry in sorted(local.iterdir()):
                if entry.is_file() and entry.suffix in _CHECKPOINT_FILE_SUFFIXES:
                    stat = entry.stat()
                    files.append([entry.name, stat.st_size, stat.st_mtime_ns])
            result["files"] = files
    revision = getattr(config, "_commit_hash", None)
    if revision:
        result["revision"] = str(revision)
    if generation is not None:
        result["generation"] = str(generation)
    if model is not None:
        mode = identity
        if mode == "auto":
            mode = "generation" if generation else "strict"
        result["identity"] = mode
        result["model"] = model_semantics(model)
        if mode == "strict":
            result["params_full"] = model_content_digest(model)
        else:
            result["params"] = _parameter_sample_digest(model)
    return result


def ref_hidden_cache_meta(
    identity: dict[str, Any],
    tokenizer,
    windows: torch.Tensor,
    *,
    dataset: str,
) -> dict[str, Any]:
    """Everything cached FP hidden states depend on (checkpoint, tokenizer, tokens)."""
    tokens = windows.detach().to(device="cpu", dtype=torch.int64).contiguous()
    return {
        "checkpoint": identity,
        "tokenizer": tokenizer_fingerprint(tokenizer),
        "dataset": dataset,
        "seq_len": int(tokens.shape[1]),
        "n_windows": int(tokens.shape[0]),
        "tokens": hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),
    }


def resolve_ref_hidden_cache_path(
    *,
    model_name: str,
    dataset: str,
    seq_len: int,
    max_batches: int | None,
    cache_key: str,
    dataset_root: str | Path | None = None,
) -> Path:
    data_root = resolve_data_root(dataset_root)
    cache_dir = resolve_cache_dir(data_root) / "ref_logits"
    tag = f"{model_name}_{dataset}_test_{seq_len}"
    if max_batches is not None and max_batches > 0:
        tag = f"{tag}_n{max_batches}"
    return cache_dir / f"{tag}_{cache_key[:16]}.cache"


def resolve_ref_lm_head_cache_path(
    *,
    model_name: str,
    cache_key: str,
    dataset_root: str | Path | None = None,
) -> Path:
    data_root = resolve_data_root(dataset_root)
    return (
        resolve_cache_dir(data_root)
        / "ref_logits"
        / f"{model_name}_{cache_key[:16]}_lm_head.pt"
    )


def _load_cache_entry(path: Path, meta: dict[str, Any], payload_key: str):
    return cache_store.load_entry(
        path, fmt=_REF_CACHE_FORMAT, meta=meta, payload_key=payload_key
    )


def _save_cache_entry(path: Path, meta: dict[str, Any], payload_key: str, payload) -> None:
    cache_store.save_entry(
        path, fmt=_REF_CACHE_FORMAT, meta=meta, payload_key=payload_key, payload=payload
    )


def save_ref_hidden_cache(
    fp_model,
    tokenizer,
    windows: torch.Tensor,
    hidden: torch.Tensor,
    *,
    dataset: str,
    max_batches: int | None,
    dataset_root: str | Path | None = None,
    fp_model_path: str | Path | None = None,
    identity: dict[str, Any] | None = None,
) -> Path:
    """Persist FP hidden states under the same key :func:`get_or_build_ref_cache` uses.

    ``identity`` is a precomputed :func:`checkpoint_identity` (default: computed
    with ``identity="auto"``).
    """
    if identity is None:
        identity = checkpoint_identity(fp_model, fp_model_path)
    meta = ref_hidden_cache_meta(identity, tokenizer, windows, dataset=dataset)
    path = resolve_ref_hidden_cache_path(
        model_name=_model_cache_tag(fp_model, fp_model_path),
        dataset=dataset,
        seq_len=meta["seq_len"],
        max_batches=max_batches,
        cache_key=_digest(meta),
        dataset_root=dataset_root,
    )
    if not path.is_file():
        _save_cache_entry(path, meta, "hidden", hidden.cpu())
        logger.info("Cached FP hidden for KL reuse: %s", path)
    return path


@torch.no_grad()
def get_or_build_ref_cache(
    fp_model,
    tokenizer,
    dataset: str,
    *,
    seq_len: int,
    max_batches: int | None,
    dataset_root: str | Path | None = None,
    device: torch.device | None = None,
    use_cache: bool = True,
    fp_model_path: str | Path | None = None,
    input_ids: torch.Tensor | None = None,
    identity: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, nn.Module]:
    """FlexRound ``get_or_build_ref_cache``: hidden cache + ``lm_head`` copy.

    Entries are keyed and validated by the FP checkpoint identity; hidden
    states additionally by the tokenizer fingerprint, the evaluated token
    windows and the eval settings. Any mismatch rebuilds the entry.
    ``identity`` is a precomputed :func:`checkpoint_identity` so a strict
    content hash is computed once per run, not per dataset.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if input_ids is None:
        input_ids = get_test_encoding(
            tokenizer, dataset, dataset_root=dataset_root, use_cache=use_cache
        )

    def _compute_hidden():
        logger.info("Computing FP reference hidden states for %s ...", dataset)
        fp_model.cpu()
        hidden, _ = get_hidden_states(
            fp_model,
            input_ids,
            seq_len=seq_len,
            max_batches=max_batches,
            device=device,
        )
        return hidden.cpu()

    def _copy_lm_head():
        lm_head = ModelAnalyzer(fp_model).get_lm_head()
        if lm_head is None:
            raise RuntimeError("Could not locate FP lm_head")
        return copy.deepcopy(lm_head).cpu()

    if not use_cache:
        return _compute_hidden(), _copy_lm_head()

    model_name = _model_cache_tag(fp_model, fp_model_path)
    if identity is None:
        identity = checkpoint_identity(fp_model, fp_model_path)
    meta = ref_hidden_cache_meta(
        identity,
        tokenizer,
        eval_windows(input_ids, seq_len, max_batches),
        dataset=dataset,
    )
    path = resolve_ref_hidden_cache_path(
        model_name=model_name,
        dataset=dataset,
        seq_len=seq_len,
        max_batches=max_batches,
        cache_key=_digest(meta),
        dataset_root=dataset_root,
    )
    head_meta = {"checkpoint": identity}
    head_path = resolve_ref_lm_head_cache_path(
        model_name=model_name,
        cache_key=_digest(head_meta),
        dataset_root=dataset_root,
    )
    # Concurrent evaluations of one teacher compute each entry once: later
    # builders wait on the entry's build lock and load the published result.
    ref_hidden, loaded = cache_store.load_or_build(
        path, fmt=_REF_CACHE_FORMAT, meta=meta, payload_key="hidden", build=_compute_hidden
    )
    logger.info("%s FP reference cache: %s", "Loaded" if loaded else "Saved", path)
    ref_lm_head, _ = cache_store.load_or_build(
        head_path, fmt=_REF_CACHE_FORMAT, meta=head_meta, payload_key="lm_head", build=_copy_lm_head
    )
    return ref_hidden, ref_lm_head


def _tensor_sha256(tensor: torch.Tensor) -> str:
    h = hashlib.sha256()
    t = tensor.detach().cpu().contiguous()
    h.update(f"{tuple(t.shape)}|{t.dtype}|".encode("utf-8"))
    for chunk in _tensor_bytes_chunks(t):
        h.update(chunk)
    return h.hexdigest()


def _lm_head_metadata(lm_head: nn.Module) -> dict[str, Any]:
    weight = getattr(lm_head, "weight", None)
    if weight is None or getattr(weight, "device", None) is None or weight.device.type == "meta":
        return {"present": False}
    return {
        "present": True,
        "shape": list(weight.shape),
        "dtype": str(weight.dtype),
        "sha256": _tensor_sha256(weight),
    }


@torch.no_grad()
def run_kl_ppl(
    fp_model,
    quant_model,
    tokenizer,
    datasets: Sequence[str],
    *,
    seq_len: int = 2048,
    max_batches: int | None = None,
    top_k: int = 20,
    dataset_root: str | Path | None = None,
    chunk_size: int = 16,
    use_cache: bool = True,
    fp_model_path: str | Path | None = None,
    ref_cache_identity: str = "auto",
    fp_model_generation: str | None = None,
    kl_position_mask: str = "next_token",
    details_out: dict[str, Any] | None = None,
) -> OrderedDict[str, float]:
    """Per-dataset FP32 PPL + full-vocab & teacher-top-k KL, both models on CPU.

    ``ref_cache_identity`` / ``fp_model_generation`` select how FP reference
    caches identify the teacher (see :func:`checkpoint_identity`; the default
    ``auto`` hashes every weight unless a generation label is given); the
    identity is computed once and reused for every dataset. When ``details_out``
    is provided, full per-dataset provenance (full KL, top-k KL, mean NLL,
    token counts, position mask, token hash, teacher/cache identity, and head
    hashes) is stored there without altering the flat metric keys.
    """
    metrics: OrderedDict[str, float] = OrderedDict()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp_model.eval()
    quant_model.eval()
    identity = None
    if use_cache:
        fp_model.cpu()
        identity = checkpoint_identity(
            fp_model,
            fp_model_path,
            identity=ref_cache_identity,
            generation=fp_model_generation,
        )
    q_lm_head = ModelAnalyzer(quant_model).get_lm_head()
    if q_lm_head is None:
        raise RuntimeError("Could not locate quant lm_head")
    q_head_meta = _lm_head_metadata(q_lm_head) if details_out is not None else None
    tok_fp = tokenizer_fingerprint(tokenizer) if details_out is not None else None

    for name in datasets:
        logger.info("=" * 60)
        logger.info("KL & PPL on %s (layerwise FP32, kl_position_mask=%s)", name, kl_position_mask)
        ids = get_test_encoding(
            tokenizer, name, dataset_root=dataset_root, use_cache=use_cache
        )

        fp_model.cpu()
        ref_hidden, ref_lm_head = get_or_build_ref_cache(
            fp_model,
            tokenizer,
            name,
            seq_len=seq_len,
            max_batches=max_batches,
            dataset_root=dataset_root,
            device=device,
            use_cache=use_cache,
            fp_model_path=fp_model_path,
            input_ids=ids,
            identity=identity,
        )

        quant_model.cpu()
        q_hidden, windows = get_hidden_states(
            quant_model,
            ids,
            seq_len=seq_len,
            max_batches=max_batches,
            device=device,
        )
        n = min(q_hidden.shape[0], ref_hidden.shape[0], windows.shape[0])
        logger.info("Using %d sequences x %d tokens", n, seq_len)

        detail = ppl_kl_metrics_from_hidden(
            q_hidden[:n],
            ref_hidden[:n],
            windows[:n],
            q_lm_head,
            ref_lm_head,
            device=device,
            top_k=top_k if int(top_k) > 0 else 20,
            chunk_size=chunk_size,
            kl_position_mask=kl_position_mask,
        )
        ppl = detail["ppl"]
        primary_kl = detail["kl_full"] if int(top_k) <= 0 else detail["kl_topk"]
        metrics[f"PPL-{name}"] = ppl
        metrics[f"KL-{name}"] = primary_kl
        logger.info(
            "%s: PPL=%.6f  mean_NLL=%.6f  KL_full=%.6f  KL_top%d=%.6f "
            "(windows=%d nll_tokens=%d kl_tokens=%d mask=%s)",
            name,
            ppl,
            detail["mean_nll"],
            detail["kl_full"],
            detail["top_k"],
            detail["kl_topk"],
            detail["windows"],
            detail["nll_tokens"],
            detail["kl_tokens"],
            detail["kl_position_mask"],
        )
        if details_out is not None:
            ref_head_meta = _lm_head_metadata(ref_lm_head)
            details_out[name] = {
                **detail,
                "kl_primary_mode": "full" if int(top_k) <= 0 else f"top{int(top_k)}",
                "kl_primary": primary_kl,
                "eval_tokens_sha256": _tensor_sha256(windows[:n]),
                "tokenizer_fingerprint": tok_fp,
                "teacher_checkpoint": str(fp_model_path) if fp_model_path is not None else None,
                "teacher_cache_identity": identity,
                "ref_lm_head": ref_head_meta,
                "student_lm_head": q_head_meta,
                "matching_head": bool(
                    ref_head_meta.get("present")
                    and q_head_meta is not None
                    and q_head_meta.get("present")
                    and ref_head_meta.get("sha256") == q_head_meta.get("sha256")
                ),
            }

        del q_hidden, ref_hidden, ref_lm_head, windows, ids
        cleanup_memory()

    pretty_print_metrics(metrics)
    return metrics


# Back-compat aliases used by older call sites / docs.
eval_kl_ppl = run_kl_ppl
