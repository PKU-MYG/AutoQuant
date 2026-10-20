"""Fingerprints of what a model computes, beyond its tensor values.

Shared by the resume identity of calibration runs and the eval teacher-cache
identity: equal tensors do not imply an equal forward, because the
configuration selects the activation function, normalization epsilon, RoPE
scaling, attention implementation and similar behavior.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

# Config fields that record provenance or runtime toggles, not the computation.
_NON_SEMANTIC_KEYS = ("_name_or_path", "_commit_hash", "transformers_version", "use_cache")


def _plain(value: Any) -> Any:
    """JSON-friendly form of a config value (namespaces and nested configs as dicts)."""
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dict__"):
        return {k: v for k, v in vars(value).items() if not callable(v)}
    return str(value)


def config_digest(config: Any) -> str:
    """SHA-256 of a model configuration without its provenance fields.

    Accepts a transformers ``PretrainedConfig``, a namespace or a dict. The
    attention implementation chosen at load time is included explicitly.
    """
    payload = None
    if config is not None:
        payload = dict(config) if isinstance(config, dict) else _plain(config)
        payload = {k: v for k, v in payload.items() if k not in _NON_SEMANTIC_KEYS}
        attn = getattr(config, "_attn_implementation", None)
        if attn is not None:
            payload["_attn_implementation"] = str(attn)
    blob = json.dumps(payload, sort_keys=True, default=_plain)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def model_semantics(model: Any) -> dict[str, str]:
    """Model class and :func:`config_digest` of its configuration.

    An equivalent copy of a model (same class, configuration and tensors,
    another path or ``transformers`` version) keeps its fingerprint.
    """
    cls = type(model)
    return {
        "class": f"{cls.__module__}.{cls.__qualname__}",
        "config": config_digest(getattr(model, "config", None)),
    }
