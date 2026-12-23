# In-tree fused-MoE unfuse helpers for PTQ.

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Type

import torch
from tqdm import tqdm

logger = logging.getLogger("auto_quant")

QWEN35_MOE_TYPES = frozenset({"qwen3_5_moe", "qwen3_5_moe_text"})
QWEN4_MOE_TYPES = frozenset({"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"})


class ReplacementModuleBase(ABC, torch.nn.Module):
    _replacement_registry: Dict[str, Type["ReplacementModuleBase"]] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if not getattr(cls, "__abstractmethods__", None):
            key = cls.original_module_class()
            if key is None:
                raise TypeError(f"{cls.__name__} must implement original_module_class()")
            cls._replacement_registry[key] = cls

    def __init__(self, original: torch.nn.Module):
        super().__init__()
        _global_tracker.register_replacement(str(id(self)), original, self)
        self._materialized = False

    @classmethod
    def get_replacement_class(cls, module_class_name: str) -> Type["ReplacementModuleBase"] | None:
        return cls._replacement_registry.get(module_class_name)

    @classmethod
    def is_registered(cls, module_class_name: str) -> bool:
        return module_class_name in cls._replacement_registry

    @classmethod
    def is_to_be_replaced(cls, original: torch.nn.Module) -> bool:
        return cls.is_registered(original.__class__.__name__)

    @classmethod
    @abstractmethod
    def original_module_class(cls) -> str:
        pass

    @classmethod
    @abstractmethod
    def from_original(cls, original: torch.nn.Module, config, **kwargs) -> "ReplacementModuleBase":
        pass

    def materialize_weights(self) -> None:
        if not self._materialized:
            self._materialize_weights()
            self._materialized = True
            self.release_original_module()

    def _materialize_weights(self) -> None:
        pass

    def release_original_module(self) -> None:
        _global_tracker.release_original(self)

    def _get_original_module(self) -> torch.nn.Module:
        return _global_tracker.get_original(self)


def is_custom_model(model: torch.nn.Module) -> bool:
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    return model_type in QWEN35_MOE_TYPES | QWEN4_MOE_TYPES


def _import_replacements() -> None:
    from auto_quant.modeling.fused_moe import qwen3_5_moe, qwen4_moe  # noqa: F401


def _log_first_moe_block(model: torch.nn.Module, label: str) -> bool:
    for name, module in model.named_modules():
        if name.endswith(".experts") or name.endswith(".moe"):
            logger.info("Experts (%s) [%s] (%s):\n%s", label, name, module.__class__.__name__, module)
            return True
    return False


def materialize_model_(model: torch.nn.Module) -> None:
    def _materialize(module: torch.nn.Module) -> None:
        if isinstance(module, ReplacementModuleBase):
            module.materialize_weights()

    model.apply(_materialize)
    release_original_module_(model)


def release_original_module_(model: torch.nn.Module) -> None:
    def _clear(module: torch.nn.Module) -> None:
        if isinstance(module, ReplacementModuleBase):
            module.release_original_module()

    model.apply(_clear)


def apply_replacements(model: torch.nn.Module, auto_detect_moe: bool = True) -> torch.nn.Module:
    del auto_detect_moe
    if not is_custom_model(model):
        return model

    _import_replacements()
    logged = _log_first_moe_block(model, "before replacement")

    modules_to_replace = []
    for name, module in model.named_modules():
        if isinstance(module, ReplacementModuleBase):
            continue
        class_name = module.__class__.__name__
        if ReplacementModuleBase.is_registered(class_name):
            replacement_cls = ReplacementModuleBase.get_replacement_class(class_name)
            if replacement_cls is not None and replacement_cls.is_to_be_replaced(module):
                modules_to_replace.append((name, module, class_name))

    if modules_to_replace:
        logger.info("Found %d modules to replace", len(modules_to_replace))
        for name, module, class_name in tqdm(modules_to_replace, desc="Replacing modules"):
            module = model.get_submodule(name)
            if module.__class__.__name__ != class_name:
                continue
            replacement_cls = ReplacementModuleBase.get_replacement_class(class_name)
            if replacement_cls is None or not replacement_cls.is_to_be_replaced(module):
                continue
            replacement = replacement_cls.from_original(module, model.config)
            model.set_submodule(name, replacement)
        logger.info("Replaced %d modules", len(modules_to_replace))

    if logged:
        _log_first_moe_block(model, "after replacement")
    return model


@dataclass
class ReplacedModuleInfo:
    original_module: torch.nn.Module
    replacement_module: ReplacementModuleBase


class ModuleReplacementTracker:
    _instance = None
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if ModuleReplacementTracker._initialized:
            return
        self._replacement_to_original: Dict[int, torch.nn.Module] = {}
        self._name_to_info: Dict[str, ReplacedModuleInfo] = {}
        ModuleReplacementTracker._initialized = True

    def register_replacement(self, name: str, original: torch.nn.Module, replacement: ReplacementModuleBase) -> None:
        self._replacement_to_original[id(replacement)] = original
        self._name_to_info[name] = ReplacedModuleInfo(original_module=original, replacement_module=replacement)

    def get_original(self, replacement: ReplacementModuleBase) -> torch.nn.Module:
        return self._replacement_to_original[id(replacement)]

    def release_original(self, replacement: ReplacementModuleBase) -> None:
        self._replacement_to_original.pop(id(replacement), None)


_global_tracker = ModuleReplacementTracker()
