# Copyright (c) 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Minimal base classes for SpinQuant (no auto_round dependencies)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch.nn as nn


@dataclass
class BaseRotationConfig:
    """Minimal base for rotation algorithm configs."""

    algorithm: str = "base"


class BaseRotation(ABC):
    """Unified interface for weight/activation rotation transforms."""

    _REGISTRY: dict[str, type["BaseRotation"]] = {}

    def __init__(self, config: BaseRotationConfig) -> None:
        self.config = config

    @abstractmethod
    def apply_to_model(
        self,
        model: nn.Module,
        data_type: str = "mx_fp",
        **kwargs: Any,
    ) -> nn.Module:
        ...

    @classmethod
    def register(cls, algorithm_name: str):
        def _decorator(subclass: type["BaseRotation"]) -> type["BaseRotation"]:
            cls._REGISTRY[algorithm_name] = subclass
            return subclass

        return _decorator

    @classmethod
    def from_config(cls, config: BaseRotationConfig) -> "BaseRotation":
        name = getattr(config, "algorithm", None)
        if name not in cls._REGISTRY:
            raise ValueError(
                f"No rotation algorithm registered under {name!r}. "
                f"Available: {sorted(cls._REGISTRY)}"
            )
        return cls._REGISTRY[name](config)


class SerializerMixin(ABC):
    """Mixin interface for rotation method serialization."""

    @abstractmethod
    def inject_buffers_on_layer(
        self,
        layer_name: str,
        qlayer: nn.Module,
        model: nn.Module,
    ) -> None:
        ...

    @abstractmethod
    def inject_buffers_bulk(
        self,
        model: nn.Module,
        quantization_config: dict,
    ) -> None:
        ...

    @abstractmethod
    def save_config(self, model: nn.Module, save_dir: str) -> None:
        ...

    @abstractmethod
    def preregister_buffers(
        self,
        model: nn.Module,
        config_dict: dict,
    ) -> int:
        ...

    @abstractmethod
    def rebuild_online(self, model: nn.Module) -> nn.Module:
        ...

    @abstractmethod
    def has_rotation_buffers(self, module: nn.Module) -> bool:
        ...

    @classmethod
    @abstractmethod
    def config_key(cls) -> str:
        ...
