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
"""SpinQuant / QuaRot rotation for AutoQuant."""

from auto_quant.algorithms.transforms.rotation.spinquant.cayley_optimizer import (
    AdamAndSGDG,
    SGDG,
)
from auto_quant.algorithms.transforms.rotation.spinquant.checkpoint import (
    export_optimized_rotations,
    restore_spinquant_hooks_for_inference,
)
from auto_quant.algorithms.transforms.rotation.spinquant.inplace.apply import (
    apply_spinquant_in_place,
    register_spinquant_hooks,
    remove_spinquant_hooks,
)
from auto_quant.algorithms.transforms.rotation.spinquant.preprocessor import (
    SpinQuantConfig,
    SpinQuantPreprocessor,
)

__all__ = [
    "SpinQuantConfig",
    "SpinQuantPreprocessor",
    "apply_spinquant_in_place",
    "register_spinquant_hooks",
    "remove_spinquant_hooks",
    "export_optimized_rotations",
    "restore_spinquant_hooks_for_inference",
    "SGDG",
    "AdamAndSGDG",
]
