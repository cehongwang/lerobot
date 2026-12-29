# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The EVO1 export recipe: the default program, with attention that TensorRT computes right and slack for 8-bit levels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch import Tensor

from lerobot.export import ActionChunkRecipe, ExecuTorchTensorRTConfig
from lerobot.policies import PreTrainedPolicy

if TYPE_CHECKING:
    from lerobot.export import ExportConfig
    from lerobot.processor import PolicyProcessorPipeline


class Evo1ExportRecipe(ActionChunkRecipe):
    """[`ActionChunkRecipe`] for EVO1: see this module's documentation."""

    # The embedder rounds its resized images to uint8 levels, and float32 rounding alone picks the level of a
    # value halfway between two. On evo1_libero, one rounding step in those images moved eager PyTorch's
    # actions by up to 9.7e-4.
    float32_tolerance = 1e-3
    repeated_modules = ("model.action_head",)

    def __init__(
        self,
        policy: PreTrainedPolicy,
        preprocessor: PolicyProcessorPipeline,
        postprocessor: PolicyProcessorPipeline,
        cfg: ExportConfig,
    ) -> None:
        """The recipe, with the vision-language model's eager attention on SDPA for TensorRT."""
        vlm = policy.model.embedder.model
        if isinstance(cfg.backend, ExecuTorchTensorRTConfig) and vlm.config._attn_implementation == "eager":
            # TensorRT computes the eager form wrong on Jetson Thor once the fixed prompt makes its mask constant
            # (NVIDIA/TensorRT#4956).
            vlm.set_attn_implementation("sdpa")
        super().__init__(policy, preprocessor, postprocessor, cfg)

    def program_chunk(self, policy: PreTrainedPolicy, batch: dict[str, Any], noise: Tensor | None) -> Tensor:
        """The chunk EVO1 predicts, with its images a thousandth of an 8-bit level brighter."""
        # EVO1 cuts its images to 8-bit levels. The slack keeps a level whose division by 255 came out a rounding
        # step low, as Vulkan allows.
        batch = {k: v + 1e-3 / 255 if k in policy.config.image_features else v for k, v in batch.items()}
        return self.predict_chunk(policy, batch, noise)
