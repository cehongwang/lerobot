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

"""The X-VLA export recipe: the default program, with action sizes from X-VLA's training loss."""

import math

import numpy as np

from lerobot.export import ActionChunkRecipe


class XVLAExportRecipe(ActionChunkRecipe):
    """[`ActionChunkRecipe`] for X-VLA, whose actions are not normalized.

    Its positions are in meters, and an arm moves a few centimeters in a chunk. In units of 1, the tolerance of
    bfloat16 passed a program with its cameras swapped. The training loss weighs positions and rotations by their
    size, so they get their units from it.
    """

    # A float32 rounding step of a position is larger in units of that size.
    float32_tolerance = 1e-4
    repeated_modules = ("model.transformer",)

    def _action_scale(self, width: int) -> np.ndarray:
        scale, space = super()._action_scale(width), self.policy.model.action_space
        if hasattr(space, "XYZ_SCALE"):
            scale[[*space.POS_IDX_1, *space.POS_IDX_2]] /= math.sqrt(space.XYZ_SCALE)
            scale[[*space.ROT_IDX_1, *space.ROT_IDX_2]] /= math.sqrt(space.ROT_SCALE)
        return scale
