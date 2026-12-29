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

"""Export VLA-JEPA as a chain of small programs, each holding only the weights it runs.

One action chunk runs as these programs, which pass their values to each other by name:

::

    embed               the frame -> the prompt's embeddings with the image features, the DeepStack features
                        and the state
    language_model_0..  the hidden states -> the hidden states after six more Qwen3-VL layers; the last part
                        gathers the embodied-action tokens' states
    actions             those states, the noise and the state -> the actions in robot units

Compiled as one program, its 5 GiB of weights need more memory to build than an 8 GB board has. Here each
program holds only the weights it runs.

VLA-JEPA makes its Qwen3-VL inputs inside `predict_action_chunk`, with the transformers processor, which
renders a chat template and tokenizes it in Python, so a program cannot run it. The `embed` program's
preprocessor makes those inputs in a last step, with the model's own code, run in [`FixedPromptStep`], with the
pixel values, computed by the processor's own image processor, as the only per-frame input. The checks compare
the chain with the saved preprocessor and the policy making its own inputs, as rollout runs them. The vision
tower runs on the image grid of the export's frames. The prompt is the same on every frame, so its embeddings are
computed once, and no program holds the table.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any, cast

import torch
from torch import Tensor

from lerobot.bundle import NOISE, ProgramRun
from lerobot.export import ActionChunkRecipe, ChunkActions, FrameBatch, Part, preprocessor_renames
from lerobot.processor import (
    EnvTransition,
    PolicyProcessorPipeline,
    ProcessorStep,
    TransitionKey,
    transition_to_batch,
)
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.device_utils import get_autocast_context

from ..common.export_utils import PolicyPart
from ..common.fixed_prompt import FixedPromptStep
from ..common.qwen3_vision import qwen3_text_layers, qwen3_vl_image_embeds
from ..common.qwen_vision import FixedImageGrid, qwen_image_rope_positions
from .modeling_vla_jepa import VLAJEPAPolicy

QWEN = "model.qwen.model.model"
LANGUAGE_LAYERS_PER_PART = 6


class VLAJEPAExportRecipe(ActionChunkRecipe):
    """VLA-JEPA as a chain of small programs: see this module's documentation."""

    repeated_modules = ("model.action_model",)

    def program_preprocessor(self) -> PolicyProcessorPipeline:
        """The saved preprocessor with VLA-JEPA's Qwen inputs made in a last step, in [`FixedPromptStep`]."""
        step = _QwenInputsStep(cast(VLAJEPAPolicy, self.policy))
        steps = [*self.preprocessor.steps, FixedPromptStep(step, step.pixel_values)]
        return replace(self.preprocessor, steps=steps)

    def parts(self) -> Iterator[Part]:
        """The embedding, the language model's layers six at a time, and the actions, in the order they run."""
        policy = cast(VLAJEPAPolicy, self.policy)
        frame_names = list(self.features)
        preprocessor = self.program_preprocessor()
        prompt, vision_grid = self._prompt(preprocessor)
        embed = VLAJEPAEmbed(policy, self.frame_batch(preprocessor), prompt, vision_grid)
        depth = len(policy.model.qwen.model.model.language_model.layers)
        layers = {
            f"language_model_{i}": VLAJEPALanguageModel(
                policy, range(first, min(first + LANGUAGE_LAYERS_PER_PART, depth)), prompt
            )
            for i, first in enumerate(range(0, depth, LANGUAGE_LAYERS_PER_PART))
        }
        play = ChunkActions(self.postprocessor, self.execution_steps(), policy.config.action_dim)
        actions = VLAJEPAActions(policy, play)
        deepstack_names = [f"deepstack_{i}" for i in range(embed.num_deepstack)]
        state_names = ["state"] if embed.reads_state else []
        # The state as the robot sends it, which relative actions start from.
        renames = preprocessor_renames(self.preprocessor)
        robot_state = [n for n in frame_names if play.reads_state and renames.get(n, n) == OBS_STATE]
        runs = [ProgramRun("embed", frame_names, ["hidden", *deepstack_names, *state_names])]
        for name, part in layers.items():
            inputs = ["hidden", *(deepstack_names if part.layers.start < len(deepstack_names) else [])]
            runs.append(ProgramRun(name, inputs, ["hidden"]))
        runs.append(ProgramRun("actions", ["hidden", NOISE, *state_names, *robot_state], [ACTION]))
        yield from self.partitionable_chain({"embed": embed, **layers, "actions": actions}, runs)

    def _prompt(self, preprocessor: PolicyProcessorPipeline) -> tuple[dict[str, Tensor], FixedImageGrid]:
        """What is the same for every frame: the prompt's embeddings, its attention mask, its rope positions, where its
        images and its embodied-action tokens are, and what the vision tower derives from the image grid."""
        self.reset()
        model = cast(VLAJEPAPolicy, self.policy).model
        qwen = model.qwen.model.model
        with torch.no_grad():
            batch = preprocessor(self.observation(self.test_case().frame, self.task))
            input_ids, attention_mask = batch["input_ids"], batch["attention_mask"]
            embeds = qwen.get_input_embeddings()(input_ids)
        vision_grid = FixedImageGrid.build(qwen.visual, batch["image_grid_thw"])
        prompt = {
            "embeds": embeds,
            "attention_mask": attention_mask,
            "position_ids": qwen_image_rope_positions(
                input_ids, attention_mask, vision_grid.grid_thw, qwen.config
            ),
            "image_mask": input_ids == qwen.config.image_token_id,
            "embodied_positions": (input_ids[0] == model.embodied_action_token_id).nonzero()[:, 0],
        }
        return prompt, vision_grid


class VLAJEPAEmbed(PolicyPart):
    """The raw frame in; the prompt's embeddings with the image features, the DeepStack features and the state
    out, as `predict_action_chunk` computes them before Qwen3-VL's text model."""

    def __init__(
        self,
        policy: VLAJEPAPolicy,
        batch: FrameBatch,
        prompt: dict[str, Tensor],
        vision_grid: FixedImageGrid,
    ):
        super().__init__(policy, (f"{QWEN}.visual",))
        self.batch = batch
        for name in ("embeds", "image_mask"):
            self.register_buffer(name, prompt[name])
        self.vision_grid = vision_grid
        self.num_deepstack = len(policy.model.qwen.model.model.visual.deepstack_visual_indexes)
        self.reads_state = policy.config.robot_state_feature is not None

    def forward(self, *frame: Tensor) -> tuple[Tensor, ...]:
        batch = self.batch(*frame)
        policy = self.policy
        state = policy._prepare_model_inputs(batch, training=False).get("state")
        with get_autocast_context(self.embeds.device.type, torch.bfloat16):
            hidden, deepstack = qwen3_vl_image_embeds(
                policy.model.qwen.model.model,
                self.embeds,
                batch["pixel_values"],
                self.vision_grid,
                self.image_mask,
            )
        return hidden, *deepstack, *((state,) if self.reads_state else ())


class VLAJEPALanguageModel(PolicyPart):
    """The hidden states in, and the DeepStack features its layers add; the hidden states after `layers` out.

    The last part returns the embodied-action tokens' states, read before the text model's final norm, as
    VLA-JEPA reads them. `prompt` is what is the same for every frame.
    """

    def __init__(self, policy: VLAJEPAPolicy, layers: range, prompt: dict[str, Tensor]):
        text = policy.model.qwen.model.model.language_model
        super().__init__(policy, tuple(f"{QWEN}.language_model.layers.{i}" for i in layers))
        self.layers = layers
        self.last = layers.stop == len(text.layers)
        for name in ("attention_mask", "position_ids", "image_mask", "embodied_positions"):
            self.register_buffer(name, prompt[name])

    def forward(self, hidden: Tensor, *deepstack: Tensor) -> Tensor:
        text = self.policy.model.qwen.model.model.language_model
        with get_autocast_context(hidden.device.type, torch.bfloat16):
            hidden = qwen3_text_layers(
                text,
                hidden,
                self.attention_mask,
                self.image_mask,
                list(deepstack),
                self.layers,
                self.position_ids,
            )
        return hidden[:, self.embodied_positions] if self.last else hidden


class VLAJEPAActions(PolicyPart):
    """The embodied-action tokens' states, the noise, the state and, for relative actions, the state they start from
    in; the actions to play out, in robot units."""

    def __init__(self, policy: VLAJEPAPolicy, play: ChunkActions):
        super().__init__(policy, ("model.action_model",))
        self.play = play

    def forward(self, tokens: Tensor, noise: Tensor, state: Tensor | None = None, *anchor: Tensor) -> Tensor:
        state = None if state is None else state.float()
        actions = self.policy.model.action_model.predict_action(tokens.float(), state, noise=noise[None])
        return self.play(actions[0], *anchor)


def _qwen_inputs(policy: VLAJEPAPolicy, batch: dict[str, Any]) -> dict[str, Tensor]:
    """The Qwen3-VL processor tensors `predict_action_chunk` makes for a preprocessed batch."""
    inputs, model = policy._prepare_model_inputs(batch, training=False), policy.model
    return model.qwen.build_inputs(
        images=inputs["images"],
        instructions=inputs["instructions"],
        action_prompt=model.replace_prompt,
        embodied_prompt=model.embodied_replace_prompt,
    )


class _QwenInputsStep(ProcessorStep):
    """The Qwen3-VL processor tensors that `predict_action_chunk` would make, added to the complementary data."""

    def __init__(self, policy: VLAJEPAPolicy) -> None:
        self.policy = policy

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        comp = dict(transition.get(TransitionKey.COMPLEMENTARY_DATA) or {})
        comp.update(_qwen_inputs(self.policy, transition_to_batch(transition)))
        return {**transition, TransitionKey.COMPLEMENTARY_DATA: comp}

    def pixel_values(self, transition: EnvTransition) -> dict[str, torch.Tensor]:
        """The pixel values of the step's tensors, from the processor's image processor alone."""
        inputs = self.policy._prepare_model_inputs(transition_to_batch(transition), training=False)
        images = [image for views in inputs["images"] for image in views]
        qwen = self.policy.model.qwen
        processed = qwen.processor.image_processor(
            images=images, do_rescale=False, device=qwen.model.device, return_tensors="pt"
        )
        return {"pixel_values": processed["pixel_values"]}

    def transform_features(self, features):
        return features
