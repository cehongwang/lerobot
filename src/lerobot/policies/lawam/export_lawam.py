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

"""Export LaWAM as a chain of small programs, each holding only the weights it runs.

One action chunk runs as these programs, which pass their values to each other by name:

::

    embed               the frame -> the prompt's embeddings with the image features, the DeepStack features, the
                        latent action model's image and, when the flow head reads it, the state
    language_model_0..  the hidden states -> the hidden states after six more Qwen3-VL layers; the last part
                        returns the final hidden states and the predicted latent action
    image_features      the latent action model's image -> its image features
    actions             those, the latent action, the hidden states, the state and the noise -> the next image
                        features the latent action predicts, then the actions in robot units

Compiled as one program, its 5 GiB of weights need more memory to build than an 8 GB board has. Here each
program holds only the weights it runs, which leaves out the parts of the latent action model that only
training runs.

LaWAM's preprocessor builds the Qwen3-VL inputs with the transformers processor, which a program cannot run.
The recipe wraps that step in [`FixedPromptStep`], with the pixel values computed by the saved processor's own
image processor as the only per-frame input. The vision tower runs on the image grid of the export's frames.
The prompt is the same on every frame, so its embeddings are computed once, and no program holds the table.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, cast

import torch
from huggingface_hub.constants import SAFETENSORS_SINGLE_FILE
from safetensors.torch import load_file
from torch import Tensor

from lerobot.bundle import NOISE, ProgramRun
from lerobot.export import (
    ActionChunkRecipe,
    ChunkActions,
    FrameBatch,
    Part,
    load_processors,
    refuse_peft_adapter,
)
from lerobot.processor import (
    EnvTransition,
    PolicyProcessorPipeline,
    TransitionKey,
)
from lerobot.utils.constants import ACTION

from ..common.export_utils import PolicyPart, load_modules, parameters_on_meta
from ..common.fixed_prompt import FixedPromptStep
from ..common.qwen3_vision import qwen3_text_layers, qwen3_vl_image_embeds
from ..common.qwen_vision import FixedImageGrid
from .configuration_lawam import LaWAMConfig
from .modeling_lawam import LaWAMModel, LaWAMPolicy
from .processor_lawam import LaWAMQwenInputsProcessorStep
from .vlas.lawam import _cuda_autocast

if TYPE_CHECKING:
    from lerobot.configs import PolicyFeature
    from lerobot.export import ExportConfig

BACKEND = "model.policy_backend"
QWEN = f"{BACKEND}.vlm.model"
LANGUAGE_LAYERS_PER_PART = 6
# The tensors of the batch that `FixedPromptStep` makes the same for every frame, and the flow's inputs that are too.
PROMPT = ("attention_mask", "state_mask", "action_hz", "embodiment_id")


class LaWAMExportRecipe(ActionChunkRecipe):
    """LaWAM as a chain of small programs: see this module's documentation."""

    repeated_modules = (f"{BACKEND}.flow",)

    @classmethod
    def load(cls, cfg: ExportConfig) -> LaWAMExportRecipe:
        """The recipe, on the policy that `inference_policy` loads."""
        config = cast(LaWAMConfig, cfg.policy)
        refuse_peft_adapter(config, "LaWAM")
        config.device = cfg.backend.device
        return cls(cls.inference_policy(config), *load_processors(config), cfg)

    @staticmethod
    def inference_policy(config: LaWAMConfig) -> LaWAMPolicy:
        """The trained policy without the parts of its latent action model that only training runs.

        Prediction reads the latent action model's vision encoder and decoder; its encoder and state decoder only
        teach the policy in training. They are built without weights and dropped, so their 1.5 GiB is never read:
        an 8 GB board runs out of memory with them. The rest is built on the device, as `load_policy` builds a
        policy, and filled from the checkpoint.
        """
        from transformers.utils import cached_file

        with torch.device(config.device), parameters_on_meta():
            model = LaWAMModel(config)
        model.policy_backend.lam.encoder = None
        model.policy_backend.lam.state_decoder = None
        # torch.export cannot trace flash attention, which the VLM loads with when it can.
        model.policy_backend.vlm.set_attn_implementation("sdpa")
        model_file = cached_file(
            config.pretrained_path, SAFETENSORS_SINGLE_FILE, revision=config.pretrained_revision
        )
        weights = {name.removeprefix("model."): tensor for name, tensor in load_file(model_file).items()}
        load_modules(model, weights, ["policy_backend"], cast(str, config.device))
        return LaWAMPolicy(config, native_model=model).eval()

    def program_preprocessor(self) -> PolicyProcessorPipeline:
        """The saved preprocessor with its Qwen step wrapped in [`FixedPromptStep`]."""
        return self.with_step(
            LaWAMQwenInputsProcessorStep, lambda step: FixedPromptStep(step, _PixelValues(step))
        )

    def parts(self) -> Iterator[Part]:
        """The embedding, the language model's layers six at a time, the image features and the actions, in order."""
        policy = cast(LaWAMPolicy, self.policy)
        frame_names = list(self.features)
        preprocessor = self.program_preprocessor()
        prompt, vision_grid = self._prompt(preprocessor)
        embed = LaWAMEmbed(policy, self.frame_batch(preprocessor), prompt, vision_grid)
        depth = len(policy.model.policy_backend.vlm.model.language_model.layers)
        layers = {
            f"language_model_{i}": LaWAMLanguageModel(
                policy, range(first, min(first + LANGUAGE_LAYERS_PER_PART, depth)), prompt
            )
            for i, first in enumerate(range(0, depth, LANGUAGE_LAYERS_PER_PART))
        }
        action_dim = cast("PolicyFeature", policy.config.action_feature).shape[0]
        play = ChunkActions(self.postprocessor, self.execution_steps(), action_dim)
        actions = LaWAMActions(policy, play, prompt)
        deepstack_names = [f"deepstack_{i}" for i in range(embed.num_deepstack)]
        state_names = ["state"] if embed.reads_state else []
        runs = [ProgramRun("embed", frame_names, ["hidden", *deepstack_names, "lam_image", *state_names])]
        for name, part in layers.items():
            inputs = ["hidden", *(deepstack_names if part.layers.start < len(deepstack_names) else [])]
            runs.append(ProgramRun(name, inputs, ["hidden", *(["latent_action"] if part.last else [])]))
        inputs = ["image_features", "latent_action", "hidden", *state_names, NOISE]
        runs += [
            ProgramRun("image_features", ["lam_image"], ["image_features"]),
            ProgramRun("actions", inputs, [ACTION]),
        ]
        modules = {"embed": embed, **layers, "image_features": LaWAMImageFeatures(policy), "actions": actions}
        yield from self.partitionable_chain(modules, runs)

    def _prompt(self, preprocessor: PolicyProcessorPipeline) -> tuple[dict[str, Tensor], FixedImageGrid]:
        """What is the same for every frame: the batch's `PROMPT`, the prompt's embeddings with the queries at their
        placeholders, where its images and its action queries are, and what the vision tower derives from the image
        grid."""
        self.reset()
        backend = cast(LaWAMPolicy, self.policy).model.policy_backend
        vlm = backend.vlm
        with torch.no_grad():
            batch = preprocessor(self.observation(self.test_case().frame, self.task))
            input_ids, action_mask = batch["input_ids"], batch["act_placeholder_mask"]
            embeds = vlm.get_input_embeddings()(input_ids)
            queries = backend._prepare_queries(
                device=input_ids.device, vlm_stage_dtype=backend.model_cfg.vlm_dtype
            )
            for mask, query in zip((action_mask, batch["flow_placeholder_mask"]), queries, strict=True):
                backend._inject_queries(
                    inputs_embeds=embeds,
                    placeholder_mask=mask,
                    queries=query,
                    num_queries=len(query),
                    name="export",
                )
        prompt = {name: batch[name] for name in PROMPT} | {
            "embeds": embeds,
            "image_mask": input_ids == vlm.config.image_token_id,
            "action_positions": action_mask[0].nonzero()[:, 0],
        }
        return prompt, FixedImageGrid.build(vlm.model.visual, batch["image_grid_thw"])


class LaWAMEmbed(PolicyPart):
    """The raw frame in; the prompt's embeddings with the image features, the DeepStack features, the latent action
    model's image and the state out, as LaWAM computes them before Qwen3-VL's text model."""

    def __init__(
        self,
        policy: LaWAMPolicy,
        batch: FrameBatch,
        prompt: dict[str, Tensor],
        vision_grid: FixedImageGrid,
    ):
        super().__init__(policy, (f"{QWEN}.visual",))
        backend = policy.model.policy_backend
        self.batch = batch
        for name in ("embeds", "image_mask"):
            self.register_buffer(name, prompt[name])
        self.vision_grid = vision_grid
        self.num_deepstack = len(backend.vlm.model.visual.deepstack_visual_indexes)
        self.reads_state = backend.flow.config.use_state

    def forward(self, *frame: Tensor) -> tuple[Tensor, ...]:
        batch = self.batch(*frame)
        backend = self.policy.model.policy_backend
        with _cuda_autocast(backend.model_cfg.vlm_dtype):
            hidden, deepstack = qwen3_vl_image_embeds(
                backend.vlm.model, self.embeds, batch["pixel_values"], self.vision_grid, self.image_mask
            )
        return hidden, *deepstack, batch["primary_image"], *((batch["state"],) if self.reads_state else ())


class LaWAMLanguageModel(PolicyPart):
    """The hidden states in, and the DeepStack features its layers add; the hidden states after `layers` out.

    The last part returns the text model's final hidden states and the latent action predicted from the action
    queries' states. `prompt` is what is the same for every frame.
    """

    def __init__(self, policy: LaWAMPolicy, layers: range, prompt: dict[str, Tensor]):
        last = layers.stop == len(policy.model.policy_backend.vlm.model.language_model.layers)
        last_modules = (f"{QWEN}.language_model.norm", f"{BACKEND}.vlm_to_lam") if last else ()
        super().__init__(policy, (*(f"{QWEN}.language_model.layers.{i}" for i in layers), *last_modules))
        self.layers = layers
        self.last = last
        for name in ("attention_mask", "image_mask", "action_positions"):
            self.register_buffer(name, prompt[name])

    def forward(self, hidden: Tensor, *deepstack: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        backend = self.policy.model.policy_backend
        text = backend.vlm.model.language_model
        with _cuda_autocast(backend.model_cfg.vlm_dtype):
            hidden = qwen3_text_layers(
                text, hidden, self.attention_mask, self.image_mask, list(deepstack), self.layers
            )
            if not self.last:
                return hidden
            hidden = text.norm(hidden)
            return hidden, backend.vlm_to_lam(hidden[:, self.action_positions])


class LaWAMImageFeatures(PolicyPart):
    """The latent action model's image in; its image features out."""

    def __init__(self, policy: LaWAMPolicy):
        super().__init__(policy, (f"{BACKEND}.lam.vision_encoder",))

    def forward(self, image: Tensor) -> Tensor:
        with _cuda_autocast(torch.bfloat16):
            return self.policy.model.policy_backend.lam.extract_vision_features(image)[:, 0, :, :]


class LaWAMActions(PolicyPart):
    """The latent action model's image features, the latent action, the text model's hidden states, the state when
    the flow head reads it, and the noise in; the actions to play out, in robot units."""

    def __init__(self, policy: LaWAMPolicy, play: ChunkActions, prompt: dict[str, Tensor]):
        backend = policy.model.policy_backend
        decoder = (f"{BACKEND}.lam.decoder",) if backend.model_cfg.future_prediction else ()
        super().__init__(policy, (*decoder, f"{BACKEND}.flow"))
        self.play = play
        for name in ("attention_mask", "state_mask", "action_hz", "embodiment_id"):
            self.register_buffer(name, prompt[name])

    def forward(self, now: Tensor, latent_action: Tensor, hidden: Tensor, *inputs: Tensor) -> Tensor:
        *state, noise = inputs
        policy = self.policy
        backend = policy.model.policy_backend
        next_ = now
        if backend.model_cfg.future_prediction:
            with _cuda_autocast(torch.bfloat16):
                next_ = backend._decode_future_tokens_strict_single_query(
                    h_t=now, pred_action_emb=latent_action, source="LaWAMActions"
                )
        with _cuda_autocast(torch.float32):
            actions = backend.flow.sample_actions_cfg(
                h_t=now,
                h_t1_star=next_,
                h_vlm=hidden,
                # A flow head without a state token never reads it.
                state=state[0] if state else None,
                state_mask=self.state_mask,
                action_hz=self.action_hz,
                embodiment_id=self.embodiment_id,
                cfg_scale=float(backend.flow.config.cfg_guidance_scale),
                num_inference_steps=int(backend.flow.config.num_inference_steps),
                attention_mask=self.attention_mask == 1,
                noise=noise[None],
            )
        return self.play(policy._action_chunk(actions)[0])


class _PixelValues:
    """The pixel values LaWAM's Qwen step computes, from its processor's image processor alone."""

    def __init__(self, step: LaWAMQwenInputsProcessorStep) -> None:
        self.step = step

    def __call__(self, transition: EnvTransition) -> dict[str, torch.Tensor]:
        observation = transition.get(TransitionKey.OBSERVATION) or {}
        image_views, wrist_image_views = self.step.camera_views(observation)
        images = [
            image
            for primary, wrist in zip(image_views, wrist_image_views, strict=True)
            for image in (*primary, *wrist)
        ]
        processor, _ = self.step._ensure_processor()
        processed = processor.image_processor(
            images=images, do_rescale=False, device=images[0].device, return_tensors="pt"
        )
        return {"pixel_values": processed["pixel_values"]}
