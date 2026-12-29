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

"""Recipes: turn a trained policy into the parts a backend compiles, and the test case of its bundle."""

from __future__ import annotations

import abc
import contextlib
import functools
import json
import logging
import math
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np
import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.overrides import TorchFunctionMode

from lerobot.bundle import NOISE, ActionTokens, ProgramRun, action_difference, clean, tokenize
from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig, is_depth_map
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    NormalizerProcessorStep,
    PolicyProcessorPipeline,
    ProcessorStep,
    RenameObservationsProcessorStep,
    TransitionKey,
    UnnormalizerProcessorStep,
    bind_relative_anchor,
    create_transition,
    policy_output_to_transition,
    transition_to_policy_action,
)
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE, OBS_STR
from lerobot.utils.feature_utils import dataset_to_policy_features

from .configs import ExportConfig
from .program_check import ProgramCheck, relative_errors, rerun_limit

# `lerobot.policies` imports every policy's libraries, which a compile step does without.
if TYPE_CHECKING:
    from lerobot.datasets import LeRobotDatasetMetadata
    from lerobot.policies import PreTrainedPolicy
    from lerobot.policies.common.qwen_vision import FixedImageGrid

logger = logging.getLogger(__name__)

# In the policy's normalized action units (robot units divided by each action's spread in the training data),
# about twice the largest test case difference measured with correct compilers. Float32 bundles of ACT and
# pi0 stayed within 8.3e-6 of eager PyTorch on every frame tried, about what eager on a CPU and on a GPU
# differ by. Bfloat16 keeps 3 significant digits: GR00T and SmolVLA bundles differed from their test case by
# up to 0.036, and eager PyTorch with another attention kernel moves their actions by up to 0.05.
FLOAT32_TOLERANCE = 2e-5
BFLOAT16_TOLERANCE = 0.075
# Ten bfloat16 denoising steps amplify rounding: pi0.5's LIBERO checkpoint's TensorRT bundle differed from its test
# case by 0.11 normalized, where eager PyTorch with another attention kernel moved the same frame by 0.03. EO-1's
# TensorRT bundle differed from its test case by 0.079 on an H100, where another kernel moved it by 0.076. Another
# attention kernel moves Wall-OSS 0.5's actions by up to 0.16.
BFLOAT16_STEPS_TOLERANCE = 0.2
# TF32 rounds the inputs of float32 matrix products and convolutions to 10 bits of mantissa, 3 more than bfloat16
# keeps. With it, float32 TensorRT bundles of pi0 and pi0.5 differed from their test case 12 to 30 times less than
# their bfloat16 bundles, so the TF32 tolerance is a recipe's bfloat16 tolerance divided by this: 4.7e-3 by default.
# ACT's TF32 bundles differed by up to 1.5e-3, where a zeroed attention head moved its actions by 8.2e-3 and a layer
# scaled by 1% by 7.0e-3.
TF32_TOLERANCE_DIVISOR = 16
_TF32_STEP = 2.0**-10
# The test case takes the first random frame whose actions PyTorch plays again within the tolerance after the frame's
# state and the noise move by one rounding step, up or down at random, `TEST_FRAME_TRIES` times. On a frame where two
# choices nearly tie, rounding alone picks one or the other: EVO1's gripper on one LIBERO frame moved its bfloat16
# actions by 1.5 on 7 of 32 such steps, as much as a broken program moves them, so no compiled copy could be checked
# there. 16 tries miss such a frame about 2 times in 100. If no draw is steady, the first one stays.
TEST_FRAME_DRAWS = 8
TEST_FRAME_TRIES = 16
# A random test image blends a coarse grid of random colors (rows, columns), so it changes smoothly like a
# camera image. On independent random pixels a vision-language policy's bfloat16 actions differ more between
# two correct compilations, so the check would measure noise.
_IMAGE_CELLS = (6, 8)
# Two tasks whose first words differ, so they stay different when a tokenizer cuts them short.
_PROBE_TASKS = ("pick up the red cube", "stop")
_RANDOM_NORMAL = {torch.randn, torch.randn_like, torch.normal, Tensor.normal_}
_RANDOM_UNIFORM = {torch.rand, torch.rand_like}
_MULTINOMIAL = {torch.multinomial, Tensor.multinomial}
_RANDOM_INTEGERS = {torch.randint}


@dataclass
class Part:
    """One program of a policy.

    Args:
        name (`str`):
            The program's name, such as `model`. Not `noise`, the name of the noise draw on CUDA.
        module (`nn.Module`):
            What the program computes, on the backend's device.
        example_inputs (`tuple[Tensor, ...]`):
            Inputs to trace `module` with, on the backend's device.
        inputs (`list[str]`):
            The names of the inputs: keys of the robot's frame, `noise`, or outputs of earlier parts.
        outputs (`list[str]`):
            The names of the outputs. The last part outputs `action`.
        check (`ProgramCheck`, *optional*):
            What the compiled program must compute on its own, checked at export before the bundle's test
            case.
        compile_options (`dict[str, dict[str, Any]]`, *optional*):
            For a backend, by its `--backend.type`, settings of its compiler for this program, on top of the
            backend's own, such as `{"executorch_tensorrt": {"grouped_mm_kernel": True}}`. Values JSON can hold. An
            export with another backend leaves them out.
        operator_modules (`tuple[str, ...]`, *optional*):
            The modules that register the custom operators `module` traces to. The compile step, in another
            process, imports them before it loads the traced program.
        input_weight_modules (`tuple[str, ...]`, *optional*):
            The submodules of `module`, by name, whose weights the program takes as inputs, with or without
            `--weights_as_inputs`; `()` keeps all of them built in. A recipe sets it for weights several programs
            share, which the bundle then holds once, and for weights its backend runs faster built in. By default
            the program follows `--weights_as_inputs`: all its weights as inputs with it, none without.
        samples (`list[tuple[Tensor, ...]]`, *optional*):
            The inputs of every run of the part, which `--quantize` measures the range of the values on. By default
            `example_inputs` alone.
    """

    name: str
    module: nn.Module
    example_inputs: tuple[Tensor, ...]
    inputs: list[str]
    outputs: list[str]
    check: ProgramCheck | None = None
    compile_options: dict[str, dict[str, Any]] = field(default_factory=dict)
    operator_modules: tuple[str, ...] = ()
    input_weight_modules: tuple[str, ...] | None = None
    samples: list[tuple[Tensor, ...]] | None = None

    def __post_init__(self) -> None:
        """Refuse a reserved name, inputs without one name each, one tensor given for two, or options JSON cannot hold.

        Keeps the example inputs contiguous.
        """
        if self.name == NOISE:
            raise ValueError(
                f"A part cannot be named {NOISE}: on CUDA, a bundle draws its noise with a program so named."
            )
        if len(self.inputs) != len(self.example_inputs):
            raise ValueError(
                f"The part {self.name} has a different number of input names ({len(self.inputs)}) and "
                f"example inputs ({len(self.example_inputs)}): give each input one name."
            )
        # torch.export traces two inputs given the same tensor as one, so the program reads the last for both.
        names: dict[int, str] = {}
        for name, x in zip(self.inputs, self.example_inputs, strict=True):
            if id(x) in names:
                raise ValueError(
                    f"The part {self.name} gives one tensor for its inputs {names[id(x)]} and {name}: give each "
                    "its own, or the traced program reads one of them for both."
                )
            names[id(x)] = name
        # The trace step hands the options to the compile step, in another process, as JSON.
        try:
            json.dumps(self.compile_options)
        except TypeError as error:
            raise ValueError(
                f"The compile options of the part {self.name} must be values JSON can hold: {error}"
            ) from error
        # A traced program keeps its example inputs' memory layout, and a bundle passes every input contiguous.
        self.example_inputs = tuple(x.contiguous() for x in self.example_inputs)


@dataclass
class TestCase:
    """A frame, the starting noise, and the actions PyTorch computes for them.

    PyTorch computes them with TF32 off and with exact bfloat16 reductions, whatever its defaults on the GPU.

    Args:
        frame (`dict[str, np.ndarray]`):
            The frame as the robot sends it: uint8 HWC images and float32 arrays. For a recipe whose plan has a
            `history`, the frames of several control ticks, oldest first, stacked on a new first axis; the
            actions are those computed at the last one. For one whose plan has `first_runs`, the frames of every
            tick of several chunks from a reset.
        noise (`np.ndarray`):
            The starting noise, for a policy that takes one, or `None`. With `first_runs`, the noise of each
            chunk, stacked on a new first axis like the frames.
        actions (`np.ndarray`):
            The float32 actions to play, in robot units, shaped `[execution_steps, action_dim]`. With
            `first_runs`, the action played at each tick.
        action_scale (`np.ndarray`):
            For each action component, the robot units of one step of the policy's normalized actions, measured
            without the postprocessor's threshold steps.
        actions_mask (`np.ndarray`, *optional*):
            For a postprocessor with threshold steps, the actions the checks compare (see `with_actions_mask`).
    """

    frame: dict[str, np.ndarray]
    noise: np.ndarray | None
    actions: np.ndarray
    action_scale: np.ndarray
    actions_mask: np.ndarray | None = None


@dataclass
class TaskTokenData:
    """How a policy's task becomes the `task_embeddings` and `task_length` its parts take.

    The bundle runs any task this way, without PyTorch: see `lerobot.bundle.manifest.TaskTokens`, which also says
    what the parts take. The bundle makes both values, so the test case's frame holds neither, and it runs the
    exported task, which must be one of `known_tasks`.

    Args:
        prompt_ops (`list[list[str]]`):
            The ops that make the prompt text from the task, as `TaskTokens.prompt_ops` describes.
        tokenizer (`Path`, *optional*):
            The policy's tokenizer file, in the format of the `tokenizers` library, copied as it is. `None` for a
            bundle that runs only `known_tasks`, which then refuses any other task.
        embeddings (`Tensor`):
            The token embedding table, `[vocabulary, width]`, in float32 or bfloat16.
        known_tasks (`dict[str, list[int]]`):
            The token ids of the prompt of each task known at export, such as the dataset's tasks: what the
            tokenizer gives the text `prompt_ops` make of the task, with its special tokens, without padding
            or truncation.
        max_tokens (`int`):
            The most tokens the parts take.
    """

    prompt_ops: list[list[str]]
    tokenizer: Path | None
    embeddings: Tensor
    known_tasks: dict[str, list[int]]
    max_tokens: int


@dataclass
class ActionTokenData:
    """How the token ids a policy generates become its actions, which the bundle decodes without PyTorch.

    Args:
        tokenizer (`str`):
            The policy's FAST tokenizer, as the JSON the `tokenizers` library saves.
        spec (`ActionTokens`):
            The manifest's `action_tokens`.
    """

    tokenizer: str
    spec: ActionTokens


@dataclass
class RunPlan:
    """How the compiled parts of a bundle run, for a recipe whose parts do not simply run once in order.

    No run, in `runs` or `first_runs`, is named `noise` or runs a program so named: on CUDA, that is the noise
    draw.

    Args:
        runs (`list[ProgramRun]`, *optional*):
            The runs in order, each naming the part it runs as its program. A part may run several times, for
            example a denoising step. `None` runs each part once, in the order it was yielded, with its own
            names.
        first_runs (`list[list[ProgramRun]]`, *optional*):
            The runs of each of the first chunks after a reset, for a policy whose first chunks compute
            otherwise (see `BundleManifest.first_runs`).
        constants (`dict[str, np.ndarray]`, *optional*):
            Named arrays the runs can read, such as each step's timestep.
        task_tokens (`TaskTokenData`, *optional*):
            How the task becomes the `task_embeddings` and `task_length` the parts take, for a policy that
            reads it.
        action_tokens (`ActionTokenData`, *optional*):
            How the token ids the runs generate become the actions later runs take, for a policy that writes its
            actions as tokens.
        history (`dict[str, int]`, *optional*):
            For each key of the frame the parts read with its past values, how many frames: the parts take it
            as the last ones, oldest first, stacked on a new first axis (see `BundleManifest.history`).
        carry (`list[str]`, *optional*):
            The values the runs pass from one chunk to the next, which the `first_runs` write after a reset (see
            `BundleManifest.carry`).
    """

    runs: list[ProgramRun] | None = None
    first_runs: list[list[ProgramRun]] = field(default_factory=list)
    constants: dict[str, np.ndarray] = field(default_factory=dict)
    task_tokens: TaskTokenData | None = None
    action_tokens: ActionTokenData | None = None
    history: dict[str, int] = field(default_factory=dict)
    carry: list[str] = field(default_factory=list)


def repeated_runs(
    program: str,
    inputs: list[str],
    outputs: list[str],
    steps: Sequence[dict[str, np.ndarray]],
    start: dict[str, str] | None = None,
) -> tuple[list[ProgramRun], dict[str, np.ndarray]]:
    """The runs of a part that runs once per step, such as a denoising step, and the constants they read.

    Run `i` reads and writes the part's own `inputs` and `outputs` names, so a value the part reads and writes
    under one name, such as the sample `x`, passes from each run to the next. The first run reads
    `start[name]` in place of such an input, such as the starting `noise`. Each name in `steps[i]` is a
    constant of run `i` only, such as its timestep: the run reads it as `f"{name}_{i}"`, and the returned
    constants hold it.
    """
    runs, constants = [], {}
    for i, row in enumerate(steps):
        names = dict(start or {}) if i == 0 else {}
        names.update((name, f"{name}_{i}") for name in row)
        runs.append(ProgramRun(program, [names.get(n, n) for n in inputs], list(outputs)))
        constants.update({f"{name}_{i}": value for name, value in row.items()})
    return runs, constants


class ExportRecipe(abc.ABC):
    """Knows one kind of policy: turns it into parts and makes the test case.

    It compiles nothing, though it may trace a part another way for a backend, such as with an attention the
    backend's compiler takes.

    A policy gets its own recipe only when the default one, [`ActionChunkRecipe`], does not fit. It lives
    beside the policy's configuration, in `export_<type>.py`, as a class named like the configuration class
    with `ExportRecipe` in place of `Config`, such as `PI05ExportRecipe` for `PI05Config`.

    Args:
        policy (`PreTrainedPolicy`):
            The trained policy, in eval mode on the backend's device.
        preprocessor (`PolicyProcessorPipeline`):
            Its saved preprocessor, set to run on the backend's device.
        postprocessor (`PolicyProcessorPipeline`):
            Its saved postprocessor.
        cfg (`ExportConfig`):
            The `lerobot-export` configuration.

    A recipe that overrides `load` and `__init__`, to load its weights one part at a time, sets the attributes
    below itself; `lerobot-export` reads no other.

    **Attributes**:
        - **config** (`PreTrainedConfig`) -- The policy config, naming the frame the bundle takes.
        - **features** (`dict[str, PolicyFeature]`) -- That frame: each value the robot sends, by its name.
        - **device** (`torch.device`) -- The backend's device, where the policy runs.
        - **task** (`str | None`) -- The task the parts hold, or `None` when none was given and the policy
          reads none.
        - **tolerance** (`float`) -- The largest allowed action difference of the recipe's own checks, in
          normalized action units.
        - **bundle_tolerance** (`float`) -- The largest allowed action difference of the bundle's check of the
          test case, which the masks of thresholded actions are measured at (see `_set_tolerances`).
        - **bfloat16_tolerance** (`float`) -- The default tolerance of a bfloat16 or float16 checkpoint. A
          recipe whose policy measured more raises it, such as pi0.5's to `BFLOAT16_STEPS_TOLERANCE` for its ten
          bfloat16 denoising steps.
        - **float32_tolerance** (`float`) -- The default tolerance of a float32 checkpoint. A recipe raises it
          when correct float32 computations of its policy's own preprocessing move its actions by more, such as
          Cosmos3's, whose video canvas rounds resized values on or very near a halfway point to uint8 levels,
          when a part of its policy always runs in bfloat16, such as FLUX3's video encoder, or when rounding
          alone can move its actions by more, such as LingBot-VA's, whose denoising amplifies it over several
          chunks.
        - **tf32** (`bool`) -- The default of a backend's `tf32` setting (`ExportBackendConfig.tf32`): whether the
          programs may round float32 products to TF32. The bundle's check of a float32 checkpoint then allows at
          least `min(bfloat16_tolerance, BFLOAT16_STEPS_TOLERANCE) / TF32_TOLERANCE_DIVISOR`; the recipe's own
          checks, which compare PyTorch with PyTorch, keep `tolerance`. A recipe sets it to False when that rounding
          moves the actions of many frames by more, such as TD-MPC's, whose planner then keeps another trajectory.
        - **quantizations** (`tuple[str, ...]`) -- The `--quantize` modes the recipe applies to its own modules
          before it checks its parts, so that its checks measure the quantized parts. The backend then
          quantizes nothing at trace time.
    """

    bfloat16_tolerance: float = BFLOAT16_TOLERANCE
    float32_tolerance: float = FLOAT32_TOLERANCE
    tf32: ClassVar[bool] = True
    quantizations: ClassVar[tuple[str, ...]] = ()
    features: dict[str, PolicyFeature]
    device: torch.device

    @classmethod
    def load(cls, cfg: ExportConfig) -> ExportRecipe:
        """The recipe for the checkpoint `cfg.policy` names.

        By default it loads the whole policy. A recipe that builds its parts one at a time, to export on a
        small board, overrides this to load only what each part needs.
        """
        return cls(*load_policy(cfg), cfg)

    def __init__(
        self,
        policy: PreTrainedPolicy,
        preprocessor: PolicyProcessorPipeline,
        postprocessor: PolicyProcessorPipeline,
        cfg: ExportConfig,
    ) -> None:
        """Keep the policy, its processors and the configuration; the tolerance is `cfg`'s or the dtype's."""
        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.cfg = cfg
        self.config: PreTrainedConfig = policy.config
        self.task: str | None = None
        self._set_tolerances(cfg, _default_tolerance(policy, self.bfloat16_tolerance, self.float32_tolerance))

    def _set_tolerances(self, cfg: ExportConfig, default: float) -> None:
        """Set `tolerance`, that of the recipe's own checks, and `bundle_tolerance`, that of the bundle's check.

        `--tolerance` is for what a compiler or a quantization changes. The recipe's checks compare PyTorch with
        PyTorch, so they keep the default, except in a recipe that quantizes its own parts. Programs that round to
        TF32 get the bundle tolerance `tf32` describes.
        """
        self.bundle_tolerance = default if cfg.tolerance is None else cfg.tolerance
        self.tolerance = self.bundle_tolerance if cfg.quantize in self.quantizations else default
        self._program_step = _TF32_STEP if cfg.backend.tf32 else 0.0
        if cfg.tolerance is None and cfg.backend.tf32:
            # A recipe that loosens its bfloat16 tolerance further allows for bfloat16's rounding, which TF32 lacks.
            base = min(self.bfloat16_tolerance, BFLOAT16_STEPS_TOLERANCE)
            self.bundle_tolerance = max(self.tolerance, base / TF32_TOLERANCE_DIVISOR)

    def _read_features(self, policy_config: PreTrainedConfig) -> None:
        """Seed the random test frames, and read the frame the robot sends, which the bundle's config names."""
        self._generator = torch.Generator().manual_seed(self.cfg.seed)
        self._metadata = dataset_metadata(self.cfg)
        self.features = robot_features(policy_config, self.preprocessor, self._metadata)
        self._visual = {name for name, f in self.features.items() if f.type is FeatureType.VISUAL}
        self.config = copy(policy_config)
        self.config.input_features = self.features
        self._state_scales = self._read_state_scales()

    def _read_state_scales(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """By its name in the robot's frame, the state that the policy normalizes to 0, and its distance to 1."""
        normalizer = self.preprocessor.get_step(NormalizerProcessorStep)
        if normalizer is None:
            return {}
        unnormalizer = UnnormalizerProcessorStep(normalizer.features, normalizer.norm_map, normalizer.stats)
        renames = preprocessor_renames(self.preprocessor)
        scales = {}
        for name, shape in frame_shapes(self.features).items():
            key = renames.get(name, name)
            # An earlier step may pad the state, whose statistics then have another shape than the robot's.
            if (
                name not in self._visual
                and key in normalizer.features
                and normalizer.features[key].shape == shape
            ):
                normalized = torch.stack([torch.zeros(shape), torch.ones(shape)])
                transition = unnormalizer(create_transition(observation={key: normalized}))
                zero, one = cast(dict[str, Any], transition[TransitionKey.OBSERVATION])[key].numpy()
                scales[name] = zero, one - zero
        return scales

    def random_frame(self) -> dict[str, np.ndarray]:
        """A random frame as the robot sends it, its state in the range that the policy normalizes to -1 to 1.

        A robot in degrees hardly moves between 0 and 1, so a bfloat16 program that ignored its state would pass.
        """
        frame = random_frame(self.features, self._generator)
        for name, (zero, spread) in self._state_scales.items():
            frame[name] = zero + (2 * frame[name] - 1) * spread
        return frame

    def _moved_by_rounding(self, frame: dict[str, np.ndarray], step: float) -> dict[str, np.ndarray]:
        """`frame`, each floating point value moved by `step` of itself, up or down at random.

        A state moves by `step` of its normalized value: a program rounds that, and normalizes the state in float32.
        """
        zeros = {name: zero for name, (zero, _) in self._state_scales.items()}
        return {name: self._move(x, step, zeros.get(name, 0.0)) for name, x in frame.items()}

    def _move(self, x: np.ndarray, step: float, zero: np.ndarray | float = 0.0) -> np.ndarray:
        """`x`, each floating point value moved by `step` of its distance to `zero`, up or down at random."""
        if not np.issubdtype(x.dtype, np.floating):
            return x
        signs = torch.randint(0, 2, x.shape, generator=self._generator).numpy() * 2 - 1
        return (x + signs * step * np.abs(x - zero)).astype(x.dtype)

    def frame_batch(self, preprocessor: PolicyProcessorPipeline) -> FrameBatch:
        """The module that gives the first part the batch `preprocessor` makes of the robot's frame."""
        return FrameBatch(preprocessor, self.features, self._visual, self.task)

    def observation(self, frame: dict[str, np.ndarray], task: str | None) -> dict:
        """The frame and task as `lerobot-rollout` hands them to the preprocessor."""
        from lerobot.policies import prepare_observation_for_inference

        return prepare_observation_for_inference(dict(frame), self.device, task)

    @abc.abstractmethod
    def parts(self) -> Iterator[Part]:
        """Yield the parts in the order they run. `lerobot-export` traces and frees each before the next."""

    @abc.abstractmethod
    def test_case(self) -> TestCase:
        """The frame, noise and actions the bundle's programs must reproduce.

        `lerobot-export` asks for it once `parts` is used up, after `plan`.
        """

    def plan(self) -> RunPlan:
        """How the compiled parts run, asked once `parts` is used up. By default each part runs once."""
        return RunPlan()


class ChainRecipe(ExportRecipe):
    """A recipe that makes the programs of its policy one at a time, for a policy too large to load whole.

    `parts` makes each part with `_part`, which runs it in PyTorch, by the names of its values, on what the parts
    before it computed for two random frames. `test_case` then compares the actions of both with those of the
    policy's own `predict_action_chunk`, which `policy_actions` computes.

    In bfloat16 or TF32, `parts` first runs once more to find steady test frames. Its last part must take the denoised
    chunk, `[steps, action_dim]` in normalized units, as its first input.

    **Attributes**:
        - **policy_name** (`str`) -- The policy's name in messages.
    """

    policy_name: str
    # The shape of the noise a chunk starts from, how many of its actions the robot plays, and the rounding step of the
    # policy's dtype.
    _noise_shape: tuple[int, int]
    _steps: int
    _rounding_step: float
    # The test case's frame and noise, then another frame and noise.
    _draws: list[tuple[dict[str, np.ndarray], np.ndarray]]
    # The values of each draw that the runs read and write.
    _values: list[dict[str, Tensor]]
    # The inputs of the runs of each program, the test case's last.
    _samples: dict[str, list[tuple[Tensor, ...]]]
    _runs: list[ProgramRun]
    _constants: dict[str, np.ndarray]

    @classmethod
    def load(cls, cfg: ExportConfig) -> ChainRecipe:
        """The recipe, which holds no weights: each part loads its own."""
        recipe = cls(cfg)
        step = max(recipe._rounding_step, recipe._program_step)
        # As in `_steady_case`, a step of float32 moves the actions too little.
        if step > torch.finfo(torch.float32).eps:
            recipe._take_steadiest_draws(step)
        return recipe

    @abc.abstractmethod
    def __init__(self, cfg: ExportConfig) -> None:
        """Read all but the weights, call `_set_tolerances` and `_read_features`, and make two `_draw()` the `_draws`."""

    @abc.abstractmethod
    def policy_actions(self, cases: Sequence[TestCase]) -> list[np.ndarray] | None:
        """The actions the policy's own `predict_action_chunk` plays for the frame and noise of each case.

        `None` skips the comparison, for a policy that does not fit in memory beside the export.
        """

    def plan(self) -> RunPlan:
        """The runs `parts` recorded, and the constants they read."""
        return RunPlan(runs=self._runs, constants=self._constants)

    def _draw(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """A random frame and a random noise."""
        return self.random_frame(), torch.randn(self._noise_shape, generator=self._generator).numpy()

    def _take_steadiest_draws(self, step: float) -> None:
        """Take the two of `TEST_FRAME_DRAWS` draws whose chunk one rounding step of the inputs, `step`, moves least.

        On the others even a correct program can land as far from the policy as a broken one: on 5 of 16 random frames
        rounding alone moved the actions of a pi0.5 trained on LIBERO by more than its tolerance, up to 1.9 where its
        gripper closes a chunk step later. The parts are loaded once more for this, not the whole policy, which does not
        fit on a small board. They play every draw and two copies of it that are one rounding step away, since one copy
        alone can happen to move an unsteady draw too little.
        """
        draws = self._draws + [self._draw() for _ in range(TEST_FRAME_DRAWS - len(self._draws))]
        self._draws = draws + [
            (self._moved_by_rounding(frame, step), self._move(noise, step))
            for _ in range(2)
            for frame, noise in draws
        ]
        for part in self.parts():
            chunk = part.inputs[0]
            del part
        # The last part takes the denoised chunk, in normalized units and before any threshold of the postprocessor.
        width = cast(dict[str, PolicyFeature], self.config.output_features)[ACTION].shape[0]
        played = torch.stack([values[chunk][: self._steps, :width] for values in self._values])
        played = played.unflatten(0, (3, len(draws)))
        moves, order = (played[1:] - played[0]).abs().amax((0, 2, 3)).sort()
        logger.info(
            "One rounding step moves the chunks of the 2 test frames by %.2g and %.2g", *moves[:2].tolist()
        )
        self._draws = [draws[i] for i in order[:2].tolist()]

    def _start(self, values: dict[str, Tensor]) -> None:
        """Begin the chain, whose runs read the frame, the noise and `values`, the same for every draw."""
        self._runs, self._constants, self._samples = [], {}, defaultdict(list)
        self._values = [
            {name: torch.from_numpy(x).to(self.device) for name, x in {**frame, NOISE: noise}.items()}
            | values
            for frame, noise in self._draws
        ]

    def _run(
        self, module: nn.Module, runs: list[ProgramRun], constants: dict[str, np.ndarray] | None = None
    ) -> None:
        """Record `runs`, all of `module`, and the `constants` they read, and run them in PyTorch for both draws."""
        constants = constants or {}
        self._runs += runs
        self._constants |= constants
        held = {name: torch.from_numpy(x).to(self.device) for name, x in constants.items()}
        with torch.no_grad():
            for values in reversed(self._values):
                values |= held
                for name, inputs in run_chain({run.program: module for run in runs}, runs, values).items():
                    self._samples[name] += inputs

    def _part(
        self,
        name: str,
        module: nn.Module,
        inputs: list[str],
        outputs: list[str],
        runs: list[ProgramRun] | None = None,
        constants: dict[str, np.ndarray] | None = None,
        **options: Any,
    ) -> Part:
        """The part, after its `runs`, which read `constants`: by default one, with the part's own names."""
        self._run(module, [ProgramRun(name, inputs, outputs)] if runs is None else runs, constants)
        samples = self._samples.pop(name)
        return Part(name, module, samples[-1], inputs, outputs, samples=samples, **options)

    def _check_against_policy(self, cases: Sequence[TestCase]) -> None:
        """Refuse cases whose actions differ from `policy_actions` by more than the tolerance."""
        expected = self.policy_actions(cases)
        if expected is None:
            return
        errors = [
            action_difference(case.actions, actions, case.action_scale, case.actions_mask)
            for case, actions in zip(cases, expected, strict=True)
        ]
        # `np.max` keeps a NaN, which must fail too.
        error = float(np.max(errors))
        logger.info(
            "The parts against the whole policy: largest difference %.2e (tolerance %g)",
            error,
            self.tolerance,
        )
        if not error <= self.tolerance:
            raise ValueError(
                f"The chained parts compute other actions than {self.policy_name}'s predict_action_chunk "
                f"({error:.2e} > {self.tolerance} in normalized units), so they do not export this checkpoint "
                "correctly."
            )


class ActionChunkRecipe(ExportRecipe):
    """The default recipe: one program that does what `lerobot-rollout` does for one action chunk.

    The program takes the robot's frame (uint8 HWC images, float32 state) and, for a policy that samples
    from noise, the starting noise. If the policy seeds the same noise for every chunk, the program holds it.
    The program converts the images, runs the saved preprocessor, `predict_action_chunk` trimmed to the
    actions rollout plays, and the saved postprocessor, and returns float32 actions in robot units. It cannot
    tokenize text, so the task is tokenized once, at export, and the bundle runs only that task.

    It covers policies that keep LeRobot's contract for one chunk from the current frame,
    `PreTrainedPolicy.chunk_inference_spec`, and compute the same chunk twice from the same frame and the same
    random draws.

    **Attributes**:
        - **exact** (`bool`) -- Whether the program must compute, in PyTorch, the actions lerobot-rollout plays
          as closely as a rerun of the policy does, both with TF32 off as the export runs (rollout turns TF32 on
          by default, which moves a float32 policy's actions on a GPU a little). A recipe whose program computes
          them in another order, for example over a prompt padded to a fixed length, sets it to False, and the
          program is held to the export's tolerance alone.
        - **draw_shapes** (`list[tuple[int, ...]]`) -- The random tensors the policy draws for a chunk, in its order.
          The program's `noise` is the one draw without its sample axis, or all of them one after another, flat.
    """

    exact: bool = True
    # Policy modules run once per token or denoising step. When the graph is split, keep one copy of
    # their weights in the bundle instead of building those weights into every engine that reads them.
    repeated_modules: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        policy: PreTrainedPolicy,
        preprocessor: PolicyProcessorPipeline,
        postprocessor: PolicyProcessorPipeline,
        cfg: ExportConfig,
    ) -> None:
        """Check that the policy can be exported this way, and make the test case."""
        super().__init__(policy, preprocessor, postprocessor, cfg)
        self._steps = self.execution_steps()
        self.device = torch.device(cfg.backend.device)
        policy.to(self.device)
        floats = [p.dtype for p in policy.parameters() if p.is_floating_point()]
        self._rounding_step = max(float(torch.finfo(dtype).eps) for dtype in floats or [torch.float32])
        self._read_features(policy.config)
        frame = self.random_frame()
        self.task = self._task(frame)
        self._case = self.make_case(frame)
        self._plan = RunPlan()

    @property
    def input_names(self) -> list[str]:
        """What a chunk is computed from: the keys of the robot's frame, and `noise` for a policy that samples."""
        return [*self.features, *([NOISE] if self._noise_shape else [])]

    def parts(self) -> Iterator[Part]:
        """The one part, after checking that it computes what PyTorch does for two different frames."""
        module = _ActionChunk(
            self.program_chunk,
            self.policy,
            self.frame_batch(self.program_preprocessor()),
            self.postprocessor,
            self._steps,
            self._held_noise,
        )
        yield from self._action_program(module)

    @property
    def _automatic_partitions(self) -> bool:
        from .backends.executorch_tensorrt import ExecuTorchTensorRTConfig

        backend = self.cfg.backend
        return isinstance(backend, ExecuTorchTensorRTConfig) and backend.max_partition_size_mib is not None

    def _action_program(self, module: nn.Module) -> Iterator[Part]:
        for part in self.chain_parts({"model": module}, [ProgramRun("model", self.input_names, [ACTION])]):
            if (
                self.repeated_modules
                and self._automatic_partitions
                and self.cfg.quantize is None
                and not self.cfg.weights_as_inputs
            ):
                repeated = {self.policy.get_submodule(name) for name in self.repeated_modules}
                part.input_weight_modules = tuple(
                    name for name, child in module.named_modules() if child in repeated
                )
            yield part

    def plan(self) -> RunPlan:
        """The runs and constants `parts` gave `chain_parts`."""
        return self._plan

    def test_case(self) -> TestCase:
        """The random frame and noise, and the actions PyTorch computes for them as `lerobot-rollout` does."""
        return self._case

    def partitionable_chain(self, modules: dict[str, nn.Module], runs: list[ProgramRun]) -> Iterator[Part]:
        """A chain split only to save build memory, whose modules each run once per chunk.

        When TensorRT chooses the engine boundaries, trace through the whole chain. Keep the wrappers that
        leave unused weights out of the trace, and the same checks against the policy on both frames.
        """
        if self._automatic_partitions:
            yield from self._action_program(_ActionChain(modules, runs, self.input_names))
        else:
            yield from self.chain_parts(modules, runs)

    def chain_parts(
        self,
        modules: dict[str, nn.Module],
        runs: list[ProgramRun],
        constants: dict[str, np.ndarray] | None = None,
    ) -> Iterator[Part]:
        """One part per module, after checking that `runs` of them compute what PyTorch does for two frames.

        A run reads its inputs by name: the frame's keys, `noise` for a policy that samples, the `constants`, and
        what the runs before it wrote. The last run writes `action`.
        """
        constants = constants or {}
        self._plan = RunPlan(runs=runs, constants=constants)
        held = {name: torch.from_numpy(x).to(self.device) for name, x in constants.items()}
        samples: dict[str, list[tuple[Tensor, ...]]] = defaultdict(list)

        def run(*inputs: Tensor) -> Tensor:
            values = {**held, **dict(zip(self.input_names, inputs, strict=True))}
            for name, got in run_chain(modules, runs, values).items():
                samples[name] += got
            return values[ACTION]

        self._check_chain(run)
        named = {run.program: run for run in runs}
        for name, module in modules.items():
            inputs, outputs = named[name].inputs, named[name].outputs
            yield Part(name, module, samples[name][-1], inputs, outputs, samples=samples.pop(name))

    def program_preprocessor(self) -> PolicyProcessorPipeline:
        """The preprocessor the program runs: the saved one.

        A recipe for a policy whose preprocessor does Python work on the frame, such as building a prompt with
        a transformers processor, returns one that computes the same with tensor operations. The program is
        still checked against the saved preprocessor.
        """
        return self.preprocessor

    def with_step(
        self, step_type: type[ProcessorStep], make: Callable[[Any], ProcessorStep]
    ) -> PolicyProcessorPipeline:
        """The saved preprocessor with its one step of `step_type` replaced by `make(step)`."""
        (saved,) = self.preprocessor.get_steps(step_type)
        made = make(saved)
        steps = [made if step is saved else step for step in self.preprocessor.steps]
        return replace(self.preprocessor, steps=steps)

    def _check_chain(self, run: Callable[..., Tensor]) -> None:
        """Refuse a program, or a chain of parts, whose actions differ from the ones lerobot-rollout plays.

        `run` runs the program or the chain on the program's inputs. It is checked on the test case and on another
        random frame, or on a steady one where it differs there.
        """

        def check(case: TestCase) -> None:
            with torch.no_grad():
                actions = run(*self._inputs(case.frame, case.noise)).cpu().numpy()
            self._check_program(actions, case.actions, case.actions_mask)

        check(self._case)
        frame, noise = self._other_frame(), self._random_noise()
        try:
            check(self._masked_case(frame, noise))
        except ValueError:
            # Rounding alone may change the actions on this frame, but to find out takes many runs of the policy.
            check(self._steady_case(frame, noise))

    def _masked_case(
        self, frame: dict[str, np.ndarray], noise: np.ndarray | None, scale: np.ndarray | None = None
    ) -> TestCase:
        """The policy's actions for a frame and noise, with their mask; `scale` is the test case's by default."""
        actions = self._reference(frame, noise)
        case = TestCase(frame, noise, actions, self._case.action_scale if scale is None else scale)
        return with_actions_mask(case, self._predicted, self.postprocessor, self.bundle_tolerance)

    def _check_program(
        self, actions: np.ndarray, expected: np.ndarray, mask: np.ndarray | None = None
    ) -> None:
        """Refuse `actions` that differ from the `expected` ones where `mask` compares them."""
        difference = action_difference(actions, expected, self._case.action_scale, mask)
        logger.info(
            "Parts against the policy: largest difference %.2e (tolerance %g)", difference, self.tolerance
        )
        # Not `>`: a NaN difference must fail too.
        if not difference <= self.tolerance or (self.exact and not self._is_rerun(actions, expected)):
            allowed = (
                "a rerun may round, as `exact` asks" if self.exact else f"the tolerance {self.tolerance}"
            )
            raise ValueError(
                f"The {self.policy.config.type} policy's program computes actions {difference:.3g} normalized "
                f"units from the ones lerobot-rollout plays, more than {allowed}. Common causes: a preprocessor "
                "step reads the frame in Python, the policy keeps a value from one chunk to the next (see `carry`), "
                "it seeds a draw other than torch.randn for every chunk, or a part leaves something out."
            )

    def _is_rerun(self, again: np.ndarray, actions: np.ndarray) -> bool:
        """Whether PyTorch can compute `again` when it runs what gave `actions` a second time.

        It may round a rerun otherwise, as a part's in `ProgramCheck.measure`: in bfloat16 on an A100, LingBot-VLA
        v2 came back 0.0035 apart (relative) in 5 of about 390 calls, where 3 rounding steps allow 0.023.
        """
        ((error, _),) = relative_errors([torch.from_numpy(again)], [torch.from_numpy(actions)])
        return error <= rerun_limit(self._rounding_step)

    def predict_chunk(self, policy: PreTrainedPolicy, batch: dict[str, Any], noise: Tensor | None) -> Tensor:
        """The `[1, chunk, action]` chunk the policy predicts for a preprocessed batch, as rollout gets it.

        The policy's random draws read `noise`, or are its own without one. A recipe for a policy that predicts
        its actions with another method overrides this.
        """
        with self._replay(noise):
            output = policy.predict_action_chunk(batch)
        return transition_to_policy_action(policy_output_to_transition(output))

    def _replay(self, noise: Tensor | None) -> contextlib.AbstractContextManager[Any]:
        """Makes the policy's random draws read `noise`, if it is given: the one draw, or all of them flat."""
        if noise is None:
            return contextlib.nullcontext()
        one_draw = [noise.shape] == self.draw_shapes
        return ReplayDraws([noise] if one_draw else split_draws(noise[0], self.draw_shapes))

    def program_chunk(self, policy: PreTrainedPolicy, batch: dict[str, Any], noise: Tensor | None) -> Tensor:
        """The same chunk as the default program computes it: with `predict_chunk`, as rollout does.

        A recipe for a policy whose own way `torch.export` cannot trace overrides this. The checks compare it with
        `predict_chunk`.
        """
        return self.predict_chunk(policy, batch, noise)

    def execution_steps(self) -> int:
        """How many actions of a chunk `lerobot-rollout` plays, once the policy is known to fit this recipe."""
        try:
            return self.policy.chunk_inference_spec().execution_steps
        except ValueError as error:
            raise ValueError(
                f"This {self.policy.config.type} checkpoint cannot be exported: {error}"
            ) from error

    def make_case(self, frame: dict[str, np.ndarray]) -> TestCase:
        """The test case: a frame, a random noise if the policy draws one, and the actions PyTorch computes.

        It also sets `draw_shapes`, `_held_noise` and `_noise_shape`, which `_replay`, `parts` and `_random_noise` read,
        so an override that keeps those sets them too.
        """
        self.reset()
        predict = functools.partial(self.predict_chunk, self.policy, noise=None)
        drawn, again = (self._record_draws(frame, predict) for _ in range(2))
        one_draw = len(self.draw_shapes) == 1 and len(self.draw_shapes[0]) > 1 and self.draw_shapes[0][0] == 1
        if one_draw:
            # A program reads the one draw in its own shape, such as the first sample of a denoising loop.
            self._noise_shape = self.draw_shapes[0][1:]
        self._held_noise: Tensor | None = None
        if any(torch.equal(x, y) for x in again for y in drawn):
            # The policy seeds its generator for every chunk, so the program holds the noise and takes none. The first
            # chunk may draw more, before or after the noise, such as an encoding of the task that the policy keeps.
            # A policy that seeds only some of its draws computes another chunk each time, which `draw` refuses.
            held = again[0] if one_draw else torch.cat([draw.flatten() for draw in again])[None]
            self._held_noise, self._noise_shape = held.to(self.device), None
        case = self._steady_case(frame, self._random_noise())
        self._check_select_action(case.frame, action_pipelines(self.postprocessor)[-1], case.action_scale)
        return case

    def _steady_case(self, frame: dict[str, np.ndarray], noise: np.ndarray | None) -> TestCase:
        """The case of `frame` and `noise`, or of the next random ones whose actions rounding keeps.

        None of `_moved_copies` moves them by more than the tolerance. If no frame is that steady, it is the case of
        `frame` and `noise`, with a warning, since a compiled copy can still pass: a TensorRT bundle of a Diffusion
        policy with random weights differed by 2.6e-3 where these copies differed by 9.2e-3.
        """
        pipelines = action_pipelines(self.postprocessor)
        # The actions the checks compare: without the thresholds, if the postprocessor has any.
        checked = (
            self._reference
            if len(pipelines) == 1
            else functools.partial(self._reference, postprocess=pipelines[-1])
        )
        policy_type = self.policy.config.type
        # One bfloat16 rounding step of the inputs moved a tiny GR00T's actions by 0.006 to 0.019 (measured), more than
        # a tighter --tolerance its chain still meets, so the search never asks for less than the dtype's default.
        default = _default_tolerance(self.policy, self.bfloat16_tolerance, self.float32_tolerance)
        tolerance = max(self.bundle_tolerance, default)
        first = frame, noise
        for index in range(TEST_FRAME_DRAWS):
            if index:
                frame, noise = self._other_frame(), self._random_noise()
            actions = checked(frame, noise)
            if not np.isfinite(actions).all():
                raise ValueError(
                    f"This {policy_type} policy computes actions that are not finite for a random frame, so a "
                    "compiled copy cannot be checked against it."
                )
            if not self._is_rerun(checked(frame, noise), actions):
                raise ValueError(
                    f"This {policy_type} policy computes another chunk from the same frame and noise each time, so a "
                    "compiled copy cannot be checked against it. The export can replay only what torch.randn, "
                    "randn_like, normal, rand, rand_like, randint and multinomial draw, and a policy must seed all of "
                    "its draws or none."
                )
            scale = self._action_scale(self._predicted_width)
            for moved in self._moved_copies(frame, noise):
                difference = float((np.abs(checked(*moved) - actions) / scale).max())
                # Not `>`: a NaN difference must fail too.
                if not difference <= tolerance:
                    break
            else:
                return self._masked_case(frame, noise, scale)
            logger.info(
                "Random frame %d plays actions %.3g away once its inputs move by one rounding step, more than the "
                "tolerance %g",
                index,
                difference,
                tolerance,
            )
        logger.warning(
            "On each of %d random frames, one rounding step of the inputs moves this %s policy's actions by more than "
            "the tolerance %g. If the check of the bundle fails, give a larger --tolerance.",
            TEST_FRAME_DRAWS,
            policy_type,
            tolerance,
        )
        return self._masked_case(*first, scale)

    def _moved_copies(
        self, frame: dict[str, np.ndarray], noise: np.ndarray | None
    ) -> Iterator[tuple[dict[str, np.ndarray], np.ndarray | None]]:
        """The copies of `frame` and `noise` whose actions `_steady_case` compares, one rounding step away."""
        step = max(self._rounding_step, self._program_step)
        # A step of float32 moves an action about 1e-6 of its spread, too little to find a tie.
        for _ in range(TEST_FRAME_TRIES if step > torch.finfo(torch.float32).eps else 0):
            yield self._moved_by_rounding(frame, step), None if noise is None else self._move(noise, step)

    def _check_select_action(
        self, frame: dict[str, np.ndarray], postprocess: Callable[[Tensor], Tensor], scale: np.ndarray
    ) -> None:
        """Refuse a policy whose `select_action`, which `lerobot-rollout` calls, plays other actions than its chunks.

        The program runs only `predict_chunk`, so it would miss a filter or a state that `select_action` adds. It
        plays two chunks, as an average over chunks, such as ACT's temporal ensembling, starts with the second. Both
        sides draw from one seed, whatever noise the policy draws.
        """
        # A robot moves while it plays a chunk, so the ticks between two chunks see a frame of their own.
        between, second = self.random_frame(), self.random_frame()
        ticks = [frame, *[between] * (self._steps - 1), second]
        played = []
        with torch.no_grad(), ReplayDraws():
            torch.manual_seed(0)
            chunks = [self._chunk_after(ticks[:count], postprocess) for count in (1, len(ticks))]
            torch.manual_seed(0)
            self.reset()
            for start in (frame, second):
                # The start last: a step may keep its state, which actions relative to it start from.
                rest, batch = (self.preprocessor(self.observation(f, self.task)) for f in (between, start))
                outputs = [self.policy.select_action(dict(rest if i else batch)) for i in range(self._steps)]
                actions = [transition_to_policy_action(policy_output_to_transition(x)) for x in outputs]
                played.append(torch.cat([postprocess(action) for action in actions]).float().cpu().numpy())
        difference = float((np.abs(np.stack(played) - np.stack(chunks)) / scale).max())
        if not difference <= self.tolerance:
            raise ValueError(
                f"The {self.policy.config.type} policy's select_action, which lerobot-rollout calls, plays actions "
                f"{difference:.3g} normalized units from the chunks the program computes. Do all that select_action "
                "does to the actions in predict_action_chunk, draw random numbers with PyTorch's default generator, "
                "or write an export recipe."
            )

    def _chunk_after(
        self, frames: list[dict[str, np.ndarray]], postprocess: Callable[[Tensor], Tensor]
    ) -> np.ndarray:
        """The chunk the policy computes at the last of `frames`, with a noise it draws itself."""
        return self._reference(frames[-1], None, postprocess)

    def _action_scale(self, width: int) -> np.ndarray:
        postprocess = action_pipelines(self.postprocessor)[-1]
        # Where each action of a chunk has its own statistics, the smallest scale holds every played one.
        return measure_action_scale(
            lambda value: postprocess(torch.full((1, 1, width), value, device=self.device))[0, : self._steps]
        ).min(0)

    def _task(self, frame: dict[str, np.ndarray]) -> str | None:
        """The task the program holds: the one given, or the dataset's first for a policy that reads text."""
        if not self.cfg.task and not self._reads_task(frame):
            return None
        return export_task(self.cfg, self._metadata, self.policy.config.type)

    def _reads_task(self, frame: dict[str, np.ndarray]) -> bool:
        """Whether another task changes the preprocessed batch, or the action of a policy that reads the text itself."""
        with torch.no_grad():
            first, second = (self.preprocessor(self.observation(frame, task)) for task in _PROBE_TASKS)
        if any(
            not isinstance(second.get(name), Tensor) or not torch.equal(value, second[name])
            for name, value in first.items()
            if isinstance(value, Tensor)
        ):
            return True
        actions = []
        for task in (_PROBE_TASKS[0], *_PROBE_TASKS):
            self.reset()
            with torch.no_grad(), torch.random.fork_rng():
                torch.manual_seed(0)
                # It also fills the queues that some policies read the frame from, which `predict_chunk` does not.
                output = self.policy.select_action(self.preprocessor(self.observation(frame, task)))
                actions.append(transition_to_policy_action(policy_output_to_transition(output)).float())
        again, action, other = actions
        # The first two runs are the same, and a GPU may still round them differently.
        return bool((other - action).abs().max() > 10 * (again - action).abs().max())

    def _record_draws(
        self, frame: dict[str, np.ndarray], predict: Callable[[dict[str, Any]], Any]
    ) -> list[Tensor]:
        """What `predict` draws at random for a chunk; sets `draw_shapes`, and `_noise_shape` to all of it, flat."""
        with torch.no_grad(), ReplayDraws() as draws:
            predict(self._batch(frame))
        self.draw_shapes = draws.shapes
        self._noise_shape = (sum(map(math.prod, draws.shapes)),) if draws.shapes else None
        return draws.drawn

    def _batch(self, frame: dict[str, np.ndarray]) -> dict[str, Any]:
        """What `predict_chunk` gets for a frame: the batch the saved preprocessor makes of it."""
        return self.preprocessor(self.observation(frame, self.task))

    def _other_frame(self) -> dict[str, np.ndarray]:
        """Another random frame that the program is checked on."""
        return self.random_frame()

    def _random_noise(self) -> np.ndarray | None:
        if self._noise_shape is None:
            return None
        return torch.randn(self._noise_shape, generator=self._generator).numpy()

    def reset(self) -> None:
        """Reset the policy and its processors, as `lerobot-rollout` does before a run."""
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()

    def _reference(
        self,
        frame: dict[str, np.ndarray],
        noise: np.ndarray | None,
        postprocess: Callable[[Tensor], Tensor] | None = None,
    ) -> np.ndarray:
        """The actions `lerobot-rollout` plays for one chunk with the PyTorch policy.

        `postprocess`, such as the postprocessor without its thresholds, stands in for the postprocessor.
        """
        self.reset()
        noise_tensor = None if noise is None else torch.from_numpy(noise).to(self.device)[None]
        with torch.no_grad():
            predicted = self.predict_chunk(self.policy, self._batch(frame), noise_tensor)
            # The action scale is measured at this width: a policy may pad its actions, as EVO1 does.
            self._predicted, self._predicted_width = predicted, predicted.shape[-1]
            # The whole chunk, since each of its actions may have statistics of its own.
            actions = (postprocess or self.postprocessor)(predicted)
        return actions[0, : self._steps].float().cpu().numpy()

    def _inputs(self, frame: dict[str, np.ndarray], noise: np.ndarray | None) -> tuple[Tensor, ...]:
        arrays = [*frame.values(), *([] if noise is None else [noise])]
        # Copies, since a policy may write into its inputs.
        return tuple(torch.tensor(x, device=self.device) for x in arrays)


class StatefulChunkRecipe(ActionChunkRecipe):
    """[`ActionChunkRecipe`] for a policy that keeps values from one chunk to the next.

    A subclass gives the plan that runs its programs for a chunk and names what the bundle keeps for the next one
    (`plan`, asked first), and the programs (`modules`). The test case plays the first chunks after a reset, tick by
    tick, with the policy's own `select_action`. Before the programs are traced, the plan is played as the bundle plays
    it, on the test case and on other random frames and noise, and must give the same actions within the tolerance.

    **Attributes**:
        - **draw_shapes** (`list[tuple[int, ...]]`) -- The random tensors the policy draws for a chunk, in its order.
          The `noise` of a chunk holds them flat, even a single one, and `split_draws` gives them back.
    """

    # On a GPU the programs and the policy may sum in other orders.
    exact = False

    @property
    def chunks(self) -> int:
        """How many chunks the test case plays: the plan's first ones, and two, so one reads what a later one left."""
        return len(self.plan().first_runs) + 2

    @abc.abstractmethod
    def modules(self) -> dict[str, nn.Module]:
        """What each program computes, by the program's name. One that no run of `plan` names is left out."""

    @abc.abstractmethod
    def plan(self) -> RunPlan:
        """The runs of a chunk, those of the first chunks after a reset, and what the bundle keeps for the next."""

    def make_case(self, frame: dict[str, np.ndarray]) -> TestCase:
        """The test case, after recording what the policy draws at random for a chunk."""
        self.reset()
        self._record_draws(frame, self.policy.select_action)
        return self._played_case([frame, *self.random_ticks()[1:]])

    def random_ticks(self) -> list[dict[str, np.ndarray]]:
        """Random frames for every control tick of the test case."""
        return [self.random_frame() for _ in range(self.chunks * self._steps)]

    def rollout(self, ticks: list[dict[str, np.ndarray]], task: str | None = None) -> np.ndarray:
        """The action `lerobot-rollout` plays at each of `ticks` from a reset, for `task` or the exported one."""
        # So that actions relative to the state keep the state their chunk started from, as `lerobot-rollout` does.
        bind_relative_anchor(self.policy, self.preprocessor)
        self.reset()
        played = []
        with torch.no_grad():
            for frame in ticks:
                batch = self.preprocessor(self.observation(frame, self.task if task is None else task))
                output = policy_output_to_transition(self.policy.select_action(batch))
                action = transition_to_policy_action(output)
                self._predicted_width = action.shape[-1]
                played.append(self.postprocessor(action)[0].float().cpu().numpy())
        actions = np.stack(played)
        if not np.isfinite(actions).all():
            raise ValueError(
                f"This {self.policy.config.type} policy computes actions that are not finite for random frames, "
                "so a compiled copy cannot be checked against it."
            )
        return actions

    def _played_case(self, ticks: list[dict[str, np.ndarray]]) -> TestCase:
        """`ticks`, a random noise for each of their chunks, and the action the policy plays at each tick."""
        noise = None
        draws: list[Tensor] = []
        if self._noise_shape is not None:
            noise = np.stack([self._random_noise() for _ in range(self.chunks)])
            # A copy, since a policy may write into what it draws.
            for chunk in torch.tensor(noise, device=self.device):
                draws += split_draws(chunk, self.draw_shapes)
        with ReplayDraws(draws):
            actions = self.rollout(ticks)
        stacked = {name: np.stack([tick[name] for tick in ticks]) for name in self.features}
        return TestCase(stacked, noise, actions, self._action_scale(self._predicted_width))

    def parts(self) -> Iterator[Part]:
        """One part per program, after checking that they play the policy's actions as the bundle runs them."""
        modules, plan = self.modules(), self.plan()
        samples: dict[str, list[tuple[Tensor, ...]]] = {}
        # A part is traced with the inputs of its last run, which reads what the chunks before it left.
        for case in (self._case, self._played_case(self.random_ticks())):
            actions = play_from_reset(modules, plan, case.frame, case.noise, samples, self.device)
            self._check_program(actions, case.actions)
        if self.cfg.quantize is None:
            # Only a quantizer reads the inputs of the other runs, gigabytes for LingBot-VA.
            samples = {name: inputs[-1:] for name, inputs in samples.items()}
        runs = {run.program: run for chunk in (*plan.first_runs, plan.runs or []) for run in chunk}
        for name, module in modules.items():
            if name in runs:
                run, inputs = runs[name], samples.pop(name)
                yield Part(name, module, inputs[-1], run.inputs, run.outputs, samples=inputs)


class VisionGridRecipe(ActionChunkRecipe):
    """[`ActionChunkRecipe`] for a policy whose vision tower exports on a fixed image grid.

    A Qwen-VL vision tower reads its image grid (`image_grid_thw`) on the host, which `torch.export` cannot
    trace, so the program gives the policy what the tower derives from the grid as `vision_grid`. The recipe
    builds it from the first batch the program sees, in the checks before the export.
    """

    _vision_grid: FixedImageGrid | None = None

    @abc.abstractmethod
    def vision_tower(self, policy: PreTrainedPolicy) -> nn.Module:
        """The vision tower that reads the grid."""

    def program_chunk(self, policy: PreTrainedPolicy, batch: dict[str, Any], noise: Tensor | None) -> Tensor:
        """The policy's chunk, with its vision tower on the grid of the first batch."""
        from lerobot.policies.common.qwen_vision import FixedImageGrid

        if self._vision_grid is None:
            self._vision_grid = FixedImageGrid.build(self.vision_tower(policy), batch["image_grid_thw"])
        options: dict[str, Any] = {"vision_grid": self._vision_grid}
        with self._replay(noise):
            output = policy.predict_action_chunk(batch, **options)
        return transition_to_policy_action(policy_output_to_transition(output))


class FrameBatch(nn.Module):
    """The robot's frame in, as the robot sends it; the batch the policy's preprocessor makes of it out.

    The first part of a recipe starts with it. The task is text, so the program holds what the preprocessor makes
    of it.
    """

    def __init__(
        self,
        preprocessor: PolicyProcessorPipeline,
        frame_names: Iterable[str],
        visual: set[str],
        task: str | None,
    ) -> None:
        """Take the values `frame_names` name, of which `visual` are uint8 images."""
        super().__init__()
        self.preprocessor = preprocessor
        self.frame_names = list(frame_names)
        self.visual = visual
        self.task = task or ""

    def forward(self, *frame: Tensor) -> dict[str, Any]:
        """The preprocessor's batch for the values of one frame."""
        observation: dict[str, Any] = {
            name: to_policy_input(x, name in self.visual)
            for name, x in zip(self.frame_names, frame, strict=True)
        }
        return self.preprocessor({**observation, "task": self.task, "robot_type": ""})


class _ActionChunk(nn.Module):
    """The program of [`ActionChunkRecipe`]: the robot's frame, and the noise if any, in; the actions out."""

    def __init__(
        self,
        predict_chunk: Callable[[PreTrainedPolicy, dict[str, Any], Tensor | None], Tensor],
        policy: PreTrainedPolicy,
        batch: FrameBatch,
        postprocessor: PolicyProcessorPipeline,
        execution_steps: int,
        noise: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.predict_chunk = predict_chunk
        self.policy = policy
        self.batch = batch
        self.postprocessor = postprocessor
        self.execution_steps = execution_steps
        self.noise = noise

    def forward(self, *inputs: Tensor) -> Tensor:
        frame = inputs[: len(self.batch.frame_names)]
        noise = inputs[-1][None] if len(inputs) > len(frame) else self.noise
        actions = self.predict_chunk(self.policy, self.batch(*frame), noise)
        return self.postprocessor(actions[:, : self.execution_steps])[0].float()


class _ActionChain(nn.Module):
    """Run all parts of one action chunk inside a single trace."""

    def __init__(self, modules: dict[str, nn.Module], runs: list[ProgramRun], inputs: list[str]) -> None:
        super().__init__()
        self.parts = nn.ModuleDict(modules)
        self.runs = runs
        self.inputs = inputs

    def forward(self, *inputs: Tensor) -> Tensor:
        values = dict(zip(self.inputs, inputs, strict=True))
        run_chain(dict(self.parts.items()), self.runs, values)
        return values[ACTION]


def run_chain(
    modules: Mapping[str, nn.Module], runs: Sequence[ProgramRun], values: dict[str, Tensor]
) -> dict[str, list[tuple[Tensor, ...]]]:
    """Run `modules` in PyTorch as a bundle runs `runs`, each run's outputs joining `values` by their names.

    Returns the inputs each program got, run by run.
    """
    samples: dict[str, list[tuple[Tensor, ...]]] = defaultdict(list)
    for run in runs:
        inputs = tuple(values[name] for name in run.inputs)
        samples[run.program].append(inputs)
        outputs = modules[run.program](*inputs)
        values.update(zip(run.outputs, outputs if isinstance(outputs, tuple) else (outputs,), strict=True))
    return samples


def play_from_reset(
    modules: Mapping[str, nn.Module],
    plan: RunPlan,
    frames: dict[str, np.ndarray],
    noise: np.ndarray | None,
    samples: dict[str, list[tuple[Tensor, ...]]],
    device: torch.device,
) -> np.ndarray:
    """The action `modules` play at each tick of `frames` from a reset, run as the bundle runs `plan`.

    `noise` holds the noise of each chunk. The plan's constants must also hold what the bundle makes of the task. The
    inputs each program gets in the last chunk that runs it are kept in `samples`, run by run.
    """
    chunk_runs = [*plan.first_runs, cast(list[ProgramRun], plan.runs)]
    held = {name: torch.from_numpy(value).to(device) for name, value in plan.constants.items()}
    past: dict[str, deque[Tensor]] = {name: deque(maxlen=size) for name, size in plan.history.items()}
    carried: dict[str, Tensor] = {}
    ticks = len(next(iter(frames.values())))
    actions: list[np.ndarray] = []
    chunk = 0
    with torch.no_grad():
        for tick in range(ticks):
            # Copies, since a module may write into its inputs.
            frame = {name: torch.tensor(value[tick], device=device) for name, value in frames.items()}
            for name, kept in past.items():
                kept.extend([frame[name]] * (1 if kept else plan.history[name]))
            if tick == len(actions):
                stacked = {name: torch.stack(list(kept)) for name, kept in past.items()}
                values = {**held, **carried, **frame, **stacked}
                if noise is not None:
                    values[NOISE] = torch.tensor(noise[chunk], device=device)
                runs = chunk_runs[min(chunk, len(chunk_runs) - 1)]
                # Those of the chunk before go first: LingBot-VA's take gigabytes.
                samples.update((run.program, []) for run in runs)
                samples.update(run_chain(modules, runs, values))
                actions.extend(values[ACTION].cpu().numpy())
                carried = {name: values[name] for name in plan.carry if name in values}
                chunk += 1
    return np.stack(actions[:ticks])


class ReplayDraws(TorchFunctionMode):
    """Makes the random draws of what runs while it is active read a given noise, one draw after another.

    A compiled program cannot draw random numbers the way PyTorch does, so a policy's randomness becomes the
    program's `noise` input, which the bundle draws from a standard normal. The k-th draw reads `noise[k]`:

    - a random normal tensor is `noise[k]` itself, or `mean + std * noise[k]` for `torch.normal(mean, std)` and
      `Tensor.normal_(mean, std)`, which also writes it into its tensor;
    - a random uniform tensor is `erf(noise[k] / sqrt(2)) / 2 + 0.5`, which is uniform on (0, 1);
    - a multinomial draw of one category per row is made the way PyTorch makes it, `argmax(p / q)` with `q`
      exponentially distributed, and takes `q = (a**2 + b**2) / 2` from the two halves of `noise[k]`, shaped
      `[2, *p.shape]`;
    - a random integer tensor `torch.randint(low, high, size)` draws each value like a category of
      `high - low` equally likely ones, reading `noise[k]` shaped `[2, *size, high - low]`.

    Without a noise, the draws use their own generators, and `shapes` and `drawn` record the noise each read, on the
    CPU. For a uniform draw, or a normal one with a mean and std, `drawn` holds the numbers it gave.

    Args:
        noise (`Tensor` or `Sequence[Tensor]`, *optional*):
            The draws, stacked on the first axis, or one tensor per draw for draws of different shapes.
    """

    def __init__(self, noise: Tensor | Sequence[Tensor] | None = None) -> None:
        """Read the draws from `noise`, or make them as usual and record their shapes without one."""
        super().__init__()
        self.noise = noise
        self.shapes: list[tuple[int, ...]] = []
        self.drawn: list[Tensor] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        """Run `func`, reading it from the noise if it is a random draw."""
        kwargs = kwargs or {}
        if kwargs.get("out") is not None:
            # Not replayed, so the export refuses a policy that draws into `out`.
            return func(*args, **kwargs)
        if func is Tensor.normal_ and self.noise is not None:
            # Not drawn first: writing into a drawn tensor keeps a random operation ExecuTorch cannot lower.
            tensor = args[0]
            mean, std = self._mean_and_std(args[1:], kwargs)
            return tensor.copy_(mean + std * self._next(tuple(tensor.shape)).to(tensor))
        if func in _MULTINOMIAL:
            probs = args[0] if args else kwargs["input"]
            if (args[1] if len(args) > 1 else kwargs.get("num_samples")) != 1:
                raise ValueError("Only a multinomial draw of one category per row can read the noise.")
            first, second = self._next((2, *probs.shape), probs.device, kwargs.get("generator"))
            return torch.argmax(probs / ((first * first + second * second) / 2), dim=-1, keepdim=True)
        if func in _RANDOM_INTEGERS:
            low, high, size = _integer_range(args, kwargs)
            if high - low > 1 << 16:
                raise ValueError(f"torch.randint can be replayed for up to 65536 values, not {high - low}.")
            first, second = self._next((2, *size, high - low), kwargs.get("device"), kwargs.get("generator"))
            # The multinomial draw above with equal probabilities: the smallest exponential wins.
            picked = torch.argmin(first * first + second * second, dim=-1)
            return (low + picked).to(kwargs.get("dtype") or torch.int64)
        result = func(*args, **kwargs)
        if func in _RANDOM_NORMAL | _RANDOM_UNIFORM:
            if self.noise is None:
                self.shapes.append(tuple(result.shape))
                # A copy, since the policy may change its draw in place.
                self.drawn.append(result.to("cpu", copy=True))
            else:
                dtype, result = result.dtype, self._next(tuple(result.shape))
                if func in _RANDOM_UNIFORM:
                    result = torch.special.erf(result / math.sqrt(2)) / 2 + 0.5
                # A copy, which the policy may change in place. It stays on the noise's device, or a program would copy
                # the noise of a policy that draws on the CPU there and back.
                result = result.to(dtype, copy=True)
                if func is torch.normal:
                    mean, std = self._mean_and_std(args, kwargs)
                    result = mean + std * result
        return result

    @staticmethod
    def _mean_and_std(args: tuple, kwargs: dict[str, Any]) -> tuple[Any, Any]:
        """The `mean` and `std` of `torch.normal(*args, **kwargs)` or of `tensor.normal_(*args, **kwargs)`."""
        given = {"mean": 0.0, "std": 1.0, **dict(zip(("mean", "std"), args, strict=False)), **kwargs}
        return given["mean"], given["std"]

    def _next(
        self, shape: tuple[int, ...], device: Any = None, generator: torch.Generator | None = None
    ) -> Tensor:
        """What the next draw reads: its part of the noise, or without one a new noise from its `generator`."""
        drawn = len(self.shapes)
        if self.noise is None:
            self.shapes.append(shape)
            noise = torch.randn(shape, device=device, generator=generator)
            self.drawn.append(noise.cpu())
            return noise
        if drawn == len(self.noise):
            raise ValueError(
                f"Draw {drawn} reads noise shaped {list(shape)}, but the noise holds only {len(self.noise)} draws."
            )
        if tuple(self.noise[drawn].shape) != shape:
            raise ValueError(
                f"Draw {drawn} reads noise shaped {list(shape)}, but the noise holds "
                f"{list(self.noise[drawn].shape)} for it."
            )
        self.shapes.append(shape)
        return self.noise[drawn]


def split_draws(noise: Tensor, shapes: Sequence[tuple[int, ...]]) -> list[Tensor]:
    """The random tensors of `shapes`, read one after another from the flat `noise`."""
    pieces = noise.split([math.prod(shape) for shape in shapes])
    return [piece.view(shape) for piece, shape in zip(pieces, shapes, strict=True)]


def _integer_range(args: tuple, kwargs: dict[str, Any]) -> tuple[int, int, tuple[int, ...]]:
    """The `low`, `high` and `size` of a call `torch.randint(high, size)` or `torch.randint(low, high, size)`."""
    named = {"low", "high", "size"} & kwargs.keys()
    order = ("low", "high", "size") if len(args) + len(named) == 3 else ("high", "size")
    values = {"low": 0, **dict(zip(order, args, strict=False)), **{name: kwargs[name] for name in named}}
    return values["low"], values["high"], tuple(values["size"])


def _default_tolerance(
    policy: PreTrainedPolicy, bfloat16_tolerance: float, float32_tolerance: float
) -> float:
    if any(p.dtype in (torch.bfloat16, torch.float16) for p in policy.parameters()):
        return bfloat16_tolerance
    return float32_tolerance


def preprocessor_renames(preprocessor: PolicyProcessorPipeline) -> dict[str, str]:
    """The observation renames the saved preprocessor makes, old name to the name its last rename gives."""
    renames: dict[str, str] = {}
    for step in preprocessor.get_steps(RenameObservationsProcessorStep):
        # A later rename reads the names the earlier ones made, as the pipeline runs them.
        renames = {old: step.rename_map.get(new, new) for old, new in renames.items()} | {
            old: new for old, new in step.rename_map.items() if old not in renames
        }
    return renames


def action_pipelines(postprocessor: PolicyProcessorPipeline) -> list[PolicyProcessorPipeline]:
    """`postprocessor`, then, if it thresholds an action, the same pipeline without its threshold steps.

    A step that turns an action into one of a few values, such as a LIBERO gripper into -1 or 1, has a
    `without_threshold` method: the step that computes the same without the threshold, or `None` when the whole
    step is the threshold. Where an action nearly ties at a threshold, rounding alone picks one side or the other,
    so the checks leave it out (see `with_actions_mask`), and an action's scale is measured without the threshold.
    """
    steps = [s.without_threshold() if hasattr(s, "without_threshold") else s for s in postprocessor.steps]
    if all(new is old for new, old in zip(steps, postprocessor.steps, strict=True)):
        return [postprocessor]
    return [postprocessor, replace(postprocessor, steps=[s for s in steps if s is not None])]


def actions_mask(
    play: Callable[[float], np.ndarray], actions: np.ndarray, continuous: np.ndarray, tolerance: float
) -> np.ndarray:
    """Where the checks compare the played `actions` besides the `continuous` ones.

    `play(shift)` gives the played actions of the test case's chunk moved by `shift` normalized units. An action
    no threshold set equals its continuous one; a thresholded one is compared where moving the chunk by
    `tolerance` either way leaves it as it is, so that a wrongly compiled threshold still fails.
    """
    return ((play(tolerance) == actions) & (play(-tolerance) == actions)) | (actions == continuous)


def with_actions_mask(
    case: TestCase, chunk: Tensor, postprocessor: PolicyProcessorPipeline, tolerance: float
) -> TestCase:
    """`case` with the mask of the actions the checks compare, for a postprocessor with threshold steps.

    `chunk` is the policy's one that gave the case's actions. Another run could round otherwise, and each action that
    differs between two runs would count as one at a threshold.
    """
    pipelines = action_pipelines(postprocessor)
    if len(pipelines) == 1:
        return case

    def play(pipeline: PolicyProcessorPipeline, shift: float = 0.0) -> np.ndarray:
        with torch.no_grad():
            return pipeline(chunk + shift)[0, : len(case.actions)].float().cpu().numpy()

    mask = actions_mask(lambda shift: play(postprocessor, shift), case.actions, play(pipelines[1]), tolerance)
    return replace(case, actions_mask=mask)


class ChunkActions(nn.Module):
    """The denoised actions in, the actions to play out, in robot units.

    A policy trained on actions relative to the state turns them back around the robot's state. The policy's
    postprocessor adds the state its preprocessor cached in Python, which a program would hold as a constant,
    so this module takes the state as an input and caches that for the postprocessor.
    """

    def __init__(self, postprocessor: PolicyProcessorPipeline, execution_steps: int, action_dim: int):
        """Play the first `execution_steps` actions of `action_dim` each through `postprocessor`."""
        super().__init__()
        absolute = next((s for s in postprocessor.get_steps(AbsoluteActionsProcessorStep) if s.enabled), None)
        self.relative_step = absolute.relative_step if absolute else None
        self.postprocessor = postprocessor
        self.execution_steps = execution_steps
        self.action_dim = action_dim

    @property
    def reads_state(self) -> bool:
        """Whether the module takes the robot's state, for a policy trained on actions relative to it."""
        return self.relative_step is not None

    def forward(self, actions: Tensor, *state: Tensor) -> Tensor:
        """The actions, and the robot's state for a policy trained on actions relative to it."""
        if self.relative_step is not None:
            (anchor,) = state
            self.relative_step(create_transition(observation={OBS_STATE: anchor[None]}))
        # The whole chunk, since each of its actions may have statistics of its own.
        return self.postprocessor(actions[None, :, : self.action_dim])[0, : self.execution_steps].float()


def robot_features(
    config: PreTrainedConfig,
    preprocessor: PolicyProcessorPipeline,
    metadata: LeRobotDatasetMetadata | None = None,
) -> dict[str, PolicyFeature]:
    """The arrays of the robot's frame: the policy's inputs, or the dataset's observations that become them."""
    # The policy fills its empty camera slots itself, so the robot does not send them. G0.5 calls such a slot
    # `empty_<index>`, one of the cameras it can do without.
    optional = set(getattr(config, "optional_camera_keys", ()))
    empty = {f"{OBS_IMAGES}.empty_camera_{i}" for i in range(getattr(config, "empty_cameras", 0))}
    empty |= {name for name in optional if name.startswith(f"{OBS_IMAGES}.empty_")}
    inputs = {name: f for name, f in (config.input_features or {}).items() if name not in empty}
    if metadata is None:
        return inputs
    renames = preprocessor_renames(preprocessor)
    features = dataset_to_policy_features(metadata.features)
    kept = {
        name: f
        for name, f in features.items()
        if name.startswith(f"{OBS_STR}.") and renames.get(name, name) in inputs
    }
    missing = set(inputs) - optional - {renames.get(name, name) for name in kept}
    # The statistics that training saved name its cameras, in older releases as the dataset does. A SmolVLA or pi0.5
    # fine-tuned on fewer cameras than its base model had keeps the slots of the others.
    normalizer = preprocessor.get_step(NormalizerProcessorStep)
    trained = set(normalizer.stats or ()) if normalizer else set()
    trained |= {renames.get(name, name) for name in trained}
    cameras = {name for name, f in inputs.items() if f.type is FeatureType.VISUAL}
    if cameras & trained and (untrained := sorted(missing & cameras - trained)):
        logger.warning("The policy trained without %s, so the export leaves these cameras out.", untrained)
        missing -= set(untrained)
    if missing:
        raise ValueError(
            f"The dataset gives nothing the policy reads as {sorted(missing)}, even after its preprocessor's renames "
            f"({renames}). The dataset has {sorted(features)}."
        )
    depth = sorted(name for name in kept if is_depth_map(metadata.features[name]))
    if depth:
        raise ValueError(
            f"The policy reads the depth maps {depth}, which an export cannot take: its programs read "
            "every image as 8-bit and divide it by 255, while a robot sends depth as 16-bit millimeters."
        )
    return kept


def dataset_metadata(cfg: ExportConfig) -> LeRobotDatasetMetadata | None:
    """The metadata of the dataset `--dataset.repo_id` names, if any."""
    if cfg.dataset is None:
        return None
    from lerobot.datasets import is_bucket_root, load_dataset_metadata

    dataset = cfg.dataset
    # As training loads it, so a dataset in a storage bucket or under a remote root is found too.
    root, repo_type = dataset.root, dataset.repo_type
    if dataset.streaming and is_bucket_root(dataset.repo_id, root):
        root, repo_type = None, "bucket"
    return load_dataset_metadata(
        dataset.repo_id,
        root=root,
        revision=dataset.revision,
        repo_type=repo_type,
        storage_options=dataset.storage_options,
        subfolder=dataset.subfolder,
    )


def export_task(cfg: ExportConfig, metadata: LeRobotDatasetMetadata | None, policy_type: str) -> str:
    """The task to export for a policy that reads one: the one given, or the dataset's first."""
    if cfg.task:
        return cfg.task
    if metadata is None:
        raise ValueError(
            f"This {policy_type} policy reads the task: give the one to export with --task, or its dataset "
            "with --dataset.repo_id."
        )
    # A dataset without episodes has no tasks.
    tasks = [] if metadata.tasks is None else [str(task) for task in metadata.tasks.index]
    if not tasks:
        raise ValueError(
            f"This {policy_type} policy reads the task, and its dataset has none: give the one to export "
            "with --task."
        )
    if len(tasks) > 1:
        logger.warning(
            "No --task given: exporting the dataset's first task, %r, of %d.", tasks[0], len(tasks)
        )
    return tasks[0]


def known_task_tokens(
    cfg: ExportConfig,
    metadata: LeRobotDatasetMetadata | None,
    task: str,
    prompt_ops: list[list[str]],
    tokenizer_file: Path,
    margin: int,
    limit: int | None = None,
) -> tuple[dict[str, list[int]], int]:
    """The token ids of the tasks known at export, the exported `task` first, and the bundle's token budget.

    The budget is `--max_task_tokens`, or the longest known task with `margin` tokens to spare, and at most `limit`,
    the room the policy's prompt has. A dataset task that does not fit is left out; one the exporter named is refused.
    """
    # A dataset without episodes has no tasks.
    tasks = None if metadata is None else metadata.tasks
    names = dict.fromkeys([task, *([] if tasks is None else map(str, tasks.index)), *cfg.known_tasks])
    ids = dict(zip(names, tokenize(tokenizer_file, [clean(prompt_ops, name) for name in names]), strict=True))
    budget = cfg.max_task_tokens or max(map(len, ids.values())) + margin
    if limit is not None:
        if (cfg.max_task_tokens or 1) > limit:
            raise ValueError(f"The task must fit in the policy's prompt: at most {limit} tokens.")
        budget = min(budget, limit)
    too_long = {name: len(tokens) for name, tokens in ids.items() if len(tokens) > budget}
    if named := {name: count for name, count in too_long.items() if name in (task, *cfg.known_tasks)}:
        raise ValueError(f"These tasks take more than the {budget} tokens of --max_task_tokens: {named}.")
    if too_long:
        logger.warning("Left out these dataset tasks, longer than %d tokens: %s", budget, list(too_long))
    return {name: tokens for name, tokens in ids.items() if name not in too_long}, budget


def frame_shapes(features: dict[str, PolicyFeature]) -> dict[str, tuple[int, ...]]:
    """The shape of each array of the robot's frame: height, width and channels for an image.

    An image feature is channels first, except in the checkpoints that record it channels last, as its shape
    shows.
    """
    return {
        name: _image_shape(f.shape) if f.type is FeatureType.VISUAL else tuple(f.shape)
        for name, f in features.items()
    }


def _image_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    if shape[-1] in (1, 3) and shape[0] not in (1, 3):
        return tuple(shape)
    channels, height, width = shape
    return height, width, channels


def random_frame(features: dict[str, PolicyFeature], generator: torch.Generator) -> dict[str, np.ndarray]:
    """A random frame as the robot sends it: uint8 HWC images and float32 arrays."""
    frame = {}
    for name, shape in frame_shapes(features).items():
        if features[name].type is FeatureType.VISUAL:
            height, width, channels = shape
            coarse = torch.rand(1, channels, *_IMAGE_CELLS, generator=generator) * 255
            image = nn.functional.interpolate(coarse, size=(height, width), mode="bilinear")
            frame[name] = image[0].permute(1, 2, 0).round().to(torch.uint8).contiguous().numpy()
        else:
            frame[name] = torch.rand(shape, generator=generator).numpy()
    return frame


def to_policy_input(x: Tensor, visual: bool) -> Tensor:
    """What `prepare_observation_for_inference` does to one array of the robot's frame, as tensor operations."""
    return ((x.float() / 255).permute(2, 0, 1).contiguous() if visual else x).unsqueeze(0)


def measure_action_scale(actions_at: Callable[[float], Tensor]) -> np.ndarray:
    """Robot units per normalized unit for each action.

    `actions_at(value)` gives the robot actions for normalized actions that all equal `value`; it is asked for 0
    and 1.
    """
    with torch.no_grad():
        low, high = (actions_at(value).float().cpu().numpy() for value in (0.0, 1.0))
    # A joint that hardly moved in the training data has almost no spread, and float32 rounding of its value would
    # then read as a large difference: 3 steps of float32 stay within `FLOAT32_TOLERANCE` of this floor.
    return np.maximum(np.abs(high - low), 2e-2 * np.abs(low) + 1e-6).astype(np.float32)


_CGROUP = Path("/proc/self/cgroup")
_CGROUPS = Path("/sys/fs/cgroup")


def _available_memory() -> int:
    """Bytes new allocations can use without swapping (page cache counts).

    In a container or another cgroup with a cgroup v2 memory limit, the room that limit leaves, if it is less.
    """
    import psutil  # Only the `export` extra brings it.

    available, room = psutil.virtual_memory().available, _cgroup_room()
    return available if room is None else min(available, room)


def _cgroup_room() -> int | None:
    """Bytes left under the tightest cgroup v2 memory limit of this process and its parents, or None.

    Inactive page cache, which the cgroup counts as used and the kernel drops first, counts as room.
    """
    try:
        group = next(line[3:] for line in _CGROUP.read_text().splitlines() if line.startswith("0::"))
    except (OSError, StopIteration):
        return None
    rooms = []
    path = _CGROUPS / group.lstrip("/")
    while path.is_relative_to(_CGROUPS):
        try:
            limit = (path / "memory.max").read_text().strip()
            if limit != "max":
                stats = dict(line.split() for line in (path / "memory.stat").read_text().splitlines())
                used = int((path / "memory.current").read_text()) - int(stats.get("inactive_file", 0))
                rooms.append(max(int(limit) - used, 0))
        except (OSError, ValueError):
            pass
        path = path.parent
    return min(rooms, default=None)


# Building a policy in float32 and then loading a bfloat16 checkpoint into it peaks at 2.45 times the checkpoint's
# size (measured on pi0.5); the rest is room for the activations. pi0 and pi0.5 stream their checkpoint instead,
# at about 1.2 times, but fall back to that load for a checkpoint that lacks one of their weights.
WHOLE_POLICY_PEAK = 3


def whole_policy_fits(
    model_file: Path, device: torch.device, policy_name: str, float32: bool = False
) -> bool:
    """Whether the whole policy fits in memory beside the export, to check the test case against it.

    It needs `WHOLE_POLICY_PEAK` times its checkpoint's size in the host's memory and, on a CUDA device, in the
    GPU's free memory too. With `float32`, the size counts the checkpoint's bfloat16 and float16 weights in
    float32, as a policy held in float32 needs them. When it does not fit, logs that the comparison is skipped;
    the bundle's own check of its test case still runs.
    """
    size = model_file.stat().st_size
    if float32:
        with safe_open(model_file, framework="pt") as file:
            weights = [file.get_slice(name) for name in file.keys()]  # noqa: SIM118
            size += sum(2 * math.prod(w.get_shape()) for w in weights if w.get_dtype() in ("BF16", "F16"))
    # On a GPU too: a policy can be built in host memory before it moves there, and a Jetson's GPU uses the host's
    # memory.
    available, measured = _available_memory(), "available on the host"
    if device.type == "cuda":
        # Memory that PyTorch keeps cached for the parts already run is free to the policy too.
        torch.cuda.empty_cache()
        if (free := torch.cuda.mem_get_info(device)[0]) < available:
            available, measured = free, "free on the GPU"
    if WHOLE_POLICY_PEAK * size <= available:
        return True
    logger.warning(
        "Skipped the comparison with the whole %s policy%s: it needs about %.1f GB, %.1f GB %s. The bundle's "
        "own check against its test case still runs.",
        policy_name,
        " in float32" if float32 else "",
        WHOLE_POLICY_PEAK * size / 1e9,
        available / 1e9,
        measured,
    )
    return False


def load_policy(
    cfg: ExportConfig,
) -> tuple[PreTrainedPolicy, PolicyProcessorPipeline, PolicyProcessorPipeline]:
    """The whole trained policy, in eval mode on the backend's device, and its processors set to that device."""
    from lerobot.policies import load_pretrained_policy

    config = cast(PreTrainedConfig, cfg.policy)
    config.device = cfg.backend.device
    # A checkpoint can save torch.compile on; the export traces the policy's own code and compiles it with
    # its backend.
    if hasattr(config, "compile_model"):
        config.compile_model = False
    # Built on the device, so the weights are copied there once from the checkpoint, with no second copy of
    # the model on the CPU.
    with torch.device(cfg.backend.device):
        # Strict: a weight the checkpoint does not fill would stay random, and no later check could tell.
        policy = load_pretrained_policy(config, strict=True)
    if hasattr(policy, "merge_and_unload"):
        # A PEFT adapter: compile the base weights with the adapter folded in.
        policy = policy.merge_and_unload()
    policy.eval()
    return policy, *load_processors(config)


def refuse_peft_adapter(config: PreTrainedConfig, policy_name: str) -> None:
    """Refuse a PEFT adapter, for a recipe that reads each part's weights from the checkpoint's own file."""
    from lerobot.policies import has_peft_adapter_config

    if (
        config.use_peft
        and config.pretrained_path is not None
        and has_peft_adapter_config(config.pretrained_path, config.pretrained_revision)
    ):
        raise ValueError(
            f"{config.pretrained_path} is a PEFT adapter, and {policy_name}'s export reads each part's weights "
            "from the checkpoint's model.safetensors, which an adapter does not hold. Merge the adapter into "
            "its base policy, save that, and export it. See https://huggingface.co/docs/lerobot/export."
        )


def load_processors(config: PreTrainedConfig) -> tuple[PolicyProcessorPipeline, PolicyProcessorPipeline]:
    """The checkpoint's saved processors, with their device steps on `config.device`."""
    from lerobot.policies import make_pre_post_processors

    overrides = {"device_processor": {"device": config.device}}
    return make_pre_post_processors(
        config,
        pretrained_path=config.pretrained_path,
        pretrained_revision=config.pretrained_revision,
        preprocessor_overrides=overrides,
        postprocessor_overrides=overrides,
    )
