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

"""The recipes that export a policy as a chain of programs, end to end on tiny checkpoints with the test
backend: for a new frame and each task, the bundle plays the chunk that the PyTorch policy predicts from the
same noise."""

import shutil
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")

from lerobot.bundle.manifest import Bundle  # noqa: E402
from lerobot.configs import PreTrainedConfig  # noqa: E402
from lerobot.export import ExecuTorchTensorRTConfig  # noqa: E402
from lerobot.export.worker import _load_traced, _save_traced, _weights_as_inputs  # noqa: E402
from lerobot.policies import make_pre_post_processors  # noqa: E402
from lerobot.policies.factory import get_export_recipe_class, get_policy_class  # noqa: E402
from lerobot.utils.import_utils import is_package_available  # noqa: E402
from tests.export import (  # noqa: E402
    tiny_groot,
    tiny_lawam,
    tiny_pi0,
    tiny_pi05,
    tiny_smolvla,
    tiny_vla_jepa,
)
from tests.export.recipe_config import export_config  # noqa: E402
from tests.export.torch_backend import export_in_this_process, play_beside_policy  # noqa: E402

TASK = "pick up the cube"
DIFFUSERS = pytest.mark.skipif(not is_package_available("diffusers"), reason="diffusers not installed")


@dataclass
class Chain:
    """A tiny checkpoint that `save` writes into a folder, and how its export runs and plays.

    `tiny` patches the policy's class for the tiny checkpoint. The bundle is exported with the first of `tasks` and
    `args`, and plays each of them. `programs` are its program names, `lora` the modules of a PEFT adapter for it,
    and `check` checks what else it holds.
    """

    save: Callable[[Path, pytest.MonkeyPatch], Path]
    tasks: tuple[str, ...]
    programs: list[str]
    args: tuple[str, ...] = ()
    tiny: Callable[[pytest.MonkeyPatch], None] | None = None
    lora: list[str] | None = None
    check: Callable[[torch.nn.Module, Bundle], None] | None = None
    marks: tuple[pytest.MarkDecorator, ...] = ()


def save_pi05(relative_actions: bool) -> Callable[[Path, pytest.MonkeyPatch], Path]:
    def save(folder: Path, patch: pytest.MonkeyPatch) -> Path:
        tiny_pi05.save_checkpoint(folder / "checkpoint", patch, relative_actions=relative_actions)
        return folder / "checkpoint"

    return save


def save_pi0(folder: Path, patch: pytest.MonkeyPatch) -> Path:
    tiny_pi0.save_checkpoint(folder / "checkpoint", patch)
    return folder / "checkpoint"


def save_smolvla(folder: Path, patch: pytest.MonkeyPatch) -> Path:
    tiny_smolvla.save_checkpoint(folder / "checkpoint", patch)
    return folder / "checkpoint"


def save_lawam(use_state: bool) -> Callable[[Path, pytest.MonkeyPatch], Path]:
    def save(folder: Path, patch: pytest.MonkeyPatch) -> Path:
        tiny_lawam.save_checkpoint(folder / "checkpoint", patch, use_state=use_state)
        return folder / "checkpoint"

    return save


def save_vla_jepa(relative_actions: bool) -> Callable[[Path, pytest.MonkeyPatch], Path]:
    def save(folder: Path, patch: pytest.MonkeyPatch) -> Path:
        tiny_vla_jepa.save_checkpoint(folder / "checkpoint", relative_actions=relative_actions)
        return folder / "checkpoint"

    return save


def programs_hold_only_their_weights(
    owners: dict[str, tuple[str, ...]], transformed: tuple[str, ...] = ()
) -> Callable[[torch.nn.Module, Bundle], None]:
    """A check that each program holds the parameters of the modules `owners` names for it and no other
    parameter of the policy, found by value among its weights and constants. A part boundary that moves, or
    a weight copied into a second program, fails it. `transformed` names parameters a program holds computed
    into another form, which no value matches."""

    def key(tensor: torch.Tensor) -> tuple:
        tensor = tensor.detach().contiguous()
        return tuple(tensor.shape), tensor.dtype, tensor.reshape(-1).view(torch.uint8).numpy().tobytes()

    def check(policy: torch.nn.Module, bundle: Bundle) -> None:
        parameters = {key(p) for p in policy.parameters()}
        for name, files in bundle.manifest.programs.items():
            program = torch.export.load(bundle.path / files.file)
            constants = [t for t in program.constants.values() if isinstance(t, torch.Tensor)]
            held = Counter(k for k in map(key, [*program.state_dict.values(), *constants]) if k in parameters)
            own = Counter(
                key(p)
                for module in owners.get(name, ())
                for parameter, p in policy.get_submodule(module).named_parameters()
                if not any(part in parameter for part in transformed)
            )
            assert held == own, name

    return check


PALIGEMMA = "model.paligemma_with_expert.paligemma.model"
LAYERS = f"{PALIGEMMA}.language_model.layers"
# The embedding table stays out of the embed program, which holds the rows of the task's tokens instead.
PALIGEMMA_PARTS = {
    "embed": (f"{PALIGEMMA}.vision_tower", f"{PALIGEMMA}.multi_modal_projector"),
    "language_model_0": (f"{LAYERS}.0", f"{LAYERS}.1", f"{LAYERS}.2"),
    "language_model_1": (f"{LAYERS}.3",),
}
EXPERT = "model.paligemma_with_expert.gemma_expert.model"
ACTION_PROJECTIONS = ("model.action_in_proj", "model.action_out_proj")
pi0_programs_hold_only_their_weights = programs_hold_only_their_weights(
    PALIGEMMA_PARTS
    | {
        "step": (
            EXPERT,
            "model.state_proj",
            *ACTION_PROJECTIONS,
            "model.action_time_mlp_in",
            "model.action_time_mlp_out",
        )
    }
)
# pi0.5's step holds a table of each timestep's adaptive norms instead of the time MLP and the norms' layers.
pi05_programs_hold_only_their_weights = programs_hold_only_their_weights(
    PALIGEMMA_PARTS | {"step": (EXPERT, *ACTION_PROJECTIONS)}, transformed=("norm.dense",)
)
VLM = "model.vlm_with_expert.vlm.model"
smolvla_programs_hold_only_their_weights = programs_hold_only_their_weights(
    {
        "embed": (
            f"{VLM}.vision_model",
            f"{VLM}.connector",
            f"{VLM}.text_model.embed_tokens",
            "model.state_proj",
        ),
        "language_model": (f"{VLM}.text_model.layers", f"{VLM}.text_model.norm"),
        "step": (
            "model.vlm_with_expert.lm_expert",
            *ACTION_PROJECTIONS,
            "model.action_time_mlp_in",
            "model.action_time_mlp_out",
        ),
    }
)


PI05 = Chain(
    save_pi05(relative_actions=False),
    tasks=(TASK, "open_the drawer\n"),
    programs=["actions", "embed", "language_model_0", "language_model_1", "step"],
    tiny=tiny_pi05.use_tiny_pi05,
    lora=["action_out_proj"],
    check=pi05_programs_hold_only_their_weights,
)
PI0 = Chain(
    save_pi0,
    tasks=(TASK,),
    programs=["actions", "embed", "language_model_0", "language_model_1", "step"],
    tiny=tiny_pi0.use_tiny_pi0,
    check=pi0_programs_hold_only_their_weights,
)
GROOT = Chain(
    lambda folder, patch: tiny_groot.save_checkpoint(folder, "torchvision"),
    # A task the export never saw.
    tasks=(tiny_groot.TASK, "stop then pick up the cube"),
    programs=["actions", "keys_values", "language_model_0", "language_model_1", "step_0", "step_1", "vision"],
    # On this random tiny GR00T the chained parts and the whole policy differ by up to 3.7e-05 on a busy CPU,
    # as float32 sums run in another order, which is over the 2e-05 default for real checkpoints.
    args=("--tolerance=1e-4",),
    lora=["action_head"],
    marks=(tiny_groot.EXTRAS,),
)
LAWAM_BACKEND = "model.policy_backend"
LAWAM_TEXT = f"{LAWAM_BACKEND}.vlm.model.language_model"
# The text embedding tables stay out of the embed programs of LaWAM and VLA-JEPA, which hold the prompt's embeddings.
LAWAM = Chain(
    save_lawam(use_state=True),
    tasks=(TASK,),
    programs=["actions", "embed", "image_features", "language_model_0", "language_model_1"],
    # The actions of this random tiny LaWAM, and of the VLA-JEPA below, hardly follow their images and prompt.
    args=("--tolerance=1e-6",),
    tiny=tiny_lawam.use_tiny_lawam,
    lora=["proj_out_1"],
    check=programs_hold_only_their_weights(
        {
            "embed": (f"{LAWAM_BACKEND}.vlm.model.visual",),
            "language_model_0": tuple(f"{LAWAM_TEXT}.layers.{i}" for i in range(6)),
            "language_model_1": (
                f"{LAWAM_TEXT}.layers.6",
                f"{LAWAM_TEXT}.norm",
                f"{LAWAM_BACKEND}.vlm_to_lam",
            ),
            "image_features": (f"{LAWAM_BACKEND}.lam.vision_encoder",),
            "actions": (f"{LAWAM_BACKEND}.lam.decoder", f"{LAWAM_BACKEND}.flow"),
        }
    ),
    marks=(DIFFUSERS,),
)
VLA_JEPA_QWEN = "model.qwen.model.model"
VLA_JEPA = Chain(
    save_vla_jepa(relative_actions=False),
    tasks=(TASK,),
    programs=["actions", "embed", "language_model_0"],
    args=("--tolerance=1e-6",),
    check=programs_hold_only_their_weights(
        {
            "embed": (f"{VLA_JEPA_QWEN}.visual",),
            "language_model_0": (f"{VLA_JEPA_QWEN}.language_model.layers",),
            "actions": ("model.action_model",),
        }
    ),
    marks=(DIFFUSERS,),
)
CHAINS = {
    "pi05_absolute": PI05,
    "pi05_relative": replace(PI05, save=save_pi05(relative_actions=True), lora=None),
    "groot_torchvision": GROOT,
    "pi0_absolute": PI0,
    "smolvla": Chain(
        save_smolvla,
        tasks=(TASK,),
        programs=["actions", "embed", "language_model", "step"],
        tiny=tiny_smolvla.use_tiny_smolvla,
        check=smolvla_programs_hold_only_their_weights,
    ),
    "lawam": LAWAM,
    "lawam_no_state": replace(LAWAM, save=save_lawam(use_state=False), lora=None),
    "vla_jepa": VLA_JEPA,
    "vla_jepa_relative": replace(VLA_JEPA, save=save_vla_jepa(relative_actions=True)),
}


@DIFFUSERS
@pytest.mark.parametrize("chain", [LAWAM, VLA_JEPA], ids=["lawam", "vla_jepa"])
def test_tensor_rt_can_partition_the_whole_action_chunk(chain, tmp_path, monkeypatch):
    checkpoint = chain.save(tmp_path, monkeypatch)
    policy = PreTrainedConfig.from_pretrained(checkpoint)
    policy.pretrained_path = checkpoint
    cfg = export_config(TASK, policy=policy, weights_as_inputs=False)
    cfg.tolerance = 1e-6
    cfg.backend = ExecuTorchTensorRTConfig(max_partition_size_mib=256, tf32=False)
    monkeypatch.setattr(cfg.backend, "device", "cpu")
    recipe = get_export_recipe_class(policy).load(cfg)
    [part] = recipe.parts()
    assert part.name == "model" and part.inputs == recipe.input_names
    with torch.no_grad():
        expected = part.module(*part.example_inputs)
        assert part.input_weight_modules
        part, weights = _weights_as_inputs(part, "cuda")
        assert weights
        trace = torch.export.export(part.module, part.example_inputs, strict=False).run_decompositions({})
        path = tmp_path / "chunk.pt2"
        _save_traced(trace, path, cfg.backend)
        actual = _load_traced(path).module()(*part.example_inputs)
    torch.testing.assert_close(actual, expected)


@pytest.fixture(
    scope="module", params=[pytest.param(name, marks=chain.marks) for name, chain in CHAINS.items()]
)
def exported(request, tmp_path_factory):
    chain, folder = CHAINS[request.param], tmp_path_factory.mktemp(request.param)
    with pytest.MonkeyPatch.context() as patch:
        checkpoint = chain.save(folder, patch)
        bundle = export_in_this_process(
            checkpoint, folder / "bundle", f"--task={chain.tasks[0]}", *chain.args
        )
    return chain, checkpoint, bundle


def test_the_bundle_plays_the_chunk_the_policy_predicts(exported, monkeypatch):
    """Another frame than the export's test case, and each task."""
    chain, checkpoint, bundle = exported
    if chain.tiny is not None:
        chain.tiny(monkeypatch)
    policy = get_policy_class(PreTrainedConfig.from_pretrained(checkpoint).type).from_pretrained(checkpoint)
    processors = make_pre_post_processors(policy.config, pretrained_path=str(checkpoint))
    chunks = [play_beside_policy(bundle, policy, *processors, task) for task in chain.tasks]
    for played, expected in chunks:
        np.testing.assert_allclose(played, expected, rtol=0, atol=bundle.manifest.tolerance)
    if len(chunks) > 1:
        # The task changes the actions by more than the tolerance, so the comparison would catch a program that
        # ignored it.
        assert np.abs(chunks[1][1] - chunks[0][1]).max() > bundle.manifest.tolerance
    assert sorted(bundle.manifest.programs) == chain.programs
    if chain.check is not None:
        chain.check(policy, bundle)


@pytest.mark.parametrize(
    "name", [pytest.param(name, marks=chain.marks) for name, chain in CHAINS.items() if chain.lora]
)
def test_the_export_refuses_a_peft_adapter(name, tmp_path, monkeypatch):
    peft = pytest.importorskip("peft")
    chain = CHAINS[name]
    checkpoint, adapter = chain.save(tmp_path, monkeypatch), tmp_path / "adapter"
    # What PEFT training saves: the config and processors, and an adapter in place of model.safetensors.
    shutil.copytree(checkpoint, adapter, ignore=shutil.ignore_patterns("model.safetensors"))
    peft.LoraConfig(target_modules=chain.lora, base_model_name_or_path=str(checkpoint)).save_pretrained(
        adapter
    )
    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.use_peft = True
    config.save_pretrained(adapter)
    with pytest.raises(ValueError, match="is a PEFT adapter"):
        export_in_this_process(adapter, tmp_path / "bundle", f"--task={chain.tasks[0]}")
