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

"""The route scripts: each compiles a part with its compiler, the same way for every policy."""

import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

pytest.importorskip("datasets", reason="the export examples require lerobot[dataset]")
pytest.importorskip("av", reason="the export examples require lerobot[dataset]")

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "export"


@pytest.fixture
def route(monkeypatch):
    """Load a route script with its compiler stubbed out, and return its `compile_part` and the stubs."""
    monkeypatch.syspath_prepend(str(EXAMPLES))

    def load(name):
        stubs = {
            "torch_tensorrt": MagicMock(),
            "executorch.exir": SimpleNamespace(ExecutorchBackendConfig=MagicMock()),
            "executorch.exir.passes.memory_planning_pass": SimpleNamespace(MemoryPlanningPass=MagicMock()),
            "executorch.exir.passes.propagate_device_pass": SimpleNamespace(
                PropagateDeviceConfig=MagicMock()
            ),
        }
        for module, stub in stubs.items():
            monkeypatch.setitem(sys.modules, module, stub)
        import build_engine

        monkeypatch.setattr(build_engine, "build_engine", MagicMock())
        stubs["build_engine"] = build_engine
        monkeypatch.setattr(torch.export, "export", MagicMock())
        monkeypatch.setattr(torch.onnx, "export", MagicMock())
        return runpy.run_path(str(EXAMPLES / f"{name}.py"))["compile_part"], stubs

    yield load
    sys.modules.pop("common", None)
    sys.modules.pop("build_engine", None)


def part():
    from common import Part

    return Part("step", torch.nn.Linear(2, 2), (torch.zeros(2),), ["x_t"], ["x_next"])


def test_executorch_route_keeps_inputs_and_outputs_on_the_gpu_and_records_cuda_graphs(route, tmp_path):
    compile_part, stubs = route("to_executorch_tensorrt")
    compile_part(part(), tmp_path / "step.pte")
    tensorrt = stubs["torch_tensorrt"]
    kwargs = tensorrt.save.call_args.kwargs
    assert tensorrt.save.call_args.args[1] == str(tmp_path / "step.pte")
    assert kwargs["output_format"] == "executorch" and kwargs["use_cuda_graphs"] is True
    stubs["executorch.exir.passes.propagate_device_pass"].PropagateDeviceConfig.assert_called_once_with(
        skip_h2d_for_method_inputs=True, skip_d2h_for_method_outputs=True
    )
    stubs["executorch.exir.passes.memory_planning_pass"].MemoryPlanningPass.assert_called_once_with(
        alloc_graph_input=False, alloc_graph_output=False
    )


def test_onnx_route_keeps_the_onnx_file_and_builds_the_engine_beside_it(route, tmp_path):
    compile_part, stubs = route("to_onnx_tensorrt")
    compile_part(part(), tmp_path / "step.engine")
    onnx_path = torch.onnx.export.call_args.args[2]
    assert onnx_path == tmp_path / "step.onnx"
    assert torch.onnx.export.call_args.kwargs["input_names"] == ["x_t"]
    assert torch.onnx.export.call_args.kwargs["output_names"] == ["x_next"]
    build = stubs["build_engine"].build_engine
    assert build.call_args.args[:2] == (tmp_path / "step.onnx", tmp_path / "step.engine")


def test_torch_tensorrt_route_saves_an_aoti_package(route, tmp_path):
    compile_part, stubs = route("to_torch_tensorrt")
    compile_part(part(), tmp_path / "step.pt2")
    tensorrt = stubs["torch_tensorrt"]
    assert tensorrt.save.call_args.args[1] == str(tmp_path / "step.pt2")
    assert tensorrt.save.call_args.kwargs["output_format"] == "aot_inductor"


@pytest.mark.parametrize("name", ["to_executorch_tensorrt", "to_onnx_tensorrt", "to_torch_tensorrt"])
def test_routes_compile_with_the_shared_tensorrt_options(route, tmp_path, name):
    compile_part, stubs = route(name)
    from common import TENSORRT_OPTIONS

    compile_part(part(), tmp_path / "step.bin")
    if name == "to_onnx_tensorrt":
        assert TENSORRT_OPTIONS["workspace_size"] == stubs["build_engine"].WORKSPACE_BYTES
    else:
        options = stubs["torch_tensorrt"].dynamo.compile.call_args.kwargs
        assert {key: options[key] for key in TENSORRT_OPTIONS} == TENSORRT_OPTIONS


@pytest.mark.parametrize("name", ["to_executorch_tensorrt", "to_torch_tensorrt"])
def test_a_part_overrides_the_shared_tensorrt_options(route, tmp_path, name):
    compile_part, stubs = route(name)
    from common import TENSORRT_OPTIONS

    overriding = part()
    overriding.tensorrt_options = {"decompose_attention": not TENSORRT_OPTIONS["decompose_attention"]}
    compile_part(overriding, tmp_path / "step.bin")
    options = stubs["torch_tensorrt"].dynamo.compile.call_args.kwargs
    assert options == {"arg_inputs": overriding.inputs, **TENSORRT_OPTIONS, **overriding.tensorrt_options}


@pytest.mark.parametrize("checkpoint", [False, True], ids=["alone", "with_checkpoint"])
def test_help_lists_the_route_and_recipe_arguments(tmp_path, monkeypatch, capsys, checkpoint):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    from common import parse_args

    argv = ["to_executorch_tensorrt.py", "--help"]
    if checkpoint:
        (tmp_path / "config.json").write_text('{"type": "smolvla"}')
        argv.insert(1, f"--policy.path={tmp_path}")
    monkeypatch.setattr(sys, "argv", argv)
    try:
        with pytest.raises(SystemExit) as exited:
            parse_args("Export a policy.", "executorch_tensorrt")
    finally:
        for name in ("common", "smolvla"):
            sys.modules.pop(name, None)
    assert exited.value.code == 0
    text = capsys.readouterr().out
    assert "--policy.path" in text and "--output_dir" in text
    if checkpoint:
        assert "--tolerance" in text and "--dataset.repo_id" in text and "--task" in text


@pytest.mark.parametrize("parts", [["model"], ["embed", "step", "actions"]], ids=["one_part", "chain"])
def test_export_builds_each_part_in_its_own_process_then_checks_the_folder(tmp_path, monkeypatch, parts):
    """Every route fails at export time, not first on the robot, when its programs miss the test case."""
    monkeypatch.syspath_prepend(str(EXAMPLES))
    import common

    sys.modules.pop("common", None)
    events = []
    monkeypatch.setattr(common.subprocess, "run", lambda command, check: events.append(command[-1]))
    monkeypatch.setattr(common, "check_folder", lambda folder: events.append(folder))
    recipe = SimpleNamespace(__name__="recipe", part_names=lambda args: parts)
    args = SimpleNamespace(part=None, output_dir=tmp_path / "folder", route="executorch_tensorrt")
    common.run_route("script.py", args, recipe, None, ".pte")
    assert events == [*(f"--part={name}" for name in parts), tmp_path / "folder"]


def test_export_refuses_a_part_the_recipe_does_not_build(tmp_path, monkeypatch):
    """A recipe whose part names and parts disagree would otherwise write a folder with nothing compiled."""
    monkeypatch.syspath_prepend(str(EXAMPLES))
    import common

    sys.modules.pop("common", None)

    class Recipe:
        __name__ = "recipe"

        @staticmethod
        def part_names(args):
            return ["a", "b"]

        class Exporter:
            def __init__(self, args):
                pass

            def parts(self):
                for name in ("a", "b_misnamed"):
                    yield common.Part(name, torch.nn.Identity(), (torch.zeros(1),), ["x"], ["y"])

            def write(self, programs):
                raise AssertionError("nothing was compiled")

    compiled = []
    args = SimpleNamespace(part="b", output_dir=tmp_path, route="onnx_tensorrt")
    with pytest.raises(SystemExit, match="'b'"):
        common.run_route("unused", args, Recipe, lambda part, path: compiled.append(part.name), ".engine")
    assert not compiled


PULL = "https://github.com/pytorch/TensorRT/pull/"


def write_torch_tensorrt(root, *, low_memory, loops, partitioner):
    """A Torch-TensorRT package under `root` with or without what the one-program export checks for.

    `low_memory` and `partitioner` are "missing" (the module or name can't be imported), "old" (there, without the
    change) or "new"; `loops` says whether the TensorRT loop converter's module is there.
    """
    package = root / "torch_tensorrt"
    files = {"__init__.py": '__version__ = "0.0.0+stub"\n', "dynamo/__init__.py": ""}
    if low_memory != "missing":
        method = "    def map_weights(self, model):\n        pass\n" if low_memory == "new" else "    pass\n"
        files["dynamo/__init__.py"] = f"class low_memory:\n{method}"
    if loops:
        files |= {f"dynamo/conversion/{path}__init__.py": "" for path in ("", "impl/", "impl/loop/")}
    if partitioner != "missing":
        fusion = ", skip_horizontal_fusion=True" if partitioner == "new" else ""
        files["executorch/__init__.py"] = ""
        files["executorch/partitioner.py"] = (
            "class TensorRTPartitioner:\n"
            "    def partition(self, exported_program):\n"
            f"        return CapabilityBasedPartitioner(exported_program, allows_single_node_partition=True{fusion})\n"
        )
    for path, text in files.items():
        (package / path).parent.mkdir(parents=True, exist_ok=True)
        (package / path).write_text(text)


@pytest.fixture
def one_program(monkeypatch, tmp_path):
    """Load to_executorch_tensorrt_one_program.py against a Torch-TensorRT written by `write_torch_tensorrt`, and
    return its globals."""
    monkeypatch.syspath_prepend(str(EXAMPLES))

    def load(low_memory="new", loops=True, partitioner="new"):
        write_torch_tensorrt(tmp_path / "site", low_memory=low_memory, loops=loops, partitioner=partitioner)
        monkeypatch.syspath_prepend(str(tmp_path / "site"))
        for module in [m for m in sys.modules if m.split(".")[0] == "torch_tensorrt"]:
            monkeypatch.delitem(sys.modules, module)
        for module in (
            "executorch.exir",
            "executorch.exir.passes.memory_planning_pass",
            "executorch.exir.passes.propagate_device_pass",
        ):
            monkeypatch.setitem(sys.modules, module, MagicMock())
        return runpy.run_path(str(EXAMPLES / "to_executorch_tensorrt_one_program.py"))

    yield load
    for module in [m for m in sys.modules if m.split(".")[0] in ("torch_tensorrt", "common", "build_engine")]:
        sys.modules.pop(module)


@pytest.mark.parametrize(
    "torch_tensorrt, missing",
    [
        ({}, []),
        ({"low_memory": "missing"}, [5005]),
        ({"low_memory": "old"}, [5005]),
        ({"loops": False}, [5133]),
        ({"partitioner": "missing"}, [5170]),
        ({"partitioner": "old"}, [5170]),
        ({"low_memory": "missing", "loops": False, "partitioner": "missing"}, [5005, 5133, 5170]),
    ],
)
def test_one_program_export_lists_every_missing_torch_tensorrt_change(one_program, torch_tensorrt, missing):
    """A Torch-TensorRT that lacks a change, even one whose module isn't there, still loads the script, which
    lists every change it lacks."""
    script = one_program(**torch_tensorrt)
    assert script["missing_torch_tensorrt_changes"]() == [f"{PULL}{number}" for number in missing]


def test_one_program_export_names_the_missing_changes_before_building(one_program, monkeypatch, tmp_path):
    """Without #5170 the save would fail only after every engine is built, so the script stops at once."""
    main = one_program(partitioner="old")["main"]
    args = SimpleNamespace(compile=False, output_dir=tmp_path / "folder", max_partition_size_mib=768)
    monkeypatch.setitem(main.__globals__, "parse_args", lambda *_: (args, SimpleNamespace(__name__="pi05")))
    with pytest.raises(SystemExit, match=f"{PULL}5170") as stop:
        main()
    assert f"{PULL}5005" not in str(stop.value) and f"{PULL}5133" not in str(stop.value)
    assert not args.output_dir.exists()


@pytest.mark.parametrize("recipe", ["act", "smolvla", "generic", "pi05", "groot"])
def test_one_program_export_compiles_in_its_own_process_then_checks_the_folder(
    one_program, monkeypatch, tmp_path, recipe
):
    """Like every route, it fails at export time, not first on the robot, when its program misses the test case."""
    main = one_program()["main"]
    args = SimpleNamespace(compile=False, output_dir=tmp_path / "folder", max_partition_size_mib=768)
    events = []
    monkeypatch.setitem(main.__globals__, "parse_args", lambda *_: (args, SimpleNamespace(__name__=recipe)))
    monkeypatch.setitem(main.__globals__, "check_folder", events.append)
    monkeypatch.setattr(subprocess, "run", lambda command, check: events.append(command[-1]))
    main()
    assert events == ["--compile", tmp_path / "folder"]


@pytest.mark.parametrize("recipe", ["act", "generic", "pi05"])
def test_one_program_compile_maps_weights_and_writes_one_policy(one_program, monkeypatch, tmp_path, recipe):
    main = one_program()["main"]
    import torch_tensorrt.dynamo as dynamo
    from common import Part

    stream = recipe == "pi05"
    args = SimpleNamespace(compile=True, output_dir=tmp_path, max_partition_size_mib=128)
    state, noise = torch.ones(2), torch.zeros(2)
    model = torch.nn.Linear(2, 2)
    monkeypatch.setattr(model, "cpu", lambda: pytest.fail("map whole policies one tensor at a time"))
    names = ["observation.state"] if recipe == "act" else ["observation.state", "noise"]
    inputs = (state,) if recipe == "act" else (state, noise)
    if stream:
        parts = [
            Part("embed", model, (state,), names[:1], ["hidden"]),
            Part("step", torch.nn.Identity(), (), [], []),
            Part("actions", torch.nn.Identity(), (), [], ["action"]),
        ]
    else:
        parts = [Part("model", model, inputs, names, ["action"])]
    parts[0].tensorrt_options = {"decompose_attention": False}
    exporter = SimpleNamespace(parts=lambda: iter(parts), write=MagicMock(), noise=noise, timesteps=[1.0])
    module = SimpleNamespace(__name__=recipe, Exporter=lambda args: exporter)
    monkeypatch.setitem(main.__globals__, "parse_args", lambda *_: (args, module))
    monkeypatch.setitem(main.__globals__, "exported_program", MagicMock())
    monkeypatch.setattr(torch.Tensor, "cuda", lambda x: x)
    low_memory, compile_and_save = MagicMock(), MagicMock()
    low_mem = low_memory.return_value.__enter__.return_value
    low_mem.compile_settings = {"release_weights_after_build": True}
    monkeypatch.setattr(dynamo, "low_memory", low_memory)
    monkeypatch.setattr(sys.modules["torch_tensorrt"], "compile_and_save", compile_and_save, raising=False)
    main()
    low_memory.assert_called_once_with(
        stream_weights_from_disk=stream, max_partition_size=128 << 20, release_weights_after_build=True
    )
    if stream:
        assert callable(module.load_checkpoint_modules)
        low_mem.map_weights.assert_not_called()
    else:
        low_mem.map_weights.assert_called_once_with(model)
    compile_and_save.assert_called_once()
    options = compile_and_save.call_args.kwargs
    assert options["arg_inputs"] == list(inputs)
    assert not options["decompose_attention"] and options["release_weights_after_build"]
    exporter.write.assert_called_once_with(
        {"policy": {"file": "policy.pte", "inputs": names, "outputs": ["action"]}}
    )


@pytest.mark.parametrize("groups", [[(0, 5)], [(0, 2), (2, 3), (3, 5)]])
@pytest.mark.parametrize("use_bf16", [False, True])
def test_groot_one_program_reproduces_the_action_head(one_program, groups, use_bf16, tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("diffusers")
    script = one_program()
    import groot
    from common import Part, hold_linear_weights_in_bfloat16
    from transformers.feature_extraction_utils import BatchFeature

    from lerobot.inference.export import ExportInferenceEngine
    from tests.test_export_recipes import Replay
    from tests.test_groot_export_split import REAL, constants, tiny_head

    class Vision(torch.nn.Module):
        def forward(self, image, state):
            return image, image * 2, state + 1

    class Language(torch.nn.Module):
        start, last, deepstack_layers = 0, True, [0]

        def forward(self, image, deepstack, task, state, length):
            return torch.cat((image + deepstack, task[None]), dim=1), state

    class Actions(torch.nn.Module):
        def forward(self, actions, state):
            return actions + state[0, :, :4]

    torch.manual_seed(14)
    head, fixed = tiny_head(), constants()
    image, state, noise = torch.randn(1, 3, 32), torch.randn(1, 1, 32), torch.randn(3, 4)
    task, length = fixed["task_embeddings"], fixed["task_length"]
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16, enabled=use_bf16):
        expected = head.get_action_with_features(
            torch.cat((image + image * 2, task[None]), dim=1)[:, :REAL],
            state + 1,
            fixed["embodiment_id"],
            BatchFeature(
                {
                    "image_mask": fixed["image_mask"][:, :REAL],
                    "backbone_attention_mask": torch.ones(1, REAL, dtype=torch.bool),
                }
            ),
            BatchFeature({}),
            noise=noise[None],
        )["action_pred"][0]
    if use_bf16:
        hold_linear_weights_in_bfloat16(head)
    parts = [
        Part("vision", Vision(), (image, state), ["image", "observation.state"], ["hidden", "deep", "state"]),
        Part(
            "language_model_0",
            Language(),
            (image, image, task, state, length),
            ["hidden", "deep", "task_embeddings", "state", "task_length"],
            ["vl", "state_features"],
        ),
        Part("keys_values", groot.GrootKeysValues(head, use_bf16), (image,), ["vl"], []),
    ]
    for i, (start, stop) in enumerate(groups):
        step = groot.GrootStep(head, fixed, start, stop, use_bf16, 1 / 3)
        parts.append(Part(f"step_{i}", step, (), [], []))
    parts.append(Part("actions", Actions(), (noise, state), ["x_t", "observation.state"], ["action"]))
    exporter = SimpleNamespace(
        parts=lambda: iter(parts), noise=noise, timesteps=[0, 333, 666], task_inputs=(task, length)
    )
    policy = script["policy_part"](exporter, MagicMock())
    assert policy.input_names == ["image", "observation.state", "task_embeddings", "task_length", "noise"]
    with torch.no_grad():
        actual = policy.module(*policy.inputs)
        captured = torch.export.export(policy.module, policy.inputs).module()(*policy.inputs)
    torch.testing.assert_close(actual, Actions()(expected, state), rtol=0, atol=1e-6)
    torch.testing.assert_close(captured, actual, rtol=0, atol=1e-6)
    exporter.args = SimpleNamespace(output_dir=tmp_path, route="executorch_tensorrt", tolerance=1e-6)
    exporter.folder_config, exporter.tokenizer = MagicMock(), MagicMock()
    exporter.frame = {"image": image.numpy(), "observation.state": state.numpy()}
    exporter.image_resize = None
    exporter.expected_actions = actual.numpy()
    exporter.prompt = {
        "tokenizer": "tokenizer.json",
        "embeddings": "table.safetensors",
        "text": "{task}",
        "max_tokens": 2,
        "task": "pick",
        "task_ids": [0],
    }
    exporter.load_modules = MagicMock()
    language = exporter.load_modules.return_value._groot_model.backbone.language_model
    language.get_input_embeddings.return_value.weight = task
    groot.Exporter.write(
        exporter, {"policy": {"file": "policy.pte", "inputs": policy.input_names, "outputs": ["action"]}}
    )
    info = json.loads((tmp_path / "export.json").read_text())
    assert info["steps"] == info["timesteps"] == []
    ExportInferenceEngine(tmp_path, task="pick", programs={"policy": Replay(policy.module)})


def test_one_program_export_loads_a_policy_fine_tuned_with_frozen_parts(one_program, tmp_path):
    """The export loads only the modules it maps and drops the others, which a policy fine-tuned with frozen
    parts reaches from its own train(), as eval() runs it, so the policy goes to evaluation mode first."""
    from safetensors.torch import save_file

    class Policy(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.mapped = torch.nn.Linear(2, 2)
            self.frozen = torch.nn.Linear(2, 2)

        def train(self, mode=True):
            super().train(mode)
            self.frozen.eval()  # as pi0.5 does with train_expert_only or freeze_vision_encoder
            return self

        def _fix_pytorch_state_dict_keys(self, state_dict, config):
            return state_dict

        def _preprocess_images(self, batch):
            return [], []

    model_file = tmp_path / "model.safetensors"
    save_file({"mapped.weight": torch.zeros(2, 2), "mapped.bias": torch.zeros(2)}, str(model_file))
    low_mem = SimpleNamespace(map_weights=lambda module, *_, **__: module.to_empty(device="cpu"))
    load = one_program()["mapped_checkpoint_modules"](low_mem)
    policy = load(Policy, str(model_file), SimpleNamespace(), ["mapped"])
    assert policy.frozen is None and not policy.mapped.weight.is_meta and not policy.training


def test_one_program_export_maps_the_weight_the_loader_loads(one_program, tmp_path, monkeypatch):
    """When two keys of a checkpoint fill one weight, as lm_head and a stored embedding do, the export maps the one
    `load_checkpoint_modules` loads, in whatever order the file's header lists them."""
    pytest.importorskip("transformers")
    from safetensors.torch import load_file

    from lerobot.policies.common.openpi_checkpoint import load_checkpoint_modules
    from lerobot.policies.pi05 import PI05Config, PI05Policy, modeling_pi05
    from tests.policies.pi0_pi05.utils.meta_load import EMBED_TOKENS, save_checkpoint, use_tiny_backbone

    def store_another_embedding(weights):
        lm_head = weights["paligemma_with_expert.paligemma.lm_head.weight"]
        weights[EMBED_TOKENS.removeprefix("model.")] = lm_head + 1

    use_tiny_backbone(monkeypatch, modeling_pi05)
    config = PI05Config(device="cpu", image_resolution=(28, 28))
    checkpoint = save_checkpoint(PI05Policy, config, tmp_path / "checkpoint", edit=store_another_embedding)
    model_file = checkpoint / "model.safetensors"
    file = model_file.read_bytes()
    size = int.from_bytes(file[:8], "little")
    header = dict(reversed(json.loads(file[8 : 8 + size]).items()))
    header = json.dumps(header, separators=(",", ":")).ljust(size).encode()
    model_file.write_bytes(file[:8] + header + file[8 + size :])

    embedding = EMBED_TOKENS.removesuffix(".weight")
    policy = load_checkpoint_modules(PI05Policy, str(model_file), config, [embedding])
    key = one_program()["checkpoint_keys"](policy, str(model_file))[EMBED_TOKENS]
    assert torch.equal(load_file(model_file)[key], policy.get_parameter(EMBED_TOKENS))


def test_usage_examples_print_one_option_per_line():
    """--help prints each script's docstring, where a lone backslash would join the lines of its example."""
    import ast
    import re

    for script in [*EXAMPLES.glob("*.py"), EXAMPLES / "replay_robot" / "write_frames.py"]:
        docstring = ast.get_docstring(ast.parse(script.read_text()), clean=False) or ""
        assert not re.search(r"\S {2,}--", docstring), script.name


def test_no_export_script_shadows_a_package_it_imports():
    """A script named like a package it imports hides that package, because its own folder is first on
    sys.path when it runs, as a script named torch_tensorrt.py importing torch_tensorrt would. The check is
    structural, so it catches the clash even where the package is not installed."""
    import ast

    scripts = sorted(EXAMPLES.glob("*.py"))
    filenames = {s.name for s in scripts}
    # The modules a sibling is meant to import locally: the shared driver, the engine rebuilder, the recipes,
    # and the benchmark, whose output lines the memory benchmark reads.
    local = {"common", "build_engine", "act", "smolvla", "pi05", "groot", "benchmark"}
    imported = set()
    for script in scripts:
        for node in ast.walk(ast.parse(script.read_text())):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.split(".")[0])
    shadowed = sorted(name for name in imported - local if f"{name}.py" in filenames)
    assert not shadowed, f"these scripts are named like packages they import and shadow them: {shadowed}"
