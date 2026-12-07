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

"""Export a trained policy as one ExecuTorch program that runs on TensorRT, with no PyTorch at run time.

Like to_executorch_tensorrt.py, but the whole chunk is one program: the recipe's parts become one graph, its
denoising steps a scan that Torch-TensorRT builds into a TensorRT loop, and Torch-TensorRT splits the program
into engines of at most --max_partition_size_mib of weights. Run it on the board that will run the policy:

    python examples/export/to_executorch_tensorrt_one_program.py \\
        --policy.path=lerobot/pi05_base --task="pick up the red block"

Then run the folder it writes with `lerobot-rollout --policy.path=<folder>`. It needs Torch-TensorRT 2.16: its
`low_memory` block (https://github.com/pytorch/TensorRT/pull/5005) keeps the weights in a file instead of
memory, and its TensorRT loops (https://github.com/pytorch/TensorRT/pull/5133) run the denoising steps.
"""

import argparse
import contextlib
import importlib.util
import json
import os
import struct
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch_tensorrt
from build_engine import check_folder
from common import TENSORRT_OPTIONS, Part, make_output_dir, parse_args
from executorch.exir import ExecutorchBackendConfig
from executorch.exir.passes.memory_planning_pass import MemoryPlanningPass
from executorch.exir.passes.propagate_device_pass import PropagateDeviceConfig
from torch import nn
from torch._higher_order_ops.scan import scan
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.export.passes import move_to_device_pass
from torch_tensorrt.dynamo import CompilationSettings, low_memory
from torch_tensorrt.dynamo.lowering import (
    filter_decomposition_table,
    get_decompositions,
    pre_export_lowering,
    remove_alias_from_exported_program,
)
from torch_tensorrt.executorch import partitioner

from lerobot.inference.export.engine import EXPORT_INFO, NOISE
from lerobot.policies.common.openpi_checkpoint import _drop_unloaded
from lerobot.policies.pretrained import _parameters_on_meta

PROGRAM = "policy.pte"


class OneEnginePerDelegate(partitioner.CapabilityBasedPartitioner):
    """The TensorRT backend runs one engine per delegate, so independent engines are not grouped together."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, skip_horizontal_fusion=True)


class Chain(nn.Module):
    """The recipe's parts as one module, chained as the rollout chains their programs: each part reads the values
    its inputs name, and the parts that take a timestep run once per timestep, as one scan."""

    def __init__(self, parts: list[Part], input_names: list[str], timesteps: list[float]):
        super().__init__()
        self.parts = nn.ModuleList(part.module for part in parts)
        self.names = [(part.input_names, part.output_names) for part in parts]
        self.steps = ["timestep" in part.input_names for part in parts]
        self.input_names = input_names
        self.register_buffer("timesteps", torch.tensor(timesteps)[:, None])

    def run(self, index: int, values: dict[str, torch.Tensor]) -> None:
        inputs, outputs = self.names[index]
        result = self.parts[index](*(values[name] for name in inputs))
        values.update(zip(outputs, result if isinstance(result, tuple) else (result,), strict=True))

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        values = dict(zip(self.input_names, inputs, strict=True))
        steps = [index for index, step in enumerate(self.steps) if step]

        def step(x_t, timestep):
            state = {**values, "x_t": x_t, "timestep": timestep}
            for index in steps:
                self.run(index, state)
            return state["x_next"], ()

        for index, is_step in enumerate(self.steps):
            if not is_step:
                self.run(index, values)
            elif index == steps[0]:
                values["x_t"], _ = scan(step, values[NOISE], self.timesteps)
        return values[self.names[-1][1][0]]


def chain_inputs(parts: list[Part], noise: torch.Tensor | None) -> dict[str, torch.Tensor]:
    """The chain's inputs, by name: what a part reads that no earlier part makes, and the noise."""
    inputs, made = {}, {"x_t", "timestep"}
    for part in parts:
        for name, tensor in zip(part.input_names, part.inputs, strict=True):
            if name not in made:
                inputs.setdefault(name, tensor)
        made.update(part.output_names)
    if noise is not None:
        inputs[NOISE] = noise
    return inputs


def backend_config() -> ExecutorchBackendConfig:
    return ExecutorchBackendConfig(
        # The rollout hands the program its inputs, and takes its outputs, on the GPU.
        propagate_device_config=PropagateDeviceConfig(
            skip_h2d_for_method_inputs=True, skip_d2h_for_method_outputs=True
        ),
        enable_non_cpu_memory_planning=True,
        memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False, alloc_graph_output=False),
    )


@contextlib.contextmanager
def fake_cuda_weights(module: nn.Module, fake_mode: FakeTensorMode):
    """Give `module` fake CUDA parameters, which hold no memory, and its buffers on the GPU, then its own back."""
    saved = [(owner, dict(owner._parameters), dict(owner._buffers)) for owner in module.modules()]
    fakes = {}
    try:
        with fake_mode:
            for owner, parameters, _ in saved:
                for name, parameter in parameters.items():
                    if parameter is not None:
                        if id(parameter) not in fakes:
                            empty = torch.empty(parameter.shape, dtype=parameter.dtype, device="cuda")
                            fakes[id(parameter)] = nn.Parameter(empty, requires_grad=False)
                        owner._parameters[name] = fakes[id(parameter)]
        for owner, _, buffers in saved:
            for name, buffer in buffers.items():
                if buffer is not None:
                    owner._buffers[name] = buffer.cuda()
        yield
    finally:
        for owner, parameters, buffers in saved:
            owner._parameters.update(parameters)
            owner._buffers.update(buffers)


def exported_program(module: nn.Module, inputs: tuple, options: dict) -> torch.export.ExportedProgram:
    """`module`'s program with its own weights, lowered as torch_tensorrt.dynamo.compile lowers it, on the host.

    It is traced with fake CUDA weights, so the recipe's CUDA autocast regions become explicit casts, as on the
    GPU, with no weights copied there; then the program takes the module's weights and moves to the host.
    """
    settings = CompilationSettings(**options)
    weights = module.state_dict(keep_vars=True)
    fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
    with fake_cuda_weights(module, fake_mode), torch.no_grad():
        program = torch.export.export(module, tuple(fake_mode.from_tensor(x) for x in inputs))
    program = pre_export_lowering(program, settings)
    table = get_decompositions(
        settings.enable_experimental_decompositions,
        settings.decompose_attention,
        settings.use_distributed_mode_trace,
        use_fp32_acc=settings.use_fp32_acc,
    )
    program = remove_alias_from_exported_program(
        program.run_decompositions(filter_decomposition_table(table, program.graph_module))
    )
    for name, tensor in program.state_dict.items():
        if isinstance(tensor, FakeTensor):
            program.state_dict[name] = weights[name]
    return move_to_device_pass(program, "cpu")


def checkpoint_keys(policy: nn.Module, model_file: str) -> dict[str, str]:
    """Each policy tensor's key in the checkpoint, as the policy renames the keys when it loads one."""
    with open(model_file, "rb") as file:
        (size,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(size))
    header.pop("__metadata__", None)
    keys = {}
    for key, entry in header.items():
        stub = {key: torch.empty(entry["shape"], device="meta")}
        for name in policy._fix_pytorch_state_dict_keys(stub, policy.config):
            keys[name if name.startswith("model.") else f"model.{name}"] = key
    return keys


def on_gpu_while_running(module: nn.Module) -> None:
    """Have each submodule copy its own parameters and buffers to the GPU while it runs, and drop the copies after."""

    def before(owner, args):
        # A trace has fake CUDA weights already, and a scan body can't capture changes to a module.
        if torch.compiler.is_compiling():
            return
        owner.__dict__["_host_tensors"] = (dict(owner._parameters), dict(owner._buffers))
        # Through a host copy: a GPU copy straight from a private file mapping pins its pages, which makes the
        # process keep its own copy of every page until the mapping goes.
        for name, parameter in owner._parameters.items():
            if parameter is not None and parameter.device.type != "cuda":
                owner._parameters[name] = nn.Parameter(parameter.clone().cuda(), requires_grad=False)
        for name, buffer in owner._buffers.items():
            if buffer is not None and buffer.device.type != "cuda":
                owner._buffers[name] = buffer.clone().cuda()

    def after(owner, args, output):
        if torch.compiler.is_compiling():
            return
        parameters, buffers = owner.__dict__.pop("_host_tensors")
        owner._parameters.update(parameters)
        owner._buffers.update(buffers)

    for owner in module.modules():
        if owner._parameters or owner._buffers:
            owner.register_forward_pre_hook(before)
            owner.register_forward_hook(after)


def mapped_checkpoint_modules(low_mem: low_memory, files: list[Path]):
    """load_checkpoint_modules, with each module's weights mapped from the checkpoint in their dtypes, not copied
    to the GPU; a module copies its own there only while it runs. Adds the files they're mapped from to `files`."""
    keys = {}

    def load(policy_cls, model_file, config, modules, **kwargs):
        with _parameters_on_meta():
            policy = policy_cls(config, **kwargs)
        if not keys:
            keys.update(checkpoint_keys(policy, model_file))
        for name in modules:
            low_mem.map_weights(
                policy.get_submodule(name),
                model_file,
                checkpoint_key=lambda key, name=name: keys[f"{name}.{key}"],
            )
            if low_mem.weights_file is not None:
                files.append(low_mem.weights_file)
        _drop_unloaded(policy)
        on_gpu_while_running(policy.eval())
        return policy

    return load


def main() -> None:
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument(
        "--max_partition_size_mib",
        type=int,
        default=768,
        help="Most weights in one TensorRT engine, MiB. Smaller fits less memory but runs and builds slower.",
    )
    own.add_argument("--check", action="store_true", help=argparse.SUPPRESS)
    args, recipe = parse_args(__doc__, "executorch_tensorrt", (own,))
    if args.check:
        check_folder(args.output_dir)
        return
    if not hasattr(low_memory, "map_weights") or not importlib.util.find_spec(
        "torch_tensorrt.dynamo.conversion.impl.loop"
    ):
        raise SystemExit(
            f"This export needs Torch-TensorRT 2.16, not {torch_tensorrt.__version__}: its low_memory().map_weights "
            "(https://github.com/pytorch/TensorRT/pull/5005) and TensorRT loops "
            "(https://github.com/pytorch/TensorRT/pull/5133)."
        )
    args.output_dir = make_output_dir(args.output_dir, f"{recipe.__name__}_executorch_tensorrt_one_program")
    files = []
    with low_memory(
        stream_weights_from_disk=True,
        max_partition_size=args.max_partition_size_mib << 20,
        release_weights_after_build=True,
    ) as low_mem:
        if hasattr(recipe, "load_checkpoint_modules"):
            recipe.load_checkpoint_modules = mapped_checkpoint_modules(low_mem, files)
        exporter = recipe.Exporter(args)
        parts = list(exporter.parts())
        steps = any("timestep" in part.input_names for part in parts)
        inputs = chain_inputs(parts, exporter.noise if steps else None)
        chain = Chain(parts, list(inputs), exporter.timesteps if steps else [])
        # One program takes one set of options: a part's own, such as SDPA attention kept whole, apply to all.
        options = {**TENSORRT_OPTIONS, **{k: v for part in parts for k, v in part.tensorrt_options.items()}}
        outputs = parts[-1].output_names
        del parts
        print("Compiling policy", flush=True)
        program = exported_program(chain, tuple(inputs.values()), options)
        with patch.object(partitioner, "CapabilityBasedPartitioner", OneEnginePerDelegate):
            torch_tensorrt.compile_and_save(
                program,
                str(args.output_dir / PROGRAM),
                output_format="executorch",
                arg_inputs=[x.cuda() for x in inputs.values()],
                save_options={"use_cuda_graphs": True, "backend_config": backend_config()},
                **{**options, **low_mem.compile_settings},
            )
        del program, chain
        exporter.write({"policy": {"file": PROGRAM, "inputs": list(inputs), "outputs": outputs}})
    # The program runs the denoising steps itself.
    info = json.loads((args.output_dir / EXPORT_INFO).read_text())
    info.pop("steps", None)
    info.pop("timesteps", None)
    (args.output_dir / EXPORT_INFO).write_text(json.dumps(info, indent=2) + "\n")
    # The check runs in place of this process: an 8 GB board can't fit the policy beside what compiling kept.
    # Python deletes the weights files when it exits, which it doesn't do for an exec.
    for file in files:
        file.unlink(missing_ok=True)
    sys.stdout.flush()
    os.execv(
        sys.executable,
        [sys.executable, __file__, *sys.argv[1:], f"--output_dir={args.output_dir}", "--check"],
    )


if __name__ == "__main__":
    main()
