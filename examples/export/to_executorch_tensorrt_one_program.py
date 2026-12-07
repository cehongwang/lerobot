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

Like to_executorch_tensorrt.py, but the folder holds one `.pte` file with a method for each part of the
chain, and Torch-TensorRT splits a part with more than --max_partition_size_mib of weights into several
engines. Run it on the board that will run the policy:

    python examples/export/to_executorch_tensorrt_one_program.py \\
        --policy.path=lerobot/pi05_base --task="pick up the red block"

Then run the folder it writes with `lerobot-rollout --policy.path=<folder>`. It compiles inside Torch-TensorRT
2.16's `low_memory` block (https://github.com/pytorch/TensorRT/pull/5005).

A process keeps some of the memory of what it ran until it exits, so the export runs in three: one runs the
recipe in PyTorch and saves each part's program, weights and example inputs; one compiles them, reading the
weights from disk, into the `.pte`; the first then checks the folder with only the compiled program in memory.
"""

import argparse
import contextlib
import importlib.util
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch_tensorrt
from build_engine import check_folder
from common import TENSORRT_OPTIONS, Part, free_memory, make_output_dir, parse_args
from to_executorch_tensorrt import backend_config
from torch import nn
from torch._higher_order_ops.scan import scan
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.export.passes import move_to_device_pass
from torch_tensorrt._compile import _with_tensorrt_alignment
from torch_tensorrt.dynamo import CompilationSettings, low_memory
from torch_tensorrt.dynamo._exporter import export as export_graph
from torch_tensorrt.dynamo.lowering import (
    filter_decomposition_table,
    get_decompositions,
    pre_export_lowering,
    remove_alias_from_exported_program,
)
from torch_tensorrt.dynamo.runtime._offloaded_engines import offload_engines_to_disk
from torch_tensorrt.dynamo.tools import save_weights_for_mapping
from torch_tensorrt.executorch import export as export_methods, partitioner

from lerobot.inference.export.engine import EXPORT_INFO, NOISE
from lerobot.policies.common.openpi_checkpoint import _drop_unloaded
from lerobot.policies.pretrained import _parameters_on_meta

PROGRAM = "policy.pte"
# What the first process saves for the second, deleted once the program is written.
PARTS = "parts"


class OneEnginePerDelegate(partitioner.CapabilityBasedPartitioner):
    """The TensorRT backend runs one engine per delegate, so independent engines are not grouped together."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, skip_horizontal_fusion=True)


class Denoise(nn.Module):
    """The recipe's denoising step once per timestep, as a scan that Torch-TensorRT builds into a TensorRT loop:
    one engine runs every step, with one copy of the step's layers."""

    def __init__(self, step: nn.Module, timesteps: list[float]):
        super().__init__()
        self.step = step
        self.register_buffer("timesteps", torch.tensor(timesteps)[:, None])

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        *context, noise = inputs
        x_t, _ = scan(lambda x_t, timestep: (self.step(*context, x_t, timestep), ()), noise, self.timesteps)
        return x_t


def as_denoise(part: Part, timesteps: list[float]) -> Part:
    """The step part as one that takes the noise instead of x_t and the timestep, and returns the denoised x_t."""
    inputs = (*part.inputs[:-2], part.inputs[-2])
    return Part(
        "denoise",
        Denoise(part.module, timesteps),
        inputs,
        [*part.input_names[:-2], NOISE],
        ["x_t"],
        part.tensorrt_options,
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


def lowered_program(part: Part) -> torch.export.ExportedProgram:
    """The part's program as torch_tensorrt.dynamo.compile lowers it, traced with fake CUDA weights: the recipe's
    CUDA autocast regions become explicit casts, as on the GPU, with no weights copied there."""
    settings = CompilationSettings(**{**TENSORRT_OPTIONS, **part.tensorrt_options})
    fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
    with fake_cuda_weights(part.module, fake_mode), torch.no_grad():
        program = torch.export.export(part.module, tuple(fake_mode.from_tensor(x) for x in part.inputs))
    program = pre_export_lowering(program, settings)
    table = get_decompositions(
        settings.enable_experimental_decompositions,
        settings.decompose_attention,
        settings.use_distributed_mode_trace,
        use_fp32_acc=settings.use_fp32_acc,
    )
    program = program.run_decompositions(filter_decomposition_table(table, program.graph_module))
    return remove_alias_from_exported_program(program)


def replace_weights(program: torch.export.ExportedProgram, device: str) -> None:
    """Swap the program's weights for empty tensors of the same shapes and dtypes on `device`."""
    for name, tensor in program.state_dict.items():
        empty = torch.empty(tensor.shape, dtype=tensor.dtype, device=device)
        program.state_dict[name] = (
            torch.nn.Parameter(empty, tensor.requires_grad)
            if isinstance(tensor, torch.nn.Parameter)
            else empty
        )


def save_part(part: Part, folder: Path) -> None:
    """Save the part's weights as a file the compile maps from disk, and its program without them."""
    weights = part.module.state_dict(keep_vars=True)
    program = lowered_program(part)
    for name, tensor in program.state_dict.items():
        if isinstance(tensor, FakeTensor):
            program.state_dict[name] = weights[name]
    save_weights_for_mapping(program.module(), folder / f"{part.name}.safetensors")
    # Empty CPU tensors take no memory until written, so moving the program to the CPU copies no weights.
    replace_weights(program, "cpu")
    # move_to_device_pass leaves a scan body on the GPU, so the denoise part stays there.
    if part.name != "denoise":
        program = move_to_device_pass(program, "cpu")
    replace_weights(program, "meta")
    torch.export.save(program, folder / f"{part.name}.pt2")
    torch.save(([x.detach().cpu() for x in part.inputs], part.tensorrt_options), folder / f"{part.name}.pt")


def load_part(
    folder: Path, name: str, low_mem: low_memory
) -> tuple[torch.export.ExportedProgram, list[torch.Tensor], dict]:
    """The saved program with its weights mapped from disk, its example inputs on the GPU, and its options."""
    program = torch.export.load(folder / f"{name}.pt2")
    module = program.module()
    # torch.export.load gives every meta tensor one storage, by which map_weights would tie them all together;
    # a tensor under several names stays one tensor.
    fresh = {}
    for owner in module.modules():
        for table in (owner._parameters, owner._buffers):
            for key, tensor in table.items():
                if tensor is not None and tensor.is_meta:
                    if id(tensor) not in fresh:
                        empty = torch.empty(tensor.shape, dtype=tensor.dtype, device="meta")
                        is_parameter = isinstance(tensor, torch.nn.Parameter)
                        fresh[id(tensor)] = (
                            torch.nn.Parameter(empty, tensor.requires_grad) if is_parameter else empty
                        )
                    table[key] = fresh[id(tensor)]
    low_mem.map_weights(module, existing_weights_file_for_mapping=folder / f"{name}.safetensors")
    for key, tensor in program.state_dict.items():
        is_parameter = isinstance(tensor, torch.nn.Parameter)
        program.state_dict[key] = module.get_parameter(key) if is_parameter else module.get_buffer(key)
    if unmapped := [key for key, tensor in program.state_dict.items() if tensor.is_meta]:
        raise SystemExit(f"{name}: weights missing from {name}.safetensors: {unmapped[:5]}")
    if name == "denoise":
        for table in (program.state_dict, program.constants):
            for key, tensor in table.items():
                cuda = tensor.cuda()
                table[key] = (
                    nn.Parameter(cuda, tensor.requires_grad) if isinstance(tensor, nn.Parameter) else cuda
                )
    inputs, options = torch.load(folder / f"{name}.pt")
    return program, [x.cuda() for x in inputs], options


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


def mapped_checkpoint_modules(low_mem: low_memory):
    """load_checkpoint_modules, with each module's weights mapped from the checkpoint in their dtypes, not copied
    to the GPU; a module copies its own there only while it runs."""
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
        _drop_unloaded(policy)
        on_gpu_while_running(policy.eval())
        return policy

    return load


def prepare(args: argparse.Namespace, recipe) -> None:
    """Run the recipe's parts in PyTorch, one in memory at a time, saving each, and write the folder."""
    with low_memory(stream_weights_from_disk=True) as low_mem:
        if hasattr(recipe, "load_checkpoint_modules"):
            recipe.load_checkpoint_modules = mapped_checkpoint_modules(low_mem)
        save_parts(args, recipe)


def save_parts(args: argparse.Namespace, recipe) -> None:
    parts = args.output_dir / PARTS
    parts.mkdir()
    exporter = recipe.Exporter(args)
    timesteps = getattr(exporter, "timesteps", None)
    programs = {}
    for part in exporter.parts():
        if part.name == "step" and timesteps:
            part = as_denoise(part, timesteps)
        programs[part.name] = {
            "file": PROGRAM,
            "method": part.name,
            "inputs": part.input_names,
            "outputs": part.output_names,
        }
        print(f"Saving {part.name}", flush=True)
        save_part(part, parts)
        del part
        free_memory()
    exporter.write(programs)
    if "denoise" in programs:
        # The denoise method runs the steps itself, so the rollout calls it once.
        info = json.loads((args.output_dir / EXPORT_INFO).read_text())
        info.pop("steps", None)
        info.pop("timesteps", None)
        (args.output_dir / EXPORT_INFO).write_text(json.dumps(info, indent=2) + "\n")


def compile_program(args: argparse.Namespace) -> None:
    """Compile the saved parts into one program, each built engine kept on disk until the program is written."""
    parts = args.output_dir / PARTS
    names = list(json.loads((args.output_dir / EXPORT_INFO).read_text())["programs"])
    methods = {}
    with offload_engines_to_disk():
        for name in names:
            print(f"Compiling {name}", flush=True)
            with low_memory(
                stream_weights_from_disk=True,
                max_partition_size=args.max_partition_size_mib << 20,
                release_weights_after_build=True,
            ) as low_mem:
                program, inputs, options = load_part(parts, name, low_mem)
                compiled = torch_tensorrt.dynamo.compile(
                    program, arg_inputs=inputs, **{**TENSORRT_OPTIONS, **options, **low_mem.compile_settings}
                )
                del program
            methods[name] = export_graph(compiled, use_legacy_exporter=True, share_tensors=True)
            del compiled
            free_memory()
        with patch.object(partitioner, "CapabilityBasedPartitioner", OneEnginePerDelegate):
            edge = export_methods(methods, use_cuda_graphs=True)
        program = edge.to_executorch(config=_with_tensorrt_alignment(backend_config()))
        with (args.output_dir / PROGRAM).open("wb") as file:
            program.write_to_file(file)
    shutil.rmtree(parts)


def main() -> None:
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument(
        "--max_partition_size_mib",
        type=int,
        default=1024,
        help="Most weights in one TensorRT engine, MiB. Smaller fits less memory but runs and builds slower.",
    )
    own.add_argument("--stage", choices=("prepare", "compile"), help=argparse.SUPPRESS)
    args, recipe = parse_args(__doc__, "executorch_tensorrt", (own,))
    if not hasattr(low_memory, "map_weights"):
        raise SystemExit(
            f"This export needs Torch-TensorRT 2.16's low_memory().map_weights; {torch_tensorrt.__version__} has "
            "none (https://github.com/pytorch/TensorRT/pull/5005)."
        )
    if importlib.util.find_spec("torch_tensorrt.dynamo.conversion.impl.loop") is None:
        raise SystemExit(
            f"This export needs Torch-TensorRT 2.16's TensorRT loops for scan; {torch_tensorrt.__version__} has "
            "none (https://github.com/pytorch/TensorRT/pull/5133)."
        )
    if args.stage == "prepare":
        prepare(args, recipe)
    elif args.stage == "compile":
        compile_program(args)
    else:
        args.output_dir = make_output_dir(
            args.output_dir, f"{recipe.__name__}_executorch_tensorrt_one_program"
        )
        for stage in ("prepare", "compile"):
            command = [
                sys.executable,
                __file__,
                *sys.argv[1:],
                f"--output_dir={args.output_dir}",
                f"--stage={stage}",
            ]
            subprocess.run(command, check=True)
        check_folder(args.output_dir)


if __name__ == "__main__":
    main()
