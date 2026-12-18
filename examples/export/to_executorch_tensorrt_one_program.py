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

"""Export a trained pi0.5 policy as one ExecuTorch program that runs on TensorRT, with no PyTorch at run time.

Like to_executorch_tensorrt.py, but the whole chunk is one program: the recipe's parts become one module, its
denoising steps a scan that Torch-TensorRT builds into a TensorRT loop, and Torch-TensorRT splits the program
into engines of at most --max_partition_size_mib of weights. Run it on the board that will run the policy:

    python examples/export/to_executorch_tensorrt_one_program.py \\
        --policy.path=lerobot/pi05_base --task="pick up the red block"

Then run the folder it writes with `lerobot-rollout --policy.path=<folder>`. It needs a Torch-TensorRT that has
its `low_memory` block (https://github.com/pytorch/TensorRT/pull/5005), which keeps the weights in a file instead
of memory, its TensorRT loops (https://github.com/pytorch/TensorRT/pull/5133), which run the denoising steps, and
one engine per ExecuTorch delegate (https://github.com/pytorch/TensorRT/pull/5170). #5133 is not merged yet, so
no released or nightly Torch-TensorRT runs this script: build Torch-TensorRT from source with all three.
"""

import argparse
import contextlib
import importlib.util
import inspect
import json
import struct
import subprocess
import sys

import torch
import torch_tensorrt
from build_engine import check_folder
from common import TENSORRT_OPTIONS, Part, device, make_output_dir, parse_args
from executorch.exir import ExecutorchBackendConfig
from executorch.exir.passes.memory_planning_pass import MemoryPlanningPass
from executorch.exir.passes.propagate_device_pass import PropagateDeviceConfig
from torch import nn
from torch._higher_order_ops.scan import scan
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.export.passes import move_to_device_pass
from torch_tensorrt.dynamo import CompilationSettings, low_memory
from torch_tensorrt.dynamo.lowering import (
    get_decompositions,
    pre_export_lowering,
    remove_alias_from_exported_program,
)

from lerobot.inference.export.engine import EXPORT_INFO, NOISE
from lerobot.policies.common.openpi_checkpoint import _drop_unloaded
from lerobot.policies.pretrained import _parameters_on_meta
from lerobot.utils.constants import OBS_STATE

PROGRAM = "policy.pte"


class PI05Chunk(nn.Module):
    """pi0.5's recipe parts as one module: the prefix, its language model's KV cache, the denoising steps as one
    scan over the timesteps, and the actions. It takes the `embed` part's inputs and the noise."""

    def __init__(self, parts: dict[str, Part], timesteps: list[float]):
        super().__init__()
        self.embed = parts["embed"].module
        self.language_model = nn.ModuleList(
            part.module for name, part in parts.items() if name.startswith("language_model_")
        )
        self.step = parts["step"].module
        self.actions = parts["actions"].module
        names = parts["embed"].input_names
        self.state_index = names.index(OBS_STATE) if OBS_STATE in parts["actions"].input_names else None
        self.register_buffer("timesteps", torch.tensor(timesteps)[:, None])

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        *embed_inputs, noise = inputs
        hidden, prefix_pad_masks = self.embed(*embed_inputs)
        cache: list[torch.Tensor] = []
        for layers in self.language_model:
            outputs = layers(hidden, prefix_pad_masks)
            if not layers.last:
                hidden, *outputs = outputs
            cache.extend(outputs)

        def step(x_t, timestep):
            return self.step(prefix_pad_masks, *cache, x_t, timestep), ()

        x_t, _ = scan(step, noise, self.timesteps)
        if self.state_index is None:
            return self.actions(x_t)
        return self.actions(x_t, embed_inputs[self.state_index])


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


def run_decompositions(
    program: torch.export.ExportedProgram, settings: CompilationSettings
) -> torch.export.ExportedProgram:
    """Decompose `program` as torch_tensorrt.dynamo.compile does, in the Torch-TensorRT installed."""
    try:
        # Torch-TensorRT's main since December 2026, which dropped filter_decomposition_table.
        from torch_tensorrt.dynamo.lowering._export_with_decomps import maybe_run_decompositions
    except ImportError:
        from torch_tensorrt.dynamo.lowering import filter_decomposition_table

        table = get_decompositions(
            settings.enable_experimental_decompositions,
            settings.decompose_attention,
            settings.use_distributed_mode_trace,
            use_fp32_acc=settings.use_fp32_acc,
        )
        return program.run_decompositions(filter_decomposition_table(table, program.graph_module))
    return maybe_run_decompositions(program, settings)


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
    program = remove_alias_from_exported_program(
        run_decompositions(pre_export_lowering(program, settings), settings)
    )
    for name, tensor in program.state_dict.items():
        if isinstance(tensor, FakeTensor):
            program.state_dict[name] = weights[name]
    program = move_to_device_pass(program, "cpu")
    # The pass records a value of None for the scan's subgraph, which Torch-TensorRT's fake tensor update would
    # then take in place of the subgraph itself.
    for node in program.graph_module.graph.find_nodes(op="get_attr"):
        if "val" in node.meta and node.meta["val"] is None:
            del node.meta["val"]
    return program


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


def images_on(policy: nn.Module, image_device: torch.device) -> None:
    """Have the policy's image preprocessing return its images on `image_device`: it puts them on its weights'
    device, which is the host for mapped weights."""
    preprocess = policy._preprocess_images

    def on_device(batch):
        images, masks = preprocess(batch)
        return [image.to(image_device) for image in images], [mask.to(image_device) for mask in masks]

    policy._preprocess_images = on_device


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
        # Before dropping: eval() runs the policy's train(), which for a policy fine-tuned with frozen parts
        # reaches parts that dropping removes.
        policy.eval()
        _drop_unloaded(policy)
        on_gpu_while_running(policy)
        images_on(policy, device())
        return policy

    return load


def has_one_engine_per_delegate() -> bool:
    """Whether Torch-TensorRT's ExecuTorch partitioner gives each engine a delegate of its own, as the backend
    requires (https://github.com/pytorch/TensorRT/pull/5170). Without it the save fails after every engine is
    built."""
    from torch_tensorrt.executorch.partitioner import TensorRTPartitioner

    return "skip_horizontal_fusion=True" in inspect.getsource(TensorRTPartitioner.partition)


def main() -> None:
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument(
        "--max_partition_size_mib",
        type=int,
        default=768,
        help="Most weights in one TensorRT engine, MiB. Smaller fits less memory but runs and builds slower.",
    )
    own.add_argument("--compile", action="store_true", help=argparse.SUPPRESS)
    args, recipe = parse_args(__doc__, "executorch_tensorrt", (own,))
    if recipe.__name__ != "pi05":
        raise SystemExit(
            f"This export builds pi0.5's recipe as one program, not {recipe.__name__}'s; "
            "export other policies with to_executorch_tensorrt.py."
        )
    missing = [
        url
        for url, present in (
            ("https://github.com/pytorch/TensorRT/pull/5005", hasattr(low_memory, "map_weights")),
            (
                "https://github.com/pytorch/TensorRT/pull/5133",
                importlib.util.find_spec("torch_tensorrt.dynamo.conversion.impl.loop") is not None,
            ),
            ("https://github.com/pytorch/TensorRT/pull/5170", has_one_engine_per_delegate()),
        )
        if not present
    ]
    if missing:
        raise SystemExit(
            f"This export needs Torch-TensorRT changes that {torch_tensorrt.__version__} lacks: {', '.join(missing)}. "
            "#5133 is not merged yet, so build Torch-TensorRT from source with #5005, #5133 and #5170."
        )
    if not args.compile:
        # As run_route does: the compile runs in a child process, whose exit frees its memory and deletes the
        # weights files, and this process then checks the folder with only the program in memory.
        args.output_dir = make_output_dir(
            args.output_dir, f"{recipe.__name__}_executorch_tensorrt_one_program"
        )
        subprocess.run(
            [sys.executable, __file__, *sys.argv[1:], f"--output_dir={args.output_dir}", "--compile"],
            check=True,
        )
        check_folder(args.output_dir)
        return
    with low_memory(
        stream_weights_from_disk=True,
        max_partition_size=args.max_partition_size_mib << 20,
        release_weights_after_build=True,
    ) as low_mem:
        recipe.load_checkpoint_modules = mapped_checkpoint_modules(low_mem)
        exporter = recipe.Exporter(args)
        parts = {part.name: part for part in exporter.parts()}
        embed = parts["embed"]
        inputs = {**dict(zip(embed.input_names, embed.inputs, strict=True)), NOISE: exporter.noise}
        chunk = PI05Chunk(parts, exporter.timesteps)
        # One program takes one set of options: a part's own, such as SDPA attention kept whole, apply to all.
        options = {
            **TENSORRT_OPTIONS,
            **{k: v for part in parts.values() for k, v in part.tensorrt_options.items()},
        }
        outputs = parts["actions"].output_names
        del parts, embed
        print("Compiling policy", flush=True)
        program = exported_program(chunk, tuple(inputs.values()), options)
        torch_tensorrt.compile_and_save(
            program,
            str(args.output_dir / PROGRAM),
            output_format="executorch",
            arg_inputs=[x.cuda() for x in inputs.values()],
            save_options={"use_cuda_graphs": True, "backend_config": backend_config()},
            **{**options, **low_mem.compile_settings},
        )
        del program, chunk
        exporter.write({"policy": {"file": PROGRAM, "inputs": list(inputs), "outputs": outputs}})
    # The program runs the denoising steps itself.
    info = json.loads((args.output_dir / EXPORT_INFO).read_text())
    info.pop("steps", None)
    info.pop("timesteps", None)
    (args.output_dir / EXPORT_INFO).write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
