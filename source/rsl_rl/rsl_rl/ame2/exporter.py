"""TorchScript (.pt) and ONNX (.onnx) exporters for AME-2 Teacher, Student, and MappingNet."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import torch
from tensordict import TensorDict

from rsl_rl.ame2.modules.mapping_net import MappingNet
from rsl_rl.ame2.modules.models import AME2ActorCritic


def export_ame2_jit(
    policy: AME2ActorCritic,
    obs_sample: TensorDict,
    path: str | os.PathLike,
    filename: str = "policy.pt",
) -> str:
    """Export Teacher (for Phase 2 distillation) or Student (for deployment) as TorchScript."""
    out_dir = Path(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename

    if policy.is_student:
        wrapper = copy.deepcopy(policy.as_student_deploy()).to("cpu").eval()
        example_inputs = (
            obs_sample["student_prop_hist"][:1].detach().to("cpu", dtype=torch.float32),
            obs_sample["student_cmds"][:1].detach().to("cpu", dtype=torch.float32),
            obs_sample["neural_map"][:1].detach().to("cpu", dtype=torch.float32),
        )
    else:
        wrapper = copy.deepcopy(policy.as_teacher_jit()).to("cpu").eval()
        example_inputs = (
            obs_sample["teacher_prop"][:1].detach().to("cpu", dtype=torch.float32),
            obs_sample["teacher_mapping"][:1].detach().to("cpu", dtype=torch.float32),
        )

    with torch.no_grad():
        eager_out = wrapper(*example_inputs)
        traced = torch.jit.trace(wrapper, example_inputs)
        traced_out = traced(*example_inputs)

    if isinstance(eager_out, tuple):
        for a, b in zip(eager_out, traced_out):
            if not torch.allclose(a, b, atol=1e-5, rtol=1e-4):
                raise RuntimeError("AME-2 TorchScript export parity check failed")
    elif not torch.allclose(eager_out, traced_out, atol=1e-5, rtol=1e-4):
        raise RuntimeError("AME-2 TorchScript export parity check failed")

    traced.save(str(out_path))
    return str(out_path)


def export_ame2_onnx(
    policy: AME2ActorCritic,
    obs_sample: TensorDict,
    path: str | os.PathLike,
    filename: str = "policy.onnx",
    opset_version: int = 17,
    verbose: bool = False,
) -> str:
    """Export AME-2 Teacher or Student actor to ONNX (opset 17, dynamic batch axis)."""
    out_dir = Path(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename

    if policy.is_student:
        wrapper = copy.deepcopy(policy.as_student_deploy()).to("cpu").eval()
        example_inputs = (
            obs_sample["student_prop_hist"][:1].detach().to("cpu", dtype=torch.float32),
            obs_sample["student_cmds"][:1].detach().to("cpu", dtype=torch.float32),
            obs_sample["neural_map"][:1].detach().to("cpu", dtype=torch.float32),
        )
        input_names = ["student_prop_hist", "student_cmds", "neural_map"]
        output_names = ["actions"]
    else:
        wrapper = copy.deepcopy(policy.as_teacher_jit()).to("cpu").eval()
        example_inputs = (
            obs_sample["teacher_prop"][:1].detach().to("cpu", dtype=torch.float32),
            obs_sample["teacher_mapping"][:1].detach().to("cpu", dtype=torch.float32),
        )
        input_names = ["teacher_prop", "teacher_mapping"]
        output_names = ["actions", "attn_out", "global_feat"]

    dynamic_axes = {name: {0: "batch"} for name in (*input_names, *output_names)}
    export_kwargs = dict(
        export_params=True,
        opset_version=int(opset_version),
        verbose=verbose,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )
    try:
        torch.onnx.export(wrapper, example_inputs, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, example_inputs, str(out_path), **export_kwargs)
    return str(out_path)


def export_mapping_net_jit(
    model: MappingNet,
    height: int,
    width: int,
    path: str | os.PathLike,
    filename: str = "mapping_net.pt",
) -> str:
    """Export ``MappingNet`` as TorchScript for Phase 2 in-the-loop simulation & deployment."""
    out_dir = Path(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename

    cpu_model = copy.deepcopy(model).to("cpu").eval()
    sample = torch.zeros(1, cpu_model.in_channels, int(height), int(width), dtype=torch.float32)
    with torch.no_grad():
        eager_elev, eager_lv = cpu_model(sample)
        traced = torch.jit.trace(cpu_model, sample)
        traced_elev, traced_lv = traced(sample)
    if not (torch.allclose(eager_elev, traced_elev, atol=1e-5) and torch.allclose(eager_lv, traced_lv, atol=1e-5)):
        raise RuntimeError("MappingNet TorchScript export parity check failed")
    traced.save(str(out_path))
    return str(out_path)
