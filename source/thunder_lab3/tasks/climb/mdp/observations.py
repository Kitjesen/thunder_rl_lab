"""Climb-specific 309-D privileged critic frame resolving 96-156 cm walls without height saturation."""
from __future__ import annotations

import torch

from thunder_lab3.tasks.climb.config import CLIMB_CRITIC_HEIGHT_CLAMP, clamp_climb_height_scan
from thunder_lab3.tasks.thunder.mdp.observations import NewtonWheelMaterial, _ids, actuator_ratios
from thunder_lab3.tasks.thunder.mdp.privileged import WHEEL_BODIES, normalized_features


def climb_critic_frame(env) -> torch.Tensor:
    """Return 309-D Critic observation matching Thunder locomotion <= 96 cm and resolving up to 156 cm."""
    robot = env.scene["robot"]
    ids = _ids(env)
    sensor = env.scene["contact_forces"]
    if not hasattr(env, "_newpose_material_reader"):
        env._newpose_material_reader = NewtonWheelMaterial(env)
    if not hasattr(env, "_newpose_wheel_order_t"):
        wheel_order = [sensor.body_names.index(name) for name in WHEEL_BODIES]
        env._newpose_wheel_order = wheel_order
        env._newpose_wheel_order_t = torch.tensor(
            wheel_order, dtype=torch.long, device=robot.data.joint_pos.torch.device
        )
    raw_height = (
        env.scene["height_scanner"].data.pos_w.torch[:, 2:3]
        - env.scene["height_scanner"].data.ray_hits_w.torch[..., 2]
        - 0.5
    )
    height = clamp_climb_height_scan(raw_height, clamp_range=CLIMB_CRITIC_HEIGHT_CLAMP)
    kp, kd = actuator_ratios(robot, ids)
    privileged = normalized_features(
        robot.data.joint_acc.torch[:, ids],
        robot.actuators.applied_effort.torch[:, ids],
        sensor.data.net_normal_forces_w.torch[:, env._newpose_wheel_order_t],
        env.episode_length_buf == 0,
        check_finite=False,
    )
    core = torch.cat(
        (
            robot.data.root_lin_vel_b.torch,
            robot.data.root_ang_vel_b.torch,
            robot.data.projected_gravity_b.torch,
            env.command_manager.get_command("base_velocity"),
            (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch)[:, env._newpose_joint_order_leg_t],
            (robot.data.joint_vel.torch - robot.data.default_joint_vel.torch)[:, ids],
            env.action_manager.action,
        ),
        dim=-1,
    ).clamp(-100, 100)
    result = torch.cat(
        (core, height, kp, kd, env._newpose_material_reader.read(check_finite=False), privileged),
        dim=-1,
    )
    if result.shape != (env.num_envs, 309) or not torch.isfinite(result).all():
        raise RuntimeError(f"Expected finite climb critic observations [N,309], got {result.shape}")
    return result


__all__ = ["climb_critic_frame"]
