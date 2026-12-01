"""Hybrid RSI + 4-wheel kick-up reset event for Thunder-Handstand-Spin-v0."""
from __future__ import annotations

import math
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_from_euler_xyz

from thunder_lab3.assets.contract import POSE, POSE_SPAWN_HEIGHT
from thunder_lab3.tasks.thunder.mdp.terms import env_indices
from ..commands import sample_handstand_commands
from ..config import (
    HANDSTAND_CMD_DIM,
    HANDSTAND_POSE,
    HANDSTAND_SPAWN_HEIGHT,
    HANDSTAND_SPAWN_PITCH_RAD,
    handstand_curriculum_state,
)


def _pose_tensor(robot, pose_dict, device, dtype):
    return torch.tensor([pose_dict[name] for name in robot.joint_names], device=device, dtype=dtype)


def reset_handstand_hybrid(
    env,
    env_ids,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    num_steps_per_iter: int = 24,
    fixed_rsi_prob: float | None = None,
    landing_rsi_prob: float = 0.35,
):
    """Spawn a curriculum-scheduled mix of 4-wheel POSE and balanced HANDSTAND_POSE states.

    Rolls the episode's initial command FIRST inside event_manager so the spawned physics pose
    (RSI vertical handstand vs flat 4-wheel kick-up) and initial spin seed match the command
    with zero race against command_manager.reset().
    """
    ids = env_indices(env_ids, env.num_envs, env.device)
    if not len(ids):
        return

    robot = env.scene[asset_cfg.name]
    device = env.device
    dtype = robot.data.root_pos_w.torch.dtype
    n = len(ids)

    cmd_cfg = env.cfg.commands.handstand_spin
    if cmd_cfg.fixed_curriculum_iteration is not None:
        current_it = float(cmd_cfg.fixed_curriculum_iteration)
    else:
        current_it = float(env.common_step_counter) / float(max(1, num_steps_per_iter))

    p_rsi = handstand_curriculum_state(current_it)["rsi_prob"] if fixed_rsi_prob is None else float(fixed_rsi_prob)

    if not hasattr(env, "_pending_handstand_reset_cmd"):
        env._pending_handstand_reset_cmd = torch.zeros((env.num_envs, HANDSTAND_CMD_DIM), device=device, dtype=dtype)
        env._pending_handstand_reset_phase = torch.zeros(env.num_envs, device=device, dtype=dtype)
        env._has_pending_handstand_reset = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
        env._handstand_started_rsi = torch.zeros(env.num_envs, dtype=torch.bool, device=device)

    play_mode = getattr(cmd_cfg, "play_mode", None)
    if play_mode == "showcase":
        cmd = torch.zeros((n, HANDSTAND_CMD_DIM), device=device, dtype=dtype)
        cmd[:, 3] = 1.0  # Showcase starts flat on 4 wheels and immediately kicks up!
        phase = torch.zeros(n, device=device, dtype=dtype)
    else:
        cmd, phase = sample_handstand_commands(
            n,
            device,
            dtype,
            current_it,
            rel_four_wheel=cmd_cfg.rel_four_wheel,
            rel_handstand=cmd_cfg.rel_handstand,
            rel_flare=cmd_cfg.rel_flare,
            fixed_mode=play_mode if play_mode in ("handstand", "spin") else None,
        )

    env._pending_handstand_reset_cmd[ids] = cmd
    env._pending_handstand_reset_phase[ids] = phase
    env._has_pending_handstand_reset[ids] = True

    is_hs_cmd = cmd[:, 3] > 0.5
    is_flare_cmd = is_hs_cmd & (cmd[:, 4] > 0.5)
    w_spin_cmd = cmd[:, 2]

    u = torch.rand(n, device=device)
    use_rsi = torch.where(is_hs_cmd, u < p_rsi, u < float(landing_rsi_prob))
    env._handstand_started_rsi[ids] = use_rsi

    # Root positions & orientations
    origins = env.scene.env_origins[ids]
    xy_jitter = (2.0 * torch.rand((n, 2), device=device, dtype=dtype) - 1.0) * (0.0 if play_mode else 0.3)
    z_flat = POSE_SPAWN_HEIGHT + torch.rand(n, device=device, dtype=dtype) * (0.0 if play_mode else 0.02)
    z_hs = HANDSTAND_SPAWN_HEIGHT + (2.0 * torch.rand(n, device=device, dtype=dtype) - 1.0) * 0.015
    pos = torch.empty((n, 3), device=device, dtype=dtype)
    pos[:, :2] = origins[:, :2] + xy_jitter
    pos[:, 2] = origins[:, 2] + torch.where(use_rsi, z_hs, z_flat)

    roll_amp = 0.0 if play_mode else math.radians(4.0)
    roll = (2.0 * torch.rand(n, device=device, dtype=dtype) - 1.0) * roll_amp
    pitch_flat = (2.0 * torch.rand(n, device=device, dtype=dtype) - 1.0) * (0.0 if play_mode else math.radians(5.0))
    pitch_hs = HANDSTAND_SPAWN_PITCH_RAD + (2.0 * torch.rand(n, device=device, dtype=dtype) - 1.0) * math.radians(6.0)
    pitch = torch.where(use_rsi, pitch_hs, pitch_flat)
    yaw = torch.zeros(n, device=device, dtype=dtype) if play_mode else (2.0 * torch.rand(n, device=device, dtype=dtype) - 1.0) * math.pi
    quat = quat_from_euler_xyz(roll, pitch, yaw)
    root_pose = torch.cat((pos, quat), dim=-1)

    # Seed partial world-Z spin velocity in RSI flare episodes
    root_vel = torch.zeros((n, 6), device=device, dtype=dtype)
    spin_seed_mask = use_rsi & is_flare_cmd
    if bool(spin_seed_mask.any()):
        seed_frac = torch.rand(n, device=device, dtype=dtype) * 0.55
        root_vel[:, 5] = torch.where(spin_seed_mask, seed_frac * w_spin_cmd, torch.zeros_like(w_spin_cmd))

    # Joint positions & velocities
    q_flat = _pose_tensor(robot, POSE, device, dtype).unsqueeze(0).expand(n, -1)
    q_hs = _pose_tensor(robot, HANDSTAND_POSE, device, dtype).unsqueeze(0).expand(n, -1)
    q_base = torch.where(use_rsi[:, None], q_hs, q_flat)
    q_noise = (2.0 * torch.rand_like(q_base) - 1.0) * (0.0 if play_mode else 0.06)
    wheel_mask = torch.tensor([name.endswith("_foot_joint") for name in robot.joint_names], device=device)
    q_noise[:, wheel_mask] = 0.0
    q_init = q_base + q_noise

    limits = robot.data.soft_joint_pos_limits.torch[ids]
    low = limits[:, :, 0]
    high = limits[:, :, 1]
    bounded = torch.isfinite(low) & torch.isfinite(high) & (~wheel_mask[None, :])
    q_init = torch.where(bounded, q_init.clamp(low, high), q_init)
    dq_init = torch.zeros_like(q_init)

    robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=ids)
    robot.write_joint_state_to_sim(position=q_init, velocity=dq_init, env_ids=ids)
