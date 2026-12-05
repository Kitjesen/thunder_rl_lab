"""Hybrid RSI + 4-wheel kick-up / tuck-spin reset event for Thunder-Handstand-Spin-v0 (v2)."""
from __future__ import annotations

import math
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_from_euler_xyz

from thunder_lab3.assets.contract import POSE, POSE_SPAWN_HEIGHT
from thunder_lab3.tasks.thunder.mdp.terms import env_indices
from ..commands import sample_handstand_commands
from ..config import (
    HANDSTAND_B_PITCH_RAD,
    HANDSTAND_B_POSE,
    HANDSTAND_B_SPAWN_HEIGHT,
    HANDSTAND_CMD_DIM,
    HANDSTAND_D_PITCH_RAD,
    HANDSTAND_D_POSE,
    HANDSTAND_D_SPAWN_HEIGHT,
    HANDSTAND_EFFORT_SCALE_LEG_RANGE,
    HANDSTAND_EFFORT_SCALE_WHEEL_RANGE,
    HS_HIGH_SPIN_START_RAD_S,
    SPIN4_TUCK_POSE,
    SPIN4_TUCK_SPAWN_HEIGHT,
    SPIN4_TUCK_START_RAD_S,
    handstand_curriculum_state,
)


def randomize_actuator_effort_limits(
    env,
    env_ids,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    leg_scale_range: tuple[float, float] = HANDSTAND_EFFORT_SCALE_LEG_RANGE,
    wheel_scale_range: tuple[float, float] = HANDSTAND_EFFORT_SCALE_WHEEL_RANGE,
):
    """Per-episode battery voltage sag / thermal derating scaling on leg & wheel torque limits."""
    ids = env_indices(env_ids, env.num_envs, env.device)
    if not len(ids):
        return
    robot = env.scene[asset_cfg.name]
    for group_name, s_range in (("legs", leg_scale_range), ("wheels", wheel_scale_range)):
        act = robot.actuators.get(group_name)
        if act is None:
            continue
        lo, hi = float(s_range[0]), float(s_range[1])
        scale = (lo + torch.rand((len(ids), 1), device=env.device) * (hi - lo))
        for attr in ("effort_limit", "saturation_effort"):
            val = getattr(act, attr, None)
            if isinstance(val, torch.Tensor) and val.ndim == 2 and val.shape[0] == env.num_envs:
                cache_key = f"_hs_default_{group_name}_{attr}"
                default = getattr(env, cache_key, None)
                if default is None:
                    default = val.clone()
                    setattr(env, cache_key, default)
                val[ids] = default[ids] * scale.to(dtype=val.dtype)
        # Sync implicit wheel effort limit into Newton backend if supported
        if group_name == "wheels" and hasattr(robot, "write_joint_effort_limit_to_sim"):
            lim = getattr(act, "effort_limit", None)
            if isinstance(lim, torch.Tensor) and lim.ndim == 2:
                robot.write_joint_effort_limit_to_sim(lim[ids], joint_ids=act.joint_indices, env_ids=ids)


_POSE_TENSOR_CACHE: dict[tuple, torch.Tensor] = {}


def _pose_tensor(robot, pose_dict, device, dtype):
    key = (id(pose_dict), tuple(robot.joint_names), device, dtype)
    cached = _POSE_TENSOR_CACHE.get(key)
    if cached is None:
        cached = torch.tensor([pose_dict[name] for name in robot.joint_names], device=device, dtype=dtype)
        _POSE_TENSOR_CACHE[key] = cached
    return cached


def reset_handstand_hybrid(
    env,
    env_ids,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    num_steps_per_iter: int = 24,
    fixed_rsi_prob: float | None = None,
    landing_rsi_prob: float = 0.55,
    spin_landing_rsi_prob: float = 0.45,
):
    """Spawn a curriculum-scheduled mix across all 4 actions with zero command/pose race:
    - Handstand Pose B & D': RSI in Pose B (84 deg) or Pose D' (89 deg + spin seed) vs flat/spinning 4-wheel kick-up.
    - 4-wheel tuck spin: 50% POSE / 50% SPIN4_TUCK_POSE (with partial spin seed).
    - 4-wheel normal/landing: 35% RSI in Pose B to practice smooth handstand -> 4-wheel landing.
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
        env._has_pending_handstand_reset = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
        env._handstand_started_rsi = torch.zeros(env.num_envs, dtype=torch.bool, device=device)

    play_mode = getattr(cmd_cfg, "play_mode", None)
    if play_mode == "showcase":
        cmd = torch.zeros((n, HANDSTAND_CMD_DIM), device=device, dtype=dtype)
        cmd[:, 2] = 7.0  # Showcase starts flat on 4 wheels into tucked spin -> kick-up -> D' spin -> land
    else:
        cmd = sample_handstand_commands(
            n,
            device,
            dtype,
            current_it,
            rel_four_loco=cmd_cfg.rel_four_loco,
            rel_four_spin=cmd_cfg.rel_four_spin,
            rel_hs_loco=cmd_cfg.rel_hs_loco,
            rel_hs_spin=cmd_cfg.rel_hs_spin,
            fixed_mode=play_mode if play_mode in ("handstand", "spin") else None,
        )

    env._pending_handstand_reset_cmd[ids] = cmd
    env._has_pending_handstand_reset[ids] = True

    is_hs_cmd = cmd[:, 3] > 0.5
    w_spin_cmd = cmd[:, 2]
    is_hs_high_spin = is_hs_cmd & (w_spin_cmd.abs() >= HS_HIGH_SPIN_START_RAD_S)
    is_four_spin = (~is_hs_cmd) & (w_spin_cmd.abs() >= SPIN4_TUCK_START_RAD_S)
    is_four_loco = (~is_hs_cmd) & (~is_four_spin)

    u = torch.rand(n, device=device)
    eff_spin_land_rsi = 0.0 if play_mode else float(spin_landing_rsi_prob)
    # RSI handstand spawn for handstand tasks (p_rsi), 4-wheel landing (landing_rsi_prob), & spinning 4W landing (v2.20)
    use_hs_rsi = torch.where(
        is_hs_cmd,
        u < p_rsi,
        torch.where(is_four_loco, u < float(landing_rsi_prob), u < eff_spin_land_rsi),
    )
    # Within RSI handstand:
    # - High-spin handstand commands spawn in Pose D'
    # - Emergency 4-wheel landing RSI spawns 50% in Pose B (0 spin) and 50% in spinning Pose D' (mid-spin drop!)
    # - Spinning 4-wheel landing RSI (v2.20) spawns 100% in Pose D' matching target spin (HS +-7.5 -> 4W +-7.5)
    u_land_d = torch.rand(n, device=device)
    spawn_emergency_spin_land = use_hs_rsi & is_four_loco & (u_land_d < 0.50)
    spawn_spin_land_d = use_hs_rsi & is_four_spin
    spawn_pose_d = use_hs_rsi & (is_hs_high_spin | spawn_emergency_spin_land | spawn_spin_land_d)
    spawn_pose_b = use_hs_rsi & (~spawn_pose_d)

    # Within flat 4-wheel starts, spawn tucked low crouch on 50% of 4-wheel spin envs and 55% of kick-up envs
    u2 = torch.rand(n, device=device)
    spawn_tuck4 = (~use_hs_rsi) & (
        (is_four_spin & (u2 < 0.50)) | (is_hs_cmd & (u2 < 0.55))
    ) & (torch.zeros(n, dtype=torch.bool, device=device) if play_mode else torch.ones(n, dtype=torch.bool, device=device))

    env._handstand_started_rsi[ids] = use_hs_rsi

    # Root positions & orientations
    origins = env.scene.env_origins[ids]
    xy_jitter = (2.0 * torch.rand((n, 2), device=device, dtype=dtype) - 1.0) * (0.0 if play_mode else 0.3)
    z_jitter = (2.0 * torch.rand(n, device=device, dtype=dtype) - 1.0) * (0.0 if play_mode else 0.015)

    z_target = torch.full((n,), POSE_SPAWN_HEIGHT, device=device, dtype=dtype)
    z_target = torch.where(spawn_tuck4, torch.full_like(z_target, SPIN4_TUCK_SPAWN_HEIGHT), z_target)
    z_target = torch.where(spawn_pose_b, torch.full_like(z_target, HANDSTAND_B_SPAWN_HEIGHT), z_target)
    z_target = torch.where(spawn_pose_d, torch.full_like(z_target, HANDSTAND_D_SPAWN_HEIGHT), z_target)

    pos = torch.empty((n, 3), device=device, dtype=dtype)
    pos[:, :2] = origins[:, :2] + xy_jitter
    pos[:, 2] = origins[:, 2] + z_target + z_jitter

    roll_amp = 0.0 if play_mode else math.radians(4.0)
    roll = (2.0 * torch.rand(n, device=device, dtype=dtype) - 1.0) * roll_amp
    pitch_noise_flat = (2.0 * torch.rand(n, device=device, dtype=dtype) - 1.0) * (0.0 if play_mode else math.radians(5.0))
    pitch_noise_hs = (2.0 * torch.rand(n, device=device, dtype=dtype) - 1.0) * math.radians(5.0)
    pitch = torch.where(
        spawn_pose_d,
        HANDSTAND_D_PITCH_RAD + pitch_noise_hs,
        torch.where(spawn_pose_b, HANDSTAND_B_PITCH_RAD + pitch_noise_hs, pitch_noise_flat),
    )
    yaw = torch.zeros(n, device=device, dtype=dtype) if play_mode else (2.0 * torch.rand(n, device=device, dtype=dtype) - 1.0) * math.pi
    quat = quat_from_euler_xyz(roll, pitch, yaw)
    root_pose = torch.cat((pos, quat), dim=-1)

    # Seed partial world-Z spin velocity for RSI high-speed spin, emergency mid-spin landings, & spinning kick-ups
    root_vel = torch.zeros((n, 6), device=device, dtype=dtype)
    if not play_mode:
        seed_mask = spawn_pose_d | (spawn_tuck4 & is_four_spin) | (spawn_tuck4 & is_hs_cmd)
        if bool(seed_mask.any()):
            seed_frac = torch.rand(n, device=device, dtype=dtype) * 0.55
            # Full-speed 4W-spin -> handstand practice: seed 35%..105% of target spin (up to +-8.5 rad/s)
            spin_kick_frac = 0.35 + torch.rand(n, device=device, dtype=dtype) * 0.70
            # Full-speed Pose D' -> 4W-spin landing practice (v2.20): seed 50%..105% of target spin (up to +-8.5 rad/s)
            spin_land_frac = 0.50 + torch.rand(n, device=device, dtype=dtype) * 0.55
            # For spinning kick-ups or emergency mid-spin drops where w_spin_cmd is small, seed +-5..10 rad/s spin
            kick_spin = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0).to(dtype) * (
                5.0 + 5.0 * torch.rand(n, device=device, dtype=dtype)
            )
            emerg_spin = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0).to(dtype) * (
                5.0 + 5.5 * torch.rand(n, device=device, dtype=dtype)
            )
            is_spin_kick = spawn_tuck4 & is_hs_cmd
            target_seed_w = torch.where(
                spawn_emergency_spin_land,
                emerg_spin,
                torch.where(is_spin_kick & (w_spin_cmd.abs() < 2.0), kick_spin, w_spin_cmd),
            )
            eff_frac = torch.where(
                spawn_emergency_spin_land,
                torch.ones_like(seed_frac),
                torch.where(
                    spawn_spin_land_d,
                    spin_land_frac,
                    torch.where(is_spin_kick, spin_kick_frac, seed_frac),
                ),
            )
            seeded_w = (eff_frac * target_seed_w).clamp(-10.5, 10.5)
            root_vel[:, 5] = torch.where(seed_mask, seeded_w, torch.zeros_like(w_spin_cmd))

    # Joint positions & velocities
    q_flat = _pose_tensor(robot, POSE, device, dtype).unsqueeze(0).expand(n, -1)
    q_tuck4 = _pose_tensor(robot, SPIN4_TUCK_POSE, device, dtype).unsqueeze(0).expand(n, -1)
    q_b = _pose_tensor(robot, HANDSTAND_B_POSE, device, dtype).unsqueeze(0).expand(n, -1)
    q_d = _pose_tensor(robot, HANDSTAND_D_POSE, device, dtype).unsqueeze(0).expand(n, -1)

    q_base = torch.where(spawn_tuck4[:, None], q_tuck4, q_flat)
    q_base = torch.where(spawn_pose_b[:, None], q_b, q_base)
    q_base = torch.where(spawn_pose_d[:, None], q_d, q_base)

    q_noise = (2.0 * torch.rand_like(q_base) - 1.0) * (0.0 if play_mode else 0.05)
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
