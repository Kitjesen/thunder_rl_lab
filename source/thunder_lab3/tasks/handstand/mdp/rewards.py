"""Reward and termination terms for Thunder-Handstand-Spin-v0."""
from __future__ import annotations

import torch

from ..config import (
    HANDSTAND_BASE_HEIGHT,
    REAR_HANDSTAND_TARGET,
    handstand_alignment_gate,
    horizontal_heading_frame,
    target_gravity_b,
    thomas_flare_rear_targets,
    vertical_spin_rate,
)
from thunder_lab3.assets.contract import POSE_CONTACT_HEIGHT
from thunder_lab3.tasks.thunder.mdp.privileged import WHEEL_BODIES

REAR_LEG_JOINTS = (
    "rr_hip_joint", "rr_thigh_joint", "rr_calf_joint",
    "rl_hip_joint", "rl_thigh_joint", "rl_calf_joint",
)
FRONT_HIP_JOINTS = ("fr_hip_joint", "fl_hip_joint")
REAR_WHEEL_BODIES = ("rr_foot_Link", "rl_foot_Link")


def _cmd(env):
    return env.command_manager.get_command("handstand_spin")


def _wheel_sensor_ids(env, sensor_name="contact_forces"):
    key = f"_hs_wheel_sensor_ids_{sensor_name}"
    if not hasattr(env, key):
        sensor = env.scene.sensors[sensor_name]
        setattr(env, key, [sensor.body_names.index(n) for n in WHEEL_BODIES])
    return getattr(env, key)


def _rear_wheel_body_ids(env):
    if not hasattr(env, "_hs_rear_wheel_body_ids"):
        robot = env.scene["robot"]
        env._hs_rear_wheel_body_ids = [robot.body_names.index(n) for n in REAR_WHEEL_BODIES]
    return env._hs_rear_wheel_body_ids


def _rear_joint_ids(env):
    if not hasattr(env, "_hs_rear_joint_ids"):
        robot = env.scene["robot"]
        env._hs_rear_joint_ids = [robot.joint_names.index(n) for n in REAR_LEG_JOINTS]
    return env._hs_rear_joint_ids


def _front_hip_ids(env):
    if not hasattr(env, "_hs_front_hip_ids"):
        robot = env.scene["robot"]
        env._hs_front_hip_ids = [robot.joint_names.index(n) for n in FRONT_HIP_JOINTS]
    return env._hs_front_hip_ids


def _mode_transition_scale(env, grace_s: float = 1.5, min_scale: float = 0.2) -> torch.Tensor:
    """Relax angular/vertical damping briefly right after a 4-wheel <-> handstand transition."""
    term = env.command_manager.get_term("handstand_spin")
    elapsed = getattr(term, "time_since_mode_switch", None)
    if elapsed is None:
        return torch.ones(env.num_envs, device=env.device)
    alpha = (elapsed / grace_s).clamp(0.0, 1.0)
    return min_scale + (1.0 - min_scale) * alpha


def orientation_shaping(env, sigma: float = 0.25) -> torch.Tensor:
    """Broad exponential alignment of projected_gravity_b to mode-dependent target gravity vector."""
    cmd = _cmd(env)
    g = env.scene["robot"].data.projected_gravity_b.torch
    g_star = target_gravity_b(cmd[:, 3], cmd[:, 4])
    err_sq = (g - g_star).square().sum(dim=-1)
    return torch.exp(-err_sq / sigma)


def orientation_precision(env, sigma: float = 0.03) -> torch.Tensor:
    """Tight exponential lock on vertical handstand (or flat 4-wheel) attitude once near target."""
    return orientation_shaping(env, sigma=sigma)


def mode_wheel_contacts(env, sensor_cfg, force_threshold: float = 15.0) -> torch.Tensor:
    """Reward front-2-down + rear-2-up in handstand mode, and all-4-down in 4-wheel mode."""
    cmd = _cmd(env)
    sensor = env.scene.sensors[sensor_cfg.name]
    w_ids = _wheel_sensor_ids(env, sensor_cfg.name)
    forces = sensor.data.net_normal_forces_w_history.torch[:, :, w_ids].norm(dim=-1).amax(dim=1)
    in_contact = (forces > force_threshold).float()
    front_down = 0.5 * (in_contact[:, 0] + in_contact[:, 1])
    rear_up = 0.5 * ((1.0 - in_contact[:, 2]) + (1.0 - in_contact[:, 3]))
    hs_reward = front_down * rear_up
    four_wheel_reward = 0.25 * in_contact.sum(dim=-1)
    return torch.where(cmd[:, 3] > 0.5, hs_reward, four_wheel_reward)


def rear_wheels_height(env, min_h: float = 0.15, span_h: float = 0.85) -> torch.Tensor:
    """Dense monotonic kick-up reward for lifting RR and RL wheels high into the sky during handstand."""
    cmd = _cmd(env)
    robot = env.scene["robot"]
    rear_z = robot.data.body_pos_w.torch[:, _rear_wheel_body_ids(env), 2]
    progress = ((rear_z - min_h) / span_h).clamp(0.0, 1.0).mean(dim=-1)
    return torch.where(cmd[:, 3] > 0.5, progress, torch.zeros_like(progress))


def mode_base_height_exp(env, hs_std: float = 0.14, flat_std: float = 0.08) -> torch.Tensor:
    """Keep base high (~0.775 m, >30 cm nose clearance) in handstand and 0.46 m in 4-wheel mode."""
    cmd = _cmd(env)
    base_z = env.scene["robot"].data.root_pos_w.torch[:, 2]
    is_hs = cmd[:, 3] > 0.5
    target = torch.where(is_hs, torch.full_like(base_z, HANDSTAND_BASE_HEIGHT), torch.full_like(base_z, POSE_CONTACT_HEIGHT))
    std = torch.where(is_hs, torch.full_like(base_z, hs_std), torch.full_like(base_z, flat_std))
    return torch.exp(-((base_z - target) / std).square())


def track_lin_vel_horiz_exp(env, std: float = 0.5) -> torch.Tensor:
    """Singularity-free horizontal velocity tracking along (f_h, y_h) across flat & handstand."""
    cmd = _cmd(env)
    robot = env.scene["robot"]
    vel_xy = robot.data.root_lin_vel_w.torch[:, :2]
    fh, yh = horizontal_heading_frame(robot.data.root_quat_w.torch)
    v_fwd = (vel_xy * fh).sum(dim=-1)
    v_lat = (vel_xy * yh).sum(dim=-1)
    err_sq = (v_fwd - cmd[:, 0]).square() + (v_lat - cmd[:, 1]).square()

    g = robot.data.projected_gravity_b.torch
    g_star = target_gravity_b(cmd[:, 3], cmd[:, 4])
    gate = handstand_alignment_gate(g, g_star)
    return gate * torch.exp(-err_sq / (std * std))


def track_spin_vel_exp(env, fine_std: float = 0.5, flare_boost: float = 1.4) -> torch.Tensor:
    """Multi-scale vertical-axis spin velocity tracking up to +-10.5 rad/s.

    Broad adaptive sigma provides strong gradient from rest up to high spin speeds;
    fine sigma locks exact target angular velocity; boosted in Thomas-flare spin mode.
    """
    cmd = _cmd(env)
    robot = env.scene["robot"]
    w_spin = vertical_spin_rate(robot.data.root_ang_vel_b.torch, robot.data.projected_gravity_b.torch)
    w_cmd = cmd[:, 2]
    err_sq = (w_spin - w_cmd).square()

    broad_sigma = (0.60 * w_cmd.abs()).clamp_min(1.0)
    kernel = 0.60 * torch.exp(-err_sq / (broad_sigma * broad_sigma)) + 0.40 * torch.exp(-err_sq / (fine_std * fine_std))

    g = robot.data.projected_gravity_b.torch
    g_star = target_gravity_b(cmd[:, 3], cmd[:, 4])
    gate = handstand_alignment_gate(g, g_star)
    boost = torch.where((cmd[:, 3] > 0.5) & (cmd[:, 4] > 0.5), torch.full_like(kernel, flare_boost), torch.ones_like(kernel))
    return boost * gate * kernel


def thomas_flare_rear_legs(env, sigma: float = 1.2) -> torch.Tensor:
    """Reward counter-phased 3D circular rear-leg flare sweep when flare_cmd == 1 in handstand."""
    cmd = _cmd(env)
    robot = env.scene["robot"]
    is_flare = (cmd[:, 3] > 0.5) & (cmd[:, 4] > 0.5)
    q_rear = robot.data.joint_pos.torch[:, _rear_joint_ids(env)]
    q_target = thomas_flare_rear_targets(cmd[:, 5], cmd[:, 6])
    err_sq = (q_rear - q_target).square().sum(dim=-1)

    g = robot.data.projected_gravity_b.torch
    g_star = target_gravity_b(cmd[:, 3], cmd[:, 4])
    gate = handstand_alignment_gate(g, g_star)
    return torch.where(is_flare, gate * torch.exp(-err_sq / sigma), torch.zeros_like(err_sq))


def handstand_rear_neat_posture(env, sigma: float = 1.5) -> torch.Tensor:
    """Keep rear legs poised and symmetric overhead during normal (non-flare) handstand locomotion."""
    cmd = _cmd(env)
    robot = env.scene["robot"]
    is_hs_plain = (cmd[:, 3] > 0.5) & (cmd[:, 4] <= 0.5)
    q_rear = robot.data.joint_pos.torch[:, _rear_joint_ids(env)]
    q_ref = q_rear.new_tensor(REAR_HANDSTAND_TARGET)
    err_sq = (q_rear - q_ref).square().sum(dim=-1)

    g = robot.data.projected_gravity_b.torch
    g_star = target_gravity_b(cmd[:, 3], cmd[:, 4])
    gate = handstand_alignment_gate(g, g_star)
    return torch.where(is_hs_plain, gate * torch.exp(-err_sq / sigma), torch.zeros_like(err_sq))


def flat_pose_deviation_l1(env, asset_cfg) -> torch.Tensor:
    """Regularize leg posture toward POSE only in 4-wheel mode (never fights handstand)."""
    cmd = _cmd(env)
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    dev = (data.joint_pos.torch[:, ids] - data.default_joint_pos.torch[:, ids]).abs().sum(dim=-1)
    return torch.where(cmd[:, 3] <= 0.5, dev, torch.zeros_like(dev))


def front_hip_splay_l1(env) -> torch.Tensor:
    """Keep supporting front hips aligned near 0 rad during handstand so wheels roll cleanly."""
    cmd = _cmd(env)
    q_fhip = env.scene["robot"].data.joint_pos.torch[:, _front_hip_ids(env)]
    return torch.where(cmd[:, 3] > 0.5, q_fhip.abs().sum(dim=-1), torch.zeros(env.num_envs, device=env.device))


def non_spin_ang_vel_l2(env) -> torch.Tensor:
    """Penalize world horizontal angular wobble (wx, wy) without penalizing vertical spin wz."""
    w_xy_sq = env.scene["robot"].data.root_ang_vel_w.torch[:, :2].square().sum(dim=-1)
    return w_xy_sq * _mode_transition_scale(env)


def world_lin_vel_z_l2(env) -> torch.Tensor:
    """Damp vertical bouncing in world Z without interfering with kick-up transitions."""
    vz_sq = env.scene["robot"].data.root_lin_vel_w.torch[:, 2].square()
    return vz_sq * _mode_transition_scale(env)


def rear_wheel_idle_vel_l2(env, asset_cfg) -> torch.Tensor:
    """Discourage wasteful free-spinning of airborne rear wheels in handstand mode."""
    cmd = _cmd(env)
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    vel_sq = data.joint_vel.torch[:, ids].square().sum(dim=-1)
    return torch.where(cmd[:, 3] > 0.5, vel_sq, torch.zeros_like(vel_sq))


def base_collapsed_or_flipped(env, min_base_z: float = 0.24, max_gz_flipped: float = 0.55) -> torch.Tensor:
    """Terminate if chassis collapses to the floor or flips over on its back (never kills vertical handstand)."""
    robot = env.scene["robot"]
    base_z = robot.data.root_pos_w.torch[:, 2]
    gz = robot.data.projected_gravity_b.torch[:, 2]
    return (base_z < min_base_z) | (gz > max_gz_flipped)
