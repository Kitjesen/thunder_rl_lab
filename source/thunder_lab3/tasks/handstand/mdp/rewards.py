"""Reward and termination terms for Thunder-Handstand-Spin-v0 (v2: 4 unified actions)."""
from __future__ import annotations

import torch

from ..config import (
    HS_HIGH_SPIN_START_RAD_S,
    LEG_ORDER_12,
    SPIN4_TUCK_START_RAD_S,
    handstand_alignment_gate,
    handstand_high_spin_alpha,
    horizontal_heading_frame,
    target_base_height,
    target_four_wheel_legs,
    target_gravity_b,
    target_handstand_rear_legs,
    vertical_spin_rate,
)
from thunder_lab3.tasks.thunder.mdp.privileged import WHEEL_BODIES

REAR_LEG_JOINTS = (
    "rr_hip_joint", "rr_thigh_joint", "rr_calf_joint",
    "rl_hip_joint", "rl_thigh_joint", "rl_calf_joint",
)
FRONT_HIP_JOINTS = ("fr_hip_joint", "fl_hip_joint")
REAR_HIP_JOINTS = ("rr_hip_joint", "rl_hip_joint")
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


def _leg12_joint_ids(env):
    if not hasattr(env, "_hs_leg12_joint_ids"):
        robot = env.scene["robot"]
        env._hs_leg12_joint_ids = [robot.joint_names.index(n) for n in LEG_ORDER_12]
    return env._hs_leg12_joint_ids


def _front_hip_ids(env):
    if not hasattr(env, "_hs_front_hip_ids"):
        robot = env.scene["robot"]
        env._hs_front_hip_ids = [robot.joint_names.index(n) for n in FRONT_HIP_JOINTS]
    return env._hs_front_hip_ids


def _rear_hip_ids(env):
    if not hasattr(env, "_hs_rear_hip_ids"):
        robot = env.scene["robot"]
        env._hs_rear_hip_ids = [robot.joint_names.index(n) for n in REAR_HIP_JOINTS]
    return env._hs_rear_hip_ids


def _mode_transition_scale(env, grace_s: float = 1.5, min_scale: float = 0.2) -> torch.Tensor:
    """Relax angular/vertical damping briefly right after a 4-wheel <-> handstand transition."""
    term = env.command_manager.get_term("handstand_spin")
    elapsed = getattr(term, "time_since_mode_switch", None)
    if elapsed is None:
        return torch.ones(env.num_envs, device=env.device)
    alpha = (elapsed / grace_s).clamp(0.0, 1.0)
    return min_scale + (1.0 - min_scale) * alpha


def orientation_shaping(env, sigma: float = 0.25) -> torch.Tensor:
    """Broad exponential alignment of projected_gravity_b to target pitch (0 deg, 84 deg B -> 89 deg D')."""
    cmd = _cmd(env)
    g = env.scene["robot"].data.projected_gravity_b.torch
    g_star = target_gravity_b(cmd[:, 3], cmd[:, 2])
    err_sq = (g - g_star).square().sum(dim=-1)
    return torch.exp(-err_sq / sigma)


def orientation_precision(env, sigma: float = 0.03) -> torch.Tensor:
    """Tight exponential lock on target handstand or flat 4-wheel attitude."""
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


def rear_wheels_height(env, min_h: float = 0.15, span_b: float = 0.80, span_d: float = 1.50) -> torch.Tensor:
    """Adaptive monotonic wheel-lift progress: saturates at 0.95 m for Pose B and 1.65 m for Pose D'."""
    cmd = _cmd(env)
    robot = env.scene["robot"]
    rear_z = robot.data.body_pos_w.torch[:, _rear_wheel_body_ids(env), 2]
    alpha_d = handstand_high_spin_alpha(cmd[:, 2]).unsqueeze(-1)
    span = span_b + alpha_d * (span_d - span_b)
    progress = ((rear_z - min_h) / span).clamp(0.0, 1.0).mean(dim=-1)
    return torch.where(cmd[:, 3] > 0.5, progress, torch.zeros_like(progress))


def mode_base_height_exp(env, hs_std: float = 0.12, flat_std: float = 0.07) -> torch.Tensor:
    """Track mode/speed-dependent base Z: 0.461 -> 0.312 m (4-wheel tuck spin), 0.841 (B) -> 0.884 m (D')."""
    cmd = _cmd(env)
    base_z = env.scene["robot"].data.root_pos_w.torch[:, 2]
    is_hs = cmd[:, 3] > 0.5
    target = target_base_height(cmd[:, 3], cmd[:, 2])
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
    g_star = target_gravity_b(cmd[:, 3], cmd[:, 2])
    gate = handstand_alignment_gate(g, g_star)
    return gate * torch.exp(-err_sq / (std * std))


def track_spin_vel_exp(env, fine_std: float = 0.5, high_spin_boost: float = 1.35) -> torch.Tensor:
    """Multi-scale vertical-axis spin velocity tracking up to +-8 rad/s (4-wheel) and +-10.5 rad/s (handstand)."""
    cmd = _cmd(env)
    robot = env.scene["robot"]
    w_spin = vertical_spin_rate(robot.data.root_ang_vel_b.torch, robot.data.projected_gravity_b.torch)
    w_cmd = cmd[:, 2]
    err_sq = (w_spin - w_cmd).square()

    broad_sigma = (0.60 * w_cmd.abs()).clamp_min(1.0)
    kernel = 0.60 * torch.exp(-err_sq / (broad_sigma * broad_sigma)) + 0.40 * torch.exp(-err_sq / (fine_std * fine_std))

    g = robot.data.projected_gravity_b.torch
    g_star = target_gravity_b(cmd[:, 3], cmd[:, 2])
    gate = handstand_alignment_gate(g, g_star)

    is_fast_spin = ((cmd[:, 3] > 0.5) & (w_cmd.abs() >= HS_HIGH_SPIN_START_RAD_S)) | (
        (cmd[:, 3] <= 0.5) & (w_cmd.abs() >= SPIN4_TUCK_START_RAD_S)
    )
    boost = torch.where(is_fast_spin, torch.full_like(kernel, high_spin_boost), torch.ones_like(kernel))
    return boost * gate * kernel


def handstand_rear_posture_exp(env, broad_sigma: float = 14.0, fine_sigma: float = 1.2) -> torch.Tensor:
    """Multi-scale rear-leg tracker in handstand: Pose B side-hang -> zero-splay Pose D' straight-up.

    Broad kernel (sigma=14) provides strong non-zero gradient across the ~25.4 rad^2 gap between
    Pose B and Pose D' so policies starting from Pose B smoothly lift legs overhead at high spin;
    fine kernel (sigma=1.2) locks the exact target angles once near Pose B or Pose D'.
    """
    cmd = _cmd(env)
    robot = env.scene["robot"]
    is_hs = cmd[:, 3] > 0.5
    q_rear = robot.data.joint_pos.torch[:, _rear_joint_ids(env)]
    q_target = target_handstand_rear_legs(cmd[:, 2])
    err_sq = (q_rear - q_target).square().sum(dim=-1)

    g = robot.data.projected_gravity_b.torch
    g_star = target_gravity_b(cmd[:, 3], cmd[:, 2])
    gate = handstand_alignment_gate(g, g_star)
    kernel = 0.55 * torch.exp(-err_sq / broad_sigma) + 0.45 * torch.exp(-err_sq / fine_sigma)
    return torch.where(is_hs, gate * kernel, torch.zeros_like(err_sq))


def four_wheel_posture_exp(env, sigma: float = 1.8) -> torch.Tensor:
    """Track smooth 12-leg target in 4-wheel mode: normal POSE -> inward-tucked low SPIN4_TUCK_POSE on fast spin."""
    cmd = _cmd(env)
    robot = env.scene["robot"]
    is_four = cmd[:, 3] <= 0.5
    q_legs = robot.data.joint_pos.torch[:, _leg12_joint_ids(env)]
    q_target = target_four_wheel_legs(cmd[:, 2])
    err_sq = (q_legs - q_target).square().sum(dim=-1)

    g = robot.data.projected_gravity_b.torch
    g_star = target_gravity_b(cmd[:, 3], cmd[:, 2])
    gate = handstand_alignment_gate(g, g_star)
    return torch.where(is_four, gate * torch.exp(-err_sq / sigma), torch.zeros_like(err_sq))


def front_hip_splay_l1(env) -> torch.Tensor:
    """Keep supporting front hips aligned near 0 rad during handstand so front wheels roll cleanly."""
    cmd = _cmd(env)
    q_fhip = env.scene["robot"].data.joint_pos.torch[:, _front_hip_ids(env)]
    return torch.where(cmd[:, 3] > 0.5, q_fhip.abs().sum(dim=-1), torch.zeros(env.num_envs, device=env.device))


def rear_hip_splay_l1(env) -> torch.Tensor:
    """Lock overhead rear hips to zero outward splay (0.00 rad) during high-speed Pose D' spin."""
    cmd = _cmd(env)
    alpha_d = handstand_high_spin_alpha(cmd[:, 2])
    q_rhip = env.scene["robot"].data.joint_pos.torch[:, _rear_hip_ids(env)]
    return torch.where(cmd[:, 3] > 0.5, alpha_d * q_rhip.abs().sum(dim=-1), torch.zeros(env.num_envs, device=env.device))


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


def base_collapsed_or_flipped(env, min_base_z: float = 0.21, max_gz_flipped: float = 0.55) -> torch.Tensor:
    """Terminate if chassis collapses to the floor (<0.21 m) or flips on its back (safe for 0.312 m tuck spin)."""
    robot = env.scene["robot"]
    base_z = robot.data.root_pos_w.torch[:, 2]
    gz = robot.data.projected_gravity_b.torch[:, 2]
    return (base_z < min_base_z) | (gz > max_gz_flipped)
