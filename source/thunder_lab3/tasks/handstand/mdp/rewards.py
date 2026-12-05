"""Reward and termination terms for Thunder-Handstand-Spin-v0 (v2: 4 unified actions)."""
from __future__ import annotations

import math
import torch

from thunder_lab3.assets.contract import POSE_CONTACT_HEIGHT
from ..config import (
    HANDSTAND_KICKUP_RAMP_S,
    HANDSTAND_WHEEL_RADIUS_M,
    HS_HIGH_SPIN_START_RAD_S,
    LEG_ORDER_12,
    SPIN4_TUCK_START_RAD_S,
    four_wheel_tuck_alpha,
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


_REWARD_CONST_CACHE: dict[tuple, torch.Tensor] = {}


def _step_cache(env) -> dict | None:
    """Per-step memoization dict for real envs (bypassed in stateless mock unit tests)."""
    step = getattr(env, "common_step_counter", None)
    if not isinstance(step, int):
        return None
    cache = getattr(env, "_hs_reward_step_cache", None)
    if cache is None or cache[0] != step:
        cache = (step, {})
        env._hs_reward_step_cache = cache
    return cache[1]


def _cmd(env):
    cache = _step_cache(env)
    if cache is not None and "cmd" in cache:
        return cache["cmd"]
    cmd = env.command_manager.get_command("handstand_spin")
    if cache is not None:
        cache["cmd"] = cmd
    return cmd


def _wheel_sensor_ids(env, sensor_name="contact_forces"):
    key = f"_hs_wheel_sensor_ids_{sensor_name}"
    if not hasattr(env, key):
        sensor = env.scene.sensors[sensor_name]
        dev = sensor.data.net_normal_forces_w_history.torch.device
        setattr(env, key, torch.tensor([sensor.body_names.index(n) for n in WHEEL_BODIES], dtype=torch.long, device=dev))
    return getattr(env, key)


def _all_wheel_body_ids(env):
    if not hasattr(env, "_hs_all_wheel_body_ids"):
        robot = env.scene["robot"]
        dev = robot.data.body_pos_w.torch.device
        env._hs_all_wheel_body_ids = torch.tensor([robot.body_names.index(n) for n in WHEEL_BODIES], dtype=torch.long, device=dev)
    return env._hs_all_wheel_body_ids


def _rear_wheel_body_ids(env):
    if not hasattr(env, "_hs_rear_wheel_body_ids"):
        robot = env.scene["robot"]
        dev = robot.data.body_pos_w.torch.device
        env._hs_rear_wheel_body_ids = torch.tensor([robot.body_names.index(n) for n in REAR_WHEEL_BODIES], dtype=torch.long, device=dev)
    return env._hs_rear_wheel_body_ids


def _ground_z_estimate(env) -> torch.Tensor:
    """Slope-invariant local floor Z estimated from the lowest supporting wheel center."""
    cache = _step_cache(env)
    if cache is not None and "ground_z" in cache:
        return cache["ground_z"]
    robot = env.scene["robot"]
    wheel_z = robot.data.body_pos_w.torch[:, _all_wheel_body_ids(env), 2]
    z_g = wheel_z.amin(dim=-1) - HANDSTAND_WHEEL_RADIUS_M
    if cache is not None:
        cache["ground_z"] = z_g
    return z_g


def _cached_target_gravity(env) -> torch.Tensor:
    cache = _step_cache(env)
    if cache is not None and "target_g" in cache:
        return cache["target_g"]
    cmd = _cmd(env)
    g_star = target_gravity_b(cmd[:, 3], cmd[:, 2])
    if cache is not None:
        cache["target_g"] = g_star
    return g_star


def _cached_alignment_gate(env) -> torch.Tensor:
    cache = _step_cache(env)
    if cache is not None and "align_gate" in cache:
        return cache["align_gate"]
    g = env.scene["robot"].data.projected_gravity_b.torch
    gate = handstand_alignment_gate(g, _cached_target_gravity(env))
    if cache is not None:
        cache["align_gate"] = gate
    return gate


def _cached_high_spin_alpha(env) -> torch.Tensor:
    cache = _step_cache(env)
    if cache is not None and "hs_alpha" in cache:
        return cache["hs_alpha"]
    alpha_d = handstand_high_spin_alpha(_cmd(env)[:, 2])
    if cache is not None:
        cache["hs_alpha"] = alpha_d
    return alpha_d


def _wheel_pair_distances(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cache = _step_cache(env)
    if cache is not None and "wheel_dists" in cache:
        return cache["wheel_dists"]
    pos = env.scene["robot"].data.body_pos_w.torch[:, _all_wheel_body_ids(env), :]
    # WHEEL_BODIES order: [fr, fl, rr, rl]
    dists = (
        torch.linalg.vector_norm(pos[:, 0] - pos[:, 2], dim=-1),
        torch.linalg.vector_norm(pos[:, 1] - pos[:, 3], dim=-1),
        torch.linalg.vector_norm(pos[:, 0] - pos[:, 1], dim=-1),
        torch.linalg.vector_norm(pos[:, 2] - pos[:, 3], dim=-1),
    )
    if cache is not None:
        cache["wheel_dists"] = dists
    return dists


def _rear_joint_ids(env):
    if not hasattr(env, "_hs_rear_joint_ids"):
        robot = env.scene["robot"]
        dev = robot.data.joint_pos.torch.device
        env._hs_rear_joint_ids = torch.tensor([robot.joint_names.index(n) for n in REAR_LEG_JOINTS], dtype=torch.long, device=dev)
    return env._hs_rear_joint_ids


def _leg12_joint_ids(env):
    if not hasattr(env, "_hs_leg12_joint_ids"):
        robot = env.scene["robot"]
        dev = robot.data.joint_pos.torch.device
        env._hs_leg12_joint_ids = torch.tensor([robot.joint_names.index(n) for n in LEG_ORDER_12], dtype=torch.long, device=dev)
    return env._hs_leg12_joint_ids


def _front_hip_ids(env):
    if not hasattr(env, "_hs_front_hip_ids"):
        robot = env.scene["robot"]
        dev = robot.data.joint_pos.torch.device
        env._hs_front_hip_ids = torch.tensor([robot.joint_names.index(n) for n in FRONT_HIP_JOINTS], dtype=torch.long, device=dev)
    return env._hs_front_hip_ids


def _rear_hip_ids(env):
    if not hasattr(env, "_hs_rear_hip_ids"):
        robot = env.scene["robot"]
        dev = robot.data.joint_pos.torch.device
        env._hs_rear_hip_ids = torch.tensor([robot.joint_names.index(n) for n in REAR_HIP_JOINTS], dtype=torch.long, device=dev)
    return env._hs_rear_hip_ids


def _mode_transition_scale(env, grace_s: float = 1.5, min_scale: float = 0.2) -> torch.Tensor:
    """Relax angular/vertical damping briefly right after a 4-wheel <-> handstand transition."""
    term = env.command_manager.get_term("handstand_spin")
    elapsed = getattr(term, "time_since_mode_switch", None)
    if elapsed is None:
        return torch.ones(env.num_envs, device=env.device)
    alpha = (elapsed / grace_s).clamp(0.0, 1.0)
    return min_scale + (1.0 - min_scale) * alpha


def _kickup_ramp_alpha(env, ramp_s: float = HANDSTAND_KICKUP_RAMP_S) -> torch.Tensor:
    """Smooth 0 -> 1 cosine S-curve during genuine 4W -> 2W kick-up; 1.0 elsewhere (incl. RSI handstand)."""
    cache = _step_cache(env)
    cache_key = ("kickup_ramp", ramp_s)
    if cache is not None and cache_key in cache:
        return cache[cache_key]
    cmd = _cmd(env)
    get_term = getattr(env.command_manager, "get_term", None)
    term = get_term("handstand_spin") if callable(get_term) else None
    elapsed = getattr(term, "time_since_mode_switch", None)
    if elapsed is None or ramp_s <= 0.0:
        res = torch.ones(len(cmd), device=cmd.device, dtype=cmd.dtype)
    else:
        u = (elapsed / ramp_s).clamp(0.0, 1.0)
        smooth = 0.5 - 0.5 * torch.cos(math.pi * u)
        res = torch.where(cmd[:, 3] > 0.5, smooth, torch.ones_like(smooth))
    if cache is not None:
        cache[cache_key] = res
    return res


def orientation_shaping(env, sigma: float = 0.25, kickup_ramp_s: float = HANDSTAND_KICKUP_RAMP_S) -> torch.Tensor:
    """Broad exponential alignment of projected_gravity_b to smooth S-curve kick-up -> 84 deg B / 89 deg D'."""
    cmd = _cmd(env)
    g = env.scene["robot"].data.projected_gravity_b.torch
    hs_eff = cmd[:, 3].clamp(0.0, 1.0) * _kickup_ramp_alpha(env, ramp_s=kickup_ramp_s)
    g_star = target_gravity_b(hs_eff, cmd[:, 2])
    err_sq = (g - g_star).square().sum(dim=-1)
    return torch.exp(-err_sq / sigma)


def orientation_precision(env, sigma: float = 0.03, kickup_ramp_s: float = HANDSTAND_KICKUP_RAMP_S) -> torch.Tensor:
    """Tight exponential lock on smooth kick-up reference or steady handstand / flat 4-wheel attitude."""
    return orientation_shaping(env, sigma=sigma, kickup_ramp_s=kickup_ramp_s)


def mode_wheel_contacts(
    env,
    sensor_cfg,
    force_threshold: float = 15.0,
    kickup_ramp_s: float = HANDSTAND_KICKUP_RAMP_S,
) -> torch.Tensor:
    """Reward front-2-down + rear-2-up in handstand mode (ramped on kick-up), and all-4-down in 4-wheel mode."""
    cmd = _cmd(env)
    sensor = env.scene.sensors[sensor_cfg.name]
    w_ids = _wheel_sensor_ids(env, sensor_cfg.name)
    forces = sensor.data.net_normal_forces_w_history.torch[:, :, w_ids].norm(dim=-1).amax(dim=1)
    in_contact = (forces > force_threshold).float()
    front_down = 0.5 * (in_contact[:, 0] + in_contact[:, 1])
    rear_up = 0.5 * ((1.0 - in_contact[:, 2]) + (1.0 - in_contact[:, 3]))
    hs_reward = front_down * rear_up * _kickup_ramp_alpha(env, ramp_s=kickup_ramp_s)
    four_wheel_reward = 0.25 * in_contact.sum(dim=-1)
    return torch.where(cmd[:, 3] > 0.5, hs_reward, four_wheel_reward)


def rear_wheels_height(
    env,
    min_h: float = 0.15,
    span_b: float = 0.80,
    span_d: float = 1.55,
    kickup_ramp_s: float = HANDSTAND_KICKUP_RAMP_S,
) -> torch.Tensor:
    """Adaptive monotonic wheel-lift progress above local ground: saturates at 0.95 m (B) and 1.70 m (D')."""
    cmd = _cmd(env)
    robot = env.scene["robot"]
    z_ground = _ground_z_estimate(env).unsqueeze(-1)
    rear_z = robot.data.body_pos_w.torch[:, _rear_wheel_body_ids(env), 2] - z_ground
    alpha_d = _cached_high_spin_alpha(env).unsqueeze(-1)
    span = span_b + alpha_d * (span_d - span_b)
    progress = ((rear_z - min_h) / span).clamp(0.0, 1.0).mean(dim=-1) * _kickup_ramp_alpha(env, ramp_s=kickup_ramp_s)
    return torch.where(cmd[:, 3] > 0.5, progress, torch.zeros_like(progress))


def mode_base_height_exp(
    env,
    hs_std: float = 0.12,
    flat_std: float = 0.07,
    kickup_ramp_s: float = HANDSTAND_KICKUP_RAMP_S,
) -> torch.Tensor:
    """Track slope-invariant base height above local ground with smooth S-curve rise on 4W -> 2W kick-up."""
    cmd = _cmd(env)
    base_z = env.scene["robot"].data.root_pos_w.torch[:, 2] - _ground_z_estimate(env)
    is_hs = cmd[:, 3] > 0.5
    target_final = target_base_height(cmd[:, 3], cmd[:, 2])
    alpha = _kickup_ramp_alpha(env, ramp_s=kickup_ramp_s)
    target_hs = POSE_CONTACT_HEIGHT + alpha * (target_final - POSE_CONTACT_HEIGHT)
    target = torch.where(is_hs, target_hs, target_final)
    std = torch.where(is_hs, torch.full_like(base_z, hs_std), torch.full_like(base_z, flat_std))
    return torch.exp(-((base_z - target) / std).square())


def track_lin_vel_horiz_exp(
    env,
    std: float = 0.5,
    inplace_fine_std: float = 0.12,
    inplace_fine_weight: float = 0.35,
    inplace_lin_deadband: float = 0.05,
) -> torch.Tensor:
    """Singularity-free horizontal velocity tracking along (f_h, y_h) across flat & handstand.

    During zero-linear-velocity handstand commands (pure standstill or in-place high-speed spin),
    adds a 100% observable narrow exponential kernel (std=0.12 m/s) so creeping & spin orbiting
    lose positive reward without triggering value shock or Pose D' crouch reward-hacking.
    """
    cmd = _cmd(env)
    robot = env.scene["robot"]
    vel_xy = robot.data.root_lin_vel_w.torch[:, :2]
    fh, yh = horizontal_heading_frame(robot.data.root_quat_w.torch)
    v_fwd = (vel_xy * fh).sum(dim=-1)
    v_lat = (vel_xy * yh).sum(dim=-1)
    err_sq = (v_fwd - cmd[:, 0]).square() + (v_lat - cmd[:, 1]).square()

    broad = torch.exp(-err_sq / (std * std))
    if inplace_fine_weight > 0.0:
        is_inplace_hs = (
            (cmd[:, 3] > 0.5)
            & (cmd[:, 0].abs() < inplace_lin_deadband)
            & (cmd[:, 1].abs() < inplace_lin_deadband)
        )
        fine = torch.exp(-err_sq / (inplace_fine_std * inplace_fine_std))
        blended = (1.0 - inplace_fine_weight) * broad + inplace_fine_weight * fine
        kernel = torch.where(is_inplace_hs, blended, broad)
    else:
        kernel = broad

    gate = _cached_alignment_gate(env)
    return gate * kernel


def track_spin_vel_exp(
    env,
    fine_std: float = 0.5,
    high_spin_boost: float = 1.35,
    four_spin_boost: float = 1.65,
    broad_ratio: float = 0.45,
) -> torch.Tensor:
    """Multi-scale vertical-axis spin velocity tracking up to +-8 rad/s (4-wheel) and +-10.5 rad/s (handstand)."""
    cmd = _cmd(env)
    robot = env.scene["robot"]
    w_spin = vertical_spin_rate(robot.data.root_ang_vel_b.torch, robot.data.projected_gravity_b.torch)
    w_cmd = cmd[:, 2]
    err_sq = (w_spin - w_cmd).square()

    broad_sigma = (broad_ratio * w_cmd.abs()).clamp_min(1.0)
    kernel = 0.60 * torch.exp(-err_sq / (broad_sigma * broad_sigma)) + 0.40 * torch.exp(-err_sq / (fine_std * fine_std))

    gate = _cached_alignment_gate(env)

    is_hs_fast = (cmd[:, 3] > 0.5) & (w_cmd.abs() >= HS_HIGH_SPIN_START_RAD_S)
    is_four_fast = (cmd[:, 3] <= 0.5) & (w_cmd.abs() >= SPIN4_TUCK_START_RAD_S)
    boost = torch.ones_like(kernel)
    boost = torch.where(is_hs_fast, torch.full_like(kernel, high_spin_boost), boost)
    boost = torch.where(is_four_fast, torch.full_like(kernel, four_spin_boost), boost)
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

    gate = _cached_alignment_gate(env)
    kernel = 0.55 * torch.exp(-err_sq / broad_sigma) + 0.45 * torch.exp(-err_sq / fine_sigma)
    return torch.where(is_hs, gate * kernel, torch.zeros_like(err_sq))


def four_wheel_posture_exp(
    env,
    broad_sigma: float = 1.5,
    fine_sigma: float = 0.35,
) -> torch.Tensor:
    """Multi-scale 12-leg tracker in 4-wheel mode: POSE -> symmetric upright-hip T2 on fast spin.

    Broad kernel guides fast POSE <-> T2 transitions; fine kernel (sigma=0.35) eliminates 10-20 deg
    asymmetric thigh/calf drift once crouched into T2 spin.
    """
    cmd = _cmd(env)
    robot = env.scene["robot"]
    is_four = cmd[:, 3] <= 0.5
    q_legs = robot.data.joint_pos.torch[:, _leg12_joint_ids(env)]
    q_target = target_four_wheel_legs(cmd[:, 2])
    err_sq = (q_legs - q_target).square().sum(dim=-1)

    gate = _cached_alignment_gate(env)
    kernel = 0.45 * torch.exp(-err_sq / broad_sigma) + 0.55 * torch.exp(-err_sq / fine_sigma)
    return torch.where(is_four, gate * kernel, torch.zeros_like(err_sq))


def four_wheel_hip_deviation_l2(
    env,
    spin_boost: float = 0.5,
    deadband_rad: float = 0.08,
) -> torch.Tensor:
    """Keep all 4 hips upright near their 4-wheel target (POSE +-0.12 -> T2 +-0.06) while allowing +-4.6 deg compliance.

    The +-0.08 rad deadband lets hips absorb ~40-50 Nm of lateral tire scrub during full +-8 rad/s 4-wheel
    spin without triggering a slow-spin local minimum, while still penalizing knock-knee collapse sharply.
    """
    cmd = _cmd(env)
    robot = env.scene["robot"]
    is_four = cmd[:, 3] <= 0.5
    q_legs = robot.data.joint_pos.torch[:, _leg12_joint_ids(env)]
    q_target = target_four_wheel_legs(cmd[:, 2])
    hip_excess = ((q_legs[:, 0::3] - q_target[:, 0::3]).abs() - deadband_rad).clamp_min(0.0)
    hip_err_sq = hip_excess.square().sum(dim=-1)

    flat_gate = _cached_alignment_gate(env)
    boost = 1.0 + spin_boost * four_wheel_tuck_alpha(cmd[:, 2])
    return torch.where(is_four, flat_gate * boost * hip_err_sq, torch.zeros_like(hip_err_sq))


def four_wheel_leg_symmetry_l2(
    env,
    front_rear_weight: float = 0.8,
    hip_weight: float = 3.0,
) -> torch.Tensor:
    """Enforce crisp left-right mirror symmetry in 4-wheel mode and 4-way mirror symmetry during in-place spin.

    Weights hip asymmetry 3x higher than thigh/calf to eliminate chiral FL/FR hip pop-outs during +/- spin
    while staying gated by flat_gate so handstand landing descent stays unconstrained.
    """
    cmd = _cmd(env)
    robot = env.scene["robot"]
    is_four = cmd[:, 3] <= 0.5
    q = robot.data.joint_pos.torch[:, _leg12_joint_ids(env)]
    q_fr, q_fl, q_rr, q_rl = q[:, 0:3], q[:, 3:6], q[:, 6:9], q[:, 9:12]
    jw_key = ("joint_w", hip_weight, q.device, q.dtype)
    joint_w = _REWARD_CONST_CACHE.get(jw_key)
    if joint_w is None:
        with torch.inference_mode(False):
            joint_w = torch.tensor([hip_weight, 1.0, 1.0], device=q.device, dtype=q.dtype)
        _REWARD_CONST_CACHE[jw_key] = joint_w
    # Thunder V5 exact sagittal & front-rear mirror sign identities: q_FL = -q_FR, q_RL = -q_RR, q_RR = -q_FR
    lr_err = ((q_fr + q_fl).square() * joint_w).sum(dim=-1) + ((q_rr + q_rl).square() * joint_w).sum(dim=-1)

    flat_gate = _cached_alignment_gate(env)
    in_place_spin = is_four & (cmd[:, 0].abs() < 0.35) & (cmd[:, 2].abs() >= SPIN4_TUCK_START_RAD_S)
    fr_err = ((q_fr + q_rr).square() * joint_w).sum(dim=-1) + ((q_fl + q_rl).square() * joint_w).sum(dim=-1)
    total = flat_gate * (lr_err + torch.where(in_place_spin, front_rear_weight * fr_err, torch.zeros_like(fr_err)))
    return torch.where(is_four, total, torch.zeros_like(total))


def _smooth_abs(x: torch.Tensor, eps: float = 0.03) -> torch.Tensor:
    """C^inf pseudo-Huber |x| = sqrt(x^2 + eps^2) - eps: exact 0 at x=0 with smooth gradient across zero."""
    if eps <= 0.0:
        return x.abs()
    return torch.sqrt(x.square() + eps * eps) - eps


def front_hip_splay_l1(env, smooth_eps: float = 0.03) -> torch.Tensor:
    """Keep supporting front hips smoothly aligned near 0 rad during handstand so front wheels roll cleanly."""
    cmd = _cmd(env)
    q_fhip = env.scene["robot"].data.joint_pos.torch[:, _front_hip_ids(env)]
    return torch.where(cmd[:, 3] > 0.5, _smooth_abs(q_fhip, smooth_eps).sum(dim=-1), torch.zeros_like(cmd[:, 0]))


def rear_hip_splay_l1(env, smooth_eps: float = 0.03) -> torch.Tensor:
    """Smoothly lock overhead rear hips to zero outward splay (0.00 rad) during high-speed Pose D' spin."""
    cmd = _cmd(env)
    alpha_d = _cached_high_spin_alpha(env)
    q_rhip = env.scene["robot"].data.joint_pos.torch[:, _rear_hip_ids(env)]
    return torch.where(cmd[:, 3] > 0.5, alpha_d * _smooth_abs(q_rhip, smooth_eps).sum(dim=-1), torch.zeros_like(cmd[:, 0]))


def non_spin_ang_vel_l2(env) -> torch.Tensor:
    """Penalize world horizontal angular wobble (wx, wy) without penalizing vertical spin wz."""
    w_xy_sq = env.scene["robot"].data.root_ang_vel_w.torch[:, :2].square().sum(dim=-1)
    return w_xy_sq * _mode_transition_scale(env)


def world_lin_vel_z_l2(env) -> torch.Tensor:
    """Damp vertical bouncing in world Z without interfering with kick-up transitions."""
    vz_sq = env.scene["robot"].data.root_lin_vel_w.torch[:, 2].square()
    return vz_sq * _mode_transition_scale(env)


def rear_wheel_idle_vel_l2(env, asset_cfg, min_air_clearance: float = 0.15) -> torch.Tensor:
    """Brake airborne rear wheels cleanly to ~0 rad/s in handstand mode without restricting ground kick-up push."""
    cmd = _cmd(env)
    robot = env.scene[asset_cfg.name]
    data = robot.data
    ids = asset_cfg.joint_ids
    z_ground = _ground_z_estimate(env).unsqueeze(-1)
    rear_clear = data.body_pos_w.torch[:, _rear_wheel_body_ids(env), 2] - z_ground - HANDSTAND_WHEEL_RADIUS_M
    airborne = (rear_clear > min_air_clearance).float()
    vel_sq = (data.joint_vel.torch[:, ids].square() * airborne).sum(dim=-1)
    return torch.where(cmd[:, 3] > 0.5, vel_sq, torch.zeros_like(vel_sq))


def _handstand_standstill_gate(
    env,
    lin_deadband: float = 0.05,
    spin_deadband: float = 0.15,
    grace_s: float = 1.2,
) -> torch.Tensor:
    """Gate in [0, 1] active only during settled, aligned handstand standstill (cmd=[0,0,0,1])."""
    cache = _step_cache(env)
    cache_key = ("still_gate", lin_deadband, spin_deadband, grace_s)
    if cache is not None and cache_key in cache:
        return cache[cache_key]
    cmd = _cmd(env)
    is_still_hs = (
        (cmd[:, 3] > 0.5)
        & (cmd[:, 0].abs() < lin_deadband)
        & (cmd[:, 1].abs() < lin_deadband)
        & (cmd[:, 2].abs() < spin_deadband)
    )
    term = env.command_manager.get_term("handstand_spin")
    elapsed = getattr(term, "time_since_mode_switch", None)
    if elapsed is not None:
        is_still_hs = is_still_hs & (elapsed >= grace_s)
    gate = _cached_alignment_gate(env)
    res = torch.where(is_still_hs, gate, torch.zeros_like(gate))
    if cache is not None:
        cache[cache_key] = res
    return res


def handstand_standstill_zero_wheel_torque_l2(
    env,
    asset_cfg,
    lin_deadband: float = 0.05,
    spin_deadband: float = 0.15,
    grace_s: float = 1.2,
    torque_scale_nm: float = 2.0,
    cmd_vel_scale_rad_s: float = 2.0,
    cmd_weight: float = 1.0,
    max_penalty: float = 16.0,
) -> torch.Tensor:
    """Drive true whole-body CoM_fwd -> 0.00 cm during settled handstand standstill.

    On a two-wheeled inverted pendulum, steady front-wheel torque equals 0.5 * M * g * CoM_fwd.
    Penalizing both front-wheel applied torque AND commanded wheel velocity at standstill forces
    the robot to balance purely over the front axle (tau_w == 0, w_cmd == 0, w_real == 0), making
    zero-drift standstill invariant to wheel KD (1.0..2.0) and Coulomb drag (0.0..1.0 Nm).
    """
    gate = _handstand_standstill_gate(env, lin_deadband=lin_deadband, spin_deadband=spin_deadband, grace_s=grace_s)
    robot = env.scene[asset_cfg.name]
    tau_front = robot.data.applied_torque.torch[:, asset_cfg.joint_ids]
    cost = (tau_front / max(torque_scale_nm, 1.0e-3)).square().mean(dim=-1)
    if cmd_weight > 0.0:
        act_mgr = getattr(env, "action_manager", None)
        get_term = getattr(act_mgr, "get_term", None) if act_mgr is not None else None
        vel_term = get_term("joint_vel") if callable(get_term) else None
        w_cmd = getattr(vel_term, "processed_actions", None) if vel_term is not None else None
        if w_cmd is None and vel_term is not None:
            w_cmd = getattr(vel_term, "_processed_actions", None)
        if w_cmd is not None:
            cmd_cost = (w_cmd[:, :2] / max(cmd_vel_scale_rad_s, 1.0e-3)).square().mean(dim=-1)
            cost = cost + cmd_weight * cmd_cost
    return gate * cost.clamp_max(max_penalty)


def handstand_standstill_brake_l2(
    env,
    asset_cfg,
    lin_deadband: float = 0.05,
    spin_deadband: float = 0.15,
    grace_s: float = 1.2,
    wheel_weight: float = 0.025,
    vel_weight: float = 1.0,
) -> torch.Tensor:
    """Kill 1.3 Hz inverted-pendulum front-wheel rocking when commanding stationary handstand (cmd=[0,0,0,1])."""
    gate = _handstand_standstill_gate(env, lin_deadband=lin_deadband, spin_deadband=spin_deadband, grace_s=grace_s)
    robot = env.scene[asset_cfg.name]
    dq_front = robot.data.joint_vel.torch[:, asset_cfg.joint_ids]
    wheel_sq = dq_front.square().sum(dim=-1)
    vel_sq = robot.data.root_lin_vel_w.torch[:, :2].square().sum(dim=-1)
    cost = (wheel_weight * wheel_sq + vel_weight * vel_sq).clamp_max(25.0)
    return gate * cost


def handstand_standstill_precision_exp(
    env,
    asset_cfg,
    lin_deadband: float = 0.05,
    spin_deadband: float = 0.15,
    grace_s: float = 1.2,
    vel_std: float = 0.10,
    wheel_std: float = 1.2,
    broad_vel_std: float = 0.25,
    broad_wheel_std: float = 2.5,
    broad_weight: float = 0.40,
) -> torch.Tensor:
    """Multi-scale positive attractor at v=0, front_wheel_vel=0 during settled handstand standstill.

    Combines a broad braking funnel (0.25 m/s, 2.5 rad/s) so post-kickup residual drift never falls
    into a zero-gradient dead zone, with a razor-sharp fine lock (0.04 m/s, 0.35 rad/s) at zero.
    """
    gate = _handstand_standstill_gate(env, lin_deadband=lin_deadband, spin_deadband=spin_deadband, grace_s=grace_s)
    robot = env.scene[asset_cfg.name]
    dq_front = robot.data.joint_vel.torch[:, asset_cfg.joint_ids]
    wheel_mean_sq = dq_front.square().mean(dim=-1)
    vel_sq = robot.data.root_lin_vel_w.torch[:, :2].square().sum(dim=-1)
    fine = 0.5 * torch.exp(-vel_sq / (vel_std * vel_std)) + 0.5 * torch.exp(-wheel_mean_sq / (wheel_std * wheel_std))
    broad = 0.5 * torch.exp(-vel_sq / (broad_vel_std * broad_vel_std)) + 0.5 * torch.exp(
        -wheel_mean_sq / (broad_wheel_std * broad_wheel_std)
    )
    kernel = (1.0 - broad_weight) * fine + broad_weight * broad
    return gate * kernel


def handstand_inplace_anchor_l2(
    env,
    lin_deadband: float = 0.05,
    spin_deadband: float = 0.15,
    grace_s: float = 1.2,
    ema_tau_s: float = 3.0,
    deadband_m: float = 0.02,
    scale_m: float = 0.10,
    max_penalty: float = 16.0,
    standstill_boost: float = 1.0,
) -> torch.Tensor:
    """Pin XY position during settled zero-lin-vel handstand standstill and in-place high-speed spin.

    Uses a sliding EMA anchor so:
    - Slow creep v during pure standstill builds ||p_xy - p_ema|| -> v * tau (boosted by standstill_boost).
    - Orbiting a circle of radius R during high-speed spin keeps a gentle unboosted pull without hurting Pose D'.
    - External pushes or mode switches re-center smoothly without permanent unobservable ghost penalties.
    """
    cmd = _cmd(env)
    robot = env.scene["robot"]
    p_xy = robot.data.root_pos_w.torch[:, :2]
    is_inplace_hs = (
        (cmd[:, 3] > 0.5)
        & (cmd[:, 0].abs() < lin_deadband)
        & (cmd[:, 1].abs() < lin_deadband)
    )
    term = env.command_manager.get_term("handstand_spin")
    elapsed = getattr(term, "time_since_mode_switch", None)
    if elapsed is not None:
        is_inplace_hs = is_inplace_hs & (elapsed >= grace_s)
    gate = _cached_alignment_gate(env)
    active = is_inplace_hs & (gate > 0.5)

    anchor = getattr(env, "_hs_xy_anchor", None)
    ep_len = getattr(env, "episode_length_buf", None)
    just_reset = (
        (ep_len <= 1) if ep_len is not None else torch.zeros(env.num_envs, dtype=torch.bool, device=p_xy.device)
    )
    if anchor is None or anchor.shape != p_xy.shape or anchor.device != p_xy.device:
        anchor = p_xy.clone()
        env._hs_xy_anchor = anchor
    else:
        snap = (~active) | just_reset
        dt = float(getattr(env, "step_dt", 0.02))
        alpha = min(max(dt / max(ema_tau_s, 1.0e-3), 0.0), 1.0)
        updated = anchor + alpha * (p_xy - anchor)
        anchor = torch.where(snap.unsqueeze(-1), p_xy, updated)
        env._hs_xy_anchor = anchor

    dist = torch.linalg.vector_norm(p_xy - anchor, dim=-1)
    excess = ((dist - deadband_m).clamp_min(0.0) / max(scale_m, 1.0e-3)).square().clamp_max(max_penalty)
    if standstill_boost != 1.0:
        is_still = cmd[:, 2].abs() < spin_deadband
        boost = torch.where(is_still, torch.full_like(excess, standstill_boost), torch.ones_like(excess))
        excess = excess * boost
    return torch.where(is_inplace_hs, gate * excess, torch.zeros_like(excess))


def _handstand_kickup_window_mask(env, window_s: float = 1.5) -> torch.Tensor:
    """Mask active ONLY during genuine 4-wheel -> handstand kick-up transitions (0 for RSI handstand spawns)."""
    cmd = _cmd(env)
    term = env.command_manager.get_term("handstand_spin")
    elapsed = getattr(term, "time_since_mode_switch", None)
    if elapsed is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=cmd.dtype)
    return ((cmd[:, 3] > 0.5) & (elapsed < window_s)).to(dtype=cmd.dtype)


def kickup_pitch_rate_excess_l2(
    env,
    max_pitch_rate: float = 3.2,
    window_s: float = 1.5,
    max_penalty: float = 25.0,
) -> torch.Tensor:
    """Soften 4-wheel -> 2-wheel kick-up by penalizing excessive body pitch snap (free up to 3.2 rad/s ~ 0.9s rise)."""
    mask = _handstand_kickup_window_mask(env, window_s=window_s)
    pitch_rate = env.scene["robot"].data.root_ang_vel_b.torch[:, 1].abs()
    excess = (pitch_rate - max_pitch_rate).clamp_min(0.0)
    return mask * excess.square().clamp_max(max_penalty)


def kickup_leg_torque_excess_l2(
    env,
    asset_cfg,
    threshold: float = 70.0,
    window_s: float = 1.5,
    max_penalty: float = 2500.0,
) -> torch.Tensor:
    """Local 70 Nm leg torque cap active ONLY during 4W -> 2W kick-up to cut 100-115 Nm mid-spin spikes to ~80-85 Nm."""
    mask = _handstand_kickup_window_mask(env, window_s=window_s)
    tau = env.scene[asset_cfg.name].data.applied_torque.torch[:, asset_cfg.joint_ids]
    excess = (tau.abs() - threshold).clamp_min(0.0)
    return mask * excess.square().sum(dim=-1).clamp_max(max_penalty)


def kickup_front_leg_symmetry_l2(
    env,
    window_s: float = 1.5,
    pos_weight: float = 1.5,
    tau_scale_nm: float = 40.0,
    tau_weight: float = 1.0,
    max_penalty: float = 20.0,
) -> torch.Tensor:
    """Enforce 50/50 front-leg phase alignment and torque load-sharing during 4W -> 2W kick-up (esp. mid-spin)."""
    mask = _handstand_kickup_window_mask(env, window_s=window_s)
    robot = env.scene["robot"]
    leg_ids = _leg12_joint_ids(env)
    q = robot.data.joint_pos.torch[:, leg_ids]
    tau = robot.data.applied_torque.torch[:, leg_ids]
    # Thunder V5 exact sagittal mirror: FL_thigh = -FR_thigh, FL_calf = -FR_calf (identical sign mirror for torque)
    pos_asym = (q[:, 1:3] + q[:, 4:6]).square().sum(dim=-1)
    tau_asym = ((tau[:, 1:3] + tau[:, 4:6]) / tau_scale_nm).square().sum(dim=-1)
    cost = (pos_weight * pos_asym + tau_weight * tau_asym).clamp_max(max_penalty)
    return mask * cost


def _handstand_landing_window_mask(env, window_s: float = 1.5) -> torch.Tensor:
    """Mask active ONLY during genuine handstand -> 4-wheel landing transitions (0 for flat spawns)."""
    cmd = _cmd(env)
    term = env.command_manager.get_term("handstand_spin")
    elapsed = getattr(term, "time_since_mode_switch", None)
    if elapsed is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=cmd.dtype)
    return ((cmd[:, 3] <= 0.5) & (elapsed < window_s)).to(dtype=cmd.dtype)


def landing_leg_torque_excess_l2(
    env,
    asset_cfg,
    threshold: float = 78.0,
    window_s: float = 1.5,
    max_penalty: float = 2500.0,
) -> torch.Tensor:
    """Local 78 Nm leg torque cap active ONLY during 2W -> 4W landing to suppress mid-spin landing crushes."""
    mask = _handstand_landing_window_mask(env, window_s=window_s)
    tau = env.scene[asset_cfg.name].data.applied_torque.torch[:, asset_cfg.joint_ids]
    excess = (tau.abs() - threshold).clamp_min(0.0)
    return mask * excess.square().sum(dim=-1).clamp_max(max_penalty)


def landing_front_leg_symmetry_l2(
    env,
    window_s: float = 1.5,
    pos_weight: float = 1.5,
    tau_scale_nm: float = 40.0,
    tau_weight: float = 1.0,
    max_penalty: float = 20.0,
) -> torch.Tensor:
    """Enforce 50/50 front-leg load sharing during 2W -> 4W landing (eliminates 120 Nm solo-leg catches)."""
    mask = _handstand_landing_window_mask(env, window_s=window_s)
    robot = env.scene["robot"]
    leg_ids = _leg12_joint_ids(env)
    q = robot.data.joint_pos.torch[:, leg_ids]
    tau = robot.data.applied_torque.torch[:, leg_ids]
    pos_asym = (q[:, 1:3] + q[:, 4:6]).square().sum(dim=-1)
    tau_asym = ((tau[:, 1:3] + tau[:, 4:6]) / tau_scale_nm).square().sum(dim=-1)
    cost = (pos_weight * pos_asym + tau_weight * tau_asym).clamp_max(max_penalty)
    return mask * cost


def leg_target_rate_excess_l2(
    env,
    max_rate_rad_s: float = 11.0,
    scale_rad_s: float = 10.0,
    max_penalty: float = 60.0,
) -> torch.Tensor:
    """Deadbanded quadratic penalty on single-step leg target slews exceeding max_rate_rad_s.

    Zero cost for agile tracking <= 11 rad/s (matching hardware comfort envelope); eliminates
    50-75 rad/s single-frame mode-switch teleports so even raw policies have zero 120 Nm snap spikes.
    """
    term = env.action_manager.get_term("joint_pos")
    dt = float(getattr(env, "step_dt", 0.02))
    rate = term.target_step_delta / max(dt, 1.0e-6)
    excess = ((rate - max_rate_rad_s).clamp_min(0.0) / max(scale_rad_s, 1.0e-3)).square().sum(dim=-1)
    return excess.clamp_max(max_penalty)


def kickup_actuation_excess_l2(
    env,
    leg_asset_cfg,
    wheel_asset_cfg,
    max_leg_vel: float = 10.0,
    max_wheel_vel: float = 18.0,
    window_s: float = 1.5,
    leg_weight: float = 0.05,
    wheel_weight: float = 0.01,
    max_penalty: float = 20.0,
) -> torch.Tensor:
    """Prevent violent kick-up wheel burnout (>18 rad/s) & leg velocity snap (>10 rad/s, matching deployed rate limit)."""
    mask = _handstand_kickup_window_mask(env, window_s=window_s)
    robot = env.scene[leg_asset_cfg.name]
    dq = robot.data.joint_vel.torch
    leg_excess = (dq[:, leg_asset_cfg.joint_ids].abs() - max_leg_vel).clamp_min(0.0).square().sum(dim=-1)
    wheel_excess = (dq[:, wheel_asset_cfg.joint_ids].abs() - max_wheel_vel).clamp_min(0.0).square().sum(dim=-1)
    cost = (leg_weight * leg_excess + wheel_weight * wheel_excess).clamp_max(max_penalty)
    return mask * cost


def wheel_self_clearance_l2(
    env,
    min_same_side_dist: float = 0.27,
    min_lr_dist: float = 0.24,
    scale: float = 0.06,
    hard_same_side_dist: float = 0.24,
    hard_scale: float = 0.04,
    hard_boost: float = 10.0,
) -> torch.Tensor:
    """Two-zone geometric anti-collision barrier tuned for T2 (+9 cm static gap, tire diameter = 20 cm).

    Zone 1 (soft buffer): d < 0.27 m (+7 cm gap) gently prevents wheels from creeping closer than T2.
    Zone 2 (hard red-line): d < 0.24 m (+4 cm gap) escalates 10x steeper so dynamic spin or kick-up never grazes tires.
    """
    d_fr_rr, d_fl_rl, d_fr_fl, d_rr_rl = _wheel_pair_distances(env)
    v_fr_rr = ((min_same_side_dist - d_fr_rr).clamp_min(0.0) / scale).square()
    v_fl_rl = ((min_same_side_dist - d_fl_rl).clamp_min(0.0) / scale).square()
    h_fr_rr = hard_boost * ((hard_same_side_dist - d_fr_rr).clamp_min(0.0) / hard_scale).square()
    h_fl_rl = hard_boost * ((hard_same_side_dist - d_fl_rl).clamp_min(0.0) / hard_scale).square()
    v_fr_fl = ((min_lr_dist - d_fr_fl).clamp_min(0.0) / scale).square()
    v_rr_rl = ((min_lr_dist - d_rr_rl).clamp_min(0.0) / scale).square()
    return v_fr_rr + v_fl_rl + h_fr_rr + h_fl_rl + v_fr_fl + v_rr_rl


def wheel_self_contact(
    env,
    min_same_side_dist: float = 0.205,
    min_lr_dist: float = 0.12,
) -> torch.Tensor:
    """Hard red-line termination if same-side tires physically touch (<0.5 cm gap) or L-R wheels scissor."""
    d_fr_rr, d_fl_rl, d_fr_fl, d_rr_rl = _wheel_pair_distances(env)
    return (d_fr_rr < min_same_side_dist) | (d_fl_rl < min_same_side_dist) | (d_fr_fl < min_lr_dist) | (d_rr_rl < min_lr_dist)


def wheel_descent_vel_l2(
    env,
    touchdown_speed_cap: float = 0.75,
    high_speed_cap: float = 1.20,
    cap_ramp_height: float = 0.60,
    handstand_active_height: float = 0.35,
) -> torch.Tensor:
    """Dense pre-impact vertical descent speed limit for silent, cat-soft handstand landings.

    In 4-wheel / landing mode (cmd[3] <= 0.5), caps downward wheel velocity continuously across the
    full descent from 1.70 m -> 0.0 m (1.20 m/s aloft -> 0.75 m/s at touchdown) so the policy brakes
    the pitch-down fall with front-wheel roll and knee compliance instead of slamming at 3.2g.
    In handstand mode (cmd[3] > 0.5), activates only near the floor (<0.35 m) so Pose D' -> Pose B
    rear-leg folding stays fast and unconstrained.
    """
    cmd = _cmd(env)
    robot = env.scene["robot"]
    w_ids = _all_wheel_body_ids(env)
    z_ground = _ground_z_estimate(env).unsqueeze(-1)
    h_clear = (robot.data.body_pos_w.torch[:, w_ids, 2] - z_ground - HANDSTAND_WHEEL_RADIUS_M).clamp_min(0.0)
    vz = robot.data.body_lin_vel_w.torch[:, w_ids, 2]

    ramp = (h_clear / max(cap_ramp_height, 1.0e-3)).clamp(0.0, 1.0)
    v_cap = touchdown_speed_cap + (high_speed_cap - touchdown_speed_cap) * ramp
    excess = (-vz - v_cap).clamp_min(0.0)

    is_landing_or_four = (cmd[:, 3] <= 0.5).unsqueeze(-1)
    active = is_landing_or_four | (h_clear < handstand_active_height)
    return torch.where(active, excess.square(), torch.zeros_like(excess)).sum(dim=-1)


def leg_torque_excess_l2(env, asset_cfg, threshold: float = 80.0) -> torch.Tensor:
    """Deadbanded quadratic penalty on leg torque spikes above 80 Nm (67% of 120 Nm limit).

    Zero cost during normal locomotion/handstand balance (<= 80 Nm), strongly suppressing 1-4 frame
    120 Nm transient slams during kick-up, crouch spin entry, and landing.
    """
    tau = env.scene[asset_cfg.name].data.applied_torque.torch[:, asset_cfg.joint_ids]
    excess = (tau.abs() - threshold).clamp_min(0.0)
    return excess.square().sum(dim=-1)


def action_clip_excess_penalty(
    env,
    quad_coef: float = 0.05,
    wheel_weight: float = 0.15,
) -> torch.Tensor:
    """Penalize raw policy actions that overshoot action-term clip bounds (exact 0.0 when unsaturated).

    Eliminates dead zero-gradient saturation walls (e.g. hip raw |act| = 10-18 trapped 50+ stds past
    the +-0.41 rad clip boundary) so PPO always gets a smooth gradient back into the active control range.
    """
    leg_ex = env.action_manager.get_term("joint_pos").clip_excess_raw
    wheel_ex = env.action_manager.get_term("joint_vel").clip_excess_raw
    leg_cost = (leg_ex + quad_coef * leg_ex.square()).sum(dim=-1)
    wheel_cost = (wheel_ex + quad_coef * wheel_ex.square()).sum(dim=-1)
    return leg_cost + wheel_weight * wheel_cost


def base_collapsed_or_flipped(env, min_base_z: float = 0.21, max_gz_flipped: float = 0.55) -> torch.Tensor:
    """Terminate if chassis collapses to the floor (<0.21 m above local ground) or flips on its back."""
    robot = env.scene["robot"]
    base_z_rel = robot.data.root_pos_w.torch[:, 2] - _ground_z_estimate(env)
    gz = robot.data.projected_gravity_b.torch[:, 2]
    return (base_z_rel < min_base_z) | (gz > max_gz_flipped)
