"""Rewards, height ground tracker, and terminations for Thunder-BodyHeight-v0."""
from __future__ import annotations

import math

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply_inverse
from go2_rl_lab.utils.terrains import get_assigned_terrain_masks, get_terrain_masks

from thunder_lab3.tasks.thunder.config import THUNDER_WHEEL_RADIUS_M, URDF_WHEEL_AXIS_SIGNS
from thunder_lab3.tasks.thunder.mdp.privileged import LEG_JOINTS, WHEEL_BODIES, tensor
from thunder_lab3.tasks.thunder.mdp.terms import (
    _surface_normal_cos,
    airborne_wheel_spin_l2 as _thunder_airborne_wheel_spin_l2,
    env_indices,
)
from ..config import (
    BASE_CONTACT_TERM_GRACE_STEPS,
    BASE_CONTACT_TERM_THRESHOLD_N,
    BODYHEIGHT_SMOOTH_TERRAINS,
    CALF_OVERFLEX_MARGIN_RAD,
    CALF_UNDERFLEX_MARGIN_RAD,
    CALF_UNDERFLEX_YAW_MARGIN_RAD,
    HEIGHT_DOCK_M,
    HEIGHT_ERROR_L2_DEADBAND_M,
    HEIGHT_ERROR_L2_MAX_PENALTY,
    HEIGHT_ERROR_L2_SCALE_M,
    HEIGHT_GROUND_MAX_REF_LAG_M,
    HEIGHT_GROUND_MAX_REF_SPEED_MPS,
    HEIGHT_GROUND_MIN_NORMAL_COS,
    HEIGHT_TRACK_NARROW_STD_M,
    HEIGHT_TRACK_NARROW_WEIGHT,
    HEIGHT_TRACK_WIDE_STD_M,
    HIP_NOMINAL_MAG_RAD,
    HIP_SIGNS,
    HIP_TORQUE_BALANCE_SCALE,
    OMNI_RELAX_VY_STD,
    OMNI_RELAX_WZ_STD,
    PURE_YAW_TROT_AIR_HW_S,
    PURE_YAW_TROT_MIN_HEIGHT_M,
    PURE_YAW_TROT_TARGET_AIR_S,
    PURE_YAW_UNLOAD_REF_FORCE_N,
    STRAFE_STALL_MIN_CMD_MPS,
    STRAFE_STALL_TARGET_PROGRESS_RATIO,
    THIGH_ANTIFLIP_MAX_SIGNED_RAD,
    THIGH_HEIGHT_REL_MARGIN_RAD,
    THIGH_HEIGHT_REL_YAW_MARGIN_RAD,
    UNDESIRED_FLAT_THRESHOLD_N,
    UNDESIRED_UNEVEN_THRESHOLD_N,
    YAW_STALL_MIN_CMD_RAD_S,
    YAW_STALL_TARGET_PROGRESS_RATIO,
    elevated_trot_gate,
    fk_reference_foot_x,
    fk_reference_leg_pose,
    hip_gravity_deadband_nm,
    low_height_velocity_caps,
    low_stance_yaw_gate,
    omni_stall_deficit_sq,
    pure_yaw_target_lift_m,
    thigh_antiflip_penalty,
)


def _effective_yaw_cmd(
    env,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
) -> torch.Tensor:
    """Return physical height-capped yaw target even when actor obs sees unclamped high-stick commands."""
    cmd_wz = env.command_manager.get_command(vel_command_name)[:, 2]
    if height_command_name in getattr(env.command_manager, "_terms", {}):
        h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
        _, _, h_wz = low_height_velocity_caps(h_cmd)
        return cmd_wz.clamp(-h_wz, h_wz)
    return cmd_wz


def bodyheight_track_ang_vel_z_exp(
    env,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    std: float = 0.35,
    wide_std: float = 1.50,
    wide_weight: float = 0.30,
    wide_min_cmd: float = 0.15,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Dual-scale yaw tracking against height-capped physical yaw target (zero OOD freeze at 0.08 m)."""
    cmd_wz = _effective_yaw_cmd(env, vel_command_name, height_command_name)
    act_wz = tensor(env.scene[asset_cfg.name].data.root_ang_vel_b)[:, 2]
    err_sq = torch.square(cmd_wz - act_wz)
    if float(wide_min_cmd) > 0.0:
        span = max(float(wide_min_cmd), 1.0e-6)
        ramp = ((cmd_wz.abs() - float(wide_min_cmd)) / span).clamp(0.0, 1.0)
        w_wide = float(wide_weight) * ramp
    else:
        w_wide = float(wide_weight)
    narrow = torch.exp(-err_sq / (float(std) ** 2))
    wide = torch.exp(-err_sq / (float(wide_std) ** 2))
    return (1.0 - w_wide) * narrow + w_wide * wide


def _bodyheight_terrain_mask(env, names: tuple[str, ...]) -> torch.Tensor:
    """Return boolean mask [N] for environments currently located on any sub-terrain in ``names``.

    Uses live (x, y) tile lookup so crossing an 8 m tile boundary never misclassifies uneven terrain as flat.
    """
    masks = {}
    try:
        masks = get_terrain_masks(env)
    except Exception:
        try:
            masks = get_assigned_terrain_masks(env)
        except Exception as exc:
            if not getattr(env, "_bh_terrain_mask_warned", False):
                print(f"[WARN] bodyheight terrain mask lookup failed ({exc}); falling back to flat", flush=True)
                try:
                    env._bh_terrain_mask_warned = True
                except Exception:
                    pass
            masks = {}
    if not masks:
        # Pure plane fallback counts as flat.
        val = "flat" in names
        return torch.full((env.num_envs,), val, device=env.device, dtype=torch.bool)
    out = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    for name in names:
        if name in masks:
            out = out | masks[name]
    return out


class BodyHeightGroundTracker:
    """Yaw-aligned cropped ground-height tracker with surface-normal cosine correction.

    Shared between height rewards and command metrics so ray plane-fitting runs once per step.
    """

    def __init__(
        self,
        env,
        *,
        asset_name: str = "robot",
        sensor_name: str = "height_scanner",
        x_range: tuple[float, float] = (-0.32, 0.32),
        y_range: tuple[float, float] = (-0.22, 0.22),
        max_reference_speed: float = HEIGHT_GROUND_MAX_REF_SPEED_MPS,
        max_reference_lag: float = HEIGHT_GROUND_MAX_REF_LAG_M,
        min_normal_cos: float = HEIGHT_GROUND_MIN_NORMAL_COS,
        min_valid_fraction: float = 0.75,
    ):
        self.asset_name = asset_name
        self.sensor_name = sensor_name
        self.max_step = float(max_reference_speed) * float(env.step_dt)
        self.max_reference_lag = float(max_reference_lag)
        self.min_normal_cos = float(min_normal_cos)
        self.min_valid_fraction = float(min_valid_fraction)

        sensor = env.scene.sensors[sensor_name]
        local = tensor(sensor.ray_starts)[0, :, :2]
        tol = max(1e-6, float(getattr(sensor.cfg.pattern_cfg, "resolution", 0.1)) * 1e-5)
        self.crop = (
            (local[:, 0] >= x_range[0] - tol)
            & (local[:, 0] <= x_range[1] + tol)
            & (local[:, 1] >= y_range[0] - tol)
            & (local[:, 1] <= y_range[1] + tol)
        )
        if not bool(self.crop.any()):
            raise ValueError("BodyHeightGroundTracker crop contains no scanner rays")

        base = tensor(env.scene[asset_name].data.root_pos_w)
        n, dev, dtype = env.num_envs, base.device, base.dtype
        self.ground_z = torch.zeros(n, device=dev, dtype=dtype)
        self.initialized = torch.zeros(n, device=dev, dtype=torch.bool)
        self.active = torch.zeros(n, device=dev, dtype=torch.bool)
        self.relative_height = torch.full((n,), HEIGHT_DOCK_M, device=dev, dtype=dtype)
        self.prev_relative_height = torch.full((n,), HEIGHT_DOCK_M, device=dev, dtype=dtype)
        self.normal_height_rate = torch.zeros(n, device=dev, dtype=dtype)
        self.normal_cos = torch.ones(n, device=dev, dtype=dtype)
        self._dt = max(float(env.step_dt), 1.0e-6)
        self._last_step: int = -1

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_indices(env_ids, len(self.ground_z), self.ground_z.device)
        self.ground_z[ids] = 0.0
        self.initialized[ids] = False
        self.active[ids] = False
        self.relative_height[ids] = HEIGHT_DOCK_M
        self.prev_relative_height[ids] = HEIGHT_DOCK_M
        self.normal_height_rate[ids] = 0.0
        self.normal_cos[ids] = 1.0

    def update(self, env) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(relative_height_m [N], active_mask [N])`` updated at most once per sim step."""
        step = int(env.common_step_counter)
        need_full = step != self._last_step
        need_init = ~self.initialized
        if not need_full and not bool(need_init.any()):
            return self.relative_height, self.active

        base_z = tensor(env.scene[self.asset_name].data.root_pos_w)[:, 2]
        hits_w = tensor(env.scene.sensors[self.sensor_name].data.ray_hits_w)[:, self.crop, :]
        hits_z = hits_w[:, :, 2]
        cos_val = _surface_normal_cos(hits_w, self.min_normal_cos)

        finite = torch.isfinite(hits_z)
        count = finite.sum(dim=1)
        enough = count >= math.ceil(hits_z.shape[1] * self.min_valid_fraction)
        valid = enough & torch.isfinite(base_z)
        raw_ground = torch.where(finite, hits_z, 0.0).sum(dim=1) / count.clamp_min(1)

        if need_full:
            first = valid & (~self.initialized)
            prev_h = self.relative_height.clone()
            limited = self.ground_z + torch.clamp(raw_ground - self.ground_z, -self.max_step, self.max_step)
            self.ground_z = torch.where(first, raw_ground, torch.where(valid, limited, self.ground_z))
            self.initialized = self.initialized | valid
            lag = torch.where(valid, torch.abs(raw_ground - self.ground_z), torch.zeros_like(self.ground_z))
            self.active = valid & (lag <= self.max_reference_lag)
            self.normal_cos = torch.where(valid, cos_val, self.normal_cos)
            new_h = torch.where(valid, (base_z - self.ground_z) * self.normal_cos, self.relative_height)
            self.prev_relative_height = torch.where(first, new_h, prev_h)
            self.relative_height = new_h
            raw_rate = ((new_h - self.prev_relative_height) / self._dt).clamp(-2.0, 2.0)
            self.normal_height_rate = torch.where(self.active & (~first), raw_rate, torch.zeros_like(raw_rate))
            self._last_step = step
        else:
            # Partial post-reset refresh on the same step_counter without double-stepping running envs.
            init_valid = need_init & valid
            self.ground_z = torch.where(init_valid, raw_ground, self.ground_z)
            self.initialized = self.initialized | init_valid
            self.active = torch.where(need_init, init_valid, self.active)
            self.normal_cos = torch.where(init_valid, cos_val, self.normal_cos)
            new_h = torch.where(
                init_valid, (base_z - self.ground_z) * self.normal_cos, self.relative_height
            )
            self.relative_height = new_h
            self.prev_relative_height = torch.where(init_valid, new_h, self.prev_relative_height)
            self.normal_height_rate = torch.where(init_valid, torch.zeros_like(new_h), self.normal_height_rate)
        return self.relative_height, self.active


def get_bodyheight_ground_tracker(env) -> BodyHeightGroundTracker:
    tracker = getattr(env, "_bodyheight_ground_tracker", None)
    if tracker is None:
        tracker = BodyHeightGroundTracker(env)
        env._bodyheight_ground_tracker = tracker
    return tracker


def reset_bodyheight_ground_tracker(env, env_ids) -> None:
    tracker = getattr(env, "_bodyheight_ground_tracker", None)
    if tracker is not None:
        tracker.reset(env_ids)


def _upright_gate(env) -> torch.Tensor:
    return (-tensor(env.scene["robot"].data.projected_gravity_b)[:, 2]).clamp(0.0, 0.7) / 0.7


def track_body_height_exp(
    env,
    command_name: str = "body_height",
    narrow_std: float = HEIGHT_TRACK_NARROW_STD_M,
    wide_std: float = HEIGHT_TRACK_WIDE_STD_M,
    narrow_weight: float = HEIGHT_TRACK_NARROW_WEIGHT,
) -> torch.Tensor:
    """Dual-scale Gaussian body-height tracking reward (narrow 3.5 cm precision + wide 12 cm pull)."""
    h_actual, active = get_bodyheight_ground_tracker(env).update(env)
    h_cmd = env.command_manager.get_command(command_name)[:, 0]
    err_sq = (h_actual - h_cmd).square()
    narrow = torch.exp(-err_sq / (float(narrow_std) ** 2))
    wide = torch.exp(-err_sq / (float(wide_std) ** 2))
    score = float(narrow_weight) * narrow + (1.0 - float(narrow_weight)) * wide
    return torch.where(active, score * _upright_gate(env), torch.zeros_like(score))


def body_height_error_l2(
    env,
    command_name: str = "body_height",
    deadband_m: float = HEIGHT_ERROR_L2_DEADBAND_M,
    scale_m: float = HEIGHT_ERROR_L2_SCALE_M,
    max_penalty: float = HEIGHT_ERROR_L2_MAX_PENALTY,
) -> torch.Tensor:
    """Cm-normalized deadbanded L2 height residual pulling steady-state error below 1 cm across 0.08-0.52 m.

    Normalizing excess by ``scale_m = 0.025 m`` makes a 20 mm residual pay ``(16/25)^2 = 0.41``
    (instead of raw ``0.000256 m^2`` which was invisible at 0.55% of the Gaussian term).
    """
    h_actual, active = get_bodyheight_ground_tracker(env).update(env)
    h_cmd = env.command_manager.get_command(command_name)[:, 0]
    excess = (torch.abs(h_actual - h_cmd) - float(deadband_m)).clamp_min(0.0)
    cost = (excess / max(float(scale_m), 1.0e-4)).square().clamp(max=float(max_penalty))
    return torch.where(active, cost, torch.zeros_like(cost))


def body_height_vz_tracking(
    env,
    command_name: str = "body_height",
    kp_vz: float = 2.0,
    max_ref_vz: float = 0.60,
    max_penalty: float = 4.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Damp ground-normal height bouncing while allowing smooth intentional raising/lowering on flat & slopes.

    Uses ``tracker.normal_height_rate`` (same ground-normal frame as ``h_actual``) instead of tilted
    body-Z velocity so 24-deg ramps do not fight level-chassis height tracking.
    """
    del asset_cfg
    tracker = get_bodyheight_ground_tracker(env)
    h_actual, active = tracker.update(env)
    h_cmd = env.command_manager.get_command(command_name)[:, 0]
    term = env.command_manager.get_term(command_name)
    cmd_rate = getattr(term, "cmd_rate_mps", torch.zeros_like(h_cmd))
    vz_ref = (cmd_rate + float(kp_vz) * (h_cmd - h_actual)).clamp(-float(max_ref_vz), float(max_ref_vz))
    vz_norm = tracker.normal_height_rate
    err_sq = (vz_norm - vz_ref).square().clamp(max=float(max_penalty))
    return torch.where(active, err_sq, torch.zeros_like(err_sq))


def height_adaptive_posture_l2(
    env,
    height_command_name: str = "body_height",
    vel_command_name: str = "base_velocity",
    standstill_scale: float = 1.6,
    moving_scale: float = 1.0,
    uneven_scale: float = 0.45,
    max_penalty: float = 4.0,
) -> torch.Tensor:
    """Regularize hip, thigh, and calf toward exact Thunder V5 cylinder-contact FK curve q_ref(h_cmd).

    v0.4.0 includes hip directly (weight 0.28) to cure BOTH static -13 mm hip-sag undershoot at 0.40-0.52 m
    AND inward wheel-pinching (-0.33 rad) during elevated spot-yaw, while smoothly relaxing hip (0.35x)
    during elevated lateral strafing (|vy| >= 0.20 m/s) and calf (0.38x) across the continuous
    0.180-0.220 m elevated trot ramp.
    """
    robot = env.scene["robot"]
    if not hasattr(env, "_bh_leg_ids_t"):
        ids = [robot.joint_names.index(n) for n in LEG_JOINTS]
        env._bh_leg_ids_t = torch.tensor(ids, dtype=torch.long, device=env.device)
    if not hasattr(env, "_bh_hip_local_p_t"):
        env._bh_hip_local_p_t = torch.tensor([0, 3, 6, 9], dtype=torch.long, device=env.device)
        env._bh_thigh_local_t = torch.tensor([1, 4, 7, 10], dtype=torch.long, device=env.device)
        env._bh_calf_local_t = torch.tensor([2, 5, 8, 11], dtype=torch.long, device=env.device)

    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    q_ref_12 = fk_reference_leg_pose(h_cmd)
    q_act_12 = tensor(robot.data.joint_pos)[:, env._bh_leg_ids_t]
    hip_err = (q_act_12[:, env._bh_hip_local_p_t] - q_ref_12[:, env._bh_hip_local_p_t]).square().mean(dim=1)
    thigh_err = (q_act_12[:, env._bh_thigh_local_t] - q_ref_12[:, env._bh_thigh_local_t]).square().mean(dim=1)
    calf_err = (q_act_12[:, env._bh_calf_local_t] - q_ref_12[:, env._bh_calf_local_t]).square().mean(dim=1)

    cmd_vel = env.command_manager.get_command(vel_command_name)
    cmd_lin = torch.linalg.vector_norm(cmd_vel[:, :2], dim=1)
    cmd_speed = cmd_lin + 0.5 * cmd_vel[:, 2].abs()
    is_stand = cmd_speed < 0.08
    is_flat = _bodyheight_terrain_mask(env, ("flat",))
    scale = torch.where(
        is_flat,
        torch.where(is_stand, float(standstill_scale), float(moving_scale)),
        float(uneven_scale),
    )
    elev_trot_g = elevated_trot_gate(h_cmd, cmd_vel)
    low_yaw_g = low_stance_yaw_gate(h_cmd, cmd_vel)
    is_strafe = (cmd_vel[:, 1].abs() >= float(STRAFE_STALL_MIN_CMD_MPS)).to(dtype=h_cmd.dtype) * elev_trot_g
    yaw_exp = torch.exp(-(cmd_vel[:, 2] / float(OMNI_RELAX_WZ_STD)).square())

    # Keep hip firm (0.85x) on elevated spot-yaw to eliminate inward wheel pinching, relax to 0.35x on lateral strafing.
    # v0.4.2 keeps thigh (0.82x) and calf (0.62x) noticeably firmer during trot/strafe to prevent backward leg fly-out.
    hip_relax = (1.0 - 0.15 * elev_trot_g * (1.0 - yaw_exp)) * (1.0 - 0.65 * is_strafe)
    thigh_relax = 1.0 - 0.18 * elev_trot_g * (1.0 - yaw_exp * (1.0 - is_strafe))
    calf_relax = 1.0 - 0.38 * elev_trot_g * (1.0 - yaw_exp * (1.0 - is_strafe))

    posture_err = 0.28 * hip_err * hip_relax + 0.40 * thigh_err * thigh_relax + 0.32 * calf_err * calf_relax
    scale = scale * (1.0 + 0.35 * low_yaw_g)
    return (posture_err * scale).clamp(max=float(max_penalty))


def bodyheight_thigh_antiflip_l2(
    env,
    height_command_name: str = "body_height",
    vel_command_name: str = "base_velocity",
    max_signed_rad: float = THIGH_ANTIFLIP_MAX_SIGNED_RAD,
    low_static_max_signed_rad: float = 0.11,
    low_yaw_max_signed_rad: float = 0.22,
    rel_thigh_margin_rad: float = THIGH_HEIGHT_REL_MARGIN_RAD,
    yaw_thigh_margin_rad: float = THIGH_HEIGHT_REL_YAW_MARGIN_RAD,
    low_yaw_thigh_margin_rad: float = 0.18,
    calf_overflex_margin_rad: float = CALF_OVERFLEX_MARGIN_RAD,
    calf_underflex_margin_rad: float = CALF_UNDERFLEX_MARGIN_RAD,
    yaw_calf_underflex_margin_rad: float = CALF_UNDERFLEX_YAW_MARGIN_RAD,
    low_yaw_calf_underflex_margin_rad: float = 0.14,
    low_yaw_scale: float = 0.45,
    uneven_scale: float = 0.35,
    max_penalty: float = 8.0,
) -> torch.Tensor:
    """Two-sided height-relative anti-flip, anti-belly-tuck & anti-backward-kick guard across 0.08-0.52 m.

    v0.4.2 adds a strict lower calf bound (0.10 rad straight/still, 0.26 rad elevated trot/strafe)
    and tighter thigh slack (0.15 rad) that clears clean 3.8 cm vertical stepping (dqt=+0.095, dqc=-0.222)
    with strictly 0.0 penalty while crushing -0.55 rad backward calf fly-out and horizontal thigh collapse.
    """
    robot = env.scene["robot"]
    if not hasattr(env, "_bh_leg_ids_t"):
        ids = [robot.joint_names.index(n) for n in LEG_JOINTS]
        env._bh_leg_ids_t = torch.tensor(ids, dtype=torch.long, device=env.device)
    q_leg_12 = tensor(robot.data.joint_pos)[:, env._bh_leg_ids_t]
    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    cmd_vel = env.command_manager.get_command(vel_command_name)
    elev_trot_g = elevated_trot_gate(h_cmd, cmd_vel)
    low_yaw_g = low_stance_yaw_gate(h_cmd, cmd_vel)

    # Static gravity-sag headroom near 0.08 m (linearly ramps from +0.11 rad @ 0.08 m -> +0.06 rad @ >=0.16 m)
    low_h_frac = ((0.16 - h_cmd) / 0.08).clamp(0.0, 1.0)
    base_max = float(max_signed_rad) + (float(low_static_max_signed_rad) - float(max_signed_rad)) * low_h_frac
    eff_max = base_max + (float(low_yaw_max_signed_rad) - base_max) * low_yaw_g

    base_margin = float(rel_thigh_margin_rad) + (float(yaw_thigh_margin_rad) - float(rel_thigh_margin_rad)) * elev_trot_g
    margin_t = base_margin + (float(low_yaw_thigh_margin_rad) - base_margin) * low_yaw_g

    base_cu = float(calf_underflex_margin_rad) + (
        float(yaw_calf_underflex_margin_rad) - float(calf_underflex_margin_rad)
    ) * elev_trot_g
    margin_cu = base_cu + (float(low_yaw_calf_underflex_margin_rad) - base_cu) * low_yaw_g

    cost = thigh_antiflip_penalty(
        q_leg_12,
        heights_m=h_cmd,
        max_signed_rad=eff_max,
        rel_thigh_margin_rad=margin_t,
        calf_overflex_margin_rad=calf_overflex_margin_rad,
        calf_underflex_margin_rad=margin_cu,
        max_penalty=max_penalty,
    )
    yaw_scale = 1.0 - (1.0 - float(low_yaw_scale)) * low_yaw_g
    is_flat = _bodyheight_terrain_mask(env, ("flat",))
    return cost * yaw_scale * torch.where(is_flat, 1.0, float(uneven_scale))


def bodyheight_foot_x_excursion_l2(
    env,
    asset_cfg: SceneEntityCfg,
    height_command_name: str = "body_height",
    vel_command_name: str = "base_velocity",
    base_deadband_m: float = 0.030,
    trot_deadband_m: float = 0.050,
    scale_m: float = 0.040,
    uneven_scale: float = 0.25,
    max_penalty: float = 8.0,
) -> torch.Tensor:
    """Body-frame sagittal foot-X pocket guard eliminating backward leg fly-out and parallelogram shear.

    Compares each wheel center's body-frame X coordinate against the exact symmetric FK target
    ``fk_reference_foot_x(h_cmd)`` (+fx for FR/FL, -fx for RR/RL). Pays strictly 0.0 inside
    +-3.0 cm (still/straight) and +-5.0 cm (elevated trot/strafe), while strongly penalizing
    rear legs kicking backward or front legs collapsing under the belly.
    """
    robot_data = env.scene[asset_cfg.name].data
    pos_attr = getattr(robot_data, "body_pos_w", None)
    if pos_attr is None:
        pos_attr = getattr(robot_data, "body_link_pos_w", None)
    if pos_attr is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    wheel_pos_w = tensor(pos_attr)[:, asset_cfg.body_ids, :]
    root_pos_w = tensor(robot_data.root_pos_w)[:, None, :]
    root_q = tensor(robot_data.root_quat_w)[:, None, :].expand(-1, wheel_pos_w.shape[1], -1)
    rel_w = wheel_pos_w - root_pos_w
    foot_b = quat_apply_inverse(root_q.reshape(-1, 4), rel_w.reshape(-1, 3)).reshape(rel_w.shape)
    foot_x_b = foot_b[:, :, 0]

    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    cmd_vel = env.command_manager.get_command(vel_command_name)
    elev_trot_g = elevated_trot_gate(h_cmd, cmd_vel)
    fx_ref = fk_reference_foot_x(h_cmd).to(device=foot_x_b.device, dtype=foot_x_b.dtype)
    deadband = (float(base_deadband_m) + (float(trot_deadband_m) - float(base_deadband_m)) * elev_trot_g).unsqueeze(1)
    ex = ((foot_x_b - fx_ref).abs() - deadband).clamp_min(0.0) / max(float(scale_m), 1.0e-4)
    cost = (0.5 * ex + ex.square()).sum(dim=1)
    is_flat = _bodyheight_terrain_mask(env, ("flat",))
    return (cost * torch.where(is_flat, 1.0, float(uneven_scale))).clamp(max=float(max_penalty))


def bodyheight_hip_tuck_l1(
    env,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    deadband_rad: float | None = None,
    outward_deadband_rad: float = 0.035,
    inward_deadband_rad: float = 0.035,
    outward_l1_scale: float = 2.0,
    outward_l2_scale: float = 8.0,
    inward_l1_scale: float = 2.2,
    inward_l2_scale: float = 10.0,
    max_penalty: float = 8.0,
) -> torch.Tensor:
    """Symmetric hard hip-camber guard blocking BOTH outward crab-splay AND inward wheel pinching.

    v0.4.0 tightens inward deadband (0.055 -> 0.035 rad), raises inward penalties (1.0/3.0 -> 2.2/10.0),
    and keeps full 1.0x strictness during pure yaw turns (eliminating -0.33..-0.35 rad inward wheel
    collapse at 0.40 m), while relaxing smoothly to 0.45x only during active elevated lateral strafing.
    """
    robot = env.scene["robot"]
    if not hasattr(env, "_bh_hip_ids_t"):
        hip_names = ("fr_hip_joint", "fl_hip_joint", "rr_hip_joint", "rl_hip_joint")
        ids = [robot.joint_names.index(n) for n in hip_names]
        env._bh_hip_ids_t = torch.tensor(ids, dtype=torch.long, device=env.device)
        env._bh_hip_local_t = torch.tensor([0, 3, 6, 9], dtype=torch.long, device=env.device)
        env._bh_hip_sign_t = torch.tensor(HIP_SIGNS, device=env.device)

    out_db = float(deadband_rad) if deadband_rad is not None else float(outward_deadband_rad)
    in_db = float(deadband_rad) if deadband_rad is not None else float(inward_deadband_rad)
    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    q_hip_ref = fk_reference_leg_pose(h_cmd)[:, env._bh_hip_local_t]
    q_hip = tensor(robot.data.joint_pos)[:, env._bh_hip_ids_t]
    delta = q_hip - q_hip_ref
    outward = (-delta * env._bh_hip_sign_t - out_db).clamp_min(0.0)
    inward = (delta * env._bh_hip_sign_t - in_db).clamp_min(0.0)
    cost = (
        float(outward_l1_scale) * outward
        + float(outward_l2_scale) * outward.square()
        + float(inward_l1_scale) * inward
        + float(inward_l2_scale) * inward.square()
    ).sum(dim=1)

    cmd_vel = env.command_manager.get_command(vel_command_name)
    elev_trot_g = elevated_trot_gate(h_cmd, cmd_vel)
    is_strafe = (cmd_vel[:, 1].abs() >= float(STRAFE_STALL_MIN_CMD_MPS)).to(dtype=h_cmd.dtype) * elev_trot_g
    # Keep 1.0x strict hip camber lock on spot-yaw & straight; relax to 0.25x during elevated lateral stepping
    gate = 1.0 - 0.75 * is_strafe
    return (cost * gate).clamp(max=float(max_penalty))


def bodyheight_hip_torque_deadband_l2(
    env,
    asset_cfg: SceneEntityCfg,
    height_command_name: str = "body_height",
    vel_command_name: str = "base_velocity",
    balance_scale: float = HIP_TORQUE_BALANCE_SCALE,
    flat_straight_scale: float = 1.8,
    turning_scale: float = 0.35,
    max_penalty: float = 2000.0,
) -> torch.Tensor:
    """Height-adaptive gravity-floor hip torque guard + 4-hip load balance killing lateral tire wedging.

    Exact pure-gravity Style A hip torque (18.4 Nm @ 0.08 m -> 13.1 Nm @ 0.46 m) sits inside the
    height-adaptive deadband (19.5 -> 14.5 Nm) and pays strictly 0.0, while lateral tire pinching
    (22-38 Nm under high-grip sweeps or +12-20 kg payload) and unequal L/R/diagonal hip clamping
    receive a crisp quadratic gradient.
    """
    tau = tensor(env.scene[asset_cfg.name].data.applied_torque)[:, asset_cfg.joint_ids]
    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    deadband = hip_gravity_deadband_nm(h_cmd).to(dtype=tau.dtype).unsqueeze(1)
    excess_sq = (tau.abs() - deadband).clamp_min(0.0).square().sum(dim=1)

    cmd_vel = env.command_manager.get_command(vel_command_name)
    is_flat = _bodyheight_terrain_mask(env, ("flat",))
    is_turning = (cmd_vel[:, 2].abs() >= 0.25) | (cmd_vel[:, 1].abs() >= float(STRAFE_STALL_MIN_CMD_MPS))
    straight_gate = torch.exp(-(0.5 * cmd_vel[:, 2] / 0.35).square() - (cmd_vel[:, 1] / 0.25).square()).to(dtype=tau.dtype)

    signs = tau.new_tensor(HIP_SIGNS)
    tau_signed = tau * signs
    mean_signed = tau_signed.mean(dim=1, keepdim=True)
    balance_sq = (tau_signed - mean_signed).square().sum(dim=1)

    raw = excess_sq + float(balance_scale) * is_flat.to(dtype=tau.dtype) * straight_gate * balance_sq
    scale = torch.where(
        is_turning,
        float(turning_scale),
        torch.where(is_flat, float(flat_straight_scale), 1.0),
    )
    return (scale * raw).clamp(max=float(max_penalty))


def bodyheight_flat_wheel_torque_fight_l2(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    axis_signs: tuple[float, ...] = URDF_WHEEL_AXIS_SIGNS,
    lateral_std: float = 0.35,
    yaw_std: float = 0.12,
    max_penalty: float = 200.0,
) -> torch.Tensor:
    """Penalize wheel torque fighting strictly on straight flat cruise/standstill, never blocking L/R yaw torque.

    Unlike generic flat_wheel_torque_fight_l2 (whose wide yaw decay still penalized +T/-T differential
    yaw torque by -1.3..-4.2/step at wz=0.5..0.9 rad/s), this term gates strictly with yaw_std=0.12
    and drops to 0.0 under low_stance_yaw_gate while same_side_wheel_fight_l2 guards front/rear fight.
    """
    tau = tensor(env.scene[asset_cfg.name].data.applied_torque)[:, asset_cfg.joint_ids]
    signs = tau.new_tensor(axis_signs)
    tau_fwd = tau * signs
    mean_fwd = tau_fwd.mean(dim=1, keepdim=True)
    var_cost = (tau_fwd - mean_fwd).square().sum(dim=1).clamp(max=float(max_penalty))

    cmd = env.command_manager.get_command(command_name)
    is_flat = _bodyheight_terrain_mask(env, ("flat",)).to(dtype=tau.dtype)
    lat_gate = torch.exp(-(cmd[:, 1] / float(lateral_std)).square())
    yaw_gate = torch.exp(-(cmd[:, 2] / float(yaw_std)).square())
    if height_command_name in getattr(env.command_manager, "_terms", {}):
        h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
        yaw_gate = yaw_gate * (1.0 - low_stance_yaw_gate(h_cmd, cmd))
    return is_flat * lat_gate * yaw_gate * var_cost


def bodyheight_same_side_wheel_fight_l2(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    axis_signs: tuple[float, ...] = URDF_WHEEL_AXIS_SIGNS,
    force_threshold: float = 10.0,
    uneven_scale: float = 0.25,
    max_penalty: float = 200.0,
) -> torch.Tensor:
    """Penalize front-vs-rear wheel torque opposition on the SAME side when both wheels are grounded.

    Pays strictly 0.0 for equal forward drive AND releases cleanly under low_stance_yaw_gate where
    dry-concrete 4-wheel skid-steer naturally creates 4-8 Nm front-vs-rear scrub torque asymmetry,
    while ruthlessly eliminating front-vs-rear wheel tug-of-war on straight drive, carving, and standstill.
    """
    tau = tensor(env.scene[asset_cfg.name].data.applied_torque)[:, asset_cfg.joint_ids]
    signs = tau.new_tensor(axis_signs)
    tau_fwd = tau * signs  # Canonical order [0:FR, 1:FL, 2:RR, 3:RL]

    forces = _contact_force_norm(env.scene.sensors[sensor_cfg.name].data, sensor_cfg.body_ids)
    grounded = forces > float(force_threshold)
    right_gnd = (grounded[:, 0] & grounded[:, 2]).to(dtype=tau.dtype)
    left_gnd = (grounded[:, 1] & grounded[:, 3]).to(dtype=tau.dtype)

    right_fight = (tau_fwd[:, 0] - tau_fwd[:, 2]).square() * right_gnd
    left_fight = (tau_fwd[:, 1] - tau_fwd[:, 3]).square() * left_gnd
    cost = (right_fight + left_fight).clamp(max=float(max_penalty))
    is_flat = _bodyheight_terrain_mask(env, ("flat",))
    scale = torch.where(is_flat, 1.0, float(uneven_scale))
    terms = getattr(env.command_manager, "_terms", {})
    if height_command_name in terms and vel_command_name in terms:
        h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
        cmd_vel = env.command_manager.get_command(vel_command_name)
        scale = scale * (1.0 - low_stance_yaw_gate(h_cmd, cmd_vel))
    return cost * scale


def bodyheight_leg_vel_l2(
    env,
    asset_cfg: SceneEntityCfg,
    height_command_name: str = "body_height",
    vel_command_name: str = "base_velocity",
    ramp_scale: float = 0.15,
    yaw_scale: float = 0.22,
    uneven_scale: float = 0.18,
    max_penalty: float = 50.0,
) -> torch.Tensor:
    """Height-ramp-aware leg velocity damping cutting viscous-drag churn without slowing ramps or trot."""
    dq = tensor(env.scene[asset_cfg.name].data.joint_vel)[:, asset_cfg.joint_ids]
    raw = dq.square().sum(dim=1).clamp(max=float(max_penalty))

    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    term = env.command_manager.get_term(height_command_name)
    cmd_rate = getattr(term, "cmd_rate_mps", torch.zeros_like(h_cmd)).abs()
    is_ramping = cmd_rate > 0.04

    cmd_vel = env.command_manager.get_command(vel_command_name)
    elev_trot_g = elevated_trot_gate(h_cmd, cmd_vel)
    is_flat = _bodyheight_terrain_mask(env, ("flat",))

    flat_scale = torch.where(is_ramping, float(ramp_scale), 1.0)
    flat_scale = flat_scale * (1.0 - (1.0 - float(yaw_scale)) * elev_trot_g)
    scale = torch.where(is_flat, flat_scale, float(uneven_scale))
    return raw * scale


def bodyheight_leg_symmetry_l2(
    env,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    lateral_std: float = 0.25,
    max_penalty: float = 4.0,
) -> torch.Tensor:
    """Dual-mode non-diluted symmetry: 4-leg mirror on straight/still/low-crouch, strong diagonal lock (FR==RL, FL==RR) on elevated spot-yaw."""
    robot = env.scene["robot"]
    if not hasattr(env, "_bh_leg_ids_t"):
        ids = [robot.joint_names.index(n) for n in LEG_JOINTS]
        env._bh_leg_ids_t = torch.tensor(ids, dtype=torch.long, device=env.device)
    q = tensor(robot.data.joint_pos)[:, env._bh_leg_ids_t]
    fr, fl, rr, rl = q[:, 0:3], q[:, 3:6], q[:, 6:9], q[:, 9:12]
    # Exact 4-leg X-pose mirror: FR = -FL = -RR = +RL (summed over 3 leg joints, avoiding 3x mean dilution)
    lr_err = (fr + fl).square().sum(dim=1) + (rr + rl).square().sum(dim=1)
    fr_err = (fr + rr).square().sum(dim=1) + (fl + rl).square().sum(dim=1)
    mirror_cost = 0.25 * lr_err + 0.25 * fr_err

    cmd_vel = env.command_manager.get_command(vel_command_name)
    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    cmd_lin = torch.linalg.vector_norm(cmd_vel[:, :2], dim=1)
    elev_trot_g = elevated_trot_gate(h_cmd, cmd_vel)

    # Diagonal pair symmetry around FK reference pose:
    # - Thigh & calf always satisfy FR == RL and FL == RR during 2-beat diagonal trot (yaw OR strafe).
    # - Because front hip axes are [-1,0,0] and rear hip axes are [+1,0,0], pure yaw swings FR & RL
    #   in opposite +Y/-Y directions (d_FR_hip == d_RL_hip), whereas pure lateral strafe swings FR & RL
    #   in the SAME lateral direction (d_FR_hip == -d_RL_hip)!
    q_ref = fk_reference_leg_pose(h_cmd)
    dq = q - q_ref
    d_fr, d_fl, d_rr, d_rl = dq[:, 0:3], dq[:, 3:6], dq[:, 6:9], dq[:, 9:12]
    diag_tc = 0.50 * (
        (d_fr[:, 1:3] - d_rl[:, 1:3]).square().sum(dim=1)
        + (d_fl[:, 1:3] - d_rr[:, 1:3]).square().sum(dim=1)
    )
    diag_hip_yaw = 0.50 * ((d_fr[:, 0] - d_rl[:, 0]).square() + (d_fl[:, 0] - d_rr[:, 0]).square())
    diag_hip_strafe = 0.50 * ((d_fr[:, 0] + d_rl[:, 0]).square() + (d_fl[:, 0] + d_rr[:, 0]).square())
    is_strafe_cmd = cmd_vel[:, 1].abs() >= float(STRAFE_STALL_MIN_CMD_MPS)
    is_yaw_cmd = cmd_vel[:, 2].abs() >= float(YAW_STALL_MIN_CMD_RAD_S)
    diag_hip = torch.where(
        is_strafe_cmd & (~is_yaw_cmd),
        diag_hip_strafe,
        torch.where(is_strafe_cmd & is_yaw_cmd, 0.25 * diag_hip_strafe, diag_hip_yaw),
    )
    diag_cost = diag_tc + diag_hip

    # Canonical signed Front-vs-Rear mean symmetry (thigh & calf):
    #   fr_s = +fr, fl_s = -fl, rr_s = -rr, rl_s = +rl
    # Holds IDENTICALLY (0.0 cost) during symmetric 2-beat diagonal trot (FR==RL, FL==RR),
    # while eliminating systematic front-vs-rear calf/thigh offset across still, cruise, spin, and strafe!
    front_mean_tc = 0.5 * (fr[:, 1:3] - fl[:, 1:3])
    rear_mean_tc = 0.5 * (rl[:, 1:3] - rr[:, 1:3])
    fr_mean_cost = (front_mean_tc - rear_mean_tc).square().sum(dim=1)

    is_flat = _bodyheight_terrain_mask(env, ("flat",))
    flat_gate = torch.where(is_flat, 1.0, 0.30)
    low_yaw_g = low_stance_yaw_gate(h_cmd, cmd_vel)
    carve_gate = torch.where(
        (cmd_lin >= 0.18) & (cmd_vel[:, 2].abs() >= 0.25),
        0.25,
        torch.ones_like(h_cmd),
    )
    non_elev_cost = mirror_cost * carve_gate * (1.0 - 0.75 * low_yaw_g) + 0.60 * diag_cost * low_yaw_g
    # Smoothly blend non_elev_cost -> 2.0*diag_cost across 0.165-0.185 m, plus always-on 2.0*fr_mean_cost
    cost = non_elev_cost * (1.0 - elev_trot_g) + (2.0 * diag_cost) * elev_trot_g + 2.0 * fr_mean_cost
    return (cost * flat_gate).clamp(max=float(max_penalty))


def bodyheight_flat_orientation_l2(
    env,
    uneven_scale: float = 0.25,
    flat_deadband_deg: float = 0.5,
    l1_scale: float = 2.0,
    max_penalty: float = 2.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Keep chassis razor-level on flat ground (0.5 deg deadbanded L1 + L2 eliminating 3-5 deg pitch drift) and gentle on slopes."""
    grav_xy = tensor(env.scene[asset_cfg.name].data.projected_gravity_b)[:, :2]
    grav_xy_sq = grav_xy.square().sum(dim=1)
    deadband = math.sin(math.radians(float(flat_deadband_deg)))
    tilt_ex = (torch.linalg.vector_norm(grav_xy, dim=1) - deadband).clamp_min(0.0)
    flat_cost = (grav_xy_sq + float(l1_scale) * tilt_ex).clamp(max=float(max_penalty))
    is_flat = _bodyheight_terrain_mask(env, ("flat",))
    return torch.where(is_flat, flat_cost, grav_xy_sq * float(uneven_scale))


def bodyheight_excess_tilt_l2(
    env,
    max_pitch_deg: float = 24.0,
    max_roll_deg: float = 10.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Deadbanded roll/pitch guard protecting stability on slopes, crossfall, and braking."""
    quat = tensor(env.scene[asset_cfg.name].data.root_quat_w)
    roll, pitch, _ = euler_xyz_from_quat(quat)
    roll = torch.atan2(torch.sin(roll), torch.cos(roll)).abs()
    pitch = torch.atan2(torch.sin(pitch), torch.cos(pitch)).abs()
    roll_ex = (roll - math.radians(float(max_roll_deg))).clamp_min(0.0)
    pitch_ex = (pitch - math.radians(float(max_pitch_deg))).clamp_min(0.0)
    return (roll_ex.square() + pitch_ex.square()).clamp(max=2.0)


def bodyheight_standstill_drift_l2(
    env,
    vel_command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_penalty: float = 4.0,
) -> torch.Tensor:
    """Lock standstill wheel/body creep AND anchor planar xy center during pure in-place yaw spins."""
    robot = env.scene[asset_cfg.name]
    if not hasattr(env, "_bh_wheel_ids_t"):
        w_ids = [robot.joint_names.index(n) for n in ("fr_foot_joint", "fl_foot_joint", "rr_foot_joint", "rl_foot_joint")]
        env._bh_wheel_ids_t = torch.tensor(w_ids, dtype=torch.long, device=env.device)

    cmd_vel = env.command_manager.get_command(vel_command_name)
    cmd_lin = torch.linalg.vector_norm(cmd_vel[:, :2], dim=1)
    cmd_wz_abs = cmd_vel[:, 2].abs()
    is_still = (cmd_lin < 0.05) & (cmd_wz_abs < 0.05)
    is_pure_yaw = (cmd_lin < 0.05) & (cmd_wz_abs >= 0.25)

    lin_xy = tensor(robot.data.root_lin_vel_b)[:, :2].square().sum(dim=1)
    wz_sq = tensor(robot.data.root_ang_vel_b)[:, 2].square()
    wheel_vel_sq = (tensor(robot.data.joint_vel)[:, env._bh_wheel_ids_t] * 0.15).square().mean(dim=1)
    still_cost = (1.5 * lin_xy + 0.6 * wz_sq + 2.0 * wheel_vel_sq).clamp(max=float(max_penalty))
    yaw_anchor_cost = (1.4 * lin_xy).clamp(max=float(max_penalty))
    return torch.where(is_still, still_cost, torch.where(is_pure_yaw, yaw_anchor_cost, torch.zeros_like(still_cost)))


def _contact_force_norm(sensor_data, body_ids) -> torch.Tensor:
    raw = getattr(sensor_data, "net_normal_forces_w", None)
    if raw is None:
        raw = sensor_data.net_forces_w
    return torch.linalg.vector_norm(tensor(raw)[:, body_ids], dim=-1)


def _contact_force_history_peak(sensor_data, body_ids) -> torch.Tensor:
    raw = getattr(sensor_data, "net_normal_forces_w_history", None)
    if raw is None:
        raw = getattr(sensor_data, "net_forces_w_history", None)
    if raw is None:
        return _contact_force_norm(sensor_data, body_ids)
    return torch.linalg.vector_norm(tensor(raw)[:, :, body_ids], dim=-1).amax(dim=1)


def bodyheight_wheel_airborne(
    env,
    sensor_cfg: SceneEntityCfg,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    force_threshold: float = 10.0,
    uneven_scale: float = 0.35,
    pure_yaw_allow_wheels: float = 2.0,
    standstill_scale: float = 3.5,
    low_yaw_scale: float = 0.45,
    transient_scale: float = 2.5,
) -> torch.Tensor:
    """Pin all 4 wheels on straight/carving/standstill (3.5x) & e-stop transients (2.5x); allow 2-wheel trot on elevated yaw.

    During low-stance (<0.19 m) pure-wheel skid-steer, wheel-torque pitch reaction naturally unloads
    1 wheel by 0-2 mm even with 100% locked legs, so we soften wheel_airborne to 0.45x under
    low_stance_yaw_gate while BodyHeightLowYawAntiVibration + posture + symmetry strictly block leg chatter.
    """
    forces = _contact_force_norm(env.scene.sensors[sensor_cfg.name].data, sensor_cfg.body_ids)
    airborne = (forces < float(force_threshold)).to(dtype=forces.dtype).sum(dim=1)

    cmd_vel = env.command_manager.get_command(vel_command_name)
    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    cmd_lin = torch.linalg.vector_norm(cmd_vel[:, :2], dim=1)
    elev_trot_g = elevated_trot_gate(h_cmd, cmd_vel)
    eff_air = (airborne - float(pure_yaw_allow_wheels) * elev_trot_g).clamp_min(0.0)

    # Crisp 3.5x standstill plant lock once decelerated below 0.5 m/s so robot freezes cleanly on stop
    is_still_cmd = (cmd_lin < 0.05) & (cmd_vel[:, 2].abs() < 0.05)
    v_xy = torch.linalg.vector_norm(tensor(env.scene["robot"].data.root_lin_vel_b)[:, :2], dim=1)
    still_mult = 1.0 + (float(standstill_scale) - 1.0) * torch.where(
        is_still_cmd, torch.exp(-(v_xy / 0.50).square()), torch.zeros_like(v_xy)
    )
    # 2.5x anti-wheel-hop lock during non-trot e-stop / gear-shift / reversal transients
    if float(transient_scale) > 1.0:
        try:
            v_term = env.command_manager.get_term(vel_command_name)
        except Exception:
            v_term = None
        t_timer = getattr(v_term, "transient_timer", None)
        if t_timer is not None:
            in_trans = (t_timer > 0.0) & (elev_trot_g < 0.15)
            still_mult = torch.where(in_trans, torch.maximum(still_mult, torch.full_like(still_mult, float(transient_scale))), still_mult)
    # Relax to 0.45x on low-stance skid-steer so 1 mm rigid-body diagonal unloading doesn't block pure-wheel spin
    low_yaw_g = low_stance_yaw_gate(h_cmd, cmd_vel)
    low_yaw_mult = 1.0 - (1.0 - float(low_yaw_scale)) * low_yaw_g
    is_smooth = _bodyheight_terrain_mask(env, BODYHEIGHT_SMOOTH_TERRAINS)
    return eff_air * still_mult * low_yaw_mult * torch.where(is_smooth, 1.0, float(uneven_scale))


def bodyheight_airborne_wheel_spin_l2(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    wheel_radius: float = THUNDER_WHEEL_RADIUS_M,
    margin_mps: float = 0.15,
    yaw_lever_m: float = 0.35,
    force_threshold: float = 10.0,
    max_penalty: float = 28.0,
    low_yaw_scale: float = 0.10,
) -> torch.Tensor:
    """Airborne wheel free-spin brake that relaxes to 0.10x on low-stance skid-steer (1 mm unloaded spinning tires)."""
    raw = _thunder_airborne_wheel_spin_l2(
        env,
        asset_cfg=asset_cfg,
        sensor_cfg=sensor_cfg,
        command_name=command_name,
        wheel_radius=wheel_radius,
        margin_mps=margin_mps,
        yaw_lever_m=yaw_lever_m,
        force_threshold=force_threshold,
        max_penalty=max_penalty,
    )
    if height_command_name in getattr(env.command_manager, "_terms", {}):
        h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
        cmd_vel = env.command_manager.get_command(command_name)
        low_yaw_g = low_stance_yaw_gate(h_cmd, cmd_vel)
        raw = raw * (1.0 - (1.0 - float(low_yaw_scale)) * low_yaw_g)
    return raw


class BodyHeightPureYawTrotRhythm(ManagerTermBase):
    """Height-adaptive 2-beat diagonal trot rhythm for dignified zero-twist spot-yaw (h >= 0.16 m).

    Directly adapted from Thunder Locomotion's proven PureYawTrotRhythm:
    - Drives 50:50 balanced alternating FR+RL <-> FL+RR diagonal wheel lift (2.5 cm @ 0.16 m -> 5.8 cm @ >=0.38 m)
      at ~2.5 Hz (180 ms air time) so high-friction dry floors turn effortlessly without hip splay.
    - Strictly 0.0 below h_cmd = 0.16 m (keeping slammed 0.08-0.15 m supercar 4-wheel flat planted),
      and strictly 0.0 on standstill, straight sprint, and moving carving.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.diag_ema = torch.full((env.num_envs,), 0.5, device=env.device, dtype=torch.float32)
        self.peak_lift = torch.zeros((env.num_envs, 4), device=env.device, dtype=torch.float32)

    def reset(self, env_ids=None):
        ids = env_indices(env_ids, self.diag_ema.shape[0], self.diag_ema.device)
        self.diag_ema[ids] = 0.5
        self.peak_lift[ids] = 0.0

    def __call__(
        self,
        env,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        vel_command_name: str = "base_velocity",
        height_command_name: str = "body_height",
        force_threshold: float = 10.0,
        min_yaw_cmd: float = YAW_STALL_MIN_CMD_RAD_S,
        max_lin_cmd: float = 0.18,
        target_air_time_s: float = PURE_YAW_TROT_TARGET_AIR_S,
        air_time_half_width_s: float = PURE_YAW_TROT_AIR_HW_S,
    ) -> torch.Tensor:
        cmd = env.command_manager.get_command(vel_command_name)
        h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
        cmd_lin = torch.linalg.vector_norm(cmd[:, :2], dim=1)
        cmd_mag = cmd[:, 2].abs()
        vy_mag = cmd[:, 1].abs()
        elev_trot_g = elevated_trot_gate(
            h_cmd,
            cmd,
            min_yaw_cmd=min_yaw_cmd,
            min_vy_cmd=STRAFE_STALL_MIN_CMD_MPS,
            max_yaw_lin_cmd=max_lin_cmd,
        )
        # Active smoothly from 0.180 -> 0.220 m during BOTH elevated spot-yaw AND elevated lateral strafing
        active = elev_trot_g > 0.0

        robot_data = env.scene[asset_cfg.name].data
        wz = tensor(robot_data.root_ang_vel_b)[:, 2]
        signed_wz = wz * torch.sign(cmd[:, 2])
        yaw_track = (signed_wz / cmd_mag.clamp_min(0.25)).clamp(0.0, 1.0)
        vy_act = tensor(robot_data.root_lin_vel_b)[:, 1]
        signed_vy = vy_act * torch.sign(cmd[:, 1])
        strafe_track = (signed_vy / vy_mag.clamp_min(0.20)).clamp(0.0, 1.0)
        is_strafe_dom = vy_mag >= float(STRAFE_STALL_MIN_CMD_MPS)
        raw_track = torch.where(is_strafe_dom, strafe_track, yaw_track)
        eff_speed_mag = torch.where(is_strafe_dom, vy_mag * 2.0, cmd_mag)
        # Strong 45% startup lift credit breaks dry-ground static-friction deadbolt; full 100% once moving
        track_quality = 0.45 + 0.55 * raw_track

        sensor = env.scene.sensors[sensor_cfg.name]
        forces = _contact_force_norm(sensor.data, sensor_cfg.body_ids)
        grounded = forces > float(force_threshold)
        n_air = (~grounded).sum(dim=1)
        # Canonical WHEEL_CONTACTS order [0:FR, 1:FL, 2:RR, 3:RL]
        diag_a = grounded[:, 0] & grounded[:, 3] & (~grounded[:, 1]) & (~grounded[:, 2])
        diag_b = grounded[:, 1] & grounded[:, 2] & (~grounded[:, 0]) & (~grounded[:, 3])
        trot = diag_a | diag_b
        trot_f = trot.float()

        # Stage 1 (zero-cliff bootstrap from 4-wheel planted): continuous alternating diagonal weight unloading
        load = (forces / float(PURE_YAW_UNLOAD_REF_FORCE_N)).clamp(0.0, 1.0)
        load_a = 0.5 * (load[:, 0] + load[:, 3])
        load_b = 0.5 * (load[:, 1] + load[:, 2])
        diag_contrast = (load_a - load_b).abs()
        unload_score = torch.where(n_air <= 2, diag_contrast, torch.zeros_like(diag_contrast))

        phase_event = active & (trot | (diag_contrast > 0.25))
        phase_is_a = torch.where(trot, diag_a.float(), (load_a > load_b).float())
        self.diag_ema = torch.where(
            phase_event,
            0.96 * self.diag_ema + 0.04 * phase_is_a,
            torch.where(active, self.diag_ema, 0.90 * self.diag_ema + 0.05),
        )
        balance = (1.0 - 2.0 * (self.diag_ema - 0.5).abs()).clamp(0.25, 1.0)

        target_lift = pure_yaw_target_lift_m(h_cmd, eff_speed_mag).clamp_min(0.020)
        pos_attr = getattr(robot_data, "body_pos_w", None)
        if pos_attr is None:
            pos_attr = getattr(robot_data, "body_link_pos_w", None)
        if pos_attr is not None:
            wheel_pos_w = tensor(pos_attr)[:, asset_cfg.body_ids, :]
            # Use world vertical Z relative to lowest grounded wheel so body roll/pitch cannot fake wheel lift!
            wheel_z = wheel_pos_w[:, :, 2]
            z_gnd = torch.where(grounded, wheel_z, torch.full_like(wheel_z, 1.0e6)).amin(dim=1, keepdim=True)
            z_lift = (wheel_z - z_gnd).clamp(min=0.0, max=0.10)
            tl = target_lift.unsqueeze(1)
            overshoot = (z_lift - (tl + 0.008)).clamp_min(0.0)
            lift_norm = ((z_lift / tl).clamp(0.0, 1.0) - (overshoot / 0.025)).clamp(0.0, 1.0)
            lift_a = 0.60 * (0.5 * (lift_norm[:, 1] + lift_norm[:, 2])) + 0.40 * torch.minimum(lift_norm[:, 1], lift_norm[:, 2])
            lift_b = 0.60 * (0.5 * (lift_norm[:, 0] + lift_norm[:, 3])) + 0.40 * torch.minimum(lift_norm[:, 0], lift_norm[:, 3])
            single_lift = torch.where(n_air == 1, 0.45 * lift_norm.amax(dim=1), torch.zeros_like(trot_f))
            lift_score = torch.where(diag_a, lift_a, torch.where(diag_b, lift_b, single_lift))
            prev_peak = self.peak_lift
            self.peak_lift = torch.where(
                (~grounded) & active.unsqueeze(1),
                torch.maximum(self.peak_lift, lift_norm),
                torch.zeros_like(self.peak_lift),
            )
            td_lift_scale = 0.20 + 0.80 * torch.maximum(prev_peak, lift_norm)
        else:
            lift_score = torch.zeros_like(trot_f)
            td_lift_scale = torch.ones_like(forces)

        first_contact = tensor(sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids].float()
        last_air = tensor(sensor.data.last_air_time)[:, sensor_cfg.body_ids]
        hw = max(float(air_time_half_width_s), 1.0e-3)
        beat = (1.0 - (last_air - float(target_air_time_s)).abs() / hw).clamp_min(0.0)
        rhythm_bonus = 2.5 * (beat * td_lift_scale * first_contact).sum(dim=1)

        total = (0.35 * unload_score + 0.25 * trot_f + 1.20 * lift_score + 0.75 * rhythm_bonus) * balance * track_quality * _upright_gate(env)
        return elev_trot_g * total


class BodyHeightLowYawAntiVibration(ManagerTermBase):
    """Eliminate 5 Hz leg micro-jackhammer chatter during low-stance (0.08-0.19 m) pure-wheel yaw.

    Uses 4 zero-false-positive kinematic & actuator anti-vibration signals strictly gated to flat
    low-stance near-spot yaw (pays ~0.15-0.25/step on smooth pure-wheel spin vs ~3.9-4.3/step on
    5 Hz leg hammering — ~20x separation without MJWarp contact-solver Fz noise false positives):
      1) Leg action-rate L2 (||a_leg(t) - a_leg(t-1)||^2)
      2) Leg joint velocity L2 (||dq_leg||^2)
      3) Vertical bounce residual ((vz_body - vz_ref)^2)
      4) Chassis roll/pitch angular rate L2 (||ang_vel_xy||^2)
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)

    def reset(self, env_ids=None):
        return None

    def __call__(
        self,
        env,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg | None = None,
        vel_command_name: str = "base_velocity",
        height_command_name: str = "body_height",
        da_weight: float = 1.20,
        dq_weight: float = 0.30,
        vz_weight: float = 8.0,
        wxy_weight: float = 2.0,
        max_penalty: float = 16.0,
    ) -> torch.Tensor:
        robot = env.scene[asset_cfg.name]
        h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
        cmd_vel = env.command_manager.get_command(vel_command_name)
        is_flat = _bodyheight_terrain_mask(env, ("flat",))
        gate = low_stance_yaw_gate(h_cmd, cmd_vel) * is_flat.to(dtype=h_cmd.dtype)

        h_term = env.command_manager.get_term(height_command_name)
        cmd_rate = getattr(h_term, "cmd_rate_mps", torch.zeros_like(h_cmd))
        steady_h = torch.exp(-(cmd_rate / 0.06).square())

        da_leg = env.action_manager.action[:, :12] - env.action_manager.prev_action[:, :12]
        da_leg_sq = da_leg.square().sum(dim=1)
        dq_leg_sq = tensor(robot.data.joint_vel)[:, asset_cfg.joint_ids].square().sum(dim=1)

        tracker = get_bodyheight_ground_tracker(env)
        h_actual, active_h = tracker.update(env)
        vz_ref = (cmd_rate + 2.0 * (h_cmd - h_actual)).clamp(-0.60, 0.60)
        vz_norm = tracker.normal_height_rate
        vz_sq = torch.where(active_h, (vz_norm - vz_ref).square(), torch.zeros_like(h_cmd))
        wxy_sq = tensor(robot.data.root_ang_vel_b)[:, :2].square().sum(dim=1)

        raw = steady_h * (
            float(da_weight) * da_leg_sq
            + float(dq_weight) * dq_leg_sq
            + float(vz_weight) * vz_sq
        ) + float(wxy_weight) * wxy_sq
        return (gate * raw).clamp(max=float(max_penalty))


def bodyheight_low_yaw_wheel_drive_deficit_l2(
    env,
    asset_cfg: SceneEntityCfg,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    axis_signs: tuple[float, ...] = URDF_WHEEL_AXIS_SIGNS,
    side_signs: tuple[float, float, float, float] = (1.0, -1.0, 1.0, -1.0),
    ref_action: float = 3.8,
) -> torch.Tensor:
    """Zero-loophole squared differential wheel-drive deficit breaking the 0.08 m static-friction valley.

    Penalizes ``gate * deficit * (1 - cmd_frac)^2`` when stalled below target yaw speed at h < 0.19 m:
      - Provides a steep, strictly monotonic +0.7..+1.4/s gradient across the entire a_wh = 0 -> 3.8
        static-friction deadzone even under mu = 1.60 + 20 kg payload + 2.8 Nm gravel drag.
      - Non-positive cost (<= 0) vanishing strictly to 0.0 once target yaw speed is achieved (deficit = 0),
        making it mathematically unexploitable by staying stalled.
    """
    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    cmd_vel = env.command_manager.get_command(vel_command_name)
    is_flat = _bodyheight_terrain_mask(env, ("flat",))
    gate = low_stance_yaw_gate(h_cmd, cmd_vel) * is_flat.to(dtype=h_cmd.dtype)

    eff_wz = _effective_yaw_cmd(env, vel_command_name, height_command_name)
    robot_data = env.scene[asset_cfg.name].data
    act_wz = tensor(robot_data.root_ang_vel_b)[:, 2]
    wz_sign = torch.sign(eff_wz)
    progress = ((act_wz * wz_sign) / eff_wz.abs().clamp_min(0.25)).clamp(0.0, 1.0)
    deficit = 1.0 - progress

    act_wh = env.action_manager.action[:, 12:16]
    yaw_signs = act_wh.new_tensor(axis_signs) * act_wh.new_tensor(side_signs)
    dir_signs = yaw_signs * wz_sign.unsqueeze(1)
    # Per-wheel squared deficit forces ALL 4 wheels symmetrically above static friction (no 2-wheel freeloading)
    wheel_frac = ((act_wh * dir_signs) / float(ref_action)).clamp(0.0, 1.0)
    drive_deficit_sq = (1.0 - wheel_frac).square().mean(dim=1)
    return gate * deficit * drive_deficit_sq


def bodyheight_low_yaw_wheel_drive_bonus(
    env,
    asset_cfg: SceneEntityCfg,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    axis_signs: tuple[float, ...] = URDF_WHEEL_AXIS_SIGNS,
    side_signs: tuple[float, float, float, float] = (1.0, -1.0, 1.0, -1.0),
    ref_action: float = 4.0,
    ref_vel_rad_s: float = 16.0,
) -> torch.Tensor:
    """Zero-cliff Stage-1 differential wheel action + velocity bridge breaking dry static friction at h < 0.19 m.

    In MuJoCo/Newton skid-steer physics at z = 80 mm, pure 4-wheel differential spin reaches
    wz = 0.85..1.00 rad/s across mu = 0.35..1.15 at a_wh = 2.0..2.6 (dq_wh ~ 10..15 rad/s).
    Blending 0.65 * action_cmd_frac + 0.35 * vel_frac provides a strictly non-zero, friction-
    independent linear gradient from a_wh = 0 -> 3.0, and vanishes strictly to 0.0 once target
    yaw speed is achieved (zero over-spinning on slick floors).
    """
    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    cmd_vel = env.command_manager.get_command(vel_command_name)
    is_flat = _bodyheight_terrain_mask(env, ("flat",))
    gate = low_stance_yaw_gate(h_cmd, cmd_vel) * is_flat.to(dtype=h_cmd.dtype)

    eff_wz = _effective_yaw_cmd(env, vel_command_name, height_command_name)
    robot_data = env.scene[asset_cfg.name].data
    act_wz = tensor(robot_data.root_ang_vel_b)[:, 2]
    wz_sign = torch.sign(eff_wz)
    progress = ((act_wz * wz_sign) / eff_wz.abs().clamp_min(0.25)).clamp(0.0, 1.0)
    deficit = 1.0 - progress

    act_wh = env.action_manager.action[:, 12:16]
    dq_wh = tensor(robot_data.joint_vel)[:, asset_cfg.joint_ids]
    # Canonical order [0:FR, 1:FL, 2:RR, 3:RL]: right forward (+1) & left backward (-1) drive +wz (CCW)
    yaw_signs = dq_wh.new_tensor(axis_signs) * dq_wh.new_tensor(side_signs)
    dir_signs = yaw_signs * wz_sign.unsqueeze(1)
    cmd_frac = ((act_wh * dir_signs) / float(ref_action)).clamp(0.0, 1.0).mean(dim=1)
    vel_frac = ((dq_wh * dir_signs) / float(ref_vel_rad_s)).clamp(0.0, 1.0).mean(dim=1)
    drive_score = 0.65 * cmd_frac + 0.35 * vel_frac
    return gate * deficit * drive_score * _upright_gate(env)


def bodyheight_wheel_torques_l2(
    env,
    asset_cfg: SceneEntityCfg,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    low_yaw_scale: float = 0.10,
) -> torch.Tensor:
    """Wheel torque L2 that relaxes to 0.10x during low-stance pure-wheel differential yaw."""
    tau = tensor(env.scene[asset_cfg.name].data.applied_torque)[:, asset_cfg.joint_ids]
    raw = tau.square().sum(dim=1)
    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    cmd_vel = env.command_manager.get_command(vel_command_name)
    low_yaw_g = low_stance_yaw_gate(h_cmd, cmd_vel)
    scale = 1.0 - (1.0 - float(low_yaw_scale)) * low_yaw_g
    return raw * scale


def bodyheight_wheel_power(
    env,
    asset_cfg: SceneEntityCfg,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    neg_power_scale: float = 1.8,
    low_yaw_scale: float = 0.20,
) -> torch.Tensor:
    """Asymmetric wheel mechanical power that relaxes to 0.20x during low-stance pure-wheel yaw."""
    data = env.scene[asset_cfg.name].data
    tau = tensor(data.applied_torque)[:, asset_cfg.joint_ids]
    vel = tensor(data.joint_vel)[:, asset_cfg.joint_ids]
    p = tau * vel
    raw = p.clamp_min(0.0).sum(dim=1) + float(neg_power_scale) * (-p).clamp_min(0.0).sum(dim=1)
    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    cmd_vel = env.command_manager.get_command(vel_command_name)
    low_yaw_g = low_stance_yaw_gate(h_cmd, cmd_vel)
    scale = 1.0 - (1.0 - float(low_yaw_scale)) * low_yaw_g
    return raw * scale


def bodyheight_wheel_slip_l2(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    wheel_radius: float = THUNDER_WHEEL_RADIUS_M,
    axis_signs: tuple[float, ...] = URDF_WHEEL_AXIS_SIGNS,
    deadband: float = 0.20,
    force_threshold: float = 10.0,
    max_penalty: float = 16.0,
) -> torch.Tensor:
    """Anti-slip penalty on slick/dry straight driving that releases cleanly during low-stance differential skid-steer."""
    robot = env.scene[asset_cfg.name]
    wheel_vel = tensor(robot.data.joint_vel)[:, asset_cfg.joint_ids]
    signs = wheel_vel.new_tensor(axis_signs)
    rim_vel_x = wheel_vel * signs * float(wheel_radius)

    body_ids = getattr(asset_cfg, "body_ids", None)
    if body_ids is not None and not isinstance(body_ids, slice) and len(body_ids) == wheel_vel.shape[1]:
        wheel_vel_w = tensor(robot.data.body_lin_vel_w)[:, body_ids, :]
        root_q = tensor(robot.data.root_quat_w)[:, None, :].expand(-1, wheel_vel_w.shape[1], -1)
        hub_vel_x = quat_apply_inverse(root_q.reshape(-1, 4), wheel_vel_w.reshape(-1, 3)).reshape(
            wheel_vel_w.shape
        )[:, :, 0]
    else:
        hub_vel_x = tensor(robot.data.root_lin_vel_b)[:, 0:1].expand_as(rim_vel_x)

    cmd_vel = env.command_manager.get_command(command_name)
    cmd_wz_abs = cmd_vel[:, 2].abs()
    eff_deadband = (float(deadband) + 0.55 * cmd_wz_abs).unsqueeze(1)
    slip = ((rim_vel_x - hub_vel_x).abs() - eff_deadband).clamp_min(0.0)
    forces = _contact_force_norm(env.scene.sensors[sensor_cfg.name].data, sensor_cfg.body_ids)
    grounded = (forces > float(force_threshold)).to(dtype=slip.dtype)
    cost = (slip.square() * grounded).sum(dim=1).clamp(max=float(max_penalty))
    yaw_gate = 0.25 + 0.75 * torch.exp(-(cmd_wz_abs / 0.50).square())
    if height_command_name in getattr(env.command_manager, "_terms", {}):
        h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
        yaw_gate = yaw_gate * (1.0 - low_stance_yaw_gate(h_cmd, cmd_vel))
    return cost * yaw_gate


def bodyheight_yaw_stall_penalty_l2(
    env,
    command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    min_yaw_cmd: float = YAW_STALL_MIN_CMD_RAD_S,
    target_ratio: float = YAW_STALL_TARGET_PROGRESS_RATIO,
    low_yaw_scale: float = 0.85,
    grace_steps: int = 25,
) -> torch.Tensor:
    """Break zero-yaw freeze against height-capped physical yaw target; soften on low-stance ultra-sticky floors."""
    cmd_wz = _effective_yaw_cmd(env, command_name, height_command_name)
    act_wz = tensor(env.scene["robot"].data.root_ang_vel_b)[:, 2]
    cost = omni_stall_deficit_sq(cmd_wz, act_wz, min_cmd=min_yaw_cmd, target_ratio=target_ratio)
    if height_command_name in getattr(env.command_manager, "_terms", {}):
        h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
        cmd_vel = env.command_manager.get_command(command_name)
        low_yaw_g = low_stance_yaw_gate(h_cmd, cmd_vel)
        cost = cost * (1.0 - (1.0 - float(low_yaw_scale)) * low_yaw_g)
    past_grace = env.episode_length_buf >= int(grace_steps)
    return torch.where(past_grace, cost, torch.zeros_like(cost))


def _effective_vy_cmd(
    env,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
) -> torch.Tensor:
    """Return physical height-capped lateral strafe target (strictly 0.0 for h <= 0.18 m)."""
    cmd_vy = env.command_manager.get_command(vel_command_name)[:, 1]
    if height_command_name in getattr(env.command_manager, "_terms", {}):
        h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
        _, h_vy, _ = low_height_velocity_caps(h_cmd)
        return cmd_vy.clamp(-h_vy, h_vy)
    return cmd_vy


def bodyheight_strafe_stall_penalty_l2(
    env,
    command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    min_vy_cmd: float = STRAFE_STALL_MIN_CMD_MPS,
    target_ratio: float = STRAFE_STALL_TARGET_PROGRESS_RATIO,
    grace_steps: int = 25,
) -> torch.Tensor:
    """Break zero-strafe freeze against height-capped lateral target (zero below 0.18 m)."""
    cmd_vy = _effective_vy_cmd(env, command_name, height_command_name)
    act_vy = tensor(env.scene["robot"].data.root_lin_vel_b)[:, 1]
    cost = omni_stall_deficit_sq(cmd_vy, act_vy, min_cmd=min_vy_cmd, target_ratio=target_ratio)
    past_grace = env.episode_length_buf >= int(grace_steps)
    return torch.where(past_grace, cost, torch.zeros_like(cost))


def bodyheight_yaw_progress_bonus(
    env,
    command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    min_yaw_cmd: float = YAW_STALL_MIN_CMD_RAD_S,
) -> torch.Tensor:
    """Positive linear-in-progress reward for active yaw turning against height-capped physical yaw target."""
    cmd_wz = _effective_yaw_cmd(env, command_name, height_command_name)
    act_wz = tensor(env.scene["robot"].data.root_ang_vel_b)[:, 2]
    cmd_abs = cmd_wz.abs()
    active = cmd_abs >= float(min_yaw_cmd)
    ratio = ((act_wz * torch.sign(cmd_wz)) / cmd_abs.clamp_min(float(min_yaw_cmd))).clamp(0.0, 1.0)
    return torch.where(active, ratio * _upright_gate(env), torch.zeros_like(ratio))


def bodyheight_strafe_progress_bonus(
    env,
    command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    min_vy_cmd: float = STRAFE_STALL_MIN_CMD_MPS,
) -> torch.Tensor:
    """Positive linear-in-progress reward for active lateral strafing against height-capped vy target."""
    cmd_vy = _effective_vy_cmd(env, command_name, height_command_name)
    act_vy = tensor(env.scene["robot"].data.root_lin_vel_b)[:, 1]
    cmd_abs = cmd_vy.abs()
    active = cmd_abs >= float(min_vy_cmd)
    ratio = ((act_vy * torch.sign(cmd_vy)) / cmd_abs.clamp_min(float(min_vy_cmd))).clamp(0.0, 1.0)
    return torch.where(active, ratio * _upright_gate(env), torch.zeros_like(ratio))


def bodyheight_undesired_contacts(
    env,
    sensor_cfg: SceneEntityCfg,
    flat_threshold: float = UNDESIRED_FLAT_THRESHOLD_N,
    uneven_threshold: float = UNDESIRED_UNEVEN_THRESHOLD_N,
    force_scale: float = 60.0,
    max_total_penalty: float = 6.0,
) -> torch.Tensor:
    """Strict non-wheel contact penalty protecting belly & knees down to h = 0.14 m."""
    peak = _contact_force_history_peak(env.scene.sensors[sensor_cfg.name].data, sensor_cfg.body_ids)
    is_flat = _bodyheight_terrain_mask(env, ("flat",))
    thresh = torch.where(is_flat, float(flat_threshold), float(uneven_threshold)).unsqueeze(1)
    hits = (peak > thresh).to(dtype=peak.dtype).sum(dim=1)
    impulse = ((peak - thresh).clamp_min(0.0) / float(force_scale)).sum(dim=1)
    return (hits + impulse).clamp(max=float(max_total_penalty))


def bodyheight_base_contact_termination(
    env,
    sensor_cfg: SceneEntityCfg,
    threshold_n: float = BASE_CONTACT_TERM_THRESHOLD_N,
    grace_steps: int = BASE_CONTACT_TERM_GRACE_STEPS,
) -> torch.Tensor:
    """Terminate on hard base_link belly crash after initial spawn settle grace steps."""
    peak = _contact_force_history_peak(env.scene.sensors[sensor_cfg.name].data, sensor_cfg.body_ids).amax(dim=1)
    mature = env.episode_length_buf >= int(grace_steps)
    return mature & (peak > float(threshold_n))
