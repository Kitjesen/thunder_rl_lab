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
    TouchdownVelocity as _ThunderTouchdownVelocity,
    _surface_normal_cos,
    airborne_wheel_spin_l2 as _thunder_airborne_wheel_spin_l2,
    asymmetric_joint_power as _thunder_asymmetric_joint_power,
    env_indices,
    regen_bus_power_barrier_l2 as _thunder_regen_bus_power_barrier_l2,
    terrain_aware_leg_torques_l2 as _thunder_terrain_aware_leg_torques_l2,
)
from ..config import (
    BASE_CONTACT_TERM_GRACE_STEPS,
    BASE_CONTACT_TERM_THRESHOLD_N,
    BODYHEIGHT_CLIMB_LEG_TORQUE_BARRIER_NM,
    BODYHEIGHT_CLIMB_STEP_TERRAINS,
    BODYHEIGHT_CLIMB_TERRAINS,
    BODYHEIGHT_FLAT_OR_BUMP_TERRAINS,
    BODYHEIGHT_HYPER_LEG_TORQUE_BARRIER_NM,
    BODYHEIGHT_LEG_TORQUE_BARRIER_NM,
    BODYHEIGHT_LEG_TORQUE_BARRIER_SCALE_NM,
    BODYHEIGHT_SLOPE_REGEN_BUS_THRESHOLD_W,
    BODYHEIGHT_SLOPE_REGEN_JOINT_THRESHOLD_W,
    BODYHEIGHT_SLOPE_TERRAINS,
    BODYHEIGHT_SMOOTH_TERRAINS,
    BODYHEIGHT_STAIRS_DOWN_TERRAINS,
    BODYHEIGHT_STAIR_TERRAINS,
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
    RS04_COPPER_W_PER_NM2,
    STRAFE_STALL_MIN_CMD_MPS,
    STRAFE_STALL_TARGET_PROGRESS_RATIO,
    THIGH_ANTIFLIP_MAX_SIGNED_RAD,
    THIGH_HEIGHT_REL_MARGIN_RAD,
    THIGH_HEIGHT_REL_YAW_MARGIN_RAD,
    UNDESIRED_CLIMB_THRESHOLD_N,
    UNDESIRED_FLAT_THRESHOLD_N,
    UNDESIRED_UNEVEN_THRESHOLD_N,
    WHEEL_RS02_THERMAL_BARRIER_NM,
    WHEEL_RS02_THERMAL_SCALE_NM,
    WHISPER_YAW_TARGET_LIFT_M,
    YAW_STALL_MIN_CMD_RAD_S,
    YAW_STALL_TARGET_PROGRESS_RATIO,
    elevated_trot_gate,
    fk_reference_foot_x,
    fk_reference_leg_pose,
    fk_reference_track_width,
    high_carve_gate,
    high_speed_sprint_gate,
    high_whisper_yaw_gate,
    hip_gravity_deadband_nm,
    hyper_sprint_gate,
    low_height_velocity_caps,
    low_stance_yaw_gate,
    omni_stall_deficit_sq,
    planted_yaw_gate,
    pure_yaw_target_lift_m,
    rolling_carve_gate,
    steady_straight_gate,
    strafe_motion_gate,
    thigh_antiflip_penalty,
)


def _is_split_mu_mask(env, dtype: torch.dtype) -> torch.Tensor:
    """Return float mask [N] = 1.0 on L/R asymmetric split-mu surfaces (0.0 identically on all uniform floors)."""
    raw = getattr(env, "_thunder_is_split_mu", None)
    if raw is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=dtype)
    return raw.to(device=env.device, dtype=dtype)


def _flat_hyper_sprint_gate(
    env,
    height_command_name: str = "body_height",
    vel_command_name: str = "base_velocity",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return [0, 1] wheel-leg hyper-sprint gate strictly on flat ground for cmd_vx > 3.60 m/s & h > 0.24 m."""
    cm = getattr(env, "command_manager", None)
    terms = getattr(cm, "_terms", {}) if cm is not None else {}
    if height_command_name not in terms or vel_command_name not in terms:
        return torch.zeros(env.num_envs, device=env.device, dtype=dtype)
    h_cmd = cm.get_command(height_command_name)[:, 0]
    cmd_vel = cm.get_command(vel_command_name)
    is_flat = _bodyheight_terrain_mask(env, ("flat",)).to(dtype=dtype)
    return hyper_sprint_gate(h_cmd, cmd_vel).to(dtype=dtype) * is_flat


def _eff_planted_whisper_gates(
    env,
    h_cmd: torch.Tensor,
    cmd_vel: torch.Tensor,
    *,
    min_yaw_cmd: float = YAW_STALL_MIN_CMD_RAD_S,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (eff_planted_g, eff_whisper_g): uniform 0.08-0.26 m stays 100% pure 4-wheel planted glide,
    while L/R asymmetric split-mu seams (|mu_L - mu_R| > 0.25) cleanly route into <=1.2 cm whisper micro-unload.
    """
    raw_planted = planted_yaw_gate(h_cmd, cmd_vel, min_yaw_cmd=min_yaw_cmd)
    raw_whisper = high_whisper_yaw_gate(h_cmd, cmd_vel, min_yaw_cmd=min_yaw_cmd)
    split_m = _is_split_mu_mask(env, h_cmd.dtype)
    eff_planted = raw_planted * (1.0 - split_m)
    eff_whisper = (raw_whisper + raw_planted * split_m).clamp(0.0, 1.0)
    return eff_planted, eff_whisper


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


def _terrain_tier_scale(
    env,
    flat_scale: float | torch.Tensor,
    smooth_scale: float,
    rough_scale: float,
    climb_scale: float | None = None,
) -> torch.Tensor:
    """Return 4-tier terrain multiplier: flat -> smooth slopes/crossfall -> rough uneven -> stairs/curbs/boxes."""
    is_flat = _bodyheight_terrain_mask(env, ("flat",))
    is_smooth = _bodyheight_terrain_mask(env, BODYHEIGHT_SMOOTH_TERRAINS)
    flat_t = (
        flat_scale
        if isinstance(flat_scale, torch.Tensor)
        else torch.full((env.num_envs,), float(flat_scale), device=env.device, dtype=torch.float32)
    )
    if climb_scale is None:
        return torch.where(is_flat, flat_t, torch.where(is_smooth, float(smooth_scale), float(rough_scale)))
    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    non_smooth = torch.where(is_climb, float(climb_scale), float(rough_scale))
    return torch.where(is_flat, flat_t, torch.where(is_smooth, float(smooth_scale), non_smooth))


def _wheel_pos_body(env, asset_cfg: SceneEntityCfg) -> torch.Tensor | None:
    """Return body-frame wheel centers [N, 4, 3] in canonical [FR, FL, RR, RL] order."""
    robot_data = env.scene[asset_cfg.name].data
    pos_attr = getattr(robot_data, "body_pos_w", None)
    if pos_attr is None:
        pos_attr = getattr(robot_data, "body_link_pos_w", None)
    if pos_attr is None:
        return None
    wheel_pos_w = tensor(pos_attr)[:, asset_cfg.body_ids, :]
    root_pos_w = tensor(robot_data.root_pos_w)[:, None, :]
    root_q = tensor(robot_data.root_quat_w)[:, None, :].expand(-1, wheel_pos_w.shape[1], -1)
    rel_w = wheel_pos_w - root_pos_w
    return quat_apply_inverse(root_q.reshape(-1, 4), rel_w.reshape(-1, 3)).reshape(rel_w.shape)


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
    vel_command_name: str = "base_velocity",
    narrow_std: float = HEIGHT_TRACK_NARROW_STD_M,
    wide_std: float = HEIGHT_TRACK_WIDE_STD_M,
    narrow_weight: float = HEIGHT_TRACK_NARROW_WEIGHT,
) -> torch.Tensor:
    """Dual-scale Gaussian body-height tracking reward (narrow 2.8 cm precision + wide 16 cm pull; softens on >3.6 m/s gallop)."""
    h_actual, active = get_bodyheight_ground_tracker(env).update(env)
    h_cmd = env.command_manager.get_command(command_name)[:, 0]
    hg = _flat_hyper_sprint_gate(env, command_name, vel_command_name, dtype=h_cmd.dtype)
    eff_narrow = float(narrow_std) + 0.095 * hg
    eff_wide = float(wide_std) + 0.090 * hg
    err_sq = (h_actual - h_cmd).square()
    narrow = torch.exp(-err_sq / eff_narrow.square())
    wide = torch.exp(-err_sq / eff_wide.square())
    score = float(narrow_weight) * narrow + (1.0 - float(narrow_weight)) * wide
    return torch.where(active, score * _upright_gate(env), torch.zeros_like(score))


def body_height_error_l2(
    env,
    command_name: str = "body_height",
    vel_command_name: str = "base_velocity",
    deadband_m: float = HEIGHT_ERROR_L2_DEADBAND_M,
    scale_m: float = HEIGHT_ERROR_L2_SCALE_M,
    climb_deadband_m: float = 0.035,
    climb_scale_m: float = 0.060,
    climb_weight_scale: float = 0.35,
    max_penalty: float = HEIGHT_ERROR_L2_MAX_PENALTY,
) -> torch.Tensor:
    """Cm-normalized deadbanded L2 height residual pulling steady-state error below 1 cm across 0.08-0.52 m.

    On discrete stairs/curbs/boxes and >3.6 m/s flat wheel-leg hyper-sprint, widens the deadband so
    riser ripples and natural gallop apex oscillations never fight propulsion.
    """
    h_actual, active = get_bodyheight_ground_tracker(env).update(env)
    h_cmd = env.command_manager.get_command(command_name)[:, 0]
    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    hg = _flat_hyper_sprint_gate(env, command_name, vel_command_name, dtype=h_cmd.dtype)
    eff_db = torch.where(is_climb, float(climb_deadband_m), float(deadband_m) + (0.065 - float(deadband_m)) * hg)
    base_sc = max(float(scale_m), 1.0e-4)
    eff_sc = torch.where(is_climb, max(float(climb_scale_m), 1.0e-4), base_sc + (0.080 - base_sc) * hg)
    eff_w = torch.where(is_climb, float(climb_weight_scale), 1.0 - 0.80 * hg)
    excess = (torch.abs(h_actual - h_cmd) - eff_db).clamp_min(0.0)
    cost = (eff_w * (excess / eff_sc).square()).clamp(max=float(max_penalty))
    return torch.where(active, cost, torch.zeros_like(cost))


def body_height_vz_tracking(
    env,
    command_name: str = "body_height",
    vel_command_name: str = "base_velocity",
    kp_vz: float = 2.0,
    max_ref_vz: float = 0.60,
    climb_scale: float = 0.25,
    max_penalty: float = 4.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Damp ground-normal height bouncing while allowing smooth intentional raising/lowering on flat & slopes."""
    del asset_cfg
    tracker = get_bodyheight_ground_tracker(env)
    h_actual, active = tracker.update(env)
    h_cmd = env.command_manager.get_command(command_name)[:, 0]
    term = env.command_manager.get_term(command_name)
    cmd_rate = getattr(term, "cmd_rate_mps", torch.zeros_like(h_cmd))
    vz_ref = (cmd_rate + float(kp_vz) * (h_cmd - h_actual)).clamp(-float(max_ref_vz), float(max_ref_vz))
    vz_norm = tracker.normal_height_rate
    err_sq = (vz_norm - vz_ref).square().clamp(max=float(max_penalty))
    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    hg = _flat_hyper_sprint_gate(env, command_name, vel_command_name, dtype=err_sq.dtype)
    err_sq = torch.where(is_climb, err_sq * float(climb_scale), err_sq * (1.0 - 0.85 * hg))
    return torch.where(active, err_sq, torch.zeros_like(err_sq))


def height_adaptive_posture_l2(
    env,
    height_command_name: str = "body_height",
    vel_command_name: str = "base_velocity",
    standstill_scale: float = 1.6,
    moving_scale: float = 1.0,
    smooth_slope_scale: float = 0.12,
    uneven_scale: float = 0.55,
    climb_scale: float = 0.06,
    max_penalty: float = 4.0,
) -> torch.Tensor:
    """Regularize hip, thigh, and calf toward exact Thunder V5 cylinder-contact FK curve q_ref(h_cmd).

    v0.4.3 strengthens hip tracking (0.34 share), applies smooth strafe gating, and preserves strong
    posture discipline on smooth slopes (0.75x) and rough terrain (0.55x) to prevent long-run drift.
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
    flat_s = torch.where(is_stand, float(standstill_scale), float(moving_scale))
    scale = _terrain_tier_scale(env, flat_s, smooth_slope_scale, uneven_scale, climb_scale=climb_scale)

    elev_trot_g = elevated_trot_gate(h_cmd, cmd_vel)
    planted_yaw_g, whisper_yaw_g = _eff_planted_whisper_gates(env, h_cmd, cmd_vel)
    strafe_g = strafe_motion_gate(h_cmd, cmd_vel)
    yaw_exp = torch.exp(-(cmd_vel[:, 2] / float(OMNI_RELAX_WZ_STD)).square())
    trot_term = elev_trot_g * (1.0 - yaw_exp * (1.0 - strafe_g))

    # Keep hips firm on straight, curving & all spot-yaw; relax thigh/calf gently on whisper-yaw/strafe and freely on >3.6 m/s gallop.
    hg = _flat_hyper_sprint_gate(env, height_command_name, vel_command_name, dtype=h_cmd.dtype)
    hip_relax = (1.0 - 0.65 * strafe_g) * (1.0 - 0.45 * hg)
    thigh_relax = (1.0 - torch.maximum(0.18 * trot_term, 0.12 * whisper_yaw_g)) * (1.0 - 0.94 * hg)
    calf_relax = (1.0 - torch.maximum(0.38 * trot_term, 0.22 * whisper_yaw_g)) * (1.0 - 0.94 * hg)

    posture_err = 0.34 * hip_err * hip_relax + 0.36 * thigh_err * thigh_relax + 0.30 * calf_err * calf_relax
    scale = scale * (1.0 + 0.25 * planted_yaw_g)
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
    low_yaw_thigh_margin_rad: float = 0.12,
    calf_overflex_margin_rad: float = CALF_OVERFLEX_MARGIN_RAD,
    calf_underflex_margin_rad: float = CALF_UNDERFLEX_MARGIN_RAD,
    yaw_calf_underflex_margin_rad: float = CALF_UNDERFLEX_YAW_MARGIN_RAD,
    low_yaw_calf_underflex_margin_rad: float = 0.12,
    low_yaw_scale: float = 0.85,
    bump_scale: float = 0.85,
    slope_scale: float = 0.08,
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
    _, whisper_yaw_g = _eff_planted_whisper_gates(env, h_cmd, cmd_vel)
    high_carve_g = high_carve_gate(h_cmd, cmd_vel)
    low_yaw_g = low_stance_yaw_gate(h_cmd, cmd_vel)
    # Give tall straight-leg (0.48-0.52 m) extra vertical calf flexion headroom (0.75 -> 0.95) so 0.52 m spot-yaw never jams
    tall_h_f = ((h_cmd - 0.47) / 0.05).clamp(0.0, 1.0)
    whisper_relax = (0.75 + 0.20 * tall_h_f) * whisper_yaw_g
    relax_g = torch.maximum(elev_trot_g, torch.maximum(whisper_relax, 0.25 * high_carve_g))

    # Static gravity-sag headroom near 0.08 m (linearly ramps from +0.11 rad @ 0.08 m -> +0.06 rad @ >=0.16 m)
    low_h_frac = ((0.16 - h_cmd) / 0.08).clamp(0.0, 1.0)
    base_max = float(max_signed_rad) + (float(low_static_max_signed_rad) - float(max_signed_rad)) * low_h_frac
    eff_max = base_max + (float(low_yaw_max_signed_rad) - base_max) * low_yaw_g

    base_margin = float(rel_thigh_margin_rad) + (float(yaw_thigh_margin_rad) - float(rel_thigh_margin_rad)) * relax_g
    margin_t = base_margin + (float(low_yaw_thigh_margin_rad) - base_margin) * low_yaw_g

    base_cu = float(calf_underflex_margin_rad) + (
        float(yaw_calf_underflex_margin_rad) - float(calf_underflex_margin_rad)
    ) * relax_g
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
    is_bump = _bodyheight_terrain_mask(env, ("speed_bump",))
    is_slope = _bodyheight_terrain_mask(env, BODYHEIGHT_SLOPE_TERRAINS)
    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    hg = _flat_hyper_sprint_gate(env, height_command_name, vel_command_name, dtype=cost.dtype)
    t_scale = torch.where(
        is_flat,
        1.0 - hg,
        torch.where(
            is_bump,
            float(bump_scale),
            torch.where(is_climb, 0.0, torch.where(is_slope, float(slope_scale), float(uneven_scale))),
        ),
    )
    return cost * yaw_scale * t_scale


def bodyheight_foot_x_excursion_l2(
    env,
    asset_cfg: SceneEntityCfg,
    height_command_name: str = "body_height",
    vel_command_name: str = "base_velocity",
    base_deadband_m: float = 0.018,
    carve_deadband_m: float = 0.028,
    trot_deadband_m: float = 0.042,
    scale_m: float = 0.032,
    smooth_slope_scale: float = 0.10,
    uneven_scale: float = 0.45,
    max_penalty: float = 8.0,
) -> torch.Tensor:
    """Body-frame sagittal foot-X pocket, L/R scissor, and parallelogram shear guard.

    v0.4.3 tightens straight/still deadbands (3.0->1.8 cm) and adds explicit front/rear L-R scissor
    and 4-wheel longitudinal shear guards while leaving comfortable clearance for carving and trot.
    """
    foot_b = _wheel_pos_body(env, asset_cfg)
    if foot_b is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    foot_x_b = foot_b[:, :, 0]

    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    cmd_vel = env.command_manager.get_command(vel_command_name)
    elev_trot_g = elevated_trot_gate(h_cmd, cmd_vel)
    planted_yaw_g, whisper_yaw_g = _eff_planted_whisper_gates(env, h_cmd, cmd_vel)
    high_carve_g = high_carve_gate(h_cmd, cmd_vel)
    strafe_g = strafe_motion_gate(h_cmd, cmd_vel)
    step_g = torch.maximum(torch.maximum(elev_trot_g, 0.80 * strafe_g), 0.65 * whisper_yaw_g)
    carve_g = rolling_carve_gate(cmd_vel)

    fx_ref = fk_reference_foot_x(h_cmd).to(device=foot_x_b.device, dtype=foot_x_b.dtype)
    roll_db = float(base_deadband_m) + (float(carve_deadband_m) - float(base_deadband_m)) * carve_g + 0.008 * planted_yaw_g
    deadband = (roll_db + (float(trot_deadband_m) - roll_db) * step_g).unsqueeze(1)
    ex = ((foot_x_b - fx_ref).abs() - deadband).clamp_min(0.0) / max(float(scale_m), 1.0e-4)
    pocket_cost = (0.5 * ex + ex.square()).sum(dim=1)

    # Explicit L/R sagittal scissor guard (blocks FR/FL or RR/RL scissoring without locking carving/planted-yaw/trot)
    scis_db = 0.014 + 0.012 * carve_g + 0.008 * planted_yaw_g + 0.020 * torch.maximum(step_g, 0.5 * high_carve_g)
    scis_f = ((foot_x_b[:, 0] - foot_x_b[:, 1]).abs() - scis_db).clamp_min(0.0) / 0.028
    scis_r = ((foot_x_b[:, 2] - foot_x_b[:, 3]).abs() - scis_db).clamp_min(0.0) / 0.028
    scis_cost = 1.0 * (0.5 * (scis_f + scis_r) + scis_f.square() + scis_r.square())

    # Explicit 4-wheel longitudinal parallelogram shear (mean(foot_x_b) == 0)
    shear_db = 0.014 + 0.010 * torch.maximum(step_g, carve_g)
    shear_ex = (foot_x_b.mean(dim=1).abs() - shear_db).clamp_min(0.0) / 0.028
    shear_cost = 1.0 * (0.5 * shear_ex + shear_ex.square())

    cost = pocket_cost + scis_cost + shear_cost
    hg = _flat_hyper_sprint_gate(env, height_command_name, vel_command_name, dtype=cost.dtype)
    t_scale = _terrain_tier_scale(env, 1.0 - hg, smooth_slope_scale, uneven_scale, climb_scale=0.0).to(dtype=cost.dtype)
    return (cost * t_scale).clamp(max=float(max_penalty))


def bodyheight_foot_track_geometry_l2(
    env,
    asset_cfg: SceneEntityCfg,
    height_command_name: str = "body_height",
    vel_command_name: str = "base_velocity",
    wedge_deadband_m: float = 0.008,
    width_deadband_m: float = 0.012,
    center_deadband_m: float = 0.008,
    smooth_slope_scale: float = 0.80,
    uneven_scale: float = 0.55,
    max_penalty: float = 6.0,
) -> torch.Tensor:
    """Direct body-frame wheel-track geometry guard eliminating long-distance rear-wide trapezoid & hip splay.

    Full 1.0x strictness on straight cruise & standstill (eliminates 5.1 cm -> 0.2 cm wedge),
    0.55x on rolling curves (allows natural tire elastic deflection under cornering scrub), and
    0.20x on elevated spot-yaw & lateral strafing so dynamic turning/stepping never freezes.
    """
    foot_b = _wheel_pos_body(env, asset_cfg)
    if foot_b is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    # Canonical [0:FR, 1:FL, 2:RR, 3:RL]: FL/RL have +Y, FR/RR have -Y
    fy = foot_b[:, :, 1]
    w_f = fy[:, 1] - fy[:, 0]
    w_r = fy[:, 3] - fy[:, 2]
    c_f = 0.5 * (fy[:, 1] + fy[:, 0])
    c_r = 0.5 * (fy[:, 3] + fy[:, 2])

    wedge_abs = (w_r - w_f).abs()
    try:
        env._bh_last_track_wedge_m = wedge_abs.detach()
    except Exception:
        pass

    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    cmd_vel = env.command_manager.get_command(vel_command_name)
    w_ref = fk_reference_track_width(h_cmd).to(device=fy.device, dtype=fy.dtype)
    elev_trot_g = elevated_trot_gate(h_cmd, cmd_vel)
    planted_yaw_g, whisper_yaw_g = _eff_planted_whisper_gates(env, h_cmd, cmd_vel)
    strafe_g = strafe_motion_gate(h_cmd, cmd_vel)
    carve_g = rolling_carve_gate(cmd_vel)
    step_g = torch.maximum(torch.maximum(elev_trot_g, strafe_g), 0.85 * whisper_yaw_g)

    w_db = float(wedge_deadband_m) + 0.006 * carve_g + 0.016 * step_g + 0.008 * planted_yaw_g
    e_wedge = (wedge_abs - w_db).clamp_min(0.0) / 0.022

    mean_db = float(width_deadband_m) + 0.010 * carve_g + 0.024 * step_g + 0.012 * planted_yaw_g
    e_width = ((0.5 * (w_f + w_r) - w_ref).abs() - mean_db).clamp_min(0.0) / 0.026

    c_db = float(center_deadband_m) + 0.008 * carve_g + 0.020 * step_g + 0.010 * planted_yaw_g
    e_center = ((c_f - c_r).abs() - c_db).clamp_min(0.0) / 0.022

    cost = (
        1.5 * (0.5 * e_wedge + e_wedge.square())
        + 1.0 * (0.5 * e_width + e_width.square())
        + 0.7 * (0.5 * e_center + e_center.square())
    )
    # Mode gate: 1.0 straight/still, 0.60 rolling carve, 0.65 all-height planted yaw (zero hip splay), 0.20 strafe, 0.30 >3.6 m/s gallop
    hg = _flat_hyper_sprint_gate(env, height_command_name, vel_command_name, dtype=cost.dtype)
    mode_scale = (1.0 - 0.40 * carve_g) * (1.0 - 0.35 * planted_yaw_g) * (1.0 - 0.80 * step_g) * (1.0 - 0.70 * hg)
    t_scale = _terrain_tier_scale(env, 1.0, smooth_slope_scale, uneven_scale, climb_scale=0.0).to(dtype=cost.dtype)
    return (cost * mode_scale * t_scale).clamp(max=float(max_penalty))


def bodyheight_hip_tuck_l1(
    env,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    deadband_rad: float | None = None,
    outward_deadband_rad: float = 0.015,
    inward_deadband_rad: float = 0.020,
    outward_l1_scale: float = 2.4,
    outward_l2_scale: float = 10.0,
    inward_l1_scale: float = 2.2,
    inward_l2_scale: float = 10.0,
    max_penalty: float = 8.0,
) -> torch.Tensor:
    """Symmetric hard hip-camber guard blocking BOTH outward frog-splay AND inward wheel pinching.

    v0.4.3 tightens outward/inward deadbands (0.035 -> 0.015 / 0.020 rad) to eliminate the 5.75 cm
    free-splay wedge and replaces the hard vy=0.20 cliff with smooth strafe_motion_gate.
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
    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    hg = _flat_hyper_sprint_gate(env, height_command_name, vel_command_name)
    eff_out_db = torch.where(is_climb, 0.06, out_db + (0.055 - out_db) * hg).unsqueeze(1)
    eff_in_db = torch.where(is_climb, 0.06, in_db + (0.055 - in_db) * hg).unsqueeze(1)
    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    q_hip_ref = fk_reference_leg_pose(h_cmd)[:, env._bh_hip_local_t]
    q_hip = tensor(robot.data.joint_pos)[:, env._bh_hip_ids_t]
    delta = q_hip - q_hip_ref
    outward = (-delta * env._bh_hip_sign_t - eff_out_db).clamp_min(0.0)
    inward = (delta * env._bh_hip_sign_t - eff_in_db).clamp_min(0.0)
    cost = (
        float(outward_l1_scale) * outward
        + float(outward_l2_scale) * outward.square()
        + float(inward_l1_scale) * inward
        + float(inward_l2_scale) * inward.square()
    ).sum(dim=1)

    cmd_vel = env.command_manager.get_command(vel_command_name)
    strafe_g = strafe_motion_gate(h_cmd, cmd_vel)
    # Keep 1.0x strict hip camber lock on straight, curving, still & spot-yaw; relax smoothly on strafe, climb & >3.6 m/s gallop
    gate = (1.0 - 0.72 * strafe_g) * (1.0 - 0.60 * hg) * torch.where(is_climb, 0.20, 1.0)
    return (cost * gate).clamp(max=float(max_penalty))


def bodyheight_hip_torque_deadband_l2(
    env,
    asset_cfg: SceneEntityCfg,
    height_command_name: str = "body_height",
    vel_command_name: str = "base_velocity",
    sensor_cfg: SceneEntityCfg | None = None,
    balance_scale: float = HIP_TORQUE_BALANCE_SCALE,
    flat_straight_scale: float = 1.8,
    turning_scale: float = 0.20,
    max_penalty: float = 2000.0,
) -> torch.Tensor:
    """Load- & height-adaptive gravity-floor hip torque guard + lever-arm scrub headroom during planted yaw/carving.

    Adds exact lateral tire-scrub moment headroom (Fy * h up to +36 Nm @ 0.46 m) during full-height
    planted differential turning so dry-ground gliding never pays a spurious torque tax that bribes
    the policy to stall or lift legs, while retaining 1.4x strict straight/standstill discipline.
    """
    tau = tensor(env.scene[asset_cfg.name].data.applied_torque)[:, asset_cfg.joint_ids]
    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    cmd_vel = env.command_manager.get_command(vel_command_name)
    deadband = hip_gravity_deadband_nm(h_cmd).to(dtype=tau.dtype)
    if sensor_cfg is not None:
        forces = _contact_force_norm(env.scene.sensors[sensor_cfg.name].data, sensor_cfg.body_ids)
        load_scale = (forces.mean(dim=1) / 120.5).clamp(0.85, 1.55).to(dtype=tau.dtype)
        deadband = deadband * load_scale
    planted_yaw_g = planted_yaw_gate(h_cmd, cmd_vel).to(dtype=tau.dtype)
    whisper_yaw_g = high_whisper_yaw_gate(h_cmd, cmd_vel).to(dtype=tau.dtype)
    carve_g = rolling_carve_gate(cmd_vel).to(dtype=tau.dtype)
    hg = _flat_hyper_sprint_gate(env, height_command_name, vel_command_name, dtype=tau.dtype)
    h_lever = (h_cmd / 0.46).clamp(0.15, 1.15).to(dtype=tau.dtype)
    deadband = deadband + (36.0 * planted_yaw_g + 18.0 * whisper_yaw_g + 16.0 * carve_g) * h_lever + 35.0 * hg
    excess_sq = (tau.abs() - deadband.unsqueeze(1)).clamp_min(0.0).square().sum(dim=1)

    is_flat = _bodyheight_terrain_mask(env, ("flat",))
    straight_gate = torch.exp(-(0.5 * cmd_vel[:, 2] / 0.35).square() - (cmd_vel[:, 1] / 0.25).square()).to(dtype=tau.dtype)

    signs = tau.new_tensor(HIP_SIGNS)
    tau_signed = tau * signs
    mean_signed = tau_signed.mean(dim=1, keepdim=True)
    balance_sq = (tau_signed - mean_signed).square().sum(dim=1)

    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    is_slope = _bodyheight_terrain_mask(env, BODYHEIGHT_SLOPE_TERRAINS)
    raw = excess_sq + float(balance_scale) * is_flat.to(dtype=tau.dtype) * straight_gate * (1.0 - hg) * balance_sq
    base_scale = torch.where(is_flat, float(flat_straight_scale), torch.where(is_climb | is_slope, 0.25, 1.0))
    scale = (float(turning_scale) + (base_scale - float(turning_scale)) * straight_gate) * (1.0 - 0.80 * hg)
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
    is_flat = _bodyheight_terrain_mask(env, BODYHEIGHT_FLAT_OR_BUMP_TERRAINS).to(dtype=tau.dtype)
    lat_gate = torch.exp(-(cmd[:, 1] / float(lateral_std)).square())
    yaw_gate = torch.exp(-(cmd[:, 2] / float(yaw_std)).square())
    if height_command_name in getattr(env.command_manager, "_terms", {}):
        h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
        any_yaw_g = torch.maximum(planted_yaw_gate(h_cmd, cmd), high_whisper_yaw_gate(h_cmd, cmd))
        hg = hyper_sprint_gate(h_cmd, cmd).to(dtype=tau.dtype)
        yaw_gate = yaw_gate * (1.0 - any_yaw_g) * (1.0 - hg)
    return is_flat * lat_gate * yaw_gate * var_cost


def bodyheight_same_side_wheel_fight_l2(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    axis_signs: tuple[float, ...] = URDF_WHEEL_AXIS_SIGNS,
    force_threshold: float = 10.0,
    imbalance_deadband_nm: float = 2.0,
    vel_imbalance_deadband_rad_s: float = 2.0,
    vel_imbalance_weight: float = 0.40,
    yaw_scale: float = 0.80,
    uneven_scale: float = 0.25,
    max_penalty: float = 200.0,
) -> torch.Tensor:
    """Penalize opposing front-vs-rear wheel torque tug-of-war AND same-side wheel speed burnout mismatch.

    v0.4.5 keeps 0.75x active during spot-yaw with a 2.0 Nm torque deadband and adds same-side wheel
    velocity synchronization (2.0 rad/s deadband when both wheels are grounded) to eliminate 3x diagonal
    burnout (e.g. RL=18.5 vs FL=5.0 rad/s) and balance RS02 copper heat across all 4 wheels.
    """
    robot_data = env.scene[asset_cfg.name].data
    tau = tensor(robot_data.applied_torque)[:, asset_cfg.joint_ids]
    dq = tensor(robot_data.joint_vel)[:, asset_cfg.joint_ids]
    signs = tau.new_tensor(axis_signs)
    tau_fwd = tau * signs  # Canonical order [0:FR, 1:FL, 2:RR, 3:RL]
    dq_fwd = dq * signs

    forces = _contact_force_norm(env.scene.sensors[sensor_cfg.name].data, sensor_cfg.body_ids)
    grounded = forces > float(force_threshold)
    right_gnd = (grounded[:, 0] & grounded[:, 2]).to(dtype=tau.dtype)
    left_gnd = (grounded[:, 1] & grounded[:, 3]).to(dtype=tau.dtype)

    db = float(imbalance_deadband_nm)
    v_db = float(vel_imbalance_deadband_rad_s)
    right_opp = (-tau_fwd[:, 0] * tau_fwd[:, 2]).clamp_min(0.0)
    left_opp = (-tau_fwd[:, 1] * tau_fwd[:, 3]).clamp_min(0.0)
    right_imb = ((tau_fwd[:, 0] - tau_fwd[:, 2]).abs() - db).clamp_min(0.0).square()
    left_imb = ((tau_fwd[:, 1] - tau_fwd[:, 3]).abs() - db).clamp_min(0.0).square()
    right_v_imb = ((dq_fwd[:, 0] - dq_fwd[:, 2]).abs() - v_db).clamp_min(0.0).square()
    left_v_imb = ((dq_fwd[:, 1] - dq_fwd[:, 3]).abs() - v_db).clamp_min(0.0).square()

    vw = float(vel_imbalance_weight)
    right_fight = (4.0 * right_opp + 0.35 * right_imb + vw * right_v_imb) * right_gnd
    left_fight = (4.0 * left_opp + 0.35 * left_imb + vw * left_v_imb) * left_gnd
    cost = (right_fight + left_fight).clamp(max=float(max_penalty))
    is_flat = _bodyheight_terrain_mask(env, BODYHEIGHT_FLAT_OR_BUMP_TERRAINS)
    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    scale = torch.where(is_flat, 1.0, torch.where(is_climb, 0.0, float(uneven_scale)))
    terms = getattr(env.command_manager, "_terms", {})
    if height_command_name in terms and vel_command_name in terms:
        h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
        cmd_vel = env.command_manager.get_command(vel_command_name)
        any_yaw_g = torch.maximum(planted_yaw_gate(h_cmd, cmd_vel), high_whisper_yaw_gate(h_cmd, cmd_vel))
        hg = _flat_hyper_sprint_gate(env, height_command_name, vel_command_name, dtype=cost.dtype)
        scale = scale * (1.0 - (1.0 - float(yaw_scale)) * any_yaw_g) * (1.0 - hg)
    return cost * scale


def bodyheight_leg_vel_l2(
    env,
    asset_cfg: SceneEntityCfg,
    height_command_name: str = "body_height",
    vel_command_name: str = "base_velocity",
    ramp_scale: float = 0.15,
    yaw_scale: float = 0.22,
    carve_boost: float = 1.45,
    planted_yaw_boost: float = 1.65,
    stand_boost: float = 2.00,
    smooth_slope_scale: float = 0.35,
    uneven_scale: float = 0.35,
    max_penalty: float = 50.0,
) -> torch.Tensor:
    """Mode- & terrain-aware leg velocity damping: relaxes on ramps/strafe, locks curves, planted yaw & standstill."""
    dq = tensor(env.scene[asset_cfg.name].data.joint_vel)[:, asset_cfg.joint_ids]
    raw = dq.square().sum(dim=1).clamp(max=float(max_penalty))

    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    term = env.command_manager.get_term(height_command_name)
    cmd_rate = getattr(term, "cmd_rate_mps", torch.zeros_like(h_cmd)).abs()
    is_ramping = cmd_rate > 0.04

    cmd_vel = env.command_manager.get_command(vel_command_name)
    cmd_speed = torch.linalg.vector_norm(cmd_vel[:, :2], dim=1) + 0.5 * cmd_vel[:, 2].abs()
    is_still = (cmd_speed < 0.05) & (~is_ramping)
    elev_trot_g = elevated_trot_gate(h_cmd, cmd_vel)
    planted_yaw_g, whisper_yaw_g = _eff_planted_whisper_gates(env, h_cmd, cmd_vel)
    high_carve_g = high_carve_gate(h_cmd, cmd_vel)
    strafe_g = strafe_motion_gate(h_cmd, cmd_vel)
    carve_g = rolling_carve_gate(cmd_vel)
    low_carve_g = (carve_g - high_carve_g).clamp_min(0.0)
    step_g = torch.maximum(torch.maximum(elev_trot_g, 0.70 * strafe_g), 0.70 * whisper_yaw_g)

    flat_scale = torch.where(is_ramping, float(ramp_scale), 1.0)
    non_ramp = (~is_ramping).to(dtype=h_cmd.dtype)
    turn_boost = torch.maximum(
        (float(carve_boost) - 1.0) * low_carve_g,
        (float(planted_yaw_boost) - 1.0) * planted_yaw_g,
    )
    flat_scale = flat_scale * (1.0 + turn_boost * non_ramp)
    flat_scale = torch.where(is_still, torch.full_like(flat_scale, float(stand_boost)), flat_scale)
    flat_scale = flat_scale * (1.0 - (1.0 - float(yaw_scale)) * step_g)
    flat_scale = flat_scale * (1.0 - 0.45 * high_carve_g)
    hg = _flat_hyper_sprint_gate(env, height_command_name, vel_command_name, dtype=raw.dtype)
    flat_scale = flat_scale * (1.0 - 0.92 * hg)

    t_scale = _terrain_tier_scale(env, 1.0, smooth_slope_scale, uneven_scale, climb_scale=0.10).to(dtype=raw.dtype)
    is_bump = _bodyheight_terrain_mask(env, ("speed_bump",))
    t_scale = torch.where(is_bump, torch.full_like(t_scale, 0.85), t_scale)
    return raw * flat_scale * t_scale


def bodyheight_leg_symmetry_l2(
    env,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    lateral_std: float = 0.25,
    smooth_slope_scale: float = 0.45,
    uneven_scale: float = 0.45,
    max_penalty: float = 4.0,
) -> torch.Tensor:
    """Dual-mode non-diluted symmetry with always-on F/R thigh, calf & hip mean lock + firm carving symmetry.

    v0.4.3:
      - Adds signed F/R HIP mean symmetry (4.0 * fr_mean_hip_cost, relaxed smoothly on strafe) killing
        the 4.8-5.0 cm rear-wide hip trapezoid wedge!
      - Replaces the abrupt 0.25x carving symmetry drop with a smooth 0.80x floor so rolling curves
        stay planted & symmetric instead of chop-stepping at 55 rad/s^2.
      - Uses 3-tier terrain scaling (1.0 flat / 0.65 smooth slopes / 0.45 rough).
    """
    robot = env.scene["robot"]
    if not hasattr(env, "_bh_leg_ids_t"):
        ids = [robot.joint_names.index(n) for n in LEG_JOINTS]
        env._bh_leg_ids_t = torch.tensor(ids, dtype=torch.long, device=env.device)
    q = tensor(robot.data.joint_pos)[:, env._bh_leg_ids_t]
    fr, fl, rr, rl = q[:, 0:3], q[:, 3:6], q[:, 6:9], q[:, 9:12]
    # Exact 4-leg X-pose mirror: FR = -FL = -RR = +RL (summed over 3 leg joints, avoiding 3x mean dilution)
    # On steep slopes, keep L/R mirror symmetry firm (no crabbing) while relaxing F/R pitch lock for CoM shift!
    is_slope = _bodyheight_terrain_mask(env, BODYHEIGHT_SLOPE_TERRAINS)
    fr_slope_keep = torch.where(is_slope, 0.18, 1.0).to(dtype=q.dtype)
    lr_err = (fr + fl).square().sum(dim=1) + (rr + rl).square().sum(dim=1)
    fr_err = ((fr + rr).square().sum(dim=1) + (fl + rl).square().sum(dim=1)) * fr_slope_keep
    mirror_cost = 0.25 * lr_err + 0.25 * fr_err

    cmd_vel = env.command_manager.get_command(vel_command_name)
    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    elev_trot_g = elevated_trot_gate(h_cmd, cmd_vel)
    strafe_g = strafe_motion_gate(h_cmd, cmd_vel)
    carve_g = rolling_carve_gate(cmd_vel)

    q_ref = fk_reference_leg_pose(h_cmd)
    dq = q - q_ref
    d_fr, d_fl, d_rr, d_rl = dq[:, 0:3], dq[:, 3:6], dq[:, 6:9], dq[:, 9:12]
    diag_tc = 0.50 * (
        (d_fr[:, 1:3] - d_rl[:, 1:3]).square().sum(dim=1)
        + (d_fl[:, 1:3] - d_rr[:, 1:3]).square().sum(dim=1)
    )
    diag_hip_yaw = 0.50 * ((d_fr[:, 0] - d_rl[:, 0]).square() + (d_fl[:, 0] - d_rr[:, 0]).square())
    diag_hip_strafe = 0.50 * ((d_fr[:, 0] + d_rl[:, 0]).square() + (d_fl[:, 0] + d_rr[:, 0]).square())
    is_yaw_f = (cmd_vel[:, 2].abs() >= float(YAW_STALL_MIN_CMD_RAD_S)).to(dtype=h_cmd.dtype)
    strafe_hip_w = strafe_g * (1.0 - 0.55 * is_yaw_f)
    diag_hip = (1.0 - strafe_g) * diag_hip_yaw + strafe_hip_w * diag_hip_strafe
    diag_cost = diag_tc + diag_hip

    # Canonical signed Front-vs-Rear mean symmetry for thigh, calf AND hip:
    #   thigh/calf: fr_s = +fr, fl_s = -fl, rr_s = -rr, rl_s = +rl (0.0 identically during symmetric diagonal trot)
    #   hip:        s_FR = -fr, s_FL = +fl, s_RR = +rr, s_RL = -rl (0.0 identically on straight, still, carve & spot-yaw)
    front_mean_tc = 0.5 * (fr[:, 1:3] - fl[:, 1:3])
    rear_mean_tc = 0.5 * (rl[:, 1:3] - rr[:, 1:3])
    fr_mean_tc_cost = (front_mean_tc - rear_mean_tc).square().sum(dim=1) * fr_slope_keep

    front_mean_hip = 0.5 * (-fr[:, 0] + fl[:, 0])
    rear_mean_hip = 0.5 * (rr[:, 0] - rl[:, 0])
    fr_mean_hip_cost = (front_mean_hip - rear_mean_hip).square() * (1.0 - 0.70 * strafe_g) * fr_slope_keep

    hg = _flat_hyper_sprint_gate(env, height_command_name, vel_command_name, dtype=q.dtype)
    t_gate = _terrain_tier_scale(env, 1.0 - hg, smooth_slope_scale, uneven_scale, climb_scale=0.0).to(dtype=q.dtype)
    planted_yaw_g, whisper_yaw_g = _eff_planted_whisper_gates(env, h_cmd, cmd_vel)
    high_carve_g = high_carve_gate(h_cmd, cmd_vel)
    # Keep 80% mirror on low rolling curves & 75% on 0.08-0.25 m planted yaw; blend cleanly to diagonal on tall whisper-yaw/strafe
    carve_keep = 1.0 - 0.20 * carve_g - 0.30 * high_carve_g
    yaw_keep = 1.0 - 0.25 * planted_yaw_g
    step_blend = torch.maximum(torch.maximum(elev_trot_g, 0.85 * strafe_g), whisper_yaw_g)
    non_elev_cost = mirror_cost * carve_keep * yaw_keep
    cost = non_elev_cost * (1.0 - step_blend) + (2.0 * diag_cost) * step_blend + 2.0 * fr_mean_tc_cost + 4.0 * fr_mean_hip_cost
    return (cost * t_gate).clamp(max=float(max_penalty))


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
    is_free_pitch = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS) | _bodyheight_terrain_mask(env, BODYHEIGHT_SLOPE_TERRAINS)
    hg = _flat_hyper_sprint_gate(env, dtype=flat_cost.dtype)
    return torch.where(
        is_flat,
        flat_cost * (1.0 - 0.85 * hg),
        torch.where(is_free_pitch, torch.zeros_like(grav_xy_sq), grav_xy_sq * float(uneven_scale)),
    )


def bodyheight_excess_tilt_l2(
    env,
    max_pitch_deg: float = 24.0,
    max_roll_deg: float = 10.0,
    slope_max_pitch_deg: float = 40.0,
    climb_max_pitch_deg: float = 42.0,
    climb_max_roll_deg: float = 16.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terrain-adaptive roll/pitch guard protecting stability on flat/slopes/crossfall/stairs."""
    quat = tensor(env.scene[asset_cfg.name].data.root_quat_w)
    roll, pitch, _ = euler_xyz_from_quat(quat)
    roll = torch.atan2(torch.sin(roll), torch.cos(roll)).abs()
    pitch = torch.atan2(torch.sin(pitch), torch.cos(pitch)).abs()
    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    is_slope = _bodyheight_terrain_mask(env, BODYHEIGHT_SLOPE_TERRAINS)
    is_roll_wide = is_climb | is_slope | _bodyheight_terrain_mask(env, ("crossfall",))
    eff_max_p = torch.where(
        is_climb,
        math.radians(float(climb_max_pitch_deg)),
        torch.where(is_slope, math.radians(float(slope_max_pitch_deg)), math.radians(float(max_pitch_deg))),
    )
    eff_max_r = torch.where(is_roll_wide, math.radians(float(climb_max_roll_deg)), math.radians(float(max_roll_deg)))
    roll_ex = (roll - eff_max_r).clamp_min(0.0)
    pitch_ex = (pitch - eff_max_p).clamp_min(0.0)
    return (roll_ex.square() + pitch_ex.square()).clamp(max=2.0)


def bodyheight_standstill_drift_l2(
    env,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_penalty: float = 4.0,
) -> torch.Tensor:
    """Lock standstill wheel/body/leg micro-creep AND anchor planar xy center during pure in-place yaw spins."""
    robot = env.scene[asset_cfg.name]
    if not hasattr(env, "_bh_wheel_ids_t"):
        w_ids = [robot.joint_names.index(n) for n in ("fr_foot_joint", "fl_foot_joint", "rr_foot_joint", "rl_foot_joint")]
        env._bh_wheel_ids_t = torch.tensor(w_ids, dtype=torch.long, device=env.device)
    if not hasattr(env, "_bh_leg_ids_t"):
        l_ids = [robot.joint_names.index(n) for n in LEG_JOINTS]
        env._bh_leg_ids_t = torch.tensor(l_ids, dtype=torch.long, device=env.device)

    cmd_vel = env.command_manager.get_command(vel_command_name)
    cmd_lin = torch.linalg.vector_norm(cmd_vel[:, :2], dim=1)
    cmd_wz_abs = cmd_vel[:, 2].abs()
    is_still = (cmd_lin < 0.05) & (cmd_wz_abs < 0.05)
    is_pure_yaw = (cmd_lin < 0.05) & (cmd_wz_abs >= 0.25)

    steady_h = torch.ones_like(cmd_lin)
    if height_command_name in getattr(env.command_manager, "_terms", {}):
        h_term = env.command_manager.get_term(height_command_name)
        cmd_rate = getattr(h_term, "cmd_rate_mps", torch.zeros_like(cmd_lin))
        steady_h = torch.exp(-(cmd_rate / 0.05).square())

    lin_xy = tensor(robot.data.root_lin_vel_b)[:, :2].square().sum(dim=1)
    wz_sq = tensor(robot.data.root_ang_vel_b)[:, 2].square()
    # Use true physical wheel radius 0.10 m (prevents over-stiffening wheels vs leg micro-steps)
    wheel_vel_sq = (tensor(robot.data.joint_vel)[:, env._bh_wheel_ids_t] * float(THUNDER_WHEEL_RADIUS_M)).square().mean(dim=1)
    leg_vel_sq = tensor(robot.data.joint_vel)[:, env._bh_leg_ids_t].square().mean(dim=1)
    still_cost = (1.5 * lin_xy + 0.6 * wz_sq + 2.0 * wheel_vel_sq + 0.6 * steady_h * leg_vel_sq).clamp(max=float(max_penalty))
    split_m = _is_split_mu_mask(env, lin_xy.dtype)
    yaw_anchor_cost = (1.4 * (1.0 - 0.65 * split_m) * lin_xy).clamp(max=float(max_penalty))
    on_stairs = _bodyheight_terrain_mask(env, BODYHEIGHT_STAIR_TERRAINS)
    on_slope = _bodyheight_terrain_mask(env, BODYHEIGHT_SLOPE_TERRAINS)
    still_cost = torch.where(on_slope, still_cost * 1.80, still_cost).clamp(max=float(max_penalty) * 1.80)
    out = torch.where(is_still, still_cost, torch.where(is_pure_yaw, yaw_anchor_cost, torch.zeros_like(still_cost)))
    return torch.where(on_stairs, torch.zeros_like(out), out)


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
    asset_cfg: SceneEntityCfg | None = None,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    force_threshold: float = 10.0,
    lift_ban_height_m: float = 0.008,
    uneven_scale: float = 0.35,
    pure_yaw_allow_wheels: float = 2.0,
    standstill_scale: float = 3.5,
    carve_scale: float = 1.6,
    planted_yaw_lift_scale: float = 3.5,
    low_yaw_scale: float = 0.45,
    transient_scale: float = 2.5,
) -> torch.Tensor:
    """Pin all 4 wheels on straight, rolling curves & ALL-height planted spot-yaw; allow 2-wheel stepping ONLY on strafe.

    v0.4.4 distinguishes harmless <8 mm rigid-body contact flicker during smooth 4-wheel skid-steer
    (gentle 0.45x cost) from intentional >=8 mm leg lifting/stomping (3.5x penalty) across all heights.
    """
    forces = _contact_force_norm(env.scene.sensors[sensor_cfg.name].data, sensor_cfg.body_ids)
    unloaded = forces < float(force_threshold)
    airborne = unloaded.to(dtype=forces.dtype).sum(dim=1)

    cmd_vel = env.command_manager.get_command(vel_command_name)
    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    cmd_lin = torch.linalg.vector_norm(cmd_vel[:, :2], dim=1)
    elev_trot_g = elevated_trot_gate(h_cmd, cmd_vel)
    planted_yaw_g, whisper_yaw_g = _eff_planted_whisper_gates(env, h_cmd, cmd_vel)
    high_carve_g = high_carve_gate(h_cmd, cmd_vel)
    strafe_g = strafe_motion_gate(h_cmd, cmd_vel)
    carve_g = rolling_carve_gate(cmd_vel)
    low_carve_g = (carve_g - high_carve_g).clamp_min(0.0)
    # 0.08-0.26 m uniform floors: strictly 0 allowed air (100% cool 4-wheel planted glide!).
    # Split-mu seams (via _eff_planted_whisper_gates) & 0.30-0.52 m tall spot-yaw/strafe: allow 2 unloaded wheels (<=1.2 cm whisper skim).
    step_2_g = torch.maximum(elev_trot_g, whisper_yaw_g)
    diag_extra = (strafe_g - elev_trot_g).clamp_min(0.0)
    step_1_g = torch.maximum(diag_extra, high_carve_g) * (1.0 - step_2_g)
    allowed_air = (float(pure_yaw_allow_wheels) * step_2_g + 1.0 * step_1_g).clamp(max=2.0)
    eff_air = (airborne - allowed_air).clamp_min(0.0)

    # Crisp 3.5x standstill plant lock once decelerated below 0.5 m/s so robot freezes cleanly on stop
    is_still_cmd = (cmd_lin < 0.05) & (cmd_vel[:, 2].abs() < 0.05)
    v_xy = torch.linalg.vector_norm(tensor(env.scene["robot"].data.root_lin_vel_b)[:, :2], dim=1)
    still_mult = 1.0 + (float(standstill_scale) - 1.0) * torch.where(
        is_still_cmd, torch.exp(-(v_xy / 0.50).square()), torch.zeros_like(v_xy)
    )
    still_mult = still_mult * (1.0 + (float(carve_scale) - 1.0) * low_carve_g)
    # 2.5x anti-wheel-hop lock during non-stepping e-stop / gear-shift / reversal transients
    if float(transient_scale) > 1.0:
        try:
            v_term = env.command_manager.get_term(vel_command_name)
        except Exception:
            v_term = None
        t_timer = getattr(v_term, "transient_timer", None)
        if t_timer is not None:
            in_trans = (t_timer > 0.0) & (step_2_g < 0.15)
            still_mult = torch.where(in_trans, torch.maximum(still_mult, torch.full_like(still_mult, float(transient_scale))), still_mult)
    # Relax micro-unload flicker to 0.45x on planted skid-steer, BUT strictly ban physical >=8 mm wheel lifting on uniform 0.08-0.26 m!
    low_yaw_mult = 1.0 - (1.0 - float(low_yaw_scale)) * planted_yaw_g
    base_cost = eff_air * still_mult * low_yaw_mult
    # v0.5.1 anti-chatter: penalize high-frequency contact bounce (first_contact) strictly in planted all-4 modes (0.0 when glued!)
    sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = tensor(sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids].to(dtype=forces.dtype)
    planted_strict = (allowed_air < 0.05).to(dtype=forces.dtype) * (1.0 - 0.50 * planted_yaw_g)
    base_cost = base_cost + 1.8 * planted_strict * first_contact.sum(dim=1)

    if asset_cfg is not None:
        foot_b = _wheel_pos_body(env, asset_cfg)
        if foot_b is not None:
            wheel_z = foot_b[:, :, 2]
            grounded = ~unloaded
            z_gnd = torch.where(grounded, wheel_z, torch.full_like(wheel_z, 1.0e6)).amin(dim=1, keepdim=True)
            any_gnd = grounded.any(dim=1, keepdim=True)
            z_lift = torch.where(any_gnd, (wheel_z - z_gnd).clamp(min=0.0, max=0.15), torch.zeros_like(wheel_z))
            lifted_air = (unloaded & (z_lift > float(lift_ban_height_m))).to(dtype=forces.dtype).sum(dim=1)
            lift_ban_g = torch.maximum(planted_yaw_g, low_carve_g) * (1.0 - step_2_g)
            base_cost = base_cost + float(planted_yaw_lift_scale) * lift_ban_g * lifted_air
            # Tall (0.30-0.52 m) & split-mu escape whisper-skim ceiling: 0-12 mm is penalty-free, >12 mm high-kicking pays steeply!
            skim_ex = (z_lift - float(WHISPER_YAW_TARGET_LIFT_M)).clamp_min(0.0) / 0.018
            skim_pen = (0.5 * skim_ex + skim_ex.square()).sum(dim=1).clamp(max=6.0)
            skim_g = torch.maximum(whisper_yaw_g, 0.85 * high_carve_g) * (1.0 - elev_trot_g)
            base_cost = base_cost + 2.2 * skim_g * skim_pen

    is_flat = _bodyheight_terrain_mask(env, ("flat",))
    is_bump = _bodyheight_terrain_mask(env, ("speed_bump",))
    is_slope = _bodyheight_terrain_mask(env, BODYHEIGHT_SLOPE_TERRAINS)
    is_crossfall = _bodyheight_terrain_mask(env, ("crossfall",))
    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    climb_moving = is_climb & (~is_still_cmd)
    hg = _flat_hyper_sprint_gate(env, height_command_name, vel_command_name, dtype=base_cost.dtype)
    t_scale = torch.where(
        is_flat,
        1.0 - hg,
        torch.where(
            is_bump,
            0.85,
            torch.where(
                climb_moving,
                0.0,
                torch.where(is_slope, 0.55, torch.where(is_crossfall, 0.25, float(uneven_scale))),
            ),
        ),
    )
    return base_cost * t_scale


class BodyHeightWheelImpactForce(ManagerTermBase):
    """Load-adaptive acoustic floor-slap guard with slow weight EMA and tighter touchdown ceiling.

    Tracks static payload weight via a slow clamped EMA (immune to 20 ms stomp impulses so hard floor
    slams cannot inflate their own threshold) and enforces two distinct physical thresholds:
      - 245 N nominal steady-load threshold: silent 2-wheel diagonal support (~241 N) pays 0.0.
      - 185 N nominal touchdown threshold on first_contact: soft whisper touchdowns (~140-185 N) pay 0.0,
        while loud 300-567 N stomps trigger a steep quadratic acoustic penalty.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.weight_ema = torch.full((env.num_envs,), 482.0, device=env.device, dtype=torch.float32)

    def reset(self, env_ids=None):
        ids = env_indices(env_ids, self.weight_ema.shape[0], self.weight_ema.device)
        self.weight_ema[ids] = 482.0

    def __call__(
        self,
        env,
        sensor_cfg: SceneEntityCfg,
        vel_command_name: str = "base_velocity",
        height_command_name: str = "body_height",
        threshold_n: float = 245.0,
        touchdown_threshold_n: float = 185.0,
        strafe_touchdown_threshold_n: float = 265.0,
        strafe_scale: float = 0.45,
        scale_n: float = 85.0,
        smooth_slope_scale: float = 0.65,
        uneven_scale: float = 0.30,
        max_penalty: float = 14.0,
    ) -> torch.Tensor:
        sensor = env.scene.sensors[sensor_cfg.name]
        sensor_data = sensor.data
        peak = _contact_force_history_peak(sensor_data, sensor_cfg.body_ids)
        cur = _contact_force_norm(sensor_data, sensor_cfg.body_ids)
        cur_sum = cur.sum(dim=1).clamp(380.0, 760.0).to(dtype=self.weight_ema.dtype)
        self.weight_ema = 0.97 * self.weight_ema + 0.03 * cur_sum
        load_scale = (self.weight_ema / 482.0).clamp(0.88, 1.50).to(dtype=peak.dtype).unsqueeze(1)

        h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
        cmd_vel = env.command_manager.get_command(vel_command_name)
        strafe_g = strafe_motion_gate(h_cmd, cmd_vel).to(dtype=peak.dtype)
        hg = _flat_hyper_sprint_gate(env, height_command_name, vel_command_name, dtype=peak.dtype)
        eff_td_base = (
            float(touchdown_threshold_n)
            + (float(strafe_touchdown_threshold_n) - float(touchdown_threshold_n)) * strafe_g
        )
        eff_td_base = (eff_td_base + (750.0 - eff_td_base) * hg).unsqueeze(1)
        eff_st_base = (float(threshold_n) + (750.0 - float(threshold_n)) * hg).unsqueeze(1)

        first_contact = tensor(sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids] > 0.5
        steady_thresh = eff_st_base * load_scale
        td_thresh = eff_td_base * load_scale
        thresh = torch.where(first_contact, td_thresh, steady_thresh)
        td_weight = torch.where(first_contact, 1.50, 1.00).to(dtype=peak.dtype)

        excess = (peak - thresh).clamp_min(0.0) / max(float(scale_n), 1.0)
        cost = (td_weight * (0.35 * excess + excess.square())).sum(dim=1).clamp(max=float(max_penalty))
        mode_scale = (1.0 - (1.0 - float(strafe_scale)) * strafe_g) * (1.0 - 0.90 * hg)
        t_scale = _terrain_tier_scale(env, 1.0, smooth_slope_scale, uneven_scale, climb_scale=0.05).to(dtype=cost.dtype)
        return cost * mode_scale * t_scale


class BodyHeightTouchdownVelocity(_ThunderTouchdownVelocity):
    """Touchdown-velocity acoustic silencer: full 1.0x on flat/mild turning, 0.42x on strafe, 0.25x climb-up, 0.70x stairs-down."""

    def __call__(
        self,
        env,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        velocity_threshold: float = 0.05,
        vel_command_name: str = "base_velocity",
        height_command_name: str = "body_height",
        strafe_scale: float = 0.42,
        climb_step_scale: float = 0.25,
        stairs_down_terrain_scale: float = 0.70,
        stairs_down_scale: float = 1.0,
        max_penalty: float | None = 18.0,
    ) -> torch.Tensor:
        raw = super().__call__(
            env,
            asset_cfg=asset_cfg,
            sensor_cfg=sensor_cfg,
            velocity_threshold=velocity_threshold,
            stairs_down_scale=stairs_down_scale,
            max_penalty=max_penalty,
        )
        h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
        cmd_vel = env.command_manager.get_command(vel_command_name)
        strafe_g = strafe_motion_gate(h_cmd, cmd_vel).to(dtype=raw.dtype)
        hg = _flat_hyper_sprint_gate(env, height_command_name, vel_command_name, dtype=raw.dtype)
        mode_s = (1.0 - (1.0 - float(strafe_scale)) * strafe_g) * (1.0 - 0.92 * hg)
        is_step = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_STEP_TERRAINS)
        is_sd = _bodyheight_terrain_mask(env, BODYHEIGHT_STAIRS_DOWN_TERRAINS)
        t_s = torch.where(is_step, float(climb_step_scale), torch.where(is_sd, float(stairs_down_terrain_scale), 1.0))
        return raw * mode_s * t_s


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
        any_yaw_g = torch.maximum(planted_yaw_gate(h_cmd, cmd_vel), high_whisper_yaw_gate(h_cmd, cmd_vel))
        hg = _flat_hyper_sprint_gate(env, height_command_name, command_name, dtype=raw.dtype)
        raw = raw * (1.0 - (1.0 - float(low_yaw_scale)) * any_yaw_g) * (1.0 - 0.85 * hg)
    return raw


class BodyHeightPureYawTrotRhythm(ManagerTermBase):
    """Two-mode quiet gait coordinator: calm slow strafing + tall-stance whisper-soft 1.6 cm skim-unload.

    v0.4.4 physics-exact two-band silent turning:
      - 0.08-0.25 m spot-yaw (planted_yaw_gate): strictly 0.0 -> 100% 4-wheel planted silent gliding.
      - 0.29-0.52 m tall spot-yaw (high_whisper_yaw_gate): rewards gentle alternating diagonal weight
        unloading + ultra-low 1.6 cm skim lift with ZERO first_contact tap-dance bribery (crushes
        overshoot above 2.0 cm so wheels never lift 4-5 cm and slam back down).
      - Elevated lateral strafe (elevated_trot_gate): calm ~1.8 Hz (270 ms air), compact 1.8-2.8 cm lift.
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
        whisper_target_lift_m: float = WHISPER_YAW_TARGET_LIFT_M,
    ) -> torch.Tensor:
        cmd = env.command_manager.get_command(vel_command_name)
        h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
        cmd_mag = cmd[:, 2].abs()
        vy_mag = cmd[:, 1].abs()
        elev_trot_g = elevated_trot_gate(
            h_cmd,
            cmd,
            min_yaw_cmd=min_yaw_cmd,
            min_vy_cmd=STRAFE_STALL_MIN_CMD_MPS,
            max_yaw_lin_cmd=max_lin_cmd,
        )
        _, whisper_yaw_g = _eff_planted_whisper_gates(env, h_cmd, cmd, min_yaw_cmd=min_yaw_cmd)
        split_planted_g = planted_yaw_gate(h_cmd, cmd, min_yaw_cmd=min_yaw_cmd) * _is_split_mu_mask(env, h_cmd.dtype)
        active = (elev_trot_g > 0.0) | (whisper_yaw_g > 0.0)

        robot_data = env.scene[asset_cfg.name].data
        wz = tensor(robot_data.root_ang_vel_b)[:, 2]
        signed_wz = wz * torch.sign(cmd[:, 2])
        yaw_track = (signed_wz / cmd_mag.clamp_min(0.25)).clamp(0.0, 1.0)
        vy_act = tensor(robot_data.root_lin_vel_b)[:, 1]
        signed_vy = vy_act * torch.sign(cmd[:, 1])
        strafe_track = (signed_vy / vy_mag.clamp_min(0.20)).clamp(0.0, 1.0)
        strafe_track_q = 0.35 + 0.65 * strafe_track
        yaw_track_q = 0.35 + 0.65 * yaw_track

        sensor = env.scene.sensors[sensor_cfg.name]
        forces = _contact_force_norm(sensor.data, sensor_cfg.body_ids)
        grounded = forces > float(force_threshold)
        n_air = (~grounded).sum(dim=1)
        # Canonical WHEEL_CONTACTS order [0:FR, 1:FL, 2:RR, 3:RL]
        diag_a = grounded[:, 0] & grounded[:, 3] & (~grounded[:, 1]) & (~grounded[:, 2])
        diag_b = grounded[:, 1] & grounded[:, 2] & (~grounded[:, 0]) & (~grounded[:, 3])
        trot = diag_a | diag_b
        trot_f = trot.float()

        # Continuous alternating diagonal weight unloading (works even at 0 mm lift on smooth indoor floors!)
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

        strafe_target_lift = pure_yaw_target_lift_m(h_cmd, vy_mag * 2.0).clamp_min(0.016)
        foot_b = _wheel_pos_body(env, asset_cfg)
        if foot_b is not None:
            wheel_z = foot_b[:, :, 2]
            z_gnd = torch.where(grounded, wheel_z, torch.full_like(wheel_z, 1.0e6)).amin(dim=1, keepdim=True)
            z_lift = (wheel_z - z_gnd).clamp(min=0.0, max=0.10)

            # Calm compact strafe lift (1.8-2.8 cm)
            tl_s = strafe_target_lift.unsqueeze(1)
            ov_s = (z_lift - (tl_s + 0.006)).clamp_min(0.0)
            lift_norm_s = ((z_lift / tl_s).clamp(0.0, 1.0) - (ov_s / 0.020)).clamp(0.0, 1.0)
            la_s = 0.60 * (0.5 * (lift_norm_s[:, 1] + lift_norm_s[:, 2])) + 0.40 * torch.minimum(lift_norm_s[:, 1], lift_norm_s[:, 2])
            lb_s = 0.60 * (0.5 * (lift_norm_s[:, 0] + lift_norm_s[:, 3])) + 0.40 * torch.minimum(lift_norm_s[:, 0], lift_norm_s[:, 3])
            air_max_s = torch.where(~grounded, lift_norm_s, torch.zeros_like(lift_norm_s)).amax(dim=1)
            strafe_lift_score = torch.where(diag_a, la_s, torch.where(diag_b, lb_s, torch.where(n_air == 1, 0.45 * air_max_s, torch.zeros_like(trot_f))))

            # Ultra-low 1.6 cm whisper-skim lift for tall spot-yaw (overshoot >2.0 cm drops rapidly to 0!)
            tl_w = float(whisper_target_lift_m)
            ov_w = (z_lift - (tl_w + 0.004)).clamp_min(0.0)
            lift_norm_w = ((z_lift / max(tl_w, 1.0e-3)).clamp(0.0, 1.0) - (ov_w / 0.014)).clamp(0.0, 1.0)
            la_w = 0.60 * (0.5 * (lift_norm_w[:, 1] + lift_norm_w[:, 2])) + 0.40 * torch.minimum(lift_norm_w[:, 1], lift_norm_w[:, 2])
            lb_w = 0.60 * (0.5 * (lift_norm_w[:, 0] + lift_norm_w[:, 3])) + 0.40 * torch.minimum(lift_norm_w[:, 0], lift_norm_w[:, 3])
            air_max_w = torch.where(~grounded, lift_norm_w, torch.zeros_like(lift_norm_w)).amax(dim=1)
            whisper_lift_score = torch.where(diag_a, la_w, torch.where(diag_b, lb_w, torch.where(n_air == 1, 0.45 * air_max_w, torch.zeros_like(trot_f))))

            prev_peak = self.peak_lift
            self.peak_lift = torch.where(
                (~grounded) & (elev_trot_g > 0.0).unsqueeze(1),
                torch.maximum(self.peak_lift, lift_norm_s),
                torch.zeros_like(self.peak_lift),
            )
            td_lift_scale = 0.20 + 0.80 * torch.maximum(prev_peak, lift_norm_s)
        else:
            strafe_lift_score = torch.zeros_like(trot_f)
            whisper_lift_score = torch.zeros_like(trot_f)
            td_lift_scale = torch.ones_like(forces)

        first_contact = tensor(sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids].float()
        last_air = tensor(sensor.data.last_air_time)[:, sensor_cfg.body_ids]
        hw = max(float(air_time_half_width_s), 1.0e-3)
        beat = (1.0 - (last_air - float(target_air_time_s)).abs() / hw).clamp_min(0.0)
        rhythm_bonus = 1.1 * (beat * td_lift_scale * first_contact).sum(dim=1)

        upright = _upright_gate(env)
        strafe_total = (0.35 * unload_score + 0.25 * trot_f + 1.15 * strafe_lift_score + 0.65 * rhythm_bonus) * balance * strafe_track_q * upright
        # ZERO airborne lift / trot / first_contact bribe on tall spot-yaw -> pure smooth weight-transfer skim!
        tall_boost = 1.0 + 1.15 * ((h_cmd - 0.47) / 0.05).clamp(0.0, 1.0)
        whisper_total = (0.45 * tall_boost * unload_score + 0.30 * split_planted_g * (0.5 * unload_score + 0.5 * trot_f)) * balance * yaw_track_q * upright
        return elev_trot_g * strafe_total + whisper_yaw_g * whisper_total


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
        da_weight: float = 1.35,
        dq_weight: float = 0.35,
        vz_weight: float = 8.0,
        wxy_weight: float = 2.0,
        whisper_yaw_scale: float = 0.22,
        whisper_body_scale: float = 1.15,
        carve_scale: float = 0.75,
        high_carve_scale: float = 0.25,
        stand_scale: float = 0.85,
        straight_scale: float = 0.65,
        max_penalty: float = 16.0,
    ) -> torch.Tensor:
        robot = env.scene[asset_cfg.name]
        h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
        cmd_vel = env.command_manager.get_command(vel_command_name)
        smooth_t = _terrain_tier_scale(env, 1.0, 0.70, 0.25, climb_scale=0.0).to(dtype=h_cmd.dtype)
        split_m = _is_split_mu_mask(env, h_cmd.dtype)

        h_term = env.command_manager.get_term(height_command_name)
        cmd_rate = getattr(h_term, "cmd_rate_mps", torch.zeros_like(h_cmd))
        steady_h = torch.exp(-(cmd_rate / 0.06).square())

        # Anti-chatter regimes (max-blended, zero double-stacking):
        #   1) 0.08-0.26 m planted pure-wheel yaw (1.0x uniform; 0.25x leg-only on split-mu seam escape)
        #   2) 0.30-0.52 m tall whisper-soft yaw (0.22x leg motion, 0.85x chassis Z-bounce & roll/pitch!)
        #   3) Low/tall rolling curves (0.75x low planted / 0.25x tall smooth carve)
        #   4) Settled standstill (0.85x) & steady straight cruise (0.35x)
        planted_eff, whisper_eff = _eff_planted_whisper_gates(env, h_cmd, cmd_vel)
        planted_raw = planted_eff * smooth_t
        planted_leg_g = planted_raw
        whisper_raw = whisper_eff * smooth_t
        whisper_leg_g = float(whisper_yaw_scale) * whisper_raw
        whisper_body_g = float(whisper_body_scale) * whisper_raw
        carve_all = rolling_carve_gate(cmd_vel)
        high_carve_all = high_carve_gate(h_cmd, cmd_vel)
        low_carve_all = (carve_all - high_carve_all).clamp_min(0.0)
        carve_g = (float(carve_scale) * low_carve_all + float(high_carve_scale) * high_carve_all) * smooth_t
        cmd_speed = torch.linalg.vector_norm(cmd_vel[:, :2], dim=1) + 0.5 * cmd_vel[:, 2].abs()
        v_xy = torch.linalg.vector_norm(tensor(robot.data.root_lin_vel_b)[:, :2], dim=1)
        stand_g = (
            float(stand_scale)
            * (cmd_speed < 0.05).to(dtype=h_cmd.dtype)
            * torch.exp(-(v_xy / 0.30).square())
            * steady_h
            * _terrain_tier_scale(env, 1.0, 0.80, 0.30, climb_scale=0.0).to(dtype=h_cmd.dtype)
        )
        hg = _flat_hyper_sprint_gate(env, height_command_name, vel_command_name, dtype=h_cmd.dtype)
        is_bump = _bodyheight_terrain_mask(env, ("speed_bump",))
        straight_t = _terrain_tier_scale(env, 1.0, 0.65, 0.15, climb_scale=0.0).to(dtype=h_cmd.dtype)
        straight_t = torch.where(is_bump, torch.full_like(straight_t, 0.85), straight_t)
        straight_g = (
            float(straight_scale)
            * steady_straight_gate(cmd_vel)
            * (1.0 - hg)
            * steady_h
            * straight_t
        )
        common_g = torch.maximum(carve_g, torch.maximum(stand_g, straight_g))
        leg_gate = torch.maximum(torch.maximum(planted_leg_g, whisper_leg_g), common_g)
        body_gate = torch.maximum(torch.maximum(planted_raw, whisper_body_g), common_g)

        da_leg = env.action_manager.action[:, :12] - env.action_manager.prev_action[:, :12]
        da_leg_sq = da_leg.square().sum(dim=1)
        dq_leg_sq = tensor(robot.data.joint_vel)[:, asset_cfg.joint_ids].square().sum(dim=1)

        tracker = get_bodyheight_ground_tracker(env)
        h_actual, active_h = tracker.update(env)
        vz_ref = (cmd_rate + 2.0 * (h_cmd - h_actual)).clamp(-0.60, 0.60)
        vz_norm = tracker.normal_height_rate
        vz_sq = torch.where(active_h, (vz_norm - vz_ref).square(), torch.zeros_like(h_cmd))
        wxy_sq = tensor(robot.data.root_ang_vel_b)[:, :2].square().sum(dim=1)

        leg_raw = steady_h * (float(da_weight) * da_leg_sq + float(dq_weight) * dq_leg_sq)
        body_raw = steady_h * (float(vz_weight) * vz_sq) + float(wxy_weight) * wxy_sq
        return (leg_gate * leg_raw + body_gate * body_raw).clamp(max=float(max_penalty))


def bodyheight_low_yaw_wheel_drive_deficit_l2(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg | None = None,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    axis_signs: tuple[float, ...] = URDF_WHEEL_AXIS_SIGNS,
    side_signs: tuple[float, float, float, float] = (1.0, -1.0, 1.0, -1.0),
    ref_action: float = 3.2,
    carve_ref_action: float = 2.4,
    wrong_brake_weight: float = 0.25,
) -> torch.Tensor:
    """Symmetric differential wheel-drive guidance + grounded wrong-sign wheel braking guard across ALL heights & curves.

    v0.4.5 lowers ref_action from 4.5 (22.5 rad/s) to 3.2 (16.0 rad/s) curbing excess tire burnout while
    preserving full dry/rubber breakaway torque, boosts tall whisper guidance (0.35 -> 0.55), and penalizes
    grounded wheels applying wrong-sign braking torque opposite to commanded yaw (fixing 0.46 m diagonal braking).
    """
    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    cmd_vel = env.command_manager.get_command(vel_command_name)
    t_scale = _terrain_tier_scale(env, 1.0, 0.85, 0.50, climb_scale=0.0).to(dtype=h_cmd.dtype)
    planted_eff, whisper_eff = _eff_planted_whisper_gates(env, h_cmd, cmd_vel)
    planted_g = planted_eff * t_scale
    whisper_g = whisper_eff * t_scale
    carve_all = rolling_carve_gate(cmd_vel)
    high_carve_all = high_carve_gate(h_cmd, cmd_vel)
    low_carve_g = (carve_all - high_carve_all).clamp_min(0.0) * t_scale
    high_carve_g = high_carve_all * t_scale

    eff_wz = _effective_yaw_cmd(env, vel_command_name, height_command_name)
    robot_data = env.scene[asset_cfg.name].data
    act_wz = tensor(robot_data.root_ang_vel_b)[:, 2]
    wz_sign = torch.sign(eff_wz)
    progress = ((act_wz * wz_sign) / eff_wz.abs().clamp_min(0.25)).clamp(0.0, 1.0)
    deficit = 1.0 - progress

    act_wh = env.action_manager.action[:, 12:16]
    yaw_signs = act_wh.new_tensor(axis_signs) * act_wh.new_tensor(side_signs)
    dir_signs = yaw_signs * wz_sign.unsqueeze(1)
    # Per-wheel squared deficit forces ALL 4 wheels symmetrically above static friction on dry floors,
    # while backing off smoothly only on true wet spinout (>18 rad/s) so dry 0.08 m spot-yaw keeps full drive.
    dq_wh = tensor(robot_data.joint_vel)[:, asset_cfg.joint_ids]
    dq_dir = dq_wh * dir_signs
    slick_backoff = 1.0 - ((dq_dir.mean(dim=1) - 18.0) / 12.0).clamp(0.0, 0.75)
    wheel_frac = ((act_wh * dir_signs) / float(ref_action)).clamp(-1.0, 1.0)
    drive_deficit_sq = (1.0 - wheel_frac).square().mean(dim=1) * slick_backoff

    # Differential yaw drive on rolling curves (common-mode +vx/-vx cancels identically in mean across FR,FL,RR,RL)
    carve_diff = (act_wh * dir_signs).mean(dim=1)
    carve_frac = (carve_diff / float(carve_ref_action)).clamp(-1.0, 1.0)
    carve_deficit_sq = (1.0 - carve_frac).square()

    # Grounded wrong-sign braking guard (eliminates passive -1.7 Nm diagonal wheel braking during tall/planted spin)
    tau_wh = tensor(robot_data.applied_torque)[:, asset_cfg.joint_ids]
    if sensor_cfg is not None:
        gnd = (_contact_force_norm(env.scene.sensors[sensor_cfg.name].data, sensor_cfg.body_ids) > 10.0).to(dtype=tau_wh.dtype)
    else:
        gnd = torch.ones_like(tau_wh)
    wrong_brake = (((-tau_wh * dir_signs) - 0.5).clamp_min(0.0) / 3.0).square() * gnd
    brake_cost = float(wrong_brake_weight) * (planted_g + 0.65 * whisper_g) * wrong_brake.mean(dim=1).clamp(max=4.0)

    return (
        (planted_g + 0.55 * whisper_g) * deficit * drive_deficit_sq
        + (0.85 * low_carve_g + 0.45 * high_carve_g) * deficit * carve_deficit_sq
        + brake_cost
    )


def bodyheight_regen_bus_power_barrier_l2(
    env,
    asset_cfg: SceneEntityCfg,
    vel_command_name: str = "base_velocity",
    carve_scale: float = 0.15,
    total_threshold_w: float = 145.0,
    total_scale_w: float = 110.0,
    joint_threshold_w: float = 65.0,
    joint_scale_w: float = 50.0,
    stairs_down_total_threshold_w: float = 145.0,
    stairs_down_joint_threshold_w: float = 65.0,
    slope_total_threshold_w: float = BODYHEIGHT_SLOPE_REGEN_BUS_THRESHOLD_W,
    slope_joint_threshold_w: float = BODYHEIGHT_SLOPE_REGEN_JOINT_THRESHOLD_W,
    linear_knee: float = 0.5,
    max_penalty: float = 16.0,
    stairs_down_transient_scale: float = 2.20,
) -> torch.Tensor:
    """DC-bus regen barrier preserving 100% E-stop/drop protection while giving steep downhill & >3 m/s braking physical headroom."""
    raw = _thunder_regen_bus_power_barrier_l2(
        env,
        asset_cfg=asset_cfg,
        total_threshold_w=total_threshold_w,
        total_scale_w=total_scale_w,
        joint_threshold_w=joint_threshold_w,
        joint_scale_w=joint_scale_w,
        stairs_down_total_threshold_w=stairs_down_total_threshold_w,
        stairs_down_joint_threshold_w=stairs_down_joint_threshold_w,
        linear_knee=linear_knee,
        max_penalty=max_penalty,
        stairs_down_transient_scale=stairs_down_transient_scale,
    )
    is_slope = _bodyheight_terrain_mask(env, BODYHEIGHT_SLOPE_TERRAINS)
    if bool(is_slope.any()):
        raw_slope = _thunder_regen_bus_power_barrier_l2(
            env,
            asset_cfg=asset_cfg,
            total_threshold_w=slope_total_threshold_w,
            total_scale_w=max(float(total_scale_w), 180.0),
            joint_threshold_w=slope_joint_threshold_w,
            joint_scale_w=max(float(joint_scale_w), 90.0),
            stairs_down_total_threshold_w=slope_total_threshold_w,
            stairs_down_joint_threshold_w=slope_joint_threshold_w,
            linear_knee=linear_knee,
            max_penalty=max_penalty,
            stairs_down_transient_scale=1.25,
        )
        raw = torch.where(is_slope, raw_slope, raw)
    cmd_vel = env.command_manager.get_command(vel_command_name)
    carve_g = rolling_carve_gate(cmd_vel).to(dtype=raw.dtype)
    # High-speed braking headroom above 2.8 m/s + wheel-leg gallop landing absorption headroom above 3.6 m/s
    v_act = tensor(env.scene[asset_cfg.name].data.root_lin_vel_b)[:, 0].abs()
    hi_spd = ((v_act - 2.8) / 1.2).clamp(0.0, 1.0)
    spd_scale = 1.0 - 0.70 * hi_spd
    hg = _flat_hyper_sprint_gate(env, vel_command_name=vel_command_name, dtype=raw.dtype)
    return raw * (1.0 - (1.0 - float(carve_scale)) * carve_g) * spd_scale * (1.0 - 0.90 * hg)


def bodyheight_leg_action_rate_l2(env, climb_scale: float = 0.25, hyper_scale: float = 0.20, max_penalty: float = 20.0) -> torch.Tensor:
    """1st-order action-rate smoothness on the 12 leg joints only (relaxes on stairs/curbs & >3.6 m/s gallop)."""
    da = env.action_manager.action[:, :12] - env.action_manager.prev_action[:, :12]
    cost = da.square().sum(dim=1).clamp(max=float(max_penalty))
    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    hg = _flat_hyper_sprint_gate(env, dtype=cost.dtype)
    return torch.where(is_climb, cost * float(climb_scale), cost * (1.0 - (1.0 - float(hyper_scale)) * hg))


class BodyHeightLegActionSmoothness(ManagerTermBase):
    """2nd-order action-jerk smoothness (a_t - 2*a_{t-1} + a_{t-2})^2 on the 12 leg joints only."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.prev_prev_leg = torch.zeros((env.num_envs, 12), device=env.device, dtype=torch.float32)
        self.has_history = torch.zeros((env.num_envs,), device=env.device, dtype=torch.bool)

    def reset(self, env_ids=None):
        ids = env_indices(env_ids, self.prev_prev_leg.shape[0], self.prev_prev_leg.device)
        self.prev_prev_leg[ids] = 0.0
        self.has_history[ids] = False

    def __call__(self, env, climb_scale: float = 0.25, hyper_scale: float = 0.20, max_penalty: float = 50.0) -> torch.Tensor:
        a_cur = env.action_manager.action[:, :12]
        a_prev = env.action_manager.prev_action[:, :12]
        d2a = a_cur - 2.0 * a_prev + self.prev_prev_leg
        cost = torch.where(
            self.has_history,
            d2a.square().sum(dim=1).clamp(max=float(max_penalty)),
            torch.zeros(a_cur.shape[0], device=a_cur.device, dtype=a_cur.dtype),
        )
        self.prev_prev_leg = a_prev.detach().clone()
        self.has_history = torch.ones_like(self.has_history)
        is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
        hg = _flat_hyper_sprint_gate(env, dtype=cost.dtype)
        return torch.where(is_climb, cost * float(climb_scale), cost * (1.0 - (1.0 - float(hyper_scale)) * hg))


def bodyheight_joint_acc_l2(
    env,
    asset_cfg: SceneEntityCfg,
    climb_scale: float = 0.20,
    hyper_scale: float = 0.15,
    max_penalty: float = 2.0e5,
) -> torch.Tensor:
    """Terrain-aware leg joint acceleration smoothness (1.0x flat/mild uneven, 0.20x climb, 0.15x >3.6 m/s gallop)."""
    acc = tensor(env.scene[asset_cfg.name].data.joint_acc)[:, asset_cfg.joint_ids]
    cost = acc.square().sum(dim=1).clamp(max=float(max_penalty))
    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    hg = _flat_hyper_sprint_gate(env, dtype=cost.dtype)
    return torch.where(is_climb, cost * float(climb_scale), cost * (1.0 - (1.0 - float(hyper_scale)) * hg))


def bodyheight_leg_torques_l2(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    flat_straight_scale: float = 3.8,
    sprint_straight_scale: float = 1.2,
    turn_yaw_scale: float = 0.55,
    slope_scale: float = 0.15,
    climb_scale: float = 0.20,
    uneven_scale: float = 0.60,
    lateral_std: float = 0.35,
    hyper_scale: float = 0.15,
    copper_w_per_nm2: float = RS04_COPPER_W_PER_NM2,
    max_watts: float = 1500.0,
) -> torch.Tensor:
    """True RS04 I^2*R leg copper loss [W] across ALL 12 leg joints (hips + thighs + calves).

    v0.5.3b preserves full 3.8x copper discipline on flat standstill & steady cruise (0-2.4 m/s,
    keeping -48%..-53% power drop at 0.34/0.46 m), while smoothly tapering to 1.2x during high-speed
    sprints (>2.4 m/s) or brisk acceleration transients and relaxing to 0.15x on steep slopes.
    """
    robot_data = env.scene[asset_cfg.name].data
    tau = tensor(robot_data.applied_torque)[:, asset_cfg.joint_ids]
    p_cu_w = (float(copper_w_per_nm2) * tau.square().sum(dim=1)).clamp(max=float(max_watts))

    cmd = env.command_manager.get_command(command_name)
    lat_sq = cmd[:, 1].square() + (0.5 * cmd[:, 2]).square()
    straight_g = torch.exp(-lat_sq / (max(float(lateral_std), 1.0e-3) ** 2)).to(dtype=p_cu_w.dtype)

    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    any_yaw_g = torch.maximum(planted_yaw_gate(h_cmd, cmd), high_whisper_yaw_gate(h_cmd, cmd)).to(dtype=p_cu_w.dtype)
    strafe_g = strafe_motion_gate(h_cmd, cmd).to(dtype=p_cu_w.dtype)
    active_turn_g = torch.maximum(any_yaw_g, strafe_g)

    sprint_g = high_speed_sprint_gate(cmd).to(dtype=p_cu_w.dtype)
    act_vx = tensor(robot_data.root_lin_vel_b)[:, 0]
    accel_g = (((cmd[:, 0] - act_vx).abs() - 0.50) / 0.70).clamp(0.0, 1.0).to(dtype=p_cu_w.dtype)
    fast_rel = torch.maximum(sprint_g, accel_g)
    eff_straight_scale = float(flat_straight_scale) + (float(sprint_straight_scale) - float(flat_straight_scale)) * fast_rel

    flat_mode = (1.0 + (eff_straight_scale - 1.0) * straight_g) * (
        1.0 - (1.0 - float(turn_yaw_scale)) * active_turn_g
    )
    hg = _flat_hyper_sprint_gate(env, height_command_name, command_name, dtype=p_cu_w.dtype)
    flat_scale = flat_mode * (1.0 - (1.0 - float(hyper_scale)) * hg)

    is_flat = _bodyheight_terrain_mask(env, ("flat",))
    is_bump = _bodyheight_terrain_mask(env, ("speed_bump",))
    is_slope = _bodyheight_terrain_mask(env, BODYHEIGHT_SLOPE_TERRAINS)
    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    scale = torch.where(
        is_flat,
        flat_scale,
        torch.where(
            is_bump,
            torch.full_like(flat_scale, 1.0),
            torch.where(
                is_climb,
                torch.full_like(flat_scale, float(climb_scale)),
                torch.where(is_slope, torch.full_like(flat_scale, float(slope_scale)), float(uneven_scale)),
            ),
        ),
    )
    return p_cu_w * scale


def bodyheight_joint_power(
    env,
    asset_cfg: SceneEntityCfg,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    neg_power_scale: float = 2.0,
    slope_scale: float = 0.20,
    climb_scale: float = 0.18,
    hyper_scale: float = 0.15,
) -> torch.Tensor:
    """Asymmetric leg mechanical power preserving ultra-low cruise power <=3.6 m/s while releasing slopes, climbs & gallop."""
    raw = _thunder_asymmetric_joint_power(env, asset_cfg=asset_cfg, neg_power_scale=neg_power_scale)
    is_slope = _bodyheight_terrain_mask(env, BODYHEIGHT_SLOPE_TERRAINS)
    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    hg = _flat_hyper_sprint_gate(env, height_command_name, vel_command_name, dtype=raw.dtype)
    scale = torch.where(
        is_climb,
        float(climb_scale),
        torch.where(is_slope, float(slope_scale), 1.0 - (1.0 - float(hyper_scale)) * hg),
    )
    return raw * scale


def bodyheight_leg_torque_barrier_l2(
    env,
    asset_cfg: SceneEntityCfg,
    torque_threshold_nm: float = BODYHEIGHT_LEG_TORQUE_BARRIER_NM,
    climb_torque_threshold_nm: float = BODYHEIGHT_CLIMB_LEG_TORQUE_BARRIER_NM,
    hyper_torque_threshold_nm: float = BODYHEIGHT_HYPER_LEG_TORQUE_BARRIER_NM,
    scale_nm: float = BODYHEIGHT_LEG_TORQUE_BARRIER_SCALE_NM,
    max_penalty: float = 16.0,
) -> torch.Tensor:
    """Soft RS04 torque ceiling: 75 Nm flat/uneven, 90 Nm climbs & steep slopes, 105 Nm >3.6 m/s wheel-leg gallop headroom."""
    tau = tensor(env.scene[asset_cfg.name].data.applied_torque)[:, asset_cfg.joint_ids]
    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    is_slope = _bodyheight_terrain_mask(env, BODYHEIGHT_SLOPE_TERRAINS)
    hg = _flat_hyper_sprint_gate(env, dtype=tau.dtype)
    flat_thresh = float(torque_threshold_nm) + (float(hyper_torque_threshold_nm) - float(torque_threshold_nm)) * hg
    thresh = torch.where(is_climb | is_slope, float(climb_torque_threshold_nm), flat_thresh).unsqueeze(1)
    excess = (tau.abs() - thresh).clamp_min(0.0) / max(float(scale_nm), 1.0)
    return (excess.square().sum(dim=1) * (1.0 - 0.70 * hg)).clamp(max=float(max_penalty))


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
    t_scale = _terrain_tier_scale(env, 1.0, 0.85, 0.50, climb_scale=0.0).to(dtype=h_cmd.dtype)
    gate = planted_yaw_gate(h_cmd, cmd_vel) * t_scale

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
    low_yaw_scale: float = 0.22,
    carve_scale: float = 0.25,
    slope_scale: float = 0.10,
    sprint_scale: float = 0.12,
    thermal_barrier_nm: float = WHEEL_RS02_THERMAL_BARRIER_NM,
    thermal_scale_nm: float = WHEEL_RS02_THERMAL_SCALE_NM,
    thermal_weight: float = 120.0,
) -> torch.Tensor:
    """Wheel torque L2 + RS02 thermal barrier; releases uphill slope traction & 0->4.2 m/s launches."""
    robot_data = env.scene[asset_cfg.name].data
    tau = tensor(robot_data.applied_torque)[:, asset_cfg.joint_ids]
    raw = tau.square().sum(dim=1)
    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    cmd_vel = env.command_manager.get_command(vel_command_name)
    any_yaw_g = torch.maximum(planted_yaw_gate(h_cmd, cmd_vel), high_whisper_yaw_gate(h_cmd, cmd_vel))
    carve_g = rolling_carve_gate(cmd_vel)
    sprint_g = high_speed_sprint_gate(cmd_vel)
    act_vx = tensor(robot_data.root_lin_vel_b)[:, 0]
    accel_g = (((cmd_vel[:, 0] - act_vx).abs() - 0.35) / 0.55).clamp(0.0, 1.0)
    fast_g = torch.maximum(sprint_g, accel_g)
    is_slope = _bodyheight_terrain_mask(env, BODYHEIGHT_SLOPE_TERRAINS)
    scale = (
        (1.0 - (1.0 - float(low_yaw_scale)) * any_yaw_g)
        * (1.0 - (1.0 - float(carve_scale)) * carve_g)
        * (1.0 - (1.0 - float(sprint_scale)) * fast_g)
        * torch.where(is_slope, float(slope_scale), 1.0)
    )
    # Soft RS02 thermal barrier: 11.5 Nm flat/uneven, 14.5 Nm on steep slopes (within 17 Nm peak so +30/35 deg uphill never walls off)
    eff_th_nm = torch.where(is_slope, 14.5, float(thermal_barrier_nm)).unsqueeze(1)
    th_ex = ((tau.abs() - eff_th_nm).clamp_min(0.0) / max(float(thermal_scale_nm), 1.0e-3)).square().sum(dim=1)
    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    hg = _flat_hyper_sprint_gate(env, height_command_name, vel_command_name, dtype=tau.dtype)
    th_scale = torch.where(is_climb | is_slope, 0.15, 1.0 - 0.85 * torch.maximum(accel_g, hg))
    return raw * scale + float(thermal_weight) * th_scale * th_ex.clamp(max=16.0)


def bodyheight_wheel_power(
    env,
    asset_cfg: SceneEntityCfg,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    neg_power_scale: float = 1.8,
    low_yaw_scale: float = 0.35,
    carve_scale: float = 0.25,
    slope_pos_scale: float = 0.15,
    slope_neg_scale: float = 0.22,
    sprint_pos_scale: float = 0.15,
) -> torch.Tensor:
    """Asymmetric wheel mechanical power: releases uphill/downhill slopes AND crisp 0->4.2 m/s launches."""
    data = env.scene[asset_cfg.name].data
    tau = tensor(data.applied_torque)[:, asset_cfg.joint_ids]
    vel = tensor(data.joint_vel)[:, asset_cfg.joint_ids]
    p = tau * vel
    h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
    cmd_vel = env.command_manager.get_command(vel_command_name)
    is_slope = _bodyheight_terrain_mask(env, BODYHEIGHT_SLOPE_TERRAINS)
    sprint_g = high_speed_sprint_gate(cmd_vel)
    act_vx = tensor(data.root_lin_vel_b)[:, 0]
    accel_g = (((cmd_vel[:, 0] - act_vx).abs() - 0.35) / 0.55).clamp(0.0, 1.0)
    fast_g = torch.maximum(sprint_g, accel_g)
    pos_rel = (1.0 - (1.0 - float(sprint_pos_scale)) * fast_g) * torch.where(is_slope, float(slope_pos_scale), 1.0)
    neg_rel = torch.where(is_slope, float(slope_neg_scale), float(neg_power_scale))
    raw = pos_rel * p.clamp_min(0.0).sum(dim=1) + neg_rel * (-p).clamp_min(0.0).sum(dim=1)
    any_yaw_g = torch.maximum(planted_yaw_gate(h_cmd, cmd_vel), high_whisper_yaw_gate(h_cmd, cmd_vel))
    carve_g = rolling_carve_gate(cmd_vel)
    scale = (1.0 - (1.0 - float(low_yaw_scale)) * any_yaw_g) * (1.0 - (1.0 - float(carve_scale)) * carve_g)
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
    planted_yaw_scale: float = 0.35,
    whisper_yaw_scale: float = 0.65,
    force_threshold: float = 10.0,
    max_penalty: float = 16.0,
) -> torch.Tensor:
    """Coulomb-aware anti-slip guard active on straight cruise AND spot-yaw (eliminating 18 rad/s diagonal burnout).

    v0.4.5 keeps 0.35x on 0.08-0.26 m planted yaw (with Coulomb-optimal 0.20 + 0.55*|wz| deadband so
    normal 0.35-0.70 m/s skid-steer pays 0.0 while 1.5+ m/s single-wheel burnouts are trimmed cleanly)
    and 0.50x on 0.30-0.52 m whisper-skim yaw (0.20 + 0.30*|wz| deadband).
    """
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
    eff_wz_abs = _effective_yaw_cmd(env, command_name, height_command_name).abs()
    planted_g = torch.zeros_like(eff_wz_abs)
    whisper_g = torch.zeros_like(eff_wz_abs)
    if height_command_name in getattr(env.command_manager, "_terms", {}):
        h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
        planted_g = planted_yaw_gate(h_cmd, cmd_vel)
        whisper_g = high_whisper_yaw_gate(h_cmd, cmd_vel)
    slip_slope = 0.55 * (1.0 - whisper_g) + 0.30 * whisper_g
    eff_deadband = (float(deadband) + slip_slope * eff_wz_abs).unsqueeze(1)
    slip = ((rim_vel_x - hub_vel_x).abs() - eff_deadband).clamp_min(0.0)
    sensor_data = env.scene.sensors[sensor_cfg.name].data
    forces = _contact_force_norm(sensor_data, sensor_cfg.body_ids)
    # v0.5.1 anti-chatter: keep slip active across <60 ms micro-unloads so 13 Hz micro-hopping cannot dodge wet slip penalty!
    cur_air = getattr(sensor_data, "current_air_time", None)
    if cur_air is not None:
        air_t = tensor(cur_air)[:, sensor_cfg.body_ids]
        grounded = ((forces > float(force_threshold)) | (air_t < 0.06)).to(dtype=slip.dtype)
    else:
        grounded = (forces > float(force_threshold)).to(dtype=slip.dtype)
    cost = (slip.square() * grounded).sum(dim=1).clamp(max=float(max_penalty))
    cmd_wz_abs = cmd_vel[:, 2].abs()
    base_gate = 0.25 + 0.75 * torch.exp(-(cmd_wz_abs / 0.50).square())
    carve_g = rolling_carve_gate(cmd_vel)
    base_gate = base_gate * (1.0 - 0.75 * carve_g)
    any_yaw_g = (planted_g + whisper_g).clamp(0.0, 1.0)
    yaw_target_scale = float(planted_yaw_scale) * planted_g + float(whisper_yaw_scale) * whisper_g
    eff_gate = base_gate * (1.0 - any_yaw_g) + yaw_target_scale
    is_slope = _bodyheight_terrain_mask(env, BODYHEIGHT_SLOPE_TERRAINS)
    hg = _flat_hyper_sprint_gate(env, height_command_name, command_name, dtype=cost.dtype)
    eff_gate = torch.where(is_slope, eff_gate * 0.35, eff_gate * (1.0 - 0.70 * hg))
    return cost * eff_gate


def bodyheight_yaw_stall_penalty_l2(
    env,
    command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    min_yaw_cmd: float = YAW_STALL_MIN_CMD_RAD_S,
    target_ratio: float = YAW_STALL_TARGET_PROGRESS_RATIO,
    low_yaw_scale: float = 0.85,
    grace_steps: int = 25,
) -> torch.Tensor:
    """Break zero-yaw freeze against height-capped physical yaw target; boost >0.47 m to keep 0.52 m spot-yaw unlocked."""
    cmd_wz = _effective_yaw_cmd(env, command_name, height_command_name)
    act_wz = tensor(env.scene["robot"].data.root_ang_vel_b)[:, 2]
    cost = omni_stall_deficit_sq(cmd_wz, act_wz, min_cmd=min_yaw_cmd, target_ratio=target_ratio)
    if height_command_name in getattr(env.command_manager, "_terms", {}):
        h_cmd = env.command_manager.get_command(height_command_name)[:, 0]
        cmd_vel = env.command_manager.get_command(command_name)
        planted_yaw_g = planted_yaw_gate(h_cmd, cmd_vel)
        tall_boost = 1.0 + 0.25 * ((h_cmd - 0.47) / 0.05).clamp(0.0, 1.0)
        cost = cost * (1.0 - (1.0 - float(low_yaw_scale)) * planted_yaw_g) * tall_boost
    past_grace = env.episode_length_buf >= int(grace_steps)
    try:
        v_term = env.command_manager.get_term(command_name)
        t_timer = getattr(v_term, "transient_timer", None)
        if t_timer is not None:
            past_grace = past_grace & (t_timer <= 0.55)
    except Exception:
        pass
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
    try:
        v_term = env.command_manager.get_term(command_name)
        t_timer = getattr(v_term, "transient_timer", None)
        if t_timer is not None:
            past_grace = past_grace & (t_timer <= 0.55)
    except Exception:
        pass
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


def bodyheight_sprint_slope_progress_bonus(
    env,
    command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    min_slope_vx_cmd: float = 0.35,
) -> torch.Tensor:
    """Bidirectional speed-accuracy reward across slopes, mid-speed cruise (0.8-2.4 m/s, eliminating launch deadzone), & sprints."""
    cmd_vel = env.command_manager.get_command(command_name)
    cmd_vx = cmd_vel[:, 0]
    act_vx = tensor(env.scene["robot"].data.root_lin_vel_b)[:, 0]
    is_slope = _bodyheight_terrain_mask(env, BODYHEIGHT_SLOPE_TERRAINS)
    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    slope_gate = (is_slope & (cmd_vx.abs() >= float(min_slope_vx_cmd))).to(dtype=cmd_vx.dtype)
    sprint_gate = high_speed_sprint_gate(cmd_vel)
    vy_clean = 1.0 - ((cmd_vel[:, 1].abs() - 0.15) / 0.25).clamp(0.0, 1.0)
    cruise_gate = (
        0.65
        * ((cmd_vx.abs() - 0.70) / 0.45).clamp(0.0, 1.0)
        * vy_clean
        * (~is_climb).to(dtype=cmd_vx.dtype)
    )
    gate = torch.maximum(torch.maximum(slope_gate, sprint_gate), cruise_gate)
    cmd_abs = cmd_vx.abs().clamp_min(float(min_slope_vx_cmd))
    signed_prog = act_vx * torch.sign(cmd_vx)
    base_prog = (signed_prog / cmd_abs).clamp(0.0, 1.0)
    # On slopes, taper bonus above 1.12x commanded speed so downhill runaway never farms full progress reward
    overspeed_frac = ((signed_prog - 1.12 * cmd_abs) / cmd_abs).clamp(0.0, 1.0)
    slope_prog = (base_prog * (1.0 - 0.65 * overspeed_frac)).clamp(0.0, 1.0)
    progress = torch.where(is_slope, slope_prog, base_prog)
    hg = _flat_hyper_sprint_gate(env, height_command_name, command_name, dtype=cmd_vx.dtype)
    super_roll = ((act_vx - 4.10) / (cmd_vx - 4.10).clamp_min(0.50)).clamp(0.0, 1.0)
    return (gate * progress + 1.80 * hg * super_roll) * _upright_gate(env)


def bodyheight_sprint_slope_stall_l2(
    env,
    command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    min_slope_vx_cmd: float = 0.35,
    target_ratio: float = 0.85,
    slope_target_ratio: float = 0.88,
    hyper_target_ratio: float = 0.92,
    slope_ref_action: float = 7.5,
    slope_drive_weight: float = 1.80,
    downhill_overspeed_weight: float = 1.40,
    grace_steps: int = 35,
) -> torch.Tensor:
    """Bidirectional velocity guard breaking 1.5-2.5 m/s launch deadzones, sprint under-speed, uphill stalls & downhill runaway."""
    cmd_vel = env.command_manager.get_command(command_name)
    cmd_vx = cmd_vel[:, 0]
    robot_data = env.scene["robot"].data
    act_vx = tensor(robot_data.root_lin_vel_b)[:, 0]
    is_slope = _bodyheight_terrain_mask(env, BODYHEIGHT_SLOPE_TERRAINS)
    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    slope_gate = (is_slope & (cmd_vx.abs() >= float(min_slope_vx_cmd))).to(dtype=cmd_vx.dtype)
    sprint_gate = high_speed_sprint_gate(cmd_vel)
    vy_clean = 1.0 - ((cmd_vel[:, 1].abs() - 0.15) / 0.25).clamp(0.0, 1.0)
    cruise_gate = (
        0.65
        * ((cmd_vx.abs() - 0.70) / 0.45).clamp(0.0, 1.0)
        * vy_clean
        * (~is_climb).to(dtype=cmd_vx.dtype)
    )
    hg = _flat_hyper_sprint_gate(env, height_command_name, command_name, dtype=cmd_vx.dtype)
    gate = torch.maximum(torch.maximum(slope_gate, sprint_gate), cruise_gate)

    cmd_abs = cmd_vx.abs()
    active = cmd_abs >= float(min_slope_vx_cmd)
    signed_prog = act_vx * torch.sign(cmd_vx)
    base_ratio = torch.where(is_slope, float(slope_target_ratio), float(target_ratio))
    eff_ratio = base_ratio + (float(hyper_target_ratio) - base_ratio) * hg
    target = (eff_ratio * cmd_abs).clamp_min(1.0e-4)
    deficit = ((target - signed_prog) / target).clamp(0.0, 2.0)
    stall_cost = torch.where(active, deficit.square(), torch.zeros_like(deficit))

    # Downhill overspeed braking guard: penalizes gravity runaway >1.12x commanded speed on slopes
    over_hi = (1.12 * cmd_abs).clamp_min(1.0e-4)
    overspeed = ((signed_prog - over_hi) / cmd_abs.clamp_min(float(min_slope_vx_cmd))).clamp(0.0, 1.5)
    overspeed_cost = torch.where(active, overspeed.square(), torch.zeros_like(overspeed))

    # Gravity-aware uphill wheel-drive feedforward ONLY when fighting gravity uphill (grav_x_b * sign(cmd_vx) < -0.05)
    grav_x_b = tensor(robot_data.projected_gravity_b)[:, 0]
    fighting_grav = ((grav_x_b * torch.sign(cmd_vx)) < -0.05).to(dtype=cmd_vx.dtype)
    act_wh = env.action_manager.action[:, 12:16]
    fwd_signs = act_wh.new_tensor(URDF_WHEEL_AXIS_SIGNS) * torch.sign(cmd_vx).unsqueeze(1)
    slope_prog = (signed_prog / cmd_abs.clamp_min(float(min_slope_vx_cmd))).clamp(0.0, 1.0)
    slope_lag = ((0.85 - slope_prog) / 0.85).clamp(0.0, 1.0)
    wh_frac = ((act_wh * fwd_signs) / float(slope_ref_action)).clamp(-1.0, 1.0)
    slope_drive_def = (1.0 - wh_frac).square().mean(dim=1)
    total_cost = (
        gate * stall_cost
        + float(downhill_overspeed_weight) * slope_gate * overspeed_cost
        + float(slope_drive_weight) * slope_gate * fighting_grav * slope_lag * slope_drive_def
    )

    past_grace = env.episode_length_buf >= int(grace_steps)
    try:
        v_term = env.command_manager.get_term(command_name)
        t_timer = getattr(v_term, "transient_timer", None)
        if t_timer is not None:
            past_grace = past_grace & (t_timer <= 0.35)
    except Exception:
        pass
    return torch.where(past_grace, total_cost, torch.zeros_like(total_cost))


def bodyheight_hyper_sprint_stride_bonus(
    env,
    asset_cfg: SceneEntityCfg,
    wheel_asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    vel_command_name: str = "base_velocity",
    height_command_name: str = "body_height",
    axis_signs: tuple[float, ...] = URDF_WHEEL_AXIS_SIGNS,
    force_threshold: float = 10.0,
    target_air_time_s: float = 0.16,
    air_time_half_width_s: float = 0.10,
) -> torch.Tensor:
    """Zero-deadzone physics-exact wheel-leg propulsion bridge breaking the 4.21 m/s 48V pure-rolling ceiling.

    Strictly 0.0 for all cmd_vx <= 3.60 m/s, h <= 0.24 m, or non-flat terrain. Rewards:
      1) Continuous rhythmic weight unloading (bounding OR diagonal contrast, non-zero gradient from 0 mm lift!)
      2) Exact rigid-body-corrected stance backward leg push-off (-foot_rel_vx * load) & swing recovery (+foot_rel_vx * (1-load))
      3) Crisp 0.06-0.26 s swing-phase touchdown beats
    Does NOT force high rim speed during stance so wheels can freely drop into the 15-35 rad/s max-torque band (170 N/wheel).
    """
    del axis_signs, force_threshold
    hg = _flat_hyper_sprint_gate(env, height_command_name, vel_command_name)
    robot_data = env.scene[asset_cfg.name].data
    cmd_vx = env.command_manager.get_command(vel_command_name)[:, 0]
    act_vx = tensor(robot_data.root_lin_vel_b)[:, 0]

    speed_gate = ((act_vx - 1.80) / 1.50).clamp(0.0, 1.0)
    speed_deficit = ((cmd_vx - act_vx) / 1.80).clamp(0.0, 1.0)

    # Zero-deadzone continuous load contrast (supports bounding AND rotary gallop / diagonal skating equally!)
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = _contact_force_norm(sensor.data, sensor_cfg.body_ids)
    load = (forces / float(PURE_YAW_UNLOAD_REF_FORCE_N)).clamp(0.0, 1.0)
    bound_contrast = (0.5 * (load[:, 0] + load[:, 1]) - 0.5 * (load[:, 2] + load[:, 3])).abs()
    diag_contrast = (0.5 * (load[:, 0] + load[:, 3]) - 0.5 * (load[:, 1] + load[:, 2])).abs()
    unload_contrast = torch.maximum(bound_contrast, diag_contrast)

    # Exact Jacobian leg sweep velocity in body frame (rigid-body omega x r subtracted -> zero pitch-flapping cheat!)
    body_ids = getattr(wheel_asset_cfg, "body_ids", None)
    pos_b = _wheel_pos_body(env, wheel_asset_cfg) if body_ids is not None else None
    if pos_b is not None and getattr(robot_data, "body_lin_vel_w", None) is not None:
        wheel_vel_w = tensor(robot_data.body_lin_vel_w)[:, body_ids, :]
        root_vel_w = tensor(robot_data.root_lin_vel_w)[:, None, :]
        root_q = tensor(robot_data.root_quat_w)[:, None, :].expand(-1, wheel_vel_w.shape[1], -1)
        rel_vel_b = quat_apply_inverse(root_q.reshape(-1, 4), (wheel_vel_w - root_vel_w).reshape(-1, 3)).reshape(
            wheel_vel_w.shape
        )
        omega_b = tensor(robot_data.root_ang_vel_b)[:, None, :].expand_as(pos_b)
        leg_vel_b = rel_vel_b - torch.cross(omega_b, pos_b, dim=-1)
        foot_rel_vx = leg_vel_b[:, :, 0]
        stance_push = (load * (-foot_rel_vx).clamp(0.0, 3.5) / 2.0).clamp(0.0, 1.0).mean(dim=1)
        swing_rec = ((1.0 - load) * foot_rel_vx.clamp(0.0, 3.5) / 2.0).clamp(0.0, 1.0).mean(dim=1)
        stroke_score = 0.65 * stance_push + 0.35 * swing_rec
    else:
        dq_legs = tensor(robot_data.joint_vel)[:, asset_cfg.joint_ids]
        stroke_score = (dq_legs[:, (1, 4, 7, 10)].abs().mean(dim=1) / 4.5).clamp(0.0, 1.0)

    first_contact = tensor(sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids].to(dtype=hg.dtype)
    last_air = tensor(sensor.data.last_air_time)[:, sensor_cfg.body_ids]
    hw = max(float(air_time_half_width_s), 1.0e-3)
    stride_beat = (1.0 - (last_air - float(target_air_time_s)).abs() / hw).clamp(0.0, 1.0)
    td_bonus = (stride_beat * first_contact).sum(dim=1).clamp(max=2.0)

    return (
        hg
        * _upright_gate(env)
        * speed_gate
        * (0.50 * speed_deficit * unload_contrast + 0.85 * speed_deficit * stroke_score + 0.70 * td_bonus)
    )


def bodyheight_undesired_contacts(
    env,
    sensor_cfg: SceneEntityCfg,
    flat_threshold: float = UNDESIRED_FLAT_THRESHOLD_N,
    uneven_threshold: float = UNDESIRED_UNEVEN_THRESHOLD_N,
    climb_threshold: float = UNDESIRED_CLIMB_THRESHOLD_N,
    force_scale: float = 60.0,
    max_total_penalty: float = 6.0,
) -> torch.Tensor:
    """Terrain-adaptive non-wheel contact penalty (8 N flat, 15 N mild uneven, 25 N stairs/curbs/boxes)."""
    peak = _contact_force_history_peak(env.scene.sensors[sensor_cfg.name].data, sensor_cfg.body_ids)
    is_flat = _bodyheight_terrain_mask(env, ("flat",))
    is_climb = _bodyheight_terrain_mask(env, BODYHEIGHT_CLIMB_TERRAINS)
    thresh = torch.where(
        is_flat,
        float(flat_threshold),
        torch.where(is_climb, float(climb_threshold), float(uneven_threshold)),
    ).unsqueeze(1)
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
