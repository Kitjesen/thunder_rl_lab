"""Reward, active-zone detection, and climb-aware rolling terms for Thunder V5 high-platform climbing."""
from __future__ import annotations

import torch
from isaaclab.managers import SceneEntityCfg

from thunder_lab3.assets.contract import POSE_CONTACT_HEIGHT
from thunder_lab3.tasks.climb.config import (
    CLIMB_ACTIVE_ZONE_DZ_M,
    CLIMB_ACTIVE_ZONE_REBOUND_SCALE,
    CLIMB_ACTIVE_ZONE_SCAN_REAR_X_M,
    CLIMB_ACTIVE_ZONE_SCAN_X_M,
    CLIMB_ACTIVE_ZONE_SCAN_Y_M,
    CLIMB_ACTIVE_ZONE_SPAN_M,
    CLIMB_AIRBORNE_BACK_DEADBAND_MPS,
    CLIMB_AIRBORNE_BACK_SCALE,
    CLIMB_AIRBORNE_DOWN_DEADBAND_MPS,
    CLIMB_AIRBORNE_DOWN_SCALE,
    CLIMB_AIRBORNE_LEG_VEL_DEADBAND_RAD_S,
    CLIMB_AIRBORNE_LEG_VEL_SCALE,
    CLIMB_BAD_ORIENTATION_LIMIT_RAD,
    CLIMB_CONTACT_PHASE_DZ_M,
    CLIMB_DESCENT_VZ_SCALE,
    CLIMB_FLAT_OR_SUMMIT_SYMMETRY_LAT_STD,
    CLIMB_FLAT_SUMMIT_LEG_VEL_SCALE,
    CLIMB_FLAT_SUMMIT_POSTURE_SCALE,
    CLIMB_FRONT_FWD_POSTURE_DEADBAND_RAD,
    CLIMB_FRONT_SYNC_DEADBAND_RAD,
    CLIMB_FRONT_SYNC_MIN_DZ_M,
    CLIMB_HEADING_DEADBAND_RAD,
    CLIMB_HEIGHT_PROGRESS_REF_M,
    CLIMB_HEIGHT_RANGE_M,
    CLIMB_HEIGHT_TOLERANCE_M,
    CLIMB_HIP_ASCENT_SCALE,
    CLIMB_JOINT_VEL_DEADBAND_RAD_S,
    CLIMB_LATERAL_DODGE_DEADBAND_MPS,
    CLIMB_LEG_NO_LOAD_VEL_RAD_S,
    CLIMB_LEG_STALL_TORQUE_NM,
    CLIMB_MAX_ASCENT_VZ_MPS,
    CLIMB_MAX_DESCENT_VZ_MPS,
    CLIMB_NOSE_BOXES_B,
    CLIMB_NOSE_TIP_X_M,
    CLIMB_NOSE_WALL_DECEL_MPS2,
    CLIMB_NOSE_WALL_DISENGAGE_GAP_M,
    CLIMB_NOSE_WALL_MAX_PENALTY,
    CLIMB_NOSE_WALL_RESPONSE_TIME_S,
    CLIMB_NOSE_WALL_SAFE_MARGIN_M,
    CLIMB_NOSE_WALL_SCALE_M,
    CLIMB_NOSE_WALL_WHEEL_FORCE_THRESHOLD_N,
    CLIMB_NOSE_WALL_WHEEL_TOL_M,
    CLIMB_ON_SUMMIT_HEIGHT_STD,
    CLIMB_ON_SUMMIT_REAR_DEADBAND_RAD,
    CLIMB_ON_SUMMIT_REAR_STD,
    CLIMB_ON_SUMMIT_TILT_STD,
    CLIMB_ON_SUMMIT_YAW_STD,
    CLIMB_OVER_PITCH_DEADBAND_RAD,
    CLIMB_OVER_PITCH_L1_SCALE,
    CLIMB_POSTURE_L2_SCALE,
    CLIMB_RAW_ACTION_DEADBAND,
    CLIMB_RAW_ACTION_MAX_EXCESS,
    CLIMB_REAR_SYNC_SCALE,
    CLIMB_REAR_TRAILING_ASCENT_SCALE,
    CLIMB_REAR_TRAILING_DEADBAND_RAD,
    CLIMB_REAR_TRAILING_L1_SCALE,
    CLIMB_REBOUND_DEADBAND_MPS,
    CLIMB_REBOUND_L1_WEIGHT,
    CLIMB_REBOUND_L2_WEIGHT,
    CLIMB_STAND_STILL_POSTURE_SCALE,
    CLIMB_SUMMIT_AIRBORNE_DECAY_S,
    CLIMB_SUMMIT_AIRBORNE_GRACE_S,
    CLIMB_SUMMIT_AIRBORNE_MIN_SCALE,
    CLIMB_SUMMIT_BASE_IMPACT_DEADBAND_N,
    CLIMB_SUMMIT_BASE_IMPACT_DECAY_N,
    CLIMB_SUMMIT_BASE_IMPACT_MIN_SCALE,
    CLIMB_SUMMIT_CLEARANCE_M,
    CLIMB_SUMMIT_HEIGHT_BONUS_SLOPE,
    CLIMB_SUMMIT_HEIGHT_VEL_FLOOR,
    CLIMB_SUMMIT_LEG_IMPACT_DEADBAND_N,
    CLIMB_SUMMIT_LEG_IMPACT_DECAY_N,
    CLIMB_SUMMIT_LEG_IMPACT_MIN_SCALE,
    CLIMB_SUMMIT_PAUSE_DECAY_S,
    CLIMB_SUMMIT_PAUSE_GRACE_S,
    CLIMB_SUMMIT_PAUSE_MAX_DZ_M,
    CLIMB_SUMMIT_PAUSE_MAX_VX_MPS,
    CLIMB_SUMMIT_PAUSE_MAX_VZ_MPS,
    CLIMB_SUMMIT_PAUSE_MIN_SCALE,
    CLIMB_SUMMIT_RECOIL_DECAY_M,
    CLIMB_SUMMIT_RECOIL_MIN_SCALE,
    CLIMB_SUMMIT_RECOIL_VEL_DEADBAND_MPS,
    CLIMB_SUMMIT_SUCCESS_MIN_UPRIGHT,
    CLIMB_SUMMIT_YAW_DEADBAND_RAD,
    CLIMB_SUMMIT_YAW_DECAY_RAD,
    CLIMB_SUMMIT_YAW_MIN_SCALE,
    CLIMB_TALL_WALL_REBOUND_DEADBAND_MPS,
    CLIMB_TALL_WALL_REBOUND_SCALE,
    CLIMB_TALL_WALL_RECOIL_DECAY_M,
    CLIMB_TALL_WALL_RECOIL_MIN_SCALE,
    CLIMB_TALL_WALL_THRESHOLD_M,
    CLIMB_TARGET_HEIGHT_M,
    CLIMB_TORQUE_SATURATION_SOFT_RATIO,
    CLIMB_TRACK_LIN_STD,
    CLIMB_WALL_STALL_MIN_DZ_M,
    CLIMB_WALL_STALL_MIN_VX_MPS,
    CLIMB_WALL_STALL_TOP_MARGIN_M,
    CLIMB_WALL_STALL_VZ_SCALE,
    CLIMB_WHEEL_CONTACT_THRESHOLD_N,
    CLIMB_WHEEL_EFFORT_LIMIT_NM,
    CLIMB_WHEEL_HEIGHT_SYNC_DEADBAND_M,
    CLIMB_WHEEL_HEIGHT_SYNC_REAR_SCALE,
    CLIMB_WHEEL_LEAD_L1_SCALE,
    CLIMB_WHEEL_LEAD_MARGIN_M,
    CLIMB_WHEEL_LEAD_MAX_DZ_M,
    CLIMB_WHEEL_LEAD_MIN_CMD_VX_MPS,
    CLIMB_WHEEL_LEAD_REAR_PITCH_GX,
    CLIMB_WHEEL_RADIUS_M,
    CLIMB_YAW_RATE_DEADBAND_RAD_S,
    climb_level_height_m,
    commanded_frame_speeds_w,
    compute_absolute_height_progress,
    compute_active_climb_zone,
    compute_anti_dodge_lin_vel_exp,
    compute_climb_airborne_misbehavior,
    compute_climb_bilateral_leg_sync_l2,
    compute_climb_heading_error_l2,
    compute_climb_joint_vel_excess_l2,
    compute_climb_lateral_dodge_l2,
    compute_climb_over_pitch_penalty,
    compute_climb_raw_action_excess_l2,
    compute_climb_rebound_l2,
    compute_climb_torque_saturation_l2,
    compute_climb_vertical_vel_excess_l2,
    compute_climb_wall_stall,
    compute_climb_wheel_height_sync_l2,
    compute_climb_yaw_rate_error_l2,
    compute_front_wheel_lead_l2,
    compute_nose_wall_closing_penalty,
    compute_on_summit_clean,
    compute_phased_contact_force_excess_l1,
    compute_rear_leg_trailing_l2,
    compute_summit_success_pulse,
    detect_front_wheel_wall_touch,
    wrap_angle_pi,
)
from thunder_lab3.tasks.thunder.mdp.privileged import tensor
from thunder_lab3.tasks.thunder.mdp.terms import hip_deviation_l1

_CLIMB_SUB_TERRAINS = ("box_ring_up", "stepped_high_platform")
_HEIGHT_SENSOR_CFG = SceneEntityCfg("height_scanner")


def _build_climb_tile_lookup(env) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache per-row wall heights and per-column climb-tile masks."""
    cache = getattr(env, "_thunder_climb_lookup", None)
    if cache is not None:
        return cache

    terrain = env.scene.terrain
    gen_cfg = terrain.cfg.terrain_generator
    num_rows = int(gen_cfg.num_rows)
    num_cols = int(gen_cfg.num_cols)
    row_heights = torch.tensor(
        [climb_level_height_m(r, num_rows, CLIMB_HEIGHT_RANGE_M) for r in range(num_rows)],
        dtype=torch.float32,
        device=env.device,
    )

    sub_terrains = gen_cfg.sub_terrains
    names = list(sub_terrains.keys())
    props = torch.tensor([float(sub_terrains[k].proportion) for k in names], dtype=torch.float64)
    props = props / torch.clamp(props.sum(), min=1.0e-9)
    cum = torch.cumsum(props, dim=0)
    col_is_climb = torch.zeros(num_cols, dtype=torch.bool, device=env.device)
    for col in range(num_cols):
        edge = (col + 0.5) / float(num_cols)
        sub_idx = int(torch.searchsorted(cum, torch.tensor(edge, dtype=torch.float64)).item())
        sub_idx = min(sub_idx, len(names) - 1)
        col_is_climb[col] = names[sub_idx] in _CLIMB_SUB_TERRAINS

    cache = (row_heights, col_is_climb)
    env._thunder_climb_lookup = cache
    return cache


def _belly_crop_indices(
    env,
    sensor,
    x_range: tuple[float, float] = (-0.20, 0.20),
    y_range: tuple[float, float] = (-0.15, 0.15),
) -> torch.Tensor:
    if x_range == (-0.20, 0.20) and y_range == (-0.15, 0.15):
        crop_idx = getattr(env, "_thunder_climb_height_crop_idx", None)
        if crop_idx is not None:
            return crop_idx
    starts = tensor(sensor.ray_starts)
    if starts.ndim == 3:
        starts = starts[0]
    tol = max(1.0e-6, float(getattr(sensor.cfg.pattern_cfg, "resolution", 0.0)) * 1.0e-5)
    crop_mask = (
        (starts[:, 0] >= float(x_range[0]) - tol)
        & (starts[:, 0] <= float(x_range[1]) + tol)
        & (starts[:, 1] >= float(y_range[0]) - tol)
        & (starts[:, 1] <= float(y_range[1]) + tol)
    )
    crop_idx = torch.nonzero(crop_mask, as_tuple=False).reshape(-1)
    if crop_idx.numel() == 0:
        raise ValueError("Climb ground height crop contains no scanner rays")
    if x_range == (-0.20, 0.20) and y_range == (-0.15, 0.15):
        env._thunder_climb_height_crop_idx = crop_idx
    return crop_idx


def _t_ver(t: torch.Tensor) -> int:
    """Return tensor version counter, or -1 for inference tensors (which lack _version)."""
    return -1 if t.is_inference() else int(t._version)


def _compute_climb_step_state(env, robot_name: str = "robot", sensor_name: str = "height_scanner") -> dict:
    """Compute and cache shared per-step climb masks/heights, auto-invalidating on tensor mutation."""
    robot = env.scene[robot_name]
    sensor = env.scene[sensor_name]
    terrain = env.scene.terrain
    root_pos_w = tensor(robot.data.root_pos_w)
    hits_w = tensor(sensor.data.ray_hits_w)
    levels = terrain.terrain_levels
    types = terrain.terrain_types
    step = getattr(env, "common_step_counter", None)
    sig = (
        step,
        root_pos_w.data_ptr(),
        _t_ver(root_pos_w),
        root_pos_w.shape,
        hits_w.data_ptr(),
        _t_ver(hits_w),
        hits_w.shape,
        levels.data_ptr(),
        _t_ver(levels),
        types.data_ptr(),
        _t_ver(types),
        robot_name,
        sensor_name,
    )
    cache = getattr(env, "_thunder_climb_step_cache", None)
    if cache is not None and cache.get("sig") == sig:
        return cache

    row_heights, col_is_climb = _build_climb_tile_lookup(env)
    lvl_idx = levels.long().clamp(0, len(row_heights) - 1)
    typ_idx = types.long().clamp(0, len(col_is_climb) - 1)
    is_heading_locked = col_is_climb[typ_idx]
    heights = row_heights[lvl_idx]
    target_h = torch.where(is_heading_locked, heights, torch.zeros_like(heights))
    is_climb = target_h > 0.05

    crop_idx = _belly_crop_indices(env, sensor)
    hits_z_all = hits_w[..., 2]
    crop_hits_z = hits_z_all[:, crop_idx]
    origin_z = env.scene.env_origins[:, 2]
    threshold_z = (origin_z + target_h - 0.04).unsqueeze(1)
    crop_finite = torch.isfinite(crop_hits_z)
    crop_cnt = crop_finite.sum(dim=1)
    ground_z = torch.where(crop_finite, crop_hits_z, 0.0).sum(dim=1) / crop_cnt.clamp_min(1).to(crop_hits_z.dtype)
    belly_valid_cnt = crop_cnt >= max(1, (crop_idx.numel() + 1) // 2)
    belly_on_summit = (crop_finite & (crop_hits_z >= threshold_z)).float().mean(dim=1) >= 0.75

    root_z = root_pos_w[:, 2]
    on_summit = is_climb & belly_on_summit & (root_z >= origin_z + target_h + float(CLIMB_SUMMIT_CLEARANCE_M))
    dz = root_z - (origin_z + float(POSE_CONTACT_HEIGHT))

    near_idx = getattr(env, "_thunder_climb_near_ray_idx", None)
    if near_idx is None:
        starts = tensor(sensor.ray_starts)
        if starts.ndim == 3:
            starts = starts[0]
        near_mask = (
            (starts[:, 0] >= -float(CLIMB_ACTIVE_ZONE_SCAN_REAR_X_M) - 1.0e-5)
            & (starts[:, 0] <= float(CLIMB_ACTIVE_ZONE_SCAN_X_M) + 1.0e-5)
            & (torch.abs(starts[:, 1]) <= float(CLIMB_ACTIVE_ZONE_SCAN_Y_M) + 1.0e-5)
        )
        near_idx = torch.nonzero(near_mask, as_tuple=False).reshape(-1)
        env._thunder_climb_near_ray_idx = near_idx

    scan_near = hits_z_all[:, near_idx] if near_idx.numel() > 0 else hits_z_all
    finite_near = torch.isfinite(scan_near)
    high_vals = torch.where(finite_near, scan_near, -1.0e4)
    low_vals = torch.where(finite_near, scan_near, 1.0e4)
    span = torch.clamp(high_vals.max(dim=1).values - low_vals.min(dim=1).values, min=0.0)
    span = torch.where(finite_near.any(dim=1), span, torch.zeros_like(span))
    active_climb_zone = compute_active_climb_zone(is_climb, on_summit, dz, span)

    cache = {
        "sig": sig,
        "target_h": target_h,
        "is_climb": is_climb,
        "is_heading_locked": is_heading_locked,
        "root_z": root_z,
        "origin_z": origin_z,
        "dz": dz,
        "belly_on_summit": belly_on_summit,
        "on_summit": on_summit,
        "active_climb_zone": active_climb_zone,
        "belly_ground_z": ground_z,
        "belly_valid": belly_valid_cnt & torch.isfinite(root_z),
    }
    env._thunder_climb_step_cache = cache
    return cache


def _contact_peak_all(env, sensor_name: str) -> torch.Tensor:
    """Compute per-body peak normal contact force over history once per step and cache across terms."""
    hist = tensor(env.scene[sensor_name].data.net_normal_forces_w_history)
    step = getattr(env, "common_step_counter", None)
    sig = (step, sensor_name, hist.data_ptr(), _t_ver(hist), hist.shape)
    cache = getattr(env, "_thunder_climb_contact_peak_cache", None)
    if cache is not None and cache[0] == sig:
        return cache[1]
    peak_all = torch.linalg.norm(hist, dim=-1).amax(dim=1)
    env._thunder_climb_contact_peak_cache = (sig, peak_all)
    return peak_all


def _cmd_frame_speeds(env, robot_name: str, command_name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute world velocity projections onto commanded heading once per step."""
    robot = env.scene[robot_name]
    lin_vel_w = tensor(robot.data.root_lin_vel_w)
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    cmd = env.command_manager.get_term(command_name)
    desired_yaw = cmd.desired_yaw
    step = getattr(env, "common_step_counter", None)
    sig = (
        step,
        robot_name,
        command_name,
        lin_vel_w.data_ptr(),
        _t_ver(lin_vel_w),
        cmd_xy.data_ptr(),
        _t_ver(cmd_xy),
        cmd_xy.shape,
        desired_yaw.data_ptr(),
        _t_ver(desired_yaw),
    )
    cache = getattr(env, "_thunder_climb_cmd_speeds_cache", None)
    if cache is not None and cache[0] == sig:
        return cache[1]
    out = commanded_frame_speeds_w(lin_vel_w, cmd_xy, desired_yaw)
    env._thunder_climb_cmd_speeds_cache = (sig, out)
    return out


def env_target_climb_height(env) -> torch.Tensor:
    """Return per-env target wall height ``H`` in meters (``0.0`` on flat tiles)."""
    return _compute_climb_step_state(env)["target_h"]


def env_is_heading_locked(env) -> torch.Tensor:
    """Return True on platform tiles where uncommanded sideways or backward dodging is blocked."""
    return _compute_climb_step_state(env)["is_heading_locked"]


def _belly_on_summit(env, target_h: torch.Tensor, sensor_cfg=None) -> torch.Tensor:
    """Require belly rays to rest on top of the ``target_h`` deck so 10-22 cm walls never fire in the pit."""
    if sensor_cfg is None or sensor_cfg.name == _HEIGHT_SENSOR_CFG.name:
        return _compute_climb_step_state(env)["belly_on_summit"]
    sensor = env.scene[sensor_cfg.name]
    crop_idx = _belly_crop_indices(env, sensor)
    hits_z = tensor(sensor.data.ray_hits_w)[:, crop_idx, 2]
    threshold_z = (env.scene.env_origins[:, 2] + target_h - 0.04).unsqueeze(1)
    hits_on_deck = torch.isfinite(hits_z) & (hits_z >= threshold_z)
    return hits_on_deck.float().mean(dim=1) >= 0.75


def _root_dz_and_summit(
    env, asset_cfg=None, sensor_cfg=None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    sensor_name = sensor_cfg.name if sensor_cfg is not None else _HEIGHT_SENSOR_CFG.name
    st = _compute_climb_step_state(env, robot_name=robot_name, sensor_name=sensor_name)
    return st["target_h"], st["is_climb"], st["dz"], st["on_summit"], st["belly_on_summit"]


def _active_climb_zone_mask(env, asset_cfg=None, sensor_cfg=None) -> torch.Tensor:
    """Detect envs actively near a vertical platform wall or lifting up it."""
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    sensor_name = sensor_cfg.name if sensor_cfg is not None else _HEIGHT_SENSOR_CFG.name
    return _compute_climb_step_state(env, robot_name=robot_name, sensor_name=sensor_name)["active_climb_zone"]


def _idx_t(env, ids, device: torch.device):
    """Cache Python list/sequence indices as CUDA LongTensors to prevent per-step H2D index copies."""
    if isinstance(ids, (slice, torch.Tensor)):
        return ids
    cache = getattr(env, "_thunder_climb_idx_cache", None)
    if cache is None:
        cache = {}
        env._thunder_climb_idx_cache = cache
    key = (tuple(ids), device)
    t = cache.get(key)
    if t is None:
        t = torch.tensor(list(ids), dtype=torch.long, device=device)
        cache[key] = t
    return t


def _anti_dodge_vel_exp(
    env, command_name: str, std: float, asset_cfg, flat_std: float | None = None
) -> torch.Tensor:
    """Compute and cache anti-dodge linear velocity tracking exp across terms per step."""
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    robot = env.scene[robot_name]
    cmd = env.command_manager.get_term(command_name)
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    lin_vel_b = tensor(robot.data.root_lin_vel_b)
    lin_vel_w = tensor(robot.data.root_lin_vel_w)
    st = _compute_climb_step_state(env, robot_name=robot_name)
    step = getattr(env, "common_step_counter", None)
    flat_std_key = float(flat_std) if flat_std is not None else None
    sig = (
        step,
        robot_name,
        command_name,
        float(std),
        flat_std_key,
        lin_vel_b.data_ptr(),
        _t_ver(lin_vel_b),
        lin_vel_w.data_ptr(),
        _t_ver(lin_vel_w),
        cmd_xy.data_ptr(),
        _t_ver(cmd_xy),
        cmd_xy.shape,
        cmd.desired_yaw.data_ptr(),
        _t_ver(cmd.desired_yaw),
        st["sig"],
    )
    cache = getattr(env, "_thunder_climb_vel_exp_cache", None)
    if cache is not None and cache[0] == sig:
        return cache[1]
    val = compute_anti_dodge_lin_vel_exp(
        lin_vel_b=lin_vel_b,
        lin_vel_w=lin_vel_w,
        cmd_xy=cmd_xy,
        desired_yaw=cmd.desired_yaw,
        is_heading_locked=st["is_heading_locked"],
        std=std,
        in_climb_zone=st["active_climb_zone"],
        flat_std=flat_std,
    )
    env._thunder_climb_vel_exp_cache = (sig, val)
    return val


def _summit_velocity_gate(
    env,
    command_name: str = "base_velocity",
    std: float = CLIMB_TRACK_LIN_STD,
    asset_cfg=None,
) -> torch.Tensor:
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    _, _, cmd_speed = _cmd_frame_speeds(env, asset_cfg.name if asset_cfg is not None else "robot", command_name)
    vel_track = _anti_dodge_vel_exp(env, command_name, std, asset_cfg)
    return torch.where(cmd_speed > 0.10, vel_track, 1.0)


def track_lin_vel_xy_anti_dodge(
    env, std: float, command_name: str, asset_cfg, flat_std: float | None = None
) -> torch.Tensor:
    """World-heading-aligned velocity tracking on climb tiles, with optional sharper flat/summit std."""
    return _anti_dodge_vel_exp(env, command_name, std, asset_cfg, flat_std=flat_std)


def climb_height_progress(
    env,
    command_name: str = "base_velocity",
    asset_cfg=None,
    ref_m: float = CLIMB_HEIGHT_PROGRESS_REF_M,
    summit_vel_floor: float = CLIMB_SUMMIT_HEIGHT_VEL_FLOOR,
) -> torch.Tensor:
    """Convex pre-summit height progress blocking wall-leaning farming + velocity-gated summit hold."""
    target_h, is_climb, dz, on_summit, _ = _root_dz_and_summit(env, asset_cfg=asset_cfg)
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    upright = (-tensor(env.scene[robot_name].data.projected_gravity_b)[:, 2]) > 0.0
    vel_gate = _summit_velocity_gate(env, command_name=command_name, asset_cfg=asset_cfg)
    return compute_absolute_height_progress(
        dz=dz,
        target_h=target_h,
        is_climb=is_climb,
        upright=upright,
        ref_m=ref_m,
        on_summit=on_summit,
        vel_gate=vel_gate,
        summit_vel_floor=summit_vel_floor,
    )


def climb_summit_success(
    env,
    command_name: str = "base_velocity",
    asset_cfg=None,
    base_sensor_cfg=None,
    leg_sensor_cfg=None,
    height_bonus_slope: float = CLIMB_SUMMIT_HEIGHT_BONUS_SLOPE,
    tall_wall_threshold_m: float = CLIMB_TALL_WALL_THRESHOLD_M,
    tall_recoil_decay_m: float = CLIMB_TALL_WALL_RECOIL_DECAY_M,
    tall_recoil_min_scale: float = CLIMB_TALL_WALL_RECOIL_MIN_SCALE,
    pause_max_dz_m: float = CLIMB_SUMMIT_PAUSE_MAX_DZ_M,
    pause_max_vx_mps: float = CLIMB_SUMMIT_PAUSE_MAX_VX_MPS,
    pause_max_vz_mps: float = CLIMB_SUMMIT_PAUSE_MAX_VZ_MPS,
    pause_grace_s: float = CLIMB_SUMMIT_PAUSE_GRACE_S,
    pause_decay_s: float = CLIMB_SUMMIT_PAUSE_DECAY_S,
    pause_min_scale: float = CLIMB_SUMMIT_PAUSE_MIN_SCALE,
    yaw_deadband_rad: float = CLIMB_SUMMIT_YAW_DEADBAND_RAD,
    yaw_decay_rad: float = CLIMB_SUMMIT_YAW_DECAY_RAD,
    yaw_min_scale: float = CLIMB_SUMMIT_YAW_MIN_SCALE,
    base_impact_deadband_n: float = CLIMB_SUMMIT_BASE_IMPACT_DEADBAND_N,
    base_impact_decay_n: float = CLIMB_SUMMIT_BASE_IMPACT_DECAY_N,
    base_impact_min_scale: float = CLIMB_SUMMIT_BASE_IMPACT_MIN_SCALE,
    leg_impact_deadband_n: float = CLIMB_SUMMIT_LEG_IMPACT_DEADBAND_N,
    leg_impact_decay_n: float = CLIMB_SUMMIT_LEG_IMPACT_DECAY_N,
    leg_impact_min_scale: float = CLIMB_SUMMIT_LEG_IMPACT_MIN_SCALE,
    wheel_sensor_cfg=None,
    wheel_contact_threshold_n: float = CLIMB_WHEEL_CONTACT_THRESHOLD_N,
    airborne_grace_s: float = CLIMB_SUMMIT_AIRBORNE_GRACE_S,
    airborne_decay_s: float = CLIMB_SUMMIT_AIRBORNE_DECAY_S,
    airborne_min_scale: float = CLIMB_SUMMIT_AIRBORNE_MIN_SCALE,
) -> torch.Tensor:
    """One-time upright summit milestone discounted by recoil, pauses, yaw, impacts, and airborne flight."""
    target_h, is_climb, dz, _, belly_on_summit = _root_dz_and_summit(env, asset_cfg=asset_cfg)
    tall_wall = target_h > float(tall_wall_threshold_m)
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    robot = env.scene[robot_name]
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    gravity_b = tensor(robot.data.projected_gravity_b)
    cmd = env.command_manager.get_term(command_name)
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    v_along, _, cmd_speed = _cmd_frame_speeds(env, robot_name=robot_name, command_name=command_name)
    recoil_vel = torch.clamp(-v_along - float(CLIMB_SUMMIT_RECOIL_VEL_DEADBAND_MPS), min=0.0)
    accum_mask = in_climb_zone & (~cmd.summit_reached) & (cmd_speed > 0.20)
    cmd.wall_recoil_m.add_(torch.where(accum_mask, recoil_vel * float(env.step_dt), 0.0))
    eff_pause_vx = torch.clamp(0.55 * cmd_speed, max=float(pause_max_vx_mps))
    pausing_at_base = (
        accum_mask
        & (dz < float(pause_max_dz_m))
        & (v_along < eff_pause_vx)
        & (tensor(robot.data.root_lin_vel_w)[:, 2] < float(pause_max_vz_mps))
    )
    cmd.wall_base_pause_s.add_(torch.where(pausing_at_base, float(env.step_dt), 0.0))
    impact_mask = is_climb & (~cmd.summit_reached) & (env.episode_length_buf >= 5)
    peak_base_impact_n = None
    if base_sensor_cfg is not None:
        b_idx = _idx_t(env, base_sensor_cfg.body_ids, root_z.device)
        step_base_peak = _contact_peak_all(env, base_sensor_cfg.name)[:, b_idx].amax(dim=1)
        cmd.peak_base_impact_n.copy_(
            torch.where(impact_mask, torch.maximum(cmd.peak_base_impact_n, step_base_peak), cmd.peak_base_impact_n)
        )
        peak_base_impact_n = cmd.peak_base_impact_n
    peak_leg_impact_n = None
    if leg_sensor_cfg is not None:
        l_idx = _idx_t(env, leg_sensor_cfg.body_ids, root_z.device)
        step_leg_peak = _contact_peak_all(env, leg_sensor_cfg.name)[:, l_idx].amax(dim=1)
        cmd.peak_leg_impact_n.copy_(
            torch.where(impact_mask, torch.maximum(cmd.peak_leg_impact_n, step_leg_peak), cmd.peak_leg_impact_n)
        )
        peak_leg_impact_n = cmd.peak_leg_impact_n
    climb_airborne_s = None
    if wheel_sensor_cfg is not None:
        w_idx = _idx_t(env, wheel_sensor_cfg.body_ids, root_z.device)
        wheel_peak = _contact_peak_all(env, wheel_sensor_cfg.name)[:, w_idx]
        loaded_wheels = (wheel_peak >= float(wheel_contact_threshold_n)).sum(dim=1)
        air_mask = in_climb_zone & (~cmd.summit_reached) & (env.episode_length_buf >= 5) & (loaded_wheels == 0)
        cmd.climb_airborne_s.add_(torch.where(air_mask, float(env.step_dt), 0.0))
        climb_airborne_s = cmd.climb_airborne_s
    decay_vec = torch.where(tall_wall, float(tall_recoil_decay_m), float(CLIMB_SUMMIT_RECOIL_DECAY_M))
    min_sc_vec = torch.where(tall_wall, float(tall_recoil_min_scale), float(CLIMB_SUMMIT_RECOIL_MIN_SCALE))
    yaw_err = wrap_angle_pi(tensor(robot.data.heading_w) - cmd.desired_yaw)
    pulse, updated = compute_summit_success_pulse(
        root_z=root_z,
        origin_z=origin_z,
        target_h=target_h,
        is_climb=is_climb,
        gravity_b=gravity_b,
        already_reached=cmd.summit_reached,
        clearance_m=CLIMB_SUMMIT_CLEARANCE_M,
        min_upright=CLIMB_SUMMIT_SUCCESS_MIN_UPRIGHT,
        belly_on_summit=belly_on_summit,
        wall_recoil_m=cmd.wall_recoil_m,
        recoil_decay_m=decay_vec,
        recoil_min_scale=min_sc_vec,
        height_bonus_slope=height_bonus_slope,
        wall_pause_s=cmd.wall_base_pause_s,
        pause_grace_s=pause_grace_s,
        pause_decay_s=pause_decay_s,
        pause_min_scale=pause_min_scale,
        yaw_err_rad=yaw_err,
        yaw_deadband_rad=yaw_deadband_rad,
        yaw_decay_rad=yaw_decay_rad,
        yaw_min_scale=yaw_min_scale,
        peak_base_impact_n=peak_base_impact_n,
        base_impact_deadband_n=base_impact_deadband_n,
        base_impact_decay_n=base_impact_decay_n,
        base_impact_min_scale=base_impact_min_scale,
        peak_leg_impact_n=peak_leg_impact_n,
        leg_impact_deadband_n=leg_impact_deadband_n,
        leg_impact_decay_n=leg_impact_decay_n,
        leg_impact_min_scale=leg_impact_min_scale,
        climb_airborne_s=climb_airborne_s,
        airborne_grace_s=airborne_grace_s,
        airborne_decay_s=airborne_decay_s,
        airborne_min_scale=airborne_min_scale,
    )
    cmd.summit_reached.copy_(updated)
    return pulse


def on_summit_clean(
    env,
    asset_cfg,
    rear_thigh_cfg=None,
    target_height: float = CLIMB_TARGET_HEIGHT_M,
    command_name: str = "base_velocity",
    tilt_std: float = CLIMB_ON_SUMMIT_TILT_STD,
    height_std: float = CLIMB_ON_SUMMIT_HEIGHT_STD,
    yaw_std: float = CLIMB_ON_SUMMIT_YAW_STD,
    rear_drag_deadband_rad: float = CLIMB_ON_SUMMIT_REAR_DEADBAND_RAD,
    rear_drag_std: float = CLIMB_ON_SUMMIT_REAR_STD,
) -> torch.Tensor:
    """Reward straight, upright rolling at target stance height without rear-leg drag on summit deck."""
    target_h = env_target_climb_height(env)
    is_climb = target_h > 0.05
    belly_on_summit = _belly_on_summit(env, target_h)
    robot = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_term(command_name)
    yaw_err = wrap_angle_pi(tensor(robot.data.heading_w) - cmd.desired_yaw)
    vel_gate = _summit_velocity_gate(env, command_name=command_name, asset_cfg=asset_cfg)
    rear_drag_rad = None
    if rear_thigh_cfg is not None:
        q_full = tensor(robot.data.joint_pos)
        ids = _idx_t(env, rear_thigh_cfg.joint_ids, q_full.device)
        q = q_full[:, ids]
        q0 = tensor(robot.data.default_joint_pos)[:, ids]
        rear_drag_rad = torch.clamp((q - q0) * torch.sign(q0), min=0.0).amax(dim=1)
    return compute_on_summit_clean(
        root_z=tensor(robot.data.root_pos_w)[:, 2],
        origin_z=env.scene.env_origins[:, 2],
        target_h=target_h,
        is_climb=is_climb,
        gravity_b=tensor(robot.data.projected_gravity_b),
        target_height=target_height,
        clearance_m=CLIMB_SUMMIT_CLEARANCE_M,
        tilt_std=tilt_std,
        height_std=height_std,
        belly_on_summit=belly_on_summit,
        vel_gate=vel_gate,
        yaw_err_rad=yaw_err,
        yaw_std=yaw_std,
        rear_drag_rad=rear_drag_rad,
        rear_drag_deadband_rad=rear_drag_deadband_rad,
        rear_drag_std=rear_drag_std,
    )


def body_roll_l2(env, asset_cfg) -> torch.Tensor:
    """Penalize lateral body roll everywhere while leaving sagittal pitch free for wall rearing."""
    g_b = tensor(env.scene[asset_cfg.name].data.projected_gravity_b)
    return torch.square(g_b[:, 1])


def climb_rebound_penalty(
    env,
    command_name: str = "base_velocity",
    asset_cfg=None,
    deadband_mps: float = CLIMB_REBOUND_DEADBAND_MPS,
    tall_deadband_mps: float = CLIMB_TALL_WALL_REBOUND_DEADBAND_MPS,
    tall_wall_threshold_m: float = CLIMB_TALL_WALL_THRESHOLD_M,
    wall_base_scale: float = CLIMB_ACTIVE_ZONE_REBOUND_SCALE,
    tall_wall_scale: float = CLIMB_TALL_WALL_REBOUND_SCALE,
    l1_weight: float = CLIMB_REBOUND_L1_WEIGHT,
    l2_weight: float = CLIMB_REBOUND_L2_WEIGHT,
) -> torch.Tensor:
    """Penalize backing away / rebounding off climb walls with height-aware deadband and scale."""
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    lin_vel_w = tensor(env.scene[robot_name].data.root_lin_vel_w)
    cmd = env.command_manager.get_term(command_name)
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    target_h = env_target_climb_height(env)
    tall_wall = target_h > float(tall_wall_threshold_m)
    db_vec = torch.where(
        tall_wall,
        torch.full_like(target_h, float(tall_deadband_mps)),
        torch.full_like(target_h, float(deadband_mps)),
    )
    sc_vec = torch.where(
        tall_wall,
        torch.full_like(target_h, float(tall_wall_scale)),
        torch.full_like(target_h, float(wall_base_scale)),
    )
    active_climb_mask = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    speeds = _cmd_frame_speeds(env, robot_name=robot_name, command_name=command_name)
    return compute_climb_rebound_l2(
        lin_vel_w=lin_vel_w,
        cmd_xy=cmd_xy,
        desired_yaw=cmd.desired_yaw,
        in_climb_zone=env_is_heading_locked(env),
        deadband_mps=db_vec,
        wall_base_mask=active_climb_mask,
        wall_base_scale=sc_vec,
        l1_weight=l1_weight,
        l2_weight=l2_weight,
        precomputed_speeds=speeds,
    )


def climb_lateral_dodge_penalty(
    env,
    command_name: str = "base_velocity",
    asset_cfg=None,
    deadband_mps: float = CLIMB_LATERAL_DODGE_DEADBAND_MPS,
) -> torch.Tensor:
    """Penalize uncommanded sideways crab-strafing on platform tiles."""
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    cmd = env.command_manager.get_term(command_name)
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    lin_vel_w = tensor(env.scene[robot_name].data.root_lin_vel_w)
    speeds = _cmd_frame_speeds(env, robot_name=robot_name, command_name=command_name)
    return compute_climb_lateral_dodge_l2(
        lin_vel_w=lin_vel_w,
        cmd_xy=cmd_xy,
        desired_yaw=cmd.desired_yaw,
        is_heading_locked=env_is_heading_locked(env),
        deadband_mps=deadband_mps,
        precomputed_speeds=speeds,
    )


def climb_wall_stall_penalty(
    env,
    command_name: str = "base_velocity",
    asset_cfg=None,
    min_dz_m: float = CLIMB_WALL_STALL_MIN_DZ_M,
    min_vx_mps: float = CLIMB_WALL_STALL_MIN_VX_MPS,
    top_margin_m: float = CLIMB_WALL_STALL_TOP_MARGIN_M,
    vz_scale: float = CLIMB_WALL_STALL_VZ_SCALE,
) -> torch.Tensor:
    """Penalize hesitating at wall base or hanging stalled mid-wall under active forward commands."""
    target_h, _, dz, _, _ = _root_dz_and_summit(env, asset_cfg=asset_cfg)
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    lin_vel_w = tensor(env.scene[robot_name].data.root_lin_vel_w)
    cmd = env.command_manager.get_term(command_name)
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    speeds = _cmd_frame_speeds(env, robot_name=robot_name, command_name=command_name)
    return compute_climb_wall_stall(
        lin_vel_w=lin_vel_w,
        cmd_xy=cmd_xy,
        desired_yaw=cmd.desired_yaw,
        dz=dz,
        in_climb_zone=in_climb_zone,
        min_dz_m=min_dz_m,
        min_vx_mps=min_vx_mps,
        lin_vel_z=lin_vel_w[:, 2],
        target_h=target_h,
        top_margin_m=top_margin_m,
        vz_scale=vz_scale,
        precomputed_speeds=speeds,
    )


def climb_bilateral_leg_sync_l2(
    env,
    asset_cfg,
    deadband_rad: float = CLIMB_FRONT_SYNC_DEADBAND_RAD,
    min_dz_m: float = CLIMB_FRONT_SYNC_MIN_DZ_M,
    rear_scale: float = CLIMB_REAR_SYNC_SCALE,
) -> torch.Tensor:
    """Encourage symmetric front and rear L/R flexion across the full active climb zone."""
    _ = min_dz_m
    actively_lifting = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    q_all = tensor(env.scene[asset_cfg.name].data.joint_pos)
    tc_q = q_all[:, _idx_t(env, asset_cfg.joint_ids, q_all.device)]
    return compute_climb_bilateral_leg_sync_l2(
        tc_pos=tc_q,
        actively_lifting=actively_lifting,
        deadband_rad=deadband_rad,
        rear_scale=rear_scale,
    )


def climb_joint_vel_excess_l2(
    env,
    asset_cfg,
    deadband_rad_s: float = CLIMB_JOINT_VEL_DEADBAND_RAD_S,
) -> torch.Tensor:
    """Penalize frantic high-velocity leg whipping inside the active climb zone."""
    dq_all = tensor(env.scene[asset_cfg.name].data.joint_vel)
    dq = dq_all[:, _idx_t(env, asset_cfg.joint_ids, dq_all.device)]
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    return compute_climb_joint_vel_excess_l2(dq, in_climb_zone, deadband_rad_s=deadband_rad_s)


def climb_aware_undesired_contacts(
    env,
    sensor_cfg,
    normal_threshold: float,
    climb_threshold: float,
    climb_scale: float = 0.15,
    climb_min_dz_m: float = 0.0,
) -> torch.Tensor:
    """Count non-wheel impacts strictly on flat/summit/low-approach and relax past ``climb_min_dz_m``."""
    peak_all = _contact_peak_all(env, sensor_cfg.name)
    peak = peak_all[:, _idx_t(env, sensor_cfg.body_ids, peak_all.device)]
    normal_pen = (peak > float(normal_threshold)).float().sum(dim=1)
    climb_pen = (peak > float(climb_threshold)).float().sum(dim=1) * float(climb_scale)
    st = _compute_climb_step_state(env)
    in_climb_zone = st["active_climb_zone"]
    if float(climb_min_dz_m) > 0.0:
        in_climb_zone = in_climb_zone & (st["dz"] >= float(climb_min_dz_m))
    return torch.where(in_climb_zone, climb_pen, normal_pen)


def flat_or_summit_orientation_l2(env, asset_cfg) -> torch.Tensor:
    """Keep torso level on flat, approach floor, and summit deck; exempt active wall climbing."""
    g_b = tensor(env.scene[asset_cfg.name].data.projected_gravity_b)
    tilt = torch.sum(torch.square(g_b[:, :2]), dim=1)
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    return torch.where(in_climb_zone, 0.0, tilt)


def flat_or_summit_base_height_l2(
    env,
    asset_cfg,
    sensor_cfg,
    target_height: float = CLIMB_TARGET_HEIGHT_M,
    tolerance_m: float = CLIMB_HEIGHT_TOLERANCE_M,
    x_range: tuple[float, float] = (-0.20, 0.20),
    y_range: tuple[float, float] = (-0.15, 0.15),
) -> torch.Tensor:
    """Hold 0.45 m rolling stance height on flat/approach/summit while exempting active walls."""
    if x_range == (-0.20, 0.20) and y_range == (-0.15, 0.15) and sensor_cfg.name == _HEIGHT_SENSOR_CFG.name:
        st = _compute_climb_step_state(env, asset_cfg.name, sensor_cfg.name)
        ground_z = st["belly_ground_z"]
        root_z = st["root_z"]
        valid = st["belly_valid"]
        in_climb_zone = st["active_climb_zone"]
    else:
        sensor = env.scene[sensor_cfg.name]
        crop_idx = _belly_crop_indices(env, sensor, x_range=x_range, y_range=y_range)
        hits_z = tensor(sensor.data.ray_hits_w)[:, crop_idx, 2]
        finite = torch.isfinite(hits_z)
        count = finite.sum(dim=1)
        ground_z = torch.where(finite, hits_z, 0.0).sum(dim=1) / count.clamp_min(1).to(hits_z.dtype)
        root_z = tensor(env.scene[asset_cfg.name].data.root_pos_w)[:, 2]
        valid = (count >= max(1, (crop_idx.numel() + 1) // 2)) & torch.isfinite(root_z)
        in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg, sensor_cfg=sensor_cfg)
    err = torch.clamp(torch.abs((root_z - ground_z) - float(target_height)) - float(tolerance_m), min=0.0)
    pen = torch.where(valid, torch.square(err), 0.0)
    return torch.where(in_climb_zone, 0.0, pen)


def flat_or_summit_lin_vel_z_l2(env, asset_cfg) -> torch.Tensor:
    """Suppress vertical bounce on flat/approach/summit without resisting wall lift."""
    vz = tensor(env.scene[asset_cfg.name].data.root_lin_vel_w)[:, 2]
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    return torch.where(in_climb_zone, 0.0, torch.square(vz))


def flat_or_summit_wheel_airborne(
    env,
    sensor_cfg,
    force_threshold: float = CLIMB_WHEEL_CONTACT_THRESHOLD_N,
) -> torch.Tensor:
    """Count unloaded wheels on flat/approach/summit to keep 4-wheel pure rolling without hopping."""
    f_all = tensor(env.scene[sensor_cfg.name].data.net_normal_forces_w)
    forces = f_all[:, _idx_t(env, sensor_cfg.body_ids, f_all.device)].norm(dim=-1)
    airborne = (forces < float(force_threshold)).float().sum(dim=1)
    in_climb_zone = _active_climb_zone_mask(env)
    return torch.where(in_climb_zone, 0.0, airborne)


def flat_or_summit_symmetry_l2(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
    lateral_std: float = CLIMB_FLAT_OR_SUMMIT_SYMMETRY_LAT_STD,
    max_penalty: float = 4.0,
) -> torch.Tensor:
    """Penalize L/R leg asymmetry on flat/approach/summit (gated down on turns), 0 in climb zone."""
    robot = env.scene[asset_cfg.name]
    q = tensor(robot.data.joint_pos)
    pair_idx = getattr(env, "_thunder_climb_lr_pairs_t", None)
    if pair_idx is None or pair_idx[0].device != q.device:
        ids = list(asset_cfg.joint_ids)
        names = getattr(robot, "joint_names", None)
        right_ids, left_ids = [], []
        if names is not None:
            by_name = {names[idx]: idx for idx in ids}
            for idx in ids:
                name = names[idx]
                mate = (
                    by_name.get("fl_" + name[3:])
                    if name.startswith("fr_")
                    else (by_name.get("rl_" + name[3:]) if name.startswith("rr_") else None)
                )
                if mate is not None:
                    right_ids.append(idx)
                    left_ids.append(mate)
        if not right_ids:
            right_ids, left_ids = ids[0:3] + ids[6:9], ids[3:6] + ids[9:12]
        pair_idx = (
            torch.tensor(right_ids, dtype=torch.long, device=q.device),
            torch.tensor(left_ids, dtype=torch.long, device=q.device),
        )
        env._thunder_climb_lr_pairs = (right_ids, left_ids)
        env._thunder_climb_lr_pairs_t = pair_idx

    right_ids, left_ids = pair_idx
    asym_sq = (q[:, right_ids] + q[:, left_ids]).square().sum(dim=1).clamp(max=float(max_penalty))
    cmd = tensor(env.command_manager.get_command(command_name))
    lat_sq = cmd[:, 1].square() + (0.5 * cmd[:, 2]).square()
    lat_gate = torch.exp(-lat_sq / (float(lateral_std) ** 2))
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    return torch.where(in_climb_zone, 0.0, lat_gate * asym_sq)


def flat_or_summit_hip_pos_l1(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
    ascent_scale: float = CLIMB_HIP_ASCENT_SCALE,
    straight_scale: float = 2.5,
    tuck_target_rad: float = 0.08,
    lateral_std: float = 0.35,
    l2_scale: float = 2.0,
    outward_l1_scale: float = 1.5,
    outward_l2_scale: float = 6.0,
    over_inward_rad: float = 0.14,
    over_inward_l2_scale: float = 4.0,
) -> torch.Tensor:
    """Keep Thunder hip tuck (+0.08 rad) on flat/approach/summit and relax in active climb zone."""
    raw = hip_deviation_l1(
        env,
        asset_cfg=asset_cfg,
        command_name=command_name,
        straight_scale=straight_scale,
        tuck_target_rad=tuck_target_rad,
        lateral_std=lateral_std,
        l2_scale=l2_scale,
        outward_l1_scale=outward_l1_scale,
        outward_l2_scale=outward_l2_scale,
        over_inward_rad=over_inward_rad,
        over_inward_l2_scale=over_inward_l2_scale,
    )
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    return torch.where(in_climb_zone, float(ascent_scale) * raw, raw)


def flat_or_summit_rolling_posture_l1(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
    flat_summit_scale: float = CLIMB_FLAT_SUMMIT_POSTURE_SCALE,
    stand_still_scale: float = CLIMB_STAND_STILL_POSTURE_SCALE,
    l2_scale: float = CLIMB_POSTURE_L2_SCALE,
    front_fwd_deadband_rad: float = CLIMB_FRONT_FWD_POSTURE_DEADBAND_RAD,
    min_cmd_vx_mps: float = CLIMB_WHEEL_LEAD_MIN_CMD_VX_MPS,
) -> torch.Tensor:
    """Hold tight rolling pose (especially rear legs) while freeing front reach during wall approach."""
    robot = env.scene[asset_cfg.name]
    data = robot.data
    q_all = tensor(data.joint_pos)
    ids = _idx_t(env, asset_cfg.joint_ids, q_all.device)
    diff = q_all[:, ids] - tensor(data.default_joint_pos)[:, ids]
    cmd = tensor(env.command_manager.get_command(command_name))[:, :3]
    standing = torch.linalg.vector_norm(cmd, dim=1) < 1.0e-3
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    if float(front_fwd_deadband_rad) > 0.0:
        raw_ids = list(asset_cfg.joint_ids) if not isinstance(asset_cfg.joint_ids, torch.Tensor) else asset_cfg.joint_ids.tolist()
        fwd_sign = getattr(env, "_thunder_climb_front_fwd_sign", None)
        if fwd_sign is None or fwd_sign.numel() != len(raw_ids) or fwd_sign.device != diff.device:
            names = getattr(robot, "joint_names", None)
            signs = []
            for jid in raw_ids:
                jname = names[jid] if names is not None else ""
                if jname.startswith("fr_"):
                    signs.append(-1.0)
                elif jname.startswith("fl_"):
                    signs.append(1.0)
                else:
                    signs.append(0.0)
            fwd_sign = torch.tensor(signs, dtype=diff.dtype, device=diff.device)
            env._thunder_climb_front_fwd_sign = fwd_sign
        _, _, _, on_summit, _ = _root_dz_and_summit(env, asset_cfg=asset_cfg)
        forward_approach = (~on_summit) & (~standing) & (cmd[:, 0] > float(min_cmd_vx_mps))
        signed_fwd = diff * fwd_sign.unsqueeze(0)
        fwd_active = (fwd_sign.unsqueeze(0) != 0.0) & (signed_fwd > 0.0) & forward_approach.unsqueeze(1)
        eff_fwd = torch.clamp(signed_fwd - float(front_fwd_deadband_rad), min=0.0) * fwd_sign.unsqueeze(0)
        diff = torch.where(fwd_active, eff_fwd, diff)
    dev = diff.abs().sum(dim=1) + float(l2_scale) * diff.square().sum(dim=1)
    scale = torch.where(
        in_climb_zone,
        1.0,
        torch.where(standing, float(stand_still_scale), float(flat_summit_scale)),
    )
    return scale * dev


def flat_or_summit_leg_vel_l2(
    env,
    asset_cfg,
    flat_summit_scale: float = CLIMB_FLAT_SUMMIT_LEG_VEL_SCALE,
    max_penalty: float = 500.0,
) -> torch.Tensor:
    """Damp oscillatory leg pumping strongly on flat/approach/summit while freeing wall lift."""
    dq_all = tensor(env.scene[asset_cfg.name].data.joint_vel)
    dq = dq_all[:, _idx_t(env, asset_cfg.joint_ids, dq_all.device)]
    vel_sq = dq.square().sum(dim=1).clamp(max=float(max_penalty))
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    scale = torch.where(in_climb_zone, 1.0, float(flat_summit_scale))
    return scale * vel_sq


def climb_bad_orientation(
    env,
    asset_cfg=None,
    limit_angle: float = CLIMB_BAD_ORIENTATION_LIMIT_RAD,
) -> torch.Tensor:
    """Terminate only past ~117 deg tilt so vertical 75-95 deg wall rearing stays unpenalized."""
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    g_z = tensor(env.scene[robot_name].data.projected_gravity_b)[:, 2]
    angle = torch.acos(torch.clamp(-g_z, min=-1.0, max=1.0))
    return angle > float(limit_angle)


def climb_heading_error_l2(
    env,
    command_name: str = "base_velocity",
    asset_cfg=None,
    deadband_rad: float = CLIMB_HEADING_DEADBAND_RAD,
) -> torch.Tensor:
    """Penalize yaw deviation from locked desired_yaw across climb platform tiles."""
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    heading_w = tensor(env.scene[robot_name].data.heading_w)
    cmd = env.command_manager.get_term(command_name)
    return compute_climb_heading_error_l2(
        heading_w=heading_w,
        desired_yaw=cmd.desired_yaw,
        is_heading_locked=env_is_heading_locked(env),
        deadband_rad=deadband_rad,
    )


def front_wheel_lead_penalty(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
    nose_tip_x_m: float = CLIMB_NOSE_TIP_X_M,
    wheel_radius_m: float = CLIMB_WHEEL_RADIUS_M,
    lead_margin_m: float = CLIMB_WHEEL_LEAD_MARGIN_M,
    l1_scale: float = CLIMB_WHEEL_LEAD_L1_SCALE,
    max_dz_m: float = CLIMB_WHEEL_LEAD_MAX_DZ_M,
    min_cmd_vx_mps: float = CLIMB_WHEEL_LEAD_MIN_CMD_VX_MPS,
    rear_pitch_gx: float = CLIMB_WHEEL_LEAD_REAR_PITCH_GX,
) -> torch.Tensor:
    """Require front wheel tips to reach ahead of the chassis nose whenever rolling level on approach."""
    _, _, dz, on_summit, _ = _root_dz_and_summit(env, asset_cfg=asset_cfg)
    cmd_vx = tensor(env.command_manager.get_command(command_name))[:, 0]
    robot = env.scene[asset_cfg.name]
    g_b_x = tensor(robot.data.projected_gravity_b)[:, 0]
    # Enforce on ground everywhere (no climb-zone height_scanner leak!), shutting off cleanly as nose rears up.
    active_approach = (
        (~on_summit)
        & (dz < float(max_dz_m))
        & (cmd_vx > float(min_cmd_vx_mps))
        & (g_b_x >= float(rear_pitch_gx))
    )
    wheel_all = tensor(robot.data.body_pos_w)
    wheel_xy = wheel_all[:, _idx_t(env, asset_cfg.body_ids, wheel_all.device), :2]
    root_xy = tensor(robot.data.root_pos_w)[:, :2].unsqueeze(1)
    heading_w = tensor(robot.data.heading_w)
    return compute_front_wheel_lead_l2(
        wheel_rel_xy=wheel_xy - root_xy,
        heading_w=heading_w,
        active_approach=active_approach,
        nose_tip_x_m=nose_tip_x_m,
        wheel_radius_m=wheel_radius_m,
        lead_margin_m=lead_margin_m,
        l1_scale=l1_scale,
    )


def nose_wall_closing_penalty(
    env,
    asset_cfg,
    front_wheels_cfg,
    front_wheel_contacts_cfg,
    command_name: str = "base_velocity",
    safe_margin_m: float = CLIMB_NOSE_WALL_SAFE_MARGIN_M,
    response_time_s: float = CLIMB_NOSE_WALL_RESPONSE_TIME_S,
    decel_mps2: float = CLIMB_NOSE_WALL_DECEL_MPS2,
    scale_m: float = CLIMB_NOSE_WALL_SCALE_M,
    max_penalty: float = CLIMB_NOSE_WALL_MAX_PENALTY,
    wheel_tol_m: float = CLIMB_NOSE_WALL_WHEEL_TOL_M,
    wheel_force_threshold_n: float = CLIMB_NOSE_WALL_WHEEL_FORCE_THRESHOLD_N,
    disengage_gap_m: float = CLIMB_NOSE_WALL_DISENGAGE_GAP_M,
) -> torch.Tensor:
    """Latched geometric pre-impact barrier keeping box_3/box_4 from closing fast onto the touched wall."""
    robot = env.scene[asset_cfg.name]
    root_pos_w = tensor(robot.data.root_pos_w)
    terrain = env.scene.terrain
    wall_table = getattr(terrain, "climb_wall_table", None)
    if wall_table is None:
        return torch.zeros(root_pos_w.shape[0], dtype=root_pos_w.dtype, device=root_pos_w.device)

    wt_key = (root_pos_w.device, root_pos_w.dtype, wall_table.data_ptr(), _t_ver(wall_table))
    wt_cache = getattr(terrain, "_climb_wall_table_dev_cache", None)
    if wt_cache is not None and wt_cache[0] == wt_key:
        wall_table_dev = wt_cache[1]
    else:
        wall_table_dev = wall_table.to(device=root_pos_w.device, dtype=root_pos_w.dtype)
        terrain._climb_wall_table_dev_cache = (wt_key, wall_table_dev)

    levels = terrain.terrain_levels.long().clamp(0, wall_table_dev.shape[0] - 1)
    types = terrain.terrain_types.long().clamp(0, wall_table_dev.shape[1] - 1)
    wall_meta = wall_table_dev[levels, types]

    peak_all = _contact_peak_all(env, front_wheel_contacts_cfg.name)
    wheel_force_n = peak_all[:, _idx_t(env, front_wheel_contacts_cfg.body_ids, peak_all.device)]
    body_pos_w = tensor(robot.data.body_pos_w)
    wheel_pos_w = body_pos_w[:, _idx_t(env, front_wheels_cfg.body_ids, body_pos_w.device), :3]
    touched, touch_stage, touch_face = detect_front_wheel_wall_touch(
        wheel_pos_w=wheel_pos_w,
        wheel_force_n=wheel_force_n,
        env_origins=env.scene.env_origins,
        wall_meta=wall_meta,
        force_threshold_n=wheel_force_threshold_n,
        wall_tol_m=wheel_tol_m,
    )

    cmd = env.command_manager.get_term(command_name)
    st = _compute_climb_step_state(env, asset_cfg.name)
    is_climb = st["is_climb"]
    on_summit = st["on_summit"]

    engage = touched & is_climb & (~on_summit) & ((~cmd.nose_wall_active) | (touch_stage > cmd.nose_wall_stage))
    cmd.nose_wall_active.logical_or_(engage)
    cmd.nose_wall_stage.copy_(torch.where(engage, touch_stage, cmd.nose_wall_stage))
    cmd.nose_wall_face.copy_(torch.where(engage, touch_face, cmd.nose_wall_face))

    use_stage1 = cmd.nose_wall_stage >= 1
    wall_r = torch.where(use_stage1, wall_meta[:, 3], wall_meta[:, 1])
    wall_z_lo = torch.where(use_stage1, wall_meta[:, 2], 0.0)
    wall_z_hi = torch.where(use_stage1, wall_meta[:, 4], wall_meta[:, 2])

    active = cmd.nose_wall_active & is_climb & (~on_summit)
    penalty, min_gap_m, has_clipped = compute_nose_wall_closing_penalty(
        root_pos_w=root_pos_w,
        root_quat_w=tensor(robot.data.root_quat_w),
        root_lin_vel_w=tensor(robot.data.root_lin_vel_w),
        root_ang_vel_w=tensor(robot.data.root_ang_vel_w),
        env_origins=env.scene.env_origins,
        wall_r=wall_r,
        wall_z_lo=wall_z_lo,
        wall_z_hi=wall_z_hi,
        wall_face=cmd.nose_wall_face,
        active=active,
        nose_boxes_b=CLIMB_NOSE_BOXES_B,
        safe_margin_m=safe_margin_m,
        response_time_s=response_time_s,
        decel_mps2=decel_mps2,
        scale_m=scale_m,
        max_penalty=max_penalty,
    )

    disengage = (~is_climb) | on_summit | (cmd.nose_wall_active & ((~has_clipped) | (min_gap_m > float(disengage_gap_m))))
    cmd.nose_wall_active.logical_and_(~disengage)
    return penalty


def climb_rear_leg_trailing_l2(
    env,
    asset_cfg,
    deadband_rad: float = CLIMB_REAR_TRAILING_DEADBAND_RAD,
    l1_scale: float = CLIMB_REAR_TRAILING_L1_SCALE,
    ascent_scale: float = CLIMB_REAR_TRAILING_ASCENT_SCALE,
) -> torch.Tensor:
    """Penalize rear thighs dragging backward behind nominal X-stance during rolling/summit cruising."""
    data = env.scene[asset_cfg.name].data
    q_all = tensor(data.joint_pos)
    ids = _idx_t(env, asset_cfg.joint_ids, q_all.device)
    q = q_all[:, ids]
    q0 = tensor(data.default_joint_pos)[:, ids]
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    _, _, _, on_summit, _ = _root_dz_and_summit(env, asset_cfg=asset_cfg)
    climbing_wall = in_climb_zone & (~on_summit)
    apply_scale = torch.where(climbing_wall, float(ascent_scale), 1.0)
    return compute_rear_leg_trailing_l2(
        rear_thigh_pos=q,
        rear_thigh_default=q0,
        apply_scale=apply_scale,
        deadband_rad=deadband_rad,
        l1_scale=l1_scale,
    )


def climb_airborne_misbehavior_penalty(
    env,
    sensor_cfg,
    asset_cfg,
    command_name: str = "base_velocity",
    force_threshold_n: float = CLIMB_WHEEL_CONTACT_THRESHOLD_N,
    down_deadband_mps: float = CLIMB_AIRBORNE_DOWN_DEADBAND_MPS,
    back_deadband_mps: float = CLIMB_AIRBORNE_BACK_DEADBAND_MPS,
    leg_vel_deadband_rad_s: float = CLIMB_AIRBORNE_LEG_VEL_DEADBAND_RAD_S,
    down_scale: float = CLIMB_AIRBORNE_DOWN_SCALE,
    back_scale: float = CLIMB_AIRBORNE_BACK_SCALE,
    leg_vel_scale: float = CLIMB_AIRBORNE_LEG_VEL_SCALE,
) -> torch.Tensor:
    """Allow clean upward/forward jump flight while penalizing mid-air drop, backward drift, and leg flailing."""
    peak_all = _contact_peak_all(env, sensor_cfg.name)
    wheel_peak = peak_all[:, _idx_t(env, sensor_cfg.body_ids, peak_all.device)]
    robot = env.scene[asset_cfg.name]
    lin_vel_w = tensor(robot.data.root_lin_vel_w)
    dq_all = tensor(robot.data.joint_vel)
    leg_joint_vel = dq_all[:, _idx_t(env, asset_cfg.joint_ids, dq_all.device)]
    cmd = env.command_manager.get_term(command_name)
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    speeds = _cmd_frame_speeds(env, robot_name=asset_cfg.name, command_name=command_name)
    return compute_climb_airborne_misbehavior(
        wheel_forces_n=wheel_peak,
        lin_vel_w=lin_vel_w,
        cmd_xy=cmd_xy,
        desired_yaw=cmd.desired_yaw,
        leg_joint_vel=leg_joint_vel,
        in_climb_zone=in_climb_zone,
        force_threshold_n=force_threshold_n,
        down_deadband_mps=down_deadband_mps,
        back_deadband_mps=back_deadband_mps,
        leg_vel_deadband_rad_s=leg_vel_deadband_rad_s,
        down_scale=down_scale,
        back_scale=back_scale,
        leg_vel_scale=leg_vel_scale,
        precomputed_speeds=speeds,
    )


def climb_vertical_vel_excess_l2(
    env,
    asset_cfg,
    max_ascent_vz: float = CLIMB_MAX_ASCENT_VZ_MPS,
    max_descent_vz: float = CLIMB_MAX_DESCENT_VZ_MPS,
    descent_scale: float = CLIMB_DESCENT_VZ_SCALE,
) -> torch.Tensor:
    """Suppress ballistic upward pops and post-overshoot downward slams in the climb zone."""
    lin_vel_z = tensor(env.scene[asset_cfg.name].data.root_lin_vel_w)[:, 2]
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    return compute_climb_vertical_vel_excess_l2(
        lin_vel_z=lin_vel_z,
        in_climb_zone=in_climb_zone,
        max_ascent_vz=max_ascent_vz,
        max_descent_vz=max_descent_vz,
        descent_scale=descent_scale,
    )


def climb_yaw_rate_error_l2(
    env,
    command_name: str = "base_velocity",
    asset_cfg=None,
    deadband_rad_s: float = CLIMB_YAW_RATE_DEADBAND_RAD_S,
) -> torch.Tensor:
    """Penalize IMU yaw-rate deviation from cmd wz on heading-locked climb tiles."""
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    ang_vel_z = tensor(env.scene[robot_name].data.root_ang_vel_b)[:, 2]
    cmd_wz = tensor(env.command_manager.get_command(command_name))[:, 2]
    return compute_climb_yaw_rate_error_l2(
        ang_vel_z=ang_vel_z,
        cmd_wz=cmd_wz,
        is_heading_locked=env_is_heading_locked(env),
        deadband_rad_s=deadband_rad_s,
    )


def climb_wheel_height_sync_l2(
    env,
    asset_cfg,
    deadband_m: float = CLIMB_WHEEL_HEIGHT_SYNC_DEADBAND_M,
    rear_scale: float = CLIMB_WHEEL_HEIGHT_SYNC_REAR_SCALE,
) -> torch.Tensor:
    """Penalize L/R wheel height split inside the active climb zone."""
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    body_pos_w = tensor(env.scene[asset_cfg.name].data.body_pos_w)
    wheel_z = body_pos_w[:, _idx_t(env, asset_cfg.body_ids, body_pos_w.device), 2]
    return compute_climb_wheel_height_sync_l2(
        wheel_z=wheel_z,
        in_climb_zone=in_climb_zone,
        deadband_m=deadband_m,
        rear_scale=rear_scale,
    )


def climb_contact_force_excess_l1(
    env,
    sensor_cfg,
    threshold_n: float,
    ascent_threshold_n: float,
    low_max_excess_n: float,
    ascent_max_excess_n: float,
    ascent_scale: float = 1.0,
    climb_min_dz_m: float = CLIMB_CONTACT_PHASE_DZ_M,
) -> torch.Tensor:
    """Phased, capped L1 impact force excess in Newtons across history."""
    peak_all = _contact_peak_all(env, sensor_cfg.name)
    peak_forces = peak_all[:, _idx_t(env, sensor_cfg.body_ids, peak_all.device)]
    st = _compute_climb_step_state(env)
    is_mid_climb = st["active_climb_zone"] & (st["dz"] >= float(climb_min_dz_m))
    return compute_phased_contact_force_excess_l1(
        forces_w_history=None,
        low_threshold_n=threshold_n,
        ascent_threshold_n=ascent_threshold_n,
        is_mid_climb=is_mid_climb,
        low_max_excess_n=low_max_excess_n,
        ascent_max_excess_n=ascent_max_excess_n,
        ascent_scale=ascent_scale,
        peak_forces=peak_forces,
    )


def climb_torque_saturation_l2(
    env,
    leg_cfg,
    wheel_cfg,
    leg_stall_nm: float = CLIMB_LEG_STALL_TORQUE_NM,
    leg_no_load_rad_s: float = CLIMB_LEG_NO_LOAD_VEL_RAD_S,
    wheel_limit_nm: float = CLIMB_WHEEL_EFFORT_LIMIT_NM,
    soft_ratio: float = CLIMB_TORQUE_SATURATION_SOFT_RATIO,
) -> torch.Tensor:
    """Penalize torque saturation beyond soft_ratio of instantaneous DC motor and wheel limits."""
    robot = env.scene[leg_cfg.name]
    data = robot.data
    torques = tensor(data.applied_torque)
    vel = tensor(data.joint_vel)
    l_idx = _idx_t(env, leg_cfg.joint_ids, torques.device)
    w_idx = _idx_t(env, wheel_cfg.joint_ids, torques.device)
    return compute_climb_torque_saturation_l2(
        leg_torques=torques[:, l_idx],
        leg_vel=vel[:, l_idx],
        wheel_torques=torques[:, w_idx],
        leg_stall_nm=leg_stall_nm,
        leg_no_load_rad_s=leg_no_load_rad_s,
        wheel_limit_nm=wheel_limit_nm,
        soft_ratio=soft_ratio,
    )


def climb_over_pitch_penalty(
    env,
    asset_cfg=None,
    deadband_rad: float = CLIMB_OVER_PITCH_DEADBAND_RAD,
    l1_scale: float = CLIMB_OVER_PITCH_L1_SCALE,
) -> torch.Tensor:
    """Penalize excessive nose-up rearing past ``deadband_rad`` inside the active climb zone."""
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    gravity_b = tensor(env.scene[robot_name].data.projected_gravity_b)
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    return compute_climb_over_pitch_penalty(
        gravity_b=gravity_b,
        in_climb_zone=in_climb_zone,
        deadband_rad=deadband_rad,
        l1_scale=l1_scale,
    )


def climb_raw_action_excess_l2(
    env,
    deadband: float = CLIMB_RAW_ACTION_DEADBAND,
    max_excess: float = CLIMB_RAW_ACTION_MAX_EXCESS,
) -> torch.Tensor:
    """Soft envelope penalty keeping raw policy outputs within hardware guard headroom."""
    return compute_climb_raw_action_excess_l2(
        tensor(env.action_manager.action),
        deadband=deadband,
        max_excess=max_excess,
    )


__all__ = [
    "body_roll_l2",
    "climb_airborne_misbehavior_penalty",
    "climb_aware_undesired_contacts",
    "climb_bad_orientation",
    "climb_bilateral_leg_sync_l2",
    "climb_contact_force_excess_l1",
    "climb_heading_error_l2",
    "climb_height_progress",
    "climb_joint_vel_excess_l2",
    "climb_lateral_dodge_penalty",
    "climb_over_pitch_penalty",
    "climb_raw_action_excess_l2",
    "climb_rear_leg_trailing_l2",
    "climb_rebound_penalty",
    "climb_summit_success",
    "climb_torque_saturation_l2",
    "climb_vertical_vel_excess_l2",
    "climb_wall_stall_penalty",
    "climb_wheel_height_sync_l2",
    "climb_yaw_rate_error_l2",
    "env_is_heading_locked",
    "env_target_climb_height",
    "flat_or_summit_base_height_l2",
    "flat_or_summit_hip_pos_l1",
    "flat_or_summit_leg_vel_l2",
    "flat_or_summit_lin_vel_z_l2",
    "flat_or_summit_orientation_l2",
    "flat_or_summit_rolling_posture_l1",
    "flat_or_summit_symmetry_l2",
    "flat_or_summit_wheel_airborne",
    "front_wheel_lead_penalty",
    "nose_wall_closing_penalty",
    "on_summit_clean",
    "track_lin_vel_xy_anti_dodge",
]
