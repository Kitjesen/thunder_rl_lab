"""Pure-Python / NumPy / Torch constants, meshes, and pure tensor math for Thunder high-platform climbing.

Kept free of Isaac Lab / Newton imports so every formula, watertight platform mesh
builder, reward helper, and curriculum update can be unit-tested offline on any machine.
"""
from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
import torch
import trimesh

# Task & schema identifiers
CLIMB_TASK_ID = "Thunder-Climb-High-Platform-v0"
CLIMB_EXPERIMENT_NAME = "thunder_climb_high_platform"
CLIMB_TERRAIN_SCHEMA = "thunder_climb_v2_7_1mps_focused_14row_140cm"
CLIMB_PHYSICS_SCHEMA = "newton_mjwarp_triangle_v1"

# Episode & command horizons
CLIMB_EPISODE_LENGTH_S = 20.0
CLIMB_RESAMPLING_TIME_S = 10.0
CLIMB_STRAIGHT_COMMAND_PROB = 0.40
CLIMB_SPAWN_STRAIGHT_PROB = 0.40
CLIMB_SPAWN_STRAIGHT_YAW_DEG = 3.0
CLIMB_SPAWN_OBLIQUE_YAW_RANGE_DEG = (10.0, 35.0)

# 14-row height curriculum: 10 cm -> 140 cm (10 cm per row)
CLIMB_NUM_ROWS = 14
CLIMB_NUM_COLS = 16
CLIMB_HEIGHT_RANGE_M = (0.10, 1.40)
CLIMB_MAX_INIT_TERRAIN_LEVEL = 7  # Warmstart init [10 cm, 80 cm]

CLIMB_TERRAIN = {
    "size": (12.0, 12.0),
    "border_width": 25.0,
    "num_rows": CLIMB_NUM_ROWS,
    "num_cols": CLIMB_NUM_COLS,
    "max_init_terrain_level": CLIMB_MAX_INIT_TERRAIN_LEVEL,
    "height_range": CLIMB_HEIGHT_RANGE_M,
    "platform_width_range": (3.4, 5.2),
    "mid_tread_width": 1.05,
    "box_ring_up_proportion": 0.5625,
    "stepped_high_platform_proportion": 0.3125,
    "flat_proportion": 0.125,
}

# Pure-blind asymmetric PPO: 100% blind Student actor + 156 cm Critic height scan
CLIMB_TEACHER_ENV_RATIO = 0.0
CLIMB_STUDENT_PPO_GRAD = False
CLIMB_STUDENT_LATENT_LOSS_COEF = 0.0
CLIMB_ENTROPY_COEF = 0.0008
CLIMB_SAVE_INTERVAL = 250

# Critic height-scan clamp: bit-exact with locomotion (-1.0, 1.0) <= 96 cm, resolves up to 156 cm walls
CLIMB_CRITIC_HEIGHT_CLAMP = (-1.6, 1.0)
CLIMB_BAD_ORIENTATION_LIMIT_RAD = 2.05
CLIMB_TERRAIN_FRICTION = 0.01  # Newton MJWarp max-combine passthrough so robot DR < 1.0 takes effect
CLIMB_FRICTION_RANGE = (0.70, 2.0)  # Sufficient climbing traction (dry concrete/wood 0.70 through rubber/rough grip 2.0)
CLIMB_FRICTION_SHAPE_JITTER_RANGE = (0.95, 1.05)  # Subtle per-tire tolerance without artificial left/right tearing
CLIMB_EFFORT_LIMIT_SCALE_RANGE = (0.85, 1.00)  # Pure battery-sag / thermal derating (never exceeds URDF peak)

# Velocity command bounds & curriculum (capped at 1.0 m/s for focused high-platform climb)
CLIMB_INITIAL_RANGES = {
    "lin_vel_x": (-0.8, 1.0),
    "lin_vel_y": (-0.30, 0.30),
    "ang_vel_yaw": (-0.6, 0.6),
}
CLIMB_COMMAND_RANGE_CURRICULUM = (
    {"iter": 3000, "lin_vel_x": (-0.8, 1.0), "lin_vel_y": (-0.45, 0.45), "ang_vel_yaw": (-0.8, 0.8)},
    {"iter": 8000, "lin_vel_x": (-0.8, 1.0), "lin_vel_y": (-0.50, 0.50), "ang_vel_yaw": (-0.9, 0.9)},
)
CLIMB_TERRAIN_MAX_COMMANDS = {
    "box_ring_up": {"lin_vel_x": (0.0, 0.90), "lin_vel_y": (-0.30, 0.30), "ang_vel_yaw": (-0.6, 0.6)},
    "stepped_high_platform": {"lin_vel_x": (0.0, 0.90), "lin_vel_y": (-0.30, 0.30), "ang_vel_yaw": (-0.6, 0.6)},
    "flat": {"lin_vel_x": (-0.8, 1.0), "lin_vel_y": (-0.50, 0.50), "ang_vel_yaw": (-0.9, 0.9)},
}
CLIMB_ZERO_COMMAND_CURRICULUM = {
    "start_iter": 0,
    "end_iter": 2000,
    "start_value": 0.0,
    "end_value": 0.10,
}

# Climb guidance & anti-loophole rewards (ported from lope v5.16, adapted to 49.15 kg Thunder V5)
CLIMB_TRACK_LIN_WEIGHT = 2.5
CLIMB_TRACK_LIN_STD = 0.5
CLIMB_TRACK_LIN_FLAT_STD = 0.25
CLIMB_TRACK_YAW_WEIGHT = 1.0
CLIMB_TRACK_YAW_STD = 0.35

CLIMB_HEIGHT_PROGRESS_WEIGHT = 1.5
CLIMB_HEIGHT_PROGRESS_REF_M = 0.50
CLIMB_SUMMIT_HEIGHT_VEL_FLOOR = 0.20

CLIMB_SUMMIT_SUCCESS_WEIGHT = 250.0
CLIMB_SUMMIT_SUCCESS_MIN_UPRIGHT = 0.80
CLIMB_SUMMIT_HEIGHT_BONUS_SLOPE = 0.85
CLIMB_SUMMIT_CLEARANCE_M = 0.22

CLIMB_TALL_WALL_THRESHOLD_M = 0.85
CLIMB_SUMMIT_RECOIL_VEL_DEADBAND_MPS = 0.12
CLIMB_SUMMIT_RECOIL_DECAY_M = 0.05
CLIMB_SUMMIT_RECOIL_MIN_SCALE = 0.25
CLIMB_TALL_WALL_RECOIL_DECAY_M = 0.12
CLIMB_TALL_WALL_RECOIL_MIN_SCALE = 0.45

CLIMB_SUMMIT_PAUSE_MAX_DZ_M = 0.25
CLIMB_SUMMIT_PAUSE_MAX_VX_MPS = 0.35
CLIMB_SUMMIT_PAUSE_MAX_VZ_MPS = 0.35
CLIMB_SUMMIT_PAUSE_GRACE_S = 0.08
CLIMB_SUMMIT_PAUSE_DECAY_S = 0.20
CLIMB_SUMMIT_PAUSE_MIN_SCALE = 0.20

CLIMB_SUMMIT_YAW_DEADBAND_RAD = 0.10
CLIMB_SUMMIT_YAW_DECAY_RAD = 0.0
CLIMB_SUMMIT_YAW_MIN_SCALE = 1.0

CLIMB_SUMMIT_BASE_IMPACT_DEADBAND_N = 150.0
CLIMB_SUMMIT_BASE_IMPACT_DECAY_N = 500.0
CLIMB_SUMMIT_BASE_IMPACT_MIN_SCALE = 0.30
CLIMB_SUMMIT_LEG_IMPACT_DEADBAND_N = 250.0
CLIMB_SUMMIT_LEG_IMPACT_DECAY_N = 600.0
CLIMB_SUMMIT_LEG_IMPACT_MIN_SCALE = 0.50

CLIMB_SUMMIT_AIRBORNE_GRACE_S = 0.25
CLIMB_SUMMIT_AIRBORNE_DECAY_S = 0.20
CLIMB_SUMMIT_AIRBORNE_MIN_SCALE = 0.45

CLIMB_ON_SUMMIT_CLEAN_WEIGHT = 1.8
CLIMB_ON_SUMMIT_TILT_STD = 0.12
CLIMB_ON_SUMMIT_HEIGHT_STD = 0.09
CLIMB_ON_SUMMIT_YAW_STD = 0.50
CLIMB_ON_SUMMIT_REAR_DEADBAND_RAD = 0.10
CLIMB_ON_SUMMIT_REAR_STD = 0.16
CLIMB_TARGET_HEIGHT_M = 0.460
CLIMB_HEIGHT_TOLERANCE_M = 0.015

# Active climb zone scanner window (contained inside 1.6 m x 1.0 m RayCaster grid)
CLIMB_ACTIVE_ZONE_SCAN_X_M = 0.55
CLIMB_ACTIVE_ZONE_SCAN_REAR_X_M = 0.40
CLIMB_ACTIVE_ZONE_SCAN_Y_M = 0.40
CLIMB_ACTIVE_ZONE_SPAN_M = 0.08
CLIMB_ACTIVE_ZONE_DZ_M = 0.08

CLIMB_HEADING_DEADBAND_RAD = 0.06
CLIMB_HEADING_ERROR_WEIGHT = -1.0

CLIMB_YAW_RATE_DEADBAND_RAD_S = 0.08
CLIMB_YAW_RATE_ERROR_WEIGHT = -2.5

CLIMB_NOSE_TIP_X_M = 0.441
CLIMB_WHEEL_RADIUS_M = 0.100
CLIMB_WHEEL_LEAD_MARGIN_M = 0.055
CLIMB_WHEEL_LEAD_MAX_DZ_M = 0.04
CLIMB_WHEEL_LEAD_MIN_CMD_VX_MPS = 0.15
CLIMB_WHEEL_LEAD_L1_SCALE = 0.05
CLIMB_WHEEL_LEAD_REAR_PITCH_GX = -0.05
CLIMB_WHEEL_LEAD_WEIGHT = -14.0

CLIMB_NOSE_BOXES_B: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = (
    ((0.3705, 0.0, 0.080), (0.0705, 0.068, 0.078)),
    ((0.3820, 0.0, 0.004), (0.0475, 0.032, 0.017)),
)
CLIMB_NOSE_WALL_SAFE_MARGIN_M = 0.020
CLIMB_NOSE_WALL_RESPONSE_TIME_S = 0.040
CLIMB_NOSE_WALL_DECEL_MPS2 = 8.0
CLIMB_NOSE_WALL_SCALE_M = 0.040
CLIMB_NOSE_WALL_MAX_PENALTY = 3.0
CLIMB_NOSE_WALL_CLOSING_WEIGHT = -18.0
CLIMB_NOSE_WALL_WHEEL_TOL_M = 0.045
CLIMB_NOSE_WALL_WHEEL_FORCE_THRESHOLD_N = 10.0
CLIMB_NOSE_WALL_DISENGAGE_GAP_M = 0.35

CLIMB_BODY_ROLL_WEIGHT = -10.0
CLIMB_REBOUND_DEADBAND_MPS = 0.08
CLIMB_TALL_WALL_REBOUND_DEADBAND_MPS = 0.10
CLIMB_REBOUND_L1_WEIGHT = 1.0
CLIMB_REBOUND_L2_WEIGHT = 2.0
CLIMB_REBOUND_WEIGHT = -1.8
CLIMB_ACTIVE_ZONE_REBOUND_SCALE = 8.0
CLIMB_TALL_WALL_REBOUND_SCALE = 6.0

CLIMB_LATERAL_DODGE_DEADBAND_MPS = 0.15
CLIMB_LATERAL_DODGE_WEIGHT = -1.2

CLIMB_WALL_STALL_MIN_DZ_M = 0.12
CLIMB_WALL_STALL_TOP_MARGIN_M = 0.05
CLIMB_WALL_STALL_MIN_VX_MPS = 0.48
CLIMB_WALL_STALL_VZ_SCALE = 0.8
CLIMB_WALL_STALL_WEIGHT = -8.0

CLIMB_FRONT_SYNC_MIN_DZ_M = 0.0
CLIMB_FRONT_SYNC_DEADBAND_RAD = 0.12
CLIMB_REAR_SYNC_SCALE = 0.75
CLIMB_FRONT_SYNC_WEIGHT = -2.2

CLIMB_WHEEL_HEIGHT_SYNC_DEADBAND_M = 0.03
CLIMB_WHEEL_HEIGHT_SYNC_REAR_SCALE = 0.85
CLIMB_WHEEL_HEIGHT_SYNC_WEIGHT = -16.0

CLIMB_JOINT_VEL_DEADBAND_RAD_S = 10.0
CLIMB_JOINT_VEL_EXCESS_WEIGHT = -0.10

# Jump-friendly airborne discipline: allow clean upward/forward jump flight, penalize drop/back-drift/flail
CLIMB_WHEEL_CONTACT_THRESHOLD_N = 10.0
CLIMB_AIRBORNE_MISBEHAVIOR_WEIGHT = -1.0
CLIMB_AIRBORNE_DOWN_DEADBAND_MPS = 0.05
CLIMB_AIRBORNE_BACK_DEADBAND_MPS = 0.05
CLIMB_AIRBORNE_LEG_VEL_DEADBAND_RAD_S = 5.0
CLIMB_AIRBORNE_DOWN_SCALE = 8.0
CLIMB_AIRBORNE_BACK_SCALE = 8.0
CLIMB_AIRBORNE_LEG_VEL_SCALE = 0.06
CLIMB_MAX_ASCENT_VZ_MPS = 2.25
CLIMB_MAX_DESCENT_VZ_MPS = 0.15
CLIMB_DESCENT_VZ_SCALE = 4.0
CLIMB_VZ_EXCESS_WEIGHT = -6.0

# Flat / approach / summit wheeled rolling posture discipline (exempts active climb zone)
CLIMB_FLAT_OR_SUMMIT_ORIENT_WEIGHT = -32.0
CLIMB_FLAT_OR_SUMMIT_HEIGHT_WEIGHT = -18.0
CLIMB_FLAT_OR_SUMMIT_LIN_VEL_Z_WEIGHT = -0.80
CLIMB_FLAT_OR_SUMMIT_WHEEL_AIR_WEIGHT = -0.80
CLIMB_FLAT_OR_SUMMIT_SYMMETRY_WEIGHT = -0.80
CLIMB_FLAT_OR_SUMMIT_SYMMETRY_LAT_STD = 0.35

CLIMB_HIP_POS_WEIGHT = -0.25
CLIMB_HIP_ASCENT_SCALE = 0.35
CLIMB_POSTURE_WEIGHT = -0.01
CLIMB_FLAT_SUMMIT_POSTURE_SCALE = 28.0
CLIMB_STAND_STILL_POSTURE_SCALE = 25.0
CLIMB_POSTURE_L2_SCALE = 3.0
CLIMB_FRONT_FWD_POSTURE_DEADBAND_RAD = 0.14

CLIMB_REAR_TRAILING_DEADBAND_RAD = 0.08
CLIMB_REAR_TRAILING_L1_SCALE = 0.15
CLIMB_REAR_TRAILING_ASCENT_SCALE = 0.25
CLIMB_REAR_TRAILING_WEIGHT = -12.0

CLIMB_LEG_VEL_WEIGHT = -1.0e-3
CLIMB_FLAT_SUMMIT_LEG_VEL_SCALE = 20.0

# 49.15 kg Thunder V5 torque & phased climb-aware contact penalties
CLIMB_ANG_VEL_XY_WEIGHT = -0.04
CLIMB_JOINT_TORQUE_WEIGHT = -2.0e-5
CLIMB_WHEEL_TORQUE_WEIGHT = -1.0e-4
CLIMB_JOINT_ACC_WEIGHT = -3.0e-7
CLIMB_JOINT_POWER_WEIGHT = -3.0e-5
CLIMB_LEG_STALL_TORQUE_NM = 120.0
CLIMB_LEG_NO_LOAD_VEL_RAD_S = 17.48
CLIMB_WHEEL_EFFORT_LIMIT_NM = 17.0
CLIMB_TORQUE_SATURATION_SOFT_RATIO = 0.80
CLIMB_TORQUE_SATURATION_WEIGHT = -0.35
CLIMB_OVER_PITCH_DEADBAND_RAD = math.radians(78.0)
CLIMB_OVER_PITCH_L1_SCALE = 0.25
CLIMB_OVER_PITCH_WEIGHT = -12.0
CLIMB_RAW_ACTION_DEADBAND = 18.0
CLIMB_RAW_ACTION_MAX_EXCESS = 20.0
CLIMB_RAW_ACTION_EXCESS_WEIGHT = -0.002
CLIMB_JOINT_POS_LIMITS_WEIGHT = -2.0
CLIMB_ACTION_RATE_WEIGHT = -0.01
CLIMB_ACTION_SMOOTHNESS_WEIGHT = -0.01
CLIMB_WHEEL_CONTACT_FORCE_THRESHOLD_N = 1000.0
CLIMB_WHEEL_CONTACT_FORCE_WEIGHT = -0.006

CLIMB_CONTACT_PHASE_DZ_M = 0.06

CLIMB_LEG_UNDESIRED_CONTACT_THRESHOLD_N = 15.0
CLIMB_LEG_ASCENT_CONTACT_THRESHOLD_N = 80.0
CLIMB_LEG_ASCENT_CONTACT_SCALE = 0.35
CLIMB_LEG_UNDESIRED_CONTACT_WEIGHT = -2.0
CLIMB_LEG_FORCE_EXCESS_THRESHOLD_N = 60.0
CLIMB_LEG_FORCE_EXCESS_ASCENT_THRESHOLD_N = 90.0
CLIMB_LEG_FORCE_EXCESS_LOW_MAX_N = 1000.0
CLIMB_LEG_FORCE_EXCESS_ASCENT_MAX_N = 800.0
CLIMB_LEG_FORCE_EXCESS_ASCENT_SCALE = 0.65
CLIMB_LEG_FORCE_EXCESS_WEIGHT = -0.006

CLIMB_BASE_UNDESIRED_CONTACT_THRESHOLD_N = 20.0
CLIMB_BASE_ASCENT_CONTACT_THRESHOLD_N = 90.0
CLIMB_BASE_ASCENT_CONTACT_SCALE = 0.45
CLIMB_BASE_UNDESIRED_CONTACT_WEIGHT = -5.0
CLIMB_BASE_FORCE_EXCESS_THRESHOLD_N = 40.0
CLIMB_BASE_FORCE_EXCESS_ASCENT_THRESHOLD_N = 100.0
CLIMB_BASE_FORCE_EXCESS_LOW_MAX_N = 3000.0
CLIMB_BASE_FORCE_EXCESS_ASCENT_MAX_N = 3000.0
CLIMB_BASE_FORCE_EXCESS_ASCENT_SCALE = 0.85
CLIMB_BASE_FORCE_EXCESS_WEIGHT = -0.020

# Curriculum gating & anti-forgetting anchors
CLIMB_PROMOTE_HEIGHT_RATIO = 0.85
CLIMB_DEMOTE_HEIGHT_RATIO = 0.65
CLIMB_ANCHOR_COL_COUNT = 3
CLIMB_ANCHOR_MAX_HEIGHT_M = 1.00
CLIMB_ANCHOR_MIN_UPPER_M = 0.35

CLIMB_EVAL_TERRAIN_MAP = {
    "mixed": "mixed",
    "box_ring_up": "box_ring_up",
    "stepped_high_platform": "stepped_high_platform",
    "flat": "flat",
}


def climb_level_height_m(
    level_idx: int,
    num_rows: int = CLIMB_NUM_ROWS,
    height_range: tuple[float, float] = CLIMB_HEIGHT_RANGE_M,
) -> float:
    """Return exact wall height (m) for curriculum row ``level_idx`` in ``0..num_rows-1``."""
    clamped = min(max(int(level_idx), 0), max(1, int(num_rows)) - 1)
    frac = clamped / float(max(1, int(num_rows) - 1))
    return float(height_range[0]) + frac * (float(height_range[1]) - float(height_range[0]))


def difficulty_to_row_index(difficulty: float, num_rows: int = CLIMB_NUM_ROWS) -> int:
    """Map Isaac Lab's row difficulty in [0, 1] deterministically onto row index ``0..num_rows-1``."""
    return min(max(int(float(difficulty) * int(num_rows) + 1.0e-9), 0), max(1, int(num_rows)) - 1)


def _add_box_to_list(
    boxes: list[trimesh.Trimesh],
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    top_z: float,
    bottom_z: float,
    tol: float = 1.0e-9,
) -> None:
    if x1 - x0 <= tol or y1 - y0 <= tol:
        return
    extents = (x1 - x0, y1 - y0, top_z - bottom_z)
    center = (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (top_z + bottom_z))
    boxes.append(
        trimesh.creation.box(
            extents=extents,
            transform=trimesh.transformations.translation_matrix(center),
        )
    )


def build_box_ring_up_mesh(
    size: tuple[float, float],
    platform_width: float,
    wall_height: float,
    *,
    base_thickness: float = 0.5,
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Build a watertight 4-sided raised platform ring of exact height ``wall_height`` around a z=0 pit."""
    sx, sy = float(size[0]), float(size[1])
    pw = float(platform_width)
    h = float(wall_height)
    if h <= 0.0:
        raise ValueError(f"wall_height must be positive, got {h}")
    if pw <= 0.5 or pw >= min(sx, sy) - 1.5:
        raise ValueError(f"platform_width={pw} leaves insufficient landing deck on {sx}x{sy} tile")

    bottom_z = -float(base_thickness)
    boxes: list[trimesh.Trimesh] = []
    cx0, cx1 = 0.5 * (sx - pw), 0.5 * (sx + pw)
    cy0, cy1 = 0.5 * (sy - pw), 0.5 * (sy + pw)

    _add_box_to_list(boxes, cx0, cx1, cy0, cy1, 0.0, bottom_z)
    _add_box_to_list(boxes, 0.0, sx, 0.0, cy0, h, bottom_z)
    _add_box_to_list(boxes, 0.0, sx, cy1, sy, h, bottom_z)
    _add_box_to_list(boxes, 0.0, cx0, cy0, cy1, h, bottom_z)
    _add_box_to_list(boxes, cx1, sx, cy0, cy1, h, bottom_z)

    mesh = trimesh.util.concatenate(boxes)
    origin = np.array((0.5 * sx, 0.5 * sy, 0.0), dtype=np.float64)
    return mesh, origin


def build_stepped_high_platform_mesh(
    size: tuple[float, float],
    platform_width: float,
    total_height: float,
    mid_tread_width: float = CLIMB_TERRAIN["mid_tread_width"],
    *,
    base_thickness: float = 0.5,
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Build a watertight 2-stage concentric high platform (0 -> 0.5*H -> H) for multi-push climbing."""
    sx, sy = float(size[0]), float(size[1])
    pw = float(platform_width)
    h = float(total_height)
    mw = float(mid_tread_width)
    if h <= 0.0 or mw <= 0.2:
        raise ValueError(f"Invalid stepped platform dimensions: total_height={h}, mid_tread_width={mw}")
    if pw + 2.0 * mw >= min(sx, sy) - 1.2:
        raise ValueError(f"platform_width={pw} + 2*mid_tread_width={2 * mw} too wide for {sx}x{sy} tile")

    bottom_z = -float(base_thickness)
    boxes: list[trimesh.Trimesh] = []

    def add_ring(ox0: float, ox1: float, oy0: float, oy1: float, ix0: float, ix1: float, iy0: float, iy1: float, top_z: float) -> None:
        _add_box_to_list(boxes, ox0, ox1, oy0, iy0, top_z, bottom_z)
        _add_box_to_list(boxes, ox0, ox1, iy1, oy1, top_z, bottom_z)
        _add_box_to_list(boxes, ox0, ix0, iy0, iy1, top_z, bottom_z)
        _add_box_to_list(boxes, ix1, ox1, iy0, iy1, top_z, bottom_z)

    cx0, cx1 = 0.5 * (sx - pw), 0.5 * (sx + pw)
    cy0, cy1 = 0.5 * (sy - pw), 0.5 * (sy + pw)
    mx0, mx1 = cx0 - mw, cx1 + mw
    my0, my1 = cy0 - mw, cy1 + mw

    _add_box_to_list(boxes, cx0, cx1, cy0, cy1, 0.0, bottom_z)
    add_ring(mx0, mx1, my0, my1, cx0, cx1, cy0, cy1, 0.5 * h)
    add_ring(0.0, sx, 0.0, sy, mx0, mx1, my0, my1, h)

    mesh = trimesh.util.concatenate(boxes)
    origin = np.array((0.5 * sx, 0.5 * sy, 0.0), dtype=np.float64)
    return mesh, origin


def apply_straight_command_snap(
    commands: torch.Tensor,
    straight_prob: float = CLIMB_STRAIGHT_COMMAND_PROB,
    min_vx_mps: float = 0.20,
    rand_u: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero lateral & yaw axes on a symmetric random subset of moving commands."""
    if straight_prob <= 0.0 or commands.shape[0] == 0:
        return commands
    if rand_u is None:
        rand_u = torch.rand(commands.shape[0], device=commands.device)
    snap = (commands[:, 0].abs() > float(min_vx_mps)) & (rand_u < float(straight_prob))
    zero = torch.zeros_like(commands[:, 1])
    return torch.stack(
        (
            commands[:, 0],
            torch.where(snap, zero, commands[:, 1]),
            torch.where(snap, zero, commands[:, 2]),
        ),
        dim=-1,
    )


def clamp_climb_height_scan(
    raw_scan: torch.Tensor,
    clamp_range: tuple[float, float] = CLIMB_CRITIC_HEIGHT_CLAMP,
) -> torch.Tensor:
    """Clamp raw Critic height deltas without saturating on 96-156 cm walls."""
    lo, hi = float(clamp_range[0]), float(clamp_range[1])
    return raw_scan.clamp(lo, hi)


def compute_anti_dodge_lin_vel_exp(
    lin_vel_b: torch.Tensor,
    lin_vel_w: torch.Tensor,
    cmd_xy: torch.Tensor,
    desired_yaw: torch.Tensor,
    is_heading_locked: torch.Tensor,
    std: float,
    in_climb_zone: torch.Tensor | None = None,
    flat_std: float | None = None,
) -> torch.Tensor:
    """World-heading-aligned velocity tracking on climb tiles, with optional sharper std outside climb zone."""
    err_body = torch.sum(torch.square(cmd_xy - lin_vel_b[:, :2]), dim=1)
    cy = torch.cos(desired_yaw)
    sy = torch.sin(desired_yaw)
    des_vx_w = cy * cmd_xy[:, 0] - sy * cmd_xy[:, 1]
    des_vy_w = sy * cmd_xy[:, 0] + cy * cmd_xy[:, 1]
    err_world = torch.square(des_vx_w - lin_vel_w[:, 0]) + torch.square(des_vy_w - lin_vel_w[:, 1])
    error = torch.where(is_heading_locked, err_world, err_body)
    if flat_std is not None and in_climb_zone is not None:
        eff_var = torch.where(in_climb_zone, float(std) ** 2, float(flat_std) ** 2)
        return torch.exp(-error / eff_var)
    return torch.exp(-error / (float(std) ** 2))


def compute_active_climb_zone(
    is_climb: torch.Tensor,
    on_summit: torch.Tensor,
    dz: torch.Tensor,
    local_terrain_span: torch.Tensor,
    span_threshold: float = CLIMB_ACTIVE_ZONE_SPAN_M,
    dz_threshold: float = CLIMB_ACTIVE_ZONE_DZ_M,
) -> torch.Tensor:
    """True only when actively near/climbing a vertical wall, False on flat/approach/summit."""
    near_wall_or_lifting = (local_terrain_span >= float(span_threshold)) | (dz >= float(dz_threshold))
    return is_climb & (~on_summit) & near_wall_or_lifting


def compute_absolute_height_progress(
    dz: torch.Tensor,
    target_h: torch.Tensor,
    is_climb: torch.Tensor,
    upright: torch.Tensor,
    ref_m: float = CLIMB_HEIGHT_PROGRESS_REF_M,
    on_summit: torch.Tensor | None = None,
    vel_gate: torch.Tensor | None = None,
    summit_vel_floor: float = CLIMB_SUMMIT_HEIGHT_VEL_FLOOR,
) -> torch.Tensor:
    """Convex pre-summit elevation progress (blocks wall-leaning farming) + velocity-gated summit reward."""
    pos_h = torch.clamp(target_h, min=0.0)
    clamped = torch.minimum(torch.clamp(dz, min=0.0), pos_h)
    linear_score = clamped / float(ref_m)
    ascent_frac = torch.clamp(clamped / torch.clamp(pos_h, min=0.05), min=0.0, max=1.0)
    ascent_score = linear_score * ascent_frac
    if on_summit is not None:
        if vel_gate is not None:
            floor = float(summit_vel_floor)
            summit_scale = floor + (1.0 - floor) * vel_gate
            summit_score = linear_score * summit_scale
        else:
            summit_score = linear_score
        score = torch.where(on_summit, summit_score, ascent_score)
    else:
        score = ascent_score
    return torch.where(is_climb & upright, score, torch.zeros_like(score))


def wrap_angle_pi(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angles in radians into [-pi, pi]."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


_CARDINAL_YAW_CACHE: dict[torch.device, torch.Tensor] = {}


def sample_climb_spawn_yaw(
    num_envs: int,
    *,
    device: torch.device | str = "cpu",
    straight_prob: float = CLIMB_SPAWN_STRAIGHT_PROB,
    straight_yaw_deg: float = CLIMB_SPAWN_STRAIGHT_YAW_DEG,
    oblique_yaw_range_deg: tuple[float, float] = CLIMB_SPAWN_OBLIQUE_YAW_RANGE_DEG,
) -> torch.Tensor:
    """Sample world spawn yaw on climb tiles: ``straight_prob`` near-perpendicular, else oblique."""
    if num_envs <= 0:
        return torch.empty((0,), dtype=torch.float32, device=device)
    dev = torch.device(device)
    cardinals = _CARDINAL_YAW_CACHE.get(dev)
    if cardinals is None:
        cardinals = torch.tensor([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi], dtype=torch.float32, device=dev)
        _CARDINAL_YAW_CACHE[dev] = cardinals
    wall_idx = torch.randint(0, 4, (num_envs,), device=device)
    base_yaw = cardinals[wall_idx]

    straight_lim = math.radians(float(straight_yaw_deg))
    straight_off = (torch.rand(num_envs, device=device) * 2.0 - 1.0) * straight_lim

    lo_rad = math.radians(float(oblique_yaw_range_deg[0]))
    hi_rad = math.radians(float(oblique_yaw_range_deg[1]))
    mag = lo_rad + torch.rand(num_envs, device=device) * (hi_rad - lo_rad)
    sign = torch.where(torch.rand(num_envs, device=device) < 0.5, -1.0, 1.0)
    oblique_off = sign * mag

    is_straight = torch.rand(num_envs, device=device) < float(straight_prob)
    offset = torch.where(is_straight, straight_off, oblique_off)
    return wrap_angle_pi(base_yaw + offset)


def compute_summit_success_pulse(
    root_z: torch.Tensor,
    origin_z: torch.Tensor,
    target_h: torch.Tensor,
    is_climb: torch.Tensor,
    gravity_b: torch.Tensor,
    already_reached: torch.Tensor,
    clearance_m: float = CLIMB_SUMMIT_CLEARANCE_M,
    min_upright: float = CLIMB_SUMMIT_SUCCESS_MIN_UPRIGHT,
    belly_on_summit: torch.Tensor | None = None,
    wall_recoil_m: torch.Tensor | None = None,
    recoil_decay_m: float | torch.Tensor = CLIMB_SUMMIT_RECOIL_DECAY_M,
    recoil_min_scale: float | torch.Tensor = CLIMB_SUMMIT_RECOIL_MIN_SCALE,
    height_bonus_slope: float = 0.0,
    wall_pause_s: torch.Tensor | None = None,
    pause_grace_s: float = CLIMB_SUMMIT_PAUSE_GRACE_S,
    pause_decay_s: float = CLIMB_SUMMIT_PAUSE_DECAY_S,
    pause_min_scale: float = CLIMB_SUMMIT_PAUSE_MIN_SCALE,
    yaw_err_rad: torch.Tensor | None = None,
    yaw_deadband_rad: float = CLIMB_SUMMIT_YAW_DEADBAND_RAD,
    yaw_decay_rad: float = CLIMB_SUMMIT_YAW_DECAY_RAD,
    yaw_min_scale: float = CLIMB_SUMMIT_YAW_MIN_SCALE,
    peak_base_impact_n: torch.Tensor | None = None,
    base_impact_deadband_n: float = CLIMB_SUMMIT_BASE_IMPACT_DEADBAND_N,
    base_impact_decay_n: float = CLIMB_SUMMIT_BASE_IMPACT_DECAY_N,
    base_impact_min_scale: float = CLIMB_SUMMIT_BASE_IMPACT_MIN_SCALE,
    peak_leg_impact_n: torch.Tensor | None = None,
    leg_impact_deadband_n: float = CLIMB_SUMMIT_LEG_IMPACT_DEADBAND_N,
    leg_impact_decay_n: float = CLIMB_SUMMIT_LEG_IMPACT_DECAY_N,
    leg_impact_min_scale: float = CLIMB_SUMMIT_LEG_IMPACT_MIN_SCALE,
    climb_airborne_s: torch.Tensor | None = None,
    airborne_grace_s: float = CLIMB_SUMMIT_AIRBORNE_GRACE_S,
    airborne_decay_s: float = CLIMB_SUMMIT_AIRBORNE_DECAY_S,
    airborne_min_scale: float = CLIMB_SUMMIT_AIRBORNE_MIN_SCALE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One-time milestone pulse on upright summit completion, discounted by recoil, pauses, yaw, impacts, and airborne flight."""
    upright = (-gravity_b[:, 2]) >= float(min_upright)
    on_summit_now = is_climb & upright & (root_z >= origin_z + target_h + float(clearance_m))
    if belly_on_summit is not None:
        on_summit_now = on_summit_now & belly_on_summit
    just_reached = on_summit_now & (~already_reached)
    updated_reached = already_reached | on_summit_now
    pulse = just_reached.float()
    if float(height_bonus_slope) > 0.0:
        height_scale = 1.0 + float(height_bonus_slope) * torch.clamp((target_h - 0.50) / 0.50, min=0.0)
        pulse = pulse * height_scale
    if wall_recoil_m is not None:
        decay = recoil_decay_m if isinstance(recoil_decay_m, torch.Tensor) else torch.full_like(pulse, float(recoil_decay_m))
        min_sc = recoil_min_scale if isinstance(recoil_min_scale, torch.Tensor) else torch.full_like(pulse, float(recoil_min_scale))
        safe_decay = torch.clamp(decay, min=1.0e-6)
        raw_scale = torch.exp(-torch.clamp(wall_recoil_m, min=0.0) / safe_decay)
        clean_scale = torch.where(decay > 0.0, torch.maximum(raw_scale, min_sc), torch.ones_like(pulse))
        pulse = pulse * clean_scale
    if wall_pause_s is not None and float(pause_decay_s) > 0.0:
        excess_pause = torch.clamp(wall_pause_s - float(pause_grace_s), min=0.0)
        pause_scale = torch.clamp(
            torch.exp(-excess_pause / float(pause_decay_s)),
            min=float(pause_min_scale),
        )
        pulse = pulse * pause_scale
    if yaw_err_rad is not None and float(yaw_decay_rad) > 0.0:
        excess_yaw = torch.clamp(torch.abs(wrap_angle_pi(yaw_err_rad)) - float(yaw_deadband_rad), min=0.0)
        yaw_scale = torch.clamp(
            torch.exp(-excess_yaw / float(yaw_decay_rad)),
            min=float(yaw_min_scale),
        )
        pulse = pulse * yaw_scale
    if peak_base_impact_n is not None and float(base_impact_decay_n) > 0.0:
        excess_base = torch.clamp(peak_base_impact_n - float(base_impact_deadband_n), min=0.0)
        base_scale = torch.clamp(
            torch.exp(-excess_base / float(base_impact_decay_n)),
            min=float(base_impact_min_scale),
        )
        pulse = pulse * base_scale
    if peak_leg_impact_n is not None and float(leg_impact_decay_n) > 0.0:
        excess_leg = torch.clamp(peak_leg_impact_n - float(leg_impact_deadband_n), min=0.0)
        leg_scale = torch.clamp(
            torch.exp(-excess_leg / float(leg_impact_decay_n)),
            min=float(leg_impact_min_scale),
        )
        pulse = pulse * leg_scale
    if climb_airborne_s is not None and float(airborne_decay_s) > 0.0:
        excess_air = torch.clamp(climb_airborne_s - float(airborne_grace_s), min=0.0)
        air_scale = torch.clamp(
            torch.exp(-excess_air / float(airborne_decay_s)),
            min=float(airborne_min_scale),
        )
        pulse = pulse * air_scale
    return pulse, updated_reached


def compute_on_summit_clean(
    root_z: torch.Tensor,
    origin_z: torch.Tensor,
    target_h: torch.Tensor,
    is_climb: torch.Tensor,
    gravity_b: torch.Tensor,
    target_height: float = CLIMB_TARGET_HEIGHT_M,
    clearance_m: float = CLIMB_SUMMIT_CLEARANCE_M,
    tilt_std: float = CLIMB_ON_SUMMIT_TILT_STD,
    height_std: float = CLIMB_ON_SUMMIT_HEIGHT_STD,
    belly_on_summit: torch.Tensor | None = None,
    vel_gate: torch.Tensor | None = None,
    yaw_err_rad: torch.Tensor | None = None,
    yaw_std: float = CLIMB_ON_SUMMIT_YAW_STD,
    rear_drag_rad: torch.Tensor | None = None,
    rear_drag_deadband_rad: float = CLIMB_ON_SUMMIT_REAR_DEADBAND_RAD,
    rear_drag_std: float = CLIMB_ON_SUMMIT_REAR_STD,
) -> torch.Tensor:
    """Posture-, velocity-, heading-, and rear-drag-gated summit reward encouraging clean rolling after climb."""
    on_summit = is_climb & (root_z >= origin_z + target_h + float(clearance_m)) & ((-gravity_b[:, 2]) > 0.5)
    if belly_on_summit is not None:
        on_summit = on_summit & belly_on_summit
    tilt_sq = torch.sum(torch.square(gravity_b[:, :2]), dim=1)
    rel_height = root_z - (origin_z + target_h)
    height_err_sq = torch.square(rel_height - float(target_height))
    posture_gate = torch.exp(-tilt_sq / (float(tilt_std) ** 2)) * torch.exp(
        -height_err_sq / (float(height_std) ** 2)
    )
    if vel_gate is not None:
        posture_gate = posture_gate * vel_gate
    if yaw_err_rad is not None and float(yaw_std) > 0.0:
        wrapped_yaw = wrap_angle_pi(yaw_err_rad)
        posture_gate = posture_gate * torch.exp(-torch.square(wrapped_yaw) / (float(yaw_std) ** 2))
    if rear_drag_rad is not None and float(rear_drag_std) > 0.0:
        excess_drag = torch.clamp(rear_drag_rad - float(rear_drag_deadband_rad), min=0.0)
        posture_gate = posture_gate * torch.exp(-torch.square(excess_drag) / (float(rear_drag_std) ** 2))
    return torch.where(on_summit, posture_gate, torch.zeros_like(posture_gate))


def commanded_frame_speeds_w(
    lin_vel_w: torch.Tensor,
    cmd_xy: torch.Tensor,
    desired_yaw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project world XY velocity onto commanded motion unit direction and its perpendicular."""
    cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
    safe_speed = torch.clamp(cmd_speed, min=1.0e-6)
    ux_b = cmd_xy[:, 0] / safe_speed
    uy_b = cmd_xy[:, 1] / safe_speed
    cy = torch.cos(desired_yaw)
    sy = torch.sin(desired_yaw)
    ux_w = cy * ux_b - sy * uy_b
    uy_w = sy * ux_b + cy * uy_b
    v_along = lin_vel_w[:, 0] * ux_w + lin_vel_w[:, 1] * uy_w
    v_perp = -lin_vel_w[:, 0] * uy_w + lin_vel_w[:, 1] * ux_w
    return v_along, v_perp, cmd_speed


def compute_climb_rebound_l2(
    lin_vel_w: torch.Tensor,
    cmd_xy: torch.Tensor,
    desired_yaw: torch.Tensor,
    in_climb_zone: torch.Tensor,
    deadband_mps: float | torch.Tensor = CLIMB_REBOUND_DEADBAND_MPS,
    min_cmd_mps: float = 0.20,
    wall_base_mask: torch.Tensor | None = None,
    wall_base_scale: float | torch.Tensor = 1.0,
    l1_weight: float = CLIMB_REBOUND_L1_WEIGHT,
    l2_weight: float = CLIMB_REBOUND_L2_WEIGHT,
    precomputed_speeds: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """L1+L2 backward recoil penalty against commanded direction with height-aware deadband/scale."""
    v_along, _, cmd_speed = (
        precomputed_speeds if precomputed_speeds is not None else commanded_frame_speeds_w(lin_vel_w, cmd_xy, desired_yaw)
    )
    db = deadband_mps if isinstance(deadband_mps, torch.Tensor) else float(deadband_mps)
    rebound = torch.clamp(-v_along - db, min=0.0)
    raw = float(l1_weight) * rebound + float(l2_weight) * torch.square(rebound)
    active = in_climb_zone & (cmd_speed > float(min_cmd_mps))
    pen = torch.where(active, raw, torch.zeros_like(rebound))
    if wall_base_mask is not None:
        if isinstance(wall_base_scale, torch.Tensor):
            pen = torch.where(wall_base_mask, pen * wall_base_scale, pen)
        elif float(wall_base_scale) != 1.0:
            pen = torch.where(wall_base_mask, pen * float(wall_base_scale), pen)
    return pen


def compute_climb_lateral_dodge_l2(
    lin_vel_w: torch.Tensor,
    cmd_xy: torch.Tensor,
    desired_yaw: torch.Tensor,
    is_heading_locked: torch.Tensor,
    deadband_mps: float = CLIMB_LATERAL_DODGE_DEADBAND_MPS,
    min_cmd_mps: float = 0.20,
    precomputed_speeds: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Squared uncommanded perpendicular strafing speed on climb tiles."""
    _, v_perp, cmd_speed = (
        precomputed_speeds if precomputed_speeds is not None else commanded_frame_speeds_w(lin_vel_w, cmd_xy, desired_yaw)
    )
    excess = torch.clamp(torch.abs(v_perp) - float(deadband_mps), min=0.0)
    active = is_heading_locked & (cmd_speed > float(min_cmd_mps))
    return torch.where(active, torch.square(excess), torch.zeros_like(excess))


def compute_climb_wall_stall(
    lin_vel_w: torch.Tensor,
    cmd_xy: torch.Tensor,
    desired_yaw: torch.Tensor,
    dz: torch.Tensor,
    in_climb_zone: torch.Tensor,
    min_dz_m: float = CLIMB_WALL_STALL_MIN_DZ_M,
    min_vx_mps: float = CLIMB_WALL_STALL_MIN_VX_MPS,
    min_cmd_mps: float = 0.20,
    lin_vel_z: torch.Tensor | None = None,
    target_h: torch.Tensor | None = None,
    top_margin_m: float = CLIMB_WALL_STALL_TOP_MARGIN_M,
    vz_scale: float = CLIMB_WALL_STALL_VZ_SCALE,
    precomputed_speeds: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Smooth [0, 1] penalty for stalling at wall base or hanging motionless mid-wall."""
    v_along, _, cmd_speed = (
        precomputed_speeds if precomputed_speeds is not None else commanded_frame_speeds_w(lin_vel_w, cmd_xy, desired_yaw)
    )
    v_eff = torch.clamp(v_along, min=0.0)
    if lin_vel_z is not None:
        v_eff = v_eff + float(vz_scale) * torch.clamp(lin_vel_z, min=0.0)
    elif lin_vel_w.shape[1] >= 3:
        v_eff = v_eff + float(vz_scale) * torch.clamp(lin_vel_w[:, 2], min=0.0)
    eff_min_v = torch.clamp(0.65 * cmd_speed, max=float(min_vx_mps)).clamp(min=1.0e-6)
    if target_h is not None:
        max_stall_dz = torch.clamp(target_h - float(top_margin_m), min=float(min_dz_m))
        not_at_top = dz < max_stall_dz
    else:
        not_at_top = dz < float(min_dz_m)
    stalled = in_climb_zone & (cmd_speed > float(min_cmd_mps)) & not_at_top
    deficit = torch.clamp((eff_min_v - v_eff) / eff_min_v, min=0.0, max=1.0)
    return torch.where(stalled, deficit, torch.zeros_like(deficit))


def compute_climb_bilateral_leg_sync_l2(
    tc_pos: torch.Tensor,
    actively_lifting: torch.Tensor,
    deadband_rad: float = CLIMB_FRONT_SYNC_DEADBAND_RAD,
    rear_scale: float = CLIMB_REAR_SYNC_SCALE,
) -> torch.Tensor:
    """Bilateral front & rear L/R thigh/calf mirror sync (|q_R + q_L|) strictly during upward wall lift.

    Columns in ``tc_pos`` follow ``[fr_t, fl_t, rr_t, rl_t, fr_c, fl_c, rr_c, rl_c]``.
    Under Thunder's mirrored URDF axes, symmetric left/right flexion satisfies ``q_R + q_L == 0``.
    """
    ex_ft = torch.clamp(torch.abs(tc_pos[:, 0] + tc_pos[:, 1]) - float(deadband_rad), min=0.0)
    ex_rt = torch.clamp(torch.abs(tc_pos[:, 2] + tc_pos[:, 3]) - float(deadband_rad), min=0.0)
    ex_fc = torch.clamp(torch.abs(tc_pos[:, 4] + tc_pos[:, 5]) - float(deadband_rad), min=0.0)
    ex_rc = torch.clamp(torch.abs(tc_pos[:, 6] + tc_pos[:, 7]) - float(deadband_rad), min=0.0)
    pen = (
        torch.square(ex_ft)
        + torch.square(ex_fc)
        + float(rear_scale) * (torch.square(ex_rt) + torch.square(ex_rc))
    )
    return torch.where(actively_lifting, pen, torch.zeros_like(pen))


def compute_climb_joint_vel_excess_l2(
    joint_vel: torch.Tensor,
    in_climb_zone: torch.Tensor,
    deadband_rad_s: float = CLIMB_JOINT_VEL_DEADBAND_RAD_S,
) -> torch.Tensor:
    """Deadbanded squared leg joint velocity penalty in active climb zone."""
    excess = torch.clamp(torch.abs(joint_vel) - float(deadband_rad_s), min=0.0)
    pen = torch.sum(torch.square(excess), dim=1)
    return torch.where(in_climb_zone, pen, torch.zeros_like(pen))


def compute_climb_heading_error_l2(
    heading_w: torch.Tensor,
    desired_yaw: torch.Tensor,
    is_heading_locked: torch.Tensor,
    deadband_rad: float = CLIMB_HEADING_DEADBAND_RAD,
) -> torch.Tensor:
    """Penalize squared yaw drift past ``deadband_rad`` on heading-locked climb tiles."""
    err = torch.abs(wrap_angle_pi(heading_w - desired_yaw))
    excess = torch.clamp(err - float(deadband_rad), min=0.0)
    pen = torch.square(excess)
    return torch.where(is_heading_locked, pen, torch.zeros_like(pen))


def compute_front_wheel_lead_l2(
    wheel_rel_xy: torch.Tensor,
    heading_w: torch.Tensor,
    active_approach: torch.Tensor,
    nose_tip_x_m: float = CLIMB_NOSE_TIP_X_M,
    wheel_radius_m: float = CLIMB_WHEEL_RADIUS_M,
    lead_margin_m: float = CLIMB_WHEEL_LEAD_MARGIN_M,
    l1_scale: float = 0.0,
) -> torch.Tensor:
    """Penalize front wheel tips trailing ``nose_tip_x_m + lead_margin_m`` during wall approach."""
    ch = torch.cos(heading_w).unsqueeze(1)
    sh = torch.sin(heading_w).unsqueeze(1)
    wheel_fwd_x = wheel_rel_xy[..., 0] * ch + wheel_rel_xy[..., 1] * sh
    wheel_tip_x = wheel_fwd_x + float(wheel_radius_m)
    required_tip_x = float(nose_tip_x_m) + float(lead_margin_m)
    deficit = torch.clamp(required_tip_x - wheel_tip_x, min=0.0)
    pen = torch.sum(float(l1_scale) * deficit + torch.square(deficit), dim=1)
    return torch.where(active_approach, pen, torch.zeros_like(pen))


_UNIT_BOX_SIGNS = (
    (-1.0, -1.0, -1.0),
    (-1.0, -1.0, 1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, 1.0, 1.0),
    (1.0, -1.0, -1.0),
    (1.0, -1.0, 1.0),
    (1.0, 1.0, -1.0),
    (1.0, 1.0, 1.0),
)
_BOX_EDGES = (
    (0, 1), (2, 3), (4, 5), (6, 7),
    (0, 2), (1, 3), (4, 6), (5, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
_CARDINAL_NORMALS = (
    (1.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, -1.0, 0.0),
)


def _quat_rotate_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vectors ``v`` by unit quaternions ``q`` in ``wxyz`` order."""
    q_w = q[..., :1]
    q_vec, v_b = torch.broadcast_tensors(q[..., 1:4], v)
    t = 2.0 * torch.linalg.cross(q_vec, v_b, dim=-1)
    _, t_b = torch.broadcast_tensors(q_vec, t)
    return v_b + q_w * t_b + torch.linalg.cross(q_vec, t_b, dim=-1)


def detect_front_wheel_wall_touch(
    wheel_pos_w: torch.Tensor,
    wheel_force_n: torch.Tensor,
    env_origins: torch.Tensor,
    wall_meta: torch.Tensor,
    wheel_radius_m: float = CLIMB_WHEEL_RADIUS_M,
    force_threshold_n: float = CLIMB_WHEEL_CONTACT_THRESHOLD_N,
    wall_tol_m: float = CLIMB_NOSE_WALL_WHEEL_TOL_M,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Identify which cardinal platform wall face and stage a loaded front wheel contacted."""
    rel = wheel_pos_w - env_origins.unsqueeze(1)
    kind = wall_meta[:, 0]
    r_stages = torch.stack([wall_meta[:, 1], wall_meta[:, 3]], dim=1)
    z_lo_stages = torch.stack([torch.zeros_like(kind), wall_meta[:, 2]], dim=1)
    z_hi_stages = torch.stack([wall_meta[:, 2], wall_meta[:, 4]], dim=1)
    stage_valid = torch.stack([kind >= 0.5, kind >= 1.5], dim=1)

    rx, ry, rz = rel[..., 0], rel[..., 1], rel[..., 2]
    coords = torch.stack([rx, -rx, ry, -ry], dim=-1)
    abs_other = torch.stack([ry.abs(), ry.abs(), rx.abs(), rx.abs()], dim=-1)

    r_4d = r_stages[:, None, :, None]
    z_lo_4d = z_lo_stages[:, None, :, None]
    z_hi_4d = z_hi_stages[:, None, :, None]
    sv_4d = stage_valid[:, None, :, None]
    wf_4d = wheel_force_n[:, :, None, None] > float(force_threshold_n)
    c_4d = coords[:, :, None, :]
    other_4d = abs_other[:, :, None, :]
    z_4d = rz[:, :, None, None]

    wall_err = torch.abs(r_4d - (c_4d + float(wheel_radius_m)))
    valid = (
        sv_4d
        & wf_4d
        & (wall_err <= float(wall_tol_m))
        & (z_4d >= z_lo_4d + 0.02)
        & (z_4d <= z_hi_4d + float(wheel_radius_m))
        & (other_4d <= r_4d + 0.15)
    )
    masked_err = torch.where(valid, wall_err, 1.0e4)
    n_envs = wheel_pos_w.shape[0]
    best_idx = masked_err.reshape(n_envs, 16).argmin(dim=1)
    touched = valid.reshape(n_envs, 16).any(dim=1)
    stage_idx = torch.where(touched, (best_idx // 4) % 2, 0)
    face_idx = torch.where(touched, best_idx % 4, 0)
    return touched, stage_idx, face_idx


_NOSE_GEOM_CACHE: dict[
    tuple[torch.device, torch.dtype, tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...]],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


def _get_nose_geometry_cache(
    device: torch.device,
    dtype: torch.dtype,
    nose_boxes_b: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device, dtype, nose_boxes_b)
    cached = _NOSE_GEOM_CACHE.get(key)
    if cached is not None:
        return cached
    signs = torch.tensor(_UNIT_BOX_SIGNS, dtype=dtype, device=device)  # (8, 3)
    corners_list = [
        torch.tensor(center, dtype=dtype, device=device) + signs * torch.tensor(half_ext, dtype=dtype, device=device)
        for center, half_ext in nose_boxes_b
    ]
    # Stack all boxes -> (K*8, 3) for single matmul rotation against base rotation matrix
    corners_flat = torch.cat(corners_list, dim=0)
    edge_a = torch.tensor([e[0] for e in _BOX_EDGES], dtype=torch.long, device=device)
    edge_b = torch.tensor([e[1] for e in _BOX_EDGES], dtype=torch.long, device=device)
    normals_lut = torch.tensor(_CARDINAL_NORMALS, dtype=dtype, device=device)
    cached = (corners_flat, edge_a, edge_b, normals_lut)
    _NOSE_GEOM_CACHE[key] = cached
    return cached


def compute_nose_wall_closing_penalty(
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    root_lin_vel_w: torch.Tensor,
    root_ang_vel_w: torch.Tensor,
    env_origins: torch.Tensor,
    wall_r: torch.Tensor,
    wall_z_lo: torch.Tensor,
    wall_z_hi: torch.Tensor,
    wall_face: torch.Tensor,
    active: torch.Tensor,
    nose_boxes_b: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = CLIMB_NOSE_BOXES_B,
    safe_margin_m: float = CLIMB_NOSE_WALL_SAFE_MARGIN_M,
    response_time_s: float = CLIMB_NOSE_WALL_RESPONSE_TIME_S,
    decel_mps2: float = CLIMB_NOSE_WALL_DECEL_MPS2,
    scale_m: float = CLIMB_NOSE_WALL_SCALE_M,
    max_penalty: float = CLIMB_NOSE_WALL_MAX_PENALTY,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clip both nose collision boxes to active wall height and penalize unsafe wall-normal closing."""
    device, dtype = root_pos_w.device, root_pos_w.dtype
    n_envs = root_pos_w.shape[0]
    n_boxes = len(nose_boxes_b)
    corners_flat, edge_a, edge_b, normals_lut = _get_nose_geometry_cache(device, dtype, nose_boxes_b)

    # Rotate all K*8 corners in one bmm using rotation matrix from wxyz unit quaternion.
    qw, qx, qy, qz = root_quat_w[:, 0], root_quat_w[:, 1], root_quat_w[:, 2], root_quat_w[:, 3]
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    # Columns of R^T (= rows of R): shape (N, 3, 3) -> corners_flat (K*8, 3) @ R^T
    r_mat_t = torch.stack(
        (
            torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)), dim=-1),
            torch.stack((2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)), dim=-1),
            torch.stack((2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)), dim=-1),
        ),
        dim=1,
    )
    # Use einsum (fast batched matmul without expand copy): r_w[n, m, j] = sum_i corners_flat[m, i] * r_mat_t[n, i, j]
    r_w = torch.einsum("mi,nij->nmj", corners_flat, r_mat_t)

    # Project onto wall-normal scalar directly (w x r) · n = (n x w) · r -> avoids 3D edge interpolation.
    n_dir = normals_lut[wall_face.long().clamp(0, 3)]  # (N, 3)
    n_cross_w = torch.linalg.cross(n_dir, root_ang_vel_w, dim=-1)  # (N, 3)

    rel_root = root_pos_w - env_origins
    rel_root_z = rel_root[:, 2:3]
    rel_root_n = (rel_root * n_dir).sum(dim=-1, keepdim=True)
    lin_vel_n = (root_lin_vel_w * n_dir).sum(dim=-1, keepdim=True)

    c_z = (rel_root_z + r_w[..., 2]).view(n_envs, n_boxes, 8)
    c_pn = (rel_root_n + torch.einsum("nmj,nj->nm", r_w, n_dir)).view(n_envs, n_boxes, 8)
    c_vn = (lin_vel_n + torch.einsum("nmj,nj->nm", r_w, n_cross_w)).view(n_envs, n_boxes, 8)

    z_lo = wall_z_lo[:, None, None]
    z_hi = wall_z_hi[:, None, None]
    c_valid = (c_z >= z_lo) & (c_z <= z_hi)

    za, zb = c_z[:, :, edge_a], c_z[:, :, edge_b]
    pna, pnb = c_pn[:, :, edge_a], c_pn[:, :, edge_b]
    vna, vnb = c_vn[:, :, edge_a], c_vn[:, :, edge_b]
    dz = zb - za
    dz_safe = torch.where(dz.abs() > 1.0e-7, dz, 1.0)
    dpn = pnb - pna
    dvn = vnb - vna

    cross_hi = ((za - z_hi) * (zb - z_hi)) < 0.0
    t_hi = torch.where(cross_hi, (z_hi - za) / dz_safe, 0.0).clamp(0.0, 1.0)
    pn_hi = pna + t_hi * dpn
    vn_hi = vna + t_hi * dvn

    cross_lo = ((za - z_lo) * (zb - z_lo)) < 0.0
    t_lo = torch.where(cross_lo, (z_lo - za) / dz_safe, 0.0).clamp(0.0, 1.0)
    pn_lo = pna + t_lo * dpn
    vn_lo = vna + t_lo * dvn

    pts_n = torch.cat((c_pn, pn_hi, pn_lo), dim=2).reshape(n_envs, -1)
    vels_n = torch.cat((c_vn, vn_hi, vn_lo), dim=2).reshape(n_envs, -1)
    valid = torch.cat((c_valid, cross_hi, cross_lo), dim=2).reshape(n_envs, -1)

    d_i = wall_r.unsqueeze(1) - pts_n
    u_i = torch.clamp(vels_n, min=0.0)
    inv_2a = 1.0 / (2.0 * float(decel_mps2))
    d_req_i = float(safe_margin_m) + float(response_time_s) * u_i + (u_i * u_i) * inv_2a
    pen_i = torch.clamp((d_req_i - d_i) / float(scale_m), min=0.0, max=float(max_penalty))

    has_clipped = valid.any(dim=1)
    min_gap_m = torch.where(valid, d_i, 1.0e4).amin(dim=1)
    raw_pen = torch.where(valid, pen_i, 0.0).amax(dim=1)
    penalty = torch.where(active & has_clipped, raw_pen, 0.0)
    return penalty, min_gap_m, has_clipped


def compute_rear_leg_trailing_l2(
    rear_thigh_pos: torch.Tensor,
    rear_thigh_default: torch.Tensor,
    apply_scale: torch.Tensor | float = 1.0,
    deadband_rad: float = CLIMB_REAR_TRAILING_DEADBAND_RAD,
    l1_scale: float = CLIMB_REAR_TRAILING_L1_SCALE,
) -> torch.Tensor:
    """Penalize rear thighs dragging backward past nominal pose (``sign(default) * (q - default) > 0``)."""
    backward_sweep = (rear_thigh_pos - rear_thigh_default) * torch.sign(rear_thigh_default)
    excess = torch.clamp(backward_sweep - float(deadband_rad), min=0.0)
    pen = torch.sum(float(l1_scale) * excess + torch.square(excess), dim=1)
    return pen * apply_scale


def compute_climb_airborne_misbehavior(
    wheel_forces_n: torch.Tensor,
    lin_vel_w: torch.Tensor,
    cmd_xy: torch.Tensor,
    desired_yaw: torch.Tensor,
    leg_joint_vel: torch.Tensor,
    in_climb_zone: torch.Tensor,
    force_threshold_n: float = CLIMB_WHEEL_CONTACT_THRESHOLD_N,
    down_deadband_mps: float = CLIMB_AIRBORNE_DOWN_DEADBAND_MPS,
    back_deadband_mps: float = CLIMB_AIRBORNE_BACK_DEADBAND_MPS,
    leg_vel_deadband_rad_s: float = CLIMB_AIRBORNE_LEG_VEL_DEADBAND_RAD_S,
    down_scale: float = CLIMB_AIRBORNE_DOWN_SCALE,
    back_scale: float = CLIMB_AIRBORNE_BACK_SCALE,
    leg_vel_scale: float = CLIMB_AIRBORNE_LEG_VEL_SCALE,
    min_cmd_mps: float = 0.20,
    precomputed_speeds: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Allow clean upward/forward jump flight while penalizing mid-air drop, backward drift, and leg flailing."""
    grounded = (wheel_forces_n >= float(force_threshold_n)).sum(dim=1)
    airborne = in_climb_zone & (grounded == 0)
    down_ex = torch.clamp(-lin_vel_w[:, 2] - float(down_deadband_mps), min=0.0)
    down_pen = float(down_scale) * (0.5 * down_ex + torch.square(down_ex))
    v_along, _, cmd_speed = (
        precomputed_speeds if precomputed_speeds is not None else commanded_frame_speeds_w(lin_vel_w, cmd_xy, desired_yaw)
    )
    back_ex = torch.clamp(-v_along - float(back_deadband_mps), min=0.0)
    back_pen = torch.where(
        cmd_speed > float(min_cmd_mps),
        float(back_scale) * (0.5 * back_ex + torch.square(back_ex)),
        torch.zeros_like(back_ex),
    )
    flail_ex = torch.clamp(torch.abs(leg_joint_vel) - float(leg_vel_deadband_rad_s), min=0.0)
    flail_pen = float(leg_vel_scale) * torch.sum(torch.square(flail_ex), dim=1).clamp(max=150.0)
    raw = down_pen + back_pen + flail_pen
    return torch.where(airborne, raw, torch.zeros_like(raw))


def compute_climb_vertical_vel_excess_l2(
    lin_vel_z: torch.Tensor,
    in_climb_zone: torch.Tensor,
    max_ascent_vz: float = CLIMB_MAX_ASCENT_VZ_MPS,
    max_descent_vz: float = CLIMB_MAX_DESCENT_VZ_MPS,
    descent_scale: float = CLIMB_DESCENT_VZ_SCALE,
) -> torch.Tensor:
    """Penalize explosive upward launches (>max_ascent_vz) and overshoot slams (<-max_descent_vz)."""
    up_excess = torch.clamp(lin_vel_z - float(max_ascent_vz), min=0.0)
    down_excess = torch.clamp((-lin_vel_z) - float(max_descent_vz), min=0.0)
    raw = torch.square(up_excess) + float(descent_scale) * torch.square(down_excess)
    return torch.where(in_climb_zone, raw, torch.zeros_like(raw))


def compute_climb_yaw_rate_error_l2(
    ang_vel_z: torch.Tensor,
    cmd_wz: torch.Tensor,
    is_heading_locked: torch.Tensor,
    deadband_rad_s: float = CLIMB_YAW_RATE_DEADBAND_RAD_S,
) -> torch.Tensor:
    """Penalize squared IMU yaw-rate error past ``deadband_rad_s`` on heading-locked climb tiles."""
    excess = torch.clamp(torch.abs(ang_vel_z - cmd_wz) - float(deadband_rad_s), min=0.0)
    pen = torch.square(excess)
    return torch.where(is_heading_locked, pen, torch.zeros_like(pen))


def compute_climb_wheel_height_sync_l2(
    wheel_z: torch.Tensor,
    in_climb_zone: torch.Tensor,
    deadband_m: float = CLIMB_WHEEL_HEIGHT_SYNC_DEADBAND_M,
    rear_scale: float = CLIMB_WHEEL_HEIGHT_SYNC_REAR_SCALE,
) -> torch.Tensor:
    """Penalize L/R wheel height split past ``deadband_m`` inside the active climb zone.

    Columns in ``wheel_z`` follow ``[fr_foot, fl_foot, rr_foot, rl_foot]``.
    """
    ex_f = torch.clamp(torch.abs(wheel_z[:, 0] - wheel_z[:, 1]) - float(deadband_m), min=0.0)
    ex_r = torch.clamp(torch.abs(wheel_z[:, 2] - wheel_z[:, 3]) - float(deadband_m), min=0.0)
    pen = torch.square(ex_f) + float(rear_scale) * torch.square(ex_r)
    return torch.where(in_climb_zone, pen, torch.zeros_like(pen))


def compute_phased_contact_force_excess_l1(
    forces_w_history: torch.Tensor | None,
    low_threshold_n: float,
    ascent_threshold_n: float,
    is_mid_climb: torch.Tensor,
    low_max_excess_n: float,
    ascent_max_excess_n: float,
    ascent_scale: float = 1.0,
    peak_forces: torch.Tensor | None = None,
) -> torch.Tensor:
    """Phased, capped L1 impact force excess in Newtons: strict low/flat vs relaxed mid-wall."""
    peak = peak_forces if peak_forces is not None else torch.linalg.norm(forces_w_history, dim=-1).amax(dim=1)
    low_excess = torch.clamp(peak - float(low_threshold_n), min=0.0).sum(dim=1).clamp(max=float(low_max_excess_n))
    ascent_excess = (
        torch.clamp(peak - float(ascent_threshold_n), min=0.0).sum(dim=1).clamp(max=float(ascent_max_excess_n))
        * float(ascent_scale)
    )
    return torch.where(is_mid_climb, ascent_excess, low_excess)


def compute_climb_torque_saturation_l2(
    leg_torques: torch.Tensor,
    leg_vel: torch.Tensor,
    wheel_torques: torch.Tensor,
    leg_stall_nm: float = CLIMB_LEG_STALL_TORQUE_NM,
    leg_no_load_rad_s: float = CLIMB_LEG_NO_LOAD_VEL_RAD_S,
    wheel_limit_nm: float = CLIMB_WHEEL_EFFORT_LIMIT_NM,
    soft_ratio: float = CLIMB_TORQUE_SATURATION_SOFT_RATIO,
    max_excess: float = 1.5,
) -> torch.Tensor:
    """Penalize torque exceeding soft_ratio of instantaneous DC motor & wheel limits without 1/0 blowup."""
    stall = float(leg_stall_nm)
    no_load = float(leg_no_load_rad_s)
    wheel_lim = float(wheel_limit_nm)
    ratio = float(soft_ratio)
    cap = float(max_excess)
    leg_margin = max(1.0e-3, (1.0 - ratio) * stall)
    wheel_margin = max(1.0e-3, (1.0 - ratio) * wheel_lim)
    max_leg = torch.clamp(stall * (1.0 - leg_vel / no_load), min=0.0, max=stall)
    min_leg = torch.clamp(stall * (-1.0 - leg_vel / no_load), min=-stall, max=0.0)
    pos_ex = torch.clamp((leg_torques - ratio * max_leg) / leg_margin, min=0.0, max=cap)
    neg_ex = torch.clamp((ratio * min_leg - leg_torques) / leg_margin, min=0.0, max=cap)
    leg_ex = torch.where(leg_torques >= 0.0, pos_ex, neg_ex)
    whl_ex = torch.clamp((wheel_torques.abs() - ratio * wheel_lim) / wheel_margin, min=0.0, max=cap)
    return leg_ex.square().sum(dim=1) + whl_ex.square().sum(dim=1)


def compute_climb_over_pitch_penalty(
    gravity_b: torch.Tensor,
    in_climb_zone: torch.Tensor,
    deadband_rad: float = CLIMB_OVER_PITCH_DEADBAND_RAD,
    l1_scale: float = CLIMB_OVER_PITCH_L1_SCALE,
) -> torch.Tensor:
    """Penalize excessive nose-up rearing past ``deadband_rad`` in active climb zone to prevent backward flips."""
    rear_pitch = torch.atan2(-gravity_b[:, 0], -gravity_b[:, 2])
    excess = torch.clamp(rear_pitch - float(deadband_rad), min=0.0)
    pen = float(l1_scale) * excess + torch.square(excess)
    return torch.where(in_climb_zone, pen, torch.zeros_like(pen))


def compute_climb_raw_action_excess_l2(
    raw_actions: torch.Tensor,
    deadband: float = CLIMB_RAW_ACTION_DEADBAND,
    max_excess: float = CLIMB_RAW_ACTION_MAX_EXCESS,
) -> torch.Tensor:
    """Soft L2 envelope guard penalizing raw policy actions beyond ``deadband``."""
    excess = torch.clamp(raw_actions.abs() - float(deadband), min=0.0, max=float(max_excess))
    return excess.square().sum(dim=1)


def compute_climb_level_updates(
    max_z_gain: torch.Tensor,
    target_height: torch.Tensor,
    is_climb_tile: torch.Tensor,
    terminated: torch.Tensor,
    maximum_distance: torch.Tensor,
    terrain_length: float,
    projected_move_distance: torch.Tensor,
    commanded_move_distance: torch.Tensor,
    promote_ratio: float = CLIMB_PROMOTE_HEIGHT_RATIO,
    demote_ratio: float = CLIMB_DEMOTE_HEIGHT_RATIO,
    min_commanded_distance: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Promote climb tiles on >=85% H ascent, demote below 65% H or fall, flat on >half-tile."""
    move_up_flat = (maximum_distance > (float(terrain_length) / 2.0)) & (~terminated)
    stalled_flat = (commanded_move_distance >= float(min_commanded_distance)) & (
        projected_move_distance < commanded_move_distance * 0.5
    )
    move_down_flat = (terminated | stalled_flat) & (~move_up_flat)

    climb_up = (max_z_gain >= target_height * float(promote_ratio)) & (~terminated)
    stalled_low = (commanded_move_distance >= float(min_commanded_distance)) & (
        max_z_gain < target_height * float(demote_ratio)
    )
    climb_down = (terminated | stalled_low) & (~climb_up)

    move_up = (is_climb_tile & climb_up) | ((~is_climb_tile) & move_up_flat)
    move_down = (is_climb_tile & climb_down) | ((~is_climb_tile) & move_down_flat)
    return move_up, move_down


def select_anchor_columns(
    sub_terrain_names: Sequence[str],
    proportions: Sequence[float],
    num_cols: int,
    target_name: str = "box_ring_up",
    anchor_count: int = CLIMB_ANCHOR_COL_COUNT,
) -> list[int]:
    """Pick the first ``anchor_count`` columns belonging to ``target_name`` as anti-forgetting anchors."""
    if int(anchor_count) <= 0 or int(num_cols) <= 0 or not sub_terrain_names:
        return []
    total = max(1.0e-9, sum(float(p) for p in proportions))
    cum = []
    running = 0.0
    for p in proportions:
        running += float(p) / total
        cum.append(running)
    matched: list[int] = []
    for col in range(int(num_cols)):
        edge = (col + 0.5) / float(num_cols)
        sub_idx = 0
        while sub_idx < len(cum) - 1 and edge > cum[sub_idx]:
            sub_idx += 1
        if sub_terrain_names[sub_idx] == target_name:
            matched.append(col)
    if len(matched) <= 1:
        return []
    return matched[: min(int(anchor_count), len(matched) - 1)]


def compute_anchor_level_override(
    current_levels: torch.Tensor,
    is_anchor: torch.Tensor,
    rand_levels: torch.Tensor,
    max_anchor_row: int,
) -> torch.Tensor:
    """Replace anchor-env terrain levels with uniform [0, max_anchor_row] samples leaving frontier untouched."""
    clamped = torch.clamp(rand_levels.to(dtype=current_levels.dtype, device=current_levels.device), 0, int(max_anchor_row))
    return torch.where(is_anchor, clamped, current_levels)


def sample_shared_floor_friction(
    num_envs: int,
    num_shapes: int,
    *,
    friction_range: tuple[float, float] = CLIMB_FRICTION_RANGE,
    shape_jitter_range: tuple[float, float] = CLIMB_FRICTION_SHAPE_JITTER_RANGE,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample log-uniform per-env floor friction with small per-shape jitter across regimes."""
    n_env = int(num_envs)
    n_shp = int(num_shapes)
    if n_env < 0 or n_shp < 0:
        raise ValueError(f"num_envs and num_shapes must be non-negative, got {(n_env, n_shp)}")
    lo, hi = float(friction_range[0]), float(friction_range[1])
    jit_lo, jit_hi = float(shape_jitter_range[0]), float(shape_jitter_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(jit_lo) and math.isfinite(jit_hi)):
        raise ValueError(f"Expected finite friction and jitter bounds, got {(friction_range, shape_jitter_range)}")
    if lo <= 0.0 or hi < lo or jit_lo <= 0.0 or jit_hi < jit_lo:
        raise ValueError(f"Expected 0 < lo <= hi and 0 < jit_lo <= jit_hi, got {(friction_range, shape_jitter_range)}")
    if n_env == 0 or n_shp == 0:
        return torch.empty((n_env, n_shp), device=device, dtype=dtype)
    log_lo, log_hi = math.log(lo), math.log(hi)
    base_mu = torch.exp(log_lo + (log_hi - log_lo) * torch.rand((n_env, 1), device=device, dtype=dtype))
    jitter = jit_lo + (jit_hi - jit_lo) * torch.rand((n_env, n_shp), device=device, dtype=dtype)
    return (base_mu * jitter).clamp(min=lo, max=hi)
