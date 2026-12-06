"""Pure-Python / NumPy / Torch constants and sensor-fusion geometry for Thunder Vision AME-2.

Kept free of Isaac Lab / Newton imports so every sensor extrinsic, Mid-360 rosette scan
pattern, D435i pinhole unprojection, local elevation grid scatter, modality dropout DR,
and parkour reward formula can be unit-tested offline on any machine.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from rsl_rl.ame2.modules.mapping_net import HOLE_SENTINEL

# Task IDs & experiment names
VISION_VERSION = "0.1.0"
VISION_TEACHER_TASK_ID = "Thunder-Vision-Teacher-v0"
VISION_STUDENT_TASK_ID = "Thunder-Vision-Student-v0"
VISION_TEACHER_EXPERIMENT_NAME = "thunder_vision_ame2_teacher"
VISION_STUDENT_EXPERIMENT_NAME = "thunder_vision_ame2_student"
VISION_TERRAIN_SCHEMA = "thunder_vision_ame2_v0_1_0"

# Control timing (locked 50 Hz Thunder V5 contract)
VISION_EPISODE_LENGTH_S = 24.0
VISION_RESAMPLING_TIME_S = 8.0
VISION_TEACHER_NUM_ENVS = 8192
VISION_STUDENT_NUM_ENVS = 2048
VISION_TEACHER_MAX_ITERATIONS = 15000
VISION_STUDENT_MAX_ITERATIONS = 8000
VISION_ROLLOUT_STEPS = 24
VISION_SAVE_INTERVAL = 250

# Exact Thunder V5 URDF sensor extrinsics (relative to base_link; verified from thunder_v5.urdf)
CAMERA1_POS_B = (0.4118, -0.0009, 0.0940)
CAMERA1_RPY_RAD = (-1.8724, 0.0, -1.5708)  # ROS optical frame: +Z forward pitched -17.28 deg, +X right, +Y down
CAMERA1_HEIGHT = 36
CAMERA1_WIDTH = 64
CAMERA1_HFOV_DEG = 87.0
CAMERA1_VFOV_DEG = 58.0
CAMERA1_MIN_M = 0.20
CAMERA1_MAX_M = 4.00
CAMERA1_UPDATE_PERIOD_S = 0.10  # 10 Hz

LIDAR1_POS_B = (0.3937, -0.0003, 0.0375)
LIDAR1_RPY_RAD = (-3.1416, -0.8328, 0.0)   # Livox Mid-360 front-chin tilted ~42.3 deg forward-down
LIDAR1_VFOV_DEG = (-7.0, 52.0)             # Livox Mid-360 vertical field of view in sensor frame
LIDAR1_RAYS_PER_SCAN = 4096                # Real-time training budget (Mid-360 20k table decimated cleanly)
LIDAR1_TABLE_SIZE = 65536                  # Non-repetitive rosette cycle length
LIDAR1_MIN_RANGE_M = 0.15
LIDAR1_MAX_RANGE_M = 6.00
LIDAR1_UPDATE_PERIOD_S = 0.10  # 10 Hz

# Base-frame bounding box around Thunder V5 chassis/legs for LiDAR self-occlusion filtering
LIDAR_SELF_BOX_MIN_B = (-0.50, -0.42, -0.22)
LIDAR_SELF_BOX_MAX_B = (0.44, 0.42, 0.24)

# Unified base-yaw local elevation grid fed to MappingNet (4 cm resolution)
LOCAL_MAP_X_RANGE = (-0.60, 2.40)          # 3.00 m longitudinal -> 76 cells
LOCAL_MAP_Y_RANGE = (-1.00, 1.00)          # 2.00 m lateral      -> 51 cells
LOCAL_MAP_RES_M = 0.04
LOCAL_MAP_L = int(round((LOCAL_MAP_X_RANGE[1] - LOCAL_MAP_X_RANGE[0]) / LOCAL_MAP_RES_M)) + 1  # 76
LOCAL_MAP_W = int(round((LOCAL_MAP_Y_RANGE[1] - LOCAL_MAP_Y_RANGE[0]) / LOCAL_MAP_RES_M)) + 1  # 51

# Policy elevation map queried at 50 Hz for AME-2 Attention Map Encoder (8 cm resolution)
# Covers x in [-0.80, +2.00] m (behind 0.46 m rear wheels + 2.0 m lookahead) and y in [-0.64, +0.64] m (exact L/R symmetry)
POLICY_MAP_L = 36
POLICY_MAP_W = 17
POLICY_MAP_RES_M = 0.08
POLICY_MAP_X_MID_M = 0.60
POLICY_MAP_X_SPAN_M = (POLICY_MAP_L - 1) * POLICY_MAP_RES_M  # 2.80 m -> [-0.80, +2.00]
POLICY_MAP_Y_SPAN_M = (POLICY_MAP_W - 1) * POLICY_MAP_RES_M  # 1.28 m -> [-0.64, +0.64]
POLICY_MAP_HEIGHT_CLAMP = (-2.0, 2.0)
POLICY_MAP_UNC_CLAMP = (0.0, 10.0)

# Global Probabilistic WTA map fusion settings
WTA_GLOBAL_SIZE_M = 8.0
WTA_INIT_VAR = 10.0
WTA_TAU_MIN = 0.50
WTA_OVERWRITE_DROP_M = 0.15
WTA_OVERWRITE_STD_MAX = 0.20
WTA_GROUND_REJECT_SLOPE = 0.80
WTA_RESET_FLOOR_HALF_M = 0.65
WTA_RESET_FLOOR_VAR = 0.04
WTA_VOID_STD = 2.70

# Realistic Depth + LiDAR noise, modality dropout, and odometry drift DR
DEPTH_NOISE_BASE_M = 0.010
DEPTH_NOISE_QUAD_M = 0.015
DEPTH_DROPOUT_PROB = 0.015
DEPTH_HOLE_COUNT = 2
DEPTH_HOLE_MAX_PX = 4
DEPTH_FREEZE_PROB = 0.05
DEPTH_BLACKOUT_PROB = 0.01

LIDAR_RANGE_NOISE_STD_M = 0.020
LIDAR_DROPOUT_PROB = 0.030

# Modality fusion dropout probabilities (sum = 1.0): forces graceful single-sensor fallback
FUSION_BOTH_PROB = 0.70
FUSION_LIDAR_ONLY_PROB = 0.15
FUSION_DEPTH_ONLY_PROB = 0.15

ODOM_QUERY_DRIFT_XY_M = 0.03
ODOM_QUERY_DRIFT_Z_M = 0.02
TEACHER_MAP_NOISE_STD_M = 0.025
# Official AME-2 teacher map noise curriculum (0 -> 5 cm uniform over 2000 iters) + +/-4 cm per-episode XY drift DR
TEACHER_MAP_NOISE_MAX_M = 0.05
TEACHER_MAP_XY_NOISE_M = 0.001
TEACHER_MAP_DRIFT_XY_M = 0.04
TEACHER_MAP_NOISE_CURRICULUM_STEPS = VISION_ROLLOUT_STEPS * 2000

# Observation dimensions (100% locked to Thunder V5 16-DoF contract)
# Teacher prop (56): base_lin_vel(3) + ang_vel(3) + grav(3) + cmd(3) + leg_q(12) + joint_dq(16) + last_act(16)
VISION_TEACHER_PROP_DIM = 56
# Student per-step history (50): ang_vel(3) + grav(3) + leg_q(12) + joint_dq(16) + last_act(16) (no lin_vel, no cmd)
VISION_STUDENT_HIST_STEP_DIM = 50
VISION_STUDENT_HIST_LEN = 20
VISION_CMD_DIM = 3
# Critic prop (118): teacher_prop(56) + kp(12) + kd(16) + wheel_mat(2) + joint_acc(16) + torque(16)
VISION_CRITIC_PROP_DIM = 118
# Critic contacts (17): base_link + 4*(hip, thigh, calf, foot)
VISION_CRITIC_CONTACT_DIM = 17
VISION_NUM_ACTIONS = 16

# All-terrain + parkour curriculum: 20 rows x 24 cols = 480 watertight 12 m x 12 m tiles (14 terrains)
VISION_NUM_ROWS = 20
VISION_NUM_COLS = 24
VISION_TILE_SIZE_M = (12.0, 12.0)
VISION_EDGE_GRID_RES_M = 0.05
VISION_EDGE_DROP_THRESHOLD_M = 0.14
VISION_MAX_INIT_TERRAIN_LEVEL = 2

VISION_HIGH_PLATFORM_HEIGHT_RANGE_M = (0.12, 0.90)
VISION_BOX_UP_DOWN_HEIGHT_RANGE_M = (0.12, 0.80)
VISION_BOX_UP_DOWN_RING_WIDTH_M = 2.10
VISION_CONSECUTIVE_WALLS_HEIGHT_RANGE_M = (0.14, 0.85)
VISION_CONSECUTIVE_WALLS_TIER1_WIDTH_M = 1.80
VISION_CLIMB_DOWN_HEIGHT_RANGE_M = (0.15, 0.85)
VISION_CLIMB_DOWN_PLATFORM_WIDTH_M = 3.60
VISION_GAP_WIDTH_RANGE_M = (0.12, 1.00)
VISION_GAP_MIDDLE_DECK_M = 2.00
VISION_GAP_CHASM_DEPTH_M = 1.30
VISION_STONE_WIDTH_RANGE_M = (0.80, 0.52)
VISION_STONE_GAP_RANGE_M = (0.06, 0.32)
VISION_STONE_HEIGHT_JITTER_MAX_M = 0.08
VISION_STONE_XY_JITTER_MAX_M = 0.05
VISION_STONE_CHASM_DEPTH_M = 1.10
VISION_PALLET_SLAT_WIDTH_RANGE_M = (0.42, 0.22)
VISION_PALLET_GAP_RANGE_M = (0.08, 0.22)
VISION_PALLET_HEIGHT_JITTER_MAX_M = 0.12
VISION_PALLET_CHASM_DEPTH_M = 1.10
VISION_BEAM_WIDTH_RANGE_M = (1.60, 0.85)
VISION_BEAM_GAP_LENGTH_M = 2.60
VISION_BEAM_CHASM_DEPTH_M = 1.10
VISION_DISCRETE_BOX_HEIGHT_RANGE_M = (0.04, 0.24)
VISION_CURB_HEIGHT_RANGE_M = (0.06, 0.30)
VISION_STAIR_HEIGHT_RANGE_M = (0.05, 0.24)
VISION_STAIR_TREAD_WIDTH_RANGE_M = (0.26, 0.34)
VISION_SLOPE_MAX_DEG = 35.0

VISION_TERRAIN_COL_COUNTS: dict[str, int] = {
    "flat": 2,
    "rough_slope": 2,
    "stairs_up": 2,
    "stairs_down": 2,
    "single_curb_step": 1,
    "high_platform": 3,
    "box_up_down": 2,
    "consecutive_walls": 2,
    "climb_down": 1,
    "gap": 2,
    "stepping_stones": 2,
    "pallets": 1,
    "balance_beam": 1,
    "discrete_boxes": 1,
}
VISION_TERRAIN_PROPORTIONS: dict[str, float] = {
    name: cols / float(VISION_NUM_COLS) for name, cols in VISION_TERRAIN_COL_COUNTS.items()
}

VISION_EVAL_TERRAIN_MAP: dict[str, str] = {
    name: name for name in VISION_TERRAIN_COL_COUNTS
}

# Velocity command bounds & progressive speed curriculum (balanced momentum for gap crossing & parkour)
VISION_INITIAL_CMD_RANGES = {
    "lin_vel_x": (-0.50, 0.95),
    "lin_vel_y": (-0.35, 0.35),
    "ang_vel_yaw": (-0.70, 0.70),
}
VISION_CMD_CURRICULUM_STAGES = (
    {"iter": 800, "lin_vel_x": (-1.00, 1.50), "lin_vel_y": (-0.60, 0.60), "ang_vel_yaw": (-1.10, 1.10)},
    {"iter": 3000, "lin_vel_x": (-1.50, 2.40), "lin_vel_y": (-0.80, 0.80), "ang_vel_yaw": (-1.50, 1.50)},
)
# Parkour/high-platform/chasm/stair tiles enforce forward-only lin_vel_x, ZERO lateral lin_vel_y, and small ang_vel_yaw
VISION_TERRAIN_MAX_COMMANDS = {
    "flat": {"lin_vel_x": (-1.5, 2.8), "lin_vel_y": (-0.8, 0.8), "ang_vel_yaw": (-1.5, 1.5)},
    "rough_slope": {"lin_vel_x": (0.35, 1.6), "lin_vel_y": (-0.15, 0.15), "ang_vel_yaw": (-0.80, 0.80)},
    "stairs_up": {"lin_vel_x": (0.35, 1.1), "lin_vel_y": (0.0, 0.0), "ang_vel_yaw": (-0.80, 0.80)},
    "stairs_down": {"lin_vel_x": (0.35, 1.2), "lin_vel_y": (0.0, 0.0), "ang_vel_yaw": (-0.80, 0.80)},
    "single_curb_step": {"lin_vel_x": (0.25, 1.4), "lin_vel_y": (-0.30, 0.30), "ang_vel_yaw": (-0.6, 0.6)},
    "high_platform": {"lin_vel_x": (0.35, 1.3), "lin_vel_y": (0.0, 0.0), "ang_vel_yaw": (-0.80, 0.80)},
    "box_up_down": {"lin_vel_x": (0.35, 1.3), "lin_vel_y": (0.0, 0.0), "ang_vel_yaw": (-0.80, 0.80)},
    "consecutive_walls": {"lin_vel_x": (0.35, 1.3), "lin_vel_y": (0.0, 0.0), "ang_vel_yaw": (-0.80, 0.80)},
    "climb_down": {"lin_vel_x": (0.35, 1.3), "lin_vel_y": (0.0, 0.0), "ang_vel_yaw": (-0.80, 0.80)},
    "gap": {"lin_vel_x": (0.60, 1.8), "lin_vel_y": (0.0, 0.0), "ang_vel_yaw": (-0.80, 0.80)},
    "stepping_stones": {"lin_vel_x": (0.30, 1.1), "lin_vel_y": (0.0, 0.0), "ang_vel_yaw": (-0.80, 0.80)},
    "pallets": {"lin_vel_x": (0.30, 1.1), "lin_vel_y": (0.0, 0.0), "ang_vel_yaw": (-0.80, 0.80)},
    "balance_beam": {"lin_vel_x": (0.35, 1.3), "lin_vel_y": (0.0, 0.0), "ang_vel_yaw": (-0.80, 0.80)},
    "discrete_boxes": {"lin_vel_x": (0.25, 1.3), "lin_vel_y": (-0.25, 0.25), "ang_vel_yaw": (-0.5, 0.5)},
}

# Closed-loop heading-locked directional obstacle terrains (prevents 90-deg turn-away obstacle dodging)
VISION_HEADING_LOCKED_TERRAINS: tuple[str, ...] = (
    "rough_slope",
    "stairs_up",
    "stairs_down",
    "high_platform",
    "box_up_down",
    "consecutive_walls",
    "climb_down",
    "gap",
    "stepping_stones",
    "pallets",
    "balance_beam",
)
VISION_HEADING_KP = 1.5
VISION_HEADING_MAX_WZ_RAD_S = 0.80
VISION_HEADING_JITTER_RAD = math.radians(10.0)
VISION_BEAM_HEADING_JITTER_RAD = math.radians(4.0)
VISION_MAX_HEADING_ERR_RAD = math.radians(55.0)
VISION_INSTANT_HEADING_ERR_RAD = math.radians(78.0)
VISION_HEADING_GRACE_S = 0.80
VISION_CORRIDOR_MAX_LAT_M = 1.65
VISION_STONES_MAX_LAT_M = 2.25
VISION_BEAM_MAX_LAT_M = 0.90
VISION_TILE_EXIT_MARGIN_M = 0.25
VISION_STAGNATION_TIMEOUT_S = 8.0
VISION_STAGNATION_MIN_FWD_M = 0.35
VISION_STAGNATION_MIN_CLIMB_Z_M = 0.08

# Cardinal spawn alignment sets (avoids diagonal 90-deg inner corner traps on parkour/stair/slope rings)
VISION_CARDINAL_ALIGNED_TERRAINS: tuple[str, ...] = (
    "rough_slope",
    "stairs_up",
    "stairs_down",
    "single_curb_step",
    "high_platform",
    "box_up_down",
    "consecutive_walls",
    "climb_down",
    "gap",
    "stepping_stones",
    "pallets",
)
VISION_BEAM_ALIGNED_TERRAINS: tuple[str, ...] = ("balance_beam",)
VISION_CARDINAL_YAW_JITTER_RAD = math.radians(15.0)
VISION_BEAM_YAW_JITTER_RAD = math.radians(5.0)

# Terminations & grounded climb geometry thresholds
VISION_BAD_ORIENTATION_LIMIT_RAD = 2.05  # Allows dynamic high-platform rearing (~117 deg) while rejecting flips
VISION_PIT_FALL_DEPTH_M = 0.25  # 25 cm below deck level = clean chasm fall termination without lip-graze false kills
VISION_PIT_FALL_TERRAINS: tuple[str, ...] = ("gap", "stepping_stones", "pallets", "balance_beam")
# 180 N (~37% of 49.15 kg / 482 N weight): blocks hard crashes on flat/curb/stepping_stones/pallets/gap/beam
# while exempting steep stairs, rough slopes & vertical climb walls (which keep smooth undesired_contacts + bad_orientation)
VISION_BASE_ILLEGAL_CONTACT_N = 180.0
VISION_BASE_CONTACT_EXEMPT_TERRAINS: tuple[str, ...] = (
    "rough_slope",
    "stairs_up",
    "stairs_down",
    "high_platform",
    "box_up_down",
    "consecutive_walls",
    "climb_down",
    "discrete_boxes",
)
VISION_CLIMB_SUMMIT_CLEARANCE_M = 0.30
VISION_CLIMB_DECK_MARGIN_M = 0.05
VISION_CLIMB_MIN_DECK_Z_M = 0.06
VISION_WHEEL_RADIUS_M = 0.10
VISION_CLIMB_MIN_WHEELS_CONTACT = 2
VISION_CLIMB_MIN_SUMMIT_WHEELS = 3
VISION_CLIMB_CONTACT_THRESHOLD_N = 10.0
VISION_GAP_NEAR_CHASM_DROP_M = 0.25
VISION_BOX_DROP_ZONE_M = 0.16
VISION_VOID_DROP_THRESHOLD_M = 0.25
VISION_VOID_CLEARANCE_GAP_M = 0.10
VISION_VOID_CLEARANCE_STONES_M = 0.08
VISION_CALF_MAX_RAD_GENERAL = 2.30
VISION_CALF_MAX_RAD_PARKOUR = 2.50

# Vision + parkour wheel-leg reward weights
VISION_TRACK_LIN_WEIGHT = 2.4
VISION_TRACK_YAW_WEIGHT = 1.2
VISION_CLIMB_PROGRESS_WEIGHT = 2.5
VISION_CLIMB_SUMMIT_SUCCESS_WEIGHT = 260.0
VISION_CLIMB_ON_SUMMIT_CLEAN_WEIGHT = 1.8
VISION_WHEEL_EDGE_PENALTY_WEIGHT = -1.8
VISION_PARKOUR_STALL_WEIGHT = -1.5
VISION_PARKOUR_REBOUND_WEIGHT = -1.5
VISION_BASE_HEIGHT_WEIGHT = -6.0
VISION_LIN_VEL_Z_WEIGHT = -1.0
VISION_OBSTACLE_STRIDE_WEIGHT = 6.5
VISION_OBSTACLE_TROT_WEIGHT = 0.50
VISION_CALF_OVEREXT_WEIGHT = -6.0
VISION_UNDESIRED_CONTACT_WEIGHT = -2.0

# Curriculum thresholds
VISION_CLIMB_PROMOTE_RATIO = 0.85
VISION_CLIMB_DEMOTE_RATIO = 0.50
VISION_TRAVERSE_PROMOTE_DIST_M = 4.2
VISION_GAP_PROMOTE_DIST_M = 5.20
VISION_BOX_DOWN_PROMOTE_DIST_M = 4.35
VISION_STALL_DEMOTE_RATIO = 0.40


def rpy_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return 3x3 extrinsic XYZ / intrinsic ZYX rotation matrix ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def rpy_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """Convert URDF ``rpy`` to unit quaternion ``(w, x, y, z)`` matching ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / norm, x / norm, y / norm, z / norm)


CAMERA1_QUAT_WXYZ = rpy_to_quat_wxyz(*CAMERA1_RPY_RAD)
LIDAR1_QUAT_WXYZ = rpy_to_quat_wxyz(*LIDAR1_RPY_RAD)


def generate_pinhole_camera_raydirs(
    height: int = CAMERA1_HEIGHT,
    width: int = CAMERA1_WIDTH,
    hfov_deg: float = CAMERA1_HFOV_DEG,
    vfov_deg: float = CAMERA1_VFOV_DEG,
) -> np.ndarray:
    """Return ``(H*W, 3)`` unit ray directions in ROS optical frame (``+Z`` fwd, ``+X`` right, ``+Y`` down)."""
    tan_h = math.tan(math.radians(0.5 * float(hfov_deg)))
    tan_v = math.tan(math.radians(0.5 * float(vfov_deg)))
    u = np.linspace(-tan_h, tan_h, int(width), dtype=np.float32)
    v = np.linspace(-tan_v, tan_v, int(height), dtype=np.float32)
    vv, uu = np.meshgrid(v, u, indexing="ij")
    dirs = np.stack([uu, vv, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    return dirs.astype(np.float32)


def generate_mid360_rosette_raydirs(
    num_rays: int = LIDAR1_TABLE_SIZE,
    vfov_deg: tuple[float, float] = LIDAR1_VFOV_DEG,
    seed: int = 0,
) -> np.ndarray:
    """Generate a deterministic Livox Mid-360 non-repetitive rosette unit-ray table ``(N, 3)``.

    Models Mid-360's 360-deg horizontal x [-7, +52]-deg vertical dual-prism non-repetitive
    scan sequence in sensor frame (``+Z`` up along lidar spin axis, ``+X`` forward).
    """
    n = int(num_rays)
    if n < 1:
        raise ValueError(f"num_rays must be positive, got {n}")
    t = np.arange(n, dtype=np.float64) * 5.0e-6  # 200 kHz point clock
    # Dual-frequency non-repetitive azimuth + elevation sweep spanning [-7, +52] deg
    az = (2.0 * math.pi * 10.0 * t + 0.35 * np.sin(2.0 * math.pi * 23.7 * t)) % (2.0 * math.pi)
    lo_rad = math.radians(float(vfov_deg[0]))
    hi_rad = math.radians(float(vfov_deg[1]))
    mid = 0.5 * (lo_rad + hi_rad)
    amp = 0.5 * (hi_rad - lo_rad)
    # Quasi-periodic Risley elevation wave fills every elevation band smoothly in any 0.1 s window
    phase = 2.0 * math.pi * 67.3 * t + 0.7 * np.sin(2.0 * math.pi * 11.3 * t)
    rng = np.random.default_rng(int(seed))
    jitter = rng.uniform(-0.015, 0.015, size=n)
    el = np.clip(mid + amp * np.sin(phase) + jitter, lo_rad, hi_rad)
    cos_el = np.cos(el)
    dirs = np.stack([cos_el * np.cos(az), cos_el * np.sin(az), np.sin(el)], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    return dirs.astype(np.float32)


def make_policy_grid_xy(
    length: int = POLICY_MAP_L,
    width: int = POLICY_MAP_W,
    res: float = POLICY_MAP_RES_M,
    x_mid: float = POLICY_MAP_X_MID_M,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(Xb, Yb)`` each ``(L, W)`` in base-yaw frame (meters)."""
    xs = (torch.arange(length, device=device, dtype=torch.float32) - 0.5 * (length - 1)) * float(res) + float(x_mid)
    ys = (torch.arange(width, device=device, dtype=torch.float32) - 0.5 * (width - 1)) * float(res)
    return torch.meshgrid(xs, ys, indexing="ij")


def make_local_sensor_grid_xy(
    x_range: tuple[float, float] = LOCAL_MAP_X_RANGE,
    y_range: tuple[float, float] = LOCAL_MAP_Y_RANGE,
    res: float = LOCAL_MAP_RES_M,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(Xs, Ys)`` each ``(Ls, Ws)`` in base-yaw frame (meters)."""
    xs = torch.arange(x_range[0], x_range[1] + 1e-6, res, device=device, dtype=torch.float32)
    ys = torch.arange(y_range[0], y_range[1] + 1e-6, res, device=device, dtype=torch.float32)
    return torch.meshgrid(xs, ys, indexing="ij")


def scatter_points_to_local_em(
    hits_w: torch.Tensor,
    origin_w: torch.Tensor,
    base_yaw: torch.Tensor,
    *,
    x_range: tuple[float, float] = LOCAL_MAP_X_RANGE,
    y_range: tuple[float, float] = LOCAL_MAP_Y_RANGE,
    res: float = LOCAL_MAP_RES_M,
    hole_value: float = HOLE_SENTINEL,
    z_clamp: tuple[float, float] = (-2.5, 2.0),
) -> torch.Tensor:
    """Scatter fused world 3D hits ``(B, R, 3)`` into base-yaw local EM grid ``(B, 2, Ls, Ws)``.

    Channel 0: max observed height relative to ``origin_w[:, 2]`` (``hole_value`` when empty).
    Channel 1: binary hit mask ``{0.0, 1.0}``.
    """
    b, r, _ = hits_w.shape
    device = hits_w.device
    x0, x1 = float(x_range[0]), float(x_range[1])
    y0, y1 = float(y_range[0]), float(y_range[1])
    step = float(res)
    ls = int(round((x1 - x0) / step)) + 1
    ws = int(round((y1 - y0) / step)) + 1
    num_cells = ls * ws

    rel = hits_w - origin_w.unsqueeze(1)
    c = torch.cos(base_yaw).unsqueeze(1)
    s = torch.sin(base_yaw).unsqueeze(1)
    lx = c * rel[..., 0] + s * rel[..., 1]
    ly = -s * rel[..., 0] + c * rel[..., 1]
    zr = rel[..., 2]

    valid = (
        torch.isfinite(lx)
        & torch.isfinite(ly)
        & torch.isfinite(zr)
        & (lx >= x0)
        & (lx <= x1)
        & (ly >= y0)
        & (ly <= y1)
    )
    ix = torch.round((lx - x0) / step).long().clamp(0, ls - 1)
    iy = torch.round((ly - y0) / step).long().clamp(0, ws - 1)
    cell = ix * ws + iy
    benv = torch.arange(b, device=device, dtype=torch.long).unsqueeze(1).expand(b, r)
    gidx = (benv * num_cells + cell)[valid]

    grid = torch.full((b * num_cells,), float("-inf"), device=device, dtype=hits_w.dtype)
    if gidx.numel() > 0:
        grid.scatter_reduce_(0, gidx, zr[valid], reduce="amax", include_self=True)
    grid = grid.view(b, ls, ws)
    filled = grid > float("-inf")
    z_raw = torch.where(
        filled,
        grid.clamp(min=float(z_clamp[0]), max=float(z_clamp[1])),
        torch.full_like(grid, float(hole_value)),
    )
    mask = filled.to(dtype=hits_w.dtype)
    return torch.stack([z_raw, mask], dim=1)


def apply_self_body_box_filter(
    hits_w: torch.Tensor,
    base_pos_w: torch.Tensor,
    base_rot_w_to_b: torch.Tensor,
    *,
    box_min_b: tuple[float, float, float] = LIDAR_SELF_BOX_MIN_B,
    box_max_b: tuple[float, float, float] = LIDAR_SELF_BOX_MAX_B,
) -> torch.Tensor:
    """Drop hits falling inside Thunder V5's chassis/leg self-bounding box (set to ``inf``)."""
    rel_w = hits_w - base_pos_w.unsqueeze(1)
    # base_rot_w_to_b: (B, 3, 3) mapping world vectors -> base frame
    rel_b = torch.bmm(rel_w, base_rot_w_to_b.transpose(1, 2))
    lo = hits_w.new_tensor(box_min_b).view(1, 1, 3)
    hi = hits_w.new_tensor(box_max_b).view(1, 1, 3)
    inside = ((rel_b >= lo) & (rel_b <= hi)).all(dim=-1)
    return torch.where(inside.unsqueeze(-1), torch.full_like(hits_w, float("inf")), hits_w)


def corrupt_depth_image_hits(
    hits_w: torch.Tensor,
    sensor_pos_w: torch.Tensor,
    ray_dirs_w: torch.Tensor,
    *,
    height: int = CAMERA1_HEIGHT,
    width: int = CAMERA1_WIDTH,
    min_range: float = CAMERA1_MIN_M,
    max_range: float = CAMERA1_MAX_M,
    noise_base_m: float = DEPTH_NOISE_BASE_M,
    noise_quad_m: float = DEPTH_NOISE_QUAD_M,
    dropout_prob: float = DEPTH_DROPOUT_PROB,
    hole_count: int = DEPTH_HOLE_COUNT,
    hole_max_px: int = DEPTH_HOLE_MAX_PX,
    blackout_prob: float = DEPTH_BLACKOUT_PROB,
    enable_corruption: bool = True,
) -> torch.Tensor:
    """Apply realistic D435i stereo depth noise, range gating, random holes, and blackouts to 3D hits."""
    diff = hits_w - sensor_pos_w.unsqueeze(1)
    dist = torch.linalg.norm(diff, dim=-1)
    valid = torch.isfinite(dist) & (dist >= float(min_range)) & (dist <= float(max_range))
    if not enable_corruption:
        return torch.where(valid.unsqueeze(-1), hits_w, torch.full_like(hits_w, float("inf")))

    b = hits_w.shape[0]
    sigma = float(noise_base_m) + float(noise_quad_m) * dist.clamp(0.0, float(max_range)).square()
    noisy_dist = (dist + torch.randn_like(dist) * sigma).clamp(float(min_range), float(max_range))
    noisy_hits = sensor_pos_w.unsqueeze(1) + ray_dirs_w * noisy_dist.unsqueeze(-1)

    if dropout_prob > 0.0:
        valid = valid & (torch.rand_like(dist) >= float(dropout_prob))

    if hole_count > 0 and hole_max_px > 0 and dist.shape[1] == int(height) * int(width):
        v_img = valid.view(b, int(height), int(width))
        for _ in range(int(hole_count)):
            h_sz = int(torch.randint(1, int(hole_max_px) + 1, (1,)).item())
            w_sz = int(torch.randint(1, int(hole_max_px) + 1, (1,)).item())
            r0 = int(torch.randint(0, max(1, int(height) - h_sz + 1), (1,)).item())
            c0 = int(torch.randint(0, max(1, int(width) - w_sz + 1), (1,)).item())
            v_img[:, r0 : r0 + h_sz, c0 : c0 + w_sz] = False
        valid = v_img.reshape(b, -1)

    if blackout_prob > 0.0:
        blacked = torch.rand((b, 1), device=hits_w.device) < float(blackout_prob)
        valid = valid & (~blacked)

    return torch.where(valid.unsqueeze(-1), noisy_hits, torch.full_like(noisy_hits, float("inf")))


def corrupt_lidar_hits(
    hits_w: torch.Tensor,
    sensor_pos_w: torch.Tensor,
    ray_dirs_w: torch.Tensor,
    *,
    min_range: float = LIDAR1_MIN_RANGE_M,
    max_range: float = LIDAR1_MAX_RANGE_M,
    noise_std_m: float = LIDAR_RANGE_NOISE_STD_M,
    dropout_prob: float = LIDAR_DROPOUT_PROB,
    enable_corruption: bool = True,
) -> torch.Tensor:
    """Apply Livox Mid-360 range gating, Gaussian range noise, and point dropout."""
    diff = hits_w - sensor_pos_w.unsqueeze(1)
    dist = torch.linalg.norm(diff, dim=-1)
    valid = torch.isfinite(dist) & (dist >= float(min_range)) & (dist <= float(max_range))
    if not enable_corruption:
        return torch.where(valid.unsqueeze(-1), hits_w, torch.full_like(hits_w, float("inf")))

    noisy_dist = (dist + torch.randn_like(dist) * float(noise_std_m)).clamp(float(min_range), float(max_range))
    noisy_hits = sensor_pos_w.unsqueeze(1) + ray_dirs_w * noisy_dist.unsqueeze(-1)
    if dropout_prob > 0.0:
        valid = valid & (torch.rand_like(dist) >= float(dropout_prob))
    return torch.where(valid.unsqueeze(-1), noisy_hits, torch.full_like(noisy_hits, float("inf")))


def sample_modality_dropout(
    num_envs: int,
    device: torch.device | str = "cpu",
    *,
    both_prob: float = FUSION_BOTH_PROB,
    lidar_only_prob: float = FUSION_LIDAR_ONLY_PROB,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample per-env ``(use_depth, use_lidar)`` boolean masks forcing graceful single-sensor fallback."""
    u = torch.rand(int(num_envs), device=device)
    use_both = u < float(both_prob)
    lidar_only = (u >= float(both_prob)) & (u < float(both_prob) + float(lidar_only_prob))
    depth_only = ~(use_both | lidar_only)
    return (use_both | depth_only), (use_both | lidar_only)


def compute_grounded_climb_rewards(
    root_z: torch.Tensor,
    origin_z: torch.Tensor,
    wheel_z: torch.Tensor,
    wheel_contact: torch.Tensor,
    wall_height: torch.Tensor,
    is_climb_tile: torch.Tensor,
    max_achieved_z: torch.Tensor,
    summit_reached: torch.Tensor,
    *,
    deck_margin_m: float = VISION_CLIMB_DECK_MARGIN_M,
    min_deck_z_m: float = VISION_CLIMB_MIN_DECK_Z_M,
    summit_clearance_m: float = VISION_CLIMB_SUMMIT_CLEARANCE_M,
    min_wheels_contact: int = VISION_CLIMB_MIN_WHEELS_CONTACT,
    min_summit_wheels: int = VISION_CLIMB_MIN_SUMMIT_WHEELS,
    wheel_radius_m: float = VISION_WHEEL_RADIUS_M,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch 4-wheel grounded climb progress (40% front / 60% rear) & true all-wheel summit success."""
    active = is_climb_tile & (wall_height > float(min_deck_z_m))
    # Subtract wheel radius so flat-floor spawn (hub z = +0.10 m) measures 0.00 m contact patch height
    wheel_rel_z = (wheel_z - float(wheel_radius_m)) - origin_z.unsqueeze(1)
    grounded = wheel_contact.bool()
    n_grounded = grounded.sum(dim=1)
    valid_support = active & (n_grounded >= int(min_wheels_contact))

    # Canonical wheel order: [0:FR, 1:FL, 2:RR, 3:RL]. Require rear wheels to ascend for 60% of progress!
    front_z = wheel_rel_z[:, :2].clamp_min(0.0).mean(dim=1)
    rear_z = wheel_rel_z[:, 2:].clamp_min(0.0).mean(dim=1)
    blended_z = 0.40 * front_z + 0.60 * rear_z
    support_z = torch.where(valid_support, blended_z, torch.zeros_like(blended_z))
    clamped_z = torch.minimum(support_z, wall_height)
    delta_z = (clamped_z - max_achieved_z).clamp_min(0.0)
    new_max_z = torch.where(active, torch.maximum(max_achieved_z, clamped_z), max_achieved_z)
    progress_rew = torch.where(active, delta_z / wall_height.clamp_min(0.10), torch.zeros_like(delta_z))

    # True summit requires >= 3 wheels planted on top deck AND ALL 4 wheels (incl. airborne!) cleared above wall_h - 8 cm
    min_all_wheel_z = wheel_rel_z.min(dim=1).values
    on_deck_wheels = (grounded & (wheel_rel_z >= (wall_height.unsqueeze(1) - float(deck_margin_m)))).sum(dim=1)
    on_summit_now = (
        active
        & (on_deck_wheels >= int(min_summit_wheels))
        & ((root_z - origin_z) >= (wall_height + float(summit_clearance_m)))
        & (min_all_wheel_z >= (wall_height - float(deck_margin_m) - 0.03))
    )
    first_summit = on_summit_now & (~summit_reached)
    new_summit = summit_reached | on_summit_now
    summit_bonus = first_summit.to(dtype=root_z.dtype)
    on_summit_clean = on_summit_now.to(dtype=root_z.dtype)
    return progress_rew, summit_bonus, on_summit_clean, new_max_z, new_summit


def compute_chasm_wheel_wall_penalty(
    wheel_z: torch.Tensor,
    origin_z: torch.Tensor,
    wheel_contact: torch.Tensor,
    dip_margin_m: torch.Tensor,
    *,
    over_void: torch.Tensor | None = None,
    void_clearance_m: torch.Tensor | None = None,
    wheel_radius_m: float = VISION_WHEEL_RADIUS_M,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Penalize low-dragging airborne wheels over chasm voids, below-deck dips, and vertical chasm wall hits.

    Returns ``(penalty, below_deck_mask)`` where ``penalty`` has shape ``(N,)`` and
    ``below_deck_mask`` has shape ``(N, 4)``. Set ``dip_margin_m = 1e6`` on non-pit terrains to disable.
    """
    wheel_bottom_rel = (wheel_z - float(wheel_radius_m)) - origin_z.unsqueeze(1)
    margin = dip_margin_m.unsqueeze(1)
    dip = (-(wheel_bottom_rel + margin)).clamp_min(0.0)
    below_deck = wheel_bottom_rel < (-margin)
    wall_hit = wheel_contact.bool() & below_deck

    void_pen = torch.zeros_like(wheel_bottom_rel)
    if over_void is not None and void_clearance_m is not None:
        tgt = void_clearance_m.unsqueeze(1)
        airborne_over_void = over_void.bool() & (~wheel_contact.bool()) & (tgt > 0.0)
        deficit = (tgt - wheel_bottom_rel).clamp_min(0.0)
        raw_void = (deficit * 6.0 + (deficit * 8.0).square()).clamp(max=3.5)
        void_pen = torch.where(airborne_over_void, raw_void, void_pen)

    per_wheel = (dip * 8.0).clamp(max=2.0) + wall_hit.to(dtype=wheel_z.dtype) * 3.0 + void_pen
    return per_wheel.sum(dim=1), below_deck


def compute_calf_overextension_penalty(
    calf_pos: torch.Tensor,
    max_calf_rad: torch.Tensor,
) -> torch.Tensor:
    """Quadratic barrier preventing straight-leg stilt over-extension (|q_calf| > max_calf_rad; POSE is 1.96 rad)."""
    excess = (calf_pos.abs() - max_calf_rad.unsqueeze(1)).clamp_min(0.0)
    return excess.square().sum(dim=1).clamp(max=4.0)


def snap_cardinal_yaw(
    raw_yaw: torch.Tensor,
    mask: torch.Tensor,
    jitter_rad: float,
) -> torch.Tensor:
    """Snap ``raw_yaw`` on ``mask`` entries to nearest cardinal direction ``k * pi/2`` plus uniform jitter."""
    if not bool(mask.any()):
        return raw_yaw
    half_pi = 0.5 * math.pi
    cardinal = torch.round(raw_yaw / half_pi) * half_pi
    jitter = (torch.rand_like(raw_yaw) * 2.0 - 1.0) * float(jitter_rad)
    snapped = torch.atan2(torch.sin(cardinal + jitter), torch.cos(cardinal + jitter))
    return torch.where(mask, snapped, raw_yaw)


def apply_teacher_map_drift_and_noise(
    coords: torch.Tensor,
    z_grid: torch.Tensor,
    *,
    step_counter: int,
    drift_xy_m: torch.Tensor | None = None,
    x_span_m: float = POLICY_MAP_X_SPAN_M,
    y_span_m: float = POLICY_MAP_Y_SPAN_M,
    max_z_noise_m: float = TEACHER_MAP_NOISE_MAX_M,
    max_xy_noise_m: float = TEACHER_MAP_XY_NOISE_M,
    curriculum_steps: int = TEACHER_MAP_NOISE_CURRICULUM_STEPS,
    z_clamp: tuple[float, float] = POLICY_MAP_HEIGHT_CLAMP,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply official AME-2 per-episode XY map drift DR and 0->5 cm linear noise curriculum.

    ``coords`` has shape ``(N, L, W, 2)`` (normalized ``[-1, 1]``) and ``z_grid`` has shape
    ``(N, L, W, 1)``. Keeps the shared RayCaster clean for the Critic and height rewards.
    """
    n, length, width, _ = z_grid.shape
    progress = 1.0 if curriculum_steps <= 0 else min(max(float(step_counter), 0.0) / float(curriculum_steps), 1.0)

    z_out = z_grid
    if drift_xy_m is not None and progress > 0.0:
        # Scale XY drift with the same 0->1 curriculum so narrow stepping-stone gaps are crisp early on
        eff_drift = drift_xy_m * progress
        # grid_sample expects last dim = (col=Y, row=X) in [-1, 1]
        base_x = torch.linspace(-1.0, 1.0, length, device=z_grid.device, dtype=z_grid.dtype)
        base_y = torch.linspace(-1.0, 1.0, width, device=z_grid.device, dtype=z_grid.dtype)
        gx, gy = torch.meshgrid(base_x, base_y, indexing="ij")
        d_gx = (2.0 * eff_drift[:, 0] / max(float(x_span_m), 1e-6)).view(n, 1, 1)
        d_gy = (2.0 * eff_drift[:, 1] / max(float(y_span_m), 1e-6)).view(n, 1, 1)
        sample_grid = torch.stack([gy.unsqueeze(0) + d_gy, gx.unsqueeze(0) + d_gx], dim=-1)
        z_sampled = F.grid_sample(
            z_grid.permute(0, 3, 1, 2),
            sample_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        z_out = z_sampled.permute(0, 2, 3, 1)

    c_out = coords
    if progress > 0.0:
        z_amp = float(max_z_noise_m) * progress
        if z_amp > 0.0:
            z_out = z_out + (2.0 * torch.rand_like(z_out) - 1.0) * z_amp
        xy_amp = float(max_xy_noise_m) * progress
        if xy_amp > 0.0:
            c_out = c_out + (2.0 * torch.rand_like(c_out) - 1.0) * xy_amp

    z_out = z_out.clamp(float(z_clamp[0]), float(z_clamp[1]))
    return c_out, z_out


def compute_heading_lock_wz(
    current_yaw: torch.Tensor,
    target_heading: torch.Tensor,
    *,
    kp: float = VISION_HEADING_KP,
    max_wz: float = VISION_HEADING_MAX_WZ_RAD_S,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-loop heading error & clamped yaw-rate command pulling the robot onto ``target_heading``."""
    err = torch.atan2(torch.sin(target_heading - current_yaw), torch.cos(target_heading - current_yaw))
    wz = (float(kp) * err).clamp(-float(max_wz), float(max_wz))
    return wz, err.abs()


def compute_corridor_projection(
    offset_xy: torch.Tensor,
    travel_axis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose ``offset_xy`` into signed forward progress along ``travel_axis`` and unsigned lateral drift."""
    forward = (offset_xy * travel_axis).sum(dim=-1)
    lateral = (offset_xy[:, 0] * travel_axis[:, 1] - offset_xy[:, 1] * travel_axis[:, 0]).abs()
    return forward, lateral
