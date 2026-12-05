"""Pure-Python / NumPy / Torch constants and math helpers for Thunder Locomotion v0.0.1.

Kept free of Isaac Lab / Newton imports so every formula, curriculum rule,
IMU tilt-bias transform, and exact watertight stair mesh builder can be
unit-tested offline on any machine.
"""
from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
import torch

# Release version, task & schema identifiers
VERSION = "0.0.1"
LOCOMOTION_TASK_ID = "Thunder-Locomotion-v0"
LEGACY_TASK_ID = "Thunder-Newpose-Newton3-v0"
EXPERIMENT_NAME = "thunder_locomotion"
TERRAIN_SCHEMA = "thunder_locomotion_v0_0_1"
PHYSICS_SCHEMA = "newton_mjwarp_triangle_v1"

# PPO / MoE-CTS anti-divergence & blind-student balance (learned from lope_rl_lab)
ENTROPY_COEF = 0.005          # Prevents scalar action noise std divergence (was 0.01 -> std 40.55)
TEACHER_ENV_RATIO = 0.5       # 50/50 split gives blind Student 2x rollout samples (was 0.75)

# Sim2Real domain randomization & solver headroom (learned from lope_rl_lab)
FRICTION_RANGE = (0.35, 2.0)  # Raises minimum friction off steep 40-deg downslope sliding threshold (was 0.25..2.0)
FRICTION_SHAPE_JITTER_RANGE = (0.95, 1.05)  # Subtle per-tire tolerance without artificial left/right tearing
TERRAIN_PASSTHROUGH_FRICTION = 0.01  # Newton MJWarp takes max(geom1, geom2) when priority ties; 0.01 lets <1.0 robot DR pass through
IMU_TILT_BIAS_RAD = 0.04      # Per-episode +-2.3 deg IMU mounting bias on projected_gravity_b
SOLVER_NJMAX = 512            # Headroom for multi-link sharp-stair Newton contacts (was 300)

# Initial curriculum & 49.15 kg Thunder V5 contact/torque scaling (measured across 7 Newton terrains)
MAX_INIT_TERRAIN_LEVEL = 1    # Start on L0-L1 (5-7 cm) so POSE stabilizes before climbing to L9
CONTACT_FORCE_THRESHOLD_N = 1000.0  # ~2.07x static weight (482 N): clears L7/L9 p99.5 (828-889 N), guards >100 kgf/wheel impacts
UNDESIRED_CONTACT_THRESHOLD_N = 50.0  # Standard binary count (no 4x+F/100 amplification); filters light Newton edge rubs (< Go2's 110 N)
UNDESIRED_CONTACT_SMOOTH_THRESHOLD_N = 10.0  # Catch gentle thigh/knee slope drags on flat and 40-deg ramps
UNDESIRED_CONTACT_SMOOTH_SCALE = 2.0
UNDESIRED_CONTACT_WEIGHT = -1.0
UNDESIRED_CONTACT_FINAL_WEIGHT = -2.0
UNDESIRED_CONTACT_FINAL_UPDATE = 5000
FRESH_JOINT_TORQUES_L2_WEIGHT = -2.0e-5  # Scaled for 49.15 kg / 120 Nm legs (was -6e-5 copied from 15 kg Go2)
FRESH_WHEEL_TORQUES_L2_WEIGHT = -1.5e-4  # Lowered 5x from -7.5e-4 so 40-deg slope traction isn't penalized 4x more than legs

# All-terrain slight inward hip tuck (0.08 rad) + outward/over-inward barriers, deadbanded anti-rearing, flat levelness, and yaw tracking
FRESH_HIP_POS_PENALTY_WEIGHT = -0.25     # Active on all terrains; centers hips on a subtle 4.6 deg inward stance
FRESH_HIP_TUCK_TARGET_RAD = 0.08         # Subtle inward adduction target (+0.08 rad ~ 4.6 deg; matches 0.4500 m static FK)
FRESH_HIP_STRAIGHT_SCALE = 2.5           # Tightens straight walking & smooth slopes while relaxing smoothly on turns
FRESH_HIP_LATERAL_STD = 0.35             # Smooth Gaussian relaxation over sqrt(vy^2 + (0.5*wz)^2)
FRESH_HIP_L2_SCALE = 2.0                 # Quadratic gradient around 0.08 rad tuck target
FRESH_HIP_OUTWARD_L1_SCALE = 1.5         # Extra L1 slope whenever splayed outward past vertical 0.0 rad
FRESH_HIP_OUTWARD_L2_SCALE = 6.0         # Steep quadratic wall past vertical 0.0 rad (suppresses outward leg splay on stairs)
FRESH_HIP_OVER_INWARD_RAD = 0.14         # Guard threshold (8.0 deg) above which further inward pinching is quadratic-penalized
FRESH_HIP_OVER_INWARD_L2_SCALE = 4.0     # Quadratic wall past 0.14 rad inward adduction to prevent knee-knocking/over-pinching
FRESH_EXCESS_TILT_WEIGHT = -8.0          # Quadratic penalty only beyond pitch > 42 deg or roll > 10 deg
FRESH_MAX_PITCH_DEG = 42.0               # Clears 40-deg ramps & parallel L9 stairs straight-on (38 deg caused ramp crabbing)
FRESH_MAX_ROLL_DEG = 10.0                # Headroom for lateral stairs & 20 cm boxes while guarding against roll
FRESH_FLAT_ORIENTATION_L2_WEIGHT = -5.0  # Keeps chassis flat/level at high speed on flat without resisting 40-deg slopes
FRESH_TRACK_YAW_STD = 0.35               # 2x sharper restoring gradient vs slow yaw drift on L9 stairs/slopes (was 0.5)

# Wheeled-legged rolling suspension discipline (hold tight posture on flat/slopes/stairs_down without restricting climb)
FRESH_JOINT_POS_PENALTY_WEIGHT = -0.01       # 1x moving baseline on stairs_up/boxes/rough/wave
FRESH_FLAT_POSTURE_SCALE = 20.0              # -0.20 on flat while moving (holds symmetrical POSE even at 2+ m/s)
FRESH_STAND_STILL_POSTURE_SCALE = 25.0       # -0.25 on flat while standing
FRESH_SLOPE_POSTURE_SCALE = 15.0             # -0.15 on slopes (holds symmetric knee clearance on 40-deg ramps)
FRESH_STAIRS_DOWN_POSTURE_SCALE = 4.0        # -0.04 on stairs_down (replaces leg flailing with compliant wheel step-downs)
FRESH_POSTURE_L2_SCALE = 3.0                 # Quadratic thigh/calf posture term breaking asymmetric multi-frame lock-in
FRESH_SMOOTH_SYMMETRY_WEIGHT = -0.80         # Explicit L/R sagittal mirror symmetry on flat & smooth slopes (gated down on turns)
FRESH_SMOOTH_SYMMETRY_LAT_STD = 0.35         # Smooth Gaussian relaxation over sqrt(vy^2 + (0.5*wz)^2)
FRESH_LEG_JOINT_VEL_L2_WEIGHT = -1.0e-3      # 1x light global damping on stairs/boxes/rough/wave (~-0.05/s on L9 stairs)
FRESH_SMOOTH_LEG_VEL_SCALE = 20.0            # -0.02 on flat & smooth slopes (allows static slope lean, kills 1.75 Hz pumping)

# Smooth-terrain 4-wheel traction, stair-descent grounding, surface-normal height ref, and obstacle stepping cadence
FRESH_SMOOTH_WHEEL_AIR_WEIGHT = -1.00        # Per airborne wheel (<10 N) on flat (-1.00/wheel pins all 4 wheels at high speed)
FRESH_SLOPE_WHEEL_AIR_SCALE = 0.15           # -0.15 per airborne wheel on 40-deg slopes (avoids forcing uphill lunge to keep load)
FRESH_STAIRS_DOWN_WHEEL_AIR_SCALE = 0.20     # -0.20 per airborne wheel on stairs_down (kills 0-wheel jumps down steps)
FRESH_WHEEL_CONTACT_THRESHOLD_N = 10.0       # Normal force threshold (N) distinguishing grounded vs airborne wheel
FRESH_TARGET_HEIGHT = 0.450                  # Normal clearance (m) matching exact 0.08 rad inward-tuck static FK height (0.4500 m)
FRESH_HEIGHT_TOLERANCE = 0.020               # Deadband [0.430, 0.470] m preventing crouch-collapse on 40-deg downslopes
FRESH_HEIGHT_FINAL_SCALE = 15.0              # Base-height curriculum ramps from 1x (-1.0) to 15x (-15.0)
FRESH_HEIGHT_MAX_REF_SPEED = 1.2             # Clears 0.964 m/s vertical terrain rate at 1.5 m/s on 40-deg slopes
FRESH_HEIGHT_MAX_REF_LAG = 0.15
FRESH_HEIGHT_MIN_NORMAL_COS = math.cos(math.radians(45.0))
FRESH_OBSTACLE_TROT_WEIGHT = 0.25            # +0.25 for crisp 2-beat diagonal trot on climbing obstacles (excludes stairs_down)
FRESH_OBSTACLE_STRIDE_WEIGHT = 4.0           # Touchdown bonus (scaled for 50 Hz step_dt=0.02s -> ~+0.08..+0.15/s) for clean strides
FRESH_OBSTACLE_STRIDE_MIN_S = 0.12           # Filters <120 ms riser-scuffing micro-hops
FRESH_OBSTACLE_STRIDE_MAX_S = 0.32           # Caps bonus at 0.20 s above min to prevent exaggerated leaping

# Exact GB building-code randomized stair treads (m), avoiding fixed 30 cm overfitting
STAIR_STEP_WIDTH_DEFAULT = 0.30
STAIR_STEP_WIDTH_RANGE = (0.26, 0.30)

# Stair command bounds, hold time, and sub-terrain proportions
# Prevents 1.41 m/s 45-deg corner slams and 5 s mid-climb reversals on 90-deg box-ring stairs
STAIR_COMMAND_RANGES = {
    "lin_vel_x": (-0.6, 1.0),
    "lin_vel_y": (-0.5, 0.5),
    "ang_vel_yaw": (-1.0, 1.0),
}
STAIR_COMMAND_RESAMPLING_TIME_S = 10.0
FLAT_PROPORTION = 0.15
BOXES_PROPORTION = 0.10
STAIRS_UP_PROPORTION = 0.20
RANDOM_ROUGH_PROPORTION = 0.10

# Evaluation terrain aliases accepted by CLI & playback env
EVAL_TERRAIN_MAP = {
    "flat": "flat",
    "stairs_up": "pyramid_stairs_inv",
    "stairs_down": "pyramid_stairs",
    "boxes": "boxes",
    "random_rough": "random_rough",
    "slope_down": "hf_pyramid_slope",
    "slope_up": "hf_pyramid_slope_inv",
    "wave": "wave",
}

# Warmstart speed curriculum catch-up slope: total advance <= (1 + 5) = 6x eff iters per update (<= +0.60 m/s per 1k iters)
WARMSTART_SPEED_CATCHUP_RATE = 5.0
WARMSTART_MAX_INITIAL_LR = 5.0e-5
WARMSTART_MIN_INITIAL_LR = 1.0e-5
WARMSTART_DEFAULT_CRITIC_WARMUP_ITERS = 15

_CMD_AXES = ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")


def sample_shared_floor_friction(
    num_envs: int,
    num_shapes: int,
    *,
    friction_range: tuple[float, float] = FRICTION_RANGE,
    shape_jitter_range: tuple[float, float] = FRICTION_SHAPE_JITTER_RANGE,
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


def resolve_warmstart_initial_lr(
    saved_lr: float | None,
    configured_lr: float,
    override_lr: float | None = None,
    *,
    min_lr: float = WARMSTART_MIN_INITIAL_LR,
    max_lr: float = WARMSTART_MAX_INITIAL_LR,
) -> float:
    """Return a safe warmstart learning rate that avoids cold-Adam 1e-3 shocks."""
    if override_lr is not None:
        val = float(override_lr)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"warmstart_lr must be finite and positive, got {override_lr!r}")
        return val
    if saved_lr is not None and math.isfinite(float(saved_lr)) and float(saved_lr) > 0.0:
        base = float(saved_lr)
    else:
        base = float(configured_lr)
    if not math.isfinite(base) or base <= 0.0:
        raise ValueError(f"configured_lr must be finite and positive, got {configured_lr!r}")
    return max(float(min_lr), min(base, float(max_lr)))


def effective_speed_curriculum_iter(
    local_iteration: float,
    prior_updates: int = 0,
    speed_start_iter: float = 0.0,
    catchup_rate: float = WARMSTART_SPEED_CATCHUP_RATE,
) -> float:
    """Compute effective speed-curriculum iteration with bounded catch-up after warmstarts."""
    if isinstance(prior_updates, bool) or not isinstance(prior_updates, int) or prior_updates < 0:
        raise ValueError(f"prior_updates must be a non-negative integer, got {prior_updates!r}")
    local_val = float(local_iteration)
    start_val = float(speed_start_iter)
    rate_val = float(catchup_rate)
    if not math.isfinite(local_val) or not math.isfinite(start_val) or not math.isfinite(rate_val):
        raise ValueError("curriculum iteration parameters must be finite")
    if start_val < 0.0 or rate_val < 0.0:
        raise ValueError("speed_start_iter and catchup_rate must be non-negative")
    t = max(0.0, local_val)
    prior_val = float(prior_updates)
    if prior_val <= start_val:
        return start_val + t
    return min(prior_val + t, start_val + (1.0 + rate_val) * t)


def interpolate_command_ranges(
    current_iteration: float,
    initial_ranges: dict[str, tuple[float, float]],
    stages: Sequence[dict],
) -> dict[str, tuple[float, float]]:
    """Linearly interpolate velocity command bounds across curriculum milestone iterations."""
    knots = [{"iter": 0.0, **{axis: tuple(initial_ranges[axis]) for axis in _CMD_AXES}}]
    for stage in sorted(stages, key=lambda item: float(item["iter"])):
        prev = knots[-1]
        entry = {"iter": float(stage["iter"])}
        for axis in _CMD_AXES:
            entry[axis] = tuple(stage.get(axis, prev[axis]))
        if entry["iter"] == prev["iter"]:
            knots[-1] = entry
        else:
            knots.append(entry)

    it = float(current_iteration)
    if it <= knots[0]["iter"]:
        return {axis: (float(knots[0][axis][0]), float(knots[0][axis][1])) for axis in _CMD_AXES}
    if it >= knots[-1]["iter"]:
        return {axis: (float(knots[-1][axis][0]), float(knots[-1][axis][1])) for axis in _CMD_AXES}

    for left, right in zip(knots[:-1], knots[1:]):
        if left["iter"] <= it <= right["iter"]:
            span = max(right["iter"] - left["iter"], 1.0e-9)
            alpha = (it - left["iter"]) / span
            return {
                axis: (
                    float(left[axis][0] + alpha * (right[axis][0] - left[axis][0])),
                    float(left[axis][1] + alpha * (right[axis][1] - left[axis][1])),
                )
                for axis in _CMD_AXES
            }
    return {axis: (float(knots[-1][axis][0]), float(knots[-1][axis][1])) for axis in _CMD_AXES}


def compute_terrain_level_updates(
    maximum_distance: torch.Tensor,
    terrain_length: float,
    terminated: torch.Tensor,
    projected_move_distance: torch.Tensor,
    commanded_move_distance: torch.Tensor,
    min_commanded_distance: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Yaw-aware clean-climb curriculum rule (ported from lope_rl_lab).

    Promotion requires crossing half the usable tile length without early termination.
    Demotion triggers on early termination (falls/leg-contact failure) or genuine
    stalling along the commanded XY direction, preventing false demotions on curved yaw paths.
    """
    move_up = (maximum_distance > (terrain_length / 2.0)) & (~terminated)
    stalled = (commanded_move_distance >= min_commanded_distance) & (
        projected_move_distance < commanded_move_distance * 0.5
    )
    move_down = (terminated | stalled) & (~move_up)
    return move_up, move_down


def apply_gravity_tilt_bias(
    gravity_b: torch.Tensor,
    roll_rad: torch.Tensor,
    pitch_rad: torch.Tensor,
) -> torch.Tensor:
    """Rotate body-frame projected gravity by a per-episode IMU roll/pitch mounting bias.

    Applies Ry(pitch) followed by Rx(roll), preserving exact unit norm ||g|| == 1.
    """
    cr, sr = torch.cos(roll_rad), torch.sin(roll_rad)
    cp, sp = torch.cos(pitch_rad), torch.sin(pitch_rad)
    gx, gy, gz = gravity_b[:, 0], gravity_b[:, 1], gravity_b[:, 2]
    x1 = cp * gx + sp * gz
    y1 = gy
    z1 = -sp * gx + cp * gz
    x2 = x1
    y2 = cr * y1 - sr * z1
    z2 = sr * y1 + cr * z1
    return torch.stack((x2, y2, z2), dim=-1)


def build_exact_stairs_mesh(
    size: tuple[float, float],
    border_width: float,
    platform_width: float,
    step_width: float,
    step_height: float,
    *,
    inverted: bool,
    base_thickness: float = 0.1,
):
    """Build exact 90-deg concentric box-ring stairs without heightfield quantization.

    All treads have exact continuous width ``step_width`` (m) and all risers have
    exact height ``step_height`` (m). The outer border top sits flush at ``z = 0.0``
    and every ring extrudes down to a common closed solid base for Newton/MJWarp.
    """
    import trimesh

    size_x, size_y = float(size[0]), float(size[1])
    border = float(border_width)
    platform = float(platform_width)
    w = float(step_width)
    h = float(step_height)
    if w <= 0.0 or h <= 0.0:
        raise ValueError(f"Stair dimensions must be positive, got step_width={w}, step_height={h}")

    inner_x = size_x - 2.0 * border
    inner_y = size_y - 2.0 * border
    num_steps = int(min((inner_x - platform) // (2.0 * w), (inner_y - platform) // (2.0 * w)))
    if num_steps < 1:
        raise ValueError(
            f"Stair tile ({size_x}x{size_y}, border={border}, platform={platform}) cannot fit step_width={w}"
        )

    sign = -1.0 if inverted else 1.0
    center_z = sign * (num_steps + 1) * h
    min_top_z = min(0.0, center_z)
    bottom_z = min_top_z - float(base_thickness)
    tol = 1.0e-9
    boxes = []

    def add_box(x0: float, x1: float, y0: float, y1: float, top_z: float) -> None:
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

    def add_ring(ox0, ox1, oy0, oy1, ix0, ix1, iy0, iy1, top_z) -> None:
        add_box(ox0, ox1, oy0, iy0, top_z)
        add_box(ox0, ox1, iy1, oy1, top_z)
        add_box(ox0, ix0, iy0, iy1, top_z)
        add_box(ix1, ox1, iy0, iy1, top_z)

    if border > tol:
        add_ring(0.0, size_x, 0.0, size_y, border, size_x - border, border, size_y - border, 0.0)

    for k in range(num_steps):
        ox0 = border + k * w
        ox1 = size_x - border - k * w
        oy0 = border + k * w
        oy1 = size_y - border - k * w
        add_ring(ox0, ox1, oy0, oy1, ox0 + w, ox1 - w, oy0 + w, oy1 - w, sign * (k + 1) * h)

    cx0 = border + num_steps * w
    cx1 = size_x - border - num_steps * w
    cy0 = border + num_steps * w
    cy1 = size_y - border - num_steps * w
    add_box(cx0, cx1, cy0, cy1, center_z)

    mesh = trimesh.util.concatenate(boxes)
    origin = np.array((0.5 * size_x, 0.5 * size_y, center_z), dtype=np.float64)
    return mesh, origin
