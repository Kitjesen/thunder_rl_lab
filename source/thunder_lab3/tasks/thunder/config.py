"""Pure-Python / NumPy / Torch constants and math helpers for Thunder Locomotion v0.0.3.

Kept free of Isaac Lab / Newton imports so every formula, curriculum rule,
IMU tilt-bias transform, action delay ring buffer, aggressive maneuver sampler,
and exact watertight stair mesh builder can be unit-tested offline on any machine.
"""
from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
import torch

# Release version, task & schema identifiers
VERSION = "0.3.2"
LOCOMOTION_TASK_ID = "Thunder-Locomotion-v0"
LEGACY_TASK_ID = "Thunder-Newpose-Newton3-v0"
EXPERIMENT_NAME = "thunder_locomotion"
TERRAIN_SCHEMA = "thunder_elbow_locomotion_v0_3_2"
PHYSICS_SCHEMA = "newton_mjwarp_triangle_v1"

# PPO / MoE-CTS anti-divergence, annealing, symmetry lock & blind-student balance
ENTROPY_COEF = 0.005                  # Initial entropy coef for exploration on new terrains
ENTROPY_COEF_FINAL = 0.0015           # Late fine-tuning floor eliminating post-peak policy buzz
ENTROPY_ANNEAL_START_LOCAL_ITER = 1000
ENTROPY_ANNEAL_END_LOCAL_ITER = 3000
ENTROPY_ANNEAL_FRESH_START_ITER = 5000
ENTROPY_ANNEAL_FRESH_END_ITER = 9000
DESIRED_KL_INIT = 0.01
DESIRED_KL_FINAL = 0.006
STUDENT_ENC_LR_INIT = 1.0e-3
STUDENT_ENC_LR_FINAL = 3.0e-4
TEACHER_ENV_RATIO = 0.35              # 35/65 split boosts blind Student contact rollouts by +30%
MIRROR_LOSS_COEF = 2.0                # Explicit actor/std L/R mirror equivariance loss (keeps dead_ratio=0% & tight sym)
STUDENT_PPO_GRAD_COEF = 0.20          # Trust-scaled end-to-end PPO grad into student_moe_encoder for fast blind tactile reflex
WARMSTART_STAIR_HIGH_LEVEL_FRACTION = 0.20  # Stratified L6-L9 old-stair init on warmstart
WARMSTART_STAIR_HIGH_LEVEL_RANGE = (6, 9)

# Sim2Real domain randomization, hardware latency, & solver headroom (two-layer ceramic-tile floor friction + wide PD)
TERRAIN_BASE_FRICTION = 0.01               # Static terrain floor mu so MJWarp wp.max(mu_robot, mu_terrain) == mu_robot
DEFAULT_ROBOT_FRICTION = 0.85              # Nominal dry concrete friction used in eval/play when material DR is off
FRICTION_RANGE = (0.20, 1.60)              # Covers glazed/wet ceramic tile (0.20) to rough dry concrete (1.60)
CERAMIC_TILE_FRICTION_RANGE = (0.20, 0.45) # Smooth/glazed/dusty ceramic tile stair tread regime
CERAMIC_TILE_FRICTION_PROB = 0.40          # 40% of envs train on slippery tile so all 4 wheels experience slip simultaneously
NORMAL_FLOOR_FRICTION_RANGE = (0.45, 1.60) # 60% of envs cover concrete, asphalt, rubber mats, and stone
UPHILL_SLOPE_LOW_FRICTION_RANGE = (0.55, 0.90)   # Challenging but climbable traction on smooth uphill slopes (tan 30-40 deg = 0.58-0.84)
UPHILL_SLOPE_HIGH_FRICTION_RANGE = (0.90, 1.60)  # Full-grip 40-deg uphill ramp traction
PER_SHAPE_FRICTION_JITTER_RANGE = (0.95, 1.05)  # Subtle per-tire wear jitter around shared per-env floor mu
BASE_MASS_ADD_RANGE_KG = (-3.0, 18.0)      # Heavy payload/battery pack variation up to +18 kg around 16.87 kg chassis
OTHER_MASS_SCALE_RANGE = (0.85, 1.15)      # Link mass uncertainty
INERTIA_SCALE_RANGE = (0.80, 1.20)         # Diagonal inertia uncertainty affecting pitch/roll angular inertia
BODY_COM_X_RANGE_M = (-0.08, 0.08)         # Aggressive forward/aft CoM shift (battery/payload mount tolerances)
BODY_COM_Y_RANGE_M = (-0.05, 0.05)
BODY_COM_Z_RANGE_M = (-0.04, 0.04)
LEG_STIFFNESS_SCALE_RANGE = (0.75, 1.35)   # Wide Kp DR covering stiff/high-gain hardware & thermal drift
LEG_DAMPING_SCALE_RANGE = (0.55, 1.35)     # Down to 0.55x Kd forces active virtual damping against 4-5 Hz buzz
WHEEL_DAMPING_SCALE_RANGE = (0.65, 1.35)   # Wider wheel velocity-loop damping robustness
MOTOR_STRENGTH_EFFORT_SCALE_RANGE = (0.75, 1.10)  # Models ~46V battery sag & motor heating derating
LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S = 15.0   # Matches RoboStride RS04 MIT protocol velocity_max (15.0 rad/s)
WHEEL_NOMINAL_EFFORT_LIMIT_NM = 17.0       # RoboStride RS02 peak torque limit (Nm)
WHEEL_SATURATION_EFFORT_NM = 24.0          # RS02 linear DC-motor stall intercept (17 Nm peak, ~6.06 Nm @ 300 rpm)
WHEEL_NO_LOAD_VELOCITY_RAD_S = 42.0        # RS02 ~48V no-load speed (rad/s; protocol cap 44.0)
LEG_JOINT_FRICTION_RANGE_NM = (0.0, 1.5)   # RS04 planetary gearbox Coulomb dry friction (dof_frictionloss, Nm)
WHEEL_JOINT_FRICTION_RANGE_NM = (0.0, 0.30)  # RS02 planetary gearbox Coulomb dry friction (dof_frictionloss, Nm)
PUSH_VEL_RANGE_MPS = 0.8                   # Stronger linear push recovery (+-0.8 m/s)
PUSH_ANG_RANGE_RAD_S = 0.9                 # Stronger angular impulse recovery (+-0.9 rad/s)
ACTION_DELAY_MAX_STEPS = 2                 # 0..40 ms motor CAN TX / execution latency @ 50 Hz
OBS_DELAY_MAX_STEPS = 1                    # 0..20 ms proprioception / IMU feedback delay @ 50 Hz
IMU_TILT_BIAS_RAD = 0.04                   # Per-episode +-2.3 deg IMU mounting bias on projected_gravity_b
SOLVER_NJMAX = 512                         # Headroom for multi-link sharp-stair Newton contacts (was 300)

# Aggressive braking / reversal / fast-launch command sampling (v0.3.1: 10k-iter 16k-env schedule)
AGGRESSIVE_BURST_PROB = 0.35               # Fraction of non-stair transitions using hard braking/reversal/launch bursts
AGGRESSIVE_BURST_MIN_S = 1.2               # Fast hold window (s) so policy experiences frequent transient jerks
AGGRESSIVE_BURST_MAX_S = 2.5
AGGRESSIVE_BURST_MIN_SPEED_ITER = 2500.0   # Enabled once baseline speed & stairs stabilize within 10k fresh budget
PURE_YAW_SPIN_PROB = 0.05                  # Moderate stationary yaw-spin share (|wz| in [0.6, 1.5] rad/s; drops wasted >1.5 spins)
PURE_YAW_SPIN_MIN_RAD_S = 0.6
PURE_YAW_SPIN_MAX_RAD_S = 1.5

# 16,384-env 10k-update linear speed curriculum (covers 0.8 m/s target stair cruise from iter 0)
FRESH_INIT_COMMAND_RANGES = {
    "lin_vel_x": (-0.6, 0.8),
    "lin_vel_y": (-0.5, 0.5),
    "ang_vel_yaw": (-1.0, 1.0),
}
FRESH_COMMAND_RANGE_CURRICULUM = [
    {"iter": 1500, "lin_vel_x": [-1.0, 1.2], "lin_vel_y": [-0.8, 0.8], "ang_vel_yaw": [-1.5, 1.5]},
    {"iter": 4000, "lin_vel_x": [-1.5, 2.0], "lin_vel_y": [-1.0, 1.0], "ang_vel_yaw": [-2.0, 2.0]},
    {"iter": 7000, "lin_vel_x": [-2.0, 2.5], "lin_vel_y": [-1.0, 1.0], "ang_vel_yaw": [-2.0, 2.0]},
]
FRESH_LIN_VEL_Z_END_IT = 1000              # Non-climbing vertical bounce suppression anneals -2 -> 0 over 0..1000 iters

# Braking, anti-flip & downhill anti-collapse stability rewards (v0.0.3)
BRAKING_PITCH_ROLL_RATE_L2_WEIGHT = -0.15  # Suppresses sudden pitch-down/rearing angular velocity spikes on hard stops
WHEEL_SLIP_L2_WEIGHT = -0.12               # Wheel rim speed (r * w) vs projected chassis ground speed excess penalty
WHEEL_SLIP_DEADBAND_MPS = 0.25             # Allows modest wheel spin during rapid acceleration without fighting traction
WHEEL_ACTION_RATE_L2_WEIGHT = -0.005       # Smooths wheel velocity command reversals during hard braking
KNEE_COLLAPSE_MIN_CALF_RAD = 1.45          # Front-leg downhill/braking knee floor (all-elbow POSE FR:+1.76 -> 1.45 rad)
KNEE_COLLAPSE_MAX_FLEX_RAD = 0.31          # Relative knee collapse margin from all-elbow POSE (FR:+1.76/FL:-1.76/RR:-4.44/RL:+4.44)
KNEE_COLLAPSE_EXT_SIGNS = (1.0, -1.0, 1.0, -1.0)  # All-elbow (>>) dh/dq_calf > 0 extension signs for [FR, FL, RR, RL]
KNEE_COLLAPSE_GUARD_L2_WEIGHT = -15.0      # Steep unilateral wall beyond 0.31 rad flexion on flat/slopes/crossfall (leaves stairs/boxes free)
THUNDER_WHEEL_RADIUS_M = 0.10              # Thunder V5 rubber wheel radius (m) from thunder_v5.urdf
WHEEL_RADIUS_MARGIN_COMPENSATION_M = 0.01  # Offsets Newton 0.01 m shape margin so R_eff == 0.100 m (1:1 speed vs real/MuJoCo)
URDF_WHEEL_AXIS_SIGNS = (1.0, -1.0, 1.0, -1.0)  # FR(+Y), FL(-Y), RR(+Y), RL(-Y) -> forward +X spin signs

# Initial curriculum & 49.15 kg Thunder V5 contact/torque scaling (measured across 7 Newton terrains)
MAX_INIT_TERRAIN_LEVEL = 1    # Start on L0-L1 (5-7 cm) so POSE stabilizes before climbing to L9
CONTACT_FORCE_THRESHOLD_N = 1000.0  # ~2.07x static weight (482 N): clears L7/L9 p99.5 (828-889 N), guards >100 kgf/wheel impacts
UNDESIRED_CONTACT_THRESHOLD_N = 25.0  # Tighter stair/rough threshold catching 30-50 N calf rubs while clearing <25 N mesh noise
UNDESIRED_CONTACT_FORCE_SCALE_N = 250.0  # Linear excess-force ramp above threshold so 1,000 N shin smashes pay ~5x more than light rubs
UNDESIRED_CONTACT_MAX_FORCE_PENALTY = 4.0  # Per-body excess-force cap preventing fallen-robot value-function spikes
UNDESIRED_CONTACT_MAX_TOTAL = 12.0    # Hard per-env cap on undesired_contacts return
UNDESIRED_CONTACT_SMOOTH_THRESHOLD_N = 10.0  # Catch gentle thigh/knee slope drags on flat and 40-deg ramps
UNDESIRED_CONTACT_SMOOTH_SCALE = 2.0
UNDESIRED_CONTACT_WEIGHT = -1.0
UNDESIRED_CONTACT_FINAL_WEIGHT = -2.5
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
FRESH_FLAT_MANEUVER_LAT_STD = 0.20           # Tight vy/wz Gaussian gate: 1.0 on straight, 0.105 at vy=0.30, 0.002 at vy=0.50
FRESH_LEG_JOINT_VEL_L2_WEIGHT = -1.0e-3      # 1x light global damping on stairs/boxes/rough/wave (~-0.05/s on L9 stairs)
FRESH_SMOOTH_LEG_VEL_SCALE = 20.0            # -0.02 on flat & smooth slopes (allows static slope lean, kills 1.75 Hz pumping)

# Smooth-terrain 4-wheel traction (delayed 2-phase ramp), stair-descent grounding, surface-normal height ref,
# auto-annealing obstacle stepping bootstrap, and horizontal wheel-to-riser stumble guard (v0.3.2)
FRESH_ACTION_SMOOTHNESS_L2_WEIGHT = -0.015   # Slightly stronger 2nd-order action smoothing suppressing 4-6 Hz buzz
FRESH_SMOOTH_WHEEL_AIR_INIT_WEIGHT = -0.05   # Minimal early penalty (non-zero so RewardManager keeps term registered) during leg-lift discovery
FRESH_SMOOTH_WHEEL_AIR_WEIGHT = -1.00        # Final per-airborne-wheel penalty on straight flat after leg-lifting matures
FRESH_SMOOTH_WHEEL_AIR_START_IT = 1000       # Hold light airborne penalty through iter 1000 so stairs_up & lateral stepping unlock freely
FRESH_SMOOTH_WHEEL_AIR_END_IT = 2500         # Smoothly ramp to -1.00 across iters [1000, 2500]
FRESH_SLOPE_WHEEL_AIR_SCALE = 0.15           # -0.15 per airborne wheel on 40-deg slopes (avoids forcing uphill lunge to keep load)
FRESH_CROSSFALL_WHEEL_AIR_SCALE = 0.15       # -0.15 per airborne wheel on lateral crossfall (allows gentle uphill unloading)
FRESH_STAIRS_DOWN_WHEEL_AIR_SCALE = 0.20     # -0.20 per airborne wheel on stairs_down (kills 0-wheel jumps down steps)
FRESH_WHEEL_CONTACT_THRESHOLD_N = 10.0       # Normal force threshold (N) distinguishing grounded vs airborne wheel
FRESH_TARGET_HEIGHT = 0.420                  # Normal clearance (m) matching exact all-elbow 0.08 rad inward-tuck static FK height (0.4195 m)
FRESH_HEIGHT_TOLERANCE = 0.020               # Deadband [0.400, 0.440] m covering both hip=0.08 (0.420 m) & POSE hip=0.12 (0.427 m)
FRESH_HEIGHT_FINAL_SCALE = 15.0              # Base-height curriculum ramps from 1x (-1.0) to 15x (-15.0)
FRESH_HEIGHT_MAX_REF_SPEED = 2.0             # Clears 1.29 m/s vertical rate at 2.0 m/s on 40-deg downslopes without lag dropout
FRESH_HEIGHT_MAX_REF_LAG = 0.15
FRESH_HEIGHT_MIN_NORMAL_COS = math.cos(math.radians(45.0))
FRESH_OBSTACLE_TROT_INIT_WEIGHT = 1.00       # Early climbing-only bootstrap breaking the 10 cm wheel-rolling wall on L3+ stairs
FRESH_OBSTACLE_TROT_WEIGHT = 0.35            # Clean final weight after annealing (prevents late mechanical metronome stepping)
FRESH_OBSTACLE_STRIDE_INIT_WEIGHT = 7.5      # Early swing-clearance bootstrap on climbing obstacles (excludes stairs_down)
FRESH_OBSTACLE_STRIDE_WEIGHT = 5.5           # Clean final touchdown clearance weight
FRESH_OBSTACLE_BOOTSTRAP_START_IT = 500      # Hold early bootstrap through iter 500, then linearly anneal back to v0.0.5 floor
FRESH_OBSTACLE_BOOTSTRAP_END_IT = 2500
FRESH_OBSTACLE_STRIDE_MIN_S = 0.08           # Rewards early 90-110 ms exploratory lifts while filtering <80 ms contact chatter
FRESH_OBSTACLE_STRIDE_MAX_S = 0.30           # Caps bonus at 0.22 s above min to prevent exaggerated leaping
FRESH_WHEEL_RISER_STUMBLE_WEIGHT = -0.50     # Penalizes horizontal normal-force wheel slams/grinding into vertical stair/curb risers
FRESH_WHEEL_RISER_STUMBLE_RATIO = 0.80       # F_xy_normal > 0.80 * F_z_normal (>38.7 deg contact normal: 0 on treads/ramps, hits 90 deg risers)
FRESH_WHEEL_RISER_STUMBLE_THRESHOLD_N = 25.0 # Clears mesh noise while catching moderate riser knocks and grounded wall grinding
FRESH_WHEEL_RISER_STUMBLE_FORCE_SCALE_N = 150.0
FRESH_WHEEL_RISER_STUMBLE_MAX_FORCE_PENALTY = 3.0
FRESH_WHEEL_RISER_STUMBLE_MAX_TOTAL = 8.0

# Exact outdoor/GB randomized stair treads (m), oblique entry, and bounded boxes drop
STAIR_STEP_WIDTH_DEFAULT = 0.30
STAIR_STEP_WIDTH_RANGE = (0.25, 0.34)
STAIR_OBLIQUE_SPAWN_PROB = 0.30
STAIR_OBLIQUE_MAX_RAD = math.radians(25.0)
RAMP_STAIR_OBLIQUE_MAX_RAD = math.radians(20.0)
BOXES_MAX_ADJACENT_DROP_M = 0.20

# Stair command bounds, hold time, and v0.0.5 15-terrain 30-column allocation
STAIR_COMMAND_RANGES = {
    "lin_vel_x": (-0.6, 1.0),
    "lin_vel_y": (-0.5, 0.5),
    "ang_vel_yaw": (-1.0, 1.0),
}
STAIR_COMMAND_RESAMPLING_TIME_S = 10.0

FRESH_TERRAIN_NUM_COLS = 30
FRESH_TERRAIN_COL_COUNTS: dict[str, int] = {
    "flat": 4,
    "pyramid_stairs": 3,
    "pyramid_stairs_inv": 5,
    "ramp_stair_split_up": 2,
    "ramp_stair_split_down": 2,
    "single_curb_step": 2,
    "boxes": 1,
    "random_rough": 1,
    "hf_pyramid_slope": 2,
    "hf_pyramid_slope_inv": 2,
    "crossfall": 2,
    "skew_threshold": 1,
    "shallow_gutter": 1,
    "offset_pavers": 1,
    "wave": 1,
}
FRESH_TERRAIN_PROPORTIONS: dict[str, float] = {
    name: cols / float(FRESH_TERRAIN_NUM_COLS) for name, cols in FRESH_TERRAIN_COL_COUNTS.items()
}
FLAT_PROPORTION = FRESH_TERRAIN_PROPORTIONS["flat"]
BOXES_PROPORTION = FRESH_TERRAIN_PROPORTIONS["boxes"]
STAIRS_UP_PROPORTION = FRESH_TERRAIN_PROPORTIONS["pyramid_stairs_inv"]
RANDOM_ROUGH_PROPORTION = FRESH_TERRAIN_PROPORTIONS["random_rough"]
SLOPE_DOWN_PROPORTION = FRESH_TERRAIN_PROPORTIONS["hf_pyramid_slope"]
WAVE_PROPORTION = FRESH_TERRAIN_PROPORTIONS["wave"]

# Evaluation terrain aliases accepted by CLI & playback env
EVAL_TERRAIN_MAP = {
    "flat": "flat",
    "stairs_up": "pyramid_stairs_inv",
    "stairs_down": "pyramid_stairs",
    "ramp_stair_split_up": "ramp_stair_split_up",
    "ramp_stair_split_down": "ramp_stair_split_down",
    "single_curb_step": "single_curb_step",
    "boxes": "boxes",
    "random_rough": "random_rough",
    "slope_down": "hf_pyramid_slope",
    "slope_up": "hf_pyramid_slope_inv",
    "crossfall": "crossfall",
    "skew_threshold": "skew_threshold",
    "shallow_gutter": "shallow_gutter",
    "offset_pavers": "offset_pavers",
    "wave": "wave",
}

# Warmstart speed curriculum catch-up slope: total advance <= (1 + 5) = 6x eff iters per update (<= +0.60 m/s per 1k iters)
WARMSTART_SPEED_CATCHUP_RATE = 5.0

_CMD_AXES = ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")


def scheduled_ppo_hyperparams(
    local_iteration: int | float,
    prior_updates: int = 0,
    *,
    entropy_init: float = ENTROPY_COEF,
    entropy_final: float = ENTROPY_COEF_FINAL,
    desired_kl_init: float = DESIRED_KL_INIT,
    desired_kl_final: float = DESIRED_KL_FINAL,
    student_lr_init: float = STUDENT_ENC_LR_INIT,
    student_lr_final: float = STUDENT_ENC_LR_FINAL,
) -> tuple[float, float, float]:
    """Linearly anneal PPO entropy_coef, desired_kl, and student encoder LR in late fine-tuning.

    On warmstart runs (``prior_updates > 0``), keeps full exploration across local updates
    ``[0, 1000]`` while absorbing new terrains, then smoothly anneals across ``[1000, 3000]``
    to eliminate late-training noise drift. Fresh runs anneal across ``[5000, 9000]``.
    """
    it = max(0.0, float(local_iteration))
    if not math.isfinite(it):
        raise ValueError(f"local_iteration must be finite, got {local_iteration!r}")
    if int(prior_updates) > 0:
        start = float(ENTROPY_ANNEAL_START_LOCAL_ITER)
        end = float(ENTROPY_ANNEAL_END_LOCAL_ITER)
    else:
        start = float(ENTROPY_ANNEAL_FRESH_START_ITER)
        end = float(ENTROPY_ANNEAL_FRESH_END_ITER)
    alpha = max(0.0, min(1.0, (it - start) / max(end - start, 1.0)))
    if alpha <= 0.0:
        return float(entropy_init), float(desired_kl_init), float(student_lr_init)
    if alpha >= 1.0:
        return float(entropy_final), float(desired_kl_final), float(student_lr_final)
    ent = float(entropy_init) + alpha * (float(entropy_final) - float(entropy_init))
    kl = float(desired_kl_init) + alpha * (float(desired_kl_final) - float(desired_kl_init))
    stu_lr = float(student_lr_init) + alpha * (float(student_lr_final) - float(student_lr_init))
    return ent, kl, stu_lr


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


_STAIR_BOX_FACES = np.array(
    [
        [0, 2, 1], [0, 3, 2],  # bottom (-z)
        [4, 5, 6], [4, 6, 7],  # top (+z)
        [0, 1, 5], [0, 5, 4],  # front (-y)
        [2, 3, 7], [2, 7, 6],  # back (+y)
        [0, 4, 7], [0, 7, 3],  # left (-x)
        [1, 2, 6], [1, 6, 5],  # right (+x)
    ],
    dtype=np.int64,
)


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
    Constructed directly as one vectorized vertex/face buffer (~100x faster than
    per-box trimesh.creation.box + concatenate).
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
    specs: list[tuple[float, float, float, float, float]] = []

    def add_box(x0: float, x1: float, y0: float, y1: float, top_z: float) -> None:
        if x1 - x0 <= tol or y1 - y0 <= tol:
            return
        specs.append((x0, x1, y0, y1, top_z))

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

    arr = np.asarray(specs, dtype=np.float64)
    n_boxes = arr.shape[0]
    x0, x1, y0, y1, tz = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
    verts = np.empty((n_boxes, 8, 3), dtype=np.float64)
    verts[:, 0, 0] = x0; verts[:, 0, 1] = y0; verts[:, 0, 2] = bottom_z
    verts[:, 1, 0] = x1; verts[:, 1, 1] = y0; verts[:, 1, 2] = bottom_z
    verts[:, 2, 0] = x1; verts[:, 2, 1] = y1; verts[:, 2, 2] = bottom_z
    verts[:, 3, 0] = x0; verts[:, 3, 1] = y1; verts[:, 3, 2] = bottom_z
    verts[:, 4, 0] = x0; verts[:, 4, 1] = y0; verts[:, 4, 2] = tz
    verts[:, 5, 0] = x1; verts[:, 5, 1] = y0; verts[:, 5, 2] = tz
    verts[:, 6, 0] = x1; verts[:, 6, 1] = y1; verts[:, 6, 2] = tz
    verts[:, 7, 0] = x0; verts[:, 7, 1] = y1; verts[:, 7, 2] = tz
    offsets = (np.arange(n_boxes, dtype=np.int64) * 8)[:, None, None]
    faces = (_STAIR_BOX_FACES[None, :, :] + offsets).reshape(-1, 3)

    mesh = trimesh.Trimesh(vertices=verts.reshape(-1, 3), faces=faces, process=False, validate=False)
    origin = np.array((0.5 * size_x, 0.5 * size_y, center_z), dtype=np.float64)
    return mesh, origin


class SharedActionDelaySchedule:
    """Shared per-episode integer CAN TX lag across leg and wheel action terms.

    Brainstem dispatches all 16 MitCmd16 motor targets in one 50 Hz CAN tick;
    sharing the base lag avoids artificial 40 ms leg-vs-wheel desynchronization.
    """

    def __init__(self, num_envs: int, max_delay_steps: int, device: torch.device | str):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")
        if max_delay_steps < 0:
            raise ValueError("max_delay_steps must be non-negative")
        self.num_envs = int(num_envs)
        self.max_delay_steps = int(max_delay_steps)
        self.device = torch.device(device)
        if self.max_delay_steps > 0:
            self.lags = torch.randint(
                0, self.max_delay_steps + 1, (self.num_envs,), device=self.device, dtype=torch.long
            )
        else:
            self.lags = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._needs_resample = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._dirty = False

    def mark_reset(self, env_ids=None) -> None:
        """Flag reset environments for one shared lag resample (idempotent across action terms)."""
        if self.max_delay_steps == 0:
            return
        ids = slice(None) if env_ids is None else env_ids
        if not isinstance(ids, slice) and len(ids) == 0:
            return
        self._needs_resample[ids] = True
        self._dirty = True

    def materialize(self) -> torch.Tensor:
        """Resample any reset environments once and return the shared lag tensor (zero CUDA sync on normal steps)."""
        if self._dirty and self.max_delay_steps > 0:
            mask = self._needs_resample
            new_lags = torch.randint(
                0, self.max_delay_steps + 1, (self.num_envs,), device=self.device, dtype=torch.long
            )
            self.lags.copy_(torch.where(mask, new_lags, self.lags))
            mask.zero_()
            self._dirty = False
        return self.lags


class ActionDelayBuffer:
    """Fixed per-episode integer-step action delay buffer simulating CAN latency."""

    def __init__(
        self,
        num_envs: int,
        action_dim: int,
        max_delay_steps: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
        shared_lags: torch.Tensor | None = None,
    ):
        if num_envs <= 0 or action_dim <= 0:
            raise ValueError("num_envs and action_dim must be positive")
        if max_delay_steps < 0:
            raise ValueError("max_delay_steps must be non-negative")
        self.num_envs = int(num_envs)
        self.action_dim = int(action_dim)
        self.max_delay_steps = int(max_delay_steps)
        self.device = torch.device(device)
        self.dtype = dtype
        if shared_lags is not None:
            if shared_lags.shape != (self.num_envs,):
                raise ValueError(f"Expected shared_lags shape ({self.num_envs},), got {tuple(shared_lags.shape)}")
            self._lags = shared_lags
        elif self.max_delay_steps > 0:
            self._lags = torch.randint(
                0, self.max_delay_steps + 1, (self.num_envs,), device=self.device, dtype=torch.long
            )
        else:
            self._lags = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        if self.max_delay_steps > 0:
            self._history = torch.zeros(
                self.num_envs, self.max_delay_steps + 1, self.action_dim, device=self.device, dtype=self.dtype
            )
            self._step_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
            self._env_aranges = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        else:
            self._history = None
            self._step_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
            self._env_aranges = None

    @property
    def lags(self) -> torch.Tensor:
        return self._lags

    def set_lags(self, lags: torch.Tensor) -> None:
        if lags.shape != (self.num_envs,):
            raise ValueError(f"Expected lags shape ({self.num_envs},), got {tuple(lags.shape)}")
        self._lags.copy_(lags.to(device=self.device, dtype=torch.long).clamp(0, self.max_delay_steps))

    def reset(self, env_ids=None, *, resample_lag: bool = True) -> None:
        if self.max_delay_steps == 0:
            return
        if env_ids is None or isinstance(env_ids, slice):
            ids = slice(None) if env_ids is None else env_ids
            count = len(range(*ids.indices(self.num_envs)))
        else:
            ids = env_ids
            count = len(ids)
        self._history[ids] = 0.0
        self._step_count[ids] = 0
        if resample_lag and count > 0:
            self._lags[ids] = torch.randint(
                0, self.max_delay_steps + 1, (count,), device=self.device, dtype=torch.long
            )

    def compute(self, raw_action: torch.Tensor) -> torch.Tensor:
        if self.max_delay_steps == 0:
            return raw_action
        if raw_action.shape != (self.num_envs, self.action_dim):
            raise ValueError(
                f"Expected raw_action shape ({self.num_envs}, {self.action_dim}), got {tuple(raw_action.shape)}"
            )
        self._history[:, :-1] = self._history[:, 1:].clone()
        self._history[:, -1] = raw_action
        eff_lag = torch.minimum(self._lags, self._step_count)
        slot = self.max_delay_steps - eff_lag
        out = self._history[self._env_aranges, slot]
        self._step_count.add_(1)
        return out


@torch.jit.script
def _clamp_wheel_back_emf_kernel(
    vel_target: torch.Tensor,
    joint_vel: torch.Tensor,
    damping: torch.Tensor,
    effort_limit: torch.Tensor,
    sat_ratio: float,
    inv_vmax: float,
) -> torch.Tensor:
    tau_lim = effort_limit.clamp_min(0.0)
    sat = tau_lim * sat_ratio
    v_norm = joint_vel * inv_vmax
    tau_max = (sat * (1.0 - v_norm)).clamp(-tau_lim, tau_lim)
    tau_min = (sat * (-1.0 - v_norm)).clamp(-tau_lim, tau_lim)
    inv_kd = damping.clamp_min(1.0e-6).reciprocal()
    out = torch.where(tau_max < tau_lim, torch.minimum(vel_target, joint_vel + tau_max * inv_kd), vel_target)
    return torch.where(tau_min > -tau_lim, torch.maximum(out, joint_vel + tau_min * inv_kd), out)


def clamp_wheel_velocity_target_back_emf(
    vel_target: torch.Tensor,
    joint_vel: torch.Tensor,
    damping: torch.Tensor,
    effort_limit: torch.Tensor,
    *,
    nominal_effort_limit: float = WHEEL_NOMINAL_EFFORT_LIMIT_NM,
    saturation_effort: float = WHEEL_SATURATION_EFFORT_NM,
    no_load_velocity: float = WHEEL_NO_LOAD_VELOCITY_RAD_S,
) -> torch.Tensor:
    """Enforce a 4-quadrant DC-motor back-EMF torque-speed envelope on an implicit velocity drive.

    Only tightens the motoring velocity target when the back-EMF curve falls strictly
    below ``effort_limit``, leaving low-speed drive and braking untouched so the
    Newton/MJWarp implicit solver remains unconditionally stable for low wheel inertia.
    """
    if nominal_effort_limit <= 0.0 or saturation_effort <= 0.0 or no_load_velocity <= 0.0:
        raise ValueError("Wheel DC-motor nominal_effort_limit, saturation_effort, and no_load_velocity must be positive")
    return _clamp_wheel_back_emf_kernel(
        vel_target,
        joint_vel,
        damping,
        effort_limit,
        float(saturation_effort) / float(nominal_effort_limit),
        1.0 / float(no_load_velocity),
    )


def sample_aggressive_maneuver_commands(
    prev_cmd: torch.Tensor,
    ranges: torch.Tensor,
    *,
    pure_yaw_spin_prob: float = PURE_YAW_SPIN_PROB,
) -> torch.Tensor:
    """Sample hard braking, reversal, sprint-launch, high-speed corner/yaw-whip, or fast-spin commands.

    Args:
        prev_cmd: Tensor `[N, 3]` with `(vx, vy, wz)` prior to resampling.
        ranges: Tensor `[N, 3, 2]` with `(min, max)` bounds for `(vx, vy, wz)`.
        pure_yaw_spin_prob: Probability allocated to stationary yaw spin in `[0, 0.5]`.
    """
    n = prev_cmd.shape[0]
    if n == 0:
        return prev_cmd.clone()
    device, dtype = prev_cmd.device, prev_cmd.dtype
    spin_p = float(max(0.0, min(0.5, pure_yaw_spin_prob)))
    u = torch.rand(n, device=device, dtype=dtype)
    out = torch.zeros_like(prev_cmd)

    vx_lo, vx_hi = ranges[:, 0, 0], ranges[:, 0, 1]
    vy_lo, vy_hi = ranges[:, 1, 0], ranges[:, 1, 1]
    wz_lo, wz_hi = ranges[:, 2, 0], ranges[:, 2, 1]

    # Regime fractions: spin_p stationary spin; remaining split
    # 32% hard stop, 28% flip-reversal, 20% step-sprint, 20% high-speed cornering / S-turn yaw-whip.
    rem = 1.0 - spin_p
    t_stop = 0.32 * rem
    t_rev = t_stop + 0.28 * rem
    t_launch = t_rev + 0.20 * rem
    t_corner = t_launch + 0.20 * rem

    stop_mask = u < t_stop
    rev_mask = (u >= t_stop) & (u < t_rev)
    launch_mask = (u >= t_rev) & (u < t_launch)
    corner_mask = (u >= t_launch) & (u < t_corner)
    spin_mask = ~stop_mask & ~rev_mask & ~launch_mask & ~corner_mask

    # 1. Hard stop: zeros out all axes cleanly.
    out[stop_mask] = 0.0

    # 2. Hard reversal: drive strong velocity in the direction opposite prev_cmd[:, 0].
    if rev_mask.any():
        prev_sign = torch.sign(prev_cmd[rev_mask, 0])
        rand_sign = torch.where(torch.rand_like(prev_sign) < 0.5, -1.0, 1.0)
        opp_sign = torch.where(prev_cmd[rev_mask, 0].abs() > 0.25, -prev_sign, rand_sign)
        mag_frac = 0.65 + 0.35 * torch.rand_like(opp_sign)
        target_hi = torch.where(opp_sign >= 0.0, vx_hi[rev_mask], -vx_lo[rev_mask]).clamp(min=0.0)
        out[rev_mask, 0] = (opp_sign * mag_frac * target_hi).clamp(vx_lo[rev_mask], vx_hi[rev_mask])
        out[rev_mask, 1] = 0.5 * (
            vy_lo[rev_mask] + torch.rand_like(opp_sign) * (vy_hi[rev_mask] - vy_lo[rev_mask])
        )
        out[rev_mask, 2] = 0.5 * (
            wz_lo[rev_mask] + torch.rand_like(opp_sign) * (wz_hi[rev_mask] - wz_lo[rev_mask])
        )

    # 3. Standstill-to-sprint step launch: 75..100% max forward/backward speed with mild yaw perturbation.
    if launch_mask.any():
        dir_sign = torch.where(torch.rand(int(launch_mask.sum()), device=device) < 0.7, 1.0, -1.0)
        mag_frac = 0.75 + 0.25 * torch.rand_like(dir_sign)
        cap = torch.where(dir_sign >= 0.0, vx_hi[launch_mask], -vx_lo[launch_mask]).clamp(min=0.0)
        out[launch_mask, 0] = (dir_sign * mag_frac * cap).clamp(vx_lo[launch_mask], vx_hi[launch_mask])
        out[launch_mask, 1] = 0.3 * (
            vy_lo[launch_mask] + torch.rand_like(dir_sign) * (vy_hi[launch_mask] - vy_lo[launch_mask])
        )
        out[launch_mask, 2] = 0.3 * (
            wz_lo[launch_mask] + torch.rand_like(dir_sign) * (wz_hi[launch_mask] - wz_lo[launch_mask])
        )

    # 4. High-speed cornering / S-turn yaw-whip: 55..85% cruise vx paired with 65..100% opposite/sharp yaw.
    if corner_mask.any():
        k = int(corner_mask.sum())
        vx_sign = torch.where(torch.rand(k, device=device, dtype=dtype) < 0.8, 1.0, -1.0)
        vx_frac = 0.55 + 0.30 * torch.rand(k, device=device, dtype=dtype)
        vx_cap = torch.where(vx_sign >= 0.0, vx_hi[corner_mask], -vx_lo[corner_mask]).clamp(min=0.0)
        out[corner_mask, 0] = (vx_sign * vx_frac * vx_cap).clamp(vx_lo[corner_mask], vx_hi[corner_mask])

        prev_wz = prev_cmd[corner_mask, 2]
        rand_wz_sign = torch.where(torch.rand(k, device=device, dtype=dtype) < 0.5, -1.0, 1.0)
        wz_sign = torch.where(prev_wz.abs() > 0.3, -torch.sign(prev_wz), rand_wz_sign)
        wz_frac = 0.65 + 0.35 * torch.rand(k, device=device, dtype=dtype)
        wz_cap = torch.where(wz_sign >= 0.0, wz_hi[corner_mask], -wz_lo[corner_mask]).clamp(min=0.0)
        out[corner_mask, 2] = (wz_sign * wz_frac * wz_cap).clamp(wz_lo[corner_mask], wz_hi[corner_mask])

        out[corner_mask, 1] = 0.5 * (
            vy_lo[corner_mask] + torch.rand(k, device=device, dtype=dtype) * (vy_hi[corner_mask] - vy_lo[corner_mask])
        )

    # 5. Stationary moderate yaw spin: vx=vy=0, |wz| in [PURE_YAW_SPIN_MIN_RAD_S, PURE_YAW_SPIN_MAX_RAD_S].
    if spin_mask.any():
        spin_dir = torch.where(torch.rand(int(spin_mask.sum()), device=device) < 0.5, -1.0, 1.0)
        spin_mag = PURE_YAW_SPIN_MIN_RAD_S + (PURE_YAW_SPIN_MAX_RAD_S - PURE_YAW_SPIN_MIN_RAD_S) * torch.rand_like(spin_dir)
        out[spin_mask, 0] = 0.0
        out[spin_mask, 1] = 0.0
        out[spin_mask, 2] = (spin_dir * spin_mag).clamp(wz_lo[spin_mask], wz_hi[spin_mask])

    return out


def sample_ceramic_tile_floor_friction(
    num_envs: int,
    num_shapes: int,
    *,
    low_prob: float = CERAMIC_TILE_FRICTION_PROB,
    low_range: tuple[float, float] = CERAMIC_TILE_FRICTION_RANGE,
    high_range: tuple[float, float] = NORMAL_FLOOR_FRICTION_RANGE,
    shape_jitter: tuple[float, float] = PER_SHAPE_FRICTION_JITTER_RANGE,
    clamp_range: tuple[float, float] = (0.18, 1.80),
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample a shared per-env floor friction mixture (ceramic tile + normal grip) with small per-shape jitter."""
    n_env = int(num_envs)
    n_shp = int(num_shapes)
    if n_env < 0 or n_shp < 0:
        raise ValueError(f"num_envs and num_shapes must be non-negative, got {(n_env, n_shp)}")
    p_low = float(low_prob)
    if not (0.0 <= p_low <= 1.0):
        raise ValueError(f"low_prob must be in [0, 1], got {low_prob!r}")
    lo_a, lo_b = float(low_range[0]), float(low_range[1])
    hi_a, hi_b = float(high_range[0]), float(high_range[1])
    jit_a, jit_b = float(shape_jitter[0]), float(shape_jitter[1])
    c_lo, c_hi = float(clamp_range[0]), float(clamp_range[1])
    if lo_a > lo_b or hi_a > hi_b or jit_a > jit_b or c_lo > c_hi or lo_a <= 0.0 or jit_a <= 0.0:
        raise ValueError("Invalid friction or jitter bounds")
    if n_env == 0 or n_shp == 0:
        return torch.empty((n_env, n_shp), device=device, dtype=dtype)

    is_low = torch.rand((n_env, 1), device=device, dtype=dtype) < p_low
    low_mu = lo_a + (lo_b - lo_a) * torch.rand((n_env, 1), device=device, dtype=dtype)
    high_mu = hi_a + (hi_b - hi_a) * torch.rand((n_env, 1), device=device, dtype=dtype)
    env_mu = torch.where(is_low, low_mu, high_mu)
    jitter = jit_a + (jit_b - jit_a) * torch.rand((n_env, n_shp), device=device, dtype=dtype)
    return (env_mu * jitter).clamp(min=c_lo, max=c_hi)
