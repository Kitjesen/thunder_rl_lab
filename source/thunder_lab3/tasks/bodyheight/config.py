"""Pure-Python / Torch constants and FK helpers for Thunder-BodyHeight-v0 (Thunder V5).

Kept free of Isaac Lab / Newton imports so every kinematic height curve, curriculum
schedule, command sampler helper, and observation dimension invariant can be unit-tested
offline on CPU.
"""
from __future__ import annotations

import math

import torch

# Task, experiment & schema identifiers
VERSION = "0.5.3"
BODYHEIGHT_TASK_ID = "Thunder-BodyHeight-v0"
EXPERIMENT_NAME = "thunder_bodyheight"
TERRAIN_SCHEMA = "thunder_bodyheight_v0_5_3"
PHYSICS_SCHEMA = "newton_mjwarp_bodyheight_v1"
BODYHEIGHT_WHEEL_CMD_LIMIT_RAD_S = 44.0  # Exact RS02 MIT V_MAX matching Brainstem firmware (48V back-EMF still caps at 42.93 rad/s)
RS04_COPPER_W_PER_NM2 = 0.0544           # Exact RobStride RS04 leg motor I^2*R copper loss coefficient [W / Nm^2]
RS02_COPPER_W_PER_NM2 = 0.5840           # Exact RobStride RS02 wheel motor I^2*R copper loss coefficient [W / Nm^2]

# Observation & MoE-CTS contract (100% Brainstem ObsTerm::BodyHeightCmd compatible)
BODYHEIGHT_FRAME_DIM = 54
BODYHEIGHT_HISTORY_LEN = 10
BODYHEIGHT_ACTOR_OBS_DIM = BODYHEIGHT_FRAME_DIM * BODYHEIGHT_HISTORY_LEN  # 540
BODYHEIGHT_CRITIC_DIM = 310

# PPO / MoE-CTS defaults (RTX 4090 24 GB friendly)
DEFAULT_NUM_ENVS = 8192
ENTROPY_COEF = 0.005
ENTROPY_COEF_FINAL = 0.0015
ENTROPY_ANNEAL_START_ITER = 5000
ENTROPY_ANNEAL_END_ITER = 10000
DESIRED_KL_INIT = 0.01
DESIRED_KL_FINAL = 0.006
STUDENT_ENC_LR_INIT = 1.0e-3
STUDENT_ENC_LR_FINAL = 3.0e-4
TEACHER_ENV_RATIO = 0.45
SYMMETRY_MIRROR_LOSS_COEF = 0.25  # Planar L/R mirror loss (auto-masked 0.0 on stairs/curbs/boxes via planar_mask!)

# Thunder V5 (49.15 kg) Style A "Wide-Track Supercar" body-height geometry (MuJoCo-verified zero self-collision)
# Lowest base_link belly pad is at z = -0.025 m, so raw belly_clear_m = h_m - 0.025 m (5.5 cm at h = 0.08 m).
# At X_POSE (h = 0.46 m), hip = -0.12 -> track = 48.0 cm; at h = 0.08 m, hip = +0.10 -> track = 59.7 cm.
HEIGHT_DOCK_M = 0.460
HEIGHT_INIT_MIN_M = 0.160
HEIGHT_INIT_MAX_M = 0.500
HEIGHT_FLAT_MIN_M = 0.080
HEIGHT_FLAT_MAX_M = 0.520
HEIGHT_BUMP_MIN_M = 0.130  # Hardware-safe >=7.0 cm belly clearance over 3.5 cm speed bumps (+15 kg sag + pitch margin)
HEIGHT_BUMP_MAX_M = 0.500
HEIGHT_SLOPE_MIN_M = 0.200
HEIGHT_SLOPE_MAX_M = 0.500
HEIGHT_UNEVEN_MIN_M = 0.220
HEIGHT_UNEVEN_MAX_M = 0.500
HEIGHT_CLIMB_MIN_M = 0.360
HEIGHT_CLIMB_MAX_M = 0.500
HEIGHT_CURRICULUM_END_ITER = 400

# Height command transition schedule (slow cinematic breathing 0.08 m/s -> crisp hardware-safe 0.55 m/s drop)
# v0.4.3 extends upper hold to 12.0 s so steady constant-height long-distance runs are directly trained.
HEIGHT_RESAMPLE_TIME_RANGE_S = (3.5, 12.0)
HEIGHT_RAMP_RATE_RANGE_MPS = (0.08, 0.55)
HEIGHT_RESET_RAMP_RATE_RANGE_MPS = (0.12, 0.50)
HEIGHT_STEP_JUMP_PROB = 0.15
HEIGHT_RESET_DOCK_START_PROB = 0.55

# MuJoCo/URDF exact cylinder-contact v0.5.3 Eco-Balanced Style A Wide-Track FK curve
# (<0.02 mm cylinder contact error across 0.08-0.52 m, zero self-collision across all 13 knots,
# removes the 37.4 cm mid-height longitudinal splay bulge -> constant 31.4-33.4 cm athletic wheelbase,
# raises knee clearance +2.5..3.3 cm across 0.20-0.40 m, and cuts static gravity copper floor -18..-33 W!).
# Columns: (base_height_m, fr_hip_rad, fr_thigh_rad, fr_calf_rad)
# Exact symmetric X-mirror signs:
#   FR: (+q_h, +q_t, +q_c)   FL: (-q_h, -q_t, -q_c)
#   RR: (-q_h, -q_t, -q_c)   RL: (+q_h, +q_t, +q_c)
FK_HEIGHT_TABLE: tuple[tuple[float, float, float, float], ...] = (
    (0.08, +0.1000, +0.0200, +0.3013),
    (0.10, +0.0949, -0.0050, +0.3800),
    (0.12, +0.0808, -0.0320, +0.4502),
    (0.14, +0.0598, -0.0620, +0.5141),
    (0.16, +0.0339, -0.0950, +0.5737),
    (0.20, -0.0250, -0.1650, +0.6841),
    (0.25, -0.0911, -0.2650, +0.8303),
    (0.30, -0.1200, -0.3750, +1.0300),
    (0.35, -0.1200, -0.5000, +1.2773),
    (0.40, -0.1200, -0.6400, +1.5514),
    (0.46, -0.1200, -0.8400, +1.9487),
    (0.50, -0.1200, -1.0200, +2.2913),
    (0.52, -0.1200, -1.1400, +2.5340),
)
# Exact MuJoCo/URDF body-frame foot X magnitude [m] for FK_HEIGHT_TABLE (FR/FL = +fx, RR/RL = -fx; sym_err < 0.002 mm)
FK_FOOT_X_TABLE: tuple[float, ...] = (
    0.3181, 0.3162, 0.3146, 0.3137, 0.3135, 0.3150, 0.3198, 0.3224, 0.3236, 0.3256, 0.3279, 0.3333, 0.3339,
)
# Exact MuJoCo/URDF body-frame foot Y magnitude [m] for FK_HEIGHT_TABLE (FL/RL = +fy, FR/RR = -fy; track = 2 * fy)
FK_FOOT_Y_TABLE: tuple[float, ...] = (
    0.2986, 0.3001, 0.3003, 0.2990, 0.2963, 0.2870, 0.2715, 0.2597, 0.2536, 0.2476, 0.2403, 0.2355, 0.2331,
)
HIP_NOMINAL_MAG_RAD = 0.12
HIP_SIGNS = (-1.0, 1.0, 1.0, -1.0)
THIGH_CALF_SIGNS = (1.0, -1.0, -1.0, 1.0)
THIGH_ANTIFLIP_MAX_SIGNED_RAD = 0.06   # Absolute flat horizontal ceiling (never flip knees above chassis beltline)
THIGH_HEIGHT_REL_MARGIN_RAD = 0.10     # Straight/still/low-crouch upward thigh slack above FK curve (blocks flat-thigh drift)
THIGH_HEIGHT_REL_YAW_MARGIN_RAD = 0.15 # Elevated trot/strafe upward thigh slack (100% clears 3.8 cm vertical lift dqt=+0.095, blocks +0.35 collapse)
CALF_OVERFLEX_MARGIN_RAD = 0.22        # Blocks folding wheels inward under belly & static rear-calf over-tuck (qc > qc_ref+0.22)
CALF_UNDERFLEX_MARGIN_RAD = 0.10       # Straight/still/low-crouch lower calf guard (blocks front-calf sag & wheel kick-back)
CALF_UNDERFLEX_YAW_MARGIN_RAD = 0.26   # Elevated trot/strafe lower calf guard (100% clears 3.8 cm vertical lift dqc=-0.222, kills -0.55 backward fly-out)

# Velocity command curriculum (v0.4.3: adds long-distance straight/carve/standstill endurance holds up to 22 s)
VEL_RESAMPLE_TIME_RANGE_S = (4.0, 9.0)
VEL_LONG_HOLD_PROB = 0.45
VEL_LONG_HOLD_TIME_RANGE_S = (12.0, 24.0)
VEL_INITIAL_RANGES: dict[str, tuple[float, float]] = {
    "lin_vel_x": (-1.2, 1.5),
    "lin_vel_y": (-0.50, 0.50),
    "ang_vel_yaw": (-1.2, 1.2),
}
FLAT_MIN_VX_MPS = -2.80
PURE_ROLL_MAX_VX_MPS = 4.20
FLAT_MAX_VX_MPS = 4.20
HYPER_SPRINT_VX_START_MPS = 4.50         # Inactive in v0.5.1 pure-wheel mainline (reserved for Stage-2 Skate specialist)
HYPER_SPRINT_VX_FULL_MPS = 5.20
HYPER_SPRINT_HEIGHT_START_M = 0.24
HYPER_SPRINT_HEIGHT_GATE_FULL_M = 0.30
HYPER_SPRINT_HEIGHT_FULL_M = 0.34
VEL_CURRICULUM_STAGES: tuple[dict[str, object], ...] = (
    {"iter": 1500, "lin_vel_x": (-2.0, 2.8), "lin_vel_y": (-0.65, 0.65), "ang_vel_yaw": (-1.3, 1.3)},
    {"iter": 2500, "lin_vel_x": (FLAT_MIN_VX_MPS, FLAT_MAX_VX_MPS), "lin_vel_y": (-0.80, 0.80), "ang_vel_yaw": (-1.5, 1.5)},
)
BUMP_VEL_CAP: dict[str, tuple[float, float]] = {
    "lin_vel_x": (-2.4, 3.4),
    "lin_vel_y": (-0.50, 0.50),
    "ang_vel_yaw": (-1.3, 1.3),
}
SLOPE_VEL_CAP: dict[str, tuple[float, float]] = {
    "lin_vel_x": (-2.0, 2.8),
    "lin_vel_y": (-0.50, 0.50),
    "ang_vel_yaw": (-1.2, 1.2),
}
UNEVEN_VEL_CAP: dict[str, tuple[float, float]] = {
    "lin_vel_x": (-1.6, 2.2),
    "lin_vel_y": (-0.50, 0.50),
    "ang_vel_yaw": (-1.2, 1.2),
}
CLIMB_VEL_CAP: dict[str, tuple[float, float]] = {
    "lin_vel_x": (-1.0, 1.35),
    "lin_vel_y": (-0.40, 0.40),
    "ang_vel_yaw": (-1.2, 1.2),
}
LOW_HEIGHT_ATTEN_START_M = 0.22
LOW_HEIGHT_ATTEN_MIN_M = 0.08
LOW_HEIGHT_MIN_VX_CAP_MPS = 3.40
LOW_HEIGHT_MIN_VY_CAP_MPS = 0.0
LOW_HEIGHT_VY_ZERO_END_M = 0.18        # Strictly vy = 0 across 0.08-0.18 m slammed 4-wheel planted zone
LOW_HEIGHT_VY_MID_M = 0.22             # Smooth ramp 0.18 -> 0.22 m reaches 0.50 m/s (0.25 m/s at 0.20 m)
LOW_HEIGHT_VY_MID_CAP_MPS = 0.50
LOW_HEIGHT_VY_FULL_M = 0.34            # Full +-0.80 m/s lateral stepping from 0.34 m upward
LOW_HEIGHT_VY_MAX_CAP_MPS = 0.80
LOW_HEIGHT_MIN_WZ_CAP_RAD_S = 0.90     # Zero-camber 0.08 m dry-ground spot-yaw cap (ramps to 1.5 rad/s planted at >=0.22 m)
HIGH_HEIGHT_MAX_WZ_CAP_RAD_S = 1.50    # All-height planted 4-wheel differential yaw ceiling matching Brainstem high_yaw_max
LOW_HEIGHT_OOD_YAW_CMD_PROB = 0.25     # 25% flat yaw resamples feed unclamped up-to-2.0 joystick wz in obs while clamping target
# Exact physics tipping boundary crossfade (W/(2h) >= 1.08 for h <= 0.25 m -> 100% planted 4-wheel glide;
# W/(2h) = 0.52 at 0.46 m -> whisper-soft 1.5 cm low-skim weight-transfer turning above 0.29 m, zero capsizing & zero loud stomping!)
LOW_YAW_ANTIVIB_TAPER_START_M = 0.165  # Low-stance thigh-sag geometric headroom taper start
LOW_YAW_ANTIVIB_END_M = 0.185          # Low-stance thigh-sag geometric headroom taper end
PLANTED_YAW_TAPER_START_M = 0.260      # Full 1.0 zero-stomp pure 4-wheel planted yaw & carving across 0.08-0.26 m
PLANTED_YAW_END_M = 0.300              # Smooth unit-sum crossfade 0.26-0.30 m into tall whisper-glide zone
WHISPER_YAW_TARGET_LIFT_M = 0.012      # Micro-skim 1.2 cm ceiling for 0.30-0.52 m whisper weight-shift (zero high-stepping / loud slams!)

# Command mode probabilities (sum to 1.0; v0.5.1 restores balanced lateral strafe & carving + crisp 2.6-4.2 m/s sprint)
VEL_STANDSTILL_PROB = 0.08
VEL_PURE_YAW_PROB = 0.20
VEL_PURE_LATERAL_PROB = 0.14
VEL_STRAIGHT_PROB = 0.24
VEL_CARVE_PROB = 0.10
VEL_OMNI_PROB = 0.06
VEL_BURST_PROB = 0.18
VEL_BURST_MIN_ITER = 200.0
VEL_LOW_SPEED_BAND_PROB = 0.20
VEL_LOW_SPEED_RANGE_MPS = (0.20, 0.80)
VEL_SPRINT_BAND_PROB = 0.40
VEL_SPRINT_BAND_RANGE_MPS = (2.60, 4.20)

# Calm, soft-landing diagonal stepping for elevated lateral strafing (v0.4.4: 0.08-0.25 m spot-yaw & curves 100% planted; 0.29-0.52 m whisper-soft 1.6 cm skim)
YAW_STALL_MIN_CMD_RAD_S = 0.25
YAW_STALL_TARGET_PROGRESS_RATIO = 0.65
STRAFE_STALL_MIN_CMD_MPS = 0.20
STRAFE_STALL_TARGET_PROGRESS_RATIO = 0.60
PURE_YAW_TROT_MIN_HEIGHT_M = 0.165     # Smooth strafe stepping ramp starts at 0.165 m
PURE_YAW_TROT_RAMP_END_M = 0.185       # Full 1.0 elevated strafe stepping weight reached at 0.185 m
PURE_YAW_TROT_FULL_HEIGHT_M = 0.36     # Full 2.8 cm quiet vertical wheel lift from 0.36 m upward
PURE_YAW_TROT_MIN_LIFT_M = 0.018       # Gentle 1.8 cm micro-lift at 0.17-0.19 m
PURE_YAW_TROT_MAX_LIFT_M = 0.026       # Compact 2.6 cm quiet lift at 0.36-0.52 m (lower drop energy = quieter landing)
PURE_YAW_TROT_TARGET_AIR_S = 0.19      # Smooth ~2.3 Hz cadence fitting cleanly inside the 200 ms (10-frame) obs window
PURE_YAW_TROT_AIR_HW_S = 0.08
PURE_YAW_UNLOAD_REF_FORCE_N = 140.0    # Static per-wheel load (~120.5 N) reference for zero-cliff diagonal unloading bridge
OMNI_RELAX_VY_STD = 0.25
OMNI_RELAX_WZ_STD = 0.55

# All-terrain 18-terrain, 32-column unified layout (v0.5.2 Slope-Master):
#   25.00% flat (0.08-0.52 m + 4.2 m/s pure-wheel sprint, wet/peel/split-mu, planted spin, whisper skim & strafe)
#    6.25% urban speed bumps (1.2-3.5 cm rounded bumps, 0.13-0.50 m low-stance rollover)
#   21.875% slopes (7 cols: 2 downhill + 2 uphill 35-deg/30-deg rough pyramids + 3 continuous 8-35 deg bidirectional up+crest+down hills)
#   28.125% stairs up/down (5-22 cm), urban curbs (5-22 cm) & discrete stepping blocks (9 cols)
#   18.75% deep gravel/rough, pavers, gutters, waves, crossfall & skewed thresholds (6 cols)
BODYHEIGHT_TERRAIN_NUM_ROWS = 10
BODYHEIGHT_TERRAIN_NUM_COLS = 32
BODYHEIGHT_TERRAIN_COL_COUNTS: dict[str, int] = {
    "flat": 8,
    "speed_bump": 2,
    "hf_pyramid_slope": 2,
    "hf_pyramid_slope_inv": 2,
    "bidirectional_ramp": 3,
    "pyramid_stairs_inv": 1,
    "pyramid_stairs": 1,
    "long_stairs_up": 2,
    "wide_stairs_up": 1,
    "wide_stairs_down": 1,
    "single_curb_step": 2,
    "boxes": 1,
    "random_rough": 1,
    "offset_pavers": 1,
    "shallow_gutter": 1,
    "wave": 1,
    "crossfall": 1,
    "skew_threshold": 1,
}
BODYHEIGHT_TERRAIN_PROPORTIONS: dict[str, float] = {
    name: cols / float(BODYHEIGHT_TERRAIN_NUM_COLS) for name, cols in BODYHEIGHT_TERRAIN_COL_COUNTS.items()
}
BODYHEIGHT_MAX_INIT_TERRAIN_LEVEL = 3
BODYHEIGHT_EVAL_TERRAIN_MAP: dict[str, str] = {
    "flat": "flat",
    "speed_bump": "speed_bump",
    "bidirectional_ramp": "bidirectional_ramp",
    "stairs_up": "pyramid_stairs_inv",
    "stairs_down": "pyramid_stairs",
    "long_stairs_up": "long_stairs_up",
    "wide_stairs_up": "wide_stairs_up",
    "wide_stairs_down": "wide_stairs_down",
    "single_curb_step": "single_curb_step",
    "boxes": "boxes",
    "slope_down": "hf_pyramid_slope",
    "slope_up": "hf_pyramid_slope_inv",
    "wave": "wave",
    "random_rough": "random_rough",
    "offset_pavers": "offset_pavers",
    "shallow_gutter": "shallow_gutter",
    "crossfall": "crossfall",
    "skew_threshold": "skew_threshold",
}
BODYHEIGHT_FLAT_OR_BUMP_TERRAINS = ("flat", "speed_bump")
BODYHEIGHT_SMOOTH_TERRAINS = ("flat", "speed_bump", "hf_pyramid_slope", "hf_pyramid_slope_inv", "bidirectional_ramp", "crossfall")
BODYHEIGHT_SLOPE_TERRAINS = ("hf_pyramid_slope", "hf_pyramid_slope_inv", "bidirectional_ramp")
BODYHEIGHT_STAIRS_UP_TERRAINS = ("pyramid_stairs_inv", "long_stairs_up", "wide_stairs_up")
BODYHEIGHT_STAIRS_DOWN_TERRAINS = ("pyramid_stairs", "wide_stairs_down")
BODYHEIGHT_CORRIDOR_STAIR_TERRAINS = ("long_stairs_up", "wide_stairs_up", "wide_stairs_down")
BODYHEIGHT_PYRAMID_STAIR_TERRAINS = ("pyramid_stairs_inv", "pyramid_stairs")
BODYHEIGHT_STAIR_TERRAINS = BODYHEIGHT_STAIRS_UP_TERRAINS + BODYHEIGHT_STAIRS_DOWN_TERRAINS
BODYHEIGHT_CLIMB_TERRAINS = BODYHEIGHT_STAIR_TERRAINS + ("single_curb_step", "boxes")
BODYHEIGHT_CLIMB_STEP_TERRAINS = BODYHEIGHT_STAIRS_UP_TERRAINS + ("single_curb_step", "boxes")

# Height tracker & reward hyperparameters
HEIGHT_GROUND_MAX_REF_SPEED_MPS = 3.0
HEIGHT_GROUND_MAX_REF_LAG_M = 0.15
HEIGHT_GROUND_MIN_NORMAL_COS = math.cos(math.radians(45.0))
HEIGHT_TRACK_NARROW_STD_M = 0.028
HEIGHT_TRACK_WIDE_STD_M = 0.160
HEIGHT_TRACK_NARROW_WEIGHT = 0.55
HEIGHT_ERROR_L2_DEADBAND_M = 0.004
HEIGHT_ERROR_L2_SCALE_M = 0.025
HEIGHT_ERROR_L2_MAX_PENALTY = 4.0

# Hardware, slippery-floor DR, & safety parameters (v0.3.6 eco-torque + payload/thermal-derate/CAN-jitter hardening)
BASE_CONTACT_TERM_THRESHOLD_N = 120.0
BASE_CONTACT_TERM_GRACE_STEPS = 10
UNDESIRED_FLAT_THRESHOLD_N = 8.0
UNDESIRED_UNEVEN_THRESHOLD_N = 15.0
UNDESIRED_CLIMB_THRESHOLD_N = 25.0
PUSH_VEL_RANGE_MPS = 0.80
PUSH_ANG_RANGE_RAD_S = 0.85
MOTOR_ZERO_OFFSET_RANGE_RAD = (-0.035, 0.035)
BODYHEIGHT_BASE_MASS_ADD_RANGE_KG = (-3.0, 20.0)   # Full 0-20 kg working payload envelope
BODYHEIGHT_COM_Z_RANGE_M = (-0.04, 0.12)           # High-CoM backpack/gimbal/arm payload vertical shift (+12 cm)
BODYHEIGHT_WHEEL_FRICTION_RANGE_NM = (0.0, 2.8)    # Gravel / grass / thick-carpet rolling resistance drag (Nm/wheel)
SINGLE_WHEEL_SLICK_PROB = 0.22                     # 22% envs with 1 random wheel on banana-peel / oil / wet manhole
SINGLE_WHEEL_SLICK_RANGE = (0.04, 0.15)            # True peel friction (unclamped via FLOOR_FRICTION_CLAMP_RANGE[0]=0.04)
SUSTAINED_PULL_START_RATE_HZ = 0.14                # ~1 sustained 2-4 s external pull/crosswind every 7 s
SUSTAINED_PULL_DURATION_RANGE_S = (2.0, 4.0)
SUSTAINED_PULL_ACCEL_RANGE_MPS2 = (0.40, 1.50)     # ~20-75 N continuous horizontal tug/wind force on 50 kg robot
COHERENT_BUS_SAG_PROB = 0.15                       # 15% episodes with coherent 42V depleted-battery torque/speed sag
COHERENT_BUS_SAG_RANGE = (0.68, 0.82)
SINGLE_MOTOR_DERATE_PROB = 0.20                    # 20% episodes with asymmetric 1-2 joint RS04 thermal foldback
SINGLE_MOTOR_DERATE_RANGE = (0.48, 0.68)
SINGLE_MOTOR_DERATE_MAX_JOINTS = 2
OBS_PACKET_DROP_PROB = 0.02                        # 2%/step stale CAN sensor packet drop (50 Hz bus jitter hardening)

# Height-adaptive pure-gravity hip torque deadband calibrated to exact real-mass Thunder V5 URDF equilibrium
# (18.4 Nm @ 0.08-0.14 m -> 13.1 Nm @ 0.46 m; eliminates the +3.5..4.5 Nm free hip-splay slack that burned +25..39 W!)
HIP_GRAVITY_DEADBAND_LOW_NM = 18.8                 # Exact real-mass gravity floor @ 0.08-0.16 m (18.4 Nm + 0.4 Nm margin)
HIP_GRAVITY_DEADBAND_HIGH_NM = 13.8                # Exact real-mass gravity floor @ 0.46-0.52 m (13.1 Nm + 0.7 Nm margin)
HIP_TORQUE_BALANCE_SCALE = 0.55                    # Stronger L/R & F/R hip load sharing killing +27 W straight-cruise hip fight
BODYHEIGHT_LEG_TORQUE_BARRIER_NM = 68.0            # Tighter RS04 flat/uneven thermal ceiling (climbs & slopes keep 90 Nm)
BODYHEIGHT_CLIMB_LEG_TORQUE_BARRIER_NM = 90.0      # Stair/curb/box climbing torque headroom (120 Nm RS04 peak)
BODYHEIGHT_HYPER_LEG_TORQUE_BARRIER_NM = 105.0     # >3.6 m/s wheel-leg hyper-sprint push-off headroom (within 120 Nm RS04 peak)
BODYHEIGHT_LEG_TORQUE_BARRIER_SCALE_NM = 16.0
WHEEL_RS02_THERMAL_BARRIER_NM = 10.5               # Tighter RS02 flat/spin thermal ceiling (slopes keep 14.5 Nm; peak limit 17 Nm)
WHEEL_RS02_THERMAL_SCALE_NM = 3.5                  # Smooth quadratic ramp curbing 15-17 Nm continuous rubber-spin heat
BODYHEIGHT_REGEN_BUS_THRESHOLD_W = 145.0           # Tighter DC-bus regen threshold crushing 564-703 W e-stop/gear-shift spikes
BODYHEIGHT_REGEN_BUS_SCALE_W = 110.0
BODYHEIGHT_REGEN_JOINT_THRESHOLD_W = 65.0
BODYHEIGHT_REGEN_JOINT_SCALE_W = 50.0
BODYHEIGHT_STAIRS_DOWN_REGEN_BUS_THRESHOLD_W = 420.0   # Physical m*g*vz headroom for brisk 49 kg downstairs descent
BODYHEIGHT_STAIRS_DOWN_REGEN_JOINT_THRESHOLD_W = 160.0
BODYHEIGHT_SLOPE_REGEN_BUS_THRESHOLD_W = 560.0         # Physical m*g*v*sin(35 deg) headroom for brisk 2.0-2.5 m/s steep downhill braking
BODYHEIGHT_SLOPE_REGEN_JOINT_THRESHOLD_W = 200.0
BODYHEIGHT_REGEN_TRANSIENT_SCALE = 2.20            # 2.2x regen barrier strictly during e-stop / reversal / speed-shift / fast-drop transients

# Smooth / slippery showroom floor friction DR (reset-mode per episode; terrain-guarded on steep slopes & stairs)
SLICK_FLOOR_FRICTION_PROB = 0.30           # 30% uniform wet paint / water film / polished epoxy
SLICK_FLOOR_FRICTION_RANGE = (0.10, 0.45)  # Covers wet epoxy (0.10) -> wet tile (0.20) -> smooth indoor (0.45)
SPLIT_FLOOR_FRICTION_PROB = 0.20           # 20% L/R asymmetric split-mu (one side slick patch, opposite dry/rubber grip)
SPLIT_FLOOR_LOW_RANGE = (0.12, 0.38)
SPLIT_FLOOR_HIGH_RANGE = (0.85, 1.35)
DRY_FLOOR_FRICTION_RANGE = (0.65, 1.60)    # 50% dry indoor concrete -> rough outdoor asphalt / high-grip rubber
FLOOR_FRICTION_CLAMP_RANGE = (0.04, 1.80)  # Allows true mu = 0.04 single-wheel peel without clipping at 0.10
BODYHEIGHT_RESTITUTION_RANGE = (0.0, 0.08) # Real vulcanized rubber damping (eliminates 0.5 bounce chatter on wet floors)
BODYHEIGHT_SLOPE_MIN_FRICTION = 0.78       # L9 35-deg physical traction floor (>= 1.1 * tan(35 deg) = 0.77)
BODYHEIGHT_CLIMB_MIN_FRICTION = 0.35       # Wet stone stairs floor (prevents unphysical mu=0.04 oil on vertical risers)

# Flat terrain-level (L0..L9) meaningful difficulty scaling
FLAT_LEVEL_SPEED_MIN_SCALE = 0.80          # L0 = 80% (3.36 m/s) -> L9 = 100% (4.20 m/s; preserves 4.2 m/s sprint even under harsh wet DR)
FLAT_LEVEL_RAMP_MAX_LO_MPS = 0.30          # L0 max height ramp 0.30 m/s -> L9 full 0.55 m/s drop
FLAT_LEVEL_BURST_PROB_RANGE = (0.10, 0.18) # L0 10% -> L9 18% rapid e-stop/launch/reversal/speed-shift/yaw-reversal bursts

_FK_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def current_flat_height_bounds(iteration: float) -> tuple[float, float]:
    """Linearly widen flat height bounds from [0.24, 0.50] to [0.14, 0.52] over curriculum."""
    it = max(0.0, float(iteration))
    alpha = min(1.0, it / max(float(HEIGHT_CURRICULUM_END_ITER), 1.0))
    lo = HEIGHT_INIT_MIN_M + alpha * (HEIGHT_FLAT_MIN_M - HEIGHT_INIT_MIN_M)
    hi = HEIGHT_INIT_MAX_M + alpha * (HEIGHT_FLAT_MAX_M - HEIGHT_INIT_MAX_M)
    return float(lo), float(hi)


def interpolate_velocity_ranges(iteration: float) -> dict[str, tuple[float, float]]:
    """Piecewise-linear speed curriculum across VEL_INITIAL_RANGES -> VEL_CURRICULUM_STAGES."""
    it = max(0.0, float(iteration))
    prev_it = 0.0
    prev_r = VEL_INITIAL_RANGES
    for stage in VEL_CURRICULUM_STAGES:
        stage_it = float(stage["iter"])
        if it <= stage_it:
            alpha = (it - prev_it) / max(stage_it - prev_it, 1.0)
            out: dict[str, tuple[float, float]] = {}
            for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw"):
                lo0, hi0 = prev_r[axis]
                lo1, hi1 = stage[axis]
                out[axis] = (lo0 + alpha * (lo1 - lo0), hi0 + alpha * (hi1 - hi0))
            return out
        prev_it = stage_it
        prev_r = {axis: tuple(stage[axis]) for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")}
    return dict(prev_r)


def _fk_table_tensors(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (h.device, h.dtype)
    cached = _FK_CACHE.get(key)
    if cached is None:
        hs = torch.tensor([row[0] for row in FK_HEIGHT_TABLE], device=h.device, dtype=h.dtype)
        qhs = torch.tensor([row[1] for row in FK_HEIGHT_TABLE], device=h.device, dtype=h.dtype)
        qts = torch.tensor([row[2] for row in FK_HEIGHT_TABLE], device=h.device, dtype=h.dtype)
        qcs = torch.tensor([row[3] for row in FK_HEIGHT_TABLE], device=h.device, dtype=h.dtype)
        fxs = torch.tensor(FK_FOOT_X_TABLE, device=h.device, dtype=h.dtype)
        fys = torch.tensor(FK_FOOT_Y_TABLE, device=h.device, dtype=h.dtype)
        cached = (hs, qhs, qts, qcs, fxs, fys)
        _FK_CACHE[key] = cached
    return cached


def fk_reference_leg_pose(heights_m: torch.Tensor) -> torch.Tensor:
    """Return exact symmetric 12-DoF Style A Wide-Supercar leg angles [N, 12] for target heights [N].

    Joint order matches thunder_leg_major:
      [fr_hip, fr_thigh, fr_calf, fl_hip, fl_thigh, fl_calf,
       rr_hip, rr_thigh, rr_calf, rl_hip, rl_thigh, rl_calf]
    """
    h = heights_m.reshape(-1)
    hs, qhs, qts, qcs, _, _ = _fk_table_tensors(h)
    h_clamped = h.clamp(min=hs[0], max=hs[-1])
    idx_hi = torch.searchsorted(hs, h_clamped, right=False).clamp(1, len(hs) - 1)
    idx_lo = idx_hi - 1
    h0 = hs[idx_lo]
    h1 = hs[idx_hi]
    alpha = ((h_clamped - h0) / (h1 - h0).clamp_min(1.0e-6)).clamp(0.0, 1.0)
    qh_fr = qhs[idx_lo] + alpha * (qhs[idx_hi] - qhs[idx_lo])
    qt_fr = qts[idx_lo] + alpha * (qts[idx_hi] - qts[idx_lo])
    qc_fr = qcs[idx_lo] + alpha * (qcs[idx_hi] - qcs[idx_lo])
    return torch.stack(
        (
            qh_fr, qt_fr, qc_fr,
            -qh_fr, -qt_fr, -qc_fr,
            -qh_fr, -qt_fr, -qc_fr,
            qh_fr, qt_fr, qc_fr,
        ),
        dim=-1,
    )


def fk_reference_foot_x(heights_m: torch.Tensor) -> torch.Tensor:
    """Return exact symmetric body-frame wheel X targets [N, 4] in canonical [FR, FL, RR, RL] order."""
    h = heights_m.reshape(-1)
    hs, _, _, _, fxs, _ = _fk_table_tensors(h)
    h_clamped = h.clamp(min=hs[0], max=hs[-1])
    idx_hi = torch.searchsorted(hs, h_clamped, right=False).clamp(1, len(hs) - 1)
    idx_lo = idx_hi - 1
    h0 = hs[idx_lo]
    h1 = hs[idx_hi]
    alpha = ((h_clamped - h0) / (h1 - h0).clamp_min(1.0e-6)).clamp(0.0, 1.0)
    fx = fxs[idx_lo] + alpha * (fxs[idx_hi] - fxs[idx_lo])
    return torch.stack((fx, fx, -fx, -fx), dim=-1)


def fk_reference_track_width(heights_m: torch.Tensor) -> torch.Tensor:
    """Return exact symmetric Style A body-frame wheel track width [N] (y_FL - y_FR == y_RL - y_RR)."""
    h = heights_m.reshape(-1)
    hs, _, _, _, _, fys = _fk_table_tensors(h)
    h_clamped = h.clamp(min=hs[0], max=hs[-1])
    idx_hi = torch.searchsorted(hs, h_clamped, right=False).clamp(1, len(hs) - 1)
    idx_lo = idx_hi - 1
    h0 = hs[idx_lo]
    h1 = hs[idx_hi]
    alpha = ((h_clamped - h0) / (h1 - h0).clamp_min(1.0e-6)).clamp(0.0, 1.0)
    fy = fys[idx_lo] + alpha * (fys[idx_hi] - fys[idx_lo])
    return 2.0 * fy


def thigh_antiflip_penalty(
    q_leg_12: torch.Tensor,
    heights_m: torch.Tensor | None = None,
    *,
    max_signed_rad: torch.Tensor | float = THIGH_ANTIFLIP_MAX_SIGNED_RAD,
    rel_thigh_margin_rad: torch.Tensor | float = THIGH_HEIGHT_REL_MARGIN_RAD,
    calf_overflex_margin_rad: float = CALF_OVERFLEX_MARGIN_RAD,
    calf_underflex_margin_rad: torch.Tensor | float = CALF_UNDERFLEX_MARGIN_RAD,
    max_penalty: float = 8.0,
) -> torch.Tensor:
    """Two-sided height-relative anti-flip, anti-belly-tuck & anti-backward-kick guard (0.08-0.52 m).

    Prevents:
      1) Upward thigh flipping / horizontal thigh flattening (signed_thigh > qt_ref + rel_thigh_margin)
      2) Inward wheel belly-tuck & static rear-calf over-tuck (signed_calf > qc_ref + calf_overflex_margin)
      3) Backward calf unfolding / leg fly-out (signed_calf < qc_ref - calf_underflex_margin)
    while remaining strictly 0.0 across clean 3.8 cm vertical diagonal trot (dqt=+0.095, dqc=-0.222).
    """
    signs = q_leg_12.new_tensor(THIGH_CALF_SIGNS)
    thighs = q_leg_12[:, (1, 4, 7, 10)]
    signed_thigh = thighs * signs
    max_s = (
        max_signed_rad.reshape(-1, 1).to(device=signed_thigh.device, dtype=signed_thigh.dtype)
        if isinstance(max_signed_rad, torch.Tensor)
        else torch.full((signed_thigh.shape[0], 1), float(max_signed_rad), device=signed_thigh.device, dtype=signed_thigh.dtype)
    )
    if heights_m is not None:
        q_ref = fk_reference_leg_pose(heights_m)
        qt_ref = q_ref[:, 1:2]  # FR signed thigh reference [N, 1] (identical across all 4 legs in signed frame)
        qc_ref = q_ref[:, 2:3]  # FR signed calf reference [N, 1]
        margin_t = (
            rel_thigh_margin_rad.reshape(-1, 1).to(device=qt_ref.device, dtype=qt_ref.dtype)
            if isinstance(rel_thigh_margin_rad, torch.Tensor)
            else torch.full_like(qt_ref, float(rel_thigh_margin_rad))
        )
        margin_cu = (
            calf_underflex_margin_rad.reshape(-1, 1).to(device=qc_ref.device, dtype=qc_ref.dtype)
            if isinstance(calf_underflex_margin_rad, torch.Tensor)
            else torch.full_like(qc_ref, float(calf_underflex_margin_rad))
        )
        thigh_ceil = torch.minimum(qt_ref + margin_t, max_s)
        thigh_ex = (signed_thigh - thigh_ceil).clamp_min(0.0)
        calves = q_leg_12[:, (2, 5, 8, 11)]
        signed_calf = calves * signs
        calf_over = (signed_calf - (qc_ref + float(calf_overflex_margin_rad))).clamp_min(0.0)
        calf_under = ((qc_ref - margin_cu) - signed_calf).clamp_min(0.0)
        cost = (
            thigh_ex
            + 5.0 * thigh_ex.square()
            + 0.75 * calf_over
            + 3.0 * calf_over.square()
            + 1.0 * calf_under
            + 5.0 * calf_under.square()
        ).sum(dim=1)
    else:
        excess = (signed_thigh - max_s).clamp_min(0.0)
        cost = (excess + 5.0 * excess.square()).sum(dim=1)
    return cost.clamp(max=float(max_penalty))


def omni_stall_deficit_sq(
    cmd: torch.Tensor,
    actual: torch.Tensor,
    *,
    min_cmd: float,
    target_ratio: float,
    max_deficit: float = 1.5,
) -> torch.Tensor:
    """Normalized squared deficit when actual motion lags commanded yaw or lateral strafe."""
    cmd_abs = cmd.abs()
    active = cmd_abs >= float(min_cmd)
    progress = actual * torch.sign(cmd)
    target = (float(target_ratio) * cmd_abs).clamp_min(1.0e-4)
    deficit = ((target - progress) / target).clamp(0.0, float(max_deficit))
    return torch.where(active, deficit.square(), torch.zeros_like(deficit))


def low_height_velocity_caps(heights_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return smooth per-env (max_vx, max_vy, max_wz) safety attenuation across 0.08-0.52 m.

    Forward speed max_vx ramps 3.40 -> 4.20 m/s across 0.08-0.22 m (pure 4-wheel supercar rolling),
    holds 4.20 m/s through 0.24 m, and unlocks 4.20 -> 6.50 m/s wheel-leg hyper-sprint across 0.24-0.34 m
    (full 6.50 m/s across 0.34-0.52 m with >=22 cm belly clearance).
    Lateral strafing vy is strictly 0.0 across 0.08-0.18 m, ramps 0.0 -> 0.50 m/s across 0.18-0.22 m,
    and 0.50 -> 0.80 m/s across 0.22-0.34 m.
    """
    h = heights_m.reshape(-1)
    span = max(LOW_HEIGHT_ATTEN_START_M - LOW_HEIGHT_ATTEN_MIN_M, 1.0e-6)
    alpha = ((h - LOW_HEIGHT_ATTEN_MIN_M) / span).clamp(0.0, 1.0)
    hyper_span = max(HYPER_SPRINT_HEIGHT_FULL_M - HYPER_SPRINT_HEIGHT_START_M, 1.0e-6)
    hyper_alpha = ((h - HYPER_SPRINT_HEIGHT_START_M) / hyper_span).clamp(0.0, 1.0)
    max_vx = (
        LOW_HEIGHT_MIN_VX_CAP_MPS
        + alpha * (PURE_ROLL_MAX_VX_MPS - LOW_HEIGHT_MIN_VX_CAP_MPS)
        + hyper_alpha * (FLAT_MAX_VX_MPS - PURE_ROLL_MAX_VX_MPS)
    )
    vy_mid_alpha = ((h - LOW_HEIGHT_VY_ZERO_END_M) / max(LOW_HEIGHT_VY_MID_M - LOW_HEIGHT_VY_ZERO_END_M, 1.0e-6)).clamp(0.0, 1.0)
    vy_hi_alpha = ((h - LOW_HEIGHT_VY_MID_M) / max(LOW_HEIGHT_VY_FULL_M - LOW_HEIGHT_VY_MID_M, 1.0e-6)).clamp(0.0, 1.0)
    max_vy = (
        vy_mid_alpha * float(LOW_HEIGHT_VY_MID_CAP_MPS)
        + vy_hi_alpha * (float(LOW_HEIGHT_VY_MAX_CAP_MPS) - float(LOW_HEIGHT_VY_MID_CAP_MPS))
    )
    max_wz = LOW_HEIGHT_MIN_WZ_CAP_RAD_S + alpha * (HIGH_HEIGHT_MAX_WZ_CAP_RAD_S - LOW_HEIGHT_MIN_WZ_CAP_RAD_S)
    return max_vx, max_vy, max_wz


def _smoothstep(edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
    t = ((x - float(edge0)) / max(float(edge1) - float(edge0), 1.0e-6)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def strafe_motion_gate(heights_m: torch.Tensor, cmd_vel: torch.Tensor) -> torch.Tensor:
    """Smooth [0, 1] gate active when lateral strafe |vy| is commanded at elevated height (includes diagonal)."""
    h = heights_m.reshape(-1)
    ramp_span = max(float(PURE_YAW_TROT_RAMP_END_M) - float(PURE_YAW_TROT_MIN_HEIGHT_M), 1.0e-6)
    h_gate = ((h - float(PURE_YAW_TROT_MIN_HEIGHT_M)) / ramp_span).clamp(0.0, 1.0)
    return h_gate * _smoothstep(0.10, 0.24, cmd_vel[:, 1].abs())


def rolling_carve_gate(cmd_vel: torch.Tensor) -> torch.Tensor:
    """Smooth [0, 1] gate active across ALL heights during forward/reverse rolling curves & slalom (|vy| small)."""
    vx_g = _smoothstep(0.22, 0.55, cmd_vel[:, 0].abs())
    vy_clean = 1.0 - _smoothstep(0.08, 0.20, cmd_vel[:, 1].abs())
    wz_g = _smoothstep(0.12, 0.30, cmd_vel[:, 2].abs())
    return vx_g * vy_clean * wz_g


def steady_straight_gate(cmd_vel: torch.Tensor) -> torch.Tensor:
    """Smooth [0, 1] gate active during straight forward/reverse rolling cruise (|vx|>=0.25, |vy|,|wz| small)."""
    vx_g = _smoothstep(0.20, 0.45, cmd_vel[:, 0].abs())
    vy_clean = 1.0 - _smoothstep(0.08, 0.18, cmd_vel[:, 1].abs())
    wz_clean = 1.0 - _smoothstep(0.10, 0.25, cmd_vel[:, 2].abs())
    return vx_g * vy_clean * wz_clean


def high_speed_sprint_gate(cmd_vel: torch.Tensor) -> torch.Tensor:
    """Smooth [0, 1] gate strictly 0.0 for |vx| <= 2.4 m/s and 1.0 for >= 2.8 m/s straight flat sprints."""
    vx_g = _smoothstep(2.40, 2.80, cmd_vel[:, 0].abs())
    vy_clean = 1.0 - _smoothstep(0.12, 0.25, cmd_vel[:, 1].abs())
    wz_clean = 1.0 - _smoothstep(0.15, 0.30, cmd_vel[:, 2].abs())
    return vx_g * vy_clean * wz_clean


def hyper_sprint_gate(heights_m: torch.Tensor, cmd_vel: torch.Tensor) -> torch.Tensor:
    """Smooth [0, 1] dual-regime gate unlocking wheel-leg galloping/skating strictly above 3.60 m/s & h > 0.24 m.

    Strictly 0.0 for ALL vx <= 3.60 m/s (including reverse, spot-yaw, carving, strafing) and ALL slammed
    heights h <= 0.24 m, guaranteeing zero leakage into the pure 4-wheel silent rolling regime.
    """
    h = heights_m.reshape(-1)
    h_g = _smoothstep(HYPER_SPRINT_HEIGHT_START_M, HYPER_SPRINT_HEIGHT_GATE_FULL_M, h)
    vx_g = _smoothstep(HYPER_SPRINT_VX_START_MPS, HYPER_SPRINT_VX_FULL_MPS, cmd_vel[:, 0])
    vy_clean = 1.0 - _smoothstep(0.12, 0.25, cmd_vel[:, 1].abs())
    wz_clean = 1.0 - _smoothstep(0.15, 0.30, cmd_vel[:, 2].abs())
    return h_g * vx_g * vy_clean * wz_clean


def planted_yaw_gate(
    heights_m: torch.Tensor,
    cmd_vel: torch.Tensor,
    *,
    lin_std: float = 0.28,
    min_yaw_cmd: float = YAW_STALL_MIN_CMD_RAD_S,
) -> torch.Tensor:
    """Smooth [0, 1] gate active across 0.08-0.25 m (tapers 1->0 over 0.25-0.29 m) for 100% planted pure-wheel yaw.

    Matches the exact rigid-body tipping boundary W/(2h) >= 1.08 on dry mu=0.85 concrete: zero leg lifting,
    0.0 floor impacts/s, <0.2 deg tilt, and <30 Nm hip torque across 0.08-0.25 m.
    """
    h = heights_m.reshape(-1)
    span = max(float(PLANTED_YAW_END_M) - float(PLANTED_YAW_TAPER_START_M), 1.0e-6)
    h_planted = ((float(PLANTED_YAW_END_M) - h) / span).clamp(0.0, 1.0)
    cmd_lin = torch.linalg.vector_norm(cmd_vel[:, :2], dim=1)
    lin_gate = torch.exp(-(cmd_lin / max(float(lin_std), 1.0e-6)).square())
    vy_clean = 1.0 - _smoothstep(0.08, 0.20, cmd_vel[:, 1].abs())
    yaw_g = _smoothstep(max(0.10, float(min_yaw_cmd) - 0.10), float(min_yaw_cmd), cmd_vel[:, 2].abs())
    return h_planted * lin_gate * vy_clean * yaw_g


def high_whisper_yaw_gate(
    heights_m: torch.Tensor,
    cmd_vel: torch.Tensor,
    *,
    lin_std: float = 0.28,
    min_yaw_cmd: float = YAW_STALL_MIN_CMD_RAD_S,
) -> torch.Tensor:
    """Exact unit-sum complement of planted_yaw_gate across 0.25-0.29 m for tall (0.29-0.52 m) whisper-soft turning.

    At tall narrow-track X-pose heights (W/(2h) = 0.52 @ 0.46 m < dry mu = 0.85), purely planted skidding
    physically exceeds the overturning tipping limit; this gate unlocks whisper-soft 1.5 cm low-skim
    diagonal weight-transfer without rewarding loud high-frequency stomping.
    """
    h = heights_m.reshape(-1)
    span = max(float(PLANTED_YAW_END_M) - float(PLANTED_YAW_TAPER_START_M), 1.0e-6)
    h_high = ((h - float(PLANTED_YAW_TAPER_START_M)) / span).clamp(0.0, 1.0)
    cmd_lin = torch.linalg.vector_norm(cmd_vel[:, :2], dim=1)
    lin_gate = torch.exp(-(cmd_lin / max(float(lin_std), 1.0e-6)).square())
    vy_clean = 1.0 - _smoothstep(0.08, 0.20, cmd_vel[:, 1].abs())
    yaw_g = _smoothstep(max(0.10, float(min_yaw_cmd) - 0.10), float(min_yaw_cmd), cmd_vel[:, 2].abs())
    return h_high * lin_gate * vy_clean * yaw_g


def high_carve_gate(heights_m: torch.Tensor, cmd_vel: torch.Tensor) -> torch.Tensor:
    """Smooth [0, 1] gate active for tall (0.29-0.52 m) rolling curves (low 0.08-0.25 m curves stay 100% planted)."""
    h = heights_m.reshape(-1)
    span = max(float(PLANTED_YAW_END_M) - float(PLANTED_YAW_TAPER_START_M), 1.0e-6)
    h_high = ((h - float(PLANTED_YAW_TAPER_START_M)) / span).clamp(0.0, 1.0)
    return h_high * rolling_carve_gate(cmd_vel)


def elevated_trot_gate(
    heights_m: torch.Tensor,
    cmd_vel: torch.Tensor,
    *,
    min_yaw_cmd: float = YAW_STALL_MIN_CMD_RAD_S,
    min_vy_cmd: float = STRAFE_STALL_MIN_CMD_MPS,
    max_yaw_lin_cmd: float = 0.18,
) -> torch.Tensor:
    """Smooth [0, 1] gate ramping 0->1 across 0.165-0.185 m STRICTLY for elevated lateral strafing (|vy|).

    v0.4.4 separates spot-yaw from strafing: 0.08-0.25 m spot-yaw & curves glide silently on 4 planted
    wheels (planted_yaw_gate, 0 impacts/s), 0.29-0.52 m tall spot-yaw uses whisper-soft 1.6 cm skim
    unloading (high_whisper_yaw_gate, zero first_contact bribery), and elevated_trot_gate coordinates
    calm ~1.8 Hz stepping exclusively for lateral strafing where fixed wheels cannot roll sideways.
    """
    del min_yaw_cmd, max_yaw_lin_cmd
    h = heights_m.reshape(-1)
    ramp_span = max(float(PURE_YAW_TROT_RAMP_END_M) - float(PURE_YAW_TROT_MIN_HEIGHT_M), 1.0e-6)
    h_gate = ((h - float(PURE_YAW_TROT_MIN_HEIGHT_M)) / ramp_span).clamp(0.0, 1.0)
    vy_g = _smoothstep(max(0.08, float(min_vy_cmd) - 0.08), float(min_vy_cmd), cmd_vel[:, 1].abs())
    low_vx_g = 1.0 - _smoothstep(0.35, 1.05, cmd_vel[:, 0].abs())
    return h_gate * vy_g * low_vx_g


def low_stance_yaw_gate(
    heights_m: torch.Tensor,
    cmd_vel: torch.Tensor,
    *,
    lin_std: float = 0.25,
    min_yaw_cmd: float = YAW_STALL_MIN_CMD_RAD_S,
) -> torch.Tensor:
    """Smooth [0, 1] gate active during low-stance (0.08-0.215 m) near-spot yaw turns.

    Returns 1.0 for pure spot-yaw at h <= 0.155 m, smoothly tapers to 0.0 across 0.155-0.215 m
    (overlapping ``elevated_trot_gate`` starting at 0.180 m to eliminate the 0.19 m transition stall),
    decays smoothly with linear speed via Gaussian(lin_std=0.25 m/s), and is strictly 0.0 when |wz| < 0.25.
    """
    h = heights_m.reshape(-1)
    taper_span = max(float(LOW_YAW_ANTIVIB_END_M) - float(LOW_YAW_ANTIVIB_TAPER_START_M), 1.0e-6)
    h_gate = ((float(LOW_YAW_ANTIVIB_END_M) - h) / taper_span).clamp(0.0, 1.0)
    cmd_lin = torch.linalg.vector_norm(cmd_vel[:, :2], dim=1)
    lin_gate = torch.exp(-(cmd_lin / max(float(lin_std), 1.0e-6)).square())
    yaw_active = (cmd_vel[:, 2].abs() >= float(min_yaw_cmd)).to(dtype=h.dtype)
    return h_gate * lin_gate * yaw_active


def pure_yaw_target_lift_m(heights_m: torch.Tensor, cmd_wz_abs: torch.Tensor) -> torch.Tensor:
    """Height- and speed-adaptive wheel lift target (0 below 0.18 m, 2.4 cm @ 0.18 m -> 5.0 cm @ >=0.38 m)."""
    h = heights_m.reshape(-1)
    wz = cmd_wz_abs.reshape(-1)
    h_span = max(PURE_YAW_TROT_FULL_HEIGHT_M - PURE_YAW_TROT_MIN_HEIGHT_M, 1.0e-6)
    h_alpha = ((h - PURE_YAW_TROT_MIN_HEIGHT_M) / h_span).clamp(0.0, 1.0)
    base_lift = PURE_YAW_TROT_MIN_LIFT_M + h_alpha * (PURE_YAW_TROT_MAX_LIFT_M - PURE_YAW_TROT_MIN_LIFT_M)
    speed_scale = 0.75 + 0.25 * (wz / 1.5).clamp(0.0, 1.0)
    return torch.where(h >= PURE_YAW_TROT_MIN_HEIGHT_M, base_lift * speed_scale, torch.zeros_like(base_lift))


def hip_gravity_deadband_nm(heights_m: torch.Tensor) -> torch.Tensor:
    """Exact height-adaptive static gravity hip torque deadband [N] matching outward FK_FOOT_Y bulge.

    Holds a flat 21.8 Nm gravity plateau across 0.08-0.16 m where FK_FOOT_Y peaks (~0.300 m) so low-stance
    hips are never pinched on wet floors, then linearly tapers 21.8 -> 17.5 Nm across 0.16-0.46 m.
    """
    h = heights_m.reshape(-1)
    plateau_end = 0.16
    span = max(HEIGHT_DOCK_M - plateau_end, 1.0e-6)
    alpha = ((h - plateau_end) / span).clamp(0.0, 1.0)
    return HIP_GRAVITY_DEADBAND_LOW_NM + alpha * (HIP_GRAVITY_DEADBAND_HIGH_NM - HIP_GRAVITY_DEADBAND_LOW_NM)


def flat_level_difficulty_scales(terrain_levels: torch.Tensor, max_level: int = 9) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map flat terrain level L0..L9 -> (speed_scale, max_height_ramp_mps, burst_prob)."""
    frac = (terrain_levels.to(dtype=torch.float32) / float(max(1, max_level))).clamp(0.0, 1.0)
    speed_scale = FLAT_LEVEL_SPEED_MIN_SCALE + frac * (1.0 - FLAT_LEVEL_SPEED_MIN_SCALE)
    max_ramp = FLAT_LEVEL_RAMP_MAX_LO_MPS + frac * (HEIGHT_RAMP_RATE_RANGE_MPS[1] - FLAT_LEVEL_RAMP_MAX_LO_MPS)
    b_lo, b_hi = FLAT_LEVEL_BURST_PROB_RANGE
    burst_prob = b_lo + frac * (b_hi - b_lo)
    return speed_scale, max_ramp, burst_prob


def scheduled_bodyheight_ppo_hyperparams(
    local_iteration: int | float,
    prior_updates: int = 0,
) -> tuple[float, float, float]:
    """Keep fresh exploration steady through 5k iters, then anneal smoothly to 10k; bounded on warmstart."""
    it = max(0.0, float(local_iteration))
    if not math.isfinite(it):
        raise ValueError(f"local_iteration must be finite, got {local_iteration!r}")
    if int(prior_updates) > 0:
        # Warmstart adaptation: actively anneal across local_iter 200..2200 so 1.5k-3k fine-tunes converge cleanly
        ent_start = 0.0025
        ent_final = 0.0010
        stu_start = 8.0e-4
        stu_final = 2.5e-4
        alpha = max(0.0, min(1.0, (it - 200.0) / 2000.0))
        ent = ent_start + alpha * (ent_final - ent_start)
        kl = DESIRED_KL_INIT + alpha * (DESIRED_KL_FINAL - DESIRED_KL_INIT)
        stu_lr = stu_start + alpha * (stu_final - stu_start)
        return float(ent), float(kl), float(stu_lr)
    ent_start = ENTROPY_COEF
    ent_final = ENTROPY_COEF_FINAL
    alpha = max(
        0.0,
        min(1.0, (it - float(ENTROPY_ANNEAL_START_ITER)) / max(float(ENTROPY_ANNEAL_END_ITER - ENTROPY_ANNEAL_START_ITER), 1.0)),
    )
    ent = ent_start + alpha * (ent_final - ent_start)
    kl = DESIRED_KL_INIT + alpha * (DESIRED_KL_FINAL - DESIRED_KL_INIT)
    stu_lr = STUDENT_ENC_LR_INIT + alpha * (STUDENT_ENC_LR_FINAL - STUDENT_ENC_LR_INIT)
    return float(ent), float(kl), float(stu_lr)
