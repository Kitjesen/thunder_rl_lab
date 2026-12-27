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
VERSION = "0.1.22"
LOCOMOTION_TASK_ID = "Thunder-Locomotion-v0"
LEGACY_TASK_ID = "Thunder-Newpose-Newton3-v0"
EXPERIMENT_NAME = "thunder_locomotion"
TERRAIN_SCHEMA = "thunder_elbow_v0_1_0"
PHYSICS_SCHEMA = "newton_mjwarp_triangle_v1"

# PPO / MoE-CTS anti-divergence, annealing, symmetry lock & blind-student tactile reflex balance
ENTROPY_COEF = 0.005                  # Initial entropy coef for exploration on fresh runs
WARMSTART_ENTROPY_COEF_INIT = 0.0015  # v0.1.3: balanced warmstart entropy at unlocked LR with min_policy_std=0.10 floor
ENTROPY_COEF_FINAL = 0.0008           # v0.1.3: gentle late anneal keeping std naturally in [0.11, 0.15]
ENTROPY_ANNEAL_START_LOCAL_ITER = 200
ENTROPY_ANNEAL_END_LOCAL_ITER = 1800
ENTROPY_ANNEAL_FRESH_START_ITER = 5000
ENTROPY_ANNEAL_FRESH_END_ITER = 9000
DESIRED_KL_INIT = 0.01
WARMSTART_DESIRED_KL_INIT = 0.0075    # v0.1.18: restored exact v0.1.16 calm trust-region (0.0075 -> 0.006); MIN_LEARNING_RATE=2e-5 prevents s=1459 floor freeze
DESIRED_KL_FINAL = 0.006
STUDENT_ENC_LR_INIT = 1.0e-3
STUDENT_ENC_LR_FINAL = 3.0e-4
WARMSTART_STUDENT_ENC_LR_FINAL = 1.0e-4  # v0.1.7: restored proven v0.1.4 calm MoE encoder polish (1.6e-4 -> 1.0e-4; avoids v0.1.6 1.4e-4 divergence)
TEACHER_ENV_RATIO = 0.40              # v0.7.4: proven 40% full-radar L9 Teacher + 60% blind Student tactile ratio
MIRROR_LOSS_COEF = 8.0                # v0.7.10: restored exact v0.7.7 L2 mirror weight (v0.7.8/7.9 12.0+0.15 L1 drowned late-anneal PPO gradients)
MIRROR_LOSS_L1_SCALE = 0.07           # v0.1.10: restored v0.1.8 zero-shock L1 mirror weight (0.085 shocked warmstart iter-20 LR -> 1e-5!)
STUDENT_PPO_GRAD_COEF = 0.15          # v0.1.7: restored proven v0.1.4 MoE-safe PPO grad (v0.1.6 0.25 triggered iter-100 2.1x load_balance spike & LR collapse)
STUDENT_DISTILL_TEACHER_RATIO = 0.40  # v0.1.19: +33% L/R-paired 32/32 Teacher L9 rollout supervision (21% Teacher / 79% on-policy Student, zero reward change)
MIN_POLICY_STD = 0.115                # v0.1.8: raised from 0.10 to prevent m1501->m2000 front-calf floor lockup & L7/fast-entry stiffness
MIN_LEARNING_RATE = 2.0e-5            # v0.1.17: adaptive LR floor preventing late-run 1.0e-5 actor freeze & Student fstu slide (v0.1.16 s=1459->2000)
WARMSTART_MAX_LEARNING_RATE = 1.6e-4  # v0.7.4: gentle polish LR cap preserving v0.6.7 L7 8/8, L9 4/8 & 4/9-5/9 4-wheel rolling
WARMSTART_STAIR_HIGH_LEVEL_FRACTION = 0.50  # v0.5.6+: heavy L7-L9 stair stratification so blind Student masters L9 Step 1-2 belly clearance
WARMSTART_STAIR_HIGH_LEVEL_RANGE = (7, 9)

# Clean Stage-1 Sim2Real DR & hardware fidelity (no 40% permanent ice; physically climbable 40-deg slope traction)
TERRAIN_BASE_FRICTION = 0.01               # Static terrain floor mu so MJWarp wp.max(mu_robot, mu_terrain) == mu_robot
DEFAULT_ROBOT_FRICTION = 0.85              # Nominal dry concrete friction used in eval/play when material DR is off
FRICTION_RANGE = (0.35, 1.50)              # v0.5.8+: wet marble/epoxy down to 0.35 through dry concrete/rubber 1.50
CERAMIC_TILE_FRICTION_RANGE = (0.35, 0.70) # Unused in Stage-1 (low_prob=0.0); retained for helper compatibility
CERAMIC_TILE_FRICTION_PROB = 0.0           # Disabled in Stage-1 clean training
NORMAL_FLOOR_FRICTION_RANGE = (0.35, 1.50) # v0.5.8+: covers wet marble/epoxy (0.35) & mild wet ramps alongside dry concrete/rubber
UPHILL_SLOPE_LOW_FRICTION_RANGE = (1.00, 1.25)   # v0.6.0: slope floor >= 1.00*0.85 = 0.850 > tan(40 deg) = 0.839 under +-15% jitter
UPHILL_SLOPE_HIGH_FRICTION_RANGE = (1.00, 1.50)  # Full-grip 40-deg uphill/downhill ramp traction
SLOPE_BRIDGE_FRICTION_RANGE = (0.72, 1.40)       # v0.7.11: covers real dry concrete mu=0.85 on 28-30 deg banked bridge (0.72*0.85=0.612 > tan(30 deg)=0.577)
PER_SHAPE_FRICTION_JITTER_RANGE = (0.85, 1.15)  # v0.6.0: +-15% per-wheel traction asymmetry (partial puddles / oil patches)
BASE_MASS_ADD_RANGE_KG = (-3.0, 12.0)      # v0.6.0: heavier industrial payload tolerance (-3..+12 kg around 18.7 kg chassis)
OTHER_MASS_SCALE_RANGE = (0.90, 1.10)      # Link mass uncertainty
INERTIA_SCALE_RANGE = (0.85, 1.15)         # Diagonal inertia uncertainty affecting pitch/roll angular inertia
BODY_COM_X_RANGE_M = (-0.05, 0.05)         # Clean forward/aft CoM tolerance
BODY_COM_Y_RANGE_M = (-0.06, 0.06)         # v0.6.0: +-6 cm lateral payload imbalance tolerance
BODY_COM_Z_RANGE_M = (-0.03, 0.03)
LEG_STIFFNESS_SCALE_RANGE = (0.85, 1.15)   # Realistic Stage-1 leg Kp DR
LEG_DAMPING_SCALE_RANGE = (0.80, 1.20)     # Realistic Stage-1 leg Kd DR
WHEEL_DAMPING_SCALE_RANGE = (0.85, 1.15)   # Realistic Stage-1 wheel velocity-loop damping DR
MOTOR_STRENGTH_EFFORT_SCALE_RANGE = (0.85, 1.10)  # Models battery sag & motor thermal derating
LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S = 15.0   # Matches RoboStride RS04 MIT protocol velocity_max (15.0 rad/s)
WHEEL_NOMINAL_EFFORT_LIMIT_NM = 17.0       # RoboStride RS02 peak torque limit (Nm)
WHEEL_SATURATION_EFFORT_NM = 24.0          # RS02 linear DC-motor stall intercept (17 Nm peak, ~6.06 Nm @ 300 rpm)
WHEEL_NO_LOAD_VELOCITY_RAD_S = 42.0        # RS02 ~48V no-load speed (rad/s; protocol cap 44.0)
LEG_JOINT_FRICTION_RANGE_NM = (0.0, 1.5)   # RS04 planetary gearbox Coulomb dry friction (dof_frictionloss, Nm)
WHEEL_JOINT_FRICTION_RANGE_NM = (0.0, 0.30)  # RS02 planetary gearbox Coulomb dry friction (dof_frictionloss, Nm)
PUSH_VEL_RANGE_MPS = 0.5                   # Clean Stage-1 linear push recovery (+-0.5 m/s)
PUSH_ANG_RANGE_RAD_S = 0.6                 # Clean Stage-1 angular impulse recovery (+-0.6 rad/s)
ACTION_DELAY_MAX_STEPS = 2                 # 0..40 ms motor CAN TX / execution latency @ 50 Hz
OBS_DELAY_MAX_STEPS = 1                    # 0..20 ms proprioception / IMU feedback delay @ 50 Hz
IMU_TILT_BIAS_RAD = 0.04                   # Per-episode +-2.3 deg IMU mounting bias on projected_gravity_b
SOLVER_NJMAX = 512                         # Headroom for multi-link sharp-stair Newton contacts (was 300)

# Aggressive braking / reversal / fast-launch / lateral-whip command sampling (v0.6.0: enabled!)
ENABLE_AGGRESSIVE_BURSTS = True            # v0.6.0: active high-speed zero-pause reversal, E-stop, lateral-flip & S-turn yaw-whip drills
AGGRESSIVE_BURST_PROB = 0.22               # Balanced 22% non-stair burst share (strong agility without starving steady cruise)
AGGRESSIVE_BURST_MIN_S = 1.2               # Fast hold window (s) so policy experiences frequent transient jerks
AGGRESSIVE_BURST_MAX_S = 2.5
AGGRESSIVE_BURST_MIN_SPEED_ITER = 2500.0   # Active immediately on mature warmstarts (prior_updates >= 2500)
PURE_YAW_SPIN_PROB = 0.06                  # Stationary yaw-spin share (|wz| in [0.6, 1.5] rad/s)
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
FRESH_LIN_VEL_Z_END_IT = 1000              # Non-climbing vertical bounce suppression anneals -2.0 -> -0.8 over 0..1000 iters
FRESH_LIN_VEL_Z_FINAL_WEIGHT = -0.8        # Permanent vertical heave damping floor on non-climbing terrains (flat/turns/downstairs/crossfall)

# Braking, anti-flip & downhill anti-collapse stability rewards (v0.0.3 / v0.4.3 wheel slip)
BRAKING_PITCH_ROLL_RATE_L2_WEIGHT = -0.15  # Suppresses sudden pitch-down/rearing angular velocity spikes on hard stops
WHEEL_SLIP_L2_WEIGHT = -0.08               # Grounded wheel longitudinal rim spin vs hub speed penalty beyond deadband
WHEEL_SLIP_DEADBAND_MPS = 0.25             # Allows modest wheel spin during rapid acceleration without fighting traction
WHEEL_SLIP_LAT_DEADBAND_MPS = 0.15         # Retained constant (disabled via lat_scale=0.0 so 4-wheel grounded spot-turns aren't penalized)
WHEEL_SLIP_LAT_SCALE = 0.0                 # Disabled in v0.4.4 so 4-wheel grounded S-turns & spot-turns roll freely
WHEEL_SLIP_MAX_PENALTY = 16.0              # Caps slip cost on violent impacts so critic stays well-conditioned
WHEEL_ACTION_RATE_L2_WEIGHT = -0.005       # Smooths wheel velocity command reversals during hard braking
KNEE_COLLAPSE_MIN_CALF_RAD = 1.45          # Front-leg downhill/braking knee floor (all-elbow POSE FR:+1.76 -> 1.45 rad)
KNEE_COLLAPSE_MAX_FLEX_RAD = 0.31          # Relative knee collapse margin from all-elbow POSE (FR:+1.76/FL:-1.76/RR:-4.44/RL:+4.44)
KNEE_COLLAPSE_EXT_SIGNS = (1.0, -1.0, 1.0, -1.0)  # All-elbow (>>) dh/dq_calf > 0 extension signs for [FR, FL, RR, RL]
KNEE_COLLAPSE_GUARD_L2_WEIGHT = -15.0      # Steep unilateral wall beyond 0.31 rad flexion on flat/slopes/crossfall (leaves stairs/boxes free)
THUNDER_WHEEL_RADIUS_M = 0.10              # Thunder V5 rubber wheel radius (m) from thunder_v5.urdf
WHEEL_RADIUS_MARGIN_COMPENSATION_M = 0.01  # Offsets Newton 0.01 m shape margin so R_eff == 0.100 m (1:1 speed vs real/MuJoCo)
URDF_WHEEL_AXIS_SIGNS = (1.0, -1.0, 1.0, -1.0)  # FR(+Y), FL(-Y), RR(+Y), RL(-Y) -> forward +X spin signs

# Initial curriculum & 49.15 kg Thunder V5 contact/torque scaling (v0.5.0: v0.2.5 posture/gait + v0.4.2 anti-cheat + Sim2Real DR)
MAX_INIT_TERRAIN_LEVEL = 5    # Span L0-L5 (5-15 cm) alongside L6-L9 warmstart stratification so converged stairs stay sharp
CONTACT_FORCE_THRESHOLD_N = 1000.0  # ~2.07x static weight (482 N): clears L7/L9 p99.5 (828-889 N), guards >100 kgf/wheel impacts
UNDESIRED_CONTACT_THRESHOLD_N = 28.0  # v0.5.8: sweeps residual 2.9% 22 cm downstairs calf graze cleanly to 0%
UNDESIRED_CONTACT_FORCE_SCALE_N = 200.0
UNDESIRED_CONTACT_MAX_FORCE_PENALTY = 3.0
UNDESIRED_CONTACT_MAX_TOTAL = 10.0
UNDESIRED_CONTACT_SMOOTH_THRESHOLD_N = 20.0
UNDESIRED_CONTACT_SMOOTH_SCALE = 1.0
UNDESIRED_CONTACT_WEIGHT = -1.0
UNDESIRED_CONTACT_FINAL_WEIGHT = -2.0
UNDESIRED_CONTACT_FINAL_UPDATE = 5000
FRESH_JOINT_TORQUES_L2_WEIGHT = -3.0e-5  # v0.6.2: thigh+calf everywhere + balanced standing/smooth hip relief without weakening lateral/yaw reflexes
FRESH_SMOOTH_HIP_TORQUE_SCALE = 2.0      # v0.1.13: lowered 6.0->2.0 so high-speed flat cruise no longer rewards hip splay for torque relief (standing stays 16.0!)
FRESH_STAND_HIP_TORQUE_SCALE = 16.0      # v0.1.5: -4.8e-4 on smooth standing hips (curbs 9.3 Nm rear-hip thermal drift at unlocked LR)
FRESH_LEG_TORQUE_EXCESS_WEIGHT = -1.5    # v0.6.3: soft quadratic wall above 102 Nm (frees +10-12 kg heavy 22 cm climbs, keeps exact -6.0 wall @ 120 Nm!)
FRESH_LEG_TORQUE_EXCESS_THRESHOLD_NM = 102.0
FRESH_LEG_TORQUE_EXCESS_SCALE_NM = 9.0
FRESH_LEG_TORQUE_EXCESS_MAX_PENALTY = 8.0
FRESH_WHEEL_TORQUES_L2_WEIGHT = -2.5e-4  # v0.5.8+: uphill thrust sweet spot (0 speed drop on 28-40 deg ramps)
FRESH_WHEEL_OPPOSING_BRAKE_SCALE = 8.0   # -2.0e-3 quadratic opposing-brake guard on level/uphill straight cruise
FRESH_WHEEL_OPPOSING_BRAKE_POWER_SCALE = 140.0  # v0.1.5: -0.035/W linear negative/fighting mechanical power guard (sweeps 4.8-7.6 W flat wheel fight to 0 W)
FRESH_WHEEL_OPPOSING_BRAKE_MAX_W = 80.0  # Bounded cap on opposing/fighting wattage
FRESH_WHEEL_STAND_TORQUE_SCALE = 15.0    # v0.6.0: -3.75e-3 level standing wheel tug-of-war guard (slopes exempt for hill-hold)
FRESH_JOINT_POWER_WEIGHT = -1.8e-4       # v0.5.7+: leg |tau*qd| cost (cuts 22cm stair peak recoil)
FRESH_WHEEL_POWER_WEIGHT = -3.0e-4       # v0.5.8+: prevents steep-ramp wheel torque starvation
FRESH_TOTAL_POWER_CAP_WEIGHT = -1.20     # v0.5.7+: 3x firmer quadratic cap on BMS power spikes above cap_w (cuts 1136W calf slams)
FRESH_TOTAL_POWER_CAP_W = 450.0          # Clears steady flat/downstairs/paver draw (0..320 W), catches impulsive slam spikes
FRESH_TOTAL_POWER_CAP_CLIMB_W = 620.0    # v0.1.6: 620 W climb headroom across ALL L0-L9 stairs_up & uphill slopes (fixes 14.1% >450W L9 power throttle & NearTop timeouts!)
FRESH_TOTAL_POWER_CAP_CLIMB_MAX_LEVEL = 9
FRESH_TOTAL_POWER_SCALE_W = 200.0
FRESH_TOTAL_POWER_MAX_PENALTY = 4.0
FRESH_ANG_VEL_XY_L2_WEIGHT = -0.28       # v0.5.7+: calmer roll/pitch rate damping (cuts 20-24 deg/s stair & paver jitter)

# All-terrain hip anti-splay (v0.2.5 zero-twist lock), deadbanded tilt guard, and intended-heading tracking (v0.4.2 anti-U-turn)
FRESH_HIP_POS_PENALTY_WEIGHT = -0.15     # v0.2.5 balanced anti-splay (4x = -0.60/rad straight, 1x turning/lateral)
FRESH_HIP_TUCK_TARGET_RAD = 0.08         # Retained for offline helper/test compatibility
FRESH_HIP_STRAIGHT_SCALE = 4.0           # 4x straight hip centering
FRESH_HIP_LATERAL_STD = 0.22             # v0.5.5+: unlocks smooth hip swing on low-speed vy>=0.2/wz>=0.3 while holding 100% straight lock
FRESH_HIP_L2_SCALE = 0.0
FRESH_HIP_SMOOTH_DEADBAND_RAD = 0.045    # v0.1.10+: +-2.58 deg smooth/standing compliance deadband; moving flat straight tightens below
FRESH_HIP_FLAT_MOVE_DEADBAND_RAD = 0.010 # v0.1.12+: tight +-0.57 deg hip deadband strictly on steady moving flat (|vx|>=0.25)
FRESH_HIP_FLAT_MOVE_SCALE = 2.5          # v0.1.12+: 2.5x (-7.5) L2 hip centering strictly on steady moving flat
FRESH_HIP_FLAT_MOVE_L1_SCALE = 2.0       # v0.1.13+: 2.0x (-1.20/rad) L1 hip centering strictly on steady moving flat (zero splay 0.5-1.7 deg!)
FRESH_HIP_OUTWARD_START_INWARD_RAD = 0.0 # v0.1.14: restored exact v0.1.12 0.0 rad outward wall start (preserves full blind stair hip mobility!)
FRESH_HIP_OUTWARD_L1_SCALE = 2.5         # v0.5.4: firmer L1 outward slope past vertical 0.0 rad (keeps stair front hips near 0 deg)
FRESH_HIP_OUTWARD_L2_SCALE = 20.0        # v0.5.4: 2.5x stiffer quadratic wall past vertical 0.0 rad (caps stair flare <= +2..4 deg)
FRESH_HIP_OVER_INWARD_RAD = 0.175        # 10.0 deg inward cap (clears 6.9 deg standing pose, blocks 22 deg downstairs pinch)
FRESH_HIP_OVER_INWARD_L2_SCALE = 17.0    # v0.7.10: sweet spot eliminating v0.7.9 m2000 0.9%/1.7% >20 deg blips while keeping C3 +12kg & 6/9 0% nw
FRESH_HIP_WALL_LATERAL_FLOOR = 0.05      # v0.7.0: freer lateral/yaw hip swing (unlocks brisk flat & on-stair vy/wz; straight hip lock unchanged)
FRESH_HIP_SPLAY_L2_WEIGHT = -3.0         # v0.1.10: restored v0.1.8 zero-shock straight hip centering (-3.0 straight, relaxes via lateral_scale=0.06 on omni)
FRESH_HIP_LATERAL_L2_SCALE = 0.06        # v0.6.0: unlocks responsive lateral stair ascent & brisk narrow-landing 90-deg turns
FRESH_HIP_SYM_L2_SCALE = 1.0             # v0.1.14: restored exact v0.1.12 straight-motion L/R hip centering (preserves blind L7-L9 climbing!)
FRESH_HIP_VEL_L2_WEIGHT = -0.015         # Straight-motion hip damping on stairs/slopes without stiffening balance recovery
FRESH_HIP_VEL_LATERAL_SCALE = 0.15
FRESH_STRAIGHT_VY_L2_WEIGHT = -0.30      # Gentle sideways sway damping during straight climbing (0 on turns/strafe)
FRESH_EXCESS_TILT_WEIGHT = -10.0         # v0.2.5 quadratic guard beyond 42 deg pitch-up, 26 deg pitch-down (5x), or roll deadband
FRESH_MAX_PITCH_DEG = 42.0               # Clears 40-deg ramps & parallel L9 stairs straight-on
FRESH_MAX_PITCH_DOWN_DEG = 26.0          # Curbs L9 downstairs pitch peaks while keeping 40-deg downhill ramps composed
FRESH_PITCH_DOWN_SCALE = 5.0             # 5.0x (-50.0) on nose-down pitch > 26 deg so L9 stairs_down stays level and cushioned
FRESH_CLIMB_MAX_PITCH_DOWN_DEG = 1.0     # v0.5.7: blocks +3.8 deg nose-dip on pyramid_stairs_inv Step 1-2 (raises L9 chin +4.5 cm -> 8/8!)
FRESH_CLIMB_PITCH_DOWN_SCALE = 8.0       # v0.5.7: crisp nose-up poise when climbing stairs (nose-up -42 deg stays 100% free)
# v0.1.22: surgical Step-0-only anti-bow & anti-rear-stilt couple (active strictly over x in [0.70, 1.09] m before belly
# reaches Step 0: rear_belly=[-0.50, +0.12] flat & front=[+0.20, +0.52] sees >=8 cm step -> exact 0 on flat pit & Step 1-2!).
FRESH_CLIMB_ENTRY_PITCH_RATIO = 0.52     # Proportional Step-0 nose-up floor: 0.52*atan2(dh, 0.655) -> 8.0d (18cm), 9.7d (22cm), cap 10.0d (25cm)
FRESH_CLIMB_ENTRY_MAX_TARGET_DEG = 10.0  # Caps Step-0 min nose-up floor at -10.0 deg (replaces -1.5 deg flat bow with proud nose-up)
FRESH_CLIMB_ENTRY_PITCH_SCALE = 8.0      # Quadratic pull (-80/rad^2 under -10 excess_tilt_l2; -2.5/step at -1.5d on 22cm, 0 at <= -9.7d)
FRESH_CLIMB_ENTRY_PITCH_L1_SCALE = 0.60  # Linear pull (-6.0/rad) for crisp gradient across 3-9 deg flat-bow deficits
FRESH_CLIMB_ENTRY_MAX_COST = 0.40        # Bounded raw cost (max -4.0/step weighted strictly in the 40 cm Step-0 entry window)
FRESH_CLIMB_ENTRY_MIN_STEP_M = 0.08      # Activates strictly on >=8 cm stair risers in front contact box (exact 0 on flat/pit/landing)
FRESH_CLIMB_ENTRY_MIN_CMD_VX = 0.10      # Forward climb only (0 on reverse stair climbing & standing hill-hold)
FRESH_CLIMB_ENTRY_WHEELBASE_M = 0.655    # Exact thunder_v5 front-to-rear thigh pivot spacing (+0.327 to -0.328 m)
FRESH_CLIMB_ENTRY_REAR_X = (-0.50, 0.12)   # Flat rear+belly box (rays -0.5..+0.1): turns OFF at x>=1.10 m before belly crosses Step 0!
FRESH_CLIMB_ENTRY_FRONT_X = (0.20, 0.52)   # Front contact box (rays +0.2..+0.5): turns ON at x>=0.70 m right on tire contact (0.483 m)!
FRESH_CLIMB_ENTRY_Y = (-0.30, 0.30)      # Exact L/R symmetric footprint width
FRESH_STAIR_ENTRY_REAR_STILT_WEIGHT = -80.0  # Decisive Step-0-only rear-stilt curb (-1.34/step at +7.5 cm, exact 0 on flat pit & Step 1-2!)
FRESH_STAIR_ENTRY_MAX_REAR_HIP_H_M = 0.520   # +2.0 cm compliance above 0.500 m standing rear-thigh height (stops +7..+11 cm stilt-butt)
FRESH_STAIR_ENTRY_REAR_STILT_L1_SCALE = 0.25 # Crisp linear restoring slope above +2.0 cm deadband
FRESH_STAIR_ENTRY_REAR_STILT_MAX_PENALTY = 0.045  # Bounded raw cost (max -3.6/step weighted strictly in Step-0 window)
FRESH_MAX_ROLL_DEG = 1.5                 # v0.5.7+: gimbal-calm 1.5 deg roll deadband on straight walking/stairs/crossfall
FRESH_MANEUVER_MAX_ROLL_DEG = 5.0        # v0.7.0: natural 5.0 deg roll clearance during active lateral/yaw trotting (||(vy,wz)|| >= 0.15)
FRESH_ASYMMETRIC_MAX_ROLL_DEG = 14.0     # v0.1.9: 14.0 deg roll clearance strictly on asymmetric ramp_stair_split (unlocks B2/B3 18cm ramp+stair compliance)
FRESH_ROLL_TILT_SCALE = 4.5              # v0.5.7+: firmer quadratic roll poise across all 9 terrains
FRESH_LEVEL_PITCH_DEG = 2.5              # v0.5.6: razor-level +-2.5 deg horizontal pitch poise on macro-level terrains (flat/bumps/pavers/gutter/crossfall)
FRESH_LEVEL_PITCH_SCALE = 2.0            # 2.0x pitch stiffness on macro-level terrains while keeping stairs/slopes free in [-42, +26] deg
FRESH_FLAT_PITCH_DEG = 0.5               # v0.1.14: razor-flat +-0.5 deg steady-cruise pitch poise STRICTLY on pure flat (transient-bypassed, 0% stair interference!)
FRESH_FLAT_PITCH_SCALE = 4.0             # v0.1.12+: 4.0x (-40/rad^2) quadratic steady flat pitch stiffness
FRESH_FLAT_PITCH_L1_SCALE = 2.5          # v0.1.13+: linear -25/rad steady flat pitch pull (proven +-0.2 deg flat cruise across 0.0-2.5 m/s!)
FRESH_FLAT_PITCH_MAX_COST = 0.38         # v0.1.13+: caps raw steady flat pitch cost at 0.38 (-3.8/step) so rare gusts never spike critic/KL
FRESH_FLAT_ORIENTATION_L2_WEIGHT = -5.0  # Retained constant (unused in v0.5.0 FreshRewardsCfg)
FRESH_TRACK_LIN_VEL_XY_WEIGHT = 3.5      # v0.7.12: +17% tracking dominance matching v0.7.1 fluidity (stalled net reward remains strictly < 0!)
FRESH_TRACK_LIN_VEL_XY_STD = 0.50        # v0.1.8: restored v0.1.4 calm L7-L9 Gaussian (preserves 32/32 Teacher & 18/22cm fast entry; 620W alone cures timeouts!)
FRESH_TRACK_LIN_VEL_XY_SMOOTH_STD = 0.30 # v0.7.11+: razor-sharp flat-only Gaussian (pulls +0.4/+1.5/-1.0/vy tight onto target <=4.5%)
FRESH_TRACK_LIN_VEL_XY_MEDIUM_STD = 0.38 # v0.7.12: 1.73x sharper tracking on slopes, crossfall, curbs, downstairs & L0-L6 (12-22 cm) upstairs
FRESH_TRACK_LIN_VEL_XY_MEDIUM_TERRAINS = (
    "hf_pyramid_slope",
    "hf_pyramid_slope_inv",
    "slope_bridge",
    "crossfall",
    "single_curb_step",
    "pyramid_stairs",
    "wide_stairs_down",
    "ramp_stair_split_down",
)
FRESH_TRACK_LIN_VEL_XY_MEDIUM_LEVEL_GATED_TERRAINS = (
    "pyramid_stairs_inv",
    "wide_stairs_up",
    "irregular_stairs",
    "ramp_stair_split_up",
)
FRESH_TRACK_LIN_VEL_XY_MEDIUM_MAX_LEVEL = 6
FRESH_TRACK_ANG_VEL_Z_WEIGHT = 1.5       # Preserves strictly-negative stall payoff (1.5 < |velocity_stall|=2.0)
FRESH_TRACK_YAW_STD = 0.35               # 2x sharper restoring gradient vs slow yaw drift on L9 stairs/slopes
FRESH_ANG_VEL_Z_ERR_L2_WEIGHT = -0.5     # v0.7.3+: restored v0.6.7 global yaw-rate guard (prevents 2/9 stair & B7/G4 trench hip stiffening)
FRESH_ANG_VEL_Z_ERR_L2_MAX = 9.0         # Cap at (3 rad/s)^2 so falls never cause value spikes
FRESH_HEADING_STRAIGHT_WZ_THRESHOLD = 0.05  # Hard-lock target heading when |wz_cmd| < 0.05 (zero slip on straight/lateral)
FRESH_HEADING_TURN_LEAK_RATE = 0.25      # Gentle heading leak proportional to |wz_cmd| during active turns (tau ~ 5 s @ wz=0.8)
FRESH_VELOCITY_STALL_WEIGHT = -2.0       # Intended-heading anti-stall: 0.0 when v_proj >= target_ratio*cmd, -2.0..-3.0 when stalling or U-turning
FRESH_VELOCITY_STALL_MIN_CMD = 0.20      # Inactive when standing or spot-turning (||cmd_xy|| <= 0.20 m/s)
FRESH_VELOCITY_STALL_TARGET_RATIO = 0.50 # v0.7.7+: exact v0.6.7 50% rough/paver & L7-L9 extreme blind-stair floor (protects L9 & E4/E13)
FRESH_VELOCITY_STALL_SMOOTH_TARGET_RATIO = 0.75  # v0.7.12: firm 75% slope/bridge floor (0 during 0.95 ramp roll, kills 0.45-0.70 4/9 crest slip!)
FRESH_VELOCITY_STALL_FLAT_TARGET_RATIO = 0.92    # v0.7.11+: tight 92% flat-only floor (pushes vy +-0.5 -> +-0.46..0.49 & -1.0 -> -0.95..-0.98!)
FRESH_VELOCITY_STALL_STAIRS_DOWN_TARGET_RATIO = 0.62  # v0.7.4: eliminates downstairs lip entry hesitation
FRESH_VELOCITY_STALL_STAIRS_UP_LOW_TARGET_RATIO = 0.54  # v0.1.8: L0-L6 (5-22 cm) upstairs floor; L7-L9 stay calm 0.50 so S1-2 corner is never rushed
FRESH_VELOCITY_STALL_STAIRS_UP_LOW_MAX_LEVEL = 6
FRESH_VELOCITY_STALL_DEEP_RATIO = 0.30   # v0.7.12: convex deep-stall kicker strictly on downstairs/slope_bridge/crossfall/curb (NEVER upstairs!)
FRESH_VELOCITY_STALL_DEEP_SCALE = 0.70   # v0.7.12: snaps out of downstairs-lip & 4/9 crest stall (upstairs exempt to prevent surge-brake stutter)
FRESH_VELOCITY_STALL_DEEP_MAX_LEVEL = None  # v0.7.12: disabled on upstairs (v0.7.4 & v0.7.11 proved upstairs deep_stall causes 8x step stutter!)
FRESH_VELOCITY_STALL_MAX_DEFICIT = 1.5   # Bounded penalty even under backward pushback
FRESH_VELOCITY_STALL_GRACE_STEPS = 20    # 0.40 s post-reset settle grace @ 50 Hz
FRESH_HILL_HOLD_DRIFT_SCALE = 2.0        # v0.5.8+: active wheel-lock hill-hold quadratic term on stairs & slopes when commanded [0,0,0]
FRESH_HILL_HOLD_L1_SCALE = 3.5           # v0.1.5: firmer linear anti-creep gradient on stairs/slopes at 0.015-0.12 m/s (locks H1/A1/A2/A5 <= 0.05 m)
FRESH_HILL_HOLD_CMD_MAX = 0.05           # Command speed threshold defining an E-stop / stationary hill-hold
FRESH_HILL_HOLD_DEADBAND_MPS = 0.015     # Tight 1.5 cm/s deadband before hill-hold drift penalty activates
FRESH_BASE_CONTACT_TERM_THRESHOLD_N = 150.0  # Terminate real belly slams (~31% of 482 N weight), not 1 N exploratory stair grazes
FRESH_BASE_BELLY_CONTACT_WEIGHT = -3.5       # v0.1.18: restored exact v0.1.16 soft belly guard (0 when <5N; preserves 15/32 blind L9 climbing)
FRESH_BASE_BELLY_CONTACT_THRESHOLD_N = 5.0   # Catches light Step-1/Step-2 belly grazes well before fatal 150 N stair_base_contact slam
FRESH_BASE_BELLY_CONTACT_FORCE_SCALE_N = 60.0
FRESH_BASE_BELLY_CONTACT_MAX_PENALTY = 4.0

# v0.5.0 rolling suspension discipline (v0.2.5 proven architecture: straight flat/landings/40-deg slopes 4-wheel locked; flat turns/strafe zero-twist diagonal stepping)
FRESH_JOINT_POS_PENALTY_WEIGHT = -0.016      # Balanced non-flat baseline (keeps stair climb net reward strongly positive)
FRESH_FLAT_POSTURE_SCALE = 5.0               # Keeps flat / local-flat moving effective weight at -0.08 (= -0.016 * 5.0)
FRESH_STAND_STILL_POSTURE_SCALE = 6.25       # Keeps flat / local-flat standing effective weight at -0.10 (= -0.016 * 6.25)
FRESH_SLOPE_POSTURE_SCALE = 1.0              # Retained for helper/test compatibility
FRESH_STAIRS_DOWN_POSTURE_SCALE = 1.0        # Retained for helper/test compatibility
FRESH_POSTURE_L2_SCALE = 0.0                 # Pure L1 matching v0.2.5
FRESH_LOCAL_FLAT_MAX_PTP_M = 0.03            # Height-scanner footprint ptp < 3 cm activates flat lock (covers stair/slope pit floors)
FRESH_LOCAL_FLAT_X = (-0.5, 0.55)            # Frontmost 0.1m ray (+0.50m) releases Step-1 lock early enough for blind touch-and-lift
FRESH_LOCAL_FLAT_LEG_LOCK_L2_WEIGHT = -1.5   # v0.1.14: proven v0.1.8/v0.1.12 -1.5 on stair/slope pit floors; pure-flat steady straight gets 2.5x + L1=0.55
FRESH_LOCAL_FLAT_LEG_LOCK_FLAT_SCALE = 2.5   # v0.1.14: 2.5x (-3.75) STRICTLY on steady pure-flat straight cruise (zero stair approach stiffening!)
FRESH_LOCAL_FLAT_LEG_LOCK_FLAT_L1_SCALE = 0.55  # v0.1.13+: linear -0.825/rad leg centering strictly on steady pure-flat straight (proven <5 deg rear-calf!)
FRESH_LOCAL_FLAT_SYM_SCALE = 0.5             # Extra L/R mirror-symmetry weight on local flat when driving straight/standing
FRESH_LOCAL_FLAT_TURN_SCALE = 0.0            # Fully releases flat thigh/calf POSE lock during active turning/sidestepping for crisp diagonal stepping
FRESH_SMOOTH_SYMMETRY_WEIGHT = -0.80         # Retained constant (mirror_loss_coef=4.0 + local_flat_leg_lock_l2 enforce L/R symmetry)
FRESH_SMOOTH_SYMMETRY_LAT_STD = 0.35
FRESH_FLAT_MANEUVER_LAT_STD = 0.25           # Retained for helper/test compatibility
FRESH_FLAT_MANEUVER_YAW_WEIGHT = 0.0         # Retained for helper/test compatibility
FRESH_FLAT_WHEEL_AIRBORNE_WEIGHT = -1.50     # Retained for helper/test compatibility
FRESH_FLAT_LOCAL_Z_SPAN_M = 0.04             # Retained for helper/test compatibility
FRESH_LEG_JOINT_VEL_L2_WEIGHT = -1.0e-3      # 1x light global damping on stairs/boxes/rough/wave
FRESH_SMOOTH_LEG_VEL_SCALE = 20.0            # -0.02 on flat straight, local-flat pit floors & smooth slopes (kills startup kick & pumping)
FRESH_FLAT_TURN_LEG_VEL_SCALE = 2.0          # -0.002 strictly on non-slope flat active turns/strafe (allows brisk diagonal stepping)
FRESH_HILL_HOLD_LEG_VEL_SCALE = 0.0          # v0.1.19: disabled on stairs (v0.1.18 10x stair hill-hold poisoned L9 Student 15->10/32 & A2 restart; slopes already have 20x!)

# v0.1.18: restored exact v0.1.16 upstairs/slope calf guards (0% blind L7-L9 interference!) + proven downhill soft rear-knee <= 48d
FRESH_CALF_SPLAY_WEIGHT = -3.0               # Exact v0.1.8/v0.1.16 base weight (0% upstairs interference!)
FRESH_CALF_SPLAY_L1_SCALE = 0.0              # Base L1 stays 0.0 so blind climbing stays untouched
FRESH_CALF_SPLAY_MAX_PENALTY = None          # Exact v0.1.16 unbounded outside downstairs (no mid-climb cap distortion)
FRESH_MIN_CALF_FWD_DEG = 8.0                 # Blocks backward calf-jam rebound on stair risers while clearing normal rear pushoff
FRESH_REVERSE_MIN_CALF_FWD_DEG = -20.0       # v0.6.0: relaxes rear-calf swing clearance during reverse stair climbing (cmd_vx < -0.10)
FRESH_MAX_CALF_FWD_DEG = 52.0                # Clears POSE +44.6 deg, 40-deg ramps, and normal upstairs rear push-off
FRESH_CALF_OVEREXT_SCALE = 2.5               # Exact v0.1.8/v0.1.16 2.5x (-7.5) outside downstairs
FRESH_CALF_CLIMB_MIN_PITCH_UP_DEG = 10.0     # Retained helper constant
FRESH_CALF_CLIMB_LOWER_SCALE = 1.0           # Exact v0.1.16 1.0x (0% upstairs shock)
FRESH_CALF_CLIMB_LOWER_L1_SCALE = 0.0        # Disabled
FRESH_CALF_CLIMB_INV_DEG = 0.0               # Retained helper constant (disabled via 0.0 scales in v0.1.18 after v0.1.17 fstu 4.47->2.82 regression)
FRESH_CALF_CLIMB_INV_L2_SCALE = 0.0
FRESH_CALF_CLIMB_INV_L1_SCALE = 0.0
FRESH_CALF_CLIMB_INV_MAX_PENALTY = 4.0
FRESH_CALF_DOWN_MAX_FWD_DEG = 48.0           # v0.1.15+: downhill-only rear-calf bend target (proven 18/22cm Dn calf scrapes 4f/11f -> 2f/3f!)
FRESH_CALF_DOWN_UPPER_SCALE = 5.5            # v0.1.15+: 5.5x downhill-only upper quadratic wall (cures calf scrapes & frees cushion stroke)
FRESH_CALF_DOWN_UPPER_L1_SCALE = 0.45        # v0.1.15+: linear downhill-only rear-crutch pull (counteracts sin(theta) flattening near 70 deg)
FRESH_WHEEL_RETREAT_WEIGHT = -4.0            # Exact v0.1.8/v0.1.12 wheel retreat guard > 16 cm behind hip
FRESH_WHEEL_RETREAT_L1_SCALE = 0.0           # v0.1.14: disabled L1 (preserves blind Step-1 tactile compression)
FRESH_WHEEL_RETREAT_MAX_PENALTY = None
FRESH_MAX_WHEEL_BEHIND_HIP_M = 0.16          # Clears flat (+0.056 m), 4-wheel-planted 40-deg slopes, and clean L7/L9 stairs
FRESH_REVERSE_MAX_WHEEL_BEHIND_HIP_M = 0.28  # v0.6.0: unlocks rear-wheel backward reach over 18-22 cm risers during reverse climb (cmd_vx < -0.10)
FRESH_SAME_SIDE_WHEEL_CLEARANCE_WEIGHT = 0.0 # v0.1.14: disabled in FreshRewardsCfg (v0.1.13 -15/36cm choked blind Student L9 climbing!)
FRESH_SAME_SIDE_WHEEL_MIN_DX_M = 0.36        # Retained constant for offline helper/test compatibility
FRESH_SAME_SIDE_WHEEL_L1_SCALE = 0.25
FRESH_SAME_SIDE_WHEEL_MAX_PENALTY = 1.5
FRESH_KNEE_ABOVE_CHASSIS_WEIGHT = -30.0      # Balanced knee roof guard without forcing front hips to splay 23 deg outward
FRESH_MAX_KNEE_ABOVE_HIP_M = 0.04            # Exact v0.1.16 knee ceiling (+4 cm everywhere)
FRESH_CLIMB_MAX_KNEE_ABOVE_HIP_M = 0.04      # v0.1.18: restored exact v0.1.16 +4 cm uniform ceiling (helper stays available)

# v0.2.5 proven smooth-terrain 4-wheel contact + unified diagonal trot rhythm & 2.5 cm exact stair clearance
FRESH_SMOOTH_WHEEL_AIRBORNE_WEIGHT = -0.80   # Keeps 4 wheels planted on straight flat/landings & 40-deg slopes (2.5x=-2.00)
FRESH_HILL_HOLD_AIRBORNE_SCALE = 0.0         # v0.1.19: disabled on stairs (v0.1.18 2.5x stair airborne lock conflicted with L9 swing clearance & A2 restart; slopes already have 2.5x!)
FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_SCALE = 0.0         # Release flat active turns (||(vy,wz)||>=0.25) to clean rhythmic diagonal stepping
FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_MULTI_SCALE = 0.0   # Unified with flat_turn_scale (double-flight + trot rhythm enforce clean 1-2 stepping)
FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_LATERAL_SCALE = 0.0      # On flat deliberate lateral strafing (|vy|>=0.25), allow clean diagonal stepping
FRESH_SMOOTH_WHEEL_AIRBORNE_SLOPE_SCALE = 2.5             # 2.5x (-2.00/wheel) on slopes (any cmd) to keep 40-deg ramps 4-wheel planted
FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD = 0.15  # v0.5.5: ||(vy, wz)|| >= 0.15 switches flat ground to crisp diagonal stepping (no 0.2-0.3 drag/stall)
FRESH_ROUGH_DOUBLE_FLIGHT_WEIGHT = -1.2      # Suppresses simultaneous front-pair/rear-pair leaping (kills 15% L9 front hops)
FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_PITCH_DEG = 8.0   # Nose-down pitch threshold amplifying downstairs double-flight (also active across pyramid_stairs)
FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_SCALE = 2.0   # 2.0x (-2.4/s) on downstairs pair-drops (kills ledge free-fall off stair steps)
FRESH_ROUGH_DOUBLE_FLIGHT_MULTI_AIR_SCALE = 3.0  # Extra penalty when >=3 wheels lose contact simultaneously
FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_PITCH_DEG = None   # Natural adaptive diagonal stepping instead of forced dual-front Step-1 lift
FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_FRONT_SCALE = 1.0
FRESH_ROUGH_TROT_GAIT_WEIGHT = 0.90          # Pure 2-wheel diagonal trot reward (FR+RL <-> FL+RR) capped at max_air_s (no mid-air reward farming)
FRESH_ROUGH_SWING_CLEARANCE_WEIGHT = 3.5     # Terrain-relative 2.5 cm exact stair swing clearance above approaching riser (0 on stairs_down & >max_air_s)
FRESH_ROUGH_SWING_CLEARANCE_TARGET_M = 0.12  # Floor target swing clearance (12 cm on L0-L1/boxes/rough/wave; rises to 23-27 cm on L7/L9 risers)
FRESH_ROUGH_SWING_CLEARANCE_AHEAD_M = 0.18   # Forward lookahead from wheel center (8 cm ahead of R=0.10m tire face)
FRESH_ROUGH_SWING_CLEARANCE_OVER_TREAD_M = 0.05  # v0.1.6: restored exact 5 cm over-tread target (v0.1.5 6 cm hurt L9 & 22 cm fast)
FRESH_ROUGH_SWING_CLEARANCE_ALLOW_SINGLE = True  # Rewards adaptive single-leg Step-1 lift as well as clean diagonal trot (still bans hops/pace)
FRESH_ROUGH_SWING_CLEARANCE_SINGLE_SCALE = 1.0   # v0.7.5: restored full single-leg bonus (v0.7.4 0.5 starved rear-leg single lifts -> RL stuck on Step 1, belly on nose)
FRESH_ROUGH_SWING_CLEARANCE_MAX_DOWN_PITCH_DEG = 5.0  # Disables swing-lift bonus whenever descending (pitch > +5 deg) or on pyramid_stairs
FRESH_ROUGH_SWING_CLEARANCE_ENTRY_SCALE = 0.0
FRESH_FLAT_TURN_SWING_CLEARANCE_TARGET_M = 0.075  # v0.5.5: crisp 7.5 cm wheel lift during flat spot-yaw & lateral strafe (eliminates floor scraping)
FRESH_FLAT_TURN_SWING_CLEARANCE_SCALE = 1.5       # v0.5.5: outweighs joint_power so spot-yaw/lateral steps cleanly instead of skimming 1-3 cm
FRESH_ROUGH_OVERHANG_PENALTY_WEIGHT = -4.0   # Continuous penalty for any leg staying airborne > max_air_s (kills hanging legs)
FRESH_ROUGH_OVERHANG_MAX_AIR_S = 0.28        # Maximum single-leg continuous air duration (s) before trot/clearance cut off and overhang penalty fires
FRESH_ROUGH_STRIDE_RHYTHM_WEIGHT = 2.5       # Positive touchdown stride-duration reward (100-280 ms, 2x rear) with anti-rebound stutter guard
FRESH_ROUGH_STRIDE_MIN_AIR_S = 0.10          # Minimum swing duration (s) before stride reward turns positive
FRESH_ROUGH_STRIDE_MAX_AIR_S = 0.28          # Upper cap (s) on rewarded swing duration (aligned with overhang cutoff for crisp cadence)
FRESH_ROUGH_STRIDE_REAR_SCALE = 2.0          # 2x rear-leg stride weight (L/R symmetric) so RR/RL lift in diagonal lockstep with FR/FL
FRESH_ROUGH_STRIDE_STUTTER_SCALE = 0.60      # v0.1.16: restored exact v0.1.14 anti-chatter guard (v0.1.15 1.40 hurt steep 22/25cm touch-and-re-step!)
FRESH_STAIR_WHEEL_LOCK_WEIGHT = -0.8         # Directional stair wheel discipline: level-gated <=1.05 L0-L6 / <=0.85 L7-L9, 5x back-roll lock & 0.15 airborne stop
FRESH_STAIR_WHEEL_LOCK_DEADBAND_MPS = 0.85   # v0.7.7+: exact 0.85 m/s rim cap on L7-L9 extreme stairs, downstairs & boxes (protects blind L7-L9 & E13)
FRESH_STAIR_WHEEL_LOCK_LOW_LEVEL_DEADBAND_MPS = 1.05  # v0.1.1: restored proven v0.7.12 1.05 m/s L0-L6 wheel cap (stops 1.35 m/s riser ramming!)
FRESH_STAIR_WHEEL_LOCK_LOW_LEVEL_MAX_LEVEL = 6
FRESH_STAIR_WHEEL_LOCK_AIR_DEADBAND_MPS = 0.15  # Airborne stair tire brake deadband (m/s): stops tire spin before touchdown
FRESH_STAIR_WHEEL_LOCK_GND_SCALE = 1.0
FRESH_STAIR_WHEEL_LOCK_AIR_SCALE = 1.0
FRESH_STAIR_WHEEL_LOCK_REVERSE_SCALE = 5.0   # 5.0x (-4.0) lock on grounded stair backward roll-off against commanded vx
FRESH_STAIR_WHEEL_LOCK_REVERSE_DEADBAND_MPS = 0.02  # Tight 2 cm/s reverse-roll deadband on grounded stair wheels
FRESH_STAIR_WHEEL_LOCK_REVERSE_YAW_SCALE = 0.8      # v0.5.7+: lets inner wheels pivot smoothly during Climb+Yaw on stairs (straight stays 100% locked)
FRESH_STAIR_WHEEL_LOCK_HILL_HOLD_SCALE = 8.0        # v0.6.0+: 8.0x (-6.4) quadratic zero-cmd wheel lock across stairs/slopes/crossfall
FRESH_STAIR_WHEEL_LOCK_HILL_HOLD_L1_SCALE = 4.0     # v0.1.5: sharper linear rim-creep lock (counters unlocked-LR loose zero-cmd roll on 18-22 cm stairs)
FRESH_STAIR_WHEEL_LOCK_HILL_HOLD_CMD_MAX = 0.05     # Command norm below which active wheel-lock hill-hold engages
FRESH_STAIR_WHEEL_LOCK_HILL_HOLD_DEADBAND_MPS = 0.008  # Tight 8 mm/s rim speed deadband for zero-cmd hill-hold
FRESH_STAIR_DROP_EDGE_WEIGHT = 0.0           # Delayed cliff-edge guard: ramps 0.0 -> -1.0 over 100..1000 cumulative updates
FRESH_STAIR_DROP_EDGE_FINAL_WEIGHT = -1.0    # Full centered-tread guard on 26-30 cm treads
FRESH_STAIR_DROP_EDGE_START_UPDATE = 100
FRESH_STAIR_DROP_EDGE_FINAL_UPDATE = 1000
STAIR_EXACT_GRID_RES_M = 0.025               # 2.5 cm exact stair height & drop-edge raster resolution (4x finer than 10 cm scanner)
STAIR_DROP_EDGE_MARGIN_M = 0.055             # 5.5 cm cliff-edge lip zone around every >8 cm stair drop-off
STAIR_DROP_EDGE_MIN_DROP_M = 0.08            # Minimum vertical drop (m) defining a real stair cliff edge (L2+ >=8 cm)
FRESH_STAIR_EDGE_SLIP_WEIGHT = -3.0          # v0.1.16: restored exact v0.1.14 edge-slip guard (preserves blind 22/25cm stair recovery!)
FRESH_STAIR_EDGE_SLIP_MIN_CONTACT_S = 0.08
FRESH_UNEVEN_STUMBLE_WEIGHT = -0.50          # 90-deg riser squeeze + forward/reverse wall-scrub penalty (ramps -0.50 -> -1.00 over 0..1000)
FRESH_UNEVEN_STUMBLE_FINAL_WEIGHT = -1.00
FRESH_UNEVEN_STUMBLE_FINAL_UPDATE = 1000
FRESH_UNEVEN_STUMBLE_FORCE_RATIO = 1.8       # Ratio guard on sloped non-orthogonal uneven terrains (random_rough, wave)
FRESH_UNEVEN_STUMBLE_MIN_XY_N = 45.0
FRESH_UNEVEN_STUMBLE_ORTHO_MIN_XY_N = 60.0   # Horizontal normal force threshold on 90-deg stairs/boxes/curbs/pavers
FRESH_UNEVEN_STUMBLE_ORTHO_FORCE_SCALE_N = 100.0
FRESH_UNEVEN_STUMBLE_ORTHO_GRACE_STEPS = 2   # 40 ms (2x20 ms) blind tactile-touch grace window: touch-and-lift <=40 ms pays 0
FRESH_UNEVEN_STUMBLE_WALL_SCRUB_SCALE = 1.5  # 1.5x penalty when spinning wheels forward against a vertical riser
FRESH_UNEVEN_STUMBLE_REVERSE_SCRUB_SCALE = 2.0  # 2.0x penalty when back-spinning wheels while jammed against a riser

# v0.1.16 balanced soft downstairs cushion (100% isolated to STAIRS_DOWN_TERRAINS: cuts 22cm 3141N slam while keeping crisp 18cm Dn diagonal trot!)
STAIRS_DOWN_SOFT_DESCENT_WEIGHT = -0.75
STAIRS_DOWN_IMPACT_THRESHOLD_N = 550.0
STAIRS_DOWN_IMPACT_SCALE_N = 280.0
STAIRS_DOWN_IMPACT_L1_SCALE = 0.40
STAIRS_DOWN_MAX_VZ_MPS = 0.72
STAIRS_DOWN_SOFT_DESCENT_MAX_PENALTY = 7.0
STAIR_STRAIGHT_CMD_PROB = 0.45               # v0.1.4: balanced straight share with zero 3-axis (vx+vy+wz) pollution and full oblique/E-stop coverage
FLAT_STRAIGHT_CMD_PROB = 0.60                # v0.1.12: higher pure-straight share strictly on flat (~47% effective after bursts, leaving ~53% omni/burst/stand)
STAIR_OMNI_CMD_PROB = 0.22                   # v0.7.3: exact v0.6.7 dedicated omnidirectional stair drills share
STAIR_COUPLED_MAX_VX_MPS = 0.80              # v0.1.3: cap coupled (vx+vy or vx+wz) stair speed to prevent (1.50, +-0.50, +-1.20) corner slams
STAIR_UP_HIGH_LEVEL_COUPLED_MAX_VY_MPS = 0.35    # v0.1.3: clean L7-L9 diagonal climb lateral cap (pure omni keeps full 0.50)
STAIR_UP_HIGH_LEVEL_COUPLED_MAX_WZ_RAD_S = 0.75  # v0.1.3: clean L7-L9 curved climb yaw cap (pure omni keeps full 1.20)
STAIR_TRANSIENT_BURST_PROB = 0.24            # v0.1.6: balanced 24% mid-stair & mid-slope E-stop hill-hold / instant reverse / brisk spot-yaw bursts (demotion-exempt!)
STAIR_TRANSIENT_MIN_S = 1.8                  # Fast transient hold window (s) so policy experiences stop->hold->restart & instant reversal mid-climb
STAIR_TRANSIENT_MAX_S = 3.2
STAIR_STRAIGHT_COURSE_WEIGHT = -1.50         # v0.5.7+: firm +-1 deg deadband zero-crab heading hold on straight commands (0 on omni turns/strafe)
STAIR_STRAIGHT_COURSE_TERRAINS = (
    "flat",
    "pyramid_stairs_inv",
    "pyramid_stairs",
    "wide_stairs_up",
    "wide_stairs_down",
    "irregular_stairs",
    "ramp_stair_split_up",
    "ramp_stair_split_down",
    "single_curb_step",
    "slope_bridge",
    "crossfall",
    "hf_pyramid_slope_inv",
    "hf_pyramid_slope",
    "skew_threshold",
    "deep_trench",
    "split_curb_rubble",
    "offset_pavers",
    "boxes",
    "random_rough",
    "wave",
)
STAIR_STRAIGHT_YAW_DEADBAND_RAD = math.radians(1.0)
STAIR_STRAIGHT_YAW_L2_SCALE = 16.0
STAIR_STRAIGHT_YAW_L1_SCALE = 1.5
STAIR_STRAIGHT_WZ_L2_SCALE = 1.8             # v0.7.9: restored exact v0.6.7/v0.7.7 stair yaw-rate damping (v0.7.8 2.3/1.3/0.5 deg choked blind L9 6/8->0/8)
STAIR_STRAIGHT_VY_L2_SCALE = 1.0             # v0.7.9: restored exact v0.6.7/v0.7.7 side-slip damping (preserves 9.6 cm L9 leg lift; symmetry comes from L1+L2 mirror lock)
STAIR_STRAIGHT_FIRM_TERRAINS = (
    "flat",
    "pyramid_stairs",
    "wide_stairs_down",
    "single_curb_step",
    "slope_bridge",
    "crossfall",
    "offset_pavers",
    "split_curb_rubble",
    "boxes",
    "random_rough",
    "wave",
)
STAIR_STRAIGHT_FIRM_LEVEL_GATED_TERRAINS = (
    "pyramid_stairs_inv",
    "wide_stairs_up",
    "irregular_stairs",
    "ramp_stair_split_up",
)
STAIR_STRAIGHT_FIRM_MAX_LEVEL = 6            # v0.7.10: firm straight heading on L0-L6 stairs (12-22 cm, 1/9 & 2/9), 100% calm v0.7.7 on L7-L9 (23-25 cm)
STAIR_STRAIGHT_FIRM_YAW_DEADBAND_RAD = math.radians(0.6)
STAIR_STRAIGHT_FIRM_YAW_L1_SCALE = 2.2
STAIR_STRAIGHT_FIRM_WZ_L2_SCALE = 2.1
STAIR_STRAIGHT_FIRM_VY_L2_SCALE = 1.15
STAIR_STRAIGHT_LAT_DEADBAND_M = 0.03         # Retained constant (disabled via lat_l2/l1=0.0 so blind student never gets unobservable world-y value noise)
STAIR_STRAIGHT_LAT_L2_SCALE = 0.0            # v0.6.7+: disabled (unobservable world lat_disp collapsed blind upstairs upS 3.11 -> 1.83 in v0.6.6)
STAIR_STRAIGHT_LAT_L1_SCALE = 0.0            # v0.6.7+: disabled (keep StairStraightCourse 100% observable via yaw/vy/wz!)
STAIR_STRAIGHT_MAX_PENALTY = 6.0
FRESH_GAIT_CONTACT_THRESHOLD_N = 10.0        # Wheel normal-contact threshold (~8% of 120 N static per-wheel load)
FRESH_GAIT_MIN_CMD_SPEED = 0.1               # Planar XY command speed threshold (m/s) enabling uneven gait shaping
FRESH_WHEEL_RADIUS_M = 0.10                  # Exact thunder_v5.urdf wheel collision cylinder radius (m)
FRESH_WHEEL_SLIP_WEIGHT = -0.60              # Unified grounded skid + airborne overspin + anti-backroll across all terrains
FRESH_WHEEL_GND_SLIP_DEADBAND = 0.15
FRESH_WHEEL_GND_YAW_DEADBAND_SCALE = 0.55
FRESH_WHEEL_GND_LAT_DEADBAND = 0.12          # v0.7.9: restored exact v0.6.7/v0.7.5 12 cm/s straight smooth/crossfall deadband (v0.7.8 0.09 triggered 0.50 s 4/9 seam pause)
FRESH_WHEEL_GND_LAT_MANEUVER_DEADBAND = 0.22 # v0.7.2+: relaxes to 22 cm/s strictly during active lateral/yaw commands (||(vy,wz)|| >= 0.15)
FRESH_WHEEL_GND_LAT_SCALE = 1.5              # v0.5.6: smooth-only lateral scuff guard (zero dragging on spot-yaw/lateral without choking L9 stairs)
FRESH_WHEEL_AIR_SPEED_MARGIN = 0.35
FRESH_WHEEL_YAW_MARGIN_SCALE = 0.35
FRESH_WHEEL_REVERSE_SCALE = 2.5
FRESH_WHEEL_REVERSE_YAW_SCALE = 1.0

# Retained v0.4.x helper constants (unused in v0.5.0 FreshRewardsCfg; preserved for legacy offline helper tests)
FRESH_KNEE_OVER_CHASSIS_WEIGHT = -35.0
FRESH_KNEE_OVER_CHASSIS_MAX_Z_M = -0.02
FRESH_KNEE_OVER_CHASSIS_L1_SCALE = 0.25
FRESH_KNEE_OVER_CHASSIS_MAX_PENALTY = 0.25
FRESH_CALF_FORWARD_ELBOW_WEIGHT = -3.0
FRESH_CALF_FORWARD_MIN_X = 0.0
FRESH_CALF_FORWARD_L1_SCALE = 0.25
FRESH_CALF_FORWARD_MAX_PENALTY = 1.5
FRESH_EXCESS_AIR_TIME_WEIGHT = -4.0
FRESH_EXCESS_AIR_TIME_MAX_S = 0.30
FRESH_EXCESS_AIR_TIME_MAX_PENALTY = 2.0
FRESH_AIRBORNE_WHEEL_VEL_WEIGHT = -0.15
FRESH_AIRBORNE_WHEEL_VEL_DEADBAND_MPS = 0.25
FRESH_AIRBORNE_WHEEL_TRACK_HALF_WIDTH_M = 0.24
FRESH_AIRBORNE_WHEEL_VEL_MAX_PENALTY = 16.0
FRESH_SHORT_SWING_DRAG_WEIGHT = -1.5
FRESH_SHORT_SWING_MIN_AIR_S = 0.10
FRESH_SHORT_SWING_GRACE_STEPS = 10

# Clean smoothness & surface-normal height reference
FRESH_ACTION_SMOOTHNESS_L2_WEIGHT = -0.01    # Original Go2 / v0.2.5 2nd-order action smoothing
FRESH_SMOOTH_WHEEL_AIR_INIT_WEIGHT = -0.05   # Retained constants for helper compatibility
FRESH_SMOOTH_WHEEL_AIR_WEIGHT = -1.00
FRESH_SMOOTH_WHEEL_AIR_START_IT = 1000
FRESH_SMOOTH_WHEEL_AIR_END_IT = 2500
FRESH_SLOPE_WHEEL_AIR_SCALE = 0.35           # Retained for helper compatibility
FRESH_CROSSFALL_WHEEL_AIR_SCALE = 0.15
FRESH_STAIRS_DOWN_WHEEL_AIR_SCALE = 0.25     # Retained for helper compatibility
FRESH_WHEEL_CONTACT_THRESHOLD_N = 10.0
FRESH_TARGET_HEIGHT = 0.430                  # Exact all-elbow static POSE_CONTACT_HEIGHT (0.4300 m)
FRESH_HEIGHT_TOLERANCE = 0.02                # Balanced deadband [0.410, 0.450] m centered on POSE (matches v0.2.5 stair flexibility)
FRESH_HEIGHT_CLIMB_BOOST_M = 0.0             # v0.6.5: keep target continuous at 0.430 m everywhere (eliminates teacher-student height gap & crest hang)
FRESH_HEIGHT_CLIMB_UPPER_TOL_M = 0.035       # v0.1.18: restored exact v0.1.16 +3.5 cm passive upper belly clearance strictly on non-flat STAIRS_UP ([0.410, 0.485] m)
FRESH_HEIGHT_CLIMB_MIN_PTP_M = 0.03          # Require footprint height ptp > 3 cm so flat stair pit/landings stay strictly at 0.430 m
FRESH_HEIGHT_CLIMB_NOSE_MARGIN_M = 0.0       # v0.7.7: restored exact v0.7.5/v0.6.7 0.0 (eliminates v0.7.6 0.52 s Step-1 hesitation & S1 nw=39)
FRESH_HEIGHT_L1_SCALE = 0.10                 # v0.1.10: restored v0.1.8 zero-shock L1 height slope (0.16 shocked all 16k envs at warmstart iter 20)
FRESH_HEIGHT_INIT_WEIGHT = -1.5              # Ramps -1.5 -> -12.0 over 0..5000 (surface-normal height keeps 40-deg slopes exact)
FRESH_HEIGHT_FINAL_SCALE = 8.0               # Final weight -12.0 (matching v0.2.5's -10.0 scale with anti-stilt discipline)
FRESH_HEIGHT_MAX_REF_SPEED = 2.0             # Clears 1.29 m/s vertical rate at 2.0 m/s on 40-deg downslopes without lag dropout
FRESH_HEIGHT_MAX_REF_LAG = 0.15
FRESH_HEIGHT_MIN_NORMAL_COS = math.cos(math.radians(45.0))
FRESH_OBSTACLE_TROT_INIT_WEIGHT = 1.00
FRESH_OBSTACLE_TROT_WEIGHT = 0.35
FRESH_OBSTACLE_STRIDE_INIT_WEIGHT = 7.5
FRESH_OBSTACLE_STRIDE_WEIGHT = 5.5
FRESH_OBSTACLE_BOOTSTRAP_START_IT = 500
FRESH_OBSTACLE_BOOTSTRAP_END_IT = 2500
FRESH_OBSTACLE_STRIDE_MIN_S = 0.08
FRESH_OBSTACLE_STRIDE_MAX_S = 0.30
FRESH_WHEEL_RISER_STUMBLE_WEIGHT = -0.25     # Retained for helper compatibility
FRESH_WHEEL_RISER_STUMBLE_RATIO = 0.80
FRESH_WHEEL_RISER_STUMBLE_THRESHOLD_N = 25.0
FRESH_WHEEL_RISER_STUMBLE_FORCE_SCALE_N = 150.0
FRESH_WHEEL_RISER_STUMBLE_MAX_FORCE_PENALTY = 3.0
FRESH_WHEEL_RISER_STUMBLE_MAX_TOTAL = 8.0

# Exact GB & wide-tread randomized stairs (m), oblique stair entry drills, and bounded boxes drop
STAIR_STEP_WIDTH_DEFAULT = 0.30
STAIR_STEP_WIDTH_RANGE = (0.26, 0.30)
WIDE_STAIR_STEP_WIDTH_RANGE = (0.35, 0.95)   # v0.6.0: spans wheelbase resonance (35-65 cm) through wide outdoor stone plaza steps (70-95 cm)
STAIR_OBLIQUE_SPAWN_PROB = 0.15              # v0.6.3: 15% +-20 deg oblique stair entry (v0.5.8 sweet spot: protects L7-L9 narrow-stair mastery!)
STAIR_OBLIQUE_MAX_RAD = math.radians(20.0)
STAIR_LOW_LEVEL_OBLIQUE_MAX_RAD = math.radians(32.0)  # v0.7.8: wider +-32 deg oblique drills strictly on L0-L5 (cures E13 45 deg roll-over; L6-L9 stay 20 deg)
STAIR_LOW_LEVEL_OBLIQUE_MAX_LEVEL = 5
RAMP_STAIR_OBLIQUE_MAX_RAD = math.radians(20.0)
RAMP_STAIR_SEAM_SPAWN_PROB = 0.50            # v0.7.4: 50% of ramp_stair_split spawns straddle the y=0 seam on v0.6.7's isolated 1-col split tile
RAMP_STAIR_SEAM_HALF_Y_M = 0.10              # symmetric y in [-0.10, +0.10] m around tile center (guaranteed 0.46 m track seam straddling)
BOXES_MAX_ADJACENT_DROP_M = 0.20

# Stair command bounds & 20-terrain 32-column high-realism suite (v0.7.3)
# L6-L9 (18-25 cm) upstairs tiles stay 100% forward/omni so extreme blind stair mastery is never demoted by reverse belly slams,
# while L0-L5 (5-16 cm) upstairs tiles retain a 15% demotion-exempt pure-reverse-climb slice to learn rear-leg reverse lift cleanly.
STAIR_UP_MIN_FWD_VX = 0.25
STAIR_EFFECTIVE_TRACK_MAX_SPEED_MPS = 0.78   # v0.1.2: self-governed physical stair target speed (0.50*0.78=0.39 m/s demotion floor clears 18/22/25 cm climbs under 1.0-1.5 m/s joystick inputs!)
STAIR_UP_HIGH_LEVEL_MIN_LEVEL = 7
STAIR_UP_HIGH_LEVEL_MAX_FWD_VX = 0.85        # v0.1.2: exact v0.7.12 L7-L9 (23-25 cm) ceiling (resampled uniformly into [0.35, 0.85] so no pile-up spike) while L0-L6 train full 0.25-1.50 m/s!
STAIR_UP_LOW_LEVEL_FAST_STRAIGHT_PROB = 0.0           # v0.1.18: restored exact v0.1.16 0.0 (already passes 22cm 0.35-1.35 6/7 without hurting L9!)
STAIR_UP_LOW_LEVEL_FAST_STRAIGHT_VX_RANGE = (1.00, 1.50)
STAIR_UP_HIGH_LEVEL_ANCHOR_FRACTION = 0.18            # v0.1.19: +50% permanent L7-L9 practice slice on pyramid_stairs_inv (82% free curriculum untouched; honest fstu excludes anchors)
STAIR_UP_HIGH_LEVEL_ANCHOR_MIN_LEVEL = 7
STAIR_UP_REVERSE_CLIMB_PROB = 0.20
STAIR_UP_REVERSE_MAX_LEVEL = 6
STAIR_UP_REVERSE_VX_RANGE = (-0.75, -0.40)
STAIR_UP_COMMAND_RANGES = {
    "lin_vel_x": (-0.75, 1.50),              # v0.1.1: full 0.25-1.50 m/s stair obs coverage on L0-L6 with 0.85 m/s physical self-governing reward/curriculum cap!
    "lin_vel_y": (-0.5, 0.5),
    "ang_vel_yaw": (-1.2, 1.2),
}
STAIR_DOWN_COMMAND_RANGES = {
    "lin_vel_x": (-0.75, 1.35),              # v0.1.1: full 1.35 m/s downstairs obs coverage with 0.85 m/s physical self-governing reward/curriculum cap!
    "lin_vel_y": (-0.5, 0.5),
    "ang_vel_yaw": (-1.2, 1.2),
}
STAIR_COMMAND_RANGES = STAIR_DOWN_COMMAND_RANGES
STAIR_COMMAND_RESAMPLING_TIME_S = 10.0
STAIR_PROMOTION_AXIS_MIN_M = 3.3             # Chebyshev max(|dx|,|dy|) > 3.3 m requires climbing all 5 steps onto top border (no 45-deg cut)
CLIMB_TILE_EXIT_MARGIN_M = 0.2               # End climb episode cleanly at |offset| > 4.2 m (time_out=True) to stop neighbor-tile farming

FRESH_TERRAIN_NUM_COLS = 32
FRESH_TERRAIN_COL_COUNTS: dict[str, int] = {
    "flat": 2,
    "pyramid_stairs": 2,
    "pyramid_stairs_inv": 6,
    "wide_stairs_up": 3,
    "wide_stairs_down": 1,
    "irregular_stairs": 2,
    "ramp_stair_split_up": 1,
    "ramp_stair_split_down": 1,
    "single_curb_step": 1,
    "slope_bridge": 2,
    "hf_pyramid_slope_inv": 2,
    "hf_pyramid_slope": 1,
    "crossfall": 1,
    "skew_threshold": 1,
    "deep_trench": 1,
    "split_curb_rubble": 1,
    "offset_pavers": 1,
    "boxes": 1,
    "random_rough": 1,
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
    "wide_stairs_up": "wide_stairs_up",
    "wide_stairs_down": "wide_stairs_down",
    "irregular_stairs": "irregular_stairs",
    "ramp_stair_split_up": "ramp_stair_split_up",
    "ramp_stair_split_down": "ramp_stair_split_down",
    "single_curb_step": "single_curb_step",
    "slope_bridge": "slope_bridge",
    "slope_up": "hf_pyramid_slope_inv",
    "slope_down": "hf_pyramid_slope",
    "crossfall": "crossfall",
    "skew_threshold": "skew_threshold",
    "deep_trench": "deep_trench",
    "split_curb_rubble": "split_curb_rubble",
    "offset_pavers": "offset_pavers",
    "boxes": "boxes",
    "random_rough": "random_rough",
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
    warmstart_entropy_init: float = WARMSTART_ENTROPY_COEF_INIT,
    entropy_final: float = ENTROPY_COEF_FINAL,
    desired_kl_init: float = DESIRED_KL_INIT,
    warmstart_desired_kl_init: float = WARMSTART_DESIRED_KL_INIT,
    desired_kl_final: float = DESIRED_KL_FINAL,
    student_lr_init: float = STUDENT_ENC_LR_INIT,
    student_lr_final: float = STUDENT_ENC_LR_FINAL,
    warmstart_student_lr_init: float = WARMSTART_MAX_LEARNING_RATE,
    warmstart_student_lr_final: float = WARMSTART_STUDENT_ENC_LR_FINAL,
) -> tuple[float, float, float]:
    """Linearly anneal PPO entropy_coef, desired_kl, and student encoder LR in late fine-tuning.

    On warmstart runs (``prior_updates > 0``), uses low-jitter polish hyperparameters
    (entropy ``warmstart_entropy_init -> entropy_final``, KL ``warmstart_desired_kl_init -> desired_kl_final``,
    and student encoder LR ``warmstart_student_lr_init -> warmstart_student_lr_final``) holding briefly across
    ``[0, ENTROPY_ANNEAL_START_LOCAL_ITER]`` and annealing smoothly through ``ENTROPY_ANNEAL_END_LOCAL_ITER``.
    Fresh runs retain full exploration ``[0, 5000]`` and anneal across ``[5000, 9000]``.
    """
    it = max(0.0, float(local_iteration))
    if not math.isfinite(it):
        raise ValueError(f"local_iteration must be finite, got {local_iteration!r}")
    if int(prior_updates) > 0:
        start = float(ENTROPY_ANNEAL_START_LOCAL_ITER)
        end = float(ENTROPY_ANNEAL_END_LOCAL_ITER)
        eff_ent_init = min(float(entropy_init), float(warmstart_entropy_init))
        eff_kl_init = min(float(desired_kl_init), float(warmstart_desired_kl_init))
        eff_stu_init = min(float(student_lr_init), float(warmstart_student_lr_init))
        eff_stu_final = min(float(student_lr_final), float(warmstart_student_lr_final), eff_stu_init)
    else:
        start = float(ENTROPY_ANNEAL_FRESH_START_ITER)
        end = float(ENTROPY_ANNEAL_FRESH_END_ITER)
        eff_ent_init = float(entropy_init)
        eff_kl_init = float(desired_kl_init)
        eff_stu_init = float(student_lr_init)
        eff_stu_final = float(student_lr_final)
    alpha = max(0.0, min(1.0, (it - start) / max(end - start, 1.0)))
    if alpha <= 0.0:
        return eff_ent_init, eff_kl_init, eff_stu_init
    if alpha >= 1.0:
        return float(entropy_final), float(desired_kl_final), eff_stu_final
    ent = eff_ent_init + alpha * (float(entropy_final) - eff_ent_init)
    kl = eff_kl_init + alpha * (float(desired_kl_final) - eff_kl_init)
    stu_lr = eff_stu_init + alpha * (eff_stu_final - eff_stu_init)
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
    axis_distance: torch.Tensor | None = None,
    axis_promotion_mask: torch.Tensor | None = None,
    axis_promotion_threshold: float | None = None,
    demote_exempt_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Heading-aware clean-climb curriculum rule with anti-corner-cut & burst-exemption gates.

    Promotion requires crossing half the usable tile length without early termination or
    intended-heading stalling. When ``axis_promotion_mask`` is provided (e.g., inverted
    pyramid stairs), promotion additionally requires Chebyshev ``max(|dx|, |dy|)`` to clear
    ``axis_promotion_threshold`` so 45-deg corner cuts cannot promote before reaching the top.
    When ``demote_exempt_mask`` is provided (mid-episode E-stop/reversal/omni bursts), those
    episodes are exempt from ``stalled`` demotion while early ``terminated`` falls still demote.
    """
    stalled = (commanded_move_distance >= min_commanded_distance) & (
        projected_move_distance < commanded_move_distance * 0.5
    )
    if demote_exempt_mask is not None:
        stalled = stalled & (~demote_exempt_mask.bool())
    reached_goal = maximum_distance > (terrain_length / 2.0)
    if axis_distance is not None and axis_promotion_mask is not None and axis_promotion_threshold is not None:
        reached_goal = torch.where(
            axis_promotion_mask.bool(),
            axis_distance > float(axis_promotion_threshold),
            reached_goal,
        )
    move_up = reached_goal & (~terminated) & (~stalled)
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


def build_exact_stairs_height_and_edge_grids(
    size: tuple[float, float],
    border_width: float,
    platform_width: float,
    step_width: float,
    step_height: float,
    *,
    inverted: bool,
    resolution: float = STAIR_EXACT_GRID_RES_M,
    edge_margin_m: float = STAIR_DROP_EDGE_MARGIN_M,
    drop_threshold_m: float = STAIR_DROP_EDGE_MIN_DROP_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 2.5 cm world-Z elevation grid and cliff drop-edge mask matching ``build_exact_stairs_mesh``."""
    size_x, size_y = float(size[0]), float(size[1])
    border = float(border_width)
    platform = float(platform_width)
    w = float(step_width)
    h = float(step_height)
    res = float(resolution)
    if w <= 0.0 or h <= 0.0 or res <= 0.0:
        raise ValueError(f"Stair dimensions and grid resolution must be positive, got w={w}, h={h}, res={res}")
    inner_x = size_x - 2.0 * border
    inner_y = size_y - 2.0 * border
    num_steps = int(min((inner_x - platform) // (2.0 * w), (inner_y - platform) // (2.0 * w)))
    if num_steps < 1:
        raise ValueError(
            f"Stair tile ({size_x}x{size_y}, border={border}, platform={platform}) cannot fit step_width={w}"
        )

    nx = max(2, int(round(size_x / res)))
    ny = max(2, int(round(size_y / res)))
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * res
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * res
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    d_border = np.minimum(np.minimum(xx, size_x - xx), np.minimum(yy, size_y - yy))

    sign = -1.0 if inverted else 1.0
    in_stairs = d_border >= border
    step_idx = np.floor(np.maximum(d_border - border, 0.0) / w).astype(np.int64)
    ring_level = np.where(in_stairs, np.minimum(step_idx + 1, num_steps + 1), 0)
    z_grid = (sign * ring_level * h).astype(np.float32)

    r_cells = float(edge_margin_m) / res
    pad = max(1, int(math.ceil(r_cells)))
    padded = np.pad(z_grid, pad_width=pad, mode="edge")
    min_nb = z_grid.copy()
    r_sq = r_cells * r_cells + 1.0e-9
    for dx in range(-pad, pad + 1):
        for dy in range(-pad, pad + 1):
            if (dx == 0 and dy == 0) or (dx * dx + dy * dy > r_sq):
                continue
            shifted = padded[pad + dx : pad + dx + nx, pad + dy : pad + dy + ny]
            min_nb = np.minimum(min_nb, shifted)
    drop_edge_mask = (z_grid - min_nb) > float(drop_threshold_m)
    return z_grid, drop_edge_mask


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
    # 26% hard stop, 26% flip-reversal, 16% step-sprint, 18% high-speed S-turn yaw-whip,
    # 14% fast lateral step-reversal (vy instant flip).
    rem = 1.0 - spin_p
    t_stop = 0.26 * rem
    t_rev = t_stop + 0.26 * rem
    t_launch = t_rev + 0.16 * rem
    t_corner = t_launch + 0.18 * rem
    t_latrev = t_corner + 0.14 * rem

    stop_mask = u < t_stop
    rev_mask = (u >= t_stop) & (u < t_rev)
    launch_mask = (u >= t_rev) & (u < t_launch)
    corner_mask = (u >= t_launch) & (u < t_corner)
    latrev_mask = (u >= t_corner) & (u < t_latrev)
    spin_mask = ~stop_mask & ~rev_mask & ~launch_mask & ~corner_mask & ~latrev_mask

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

    # 4b. Fast lateral step-reversal: instant opposite-sign vy at 65..100% lateral cap (pure or diagonal crab whip).
    if latrev_mask.any():
        k = int(latrev_mask.sum())
        prev_vy = prev_cmd[latrev_mask, 1]
        rand_vy_sign = torch.where(torch.rand(k, device=device, dtype=dtype) < 0.5, -1.0, 1.0)
        vy_sign = torch.where(prev_vy.abs() > 0.15, -torch.sign(prev_vy), rand_vy_sign)
        vy_frac = 0.65 + 0.35 * torch.rand(k, device=device, dtype=dtype)
        vy_cap = torch.where(vy_sign >= 0.0, vy_hi[latrev_mask], -vy_lo[latrev_mask]).clamp(min=0.0)
        out[latrev_mask, 1] = (vy_sign * vy_frac * vy_cap).clamp(vy_lo[latrev_mask], vy_hi[latrev_mask])
        # 50% pure lateral whip (vx=wz=0), 50% high-speed diagonal crab reversal (vx in 0..40% cap, mild yaw).
        pure_lat = torch.rand(k, device=device, dtype=dtype) < 0.5
        diag_vx = 0.4 * (
            vx_lo[latrev_mask] + torch.rand(k, device=device, dtype=dtype) * (vx_hi[latrev_mask] - vx_lo[latrev_mask])
        )
        diag_wz = 0.25 * (
            wz_lo[latrev_mask] + torch.rand(k, device=device, dtype=dtype) * (wz_hi[latrev_mask] - wz_lo[latrev_mask])
        )
        out[latrev_mask, 0] = torch.where(pure_lat, torch.zeros_like(diag_vx), diag_vx).clamp(
            vx_lo[latrev_mask], vx_hi[latrev_mask]
        )
        out[latrev_mask, 2] = torch.where(pure_lat, torch.zeros_like(diag_wz), diag_wz).clamp(
            wz_lo[latrev_mask], wz_hi[latrev_mask]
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
