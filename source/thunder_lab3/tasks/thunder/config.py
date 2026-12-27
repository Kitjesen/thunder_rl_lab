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
VERSION = "0.0.20f"
LOCOMOTION_TASK_ID = "Thunder-Locomotion-v0"
LEGACY_TASK_ID = "Thunder-Newpose-Newton3-v0"
EXPERIMENT_NAME = "thunder_locomotion"
TERRAIN_SCHEMA = "thunder_locomotion_v0_0_17b"
PHYSICS_SCHEMA = "newton_mjwarp_triangle_v1"

# PPO / MoE-CTS anti-divergence, annealing & blind-student balance
ENTROPY_COEF = 0.005                  # Initial entropy coef for fresh from-scratch exploration
WARMSTART_ENTROPY_COEF = 0.0012       # v0.0.20d: Crisp exploration on 20c_m501 (3.8 m/s & UP24+-1.5 already unlocked; cuts leg jitter)
ENTROPY_COEF_FINAL = 0.0004           # Crisp late fine-tuning floor
ENTROPY_ANNEAL_START_LOCAL_ITER = 200
ENTROPY_ANNEAL_END_LOCAL_ITER = 1000
ENTROPY_ANNEAL_FRESH_START_ITER = 15000
ENTROPY_ANNEAL_FRESH_END_ITER = 35000
DESIRED_KL_INIT = 0.01
DESIRED_KL_FINAL = 0.006
STUDENT_ENC_LR_INIT = 1.0e-3
STUDENT_ENC_LR_FINAL = 6.0e-4         # Keeps blind Student MoE encoder tracking Actor late into 2000-iter fine-tunes
TEACHER_ENV_RATIO = 0.30              # 32/68 split preserves L7-L9 24cm Teacher demos while giving blind Student strong rollout share
SYMMETRY_MIRROR_LOSS_COEF = 0.065     # v0.0.20c: Stronger strictly-planar L/R mirror locking +-0.3 rad/s & Pair-A/B lift symmetry (0 on stairs!)
SYMMETRY_MIRROR_PLANAR_TOL_M = 0.03   # Max height-scan least-squares plane residual (m) qualifying as planar terrain for mirror loss
SYMMETRY_MIRROR_MIN_SPEED_MPS = 1.02  # Strictly > max stair cmd_vx (1.0 m/s): 0% stair leakage while mirroring >=1.02 m/s bidirectional fast arc turns!
SYMMETRY_MIRROR_MIN_YAW_RAD_S = 1.45  # Exceeds max stair |cmd_wz| (1.40 rad/s): 0% stair leakage while sealing +-1.45..+-3.0 pure-yaw symmetry!
SYMMETRY_MIRROR_MIN_LAT_MPS = 0.55    # Exceeds max stair |cmd_vy| (0.50 m/s): 0% stair leakage while enforcing exact +vy <-> -vy omni strafe symmetry!
WARMSTART_CRITIC_WARMUP_ITERS = 30    # v0.0.20d: Clean Critic warmup adapting to universal tile-exit & positive reward scale
WARMSTART_MAX_STD = 0.130             # v0.0.20d: Tight crisp action noise preserving 20c_m501 3.8 m/s while cutting leg sway
WARMSTART_INIT_LR = 1.0e-4            # Proven cold-Adam start LR
WARMSTART_LR_CAP = 1.5e-4             # v0.0.20d: Smooth warmstart LR ceiling for L6-L9 high-speed stair & anti-fling polish
WARMSTART_LR_CAP_ITERS = 100          # Local warmstart updates subject to WARMSTART_LR_CAP
WARMSTART_STUDENT_ENC_LR_START = 1.0e-4
WARMSTART_STUDENT_ENC_LR_PEAK = 3.5e-4   # v0.0.19d: Gentle Student MoE LR preserving 19a_m1001 routing
WARMSTART_STUDENT_ENC_LR_FINAL = 2.0e-4
WARMSTART_STUDENT_ENC_WARMUP_ITERS = 80
WARMSTART_MIRROR_WARMUP_ITERS = 30    # Linear warmup [0 -> SYMMETRY_MIRROR_LOSS_COEF] preventing early mirror_loss shock
TERRAIN_L9_RECYCLE_HIGH_PROB = 0.85   # Recycle 85% of graduated L9 envs into L6..L9 (15% -> L0..L5 keeps ~35% step share on low levels; breaks 6.00 ceiling -> 7.15)
TERRAIN_L9_RECYCLE_MIN_LEVEL = 6      # High-tier recycle floor (18-25 cm steep stairs) tripling L7-L9 sample density
CORRIDOR_APPROACH_MAX_WZ_RAD_S = 0.25 # Caps yaw on corridor approach pads (ep_len < 80) so robots never U-turn into the artificial 83-deg rear pit wall
SMOOTH_TERRAIN_MIRROR_WEIGHT = 0.0    # Disabled (standalone Adam without PPO reward shrank mu->0 in 14l; use PPO smooth_leg_symmetry_l2 + high-speed mirror)
SMOOTH_TERRAIN_MIRROR_BATCH_SIZE = 4096
SMOOTH_TERRAIN_MIRROR_LR_SCALE = 0.20 # Gentle lr ratio vs PPO lr keeping stair reflexes untouched while sealing flat 1.0 m/s limp/hopping
SMOOTH_TERRAIN_MIRROR_MAX_LR = 1.0e-4
SMOOTH_TERRAIN_MIRROR_MAX_GRAD_NORM = 0.25
WARMSTART_STAIR_HIGH_LEVEL_FRACTION = 0.72  # v0.0.19t: Dense L6-L9 (18-25 cm) steep-stair init keeping stairs_up curriculum at L5.5+
WARMSTART_STAIR_HIGH_LEVEL_RANGE = (6, 9)
WARMSTART_SLOPE_HIGH_LEVEL_FRACTION = 0.65  # v0.0.20a: Dense L6-L9 (18-22 deg) slope exposure curing P05-P08 22-deg parking creep
WARMSTART_SLOPE_HIGH_LEVEL_RANGE = (6, 9)
SLOPE_CONCRETE_FRICTION_RANGE = (0.88, 1.35)  # v0.0.19d: Matches real 0.85 MuJoCo 40-deg eval boundary (clamp_min=0.85 > tan(40)=0.839)
SLOPE_CONCRETE_FRICTION_MIN = 0.85

# Differentiable CAPS disabled by default in v0.0.14g: unmasked external CAPS numbed blind 24 cm
# upstairs touch-reflexes (4/10 collapse vs 0/10 without CAPS in 14d ablation) and raised dry flat jerk.
# Terrain-gated PPO leg smoothness (relaxed 0.25x on stairs_up, full on flat/stairs_down) + tighter
# entropy annealing (0.0006) handle smoothness inside PPO without overriding stair reflexes.
CAPS_TEMPORAL_WEIGHT = 0.0          # Disabled in v0.0.14g (restores 0/10 24cm UP reflex & 9/10 wet 24cm)
CAPS_SPATIAL_WEIGHT = 0.0           # Disabled in v0.0.14g (zero Lipschitz suppression of 24cm riser reflexes)
CAPS_LR_SCALE = 0.15                # Gentle step ratio vs PPO lr so PPO keeps full 24cm climbing authority
CAPS_MAX_LR = 1.0e-4                # Cap CAPS lr at 1e-4 (1/3 of 14e's 3e-4 that over-damped up24)
CAPS_MAX_GRAD_NORM = 0.25           # Tight gradient norm cap preventing CAPS from overwriting PPO climbs
CAPS_BATCH_SIZE = 4096
CAPS_OBS_NOISE_ANG_VEL = 0.05       # Latest-frame ang_vel*0.25 std (0.20 rad/s) cutting ||da_leg/dang_vel||
CAPS_OBS_NOISE_GRAV = 0.025         # Latest-frame projected_gravity std
CAPS_OBS_NOISE_Q_LEG = 0.025        # Latest-frame joint_pos_leg std (rad)
CAPS_OBS_NOISE_DQ = 0.05            # Latest-frame joint_vel*0.05 std (1.0 rad/s)
CAPS_OBS_NOISE_LAST_ACT_LEG = 0.05  # Latest-frame prev leg action feedback std (zero noise on cmd/wheels)

# Sim2Real domain randomization, hardware latency, & solver headroom (v0.0.13 wet-tile + L/R split-mu + real IMU/encoder DR)
TERRAIN_BASE_FRICTION = 0.01               # Static terrain floor mu so MJWarp wp.max(mu_robot, mu_terrain) == mu_robot
DEFAULT_ROBOT_FRICTION = 0.85              # Nominal dry concrete friction used in eval/play when material DR is off
FRICTION_RANGE = (0.70, 1.60)              # Realistic dry indoor floor (0.70) to outdoor concrete/asphalt (1.60) for rubber tires
CERAMIC_TILE_FRICTION_RANGE = (0.22, 0.58) # Wet tile, stainless stair nosing, damp marble, and ice-nosing (mu=0.25 in-distribution)
CERAMIC_TILE_FRICTION_PROB = 0.25          # 25% uniform wet/low-friction envs (+11% split = 0.36; strengthens mu=0.45 24cm wet climb <=1.0 m/s)
STAIRS_UP_CERAMIC_FRICTION_PROB = 0.26     # 26% uniform wet/low-friction on stairs_up & Taishan irregular steps (+11% split = 37%)
SPLIT_FRICTION_PROB = 0.11                 # 11% L/R asymmetric split-mu envs (one side wet/ice, opposite side dry concrete)
SPLIT_FRICTION_LOW_RANGE = (0.25, 0.45)    # Slick side of L/R split-mu contact surface
SPLIT_FRICTION_HIGH_RANGE = (0.85, 1.25)   # Dry high-grip side of L/R split-mu contact surface
NORMAL_FLOOR_FRICTION_RANGE = (0.70, 1.60) # Covers dry indoor floor, asphalt, concrete, and rough stone
PER_SHAPE_FRICTION_JITTER_RANGE = (0.95, 1.05)  # Shared per-env floor mu across all 4 wheels + subtle per-tire wear jitter
BASE_MASS_ADD_RANGE_KG = (-3.0, 8.0)       # Legacy scalar range retained for backward-compat references
OTHER_MASS_SCALE_RANGE = (0.85, 1.15)      # Link mass uncertainty
INERTIA_SCALE_RANGE = (0.80, 1.20)         # Legacy diagonal inertia scale retained for backward-compat references
BODY_COM_X_RANGE_M = (-0.08, 0.08)         # Legacy CoM x range retained for backward-compat references
BODY_COM_Y_RANGE_M = (-0.05, 0.05)
BODY_COM_Z_RANGE_M = (-0.04, 0.04)
# Physically-coupled 3-tier back-mounted cargo box DR (v0.0.18a-test: 15-20 kg permanent deck box + 2 kg headroom)
# Exact rigid-body mass + high CoM + Steiner parallel-axis 3x3 inertia tensor (I_xx 0.135 -> ~1.15 kg*m^2 at 20 kg)
NOMINAL_ROBOT_TOTAL_MASS_KG = 49.152119    # Exact thunder_v5.urdf unloaded total robot mass (kg)
BACK_CARGO_DECK_TOP_Z_M = 0.158            # Exact thunder_v5.urdf base_link top deck Z (0.079 + 0.079 m)
BACK_CARGO_EMPTY_PROB = 0.40               # 40% empty/light (-2..+4 kg) protecting unloaded 49 kg height/heat/track/regen
BACK_CARGO_MEDIUM_PROB = 0.20              # 20% medium back pack (+5..+12 kg) bridging empty and heavy regimes cleanly
BACK_CARGO_HEAVY_PROB = 0.40               # 40% heavy tall aluminum cargo box (+12..+22 kg, centered on 15-20 kg + headroom)
BACK_CARGO_EMPTY_MASS_RANGE_KG = (-2.0, 4.0)
BACK_CARGO_EMPTY_COM_X_RANGE_M = (-0.06, 0.06)
BACK_CARGO_EMPTY_COM_Y_RANGE_M = (-0.04, 0.04)
BACK_CARGO_EMPTY_COM_Z_RANGE_M = (-0.03, 0.03)
BACK_CARGO_MEDIUM_MASS_RANGE_KG = (5.0, 12.0)
BACK_CARGO_MEDIUM_BOX_L_RANGE_M = (0.36, 0.46)
BACK_CARGO_MEDIUM_BOX_W_RANGE_M = (0.26, 0.34)
BACK_CARGO_MEDIUM_BOX_H_RANGE_M = (0.18, 0.28)
BACK_CARGO_MEDIUM_X_OFFSET_RANGE_M = (-0.05, 0.05)
BACK_CARGO_MEDIUM_Y_OFFSET_RANGE_M = (-0.04, 0.04)
BACK_CARGO_HEAVY_MASS_RANGE_KG = (12.0, 22.0)
BACK_CARGO_HEAVY_BOX_L_RANGE_M = (0.40, 0.48)
BACK_CARGO_HEAVY_BOX_W_RANGE_M = (0.30, 0.38)
BACK_CARGO_HEAVY_BOX_H_RANGE_M = (0.28, 0.38)
BACK_CARGO_HEAVY_X_OFFSET_RANGE_M = (-0.06, 0.06)
BACK_CARGO_HEAVY_Y_OFFSET_RANGE_M = (-0.05, 0.05)
BACK_CARGO_HEAVY_Z_FILL_OFFSET_RANGE_M = (-0.03, 0.03)
BACK_CARGO_BASE_INERTIA_JITTER_RANGE = (0.90, 1.10)
BACK_CARGO_SEED = 42
LEG_STIFFNESS_SCALE_RANGE = (0.75, 1.35)   # Wide Kp DR covering stiff/high-gain hardware & thermal drift
LEG_DAMPING_SCALE_RANGE = (0.55, 1.35)     # Down to 0.55x Kd forces active virtual damping against 4-5 Hz buzz
WHEEL_DAMPING_SCALE_RANGE = (0.65, 1.35)   # Wider wheel velocity-loop damping robustness
MOTOR_STRENGTH_EFFORT_SCALE_RANGE = (0.85, 1.15)  # Symmetric mean-1.00 motor-strength DR (zero systematic motor-weakness bias)
# Official RoboStride RS04 (12 legs, 9:1 planetary, 48V) & RS02 (4 wheels, 7.75:1 planetary, 48V) datasheet parameters
LEG_NOMINAL_EFFORT_LIMIT_NM = 120.0        # RS04 peak torque (90 Apk, MIT T_MAX=120 Nm; rated continuous 40 Nm @ 27 Apk)
LEG_SATURATION_EFFORT_NM = 240.0           # RS04 48V DC-motor stall intercept (120 Nm plateau to 10.47 rad/s, 39.4 Nm @ 167 rpm, 0 @ 200 rpm)
LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S = 20.94  # RS04 48V true no-load speed (200 rpm = 20.94 rad/s; MIT V_MAX cmd is 15.0 rad/s)
LEG_ROTOR_ARMATURE_KG_M2 = 0.032           # RS04 reflected rotor inertia (J_rotor * 9^2)
LEG_VISCOUS_FRICTION_NMS_RAD = 0.05        # RS04 planetary gearbox viscous drag (Nm*s/rad)
WHEEL_NOMINAL_EFFORT_LIMIT_NM = 17.0       # RoboStride RS02 peak torque limit (23 Apk, MIT T_MAX=17 Nm)
WHEEL_SATURATION_EFFORT_NM = 24.0          # RS02 48V linear DC-motor stall intercept (17 Nm peak, ~6.4 Nm @ 300 rpm)
WHEEL_NO_LOAD_VELOCITY_RAD_S = 42.93       # RS02 48V true no-load speed (410 rpm = 42.93 rad/s; MIT V_MAX cap 44.0)
WHEEL_ROTOR_ARMATURE_KG_M2 = 0.003         # RS02 reflected rotor inertia (J_rotor * 7.75^2)
WHEEL_VISCOUS_FRICTION_NMS_RAD = 0.01      # RS02 planetary gearbox viscous drag (Nm*s/rad)
LEG_JOINT_FRICTION_RANGE_NM = (0.0, 1.5)   # RS04 planetary gearbox Coulomb dry friction (dof_frictionloss, Nm)
WHEEL_JOINT_FRICTION_RANGE_NM = (0.0, 0.30)  # RS02 planetary gearbox Coulomb dry friction (dof_frictionloss, Nm)
PUSH_VEL_RANGE_MPS = 0.8                   # Stronger linear push recovery (+-0.8 m/s)
PUSH_ANG_RANGE_RAD_S = 0.9                 # Stronger angular impulse recovery (+-0.9 rad/s)
STAIR_SHOVE_INTERVAL_S = (3.5, 6.0)        # Targeted stair shove / riser-snag external disturbance cadence (s)
STAIR_SHOVE_DOWN_PROB = 0.56               # v0.0.19l: Reinforced C8_02 multi-phase downhill shove density (5-6/6 phase survival)
STAIR_SHOVE_UP_PROB = 0.28                 # v0.0.20b: Restored 19n-class uphill shove density keeping L6-L9 stairs_up climbing smoothly
SLOPE_PARKING_PROB = 0.28                  # v0.0.20c: Balanced 28% mid-slope parking keeping 0.03-0.15 m 22-deg holds with low standstill drag
ACTION_DELAY_MAX_STEPS = 2                 # 0..40 ms motor CAN TX / execution latency @ 50 Hz
ACTION_PACKET_DROP_PROB = 0.0              # Disabled (4% drops in 14b inflated 2.0 m/s flat heat 1293->2088 & slowed stairs)
MOTOR_ZERO_OFFSET_RANGE_RAD = (-0.025, 0.025)  # Per-episode +-0.025 rad (~1.4 deg) physically consistent encoder calibration offset
OBS_DELAY_MAX_STEPS = 1                    # 0..20 ms proprioception / IMU feedback delay @ 50 Hz
IMU_TILT_BIAS_RAD = 0.04                   # Per-episode +-2.3 deg IMU mounting bias on projected_gravity_b
IMU_GRAVITY_LPF_MAX_MS = 15.0              # Gentle 0..15 ms AHRS gravity LPF lag protecting phase margin without bloating high-speed flat heat
GYRO_NOISE_XYZ_RAD_S = (0.10, 0.10, 0.04)  # Realistic 50 Hz IMU gyro white noise (low wz noise lets blind Student cancel +0.15 rad/s stair yaw kick)
GYRO_BIAS_RAD_S = 0.015                    # Per-episode +-0.86 deg/s gyro turn-on zero-bias drift
SOLVER_NJMAX = 512                         # Headroom for multi-link sharp-stair Newton contacts (was 300)

# Aggressive braking / reversal / fast-launch command sampling (v0.0.3)
AGGRESSIVE_BURST_PROB = 0.35               # Fraction of non-stair transitions using hard braking/reversal/launch bursts
AGGRESSIVE_BURST_MIN_S = 1.2               # Fast hold window (s) so policy experiences frequent transient jerks
AGGRESSIVE_BURST_MAX_S = 2.5
AGGRESSIVE_BURST_MIN_SPEED_ITER = 15000.0  # Enabled after initial high-speed curriculum matures (active on m5000+ warmstart)
PURE_YAW_SPIN_PROB = 0.35                  # Balanced stationary yaw-spin share preserving snappy 20-60 ms pure-yaw without diluting stairs/crossfall
PURE_YAW_SPIN_MIN_RAD_S = 0.25
PURE_YAW_SPIN_MAX_RAD_S = 2.4              # Puts +-2.0 rad/s squarely inside training distribution instead of on boundary edge
STANDSTILL_TO_YAW_SNAP_PROB = 0.35         # Direct (0,0,0) -> (0,0,+-wz) step-snap chance on burst terrains (leaves room for sprint step launches)
STANDSTILL_TO_YAW_SNAP_MIN_RAD_S = 0.22     # v0.0.19u: Covers gentle 0.22-0.72 rad/s standstill pure-yaw starts (kills 0.3-0.6 deadzone!)
STANDSTILL_TO_YAW_SNAP_MAX_RAD_S = 2.4     # Covers +-2.0..+-2.4 rad/s standstill pure-yaw snaps cleanly
STANDSTILL_TO_SPRINT_SNAP_PROB = 0.55      # v0.0.19t: Dense direct (0,0,0) -> (-2.5..+3.8,0,0) bidirectional flat step-launch snap
STANDSTILL_TO_SPRINT_MIN_MPS = 0.50   # v0.0.19h: Full [0.5, 3.8] m/s 3-band flat start coverage (cures 0->1.8..2.5 gap aliasing!)
STANDSTILL_TO_SPRINT_MAX_MPS = 3.8
STANDSTILL_TO_STRAFE_SNAP_PROB = 0.28      # Direct (0,0,0) -> (0,+-0.30..1.00,0) flat standstill-to-strafe snap eliminating |vy|>0.6 in-place twitch
STANDSTILL_TO_STRAFE_MIN_MPS = 0.30
STANDSTILL_TO_STRAFE_MAX_MPS = 1.00
STANDSTILL_TO_ARC_SNAP_PROB = 0.30         # Direct (0,0,0) -> (1.0..2.0, 0, +-0.40..1.00) flat standstill-to-fast-arc snap breaking nav launch lock
FLAT_LOW_SPEED_BAND_PROB = 0.08            # v0.0.19u: 8% flat straight [0.25, 1.15] m/s
FLAT_LOW_SPEED_RANGE_MPS = (0.25, 1.15)    # Exact overlap band with stair commands
FLAT_OMNI_STRAFE_PROB = 0.12               # v0.0.19u: 12% flat omni strafe/diagonals
FLAT_PURE_YAW_BAND_PROB = 0.16             # v0.0.19u: 16% 3-band flat pure-yaw spectrum (40% slow 0.22-0.72, 30% mid, 30% fast)
FLAT_HIGH_SPEED_STRAIGHT_PROB = 0.32       # v0.0.19u: 32% pure straight flat high speed (55% [2.85,3.8] + 20% [1.5,2.85] + 25% [-2.5,-1.6])
FLAT_ARC_TURN_PROB = 0.20                  # v0.0.19u: 20% dedicated bidirectional flat arc turns
FLAT_ACCEL_DECEL_STEP_PROB = 0.24          # v0.0.19h: 24% straight moving flat resamples practice clean stop / mid-speed step / gentle reversal
OMNI_TO_STOP_SNAP_PROB = 0.24              # 24% of flat resamples from active lateral/pure-yaw snap directly to (0,0,0) for velvet zero-jolt stops
FLAT_LONG_STANDSTILL_PROB = 0.45           # Extend 45% of flat standstill holds to 6.5-10.5 s exposing late t>6.5 s +20 kg creep/buckling
FLAT_LONG_STANDSTILL_FRESH_PROB = 0.08     # 8% of flat non-burst moving resamples snap directly to pure (0,0,0) for 6.5-10.5 s long hold
FLAT_LONG_STANDSTILL_MIN_S = 6.5           # Covers delayed t=6.5-9.5 s straight-leg relaxation oscillation onset cleanly inside training
FLAT_LONG_STANDSTILL_MAX_S = 18.0          # Upper long-standstill hold window (s) covering full 20 s eval (0 on stairs/slopes)
STAIR_MID_STOP_PROB = 0.12                 # Legacy mid-stair stop-and-go probability retained for CLI/unit compatibility
STAIR_MID_STOP_MIN_S = 1.5
STAIR_MID_STOP_MAX_S = 2.5
STAIR_MANEUVER_PROB = 0.40                 # Balanced mid-flight stair maneuver share preserving 16/16 spot & moving stair turns and crisp tracking
STAIR_MANEUVER_APPROACH_MIN_S = 2.2        # Mid-flight approach window placing all 4 wheels cleanly on steps 3-7 before turning/stopping
STAIR_MANEUVER_APPROACH_MAX_S = 4.2
STAIR_MANEUVER_HOLD_MIN_S = 1.8            # Duration of each mid-stair e-stop, reversal, or moving curve/S-turn segment
STAIR_MANEUVER_HOLD_MAX_S = 3.6
STAIR_MANEUVER_YAW_HOLD_MIN_S = 3.2        # Full multi-step hold window for 150-240 deg mid-stair spot-yaw turnarounds
STAIR_MANEUVER_YAW_HOLD_MAX_S = 5.4
STAIR_MANEUVER_CORRIDOR_REV_MIN_X_M = 1.8  # Min +X climb distance on corridor stairs before allowing -vx reversal (prevents backing into rear cliff wall)
STAIR_MANEUVER_CORRIDOR_REV_MAX_S = 1.6    # Max reversal duration on corridor stairs so robot reverses cleanly on steps without hitting back border
STAIR_MANEUVER_PROMOTE_PROGRESS_RATIO = 0.65  # Curriculum promotion threshold when a mid-stair stop/reversal prevented net origin displacement
STAIR_SLOW_CREEP_PROB = 0.08               # Share of steady stair starts sampling slow 0.12-0.25 m/s creep traversal
STAIR_SLOW_CREEP_RANGE_MPS = (0.12, 0.25)  # Slow stair creep command band eliminating 0.15 m/s climb stall
STAIR_STRAIGHT_CMD_PROB = 0.58             # Balanced 58% straight + 42% active steering on stairs (laser-straight climbs + full 16/16 turns)
STAIR_LATERAL_DIAGONAL_PROB = 0.18         # v0.0.19k Plan A+: 20% dedicated diagonal climb (vx+vy) & mid-stair pure-lateral strafe (vy) sampling
STAIR_LATERAL_HOLD_MIN_S = 2.2             # Multi-step lateral/diagonal hold duration on stairs
STAIR_LATERAL_HOLD_MAX_S = 4.2

# Braking, anti-flip, anti-stall stair climb/descent, & gentle air-spin hygiene (v0.0.17a)
BRAKING_PITCH_ROLL_RATE_L2_WEIGHT = -1.60  # v0.0.19h: High-authority flat-only transient pitch/roll damping crushing start/stop body rock (0 on stairs/slopes/shoves)
WHEEL_SLIP_L2_WEIGHT = -0.12               # Restored v0.0.5 baseline; real MJWarp friction drives slip control naturally
WHEEL_SLIP_DEADBAND_MPS = 0.25             # Preserves natural step-up micro-slip allowance while curbing burnouts
WHEEL_SLIP_SCREE_DEADBAND_MPS = 0.65       # Wider micro-slip allowance on wet 28-deg scree & boulder fields so rear wheels use full traction
WHEEL_SLIP_TURN_DEADBAND_MPS = 0.55        # Skid-steer turning deadband on active yaw commands (|cmd_wz|>=0.20) freeing differential cornering without touching straight cruise
WHEEL_SLIP_STAIRS_UP_DEADBAND_MPS = 0.40   # v0.0.19t: Free normal step-climb slip up to 0.40 m/s on stairs_up
WHEEL_SLIP_STAIRS_UP_SCALE = 1.5           # v0.0.20b: Gentle 1.5x (was 6.0x killer!) restoring vertical-riser traction on 17-24 cm stairs
AIRBORNE_WHEEL_SPIN_STAIRS_UP_CAP_MPS = 2.40  # v0.0.20b: Caps 36 rad/s runaway without choking 1.5-2.4 m/s fast climbs
STAIR_SPEED_RAMP_START_ITER = 35           # v0.0.20d: Hold L6-L9 stairs at 20c_m501 native [-1.20,+1.40] m/s during 30-iter Critic warmup
STAIR_SPEED_RAMP_END_ITER = 385            # v0.0.20d: Ramp stair bounds [-1.20,+1.40] -> [-2.50,+2.50] over 350 iters (1115 full iters @ 2.50 on L6-L9!)
STAIR_SPEED_RAMP_START_MPS = 1.40          # v0.0.20d: In-distribution forward stair cap for 20c_m501 (UP17/UP24 +1.5 already PASS)
STAIR_SPEED_RAMP_REV_START_MPS = 1.20      # v0.0.20d: In-distribution backward stair cap for 20c_m501 (UP17/UP24 -1.5 already PASS)
STAIRS_UP_BACKWARD_RAMP_START_ITER = 35    # v0.0.20d: Ramp long/wide_stairs_up backward spawn 0% -> 40% right after Critic warmup
STAIRS_UP_BACKWARD_RAMP_END_ITER = 235     # v0.0.20d: Reach full 40% backward corridor spawn by iter 235
AIRBORNE_WHEEL_SPIN_L2_WEIGHT = -0.10      # Balanced airborne wheel free-spin brake trimming 25+ rad/s runaway without inducing timid step lifts
AIRBORNE_WHEEL_SPIN_MARGIN_MPS = 0.40      # Clean headroom above |cmd_xy| + 0.35*|wz| so normal step swing pays zero penalty
AIRBORNE_WHEEL_SPIN_YAW_LEVER_M = 0.35     # Effective wheel track half-lever (m) for yaw-spin rim speed allowance
AIRBORNE_WHEEL_SPIN_MAX_PENALTY = 16.0     # Per-env cap on airborne wheel spin squared excess
STAIR_MISSTEP_GUARD_WEIGHT = -1.2          # Anti-misstep guard on stairs: blocks >=3-wheel jumps, >0.34 s prolonged hover, and 0011 double-front-air belly slams
STAIR_MISSTEP_MAX_AIR_TIME_S = 0.34        # Free normal 0.12-0.34 s step clearance; penalizes 0.50-0.70 s mid-air wheel dangling ("踩空悬脚")
STAIR_MISSTEP_AIR_TIME_SCALE_S = 0.15      # Normalized excess scale for single-wheel prolonged air hover
STAIR_MISSTEP_FRONT_PAIR_PENALTY = 0.60    # Penalty when BOTH front wheels (FR & FL) go airborne together on stairs_up (0 cost on diagonal 1001/0110)
STAIR_MISSTEP_DOWN_PAIR_PENALTY = 0.80     # Crisp anti-bunny-hop guard on straight stairs_down cutting double-rear air hops cleanly (exempt on turns/shoves)
STAIR_MISSTEP_MAX_PENALTY = 8.0            # Per-env cap on stair misstep guard penalty
STAIRS_DOWN_ALT_STEP_WEIGHT = 1.10         # Reinforced alternating rear/front stepping cadence on straight stairs_down (smooth 3-4 wheel planted descent)
STAIRS_DOWN_ALT_MIN_AIR_S = 0.06           # Minimum clean single-wheel swing duration (60 ms) for alternating step credit
STAIRS_DOWN_ALT_MAX_AIR_S = 0.34           # Maximum swing duration (340 ms; no reward for prolonged air dangling)
STAIRS_DOWN_ALT_PAIR_AIR_COOLDOWN_STEPS = 8  # 160 ms cooldown after 1100/0011 pair-air closing 1-tick staggered bunny-hop exploit
STAIRS_DOWN_ALT_MIN_DZ_M = 0.04            # Minimum |z_R - z_L| peak wheel separation (4 cm) blocking 20 ms same-tread edge micro-stagger cheat
STAIRS_DOWN_ALT_TARGET_DZ_M = 0.12         # Full credit at >=12 cm vertical 2-tread separation (true one-step-ahead alternating descent)
STAIRS_DOWN_ALT_MAX_ROLL_DEG = 3.0         # Full credit <=3.0 deg roll (decays to 0 at 6.0 deg; closes 5 deg sideways roll-cheat)
STAIR_STANDSTILL_HOLD_WEIGHT = -1.5        # Mid-stair e-stop hold: stops continuous +0.08 m/s uphill creep & 2 s wheel hover after 0.45 s settle grace
STAIR_STANDSTILL_VEL_SCALE_MPS = 0.10      # Tight anti-creep velocity scale on stair standstill (0.08 m/s -> 0.64, 0.00 m/s -> 0.0)
SLOPE_STANDSTILL_VEL_SCALE_MPS = 0.028     # v0.0.19m: 4x sharper sub-cm/s slope parking velocity scale killing +-2.7 cm/s uphill/downhill creep
STAIR_STANDSTILL_AIR_WHEEL_WEIGHT = 0.80   # Stronger per-wheel hover penalty after 0.45 s settle grace so all 4 wheels plant solidly on 17/24 cm steps
STAIR_STANDSTILL_LEG_VEL_WEIGHT = 0.015    # Gentle leg-chatter damping on stair standstill (zero during movement/turns)
STAIR_STANDSTILL_GRACE_S = 0.45            # Free post-e-stop braking & single stabilizing step grace on steep stairs
STAIR_STANDSTILL_MAX_PENALTY = 6.0         # Per-env cap on stair standstill hold penalty
STAIR_STALL_PENALTY_WEIGHT = -4.2          # Strong anti-freeze guard un-freezing dn17_095 & dn24 top edges immediately on 13u warmstart
STAIR_STALL_STAIRS_UP_SCALE = 1.00         # Neutral 1.00x (-4.20 eff; 14o sweet spot without rushing blind Step-1 approaches)
STAIR_STALL_STAIRS_DOWN_SCALE = 1.35       # v0.0.19g_r2: Balanced 1.35x (-5.67 eff) downhill speed drive without value-function shock
STAIR_STALL_SCREE_SCALE = 1.70             # Stronger uphill drive on 28-deg wet scree (-7.14 eff) unlocking +20 kg front/rear wheel torque
STAIR_STALL_SLOPE_UP_SCALE = 1.25          # v0.0.19d: Balanced uphill drive on steep hf_pyramid_slope_inv (-5.25 eff)
STAIR_STALL_BOULDER_LOG_SCALE = 1.75       # v0.0.19o: Stronger anti-stall drive over staggered boulders & logs (seals B05 >6.5 m)
STAIR_STALL_RAMP_DROP_SCALE = 1.15         # v0.0.19o: Eliminates slow-drop (0.55-1.35 m/s) rear-wheel ledge hang on ramp_jump_drop & 40cm short-crest T-obstacles
STAIR_STALL_MAX_TARGET_MPS = 1.18          # v0.0.20a: Harmonized with STAIRS_UP_TRACK_CAP_HIGH_MPS (1.18*0.84=0.99 <= 1.12 m/s, zero conflict!)
STAIRS_UP_TRACK_CAP_LOW_MPS = 1.65         # v0.0.20a: Safe non-wheelie stairs_up reward target cap on L0-L4 (tapers to 1.54 @ L5 17cm)
STAIRS_UP_TRACK_CAP_HIGH_MPS = 1.12        # v0.0.20a: Safe non-wheelie stairs_up reward target cap on L9 24-25cm (Student still sees raw [-2.5,+2.5]!)
STAIRS_UP_WHEELIE_GUARD_WEIGHT = -3.80     # v0.0.20c: Stronger bidirectional stairs_up wheelie guard stopping UP24+1.5 & 1->2.5 backflips
STAIRS_UP_WHEELIE_PITCH_DEG = 34.0         # v0.0.20c: Unconditional nose-up pitch excess threshold on stairs_up
STAIRS_UP_WHEELIE_AIR_PITCH_DEG = 24.0     # v0.0.20c: Early 24-deg nose-up guard when both leading wheels go airborne on stairs_up
STAIRS_UP_WHEELIE_MAX_PENALTY = 12.0       # v0.0.20c: Unsaturated per-env cap on bidirectional stairs_up wheelie guard
STAIR_RISER_SNAG_RECOVERY_WEIGHT = 2.40    # v0.0.20d: Stronger positive Step-1 riser-snag lift recovery breaking UP17/24 2.0-2.5 jams (0 if not stalled!)
STAIRS_UP_BACKWARD_CORRIDOR_PROB = 0.40    # v0.0.20a: 40% backward (yaw=pi, -vx) spawning on long_stairs_up & wide_stairs_up
WHEEL_TORQUE_SLOPE_STAND_SCALE = 0.0       # v0.0.20a: Exempt static slope-holding wheel torque (4.5-6.4 Nm/wheel @ 22 deg) from wheel_torques_l2
STAIR_STALL_DOWN_MAX_TARGET_MPS = 1.55     # v0.0.19t: Higher downhill anti-stall floor cap unlocking crisp 1.2-2.5 m/s fast stair descents
STAIR_STALL_UP_REVERSE_MAX_DEFICIT = 2.20  # v0.0.19t: Wrong-sign backward-recoil guard strictly on stairs_up forward cmds
SLOPE_STALL_MAX_TARGET_MPS = 1.50          # v0.0.19p: Anti-stall floor cap on slopes/boulders/curbs/drops under uncapped 3.0 m/s commands
CURRICULUM_STALL_SPEED_CAP_MPS = 1.50      # v0.0.19p: Prevents false L9->L1 stall demotion when climbing 24 cm stairs safely at 1.1-1.6 m/s under 3.0 m/s cmd (falls still demote!)
NON_CORRIDOR_TILE_EXIT_MARGIN_M = 0.40     # v0.0.20d: Exit center-spawned non-flat 8m tiles cleanly at 3.60 m (time_out=True) before crossing 4.00 m seam into neighbor cliff!
FLAT_TILE_EXIT_PROBE_MARGIN_M = 0.50       # v0.0.20d: Keep full 80x32 m continuous flat runway (10-60 m sprints) and exit 50 cm before column-4 stairs or 1 m outer border wall!
NON_CORRIDOR_PROMOTE_MARGIN_M = 0.60       # v0.0.20d: Geometrically consistent non-corridor promotion threshold (3.40 m < 3.50/3.60 m clean exit; clears all 8 pyramid stairs 1.10-3.50 m!)
CURRICULUM_HIGHSPEED_DEMOTE_EXEMPT_MPS = 1.25  # v0.0.20d: Exempt exploratory >1.25 m/s non-flat crashes from curriculum move_down (full RL penalty + normal <=1.25 grading kept; stops L6->L1 starvation!)
STAIR_STALL_SLOPE_PROGRESS_RATIO = 0.72    # Zero slope stall penalty once climbing >=72% of commanded speed
STAIR_STALL_MIN_CMD_MPS = 0.10             # Covers slow 0.15 m/s stair creep while keeping standing/e-stop strictly exempt
STAIR_STALL_TARGET_PROGRESS_RATIO = 0.84   # v0.0.19g_r2: Realistic 84% stair tracking floor (clears wet tiles while driving downhill >=80-85%)
STAIR_STALL_RETREAT_MAX_DEFICIT = 1.35     # Monotonic wrong-sign retreat guard (1.82x vs freeze 1.0x) killing -2.1 m/s recoil without reckless lunges
STAIR_STALL_LATERAL_MIN_VY_MPS = 0.20      # v0.0.19i Plan A: Min |cmd_vy| activating dedicated stair lateral-axis stall guard (0 on straight stairs)
STAIR_STALL_LATERAL_TARGET_RATIO = 0.72    # v0.0.19i Plan A: Target lateral tracking floor (72% |cmd_vy|) closing diagonal straight-climb loophole
STAIR_STALL_LATERAL_SCALE = 1.45           # v0.0.19k Plan A+: Stronger lateral-axis drive (-6.72 eff) strictly on stairs when |cmd_vy| >= 0.20
YAW_STALL_PENALTY_WEIGHT = -1.5            # Restored 14v sweet spot preserving 54/54 zero-fall C3_04/TURN17/C5_01 (flat +-2.0 gets dedicated flat_high_yaw_scale)
YAW_STALL_MIN_CMD_RAD_S = 0.18             # v0.0.19u: Cleanly covers gentle +-0.20..+-0.65 rad/s micro-turns (0.0 standstill 100% exempt!)
YAW_STALL_MAX_LIN_CMD_MPS = 0.25           # Exempts walking/running turns & stair climbs
YAW_STALL_TARGET_PROGRESS_RATIO = 0.75     # v0.0.19u: Requires >=75% commanded yaw rate on flat pure yaw (kills 0.3-0.6 deadzone & hip-wiggle!)
YAW_STALL_FLAT_PURE_SCALE = 5.00           # v0.0.20d: 5.0x (-7.50 eff) flat/slope pure-yaw anti-stall lifting +-0.30 rad/s from 30-65% -> 90%+
YAW_STALL_FLAT_PURE_WHEEL_DIFF_WEIGHT = 1.85  # v0.0.20d: Crisp differential wheel bootstrap on stalled micro-yaw (0 once >=75% tracked!)
YAW_STALL_FLAT_PURE_WHEEL_DIFF_MIN_RAD_S = 7.00  # v0.0.20d: Static-friction-breaking min wheel diff at +-0.25..0.35 rad/s pure yaw
YAW_STALL_FLAT_PURE_WHEEL_DIFF_GAIN = 6.80       # v0.0.20b: Pure-yaw wheel differential gain (rad/s per rad/s of |cmd_wz|)
YAW_STALL_FLAT_HIGH_YAW_SCALE = 5.00       # v0.0.20d: Matched 5.0x authority across full +-0.20..+-3.0 pure yaw spectrum
YAW_STALL_STAIR_SCALE = 2.5                # Strong 2.5x (-3.75) stair spot-yaw unlock breaking mid-stair riser freeze
YAW_STALL_STAIR_PROGRESS_RATIO = 0.65      # Require >=65% commanded yaw rate on stairs (blocks 4-wheel scrubbing trap on gentle 0.5-0.6 rad/s & 24 cm turns)
YAW_STALL_STAIR_MOVING_SCALE = 1.5         # 1.5x (-2.25) stair moving-turn stall guard breaking the 5-14% moving-stair-turn lock (0 on flat)
YAW_STALL_FLAT_ARC_SCALE = 4.2             # 4.2x (-6.30 eff) flat/slope moving-turn anti-stall breaking vx>=1.0 m/s bidirectional arc-turn lock (0 once >=68% tracked)
YAW_STALL_FLAT_ARC_PROGRESS_RATIO = 0.68   # Zero flat arc-turn stall penalty once spinning >=68% of commanded yaw rate in right sign
YAW_STALL_FLAT_ARC_MAX_DEFICIT = 1.50      # Eliminates zero-gradient saturation at act_wz<=0 (breaks wrong-sign wR-wL=-0.14 straight-lock basin)
YAW_STALL_FLAT_ARC_WHEEL_DIFF_WEIGHT = 1.60  # Zero-lag direct wheel-differential bootstrap strictly when stalled on flat arc turns (0 once >=68% tracked)
YAW_STALL_FLAT_ARC_WHEEL_DIFF_GAIN = 6.50  # Kinematic+scrub wheel speed differential target (rad/s per rad/s of |cmd_wz|, clamped [1.5, 12.0])
FLAT_VEL_STALL_PENALTY_WEIGHT = -2.6       # Stronger flat sprint (>1.0s grace) & omni strafe (>0.20s grace) anti-stall restoring 0->3.0 step sprint; 0 on stairs/standing/C5_01!
FLAT_VEL_STALL_MIN_VY_MPS = 0.25           # Covers pure lateral +-0.3..1.0 & 4-quadrant diagonals (0 on straight flat cruise)
FLAT_VEL_STALL_VY_PROGRESS_RATIO = 0.72    # Zero lateral stall penalty once |vy| reaches >=72% in right sign (lifts vy=+-1.0 from 86% -> 95%+)
FLAT_VEL_STALL_MIN_VX_MPS = 1.50           # High-speed flat sprint anti-sandbagging threshold (exempts C5_01 slick tile <=1.0 m/s!)
FLAT_VEL_STALL_VX_PROGRESS_RATIO = 0.88    # v0.0.19t: Load-aware flat floor (0.88 @ 0kg, 0.83 @ +20kg -> exact 1.00x tracking for -2.5..+3.8 m/s with ZERO overshoot!)
FLAT_VEL_STALL_VX_GRACE_S = 0.45           # v0.0.19t: Crisp 0.45 s launch grace for bidirectional -2.5..+3.8 m/s sprints
FLAT_VEL_STALL_VX_SCALE = 2.00             # v0.0.20c: Smooth zero-shock flat sprint scale avoiding -70 reward plunge at iter 60-80
FLAT_VEL_STALL_VX_ULTRA_SCALE = 2.60       # v0.0.20c: Balanced >3.05 m/s sprint drive paired with strong wheel boost & positive Mean reward
FLAT_VEL_STALL_VX_WHEEL_BOOST_WEIGHT = 1.60        # v0.0.20c: High-gradient bidirectional wheel-accel bootstrap driving 3.5/3.8 m/s cleanly
FLAT_VEL_STALL_VX_WHEEL_BOOST_MARGIN_RAD_S = 5.5   # v0.0.20c: +5.5 rad/s wheel lead driving 3.5-3.8 m/s cleanly
FLAT_VEL_STALL_MAX_PENALTY = 5.0           # v0.0.20c: Bounded cap preventing iter-60 negative reward shock on 19n warmstart
WHEEL_ACTION_RATE_L2_WEIGHT = -0.005       # Restored v0.0.7b baseline preserving 60-80 ms instant zero-ramp yaw snap
FRESH_TOUCHDOWN_VEL_WEIGHT = -1.45         # Terrain-gated wheel-to-ground impact cushioning (soft on flat/DN, 0.0x on UP & turns!)
FRESH_TOUCHDOWN_VEL_THRESHOLD_MPS = 0.12   # Lowered 0.15->0.12 m/s deadband catching soft-audible tread slaps cleanly
FRESH_TOUCHDOWN_L1_SCALE = 0.30            # Linear excess slope giving live gradient on moderate 0.25-0.80 m/s landing thuds
FRESH_TOUCHDOWN_FLAT_SCALE = 1.25          # 1.25x (-1.81 eff) crisp quiet placement on flat/slopes (pure-yaw trot & curbs)
FRESH_TOUCHDOWN_STAIRS_DOWN_SCALE = 0.55   # v0.0.19g: Relaxed 0.55x (-0.80 eff) stops 0.12 m/s deadband from braking 0.65 m/s stair descent
FRESH_TOUCHDOWN_STAIRS_UP_SCALE = 0.0      # 0.0x completely exempt on stairs_up preserving explosive 24cm climb & wet mu045
FRESH_TOUCHDOWN_STAIR_TURN_SCALE = 0.0     # 0.0x completely exempt during active stair turns preserving 280 deg / 11 deg roll TURN17
AIRBORNE_WHEEL_DESCENT_WEIGHT = -0.35      # Dense pre-touchdown probing descent cap solving blind-Student free-fall slams (cat-paw placement)
AIRBORNE_WHEEL_DESCENT_FLAT_THRESH_MPS = 0.45        # Smooth quiet lowering deadband on flat/slopes (0 cost during 4-wheel rolling)
AIRBORNE_WHEEL_DESCENT_STAIRS_DOWN_THRESH_MPS = 0.88 # Clears brisk 0.65-0.95 m/s stair descent while braking -1.8..-3.0 m/s mid-air plunges
AIRBORNE_WHEEL_DESCENT_L1_SCALE = 0.30     # Linear slope giving live gradient before wheel slams into tread
AIRBORNE_WHEEL_DESCENT_FLAT_SCALE = 1.20   # 1.20x (-0.42 eff) quiet flat/slope swing placement
AIRBORNE_WHEEL_DESCENT_STAIRS_DOWN_SCALE = 0.55      # v0.0.19g: Relaxed 0.55x (-0.19 eff) allows brisk step-down lowering without throttling speed
AIRBORNE_WHEEL_DESCENT_STAIRS_UP_SCALE = 0.0         # 0.0x completely exempt on stairs_up so 24cm climbs keep full explosive lift/plant
AIRBORNE_WHEEL_DESCENT_STAIR_TURN_SCALE = 0.0        # 0.0x completely exempt during active stair turns
AIRBORNE_WHEEL_DESCENT_MAX_PENALTY = 12.0  # Per-env cap preventing fallen-robot value-function spikes
STAIRS_DOWN_SOFT_DESCENT_WEIGHT = -3.0     # Strong stairs_down guard: >=3-wheel air, >560 N slam, plunge/rebound & pitch whip
STAIRS_DOWN_IMPACT_THRESHOLD_N = 560.0     # Safely above 482 N static robot weight (kills 12 deg roll-cheat) while curbing 650-4598 N slams
STAIRS_DOWN_IMPACT_SCALE_N = 300.0         # Normalized excess scale for per-wheel landing impact on stairs_down
STAIRS_DOWN_MAX_VZ_MPS = 0.72              # Clears smooth 0.95 m/s 17cm & 0.65 m/s 24cm steady descent while curbing ballistic plunges & bounces
STAIRS_DOWN_MAX_LEG_VEL_RAD_S = 5.2        # Restored 18d calf-velocity ceiling restoring +20 kg down24 & C8_02 shove bracing (released >33 deg)
STAIRS_DOWN_LEG_VEL_SCALE_RAD_S = 2.5      # Restored 18d damping scale above 5.2 rad/s cushioning RS04 step-down landings (released >33 deg shove pitch)
WHEEL_IMPACT_RATE_WEIGHT = -0.35           # Direct 200 Hz (5 ms substep) positive contact force-jump (dF+/dt) acoustic thud suppressor
WHEEL_IMPACT_RATE_THRESHOLD_N = 210.0      # 42 kN/s deadband: zero cost on flat & normal step transfers, sharply curbs 210-920 kN/s slams
WHEEL_IMPACT_RATE_SCALE_N = 220.0          # Normalized excess scale for substep positive contact force jump (N / 5 ms)
WHEEL_IMPACT_RATE_L1_SCALE = 0.30          # Linear slope ensuring live gradient on moderate 220-450 N/5ms audible slaps
WHEEL_IMPACT_RATE_FLAT_SCALE = 1.15        # 1.15x crisp acoustic softness on flat/slopes
WHEEL_IMPACT_RATE_STAIRS_DOWN_SCALE = 0.65 # v0.0.19g: Relaxed 0.65x (-0.23 eff) trims hard slams without slowing normal 0.65 m/s descent
WHEEL_IMPACT_RATE_STAIRS_UP_SCALE = 0.0    # 0.0x completely exempt on stairs_up preserving 0/10 24cm climb & wet mu045
WHEEL_IMPACT_RATE_STAIR_TURN_SCALE = 0.0   # 0.0x completely exempt during active stair turns preserving 16/16 agility
WHEEL_IMPACT_RATE_MAX_PENALTY = 16.0       # Per-env cap bounding extreme multi-wheel impact impulses
STAIRS_DOWN_EMERGENCY_PITCH_DEG = 30.0     # Attenuates leg-vel, vz, & regen boost above 33 deg nose-dive so C8_02 & 20 kg down24 catches roll under CG cleanly
STAIRS_DOWN_ENDO_FLIP_TILT_DEG = 68.0      # Early downhill endo-flip termination matching MuJoCo 70 deg tilt limit with 2 deg safety margin
STAIRS_DOWN_ENDO_BRAKE_MIN_WHEEL_RAD_S = 6.5  # Active forward front-wheel catch speed during downhill nose-dive (proven counterfactual >=+5 rad/s -> 51 deg survival)
STAIRS_DOWN_ENDO_BRAKE_MAX_PENALTY = 20.0  # Unclipped anti-endo front-wheel catch headroom overpowering track_lin_vel during C8_02 shoves
STAIRS_DOWN_SOFT_DESCENT_MAX_PENALTY = 12.0
STAIR_STRAIGHT_COURSE_WEIGHT = -1.55       # Restored 14o straight-course authority locking straight stairs without over-stiffening climbs (0 on turns)
STAIR_STRAIGHT_YAW_DEADBAND_RAD = 0.008    # +-0.46 deg heading deadband keeping 25-step & wide stairs dead-straight without step jitter noise
STAIR_STRAIGHT_ROLL_DEADBAND = 0.022       # v0.0.19f: +-1.26 deg g_y deadband curbing upstairs roll wobble (0 on oblique/turns)
STAIR_STRAIGHT_ROLL_L1_WEIGHT = 4.75       # Balanced midpoint trimming UP24 roll <=3.0 deg & keeping wet mu045=9-10/10 without stiffening C8_04 snag
STAIR_STRAIGHT_ROLL_WEIGHT = 48.0          # Balanced level-chassis roll quadratic on square stairs_up (0 effect on oblique/turning)
STAIR_STRAIGHT_DOWN_ROLL_DEADBAND = 0.028  # v0.0.19f: +-1.6 deg g_y deadband tightening downhill roll poise (0 on oblique/turns/shove)
STAIR_STRAIGHT_DOWN_ROLL_L1_WEIGHT = 4.0   # Balanced linear restoring slope curbing downhill roll (released >40 deg shove)
STAIR_STRAIGHT_DOWN_ROLL_WEIGHT = 45.0     # Crisp quadratic wall above +-2.3 deg on square stairs_down (0 on oblique/turns/shove)
STAIR_STRAIGHT_YAW_L1_WEIGHT = 2.5         # Smooth non-zero restoring slope down to 0.46 deg (kills +6 deg attractor without over-penalizing stairs_down)
STAIR_STRAIGHT_YAW_WEIGHT = 18.0           # Strong cumulative heading-error quadratic crushing sustained wide/long-stair drift
STAIR_STRAIGHT_VY_DEADBAND_MPS = 0.015     # +-1.5 cm/s free lateral sway band so normal gait stays free while steady -0.05 m/s crabbing pays L1+L2
STAIR_STRAIGHT_VY_L1_WEIGHT = 1.8          # Non-zero L1 slope killing steady -0.05 m/s straight-stair sideways crabbing (0 effect on turns)
STAIR_STRAIGHT_VY_WEIGHT = 10.0            # Tightened course-perpendicular velocity quadratic suppressing lateral drift on straight stairs
STAIR_STRAIGHT_WZ_DEADBAND_RAD_S = 0.15    # +-0.15 rad/s free band so brisk alternating stair steps pay zero penalty while yaw kicks are damped
STAIR_STRAIGHT_WZ_WEIGHT = 1.5             # Excess yaw-rate damping above +-0.15 rad/s deadband
STAIR_STRAIGHT_DOWN_SCALE = 0.70           # Crisp straight-course alignment on stairs_down while keeping descent fluid
FLAT_STRAIGHT_COURSE_SCALE = 1.75          # Tighter flat straight-line heading lock (-2.71 eff) eliminating -2.5 deg left yaw drift
SCREE_STRAIGHT_COURSE_SCALE = 0.65         # Straight-line tracking on 28-deg scree corridors curbing -0.44 m lateral drift
STAIR_STRAIGHT_MAX_PENALTY = 5.0
STAIR_STRAIGHT_ALIGN_BONUS_WEIGHT = 0.85   # Restored 14o positive speed x straightness reward locking straight 24cm climbs cleanly
STAIR_STRAIGHT_ALIGN_YAW_STD_RAD = 0.042   # 2.4 deg Gaussian width so +5.8 deg crooked loses 99.7% of the alignment bonus while smooth 1 deg climbs score high
STAIR_NORMAL_REALIGN_PROB = 0.0            # Disabled blind cardinal auto-squaring that counter-steered operator stair turns (FL+13.1 > FR+6.0 lock)
STAIR_RISER_IMPACT_THRESHOLD_N = 300.0     # Free <=300 N brisk climbing touches while actively trimming 600-2000 N riser slams
STAIR_RISER_IMPACT_SCALE_N = 250.0         # Smooth quadratic excess scale curbing heavy riser ramming on long/wide stairs
STAIR_RISER_IMPACT_WEIGHT = -0.25          # Balanced riser anti-slam discipline without inducing airborne hover-dodging or Step-1 belly slams
STAIR_RISER_IMPACT_MAX_PENALTY = 8.0
HIP_TORQUE_DEADBAND_NM = 10.5              # Load-scaled (14.8 Nm @ +20 kg): clears upright holding torque while preventing late-run flat hip-clamping heat rebound
HIP_TORQUE_DEADBAND_WEIGHT = -2.0e-3       # Balanced hip clamping guard above 10.5 Nm deadband (holds 2.0 m/s flat heat near m501 ~1500)
HIP_TORQUE_FLAT_SCALE = 3.20               # 3.20x flat-only anti-pinch locking low hip clamping heat without widening wheel track
HIP_TORQUE_TRANSIENT_SCALE = 0.25          # Relaxes smooth-terrain hip clamping penalty to 0.25x during 1.5 s step-launch transients (0 steady heat cost)
HIP_TORQUE_NON_SMOOTH_SCALE = 0.25         # Gentle 0.25x straight-stair hip anti-pinch above 15.5 Nm eliminating static inward tire clamping
HIP_TORQUE_NON_SMOOTH_DEADBAND_NM = 15.5   # Clears normal <=15.5 Nm stair lateral bracing while trimming heavy static inward tire clamping
HIP_TORQUE_DEADBAND_MAX_PENALTY = 5000.0   # Per-env cap bounding extreme collision torque spikes
FLAT_LEG_TORQUE_STRAIGHT_SCALE = 4.0       # 4.0x thigh/calf torque L2 strictly on steady straight flat cruise locking flat heat <1050/1350/1550
FLAT_LEG_TORQUE_YAW_STD = 0.20             # Relaxes 4x straight leg-torque penalty cleanly during moving turns (100% unchanged at wz==0)
FLAT_STEADY_VEL_ERR_STD = 0.0              # Disabled (vel_gate let policy sandbag vx30 to 54-75% to dodge 4x torque/wheel-fight; transient_timer protects launches)
FLAT_WHEEL_TORQUE_FIGHT_WEIGHT = -0.040    # v0.0.19l: Strong moving accel/brake wheel sync while keeping decoupled standstill holding torque
FLAT_WHEEL_TORQUE_FIGHT_YAW_STD = 0.08     # Tight yaw gate killing differential-torque fight penalty cleanly by |cmd_wz|>=0.15 (eliminates -2.40 steering killer!)
FLAT_WHEEL_TORQUE_FIGHT_TRANSIENT_MIN_GATE = 0.55  # v0.0.19k: Stronger 4-wheel torque sync during straight flat accel/braking (0 on turns/stairs)
FLAT_WHEEL_TORQUE_STAND_FIGHT_SCALE = 7.5  # v0.0.19l: Decoupled from -0.040 moving weight (eff -0.30, matches 19i standstill without starving +20kg hold)
FLAT_WHEEL_TORQUE_STAND_MEAN_SCALE = 6.0   # v0.0.19m: Gentle standstill DC guard leaving +20 kg static holding trim 100% unstarved
FLAT_WHEEL_TORQUE_STAND_MEAN_HUBER_SCALE = 10.0   # v0.0.19m: Gentle Huber DC guard (eff -0.24) paired with sharp anchor & micro-creep lock
FLAT_WHEEL_TORQUE_STAND_MEAN_EPS_NM = 0.025      # Smooth C-inf corner (Nm) letting gentle passive kd holding torque stabilize +20 kg cleanly
FRESH_JOINT_POWER_WEIGHT = -5.0e-5         # Gentle real-motor power discipline trimming negative fighting work without hurting climb
FRESH_JOINT_NEG_POWER_SCALE = 1.5          # 1.5x penalty on dissipative/fighting negative work while preserving climbing lift
REGEN_BUS_POWER_THRESHOLD_W = 220.0        # Free <=220 W normal bus regen; sharply curbs 500-4500 W landing/shove/e-stop bus slams
REGEN_BUS_POWER_SCALE_W = 150.0            # Tight total bus regen excess scale
REGEN_JOINT_POWER_THRESHOLD_W = 90.0       # Free <=90 W single-motor regen; curbs 250-2600 W calf/wheel back-EMF spikes
REGEN_JOINT_POWER_SCALE_W = 70.0           # Balanced per-joint regen excess scale curbing single-calf landing snaps without inducing stairs_down stall
REGEN_STAIRS_DOWN_BUS_THRESHOLD_W = 350.0  # v0.0.19g: Clears 49-69 kg 0.65-0.85 m/s downhill gravity power smoothly
REGEN_STAIRS_DOWN_JOINT_THRESHOLD_W = 125.0 # v0.0.19g: Clears brisk downhill knee braking spikes
REGEN_STAIRS_DOWN_OVP_THRESHOLD_W = 780.0  # v0.0.19g: Realistic stairs_down brief step-landing OVP ceiling (flat/curb OVP stays 480 W!)
REGEN_POWER_BARRIER_WEIGHT = -1.95         # v0.0.19l: Restored 19i sweet spot globally (stairs/boulders/pushes); flat governed by 200Hz substep-peak OVP!
REGEN_POWER_BARRIER_LINEAR_KNEE = 1.0      # Quadratic for x <= 1, continuous linear slope 2*x-1 above
REGEN_POWER_BARRIER_MAX_PENALTY = 140.0    # High cap preserving live gradient past 2000 W single-joint / 3500+ W bus slams
REGEN_STAIRS_DOWN_TRANSIENT_SCALE = 1.00   # v0.0.19k: Flat braking governed cleanly by dedicated REGEN_FLAT_* thresholds without double-scaling
REGEN_STAIRS_DOWN_TERRAIN_SCALE = 0.85     # v0.0.19g: Balanced 0.85x on stairs_down terrain so brisk 0.65 m/s descent is not speed-throttled
REGEN_STAIR_TURN_SCALE = 0.45              # Extra compliance headroom strictly during active stair turns (|cmd_wz|>=0.25) unlocking 16/16 zero-fall turns
REGEN_OVP_BUS_THRESHOLD_W = 480.0          # Tighter C1 48V OVP peak clipper: trims >440 W bus slams while leaving normal descent absorption free
REGEN_OVP_BUS_SCALE_W = 130.0              # Normalized excess scale above 560 W OVP rail
REGEN_OVP_BUS_WEIGHT = 1.8                 # Gentle multiplier on C1 OVP excess above 560 W (relaxed by stair_turn_scale during turns)
# v0.0.19d: Downhill braking regen headroom strictly on non-flat SLOPE_TERRAINS (0% stair/flat change; NO blind-student wheel-brake conflict!)
REGEN_SLOPE_BUS_THRESHOLD_W = 420.0
REGEN_SLOPE_JOINT_THRESHOLD_W = 165.0
REGEN_SLOPE_OVP_THRESHOLD_W = 680.0
# v0.0.19k: Tight local-flat regen ceiling suppressing accel/decel/E-stop DC-bus spikes (stairs_down 350/780W & slopes 420/680W untouched!)
REGEN_FLAT_BUS_THRESHOLD_W = 165.0         # v0.0.19m: 200Hz substep-peak flat bus threshold (cuts 500-650W E-stop without 3.0 m/s throttling!)
REGEN_FLAT_BUS_SCALE_W = 100.0             # Balanced normalized excess scale preserving full 3.0 m/s sprint
REGEN_FLAT_JOINT_THRESHOLD_W = 65.0        # Free <=60 W per-wheel/leg substep peak (clears 3.0 m/s trim, curbs 170-230W spikes)
REGEN_FLAT_JOINT_SCALE_W = 50.0            # Balanced per-joint regen scale on flat
REGEN_FLAT_OVP_THRESHOLD_W = 280.0         # v0.0.19m: Balanced 280 W flat OVP ceiling (curbs 500-650W spikes without 3.0 m/s terror cliff!)
REGEN_FLAT_OVP_SCALE_W = 100.0             # Smooth C1 Huber OVP excess scale
REGEN_FLAT_OVP_WEIGHT = 1.15                # Balanced flat OVP weight eliminating 3.0 -> 1.63 m/s self-throttling
BASE_CONTACT_PYRAMID_THRESHOLD_N = 300.0   # Balanced belly-slam guard stopping 3500+ N hangs while clearing light Newton Step-1 grazes
BASE_CONTACT_NON_PYRAMID_THRESHOLD_N = 340.0  # Balanced non-pyramid belly guard (soft undesired_contacts -2.5 @ 25 N still penalizes rubs)
BASE_CONTACT_UPRIGHT_HOLD_STEPS = 4        # 80 ms sustained contact required when upright (-gz >= 0.70) so blind Step-1 taps don't 1-tick demote; tilted falls still instant 1-tick kill
BASE_CONTACT_UPRIGHT_MIN_GZ = 0.70         # Upright gravity cosine floor (~45.6 deg tilt) separating upright Step-1 bumper taps from fallen crashes
LEG_TORQUE_BARRIER_NM = 85.0               # Unilateral ceiling keeping ~29% RS04 headroom below 120 Nm limit without slowing steep stairs
LEG_TORQUE_BARRIER_SCALE_NM = 20.0         # Normalized excess scale ((105 - 85)/20 = 1.0)
LEG_TORQUE_BARRIER_WEIGHT = -0.15          # Trims 85-120 Nm slick-stair/landing spikes with zero <=85 Nm climb drag
LEG_TORQUE_BARRIER_MAX_PENALTY = 16.0      # Per-env cap preventing fallen-robot value-function spikes
KNEE_COLLAPSE_MIN_CALF_RAD = 1.65          # Safe downhill/braking knee floor (~0.40 m stance; POSE is 1.96 rad / 0.456 m)
KNEE_COLLAPSE_MAX_CALF_RAD = 2.82          # Anti-hyperextension knee ceiling blocking rear-knee inversion past pi (URDF rear limit 6.28 rad)
KNEE_COLLAPSE_PURE_YAW_MIN_CALF_RAD = 1.30 # Unlocks 5-8 cm swing-leg knee flexion during flat pure yaw while still blocking collapse
KNEE_COLLAPSE_LATERAL_MIN_CALF_RAD = 1.30  # Unlocks 5-8 cm swing-leg knee flexion during flat lateral/diagonal strafing (|cmd_vy|>=0.20)
KNEE_COLLAPSE_STAIRS_DOWN_TRAILING_MIN_CALF_RAD = 1.30  # Trailing knee floor unblocking upright upper-tread tuck (~1.45-1.60 rad) under hip while blocking collapse
KNEE_COLLAPSE_STAIRS_DOWN_LEADING_MIN_CALF_RAD = 1.25   # Leading (downhill) axle soft-absorption floor on stairs_down (clears 24 cm step-down cushion)
KNEE_COLLAPSE_STAIRS_DOWN_TRAILING_THIGH_MARGIN_RAD = 0.45  # Generous thigh backup margin (world-frame stair_world_posture_l2 owns exact wheel-under-hip geometry)
KNEE_COLLAPSE_STAIRS_DOWN_SCALE = 0.0      # Disabled normal lower-calf/thigh conflict on stairs_down (deep crash floor below still guards shove landings)
KNEE_COLLAPSE_STAIRS_DOWN_CRASH_MIN_CALF_RAD = 0.80  # 46 deg survival floor on stairs_down (0 on normal >=60 deg steps; blocks C8_02 9 deg belly-tuck!)
KNEE_COLLAPSE_STAIRS_UP_MIN_CALF_RAD = 1.06  # Restored 14k floor preserving 0/10 24cm climb & 8/10 wet mu045 while blocking <1.0 rad crush
KNEE_COLLAPSE_STAIRS_UP_SCALE = 0.25       # Restored 14a 0.25x (-3.75 eff) stairs_up safety floor (exempt on |wz|>=0.25 turns)
KNEE_COLLAPSE_SCREE_MIN_CALF_RAD = 1.40    # Steep scree knee floor clearing 6 cm cobble flexion while blocking crouch collapse
KNEE_COLLAPSE_SCREE_SCALE = 0.45           # 0.45x (-6.75 eff) anti-crouch guard on mountain_scree_slope (exempt on turns)
KNEE_COLLAPSE_STEEP_SLOPE_MIN_CALF_RAD = 1.25  # v0.0.19d: Unlocks 30-42 deg static-stability crouch above 22-36 deg pitch
KNEE_COLLAPSE_GUARD_L2_WEIGHT = -15.0      # Steep unilateral wall below 1.65 rad on flat/slopes (+ anti-hyperextension & stairs_up safety floor)
STAIR_UPRIGHT_PROGRESS_WEIGHT = 6.50       # High-gain positive (speed_progress x upright_score) without negative parking cliff
STAIR_UPRIGHT_PROGRESS_UP_SCALE = 0.42     # Balanced +2.73 positive uphill chest-lift & calf-verticality bonus on straight stairs_up
STAIR_UPRIGHT_TARGET_DOWN_COS = 0.78       # Full 1.0 score when world -u_calf_z >= 0.78 (|ca_w| <= 38.7 deg, closing -45 deg downhill drag loophole)
STAIR_UPRIGHT_COS_STD = 0.22               # Sharp Gaussian core pulling -65..-39 deg calves crisp & upright
STAIR_UPRIGHT_COS_FLOOR = -0.15            # Non-vanishing linear gradient floor down to -98 deg shrimp-tail fold
STAIR_UPRIGHT_TARGET_LAG_M = 0.06          # v0.0.19f-v2: Compact +1..+6 cm trailing wheel stance behind hip (zero splits, zero belly-tuck)
STAIR_UPRIGHT_LAG_STD_M = 0.07             # Smooth Gaussian core pulling trailing wheels cleanly under hips
STAIR_UPRIGHT_LAG_SPAN_M = 0.42            # Non-vanishing linear gradient span out to 48 cm behind hip (covers worst-case 42 cm drag)
STAIR_UPRIGHT_DOWN_MAX_LEAD_M = -0.010     # v0.0.19f-v2: Keeps rear wheels >=1.0 cm behind rear hip on stairs_down (cures -5..-7 cm belly tuck without splaying!)
STAIR_UPRIGHT_DOWN_LEAD_STD_M = 0.055      # Smooth Gaussian + 15% linear slope pulling forward-tucked rear wheels back under hips
STAIR_UPRIGHT_DOWN_LEAD_MAX_LAG_M = 0.04   # Leading (front) wheel anti-tuck limit (-4 cm): eliminates -9.5 cm praying-mantis front wheel sweep
STAIR_UPRIGHT_DOWN_TARGET_PITCH_DEG = 27.5 # v0.0.19f-v2: Proud level-biased downhill pitch (+24..+27.5 deg, zero head-first nose-dive!)
STAIR_UPRIGHT_DOWN_PITCH_STD_DEG = 5.5     # v0.0.19f-v2: Crisp poise taper above 27.5 deg
STAIR_UPRIGHT_DOWN_TARGET_REAR_H_M = 0.27  # v0.0.19f-v2: Compact balanced trailing hip height (27 cm vs 30 cm front; cures butt-squat without splay)
STAIR_UPRIGHT_DOWN_TARGET_FRONT_H_M = 0.30 # v0.0.19f-v2: Compact leading hip height (stops lower front leg stretching too far down!)
STAIR_UPRIGHT_DOWN_MIN_LEG_H_M = 0.20      # v0.0.19f: Trailing per-leg floor preventing deep rear collapse while permitting alternating steps
STAIR_UPRIGHT_DOWN_MIN_FRONT_H_M = 0.24    # Leading per-leg height floor keeping front legs tall
STAIR_UPRIGHT_DOWN_REAR_H_STD_M = 0.065    # Smooth Gaussian + 15% linear slope
STAIR_UPRIGHT_DOWN_TARGET_REAR_CALF_RAD = 1.68  # v0.0.19f: Open athletic trailing knee (>=96 deg vs old 72 deg crouch!)
STAIR_UPRIGHT_DOWN_MIN_LEG_CALF_RAD = 1.32      # v0.0.19f: Per-leg trailing knee floor (76 deg vs old 54 deg fold!)
STAIR_UPRIGHT_DOWN_REAR_CALF_STD_RAD = 0.28     # Smooth Gaussian + 15% linear slope
STAIR_UPRIGHT_UP_MAX_REAR_CALF_RAD = 2.02       # v0.0.19f: Soft uphill rear-knee flexion ceiling (<=116 deg full credit; cures 128-136 deg stilts without cramping front!)
STAIR_UPRIGHT_UP_REAR_CALF_STD_RAD = 0.22       # v0.0.19f: Smooth Gaussian+linear taper above 116 deg rear knee on straight stairs_up
STAIR_UPRIGHT_TARGET_ROLL_DEG = 2.2        # v0.0.19f: Tighter 2.2 deg upstairs roll poise band reducing sway
STAIR_UPRIGHT_ROLL_STD_DEG = 3.5           # v0.0.19f: Crisp upstairs roll poise scale
STAIR_UPRIGHT_DOWN_TARGET_ROLL_DEG = 2.2   # v0.0.19f: Tighter 2.2 deg downhill roll poise band
STAIR_UPRIGHT_DOWN_ROLL_STD_DEG = 3.2      # Downhill-only roll poise Gaussian scale (exempt on oblique >8 deg / turns / shove)
STAIR_UPRIGHT_UP_TARGET_FRONT_H_M = 0.22   # Preserved 22 cm front hip-to-wheel target keeping front climb silky smooth!
STAIR_UPRIGHT_UP_FRONT_H_STD_M = 0.055     # Preserved smooth front chest-lift scale
# v0.0.19g: Direct unilateral stair posture penalty (undiluted gradient; exempt on turns & >30-36 deg shove; 0% front-leg touch on UP!)
STAIR_POSTURE_DIRECT_WEIGHT = -1.10
STAIR_POSTURE_DIRECT_UP_MAX_REAR_CALF_RAD = 1.99      # 114 deg rear knee ceiling on straight stairs_up (cures 128-135 deg stilts)
STAIR_POSTURE_DIRECT_UP_CALF_SCALE_RAD = 0.20
STAIR_POSTURE_DIRECT_DOWN_MIN_REAR_LAG_M = 0.005      # +0.5 cm min rear wheel lag behind hip on straight stairs_down (cures -4..-7 cm belly tuck)
STAIR_POSTURE_DIRECT_DOWN_LAG_SCALE_M = 0.05
STAIR_POSTURE_DIRECT_DOWN_MIN_REAR_THIGH_RAD = 0.31   # 18 deg min rear thigh angle on straight stairs_down (cures 0..-5 deg flat crush)
STAIR_POSTURE_DIRECT_DOWN_THIGH_SCALE_RAD = 0.24
STAIR_POSTURE_DIRECT_DOWN_MIN_REAR_CALF_RAD = 1.62    # 93 deg min rear knee angle on straight stairs_down
STAIR_POSTURE_DIRECT_DOWN_CALF_SCALE_RAD = 0.25
STAIR_POSTURE_DIRECT_MAX_PENALTY = 6.0
STAIR_WORLD_POSTURE_WEIGHT = -0.24         # Legacy negative posture constant (retired from FreshRewardsCfg in v0.0.13w)
STAIR_WORLD_POSTURE_TRAILING_MIN_DOWN_COS = 0.54  # World -u_calf_z >= 0.54 (|ca_w| <= 57.3 deg) clearing dn17/dn24 step transitions while crushing -75..-115 deg drag
STAIR_WORLD_POSTURE_LEADING_MIN_DOWN_COS = 0.52   # World -u_calf_z >= 0.52 (|ca_w| <= 58.7 deg) on stairs_down leading legs
STAIR_WORLD_POSTURE_UP_MIN_DOWN_COS = 0.60        # World -u_calf_z >= 0.60 (|ca_w| <= 53.1 deg) on straight stairs_up crushing FR +57..+70 deg flat fold
STAIR_WORLD_POSTURE_DOWN_COS_SCALE = 0.25         # Normalized world calf verticality excess scale
STAIR_WORLD_POSTURE_MAX_TRAILING_LAG_M = 0.20     # Max world-horizontal lag (m) of trailing wheel behind hip (clears dn17/dn24 transitions, walls off 0.28-0.43 m drag)
STAIR_WORLD_POSTURE_LAG_SCALE_M = 0.10            # Normalized trailing-wheel horizontal lag excess scale (m)
STAIR_WORLD_POSTURE_MAX_PENALTY = 12.0            # Per-env cap keeping max posture penalty strictly below stair_stall (-4.2) so top-edge parking never pays
THUNDER_WHEEL_RADIUS_M = 0.10              # Thunder V5 rubber wheel radius (m) from thunder_v5.urdf
WHEEL_RADIUS_MARGIN_COMPENSATION_M = 0.01  # Offsets Newton 0.01 m shape margin so R_eff == 0.100 m (1:1 speed vs real/MuJoCo)
URDF_WHEEL_AXIS_SIGNS = (1.0, -1.0, 1.0, -1.0)  # FR(+Y), FL(-Y), RR(+Y), RL(-Y) -> forward +X spin signs

# Initial curriculum & 49.15 kg Thunder V5 contact/torque scaling (measured across 7 Newton terrains)
MAX_INIT_TERRAIN_LEVEL = 1    # Start on L0-L1 (5-7 cm) so POSE stabilizes before climbing to L9
CONTACT_FORCE_THRESHOLD_N = 1000.0  # ~2.07x static weight (482 N): clears normal L7/L9 climb load (downhill guarded at 450 N separately)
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
FRESH_JOINT_POS_LIMITS_WEIGHT = -2.4     # Balanced soft joint-limit guard keeping C8_02 anti-flip bracing & oblique Step-1 lift unblocked

# All-terrain slight inward hip tuck (0.08 rad) + outward/over-inward barriers, deadbanded anti-rearing, flat levelness, and dual-scale velocity tracking
FRESH_TRACK_LIN_WEIGHT = 7.20            # v0.0.20e: Firmly positive tracking margin (+15..+35 Mean reward even under crisp -1.50 anti-fling!)
FRESH_TRACK_LIN_STAIRS_UP_SCALE = 1.08   # Gentle 1.08x (4.86 eff = 14o sweet spot) strictly on stairs_up without over-driving Step-1 crashes
FRESH_TRACK_LIN_STD = 0.24               # Tight 0.24 m/s precision core (3.7x sharper restorative pull vs 0.40, zero jitter within +-2%)
FRESH_TRACK_LIN_WIDE_STD = 2.15          # Balanced sprint launch basin (+130% pull at err=3.0 m/s restoring vx30>=95% while keeping 72% sharp 0.24 core)
FRESH_TRACK_LIN_WIDE_WEIGHT = 0.28       # 72/28 dual-scale blend pairing crisp cruise precision with explosive 0->3.0 m/s flat step launches
FRESH_TRACK_LIN_WIDE_MIN_CMD_MPS = 0.30  # Keeps standstill zero-drift pure while accelerating 0.3..3.5 m/s launches
FLAT_BRAKE_POWER_CAP_W = 240.0           # v0.0.19m: Flat-only braking lookahead power cap aligned with 280 W OVP (0% change on accel/stairs/slopes!)
FLAT_BRAKE_LOOKAHEAD_S = 0.25            # v0.0.19l: 0.25 s smooth braking horizon aligning track_xy with 220 W constant-power E-stop
FRESH_HIP_POS_PENALTY_WEIGHT = -0.90     # Strong smooth centering spring holding X-pose 6.3 deg inward stance across flat & stairs
FRESH_HIP_TUCK_TARGET_RAD = 0.11         # Inward adduction target (+0.11 rad ~ 6.3 deg, ~49.0 cm track width matching X_POSE 0.12 rad)
FRESH_HIP_DEADBAND_RAD = 0.010           # Tight +-0.57 deg quiet band [0.100, 0.120] rad eliminating outward creep from X_POSE
FRESH_HIP_STRAIGHT_SCALE = 2.5           # Tightens straight walking & smooth slopes while relaxing smoothly on turns
FRESH_HIP_LATERAL_STD = 0.35             # Smooth Gaussian relaxation over sqrt(vy^2 + (0.5*wz)^2)
FRESH_HIP_L2_SCALE = 4.0                 # Stronger smooth quadratic spring around 0.11 rad tuck target
FRESH_HIP_OUTWARD_L1_SCALE = 1.5         # Extra L1 slope whenever splayed outward past vertical 0.0 rad
FRESH_HIP_OUTWARD_L2_SCALE = 6.0         # Steep quadratic wall past vertical 0.0 rad (suppresses outward leg splay on stairs)
FRESH_HIP_OVER_INWARD_RAD = 0.16         # Guard threshold (9.2 deg) giving +0.05 rad inward margin above 0.11 rad target
FRESH_HIP_OVER_INWARD_L2_SCALE = 4.0     # Quadratic wall past 0.16 rad inward adduction to prevent knee-knocking/over-pinching
FRESH_HIP_STAIR_YAW_WALL_SCALE = 0.15    # Relaxes outward/over-inward hip walls to 0.15x on stair turns (|cmd_wz|>=0.25), unlocking +-0.40 rad swing
FRESH_HIP_STAIR_YAW_SCALE = 0.35         # Relaxes overall hip deviation cost to 0.35x strictly on active stair turns (1.0x on flat & straight)
FRESH_HIP_LATERAL_WALL_SCALE = 0.15      # Relaxes outward/over-inward hip walls to 0.15x during flat lateral/diagonal strafing (|cmd_vy|>=0.15..0.35)
FRESH_HIP_LATERAL_SCALE = 0.25           # Relaxes overall hip centering cost to 0.25x during lateral strafing (1.0x on straight flat, unlocks +-0.40 rad sidestep!)
FLAT_MOVE_HIP_OUTWARD_MARGIN_RAD = 0.105 # Crisp 50.6 cm rolling track margin locking both trkF/trkR<=53.5 cm and 20s 3.0 m/s front hip anti-drift
FLAT_MOVE_HIP_OUTWARD_L1_EXTRA = 3.5     # Restoring L1 slope pulling both front & rear flat tracks cleanly inside <=54 cm
FLAT_MOVE_HIP_OUTWARD_L2_EXTRA = 20.0    # Balanced quadratic anti-splay preventing high-speed front drift without 21 Nm tire-clamping heat
FLAT_MOVE_HIP_FRONT_OUTWARD_SCALE = 1.42 # Crisp front-hip outward guard locking 20s 2.0/3.0 m/s trkF<=53.5 cm without static clamping heat
FLAT_MOVE_HIP_REAR_OUTWARD_SCALE = 1.38  # Rear-hip anti-splay guard holding dry & wet-tile trkR <= 53.5 cm without hip pinching heat
FLAT_MOVE_HIP_MIN_SPEED_MPS = 0.0        # Active across full flat speed range (standstill through 3.5 m/s)
FLAT_PURE_YAW_HIP_OUTWARD_SCALE = 1.00   # Balanced anti-splay wall scale on flat pure yaw trimming track without triggering straight-cruise hip pinching
FLAT_PURE_YAW_HIP_OUTWARD_MARGIN_RAD = 0.050  # v0.0.19t: Tighter anti-splay margin keeping 2.0 rad/s pure-yaw track width <=55 cm
STAIR_UP_HIP_OUTWARD_MARGIN_RAD = 0.0    # Neutral vertical margin (disabled extra wall on stairs_up to restore wet mu045 & C5_04 bracing)
STAIR_UP_HIP_OUTWARD_L1_EXTRA = 0.0      # Disabled extra stairs_up hip wall restoring full lateral bracing on wet mu045 / split-mu C5_04
STAIR_UP_HIP_OUTWARD_L2_EXTRA = 0.0      # Disabled extra stairs_up hip wall restoring full lateral bracing on wet mu045 / split-mu C5_04
FLAT_HIGHSPEED_HIP_MIN_SCALE = 2.0       # Minimum hip_deviation_l1 scale on flat high-speed cornering (||cmd_xy||>=1.2 m/s) so turning never relaxes hip splay guard
FRESH_EXCESS_TILT_WEIGHT = -8.0          # Quadratic penalty beyond pitch > 48 deg or roll > 10 deg (14 deg level-chassis guard on stair turns)
FRESH_MAX_PITCH_DEG = 48.0               # Clears straight 24 cm narrow-tread stairs (40.6-43.8 deg slope + 45-48 deg descent) without forcing sideways crabbing
FRESH_MAX_ROLL_DEG = 10.0                # Headroom for lateral stairs & 20 cm boxes while guarding against roll on straight climbs
FRESH_STAIR_YAW_MAX_ROLL_DEG = 13.5      # Crisp level-chassis guard (<=13.5 deg roll) during stair turns trimming TURN17 16.0->13.5 deg while keeping 260+ deg yaw
FRESH_STAIR_LATERAL_MAX_ROLL_DEG = 16.0  # v0.0.19i Plan A: Roll headroom strictly on stairs when |cmd_vy| >= 0.20 (straight climbs stay 10.0 deg)
FRESH_FLAT_ORIENTATION_L2_WEIGHT = -28.0 # v0.0.19h: Crisp flat-only gimbal levelness locking standstill & cruise to ~0 deg pitch (0 on slopes/steps)
FRESH_FLAT_ORIENTATION_L1_SCALE = 0.45   # v0.0.19i: Crisp L1 gimbal slope pulling standstill pitch from +1.7..+2.5 deg down toward ~0.5 deg
FRESH_FLAT_ORIENTATION_DEADBAND_RAD = 0.004  # Tight +-0.23 deg deadband matching standstill & cruise levelness
FLAT_ORIENTATION_STAND_LEVEL_SCALE = 3.5 # v0.0.19i: Stronger smoothly blended standstill levelness (0 on stairs/slopes/shoves)
FRESH_FLAT_LIN_VEL_Z_WEIGHT = -4.5       # v0.0.19h: Stronger flat-only vertical bounce damper (0 on stairs/slopes)
FLAT_LIN_VEL_Z_TRANSIENT_SCALE = 3.0     # v0.0.19k: 3.0x (-13.5 eff) strictly on flat command transients suppressing braking pop-up
FRESH_ANG_VEL_XY_WEIGHT = -0.05          # Base chassis roll/pitch angular-velocity damping ("gliding suspension" poise)
FRESH_ANG_VEL_XY_FLAT_SCALE = 2.80       # Glass-smooth 2.80x (-0.14 eff) floating chassis on slopes
FRESH_ANG_VEL_XY_FLAT_ONLY_SCALE = 5.50  # Gimbal 5.50x (-0.275 eff) roll/pitch rate damping strictly on local flat (<16 deg shove; 0 change on stairs/slopes)
FRESH_ANG_VEL_XY_STAIRS_DOWN_SCALE = 2.40  # v0.0.19f: 2.40x (-0.12 eff) gimbal downhill pitch/roll-rate damping (released >30 deg shove)
FRESH_ANG_VEL_XY_STAIRS_UP_SCALE = 2.60  # v0.0.19g: 2.60x (-0.13 eff) stronger uphill pitch-nod damping (0.35x on turns)
FRESH_ANG_VEL_XY_STAIR_TURN_SCALE = 0.35 # 0.35x relaxation during active stair turns preserving 280 deg / 11 deg roll TURN17
FRESH_TRACK_YAW_WEIGHT = 2.20            # v0.0.20d: Positive yaw tracking headroom lifting +-0.3 rad/s accuracy & strictly positive Mean reward
FRESH_TRACK_YAW_STD = 0.25               # Tight 0.25 rad/s precision core sharpening heading hold & yaw-rate accuracy
FRESH_TRACK_YAW_WIDE_STD = 2.20          # Wider startup basin (+52% standstill pull at err=2.0 rad/s) breaking +-2.0..2.4 rad/s pure-yaw deadlock
FRESH_TRACK_YAW_WIDE_WEIGHT = 0.30       # Dual-scale blend active only above wide_min_cmd (60 ms snap + razor-straight climb)
FRESH_TRACK_YAW_WIDE_MIN_CMD_RAD_S = 0.15  # Straight cmd_wz=0 keeps 100% narrow core; micro-yaw +-0.30 recovers wide startup basin
TRACK_YAW_STAIR_PURE_SCALE = 2.5         # 2.5x (3.75 eff) yaw-tracking strictly during mid-stair pure spot-yaw (C3_05)
TRACK_YAW_STAIR_MOVING_SCALE = 2.0       # 2.0x (3.00 eff) yaw-tracking during moving stair turns (matching lin_vel 3.05, breaking 5-14% lock)
TRACK_YAW_STAIR_MOVING_MIN_CMD_RAD_S = 0.20  # Min |cmd_wz| activating stair moving-turn tracking boost
TRACK_YAW_FLAT_ARC_SCALE = 1.85              # 1.85x (3.24 eff) yaw-tracking strictly on flat/slope moving arc turns (|cmd_wz|>=0.15, cmd_lin>=0.20)

# Wheeled-legged rolling suspension discipline (hold tight posture on flat/slopes/stairs_down without restricting climb)
FRESH_JOINT_POS_PENALTY_WEIGHT = -0.01       # 1x moving baseline on stairs_up/boxes/rough/wave
FRESH_FLAT_POSTURE_SCALE = 48.0              # Crisp physical X-POSE suspension lock on local flat (trims 3->0 thigh whip while keeping vx30>=96%)
FRESH_FLAT_HIGHSPEED_POSTURE_SCALE = 48.0    # Exact 48x parity across 0..3.5 m/s with smooth velocity-aware omni stop handoff
FRESH_STAND_STILL_POSTURE_SCALE = 64.0       # v0.0.19i: Strong standstill X-POSE anchor pulling front-calf sag & rear-thigh droop to cruise parity
FLAT_TRANSIENT_POSTURE_SCALE = 1.95          # v0.0.19o: Crisp posture lock strictly on local-flat straight transients
FLAT_ANTI_FLING_WEIGHT = -1.50               # v0.0.20d: Restored crisp anti-leg-fling restoring wbDelta <= 4.0 cm with strictly POSITIVE Mean reward!
FLAT_ANTI_FLING_THIGH_DEADBAND_RAD = 0.048   # v0.0.20d: +-2.75 deg thigh lock curing 20c's 9.8 cm wbDelta back to <= 4.0 cm
FLAT_ANTI_FLING_CALF_UP_DEADBAND_RAD = 0.042 # v0.0.20d: +2.4 deg straightening ceiling killing braking stand-up & accel rear-kick
FLAT_ANTI_FLING_CALF_DEADBAND_RAD = 0.058    # v0.0.20d: -3.3 deg base bending band (+0.20*(load-1) @ +20 kg)
FLAT_ANTI_FLING_CALF_LOAD_SLOPE = 0.20       # +20 kg downward calf settling headroom restoring <=0.25 m +20 kg standstill
FLAT_ANTI_FLING_SCALE_RAD = 0.080            # Smooth C1-Huber scale
FLAT_ANTI_FLING_WB_NOM_M = 0.722             # v0.0.20e: Aligned with X_POSE 72.7 cm closing 2.8 cm penalty-free reverse-accel pinch!
FLAT_ANTI_FLING_WB_DEADBAND_M = 0.013        # v0.0.20d: +-1.3 cm wheelbase deadband locking <= 4.0 cm wbDelta
FLAT_ANTI_FLING_WB_SCALE_M = 0.030           # Smooth C1-Huber wheelbase/per-wheel/shear/scissor scale
FLAT_ANTI_FLING_AXLE_DEADBAND_M = 0.012      # v0.0.20d: +-1.2 cm per-wheel fore-aft deadband
FLAT_ANTI_FLING_SHEAR_DEADBAND_M = 0.010     # v0.0.20d: +-1.0 cm 4-wheel parallel fore-aft shear deadband
FLAT_ANTI_FLING_SCISSOR_DEADBAND_M = 0.008   # v0.0.20d: +-0.8 cm L/R scissor deadband (crushes L/R alternating leg swing)
FLAT_ANTI_FLING_WB_WEIGHT = 1.45             # Direct wheelbase + per-wheel fore-aft lock multiplier
FLAT_ANTI_FLING_SHEAR_WEIGHT = 1.40          # Dedicated 4-leg parallel fore-aft shear lock multiplier
FLAT_ANTI_FLING_SCISSOR_WEIGHT = 1.50        # Dedicated L/R opposite-phase scissor swing lock multiplier
FLAT_ANTI_FLING_MAX_PENALTY = 18.0           # Bounded per-env cap keeping all 4 lock terms unsaturated with zero value shock
FLAT_ARC_TURN_POSTURE_SCALE = 12.0           # Relaxes flat thigh/calf posture lock (48x -> 12x) during moving turns keeping crisp upright cornering without steel lock
FRESH_FLAT_LATERAL_POSTURE_SCALE = 2.2       # Unlocks crisp side-stepping knee/thigh lift during flat lateral/diagonal strafing (smoothly ramped on stop)
LOCAL_FLAT_SCAN_X_RANGE_M = (-0.75, 0.75)    # v0.0.20e: Symmetric +-29 cm lookahead past BOTH front & rear tires (releases flat lock 7-9 ticks before Step 1 fwd & bwd!)
LOCAL_FLAT_SCAN_Y_RANGE_M = (-0.30, 0.30)    # Lateral wheel-track footprint for local flatness check
LOCAL_FLAT_MAX_Z_SPAN_M = 0.030              # Max local height span (3 cm) qualifying stair approach/exit pads as locally flat ground
FRESH_SLOPE_POSTURE_SCALE = 12.0             # v0.0.19d: Symmetric slope posture with pitch-comp, fading to 0.45x across 26-38 deg
SLOPE_POSTURE_PITCH_COMP_FRONT = 0.55        # v0.0.19d: Gravity-aligned front-thigh pitch compensation on hf_pyramid_slope(_inv)
SLOPE_POSTURE_PITCH_COMP_REAR = 0.60         # v0.0.19d: Gravity-aligned rear-thigh pitch compensation on hf_pyramid_slope(_inv)
SLOPE_POSTURE_PITCH_CLAMP_RAD = 0.72         # v0.0.19d: Full 41 deg pitch alignment ceiling on 40-deg ramps
FRESH_SCREE_POSTURE_SCALE = 11.0             # -0.11 on 28-deg scree slopes with uphill pitch compensation preventing thigh-flat sprawl
SCREE_POSTURE_PITCH_COMP_FRONT = 0.55        # Uphill CoM shift loading front wheels on 28-deg wet scree under +20 kg cargo
SCREE_POSTURE_PITCH_COMP_REAR = 0.60         # Matching rear-thigh slope compensation keeping balanced wheelbase on 28-deg scree
FRESH_STAIRS_DOWN_POSTURE_SCALE = 0.0        # Zero joint-space thigh/calf conflict on stairs_down (positive stair_upright_progress_bonus owns descent posture)
FRESH_STAIRS_UP_POSTURE_SCALE = 4.5          # Crisp level gravity-aligned X-pose bias on stairs_up (-0.045 eff) keeping roll <=1.8 deg & brisk 0.77/0.72 climb speed
STAIRS_POSTURE_PITCH_COMP_FRONT = 0.85       # Pitch-to-thigh gravity compensation for front legs keeping wheels vertically under hips on 17-24 cm stairs
STAIRS_POSTURE_PITCH_COMP_REAR = 0.55        # v0.0.19f: Relaxed uphill rear-thigh pitch comp (stops forcing +83 deg straight-leg push; stairs_down scale is 0.0)
STAIRS_POSTURE_PITCH_CLAMP_RAD = 0.62        # +-35.5 deg pitch clamp for gravity-aligned stair thigh reference
FRESH_STAIRS_DOWN_SYMMETRY_SCALE = 0.0       # Zero L/R symmetry lock on stairs_down so alternating legs step cleanly under hips without tug-of-war
FRESH_STAIRS_UP_SYMMETRY_SCALE = 0.0         # v0.0.19f-v2: Unlock 1.5-step alternating upstairs gait (compact wheelbase + silky front + low pitch nod!)
FRESH_SCREE_SYMMETRY_SCALE = 0.25            # Mild 0.25x (-0.95 eff) L/R coherence on scree slopes while letting wheels conform over staggered cobbles
# Straight-flat 4-wheel static-nullspace & calf-overextension anti-oscillation guard (v0.0.18c-test: kills delayed t>6.5s +20 kg buckling & 3.7 Hz pumping)
FLAT_STRAIGHT_DIAG_BALANCE_WEIGHT = -1.60    # Strictly on local_flat straight 4-wheel stance (0 on stairs/slopes/omni/shoves)
FLAT_DIAG_FORCE_DEADBAND_N = 12.0            # Load-scaled diagonal force deadband (16.9 N @ +20 kg: catches 27-38 N seed at t=4-6 s, orthogonal to off-center cargo!)
FLAT_DIAG_FORCE_SCALE_N = 70.0               # Tighter normalized scale for grounded diagonal force imbalance
FLAT_DIAG_ACTION_DEADBAND = 0.05             # ~0.7 deg L/R target deadband clearing 0.04 off-center cargo trim while crushing diagonal TGT pumping
FLAT_DIAG_ACTION_WEIGHT = 1.80               # Stronger multiplier on L/R action-target asymmetry (a_R + a_L) inside flat_straight_diag_balance_l2
FLAT_DIAG_MAX_CALF_RAD = 2.08                # 119.2 deg straight-flat calf ceiling (free at 112.3 deg 0 kg & 118.7 deg +20 kg)
FLAT_DIAG_MAX_CALF_WEIGHT = 1.50             # Smooth linear+quadratic ceiling overpowering 4x flat torque savings above 2.08 rad (0 on stairs/slopes/omni)
FLAT_DIAG_STAND_ANCHOR_LOAD_SLOPE = 0.18     # Restored v0.0.18d load-scaled standstill upper calf anchor: 1.96 @ 0 kg -> 2.033 @ +20 kg
FLAT_DIAG_STAND_ANCHOR_DEADBAND_RAD = 0.040  # Free deadband above anchor (0 kg <=2.00 rad, +20 kg <=2.073 rad; zero oscillation in 18d m2001/m2501)
FLAT_DIAG_STAND_CALF_BOWL_WEIGHT = 0.0       # Disabled after 18e m1251 proved removing 4x torque + aggressive bowl caused 2.4 Hz marching
FLAT_DIAG_STAND_WHEEL_ACTION_WEIGHT = 0.0    # Disabled after 18e/18f proved per-wheel aw lock forces 2.4-2.6 Hz diagonal marching
FLAT_DIAG_STAND_WHEEL_MEAN_ACTION_WEIGHT = 0.0  # Zero-lag common-mode + yaw-mode wheel bias centering at settled standstill (leaves F-R pitch balance 100% free!)
FLAT_DIAG_STAND_CREEP_VEL_WEIGHT = 1.55      # v0.0.19m: High-authority settled-standstill micro-creep lock (cures +20 kg 60s drift -> <0.10 m!)
FLAT_DIAG_STAND_CREEP_VEL_SCALE_MPS = 0.018  # v0.0.19m: 1.5 cm/s micro-creep scale resolving slow 1 cm/s +20 kg drift cleanly
FLAT_DIAG_STAND_FORCE_SCALE = 2.50           # 2.5x diagonal normal-force imbalance guard strictly at settled standstill (kills +20 kg 1200 N rocking; orthogonal to off-center cargo!)
FLAT_DIAG_STAND_FORCE_KNEE = 2.0             # Continuous C1 Huber knee on settled-standstill u_f keeping live unsaturated gradient up to 1400 N ptp
FLAT_DIAG_STAND_MAX_PENALTY = 65.0           # Unsaturated settled-standstill cap (moving cruise keeps 18.0) so +20 kg 1200 N stomping keeps strong downward gradient
FLAT_DIAG_BALANCE_MAX_PENALTY = 18.0         # Restored v0.0.18d moving-cruise per-env cap preserving live gradient across all terms
# World-frame settled pure-standstill anchor drift lock (v0.0.18p): sharp 5 cm C-inf pseudo-Huber integral killing 0/+20 kg slow drift without rocking
FLAT_STAND_ANCHOR_DRIFT_WEIGHT = -2.3        # v0.0.19m: High-authority flat + slope world-anchor locking 0/+20 kg & 15-22 deg slope parking <0.15 m
FLAT_STAND_ANCHOR_POS_EPS_M = 0.010          # Smooth C-inf zero-slope core eliminating 25 Hz chatter while resolving sub-cm drift
FLAT_STAND_ANCHOR_POS_SCALE_M = 0.09         # v0.0.19m: Crisp 8 cm drift scale eliminating 60s slow creep across flat & slopes
FLAT_STAND_ANCHOR_SLOPE_SHOVE_TILT_DEG = 38.0  # v0.0.19l: Keeps anchor active on 15-32 deg slopes while releasing on real >38 deg tumbles
FLAT_STAND_ANCHOR_SLOPE_SCALE = 1.65           # v0.0.19t: Stronger world-anchor authority on 15-25 deg slopes overcoming +20 kg gravity creep (0% change on flat)
FLAT_STAND_ANCHOR_SLOPE_POS_SCALE_M = 0.06     # v0.0.19t: Tighter 6 cm slope anchor scale locking P05-P08 60 s slope holds <0.30 m (flat stays 0.09 m)
FLAT_STAND_ANCHOR_YAW_WEIGHT = 0.35          # Coupled yaw-drift anchor weight (prevents slow spinning in place)
FLAT_STAND_ANCHOR_SETTLE_S = 0.50            # Require 0.50 s settled (||v_xy||<0.10, |wz|<0.15) before locking world anchor
FLAT_STAND_ANCHOR_MAX_PENALTY = 10.0         # Per-env cap bounding extreme displacement spikes
# Steep-slope fore-aft wheelbase sprawl & crouch guard (v0.0.18b-test: pulls 107 cm scree split -> 75-84 cm & lifts 40 -> 44 cm)
STEEP_SLOPE_SPRAWL_GUARD_WEIGHT = -4.5       # Active strictly on non-flat steep slopes (hf_pyramid_slope/_inv + mountain_scree_slope)
STEEP_SLOPE_MAX_FRONT_REACH_M = 0.16         # Free up to +16 cm ahead of hip (clears nominal +11.3 & uphill lean +3.3; crushes +27.5 cm sprawl)
STEEP_SLOPE_MAX_REAR_REACH_M = 0.21          # Free up to -21 cm behind hip (clears nominal -11.3 & uphill lean -19.3; crushes -29.5 cm sprawl)
STEEP_SLOPE_MIN_LEG_CLR_M = 0.39             # Min body-normal hip-to-foot clearance (nominal 43.7 cm; clears 6 cm cobbles, blocks 37 cm crouch)
STEEP_SLOPE_HF_MIN_LEG_CLR_M = 0.32          # v0.0.19d: Unlocks 35-42 deg static-stability crouch (scree keeps 0.39 m)
STEEP_SLOPE_SPRAWL_SCALE_M = 0.06            # Normalized excess scale (m) for sprawl & crouch penalties
STEEP_SLOPE_SPRAWL_MAX_PENALTY = 10.0        # Per-env cap on steep-slope sprawl guard
FRESH_POSTURE_L2_SCALE = 3.0                 # Quadratic thigh/calf posture term breaking asymmetric multi-frame lock-in
FRESH_SMOOTH_SYMMETRY_WEIGHT = -5.20         # v0.0.19k: High-authority flat/slope L/R symmetry pulling spF <1 cm (0% on stairs/pure yaw)
FRESH_SMOOTH_SYMMETRY_L1_SCALE = 0.95        # v0.0.19k: Crisp L1 mirror slope eliminating residual 2 cm front-thigh offset
FRESH_SMOOTH_SYMMETRY_LAT_STD = 0.35         # Smooth Gaussian relaxation during lateral strafing / high-G cornering
FRESH_SMOOTH_SYMMETRY_HIGHSPEED_FLOOR = 0.60 # Min symmetry gate on flat high-speed cornering (||cmd_xy||>=1.0 & |vy|<0.25) forcing 4-wheel differential turns without leg twist
FRESH_SMOOTH_SYMMETRY_PURE_YAW_FLOOR = 0.0   # Unlocks alternating FR+RL <-> FL+RR diagonal wheel lift during pure yaw (0 L/R lock)
FRESH_SMOOTH_SYMMETRY_PURE_YAW_DIAG_SCALE = 2.0  # Pure-yaw diagonal pair equality ((FR-RL)^2 + (FL-RR)^2): crushes single-leg/front crouch while allowing crisp diagonal trot lift
FRESH_SMOOTH_SYMMETRY_LATERAL_DIAG_SCALE = 2.0   # Lateral/diagonal strafe sign-correct diagonal pair sync (thigh/calf FR-RL, hip dFR+dRL; cuts diagErr 10.4->2 deg)
FRESH_PURE_YAW_POSTURE_SCALE = 1.5           # Relaxes flat thigh/calf posture lock (48x -> 1.5x) during pure yaw so wheels reach 5-6 cm lift
FRESH_PURE_YAW_LEG_VEL_SCALE = 1.0           # Relaxes flat leg-vel damping (74x -> 1x) during pure yaw so swing legs lift freely without drag
FRESH_FLAT_LATERAL_LEG_VEL_SCALE = 2.0       # Relaxes flat leg-vel damping (74x -> 2x) during lateral/diagonal strafing (smoothly ramped on stop)
FRESH_PURE_YAW_ALLOW_AIR_WHEELS = 2.0        # Exempts up to 2 airborne wheels (diagonal trot) during flat pure yaw while curbing >=3 wheel hops
FRESH_FLAT_LATERAL_ALLOW_AIR_WHEELS = 2.0    # Exempts up to 2 airborne wheels (diagonal sidestep trot) during flat lateral strafing (|vy|>=0.20)
FRESH_FLAT_ARC_ALLOW_AIR_WHEELS = 1.0        # Allows at most 1 lightly unloaded wheel during heavy-load high-mu flat arc turns while still penalizing >=2-wheel hopping
OMNI_VEL_HANDOFF_ACT_SCALE = 0.85            # Velocity-aware stop handoff max(|cmd|, 0.85*|act|) eliminating 1-frame 34x stiffness shockwave on stop
OMNI_TROT_LATERAL_SCALE = 1.00               # Unifies flat/slope lateral & diagonal strafing under speed-coupled diagonal trot rhythm (1.0x parity with pure yaw)
OMNI_TROT_MIN_VY_MPS = 0.20                  # Lateral strafe speed threshold activating speed-coupled diagonal trot rhythm
OMNI_TROT_MIN_FREQ_HZ = 1.90                 # v0.0.20b: Crisp metronome 1.90 Hz cadence from slow 0.3 rad/s pure yaw
OMNI_TROT_MAX_FREQ_HZ = 2.45                 # v0.0.20b: Controlled 2.45 Hz cadence ceiling (crisp visible 2-beat rhythm without frantic shuffle!)
OMNI_TROT_MIN_DUTY = 0.52                    # Clean 2-beat diagonal trot duty floor
OMNI_TROT_MAX_DUTY = 0.60                    # Crisp slow-speed duty factor (40% swing phase for clear visible lift at 0.3-0.5 rad/s!)
OMNI_TROT_MIN_LIFT_M = 0.052                 # v0.0.20b: Clear 5.2 cm lift floor at 0.3 rad/s ramping cleanly to 7.8 cm at 2.0 rad/s
OMNI_TROT_MAX_LIFT_M = 0.078                 # v0.0.20b: Crisp symmetric 7.8 cm high-speed pure-yaw lift target
OMNI_TROT_LIFT_CAP_M = 0.100                 # Flat omni wheel lift reward ceiling (10.0 cm)
OMNI_TROT_PERIOD_STD_FRAC = 0.22             # Gaussian width on full stride period dt_stride vs 1/f*(u)
OMNI_TROT_PHASE_STD_FRAC = 0.25              # Gaussian width on half-cycle diagonal alternation dt_AB vs 0.5/f*(u)
OMNI_TROT_PAIR_SYNC_MAX_S = 0.04             # Max diagonal pair touchdown stagger (40 ms = 2 ticks) earning full simultaneous-landing credit
OMNI_TROT_OVER_FREQ_PENALTY = 1.90           # Explicit penalty above 1.20x f*(u) curbing 3.0+ Hz shuffle under heavy cargo
OMNI_BAD_GAIT_PENALTY_WEIGHT = -2.20         # Stronger flat-only anti-flight (n_gnd<=1) & anti-pace/bound guard cutting vy=1.0 flight from 21.7% -> <5%
OMNI_REF_TRACK_WEIGHT = 4.20                 # v0.0.20b: High-authority rhythmic IK + lift reference tracking (with tick-1 0.3 rad/s bootstrap!)
OMNI_REF_TRACK_PLL_GAIN = 0.12               # Tighter soft-PLL phase correction resisting fast-shuffle clock pull
OMNI_REF_TRACK_PLL_MAX_ERR = 0.20            # +-0.20 cycle capture window
OMNI_REF_TRACK_CONTACT_GRACE = 0.05          # +-5% cycle transition grace around liftoff/touchdown avoiding 1-tick contact-boundary noise
OMNI_REF_TRACK_LIFT_STD_M = 0.015            # v0.0.20b: Tight 1.5 cm lift Gaussian pulling all 4 legs cleanly to 5.2-7.8 cm
OMNI_REF_TRACK_JOINT_STD_RAD = 0.26          # 0.26 rad (~15 deg) crisp Gaussian width on 12-DOF analytical IK tracking (physics-safe compliance)

# High-speed ramp launch crest suppression ("飞坡压制"), gap anti-plunge, & active deep-knee drop absorption (v0.0.17b)
DROP_RESET_FLAT_PROB = 0.10                  # 10% of flat resets drop upright from 0.22-0.72 m to drill deep cat-crouch shock absorption
DROP_RESET_RAMP_PROB = 0.22                  # 22% of ramp_jump_drop resets start mid-air above landing runway to drill deep knee-flex landings
DROP_RESET_HEIGHT_RANGE_M = (0.22, 0.72)     # Full airborne drop height range above ground (m) covering 35/55/70 cm shock-absorption landings
DROP_RESET_VX_RANGE_MPS = (0.0, 2.6)         # Initial forward launch speed range on airborne drop resets (leaves 3.0+ grounded sprint unpolluted)
DROP_RESET_VY_RANGE_MPS = (-0.40, 0.40)      # Initial lateral drift speed range on airborne drop resets
DROP_RESET_ROLL_MAX_RAD = math.radians(10.0) # Controlled upright airborne roll perturbation on drop resets
DROP_RESET_PITCH_MAX_RAD = math.radians(12.0)# Controlled upright airborne pitch perturbation on drop resets
RAMP_FLIGHT_CONTROL_WEIGHT = -1.15           # Stronger unsaturated Huber impact + active knee-flex landing cushion + gap single-axle anti-plunge guard
RAMP_CREST_MAX_VZ_UP_MPS = 0.45              # Free uphill rolling (n_gnd>=3 pays 0.0); curbs >0.45 m/s upward ballistic pop-off strictly when n_gnd<=2
RAMP_AIR_TILT_DEADBAND_DEG = 16.0            # Free mid-air pitch/roll up to 16 deg; suppresses backflip/endo-flip beyond 16 deg
RAMP_AIR_PREFLEX_CALF_DELTA_RAD = 0.34       # Exact IK +5 cm cat-crouch pre-flex (-0.34 calf, +0.15 thigh) during vz<-0.60 free fall beating 40 ms PD lag!
RAMP_LANDING_WINDOW_S = 0.45                 # Post-flight compliant knee-flex shock-absorption window (s)
RAMP_LANDING_MIN_AIR_S = 0.08                # Minimum 4-wheel flight duration (80 ms) qualifying as a jump/drop landing on flat/slopes
RAMP_LANDING_IMPACT_THRESH_N = 380.0         # Sharper per-wheel impact threshold (N) driving active knee yield from 7000-11800 N -> <4500 N
RAMP_LANDING_IMPACT_SCALE_N = 380.0          # C1 Huber linear-knee scale (live unsaturated gradient from 380 N all the way past 11000 N!)
RAMP_LANDING_STIFF_CALF_MAX_RAD = 1.45       # Active landing knee-flex guide: penalizes stiff |calf|>1.45 rad during drop impact (floor 1.00 rad guards belly)
RAMP_GAP_FRONT_PLUNGE_CALF_MARGIN_RAD = 0.44 # Single-axle chasm tuck: pulls unloaded front calves <=1.52 rad (~87 deg, clearing 35 cm far lip!)
RAMP_GAP_FRONT_PLUNGE_WEIGHT = 45.0          # Strong front-axle tuck restoring 18a m2251 83-93 deg gap clearance without endo-flip
RAMP_LANDING_REBOUND_VZ_MPS = 0.25           # Post-landing upward rebound velocity threshold curbing pogo-stick bounce after drop touchdown
RAMP_FLIGHT_CONTROL_MAX_PENALTY = 160.0      # High unsaturated cap so 10000 N rigid slam strongly loses to 3500 N compliant knee-flex catch
RAMP_LANDING_REGEN_BUS_THRESH_W = 1200.0     # Realistic drop-absorption bus regen ceiling (338 J / 0.14 s knee stroke) during compliant landing window
RAMP_LANDING_REGEN_JOINT_THRESH_W = 400.0    # Per-joint drop-absorption regen ceiling during compliant landing window
RAMP_LANDING_REGEN_OVP_THRESH_W = 1800.0     # Relaxed OVP ceiling during compliant landing window (still penalizes violent 6000-8800 W rigid slams!)
RAMP_LANDING_REGEN_SCALE = 0.20              # 0.20x regen scaling during drop-landing window so active knee-flex shock absorption beats locked rigid legs
PURE_YAW_TROT_RHYTHM_WEIGHT = 3.4            # v0.0.20b: Strong symmetric 2-beat cadence + Pair-A/Pair-B lift parity reward
PURE_YAW_MIN_CMD_RAD_S = 0.20                # Pure-yaw rhythm gate lower yaw command bound (covers +-0.3..+-2.2 rad/s)
PURE_YAW_MAX_LIN_CMD_MPS = 0.20              # Pure-yaw rhythm gate upper linear speed bound (exempts running turns)
PURE_YAW_TARGET_AIR_TIME_S = 0.18            # Stair pure-yaw swing duration target (flat/slope uses speed-coupled (1-duty*)/f*(u))
PURE_YAW_AIR_TIME_HALF_WIDTH_S = 0.08        # Triangular air-time reward window around target air time
PURE_YAW_TARGET_LIFT_M = 0.065               # Max speed-adaptive wheel lift target (3.5 cm @ slow -> 6.5 cm @ fast)
FRESH_LEG_JOINT_VEL_L2_WEIGHT = -1.0e-3      # 1x light global damping on stairs/boxes/rough/wave (~-0.05/s on L9 stairs)
FRESH_SMOOTH_LEG_VEL_SCALE = 20.0            # -0.02 on slopes (allows static slope lean, kills 1.75 Hz pumping)
FRESH_FLAT_ONLY_LEG_VEL_SCALE = 74.0         # -0.074 calm physical leg-velocity lock on local-flat rolling/start/stop (velocity-aware handoff on omni stop)
FLAT_TRANSIENT_LEG_VEL_SCALE = 2.60          # v0.0.19o: 2.60x (-0.192 eff) physical leg-velocity lock on local-flat straight accel/brake/rev!
FLAT_ROLLING_LOCK_MAX_VY_MPS = 0.15          # Releases local-flat suspension lock during lateral strafing (|cmd_vy| >= 0.15 m/s)
FLAT_ROLLING_LOCK_SHOVE_TILT_DEG = 16.0      # Smoothly releases local-flat suspension lock above 16 deg tilt (16->26 deg) preserving C8_05 shove catch

# Smooth-terrain 4-wheel traction, stair-descent grounding, surface-normal height ref, and obstacle stepping cadence
FRESH_ACTION_RATE_L2_WEIGHT = -0.010         # Keeps crisp wheel yaw/braking response while guarding global spikes
FRESH_ACTION_SMOOTHNESS_L2_WEIGHT = -0.018   # Global 2nd-order smoothness covering wheels + legs
LEG_ACTION_RATE_L2_WEIGHT = -0.014           # Full 14h-grade 1st-diff leg smoothness (terrain-gated: stronger flat/DN, 0.0x on UP!)
LEG_ACTION_RATE_FLAT_SCALE = 1.15            # 1.15x (-0.0161 eff) silky slope/strafe leg glide
LEG_ACTION_RATE_FLAT_ONLY_SCALE = 1.55       # v0.0.19o: Relaxed from 2.50 so actor can fire instantaneous tick-1 feedforward counter-brace against Kp=90 braking inertia!
LEG_ACTION_RATE_STAIRS_DOWN_SCALE = 1.15     # 1.15x (-0.0161 eff) smooth controlled downhill stepping
LEG_ACTION_RATE_STAIRS_UP_SCALE = 0.30       # v0.0.19f: Mild 0.30x (-0.0042 eff) upstairs leg smoothness trimming step wobble without numbing 24cm climb
LEG_ACTION_RATE_MAX_PENALTY = 25.0           # Per-env cap on leg_action_rate_l2
LEG_ACTION_SMOOTHNESS_L2_WEIGHT = -0.068     # Full silky 2nd-diff leg damping paired with active torque-rate compliance
LEG_ACTION_SMOOTHNESS_STANCE_SCALE = 1.55    # 1.55x stronger 2nd-diff smoothness on grounded stance legs (1.0x on swing legs)
LEG_ACTION_SMOOTHNESS_FLAT_SCALE = 1.10      # 1.10x silky flat/slope leg trajectory (restored 14t: avoids 3x exploration-noise explosion!)
LEG_ACTION_SMOOTHNESS_FLAT_ONLY_SCALE = 1.10 # Restored 14t 1.10x (zero std=0.33 noise blowup; physical posture 48x + leg_vel 85x own calm suspension)
LEG_ACTION_SMOOTHNESS_STAIRS_DOWN_SCALE = 1.05  # 1.05x smooth downhill motion while keeping active knee yielding free
LEG_ACTION_STAIRS_UP_SCALE = 0.18            # Generous 0.18x release on stairs_up (freer than 14h's 0.20x; zero 24cm reflex numbing)
LEG_ACTION_SMOOTHNESS_MAX_PENALTY = 50.0     # Per-env cap on leg_action_smoothness_l2
LEG_ACTION_STAIR_TURN_SCALE = 0.45           # Relaxes leg smoothness/acc penalties to 0.45x during active stair turns (|cmd_wz|>=0.25)
FLAT_PURE_YAW_SMOOTHNESS_SCALE = 0.35        # Relaxes flat leg action/acc/torque-rate smoothness to 0.35x during flat pure yaw (velocity-aware stop handoff)
FLAT_LATERAL_SMOOTHNESS_SCALE = 0.40         # Relaxes flat leg action/acc/torque-rate smoothness to 0.40x during flat lateral/diagonal strafing
FLAT_OMNI_TOUCHDOWN_SCALE = 0.30             # v0.0.20b: Gentle 0.30x touchdown damping unlocking crisp symmetric 5-8 cm lifted pure-yaw steps
FRESH_LEG_JOINT_ACC_L2_WEIGHT = -1.4e-6      # 6.4x boosted physical leg joint-acc damping (fixes 14i's dead -0.0023 term -> real smooth swing gradient!)
LEG_JOINT_ACC_FLAT_SCALE = 1.40              # 1.40x (-1.96e-6 eff) kills slope/strafe swing whip & micro-vibration
LEG_JOINT_ACC_FLAT_ONLY_SCALE = 1.60         # v0.0.19o: Relaxed from 2.20 to permit crisp active counter-bracing torque during sudden braking/reversals
LEG_JOINT_ACC_STAIRS_DOWN_SCALE = 1.40       # 1.40x (-1.96e-6 eff) smooths downhill leg acceleration into graceful cat-like lowering
LEG_JOINT_ACC_STAIRS_UP_SCALE = 0.10         # 0.10x (-1.4e-7 eff, lighter than 14h!) keeps explosive 24cm UP leg retraction 100% free
FRESH_LEG_JOINT_ACC_MAX_PENALTY = 2.0e5      # Per-env cap bounding rare contact impulse acceleration spikes
LEG_TORQUE_RATE_L2_WEIGHT = -5.5e-5          # Active compliance penalty on ||tau_leg(t)-tau_leg(t-1)||^2 rewarding soft yielding on touchdown
LEG_TORQUE_RATE_FLAT_SCALE = 1.30            # Restored 14t 1.30x (-7.15e-5 eff) silky floating suspension feel on flat/slopes
LEG_TORQUE_RATE_FLAT_ONLY_SCALE = 2.40       # 2.40x (-1.32e-4 eff) on local-flat straight directly curbing +-12 Nm @ 3.7 Hz diagonal torque pumping
LEG_TORQUE_RATE_STAIRS_DOWN_SCALE = 1.35     # 1.35x (-7.43e-5 eff) balanced active downhill knee yielding without softening upstairs knees
LEG_TORQUE_RATE_STAIRS_UP_SCALE = 0.0        # 0.0x completely exempt on stairs_up preserving 0/10 24cm climb & wet mu045
LEG_TORQUE_RATE_STAIR_TURN_SCALE = 0.25      # Generous relaxation during active stair turns preserving 280 deg / 11 deg roll TURN17
LEG_TORQUE_RATE_MAX_PENALTY = 30000.0        # Per-env cap preventing fallen-robot value-function spikes
FRESH_SMOOTH_WHEEL_AIR_WEIGHT = -1.00        # Restored 14k flat 4-wheel rolling pin (gave FLAT1.0 nTD=0, dTau=12 on 14k_m1251)
FLAT_STAND_WHEEL_AIR_SCALE = 5.0             # Restored 14k 5x (-5.0/wheel) on flat standing/e-stop -> zero-stomp wheel micro-roll
FLAT_STAND_WHEEL_AIR_VEL_STD = 0.60          # Smooth Gaussian ramp over ||v_xy|| so low-speed stop gets full 5x while 3-4 m/s brake peak stays unclipped
FRESH_SLOPE_WHEEL_AIR_SCALE = 0.15           # -0.15 per airborne wheel on 40-deg slopes (avoids forcing uphill lunge to keep load)
FRESH_CROSSFALL_WHEEL_AIR_SCALE = 0.15       # -0.15 per airborne wheel on lateral crossfall (allows gentle uphill unloading)
FRESH_STAIRS_DOWN_WHEEL_AIR_SCALE = 0.0      # Zero single-wheel glue on stairs_down so rear wheels lift cleanly over step edges (>=3-air jumps & >650 N slams guarded by soft_descent)
FRESH_WHEEL_CONTACT_THRESHOLD_N = 10.0       # Normal force threshold (N) distinguishing grounded vs airborne wheel
FRESH_TARGET_HEIGHT = 0.450                  # Normal clearance (m) matching exact 0.08 rad inward-tuck static FK height (0.4500 m)
FRESH_HEIGHT_TOLERANCE = 0.020               # Deadband [0.430, 0.470] m preventing crouch-collapse on 40-deg downslopes
FRESH_HEIGHT_STAIR_YAW_UP_BONUS_M = 0.050    # Extra +5 cm upward clearance tolerance during active stair turns (allows raising chassis over step nosings)
FRESH_HEIGHT_SLOPE_CROUCH_BONUS_M = 0.090    # v0.0.19d: Extra 9 cm downward crouch band across 24-38 deg slopes
FRESH_HEIGHT_STAIR_CROUCH_BONUS_M = 0.055    # v0.0.19f: Gentle 5.5 cm downward crouch headroom on stairs (lets rear knee flex 128->110 deg without cramping front)
FRESH_HEIGHT_FINAL_SCALE = 15.0              # Base-height curriculum ramps from 1x (-1.0) to 15x (-15.0)
FRESH_HEIGHT_MAX_REF_SPEED = 2.0             # Clears 1.29 m/s vertical rate at 2.0 m/s on 40-deg downslopes without lag dropout
FRESH_HEIGHT_MAX_REF_LAG = 0.26              # Keeps CroppedGroundHeight active across 24 cm step drops (fixes DN24 32.2 cm clr sag)
FRESH_HEIGHT_MIN_NORMAL_COS = math.cos(math.radians(45.0))
FRESH_OBSTACLE_TROT_WEIGHT = 0.18            # Gentle diagonal step nudge without rewarding prolonged 40% double-airborne "踩空" hovering
FRESH_OBSTACLE_STRIDE_WEIGHT = 2.0           # Bounded step clearance bonus eliminating mid-air hover-farming & 19.7% Step-1 belly slams
FRESH_OBSTACLE_STRIDE_MIN_S = 0.12           # Filters <120 ms riser-scuffing micro-hops
FRESH_OBSTACLE_STRIDE_MAX_S = 0.24           # Caps stride air-time bonus at 0.24 s (crisp step-over, zero reward for >0.30 s air dangling)

# Exact outdoor/GB randomized stair treads (m), bidirectional wide corridors, oblique entry, and bounded boxes drop
STAIR_STEP_WIDTH_DEFAULT = 0.30
STAIR_STEP_WIDTH_RANGE = (0.22, 0.35)
LONG_STAIR_STEP_WIDTH_RANGE = (0.24, 0.34)
WIDE_STAIR_STEP_WIDTH_RANGE = (0.35, 1.10)
CORRIDOR_STAIR_HEIGHT_JITTER = 0.15
STAIR_PYRAMID_BORDER_WIDTH_M = 0.50
STAIR_PYRAMID_PLATFORM_WIDTH_M = 2.20
PURE_YAW_STAIR_MIN_WZ_RAD_S = 0.08           # Lower spin activation gate on stairs so initial step-up yaw breaking gets immediate lift reward
PURE_YAW_STAIR_SCALE = 2.5                   # Strong 2.5x stair spot-yaw wheel-lift & rotation incentive breaking cross-slope riser lock (flat stays 1.0x)
PURE_YAW_STAIR_TARGET_LIFT_M = 0.22          # High 22 cm uphill wheel retraction target on stairs clearing 17-24 cm risers (flat stays 6.5 cm)
PURE_YAW_STAIR_MAX_LIFT_M = 0.28             # 28 cm stair wheel-lift cap unlocking 24 cm steep-stair step-over clearance (flat stays 9 cm)
PURE_YAW_STAIR_MOVING_SCALE = 1.00           # Full 1.0x diagonal high-lift trot on moving stair turns (|cmd_wz|>=0.25) lifting gentle 0.5 & 24 cm turns
PURE_YAW_STAIR_LATERAL_SCALE = 1.60          # v0.0.19i Plan A: Diagonal-trot wheel-lift bonus strictly on stairs when |cmd_vy| >= 0.20 (0 at vy=0)
PURE_YAW_SLOPE_SCALE = 0.65                  # Consistent 0.65x pitched diagonal-trot pure-yaw on slopes/crossfall eliminating 10:1 blind-Student slope-vs-stair lock
STAIR_OBLIQUE_SPAWN_PROB = 0.25
STAIR_OBLIQUE_MAX_RAD = math.radians(12.0)
STAIR_CROSS_SLOPE_YAW_SPAWN_PROB = 0.16      # 16% full [-pi, +pi] pyramid-stair yaw spawn bootstrapping 30-90 deg oblique climbs & 180-deg mid-stair yaw
RAMP_STAIR_OBLIQUE_MAX_RAD = math.radians(12.0)
BOXES_MAX_ADJACENT_DROP_M = 0.20

# Stair command bounds, hold time, and 18-terrain 32-column allocation (v0.0.13c boosts stairs 40.6% -> 56.3%; 16384/32=512 exact; dynamic agent adapts live)
STAIR_COMMAND_RANGES = {
    "lin_vel_x": (-2.50, 2.50),
    "lin_vel_y": (-0.5, 0.5),
    "ang_vel_yaw": (-1.4, 1.4),
}
STAIR_HIGHSPEED_VX_THRESHOLD_MPS = 1.02  # v0.0.19o: Speed-aware stair headroom threshold (normal <=1.0 m/s 100% untouched)
STAIR_COMMAND_RESAMPLING_TIME_S = 10.0
STAIR_STALL_PROGRESS_RATIO = 0.42  # Allows steady wet-tile (mu=0.30-0.45) climbing without false curriculum demotion

FRESH_TERRAIN_NUM_COLS = 32
FRESH_TERRAIN_COL_COUNTS: dict[str, int] = {
    "flat": 4,
    "pyramid_stairs": 3,
    "pyramid_stairs_inv": 3,
    "long_stairs_up": 1,
    "wide_stairs_up": 1,
    "wide_stairs_down": 1,
    "taishan_irregular_stairs": 1,
    "ramp_stair_split_up": 1,
    "ramp_stair_split_down": 1,
    "single_curb_step": 1,
    "ramp_jump_drop": 2,
    "mountain_platform_gap": 1,
    "mountain_boulder_log": 1,
    "mountain_scree_slope": 1,
    "mountain_narrow_bridge": 1,
    "boxes": 1,
    "random_rough": 1,
    "hf_pyramid_slope": 1,
    "hf_pyramid_slope_inv": 1,
    "crossfall": 1,
    "skew_threshold": 1,
    "shallow_gutter": 1,
    "offset_pavers": 1,
    "wave": 1,
}
FRESH_TERRAIN_PROPORTIONS: dict[str, float] = {
    name: cols / float(FRESH_TERRAIN_NUM_COLS) for name, cols in FRESH_TERRAIN_COL_COUNTS.items()
}
# Immutable static env-share multipliers applied once at iter=0 (0% mesh change, 0% mid-run mutation):
# ~22.6% flat + ~46.5% stairs (incl. Taishan) + ~21.5% ramp/gap/boulder-log/scree/bridge + ~9.4% slopes/rough/crossfall.
STATIC_TERRAIN_ENV_MULTIPLIERS: dict[str, float] = {
    "flat": 2.95,
    "pyramid_stairs": 2.10,
    "pyramid_stairs_inv": 2.25,
    "long_stairs_up": 2.70,
    "wide_stairs_up": 2.20,
    "wide_stairs_down": 1.15,
    "taishan_irregular_stairs": 2.10,
    "ramp_stair_split_up": 0.65,
    "ramp_stair_split_down": 0.65,
    "single_curb_step": 2.00,
    "ramp_jump_drop": 1.30,
    "mountain_platform_gap": 0.0,
    "mountain_boulder_log": 1.40,
    "mountain_scree_slope": 1.55,
    "mountain_narrow_bridge": 0.90,
    "hf_pyramid_slope": 3.10,
    "hf_pyramid_slope_inv": 3.10,
    "crossfall": 0.40,
    "boxes": 0.40,
    "random_rough": 0.40,
    "skew_threshold": 0.40,
    "shallow_gutter": 0.40,
    "offset_pavers": 0.40,
    "wave": 0.40,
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
    "long_stairs_up": "long_stairs_up",
    "wide_stairs_up": "wide_stairs_up",
    "wide_stairs_down": "wide_stairs_down",
    "taishan_irregular_stairs": "taishan_irregular_stairs",
    "ramp_stair_split_up": "ramp_stair_split_up",
    "ramp_stair_split_down": "ramp_stair_split_down",
    "single_curb_step": "single_curb_step",
    "ramp_jump_drop": "ramp_jump_drop",
    "mountain_platform_gap": "mountain_platform_gap",
    "mountain_boulder_log": "mountain_boulder_log",
    "mountain_scree_slope": "mountain_scree_slope",
    "mountain_narrow_bridge": "mountain_narrow_bridge",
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
    entropy_init: float | None = None,
    entropy_final: float = ENTROPY_COEF_FINAL,
    desired_kl_init: float = DESIRED_KL_INIT,
    desired_kl_final: float = DESIRED_KL_FINAL,
    student_lr_init: float = STUDENT_ENC_LR_INIT,
    student_lr_final: float = STUDENT_ENC_LR_FINAL,
) -> tuple[float, float, float]:
    """Linearly anneal PPO entropy_coef, desired_kl, and student encoder LR in late fine-tuning.

    On warmstart runs (``prior_updates > 0``), uses ``WARMSTART_ENTROPY_COEF`` (0.003) and anneals
    across ``[200, 1800]`` to prevent action-std runaway while adapting to new terrains/rewards.
    Fresh runs start at ``ENTROPY_COEF`` (0.005) and anneal past ``[15000, 35000]``.
    """
    it = max(0.0, float(local_iteration))
    if not math.isfinite(it):
        raise ValueError(f"local_iteration must be finite, got {local_iteration!r}")
    if int(prior_updates) > 0:
        ent_start = float(WARMSTART_ENTROPY_COEF if entropy_init is None else entropy_init)
        start = float(ENTROPY_ANNEAL_START_LOCAL_ITER)
        end = float(ENTROPY_ANNEAL_END_LOCAL_ITER)
    else:
        ent_start = float(ENTROPY_COEF if entropy_init is None else entropy_init)
        start = float(ENTROPY_ANNEAL_FRESH_START_ITER)
        end = float(ENTROPY_ANNEAL_FRESH_END_ITER)
    alpha = max(0.0, min(1.0, (it - start) / max(end - start, 1.0)))
    if alpha <= 0.0:
        return ent_start, float(desired_kl_init), float(student_lr_init)
    if alpha >= 1.0:
        return float(entropy_final), float(desired_kl_final), float(student_lr_final)
    ent = ent_start + alpha * (float(entropy_final) - ent_start)
    kl = float(desired_kl_init) + alpha * (float(desired_kl_final) - float(desired_kl_init))
    stu_lr = float(student_lr_init) + alpha * (float(student_lr_final) - float(student_lr_init))
    return ent, kl, stu_lr


def scheduled_warmstart_protection(
    local_iteration: int | float,
    base_mirror_coef: float = SYMMETRY_MIRROR_LOSS_COEF,
    *,
    lr_cap: float = WARMSTART_LR_CAP,
    lr_cap_iters: int = WARMSTART_LR_CAP_ITERS,
    stu_lr_start: float = WARMSTART_STUDENT_ENC_LR_START,
    stu_lr_peak: float = WARMSTART_STUDENT_ENC_LR_PEAK,
    stu_lr_final: float = WARMSTART_STUDENT_ENC_LR_FINAL,
    stu_warmup_iters: int = WARMSTART_STUDENT_ENC_WARMUP_ITERS,
    mirror_warmup_iters: int = WARMSTART_MIRROR_WARMUP_ITERS,
    anneal_start: int = ENTROPY_ANNEAL_START_LOCAL_ITER,
    anneal_end: int = ENTROPY_ANNEAL_END_LOCAL_ITER,
) -> tuple[float | None, float, float]:
    """Return ``(actor_lr_cap, student_enc_lr, mirror_loss_coef)`` for warmstarted runs.

    Eliminates cold-Adam it=1..15 warmstart shock (KL=23.21 actor scramble and it=5 Student MoE
    router flip stu_m=38.15) while keeping ``scheduled_ppo_hyperparams`` backward-compatible.
    """
    it = max(0.0, float(local_iteration))
    if not math.isfinite(it):
        raise ValueError(f"local_iteration must be finite, got {local_iteration!r}")
    actor_cap = float(lr_cap) if (int(lr_cap_iters) > 0 and it < float(lr_cap_iters)) else None
    if int(stu_warmup_iters) > 0 and it < float(stu_warmup_iters):
        w = it / float(stu_warmup_iters)
        stu_lr = float(stu_lr_start) + w * (float(stu_lr_peak) - float(stu_lr_start))
    elif it <= float(anneal_start):
        stu_lr = float(stu_lr_peak)
    else:
        alpha = max(0.0, min(1.0, (it - float(anneal_start)) / max(float(anneal_end) - float(anneal_start), 1.0)))
        stu_lr = float(stu_lr_peak) + alpha * (float(stu_lr_final) - float(stu_lr_peak))
    if int(mirror_warmup_iters) > 0 and it < float(mirror_warmup_iters):
        mir = float(base_mirror_coef) * (it / float(mirror_warmup_iters))
    else:
        mir = float(base_mirror_coef)
    return actor_cap, stu_lr, mir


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
    terrain_length: float | torch.Tensor,
    terminated: torch.Tensor,
    projected_move_distance: torch.Tensor,
    commanded_move_distance: torch.Tensor,
    min_commanded_distance: float = 1.0,
    stall_progress_ratio: float | torch.Tensor = 0.5,
    maneuver_mask: torch.Tensor | None = None,
    maneuver_promote_ratio: float = STAIR_MANEUVER_PROMOTE_PROGRESS_RATIO,
    stall_exempt_mask: torch.Tensor | None = None,
    stall_commanded_move_distance: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Yaw-aware clean-climb curriculum rule (ported from lope_rl_lab).

    Promotion requires crossing half the usable tile length without early termination, OR (when a
    mid-stair stop/reversal/spot-yaw maneuver deliberately prevented net origin displacement)
    faithfully tracking at least ``maneuver_promote_ratio`` of commanded XY distance without falling.
    Demotion triggers on early termination (falls/leg-contact failure) or genuine stalling along the
    commanded XY direction, preventing false demotions on curved yaw paths, mid-stair reversals,
    steady wet-tile climbing, or physically unclimbed low-friction slope episodes (mu < tan(theta)).
    """
    move_up = (maximum_distance > (terrain_length / 2.0)) & (~terminated)
    stall_cmd = commanded_move_distance if stall_commanded_move_distance is None else stall_commanded_move_distance
    stalled = (stall_cmd >= min_commanded_distance) & (
        projected_move_distance < stall_cmd * stall_progress_ratio
    )
    if maneuver_mask is not None:
        m_mask = maneuver_mask.to(device=move_up.device, dtype=torch.bool)
        maneuver_up = (
            m_mask
            & (~terminated)
            & (commanded_move_distance >= min_commanded_distance)
            & (projected_move_distance >= commanded_move_distance * float(maneuver_promote_ratio))
        )
        move_up = move_up | maneuver_up
        # Never demote a non-terminated episode whose XY distance was reduced by an injected
        # mid-stair e-stop, reversal, or 180-deg spot-yaw maneuver (prevents L5->L2 collapse).
        stalled = stalled & (~m_mask)
    if stall_exempt_mask is not None:
        ex_mask = stall_exempt_mask.to(device=move_up.device, dtype=torch.bool)
        stalled = stalled & (~ex_mask)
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
    """Fixed per-episode integer-step action delay buffer with optional CAN TX packet-drop hold."""

    def __init__(
        self,
        num_envs: int,
        action_dim: int,
        max_delay_steps: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
        shared_lags: torch.Tensor | None = None,
        packet_drop_prob: float = 0.0,
    ):
        if num_envs <= 0 or action_dim <= 0:
            raise ValueError("num_envs and action_dim must be positive")
        if max_delay_steps < 0:
            raise ValueError("max_delay_steps must be non-negative")
        drop_p = float(packet_drop_prob)
        if not math.isfinite(drop_p) or not (0.0 <= drop_p < 1.0):
            raise ValueError(f"packet_drop_prob must be in [0, 1), got {packet_drop_prob!r}")
        self.num_envs = int(num_envs)
        self.action_dim = int(action_dim)
        self.max_delay_steps = int(max_delay_steps)
        self.packet_drop_prob = drop_p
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
        if self.packet_drop_prob > 0.0:
            self._last_output = torch.zeros(self.num_envs, self.action_dim, device=self.device, dtype=self.dtype)
        else:
            self._last_output = None

    @property
    def lags(self) -> torch.Tensor:
        return self._lags

    def set_lags(self, lags: torch.Tensor) -> None:
        if lags.shape != (self.num_envs,):
            raise ValueError(f"Expected lags shape ({self.num_envs},), got {tuple(lags.shape)}")
        self._lags.copy_(lags.to(device=self.device, dtype=torch.long).clamp(0, self.max_delay_steps))

    def reset(self, env_ids=None, *, resample_lag: bool = True) -> None:
        if self.max_delay_steps == 0 and self.packet_drop_prob <= 0.0:
            return
        if env_ids is None or isinstance(env_ids, slice):
            ids = slice(None) if env_ids is None else env_ids
            count = len(range(*ids.indices(self.num_envs)))
        else:
            ids = env_ids
            count = len(ids)
        if self._history is not None:
            self._history[ids] = 0.0
        self._step_count[ids] = 0
        if self._last_output is not None:
            self._last_output[ids] = 0.0
        if self.max_delay_steps > 0 and resample_lag and count > 0:
            self._lags[ids] = torch.randint(
                0, self.max_delay_steps + 1, (count,), device=self.device, dtype=torch.long
            )

    def compute(self, raw_action: torch.Tensor) -> torch.Tensor:
        if self.max_delay_steps == 0 and self.packet_drop_prob <= 0.0:
            return raw_action
        if raw_action.shape != (self.num_envs, self.action_dim):
            raise ValueError(
                f"Expected raw_action shape ({self.num_envs}, {self.action_dim}), got {tuple(raw_action.shape)}"
            )
        if self.max_delay_steps > 0:
            self._history[:, :-1] = self._history[:, 1:].clone()
            self._history[:, -1] = raw_action
            eff_lag = torch.minimum(self._lags, self._step_count)
            slot = self.max_delay_steps - eff_lag
            out = self._history[self._env_aranges, slot]
        else:
            out = raw_action
        if self.packet_drop_prob > 0.0:
            drop_mask = (self._step_count > 0) & (
                torch.rand(self.num_envs, device=self.device) < self.packet_drop_prob
            )
            out = torch.where(drop_mask.unsqueeze(1), self._last_output, out)
            self._last_output.copy_(out)
        self._step_count.add_(1)
        return out


@torch.jit.script
def _clamp_wheel_back_emf_kernel(
    vel_target: torch.Tensor,
    joint_vel: torch.Tensor,
    damping: torch.Tensor,
    effort_limit: torch.Tensor,
    nominal_effort_limit: float,
    sat_ratio: float,
    inv_vmax: float,
) -> torch.Tensor:
    tau_lim = effort_limit.clamp_min(0.0)
    sat = tau_lim * sat_ratio
    # Couple battery undervoltage sag to back-EMF no-load speed (exact 1.0x at nominal effort_limit).
    v_ratio = (tau_lim / nominal_effort_limit).clamp(0.75, 1.05)
    v_norm = joint_vel * (inv_vmax / v_ratio)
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
    Couples undervoltage effort sag to proportional no-load speed reduction while staying
    bit-identical at nominal ``effort_limit == nominal_effort_limit``.
    """
    if nominal_effort_limit <= 0.0 or saturation_effort <= 0.0 or no_load_velocity <= 0.0:
        raise ValueError("Wheel DC-motor nominal_effort_limit, saturation_effort, and no_load_velocity must be positive")
    return _clamp_wheel_back_emf_kernel(
        vel_target,
        joint_vel,
        damping,
        effort_limit,
        float(nominal_effort_limit),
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

    # 5. Stationary yaw spin: vx=vy=0, |wz| in [PURE_YAW_SPIN_MIN_RAD_S, PURE_YAW_SPIN_MAX_RAD_S],
    #    with 65% focused on the high-rate full-stick band [1.3, 2.2] rad/s in symmetric +- directions.
    if spin_mask.any():
        k_spin = int(spin_mask.sum())
        spin_dir = torch.where(torch.rand(k_spin, device=device, dtype=dtype) < 0.5, -1.0, 1.0)
        hi_band = torch.rand(k_spin, device=device, dtype=dtype) < 0.65
        mid = min(1.3, float(PURE_YAW_SPIN_MAX_RAD_S))
        low_mag = PURE_YAW_SPIN_MIN_RAD_S + (mid - PURE_YAW_SPIN_MIN_RAD_S) * torch.rand(k_spin, device=device, dtype=dtype)
        high_mag = mid + (PURE_YAW_SPIN_MAX_RAD_S - mid) * torch.rand(k_spin, device=device, dtype=dtype)
        spin_mag = torch.where(hi_band, high_mag, low_mag)
        out[spin_mask, 0] = 0.0
        out[spin_mask, 1] = 0.0
        out[spin_mask, 2] = (spin_dir * spin_mag).clamp(wz_lo[spin_mask], wz_hi[spin_mask])

    return out


def sample_stair_maneuver_commands(
    prev_cmd: torch.Tensor,
    ranges: torch.Tensor,
    *,
    submix_probs: tuple[float, float, float, float] = (0.14, 0.20, 0.32, 0.34),
) -> torch.Tensor:
    """Sample real mid-stair operator maneuvers directly from ``prev_cmd`` (bypassing upstream invert bug).

    Default mix ``(stop, reverse, spot_yaw, curve_creep) = (0.14, 0.20, 0.32, 0.34)``; dynamically
    adjustable at runtime via ``dynamic_weights.json`` when MuJoCo highlights specific gaps.
    Slot 3 (``spot_yaw``) covers both gentle micro-yaw (0.40-0.80 rad/s) and full-stick (0.80-1.40 rad/s);
    Slot 4 (``curve_creep``) allocates 78% to active mid-stair moving curve/S-turns (``vx in [0.35, 0.75]``,
    ``|wz| in [0.40, 1.35]``, reversing prior yaw sign for real S-curves) and 22% to slow 0.12-0.25 m/s creep.
    """
    n = prev_cmd.shape[0]
    if n == 0:
        return prev_cmd.clone()
    device, dtype = prev_cmd.device, prev_cmd.dtype
    p0, p1, p2, p3 = (max(0.0, float(v)) for v in submix_probs)
    psum = p0 + p1 + p2 + p3
    if psum <= 0.0:
        p0, p1, p2, p3, psum = 0.14, 0.20, 0.32, 0.34, 1.0
    t_stop = p0 / psum
    t_rev = t_stop + p1 / psum
    t_yaw = t_rev + p2 / psum

    u = torch.rand(n, device=device, dtype=dtype)
    out = torch.zeros_like(prev_cmd)

    vx_lo, vx_hi = ranges[:, 0, 0], ranges[:, 0, 1]
    wz_lo, wz_hi = ranges[:, 2, 0], ranges[:, 2, 1]

    stop_mask = u < t_stop
    rev_mask = (u >= t_stop) & (u < t_rev)
    yaw_mask = (u >= t_rev) & (u < t_yaw)
    curve_creep_mask = ~(stop_mask | rev_mask | yaw_mask)

    # 1. Hard mid-stair e-stop
    out[stop_mask] = 0.0

    # 2. True instant mid-stair reversal (+vx <-> -vx)
    if rev_mask.any():
        k = int(rev_mask.sum())
        prev_vx = prev_cmd[rev_mask, 0]
        rand_sign = torch.where(torch.rand(k, device=device, dtype=dtype) < 0.5, -1.0, 1.0)
        opp_sign = torch.where(prev_vx.abs() > 0.15, -torch.sign(prev_vx), rand_sign)
        mag_frac = 0.55 + 0.40 * torch.rand(k, device=device, dtype=dtype)
        cap = torch.where(opp_sign >= 0.0, vx_hi[rev_mask], -vx_lo[rev_mask]).clamp(min=0.0)
        out[rev_mask, 0] = (opp_sign * mag_frac * cap).clamp(vx_lo[rev_mask], vx_hi[rev_mask])

    # 3. Controllable mid-stair spot yaw turn: 45% gentle micro-yaw (0.40-0.80) + 55% full-stick (0.80-1.40)
    if yaw_mask.any():
        k = int(yaw_mask.sum())
        y_dir = torch.where(torch.rand(k, device=device, dtype=dtype) < 0.5, -1.0, 1.0)
        hi_band = torch.rand(k, device=device, dtype=dtype) < 0.55
        y_low = 0.40 + 0.40 * torch.rand(k, device=device, dtype=dtype)
        y_hi = 0.80 + 0.60 * torch.rand(k, device=device, dtype=dtype)
        y_mag = torch.where(hi_band, y_hi, y_low)
        out[yaw_mask, 2] = (y_dir * y_mag).clamp(wz_lo[yaw_mask], wz_hi[yaw_mask])

    # 4. Active mid-stair moving curve / S-turn (75%) + slow creep (25%)
    if curve_creep_mask.any():
        k = int(curve_creep_mask.sum())
        prev_vx = prev_cmd[curve_creep_mask, 0]
        prev_wz = prev_cmd[curve_creep_mask, 2]
        rand_sign = torch.where(torch.rand(k, device=device, dtype=dtype) < 0.75, 1.0, -1.0)
        c_sign = torch.where(prev_vx.abs() > 0.10, torch.sign(prev_vx), rand_sign)
        is_curve = torch.rand(k, device=device, dtype=dtype) < 0.78
        curve_vx = 0.35 + 0.40 * torch.rand(k, device=device, dtype=dtype)
        creep_vx = 0.12 + 0.13 * torch.rand(k, device=device, dtype=dtype)
        c_mag = torch.where(is_curve, curve_vx, creep_vx)
        out[curve_creep_mask, 0] = (c_sign * c_mag).clamp(vx_lo[curve_creep_mask], vx_hi[curve_creep_mask])

        rand_wz_sign = torch.where(torch.rand(k, device=device, dtype=dtype) < 0.5, -1.0, 1.0)
        wz_sign = torch.where(prev_wz.abs() > 0.25, -torch.sign(prev_wz), rand_wz_sign)
        curve_wz = wz_sign * (0.40 + 0.95 * torch.rand(k, device=device, dtype=dtype))
        out[curve_creep_mask, 2] = torch.where(is_curve, curve_wz, torch.zeros_like(curve_wz)).clamp(
            wz_lo[curve_creep_mask], wz_hi[curve_creep_mask]
        )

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
    split_prob: float = 0.0,
    left_shape_mask: torch.Tensor | None = None,
    right_shape_mask: torch.Tensor | None = None,
    split_low_range: tuple[float, float] = SPLIT_FRICTION_LOW_RANGE,
    split_high_range: tuple[float, float] = SPLIT_FRICTION_HIGH_RANGE,
    low_prob_per_env: torch.Tensor | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample a shared per-env floor friction mixture (uniform low-mu + L/R split-mu + normal grip).

    Every wheel/link in a uniform environment experiences the same underlying surface regime so all 4
    wheels feel wet ceramic/nosing (``low_range``) simultaneously, while ``split_prob`` environments
    assign one side (left or right) to ``split_low_range`` and the opposite side to ``split_high_range``
    to train real-world half-wet / tactile-strip asymmetric slip recovery.
    """
    n_env = int(num_envs)
    n_shp = int(num_shapes)
    if n_env < 0 or n_shp < 0:
        raise ValueError(f"num_envs and num_shapes must be non-negative, got {(n_env, n_shp)}")
    p_low = float(low_prob)
    p_split = float(split_prob)
    if not (0.0 <= p_low <= 1.0) or not (0.0 <= p_split <= 1.0) or (p_low + p_split > 1.0 + 1.0e-9):
        raise ValueError(f"low_prob and split_prob must be in [0, 1] with sum <= 1, got {(low_prob, split_prob)!r}")
    lo_a, lo_b = float(low_range[0]), float(low_range[1])
    hi_a, hi_b = float(high_range[0]), float(high_range[1])
    sl_a, sl_b = float(split_low_range[0]), float(split_low_range[1])
    sh_a, sh_b = float(split_high_range[0]), float(split_high_range[1])
    jit_a, jit_b = float(shape_jitter[0]), float(shape_jitter[1])
    c_lo, c_hi = float(clamp_range[0]), float(clamp_range[1])
    if (
        lo_a > lo_b or hi_a > hi_b or sl_a > sl_b or sh_a > sh_b
        or jit_a > jit_b or c_lo > c_hi or lo_a <= 0.0 or sl_a <= 0.0 or jit_a <= 0.0
    ):
        raise ValueError("Invalid friction or jitter bounds")
    if n_env == 0 or n_shp == 0:
        return torch.empty((n_env, n_shp), device=device, dtype=dtype)

    regime_u = torch.rand((n_env, 1), device=device, dtype=dtype)
    if low_prob_per_env is not None:
        p_low_t = low_prob_per_env.to(device=device, dtype=dtype).view(n_env, 1)
        if bool((p_low_t < 0.0).any()) or bool(((p_low_t + p_split) > 1.0 + 1.0e-9).any()):
            raise ValueError("low_prob_per_env must satisfy 0 <= p_low and p_low + split_prob <= 1")
    else:
        p_low_t = p_low
    is_low = regime_u < p_low_t
    low_mu = lo_a + (lo_b - lo_a) * torch.rand((n_env, 1), device=device, dtype=dtype)
    high_mu = hi_a + (hi_b - hi_a) * torch.rand((n_env, 1), device=device, dtype=dtype)
    env_mu = torch.where(is_low, low_mu, high_mu).expand(n_env, n_shp).clone()

    if p_split > 0.0 and left_shape_mask is not None and right_shape_mask is not None:
        l_mask = left_shape_mask.to(device=device, dtype=torch.bool).view(1, n_shp)
        r_mask = right_shape_mask.to(device=device, dtype=torch.bool).view(1, n_shp)
        if bool(l_mask.any()) and bool(r_mask.any()):
            is_split = (regime_u >= p_low_t) & (regime_u < (p_low_t + p_split))
            if bool(is_split.any()):
                left_is_slick = torch.rand((n_env, 1), device=device, dtype=dtype) < 0.5
                s_low = sl_a + (sl_b - sl_a) * torch.rand((n_env, 1), device=device, dtype=dtype)
                s_high = sh_a + (sh_b - sh_a) * torch.rand((n_env, 1), device=device, dtype=dtype)
                l_val = torch.where(left_is_slick, s_low, s_high)
                r_val = torch.where(left_is_slick, s_high, s_low)
                env_mu = torch.where(is_split & l_mask, l_val, env_mu)
                env_mu = torch.where(is_split & r_mask, r_val, env_mu)

    jitter = jit_a + (jit_b - jit_a) * torch.rand((n_env, n_shp), device=device, dtype=dtype)
    return (env_mu * jitter).clamp(min=c_lo, max=c_hi)


# Exact Thunder V5 URDF kinematic constants (FR, FL, RR, RL) for Scheme A analytical IK (<0.01 mm FK error).
_IK_S_F = (+1.0, +1.0, -1.0, -1.0)
_IK_S_L = (-1.0, +1.0, -1.0, +1.0)
_IK_AX_H = (-1.0, -1.0, +1.0, +1.0)
_IK_AX_TC = (+1.0, -1.0, +1.0, -1.0)
_IK_HIP_X = 0.2495
_IK_HIP_Y = 0.0650
_IK_HIP_Z = 0.08105
_IK_THIGH_DX = 0.0780
_IK_L_LAT = 0.0795 + 0.0716 + 0.07529  # 0.22639 m exact hip-to-foot lateral offset (Y-invariant under thigh/calf)
_IK_V1_X = -0.24659
_IK_V1_Z = -0.04115
_IK_V2_X = +0.24081
_IK_V2_Z = +0.03010
_IK_L1 = math.hypot(_IK_V1_X, _IK_V1_Z)
_IK_L2 = math.hypot(_IK_V2_X, _IK_V2_Z)
_IK_P_NOM_B = (
    (+0.36285, -0.24029, -0.35630),
    (+0.36285, +0.24030, -0.35630),
    (-0.36285, -0.24029, -0.35630),
    (-0.36285, +0.24030, -0.35630),
)
_IK_PAIR_OFFSET = (0.0, 0.5, 0.5, 0.0)
_IK_CONST_CACHE: dict[tuple, tuple[torch.Tensor, ...]] = {}


def _ik_consts(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    key = (device, dtype)
    cached = _IK_CONST_CACHE.get(key)
    if cached is None:
        sf = torch.tensor(_IK_S_F, device=device, dtype=dtype)
        sl = torch.tensor(_IK_S_L, device=device, dtype=dtype)
        ax_h = torch.tensor(_IK_AX_H, device=device, dtype=dtype)
        ax_tc = torch.tensor(_IK_AX_TC, device=device, dtype=dtype)
        psi1_0 = torch.atan2(torch.full_like(sf, -_IK_V1_Z), _IK_V1_X * sf)
        psi2_0 = torch.atan2(torch.full_like(sf, -_IK_V2_Z), _IK_V2_X * sf)
        p_nom = torch.tensor(_IK_P_NOM_B, device=device, dtype=dtype)
        pair_off = torch.tensor(_IK_PAIR_OFFSET, device=device, dtype=dtype)
        cached = (sf, sl, ax_h, ax_tc, psi1_0, psi2_0, p_nom, pair_off)
        _IK_CONST_CACHE[key] = cached
    return cached


def thunder_v5_analytical_ik(foot_pos_b: torch.Tensor) -> torch.Tensor:
    """Exact closed-form 3-DOF analytical IK for Thunder V5 X-pose (><) branch.

    Maps body-frame wheel center targets ``[..., 4, 3]`` in canonical ``(FR, FL, RR, RL)`` order
    to ``[..., 12]`` leg joint angles ``(fr_h, fr_t, fr_c, fl_h, ..., rl_c)`` with <0.01 mm FK error.
    """
    sf, sl, ax_h, ax_tc, psi1_0, psi2_0, _, _ = _ik_consts(foot_pos_b.device, foot_pos_b.dtype)
    rx = foot_pos_b[..., 0] - _IK_HIP_X * sf
    ry = foot_pos_b[..., 1] - _IK_HIP_Y * sl
    rz = foot_pos_b[..., 2] - _IK_HIP_Z

    y_h = _IK_L_LAT * sl
    z_h = -torch.sqrt((ry * ry + rz * rz - y_h * y_h).clamp_min(1.0e-6))
    d_th = torch.atan2(rz, ry) - torch.atan2(z_h, y_h)
    theta_h = torch.atan2(torch.sin(d_th), torch.cos(d_th))
    q_hip = ax_h * theta_h

    u = rx - _IK_THIGH_DX * sf
    w = -z_h
    d = torch.hypot(u, w).clamp(min=abs(_IK_L1 - _IK_L2) + 1.0e-4, max=_IK_L1 + _IK_L2 - 1.0e-4)
    cos_b = ((d * d - _IK_L1 * _IK_L1 - _IK_L2 * _IK_L2) / (2.0 * _IK_L1 * _IK_L2)).clamp(-1.0 + 1.0e-6, 1.0 - 1.0e-6)
    psi_rel = -sf * torch.acos(cos_b)

    psi_target = torch.atan2(w, u)
    psi1 = psi_target - torch.atan2(_IK_L2 * torch.sin(psi_rel), _IK_L1 + _IK_L2 * torch.cos(psi_rel))
    psi2 = psi1 + psi_rel

    dt1 = psi1 - psi1_0
    theta_t = torch.atan2(torch.sin(dt1), torch.cos(dt1))
    dt2 = (psi2 - psi2_0) - theta_t
    theta_c = torch.atan2(torch.sin(dt2), torch.cos(dt2))

    q_thigh = ax_tc * theta_t
    q_calf = ax_tc * theta_c
    calf_sign = ax_tc * sf
    signed_c = q_calf * calf_sign
    signed_c = torch.where(signed_c < 0.0, signed_c + 2.0 * math.pi, signed_c)
    q_calf = signed_c * calf_sign
    return torch.stack((q_hip, q_thigh, q_calf), dim=-1).reshape(*foot_pos_b.shape[:-2], 12)


def compute_omni_gait_reference(
    phi: torch.Tensor,
    vy: torch.Tensor,
    wz: torch.Tensor,
    amp_scale: torch.Tensor | float = 1.0,
    min_freq_hz: float = OMNI_TROT_MIN_FREQ_HZ,
    max_freq_hz: float = OMNI_TROT_MAX_FREQ_HZ,
    min_duty: float = OMNI_TROT_MIN_DUTY,
    max_duty: float = OMNI_TROT_MAX_DUTY,
    min_lift_m: float = OMNI_TROT_MIN_LIFT_M,
    max_lift_m: float = OMNI_TROT_MAX_LIFT_M,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate 1:1 preview-identical speed-coupled omni diagonal trot reference trajectories.

    Returns ``(q_ref [N,12], z_lift_ref [N,4], is_stance [N,4], ph_legs [N,4], freq_hz [N], duty [N])``.
    """
    _, _, _, _, _, _, p_nom, pair_off = _ik_consts(phi.device, phi.dtype)
    s_demand = torch.maximum(vy.abs() / 1.0, wz.abs() / 2.0)
    u = ((s_demand - 0.10) / 0.90).clamp(0.0, 1.0)
    freq = float(min_freq_hz) + (float(max_freq_hz) - float(min_freq_hz)) * u
    duty = float(max_duty) - (float(max_duty) - float(min_duty)) * u
    lift = float(min_lift_m) + (float(max_lift_m) - float(min_lift_m)) * u
    t_stance = duty / freq.clamp_min(0.5)

    ph = (phi.unsqueeze(1) + pair_off.unsqueeze(0)) % 1.0
    d_exp = duty.unsqueeze(1)
    is_stance = ph < d_exp

    s_st = (ph / d_exp.clamp_min(0.1)).clamp(0.0, 1.0)
    s_sw = ((ph - d_exp) / (1.0 - d_exp).clamp_min(0.1)).clamp(0.0, 1.0)
    s_quint = 10.0 * s_sw.pow(3) - 15.0 * s_sw.pow(4) + 6.0 * s_sw.pow(5)
    phase_coeff = torch.where(is_stance, 0.5 - s_st, -0.5 + s_quint)

    amp = (
        amp_scale.to(device=phi.device, dtype=phi.dtype).unsqueeze(1)
        if isinstance(amp_scale, torch.Tensor)
        else float(amp_scale)
    )
    x_nom = p_nom[:, 0].unsqueeze(0)
    y_nom = p_nom[:, 1].unsqueeze(0)
    half_dx = (0.5 * t_stance.unsqueeze(1) * (-wz.unsqueeze(1) * y_nom)).clamp(-0.09, 0.09) * amp
    half_dy = (0.5 * t_stance.unsqueeze(1) * (vy.unsqueeze(1) + wz.unsqueeze(1) * x_nom)).clamp(-0.11, 0.11) * amp
    z_lift = torch.where(
        is_stance,
        torch.zeros_like(ph),
        lift.unsqueeze(1) * torch.sin(math.pi * s_sw).clamp_min(0.0).pow(1.25) * amp,
    )

    p_ref = p_nom.unsqueeze(0).expand(phi.shape[0], -1, -1).clone()
    p_ref[:, :, 0] = p_ref[:, :, 0] + 2.0 * phase_coeff * half_dx
    p_ref[:, :, 1] = p_ref[:, :, 1] + 2.0 * phase_coeff * half_dy
    p_ref[:, :, 2] = p_ref[:, :, 2] + z_lift
    q_ref = thunder_v5_analytical_ik(p_ref)
    return q_ref, z_lift, is_stance, ph, freq, duty


def sample_back_mounted_cargo_rigid_body(
    base_masses: np.ndarray,
    base_coms: np.ndarray,
    base_inertias: np.ndarray,
    *,
    empty_prob: float = BACK_CARGO_EMPTY_PROB,
    medium_prob: float = BACK_CARGO_MEDIUM_PROB,
    heavy_prob: float = BACK_CARGO_HEAVY_PROB,
    empty_mass_range_kg: tuple[float, float] = BACK_CARGO_EMPTY_MASS_RANGE_KG,
    empty_com_x_range_m: tuple[float, float] = BACK_CARGO_EMPTY_COM_X_RANGE_M,
    empty_com_y_range_m: tuple[float, float] = BACK_CARGO_EMPTY_COM_Y_RANGE_M,
    empty_com_z_range_m: tuple[float, float] = BACK_CARGO_EMPTY_COM_Z_RANGE_M,
    medium_mass_range_kg: tuple[float, float] = BACK_CARGO_MEDIUM_MASS_RANGE_KG,
    medium_box_l_range_m: tuple[float, float] = BACK_CARGO_MEDIUM_BOX_L_RANGE_M,
    medium_box_w_range_m: tuple[float, float] = BACK_CARGO_MEDIUM_BOX_W_RANGE_M,
    medium_box_h_range_m: tuple[float, float] = BACK_CARGO_MEDIUM_BOX_H_RANGE_M,
    medium_x_offset_range_m: tuple[float, float] = BACK_CARGO_MEDIUM_X_OFFSET_RANGE_M,
    medium_y_offset_range_m: tuple[float, float] = BACK_CARGO_MEDIUM_Y_OFFSET_RANGE_M,
    heavy_mass_range_kg: tuple[float, float] = BACK_CARGO_HEAVY_MASS_RANGE_KG,
    heavy_box_l_range_m: tuple[float, float] = BACK_CARGO_HEAVY_BOX_L_RANGE_M,
    heavy_box_w_range_m: tuple[float, float] = BACK_CARGO_HEAVY_BOX_W_RANGE_M,
    heavy_box_h_range_m: tuple[float, float] = BACK_CARGO_HEAVY_BOX_H_RANGE_M,
    heavy_x_offset_range_m: tuple[float, float] = BACK_CARGO_HEAVY_X_OFFSET_RANGE_M,
    heavy_y_offset_range_m: tuple[float, float] = BACK_CARGO_HEAVY_Y_OFFSET_RANGE_M,
    heavy_z_fill_offset_range_m: tuple[float, float] = BACK_CARGO_HEAVY_Z_FILL_OFFSET_RANGE_M,
    deck_top_z_m: float = BACK_CARGO_DECK_TOP_Z_M,
    base_inertia_jitter_range: tuple[float, float] = BACK_CARGO_BASE_INERTIA_JITTER_RANGE,
    seed: int = BACK_CARGO_SEED,
) -> dict[str, np.ndarray]:
    """Sample physically coupled 3-tier back-mounted cargo rigid-body properties via Steiner's theorem.

    Combines base chassis ``(m0, c0, I0)`` with a stratified mixture of:
      - Tier 0 (empty/light): small chassis mass/CoM tolerance around nominal 49.15 kg robot.
      - Tier 1 (medium back pack): solid cuboid sitting on ``deck_top_z_m`` (+5..+12 kg).
      - Tier 2 (heavy tall cargo box): solid cuboid sitting on ``deck_top_z_m`` (+12..+22 kg),
        producing exact combined mass, elevated CoM, and full 3x3 Steiner parallel-axis inertia.
    """
    m0 = np.asarray(base_masses, dtype=np.float64)
    c0 = np.asarray(base_coms, dtype=np.float64)
    I0 = np.asarray(base_inertias, dtype=np.float64)
    if m0.ndim != 1 or m0.shape[0] < 1:
        raise ValueError(f"base_masses must be 1D with >=1 world, got shape {m0.shape}")
    n = int(m0.shape[0])
    if c0.shape != (n, 3) or I0.shape != (n, 3, 3):
        raise ValueError(f"Expected base_coms ({n}, 3) and base_inertias ({n}, 3, 3), got {c0.shape} / {I0.shape}")
    if not (np.isfinite(m0).all() and np.isfinite(c0).all() and np.isfinite(I0).all()):
        raise ValueError("Base rigid-body properties must be finite.")
    if np.any(m0 <= 0.0):
        raise ValueError("Base masses must be strictly positive.")

    probs = np.array([float(empty_prob), float(medium_prob), float(heavy_prob)], dtype=np.float64)
    if np.any(probs < 0.0) or not np.isfinite(probs).all() or abs(float(probs.sum()) - 1.0) > 1e-6:
        raise ValueError(f"Tier probabilities must be non-negative and sum to 1.0, got {probs.tolist()}")

    def _chk_rng(name: str, r: tuple[float, float], pos: bool = False) -> tuple[float, float]:
        lo, hi = float(r[0]), float(r[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise ValueError(f"{name} must be finite and ordered, got {r!r}")
        if pos and lo <= 0.0:
            raise ValueError(f"{name} must be strictly positive, got {r!r}")
        return lo, hi

    em_lo, em_hi = _chk_rng("empty_mass_range_kg", empty_mass_range_kg)
    ex_lo, ex_hi = _chk_rng("empty_com_x_range_m", empty_com_x_range_m)
    ey_lo, ey_hi = _chk_rng("empty_com_y_range_m", empty_com_y_range_m)
    ez_lo, ez_hi = _chk_rng("empty_com_z_range_m", empty_com_z_range_m)
    mm_lo, mm_hi = _chk_rng("medium_mass_range_kg", medium_mass_range_kg, pos=True)
    ml_lo, ml_hi = _chk_rng("medium_box_l_range_m", medium_box_l_range_m, pos=True)
    mw_lo, mw_hi = _chk_rng("medium_box_w_range_m", medium_box_w_range_m, pos=True)
    mh_lo, mh_hi = _chk_rng("medium_box_h_range_m", medium_box_h_range_m, pos=True)
    mx_lo, mx_hi = _chk_rng("medium_x_offset_range_m", medium_x_offset_range_m)
    my_lo, my_hi = _chk_rng("medium_y_offset_range_m", medium_y_offset_range_m)
    hm_lo, hm_hi = _chk_rng("heavy_mass_range_kg", heavy_mass_range_kg, pos=True)
    hl_lo, hl_hi = _chk_rng("heavy_box_l_range_m", heavy_box_l_range_m, pos=True)
    hw_lo, hw_hi = _chk_rng("heavy_box_w_range_m", heavy_box_w_range_m, pos=True)
    hh_lo, hh_hi = _chk_rng("heavy_box_h_range_m", heavy_box_h_range_m, pos=True)
    hx_lo, hx_hi = _chk_rng("heavy_x_offset_range_m", heavy_x_offset_range_m)
    hy_lo, hy_hi = _chk_rng("heavy_y_offset_range_m", heavy_y_offset_range_m)
    hz_lo, hz_hi = _chk_rng("heavy_z_fill_offset_range_m", heavy_z_fill_offset_range_m)
    ij_lo, ij_hi = _chk_rng("base_inertia_jitter_range", base_inertia_jitter_range, pos=True)
    z_deck = float(deck_top_z_m)
    if not math.isfinite(z_deck):
        raise ValueError(f"deck_top_z_m must be finite, got {deck_top_z_m!r}")

    rng = np.random.default_rng(int(seed))

    # Stratified exact-ratio tier counts using largest-remainder allocation, then shuffled across worlds.
    exact = probs * n
    counts = np.floor(exact).astype(np.int64)
    rem = int(n - int(counts.sum()))
    if rem > 0:
        order = np.argsort(-(exact - counts), kind="stable")
        counts[order[:rem]] += 1
    tier_ids = np.repeat(np.array([0, 1, 2], dtype=np.int64), counts)
    rng.shuffle(tier_ids)

    I0_sym = 0.5 * (I0 + np.swapaxes(I0, -1, -2))
    s_jitter = rng.uniform(ij_lo, ij_hi, size=n)
    I0_jit = I0_sym * s_jitter[:, None, None]

    new_masses = np.empty(n, dtype=np.float64)
    new_coms = np.empty((n, 3), dtype=np.float64)
    new_inertias = np.empty((n, 3, 3), dtype=np.float64)
    payload_masses = np.zeros(n, dtype=np.float64)

    # Tier 0: empty / light chassis tolerance
    idx0 = np.flatnonzero(tier_ids == 0)
    if idx0.size > 0:
        dm = rng.uniform(em_lo, em_hi, size=idx0.size)
        m_t0 = np.maximum(m0[idx0] + dm, 0.5 * m0[idx0])
        dc = np.column_stack((
            rng.uniform(ex_lo, ex_hi, size=idx0.size),
            rng.uniform(ey_lo, ey_hi, size=idx0.size),
            rng.uniform(ez_lo, ez_hi, size=idx0.size),
        ))
        new_masses[idx0] = m_t0
        payload_masses[idx0] = m_t0 - m0[idx0]
        new_coms[idx0] = c0[idx0] + dc
        new_inertias[idx0] = I0_jit[idx0] * (m_t0 / m0[idx0])[:, None, None]

    eye3 = np.eye(3, dtype=np.float64)[None, :, :]

    def _fuse_box_tier(
        idx: np.ndarray,
        m_lo: float, m_hi: float,
        l_lo: float, l_hi: float,
        w_lo: float, w_hi: float,
        h_lo: float, h_hi: float,
        x_lo: float, x_hi: float,
        y_lo: float, y_hi: float,
        zf_lo: float, zf_hi: float,
    ) -> None:
        if idx.size == 0:
            return
        k = idx.size
        mp = rng.uniform(m_lo, m_hi, size=k)
        L = rng.uniform(l_lo, l_hi, size=k)
        W = rng.uniform(w_lo, w_hi, size=k)
        H = rng.uniform(h_lo, h_hi, size=k)
        xp = rng.uniform(x_lo, x_hi, size=k)
        yp = rng.uniform(y_lo, y_hi, size=k)
        zf = rng.uniform(zf_lo, zf_hi, size=k) if zf_lo < zf_hi else np.full(k, zf_lo, dtype=np.float64)
        zp = z_deck + 0.5 * H + zf
        cp = np.column_stack((xp, yp, zp))

        mb = m0[idx]
        cb = c0[idx]
        m_tot = mb + mp
        c_tot = (mb[:, None] * cb + mp[:, None] * cp) / m_tot[:, None]

        # Solid cuboid inertia about its own CoM
        Ip = np.zeros((k, 3, 3), dtype=np.float64)
        Ip[:, 0, 0] = mp * (W * W + H * H) / 12.0
        Ip[:, 1, 1] = mp * (L * L + H * H) / 12.0
        Ip[:, 2, 2] = mp * (L * L + W * W) / 12.0

        # Exact parallel-axis (Steiner) shift: mu_red * (||d||^2 I_3 - d d^T), d = cp - cb
        d = cp - cb
        d2 = np.sum(d * d, axis=1)
        mu_red = (mb * mp) / m_tot
        I_steiner = mu_red[:, None, None] * (d2[:, None, None] * eye3 - d[:, :, None] * d[:, None, :])
        I_tot = I0_jit[idx] + Ip + I_steiner
        I_tot = 0.5 * (I_tot + np.swapaxes(I_tot, -1, -2))

        new_masses[idx] = m_tot
        payload_masses[idx] = mp
        new_coms[idx] = c_tot
        new_inertias[idx] = I_tot

    _fuse_box_tier(
        np.flatnonzero(tier_ids == 1),
        mm_lo, mm_hi, ml_lo, ml_hi, mw_lo, mw_hi, mh_lo, mh_hi, mx_lo, mx_hi, my_lo, my_hi, 0.0, 0.0,
    )
    _fuse_box_tier(
        np.flatnonzero(tier_ids == 2),
        hm_lo, hm_hi, hl_lo, hl_hi, hw_lo, hw_hi, hh_lo, hh_hi, hx_lo, hx_hi, hy_lo, hy_hi, hz_lo, hz_hi,
    )

    # Guarantee every resulting inertia tensor is finite and strictly SPD before inverting.
    eig_min = float(np.linalg.eigvalsh(new_inertias).min())
    if not math.isfinite(eig_min) or eig_min <= 1e-6:
        raise ValueError(f"Resulting back-cargo inertia tensor not SPD (min eigenvalue={eig_min!r})")
    new_inv_inertias = np.linalg.inv(new_inertias)
    new_inv_inertias = 0.5 * (new_inv_inertias + np.swapaxes(new_inv_inertias, -1, -2))

    return {
        "tier_ids": tier_ids,
        "payload_masses": payload_masses,
        "new_masses": new_masses,
        "new_inv_masses": 1.0 / new_masses,
        "new_coms": new_coms,
        "new_inertias": new_inertias,
        "new_inv_inertias": new_inv_inertias,
    }
