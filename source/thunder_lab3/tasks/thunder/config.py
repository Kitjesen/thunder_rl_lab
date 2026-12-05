"""Pure-Python / NumPy / Torch constants and math helpers for Thunder Locomotion v0.0.1.

Kept free of Isaac Lab / Newton imports so every formula, curriculum rule,
IMU tilt-bias transform, and exact watertight stair mesh builder can be
unit-tested offline on any machine.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

# Release version, task & schema identifiers
VERSION = "0.2.6"
LOCOMOTION_TASK_ID = "Thunder-Locomotion-v0"
LEGACY_TASK_ID = "Thunder-Newpose-Newton3-v0"
EXPERIMENT_NAME = "thunder_locomotion"
TERRAIN_SCHEMA = "thunder_locomotion_v0_0_1"
PHYSICS_SCHEMA = "newton_mjwarp_triangle_v1"

# PPO / MoE-CTS anti-divergence, blind-student balance, tactile-reflex distillation, and active symmetry lock
ENTROPY_COEF = 0.005                   # Prevents scalar action noise std divergence (was 0.01 -> std 40.55)
TEACHER_ENV_RATIO = 0.40               # 60% blind Student / 40% tire-flush Teacher bootstraps stairs_up fast while keeping Student dominant
TEACHER_HEIGHT_SCAN_MAX_ABS_X = None   # Full +-0.80m scan (187 rays) matches v1.5 teacher_encoder cleanly: eliminates L7/L9 Step-1 nose-slam & 40-deg ramp trot while 60% Student + PPO grad keeps 40ms blind tactile reflex
STUDENT_PPO_GRAD_COEF = 0.30           # Trust-scaled end-to-end PPO + mirror gradients into student_moe_encoder for <80ms tactile lift & tight S_sym
MIRROR_LOSS_COEF = 4.0                 # Explicit actor/std mirror equivariance loss (prevents PPO mirrored ratio death)
WARMSTART_MAX_LEARNING_RATE = 3.0e-4   # Prevents cold-Adam signSGD shock on converged warmstart weights (adaptive KL adjusts after)
FRESH_WHEEL_DAMPING = 1.0              # Smooth wheel velocity damping (matches v1.5 & hardware kd=1.0; avoids 17 Nm Step-1 riser-pinning saturation at kd=4.0 while 5x stair_wheel_lock + drop_edge curb back-roll)

# Sim2Real domain randomization & solver headroom (v0.2.6: true MJWarp ceramic-tile + shared-floor friction DR)
TERRAIN_BASE_FRICTION = 0.01               # Static terrain mu so MJWarp wp.max(mu_robot, mu_terrain) == mu_robot
DEFAULT_ROBOT_FRICTION = 0.85              # Nominal dry-concrete grip used in playback/eval when material DR is off
FRICTION_RANGE = (0.20, 1.60)              # Full floor friction span from glazed/wet ceramic tile (0.20) to rough concrete (1.60)
CERAMIC_TILE_FRICTION_RANGE = (0.20, 0.45) # Smooth/glazed indoor ceramic tile & wet stair tread regime
CERAMIC_TILE_FRICTION_PROB = 0.40          # 40% of envs train on slippery ceramic tile (all 4 wheels simultaneously)
NORMAL_FLOOR_FRICTION_RANGE = (0.45, 1.60) # 60% of envs cover outdoor concrete, asphalt, rubber mats, rough stone
PER_SHAPE_FRICTION_JITTER_RANGE = (0.95, 1.05)  # Shared env floor mu across 4 wheels + +-5% per-shape micro-jitter
IMU_TILT_BIAS_RAD = 0.04      # Per-episode +-2.3 deg IMU mounting bias on projected_gravity_b
SOLVER_NJMAX = 512            # Headroom for multi-link sharp-stair Newton contacts (was 300)

# Initial curriculum & 49.15 kg Thunder V5 contact/torque scaling (measured across 7 Newton terrains)
MAX_INIT_TERRAIN_LEVEL = 5    # Start spanning L0-L5 (5-15 cm) so v1.5 warmstart reaches L7-L9 within ~150 updates instead of crawling from L0-L1
CONTACT_FORCE_THRESHOLD_N = 1000.0  # ~2.07x static weight (482 N): clears L7/L9 p99.5 (828-889 N), guards >100 kgf/wheel impacts
UNDESIRED_CONTACT_THRESHOLD_N = 50.0  # Standard binary count (no 4x+F/100 amplification); filters light Newton edge rubs (< Go2's 110 N)
UNDESIRED_CONTACT_WEIGHT = -1.0
UNDESIRED_CONTACT_FINAL_WEIGHT = -2.0
UNDESIRED_CONTACT_FINAL_UPDATE = 5000
FRESH_JOINT_TORQUES_L2_WEIGHT = -2.0e-5  # Scaled for 49.15 kg / 120 Nm legs (was -6e-5 copied from 15 kg Go2)
FRESH_WHEEL_TORQUES_L2_WEIGHT = -5.0e-5  # Lowered 3x from -1.5e-4 so startup launch prefers pure wheels over thigh kicks

# All-terrain hip anti-splay, deadbanded anti-rearing, and sharper yaw-drift tracking
FRESH_HIP_POS_PENALTY_WEIGHT = -0.15     # Balanced anti-splay (4x = -0.60/rad straight) without choking stair balance
FRESH_HIP_STRAIGHT_SCALE = 4.0
FRESH_HIP_SPLAY_L2_WEIGHT = -2.0         # Quadratic hip centering (-2.0 straight/standing, -0.5 lateral/yaw)
FRESH_HIP_LATERAL_L2_SCALE = 0.25
FRESH_HIP_SYM_L2_SCALE = 1.0             # Extra straight-motion L/R hip centering (blocks same-sign RR/RL pelvis shift)
FRESH_HIP_VEL_L2_WEIGHT = -0.015         # Gentle straight-motion hip damping on stairs/slopes without stiffening balance recovery
FRESH_HIP_VEL_LATERAL_SCALE = 0.15
FRESH_STRAIGHT_VY_L2_WEIGHT = -0.30      # Gentle sideways sway damping during straight climbing (0 on turns/strafe)
FRESH_EXCESS_TILT_WEIGHT = -10.0         # Quadratic penalty only beyond pitch_up > 42 deg, pitch_down > 26 deg (5.0x), or roll > 3.0 deg
FRESH_MAX_PITCH_DEG = 42.0               # Clears 40-deg uphill ramps & parallel L9 stairs straight-on
FRESH_MAX_PITCH_DOWN_DEG = 26.0          # Curbs L9 downstairs pitch peaks (<=36 deg) while keeping 40-deg downhill ramps composed (~28-30 deg)
FRESH_PITCH_DOWN_SCALE = 5.0             # 5.0x (-50.0) on nose-down pitch > 26 deg so L9 stairs_down stays level and cushioned
FRESH_MAX_ROLL_DEG = 3.0                 # Headroom for diagonal stair weight-shift while blocking one-sided limping & ramp lean
FRESH_TRACK_YAW_WEIGHT = 1.5             # Stronger yaw tracking authority (was 1.0) for crisp flat skid-steer & straight stair heading
FRESH_TRACK_YAW_STD = 0.35               # 2x sharper restoring gradient vs slow yaw drift on L9 stairs/slopes (was 0.5)

# Wheeled-legged rolling suspension discipline + parallel elbow (>>) stair-posture guards
FRESH_JOINT_POS_PENALTY_WEIGHT = -0.016      # Balanced non-flat baseline (keeps stair climb net reward strongly positive)
FRESH_FLAT_POSTURE_SCALE = 5.0               # Keeps flat / local-flat moving effective weight at -0.08 (= -0.016 * 5.0)
FRESH_STAND_STILL_POSTURE_SCALE = 6.25       # Keeps flat / local-flat standing effective weight at -0.10 (= -0.016 * 6.25)
FRESH_LOCAL_FLAT_MAX_PTP_M = 0.03            # Height-scanner footprint ptp < 3 cm activates flat lock (covers stair/slope pit floors)
FRESH_LOCAL_FLAT_X = (-0.5, 0.55)            # Frontmost 0.1m ray (+0.50m) aligns Teacher & blind Student Step-1 touch reflex (eliminates 22cm vision gap)
FRESH_LOCAL_FLAT_LEG_LOCK_L2_WEIGHT = -1.5   # Quadratic thigh/calf POSE lock + L/R symmetry on local flat (beats rear-weight torque shortcut)
FRESH_LOCAL_FLAT_SYM_SCALE = 0.5             # Extra L/R mirror-symmetry weight on local flat when driving straight/standing
FRESH_LOCAL_FLAT_TURN_SCALE = 0.0            # Fully releases flat thigh/calf POSE lock during active turning/sidestepping for crisp diagonal stepping
FRESH_CALF_SPLAY_WEIGHT = -3.0               # Stronger [+8, +52] deg calf window: blocks uphill riser fold-back (-18..-52 deg) & downhill stiff-crutch (+80 deg)
FRESH_MIN_CALF_FWD_DEG = 8.0                 # Blocks backward calf-jam rebound on stair risers while clearing normal rear pushoff
FRESH_MAX_CALF_FWD_DEG = 52.0                # Blocks horizontal stiff-crutch extension (+70..81 deg) on L9 stairs_down; clears POSE +46 deg & 40-deg ramps
FRESH_CALF_OVEREXT_SCALE = 2.5               # 2.5x (-7.5) on >52 deg front crutch over-extension during downhill & ramp braking
FRESH_WHEEL_RETREAT_WEIGHT = -4.0            # Penalizes wheels retreating > 16 cm behind their hip (blocks belly tuck without choking L9 stairs)
FRESH_MAX_WHEEL_BEHIND_HIP_M = 0.16          # Clears flat (+0.056 m), 4-wheel-planted 40-deg slopes, and clean L7/L9 stairs
FRESH_KNEE_ABOVE_CHASSIS_WEIGHT = -100.0     # Strongly keeps knees/thighs strictly below chassis roof (hip z=+0.081m, roof=+0.158m, knee R~0.073m)
FRESH_MAX_KNEE_ABOVE_HIP_M = -0.02           # Knee center <= hip - 2 cm (shell top <= +0.134m < +0.158m roof; clears 22 cm steps solidly onto tread)
FRESH_LEG_JOINT_VEL_L2_WEIGHT = -1.0e-3      # 1x light global damping on stairs/boxes/rough/wave (~-0.05/s on L9 stairs)
FRESH_SMOOTH_LEG_VEL_SCALE = 20.0            # -0.02 on flat straight, local-flat pit floors & smooth slopes (kills startup kick & pumping)
FRESH_FLAT_TURN_LEG_VEL_SCALE = 2.0          # -0.002 strictly on non-slope flat active turns/strafe (allows brisk diagonal stepping)

# Smooth-terrain 4-wheel ground contact + unified diagonal trot rhythm & anti-stall shaping
FRESH_SMOOTH_WHEEL_AIRBORNE_WEIGHT = -0.80   # Keeps 4 wheels planted on straight flat & 40-deg slopes (1.5x=-1.20) without suppressing global trot
FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_SCALE = 0.0         # Release flat active turns (||(vy,wz)||>=0.25) to clean rhythmic diagonal stepping
FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_MULTI_SCALE = 0.0   # Unified with flat_turn_scale (double-flight penalty + trot rhythm enforce clean 1-2 stepping)
FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_LATERAL_SCALE = 0.0      # On flat deliberate lateral strafing (|vy|>=0.25), allow clean diagonal stepping
FRESH_SMOOTH_WHEEL_AIRBORNE_SLOPE_SCALE = 2.5             # 2.5x (-2.00/wheel) on smooth slopes (any cmd) to suppress stair-reflex trotting & keep 40-deg ramps 4-wheel planted
FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD = 0.25  # ||(vy, wz)|| threshold switching non-slope flat from 4-wheel rolling to clean diagonal stepping
FRESH_ROUGH_DOUBLE_FLIGHT_WEIGHT = -0.5      # Penalizes simultaneous front-pair or rear-pair flight on uneven terrain & flat turns (bans hopping)
FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_PITCH_DEG = 8.0   # Nose-down pitch threshold amplifying downstairs double-flight (also active across all pyramid_stairs)
FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_SCALE = 4.0   # 4.0x (-2.0/s) on downstairs pair-drops (kills 120 ms [^^GG] free-fall off stair ledges)
FRESH_ROUGH_DOUBLE_FLIGHT_MULTI_AIR_SCALE = 3.0  # Extra penalty when >=3 wheels lose contact simultaneously ([^^G^]/[^G^^]/[^^^^] thin-air drops)
FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_PITCH_DEG = None   # Disabled in v1.5+: natural adaptive diagonal stepping instead of forced dual-front Step-1 lift
FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_FRONT_SCALE = 1.0  # Keeps front double-hop penalized everywhere; adaptive single-leg diagonal step handles Step 1
FRESH_ROUGH_TROT_GAIT_WEIGHT = 0.90          # Pure 2-wheel diagonal trot reward (FR+RL <-> FL+RR) capped at max_air_s (no mid-air reward farming)
FRESH_ROUGH_SWING_CLEARANCE_WEIGHT = 3.5     # Balanced terrain-relative swing clearance above approaching riser (drives clean 23-27 cm front+rear lift on L7/L9 without sky-high knees; 0 on stairs_down & >max_air_s)
FRESH_ROUGH_SWING_CLEARANCE_TARGET_M = 0.12  # Floor target swing clearance (12 cm on L0-L1/tread/boxes/rough/wave; rises automatically to 23-27 cm on L7/L9 risers)
FRESH_ROUGH_SWING_CLEARANCE_AHEAD_M = 0.18   # Forward lookahead from wheel center (8 cm ahead of R=0.10m tire face) so legs start lifting before riser impact
FRESH_ROUGH_SWING_CLEARANCE_OVER_TREAD_M = 0.05  # Target tire-bottom clearance above next stair tread (clears 5-22 cm risers cleanly without sky-high knees)
FRESH_ROUGH_SWING_CLEARANCE_ALLOW_SINGLE = True  # Rewards adaptive single-leg Step-1 lift ([^GGG]/[G^GG]) as well as clean diagonal trot (still bans hops/pace)
FRESH_ROUGH_SWING_CLEARANCE_MAX_DOWN_PITCH_DEG = 5.0  # Disables swing-lift bonus whenever descending (pitch > +5 deg) or on pyramid_stairs
FRESH_ROUGH_SWING_CLEARANCE_ENTRY_SCALE = 0.0 # Disabled in v1.5+: adaptive single-leg or diagonal lift handles Step 1 naturally
FRESH_ROUGH_OVERHANG_PENALTY_WEIGHT = -4.0   # Continuous penalty for any leg staying airborne > max_air_s (kills 500-1000 ms hanging legs)
FRESH_ROUGH_OVERHANG_MAX_AIR_S = 0.28        # Maximum single-leg continuous air duration (s) before trot/clearance cut off and overhang penalty fires
FRESH_ROUGH_STRIDE_RHYTHM_WEIGHT = 2.5       # Positive touchdown stride-duration reward (100-280 ms, 2x rear) with anti-rebound stutter guard
FRESH_ROUGH_STRIDE_MIN_AIR_S = 0.10          # Minimum swing duration (s) before stride reward turns positive
FRESH_ROUGH_STRIDE_MAX_AIR_S = 0.28          # Upper cap (s) on rewarded swing duration (aligned with overhang cutoff for crisp 120-260 ms cadence)
FRESH_ROUGH_STRIDE_REAR_SCALE = 2.0          # 2x rear-leg stride weight (L/R symmetric) so RR/RL lift in diagonal lockstep with FR/FL
FRESH_ROUGH_STRIDE_STUTTER_SCALE = 0.60      # Stronger anti-chatter guard: curbs 20-60 ms edge-graze bounce taps
FRESH_STAIR_WHEEL_LOCK_WEIGHT = -0.8         # Directional stair wheel discipline (with kd=1.0): unchoked forward climb <=0.80 m/s, tight 5x back-roll lock & 0.15 m/s airborne stop
FRESH_STAIR_WHEEL_LOCK_DEADBAND_MPS = 0.80   # Grounded forward speed cap (0.80 m/s) on stairs: matches STAIR_COMMAND_RANGES without front-brake endo
FRESH_STAIR_WHEEL_LOCK_AIR_DEADBAND_MPS = 0.15  # Airborne stair tire brake deadband (m/s): stops tire spin before touchdown so wheels plant cleanly
FRESH_STAIR_WHEEL_LOCK_GND_SCALE = 1.0       # 1.0x braking on grounded stair wheel speed > 0.80 m/s
FRESH_STAIR_WHEEL_LOCK_AIR_SCALE = 1.0       # 1.0x braking on airborne stair wheel speed > 0.15 m/s
FRESH_STAIR_WHEEL_LOCK_REVERSE_SCALE = 5.0   # 5.0x (-4.0) lock on grounded stair backward roll-off against commanded vx (kills step-edge roll-back)
FRESH_STAIR_WHEEL_LOCK_REVERSE_DEADBAND_MPS = 0.02  # Tight 2 cm/s reverse-roll deadband on grounded stair wheels
FRESH_STAIR_DROP_EDGE_WEIGHT = 0.0           # Delayed cliff-edge guard: 0.0 during iter 0..100 while warmstart critic settles, then ramps to -1.0 by iter 1000
FRESH_STAIR_DROP_EDGE_FINAL_WEIGHT = -1.0    # Full centered-tread guard once L5-L9 stairs are active
FRESH_STAIR_DROP_EDGE_START_UPDATE = 100     # Start ramping stair_drop_edge_penalty after initial warmstart adaptation
FRESH_STAIR_DROP_EDGE_FINAL_UPDATE = 1000    # Reach full stair_drop_edge_penalty by iter 1000
STAIR_EXACT_GRID_RES_M = 0.025               # 2.5 cm exact stair height & drop-edge raster resolution (4x finer than 10 cm scanner)
STAIR_DROP_EDGE_MARGIN_M = 0.055             # 5.5 cm cliff-edge lip zone around every >8 cm stair drop-off (leaves solid center sweet spot on 26-30 cm treads)
STAIR_DROP_EDGE_MIN_DROP_M = 0.08            # Minimum vertical drop (m) defining a real stair cliff edge (L2+ >=8 cm; harmless 5 cm L0 entry steps stay free)
FRESH_STAIR_EDGE_SLIP_WEIGHT = -3.0          # Complementary penalty on brief <80 ms edge-graze slip-offs alongside direct cliff-edge placement guard
FRESH_STAIR_EDGE_SLIP_MIN_CONTACT_S = 0.08   # Brief touches < 80 ms followed by liftoff count as step-edge slip-offs; brisk >=80 ms steps stay free
FRESH_UNEVEN_STUMBLE_WEIGHT = -0.20          # Initial 90-deg riser sustained-squeeze + wall-scrub penalty (ramps to -0.45 over 1000 updates; keeps L7/L9 net reward strongly positive)
FRESH_UNEVEN_STUMBLE_FINAL_WEIGHT = -0.45    # Calibrated riser-squeeze penalty at mature L7-L9 climbing (up to -1.35/wheel with 1.5x scrub: triggers <80ms lift without making L7/L9 net-negative)
FRESH_UNEVEN_STUMBLE_FINAL_UPDATE = 1000     # Linearly ramps uneven_wheel_stumble_penalty from -0.20 -> -0.45 over 0..1000 updates
FRESH_UNEVEN_STUMBLE_FORCE_RATIO = 1.8       # Ratio guard on sloped non-orthogonal uneven terrains (random_rough, wave)
FRESH_UNEVEN_STUMBLE_MIN_XY_N = 45.0         # Min XY force on sloped uneven terrains (random_rough, wave)
FRESH_UNEVEN_STUMBLE_ORTHO_MIN_XY_N = 60.0   # Horizontal normal force threshold on 90-deg stairs/boxes (catches 75-433N wall-squeeze while ignoring 25-55N normal 49kg nosing roll-over)
FRESH_UNEVEN_STUMBLE_ORTHO_FORCE_SCALE_N = 100.0  # Continuous force-magnitude ramp above 60 N on 90-deg risers
FRESH_UNEVEN_STUMBLE_ORTHO_GRACE_STEPS = 3   # 60 ms (3x20 ms) blind tactile-touch grace window: instant touch-and-lift <=60 ms pays 0, sustained >=80 ms wall-squeeze pays full penalty!
FRESH_UNEVEN_STUMBLE_WALL_SCRUB_SCALE = 1.5  # 1.5x penalty when spinning wheels forward against a vertical riser (forces instant wheel-unload + leg-lift without drowning L7/L9 net reward)
FRESH_GAIT_CONTACT_THRESHOLD_N = 10.0        # Wheel normal-contact threshold (~8% of 120 N static per-wheel load)
FRESH_GAIT_MIN_CMD_SPEED = 0.1               # Planar XY command speed threshold (m/s) enabling uneven gait shaping
FRESH_UNEVEN_STALL_WEIGHT = -1.20            # Strong anti-stall penalty on stairs & uneven terrain so Step-1 touch triggers instant <80 ms lift
FRESH_UNEVEN_STALL_MIN_RATIO = 0.65          # Drives steady 0.36-0.45+ m/s stair climbing without hesitating against Step 1
FRESH_UNEVEN_STALL_MIN_CMD = 0.25            # Only active for deliberate translation commands (>= 0.25 m/s)

# Wheel traction discipline: kill airborne overspin & grounded reverse-roll without choking L3-L9 stairs or 40-deg slopes
FRESH_WHEEL_RADIUS_M = 0.10                  # Exact thunder_v5.urdf wheel collision cylinder radius (m)
FRESH_WHEEL_SLIP_WEIGHT = -0.60              # Tighter wheel-to-ground slip guard (curbs step-edge tire skid & airborne overspin without choking turns)
FRESH_WHEEL_GND_SLIP_DEADBAND = 0.15         # 15 cm/s straight-rolling slip deadband (tighter grip on stair treads; turns still widened by yaw scale)
FRESH_WHEEL_GND_YAW_DEADBAND_SCALE = 0.55    # Extra grounded skid-steer slip deadband per rad/s yaw command (clears mu=1.0 lateral scrub)
FRESH_WHEEL_AIR_SPEED_MARGIN = 0.35          # Airborne wheel rim speed margin around [min(0,vx), max(0,vx)] before touchdown
FRESH_WHEEL_YAW_MARGIN_SCALE = 0.35          # Extra airborne rim speed margin per rad/s yaw command (covers y_wheel=0.25 m)
FRESH_WHEEL_REVERSE_SCALE = 2.5              # 2.5x (-0.55) on grounded reverse-roll against straight vx (curbs back-roll without freezing stairs)
FRESH_WHEEL_REVERSE_YAW_SCALE = 1.0          # Releases inner-wheel counter-braking on turning arcs (|vx| <= 0.2 + 1.0*|wz|); straight stairs stay locked

# Exact GB building-code randomized stair treads (m), avoiding fixed 30 cm overfitting
STAIR_STEP_WIDTH_DEFAULT = 0.30
STAIR_STEP_WIDTH_RANGE = (0.26, 0.30)

# Stair command bounds, hold time, and fresh-task stairs_up curriculum share
# Physically realistic speed window (<=0.80 m/s, ~2.5 steps/s on 28 cm treads) prevents panic rushing while keeping 0.8 m/s climbs in-distribution
STAIR_COMMAND_RANGES = {
    "lin_vel_x": (-0.5, 0.80),
    "lin_vel_y": (-0.4, 0.4),
    "ang_vel_yaw": (-0.8, 0.8),
}
STAIR_COMMAND_RESAMPLING_TIME_S = 10.0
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

_CMD_AXES = ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")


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
    import math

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
    """Sample a shared per-env floor friction mixture (ceramic tile + normal grip) with small per-shape jitter.

    Every wheel/link in an environment experiences the same underlying surface regime so all 4
    wheels feel smooth ceramic tile (``low_range``) simultaneously instead of independent random
    grip per wheel.
    """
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
