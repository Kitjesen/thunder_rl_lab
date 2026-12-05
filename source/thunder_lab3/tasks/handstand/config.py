"""Pure-Python / Torch constants and kinematic helpers for Thunder-Handstand-Spin-v0 (v2).

Four unified actions driven by a clean 4-D joystick command [v_fwd, v_lat, w_spin, handstand_cmd]:
  1. Regular 4-wheel locomotion & handstand landing recovery (POSE, base_z = 0.461 m)
  2. Inward-tucked low-crouch 4-wheel high-speed spin (SPIN4_TUCK_POSE, base_z = 0.312 m, up to +-8 rad/s)
  3. DEEP Robotics Lynx-style Pose B (84 deg) front-wheel kick-up & handstand locomotion (base_z = 0.841 m)
  4. Unitree B2-W-style zero-splay Pose D' (89 deg) full-speed vertical handstand spin (base_z = 0.884 m, up to +-10.5 rad/s)

Kept free of Isaac Lab / Newton imports so every coordinate transform, target pose,
smooth posture blend, symmetry identity, and curriculum curve can be unit-tested offline.
"""
from __future__ import annotations

import math
import torch

from thunder_lab3.assets.contract import POSE, POSE_CONTACT_HEIGHT

HANDSTAND_TASK_ID = "Thunder-Handstand-Spin-v0"
HANDSTAND_EXPERIMENT_NAME = "thunder_handstand_spin"
HANDSTAND_TERRAIN_SCHEMA = "thunder_handstand_sim2real_v3"
HANDSTAND_PHYSICS_SCHEMA = "newton_mjwarp_plane_handstand_v1"

HANDSTAND_CMD_DIM = 4  # [v_fwd, v_lat, w_spin, handstand_cmd]
HANDSTAND_FRAME_DIM = 54  # omega(3) + grav(3) + cmd(4) + leg_q(12) + joint_dq(16) + prev_act(16)
HANDSTAND_HISTORY_LEN = 10
HANDSTAND_ACTOR_OBS_DIM = HANDSTAND_FRAME_DIM * HANDSTAND_HISTORY_LEN  # 540
HANDSTAND_CRITIC_DIM = 132
HANDSTAND_W_SPIN_OBS_SCALE = 0.25

# Exact sagittal mirror tables for 54-D handstand actor frame and 16-D action vector (dependency-free).
HANDSTAND_ACTION_PERM_16: tuple[int, ...] = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14)
HANDSTAND_FRAME_PERM_54: tuple[int, ...] = (
    0, 1, 2,
    3, 4, 5,
    6, 7, 8, 9,
    *(10 + i for i in HANDSTAND_ACTION_PERM_16[:12]),
    *(22 + i for i in HANDSTAND_ACTION_PERM_16),
    *(38 + i for i in HANDSTAND_ACTION_PERM_16),
)
HANDSTAND_FRAME_SIGN_54: tuple[float, ...] = (
    -1.0, 1.0, -1.0,
    1.0, -1.0, 1.0,
    1.0, -1.0, -1.0, 1.0,
    *((-1.0,) * 12),
    *((-1.0,) * 16),
    *((-1.0,) * 16),
)

# PPO / MoE-CTS settings
# 0.001 keeps scalar action_noise_std cleanly bounded (~0.25-0.35); 0.005 diverged to 0.78+ on flat ground.
HANDSTAND_ENTROPY_COEF = 0.001
HANDSTAND_TEACHER_ENV_RATIO = 0.5
HANDSTAND_DEFAULT_NUM_ENVS = 16384
HANDSTAND_TARGET_UPDATES = 50000

# Action scaling (wide enough to span 4-wheel <-> tucked 4-wheel spin <-> Pose B <-> Pose D')
HANDSTAND_HIP_ACTION_SCALE = 0.25
HANDSTAND_LEG_ACTION_SCALE = 0.50
HANDSTAND_WHEEL_ACTION_SCALE = 8.0

# Sim2Real domain randomization for real-hardware deployment generalization (v3.0 deployment-isomorphic)
# Used with MJWarp terrain friction floor (TERRAIN_BASE_FRICTION=0.01) so contact mu spans true [0.33, 1.60].
HANDSTAND_FRICTION_RANGE = (0.33, 1.60)
HANDSTAND_MASS_SCALE_RANGE = (0.85, 1.15)
HANDSTAND_BASE_COM_RANGE = {
    "x": (-0.05, 0.05),  # +-5 cm fore/aft payload & battery CoM shift (symmetric for 2-wheel balance)
    "y": (-0.03, 0.03),  # +-3 cm lateral CoM shift
    "z": (-0.03, 0.04),  # -3/+4 cm vertical CoM shift
}
HANDSTAND_BASE_COM_BUCKETS = 12  # 12^3 = 1,728 stratified 3D CoM buckets across 16,384 envs
HANDSTAND_PUSH_INTERVAL_RANGE_S = (4.5, 6.5)
HANDSTAND_PUSH_LIN_VEL_RANGE = (-0.45, 0.45)
HANDSTAND_PUSH_ANG_VEL_RANGE = (-0.45, 0.45)
HANDSTAND_KICKUP_RAMP_S = 0.90  # Smooth cosine S-curve 0 -> 84 deg pitch rise (peak ~2.56 rad/s)
HANDSTAND_LEG_TARGET_RATE_LIMIT = 12.0  # Exact match to BrainStem deployed LEG_RATE_LIMIT (rad/s)
HANDSTAND_EFFORT_SCALE_LEG_RANGE = (0.78, 1.05)     # Battery voltage sag & thermal derating
HANDSTAND_EFFORT_SCALE_WHEEL_RANGE = (0.85, 1.05)
HANDSTAND_JOINT_FRICTION_LEG_RANGE = (0.0, 2.5)     # Gearbox Coulomb/viscous friction (Nm)
HANDSTAND_JOINT_ARMATURE_LEG_RANGE = (0.0, 0.08)    # Reflected rotor inertia (kg*m^2)
HANDSTAND_JOINT_FRICTION_WHEEL_RANGE = (0.0, 1.00)  # v0.3.2: full real-world RS00/RS03 wheel drag coverage (0..1.0 Nm)
HANDSTAND_KP_SCALE_RANGE = (0.80, 1.20)
HANDSTAND_KD_SCALE_LEG_RANGE = (0.80, 1.20)
HANDSTAND_KD_SCALE_WHEEL_RANGE = (1.15, 1.85)       # Centered around deployed wkd=1.60 (+-23% spread)
HANDSTAND_ACTION_DELAY_MAX_STEPS = 2                # 0..2 control steps (0..40 ms) bus/RTOS latency
HANDSTAND_ACTION_DELAY_JITTER_PROB = 0.15           # Per-step +1 frame bus jitter probability
HANDSTAND_IMU_TILT_BIAS_RAD = 0.04                  # 3D (Rx, Ry, Rz) +-2.3 deg IMU mounting bias
HANDSTAND_GYRO_BIAS_RAD_S = 0.10                    # Per-episode +-0.10 rad/s gyro constant drift
HANDSTAND_ENCODER_ZERO_BIAS_RAD = 0.035             # Per-episode +-0.035 rad (+-2 deg) leg encoder calibration drift
HANDSTAND_WHEEL_RADIUS_M = 0.100
HANDSTAND_SOLVER_NJMAX = 512

# ---------------------------------------------------------------------------
# Verified Thunder V5 (49.15 kg) target postures (all exact sagittal mirrors)
# ---------------------------------------------------------------------------

# Action 2: T2 low-pressed vertical-shin tight 4-wheel gyro spin pose (user-selected)
# Low body (base_z = 0.340 m, -12 cm below POSE), steep vertical shins (14 deg), upright hips (+-0.06),
# wheelbase shrinks 0.726 m -> 0.292 m (+9.2 cm tire gap, zero self-collision, I_zz = 2.76).
SPIN4_TUCK_POSE = {
    "fr_hip_joint": -0.06, "fr_thigh_joint": -0.12, "fr_calf_joint": 1.57,
    "fl_hip_joint": 0.06, "fl_thigh_joint": 0.12, "fl_calf_joint": -1.57,
    "rr_hip_joint": 0.06, "rr_thigh_joint": 0.12, "rr_calf_joint": -1.57,
    "rl_hip_joint": -0.06, "rl_thigh_joint": -0.12, "rl_calf_joint": 1.57,
    "fr_foot_joint": 0.0, "fl_foot_joint": 0.0, "rr_foot_joint": 0.0, "rl_foot_joint": 0.0,
}
SPIN4_TUCK_BASE_HEIGHT = 0.340
SPIN4_TUCK_SPAWN_HEIGHT = 0.360

# Action 3: Pose B — DEEP Robotics Lynx-style tall handstand locomotion (pitch = +84 deg)
# CoM offset = +0.06 cm, base_z = 0.841 m, nose LiDAR clearance = 45.3 cm,
# rear wheels hang cleanly beside mid-torso (z = 1.005 m, +11.2 cm body gap),
# I_zz = 1.644 kg*m^2, static peak leg torque = 18.8 Nm (15.7% of 120 Nm), min URDF margin = 18.9 deg.
HANDSTAND_B_POSE = {
    "fr_hip_joint": 0.00, "fr_thigh_joint": -2.20, "fr_calf_joint": 2.08,
    "fl_hip_joint": 0.00, "fl_thigh_joint": 2.20, "fl_calf_joint": -2.08,
    "rr_hip_joint": 0.08, "rr_thigh_joint": -0.15, "rr_calf_joint": -1.10,
    "rl_hip_joint": -0.08, "rl_thigh_joint": 0.15, "rl_calf_joint": 1.10,
    "fr_foot_joint": 0.0, "fl_foot_joint": 0.0, "rr_foot_joint": 0.0, "rl_foot_joint": 0.0,
}
HANDSTAND_B_BASE_HEIGHT = 0.841
HANDSTAND_B_SPAWN_HEIGHT = 0.855
HANDSTAND_B_PITCH_RAD = math.radians(84.0)

# Action 4: Pose D' — Zero-splay vertical full-speed handstand spin (pitch = +89 deg)
# CoM offset = -0.02 cm, base_z = 0.888 m, rear wheels straight up at z = 1.701 m (zero outward splay!),
# rr_thigh = 2.75 rad stays 4.4 deg INSIDE the 90% soft joint limit (2.826 rad) so joint_pos_limits is zero.
HANDSTAND_D_POSE = {
    "fr_hip_joint": 0.00, "fr_thigh_joint": -2.54, "fr_calf_joint": 2.40,
    "fl_hip_joint": 0.00, "fl_thigh_joint": 2.54, "fl_calf_joint": -2.40,
    "rr_hip_joint": 0.00, "rr_thigh_joint": 2.75, "rr_calf_joint": -2.95,
    "rl_hip_joint": 0.00, "rl_thigh_joint": -2.75, "rl_calf_joint": 2.95,
    "fr_foot_joint": 0.0, "fl_foot_joint": 0.0, "rr_foot_joint": 0.0, "rl_foot_joint": 0.0,
}
HANDSTAND_D_BASE_HEIGHT = 0.888
HANDSTAND_D_SPAWN_HEIGHT = 0.902
HANDSTAND_D_PITCH_RAD = math.radians(89.0)

# Backward-compatible aliases pointing to default handstand Pose B
HANDSTAND_POSE = HANDSTAND_B_POSE
HANDSTAND_BASE_HEIGHT = HANDSTAND_B_BASE_HEIGHT
HANDSTAND_SPAWN_HEIGHT = HANDSTAND_B_SPAWN_HEIGHT
HANDSTAND_SPAWN_PITCH_RAD = HANDSTAND_B_PITCH_RAD

# Canonical leg target tuples:
# Rear legs in [rr_hip, rr_thigh, rr_calf, rl_hip, rl_thigh, rl_calf] order
REAR_HANDSTAND_B_TARGET = (0.08, -0.15, -1.10, -0.08, 0.15, 1.10)
REAR_HANDSTAND_D_TARGET = (0.00, 2.75, -2.95, 0.00, -2.75, 2.95)

# All 12 legs in canonical LEG_JOINTS order [fr_h, fr_t, fr_c, fl_h, fl_t, fl_c, rr_h, rr_t, rr_c, rl_h, rl_t, rl_c]
LEG_ORDER_12 = (
    "fr_hip_joint", "fr_thigh_joint", "fr_calf_joint",
    "fl_hip_joint", "fl_thigh_joint", "fl_calf_joint",
    "rr_hip_joint", "rr_thigh_joint", "rr_calf_joint",
    "rl_hip_joint", "rl_thigh_joint", "rl_calf_joint",
)
FOUR_WHEEL_NORMAL_LEGS = tuple(POSE[n] for n in LEG_ORDER_12)
FOUR_WHEEL_TUCK_LEGS = tuple(SPIN4_TUCK_POSE[n] for n in LEG_ORDER_12)

# Smooth speed thresholds driving automatic posture transitions
SPIN4_TUCK_START_RAD_S = 2.0
SPIN4_TUCK_FULL_RAD_S = 4.5
HS_HIGH_SPIN_START_RAD_S = 3.0
HS_HIGH_SPIN_FULL_RAD_S = 5.0

# Curriculum schedules: (iteration, value) piecewise-linear knots
# v0.3.2: Keep high-spin curriculum near full envelope on warmstart so +-12.0 rad/s tight orbit never regresses
RSI_PROB_SCHEDULE = ((0.0, 0.18), (2000.0, 0.12))
SPIN4_MIN_SCHEDULE = ((0.0, 5.00), (500.0, 5.50))
SPIN4_MAX_SCHEDULE = ((0.0, 9.50), (500.0, 10.50))
HANDSTAND_LIN_VEL_SCHEDULE = ((0.0, 1.35), (1000.0, 1.50))
HANDSTAND_LOCO_SPIN_SCHEDULE = ((0.0, 3.00), (1000.0, 3.50))
HS_HIGH_SPIN_MIN_SCHEDULE = ((0.0, 6.00), (500.0, 6.50))
HS_HIGH_SPIN_MAX_SCHEDULE = ((0.0, 12.00), (500.0, 12.40))

PLAY_MODES = ("showcase", "handstand", "spin", "auto")


def piecewise_linear(x: float, knots: tuple[tuple[float, float], ...]) -> float:
    """Evaluate a sorted piecewise-linear schedule with flat endpoints."""
    val = float(x)
    if val <= knots[0][0]:
        return float(knots[0][1])
    if val >= knots[-1][0]:
        return float(knots[-1][1])
    for (x0, y0), (x1, y1) in zip(knots[:-1], knots[1:]):
        if x0 <= val <= x1:
            span = max(x1 - x0, 1.0e-9)
            alpha = (val - x0) / span
            return float(y0 + alpha * (y1 - y0))
    return float(knots[-1][1])


def handstand_curriculum_state(current_iteration: float) -> dict[str, float]:
    """Return all smoothly interpolated curriculum bounds at current_iteration."""
    return {
        "rsi_prob": piecewise_linear(current_iteration, RSI_PROB_SCHEDULE),
        "spin4_min": piecewise_linear(current_iteration, SPIN4_MIN_SCHEDULE),
        "spin4_max": piecewise_linear(current_iteration, SPIN4_MAX_SCHEDULE),
        "handstand_lin_vel_max": piecewise_linear(current_iteration, HANDSTAND_LIN_VEL_SCHEDULE),
        "handstand_ang_vel_max": piecewise_linear(current_iteration, HANDSTAND_LOCO_SPIN_SCHEDULE),
        "high_spin_min": piecewise_linear(current_iteration, HS_HIGH_SPIN_MIN_SCHEDULE),
        "high_spin_max": piecewise_linear(current_iteration, HS_HIGH_SPIN_MAX_SCHEDULE),
    }


def four_wheel_tuck_alpha(w_spin_cmd: torch.Tensor) -> torch.Tensor:
    """Smooth blend in [0, 1] from normal 4-wheel stance to inward-tucked low crouch spin."""
    span = max(SPIN4_TUCK_FULL_RAD_S - SPIN4_TUCK_START_RAD_S, 1.0e-6)
    return ((w_spin_cmd.abs() - SPIN4_TUCK_START_RAD_S) / span).clamp(0.0, 1.0)


def handstand_high_spin_alpha(w_spin_cmd: torch.Tensor) -> torch.Tensor:
    """Smooth blend in [0, 1] from Pose B (84 deg) to zero-splay Pose D' (89 deg) at high spin."""
    span = max(HS_HIGH_SPIN_FULL_RAD_S - HS_HIGH_SPIN_START_RAD_S, 1.0e-6)
    return ((w_spin_cmd.abs() - HS_HIGH_SPIN_START_RAD_S) / span).clamp(0.0, 1.0)


def horizontal_heading_frame(root_quat_xyzw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute singularity-free horizontal unit vectors (f_h, y_h) in world frame.

    Uses Isaac Lab 3 / Newton XYZW quaternion convention.
    - ``y_h`` is the horizontal projection of body +Y (left wheel-axle axis).
    - ``f_h = y_h x u_w`` is the forward rolling direction perpendicular to the wheel axle.
    Continuous from flat 4-wheel stance (pitch=0) through vertical handstand (pitch=+90 deg).
    """
    qx, qy, qz, qw = root_quat_xyzw.unbind(dim=-1)
    yb_x = 2.0 * (qx * qy - qw * qz)
    yb_y = 1.0 - 2.0 * (qx * qx + qz * qz)
    norm = torch.hypot(yb_x, yb_y)
    valid = norm > 1.0e-4
    yh_x = torch.where(valid, yb_x / norm.clamp_min(1.0e-6), torch.zeros_like(yb_x))
    yh_y = torch.where(valid, yb_y / norm.clamp_min(1.0e-6), torch.ones_like(yb_y))
    fh = torch.stack((yh_y, -yh_x), dim=-1)
    yh = torch.stack((yh_x, yh_y), dim=-1)
    return fh, yh


def vertical_spin_rate(root_ang_vel_b: torch.Tensor, projected_gravity_b: torch.Tensor) -> torch.Tensor:
    """Exact angular velocity around world +Z (up), singularity-free at any body orientation."""
    return -(root_ang_vel_b * projected_gravity_b).sum(dim=-1)


def target_gravity_b(handstand_cmd: torch.Tensor, w_spin_cmd: torch.Tensor) -> torch.Tensor:
    """Desired body-frame unit gravity vector: 0 deg (4-wheel), 84 deg (Pose B) -> 89 deg (Pose D')."""
    alpha_d = handstand_high_spin_alpha(w_spin_cmd)
    hs_pitch = HANDSTAND_B_PITCH_RAD + alpha_d * (HANDSTAND_D_PITCH_RAD - HANDSTAND_B_PITCH_RAD)
    pitch = handstand_cmd.clamp(0.0, 1.0) * hs_pitch
    return torch.stack((torch.sin(pitch), torch.zeros_like(pitch), -torch.cos(pitch)), dim=-1)


def target_base_height(handstand_cmd: torch.Tensor, w_spin_cmd: torch.Tensor) -> torch.Tensor:
    """Desired world base Z: 0.461 -> 0.312 m in 4-wheel spin, 0.841 -> 0.884 m in Pose B -> D'."""
    alpha_tuck = four_wheel_tuck_alpha(w_spin_cmd)
    z_four = POSE_CONTACT_HEIGHT + alpha_tuck * (SPIN4_TUCK_BASE_HEIGHT - POSE_CONTACT_HEIGHT)
    alpha_d = handstand_high_spin_alpha(w_spin_cmd)
    z_hs = HANDSTAND_B_BASE_HEIGHT + alpha_d * (HANDSTAND_D_BASE_HEIGHT - HANDSTAND_B_BASE_HEIGHT)
    return torch.where(handstand_cmd > 0.5, z_hs, z_four)


_CONST_TENSOR_CACHE: dict[tuple, torch.Tensor] = {}


def _cached_const(name: str, values: tuple[float, ...], ref: torch.Tensor) -> torch.Tensor:
    key = (name, ref.device, ref.dtype)
    cached = _CONST_TENSOR_CACHE.get(key)
    if cached is None:
        with torch.inference_mode(False):
            cached = torch.tensor(values, device=ref.device, dtype=ref.dtype)
        _CONST_TENSOR_CACHE[key] = cached
    return cached


def target_handstand_rear_legs(w_spin_cmd: torch.Tensor) -> torch.Tensor:
    """Smooth rear-leg target [rr_h, rr_t, rr_c, rl_h, rl_t, rl_c] blending Pose B -> zero-splay Pose D'."""
    alpha_d = handstand_high_spin_alpha(w_spin_cmd).unsqueeze(-1)
    q_b = _cached_const("rear_b", REAR_HANDSTAND_B_TARGET, w_spin_cmd)
    q_d = _cached_const("rear_d", REAR_HANDSTAND_D_TARGET, w_spin_cmd)
    return q_b + alpha_d * (q_d - q_b)


def target_four_wheel_legs(w_spin_cmd: torch.Tensor) -> torch.Tensor:
    """Smooth 12-leg target blending regular 4-wheel POSE -> inward-tucked low SPIN4_TUCK_POSE."""
    alpha_tuck = four_wheel_tuck_alpha(w_spin_cmd).unsqueeze(-1)
    q_norm = _cached_const("four_norm", FOUR_WHEEL_NORMAL_LEGS, w_spin_cmd)
    q_tuck = _cached_const("four_tuck", FOUR_WHEEL_TUCK_LEGS, w_spin_cmd)
    return q_norm + alpha_tuck * (q_tuck - q_norm)


def scale_handstand_command_obs(command: torch.Tensor) -> torch.Tensor:
    """Scale 4-D handstand command [v_fwd, v_lat, w_spin, handstand_cmd] for neural network input."""
    scale = _cached_const("cmd_scale", (1.0, 1.0, HANDSTAND_W_SPIN_OBS_SCALE, 1.0), command)
    return command * scale


def handstand_alignment_gate(projected_gravity_b: torch.Tensor, target_g: torch.Tensor) -> torch.Tensor:
    """Smooth progress gate in [0, 1] ramping from dot=0.3 (~72 deg error) to dot=1.0 (aligned)."""
    cos_sim = (projected_gravity_b * target_g).sum(dim=-1)
    return ((cos_sim - 0.3) / 0.7).clamp(0.0, 1.0)


def apply_gravity_tilt_bias_3d(
    gravity_b: torch.Tensor,
    roll_rad: torch.Tensor,
    pitch_rad: torch.Tensor,
    yaw_rad: torch.Tensor,
) -> torch.Tensor:
    """Apply full 3D IMU mounting bias Rz(yaw) @ Rx(roll) @ Ry(pitch) preserving ||g|| == 1.

    Unlike flat-only (Rx, Ry) tilt bias, including Rz(yaw) directly covers lateral roll mounting
    bias during vertical 84-89 deg handstands where body +X aligns with gravity.
    """
    cr, sr = torch.cos(roll_rad), torch.sin(roll_rad)
    cp, sp = torch.cos(pitch_rad), torch.sin(pitch_rad)
    cy, sy = torch.cos(yaw_rad), torch.sin(yaw_rad)
    gx, gy, gz = gravity_b[:, 0], gravity_b[:, 1], gravity_b[:, 2]
    # Ry(pitch)
    x1 = cp * gx + sp * gz
    y1 = gy
    z1 = -sp * gx + cp * gz
    # Rx(roll)
    x2 = x1
    y2 = cr * y1 - sr * z1
    z2 = sr * y1 + cr * z1
    # Rz(yaw)
    x3 = cy * x2 - sy * y2
    y3 = sy * x2 + cy * y2
    z3 = z2
    return torch.stack((x3, y3, z3), dim=-1)
