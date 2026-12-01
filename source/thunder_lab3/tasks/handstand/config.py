"""Pure-Python / Torch constants and kinematic helpers for Thunder-Handstand-Spin-v0.

Kept free of Isaac Lab / Newton imports so every coordinate transform, target pose,
Thomas-flare rhythm formula, symmetry identity, and curriculum curve can be
unit-tested offline on any machine.
"""
from __future__ import annotations

import math
import torch

HANDSTAND_TASK_ID = "Thunder-Handstand-Spin-v0"
HANDSTAND_EXPERIMENT_NAME = "thunder_handstand_spin"
HANDSTAND_TERRAIN_SCHEMA = "thunder_handstand_flat_v1"
HANDSTAND_PHYSICS_SCHEMA = "newton_mjwarp_plane_handstand_v1"

HANDSTAND_FRAME_DIM = 57
HANDSTAND_HISTORY_LEN = 10
HANDSTAND_ACTOR_OBS_DIM = HANDSTAND_FRAME_DIM * HANDSTAND_HISTORY_LEN  # 570
HANDSTAND_CRITIC_DIM = 135
HANDSTAND_CMD_DIM = 7  # [v_fwd, v_lat, w_spin, handstand_cmd, flare_cmd, flare_sin, flare_cos]
HANDSTAND_W_SPIN_OBS_SCALE = 0.25

# PPO / MoE-CTS settings
HANDSTAND_ENTROPY_COEF = 0.005
HANDSTAND_TEACHER_ENV_RATIO = 0.5
HANDSTAND_DEFAULT_NUM_ENVS = 16384
HANDSTAND_TARGET_UPDATES = 50000

# Action scaling (wider than stair locomotion to span 4-wheel -> handstand -> Thomas flare cleanly)
HANDSTAND_HIP_ACTION_SCALE = 0.25
HANDSTAND_LEG_ACTION_SCALE = 0.50
HANDSTAND_WHEEL_ACTION_SCALE = 8.0

# Sim2Real domain randomization for high-dynamic flat-ground handstand & spin
HANDSTAND_FRICTION_RANGE = (0.40, 1.80)
HANDSTAND_IMU_TILT_BIAS_RAD = 0.03
HANDSTAND_SOLVER_NJMAX = 256

# Full-body 49.15 kg CoM-balanced front-wheel handstand pose (pitch=+90 deg):
# CoM horizontal offset over front wheel axle = 0.07 cm, nose clearance = 33.4 cm,
# base height = 0.775 m, rear wheel height = 1.424 m, exact sagittal symmetry.
HANDSTAND_POSE = {
    "fr_hip_joint": 0.0, "fr_thigh_joint": -2.05, "fr_calf_joint": 1.55,
    "fl_hip_joint": 0.0, "fl_thigh_joint": 2.05, "fl_calf_joint": -1.55,
    "rr_hip_joint": 0.0, "rr_thigh_joint": 2.00, "rr_calf_joint": -1.40,
    "rl_hip_joint": 0.0, "rl_thigh_joint": -2.00, "rl_calf_joint": 1.40,
    "fr_foot_joint": 0.0, "fl_foot_joint": 0.0, "rr_foot_joint": 0.0, "rl_foot_joint": 0.0,
}
HANDSTAND_BASE_HEIGHT = 0.775
HANDSTAND_SPAWN_HEIGHT = 0.790
HANDSTAND_SPAWN_PITCH_RAD = math.radians(88.0)

HANDSTAND_TARGET_PITCH_RAD = math.radians(88.0)
FLARE_TARGET_PITCH_RAD = math.radians(82.0)

# Rear-leg posture targets in canonical [rr_hip, rr_thigh, rr_calf, rl_hip, rl_thigh, rl_calf] order
REAR_HANDSTAND_TARGET = (0.0, 2.00, -1.40, 0.0, -2.00, 1.40)

# Thomas flare rear-leg counter-phased circular sweep parameters (verified inside URDF limits & sagittally symmetric)
FLARE_HIP_BIAS = 0.22
FLARE_HIP_AMP = 0.16
FLARE_THIGH_CENTER = 1.70
FLARE_THIGH_AMP = 0.85
FLARE_CALF_CENTER = 0.95
FLARE_CALF_AMP = 0.35

# Curriculum schedules: (iteration, value) piecewise-linear knots
RSI_PROB_SCHEDULE = ((0.0, 0.50), (2000.0, 0.50), (6000.0, 0.25))
HANDSTAND_LIN_VEL_SCHEDULE = ((0.0, 0.50), (2500.0, 1.00), (6000.0, 1.50))
HANDSTAND_ANG_VEL_SCHEDULE = ((0.0, 1.50), (2500.0, 3.00), (6000.0, 4.00))
FLARE_SPIN_MIN_SCHEDULE = ((0.0, 1.50), (2000.0, 2.50), (5000.0, 3.50), (8000.0, 4.00))
FLARE_SPIN_MAX_SCHEDULE = ((0.0, 3.50), (2000.0, 6.00), (5000.0, 8.50), (8000.0, 10.50))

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
        "handstand_lin_vel_max": piecewise_linear(current_iteration, HANDSTAND_LIN_VEL_SCHEDULE),
        "handstand_ang_vel_max": piecewise_linear(current_iteration, HANDSTAND_ANG_VEL_SCHEDULE),
        "flare_spin_min": piecewise_linear(current_iteration, FLARE_SPIN_MIN_SCHEDULE),
        "flare_spin_max": piecewise_linear(current_iteration, FLARE_SPIN_MAX_SCHEDULE),
    }


def horizontal_heading_frame(root_quat_xyzw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute singularity-free horizontal unit vectors (f_h, y_h) in world frame.

    Uses Isaac Lab 3 / Newton XYZW quaternion convention.
    - ``y_h`` is the horizontal projection of body +Y (left wheel-axle axis).
    - ``f_h = y_h x u_w`` is the forward rolling direction perpendicular to the wheel axle.
    Works continuously from flat 4-wheel stance (pitch=0) through vertical handstand (pitch=+90 deg)
    with zero gimbal lock.
    """
    qx, qy, qz, qw = root_quat_xyzw.unbind(dim=-1)
    # Second column of R_wb (body +Y in world frame)
    yb_x = 2.0 * (qx * qy - qw * qz)
    yb_y = 1.0 - 2.0 * (qx * qx + qz * qz)
    norm = torch.hypot(yb_x, yb_y)
    # Fallback to (0, 1) only if body +Y is nearly vertical (rolled ~90 deg sideways)
    valid = norm > 1.0e-4
    yh_x = torch.where(valid, yb_x / norm.clamp_min(1.0e-6), torch.zeros_like(yb_x))
    yh_y = torch.where(valid, yb_y / norm.clamp_min(1.0e-6), torch.ones_like(yb_y))
    # f_h = (yh_x, yh_y, 0) x (0, 0, 1) = (yh_y, -yh_x, 0)
    fh = torch.stack((yh_y, -yh_x), dim=-1)
    yh = torch.stack((yh_x, yh_y), dim=-1)
    return fh, yh


def vertical_spin_rate(root_ang_vel_b: torch.Tensor, projected_gravity_b: torch.Tensor) -> torch.Tensor:
    """Exact angular velocity around world +Z (up), singularity-free at any body orientation.

    Identity: ``-w_b . g_b = w_b^T R_wb^T (0, 0, 1)^T = (R_wb w_b)_z = w_world_z``.
    """
    return -(root_ang_vel_b * projected_gravity_b).sum(dim=-1)


def target_gravity_b(handstand_cmd: torch.Tensor, flare_cmd: torch.Tensor) -> torch.Tensor:
    """Desired body-frame unit gravity vector for 4-wheel, handstand, and Thomas-flare modes."""
    hs_pitch = torch.where(
        flare_cmd > 0.5,
        torch.full_like(handstand_cmd, FLARE_TARGET_PITCH_RAD),
        torch.full_like(handstand_cmd, HANDSTAND_TARGET_PITCH_RAD),
    )
    pitch = handstand_cmd.clamp(0.0, 1.0) * hs_pitch
    return torch.stack((torch.sin(pitch), torch.zeros_like(pitch), -torch.cos(pitch)), dim=-1)


def thomas_flare_rear_targets(flare_sin: torch.Tensor, flare_cos: torch.Tensor) -> torch.Tensor:
    """Counter-phased 3D circular rear-leg flare targets [rr_hip, rr_thigh, rr_calf, rl_hip, rl_thigh, rl_calf].

    Exact sagittal mirror involution holds when swapping RR<->RL, negating all joint signs,
    and negating (flare_sin, flare_cos) (i.e. shifting flare phase by pi).
    """
    rr_hip = -FLARE_HIP_BIAS + FLARE_HIP_AMP * flare_cos
    rr_thigh = FLARE_THIGH_CENTER + FLARE_THIGH_AMP * flare_sin
    rr_calf = -FLARE_CALF_CENTER - FLARE_CALF_AMP * flare_cos
    rl_hip = FLARE_HIP_BIAS + FLARE_HIP_AMP * flare_cos
    rl_thigh = -FLARE_THIGH_CENTER + FLARE_THIGH_AMP * flare_sin
    rl_calf = FLARE_CALF_CENTER - FLARE_CALF_AMP * flare_cos
    return torch.stack((rr_hip, rr_thigh, rr_calf, rl_hip, rl_thigh, rl_calf), dim=-1)


def scale_handstand_command_obs(command: torch.Tensor) -> torch.Tensor:
    """Scale 7-D handstand command for neural network input (w_spin scaled by 0.25)."""
    scale = command.new_tensor([1.0, 1.0, HANDSTAND_W_SPIN_OBS_SCALE, 1.0, 1.0, 1.0, 1.0])
    return command * scale


def handstand_alignment_gate(projected_gravity_b: torch.Tensor, target_g: torch.Tensor) -> torch.Tensor:
    """Smooth progress gate in [0, 1] ramping from dot=0.3 (~72 deg error) to dot=1.0 (aligned)."""
    cos_sim = (projected_gravity_b * target_g).sum(dim=-1)
    return ((cos_sim - 0.3) / 0.7).clamp(0.0, 1.0)
