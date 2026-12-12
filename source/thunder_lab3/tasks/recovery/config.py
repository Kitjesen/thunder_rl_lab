"""Pure-Python / Torch constants and helpers for Thunder-Recovery-v0 (all-pose, all-terrain fall recovery).

Synthesizes:
  - L2R (Deng et al., IIT, arXiv:2506.05516): wheel-leg coordination (modest wheel velocity assist
    cutting leg torque 15-26%), episode dynamic reward shaping (DS), and auxiliary penalty curriculum (CW).
  - FR-Net (Lu et al., HKU, IEEE RA-L 2025, arXiv:2509.11504): privileged mass-contact + 187-ray
    terrain distillation (via Thunder's 8-Expert MoE-CTS), horizontal contact shear force penalty,
    in-place XY anchor, and progressive 10-level complex terrain curriculum.
  - Thunder V5 (49.15 kg) & BrainStem SafetyGate / RecoveryRuntime hardware contract:
    strict < 3.14 rad leg target bounds, 12 rad/s leg rate limit, airborne wheel spin suppression,
    top-LiDAR (lidar2) impact protection, wheel-pair self-collision guard, and exact -g_z >= 0.94 /
    ||omega|| <= 0.20 rad/s x 0.5 s upright handover target.
"""
from __future__ import annotations

import math
import torch

from thunder_lab3.assets.contract import POSE, POSE_CONTACT_HEIGHT

RECOVERY_VERSION = "0.0.15"
RECOVERY_TASK_ID = "Thunder-Recovery-v0"
RECOVERY_POLISH_TASK_ID = "Thunder-Recovery-Polish-v0"
RECOVERY_EXPERIMENT_NAME = "thunder_recovery"
RECOVERY_TERRAIN_SCHEMA = "thunder_recovery_allterrain_v2"
RECOVERY_PHYSICS_SCHEMA = "newton_mjwarp_recovery_flatback_v2"

# Native BrainStem PolicyPackage v2 observation schema:
#   [ang_vel*0.25 (3), gravity (3), dof_pos_12 (12), dof_vel_16*0.05 (16), last_action (16)] = 50-D x 10
RECOVERY_FRAME_DIM = 50
RECOVERY_HISTORY_LEN = 10
RECOVERY_ACTOR_OBS_DIM = RECOVERY_FRAME_DIM * RECOVERY_HISTORY_LEN  # 500
RECOVERY_HEIGHT_SCAN_DIM = 187
RECOVERY_BODY_CONTACT_DIM = 13  # base_link(1) + hips(4) + thighs(4) + calves(4)
RECOVERY_CRITIC_DIM = 335

# Exact sagittal mirror permutation & signs (for PPO num_aug=2 ONLY; exact_equivariance MUST stay False
# so dead-center supine roll=180 deg breaks left/right symmetry cleanly without Buridan's-ass deadlock).
RECOVERY_ACTION_PERM_16: tuple[int, ...] = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14)
RECOVERY_FOOT_PERM_4: tuple[int, ...] = (1, 0, 3, 2)
RECOVERY_GAIN_PERM_16: tuple[int, ...] = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14)
RECOVERY_BODY_CONTACT_PERM_13: tuple[int, ...] = (
    0,              # base_link
    2, 1, 4, 3,     # hips: FR,FL,RR,RL -> FL,FR,RL,RR
    6, 5, 8, 7,     # thighs
    10, 9, 12, 11,  # calves
)
RECOVERY_FRAME_PERM_50: tuple[int, ...] = (
    0, 1, 2,                                        # root_ang_vel_b
    3, 4, 5,                                        # projected_gravity_b
    *(6 + i for i in RECOVERY_ACTION_PERM_16[:12]), # leg_pos_rel (12)
    *(18 + i for i in RECOVERY_ACTION_PERM_16),     # joint_vel (16)
    *(34 + i for i in RECOVERY_ACTION_PERM_16),     # prev_actions (16)
)
RECOVERY_FRAME_SIGN_50: tuple[float, ...] = (
    -1.0, 1.0, -1.0,   # root_ang_vel_b
    1.0, -1.0, 1.0,    # projected_gravity_b
    *((-1.0,) * 12),   # leg_pos_rel
    *((-1.0,) * 16),   # joint_vel
    *((-1.0,) * 16),   # prev_actions
)

# PPO / MoE-CTS settings (matches proven fast 5090 Thunder settings)
RECOVERY_ENTROPY_COEF = 0.0025
RECOVERY_TEACHER_ENV_RATIO = 0.5
RECOVERY_DEFAULT_NUM_ENVS = 16384
RECOVERY_TARGET_UPDATES = 4000
RECOVERY_EPISODE_LENGTH_S = 8.0
RECOVERY_SOLVER_NJMAX = 640  # Extra contact headroom for supine/side multi-link stair/box contacts

# Action scaling & hardware-safe joint limits (strictly inside BrainStem SafetyGate |q| <= 3.14 rad)
# Per-group scales match BrainStem PolicyPackage v2 action_decode.scale_per_group: [hip, thigh, calf, wheel].
# Wider thigh/calf scales (1.25 / 1.00) let N(0,1) exploration reach full [-2.95, +2.95] behind-back rollover poses!
RECOVERY_HIP_ACTION_SCALE = 0.25
RECOVERY_THIGH_ACTION_SCALE = 1.25
RECOVERY_CALF_ACTION_SCALE = 1.00
RECOVERY_LEG_ACTION_SCALE = 1.00
RECOVERY_WHEEL_ACTION_SCALE = 2.5   # Controlled L2R wheel-leg assist & active slope/stair braking feedforward
RECOVERY_WHEEL_VEL_CLIP = 8.0       # Uphill slope/stair braking feedforward headroom (clamped cleanly by wheel effort)
RECOVERY_LEG_TARGET_RATE_LIMIT = 7.4  # Stage-1 leg slew cap (rad/s)
RECOVERY_POLISH_LEG_TARGET_RATE_LIMIT = 5.8  # Stage-2 crisp yet low-regen hydraulic leg slew cap (rad/s)

RECOVERY_LEG_TARGET_BOUNDS: dict[str, tuple[float, float]] = {
    "fr_hip_joint": (-0.39, 0.39),
    "fr_thigh_joint": (-2.70, -0.02),
    "fr_calf_joint": (0.10, 2.55),
    "fl_hip_joint": (-0.39, 0.39),
    "fl_thigh_joint": (0.02, 2.70),
    "fl_calf_joint": (-2.55, -0.10),
    "rr_hip_joint": (-0.39, 0.39),
    "rr_thigh_joint": (0.02, 2.70),
    "rr_calf_joint": (-2.55, -0.10),
    "rl_hip_joint": (-0.39, 0.39),
    "rl_thigh_joint": (-2.70, -0.02),
    "rl_calf_joint": (0.10, 2.55),
}

# Nominal standing target & wheel geometry (aligned exactly to canonical X-stance POSE height)
RECOVERY_TARGET_HEIGHT = float(POSE_CONTACT_HEIGHT)
RECOVERY_LEG_KP_NOMINAL = 75.0
RECOVERY_LEG_KD_NOMINAL = 6.0
RECOVERY_WHEEL_RADIUS_M = 0.100
RECOVERY_WHEEL_CONTACT_THRESHOLD_N = 10.0
RECOVERY_BODY_CONTACT_THRESHOLD_N = 15.0
RECOVERY_BASE_IMPACT_THRESHOLD_N = 180.0
RECOVERY_LEG_TORQUE_SOFT_LIMIT_NM = 88.0
RECOVERY_SAFE_BASE_OMEGA_RAD_S = 3.2
RECOVERY_SAFE_LEG_VEL_RAD_S = 5.0
RECOVERY_WHEEL_MIN_GAP_M = 0.06  # Minimum ipsilateral front-rear tire surface clearance (m)

# BrainStem RecoveryRuntime upright acceptance thresholds (training promotion allows exploration noise)
BRAINSTEM_UPRIGHT_NEG_GZ = 0.92     # tilt <= 23 deg (stillness reward locks to -g_z > 0.98)
BRAINSTEM_UPRIGHT_MAX_OMEGA = 0.80  # rad/s during noisy PPO exploration (deterministic ONNX < 0.20 rad/s)
BRAINSTEM_UPRIGHT_HOLD_STEPS = 20   # 20 ticks @ 50 Hz = 0.40 s continuous hold
RECOVERY_PROMOTE_MIN_HEIGHT = 0.33
RECOVERY_PROMOTE_MAX_XY_DISP = 1.20
RECOVERY_DEMOTE_MAX_XY_DISP = 1.80

# L2R dynamic shaping & auxiliary curriculum schedules
RECOVERY_DS_FLOOR = 0.20
RECOVERY_DS_RAMP_S = 2.50
RECOVERY_DS_POWER = 3.0
RECOVERY_AUX_CW_INIT = 0.05
RECOVERY_AUX_CW_FINAL = 1.00
RECOVERY_AUX_CW_START_ITER = 150
RECOVERY_AUX_CW_END_ITER = 1600
RECOVERY_HARD_POSE_START_PROB = 0.75
RECOVERY_HARD_POSE_FINAL_PROB = 0.86
RECOVERY_HARD_POSE_END_ITER = 600

# Sim2Real domain randomization (Thunder V5 49.15 kg)
RECOVERY_FRICTION_RANGE = (0.18, 1.80)
RECOVERY_LOW_FRICTION_RANGE = (0.18, 0.45)  # Wet/icy ceramic tile
RECOVERY_HIGH_FRICTION_RANGE = (0.45, 1.80)
RECOVERY_LOW_FRICTION_PROB = 0.45
RECOVERY_MASS_SCALE_RANGE = (0.82, 1.22)
RECOVERY_BASE_COM_RANGE = {
    "x": (-0.07, 0.07),
    "y": (-0.04, 0.04),
    "z": (-0.04, 0.05),
}
RECOVERY_BASE_COM_BUCKETS = 12
RECOVERY_KP_SCALE_RANGE = (0.80, 1.20)
RECOVERY_KD_SCALE_LEG_RANGE = (0.80, 1.20)
RECOVERY_WHEEL_KD_NOMINAL = 4.5
RECOVERY_WHEEL_KD_RANGE = (0.67, 1.45)  # 3.0..6.5 Nm*s/rad aligned with BrainStem stand_kd.wheel=5.0 for zero-slide slope parking
RECOVERY_EFFORT_SCALE_LEG_RANGE = (0.60, 0.85)    # 72..102 Nm crisp 1-shot rollover headroom under battery sag
RECOVERY_EFFORT_SCALE_WHEEL_RANGE = (0.75, 1.00)  # 12.8..17.0 Nm real Thunder V5 wheel braking torque on 20-30 deg slopes/stairs
RECOVERY_JOINT_FRICTION_LEG_RANGE = (0.0, 3.0)    # Gearbox friction (Nm)
RECOVERY_JOINT_ARMATURE_LEG_RANGE = (0.0, 0.09)   # Reflected rotor inertia (kg*m^2)
RECOVERY_JOINT_FRICTION_WHEEL_RANGE = (0.0, 0.60) # Safe upper bound learned from handstand v0.3.2
RECOVERY_ACTION_DELAY_MAX_STEPS = 3               # 0..60 ms CAN/IMU control latency
RECOVERY_ACTION_DELAY_JITTER_PROB = 0.20
RECOVERY_WHEEL_PASSIVE_ZERO_PROB = 0.10           # 10% passive-wheel episodes (with strong kd=4.5 brake -> zero downhill runaway)
RECOVERY_SINGLE_LEG_FAULT_PROB = 0.06             # 6% realistic single-leg thermal derating (18-45% = 22-54 Nm, no infeasible 0 Nm drag)
RECOVERY_LOCKED_WHEEL_PROB = 0.10                 # 10% locked/high-drag wheel brake envs (kd_wheel = 6.75..9.9)
RECOVERY_ASYM_WHEEL_PROB = 0.08                   # 8% asymmetric muddy left-vs-right wheel drag DR (kd = 10.8..18.9 vs normal)
RECOVERY_COMPACT_ROLLOVER_HEIGHT_M = 0.60         # Target compact rollover envelope (m) for low-ceiling/under-table escape
RECOVERY_WALL_RAY_JUMP_M = 0.50                   # Vertical jump threshold identifying 0.75 m walls vs <=0.22 m curbs/stairs/slopes
RECOVERY_IMU_TILT_BIAS_RAD = 0.04                 # +-2.3 deg 3D IMU mounting bias
RECOVERY_GYRO_BIAS_RAD_S = 0.10                   # +-0.10 rad/s gyro drift
RECOVERY_ENCODER_ZERO_BIAS_RAD = 0.035            # +-2.0 deg encoder calibration zero drift
RECOVERY_PUSH_INTERVAL_RANGE_S = (4.5, 6.5)
RECOVERY_PUSH_LIN_VEL_RANGE = (-0.35, 0.35)
RECOVERY_PUSH_ANG_VEL_RANGE = (-0.35, 0.35)
RECOVERY_MAX_INIT_TERRAIN_LEVEL = 1

# Canonical body ordering for FR-Net mass & 13-body contact observations
RECOVERY_BODY_CONTACT_NAMES: tuple[str, ...] = (
    "base_link",
    "fr_hip_link", "fl_hip_Link", "rr_hip_Link", "rl_hip_Link",
    "fr_thigh_Link", "fl_thigh_Link", "rr_thigh_Link", "rl_thigh_Link",
    "fr_calf_Link", "fl_calf_Link", "rr_calf_Link", "rl_calf_Link",
)
RECOVERY_THIGH_CALF_BODY_NAMES: tuple[str, ...] = (
    "fr_thigh_Link", "fl_thigh_Link", "rr_thigh_Link", "rl_thigh_Link",
    "fr_calf_Link", "fl_calf_Link", "rr_calf_Link", "rl_calf_Link",
)
RECOVERY_NOMINAL_MASSES_KG: tuple[float, float, float, float] = (
    18.6993,  # base_link
    2.1936,   # hip
    2.9633,   # thigh
    1.7318,   # calf
)

# Collapsed / prone / tucked reference leg angles for realistic resting fall initialization
RECOVERY_PRONE_COLLAPSE_POSE: dict[str, float] = {
    "fr_hip_joint": -0.05, "fr_thigh_joint": -1.35, "fr_calf_joint": 2.42,
    "fl_hip_joint": 0.05,  "fl_thigh_joint": 1.35,  "fl_calf_joint": -2.42,
    "rr_hip_joint": 0.05,  "rr_thigh_joint": 1.35,  "rr_calf_joint": -2.42,
    "rl_hip_joint": -0.05, "rl_thigh_joint": -1.35, "rl_calf_joint": 2.42,
    "fr_foot_joint": 0.0,  "fl_foot_joint": 0.0,    "rr_foot_joint": 0.0, "rl_foot_joint": 0.0,
}

# Pre-crossed ipsilateral shin scissor poses (exact sagittal mirror pair, strictly inside real no-above-torso thigh limits)
RECOVERY_SCISSOR_RIGHT_POSE: dict[str, float] = {
    "fr_hip_joint": -0.18, "fr_thigh_joint": -0.20, "fr_calf_joint": 2.15,
    "fl_hip_joint": 0.18,  "fl_thigh_joint": 1.15,  "fl_calf_joint": -2.45,
    "rr_hip_joint": -0.25, "rr_thigh_joint": 0.25,  "rr_calf_joint": -0.95,
    "rl_hip_joint": 0.08,  "rl_thigh_joint": -1.10, "rl_calf_joint": 1.55,
    "fr_foot_joint": 0.0,  "fl_foot_joint": 0.0,    "rr_foot_joint": 0.0, "rl_foot_joint": 0.0,
}
RECOVERY_SCISSOR_LEFT_POSE: dict[str, float] = {
    "fr_hip_joint": -0.18, "fr_thigh_joint": -1.15, "fr_calf_joint": 2.45,
    "fl_hip_joint": 0.18,  "fl_thigh_joint": 0.20,  "fl_calf_joint": -2.15,
    "rr_hip_joint": -0.08, "rr_thigh_joint": 1.10,  "rr_calf_joint": -1.55,
    "rl_hip_joint": 0.25,  "rl_thigh_joint": -0.25, "rl_calf_joint": 0.95,
    "fr_foot_joint": 0.0,  "fl_foot_joint": 0.0,    "rr_foot_joint": 0.0, "rl_foot_joint": 0.0,
}


def upright_gate(projected_gravity_b: torch.Tensor, start_neg_gz: float = 0.65, full_neg_gz: float = 0.95) -> torch.Tensor:
    """Smooth state gate in [0, 1] turning on as the torso approaches upright (-g_z -> 1.0)."""
    neg_gz = -projected_gravity_b[:, 2]
    span = max(float(full_neg_gz - start_neg_gz), 1.0e-6)
    return ((neg_gz - float(start_neg_gz)) / span).clamp(0.0, 1.0)


def dynamic_shaping_factor(
    episode_time_s: torch.Tensor,
    floor: float = RECOVERY_DS_FLOOR,
    ramp_s: float = RECOVERY_DS_RAMP_S,
    power: float = RECOVERY_DS_POWER,
) -> torch.Tensor:
    """L2R episode-based dynamic reward shaping factor in [floor, 1.0]."""
    frac = (episode_time_s / max(float(ramp_s), 1.0e-6)).clamp(0.0, 1.0)
    return float(floor) + (1.0 - float(floor)) * frac.pow(float(power))


def auxiliary_curriculum_weight(
    iteration: float,
    init_w: float = RECOVERY_AUX_CW_INIT,
    final_w: float = RECOVERY_AUX_CW_FINAL,
    end_iter: float = RECOVERY_AUX_CW_END_ITER,
    start_iter: float = RECOVERY_AUX_CW_START_ITER,
) -> float:
    """Delayed L2R CW ramp: free rollover discovery (init_w) until start_iter, then smooth ramp to final_w."""
    span = max(float(end_iter) - float(start_iter), 1.0)
    frac = max(0.0, min((float(iteration) - float(start_iter)) / span, 1.0))
    return float(init_w) + frac * (float(final_w) - float(init_w))


def hard_pose_probability(
    iteration: float,
    start_prob: float = RECOVERY_HARD_POSE_START_PROB,
    final_prob: float = RECOVERY_HARD_POSE_FINAL_PROB,
    end_iter: float = RECOVERY_HARD_POSE_END_ITER,
) -> float:
    """Fraction of resets initialized in supine/side/extreme-pitch falls vs prone/collapsed."""
    frac = max(0.0, min(float(iteration) / max(float(end_iter), 1.0), 1.0))
    return float(start_prob) + frac * (float(final_prob) - float(start_prob))


def apply_gravity_tilt_bias_3d(
    gravity: torch.Tensor,
    roll_bias: torch.Tensor,
    pitch_bias: torch.Tensor,
    yaw_bias: torch.Tensor,
) -> torch.Tensor:
    """Rotate projected gravity by per-episode 3D IMU mounting bias (Rx, Ry, Rz)."""
    cr, sr = torch.cos(roll_bias), torch.sin(roll_bias)
    cp, sp = torch.cos(pitch_bias), torch.sin(pitch_bias)
    cy, sy = torch.cos(yaw_bias), torch.sin(yaw_bias)
    gx, gy, gz = gravity[:, 0], gravity[:, 1], gravity[:, 2]
    # Rx(roll)
    y1 = cr * gy - sr * gz
    z1 = sr * gy + cr * gz
    # Ry(pitch)
    x2 = cp * gx + sp * z1
    z2 = -sp * gx + cp * z1
    # Rz(yaw)
    x3 = cy * x2 - sy * y1
    y3 = sy * x2 + cy * y1
    return torch.stack((x3, y3, z2), dim=-1)


def is_brainstem_upright(
    projected_gravity_b: torch.Tensor,
    root_ang_vel_b: torch.Tensor,
    base_height_rel: torch.Tensor,
    wheel_contact_count: torch.Tensor,
    xy_disp: torch.Tensor,
    *,
    min_neg_gz: float = BRAINSTEM_UPRIGHT_NEG_GZ,
    max_omega: float = BRAINSTEM_UPRIGHT_MAX_OMEGA,
    min_height: float = RECOVERY_PROMOTE_MIN_HEIGHT,
    min_wheels: int = 3,
    max_xy_disp: float | torch.Tensor = RECOVERY_PROMOTE_MAX_XY_DISP,
) -> torch.Tensor:
    """Per-env boolean check matching BrainStem RecoveryRuntime upright handover criteria."""
    neg_gz = -projected_gravity_b[:, 2]
    omega_norm = torch.linalg.vector_norm(root_ang_vel_b, dim=-1)
    return (
        (neg_gz >= float(min_neg_gz))
        & (omega_norm <= float(max_omega))
        & (base_height_rel >= float(min_height))
        & (wheel_contact_count >= int(min_wheels))
        & (xy_disp <= max_xy_disp)
    )


def default_pose_height() -> float:
    return float(POSE_CONTACT_HEIGHT)


def default_pose_dict() -> dict[str, float]:
    return dict(POSE)


def build_curb_step_ledges_mesh(
    size: tuple[float, float] = (8.0, 8.0),
    step_height: float = 0.18,
    border_width: float = 0.60,
    base_thickness: float = 0.10,
):
    """Build a watertight 7x7 alternating sidewalk-curb terrace tile (1.3-1.4 m shelves, 90-deg drop lips).

    Every column extrudes cleanly from -base_thickness to top_z (0.0 or +step_height) with zero coplanar
    overlaps, placing sharp unilateral curb ledges right across the Chebyshev [1.10, 2.75] m spawn ring.
    """
    import numpy as np
    import trimesh

    size_x, size_y = float(size[0]), float(size[1])
    h = max(0.0, float(step_height))
    b = float(border_width)
    bottom_z = -float(base_thickness)
    # 7 non-overlapping strips along X and Y: outer border + 5 wide (~1.36 m) curb terraces
    inner_x = size_x - 2.0 * b
    inner_y = size_y - 2.0 * b
    if inner_x <= 1.0 or inner_y <= 1.0:
        raise ValueError(f"Curb tile too small for border_width={b}: size={size}")
    xs = [0.0, b] + [b + inner_x * k / 5.0 for k in range(1, 5)] + [size_x - b, size_x]
    ys = [0.0, b] + [b + inner_y * k / 5.0 for k in range(1, 5)] + [size_y - b, size_y]

    boxes = []
    for ix in range(len(xs) - 1):
        x0, x1 = xs[ix], xs[ix + 1]
        for iy in range(len(ys) - 1):
            y0, y1 = ys[iy], ys[iy + 1]
            is_inner = (1 <= ix <= 5) and (1 <= iy <= 5)
            # Center cell (3, 3) stays at z=0.0; adjacent shelves alternate +h / 0.0 for crisp unilateral drops
            top_z = h if (is_inner and ((ix + iy) % 2 == 1)) else 0.0
            extents = (x1 - x0, y1 - y0, top_z - bottom_z)
            center = (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (top_z + bottom_z))
            boxes.append(
                trimesh.creation.box(
                    extents=extents,
                    transform=trimesh.transformations.translation_matrix(center),
                )
            )
    mesh = trimesh.util.concatenate(boxes)
    origin = np.array((0.5 * size_x, 0.5 * size_y, 0.0), dtype=np.float64)
    return mesh, origin


def build_walled_corridor_corners_mesh(
    size: tuple[float, float] = (8.0, 8.0),
    aisle_width: float = 1.35,
    wall_height: float = 0.75,
    wall_thickness: float = 0.22,
    border_margin: float = 0.80,
    base_thickness: float = 0.10,
):
    """Build a watertight '+' narrow corridor + 4x 90-deg L-corner walled tile on a solid floor slab.

    Creates perpendicular narrow aisles of width aisle_width (1.65 m -> 1.15 m across L0..L9) and four
    outer 90-deg L-corner alcoves bounded by 0.75 m vertical concrete walls, with open center origin (4, 4, 0).
    """
    import numpy as np
    import trimesh

    size_x, size_y = float(size[0]), float(size[1])
    cx, cy = 0.5 * size_x, 0.5 * size_y
    half_a = 0.5 * float(aisle_width)
    wt = float(wall_thickness)
    wh = float(wall_height)
    r_out = min(cx, cy) - float(border_margin)
    if half_a + wt >= r_out - 0.20:
        raise ValueError(f"Walled corridor aisle_width={aisle_width} too wide for tile size={size}")

    boxes = [
        # Solid watertight floor slab at z = 0.0
        trimesh.creation.box(
            extents=(size_x, size_y, float(base_thickness)),
            transform=trimesh.transformations.translation_matrix((cx, cy, -0.5 * float(base_thickness))),
        )
    ]

    def add_wall(x0: float, x1: float, y0: float, y1: float) -> None:
        lx0, lx1 = min(x0, x1), max(x0, x1)
        ly0, ly1 = min(y0, y1), max(y0, y1)
        if lx1 - lx0 <= 1e-6 or ly1 - ly0 <= 1e-6 or wh <= 1e-6:
            return
        boxes.append(
            trimesh.creation.box(
                extents=(lx1 - lx0, ly1 - ly0, wh),
                transform=trimesh.transformations.translation_matrix((0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1), 0.5 * wh)),
            )
        )

    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            # X-running wall rib forming the horizontal corridor & corner X-wall
            add_wall(cx + sx * half_a, cx + sx * r_out, cy + sy * half_a, cy + sy * (half_a + wt))
            # Y-running wall rib (non-overlapping beyond half_a + wt) forming the vertical corridor & corner Y-wall
            add_wall(cx + sx * half_a, cx + sx * (half_a + wt), cy + sy * (half_a + wt), cy + sy * r_out)

    mesh = trimesh.util.concatenate(boxes)
    origin = np.array((cx, cy, 0.0), dtype=np.float64)
    return mesh, origin
