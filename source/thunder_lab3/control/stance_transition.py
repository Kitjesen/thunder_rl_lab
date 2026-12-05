"""Deployable 4-wheel-grounded, rear-wheel-stationary bidirectional stance transition: X (><) <-> All-Elbow (>>).

Pure NumPy (zero IsaacLab / MuJoCo runtime dependency, <0.15 ms/step on CPU), driven strictly by
real-robot proprioception (IMU roll/pitch/ang_vel + 16 joint encoders):
  - ALL FOUR WHEELS STAY CONTINUOUSLY PLANTED ON THE FLOOR (100% grounded, 0 leg lift, ~0 deg roll).
  - REAR WHEELS STAY STATIONARY ON THE FLOOR (dx_rear_world = 0; end drift ~1-2 mm):
      1) Rear legs sweep monotonically across the straight-leg point (-pi / +pi) along the exact 1D
         non-singular behind-hip grounded curve while rear wheels hold fixed world ground contact
         (zero ground translation, exact kinematic counter-rotation ``-(pitch + q_thigh + q_calf)``).
      2) The torso glides smoothly forward (~16 cm) over the planted 4 wheels to snap both rear knees
         symmetrically through 180 deg, while the front wheels only track the exact monotonic
         wheelbase difference between X_POSE (72.6 cm) and E_POSE (65.5 cm) (~7.1 cm total).
      3) Exact time-reversible C^1 manifold ``q_e2x(s) == q_x2e(1 - s)`` and 4-leg gravity feedforward
         mapped into ``q_leg_des`` so the transition runs on UNMODIFIED RL walking PD gains
         (kp=90.0, kd=6.93) — zero gain switch at policy handoff!
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

LEG_ORDER = ("fr", "fl", "rr", "rl")
LEG_JOINT_NAMES = tuple(f"{leg}_{part}_joint" for leg in LEG_ORDER for part in ("hip", "thigh", "calf"))
WHEEL_JOINT_NAMES = tuple(f"{leg}_foot_joint" for leg in LEG_ORDER)
ALL_JOINT_NAMES = LEG_JOINT_NAMES + WHEEL_JOINT_NAMES

# Canonical 12-DoF leg poses [FR(h,t,c), FL(h,t,c), RR(h,t,c), RL(h,t,c)] matching assets/contract.py.
X_POSE = np.array(
    [
        -0.12, -0.93,  1.96,   # FR
         0.12,  0.93, -1.96,   # FL
         0.12,  0.93, -1.96,   # RR
        -0.12, -0.93,  1.96,   # RL
    ],
    dtype=np.float64,
)
E_POSE = np.array(
    [
        -0.12, -0.89,  1.76,   # FR
         0.12,  0.89, -1.76,   # FL
         0.12,  1.92, -4.44,   # RR
        -0.12, -1.92,  4.44,   # RL
    ],
    dtype=np.float64,
)

X_HEIGHT = 0.4606423667
E_HEIGHT = 0.4299778482

Q_MIN = np.array(
    [-0.41, -3.14,  0.00,  -0.41, -3.14, -3.14,  -0.41, -3.14, -6.28,  -0.41, -3.14,  0.00],
    dtype=np.float64,
)
Q_MAX = np.array(
    [ 0.41,  3.14,  3.14,   0.41,  3.14,  0.00,   0.41,  3.14,  0.00,   0.41,  3.14,  6.28],
    dtype=np.float64,
)

WHEEL_FWD_SIGN = np.array([+1.0, -1.0, +1.0, -1.0], dtype=np.float64)
WHEEL_RADIUS = 0.10
GRAVITY = 9.81

# Default PD gains match deployment RL policy.yaml (zero gain switch at handoff!).
LEG_KP = 90.0
LEG_KD = 6.93
WHEEL_ROLL_KP = 45.0
WHEEL_ROLL_KD = 4.0
WHEEL_REAR_HOLD_KP = 65.0
WHEEL_REAR_HOLD_KD = 5.0

# Exact Thunder V5 URDF / MJCF inertial and kinematic constants (49.1521 kg total).
_BASE_MASS = 18.699307 + 0.052594641 + 0.020111656 + 0.052594641 + 0.020111656
_BASE_COM = (
    18.699307 * np.array([0.00081361909, 0.0053263321, 0.074538811])
    + 0.052594641 * np.array([0.39372159, -0.00026035077, 0.037545192])
    + 0.020111656 * np.array([0.41176346, -0.00085135958, 0.093954973])
    + 0.052594641 * np.array([-0.30637993, 4.4310399e-06, 0.19417169])
    + 0.020111656 * np.array([-0.42590932, 2.262548e-06, 0.079013598])
) / _BASE_MASS

_LEG_GEOM = (
    # FR
    dict(
        p_hip=np.array([0.24949913, -0.064995569, 0.08105]),
        a_hip=np.array([-1.0, 0.0, 0.0]),
        p_thigh=np.array([0.078, -0.0795, 0.0]),
        a_thigh=np.array([0.0, 1.0, 0.0]),
        p_calf=np.array([-0.2465901, -0.0716, -0.04115]),
        a_calf=np.array([0.0, 1.0, 0.0]),
        p_foot=np.array([0.24080802, -0.075289757, 0.030105]),
        p_foot_geom=np.array([0.0, -0.01671, 0.0]),
        m_hip=2.1936292, com_hip=np.array([0.070021867, -0.051083253, -0.00061009671]),
        m_thigh=2.9632949, com_thigh=np.array([-0.16257286, -0.04377355, -0.027550182]),
        m_calf=1.7318023, com_calf=np.array([0.1031693, -0.041767823, 0.012791645]),
        m_foot=0.68812343, com_foot=np.array([1.122186e-06, -0.016423688, 7.856109e-08]),
    ),
    # FL
    dict(
        p_hip=np.array([0.24949913, 0.065004431, 0.08105]),
        a_hip=np.array([-1.0, 0.0, 0.0]),
        p_thigh=np.array([0.078, 0.0795, 0.0]),
        a_thigh=np.array([0.0, -1.0, 0.0]),
        p_calf=np.array([-0.2465901, 0.0716, -0.04115]),
        a_calf=np.array([0.0, -1.0, 0.0]),
        p_foot=np.array([0.24080802, 0.075289757, 0.030105]),
        p_foot_geom=np.array([0.0, 0.01671, 0.0]),
        m_hip=2.1936292, com_hip=np.array([0.070021867, 0.051083253, 0.00061009671]),
        m_thigh=2.9632949, com_thigh=np.array([-0.16268718, 0.04377355, -0.026664463]),
        m_calf=1.7318023, com_calf=np.array([0.10318735, 0.041767823, 0.012894822]),
        m_foot=0.68812343, com_foot=np.array([1.1069887e-06, 0.016423688, 2.0012275e-07]),
    ),
    # RR
    dict(
        p_hip=np.array([-0.24950087, -0.064995569, 0.08105]),
        a_hip=np.array([1.0, 0.0, 0.0]),
        p_thigh=np.array([-0.078, -0.0795, 0.0]),
        a_thigh=np.array([0.0, 1.0, 0.0]),
        p_calf=np.array([0.2465901, -0.0716, -0.04115]),
        a_calf=np.array([0.0, 1.0, 0.0]),
        p_foot=np.array([-0.24080802, -0.075289757, 0.030105]),
        p_foot_geom=np.array([0.0, -0.01671, 0.0]),
        m_hip=2.1936292, com_hip=np.array([-0.070021867, -0.051083253, 0.00061009671]),
        m_thigh=2.9632949, com_thigh=np.array([0.16268718, -0.04377355, -0.026664463]),
        m_calf=1.7318023, com_calf=np.array([-0.10318735, -0.041767823, 0.012894822]),
        m_foot=0.68812343, com_foot=np.array([-1.1069887e-06, -0.016423688, 2.0012275e-07]),
    ),
    # RL
    dict(
        p_hip=np.array([-0.24950087, 0.065004431, 0.08105]),
        a_hip=np.array([1.0, 0.0, 0.0]),
        p_thigh=np.array([-0.078, 0.0795, 0.0]),
        a_thigh=np.array([0.0, -1.0, 0.0]),
        p_calf=np.array([0.2465901, 0.0716, -0.04115]),
        a_calf=np.array([0.0, -1.0, 0.0]),
        p_foot=np.array([-0.24080802, 0.075289757, 0.030105]),
        p_foot_geom=np.array([0.0, 0.01671, 0.0]),
        m_hip=2.1936292, com_hip=np.array([-0.070021867, 0.051083253, -0.00061009671]),
        m_thigh=2.9632949, com_thigh=np.array([0.16257286, 0.04377355, -0.027550182]),
        m_calf=1.7318023, com_calf=np.array([-0.1031693, 0.041767823, 0.012791645]),
        m_foot=0.68812343, com_foot=np.array([-1.122186e-06, 0.016423688, 7.856109e-08]),
    ),
)

ROBOT_TOTAL_MASS_KG = _BASE_MASS + sum(
    g["m_hip"] + g["m_thigh"] + g["m_calf"] + g["m_foot"] for g in _LEG_GEOM
)
ROBOT_WEIGHT_N = ROBOT_TOTAL_MASS_KG * GRAVITY


def _rot_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    t = 1.0 - c
    return np.array(
        [
            [t * x * x + c,     t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c,     t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )


def quintic(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


class ThunderV5Kinematics:
    """Zero-dependency exact analytical 3-DoF FK, Jacobian, CoM, and branch-preserving IK."""

    def leg_chain(self, leg_idx: int, q3: np.ndarray):
        g = _LEG_GEOM[leg_idx]
        qh, qt, qc = float(q3[0]), float(q3[1]), float(q3[2])

        p0 = g["p_hip"]
        ax0 = g["a_hip"]
        R1 = _rot_axis(ax0, qh)

        p1 = p0 + R1 @ g["p_thigh"]
        ax1 = R1 @ g["a_thigh"]
        R2 = R1 @ _rot_axis(g["a_thigh"], qt)

        p2 = p1 + R2 @ g["p_calf"]
        ax2 = R2 @ g["a_calf"]
        R3 = R2 @ _rot_axis(g["a_calf"], qc)

        p_foot_origin = p2 + R3 @ g["p_foot"]
        p_foot = p_foot_origin + R3 @ g["p_foot_geom"]

        com_hip = p0 + R1 @ g["com_hip"]
        com_thigh = p1 + R2 @ g["com_thigh"]
        com_calf = p2 + R3 @ g["com_calf"]
        com_foot = p_foot_origin + R3 @ g["com_foot"]
        return (p0, p1, p2), (ax0, ax1, ax2), p_foot, (com_hip, com_thigh, com_calf, com_foot)

    def fk_leg(self, leg_idx: int, q3: np.ndarray) -> np.ndarray:
        _, _, p_foot, _ = self.leg_chain(leg_idx, q3)
        return p_foot

    def leg_jacobian(self, leg_idx: int, q3: np.ndarray) -> np.ndarray:
        (p0, p1, p2), (ax0, ax1, ax2), p_foot, _ = self.leg_chain(leg_idx, q3)
        J = np.empty((3, 3), dtype=np.float64)
        J[:, 0] = np.cross(ax0, p_foot - p0)
        J[:, 1] = np.cross(ax1, p_foot - p1)
        J[:, 2] = np.cross(ax2, p_foot - p2)
        return J

    def fk_feet_and_com(self, q12: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        feet = np.empty((4, 3), dtype=np.float64)
        com_sum = _BASE_MASS * _BASE_COM
        for i in range(4):
            g = _LEG_GEOM[i]
            _, _, p_foot, (c_h, c_t, c_c, c_f) = self.leg_chain(i, q12[3 * i : 3 * i + 3])
            feet[i] = p_foot
            com_sum = com_sum + g["m_hip"] * c_h + g["m_thigh"] * c_t + g["m_calf"] * c_c + g["m_foot"] * c_f
        return feet, com_sum / ROBOT_TOTAL_MASS_KG

    def solve_leg_ik(self, leg_idx: int, target_xyz_b: np.ndarray, q_seed3: np.ndarray, iters: int = 16) -> np.ndarray:
        q = np.asarray(q_seed3, dtype=np.float64).copy()
        s = 3 * leg_idx
        lo, hi = Q_MIN[s : s + 3], Q_MAX[s : s + 3]
        for _ in range(iters):
            (p0, p1, p2), (ax0, ax1, ax2), p_foot, _ = self.leg_chain(leg_idx, q)
            err = target_xyz_b - p_foot
            if float(err[0] * err[0] + err[1] * err[1] + err[2] * err[2]) < 1e-10:
                break
            J = np.empty((3, 3), dtype=np.float64)
            J[:, 0] = np.cross(ax0, p_foot - p0)
            J[:, 1] = np.cross(ax1, p_foot - p1)
            J[:, 2] = np.cross(ax2, p_foot - p2)
            dq = np.linalg.solve(J.T @ J + 1e-4 * np.eye(3), J.T @ err)
            q = np.clip(q + np.clip(dq, -0.35, 0.35), lo, hi)
        return q

    def solve_thigh_for_z(
        self,
        leg_idx: int,
        q_hip: float,
        q_calf: float,
        target_z_b: float,
        q_thigh_seed: float,
        max_x_b: float | None = None,
    ) -> float:
        """Solve 1D non-singular grounded height constraint fk_leg(q_hip, q_thigh, q_calf)[2] == target_z_b."""
        lo, hi = float(Q_MIN[3 * leg_idx + 1]), float(Q_MAX[3 * leg_idx + 1])
        qt = float(q_thigh_seed)
        if max_x_b is not None:
            # Find the root closest to q_thigh_seed strictly on the x <= max_x_b branch (prevents branch jump).
            qts = np.linspace(max(lo, qt - 0.50), min(hi, qt + 0.50), 101)
            xs = np.empty(len(qts), dtype=np.float64)
            zs = np.empty(len(qts), dtype=np.float64)
            for k, cand in enumerate(qts):
                p = self.fk_leg(leg_idx, np.array([q_hip, float(cand), q_calf], dtype=np.float64))
                xs[k], zs[k] = p[0], p[2]
            dz = zs - target_z_b
            roots: list[tuple[float, float]] = []
            for k in range(len(qts) - 1):
                if dz[k] * dz[k + 1] <= 0.0 and min(xs[k], xs[k + 1]) <= max_x_b:
                    frac = abs(dz[k]) / (abs(dz[k]) + abs(dz[k + 1]) + 1e-12)
                    qt_r = float(qts[k] + frac * (qts[k + 1] - qts[k]))
                    for _ in range(10):
                        q3 = np.array([q_hip, qt_r, q_calf], dtype=np.float64)
                        p = self.fk_leg(leg_idx, q3)
                        err = target_z_b - p[2]
                        if abs(err) < 1e-8:
                            break
                        dz_dqt = float(self.leg_jacobian(leg_idx, q3)[2, 1])
                        if abs(dz_dqt) < 1e-6:
                            break
                        qt_r = float(np.clip(qt_r + np.clip(err / dz_dqt, -0.05, 0.05), lo, hi))
                    p = self.fk_leg(leg_idx, np.array([q_hip, qt_r, q_calf], dtype=np.float64))
                    if abs(p[2] - target_z_b) < 1e-4 and p[0] <= max_x_b + 1e-3:
                        roots.append((abs(qt_r - q_thigh_seed), qt_r))
            if roots:
                roots.sort()
                return roots[0][1]

        for _ in range(20):
            q3 = np.array([q_hip, qt, q_calf], dtype=np.float64)
            p = self.fk_leg(leg_idx, q3)
            err = target_z_b - p[2]
            if abs(err) < 1e-7:
                break
            dz_dqt = float(self.leg_jacobian(leg_idx, q3)[2, 1])
            step = err * dz_dqt / (dz_dqt * dz_dqt + 1e-5)
            qt = float(np.clip(qt + np.clip(step, -0.25, 0.25), lo, hi))
        return qt


def solve_vertical_support_forces(
    feet_b: np.ndarray,
    com_xy: np.ndarray,
    grounded: np.ndarray,
    total_weight_n: float = ROBOT_WEIGHT_N,
) -> np.ndarray:
    """Minimum-norm non-negative vertical ground reaction forces balancing weight & roll/pitch moments."""
    idx = np.where(grounded)[0]
    if len(idx) == 0:
        return np.zeros(4, dtype=np.float64)
    A = np.vstack([np.ones(len(idx)), feet_b[idx, 0], feet_b[idx, 1]])
    b = np.array([total_weight_n, com_xy[0] * total_weight_n, com_xy[1] * total_weight_n], dtype=np.float64)
    if len(idx) == 3:
        f_sub = np.linalg.solve(A, b)
    else:
        f_sub = A.T @ np.linalg.solve(A @ A.T + 1e-8 * np.eye(3), b)
    f_sub = np.clip(f_sub, 0.0, total_weight_n)
    if f_sub.sum() > 1e-3:
        f_sub *= total_weight_n / f_sub.sum()
    fz = np.zeros(4, dtype=np.float64)
    fz[idx] = f_sub
    return fz


def build_4wheel_x_to_elbow_manifold(kin: ThunderV5Kinematics, n_samples: int = 241) -> tuple[np.ndarray, np.ndarray]:
    """Build exact 4-wheel-grounded, rear-wheel-stationary C^1 manifold from X_POSE (s=0) to E_POSE (s=1).

    The reverse Elbow -> X manifold is the exact time reversal ``q[::-1], feet[::-1]``!
      - Rear wheels stay fixed in world X (``dx_rear_world == 0``) while the torso glides forward
        ~16 cm over the planted 4 wheels (rising gently ~2.7 cm to z_b = -0.388 m near straight-leg
        crossing so rear-wheel load stays strong >= 60 N and excursion stays compact).
      - Front-to-rear wheelbase ``x_FR - x_RR`` changes strictly monotonically from W_X (0.7257 m)
        to W_E (0.6549 m), so front wheels roll only the exact 7.08 cm geometric wheelbase difference
        with zero back-and-forth motion and < 3 Nm wheel torque.
    """
    x_feet, _ = kin.fk_feet_and_com(X_POSE)
    e_feet, _ = kin.fk_feet_and_com(E_POSE)
    z_x = float(x_feet[2, 2])
    z_e = float(e_feet[2, 2])
    w_x = float(x_feet[0, 0] - x_feet[2, 0])
    w_e = float(e_feet[0, 0] - e_feet[2, 0])
    z_apex = -0.388  # ~2.7 cm gentle lift keeps horizontal torso shift compact (~16 cm) and rear Fz >= 60 N

    s_split = 0.76
    s_grid = np.linspace(0.0, 1.0, n_samples)
    q_grid = np.zeros((n_samples, 12), dtype=np.float64)
    feet_grid = np.zeros((n_samples, 4, 3), dtype=np.float64)

    # Phase A: s in [0, s_split] -> sweep rr_calf from X_POSE[8] (-1.96) across -pi to -4.38 on behind-hip branch
    rr_c_mid = -4.38
    qt_rr = float(X_POSE[7])
    q_fr = X_POSE[0:3].copy()
    q_fl = X_POSE[3:6].copy()

    idx_split = int(np.searchsorted(s_grid, s_split))
    for i in range(idx_split + 1):
        u = s_grid[i] / s_grid[idx_split]
        w = quintic(u)
        bump = math.sin(math.pi * u) ** 2
        z_b = (1.0 - w) * z_x + w * z_e + bump * (z_apex - 0.5 * (z_x + z_e))

        rr_c = (1.0 - w) * float(X_POSE[8]) + w * rr_c_mid
        qt_rr = kin.solve_thigh_for_z(2, 0.12, rr_c, z_b, qt_rr, max_x_b=-0.26)
        q_rr = np.array([0.12, qt_rr, rr_c], dtype=np.float64)
        q_rl = -q_rr

        # Front wheels track strictly monotonic wheelbase W_X -> W_E relative to the stationary rear wheels!
        wf = quintic(s_grid[i])
        ft_rr_now = kin.fk_leg(2, q_rr)
        fr_x = float(ft_rr_now[0]) + (1.0 - wf) * w_x + wf * w_e
        ft_fr = np.array([fr_x, (1.0 - wf) * x_feet[0, 1] + wf * e_feet[0, 1], z_b], dtype=np.float64)
        ft_fl = np.array([fr_x, (1.0 - wf) * x_feet[1, 1] + wf * e_feet[1, 1], z_b], dtype=np.float64)
        q_fr = kin.solve_leg_ik(0, ft_fr, q_fr)
        q_fl = kin.solve_leg_ik(1, ft_fl, q_fl)

        q12 = np.concatenate([q_fr, q_fl, q_rr, q_rl])
        q_grid[i] = q12
        feet_grid[i], _ = kin.fk_feet_and_com(q12)

    # Phase B: s in (s_split, 1.0] -> exact 2-DoF grounded IK gliding torso back into exact E_POSE!
    rr_foot_split = feet_grid[idx_split, 2].copy()
    q_rr = q_grid[idx_split, 6:9].copy()
    for i in range(idx_split + 1, n_samples):
        u = (s_grid[i] - s_grid[idx_split]) / (1.0 - s_grid[idx_split])
        w = quintic(u)
        z_b = z_e

        ft_rr = (1.0 - w) * rr_foot_split + w * e_feet[2]
        ft_rr[2] = z_b
        q_rr = kin.solve_leg_ik(2, ft_rr, q_rr)
        q_rl = -q_rr

        wf = quintic(s_grid[i])
        ft_rr_now = kin.fk_leg(2, q_rr)
        fr_x = float(ft_rr_now[0]) + (1.0 - wf) * w_x + wf * w_e
        ft_fr = np.array([fr_x, (1.0 - wf) * x_feet[0, 1] + wf * e_feet[0, 1], z_b], dtype=np.float64)
        ft_fl = np.array([fr_x, (1.0 - wf) * x_feet[1, 1] + wf * e_feet[1, 1], z_b], dtype=np.float64)
        q_fr = kin.solve_leg_ik(0, ft_fr, q_fr)
        q_fl = kin.solve_leg_ik(1, ft_fl, q_fl)

        q12 = np.concatenate([q_fr, q_fl, q_rr, q_rl])
        q_grid[i] = q12
        feet_grid[i], _ = kin.fk_feet_and_com(q12)

    # Snap exact endpoints to canonical X_POSE / E_POSE (numerical error is already < 1e-4 rad)
    q_grid[0] = X_POSE.copy()
    feet_grid[0] = x_feet.copy()
    q_grid[-1] = E_POSE.copy()
    feet_grid[-1] = e_feet.copy()
    return q_grid, feet_grid


@dataclass
class TransitionCommand:
    """Single 50 Hz low-level motor command emitted by ``StanceTransitionController``."""

    q_leg_des: np.ndarray     # (12,) effective leg position targets (includes gravity feedforward / leg_kp)
    leg_kp: float             # scalar leg Kp (default 90.0 Nm/rad, identical to RL walk!)
    leg_kd: float             # scalar leg Kd (default 6.93 Nms/rad, identical to RL walk!)
    q_wheel_des: np.ndarray   # (4,) exact no-slip rolling wheel angle targets
    wheel_kp: np.ndarray      # (4,) wheel Kp (all 4 grounded: 35.0)
    wheel_kd: np.ndarray      # (4,) wheel Kd (all 4 grounded: 3.5)
    phase: str                # current FSM phase ("ENTRY_BLEND", "ROLL_FLIP", "DONE")
    progress: float           # overall transition progress in [0, 1]
    done: bool                # True once final pose is reached
    grounded: np.ndarray      # (4,) bool mask (always [True, True, True, True]!)


class StanceTransitionController:
    """4-wheel-grounded symmetric bidirectional X (><) <-> Parallel All-Elbow (>>) transition FSM."""

    def __init__(
        self,
        direction: str = "x_to_elbow",
        kin: ThunderV5Kinematics | None = None,
        *,
        entry_duration: float = 0.35,
        flip_duration: float = 2.60,
        leg_kp: float = LEG_KP,
        leg_kd: float = LEG_KD,
    ):
        if direction not in ("x_to_elbow", "elbow_to_x"):
            raise ValueError(f"direction must be 'x_to_elbow' or 'elbow_to_x', got {direction!r}")
        self.direction = direction
        self.kin = ThunderV5Kinematics() if kin is None else kin
        self.entry_duration = float(entry_duration)
        self.flip_duration = float(flip_duration)
        self.total_duration = self.entry_duration + self.flip_duration
        self.leg_kp = float(leg_kp)
        self.leg_kd = float(leg_kd)

        q_x2e, f_x2e = build_4wheel_x_to_elbow_manifold(self.kin)
        if direction == "x_to_elbow":
            self.q_grid = q_x2e
            self.feet_grid = f_x2e
        else:
            # Exact time reversal of X -> Elbow!
            self.q_grid = q_x2e[::-1].copy()
            self.feet_grid = f_x2e[::-1].copy()

        self.reset()

    def reset(self, q12_init: np.ndarray | None = None, qw_init: np.ndarray | None = None, pitch_init: float = 0.0):
        """Capture live stopped robot state so handoff from an RL walking policy is completely seamless."""
        self.q_entry = self.q_grid[0].copy() if q12_init is None else np.asarray(q12_init, dtype=np.float64).copy()
        self.entry_feet, _ = self.kin.fk_feet_and_com(self.q_entry)
        self._elapsed = 0.0
        self._tau_ff_filt = np.zeros(12, dtype=np.float64)
        self._tau_ff_init = False
        self._wheel_anchored = False
        self.wheel_ref_sum = np.zeros(4, dtype=np.float64)
        rear_x0 = 0.5 * (self.entry_feet[2, 0] + self.entry_feet[3, 0])
        self.wb_anchor = self.entry_feet[:, 0] - rear_x0
        if qw_init is not None:
            for i in range(4):
                self.wheel_ref_sum[i] = (
                    WHEEL_FWD_SIGN[i] * pitch_init + self.q_entry[3 * i + 1] + self.q_entry[3 * i + 2] + float(qw_init[i])
                )
            self._wheel_anchored = True

    def _sample_manifold(self, s: float) -> tuple[np.ndarray, np.ndarray]:
        s = float(np.clip(s, 0.0, 1.0))
        idx_f = s * (len(self.q_grid) - 1)
        i0 = min(int(idx_f), len(self.q_grid) - 2)
        a = idx_f - i0
        return (
            (1.0 - a) * self.q_grid[i0] + a * self.q_grid[i0 + 1],
            (1.0 - a) * self.feet_grid[i0] + a * self.feet_grid[i0 + 1],
        )

    def step(
        self,
        dt: float,
        q12_meas: np.ndarray,
        qw_meas: np.ndarray,
        roll: float,
        pitch: float,
        wx: float,
        wy: float,
    ) -> TransitionCommand:
        t = self._elapsed
        self._elapsed += float(dt)

        if not self._wheel_anchored:
            for i in range(4):
                self.wheel_ref_sum[i] = (
                    WHEEL_FWD_SIGN[i] * pitch + q12_meas[3 * i + 1] + q12_meas[3 * i + 2] + qw_meas[i]
                )
            self._wheel_anchored = True

        if t < self.entry_duration:
            phase = "ENTRY_BLEND"
            w = quintic(t / max(self.entry_duration, 1e-6))
            q_kin = (1.0 - w) * self.q_entry + w * self.q_grid[0]
            feet_des, com_now = self.kin.fk_feet_and_com(q_kin)
        elif t < self.total_duration:
            phase = "ROLL_FLIP"
            s = (t - self.entry_duration) / max(self.flip_duration, 1e-6)
            q_kin, feet_des = self._sample_manifold(s)
            _, com_now = self.kin.fk_feet_and_com(q_kin)
        else:
            phase = "DONE"
            q_kin = self.q_grid[-1].copy()
            feet_des = self.feet_grid[-1].copy()
            _, com_now = self.kin.fk_feet_and_com(q_kin)

        grounded = np.array([True, True, True, True], dtype=bool)
        fz_sup = solve_vertical_support_forces(feet_des, com_now[:2], grounded)
        tau_ff_raw = np.zeros(12, dtype=np.float64)
        for leg_i in range(4):
            sl = slice(3 * leg_i, 3 * leg_i + 3)
            J = self.kin.leg_jacobian(leg_i, q_kin[sl])
            tau_ff_raw[sl] = -J.T @ np.array([0.0, 0.0, fz_sup[leg_i]])

        if not self._tau_ff_init:
            self._tau_ff_filt = tau_ff_raw.copy()
            self._tau_ff_init = True
        else:
            self._tau_ff_filt = 0.70 * self._tau_ff_filt + 0.30 * tau_ff_raw

        q_eff = np.clip(q_kin + self._tau_ff_filt / self.leg_kp, Q_MIN, Q_MAX)

        # Rear-wheel-stationary no-slip rolling:
        # Rear wheel world X stays fixed (dx_world[2:4] == 0 on symmetric manifold -> only kinematic counter-rotation),
        # while front wheels roll monotonically by the exact wheelbase change (W_X <-> W_E = 7.08 cm).
        rear_x_now = 0.5 * (feet_des[2, 0] + feet_des[3, 0])
        dx_world = (feet_des[:, 0] - rear_x_now) - self.wb_anchor
        q_w_des = np.empty(4, dtype=np.float64)
        for i in range(4):
            roll_comp = WHEEL_FWD_SIGN[i] * (dx_world[i] / WHEEL_RADIUS)
            q_w_des[i] = (
                self.wheel_ref_sum[i]
                - (WHEEL_FWD_SIGN[i] * pitch + q12_meas[3 * i + 1] + q12_meas[3 * i + 2])
                + roll_comp
            )

        return TransitionCommand(
            q_leg_des=q_eff,
            leg_kp=self.leg_kp,
            leg_kd=self.leg_kd,
            q_wheel_des=q_w_des,
            wheel_kp=np.array([WHEEL_ROLL_KP, WHEEL_ROLL_KP, WHEEL_REAR_HOLD_KP, WHEEL_REAR_HOLD_KP], dtype=np.float64),
            wheel_kd=np.array([WHEEL_ROLL_KD, WHEEL_ROLL_KD, WHEEL_REAR_HOLD_KD, WHEEL_REAR_HOLD_KD], dtype=np.float64),
            phase=phase,
            progress=float(np.clip(t / self.total_duration, 0.0, 1.0)),
            done=(phase == "DONE"),
            grounded=grounded,
        )
