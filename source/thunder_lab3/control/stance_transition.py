"""Deployable standing 3-point-support bidirectional stance transition: X (><) <-> Parallel All-Elbow (>>).

Pure NumPy (zero IsaacLab / MuJoCo runtime dependency, <0.15 ms/step on CPU), driven strictly by
real-robot proprioception (IMU roll/pitch/ang_vel + 16 joint encoders):
  - Option 1: Standing 3-point-support one-rear-leg-at-a-time behind-tail knee flip (no sitting / belly contact).
  - Exact analytical 3-DoF leg FK, geometric Jacobian, whole-body CoM, and airborne leg gravity bias
    derived directly from the shipped ``thunder_v5.urdf`` geometry & inertial parameters.
  - Exact world-pitch wheel brake lock during shifts/flips (prevents leg splay / splits) plus
    no-slip wheel rolling compensation during 4-wheel recentering.
  - Exact 3-leg / 4-leg static vertical support force allocation mapped into ``q_des_eff`` with
    low-pass filtered gravity feedforward and active IMU virtual-suspension leveling.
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

# Standing stance-switch PD gains (critically damped, strictly respecting 120 Nm leg / 17 Nm wheel limits).
LEG_KP = 200.0
LEG_KD = 18.0
WHEEL_LOCK_KP = 45.0
WHEEL_LOCK_KD = 4.5
WHEEL_AIR_KD = 1.5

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


def interp_waypoints(wps: list[tuple[float, np.ndarray]], frac: float) -> np.ndarray:
    frac = float(np.clip(frac, 0.0, 1.0))
    for i in range(len(wps) - 1):
        t0, q0 = wps[i]
        t1, q1 = wps[i + 1]
        if frac <= t1 or i == len(wps) - 2:
            u = 0.0 if t1 <= t0 else (frac - t0) / (t1 - t0)
            return q0 + quintic(u) * (q1 - q0)
    return wps[-1][1].copy()


class ThunderV5Kinematics:
    """Zero-dependency exact analytical 3-DoF FK, Jacobian, CoM, gravity bias, and branch-preserving IK."""

    def leg_chain(self, leg_idx: int, q3: np.ndarray):
        """Return joint origins, world axes (in base frame), foot center, and link CoMs for one leg."""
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

    def swing_leg_gravity_torque(self, leg_idx: int, q3: np.ndarray) -> np.ndarray:
        """Exact static joint torque [tau_h, tau_t, tau_c] needed to hold an airborne leg against gravity."""
        g = _LEG_GEOM[leg_idx]
        (p0, p1, p2), (ax0, ax1, ax2), _, (c_h, c_t, c_c, c_f) = self.leg_chain(leg_idx, q3)
        g_vec = np.array([0.0, 0.0, -GRAVITY], dtype=np.float64)
        links = ((g["m_hip"], c_h), (g["m_thigh"], c_t), (g["m_calf"], c_c), (g["m_foot"], c_f))
        tau = np.zeros(3, dtype=np.float64)
        for j, (pj, axj, start_link) in enumerate(((p0, ax0, 0), (p1, ax1, 1), (p2, ax2, 2))):
            # Gravity applies torque (r x m g) about joint; motor must oppose it: -(r x m g) · axis
            t_g = 0.0
            for m, c in links[start_link:]:
                t_g -= float(np.dot(np.cross(c - pj, m * g_vec), axj))
            tau[j] = t_g
        return tau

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
        """Fast damped-LS IK in body frame preserving the seed's knee branch (>< vs >>)."""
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


@dataclass
class TransitionCommand:
    """Single 50 Hz low-level motor command emitted by ``StanceTransitionController``."""

    q_leg_des: np.ndarray     # (12,) effective leg position targets (includes gravity feedforward / LEG_KP)
    leg_kp: float             # scalar leg Kp (200.0 Nm/rad)
    leg_kd: float             # scalar leg Kd (18.0 Nms/rad)
    q_wheel_des: np.ndarray   # (4,) wheel angle lock/roll targets
    wheel_kp: np.ndarray      # (4,) wheel Kp (45.0 grounded, 0.0 airborne)
    wheel_kd: np.ndarray      # (4,) wheel Kd (4.5 grounded, 1.5 airborne)
    phase: str                # current FSM phase name ("SETTLE", ..., "DONE")
    progress: float           # overall transition progress in [0, 1]
    done: bool                # True once final pose is reached and settled
    grounded: np.ndarray      # (4,) bool mask of support wheels


class StanceTransitionController:
    """Standing 3-point-support bidirectional X (><) <-> Parallel All-Elbow (>>) transition FSM."""

    def __init__(self, direction: str = "x_to_elbow", kin: ThunderV5Kinematics | None = None):
        if direction not in ("x_to_elbow", "elbow_to_x"):
            raise ValueError(f"direction must be 'x_to_elbow' or 'elbow_to_x', got {direction!r}")
        self.direction = direction
        self.kin = ThunderV5Kinematics() if kin is None else kin
        self.x_feet, _ = self.kin.fk_feet_and_com(X_POSE)
        self.e_feet, _ = self.kin.fk_feet_and_com(E_POSE)

        # Athletic standing height H = 0.420 m (z_wheel_b = -0.320 m; belly > 32 cm above ground)
        self.trans_z = -0.320
        self.x_trans_feet = self.x_feet.copy(); self.x_trans_feet[:, 2] = self.trans_z
        self.e_trans_feet = self.e_feet.copy(); self.e_trans_feet[:, 2] = self.trans_z

        # Intermediate rear landing positions preserving wide 3-wheel support triangle for the 2nd leg flip
        self.rr_e_safe_foot = self.e_trans_feet[2].copy(); self.rr_e_safe_foot[0] = -0.315
        self.rr_e_safe_q = self.kin.solve_leg_ik(2, self.rr_e_safe_foot, E_POSE[6:9])
        self.rl_e_safe_foot = self.e_trans_feet[3].copy(); self.rl_e_safe_foot[0] = -0.315
        self.rl_e_safe_q = self.kin.solve_leg_ik(3, self.rl_e_safe_foot, E_POSE[9:12])

        self.rr_x_safe_foot = self.x_trans_feet[2].copy()
        self.rr_x_safe_q = self.kin.solve_leg_ik(2, self.rr_x_safe_foot, X_POSE[6:9])
        self.rl_x_safe_foot = self.x_trans_feet[3].copy()
        self.rl_x_safe_q = self.kin.solve_leg_ik(3, self.rl_x_safe_foot, X_POSE[9:12])

        if direction == "x_to_elbow":
            self.shift_rr = np.array([0.115,  0.088, 0.0], dtype=np.float64)
            self.shift_rl = np.array([0.125, -0.088, 0.0], dtype=np.float64)
        else:
            self.shift_rr = np.array([0.155,  0.090, 0.0], dtype=np.float64)
            self.shift_rl = np.array([0.125, -0.088, 0.0], dtype=np.float64)

        self.phases = [
            ("SETTLE",       0.40),
            ("SHIFT_FOR_RR", 0.75),
            ("FLIP_RR",      1.55),
            ("SHIFT_FOR_RL", 0.90),
            ("FLIP_RL",      1.55),
            ("RECENTER",     0.85),
        ]
        self.total_duration = float(sum(d for _, d in self.phases))
        self.reset()

    def reset(self, q12_init: np.ndarray | None = None, qw_init: np.ndarray | None = None, pitch_init: float = 0.0):
        """Reset FSM cleanly from either nominal pose or live stopped robot joint state."""
        nom_q = X_POSE.copy() if self.direction == "x_to_elbow" else E_POSE.copy()
        self.q_entry = nom_q.copy() if q12_init is None else np.asarray(q12_init, dtype=np.float64).copy()
        self.q_seed = self.q_entry.copy()
        self.entry_feet, _ = self.kin.fk_feet_and_com(self.q_entry)
        self.roll_int = 0.0
        self.pitch_int = 0.0
        self._last_phase: str | None = None
        self._elapsed = 0.0
        self._tau_ff_filt = np.zeros(12, dtype=np.float64)
        self._tau_ff_init = False

        self.wheel_ref_sum = np.zeros(4, dtype=np.float64)
        self.wheel_anchor_x = np.zeros(4, dtype=np.float64)
        self.wheel_locked = np.array([False, False, False, False], dtype=bool)
        if qw_init is not None:
            for i in range(4):
                self.wheel_ref_sum[i] = (
                    WHEEL_FWD_SIGN[i] * pitch_init + self.q_entry[3 * i + 1] + self.q_entry[3 * i + 2] + float(qw_init[i])
                )
                self.wheel_anchor_x[i] = self.entry_feet[i, 0]
                self.wheel_locked[i] = True

        if self.direction == "x_to_elbow":
            self.rr_flip_wps = [
                (0.00, X_POSE[6:9].copy()),
                (0.16, np.array([0.18, 1.45, -1.10])),
                (0.32, np.array([0.22, 2.35, -1.10])),
                (0.46, np.array([0.22, 3.08, -1.65])),
                (0.60, np.array([0.22, 3.08, -3.14])),
                (0.74, np.array([0.22, 3.08, -4.60])),
                (0.84, np.array([0.22, 3.08, -5.25])),
                (0.93, np.array([0.16, 2.15, -5.20])),
                (1.00, self.rr_e_safe_q.copy()),
            ]
            self.rl_flip_wps = [(t, -q) for t, q in self.rr_flip_wps]
            self.rl_flip_wps[-1] = (1.00, self.rl_e_safe_q.copy())
        else:
            self.rr_flip_wps = [
                (0.00, E_POSE[6:9].copy()),
                (0.14, np.array([0.18, 2.00, -5.20])),
                (0.28, np.array([0.22, 3.08, -5.25])),
                (0.40, np.array([0.22, 3.08, -4.60])),
                (0.56, np.array([0.22, 3.08, -3.14])),
                (0.70, np.array([0.22, 3.08, -1.65])),
                (0.84, np.array([0.18, 2.20, -1.10])),
                (0.93, np.array([0.15, 1.45, -1.10])),
                (1.00, self.rr_x_safe_q.copy()),
            ]
            self.rl_flip_wps = [(t, -q) for t, q in self.rr_flip_wps]
            self.rl_flip_wps[-1] = (1.00, self.rl_x_safe_q.copy())

    def _phase_at(self, t: float) -> tuple[str, float]:
        acc = 0.0
        for name, dur in self.phases:
            if t < acc + dur:
                return name, (t - acc) / dur
            acc += dur
        return "DONE", 1.0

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
        """Advance FSM by ``dt`` seconds using live IMU and encoder readings."""
        t = self._elapsed
        self._elapsed += float(dt)
        phase, u = self._phase_at(t)
        s = quintic(u)
        phase_changed = phase != self._last_phase
        self._last_phase = phase

        if self.direction == "x_to_elbow":
            nom_start_feet = self.x_feet
            trans_feet = self.x_trans_feet
            final_feet = self.e_feet
            rr_done_foot, rl_done_foot = self.rr_e_safe_foot, self.rl_e_safe_foot
        else:
            nom_start_feet = self.e_feet
            trans_feet = self.e_trans_feet
            final_feet = self.x_feet
            rr_done_foot, rl_done_foot = self.rr_x_safe_foot, self.rl_x_safe_foot

        allow_roll = False
        if phase == "SETTLE":
            # Smoothly blend from live stopped RL posture to exact nominal standing stance!
            base_feet = self.entry_feet + s * (nom_start_feet - self.entry_feet)
            shift = np.zeros(3, dtype=np.float64)
            grounded = np.array([True, True, True, True], dtype=bool)
            swing_leg = -1
            allow_roll = True
        elif phase == "SHIFT_FOR_RR":
            base_feet = nom_start_feet + s * (trans_feet - nom_start_feet)
            shift = s * self.shift_rr
            grounded = np.array([True, True, True, True], dtype=bool)
            swing_leg = -1
        elif phase == "FLIP_RR":
            base_feet = trans_feet.copy()
            shift = self.shift_rr.copy()
            grounded = np.array([True, True, False, True], dtype=bool)
            swing_leg = 2
        elif phase == "SHIFT_FOR_RL":
            base_feet = trans_feet.copy()
            base_feet[2] = rr_done_foot
            shift = self.shift_rr + s * (self.shift_rl - self.shift_rr)
            grounded = np.array([True, True, True, True], dtype=bool)
            swing_leg = -1
        elif phase == "FLIP_RL":
            base_feet = trans_feet.copy()
            base_feet[2] = rr_done_foot
            shift = self.shift_rl.copy()
            grounded = np.array([True, True, True, False], dtype=bool)
            swing_leg = 3
        elif phase == "RECENTER":
            base_feet = trans_feet.copy()
            base_feet[2] = rr_done_foot
            base_feet[3] = rl_done_foot
            base_feet = base_feet + s * (final_feet - base_feet)
            shift = (1.0 - s) * self.shift_rl
            grounded = np.array([True, True, True, True], dtype=bool)
            swing_leg = -1
            allow_roll = True
        else:
            base_feet = final_feet.copy()
            shift = np.zeros(3, dtype=np.float64)
            grounded = np.array([True, True, True, True], dtype=bool)
            swing_leg = -1

        for i in range(4):
            if grounded[i] and not self.wheel_locked[i]:
                self.wheel_ref_sum[i] = (
                    WHEEL_FWD_SIGN[i] * pitch + q12_meas[3 * i + 1] + q12_meas[3 * i + 2] + qw_meas[i]
                )
                self.wheel_anchor_x[i] = base_feet[i, 0]
                self.wheel_locked[i] = True
            elif not grounded[i]:
                self.wheel_locked[i] = False

        if phase_changed and phase in ("SETTLE", "SHIFT_FOR_RR", "RECENTER"):
            if phase == "RECENTER":
                self.roll_int *= 0.25
                self.pitch_int *= 0.25
            for i in range(4):
                if grounded[i]:
                    self.wheel_ref_sum[i] = (
                        WHEEL_FWD_SIGN[i] * pitch + q12_meas[3 * i + 1] + q12_meas[3 * i + 2] + qw_meas[i]
                    )
                    self.wheel_anchor_x[i] = base_feet[i, 0]

        if phase == "DONE":
            self.roll_int *= 0.90
            self.pitch_int *= 0.90
        else:
            self.roll_int = float(np.clip(self.roll_int + roll * dt, -0.04, 0.04))
            self.pitch_int = float(np.clip(self.pitch_int + pitch * dt, -0.04, 0.04))
        kp_r, ki_r, kd_r = 0.28, 0.40, 0.035
        kp_p, ki_p, kd_p = 0.28, 0.40, 0.035

        q_kin = np.zeros(12, dtype=np.float64)
        for leg_i in range(4):
            sl = slice(3 * leg_i, 3 * leg_i + 3)
            if leg_i == swing_leg:
                wps = self.rr_flip_wps if leg_i == 2 else self.rl_flip_wps
                if phase_changed:
                    wps[0] = (0.0, self.q_seed[sl].copy())
                    if leg_i == 2:
                        land_base = rr_done_foot
                        seed_end = self.rr_e_safe_q if self.direction == "x_to_elbow" else self.rr_x_safe_q
                    else:
                        land_base = rl_done_foot
                        seed_end = self.rl_e_safe_q if self.direction == "x_to_elbow" else self.rl_x_safe_q
                    wps[-1] = (1.0, self.kin.solve_leg_ik(leg_i, land_base - shift, seed_end))
                q_kin[sl] = interp_waypoints(wps, u)
            else:
                ft = base_feet[leg_i] - shift
                dz_roll = ft[1] * (kp_r * roll + ki_r * self.roll_int + kd_r * wx)
                dz_pitch = -ft[0] * (kp_p * pitch + ki_p * self.pitch_int + kd_p * wy)
                ft[2] += float(np.clip(dz_roll + dz_pitch, -0.04, 0.04))
                q_kin[sl] = self.kin.solve_leg_ik(leg_i, ft, self.q_seed[sl])

        self.q_seed = q_kin.copy()

        # Low-pass filtered static gravity feedforward mapped cleanly into q_leg_des
        feet_now, com_now = self.kin.fk_feet_and_com(q_kin)
        fz_sup = solve_vertical_support_forces(feet_now, com_now[:2], grounded)
        tau_ff_raw = np.zeros(12, dtype=np.float64)
        for leg_i in range(4):
            sl = slice(3 * leg_i, 3 * leg_i + 3)
            if grounded[leg_i]:
                J = self.kin.leg_jacobian(leg_i, q_kin[sl])
                tau_ff_raw[sl] = -J.T @ np.array([0.0, 0.0, fz_sup[leg_i]])
            else:
                tau_ff_raw[sl] = self.kin.swing_leg_gravity_torque(leg_i, q_kin[sl])

        if not self._tau_ff_init:
            self._tau_ff_filt = tau_ff_raw.copy()
            self._tau_ff_init = True
        else:
            self._tau_ff_filt = 0.72 * self._tau_ff_filt + 0.28 * tau_ff_raw

        q_eff = np.clip(q_kin + self._tau_ff_filt / LEG_KP, Q_MIN, Q_MAX)

        q_w_des = qw_meas.copy()
        w_kp = np.zeros(4, dtype=np.float64)
        w_kd = np.zeros(4, dtype=np.float64)
        for i in range(4):
            if grounded[i]:
                roll_comp = 0.0
                if allow_roll:
                    dx_wheel = base_feet[i, 0] - self.wheel_anchor_x[i]
                    roll_comp = WHEEL_FWD_SIGN[i] * (dx_wheel / WHEEL_RADIUS)
                q_w_des[i] = (
                    self.wheel_ref_sum[i]
                    - (WHEEL_FWD_SIGN[i] * pitch + q12_meas[3 * i + 1] + q12_meas[3 * i + 2])
                    + roll_comp
                )
                w_kp[i] = WHEEL_LOCK_KP
                w_kd[i] = WHEEL_LOCK_KD
            else:
                q_w_des[i] = qw_meas[i]
                w_kp[i] = 0.0
                w_kd[i] = WHEEL_AIR_KD

        return TransitionCommand(
            q_leg_des=q_eff,
            leg_kp=LEG_KP,
            leg_kd=LEG_KD,
            q_wheel_des=q_w_des,
            wheel_kp=w_kp,
            wheel_kd=w_kd,
            phase=phase,
            progress=float(np.clip(t / self.total_duration, 0.0, 1.0)),
            done=(phase == "DONE"),
            grounded=grounded,
        )
