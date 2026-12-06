import json
import os
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

TRAJ_DIR = Path(__file__).resolve().parent
SRC_NPZ = TRAJ_DIR / "thunder_v5_backflip_v4_base_50hz.npz"
SRC_AUDIT = TRAJ_DIR / "thunder_v5_backflip_v4_base_audit.json"
DST_NPZ = TRAJ_DIR / "thunder_v5_backflip_v4_50hz.npz"


def quintic(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def slow_scale_v4(
    tau: np.ndarray,
    *,
    crouch_t0: float,
    crouch_t1: float,
    crouch_t2: float,
    crouch_t3: float,
    crouch_scale: float,
    stand_t0: float,
    stand_t1: float,
    stand_t2: float,
    stand_t3: float,
    stand_scale: float,
) -> np.ndarray:
    tau = np.asarray(tau, dtype=np.float64)
    s = np.ones_like(tau)
    # Crouch slow-down window
    m1 = (tau > crouch_t0) & (tau < crouch_t1)
    s[m1] = 1.0 + (crouch_scale - 1.0) * quintic((tau[m1] - crouch_t0) / max(crouch_t1 - crouch_t0, 1e-6))
    m2 = (tau >= crouch_t1) & (tau <= crouch_t2)
    s[m2] = crouch_scale
    m3 = (tau > crouch_t2) & (tau < crouch_t3)
    s[m3] = crouch_scale - (crouch_scale - 1.0) * quintic((tau[m3] - crouch_t2) / max(crouch_t3 - crouch_t2, 1e-6))
    # Gentle stand-up slow-down window (only when stand_scale > 1.0 and window non-empty)
    if stand_scale > 1.0 + 1e-6 and stand_t3 > stand_t0 + 0.04:
        r1 = (tau > stand_t0) & (tau < stand_t1)
        s[r1] = 1.0 + (stand_scale - 1.0) * quintic((tau[r1] - stand_t0) / max(stand_t1 - stand_t0, 1e-6))
        r2 = (tau >= stand_t1) & (tau <= stand_t2)
        s[r2] = stand_scale
        r3 = (tau > stand_t2) & (tau < stand_t3)
        s[r3] = stand_scale - (stand_scale - 1.0) * quintic((tau[r3] - stand_t2) / max(stand_t3 - stand_t2, 1e-6))
    return s


def main() -> None:
    base = np.load(SRC_NPZ)
    audit = json.loads(SRC_AUDIT.read_text(encoding="utf-8"))
    dt = 0.02
    n_base = len(base["root_pos_w"])
    t_base = np.arange(n_base, dtype=np.float64) * dt
    tau_max = float(t_base[-1])

    t_lo = float(audit["t_liftoff_s"])
    t_td_4w = float(audit["t_touchdown_4w_s"])
    com_z = np.asarray(audit["series"]["com_z"], dtype=np.float64)

    # Detect crouch bottom before upward push-off
    search_end_k = max(12, int(round((t_lo - 0.24) / dt)))
    k_bot = int(np.argmin(com_z[: search_end_k + 1]))
    tau_bot = float(k_bot * dt)

    crouch_t0 = 0.20
    crouch_t1 = 0.26  # 0.06 s smooth ramp 1 -> 3 (matches v3)
    crouch_t3 = min(tau_bot + 0.04, t_lo - 0.34)
    crouch_t2 = max(crouch_t1 + 0.04, crouch_t3 - 0.08)  # 0.08 s smooth ramp 3 -> 1 across crouch bottom
    crouch_scale = 3.0

    # Gentle stand-up window: only after 4-wheel landing settle + 0.25 s
    stand_t0 = t_td_4w + 0.25
    stand_t1 = min(stand_t0 + 0.10, tau_max - 0.25)
    stand_t3 = max(stand_t1 + 0.02, tau_max - 0.12)
    stand_t2 = max(stand_t1, stand_t3 - 0.12)

    dtau = 1e-4
    tau_grid = np.linspace(0.0, tau_max, int(round(tau_max / dtau)) + 1)

    # Pick largest stand_scale <= 1.40 that keeps total frames <= 206 (duration <= 4.10 s)
    chosen_stand = 1.0
    t_grid = None
    s_grid = None
    for cand_s in np.linspace(1.40, 1.00, 41):
        sg = slow_scale_v4(
            tau_grid,
            crouch_t0=crouch_t0, crouch_t1=crouch_t1, crouch_t2=crouch_t2, crouch_t3=crouch_t3, crouch_scale=crouch_scale,
            stand_t0=stand_t0, stand_t1=stand_t1, stand_t2=stand_t2, stand_t3=stand_t3, stand_scale=float(cand_s),
        )
        tg = np.zeros_like(tau_grid)
        tg[1:] = np.cumsum(0.5 * (sg[:-1] + sg[1:]) * dtau)
        n_cand = int(round(round(float(tg[-1]) / dt) * dt / dt)) + 1
        if n_cand <= 206:
            chosen_stand = float(cand_s)
            t_grid = tg
            s_grid = sg
            break
    if t_grid is None:
        raise RuntimeError("Even stand_scale=1.0 exceeds 206 frames; reduce crouch stretch.")

    t_end = round(float(t_grid[-1]) / dt) * dt
    n_frames = int(round(t_end / dt)) + 1
    assert n_frames <= 206, f"n_frames={n_frames} > 206"
    t_v4 = np.arange(n_frames, dtype=np.float64) * dt
    tau_k = np.interp(t_v4, t_grid, tau_grid)
    tau_k = np.clip(tau_k, 0.0, tau_max)
    tau_k[-1] = min(tau_k[-1], tau_max)
    s_k = slow_scale_v4(
        tau_k,
        crouch_t0=crouch_t0, crouch_t1=crouch_t1, crouch_t2=crouch_t2, crouch_t3=crouch_t3, crouch_scale=crouch_scale,
        stand_t0=stand_t0, stand_t1=stand_t1, stand_t2=stand_t2, stand_t3=stand_t3, stand_scale=chosen_stand,
    )
    rate_k = 1.0 / s_k

    # Verify exact time shift during untouched launch..initial-landing window [crouch_t3 .. stand_t0]
    crouch_shift = float(t_grid[int(round(crouch_t3 / dtau))] - crouch_t3)

    root_pos_w = CubicSpline(t_base, np.asarray(base["root_pos_w"], dtype=np.float64), axis=0)(tau_k).astype(np.float32)

    q_raw = np.asarray(base["root_quat_w"], dtype=np.float64).copy()
    for i in range(1, len(q_raw)):
        if float(np.dot(q_raw[i], q_raw[i - 1])) < 0.0:
            q_raw[i] = -q_raw[i]
    q_interp = CubicSpline(t_base, q_raw, axis=0)(tau_k)
    q_norm = np.linalg.norm(q_interp, axis=-1, keepdims=True)
    root_quat_w = (q_interp / np.maximum(q_norm, 1e-12)).astype(np.float32)

    joint_pos = CubicSpline(t_base, np.asarray(base["joint_pos"], dtype=np.float64), axis=0)(tau_k).astype(np.float32)
    root_lin_vel_w = (CubicSpline(t_base, np.asarray(base["root_lin_vel_w"], dtype=np.float64), axis=0)(tau_k) * rate_k[:, None]).astype(np.float32)
    root_ang_vel_w = (CubicSpline(t_base, np.asarray(base["root_ang_vel_w"], dtype=np.float64), axis=0)(tau_k) * rate_k[:, None]).astype(np.float32)
    joint_vel = (CubicSpline(t_base, np.asarray(base["joint_vel"], dtype=np.float64), axis=0)(tau_k) * rate_k[:, None]).astype(np.float32)

    np.savez(
        DST_NPZ,
        root_pos_w=root_pos_w,
        root_quat_w=root_quat_w,
        root_lin_vel_w=root_lin_vel_w,
        root_ang_vel_w=root_ang_vel_w,
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        joint_names=base["joint_names"],
        fps=base["fps"],
    )

    crouch_end_t = crouch_t3 + crouch_shift
    stand_start_t = stand_t0 + crouch_shift
    crouch_mask = tau_k <= tau_bot + 1e-6
    leg_idx = [i for i, jn in enumerate(base["joint_names"]) if not str(jn).endswith("_foot_joint")]
    wheel_idx = [i for i, jn in enumerate(base["joint_names"]) if str(jn).endswith("_foot_joint")]

    max_vz_crouch = float(np.max(np.abs(root_lin_vel_w[crouch_mask, 2])))
    max_dql_crouch = float(np.max(np.abs(joint_vel[crouch_mask][:, leg_idx])))
    max_dqw_crouch = float(np.max(np.abs(joint_vel[crouch_mask][:, wheel_idx])))
    max_leg_q = float(np.max(np.abs(joint_pos[:, leg_idx])))
    max_leg_dq = float(np.max(np.abs(joint_vel[:, leg_idx])))

    # Check untouched dynamic core [crouch_t3+0.02 .. stand_t0-0.02] against base frames
    # Interpolate base at exact tau_k in untouched window (s_k == 1.0)
    core_mask = (tau_k >= crouch_t3 + 1e-6) & (tau_k <= stand_t0 - 1e-6)
    assert np.allclose(s_k[core_mask], 1.0, atol=1e-9), "Untouched core was warped!"
    k_nearest = np.rint(tau_k[core_mask] / dt).astype(int)
    max_tau_grid_err = float(np.max(np.abs(tau_k[core_mask] - k_nearest * dt)))
    pos_diff = float(np.max(np.abs(root_pos_w[core_mask] - CubicSpline(t_base, np.asarray(base["root_pos_w"], dtype=np.float64), axis=0)(tau_k[core_mask]))))
    jpos_diff = float(np.max(np.abs(joint_pos[core_mask] - CubicSpline(t_base, np.asarray(base["joint_pos"], dtype=np.float64), axis=0)(tau_k[core_mask]))))

    print(
        f"BUILT v4 motion: base_frames={n_base} -> v4_frames={n_frames} (dur={t_end:.2f}s, bytes={os.path.getsize(DST_NPZ)})\n"
        f"  crouch window tau=[{crouch_t0:.2f}, {crouch_t1:.2f}, {crouch_t2:.2f}, {crouch_t3:.2f}] scale={crouch_scale:.2f} (shift=+{crouch_shift:.3f}s, tau_bot={tau_bot:.2f}s)\n"
        f"  stand window  tau=[{stand_t0:.2f}, {stand_t1:.2f}, {stand_t2:.2f}, {stand_t3:.2f}] scale={chosen_stand:.2f}\n"
        f"  crouch_descent(t<={crouch_end_t:.2f}s): max|vz|={max_vz_crouch:.4f} m/s, max|dq_leg|={max_dql_crouch:.4f} rad/s, max|dq_wheel|={max_dqw_crouch:.4f} rad/s\n"
        f"  all-time: max|leg_q|={max_leg_q:.4f} rad, max|dq_leg|={max_leg_dq:.4f} rad/s\n"
        f"  untouched core ({crouch_end_t:.2f}..{stand_start_t:.2f}s): grid_dt_err={max_tau_grid_err:.2e}, pos_diff={pos_diff:.2e}, jpos_diff={jpos_diff:.2e}"
    )

    for k, arr in (
        ("root_pos_w", root_pos_w),
        ("root_quat_w", root_quat_w),
        ("root_lin_vel_w", root_lin_vel_w),
        ("root_ang_vel_w", root_ang_vel_w),
        ("joint_pos", joint_pos),
        ("joint_vel", joint_vel),
    ):
        assert np.all(np.isfinite(arr)), f"Non-finite in {k}"
    assert n_frames <= 206, f"Expected <=206 frames, got {n_frames}"
    assert max_vz_crouch <= 0.42, f"max_vz_crouch={max_vz_crouch}"
    assert max_dql_crouch <= 2.50, f"max_dql_crouch={max_dql_crouch}"
    assert max_leg_q <= 2.65, f"max_leg_q={max_leg_q}"
    assert float(np.max(np.abs(joint_pos[0] - base["joint_pos"][0]))) < 1e-4
    assert pos_diff < 1e-5 and jpos_diff < 1e-5
    print("V4_MOTION_AUDIT_OK")


if __name__ == "__main__":
    main()
