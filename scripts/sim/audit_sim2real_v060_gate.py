"""Thunder V5 All-Elbow (>>) v0.6.0 Sim2Real, Torque, Thermal & Agility Regression Gate.

Runs 18 high-value CPU MuJoCo checks on one or more exported ONNX policies:
  - Thermal & internal-fight: standing hip/wheel torques (T1) & flat cruise wheel fight (T2)
  - Hill-hold creep: mid-stair (H1) & 28-deg ramp (H2) zero-cmd wheel lock
  - Reverse & wide stairs peak torque: 18/22 cm pure reverse downstairs (D1/D2),
    25x60 cm wide downstairs (D3), 25x85 cm plaza wide upstairs (D4)
  - Zero-pause high-speed agility: +2.0->-2.0 longitudinal reversal (R1), +2.5->0 E-stop (R2),
    +0.9->-0.9 lateral whip (R3), (1.5,0,+1.5)->(1.5,0,-1.5) S-turn yaw-whip (R4)
  - Enriched v0.6.0 terrains: garage V-crest+valley (G1), washboard ripples (G2),
    tilted faceted rock garden (G3), 22 cm deep trench (G4)
  - Full Sim2Real perturbation stack (40 ms CAN lag + 2 deg IMU bias + sensor noise +
    RS02 back-EMF + 1.0/0.2 Nm dry joint friction + +-8% Kp/Kd + +-15% wheel friction jitter +
    +10 kg heavy payload + 4 cm lateral CoM): 22 cm upstairs (S1), 22 cm fwd downstairs (S2),
    22 cm rev downstairs (S3), wet-tile +1.8->-1.5 reversal (S4)

Usage:
    python scripts/sim/audit_sim2real_v060_gate.py <policy.onnx> [--label v0.6.0] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

_SIM_DIR = Path(__file__).resolve().parent
if str(_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM_DIR))
import render_realistic_9terrain_elbow as R  # noqa: E402

WHEEL_NO_LOAD_RAD_S = 42.0
WHEEL_STALL_NM = 24.0
WHEEL_PEAK_NM = 17.0


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ], dtype=np.float64)


def _euler_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float64)


def _make_base_root(
    payload_kg: float = 0.0,
    com_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[ET.Element, ET.Element]:
    tree = ET.parse(R.XML_SRC)
    root = tree.getroot()
    root.find("compiler").set("meshdir", str((R.XML_SRC.parent / "meshes").resolve()))
    for j in root.iter("joint"):
        if j.get("name", "").endswith("_foot_joint"):
            j.set("limited", "false")
            j.attrib.pop("range", None)
    sens = root.find("sensor")
    if sens is not None:
        root.remove(sens)
    opt = root.find("option")
    if opt is None:
        opt = ET.Element("option")
        root.insert(0, opt)
    opt.set("timestep", "0.005")
    opt.set("integrator", "implicitfast")

    wb = root.find("worldbody")
    orig_base = wb.find("body")
    wb.remove(orig_base)
    clone = R._clone_robot_body(orig_base, "r1_", "body_silver", "hip_blue", "1")
    if payload_kg != 0.0 or any(abs(v) > 1e-9 for v in com_offset):
        inertial = clone.find("inertial")
        if inertial is not None:
            m0 = float(inertial.get("mass", "18.7"))
            p0 = [float(v) for v in inertial.get("pos", "0 0 0").split()]
            inertial.set("mass", f"{m0 + payload_kg:.4f}")
            inertial.set(
                "pos",
                f"{p0[0] + com_offset[0]:.4f} {p0[1] + com_offset[1]:.4f} {p0[2] + com_offset[2]:.4f}",
            )
    wb.append(clone)

    act = ET.SubElement(root, "actuator")
    for jname in R.POLICY_JOINTS:
        lim = "17" if jname.endswith("_foot_joint") else "120"
        ET.SubElement(
            act, "motor", name=f"r1_m_{jname}", joint=f"r1_{jname}",
            ctrllimited="true", ctrlrange=f"-{lim} {lim}",
        )
    return root, wb


def _add_plane(wb: ET.Element, z: float = 0.0, name: str = "ground_plane"):
    ET.SubElement(
        wb, "geom", name=name, type="plane", size="45 45 0.1",
        pos=f"0 0 {z:.4f}", contype="3", conaffinity="3", condim="4", friction="0.01 0.005 0.0001",
    )


def _add_box(wb: ET.Element, name: str, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, quat: np.ndarray | None = None):
    attrs = dict(
        name=name,
        type="box",
        size=f"{0.5 * (x1 - x0):.4f} {0.5 * (y1 - y0):.4f} {0.5 * (z1 - z0):.4f}",
        pos=f"{0.5 * (x0 + x1):.4f} {0.5 * (y0 + y1):.4f} {0.5 * (z0 + z1):.4f}",
        contype="3",
        conaffinity="3",
        condim="4",
        friction="0.01 0.005 0.0001",
    )
    if quat is not None:
        attrs["quat"] = f"{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}"
    ET.SubElement(wb, "geom", **attrs)


def _add_ramp(wb: ET.Element, name: str, x0: float, z0: float, x1: float, z1: float, y_c: float, hy: float, thick: float = 0.14):
    dx, dz = x1 - x0, z1 - z0
    length = math.hypot(dx, dz)
    alpha = math.atan2(dz, dx)
    theta = -alpha
    hh = 0.5 * thick
    xm, zm = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
    cx = xm + hh * math.sin(alpha)
    cz = zm - hh * math.cos(alpha)
    qw, qy = math.cos(0.5 * theta), math.sin(0.5 * theta)
    ET.SubElement(
        wb, "geom", name=name, type="box",
        size=f"{0.5 * length:.4f} {hy:.4f} {hh:.4f}",
        pos=f"{cx:.4f} {y_c:.4f} {cz:.4f}",
        quat=f"{qw:.6f} 0 {qy:.6f} 0",
        contype="3", conaffinity="3", condim="4", friction="0.01 0.005 0.0001",
    )


def build_scene(kind: str, **kw) -> tuple[str, float]:
    root, wb = _make_base_root(
        payload_kg=kw.get("payload_kg", 0.0),
        com_offset=kw.get("com_offset", (0.0, 0.0, 0.0)),
    )
    if kind == "flat":
        _add_plane(wb)
        return ET.tostring(root, encoding="unicode"), 0.0

    if kind == "stairs_up":
        _add_plane(wb)
        sh = kw.get("step_h", 0.18)
        sw = kw.get("step_w", 0.28)
        n = kw.get("n_steps", 8)
        x0 = 1.15
        for i in range(n):
            _add_box(wb, f"step_{i}", x0 + i * sw, x0 + (i + 1) * sw, -2.5, 2.5, 0.0, (i + 1) * sh)
        _add_box(wb, "top_landing", x0 + n * sw, x0 + n * sw + 4.0, -2.5, 2.5, 0.0, n * sh)
        return ET.tostring(root, encoding="unicode"), 0.0

    if kind == "stairs_down":
        _add_plane(wb)
        sh = kw.get("step_h", 0.22)
        sw = kw.get("step_w", 0.28)
        n = kw.get("n_steps", 8)
        h_max = n * sh
        x0 = 1.15
        _add_box(wb, "top_landing", -3.0, x0, -2.5, 2.5, 0.0, h_max)
        for i in range(n - 1):
            _add_box(wb, f"step_{i}", x0 + i * sw, x0 + (i + 1) * sw, -2.5, 2.5, 0.0, (n - 1 - i) * sh)
        return ET.tostring(root, encoding="unicode"), h_max

    if kind == "stairs_down_rev":
        # Robot starts at x=0 facing +X; steps descend in -X so vx < 0 descends purely in reverse.
        _add_plane(wb)
        sh = kw.get("step_h", 0.22)
        sw = kw.get("step_w", 0.28)
        n = kw.get("n_steps", 8)
        h_max = n * sh
        x0 = -1.15
        _add_box(wb, "top_landing", x0, 3.0, -2.5, 2.5, 0.0, h_max)
        for i in range(n - 1):
            _add_box(wb, f"step_{i}", x0 - (i + 1) * sw, x0 - i * sw, -2.5, 2.5, 0.0, (n - 1 - i) * sh)
        return ET.tostring(root, encoding="unicode"), h_max

    if kind == "steep_ramp":
        _add_plane(wb)
        deg = kw.get("deg", 28.0)
        x0, dx = 1.0, 2.8
        z_top = dx * math.tan(math.radians(deg))
        _add_ramp(wb, "step_ramp_up", x0, 0.0, x0 + dx, z_top, 0.0, 2.2)
        _add_box(wb, "top_landing", x0 + dx, x0 + dx + 3.5, -2.2, 2.2, 0.0, z_top)
        return ET.tostring(root, encoding="unicode"), 0.0

    if kind == "garage_vcrest":
        _add_plane(wb, z=-0.35, name="ground_sub")
        deg = kw.get("deg", 24.0)
        dz = 1.25 * math.tan(math.radians(deg))
        dz_v = 0.22
        _add_box(wb, "ground_start", -3.0, 1.0, -2.5, 2.5, -0.35, 0.0)
        _add_ramp(wb, "step_v_up", 1.0, 0.0, 2.25, dz, 0.0, 2.5)
        _add_ramp(wb, "step_v_dn", 2.25, dz, 3.50, 0.0, 0.0, 2.5)
        _add_ramp(wb, "step_t_dn", 3.50, 0.0, 4.35, -dz_v, 0.0, 2.5)
        _add_ramp(wb, "step_t_up", 4.35, -dz_v, 5.20, 0.0, 0.0, 2.5)
        _add_box(wb, "ground_end", 5.20, 9.5, -2.5, 2.5, -0.35, 0.0)
        return ET.tostring(root, encoding="unicode"), 0.0

    if kind == "washboard":
        _add_plane(wb)
        pitch_m = kw.get("pitch_m", 0.44)
        h = kw.get("ridge_h", 0.065)
        for i in range(6):
            xc = 1.25 + i * pitch_m
            _add_box(wb, f"step_wb_{i}", xc - 0.075, xc + 0.075, -2.5, 2.5, 0.0, h)
        return ET.tostring(root, encoding="unicode"), 0.0

    if kind == "tilted_rocks":
        _add_plane(wb)
        rng = np.random.default_rng(42)
        for ix in range(7):
            for iy in range(4):
                x0 = 1.15 + ix * 0.52
                y0 = -1.20 + iy * 0.62
                h = float(rng.uniform(0.05, 0.14))
                roll = math.radians(float(rng.uniform(-14.0, 14.0)))
                pitch = math.radians(float(rng.uniform(-14.0, 14.0)))
                q = _euler_quat(roll, pitch, 0.0)
                _add_box(wb, f"step_rock_{ix}_{iy}", x0, x0 + 0.46, y0, y0 + 0.56, -0.05, h, quat=q)
        return ET.tostring(root, encoding="unicode"), 0.0

    if kind == "deep_trench":
        gap_w = kw.get("gap_w", 0.22)
        _add_plane(wb, z=-0.16, name="ground_sub")
        for i, (a, b) in enumerate(((-3.0, 1.35), (1.35 + gap_w, 3.15), (3.15 + gap_w, 9.0))):
            _add_box(wb, f"ground_deck_{i}", a, b, -3.0, 3.0, -0.16, 0.0)
        return ET.tostring(root, encoding="unicode"), 0.0

    raise ValueError(f"Unknown scene kind: {kind}")


def run_case(
    sess: ort.InferenceSession,
    name: str,
    scene_kind: str,
    cmd_fn,
    dur: float,
    *,
    mu: float = 0.85,
    wheel_mu_jitter: tuple[float, float, float, float] | None = None,
    action_delay_steps: int = 0,
    imu_bias_deg: tuple[float, float] = (0.0, 0.0),
    sensor_noise: bool = False,
    back_emf: bool = False,
    dry_friction: tuple[float, float] = (0.0, 0.0),  # (leg_nm, wheel_nm)
    kp_kd_scale: tuple[float, float] = (1.0, 1.0),
    mode: str = "generic",
    **scene_kw,
) -> dict:
    xml, start_z = build_scene(scene_kind, **scene_kw)
    model = mujoco.MjModel.from_xml_string(xml)
    wheel_bodies = set()
    base_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r1_base_link")
    wheel_names = ("r1_fr_foot_Link", "r1_fl_foot_Link", "r1_rr_foot_Link", "r1_rl_foot_Link")
    for gid in range(model.ngeom):
        gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[gid]) or ""
        if bn.endswith("_foot_Link"):
            wheel_bodies.add(model.geom_bodyid[gid])
        if gn.startswith(("ground_", "step_", "top_")):
            model.geom_friction[gid, 0] = 0.01
        else:
            w_mult = 1.0
            if wheel_mu_jitter is not None and bn in wheel_names:
                w_mult = wheel_mu_jitter[wheel_names.index(bn)]
            model.geom_friction[gid, 0] = mu * w_mult

    # Optional gearbox Coulomb dry friction (dof_frictionloss)
    leg_fric, wheel_fric = dry_friction
    if leg_fric > 0.0 or wheel_fric > 0.0:
        for idx, jname in enumerate(R.POLICY_JOINTS):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"r1_{jname}")
            if jid >= 0:
                dof = model.jnt_dofadr[jid]
                model.dof_frictionloss[dof] = wheel_fric if idx >= 12 else leg_fric

    data = mujoco.MjData(model)
    r1 = R.RobotHandle(model, "r1_", sess, 0.0, 0)
    r1.reset(model, data, start_z)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    kp_eff = R.KP.copy()
    kd_eff = R.KD.copy()
    kp_eff[:12] *= kp_kd_scale[0]
    kd_eff[:12] *= kp_kd_scale[1]
    kd_eff[12:] *= kp_kd_scale[1]

    q_bias = _euler_quat(math.radians(imu_bias_deg[0]), math.radians(imu_bias_deg[1]), 0.0)
    rng = np.random.default_rng(7)
    tgt_queue: list[np.ndarray] = []
    n_ctrl = int(round(dur / 0.02))

    fell = False
    nw_hits = 0
    belly_hits = 0
    max_roll = 0.0
    max_pitch = 0.0
    max_leg_tau = 0.0
    tau_110_frames = 0
    end_x = 0.0
    max_x = 0.0
    min_x = 0.0

    # Specialized telemetry
    front_hip_taus: list[float] = []
    rear_hip_taus: list[float] = []
    wheel_taus: list[float] = []
    fight_ws: list[float] = []
    hold_x0 = None
    hold_drift = 0.0
    t_cross_zero = None
    v_min = 99.0
    vy_min = 99.0
    wz_min = 99.0
    estop_x0 = None
    estop_dist = 0.0
    estop_pitch = 0.0

    for k in range(n_ctrl):
        t = k * 0.02
        cmd = np.array(cmd_fn(t), dtype=np.float64)

        quat = data.qpos[r1.base_qp + 3 : r1.base_qp + 7].copy()
        obs_quat = _quat_mul(quat, q_bias) if imu_bias_deg != (0.0, 0.0) else quat
        angvel = data.qvel[r1.base_qv + 3 : r1.base_qv + 6].copy()
        grav_b = R.quat_rotate_inv(obs_quat, np.array([0.0, 0.0, -1.0]))
        q_rel = data.qpos[r1.qp[:12]] - R.STANDING_POSE[:12]
        qd = data.qvel[r1.qv].copy()
        if sensor_noise:
            angvel = angvel + rng.uniform(-0.15, 0.15, size=3)
            grav_b = grav_b + rng.uniform(-0.03, 0.03, size=3)
            q_rel = q_rel + rng.uniform(-0.01, 0.01, size=12)
            qd = qd + rng.uniform(-0.5, 0.5, size=16)

        f = np.concatenate([
            np.clip(angvel, -100, 100) * 0.25,
            np.clip(grav_b, -100, 100),
            np.clip(cmd, -100, 100),
            np.clip(q_rel, -100, 100),
            np.clip(qd, -100, 100) * 0.05,
            np.clip(r1.la, -100, 100),
        ]).astype(np.float32)
        r1.hist = np.tile(f, (10, 1)) if r1.hist is None else np.vstack([r1.hist[1:], f])
        ra = np.clip(r1.sess.run(None, {r1.inp: r1.hist.reshape(1, 530)})[0][0], -100.0, 100.0)
        r1.la = ra.astype(np.float32)
        tgt_now = np.clip(R.STANDING_POSE + R.ACTION_SCALES * ra, R.LOWER_LIM, R.UPPER_LIM)

        tgt_queue.append(tgt_now)
        tgt = tgt_queue[0] if len(tgt_queue) > action_delay_steps else tgt_now
        if len(tgt_queue) > action_delay_steps + 1:
            tgt_queue.pop(0)

        step_peak_leg_tau = 0.0
        for _ in range(4):
            q_cur = data.qpos[r1.qp]
            v_cur = data.qvel[r1.qv]
            tau_leg = np.clip(kp_eff[:12] * (tgt[:12] - q_cur[:12]) - kd_eff[:12] * v_cur[:12], -120.0, 120.0)
            tau_whl = np.clip(kd_eff[12:] * (tgt[12:] - v_cur[12:]), -WHEEL_PEAK_NM, WHEEL_PEAK_NM)
            if back_emf:
                vn = v_cur[12:] / WHEEL_NO_LOAD_RAD_S
                t_hi = np.clip(WHEEL_STALL_NM * (1.0 - vn), -WHEEL_PEAK_NM, WHEEL_PEAK_NM)
                t_lo = np.clip(WHEEL_STALL_NM * (-1.0 - vn), -WHEEL_PEAK_NM, WHEEL_PEAK_NM)
                tau_whl = np.clip(tau_whl, t_lo, t_hi)
            data.ctrl[r1.ctrl_offset : r1.ctrl_offset + 12] = tau_leg
            data.ctrl[r1.ctrl_offset + 12 : r1.ctrl_offset + 16] = tau_whl
            step_peak_leg_tau = max(step_peak_leg_tau, float(np.max(np.abs(tau_leg))))
            mujoco.mj_step(model, data)

        max_leg_tau = max(max_leg_tau, step_peak_leg_tau)
        if step_peak_leg_tau >= 110.0:
            tau_110_frames += 1

        pos = data.qpos[r1.base_qp : r1.base_qp + 3]
        quat = data.qpos[r1.base_qp + 3 : r1.base_qp + 7]
        grav_true = R.quat_rotate_inv(quat, np.array([0.0, 0.0, -1.0]))
        lin_b = R.quat_rotate_inv(quat, data.qvel[r1.base_qv : r1.base_qv + 3])
        ang_b = data.qvel[r1.base_qv + 3 : r1.base_qv + 6]
        roll, pitch, _ = R.quat_to_rpy_deg(quat)

        end_x = float(pos[0])
        max_x = max(max_x, end_x)
        min_x = min(min_x, end_x)
        max_roll = max(max_roll, abs(roll))
        max_pitch = max(max_pitch, abs(pitch))

        step_nw, step_belly = False, False
        for ci in range(data.ncon):
            con = data.contact[ci]
            b1, b2 = model.geom_bodyid[con.geom1], model.geom_bodyid[con.geom2]
            cf = np.zeros(6)
            mujoco.mj_contactForce(model, data, ci, cf)
            fn = abs(cf[0])
            if ((b1 == 0 and b2 not in wheel_bodies) or (b2 == 0 and b1 not in wheel_bodies)) and fn > 35.0:
                step_nw = True
                if (b2 if b1 == 0 else b1) == base_body:
                    step_belly = True
        if step_nw:
            nw_hits += 1
        if step_belly:
            belly_hits += 1

        if mode == "stand_thermal" and t >= 1.5:
            t_all = np.abs(data.ctrl[r1.ctrl_offset : r1.ctrl_offset + 16])
            front_hip_taus.append(0.5 * (float(t_all[0]) + float(t_all[3])))
            rear_hip_taus.append(0.5 * (float(t_all[6]) + float(t_all[9])))
            wheel_taus.append(float(np.mean(t_all[12:])))
        elif mode == "flat_fight" and t >= 1.5:
            tw = data.ctrl[r1.ctrl_offset + 12 : r1.ctrl_offset + 16]
            vw = data.qvel[r1.qv[12:]]
            neg_w = float(np.sum(np.maximum(-tw * vw, 0.0)))
            fight_ws.append(neg_w)
        elif mode == "hill_hold" and 2.8 <= t <= 4.6:
            if hold_x0 is None:
                hold_x0 = end_x
            hold_drift = max(hold_drift, abs(end_x - hold_x0))
        elif mode == "long_rev" and t >= 2.5:
            v_min = min(v_min, float(lin_b[0]))
            if t_cross_zero is None and lin_b[0] <= 0.0:
                t_cross_zero = t - 2.5
        elif mode == "estop" and t >= 2.5:
            if estop_x0 is None:
                estop_x0 = end_x
            estop_dist = max(estop_dist, end_x - estop_x0)
            estop_pitch = max(estop_pitch, abs(pitch))
        elif mode == "lat_rev" and t >= 2.5:
            vy_min = min(vy_min, float(lin_b[1]))
        elif mode == "yaw_whip" and t >= 2.5:
            wz_min = min(wz_min, float(ang_b[2]))

        if grav_true[2] > -0.35 or pos[2] < -0.5 or not np.all(np.isfinite(data.qpos)):
            fell = True
            break

    res = {
        "name": name,
        "fell": fell,
        "nw_hits": nw_hits,
        "belly_hits": belly_hits,
        "max_leg_tau_nm": round(max_leg_tau, 1),
        "tau_110_frames": tau_110_frames,
        "max_roll_deg": round(max_roll, 1),
        "max_pitch_deg": round(max_pitch, 1),
        "end_x": round(end_x, 2),
        "max_x": round(max_x, 2),
        "min_x": round(min_x, 2),
    }
    if mode == "stand_thermal":
        res["front_hip_nm"] = round(float(np.mean(front_hip_taus)) if front_hip_taus else 99.0, 2)
        res["rear_hip_nm"] = round(float(np.mean(rear_hip_taus)) if rear_hip_taus else 99.0, 2)
        res["wheel_stand_nm"] = round(float(np.mean(wheel_taus)) if wheel_taus else 99.0, 3)
    elif mode == "flat_fight":
        res["fight_w"] = round(float(np.mean(fight_ws)) if fight_ws else 99.0, 1)
    elif mode == "hill_hold":
        res["hold_drift_m"] = round(hold_drift, 3)
    elif mode == "long_rev":
        res["t_cross_zero_s"] = round(t_cross_zero, 2) if t_cross_zero is not None else -1.0
        res["v_min_mps"] = round(v_min, 2)
    elif mode == "estop":
        res["estop_dist_m"] = round(estop_dist, 2)
        res["estop_pitch_deg"] = round(estop_pitch, 1)
    elif mode == "lat_rev":
        res["vy_min_mps"] = round(vy_min, 2)
    elif mode == "yaw_whip":
        res["wz_min_rads"] = round(wz_min, 2)
    return res


def run_suite(onnx_path: str) -> list[dict]:
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    s2r_kw = dict(
        action_delay_steps=2,
        imu_bias_deg=(1.8, -1.8),
        sensor_noise=True,
        back_emf=True,
        dry_friction=(1.0, 0.2),
        kp_kd_scale=(0.92, 1.08),
        wheel_mu_jitter=(0.88, 1.12, 1.10, 0.90),
        payload_kg=10.0,
        com_offset=(0.03, 0.04, 0.0),
    )

    cases = [
        # Thermal & Wheel Fight
        ("T1_stand_thermal", "flat", lambda t: [0.0, 0.0, 0.0], 5.0, dict(mode="stand_thermal")),
        ("T2_flat_wheel_fight", "flat", lambda t: [1.0, 0.0, 0.0], 5.0, dict(mode="flat_fight")),
        # Hill-Hold Creep
        ("H1_stair18_hill_hold", "stairs_up", lambda t: [0.60, 0.0, 0.0] if t < 2.5 else [0.0, 0.0, 0.0], 5.0,
         dict(step_h=0.18, step_w=0.28, mode="hill_hold")),
        ("H2_ramp28_hill_hold", "steep_ramp", lambda t: [0.85, 0.0, 0.0] if t < 2.5 else [0.0, 0.0, 0.0], 5.0,
         dict(deg=28.0, mu=1.10, mode="hill_hold")),
        # Pure Reverse & Wide-Tread Peak Torque
        ("D1_rev_down_18cm", "stairs_down_rev", lambda t: [-0.55, 0.0, 0.0], 9.0, dict(step_h=0.18, step_w=0.28)),
        ("D2_rev_down_22cm", "stairs_down_rev", lambda t: [-0.50, 0.0, 0.0], 9.0, dict(step_h=0.22, step_w=0.28)),
        ("D3_wide_down_25x60", "stairs_down", lambda t: [0.55, 0.0, 0.0], 9.0, dict(step_h=0.25, step_w=0.60, n_steps=5)),
        ("D4_plaza_up_25x85", "stairs_up", lambda t: [0.60, 0.0, 0.0], 9.5, dict(step_h=0.25, step_w=0.85, n_steps=4)),
        # Zero-Pause High-Speed Agility
        ("R1_rev_p20_to_m20", "flat", lambda t: [2.0, 0.0, 0.0] if t < 2.5 else [-2.0, 0.0, 0.0], 6.0, dict(mode="long_rev")),
        ("R2_estop_p25_to_0", "flat", lambda t: [2.5, 0.0, 0.0] if t < 2.5 else [0.0, 0.0, 0.0], 5.5, dict(mode="estop")),
        ("R3_lat_whip_p09_m09", "flat", lambda t: [0.0, 0.9, 0.0] if t < 2.5 else [0.0, -0.9, 0.0], 6.0, dict(mode="lat_rev")),
        ("R4_sturn_whip_15", "flat", lambda t: [1.5, 0.0, 1.5] if t < 2.5 else [1.5, 0.0, -1.5], 6.0, dict(mode="yaw_whip")),
        # Enriched v0.6.0 Terrains
        ("G1_garage_vcrest24", "garage_vcrest", lambda t: [0.90, 0.0, 0.0], 8.0, dict(deg=24.0, mu=1.05)),
        ("G2_washboard_44cm", "washboard", lambda t: [1.00, 0.0, 0.0], 7.0, dict(pitch_m=0.44, ridge_h=0.065)),
        ("G3_tilted_rocks_14d", "tilted_rocks", lambda t: [0.65, 0.0, 0.0], 8.5, dict()),
        ("G4_deep_trench_22cm", "deep_trench", lambda t: [0.75, 0.0, 0.0], 7.5, dict(gap_w=0.22)),
        # Full Sim2Real Perturbation Stack
        ("S1_s2r_up_22cm", "stairs_up", lambda t: [0.60, 0.0, 0.0], 9.5, dict(step_h=0.22, step_w=0.28, **s2r_kw)),
        ("S2_s2r_down_22cm", "stairs_down", lambda t: [0.55, 0.0, 0.0], 9.5, dict(step_h=0.22, step_w=0.28, **s2r_kw)),
        ("S3_s2r_rev_down_22cm", "stairs_down_rev", lambda t: [-0.50, 0.0, 0.0], 9.5, dict(step_h=0.22, step_w=0.28, **s2r_kw)),
        ("S4_s2r_wet_rev_p18_m15", "flat", lambda t: [1.8, 0.0, 0.0] if t < 2.5 else [-1.5, 0.0, 0.0], 6.0,
         dict(mu=0.38, mode="long_rev", **s2r_kw)),
    ]

    results = []
    for name, kind, cmd_fn, dur, kw in cases:
        t0 = time.perf_counter()
        res = run_case(sess, name, kind, cmd_fn, dur, **kw)
        res["wall_s"] = round(time.perf_counter() - t0, 2)
        results.append(res)
    return results


def print_report(label: str, results: list[dict]) -> None:
    print(f"\n=== Thunder V5 v0.6.0 Gate Report [{label}] ===")
    n_fell = sum(1 for r in results if r["fell"])
    max_tau = max(r["max_leg_tau_nm"] for r in results)
    tot_110 = sum(r["tau_110_frames"] for r in results)
    print(f"Summary: {len(results) - n_fell}/{len(results)} survived | peak_leg_tau={max_tau:.1f} Nm | >=110Nm_frames={tot_110}")
    for r in results:
        status = "FELL" if r["fell"] else "PASS"
        extra = []
        for k in (
            "front_hip_nm", "rear_hip_nm", "wheel_stand_nm", "fight_w",
            "hold_drift_m", "t_cross_zero_s", "v_min_mps", "estop_dist_m",
            "estop_pitch_deg", "vy_min_mps", "wz_min_rads",
        ):
            if k in r:
                extra.append(f"{k}={r[k]}")
        extra_s = (" | " + " ".join(extra)) if extra else ""
        print(
            f"  {r['name']:24s} {status:4s} nw={r['nw_hits']:3d} bly={r['belly_hits']:2d} "
            f"tauMax={r['max_leg_tau_nm']:5.1f}Nm(>=110:{r['tau_110_frames']:2d}) "
            f"rMx={r['max_roll_deg']:4.1f} pMx={r['max_pitch_deg']:4.1f} x=[{r['min_x']:+.2f},{r['max_x']:+.2f}]{extra_s}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", help="Path to exported ONNX policy")
    parser.add_argument("--label", default="candidate")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    results = run_suite(args.onnx)
    print_report(args.label, results)
    if args.json is not None:
        args.json.write_text(json.dumps({"label": args.label, "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
