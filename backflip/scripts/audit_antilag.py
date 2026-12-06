"""Audit 4: 10-scenario Real-Robot IMU Attitude-Lag & Hardware Safety Verification in Brainstem 200Hz MuJoCo + DcMotor."""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import onnx
import onnxruntime as ort

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
import build_jump_package_v4 as pkg  # noqa: E402

SCENARIOS = [
    ("nominal (0 ms)", dict(imu_tau_s=0.0, quat_delay_5ms=0, mass_scale=1.0, action_delay_5ms=0)),
    ("quat_lpf_30ms", dict(imu_tau_s=0.030, quat_delay_5ms=0, mass_scale=1.0, action_delay_5ms=0)),
    ("quat_lpf_45ms", dict(imu_tau_s=0.045, quat_delay_5ms=0, mass_scale=1.0, action_delay_5ms=0)),
    ("quat_lpf_60ms", dict(imu_tau_s=0.060, quat_delay_5ms=0, mass_scale=1.0, action_delay_5ms=0)),
    ("quat_lpf_80ms", dict(imu_tau_s=0.080, quat_delay_5ms=0, mass_scale=1.0, action_delay_5ms=0)),
    ("quat_lpf_95ms", dict(imu_tau_s=0.095, quat_delay_5ms=0, mass_scale=1.0, action_delay_5ms=0)),
    ("quat_delay_40ms_only", dict(imu_tau_s=0.0, quat_delay_5ms=8, mass_scale=1.0, action_delay_5ms=0)),
    ("quat_delay_60ms_only", dict(imu_tau_s=0.0, quat_delay_5ms=12, mass_scale=1.0, action_delay_5ms=0)),
    ("quat_lpf_60ms+mass+10%", dict(imu_tau_s=0.060, quat_delay_5ms=0, mass_scale=1.10, action_delay_5ms=0)),
    ("quat_lpf_45ms+act+5ms", dict(imu_tau_s=0.045, quat_delay_5ms=0, mass_scale=1.0, action_delay_5ms=1)),
]


def _dcmotor_clip(tau: float, dq: float, stall_tau: float, no_load_dq: float) -> float:
    lo = max(-stall_tau, min(0.0, stall_tau * (-1.0 - dq / no_load_dq)))
    hi = min(stall_tau, max(0.0, stall_tau * (1.0 - dq / no_load_dq)))
    return float(np.clip(tau, lo, hi))


def run_scenario(
    sess: ort.InferenceSession,
    ref_jp: list,
    ref_jv: list,
    ref_bq: list,
    *,
    imu_tau_s: float = 0.0,
    quat_delay_5ms: int = 0,
    mass_scale: float = 1.0,
    action_delay_5ms: int = 0,
    yaw_deg: float = 35.0,
    friction_mu: float = 0.80,
) -> dict:
    model, data = pkg.build_mujoco_with_floor(pkg.XML_PATH, friction_mu=friction_mu, mass_scale=mass_scale)
    model.opt.timestep = 0.001

    qadr, vadr = {}, {}
    for jid in range(model.njnt):
        if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
            jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            qadr[jn] = int(model.jnt_qposadr[jid])
            vadr[jn] = int(model.jnt_dofadr[jid])
    qadr_hw = [qadr[pkg.ONNX_JOINT_NAMES[pkg.JOINT_MAP.index(hw)]] for hw in range(16)]
    vadr_hw = [vadr[pkg.ONNX_JOINT_NAMES[pkg.JOINT_MAP.index(hw)]] for hw in range(16)]

    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    g_fr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fr_foot_collision")
    g_rr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rr_foot_collision")
    g_fl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fl_foot_collision")
    g_rl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rl_foot_collision")
    foot_gids = {g_fr, g_rr, g_fl, g_rl}
    nonwheel_gids = [gid for gid in range(model.ngeom) if model.geom_group[gid] == 3 and gid not in foot_gids]

    mujoco.mj_resetData(model, data)
    y0 = math.radians(yaw_deg)
    data.qpos[0:3] = [0.0, 0.0, 0.44]
    data.qpos[3:7] = [math.cos(0.5 * y0), 0.0, 0.0, math.sin(0.5 * y0)]
    for hw in range(16):
        data.qpos[qadr_hw[hw]] = pkg.STANDING_POSE_HW[hw]
    mujoco.mj_forward(model, data)

    for _ in range(400):
        data.qfrc_applied[:] = 0.0
        for hw in range(12):
            tau = 200.0 * (pkg.STANDING_POSE_HW[hw] - data.qpos[qadr_hw[hw]]) - 8.0 * data.qvel[vadr_hw[hw]]
            data.qfrc_applied[vadr_hw[hw]] = _dcmotor_clip(tau, float(data.qvel[vadr_hw[hw]]), 120.0, 17.48)
        for w in range(12, 16):
            dq_w = float(data.qvel[vadr_hw[w]])
            data.qfrc_applied[vadr_hw[w]] = _dcmotor_clip(-1.0 * dq_w, dq_w, 17.0, 40.0)
        mujoco.mj_step(model, data)

    T = len(ref_jp)
    total_policy_steps = T + 20
    blend_steps = 35
    w_kp = 17.0
    packer = pkg.BrainstemMotionPacker(ref_jp, ref_jv, ref_bq, 10, 5)
    packer.reset()

    wheel_q_rel = np.zeros(4)
    prev_wheel_dq = np.array([float(data.qvel[vadr_hw[12 + w]]) for w in range(4)])
    leg_q_des = np.array(pkg.STANDING_POSE_HW[:12], dtype=np.float64)
    wheel_q_des = np.zeros(4, dtype=np.float64)
    cur_leg_des = leg_q_des.copy()
    cur_wheel_des = wheel_q_des.copy()
    act_queue = [(cur_leg_des.copy(), cur_wheel_des.copy())] * (action_delay_5ms + 1)

    filt_q = pkg.quat_norm(data.qpos[3:7].copy())
    alpha_q = 1.0 if imu_tau_s <= 0.0 else (0.005 / (imu_tau_s + 0.005))
    q_hist = [filt_q.copy()] * (quat_delay_5ms + 1)

    t_push_s, t_td_s = 1.38, 2.22
    reg_1k = {"c": 0.0, "a": 0.0, "l": 0.0}
    max_ltau = max_wtau = max_lv = max_lq = apex_z = max_sc_mm = 0.0
    min_ww_all = 999.0
    min_ww_land = 999.0
    min_nw_z = 999.0
    pg_true_seq: list[np.ndarray] = []

    def step_mit(kp_l: float, kd_l: float, ql: np.ndarray, kdw: float, dqw: np.ndarray, t_s: float) -> None:
        nonlocal max_ltau, max_wtau, max_lv
        data.qfrc_applied[:] = 0.0
        p_sum = 0.0
        for i in range(12):
            dq_i = float(data.qvel[vadr_hw[i]])
            max_lv = max(max_lv, abs(dq_i))
            tau = kp_l * (ql[i] - data.qpos[qadr_hw[i]]) - kd_l * dq_i
            tau = _dcmotor_clip(tau, dq_i, 120.0, 17.48)
            data.qfrc_applied[vadr_hw[i]] = tau
            max_ltau = max(max_ltau, abs(tau))
            p_sum += tau * dq_i
        for w in range(4):
            dq_w = float(data.qvel[vadr_hw[12 + w]])
            tau = _dcmotor_clip(kdw * (dqw[w] - dq_w), dq_w, 17.0, 40.0)
            data.qfrc_applied[vadr_hw[12 + w]] = tau
            max_wtau = max(max_wtau, abs(tau))
            p_sum += tau * dq_w
        nr = max(0.0, -p_sum)
        ph = "c" if t_s < t_push_s else ("a" if t_s < t_td_s else "l")
        reg_1k[ph] = max(reg_1k[ph], nr)

    def inspect_geometry(t_s: float) -> None:
        nonlocal apex_z, max_sc_mm, min_ww_all, min_ww_land, min_nw_z, max_lq
        apex_z = max(apex_z, float(data.qpos[2]))
        for i in range(12):
            max_lq = max(max_lq, abs(float(data.qpos[qadr_hw[i]])))
        for ci in range(data.ncon):
            c = data.contact[ci]
            if c.geom1 != floor_gid and c.geom2 != floor_gid and c.dist < 0.0:
                max_sc_mm = max(max_sc_mm, float(-c.dist * 1e3))
        ww = min(
            float(np.linalg.norm(data.geom_xpos[g_fr] - data.geom_xpos[g_rr])) - 0.200,
            float(np.linalg.norm(data.geom_xpos[g_fl] - data.geom_xpos[g_rl])) - 0.200,
        ) * 1e3
        min_ww_all = min(min_ww_all, ww)
        if t_s >= 2.15:
            min_ww_land = min(min_ww_land, ww)
        for gid in nonwheel_gids:
            if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
                sx, sy, sz = model.geom_size[gid]
                rm = data.geom_xmat[gid].reshape(3, 3)
                bz = float(data.geom_xpos[gid][2]) - (abs(rm[2, 0]) * sx + abs(rm[2, 1]) * sy + abs(rm[2, 2]) * sz)
            else:
                bz = float(data.geom_xpos[gid][2]) - float(model.geom_size[gid][0])
            min_nw_z = min(min_nw_z, bz * 1e3)

    for t200 in range(total_policy_steps * 4):
        t_s = t200 * 0.005
        if t200 > 0:
            for w in range(4):
                dq_now = float(data.qvel[vadr_hw[12 + w]])
                wheel_q_rel[w] += 0.5 * (prev_wheel_dq[w] + dq_now) * 0.005
                prev_wheel_dq[w] = dq_now

        qb_true = pkg.quat_norm(data.qpos[3:7].copy())
        pg_true = pkg.quat_to_proj_gravity(qb_true)
        pg_true_seq.append(pg_true)

        aligned = -qb_true if float(np.dot(filt_q, qb_true)) < 0.0 else qb_true
        filt_q = pkg.quat_norm((1.0 - alpha_q) * filt_q + alpha_q * aligned)
        q_hist.append(filt_q.copy())
        if len(q_hist) > quat_delay_5ms + 1:
            q_hist.pop(0)
        qb_obs = q_hist[0]
        pg_obs = pkg.quat_to_proj_gravity(qb_obs)

        if t200 % 4 == 0:
            k_mf = t200 // 4
            gyro = np.asarray(data.sensor("imu_ang_vel").data, dtype=np.float64)
            q_hw = np.array([float(data.qpos[qadr_hw[i]]) for i in range(16)])
            q_hw[12:16] = wheel_q_rel
            dq_hw = np.array([float(data.qvel[vadr_hw[i]]) for i in range(16)])
            _, _, dec_hw = packer.step(sess, pg_obs, gyro, qb_obs, q_hw, dq_hw, motion_frame=k_mf)
            cur_leg_des = dec_hw[:12].copy()
            cur_wheel_des = dec_hw[12:16].copy()
        act_queue.append((cur_leg_des.copy(), cur_wheel_des.copy()))
        if len(act_queue) > action_delay_5ms + 1:
            act_queue.pop(0)
        leg_q_des, wheel_q_des = act_queue[0]
        dq_cmd_w = np.clip(w_kp * (wheel_q_des - wheel_q_rel), -44.0, 44.0)
        for ms in range(5):
            step_mit(90.0, 6.93, leg_q_des, 1.0, dq_cmd_w, t_s + ms * 0.001)
            mujoco.mj_step(model, data)
            if ms == 4:
                inspect_geometry(t_s + 0.005)

    blend_entry = leg_q_des.copy()
    tb = total_policy_steps * 0.02
    for bstep in range(blend_steps + 1):
        s = min(1.0, max(0.0, bstep / blend_steps))
        s = s * s * (3.0 - 2.0 * s)
        ql = blend_entry + (np.array(pkg.STANDING_POSE_HW[:12]) - blend_entry) * s
        kpl = 90.0 + (200.0 - 90.0) * s
        kdl = 6.93 + (8.0 - 6.93) * s
        for t4 in range(4):
            t_s = tb + (bstep * 4 + t4) * 0.005
            pg_true_seq.append(pkg.quat_to_proj_gravity(data.qpos[3:7].copy()))
            for ms in range(5):
                step_mit(kpl, kdl, ql, 1.0, np.zeros(4), t_s + ms * 0.001)
                mujoco.mj_step(model, data)
                if ms == 4:
                    inspect_geometry(t_s + 0.005)

    th = tb + (blend_steps + 1) * 0.02
    for hstep in range(50):
        for t4 in range(4):
            t_s = th + (hstep * 4 + t4) * 0.005
            pg_true_seq.append(pkg.quat_to_proj_gravity(data.qpos[3:7].copy()))
            for ms in range(5):
                step_mit(200.0, 8.0, np.array(pkg.STANDING_POSE_HW[:12]), 1.0, np.zeros(4), t_s + ms * 0.001)
                mujoco.mj_step(model, data)
                if ms == 4:
                    inspect_geometry(t_s + 0.005)

    pitch_seq = np.unwrap(
        np.arctan2([-p[0] for p in pg_true_seq], [-p[2] for p in pg_true_seq])
    ) * 180.0 / math.pi
    final_pitch = float(pitch_seq[-1])
    max_pitch = float(np.max(pitch_seq))
    end_up = float(-pkg.quat_to_proj_gravity(data.qpos[3:7].copy())[2])
    if max_pitch > 405.0 or (final_pitch > 405.0):
        status = "OVERFLIP"
    elif final_pitch < 300.0 or end_up < 0.90:
        status = "UNDERFLIP"
    elif 345.0 <= final_pitch <= 375.0 and max_pitch <= 385.0 and end_up >= 0.97:
        status = "LANDED"
    else:
        status = "MARGINAL"
    return {
        "status": status,
        "final_pitch": final_pitch,
        "max_pitch": max_pitch,
        "end_up": end_up,
        "apex_z": apex_z,
        "self_col_mm": max_sc_mm,
        "min_ww_all": min_ww_all,
        "min_ww_land": min_ww_land,
        "min_nw_z_mm": min_nw_z,
        "c_reg": reg_1k["c"],
        "a_reg": reg_1k["a"],
        "l_reg": reg_1k["l"],
        "leg_tau": max_ltau,
        "whl_tau": max_wtau,
        "max_lq": max_lq,
        "max_lv": max_lv,
    }


def evaluate_policy(label: str, onnx_path: Path, npz_path: Path) -> tuple[bool, list[tuple[str, dict]]]:
    in_names = [i.name for i in onnx.load(str(onnx_path)).graph.input]
    if "time_step" in in_names:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_onnx = Path(tmpdir) / f"{label}.onnx"
            pkg.strip_policy_onnx(onnx_path, tmp_onnx)
            _, ref_jp, ref_jv, ref_bq = pkg.extract_and_verify_motion(onnx_path, npz_path)
            sess = ort.InferenceSession(str(tmp_onnx), providers=["CPUExecutionProvider"])
    else:
        npz = np.load(str(npz_path), allow_pickle=True)
        ref_jp = npz["joint_pos"].tolist()
        ref_jv = npz["joint_vel"].tolist()
        ref_bq = [pkg.quat_norm(q).tolist() for q in npz["root_quat_w"]]
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    print(f"\n=== AUDIT 4 [{label}] ({onnx_path.name} vs {npz_path.name}) ===")
    hdr = (
        f"{'scenario':24s} | {'status':9s} | {'endP':5s} | {'maxP':5s} | {'up':5s} | "
        f"{'apex':5s} | {'sc':5s} | {'wwA/L(mm)':10s} | {'nwZ':6s} | {'Reg(c/a/l)W':14s} | {'T(L/W)':9s}"
    )
    print(hdr)
    print("-" * len(hdr))
    rows: list[tuple[str, dict]] = []
    for name, kw in SCENARIOS:
        r = run_scenario(sess, ref_jp, ref_jv, ref_bq, **kw)
        rows.append((name, r))
        print(
            f"{name:24s} | {r['status']:9s} | {r['final_pitch']:5.1f} | {r['max_pitch']:5.1f} | "
            f"{r['end_up']:5.3f} | {r['apex_z']:5.3f} | {r['self_col_mm']:5.2f} | "
            f"{r['min_ww_all']:+4.1f}/{r['min_ww_land']:+4.1f} | {r['min_nw_z_mm']:+6.1f} | "
            f"{r['c_reg']:4.0f}/{r['a_reg']:4.0f}/{r['l_reg']:4.0f} | "
            f"{r['leg_tau']:5.1f}/{r['whl_tau']:4.1f}"
        )

    by_name = dict(rows)
    nom = by_name["nominal (0 ms)"]
    l60 = by_name["quat_lpf_60ms"]
    act5 = by_name["quat_lpf_45ms+act+5ms"]
    gates = {
        "all_10_landed": all(r["status"] == "LANDED" for _, r in rows),
        "all_0_self_col": all(r["self_col_mm"] < 0.05 for _, r in rows),
        "nom_ww_all>10mm": nom["min_ww_all"] > 10.0,
        "lpf45_act5_ww>0": act5["min_ww_all"] > 0.0,
        "nom_crouch<350": nom["c_reg"] < 350.0,
        "nom_land<1950": nom["l_reg"] < 1950.0,
        "lpf60_crouch<350": l60["c_reg"] < 350.0,
        "lpf60_land<1950": l60["l_reg"] < 1950.0,
    }
    print("[AUDIT 4 GATES]", gates)
    all_pass = all(gates.values())
    print("AUDIT4_PASS=", all_pass)
    return all_pass, rows


def main() -> None:
    cand_onnx = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "backflip" / "deploy_packages" / "thunder_backflip_v4_antilag" / "model.onnx"
    cand_label = sys.argv[2] if len(sys.argv) > 2 else "v4_antilag"
    default_npz = REPO_ROOT / "backflip" / "trajectory" / "thunder_v5_backflip_v4_50hz.npz"
    cand_npz = Path(sys.argv[3]) if len(sys.argv) > 3 else default_npz
    shipped_onnx = REPO_ROOT / "backflip" / "deploy_packages" / "thunder_backflip_v4" / "model.onnx"
    shipped_npz = default_npz

    evaluate_policy("shipped_v4_s47", shipped_onnx, shipped_npz)
    ok, _ = evaluate_policy(cand_label, cand_onnx, cand_npz)
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
