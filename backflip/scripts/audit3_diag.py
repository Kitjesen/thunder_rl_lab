from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))
import build_jump_package_v4 as pkg  # noqa: E402


def audit_detail(sess, mj: dict, yaw_deg: float = 0.0, mass_scale: float = 1.0, delay_5ms: int = 0) -> None:
    model, data = pkg.build_mujoco_with_floor(pkg.XML_PATH, friction_mu=0.8, mass_scale=mass_scale)
    model.opt.timestep = 0.001
    qadr, vadr = {}, {}
    for jid in range(model.njnt):
        if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
            jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            qadr[jn] = int(model.jnt_qposadr[jid])
            vadr[jn] = int(model.jnt_dofadr[jid])
    qadr_hw = [qadr[pkg.ONNX_JOINT_NAMES[pkg.JOINT_MAP.index(hw)]] for hw in range(16)]
    vadr_hw = [vadr[pkg.ONNX_JOINT_NAMES[pkg.JOINT_MAP.index(hw)]] for hw in range(16)]
    hw_names = [pkg.ONNX_JOINT_NAMES[pkg.JOINT_MAP.index(hw)] for hw in range(16)]

    g_fr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fr_foot_collision")
    g_rr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rr_foot_collision")
    g_fl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fl_foot_collision")
    g_rl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rl_foot_collision")
    nose_gids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
        for n in ("base_collision3", "base_collision4")
    ]
    nonwheel_gids = [
        gid
        for gid in range(model.ngeom)
        if model.geom_group[gid] == 3 and gid not in {g_fr, g_rr, g_fl, g_rl}
    ]

    mujoco.mj_resetData(model, data)
    y0 = math.radians(yaw_deg)
    data.qpos[0:3] = [0.0, 0.0, 0.44]
    data.qpos[3:7] = [math.cos(0.5 * y0), 0.0, 0.0, math.sin(0.5 * y0)]
    for hw in range(16):
        data.qpos[qadr_hw[hw]] = pkg.STANDING_POSE_HW[hw]
    mujoco.mj_forward(model, data)

    stand_kp, stand_kd, stand_wkd = 200.0, 8.0, 1.0
    for _ in range(300):
        data.qfrc_applied[:] = 0.0
        for hw in range(12):
            data.qfrc_applied[vadr_hw[hw]] = np.clip(
                stand_kp * (pkg.STANDING_POSE_HW[hw] - data.qpos[qadr_hw[hw]]) - stand_kd * data.qvel[vadr_hw[hw]],
                -120.0,
                120.0,
            )
        for w in range(12, 16):
            data.qfrc_applied[vadr_hw[w]] = np.clip(-stand_wkd * data.qvel[vadr_hw[w]], -17.0, 17.0)
        mujoco.mj_step(model, data)

    packer = pkg.BrainstemMotionPacker(
        mj["ref_joint_pos"], mj["ref_joint_vel"], mj["ref_root_quat_w"],
        mj["num_goal_frames"], mj["goal_frame_stride"],
    )
    packer.reset()
    wheel_q_rel = np.zeros(4)
    prev_wheel_dq = np.array([float(data.qvel[vadr_hw[12 + w]]) for w in range(4)])
    w_kp = mj["wheel_virtual_kp"]
    infer_kp, infer_kd, infer_wkd = 90.0, 6.93, 1.0
    t_push_est_s, t_td_est_s = 1.38, 2.22

    reg200 = {"c": 0.0, "a": 0.0, "l": 0.0}
    reg1k = {"c": 0.0, "a": 0.0, "l": 0.0}
    max_ltau = max_wtau = max_lv = max_lq = apex_z = 0.0
    min_ww_r = min_ww_l = 99.0
    min_nw_event = (99.0, -1, 0.0, "")
    com_z_land = []
    calf_q_land = [[] for _ in range(4)]
    calf_q_td = None
    pitch_unwrapped = 0.0
    prev_q = data.qpos[3:7].copy()

    def step_mit(kp_l, kd_l, q_des_l, kd_w, dq_cmd_w):
        nonlocal max_ltau, max_wtau, max_lv
        data.qfrc_applied[:] = 0.0
        p_j = np.zeros(16)
        for i in range(12):
            dq_i = float(data.qvel[vadr_hw[i]])
            max_lv = max(max_lv, abs(dq_i))
            tau = float(np.clip(kp_l * (q_des_l[i] - data.qpos[qadr_hw[i]]) - kd_l * dq_i, -120.0, 120.0))
            data.qfrc_applied[vadr_hw[i]] = tau
            max_ltau = max(max_ltau, abs(tau))
            p_j[i] = tau * dq_i
        for w in range(4):
            dq_w = float(data.qvel[vadr_hw[12 + w]])
            tau = float(np.clip(kd_w * (dq_cmd_w[w] - dq_w), -17.0, 17.0))
            data.qfrc_applied[vadr_hw[12 + w]] = tau
            max_wtau = max(max_wtau, abs(tau))
            p_j[12 + w] = tau * dq_w
        return max(0.0, -float(p_j.sum())), p_j

    leg_q_des = np.array(pkg.STANDING_POSE_HW[:12], dtype=np.float64)
    wheel_q_des = np.zeros(4, dtype=np.float64)
    cmd_queue = [(leg_q_des.copy(), wheel_q_des.copy())] * max(1, delay_5ms + 1)
    dq_cmd_w = np.zeros(4)
    k_logs = {}
    k_mf = 0
    for t200 in range(mj["total_policy_steps"] * 4):
        if t200 > 0:
            for w in range(4):
                dq_now = float(data.qvel[vadr_hw[12 + w]])
                wheel_q_rel[w] += 0.5 * (prev_wheel_dq[w] + dq_now) * 0.005
                prev_wheel_dq[w] = dq_now
        qb = data.qpos[3:7].copy()
        pg = pkg.quat_to_proj_gravity(qb)
        apex_z = max(apex_z, float(data.qpos[2]))
        max_lq = max(max_lq, max(abs(float(data.qpos[qadr_hw[i]])) for i in range(12)))
        if t200 % 4 == 0:
            k_mf = t200 // 4
            gyro = np.asarray(data.sensor("imu_ang_vel").data, dtype=np.float64)
            q_hw = np.array([float(data.qpos[qadr_hw[i]]) for i in range(16)])
            q_hw[12:16] = wheel_q_rel
            dq_hw = np.array([float(data.qvel[vadr_hw[i]]) for i in range(16)])
            _, _, dec_hw = packer.step(sess, pg, gyro, qb, q_hw, dq_hw, motion_frame=k_mf)
            cmd_queue.append((dec_hw[:12].copy(), dec_hw[12:16].copy()))
            if len(cmd_queue) > delay_5ms + 1:
                cmd_queue.pop(0)
        leg_q_des, wheel_q_des = cmd_queue[0]
        for w in range(4):
            dq_cmd_w[w] = float(np.clip(w_kp * (wheel_q_des[w] - wheel_q_rel[w]) / infer_wkd, -44.0, 44.0))
        t_s = t200 * 0.005
        if t_s >= 2.18:
            dr = float(np.linalg.norm(data.geom_xpos[g_fr] - data.geom_xpos[g_rr])) - 0.200
            dl = float(np.linalg.norm(data.geom_xpos[g_fl] - data.geom_xpos[g_rl])) - 0.200
            min_ww_r = min(min_ww_r, dr)
            min_ww_l = min(min_ww_l, dl)
        if t_s >= 2.20:
            com_z_land.append(float(data.subtree_com[1][2]))
            calves = [float(data.qpos[qadr_hw[c]]) for c in (2, 5, 8, 11)]
            if calf_q_td is None:
                calf_q_td = calves
            for idx_c in range(4):
                calf_q_land[idx_c].append(calves[idx_c])

        # Exact capsule/box bottom Z via rbound only approx, also compute box corners for nose_gids
        for gid in nonwheel_gids:
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or str(gid)
            if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
                sx, sy, sz = model.geom_size[gid]
                rm = data.geom_xmat[gid].reshape(3, 3)
                bz = float(data.geom_xpos[gid][2]) - (abs(rm[2, 0]) * sx + abs(rm[2, 1]) * sy + abs(rm[2, 2]) * sz)
            else:
                bz = float(data.geom_xpos[gid][2]) - float(model.geom_size[gid][0])
            if bz < min_nw_event[0]:
                min_nw_event = (bz, k_mf, math.degrees(pitch_unwrapped), gname)

        for sub in range(5):
            nr, pj = step_mit(infer_kp, infer_kd, leg_q_des, infer_wkd, dq_cmd_w)
            ph = "c" if t_s < t_push_est_s else ("a" if t_s < t_td_est_s else "l")
            if sub == 0:
                reg200[ph] = max(reg200[ph], nr)
            reg1k[ph] = max(reg1k[ph], nr)
            if 108 <= k_mf <= 122:
                entry = k_logs.setdefault(
                    k_mf,
                    {
                        "max_nr_1k": 0.0,
                        "max_nr_200": 0.0,
                        "worst_j": "",
                        "worst_p": 0.0,
                        "t_ms": 0.0,
                        "qd_c": (round(float(leg_q_des[11]), 3), round(float(leg_q_des[8]), 3)),
                        "q_c": (round(float(data.qpos[qadr_hw[11]]), 3), round(float(data.qpos[qadr_hw[8]]), 3)),
                        "wz": [round(float(data.geom_xpos[g][2]) * 1e3, 1) for g in (g_fr, g_fl, g_rr, g_rl)],
                    },
                )
                if sub == 0:
                    entry["max_nr_200"] = max(entry["max_nr_200"], nr)
                if nr > entry["max_nr_1k"]:
                    entry["max_nr_1k"] = nr
                    wj = int(np.argmin(pj))
                    entry["worst_j"] = hw_names[wj]
                    entry["worst_p"] = float(pj[wj])
                    entry["t_ms"] = round((t_s + sub * 0.001) * 1e3, 1)
            mujoco.mj_step(model, data)
            dq = pkg.quat_mul(pkg.quat_conj(prev_q), data.qpos[3:7].copy())
            if dq[0] < 0:
                dq = -dq
            pitch_unwrapped += 2.0 * math.atan2(dq[2], dq[0])
            prev_q = data.qpos[3:7].copy()

    blend_entry = leg_q_des.copy()
    for bstep in range(mj["blend_steps"] + 1):
        s = min(1.0, max(0.0, bstep / mj["blend_steps"]))
        s = s * s * (3.0 - 2.0 * s)
        q_l = blend_entry + (np.array(pkg.STANDING_POSE_HW[:12]) - blend_entry) * s
        kp_l = infer_kp + (stand_kp - infer_kp) * s
        kd_l = infer_kd + (stand_kd - infer_kd) * s
        for _ in range(4):
            for sub in range(5):
                nr, _ = step_mit(kp_l, kd_l, q_l, stand_wkd, np.zeros(4))
                if sub == 0:
                    reg200["l"] = max(reg200["l"], nr)
                reg1k["l"] = max(reg1k["l"], nr)
                mujoco.mj_step(model, data)
    for _ in range(50):
        for _ in range(20):
            step_mit(stand_kp, stand_kd, pkg.STANDING_POSE_HW[:12], stand_wkd, np.zeros(4))
            mujoco.mj_step(model, data)

    end_up = float(-pkg.quat_to_proj_gravity(data.qpos[3:7].copy())[2])
    end_wz = [round(float(data.geom_xpos[g][2]) * 1e3, 1) for g in (g_fr, g_fl, g_rr, g_rl)]
    com_sink = (max(com_z_land) - min(com_z_land)) * 100.0 if com_z_land else 0.0
    flex = [round(max(abs(x - calf_q_land[i][0]) for x in calf_q_land[i]), 3) for i in range(4)]
    max_abs_c_land = [round(max(abs(x) for x in calf_q_land[i]), 3) for i in range(4)]
    print(f"=== YAW={yaw_deg} mass={mass_scale} delay={delay_5ms*5}ms ===")
    print(f"  pitch={math.degrees(pitch_unwrapped):.2f}deg end_up={end_up:.4f} apex={apex_z:.3f}m maxQ={max_lq:.3f} maxV={max_lv:.2f} legT={max_ltau:.1f} whlT={max_wtau:.2f}")
    print(f"  wwL(R/L t>=2.18)={min_ww_r*1e3:.1f}/{min_ww_l*1e3:.1f}mm min_nw_z={min_nw_event[0]*1e3:.1f}mm (@k={min_nw_event[1]} pitch={min_nw_event[2]:.1f}deg geom={min_nw_event[3]}) end_wz={end_wz} CoM_sink={com_sink:.1f}cm")
    print(f"  calf_td={[round(x, 3) for x in calf_q_td]} max|c|_land={max_abs_c_land} flex_range={flex} end_q_c={[round(float(data.qpos[qadr_hw[c]]), 3) for c in (2, 5, 8, 11)]}")
    print(f"  200Hz-sub0 Reg(c/a/l)={reg200['c']:.0f}/{reg200['a']:.0f}/{reg200['l']:.0f}W | 1kHz-allsub Reg(c/a/l)={reg1k['c']:.0f}/{reg1k['a']:.0f}/{reg1k['l']:.0f}W")
    if delay_5ms == 0 and mass_scale == 1.0:
        for k in sorted(k_logs):
            e = k_logs[k]
            print(f"    k={k:3d} t={k*0.02:.2f}s: 200Hz={e['max_nr_200']:6.0f}W 1kHz={e['max_nr_1k']:6.0f}W (@{e['t_ms']:.1f}ms {e['worst_j']}={e['worst_p']:.0f}W) qd_c(RL/RR)={e['qd_c']} q_c(RL/RR)={e['q_c']} wz={e['wz']}")


def main():
    pkg_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else (REPO_ROOT / "backflip" / "deploy_packages" / "thunder_backflip_v4")
    tmp_onnx = pkg_dir / "model.onnx"
    tmp_yaml = pkg_dir / "policy.yaml"
    manifest = yaml.safe_load(tmp_yaml.read_text(encoding="utf-8"))
    mj = manifest["capabilities"]["motion_jump"]
    sess = ort.InferenceSession(str(tmp_onnx), providers=["CPUExecutionProvider"])
    audit_detail(sess, mj, yaw_deg=0.0, mass_scale=1.0, delay_5ms=0)
    audit_detail(sess, mj, yaw_deg=35.0, mass_scale=1.0, delay_5ms=0)
    audit_detail(sess, mj, yaw_deg=0.0, mass_scale=1.10, delay_5ms=0)
    audit_detail(sess, mj, yaw_deg=35.0, mass_scale=1.0, delay_5ms=1)


if __name__ == "__main__":
    main()
