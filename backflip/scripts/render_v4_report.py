"""Render Brainstem-exact closed-loop V4 MP4 video, 8-frame keyframes (with landing inspection), and 6-panel Chinese comparison plot."""
from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import onnxruntime as ort
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
ART_DIR = REPO_ROOT / "backflip" / "reports"
ROOT = REPO_ROOT
sys.path.insert(0, str(SCRIPT_DIR))

import build_jump_package_v4 as pkg  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build_render_mujoco(xml_path: Path):
    spec = mujoco.MjSpec.from_file(str(xml_path))
    tex = spec.add_texture()
    tex.name = "grid_tex"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1 = [0.84, 0.86, 0.89]
    tex.rgb2 = [0.74, 0.77, 0.81]
    tex.width = 512
    tex.height = 512
    mat = spec.add_material()
    mat.name = "grid_mat"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid_tex"
    mat.texrepeat = [16.0, 16.0]
    mat.reflectance = 0.08
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [20.0, 20.0, 0.1]
    floor.condim = 3
    floor.friction = [0.8, 0.005, 0.0001]
    floor.contype = 1
    floor.conaffinity = 1
    floor.material = "grid_mat"
    light = spec.worldbody.add_light()
    light.pos = [1.5, -1.5, 4.0]
    light.dir = [-0.3, 0.3, -1.0]
    light.diffuse = [0.95, 0.95, 0.95]
    light.ambient = [0.45, 0.45, 0.45]
    light.specular = [0.25, 0.25, 0.25]
    light2 = spec.worldbody.add_light()
    light2.pos = [-1.5, 2.0, 3.5]
    light2.dir = [0.3, -0.4, -1.0]
    light2.diffuse = [0.6, 0.65, 0.7]
    model = spec.compile()
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 720
    data = mujoco.MjData(model)
    return model, data


def run_and_record(pkg_dir: Path, render_video: bool = False):
    manifest = yaml.safe_load((pkg_dir / "policy.yaml").read_text(encoding="utf-8"))
    onnx_path = pkg_dir / manifest["model"]["file"]
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    model, data = build_render_mujoco(pkg.XML_PATH)
    model.opt.timestep = 0.001

    qadr, vadr = {}, {}
    for jid in range(model.njnt):
        if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
            jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            qadr[jn] = int(model.jnt_qposadr[jid])
            vadr[jn] = int(model.jnt_dofadr[jid])
    qadr_hw = [qadr[pkg.ONNX_JOINT_NAMES[pkg.JOINT_MAP.index(hw)]] for hw in range(16)]
    vadr_hw = [vadr[pkg.ONNX_JOINT_NAMES[pkg.JOINT_MAP.index(hw)]] for hw in range(16)]
    g_fr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fr_foot_collision")
    g_rr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rr_foot_collision")
    g_fl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fl_foot_collision")
    g_rl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rl_foot_collision")
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    w_gids = {g_fr, g_rr, g_fl, g_rl}

    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.44]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for hw in range(16):
        data.qpos[qadr_hw[hw]] = pkg.STANDING_POSE_HW[hw]
    mujoco.mj_forward(model, data)

    stand_kp, stand_kd, stand_wkd = 200.0, 8.0, 1.0
    for _ in range(300):
        data.qfrc_applied[:] = 0.0
        for hw in range(12):
            tau = np.clip(stand_kp * (pkg.STANDING_POSE_HW[hw] - data.qpos[qadr_hw[hw]]) - stand_kd * data.qvel[vadr_hw[hw]], -120.0, 120.0)
            data.qfrc_applied[vadr_hw[hw]] = tau
        for w in range(12, 16):
            data.qfrc_applied[vadr_hw[w]] = np.clip(-stand_wkd * data.qvel[vadr_hw[w]], -17.0, 17.0)
        mujoco.mj_step(model, data)

    renderer = cam = None
    frames, frame_times = [], []
    if render_video:
        renderer = mujoco.Renderer(model, height=720, width=1280)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth = 124.0
        cam.elevation = -13.0
        cam.distance = 2.48
        cam.lookat[:] = [float(data.qpos[0]), float(data.qpos[1]), 0.48]

    mj = manifest["capabilities"]["motion_jump"]
    packer = pkg.BrainstemMotionPacker(
        mj["ref_joint_pos"], mj["ref_joint_vel"], mj["ref_root_quat_w"],
        mj["num_goal_frames"], mj["goal_frame_stride"],
    )
    packer.reset()

    wheel_q_rel = np.zeros(4, dtype=np.float64)
    prev_wheel_dq = np.array([float(data.qvel[vadr_hw[12 + w]]) for w in range(4)], dtype=np.float64)
    wheel_q_des = np.zeros(4, dtype=np.float64)
    leg_q_des = np.array(pkg.STANDING_POSE_HW[:12], dtype=np.float64)
    w_kp = mj["wheel_virtual_kp"]
    infer_kp, infer_kd, infer_wkd = 90.0, 6.93, 1.0

    pitch_unwrapped = 0.0
    prev_q = data.qpos[3:7].copy()

    ts_list, cz_list, pitch_list, regen_list, ltau_list, wtau_list, lq_list, lv_list, ww_list, air_list = (
        [], [], [], [], [], [], [], [], [], []
    )

    def apply_mit(kp_l, kd_l, q_des_l, kd_w, dq_cmd_w):
        data.qfrc_applied[:] = 0.0
        p_sum = lt_m = wt_m = lv_m = 0.0
        for i in range(12):
            dq_i = float(data.qvel[vadr_hw[i]])
            lv_m = max(lv_m, abs(dq_i))
            tau = float(np.clip(kp_l * (q_des_l[i] - data.qpos[qadr_hw[i]]) - kd_l * dq_i, -120.0, 120.0))
            data.qfrc_applied[vadr_hw[i]] = tau
            p_sum += tau * dq_i
            lt_m = max(lt_m, abs(tau))
        for w in range(4):
            dq_w = float(data.qvel[vadr_hw[12 + w]])
            tau = float(np.clip(kd_w * (dq_cmd_w[w] - dq_w), -17.0, 17.0))
            data.qfrc_applied[vadr_hw[12 + w]] = tau
            p_sum += tau * dq_w
            wt_m = max(wt_m, abs(tau))
        return max(0.0, -p_sum), lt_m, wt_m, lv_m

    def is_in_air() -> bool:
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == floor_gid and g2 in w_gids) or (g2 == floor_gid and g1 in w_gids):
                return False
        return True

    def cur_ww_mm() -> float:
        dr = float(np.linalg.norm(data.geom_xpos[g_fr] - data.geom_xpos[g_rr])) - 0.200
        dl = float(np.linalg.norm(data.geom_xpos[g_fl] - data.geom_xpos[g_rl])) - 0.200
        return min(dr, dl) * 1000.0

    def snap(t_cur: float):
        if renderer is not None:
            cam.lookat[0] = 0.85 * cam.lookat[0] + 0.15 * float(data.qpos[0])
            cam.lookat[1] = 0.85 * cam.lookat[1] + 0.15 * float(data.qpos[1])
            cam.lookat[2] = 0.85 * cam.lookat[2] + 0.15 * max(0.38, min(0.75, float(data.qpos[2])))
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render().copy())
            frame_times.append(t_cur)

    if render_video:
        for k in range(15):
            snap(-0.30 + k * 0.02)

    total_ticks_200hz = mj["total_policy_steps"] * 4
    dq_cmd_w = np.zeros(4, dtype=np.float64)

    for t200 in range(total_ticks_200hz):
        if t200 > 0:
            for w in range(4):
                dq_now = float(data.qvel[vadr_hw[12 + w]])
                wheel_q_rel[w] += 0.5 * (prev_wheel_dq[w] + dq_now) * 0.005
                prev_wheel_dq[w] = dq_now

        quat_wxyz = data.qpos[3:7].copy()
        pg = pkg.quat_to_proj_gravity(quat_wxyz)
        if t200 % 4 == 0:
            mf = t200 // 4
            gyro = np.asarray(data.sensor("imu_ang_vel").data, dtype=np.float64)
            q_hw = np.array([float(data.qpos[qadr_hw[i]]) for i in range(16)], dtype=np.float64)
            q_hw[12:16] = wheel_q_rel
            dq_hw = np.array([float(data.qvel[vadr_hw[i]]) for i in range(16)], dtype=np.float64)
            _, _, dec_hw = packer.step(sess, pg, gyro, quat_wxyz, q_hw, dq_hw, motion_frame=mf)
            leg_q_des = dec_hw[:12].copy()
            wheel_q_des = dec_hw[12:16].copy()
            snap(t200 * 0.005)

        for w in range(4):
            dq_cmd_w[w] = float(np.clip(w_kp * (wheel_q_des[w] - wheel_q_rel[w]) / infer_wkd, -44.0, 44.0))

        nr_peak = lt_peak = wt_peak = lv_peak = 0.0
        for _ in range(5):
            nr_w, lt_m, wt_m, lv_m = apply_mit(infer_kp, infer_kd, leg_q_des, infer_wkd, dq_cmd_w)
            nr_peak = max(nr_peak, nr_w)
            lt_peak = max(lt_peak, lt_m)
            wt_peak = max(wt_peak, wt_m)
            lv_peak = max(lv_peak, lv_m)
            mujoco.mj_step(model, data)
            dquat = pkg.quat_mul(pkg.quat_conj(prev_q), data.qpos[3:7].copy())
            if dquat[0] < 0:
                dquat = -dquat
            pitch_unwrapped += 2.0 * math.atan2(dquat[2], dquat[0])
            prev_q = data.qpos[3:7].copy()

        ts_list.append(t200 * 0.005)
        cz_list.append(float(data.qpos[2]))
        pitch_list.append(math.degrees(pitch_unwrapped))
        regen_list.append(nr_peak)
        ltau_list.append(lt_peak)
        wtau_list.append(wt_peak)
        lq_list.append(max(abs(float(data.qpos[qadr_hw[i]])) for i in range(12)))
        lv_list.append(lv_peak)
        ww_list.append(cur_ww_mm())
        air_list.append(is_in_air())

    t_base = total_ticks_200hz * 0.005
    blend_entry_pose = leg_q_des.copy()
    for bstep in range(mj["blend_steps"] + 1):
        lin = min(1.0, max(0.0, bstep / mj["blend_steps"]))
        s = lin * lin * (3.0 - 2.0 * lin)
        q_l = blend_entry_pose + (np.array(pkg.STANDING_POSE_HW[:12]) - blend_entry_pose) * s
        kp_l = infer_kp + (stand_kp - infer_kp) * s
        kd_l = infer_kd + (stand_kd - infer_kd) * s
        for t4 in range(4):
            t_cur = t_base + (bstep * 4 + t4) * 0.005
            if t4 == 0:
                snap(t_cur)
            nr_peak = lt_peak = wt_peak = lv_peak = 0.0
            for _ in range(5):
                nr_w, lt_m, wt_m, lv_m = apply_mit(kp_l, kd_l, q_l, stand_wkd, np.zeros(4))
                nr_peak = max(nr_peak, nr_w)
                lt_peak = max(lt_peak, lt_m)
                wt_peak = max(wt_peak, wt_m)
                lv_peak = max(lv_peak, lv_m)
                mujoco.mj_step(model, data)
                dquat = pkg.quat_mul(pkg.quat_conj(prev_q), data.qpos[3:7].copy())
                if dquat[0] < 0:
                    dquat = -dquat
                pitch_unwrapped += 2.0 * math.atan2(dquat[2], dquat[0])
                prev_q = data.qpos[3:7].copy()
            ts_list.append(t_cur)
            cz_list.append(float(data.qpos[2]))
            pitch_list.append(math.degrees(pitch_unwrapped))
            regen_list.append(nr_peak)
            ltau_list.append(lt_peak)
            wtau_list.append(wt_peak)
            lq_list.append(max(abs(float(data.qpos[qadr_hw[i]])) for i in range(12)))
            lv_list.append(lv_peak)
            ww_list.append(cur_ww_mm())
            air_list.append(is_in_air())

    t_hold0 = ts_list[-1] + 0.005
    for hstep in range(50):
        t_cur = t_hold0 + hstep * 0.02
        snap(t_cur)
        for t4 in range(4):
            nr_peak = lt_peak = wt_peak = lv_peak = 0.0
            for _ in range(5):
                nr_w, lt_m, wt_m, lv_m = apply_mit(stand_kp, stand_kd, pkg.STANDING_POSE_HW[:12], stand_wkd, np.zeros(4))
                nr_peak = max(nr_peak, nr_w)
                lt_peak = max(lt_peak, lt_m)
                wt_peak = max(wt_peak, wt_m)
                lv_peak = max(lv_peak, lv_m)
                mujoco.mj_step(model, data)
            ts_list.append(t_cur + t4 * 0.005)
            cz_list.append(float(data.qpos[2]))
            pitch_list.append(math.degrees(pitch_unwrapped))
            regen_list.append(nr_peak)
            ltau_list.append(lt_peak)
            wtau_list.append(wt_peak)
            lq_list.append(max(abs(float(data.qpos[qadr_hw[i]])) for i in range(12)))
            lv_list.append(lv_peak)
            ww_list.append(cur_ww_mm())
            air_list.append(is_in_air())

    if renderer is not None:
        renderer.close()

    return {
        "t": np.asarray(ts_list), "cz": np.asarray(cz_list), "pitch": np.asarray(pitch_list),
        "regen": np.asarray(regen_list), "ltau": np.asarray(ltau_list), "wtau": np.asarray(wtau_list),
        "lq": np.asarray(lq_list), "lv": np.asarray(lv_list), "ww": np.asarray(ww_list),
        "air": np.asarray(air_list), "frames": frames, "frame_times": np.asarray(frame_times),
    }


def detect_phases(d):
    t, cz, air = d["t"], d["cz"], d["air"]
    k_apex = int(np.argmax(cz))
    k_lo = k_apex
    while k_lo > 0 and bool(air[k_lo - 1]):
        k_lo -= 1
    k_td = k_apex
    while k_td + 1 < len(t) and bool(air[k_td]):
        k_td += 1
    k_bot = int(np.argmin(cz[: max(1, k_lo)]))
    lo_land = min(len(t) - 1, k_td + 8)
    hi_land = min(len(t), k_td + 120)
    k_min_land = lo_land + int(np.argmin(cz[lo_land:hi_land])) if hi_land > lo_land else k_td
    return {
        "t_bot": float(t[k_bot]),
        "t_lo": float(t[k_lo]),
        "t_apex": float(t[k_apex]),
        "t_td": float(t[k_td]),
        "t_cushion": float(t[k_min_land]),
        "t_end": float(t[-1]),
    }


def save_video(frames, out_mp4: Path):
    try:
        with imageio.get_writer(str(out_mp4), fps=50, codec="libx264", quality=8, macro_block_size=1) as w:
            for f in frames:
                w.append_data(f)
    except Exception:
        with imageio.get_writer(str(out_mp4), fps=50, macro_block_size=1) as w:
            for f in frames:
                w.append_data(f)
    print(f"[VIDEO] Saved {out_mp4} ({len(frames)} frames, {out_mp4.stat().st_size:,} B)")


def save_keyframes(frames, frame_times, ph, out_png: Path):
    t_bot, t_lo, t_apex, t_td, t_cush = ph["t_bot"], ph["t_lo"], ph["t_apex"], ph["t_td"], ph["t_cushion"]
    targets = [
        (0.00, "站立准备 (0.00 s)"),
        (round(0.65 * t_bot, 2), f"慢速下蹲 ({0.65 * t_bot:.2f} s)"),
        (round(t_bot, 2), f"下蹲最低点 ({t_bot:.2f} s)"),
        (round(t_lo, 2), f"离地起翻 ({t_lo:.2f} s)"),
        (round(t_apex, 2), f"空中最高点 ({t_apex:.2f} s)"),
        (round(t_td, 2), f"前轮触地 ({t_td:.2f} s)"),
        (round(t_cush, 2), f"落地最深缓冲 ({t_cush:.2f} s)"),
        (round(max(t_cush + 1.0, min(ph["t_end"] - 0.3, t_cush + 1.4)), 2), "平稳站立"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 5.8), dpi=160)
    for ax, (t_tgt, title) in zip(axes.flat, targets):
        idx = int(np.argmin(np.abs(frame_times - t_tgt)))
        ax.imshow(frames[idx])
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=5)
        ax.axis("off")
    fig.suptitle("优化后 V4 后空翻闭环关键帧", fontsize=14.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=0.6, w_pad=0.4)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"[KEYFRAMES] Saved {out_png} ({out_png.stat().st_size:,} B)")


def save_timeseries_plot(old_d, new_d, old_ph, new_ph, out_paths: list[Path]):
    t_old, t_new = old_d["t"], new_d["t"]

    t_push_old = old_ph["t_lo"] - 0.34
    t_push_new = new_ph["t_lo"] - 0.34
    old_c_m = t_old < t_push_old
    new_c_m = t_new < t_push_new
    old_a_m = (t_old >= t_push_old) & (t_old < old_ph["t_td"] - 0.01)
    new_a_m = (t_new >= t_push_new) & (t_new < new_ph["t_td"] - 0.01)
    old_l_m = (t_old >= old_ph["t_td"] - 0.01) & (t_old <= old_ph["t_td"] + 1.00)
    new_l_m = (t_new >= new_ph["t_td"] - 0.01) & (t_new <= new_ph["t_td"] + 1.00)
    old_w_m = (t_old >= max(0.0, old_ph["t_td"] - 0.04)) & (t_old <= old_ph["t_td"] + 1.00)
    new_w_m = (t_new >= max(0.0, new_ph["t_td"] - 0.04)) & (t_new <= new_ph["t_td"] + 1.00)

    stats = {
        "old_cReg": float(old_d["regen"][old_c_m].max()),
        "new_cReg": float(new_d["regen"][new_c_m].max()),
        "old_aReg": float(old_d["regen"][old_a_m].max()),
        "new_aReg": float(new_d["regen"][new_a_m].max()),
        "old_lReg": float(old_d["regen"][old_l_m].max()),
        "new_lReg": float(new_d["regen"][new_l_m].max()),
        "old_maxV": float(old_d["lv"].max()),
        "new_maxV": float(new_d["lv"].max()),
        "old_wwL": float(old_d["ww"][old_w_m].min()),
        "new_wwL": float(new_d["ww"][new_w_m].min()),
        "old_maxQ": float(old_d["lq"].max()),
        "new_maxQ": float(new_d["lq"].max()),
        "new_legT": float(new_d["ltau"].max()),
        "new_whlT": float(new_d["wtau"].max()),
        "old_apex": float(old_d["cz"].max()),
        "new_apex": float(new_d["cz"].max()),
    }
    print(f"[YAW0_STATS] {stats}")

    fig, axes = plt.subplots(3, 2, figsize=(16, 12.2), dpi=180)
    c_new = "#1f6feb"
    c_old = "#e67e22"
    c_lim = "#d93025"

    # 1. CoM z + Pitch
    ax1 = axes[0, 0]
    l1, = ax1.plot(t_new, new_d["cz"], color=c_new, lw=2.2, label=f"优化后 V4 重心高度 (顶点 {stats['new_apex']:.2f} m)")
    l2, = ax1.plot(t_old, old_d["cz"], color=c_old, lw=1.7, ls="--", alpha=0.85, label=f"优化前 V4 重心高度 (顶点 {stats['old_apex']:.2f} m)")
    ax1.set_title("1. 机身高度与翻转角时序", fontsize=12, fontweight="bold")
    ax1.set_xlabel("时间 (s)")
    ax1.set_ylabel("重心高度 z (m)", color=c_new)
    ax1.set_ylim(0.18, 0.96)
    ax1.grid(True, alpha=0.25)
    ax1r = ax1.twinx()
    l3, = ax1r.plot(t_new, new_d["pitch"], color="#0f9d58", lw=2.0, label="优化后俯仰角")
    l4, = ax1r.plot(t_old, old_d["pitch"], color="#6d4c41", lw=1.4, ls=":", alpha=0.85, label="优化前俯仰角")
    ax1r.set_ylabel("累计翻转俯仰角 (°)", color="#0f9d58")
    ax1r.set_ylim(-390, 40)
    ax1.legend([l1, l2, l3, l4], [x.get_label() for x in (l1, l2, l3, l4)], loc="center right", fontsize=8.5)

    # 2. Peak Leg Joint Speed
    ax2 = axes[0, 1]
    ax2.plot(t_old, old_d["lv"], color=c_old, lw=1.7, ls="--", alpha=0.88, label=f"优化前 V4 峰值 ({stats['old_maxV']:.2f} rad/s)")
    ax2.plot(t_new, new_d["lv"], color=c_new, lw=2.2, label=f"优化后 V4 峰值 ({stats['new_maxV']:.2f} rad/s)")
    ax2.axhline(12.4, color="#5f6368", ls=":", lw=1.3, label="参考上限 12.4 rad/s")
    ax2.set_title("2. 腿关节峰值转速对比 (rad/s)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("时间 (s)")
    ax2.set_ylabel("峰值转速 (rad/s)")
    ax2.set_ylim(0, 16.0)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.8)

    # 3. Wheel Rim Gap
    ax3 = axes[1, 0]
    ax3.axvspan(new_ph["t_td"], new_ph["t_cushion"] + 0.35, color="#e6f4ea", alpha=0.6, label="落地缓冲关键区")
    ax3.plot(t_old, old_d["ww"], color=c_old, lw=1.7, ls="--", alpha=0.88, label=f"优化前 V4 轮距 (最小 {stats['old_wwL']:.0f} mm)")
    ax3.plot(t_new, new_d["ww"], color=c_new, lw=2.2, label=f"优化后 V4 轮距 (最小 {stats['new_wwL']:.0f} mm)")
    ax3.axhline(55.0, color="#137333", ls=":", lw=1.4, label="安全基准 55 mm")
    ax3.set_title("3. 同侧前后轮边缘间距对比 (mm)", fontsize=12, fontweight="bold")
    ax3.set_xlabel("时间 (s)")
    ax3.set_ylabel("轮缘最小间隙 (mm)")
    ax3.set_ylim(0, 620)
    ax3.grid(True, alpha=0.25)
    ax3.legend(loc="lower right", fontsize=8.6)

    # 4. Net Regen Power
    ax4 = axes[1, 1]
    ax4.plot(t_old, old_d["regen"], color=c_old, lw=1.7, ls="--", alpha=0.88, label="优化前 V4 净回充功率")
    ax4.plot(t_new, new_d["regen"], color=c_new, lw=2.2, label="优化后 V4 净回充功率")
    summary_box = (
        f"下蹲: {stats['old_cReg']:.0f} → {stats['new_cReg']:.0f} W\n"
        f"起跳/空中: {stats['old_aReg']:.0f} → {stats['new_aReg']:.0f} W\n"
        f"落地冲击: {stats['old_lReg']:.0f} → {stats['new_lReg']:.0f} W"
    )
    ax4.text(
        0.97, 0.56, summary_box, transform=ax4.transAxes, ha="right", va="center", fontsize=9.2, fontweight="bold",
        color="#174ea6", bbox=dict(boxstyle="round,pad=0.38", fc="white", ec=c_new, alpha=0.94),
    )
    ax4.set_title("4. 母线净回充功率对比 (W)", fontsize=12, fontweight="bold")
    ax4.set_xlabel("时间 (s)")
    ax4.set_ylabel("瞬时净回充功率 (W)")
    ax4.set_ylim(-50, max(2950.0, float(old_d["regen"].max()) * 1.12))
    ax4.grid(True, alpha=0.25)
    ax4.legend(loc="upper right", fontsize=8.8)

    # 5. Max Leg Joint Angle vs 3.14 rad Limit
    ax5 = axes[2, 0]
    ax5.plot(t_old, old_d["lq"], color=c_old, lw=1.7, ls="--", alpha=0.88, label=f"优化前 V4 最大腿角 ({stats['old_maxQ']:.2f} rad)")
    ax5.plot(t_new, new_d["lq"], color=c_new, lw=2.2, label=f"优化后 V4 最大腿角 ({stats['new_maxQ']:.2f} rad)")
    ax5.axhline(3.14, color=c_lim, ls="--", lw=1.8, label="保护阈值 3.14 rad")
    ax5.fill_between(t_new, 3.14, 3.40, color=c_lim, alpha=0.08)
    ax5.set_title("5. 最大腿关节绝对角对比 (rad)", fontsize=12, fontweight="bold")
    ax5.set_xlabel("时间 (s)")
    ax5.set_ylabel("最大绝对腿角 (rad)")
    ax5.set_ylim(0.8, 3.32)
    ax5.grid(True, alpha=0.25)
    ax5.legend(loc="lower right", fontsize=8.8)

    # 6. Leg & Wheel Torques
    ax6 = axes[2, 1]
    t1, = ax6.plot(t_new, new_d["ltau"], color=c_new, lw=2.1, label=f"V4 腿关节峰值 ({stats['new_legT']:.1f} Nm)")
    t2 = ax6.axhline(120.0, color=c_lim, ls="--", lw=1.5, label="腿关节 120 Nm 上限")
    ax6.set_title("6. V4 腿关节与轮端峰值力矩 (Nm)", fontsize=12, fontweight="bold")
    ax6.set_xlabel("时间 (s)")
    ax6.set_ylabel("腿关节峰值力矩 (Nm)", color=c_new)
    ax6.set_ylim(0, 155)
    ax6.grid(True, alpha=0.25)
    ax6r = ax6.twinx()
    t3, = ax6r.plot(t_new, new_d["wtau"], color="#8e24aa", lw=1.8, alpha=0.9, label=f"V4 轮端峰值 ({stats['new_whlT']:.2f} Nm)")
    t4 = ax6r.axhline(17.0, color="#6a1b9a", ls=":", lw=1.5, label="轮端 17 Nm 上限")
    ax6r.set_ylabel("轮端峰值力矩 (Nm)", color="#8e24aa")
    ax6r.set_ylim(0, 22.0)
    ax6.legend([t1, t2, t3, t4], [x.get_label() for x in (t1, t2, t3, t4)], loc="upper right", ncol=2, fontsize=8.3)

    fig.suptitle("优化前 V4 vs 优化后 V4 全流程闭环对比", fontsize=15.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for p in out_paths:
        fig.savefig(p, dpi=180)
        print(f"[PLOT] Saved {p} ({p.stat().st_size:,} B)")
    plt.close(fig)


def main():
    cand = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "v4_r1"
    plots_only = "--plots-only" in sys.argv
    old_pkg_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else (REPO_ROOT / "tmp_pkg_baseline")
    old_d = run_and_record(old_pkg_dir, render_video=False)
    new_d = run_and_record(REPO_ROOT / "backflip" / "deploy_packages" / "thunder_backflip_v4", render_video=not plots_only)
    old_ph = detect_phases(old_d)
    new_ph = detect_phases(new_d)
    print(f"[PHASES] V3={old_ph}\n[PHASES] V4={new_ph}")

    if not plots_only:
        save_video(new_d["frames"], ROOT / "thunder_backflip_v4_preview.mp4")
        save_keyframes(new_d["frames"], new_d["frame_times"], new_ph, ART_DIR / "thunder_backflip_v4_keyframes.png")
    save_timeseries_plot(
        old_d,
        new_d,
        old_ph,
        new_ph,
        [
            ROOT / "thunder_backflip_v4_timeseries.png",
            ART_DIR / "thunder_backflip_v4_timeseries.png",
        ],
    )

    eval_dir = REPO_ROOT / f"eval_sim2real_{cand}"
    shutil.copy2(eval_dir / "thunder_v5_backflip_sim2real_motor_curves.png", ART_DIR / "thunder_v5_backflip_v4_motor_curves.png")
    shutil.copy2(eval_dir / "thunder_v5_backflip_sim2real_dynamics.png", ART_DIR / "thunder_v5_backflip_v4_dynamics.png")
    print("V4_REPORT_ASSETS_RENDERED_OK")


if __name__ == "__main__":
    main()
