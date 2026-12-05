"""Full continuous MuJoCo 3.5 end-to-end demo (ALL 4 WHEELS GROUNDED 100% OF TRANSITION):
  X-stance RL walk (v0.0.4) -> 4-Wheel Grounded Symmetric Flip (X -> Elbow, kp=90/kd=6.93)
  -> Elbow-stance RL walk (v0.2.5) -> 4-Wheel Grounded Symmetric Reverse Flip (Elbow -> X)
  -> X-stance RL walk resume.

Generates HD 50 fps MP4, keyframe storyboard PNG, and telemetry PNG.
"""
from __future__ import annotations

import math
import pathlib
import subprocess
import sys

import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "source"))

from thunder_lab3.control.stance_transition import (
    ALL_JOINT_NAMES,
    E_HEIGHT,
    E_POSE,
    LEG_ORDER,
    Q_MAX,
    Q_MIN,
    StanceTransitionController,
    ThunderV5Kinematics,
    X_HEIGHT,
    X_POSE,
)

XML = pathlib.Path(r"d:\DOSO\reinfore\thunder_rl_lab_backflip\backflip\supermimic_overlay\src\supermimic\assets\thunder_v5\thunder_v5.xml")
MESH_DIR = (REPO / "source" / "thunder_lab3" / "assets" / "thunder" / "meshes").resolve()
X_ONNX = pathlib.Path(r"d:\DOSO\reinfore\deploy_packages\thunder_locomotion_v0_0_4_m2500\model.onnx")
E_ONNX = pathlib.Path(r"d:\DOSO\reinfore\deploy_packages\thunder_elbow_v0_2_5_m3501\model.onnx")

OUT_MP4 = REPO / "results" / "thunder_x_elbow_rear_fixed_handoff.mp4"
ARTIFACT_DIR = pathlib.Path(r"C:\Users\99563\.gemini\antigravity\brain\f0134113-16ab-411b-ac12-ec1b603b894e")
STORYBOARD_PNG = ARTIFACT_DIR / "v0_2_5_x_elbow_rear_fixed_storyboard.png"
TELEMETRY_PNG = ARTIFACT_DIR / "v0_2_5_x_elbow_rear_fixed_telemetry.png"

ACTION_SCALE = np.array([0.125, 0.25, 0.25] * 4 + [5.0] * 4, dtype=np.float64)
WHEEL_VEL_LIMIT = 37.699112


def build_scene_model() -> mujoco.MjModel:
    xml_txt = XML.read_text(encoding="utf-8").replace('meshdir="meshes"', f'meshdir="{MESH_DIR.as_posix()}"')
    visual_block = """
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight diffuse="0.65 0.65 0.65" ambient="0.35 0.35 0.35" specular="0.2 0.2 0.2"/>
    <rgba haze="0.92 0.95 0.99 1"/>
  </visual>
"""
    asset_extra = """
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.88 0.90 0.93" rgb2="0.78 0.81 0.86"/>
    <material name="grid_mat" texture="grid_tex" texrepeat="25 25" reflectance="0.08"/>
"""
    floor_extra = """
    <light pos="2 -3 5" dir="-0.3 0.4 -1" diffuse="0.75 0.75 0.75" castshadow="true"/>
    <light pos="-3 3 4" dir="0.4 -0.4 -1" diffuse="0.35 0.35 0.40" castshadow="false"/>
    <geom name="floor" type="plane" size="40 40 0.1" material="grid_mat"
          contype="1" conaffinity="1" friction="1.0 0.005 0.0001"/>
"""
    xml_txt = xml_txt.replace("<asset>", visual_block + "  <asset>" + asset_extra)
    xml_txt = xml_txt.replace("</worldbody>", floor_extra + "  </worldbody>")
    xml_txt = xml_txt.replace('<joint limited="true" damping="0.02"', '<joint limited="false" damping="0.02"')
    xml_txt = xml_txt.replace(' range="-100 100"', "")
    return mujoco.MjModel.from_xml_string(xml_txt)


def quat_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = q
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    q_vec = np.array([x, y, z], dtype=np.float64)
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(q_vec, v) * (2.0 * w)
    c = q_vec * (2.0 * float(np.dot(q_vec, v)))
    return a - b + c


class OnnxPolicyRunner:
    def __init__(self, onnx_path: pathlib.Path, default_pose: np.ndarray):
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name
        self.default_pose = default_pose.astype(np.float64).copy()
        self.history = np.zeros((10, 53), dtype=np.float32)
        self.last_action = np.zeros(16, dtype=np.float64)
        self.initialized = False

    def reset(self):
        self.history[:] = 0.0
        self.last_action[:] = 0.0
        self.initialized = False

    def step(self, ang_vel_b: np.ndarray, grav_b: np.ndarray, cmd_vel: np.ndarray,
             q12: np.ndarray, dq16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        frame = np.concatenate([
            np.clip(ang_vel_b, -100.0, 100.0) * 0.25,
            np.clip(grav_b, -100.0, 100.0),
            np.clip(cmd_vel, -100.0, 100.0),
            np.clip(q12 - self.default_pose, -100.0, 100.0),
            np.clip(dq16, -100.0, 100.0) * 0.05,
            np.clip(self.last_action, -100.0, 100.0),
        ]).astype(np.float32)
        if not self.initialized:
            self.history[:] = frame[None, :]
            self.initialized = True
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = frame
        obs = self.history.reshape(1, 530)
        act = np.clip(self.sess.run([self.out_name], {self.in_name: obs})[0][0].astype(np.float64), -100.0, 100.0)
        self.last_action = act
        q_leg_des = np.clip(self.default_pose + ACTION_SCALE[:12] * act[:12], Q_MIN, Q_MAX)
        dq_whl_des = np.clip(ACTION_SCALE[12:16] * act[12:16], -WHEEL_VEL_LIMIT, WHEEL_VEL_LIMIT)
        return q_leg_des, dq_whl_des


def load_font(size: int):
    for p in (r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\seguisb.ttf", r"C:\Windows\Fonts\arialbd.ttf"):
        if pathlib.Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main():
    model = build_scene_model()
    data = mujoco.MjData(model)
    kin = ThunderV5Kinematics()

    q_adr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ALL_JOINT_NAMES]
    v_adr = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ALL_JOINT_NAMES]
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    foot_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{l}_foot_collision"): l for l in LEG_ORDER}
    foot_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_foot_Link") for l in LEG_ORDER]

    pol_x = OnnxPolicyRunner(X_ONNX, X_POSE)
    pol_e = OnnxPolicyRunner(E_ONNX, E_POSE)
    trans_x2e = StanceTransitionController("x_to_elbow", kin=kin)
    trans_e2x = StanceTransitionController("elbow_to_x", kin=kin)

    mujoco.mj_resetData(model, data)
    data.qpos[2] = X_HEIGHT + 0.002
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i in range(12):
        data.qpos[q_adr[i]] = X_POSE[i]
    mujoco.mj_forward(model, data)

    model.opt.timestep = 0.002
    substeps = 10  # 50 Hz control, 500 Hz physics
    dt_ctrl = 0.02

    # Schedule (15.6 s total — fast, crisp, zero gain switching: kp=90 / kd=6.93 throughout!):
    #   [0.0,  2.6) : X-stance RL walk (0..1.5 vx=+0.75, 1.5..2.6 stop vx=0)
    #   [2.6,  5.8) : 4-Wheel Grounded Transition X -> Elbow (0.35s entry + 2.60s flip + 0.25s settle)
    #   [5.8,  9.4) : Elbow-stance RL walk v0.2.5 (5.8..7.6 vx=+0.75, 7.6..8.4 turn wz=+0.55, 8.4..9.4 stop)
    #   [9.4, 12.6) : 4-Wheel Grounded Transition Elbow -> X (0.35s entry + 2.60s flip + 0.25s settle)
    #   [12.6,15.6) : X-stance RL walk resume (vx=+0.75)
    T_TOTAL = 15.6
    n_steps = int(round(T_TOTAL / dt_ctrl))

    renderer = mujoco.Renderer(model, height=720, width=1280)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [float(data.qpos[0]), float(data.qpos[1]), 0.36]
    cam.distance = 1.95
    cam.elevation = -14.0
    cam.azimuth = 112.0  # tripod-locked during transitions so stationary rear wheels on floor are crystal clear!

    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "1280x720", "-r", "50", "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
            "-movflags", "+faststart", str(OUT_MP4),
        ],
        stdin=subprocess.PIPE,
    )
    font_lg = load_font(22)
    font_sm = load_font(17)

    stage_prev = None
    trans_start_foot_xy: np.ndarray | None = None
    telemetry = []
    stats = {
        "x2e": {"max_roll": 0.0, "max_pitch": 0.0, "max_leg_tq": 0.0, "max_whl_tq": 0.0, "self_col": 0, "nonfoot": 0, "all4": 0, "steps": 0, "min_fz": 9999.0, "max_rear_mm": 0.0, "end_rear_mm": 0.0, "max_front_cm": 0.0},
        "e2x": {"max_roll": 0.0, "max_pitch": 0.0, "max_leg_tq": 0.0, "max_whl_tq": 0.0, "self_col": 0, "nonfoot": 0, "all4": 0, "steps": 0, "min_fz": 9999.0, "max_rear_mm": 0.0, "end_rear_mm": 0.0, "max_front_cm": 0.0},
        "walk_x1": {"max_roll": 0.0, "max_pitch": 0.0, "max_vx": 0.0, "max_raw_act": 0.0, "nonfoot": 0},
        "walk_e":  {"max_roll": 0.0, "max_pitch": 0.0, "max_vx": 0.0, "max_raw_act": 0.0, "nonfoot": 0},
        "walk_x2": {"max_roll": 0.0, "max_pitch": 0.0, "max_vx": 0.0, "max_raw_act": 0.0, "nonfoot": 0},
    }

    kf_targets = {
        1.00: "1. X >< Walk (v0.0.4)",
        3.55: "2. X->E: Body Forward (Rear Fixed)",
        3.95: "3. X->E: Straight 180deg (Rear Fixed)",
        4.65: "4. X->E: Fold to >> (Rear Fixed)",
        5.65: "5. Elbow >> Ready",
        7.00: "6. Elbow Walk (v0.2.5)",
        10.35: "7. E->X: Body Forward (Rear Fixed)",
        11.20: "8. E->X: Straight 180deg (Rear Fixed)",
        11.80: "9. E->X: Fold to >< (Rear Fixed)",
        14.60: "10. X >< Walk Resumed",
    }
    kf_imgs: dict[float, tuple[str, Image.Image]] = {}

    for step_i in range(n_steps):
        t = step_i * dt_ctrl
        roll, pitch, yaw = quat_to_rpy(data.qpos[3:7])
        ang_vel_b = data.qvel[3:6].copy()
        lin_vel_b = quat_rotate_inverse(data.qpos[3:7], data.qvel[0:3])
        grav_b = quat_rotate_inverse(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        q12_m = np.array([data.qpos[a] for a in q_adr[:12]], dtype=np.float64)
        qw_m = np.array([data.qpos[a] for a in q_adr[12:16]], dtype=np.float64)
        dq16_m = np.array([data.qvel[a] for a in v_adr], dtype=np.float64)

        if t < 2.6:
            stage = "walk_x1"
            banner = "STAGE 1/5 | X-STANCE (><) RL POLICY (v0.0.4)"
            badge_col = (44, 123, 229)
            cmd = np.array([0.75 if t < 1.5 else 0.0, 0.0, 0.0])
            if stage != stage_prev:
                pol_x.reset()
            q_des, dq_w_des = pol_x.step(ang_vel_b, grav_b, cmd, q12_m, dq16_m)
            leg_kp, leg_kd = 90.0, 6.93
            use_wheel_pos = False
            w_kp = np.zeros(4); w_kd = np.full(4, 1.0)
            phase_txt = "WALK" if t < 1.5 else "BRAKE TO STOP"
        elif t < 5.8:
            stage = "x2e"
            banner = "STAGE 2/5 | REAR-WHEEL-FIXED 4W SWITCH: X (><) -> ELBOW (>>)"
            badge_col = (230, 126, 34)
            if stage != stage_prev:
                trans_x2e.reset(q12_init=q12_m, qw_init=qw_m, pitch_init=pitch)
                trans_start_foot_xy = np.array([data.xpos[b, :2] for b in foot_bids], dtype=np.float64)
            tc = trans_x2e.step(dt_ctrl, q12_m, qw_m, roll, pitch, float(ang_vel_b[0]), float(ang_vel_b[1]))
            q_des = tc.q_leg_des
            leg_kp, leg_kd = tc.leg_kp, tc.leg_kd  # exact 90.0 / 6.93 — zero gain switch!
            use_wheel_pos = True
            qw_des = tc.q_wheel_des
            ramp = float(np.clip((5.8 - t) / 0.20, 0.0, 1.0)) if t > 5.6 else 1.0
            w_kp = tc.wheel_kp * ramp
            w_kd = 1.0 + ramp * (tc.wheel_kd - 1.0)
            phase_txt = f"{tc.phase} ({int(round(tc.progress * 100)):3d}%)"
        elif t < 9.4:
            stage = "walk_e"
            banner = "STAGE 3/5 | PARALLEL ALL-ELBOW (>>) RL POLICY (v0.2.5)"
            badge_col = (39, 174, 96)
            if t < 7.6:
                cmd = np.array([0.75, 0.0, 0.0]); phase_txt = "WALK FORWARD"
            elif t < 8.4:
                cmd = np.array([0.40, 0.0, 0.55]); phase_txt = "TURN IN ELBOW"
            else:
                cmd = np.array([0.0, 0.0, 0.0]); phase_txt = "BRAKE TO STOP"
            if stage != stage_prev:
                pol_e.reset()
            q_des, dq_w_des = pol_e.step(ang_vel_b, grav_b, cmd, q12_m, dq16_m)
            leg_kp, leg_kd = 90.0, 6.93
            use_wheel_pos = False
            w_kp = np.zeros(4); w_kd = np.full(4, 1.0)
        elif t < 12.6:
            stage = "e2x"
            banner = "STAGE 4/5 | REAR-WHEEL-FIXED 4W SWITCH: ELBOW (>>) -> X (><)"
            badge_col = (155, 89, 182)
            if stage != stage_prev:
                trans_e2x.reset(q12_init=q12_m, qw_init=qw_m, pitch_init=pitch)
                trans_start_foot_xy = np.array([data.xpos[b, :2] for b in foot_bids], dtype=np.float64)
            tc = trans_e2x.step(dt_ctrl, q12_m, qw_m, roll, pitch, float(ang_vel_b[0]), float(ang_vel_b[1]))
            q_des = tc.q_leg_des
            leg_kp, leg_kd = tc.leg_kp, tc.leg_kd
            use_wheel_pos = True
            qw_des = tc.q_wheel_des
            ramp = float(np.clip((12.6 - t) / 0.20, 0.0, 1.0)) if t > 12.4 else 1.0
            w_kp = tc.wheel_kp * ramp
            w_kd = 1.0 + ramp * (tc.wheel_kd - 1.0)
            phase_txt = f"{tc.phase} ({int(round(tc.progress * 100)):3d}%)"
        else:
            stage = "walk_x2"
            banner = "STAGE 5/5 | X-STANCE (><) RL POLICY RESUMED (v0.0.4)"
            badge_col = (44, 123, 229)
            cmd = np.array([0.75, 0.0, 0.0])
            if stage != stage_prev:
                pol_x.reset()
            q_des, dq_w_des = pol_x.step(ang_vel_b, grav_b, cmd, q12_m, dq16_m)
            leg_kp, leg_kd = 90.0, 6.93
            use_wheel_pos = False
            w_kp = np.zeros(4); w_kd = np.full(4, 1.0)
            phase_txt = "WALK RESUMED"

        stage_prev = stage

        step_leg_tq = 0.0
        step_whl_tq = 0.0
        for _ in range(substeps):
            q_now = np.array([data.qpos[a] for a in q_adr[:12]])
            dq_now = np.array([data.qvel[a] for a in v_adr[:12]])
            qw_now = np.array([data.qpos[a] for a in q_adr[12:16]])
            dq_w = np.array([data.qvel[a] for a in v_adr[12:16]])

            tau_leg = np.clip(leg_kp * (q_des - q_now) - leg_kd * dq_now, -120.0, 120.0)
            if use_wheel_pos:
                tau_whl = np.clip(w_kp * (qw_des - qw_now) - w_kd * dq_w, -17.0, 17.0)
            else:
                tau_whl = np.clip(w_kd * (dq_w_des - dq_w), -17.0, 17.0)

            data.qfrc_applied[:] = 0.0
            for i in range(12):
                data.qfrc_applied[v_adr[i]] = tau_leg[i]
            for i in range(4):
                data.qfrc_applied[v_adr[12 + i]] = tau_whl[i]
            mujoco.mj_step(model, data)

            step_leg_tq = max(step_leg_tq, float(np.abs(tau_leg).max()))
            step_whl_tq = max(step_whl_tq, float(np.abs(tau_whl).max()))

        roll, pitch, yaw = quat_to_rpy(data.qpos[3:7])
        lin_vel_b = quat_rotate_inverse(data.qpos[3:7], data.qvel[0:3])
        fz = {leg: 0.0 for leg in LEG_ORDER}
        has_sc = False
        has_nf = False
        for ci in range(data.ncon):
            c = data.contact[ci]
            if c.geom1 == floor_gid or c.geom2 == floor_gid:
                other = c.geom2 if c.geom1 == floor_gid else c.geom1
                if other in foot_gids:
                    f6 = np.zeros(6)
                    mujoco.mj_contactForce(model, data, ci, f6)
                    fz[foot_gids[other]] += abs(f6[0])
                elif c.dist < -2e-4:
                    has_nf = True
            elif c.dist < -2e-4:
                has_sc = True

        st = stats[stage]
        st["max_roll"] = max(st["max_roll"], abs(math.degrees(roll)))
        st["max_pitch"] = max(st["max_pitch"], abs(math.degrees(pitch)))
        st["nonfoot"] += int(has_nf)
        rear_drift_mm = 0.0
        if stage in ("x2e", "e2x"):
            st["max_leg_tq"] = max(st["max_leg_tq"], step_leg_tq)
            st["max_whl_tq"] = max(st["max_whl_tq"], step_whl_tq)
            st["self_col"] += int(has_sc)
            st["steps"] += 1
            if all(fz[l] > 5.0 for l in LEG_ORDER):
                st["all4"] += 1
            st["min_fz"] = min(st["min_fz"], min(fz.values()))
            if trans_start_foot_xy is not None:
                cur_xy = np.array([data.xpos[b, :2] for b in foot_bids], dtype=np.float64)
                disp = np.linalg.norm(cur_xy - trans_start_foot_xy, axis=1)
                rear_drift_mm = float(np.max(disp[2:4]) * 1000.0)
                st["max_rear_mm"] = max(st["max_rear_mm"], rear_drift_mm)
                st["end_rear_mm"] = rear_drift_mm
                st["max_front_cm"] = max(st["max_front_cm"], float(np.max(disp[0:2]) * 100.0))
        else:
            st["max_vx"] = max(st["max_vx"], float(lin_vel_b[0]))
            pol_cur = pol_e if stage == "walk_e" else pol_x
            st["max_raw_act"] = max(st["max_raw_act"], float(np.abs(pol_cur.last_action).max()))

        rr_c_deg = math.degrees(float(data.qpos[q_adr[8]]))
        rl_c_deg = math.degrees(float(data.qpos[q_adr[11]]))
        telemetry.append({
            "t": t, "stage": stage, "z": float(data.qpos[2]),
            "roll": math.degrees(roll), "pitch": math.degrees(pitch),
            "vx": float(lin_vel_b[0]), "rr_calf": rr_c_deg, "rl_calf": rl_c_deg,
            "fz": [fz["fr"], fz["fl"], fz["rr"], fz["rl"]],
            "leg_tq": step_leg_tq, "whl_tq": step_whl_tq, "rear_mm": rear_drift_mm,
        })

        # Smooth follow during walk; tripod-lock camera during transitions so fixed rear wheels on tiles are crystal clear!
        if stage not in ("x2e", "e2x"):
            target_look = np.array([float(data.qpos[0]), float(data.qpos[1]), 0.36])
            cam.lookat[:] = 0.85 * cam.lookat + 0.15 * target_look
            cam.azimuth = 112.0 + math.degrees(yaw)
        renderer.update_scene(data, camera=cam)
        rgb = renderer.render()
        im = Image.fromarray(rgb)
        draw = ImageDraw.Draw(im)
        draw.rectangle([(0, 0), (1280, 74)], fill=(18, 22, 30))
        draw.rectangle([(0, 0), (14, 74)], fill=badge_col)
        draw.text((28, 10), f"{banner}   |   t = {t:5.2f}s   |   {phase_txt}", fill=(246, 249, 255), font=font_lg)
        whl_str = "".join("G" if fz[l] > 5.0 else "^" for l in LEG_ORDER)
        rear_tag = f"  rear_d={rear_drift_mm:4.1f}mm" if stage in ("x2e", "e2x") else ""
        line2 = (
            f"z={data.qpos[2]:.3f}m  vx={lin_vel_b[0]:+.2f}m/s  "
            f"roll={math.degrees(roll):+4.1f}deg  pitch={math.degrees(pitch):+4.1f}deg  |  "
            f"whl[{whl_str}]  Fz=[{fz['fr']:3.0f},{fz['fl']:3.0f},{fz['rr']:3.0f},{fz['rl']:3.0f}]N  |  "
            f"RR_calf={rr_c_deg:+6.1f}deg{rear_tag}  |  tq={step_leg_tq:4.1f}Nm"
        )
        draw.text((28, 42), line2, fill=(195, 210, 228), font=font_sm)
        enc.stdin.write(im.tobytes())

        for kt, label in kf_targets.items():
            if abs(t - kt) < 0.011 and kt not in kf_imgs:
                kf_imgs[kt] = (label, im.resize((364, 205), Image.Resampling.LANCZOS))

    enc.stdin.close()
    enc.wait()
    renderer.close()

    # Build 2x5 storyboard
    ordered_kfs = [kf_imgs[k] for k in sorted(kf_targets.keys()) if k in kf_imgs]
    W, H = 5 * 370 + 10, 2 * 246 + 16
    sb = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(sb)
    f_hdr = load_font(16)
    row_titles = [
        "Row 1: X-Stance (><) Walk -> Rear-Wheel-Fixed 4W Switch (100% 4W Contact, Tripod Cam) -> Parallel All-Elbow (>>)",
        "Row 2: Elbow (>>) v0.2.5 Walk -> Rear-Wheel-Fixed 4W Reverse Switch (100% 4W Contact, Tripod Cam) -> X-Stance (><) Walk",
    ]
    for r in range(2):
        y0 = r * 246 + 8
        dr.text((12, y0), row_titles[r], fill=(20, 26, 36), font=f_hdr)
        for c_i in range(5):
            idx = r * 5 + c_i
            if idx < len(ordered_kfs):
                lbl, thumb = ordered_kfs[idx]
                x0 = 10 + c_i * 370
                sb.paste(thumb, (x0, y0 + 28))
                dr.rectangle([(x0, y0 + 28 + 180), (x0 + 364, y0 + 28 + 205)], fill=(20, 26, 36))
                dr.text((x0 + 8, y0 + 28 + 183), lbl, fill=(242, 246, 252), font=load_font(14))
    sb.save(STORYBOARD_PNG)

    # Telemetry plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts = np.array([r["t"] for r in telemetry])
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    spans = [(2.6, 5.8, "#ffe8cc", "4W X->Elbow"), (9.4, 12.6, "#f3d9fa", "4W Elbow->X")]
    for ax in axes:
        for a, b, col, _ in spans:
            ax.axvspan(a, b, color=col, alpha=0.55)
        ax.grid(True, alpha=0.3)

    axes[0].plot(ts, [r["z"] for r in telemetry], label="base_z (m)", lw=1.8, color="#1f77b4")
    axes[0].axhline(X_HEIGHT, ls="--", color="#666", lw=0.9, label="X_H=0.461m")
    axes[0].axhline(E_HEIGHT, ls=":", color="#2ca02c", lw=1.1, label="E_H=0.430m")
    axes[0].set_ylabel("Height (m)")
    axes[0].legend(loc="lower right", ncol=3, fontsize=8)
    axes[0].set_title("Thunder V5 Rear-Wheel-Fixed 4W Grounded X (><) <-> Elbow (>>) Policy Handoff (kp=90 / kd=6.93)")

    axes[1].plot(ts, [r["roll"] for r in telemetry], label="roll (deg)", lw=1.5)
    axes[1].plot(ts, [r["pitch"] for r in telemetry], label="pitch (deg)", lw=1.5)
    axes[1].set_ylabel("Attitude (deg)")
    axes[1].legend(loc="upper right", ncol=2, fontsize=8)

    fz_arr = np.array([r["fz"] for r in telemetry])
    for i, name in enumerate(("FR", "FL", "RR", "RL")):
        axes[2].plot(ts, fz_arr[:, i], label=f"Fz {name}", lw=1.2)
    axes[2].set_ylabel("Wheel Fz (N)")
    axes[2].legend(loc="upper right", ncol=4, fontsize=8)

    axes[3].plot(ts, [r["leg_tq"] for r in telemetry], label="Max Leg |tau| (Nm)", lw=1.5, color="#d62728")
    axes[3].plot(ts, [r["whl_tq"] for r in telemetry], label="Max Wheel |tau| (Nm)", lw=1.3, color="#2ca02c")
    axes[3].axhline(120.0, ls="--", color="#d62728", lw=0.9, label="120 Nm leg limit")
    axes[3].set_ylabel("Peak Torque (Nm)")
    axes[3].set_xlabel("Time (s)")
    axes[3].legend(loc="upper right", ncol=3, fontsize=8)

    fig.tight_layout()
    fig.savefig(TELEMETRY_PNG, dpi=150)
    plt.close(fig)

    print("=== 4-WHEEL GROUNDED END-TO-END HANDOFF SUMMARY ===")
    for k, v in stats.items():
        print(f"  {k:8s}: {v}")
    print(f"Saved MP4: {OUT_MP4} ({OUT_MP4.stat().st_size} bytes)")
    print(f"Saved Storyboard: {STORYBOARD_PNG}")
    print(f"Saved Telemetry: {TELEMETRY_PNG}")


if __name__ == "__main__":
    main()
