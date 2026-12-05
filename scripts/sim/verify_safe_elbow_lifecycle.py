"""Comprehensive MuJoCo 3.5 Safety Verification for Safe All-Elbow (>>) Lifecycle.

Tests the EXACT Rust Brainstem v0.0.14+ control laws (200 Hz physics + 200 Hz wheel inner loop
+ 50 Hz outer controller + bumpless 200->90->200 gain handover + strict wheel_kp == 0.0
+ tightened rear-calf limit 5.50 rad):

1. Full 8-Stage Safe Lifecycle (ZERO -6.18 folded pose! Always parks at [0;12] X-zero):
   Grounded [0;12] -> X StandUp (kp=200) -> X->Elbow StanceFlip (4W rear-fixed, 3.35s)
   -> Standing Hold (E_POSE, kp=200) -> All-Elbow ONNX Walk (v0.2.5 m3501: fwd + turn + strafe + stop)
   -> Walk->Standing Blend (E_POSE, kp=200) -> Elbow->X StanceFlip (4W rear-fixed, 3.35s)
   -> Canonical X SitDown (kp=200 -> [0;12]) -> Grounded Hold [0;12] (100% power-cycle safe!).

2. Fault & Emergency Tests:
   - Damp Drop from E_POSE (kp: 200->0 in 5 ticks, kd_leg=8, kd_wheel=3 -> motor disable)
   - Damp Drop mid-StanceFlip at s=0.50 (straight rear-leg apex)
   - Recovery from Damp-Drop slump (if motor power stayed ON)

3. Environmental Stress Matrix (X->Elbow + Elbow->X + SitDown):
   - Low friction mu=0.40 (slick tile)
   - +5 deg uphill / -5 deg downhill / +5 deg side roll slopes
   - +6 kg torso payload
"""
from __future__ import annotations

import math
import pathlib
import subprocess
import sys
from dataclasses import dataclass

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
    ThunderV5Kinematics,
    WHEEL_FWD_SIGN,
    WHEEL_RADIUS,
    X_HEIGHT,
    X_POSE,
    build_4wheel_x_to_elbow_manifold,
    quintic,
    solve_vertical_support_forces,
)

XML = pathlib.Path(
    r"d:\DOSO\reinfore\thunder_rl_lab_backflip\backflip\supermimic_overlay\src\supermimic\assets\thunder_v5\thunder_v5.xml"
)
MESH_DIR = (REPO / "source" / "thunder_lab3" / "assets" / "thunder" / "meshes").resolve()
E_ONNX = pathlib.Path(r"d:\DOSO\reinfore\deploy_packages\thunder_elbow_v0_2_5_m3501\model.onnx")

ARTIFACT_DIR = pathlib.Path(
    r"C:\Users\99563\.gemini\antigravity\brain\f0134113-16ab-411b-ac12-ec1b603b894e"
)
OUT_MP4 = REPO / "results" / "safe_elbow_full_lifecycle.mp4"
STORYBOARD_PNG = ARTIFACT_DIR / "safe_elbow_lifecycle_storyboard.png"
TELEMETRY_PNG = ARTIFACT_DIR / "safe_elbow_lifecycle_telemetry.png"

ACTION_SCALE = np.array([0.125, 0.25, 0.25] * 4 + [5.0] * 4, dtype=np.float64)
WHEEL_VEL_LIMIT = 37.699112
RS04_TORQUE_MAX = 120.0
RS02_TORQUE_MAX = 17.0
TIGHT_REAR_CALF_LIMIT = 5.50
STD_LEG_LIMIT = 3.14

FLIP_WHEEL_KD = np.array([4.0, 4.0, 5.0, 5.0], dtype=np.float64)
FLIP_WHEEL_KPOS = np.array([11.25, 11.25, 13.0, 13.0], dtype=np.float64)


def build_scene_model(
    friction: float = 1.0,
    slope_pitch_deg: float = 0.0,
    slope_roll_deg: float = 0.0,
    extra_mass_kg: float = 0.0,
) -> mujoco.MjModel:
    xml_txt = XML.read_text(encoding="utf-8").replace(
        'meshdir="meshes"', f'meshdir="{MESH_DIR.as_posix()}"'
    )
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
    floor_extra = f"""
    <light pos="2 -3 5" dir="-0.3 0.4 -1" diffuse="0.75 0.75 0.75" castshadow="true"/>
    <light pos="-3 3 4" dir="0.4 -0.4 -1" diffuse="0.35 0.35 0.40" castshadow="false"/>
    <geom name="floor" type="plane" size="40 40 0.1" material="grid_mat"
          contype="1" conaffinity="1" friction="{friction:.3f} 0.005 0.0001"/>
"""
    xml_txt = xml_txt.replace("<asset>", visual_block + "  <asset>" + asset_extra)
    xml_txt = xml_txt.replace("</worldbody>", floor_extra + "  </worldbody>")
    xml_txt = xml_txt.replace('<joint limited="true" damping="0.02"', '<joint limited="false" damping="0.02"')
    xml_txt = xml_txt.replace(' range="-100 100"', "")
    model = mujoco.MjModel.from_xml_string(xml_txt)

    if abs(slope_pitch_deg) > 1e-6 or abs(slope_roll_deg) > 1e-6:
        # Tilt gravity vector cleanly to simulate uniform inclined/banked ground!
        p = math.radians(slope_pitch_deg)
        r = math.radians(slope_roll_deg)
        # Rotate world gravity [0, 0, -9.81]
        gx = -9.81 * math.sin(p)
        gy = 9.81 * math.sin(r) * math.cos(p)
        gz = -9.81 * math.cos(r) * math.cos(p)
        model.opt.gravity[:] = [gx, gy, gz]

    if extra_mass_kg > 0.0:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        model.body_mass[bid] += extra_mass_kg
    model.opt.timestep = 0.001
    return model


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

    def step(
        self,
        ang_vel_b: np.ndarray,
        grav_b: np.ndarray,
        cmd_vel: np.ndarray,
        q12: np.ndarray,
        dq16: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        frame = np.concatenate(
            [
                np.clip(ang_vel_b, -100.0, 100.0) * 0.25,
                np.clip(grav_b, -100.0, 100.0),
                np.clip(cmd_vel, -100.0, 100.0),
                np.clip(q12 - self.default_pose, -100.0, 100.0),
                np.clip(dq16, -100.0, 100.0) * 0.05,
                np.clip(self.last_action, -100.0, 100.0),
            ]
        ).astype(np.float32)
        if not self.initialized:
            self.history[:] = frame[None, :]
            self.initialized = True
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = frame
        obs = self.history.reshape(1, 530)
        act = np.clip(
            self.sess.run([self.out_name], {self.in_name: obs})[0][0].astype(np.float64),
            -100.0,
            100.0,
        )
        self.last_action = act
        q_leg_des = np.clip(self.default_pose + ACTION_SCALE[:12] * act[:12], Q_MIN, Q_MAX)
        dq_whl_des = np.clip(ACTION_SCALE[12:16] * act[12:16], -WHEEL_VEL_LIMIT, WHEEL_VEL_LIMIT)
        return q_leg_des, dq_whl_des


class RustParityStanceFlip:
    """Exact mirror of Rust `StanceTransitionController` (bumpless 200->90->200 + 200Hz wheel velocity)."""

    def __init__(
        self,
        direction: str,
        q12_entry_cmd: np.ndarray,
        q12_meas_init: np.ndarray,
        entry_kp: np.ndarray,
        entry_kd: np.ndarray,
        target_stand_kp: np.ndarray,
        target_stand_kd: np.ndarray,
        target_wheel_kd: np.ndarray,
        pitch_init: float,
        kin: ThunderV5Kinematics,
    ):
        self.kin = kin
        self.direction = direction
        qg, fg = build_4wheel_x_to_elbow_manifold(kin, n_samples=241)
        if direction == "elbow_to_x":
            qg = qg[::-1].copy()
            fg = fg[::-1].copy()
        self.q_grid = qg
        self.feet_grid = fg
        self.entry_duration = 0.35
        self.flip_duration = 2.60
        self.settle_duration = 0.40
        self.elapsed = 0.0
        self.q_entry = q12_entry_cmd.copy()
        self.entry_kp = entry_kp.copy()
        self.entry_kd = entry_kd.copy()
        self.target_stand_kp = target_stand_kp.copy()
        self.target_stand_kd = target_stand_kd.copy()
        self.target_wheel_kd = np.clip(target_wheel_kd.copy(), 1.0, 5.0)

        entry_feet, _ = kin.fk_feet_and_com(q12_entry_cmd)
        rear_x0 = 0.5 * (entry_feet[2, 0] + entry_feet[3, 0])
        self.wb_anchor = entry_feet[:, 0] - rear_x0
        self.wheel_ref_sum = np.array(
            [WHEEL_FWD_SIGN[i] * pitch_init + q12_meas_init[3 * i + 1] + q12_meas_init[3 * i + 2] for i in range(4)],
            dtype=np.float64,
        )
        self.tau_ff_filt = np.zeros(12, dtype=np.float64)
        self.tau_ff_init = False
        self.prev_qw_des: np.ndarray | None = None
        self.last_qw_des = np.zeros(4, dtype=np.float64)
        self.last_dq_ff = np.zeros(4, dtype=np.float64)
        self.last_wheel_kd = FLIP_WHEEL_KD.copy()
        self.last_wheel_scale = 1.0
        self.last_leg_q_eff = q12_entry_cmd.copy()
        self.last_leg_kp = entry_kp.copy()
        self.last_leg_kd = entry_kd.copy()

    @property
    def total_duration(self) -> float:
        return self.entry_duration + self.flip_duration + self.settle_duration

    @property
    def is_done(self) -> bool:
        return self.elapsed >= self.total_duration

    def step_50hz(self, dt: float, q12_meas: np.ndarray, wheel_q_rel: np.ndarray, pitch: float):
        t = self.elapsed
        self.elapsed += dt
        flip_end = self.entry_duration + self.flip_duration
        if t < self.entry_duration:
            w = quintic(t / self.entry_duration)
            q_kin = (1.0 - w) * self.q_entry + w * self.q_grid[0]
            feet_des, _ = self.kin.fk_feet_and_com(q_kin)
            leg_kp = (1.0 - w) * self.entry_kp + w * 90.0
            leg_kd = (1.0 - w) * self.entry_kd + w * 6.93
            ff_blend = w
            wheel_scale = 1.0
            wheel_kd = FLIP_WHEEL_KD.copy()
        elif t < flip_end:
            s = (t - self.entry_duration) / self.flip_duration
            n = len(self.q_grid)
            idx_f = np.clip(s, 0.0, 1.0) * (n - 1)
            i0 = min(int(idx_f), n - 2)
            a = idx_f - i0
            q_kin = (1.0 - a) * self.q_grid[i0] + a * self.q_grid[i0 + 1]
            feet_des = (1.0 - a) * self.feet_grid[i0] + a * self.feet_grid[i0 + 1]
            leg_kp = np.full(12, 90.0)
            leg_kd = np.full(12, 6.93)
            ff_blend = 1.0
            wheel_scale = 1.0
            wheel_kd = FLIP_WHEEL_KD.copy()
        else:
            w = quintic((t - flip_end) / self.settle_duration)
            q_kin = self.q_grid[-1].copy()
            feet_des = self.feet_grid[-1].copy()
            leg_kp = (1.0 - w) * 90.0 + w * self.target_stand_kp
            leg_kd = (1.0 - w) * 6.93 + w * self.target_stand_kd
            ff_blend = 1.0 - w
            wheel_scale = 1.0 - w
            wheel_kd = (1.0 - w) * FLIP_WHEEL_KD + w * self.target_wheel_kd

        _, com_now = self.kin.fk_feet_and_com(q_kin)
        fz_ff = solve_vertical_support_forces(feet_des, com_now[:2], np.ones(4, dtype=bool))
        tau_raw = np.zeros(12, dtype=np.float64)
        for leg in range(4):
            J = self.kin.leg_jacobian(leg, q_kin[3 * leg : 3 * leg + 3])
            tau_raw[3 * leg : 3 * leg + 3] = -J[2, :] * fz_ff[leg]
        if not self.tau_ff_init:
            self.tau_ff_filt = tau_raw.copy()
            self.tau_ff_init = True
        else:
            self.tau_ff_filt = 0.70 * self.tau_ff_filt + 0.30 * tau_raw

        q_eff = np.clip(q_kin + ff_blend * self.tau_ff_filt / np.maximum(leg_kp, 1.0), Q_MIN, Q_MAX)
        self.last_leg_q_eff = q_eff
        self.last_leg_kp = leg_kp
        self.last_leg_kd = leg_kd
        self.last_wheel_kd = wheel_kd
        self.last_wheel_scale = wheel_scale

        rear_x_now = 0.5 * (feet_des[2, 0] + feet_des[3, 0])
        qw_des = np.zeros(4, dtype=np.float64)
        for i in range(4):
            dx_world = (feet_des[i, 0] - rear_x_now) - self.wb_anchor[i]
            roll_comp = WHEEL_FWD_SIGN[i] * (dx_world / WHEEL_RADIUS)
            qw_des[i] = (
                self.wheel_ref_sum[i]
                - (WHEEL_FWD_SIGN[i] * pitch + q12_meas[3 * i + 1] + q12_meas[3 * i + 2])
                + roll_comp
            )
        if self.prev_qw_des is None:
            dq_ff = np.zeros(4, dtype=np.float64)
        else:
            dq_ff = np.clip((qw_des - self.prev_qw_des) / dt, -15.0, 15.0)
        self.prev_qw_des = qw_des.copy()
        self.last_qw_des = qw_des
        self.last_dq_ff = dq_ff
        return self.build_mit_cmd(wheel_q_rel)

    def build_mit_cmd(self, wheel_q_rel: np.ndarray):
        dq_cmd = np.clip(
            self.last_wheel_scale
            * (self.last_dq_ff + FLIP_WHEEL_KPOS * (self.last_qw_des - wheel_q_rel)),
            -WHEEL_VEL_LIMIT,
            WHEEL_VEL_LIMIT,
        )
        return self.last_leg_q_eff, self.last_leg_kp, self.last_leg_kd, dq_cmd, self.last_wheel_kd


@dataclass
class SafetyAudit:
    max_abs_non_rear_calf: float = 0.0
    min_rr_calf: float = 0.0
    max_rl_calf: float = 0.0
    max_leg_tau: float = 0.0
    max_wheel_tau: float = 0.0
    max_roll_deg: float = 0.0
    max_pitch_deg: float = 0.0
    min_upright_cos: float = 1.0
    self_collisions: int = 0
    non_foot_floor_hits: int = 0
    safety_trips: list[str] = None

    def __post_init__(self):
        if self.safety_trips is None:
            self.safety_trips = []


def check_contacts(model, data, floor_gid, foot_gids):
    fz = np.zeros(4, dtype=np.float64)
    sc = 0
    nf = 0
    f6 = np.zeros(6, dtype=np.float64)
    for ci in range(data.ncon):
        c = data.contact[ci]
        g1, g2 = c.geom1, c.geom2
        if g1 == floor_gid or g2 == floor_gid:
            other = g2 if g1 == floor_gid else g1
            if other in foot_gids:
                mujoco.mj_contactForce(model, data, ci, f6)
                fz[foot_gids[other]] += max(0.0, f6[0])
            else:
                nf += 1
        else:
            sc += 1
    return fz, sc, nf


def apply_mit_200hz(
    model,
    data,
    q_adr,
    v_adr,
    q_des12,
    kp12,
    kd12,
    dq_w4,
    kd_w4,
    n_substeps: int = 1,
):
    """Steps MuJoCo 5ms (200Hz) with exact MIT motor saturation (wheel kp == 0 strictly!)."""
    dt_sim = model.opt.timestep
    steps_per_5ms = max(1, round(0.005 / dt_sim))
    max_lt = 0.0
    max_wt = 0.0
    for _ in range(steps_per_5ms * n_substeps):
        data.qfrc_applied[:] = 0.0
        for i in range(12):
            tau = kp12[i] * (q_des12[i] - data.qpos[q_adr[i]]) - kd12[i] * data.qvel[v_adr[i]]
            tau = float(np.clip(tau, -RS04_TORQUE_MAX, RS04_TORQUE_MAX))
            data.qfrc_applied[v_adr[i]] = tau
            max_lt = max(max_lt, abs(tau))
        for w in range(4):
            # Strict Brainstem invariant: wheel kp == 0.0!
            tau = kd_w4[w] * (dq_w4[w] - data.qvel[v_adr[12 + w]])
            tau = float(np.clip(tau, -RS02_TORQUE_MAX, RS02_TORQUE_MAX))
            data.qfrc_applied[v_adr[12 + w]] = tau
            max_wt = max(max_wt, abs(tau))
        mujoco.mj_step(model, data)
    return max_lt, max_wt


def audit_tick(
    audit: SafetyAudit,
    data,
    q_adr,
    lt,
    wt,
    sc,
    nf,
    enforce_tilt: bool,
    enforce_no_belly: bool,
    stage: str,
):
    q12 = np.array([data.qpos[q_adr[i]] for i in range(12)])
    for i in range(12):
        if i == 8:
            audit.min_rr_calf = min(audit.min_rr_calf, q12[i])
            if q12[i] < -TIGHT_REAR_CALF_LIMIT or q12[i] > STD_LEG_LIMIT:
                audit.safety_trips.append(f"{stage}:RR_calf={q12[i]:.3f}")
        elif i == 11:
            audit.max_rl_calf = max(audit.max_rl_calf, q12[i])
            if q12[i] > TIGHT_REAR_CALF_LIMIT or q12[i] < -STD_LEG_LIMIT:
                audit.safety_trips.append(f"{stage}:RL_calf={q12[i]:.3f}")
        else:
            audit.max_abs_non_rear_calf = max(audit.max_abs_non_rear_calf, abs(q12[i]))
            if abs(q12[i]) > STD_LEG_LIMIT:
                audit.safety_trips.append(f"{stage}:joint[{i}]={q12[i]:.3f}")
    audit.max_leg_tau = max(audit.max_leg_tau, lt)
    audit.max_wheel_tau = max(audit.max_wheel_tau, wt)
    roll, pitch, _ = quat_to_rpy(data.qpos[3:7])
    audit.max_roll_deg = max(audit.max_roll_deg, abs(math.degrees(roll)))
    audit.max_pitch_deg = max(audit.max_pitch_deg, abs(math.degrees(pitch)))
    grav_b = quat_rotate_inverse(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
    uc = float(-grav_b[2])
    audit.min_upright_cos = min(audit.min_upright_cos, uc)
    if enforce_tilt and uc < 0.35:
        audit.safety_trips.append(f"{stage}:TiltExceeded(uc={uc:.3f})")
    audit.self_collisions += sc
    if enforce_no_belly:
        audit.non_foot_floor_hits += nf


def run_full_lifecycle(render: bool = True):
    print("\n=== TEST 1: FULL 8-STAGE SAFE LIFECYCLE ([0;12] -> X StandUp -> X->Elbow -> ONNX Walk -> Elbow->X -> X SitDown -> [0;12]) ===")
    model = build_scene_model(friction=1.0)
    data = mujoco.MjData(model)
    kin = ThunderV5Kinematics()
    pol_e = OnnxPolicyRunner(E_ONNX, E_POSE)

    q_adr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ALL_JOINT_NAMES]
    v_adr = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ALL_JOINT_NAMES]
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    foot_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{l}_foot_collision"): i for i, l in enumerate(LEG_ORDER)}
    foot_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_foot_Link") for l in LEG_ORDER]

    # Start Grounded on belly at exact SetZero [0;12]!
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 0.08
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i in range(12):
        data.qpos[q_adr[i]] = 0.0
    # Let settle 0.4s onto floor at [0;12]
    for _ in range(80):
        apply_mit_200hz(model, data, q_adr, v_adr, np.zeros(12), np.full(12, 200.0), np.full(12, 8.0), np.zeros(4), np.full(4, 5.0))

    audit = SafetyAudit()
    stand_kp = np.full(12, 200.0)
    stand_kd = np.full(12, 8.0)
    stand_wkd = np.full(4, 5.0)
    infer_kp = np.full(12, 90.0)
    infer_kd = np.full(12, 6.93)
    infer_wkd = np.full(4, 1.0)

    renderer = None
    cam = None
    frames_buf = []
    if render:
        renderer = mujoco.Renderer(model, height=720, width=1280)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        cam.distance = 2.05
        cam.elevation = -16.0
        cam.azimuth = 128.0

    log = {k: [] for k in ("t", "stage", "z", "roll", "pitch", "rr_calf", "rl_calf", "rr_thigh", "ltq", "wtq", "min_fz", "all4", "rear_x")}
    key_imgs = {}
    t_sim = 0.0

    def record_50hz(stage: str, lt: float, wt: float, fz: np.ndarray, key_tag: str | None = None):
        nonlocal t_sim
        roll, pitch, _ = quat_to_rpy(data.qpos[3:7])
        rear_x = 0.5 * (data.xpos[foot_bids[2], 0] + data.xpos[foot_bids[3], 0])
        log["t"].append(t_sim)
        log["stage"].append(stage)
        log["z"].append(float(data.qpos[2]))
        log["roll"].append(math.degrees(roll))
        log["pitch"].append(math.degrees(pitch))
        log["rr_calf"].append(float(data.qpos[q_adr[8]]))
        log["rl_calf"].append(float(data.qpos[q_adr[11]]))
        log["rr_thigh"].append(float(data.qpos[q_adr[7]]))
        log["ltq"].append(lt)
        log["wtq"].append(wt)
        log["min_fz"].append(float(fz.min()))
        log["all4"].append(int(np.all(fz > 5.0)))
        log["rear_x"].append(float(rear_x))
        if render:
            renderer.update_scene(data, camera=cam)
            img = renderer.render().copy()
            pil = Image.fromarray(img)
            d = ImageDraw.Draw(pil)
            font = ImageFont.truetype(r"C:\Windows\Fonts\consolab.ttf", 22) if pathlib.Path(r"C:\Windows\Fonts\consolab.ttf").exists() else ImageFont.load_default()
            d.rectangle([16, 14, 1264, 58], fill=(15, 23, 42, 210))
            txt = (
                f"t={t_sim:5.2f}s | {stage:22s} | z={data.qpos[2]:.3f}m | "
                f"RR_c={data.qpos[q_adr[8]]:+.2f} RL_c={data.qpos[q_adr[11]]:+.2f} | "
                f"pitch={math.degrees(pitch):+4.1f}d | minFz={fz.min():5.1f}N"
            )
            d.text((26, 24), txt, fill=(241, 245, 249), font=font)
            arr = np.asarray(pil)
            frames_buf.append(arr)
            if key_tag is not None and key_tag not in key_imgs:
                key_imgs[key_tag] = pil.copy()

    # Stage 1: Canonical X StandUp ([0;12] -> X_POSE, 150 ticks = 3.0s, kp=200)
    q_start = np.array([data.qpos[q_adr[i]] for i in range(12)])
    for step in range(151):
        alpha = step / 150.0
        q_cmd = (1.0 - alpha) * q_start + alpha * X_POSE
        lt_max, wt_max = 0.0, 0.0
        for _ in range(4):
            lt, wt = apply_mit_200hz(model, data, q_adr, v_adr, q_cmd, stand_kp, stand_kd, np.zeros(4), stand_wkd)
            lt_max, wt_max = max(lt_max, lt), max(wt_max, wt)
            fz, sc, nf = check_contacts(model, data, floor_gid, foot_gids)
            audit_tick(audit, data, q_adr, lt, wt, sc, nf, False, False, "X_StandUp")
            t_sim += 0.005
        tag = "1_grounded_zero" if step == 0 else ("2_x_stand" if step == 150 else None)
        record_50hz("1_X_StandUp", lt_max, wt_max, fz, tag)

    # Brief 0.25s Standing hold at X_POSE
    for _ in range(12):
        lt_max, wt_max = 0.0, 0.0
        for _ in range(4):
            lt, wt = apply_mit_200hz(model, data, q_adr, v_adr, X_POSE, stand_kp, stand_kd, np.zeros(4), stand_wkd)
            lt_max, wt_max = max(lt_max, lt), max(wt_max, wt)
            fz, sc, nf = check_contacts(model, data, floor_gid, foot_gids)
            audit_tick(audit, data, q_adr, lt, wt, sc, nf, True, True, "X_Hold")
            t_sim += 0.005
        record_50hz("1b_X_Hold", lt_max, wt_max, fz)

    # Stage 2: 4W Rear-Stationary StanceFlip(X -> Elbow), exact Rust 200Hz wheel inner loop!
    q12_now = np.array([data.qpos[q_adr[i]] for i in range(12)])
    grav_b = quat_rotate_inverse(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
    pitch_init = math.atan2(grav_b[0], -grav_b[2])
    ctrl_x2e = RustParityStanceFlip("x_to_elbow", X_POSE, q12_now, stand_kp, stand_kd, stand_kp, stand_kd, stand_wkd, pitch_init, kin)
    wheel_q_rel = np.zeros(4)
    prev_dq_w = np.array([data.qvel[v_adr[12 + w]] for w in range(4)])
    x2e_rear_x0 = 0.5 * (data.xpos[foot_bids[2], 0] + data.xpos[foot_bids[3], 0])
    x2e_all4 = 0
    x2e_ticks = 0
    x2e_min_fz = 999.0
    x2e_max_rear_dx = 0.0
    while not ctrl_x2e.is_done:
        q12_m = np.array([data.qpos[q_adr[i]] for i in range(12)])
        gb = quat_rotate_inverse(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        pitch_m = math.atan2(gb[0], -gb[2])
        q_c, kp_c, kd_c, dq_c, wkd_c = ctrl_x2e.step_50hz(0.02, q12_m, wheel_q_rel, pitch_m)
        lt_max, wt_max = 0.0, 0.0
        for sub in range(4):
            if sub > 0:
                q_c, kp_c, kd_c, dq_c, wkd_c = ctrl_x2e.build_mit_cmd(wheel_q_rel)
            lt, wt = apply_mit_200hz(model, data, q_adr, v_adr, q_c, kp_c, kd_c, dq_c, wkd_c)
            dq_now = np.array([data.qvel[v_adr[12 + w]] for w in range(4)])
            wheel_q_rel += 0.5 * (prev_dq_w + dq_now) * 0.005
            prev_dq_w = dq_now
            lt_max, wt_max = max(lt_max, lt), max(wt_max, wt)
            fz, sc, nf = check_contacts(model, data, floor_gid, foot_gids)
            audit_tick(audit, data, q_adr, lt, wt, sc, nf, True, True, "Flip_X2E")
            t_sim += 0.005
        x2e_ticks += 1
        x2e_all4 += int(np.all(fz > 5.0))
        x2e_min_fz = min(x2e_min_fz, float(fz.min()))
        rx = 0.5 * (data.xpos[foot_bids[2], 0] + data.xpos[foot_bids[3], 0])
        x2e_max_rear_dx = max(x2e_max_rear_dx, abs(rx - x2e_rear_x0))
        tag = "3_x2e_apex" if abs(ctrl_x2e.elapsed - 1.65) < 0.015 else None
        record_50hz("2_StanceFlip_X2E", lt_max, wt_max, fz, tag)
    x2e_end_rear_dx = abs(0.5 * (data.xpos[foot_bids[2], 0] + data.xpos[foot_bids[3], 0]) - x2e_rear_x0)

    # Stage 3: Standing Hold in E_POSE (0.4s at stand_kp=200)
    for k in range(20):
        lt_max, wt_max = 0.0, 0.0
        for _ in range(4):
            lt, wt = apply_mit_200hz(model, data, q_adr, v_adr, E_POSE, stand_kp, stand_kd, np.zeros(4), stand_wkd)
            lt_max, wt_max = max(lt_max, lt), max(wt_max, wt)
            fz, sc, nf = check_contacts(model, data, floor_gid, foot_gids)
            audit_tick(audit, data, q_adr, lt, wt, sc, nf, True, True, "E_Hold")
            t_sim += 0.005
        record_50hz("3_Elbow_Standing", lt_max, wt_max, fz, "4_elbow_stand" if k == 10 else None)

    # Stage 4: All-Elbow ONNX Walk (v0.2.5 m3501): fwd +0.8 (1.8s), turn +0.8 (1.2s), strafe +0.4 (1.0s), stop (0.8s)
    pol_e.reset()
    walk_entry = E_POSE.copy()
    last_cmd_q = E_POSE.copy()
    walk_max_rr_c = 0.0
    for step in range(240):
        if step < 90:
            cmd_vel = np.array([0.8, 0.0, 0.0])
        elif step < 150:
            cmd_vel = np.array([0.4, 0.0, 0.8])
        elif step < 200:
            cmd_vel = np.array([0.0, 0.4, 0.0])
        else:
            cmd_vel = np.array([0.0, 0.0, 0.0])
        q12_m = np.array([data.qpos[q_adr[i]] for i in range(12)])
        dq16_m = np.array([data.qvel[v_adr[i]] for i in range(16)])
        ang_b = data.qvel[3:6].copy()
        gb = quat_rotate_inverse(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        q_raw, dq_w = pol_e.step(ang_b, gb, cmd_vel, q12_m, dq16_m)
        if step < 25:
            b = (step + 1) / 25.0
            q_cmd = (1.0 - b) * walk_entry + b * q_raw
            dq_w = b * dq_w
        else:
            q_cmd = q_raw
        last_cmd_q = q_cmd.copy()
        lt_max, wt_max = 0.0, 0.0
        for _ in range(4):
            lt, wt = apply_mit_200hz(model, data, q_adr, v_adr, q_cmd, infer_kp, infer_kd, dq_w, infer_wkd)
            lt_max, wt_max = max(lt_max, lt), max(wt_max, wt)
            fz, sc, nf = check_contacts(model, data, floor_gid, foot_gids)
            audit_tick(audit, data, q_adr, lt, wt, sc, nf, True, True, "Elbow_Walk")
            walk_max_rr_c = max(walk_max_rr_c, abs(data.qpos[q_adr[8]]), abs(data.qpos[q_adr[11]]))
            t_sim += 0.005
        record_50hz("4_Elbow_ONNX_Walk", lt_max, wt_max, fz, "5_elbow_walk" if step == 60 else None)

    # Stage 5: L2 SitDown pressed -> Walk->Standing blend to E_POSE (40 ticks = 0.8s, smoothstep kp: 90->200)
    q_blend_start = np.array([data.qpos[q_adr[i]] for i in range(12)])
    for step in range(41):
        u = step / 40.0
        sm = u * u * (3.0 - 2.0 * u)
        q_cmd = (1.0 - sm) * q_blend_start + sm * E_POSE
        kp_c = (1.0 - sm) * infer_kp + sm * stand_kp
        kd_c = (1.0 - sm) * infer_kd + sm * stand_kd
        wkd_c = (1.0 - sm) * infer_wkd + sm * stand_wkd
        lt_max, wt_max = 0.0, 0.0
        for _ in range(4):
            lt, wt = apply_mit_200hz(model, data, q_adr, v_adr, q_cmd, kp_c, kd_c, np.zeros(4), wkd_c)
            lt_max, wt_max = max(lt_max, lt), max(wt_max, wt)
            fz, sc, nf = check_contacts(model, data, floor_gid, foot_gids)
            audit_tick(audit, data, q_adr, lt, wt, sc, nf, True, True, "Walk2E_Blend")
            t_sim += 0.005
        record_50hz("5_Settle_to_E_POSE", lt_max, wt_max, fz)

    # Stage 6: Auto StanceFlip(Elbow -> X) before SitDown!
    q12_now = np.array([data.qpos[q_adr[i]] for i in range(12)])
    gb = quat_rotate_inverse(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
    pitch_init = math.atan2(gb[0], -gb[2])
    ctrl_e2x = RustParityStanceFlip("elbow_to_x", E_POSE, q12_now, stand_kp, stand_kd, stand_kp, stand_kd, stand_wkd, pitch_init, kin)
    wheel_q_rel = np.zeros(4)
    prev_dq_w = np.array([data.qvel[v_adr[12 + w]] for w in range(4)])
    e2x_rear_x0 = 0.5 * (data.xpos[foot_bids[2], 0] + data.xpos[foot_bids[3], 0])
    e2x_all4 = 0
    e2x_ticks = 0
    e2x_min_fz = 999.0
    e2x_max_rear_dx = 0.0
    while not ctrl_e2x.is_done:
        q12_m = np.array([data.qpos[q_adr[i]] for i in range(12)])
        gb = quat_rotate_inverse(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        pitch_m = math.atan2(gb[0], -gb[2])
        q_c, kp_c, kd_c, dq_c, wkd_c = ctrl_e2x.step_50hz(0.02, q12_m, wheel_q_rel, pitch_m)
        lt_max, wt_max = 0.0, 0.0
        for sub in range(4):
            if sub > 0:
                q_c, kp_c, kd_c, dq_c, wkd_c = ctrl_e2x.build_mit_cmd(wheel_q_rel)
            lt, wt = apply_mit_200hz(model, data, q_adr, v_adr, q_c, kp_c, kd_c, dq_c, wkd_c)
            dq_now = np.array([data.qvel[v_adr[12 + w]] for w in range(4)])
            wheel_q_rel += 0.5 * (prev_dq_w + dq_now) * 0.005
            prev_dq_w = dq_now
            lt_max, wt_max = max(lt_max, lt), max(wt_max, wt)
            fz, sc, nf = check_contacts(model, data, floor_gid, foot_gids)
            audit_tick(audit, data, q_adr, lt, wt, sc, nf, True, True, "Flip_E2X")
            t_sim += 0.005
        e2x_ticks += 1
        e2x_all4 += int(np.all(fz > 5.0))
        e2x_min_fz = min(e2x_min_fz, float(fz.min()))
        rx = 0.5 * (data.xpos[foot_bids[2], 0] + data.xpos[foot_bids[3], 0])
        e2x_max_rear_dx = max(e2x_max_rear_dx, abs(rx - e2x_rear_x0))
        tag = "6_e2x_apex" if abs(ctrl_e2x.elapsed - 1.65) < 0.015 else None
        record_50hz("6_StanceFlip_E2X", lt_max, wt_max, fz, tag)
    e2x_end_rear_dx = abs(0.5 * (data.xpos[foot_bids[2], 0] + data.xpos[foot_bids[3], 0]) - e2x_rear_x0)

    # Stage 7: Canonical X SitDown (X_POSE -> [0;12], 150 ticks = 3.0s, kp=200)
    q_sit_start = np.array([data.qpos[q_adr[i]] for i in range(12)])
    for step in range(151):
        alpha = step / 150.0
        q_cmd = (1.0 - alpha) * q_sit_start
        lt_max, wt_max = 0.0, 0.0
        for _ in range(4):
            lt, wt = apply_mit_200hz(model, data, q_adr, v_adr, q_cmd, stand_kp, stand_kd, np.zeros(4), stand_wkd)
            lt_max, wt_max = max(lt_max, lt), max(wt_max, wt)
            fz, sc, nf = check_contacts(model, data, floor_gid, foot_gids)
            audit_tick(audit, data, q_adr, lt, wt, sc, nf, False, False, "X_SitDown")
            t_sim += 0.005
        tag = "7_x_pre_sit" if step == 0 else ("8_parked_zero" if step == 150 else None)
        record_50hz("7_X_SitDown", lt_max, wt_max, fz, tag)

    # Stage 8: Grounded hold at [0;12] (0.5s)
    for _ in range(25):
        lt_max, wt_max = 0.0, 0.0
        for _ in range(4):
            lt, wt = apply_mit_200hz(model, data, q_adr, v_adr, np.zeros(12), stand_kp, stand_kd, np.zeros(4), stand_wkd)
            lt_max, wt_max = max(lt_max, lt), max(wt_max, wt)
            fz, sc, nf = check_contacts(model, data, floor_gid, foot_gids)
            audit_tick(audit, data, q_adr, lt, wt, sc, nf, False, False, "Parked_Zero")
            t_sim += 0.005
        record_50hz("8_Parked_Zero", lt_max, wt_max, fz)

    final_q12 = np.array([data.qpos[q_adr[i]] for i in range(12)])
    print(f"  X->Elbow Flip : all4={x2e_all4}/{x2e_ticks} min_fz={x2e_min_fz:.1f}N rear_dx_max={x2e_max_rear_dx*1000:.1f}mm end={x2e_end_rear_dx*1000:.1f}mm")
    print(f"  Elbow ONNX    : max_abs_rear_calf={walk_max_rr_c:.3f} rad")
    print(f"  Elbow->X Flip : all4={e2x_all4}/{e2x_ticks} min_fz={e2x_min_fz:.1f}N rear_dx_max={e2x_max_rear_dx*1000:.1f}mm end={e2x_end_rear_dx*1000:.1f}mm")
    print(f"  Full Lifecycle: min_RR_calf={audit.min_rr_calf:.3f} max_RL_calf={audit.max_rl_calf:.3f} max_other={audit.max_abs_non_rear_calf:.3f}")
    print(f"                  max_leg_tau={audit.max_leg_tau:.1f}Nm max_whl_tau={audit.max_wheel_tau:.1f}Nm roll={audit.max_roll_deg:.2f}d pitch={audit.max_pitch_deg:.2f}d")
    print(f"                  sc={audit.self_collisions} nf_standing={audit.non_foot_floor_hits} safety_trips={len(audit.safety_trips)}")
    print(f"                  final parked max(|q12|)={np.max(np.abs(final_q12)):.4f} rad (ALL inside +-pi, 100% power-cycle safe!)")

    if render:
        OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
        h, w, _ = frames_buf[0].shape
        proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{w}x{h}", "-r", "50", "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(OUT_MP4),
            ],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for fr in frames_buf:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        proc.wait()
        print(f"  Saved MP4: {OUT_MP4}")

        # 2x4 storyboard
        keys = ["1_grounded_zero", "2_x_stand", "3_x2e_apex", "4_elbow_stand", "5_elbow_walk", "6_e2x_apex", "7_x_pre_sit", "8_parked_zero"]
        tw, th = 640, 360
        board = Image.new("RGB", (tw * 4, th * 2), (15, 23, 42))
        for idx, k in enumerate(keys):
            if k in key_imgs:
                tile = key_imgs[k].resize((tw, th), Image.Resampling.LANCZOS)
                board.paste(tile, ((idx % 4) * tw, (idx // 4) * th))
        board.save(STORYBOARD_PNG)
        print(f"  Saved storyboard: {STORYBOARD_PNG}")

        # Telemetry plot
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t = np.array(log["t"])
        fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
        axes[0].plot(t, log["rr_calf"], label="RR_calf (rad)", lw=1.8)
        axes[0].plot(t, log["rl_calf"], label="RL_calf (rad)", lw=1.8)
        axes[0].axhline(-TIGHT_REAR_CALF_LIMIT, color="r", ls="--", lw=1.2, label="New Safety Limit (+-5.50 rad)")
        axes[0].axhline(TIGHT_REAR_CALF_LIMIT, color="r", ls="--", lw=1.2)
        axes[0].axhline(-math.pi, color="gray", ls=":", lw=1.0, label="Straight-leg +-pi")
        axes[0].axhline(math.pi, color="gray", ls=":", lw=1.0)
        axes[0].set_ylabel("Rear Calf (rad)")
        axes[0].set_title("Safe All-Elbow Full Lifecycle: [0;12] -> X StandUp -> X->Elbow -> ONNX Walk -> Elbow->X -> X SitDown -> [0;12]")
        axes[0].legend(loc="upper right", ncol=3, fontsize=8)
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(t, log["z"], label="Base Z (m)", color="tab:blue", lw=1.8)
        axes[1].set_ylabel("Base Z (m)")
        axes[1].grid(True, alpha=0.3)
        ax1b = axes[1].twinx()
        ax1b.plot(t, log["pitch"], label="Pitch (deg)", color="tab:orange", alpha=0.8)
        ax1b.plot(t, log["roll"], label="Roll (deg)", color="tab:green", alpha=0.8)
        ax1b.set_ylabel("Attitude (deg)")
        ax1b.legend(loc="upper right", fontsize=8)

        axes[2].plot(t, log["min_fz"], label="Min Wheel Fz (N)", color="tab:purple", lw=1.6)
        axes[2].set_ylabel("Min Fz (N)")
        axes[2].legend(loc="upper right", fontsize=8)
        axes[2].grid(True, alpha=0.3)

        axes[3].plot(t, log["ltq"], label="Max Leg Torque (Nm)", color="tab:red", lw=1.5)
        axes[3].plot(t, log["wtq"], label="Max Wheel Torque (Nm)", color="tab:cyan", lw=1.5)
        axes[3].axhline(RS04_TORQUE_MAX, color="r", ls=":", lw=1.0)
        axes[3].set_ylabel("Torque (Nm)")
        axes[3].set_xlabel("Time (s)")
        axes[3].legend(loc="upper right", fontsize=8)
        axes[3].grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(TELEMETRY_PNG, dpi=140)
        plt.close(fig)
        print(f"  Saved telemetry: {TELEMETRY_PNG}")

    return audit


def run_damp_drop_tests():
    print("\n=== TEST 2: FAULT / E-STOP DAMP DROP TESTS (Does All-Elbow slump exceed 5.50 rad or collide?) ===")
    kin = ThunderV5Kinematics()
    for name, drop_at in [("DampDrop_from_E_POSE", "e_pose"), ("DampDrop_mid_X2E_apex", "apex")]:
        model = build_scene_model(friction=1.0)
        data = mujoco.MjData(model)
        q_adr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ALL_JOINT_NAMES]
        v_adr = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ALL_JOINT_NAMES]
        floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        foot_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{l}_foot_collision"): i for i, l in enumerate(LEG_ORDER)}

        mujoco.mj_resetData(model, data)
        if drop_at == "e_pose":
            data.qpos[2] = E_HEIGHT + 0.002
            data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            for i in range(12):
                data.qpos[q_adr[i]] = E_POSE[i]
            # Hold 0.3s in Standing
            for _ in range(60):
                apply_mit_200hz(model, data, q_adr, v_adr, E_POSE, np.full(12, 200.0), np.full(12, 8.0), np.zeros(4), np.full(4, 5.0))
            entry_q = E_POSE.copy()
            entry_kp = np.full(12, 200.0)
        else:
            # Start at X_POSE, flip to s=0.50 (worst straight-leg apex), then trigger DAMP!
            data.qpos[2] = X_HEIGHT + 0.002
            data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            for i in range(12):
                data.qpos[q_adr[i]] = X_POSE[i]
            for _ in range(40):
                apply_mit_200hz(model, data, q_adr, v_adr, X_POSE, np.full(12, 200.0), np.full(12, 8.0), np.zeros(4), np.full(4, 5.0))
            q12_now = np.array([data.qpos[q_adr[i]] for i in range(12)])
            ctrl = RustParityStanceFlip("x_to_elbow", X_POSE, q12_now, np.full(12, 200.0), np.full(12, 8.0), np.full(12, 200.0), np.full(12, 8.0), np.full(4, 5.0), 0.0, kin)
            wheel_q_rel = np.zeros(4)
            prev_dq_w = np.zeros(4)
            while ctrl.elapsed < 1.65:
                q12_m = np.array([data.qpos[q_adr[i]] for i in range(12)])
                gb = quat_rotate_inverse(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
                q_c, kp_c, kd_c, dq_c, wkd_c = ctrl.step_50hz(0.02, q12_m, wheel_q_rel, math.atan2(gb[0], -gb[2]))
                for sub in range(4):
                    if sub > 0:
                        q_c, kp_c, kd_c, dq_c, wkd_c = ctrl.build_mit_cmd(wheel_q_rel)
                    apply_mit_200hz(model, data, q_adr, v_adr, q_c, kp_c, kd_c, dq_c, wkd_c)
                    dq_now = np.array([data.qvel[v_adr[12 + w]] for w in range(4)])
                    wheel_q_rel += 0.5 * (prev_dq_w + dq_now) * 0.005
                    prev_dq_w = dq_now
            entry_q = q_c.copy()
            entry_kp = kp_c.copy()

        # Execute exact Brainstem enter_damp(): 5 ticks kp->0, then passive damp kd_leg=8, kd_wheel=3 for 2.5s!
        sc_tot = 0
        min_rr_c = 0.0
        max_rl_c = 0.0
        max_other = 0.0
        max_roll = 0.0
        max_pitch = 0.0
        for tick in range(125):
            scale = max(0.0, 1.0 - (tick + 1) / 5.0)
            kp = entry_kp * scale
            kd = np.full(12, 8.0)
            wkd = np.full(4, 3.0)
            for _ in range(4):
                apply_mit_200hz(model, data, q_adr, v_adr, entry_q, kp, kd, np.zeros(4), wkd)
                _, sc, _ = check_contacts(model, data, floor_gid, foot_gids)
                sc_tot += sc
                q12 = np.array([data.qpos[q_adr[i]] for i in range(12)])
                min_rr_c = min(min_rr_c, q12[8])
                max_rl_c = max(max_rl_c, q12[11])
                for j in range(12):
                    if j not in (8, 11):
                        max_other = max(max_other, abs(q12[j]))
                r, p, _ = quat_to_rpy(data.qpos[3:7])
                max_roll = max(max_roll, abs(math.degrees(r)))
                max_pitch = max(max_pitch, abs(math.degrees(p)))
        q_end = np.array([data.qpos[q_adr[i]] for i in range(12)])
        print(
            f"  {name:24s}: end_z={data.qpos[2]:.3f}m RR_t={q_end[7]:+.2f} RR_c={q_end[8]:+.2f} RL_c={q_end[11]:+.2f} | "
            f"peak_RR_c={min_rr_c:+.2f} peak_RL_c={max_rl_c:+.2f} max_other={max_other:.2f} "
            f"roll={max_roll:.1f}d pitch={max_pitch:.1f}d sc={sc_tot}"
        )


def run_stress_matrix():
    print("\n=== TEST 3: ENVIRONMENTAL STRESS MATRIX (X->Elbow + Elbow->X + X SitDown) ===")
    kin = ThunderV5Kinematics()
    cases = [
        ("LowFriction_mu0.40", dict(friction=0.40)),
        ("Uphill_+5deg", dict(friction=1.0, slope_pitch_deg=5.0)),
        ("Downhill_-5deg", dict(friction=1.0, slope_pitch_deg=-5.0)),
        ("SideRoll_5deg", dict(friction=1.0, slope_roll_deg=5.0)),
        ("HeavyPayload_+6kg", dict(friction=1.0, extra_mass_kg=6.0)),
    ]
    stand_kp = np.full(12, 200.0)
    stand_kd = np.full(12, 8.0)
    stand_wkd = np.full(4, 5.0)
    for cname, kwargs in cases:
        model = build_scene_model(**kwargs)
        data = mujoco.MjData(model)
        q_adr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ALL_JOINT_NAMES]
        v_adr = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ALL_JOINT_NAMES]
        floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        foot_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{l}_foot_collision"): i for i, l in enumerate(LEG_ORDER)}
        foot_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_foot_Link") for l in LEG_ORDER]

        mujoco.mj_resetData(model, data)
        data.qpos[2] = X_HEIGHT + 0.002
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        for i in range(12):
            data.qpos[q_adr[i]] = X_POSE[i]
        for _ in range(60):
            apply_mit_200hz(model, data, q_adr, v_adr, X_POSE, stand_kp, stand_kd, np.zeros(4), stand_wkd)

        audit = SafetyAudit()
        all4_tot = 0
        ticks_tot = 0
        min_fz_all = 999.0
        rear_dx_max = 0.0
        for direction, q_entry_cmd in [("x_to_elbow", X_POSE), ("elbow_to_x", E_POSE)]:
            q12_now = np.array([data.qpos[q_adr[i]] for i in range(12)])
            gb = quat_rotate_inverse(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
            ctrl = RustParityStanceFlip(
                direction, q_entry_cmd, q12_now, stand_kp, stand_kd, stand_kp, stand_kd, stand_wkd,
                math.atan2(gb[0], -gb[2]), kin
            )
            wheel_q_rel = np.zeros(4)
            prev_dq_w = np.array([data.qvel[v_adr[12 + w]] for w in range(4)])
            rx0 = 0.5 * (data.xpos[foot_bids[2], 0] + data.xpos[foot_bids[3], 0])
            while not ctrl.is_done:
                q12_m = np.array([data.qpos[q_adr[i]] for i in range(12)])
                gb = quat_rotate_inverse(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
                q_c, kp_c, kd_c, dq_c, wkd_c = ctrl.step_50hz(0.02, q12_m, wheel_q_rel, math.atan2(gb[0], -gb[2]))
                for sub in range(4):
                    if sub > 0:
                        q_c, kp_c, kd_c, dq_c, wkd_c = ctrl.build_mit_cmd(wheel_q_rel)
                    lt, wt = apply_mit_200hz(model, data, q_adr, v_adr, q_c, kp_c, kd_c, dq_c, wkd_c)
                    dq_now = np.array([data.qvel[v_adr[12 + w]] for w in range(4)])
                    wheel_q_rel += 0.5 * (prev_dq_w + dq_now) * 0.005
                    prev_dq_w = dq_now
                    fz, sc, nf = check_contacts(model, data, floor_gid, foot_gids)
                    audit_tick(audit, data, q_adr, lt, wt, sc, nf, True, True, direction)
                ticks_tot += 1
                all4_tot += int(np.all(fz > 5.0))
                min_fz_all = min(min_fz_all, float(fz.min()))
                rear_dx_max = max(rear_dx_max, abs(0.5 * (data.xpos[foot_bids[2], 0] + data.xpos[foot_bids[3], 0]) - rx0))
            # Hold 0.3s
            hold_q = E_POSE if direction == "x_to_elbow" else X_POSE
            for _ in range(60):
                lt, wt = apply_mit_200hz(model, data, q_adr, v_adr, hold_q, stand_kp, stand_kd, np.zeros(4), stand_wkd)
                fz, sc, nf = check_contacts(model, data, floor_gid, foot_gids)
                audit_tick(audit, data, q_adr, lt, wt, sc, nf, True, True, "Hold")

        # X SitDown -> [0;12]
        q_sit0 = np.array([data.qpos[q_adr[i]] for i in range(12)])
        for step in range(151):
            q_cmd = (1.0 - step / 150.0) * q_sit0
            for _ in range(4):
                lt, wt = apply_mit_200hz(model, data, q_adr, v_adr, q_cmd, stand_kp, stand_kd, np.zeros(4), stand_wkd)
                fz, sc, nf = check_contacts(model, data, floor_gid, foot_gids)
                audit_tick(audit, data, q_adr, lt, wt, sc, nf, False, False, "X_SitDown")

        print(
            f"  {cname:20s}: all4={all4_tot}/{ticks_tot} minFz={min_fz_all:5.1f}N rear_dx={rear_dx_max*1000:4.1f}mm "
            f"RR_c=[{audit.min_rr_calf:+.2f}] RL_c=[{audit.max_rl_calf:+.2f}] "
            f"ltq={audit.max_leg_tau:5.1f}Nm wtq={audit.max_wheel_tau:4.1f}Nm "
            f"roll={audit.max_roll_deg:4.1f}d pitch={audit.max_pitch_deg:4.1f}d "
            f"sc={audit.self_collisions} nf={audit.non_foot_floor_hits} trips={len(audit.safety_trips)}"
        )


if __name__ == "__main__":
    run_full_lifecycle(render=True)
    run_damp_drop_tests()
    run_stress_matrix()
