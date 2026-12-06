"""Build deploy_packages/thunder_backflip_v4 and run Brainstem-exact 200Hz MuJoCo Sim2Sim + 5-perturbation suite."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import onnx
import onnxruntime as ort
import yaml
from onnx import helper

REPO_ROOT = Path(__file__).resolve().parents[2]
XML_PATH = REPO_ROOT / "backflip" / "supermimic_overlay" / "src" / "supermimic" / "assets" / "thunder_v5" / "thunder_v5.xml"
SRC_NPZ = REPO_ROOT / "backflip" / "trajectory" / "thunder_v5_backflip_v4_50hz.npz"
BASE_AUDIT = REPO_ROOT / "backflip" / "trajectory" / "thunder_v5_backflip_v4_base_audit.json"
DEFAULT_PKG_DIR = REPO_ROOT / "backflip" / "deploy_packages" / "thunder_backflip_v4"

ONNX_JOINT_NAMES = [
    "fr_hip_joint", "fr_thigh_joint", "fr_calf_joint", "fr_foot_joint",
    "fl_hip_joint", "fl_thigh_joint", "fl_calf_joint", "fl_foot_joint",
    "rr_hip_joint", "rr_thigh_joint", "rr_calf_joint", "rr_foot_joint",
    "rl_hip_joint", "rl_thigh_joint", "rl_calf_joint", "rl_foot_joint",
]
JOINT_MAP = [0, 1, 2, 12, 3, 4, 5, 13, 6, 7, 8, 14, 9, 10, 11, 15]

STANDING_POSE_HW = [
    -0.12, -0.93, 1.96,
    0.12, 0.93, -1.96,
    0.12, 0.93, -1.96,
    -0.12, -0.93, 1.96,
    0.0, 0.0, 0.0, 0.0,
]

SITTING_POSE_HW = [
    -0.05, -1.35, 2.55,
    0.05, 1.35, -2.55,
    0.05, 1.35, -2.55,
    -0.05, -1.35, 2.55,
    0.0, 0.0, 0.0, 0.0,
]


def quat_norm(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def yaw_only_inv(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_norm(q)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    h = 0.5 * yaw
    return np.array([math.cos(h), 0.0, 0.0, -math.sin(h)], dtype=np.float64)


def quat_to_rot6d(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_norm(q)
    return np.array([
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - w * z),
        2.0 * (x * y + w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
    ], dtype=np.float64)


def quat_to_proj_gravity(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_norm(q)
    return np.array([
        -2.0 * (x * z - w * y),
        -2.0 * (y * z + w * x),
        -(1.0 - 2.0 * (x * x + y * y)),
    ], dtype=np.float64)


def strip_policy_onnx(src: Path, dst: Path) -> str:
    model = onnx.load(str(src))
    graph = model.graph
    producer = {out: node for node in graph.node for out in node.output}

    needed_tensors, needed_nodes = set(), set()
    stack = ["actions"]
    while stack:
        tname = stack.pop()
        if tname in needed_tensors:
            continue
        needed_tensors.add(tname)
        node = producer.get(tname)
        if node is not None:
            needed_nodes.add(id(node))
            for inp in node.input:
                if inp:
                    stack.append(inp)

    new_nodes = [n for n in graph.node if id(n) in needed_nodes]
    new_inits = [i for i in graph.initializer if i.name in needed_tensors]
    new_inputs = [i for i in graph.input if i.name == "obs"]
    new_outputs = [o for o in graph.output if o.name == "actions"]

    assert "time_step" not in needed_tensors, "actions unexpectedly depends on time_step!"
    assert len(new_inputs) == 1 and len(new_outputs) == 1

    new_graph = helper.make_graph(new_nodes, graph.name + "_stripped", new_inputs, new_outputs, initializer=new_inits)
    new_model = helper.make_model(new_graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.checker.check_model(new_model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(new_model, str(dst))

    sess_orig = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    sess_new = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    max_diff = 0.0
    for k in range(5):
        obs = rng.normal(0.0, 1.0, size=(1, 650)).astype(np.float32)
        t = np.array([[float(k * 10)]], dtype=np.float32)
        y_orig = sess_orig.run(["actions"], {"obs": obs, "time_step": t})[0]
        y_new = sess_new.run(["actions"], {"obs": obs})[0]
        max_diff = max(max_diff, float(np.max(np.abs(y_orig - y_new))))
    assert max_diff < 1e-6, f"ONNX parity failed: {max_diff}"
    sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    print(f"[ONNX] Stripped OK: {dst.stat().st_size:,} B, max_diff={max_diff:.2e}, sha256={sha}")
    return sha


def extract_and_verify_motion(src_onnx: Path, src_npz: Path):
    npz = np.load(str(src_npz), allow_pickle=True)
    sess = ort.InferenceSession(str(src_onnx), providers=["CPUExecutionProvider"])
    dummy_obs = np.zeros((1, 650), dtype=np.float32)
    out_names = [o.name for o in sess.get_outputs()]

    onnx_jp, onnx_jv, onnx_bq = [], [], []
    T = int(len(npz["joint_pos"]))
    for f in range(T):
        outs = sess.run(None, {"obs": dummy_obs, "time_step": np.array([[float(f)]], dtype=np.float32)})
        om = dict(zip(out_names, outs))
        onnx_jp.append(om["joint_pos"][0])
        onnx_jv.append(om["joint_vel"][0])
        onnx_bq.append(om["body_quat_w"][0, 0])
    onnx_jp = np.asarray(onnx_jp, dtype=np.float64)
    onnx_jv = np.asarray(onnx_jv, dtype=np.float64)
    onnx_bq = np.asarray(onnx_bq, dtype=np.float64)

    jp_diff = float(np.max(np.abs(onnx_jp - np.asarray(npz["joint_pos"], dtype=np.float64))))
    jv_diff = float(np.max(np.abs(onnx_jv - np.asarray(npz["joint_vel"], dtype=np.float64))))
    bq_diff = float(np.max(np.abs(onnx_bq - np.asarray(npz["root_quat_w"], dtype=np.float64))))
    print(f"[NPZ vs ONNX] T={T}, diffs: jp={jp_diff:.2e}, jv={jv_diff:.2e}, root_quat={bq_diff:.2e}")
    assert jp_diff < 1e-5 and jv_diff < 1e-5 and bq_diff < 1e-5, "NPZ vs ONNX mismatch!"

    stand_onnx = np.array([STANDING_POSE_HW[JOINT_MAP[i]] for i in range(16)], dtype=np.float64)
    t0_diff = float(np.max(np.abs(onnx_jp[0] - stand_onnx)))
    assert t0_diff < 1e-4, f"T=0 pose mismatch: {t0_diff}"

    ref_jp = [[round(float(x), 6) for x in row] for row in onnx_jp]
    ref_jv = [[round(float(x), 6) for x in row] for row in onnx_jv]
    ref_bq = [[round(float(x), 6) for x in quat_norm(row)] for row in onnx_bq]
    return T, ref_jp, ref_jv, ref_bq


class BrainstemMotionPacker:
    def __init__(self, ref_jp, ref_jv, ref_bq, num_frames=10, stride=5):
        self.ref_jp = np.asarray(ref_jp, dtype=np.float64)
        self.ref_jv = np.asarray(ref_jv, dtype=np.float64)
        self.ref_bq = np.asarray(ref_bq, dtype=np.float64)
        self.num_frames = num_frames
        self.stride = stride
        self.stand_hw = np.asarray(STANDING_POSE_HW, dtype=np.float64)
        self.reset()

    def reset(self):
        self.hist = None
        self.last_raw_hw = np.zeros(16, dtype=np.float64)
        self.step_idx = 0
        self.yaw0_inv = None

    def step(self, sess, pg, gyro, quat_wxyz, q_hw, dq_hw, motion_frame=None):
        if self.yaw0_inv is None:
            self.yaw0_inv = yaw_only_inv(np.asarray(quat_wxyz, dtype=np.float64))
        mf = self.step_idx if motion_frame is None else int(motion_frame)

        q_rel_p = np.array([q_hw[JOINT_MAP[i]] - self.stand_hw[JOINT_MAP[i]] for i in range(16)], dtype=np.float64)
        dq_p = np.array([dq_hw[JOINT_MAP[i]] for i in range(16)], dtype=np.float64)
        last_p = np.array([self.last_raw_hw[JOINT_MAP[i]] for i in range(16)], dtype=np.float64)
        frame = np.concatenate([
            np.asarray(pg, dtype=np.float64),
            np.asarray(gyro, dtype=np.float64),
            q_rel_p,
            dq_p,
            last_p,
        ])
        assert frame.shape == (54,)
        if self.hist is None:
            self.hist = np.tile(frame, (5, 1))
        else:
            self.hist = np.vstack([self.hist[1:], frame[None, :]])

        blocks = [(0, 3), (3, 6), (6, 22), (22, 38), (38, 54)]
        head = np.concatenate([self.hist[:, a:b].reshape(-1) for a, b in blocks])
        assert head.shape == (270,)

        n_ref = len(self.ref_jp)
        goal_chunks, ori_chunks = [], []
        q_zeroed = quat_mul(self.yaw0_inv, quat_norm(np.asarray(quat_wxyz, dtype=np.float64)))
        q_zeroed_conj = quat_conj(q_zeroed)
        for k in range(self.num_frames):
            fi = min(mf + k * self.stride, n_ref - 1)
            goal_chunks.append(self.ref_jp[fi])
            goal_chunks.append(self.ref_jv[fi])
            q_rel = quat_mul(q_zeroed_conj, quat_norm(self.ref_bq[fi]))
            ori_chunks.append(quat_to_rot6d(q_rel))
        tail = np.concatenate(goal_chunks + ori_chunks)
        assert tail.shape == (380,)

        obs = np.concatenate([head, tail]).astype(np.float32)[None, :]
        raw_p = sess.run(["actions"], {"obs": obs})[0][0].astype(np.float64)

        raw_hw = np.zeros(16, dtype=np.float64)
        for p_i, hw_i in enumerate(JOINT_MAP):
            raw_hw[hw_i] = raw_p[p_i]
        self.last_raw_hw = raw_hw.copy()
        self.step_idx += 1

        scales = [0.5, 0.5, 0.5, 2.0]
        lo = [-1.8, -4.0, -4.5, -1.8, -4.0, -4.5, -1.8, -4.0, -4.5, -1.8, -4.0, -4.5, -12.5, -12.5, -12.5, -12.5]
        hi = [1.8, 4.0, 4.5, 1.8, 4.0, 4.5, 1.8, 4.0, 4.5, 1.8, 4.0, 4.5, 12.5, 12.5, 12.5, 12.5]
        dec_hw = np.zeros(16, dtype=np.float64)
        for leg in range(4):
            for r in range(3):
                idx = leg * 3 + r
                dec_hw[idx] = np.clip(raw_hw[idx] * scales[r] + self.stand_hw[idx], lo[idx], hi[idx])
            widx = 12 + leg
            dec_hw[widx] = np.clip(raw_hw[widx] * scales[3] + self.stand_hw[widx], lo[widx], hi[widx])
        return obs[0], raw_hw, dec_hw


def check_shadow_guard(sess, ref_jp, ref_jv, ref_bq) -> float:
    packer = BrainstemMotionPacker(ref_jp, ref_jv, ref_bq)
    max_raw = 0.0
    for name, q_hw in [("sitting", SITTING_POSE_HW), ("zeros", [0.0] * 16), ("standing", STANDING_POSE_HW)]:
        packer.reset()
        local_max = 0.0
        for _ in range(50):
            _, raw_hw, _ = packer.step(sess, [0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], q_hw, [0.0] * 16)
            local_max = max(local_max, float(np.max(np.abs(raw_hw))))
        print(f"[ShadowCheck] {name:10s}: max|raw_action|={local_max:.3f}")
        assert math.isfinite(local_max)
        max_raw = max(max_raw, local_max)
    guard = float(max(25.0, math.ceil(max_raw * 1.5)))
    print(f"[ShadowCheck] Selected max_abs_raw_guard={guard}")
    return guard


def generate_golden(sess, manifest: dict) -> dict:
    mj = manifest["capabilities"]["motion_jump"]
    T = len(mj["ref_joint_pos"])
    packer = BrainstemMotionPacker(mj["ref_joint_pos"], mj["ref_joint_vel"], mj["ref_root_quat_w"], mj["num_goal_frames"], mj["goal_frame_stride"])
    test_cases = [
        (0, 35.0, 0.0, 0.0, [0.0, 0.0, 0.0], 0.0),
        (int(round(0.22 * (T - 1))), 35.0, 3.0, 0.5, [0.02, 0.15, 0.01], 0.10),
        (int(round(0.40 * (T - 1))), 35.0, 12.0, -1.0, [-0.03, -0.4, 0.02], 0.25),
        (int(round(0.51 * (T - 1))), 36.0, -100.0, 1.5, [0.08, -6.5, -0.04], 1.80),
        (int(round(0.60 * (T - 1))), 34.0, -245.0, -2.0, [-0.07, -5.2, 0.05], 4.20),
        (int(round(0.67 * (T - 1))), 35.0, -345.0, 1.2, [0.04, -1.3, -0.02], 2.90),
        (int(round(0.82 * (T - 1))), 35.0, -358.0, 0.4, [0.01, -0.2, 0.01], 0.70),
        (T - 2, 35.0, -360.0, 0.0, [0.0, 0.0, 0.0], 0.15),
    ]
    steps = []
    for mf, ydeg, pdeg, rdeg, gyro, wq in test_cases:
        qy = np.array([math.cos(0.5 * math.radians(ydeg)), 0.0, 0.0, math.sin(0.5 * math.radians(ydeg))])
        qp = np.array([math.cos(0.5 * math.radians(pdeg)), 0.0, math.sin(0.5 * math.radians(pdeg)), 0.0])
        qr = np.array([math.cos(0.5 * math.radians(rdeg)), math.sin(0.5 * math.radians(rdeg)), 0.0, 0.0])
        q_wb = quat_mul(qy, quat_mul(qp, qr))
        pg = quat_to_proj_gravity(q_wb)
        rf = min(mf, T - 1)
        q_hw = np.zeros(16, dtype=np.float64)
        dq_hw = np.zeros(16, dtype=np.float64)
        for p_i, hw_i in enumerate(JOINT_MAP):
            q_hw[hw_i] = mj["ref_joint_pos"][rf][p_i]
            dq_hw[hw_i] = mj["ref_joint_vel"][rf][p_i]
        q_hw[14] += wq
        q_hw[15] += wq * 0.9
        _, raw_hw, dec_hw = packer.step(sess, pg, gyro, q_wb, q_hw, dq_hw, motion_frame=mf)
        steps.append({
            "gyro_rad_s": [round(float(v), 7) for v in gyro],
            "accel_m_s2": [0.0, 0.0, 9.80665],
            "quat_wxyz": [round(float(v), 7) for v in q_wb],
            "projected_gravity": [round(float(v), 7) for v in pg],
            "velocity_cmd": [0.0, 0.0, 0.0],
            "body_height_cmd": 0.0,
            "handstand_cmd": 0.0,
            "motion_frame": int(mf),
            "q": [round(float(v), 7) for v in q_hw],
            "dq": [round(float(v), 7) for v in dq_hw],
            "tau": [0.0] * 16,
            "expected_raw_action": [round(float(v), 7) for v in raw_hw],
            "expected_decoded_target": [round(float(v), 7) for v in dec_hw],
        })
    return {"max_abs_tolerance": 1e-4, "steps": steps}


def build_mujoco_with_floor(xml_path: Path, friction_mu: float = 0.8, mass_scale: float = 1.0):
    spec = mujoco.MjSpec.from_file(str(xml_path))
    fallback_meshes = REPO_ROOT / "source" / "thunder_lab3" / "assets" / "thunder" / "meshes"
    if not (xml_path.parent / "meshes" / "base_link.STL").exists() and fallback_meshes.exists():
        spec.meshdir = str(fallback_meshes)
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [20.0, 20.0, 0.1]
    floor.condim = 3
    floor.friction = [friction_mu, 0.005, 0.0001]
    floor.contype = 1
    floor.conaffinity = 1
    model = spec.compile()
    for wn in ("fr_foot_collision", "fl_foot_collision", "rr_foot_collision", "rl_foot_collision"):
        wgid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, wn)
        model.geom_friction[wgid, 0] = friction_mu
    if mass_scale != 1.0:
        model.body_mass[:] *= mass_scale
        model.body_inertia[:] *= mass_scale
    data = mujoco.MjData(model)
    return model, data


def run_mujoco_brainstem_sim(
    manifest: dict,
    onnx_path: Path,
    *,
    yaw_deg: float = 35.0,
    friction_mu: float = 0.8,
    mass_scale: float = 1.0,
    leg_tau_cap: float = 120.0,
    delay_5ms: int = 0,
    t_push_est_s: float = 1.30,
    t_td_est_s: float = 2.00,
    label: str = "Sim2Sim-Exact",
) -> dict:
    model, data = build_mujoco_with_floor(XML_PATH, friction_mu=friction_mu, mass_scale=mass_scale)
    model.opt.timestep = 0.001
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    qadr, vadr = {}, {}
    for jid in range(model.njnt):
        if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
            jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            qadr[jn] = int(model.jnt_qposadr[jid])
            vadr[jn] = int(model.jnt_dofadr[jid])
    qadr_hw = [qadr[ONNX_JOINT_NAMES[JOINT_MAP.index(hw)]] for hw in range(16)]
    vadr_hw = [vadr[ONNX_JOINT_NAMES[JOINT_MAP.index(hw)]] for hw in range(16)]
    g_fr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fr_foot_collision")
    g_rr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rr_foot_collision")
    g_fl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fl_foot_collision")
    g_rl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rl_foot_collision")

    mujoco.mj_resetData(model, data)
    y0 = math.radians(yaw_deg)
    data.qpos[0:3] = [0.0, 0.0, 0.44]
    data.qpos[3:7] = [math.cos(0.5 * y0), 0.0, 0.0, math.sin(0.5 * y0)]
    for hw in range(16):
        data.qpos[qadr_hw[hw]] = STANDING_POSE_HW[hw]
    mujoco.mj_forward(model, data)

    stand_kp, stand_kd, stand_wkd = 200.0, 8.0, 1.0
    for _ in range(300):
        data.qfrc_applied[:] = 0.0
        for hw in range(12):
            tau = np.clip(stand_kp * (STANDING_POSE_HW[hw] - data.qpos[qadr_hw[hw]]) - stand_kd * data.qvel[vadr_hw[hw]], -leg_tau_cap, leg_tau_cap)
            data.qfrc_applied[vadr_hw[hw]] = tau
        for w in range(12, 16):
            data.qfrc_applied[vadr_hw[w]] = np.clip(-stand_wkd * data.qvel[vadr_hw[w]], -17.0, 17.0)
        mujoco.mj_step(model, data)

    mj = manifest["capabilities"]["motion_jump"]
    packer = BrainstemMotionPacker(mj["ref_joint_pos"], mj["ref_joint_vel"], mj["ref_root_quat_w"], mj["num_goal_frames"], mj["goal_frame_stride"])
    packer.reset()

    wheel_q_rel = np.zeros(4, dtype=np.float64)
    prev_wheel_dq = np.array([float(data.qvel[vadr_hw[12 + w]]) for w in range(4)], dtype=np.float64)
    wheel_q_des = np.zeros(4, dtype=np.float64)
    leg_q_des = np.array(STANDING_POSE_HW[:12], dtype=np.float64)
    cmd_queue = [(leg_q_des.copy(), wheel_q_des.copy())] * max(1, delay_5ms + 1)
    w_kp = mj["wheel_virtual_kp"]
    infer_kp, infer_kd, infer_wkd = 90.0, 6.93, 1.0

    apex_z = 0.0
    max_leg_tau = max_wheel_tau = max_abs_leg_q = max_leg_vel = max_abs_gy = 0.0
    crouch_regen = air_regen = land_regen = 0.0
    min_ww_r_land = min_ww_l_land = 99.0
    pitch_unwrapped = 0.0
    prev_q = data.qpos[3:7].copy()

    def apply_mit(kp_l, kd_l, q_des_l, kd_w, dq_cmd_w) -> float:
        nonlocal max_leg_tau, max_wheel_tau, max_leg_vel
        data.qfrc_applied[:] = 0.0
        p_sum = 0.0
        for i in range(12):
            dq_i = float(data.qvel[vadr_hw[i]])
            max_leg_vel = max(max_leg_vel, abs(dq_i))
            tau = float(np.clip(kp_l * (q_des_l[i] - data.qpos[qadr_hw[i]]) - kd_l * dq_i, -leg_tau_cap, leg_tau_cap))
            data.qfrc_applied[vadr_hw[i]] = tau
            max_leg_tau = max(max_leg_tau, abs(tau))
            p_sum += tau * dq_i
        for w in range(4):
            dq_w = float(data.qvel[vadr_hw[12 + w]])
            tau = float(np.clip(kd_w * (dq_cmd_w[w] - dq_w), -17.0, 17.0))
            data.qfrc_applied[vadr_hw[12 + w]] = tau
            max_wheel_tau = max(max_wheel_tau, abs(tau))
            p_sum += tau * dq_w
        return max(0.0, -p_sum)

    total_ticks_200hz = mj["total_policy_steps"] * 4
    dq_cmd_w = np.zeros(4, dtype=np.float64)

    for t200 in range(total_ticks_200hz):
        if t200 > 0:
            for w in range(4):
                dq_now = float(data.qvel[vadr_hw[12 + w]])
                wheel_q_rel[w] += 0.5 * (prev_wheel_dq[w] + dq_now) * 0.005
                prev_wheel_dq[w] = dq_now

        quat_wxyz = data.qpos[3:7].copy()
        pg = quat_to_proj_gravity(quat_wxyz)
        max_abs_gy = max(max_abs_gy, abs(float(pg[1])))
        apex_z = max(apex_z, float(data.qpos[2]))
        max_abs_leg_q = max(max_abs_leg_q, max(abs(float(data.qpos[qadr_hw[i]])) for i in range(12)))

        if t200 % 4 == 0:
            mf = t200 // 4
            gyro = np.asarray(data.sensor("imu_ang_vel").data, dtype=np.float64)
            q_hw = np.array([float(data.qpos[qadr_hw[i]]) for i in range(16)], dtype=np.float64)
            q_hw[12:16] = wheel_q_rel
            dq_hw = np.array([float(data.qvel[vadr_hw[i]]) for i in range(16)], dtype=np.float64)
            _, _, dec_hw = packer.step(sess, pg, gyro, quat_wxyz, q_hw, dq_hw, motion_frame=mf)
            cmd_queue.append((dec_hw[:12].copy(), dec_hw[12:16].copy()))
            if len(cmd_queue) > delay_5ms + 1:
                cmd_queue.pop(0)
        leg_q_des, wheel_q_des = cmd_queue[0]

        for w in range(4):
            dq_cmd_w[w] = float(np.clip(w_kp * (wheel_q_des[w] - wheel_q_rel[w]) / infer_wkd, -44.0, 44.0))

        t_s = t200 * 0.005
        if t_s >= t_td_est_s - 0.04:
            dr = float(np.linalg.norm(data.geom_xpos[g_fr] - data.geom_xpos[g_rr])) - 0.200
            dl = float(np.linalg.norm(data.geom_xpos[g_fl] - data.geom_xpos[g_rl])) - 0.200
            min_ww_r_land = min(min_ww_r_land, dr)
            min_ww_l_land = min(min_ww_l_land, dl)

        for sub in range(5):
            nr_w = apply_mit(infer_kp, infer_kd, leg_q_des, infer_wkd, dq_cmd_w)
            if sub == 0:
                if t_s < t_push_est_s:
                    crouch_regen = max(crouch_regen, nr_w)
                elif t_push_est_s <= t_s < t_td_est_s:
                    air_regen = max(air_regen, nr_w)
                else:
                    land_regen = max(land_regen, nr_w)
            mujoco.mj_step(model, data)
            dquat = quat_mul(quat_conj(prev_q), data.qpos[3:7].copy())
            if dquat[0] < 0:
                dquat = -dquat
            pitch_unwrapped += 2.0 * math.atan2(dquat[2], dquat[0])
            prev_q = data.qpos[3:7].copy()

    pg_land = quat_to_proj_gravity(data.qpos[3:7].copy())
    land_up = float(-pg_land[2])

    blend_entry_pose = leg_q_des.copy()
    for bstep in range(mj["blend_steps"] + 1):
        lin = min(1.0, max(0.0, bstep / mj["blend_steps"]))
        s = lin * lin * (3.0 - 2.0 * lin)
        q_l = blend_entry_pose + (np.array(STANDING_POSE_HW[:12]) - blend_entry_pose) * s
        kp_l = infer_kp + (stand_kp - infer_kp) * s
        kd_l = infer_kd + (stand_kd - infer_kd) * s
        for _ in range(4):
            for sub in range(5):
                nr_w = apply_mit(kp_l, kd_l, q_l, stand_wkd, np.zeros(4))
                if sub == 0:
                    land_regen = max(land_regen, nr_w)
                mujoco.mj_step(model, data)

    for _ in range(50):
        for _ in range(20):
            apply_mit(stand_kp, stand_kd, STANDING_POSE_HW[:12], stand_wkd, np.zeros(4))
            mujoco.mj_step(model, data)

    end_pg = quat_to_proj_gravity(data.qpos[3:7].copy())
    end_up = float(-end_pg[2])
    end_z = float(data.qpos[2])
    pitch_deg = math.degrees(pitch_unwrapped)
    res = {
        "pitch_deg": pitch_deg, "apex_z": apex_z, "land_up": land_up, "end_z": end_z, "end_up": end_up,
        "leg_tau": max_leg_tau, "wheel_tau": max_wheel_tau, "max_leg_q": max_abs_leg_q, "max_leg_vel": max_leg_vel,
        "ww_r_land_mm": min_ww_r_land * 1000.0, "ww_l_land_mm": min_ww_l_land * 1000.0,
        "max_gy": max_abs_gy, "crouch_regen": crouch_regen, "air_regen": air_regen, "land_regen": land_regen,
    }
    print(
        f"[{label}] pitch={pitch_deg:.1f}deg apex={apex_z:.3f}m up={end_up:.3f} "
        f"legT={max_leg_tau:.1f}Nm whlT={max_wheel_tau:.2f}Nm maxQ={max_abs_leg_q:.3f} "
        f"maxV={max_leg_vel:.2f} wwL(R/L)={res['ww_r_land_mm']:.0f}/{res['ww_l_land_mm']:.0f}mm "
        f"Reg(c/a/l)={crouch_regen:.0f}/{air_regen:.0f}/{land_regen:.0f}W"
    )
    return res


def main():
    src_npz = SRC_NPZ
    if "--motion-npz" in sys.argv:
        src_npz = Path(sys.argv[sys.argv.index("--motion-npz") + 1])

    audit_only = "--audit-only" in sys.argv
    if audit_only:
        cand = sys.argv[sys.argv.index("--audit-only") + 1]
        src_onnx = Path(cand)
        out_dir = REPO_ROOT / "tmp_pkg_v4"
    else:
        skip = set()
        if "--motion-npz" in sys.argv:
            skip.add(sys.argv.index("--motion-npz") + 1)
        pos_args = [a for i, a in enumerate(sys.argv[1:], start=1) if i not in skip and not a.startswith("-")]
        cand = pos_args[0] if pos_args else "v4_r1"
        src_onnx = Path(cand) if Path(cand).exists() else (REPO_ROOT / f"eval_sim2real_{cand}" / "policy_motion.onnx")
        out_dir = DEFAULT_PKG_DIR

    model_onnx = out_dir / "model.onnx"
    sha = strip_policy_onnx(src_onnx, model_onnx)
    T, ref_jp, ref_jv, ref_bq = extract_and_verify_motion(src_onnx, src_npz)

    # Estimate phase timing from reference NPZ (crouch bottom & touchdown)
    npz = np.load(str(src_npz))
    rz = np.asarray(npz["root_pos_w"][:, 2])
    ts = np.arange(len(rz)) * 0.02
    k_lo_approx = int(np.argmax(rz[: int(0.8 * len(rz))]))
    # Walk backwards from apex to find liftoff (vz peaking) & forwards to touchdown (z < 0.45 after apex)
    k_td_approx = next((k for k in range(k_lo_approx, len(rz)) if rz[k] < 0.50), int(0.65 * len(rz)))
    k_bot = int(np.argmin(rz[:k_lo_approx]))
    t_push_est = float(ts[max(1, k_bot - 4)])
    t_td_est = float(ts[k_td_approx])
    print(f"[TIMING EST] T={T} ({ts[-1]:.2f}s), t_push_est={t_push_est:.2f}s, t_td_est={t_td_est:.2f}s")

    sess = ort.InferenceSession(str(model_onnx), providers=["CPUExecutionProvider"])
    max_abs_raw_guard = check_shadow_guard(sess, ref_jp, ref_jv, ref_bq)

    manifest = {
        "schema_version": 2,
        "name": "thunder_backflip_v4",
        "description": "Thunder V5 standing backflip v4 low-apex wide-clearance soft-land",
        "kind": "custom",
        "robot": "thunder_v4",
        "joint_order": ONNX_JOINT_NAMES,
        "model": {"file": "model.onnx", "sha256": sha, "step_dt_s": 0.02},
        "kinematics": {
            "standing_pose": STANDING_POSE_HW,
            "sitting_pose": SITTING_POSE_HW,
            "stand_up_counts": 150,
            "sit_down_counts": 150,
        },
        "inputs": [{
            "tensor": "obs",
            "history": {"length": 5, "layout": "term_major", "order": "oldest_first", "padding": "repeat_first"},
            "clip": None,
            "obs": [
                "gravity",
                {"source": "gyro_rad_s", "scale": 1.0},
                {"source": "joint_pos_rel", "subset": "all16", "scale": 1.0},
                {"source": "joint_vel", "scale_per_group": [1.0, 1.0, 1.0, 1.0]},
                "last_action",
            ],
            "tail_obs": ["motion_goal_window", "motion_anchor_ori_b"],
        }],
        "outputs": {"action_tensor": "actions"},
        "action_decode": {
            "scale_per_group": [0.5, 0.5, 0.5, 2.0],
            "lower_limits": [-1.8, -4.0, -4.5] * 4 + [-12.5] * 4,
            "upper_limits": [1.8, 4.0, 4.5] * 4 + [12.5] * 4,
            "leg_rate_limit_rad_s": None,
            "max_abs_raw_guard": max_abs_raw_guard,
            "zero_command_wheel_history": False,
            "force_zero_wheel_on_stop": False,
        },
        "gains": {
            "kp": {"hip": 90.0, "thigh": 90.0, "calf": 90.0},
            "kd": {"hip": 6.93, "thigh": 6.93, "calf": 6.93, "wheel": 1.0},
            "stand_kp": {"hip": 200.0, "thigh": 200.0, "calf": 200.0},
            "stand_kd": {"hip": 8.0, "thigh": 8.0, "calf": 8.0, "wheel": 1.0},
        },
        "capabilities": {
            "motion_jump": {
                "num_goal_frames": 10,
                "goal_frame_stride": 5,
                "total_policy_steps": T + 20,
                "blend_steps": 35,
                "wheel_virtual_kp": 17.0,
                "max_abs_gravity_y": 0.75,
                "landing_min_upright_cos": 0.70,
                "ref_joint_pos": ref_jp,
                "ref_joint_vel": ref_jv,
                "ref_root_quat_w": ref_bq,
            }
        },
    }

    yaml_path = out_dir / "policy.yaml"
    yaml_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    loaded_manifest = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    golden = generate_golden(sess, loaded_manifest)
    (out_dir / "golden.json").write_text(json.dumps(golden, indent=2), encoding="utf-8")

    # 5-perturbation Brainstem-exact 200Hz MuJoCo suite (+35 deg yaw)
    sweeps = [
        ("Sim2Sim-Exact", dict(yaw_deg=35.0)),
        ("Perturb +10%mass", dict(yaw_deg=35.0, mass_scale=1.10)),
        ("Perturb mu=0.45", dict(yaw_deg=35.0, friction_mu=0.45)),
        ("Perturb 100Nm", dict(yaw_deg=35.0, leg_tau_cap=100.0)),
        ("Perturb +5msDelay", dict(yaw_deg=35.0, delay_5ms=1)),
    ]
    results = {}
    for lbl, kw in sweeps:
        results[lbl] = run_mujoco_brainstem_sim(
            loaded_manifest, model_onnx, t_push_est_s=t_push_est, t_td_est_s=t_td_est, label=lbl, **kw,
        )

    nom = results["Sim2Sim-Exact"]
    if not audit_only:
        meta = {
            "name": "thunder_backflip_v4",
            "src_onnx": str(src_onnx),
            "src_npz": str(src_npz),
            "num_ref_frames": T,
            "total_policy_steps": T + 20,
            "blend_steps": 35,
            "sha256": sha,
            "sim2sim": results,
        }
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    s_gates = {
        "all_flip_and_upright": all(-375.0 <= r["pitch_deg"] <= -345.0 and r["end_up"] > 0.98 and r["land_up"] >= 0.70 for r in results.values()),
        "all_maxQ<=2.95": all(r["max_leg_q"] <= 2.95 for r in results.values()),
        "nom_maxQ<=2.85": nom["max_leg_q"] <= 2.85,
        "nom_maxV<=11.8": nom["max_leg_vel"] <= 11.8,
        "nom_ww_land>=85mm": min(nom["ww_r_land_mm"], nom["ww_l_land_mm"]) >= 85.0,
        "nom_crouch_reg<=200W": nom["crouch_regen"] <= 200.0,
        "nom_air_reg<=1500W": nom["air_regen"] <= 1500.0,
        "nom_land_reg<=1550W": nom["land_regen"] <= 1550.0,
        "nom_legT<=108": nom["leg_tau"] <= 108.0,
        "nom_whlT<=11.5": nom["wheel_tau"] <= 11.5,
    }
    print("[200Hz SIM2SIM GATES]", s_gates)
    print("ALL_SIM2SIM_GATES_PASS=", all(s_gates.values()))
    if not audit_only:
        assert s_gates["all_flip_and_upright"] and nom["max_leg_q"] < 3.08, "Critical Brainstem safety gate failed!"


if __name__ == "__main__":
    main()
