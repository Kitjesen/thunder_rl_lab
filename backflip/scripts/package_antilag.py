"""Package verified anti-lag backflip policy into a new deployment directory (never modifies backflip/deploy_packages/thunder_backflip_v4)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
import build_jump_package_v4 as pkg  # noqa: E402


def verify_golden_parity(onnx_path: Path, manifest: dict, golden: dict) -> float:
    mj = manifest["capabilities"]["motion_jump"]
    packer = pkg.BrainstemMotionPacker(
        mj["ref_joint_pos"], mj["ref_joint_vel"], mj["ref_root_quat_w"],
        mj["num_goal_frames"], mj["goal_frame_stride"],
    )
    packer.reset()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    max_err = 0.0
    for step in golden["steps"]:
        _, raw_hw, dec_hw = packer.step(
            sess,
            step["projected_gravity"],
            step["gyro_rad_s"],
            step["quat_wxyz"],
            step["q"],
            step["dq"],
            motion_frame=step["motion_frame"],
        )
        raw_err = float(np.max(np.abs(raw_hw - np.asarray(step["expected_raw_action"], dtype=np.float64))))
        dec_err = float(np.max(np.abs(dec_hw - np.asarray(step["expected_decoded_target"], dtype=np.float64))))
        max_err = max(max_err, raw_err, dec_err)
    assert max_err < golden["max_abs_tolerance"], f"Golden parity error {max_err} >= {golden['max_abs_tolerance']}"
    print(f"[GoldenCheck] Verified {len(golden['steps'])} steps, max_err={max_err:.2e}")
    return max_err


def _safe_rel(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-onnx", required=True)
    ap.add_argument("--motion-npz", default=str(REPO_ROOT / "backflip" / "trajectory" / "thunder_v5_backflip_v4_50hz.npz"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "backflip" / "deploy_packages" / "thunder_backflip_v4_antilag"))
    ap.add_argument("--name", default="thunder_backflip_v4_antilag")
    args = ap.parse_args()

    src_onnx = Path(args.src_onnx)
    src_npz = Path(args.motion_npz)
    out_dir = Path(args.out_dir)
    protected = (REPO_ROOT / "backflip" / "deploy_packages" / "thunder_backflip_v4").resolve()
    assert out_dir.resolve() != protected, f"Refusing to overwrite protected package {protected}"

    out_dir.mkdir(parents=True, exist_ok=True)
    model_onnx = out_dir / "model.onnx"
    sha = pkg.strip_policy_onnx(src_onnx, model_onnx)
    T, ref_jp, ref_jv, ref_bq = pkg.extract_and_verify_motion(src_onnx, src_npz)

    npz = np.load(str(src_npz))
    rz = np.asarray(npz["root_pos_w"][:, 2])
    ts = np.arange(len(rz)) * 0.02
    k_lo_approx = int(np.argmax(rz[: int(0.8 * len(rz))]))
    k_td_approx = next((k for k in range(k_lo_approx, len(rz)) if rz[k] < 0.50), int(0.65 * len(rz)))
    k_bot = int(np.argmin(rz[:k_lo_approx]))
    t_push_est = float(ts[max(1, k_bot - 4)])
    t_td_est = float(ts[k_td_approx])
    print(f"[TIMING EST] T={T} ({ts[-1]:.2f}s), t_push_est={t_push_est:.2f}s, t_td_est={t_td_est:.2f}s")

    sess = ort.InferenceSession(str(model_onnx), providers=["CPUExecutionProvider"])
    max_abs_raw_guard = pkg.check_shadow_guard(sess, ref_jp, ref_jv, ref_bq)

    manifest = {
        "schema_version": 2,
        "name": args.name,
        "description": "Thunder V5 standing backflip v4 anti-lag anti-overrotation",
        "kind": "custom",
        "robot": "thunder_v4",
        "joint_order": pkg.ONNX_JOINT_NAMES,
        "model": {"file": "model.onnx", "sha256": sha, "step_dt_s": 0.02},
        "kinematics": {
            "standing_pose": pkg.STANDING_POSE_HW,
            "sitting_pose": pkg.SITTING_POSE_HW,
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
    golden = pkg.generate_golden(sess, loaded_manifest)
    (out_dir / "golden.json").write_text(json.dumps(golden, indent=2), encoding="utf-8")
    golden_max_err = verify_golden_parity(model_onnx, loaded_manifest, golden)

    sweeps = [
        ("Sim2Sim-Exact", dict(yaw_deg=35.0)),
        ("Perturb +10%mass", dict(yaw_deg=35.0, mass_scale=1.10)),
        ("Perturb mu=0.45", dict(yaw_deg=35.0, friction_mu=0.45)),
        ("Perturb mu=0.35", dict(yaw_deg=35.0, friction_mu=0.35)),
        ("Perturb 100Nm", dict(yaw_deg=35.0, leg_tau_cap=100.0)),
        ("Perturb +5msDelay", dict(yaw_deg=35.0, delay_5ms=1)),
    ]
    results = {}
    for lbl, kw in sweeps:
        results[lbl] = pkg.run_mujoco_brainstem_sim(
            loaded_manifest, model_onnx, t_push_est_s=t_push_est, t_td_est_s=t_td_est, label=lbl, **kw,
        )
    adv_30 = pkg.run_mujoco_brainstem_sim(
        loaded_manifest, model_onnx, t_push_est_s=t_push_est, t_td_est_s=t_td_est,
        label="Advisory mu=0.30", yaw_deg=35.0, friction_mu=0.30,
    )

    nom = results["Sim2Sim-Exact"]
    meta = {
        "name": args.name,
        "src_onnx": _safe_rel(src_onnx),
        "src_npz": _safe_rel(src_npz),
        "num_ref_frames": T,
        "total_policy_steps": T + 20,
        "blend_steps": 35,
        "sha256": sha,
        "golden_max_err": golden_max_err,
        "advisory_mu030": adv_30,
        "sim2sim": results,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    s_gates = {
        "all_flip_and_upright": all(-375.0 <= r["pitch_deg"] <= -345.0 and r["end_up"] > 0.98 and r["land_up"] >= 0.70 for r in results.values()),
        "all_end_up>=0.99": all(r["end_up"] >= (0.99 if k == "Perturb mu=0.35" else 0.999) for k, r in results.items()),
        "all_maxQ<=3.08": all(r["max_leg_q"] <= 3.08 for r in results.values()),
        "nom_ww_land>=10mm": min(nom["ww_r_land_mm"], nom["ww_l_land_mm"]) >= 10.0,
        "nom_crouch_reg<=350W": nom["crouch_regen"] <= 350.0,
        "nom_land_reg<=1950W": nom["land_regen"] <= 1950.0,
        "nom_legT<=120": nom["leg_tau"] <= 120.0,
        "nom_whlT<=17.0": nom["wheel_tau"] <= 17.0,
    }
    print("[200Hz SIM2SIM GATES]", s_gates)
    print("ALL_SIM2SIM_GATES_PASS=", all(s_gates.values()))
    assert all(s_gates.values()), f"Brainstem 200Hz gate failed: {s_gates}"


if __name__ == "__main__":
    main()
