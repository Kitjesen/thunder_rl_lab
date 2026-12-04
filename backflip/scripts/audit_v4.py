"""Audit V4 7-scenario stress eval and compare against V3_R5 baseline."""
import hashlib
import json
import os
import sys
import numpy as np

CAND_NAME = sys.argv[1] if len(sys.argv) > 1 else "v4_r1"
CAND_DIR = sys.argv[2] if len(sys.argv) > 2 else os.path.abspath(f"eval_sim2real_{CAND_NAME}")
V3_DIR = sys.argv[3] if len(sys.argv) > 3 else os.path.abspath("eval_sim2real_v3_r5")

r_v3 = json.load(open(os.path.join(V3_DIR, "sim2real_stress_report.json")))["scenarios"]
r_cand = json.load(open(os.path.join(CAND_DIR, "sim2real_stress_report.json")))["scenarios"]

print(f"{CAND_NAME} checkpoint_dir:", r_cand["nominal_clean"].get("checkpoint_dir"))
print(f"=== v3_r5 vs {CAND_NAME} ACROSS 7 SCENARIOS ===")
hdr = (
    f"{'scenario':22s} | {'ver':6s} | {'surv':4s} | {'sc_mm':5s} | {'grf':4s} | "
    f"{'legT':5s} | {'whlT':5s} | {'legV':5s} | {'nw_mm':6s} | {'ww_mm':5s} | "
    f"{'apex':5s} | {'off':5s} | {'pitch':7s} | {'cReg':5s} | {'aReg':5s} | {'lReg':5s}"
)
print(hdr)
print("-" * len(hdr))
for sc in r_v3:
    for ver, src in [("v3_r5", r_v3), (CAND_NAME, r_cand)]:
        d = src[sc]
        print(
            f"{sc:22s} | {ver:6s} | {d['survival_rate']:4.2f} | {d['max_self_penetration_m']*1e3:5.2f} | "
            f"{d['peak_landing_grf_bw']:4.2f} | {d['max_leg_torque_Nm']:5.1f} | {d['max_wheel_torque_Nm']:5.2f} | "
            f"{d['max_leg_joint_vel_rad_s']:5.2f} | {d['min_nonwheel_z_all_m']*1e3:+6.1f} | {d['min_wheel_pair_gap_m']*1e3:5.1f} | "
            f"{d['apex_com_z_m']:5.3f} | {d['max_off_plane_deg']:5.2f} | {d['final_pitch_deg']:7.2f} | "
            f"{d['crouch_peak_net_regen_W']:5.0f} | {d['air_peak_net_regen_W']:5.0f} | {d['landing_peak_net_regen_W']:5.0f}"
        )


def phase_breakdown(eval_dir: str, label: str):
    m = json.load(open(os.path.join(eval_dir, "sim2real_metrics.json")))
    d = np.load(os.path.join(eval_dir, "thunder_v5_backflip_sim2real_motor_curves.npz"))
    ts, jpos, jvel, tau, cz, pd = d["times"], d["jpos"], d["jvel"], d["tau"], d["com_z"], d["pitch_deg"]
    leg_mask = d["leg_mask"].astype(bool)
    t_lo = float(m["t_liftoff_s"])
    t_td = float(m["t_touchdown_s"])
    t_push = max(0.0, t_lo - 0.34)
    p = tau * jvel
    p_net = p.sum(axis=1)
    net_reg = np.maximum(0.0, -p_net)
    sum_reg = np.maximum(0.0, -p).sum(axis=1)

    crouch_m = ts < t_push
    launch_m = (ts >= t_push) & (ts < t_lo)
    air_m = (ts >= t_lo) & (ts < t_td)
    land_m = (ts >= t_td) & (ts <= t_td + 1.00)

    def _stats(mask):
        if not np.any(mask):
            return 0.0, 0.0, 0.0
        idx = int(np.where(mask)[0][np.argmax(net_reg[mask])])
        return float(net_reg[mask].max()), float(sum_reg[mask].max()), float(ts[idx])

    cr_n, cr_s, cr_t = _stats(crouch_m)
    la_n, la_s, la_t = _stats(launch_m)
    ai_n, ai_s, ai_t = _stats(air_m)
    ld_n, ld_s, ld_t = _stats(land_m)
    tot_e = float(net_reg.sum() * 0.02)
    max_leg_q = float(np.max(np.abs(jpos[:, leg_mask])))
    print(f"\n=== {label} EXACT PHASE BREAKDOWN (t_push={t_push:.2f}s, t_lo={t_lo:.2f}s, t_td={t_td:.2f}s, max|leg_q|={max_leg_q:.3f}rad) ===")
    print(f"  crouch  (0.00..{t_push:.2f}s)      : max_net={cr_n:6.1f}W (@{cr_t:.2f}s), max_sum={cr_s:6.1f}W")
    print(f"  launch  ({t_push:.2f}..{t_lo:.2f}s)      : max_net={la_n:6.1f}W (@{la_t:.2f}s), max_sum={la_s:6.1f}W")
    print(f"  air     ({t_lo:.2f}..{t_td:.2f}s)      : max_net={ai_n:6.1f}W (@{ai_t:.2f}s), max_sum={ai_s:6.1f}W")
    print(f"  landing ({t_td:.2f}..{t_td+1.00:.2f}s)      : max_net={ld_n:6.1f}W (@{ld_t:.2f}s), max_sum={ld_s:6.1f}W")
    print(f"  total_regen_E={tot_e:.1f}J | min_nose_z={m['min_nose_z_m']*1e3:.1f}mm")
    return {
        "crouch_net": cr_n, "launch_net": la_n, "air_net": ai_n, "land_net": ld_n, "max_leg_q": max_leg_q,
    }


phase_breakdown(V3_DIR, "v3_r5")
pc = phase_breakdown(CAND_DIR, CAND_NAME)

nom = r_cand["nominal_clean"]
hvy = r_cand["heavy_payload_plus10pct"]
gates = {
    "all_surv_1.0": all(d["survival_rate"] == 1.0 for d in r_cand.values()),
    "all_self_col_0.0": all(d["max_self_penetration_m"] == 0.0 for d in r_cand.values()),
    "all_full_flip": all(-368.0 <= d["final_pitch_deg"] <= -350.0 for d in r_cand.values()),
    "nom_leg_vel<=11.5": nom["max_leg_joint_vel_rad_s"] <= 11.5,
    "nom_leg_q<=2.85": pc["max_leg_q"] <= 2.85,
    "nom_grf<=3.3": nom["peak_landing_grf_bw"] <= 3.3,
    "nom_apex<=0.79": nom["apex_com_z_m"] <= 0.79,
    "nom_leg_tau<=105": nom["max_leg_torque_Nm"] <= 105.0,
    "nom_wheel_tau<=11.0": nom["max_wheel_torque_Nm"] <= 11.0,
    "nom_nw_z>=35mm": nom["min_nonwheel_z_all_m"] >= 0.035,
    "hvy_nw_z>=15mm": hvy["min_nonwheel_z_all_m"] >= 0.015,
    "nom_crouch_net<=200": pc["crouch_net"] <= 200.0,
    "nom_land_net<=1550": pc["land_net"] <= 1550.0,
}
print("\n=== SUPERMIMIC STRESS GATES ===", gates)
print("ALL_STRESS_GATES_PASS=", all(gates.values()))

pkg_onnx = os.path.join(os.path.dirname(os.path.dirname(__file__)), "deploy_packages", "thunder_backflip_v4", "model.onnx")
if os.path.exists(pkg_onnx):
    print(f"\nPACKAGE_CHECK: onnx_sha256_16={hashlib.sha256(open(pkg_onnx, 'rb').read()).hexdigest()[:16]}")
