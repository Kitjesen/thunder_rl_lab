# Thunder V5 Standing Backflip (`feat/standing-backflip`)

Branch: `feat/standing-backflip` · Deployment tag: `backflip-v4-deploy-20261205`

---

## Overview

End-to-end reference trajectory synthesis, Sim2Real BPTT model-based policy training, stress auditing, and deployment packaging for a **Thunder V5** 16-DoF wheeled-quadruped standing backflip (`V4`), engineered for:
- **Low DC-bus net regeneration** across crouch, liftoff/airborne tuck, and touchdown.
- **Wide ipsilateral wheel-rim clearance & soft shock-absorber landing** with zero self-collision across perturbations.
- **Standalone deployment bundle** with schema-v2 `policy.yaml`, stripped single-input `model.onnx` (`sha256: cce7994958f83379c2e0b49e861ee936899a4f6d8f6f4ae29b891cebe2aad58f`), and deterministic golden parity vectors (`golden.json`).

## Repository Additions

```text
├── docs/
│   └── standing_backflip.md                         # Engineering guide & verified audit metrics
└── backflip/
    ├── deploy_packages/thunder_backflip_v4/         # Ready-to-deploy bundle (ONNX, policy.yaml, golden.json, metadata.json)
    ├── trajectory/                                  # V4 base & slow-crouch/stand 50Hz NPZ + trajectory optimizer scripts
    ├── scripts/                                     # Packaging, evaluation, MuJoCo closed-loop audit, rendering, and train_v4_final.sh
    ├── supermimic_overlay/                          # SuperMimic patch + modified Python task/reward/learner files & Thunder V5 MJCF
    └── reports/                                     # Visual report & verified PNG curves/keyframes
```

---

## Motion & Policy Architecture

1. **V4 Reference Trajectory (`backflip/trajectory/thunder_v5_backflip_v4_50hz.npz`)**:
   - `206` frames at `50 Hz` (`4.10 s` total), derived from `thunder_v5_backflip_v4_base_50hz.npz` via quintic C2 time-warping in `build_v4_motion.py`:
     - `3.00×` slow crouch entry/hold (`max|vz| <= 0.42 m/s`, `max|dq_leg| <= 2.50 rad/s`).
     - Untouched ballistic launch and aerial core (`1.00×` time-scale).
     - Gentle post-landing stand-up window (`max|leg_q| <= 2.65 rad`).
2. **Observation, Action & Control Gains (`policy.yaml`)**:
   - `obs` (`650-D`): `5`-frame `term_major` proprioceptive history (`gravity 3 + gyro_rad_s 3 + joint_pos_rel 16 + joint_vel 16 + last_action 16` = `270-D`) + `10`-frame lookahead motion goal window (`320-D`) + yaw-zeroed body anchor orientation (`60-D`).
   - Leg PD (`kp = 90.0`, `kd = 6.93`, scale `0.5`, limits `hip ±1.8 / thigh ±4.0 / calf ±4.5 rad`, blend to `stand_kp = 200.0, stand_kd = 8.0` over `35` blend steps).
   - Wheel velocity loop (`wheel_virtual_kp = 17.0`, `kd = 1.0`, scale `2.0`, velocity cmd cap `±44.0 rad/s`, torque cap `±17.0 Nm`).
3. **Training Stabilization & Shaping (`tracking_reward.py`, `policy_learner.py`)**:
   - Added `term_penalty` (`14.0`) to BPTT/critic return computation to prevent early-termination collapse under high landing/regen shaping weights.
   - Hermite mid-step velocity/torque estimator + `max=900.0`/`max=600.0` outlier caps on landing, airborne, and per-joint regenerative braking penalties (`air_net_regen`, `net_regen_hard`, `joint_regen_hard`), body-frame roll & angular-rate plane-keeping (`off_plane`, `lr_sym`, `hip_abs`), and wheel clearance gates (`self_col`, `landing_wheel_sep`, chassis clearance).

---

## Verified Audit Results

### 1. Closed-Loop 1 kHz Controller Verification (`deploy_packages/thunder_backflip_v4`)

#### A. BLDC Torque-Speed Envelope (`DcMotor`: 120 Nm @ 17.48 rad/s leg, 17 Nm @ 40 rad/s wheel)

| Scenario | Apex Z | Crouch / Air / Land Net Regen | Max Leg / Wheel Torque | Max Leg \|q\| / \|dq\| | Max Off-Plane / Roll / Yaw | Landing Rim Gap |
| --- | --- | --- | --- | --- | --- | --- |
| Pyramidal `yaw = 0°` | `0.812 m` | `229 / 966 / 1243 W` | `101.3 Nm / 11.29 Nm` | `2.911 rad / 12.36 rad/s` | `7.64° / 5.42° / 7.54°` (end `-0.25°`) | `57.6 mm` |
| Pyramidal `yaw = 35°` | `0.816 m` | `230 / 980 / 1312 W` | `101.2 Nm / 11.27 Nm` | `2.876 rad / 14.26 rad/s` | `6.23° / 4.87° / 5.70°` | `59.7 mm` |
| Isotropic Elliptic (`0°`) | `0.808 m` | `241 / 911 / 1297 W` | `100.8 Nm / 12.08 Nm` | `2.890 rad / 14.13 rad/s` | `10.35° / 6.32° / 11.50°` (end `-0.29°`) | `36.6 mm` |

#### B. Conservative Flat 120 Nm / 17 Nm Cap (`Flat120` 1 kHz Stress Envelope)

| Scenario | Apex Z | Crouch / Air / Land Net Regen | Max Leg / Wheel Torque | Max Leg \|q\| / \|dq\| | Max Off-Plane / Roll / Yaw | Landing Rim Gap |
| --- | --- | --- | --- | --- | --- | --- |
| Pyramidal `yaw = 0°` | `0.824 m` | `229 / 1040 / 1957 W` | `102.0 Nm / 11.40 Nm` | `2.843 rad / 12.37 rad/s` | `7.15° / 4.32° / 6.95°` (end `+0.24°`) | `72.0 mm` (`86.3 mm` cushion) |
| Pyramidal `yaw = 35°` | `0.829 m` | `230 / 1042 / 2255 W` | `116.6 Nm / 11.09 Nm` | `2.813 rad / 12.44 rad/s` | `5.97° / 3.87° / 5.98°` | `70.5 mm` |
| Isotropic Elliptic (`0°`) | `0.819 m` | `241 / 970 / 1981 W` | `108.2 Nm / 11.92 Nm` | `2.814 rad / 12.23 rad/s` | `9.76° / 5.88° / 10.50°` | `69.0 mm` |

> Note: Under flat `120 Nm` PD clamping in CPU MuJoCo, `~4–6 ms` of `rl_calf` rear touchdown impact briefly peaks at `1.96–2.26 kW`; enforcing the physical BLDC torque-speed curve reduces all 3 closed-loop cones/orientations to `911–980 W` airborne and `1243–1312 W` landing.

### 2. Five-Perturbation 200 Hz Closed-Loop Suite (`yaw = +35°`)

| Perturbation | Pitch | End Upright | Apex Z | Leg / Wheel Torque | Max \|q\| / \|dq\| | R/L Landing Rim Gap | Crouch / Air / Land Regen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Sim2Sim-Exact` | `-359.0°` | `1.000` | `0.829 m` | `116.6 Nm / 11.09 Nm` | `2.813 / 12.44` | `77 / 76 mm` | `219 / 1042 / 2094 W` |
| `+10% Mass` | `-359.0°` | `1.000` | `0.800 m` | `103.6 Nm / 11.64 Nm` | `2.839 / 12.82` | `60 / 59 mm` | `246 / 1000 / 1604 W` |
| `Friction mu = 0.45` | `-359.0°` | `1.000` | `0.829 m` | `116.6 Nm / 11.09 Nm` | `2.813 / 12.44` | `77 / 76 mm` | `219 / 1042 / 2094 W` |
| `Torque Cap 100 Nm` | `-359.0°` | `1.000` | `0.829 m` | `100.0 Nm / 11.09 Nm` | `2.812 / 12.44` | `77 / 76 mm` | `219 / 1039 / 2058 W` |
| `+5 ms Cmd Delay` | `-358.9°` | `1.000` | `0.823 m` | `120.0 Nm / 17.00 Nm` | `2.812 / 13.49` | `15 / 57 mm` | `232 / 1929 / 3066 W` |

### 3. Seven-Scenario 50 Hz Sim2Real Stress Suite (`32 envs/scenario`, MuJoCo-Warp)

| Scenario | Survival | Self-Col | Leg / Wheel Torque | Non-Wheel Min Z | Nose Min Z | Wheel Rim Gap | Off-Plane / Pitch | Crouch / Air / Land Regen | Energy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `nominal_clean` | `1.00` | `0.00 mm` | `100.5 Nm / 11.02 Nm` | `+42.0 mm` | `86.6 mm` | `29.3 mm` | `5.53° / -359.36°` | `200 / 435 / 856 W` | `197.8 J` |
| `voltage_sag_100nm` | `1.00` | `0.00 mm` | `95.2 Nm / 12.98 Nm` | `+42.8 mm` | `88.5 mm` | `26.2 mm` | `4.55° / -359.24°` | `224 / 483 / 1013 W` | `235.2 J` |
| `wheel_sag_12nm` | `1.00` | `0.00 mm` | `98.6 Nm / 12.00 Nm` | `+35.8 mm` | `87.0 mm` | `29.3 mm` | `8.57° / -359.15°` | `190 / 418 / 1256 W` | `218.2 J` |
| `slick_floor_mu045` | `1.00` | `0.00 mm` | `98.1 Nm / 9.14 Nm` | `+35.7 mm` | `90.3 mm` | `33.5 mm` | `5.95° / -359.63°` | `166 / 464 / 975 W` | `229.8 J` |
| `heavy_payload_plus10pct` | `1.00` | `0.00 mm` | `120.0 Nm / 15.89 Nm` | `+22.9 mm` | `22.9 mm` | `18.6 mm` | `8.24° / -359.39°` | `203 / 382 / 1282 W` | `238.7 J` |
| `noisy_full_dr` | `1.00` | `0.00 mm` | `99.3 Nm / 9.35 Nm` | `+40.6 mm` | `92.2 mm` | `28.5 mm` | `8.12° / -359.53°` | `178 / 516 / 1092 W` | `214.2 J` |
| `heavy_delay_15ms` | `1.00` | `0.00 mm` | `97.1 Nm / 17.00 Nm` | `+40.2 mm` | `85.9 mm` | `30.6 mm` | `3.52° / -359.10°` | `217 / 149 / 944 W` | `176.2 J` |

---

## Reproduction Commands

```bash
# 1. Regenerate V4 trajectory from base trajectory + audit metadata
python backflip/trajectory/build_v4_motion.py

# 2. Verify packaged deploy bundle in closed-loop 1 kHz / 200 Hz MuJoCo (Flat120 cap)
python backflip/scripts/audit3_diag.py backflip/deploy_packages/thunder_backflip_v4

# 3. Re-strip & package an unstripped exported ONNX checkpoint + run 5-perturbation suite
python backflip/scripts/build_jump_package_v4.py <path/to/eval_out_or_policy_dir>

# 3. Retrain & evaluate with SuperMimic overlay applied
# Copy source/thunder_lab3/assets/thunder/meshes/*.STL -> <supermimic>/src/supermimic/assets/thunder_v5/meshes/
# Apply backflip/supermimic_overlay/supermimic_changes.patch (+ new thunder_v5.py & thunder_v5.xml)
bash backflip/scripts/train_v4_final.sh
```
