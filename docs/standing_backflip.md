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

---

## V4 Anti-Lag / Anti-Over-Rotation Upgrade (`thunder_backflip_v4_antilag`)

Real-robot telemetry (`540°` flip / `58.66 V` impact bus overvoltage vs `1918.3 W` regen) and 32-case closed-loop SysID established that during high-speed airborne rotation the onboard IMU attitude output lags unlagged gyro angular velocity by `~45–60 ms` (`13.2°` RMSE match across `540°`). Near touchdown (`t = 2.39 s`), true body pitch had already reached `390°–395°` while the lagged quaternion/projected gravity still reported behind-target (`362.5°`), causing `motion_anchor_ori_b` conditioning to keep driving backward pitch to `~540°`. Mass, inertia, CoM, torque cap, mat softness, gyro clipping, and action execution delay were ruled out.

### Architecture & Training (`dagger_antilag.py`, `models.py`, `exporter.py`, `world_model_env.py`, `supermimic_runner.py`)
- **Strict Orientation-Goal Immunity (`mask_motion_goal_ori=True`)**: Masks the trailing `60-D` normalized `motion_anchor_ori_b` slice inside `MultiEncoderAE` and `_SingleEncoderOnnx` via non-persistent `_motion_goal_mask` / `_goal_mask`, enforcing exact `0.0e+00` output sensitivity to arbitrary target-orientation perturbations.
- **Privileged-Teacher Online DAgger (`backflip/scripts/dagger_antilag.py`)**: Distills the frozen nominal teacher (`backflip/deploy_packages/thunder_backflip_v4`, unlagged observations) into the ori-masked student (`2200` GPU rollouts across `1024` environments, `beta: 1.0 -> 0.0` by step `600`, frozen obs/goal normalizers, `obs[:, :3]` lagged gravity projection with back-integrated IMU ring randomization: `20%` nominal, `55%` `15–105 ms` LPF, `25%` `20–80 ms` pure quat delay, plus `10%` 1-step closed-loop action delay).
- **Standalone Package (`backflip/deploy_packages/thunder_backflip_v4_antilag`)**: `sha256: 4a7665d9be65506a221df80102b32b1333286dea0190177952a90e64a13d020d`, deterministic golden parity `max_err = 1.44e-06` (`< 1e-4`), ori-mask invariance `0.0e+00`. The original `thunder_backflip_v4` bundle (`cce7994958f83379c2e0b49e861ee936899a4f6d8f6f4ae29b891cebe2aad58f`) remains unmodified.

### 10-Scenario Real-Robot IMU Lag & Hardware Safety Suite (`audit_antilag.py`)

| Scenario | `thunder_backflip_v4` (Status / End Pitch / SC / Land Regen) | `thunder_backflip_v4_antilag` (Status / End Pitch / Max Pitch / SC / WW All-Land / Land Regen) |
| --- | --- | --- |
| `nominal (0 ms)` | `LANDED` · `359.9°` · `0.00 mm` · `1085 W` | `LANDED` · `359.9°` · `360.5°` · `0.00 mm` · `+25.2 / +66.8 mm` · `1129 W` |
| `quat_lpf_30ms` | `MARGINAL` · `357.9°` (`max 396.3°`) · `0.00 mm` · `2864 W` | `LANDED` · `359.8°` · `360.9°` · `0.00 mm` · `+23.7 / +70.7 mm` · `961 W` |
| `quat_lpf_45ms` | `OVERFLIP` · `545.4°` · `0.00 mm` · `2523 W` | `LANDED` · `359.9°` · `360.9°` · `0.00 mm` · `+23.3 / +70.7 mm` · `939 W` |
| `quat_lpf_60ms` | `OVERFLIP` · `545.4°` · `1.33 mm` · `3437 W` | `LANDED` · `359.7°` · `361.1°` · `0.00 mm` · `+22.9 / +68.5 mm` · `1005 W` |
| `quat_lpf_80ms` | `OVERFLIP` · `545.4°` · `0.01 mm` · `3115 W` | `LANDED` · `359.9°` · `360.8°` · `0.00 mm` · `+23.2 / +72.7 mm` · `1084 W` |
| `quat_lpf_95ms` | `OVERFLIP` · `545.4°` · `1.37 mm` · `3590 W` | `LANDED` · `359.9°` · `360.7°` · `0.00 mm` · `+23.5 / +65.1 mm` · `1091 W` |
| `quat_delay_40ms_only` | `OVERFLIP` · `545.4°` · `0.00 mm` · `2384 W` | `LANDED` · `359.9°` · `360.7°` · `0.00 mm` · `+22.2 / +70.4 mm` · `934 W` |
| `quat_delay_60ms_only` | `OVERFLIP` · `545.4°` · `1.98 mm` · `4015 W` | `LANDED` · `359.8°` · `360.8°` · `0.00 mm` · `+23.1 / +71.6 mm` · `1081 W` |
| `quat_lpf_60ms+mass+10%` | `OVERFLIP` · `545.4°` · `6.50 mm` · `2859 W` | `LANDED` · `359.9°` · `360.2°` · `0.00 mm` · `+14.8 / +14.8 mm` · `1376 W` |
| `quat_lpf_45ms+act+5ms` | `OVERFLIP` · `545.4°` · `0.00 mm` · `3439 W` | `LANDED` · `360.1°` · `361.8°` · `0.00 mm` · `+26.4 / +67.2 mm` · `1973 W` |

- **Gate summary (`AUDIT4_PASS = True`)**: `10/10 LANDED` (`up = 1.000` across all 10 scenarios, vs `1/10` on shipped `thunder_backflip_v4`), `0.00 mm` self-collision across all 10, minimum non-wheel ground clearance `+16.9` to `+47.3 mm`, crouch net regen `229–254 W`, `60 ms` LPF landing regen `1005 W`.

### 200 Hz Controller Perturbation Sweeps (`thunder_backflip_v4_antilag`, `yaw = +35°`)

| Perturbation | Pitch | End Upright | Apex Z | Leg / Wheel Torque | Max \|q\| / \|dq\| | R/L Landing Rim Gap | Crouch / Air / Land Regen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Sim2Sim-Exact` | `-358.9°` | `1.000` | `0.833 m` | `109.8 Nm / 11.14 Nm` | `2.826 / 12.38` | `80 / 81 mm` | `239 / 1043 / 1437 W` |
| `+10% Mass` | `-358.8°` | `1.000` | `0.802 m` | `104.4 Nm / 12.23 Nm` | `2.855 / 12.82` | `63 / 62 mm` | `250 / 976 / 1243 W` |
| `Friction mu = 0.45` | `-360.1°` | `1.000` | `0.831 m` | `102.3 Nm / 11.16 Nm` | `2.817 / 12.34` | `81 / 84 mm` | `234 / 1072 / 1436 W` |
| `Friction mu = 0.35` | `-359.9°` | `1.000` | `0.832 m` | `117.2 Nm / 11.36 Nm` | `2.828 / 12.31` | `79 / 82 mm` | `213 / 1132 / 1509 W` |
| `Torque Cap 100 Nm` | `-359.0°` | `1.000` | `0.833 m` | `100.0 Nm / 11.14 Nm` | `2.826 / 12.38` | `80 / 81 mm` | `239 / 1041 / 1437 W` |
| `+5 ms Cmd Delay` | `-359.6°` | `1.000` | `0.807 m` | `120.0 Nm / 17.00 Nm` | `2.844 / 12.99` | `6 / 41 mm` | `291 / 2038 / 2458 W` |
| `Advisory mu = 0.30` | `-359.7°` | `1.000` | `0.843 m` | `120.0 Nm / 11.26 Nm` | `2.877 / 12.28` | `76 / 79 mm` | `206 / 1119 / 1660 W` |

### Anti-Lag Reproduction Commands

```bash
# 1. Train masked-orientation anti-lag policy via privileged-teacher DAgger (SuperMimic env)
python -u backflip/scripts/dagger_antilag.py \
  --teacher-ckpt <path/to/thunder_backflip_v4_ckpt> \
  --motion-file backflip/trajectory/thunder_v5_backflip_v4_50hz.npz \
  --out-dir <out_dir> \
  --run-name thunder_v5_backflip_sim2real_v4_antilag

# 2. Run 10-scenario IMU attitude-lag & safety audit
python backflip/scripts/audit_antilag.py backflip/deploy_packages/thunder_backflip_v4_antilag/model.onnx

# 3. Repackage anti-lag policy bundle & run 200 Hz Sim2Sim perturbation sweeps
python backflip/scripts/package_antilag.py --src-onnx <out_dir>/policy_motion.onnx
```
