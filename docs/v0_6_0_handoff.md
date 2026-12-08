# Thunder V5 All-Elbow (`>>`) `v0.6.0` Release & Training Handoff

- **Version / Schema**: `0.6.0` / `thunder_elbow_v0_6_0`
- **Branch**: `feat/elbow-pose-043` (`d:\DOSO\reinfore\thunder_rl_lab_elbow` ↔ `westd:/root/autodl-tmp/thunder_rl_lab_elbow`)
- **Verification**:
  - Local Windows offline suite: **53/53 PASS** (`unittest` + `pytest tests/test_friction_randomization.py`)
  - Remote `westd` full IsaacLab/Newton CPU suite (`CUDA_VISIBLE_DEVICES=""`): **156/156 `unittest` + 2/2 friction = 158/158 PASS** (`10.9 s`)
  - Exact L/R sagittal symmetry (`ThunderSymmetry`) and static triangle budget (`< 500k` tris) verified.

---

## 1. Unified `v0.6.0` Changes (Merged Across Both Sessions)

### A. 19-Terrain 32-Column High-Realism Terrain Suite (`terrain.py`, `terrain_builders.py`, `config.py`)
Retired low-value `offset_pavers` and `shallow_gutter` from `fresh_terrain_cfg()` (builders kept for backward compatibility) and upgraded the remaining 19 terrains across 32 columns:

| Terrain | Cols | `v0.6.0` Spec |
|---|---:|---|
| `pyramid_stairs_inv` | **6** | GB `5–25 cm × 26–30 cm` exact watertight stairs (restored from 4→6 cols) |
| `pyramid_stairs` | **3** | GB `5–25 cm × 26–30 cm` downstairs (2→3 cols, full bidirectional `[-0.75, +0.85]`) |
| `wide_stairs_up` / `wide_stairs_down` | **3 / 1** | `6–25 cm × 35–95 cm` (bridges 40–65 cm resonance through 70–95 cm stone plazas) |
| `irregular_stairs` | **2** | Per-tile randomized 5-step variable treads (`26–96 cm`) + `±12%` height jitter up to `23 cm` |
| `flat` | **3** | Restored 2→3 cols for thermal/standing/wheel-fight/high-speed reversal polish |
| `hf_pyramid_slope_inv` / `hf_pyramid_slope` | **2 / 1** | Smooth + rough up to `40°`, physically climbable slope friction floor `≥ 1.00` |
| `slope_bridge` | **1** | `+X` banked steep ramp-bridge (`8–28°`), `-X` sharp garage V-crest (`±28°`) + V-valley trough |
| `skew_threshold` | **1** | `+X` opposite-skewed speed bumps (`0–25°`, `2.5–10 cm`), `-X` 5-ridge `44 cm` washboard ripples |
| `deep_trench` | **1** | Unified `6–24 cm` width × `6–15 cm` depth recessed gutters/trenches |
| `split_curb_rubble` | **1** | `+X` half-on-curb (`5–18 cm`), `-X` `5×6` true 3D tilted faceted rock garden (`±14°` inclined tops) |
| `single_curb_step` | **1** | `5–24 cm` sharp urban curb |
| `crossfall` | **1** | `2–15°` side-slope camber |
| `ramp_stair_split_up` / `_down` | **1 / 1** | Left/right asymmetric split ramp-stair (`5–20 cm`) |
| `boxes` / `random_rough` / `wave` | **1 / 1 / 1** | Bounded `≤ 20 cm` drop boxes, multiscale rough, moguls wave |

### B. Torque, Thermal, Wheel-Fight, Hill-Hold & Kinematic Unlocks (`mdp/terms.py`, `env_cfg.py`, `config.py`)
1. **120 Nm Hard-Leg Soft Wall (`leg_torque_excess_l2`)**: `threshold=80 Nm, scale=20 Nm, weight=-1.5, max_penalty=8.0` (`-6.0/step` at 120 Nm, `0.0` below 80 Nm; exact L/R mirror invariant).
2. **Standing Hip Thermal Relief**: `FRESH_SMOOTH_HIP_TORQUE_SCALE = 12.0` (`-3.6e-4`), `FRESH_STAND_HIP_TORQUE_SCALE = 25.0` (`-7.5e-4`), plus `FRESH_HIP_SMOOTH_DEADBAND_RAD = 0.045` (`±2.58°`) strictly on `SMOOTH_ROLLING_TERRAINS` + local flat landings (stairs & crossfall 100% exempt; L/R symmetry & outward/over-inward walls intact).
3. **Flat Wheel Fighting Linear Power Guard & Standing Wheel Relief**: `FRESH_WHEEL_OPPOSING_BRAKE_POWER_SCALE = 100.0` (`-0.025/W`, cap `80 W`) using exact axis/mirror-invariant power decomposition (`neg_w` on level/uphill steady cruise; `min(pos_w, neg_w)` on downhill slopes & decel so clean 4-wheel gravity braking pays `0.0`), plus `FRESH_WHEEL_STAND_TORQUE_SCALE = 15.0` on level standing (`|g_x| ≤ 0.08`, slopes exempt).
4. **Zero-Cmd Hill-Hold Wheel Lock**: `stair_wheel_lock_l2` locks wheels bidirectionally (`hill_hold_scale = 8.0`, deadband `0.02 m/s`) across `HILL_HOLD_TERRAINS` whenever `||cmd|| < 0.05`.
5. **Reverse-Climb & Lateral-Stair Kinematic Unlocks**:
   - `calf_backward_splay_l2`: relaxes `min_calf_fwd_deg` to `-20°` strictly when `cmd_vx < -0.10`.
   - `wheel_backward_retreat_l2`: relaxes `max_behind_hip_m` to `0.28 m` strictly when `cmd_vx < -0.10`.
   - `rough_double_flight_penalty`: avoids false descending multiplier during reverse climb.
   - `FRESH_HIP_WALL_LATERAL_FLOOR = 0.06` & `FRESH_HIP_LATERAL_L2_SCALE = 0.06`: unlocks lateral crab stairs (`E12`) & narrow-landing 90° turns (`D9/E1/E14`) while holding straight lock `1.0x`.

### C. Commands, High-Speed Agility, Curriculum & Sim2Real DR (`commands.py`, `mdp/randomization.py`, `config.py`)
1. **High-Speed Aggressive Bursts Enabled**: `ENABLE_AGGRESSIVE_BURSTS = True` (`prob = 0.22`, `1.2–2.5 s`, active on `flat/boxes/random_rough/slopes/slope_bridge/crossfall/skew_threshold/wave`), adding a 5th moving regime (**fast lateral step-reversal** `vy` instant flip at `65–100%`) alongside hard E-stop, zero-pause longitudinal reversal, sprint launch, S-turn yaw-whip, and yaw spin.
2. **L9 Blind Student Retention Protection**:
   - Upstairs tiles (`STAIRS_UP_TERRAINS`) start moving forward (`vx ≥ 0.25`) instead of backward pit starts, and pit-start omni uses diagonal forward climb (mid-episode drills all 3 omni modes + E-stop + instant reverse retreat + `0.75–1.35 rad/s` brisk spot-yaw).
   - Downstairs tiles (`STAIRS_DOWN_TERRAINS`) preserve full bidirectional `(-0.75, +0.85) m/s` from `t = 0`.
   - `had_disruptive_burst` → `demote_exempt_mask` in `compute_terrain_level_updates`: mid-episode burst/omni episodes never falsely demote as `stalled`, while falls (`terminated=True`) still demote normally.
   - Oblique stair entry expanded to `±35°` (`prob = 0.18`, ramp-stair `±20°`).
3. **Stronger Sim2Real DR**:
   - `BASE_MASS_ADD_RANGE_KG = (-3.0, 12.0)` (up to `+12 kg` heavy payload)
   - `BODY_COM_Y_RANGE_M = (-0.06, 0.06)` (`±6 cm` lateral payload shift)
   - `PER_SHAPE_FRICTION_JITTER_RANGE = (0.85, 1.15)` (`±15%` per-wheel traction asymmetry)
   - `UPHILL_SLOPE_LOW_FRICTION_RANGE = (1.00, 1.25)` (`1.00 × 0.85 = 0.850 > tan(40°) = 0.839`) and `slope_bridge` added to `uphill_slope_terrains`.
4. **Warmstart Schedule**: `WARMSTART_ENTROPY_COEF_INIT = 0.0035`, `WARMSTART_MAX_LEARNING_RATE = 2.5e-4`, anneal window `[500, 2200]` local iters.

---

## 2. Pre-`v0.6.0` Baseline (`v0.5.8 model_2000.pt`) on New 20-Case Gate

Run via `python scripts/sim/audit_sim2real_v060_gate.py <policy.onnx> --label <name>`:

- **Warmstart Base**: `v0.5.8 model_2000.pt` (`NOISY L0/L7/L9 = 8/8 · 7/8 · 6/8`, 36/36 long-tread stairs, `Mean reward = 46.75`).
- **`v0.5.8 m2000` Baseline Weaknesses Targeted by `v0.6.0`**:
  - `T1_stand_thermal`: `front_hip = 8.58 Nm`, `rear_hip = 13.40 Nm`, `wheel_stand = 0.794 Nm` → **target: `≤ 3.5 / ≤ 9.5 / ≤ 0.25 Nm`**
  - `T2_flat_wheel_fight`: `fight_w = 19.3 W` → **target: `≤ 5 W`**
  - `H2_ramp28_hill_hold`: `hold_drift = 0.271 m` → **target: `≤ 0.08 m`**
  - Peak leg torque `≥ 110 Nm`: **15 frames across 8 scenes** (`D2/S2/S3 = 120.0 Nm`, `D1/G4 = 116.3 Nm`, `S1 = 118.3 Nm`) → **target: `< 105 Nm`, 0 frames at 120 Nm**
  - `S1_s2r_up_22cm` (+10 kg + 4 cm lat CoM + 40 ms lag + 2° IMU + dry friction): `nw = 40, bly = 40, max_x = 2.13 m` → **target: full climb `> 3.5 m`, `bly = 0`**

---

## 3. Ready-to-Run GPU 0 Warmstart Launch Command (`westd`)

> **GPU Safety**: Always pin `CUDA_VISIBLE_DEVICES=0`. **NEVER touch GPU 1** (`thunder_vision_teacher_v16`).

```bash
cd /root/autodl-tmp/thunder_rl_lab_elbow
export PYTHONPATH="/root/autodl-tmp/thunder_rl_lab_elbow/source:/root/autodl-tmp/thunder_rl_lab_elbow/source/rsl_rl:/root/autodl-tmp/thunder_rl_lab_elbow"
export CUDA_VISIBLE_DEVICES=0
/root/miniconda3/bin/python -u scripts/rsl_rl/launch.py train \
  --num-envs 16384 \
  --updates 2500 \
  --warmstart \
  --checkpoint /root/autodl-tmp/thunder_rl_lab_elbow/logs/rsl_rl/thunder_locomotion/2026-12-08_21-47-46_thunder-elbow-043-v5_8_16k/model_2000.pt \
  --speed-start-iter 7000 \
  --speed-catchup-rate 0.5 \
  --warmstart-min-std 0.26 \
  --run-name thunder-elbow-043-v6_0_16k \
  --execute
```

## 4. Real-Hardware Pre-Deployment Note

Before flashing any all-elbow `>>` ONNX policy to physical Thunder hardware, update `robot_src_ref/safety/src/lib.rs`:
- `DEFAULT_MAX_LEG_JOINT_RAD` (`3.14`) and `DEPLOY_ACTION_MIN/MAX` (`±3.12`) will clip `rr_calf = -4.44 rad` / `rl_calf = +4.44 rad`; widen to per-joint limits (`±5.65 rad` on rear calves matching `thunder_v5.urdf` / `assets/contract.py`).
