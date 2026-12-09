# thunder_rl_lab

[![Version](https://img.shields.io/badge/Version-v0.6.6-2EA44F)](https://github.com/Kitjesen/thunder_rl_lab)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kitjesen/thunder_rl_lab/blob/main/notebooks/colab_thunder_v0_0_1.ipynb)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Isaac Lab 3.0](https://img.shields.io/badge/Isaac%20Lab-3.0.0-76B900?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)
[![Physics: Newton / MJWarp](https://img.shields.io/badge/Physics-Newton%20%2F%20MJWarp-00A8E8)](https://github.com/newton-physics/newton)

Standalone Isaac Lab 3 / Newton training, evaluation, and deployment package for the **Thunder** 16-DoF wheeled-legged quadruped (`Thunder-Locomotion-v0`, release `v0.6.6`, all-elbow `>>` `0.430 m` stance), trained with **MoE-CTS** up to `100,000` updates.

> Sibling fixed-foot quadruped repo (Lope 12-DoF): [Kitjesen/lope_rl_lab](https://github.com/Kitjesen/lope_rl_lab)

---

## Highlights

- **16-DoF Wheeled-Legged Control** — 12 revolute leg joints (`FR, FL, RR, RL` hip/thigh/calf position targets) + 4 continuous wheel joints (velocity targets) with exact 16-action sagittal symmetry (`ThunderSymmetry`, `mirror_loss_coef = 8.0`).
- **Locked Asset & All-Elbow `>>` `POSE`** — Ships `thunder_v5.urdf` (`49.15 kg`, `37.70 rad/s` wheel limit) + 21 STL meshes (`POSE` all-elbow `>>` stance: contact height `0.4300 m`, spawn `0.4500 m`, four wheels coplanar `< 0.001 mm`) with SHA-256 task/URDF/course resume validation (`training/fresh_state.py`) and `--warmstart` weights-only initialization.
- **20-Terrain 32-Column Mixed Curriculum on Newton / MJWarp (`v0.6.6`)** — Exact GB stairs (`5–25 cm × 26–30 cm`), wide plaza/resonance stairs (`6–25 cm × 35–95 cm`), per-tile randomized irregular stairs (`6–23 cm`), split ramp-stairs, single curbs (`5–24 cm`), banked slope-bridge + garage V-crest/valley (`8–28°`), smooth/rough `40°` slopes, `2–15°` crossfall, skewed speed bumps + washboard ripples, `6–24 cm` deep trenches, 50/50 L/R balanced half-on-curb + `±14°` 3D tilted faceted rock garden, 50/50 L/R mirrored sharp `3–15 cm` staggered `offset_pavers`, bounded boxes, multiscale rough, moguls wave, and flat ground (`16,384` envs, `40/60` teacher/student MoE-CTS).
- **Sim2Real DR, Thermal/Torque Discipline & All-Obstacle Straight-Line Lock (`v0.6.6`)** — Floor friction `[0.35, 1.50]` with `±15%` per-wheel jitter (slope floor `≥ 1.00`), `-3..+12 kg` payload DR, `±6 cm` lateral CoM DR, `0–40 ms` shared CAN delay, `0–20 ms` obs delay, RS02 back-EMF & dry gearbox friction, `>102 Nm` heavy-payload-safe soft leg-torque wall (full `-6.0` slam guard at `120 Nm`), continuous `0.430 m` height target across all terrains with passive `+2.0 cm` upper cushion (`[0.410, 0.470] m`) strictly on non-flat `STAIRS_UP` steps, unified `2.5x` 4-wheel planted lock across both slopes and banked crossfalls, 40% pure-straight command sampling across all 19 non-flat obstacle/stair/slope terrains (`thunder_elbow_v0_6_6`) paired with cross-track lateral drift guard (`3 cm` deadband, `8.0` L2 + `1.5` L1) and sharper instantaneous `vy` (`2.0x`) / `wz` (`2.5x`) impulse rejection, `mirror_loss_coef = 8.0`, balanced standing/smooth hip thermal relief (`6x/12x`), flat wheel-fight linear power guard, L1+L2 zero-cmd hill-hold wheel lock, `15%` `±20°` oblique stair entry & doubled `wide_stairs_down` cols, L0–L5 demotion-exempt pure reverse-climb drills, calm warmstart KL/std annealing (`0.008 → 0.006`, `std 0.18 → 0.15`), and active high-speed zero-pause reversal / lateral-whip / S-turn burst drills.
- **Native Resume & Legacy Playback Separation** — Strict separation between `Thunder-Locomotion-v0` (100k budget, native resume & warmstart) and `Thunder-Newpose-Newton3-v0` (`--legacy` playback-only comparison).

## Architecture

```mermaid
flowchart LR
    SIM["Newton / MJWarp<br/>16,384 envs · 200 Hz · Triangle Mesh"] -->|"53-D x 10 frames (530-D)"| SE["Student MoE Encoder (50%)"]
    SIM -->|"Privileged + 187 Height Scan"| TE["Teacher Encoder (50%)"]
    TE -.->|"Distill"| SE
    SE & TE -->|"32-D Latent"| MOE["8-Expert MoE Actor"]
    MOE -->|"12 Leg Pos + 4 Wheel Vel (50 Hz)"| ACT["Thunder 16-DoF Actuators"]
    ACT --> SIM
```

## Repository Layout

```text
thunder_rl_lab/
├── source/
│   ├── thunder_lab3/          # URDF, 21 STLs, assets, tasks/thunder, training, legacy
│   └── rsl_rl/                # Vendored MoE-CTS RSL-RL (3.3.0)
├── scripts/
│   ├── rsl_rl/                # launch.py, train.py, play.py, video_utils.py
│   └── probe_*.py             # Native physics & alignment probes
├── tests/                     # Contract, symmetry, command, curriculum, and CLI tests
├── tools/                     # Geometry/height audits and legacy verification helpers
└── docs/                      # Alignment, height, migration, legacy, and validation docs
```

## Quick Start

Requires a configured Linux Isaac Lab 3.0 / Newton Python 3.12 environment (with `go2_rl_lab` available on `PYTHONPATH` or installed).

```bash
git clone https://github.com/Kitjesen/thunder_rl_lab.git
cd thunder_rl_lab
uv pip install --no-deps -e source/rsl_rl -e .
```

> `scripts/rsl_rl/launch.py` prints a dry-run JSON execution plan by default; add `--execute` to run.

```bash
# Fresh smoke test (32 envs, 2 updates; uses packaged thunder_v5.urdf by default)
python scripts/rsl_rl/launch.py train \
  --num-envs 32 --updates 2 --seed 42 --run-name thunder-smoke --execute

# Full fresh training (16,384 envs, 100k updates)
python scripts/rsl_rl/launch.py train \
  --num-envs 16384 --updates 100000 --seed 42 --run-name thunder-v0.0.1 --execute

# Explicit native resume (--updates = additional updates up to 100,000 cumulative cap)
python scripts/rsl_rl/launch.py train \
  --resume --checkpoint /abs/path/to/model_10000.pt \
  --updates 90000 --seed 42 --run-name thunder-resume --execute

# Weights-only warmstart (resets optimizers, LR, and curriculum to iter 0)
python scripts/rsl_rl/launch.py train \
  --warmstart --checkpoint /abs/path/to/model_50000.pt \
  --updates 50000 --seed 42 --run-name thunder-warmstart --execute

# Playback on any of the 8 terrains + Newton GL video recording + TorchScript / ONNX export
python scripts/rsl_rl/launch.py play \
  --checkpoint /abs/path/to/model_10000.pt \
  --terrain stairs_up --level 9 --video --video-length 600 --execute
```

## Key Specs

| Item | Value |
| --- | --- |
| **Robot** | Thunder 16-DoF wheeled-legged quadruped (`thunder_v5.urdf`, `49.15 kg`, 21 STLs, all-elbow `>>` `POSE` contact `0.4300 m` / spawn `0.4500 m`) |
| **Obs / Action** | Policy `530` (`10×53` frame-major, newest last) · Actions `16` (`12` leg position targets + `4` wheel velocity targets) |
| **Policy & PPO** | 8-expert MoE-CTS (`latent=32`), `[512, 256, 128]`, `40/60` teacher/student, `mirror_loss_coef=6.0`, `100,000` updates |
| **Terrain Ceilings** | 19-terrain 32-col suite: GB stairs `5–25 cm`, wide stairs `35–95 cm`, irregular stairs, garage V-crest/valley, washboard, `±14°` rock garden, `6–24 cm` trench, `40°` slopes, `15°` crossfall |

## Tests & Docs

```bash
# Dependency-free CLI, asset & v0.0.1 logic checks (runs anywhere)
PYTHONPATH=source python -m unittest tests.test_launch tests.test_robot_asset tests.test_alignment_probe tests.test_pose_candidate tests.test_locomotion_v0_0_1 -v

# Full suite (inside Isaac Lab 3 / Newton environment)
PYTHONPATH=source python -m unittest discover -s tests -v
```

- Architecture & config alignment: [docs/alignment.md](docs/alignment.md) · [docs/height.md](docs/height.md) · [docs/migration.md](docs/migration.md) · [docs/validation.md](docs/validation.md)
- Pinned provenance: [PROVENANCE.json](PROVENANCE.json)

## TODO · 地形训练增强标记

### [待增强] 35–80 cm 连续长踏面台阶（宽踏面慢步梯）

- **当前已覆盖区间**：
  - 常规连续楼梯（`pyramid_stairs_inv` / `pyramid_stairs`）：踏面 `26–30 cm`，踏高 `5–25 cm`。
  - 宽双阶与单级路缘台（`single_curb_step`）：`95 cm` 两级宽台阶、`1.70 m` 单级路缘石台（高 `5–22 cm`）。
  - 错台方格（`boxes`）：`45 cm × 45 cm` 高低网格（相邻落差 ≤ `20 cm`）。
- **当前缺失区间**：
  - **35–80 cm 连续长踏面台阶**（如广场宽石阶、公园缓步梯、45–70 cm 连续 3–5 级台阶）尚未专门训练。
  - 该区间刚好接近车身前后轮距（约 `0.62 m`），前后轮容易落入“单级踏面上先滚行一段、再撞下一级立面”的间歇节奏，与 `26–30 cm` 连续楼梯的步态衔接明显不同。
- **后续专项增强方向**：
  1. 在下一版地形课程中新增宽踏面连续台阶子地形（或将部分楼梯列拆分为 `step_width_range = (0.35, 0.80) m`，覆盖上行/下行，踏高 `5–22 cm`）。
  2. 核对 `local_flat` 锁腿与盲爬踏步切换在 `45–75 cm` 踏面上的触发边界，避免中途反复切换导致卡顿或蹭底。
  3. 补充 `40 / 50 / 60 / 80 / 100 cm` 五档长踏面 MuJoCo 专项回归评测。
