# thunder_rl_lab

[![Version](https://img.shields.io/badge/Version-v0.0.1-2EA44F)](https://github.com/Kitjesen/thunder_rl_lab/releases/tag/v0.0.1)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kitjesen/thunder_rl_lab/blob/main/notebooks/colab_thunder_v0_0_1.ipynb)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Isaac Lab 3.0](https://img.shields.io/badge/Isaac%20Lab-3.0.0-76B900?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)
[![Physics: Newton / MJWarp](https://img.shields.io/badge/Physics-Newton%20%2F%20MJWarp-00A8E8)](https://github.com/newton-physics/newton)

Standalone Isaac Lab 3 / Newton training, evaluation, and deployment package for the **Thunder** 16-DoF wheeled-legged quadruped (`Thunder-Locomotion-v0`, release `v0.0.1`), trained from scratch with **MoE-CTS** up to `100,000` updates.

> Sibling fixed-foot quadruped repo (Lope 12-DoF): [Kitjesen/lope_rl_lab](https://github.com/Kitjesen/lope_rl_lab)

---

## Highlights

- **16-DoF Wheeled-Legged Control** — 12 revolute leg joints (`FR, FL, RR, RL` hip/thigh/calf position targets) + 4 continuous wheel joints (velocity targets) with exact 16-action sagittal symmetry (`ThunderSymmetry`).
- **Locked Asset & Symmetric X-Stance `POSE`** — Ships `thunder_v5.urdf` (`49.15 kg`, `37.70 rad/s` wheel limit) + 21 STL meshes (`POSE` symmetric `><` stance: contact height `0.4606 m`, spawn `0.4806 m`, four wheels coplanar `< 0.001 mm`, front wheel leading nose by `+2.18 cm`, `50.1/49.9` F/R load split) with SHA-256 task/URDF/course resume validation (`training/fresh_state.py`) and `--warmstart` weights-only initialization.
- **8-Terrain Mixed Curriculum on Newton / MJWarp** — Exact watertight stairs (`5–25 cm` risers, `26–30 cm` randomized GB treads), slopes up to `40°`, gradual boxes, waves, and flat ground starting from `L0–L1`, with `16,384` parallel environments, `50/50` teacher/student MoE-CTS distillation, and anti-divergence `entropy_coef = 0.005`.
- **Sim2Real Domain Randomization & Yaw-Aware Grading** — Realistic friction `(0.25, 2.0)`, per-episode `±0.04 rad` IMU tilt bias, `njmax = 512`, linear speed curriculum ramp, anti-knock `undesired_contacts` ramp (`-1 → -2` over `5k` updates, `10 N` threshold), clean-climb promotion, and yaw-invariant demotion guard.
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
| **Robot** | Thunder 16-DoF wheeled-legged quadruped (`thunder_v5.urdf`, `49.15 kg`, 21 STLs, X-stance `POSE` contact `0.4606 m` / spawn `0.4806 m`) |
| **Obs / Action** | Policy `530` (`10×53` frame-major, newest last) · Actions `16` (`12` leg position targets + `4` wheel velocity targets) |
| **Policy & PPO** | 8-expert MoE-CTS (`latent=32`), `[512, 256, 128]`, `50/50` teacher/student, `entropy_coef=0.005`, `100,000` updates |
| **Terrain Ceilings** | Exact GB stairs `5–25 cm` (treads `26–30 cm`), slopes `0–40°`, gradual boxes, waves, flat (`L0–L1` init → `L0..L9`) |

## Tests & Docs

```bash
# Dependency-free CLI, asset & v0.0.1 logic checks (runs anywhere)
PYTHONPATH=source python -m unittest tests.test_launch tests.test_robot_asset tests.test_alignment_probe tests.test_pose_candidate tests.test_locomotion_v0_0_1 -v

# Full suite (inside Isaac Lab 3 / Newton environment)
PYTHONPATH=source python -m unittest discover -s tests -v
```

- Architecture & config alignment: [docs/alignment.md](docs/alignment.md) · [docs/height.md](docs/height.md) · [docs/migration.md](docs/migration.md) · [docs/validation.md](docs/validation.md)
- Pinned provenance: [PROVENANCE.json](PROVENANCE.json)
