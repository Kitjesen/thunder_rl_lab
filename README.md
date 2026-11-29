# thunder_rl_lab

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Isaac Lab 3.0](https://img.shields.io/badge/Isaac%20Lab-3.0.0-76B900?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)
[![Physics: Newton / MJWarp](https://img.shields.io/badge/Physics-Newton%20%2F%20MJWarp-00A8E8)](https://github.com/newton-physics/newton)

Standalone Isaac Lab 3 / Newton training, evaluation, and deployment package for the **Thunder** 16-DoF wheeled-legged quadruped (`Thunder-Newpose-Newton3-Fresh-v0`), trained from scratch with **MoE-CTS** up to `100,000` updates.

> Sibling fixed-foot quadruped repo (Lope 12-DoF): [Kitjesen/lope_rl_lab](https://github.com/Kitjesen/lope_rl_lab)

---

## Highlights

- **16-DoF Wheeled-Legged Control** — 12 revolute leg joints (`FR, FL, RR, RL` hip/thigh/calf position targets) + 4 continuous wheel joints (velocity targets) with exact 16-action sagittal symmetry (`ThunderSymmetry`).
- **Locked Asset & Contract Verification** — Ships `thunder_v4.urdf` + 21 STL meshes (`A_POSE` contact height `0.3914 m`, spawn `0.4114 m`) with SHA-256 task/URDF/course resume validation (`training/fresh_state.py`).
- **8-Terrain Mixed Curriculum on Newton / MJWarp** — Stairs up to `25 cm`, slopes up to `40°`, gradual boxes, waves, and flat ground with `16,384` parallel environments and `75/25` teacher/student MoE-CTS distillation.
- **Native Resume & Legacy Playback Separation** — Strict separation between `Thunder-Newpose-Newton3-Fresh-v0` (100k budget, native resume) and `Thunder-Newpose-Newton3-v0` (`--legacy` playback-only comparison).
- **Vendored MoE-CTS & Diagnostic Suite** — Includes vendored `rsl_rl` (`MoE-CTS`), geometry/height audits (`tools/audits/`), and native/alignment probes (`scripts/probe_*.py`).

## Architecture

```mermaid
flowchart LR
    SIM["Newton / MJWarp<br/>16,384 envs · 200 Hz · Triangle Mesh"] -->|"53-D x 10 frames (530-D)"| SE["Student MoE Encoder (25%)"]
    SIM -->|"Privileged + 187 Height Scan"| TE["Teacher Encoder (75%)"]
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
THUNDER_URDF=source/thunder_lab3/assets/thunder/urdf/thunder_v4.urdf

# Fresh smoke test (32 envs, 2 updates; never loads a checkpoint)
python scripts/rsl_rl/launch.py train \
  --urdf "$THUNDER_URDF" --num-envs 32 --updates 2 --seed 42 --run-name thunder-smoke --execute

# Full fresh training (16,384 envs, 100k updates)
python scripts/rsl_rl/launch.py train \
  --urdf "$THUNDER_URDF" --num-envs 16384 --updates 100000 --seed 42 --run-name thunder-fresh --execute

# Explicit native resume (--updates = additional updates up to 100,000 cumulative cap)
python scripts/rsl_rl/launch.py train \
  --urdf "$THUNDER_URDF" --resume --checkpoint /abs/path/to/model_10000.pt \
  --updates 90000 --seed 42 --run-name thunder-resume --execute

# Playback with Newton GL video recording + TorchScript / ONNX export
python scripts/rsl_rl/launch.py play \
  --urdf "$THUNDER_URDF" --checkpoint /abs/path/to/model_10000.pt \
  --terrain stairs_up --level 5 --video --video-length 600 --execute
```

## Key Specs

| Item | Value |
| --- | --- |
| **Robot** | Thunder 16-DoF wheeled-legged quadruped (`thunder_v4.urdf`, 21 STLs, `A_POSE` contact `0.3914 m` / spawn `0.4114 m`) |
| **Obs / Action** | Policy `530` (`10×53` frame-major, newest last) · Actions `16` (`12` leg position targets + `4` wheel velocity targets) |
| **Policy & PPO** | 8-expert MoE-CTS (`latent=32`), `[512, 256, 128]`, `75/25` teacher/student, `100,000` cumulative updates |
| **Terrain Ceilings** | Stairs `5–25 cm`, slopes `0–40°`, gradual boxes, waves, flat (`10` curriculum rows `L0..L9`) |

## Tests & Docs

```bash
# Dependency-free CLI & asset checks (runs anywhere)
PYTHONPATH=source python -m unittest tests.test_launch tests.test_robot_asset tests.test_alignment_probe tests.test_pose_candidate -v

# Full suite (inside Isaac Lab 3 / Newton environment)
PYTHONPATH=source python -m unittest discover -s tests -v
```

- Architecture & config alignment: [docs/alignment.md](docs/alignment.md) · [docs/height.md](docs/height.md) · [docs/migration.md](docs/migration.md) · [docs/validation.md](docs/validation.md)
- Pinned provenance: [PROVENANCE.json](PROVENANCE.json)
