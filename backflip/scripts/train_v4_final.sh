#!/usr/bin/env bash
# Reproducible Thunder V5 Standing Backflip V4 training & 7-scenario stress evaluation recipe.
# Configure SUPERMIMIC_DIR, BACKFLIP_DIR, and INIT_CKPT for your local workstation before running.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUPERMIMIC_DIR="${SUPERMIMIC_DIR:-${REPO_ROOT}/../supermimic_ws/supermimic}"
TRAJ_NPZ="${TRAJ_NPZ:-${REPO_ROOT}/backflip/trajectory/thunder_v5_backflip_v4_50hz.npz}"
INIT_CKPT="${INIT_CKPT:-${SUPERMIMIC_DIR}/logs/SuperMimic-GenCoord-ThunderV5-Sim2Real/<stage1_ckpt_dir>}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/backflip/eval_out}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export PYTHONUNBUFFERED=1

cd "${SUPERMIMIC_DIR}"
test -f "${TRAJ_NPZ}"

# Optional Stage 1 (initial BPTT Sim2Real tracking from base V4 checkpoint; pass --runner.init-from <base_ckpt> if resuming)
# Stage 2 (final low-regen, wide-clearance, low-twist refinement):
TRAIN_ARGS=(
  SuperMimic-GenCoord-ThunderV5-Sim2Real
  --num-envs 1024
  --motion-file "${TRAJ_NPZ}"
  --runner.run-name thunder_v5_backflip_sim2real_v4_final
  --runner.init-from "${INIT_CKPT}"
  --runner.sampling-mode uniform
  --runner.freeze-normalizers True
  --runner.init-warmup-collect-steps 128
  --runner.init-critic-only-steps 250
  --runner.actor-obs proprio
  --runner.history-length 5
  --runner.max-iterations 3501
  --runner.log-interval 200
  --runner.save-interval 500
  --runner.dynamics-hidden-dims "(1024,1024,1024)"
  --runner.actor-hidden-dims "(1024,512,256)"
  --runner.wm.lr 3.5e-6
  --runner.policy.lr 4.5e-6
  --runner.policy.grad-clip-value 0.05
  --runner.policy.term-penalty 14.0
  --runner.reward.global-root-ori-weight 1.40
  --runner.reward.root-ang-vel-weight 0.75
  --runner.reward.root-ang-vel-std 2.2
  --runner.reward.action-rate-weight 0.22
  --runner.reward.joint-limit-weight 4.5
  --runner.reward.leg-abs-q-soft-limit 2.80
  --runner.reward.leg-abs-q-weight 28.0
  --runner.reward.max-base-z-soft-limit 0.774
  --runner.reward.max-base-z-weight 160.0
  --runner.reward.leg-vel-soft-limit 11.6
  --runner.reward.leg-vel-excess-weight 0.28
  --runner.reward.leg-vel-l2-weight 0.0003
  --runner.reward.leg-vel-hard-limit 12.4
  --runner.reward.leg-vel-hard-weight 11.0
  --runner.reward.leg-torque-soft-limit 92.0
  --runner.reward.leg-torque-excess-scale 16.0
  --runner.reward.leg-torque-excess-weight 0.40
  --runner.reward.leg-torque-l2-weight 0.000005
  --runner.reward.leg-torque-hard-limit 98.0
  --runner.reward.leg-torque-hard-weight 16.0
  --runner.reward.leg-power-soft-limit 600.0
  --runner.reward.leg-power-excess-weight 0.50
  --runner.reward.leg-power-l2-weight 0.008
  --runner.reward.leg-power-hard-limit 680.0
  --runner.reward.leg-power-hard-weight 12.0
  --runner.reward.total-power-hard-limit 2300.0
  --runner.reward.total-power-hard-weight 3.0
  --runner.reward.landing-leg-power-hard-limit 380.0
  --runner.reward.landing-leg-power-hard-weight 14.0
  --runner.reward.landing-total-power-hard-limit 1320.0
  --runner.reward.landing-total-power-hard-weight 8.0
  --runner.reward.air-net-regen-limit 640.0
  --runner.reward.air-net-regen-scale 310.0
  --runner.reward.air-net-regen-weight 28.0
  --runner.reward.net-regen-hard-limit 780.0
  --runner.reward.net-regen-hard-scale 460.0
  --runner.reward.net-regen-hard-weight 36.0
  --runner.reward.joint-regen-hard-limit 350.0
  --runner.reward.joint-regen-hard-weight 7.5
  --runner.reward.wheel-torque-soft-limit 8.4
  --runner.reward.wheel-torque-excess-scale 2.0
  --runner.reward.wheel-torque-excess-weight 0.65
  --runner.reward.wheel-torque-l2-weight 0.0004
  --runner.reward.wheel-torque-hard-limit 9.4
  --runner.reward.wheel-torque-hard-weight 30.0
  --runner.reward.wheel-vel-soft-limit 16.0
  --runner.reward.wheel-vel-excess-weight 0.03
  --runner.reward.wheel-landing-vel-soft-limit 7.8
  --runner.reward.wheel-landing-vel-weight 0.15
  --runner.reward.lr-sym-soft-rad 0.028
  --runner.reward.lr-sym-weight 130.0
  --runner.reward.hip-abs-soft-rad 0.128
  --runner.reward.hip-abs-weight 65.0
  --runner.reward.min-base-z 0.212
  --runner.reward.min-knee-z 0.220
  --runner.reward.clearance-weight 700.0
  --runner.reward.chassis-clearance-weight 880.0
  --runner.reward.self-col-weight 2500.0
  --runner.reward.min-wheel-sep 0.228
  --runner.reward.min-limb-sep 0.196
  --runner.reward.min-rc-ff-sep 0.220
  --runner.reward.min-shin-wheel-sep 0.186
  --runner.reward.min-knee-sep 0.148
  --runner.reward.min-knee-shin-sep 0.133
  --runner.reward.landing-min-wheel-sep 0.335
  --runner.reward.landing-wheel-sep-weight 1800.0
  --runner.reward.leg-dv-soft-limit 2.65
  --runner.reward.leg-dv-excess-weight 0.25
  --runner.reward.leg-dv-l2-weight 0.0005
  --runner.reward.touchdown-vel-threshold 0.23
  --runner.reward.touchdown-vel-weight 1.00
  --runner.reward.landing-grf-soft-bw 2.10
  --runner.reward.landing-grf-excess-weight 9.5
  --runner.reward.off-plane-soft-deg 1.6
  --runner.reward.off-plane-weight 135.0
  --runner.reward.hold-torque-soft-limit 24.0
  --runner.reward.hold-torque-weight 0.04
)

uv run --no-sync python -m supermimic.scripts.train "${TRAIN_ARGS[@]}"

LATEST_CKPT="logs/SuperMimic-GenCoord-ThunderV5-Sim2Real/$(ls -1 logs/SuperMimic-GenCoord-ThunderV5-Sim2Real | grep '^2026-' | sort | tail -n1)"
mkdir -p "${OUT_DIR}"
uv run --no-sync python "${REPO_ROOT}/backflip/scripts/eval_thunder_supermimic.py" \
  --task-id SuperMimic-GenCoord-ThunderV5-Sim2Real \
  --checkpoint-dir "${LATEST_CKPT}" \
  --motion-file "${TRAJ_NPZ}" \
  --out-dir "${OUT_DIR}" \
  --dynamics-hidden-dims 1024 1024 1024 \
  --actor-hidden-dims 1024 512 256 \
  --actor-obs proprio \
  --history-length 5 \
  --num-eval-envs 32 \
  --run-stress-suite \
  --render-prefix thunder_v5_backflip_sim2real
