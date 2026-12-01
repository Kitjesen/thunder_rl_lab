# Thunder-Handstand-Spin-v0 (`feat/handstand-thomas-spin`)

Unified acrobatic front-wheel **handstand locomotion** + **high-speed Thomas-flare spinning** RL task for the 49.15 kg 16-DoF wheeled-legged **Thunder V5** (`thunder_v5.urdf`) inside `thunder_rl_lab` (Isaac Lab 3.0 / Newton / MJWarp + 8-expert MoE-CTS).

## Capabilities

1. **4-Wheel ↔ 2-Wheel Dynamic Kick-Up & Landing (`handstand_cmd ∈ {0, 1}`)**
   - Starts from normal symmetric X-stance `POSE`, dynamically pitches nose-down onto the front two wheels (`FR + FL`), and lands safely back on 4 wheels without nose/LiDAR ground contact.
2. **Front-Wheel Handstand Locomotion (`handstand_cmd = 1, flare_cmd = 0`)**
   - Full-body CoM balanced over front wheel axle (`HANDSTAND_POSE`: `com_x_err = 0.07 cm`, nose clearance `33.4 cm`, base height `0.775 m`, rear wheels at `1.424 m`).
   - Singularity-free horizontal heading frame $(\hat{f}_h, \hat{y}_h)$ tracks rolling speed `v_fwd ∈ [-1.5, +1.5] m/s` and vertical spin `w_spin ∈ [-4.0, +4.0] rad/s`.
3. **High-Speed Thomas-Flare Spin (`handstand_cmd = 1, flare_cmd = 1`)**
   - Multi-scale vertical spin tracking (`-w_b · g_b == w_world_z`) ramps smoothly from `±3.5` to **`±10.5 rad/s`** (~`1.67 rev/s`, `600°/s`) while counter-phased rear legs (`RR + RL`) trace circular 3D Thomas-flare sweeps inside URDF limits.

## Contract

- **Actor / Student Obs**: `57-D × 10 = 570-D` frame-major history (`omega 3, g_b 3, cmd 7 [v_fwd, v_lat, w_spin*0.25, handstand, flare, sin(φ), cos(φ)], leg_q 12, joint_dq 16, prev_action 16`).
- **Privileged Teacher / Critic Obs**: `135-D` (adds `root_lin_vel_b`, `base_height`, `com_offset_over_front_wheels (f_h, y_h)`, `rear_wheel_heights`, `kp/kd`, `wheel_material`, `joint_acc`, `applied_torque`, `wheel_forces`, `contact_flags`).
- **Actions**: `16-D` (`12` leg position targets with hip scale `0.25` / thigh-calf scale `0.50` + `4` wheel velocity targets with scale `8.0`, hard-clipped to `thunder_v5.urdf` limits).
- **Exact Sagittal Symmetry**: `ThunderHandstandSymmetry` (`2×` MoE-CTS augmentation) reflects joints, commands, and Thomas-flare phase (`φ → φ + π`), guaranteeing symmetric CW/CCW high-speed spin.

## Quick Start

```bash
# 32-env GPU smoke test
python scripts/rsl_rl/launch.py train \
  --task Thunder-Handstand-Spin-v0 --num-envs 32 --updates 2 --seed 42 --run-name handstand-smoke --execute

# Formal training (16,384 envs, 50k updates)
python scripts/rsl_rl/launch.py train \
  --task Thunder-Handstand-Spin-v0 --num-envs 16384 --updates 50000 --seed 42 --run-name thunder-handstand-v1 --execute

# Playback choreography (always starts flat on 4 wheels: kick-up -> roll -> +-8 rad/s Thomas spin -> land)
python scripts/rsl_rl/launch.py play \
  --task Thunder-Handstand-Spin-v0 --play-mode showcase \
  --checkpoint /abs/path/to/model_5000.pt --video --video-length 1100 --execute
```
