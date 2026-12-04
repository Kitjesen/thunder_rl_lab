# Thunder-Handstand-Spin-v0 (v2: 4 Unified Actions)

Task branch: `feat/handstand-thomas-spin` (`thunder_rl_lab`).

## Four Unified Actions (`4-D` Command: `[v_fwd, v_lat, w_spin, handstand_cmd]`)
1. **Regular 4-Wheel Locomotion & Landing** (`handstand=0`, `|w_spin| <= 2.0 rad/s`):
   - Default symmetric `POSE`, `base_z = 0.461 m`, smooth 4-wheel driving and handstand landing recovery.
2. **Inward-Tucked Low-Crouch 4-Wheel High-Speed Spin** (`handstand=0`, `|w_spin|` up to `+-8.0 rad/s`):
   - Smoothly blends into `SPIN4_TUCK_POSE` (`wheelbase 0.73 -> 0.45 m`, `track 0.48 -> 0.39 m`, `base_z 0.461 -> 0.312 m`) to minimize rotational inertia during fast 4-wheel spinning.
3. **Pose B (84 deg) Handstand Kick-Up & Locomotion** (`handstand=1`, `v_fwd` up to `+-1.5 m/s`, `|w_spin| <= 3.5 rad/s`):
   - DEEP Robotics Lynx-style tall handstand (`fr=(0,-2.20,2.08)`, `rr=(0.08,-0.15,-1.10)`): CoM offset `+0.06 cm`, `base_z = 0.841 m`, nose LiDAR clearance `45.3 cm`, rear wheels hanging cleanly beside mid-torso (`+11.2 cm` body clearance), `I_zz = 1.644 kg*m^2`, peak static torque `18.8 Nm (15.7%)`.
4. **Pose D' (89 deg) Zero-Splay Full-Speed Handstand Spin** (`handstand=1`, `|w_spin|` up to `+-10.5 rad/s`):
   - Smoothly extends rear legs straight overhead with **zero outward hip splay** (`fr=(0,-2.53,2.36)`, `rr=(0.00,+2.85,-3.02)`): CoM offset `-0.01 cm`, `base_z = 0.884 m`, nose LiDAR clearance `49.1 cm`, `I_zz = 1.495 kg*m^2` (max yaw accel `66.3 rad/s^2`), static `fr_calf = 16.9 Nm (14.1%)`, `@10 rad/s rr_thigh = -2.8 Nm (2.3%)`.

## Observation & Architecture
- **Student Actor**: `54-D x 10 = 540-D` (`ang_vel 3 + grav 3 + cmd 4 + leg_q 12 + joint_dq 16 + prev_act 16`) with sensor noise + `+-0.03 rad` IMU tilt bias.
- **Privileged Teacher / Critic**: `132-D` (clean kinematics + `root_lin_vel_b`, `base_height`, `com_offset_over_front_wheels`, `rear_wheel_heights`, `kp/kd`, `wheel_material`, `joint_acc`, `applied_torque`, `wheel_forces`, `contact_flags`).
- **Exact Sagittal Symmetry**: `ThunderHandstandSymmetry` (`54/540` actor, `132` critic, `16` actions).

## Launch Commands
```bash
# Train (16,384 envs, 50,000 updates)
python scripts/rsl_rl/launch.py train --task Thunder-Handstand-Spin-v0 --num-envs 16384 --updates 50000 --seed 42 --run-name thunder-handstand-v2 --execute

# Playback & video (showcase: 4-wheel tuck spin -> Pose B kick-up & glide -> Pose D' +-9.5 rad/s -> 4-wheel land)
python scripts/rsl_rl/launch.py play --task Thunder-Handstand-Spin-v0 --play-mode showcase --checkpoint <model.pt> --num-envs 4 --video --video-length 1200 --execute
```
