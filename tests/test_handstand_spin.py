"""Dependency-free CPU unit tests for Thunder-Handstand-Spin-v0 (v2: 4 unified actions)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
import unittest

import torch

from thunder_lab3.assets.contract import POSE, POSE_CONTACT_HEIGHT, packaged_urdf, validate_urdf
from thunder_lab3.tasks.handstand.config import (
    HANDSTAND_ACTOR_OBS_DIM,
    HANDSTAND_B_BASE_HEIGHT,
    HANDSTAND_B_POSE,
    HANDSTAND_CRITIC_DIM,
    HANDSTAND_D_BASE_HEIGHT,
    HANDSTAND_D_POSE,
    HANDSTAND_FRAME_DIM,
    HANDSTAND_HISTORY_LEN,
    HANDSTAND_TASK_ID,
    SPIN4_TUCK_BASE_HEIGHT,
    SPIN4_TUCK_POSE,
    four_wheel_tuck_alpha,
    handstand_alignment_gate,
    handstand_curriculum_state,
    handstand_high_spin_alpha,
    horizontal_heading_frame,
    scale_handstand_command_obs,
    target_base_height,
    target_four_wheel_legs,
    target_gravity_b,
    target_handstand_rear_legs,
    vertical_spin_rate,
)
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS
from thunder_lab3.training.checkpoint import fresh_signature, validate_signature
from thunder_lab3.training.history import validate_observations

JOINT_PERM_12 = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)


def _quat_from_euler_xyzw(roll: float, pitch: float, yaw: float) -> torch.Tensor:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return torch.tensor([x, y, z, w], dtype=torch.float32)


def _rot_from_quat_xyzw(q: torch.Tensor) -> torch.Tensor:
    x, y, z, w = q.unbind(-1)
    return torch.stack(
        (
            torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), -1),
            torch.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), -1),
            torch.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1),
        ),
        dim=-2,
    )


class HandstandSpinMathTests(unittest.TestCase):
    def test_all_four_target_poses_validate_against_thunder_v5_urdf_and_are_symmetric(self):
        urdf = packaged_urdf()
        for name, pose in (
            ("POSE", POSE),
            ("SPIN4_TUCK_POSE", SPIN4_TUCK_POSE),
            ("HANDSTAND_B_POSE", HANDSTAND_B_POSE),
            ("HANDSTAND_D_POSE", HANDSTAND_D_POSE),
        ):
            asset = validate_urdf(urdf, pose=pose)
            self.assertGreater(asset["total_urdf_mass_kg"], 48.0, name)
            q = torch.tensor([pose[j] for j in JOINTS[:12]])
            torch.testing.assert_close(q, -q[list(JOINT_PERM_12)], atol=1e-7, rtol=0.0)
        # Pose D' must have zero outward hip splay and stay safely inside 90% soft joint limits
        self.assertEqual(HANDSTAND_D_POSE["rr_hip_joint"], 0.0)
        self.assertEqual(HANDSTAND_D_POSE["rl_hip_joint"], 0.0)
        limits = validate_urdf(urdf, pose=HANDSTAND_D_POSE)["joint_position_limits"]
        for j, (lo, hi) in limits.items():
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo) * 0.9
            self.assertGreater(HANDSTAND_D_POSE[j], mid - half, f"{j} hits lower 90% soft limit")
            self.assertLess(HANDSTAND_D_POSE[j], mid + half, f"{j} hits upper 90% soft limit")

    def test_horizontal_heading_frame_is_continuous_from_flat_to_vertical_handstand(self):
        for yaw_deg in (-135.0, -90.0, 0.0, 45.0, 90.0, 180.0):
            yaw = math.radians(yaw_deg)
            expected_fh = torch.tensor([math.cos(yaw), math.sin(yaw)])
            expected_yh = torch.tensor([-math.sin(yaw), math.cos(yaw)])
            for pitch_deg in (0.0, 45.0, 84.0, 89.0, 90.0):
                q = _quat_from_euler_xyzw(0.0, math.radians(pitch_deg), yaw)[None]
                fh, yh = horizontal_heading_frame(q)
                torch.testing.assert_close(fh[0], expected_fh, atol=1e-5, rtol=0.0)
                torch.testing.assert_close(yh[0], expected_yh, atol=1e-5, rtol=0.0)

    def test_vertical_spin_rate_equals_world_wz_at_arbitrary_orientations(self):
        rng = torch.Generator().manual_seed(7)
        for _ in range(32):
            roll = (torch.rand(1, generator=rng).item() - 0.5) * 0.6
            pitch = (torch.rand(1, generator=rng).item() - 0.1) * math.pi * 0.6
            yaw = (torch.rand(1, generator=rng).item() - 0.5) * 2.0 * math.pi
            q = _quat_from_euler_xyzw(roll, pitch, yaw)
            R = _rot_from_quat_xyzw(q)
            g_b = R.T @ torch.tensor([0.0, 0.0, -1.0])
            w_w = (torch.rand(3, generator=rng) - 0.5) * 20.0
            w_b = R.T @ w_w
            w_spin = vertical_spin_rate(w_b[None], g_b[None])[0]
            torch.testing.assert_close(w_spin, w_w[2], atol=1e-4, rtol=1e-4)

    def test_speed_blended_targets_stay_in_urdf_limits_and_are_symmetric(self):
        asset = validate_urdf(packaged_urdf(), pose=POSE)
        limits = asset["joint_position_limits"]
        w = torch.linspace(-10.5, 10.5, 43)

        # Rear-leg handstand blend B -> D'
        rear_names = ("rr_hip_joint", "rr_thigh_joint", "rr_calf_joint", "rl_hip_joint", "rl_thigh_joint", "rl_calf_joint")
        rear = target_handstand_rear_legs(w)
        for idx, name in enumerate(rear_names):
            lo, hi = limits[name]
            self.assertGreaterEqual(float(rear[:, idx].min()), lo + 0.05, name)
            self.assertLessEqual(float(rear[:, idx].max()), hi - 0.05, name)
        # Even in w_spin, and exact sagittal mirror at every spin speed
        torch.testing.assert_close(rear, target_handstand_rear_legs(-w), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(-rear[:, [3, 4, 5, 0, 1, 2]], rear, atol=1e-6, rtol=0.0)

        # 4-wheel leg blend POSE -> SPIN4_TUCK_POSE
        legs4 = target_four_wheel_legs(w)
        for idx, name in enumerate(JOINTS[:12]):
            lo, hi = limits[name]
            self.assertGreaterEqual(float(legs4[:, idx].min()), lo + 0.05, name)
            self.assertLessEqual(float(legs4[:, idx].max()), hi - 0.05, name)
        torch.testing.assert_close(-legs4[:, list(JOINT_PERM_12)], legs4, atol=1e-6, rtol=0.0)

        # Smooth height targets across all 4 actions
        z_four_slow = target_base_height(torch.tensor([0.0]), torch.tensor([0.0]))[0].item()
        z_four_fast = target_base_height(torch.tensor([0.0]), torch.tensor([7.0]))[0].item()
        z_hs_b = target_base_height(torch.tensor([1.0]), torch.tensor([1.0]))[0].item()
        z_hs_d = target_base_height(torch.tensor([1.0]), torch.tensor([-9.5]))[0].item()
        self.assertAlmostEqual(z_four_slow, POSE_CONTACT_HEIGHT, places=4)
        self.assertAlmostEqual(z_four_fast, SPIN4_TUCK_BASE_HEIGHT, places=4)
        self.assertAlmostEqual(z_hs_b, HANDSTAND_B_BASE_HEIGHT, places=4)
        self.assertAlmostEqual(z_hs_d, HANDSTAND_D_BASE_HEIGHT, places=4)

        self.assertEqual(float(four_wheel_tuck_alpha(torch.tensor([0.0]))[0]), 0.0)
        self.assertEqual(float(four_wheel_tuck_alpha(torch.tensor([6.0]))[0]), 1.0)
        self.assertEqual(float(handstand_high_spin_alpha(torch.tensor([2.0]))[0]), 0.0)
        self.assertEqual(float(handstand_high_spin_alpha(torch.tensor([-8.0]))[0]), 1.0)

    def test_curriculum_schedules_ramp_smoothly_for_all_four_actions(self):
        c0 = handstand_curriculum_state(0)
        cmid = handstand_curriculum_state(750)
        cmax = handstand_curriculum_state(10000)
        self.assertAlmostEqual(c0["rsi_prob"], 0.18)
        self.assertAlmostEqual(cmax["rsi_prob"], 0.12)
        self.assertLess(c0["spin4_max"], cmid["spin4_max"])
        self.assertAlmostEqual(cmax["spin4_max"], 10.5)
        self.assertLess(c0["high_spin_max"], cmid["high_spin_max"])
        self.assertAlmostEqual(cmax["high_spin_max"], 12.4)
        self.assertAlmostEqual(cmax["handstand_lin_vel_max"], 1.5)

    def test_action_delay_buffer_handles_zero_one_step_lag_and_shared_reset(self):
        from thunder_lab3.tasks.handstand.mdp.actions import ActionDelayBuffer

        buf = ActionDelayBuffer(num_envs=4, action_dim=3, min_delay=0, max_delay=2, device="cpu", jitter_prob=0.0)
        buf.delay_steps[:] = torch.tensor([0, 1, 2, 1])
        a0 = torch.tensor([[1.0, 2.0, 3.0]] * 4)
        a1 = torch.tensor([[10.0, 20.0, 30.0]] * 4)
        a2 = torch.tensor([[5.0, 6.0, 7.0]] * 4)
        # First step after reset fills full history so delayed envs do not jump to zero
        out0, _ = buf.push_and_select(a0)
        torch.testing.assert_close(out0, a0)
        # Second step: delay=0 gets a1, delay=1 & 2 get a0
        out1, _ = buf.push_and_select(a1)
        torch.testing.assert_close(out1[0], a1[0])
        torch.testing.assert_close(out1[1], a0[1])
        torch.testing.assert_close(out1[2], a0[2])
        # Third step: delay=0 gets a2, delay=1 gets a1, delay=2 gets a0
        out2, _ = buf.push_and_select(a2)
        torch.testing.assert_close(out2[0], a2[0])
        torch.testing.assert_close(out2[1], a1[1])
        torch.testing.assert_close(out2[2], a0[2])
        # Step jitter override forces env 0 to use 1-step delayed action
        out_jit, _ = buf.push_and_select(a0, step_jitter_override=torch.tensor([1, 1, 2, 0]))
        torch.testing.assert_close(out_jit[0], a2[0])
        torch.testing.assert_close(out_jit[3], a0[3])
        # Selective reset on env 1 clears history without affecting env 2
        buf.reset(torch.tensor([1]), shared_delay_steps=torch.tensor([0, 1, 2, 1]))
        out3, _ = buf.push_and_select(a1)
        torch.testing.assert_close(out3[1], a1[1])
        torch.testing.assert_close(out3[2], a2[2])

    def test_3d_imu_tilt_bias_preserves_norm_and_covers_vertical_handstand_roll(self):
        from thunder_lab3.tasks.handstand.config import apply_gravity_tilt_bias_3d

        g_vert = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        roll = torch.tensor([0.04, 0.04])
        pitch = torch.tensor([0.03, -0.03])
        yaw = torch.tensor([0.05, 0.05])
        biased = apply_gravity_tilt_bias_3d(g_vert, roll, pitch, yaw)
        torch.testing.assert_close(biased.norm(dim=-1), torch.ones(2), atol=1e-6, rtol=0.0)
        # In vertical handstand (g=[1,0,0]), Rz(yaw=0.05) must tilt lateral gy (~0.05)
        self.assertGreater(abs(float(biased[0, 1])), 0.04)

    def test_target_gravity_and_alignment_gate(self):
        g_flat = target_gravity_b(torch.tensor([0.0]), torch.tensor([0.0]))
        torch.testing.assert_close(g_flat[0], torch.tensor([0.0, 0.0, -1.0]), atol=1e-6, rtol=0.0)
        g_b = target_gravity_b(torch.tensor([1.0]), torch.tensor([0.0]))
        g_d = target_gravity_b(torch.tensor([1.0]), torch.tensor([9.0]))
        self.assertAlmostEqual(float(g_b[0, 0]), math.sin(math.radians(84.0)), places=5)
        self.assertAlmostEqual(float(g_d[0, 0]), math.sin(math.radians(89.0)), places=5)
        self.assertAlmostEqual(float(handstand_alignment_gate(g_b, g_b)[0]), 1.0, places=5)
        self.assertAlmostEqual(float(handstand_alignment_gate(g_flat, g_b)[0]), 0.0, places=5)

    def test_observation_and_checkpoint_signatures_support_54_132_layout(self):
        self.assertEqual(HANDSTAND_FRAME_DIM, 54)
        self.assertEqual(HANDSTAND_ACTOR_OBS_DIM, 540)
        self.assertEqual(HANDSTAND_CRITIC_DIM, 132)
        frame = torch.randn(4, HANDSTAND_HISTORY_LEN, HANDSTAND_FRAME_DIM)
        obs = {"policy": frame.flatten(1), "single_obs": frame[:, -1].clone(), "critic": torch.randn(4, HANDSTAND_CRITIC_DIM)}
        validate_observations(obs, critic_dim=HANDSTAND_CRITIC_DIM, frame_dim=HANDSTAND_FRAME_DIM)
        sig = fresh_signature(critic_dim=HANDSTAND_CRITIC_DIM, frame_dim=HANDSTAND_FRAME_DIM)
        validate_signature(sig, critic_dim=HANDSTAND_CRITIC_DIM, frame_dim=HANDSTAND_FRAME_DIM)
        scaled = scale_handstand_command_obs(torch.tensor([[1.0, -0.5, 8.0, 1.0]]))
        self.assertAlmostEqual(float(scaled[0, 2]), 2.0)

    def test_launch_cli_plans_handstand_train_and_play_modes(self):
        entry = Path(__file__).resolve().parents[1] / "scripts/rsl_rl/launch.py"
        train = subprocess.run(
            [sys.executable, str(entry), "train", "--task", HANDSTAND_TASK_ID, "--updates", "100", "--urdf", "robot.urdf"],
            capture_output=True, text=True, check=True,
        )
        plan = json.loads(train.stdout)
        self.assertIn(HANDSTAND_TASK_ID, plan["argv"])
        play = subprocess.run(
            [sys.executable, str(entry), "play", "--task", HANDSTAND_TASK_ID, "--play-mode", "showcase",
             "--checkpoint", "model_100.pt", "--urdf", "robot.urdf"],
            capture_output=True, text=True, check=True,
        )
        play_plan = json.loads(play.stdout)
        self.assertIn(HANDSTAND_TASK_ID, play_plan["argv"])
        bad = subprocess.run(
            [sys.executable, str(entry), "play", "--play-mode", "showcase", "--checkpoint", "model_100.pt", "--urdf", "robot.urdf"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(bad.returncode, 0)

    def test_wheel_clearance_two_zone_barrier_contact_termination_and_torque_excess(self):
        from thunder_lab3.tasks.handstand.mdp.rewards import (
            leg_torque_excess_l2,
            wheel_self_clearance_l2,
            wheel_self_contact,
        )

        # 3 envs: [0] wide (+16cm gap, d=0.36m), [1] grazing (+2cm gap, d=0.22m), [2] touching (-1cm gap, d=0.19m)
        pos = torch.tensor(
            [
                [[0.18, -0.22, 0.1], [0.18, 0.22, 0.1], [-0.18, -0.22, 0.1], [-0.18, 0.22, 0.1]],
                [[0.11, -0.22, 0.1], [0.18, 0.22, 0.1], [-0.11, -0.22, 0.1], [-0.18, 0.22, 0.1]],
                [[0.095, -0.22, 0.1], [0.18, 0.22, 0.1], [-0.095, -0.22, 0.1], [-0.18, 0.22, 0.1]],
            ],
            dtype=torch.float32,
        )
        torques = torch.tensor(
            [
                [50.0, 79.9, -80.0],
                [90.0, 0.0, 0.0],
                [120.0, -120.0, 0.0],
            ],
            dtype=torch.float32,
        )
        robot = NS(
            body_names=["fr_foot_Link", "fl_foot_Link", "rr_foot_Link", "rl_foot_Link"],
            data=NS(body_pos_w=NS(torch=pos), applied_torque=NS(torch=torques)),
        )
        env = NS(scene={"robot": robot})
        pen = wheel_self_clearance_l2(env)
        self.assertAlmostEqual(float(pen[0]), 0.0, places=6)
        self.assertGreater(float(pen[1]), 3.0)
        self.assertGreater(float(pen[2]), float(pen[1]) * 2.5)

        hit = wheel_self_contact(env)
        self.assertEqual(hit.tolist(), [False, False, True])

        ex = leg_torque_excess_l2(env, NS(name="robot", joint_ids=[0, 1, 2]), threshold=80.0)
        self.assertAlmostEqual(float(ex[0]), 0.0, places=6)
        self.assertAlmostEqual(float(ex[1]), 100.0, places=4)
        self.assertAlmostEqual(float(ex[2]), 3200.0, places=3)

    def test_wheel_descent_vel_brakes_hard_landings_without_blocking_handstand_fold(self):
        from thunder_lab3.tasks.handstand.mdp.rewards import wheel_descent_vel_l2

        # 3 envs: [0] Pose D'->B fold in handstand (h=1.2m, vz=-2.5m/s -> 0 cost),
        #         [1] soft landing (cmd3=0, h=0.05m, vz=-0.70m/s -> 0 cost),
        #         [2] hard 3.2g slam (cmd3=0, h=0.05m, vz=-3.90m/s -> strong penalty)
        pos = torch.tensor(
            [
                [[0.0, -0.2, 0.1], [0.0, 0.2, 0.1], [0.0, -0.2, 1.3], [0.0, 0.2, 1.3]],
                [[0.0, -0.2, 0.1], [0.0, 0.2, 0.1], [0.0, -0.2, 0.15], [0.0, 0.2, 0.15]],
                [[0.0, -0.2, 0.1], [0.0, 0.2, 0.1], [0.0, -0.2, 0.15], [0.0, 0.2, 0.15]],
            ],
            dtype=torch.float32,
        )
        vel = torch.tensor(
            [
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -2.5], [0.0, 0.0, -2.5]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -0.7], [0.0, 0.0, -0.7]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -3.9], [0.0, 0.0, -3.9]],
            ],
            dtype=torch.float32,
        )
        cmd = torch.tensor(
            [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
            dtype=torch.float32,
        )
        robot = NS(
            body_names=["fr_foot_Link", "fl_foot_Link", "rr_foot_Link", "rl_foot_Link"],
            data=NS(body_pos_w=NS(torch=pos), body_lin_vel_w=NS(torch=vel)),
        )
        cm = NS(get_command=lambda name: cmd)
        env = NS(scene={"robot": robot}, command_manager=cm)
        cost = wheel_descent_vel_l2(env)
        self.assertAlmostEqual(float(cost[0]), 0.0, places=6)
        self.assertAlmostEqual(float(cost[1]), 0.0, places=6)
        self.assertGreater(float(cost[2]), 18.0)

    def test_four_wheel_leg_symmetry_is_zero_on_symmetric_poses_and_penalizes_crab_twist(self):
        from thunder_lab3.tasks.handstand.config import FOUR_WHEEL_NORMAL_LEGS, FOUR_WHEEL_TUCK_LEGS, LEG_ORDER_12
        from thunder_lab3.tasks.handstand.mdp.rewards import (
            four_wheel_hip_deviation_l2,
            four_wheel_leg_symmetry_l2,
            four_wheel_posture_exp,
        )

        # 4 envs: [0] POSE, [1] SPIN4_TUCK_POSE, [2] FL hip popped to +0.41 hard stop, [3] airborne landing (g=[1,0,0])
        crab = list(FOUR_WHEEL_TUCK_LEGS)
        crab[3] = 0.41  # FL hip hard-stop pop (+0.35 rad error vs +0.06 T2 target)
        crab[4] = -0.12  # FL thigh flipped sign
        crab[11] = 1.28  # RL calf drift
        q = torch.tensor([FOUR_WHEEL_NORMAL_LEGS, FOUR_WHEEL_TUCK_LEGS, crab, crab], dtype=torch.float32)
        g = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=torch.float32)
        cmd = torch.tensor(
            [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 6.5, 0.0], [0.0, 0.0, 6.5, 0.0], [0.0, 0.0, 0.0, 0.0]],
            dtype=torch.float32,
        )
        robot = NS(
            joint_names=list(LEG_ORDER_12),
            data=NS(joint_pos=NS(torch=q), projected_gravity_b=NS(torch=g)),
        )
        env = NS(scene={"robot": robot}, command_manager=NS(get_command=lambda name: cmd))
        pen = four_wheel_leg_symmetry_l2(env)
        self.assertAlmostEqual(float(pen[0]), 0.0, places=6)
        self.assertAlmostEqual(float(pen[1]), 0.0, places=6)
        self.assertGreater(float(pen[2]), 0.80)
        self.assertAlmostEqual(float(pen[3]), 0.0, places=6)

        hip_dev = four_wheel_hip_deviation_l2(env)
        self.assertAlmostEqual(float(hip_dev[0]), 0.0, places=6)
        self.assertAlmostEqual(float(hip_dev[1]), 0.0, places=6)
        self.assertGreater(float(hip_dev[2]), 0.10)
        self.assertAlmostEqual(float(hip_dev[3]), 0.0, places=6)
        # Small +-0.07 rad elastic hip compliance stays inside the +-0.08 rad deadband (0.0 cost)
        compliant = list(FOUR_WHEEL_TUCK_LEGS)
        compliant[0] += 0.07
        compliant[3] -= 0.07
        q_comp = torch.tensor([compliant], dtype=torch.float32)
        env_comp = NS(
            scene={"robot": NS(joint_names=list(LEG_ORDER_12), data=NS(joint_pos=NS(torch=q_comp), projected_gravity_b=NS(torch=g[:1])))},
            command_manager=NS(get_command=lambda name: cmd[1:2]),
        )
        self.assertAlmostEqual(float(four_wheel_hip_deviation_l2(env_comp)[0]), 0.0, places=6)

        post = four_wheel_posture_exp(env)
        self.assertAlmostEqual(float(post[0]), 1.0, places=6)
        self.assertAlmostEqual(float(post[1]), 1.0, places=6)
        self.assertLess(float(post[2]), 0.65)
        self.assertAlmostEqual(float(post[3]), 0.0, places=6)

    def test_rear_wheel_idle_brakes_airborne_wheels_only_not_ground_kickup(self):
        from thunder_lab3.tasks.handstand.mdp.rewards import rear_wheel_idle_vel_l2

        # 3 envs: [0] 4-wheel mode (0 cost), [1] handstand kick-up rear wheels on floor (0 cost),
        #         [2] airborne handstand rear wheels spinning at 3 rad/s (strong brake cost)
        pos = torch.tensor(
            [
                [[0.3, -0.2, 0.1], [0.3, 0.2, 0.1], [-0.3, -0.2, 0.1], [-0.3, 0.2, 0.1]],
                [[0.3, -0.2, 0.1], [0.3, 0.2, 0.1], [-0.3, -0.2, 0.12], [-0.3, 0.2, 0.12]],
                [[0.0, -0.2, 0.1], [0.0, 0.2, 0.1], [0.0, -0.2, 1.0], [0.0, 0.2, 1.0]],
            ],
            dtype=torch.float32,
        )
        jvel = torch.tensor([[5.0, -5.0], [10.0, -10.0], [3.0, -3.0]], dtype=torch.float32)
        cmd = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 9.0, 1.0]], dtype=torch.float32)
        robot = NS(
            body_names=["fr_foot_Link", "fl_foot_Link", "rr_foot_Link", "rl_foot_Link"],
            data=NS(body_pos_w=NS(torch=pos), joint_vel=NS(torch=jvel)),
        )
        env = NS(scene={"robot": robot}, command_manager=NS(get_command=lambda name: cmd))
        pen = rear_wheel_idle_vel_l2(env, NS(name="robot", joint_ids=[0, 1]))
        self.assertAlmostEqual(float(pen[0]), 0.0, places=6)
        self.assertAlmostEqual(float(pen[1]), 0.0, places=6)
        self.assertAlmostEqual(float(pen[2]), 18.0, places=4)

    def test_handstand_standstill_brake_targets_settled_zero_cmd_only(self):
        from thunder_lab3.tasks.handstand.mdp.rewards import (
            handstand_standstill_brake_l2,
            handstand_standstill_precision_exp,
        )

        # 5 envs:
        # [0] 4-wheel standstill -> gated 0
        # [1] handstand glide (v_fwd=0.5) -> gated 0
        # [2] handstand during kick-up grace (t=0.5s < 1.2s) -> gated 0
        # [3] settled handstand standstill dead-still (dq=0, v=0) -> brake=0, precision=1
        # [4] settled handstand standstill rocking (dq=+-6 rad/s, v=0.6 m/s) -> high brake, low precision
        cmd = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        g_star = target_gravity_b(cmd[:, 3], cmd[:, 2])
        elapsed = torch.tensor([3.0, 3.0, 0.5, 3.0, 3.0], dtype=torch.float32)
        jvel = torch.tensor([[5.0, -5.0], [6.0, -6.0], [10.0, -10.0], [0.0, 0.0], [6.0, -6.0]], dtype=torch.float32)
        lvel = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.6, 0.0, 0.0]])
        robot = NS(
            data=NS(
                projected_gravity_b=NS(torch=g_star),
                joint_vel=NS(torch=jvel),
                root_lin_vel_w=NS(torch=lvel),
            )
        )
        term = NS(time_since_mode_switch=elapsed)
        env = NS(
            scene={"robot": robot},
            command_manager=NS(get_command=lambda name: cmd, get_term=lambda name: term),
        )
        cfg = NS(name="robot", joint_ids=[0, 1])
        brake = handstand_standstill_brake_l2(env, cfg)
        prec = handstand_standstill_precision_exp(env, cfg)
        for idx in (0, 1, 2):
            self.assertAlmostEqual(float(brake[idx]), 0.0, places=6)
            self.assertAlmostEqual(float(prec[idx]), 0.0, places=6)
        self.assertAlmostEqual(float(brake[3]), 0.0, places=6)
        self.assertAlmostEqual(float(prec[3]), 1.0, places=5)
        self.assertGreater(float(brake[4]), 2.0)
        self.assertLess(float(prec[4]), 0.05)

    def test_soft_kickup_penalties_target_excess_during_transition_only(self):
        from thunder_lab3.tasks.handstand.mdp.rewards import (
            kickup_actuation_excess_l2,
            kickup_pitch_rate_excess_l2,
        )

        # 4 envs:
        # [0] 4-wheel mode (violent velocities) -> masked 0
        # [1] RSI handstand spawn (elapsed=10.0 >= 1.5s) -> masked 0
        # [2] smooth kick-up within caps (|wy|=2.8<=3.2, |dq_leg|=9<=10, |dq_w|=16<=18) -> 0
        # [3] violent kick-up (|wy|=6.5, |dq_leg|=17, |dq_w|=35) -> large penalties
        cmd = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        elapsed = torch.tensor([0.3, 10.0, 0.5, 0.3], dtype=torch.float32)
        ang_vel = torch.tensor(
            [[0.0, 6.5, 0.0], [0.0, 6.5, 0.0], [0.0, -2.8, 0.0], [0.0, 6.5, 0.0]],
            dtype=torch.float32,
        )
        jvel = torch.zeros((4, 16), dtype=torch.float32)
        jvel[0, 1] = 17.0
        jvel[0, 12] = -35.0
        jvel[1, 1] = 17.0
        jvel[1, 12] = -35.0
        jvel[2, 1] = 9.0
        jvel[2, 12] = -16.0
        jvel[3, 1] = 17.0
        jvel[3, 4] = -17.0
        jvel[3, 12] = -35.0
        jvel[3, 13] = 35.0
        robot = NS(data=NS(root_ang_vel_b=NS(torch=ang_vel), joint_vel=NS(torch=jvel)))
        term = NS(time_since_mode_switch=elapsed)
        env = NS(
            num_envs=4,
            device=cmd.device,
            scene={"robot": robot},
            command_manager=NS(get_command=lambda name: cmd, get_term=lambda name: term),
        )
        leg_cfg = NS(name="robot", joint_ids=list(range(12)))
        whl_cfg = NS(name="robot", joint_ids=[12, 13])
        p_pitch = kickup_pitch_rate_excess_l2(env)
        p_act = kickup_actuation_excess_l2(env, leg_cfg, whl_cfg)
        for idx in (0, 1, 2):
            self.assertAlmostEqual(float(p_pitch[idx]), 0.0, places=6)
            self.assertAlmostEqual(float(p_act[idx]), 0.0, places=6)
        self.assertAlmostEqual(float(p_pitch[3]), (6.5 - 3.2) ** 2, places=4)
        self.assertGreater(float(p_act[3]), 8.0)

    def test_kickup_scurve_ramps_reference_pitch_smoothly_and_spares_rsi(self):
        from thunder_lab3.tasks.handstand.mdp.rewards import orientation_shaping

        # 5 envs:
        # [0] 4-wheel flat -> target 0 deg (exact match = 1.0)
        # [1] RSI handstand (elapsed=10.0s) at 84 deg -> target 84 deg (exact match = 1.0)
        # [2] kick-up midpoint (elapsed=0.45s / 0.90s) at 42 deg -> target 42 deg (exact match = 1.0)
        # [3] kick-up midpoint (elapsed=0.45s / 0.90s) snapped early to 84 deg -> penalized (< 0.25)
        # [4] kick-up finished (elapsed=0.90s) at 84 deg -> target 84 deg (exact match = 1.0)
        cmd = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        elapsed = torch.tensor([0.2, 10.0, 0.45, 0.45, 0.90], dtype=torch.float32)
        g_flat = target_gravity_b(torch.tensor([0.0]), torch.tensor([0.0]))[0]
        g_mid = target_gravity_b(torch.tensor([0.5]), torch.tensor([0.0]))[0]
        g_hs = target_gravity_b(torch.tensor([1.0]), torch.tensor([0.0]))[0]
        grav = torch.stack([g_flat, g_hs, g_mid, g_hs, g_hs], dim=0)
        robot = NS(data=NS(projected_gravity_b=NS(torch=grav)))
        term = NS(time_since_mode_switch=elapsed)
        env = NS(
            num_envs=5,
            device=cmd.device,
            scene={"robot": robot},
            command_manager=NS(get_command=lambda name: cmd, get_term=lambda name: term),
        )
        rew = orientation_shaping(env, sigma=0.25, kickup_ramp_s=0.90)
        self.assertAlmostEqual(float(rew[0]), 1.0, places=5)
        self.assertAlmostEqual(float(rew[1]), 1.0, places=5)
        self.assertAlmostEqual(float(rew[2]), 1.0, places=5)
        self.assertLess(float(rew[3]), 0.25)
        self.assertAlmostEqual(float(rew[4]), 1.0, places=5)

    def test_kickup_torque_cap_and_front_leg_symmetry_target_imbalance_during_kickup_only(self):
        from thunder_lab3.tasks.handstand.mdp.rewards import (
            kickup_front_leg_symmetry_l2,
            kickup_leg_torque_excess_l2,
        )

        # 4 envs:
        # [0] 4-wheel with asymmetric 114 Nm -> masked 0
        # [1] RSI handstand (elapsed=10.0s) with asymmetric 114 Nm -> masked 0
        # [2] kick-up with balanced 50/50 front legs (FR=-70 Nm, FL=+70 Nm, mirror q) -> 0 on both!
        # [3] kick-up with Trial-3 asymmetric load (FR=-59 Nm, FL=+114 Nm, 0.43 rad lag) -> high cost on both!
        cmd = torch.tensor(
            [
                [0.0, 0.0, 7.5, 0.0],
                [0.0, 0.0, 7.5, 1.0],
                [0.0, 0.0, 7.5, 1.0],
                [0.0, 0.0, 7.5, 1.0],
            ],
            dtype=torch.float32,
        )
        elapsed = torch.tensor([0.26, 10.0, 0.26, 0.26], dtype=torch.float32)
        q = torch.zeros((4, 16), dtype=torch.float32)
        tau = torch.zeros((4, 16), dtype=torch.float32)
        # Env 2: exact mirror q & 70 Nm balanced torque
        q[2, 1], q[2, 2], q[2, 4], q[2, 5] = -0.50, 1.50, 0.50, -1.50
        tau[2, 1], tau[2, 4] = -70.0, 70.0
        # Envs 0, 1, 3: asymmetric load matching Trial 3 L0886 (-59.3 vs +114.3 Nm)
        for idx in (0, 1, 3):
            q[idx, 1], q[idx, 2], q[idx, 4], q[idx, 5] = -0.71, 1.74, 0.28, -1.27
            tau[idx, 1], tau[idx, 4] = -59.3, 114.3

        robot = NS(
            joint_names=list(JOINTS),
            data=NS(joint_pos=NS(torch=q), applied_torque=NS(torch=tau)),
        )
        term = NS(time_since_mode_switch=elapsed)
        env = NS(
            num_envs=4,
            device=cmd.device,
            scene={"robot": robot},
            command_manager=NS(get_command=lambda name: cmd, get_term=lambda name: term),
        )
        leg_cfg = NS(name="robot", joint_ids=list(range(12)))
        p_tau = kickup_leg_torque_excess_l2(env, leg_cfg)
        p_sym = kickup_front_leg_symmetry_l2(env)
        for idx in (0, 1, 2):
            self.assertAlmostEqual(float(p_tau[idx]), 0.0, places=5)
            self.assertAlmostEqual(float(p_sym[idx]), 0.0, places=5)
        self.assertAlmostEqual(float(p_tau[3]), (114.3 - 70.0) ** 2, places=2)
        self.assertGreater(float(p_sym[3]), 2.0)
        # v2.19: 78 Nm threshold gives zero cost to healthy 78 Nm slippery kick-up while penalizing 114.3 Nm spike
        tau_78 = tau.clone()
        tau_78[2, 1], tau_78[2, 4] = -78.0, 78.0
        robot.data.applied_torque = NS(torch=tau_78)
        p_tau_78 = kickup_leg_torque_excess_l2(env, leg_cfg, threshold=78.0)
        self.assertAlmostEqual(float(p_tau_78[2]), 0.0, places=5)
        self.assertAlmostEqual(float(p_tau_78[3]), (114.3 - 78.0) ** 2, places=2)

    def test_v220_landing_symmetry_torque_cap_and_target_rate_excess(self):
        from thunder_lab3.tasks.handstand.mdp.actions import compute_target_rate_rad_s
        from thunder_lab3.tasks.handstand.mdp.rewards import (
            landing_front_leg_symmetry_l2,
            landing_leg_torque_excess_l2,
            leg_target_rate_excess_l2,
        )

        # 4 envs:
        # [0] handstand kick-up (cmd3=1) with 120 Nm -> landing mask 0
        # [1] settled 4W spin (elapsed=10.0) with 120 Nm -> landing mask 0
        # [2] landing with balanced 78 Nm mirror front legs -> 0 on both!
        # [3] mid-spin landing with 120 Nm solo FR catch -> strong cost on both!
        cmd = torch.tensor(
            [
                [0.0, 0.0, -7.5, 1.0],
                [0.0, 0.0, -7.5, 0.0],
                [0.0, 0.0, -7.5, 0.0],
                [0.0, 0.0, -7.5, 0.0],
            ],
            dtype=torch.float32,
        )
        elapsed = torch.tensor([0.5, 10.0, 0.5, 0.5], dtype=torch.float32)
        q = torch.zeros((4, 16), dtype=torch.float32)
        tau = torch.zeros((4, 16), dtype=torch.float32)
        q[2, 1], q[2, 2], q[2, 4], q[2, 5] = -0.80, 1.80, 0.80, -1.80
        tau[2, 1], tau[2, 4] = -78.0, 78.0
        for idx in (0, 1, 3):
            q[idx, 1], q[idx, 2], q[idx, 4], q[idx, 5] = -1.05, 1.90, 0.45, -1.35
            tau[idx, 1], tau[idx, 4] = -120.0, 35.0

        # Target slew rates: [0]=0 (reset), [1]=11.0 rad/s (free), [2]=15.0 rad/s (gentle), [3]=70.3 rad/s (teleport)
        dt = 0.02
        delta = torch.zeros((4, 12), dtype=torch.float32)
        delta[1, 11] = 11.0 * dt
        delta[2, 11] = 15.0 * dt
        delta[3, 11] = 70.3 * dt
        torch.testing.assert_close(
            compute_target_rate_rad_s(delta, torch.zeros_like(delta), dt)[:, 11],
            torch.tensor([0.0, 11.0, 15.0, 70.3]),
            atol=1e-4,
            rtol=0.0,
        )

        robot = NS(
            joint_names=list(JOINTS),
            data=NS(joint_pos=NS(torch=q), applied_torque=NS(torch=tau)),
        )
        term = NS(time_since_mode_switch=elapsed)
        act_term = NS(target_step_delta=delta)
        env = NS(
            num_envs=4,
            device=cmd.device,
            step_dt=dt,
            scene={"robot": robot},
            command_manager=NS(get_command=lambda name: cmd, get_term=lambda name: term),
            action_manager=NS(get_term=lambda name: act_term),
        )
        leg_cfg = NS(name="robot", joint_ids=list(range(12)))
        p_tau = landing_leg_torque_excess_l2(env, leg_cfg)
        p_sym = landing_front_leg_symmetry_l2(env)
        for idx in (0, 1, 2):
            self.assertAlmostEqual(float(p_tau[idx]), 0.0, places=5)
            self.assertAlmostEqual(float(p_sym[idx]), 0.0, places=5)
        self.assertAlmostEqual(float(p_tau[3]), (120.0 - 78.0) ** 2, places=2)
        self.assertGreater(float(p_sym[3]), 4.0)

        p_rate = leg_target_rate_excess_l2(env)
        self.assertAlmostEqual(float(p_rate[0]), 0.0, places=6)
        self.assertAlmostEqual(float(p_rate[1]), 0.0, places=5)
        self.assertAlmostEqual(float(p_rate[2]), ((15.0 - 11.0) / 10.0) ** 2, places=4)
        self.assertAlmostEqual(float(p_rate[3]), ((70.3 - 11.0) / 10.0) ** 2, places=3)

    def test_v221_handstand_inplace_anchor_pins_creep_and_spin_orbit_while_snapping_on_move_and_reset(self):
        from thunder_lab3.tasks.handstand.mdp.rewards import handstand_inplace_anchor_l2

        # 4 envs:
        # [0] moving handstand (vx=1.0) -> anchor snaps, cost == 0
        # [1] dead-still handstand jittering within +-1.5 cm -> cost == 0
        # [2] slow creep handstand drifting at 0.15 m/s -> high anchor penalty
        # [3] Pose D' spin orbiting a 10 cm circle at 10 rad/s -> high anchor penalty
        g_b = torch.tensor([[math.sin(math.radians(84.0)), 0.0, -math.cos(math.radians(84.0))]], dtype=torch.float32)
        g_d = torch.tensor([[math.sin(math.radians(89.0)), 0.0, -math.cos(math.radians(89.0))]], dtype=torch.float32)
        g = torch.cat([g_b, g_b, g_b, g_d], dim=0)
        cmd = torch.tensor(
            [
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 10.5, 1.0],
            ],
            dtype=torch.float32,
        )
        pos = torch.zeros((4, 3), dtype=torch.float32)
        robot = NS(data=NS(root_pos_w=NS(torch=pos), projected_gravity_b=NS(torch=g)))
        term = NS(time_since_mode_switch=torch.full((4,), 5.0))
        ep_len = torch.full((4,), 100, dtype=torch.long)
        env = NS(
            num_envs=4,
            device=cmd.device,
            step_dt=0.02,
            episode_length_buf=ep_len,
            scene={"robot": robot},
            command_manager=NS(get_command=lambda name: cmd, get_term=lambda name: term),
        )
        for step in range(150):  # 3.0 s
            t = step * 0.02
            pos[0, 0] = 1.0 * t
            pos[1, 0] = 0.015 * math.sin(4.0 * t)
            pos[2, 0] = 0.15 * t
            pos[3, 0] = 0.10 * math.cos(10.0 * t)
            pos[3, 1] = 0.10 * math.sin(10.0 * t)
            cost = handstand_inplace_anchor_l2(env)
        self.assertAlmostEqual(float(cost[0]), 0.0, places=6)
        self.assertAlmostEqual(float(cost[1]), 0.0, places=6)
        self.assertGreater(float(cost[2]), 4.0)
        self.assertGreater(float(cost[3]), 0.5)
        # Episode reset snaps anchor immediately to zero cost
        ep_len[:] = 0
        cost_rst = handstand_inplace_anchor_l2(env)
        torch.testing.assert_close(cost_rst, torch.zeros(4), atol=1e-6, rtol=0.0)

    def test_v222_track_lin_vel_fine_kernel_penalizes_inplace_creep_without_hurting_moving_loco(self):
        from thunder_lab3.tasks.handstand.mdp.rewards import track_lin_vel_horiz_exp

        # 3 envs all aligned in Pose D' / Pose B with 0.18 m/s horizontal velocity error:
        # [0] moving handstand (cmd vx=1.0, actual 1.18) -> broad std=0.5 only (~0.878)
        # [1] in-place Pose D' spin (cmd vx=0, w=10.5, actual drift 0.18) -> fine std=0.12 drops reward sharply!
        # [2] dead-still handstand (cmd vx=0, actual 0.0) -> exact 1.0
        q_b = _quat_from_euler_xyzw(0.0, math.radians(84.0), 0.0)
        q_d = _quat_from_euler_xyzw(0.0, math.radians(89.0), 0.0)
        quat = torch.stack([q_b, q_d, q_b], dim=0)
        g_b = torch.tensor([math.sin(math.radians(84.0)), 0.0, -math.cos(math.radians(84.0))], dtype=torch.float32)
        g_d = torch.tensor([math.sin(math.radians(89.0)), 0.0, -math.cos(math.radians(89.0))], dtype=torch.float32)
        g = torch.stack([g_b, g_d, g_b], dim=0)
        cmd = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 10.5, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
        vel = torch.tensor([[1.18, 0.0, 0.0], [0.18, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
        robot = NS(data=NS(root_lin_vel_w=NS(torch=vel), root_quat_w=NS(torch=quat), projected_gravity_b=NS(torch=g)))
        env = NS(scene={"robot": robot}, command_manager=NS(get_command=lambda name: cmd))
        rew = track_lin_vel_horiz_exp(env)
        self.assertAlmostEqual(float(rew[2]), 1.0, places=5)
        self.assertGreater(float(rew[0]), 0.85)
        self.assertLess(float(rew[1]), float(rew[0]) - 0.25)

    def test_v30_isomorphic_slew_limiter_wheel_kd_center_and_standstill_funnel(self):
        from thunder_lab3.tasks.handstand.config import (
            HANDSTAND_JOINT_FRICTION_WHEEL_RANGE,
            HANDSTAND_KD_SCALE_WHEEL_RANGE,
            HANDSTAND_LEG_TARGET_RATE_LIMIT,
        )
        from thunder_lab3.tasks.handstand.mdp.actions import apply_target_rate_limit
        from thunder_lab3.tasks.handstand.mdp.rewards import (
            handstand_inplace_anchor_l2,
            handstand_standstill_precision_exp,
        )

        # v0.3.2: wheel KD centered near wkd=1.6, full wheel drag coverage [0, 1.0 Nm], exact rl=12 rad/s
        self.assertAlmostEqual(HANDSTAND_LEG_TARGET_RATE_LIMIT, 12.0)
        self.assertGreaterEqual(HANDSTAND_JOINT_FRICTION_WHEEL_RANGE[1], 0.95)
        self.assertLessEqual(HANDSTAND_JOINT_FRICTION_WHEEL_RANGE[1], 1.05)
        self.assertGreaterEqual(HANDSTAND_KD_SCALE_WHEEL_RANGE[0], 1.10)
        self.assertGreaterEqual(HANDSTAND_KD_SCALE_WHEEL_RANGE[1], 1.80)

        # Slew limiter matches BrainStem decode_action_exact (12 rad/s * 0.02 s = 0.24 rad/step)
        prev = torch.zeros((2, 12), dtype=torch.float32)
        curr = torch.tensor([[1.40] * 12, [-0.10] * 12], dtype=torch.float32)
        limited = apply_target_rate_limit(curr, prev, max_rate_rad_s=12.0, dt=0.02)
        torch.testing.assert_close(limited[0], torch.full((12,), 0.24), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(limited[1], torch.full((12,), -0.10), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(apply_target_rate_limit(curr, prev, None, 0.02), curr)

        # Multi-scale standstill precision must give strong nonzero gradient at 0.30 m/s residual cruise (no dead-zone trap!)
        cmd = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 12.0, 1.0]], dtype=torch.float32)
        g_star = target_gravity_b(cmd[:, 3], cmd[:, 2])
        jvel = torch.tensor([[0.0, 0.0], [3.0, -3.0], [35.0, -35.0]], dtype=torch.float32)
        lvel = torch.tensor([[0.0, 0.0, 0.0], [0.30, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
        pos = torch.zeros((3, 3), dtype=torch.float32)
        robot = NS(data=NS(root_pos_w=NS(torch=pos), projected_gravity_b=NS(torch=g_star), joint_vel=NS(torch=jvel), root_lin_vel_w=NS(torch=lvel)))
        term = NS(time_since_mode_switch=torch.full((3,), 5.0))
        ep_len = torch.full((3,), 100, dtype=torch.long)
        env = NS(
            num_envs=3,
            device=cmd.device,
            step_dt=0.02,
            episode_length_buf=ep_len,
            scene={"robot": robot},
            command_manager=NS(get_command=lambda name: cmd, get_term=lambda name: term),
        )
        prec = handstand_standstill_precision_exp(
            env, NS(name="robot", joint_ids=[0, 1]), vel_std=0.04, wheel_std=0.35, broad_vel_std=0.25, broad_wheel_std=2.5, broad_weight=0.40
        )
        self.assertAlmostEqual(float(prec[0]), 1.0, places=5)
        self.assertGreater(float(prec[1]), 0.08)
        self.assertAlmostEqual(float(prec[2]), 0.0, places=6)

        # standstill_boost=2.0 doubles anchor cost ONLY on pure standstill, leaving Pose D' spin untouched
        handstand_inplace_anchor_l2(env, standstill_boost=2.0)
        pos[1, 0] = 0.08
        pos[2, 0] = 0.08
        anc = handstand_inplace_anchor_l2(env, ema_tau_s=10.0, deadband_m=0.02, scale_m=0.10, max_penalty=3.0, standstill_boost=2.0)
        self.assertAlmostEqual(float(anc[1]), 2.0 * float(anc[2]), places=4)

        # Restore v2.22 uniform 1.5 rad/s joint_dq noise so warmstarted student encoder has zero input shift
        try:
            from thunder_lab3.tasks.handstand.mdp.observations import _SharedHandstandNoise
        except ModuleNotFoundError:
            self.skipTest("isaaclab not on PYTHONPATH")
        noise = _SharedHandstandNoise(imu_tilt_bias_rad=0.0, gyro_bias_rad_s=0.0, encoder_zero_bias_rad=0.0)
        raw = torch.zeros((2048, HANDSTAND_FRAME_DIM), dtype=torch.float32)
        out = noise.apply(raw, step=1)
        self.assertGreater(float(out[:, 34:38].abs().max()), 0.06)  # ~1.5 * 0.05 = 0.075

    def test_action_clip_excess_is_zero_inside_bounds_and_monotonic_when_saturated(self):
        from thunder_lab3.tasks.handstand.mdp.actions import compute_clip_excess_raw
        from thunder_lab3.tasks.handstand.mdp.rewards import action_clip_excess_penalty

        # 3 envs: [0] unsaturated inside [-0.41, 0.41], [1] saturated at +9.0, [2] deeper saturation at +18.0
        scale = torch.tensor([0.25, 0.25])
        offset = torch.tensor([0.12, -0.12])
        raw_leg = torch.tensor([[0.0, 0.0], [9.0, -5.0], [18.0, -5.0]], dtype=torch.float32)
        proc_leg = (raw_leg * scale + offset).clamp(-0.41, 0.41)
        leg_ex = compute_clip_excess_raw(raw_leg, proc_leg, scale, offset)
        torch.testing.assert_close(leg_ex[0], torch.zeros(2), atol=1e-6, rtol=0.0)
        self.assertAlmostEqual(float(leg_ex[1, 0]), 9.0 - (0.41 - 0.12) / 0.25, places=4)
        self.assertGreater(float(leg_ex[2, 0]), float(leg_ex[1, 0]) + 8.0)

        raw_w = torch.tensor([[2.0, -2.0], [8.0, -2.0], [8.0, -2.0]], dtype=torch.float32)
        proc_w = (raw_w * 8.0).clamp(-37.7, 37.7)
        wheel_ex = compute_clip_excess_raw(raw_w, proc_w, 8.0, 0.0)
        terms = {"joint_pos": NS(clip_excess_raw=leg_ex), "joint_vel": NS(clip_excess_raw=wheel_ex)}
        env = NS(action_manager=NS(get_term=lambda name: terms[name]))
        pen = action_clip_excess_penalty(env)
        self.assertAlmostEqual(float(pen[0]), 0.0, places=6)
        self.assertGreater(float(pen[1]), 10.0)
        self.assertGreater(float(pen[2]), float(pen[1]) + 15.0)

    def test_handstand_symmetry_is_exact_involution(self):
        try:
            from tensordict import TensorDict
            from thunder_lab3.tasks.handstand.mdp.symmetry import ThunderHandstandSymmetry, ThunderHandstandSymmetryMapper
        except ModuleNotFoundError:
            self.skipTest("go2_rl_lab or tensordict not on PYTHONPATH")
        robot = NS(
            joint_names=list(JOINTS),
            data=NS(default_joint_pos=NS(torch=torch.tensor([[POSE[n] for n in JOINTS]]))),
        )
        env = NS(scene={"robot": robot})
        mapper = ThunderHandstandSymmetryMapper(env)
        frame = torch.randn(5, HANDSTAND_HISTORY_LEN, HANDSTAND_FRAME_DIM)
        obs = TensorDict(
            {"policy": frame.flatten(-2), "single_obs": frame[:, -1].clone(), "critic": torch.randn(5, HANDSTAND_CRITIC_DIM)},
            batch_size=[5],
        )
        twice = mapper.reverse_obs(mapper.reverse_obs(obs))
        for key in obs.keys():
            self.assertTrue(torch.equal(obs[key], twice[key]), key)
        mirrored = mapper.reverse_obs(obs)
        self.assertTrue(torch.equal(mirrored["policy"].reshape(5, HANDSTAND_HISTORY_LEN, HANDSTAND_FRAME_DIM)[:, -1], mirrored["single_obs"]))
        actions = torch.randn(5, 16)
        self.assertTrue(torch.equal(actions, mapper.reverse_joints(mapper.reverse_joints(actions))))
        sym = ThunderHandstandSymmetry(env)
        ids = torch.arange(3, dtype=torch.float32)[:, None]
        out = sym.augment_moe_cts_batch(obs[:3], actions[:3], ids, ids, ids, ids, actions[:3], torch.ones(3, 16), teacher_samples=2)
        self.assertEqual(out[0].batch_size, torch.Size([6]))
        self.assertTrue(sym.exact_equivariance)

    def test_v31_standstill_zero_wheel_torque_reward_and_step_cache(self):
        from thunder_lab3.tasks.handstand.mdp.rewards import (
            handstand_standstill_zero_wheel_torque_l2,
            wheel_self_clearance_l2,
            wheel_self_contact,
        )

        # 4 envs: [0] dead-still equilibrium (tau=0, w_cmd=0 -> 0.0),
        #         [1] steady creep (tau=2 Nm, w_cmd=2 rad/s -> 2.0),
        #         [2] Pose D' spin (cmd w=12 -> gated to 0.0),
        #         [3] huge post-push spike -> clamped cleanly at max_penalty=16.0
        cmd = torch.tensor(
            [
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 12.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        g_star = target_gravity_b(cmd[:, 3], cmd[:, 2])
        tau = torch.tensor([[0.0, 0.0], [2.0, -2.0], [10.0, 10.0], [40.0, -40.0]], dtype=torch.float32)
        w_cmd = torch.tensor([[0.0, 0.0, 0.0, 0.0], [-2.0, 2.0, 0.0, 0.0], [30.0, 30.0, 0.0, 0.0], [20.0, -20.0, 0.0, 0.0]], dtype=torch.float32)
        pos = torch.tensor(
            [[[0.18, -0.22, 0.1], [0.18, 0.22, 0.1], [-0.18, -0.22, 0.1], [-0.18, 0.22, 0.1]]] * 4,
            dtype=torch.float32,
        )
        robot = NS(
            body_names=["fr_foot_Link", "fl_foot_Link", "rr_foot_Link", "rl_foot_Link"],
            data=NS(
                projected_gravity_b=NS(torch=g_star),
                applied_torque=NS(torch=tau),
                body_pos_w=NS(torch=pos),
            ),
        )
        term = NS(time_since_mode_switch=torch.full((4,), 5.0))
        vel_term = NS(processed_actions=w_cmd)
        env = NS(
            num_envs=4,
            device=cmd.device,
            common_step_counter=10,
            scene={"robot": robot},
            command_manager=NS(get_command=lambda name: cmd, get_term=lambda name: term),
            action_manager=NS(get_term=lambda name: vel_term),
        )
        pen = handstand_standstill_zero_wheel_torque_l2(env, NS(name="robot", joint_ids=[0, 1]))
        self.assertAlmostEqual(float(pen[0]), 0.0, places=6)
        self.assertAlmostEqual(float(pen[1]), 2.0, places=5)
        self.assertAlmostEqual(float(pen[2]), 0.0, places=6)
        self.assertAlmostEqual(float(pen[3]), 16.0, places=5)
        # Step cache shares wheel pair distances between clearance and termination and refreshes on step++
        self.assertAlmostEqual(float(wheel_self_clearance_l2(env)[0]), 0.0, places=6)
        self.assertFalse(bool(wheel_self_contact(env)[0]))
        pos[0, 0, 0] = 0.095
        pos[0, 2, 0] = -0.095
        env.common_step_counter = 11
        self.assertTrue(bool(wheel_self_contact(env)[0]))

    def test_v31_exact_equivariant_actor_critic_and_exporter_parity(self):
        import tempfile
        try:
            from tensordict import TensorDict
            from rsl_rl.moe_cts.modules.actor_critic import ActorCriticMoECTS
            from thunder_lab3.training.exporter import export_jit
        except ModuleNotFoundError:
            self.skipTest("tensordict or rsl_rl not on PYTHONPATH")
        from thunder_lab3.tasks.handstand.config import (
            HANDSTAND_ACTION_PERM_16,
            HANDSTAND_FRAME_PERM_54,
            HANDSTAND_FRAME_SIGN_54,
        )

        # Lightweight dependency-free mirror mapper for CPU test
        perm54 = torch.tensor(HANDSTAND_FRAME_PERM_54, dtype=torch.long)
        sign54 = torch.tensor(HANDSTAND_FRAME_SIGN_54, dtype=torch.float32)
        perm16 = torch.tensor(HANDSTAND_ACTION_PERM_16, dtype=torch.long)

        class _LocalMapper:
            @staticmethod
            def reverse_frame(x):
                return x.index_select(-1, perm54) * sign54

            @staticmethod
            def reverse_policy_history(x):
                return (x.reshape(-1, HANDSTAND_HISTORY_LEN, HANDSTAND_FRAME_DIM).index_select(-1, perm54) * sign54).reshape_as(x)

            @staticmethod
            def reverse_critic(x):
                return x  # symmetric stub for critic shape check

            @staticmethod
            def reverse_joints(x):
                return -x.index_select(-1, perm16)

            @staticmethod
            def permute_joints(x):
                return x.index_select(-1, perm16)

        torch.manual_seed(0)
        frame = torch.randn(4, HANDSTAND_HISTORY_LEN, HANDSTAND_FRAME_DIM)
        obs = TensorDict(
            {"policy": frame.flatten(1), "single_obs": frame[:, -1].clone(), "critic": torch.randn(4, HANDSTAND_CRITIC_DIM)},
            batch_size=[4],
        )
        policy = ActorCriticMoECTS(
            obs,
            {"policy": ["policy"], "critic": ["critic"]},
            16,
            actor_hidden_dims=[64, 32],
            critic_hidden_dims=[64, 32],
            teacher_encoder_hidden_dims=[64, 32],
            student_encoder_hidden_dims=[64, 32, 32],
            expert_num=4,
            latent_dim=16,
        ).eval()
        raw_keys = list(policy.state_dict().keys())
        mapper = _LocalMapper()
        policy.set_exact_symmetry(mapper)
        # Attaching exact symmetry MUST NOT alter checkpoint state_dict keys (warmstart lock!)
        self.assertEqual(list(policy.state_dict().keys()), raw_keys)

        mir_obs = TensorDict(
            {
                "policy": mapper.reverse_policy_history(obs["policy"]),
                "single_obs": mapper.reverse_frame(obs["single_obs"]),
                "critic": mapper.reverse_critic(obs["critic"]),
            },
            batch_size=[4],
        )
        with torch.no_grad():
            a_orig = policy.act_inference(obs)
            a_mir = policy.act_inference(mir_obs)
            torch.testing.assert_close(a_mir, mapper.reverse_joints(a_orig), atol=1e-5, rtol=0.0)
            v_orig = policy.evaluate(obs, is_teacher=False)
            v_mir = policy.evaluate(mir_obs, is_teacher=False)
            torch.testing.assert_close(v_mir, v_orig, atol=1e-5, rtol=0.0)
            # Exported TorchScript policy auto-enables exact_symmetry and matches act_inference bit-for-bit
            with tempfile.TemporaryDirectory() as tmp:
                jit_path = export_jit(policy, tmp, filename="policy_sym.pt")
                loaded = torch.jit.load(str(jit_path)).eval()
                torch.testing.assert_close(loaded(obs["policy"]), a_orig, atol=1e-5, rtol=0.0)
                torch.testing.assert_close(loaded(mir_obs["policy"]), mapper.reverse_joints(a_orig), atol=1e-5, rtol=0.0)

    def test_v032_smooth_hip_splay_is_zero_at_origin_and_smooth_for_large_angles(self):
        from thunder_lab3.tasks.handstand.mdp.rewards import front_hip_splay_l1, rear_hip_splay_l1

        # 3 envs: [0] exact 0 splay in Pose D' -> 0.0; [1] tiny 0.01 rad jitter -> quadratic smooth (<< 0.01);
        #         [2] large 0.40 rad splay -> approaches linear L1 (~0.37 per hip)
        q = torch.zeros((3, 16), dtype=torch.float32)
        q[1, [0, 3, 6, 9]] = torch.tensor([0.01, -0.01, 0.01, -0.01])
        q[2, [0, 3, 6, 9]] = torch.tensor([0.40, -0.40, 0.40, -0.40])
        cmd = torch.tensor([[0.0, 0.0, 12.0, 1.0]] * 3, dtype=torch.float32)
        robot = NS(joint_names=list(JOINTS), data=NS(joint_pos=NS(torch=q)))
        env = NS(scene={"robot": robot}, command_manager=NS(get_command=lambda name: cmd))
        f_pen = front_hip_splay_l1(env)
        r_pen = rear_hip_splay_l1(env)
        self.assertAlmostEqual(float(f_pen[0]), 0.0, places=6)
        self.assertAlmostEqual(float(r_pen[0]), 0.0, places=6)
        self.assertLess(float(f_pen[1]), 0.004)  # smooth near 0 (raw L1 would be 0.020)
        self.assertGreater(float(f_pen[2]), 0.70)
        torch.testing.assert_close(f_pen, r_pen, atol=1e-6, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
