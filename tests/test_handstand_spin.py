"""Dependency-free CPU unit tests for Thunder-Handstand-Spin-v0 math, URDF limits, symmetry & CLI."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
import unittest

import torch

from thunder_lab3.assets.contract import POSE, packaged_urdf, validate_urdf
from thunder_lab3.tasks.handstand.config import (
    HANDSTAND_ACTOR_OBS_DIM,
    HANDSTAND_CRITIC_DIM,
    HANDSTAND_FRAME_DIM,
    HANDSTAND_HISTORY_LEN,
    HANDSTAND_POSE,
    HANDSTAND_TASK_ID,
    handstand_alignment_gate,
    handstand_curriculum_state,
    horizontal_heading_frame,
    scale_handstand_command_obs,
    target_gravity_b,
    thomas_flare_rear_targets,
    vertical_spin_rate,
)
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS
from thunder_lab3.tasks.thunder.mdp.symmetry import JOINT_PERM
from thunder_lab3.training.checkpoint import fresh_signature, validate_signature
from thunder_lab3.training.history import validate_observations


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
    def test_handstand_pose_validates_against_thunder_v5_urdf_and_is_symmetric(self):
        asset = validate_urdf(packaged_urdf(), pose=HANDSTAND_POSE)
        self.assertGreater(asset["total_urdf_mass_kg"], 48.0)
        q = torch.tensor([HANDSTAND_POSE[name] for name in JOINTS[:12]])
        torch.testing.assert_close(q, -q[list(JOINT_PERM[:12])], atol=1e-7, rtol=0.0)

    def test_horizontal_heading_frame_is_continuous_from_flat_to_vertical_handstand(self):
        for yaw_deg in (-135.0, -90.0, 0.0, 45.0, 90.0, 180.0):
            yaw = math.radians(yaw_deg)
            expected_fh = torch.tensor([math.cos(yaw), math.sin(yaw)])
            expected_yh = torch.tensor([-math.sin(yaw), math.cos(yaw)])
            for pitch_deg in (0.0, 45.0, 82.0, 88.0, 90.0):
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

    def test_thomas_flare_targets_stay_in_urdf_limits_and_satisfy_sagittal_symmetry(self):
        asset = validate_urdf(packaged_urdf(), pose=POSE)
        limits = asset["joint_position_limits"]
        rear_names = ("rr_hip_joint", "rr_thigh_joint", "rr_calf_joint", "rl_hip_joint", "rl_thigh_joint", "rl_calf_joint")
        phi = torch.linspace(0.0, 2.0 * math.pi, 360)
        targets = thomas_flare_rear_targets(torch.sin(phi), torch.cos(phi))
        for idx, name in enumerate(rear_names):
            lo, hi = limits[name]
            self.assertGreaterEqual(float(targets[:, idx].min()), lo + 0.02, name)
            self.assertLessEqual(float(targets[:, idx].max()), hi - 0.02, name)
        # Sagittal reflection swaps RR<->RL, negates all joints, and shifts phase by pi (negates sin, cos)
        shifted = thomas_flare_rear_targets(-torch.sin(phi), -torch.cos(phi))
        mirrored = -shifted[:, [3, 4, 5, 0, 1, 2]]
        torch.testing.assert_close(mirrored, targets, atol=1e-6, rtol=0.0)

    def test_curriculum_schedules_ramp_smoothly_to_high_speed_spin(self):
        c0 = handstand_curriculum_state(0)
        cmid = handstand_curriculum_state(3000)
        cmax = handstand_curriculum_state(10000)
        self.assertAlmostEqual(c0["rsi_prob"], 0.50)
        self.assertAlmostEqual(cmax["rsi_prob"], 0.25)
        self.assertLess(c0["flare_spin_max"], cmid["flare_spin_max"])
        self.assertAlmostEqual(cmax["flare_spin_max"], 10.5)
        self.assertAlmostEqual(cmax["handstand_lin_vel_max"], 1.5)

    def test_target_gravity_and_alignment_gate(self):
        g_flat = target_gravity_b(torch.tensor([0.0]), torch.tensor([0.0]))
        torch.testing.assert_close(g_flat[0], torch.tensor([0.0, 0.0, -1.0]), atol=1e-6, rtol=0.0)
        g_hs = target_gravity_b(torch.tensor([1.0]), torch.tensor([0.0]))
        self.assertGreater(float(g_hs[0, 0]), 0.99)
        self.assertAlmostEqual(float(handstand_alignment_gate(g_hs, g_hs)[0]), 1.0, places=5)
        self.assertAlmostEqual(float(handstand_alignment_gate(g_flat, g_hs)[0]), 0.0, places=5)

    def test_observation_and_checkpoint_signatures_support_57_135_layout(self):
        frame = torch.randn(4, HANDSTAND_HISTORY_LEN, HANDSTAND_FRAME_DIM)
        obs = {"policy": frame.flatten(1), "single_obs": frame[:, -1].clone(), "critic": torch.randn(4, HANDSTAND_CRITIC_DIM)}
        validate_observations(obs, critic_dim=HANDSTAND_CRITIC_DIM, frame_dim=HANDSTAND_FRAME_DIM)
        sig = fresh_signature(critic_dim=HANDSTAND_CRITIC_DIM, frame_dim=HANDSTAND_FRAME_DIM)
        validate_signature(sig, critic_dim=HANDSTAND_CRITIC_DIM, frame_dim=HANDSTAND_FRAME_DIM)
        scaled = scale_handstand_command_obs(torch.tensor([[1.0, -0.5, 8.0, 1.0, 1.0, 0.5, -0.5]]))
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


if __name__ == "__main__":
    unittest.main()
