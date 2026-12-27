"""Unit tests for v0.0.20b stair speed curriculum ramp, positive reward hygiene, and pure-yaw rhythm/lift parity."""
from __future__ import annotations

import types
import unittest
from unittest import mock

import torch

from thunder_lab3.tasks.thunder import config as C
from thunder_lab3.tasks.thunder.mdp import terms as T


class TestV0020bFixes(unittest.TestCase):
    def test_01_config_stair_ramp_and_wheel_slip_and_yaw_rhythm_constants(self):
        self.assertEqual(C.VERSION, "0.0.20f")
        self.assertLessEqual(C.WHEEL_SLIP_STAIRS_UP_SCALE, 2.0)
        self.assertGreaterEqual(C.AIRBORNE_WHEEL_SPIN_STAIRS_UP_CAP_MPS, 2.2)
        self.assertEqual(C.STAIR_SPEED_RAMP_START_ITER, 35)
        self.assertEqual(C.STAIR_SPEED_RAMP_END_ITER, 385)
        self.assertAlmostEqual(C.STAIR_SPEED_RAMP_START_MPS, 1.40, places=4)
        self.assertGreaterEqual(C.OMNI_TROT_MIN_LIFT_M, 0.050)
        self.assertGreaterEqual(C.OMNI_TROT_MAX_LIFT_M, 0.075)
        self.assertGreaterEqual(C.PURE_YAW_TROT_RHYTHM_WEIGHT, 3.2)
        self.assertGreaterEqual(C.OMNI_REF_TRACK_WEIGHT, 4.0)
        self.assertGreaterEqual(C.YAW_STALL_FLAT_PURE_WHEEL_DIFF_MIN_RAD_S, 6.0)
        self.assertLessEqual(abs(C.FLAT_ANTI_FLING_WEIGHT), 1.8)

    def test_02_omni_ref_track_fires_at_0p3_rad_s_from_standstill(self):
        # Previously signed_wz > 0.12 returned EXACT 0.0 at standstill for cmd_wz = +-0.30 rad/s!
        n = 2
        cmd = torch.tensor([[0.0, 0.0, 0.30], [0.0, 0.0, -0.30]], dtype=torch.float32)
        q_leg = torch.tensor([
            [-0.12, -0.93, 1.96, 0.12, 0.93, -1.96, 0.12, 0.93, -1.96, -0.12, -0.93, 1.96],
            [-0.12, -0.93, 1.96, 0.12, 0.93, -1.96, 0.12, 0.93, -1.96, -0.12, -0.93, 1.96],
        ], dtype=torch.float32)
        # Diagonal A airborne (FL+RR lifted 5 cm, FR+RL grounded) while act_wz = 0.0 (tick 1 from standstill!)
        forces = torch.zeros((n, 4, 3), dtype=torch.float32)
        forces[:, [0, 3], 2] = 200.0
        wpos = torch.zeros((n, 4, 3), dtype=torch.float32)
        wpos[:, [1, 2], 2] = 0.055

        class _Scene(dict):
            pass

        sc = _Scene(robot=types.SimpleNamespace(data=types.SimpleNamespace(
            joint_pos=q_leg,
            root_lin_vel_b=torch.zeros((n, 3)),
            root_ang_vel_b=torch.zeros((n, 3)),
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * n),
            body_pos_w=wpos,
        )))
        sensor = types.SimpleNamespace(
            data=types.SimpleNamespace(net_normal_forces_w=forces),
            compute_first_contact=lambda dt: torch.zeros((n, 4)),
        )
        sc.sensors = {"contact_forces": sensor}
        env = types.SimpleNamespace(
            num_envs=n,
            device=torch.device("cpu"),
            step_dt=0.02,
            episode_length_buf=torch.tensor([50, 50], dtype=torch.long),
            scene=sc,
            command_manager=types.SimpleNamespace(get_command=lambda name: cmd),
        )
        asset_cfg = types.SimpleNamespace(name="robot", joint_ids=list(range(12)), body_ids=[0, 1, 2, 3])
        sensor_cfg = types.SimpleNamespace(name="contact_forces", body_ids=[0, 1, 2, 3])
        term = T.OmniKinematicRefTrack(types.SimpleNamespace(), env)
        with mock.patch.object(T, "_locally_flat_ground_mask", return_value=torch.tensor([True, True])),              mock.patch.object(T, "_airborne_landing_exempt_mask", return_value=(None, None, None)):
            rew = term(env, asset_cfg, sensor_cfg)
        self.assertGreater(float(rew[0]), 0.05)
        self.assertGreater(float(rew[1]), 0.05)

    def test_03_pure_yaw_trot_rhythm_penalizes_diagonal_pair_lift_limp(self):
        # Env 0: symmetric 6 cm lift on both Pair A and Pair B -> higher reward
        # Env 1: 2x limp (Pair A = 6 cm, Pair B = 1.5 cm) -> penalized by pair_lift_ema parity!
        n = 2
        cmd = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=torch.float32)

        class _Scene(dict):
            pass

        wpos = torch.zeros((n, 4, 3), dtype=torch.float32)
        forces = torch.zeros((n, 4, 3), dtype=torch.float32)
        sc = _Scene(robot=types.SimpleNamespace(data=types.SimpleNamespace(
            root_ang_vel_b=torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
            root_lin_vel_b=torch.zeros((n, 3)),
            body_pos_w=wpos,
        )))
        sensor = types.SimpleNamespace(
            data=types.SimpleNamespace(net_normal_forces_w=forces, last_air_time=torch.full((n, 4), 0.18)),
            compute_first_contact=lambda dt: torch.zeros((n, 4)),
        )
        sc.sensors = {"contact_forces": sensor}
        env = types.SimpleNamespace(
            num_envs=n,
            device=torch.device("cpu"),
            step_dt=0.02,
            episode_length_buf=torch.tensor([50, 50], dtype=torch.long),
            scene=sc,
            command_manager=types.SimpleNamespace(get_command=lambda name: cmd),
        )
        asset_cfg = types.SimpleNamespace(name="robot", body_ids=[0, 1, 2, 3])
        sensor_cfg = types.SimpleNamespace(name="contact_forces", body_ids=[0, 1, 2, 3])
        term = T.PureYawTrotRhythm(types.SimpleNamespace(), env)

        def _fake_mask(e, names):
            if "flat" in names:
                return torch.tensor([True, True])
            return torch.tensor([False, False])

        with mock.patch.object(T, "_terrain_type_mask", side_effect=_fake_mask):
            # Alternate 20 steps of Pair A (FL+RR air) and Pair B (FR+RL air)
            for step in range(40):
                forces.zero_()
                wpos.zero_()
                if (step // 5) % 2 == 0:
                    # Pair A: FR+RL grounded, FL+RR lifted 6.5 cm on both envs
                    forces[:, [0, 3], 2] = 200.0
                    wpos[:, [1, 2], 2] = 0.065
                else:
                    # Pair B: FL+RR grounded, FR+RL lifted 6.5 cm on env 0 vs 1.2 cm limp on env 1
                    forces[:, [1, 2], 2] = 200.0
                    wpos[0, [0, 3], 2] = 0.065
                    wpos[1, [0, 3], 2] = 0.012
                rew = term(env, asset_cfg, sensor_cfg)
        # Env 0 symmetric pair lift EMA must beat Env 1 limping pair lift EMA
        gap0 = abs(float(term.pair_lift_ema[0, 0] - term.pair_lift_ema[0, 1]))
        gap1 = abs(float(term.pair_lift_ema[1, 0] - term.pair_lift_ema[1, 1]))
        self.assertLess(gap0, 0.05)
        self.assertGreater(gap1, 0.25)
        self.assertGreater(float(rew[0]), float(rew[1]) * 1.4)


if __name__ == "__main__":
    unittest.main()
