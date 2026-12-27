"""Unit tests for v0.0.20c zero-leak stair range ramp, backward ramp, Step-1 snag lift recovery, and positive reward balance."""
from __future__ import annotations

import math
import types
import unittest
from unittest import mock

import torch

from thunder_lab3.tasks.thunder import commands as CMD
from thunder_lab3.tasks.thunder import config as C
from thunder_lab3.tasks.thunder import env_cfg as E
from thunder_lab3.tasks.thunder.mdp import terms as T


class TestV0020cFixes(unittest.TestCase):
    def test_01_config_and_env_cfg_wiring(self):
        self.assertEqual(C.VERSION, "0.0.20f")
        self.assertAlmostEqual(C.STAIR_SPEED_RAMP_START_MPS, 1.40, places=4)
        self.assertAlmostEqual(C.STAIR_SPEED_RAMP_REV_START_MPS, 1.20, places=4)
        self.assertEqual(C.STAIR_SPEED_RAMP_END_ITER, 385)
        self.assertEqual(C.STAIRS_UP_BACKWARD_RAMP_START_ITER, 35)
        self.assertEqual(C.STAIRS_UP_BACKWARD_RAMP_END_ITER, 235)
        self.assertGreaterEqual(C.FRESH_TRACK_LIN_WEIGHT, 5.0)
        self.assertGreaterEqual(C.STAIR_RISER_SNAG_RECOVERY_WEIGHT, 1.5)
        self.assertLessEqual(C.STAIRS_UP_WHEELIE_AIR_PITCH_DEG, 25.0)
        self.assertGreaterEqual(C.LOCAL_FLAT_SCAN_X_RANGE_M[1], 0.70)
        self.assertGreaterEqual(C.SYMMETRY_MIRROR_LOSS_COEF, 0.06)
        rc = E.FreshRewardsCfg()
        self.assertIs(rc.stair_riser_snag_recovery_bonus.func, T.stair_riser_snag_recovery_bonus)
        self.assertEqual(rc.stair_riser_snag_recovery_bonus.weight, C.STAIR_RISER_SNAG_RECOVERY_WEIGHT)

    def test_02_update_env_command_ranges_seals_stair_mid_maneuver_leak(self):
        # Verify _update_env_command_ranges clamps stair ranges to [-0.75,+1.00] at iter 0,
        # ramps smoothly at iter 350, and opens to [-2.50,+2.50] at iter 650+, while flat stays [-2.5,+3.8]!
        cmd_obj = object.__new__(CMD.ThunderRLGymVelocityCommand)
        cmd_obj.cfg = types.SimpleNamespace(num_steps_per_iter=24, enable_stair_speed_ramp=True)
        cmd_obj._env = types.SimpleNamespace(common_step_counter=0)
        base_ranges = torch.tensor([
            [[-2.5, 3.8], [-1.0, 1.0], [-3.0, 3.0]],   # env 0: flat
            [[-2.5, 2.5], [-0.5, 0.5], [-1.4, 1.4]],   # env 1: pyramid_stairs_inv
            [[-2.5, 2.5], [-0.45, 0.45], [-1.4, 1.4]], # env 2: long_stairs_up
        ], dtype=torch.float32)

        def _fake_super_update(self_arg):
            self_arg._env_command_ranges = base_ranges.clone()

        with mock.patch.object(CMD.RLGymVelCommand, "_update_env_command_ranges", _fake_super_update),              mock.patch.object(CMD, "stairs", return_value=torch.tensor([False, True, False])),              mock.patch.object(CMD, "ramp_stairs", return_value=torch.tensor([False, False, False])),              mock.patch.object(CMD, "corridor_stairs", return_value=torch.tensor([False, False, True])):
            # Iter 0: exact 19n native [-0.75, +1.00] on stairs, untouched [-2.5, +3.8] on flat!
            cmd_obj._env.common_step_counter = 0
            cmd_obj._update_env_command_ranges()
            self.assertAlmostEqual(float(cmd_obj._env_command_ranges[0, 0, 1]), 3.8, places=4)
            self.assertAlmostEqual(float(cmd_obj._env_command_ranges[1, 0, 0]), -1.20, places=4)
            self.assertAlmostEqual(float(cmd_obj._env_command_ranges[1, 0, 1]), 1.40, places=4)
            self.assertAlmostEqual(float(cmd_obj._env_command_ranges[2, 0, 0]), -1.20, places=4)
            self.assertAlmostEqual(float(cmd_obj._env_command_ranges[2, 0, 1]), 1.40, places=4)
            # Mid-stair reversals sampled from clamped ranges NEVER leak > 1.00 m/s!
            prev = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
            m_cmd = C.sample_stair_maneuver_commands(prev, cmd_obj._env_command_ranges[1:], submix_probs=(0.0, 1.0, 0.0, 0.0))
            self.assertTrue(bool((m_cmd[:, 0] >= -1.20 - 1e-5).all()))
            self.assertTrue(bool((m_cmd[:, 0] <= 1.40 + 1e-5).all()))

            # Iter 350 (midpoint of 50..650 -> alpha=0.5): [-1.625, +1.75]
            cmd_obj._env.common_step_counter = 210 * 24
            cmd_obj._update_env_command_ranges()
            self.assertAlmostEqual(float(cmd_obj._env_command_ranges[1, 0, 0]), -1.85, places=3)
            self.assertAlmostEqual(float(cmd_obj._env_command_ranges[1, 0, 1]), 1.95, places=3)

            # Iter 650+: full [-2.50, +2.50]
            cmd_obj._env.common_step_counter = 385 * 24
            cmd_obj._update_env_command_ranges()
            self.assertAlmostEqual(float(cmd_obj._env_command_ranges[1, 0, 0]), -2.50, places=4)
            self.assertAlmostEqual(float(cmd_obj._env_command_ranges[1, 0, 1]), 2.50, places=4)

    def test_03_backward_corridor_spawn_ramps_from_zero_at_iter_0(self):
        n = 32
        poses = torch.zeros((n, 7), dtype=torch.float32)
        poses[:, 3] = 1.0

        class _Proxy:
            def __init__(self, t):
                self.torch = t

        class _Robot:
            def __init__(self):
                self.data = types.SimpleNamespace(root_pose_w=_Proxy(poses))

            def write_root_pose_to_sim_index(self, root_pose, env_ids):
                pass

        class _Scene(dict):
            pass

        sc = _Scene(robot=_Robot())
        sc.env_origins = torch.zeros((n, 3), dtype=torch.float32)
        assigned = {"long_stairs_up": torch.ones(n, dtype=torch.bool)}

        # Iter 0: 0% backward spawns
        env0 = types.SimpleNamespace(num_envs=n, device=torch.device("cpu"), scene=sc, common_step_counter=0)
        with mock.patch.object(T, "go2_reset_root_state_uniform"),              mock.patch.object(T, "get_assigned_terrain_masks", return_value=assigned),              mock.patch.object(T, "STAIRS_UP_BACKWARD_CORRIDOR_PROB", 1.0):
            T.reset_stair_aligned(env0, torch.arange(n), pose_range={}, velocity_range={})
        self.assertEqual(int(env0._thunder_corridor_backward_spawn.sum()), 0)

        # Iter 350+: 100% when prob=1.0
        env350 = types.SimpleNamespace(num_envs=n, device=torch.device("cpu"), scene=sc, common_step_counter=350 * 24)
        with mock.patch.object(T, "go2_reset_root_state_uniform"),              mock.patch.object(T, "get_assigned_terrain_masks", return_value=assigned),              mock.patch.object(T, "STAIRS_UP_BACKWARD_CORRIDOR_PROB", 1.0):
            T.reset_stair_aligned(env350, torch.arange(n), pose_range={}, velocity_range={})
        self.assertEqual(int(env350._thunder_corridor_backward_spawn.sum()), n)

    def test_04_stair_riser_snag_recovery_bonus_fwd_rev_and_wheelie_gate(self):
        # Env 0: FWD snag (FL on 17cm step, FR lifting 10cm @ vz=+0.5 m/s, upright) -> STRONG BONUS
        # Env 1: FWD snag (FL on 17cm step, FR jammed on ground at 0cm, vz=0) -> ZERO BONUS
        # Env 2: BWD snag (RL on 17cm step, RR lifting 10cm @ vz=+0.5 m/s, upright) -> EXACT SYMMETRIC BONUS
        # Env 3: FWD snag but pitching up 40 deg (wheelie!) -> ZERO BONUS
        # Env 4: FWD climbing smoothly at vx=+0.8 m/s (not stalled!) -> ZERO BONUS
        n = 5
        cmd = torch.tensor([
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [-2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ], dtype=torch.float32)
        vel = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.8, 0.0, 0.0],
        ], dtype=torch.float32)
        p40 = math.radians(40.0)
        grav = torch.tensor([
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [-math.sin(p40), 0.0, -math.cos(p40)],
            [0.0, 0.0, -1.0],
        ], dtype=torch.float32)
        # Canonical wheel order: [0:FR, 1:FL, 2:RR, 3:RL]
        wpos = torch.zeros((n, 4, 3), dtype=torch.float32)
        wvel = torch.zeros((n, 4, 3), dtype=torch.float32)
        forces = torch.zeros((n, 4, 3), dtype=torch.float32)
        # Env 0: FL=17cm grounded, RR/RL=0cm grounded, FR=10cm airborne lifting +0.5 m/s
        wpos[0, 1, 2] = 0.17; wpos[0, 0, 2] = 0.10; wvel[0, 0, 2] = 0.50; forces[0, [1, 2, 3], 2] = 150.0
        # Env 1: FL=17cm grounded, FR=0cm grounded jammed, RR/RL=0cm grounded
        wpos[1, 1, 2] = 0.17; forces[1, [0, 1, 2, 3], 2] = 150.0
        # Env 2 (BWD): RL=17cm grounded, FR/FL=0cm grounded, RR=10cm airborne lifting +0.5 m/s
        wpos[2, 3, 2] = 0.17; wpos[2, 2, 2] = 0.10; wvel[2, 2, 2] = 0.50; forces[2, [0, 1, 3], 2] = 150.0
        # Env 3 (wheelie 40 deg): same lift as env 0
        wpos[3, 1, 2] = 0.17; wpos[3, 0, 2] = 0.10; wvel[3, 0, 2] = 0.50; forces[3, [1, 2, 3], 2] = 150.0
        # Env 4 (not stalled): same lift as env 0
        wpos[4, 1, 2] = 0.17; wpos[4, 0, 2] = 0.10; wvel[4, 0, 2] = 0.50; forces[4, [1, 2, 3], 2] = 150.0

        class _Scene(dict):
            pass

        sc = _Scene(robot=types.SimpleNamespace(data=types.SimpleNamespace(
            projected_gravity_b=grav,
            root_lin_vel_b=vel,
            body_pos_w=wpos,
            body_lin_vel_w=wvel,
        )))
        sc.sensors = {"contact_forces": types.SimpleNamespace(data=types.SimpleNamespace(net_normal_forces_w=forces))}
        env = types.SimpleNamespace(
            num_envs=n,
            device=torch.device("cpu"),
            episode_length_buf=torch.full((n,), 50, dtype=torch.long),
            scene=sc,
            command_manager=types.SimpleNamespace(get_command=lambda name: cmd),
        )
        acfg = types.SimpleNamespace(name="robot", body_ids=[0, 1, 2, 3])
        scfg = types.SimpleNamespace(name="contact_forces", body_ids=[0, 1, 2, 3])
        with mock.patch.object(T, "_terrain_type_mask", return_value=torch.ones(n, dtype=torch.bool)):
            b = T.stair_riser_snag_recovery_bonus(env, acfg, scfg)
        self.assertGreater(float(b[0]), 0.65)
        self.assertAlmostEqual(float(b[1]), 0.0, places=5)
        self.assertAlmostEqual(float(b[2]), float(b[0]), places=5)
        self.assertAlmostEqual(float(b[3]), 0.0, places=5)
        self.assertAlmostEqual(float(b[4]), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
