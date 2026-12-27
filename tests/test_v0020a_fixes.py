"""Unit tests for v0.0.20a architectural fixes."""
from __future__ import annotations

import math
import types
import unittest
from unittest import mock

import torch

from thunder_lab3.tasks.thunder import config as C
from thunder_lab3.tasks.thunder.dynamic_sampler import (
    apply_static_terrain_shares,
    clamp_and_normalize_terrain_shares,
)
from thunder_lab3.tasks.thunder.mdp import terms as T


def _dummy_asset_cfg(joint_ids=(0, 1, 2, 3), body_ids=(0, 1, 2, 3), name="robot"):
    return types.SimpleNamespace(name=name, joint_ids=list(joint_ids), body_ids=list(body_ids))


def _dummy_sensor_cfg(body_ids=(0, 1, 2, 3), name="contact_forces"):
    return types.SimpleNamespace(name=name, body_ids=list(body_ids))


class TestV0020aFixes(unittest.TestCase):
    def test_01_config_version_and_zero_gap_share(self):
        self.assertEqual(C.VERSION, "0.0.20f")
        self.assertEqual(C.STATIC_TERRAIN_ENV_MULTIPLIERS["mountain_platform_gap"], 0.0)
        self.assertEqual(C.WARMSTART_SLOPE_HIGH_LEVEL_RANGE, (6, 9))
        self.assertGreaterEqual(C.WARMSTART_SLOPE_HIGH_LEVEL_FRACTION, 0.60)
        self.assertGreaterEqual(C.SLOPE_PARKING_PROB, 0.28)
        self.assertGreaterEqual(C.YAW_STALL_FLAT_PURE_WHEEL_DIFF_MIN_RAD_S, 4.5)

        shares = clamp_and_normalize_terrain_shares(
            C.STATIC_TERRAIN_ENV_MULTIPLIERS,
            C.FRESH_TERRAIN_COL_COUNTS,
            max_mult=3.5,
            allow_zero=True,
        )
        self.assertEqual(shares["mountain_platform_gap"], 0.0)
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=6)
        self.assertGreater(shares["flat"], 0.20)
        self.assertGreater(shares["hf_pyramid_slope"], 0.05)
        self.assertGreater(shares["pyramid_stairs_inv"], 0.11)

    def test_02_apply_static_terrain_shares_evacuates_gap_column(self):
        names = list(C.FRESH_TERRAIN_COL_COUNTS.keys())
        col_types = []
        for idx, n in enumerate(names):
            col_types.extend([idx] * C.FRESH_TERRAIN_COL_COUNTS[n])
        num_cols = len(col_types)
        gap_col = [c for c, tid in enumerate(col_types) if names[tid] == "mountain_platform_gap"][0]

        n_envs = 64
        t_types = torch.arange(n_envs, dtype=torch.long) % num_cols
        t_lvls = torch.zeros(n_envs, dtype=torch.long)
        t_origins = torch.zeros((10, num_cols, 3), dtype=torch.float32)
        e_origins = torch.zeros((n_envs, 3), dtype=torch.float32)
        lookup = types.SimpleNamespace(names=names, column_types=torch.tensor(col_types, dtype=torch.long))
        terrain = types.SimpleNamespace(
            cfg=types.SimpleNamespace(
                fixed_level=None,
                terrain_generator=types.SimpleNamespace(sub_terrains={n: object() for n in names}),
            ),
            _position_lookup=lookup,
            terrain_types=t_types,
            terrain_levels=t_lvls,
            terrain_origins=t_origins,
            env_origins=e_origins,
        )
        reset_called = []
        env = types.SimpleNamespace(
            device=torch.device("cpu"),
            scene=types.SimpleNamespace(terrain=terrain),
            _reset_idx=lambda ids: reset_called.append(ids.clone()),
        )
        self.assertTrue(apply_static_terrain_shares(env, C.STATIC_TERRAIN_ENV_MULTIPLIERS))
        self.assertEqual(env._thunder_dynamic_terrain_shares["mountain_platform_gap"], 0.0)
        self.assertEqual(float(env._thunder_dynamic_col_probs[gap_col]), 0.0)
        self.assertFalse(bool((terrain.terrain_types == gap_col).any()))
        self.assertEqual(len(reset_called), 1)

    def test_03_track_lin_vel_caps_stairs_up_symmetrically_leaves_flat_uncapped(self):
        cmd = torch.tensor([
            [3.8, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [-2.5, 0.0, 0.0],
        ], dtype=torch.float32)
        cap_l5 = C.STAIRS_UP_TRACK_CAP_LOW_MPS + 0.2 * (C.STAIRS_UP_TRACK_CAP_HIGH_MPS - C.STAIRS_UP_TRACK_CAP_LOW_MPS)
        cap_l9 = C.STAIRS_UP_TRACK_CAP_HIGH_MPS
        act = torch.tensor([
            [3.8, 0.0, 0.0],
            [cap_l5, 0.0, 0.0],
            [cap_l9, 0.0, 0.0],
            [-cap_l9, 0.0, 0.0],
        ], dtype=torch.float32)

        class _Scene(dict):
            pass

        sc = _Scene(robot=types.SimpleNamespace(data=types.SimpleNamespace(root_lin_vel_b=act)))
        sc.terrain = types.SimpleNamespace(terrain_levels=torch.tensor([9, 5, 9, 9], dtype=torch.long))
        env = types.SimpleNamespace(
            num_envs=4,
            device=torch.device("cpu"),
            scene=sc,
            command_manager=types.SimpleNamespace(get_command=lambda name: cmd),
        )

        def _fake_mask(e, names):
            if any(n in T.STAIRS_UP_TERRAINS for n in names):
                return torch.tensor([False, True, True, True])
            return torch.tensor([True, False, False, False])

        with mock.patch.object(T, "_terrain_type_mask", side_effect=_fake_mask):
            rew = T.track_lin_vel_xy_dual_exp(env, stairs_up_scale=1.0, flat_brake_power_cap_w=0.0)
        for i in range(4):
            self.assertAlmostEqual(float(rew[i]), 1.0, places=5)

    def test_04_stairs_up_wheelie_guard_symmetric_fwd_and_back(self):
        th34 = math.radians(34.0)
        th24 = math.radians(24.0)
        th46 = math.radians(46.0)
        grav = torch.tensor([
            [-math.sin(th46), 0.0, -math.cos(th46)],
            [-math.sin(th24), 0.0, -math.cos(th24)],
            [-math.sin(th34), 0.0, -math.cos(th34)],
            [+math.sin(th34), 0.0, -math.cos(th34)],
            [-math.sin(th46), 0.0, -math.cos(th46)],
        ], dtype=torch.float32)
        ang_vel = torch.tensor([
            [0.0, -2.0, 0.0],
            [0.0, -0.2, 0.0],
            [0.0, -2.0, 0.0],
            [0.0, +2.0, 0.0],
            [0.0, 0.0, 0.0],
        ], dtype=torch.float32)
        tau = torch.tensor([
            [0.0, 0.0, 0.0, 0.0],
            [3.0, -3.0, 3.0, -3.0],
            [0.0, 0.0, +10.0, -10.0],
            [-10.0, +10.0, 0.0, 0.0],
            [2.0, -2.0, 2.0, -2.0],
        ], dtype=torch.float32)
        forces = torch.zeros((5, 4, 3), dtype=torch.float32)
        forces[:, :, 2] = 150.0
        forces[2, 0:2, 2] = 0.0
        forces[3, 2:4, 2] = 0.0

        cmd = torch.tensor([
            [2.0, 0.0, 0.0],
            [1.2, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [-2.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
        ], dtype=torch.float32)

        class _Scene(dict):
            pass

        sc = _Scene(robot=types.SimpleNamespace(data=types.SimpleNamespace(
            projected_gravity_b=grav, root_ang_vel_b=ang_vel, applied_torque=tau
        )))
        sc.sensors = {"contact_forces": types.SimpleNamespace(data=types.SimpleNamespace(net_normal_forces_w=forces))}
        env = types.SimpleNamespace(
            num_envs=5,
            device=torch.device("cpu"),
            scene=sc,
            command_manager=types.SimpleNamespace(get_command=lambda name: cmd),
        )
        with mock.patch.object(T, "_terrain_type_mask", return_value=torch.tensor([False, True, True, True, True])):
            cost = T.stairs_up_wheelie_guard_l2(env, _dummy_asset_cfg(), _dummy_sensor_cfg())

        self.assertEqual(float(cost[0]), 0.0)
        self.assertEqual(float(cost[1]), 0.0)
        self.assertGreater(float(cost[2]), 1.5)
        self.assertAlmostEqual(float(cost[2]), float(cost[3]), places=5)
        self.assertGreater(float(cost[4]), 0.5)

    def test_05_terrain_aware_wheel_torques_exempts_slope_parking(self):
        tau = torch.full((4, 4), 5.5, dtype=torch.float32)
        cmd = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ], dtype=torch.float32)

        class _Scene(dict):
            pass

        sc = _Scene(robot=types.SimpleNamespace(data=types.SimpleNamespace(applied_torque=tau)))
        env = types.SimpleNamespace(
            num_envs=4,
            device=torch.device("cpu"),
            scene=sc,
            command_manager=types.SimpleNamespace(get_command=lambda name: cmd),
        )
        with mock.patch.object(T, "_terrain_type_mask", return_value=torch.tensor([False, True, True, True])):
            cost = T.terrain_aware_wheel_torques_l2(env, _dummy_asset_cfg())
        expected = 4.0 * 5.5 * 5.5
        self.assertAlmostEqual(float(cost[0]), expected, places=4)
        self.assertEqual(float(cost[1]), 0.0)
        self.assertAlmostEqual(float(cost[2]), expected, places=4)
        self.assertEqual(float(cost[3]), 0.0)

    def test_06_low_yaw_stall_wheel_diff_bootstrap_and_zero_when_tracked(self):
        cmd = torch.tensor([[0.0, 0.0, 0.30], [0.0, 0.0, 0.30]], dtype=torch.float32)
        ang_vel = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.25]], dtype=torch.float32)
        grav = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=torch.float32)
        raw_w = torch.zeros((2, 4), dtype=torch.float32)

        class _Scene(dict):
            pass

        sc = _Scene(robot=types.SimpleNamespace(data=types.SimpleNamespace(
            root_ang_vel_b=ang_vel, projected_gravity_b=grav
        )))
        w_term = types.SimpleNamespace(raw_actions=raw_w, _scale=5.0)
        env = types.SimpleNamespace(
            num_envs=2,
            device=torch.device("cpu"),
            episode_length_buf=torch.tensor([50, 50], dtype=torch.long),
            scene=sc,
            command_manager=types.SimpleNamespace(
                get_command=lambda name: cmd,
                get_term=lambda name: types.SimpleNamespace(transient_timer=torch.zeros(2)),
            ),
            action_manager=types.SimpleNamespace(get_term=lambda name: w_term),
        )
        with mock.patch.object(T, "_terrain_type_mask", side_effect=lambda e, names: torch.tensor(["flat" in names, "flat" in names])):
            cost_zero_w = T.yaw_stall_penalty_l2(env)
            w_term.raw_actions = torch.tensor([[1.1, 1.1, 1.1, 1.1], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
            cost_high_w = T.yaw_stall_penalty_l2(env)

        self.assertGreater(float(cost_zero_w[0]), float(cost_high_w[0]) + 1.5)
        self.assertEqual(float(cost_zero_w[1]), 0.0)

    def test_07_omni_gait_reference_active_below_0p40_rad_s(self):
        phi = torch.tensor([0.25, 0.25], dtype=torch.float32)
        vy = torch.zeros(2)
        wz = torch.tensor([0.20, 0.30], dtype=torch.float32)
        _, _, _, _, freq, _ = C.compute_omni_gait_reference(phi, vy, wz)
        self.assertGreater(float(freq[1]), float(freq[0]))

    def test_08_backward_corridor_spawn_and_env_cfg_wiring(self):
        from thunder_lab3.tasks.thunder import env_cfg as E
        rc = E.FreshRewardsCfg()
        self.assertIs(rc.wheel_torques_l2.func, T.terrain_aware_wheel_torques_l2)
        self.assertIs(rc.stairs_up_wheelie_guard_l2.func, T.stairs_up_wheelie_guard_l2)
        self.assertEqual(rc.stairs_up_wheelie_guard_l2.weight, C.STAIRS_UP_WHEELIE_GUARD_WEIGHT)
        self.assertEqual(rc.track_lin_vel_xy_exp.params["stairs_up_cap_low_mps"], C.STAIRS_UP_TRACK_CAP_LOW_MPS)
        self.assertEqual(rc.track_lin_vel_xy_exp.params["stairs_up_cap_high_mps"], C.STAIRS_UP_TRACK_CAP_HIGH_MPS)
        self.assertEqual(rc.yaw_stall_penalty_l2.params["flat_pure_wheel_diff_min"], C.YAW_STALL_FLAT_PURE_WHEEL_DIFF_MIN_RAD_S)

    def test_09_backward_corridor_spawn_flag_and_yaw_pi(self):
        # Verify reset_stair_aligned sets yaw=pi & _thunder_corridor_backward_spawn=True on long_stairs_up when prob=1.0
        n = 4
        poses = torch.zeros((n, 7), dtype=torch.float32)
        poses[:, 3] = 1.0  # identity quat (w, x, y, z)
        written = {}

        class _Proxy:
            def __init__(self, t):
                self.torch = t

        class _Robot:
            def __init__(self):
                self.data = types.SimpleNamespace(root_pose_w=_Proxy(poses))

            def write_root_pose_to_sim_index(self, root_pose, env_ids):
                written["ids"] = env_ids.clone()
                written["pose"] = root_pose.clone()

        class _Scene(dict):
            pass

        sc = _Scene(robot=_Robot())
        sc.env_origins = torch.zeros((n, 3), dtype=torch.float32)
        env = types.SimpleNamespace(num_envs=n, device=torch.device("cpu"), scene=sc)
        assigned = {
            "long_stairs_up": torch.tensor([True, True, False, False]),
            "wide_stairs_down": torch.tensor([False, False, True, False]),
            "flat": torch.tensor([False, False, False, True]),
        }
        with mock.patch.object(T, "go2_reset_root_state_uniform"),              mock.patch.object(T, "get_assigned_terrain_masks", return_value=assigned),              mock.patch.object(T, "STAIRS_UP_BACKWARD_CORRIDOR_PROB", 1.0):
            T.reset_stair_aligned(
                env, torch.arange(n), pose_range={}, velocity_range={},
                oblique_prob=0.0, oblique_max_rad=0.0,
            )
        self.assertTrue(bool(env._thunder_corridor_backward_spawn[0]))
        self.assertTrue(bool(env._thunder_corridor_backward_spawn[1]))
        self.assertFalse(bool(env._thunder_corridor_backward_spawn[2]))
        self.assertFalse(bool(env._thunder_corridor_backward_spawn[3]))
        # Check yaw of env 0/1 is +-pi and env 2 (wide_stairs_down) is 0
        _, _, yaws = T.euler_xyz_from_quat(written["pose"][:, 3:7])
        self.assertAlmostEqual(abs(float(yaws[0])), math.pi, places=4)
        self.assertAlmostEqual(abs(float(yaws[1])), math.pi, places=4)
        self.assertAlmostEqual(abs(float(yaws[2])), 0.0, places=4)


if __name__ == "__main__":
    unittest.main()
