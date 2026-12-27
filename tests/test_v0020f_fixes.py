"""Unit tests for v0.0.20f backward-corridor (bw_corr / yaw=pi) body-vs-world frame sign fixes."""
from __future__ import annotations

import math
import types
import unittest
from unittest import mock

import torch
from isaaclab.utils.math import quat_from_euler_xyz

from thunder_lab3.tasks.thunder import commands as CMD
from thunder_lab3.tasks.thunder import config as C


class _Proxy:
    def __init__(self, t: torch.Tensor):
        self.torch = t


def _make_cmd_obj(n: int, pos_w: torch.Tensor, yaws: torch.Tensor, bw_flag: torch.Tensor, ep_len: torch.Tensor):
    obj = object.__new__(CMD.ThunderRLGymVelocityCommand)
    obj.cfg = types.SimpleNamespace(
        resampling_time=10.0,
        stair_resampling_time=10.0,
        num_steps_per_iter=24,
        enable_aggressive_bursts=True,
        aggressive_burst_prob=0.0,
        aggressive_burst_min_speed_iter=0.0,
        enable_stair_speed_ramp=False,
        command_clip_rules=None,
        stair_mid_stop_prob=0.0,
        stair_maneuver_prob=0.0,
        stair_slow_creep_prob=0.0,
        stair_lateral_diagonal_prob=0.0,
        stair_straight_cmd_prob=0.0,
        flat_low_speed_band_prob=0.0,
        flat_omni_band_prob=0.0,
        flat_pure_yaw_band_prob=0.0,
        flat_sprint_band_prob=0.0,
        flat_arc_turn_band_prob=0.0,
        standstill_to_yaw_snap_prob=0.0,
        standstill_to_sprint_snap_prob=0.0,
        standstill_to_strafe_snap_prob=0.0,
        standstill_to_arc_snap_prob=0.0,
    )
    quats = quat_from_euler_xyz(torch.zeros(n), torch.zeros(n), yaws)
    obj.robot = types.SimpleNamespace(
        data=types.SimpleNamespace(
            root_pos_w=_Proxy(pos_w),
            root_quat_w=_Proxy(quats),
            root_lin_vel_b=_Proxy(torch.zeros(n, 3)),
        )
    )
    obj._env = types.SimpleNamespace(
        num_envs=n,
        device=torch.device("cpu"),
        step_dt=0.02,
        common_step_counter=1000,
        episode_length_buf=ep_len,
        scene=types.SimpleNamespace(env_origins=torch.zeros(n, 3)),
        _thunder_corridor_backward_spawn=bw_flag,
    )
    obj.velocity_command_b = torch.zeros(n, 3)
    obj._requested_velocity_command_b = torch.zeros(n, 3)
    obj.commands_xy_accumulation = torch.zeros(n, 2)
    obj.time_left = torch.full((n,), 10.0)
    obj.transient_timer = torch.zeros(n)
    obj._prev_command_b = torch.zeros(n, 3)
    obj.had_stair_maneuver = torch.zeros(n, dtype=torch.bool)
    obj.pending_stair_maneuver = torch.zeros(n, dtype=torch.bool)
    obj.had_slope_park = torch.zeros(n, dtype=torch.bool)
    obj.pending_slope_park = torch.zeros(n, dtype=torch.bool)
    obj._env_command_ranges = torch.tensor([[[-2.5, 2.5], [-0.45, 0.45], [-1.4, 1.4]]] * n, dtype=torch.float32)
    obj.accumulate = lambda ids: None
    obj._update_command_range_curriculum = lambda: None
    obj._update_env_command_ranges = lambda: None
    obj.is_standing_env = torch.zeros(n, dtype=torch.bool)
    obj.max_lin_vel = 3.8
    return obj


class TestV0020fFixes(unittest.TestCase):
    def test_01_version_and_cos_yaw_sign_helper(self):
        self.assertEqual(C.VERSION, "0.0.20f")
        n = 4
        yaws = torch.tensor([0.0, math.pi, -math.pi, 0.2])
        bw = torch.tensor([False, True, True, False])
        obj = _make_cmd_obj(n, torch.zeros(n, 3), yaws, bw, torch.full((n,), 100, dtype=torch.long))
        sgn = obj._corridor_cos_yaw_sign(torch.arange(n), bw)
        self.assertEqual(sgn.tolist(), [1.0, -1.0, -1.0, 1.0])

    def test_02_lateral_near_side_guard_steers_inward_in_world_frame_for_fwd_and_bw_corr(self):
        # 4 corridor envs near side cheeks (|rel_y| = 1.2 > 0.85):
        # 0: fwd (yaw=0),  y=+1.2 -> inward is world -Y -> body vy MUST be < 0
        # 1: fwd (yaw=0),  y=-1.2 -> inward is world +Y -> body vy MUST be > 0
        # 2: bwd (yaw=pi), y=+1.2 -> inward is world -Y -> body +Y points world -Y -> body vy MUST be > 0!
        # 3: bwd (yaw=pi), y=-1.2 -> inward is world +Y -> body +Y points world -Y -> body vy MUST be < 0!
        n = 4
        pos = torch.tensor([
            [2.5,  1.2, 0.0],
            [2.5, -1.2, 0.0],
            [2.5,  1.2, 0.0],
            [2.5, -1.2, 0.0],
        ], dtype=torch.float32)
        yaws = torch.tensor([0.0, 0.0, math.pi, math.pi])
        bw = torch.tensor([False, False, True, True])
        ep = torch.full((n,), 120, dtype=torch.long)
        obj = _make_cmd_obj(n, pos, yaws, bw, ep)
        obj.cfg.stair_lateral_diagonal_prob = 1.0

        def _fake_super_resample(self_arg, env_ids):
            self_arg.velocity_command_b[env_ids, 0] = 0.6
            self_arg._requested_velocity_command_b[env_ids, 0] = 0.6

        with mock.patch.object(CMD.RLGymVelCommand, "_resample", _fake_super_resample),              mock.patch.object(CMD, "corridor_stairs", return_value=torch.ones(n, dtype=torch.bool)),              mock.patch.object(CMD, "stairs", return_value=torch.zeros(n, dtype=torch.bool)),              mock.patch.object(CMD, "ramp_stairs", return_value=torch.zeros(n, dtype=torch.bool)),              mock.patch.object(CMD, "_terrain_type_mask", return_value=torch.zeros(n, dtype=torch.bool)):
            obj._resample(torch.arange(n))

        vy = obj.velocity_command_b[:, 1]
        # Compute world-frame Y velocity = sin(yaw)*vx + cos(yaw)*vy -> MUST strictly oppose sign(y) (move inward!)
        world_vy = torch.sin(yaws) * obj.velocity_command_b[:, 0] + torch.cos(yaws) * vy
        self.assertLess(float(vy[0]), -0.20)
        self.assertGreater(float(vy[1]), 0.20)
        self.assertGreater(float(vy[2]), 0.20)
        self.assertLess(float(vy[3]), -0.20)
        self.assertTrue(bool(((world_vy * pos[:, 1]) < -0.20).all()), f"world_vy={world_vy.tolist()} y={pos[:,1].tolist()}")

    def test_03_unsafe_spot_yaw_creep_fallback_climbs_uphill_for_both_fwd_and_bw_corr(self):
        # 2 corridor envs near rear pad (rel_x=0.5 -> corridor_safe_spot_yaw=False):
        # 0: fwd (yaw=0)  -> c_creep MUST set vx = +0.20 (world +X uphill!)
        # 1: bwd (yaw=pi) -> c_creep MUST set vx = -0.20 (world +X uphill, NOT +0.20 into rear pit wall!)
        n = 2
        pos = torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=torch.float32)
        yaws = torch.tensor([0.0, math.pi])
        bw = torch.tensor([False, True])
        ep = torch.full((n,), 120, dtype=torch.long)
        obj = _make_cmd_obj(n, pos, yaws, bw, ep)
        obj.cfg.stair_maneuver_prob = 1.0

        def _fake_super_resample(self_arg, env_ids):
            self_arg.velocity_command_b[env_ids, 0] = 0.6
            self_arg._requested_velocity_command_b[env_ids, 0] = 0.6

        # Force spot_yaw command from sample_stair_maneuver_commands and force rand < 0.5 -> c_creep = True
        fake_spot = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
        with mock.patch.object(CMD.RLGymVelCommand, "_resample", _fake_super_resample),              mock.patch.object(CMD, "sample_stair_maneuver_commands", return_value=fake_spot.clone()),              mock.patch.object(CMD, "corridor_stairs", return_value=torch.ones(n, dtype=torch.bool)),              mock.patch.object(CMD, "stairs", return_value=torch.zeros(n, dtype=torch.bool)),              mock.patch.object(CMD, "ramp_stairs", return_value=torch.zeros(n, dtype=torch.bool)),              mock.patch.object(CMD, "_terrain_type_mask", return_value=torch.zeros(n, dtype=torch.bool)),              mock.patch.object(torch, "rand", side_effect=lambda *a, **kw: torch.full(a[0] if isinstance(a[0], tuple) else (a[0],), 0.1, device=kw.get("device", "cpu"))):
            obj._resample(torch.arange(n))

        vx = obj.velocity_command_b[:, 0]
        world_vx = torch.cos(yaws) * vx
        self.assertAlmostEqual(float(vx[0]), 0.20, places=4)
        self.assertAlmostEqual(float(vx[1]), -0.20, places=4)
        self.assertTrue(bool((world_vx > 0.15).all()))

    def test_04_corr_curve_edge_inward_yaw_respects_reversal_direction(self):
        # 2 corridor envs at y=+1.3 (>1.1), yaw=pi (bwd):
        # 0: climbing uphill (vx=-0.8 -> world_vx=+0.8 > 0) -> inward yaw toward -Y_world is wz < 0
        # 1: reversing downhill (vx=+0.6 -> world_vx=-0.6 < 0) -> inward yaw toward -Y_world is wz > 0!
        n = 2
        pos = torch.tensor([[2.5, 1.3, 0.0], [2.5, 1.3, 0.0]], dtype=torch.float32)
        yaws = torch.tensor([math.pi, math.pi])
        bw = torch.tensor([True, True])
        ep = torch.full((n,), 120, dtype=torch.long)
        obj = _make_cmd_obj(n, pos, yaws, bw, ep)
        obj.cfg.stair_maneuver_prob = 1.0

        def _fake_super_resample(self_arg, env_ids):
            self_arg.velocity_command_b[env_ids, 0] = -0.8
            self_arg._requested_velocity_command_b[env_ids, 0] = -0.8

        fake_curve = torch.tensor([[-0.8, 0.0, 0.7], [0.6, 0.0, -0.7]], dtype=torch.float32)
        with mock.patch.object(CMD.RLGymVelCommand, "_resample", _fake_super_resample),              mock.patch.object(CMD, "sample_stair_maneuver_commands", return_value=fake_curve.clone()),              mock.patch.object(CMD, "corridor_stairs", return_value=torch.ones(n, dtype=torch.bool)),              mock.patch.object(CMD, "stairs", return_value=torch.zeros(n, dtype=torch.bool)),              mock.patch.object(CMD, "ramp_stairs", return_value=torch.zeros(n, dtype=torch.bool)),              mock.patch.object(CMD, "_terrain_type_mask", return_value=torch.zeros(n, dtype=torch.bool)):
            obj._resample(torch.arange(n))

        wz = obj.velocity_command_b[:, 2]
        self.assertLess(float(wz[0]), -0.5)
        self.assertGreater(float(wz[1]), 0.5)


if __name__ == "__main__":
    unittest.main()
