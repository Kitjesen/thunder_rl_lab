"""Unit tests for Thunder Locomotion v0.0.6 ceramic-tile stair & braking Sim2Real fixes.

Run offline without Isaac Lab / Newton:
    PYTHONPATH=source python -m unittest tests.test_ceramic_tile_v006 -v
"""
from __future__ import annotations

import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from thunder_lab3.tasks.thunder.config import (
    AIRBORNE_WHEEL_SPIN_L2_WEIGHT,
    AIRBORNE_WHEEL_SPIN_MARGIN_MPS,
    BRAKING_PITCH_ROLL_RATE_L2_WEIGHT,
    CERAMIC_TILE_FRICTION_PROB,
    CERAMIC_TILE_FRICTION_RANGE,
    DEFAULT_ROBOT_FRICTION,
    ENTROPY_ANNEAL_END_LOCAL_ITER,
    ENTROPY_ANNEAL_START_LOCAL_ITER,
    FRESH_ACTION_RATE_L2_WEIGHT,
    FRESH_ACTION_SMOOTHNESS_L2_WEIGHT,
    FRESH_HIP_DEADBAND_RAD,
    FRESH_JOINT_NEG_POWER_SCALE,
    FRESH_JOINT_POWER_WEIGHT,
    FRESH_OBSTACLE_TROT_WEIGHT,
    FRESH_PURE_YAW_ALLOW_AIR_WHEELS,
    FRESH_PURE_YAW_LEG_VEL_SCALE,
    FRESH_PURE_YAW_POSTURE_SCALE,
    FRESH_SMOOTH_SYMMETRY_PURE_YAW_DIAG_SCALE,
    FRESH_SMOOTH_SYMMETRY_PURE_YAW_FLOOR,
    FRESH_STAIRS_DOWN_POSTURE_SCALE,
    FRESH_STAIRS_DOWN_WHEEL_AIR_SCALE,
    FRESH_TOUCHDOWN_STAIRS_DOWN_SCALE,
    FRESH_TOUCHDOWN_VEL_WEIGHT,
    FRESH_TRACK_YAW_STD,
    FRESH_TRACK_YAW_WIDE_MIN_CMD_RAD_S,
    FRESH_TRACK_YAW_WIDE_STD,
    FRESH_TRACK_YAW_WIDE_WEIGHT,
    HIP_TORQUE_DEADBAND_NM,
    HIP_TORQUE_DEADBAND_WEIGHT,
    LEG_TORQUE_BARRIER_NM,
    LEG_TORQUE_BARRIER_SCALE_NM,
    LEG_TORQUE_BARRIER_WEIGHT,
    MOTOR_STRENGTH_EFFORT_SCALE_RANGE,
    NORMAL_FLOOR_FRICTION_RANGE,
    PER_SHAPE_FRICTION_JITTER_RANGE,
    PURE_YAW_SPIN_MAX_RAD_S,
    PURE_YAW_SPIN_MIN_RAD_S,
    PURE_YAW_SPIN_PROB,
    PURE_YAW_TARGET_AIR_TIME_S,
    PURE_YAW_TARGET_LIFT_M,
    PURE_YAW_TROT_RHYTHM_WEIGHT,
    REGEN_BUS_POWER_THRESHOLD_W,
    REGEN_JOINT_POWER_THRESHOLD_W,
    REGEN_POWER_BARRIER_WEIGHT,
    STAIR_COMMAND_RANGES,
    STAIR_MID_STOP_PROB,
    STAIR_OBLIQUE_SPAWN_PROB,
    STAIR_RISER_IMPACT_MAX_PENALTY,
    STAIR_RISER_IMPACT_SCALE_N,
    STAIR_RISER_IMPACT_THRESHOLD_N,
    STAIR_RISER_IMPACT_WEIGHT,
    STAIR_STALL_MIN_CMD_MPS,
    STAIR_STALL_PENALTY_WEIGHT,
    STAIR_STALL_PROGRESS_RATIO,
    STAIR_STALL_TARGET_PROGRESS_RATIO,
    STAIR_STRAIGHT_CMD_PROB,
    STAIR_STRAIGHT_COURSE_WEIGHT,
    STAIR_STRAIGHT_MAX_PENALTY,
    STAIR_STRAIGHT_ROLL_DEADBAND,
    STAIR_STRAIGHT_YAW_DEADBAND_RAD,
    STAIRS_DOWN_IMPACT_SCALE_N,
    STAIRS_DOWN_IMPACT_THRESHOLD_N,
    STAIRS_DOWN_MAX_VZ_MPS,
    STAIRS_DOWN_SOFT_DESCENT_MAX_PENALTY,
    STAIRS_DOWN_SOFT_DESCENT_WEIGHT,
    STANDSTILL_TO_YAW_SNAP_MAX_RAD_S,
    STANDSTILL_TO_YAW_SNAP_MIN_RAD_S,
    STANDSTILL_TO_YAW_SNAP_PROB,
    TERRAIN_BASE_FRICTION,
    TERRAIN_SCHEMA,
    THUNDER_WHEEL_RADIUS_M,
    VERSION,
    WARMSTART_STAIR_HIGH_LEVEL_FRACTION,
    WARMSTART_STAIR_HIGH_LEVEL_RANGE,
    WHEEL_ACTION_RATE_L2_WEIGHT,
    WHEEL_SLIP_DEADBAND_MPS,
    WHEEL_SLIP_L2_WEIGHT,
    YAW_STALL_MAX_LIN_CMD_MPS,
    YAW_STALL_MIN_CMD_RAD_S,
    YAW_STALL_PENALTY_WEIGHT,
    YAW_STALL_TARGET_PROGRESS_RATIO,
    compute_terrain_level_updates,
    sample_ceramic_tile_floor_friction,
)

try:
    import isaaclab  # noqa: F401
    import isaaclab_newton  # noqa: F401
    import go2_rl_lab.tasks  # noqa: F401
    HAS_ISAACLAB = True
except ImportError:
    HAS_ISAACLAB = False


class CeramicTileV006OfflineTests(unittest.TestCase):
    def test_v006_constants_target_ceramic_tile_and_bidirectional_stairs(self):
        self.assertEqual(VERSION, "0.0.12b")
        self.assertEqual(TERRAIN_SCHEMA, "thunder_locomotion_v0_0_12b")
        self.assertEqual(TERRAIN_BASE_FRICTION, 0.01)
        self.assertEqual(DEFAULT_ROBOT_FRICTION, 0.85)
        self.assertEqual(CERAMIC_TILE_FRICTION_RANGE, (0.35, 0.65))
        self.assertEqual(CERAMIC_TILE_FRICTION_PROB, 0.0)
        self.assertEqual(NORMAL_FLOOR_FRICTION_RANGE, (0.70, 1.60))
        self.assertEqual(PER_SHAPE_FRICTION_JITTER_RANGE, (0.95, 1.05))
        self.assertEqual(MOTOR_STRENGTH_EFFORT_SCALE_RANGE, (0.70, 1.10))
        self.assertEqual(STAIR_COMMAND_RANGES["lin_vel_x"], (-0.75, 1.0))
        self.assertEqual(STAIR_OBLIQUE_SPAWN_PROB, 0.15)
        self.assertEqual(STAIR_MID_STOP_PROB, 0.12)
        self.assertEqual(STAIR_STALL_PROGRESS_RATIO, 0.50)
        self.assertEqual(STAIR_STALL_PENALTY_WEIGHT, -2.5)
        self.assertEqual(STAIR_STALL_MIN_CMD_MPS, 0.25)
        self.assertEqual(STAIR_STALL_TARGET_PROGRESS_RATIO, 0.50)
        self.assertEqual(PURE_YAW_SPIN_PROB, 0.35)
        self.assertEqual(PURE_YAW_SPIN_MIN_RAD_S, 0.25)
        self.assertEqual(PURE_YAW_SPIN_MAX_RAD_S, 2.2)
        self.assertEqual(STANDSTILL_TO_YAW_SNAP_PROB, 0.50)
        self.assertEqual(STANDSTILL_TO_YAW_SNAP_MIN_RAD_S, 1.0)
        self.assertEqual(STANDSTILL_TO_YAW_SNAP_MAX_RAD_S, 2.2)
        self.assertEqual(YAW_STALL_PENALTY_WEIGHT, -1.5)
        self.assertEqual(YAW_STALL_MIN_CMD_RAD_S, 0.25)
        self.assertEqual(YAW_STALL_MAX_LIN_CMD_MPS, 0.25)
        self.assertEqual(YAW_STALL_TARGET_PROGRESS_RATIO, 0.45)
        self.assertEqual(FRESH_TRACK_YAW_STD, 0.35)
        self.assertEqual(FRESH_TRACK_YAW_WIDE_STD, 1.60)
        self.assertEqual(FRESH_TRACK_YAW_WIDE_WEIGHT, 0.30)
        self.assertEqual(WARMSTART_STAIR_HIGH_LEVEL_FRACTION, 0.75)
        self.assertEqual(WARMSTART_STAIR_HIGH_LEVEL_RANGE, (7, 9))
        self.assertEqual(ENTROPY_ANNEAL_START_LOCAL_ITER, 200)
        self.assertEqual(ENTROPY_ANNEAL_END_LOCAL_ITER, 1200)
        self.assertEqual(WHEEL_SLIP_L2_WEIGHT, -0.12)
        self.assertEqual(WHEEL_SLIP_DEADBAND_MPS, 0.25)
        self.assertEqual(AIRBORNE_WHEEL_SPIN_L2_WEIGHT, -0.05)
        self.assertEqual(AIRBORNE_WHEEL_SPIN_MARGIN_MPS, 0.45)
        self.assertEqual(HIP_TORQUE_DEADBAND_NM, 10.0)
        self.assertEqual(HIP_TORQUE_DEADBAND_WEIGHT, -3.0e-4)
        self.assertEqual(FRESH_JOINT_POWER_WEIGHT, -5.0e-5)
        self.assertEqual(FRESH_JOINT_NEG_POWER_SCALE, 1.5)
        self.assertEqual(LEG_TORQUE_BARRIER_NM, 85.0)
        self.assertEqual(LEG_TORQUE_BARRIER_WEIGHT, -0.15)
        self.assertEqual(FRESH_ACTION_RATE_L2_WEIGHT, -0.010)
        self.assertEqual(FRESH_ACTION_SMOOTHNESS_L2_WEIGHT, -0.018)
        self.assertEqual(WHEEL_ACTION_RATE_L2_WEIGHT, -0.005)
        self.assertEqual(FRESH_STAIRS_DOWN_POSTURE_SCALE, 1.0)
        self.assertEqual(FRESH_STAIRS_DOWN_WHEEL_AIR_SCALE, 0.30)
        self.assertEqual(FRESH_TOUCHDOWN_VEL_WEIGHT, -1.2)
        self.assertEqual(FRESH_TOUCHDOWN_STAIRS_DOWN_SCALE, 2.5)
        self.assertEqual(STAIRS_DOWN_SOFT_DESCENT_WEIGHT, -3.0)
        self.assertEqual(STAIRS_DOWN_IMPACT_THRESHOLD_N, 650.0)
        self.assertEqual(STAIRS_DOWN_IMPACT_SCALE_N, 350.0)
        self.assertEqual(STAIRS_DOWN_MAX_VZ_MPS, 0.55)
        self.assertEqual(STAIRS_DOWN_SOFT_DESCENT_MAX_PENALTY, 12.0)
        self.assertEqual(FRESH_SMOOTH_SYMMETRY_PURE_YAW_FLOOR, 0.0)
        self.assertEqual(FRESH_SMOOTH_SYMMETRY_PURE_YAW_DIAG_SCALE, 2.0)
        self.assertEqual(FRESH_TRACK_YAW_WIDE_MIN_CMD_RAD_S, 0.15)
        self.assertEqual(FRESH_HIP_DEADBAND_RAD, 0.035)
        self.assertEqual(STAIR_STRAIGHT_CMD_PROB, 0.75)
        self.assertEqual(STAIR_STRAIGHT_COURSE_WEIGHT, -1.35)
        self.assertEqual(STAIR_STRAIGHT_YAW_DEADBAND_RAD, 0.026)
        self.assertEqual(STAIR_STRAIGHT_ROLL_DEADBAND, 0.060)
        self.assertEqual(STAIR_STRAIGHT_MAX_PENALTY, 4.0)
        self.assertEqual(STAIR_RISER_IMPACT_THRESHOLD_N, 220.0)
        self.assertEqual(STAIR_RISER_IMPACT_SCALE_N, 300.0)
        self.assertEqual(STAIR_RISER_IMPACT_WEIGHT, -0.35)
        self.assertEqual(STAIR_RISER_IMPACT_MAX_PENALTY, 8.0)
        self.assertEqual(BRAKING_PITCH_ROLL_RATE_L2_WEIGHT, -0.22)
        self.assertEqual(REGEN_BUS_POWER_THRESHOLD_W, 200.0)
        self.assertEqual(REGEN_JOINT_POWER_THRESHOLD_W, 80.0)
        self.assertEqual(REGEN_POWER_BARRIER_WEIGHT, -1.35)
        self.assertEqual(FRESH_PURE_YAW_POSTURE_SCALE, 1.5)
        self.assertEqual(FRESH_PURE_YAW_LEG_VEL_SCALE, 1.0)
        self.assertEqual(FRESH_PURE_YAW_ALLOW_AIR_WHEELS, 2.0)
        self.assertEqual(PURE_YAW_TROT_RHYTHM_WEIGHT, 2.4)
        self.assertEqual(PURE_YAW_TARGET_AIR_TIME_S, 0.18)
        self.assertEqual(PURE_YAW_TARGET_LIFT_M, 0.065)
        self.assertEqual(FRESH_OBSTACLE_TROT_WEIGHT, 0.45)

    def test_stair_stall_progress_ratio_supports_custom_threshold(self):
        # Climbing at 0.42x commanded speed: demoted under default 0.50, preserved under 0.35; true stall (0.20x) demotes.
        max_d = torch.tensor([2.5, 2.5, 2.5])
        term = torch.tensor([False, False, False])
        proj = torch.tensor([4.2, 4.2, 2.0])
        cmd_d = torch.tensor([10.0, 10.0, 10.0])
        ratios = torch.tensor([STAIR_STALL_PROGRESS_RATIO, 0.35, 0.35])
        up, down = compute_terrain_level_updates(max_d, 8.0, term, proj, cmd_d, stall_progress_ratio=ratios)
        self.assertEqual(up.tolist(), [False, False, False])
        self.assertEqual(down.tolist(), [True, False, True])

    def test_sample_ceramic_tile_floor_friction_mixture_and_shared_per_env_regime(self):
        torch.manual_seed(123)
        mu = sample_ceramic_tile_floor_friction(num_envs=4000, num_shapes=16)
        self.assertEqual(mu.shape, (4000, 16))
        self.assertTrue(bool(torch.isfinite(mu).all()))
        self.assertGreaterEqual(float(mu.min()), 0.65)
        self.assertLessEqual(float(mu.max()), 1.80 + 1e-6)

        # Shared floor surface per env: all 16 shapes in one env stay tightly clustered (+-5% jitter).
        env_mean = mu.mean(dim=1, keepdim=True)
        rel_spread = ((mu - env_mean).abs() / env_mean).amax(dim=1)
        self.assertLess(float(rel_spread.max()), 0.12)

        # Explicit mixture mode still yields requested low-friction fraction when enabled.
        mix = sample_ceramic_tile_floor_friction(
            num_envs=4000, num_shapes=16, low_prob=0.25, low_range=(0.35, 0.50), high_range=(0.70, 1.50)
        )
        tile_envs = (mix.amax(dim=1) <= 0.55).float().mean().item()
        self.assertGreater(tile_envs, 0.21)
        self.assertLess(tile_envs, 0.29)

        # Zero-size edge case
        empty = sample_ceramic_tile_floor_friction(0, 4)
        self.assertEqual(empty.shape, (0, 4))


@unittest.skipUnless(HAS_ISAACLAB, "Requires full IsaacLab/Newton Python environment")
class CeramicTileV006IsaacLabTests(unittest.TestCase):
    def test_airborne_wheel_spin_l2_blocks_free_spin_while_allowing_swing_coast(self):
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.mdp.terms import airborne_wheel_spin_l2

        # Env 0: climbing at vx=0.8 (allow 0.8 + 0.45 = 1.25 m/s -> 12.5 rad/s), 2 wheels airborne at 10 rad/s -> 0
        # Env 1: climbing at vx=0.8, 1 wheel airborne spinning at 32.7 rad/s (3.27 m/s) -> excess=(3.27-1.25)=2.02 -> 4.0804
        # Env 2: grounded at 32.7 rad/s (force=100 N) -> 0 (handled by wheel_slip_l2)
        # Env 3: pure yaw wz=1.0 (allow 0.35*1.0 + 0.45 = 0.80 m/s), airborne at 7.0 rad/s -> 0
        # Env 4: standing (cmd=0, allow 0.45 m/s), all 4 airborne at 40 rad/s -> clamped at max_penalty=16.0
        wheel_vel = torch.tensor([
            [10.0, -10.0, 8.0, -8.0],
            [32.7, -8.0, 8.0, -8.0],
            [32.7, -32.7, 32.7, -32.7],
            [7.0, -7.0, 7.0, -7.0],
            [40.0, -40.0, 40.0, -40.0],
        ])
        cmd = torch.tensor([
            [0.8, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
        ])
        forces = torch.zeros(5, 4, 3)
        forces[0, [0, 3], 2] = 0.0
        forces[0, [1, 2], 2] = 120.0
        forces[1, 0, 2] = 0.0
        forces[1, 1:, 2] = 120.0
        forces[2, :, 2] = 120.0
        forces[3, :, 2] = 0.0
        forces[4, :, 2] = 0.0

        robot = NS(data=NS(joint_vel=NS(torch=wheel_vel)))
        sensor = NS(data=NS(net_normal_forces_w=NS(torch=forces)))
        env = NS(
            scene=type("S", (dict,), {"sensors": {"contact_forces": sensor}})({"robot": robot}),
            command_manager=NS(get_command=lambda _: cmd),
        )
        asset_cfg = SceneEntityCfg("robot")
        asset_cfg.joint_ids = [0, 1, 2, 3]
        sensor_cfg = SceneEntityCfg("contact_forces")
        sensor_cfg.body_ids = [0, 1, 2, 3]

        loss = airborne_wheel_spin_l2(
            env, asset_cfg, sensor_cfg,
            wheel_radius=THUNDER_WHEEL_RADIUS_M,
            margin_mps=AIRBORNE_WHEEL_SPIN_MARGIN_MPS,
            force_threshold=10.0,
            max_penalty=16.0,
        )
        torch.testing.assert_close(loss[0], torch.tensor(0.0), atol=1e-5, rtol=0)
        torch.testing.assert_close(loss[1], torch.tensor((3.27 - 1.25) ** 2), atol=1e-4, rtol=0)
        torch.testing.assert_close(loss[2], torch.tensor(0.0), atol=1e-5, rtol=0)
        torch.testing.assert_close(loss[3], torch.tensor(0.0), atol=1e-5, rtol=0)
        torch.testing.assert_close(loss[4], torch.tensor(16.0), atol=1e-5, rtol=0)

    def test_stair_stall_penalty_l2_penalizes_freeze_and_exempts_normal_climb_and_flat(self):
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 6 envs:
        # 0: stairs_up, cmd=+0.7, vx=0.0 (frozen forward) -> 1.0
        # 1: stairs_up, cmd=-0.6, vx=0.0 (frozen backward) -> 1.0
        # 2: stairs_up, cmd=+0.7, vx=0.40 (>= 0.40*0.7=0.28) -> 0.0
        # 3: stairs_up, cmd=0.0 (standing) -> 0.0
        # 4: stairs_up, cmd=+0.7, vx=0.0, ep_len=5 (grace window) -> 0.0
        # 5: flat, cmd=+0.7, vx=0.0 (non-stair terrain) -> 0.0
        cmd = torch.tensor([
            [0.7, 0.0, 0.0],
            [-0.6, 0.0, 0.0],
            [0.7, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.7, 0.0, 0.0],
            [0.7, 0.0, 0.0],
        ])
        vel = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.40, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])
        grav = torch.tensor([[0.0, 0.0, -1.0]] * 6)
        ep_len = torch.tensor([50, 50, 50, 50, 5, 50], dtype=torch.long)
        robot = NS(data=NS(root_lin_vel_b=NS(torch=vel), projected_gravity_b=NS(torch=grav)))
        env = NS(
            num_envs=6,
            device="cpu",
            episode_length_buf=ep_len,
            scene={"robot": robot},
            command_manager=NS(get_command=lambda _: cmd),
        )
        stairs_mask = torch.tensor([True, True, True, True, True, False])
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=stairs_mask):
            loss = mdp_terms.stair_stall_penalty_l2(env)
        torch.testing.assert_close(loss, torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0]), atol=1e-5, rtol=0)

    def test_track_ang_vel_z_dual_exp_restores_step_jump_startup_gradient(self):
        from thunder_lab3.tasks.thunder.mdp.terms import track_ang_vel_z_dual_exp

        # Compare wz=0 vs wz=0.1 when commanded wz=+1.5 or -1.5 (and exact match wz=1.5).
        cmd = torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 1.5], [0.0, 0.0, 1.5], [0.0, 0.0, -1.5], [0.0, 0.0, -1.5]])
        ang = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.1], [0.0, 0.0, 1.5], [0.0, 0.0, 0.0], [0.0, 0.0, -0.1]])
        env = NS(
            scene={"robot": NS(data=NS(root_ang_vel_b=NS(torch=ang)))},
            command_manager=NS(get_command=lambda _: cmd),
        )
        r = track_ang_vel_z_dual_exp(env)
        # Peak reward at exact match == 1.0
        torch.testing.assert_close(r[2], torch.tensor(1.0), atol=1e-6, rtol=0)
        # Strong positive startup gradient from 0 -> +-0.1 on +-1.5 rad/s step jumps (narrow std=0.35 was ~1e-8)
        self.assertGreater(float(r[1] - r[0]), 0.005)
        self.assertGreater(float(r[4] - r[3]), 0.005)
        torch.testing.assert_close(r[0], r[3], atol=1e-6, rtol=0)
        torch.testing.assert_close(r[1], r[4], atol=1e-6, rtol=0)

    def test_yaw_stall_penalty_l2_breaks_standstill_deadzone_with_200ms_grace(self):
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 8 envs:
        # 0: flat, cmd=(0,0,+1.8), act_wz=0.0, timer=1.0 (>0.20s after jump) -> 1.0
        # 1: flat, cmd=(0,0,-1.8), act_wz=+0.2 (wrong-sign twitch) -> 1.0
        # 2: flat, cmd=(0,0,+1.8), act_wz=+0.9 (>=0.45*1.8=0.81) -> 0.0
        # 3: flat, cmd=(0,0,+1.8), act_wz=0.0, timer=1.40 (within 0.20s launch grace) -> 0.0
        # 4: flat, cmd=(1.0,0,+1.8), act_wz=0.0 (running turn, lin >= 0.25) -> 0.0
        # 5: flat, cmd=(0,0,+0.15), act_wz=0.0 (below min_yaw_cmd=0.25) -> 0.0
        # 6: flat, cmd=(0,0,+1.8), act_wz=0.0, ep_len=4 (reset grace) -> 0.0
        # 7: stairs, cmd=(0,0,+1.8), act_wz=0.0 (exempt on stairs) -> 0.0
        # 8: flat, cmd=(0,0,+0.30), act_wz=0.0 (micro-yaw above 0.25 stalled!) -> 1.0
        cmd = torch.tensor([
            [0.0, 0.0, 1.8],
            [0.0, 0.0, -1.8],
            [0.0, 0.0, 1.8],
            [0.0, 0.0, 1.8],
            [1.0, 0.0, 1.8],
            [0.0, 0.0, 0.15],
            [0.0, 0.0, 1.8],
            [0.0, 0.0, 1.8],
            [0.0, 0.0, 0.30],
        ])
        ang = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.2],
            [0.0, 0.0, 0.9],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])
        grav = torch.tensor([[0.0, 0.0, -1.0]] * 9)
        ep_len = torch.tensor([50, 50, 50, 50, 50, 50, 4, 50, 50], dtype=torch.long)
        timer = torch.tensor([1.0, 0.0, 0.0, 1.40, 0.0, 0.0, 0.0, 0.0, 0.0])
        robot = NS(data=NS(root_ang_vel_b=NS(torch=ang), projected_gravity_b=NS(torch=grav)))
        cmd_term = NS(transient_timer=timer)
        env = NS(
            num_envs=9,
            device="cpu",
            episode_length_buf=ep_len,
            scene={"robot": robot},
            command_manager=NS(get_command=lambda _: cmd, get_term=lambda _: cmd_term),
        )
        stairs_mask = torch.tensor([False, False, False, False, False, False, False, True, False])
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=stairs_mask):
            loss = mdp_terms.yaw_stall_penalty_l2(env)
        torch.testing.assert_close(
            loss, torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]), atol=1e-5, rtol=0
        )

    def test_hip_torque_deadband_and_asymmetric_joint_power_and_mid_stair_stop(self):
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.mdp.terms import asymmetric_joint_power, hip_torque_deadband_l2
        from tests.test_commands import fixture

        # 1. hip_torque_deadband_l2: zero <=10 Nm, quadratic above 10 Nm on straight flat,
        #    relaxed during high-speed cornering/yaw spins and zero on stairs.
        tau = torch.tensor([
            [5.0, -8.0, 10.0, -10.0],      # env 0: flat straight <=10 Nm -> 0
            [20.0, -15.0, 8.0, 0.0],       # env 1: flat straight -> (10)^2 + (5)^2 = 125
            [100.0, -100.0, 100.0, 100.0], # env 2: flat straight -> clamped at 5000
            [25.0, -25.0, 25.0, -25.0],    # env 3: flat cornering (vx=2, wz=1.5) -> gated down strongly (<5% raw)
            [25.0, -25.0, 25.0, -25.0],    # env 4: stairs -> 0 (exempt)
        ])
        vel = torch.tensor([
            [2.0, 2.0, 0.0, 0.0],          # pos=10, neg=16 -> 10 + 1.5*16 = 34
            [1.0, 1.0, 0.0, 0.0],          # pos=20, neg=15 -> 20 + 1.5*15 = 42.5
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ])
        cmd = torch.tensor([
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 1.5],
            [0.75, 0.0, 0.0],
        ])
        env = NS(
            num_envs=5,
            device="cpu",
            scene={"robot": NS(data=NS(applied_torque=NS(torch=tau), joint_vel=NS(torch=vel)))},
            command_manager=NS(get_command=lambda _: cmd),
        )
        cfg = SceneEntityCfg("robot")
        cfg.joint_ids = [0, 1, 2, 3]
        smooth_mask = torch.tensor([True, True, True, True, False])
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=smooth_mask):
            hip_loss = hip_torque_deadband_l2(env, cfg)
        torch.testing.assert_close(hip_loss[:3], torch.tensor([0.0, 125.0, 5000.0]), atol=1e-5, rtol=0)
        self.assertLess(float(hip_loss[3]), 20.0)  # raw=900, exp(-(0.75^2)/(0.35^2)) ~= 0.010 -> ~9.1
        torch.testing.assert_close(hip_loss[4], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(asymmetric_joint_power(env, cfg)[:3], torch.tensor([34.0, 42.5, 0.0]), atol=1e-5, rtol=0)

        # 2. Mid-stair stop only fires on stairs after ep_len >= 100 while moving.
        tcfg = fixture()[2]
        tcfg.enable_aggressive_bursts = True
        tcfg.aggressive_burst_prob = 0.0
        tcfg.standstill_to_yaw_snap_prob = 0.0
        tcfg.stair_mid_stop_prob = 1.0
        tcfg.aggressive_burst_min_speed_iter = 0.0
        term, tenv, _ = fixture(("pyramid_stairs_inv", "pyramid_stairs_inv", "flat"), counter=2400, cfg=tcfg)
        tenv.episode_length_buf[:] = torch.tensor([120, 20, 120], dtype=torch.long)
        term.velocity_command_b[:] = torch.tensor([[0.75, 0.0, 0.0], [0.75, 0.0, 0.0], [1.5, 0.0, 0.0]])
        term._resample([0, 1, 2])
        torch.testing.assert_close(term.velocity_command_b[0], torch.zeros(3))
        self.assertGreaterEqual(float(term.time_left[0]), 1.5 - 1e-5)
        self.assertLessEqual(float(term.time_left[0]), 2.5 + 1e-5)
        self.assertGreaterEqual(float(term.transient_timer[0]), 1.49)

    def test_standstill_to_yaw_snap_fires_symmetric_full_stick_commands(self):
        from tests.test_commands import fixture

        torch.manual_seed(42)
        cfg = fixture()[2]
        cfg.enable_aggressive_bursts = True
        cfg.aggressive_burst_prob = 0.0
        cfg.standstill_to_yaw_snap_prob = 1.0
        cfg.aggressive_burst_min_speed_iter = 0.0
        terrains = ("flat",) * 64 + ("pyramid_stairs_inv",) * 4
        term, env, _ = fixture(terrains, counter=2400, cfg=cfg)
        env.episode_length_buf[:] = 30
        term._env_command_ranges[:] = torch.tensor([[[-3.0, 3.0], [-1.0, 1.0], [-2.5, 2.5]]])
        term.velocity_command_b[:] = 0.0
        term._resample(list(range(68)))
        flat_cmds = term.velocity_command_b[:64]
        torch.testing.assert_close(flat_cmds[:, :2], torch.zeros(64, 2))
        self.assertTrue(bool((flat_cmds[:, 2].abs() >= 1.0).all()))
        self.assertTrue(bool((flat_cmds[:, 2].abs() <= 2.2001).all()))
        self.assertGreater(int((flat_cmds[:, 2] > 0).sum()), 15)
        self.assertGreater(int((flat_cmds[:, 2] < 0).sum()), 15)
        self.assertTrue(bool((term.transient_timer[:64] >= 1.49).all()))

    def test_leg_torque_barrier_l2_zero_below_threshold_and_quadratic_above(self):
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.mdp.terms import leg_torque_barrier_l2

        tau = torch.tensor([
            [50.0, -85.0, 80.0, -40.0],    # all <= 85 Nm -> 0
            [105.0, -105.0, 50.0, 0.0],    # two joints at 105 Nm -> 2 * ((105-85)/20)^2 = 2.0
            [250.0, -250.0, 250.0, 250.0], # huge slam -> clamped to 16.0
        ])
        env = NS(scene={"robot": NS(data=NS(applied_torque=NS(torch=tau)))})
        cfg = SceneEntityCfg("robot")
        cfg.joint_ids = [0, 1, 2, 3]
        loss = leg_torque_barrier_l2(
            env, cfg,
            torque_threshold_nm=LEG_TORQUE_BARRIER_NM,
            scale_nm=LEG_TORQUE_BARRIER_SCALE_NM,
            max_penalty=16.0,
        )
        torch.testing.assert_close(loss, torch.tensor([0.0, 2.0, 16.0]), atol=1e-5, rtol=0)

    def test_terrain_friction_floor_and_randomize_floor_material(self):
        from isaaclab.managers import EventTermCfg, SceneEntityCfg
        from newton import ModelFlags, ShapeFlags
        from thunder_lab3.tasks.thunder.mdp.randomization import (
            TerrainFrictionFloorCfg,
            apply_terrain_friction_floor,
            randomize_floor_material,
        )

        # 1. apply_terrain_friction_floor lowers static terrain shapes (body == -1) to 0.01
        # and sets colliding robot shapes (body >= 0) to 0.85, ignoring non-colliding visual shapes.
        builder = NS(
            shape_flags=[int(ShapeFlags.COLLIDE_SHAPES), int(ShapeFlags.COLLIDE_SHAPES), int(ShapeFlags.VISIBLE)],
            shape_body=[-1, 0, -1],
            shape_material_mu=[1.0, 0.5, 1.0],
        )
        cfg = TerrainFrictionFloorCfg(terrain_mu=0.01, default_robot_mu=0.85)
        rep = apply_terrain_friction_floor(builder, cfg)
        self.assertEqual(rep.terrain_shapes, 1)
        self.assertEqual(rep.robot_shapes, 1)
        self.assertAlmostEqual(builder.shape_material_mu[0], 0.01, places=6)
        self.assertAlmostEqual(builder.shape_material_mu[1], 0.85, places=6)
        self.assertAlmostEqual(builder.shape_material_mu[2], 1.0, places=6)
        self.assertTrue(apply_terrain_friction_floor(builder, cfg).already_applied)

        # 2. randomize_floor_material writes shared per-env floor mu and notifies SHAPE_PROPERTIES.
        torch.manual_seed(9)
        mu_buf = torch.ones((6, 1, 4), dtype=torch.float32)
        rest_buf = torch.zeros((6, 1, 4), dtype=torch.float32)
        notified = []

        class _RootView:
            def get_attribute(self, name, _model):
                return mu_buf if name == "shape_material_mu" else rest_buf

        asset = NS(_root_view=_RootView())
        phys_mgr = NS(get_model=lambda: object(), add_model_change=lambda flag: notified.append(flag))
        env = NS(num_envs=6, device="cpu", scene={"robot": asset}, sim=NS(physics_manager=phys_mgr))
        acfg = SceneEntityCfg("robot")
        acfg.body_ids = slice(None)
        ecfg = EventTermCfg(func=randomize_floor_material, mode="startup", params={"asset_cfg": acfg})
        term = randomize_floor_material(ecfg, env)
        term(env, torch.tensor([0, 2, 4]), acfg, low_friction_prob=1.0, low_friction_range=(0.25, 0.35))
        self.assertEqual(notified, [ModelFlags.SHAPE_PROPERTIES])
        # Selected envs must be in ceramic tile band; untouched envs remain 1.0.
        self.assertLessEqual(float(mu_buf[[0, 2, 4], 0, :].max()), 0.38)
        self.assertGreaterEqual(float(mu_buf[[0, 2, 4], 0, :].min()), 0.22)
        torch.testing.assert_close(mu_buf[[1, 3, 5], 0, :], torch.ones(3, 4))

    def test_play_env_supports_eval_friction_override(self):
        from thunder_lab3.tasks.thunder.env_cfg import ThunderFreshEnvCfg, ThunderFreshPlayEnvCfg

        with patch("thunder_lab3.tasks.thunder.env_cfg.robot_cfg", return_value=None), \
                patch("thunder_lab3.tasks.thunder.env_cfg.fresh_actions_cfg", return_value=None):
            train = ThunderFreshEnvCfg()
            with patch.dict(os.environ, {"NEWPOSE_EVAL_FRICTION": "0.30"}, clear=False):
                play_tile = ThunderFreshPlayEnvCfg()
        self.assertAlmostEqual(train.sim.physics.solver_cfg.terrain_friction_floor.terrain_mu, 0.01)
        self.assertAlmostEqual(train.sim.physics.solver_cfg.terrain_friction_floor.default_robot_mu, 0.85)
        self.assertAlmostEqual(play_tile.sim.physics.solver_cfg.terrain_friction_floor.default_robot_mu, 0.30)
        self.assertEqual(train.rewards.airborne_wheel_spin_l2.weight, AIRBORNE_WHEEL_SPIN_L2_WEIGHT)
        self.assertEqual(train.rewards.stair_stall_penalty_l2.weight, STAIR_STALL_PENALTY_WEIGHT)
        self.assertEqual(train.rewards.yaw_stall_penalty_l2.weight, YAW_STALL_PENALTY_WEIGHT)
        self.assertEqual(train.rewards.hip_torque_deadband_l2.weight, HIP_TORQUE_DEADBAND_WEIGHT)
        self.assertEqual(train.rewards.leg_torque_barrier_l2.weight, LEG_TORQUE_BARRIER_WEIGHT)
        self.assertEqual(train.rewards.touchdown_velocity_l2.weight, FRESH_TOUCHDOWN_VEL_WEIGHT)
        self.assertEqual(train.rewards.stairs_down_soft_descent.weight, STAIRS_DOWN_SOFT_DESCENT_WEIGHT)

    def test_v008_stairs_down_soft_descent_touchdown_scale_and_pure_yaw_symmetry_floor(self):
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 1. stairs_down_soft_descent:
        #    env 0: flat terrain with huge slam & 4 wheels airborne -> 0.0 (exempt outside stairs_down)
        #    env 1: stairs_down, 2 wheels airborne (walking step), peak 500 N <= 650 N, vz=-0.45, wy=0 -> 0.0
        #    env 2: stairs_down, 3 wheels airborne (+1.0), peak 1000 N on 1 wheel (+((1000-650)/350)^2 = +1.0),
        #           vz=-0.55 (0), wy=0 -> 2.0
        #    env 3: stairs_down, 4 wheels grounded, peak 500 N, rebound vz=+0.62 ((0.62-0.22)^2=0.16), wy=2.0 (0.25*4=1.0) -> 1.16
        #    env 4: stairs_down, 4 wheels airborne + 3000 N slam -> clamped at 12.0
        forces = torch.zeros(5, 4, 3)
        forces[0, :, 2] = 0.0
        forces[1, [0, 3], 2] = 400.0
        forces[2, 0, 2] = 400.0
        forces[3, :, 2] = 300.0
        forces[4, :, 2] = 0.0

        hist = torch.zeros(5, 4, 4, 3)
        hist[0, 0, 0, 2] = 3000.0
        hist[1, 0, [0, 3], 2] = 500.0
        hist[2, 2, 0, 2] = 1000.0
        hist[3, :, :, 2] = 500.0
        hist[4, 0, :, 2] = 3000.0

        lin_vel = torch.tensor([
            [0.0, 0.0, -2.0],
            [0.8, 0.0, -0.45],
            [0.8, 0.0, -0.55],
            [0.8, 0.0, 0.62],
            [0.8, 0.0, -2.0],
        ])
        ang_vel = torch.tensor([
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
        ])
        grav = torch.tensor([[0.0, 0.0, -1.0]] * 5)
        sensor = NS(data=NS(net_normal_forces_w=NS(torch=forces), net_normal_forces_w_history=NS(torch=hist)))
        robot = NS(data=NS(
            root_lin_vel_b=NS(torch=lin_vel),
            root_ang_vel_b=NS(torch=ang_vel),
            projected_gravity_b=NS(torch=grav),
        ))
        env = NS(
            num_envs=5,
            device="cpu",
            scene=type("S", (dict,), {"sensors": {"contact_forces": sensor}})({"robot": robot}),
        )
        scfg = SceneEntityCfg("contact_forces")
        scfg.body_ids = [0, 1, 2, 3]
        sd_mask = torch.tensor([False, True, True, True, True])
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=sd_mask):
            sd_loss = mdp_terms.stairs_down_soft_descent(env, scfg)
        torch.testing.assert_close(
            sd_loss, torch.tensor([0.0, 0.0, 2.0, 1.16, 12.0]), atol=1e-4, rtol=0
        )

        # 2. TouchdownVelocity applies stairs_down_scale=2.5 on stairs_down and clamps at max_penalty.
        td = object.__new__(mdp_terms.TouchdownVelocity)
        td.previous = torch.tensor([[-1.15, 0.0, 0.0, 0.0], [-1.15, 0.0, 0.0, 0.0]])  # (-(-1.15)-0.15)^2 = 1.0
        first_c = torch.tensor([[True, False, False, False], [True, False, False, False]])
        td_sensor = NS(compute_first_contact=lambda _dt: first_c)
        td_robot = NS(data=NS(body_lin_vel_w=NS(torch=torch.zeros(2, 4, 3))))
        td_env = NS(
            num_envs=2,
            device="cpu",
            step_dt=0.02,
            scene=type("S", (dict,), {"sensors": {"contact_forces": td_sensor}})({"robot": td_robot}),
        )
        acfg = SceneEntityCfg("robot")
        acfg.body_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([False, True])):
            td_loss = td(td_env, acfg, scfg, velocity_threshold=0.15, stairs_down_scale=2.5, max_penalty=16.0)
        torch.testing.assert_close(td_loss, torch.tensor([1.0, 2.5]), atol=1e-5, rtol=0)

        # 3. smooth_leg_symmetry_l2 uses pure_yaw_min_gate=0.0 + 2.0x diagonal equality during pure yaw,
        #    allowing crisp alternating FR+RL <-> FL+RR diagonal wheel lift (~0 cost), crushing single-leg
        #    limps and front-only squats via diag_sq, and relaxing strongly during lateral/high-speed turns.
        q = torch.tensor([
            [0.0, 0.2, 0.0, 0.0],     # env 0: pure yaw +1.5 single-leg limp FL=+0.2 -> diag: 2.0*0.04=0.08
            [0.2, -0.2, 0.0, 0.0],    # env 1: pure yaw -1.5 front-only squat FR=+0.2, FL=-0.2 -> diag: 2.0*0.08=0.16
            [0.2, -0.1, -0.1, 0.2],   # env 2: pure yaw +1.5 clean symmetric diagonal lift (FR=RL=0.2, FL=RR=-0.1) -> diag=0, L/R~0
            [0.0, 0.2, 0.0, 0.0],     # env 3: lateral strafe (0,0.8,0) -> relaxed (< 0.001)
            [0.0, 0.2, 0.0, 0.0],     # env 4: high-speed turn (2.0,0,1.5) -> relaxed (< 0.001)
        ])
        cmds = torch.tensor([
            [0.0, 0.0, 1.5],
            [0.0, 0.0, -1.5],
            [0.0, 0.0, 1.5],
            [0.0, 0.8, 0.0],
            [2.0, 0.0, 1.5],
        ])
        sym_robot = NS(joint_names=["fr_calf_joint", "fl_calf_joint", "rr_calf_joint", "rl_calf_joint"],
                       data=NS(joint_pos=NS(torch=q)))
        sym_env = NS(
            num_envs=5,
            device="cpu",
            scene={"robot": sym_robot},
            command_manager=NS(get_command=lambda _: cmds),
        )
        sym_cfg = SceneEntityCfg("robot")
        sym_cfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(5, dtype=torch.bool)):
            sym_loss = mdp_terms.smooth_leg_symmetry_l2(
                sym_env,
                sym_cfg,
                lateral_std=0.35,
                pure_yaw_min_gate=FRESH_SMOOTH_SYMMETRY_PURE_YAW_FLOOR,
                pure_yaw_diag_scale=FRESH_SMOOTH_SYMMETRY_PURE_YAW_DIAG_SCALE,
            )
        self.assertGreater(float(sym_loss[0]), 0.08)
        self.assertAlmostEqual(float(sym_loss[1]), 0.16, places=5)
        self.assertLess(float(sym_loss[2]), 0.001)
        self.assertLess(float(sym_loss[3]), 0.001)
        self.assertLess(float(sym_loss[4]), 0.001)

    def test_v009_stair_straight_course_conditional_yaw_and_hip_deadband(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms
        from tests.test_commands import fixture

        # 1. track_ang_vel_z_dual_exp with wide_min_cmd=0.35 uses 100% pure narrow Gaussian at cmd_wz=0
        #    and full 0.30 wide startup basin at cmd_wz=+-1.5.
        cmd_y = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.5], [0.0, 0.0, 1.5]])
        ang_y = torch.tensor([[0.0, 0.0, 0.35], [0.0, 0.0, 0.0], [0.0, 0.0, 0.10]])
        env_y = NS(
            scene={"robot": NS(data=NS(root_ang_vel_b=NS(torch=ang_y)))},
            command_manager=NS(get_command=lambda _: cmd_y),
        )
        r_cond = mdp_terms.track_ang_vel_z_dual_exp(env_y, wide_min_cmd=FRESH_TRACK_YAW_WIDE_MIN_CMD_RAD_S)
        torch.testing.assert_close(r_cond[0], torch.tensor(math.exp(-1.0)), atol=1e-5, rtol=0)
        self.assertGreater(float(r_cond[2] - r_cond[1]), 0.005)

        # 2. StairStraightCourse: speed-neutral heading hold allowing +-3 deg staggered stepping freely,
        #    penalizing unilateral yaw drift + body lateral slip vy + wz without penalizing forward travel speed,
        #    exempting flat and turning commands, and preserving oblique spawn headings.
        term = object.__new__(mdp_terms.StairStraightCourse)
        term.ref_yaw = torch.zeros(4)
        term.active_prev = torch.zeros(4, dtype=torch.bool)

        yaw0 = torch.tensor([0.0, 0.0, 0.35, 0.0])  # env 2 spawned at +20 deg oblique
        quat = quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), yaw0)
        lin = torch.zeros(4, 3)
        ang = torch.zeros(4, 3)
        grav = torch.tensor([[0.0, 0.0, -1.0]] * 4)
        cmd = torch.tensor([
            [0.8, 0.0, 0.0],  # env 0: flat -> exempt
            [0.8, 0.0, 0.0],  # env 1: stairs straight
            [0.8, 0.0, 0.0],  # env 2: stairs oblique straight
            [0.8, 0.0, 0.5],  # env 3: stairs turning -> exempt
        ])
        robot = NS(data=NS(
            root_quat_w=NS(torch=quat), root_lin_vel_b=NS(torch=lin),
            root_ang_vel_b=NS(torch=ang), projected_gravity_b=NS(torch=grav),
        ))
        env = NS(
            num_envs=4, device="cpu", episode_length_buf=torch.tensor([1, 1, 1, 1], dtype=torch.long),
            scene={"robot": robot}, command_manager=NS(get_command=lambda _: cmd),
        )
        stairs_mask = torch.tensor([False, True, True, True])
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=stairs_mask):
            # Step 1: snapshot refs -> all zero
            loss1 = term(env)
            torch.testing.assert_close(loss1, torch.zeros(4), atol=1e-6, rtol=0)
            # Step 2: env 1 tiny staggered step (+1.0 deg = 0.017 rad within +-0.026 deadband, |g_y|=0.05<=0.060) at fast vx=1.0 -> 0.0;
            #         env 2 moves straight along its +20 deg oblique heading even with g_y=0.12 -> 0.0 (no oblique roll conflict)
            env.episode_length_buf[:] = 20
            lin[1, 0] = 1.0
            lin[2, 0] = 0.8
            grav[1, 1] = 0.05
            grav[2, 1] = 0.12
            quat[:] = quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.tensor([0.0, 0.017, 0.35, 0.5]))
            loss2 = term(env)
            torch.testing.assert_close(loss2, torch.zeros(4), atol=1e-5, rtol=0)
            # Step 3: env 1 crabs +17 deg (0.297 rad) with vy=0.20, wz=0.40, crab roll g_y=0.12 -> smooth quadratic penalty; env 0/2/3 stay 0.0
            lin[1, 1] = 0.20
            ang[1, 2] = 0.40
            grav[1, 1] = 0.12
            quat[:] = quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.tensor([0.5, 0.297, 0.35, 0.5]))
            loss3 = term(env)
            self.assertEqual(float(loss3[0]), 0.0)
            self.assertEqual(float(loss3[2]), 0.0)
            self.assertEqual(float(loss3[3]), 0.0)
            ye = 0.297 - 0.026
            ge = 0.12 - 0.060
            expected_1 = 4.0 * ye**2 + 1.0 * (0.20**2) + 0.5 * (0.40**2) + 8.0 * ge**2
            torch.testing.assert_close(loss3[1], torch.tensor(expected_1), atol=1e-4, rtol=0)

        # 2b. stair_riser_impact_l2: free <=220 N tactile feel & purely vertical weight, quadratic above 220 N on stairs_up only.
        hist = torch.zeros(4, 4, 4, 3)
        hist[0, :, :, 2] = 600.0              # env 0: flat/stairs vertical weight only -> 0
        hist[1, 2, 0, 0] = 200.0              # env 1: gentle 200 N blind Step-1 touch (<=220 N) -> 0
        hist[2, 1, 0, 0] = 520.0              # env 2: 520 N riser slam on FR wheel -> ((520-220)/300)^2 = 1.0
        hist[3, 1, 0, 0] = 520.0              # env 3: flat/non-stair terrain -> 0
        ri_sensor = NS(data=NS(net_normal_forces_w_history=NS(torch=hist)))
        ri_robot = NS(data=NS(projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 4))))
        class _RiScene(dict):
            sensors = {"contact_forces": ri_sensor}
        ri_env = NS(num_envs=4, device="cpu", scene=_RiScene(robot=ri_robot))
        ri_scfg = NS(name="contact_forces", body_ids=[0, 1, 2, 3])
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([True, True, True, False])):
            ri_loss = mdp_terms.stair_riser_impact_l2(ri_env, ri_scfg)
        torch.testing.assert_close(ri_loss, torch.tensor([0.0, 0.0, 1.0, 0.0]), atol=1e-5, rtol=0)

        # 3. hip_deviation_l1 deadband_rad=0.035 gives exact zero inside [0.045, 0.115] rad inward adduction
        #    while still penalizing outward splay past 0.0 and over-inward past 0.14.
        # Inward signs for FR/FL/RR/RL: (-1, +1, +1, -1)
        q_hip = torch.tensor([
            [-0.05, 0.05, 0.11, -0.11],   # all within 0.08 +- 0.035 -> 0.0
            [0.05, -0.05, -0.05, 0.05],   # splayed outward past 0.0 -> strong penalty
        ])
        h_robot = NS(
            joint_names=["fr_hip_joint", "fl_hip_joint", "rr_hip_joint", "rl_hip_joint"],
            data=NS(joint_pos=NS(torch=q_hip), default_joint_pos=NS(torch=torch.zeros_like(q_hip))),
        )
        h_env = NS(
            scene={"robot": h_robot},
            command_manager=NS(get_command=lambda _: torch.tensor([[2.0, 0.0, 0.0], [2.0, 0.0, 0.0]])),
        )
        h_cfg = SceneEntityCfg("robot")
        h_cfg.joint_ids = [0, 1, 2, 3]
        h_loss = mdp_terms.hip_deviation_l1(
            h_env, h_cfg, tuck_target_rad=0.08, deadband_rad=FRESH_HIP_DEADBAND_RAD,
            straight_scale=2.5, lateral_std=0.35, l2_scale=2.0, outward_l1_scale=1.5, outward_l2_scale=6.0,
        )
        torch.testing.assert_close(h_loss[0], torch.tensor(0.0), atol=1e-6, rtol=0)
        self.assertGreater(float(h_loss[1]), 1.0)

        # 4. STAIR_STRAIGHT_CMD_PROB forces moving stair & crossfall commands to pure straight (vx, 0, 0).
        scfg = fixture()[2]
        scfg.stair_mid_stop_prob = 0.0
        scfg.stair_straight_cmd_prob = 1.0
        for terr in ("pyramid_stairs_inv", "crossfall"):
            sterm, senv, _ = fixture((terr,) * 16, counter=2400, cfg=scfg)
            senv.scene.terrain.terrain_types = torch.zeros(16, dtype=torch.long)
            senv.episode_length_buf[:] = 30
            sterm._resample(list(range(16)))
            moving_x = sterm.velocity_command_b[:, 0].abs() > 0.20
            if bool(moving_x.any()):
                torch.testing.assert_close(sterm.velocity_command_b[moving_x, 1:], torch.zeros(int(moving_x.sum()), 2))

    def test_v0010_regen_bus_power_barrier_and_pure_yaw_trot_rhythm(self):
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 1. regen_bus_power_barrier_l2: zero on motoring (+power) and mild regen (<=200W tot, <=80W/joint),
        #    steep quadratic penalty on bus-killing regen slams, capped at 16.0.
        tau = torch.tensor([
            [50.0, 50.0, 10.0, 10.0],     # env 0: positive motoring (+500W) -> 0.0
            [-12.5, -12.5, -4.0, -4.0],   # env 1: gentle braking (50+50+40+40=180W <=200, max 50<=80) -> 0.0
            [-40.0, -40.0, -12.0, -12.0], # env 2: 160+160+120+120=560W tot (>200 by 360) + joint excess
            [-120.0, -120.0, -17.0, -17.0],  # env 3: massive slam -> clamped at 16.0
        ])
        vel = torch.tensor([
            [4.0, 4.0, 10.0, 10.0],
            [4.0, 4.0, 10.0, 10.0],
            [4.0, 4.0, 10.0, 10.0],
            [10.0, 10.0, 20.0, 20.0],
        ])
        r_env = NS(scene={"robot": NS(data=NS(applied_torque=NS(torch=tau), joint_vel=NS(torch=vel)))})
        r_cfg = SceneEntityCfg("robot")
        r_cfg.joint_ids = [0, 1, 2, 3]
        reg = mdp_terms.regen_bus_power_barrier_l2(r_env, r_cfg)
        torch.testing.assert_close(reg[:2], torch.zeros(2), atol=1e-6, rtol=0)
        exp2 = ((560.0 - 200.0) / 150.0) ** 2 + 2.0 * ((160.0 - 80.0) / 75.0) ** 2 + 2.0 * ((120.0 - 80.0) / 75.0) ** 2
        torch.testing.assert_close(reg[2], torch.tensor(exp2), atol=1e-4, rtol=0)
        torch.testing.assert_close(reg[3], torch.tensor(16.0), atol=1e-5, rtol=0)

        # 2. PureYawTrotRhythm stateful 4-6.5 cm lift + 50:50 EMA balance + pure_yaw_allow_air_wheels + knee_collapse relaxation:
        #    env 0: flat pure yaw +1.5, spinning +1.5, FR+RL lifted 6.5 cm (high-step trot)
        #    env 1: flat pure yaw +1.5, spinning +1.5, FR+RL lifted only 1.0 cm (low skim) -> much lower than env 0
        #    env 2: flat pure yaw +1.5, stalled wz=0.0 -> 0.0 rhythm
        #    env 3: flat pure yaw +1.5, 3 wheels airborne (hop!) -> 0.0 trot/lift, 1.0 air penalty
        #    env 4: flat straight cruise (1.5, 0, 0), 2 wheels airborne -> 0.0 rhythm, 2.0 air penalty
        #    env 5: stairs pure yaw -> 0.0 rhythm
        n = 6
        forces = torch.zeros(n, 4, 3)
        forces[:, :, 2] = 100.0
        for ei in (0, 1, 2, 4, 5):
            forces[ei, 0, 2] = 0.0; forces[ei, 3, 2] = 0.0  # FR+RL airborne (diag_b)
        forces[3, 0, 2] = 0.0; forces[3, 1, 2] = 0.0; forces[3, 3, 2] = 0.0  # 3 wheels airborne

        body_pos = torch.zeros(n, 4, 3)
        body_pos[:, :, 2] = 0.10
        body_pos[0, 0, 2] = 0.165; body_pos[0, 3, 2] = 0.165  # 6.5 cm clean diagonal lift
        body_pos[1, 0, 2] = 0.110; body_pos[1, 3, 2] = 0.110  # 1.0 cm skim

        first_c = torch.zeros(n, 4, dtype=torch.bool)
        last_air = torch.zeros(n, 4)

        ang = torch.tensor([[0, 0, 1.5], [0, 0, 1.5], [0, 0, 0.0], [0, 0, 1.5], [0, 0, 0.0], [0, 0, 1.5]], dtype=torch.float32)
        cmds = torch.tensor([[0, 0, 1.5], [0, 0, 1.5], [0, 0, 1.5], [0, 0, 1.5], [1.5, 0, 0.0], [0, 0, 1.5]], dtype=torch.float32)
        grav = torch.tensor([[0, 0, -1.0]] * n, dtype=torch.float32)
        q_calves = torch.tensor([[1.50, -1.96, -1.96, 1.50]] * n, dtype=torch.float32)  # FR/RL flexed to 1.50 (<1.65, >1.30)
        sensor = NS(
            data=NS(net_normal_forces_w=NS(torch=forces), last_air_time=NS(torch=last_air)),
            compute_first_contact=lambda dt: first_c,
        )
        robot = NS(
            joint_names=["fr_calf_joint", "fl_calf_joint", "rr_calf_joint", "rl_calf_joint"],
            data=NS(root_ang_vel_b=NS(torch=ang), body_pos_w=NS(torch=body_pos), projected_gravity_b=NS(torch=grav), joint_pos=NS(torch=q_calves)),
        )
        class Scene(dict):
            sensors = {"contact_forces": sensor}
        sc_obj = Scene(robot=robot)
        p_env = NS(num_envs=n, device="cpu", step_dt=0.02, scene=sc_obj, command_manager=NS(get_command=lambda _: cmds))
        acfg = NS(name="robot", body_ids=[0, 1, 2, 3], joint_ids=[0, 1, 2, 3])
        scfg = NS(name="contact_forces", body_ids=[0, 1, 2, 3])
        flat_mask = torch.tensor([True, True, True, True, True, False])
        term = mdp_terms.PureYawTrotRhythm(NS(params={}), p_env)
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: flat_mask if "flat" in ts else torch.zeros(n, dtype=torch.bool)):
            rhythm_1 = term(p_env, acfg, scfg)
            air_pen = mdp_terms.smooth_terrain_wheel_airborne(p_env, scfg, pure_yaw_allow_air_wheels=2.0)
            knee_pen = mdp_terms.knee_collapse_guard_l2(p_env, acfg, pure_yaw_min_calf_rad=1.30)
            # High 6.5 cm lift beats 1.0 cm skim by >3x; envs 2..5 are strictly 0.0
            self.assertGreater(float(rhythm_1[0]), 3.0 * float(rhythm_1[1]))
            torch.testing.assert_close(rhythm_1[2:], torch.zeros(4), atol=1e-6, rtol=0)
            # 1-sided limp over 35 steps drops balance multiplier significantly vs reset
            for _ in range(35):
                rhythm_limp = term(p_env, acfg, scfg)
            self.assertLess(float(rhythm_limp[0]), 0.55 * float(rhythm_1[0]))
            term.reset(torch.tensor([0]))
            torch.testing.assert_close(term.diag_ema[0], torch.tensor(0.5), atol=1e-6, rtol=0)
        # air penalty: env 0 (2 air, allowed 2) = 0; env 3 (3 air, allowed 2) = 1; env 4 (straight, 2 air) = 2
        torch.testing.assert_close(air_pen, torch.tensor([0.0, 0.0, 0.0, 1.0, 2.0, 0.0]), atol=1e-5, rtol=0)
        # knee guard: 1.50 rad is FREE on flat pure yaw (envs 0..3), PENALIZED on flat straight (env 4), FREE on stairs (env 5)
        torch.testing.assert_close(knee_pen[:4], torch.zeros(4), atol=1e-6, rtol=0)
        self.assertGreater(float(knee_pen[4]), 0.04)
        torch.testing.assert_close(knee_pen[5], torch.tensor(0.0), atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
