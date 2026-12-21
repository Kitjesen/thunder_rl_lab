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
    BASE_CONTACT_NON_PYRAMID_THRESHOLD_N,
    BASE_CONTACT_PYRAMID_THRESHOLD_N,
    BRAKING_PITCH_ROLL_RATE_L2_WEIGHT,
    CERAMIC_TILE_FRICTION_PROB,
    CERAMIC_TILE_FRICTION_RANGE,
    DEFAULT_ROBOT_FRICTION,
    ENTROPY_ANNEAL_END_LOCAL_ITER,
    ENTROPY_ANNEAL_START_LOCAL_ITER,
    FLAT_LEG_TORQUE_STRAIGHT_SCALE,
    FLAT_WHEEL_TORQUE_FIGHT_WEIGHT,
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
    GYRO_BIAS_RAD_S,
    GYRO_NOISE_XYZ_RAD_S,
    HIP_TORQUE_DEADBAND_NM,
    HIP_TORQUE_DEADBAND_WEIGHT,
    HIP_TORQUE_FLAT_SCALE,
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
    REGEN_POWER_BARRIER_LINEAR_KNEE,
    REGEN_POWER_BARRIER_MAX_PENALTY,
    REGEN_POWER_BARRIER_WEIGHT,
    SPLIT_FRICTION_HIGH_RANGE,
    SPLIT_FRICTION_LOW_RANGE,
    SPLIT_FRICTION_PROB,
    STAIR_COMMAND_RANGES,
    STAIR_MANEUVER_PROB,
    STAIR_MANEUVER_PROMOTE_PROGRESS_RATIO,
    STAIR_MID_STOP_PROB,
    STAIR_OBLIQUE_SPAWN_PROB,
    STAIR_RISER_IMPACT_MAX_PENALTY,
    STAIR_RISER_IMPACT_SCALE_N,
    STAIR_RISER_IMPACT_THRESHOLD_N,
    STAIR_RISER_IMPACT_WEIGHT,
    STAIR_SLOW_CREEP_PROB,
    STAIR_STALL_MIN_CMD_MPS,
    STAIR_STALL_PENALTY_WEIGHT,
    STAIR_STALL_PROGRESS_RATIO,
    STAIR_STALL_TARGET_PROGRESS_RATIO,
    STAIR_STRAIGHT_CMD_PROB,
    STAIR_STRAIGHT_COURSE_WEIGHT,
    STAIR_STRAIGHT_MAX_PENALTY,
    STAIR_STRAIGHT_ROLL_DEADBAND,
    STAIR_STRAIGHT_ROLL_L1_WEIGHT,
    STAIR_STRAIGHT_ROLL_WEIGHT,
    STAIR_STRAIGHT_VY_WEIGHT,
    STAIR_STRAIGHT_WZ_DEADBAND_RAD_S,
    STAIR_STRAIGHT_WZ_WEIGHT,
    STAIR_STRAIGHT_YAW_DEADBAND_RAD,
    STAIR_STRAIGHT_YAW_L1_WEIGHT,
    STAIR_STRAIGHT_YAW_WEIGHT,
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
    YAW_STALL_STAIR_PROGRESS_RATIO,
    YAW_STALL_STAIR_SCALE,
    YAW_STALL_TARGET_PROGRESS_RATIO,
    compute_terrain_level_updates,
    sample_ceramic_tile_floor_friction,
    sample_stair_maneuver_commands,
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
        self.assertEqual(VERSION, "0.0.18p")
        self.assertEqual(TERRAIN_SCHEMA, "thunder_locomotion_v0_0_17b")
        self.assertEqual(TERRAIN_BASE_FRICTION, 0.01)
        self.assertEqual(DEFAULT_ROBOT_FRICTION, 0.85)
        self.assertEqual(CERAMIC_TILE_FRICTION_RANGE, (0.22, 0.58))
        self.assertEqual(CERAMIC_TILE_FRICTION_PROB, 0.25)
        self.assertEqual(SPLIT_FRICTION_PROB, 0.11)
        self.assertEqual(SPLIT_FRICTION_LOW_RANGE, (0.25, 0.45))
        self.assertEqual(SPLIT_FRICTION_HIGH_RANGE, (0.85, 1.25))
        self.assertEqual(GYRO_NOISE_XYZ_RAD_S, (0.10, 0.10, 0.04))
        self.assertEqual(GYRO_BIAS_RAD_S, 0.015)
        self.assertEqual(NORMAL_FLOOR_FRICTION_RANGE, (0.70, 1.60))
        self.assertEqual(PER_SHAPE_FRICTION_JITTER_RANGE, (0.95, 1.05))
        self.assertEqual(MOTOR_STRENGTH_EFFORT_SCALE_RANGE, (0.85, 1.15))
        self.assertEqual(STAIR_COMMAND_RANGES["lin_vel_x"], (-0.75, 1.0))
        self.assertEqual(STAIR_COMMAND_RANGES["ang_vel_yaw"], (-1.4, 1.4))
        self.assertEqual(STAIR_OBLIQUE_SPAWN_PROB, 0.25)
        self.assertEqual(STAIR_MID_STOP_PROB, 0.12)
        self.assertEqual(STAIR_MANEUVER_PROB, 0.40)
        self.assertEqual(STAIR_MANEUVER_PROMOTE_PROGRESS_RATIO, 0.65)
        self.assertEqual(STAIR_SLOW_CREEP_PROB, 0.08)
        self.assertEqual(STAIR_STALL_PROGRESS_RATIO, 0.42)
        self.assertEqual(STAIR_STALL_PENALTY_WEIGHT, -4.2)
        self.assertEqual(STAIR_STALL_MIN_CMD_MPS, 0.10)
        self.assertEqual(STAIR_STALL_TARGET_PROGRESS_RATIO, 0.80)
        self.assertEqual(PURE_YAW_SPIN_PROB, 0.35)
        self.assertEqual(PURE_YAW_SPIN_MIN_RAD_S, 0.25)
        self.assertEqual(PURE_YAW_SPIN_MAX_RAD_S, 2.4)
        self.assertEqual(STANDSTILL_TO_YAW_SNAP_PROB, 0.35)
        self.assertEqual(STANDSTILL_TO_YAW_SNAP_MIN_RAD_S, 1.0)
        self.assertEqual(STANDSTILL_TO_YAW_SNAP_MAX_RAD_S, 2.4)
        self.assertEqual(YAW_STALL_PENALTY_WEIGHT, -1.5)
        self.assertEqual(YAW_STALL_MIN_CMD_RAD_S, 0.25)
        self.assertEqual(YAW_STALL_MAX_LIN_CMD_MPS, 0.25)
        self.assertEqual(YAW_STALL_TARGET_PROGRESS_RATIO, 0.45)
        self.assertEqual(YAW_STALL_STAIR_SCALE, 2.5)
        self.assertEqual(YAW_STALL_STAIR_PROGRESS_RATIO, 0.65)
        self.assertEqual(FRESH_TRACK_YAW_STD, 0.25)
        self.assertEqual(FRESH_TRACK_YAW_WIDE_STD, 2.20)
        self.assertEqual(FRESH_TRACK_YAW_WIDE_WEIGHT, 0.30)
        self.assertEqual(WARMSTART_STAIR_HIGH_LEVEL_FRACTION, 0.65)
        self.assertEqual(WARMSTART_STAIR_HIGH_LEVEL_RANGE, (6, 9))
        self.assertEqual(ENTROPY_ANNEAL_START_LOCAL_ITER, 150)
        self.assertEqual(ENTROPY_ANNEAL_END_LOCAL_ITER, 1000)
        self.assertEqual(WHEEL_SLIP_L2_WEIGHT, -0.12)
        self.assertEqual(WHEEL_SLIP_DEADBAND_MPS, 0.25)
        self.assertEqual(AIRBORNE_WHEEL_SPIN_L2_WEIGHT, -0.10)
        self.assertEqual(AIRBORNE_WHEEL_SPIN_MARGIN_MPS, 0.40)
        self.assertEqual(HIP_TORQUE_DEADBAND_NM, 10.5)
        self.assertEqual(HIP_TORQUE_DEADBAND_WEIGHT, -2.0e-3)
        self.assertEqual(HIP_TORQUE_FLAT_SCALE, 3.20)
        self.assertEqual(FLAT_LEG_TORQUE_STRAIGHT_SCALE, 4.0)
        self.assertEqual(FLAT_WHEEL_TORQUE_FIGHT_WEIGHT, -0.020)
        self.assertEqual(BASE_CONTACT_PYRAMID_THRESHOLD_N, 300.0)
        self.assertEqual(BASE_CONTACT_NON_PYRAMID_THRESHOLD_N, 340.0)
        self.assertEqual(FRESH_JOINT_POWER_WEIGHT, -5.0e-5)
        self.assertEqual(FRESH_JOINT_NEG_POWER_SCALE, 1.5)
        self.assertEqual(LEG_TORQUE_BARRIER_NM, 85.0)
        self.assertEqual(LEG_TORQUE_BARRIER_WEIGHT, -0.15)
        self.assertEqual(FRESH_ACTION_RATE_L2_WEIGHT, -0.010)
        self.assertEqual(FRESH_ACTION_SMOOTHNESS_L2_WEIGHT, -0.018)
        self.assertEqual(WHEEL_ACTION_RATE_L2_WEIGHT, -0.005)
        self.assertEqual(FRESH_STAIRS_DOWN_POSTURE_SCALE, 0.0)
        self.assertEqual(FRESH_STAIRS_DOWN_WHEEL_AIR_SCALE, 0.0)
        self.assertEqual(FRESH_TOUCHDOWN_VEL_WEIGHT, -1.45)
        self.assertEqual(FRESH_TOUCHDOWN_STAIRS_DOWN_SCALE, 1.60)
        self.assertEqual(STAIRS_DOWN_SOFT_DESCENT_WEIGHT, -3.0)
        self.assertEqual(STAIRS_DOWN_IMPACT_THRESHOLD_N, 560.0)
        self.assertEqual(STAIRS_DOWN_IMPACT_SCALE_N, 300.0)
        self.assertEqual(STAIRS_DOWN_MAX_VZ_MPS, 0.72)
        self.assertEqual(STAIRS_DOWN_SOFT_DESCENT_MAX_PENALTY, 12.0)
        self.assertEqual(FRESH_SMOOTH_SYMMETRY_PURE_YAW_FLOOR, 0.0)
        self.assertEqual(FRESH_SMOOTH_SYMMETRY_PURE_YAW_DIAG_SCALE, 2.0)
        self.assertEqual(FRESH_TRACK_YAW_WIDE_MIN_CMD_RAD_S, 0.15)
        self.assertEqual(FRESH_HIP_DEADBAND_RAD, 0.010)
        self.assertEqual(STAIR_STRAIGHT_CMD_PROB, 0.58)
        self.assertEqual(STAIR_STRAIGHT_COURSE_WEIGHT, -1.55)
        self.assertEqual(STAIR_STRAIGHT_YAW_DEADBAND_RAD, 0.008)
        self.assertEqual(STAIR_STRAIGHT_ROLL_DEADBAND, 0.030)
        self.assertEqual(STAIR_STRAIGHT_ROLL_L1_WEIGHT, 4.75)
        self.assertEqual(STAIR_STRAIGHT_ROLL_WEIGHT, 48.0)
        self.assertEqual(STAIR_STRAIGHT_YAW_L1_WEIGHT, 2.5)
        self.assertEqual(STAIR_STRAIGHT_YAW_WEIGHT, 18.0)
        self.assertEqual(STAIR_STRAIGHT_VY_WEIGHT, 10.0)
        self.assertEqual(STAIR_STRAIGHT_WZ_DEADBAND_RAD_S, 0.15)
        self.assertEqual(STAIR_STRAIGHT_WZ_WEIGHT, 1.5)
        self.assertEqual(STAIR_STRAIGHT_MAX_PENALTY, 5.0)
        self.assertEqual(STAIR_RISER_IMPACT_THRESHOLD_N, 300.0)
        self.assertEqual(STAIR_RISER_IMPACT_SCALE_N, 250.0)
        self.assertEqual(STAIR_RISER_IMPACT_WEIGHT, -0.25)
        self.assertEqual(STAIR_RISER_IMPACT_MAX_PENALTY, 8.0)
        self.assertEqual(BRAKING_PITCH_ROLL_RATE_L2_WEIGHT, -0.45)
        self.assertEqual(REGEN_BUS_POWER_THRESHOLD_W, 220.0)
        self.assertEqual(REGEN_JOINT_POWER_THRESHOLD_W, 90.0)
        self.assertEqual(REGEN_POWER_BARRIER_WEIGHT, -1.95)
        self.assertEqual(REGEN_POWER_BARRIER_LINEAR_KNEE, 1.0)
        self.assertEqual(REGEN_POWER_BARRIER_MAX_PENALTY, 140.0)
        self.assertEqual(FRESH_PURE_YAW_POSTURE_SCALE, 1.5)
        self.assertEqual(FRESH_PURE_YAW_LEG_VEL_SCALE, 1.0)
        self.assertEqual(FRESH_PURE_YAW_ALLOW_AIR_WHEELS, 2.0)
        self.assertEqual(PURE_YAW_TROT_RHYTHM_WEIGHT, 2.4)
        self.assertEqual(PURE_YAW_TARGET_AIR_TIME_S, 0.18)
        self.assertEqual(PURE_YAW_TARGET_LIFT_M, 0.065)
        self.assertEqual(FRESH_OBSTACLE_TROT_WEIGHT, 0.18)

    def test_stair_stall_progress_ratio_supports_custom_threshold(self):
        # Climbing at 0.38x commanded speed: demoted under STAIR_STALL_PROGRESS_RATIO (0.42), preserved under 0.35; true stall (0.20x) demotes.
        max_d = torch.tensor([2.5, 2.5, 2.5])
        term = torch.tensor([False, False, False])
        proj = torch.tensor([3.8, 3.8, 2.0])
        cmd_d = torch.tensor([10.0, 10.0, 10.0])
        ratios = torch.tensor([STAIR_STALL_PROGRESS_RATIO, 0.35, 0.35])
        up, down = compute_terrain_level_updates(max_d, 8.0, term, proj, cmd_d, stall_progress_ratio=ratios)
        self.assertEqual(up.tolist(), [False, False, False])
        self.assertEqual(down.tolist(), [True, False, True])

        # Mid-stair maneuver curriculum protection: env obeying stop/reversal (max_d < 4.0m) promotes when
        # projected/cmd >= 0.65, NEVER demotes on low XY progress when not terminated, and still demotes on fall.
        m_mask = torch.tensor([True, True, True, False])
        up_m, dn_m = compute_terrain_level_updates(
            torch.tensor([2.0, 2.0, 2.0, 2.0]), 8.0, torch.tensor([False, False, True, False]),
            torch.tensor([7.0, 1.5, 7.0, 1.5]), torch.tensor([10.0, 10.0, 10.0, 10.0]),
            stall_progress_ratio=STAIR_STALL_PROGRESS_RATIO, maneuver_mask=m_mask,
        )
        self.assertEqual(up_m.tolist(), [True, False, False, False])
        self.assertEqual(dn_m.tolist(), [False, False, True, True])

    def test_sample_ceramic_tile_floor_friction_mixture_and_split_mu_regime(self):
        torch.manual_seed(123)
        mu = sample_ceramic_tile_floor_friction(num_envs=4000, num_shapes=16)
        self.assertEqual(mu.shape, (4000, 16))
        self.assertTrue(bool(torch.isfinite(mu).all()))
        self.assertGreaterEqual(float(mu.min()), 0.20)
        self.assertLessEqual(float(mu.max()), 1.80 + 1e-6)
        low_frac = (mu.amax(dim=1) <= 0.62).float().mean().item()
        self.assertGreater(low_frac, CERAMIC_TILE_FRICTION_PROB - 0.04)
        self.assertLess(low_frac, CERAMIC_TILE_FRICTION_PROB + 0.04)

        # Shared floor surface per env when split_prob=0: all 16 shapes stay tightly clustered (+-5% jitter).
        env_mean = mu.mean(dim=1, keepdim=True)
        rel_spread = ((mu - env_mean).abs() / env_mean).amax(dim=1)
        self.assertLess(float(rel_spread.max()), 0.12)

        # Left/Right split-friction regime produces asymmetric L/R wheel grip on ~split_prob of envs.
        left_mask = torch.tensor([True, True, False, False])
        right_mask = torch.tensor([False, False, True, True])
        split_mu = sample_ceramic_tile_floor_friction(
            num_envs=2000,
            num_shapes=4,
            low_prob=0.18,
            split_prob=0.20,
            left_shape_mask=left_mask,
            right_shape_mask=right_mask,
        )
        l_mean = split_mu[:, :2].mean(dim=1)
        r_mean = split_mu[:, 2:].mean(dim=1)
        asym = (l_mean - r_mean).abs() > 0.35
        asym_frac = asym.float().mean().item()
        self.assertGreater(asym_frac, 0.16)
        self.assertLess(asym_frac, 0.24)
        # Both left-slick and right-slick orientations appear symmetrically.
        self.assertGreater(int((asym & (l_mean < r_mean)).sum()), 120)
        self.assertGreater(int((asym & (r_mean < l_mean)).sum()), 120)

        # Zero-size edge case
        empty = sample_ceramic_tile_floor_friction(0, 4)
        self.assertEqual(empty.shape, (0, 4))

    def test_sample_stair_maneuver_commands_covers_estop_true_reversal_spot_yaw_and_creep(self):
        torch.manual_seed(77)
        n = 1000
        prev = torch.zeros(n, 3)
        prev[:, 0] = 0.75
        ranges = torch.tensor([[[-0.75, 1.0], [-0.5, 0.5], [-1.4, 1.4]]]).repeat(n, 1, 1)
        out = sample_stair_maneuver_commands(prev, ranges)
        self.assertEqual(out.shape, (n, 3))
        self.assertTrue(((out >= ranges[:, :, 0]) & (out <= ranges[:, :, 1])).all())
        is_stop = out.abs().sum(dim=1) == 0.0
        is_rev = (out[:, 0] <= -0.35) & (out[:, 1] == 0.0) & (out[:, 2] == 0.0)
        is_yaw = (out[:, 0] == 0.0) & (out[:, 1] == 0.0) & (out[:, 2].abs() >= 0.44)
        is_curve = (out[:, 0] >= 0.34) & (out[:, 2].abs() >= 0.44)
        is_creep = (out[:, 0] >= 0.119) & (out[:, 0] <= 0.251) & (out[:, 2] == 0.0)
        self.assertGreater(int(is_stop.sum()), 120)
        self.assertGreater(int(is_rev.sum()), 170)
        self.assertGreater(int(is_yaw.sum()), 260)
        self.assertGreater(int(is_curve.sum()), 170)
        self.assertGreater(int(is_creep.sum()), 45)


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
        torch.testing.assert_close(loss[1], torch.tensor((3.27 - (0.8 + AIRBORNE_WHEEL_SPIN_MARGIN_MPS)) ** 2), atol=1e-4, rtol=0)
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
            [0.58, 0.0, 0.0],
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
        # 7: stairs, cmd=(0,0,+1.8), act_wz=0.0 (gentle 0.5x stair yaw-stall unlock!) -> 0.5
        # 8: flat, cmd=(0,0,+0.30), act_wz=0.0 (micro-yaw above 0.25 stalled!) -> 1.0
        # 9: stairs, cmd=(0,0,+1.2), act_wz=+0.40 (>= 0.30*1.2=0.36 cautious stair spin) -> 0.0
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
            [0.0, 0.0, 1.2],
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
            [0.0, 0.0, 0.80],
        ])
        grav = torch.tensor([[0.0, 0.0, -1.0]] * 10)
        ep_len = torch.tensor([50, 50, 50, 50, 50, 50, 4, 50, 50, 50], dtype=torch.long)
        timer = torch.tensor([1.0, 0.0, 0.0, 1.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        robot = NS(data=NS(root_ang_vel_b=NS(torch=ang), projected_gravity_b=NS(torch=grav)))
        cmd_term = NS(transient_timer=timer)
        env = NS(
            num_envs=10,
            device="cpu",
            episode_length_buf=ep_len,
            scene={"robot": robot},
            command_manager=NS(get_command=lambda _: cmd, get_term=lambda _: cmd_term),
        )
        stairs_mask = torch.tensor([False, False, False, False, False, False, False, True, False, True])
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=stairs_mask):
            loss = mdp_terms.yaw_stall_penalty_l2(env)
        torch.testing.assert_close(
            loss, torch.tensor([1.0, 1.0, 0.0, 0.0, 4.2, 0.0, 0.0, YAW_STALL_STAIR_SCALE, 1.0, 0.0]), atol=1e-5, rtol=0
        )

    def test_hip_torque_deadband_and_asymmetric_joint_power_and_mid_stair_stop(self):
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.mdp.terms import asymmetric_joint_power, hip_torque_deadband_l2
        from tests.test_commands import fixture

        # 1. hip_torque_deadband_l2: zero <=15.0 Nm (clears upright rear-hip holding torque),
        #    1.45x quadratic above 15.0 Nm on straight flat (cuts 1.0 m/s static hip clamping heat),
        #    relaxed during high-speed cornering/yaw spins, zero <=15.5 Nm on straight stairs,
        #    and gentle 0.25x above 15.5 Nm on straight stairs against clamping.
        tau = torch.tensor([
            [10.5, -10.5, 10.0, -9.5],     # env 0: flat straight <=10.5 Nm upright cruise -> 0
            [20.5, -15.5, 10.5, 0.0],      # env 1: flat straight -> 3.20x * ((10)^2 + (5)^2) = 400.0
            [100.0, -100.0, 100.0, 100.0], # env 2: flat straight -> 3.20x * clamped 5000 = 16000.0
            [34.0, -34.0, 34.0, -34.0],    # env 3: flat cornering (vx=2, wz=1.5) -> gated down strongly
            [30.5, -30.5, 30.5, -30.5],    # env 4: stairs straight 30.5 Nm clamping -> 0.25x * 4 * 15^2 = 225
            [15.5, -15.0, 12.0, -14.5],    # env 5: stairs straight <=15.5 Nm bracing -> 0
        ])
        vel = torch.tensor([
            [2.0, 2.0, 0.0, 0.0],          # pos=21.0, neg=21.0 -> 21.0 + 1.5*21.0 = 52.5
            [1.0, 1.0, 0.0, 0.0],          # pos=20.5, neg=15.5 -> 20.5 + 1.5*15.5 = 43.75
            [0.0, 0.0, 0.0, 0.0],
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
            [0.75, 0.0, 0.0],
        ])
        env = NS(
            num_envs=6,
            device="cpu",
            scene={"robot": NS(data=NS(applied_torque=NS(torch=tau), joint_vel=NS(torch=vel)))},
            command_manager=NS(get_command=lambda _: cmd),
        )
        cfg = SceneEntityCfg("robot")
        cfg.joint_ids = [0, 1, 2, 3]
        smooth_mask = torch.tensor([True, True, True, True, False, False])
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=smooth_mask):
            hip_loss = hip_torque_deadband_l2(env, cfg)
        torch.testing.assert_close(hip_loss[:3], torch.tensor([0.0, 400.0, 16000.0]), atol=1e-4, rtol=0)
        self.assertLess(float(hip_loss[3]), 120.0)
        torch.testing.assert_close(hip_loss[4:], torch.tensor([225.0, 0.0]), atol=1e-5, rtol=0)
        torch.testing.assert_close(asymmetric_joint_power(env, cfg)[:3], torch.tensor([52.5, 43.75, 0.0]), atol=1e-5, rtol=0)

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
        self.assertIsNone(train.rewards.leg_torque_barrier_l2)
        self.assertEqual(train.rewards.touchdown_velocity_l2.weight, FRESH_TOUCHDOWN_VEL_WEIGHT)
        self.assertEqual(train.rewards.stairs_down_soft_descent.weight, STAIRS_DOWN_SOFT_DESCENT_WEIGHT)

    def test_v008_stairs_down_soft_descent_touchdown_scale_and_pure_yaw_symmetry_floor(self):
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 1. stairs_down_soft_descent:
        #    env 0: flat terrain with huge slam & 4 wheels airborne -> 0.0 (exempt outside stairs_down)
        #    env 1: stairs_down, 2 wheels airborne (walking step), peak 380 N <= 420 N, vz=-0.45, wy=0 -> 0.0
        #    env 2: stairs_down, 3 wheels airborne (+1.0), peak 680 N on 1 wheel (+((680-420)/260)^2 = +1.0),
        #           vz=-0.55 (0), wy=0 -> 2.0
        #    env 3: stairs_down, 4 wheels grounded, peak 380 N, rebound vz=+0.688 ((0.688-0.288)^2=0.16), wy=2.0 (0.25*4=1.0) -> 1.16
        #    env 4: stairs_down, 4 wheels airborne + 3000 N slam -> clamped at 12.0
        forces = torch.zeros(5, 4, 3)
        forces[0, :, 2] = 0.0
        forces[1, [0, 3], 2] = 350.0
        forces[2, 0, 2] = 350.0
        forces[3, :, 2] = 300.0
        forces[4, :, 2] = 0.0

        hist = torch.zeros(5, 4, 4, 3)
        hist[0, 0, 0, 2] = 3000.0
        hist[1, 0, [0, 3], 2] = 380.0
        hist[2, 2, 0, 2] = 860.0
        hist[3, :, :, 2] = 380.0
        hist[4, 0, :, 2] = 3000.0

        lin_vel = torch.tensor([
            [0.0, 0.0, -2.0],
            [0.8, 0.0, -0.45],
            [0.8, 0.0, -0.55],
            [0.8, 0.0, 0.688],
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
        ang_y = torch.tensor([[0.0, 0.0, FRESH_TRACK_YAW_STD], [0.0, 0.0, 0.0], [0.0, 0.0, 0.10]])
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
            # Step 2: env 1 tiny staggered step (+0.004 rad within +-0.008 deadband, |wz|=0.14<=0.15, |g_y|=0.04<=0.045) at fast vx=1.0 -> tiny vy_course only;
            #         env 2 moves straight along its +20 deg oblique heading even with g_y=0.12 -> 0.0 (no oblique roll conflict)
            env.episode_length_buf[:] = 20
            lin[1, 0] = 1.0
            lin[2, 0] = 0.8
            ang[1, 2] = 0.14
            grav[1, 1] = 0.025
            grav[2, 1] = 0.12
            quat[:] = quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.tensor([0.0, 0.004, 0.35, 0.5]))
            loss2 = term(env, normal_realign_prob=0.0, stairs_down_scale=1.0)
            self.assertEqual(float(loss2[0]), 0.0)
            self.assertLess(float(loss2[1]), 1e-4)
            torch.testing.assert_close(loss2[2:], torch.zeros(2), atol=1e-5, rtol=0)
            # Step 3: env 1 crabs +17 deg (0.297 rad) with vx=1.0, vy=0.20, wz=0.40 (excess 0.25), crab roll g_y=0.12 -> sharp L1+L2+vy_course penalty
            lin[1, 1] = 0.20
            ang[1, 2] = 0.40
            grav[1, 1] = 0.12
            quat[:] = quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.tensor([0.5, 0.297, 0.35, 0.5]))
            loss3 = term(env, normal_realign_prob=0.0, stairs_down_scale=1.0)
            self.assertEqual(float(loss3[0]), 0.0)
            self.assertEqual(float(loss3[2]), 0.0)
            self.assertEqual(float(loss3[3]), 0.0)
            ye = 0.297 - STAIR_STRAIGHT_YAW_DEADBAND_RAD
            ge = 0.12 - STAIR_STRAIGHT_ROLL_DEADBAND
            we = 0.40 - STAIR_STRAIGHT_WZ_DEADBAND_RAD_S
            vy_c = 1.0 * math.sin(0.297) + 0.20 * math.cos(0.297)
            vye = max(0.0, abs(vy_c) - 0.015)
            expected_1 = min(
                STAIR_STRAIGHT_MAX_PENALTY,
                STAIR_STRAIGHT_YAW_L1_WEIGHT * ye
                + STAIR_STRAIGHT_YAW_WEIGHT * ye**2
                + 1.8 * vye
                + STAIR_STRAIGHT_VY_WEIGHT * (vye**2)
                + STAIR_STRAIGHT_WZ_WEIGHT * (we**2)
                + STAIR_STRAIGHT_ROLL_L1_WEIGHT * ge
                + STAIR_STRAIGHT_ROLL_WEIGHT * ge**2,
            )
            torch.testing.assert_close(loss3[1], torch.tensor(expected_1), atol=1e-4, rtol=0)

        # 2b. stair_riser_impact_l2: free <=300 N brisk climb & purely vertical weight, quadratic above 300 N on stairs_up only.
        hist = torch.zeros(4, 4, 4, 3)
        hist[0, :, :, 2] = 600.0              # env 0: flat/stairs vertical weight only -> 0
        hist[1, 2, 0, 0] = 280.0              # env 1: brisk 280 N climbing touch (<=300 N) -> 0
        hist[2, 1, 0, 0] = 550.0              # env 2: 550 N riser slam on FR wheel -> ((550-300)/250)^2 = 1.0
        hist[3, 1, 0, 0] = 550.0              # env 3: flat/non-stair terrain -> 0
        ri_sensor = NS(data=NS(net_normal_forces_w_history=NS(torch=hist)))
        ri_robot = NS(data=NS(projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 4))))
        class _RiScene(dict):
            sensors = {"contact_forces": ri_sensor}
        ri_env = NS(num_envs=4, device="cpu", scene=_RiScene(robot=ri_robot))
        ri_scfg = NS(name="contact_forces", body_ids=[0, 1, 2, 3])
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([True, True, True, False])):
            ri_loss = mdp_terms.stair_riser_impact_l2(ri_env, ri_scfg)
        torch.testing.assert_close(ri_loss, torch.tensor([0.0, 0.0, 1.0, 0.0]), atol=1e-5, rtol=0)

        # 3. hip_deviation_l1 deadband_rad=0.010 gives exact zero inside [0.100, 0.120] rad inward adduction
        #    while catching early outward creep well before 0.0 rad and over-inward past 0.16.
        # Inward signs for FR/FL/RR/RL: (-1, +1, +1, -1)
        q_hip = torch.tensor([
            [-0.105, 0.105, 0.115, -0.115],  # all within 0.11 +- 0.010 -> 0.0
            [0.05, -0.05, -0.05, 0.05],      # splayed outward past 0.0 -> strong penalty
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
            h_env, h_cfg, tuck_target_rad=0.11, deadband_rad=FRESH_HIP_DEADBAND_RAD,
            straight_scale=2.5, lateral_std=0.35, l2_scale=4.0, outward_l1_scale=1.5, outward_l2_scale=6.0,
        )
        torch.testing.assert_close(h_loss[0], torch.tensor(0.0), atol=1e-6, rtol=0)
        self.assertGreater(float(h_loss[1]), 1.0)

        # 4. STAIR_STRAIGHT_CMD_PROB forces moving stair & crossfall commands to pure straight (vx, 0, 0).
        scfg = fixture()[2]
        scfg.stair_mid_stop_prob = 0.0
        scfg.stair_maneuver_prob = 0.0
        scfg.stair_slow_creep_prob = 0.0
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

        # 1. regen_bus_power_barrier_l2: zero <=220W tot & <=90W/joint, C1 quadratic-to-linear above knee=1.0,
        #    maintaining live gradient between 1000W and 2000W slams, capped at 120.0.
        tau = torch.tensor([
            [50.0, 50.0, 10.0, 10.0],       # env 0: positive motoring (+500W) -> 0.0
            [-15.0, -15.0, -4.0, -4.0],     # env 1: gentle braking (200W <=220, max 60<=90) -> 0.0
            [-40.0, -40.0, -12.0, -12.0],   # env 2: 560W tot + 2*160W + 2*120W
            [-100.0, 0.0, 0.0, 0.0],        # env 3: 1000W single-joint slam (unsaturated!)
            [-200.0, 0.0, 0.0, 0.0],        # env 4: 2000W single-joint slam (strictly > env 3 + 30!)
            [-300.0, -300.0, -50.0, -50.0], # env 5: massive 7000W slam -> clamped at 120.0
        ])
        vel = torch.tensor([
            [4.0, 4.0, 10.0, 10.0],
            [4.0, 4.0, 10.0, 10.0],
            [4.0, 4.0, 10.0, 10.0],
            [10.0, 0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0, 10.0],
        ])
        r_env = NS(scene={"robot": NS(data=NS(applied_torque=NS(torch=tau), joint_vel=NS(torch=vel)))})
        r_cfg = SceneEntityCfg("robot")
        r_cfg.joint_ids = [0, 1, 2, 3]
        reg = mdp_terms.regen_bus_power_barrier_l2(r_env, r_cfg)
        torch.testing.assert_close(reg[:2], torch.zeros(2), atol=1e-6, rtol=0)
        x_tot2 = (560.0 - 220.0) / 150.0
        x_j160 = (160.0 - 90.0) / 70.0
        x_j120 = (120.0 - 90.0) / 70.0
        x_ovp2 = max(0.0, (560.0 - 440.0) / 130.0)
        exp2 = (2.0 * x_tot2 - 1.0) + 2.0 * (x_j160 ** 2) + 2.0 * (x_j120 ** 2) + 1.8 * (x_ovp2 ** 2)
        torch.testing.assert_close(reg[2], torch.tensor(exp2), atol=1e-4, rtol=0)
        self.assertGreater(float(reg[4]), float(reg[3]) + 30.0)
        self.assertLess(float(reg[4]), 140.0)
        torch.testing.assert_close(reg[5], torch.tensor(140.0), atol=1e-5, rtol=0)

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

    def test_v0013_stairs_down_stall_creep_transient_grace_and_short_stair_approach(self):
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms
        from thunder_lab3.tasks.thunder.mdp.randomization import randomize_motor_strength
        from isaaclab.managers import EventTermCfg, SceneEntityCfg
        from tests.test_commands import fixture

        # 1. stair_stall_penalty_l2 covers STAIRS_DOWN + slow creep (0.15 m/s) + 0.40s post-reversal grace.
        self.assertIn("pyramid_stairs", mdp_terms.STAIRS_DOWN_TERRAINS)
        self.assertIn("wide_stairs_down", mdp_terms.STAIRS_DOWN_TERRAINS)
        cmd = torch.tensor([
            [0.65, 0.0, 0.0],  # env 0: stairs_down retreating (-0.10 m/s) -> >1.0 wrong-sign retreat penalty (1.558)
            [0.15, 0.0, 0.0],  # env 1: slow creep stalled (0.0 m/s) -> full 1.0 penalty
            [0.15, 0.0, 0.0],  # env 2: slow creep moving (+0.125 m/s >= 0.120) -> 0.0
            [-0.65, 0.0, 0.0], # env 3: mid-reversal turnaround (timer=1.30 -> within 0.40s grace) -> 0.0
        ])
        vel = torch.tensor([
            [-0.10, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.125, 0.0, 0.0],
            [0.50, 0.0, 0.0],
        ])
        grav = torch.tensor([[0.0, 0.0, -1.0]] * 4)
        ep_len = torch.tensor([60, 60, 60, 60], dtype=torch.long)
        timer = torch.tensor([0.0, 0.0, 0.0, 1.30])
        robot = NS(data=NS(root_lin_vel_b=NS(torch=vel), projected_gravity_b=NS(torch=grav)))
        cmd_term = NS(transient_timer=timer)
        env = NS(
            num_envs=4,
            device="cpu",
            episode_length_buf=ep_len,
            scene={"robot": robot},
            command_manager=NS(get_command=lambda _: cmd, get_term=lambda _: cmd_term),
        )
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(4, dtype=torch.bool)):
            loss = mdp_terms.stair_stall_penalty_l2(env)
        exp_retreat = ((STAIR_STALL_TARGET_PROGRESS_RATIO * 0.65 + 0.10) / (STAIR_STALL_TARGET_PROGRESS_RATIO * 0.65)) ** 2
        torch.testing.assert_close(loss, torch.tensor([exp_retreat, 1.0, 0.0, 0.0]), atol=1e-5, rtol=0)

        # 2. Short approach schedule bypasses 10s lock on early stair starts & keeps corridor start vx >= 0.
        torch.manual_seed(19)
        tcfg = fixture()[2]
        tcfg.enable_aggressive_bursts = True
        tcfg.aggressive_burst_min_speed_iter = 0.0
        tcfg.stair_maneuver_prob = 1.0
        tcfg.stair_mid_stop_prob = 0.0
        tcfg.stair_slow_creep_prob = 0.0
        term, tenv, _ = fixture(("wide_stairs_down",) * 16, counter=2400, cfg=tcfg)
        tenv.episode_length_buf[:] = 0
        term._resample(list(range(16)))
        self.assertTrue(bool((term.velocity_command_b[:, 0] >= 0.0).all()))
        moving = torch.linalg.vector_norm(term.velocity_command_b[:, :2], dim=1) > 0.1
        self.assertTrue(bool(moving.any()))
        self.assertTrue(bool((term.time_left[moving] <= 4.21).all()))
        self.assertTrue(bool((term.time_left[moving] >= 2.19).all()))
        # Scheduled short-approach envs mark pending_stair_maneuver and fire deterministically at ep_len >= 80
        # without double-rolling p^2; steady non-maneuver corridor resamples never keep -vx into the back cliff.
        self.assertTrue(bool(term.pending_stair_maneuver[moving].all()))
        tcfg.stair_maneuver_prob = 0.01
        tenv.episode_length_buf[:] = 120
        term.had_stair_maneuver[:] = False
        term._resample(list(range(16)))
        self.assertTrue(bool(term.had_stair_maneuver[moving].all()))
        self.assertFalse(bool(term.pending_stair_maneuver.any()))
        # Non-maneuver corridor steady resample at ep_len=200 keeps vx >= 0 even past rel_x=2.5m
        tcfg.stair_maneuver_prob = 0.0
        tenv.episode_length_buf[:] = 200
        term._resample(list(range(16)))
        self.assertTrue(bool((term.velocity_command_b[:, 0] >= 0.0).all()))

        # 3. randomize_motor_strength couples undervoltage sag (<1.0) to leg actuator_velocity_limit.
        act = NS(
            is_implicit_model=False,
            joint_indices=torch.tensor([0, 1]),
            actuator_effort_limit=torch.full((4, 2), 120.0),
            _saturation_effort=torch.full((4, 2), 160.0),
            actuator_velocity_limit=torch.full((4, 2), 15.0),
            _vel_at_effort_lim=torch.full((4, 2), 26.25),
        )
        class _ActDict(dict):
            _group_joint_indices = {"legs": torch.tensor([0, 1])}
        asset = NS(num_instances=4, num_joints=2, device="cpu", actuators=_ActDict(legs=act), data=NS())
        renv = NS(scene={"robot": asset})
        acfg = SceneEntityCfg("robot")
        acfg.joint_ids = torch.tensor([0, 1])
        ecfg = EventTermCfg(
            func=randomize_motor_strength,
            mode="reset",
            params={"asset_cfg": acfg, "effort_distribution_params": (0.70, 0.80), "operation": "scale", "distribution": "uniform"},
        )
        rterm = randomize_motor_strength(ecfg, renv)
        rterm(renv, torch.tensor([0, 1, 2, 3]), acfg, (0.70, 0.80))
        self.assertTrue(bool((act.actuator_effort_limit <= 96.01).all()))
        self.assertTrue(bool((act.actuator_velocity_limit <= 12.01).all()))
        self.assertTrue(bool((act.actuator_velocity_limit >= 11.24).all()))

    def test_v0013b_flat_heat_wheel_fight_stair_spot_yaw_trot_and_base_contact(self):
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 1. terrain_aware_leg_torques_l2: 3x on flat straight steady cruise, 1x on stairs/turns/braking/launches.
        tau_leg = torch.full((4, 8), 10.0)  # raw sum_sq = 800
        cmd = torch.tensor([
            [2.0, 0.0, 0.0],   # env 0: flat straight steady -> 3x = 2400
            [2.0, 0.0, 0.0],   # env 1: flat braking transient (timer > 0) -> 1x = 800
            [0.0, 0.0, 1.5],   # env 2: flat pure yaw -> ~1x
            [0.8, 0.0, 0.0],   # env 3: stairs straight -> 1x = 800
        ])
        timer = torch.tensor([0.0, 1.0, 0.0, 0.0])
        env = NS(
            num_envs=4,
            device="cpu",
            scene={"robot": NS(data=NS(applied_torque=NS(torch=tau_leg)))},
            command_manager=NS(get_command=lambda _: cmd, get_term=lambda _: NS(transient_timer=timer)),
        )
        lcfg = SceneEntityCfg("robot")
        lcfg.joint_ids = list(range(8))
        flat_mask = torch.tensor([True, True, True, False])
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=flat_mask):
            leg_cost = mdp_terms.terrain_aware_leg_torques_l2(env, lcfg)
        torch.testing.assert_close(leg_cost[0], torch.tensor(3200.0), atol=1e-4, rtol=0)
        torch.testing.assert_close(leg_cost[1], torch.tensor(800.0), atol=1e-4, rtol=0)
        self.assertLess(float(leg_cost[2]), 850.0)
        torch.testing.assert_close(leg_cost[3], torch.tensor(800.0), atol=1e-4, rtol=0)

        # 2. flat_wheel_torque_fight_l2: 0 on equal forward drive [+2,-2,+2,-2], penalized on RL/RR fighting, 0 on stairs.
        tau_w = torch.tensor([
            [2.0, -2.0, 2.0, -2.0],    # env 0: equal forward drive -> 0.0
            [0.35, -0.62, 1.97, 1.27], # env 1: RL fighting (+1.27 -> -1.27 fwd) -> strong > 4.0
            [0.35, -0.62, 1.97, 1.27], # env 2: transient -> 0.0
            [0.35, -0.62, 1.97, 1.27], # env 3: stairs -> 0.0
        ])
        w_env = NS(
            num_envs=4,
            device="cpu",
            scene={"robot": NS(data=NS(applied_torque=NS(torch=tau_w)))},
            command_manager=NS(get_command=lambda _: torch.tensor([[2.0, 0, 0], [2.0, 0, 0], [2.0, 0, 0], [0.8, 0, 0]]),
                               get_term=lambda _: NS(transient_timer=torch.tensor([0.0, 0.0, 1.0, 0.0]))),
        )
        wcfg = SceneEntityCfg("robot")
        wcfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([True, True, True, False])):
            wf = mdp_terms.flat_wheel_torque_fight_l2(w_env, wcfg)
        torch.testing.assert_close(wf[0], torch.tensor(0.0), atol=1e-6, rtol=0)
        self.assertGreater(float(wf[1]), 4.0)
        torch.testing.assert_close(wf[2:], torch.zeros(2), atol=1e-6, rtol=0)

        # 3. obstacle_trot_cadence activates on pure spot-yaw (0,0,1.2) on BOTH stairs_up and stairs_down.
        forces = torch.zeros(3, 4, 3)
        forces[:, [0, 3], 2] = 100.0  # crisp diagonal trot (FR+RL grounded, FL+RR lifted)
        y_cmds = torch.tensor([[0.0, 0.0, 1.2], [0.0, 0.0, -1.2], [0.0, 0.0, 0.0]])
        t_env = NS(
            num_envs=3,
            device="cpu",
            scene=type("S", (dict,), {"sensors": {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=forces)))}})({}),
            command_manager=NS(get_command=lambda _: y_cmds),
        )
        scfg = SceneEntityCfg("contact_forces")
        scfg.body_ids = [0, 1, 2, 3]
        with patch.object(
            mdp_terms,
            "_terrain_type_mask",
            side_effect=lambda _e, ts: (
                torch.tensor([True, False, True])
                if ts == mdp_terms.CLIMBING_OBSTACLE_TERRAINS
                else (torch.tensor([False, True, False]) if ts == mdp_terms.STAIRS_DOWN_TERRAINS else torch.zeros(3, dtype=torch.bool))
            ),
        ):
            trot = mdp_terms.obstacle_trot_cadence(t_env, scfg)
        torch.testing.assert_close(trot, torch.tensor([1.0, 1.0, 0.0]), atol=1e-6, rtol=0)

        # 4. base_contact: 260 N light graze does NOT kill on pyramid_stairs (threshold=300 N) or
        #    corridors/slopes (340 N), while 320 N kills on pyramid_stairs and 360 N kills on slopes.
        def fake_illegal(_e, thresh, _scfg):
            forces_n = torch.tensor([320.0, 260.0, 360.0, 260.0])
            return forces_n > float(thresh)

        b_env = NS(num_envs=4, device="cpu")
        with patch.object(mdp_terms, "stairs", return_value=torch.tensor([True, False, False, True])), \
                patch.object(mdp_terms, "corridor_stairs", return_value=torch.tensor([False, True, False, False])), \
                patch.object(mdp_terms, "ramp_stairs", return_value=torch.tensor([False, False, False, False])), \
                patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([False, False, True, False])), \
                patch.object(mdp_terms.lab_mdp, "illegal_contact", side_effect=fake_illegal):
            killed = mdp_terms.base_contact(b_env, scfg)
        self.assertEqual(killed.tolist(), [True, False, True, False])

    def test_v0013k_flat_estop_zero_stomp_stair_hold_and_realhw_quality(self):
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            FLAT_STAND_WHEEL_AIR_SCALE,
            FLAT_STAND_WHEEL_AIR_VEL_STD,
            FRESH_JOINT_POS_LIMITS_WEIGHT,
            STAIR_STANDSTILL_HOLD_WEIGHT,
        )
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(FLAT_STAND_WHEEL_AIR_SCALE, 5.0)
        self.assertEqual(FRESH_JOINT_POS_LIMITS_WEIGHT, -2.4)
        self.assertEqual(STAIR_STANDSTILL_HOLD_WEIGHT, -1.5)

        # 1. Flat e-stop zero-stomp: standing low-speed flat lifts get 5x (-5.0/wheel); high-speed braking
        #    decays smoothly to ~1x; moving flat stays 1x; flat pure-yaw keeps 2-wheel trot free; stairs stay 0.
        n = 5
        forces = torch.zeros(n, 4, 3)
        forces[:, [0, 3], 2] = 120.0  # 2 wheels airborne in every env
        cmds = torch.tensor([
            [0.0, 0.0, 0.0],   # env 0: flat standing settled (v=0) -> 2 * 5.0 = 10.0
            [0.0, 0.0, 0.0],   # env 1: flat high-speed braking (v=3.0) -> ~2.0
            [0.8, 0.0, 0.0],   # env 2: flat moving -> 2.0
            [0.0, 0.0, 1.5],   # env 3: flat pure yaw -> 0.0 (2 air allowed)
            [0.0, 0.0, 0.0],   # env 4: stairs_up standing -> 0.0 (handled by stair_standstill_hold_l2)
        ])
        vels = torch.tensor([
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])
        robot = NS(data=NS(root_lin_vel_b=NS(torch=vels)))
        sensor = NS(data=NS(net_normal_forces_w=NS(torch=forces)))
        class _S(dict):
            sensors = {"contact_forces": sensor}
        env = NS(
            num_envs=n,
            device="cpu",
            scene=_S(robot=robot),
            command_manager=NS(get_command=lambda _: cmds),
        )
        scfg = SceneEntityCfg("contact_forces")
        scfg.body_ids = [0, 1, 2, 3]
        flat_mask = torch.tensor([True, True, True, True, False])
        with patch.object(
            mdp_terms,
            "_terrain_type_mask",
            side_effect=lambda _e, ts: flat_mask if "flat" in ts else torch.zeros(n, dtype=torch.bool),
        ):
            air = mdp_terms.smooth_terrain_wheel_airborne(
                env, scfg,
                pure_yaw_allow_air_wheels=2.0,
                flat_stand_scale=FLAT_STAND_WHEEL_AIR_SCALE,
                flat_stand_vel_std=FLAT_STAND_WHEEL_AIR_VEL_STD,
            )
        torch.testing.assert_close(air[0], torch.tensor(10.0), atol=1e-4, rtol=0)
        self.assertLess(float(air[1]), 2.01)
        self.assertGreaterEqual(float(air[1]), 1.99)
        torch.testing.assert_close(air[2], torch.tensor(2.0), atol=1e-4, rtol=0)
        torch.testing.assert_close(air[3], torch.tensor(0.0), atol=1e-5, rtol=0)
        torch.testing.assert_close(air[4], torch.tensor(0.0), atol=1e-5, rtol=0)

        # 2. _flat_steady_straight_gate re-enables immediately once e-stop decelerates < 0.25 m/s even while timer > 0.
        tau_w = torch.tensor([
            [0.35, -0.62, 1.97, 1.27],  # env 0: standing settled (v=0.05, timer=1.0) -> ACTIVE (> 4.0)
            [0.35, -0.62, 1.97, 1.27],  # env 1: still braking fast (v=1.80, timer=1.0) -> 0.0
        ])
        w_cmds = torch.zeros(2, 3)
        w_vels = torch.tensor([[0.05, 0.0, 0.0], [1.80, 0.0, 0.0]])
        w_env = NS(
            num_envs=2,
            device="cpu",
            scene={"robot": NS(data=NS(applied_torque=NS(torch=tau_w), root_lin_vel_b=NS(torch=w_vels)))},
            command_manager=NS(
                get_command=lambda _: w_cmds,
                get_term=lambda _: NS(transient_timer=torch.tensor([1.0, 1.0])),
            ),
        )
        wcfg = SceneEntityCfg("robot")
        wcfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([True, True])):
            wf = mdp_terms.flat_wheel_torque_fight_l2(w_env, wcfg)
        self.assertGreater(float(wf[0]), 4.0)
        torch.testing.assert_close(wf[1], torch.tensor(0.0), atol=1e-6, rtol=0)

        # 3. stair_standstill_hold_l2: stops post-e-stop uphill creep & prolonged wheel hover after 0.45 s grace,
        #    while staying strictly zero during initial 0.45 s settle step, slow creep, spot yaw, flat, and dead-still.
        m = 6
        s_cmds = torch.tensor([
            [0.0, 0.0, 0.0],   # env 0: stairs standstill past grace, creeping 0.08 m/s + 1 wheel airborne -> penalized
            [0.0, 0.0, 0.0],   # env 1: stairs standstill inside 0.45 s settle grace (timer=1.30) -> 0.0
            [0.15, 0.0, 0.0],  # env 2: slow stair creep cmd -> 0.0
            [0.0, 0.0, 1.2],   # env 3: mid-stair spot yaw cmd -> 0.0
            [0.0, 0.0, 0.0],   # env 4: flat standstill -> 0.0
            [0.0, 0.0, 0.0],   # env 5: stairs dead-still, 4 wheels grounded, dq=0 -> 0.0
        ])
        s_vels = torch.tensor([
            [0.08, 0.0, 0.0],
            [0.25, 0.0, 0.0],
            [0.15, 0.0, 0.0],
            [0.05, 0.0, 0.0],
            [0.08, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])
        s_dq = torch.zeros(m, 12)
        s_dq[0, :4] = 2.0
        s_forces = torch.zeros(m, 4, 3)
        s_forces[:, :, 2] = 120.0
        s_forces[0, 1, 2] = 0.0  # 1 wheel hovering
        s_grav = torch.tensor([[0.0, 0.0, -1.0]] * m)
        s_timer = torch.tensor([0.80, 1.30, 0.0, 0.0, 0.0, 0.0])
        s_robot = NS(data=NS(root_lin_vel_b=NS(torch=s_vels), joint_vel=NS(torch=s_dq), projected_gravity_b=NS(torch=s_grav)))
        s_sensor = NS(data=NS(net_normal_forces_w=NS(torch=s_forces)))
        class _SS(dict):
            sensors = {"contact_forces": s_sensor}
        s_env = NS(
            num_envs=m,
            device="cpu",
            episode_length_buf=torch.full((m,), 100, dtype=torch.long),
            scene=_SS(robot=s_robot),
            command_manager=NS(get_command=lambda _: s_cmds, get_term=lambda _: NS(transient_timer=s_timer)),
        )
        lcfg = SceneEntityCfg("robot")
        lcfg.joint_ids = list(range(12))
        stair_mask = torch.tensor([True, True, True, True, False, True])
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=stair_mask):
            hold = mdp_terms.stair_standstill_hold_l2(s_env, lcfg, scfg)
        # env 0: creep=(0.08/0.10)^2=0.64 + air=0.80 + dq=0.015*16=0.24 -> 1.68
        torch.testing.assert_close(hold[0], torch.tensor(1.68), atol=1e-4, rtol=0)
        torch.testing.assert_close(hold[1:], torch.zeros(5), atol=1e-6, rtol=0)

    def test_v0013l_anti_misstep_moving_stair_yaw_and_hip_lift_unlock(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_apply, quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.config import (
            FRESH_HEIGHT_STAIR_YAW_UP_BONUS_M,
            FRESH_HIP_STAIR_YAW_SCALE,
            FRESH_HIP_STAIR_YAW_WALL_SCALE,
            FRESH_STAIR_YAW_MAX_ROLL_DEG,
            PURE_YAW_STAIR_MAX_LIFT_M,
            PURE_YAW_STAIR_MOVING_SCALE,
            PURE_YAW_STAIR_TARGET_LIFT_M,
            STAIR_MISSTEP_FRONT_PAIR_PENALTY,
            STAIR_NORMAL_REALIGN_PROB,
            TRACK_YAW_STAIR_MOVING_SCALE,
            YAW_STALL_STAIR_MOVING_SCALE,
            sample_stair_maneuver_commands,
        )
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 0. Key v0.0.13l/m structural constants
        self.assertEqual(STAIR_NORMAL_REALIGN_PROB, 0.0)
        self.assertEqual(FRESH_STAIR_YAW_MAX_ROLL_DEG, 13.5)

        # 1. stair_misstep_guard_l2: zero on diagonal 1001 climbing (<=0.34s), flat, and standstill;
        #    penalizes 0011 double-front-air on stairs_up, >=3 wheels air, and prolonged >0.34s hover.
        m_cmds = torch.tensor([
            [0.7, 0.0, 0.0],  # env 0: stairs_up, clean diagonal 1001, air_time=0.20s -> 0.0
            [0.7, 0.0, 0.0],  # env 1: stairs_up, 0011 double-front-air, air_time=0.20s -> front_pair_penalty (0.60)
            [0.7, 0.0, 0.0],  # env 2: stairs_up, 3 wheels air (0001) + 0011 -> 1.0 + 0.60 = 1.60
            [0.7, 0.0, 0.0],  # env 3: stairs_up, FR dangling 0.64s (excess 0.30/0.15=2 -> 4.0) -> 4.0
            [0.0, 0.0, 0.0],  # env 4: stairs_up standstill -> 0.0
            [0.7, 0.0, 0.0],  # env 5: flat, 0000 all air -> 0.0
        ])
        m_forces = torch.zeros(6, 4, 3)
        m_forces[0, [0, 3], 2] = 120.0   # diagonal 1001
        m_forces[1, [2, 3], 2] = 120.0   # 0011 double-front airborne
        m_forces[2, [3], 2] = 120.0      # 3 wheels airborne
        m_forces[3, [1, 2, 3], 2] = 120.0  # only FR airborne
        m_forces[4, :, 2] = 0.0
        m_forces[5, :, 2] = 0.0
        m_air_t = torch.full((6, 4), 0.20)
        m_air_t[3, 0] = 0.64  # FR dangling 0.64s (> 0.34s)
        m_grav = torch.tensor([[0.0, 0.0, -1.0]] * 6)
        m_sensor = NS(data=NS(net_normal_forces_w=NS(torch=m_forces), current_air_time=NS(torch=m_air_t)))
        class _MS(dict):
            sensors = {"contact_forces": m_sensor}
        m_env = NS(
            num_envs=6, device="cpu",
            scene=_MS(robot=NS(data=NS(projected_gravity_b=NS(torch=m_grav)))),
            command_manager=NS(get_command=lambda _: m_cmds),
        )
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        def _up_only(_e, ts):
            if ts == mdp_terms.STAIRS_UP_TERRAINS:
                return torch.tensor([True, True, True, True, True, False])
            return torch.zeros(6, dtype=torch.bool)
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_up_only):
            mg = mdp_terms.stair_misstep_guard_l2(m_env, wcfg)
        torch.testing.assert_close(mg[0], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(mg[1], torch.tensor(STAIR_MISSTEP_FRONT_PAIR_PENALTY), atol=1e-5, rtol=0)
        torch.testing.assert_close(mg[2], torch.tensor(1.0 + STAIR_MISSTEP_FRONT_PAIR_PENALTY), atol=1e-5, rtol=0)
        torch.testing.assert_close(mg[3], torch.tensor(4.0), atol=1e-5, rtol=0)
        torch.testing.assert_close(mg[4:], torch.zeros(2), atol=1e-6, rtol=0)

        # 2. track_ang_vel_z_dual_exp & yaw_stall_penalty_l2 both activate strongly on MOVING stair turns
        #    while keeping flat running turns exempt from yaw_stall.
        y_cmds = torch.tensor([
            [0.55, 0.0, 1.0],  # env 0: stairs moving turn (vx=0.55, wz=+1.0)
            [0.55, 0.0, 1.0],  # env 1: flat running turn (vx=0.55, wz=+1.0)
            [0.00, 0.0, 1.0],  # env 2: stairs pure spot yaw
        ])
        y_ang = torch.tensor([[0.0, 0.0, 0.10], [0.0, 0.0, 0.10], [0.0, 0.0, 0.10]])
        y_grav = torch.tensor([[0.0, 0.0, -1.0]] * 3)
        y_env = NS(
            num_envs=3, device="cpu",
            episode_length_buf=torch.full((3,), 50, dtype=torch.long),
            scene={"robot": NS(data=NS(root_ang_vel_b=NS(torch=y_ang), projected_gravity_b=NS(torch=y_grav)))},
            command_manager=NS(get_command=lambda _: y_cmds, get_term=lambda _: NS(transient_timer=torch.zeros(3))),
        )
        st_m = torch.tensor([True, False, True])
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=st_m):
            tr = mdp_terms.track_ang_vel_z_dual_exp(y_env)
            ys = mdp_terms.yaw_stall_penalty_l2(y_env)
        torch.testing.assert_close(tr[0] / tr[1], torch.tensor(TRACK_YAW_STAIR_MOVING_SCALE / 1.85), atol=1e-4, rtol=0)
        self.assertGreater(float(tr[2]), float(tr[0]))
        self.assertGreater(float(ys[0]), 0.5 * YAW_STALL_STAIR_MOVING_SCALE)
        self.assertGreater(float(ys[1]), 0.5 * 4.2)

        # 3. hip_deviation_l1 unlocks outward +-0.40 rad hip swing on stair turns (0.15x wall, 0.35x scale)
        #    while preserving 100% outward wall on flat turns.
        q_splay = torch.tensor([[0.40, -0.40, -0.40, 0.40]] * 2)  # splayed outward
        q_def = torch.tensor([[-0.12, 0.12, 0.12, -0.12]] * 2)
        h_cmds = torch.tensor([[0.55, 0.0, 1.0], [0.55, 0.0, 1.0]])
        h_env = NS(
            num_envs=2, device="cpu",
            scene={"robot": NS(
                joint_names=["fr_hip_joint", "fl_hip_joint", "rr_hip_joint", "rl_hip_joint"],
                data=NS(joint_pos=NS(torch=q_splay), default_joint_pos=NS(torch=q_def)),
            )},
            command_manager=NS(get_command=lambda _: h_cmds),
        )
        hcfg = SceneEntityCfg("robot"); hcfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([True, False])):
            hc = mdp_terms.hip_deviation_l1(
                h_env, hcfg, tuck_target_rad=0.08, deadband_rad=0.05, lateral_std=0.35,
                straight_scale=2.5, l2_scale=2.0, outward_l1_scale=1.5, outward_l2_scale=6.0,
                over_inward_rad=0.14, over_inward_l2_scale=4.0,
                stair_yaw_wall_scale=FRESH_HIP_STAIR_YAW_WALL_SCALE,
                stair_yaw_scale=FRESH_HIP_STAIR_YAW_SCALE,
            )
        # Stair turn hip cost must be <25% of flat turn cost for wide 0.40 rad outward swing
        self.assertLess(float(hc[0]), 0.25 * float(hc[1]))

        # 4. PureYawTrotRhythm unlocks 18-26 cm lift gradient on stairs (20 cm strictly beats 7 cm)
        #    AND activates on moving stair turns (vx=0.55, wz=1.0).
        py_forces = torch.zeros(3, 4, 3); py_forces[:, [1, 2], 2] = 100.0
        rq = quat_from_euler_xyz(torch.zeros(3), torch.full((3,), math.radians(-25.0)), torch.zeros(3))
        wb = torch.tensor([
            [[0.30, -0.22, -0.25], [0.30, 0.22, -0.45], [-0.30, -0.22, -0.45], [-0.30, 0.22, -0.25]],  # 20cm lift (spot yaw)
            [[0.30, -0.22, -0.38], [0.30, 0.22, -0.45], [-0.30, -0.22, -0.45], [-0.30, 0.22, -0.38]],  # 7cm lift (spot yaw)
            [[0.30, -0.22, -0.25], [0.30, 0.22, -0.45], [-0.30, -0.22, -0.45], [-0.30, 0.22, -0.25]],  # 20cm lift (moving turn!)
        ])
        ww = quat_apply(rq[:, None, :].expand(-1, 4, -1).reshape(-1, 4), wb.reshape(-1, 3)).reshape(3, 4, 3)
        py_sensor = NS(
            data=NS(net_normal_forces_w=NS(torch=py_forces), last_air_time=NS(torch=torch.zeros(3, 4))),
            compute_first_contact=lambda dt: torch.zeros(3, 4, dtype=torch.bool),
        )
        py_robot = NS(data=NS(
            root_ang_vel_b=NS(torch=torch.tensor([[0.0, 0.0, 0.8]] * 3)),
            root_pos_w=NS(torch=torch.zeros(3, 3)), root_quat_w=NS(torch=rq),
            body_pos_w=NS(torch=ww), projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 3)),
        ))
        py_cmds = torch.tensor([[0.0, 0.0, 1.2], [0.0, 0.0, 1.2], [0.55, 0.0, 1.0]])
        py_env = NS(
            num_envs=3, device="cpu", step_dt=0.02,
            scene=type("S", (dict,), {"sensors": {"contact_forces": py_sensor}})(robot=py_robot),
            command_manager=NS(get_command=lambda _: py_cmds),
        )
        py_term = mdp_terms.PureYawTrotRhythm(NS(params={}), py_env)
        acfg_p = NS(name="robot", body_ids=[0, 1, 2, 3])
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(3, dtype=torch.bool)):
            py_r = py_term(
                py_env, acfg_p, wcfg,
                stair_target_lift_m=PURE_YAW_STAIR_TARGET_LIFT_M,
                stair_max_lift_m=PURE_YAW_STAIR_MAX_LIFT_M,
                stair_moving_scale=PURE_YAW_STAIR_MOVING_SCALE,
            )
        # 20cm lift strictly beats 7cm lift (was tied at 1.0 under old 6.5cm cap!), and moving turn gets >0.5 reward
        self.assertGreater(float(py_r[0]), 1.6 * float(py_r[1]))
        self.assertGreater(float(py_r[2]), 0.50)

        # 5. HeightReference up_bonus allows +5 cm extra upward clearance on stair turns while still penalizing sag.
        href = mdp_terms.HeightReference(2, "cpu", torch.float32, 0.02, mdp_terms.HeightOptions(0.45, 0.02, 2.0, 0.15))
        # env 0: height=0.51 (+6cm above 0.45 -> within 0.02+0.05=0.07 up_bonus -> 0.0!)
        # env 1: height=0.39 (-6cm below 0.45 -> sag still penalized by (0.06-0.02)^2 = 0.0016!)
        h_cost = href.step(
            torch.tensor([0.51, 0.39]),
            torch.zeros(2, 4),
            up_bonus=torch.tensor([FRESH_HEIGHT_STAIR_YAW_UP_BONUS_M, FRESH_HEIGHT_STAIR_YAW_UP_BONUS_M]),
        )
        torch.testing.assert_close(h_cost[0], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(h_cost[1], torch.tensor(0.04 ** 2), atol=1e-6, rtol=0)

        # 6. sample_stair_maneuver_commands covers gentle micro-yaw (0.45-0.80) and active S-turn moving curves.
        torch.manual_seed(42)
        prev = torch.tensor([[0.65, 0.0, +0.80]] * 2000)
        rng = torch.tensor([[[-0.75, 1.0], [-0.5, 0.5], [-1.4, 1.4]]] * 2000)
        samp = sample_stair_maneuver_commands(prev, rng)
        spot_micro = (samp[:, 0].abs() < 1e-4) & (samp[:, 2].abs() >= 0.44) & (samp[:, 2].abs() <= 0.81)
        moving_curve = (samp[:, 0].abs() >= 0.34) & (samp[:, 2] <= -0.44)  # flipped sign from +0.80 -> S-curve!
        self.assertGreater(int(spot_micro.sum()), 120)
        self.assertGreater(int(moving_curve.sum()), 300)

    def test_v0013m_downhill_shove_emergency_release_and_stair_yaw_polish(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            PURE_YAW_STAIR_TARGET_LIFT_M,
            STAIR_MISSTEP_FRONT_PAIR_PENALTY,
            STAIR_STRAIGHT_ALIGN_BONUS_WEIGHT,
            STAIRS_DOWN_EMERGENCY_PITCH_DEG,
        )
        from thunder_lab3.tasks.thunder.dynamic_sampler import compute_dynamic_weights_from_eval
        from thunder_lab3.tasks.thunder.mdp import randomization as mdp_rand
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(STAIRS_DOWN_EMERGENCY_PITCH_DEG, 33.0)
        self.assertEqual(STAIR_STRAIGHT_ALIGN_BONUS_WEIGHT, 0.85)
        self.assertEqual(PURE_YAW_STAIR_TARGET_LIFT_M, 0.22)

        # 1. stairs_down_soft_descent attenuates BOTH vz_cost and leg_vel_cost at 54 deg nose-dive
        #    while keeping full penalty at 25 deg normal descent.
        n = 2
        forces = torch.zeros(n, 4, 3)
        forces[:, :, 2] = 120.0
        vels = torch.tensor([[1.4, 0.0, -1.5], [1.4, 0.0, -1.5]])  # fast downward catch vz=-1.5
        ang = torch.zeros(n, 3)
        dq = torch.full((n, 8), 12.5)
        p_norm = math.radians(25.0)
        p_emerg = math.radians(57.0)
        grav = torch.tensor([
            [math.sin(p_norm), 0.0, -math.cos(p_norm)],
            [math.sin(p_emerg), 0.0, -math.cos(p_emerg)],
        ])
        robot = NS(data=NS(
            root_lin_vel_b=NS(torch=vels),
            root_ang_vel_b=NS(torch=ang),
            joint_vel=NS(torch=dq),
            projected_gravity_b=NS(torch=grav),
        ))
        sensor = NS(data=NS(net_normal_forces_w=NS(torch=forces)))
        class _SD(dict):
            sensors = {"contact_forces": sensor}
        sd_env = NS(num_envs=n, device="cpu", scene=_SD(robot=robot))
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        lcfg = SceneEntityCfg("robot"); lcfg.joint_ids = list(range(8))
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(n, dtype=torch.bool)):
            sd_cost = mdp_terms.stairs_down_soft_descent(sd_env, wcfg, asset_cfg=lcfg)
        self.assertGreater(float(sd_cost[0]), 5.0)
        torch.testing.assert_close(sd_cost[1], torch.tensor(0.0), atol=1e-5, rtol=0)

        # 2. regen_bus_power_barrier_l2 relaxes stairs_down_transient_scale (1.50 -> 1.00) at 56 deg nose-dive
        tau_r = torch.zeros(2, 16); vel_r = torch.zeros(2, 16)
        tau_r[:, 2] = -50.0; vel_r[:, 2] = 8.0  # 400 W regen (> 250 W bus & > 90 W joint)
        r_env = NS(
            num_envs=2, device="cpu",
            scene={"robot": NS(data=NS(applied_torque=NS(torch=tau_r), joint_vel=NS(torch=vel_r), projected_gravity_b=NS(torch=grav)))},
            command_manager=NS(get_term=lambda _: NS(transient_timer=torch.zeros(2))),
        )
        acfg_all = SceneEntityCfg("robot"); acfg_all.joint_ids = list(range(16))
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(2, dtype=torch.bool)):
            reg_c = mdp_terms.regen_bus_power_barrier_l2(r_env, acfg_all)
        torch.testing.assert_close(reg_c[0] / reg_c[1], torch.tensor(1.55), atol=1e-4, rtol=0)

        # 3. stair_riser_impact_l2 exempts moving stair turns (|cmd_wz| >= 0.25), and
        #    stair_misstep_guard_l2 exempts 0011 front_pair_air ONLY on pure spot yaw (keeps straight blocked).
        ri_forces = torch.zeros(3, 4, 3)
        ri_forces[:, 0, 0] = 600.0  # horizontal riser contact > 300 N
        ri_cmds = torch.tensor([[0.7, 0.0, 0.0], [0.55, 0.0, 0.8], [0.0, 0.0, 1.2]])
        ri_env = NS(
            num_envs=3, device="cpu",
            scene=type("S", (dict,), {"sensors": {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=ri_forces)))}})(
                robot=NS(data=NS(projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 3))))
            ),
            command_manager=NS(get_command=lambda _: ri_cmds),
        )
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(3, dtype=torch.bool)):
            ri = mdp_terms.stair_riser_impact_l2(ri_env, wcfg)
        self.assertGreater(float(ri[0]), 1.0)
        torch.testing.assert_close(ri[1:], torch.zeros(2), atol=1e-6, rtol=0)

        mg_forces = torch.zeros(2, 4, 3)
        mg_forces[:, [2, 3], 2] = 120.0  # 0011 double-front airborne
        mg_cmds = torch.tensor([[0.7, 0.0, 0.0], [0.0, 0.0, 1.2]])
        mg_env = NS(
            num_envs=2, device="cpu",
            scene=type("S", (dict,), {"sensors": {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=mg_forces), current_air_time=NS(torch=torch.full((2, 4), 0.15))))}})(
                robot=NS(data=NS(projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 2))))
            ),
            command_manager=NS(get_command=lambda _: mg_cmds),
        )
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(2, dtype=torch.bool) if ts == mdp_terms.STAIRS_UP_TERRAINS else torch.zeros(2, dtype=torch.bool)):
            mg = mdp_terms.stair_misstep_guard_l2(mg_env, wcfg)
        torch.testing.assert_close(mg[0], torch.tensor(STAIR_MISSTEP_FRONT_PAIR_PENALTY), atol=1e-5, rtol=0)
        torch.testing.assert_close(mg[1], torch.tensor(0.0), atol=1e-5, rtol=0)

        # 4. push_stair_shove downhill distribution covers full C8_02 envelope (+1.63 m/s & +2.5 rad/s pitch whip).
        torch.manual_seed(7)
        written = {}
        vel_init = torch.zeros(512, 6)
        quat_init = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 512)
        p_asset = NS(
            device="cpu",
            data=NS(root_vel_w=NS(torch=vel_init), root_quat_w=NS(torch=quat_init)),
            write_root_velocity_to_sim_index=lambda root_velocity, env_ids: written.update({"v": root_velocity}),
        )
        p_env = NS(num_envs=512, device="cpu", episode_length_buf=torch.full((512,), 100, dtype=torch.long), scene={"robot": p_asset})
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(512, dtype=torch.bool) if ts == mdp_terms.STAIRS_DOWN_TERRAINS else torch.zeros(512, dtype=torch.bool)):
            mdp_rand.push_stair_shove(p_env, None, down_prob=1.0, up_prob=0.0)
        self.assertGreater(float(written["v"][:, 0].max()), 1.65)
        self.assertGreater(float(written["v"][:, 4].max()), 2.50)

        # 5. dynamic_sampler enforces flat >= 1.18 floor when stairs are boosted & decouples c8_02_status from regen relaxation.
        dyn = compute_dynamic_weights_from_eval({
            "up17_080_y": 0.22,
            "c8_02_status": "FAIL_FALL",
            "s2_reg_w": 730.0,
            "dn17_095_vx": 0.52,
            "flat_heat_10": 900.0,
            "flat_heat_20": 1400.0,
        })
        self.assertGreaterEqual(dyn["terrain_multipliers"]["flat"], 1.18 - 1e-6)
        self.assertGreater(dyn["terrain_multipliers"]["pyramid_stairs"], 1.50)
        self.assertGreater(dyn["reward_multipliers"]["regen_bus_power_barrier_l2"], 1.0)

    def test_v0013n_sustained_shove_anti_endo_and_vy_crab_guard(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.config import (
            STAIR_STRAIGHT_VY_DEADBAND_MPS,
            STAIR_STRAIGHT_VY_L1_WEIGHT,
            STAIR_STRAIGHT_VY_WEIGHT,
            STAIRS_DOWN_ENDO_FLIP_TILT_DEG,
        )
        from thunder_lab3.tasks.thunder.mdp import randomization as mdp_rand
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(STAIRS_DOWN_ENDO_FLIP_TILT_DEG, 68.0)
        self.assertEqual(STAIR_STRAIGHT_VY_L1_WEIGHT, 1.8)
        self.assertEqual(STAIR_STRAIGHT_VY_WEIGHT, 10.0)

        # 1. Sustained downhill shove schedules 15-23 steps and applies continuous dvx/dwy ticks until reset/expiry.
        torch.manual_seed(11)
        vel_state = torch.zeros(64, 6)
        quat_state = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 64)
        def _write_vel(root_velocity, env_ids):
            vel_state[env_ids] = root_velocity
        p_asset = NS(
            device="cpu",
            data=NS(root_vel_w=NS(torch=vel_state), root_quat_w=NS(torch=quat_state)),
            write_root_velocity_to_sim_index=_write_vel,
        )
        p_env = NS(
            num_envs=64, device="cpu", step_dt=0.02,
            episode_length_buf=torch.full((64,), 100, dtype=torch.long),
            scene={"robot": p_asset},
        )
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(64, dtype=torch.bool) if ts == mdp_terms.STAIRS_DOWN_TERRAINS else torch.zeros(64, dtype=torch.bool)):
            mdp_rand.push_stair_shove(p_env, None, down_prob=1.0, up_prob=0.0)
        buf = p_env._thunder_sustained_shove
        sus_ids = torch.nonzero(buf["steps"] > 0, as_tuple=False).flatten()
        self.assertGreater(len(sus_ids), 10)
        self.assertTrue(bool((buf["steps"][sus_ids] >= 15).all()))
        before_vx = vel_state[sus_ids, 0].clone()
        before_wy = vel_state[sus_ids, 4].clone()
        mdp_rand.apply_sustained_stair_shove(p_env, None)
        self.assertTrue(bool((vel_state[sus_ids, 0] > before_vx + 0.06).all()))
        self.assertTrue(bool((vel_state[sus_ids, 4] > before_wy + 0.10).all()))
        # Resetting episode clears sustained shove cleanly
        p_env.episode_length_buf[:] = 0
        mdp_rand.apply_sustained_stair_shove(p_env, None)
        self.assertEqual(int(p_env._thunder_sustained_shove["steps"].sum().item()), 0)

        # 2. stairs_down_soft_descent anti-endo front-wheel brake guard penalizes reverse lock [-6,+8]
        #    during a 42 deg nose-dive shove while paying zero when front wheels roll forward [+8,-8].
        p42 = math.radians(42.0)
        forces = torch.zeros(2, 4, 3); forces[:, :, 2] = 120.0
        vels = torch.tensor([[1.4, 0.0, -0.1], [1.4, 0.0, -0.1]])
        ang = torch.tensor([[0.0, 1.8, 0.0], [0.0, 1.8, 0.0]])
        # Joint layout: 0..3 wheels [FR(+1), FL(-1), RR(+1), RL(-1)]
        dq = torch.tensor([
            [-6.0, +8.0, 0.0, 0.0],  # env 0: FR & FL spinning BACKWARD during nose-dive -> strong penalty!
            [+8.0, -8.0, 0.0, 0.0],  # env 1: FR & FL rolling FORWARD under CG -> 0 endo penalty!
        ])
        grav = torch.tensor([[math.sin(p42), 0.0, -math.cos(p42)]] * 2)
        sd_env = NS(
            num_envs=2, device="cpu",
            scene=type("S", (dict,), {"sensors": {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=forces)))}})(
                robot=NS(data=NS(root_lin_vel_b=NS(torch=vels), root_ang_vel_b=NS(torch=ang), joint_vel=NS(torch=dq), projected_gravity_b=NS(torch=grav)))
            ),
        )
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        wh_cfg = SceneEntityCfg("robot"); wh_cfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(2, dtype=torch.bool)):
            sd_c = mdp_terms.stairs_down_soft_descent(sd_env, wcfg, wheel_asset_cfg=wh_cfg)
        self.assertGreater(float(sd_c[0]) - float(sd_c[1]), 8.0)

        # 3. stairs_down_endo_flip terminates 70 deg tilt on stairs_down, allows 45 deg descent & 70 deg non-down.
        g_ef = torch.tensor([
            [math.sin(math.radians(70.0)), 0.0, -math.cos(math.radians(70.0))],  # stairs_down 70 deg -> True
            [math.sin(math.radians(45.0)), 0.0, -math.cos(math.radians(45.0))],  # stairs_down 45 deg -> False
            [math.sin(math.radians(70.0)), 0.0, -math.cos(math.radians(70.0))],  # stairs_up 70 deg -> False
        ])
        ef_env = NS(num_envs=3, device="cpu", scene={"robot": NS(data=NS(projected_gravity_b=NS(torch=g_ef)))})
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([True, True, False])):
            ef = mdp_terms.stairs_down_endo_flip(ef_env)
        self.assertEqual(ef.tolist(), [True, False, False])

        # 4. StairStraightCourse L1 vy crab guard penalizes steady -0.05 m/s crabbing while keeping <=0.015 m/s free.
        q_zero = quat_from_euler_xyz(torch.zeros(2), torch.zeros(2), torch.zeros(2))
        sc_env = NS(
            num_envs=2, device="cpu", episode_length_buf=torch.tensor([1, 1], dtype=torch.long),
            scene={"robot": NS(data=NS(
                root_quat_w=NS(torch=q_zero),
                root_lin_vel_b=NS(torch=torch.tensor([[0.8, -0.05, 0.0], [0.8, -0.01, 0.0]])),
                root_ang_vel_b=NS(torch=torch.zeros(2, 3)),
                projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 2)),
            ))},
            command_manager=NS(get_command=lambda _: torch.tensor([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]])),
        )
        sc_term = mdp_terms.StairStraightCourse(NS(params={}), sc_env)
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(2, dtype=torch.bool) if ts != mdp_terms.STAIRS_DOWN_TERRAINS else torch.zeros(2, dtype=torch.bool)):
            sc_c = sc_term(sc_env, normal_realign_prob=0.0, stairs_down_scale=1.0)
        exp_crab = STAIR_STRAIGHT_VY_L1_WEIGHT * (0.05 - STAIR_STRAIGHT_VY_DEADBAND_MPS) + STAIR_STRAIGHT_VY_WEIGHT * ((0.05 - STAIR_STRAIGHT_VY_DEADBAND_MPS) ** 2)
        torch.testing.assert_close(sc_c[0], torch.tensor(exp_crab), atol=1e-5, rtol=0)
        torch.testing.assert_close(sc_c[1], torch.tensor(0.0), atol=1e-6, rtol=0)

    def test_v0013o_endo_cmd_guard_and_regen_decouple(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            STAIRS_DOWN_ENDO_BRAKE_MAX_PENALTY,
            STAIRS_DOWN_ENDO_BRAKE_MIN_WHEEL_RAD_S,
        )
        from thunder_lab3.tasks.thunder.mdp import randomization as mdp_rand
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(STAIRS_DOWN_ENDO_BRAKE_MIN_WHEEL_RAD_S, 6.5)
        self.assertEqual(STAIRS_DOWN_ENDO_BRAKE_MAX_PENALTY, 20.0)

        # 1. Zero-lag wheel command guard penalizes FR/FL reverse-braking command [-10,+10] (raw [-2,+2])
        #    at 37 deg rising-edge nose-dive (wy=0.90) AND at 42 deg deep pitch even when wy=0.05,
        #    pays 0 for normal slope-parallel S2 descent (35 deg, wy=0.45), and pays 0 when FR/FL command forward [+7,-7].
        p37 = math.radians(37.0)
        p42 = math.radians(42.0)
        p35 = math.radians(35.0)
        forces = torch.zeros(4, 4, 3); forces[:, :, 2] = 120.0
        vels = torch.tensor([[1.1, 0.0, -0.1], [1.1, 0.0, -0.1], [0.65, 0.0, -0.1], [0.9, 0.0, -0.1]])
        ang = torch.tensor([[0.0, 0.90, 0.0], [0.0, 0.90, 0.0], [0.0, 0.45, 0.0], [0.0, 0.05, 0.0]])
        dq = torch.tensor([
            [+5.5, -5.5, 0.0, 0.0],  # env 0: rising-edge 37 deg shove, cmd slams full reverse!
            [+12.0, -12.0, 0.0, 0.0],  # env 1: rising-edge 37 deg shove, cmd rolls forward [+14.0, -14.0] >= vx/R+2 (13.0)
            [-2.0, +2.0, 0.0, 0.0],  # env 2: normal slope-parallel S2 (35 deg, wy=0.45) -> must stay 0!
            [+5.5, -5.5, 0.0, 0.0],  # env 3: deep 42 deg apex (wy=0.05) with reverse cmd -> still guarded!
        ])
        raw_w = torch.tensor([
            [-2.0, +2.0, -5.0, +5.0],  # FR=-10, FL=+10 (both reverse-braking!)
            [+2.8, -2.8, -5.0, +5.0],  # FR=+14.0, FL=-14.0 (vel-adaptive forward catch!), RR/RL rear-anchor free!
            [-1.0, +1.0, 0.0, 0.0],
            [-2.0, +2.0, -5.0, +5.0],  # FR=-10, FL=+10 at 42 deg apex!
        ])
        grav = torch.tensor([
            [math.sin(p37), 0.0, -math.cos(p37)],
            [math.sin(p37), 0.0, -math.cos(p37)],
            [math.sin(p35), 0.0, -math.cos(p35)],
            [math.sin(p42), 0.0, -math.cos(p42)],
        ])
        act_mgr = NS(get_term=lambda name: NS(raw_actions=raw_w, _scale=5.0) if name == "joint_vel" else None)
        sd_env = NS(
            num_envs=4, device="cpu", action_manager=act_mgr,
            scene=type("S", (dict,), {"sensors": {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=forces)))}})(
                robot=NS(data=NS(root_lin_vel_b=NS(torch=vels), root_ang_vel_b=NS(torch=ang), joint_vel=NS(torch=dq), projected_gravity_b=NS(torch=grav)))
            ),
        )
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        wh_cfg = SceneEntityCfg("robot"); wh_cfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(4, dtype=torch.bool)):
            sd_c = mdp_terms.stairs_down_soft_descent(sd_env, wcfg, wheel_asset_cfg=wh_cfg)
        self.assertGreater(float(sd_c[0] - sd_c[1]), 18.0)  # full unclipped rising-edge anti-endo (~20.0)
        self.assertLess(float(sd_c[2]), 0.1)  # normal S2 untouched
        self.assertGreater(float(sd_c[3]), 18.0)  # deep 37 deg apex guarded even when wy=0.05

        # 2. push_stair_shove skips sustained forward shove on downhill spot-yaw (cmd_vx=0) while firing on forward walk (cmd_vx=0.65).
        torch.manual_seed(3)
        vel_state = torch.zeros(32, 6)
        quat_state = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 32)
        cmds = torch.zeros(32, 3)
        cmds[:16, 0] = 0.65  # walking forward downhill
        cmds[16:, 2] = 1.20  # spot-yaw on downhill (cmd_vx=0)
        p_asset = NS(
            device="cpu",
            data=NS(root_vel_w=NS(torch=vel_state), root_quat_w=NS(torch=quat_state)),
            write_root_velocity_to_sim_index=lambda root_velocity, env_ids: None,
        )
        p_env = NS(
            num_envs=32, device="cpu", step_dt=0.02,
            episode_length_buf=torch.full((32,), 100, dtype=torch.long),
            scene={"robot": p_asset},
            command_manager=NS(get_command=lambda _: cmds),
        )
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(32, dtype=torch.bool) if ts == mdp_terms.STAIRS_DOWN_TERRAINS else torch.zeros(32, dtype=torch.bool)):
            mdp_rand.push_stair_shove(p_env, None, down_prob=1.0, up_prob=0.0, sustained_down_prob=1.0)
        sus_steps = p_env._thunder_sustained_shove["steps"]
        self.assertTrue(bool((sus_steps[:16] >= 15).all()))
        self.assertEqual(int(sus_steps[16:].sum().item()), 0)

    def test_v0013p_highspeed_anti_hip_splay_and_posture_twist_guard(self):
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            FLAT_HIGHSPEED_HIP_MIN_SCALE,
            FLAT_MOVE_HIP_OUTWARD_L1_EXTRA,
            FLAT_MOVE_HIP_OUTWARD_L2_EXTRA,
            FRESH_FLAT_HIGHSPEED_POSTURE_SCALE,
            FRESH_FLAT_ORIENTATION_L2_WEIGHT,
            FRESH_SMOOTH_SYMMETRY_HIGHSPEED_FLOOR,
            FRESH_SMOOTH_SYMMETRY_WEIGHT,
        )
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(FLAT_MOVE_HIP_OUTWARD_L1_EXTRA, 3.5)
        self.assertEqual(FLAT_MOVE_HIP_OUTWARD_L2_EXTRA, 20.0)
        self.assertEqual(FLAT_HIGHSPEED_HIP_MIN_SCALE, 2.0)
        self.assertEqual(FRESH_FLAT_ORIENTATION_L2_WEIGHT, -21.0)
        self.assertEqual(FRESH_FLAT_HIGHSPEED_POSTURE_SCALE, 48.0)
        self.assertEqual(FRESH_SMOOTH_SYMMETRY_WEIGHT, -3.80)
        self.assertEqual(FRESH_SMOOTH_SYMMETRY_HIGHSPEED_FLOOR, 0.60)

        # 1. hip_deviation_l1 one-sided flat high-speed outward wall:
        #    env 0: flat vx=3.0, hips splayed +0.20 rad outward -> strong penalty!
        #    env 1: flat vx=3.0, hips tucked +0.08 rad inward -> 0 penalty!
        #    env 2: stairs vx=0.8, hips splayed +0.20 rad -> no extra flat wall!
        #    env 3: flat high-speed cornering vx=2.5, wz=1.2, splayed +0.20 -> keeps >=2.0x scale!
        q_hip = torch.tensor([
            [+0.20, -0.20, -0.20, +0.20],  # all 4 splayed +0.20 outward
            [-0.08, +0.08, +0.08, -0.08],  # all 4 tucked +0.08 inward (exact target)
            [+0.20, -0.20, -0.20, +0.20],  # stairs
            [+0.20, -0.20, -0.20, +0.20],  # flat high-speed cornering
        ])
        cmd_h = torch.tensor([
            [3.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [2.5, 0.0, 1.2],
        ])
        h_env = NS(
            num_envs=4, device="cpu",
            scene={"robot": NS(joint_names=["fr_hip_joint", "fl_hip_joint", "rr_hip_joint", "rl_hip_joint"],
                               data=NS(joint_pos=NS(torch=q_hip), default_joint_pos=NS(torch=torch.zeros_like(q_hip))))},
            command_manager=NS(get_command=lambda _: cmd_h),
        )
        hcfg = SceneEntityCfg("robot"); hcfg.joint_ids = [0, 1, 2, 3]
        flat_m = torch.tensor([True, True, False, True])
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: flat_m if ts == ("flat",) else torch.zeros(4, dtype=torch.bool)):
            hc = mdp_terms.hip_deviation_l1(
                h_env, hcfg, straight_scale=2.5, tuck_target_rad=0.08, deadband_rad=0.05,
                lateral_std=0.35, l2_scale=2.0, outward_l1_scale=1.5, outward_l2_scale=6.0,
                flat_move_outward_l1_extra=FLAT_MOVE_HIP_OUTWARD_L1_EXTRA,
                flat_move_outward_l2_extra=FLAT_MOVE_HIP_OUTWARD_L2_EXTRA,
                flat_highspeed_min_scale=FLAT_HIGHSPEED_HIP_MIN_SCALE,
            )
        self.assertAlmostEqual(float(hc[1]), 0.0, places=6)  # tucked inward = 0 extra cost!
        self.assertGreater(float(hc[0]), float(hc[2]) * 2.0)  # flat moving outward wall >2x stronger than stairs!
        self.assertLess(float(hc[3]), float(hc[0]) * 0.45)  # v0.0.18k unlocks moving arc turns while keeping 35% anti-splay guard
        self.assertGreater(float(hc[3]), 3.0)

        # 2. smooth_leg_symmetry_l2 flat_highspeed_min_gate:
        #    env 0: flat high-speed cornering (vx=2.5, wz=1.2) -> unlocked (< 0.10) in v0.0.18k!
        #    env 1: flat pure in-place yaw (vx=0.0, wz=1.2) -> gate collapses cleanly (< 0.10, trot free!)
        #    env 2: flat high-speed lateral strafe (vx=2.0, vy=0.5) -> strafe stays relaxed (< 0.25)
        q_sym = torch.zeros(3, 12)
        q_sym[:, 1] = 0.40  # asymmetric FR thigh vs FL thigh=0 -> (0.4+0)^2 = 0.16
        cmd_s = torch.tensor([[2.5, 0.0, 1.2], [0.0, 0.0, 1.2], [2.0, 0.5, 0.0]])
        s_env = NS(
            num_envs=3, device="cpu",
            scene={"robot": NS(joint_names=None, data=NS(joint_pos=NS(torch=q_sym)))},
            command_manager=NS(get_command=lambda _: cmd_s),
        )
        scfg = SceneEntityCfg("robot"); scfg.joint_ids = list(range(12))
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(3, dtype=torch.bool)):
            sc = mdp_terms.smooth_leg_symmetry_l2(
                s_env, scfg, lateral_std=0.35, pure_yaw_min_gate=0.0,
                flat_highspeed_min_gate=FRESH_SMOOTH_SYMMETRY_HIGHSPEED_FLOOR,
            )
        self.assertLess(float(sc[0]), 0.10 * 0.16)  # v0.0.18k moving arc turns unlocked!
        self.assertLess(float(sc[1]), 0.10 * 0.16)  # pure yaw unconstrained!
        self.assertLess(float(sc[2]), 0.25 * 0.16)  # lateral strafe relaxed!

        # 3. flat_rolling_posture_l1 flat_highspeed_scale: ramps 20x (@ 0.8 m/s) -> 36x (@ 2.5 m/s), pure yaw stays 1.5x!
        q_pos = torch.full((3, 4), 0.10)
        cmd_p = torch.tensor([[0.8, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 0.0, 1.5]])
        p_env = NS(
            num_envs=3, device="cpu",
            scene={"robot": NS(data=NS(joint_pos=NS(torch=q_pos), default_joint_pos=NS(torch=torch.zeros_like(q_pos))))},
            command_manager=NS(get_command=lambda _: cmd_p),
        )
        pcfg = SceneEntityCfg("robot"); pcfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(3, dtype=torch.bool) if ts == ("flat",) else torch.zeros(3, dtype=torch.bool)):
            pc = mdp_terms.flat_rolling_posture_l1(
                p_env, pcfg, flat_moving_scale=20.0, pure_yaw_scale=1.5,
                flat_highspeed_scale=FRESH_FLAT_HIGHSPEED_POSTURE_SCALE,
            )
        torch.testing.assert_close(pc[0], torch.tensor(20.0 * 0.4), atol=1e-5, rtol=0)
        torch.testing.assert_close(pc[1], torch.tensor(48.0 * 0.4), atol=1e-5, rtol=0)
        torch.testing.assert_close(pc[2], torch.tensor(1.5 * 0.4), atol=1e-5, rtol=0)

    def test_v0013r_stairs_down_anti_rear_drag_and_up_level_posture(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            FRESH_STAIRS_DOWN_POSTURE_SCALE,
            FRESH_STAIRS_DOWN_SYMMETRY_SCALE,
            FRESH_STAIRS_DOWN_WHEEL_AIR_SCALE,
            FRESH_STAIRS_UP_POSTURE_SCALE,
            KNEE_COLLAPSE_STAIRS_DOWN_LEADING_MIN_CALF_RAD,
            KNEE_COLLAPSE_STAIRS_DOWN_SCALE,
            KNEE_COLLAPSE_STAIRS_DOWN_TRAILING_MIN_CALF_RAD,
            KNEE_COLLAPSE_STAIRS_DOWN_TRAILING_THIGH_MARGIN_RAD,
            KNEE_COLLAPSE_STAIRS_UP_MIN_CALF_RAD,
            KNEE_COLLAPSE_STAIRS_UP_SCALE,
            STAIRS_DOWN_EMERGENCY_PITCH_DEG,
            STAIRS_DOWN_MAX_LEG_VEL_RAD_S,
            STAIRS_POSTURE_PITCH_CLAMP_RAD,
            STAIRS_POSTURE_PITCH_COMP_FRONT,
            STAIRS_POSTURE_PITCH_COMP_REAR,
            STAIR_STRAIGHT_ROLL_DEADBAND,
            STAIR_STRAIGHT_ROLL_L1_WEIGHT,
            STAIR_STRAIGHT_ROLL_WEIGHT,
        )
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(KNEE_COLLAPSE_STAIRS_DOWN_TRAILING_MIN_CALF_RAD, 1.30)
        self.assertEqual(KNEE_COLLAPSE_STAIRS_DOWN_LEADING_MIN_CALF_RAD, 1.25)
        self.assertEqual(KNEE_COLLAPSE_STAIRS_DOWN_TRAILING_THIGH_MARGIN_RAD, 0.45)
        self.assertEqual(KNEE_COLLAPSE_STAIRS_DOWN_SCALE, 0.0)
        self.assertEqual(KNEE_COLLAPSE_STAIRS_UP_MIN_CALF_RAD, 1.06)
        self.assertEqual(KNEE_COLLAPSE_STAIRS_UP_SCALE, 0.25)
        self.assertEqual(FRESH_STAIRS_DOWN_POSTURE_SCALE, 0.0)
        self.assertEqual(FRESH_STAIRS_UP_POSTURE_SCALE, 4.5)
        self.assertEqual(STAIRS_POSTURE_PITCH_COMP_FRONT, 0.85)
        self.assertEqual(STAIRS_POSTURE_PITCH_COMP_REAR, 1.00)
        self.assertEqual(FRESH_STAIRS_DOWN_SYMMETRY_SCALE, 0.0)
        self.assertEqual(FRESH_STAIRS_DOWN_WHEEL_AIR_SCALE, 0.0)
        self.assertEqual(STAIRS_DOWN_MAX_LEG_VEL_RAD_S, 5.2)
        self.assertEqual(STAIR_STRAIGHT_ROLL_DEADBAND, 0.030)
        self.assertEqual(STAIR_STRAIGHT_ROLL_L1_WEIGHT, 4.75)
        self.assertEqual(STAIR_STRAIGHT_ROLL_WEIGHT, 48.0)

        # 1. knee_collapse_guard_l2: trailing knee (1.85) + gravity-aligned trailing thigh anti-drag wall
        #    + stairs_up anti-crush knee floor (1.25), all exempt on turns and attenuated above 40 deg emergency pitch.
        jnames = [
            "fr_thigh_joint", "fr_calf_joint", "fl_thigh_joint", "fl_calf_joint",
            "rr_thigh_joint", "rr_calf_joint", "rl_thigh_joint", "rl_calf_joint",
        ]
        p25 = math.radians(25.0)
        p55 = math.radians(55.0)
        q_ideal_dn = [-1.30, 1.30, +1.30, -1.30, +0.49, -1.90, -0.49, +1.90]
        q_drag_dn  = [-0.93, 1.80, +0.93, -1.80, +1.15, -1.25, -0.49, +1.90]
        q_bwd_dn   = [-1.15, 1.25, +0.49, -1.90, +1.30, -1.30, -1.30, +1.30]
        q_up_ok    = [-0.56, 1.35, +0.56, -1.35, +1.37, -1.96, -1.37, +1.96]
        q_up_crush = [-0.56, 0.85, +0.56, -1.96, +1.37, -1.96, -1.37, +1.96]
        q_k = torch.tensor([q_ideal_dn, q_drag_dn, q_drag_dn, q_drag_dn, q_bwd_dn, q_up_ok, q_up_crush, q_up_crush])
        cmd_k = torch.tensor([
            [0.65, 0.0, 0.0],
            [0.65, 0.0, 0.0],
            [0.00, 0.0, 1.0],
            [0.65, 0.0, 0.0],
            [-0.65, 0.0, 0.0],
            [0.80, 0.0, 0.0],
            [0.80, 0.0, 0.0],
            [0.00, 0.0, 1.0],
        ])
        grav_k = torch.tensor([
            [+math.sin(p25), 0.0, -math.cos(p25)],
            [+math.sin(p25), 0.0, -math.cos(p25)],
            [+math.sin(p25), 0.0, -math.cos(p25)],
            [+math.sin(p55), 0.0, -math.cos(p55)],
            [-math.sin(p25), 0.0, -math.cos(p25)],
            [-math.sin(p25), 0.0, -math.cos(p25)],
            [-math.sin(p25), 0.0, -math.cos(p25)],
            [-math.sin(p25), 0.0, -math.cos(p25)],
        ])
        k_env = NS(
            num_envs=8, device="cpu",
            scene={"robot": NS(joint_names=jnames, data=NS(joint_pos=NS(torch=q_k), projected_gravity_b=NS(torch=grav_k)))},
            command_manager=NS(get_command=lambda _: cmd_k),
        )
        kcfg = SceneEntityCfg("robot"); kcfg.joint_ids = [1, 3, 5, 7]
        tcfg = SceneEntityCfg("robot"); tcfg.joint_ids = [0, 2, 4, 6]
        sd_mask = torch.tensor([True, True, True, True, True, False, False, False])
        su_mask = torch.tensor([False, False, False, False, False, True, True, True])
        def _tmask(_e, ts):
            if ts == mdp_terms.STAIRS_DOWN_TERRAINS: return sd_mask
            if ts == mdp_terms.STAIRS_UP_TERRAINS: return su_mask
            return torch.zeros(8, dtype=torch.bool)
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_tmask):
            kc = mdp_terms.knee_collapse_guard_l2(
                k_env, kcfg, thigh_asset_cfg=tcfg,
                stairs_down_trailing_min_calf_rad=KNEE_COLLAPSE_STAIRS_DOWN_TRAILING_MIN_CALF_RAD,
                stairs_down_leading_min_calf_rad=KNEE_COLLAPSE_STAIRS_DOWN_LEADING_MIN_CALF_RAD,
                stairs_down_trailing_thigh_margin_rad=KNEE_COLLAPSE_STAIRS_DOWN_TRAILING_THIGH_MARGIN_RAD,
                stairs_down_scale=0.25,
                stairs_up_min_calf_rad=KNEE_COLLAPSE_STAIRS_UP_MIN_CALF_RAD,
                stairs_up_scale=KNEE_COLLAPSE_STAIRS_UP_SCALE,
                emergency_pitch_deg=STAIRS_DOWN_EMERGENCY_PITCH_DEG,
            )
        exp_drag = 0.25 * ((1.30 - 1.25)**2 + (1.15 - (0.93 - p25 + 0.45))**2)
        torch.testing.assert_close(kc[0], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(kc[1], torch.tensor(exp_drag), atol=1e-4, rtol=0)
        torch.testing.assert_close(kc[2], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(kc[3], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(kc[4], torch.tensor(exp_drag), atol=1e-4, rtol=0)
        torch.testing.assert_close(kc[5], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(kc[6], torch.tensor(0.25 * ((KNEE_COLLAPSE_STAIRS_UP_MIN_CALF_RAD - 0.85) ** 2)), atol=1e-5, rtol=0)
        torch.testing.assert_close(kc[7], torch.tensor(0.0), atol=1e-6, rtol=0)

        # 2. smooth_leg_symmetry_l2 stairs_down_scale: 0.25x on straight stairs_down, relaxed on downhill turns, 0 on stairs_up.
        q_s = torch.zeros(3, 12)
        q_s[:, 7] = 0.60
        cmd_s = torch.tensor([[0.65, 0.0, 0.0], [0.0, 0.0, 1.2], [0.65, 0.0, 0.0]])
        s_env = NS(
            num_envs=3, device="cpu",
            scene={"robot": NS(joint_names=None, data=NS(joint_pos=NS(torch=q_s)))},
            command_manager=NS(get_command=lambda _: cmd_s),
        )
        scfg = SceneEntityCfg("robot"); scfg.joint_ids = list(range(12))
        sd_m3 = torch.tensor([True, True, False])
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: sd_m3 if ts == mdp_terms.STAIRS_DOWN_TERRAINS else torch.zeros(3, dtype=torch.bool)):
            sc = mdp_terms.smooth_leg_symmetry_l2(
                s_env, scfg, lateral_std=0.35, stairs_down_scale=0.25,
                pure_yaw_min_gate=0.0, pure_yaw_diag_scale=2.0,
            )
        torch.testing.assert_close(sc[0], torch.tensor(0.25 * 0.36), atol=1e-5, rtol=0)
        self.assertLess(float(sc[1]), 0.02)
        torch.testing.assert_close(sc[2], torch.tensor(0.0), atol=1e-6, rtol=0)

        # 3. flat_rolling_posture_l1 gravity-aligned target on stairs_down (14x) & stairs_up (6x).
        q_def = torch.tensor([-0.93, 1.96, +0.93, -1.96, +0.93, -1.96, -0.93, +1.96])
        q_dn_g = torch.tensor([-0.93 - 0.85 * p25, 1.96, +0.93 + 0.85 * p25, -1.96, +0.93 - p25, -1.96, -0.93 + p25, +1.96])
        q_up_g = torch.tensor([-0.93 + 0.85 * p25, 1.96, +0.93 - 0.85 * p25, -1.96, +0.93 + p25, -1.96, -0.93 - p25, +1.96])
        q_p = torch.stack([q_dn_g, q_def, q_def, q_def, q_up_g, q_def])
        cmd_p = torch.tensor([
            [0.65, 0.0, 0.0], [0.65, 0.0, 0.0], [0.0, 0.0, 1.0],
            [0.65, 0.0, 0.0], [0.80, 0.0, 0.0], [2.0, 0.0, 0.0],
        ])
        grav_p = torch.tensor([
            [+math.sin(p25), 0.0, -math.cos(p25)],
            [+math.sin(p25), 0.0, -math.cos(p25)],
            [+math.sin(p25), 0.0, -math.cos(p25)],
            [+math.sin(p55), 0.0, -math.cos(p55)],
            [-math.sin(p25), 0.0, -math.cos(p25)],
            [0.0, 0.0, -1.0],
        ])
        p_env = NS(
            num_envs=6, device="cpu",
            scene={"robot": NS(joint_names=jnames, data=NS(
                joint_pos=NS(torch=q_p), default_joint_pos=NS(torch=q_def.unsqueeze(0).repeat(6, 1)),
                projected_gravity_b=NS(torch=grav_p),
            ))},
            command_manager=NS(get_command=lambda _: cmd_p),
        )
        pcfg = SceneEntityCfg("robot"); pcfg.joint_ids = list(range(8))
        def _pmask(_e, ts):
            if ts == mdp_terms.STAIRS_DOWN_TERRAINS: return torch.tensor([True, True, True, True, False, False])
            if ts == mdp_terms.STAIRS_UP_TERRAINS: return torch.tensor([False, False, False, False, True, False])
            if ts == ("flat",): return torch.tensor([False, False, False, False, False, True])
            return torch.zeros(6, dtype=torch.bool)
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_pmask):
            pc = mdp_terms.flat_rolling_posture_l1(
                p_env, pcfg,
                stairs_down_scale=2.0,
                stairs_up_scale=FRESH_STAIRS_UP_POSTURE_SCALE,
                stairs_pitch_comp_front=STAIRS_POSTURE_PITCH_COMP_FRONT,
                stairs_pitch_comp_rear=STAIRS_POSTURE_PITCH_COMP_REAR,
                stairs_pitch_clamp_rad=STAIRS_POSTURE_PITCH_CLAMP_RAD,
                emergency_pitch_deg=STAIRS_DOWN_EMERGENCY_PITCH_DEG,
            )
        torch.testing.assert_close(pc[0], torch.tensor(0.0), atol=1e-5, rtol=0)
        self.assertGreater(float(pc[1]), 2.5)
        torch.testing.assert_close(pc[2], pc[1] / 2.0, atol=1e-4, rtol=0)
        self.assertLess(float(pc[3]), float(pc[1]) * 0.75)
        torch.testing.assert_close(pc[4], torch.tensor(0.0), atol=1e-5, rtol=0)
        torch.testing.assert_close(pc[5], torch.tensor(0.0), atol=1e-5, rtol=0)

    def test_v0013u_stair_world_posture_and_hyperext_guard(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.config import (
            FRESH_STAIRS_UP_SYMMETRY_SCALE,
            KNEE_COLLAPSE_MAX_CALF_RAD,
            STAIR_WORLD_POSTURE_TRAILING_MIN_DOWN_COS,
            STAIR_WORLD_POSTURE_MAX_TRAILING_LAG_M,
            STAIR_WORLD_POSTURE_WEIGHT,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg, STAIR_POSTURE_BODIES
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(STAIR_WORLD_POSTURE_WEIGHT, -0.24)
        self.assertEqual(STAIR_WORLD_POSTURE_TRAILING_MIN_DOWN_COS, 0.54)
        self.assertEqual(STAIR_WORLD_POSTURE_MAX_TRAILING_LAG_M, 0.20)
        self.assertEqual(KNEE_COLLAPSE_MAX_CALF_RAD, 2.82)
        self.assertEqual(FRESH_STAIRS_UP_SYMMETRY_SCALE, 0.06)
        self.assertEqual(len(STAIR_POSTURE_BODIES.body_names), 12)
        self.assertEqual(STAIR_POSTURE_BODIES.body_names[0], "fr_hip_link")
        self.assertEqual(STAIR_POSTURE_BODIES.body_names[1], "fl_hip_Link")
        rew = FreshRewardsCfg()
        self.assertFalse(hasattr(rew, "stair_world_posture_l2"))
        self.assertIs(rew.stair_upright_progress_bonus.func, mdp_terms.stair_upright_progress_bonus)
        self.assertEqual(rew.knee_collapse_guard_l2.params["max_calf_rad"], KNEE_COLLAPSE_MAX_CALF_RAD)
        self.assertEqual(rew.smooth_leg_symmetry_l2.params["stairs_up_scale"], FRESH_STAIRS_UP_SYMMETRY_SCALE)

        def make_bodies(f_dx, f_ca_deg, r_dx, r_ca_deg):
            pos = torch.zeros(12, 3)
            pos[0] = torch.tensor([+0.25, -0.10, 1.0])
            pos[1] = torch.tensor([+0.25, +0.10, 1.0])
            pos[2] = torch.tensor([-0.25, -0.10, 1.0])
            pos[3] = torch.tensor([-0.25, +0.10, 1.0])
            for li, (dx, deg) in enumerate([(f_dx, f_ca_deg), (f_dx, f_ca_deg), (r_dx, r_ca_deg), (r_dx, r_ca_deg)]):
                rad = math.radians(deg)
                pos[8 + li] = pos[li] + torch.tensor([dx, 0.0, -0.40])
                v = torch.tensor([math.sin(rad), 0.0, -math.cos(rad)]) * 0.26
                pos[4 + li] = pos[8 + li] - v
            return pos

        bpos = torch.stack([
            make_bodies(+0.04, +32.0, -0.08, -44.0),  # 0: clean Phase 1 -> 0
            make_bodies(+0.02, +26.0,  0.00,  -9.0),  # 1: clean Phase 2 -> 0
            make_bodies(+0.02, +24.0, -0.30, -95.0),  # 2: ugly drag -> >15
            make_bodies(+0.02, +24.0, -0.30, -95.0),  # 3: active turn -> 0
            make_bodies(+0.02, +24.0, -0.30, -95.0),  # 4: 55d emergency -> 0
            make_bodies(+0.30, +95.0, -0.02, -24.0),  # 5: backward descent drag -> == env 2
            make_bodies(+0.25, +70.0, -0.05, -25.0),  # 6: stairs_up FR flat fold -> >2.5
            make_bodies(+0.02, +24.0, -0.30, -95.0),  # 7: flat -> 0
        ])
        cmd = torch.tensor([
            [+0.65, 0.0, 0.0], [+0.65, 0.0, 0.0], [+0.65, 0.0, 0.0], [0.0, 0.0, 1.0],
            [+0.65, 0.0, 0.0], [-0.65, 0.0, 0.0], [+0.80, 0.0, 0.0], [+0.65, 0.0, 0.0],
        ])
        p25, p55 = math.radians(25.0), math.radians(55.0)
        grav = torch.tensor([
            [+math.sin(p25), 0.0, -math.cos(p25)], [+math.sin(p25), 0.0, -math.cos(p25)],
            [+math.sin(p25), 0.0, -math.cos(p25)], [+math.sin(p25), 0.0, -math.cos(p25)],
            [+math.sin(p55), 0.0, -math.cos(p55)], [-math.sin(p25), 0.0, -math.cos(p25)],
            [-math.sin(p25), 0.0, -math.cos(p25)], [0.0, 0.0, -1.0],
        ])
        quat = quat_from_euler_xyz(torch.zeros(8), torch.zeros(8), torch.zeros(8))
        w_env = NS(
            num_envs=8, device="cpu",
            scene={"robot": NS(data=NS(body_link_pos_w=NS(torch=bpos), root_quat_w=NS(torch=quat), projected_gravity_b=NS(torch=grav)))},
            command_manager=NS(get_command=lambda _: cmd),
        )
        wcfg = SceneEntityCfg("robot"); wcfg.body_ids = list(range(12))
        sd_m = torch.tensor([True, True, True, True, True, True, False, False])
        su_m = torch.tensor([False, False, False, False, False, False, True, False])
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: sd_m if ts == mdp_terms.STAIRS_DOWN_TERRAINS else (su_m if ts == mdp_terms.STAIRS_UP_TERRAINS else torch.zeros(8, dtype=torch.bool))):
            wp = mdp_terms.stair_world_posture_l2(w_env, wcfg)
        torch.testing.assert_close(wp[0], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(wp[1], torch.tensor(0.0), atol=1e-6, rtol=0)
        self.assertGreater(float(wp[2]), 10.0)
        torch.testing.assert_close(wp[3], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(wp[4], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(wp[5], wp[2], atol=1e-4, rtol=0)
        self.assertGreater(float(wp[6]), 2.5)
        torch.testing.assert_close(wp[7], torch.tensor(0.0), atol=1e-6, rtol=0)

        jnames = ["fr_calf_joint", "fl_calf_joint", "rr_calf_joint", "rl_calf_joint"]
        q_h = torch.tensor([[1.96, -1.96, -2.65, +2.65], [1.96, -1.96, -3.12, +2.65]])
        h_env = NS(
            num_envs=2, device="cpu",
            scene={"robot": NS(joint_names=jnames, data=NS(joint_pos=NS(torch=q_h), projected_gravity_b=NS(torch=torch.tensor([[+math.sin(p25), 0.0, -math.cos(p25)]] * 2))))},
            command_manager=NS(get_command=lambda _: torch.tensor([[0.65, 0.0, 0.0]] * 2)),
        )
        hcfg = SceneEntityCfg("robot"); hcfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(2, dtype=torch.bool) if ts == mdp_terms.STAIRS_DOWN_TERRAINS else torch.zeros(2, dtype=torch.bool)):
            hc = mdp_terms.knee_collapse_guard_l2(
                h_env, hcfg, max_calf_rad=KNEE_COLLAPSE_MAX_CALF_RAD,
                stairs_down_trailing_min_calf_rad=1.30, stairs_down_leading_min_calf_rad=1.25, stairs_down_scale=0.25,
            )
        torch.testing.assert_close(hc[0], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(hc[1], torch.tensor(0.25 * (0.30 ** 2)), atol=1e-5, rtol=0)

        q_su = torch.zeros(2, 12); q_su[:, 7] = 0.60
        su_env = NS(
            num_envs=2, device="cpu",
            scene={"robot": NS(joint_names=None, data=NS(joint_pos=NS(torch=q_su)))},
            command_manager=NS(get_command=lambda _: torch.tensor([[0.80, 0.0, 0.0], [0.0, 0.0, 1.2]])),
        )
        scfg = SceneEntityCfg("robot"); scfg.joint_ids = list(range(12))
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(2, dtype=torch.bool) if ts == mdp_terms.STAIRS_UP_TERRAINS else torch.zeros(2, dtype=torch.bool)):
            su_sym = mdp_terms.smooth_leg_symmetry_l2(su_env, scfg, lateral_std=0.35, stairs_up_scale=FRESH_STAIRS_UP_SYMMETRY_SCALE)
        torch.testing.assert_close(su_sym[0], torch.tensor(FRESH_STAIRS_UP_SYMMETRY_SCALE * 0.36), atol=1e-5, rtol=0)
        self.assertLess(float(su_sym[1]), 0.02)

    def test_v0013w_slim_rewards_and_positive_stair_upright_progress(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.config import (
            KNEE_COLLAPSE_MAX_CALF_RAD,
            STAIR_UPRIGHT_PROGRESS_UP_SCALE,
            STAIR_UPRIGHT_PROGRESS_WEIGHT,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        rew = FreshRewardsCfg()
        self.assertEqual(rew.stair_upright_progress_bonus.weight, STAIR_UPRIGHT_PROGRESS_WEIGHT)
        self.assertEqual(STAIR_UPRIGHT_PROGRESS_WEIGHT, 6.50)
        for pruned in (
            "joint_acc_wheel_l2", "wheel_power", "flat_lateral_ang_vel_l2",
            "obstacle_trot_cadence", "wheel_action_rate_l2",
            "leg_torque_barrier_l2",
        ):
            self.assertIsNone(getattr(rew, pruned))

        def make_bodies(f_dx, f_ca_deg, rr_dx, rr_ca_deg, rl_dx=None, rl_ca_deg=None):
            if rl_dx is None:
                rl_dx = rr_dx
            if rl_ca_deg is None:
                rl_ca_deg = rr_ca_deg
            pos = torch.zeros(12, 3)
            pos[0] = torch.tensor([+0.25, -0.10, 1.0])
            pos[1] = torch.tensor([+0.25, +0.10, 1.0])
            pos[2] = torch.tensor([-0.25, -0.10, 1.0])
            pos[3] = torch.tensor([-0.25, +0.10, 1.0])
            for li, (dx, deg) in enumerate([(f_dx, f_ca_deg), (f_dx, f_ca_deg), (rr_dx, rr_ca_deg), (rl_dx, rl_ca_deg)]):
                rad = math.radians(deg)
                pos[8 + li] = pos[li] + torch.tensor([dx, 0.0, -0.40])
                v = torch.tensor([math.sin(rad), 0.0, -math.cos(rad)]) * 0.26
                pos[4 + li] = pos[8 + li] - v
            return pos

        # 0: upright dn17 moving brisk -> ~1.0
        # 1: upright dn17 PARKED (v=0) -> 0.0 (zero parking exploit!)
        # 2: ugly horizontal drag (-85d, -0.35m) moving -> small non-zero (<0.15, live gradient)
        # 3: single-leg limp (RR upright -43d/-0.12m, RL dragging -85d/-0.35m) -> < 0.65 (penalized by min)
        # 4: backward descent (-0.65) with upright front trailing -> == env 0
        # 5: active stair turn wz=1.0 -> 0.0
        # 6: stairs_up upright -> up_scale (0.30)
        # 7: flat -> 0.0
        bpos = torch.stack([
            make_bodies(+0.04, +30.0, -0.02, -32.0),
            make_bodies(+0.04, +30.0, -0.02, -32.0),
            make_bodies(+0.04, +30.0, -0.35, -85.0),
            make_bodies(+0.04, +30.0, -0.02, -32.0, -0.35, -85.0),
            make_bodies(+0.02, +32.0, -0.04, -30.0),
            make_bodies(+0.04, +30.0, -0.02, -32.0),
            make_bodies(+0.04, +35.0, -0.08, -30.0),
            make_bodies(+0.04, +30.0, -0.02, -32.0),
        ])
        cmd = torch.tensor([
            [+0.65, 0.0, 0.0], [+0.65, 0.0, 0.0], [+0.65, 0.0, 0.0], [+0.65, 0.0, 0.0],
            [-0.65, 0.0, 0.0], [+0.65, 0.0, 1.0], [+0.80, 0.0, 0.0], [+0.65, 0.0, 0.0],
        ])
        vel = torch.tensor([
            [+0.65, 0.0, 0.0], [0.00, 0.0, 0.0], [+0.65, 0.0, 0.0], [+0.65, 0.0, 0.0],
            [-0.65, 0.0, 0.0], [+0.65, 0.0, 0.0], [+0.80, 0.0, 0.0], [+0.65, 0.0, 0.0],
        ])
        p20 = math.radians(19.0)
        grav = torch.tensor([
            [+math.sin(p20), 0.0, -math.cos(p20)],
            [+math.sin(p20), 0.0, -math.cos(p20)],
            [+math.sin(p20), 0.0, -math.cos(p20)],
            [+math.sin(p20), 0.0, -math.cos(p20)],
            [-math.sin(p20), 0.0, -math.cos(p20)],
            [+math.sin(p20), 0.0, -math.cos(p20)],
            [-math.sin(p20), 0.0, -math.cos(p20)],
            [0.0, 0.0, -1.0],
        ])
        quat = quat_from_euler_xyz(torch.zeros(8), torch.zeros(8), torch.zeros(8))
        env = NS(
            num_envs=8, device="cpu",
            scene={"robot": NS(data=NS(
                body_link_pos_w=NS(torch=bpos), root_quat_w=NS(torch=quat),
                root_lin_vel_b=NS(torch=vel), projected_gravity_b=NS(torch=grav),
            ))},
            command_manager=NS(get_command=lambda _: cmd),
        )
        cfg = SceneEntityCfg("robot"); cfg.body_ids = list(range(12))
        sd_m = torch.tensor([True, True, True, True, True, True, False, False])
        su_m = torch.tensor([False, False, False, False, False, False, True, False])
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: sd_m if ts == mdp_terms.STAIRS_DOWN_TERRAINS else (su_m if ts == mdp_terms.STAIRS_UP_TERRAINS else torch.zeros(8, dtype=torch.bool))):
            bon = mdp_terms.stair_upright_progress_bonus(env, cfg)
        torch.testing.assert_close(bon[0], torch.tensor(1.0), atol=1e-4, rtol=0)
        torch.testing.assert_close(bon[1], torch.tensor(0.0), atol=1e-6, rtol=0)
        self.assertGreater(float(bon[2]), 0.0005)
        self.assertLess(float(bon[2]), 0.02)
        self.assertLess(float(bon[3]), 0.35)
        torch.testing.assert_close(bon[4], bon[0], atol=1e-4, rtol=0)
        torch.testing.assert_close(bon[5], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(bon[6], torch.tensor(STAIR_UPRIGHT_PROGRESS_UP_SCALE), atol=1e-4, rtol=0)
        torch.testing.assert_close(bon[7], torch.tensor(0.0), atol=1e-6, rtol=0)

        # Anti-inversion ceiling (>2.82 rad) remains active on stairs_down even when stairs_down_scale == 0.0
        jnames = ["fr_calf_joint", "fl_calf_joint", "rr_calf_joint", "rl_calf_joint"]
        q_h = torch.tensor([[1.96, -1.96, -1.20, +2.65], [1.96, -1.96, -3.12, +2.65]])
        h_env = NS(
            num_envs=2, device="cpu",
            scene={"robot": NS(joint_names=jnames, data=NS(joint_pos=NS(torch=q_h), projected_gravity_b=NS(torch=torch.tensor([[+math.sin(p20), 0.0, -math.cos(p20)]] * 2))))},
            command_manager=NS(get_command=lambda _: torch.tensor([[0.65, 0.0, 0.0]] * 2)),
        )
        hcfg = SceneEntityCfg("robot"); hcfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(2, dtype=torch.bool) if ts == mdp_terms.STAIRS_DOWN_TERRAINS else torch.zeros(2, dtype=torch.bool)):
            hc = mdp_terms.knee_collapse_guard_l2(h_env, hcfg, max_calf_rad=KNEE_COLLAPSE_MAX_CALF_RAD, stairs_down_scale=0.0)
        torch.testing.assert_close(hc[0], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(hc[1], torch.tensor(0.25 * (0.30 ** 2)), atol=1e-5, rtol=0)

    def test_v0013z_stair_turn_regen_relaxation_and_sweetspot_constants(self):
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            REGEN_STAIR_TURN_SCALE,
            REGEN_STAIRS_DOWN_BUS_THRESHOLD_W,
            REGEN_STAIRS_DOWN_JOINT_THRESHOLD_W,
            REGEN_STAIRS_DOWN_TRANSIENT_SCALE,
            STAIRS_DOWN_LEG_VEL_SCALE_RAD_S,
            STAIRS_DOWN_MAX_LEG_VEL_RAD_S,
        )
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(REGEN_STAIR_TURN_SCALE, 0.45)
        self.assertEqual(REGEN_STAIRS_DOWN_BUS_THRESHOLD_W, 225.0)
        self.assertEqual(REGEN_STAIRS_DOWN_JOINT_THRESHOLD_W, 70.0)
        self.assertEqual(REGEN_STAIRS_DOWN_TRANSIENT_SCALE, 1.55)
        self.assertEqual(STAIRS_DOWN_MAX_LEG_VEL_RAD_S, 5.2)
        self.assertEqual(STAIRS_DOWN_LEG_VEL_SCALE_RAD_S, 2.5)

        # regen_bus_power_barrier_l2 scales by REGEN_STAIR_TURN_SCALE (0.45x) strictly on active stair turns
        # (|cmd_wz| >= 0.25 on STAIRS_UP/STAIRS_DOWN), while keeping straight stairs and flat turns at 1.0x.
        # envs: 0=stairs_down straight, 1=stairs_down turn, 2=stairs_up straight, 3=stairs_up turn,
        #       4=flat straight, 5=flat turn
        tau = torch.zeros(6, 16); vel = torch.zeros(6, 16)
        tau[:, 2] = -60.0; vel[:, 2] = 8.0  # 480 W single-joint regen on all 6 envs
        cmds = torch.tensor([
            [0.65, 0.0, 0.0],
            [0.00, 0.0, 1.0],
            [0.75, 0.0, 0.0],
            [0.55, 0.0, -0.8],
            [1.00, 0.0, 0.0],
            [0.00, 0.0, 1.2],
        ])
        env = NS(
            num_envs=6,
            device="cpu",
            scene={"robot": NS(data=NS(applied_torque=NS(torch=tau), joint_vel=NS(torch=vel)))},
            command_manager=NS(
                get_command=lambda _: cmds,
                get_term=lambda _: NS(transient_timer=torch.zeros(6)),
            ),
        )
        cfg = SceneEntityCfg("robot"); cfg.joint_ids = list(range(16))
        sd_m = torch.tensor([True, True, False, False, False, False])
        st_m = torch.tensor([True, True, True, True, False, False])
        with patch.object(
            mdp_terms,
            "_terrain_type_mask",
            side_effect=lambda _e, ts: sd_m if ts == mdp_terms.STAIRS_DOWN_TERRAINS else st_m,
        ):
            reg = mdp_terms.regen_bus_power_barrier_l2(env, cfg)
        torch.testing.assert_close(reg[1] / reg[0], torch.tensor(0.45), atol=1e-4, rtol=0)
        torch.testing.assert_close(reg[3] / reg[2], torch.tensor(0.45), atol=1e-4, rtol=0)
        torch.testing.assert_close(reg[5], reg[4], atol=1e-5, rtol=0)

    def test_v0014a_real_rs04_rs02_motor_physics_and_dcmotor_curve(self):
        import os
        import tempfile
        from isaaclab.actuators import DCMotor
        from thunder_lab3.assets.contract import packaged_urdf
        from thunder_lab3.assets.robot import robot_cfg
        from thunder_lab3.tasks.thunder.config import (
            LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S,
            LEG_NOMINAL_EFFORT_LIMIT_NM,
            LEG_ROTOR_ARMATURE_KG_M2,
            LEG_SATURATION_EFFORT_NM,
            LEG_VISCOUS_FRICTION_NMS_RAD,
            WHEEL_NO_LOAD_VELOCITY_RAD_S,
            WHEEL_ROTOR_ARMATURE_KG_M2,
            WHEEL_VISCOUS_FRICTION_NMS_RAD,
        )

        self.assertEqual(LEG_NOMINAL_EFFORT_LIMIT_NM, 120.0)
        self.assertEqual(LEG_SATURATION_EFFORT_NM, 240.0)
        self.assertEqual(LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S, 20.94)
        self.assertEqual(LEG_ROTOR_ARMATURE_KG_M2, 0.032)
        self.assertEqual(LEG_VISCOUS_FRICTION_NMS_RAD, 0.05)
        self.assertEqual(WHEEL_NO_LOAD_VELOCITY_RAD_S, 42.93)
        self.assertEqual(WHEEL_ROTOR_ARMATURE_KG_M2, 0.003)
        self.assertEqual(WHEEL_VISCOUS_FRICTION_NMS_RAD, 0.01)

        with tempfile.TemporaryDirectory(prefix="thunder_rs04_test_") as cache, patch.dict(
            os.environ, {"NEWPOSE_URDF": str(packaged_urdf()), "NEWPOSE_USD_CACHE": cache}
        ):
            rcfg = robot_cfg()
        legs = rcfg.actuators["legs"]
        wheels = rcfg.actuators["wheels"]
        self.assertEqual(legs.saturation_effort, 240.0)
        self.assertEqual(legs.actuator_velocity_limit, 20.94)
        self.assertEqual(legs.armature, 0.032)
        self.assertEqual(legs.viscous_friction, 0.05)
        self.assertEqual(wheels.armature, 0.003)
        self.assertEqual(wheels.viscous_friction, 0.01)

        # Verify exact RS04 48V 3-point torque-speed envelope via DCMotor._clip_effort:
        # 120 Nm plateau across [0, 10.47] rad/s, ~39.4 Nm @ 167 rpm (17.5 rad/s), 0 Nm @ 200 rpm (20.94 rad/s).
        fake_act = object.__new__(DCMotor)
        fake_act._saturation_effort = torch.full((4, 1), LEG_SATURATION_EFFORT_NM)
        fake_act.actuator_effort_limit = torch.full((4, 1), LEG_NOMINAL_EFFORT_LIMIT_NM)
        fake_act.actuator_velocity_limit = torch.full((4, 1), LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S)
        fake_act._vel_at_effort_lim = fake_act.actuator_velocity_limit * (
            1.0 + fake_act.actuator_effort_limit / fake_act._saturation_effort
        )
        vel = torch.tensor([[0.0], [10.47], [17.50], [20.94]])
        req = torch.full((4, 1), 200.0)
        clipped = DCMotor._clip_effort(fake_act, req, vel)
        torch.testing.assert_close(clipped[0, 0], torch.tensor(120.0), atol=1e-4, rtol=0)
        torch.testing.assert_close(clipped[1, 0], torch.tensor(120.0), atol=1e-3, rtol=0)
        torch.testing.assert_close(clipped[2, 0], torch.tensor(240.0 * (1.0 - 17.50 / 20.94)), atol=1e-4, rtol=0)
        torch.testing.assert_close(clipped[3, 0], torch.tensor(0.0), atol=1e-4, rtol=0)

    def test_v0014b_ovp_barrier_can_drop_and_ahrs_gravity_lpf(self):
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            ACTION_PACKET_DROP_PROB,
            IMU_GRAVITY_LPF_MAX_MS,
            MOTOR_ZERO_OFFSET_RANGE_RAD,
            REGEN_OVP_BUS_SCALE_W,
            REGEN_OVP_BUS_THRESHOLD_W,
            REGEN_OVP_BUS_WEIGHT,
            ActionDelayBuffer,
        )
        from thunder_lab3.tasks.thunder.mdp.observations import _SharedFrameNoise
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(ACTION_PACKET_DROP_PROB, 0.0)
        self.assertEqual(IMU_GRAVITY_LPF_MAX_MS, 15.0)
        self.assertEqual(MOTOR_ZERO_OFFSET_RANGE_RAD, (-0.025, 0.025))
        self.assertEqual(REGEN_OVP_BUS_THRESHOLD_W, 440.0)
        self.assertEqual(REGEN_OVP_BUS_SCALE_W, 130.0)
        self.assertEqual(REGEN_OVP_BUS_WEIGHT, 1.8)

        # 1. Soft 48V OVP bus-power barrier: zero extra cost <= 560 W, smooth quadratic/linear wall above 560 W.
        tau = torch.zeros(2, 16); vel = torch.zeros(2, 16)
        tau[0, 2] = -40.0; vel[0, 2] = 10.0  # 400 W (below 440 W OVP rail)
        tau[1, 2] = -95.0; vel[1, 2] = 10.0  # 950 W (RS04 single-calf spike above 560 W)
        env = NS(
            num_envs=2,
            device="cpu",
            scene={"robot": NS(data=NS(applied_torque=NS(torch=tau), joint_vel=NS(torch=vel)))},
            command_manager=NS(
                get_command=lambda _: torch.tensor([[0.65, 0.0, 0.0], [0.65, 0.0, 0.0]]),
                get_term=lambda _: NS(transient_timer=torch.zeros(2)),
            ),
        )
        cfg = SceneEntityCfg("robot"); cfg.joint_ids = list(range(16))
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([False, False])):
            reg_ovp = mdp_terms.regen_bus_power_barrier_l2(env, cfg)
            reg_no_ovp = mdp_terms.regen_bus_power_barrier_l2(env, cfg, ovp_bus_weight=0.0)
        torch.testing.assert_close(reg_ovp[0], reg_no_ovp[0], atol=1e-5, rtol=0)
        x_ovp = (950.0 - REGEN_OVP_BUS_THRESHOLD_W) / 130.0
        expected_extra = REGEN_OVP_BUS_WEIGHT * (2.0 * x_ovp - 1.0)
        torch.testing.assert_close(reg_ovp[1] - reg_no_ovp[1], torch.tensor(expected_extra), atol=1e-4, rtol=0)

        # 2. ActionDelayBuffer CAN TX packet-drop holds previous output on step >= 1, never drops step 0.
        torch.manual_seed(0)
        buf = ActionDelayBuffer(num_envs=64, action_dim=4, max_delay_steps=0, device="cpu", packet_drop_prob=0.5)
        a0 = torch.ones(64, 4)
        a1 = torch.full((64, 4), 2.0)
        out0 = buf.compute(a0)
        torch.testing.assert_close(out0, a0)
        out1 = buf.compute(a1)
        held = (out1[:, 0] == 1.0)
        updated = (out1[:, 0] == 2.0)
        self.assertTrue(bool((held | updated).all()))
        self.assertGreater(int(held.sum()), 10)
        self.assertGreater(int(updated.sum()), 10)
        buf.reset(torch.tensor([0, 1]))
        out2 = buf.compute(torch.full((64, 4), 3.0))
        torch.testing.assert_close(out2[:2], torch.full((2, 4), 3.0))

        # 3. _SharedFrameNoise AHRS gravity LPF: clean step-0 init, smooth lag on step-1, bit-identical same-step reads.
        torch.manual_seed(7)
        noise = _SharedFrameNoise(imu_tilt_bias_rad=0.0, max_delay_steps=0, gyro_bias_rad_s=0.0, gravity_lpf_max_ms=40.0)
        raw0 = torch.zeros(8, 53); raw0[:, 5] = -1.0
        f0_a = noise.apply(raw0, step=1)
        f0_b = noise.apply(raw0, step=1)
        torch.testing.assert_close(f0_a, f0_b, atol=0.0, rtol=0.0)  # single_obs == policy[:, -53:] bit-identical
        noise.gravity_lpf_alpha.fill_(0.5)  # deterministic tau = 20 ms -> alpha = 0.5
        raw1 = torch.zeros(8, 53); raw1[:, 3] = 0.6; raw1[:, 5] = -0.8
        noise.apply(raw1, step=2)
        expected_g = torch.tensor([0.3, 0.0, -0.9])
        expected_g = expected_g / expected_g.norm()
        torch.testing.assert_close(noise.gravity_lpf_state[0], expected_g, atol=1e-5, rtol=0)
        # Partial reset clears only env 0 so step 3 snaps env 0 immediately to new gravity while env 1 keeps lagging.
        noise.reset(torch.tensor([0]))
        raw2 = torch.zeros(8, 53); raw2[:, 4] = 0.6; raw2[:, 5] = -0.8
        noise.apply(raw2, step=2)  # partial reset refresh on same step
        torch.testing.assert_close(noise.gravity_lpf_state[0], raw2[0, 3:6], atol=1e-5, rtol=0)
        torch.testing.assert_close(noise.gravity_lpf_state[1], expected_g, atol=1e-5, rtol=0)

    def test_v0014c_precision_velocity_tracking_and_overspeed_taper(self):
        import math
        from thunder_lab3.tasks.thunder.config import (
            FRESH_TRACK_LIN_STD,
            FRESH_TRACK_LIN_WEIGHT,
            FRESH_TRACK_LIN_WIDE_STD,
            FRESH_TRACK_LIN_WIDE_WEIGHT,
            FRESH_TRACK_YAW_STD,
            FRESH_TRACK_YAW_WEIGHT,
        )
        from thunder_lab3.tasks.thunder.dynamic_sampler import DYNAMIC_FRICTION_MIN_PROB
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(FRESH_TRACK_LIN_WEIGHT, 4.50)
        self.assertEqual(FRESH_TRACK_LIN_STD, 0.24)
        self.assertEqual(FRESH_TRACK_LIN_WIDE_STD, 2.15)
        self.assertEqual(FRESH_TRACK_LIN_WIDE_WEIGHT, 0.28)
        self.assertEqual(FRESH_TRACK_YAW_WEIGHT, 1.75)
        self.assertEqual(FRESH_TRACK_YAW_STD, 0.25)
        self.assertEqual(DYNAMIC_FRICTION_MIN_PROB, 0.18)

        # 1. Tightened dual-exp linear velocity tracking pulls 3x+ harder on a 0.10 m/s droop than legacy std=0.40.
        vel_env = NS(
            num_envs=2,
            device="cpu",
            scene={"robot": NS(data=NS(root_lin_vel_b=NS(torch=torch.tensor([[1.0, 0.0, 0.0], [0.90, 0.0, 0.0]]))))},
            command_manager=NS(get_command=lambda _: torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])),
        )
        r_new = mdp_terms.track_lin_vel_xy_dual_exp(
            vel_env, std=FRESH_TRACK_LIN_STD, wide_std=FRESH_TRACK_LIN_WIDE_STD, wide_weight=FRESH_TRACK_LIN_WIDE_WEIGHT
        )
        r_old = mdp_terms.track_lin_vel_xy_dual_exp(vel_env, std=0.40, wide_std=1.80, wide_weight=0.30)
        loss_new = FRESH_TRACK_LIN_WEIGHT * float(r_new[0] - r_new[1])
        loss_old = 3.35 * float(r_old[0] - r_old[1])
        self.assertGreater(loss_new / loss_old, 3.0)

        # 2. StairStraightAlignmentBonus & stair_upright_progress_bonus keep full reward in [1.0x, 1.10x] cmd
        #    and gently taper overspeed past 1.10x cmd (eliminating slow-stair +15-27% speed creep).
        # envs: 0=exact cmd (0.40), 1=1.10x cmd (0.44), 2=overspeed (+0.30 above 1.10x -> 0.74 m/s -> exp(-1))
        quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3)
        vel_b = torch.tensor([[0.40, 0.0, 0.0], [0.44, 0.0, 0.0], [0.74, 0.0, 0.0]])
        grav = torch.tensor([[0.0, 0.0, -1.0]] * 3)
        # 12 body slots: 4 hips (z=0.45), 4 calves (z=0.25), 4 feet directly below hips/calves (z=0.05) -> upright=1.0
        bpos = torch.zeros(3, 12, 3)
        bpos[:, 0:4, 2] = 0.45
        bpos[:, 4:8, 2] = 0.25
        bpos[:, 8:12, 2] = 0.05
        bnames = [
            "fr_hip_link", "fl_hip_link", "rr_hip_link", "rl_hip_link",
            "fr_calf_link", "fl_calf_link", "rr_calf_link", "rl_calf_link",
            "fr_wheel_link", "fl_wheel_link", "rr_wheel_link", "rl_wheel_link",
        ]
        st_env = NS(
            num_envs=3,
            device="cpu",
            episode_length_buf=torch.tensor([1, 1, 1]),
            scene={
                "robot": NS(
                    body_names=bnames,
                    data=NS(
                        root_quat_w=NS(torch=quat),
                        root_lin_vel_b=NS(torch=vel_b),
                        projected_gravity_b=NS(torch=grav),
                        body_pos_w=NS(torch=bpos),
                    ),
                )
            },
            command_manager=NS(get_command=lambda _: torch.tensor([[0.40, 0.0, 0.0]] * 3)),
        )
        from isaaclab.managers import SceneEntityCfg
        align_bonus = mdp_terms.StairStraightAlignmentBonus(NS(params={}), st_env)
        st_cfg = SceneEntityCfg("robot"); st_cfg.body_ids = list(range(12))
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(3, dtype=torch.bool)):
            b_align = align_bonus(st_env)
            b_up = mdp_terms.stair_upright_progress_bonus(st_env, st_cfg)
        expected = torch.tensor([1.0, 1.0, math.exp(-1.0)])
        torch.testing.assert_close(b_align, expected, atol=1e-4, rtol=0)
        torch.testing.assert_close(b_up, expected, atol=1e-4, rtol=0)

    def test_v0014d_anti_hip_splay_flat_heading_and_leg_smoothness(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.config import (
            FLAT_MOVE_HIP_MIN_SPEED_MPS,
            FLAT_MOVE_HIP_OUTWARD_L1_EXTRA,
            FLAT_MOVE_HIP_OUTWARD_L2_EXTRA,
            FLAT_STRAIGHT_COURSE_SCALE,
            FRESH_HIP_DEADBAND_RAD,
            FRESH_HIP_L2_SCALE,
            FRESH_HIP_POS_PENALTY_WEIGHT,
            FRESH_HIP_TUCK_TARGET_RAD,
            FRESH_LEG_JOINT_ACC_L2_WEIGHT,
            FRESH_LEG_JOINT_ACC_MAX_PENALTY,
            FRESH_SMOOTH_SYMMETRY_WEIGHT,
            FRESH_STAIRS_UP_SYMMETRY_SCALE,
            HIP_TORQUE_DEADBAND_NM,
            HIP_TORQUE_FLAT_SCALE,
            HIP_TORQUE_NON_SMOOTH_DEADBAND_NM,
            LEG_ACTION_RATE_L2_WEIGHT,
            LEG_ACTION_RATE_MAX_PENALTY,
            LEG_ACTION_SMOOTHNESS_L2_WEIGHT,
            LEG_ACTION_SMOOTHNESS_MAX_PENALTY,
            LEG_ACTION_SMOOTHNESS_STANCE_SCALE,
            LEG_ACTION_STAIR_TURN_SCALE,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 1. Verify v0.0.16c hip & smoothness constants and FreshRewardsCfg wiring.
        self.assertEqual(HIP_TORQUE_DEADBAND_NM, 10.5)
        self.assertEqual(HIP_TORQUE_FLAT_SCALE, 3.20)
        self.assertEqual(HIP_TORQUE_NON_SMOOTH_DEADBAND_NM, 15.5)
        self.assertEqual(FRESH_HIP_POS_PENALTY_WEIGHT, -0.90)
        self.assertEqual(FRESH_HIP_TUCK_TARGET_RAD, 0.11)
        self.assertEqual(FRESH_HIP_DEADBAND_RAD, 0.010)
        self.assertEqual(FRESH_HIP_L2_SCALE, 4.0)
        self.assertEqual(FLAT_MOVE_HIP_OUTWARD_L1_EXTRA, 3.5)
        self.assertEqual(FLAT_MOVE_HIP_OUTWARD_L2_EXTRA, 20.0)
        self.assertEqual(FLAT_MOVE_HIP_MIN_SPEED_MPS, 0.0)
        self.assertEqual(FRESH_SMOOTH_SYMMETRY_WEIGHT, -3.80)
        self.assertEqual(FRESH_STAIRS_UP_SYMMETRY_SCALE, 0.06)
        self.assertEqual(FLAT_STRAIGHT_COURSE_SCALE, 1.75)
        self.assertEqual(LEG_ACTION_RATE_L2_WEIGHT, -0.014)
        self.assertEqual(LEG_ACTION_SMOOTHNESS_L2_WEIGHT, -0.068)
        self.assertEqual(LEG_ACTION_SMOOTHNESS_STANCE_SCALE, 1.55)
        self.assertEqual(LEG_ACTION_STAIR_TURN_SCALE, 0.45)
        self.assertEqual(FRESH_LEG_JOINT_ACC_L2_WEIGHT, -1.4e-6)
        self.assertEqual(FRESH_LEG_JOINT_ACC_MAX_PENALTY, 2.0e5)

        rew = FreshRewardsCfg()
        self.assertIs(rew.leg_action_rate_l2.func, mdp_terms.leg_action_rate_l2)
        self.assertEqual(rew.leg_action_rate_l2.weight, LEG_ACTION_RATE_L2_WEIGHT)
        self.assertIs(rew.leg_action_smoothness_l2.func, mdp_terms.LegActionSmoothnessL2)
        self.assertEqual(rew.leg_action_smoothness_l2.weight, LEG_ACTION_SMOOTHNESS_L2_WEIGHT)
        self.assertEqual(rew.leg_action_smoothness_l2.params["stance_scale"], LEG_ACTION_SMOOTHNESS_STANCE_SCALE)
        self.assertIs(rew.joint_acc_l2.func, mdp_terms.clipped_leg_joint_acc_l2)
        self.assertEqual(rew.joint_acc_l2.weight, FRESH_LEG_JOINT_ACC_L2_WEIGHT)
        self.assertEqual(rew.stair_straight_course_l2.params["flat_scale"], FLAT_STRAIGHT_COURSE_SCALE)

        # 2. StairStraightCourse extends to flat at flat_scale=0.65x for straight driving,
        #    stays 0 on flat turns/strafe, never triggers roll_cost on flat, and leaves
        #    StairStraightAlignmentBonus strictly 0 on flat.
        q0 = quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.zeros(4))
        lin = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.8, 0.0, 0.0]])
        ang = torch.zeros(4, 3)
        grav = torch.tensor([[0.0, 0.08, -0.9968]] * 4)  # g_y=0.08 (>0.03 roll_deadband): must only fire on stairs_up
        cmd = torch.tensor([
            [1.0, 0.0, 0.0],  # env 0: flat straight -> active at 0.65x, zero roll_cost
            [1.0, 0.0, 0.5],  # env 1: flat turning -> exempt (0.0)
            [1.0, 0.4, 0.0],  # env 2: flat strafing -> exempt (0.0)
            [0.8, 0.0, 0.0],  # env 3: stairs_up straight -> 1.0x + roll_cost
        ])
        f_env = NS(
            num_envs=4, device="cpu", episode_length_buf=torch.tensor([1, 1, 1, 1], dtype=torch.long),
            scene={"robot": NS(data=NS(
                root_quat_w=NS(torch=q0), root_lin_vel_b=NS(torch=lin),
                root_ang_vel_b=NS(torch=ang), projected_gravity_b=NS(torch=grav),
            ))},
            command_manager=NS(get_command=lambda _: cmd),
        )
        flat_m = torch.tensor([True, True, True, False])
        su_m = torch.tensor([False, False, False, True])
        def _tmask(_e, ts):
            m = torch.zeros(4, dtype=torch.bool)
            if "flat" in ts:
                m = m | flat_m
            if any(t in ts for t in mdp_terms.STAIRS_UP_TERRAINS):
                m = m | su_m
            return m
        course = mdp_terms.StairStraightCourse(NS(params={}), f_env)
        align = mdp_terms.StairStraightAlignmentBonus(NS(params={}), f_env)
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_tmask):
            course(f_env)  # step 1 snapshots ref_yaw=0
            f_env.episode_length_buf[:] = 25
            q_drift = quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.tensor([0.10, 0.10, 0.10, 0.10]))
            f_env.scene["robot"].data.root_quat_w.torch = q_drift
            c_val = course(f_env)
            a_val = align(f_env)
        self.assertGreater(float(c_val[0]), 0.25)
        self.assertEqual(float(c_val[1]), 0.0)
        self.assertEqual(float(c_val[2]), 0.0)
        self.assertGreater(float(c_val[3]), (float(c_val[0]) / FLAT_STRAIGHT_COURSE_SCALE) * 1.15)  # stairs_up gets 1.0x + roll_cost vs flat zero roll_cost
        self.assertEqual(float(a_val[0]), 0.0)  # alignment bonus remains stairs-only
        self.assertGreater(float(a_val[3]), 0.0)

        # 3. leg_action_rate_l2: ignores wheel slice [12:16], masks ep_len<=1, halves on stairs_down turns.
        act = torch.zeros(4, 16)
        prev = torch.zeros(4, 16)
        act[0, :12] = 0.0; act[0, 12:16] = 10.0  # env 0: huge wheel jump only -> 0.0!
        act[1, 0] = 1.0                          # env 1: flat leg jump -> 1.0
        act[2, 0] = 1.0                          # env 2: active stairs_down turn -> 0.50
        act[3, 0] = 1.0                          # env 3: reset step (ep_len=1) -> 0.0
        cmd_a = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.6, 0.0, 0.8], [1.0, 0.0, 0.0]])
        a_env = NS(
            num_envs=4, device="cpu", episode_length_buf=torch.tensor([10, 10, 10, 1], dtype=torch.long),
            action_manager=NS(action=act, prev_action=prev),
            command_manager=NS(get_command=lambda _: cmd_a),
        )
        sd_turn_mask = torch.tensor([False, False, True, False])
        def _sd_turn_tmask(_e, ts):
            return sd_turn_mask if any(t in ts for t in mdp_terms.STAIRS_DOWN_TERRAINS) else torch.zeros(4, dtype=torch.bool)
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_sd_turn_tmask):
            r_leg = mdp_terms.leg_action_rate_l2(a_env)
        torch.testing.assert_close(r_leg, torch.tensor([0.0, 1.0, LEG_ACTION_STAIR_TURN_SCALE, 0.0]), atol=1e-6, rtol=0)

        # 4. LegActionSmoothnessL2: masks steps 1-2, applies 1.35x to grounded stance legs vs 1.0x swing,
        #    ignores wheels, halves on stairs_down turns, and resets cleanly per env.
        forces = torch.zeros(4, 4, 3)
        forces[0, :, 2] = 120.0  # env 0: all 4 grounded (stance)
        forces[1, 0, 2] = 0.0; forces[1, 1:, 2] = 120.0  # env 1: FR swing (0 N), others grounded
        forces[2, :, 2] = 120.0  # env 2: all 4 grounded on active stairs_down turn -> 0.5x * 1.35x
        forces[3, :, 2] = 120.0  # env 3: wheel-only buzz -> 0.0
        class _SmScene(dict):
            sensors = {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=forces)))}
        sm_act = torch.zeros(4, 16)
        sm_prev = torch.zeros(4, 16)
        sm_env = NS(
            num_envs=4, device="cpu", episode_length_buf=torch.tensor([1, 1, 1, 1], dtype=torch.long),
            scene=_SmScene(),
            action_manager=NS(action=sm_act, prev_action=sm_prev),
            command_manager=NS(get_command=lambda _: cmd_a),
        )
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        sm_term = mdp_terms.LegActionSmoothnessL2(NS(params={}), sm_env)
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_sd_turn_tmask):
            # Step 1 (ep_len=1): masked 0
            sm_act[:3, 0] = 1.0; sm_prev[:, 0] = 0.0
            torch.testing.assert_close(sm_term(sm_env, sensor_cfg=wcfg), torch.zeros(4), atol=1e-6, rtol=0)
            # Step 2 (ep_len=2): masked 0 while storing a_1=1.0 into prev_prev
            sm_env.episode_length_buf[:] = 2
            sm_prev.copy_(sm_act); sm_act[:, 0] = 0.0; sm_act[3, :12] = 0.0; sm_act[3, 12:] = 8.0
            torch.testing.assert_close(sm_term(sm_env, sensor_cfg=wcfg), torch.zeros(4), atol=1e-6, rtol=0)
            # Step 3 (ep_len=3): a_1=1, a_2=0, a_3=1 on FR hip -> diff2 = 1 - 0 + 1 = 2 -> sq = 4
            sm_env.episode_length_buf[:] = 3
            sm_prev.copy_(sm_act)
            sm_act.zero_(); sm_act[:3, 0] = 1.0; sm_act[3, 12:] = -8.0
            sm_val = sm_term(sm_env, sensor_cfg=wcfg)
            torch.testing.assert_close(
                sm_val,
                torch.tensor([4.0 * LEG_ACTION_SMOOTHNESS_STANCE_SCALE, 4.0 * 1.0, 4.0 * LEG_ACTION_SMOOTHNESS_STANCE_SCALE * LEG_ACTION_STAIR_TURN_SCALE, 0.0]),
                atol=1e-5, rtol=0,
            )
            # Reset env 0 only: env 0 returns 0 on next step while env 1 stays live!
            sm_term.reset(torch.tensor([0], dtype=torch.long))
            sm_env.episode_length_buf[0] = 1; sm_env.episode_length_buf[1:] = 4
            sm_prev.copy_(sm_act); sm_act.zero_(); sm_act[:3, 0] = 0.0
            sm_after = sm_term(sm_env, sensor_cfg=wcfg)
            self.assertEqual(float(sm_after[0]), 0.0)
            self.assertGreater(float(sm_after[1]), 0.0)

        # 5. clipped_leg_joint_acc_l2: clips at 2e5, masks ep_len<=1, halves on active stairs_down turns.
        acc = torch.zeros(4, 12)
        acc[0, 0] = 100.0   # 1e4
        acc[1, 0] = 1000.0  # 1e6 -> clipped to 2e5
        acc[2, 0] = 100.0   # stairs_down turn -> 0.5e4
        acc[3, 0] = 100.0   # ep_len=1 -> 0.0
        acc_env = NS(
            num_envs=4, device="cpu", episode_length_buf=torch.tensor([10, 10, 10, 1], dtype=torch.long),
            scene={"robot": NS(data=NS(joint_acc=NS(torch=acc)))},
            command_manager=NS(get_command=lambda _: cmd_a),
        )
        lcfg = SceneEntityCfg("robot"); lcfg.joint_ids = list(range(12))
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_sd_turn_tmask):
            acc_val = mdp_terms.clipped_leg_joint_acc_l2(acc_env, lcfg)
        torch.testing.assert_close(acc_val, torch.tensor([1.0e4, 2.0e5, 1.0e4 * LEG_ACTION_STAIR_TURN_SCALE, 0.0]), atol=1e-3, rtol=0)

    def test_v0014e_caps_smoothness_and_early_flat_hip_margin(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            CAPS_SPATIAL_WEIGHT,
            CAPS_TEMPORAL_WEIGHT,
            FLAT_MOVE_HIP_MIN_SPEED_MPS,
            FLAT_MOVE_HIP_OUTWARD_L1_EXTRA,
            FLAT_MOVE_HIP_OUTWARD_L2_EXTRA,
            FLAT_MOVE_HIP_OUTWARD_MARGIN_RAD,
            FRESH_HIP_DEADBAND_RAD,
            FRESH_HIP_OVER_INWARD_RAD,
            FRESH_HIP_POS_PENALTY_WEIGHT,
            FRESH_HIP_TUCK_TARGET_RAD,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms
        from thunder_lab3.training.runner import apply_leg_caps_smoothness_step

        self.assertEqual(FRESH_HIP_TUCK_TARGET_RAD, 0.11)
        self.assertEqual(FRESH_HIP_DEADBAND_RAD, 0.010)
        self.assertEqual(FRESH_HIP_OVER_INWARD_RAD, 0.16)
        self.assertEqual(FRESH_HIP_POS_PENALTY_WEIGHT, -0.90)
        self.assertEqual(FLAT_MOVE_HIP_OUTWARD_MARGIN_RAD, 0.105)
        self.assertEqual(CAPS_TEMPORAL_WEIGHT, 0.0)
        self.assertEqual(CAPS_SPATIAL_WEIGHT, 0.0)

        rew = FreshRewardsCfg()
        self.assertEqual(
            rew.hip_pos_penalty_l1.params["flat_move_outward_margin_rad"],
            FLAT_MOVE_HIP_OUTWARD_MARGIN_RAD,
        )

        # 1. Early flat anti-splay margin (0.105 rad ~ 49.4 cm) fires across standstill & cruise,
        #    stays base-only on stairs (when stair_up extra is off) and during flat pure yaw:
        #    env 0: flat moving vx=1.0 at q_in=0.11 (49 cm) -> 0.0
        #    env 1: flat moving vx=1.0 at q_in=0.05 (54 cm gate edge!) -> triggers flat_out=0.055 strongly
        #    env 2: stairs moving vx=0.8 at q_in=0.05 -> base spring only (no flat_out extra)
        #    env 3: flat standing vx=0.0 at q_in=0.05 -> active at standstill (== env 1, cures 55-57 cm rear track!)
        #    env 4: flat pure yaw wz=1.5 at q_in=0.05 -> exempt from flat_out extra (preserves diagonal trot!)
        q_hip = torch.tensor([
            [-0.11, +0.11, +0.11, -0.11],
            [-0.05, +0.05, +0.05, -0.05],
            [-0.05, +0.05, +0.05, -0.05],
            [-0.05, +0.05, +0.05, -0.05],
            [-0.05, +0.05, +0.05, -0.05],
        ])
        cmd_h = torch.tensor([
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.5],
        ])
        h_env = NS(
            num_envs=5, device="cpu",
            scene={"robot": NS(
                joint_names=["fr_hip_joint", "fl_hip_joint", "rr_hip_joint", "rl_hip_joint"],
                data=NS(joint_pos=NS(torch=q_hip), default_joint_pos=NS(torch=torch.zeros_like(q_hip))),
            )},
            command_manager=NS(get_command=lambda _: cmd_h),
        )
        hcfg = SceneEntityCfg("robot"); hcfg.joint_ids = [0, 1, 2, 3]
        flat_m = torch.tensor([True, True, False, True, True])
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: flat_m if ts == ("flat",) else torch.zeros(5, dtype=torch.bool)):
            hc = mdp_terms.hip_deviation_l1(
                h_env, hcfg, straight_scale=2.5, tuck_target_rad=FRESH_HIP_TUCK_TARGET_RAD,
                deadband_rad=FRESH_HIP_DEADBAND_RAD, lateral_std=0.35, l2_scale=4.0,
                outward_l1_scale=1.5, outward_l2_scale=6.0,
                flat_move_outward_l1_extra=FLAT_MOVE_HIP_OUTWARD_L1_EXTRA,
                flat_move_outward_l2_extra=FLAT_MOVE_HIP_OUTWARD_L2_EXTRA,
                flat_move_min_speed_mps=FLAT_MOVE_HIP_MIN_SPEED_MPS,
                flat_move_outward_margin_rad=FLAT_MOVE_HIP_OUTWARD_MARGIN_RAD,
            )
        self.assertAlmostEqual(float(hc[0]), 0.0, places=6)
        self.assertGreater(float(hc[1]), float(hc[2]) * 2.5)
        torch.testing.assert_close(hc[1], hc[3], atol=1e-5, rtol=0)
        self.assertLess(float(hc[4]), float(hc[2]))  # pure yaw relaxes both straight_scale & flat_out

        # 2. Differentiable CAPS smoothness helper (disabled by default in v0.0.14g) still works when
        #    explicitly given nonzero weights and leaves wheel output weights/biases bit-identical.
        torch.manual_seed(7)
        class _DummyEnc(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Linear(530, 16)
            def forward(self, x):
                return torch.tanh(self.net(x)), torch.tensor(0.0)

        enc = _DummyEnc()
        head = torch.nn.Linear(16 + 53, 16)
        with torch.no_grad():
            head.weight *= 3.0
        pol = NS(
            student_moe_encoder=enc,
            actor=torch.nn.Sequential(head),
            actor_obs_normalizer=torch.nn.Identity(),
            single_obs_normalizer=torch.nn.Identity(),
        )
        wheel_w_before = head.weight[12:16].detach().clone()
        wheel_b_before = head.bias[12:16].detach().clone()
        opt = torch.optim.Adam(list(pol.actor.parameters()) + list(pol.student_moe_encoder.parameters()), lr=5e-3)
        obs_prev2 = torch.randn(64, 530)
        obs_prev = obs_prev2 + 0.05 * torch.randn(64, 530)
        obs_curr = obs_prev + 0.05 * torch.randn(64, 530)

        def _jac_w():
            with torch.no_grad():
                lat, _ = pol.student_moe_encoder(obs_curr)
                base = pol.actor(torch.cat((lat, obs_curr[:, -53:]), dim=-1))[:, :12]
                sq = 0.0
                for j in range(3):
                    p = obs_curr.clone(); p[:, 9 * 53 + j] += 0.02
                    lp, _ = pol.student_moe_encoder(p)
                    out_p = pol.actor(torch.cat((lp, p[:, -53:]), dim=-1))[:, :12]
                    sq += float(((out_p - base) / 0.02).square().sum(dim=-1).mean())
                return math.sqrt(sq / 12.0)

        # Zero-weight default is a clean no-op
        self.assertEqual(apply_leg_caps_smoothness_step(pol, opt, obs_prev, obs_curr, lr=5e-3, obs_prev2=obs_prev2), (0.0, 0.0))
        jw_before = _jac_w()
        lt0, ls0 = 0.0, 0.0
        for step_i in range(35):
            lt, ls = apply_leg_caps_smoothness_step(
                pol, opt, obs_prev, obs_curr, lr=5e-3,
                temporal_weight=0.04, spatial_weight=0.25, obs_prev2=obs_prev2,
            )
            if step_i == 0:
                lt0, ls0 = lt, ls
        jw_after = _jac_w()
        self.assertLess(jw_after, jw_before * 0.70)
        self.assertLess(lt, lt0 * 0.70)
        self.assertLess(ls, ls0 * 0.70)
        self.assertTrue(torch.equal(head.weight[12:16], wheel_w_before))
        self.assertTrue(torch.equal(head.bias[12:16], wheel_b_before))

    def test_v0014g_posture_anticollapse_and_smoothness_gating(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.config import (
            ENTROPY_COEF_FINAL,
            FRESH_SMOOTH_SYMMETRY_L1_SCALE,
            LEG_ACTION_RATE_STAIRS_UP_SCALE,
            LEG_ACTION_STAIRS_UP_SCALE,
            STAIR_UP_HIP_OUTWARD_L1_EXTRA,
            STAIR_UP_HIP_OUTWARD_L2_EXTRA,
            STAIR_UP_HIP_OUTWARD_MARGIN_RAD,
            STAIR_UPRIGHT_DOWN_PITCH_STD_DEG,
            STAIR_UPRIGHT_DOWN_TARGET_PITCH_DEG,
            STAIR_UPRIGHT_PROGRESS_UP_SCALE,
            STAIR_UPRIGHT_TARGET_DOWN_COS,
            STAIR_UPRIGHT_TARGET_LAG_M,
            STAIR_UPRIGHT_UP_FRONT_H_STD_M,
            STAIR_UPRIGHT_UP_TARGET_FRONT_H_M,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(ENTROPY_COEF_FINAL, 0.0005)
        self.assertEqual(FRESH_SMOOTH_SYMMETRY_L1_SCALE, 0.65)
        self.assertEqual(LEG_ACTION_RATE_STAIRS_UP_SCALE, 0.0)
        self.assertEqual(LEG_ACTION_STAIRS_UP_SCALE, 0.18)
        self.assertEqual(STAIR_UP_HIP_OUTWARD_MARGIN_RAD, 0.0)
        self.assertEqual(STAIR_UP_HIP_OUTWARD_L1_EXTRA, 0.0)
        self.assertEqual(STAIR_UP_HIP_OUTWARD_L2_EXTRA, 0.0)
        self.assertEqual(STAIR_UPRIGHT_PROGRESS_UP_SCALE, 0.42)
        self.assertEqual(STAIR_UPRIGHT_TARGET_DOWN_COS, 0.78)
        self.assertEqual(STAIR_UPRIGHT_TARGET_LAG_M, 0.08)
        self.assertEqual(STAIR_UPRIGHT_DOWN_TARGET_PITCH_DEG, 26.0)
        self.assertEqual(STAIR_UPRIGHT_DOWN_PITCH_STD_DEG, 5.5)
        self.assertEqual(STAIR_UPRIGHT_UP_TARGET_FRONT_H_M, 0.22)
        self.assertEqual(STAIR_UPRIGHT_UP_FRONT_H_STD_M, 0.055)

        rew = FreshRewardsCfg()
        self.assertEqual(rew.leg_action_rate_l2.params["stairs_up_scale"], 0.0)
        self.assertEqual(rew.leg_action_smoothness_l2.params["stairs_up_scale"], 0.18)
        self.assertEqual(rew.joint_acc_l2.params["stairs_up_scale"], 0.10)
        self.assertEqual(rew.smooth_leg_symmetry_l2.params["l1_scale"], 0.65)
        self.assertEqual(rew.hip_pos_penalty_l1.params["stair_up_outward_margin_rad"], 0.0)
        self.assertEqual(rew.stair_upright_progress_bonus.params["down_target_pitch_deg"], 26.0)
        self.assertEqual(rew.stair_upright_progress_bonus.params["up_target_front_h_m"], 0.22)

        # 1. smooth_leg_symmetry_l2 L1+L2 kills small 8 deg (0.14 rad) flat scissor legs (~3.5x stronger than L2 alone)
        #    while keeping stairs_up purely quadratic.
        q_sc = torch.zeros(2, 12)
        q_sc[:, 1] = 0.14  # FR thigh 8 deg off FL thigh=0 -> sq=0.0196, L1=0.14
        sc_env = NS(
            num_envs=2, device="cpu",
            scene={"robot": NS(joint_names=None, data=NS(joint_pos=NS(torch=q_sc)))},
            command_manager=NS(get_command=lambda _: torch.tensor([[3.0, 0.0, 0.0], [0.8, 0.0, 0.0]])),
        )
        scfg = SceneEntityCfg("robot"); scfg.joint_ids = list(range(12))
        flat_only = torch.tensor([True, False])
        su_only = torch.tensor([False, True])
        def _sm_tmask(_e, ts):
            if any(t in ts for t in mdp_terms.SMOOTH_ROLLING_TERRAINS):
                return flat_only
            if any(t in ts for t in mdp_terms.STAIRS_UP_TERRAINS):
                return su_only
            return torch.zeros(2, dtype=torch.bool)
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_sm_tmask):
            out_l1 = mdp_terms.smooth_leg_symmetry_l2(
                sc_env, scfg, stairs_up_scale=0.085, l1_scale=FRESH_SMOOTH_SYMMETRY_L1_SCALE,
            )
            out_l2 = mdp_terms.smooth_leg_symmetry_l2(
                sc_env, scfg, stairs_up_scale=0.085, l1_scale=0.0,
            )
        torch.testing.assert_close(out_l1[0], torch.tensor(0.14**2 + 0.65 * 0.14), atol=1e-5, rtol=0)
        self.assertGreater(float(out_l1[0] / out_l2[0]), 5.5)
        torch.testing.assert_close(out_l1[1], out_l2[1], atol=1e-6, rtol=0)  # stairs_up stays pure L2

        # 2. hip_deviation_l1 straight stairs_up anti-crab-splay guard: active on straight stairs_up, zero on stair turns.
        q_crab = torch.tensor([
            [-0.08, +0.08, +0.08, -0.08],  # env 0: straight stairs_up tucked (0.08 >= 0.05) -> no extra
            [+0.08, -0.08, -0.08, +0.08],  # env 1: straight stairs_up crab splayed (-0.08 -> 63 cm) -> strong extra
            [+0.08, -0.08, -0.08, +0.08],  # env 2: turning stairs_up (|wz|=0.8 >= 0.20) -> exempt!
        ])
        cmd_crab = torch.tensor([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.0, 0.8]])
        crab_env = NS(
            num_envs=3, device="cpu",
            scene={"robot": NS(
                joint_names=["fr_hip_joint", "fl_hip_joint", "rr_hip_joint", "rl_hip_joint"],
                data=NS(joint_pos=NS(torch=q_crab), default_joint_pos=NS(torch=torch.zeros_like(q_crab))),
            )},
            command_manager=NS(get_command=lambda _: cmd_crab),
        )
        hcfg = SceneEntityCfg("robot"); hcfg.joint_ids = [0, 1, 2, 3]
        su_all = torch.tensor([True, True, True])
        def _su_tmask(_e, ts):
            return su_all if any(t in ts for t in mdp_terms.STAIRS_UP_TERRAINS) else torch.zeros(3, dtype=torch.bool)
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_su_tmask):
            h_with = mdp_terms.hip_deviation_l1(
                crab_env, hcfg, straight_scale=2.5, tuck_target_rad=0.11, deadband_rad=0.01,
                lateral_std=0.35, l2_scale=4.0, outward_l1_scale=1.5, outward_l2_scale=6.0,
                stair_yaw_wall_scale=0.15, stair_yaw_scale=0.35,
                stair_up_outward_l1_extra=1.0,
                stair_up_outward_l2_extra=5.0,
                stair_up_outward_margin_rad=0.0,
            )
            h_base = mdp_terms.hip_deviation_l1(
                crab_env, hcfg, straight_scale=2.5, tuck_target_rad=0.11, deadband_rad=0.01,
                lateral_std=0.35, l2_scale=4.0, outward_l1_scale=1.5, outward_l2_scale=6.0,
                stair_yaw_wall_scale=0.15, stair_yaw_scale=0.35,
            )
        torch.testing.assert_close(h_with[0], h_base[0], atol=1e-6, rtol=0)
        self.assertGreater(float(h_with[1] - h_base[1]), 1.0)  # gentle straight crab penalty (rescuing wet 24cm)
        torch.testing.assert_close(h_with[2], h_base[2], atol=1e-6, rtol=0)  # stair turn untouched

        # 3. stair_upright_progress_bonus:
        #    (a) downhill nose-dive (31 deg vs 21 deg) loses >70% bonus (and >44 deg vanishes monotonically without hump)
        #    (b) uphill chest squat (front_h=0.15 m vs 0.28 m) loses >65% bonus while parked=0.0
        def _mk(f_h, r_h):
            pos = torch.zeros(12, 3)
            pos[0] = torch.tensor([+0.25, -0.10, 1.0]); pos[1] = torch.tensor([+0.25, +0.10, 1.0])
            pos[2] = torch.tensor([-0.25, -0.10, 1.0]); pos[3] = torch.tensor([-0.25, +0.10, 1.0])
            for li, h in enumerate([f_h, f_h, r_h, r_h]):
                pos[8 + li] = pos[li] + torch.tensor([0.0, 0.0, -h])
                pos[4 + li] = pos[8 + li] + torch.tensor([0.0, 0.0, 0.22])
            return pos

        bpos = torch.stack([
            _mk(0.35, 0.35),  # 0: stairs_down slope-parallel 35 deg -> 1.0
            _mk(0.35, 0.35),  # 1: stairs_down nose-dive 47 deg -> < 0.25
            _mk(0.35, 0.35),  # 2: stairs_down shove 60 deg -> 0.0 (monotone, no hump!)
            _mk(0.24, 0.35),  # 3: stairs_up proud chest 24 cm -> up_scale (0.42)
            _mk(0.11, 0.38),  # 4: stairs_up squatted chest 11 cm -> < 0.35 * up_scale
        ])
        cmd_u = torch.tensor([[0.65, 0.0, 0.0]] * 3 + [[0.80, 0.0, 0.0]] * 2)
        vel_u = cmd_u.clone()
        p35, p47, p60 = math.radians(35.0), math.radians(47.0), math.radians(60.0)
        grav_u = torch.tensor([
            [math.sin(p35), 0.0, -math.cos(p35)],
            [math.sin(p47), 0.0, -math.cos(p47)],
            [math.sin(p60), 0.0, -math.cos(p60)],
            [-math.sin(p35), 0.0, -math.cos(p35)],
            [-math.sin(p35), 0.0, -math.cos(p35)],
        ])
        quat_u = quat_from_euler_xyz(torch.zeros(5), torch.zeros(5), torch.zeros(5))
        u_env = NS(
            num_envs=5, device="cpu",
            scene={"robot": NS(data=NS(
                body_link_pos_w=NS(torch=bpos), root_quat_w=NS(torch=quat_u),
                root_lin_vel_b=NS(torch=vel_u), projected_gravity_b=NS(torch=grav_u),
            ))},
            command_manager=NS(get_command=lambda _: cmd_u),
        )
        ucfg = SceneEntityCfg("robot"); ucfg.body_ids = list(range(12))
        sd_u = torch.tensor([True, True, True, False, False])
        su_u = torch.tensor([False, False, False, True, True])
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: sd_u if ts == mdp_terms.STAIRS_DOWN_TERRAINS else (su_u if ts == mdp_terms.STAIRS_UP_TERRAINS else torch.zeros(5, dtype=torch.bool))):
            bon = mdp_terms.stair_upright_progress_bonus(u_env, ucfg, down_target_pitch_deg=35.0, down_pitch_std_deg=4.5)
        torch.testing.assert_close(bon[0], torch.tensor(1.0), atol=1e-4, rtol=0)
        self.assertLess(float(bon[1]), 0.25)
        self.assertAlmostEqual(float(bon[2]), 0.0, places=4)
        torch.testing.assert_close(bon[3], torch.tensor(STAIR_UPRIGHT_PROGRESS_UP_SCALE), atol=1e-4, rtol=0)
        self.assertLess(float(bon[4]), 0.35 * STAIR_UPRIGHT_PROGRESS_UP_SCALE)

        # 4. stairs_up_scale relaxation on leg_action_rate_l2 (0.0x), LegActionSmoothnessL2 (0.25x),
        #    and clipped_leg_joint_acc_l2 (0.25x) while keeping flat & stairs_down at 1.0x!
        act_g = torch.zeros(3, 16); prev_g = torch.zeros(3, 16)
        act_g[:, 0] = 1.0
        cmd_g = torch.tensor([[1.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.65, 0.0, 0.0]])  # 0=flat, 1=stairs_up, 2=stairs_down
        acc_g = torch.zeros(3, 12); acc_g[:, 0] = 100.0
        forces_g = torch.zeros(3, 4, 3); forces_g[:, :, 2] = 120.0
        class _GScene(dict):
            sensors = {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=forces_g)))}
        g_scene = _GScene({"robot": NS(data=NS(joint_acc=NS(torch=acc_g)))})
        g_env = NS(
            num_envs=3, device="cpu", episode_length_buf=torch.tensor([10, 10, 10], dtype=torch.long),
            scene=g_scene,
            action_manager=NS(action=act_g, prev_action=prev_g),
            command_manager=NS(get_command=lambda _: cmd_g),
        )
        su_g = torch.tensor([False, True, False])
        def _g_tmask(_e, ts):
            if ts == mdp_terms.STAIRS_UP_TERRAINS:
                return su_g
            return torch.tensor([False, True, True]) if any(t in ts for t in mdp_terms.STAIRS_UP_TERRAINS) else torch.zeros(3, dtype=torch.bool)
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        lcfg = SceneEntityCfg("robot"); lcfg.joint_ids = list(range(12))
        sm_g = mdp_terms.LegActionSmoothnessL2(NS(params={}), g_env)
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_g_tmask):
            r_rate = mdp_terms.leg_action_rate_l2(g_env)
            r_acc = mdp_terms.clipped_leg_joint_acc_l2(g_env, lcfg)
            sm_g(g_env, sensor_cfg=wcfg); sm_g(g_env, sensor_cfg=wcfg)
            r_sm = sm_g(g_env, sensor_cfg=wcfg)
        torch.testing.assert_close(r_rate, torch.tensor([1.0, 0.0, 1.0]), atol=1e-6, rtol=0)
        torch.testing.assert_close(r_acc, torch.tensor([1.0e4, 0.10e4, 1.0e4]), atol=1e-3, rtol=0)
        torch.testing.assert_close(r_sm[1], r_sm[0] * 0.18, atol=1e-5, rtol=0)
        torch.testing.assert_close(r_sm[2], r_sm[0], atol=1e-5, rtol=0)

    def test_v0014i_compliance_quiet_landing_and_posture_fixes(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            AIRBORNE_WHEEL_DESCENT_FLAT_SCALE,
            AIRBORNE_WHEEL_DESCENT_FLAT_THRESH_MPS,
            AIRBORNE_WHEEL_DESCENT_L1_SCALE,
            AIRBORNE_WHEEL_DESCENT_STAIRS_DOWN_SCALE,
            AIRBORNE_WHEEL_DESCENT_STAIRS_DOWN_THRESH_MPS,
            AIRBORNE_WHEEL_DESCENT_STAIRS_UP_SCALE,
            AIRBORNE_WHEEL_DESCENT_STAIR_TURN_SCALE,
            AIRBORNE_WHEEL_DESCENT_WEIGHT,
            CONTACT_FORCE_THRESHOLD_N,
            FLAT_LOW_SPEED_BAND_PROB,
            FRESH_ANG_VEL_XY_FLAT_SCALE,
            FRESH_ANG_VEL_XY_STAIRS_DOWN_SCALE,
            FRESH_ANG_VEL_XY_STAIRS_UP_SCALE,
            FRESH_ANG_VEL_XY_STAIR_TURN_SCALE,
            FRESH_ANG_VEL_XY_WEIGHT,
            FRESH_HEIGHT_MAX_REF_LAG,
            FRESH_TOUCHDOWN_FLAT_SCALE,
            FRESH_TOUCHDOWN_L1_SCALE,
            FRESH_TOUCHDOWN_STAIRS_DOWN_SCALE,
            FRESH_TOUCHDOWN_STAIRS_UP_SCALE,
            FRESH_TOUCHDOWN_STAIR_TURN_SCALE,
            FRESH_TOUCHDOWN_VEL_THRESHOLD_MPS,
            KNEE_COLLAPSE_STAIRS_UP_MIN_CALF_RAD,
            LEG_JOINT_ACC_FLAT_SCALE,
            LEG_JOINT_ACC_STAIRS_DOWN_SCALE,
            LEG_JOINT_ACC_STAIRS_UP_SCALE,
            LEG_TORQUE_RATE_FLAT_SCALE,
            LEG_TORQUE_RATE_L2_WEIGHT,
            LEG_TORQUE_RATE_STAIRS_DOWN_SCALE,
            LEG_TORQUE_RATE_STAIRS_UP_SCALE,
            LEG_TORQUE_RATE_STAIR_TURN_SCALE,
            REGEN_STAIRS_DOWN_JOINT_THRESHOLD_W,
            STAIRS_DOWN_LEG_VEL_SCALE_RAD_S,
            STAIRS_DOWN_MAX_LEG_VEL_RAD_S,
            STUDENT_ENC_LR_FINAL,
            SYMMETRY_MIRROR_LOSS_COEF,
            TEACHER_ENV_RATIO,
            WHEEL_IMPACT_RATE_FLAT_SCALE,
            WHEEL_IMPACT_RATE_L1_SCALE,
            WHEEL_IMPACT_RATE_SCALE_N,
            WHEEL_IMPACT_RATE_STAIRS_DOWN_SCALE,
            WHEEL_IMPACT_RATE_STAIRS_UP_SCALE,
            WHEEL_IMPACT_RATE_STAIR_TURN_SCALE,
            WHEEL_IMPACT_RATE_THRESHOLD_N,
            WHEEL_IMPACT_RATE_WEIGHT,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 1. Verify v0.0.14k constants & FreshRewardsCfg terrain-gated wiring
        self.assertEqual(TEACHER_ENV_RATIO, 0.32)
        self.assertEqual(STUDENT_ENC_LR_FINAL, 6.0e-4)
        self.assertEqual(SYMMETRY_MIRROR_LOSS_COEF, 0.035)
        self.assertEqual(FLAT_LOW_SPEED_BAND_PROB, 0.12)
        self.assertEqual(KNEE_COLLAPSE_STAIRS_UP_MIN_CALF_RAD, 1.06)
        self.assertEqual(FRESH_HEIGHT_MAX_REF_LAG, 0.26)
        self.assertEqual(REGEN_STAIRS_DOWN_JOINT_THRESHOLD_W, 70.0)
        self.assertEqual(STAIRS_DOWN_MAX_LEG_VEL_RAD_S, 5.2)
        self.assertEqual(STAIRS_DOWN_LEG_VEL_SCALE_RAD_S, 2.5)
        self.assertEqual(CONTACT_FORCE_THRESHOLD_N, 1000.0)
        self.assertEqual(FRESH_TOUCHDOWN_VEL_THRESHOLD_MPS, 0.12)
        self.assertEqual(FRESH_TOUCHDOWN_L1_SCALE, 0.30)
        self.assertEqual(FRESH_TOUCHDOWN_STAIRS_UP_SCALE, 0.0)
        self.assertEqual(FRESH_TOUCHDOWN_STAIR_TURN_SCALE, 0.0)
        self.assertEqual(LEG_TORQUE_RATE_STAIRS_UP_SCALE, 0.0)
        self.assertEqual(WHEEL_IMPACT_RATE_STAIRS_UP_SCALE, 0.0)
        self.assertEqual(WHEEL_IMPACT_RATE_STAIR_TURN_SCALE, 0.0)
        self.assertEqual(AIRBORNE_WHEEL_DESCENT_STAIRS_UP_SCALE, 0.0)
        self.assertEqual(AIRBORNE_WHEEL_DESCENT_STAIR_TURN_SCALE, 0.0)

        rew = FreshRewardsCfg()
        self.assertIs(rew.ang_vel_xy_l2.func, mdp_terms.terrain_aware_ang_vel_xy_l2)
        self.assertEqual(rew.ang_vel_xy_l2.weight, FRESH_ANG_VEL_XY_WEIGHT)
        self.assertEqual(rew.ang_vel_xy_l2.params["flat_scale"], FRESH_ANG_VEL_XY_FLAT_SCALE)
        self.assertEqual(rew.ang_vel_xy_l2.params["stairs_down_scale"], FRESH_ANG_VEL_XY_STAIRS_DOWN_SCALE)
        self.assertIs(rew.airborne_wheel_descent_l2.func, mdp_terms.airborne_wheel_descent_l2)
        self.assertEqual(rew.airborne_wheel_descent_l2.weight, AIRBORNE_WHEEL_DESCENT_WEIGHT)
        self.assertEqual(rew.airborne_wheel_descent_l2.params["stairs_up_scale"], 0.0)
        self.assertEqual(rew.joint_acc_l2.params["flat_scale"], LEG_JOINT_ACC_FLAT_SCALE)
        self.assertEqual(rew.joint_acc_l2.params["stairs_down_scale"], LEG_JOINT_ACC_STAIRS_DOWN_SCALE)
        self.assertEqual(rew.joint_acc_l2.params["stairs_up_scale"], LEG_JOINT_ACC_STAIRS_UP_SCALE)
        self.assertIs(rew.leg_torque_rate_l2.func, mdp_terms.LegTorqueRateL2)
        self.assertEqual(rew.leg_torque_rate_l2.weight, LEG_TORQUE_RATE_L2_WEIGHT)
        self.assertEqual(rew.leg_torque_rate_l2.params["flat_scale"], LEG_TORQUE_RATE_FLAT_SCALE)
        self.assertEqual(rew.leg_torque_rate_l2.params["stairs_down_scale"], LEG_TORQUE_RATE_STAIRS_DOWN_SCALE)
        self.assertEqual(rew.leg_torque_rate_l2.params["stairs_up_scale"], LEG_TORQUE_RATE_STAIRS_UP_SCALE)
        self.assertIs(rew.wheel_impact_rate_l2.func, mdp_terms.WheelImpactRateL2)
        self.assertEqual(rew.wheel_impact_rate_l2.weight, WHEEL_IMPACT_RATE_WEIGHT)
        self.assertEqual(rew.wheel_impact_rate_l2.params["threshold_n"], WHEEL_IMPACT_RATE_THRESHOLD_N)
        self.assertEqual(rew.wheel_impact_rate_l2.params["flat_scale"], WHEEL_IMPACT_RATE_FLAT_SCALE)
        self.assertEqual(rew.touchdown_velocity_l2.params["velocity_threshold"], FRESH_TOUCHDOWN_VEL_THRESHOLD_MPS)
        self.assertEqual(rew.touchdown_velocity_l2.params["l1_scale"], FRESH_TOUCHDOWN_L1_SCALE)
        self.assertEqual(rew.touchdown_velocity_l2.params["flat_scale"], FRESH_TOUCHDOWN_FLAT_SCALE)
        self.assertEqual(rew.touchdown_velocity_l2.params["stairs_up_scale"], FRESH_TOUCHDOWN_STAIRS_UP_SCALE)
        self.assertEqual(rew.contact_forces.params["threshold"], CONTACT_FORCE_THRESHOLD_N)

        # 2. TouchdownVelocity L1+L2 blend + full 4-tier terrain gating (flat 1.25x, stairs_down 1.85x,
        #    stairs_up 0.45x, stair_turn 0.45x, emergency pitch 58 deg -> 0.0).
        td_vel = torch.zeros(5, 4, 3)
        td_vel[:, 0, 2] = -0.52  # wheel 0 descending at 0.52 m/s -> excess 0.40 m/s
        first_c = torch.zeros(5, 4, dtype=torch.bool)
        first_c[:, 0] = True
        grav_td = torch.tensor(
            [[0.0, 0.0, -1.0]] * 4
            + [[math.sin(math.radians(58.0)), 0.0, -math.cos(math.radians(58.0))]]
        )
        cmd_td = torch.tensor([
            [1.0, 0.0, 0.0],  # 0: flat straight -> flat_scale (1.25)
            [0.65, 0.0, 0.0], # 1: stairs_down straight -> stairs_down_scale (1.85)
            [0.80, 0.0, 0.0], # 2: stairs_up straight -> stairs_up_scale (0.45)
            [0.65, 0.0, 0.8], # 3: stairs_down turn -> stair_turn_scale (0.45)
            [0.65, 0.0, 0.0], # 4: stairs_down 58 deg shove -> 0.0
        ])
        td_sensor = NS(body_names=["fr_foot_Link", "fl_foot_Link", "rr_foot_Link", "rl_foot_Link"],
                       compute_first_contact=lambda _dt: first_c)
        td_robot = NS(body_names=["fr_foot_Link", "fl_foot_Link", "rr_foot_Link", "rl_foot_Link"],
                      data=NS(body_lin_vel_w=NS(torch=td_vel), projected_gravity_b=NS(torch=grav_td)))
        td_env = NS(
            num_envs=5, device="cpu", step_dt=0.02,
            scene=type("S", (dict,), {"sensors": {"contact_forces": td_sensor}})({"robot": td_robot}),
            command_manager=NS(get_command=lambda _: cmd_td),
        )
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        bcfg = SceneEntityCfg("robot"); bcfg.body_ids = [0, 1, 2, 3]
        td_term = mdp_terms.TouchdownVelocity(NS(params={"asset_cfg": bcfg, "sensor_cfg": wcfg}), td_env)
        td_term.previous[:, 0] = -0.52
        fl_td = torch.tensor([True, False, False, False, False])
        sd_td = torch.tensor([False, True, False, True, True])
        su_td = torch.tensor([False, False, True, False, False])
        def _td_tmask(_e, ts):
            m = torch.zeros(5, dtype=torch.bool)
            if any(t in ts for t in mdp_terms.SMOOTH_ROLLING_TERRAINS):
                m = m | fl_td
            if any(t in ts for t in mdp_terms.STAIRS_DOWN_TERRAINS):
                m = m | sd_td
            if any(t in ts for t in mdp_terms.STAIRS_UP_TERRAINS):
                m = m | su_td
            return m
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_td_tmask):
            c_l12 = td_term(
                td_env, bcfg, wcfg, velocity_threshold=0.12, l1_scale=0.30,
                flat_scale=FRESH_TOUCHDOWN_FLAT_SCALE,
                stairs_down_scale=FRESH_TOUCHDOWN_STAIRS_DOWN_SCALE,
                stairs_up_scale=FRESH_TOUCHDOWN_STAIRS_UP_SCALE,
                stair_turn_scale=FRESH_TOUCHDOWN_STAIR_TURN_SCALE,
                emergency_pitch_deg=40.0,
            )
            td_term.previous[:, 0] = -0.52
            c_l2 = td_term(td_env, bcfg, wcfg, velocity_threshold=0.12, stairs_down_scale=1.55, l1_scale=0.0)
        expected_base = 0.40 ** 2 + 0.30 * 0.40
        torch.testing.assert_close(
            c_l12,
            torch.tensor([
                expected_base * FRESH_TOUCHDOWN_FLAT_SCALE,
                expected_base * FRESH_TOUCHDOWN_STAIRS_DOWN_SCALE,
                expected_base * FRESH_TOUCHDOWN_STAIRS_UP_SCALE,
                expected_base * FRESH_TOUCHDOWN_STAIR_TURN_SCALE,
                0.0,
            ]),
            atol=1e-5, rtol=0,
        )
        torch.testing.assert_close(c_l2[:2], torch.tensor([0.16, 0.16 * 1.55]), atol=1e-5, rtol=0)

        # 3. WheelImpactRateL2: 200 Hz substep jump detection, smooth-cruise 0.0, 4-tier terrain scaling
        #    (flat 1.15x, stairs_down 2.00x, stairs_up 0.0x, emergency >54 deg -> 0.0), partial reset.
        n = 5
        hist = torch.zeros(n, 4, 4, 3)  # newest-first [N, H=4, W=4, 3]
        hist[:, :, :, 2] = 120.0
        grav_i = torch.tensor([[0.0, 0.0, -1.0]] * 4 + [[math.sin(math.radians(58.0)), 0.0, -math.cos(math.radians(58.0))]])
        cmd_i = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.65, 0.0, 0.0], [0.80, 0.0, 0.0], [0.65, 0.0, 0.0]])
        imp_sensor = NS(data=NS(net_normal_forces_w_history=NS(torch=hist)))
        imp_env = NS(
            num_envs=n, device="cpu", episode_length_buf=torch.ones(n, dtype=torch.long),
            scene=type("S", (dict,), {"sensors": {"contact_forces": imp_sensor}})({
                "robot": NS(data=NS(projected_gravity_b=NS(torch=grav_i)))
            }),
            command_manager=NS(get_command=lambda _: cmd_i),
        )
        imp_term = mdp_terms.WheelImpactRateL2(NS(params={"sensor_cfg": wcfg}), imp_env)
        fl_m = torch.tensor([True, True, False, False, False])
        sd_m = torch.tensor([False, False, True, False, True])
        su_m = torch.tensor([False, False, False, True, False])
        def _imp_tmask(_e, ts):
            m = torch.zeros(n, dtype=torch.bool)
            if any(t in ts for t in mdp_terms.SMOOTH_ROLLING_TERRAINS):
                m = m | fl_m
            if any(t in ts for t in mdp_terms.STAIRS_DOWN_TERRAINS):
                m = m | sd_m
            if any(t in ts for t in mdp_terms.STAIRS_UP_TERRAINS):
                m = m | su_m
            return m
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_imp_tmask):
            torch.testing.assert_close(imp_term(imp_env, wcfg), torch.zeros(n), atol=1e-6, rtol=0)
            imp_env.episode_length_buf[:] = 2
            hist_jump = torch.zeros(n, 4, 4, 3)
            hist_jump[:, :, :, 2] = 120.0
            hist_jump[1:, 1, 0, 2] = 540.0  # transient mid-step spike on wheel 0 (decays back to 120 at newest idx 0!)
            imp_sensor.data.net_normal_forces_w_history = NS(torch=hist_jump)
            imp_v = imp_term(imp_env, wcfg)
            expected_u = (420.0 - WHEEL_IMPACT_RATE_THRESHOLD_N) / WHEEL_IMPACT_RATE_SCALE_N
            base_c = expected_u ** 2 + WHEEL_IMPACT_RATE_L1_SCALE * expected_u
            torch.testing.assert_close(
                imp_v,
                torch.tensor([0.0, base_c * WHEEL_IMPACT_RATE_FLAT_SCALE, base_c * WHEEL_IMPACT_RATE_STAIRS_DOWN_SCALE,
                              base_c * WHEEL_IMPACT_RATE_STAIRS_UP_SCALE, 0.0]),
                atol=1e-4, rtol=0,
            )
            imp_term.reset(torch.tensor([2], dtype=torch.long))
            imp_env.episode_length_buf[2] = 1; imp_env.episode_length_buf[[0, 1, 3, 4]] = 3
            imp_after = imp_term(imp_env, wcfg)
            self.assertEqual(float(imp_after[2]), 0.0)
            self.assertAlmostEqual(float(imp_after[1]), base_c * WHEEL_IMPACT_RATE_FLAT_SCALE, places=4)

        # 4. LegTorqueRateL2: active compliance penalty on ||tau_t - tau_{t-1}||^2 with 4-tier terrain scaling
        #    (flat 1.30x, stairs_down turn 0.45x, stairs_up 0.0x, emergency pitch 58 deg -> 0.0) & partial reset.
        tau0 = torch.zeros(n, 12)
        tr_env = NS(
            num_envs=n, device="cpu", episode_length_buf=torch.ones(n, dtype=torch.long),
            scene={"robot": NS(data=NS(applied_torque=NS(torch=tau0), projected_gravity_b=NS(torch=grav_i)))},
            command_manager=NS(get_command=lambda _: torch.tensor([
                [1.0, 0.0, 0.0],  # 0: flat steady (dTau=0 -> 0)
                [1.0, 0.0, 0.0],  # 1: flat jump +10 Nm -> 100 * flat_scale (1.30)
                [0.65, 0.0, 0.8], # 2: stairs_down active turn -> 0.45 * 100
                [0.80, 0.0, 0.0], # 3: stairs_up straight -> 0.0 * 100
                [0.65, 0.0, 0.0], # 4: stairs_down emergency 58 deg -> 0.0
            ])),
        )
        lcfg = SceneEntityCfg("robot"); lcfg.joint_ids = list(range(12))
        tr_term = mdp_terms.LegTorqueRateL2(NS(params={"asset_cfg": lcfg}), tr_env)
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_imp_tmask):
            torch.testing.assert_close(tr_term(tr_env, lcfg), torch.zeros(n), atol=1e-6, rtol=0)
            tr_env.episode_length_buf[:] = 2
            tau1 = torch.zeros(n, 12); tau1[1:, 0] = 10.0
            tr_env.scene["robot"].data.applied_torque = NS(torch=tau1)
            tr_v = tr_term(tr_env, lcfg)
            torch.testing.assert_close(
                tr_v,
                torch.tensor([0.0, 100.0 * LEG_TORQUE_RATE_FLAT_SCALE, 100.0 * LEG_TORQUE_RATE_STAIR_TURN_SCALE,
                              0.0, 0.0]),
                atol=1e-4, rtol=0,
            )
            tr_term.reset(torch.tensor([1], dtype=torch.long))
            tr_env.episode_length_buf[1] = 1; tr_env.episode_length_buf[[0, 2, 3, 4]] = 3
            tau2 = torch.zeros(n, 12)
            tr_env.scene["robot"].data.applied_torque = NS(torch=tau2)
            tr_after = tr_term(tr_env, lcfg)
            self.assertEqual(float(tr_after[1]), 0.0)
            self.assertAlmostEqual(float(tr_after[2]), 100.0 * LEG_TORQUE_RATE_STAIR_TURN_SCALE, places=4)
            self.assertEqual(float(tr_after[3]), 0.0)

        # 5. airborne_wheel_descent_l2 (cat-paw dense probing) & terrain_aware_ang_vel_xy_l2 (chassis grace):
        #    6 envs: 0=flat grounded (0), 1=flat airborne -1.45 m/s (excess 1.0 * 1.20x),
        #            2=stairs_down brisk -0.70 m/s (<=0.78 -> 0), 3=stairs_down plunge -1.78 m/s (excess 1.0 * 1.80x),
        #            4=stairs_up plunge -2.50 m/s (0.0x exempt!), 5=stairs_down shove 58 deg -> 0.0
        n6 = 6
        f6 = torch.zeros(n6, 4, 3); f6[0, :, 2] = 120.0; f6[1:, 1:, 2] = 120.0  # wheel 0 airborne on envs 1..5
        v6 = torch.zeros(n6, 4, 3)
        v6[0, 0, 2] = -2.0; v6[1, 0, 2] = -(AIRBORNE_WHEEL_DESCENT_FLAT_THRESH_MPS + 1.0)
        v6[2, 0, 2] = -0.70; v6[3, 0, 2] = -(AIRBORNE_WHEEL_DESCENT_STAIRS_DOWN_THRESH_MPS + 1.0)
        v6[4, 0, 2] = -2.50; v6[5, 0, 2] = -2.50
        ang6 = torch.zeros(n6, 3); ang6[:, 0] = 1.0  # wx=1.0 -> sq=1.0
        grav6 = torch.tensor([[0.0, 0.0, -1.0]] * 5 + [[math.sin(math.radians(58.0)), 0.0, -math.cos(math.radians(58.0))]])
        cmd6 = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.65, 0.0, 0.0], [0.65, 0.0, 0.0], [0.80, 0.0, 0.0], [0.65, 0.0, 0.0]])
        env6 = NS(
            num_envs=n6, device="cpu", episode_length_buf=torch.full((n6,), 10, dtype=torch.long),
            scene=type("S", (dict,), {"sensors": {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=f6)))}})({
                "robot": NS(data=NS(
                    body_lin_vel_w=NS(torch=v6),
                    root_ang_vel_b=NS(torch=ang6),
                    projected_gravity_b=NS(torch=grav6),
                ))
            }),
            command_manager=NS(get_command=lambda _: cmd6),
        )
        fl6 = torch.tensor([True, True, False, False, False, False])
        sd6 = torch.tensor([False, False, True, True, False, True])
        su6 = torch.tensor([False, False, False, False, True, False])
        def _tmask6(_e, ts):
            m = torch.zeros(n6, dtype=torch.bool)
            if any(t in ts for t in mdp_terms.SMOOTH_ROLLING_TERRAINS):
                m = m | fl6
            if any(t in ts for t in mdp_terms.STAIRS_DOWN_TERRAINS):
                m = m | sd6
            if any(t in ts for t in mdp_terms.STAIRS_UP_TERRAINS):
                m = m | su6
            return m
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_tmask6):
            aw_v = mdp_terms.airborne_wheel_descent_l2(env6, bcfg, wcfg)
            ang_v = mdp_terms.terrain_aware_ang_vel_xy_l2(env6)
        unit_aw = 1.0 ** 2 + AIRBORNE_WHEEL_DESCENT_L1_SCALE * 1.0
        torch.testing.assert_close(
            aw_v,
            torch.tensor([
                0.0,
                unit_aw * AIRBORNE_WHEEL_DESCENT_FLAT_SCALE,
                0.0,
                unit_aw * AIRBORNE_WHEEL_DESCENT_STAIRS_DOWN_SCALE,
                0.0,
                0.0,
            ]),
            atol=1e-4, rtol=0,
        )
        torch.testing.assert_close(
            ang_v,
            torch.tensor([
                FRESH_ANG_VEL_XY_FLAT_SCALE,
                FRESH_ANG_VEL_XY_FLAT_SCALE,
                FRESH_ANG_VEL_XY_STAIRS_DOWN_SCALE,
                FRESH_ANG_VEL_XY_STAIRS_DOWN_SCALE,
                FRESH_ANG_VEL_XY_STAIRS_UP_SCALE,
                0.0,
            ]),
            atol=1e-4, rtol=0,
        )
        # Spawn reset step (ep_len=1) masks airborne_wheel_descent_l2 to 0.0
        env6.episode_length_buf[:] = 1
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_tmask6):
            torch.testing.assert_close(mdp_terms.airborne_wheel_descent_l2(env6, bcfg, wcfg), torch.zeros(n6), atol=1e-6, rtol=0)

        # 6. v0.0.14k anti-roll-cheat on stairs_down (StairStraightCourse + stair_upright_progress_bonus)
        #    and 1.60x flat rear-hip outward restoring pull.
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.config import (
            FLAT_MOVE_HIP_REAR_OUTWARD_SCALE,
            STAIR_STRAIGHT_DOWN_ROLL_DEADBAND,
            STAIR_UPRIGHT_DOWN_TARGET_ROLL_DEG,
            STAIR_UPRIGHT_TARGET_ROLL_DEG,
        )
        self.assertEqual(FLAT_MOVE_HIP_REAR_OUTWARD_SCALE, 1.38)
        self.assertEqual(STAIR_STRAIGHT_DOWN_ROLL_DEADBAND, 0.040)
        self.assertEqual(STAIR_UPRIGHT_TARGET_ROLL_DEG, 3.0)
        self.assertEqual(STAIR_UPRIGHT_DOWN_TARGET_ROLL_DEG, 2.8)

        # 6a. StairStraightCourse downhill square roll guard: <=2.6 deg free, 12 deg roll-cheat sharply penalized,
        #     oblique (30 deg yaw) exempt, 58 deg shove attenuated to 0.0.
        ssc = object.__new__(mdp_terms.StairStraightCourse)
        ssc.ref_yaw = torch.zeros(4); ssc.active_prev = torch.zeros(4, dtype=torch.bool); ssc.is_square_stair = torch.zeros(4, dtype=torch.bool)
        q_r = quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.tensor([0.0, 0.0, 0.52, 0.0]))
        r2, r12, p58 = math.radians(2.0), math.radians(12.0), math.radians(58.0)
        g_r = torch.tensor([
            [0.0, math.sin(r2), -math.cos(r2)],    # 0: square DN 2 deg roll -> 0.0
            [0.0, math.sin(r12), -math.cos(r12)],  # 1: square DN 12 deg roll-cheat -> strong penalty
            [0.0, math.sin(r12), -math.cos(r12)],  # 2: oblique DN 12 deg roll -> 0.0 (exempt!)
            [math.sin(p58), math.sin(r12) * 0.2, -math.cos(p58)],  # 3: 58 deg shove -> roll cost attenuated to 0.0
        ])
        ssc_env = NS(
            num_envs=4, device="cpu", episode_length_buf=torch.tensor([1, 1, 1, 1], dtype=torch.long),
            scene={"robot": NS(data=NS(
                root_quat_w=NS(torch=q_r), root_lin_vel_b=NS(torch=torch.tensor([[0.65, 0.0, 0.0]] * 4)),
                root_ang_vel_b=NS(torch=torch.zeros(4, 3)), projected_gravity_b=NS(torch=g_r),
            ))},
            command_manager=NS(get_command=lambda _: torch.tensor([[0.65, 0.0, 0.0]] * 4)),
        )
        sd_only = lambda _e, ts: torch.ones(4, dtype=torch.bool) if any(t in ts for t in mdp_terms.STAIRS_DOWN_TERRAINS) else torch.zeros(4, dtype=torch.bool)
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=sd_only):
            c_dn = ssc(ssc_env, normal_realign_prob=0.0)
        torch.testing.assert_close(c_dn[0], torch.tensor(0.0), atol=1e-5, rtol=0)
        self.assertGreater(float(c_dn[1]), 1.0)
        torch.testing.assert_close(c_dn[2], torch.tensor(0.0), atol=1e-5, rtol=0)
        torch.testing.assert_close(c_dn[3], torch.tensor(0.0), atol=1e-5, rtol=0)

        # 6b. stair_upright_progress_bonus roll poise factor: 2 deg -> 1.0, 12.3 deg -> < 0.05, oblique 30 deg -> 1.0.
        def _mk_u():
            pos = torch.zeros(12, 3)
            pos[0] = torch.tensor([+0.25, -0.10, 1.0]); pos[1] = torch.tensor([+0.25, +0.10, 1.0])
            pos[2] = torch.tensor([-0.25, -0.10, 1.0]); pos[3] = torch.tensor([-0.25, +0.10, 1.0])
            for li in range(4):
                pos[8 + li] = pos[li] + torch.tensor([0.0, 0.0, -0.35])
                pos[4 + li] = pos[8 + li] + torch.tensor([0.0, 0.0, 0.22])
            return pos
        bp_r = torch.stack([_mk_u()] * 3)
        q_ur = quat_from_euler_xyz(torch.zeros(3), torch.zeros(3), torch.tensor([0.0, 0.0, 0.52]))
        r123 = math.radians(12.3)
        g_ur = torch.tensor([
            [0.0, math.sin(r2), -math.cos(r2)],
            [0.0, math.sin(r123), -math.cos(r123)],
            [0.0, math.sin(r123), -math.cos(r123)],
        ])
        ur_env = NS(
            num_envs=3, device="cpu",
            scene={"robot": NS(data=NS(
                body_link_pos_w=NS(torch=bp_r), root_quat_w=NS(torch=q_ur),
                root_lin_vel_b=NS(torch=torch.tensor([[0.65, 0.0, 0.0]] * 3)),
                projected_gravity_b=NS(torch=g_ur),
            ))},
            command_manager=NS(get_command=lambda _: torch.tensor([[0.65, 0.0, 0.0]] * 3)),
        )
        ucfg_r = SceneEntityCfg("robot"); ucfg_r.body_ids = list(range(12))
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(3, dtype=torch.bool) if ts == mdp_terms.STAIRS_DOWN_TERRAINS else torch.zeros(3, dtype=torch.bool)):
            b_ur = mdp_terms.stair_upright_progress_bonus(ur_env, ucfg_r)
        torch.testing.assert_close(b_ur[0], torch.tensor(1.0), atol=1e-4, rtol=0)
        self.assertLess(float(b_ur[1]), 0.05)
        torch.testing.assert_close(b_ur[2], torch.tensor(1.0), atol=1e-4, rtol=0)

        # 6c. hip_deviation_l1 rear-hip 1.60x flat outward restoring pull strictly > front-hip pull at equal splay.
        q_hr = torch.tensor([
            [-0.04, +0.11, +0.11, -0.11],  # env 0: only FR (front) drifted to 0.04 rad
            [-0.11, +0.11, +0.04, -0.11],  # env 1: only RR (rear) drifted to 0.04 rad
        ])
        hr_env = NS(
            num_envs=2, device="cpu",
            scene={"robot": NS(
                joint_names=["fr_hip_joint", "fl_hip_joint", "rr_hip_joint", "rl_hip_joint"],
                data=NS(joint_pos=NS(torch=q_hr), default_joint_pos=NS(torch=torch.zeros_like(q_hr))),
            )},
            command_manager=NS(get_command=lambda _: torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])),
        )
        hcfg_r = SceneEntityCfg("robot"); hcfg_r.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(2, dtype=torch.bool) if "flat" in ts else torch.zeros(2, dtype=torch.bool)):
            h_rr = mdp_terms.hip_deviation_l1(
                hr_env, hcfg_r, tuck_target_rad=0.11, deadband_rad=0.01,
                flat_move_outward_l1_extra=3.0, flat_move_outward_l2_extra=26.0,
                flat_move_min_speed_mps=0.0, flat_move_outward_margin_rad=0.095,
                flat_move_rear_outward_scale=FLAT_MOVE_HIP_REAR_OUTWARD_SCALE,
            )
        self.assertGreater(float(h_rr[1]), float(h_rr[0]) * 1.18)

    def test_v0014n_unhackable_flat_gate_and_split_stair_roll(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.config import (
            FLAT_STEADY_VEL_ERR_STD,
            STAIR_UPRIGHT_DOWN_ROLL_STD_DEG,
            STAIR_UPRIGHT_DOWN_TARGET_ROLL_DEG,
            STAIR_UPRIGHT_ROLL_STD_DEG,
            STAIR_UPRIGHT_TARGET_ROLL_DEG,
            WARMSTART_ENTROPY_COEF,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(FLAT_STEADY_VEL_ERR_STD, 0.0)
        self.assertEqual(WARMSTART_ENTROPY_COEF, 0.0010)
        self.assertEqual(STAIR_UPRIGHT_TARGET_ROLL_DEG, 3.0)
        self.assertEqual(STAIR_UPRIGHT_DOWN_TARGET_ROLL_DEG, 2.8)
        rew = FreshRewardsCfg()
        self.assertEqual(rew.stair_upright_progress_bonus.params["target_roll_deg"], 3.0)
        self.assertEqual(rew.stair_upright_progress_bonus.params["down_target_roll_deg"], 2.8)
        self.assertEqual(rew.stair_upright_progress_bonus.params["down_roll_std_deg"], STAIR_UPRIGHT_DOWN_ROLL_STD_DEG)

        # 1. _flat_steady_straight_gate cannot be bypassed by sandbagging vx30 to 1.6 m/s (vel_gate disabled),
        #    while genuine launch transients (timer > 0) still exempt 0->3.0 launches and settled stops stay active.
        cmds = torch.tensor([[3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        vels = torch.tensor([[1.6, 0.0, 0.0], [1.6, 0.0, 0.0], [0.05, 0.0, 0.0]])
        timers = torch.tensor([0.0, 0.8, 0.8])
        g_env = NS(
            num_envs=3,
            device="cpu",
            scene={"robot": NS(data=NS(root_lin_vel_b=NS(torch=vels)))},
            command_manager=NS(get_command=lambda _: cmds, get_term=lambda _: NS(transient_timer=timers)),
        )
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([True, True, True])):
            gate = mdp_terms._flat_steady_straight_gate(g_env, "base_velocity", 0.35, torch.float32)
        torch.testing.assert_close(gate, torch.tensor([1.0, 0.0, 1.0]), atol=1e-6, rtol=0)

        # 2. Split stairs_up vs stairs_down roll poise: 3.3 deg roll gets FULL 1.0 on stairs_up (<=3.5 deg)
        #    while paying gentle taper on stairs_down (>2.8 deg).
        pos = torch.zeros(12, 3)
        pos[0] = torch.tensor([+0.25, -0.10, 1.0]); pos[1] = torch.tensor([+0.25, +0.10, 1.0])
        pos[2] = torch.tensor([-0.25, -0.10, 1.0]); pos[3] = torch.tensor([-0.25, +0.10, 1.0])
        for li in range(4):
            pos[8 + li] = pos[li] + torch.tensor([0.0, 0.0, -0.35])
            pos[4 + li] = pos[8 + li] + torch.tensor([0.0, 0.0, 0.22])
        r33 = math.radians(3.3)
        g33 = torch.tensor([[0.0, math.sin(r33), -math.cos(r33)]] * 2)
        q0 = quat_from_euler_xyz(torch.zeros(2), torch.zeros(2), torch.zeros(2))
        s_env = NS(
            num_envs=2,
            device="cpu",
            scene={"robot": NS(data=NS(
                body_link_pos_w=NS(torch=torch.stack([pos, pos])),
                root_quat_w=NS(torch=q0),
                root_lin_vel_b=NS(torch=torch.tensor([[0.65, 0.0, 0.0]] * 2)),
                projected_gravity_b=NS(torch=g33),
            ))},
            command_manager=NS(get_command=lambda _: torch.tensor([[0.65, 0.0, 0.0]] * 2)),
        )
        ucfg = SceneEntityCfg("robot"); ucfg.body_ids = list(range(12))
        def _split_mask(_e, ts):
            if ts == mdp_terms.STAIRS_DOWN_TERRAINS:
                return torch.tensor([True, False])
            if ts == mdp_terms.STAIRS_UP_TERRAINS:
                return torch.tensor([False, True])
            return torch.tensor([False, False])
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_split_mask):
            bon = mdp_terms.stair_upright_progress_bonus(
                s_env, ucfg, up_scale=1.0,
                target_roll_deg=3.5,
                roll_std_deg=STAIR_UPRIGHT_ROLL_STD_DEG,
                down_target_roll_deg=2.8,
                down_roll_std_deg=STAIR_UPRIGHT_DOWN_ROLL_STD_DEG,
            )
        torch.testing.assert_close(bon[1], torch.tensor(1.0), atol=1e-4, rtol=0)
        self.assertLess(float(bon[0]), 0.99)

    def test_v0014p_static_fusion_shares_and_constants(self):
        from thunder_lab3.tasks.thunder.config import (
            CERAMIC_TILE_FRICTION_PROB,
            FLAT_MOVE_HIP_REAR_OUTWARD_SCALE,
            FLAT_STRAIGHT_COURSE_SCALE,
            FRESH_STAIR_YAW_MAX_ROLL_DEG,
            FRESH_TERRAIN_COL_COUNTS,
            FRESH_TRACK_LIN_WEIGHT,
            REGEN_POWER_BARRIER_WEIGHT,
            SPLIT_FRICTION_PROB,
            STAIR_STRAIGHT_ALIGN_BONUS_WEIGHT,
            STAIR_STRAIGHT_CMD_PROB,
            STAIR_STRAIGHT_COURSE_WEIGHT,
            STATIC_TERRAIN_ENV_MULTIPLIERS,
        )
        from thunder_lab3.tasks.thunder.dynamic_sampler import (
            DYNAMIC_FRICTION_MAX_SUM_PROB,
            apply_static_terrain_shares,
        )

        self.assertEqual(REGEN_POWER_BARRIER_WEIGHT, -1.95)
        self.assertEqual(FRESH_TRACK_LIN_WEIGHT, 4.50)
        self.assertEqual(CERAMIC_TILE_FRICTION_PROB, 0.25)
        self.assertLessEqual(CERAMIC_TILE_FRICTION_PROB + SPLIT_FRICTION_PROB, DYNAMIC_FRICTION_MAX_SUM_PROB + 1e-9)
        self.assertEqual(STAIR_STRAIGHT_CMD_PROB, 0.58)
        self.assertEqual(STAIR_STRAIGHT_COURSE_WEIGHT, -1.55)
        self.assertEqual(FLAT_STRAIGHT_COURSE_SCALE, 1.75)
        self.assertEqual(STAIR_STRAIGHT_ALIGN_BONUS_WEIGHT, 0.85)
        self.assertEqual(FLAT_MOVE_HIP_REAR_OUTWARD_SCALE, 1.38)
        self.assertEqual(FRESH_STAIR_YAW_MAX_ROLL_DEG, 13.5)

        names = list(FRESH_TERRAIN_COL_COUNTS.keys())
        col_types = torch.tensor(
            [i for i, k in enumerate(names) for _ in range(FRESH_TERRAIN_COL_COUNTS[k])],
            dtype=torch.long,
        )
        sub_terrains = {k: NS(proportion=c / 32.0) for k, c in FRESH_TERRAIN_COL_COUNTS.items()}
        lookup = NS(names=tuple(names), column_types=col_types)
        terrain = NS(
            cfg=NS(fixed_level=None, terrain_generator=NS(num_cols=32, sub_terrains=sub_terrains)),
            _position_lookup=lookup,
        )
        env = NS(device="cpu", scene=NS(terrain=terrain))

        self.assertTrue(apply_static_terrain_shares(env, STATIC_TERRAIN_ENV_MULTIPLIERS))
        shares = env._thunder_dynamic_terrain_shares
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=9)
        self.assertGreater(shares["flat"], 0.20)
        self.assertLess(shares["flat"], 0.25)
        self.assertGreater(shares["pyramid_stairs"], 0.105)
        self.assertGreater(shares["pyramid_stairs_inv"], 0.105)
        self.assertGreater(shares["long_stairs_up"], 0.050)
        self.assertGreater(shares["wide_stairs_up"], 0.042)
        self.assertGreater(shares["taishan_irregular_stairs"], 0.045)
        self.assertGreater(shares["ramp_jump_drop"], 0.060)
        self.assertGreater(shares["mountain_platform_gap"], 0.045)
        self.assertGreater(shares["mountain_boulder_log"], 0.035)
        self.assertGreater(shares["mountain_scree_slope"], 0.030)
        self.assertGreater(shares["mountain_narrow_bridge"], 0.020)
        self.assertEqual(len(env._thunder_dynamic_col_probs), 32)
        self.assertAlmostEqual(float(env._thunder_dynamic_col_probs.sum().item()), 1.0, places=6)
        # Idempotent once installed (will not overwrite active dynamic_weights or re-apply)
        self.assertFalse(apply_static_terrain_shares(env, STATIC_TERRAIN_ENV_MULTIPLIERS))
        # Playback / fixed-level or single-terrain eval envs are untouched
        fixed_env = NS(
            device="cpu",
            scene=NS(terrain=NS(
                cfg=NS(fixed_level=9, terrain_generator=NS(num_cols=32, sub_terrains=sub_terrains)),
                _position_lookup=lookup,
            )),
        )
        self.assertFalse(apply_static_terrain_shares(fixed_env, STATIC_TERRAIN_ENV_MULTIPLIERS))
        single_env = NS(
            device="cpu",
            scene=NS(terrain=NS(
                cfg=NS(fixed_level=None, terrain_generator=NS(num_cols=1, sub_terrains={"flat": NS(proportion=1.0)})),
                _position_lookup=NS(names=("flat",), column_types=torch.tensor([0], dtype=torch.long)),
            )),
        )
        self.assertFalse(apply_static_terrain_shares(single_env, STATIC_TERRAIN_ENV_MULTIPLIERS))

    def test_v0014q_terrain_masked_ppo_mirror_covers_all_flat_speeds_and_excludes_stair_platforms(self):
        import go2_rl_lab.utils.terrains as go2_terrains
        from thunder_lab3.training.runner import TerrainMaskedPpoMirror

        masks = {
            "flat": torch.tensor([True, False, True, False]),
            "pyramid_stairs_inv": torch.tensor([False, True, False, False]),
            "hf_pyramid_slope": torch.tensor([False, False, False, True]),
        }

        class _FakeMapper:
            def planar_mask(self, critic_slice, min_speed_mps=1.15):
                is_planar = critic_slice[:, 56].abs() <= 0.03
                if float(min_speed_mps) > 0.0:
                    is_planar = is_planar & (critic_slice[:, 9].abs() >= float(min_speed_mps))
                return is_planar.float()

        crit = torch.zeros(2, 4, 309)
        crit[:, 0, 9] = 0.80
        crit[:, 1, 9] = 2.00; crit[:, 1, 56] = 0.12
        crit[:, 2, 9] = 0.80
        crit[:, 3, 9] = 1.00
        obs_flat = crit.transpose(0, 1).flatten(0, 1)

        storage = NS(num_transitions_per_env=2, step=0)
        t_indices = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        s_indices = torch.tensor([4, 5, 6, 7], dtype=torch.long)

        def _fake_mbg(teacher_samples, batch_indices):
            ti, si = batch_indices
            for mb in range(2):
                tc = obs_flat[ti[mb * 2 : (mb + 1) * 2]]
                sc = obs_flat[si[mb * 2 : (mb + 1) * 2]]
                yield ({"critic": torch.cat([tc, tc, sc, sc], dim=0)},)

        alg = NS(
            storage=storage,
            num_mini_batches=2,
            teacher_env_idxs=torch.tensor([0, 3], dtype=torch.long),
            student_env_idxs=torch.tensor([1, 2], dtype=torch.long),
            symmetry=NS(mapper=_FakeMapper()),
            act=lambda obs: obs,
            _mini_batch_generator=_fake_mbg,
            _mirror_planar_mask=lambda obs_b, st, cnt, ref: torch.ones_like(ref),
        )
        adapter = TerrainMaskedPpoMirror(alg, raw_env=NS())
        adapter.install()
        try:
            with patch.object(go2_terrains, "get_assigned_terrain_masks", return_value=masks):
                for t in range(2):
                    storage.step = t
                    alg.act(None)
            seen_t, seen_s = [], []
            for (obs_b,) in alg._mini_batch_generator(2, (t_indices, s_indices)):
                ref = torch.zeros(2)
                seen_t.append(alg._mirror_planar_mask(obs_b, 0, 2, ref).tolist())
                seen_s.append(alg._mirror_planar_mask(obs_b, 4, 2, ref).tolist())
            self.assertEqual(seen_t[0], [1.0, 1.0])
            self.assertEqual(seen_s[0], [0.0, 0.0])
            self.assertEqual(seen_t[1], [0.0, 0.0])
            self.assertEqual(seen_s[1], [1.0, 1.0])
        finally:
            adapter.uninstall()
        self.assertIs(alg.act, adapter._upstream_act)
        self.assertIs(alg._mini_batch_generator, adapter._upstream_mbg)
        self.assertIs(alg._mirror_planar_mask, adapter._upstream_mpm)

    def test_v0014r_terrain_gated_stairs_up_and_no_zero_speed_mirror(self):
        import inspect
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            CERAMIC_TILE_FRICTION_PROB,
            FRESH_TRACK_LIN_STAIRS_UP_SCALE,
            FRESH_TRACK_LIN_WEIGHT,
            SPLIT_FRICTION_PROB,
            STAIR_STALL_STAIRS_UP_SCALE,
            STAIRS_UP_CERAMIC_FRICTION_PROB,
            SYMMETRY_MIRROR_MIN_SPEED_MPS,
            sample_ceramic_tile_floor_friction,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms
        from thunder_lab3.training.runner import ThunderMoeCtsRunner

        # 1. Verify v0.0.14t terrain-gated wet-climb constants & FreshRewardsCfg wiring.
        self.assertEqual(FRESH_TRACK_LIN_WEIGHT, 4.50)
        self.assertEqual(FRESH_TRACK_LIN_STAIRS_UP_SCALE, 1.08)
        self.assertEqual(STAIR_STALL_STAIRS_UP_SCALE, 1.00)
        self.assertEqual(STAIRS_UP_CERAMIC_FRICTION_PROB, 0.26)
        self.assertEqual(SYMMETRY_MIRROR_MIN_SPEED_MPS, 1.02)
        self.assertLessEqual(STAIRS_UP_CERAMIC_FRICTION_PROB + SPLIT_FRICTION_PROB, 1.0)

        rew = FreshRewardsCfg()
        self.assertEqual(rew.track_lin_vel_xy_exp.params["stairs_up_scale"], 1.08)
        self.assertEqual(rew.stair_stall_penalty_l2.params["stairs_up_scale"], 1.00)

        # 2. track_lin_vel_xy_dual_exp boosts strictly on STAIRS_UP_TERRAINS (1.15x) and keeps 1.0x on flat/down.
        cmd = torch.tensor([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0], [0.8, 0.0, 0.0]])
        vel = torch.tensor([[0.6, 0.0, 0.0], [0.6, 0.0, 0.0], [0.6, 0.0, 0.0]])
        env = NS(
            num_envs=3,
            device="cpu",
            scene={"robot": NS(data=NS(root_lin_vel_b=NS(torch=vel)))},
            command_manager=NS(get_command=lambda _: cmd),
        )
        up_mask = torch.tensor([True, False, False])
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=up_mask):
            val = mdp_terms.track_lin_vel_xy_dual_exp(env, stairs_up_scale=1.15, asset_cfg=SceneEntityCfg("robot"))
        self.assertAlmostEqual(float(val[0] / val[1]), 1.15, places=5)
        self.assertAlmostEqual(float(val[1]), float(val[2]), places=6)

        # 3. stair_stall_penalty_l2 scales strictly by 1.25x on STAIRS_UP_TERRAINS vs 1.0x on stairs_down.
        stall_env = NS(
            num_envs=2,
            device="cpu",
            episode_length_buf=torch.tensor([100, 100]),
            scene={"robot": NS(data=NS(root_lin_vel_b=NS(torch=torch.zeros(2, 3))))},
            command_manager=NS(get_command=lambda _: torch.tensor([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]])),
        )
        all_stairs = torch.tensor([True, True])
        only_up = torch.tensor([True, False])
        with patch.object(
            mdp_terms,
            "_terrain_type_mask",
            side_effect=lambda _e, ts: only_up if ts == mdp_terms.STAIRS_UP_TERRAINS else all_stairs,
        ):
            st = mdp_terms.stair_stall_penalty_l2(stall_env, stairs_up_scale=1.25)
        self.assertGreater(float(st[1]), 0.0)
        self.assertAlmostEqual(float(st[0] / st[1]), 1.25, places=5)

        # 4. Per-env low_prob_per_env controls low-friction rate cleanly per terrain group.
        torch.manual_seed(14)
        n_half = 4000
        p_vec = torch.cat([
            torch.full((n_half,), 0.36),
            torch.full((n_half,), CERAMIC_TILE_FRICTION_PROB),
        ])
        samples = sample_ceramic_tile_floor_friction(
            num_envs=2 * n_half,
            num_shapes=4,
            low_prob=CERAMIC_TILE_FRICTION_PROB,
            low_prob_per_env=p_vec,
            split_prob=0.0,
        )
        mean_mu = samples.mean(dim=1)
        up_low_rate = float((mean_mu[:n_half] < 0.62).float().mean().item())
        flat_low_rate = float((mean_mu[n_half:] < 0.62).float().mean().item())
        self.assertGreater(up_low_rate, 0.33)
        self.assertLess(up_low_rate, 0.39)
        self.assertGreater(flat_low_rate, 0.20)
        self.assertLess(flat_low_rate, 0.28)

        # 5. ThunderMoeCtsRunner.learn must NOT install TerrainMaskedPpoMirror (zero-speed mirror breaks step commands).
        learn_src = inspect.getsource(ThunderMoeCtsRunner.learn)
        self.assertNotIn("terrain_mirror_adapter.install()", learn_src)
        self.assertIn("NEWPOSE_PLANAR_MIRROR", learn_src)

    def test_v0014s_standstill_to_sprint_launch_and_wide_basin(self):
        from isaaclab.managers import SceneEntityCfg
        from tests.test_commands import fixture
        from thunder_lab3.tasks.thunder.config import (
            FRESH_TRACK_LIN_STD,
            FRESH_TRACK_LIN_WEIGHT,
            FRESH_TRACK_LIN_WIDE_STD,
            FRESH_TRACK_LIN_WIDE_WEIGHT,
            STANDSTILL_TO_SPRINT_MAX_MPS,
            STANDSTILL_TO_SPRINT_MIN_MPS,
            STANDSTILL_TO_SPRINT_SNAP_PROB,
        )
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(STANDSTILL_TO_SPRINT_SNAP_PROB, 0.45)
        self.assertEqual(STANDSTILL_TO_SPRINT_MIN_MPS, 2.0)
        self.assertEqual(STANDSTILL_TO_SPRINT_MAX_MPS, 3.8)

        # 1. Direct standstill -> straight sprint step-launch fires on standing flat envs,
        #    survives flat_low_speed_band_prob=1.0, and never fires on stairs.
        tcfg = fixture()[2]
        tcfg.enable_aggressive_bursts = True
        tcfg.aggressive_burst_prob = 0.0
        tcfg.standstill_to_yaw_snap_prob = 0.0
        tcfg.standstill_to_sprint_snap_prob = 1.0
        tcfg.flat_low_speed_band_prob = 1.0
        tcfg.aggressive_burst_min_speed_iter = 0.0
        torch.manual_seed(14)
        terrains = ("flat",) * 32 + ("pyramid_stairs_inv",) * 8
        term, tenv, _ = fixture(terrains, counter=20000 * 24, cfg=tcfg)
        tenv.episode_length_buf[:] = 40
        term.velocity_command_b[:] = 0.0
        term._resample(list(range(40)))
        flat_cmds = term.velocity_command_b[:32]
        self.assertTrue(bool((flat_cmds[:, 0].abs() >= 1.5 - 1e-5).all()))
        self.assertTrue(bool((flat_cmds[:, 0] > 0.0).sum().item() >= 18))
        torch.testing.assert_close(flat_cmds[:, 1:], torch.zeros_like(flat_cmds[:, 1:]), atol=1e-6, rtol=0)
        self.assertTrue(bool((term.velocity_command_b[32:, 0].abs() <= 1.0 + 1e-5).all()))

        # 2. Restored 14o launch basin (1.80 / 0.25) keeps crisp mid-error tracking & non-zero launch pull.
        vel = torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [-1.2, 0.0, 0.0]])
        cmd = torch.tensor([[3.0, 0.0, 0.0]] * 3)
        venv = NS(
            num_envs=3,
            device="cpu",
            scene={"robot": NS(data=NS(root_lin_vel_b=NS(torch=vel)))},
            command_manager=NS(get_command=lambda _: cmd),
        )
        r_14t = mdp_terms.track_lin_vel_xy_dual_exp(
            venv, std=FRESH_TRACK_LIN_STD, wide_std=FRESH_TRACK_LIN_WIDE_STD, wide_weight=FRESH_TRACK_LIN_WIDE_WEIGHT,
            asset_cfg=SceneEntityCfg("robot"),
        )
        r_wide = mdp_terms.track_lin_vel_xy_dual_exp(
            venv, std=0.24, wide_std=2.80, wide_weight=0.30, asset_cfg=SceneEntityCfg("robot"),
        )
        self.assertGreater(float(r_14t[1] - r_14t[0]), 0.0)
        self.assertGreater(float(r_14t[0] - r_14t[2]), 0.0)
        self.assertGreater(float(r_wide[1] - r_wide[0]), float(r_14t[1] - r_14t[0]))

    def test_v0014t_curriculum_recycle_upright_base_contact_corridor_yaw_and_pure_yaw_smoothness(self):
        from isaaclab.managers import SceneEntityCfg
        from tests.test_commands import fixture
        from thunder_lab3.tasks.thunder.config import (
            BASE_CONTACT_UPRIGHT_HOLD_STEPS,
            BASE_CONTACT_UPRIGHT_MIN_GZ,
            BASE_MASS_ADD_RANGE_KG,
            CORRIDOR_APPROACH_MAX_WZ_RAD_S,
            FLAT_PURE_YAW_SMOOTHNESS_SCALE,
            FRESH_TRACK_YAW_WIDE_STD,
            MOTOR_STRENGTH_EFFORT_SCALE_RANGE,
            SYMMETRY_MIRROR_MIN_YAW_RAD_S,
            TERRAIN_L9_RECYCLE_HIGH_PROB,
            TERRAIN_L9_RECYCLE_MIN_LEVEL,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg, FreshTerminationsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms
        from thunder_lab3.tasks.thunder.terrain import ThunderTerrainImporter

        self.assertEqual(BASE_MASS_ADD_RANGE_KG, (-3.0, 8.0))
        self.assertEqual(MOTOR_STRENGTH_EFFORT_SCALE_RANGE, (0.85, 1.15))
        self.assertEqual(BASE_CONTACT_UPRIGHT_HOLD_STEPS, 4)
        self.assertEqual(BASE_CONTACT_UPRIGHT_MIN_GZ, 0.70)
        self.assertEqual(TERRAIN_L9_RECYCLE_HIGH_PROB, 0.85)
        self.assertEqual(TERRAIN_L9_RECYCLE_MIN_LEVEL, 6)
        self.assertEqual(CORRIDOR_APPROACH_MAX_WZ_RAD_S, 0.25)
        self.assertEqual(SYMMETRY_MIRROR_MIN_YAW_RAD_S, 1.45)
        self.assertEqual(FLAT_PURE_YAW_SMOOTHNESS_SCALE, 0.35)
        self.assertEqual(FRESH_TRACK_YAW_WIDE_STD, 2.20)

        # 1. FreshTerminationsCfg & FreshRewardsCfg wire all v0.0.14t params.
        term_cfg = FreshTerminationsCfg()
        self.assertEqual(term_cfg.stair_base_contact.params["upright_hold_steps"], 4)
        self.assertEqual(term_cfg.stair_base_contact.params["upright_min_gz"], 0.70)
        rew_cfg = FreshRewardsCfg()
        from thunder_lab3.tasks.thunder.config import FLAT_OMNI_TOUCHDOWN_SCALE
        for rname in (
            "joint_acc_l2",
            "leg_action_rate_l2",
            "leg_action_smoothness_l2",
            "leg_torque_rate_l2",
        ):
            self.assertEqual(getattr(rew_cfg, rname).params["pure_yaw_scale"], FLAT_PURE_YAW_SMOOTHNESS_SCALE, rname)
        for rname in (
            "touchdown_velocity_l2",
            "airborne_wheel_descent_l2",
            "wheel_impact_rate_l2",
        ):
            self.assertEqual(getattr(rew_cfg, rname).params["pure_yaw_scale"], FLAT_OMNI_TOUCHDOWN_SCALE, rname)

        # 2. ThunderTerrainImporter.update_env_origins recycles L9 graduates 85% -> L6..L9, 15% -> L0..L5,
        #    respects fixed_level, and clamps demotions at 0.
        torch.manual_seed(14)
        imp = ThunderTerrainImporter.__new__(ThunderTerrainImporter)
        imp.cfg = NS(fixed_level=None)
        imp.max_terrain_level = 10
        n_env = 4000
        imp.terrain_origins = torch.arange(10 * 2 * 3, dtype=torch.float32).reshape(10, 2, 3)
        imp.terrain_levels = torch.full((n_env,), 9, dtype=torch.long)
        imp.terrain_types = torch.arange(n_env, dtype=torch.long) % 2
        imp.env_origins = imp.terrain_origins[imp.terrain_levels, imp.terrain_types].clone()
        ids = torch.arange(n_env, dtype=torch.long)
        imp.update_env_origins(ids, torch.ones(n_env, dtype=torch.bool), torch.zeros(n_env, dtype=torch.bool))
        hi_frac = float((imp.terrain_levels >= TERRAIN_L9_RECYCLE_MIN_LEVEL).float().mean().item())
        self.assertGreater(hi_frac, 0.82)
        self.assertLess(hi_frac, 0.88)
        self.assertGreaterEqual(int(imp.terrain_levels.min().item()), 0)
        self.assertLessEqual(int(imp.terrain_levels.max().item()), 9)
        torch.testing.assert_close(imp.env_origins, imp.terrain_origins[imp.terrain_levels, imp.terrain_types])

        # Fixed-level mode pins levels even on move_up/move_down.
        imp.cfg = NS(fixed_level=7)
        imp.update_env_origins(ids[:8], torch.ones(8, dtype=torch.bool), torch.zeros(8, dtype=torch.bool))
        self.assertTrue(bool((imp.terrain_levels[:8] == 7).all()))

        # 3. base_contact sustained upright hold (4 steps) vs instant 1-step tilted kill + reset hygiene.
        #    env 0: upright (-gz=0.98) hitting 4 consecutive steps -> False, False, False, True
        #    env 1: tilted (-gz=0.50 < 0.70) hitting -> instant True on step 1!
        #    env 2: upright hitting 2 steps, then clearing on step 3, then hitting on step 4 -> False all 4 steps!
        #    env 3: upright hitting 3 steps, then episode resets (ep_len=1) on step 4 -> count resets to 1 -> False!
        grav = torch.tensor([[0, 0, -0.98], [0, 0, -0.50], [0, 0, -0.98], [0, 0, -0.98]], dtype=torch.float32)
        bc_env = NS(
            num_envs=4,
            device="cpu",
            common_step_counter=10,
            episode_length_buf=torch.tensor([20, 20, 20, 20], dtype=torch.long),
            scene={"robot": NS(data=NS(projected_gravity_b=NS(torch=grav)))},
        )
        scfg = SceneEntityCfg("contact_forces", body_names="base_link")
        hit_seq = [
            torch.tensor([True, True, True, True]),
            torch.tensor([True, False, True, True]),
            torch.tensor([True, False, False, True]),
            torch.tensor([True, False, True, True]),
        ]
        outs = []
        with patch.object(mdp_terms, "stairs", return_value=torch.ones(4, dtype=torch.bool)), \
             patch.object(mdp_terms, "corridor_stairs", return_value=torch.zeros(4, dtype=torch.bool)), \
             patch.object(mdp_terms, "ramp_stairs", return_value=torch.zeros(4, dtype=torch.bool)), \
             patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.zeros(4, dtype=torch.bool)):
            for idx, h in enumerate(hit_seq):
                bc_env.common_step_counter = 10 + idx
                if idx == 3:
                    bc_env.episode_length_buf[3] = 1  # env 3 reset right before step 4
                with patch.object(mdp_terms.lab_mdp, "illegal_contact", return_value=h):
                    res = mdp_terms.base_contact(bc_env, scfg, upright_hold_steps=4, upright_min_gz=0.70)
                    # Same-step repeat call must be idempotent (deduplicated by common_step_counter)
                    res2 = mdp_terms.base_contact(bc_env, scfg, upright_hold_steps=4, upright_min_gz=0.70)
                    self.assertEqual(res.tolist(), res2.tolist())
                    outs.append(res.tolist())
        self.assertEqual(outs[0], [False, True, False, False])
        self.assertEqual(outs[1], [False, False, False, False])
        self.assertEqual(outs[2], [False, False, False, False])
        self.assertEqual(outs[3], [True, False, False, False])

        # 4. Corridor approach pad clamps |cmd_wz| <= 0.25 for ep_len < 80, unlocks full +-1.4 once on steps.
        torch.manual_seed(14)
        tcfg = fixture()[2]
        tcfg.enable_aggressive_bursts = False
        tcfg.stair_straight_cmd_prob = 0.0
        terrains = ("wide_stairs_up",) * 16 + ("long_stairs_up",) * 16 + ("pyramid_stairs_inv",) * 16
        cterm, cenv, _ = fixture(terrains, counter=20000 * 24, cfg=tcfg)
        cenv.episode_length_buf[:] = 10  # on approach pad
        cterm._resample(list(range(48)))
        self.assertTrue(bool((cterm.velocity_command_b[:32, 2].abs() <= CORRIDOR_APPROACH_MAX_WZ_RAD_S + 1e-6).all()))
        self.assertTrue(bool((cterm.velocity_command_b[32:, 2].abs() > CORRIDOR_APPROACH_MAX_WZ_RAD_S + 0.1).any()))
        cenv.episode_length_buf[:] = 120  # on corridor steps -> unlocked
        cterm._resample(list(range(32)))
        self.assertTrue(bool((cterm.velocity_command_b[:32, 2].abs() > CORRIDOR_APPROACH_MAX_WZ_RAD_S + 0.1).any()))

        # 5. Flat pure-yaw smoothness relaxation scales all 7 terms to 0.35x strictly on flat pure yaw
        #    while keeping flat straight cruise at full flat_scale.
        #    env 0: flat pure yaw (0, 0, +2.0) -> 0.35x
        #    env 1: flat straight (2.0, 0, 0)  -> flat_scale (1.15x / 1.40x / 1.30x / 1.25x / 1.20x / 1.15x)
        #    env 2: stairs_down straight       -> stairs_down_scale
        cmds = torch.tensor([[0.0, 0.0, 2.0], [2.0, 0.0, 0.0], [0.8, 0.0, 0.0]], dtype=torch.float32)
        act_t = torch.ones((3, 16), dtype=torch.float32)
        act_prev = torch.zeros((3, 16), dtype=torch.float32)
        acc = torch.ones((3, 12), dtype=torch.float32) * 10.0
        tau = torch.ones((3, 12), dtype=torch.float32) * 5.0
        grav3 = torch.tensor([[0.0, 0.0, -1.0]] * 3, dtype=torch.float32)
        forces_air = torch.zeros((3, 4, 3), dtype=torch.float32)
        forces_gnd = torch.zeros((3, 4, 3), dtype=torch.float32)
        forces_gnd[:, :, 2] = 450.0
        body_vel = torch.zeros((3, 4, 3), dtype=torch.float32)
        body_vel[:, :, 2] = -1.5
        sensor_air = NS(
            body_names=["fr_foot_Link", "fl_foot_Link", "rr_foot_Link", "rl_foot_Link"],
            data=NS(net_normal_forces_w=NS(torch=forces_air)),
            compute_first_contact=lambda _dt: torch.ones((3, 4), dtype=torch.bool),
        )
        robot3 = NS(
            body_names=["fr_foot_Link", "fl_foot_Link", "rr_foot_Link", "rl_foot_Link"],
            data=NS(
                joint_acc=NS(torch=acc),
                applied_torque=NS(torch=tau),
                projected_gravity_b=NS(torch=grav3),
                body_lin_vel_w=NS(torch=body_vel),
            ),
        )
        class Scene3(dict):
            sensors = {"contact_forces": sensor_air}
        s3 = Scene3(robot=robot3)
        penv = NS(
            num_envs=3,
            device="cpu",
            step_dt=0.02,
            episode_length_buf=torch.tensor([10, 10, 10], dtype=torch.long),
            scene=s3,
            action_manager=NS(action=act_t, prev_action=act_prev),
            command_manager=NS(get_command=lambda _: cmds),
        )
        lcfg = NS(name="robot", joint_ids=list(range(12)), body_ids=[0, 1, 2, 3])
        wcfg = NS(name="contact_forces", body_ids=[0, 1, 2, 3])
        on_smooth3 = torch.tensor([True, True, False])
        on_sd3 = torch.tensor([False, False, True])
        on_su3 = torch.tensor([False, False, False])
        def mock_tmask(_e, ts):
            if ts == mdp_terms.SMOOTH_ROLLING_TERRAINS:
                return on_smooth3
            if ts == mdp_terms.STAIRS_DOWN_TERRAINS:
                return on_sd3
            if ts == mdp_terms.STAIRS_UP_TERRAINS:
                return on_su3
            return on_sd3 | on_su3

        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=mock_tmask):
            lar = mdp_terms.leg_action_rate_l2(penv, flat_scale=1.15, stairs_down_scale=1.15, pure_yaw_scale=0.35)
            self.assertAlmostEqual(float(lar[0] / lar[1]), 0.35 / 1.15, places=5)
            jac = mdp_terms.clipped_leg_joint_acc_l2(penv, lcfg, flat_scale=1.40, stairs_down_scale=1.40, pure_yaw_scale=0.35)
            self.assertAlmostEqual(float(jac[0] / jac[1]), 0.35 / 1.40, places=5)
            awd = mdp_terms.airborne_wheel_descent_l2(penv, lcfg, wcfg, flat_scale=1.20, stairs_down_scale=1.30, pure_yaw_scale=0.35)
            self.assertAlmostEqual(float(awd[0] / awd[1]), 0.35 / 1.20, places=5)
            td_term = mdp_terms.TouchdownVelocity(NS(params={"asset_cfg": lcfg, "sensor_cfg": wcfg}), penv)
            td_term.previous[:] = -1.5
            td = td_term(penv, lcfg, wcfg, velocity_threshold=0.12, flat_scale=1.25, stairs_down_scale=1.60, pure_yaw_scale=0.35)
            self.assertAlmostEqual(float(td[0] / td[1]), 0.35 / 1.25, places=5)
            wir_term = mdp_terms.WheelImpactRateL2(NS(params={"sensor_cfg": wcfg}), penv)
            wir_term._step_seen[:] = 2
            sensor_air.data.net_normal_forces_w = NS(torch=forces_gnd)
            wir = wir_term(penv, wcfg, flat_scale=1.15, stairs_down_scale=1.45, pure_yaw_scale=0.35)
            self.assertAlmostEqual(float(wir[0] / wir[1]), 0.35 / 1.15, places=5)
            ltr_term = mdp_terms.LegTorqueRateL2(NS(params={"asset_cfg": lcfg}), penv)
            ltr_term._step_seen[:] = 2
            ltr = ltr_term(penv, lcfg, flat_scale=1.30, stairs_down_scale=1.35, pure_yaw_scale=0.35)
            self.assertAlmostEqual(float(ltr[0] / ltr[1]), 0.35 / 1.30, places=5)
            las_term = mdp_terms.LegActionSmoothnessL2(NS(params={}), penv)
            las_term._step_seen[:] = 3
            las = las_term(penv, wcfg, flat_scale=1.10, stairs_down_scale=1.05, pure_yaw_scale=0.35)
            self.assertAlmostEqual(float(las[0] / las[1]), 0.35 / 1.10, places=5)

    def test_v0014u_athletic_downstairs_poise_and_flat_suspension_lock(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.config import (
            FLAT_ROLLING_LOCK_MAX_VY_MPS,
            FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
            FRESH_FLAT_LATERAL_POSTURE_SCALE,
            FRESH_FLAT_ONLY_LEG_VEL_SCALE,
            FRESH_FLAT_ORIENTATION_L2_WEIGHT,
            FRESH_FLAT_POSTURE_SCALE,
            FRESH_STAND_STILL_POSTURE_SCALE,
            LEG_ACTION_RATE_FLAT_ONLY_SCALE,
            LEG_ACTION_SMOOTHNESS_FLAT_ONLY_SCALE,
            LEG_JOINT_ACC_FLAT_ONLY_SCALE,
            LEG_TORQUE_RATE_FLAT_ONLY_SCALE,
            STAIR_STRAIGHT_ROLL_L1_WEIGHT,
            STAIR_STRAIGHT_ROLL_WEIGHT,
            STAIR_UPRIGHT_DOWN_LEAD_STD_M,
            STAIR_UPRIGHT_DOWN_MAX_LEAD_M,
            STAIR_UPRIGHT_DOWN_PITCH_STD_DEG,
            STAIR_UPRIGHT_DOWN_REAR_CALF_STD_RAD,
            STAIR_UPRIGHT_DOWN_REAR_H_STD_M,
            STAIR_UPRIGHT_DOWN_TARGET_PITCH_DEG,
            STAIR_UPRIGHT_DOWN_TARGET_REAR_CALF_RAD,
            STAIR_UPRIGHT_DOWN_TARGET_REAR_H_M,
        )
        from thunder_lab3.tasks.thunder.env_cfg import CALVES, FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 1. Verify v0.0.14x constants & FreshRewardsCfg wiring.
        self.assertEqual(FRESH_STAND_STILL_POSTURE_SCALE, 48.0)
        self.assertEqual(FRESH_FLAT_POSTURE_SCALE, 48.0)
        self.assertEqual(FRESH_FLAT_LATERAL_POSTURE_SCALE, 2.2)
        self.assertEqual(FRESH_FLAT_ORIENTATION_L2_WEIGHT, -21.0)
        self.assertEqual(FRESH_FLAT_ONLY_LEG_VEL_SCALE, 74.0)
        self.assertEqual(LEG_ACTION_RATE_FLAT_ONLY_SCALE, 2.10)
        self.assertEqual(LEG_ACTION_SMOOTHNESS_FLAT_ONLY_SCALE, 1.10)
        self.assertEqual(LEG_JOINT_ACC_FLAT_ONLY_SCALE, 1.80)
        self.assertEqual(LEG_TORQUE_RATE_FLAT_ONLY_SCALE, 2.40)
        self.assertEqual(STAIR_UPRIGHT_DOWN_TARGET_PITCH_DEG, 26.0)
        self.assertEqual(STAIR_UPRIGHT_DOWN_PITCH_STD_DEG, 5.5)
        self.assertEqual(STAIR_UPRIGHT_DOWN_TARGET_REAR_H_M, 0.23)
        self.assertEqual(STAIR_UPRIGHT_DOWN_TARGET_REAR_CALF_RAD, 1.25)
        self.assertEqual(STAIR_UPRIGHT_DOWN_MAX_LEAD_M, 0.01)
        self.assertEqual(STAIR_STRAIGHT_ROLL_L1_WEIGHT, 4.75)
        self.assertEqual(STAIR_STRAIGHT_ROLL_WEIGHT, 48.0)

        rew = FreshRewardsCfg()
        self.assertEqual(rew.joint_pos_penalty_l1.params["flat_lateral_scale"], FRESH_FLAT_LATERAL_POSTURE_SCALE)
        self.assertEqual(rew.leg_joint_vel_l2.params["flat_only_scale"], FRESH_FLAT_ONLY_LEG_VEL_SCALE)
        self.assertEqual(rew.leg_action_rate_l2.params["flat_only_scale"], LEG_ACTION_RATE_FLAT_ONLY_SCALE)
        self.assertEqual(rew.leg_action_smoothness_l2.params["flat_only_scale"], LEG_ACTION_SMOOTHNESS_FLAT_ONLY_SCALE)
        self.assertEqual(rew.joint_acc_l2.params["flat_only_scale"], LEG_JOINT_ACC_FLAT_ONLY_SCALE)
        self.assertEqual(rew.leg_torque_rate_l2.params["flat_only_scale"], LEG_TORQUE_RATE_FLAT_ONLY_SCALE)
        sup = rew.stair_upright_progress_bonus.params
        self.assertEqual(sup["down_target_rear_h_m"], STAIR_UPRIGHT_DOWN_TARGET_REAR_H_M)
        self.assertEqual(sup["down_rear_h_std_m"], STAIR_UPRIGHT_DOWN_REAR_H_STD_M)
        self.assertEqual(sup["down_max_lead_m"], STAIR_UPRIGHT_DOWN_MAX_LEAD_M)
        self.assertEqual(sup["down_lead_std_m"], STAIR_UPRIGHT_DOWN_LEAD_STD_M)
        self.assertEqual(sup["down_target_rear_calf_rad"], STAIR_UPRIGHT_DOWN_TARGET_REAR_CALF_RAD)
        self.assertEqual(sup["down_rear_calf_std_rad"], STAIR_UPRIGHT_DOWN_REAR_CALF_STD_RAD)
        self.assertEqual(sup["calf_asset_cfg"].joint_names, CALVES.joint_names)

        # 2. Downstairs athletic upright poise inside positive stair_upright_progress_bonus:
        #    env 0: ideal athletic DN24 (pit=26 deg, H_R=0.35 m, caR=1.60 rad, wDx_R=-0.03 m) -> 1.0
        #    env 1: crouched frog rear hip (H_R=0.21 m) -> <0.15
        #    env 2: folded toad rear knee (caR=0.77 rad) -> <0.15
        #    env 3: rear wheel crammed forward under belly (wDx_R=+0.08 m) -> <0.45
        #    env 4: backward descent (cmd_vx=-0.65) with squatted front (now trailing!) hip H_F=0.21 m -> <0.15
        #    env 5: parked at top edge (v_prog=0.0) -> exact 0.0 (zero stall cliff!)
        def _mk_dn(fh=0.38, rh=0.35, rdx=-0.03, fdx=0.0):
            pos = torch.zeros(12, 3)
            pos[0] = torch.tensor([+0.30, -0.10, 1.0]); pos[1] = torch.tensor([+0.30, +0.10, 1.0])
            pos[2] = torch.tensor([-0.30, -0.10, 1.0]); pos[3] = torch.tensor([-0.30, +0.10, 1.0])
            for li, (h, dx) in enumerate([(fh, fdx), (fh, fdx), (rh, rdx), (rh, rdx)]):
                pos[8 + li] = pos[li] + torch.tensor([dx, 0.0, -h])
                pos[4 + li] = pos[8 + li] + torch.tensor([0.0, 0.0, 0.22])
            return pos

        bpos = torch.stack([
            _mk_dn(0.38, 0.35, -0.03),
            _mk_dn(0.38, 0.21, -0.03),
            _mk_dn(0.38, 0.35, -0.03),
            _mk_dn(0.38, 0.35, +0.08),
            _mk_dn(0.21, 0.38, 0.0, +0.03),  # backward descent: front is trailing, squatted to 21 cm
            _mk_dn(0.38, 0.35, -0.03),
        ])
        # Signed calf layout [FR(+1), FL(-1), RR(-1), RL(+1)]
        q_calf = torch.tensor([
            [+1.60, -1.60, -1.60, +1.60],
            [+1.60, -1.60, -1.60, +1.60],
            [+1.60, -1.60, -0.77, +0.77],  # folded rear toad knees
            [+1.60, -1.60, -1.60, +1.60],
            [+1.60, -1.60, -1.60, +1.60],
            [+1.60, -1.60, -1.60, +1.60],
        ])
        cmds_dn = torch.tensor([
            [+0.65, 0.0, 0.0],
            [+0.65, 0.0, 0.0],
            [+0.65, 0.0, 0.0],
            [+0.65, 0.0, 0.0],
            [-0.65, 0.0, 0.0],
            [+0.65, 0.0, 0.0],
        ])
        vels_dn = cmds_dn.clone()
        vels_dn[5, 0] = 0.0  # parked at edge
        p26 = math.radians(26.0)
        grav_dn = torch.tensor([[math.sin(p26), 0.0, -math.cos(p26)]] * 6)
        grav_dn[4] = torch.tensor([-math.sin(p26), 0.0, -math.cos(p26)])  # nose uphill when backing down
        quat_dn = quat_from_euler_xyz(torch.zeros(6), torch.zeros(6), torch.zeros(6))
        dn_env = NS(
            num_envs=6, device="cpu",
            scene={"robot": NS(
                joint_names=["fr_calf_joint", "fl_calf_joint", "rr_calf_joint", "rl_calf_joint"],
                data=NS(
                    body_link_pos_w=NS(torch=bpos), root_quat_w=NS(torch=quat_dn),
                    root_lin_vel_b=NS(torch=vels_dn), projected_gravity_b=NS(torch=grav_dn),
                    joint_pos=NS(torch=q_calf),
                ),
            )},
            command_manager=NS(get_command=lambda _: cmds_dn),
        )
        ucfg = SceneEntityCfg("robot"); ucfg.body_ids = list(range(12))
        ccfg = SceneEntityCfg("robot"); ccfg.joint_ids = [0, 1, 2, 3]
        with patch.object(
            mdp_terms, "_terrain_type_mask",
            side_effect=lambda _e, ts: torch.ones(6, dtype=torch.bool) if ts == mdp_terms.STAIRS_DOWN_TERRAINS else torch.zeros(6, dtype=torch.bool),
        ):
            bon = mdp_terms.stair_upright_progress_bonus(
                dn_env, ucfg, calf_asset_cfg=ccfg,
                down_target_rear_h_m=0.35, down_min_leg_h_m=0.25,
                down_target_rear_calf_rad=1.50, down_min_leg_calf_rad=1.15,
            )
        torch.testing.assert_close(bon[0], torch.tensor(1.0), atol=1e-4, rtol=0)
        self.assertLess(float(bon[1]), 0.15)
        self.assertLess(float(bon[2]), 0.15)
        self.assertLess(float(bon[3]), 0.45)
        self.assertLess(float(bon[4]), 0.15)
        torch.testing.assert_close(bon[5], torch.tensor(0.0), atol=1e-6, rtol=0)

        # 3. Flat automotive-suspension lock across 7 environments:
        #    0: flat standing (0,0,0)         -> full flat_only_scale (110 / 5.5 / 3.0 / 3.0 / 2.2) & posture 32x
        #    1: flat straight cruise (1,0,0)  -> exact parity with env 0 (zero stand-vs-walk discontinuity!)
        #    2: flat pure yaw (0,0,2.0)       -> relaxed pure_yaw_scale (1.0 / 0.35) & posture 1.5x
        #    3: flat lateral strafe (0,0.6,0) -> releases flat_only_scale back to gentle flat_scale & posture 16x
        #    4: flat shove tilt 28 deg        -> releases flat_only_scale back to gentle flat_scale
        #    5: smooth slope (1,0,0)          -> gentle flat_scale only (never flat_only_scale!)
        #    6: stairs_up (0.8,0,0)           -> stairs_up_scale (1.0 / 0.0 / 0.18 / 0.10 / 0.0)
        n7 = 7
        cmds7 = torch.tensor([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.6, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.8, 0.0, 0.0],
        ], dtype=torch.float32)
        grav7 = torch.tensor([[0.0, 0.0, -1.0]] * n7, dtype=torch.float32)
        t28 = math.radians(28.0)
        grav7[4] = torch.tensor([0.0, math.sin(t28), -math.cos(t28)])
        dq7 = torch.ones((n7, 12), dtype=torch.float32)
        q7 = torch.full((n7, 12), 0.10, dtype=torch.float32)
        qdef7 = torch.zeros((n7, 12), dtype=torch.float32)
        acc7 = torch.ones((n7, 12), dtype=torch.float32) * 10.0
        tau7 = torch.ones((n7, 12), dtype=torch.float32) * 5.0
        act7 = torch.ones((n7, 16), dtype=torch.float32)
        prev7 = torch.zeros((n7, 16), dtype=torch.float32)
        forces7 = torch.zeros((n7, 4, 3), dtype=torch.float32); forces7[:, :, 2] = 120.0
        robot7 = NS(data=NS(
            joint_vel=NS(torch=dq7), joint_pos=NS(torch=q7), default_joint_pos=NS(torch=qdef7),
            joint_acc=NS(torch=acc7), applied_torque=NS(torch=tau7), projected_gravity_b=NS(torch=grav7),
        ))
        class _Scene7(dict):
            sensors = {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=forces7)))}
        env7 = NS(
            num_envs=n7, device="cpu", episode_length_buf=torch.full((n7,), 10, dtype=torch.long),
            scene=_Scene7(robot=robot7),
            action_manager=NS(action=act7, prev_action=prev7),
            command_manager=NS(get_command=lambda _: cmds7),
        )
        lcfg7 = NS(name="robot", joint_ids=list(range(12)))
        wcfg7 = NS(name="contact_forces", body_ids=[0, 1, 2, 3])
        is_flat7 = torch.tensor([True, True, True, True, True, False, False])
        is_slope7 = torch.tensor([False, False, False, False, False, True, False])
        is_su7 = torch.tensor([False, False, False, False, False, False, True])
        def _tmask7(_e, ts):
            m = torch.zeros(n7, dtype=torch.bool)
            if "flat" in ts:
                m = m | is_flat7
            if any(t in ts for t in mdp_terms.SLOPE_TERRAINS):
                m = m | is_slope7
            if any(t in ts for t in mdp_terms.STAIRS_UP_TERRAINS):
                m = m | is_su7
            return m

        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_tmask7):
            v7 = mdp_terms.smooth_terrain_leg_vel_l2(
                env7, lcfg7, smooth_scale=20.0, pure_yaw_scale=1.0,
                flat_only_scale=FRESH_FLAT_ONLY_LEG_VEL_SCALE,
                flat_lateral_min_vy=FLAT_ROLLING_LOCK_MAX_VY_MPS,
                shove_tilt_deg=FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
            )
            p7 = mdp_terms.flat_rolling_posture_l1(
                env7, lcfg7, flat_moving_scale=48.0, stand_still_scale=48.0,
                slope_scale=15.0, stairs_up_scale=4.5, pure_yaw_scale=1.5,
                flat_lateral_scale=FRESH_FLAT_LATERAL_POSTURE_SCALE,
                flat_shove_tilt_deg=FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
            )
            lar7 = mdp_terms.leg_action_rate_l2(
                env7, flat_scale=1.15, flat_only_scale=LEG_ACTION_RATE_FLAT_ONLY_SCALE,
                stairs_down_scale=1.15, stairs_up_scale=0.0, pure_yaw_scale=0.35,
            )
            jac7 = mdp_terms.clipped_leg_joint_acc_l2(
                env7, lcfg7, flat_scale=1.40, flat_only_scale=LEG_JOINT_ACC_FLAT_ONLY_SCALE,
                stairs_down_scale=1.40, stairs_up_scale=0.10, pure_yaw_scale=0.35,
            )
            ltr7_term = mdp_terms.LegTorqueRateL2(NS(params={"asset_cfg": lcfg7}), env7)
            ltr7_term._step_seen[:] = 2
            ltr7 = ltr7_term(
                env7, lcfg7, flat_scale=1.30, flat_only_scale=LEG_TORQUE_RATE_FLAT_ONLY_SCALE,
                stairs_down_scale=1.35, stairs_up_scale=0.0, pure_yaw_scale=0.35,
            )
            las7_term = mdp_terms.LegActionSmoothnessL2(NS(params={}), env7)
            las7_term._step_seen[:] = 3
            las7 = las7_term(
                env7, wcfg7, flat_scale=1.10, flat_only_scale=LEG_ACTION_SMOOTHNESS_FLAT_ONLY_SCALE,
                stairs_down_scale=1.05, stairs_up_scale=0.18, pure_yaw_scale=0.35,
            )
        # Standstill == flat straight cruise (exact parity!)
        torch.testing.assert_close(v7[0], v7[1], atol=1e-5, rtol=0)
        torch.testing.assert_close(p7[0], p7[1], atol=1e-5, rtol=0)
        torch.testing.assert_close(lar7[0], lar7[1], atol=1e-5, rtol=0)
        # Exact expected scale ratios across all 7 regimes (including pure_yaw=1.5 preserved, lateral=3.0, & 28 deg shove -> 16.0!)
        torch.testing.assert_close(v7, torch.tensor([74.0, 74.0, 1.0, 20.0, 20.0, 20.0, 1.0]) * 12.0, atol=1e-4, rtol=0)
        torch.testing.assert_close(p7 / 1.2, torch.tensor([48.0, 48.0, 1.5, 2.2, 16.0, 15.0, 4.5]), atol=1e-4, rtol=0)
        torch.testing.assert_close(lar7 / 12.0, torch.tensor([2.10, 2.10, 0.35, 1.15, 1.15, 1.15, 0.0]), atol=1e-4, rtol=0)
        torch.testing.assert_close(jac7 / 1200.0, torch.tensor([1.80, 1.80, 0.35, 1.40, 1.40, 1.40, 0.10]), atol=1e-3, rtol=0)
        torch.testing.assert_close(ltr7[:6] / 300.0, torch.tensor([2.40, 2.40, 0.35, 1.30, 1.30, 1.30]), atol=1e-3, rtol=0)
        torch.testing.assert_close(ltr7[6], torch.tensor(0.0), atol=1e-5, rtol=0)
        self.assertAlmostEqual(float(las7[0] / las7[5]), 1.10 / 1.10, places=4)
        self.assertAlmostEqual(float(las7[3] / las7[5]), 1.0, places=4)
        self.assertAlmostEqual(float(las7[4] / las7[5]), 1.0, places=4)
        self.assertAlmostEqual(float(las7[2] / las7[5]), 0.35 / 1.10, places=4)
        self.assertAlmostEqual(float(las7[6] / las7[5]), 0.18 / 1.10, places=4)

    def test_v0014v_local_flat_approach_pad_and_slope_parallel_downstairs(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.config import (
            FRESH_FLAT_HIGHSPEED_POSTURE_SCALE,
            FRESH_FLAT_ONLY_LEG_VEL_SCALE,
            FRESH_FLAT_POSTURE_SCALE,
            LOCAL_FLAT_MAX_Z_SPAN_M,
            LOCAL_FLAT_SCAN_X_RANGE_M,
            LOCAL_FLAT_SCAN_Y_RANGE_M,
            STAIR_UPRIGHT_DOWN_LEAD_MAX_LAG_M,
            STAIR_UPRIGHT_DOWN_TARGET_FRONT_H_M,
            STAIR_UPRIGHT_DOWN_TARGET_PITCH_DEG,
            STAIR_UPRIGHT_DOWN_TARGET_REAR_CALF_RAD,
            STAIR_UPRIGHT_DOWN_TARGET_REAR_H_M,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 1. Verify v0.0.14v/w config constants & FreshRewardsCfg wiring.
        self.assertEqual(LOCAL_FLAT_SCAN_X_RANGE_M, (-0.45, 0.55))
        self.assertEqual(LOCAL_FLAT_SCAN_Y_RANGE_M, (-0.30, 0.30))
        self.assertEqual(LOCAL_FLAT_MAX_Z_SPAN_M, 0.030)
        self.assertEqual(STAIR_UPRIGHT_DOWN_TARGET_FRONT_H_M, 0.34)
        self.assertEqual(STAIR_UPRIGHT_DOWN_LEAD_MAX_LAG_M, 0.04)
        rew = FreshRewardsCfg()
        self.assertEqual(rew.joint_pos_penalty_l1.params["flat_shove_tilt_deg"], 16.0)
        self.assertEqual(rew.stair_upright_progress_bonus.params["down_target_front_h_m"], 0.34)
        self.assertEqual(rew.stair_upright_progress_bonus.params["down_lead_max_lag_m"], 0.04)

        # 2. Local flatness mask: flat stair approach pad (>20 cm from Step 1) matches flat concrete 1:1
        #    (suppresses obstacle_stride_clearance, locks posture=48x & leg_vel=85x & symmetry=1x),
        #    while approaching Step 1 (x=+0.50 riser +24 cm) or standing on a 30-deg slope releases cleanly!
        #    env 0: flat tile (z_span=0.00)
        #    env 1: stairs_up flat approach pad (z_span=0.00 inside [-0.45,0.55], +0.24 riser far ahead at x=+0.80)
        #    env 2: stairs_up reaching Step 1 (riser +0.24 m at x=+0.50 inside crop -> z_span=0.24 > 0.03 -> False!)
        #    env 3: smooth 30-deg slope (z_span=0.58 m inside crop -> False!)
        xs = torch.tensor([-0.40, 0.00, 0.50, 0.80], dtype=torch.float32)
        starts = torch.zeros((4, 4, 3), dtype=torch.float32)
        starts[:, :, 0] = xs.unsqueeze(0)
        hits = torch.zeros((4, 4, 3), dtype=torch.float32)
        hits[:, :, 0] = xs.unsqueeze(0)
        hits[1, 3, 2] = 0.24   # riser far ahead at x=+0.80 (outside [-0.45, +0.55]) -> still locally flat!
        hits[2, 2:, 2] = 0.24  # Step 1 at x=+0.50 (inside crop) -> NOT locally flat!
        hits[3, :, 2] = xs * math.tan(math.radians(30.0))  # 30 deg slope -> NOT locally flat!
        hs_sensor = NS(ray_starts=NS(torch=starts), data=NS(ray_hits_w=NS(torch=hits)))
        cf_sensor = NS(
            data=NS(
                net_normal_forces_w=NS(torch=torch.tensor([[[0, 0, 120.0]] * 4] * 4)),
                last_air_time=NS(torch=torch.full((4, 4), 0.20)),
            ),
            compute_first_contact=lambda _dt: torch.ones((4, 4), dtype=torch.bool),
        )
        class _PadScene(dict):
            sensors = {"height_scanner": hs_sensor, "contact_forces": cf_sensor}
        q_pad = torch.full((4, 12), 0.10, dtype=torch.float32)
        q_pad[:, 1] = 0.20  # slight L/R asymmetry
        dq_pad = torch.ones((4, 12), dtype=torch.float32)
        grav_pad = torch.tensor([[0.0, 0.0, -1.0]] * 4, dtype=torch.float32)
        pad_env = NS(
            num_envs=4, device="cpu", step_dt=0.02, common_step_counter=42,
            scene=_PadScene(robot=NS(
                joint_names=None,
                data=NS(
                    joint_pos=NS(torch=q_pad), default_joint_pos=NS(torch=torch.zeros_like(q_pad)),
                    joint_vel=NS(torch=dq_pad), projected_gravity_b=NS(torch=grav_pad),
                ),
            )),
            command_manager=NS(get_command=lambda _: torch.tensor([[0.8, 0.0, 0.0]] * 4)),
        )
        m_flat = torch.tensor([True, False, False, False])
        m_su = torch.tensor([False, True, True, False])
        m_sl = torch.tensor([False, False, False, True])
        def _pad_tmask(_e, ts):
            m = torch.zeros(4, dtype=torch.bool)
            if "flat" in ts:
                m = m | m_flat
            if any(t in ts for t in mdp_terms.STAIRS_UP_TERRAINS):
                m = m | m_su
            if any(t in ts for t in mdp_terms.SLOPE_TERRAINS):
                m = m | m_sl
            return m
        lcfg = NS(name="robot", joint_ids=list(range(12)))
        wcfg = NS(name="contact_forces", body_ids=[0, 1, 2, 3])
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_pad_tmask):
            loc = mdp_terms._locally_flat_ground_mask(pad_env)
            self.assertEqual(loc.tolist(), [True, True, False, False])
            stride = mdp_terms.obstacle_stride_clearance(pad_env, wcfg)
            self.assertAlmostEqual(float(stride[0]), 0.0, places=6)
            self.assertAlmostEqual(float(stride[1]), 0.0, places=6)  # flat stair approach pad suppressed!
            self.assertGreater(float(stride[2]), 0.25)  # Step 1 active!
            post = mdp_terms.flat_rolling_posture_l1(
                pad_env, lcfg, flat_moving_scale=FRESH_FLAT_POSTURE_SCALE,
                stand_still_scale=FRESH_FLAT_POSTURE_SCALE,
                flat_highspeed_scale=FRESH_FLAT_HIGHSPEED_POSTURE_SCALE,
                slope_scale=15.0, stairs_up_scale=4.5,
            )
            torch.testing.assert_close(post[0], post[1], atol=1e-5, rtol=0)  # flat == stair approach pad!
            self.assertAlmostEqual(float(post[2] / post[0]), 4.5 / 48.0, places=4)  # Step 1 releases to 4.5x!
            self.assertAlmostEqual(float(post[3] / post[0]), 15.0 / 48.0, places=4)  # slope stays 15x!
            lvel = mdp_terms.smooth_terrain_leg_vel_l2(
                pad_env, lcfg, smooth_scale=20.0, flat_only_scale=FRESH_FLAT_ONLY_LEG_VEL_SCALE,
            )
            torch.testing.assert_close(lvel, torch.tensor([74.0, 74.0, 1.0, 20.0]) * 12.0, atol=1e-4, rtol=0)
            sym = mdp_terms.smooth_leg_symmetry_l2(pad_env, lcfg, stairs_up_scale=0.06, l1_scale=0.65)
            torch.testing.assert_close(sym[0], sym[1], atol=1e-5, rtol=0)
            self.assertLess(float(sym[2]), float(sym[0]) * 0.08)

        # 3. Slope-parallel DN24 (35 deg) leading-height & leading-wheel anti-sweep inside stair_upright_progress_bonus:
        #    env 0: ideal slope-parallel DN24 (pit=35 deg, H_F=0.38, H_R=0.35, wDx_F=0.00, wDx_R=-0.02, caR=1.65) -> 1.0
        #    env 1: collapsed front axle (H_F=0.22 m) -> < 0.20
        #    env 2: praying-mantis front wheel sweep (wDx_F=-0.12 m, 8 cm past -4 cm limit) -> < 0.25
        #    env 3: excessive nose-dive (pit=47 deg, 11 deg past 36 deg ceiling) -> < 0.20
        def _mk_v(fh=0.38, rh=0.35, fdx=0.0, rdx=-0.02):
            pos = torch.zeros(12, 3)
            pos[0] = torch.tensor([+0.25, -0.10, 1.0]); pos[1] = torch.tensor([+0.25, +0.10, 1.0])
            pos[2] = torch.tensor([-0.25, -0.10, 1.0]); pos[3] = torch.tensor([-0.25, +0.10, 1.0])
            for li, (h, dx) in enumerate([(fh, fdx), (fh, fdx), (rh, rdx), (rh, rdx)]):
                pos[8 + li] = pos[li] + torch.tensor([dx, 0.0, -h])
                pos[4 + li] = pos[8 + li] + torch.tensor([0.0, 0.0, 0.22])
            return pos
        bpos_v = torch.stack([
            _mk_v(0.38, 0.35, 0.00, -0.02),
            _mk_v(0.22, 0.35, 0.00, -0.02),
            _mk_v(0.38, 0.35, -0.12, -0.02),
            _mk_v(0.38, 0.35, 0.00, -0.02),
        ])
        q_cv = torch.tensor([[+1.65, -1.65, -1.65, +1.65]] * 4)
        cmds_v = torch.tensor([[+0.65, 0.0, 0.0]] * 4)
        p35, p47 = math.radians(35.0), math.radians(47.0)
        grav_v = torch.tensor([
            [math.sin(p35), 0.0, -math.cos(p35)],
            [math.sin(p35), 0.0, -math.cos(p35)],
            [math.sin(p35), 0.0, -math.cos(p35)],
            [math.sin(p47), 0.0, -math.cos(p47)],
        ])
        quat_v = quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.zeros(4))
        v_env = NS(
            num_envs=4, device="cpu",
            scene={"robot": NS(
                joint_names=["fr_calf_joint", "fl_calf_joint", "rr_calf_joint", "rl_calf_joint"],
                data=NS(
                    body_link_pos_w=NS(torch=bpos_v), root_quat_w=NS(torch=quat_v),
                    root_lin_vel_b=NS(torch=cmds_v), projected_gravity_b=NS(torch=grav_v),
                    joint_pos=NS(torch=q_cv),
                ),
            )},
            command_manager=NS(get_command=lambda _: cmds_v),
        )
        ucfg_v = SceneEntityCfg("robot"); ucfg_v.body_ids = list(range(12))
        ccfg_v = SceneEntityCfg("robot"); ccfg_v.joint_ids = [0, 1, 2, 3]
        with patch.object(
            mdp_terms, "_terrain_type_mask",
            side_effect=lambda _e, ts: torch.ones(4, dtype=torch.bool) if ts == mdp_terms.STAIRS_DOWN_TERRAINS else torch.zeros(4, dtype=torch.bool),
        ):
            bon_v = mdp_terms.stair_upright_progress_bonus(
                v_env, ucfg_v, calf_asset_cfg=ccfg_v,
                down_target_pitch_deg=35.0, down_pitch_std_deg=4.5,
                down_target_rear_h_m=0.35, down_target_front_h_m=0.35, down_min_leg_h_m=0.25,
                down_target_rear_calf_rad=1.50, down_min_leg_calf_rad=1.15,
            )
        torch.testing.assert_close(bon_v[0], torch.tensor(1.0), atol=1e-4, rtol=0)
        self.assertLess(float(bon_v[1]), 0.20)
        self.assertLess(float(bon_v[2]), 0.25)
        self.assertLess(float(bon_v[3]), 0.20)

    def test_v0014w_downstairs_alternating_stepping_and_anti_hop(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.config import (
            FRESH_FLAT_HIGHSPEED_POSTURE_SCALE,
            FRESH_TRACK_LIN_WIDE_STD,
            FRESH_TRACK_LIN_WIDE_WEIGHT,
            STAIR_MISSTEP_DOWN_PAIR_PENALTY,
            STAIR_UPRIGHT_DOWN_MIN_LEG_CALF_RAD,
            STAIR_UPRIGHT_DOWN_MIN_LEG_H_M,
            STAIR_UPRIGHT_DOWN_TARGET_ROLL_DEG,
            STAIR_UPRIGHT_TARGET_ROLL_DEG,
            STAIRS_DOWN_ALT_STEP_WEIGHT,
            YAW_STALL_PENALTY_WEIGHT,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 1. Verify v0.0.14x constants & FreshRewardsCfg wiring.
        self.assertEqual(STAIR_MISSTEP_DOWN_PAIR_PENALTY, 1.15)
        self.assertEqual(STAIRS_DOWN_ALT_STEP_WEIGHT, 1.45)
        self.assertEqual(STAIR_UPRIGHT_DOWN_MIN_LEG_H_M, 0.16)
        self.assertEqual(STAIR_UPRIGHT_DOWN_MIN_LEG_CALF_RAD, 0.95)
        self.assertEqual(STAIR_UPRIGHT_TARGET_ROLL_DEG, 3.0)
        self.assertEqual(STAIR_UPRIGHT_DOWN_TARGET_ROLL_DEG, 2.8)
        self.assertEqual(FRESH_FLAT_HIGHSPEED_POSTURE_SCALE, 48.0)
        self.assertEqual(FRESH_TRACK_LIN_WIDE_STD, 2.15)
        self.assertEqual(FRESH_TRACK_LIN_WIDE_WEIGHT, 0.28)
        self.assertEqual(YAW_STALL_PENALTY_WEIGHT, -1.5)
        rew = FreshRewardsCfg()
        self.assertEqual(rew.stair_misstep_guard_l2.params["down_pair_penalty"], 1.15)
        self.assertIs(rew.stairs_down_alternating_step.func, mdp_terms.StairsDownAlternatingStep)
        self.assertEqual(rew.stairs_down_alternating_step.weight, 1.45)
        self.assertEqual(rew.stair_upright_progress_bonus.params["down_min_leg_h_m"], 0.16)
        self.assertEqual(rew.stair_upright_progress_bonus.params["down_min_leg_calf_rad"], 0.95)

        # 2. stair_misstep_guard_l2 blocks 1100 double-rear & 0011 double-front hops on straight stairs_down,
        #    keeps 3-wheel walk (1110) and diagonal trot (1001) at 0.0, and releases on turns & >54 deg emergency shove!
        #    [FR, FL, RR, RL]:
        #      env 0: 1100 (double rear hop) straight DN  -> 1.20
        #      env 1: 0011 (double front hop) straight DN -> 1.20
        #      env 2: 1110 (3-wheel stepping) straight DN -> 0.0
        #      env 3: 1001 (diagonal trot) straight DN    -> 0.0
        #      env 4: 1100 during stair turn (wz=0.6)     -> 0.0
        #      env 5: 1100 during 56 deg shove nose-dive  -> 0.0
        f_g = torch.zeros((6, 4, 3))
        pats = [
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [1, 1, 1, 0],
            [1, 0, 0, 1],
            [1, 1, 0, 0],
            [1, 1, 0, 0],
        ]
        for ei, p in enumerate(pats):
            for wi, gflag in enumerate(p):
                f_g[ei, wi, 2] = 120.0 if gflag else 0.0
        cmds_g = torch.tensor([[0.65, 0.0, 0.0]] * 6)
        cmds_g[4, 2] = 0.60
        grav_g = torch.tensor([[0.0, 0.0, -1.0]] * 6)
        p56 = math.radians(56.0)
        grav_g[5] = torch.tensor([math.sin(p56), 0.0, -math.cos(p56)])
        class _GScene(dict):
            sensors = {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=f_g)))}
        genv = NS(
            num_envs=6, device="cpu",
            scene=_GScene(robot=NS(data=NS(projected_gravity_b=NS(torch=grav_g)))),
            command_manager=NS(get_command=lambda _: cmds_g),
        )
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        with patch.object(
            mdp_terms, "_terrain_type_mask",
            side_effect=lambda _e, ts: torch.ones(6, dtype=torch.bool) if ts == mdp_terms.STAIRS_DOWN_TERRAINS else torch.zeros(6, dtype=torch.bool),
        ):
            mg = mdp_terms.stair_misstep_guard_l2(genv, wcfg)
        torch.testing.assert_close(mg[0], torch.tensor(1.15), atol=1e-4, rtol=0)
        torch.testing.assert_close(mg[1], torch.tensor(1.15), atol=1e-4, rtol=0)
        torch.testing.assert_close(mg[2], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(mg[3], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(mg[4], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(mg[5], torch.tensor(0.0), atol=1e-6, rtol=0)

        # 3. stair_upright_progress_bonus axle-mean x floor unlocks proud alternating DN24 step (42/24 cm, 1.85/1.15 rad)
        #    while still crushing double-squat hunch (25/25 cm, 1.10/1.10 rad) & single-leg collapse (42/10 cm, 1.85/0.55 rad)!
        def _mk_alt(rh_rr, rh_rl, fh=0.38):
            pos = torch.zeros(12, 3)
            pos[0] = torch.tensor([+0.25, -0.10, 1.0]); pos[1] = torch.tensor([+0.25, +0.10, 1.0])
            pos[2] = torch.tensor([-0.25, -0.10, 1.0]); pos[3] = torch.tensor([-0.25, +0.10, 1.0])
            for li, h in enumerate([fh, fh, rh_rr, rh_rl]):
                pos[8 + li] = pos[li] + torch.tensor([0.0, 0.0, -h])
                pos[4 + li] = pos[8 + li] + torch.tensor([0.0, 0.0, 0.22])
            return pos
        bpos_w = torch.stack([
            _mk_alt(0.43, 0.27),  # env 0: textbook alternating DN24 step (mean 35 cm, min 27 >= 25 cm)
            _mk_alt(0.25, 0.25),  # env 1: hunched frog double-squat (mean 25 cm)
            _mk_alt(0.42, 0.10),  # env 2: single-leg collapse (min 10 < 25 cm)
        ])
        q_cw = torch.tensor([
            [+1.65, -1.65, -1.85, +1.20],  # alternating knees: mean 1.525, min 1.20 >= 1.15
            [+1.65, -1.65, -1.10, +1.10],  # double folded toad knees
            [+1.65, -1.65, -1.85, +0.55],  # single collapsed knee (< 1.15)
        ])
        cmds_w = torch.tensor([[+0.65, 0.0, 0.0]] * 3)
        p34 = math.radians(34.0)
        grav_w = torch.tensor([[math.sin(p34), 0.0, -math.cos(p34)]] * 3)
        quat_w = quat_from_euler_xyz(torch.zeros(3), torch.zeros(3), torch.zeros(3))
        w_env = NS(
            num_envs=3, device="cpu",
            scene={"robot": NS(
                joint_names=["fr_calf_joint", "fl_calf_joint", "rr_calf_joint", "rl_calf_joint"],
                data=NS(
                    body_link_pos_w=NS(torch=bpos_w), root_quat_w=NS(torch=quat_w),
                    root_lin_vel_b=NS(torch=cmds_w), projected_gravity_b=NS(torch=grav_w),
                    joint_pos=NS(torch=q_cw),
                ),
            )},
            command_manager=NS(get_command=lambda _: cmds_w),
        )
        ucfg_w = SceneEntityCfg("robot"); ucfg_w.body_ids = list(range(12))
        ccfg_w = SceneEntityCfg("robot"); ccfg_w.joint_ids = [0, 1, 2, 3]
        with patch.object(
            mdp_terms, "_terrain_type_mask",
            side_effect=lambda _e, ts: torch.ones(3, dtype=torch.bool) if ts == mdp_terms.STAIRS_DOWN_TERRAINS else torch.zeros(3, dtype=torch.bool),
        ):
            bon_w = mdp_terms.stair_upright_progress_bonus(
                w_env, ucfg_w, calf_asset_cfg=ccfg_w,
                down_target_pitch_deg=35.0, down_pitch_std_deg=4.5,
                down_target_rear_h_m=0.35, down_target_front_h_m=0.35, down_min_leg_h_m=0.25,
                down_target_rear_calf_rad=1.50, down_min_leg_calf_rad=1.15,
            )
        self.assertGreater(float(bon_w[0]), 0.90)  # alternating DN24 earns >=90% (was 14% in 14v!)
        self.assertLess(float(bon_w[1]), 0.10)     # double frog-squat crushed
        self.assertLess(float(bon_w[2]), 0.10)     # single-leg collapse crushed

        # 4. StairsDownAlternatingStep: credits RR -> RL alternation, rejects RR -> RR limp & 1100 staggered hop!
        fc_buf = torch.zeros((2, 4), dtype=torch.bool)
        la_buf = torch.full((2, 4), 0.16)
        f_buf = torch.zeros((2, 4, 3)); f_buf[:, :, 2] = 120.0
        sensor_a = NS(
            data=NS(net_normal_forces_w=NS(torch=f_buf), last_air_time=NS(torch=la_buf)),
            compute_first_contact=lambda _dt: fc_buf,
        )
        class _AScene(dict):
            sensors = {"contact_forces": sensor_a}
        a_env = NS(
            num_envs=2, device="cpu", step_dt=0.02, episode_length_buf=torch.tensor([20, 20]),
            scene=_AScene(robot=NS(data=NS(
                root_lin_vel_b=NS(torch=torch.tensor([[0.65, 0.0, 0.0], [0.65, 0.0, 0.0]])),
                projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])),
            ))),
            command_manager=NS(get_command=lambda _: torch.tensor([[0.65, 0.0, 0.0], [0.65, 0.0, 0.0]])),
        )
        alt_term = mdp_terms.StairsDownAlternatingStep(NS(params={}), a_env)
        with patch.object(
            mdp_terms, "_terrain_type_mask",
            side_effect=lambda _e, ts: torch.ones(2, dtype=torch.bool) if ts == mdp_terms.STAIRS_DOWN_TERRAINS else torch.zeros(2, dtype=torch.bool),
        ):
            # Step 1: env 0 RR solo TD (RL grounded) -> credits; env 1 double-rear 1100 air -> 0 + triggers cooldown!
            fc_buf[:] = False; fc_buf[0, 2] = True
            f_buf[:] = 0.0; f_buf[:, :, 2] = 120.0; f_buf[1, 2, 2] = 0.0; f_buf[1, 3, 2] = 0.0
            r1 = alt_term(a_env, wcfg)
            self.assertGreater(float(r1[0]), 3.0)
            self.assertAlmostEqual(float(r1[1]), 0.0, places=6)
            # Step 2: env 0 repeats RR solo TD (same-side limp) -> 0 TD bonus; env 1 staggered RR TD during cooldown -> 0!
            fc_buf[:] = False; fc_buf[0, 2] = True; fc_buf[1, 2] = True
            f_buf[:, :, 2] = 120.0
            r2 = alt_term(a_env, wcfg)
            self.assertAlmostEqual(float(r2[0]), 0.0, places=6)
            self.assertAlmostEqual(float(r2[1]), 0.0, places=6)
            # Step 3: env 0 alternates to RL solo TD (RR grounded) -> full alternating bonus!
            fc_buf[:] = False; fc_buf[0, 3] = True
            r3 = alt_term(a_env, wcfg)
            self.assertGreater(float(r3[0]), 3.5)

        # 5. PureYawTrotRhythm unlocks standstill launch on high-yaw |cmd_wz|>=1.75 (breaking +-2.0 freeze)
        #    while still requiring signed_wz > 0.12 on normal yaw commands (1.5 rad/s -> 0.0 at standstill).
        py_f = torch.zeros((2, 4, 3))
        py_f[:, 0, 2] = 120.0; py_f[:, 3, 2] = 120.0  # FR+RL diagonal grounded, FL+RR lifted
        py_sensor = NS(
            data=NS(net_normal_forces_w=NS(torch=py_f), last_air_time=NS(torch=torch.zeros((2, 4)))),
            compute_first_contact=lambda _dt: torch.zeros((2, 4), dtype=torch.bool),
        )
        class _PYScene(dict):
            sensors = {"contact_forces": py_sensor}
        py_env = NS(
            num_envs=2, device="cpu", step_dt=0.02,
            scene=_PYScene(robot=NS(data=NS(
                root_ang_vel_b=NS(torch=torch.zeros((2, 3))),
                projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])),
            ))),
            command_manager=NS(get_command=lambda _: torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 0.5]])),
        )
        py_term = mdp_terms.PureYawTrotRhythm(NS(params={}), py_env)
        py_rcfg = SceneEntityCfg("robot"); py_rcfg.body_ids = [0, 1, 2, 3]
        with patch.object(
            mdp_terms, "_terrain_type_mask",
            side_effect=lambda _e, ts: torch.ones(2, dtype=torch.bool) if "flat" in ts else torch.zeros(2, dtype=torch.bool),
        ):
            r_py = py_term(py_env, py_rcfg, wcfg)
        self.assertGreater(float(r_py[0]), 0.0)
        self.assertAlmostEqual(float(r_py[1]), 0.0, places=6)

    def test_v0014x_omni_strafe_unlock_and_regression_fixes(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            FLAT_LATERAL_SMOOTHNESS_SCALE,
            FLAT_OMNI_STRAFE_PROB,
            FLAT_VEL_STALL_MIN_VX_MPS,
            FLAT_VEL_STALL_MIN_VY_MPS,
            FLAT_VEL_STALL_PENALTY_WEIGHT,
            FLAT_VEL_STALL_VX_PROGRESS_RATIO,
            FLAT_VEL_STALL_VY_PROGRESS_RATIO,
            FRESH_FLAT_LATERAL_ALLOW_AIR_WHEELS,
            FRESH_FLAT_LATERAL_LEG_VEL_SCALE,
            FRESH_FLAT_LATERAL_POSTURE_SCALE,
            FRESH_HIP_LATERAL_SCALE,
            FRESH_HIP_LATERAL_WALL_SCALE,
            KNEE_COLLAPSE_LATERAL_MIN_CALF_RAD,
            STAIRS_DOWN_ALT_MAX_ROLL_DEG,
            STAIRS_DOWN_ALT_MIN_DZ_M,
            STAIRS_DOWN_ALT_TARGET_DZ_M,
            STANDSTILL_TO_STRAFE_SNAP_PROB,
            SYMMETRY_MIRROR_MIN_LAT_MPS,
            YAW_STALL_FLAT_HIGH_YAW_SCALE,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg, WHEEL_SLIP_ROBOT
        from thunder_lab3.tasks.thunder.mdp import symmetry as mdp_sym
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms
        from tests.test_commands import fixture as cmd_fixture

        # 1. Verify v0.0.14x constants & FreshRewardsCfg wiring.
        self.assertEqual(SYMMETRY_MIRROR_MIN_LAT_MPS, 0.55)
        self.assertEqual(STANDSTILL_TO_STRAFE_SNAP_PROB, 0.28)
        self.assertEqual(FLAT_OMNI_STRAFE_PROB, 0.16)
        self.assertEqual(YAW_STALL_FLAT_HIGH_YAW_SCALE, 1.50)
        self.assertEqual(FLAT_VEL_STALL_PENALTY_WEIGHT, -2.6)
        self.assertEqual(FLAT_VEL_STALL_MIN_VY_MPS, 0.25)
        self.assertEqual(FLAT_VEL_STALL_VY_PROGRESS_RATIO, 0.72)
        self.assertEqual(FLAT_VEL_STALL_MIN_VX_MPS, 1.50)
        self.assertEqual(FLAT_VEL_STALL_VX_PROGRESS_RATIO, 0.78)
        self.assertEqual(FRESH_FLAT_LATERAL_POSTURE_SCALE, 2.2)
        self.assertEqual(FRESH_FLAT_LATERAL_LEG_VEL_SCALE, 2.0)
        self.assertEqual(FRESH_FLAT_LATERAL_ALLOW_AIR_WHEELS, 2.0)
        self.assertEqual(FLAT_LATERAL_SMOOTHNESS_SCALE, 0.40)
        self.assertEqual(KNEE_COLLAPSE_LATERAL_MIN_CALF_RAD, 1.30)
        self.assertEqual(FRESH_HIP_LATERAL_WALL_SCALE, 0.15)
        self.assertEqual(FRESH_HIP_LATERAL_SCALE, 0.25)
        self.assertEqual(STAIRS_DOWN_ALT_MIN_DZ_M, 0.04)
        self.assertEqual(STAIRS_DOWN_ALT_TARGET_DZ_M, 0.12)
        self.assertEqual(STAIRS_DOWN_ALT_MAX_ROLL_DEG, 3.0)

        rew = FreshRewardsCfg()
        self.assertIs(rew.flat_vel_stall_penalty_l2.func, mdp_terms.flat_vel_stall_penalty_l2)
        self.assertEqual(rew.flat_vel_stall_penalty_l2.weight, -2.6)
        self.assertEqual(rew.hip_pos_penalty_l1.params["lateral_wall_scale"], 0.15)
        self.assertEqual(rew.hip_pos_penalty_l1.params["lateral_hip_scale"], 0.25)
        self.assertEqual(rew.smooth_wheel_airborne.params["lateral_allow_air_wheels"], 2.0)
        self.assertEqual(rew.leg_joint_vel_l2.params["flat_lateral_scale"], 2.0)
        self.assertEqual(rew.knee_collapse_guard_l2.params["lateral_min_calf_rad"], 1.30)
        self.assertEqual(rew.leg_action_rate_l2.params["flat_lateral_scale"], 0.40)
        self.assertEqual(rew.leg_action_smoothness_l2.params["flat_lateral_scale"], 0.40)
        self.assertEqual(rew.joint_acc_l2.params["flat_lateral_scale"], 0.40)
        self.assertEqual(rew.leg_torque_rate_l2.params["flat_lateral_scale"], 0.40)
        self.assertEqual(rew.touchdown_velocity_l2.params["flat_lateral_scale"], 0.45)
        self.assertEqual(rew.airborne_wheel_descent_l2.params["flat_lateral_scale"], 0.45)
        self.assertEqual(rew.wheel_impact_rate_l2.params["flat_lateral_scale"], 0.45)
        self.assertEqual(rew.stairs_down_alternating_step.params["asset_cfg"].body_names, WHEEL_SLIP_ROBOT.body_names)

        # 2. hip_deviation_l1: releases outward wall + flat_highspeed_min_scale + applies 0.15/0.25 lateral relax
        #    on flat pure lateral (0, 0.8, 0) & diagonal (1.5, 0.8, 0), while straight (2.5, 0, 0) & high-speed
        #    cornering (2.5, 0, 1.2) stay fully locked!
        q_hip = torch.tensor([[+0.25, -0.25, -0.25, +0.25]] * 4)
        cmd_h = torch.tensor([
            [2.5, 0.0, 0.0],   # 0: straight flat sprint -> full lock
            [2.5, 0.0, 1.2],   # 1: high-speed flat cornering (vy=0) -> full lock
            [0.0, 0.8, 0.0],   # 2: flat pure lateral strafe -> fully unlocked
            [1.5, 0.8, 0.0],   # 3: flat high-speed diagonal -> fully unlocked (no flat_highspeed_min_scale trap!)
        ])
        h_env = NS(
            num_envs=4, device="cpu",
            scene={"robot": NS(
                joint_names=["fr_hip_joint", "fl_hip_joint", "rr_hip_joint", "rl_hip_joint"],
                data=NS(joint_pos=NS(torch=q_hip), default_joint_pos=NS(torch=torch.zeros_like(q_hip))),
            )},
            command_manager=NS(get_command=lambda _: cmd_h),
        )
        hcfg = SceneEntityCfg("robot"); hcfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(4, dtype=torch.bool) if "flat" in ts else torch.zeros(4, dtype=torch.bool)):
            hc = mdp_terms.hip_deviation_l1(
                h_env, hcfg, straight_scale=2.5, tuck_target_rad=0.11, deadband_rad=0.01,
                lateral_std=0.35, l2_scale=4.0, outward_l1_scale=1.5, outward_l2_scale=6.0,
                flat_move_outward_l1_extra=3.0, flat_move_outward_l2_extra=26.0,
                flat_move_min_speed_mps=0.0, flat_move_outward_margin_rad=0.095,
                flat_highspeed_min_scale=2.0,
                lateral_wall_scale=FRESH_HIP_LATERAL_WALL_SCALE,
                lateral_hip_scale=FRESH_HIP_LATERAL_SCALE,
            )
        self.assertGreater(float(hc[0]), 20.0)
        self.assertLess(float(hc[1]), float(hc[0]) * 0.45)  # v0.0.18k unlocks moving arc turns while keeping 35% anti-splay guard
        self.assertGreater(float(hc[1]), float(hc[2]) * 2.0)
        self.assertLess(float(hc[2]), float(hc[0]) * 0.03)
        self.assertLess(float(hc[3]), float(hc[0]) * 0.03)

        # 3. smooth_terrain_wheel_airborne allows 2 airborne wheels on flat lateral/diagonal strafing,
        #    still penalizes 3 airborne wheels (1.0), and keeps straight flat pinned (2.0).
        f_air = torch.zeros((4, 4, 3))
        f_air[0, [0, 3], 2] = 120.0  # 2 airborne on straight flat -> 2.0
        f_air[1, [0, 3], 2] = 120.0  # 2 airborne on pure lateral (0, 0.8, 0) -> 0.0
        f_air[2, [0, 3], 2] = 120.0  # 2 airborne on diagonal (1.5, -0.8, 0) -> 0.0
        f_air[3, [0], 2] = 120.0     # 3 airborne on pure lateral -> 1.0
        class _AirScene(dict):
            sensors = {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=f_air)))}
        air_env = NS(
            num_envs=4, device="cpu",
            scene=_AirScene(robot=NS(data=NS(root_lin_vel_b=NS(torch=torch.zeros((4, 3)))))),
            command_manager=NS(get_command=lambda _: torch.tensor([
                [1.5, 0.0, 0.0], [0.0, 0.8, 0.0], [1.5, -0.8, 0.0], [0.0, 0.8, 0.0],
            ])),
        )
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(4, dtype=torch.bool) if "flat" in ts else torch.zeros(4, dtype=torch.bool)):
            wa = mdp_terms.smooth_terrain_wheel_airborne(
                air_env, wcfg, pure_yaw_allow_air_wheels=2.0,
                lateral_allow_air_wheels=FRESH_FLAT_LATERAL_ALLOW_AIR_WHEELS,
            )
        torch.testing.assert_close(wa, torch.tensor([2.0, 0.0, 0.0, 1.0]), atol=1e-5, rtol=0)

        # 4. smooth_terrain_leg_vel_l2, knee_collapse_guard_l2, and leg_action_rate_l2 relax on flat |cmd_vy|>=0.20.
        q_kc = torch.tensor([[+1.40, -1.40, -1.40, +1.40]] * 2)  # 1.40 rad: <1.65 straight, >=1.30 lateral
        dq_lat = torch.ones((2, 12))
        cmd_lr = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.8, 0.0]])
        lr_env = NS(
            num_envs=2, device="cpu", episode_length_buf=torch.tensor([20, 20], dtype=torch.long),
            scene={"robot": NS(
                joint_names=["fr_calf_joint", "fl_calf_joint", "rr_calf_joint", "rl_calf_joint"],
                data=NS(joint_pos=NS(torch=q_kc), joint_vel=NS(torch=dq_lat), projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 2))),
            )},
            action_manager=NS(action=torch.ones((2, 16)), prev_action=torch.zeros((2, 16))),
            command_manager=NS(get_command=lambda _: cmd_lr),
        )
        lcfg2 = NS(name="robot", joint_ids=list(range(12)))
        ccfg2 = NS(name="robot", joint_ids=[0, 1, 2, 3])
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(2, dtype=torch.bool) if "flat" in ts else torch.zeros(2, dtype=torch.bool)):
            lv_lat = mdp_terms.smooth_terrain_leg_vel_l2(
                lr_env, lcfg2, smooth_scale=20.0, flat_only_scale=68.0, flat_lateral_scale=FRESH_FLAT_LATERAL_LEG_VEL_SCALE,
            )
            kc_lat = mdp_terms.knee_collapse_guard_l2(
                lr_env, ccfg2, min_calf_rad=1.65, lateral_min_calf_rad=KNEE_COLLAPSE_LATERAL_MIN_CALF_RAD,
            )
            ar_lat = mdp_terms.leg_action_rate_l2(
                lr_env, flat_scale=1.15, flat_only_scale=1.35, flat_lateral_scale=FLAT_LATERAL_SMOOTHNESS_SCALE,
            )
        torch.testing.assert_close(lv_lat, torch.tensor([68.0, 2.0]) * 12.0, atol=1e-4, rtol=0)
        self.assertGreater(float(kc_lat[0]), 0.20)
        self.assertAlmostEqual(float(kc_lat[1]), 0.0, places=6)
        torch.testing.assert_close(ar_lat, torch.tensor([1.35, 0.40]) * 12.0, atol=1e-4, rtol=0)

        # 5. flat_vel_stall_penalty_l2: breaks flat omni lateral & vx>=1.50 sprint plateaus while exempting C5_01 & stairs!
        #    env 0: flat pure lateral (0, +0.8, 0), vy=0.0, timer=1.0 -> 1.0
        #    env 1: flat pure lateral (0, +0.8, 0), vy=0.50 (>=0.55*0.8=0.44) -> 0.0
        #    env 2: flat pure lateral (0, +0.8, 0), vy=0.0, timer=1.40 (within 0.20s grace) -> 0.0
        #    env 3: flat sprint (3.0, 0, 0), vx=1.80 (<0.78*3.0=2.34), timer=0.40 (>1.0s after jump) -> >0
        #    env 4: flat sprint (3.0, 0, 0), vx=1.80, timer=0.80 (within 1.0s launch grace) -> 0.0
        #    env 5: flat sprint (3.0, 0, 0), vx=2.50 (>=2.34) -> 0.0
        #    env 6: flat C5_01 slick turn (1.0, 0, 1.2), vx=0.30 -> 0.0 (exempt!)
        #    env 7: stairs (0.8, 0.5, 0), vx=0, vy=0 -> 0.0 (stairs exempt!)
        f_cmds = torch.tensor([
            [0.0, 0.8, 0.0], [0.0, 0.8, 0.0], [0.0, 0.8, 0.0],
            [3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 0.0, 0.0],
            [1.0, 0.0, 1.2], [0.8, 0.5, 0.0],
        ])
        f_vels = torch.tensor([
            [0.0, 0.0, 0.0], [0.0, 0.60, 0.0], [0.0, 0.0, 0.0],
            [1.80, 0.0, 0.0], [1.80, 0.0, 0.0], [2.50, 0.0, 0.0],
            [0.30, 0.0, 0.0], [0.0, 0.0, 0.0],
        ])
        f_timers = torch.tensor([1.0, 0.0, 1.40, 0.40, 0.80, 0.0, 0.0, 0.0])
        f_env = NS(
            num_envs=8, device="cpu", episode_length_buf=torch.full((8,), 50, dtype=torch.long),
            scene={"robot": NS(data=NS(root_lin_vel_b=NS(torch=f_vels), projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 8))))},
            command_manager=NS(get_command=lambda _: f_cmds, get_term=lambda _: NS(transient_timer=f_timers)),
        )
        m_flat8 = torch.tensor([True, True, True, True, True, True, True, False])
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: m_flat8 if "flat" in ts else torch.zeros(8, dtype=torch.bool)):
            fvs = mdp_terms.flat_vel_stall_penalty_l2(f_env)
        torch.testing.assert_close(fvs[0], torch.tensor(1.0), atol=1e-5, rtol=0)
        self.assertAlmostEqual(float(fvs[1]), 0.0, places=6)
        self.assertAlmostEqual(float(fvs[2]), 0.0, places=6)
        self.assertGreater(float(fvs[3]), 0.04)
        self.assertAlmostEqual(float(fvs[4]), 0.0, places=6)
        self.assertAlmostEqual(float(fvs[5]), 0.0, places=6)
        self.assertAlmostEqual(float(fvs[6]), 0.0, places=6)
        self.assertAlmostEqual(float(fvs[7]), 0.0, places=6)

        # 6. yaw_stall_penalty_l2: flat |wz|>=1.75 gets 1.50x boost, flat |wz|=1.2 gets 1.0x, C5_01 gets 0.0, stairs keep 2.5x.
        y_cmds = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 1.2], [1.0, 0.0, 1.2], [0.0, 0.0, 2.0]])
        y_env = NS(
            num_envs=4, device="cpu", episode_length_buf=torch.full((4,), 50, dtype=torch.long),
            scene={"robot": NS(data=NS(root_ang_vel_b=NS(torch=torch.zeros((4, 3))), projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 4))))},
            command_manager=NS(get_command=lambda _: y_cmds, get_term=lambda _: NS(transient_timer=torch.zeros(4))),
        )
        def _ymask(_e, ts):
            if ts == ("flat",):
                return torch.tensor([True, True, True, False])
            return torch.tensor([False, False, False, True])
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_ymask):
            yl = mdp_terms.yaw_stall_penalty_l2(y_env)
        torch.testing.assert_close(yl, torch.tensor([1.5, 1.0, 4.2, 2.5]), atol=1e-5, rtol=0)

        # 7. StairsDownAlternatingStep with asset_cfg: rejects 1 cm same-tread micro-stagger & 6.5 deg roll-cheat,
        #    credits genuine 16 cm 2-tread separation at 1.5 deg roll!
        fc_d = torch.zeros((3, 4), dtype=torch.bool)
        la_d = torch.full((3, 4), 0.16)
        f_d = torch.zeros((3, 4, 3)); f_d[:, :, 2] = 120.0
        # 3 envs: 0 = 1 cm same-tread stagger (roll 1.5 deg), 1 = 16 cm real 2-tread step (roll 1.5 deg), 2 = 16 cm but 6.5 deg roll-cheat
        wpos_d = torch.zeros((3, 4, 3))
        wpos_d[0, 2, 2] = 0.01; wpos_d[0, 3, 2] = 0.00  # dz = 1 cm < 4 cm -> 0.0!
        wpos_d[1, 2, 2] = 0.16; wpos_d[1, 3, 2] = 0.00  # dz = 16 cm >= 12 cm -> 1.0!
        wpos_d[2, 2, 2] = 0.16; wpos_d[2, 3, 2] = 0.00  # dz = 16 cm, but roll = 6.5 deg -> 0.0!
        r15, r65 = math.radians(1.5), math.radians(6.5)
        g_d = torch.tensor([
            [0.0, math.sin(r15), -math.cos(r15)],
            [0.0, math.sin(r15), -math.cos(r15)],
            [0.0, math.sin(r65), -math.cos(r65)],
        ])
        s_d = NS(data=NS(net_normal_forces_w=NS(torch=f_d), last_air_time=NS(torch=la_d)), compute_first_contact=lambda _dt: fc_d)
        class _DScene(dict):
            sensors = {"contact_forces": s_d}
        d_env = NS(
            num_envs=3, device="cpu", step_dt=0.02, episode_length_buf=torch.tensor([20, 20, 20]),
            scene=_DScene(robot=NS(data=NS(
                root_lin_vel_b=NS(torch=torch.tensor([[0.65, 0.0, 0.0]] * 3)),
                projected_gravity_b=NS(torch=g_d),
                body_pos_w=NS(torch=wpos_d),
            ))),
            command_manager=NS(get_command=lambda _: torch.tensor([[0.65, 0.0, 0.0]] * 3)),
        )
        alt_d = mdp_terms.StairsDownAlternatingStep(NS(params={}), d_env)
        acfg_d = SceneEntityCfg("robot"); acfg_d.body_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(3, dtype=torch.bool) if ts == mdp_terms.STAIRS_DOWN_TERRAINS else torch.zeros(3, dtype=torch.bool)):
            # Step 1: RR airborne (RL grounded) -> records peak_dz; env 0 gets 0 (dz=1 cm), env 1 gets >0, env 2 gets 0 (roll=6.5 deg)
            f_d[:, 2, 2] = 0.0
            r_air = alt_d(d_env, wcfg, asset_cfg=acfg_d)
            self.assertAlmostEqual(float(r_air[0]), 0.0, places=6)
            self.assertGreater(float(r_air[1]), 0.20)
            self.assertAlmostEqual(float(r_air[2]), 0.0, places=6)
            # Step 2: RR touches down cleanly (even if wheels are now at equal z on landing, peak_dz remembers the 16 cm step!)
            f_d[:, 2, 2] = 120.0; fc_d[:, 2] = True; wpos_d[:, :, 2] = 0.0
            r_td = alt_d(d_env, wcfg, asset_cfg=acfg_d)
            self.assertAlmostEqual(float(r_td[0]), 0.0, places=6)
            self.assertGreater(float(r_td[1]), 3.0)
            self.assertAlmostEqual(float(r_td[2]), 0.0, places=6)

        # 8. Symmetry planar_mask covers flat lateral strafe |cmd_vy| >= 0.55 while staying 0.0 at |cmd_vy| = 0.50 (0% stair leakage!).
        from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS
        gx = torch.linspace(-0.8, 0.8, 17)
        gy = torch.linspace(-0.5, 0.5, 11)
        mx, my = torch.meshgrid(gx, gy, indexing="ij")
        ray_starts = torch.stack([mx.reshape(-1), my.reshape(-1), torch.zeros(187)], dim=-1)
        ray_dirs = torch.tensor([[0.0, 0.0, -1.0]] * 187)
        sym_env = NS(scene={
            "robot": NS(joint_names=list(JOINTS), data=NS(default_joint_pos=torch.zeros(1, 16))),
            "height_scanner": NS(ray_starts=ray_starts, ray_directions=ray_dirs),
        })
        mapper = mdp_sym.ThunderSymmetryMapper(sym_env)
        c_obs = torch.zeros((4, 309))
        c_obs[0, 9:12] = torch.tensor([0.0, +0.80, 0.0])  # flat pure lateral +0.80 -> 1.0
        c_obs[1, 9:12] = torch.tensor([0.8, -0.60, 0.0])  # flat diagonal -0.60 -> 1.0
        c_obs[2, 9:12] = torch.tensor([0.8, +0.50, 0.0])  # stair max vy 0.50 (below 0.55 & <1.15) -> 0.0!
        c_obs[3, 9:12] = torch.tensor([0.0, +0.80, 0.0]); c_obs[3, 140] = 0.25  # uneven height scan -> 0.0!
        pm = mapper.planar_mask(c_obs)
        torch.testing.assert_close(pm, torch.tensor([1.0, 1.0, 0.0, 0.0]), atol=1e-6, rtol=0)

        # 9. Flat command sampler covers pure lateral |vy| in [0.55, 1.00], 4-quadrant diagonals, and standstill-to-strafe snaps.
        torch.manual_seed(14)
        cf, fenv, _ = cmd_fixture(terrain_names=["flat"] * 512, counter=26000 * 24)
        cf.cfg.enable_aggressive_bursts = True
        cf.cfg.flat_omni_strafe_prob = FLAT_OMNI_STRAFE_PROB
        cf.cfg.standstill_to_strafe_snap_prob = STANDSTILL_TO_STRAFE_SNAP_PROB
        fenv.episode_length_buf[:] = 40
        # Test standstill-to-strafe snap from (0,0,0):
        cf.velocity_command_b[:] = 0.0
        cf._resample(torch.arange(512))
        c_all = cf.velocity_command_b
        pure_lat_hi = (c_all[:, 0].abs() < 1e-4) & (c_all[:, 1].abs() >= 0.55) & (c_all[:, 2].abs() < 1e-4)
        self.assertGreater(int(pure_lat_hi.sum()), 20)
        self.assertGreater(int((pure_lat_hi & (c_all[:, 1] > 0)).sum()), 6)
        self.assertGreater(int((pure_lat_hi & (c_all[:, 1] < 0)).sum()), 6)
        # Re-resample from non-zero commands to exercise flat_omni_strafe_prob 4-quadrant diagonals:
        cf.velocity_command_b[:, 0] = 1.0
        cf.velocity_command_b[:, 1:] = 0.0
        cf._resample(torch.arange(512))
        c_all2 = cf.velocity_command_b
        q_pp = (c_all2[:, 0] >= 0.35) & (c_all2[:, 1] >= 0.35)
        q_pn = (c_all2[:, 0] >= 0.35) & (c_all2[:, 1] <= -0.35)
        q_np = (c_all2[:, 0] <= -0.35) & (c_all2[:, 1] >= 0.35)
        q_nn = (c_all2[:, 0] <= -0.35) & (c_all2[:, 1] <= -0.35)
        for qm in (q_pp, q_pn, q_np, q_nn):
            self.assertGreater(int(qm.sum()), 4)

    def test_v0014y_omni_cadence_gimbal_velvet_stop_and_antidrift(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            BRAKING_PITCH_ROLL_RATE_L2_WEIGHT,
            FLAT_MOVE_HIP_FRONT_OUTWARD_SCALE,
            FLAT_MOVE_HIP_OUTWARD_L1_EXTRA,
            FLAT_MOVE_HIP_OUTWARD_L2_EXTRA,
            FLAT_MOVE_HIP_OUTWARD_MARGIN_RAD,
            FLAT_OMNI_TOUCHDOWN_SCALE,
            FRESH_ANG_VEL_XY_FLAT_ONLY_SCALE,
            FRESH_FLAT_LIN_VEL_Z_WEIGHT,
            FRESH_FLAT_ORIENTATION_DEADBAND_RAD,
            FRESH_FLAT_ORIENTATION_L1_SCALE,
            FRESH_FLAT_ORIENTATION_L2_WEIGHT,
            FRESH_SMOOTH_SYMMETRY_LATERAL_DIAG_SCALE,
            OMNI_BAD_GAIT_PENALTY_WEIGHT,
            OMNI_TO_STOP_SNAP_PROB,
            OMNI_TROT_LATERAL_SCALE,
            OMNI_TROT_MAX_FREQ_HZ,
            OMNI_TROT_MIN_FREQ_HZ,
            OMNI_VEL_HANDOFF_ACT_SCALE,
            PURE_YAW_TROT_RHYTHM_WEIGHT,
            REGEN_STAIRS_DOWN_JOINT_THRESHOLD_W,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms
        from tests.test_commands import fixture as cmd_fixture

        # 1. Verify v0.0.18b omni comfort band constants & FreshRewardsCfg wiring.
        self.assertEqual(OMNI_TROT_MIN_FREQ_HZ, 2.05)
        self.assertEqual(OMNI_TROT_MAX_FREQ_HZ, 2.65)
        self.assertEqual(OMNI_TROT_LATERAL_SCALE, 1.00)
        self.assertEqual(OMNI_BAD_GAIT_PENALTY_WEIGHT, -2.20)
        self.assertEqual(OMNI_VEL_HANDOFF_ACT_SCALE, 0.85)
        self.assertEqual(OMNI_TO_STOP_SNAP_PROB, 0.24)
        self.assertEqual(FRESH_SMOOTH_SYMMETRY_LATERAL_DIAG_SCALE, 2.0)
        self.assertEqual(FRESH_FLAT_ORIENTATION_L2_WEIGHT, -21.0)
        self.assertEqual(FRESH_FLAT_ORIENTATION_L1_SCALE, 0.15)
        self.assertEqual(FRESH_FLAT_ORIENTATION_DEADBAND_RAD, 0.009)
        self.assertEqual(FRESH_FLAT_LIN_VEL_Z_WEIGHT, -3.0)
        self.assertEqual(FRESH_ANG_VEL_XY_FLAT_ONLY_SCALE, 5.50)
        self.assertEqual(BRAKING_PITCH_ROLL_RATE_L2_WEIGHT, -0.45)
        self.assertEqual(FLAT_OMNI_TOUCHDOWN_SCALE, 0.45)
        self.assertEqual(FLAT_MOVE_HIP_FRONT_OUTWARD_SCALE, 1.42)
        self.assertEqual(FLAT_MOVE_HIP_OUTWARD_MARGIN_RAD, 0.105)
        self.assertEqual(FLAT_MOVE_HIP_OUTWARD_L1_EXTRA, 3.5)
        self.assertEqual(FLAT_MOVE_HIP_OUTWARD_L2_EXTRA, 20.0)
        self.assertEqual(REGEN_STAIRS_DOWN_JOINT_THRESHOLD_W, 70.0)

        rew = FreshRewardsCfg()
        self.assertIs(rew.omni_bad_gait_penalty_l2.func, mdp_terms.omni_bad_gait_penalty_l2)
        self.assertEqual(rew.omni_bad_gait_penalty_l2.weight, -2.20)
        self.assertIs(rew.flat_lin_vel_z_l2.func, mdp_terms.flat_lin_vel_z_l2)
        self.assertEqual(rew.flat_lin_vel_z_l2.weight, -3.0)
        self.assertIs(rew.braking_pitch_roll_rate_l2.func, mdp_terms.braking_pitch_roll_rate_l2)
        self.assertEqual(rew.braking_pitch_roll_rate_l2.weight, -0.45)
        self.assertEqual(rew.ang_vel_xy_l2.params["flat_only_scale"], 5.50)
        self.assertEqual(rew.flat_orientation_l2.params["l1_scale"], 0.15)
        self.assertEqual(rew.smooth_leg_symmetry_l2.params["lateral_diag_scale"], 2.0)
        self.assertEqual(rew.pure_yaw_trot_rhythm.weight, PURE_YAW_TROT_RHYTHM_WEIGHT)
        self.assertEqual(rew.pure_yaw_trot_rhythm.params["lateral_scale"], 1.00)
        self.assertEqual(rew.hip_pos_penalty_l1.params["flat_move_front_outward_scale"], 1.42)

        # 2. PureYawTrotRhythm speed-coupled stride period & lateral activation:
        #    env 0: slow strafe vy=0.3 (target T_stride=0.541s) landing at exact T_stride=0.54s (1.85 Hz) -> HIGH!
        #    env 1: slow strafe vy=0.3 landing too fast at dt_stride=0.30s (3.3 Hz micro-shuffle!) -> MUCH LOWER!
        #    env 2: fast strafe vy=1.0 (target T_stride=0.345s) landing at exact T_stride=0.34s (2.90 Hz) -> HIGH!
        #    env 3: straight cruise vx=1.0, vy=0, wz=0 -> 0.0!
        f_tr = torch.zeros((4, 4, 3)); f_tr[:, [0, 3], 2] = 120.0
        fc_tr = torch.zeros((4, 4), dtype=torch.bool)
        la_tr = torch.tensor([[0.184, 0.184, 0.184, 0.184], [0.12, 0.12, 0.12, 0.12], [0.177, 0.177, 0.177, 0.177], [0.18] * 4])
        wpos_tr = torch.zeros((4, 4, 3))
        wpos_tr[:, [1, 2], 2] = 0.065  # FL+RR lifted cleanly
        s_tr = NS(data=NS(net_normal_forces_w=NS(torch=f_tr), last_air_time=NS(torch=la_tr)), compute_first_contact=lambda _dt: fc_tr)
        class _TRScene(dict):
            sensors = {"contact_forces": s_tr}
        cmd_tr = torch.tensor([[0.0, 0.30, 0.0], [0.0, 0.30, 0.0], [0.0, 1.00, 0.0], [1.0, 0.0, 0.0]])
        vel_tr = torch.tensor([[0.0, 0.30, 0.0], [0.0, 0.30, 0.0], [0.0, 1.00, 0.0], [1.0, 0.0, 0.0]])
        tr_env = NS(
            num_envs=4, device="cpu", step_dt=0.02, episode_length_buf=torch.tensor([30, 30, 30, 30]),
            scene=_TRScene(robot=NS(data=NS(
                root_lin_vel_b=NS(torch=vel_tr), root_ang_vel_b=NS(torch=torch.zeros((4, 3))),
                body_pos_w=NS(torch=wpos_tr), projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 4)),
            ))),
            command_manager=NS(get_command=lambda _: cmd_tr),
        )
        tr_term = mdp_terms.PureYawTrotRhythm(NS(params={}), tr_env)
        tr_rcfg = SceneEntityCfg("robot"); tr_rcfg.body_ids = [0, 1, 2, 3]
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        # Seed prior touchdown history & swing peak lift at t_now = 1.00s (sim_time starts 0.98 + 0.02 = 1.00)
        tr_term.sim_time[:] = 0.98
        tr_term.peak_lift[:, [0, 3]] = 1.0
        tr_term.last_td_time[0, :] = 1.00 - 0.47  # env 0: ideal ~2.13 Hz slow stride
        tr_term.last_pair_td_time[0, 1] = 1.00 - 0.235  # ideal half-cycle from Pair B
        tr_term.last_td_time[1, :] = 1.00 - 0.30  # env 1: choppy 3.3 Hz shuffle on slow 0.3 m/s!
        tr_term.last_pair_td_time[1, 1] = 1.00 - 0.15
        tr_term.last_td_time[2, :] = 1.00 - 0.377  # env 2: ideal 2.65 Hz fast stride
        tr_term.last_pair_td_time[2, 1] = 1.00 - 0.1885
        fc_tr[:, 0] = True; fc_tr[:, 3] = True  # simultaneous FR+RL touchdown
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(4, dtype=torch.bool) if "flat" in ts else torch.zeros(4, dtype=torch.bool)):
            r_tr = tr_term(tr_env, tr_rcfg, wcfg, lateral_scale=OMNI_TROT_LATERAL_SCALE)
        self.assertGreater(float(r_tr[0]), float(r_tr[1]) * 2.5)   # 1.85 Hz decisively beats 3.3 Hz shuffle by >2.5x!
        self.assertGreater(float(r_tr[2]), 5.0)                    # 2.90 Hz fast strafe earns high rhythm bonus!
        self.assertAlmostEqual(float(r_tr[3]), 0.0, places=6)      # straight flat stays 0.0!

        # 3. omni_bad_gait_penalty_l2: penalizes 0-wheel flight (1.5), 1-wheel hop (0.8), pace 1010 (0.85),
        #    bound 1100 (0.85) on flat omni; pays 0.0 for diagonal trot 1001, straight flat, stairs, & 28 deg shove!
        f_bg = torch.zeros((8, 4, 3))
        bg_pats = [
            [0, 0, 0, 0],  # 0: 4-wheel flight on lateral -> 1.5
            [1, 0, 0, 0],  # 1: 3-wheel hop on pure yaw -> 0.8
            [1, 0, 1, 0],  # 2: same-side pace on lateral -> 0.85
            [1, 1, 0, 0],  # 3: front-back bound on lateral -> 0.85
            [1, 0, 0, 1],  # 4: clean diagonal trot -> 0.0
            [0, 0, 0, 0],  # 5: straight flat (not omni) -> 0.0
            [0, 0, 0, 0],  # 6: stairs (not local flat) -> 0.0
            [0, 0, 0, 0],  # 7: 28 deg flat shove -> 0.0
        ]
        for ei, p in enumerate(bg_pats):
            for wi, gflag in enumerate(p):
                f_bg[ei, wi, 2] = 120.0 if gflag else 0.0
        bg_cmds = torch.tensor([
            [0.0, 0.8, 0.0], [0.0, 0.0, 1.5], [0.0, 0.8, 0.0], [0.0, 0.8, 0.0],
            [0.0, 0.8, 0.0], [2.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.8, 0.0],
        ])
        bg_grav = torch.tensor([[0.0, 0.0, -1.0]] * 8)
        t28 = math.radians(28.0)
        bg_grav[7] = torch.tensor([0.0, math.sin(t28), -math.cos(t28)])
        class _BGScene(dict):
            sensors = {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=f_bg)))}
        bg_env = NS(
            num_envs=8, device="cpu",
            scene=_BGScene(robot=NS(data=NS(projected_gravity_b=NS(torch=bg_grav)))),
            command_manager=NS(get_command=lambda _: bg_cmds),
        )
        m_flat8 = torch.tensor([True, True, True, True, True, True, False, True])
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: m_flat8 if "flat" in ts else torch.zeros(8, dtype=torch.bool)):
            bg = mdp_terms.omni_bad_gait_penalty_l2(bg_env, wcfg)
        torch.testing.assert_close(bg, torch.tensor([1.5, 0.8, 0.85, 0.85, 0.0, 0.0, 0.0, 0.0]), atol=1e-5, rtol=0)

        # 4. Sign-correct lateral diagonal symmetry in smooth_leg_symmetry_l2:
        #    When FR+RL both swing +Y together, d_FR_hip = -0.25 and d_RL_hip = +0.25 (opposite URDF sign!),
        #    while thigh & calf lift in SAME URDF sign (q_FR == q_RL).
        jnames12 = [
            "fr_hip_joint", "fr_thigh_joint", "fr_calf_joint",
            "fl_hip_joint", "fl_thigh_joint", "fl_calf_joint",
            "rr_hip_joint", "rr_thigh_joint", "rr_calf_joint",
            "rl_hip_joint", "rl_thigh_joint", "rl_calf_joint",
        ]
        q_def12 = torch.tensor([[-0.12, -0.93, 1.96, 0.12, 0.93, -1.96, 0.12, 0.93, -1.96, -0.12, -0.93, 1.96]] * 3)
        q_ld = q_def12.clone()
        # env 0: perfect symmetric lateral diagonal step (FR hip -0.25, RL hip +0.25; both FR/RL calves lift -0.35!)
        q_ld[0, 0] -= 0.25; q_ld[0, 9] += 0.25; q_ld[0, 2] -= 0.35; q_ld[0, 11] -= 0.35
        # env 1: broken hip twist (FR hip -0.25, RL hip -0.25 -> opposite world Y directions!) -> penalized!
        q_ld[1, 0] -= 0.25; q_ld[1, 9] -= 0.25; q_ld[1, 2] -= 0.35; q_ld[1, 11] -= 0.35
        # env 2: broken calf desync (FR lifts -0.35, RL stays 0) -> penalized!
        q_ld[2, 0] -= 0.25; q_ld[2, 9] += 0.25; q_ld[2, 2] -= 0.35
        ld_env = NS(
            num_envs=3, device="cpu",
            scene={"robot": NS(joint_names=jnames12, data=NS(joint_pos=NS(torch=q_ld), default_joint_pos=NS(torch=q_def12)))},
            command_manager=NS(get_command=lambda _: torch.tensor([[0.0, 0.80, 0.0]] * 3)),
        )
        lcfg12 = SceneEntityCfg("robot"); lcfg12.joint_ids = list(range(12))
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(3, dtype=torch.bool)):
            ld_c = mdp_terms.smooth_leg_symmetry_l2(ld_env, lcfg12, lateral_diag_scale=2.0)
        self.assertLess(float(ld_c[0]), 0.05)       # perfect lateral diagonal sync pays ~0!
        self.assertGreater(float(ld_c[1]), 0.45)    # twisted hip yaw-fight strongly penalized!
        self.assertGreater(float(ld_c[2]), 0.20)    # desynced calf lift penalized!

        # 5. Velocity-aware smooth stop handoff (vy 0.8 -> 0): cmd=(0,0,0) while act_vy=0.70 stays smoothly relaxed
        #    instead of slamming 48x/74x/5x on frame 1, and locks fully once act_vy=0.05!
        q_st = torch.full((2, 12), 0.10)
        dq_st = torch.ones((2, 12))
        f_st = torch.zeros((2, 4, 3)); f_st[:, [0, 3], 2] = 120.0  # 2 wheels mid-step during stop!
        class _STScene(dict):
            sensors = {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=f_st)))}
        st_env = NS(
            num_envs=2, device="cpu",
            scene=_STScene(robot=NS(data=NS(
                joint_pos=NS(torch=q_st), default_joint_pos=NS(torch=torch.zeros_like(q_st)),
                joint_vel=NS(torch=dq_st),
                root_lin_vel_b=NS(torch=torch.tensor([[0.0, 0.70, 0.0], [0.0, 0.05, 0.0]])),
                root_ang_vel_b=NS(torch=torch.zeros((2, 3))),
                projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 2)),
            ))),
            command_manager=NS(get_command=lambda _: torch.zeros((2, 3))),  # operator released stick to (0,0,0)!
        )
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(2, dtype=torch.bool) if "flat" in ts else torch.zeros(2, dtype=torch.bool)):
            p_st = mdp_terms.flat_rolling_posture_l1(
                st_env, lcfg12, flat_moving_scale=48.0, stand_still_scale=48.0, flat_lateral_scale=3.0,
            )
            v_st = mdp_terms.smooth_terrain_leg_vel_l2(
                st_env, lcfg12, smooth_scale=20.0, flat_only_scale=74.0, flat_lateral_scale=2.0,
            )
            a_st = mdp_terms.smooth_terrain_wheel_airborne(
                st_env, wcfg, lateral_allow_air_wheels=2.0, flat_stand_scale=5.0,
            )
        torch.testing.assert_close(p_st / 1.2, torch.tensor([3.0, 48.0]), atol=1e-4, rtol=0)
        torch.testing.assert_close(v_st / 12.0, torch.tensor([2.0, 74.0]), atol=1e-4, rtol=0)
        self.assertAlmostEqual(float(a_st[0]), 0.0, places=5)
        self.assertGreater(float(a_st[1]), 9.5)

        # 6. Flat gimbal trio (flat_orientation_l2 L1+L2, flat_lin_vel_z_l2, terrain_aware_ang_vel_xy_l2 flat_only,
        #    braking_pitch_roll_rate_l2 flat_only+transient_only) active on flat and 0/unboosted on stairs & 28 deg shoves.
        r3 = math.radians(3.0)
        g_gm = torch.tensor([
            [0.0, math.sin(r3), -math.cos(r3)],    # 0: flat 3 deg wobble (transient active)
            [0.0, math.sin(r3), -math.cos(r3)],    # 1: flat 3 deg wobble (steady, timer=0)
            [0.0, math.sin(r3), -math.cos(r3)],    # 2: stairs 3 deg (transient active)
            [0.0, math.sin(t28), -math.cos(t28)],  # 3: flat 28 deg shove (transient active)
        ])
        gm_env = NS(
            num_envs=4, device="cpu",
            scene={"robot": NS(data=NS(
                root_lin_vel_b=NS(torch=torch.tensor([[0.0, 0.0, 0.5]] * 4)),
                root_ang_vel_b=NS(torch=torch.tensor([[1.0, 0.0, 0.0]] * 4)),
                projected_gravity_b=NS(torch=g_gm),
            ))},
            command_manager=NS(
                get_command=lambda _: torch.tensor([[1.0, 0.0, 0.0]] * 4),
                get_term=lambda _: NS(transient_timer=torch.tensor([1.0, 0.0, 1.0, 1.0])),
            ),
        )
        m_gm_flat = torch.tensor([True, True, False, True])
        m_gm_su = torch.tensor([False, False, True, False])
        def _gm_mask(_e, ts):
            m = torch.zeros(4, dtype=torch.bool)
            if "flat" in ts: m = m | m_gm_flat
            if any(t in ts for t in mdp_terms.STAIRS_UP_TERRAINS): m = m | m_gm_su
            return m
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_gm_mask):
            fo = mdp_terms.flat_orientation_l2(gm_env, l1_scale=0.15, deadband_rad=0.009, shove_tilt_deg=16.0)
            fz = mdp_terms.flat_lin_vel_z_l2(gm_env, shove_tilt_deg=16.0)
            aw = mdp_terms.terrain_aware_ang_vel_xy_l2(gm_env, flat_scale=2.8, flat_only_scale=5.5, shove_tilt_deg=16.0)
            br = mdp_terms.braking_pitch_roll_rate_l2(gm_env, flat_only=True, transient_only=True, shove_tilt_deg=16.0)
        self.assertGreater(float(fo[0]), math.sin(r3) ** 2 + 0.005)
        self.assertAlmostEqual(float(fo[2]), 0.0, places=6)
        torch.testing.assert_close(fz, torch.tensor([0.25, 0.25, 0.0, 0.0]), atol=1e-5, rtol=0)
        torch.testing.assert_close(aw, torch.tensor([5.5, 5.5, 1.0, 2.8]), atol=1e-4, rtol=0)
        torch.testing.assert_close(br, torch.tensor([1.0, 0.0, 0.0, 0.0]), atol=1e-5, rtol=0)

        # 7. Symmetric front + rear hip anti-drift (1.38x on BOTH front & rear hips on flat straight cruise).
        q_fh = torch.tensor([
            [+0.05, -0.05, +0.11, -0.11],  # 0: front splayed (-0.05 inward), rear tucked (+0.11 inward)
            [-0.11, +0.11, -0.05, +0.05],  # 1: front tucked (+0.11 inward), rear splayed (-0.05 inward)
        ])
        fh_env = NS(
            num_envs=2, device="cpu",
            scene={"robot": NS(
                joint_names=["fr_hip_joint", "fl_hip_joint", "rr_hip_joint", "rl_hip_joint"],
                data=NS(joint_pos=NS(torch=q_fh), default_joint_pos=NS(torch=torch.zeros_like(q_fh))),
            )},
            command_manager=NS(get_command=lambda _: torch.tensor([[3.0, 0.0, 0.0]] * 2)),
        )
        hcfg4 = SceneEntityCfg("robot"); hcfg4.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(2, dtype=torch.bool) if "flat" in ts else torch.zeros(2, dtype=torch.bool)):
            hc_sym = mdp_terms.hip_deviation_l1(
                fh_env, hcfg4, straight_scale=2.5, tuck_target_rad=0.11, deadband_rad=0.01,
                lateral_std=0.35, l2_scale=4.0, outward_l1_scale=1.5, outward_l2_scale=6.0,
                flat_move_outward_l1_extra=3.5, flat_move_outward_l2_extra=30.0,
                flat_move_min_speed_mps=0.0, flat_move_outward_margin_rad=0.105,
                flat_move_front_outward_scale=1.38, flat_move_rear_outward_scale=1.38,
            )
        torch.testing.assert_close(hc_sym[0], hc_sym[1], atol=1e-5, rtol=0)

        # 8. commands.py omni_to_stop_snap_prob fires direct (0, +-vy, 0) -> (0, 0, 0) velvet-stop snaps on flat.
        torch.manual_seed(29)
        cf_s, senv, _ = cmd_fixture(terrain_names=["flat"] * 512, counter=26000 * 24)
        cf_s.cfg.enable_aggressive_bursts = True
        cf_s.cfg.aggressive_burst_prob = 0.0
        cf_s.cfg.omni_to_stop_snap_prob = OMNI_TO_STOP_SNAP_PROB
        senv.episode_length_buf[:] = 40
        cf_s.velocity_command_b[:] = torch.tensor([0.0, 0.80, 0.0])
        cf_s._resample(torch.arange(512))
        stopped_cnt = int((torch.linalg.vector_norm(cf_s.velocity_command_b, dim=1) < 1e-4).sum().item())
        self.assertGreater(stopped_cnt, 60)

    def test_v0015b_schemeA_omni_kinematic_ref_track(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            OMNI_REF_TRACK_PLL_GAIN,
            OMNI_REF_TRACK_PLL_MAX_ERR,
            OMNI_REF_TRACK_WEIGHT,
            OMNI_TROT_MAX_FREQ_HZ,
            OMNI_TROT_MIN_DUTY,
            compute_omni_gait_reference,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg, OMNI_REF_ROBOT
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 1. Verify Scheme A constants & FreshRewardsCfg wiring.
        self.assertEqual(OMNI_REF_TRACK_WEIGHT, 3.50)
        self.assertEqual(OMNI_REF_TRACK_PLL_GAIN, 0.12)
        self.assertEqual(OMNI_REF_TRACK_PLL_MAX_ERR, 0.20)
        rew = FreshRewardsCfg()
        self.assertIs(rew.omni_kinematic_ref_track.func, mdp_terms.OmniKinematicRefTrack)
        self.assertEqual(rew.omni_kinematic_ref_track.weight, 3.50)
        self.assertEqual(rew.omni_kinematic_ref_track.params["asset_cfg"].joint_names, OMNI_REF_ROBOT.joint_names)
        self.assertEqual(rew.omni_kinematic_ref_track.params["asset_cfg"].body_names, OMNI_REF_ROBOT.body_names)

        # 2. Soft-PLL auto-lock on EITHER Pair A (diag_a) or Pair B (diag_b) first lift,
        #    perfect tracking -> ~1.0, mismatched gait/joints -> <0.35, stairs/straight/frozen/shove -> 0.0.
        n = 7
        cmds = torch.tensor([
            [0.0, +1.0, 0.0],  # 0: flat fast strafe lifting Pair B (diag_a), exact ref match -> ~1.0
            [0.0, -1.0, 0.0],  # 1: flat fast strafe lifting Pair A (diag_b), exact ref match -> ~1.0
            [0.0, +1.0, 0.0],  # 2: flat fast strafe lifting Pair B, WRONG joints & 0cm scuff -> <0.55
            [1.5, 0.0, 0.0],   # 3: flat straight cruise -> 0.0
            [0.0, +1.0, 0.0],  # 4: stairs -> 0.0
            [0.0, +0.3, 0.0],  # 5: flat slow strafe FROZEN (vy=0) -> 0.0
            [0.0, +1.0, 0.0],  # 6: flat 28 deg shove -> 0.0
        ], dtype=torch.float32)
        vels = torch.tensor([
            [0.0, +1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, +1.0, 0.0],
            [1.5, 0.0, 0.0],
            [0.0, +1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, +1.0, 0.0],
        ], dtype=torch.float32)
        angs = torch.zeros((n, 3), dtype=torch.float32)
        grav = torch.tensor([[0.0, 0.0, -1.0]] * n, dtype=torch.float32)
        t28 = math.radians(28.0)
        grav[6] = torch.tensor([0.0, math.sin(t28), -math.cos(t28)])

        # Expected lock phases at vy=1.0 (duty=OMNI_TROT_MIN_DUTY): init_a = (duty-0.5) + 0.15*(1-duty)
        init_a = (OMNI_TROT_MIN_DUTY - 0.5) + 0.15 * (1.0 - OMNI_TROT_MIN_DUTY)
        init_b = OMNI_TROT_MIN_DUTY + 0.15 * (1.0 - OMNI_TROT_MIN_DUTY)
        phi_init = torch.tensor([init_a, init_b, init_a, 0.0, 0.0, init_a, init_a], dtype=torch.float32)
        q_exp, z_exp, _, _, _, _ = compute_omni_gait_reference(phi_init, cmds[:, 1], cmds[:, 2])
        q_in = q_exp.clone()
        q_in[2] = q_in[2] + 0.75  # wildly distorted leg joints on env 2

        wpos = torch.zeros((n, 4, 3), dtype=torch.float32)
        wpos[:, :, 2] = 0.10 + z_exp
        wpos[2, :, 2] = 0.10  # 0 cm floor scuff on env 2

        forces = torch.zeros((n, 4, 3), dtype=torch.float32)
        forces[[0, 2, 4, 5, 6], 0, 2] = 120.0; forces[[0, 2, 4, 5, 6], 3, 2] = 120.0  # diag_a
        forces[1, 1, 2] = 120.0; forces[1, 2, 2] = 120.0                              # diag_b
        forces[3, :, 2] = 120.0
        fc_buf = torch.zeros((n, 4), dtype=torch.bool)
        sensor = NS(
            data=NS(net_normal_forces_w=NS(torch=forces)),
            compute_first_contact=lambda _dt: fc_buf,
        )
        class _RScene(dict):
            sensors = {"contact_forces": sensor}
        r_env = NS(
            num_envs=n, device="cpu", step_dt=0.02, episode_length_buf=torch.full((n,), 20, dtype=torch.long),
            scene=_RScene(robot=NS(data=NS(
                joint_pos=NS(torch=q_in), body_pos_w=NS(torch=wpos),
                root_lin_vel_b=NS(torch=vels), root_ang_vel_b=NS(torch=angs),
                projected_gravity_b=NS(torch=grav),
            ))),
            command_manager=NS(get_command=lambda _: cmds),
        )
        rcfg = SceneEntityCfg("robot"); rcfg.joint_ids = list(range(12)); rcfg.body_ids = [0, 1, 2, 3]
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        term = mdp_terms.OmniKinematicRefTrack(NS(params={}), r_env)
        m_flat = torch.tensor([True, True, True, True, False, True, True])
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: m_flat if "flat" in ts else torch.zeros(n, dtype=torch.bool)):
            r1 = term(r_env, rcfg, wcfg)
        self.assertTrue(bool(term.phase_locked[0]) and bool(term.phase_locked[1]))
        self.assertGreater(float(r1[0]), 0.98)
        self.assertGreater(float(r1[1]), 0.98)
        self.assertLess(float(r1[2]), 0.62)
        torch.testing.assert_close(r1[3:], torch.zeros(4), atol=1e-6, rtol=0)

        # 3. Soft-PLL: gentle nudge within +-pll_max_err cycle; refuses to chase 0.25 out-of-window wrong-frequency step!
        term.phi[0] = 0.96 - OMNI_TROT_MAX_FREQ_HZ * 0.02  # after +freq*dt lands at 0.96 (err_a = +0.04 <= pll_max_err -> nudged)
        term.phi[1] = 0.75 - OMNI_TROT_MAX_FREQ_HZ * 0.02  # after +freq*dt lands at 0.75 (err_a = +0.25 > pll_max_err -> NO nudge!)
        term.phase_locked[0:2] = True
        fc_buf[:] = False
        fc_buf[0, 0] = True; fc_buf[1, 0] = True
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: m_flat if "flat" in ts else torch.zeros(n, dtype=torch.bool)):
            _ = term(r_env, rcfg, wcfg)
        torch.testing.assert_close(term.phi[0], torch.tensor(0.96 + OMNI_REF_TRACK_PLL_GAIN * 0.04), atol=1e-4, rtol=0)
        torch.testing.assert_close(term.phi[1], torch.tensor(0.75), atol=1e-4, rtol=0)

        # 4. Velvet omni-to-stop deceleration: cmd=(0,0,0) while act_vy=0.50 keeps smooth positive tracking,
        #    and hands off cleanly to 0.0 & unlocks phase once settled at act_vy=0.05!
        fc_buf[:] = False
        cmds[0] = torch.tensor([0.0, 0.0, 0.0])
        cmds[1] = torch.tensor([0.0, 0.0, 0.0])
        vels[0] = torch.tensor([0.0, 0.50, 0.0])  # still decelerating
        vels[1] = torch.tensor([0.0, 0.05, 0.0])  # settled
        term.phase_locked[0:2] = True
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: m_flat if "flat" in ts else torch.zeros(n, dtype=torch.bool)):
            r_stop = term(r_env, rcfg, wcfg)
        self.assertGreater(float(r_stop[0]), 0.35)
        self.assertTrue(bool(term.phase_locked[0]))
        self.assertAlmostEqual(float(r_stop[1]), 0.0, places=6)
        self.assertFalse(bool(term.phase_locked[1]))

    def test_v0016a_ramp_jump_suppression_drop_landing_overfreq_and_commands(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.config import (
            DROP_RESET_FLAT_PROB,
            DROP_RESET_RAMP_PROB,
            FLAT_PURE_YAW_BAND_PROB,
            HIP_TORQUE_DEADBAND_NM,
            OMNI_TROT_OVER_FREQ_PENALTY,
            RAMP_FLIGHT_CONTROL_WEIGHT,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg, ThunderFreshEnvCfg, ThunderFreshPlayEnvCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 1. Verify v0.0.18b wiring in FreshRewardsCfg, ThunderFreshEnvCfg, and ThunderFreshPlayEnvCfg.
        self.assertEqual(HIP_TORQUE_DEADBAND_NM, 10.5)
        self.assertEqual(OMNI_TROT_OVER_FREQ_PENALTY, 1.90)
        self.assertEqual(RAMP_FLIGHT_CONTROL_WEIGHT, -1.15)
        rew = FreshRewardsCfg()
        self.assertIs(rew.ramp_flight_control_l2.func, mdp_terms.RampFlightAndLandingControl)
        self.assertIs(rew.contact_forces.func, mdp_terms.terrain_aware_contact_forces)
        self.assertEqual(rew.ramp_flight_control_l2.weight, RAMP_FLIGHT_CONTROL_WEIGHT)
        self.assertEqual(rew.pure_yaw_trot_rhythm.params["over_freq_penalty"], OMNI_TROT_OVER_FREQ_PENALTY)
        from thunder_lab3.assets.contract import packaged_urdf
        import os as _os
        with patch.dict(_os.environ, {"NEWPOSE_URDF": str(packaged_urdf()), "NEWPOSE_USD_CACHE": "/tmp/thunder_usd_test"}):
            train_cfg = ThunderFreshEnvCfg()
            play_cfg = ThunderFreshPlayEnvCfg()
        self.assertEqual(train_cfg.events.reset_root.params["drop_reset_flat_prob"], DROP_RESET_FLAT_PROB)
        self.assertEqual(train_cfg.events.reset_root.params["drop_reset_ramp_prob"], DROP_RESET_RAMP_PROB)
        self.assertIn("ramp_jump_drop", train_cfg.scene.terrain.terrain_generator.sub_terrains)
        for mkey in ("mountain_platform_gap", "mountain_boulder_log", "taishan_irregular_stairs", "mountain_scree_slope", "mountain_narrow_bridge"):
            self.assertIn(mkey, train_cfg.scene.terrain.terrain_generator.sub_terrains)
        self.assertEqual(play_cfg.events.reset_root.params["drop_reset_flat_prob"], 0.0)
        self.assertEqual(play_cfg.events.reset_root.params["drop_reset_ramp_prob"], 0.0)

        # 2. RampFlightAndLandingControl: crest suppression + mid-air attitude/pose + drop-landing impact/rebound
        #    and strict 0.0 leakage on stairs & normal grounded flat cruising.
        n = 6
        # 0: ramp_jump_drop cresting/flying (vz_w=+1.5, 35 deg tilt)
        # 1: ramp_jump_drop fast 4-wheel grounded uphill climb (vz_w=+1.35 m/s, 4 wheels on ramp!) -> MUST BE 0.0!
        # 2: fast slope cresting (vx=2.5, vz_w=+1.4, all4_air)
        # 3: flat drop-reset landing (will transition air -> hard 1400 N + 0.9 m/s rebound)
        # 4: stairs_up airborne & high vz_w -> MUST BE 0.0
        # 5: flat normal grounded cruise (vx=2.0, vz_w=0.0) -> MUST BE 0.0
        cmds = torch.tensor([
            [2.5, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ], dtype=torch.float32)
        lv_b = torch.tensor([
            [2.5, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ], dtype=torch.float32)
        lv_w = torch.tensor([
            [2.5, 0.0, 1.50],
            [2.0, 0.0, 1.35],
            [2.5, 0.0, 1.40],
            [1.0, 0.0, -1.50],
            [0.8, 0.0, 1.60],
            [2.0, 0.0, 0.00],
        ], dtype=torch.float32)
        av_b = torch.zeros((n, 3), dtype=torch.float32)
        av_b[0, 1] = 1.2
        grav = torch.tensor([[0.0, 0.0, -1.0]] * n, dtype=torch.float32)
        t35 = math.radians(35.0)
        grav[0] = torch.tensor([math.sin(t35), 0.0, -math.cos(t35)])
        q_def = torch.zeros((n, 12), dtype=torch.float32)
        q_pos = q_def.clone()
        q_pos[0] = 0.60  # distorted mid-air legs
        q_pos[:, [2, 5, 8, 11]] = torch.tensor([1.20, -1.20, -1.20, 1.20])  # bent knees (below 1.65, above 1.05)

        forces = torch.zeros((n, 4, 3), dtype=torch.float32)
        forces[[1, 5], :, 2] = 120.0  # envs 1 and 5 grounded; envs 0, 2, 3, 4 airborne
        sensor = NS(
            body_names=["fr_foot_Link", "fl_foot_Link", "rr_foot_Link", "rl_foot_Link"],
            data=NS(net_normal_forces_w=NS(torch=forces)),
        )
        class _RFScene(dict):
            sensors = {"contact_forces": sensor}
        rf_env = NS(
            num_envs=n, device="cpu", step_dt=0.02, common_step_counter=1,
            episode_length_buf=torch.full((n,), 10, dtype=torch.long),
            _thunder_drop_reset_timer=torch.tensor([0.0, 0.0, 0.0, 1.2, 0.0, 0.0]),
            scene=_RFScene(robot=NS(
                joint_names=[
                    "fr_hip_joint", "fr_thigh_joint", "fr_calf_joint",
                    "fl_hip_joint", "fl_thigh_joint", "fl_calf_joint",
                    "rr_hip_joint", "rr_thigh_joint", "rr_calf_joint",
                    "rl_hip_joint", "rl_thigh_joint", "rl_calf_joint",
                ],
                data=NS(
                    joint_pos=NS(torch=q_pos), default_joint_pos=NS(torch=q_def),
                    joint_vel=NS(torch=torch.ones((n, 12))),
                    root_lin_vel_b=NS(torch=lv_b), root_lin_vel_w=NS(torch=lv_w),
                    root_ang_vel_b=NS(torch=av_b), projected_gravity_b=NS(torch=grav),
                ),
            )),
            command_manager=NS(get_command=lambda _: cmds),
        )
        lcfg = SceneEntityCfg("robot"); lcfg.joint_ids = list(range(12))
        ccfg = SceneEntityCfg("robot"); ccfg.joint_ids = [2, 5, 8, 11]
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        rf_term = mdp_terms.RampFlightAndLandingControl(NS(params={}), rf_env)

        m_ramp = torch.tensor([True, True, False, False, False, False])
        m_slope = torch.tensor([False, False, True, False, False, False])
        m_flat = torch.tensor([False, False, False, True, False, True])
        m_su = torch.tensor([False, False, False, False, True, False])
        def _rf_mask(_e, ts):
            m = torch.zeros(n, dtype=torch.bool)
            if "ramp_jump_drop" in ts: m = m | m_ramp
            if any(t in ts for t in mdp_terms.SLOPE_TERRAINS): m = m | m_slope
            if "flat" in ts: m = m | m_flat
            if any(t in ts for t in mdp_terms.STAIRS_UP_TERRAINS): m = m | m_su
            return m

        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_rf_mask):
            # Advance 5 airborne steps (0.10 s >= 0.08 s min flight)
            for s in range(1, 6):
                rf_env.common_step_counter = s
                c_air = rf_term(rf_env, lcfg, wcfg)
            self.assertGreater(float(c_air[0]), 2.0)  # crest + 35 deg air tilt + pose + rate
            self.assertAlmostEqual(float(c_air[1]), 0.0, places=6)  # smooth grounded climb
            self.assertGreater(float(c_air[2]), 0.3)  # fast slope crest suppression
            self.assertAlmostEqual(float(c_air[4]), 0.0, places=6)  # stairs_up = 0.0
            self.assertAlmostEqual(float(c_air[5]), 0.0, places=6)  # normal flat cruise = 0.0

            # Now env 0 (soft 350 N landing, 0 rebound) and env 3 (hard 1400 N slam + 0.95 m/s rebound) land!
            forces[0, :, 2] = 350.0
            forces[3, :, 2] = 1400.0
            lv_w[0, 2] = 0.0
            lv_w[3, 2] = 0.95
            grav[0] = torch.tensor([0.0, 0.0, -1.0])
            av_b[:] = 0.0
            rf_env.common_step_counter = 6
            c_land = rf_term(rf_env, lcfg, wcfg)
            self.assertAlmostEqual(float(c_land[0]), 0.0, places=5)  # soft compliant landing = 0.0!
            self.assertGreater(float(c_land[3]), 4.0)  # hard 1400 N slam + 0.95 m/s bounce heavily penalized!
            self.assertAlmostEqual(float(c_land[4]), 0.0, places=6)
            self.assertAlmostEqual(float(c_land[5]), 0.0, places=6)

            # Verify C1 Huber landing impact stays UNSATURATED with live gradient 1400 N < 4000 N < 7000 N!
            lv_w[3, 2] = 0.0
            forces[3, :, 2] = 1400.0; rf_env.common_step_counter = 7; c_1400 = float(rf_term(rf_env, lcfg, wcfg)[3])
            forces[3, :, 2] = 4000.0; rf_env.common_step_counter = 8; c_4000 = float(rf_term(rf_env, lcfg, wcfg)[3])
            forces[3, :, 2] = 7000.0; rf_env.common_step_counter = 9; c_7000 = float(rf_term(rf_env, lcfg, wcfg)[3])
            self.assertLess(c_1400, c_4000)
            self.assertLess(c_4000, c_7000)
            self.assertLess(c_7000, 160.0)

            # Verify v0.0.17a active landing knee-flex cushion: rigid straight knees (1.90 rad) pay MORE than
            # compliant bent knees (1.30 rad) at the exact same impact force!
            forces[3, :, 2] = 1400.0
            q_pos[3, [2, 5, 8, 11]] = torch.tensor([1.30, -1.30, -1.30, 1.30])
            rf_env.common_step_counter = 10; c_flex = float(rf_term(rf_env, lcfg, wcfg)[3])
            q_pos[3, [2, 5, 8, 11]] = torch.tensor([1.90, -1.90, -1.90, 1.90])
            rf_env.common_step_counter = 11; c_stiff = float(rf_term(rf_env, lcfg, wcfg)[3])
            self.assertGreater(c_stiff, c_flex + 0.8)
            q_pos[3, [2, 5, 8, 11]] = torch.tensor([1.20, -1.20, -1.20, 1.20])

            # Verify v0.0.17b/18d single-axle chasm-gap anti-plunge guard: on env 1 (ramp/gap, vx=2.0), when front
            # axle loses contact while rear axle stays grounded, extending front calves downward (2.25 rad)
            # pays strong anti-plunge penalty while tucking up (1.48 rad <= 1.52) pays 0.0!
            q_def[1, [2, 5, 8, 11]] = torch.tensor([1.96, -1.96, -1.96, 1.96])
            forces[1, :2, 2] = 0.0; forces[1, 2:, 2] = 200.0
            lv_w[1, 2] = 0.0
            q_pos[1, [2, 5]] = torch.tensor([1.48, -1.48])
            rf_env.common_step_counter = 12; c_tuck = float(rf_term(rf_env, lcfg, wcfg)[1])
            q_pos[1, [2, 5]] = torch.tensor([2.25, -2.25])
            rf_env.common_step_counter = 13; c_plunge = float(rf_term(rf_env, lcfg, wcfg)[1])
            self.assertAlmostEqual(c_tuck, 0.0, places=5)
            self.assertGreater(c_plunge, 5.0)
            forces[1, :, 2] = 120.0; lv_w[1, 2] = 1.35; q_pos[1, [2, 5]] = torch.tensor([1.20, -1.20])

            # Verify v0.0.17a asymmetric_joint_power relaxes to 0.10x during drop landing (env 3 vs env 5)
            rf_env.scene["robot"].data.applied_torque = NS(torch=torch.full((n, 12), 80.0))
            rf_env.scene["robot"].data.joint_vel = NS(torch=torch.full((n, 12), -2.5))
            p_land = mdp_terms.asymmetric_joint_power(rf_env, lcfg)
            self.assertAlmostEqual(float(p_land[3]), 0.10 * float(p_land[5]), places=4)

            # During in_landing on env 3 (flat drop landing), flat_lin_vel_z_l2, flat_rolling_posture_l1, &
            # knee_collapse (1.20 > 1.00) relax to 0.0, while grounded flat env 5 still pays full knee_collapse!
            fz_land = mdp_terms.flat_lin_vel_z_l2(rf_env, shove_tilt_deg=16.0)
            kc_land = mdp_terms.knee_collapse_guard_l2(rf_env, ccfg, min_calf_rad=1.65)
            pr_land = mdp_terms.flat_rolling_posture_l1(rf_env, lcfg, flat_moving_scale=48.0, stand_still_scale=48.0)
            self.assertAlmostEqual(float(fz_land[3]), 0.0, places=6)
            self.assertAlmostEqual(float(kc_land[3]), 0.0, places=6)
            self.assertAlmostEqual(float(pr_land[3]), 0.0, places=6)
            self.assertGreater(float(kc_land[5]), 0.5)

            # Verify regen_bus_power_barrier_l2 relaxes smoothly during drop landing (env 3 vs grounded env 5)
            rf_env.scene["robot"].data.applied_torque = NS(torch=torch.full((n, 12), 80.0))
            rf_env.scene["robot"].data.joint_vel = NS(torch=torch.full((n, 12), -2.5))  # 12*200W = 2400W regen
            reg_land = mdp_terms.regen_bus_power_barrier_l2(rf_env, lcfg)
            self.assertLess(float(reg_land[3]), float(reg_land[5]) * 0.15)

            # Verify flat_vel_stall_penalty_l2 closes ramp braking/rollback exploit on ramp_jump_drop!
            lv_b[0, 0] = -0.30; lv_b[1, 0] = 2.00  # env 0 stalled/rolling back on ramp, env 1 charging at 2.0
            rf_env.episode_length_buf[:] = 40
            st_ramp = mdp_terms.flat_vel_stall_penalty_l2(rf_env)
            self.assertGreater(float(st_ramp[0]), 0.9)
            self.assertAlmostEqual(float(st_ramp[1]), 0.0, places=6)

        # 3. PureYawTrotRhythm over_freq_penalty: cracks 3.1 Hz shuffle at vy=0.3 while rewarding 1.85 Hz cleanly.
        m_of = 3  # 0: flat 3.12 Hz fast shuffle (dt=0.32s); 1: flat ideal 1.85 Hz (dt=0.54s); 2: stairs (exempt)
        of_cmds = torch.tensor([[0.0, 0.30, 0.0], [0.0, 0.30, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
        of_vels = torch.tensor([[0.0, 0.30, 0.0], [0.0, 0.30, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
        of_angs = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
        of_forces = torch.zeros((m_of, 4, 3), dtype=torch.float32)
        of_forces[:, :, 2] = 120.0
        of_fc = torch.zeros((m_of, 4), dtype=torch.bool)
        of_fc[:, 0] = True; of_fc[:, 3] = True
        of_air = torch.full((m_of, 4), 0.19, dtype=torch.float32)
        of_sensor = NS(
            data=NS(net_normal_forces_w=NS(torch=of_forces), last_air_time=NS(torch=of_air)),
            compute_first_contact=lambda _dt: of_fc,
        )
        class _OFScene(dict):
            sensors = {"contact_forces": of_sensor}
        of_env = NS(
            num_envs=m_of, device="cpu", step_dt=0.02, episode_length_buf=torch.full((m_of,), 40, dtype=torch.long),
            scene=_OFScene(robot=NS(data=NS(
                root_lin_vel_b=NS(torch=of_vels), root_ang_vel_b=NS(torch=of_angs),
                projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * m_of)),
            ))),
            command_manager=NS(get_command=lambda _: of_cmds),
        )
        of_term = mdp_terms.PureYawTrotRhythm(NS(params={}), of_env)
        of_term.sim_time[:] = 2.00
        of_term.last_td_time[0, :] = 2.00 - 0.28  # dt_stride = 0.30 s after +0.02 (3.33 Hz fast shuffle!)
        of_term.last_td_time[1, :] = 2.00 - 0.45  # dt_stride = 0.47 s after +0.02 (~2.13 Hz exact f*!)
        of_term.last_td_time[2, :] = 2.00 - 0.28  # stairs fast step (exempt from flat over-freq penalty)
        of_rcfg = SceneEntityCfg("robot"); of_rcfg.body_ids = [0, 1, 2, 3]
        of_wcfg = SceneEntityCfg("contact_forces"); of_wcfg.body_ids = [0, 1, 2, 3]
        def _of_mask(_e, ts):
            m = torch.zeros(m_of, dtype=torch.bool)
            if "flat" in ts: m = m | torch.tensor([True, True, False])
            if any(t in ts for t in mdp_terms.STAIRS_UP_TERRAINS): m = m | torch.tensor([False, False, True])
            return m
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_of_mask):
            r_of = of_term(of_env, of_rcfg, of_wcfg, lateral_scale=1.0, over_freq_penalty=OMNI_TROT_OVER_FREQ_PENALTY)
        self.assertLess(float(r_of[0]), float(r_of[1]) - 2.0)  # 3.12 Hz strongly penalized vs 1.85 Hz!
        self.assertGreater(float(r_of[1]), 0.0)
        self.assertGreater(float(r_of[2]), 0.0)  # stairs untouched

        # 4. reset_stair_aligned drop-reset & commands.py flat pure-yaw band + ramp_jump_drop high-speed charging.
        from tests.test_commands import fixture as cmd_fixture
        from thunder_lab3.tasks.thunder.commands import TERRAIN_COMMAND_SOURCE
        torch.manual_seed(41)
        cf_y, yenv, _ = cmd_fixture(terrain_names=["flat"] * 256 + ["ramp_jump_drop"] * 256, counter=26000 * 24)
        rjd_idx = list(TERRAIN_COMMAND_SOURCE).index("ramp_jump_drop")
        yenv.scene.terrain.terrain_types = torch.tensor([0] * 256 + [rjd_idx] * 256, dtype=torch.long)
        cf_y.cfg.enable_aggressive_bursts = False
        cf_y.cfg.flat_pure_yaw_band_prob = FLAT_PURE_YAW_BAND_PROB
        yenv.episode_length_buf[:] = 20
        cf_y._resample(torch.arange(512))
        flat_c = cf_y.velocity_command_b[:256]
        pure_y_cnt = int(((flat_c[:, :2].norm(dim=1) < 1e-4) & (flat_c[:, 2].abs() >= 0.34)).sum().item())
        self.assertGreater(pure_y_cnt, 20)
        ramp_c = cf_y.velocity_command_b[256:]
        self.assertGreater(float((ramp_c[:, 0] >= 1.79).float().mean().item()), 0.85)
        self.assertTrue(bool((ramp_c[:, 0] <= 3.01).all()))

        # Verify airborne drop-reset lifts z by [0.22, 0.72], writes world velocity, and arms drop timer.
        n_dr = 16
        pose_buf = torch.zeros((n_dr, 7), dtype=torch.float32)
        pose_buf[:, 2] = 0.456
        pose_buf[:, 3:7] = quat_from_euler_xyz(torch.zeros(n_dr), torch.zeros(n_dr), torch.zeros(n_dr))
        vel_buf = torch.zeros((n_dr, 6), dtype=torch.float32)
        written_vel = []
        class _MockDropRobot:
            def __init__(self):
                self.data = NS(root_pose_w=NS(torch=pose_buf), root_vel_w=NS(torch=vel_buf))
            def write_root_pose_to_sim_index(self, root_pose, env_ids):
                pose_buf[env_ids] = root_pose
            def write_root_velocity_to_sim_index(self, root_velocity, env_ids):
                vel_buf[env_ids] = root_velocity
                written_vel.append(len(env_ids))
        dr_robot = _MockDropRobot()
        class _DRScene(dict):
            env_origins = torch.zeros((n_dr, 3), dtype=torch.float32)
        dr_env = NS(num_envs=n_dr, device="cpu", scene=_DRScene(robot=dr_robot))
        am = {
            "flat": torch.tensor([i < 8 for i in range(n_dr)], dtype=torch.bool),
            "ramp_jump_drop": torch.tensor([i >= 8 for i in range(n_dr)], dtype=torch.bool),
        }
        with patch.object(mdp_terms, "go2_reset_root_state_uniform", lambda *a, **k: None), \
             patch.object(mdp_terms, "get_assigned_terrain_masks", lambda _e: am):
            mdp_terms.reset_stair_aligned(
                dr_env, torch.arange(n_dr), {}, {},
                drop_reset_flat_prob=1.0, drop_reset_ramp_prob=1.0,
            )
        self.assertTrue(bool((pose_buf[:, 2] >= 0.456 + 0.219).all()))
        self.assertTrue(bool((pose_buf[:, 2] <= 0.456 + 0.721).all()))
        self.assertGreater(len(written_vel), 0)
        self.assertGreater(float(vel_buf[:, :2].norm(dim=1).mean().item()), 0.5)
        torch.testing.assert_close(dr_env._thunder_drop_reset_timer, torch.full((n_dr,), 1.20), atol=1e-5, rtol=0)

    def test_v0018a_hip_torque_deadband_scales_for_heavy_cargo_only(self):
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # Env 0: unloaded 49.15 kg -> load_scale = 1.00 (deadband = 10.5 Nm)
        # Env 1: +20 kg heavy cargo 69.15 kg -> load_scale = 1.407 (deadband = 14.77 Nm)
        # Both exert 14.5 Nm hip torque on all 4 hips on straight flat cruise.
        mass = torch.zeros((2, 17), dtype=torch.float32)
        mass[0, 0] = 49.152119
        mass[1, 0] = 69.152119
        tau = torch.full((2, 16), 14.5, dtype=torch.float32)
        cmd = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32)
        robot = NS(data=NS(applied_torque=tau, default_mass=mass))
        env = NS(
            num_envs=2,
            device="cpu",
            scene={"robot": robot},
            command_manager=NS(get_command=lambda _n: cmd),
        )
        hips = SceneEntityCfg("robot")
        hips.joint_ids = [0, 3, 6, 9]
        with patch.object(mdp_terms, "_terrain_type_mask", lambda _e, _t: torch.tensor([True, True])):
            val = mdp_terms.hip_torque_deadband_l2(env, hips)
        # Unloaded env pays 3.20 * 4 * (14.5 - 10.5)^2 = 204.8; heavy 20 kg env pays 0.0 for 14.5 Nm static upright support!
        self.assertAlmostEqual(float(val[0]), 3.20 * 4.0 * 16.0, places=3)
        self.assertAlmostEqual(float(val[1]), 0.0, places=5)
        # At 20 Nm (above 14.77 Nm deadband), heavy cargo still pays positive inward-pinch penalty.
        tau[1] = 20.0
        with patch.object(mdp_terms, "_terrain_type_mask", lambda _e, _t: torch.tensor([True, True])):
            val2 = mdp_terms.hip_torque_deadband_l2(env, hips)
        self.assertGreater(float(val2[1]), 50.0)

    def test_v0018b_oscillation_scree_posture_speed_and_load_landings(self):
        import math
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.commands import TERRAIN_COMMAND_OVERRIDES
        from thunder_lab3.tasks.thunder.config import (
            FLAT_STRAIGHT_DIAG_BALANCE_WEIGHT,
            FRESH_SCREE_POSTURE_SCALE,
            FRESH_SCREE_SYMMETRY_SCALE,
            KNEE_COLLAPSE_SCREE_MIN_CALF_RAD,
            KNEE_COLLAPSE_SCREE_SCALE,
            LEG_ACTION_RATE_FLAT_ONLY_SCALE,
            LEG_TORQUE_RATE_FLAT_ONLY_SCALE,
            SCREE_POSTURE_PITCH_COMP_FRONT,
            SCREE_POSTURE_PITCH_COMP_REAR,
            SCREE_STRAIGHT_COURSE_SCALE,
            STAIR_STALL_SCREE_SCALE,
            STAIR_STALL_SLOPE_UP_SCALE,
            STEEP_SLOPE_SPRAWL_GUARD_WEIGHT,
            WHEEL_SLIP_SCREE_DEADBAND_MPS,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 1. Verify v0.0.18b constants, command ranges, and FreshRewardsCfg wiring.
        self.assertEqual(TERRAIN_COMMAND_OVERRIDES["mountain_scree_slope"]["lin_vel_x"], (0.60, 2.40))
        self.assertEqual(LEG_ACTION_RATE_FLAT_ONLY_SCALE, 2.10)
        self.assertEqual(LEG_TORQUE_RATE_FLAT_ONLY_SCALE, 2.40)
        self.assertEqual(WHEEL_SLIP_SCREE_DEADBAND_MPS, 0.65)
        rew = FreshRewardsCfg()
        self.assertIs(rew.flat_straight_diag_balance_l2.func, mdp_terms.flat_straight_diag_balance_l2)
        self.assertEqual(rew.flat_straight_diag_balance_l2.weight, FLAT_STRAIGHT_DIAG_BALANCE_WEIGHT)
        self.assertIs(rew.steep_slope_sprawl_guard_l2.func, mdp_terms.steep_slope_sprawl_guard_l2)
        self.assertEqual(rew.steep_slope_sprawl_guard_l2.weight, STEEP_SLOPE_SPRAWL_GUARD_WEIGHT)
        self.assertEqual(rew.joint_pos_penalty_l1.params["scree_scale"], FRESH_SCREE_POSTURE_SCALE)
        self.assertEqual(rew.joint_pos_penalty_l1.params["scree_pitch_comp_front"], SCREE_POSTURE_PITCH_COMP_FRONT)
        self.assertEqual(rew.joint_pos_penalty_l1.params["scree_pitch_comp_rear"], SCREE_POSTURE_PITCH_COMP_REAR)
        self.assertEqual(rew.smooth_leg_symmetry_l2.params["scree_scale"], FRESH_SCREE_SYMMETRY_SCALE)
        self.assertEqual(rew.knee_collapse_guard_l2.params["scree_min_calf_rad"], KNEE_COLLAPSE_SCREE_MIN_CALF_RAD)
        self.assertEqual(rew.knee_collapse_guard_l2.params["scree_scale"], KNEE_COLLAPSE_SCREE_SCALE)
        self.assertEqual(rew.stair_stall_penalty_l2.params["scree_scale"], STAIR_STALL_SCREE_SCALE)
        self.assertEqual(rew.stair_stall_penalty_l2.params["slope_up_scale"], STAIR_STALL_SLOPE_UP_SCALE)
        self.assertEqual(rew.wheel_slip_l2.params["scree_deadband"], WHEEL_SLIP_SCREE_DEADBAND_MPS)
        self.assertEqual(rew.stair_straight_course_l2.params["scree_scale"], SCREE_STRAIGHT_COURSE_SCALE)

        # 2. flat_straight_diag_balance_l2:
        #    Env 0: balanced straight flat + off-center left-heavy cargo (FL=RL=180 N, FR=RR=120 N -> diag diff = 0!) -> 0.0
        #    Env 1: 3.7 Hz diagonal pumping (FR=RL=200 N, FL=RR=80 N -> diag diff = 240 N + 1.0 L/R act swing) -> strong penalty!
        #    Env 2: diagonal pumping on STAIRS (not local flat) -> 0.0
        #    Env 3: diagonal pumping during lateral strafe (vy=0.6) -> 0.0
        #    Env 4: 3-wheel grounded (1 wheel lifted on flat) -> 0.0
        n = 5
        forces = torch.zeros((n, 4, 3), dtype=torch.float32)
        forces[0, :, 2] = torch.tensor([120.0, 180.0, 120.0, 180.0])  # off-center left shift: (FR+RL)-(FL+RR) = 0!
        forces[1, :, 2] = torch.tensor([200.0, 80.0, 80.0, 200.0])    # diagonal twist: diff = 240 N!
        forces[2, :, 2] = torch.tensor([200.0, 80.0, 80.0, 200.0])
        forces[3, :, 2] = torch.tensor([200.0, 80.0, 80.0, 200.0])
        forces[4, :, 2] = torch.tensor([200.0, 0.0, 80.0, 200.0])     # FL lifted -> n_gnd < 4
        act = torch.zeros((n, 16), dtype=torch.float32)
        act[0, 1] = -0.04; act[0, 4] = +0.08  # tiny 0.04 L/R trim inside 0.10 deadband -> 0.0
        act[1, 1] = +0.80; act[1, 4] = +0.20  # FR+FL = +1.00 (15 deg diagonal swing) -> heavy penalty
        act[2] = act[1]; act[3] = act[1]; act[4] = act[1]
        cmds = torch.tensor([
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.0, 0.6, 0.0],
            [1.0, 0.0, 0.0],
        ], dtype=torch.float32)
        mass = torch.zeros((n, 17), dtype=torch.float32)
        mass[:, 0] = 49.152119
        sensor = NS(data=NS(net_normal_forces_w=NS(torch=forces)))
        class _DBScene(dict):
            sensors = {"contact_forces": sensor}
        db_env = NS(
            num_envs=n, device="cpu",
            episode_length_buf=torch.full((n,), 20, dtype=torch.long),
            scene=_DBScene(robot=NS(data=NS(
                default_mass=mass,
                projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * n)),
                root_lin_vel_b=NS(torch=cmds.clone()),
                root_ang_vel_b=NS(torch=torch.zeros(n, 3)),
            ))),
            command_manager=NS(get_command=lambda _: cmds),
            action_manager=NS(action=act),
        )
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        loc_flat = torch.tensor([True, True, False, True, True])
        with patch.object(mdp_terms, "_locally_flat_ground_mask", return_value=loc_flat):
            db = mdp_terms.flat_straight_diag_balance_l2(db_env, wcfg)
        self.assertAlmostEqual(float(db[0]), 0.0, places=6)
        self.assertGreater(float(db[1]), 4.0)
        self.assertAlmostEqual(float(db[2]), 0.0, places=6)
        self.assertAlmostEqual(float(db[3]), 0.0, places=6)
        self.assertAlmostEqual(float(db[4]), 0.0, places=6)

        # 3. steep_slope_sprawl_guard_l2:
        #    Env 0: athletic uphill lean (+3.3 cm F, -19.3 cm R, 43.7 cm clr) on scree -> 0.0
        #    Env 1: sprawled crouch (+27.5 cm F, -29.5 cm R, 37.0 cm clr) on scree -> strong penalty
        #    Env 2: sprawled on locally flat ground -> 0.0
        #    Env 3: sprawled while actively turning (wz=0.5) on scree -> 0.0
        ns = 4
        bpos = torch.zeros((ns, 12, 3), dtype=torch.float32)
        bpos[:, 0, :] = torch.tensor([+0.25, -0.10, 0.0])
        bpos[:, 1, :] = torch.tensor([+0.25, +0.10, 0.0])
        bpos[:, 2, :] = torch.tensor([-0.25, -0.10, 0.0])
        bpos[:, 3, :] = torch.tensor([-0.25, +0.10, 0.0])
        # Env 0: clean uphill lean
        bpos[0, 8:10, :] = bpos[0, 0:2, :] + torch.tensor([+0.033, 0.0, -0.437])
        bpos[0, 10:12, :] = bpos[0, 2:4, :] + torch.tensor([-0.193, 0.0, -0.437])
        # Envs 1..3: sprawled crouch
        for i in (1, 2, 3):
            bpos[i, 8:10, :] = bpos[i, 0:2, :] + torch.tensor([+0.275, 0.0, -0.370])
            bpos[i, 10:12, :] = bpos[i, 2:4, :] + torch.tensor([-0.295, 0.0, -0.370])
        sc_cmds = torch.tensor([[1.2, 0.0, 0.0], [1.2, 0.0, 0.0], [1.2, 0.0, 0.0], [1.2, 0.0, 0.5]], dtype=torch.float32)
        q_id = quat_from_euler_xyz(torch.zeros(ns), torch.zeros(ns), torch.zeros(ns))
        sp_env = NS(
            num_envs=ns, device="cpu",
            scene={"robot": NS(data=NS(
                body_link_pos_w=NS(torch=bpos),
                root_quat_w=NS(torch=q_id),
                projected_gravity_b=NS(torch=torch.tensor([[-0.47, 0.0, -0.88]] * ns)),
            ))},
            command_manager=NS(get_command=lambda _: sc_cmds),
        )
        sp_cfg = SceneEntityCfg("robot"); sp_cfg.body_ids = list(range(12))
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([True, True, True, True])), \
             patch.object(mdp_terms, "_locally_flat_ground_mask", return_value=torch.tensor([False, False, True, False])):
            sp = mdp_terms.steep_slope_sprawl_guard_l2(sp_env, sp_cfg)
        self.assertAlmostEqual(float(sp[0]), 0.0, places=6)
        self.assertGreater(float(sp[1]), 6.0)
        self.assertAlmostEqual(float(sp[2]), 0.0, places=6)
        self.assertAlmostEqual(float(sp[3]), 0.0, places=6)

        # 4. wheel_slip_l2 widens deadband to 0.65 m/s on mountain_scree_slope while keeping 0.25 m/s on flat,
        #    and stair_stall_penalty_l2 activates uphill progress drive on mountain_scree_slope.
        w_vel = torch.full((2, 4), 15.0, dtype=torch.float32) * torch.tensor([1.0, -1.0, 1.0, -1.0])  # rim = 1.5 m/s
        hub_v = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32)  # slip = 0.50 m/s
        w_f = torch.zeros((2, 4, 3)); w_f[:, :, 2] = 120.0
        ws_sensor = NS(data=NS(net_normal_forces_w=NS(torch=w_f)))
        class _WSScene(dict):
            sensors = {"contact_forces": ws_sensor}
        ws_env = NS(
            num_envs=2, device="cpu",
            episode_length_buf=torch.tensor([40, 40]),
            scene=_WSScene(robot=NS(data=NS(
                joint_vel=NS(torch=w_vel),
                root_lin_vel_b=NS(torch=hub_v),
                projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 2)),
            ))),
            command_manager=NS(get_command=lambda _: torch.tensor([[1.5, 0.0, 0.0], [1.5, 0.0, 0.0]])),
        )
        w_acfg = SceneEntityCfg("robot"); w_acfg.joint_ids = [0, 1, 2, 3]; w_acfg.body_ids = None
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([True, False])):
            sl = mdp_terms.wheel_slip_l2(ws_env, w_acfg, wcfg, deadband=0.25, scree_deadband=0.65)
        self.assertAlmostEqual(float(sl[0]), 0.0, places=6)   # 0.50 <= 0.65 scree deadband -> 0.0
        self.assertGreater(float(sl[1]), 0.2)                  # 0.50 > 0.25 flat deadband -> penalized

        # stair_stall_penalty_l2 on scree crawling at 0.20 m/s vs cmd 1.50 m/s
        ws_env.scene["robot"].data.root_lin_vel_b = NS(torch=torch.tensor([[0.20, 0.0, 0.0], [1.10, 0.0, 0.0]]))
        def _sc_stall_mask(_e, ts):
            if ts == mdp_terms.SCREE_SLOPE_TERRAINS:
                return torch.tensor([True, True])
            return torch.tensor([False, False])
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=_sc_stall_mask):
            st_sc = mdp_terms.stair_stall_penalty_l2(ws_env, scree_scale=0.75, slope_up_scale=0.60)
        self.assertGreater(float(st_sc[0]), 0.45)              # crawling 0.20 vs 1.50 penalized
        self.assertAlmostEqual(float(st_sc[1]), 0.0, places=6) # climbing 1.10 >= 0.72*1.50 = 1.08 -> 0.0

        # 5. stairs_down_soft_descent load-scales impact threshold cleanly for +20 kg without changing 0 kg.
        sd_f = torch.zeros((2, 4, 3)); sd_f[:, :, 2] = 700.0   # >560 N (0 kg) but <788 N (+20 kg)
        sd_mass = torch.zeros((2, 17)); sd_mass[0, 0] = 49.152119; sd_mass[1, 0] = 69.152119
        sd_sensor = NS(data=NS(net_normal_forces_w=NS(torch=sd_f)))
        class _SDScene(dict):
            sensors = {"contact_forces": sd_sensor}
        sd_env = NS(
            num_envs=2, device="cpu",
            scene=_SDScene(robot=NS(data=NS(
                default_mass=sd_mass,
                root_lin_vel_b=NS(torch=torch.zeros(2, 3)),
                root_ang_vel_b=NS(torch=torch.zeros(2, 3)),
                projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 2)),
            ))),
        )
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([True, True])):
            sd_val = mdp_terms.stairs_down_soft_descent(sd_env, wcfg, impact_threshold_n=560.0, impact_scale_n=300.0)
        self.assertGreater(float(sd_val[0]), 0.5)              # 0 kg: 700 N > 560 N penalized
        self.assertAlmostEqual(float(sd_val[1]), 0.0, places=6) # +20 kg: 700 N < 788 N free!

    def test_v0018c_long_standstill_calf_hyperextension_guard_and_tight_diag_balance(self):
        from isaaclab.managers import SceneEntityCfg
        from tests.test_commands import fixture as cmd_fixture
        from thunder_lab3.tasks.thunder.config import (
            FLAT_DIAG_ACTION_DEADBAND,
            FLAT_DIAG_ACTION_WEIGHT,
            FLAT_DIAG_BALANCE_MAX_PENALTY,
            FLAT_DIAG_FORCE_DEADBAND_N,
            FLAT_DIAG_FORCE_SCALE_N,
            FLAT_DIAG_MAX_CALF_RAD,
            FLAT_DIAG_MAX_CALF_WEIGHT,
            FLAT_LONG_STANDSTILL_FRESH_PROB,
            FLAT_LONG_STANDSTILL_MAX_S,
            FLAT_LONG_STANDSTILL_MIN_S,
            FLAT_LONG_STANDSTILL_PROB,
            FLAT_STRAIGHT_DIAG_BALANCE_WEIGHT,
            FLAT_VEL_STALL_PENALTY_WEIGHT,
            STAIR_STALL_SCREE_SCALE,
            STANDSTILL_TO_SPRINT_SNAP_PROB,
        )
        from thunder_lab3.tasks.thunder.env_cfg import CALVES, FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 1. Verify v0.0.18c constants & FreshRewardsCfg wiring.
        self.assertEqual(FLAT_STRAIGHT_DIAG_BALANCE_WEIGHT, -1.60)
        self.assertEqual(FLAT_DIAG_FORCE_DEADBAND_N, 12.0)
        self.assertEqual(FLAT_DIAG_FORCE_SCALE_N, 70.0)
        self.assertEqual(FLAT_DIAG_ACTION_DEADBAND, 0.05)
        self.assertEqual(FLAT_DIAG_ACTION_WEIGHT, 1.80)
        self.assertEqual(FLAT_DIAG_MAX_CALF_RAD, 2.08)
        self.assertEqual(FLAT_DIAG_MAX_CALF_WEIGHT, 1.50)
        self.assertEqual(FLAT_DIAG_BALANCE_MAX_PENALTY, 18.0)
        self.assertEqual(FLAT_LONG_STANDSTILL_PROB, 0.45)
        self.assertEqual(FLAT_LONG_STANDSTILL_FRESH_PROB, 0.08)
        self.assertEqual(FLAT_LONG_STANDSTILL_MIN_S, 6.5)
        self.assertEqual(FLAT_LONG_STANDSTILL_MAX_S, 18.0)
        self.assertEqual(STANDSTILL_TO_SPRINT_SNAP_PROB, 0.45)
        self.assertEqual(FLAT_VEL_STALL_PENALTY_WEIGHT, -2.6)
        self.assertEqual(STAIR_STALL_SCREE_SCALE, 1.70)

        rew = FreshRewardsCfg()
        p_db = rew.flat_straight_diag_balance_l2.params
        self.assertEqual(rew.flat_straight_diag_balance_l2.weight, -1.60)
        self.assertEqual(p_db["asset_cfg"].joint_names, CALVES.joint_names)
        self.assertEqual(p_db["max_calf_rad"], 2.08)
        self.assertEqual(p_db["max_calf_weight"], 1.50)
        self.assertEqual(p_db["force_deadband_n"], 12.0)
        self.assertEqual(p_db["action_deadband"], 0.05)
        self.assertEqual(rew.stair_stall_penalty_l2.params["scree_scale"], 1.70)
        self.assertEqual(rew.flat_vel_stall_penalty_l2.weight, -2.6)

        # 2. v0.0.18f restored 18d load-adaptive upper anchor (0 kg <=2.00, +20 kg <=2.073) & diagonal seed guard:
        n = 5
        forces = torch.zeros((n, 4, 3), dtype=torch.float32)
        forces[0, :, 2] = torch.tensor([172.0, 167.0, 167.0, 172.0])  # diagDiff = 10 N < 16.9 N -> 0
        forces[1, :, 2] = torch.tensor([170.0, 170.0, 170.0, 170.0])  # diagDiff = 0 N
        forces[2, :, 2] = torch.tensor([177.0, 163.5, 163.5, 177.0])  # diagDiff = 27 N > 16.9 N -> penalized!
        forces[3, :, 2] = torch.tensor([170.0, 170.0, 170.0, 170.0])
        forces[4, :, 2] = torch.tensor([170.0, 170.0, 170.0, 170.0])
        q_pos = torch.zeros((n, 4), dtype=torch.float32)
        q_pos[0] = torch.tensor([+2.07, -2.07, -2.07, +2.07])
        q_pos[1] = torch.tensor([+2.18, -2.18, -2.18, +2.18])
        q_pos[2] = torch.tensor([+1.96, -1.96, -1.96, +1.96])
        q_pos[3] = torch.tensor([+2.18, -2.18, -2.18, +2.18])
        q_pos[4] = torch.tensor([+2.18, -2.18, -2.18, +2.18])
        cmds = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.0, 0.6, 0.0],
        ], dtype=torch.float32)
        mass = torch.zeros((n, 17), dtype=torch.float32)
        mass[:, 0] = 69.152119  # +20 kg heavy cargo (load_s = 1.407)
        sensor = NS(data=NS(net_normal_forces_w=NS(torch=forces)))
        class _C18Scene(dict):
            sensors = {"contact_forces": sensor}
        c18_env = NS(
            num_envs=n, device="cpu",
            episode_length_buf=torch.full((n,), 20, dtype=torch.long),
            scene=_C18Scene(robot=NS(
                joint_names=["fr_calf_joint", "fl_calf_joint", "rr_calf_joint", "rl_calf_joint"],
                data=NS(
                    default_mass=mass,
                    joint_pos=NS(torch=q_pos),
                    projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * n)),
                    root_lin_vel_b=NS(torch=cmds.clone()),
                    root_ang_vel_b=NS(torch=torch.zeros(n, 3)),
                ),
            )),
            command_manager=NS(get_command=lambda _: cmds),
            action_manager=NS(action=torch.zeros((n, 16), dtype=torch.float32)),
        )
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        ccfg = SceneEntityCfg("robot"); ccfg.joint_ids = [0, 1, 2, 3]
        loc_flat = torch.tensor([True, True, True, False, True])
        with patch.object(mdp_terms, "_locally_flat_ground_mask", return_value=loc_flat):
            val = mdp_terms.flat_straight_diag_balance_l2(
                c18_env, wcfg, asset_cfg=ccfg,
                max_calf_rad=FLAT_DIAG_MAX_CALF_RAD,
                max_calf_weight=FLAT_DIAG_MAX_CALF_WEIGHT,
            )
        self.assertLess(float(val[0]), 0.001)
        self.assertGreater(float(val[1]), 5.0)
        self.assertGreater(float(val[2]), 0.03)
        self.assertAlmostEqual(float(val[3]), 0.0, places=6)
        self.assertAlmostEqual(float(val[4]), 0.0, places=6)

        # 3. Long standstill hold sampling fires 6.5-10.5 s holds on flat (both fresh & extended) and never on stairs.
        torch.manual_seed(18)
        terrains = ["flat"] * 256 + ["pyramid_stairs_inv"] * 64
        cf_ls, ls_env, _ = cmd_fixture(terrain_names=terrains, counter=26000 * 24)
        cf_ls.cfg.enable_aggressive_bursts = True
        cf_ls.cfg.aggressive_burst_prob = 0.0
        cf_ls.cfg.omni_to_stop_snap_prob = 0.24
        cf_ls.cfg.flat_long_standstill_prob = 0.45
        cf_ls.cfg.flat_long_standstill_fresh_prob = 0.08
        ls_env.episode_length_buf[:] = 40
        cf_ls.velocity_command_b[:] = torch.tensor([0.0, 0.80, 0.0])
        cf_ls.time_left[:] = 2.0
        cf_ls._resample(torch.arange(320))
        flat_zero = torch.linalg.vector_norm(cf_ls.velocity_command_b[:256], dim=1) < 0.05
        flat_long = flat_zero & (cf_ls.time_left[:256] >= 6.5) & (cf_ls.time_left[:256] <= 18.0)
        stair_long = (torch.linalg.vector_norm(cf_ls.velocity_command_b[256:], dim=1) < 0.05) & (
            cf_ls.time_left[256:] >= 6.5
        )
        self.assertGreater(int(flat_long.sum().item()), 20)
        self.assertEqual(int(stair_long.sum().item()), 0)

    def test_v0018d_mountain_standstill_and_slope_unlock(self):
        """v0.0.18d-test: 18s standstill anti-creep/anchor, boulder_log anti-park, gap tuck, slope curriculum."""
        import math
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.commands import (
            AGGRESSIVE_BURST_TERRAINS,
            STAIR_STALL_RELAXED_TERRAINS,
            TERRAIN_COMMAND_OVERRIDES,
        )
        from thunder_lab3.tasks.thunder.config import (
            FLAT_DIAG_STAND_ANCHOR_DEADBAND_RAD,
            FLAT_DIAG_STAND_ANCHOR_LOAD_SLOPE,
            FLAT_DIAG_STAND_CREEP_VEL_WEIGHT,
            FLAT_LONG_STANDSTILL_MAX_S,
            RAMP_GAP_FRONT_PLUNGE_CALF_MARGIN_RAD,
            RAMP_GAP_FRONT_PLUNGE_WEIGHT,
            STAIR_STALL_BOULDER_LOG_SCALE,
            STAIR_STALL_SCREE_SCALE,
            STAIR_STALL_SLOPE_UP_SCALE,
            STATIC_TERRAIN_ENV_MULTIPLIERS,
            WHEEL_SLIP_SCREE_DEADBAND_MPS,
            compute_terrain_level_updates,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg, WHEELS
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 1. Constants & config wiring
        self.assertEqual(FLAT_LONG_STANDSTILL_MAX_S, 18.0)
        self.assertEqual(STAIR_STALL_SCREE_SCALE, 1.70)
        self.assertEqual(STAIR_STALL_SLOPE_UP_SCALE, 1.00)
        self.assertEqual(STAIR_STALL_BOULDER_LOG_SCALE, 1.35)
        self.assertEqual(RAMP_GAP_FRONT_PLUNGE_CALF_MARGIN_RAD, 0.44)
        self.assertEqual(RAMP_GAP_FRONT_PLUNGE_WEIGHT, 45.0)
        self.assertNotIn("hf_pyramid_slope", AGGRESSIVE_BURST_TERRAINS)
        self.assertNotIn("hf_pyramid_slope_inv", AGGRESSIVE_BURST_TERRAINS)
        self.assertIn("hf_pyramid_slope", STAIR_STALL_RELAXED_TERRAINS)
        self.assertEqual(TERRAIN_COMMAND_OVERRIDES["hf_pyramid_slope"]["lin_vel_x"], (-1.2, 2.0))
        self.assertEqual(TERRAIN_COMMAND_OVERRIDES["hf_pyramid_slope_inv"]["lin_vel_x"], (-1.2, 2.0))
        self.assertEqual(TERRAIN_COMMAND_OVERRIDES["hf_pyramid_slope"]["lin_vel_y"], (-0.3, 0.3))
        self.assertGreaterEqual(STATIC_TERRAIN_ENV_MULTIPLIERS["hf_pyramid_slope"], 1.8)
        self.assertGreaterEqual(STATIC_TERRAIN_ENV_MULTIPLIERS["hf_pyramid_slope_inv"], 2.0)
        self.assertGreaterEqual(STATIC_TERRAIN_ENV_MULTIPLIERS["mountain_boulder_log"], 2.2)
        self.assertGreaterEqual(STATIC_TERRAIN_ENV_MULTIPLIERS["mountain_platform_gap"], 2.2)

        rew = FreshRewardsCfg()
        self.assertEqual(rew.flat_straight_diag_balance_l2.params["wheel_asset_cfg"].joint_names, WHEELS.joint_names)
        self.assertEqual(rew.flat_straight_diag_balance_l2.params["stand_anchor_load_slope"], FLAT_DIAG_STAND_ANCHOR_LOAD_SLOPE)
        self.assertEqual(rew.flat_straight_diag_balance_l2.params["stand_anchor_deadband_rad"], FLAT_DIAG_STAND_ANCHOR_DEADBAND_RAD)
        self.assertEqual(rew.flat_straight_diag_balance_l2.params["stand_creep_vel_weight"], FLAT_DIAG_STAND_CREEP_VEL_WEIGHT)
        self.assertEqual(rew.stair_stall_penalty_l2.params["boulder_log_scale"], 1.35)
        self.assertEqual(rew.ramp_flight_control_l2.params["gap_front_plunge_weight"], 45.0)
        self.assertEqual(rew.ramp_flight_control_l2.params["gap_front_plunge_calf_margin_rad"], 0.44)

        # 2. Pure-standstill anti-creep + restored 18d load-adaptive upper anchor (0.0 at 2.07 @ +20kg, penalizes 2.04 @ 0kg)
        n = 3
        forces = torch.full((n, 4, 3), 0.0)
        forces[:, :, 2] = 170.0
        q_pos = torch.tensor([
            [+2.07, -2.07, -2.07, +2.07],  # settled +20 kg (<=2.073)
            [+2.07, -2.07, -2.07, +2.07],  # +20 kg creeping at vx=+0.02, w=1.4
            [+2.04, -2.04, -2.04, +2.04],  # 0 kg past 2.00 rad anchor
        ])
        lv = torch.tensor([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.0, 0.0]])
        jv = torch.tensor([[0.0]*4, [1.4, -1.4, 1.4, -1.4], [0.0]*4])
        mass = torch.zeros((n, 17))
        mass[:2, 0] = 69.152119
        mass[2, 0] = 49.152119
        cmds = torch.zeros((n, 3))
        sensor = NS(data=NS(net_normal_forces_w=NS(torch=forces)))
        class _D18Scene(dict):
            sensors = {"contact_forces": sensor}
        d18_env = NS(
            num_envs=n, device="cpu",
            episode_length_buf=torch.full((n,), 20, dtype=torch.long),
            scene=_D18Scene(robot=NS(
                joint_names=["fr_calf_joint", "fl_calf_joint", "rr_calf_joint", "rl_calf_joint"],
                data=NS(
                    default_mass=mass,
                    joint_pos=NS(torch=q_pos),
                    joint_vel=NS(torch=jv),
                    projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * n)),
                    root_lin_vel_b=NS(torch=lv),
                    root_ang_vel_b=NS(torch=torch.zeros(n, 3)),
                ),
            )),
            command_manager=NS(get_command=lambda _: cmds),
            action_manager=NS(action=torch.zeros((n, 16))),
        )
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        ccfg = SceneEntityCfg("robot"); ccfg.joint_ids = [0, 1, 2, 3]
        wwcfg = SceneEntityCfg("robot"); wwcfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_locally_flat_ground_mask", return_value=torch.ones(n, dtype=torch.bool)):
            v = mdp_terms.flat_straight_diag_balance_l2(
                d18_env, wcfg, asset_cfg=ccfg, wheel_asset_cfg=wwcfg, max_calf_rad=2.08, max_calf_weight=1.50
            )
        self.assertLess(float(v[0]), 0.001)
        self.assertGreater(float(v[1]), 1.0)
        self.assertGreater(float(v[2]), 1.0)

        # 3. Physically impossible stall exemption keeps falls demoting and dry stalls demoting
        up, down = compute_terrain_level_updates(
            maximum_distance=torch.tensor([1.0, 1.0, 1.0]),
            terrain_length=8.0,
            terminated=torch.tensor([False, True, False]),
            projected_move_distance=torch.tensor([0.5, 0.5, 0.5]),
            commanded_move_distance=torch.tensor([5.0, 5.0, 5.0]),
            stall_progress_ratio=0.42,
            stall_exempt_mask=torch.tensor([True, True, False]),
        )
        self.assertEqual(up.tolist(), [False, False, False])
        self.assertEqual(down.tolist(), [False, True, True])

        # 4. Boulder-log anti-park: stair_stall_penalty_l2 fires on mountain_boulder_log when stalled
        bl_env = NS(
            num_envs=2, device="cpu",
            episode_length_buf=torch.tensor([40, 40], dtype=torch.long),
            command_manager=NS(get_command=lambda _: torch.tensor([[0.95, 0.0, 0.0], [0.95, 0.0, 0.0]]), get_term=lambda _: None),
            scene={"robot": NS(data=NS(
                root_lin_vel_b=NS(torch=torch.tensor([[0.0, 0.0, 0.0], [0.85, 0.0, 0.0]])),
                projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])),
            ))},
        )
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda e, names: torch.tensor([True, True]) if "mountain_boulder_log" in names else torch.tensor([False, False])):
            bl_pen = mdp_terms.stair_stall_penalty_l2(bl_env, boulder_log_scale=1.00)
        self.assertAlmostEqual(float(bl_pen[0]), 1.00, places=5)
        self.assertAlmostEqual(float(bl_pen[1]), 0.00, places=5)

        # 5. wheel_slip_l2 gives steep slopes the wider scree_deadband (0.65 m/s)
        class _WScene(dict):
            sensors = {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=torch.full((2, 4, 3), 100.0))))}
        wslip_env = NS(
            num_envs=2, device="cpu",
            scene=_WScene(robot=NS(data=NS(
                joint_vel=NS(torch=torch.full((2, 4), 5.0)),  # rim speed = 0.50 m/s
                root_lin_vel_b=NS(torch=torch.zeros((2, 3))),
            ))),
        )
        wrcfg = SceneEntityCfg("robot"); wrcfg.joint_ids = [0, 1, 2, 3]; wrcfg.body_ids = None
        wccfg = SceneEntityCfg("contact_forces"); wccfg.body_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda e, names: torch.tensor([True, False]) if "hf_pyramid_slope_inv" in names else torch.tensor([False, False])):
            ws = mdp_terms.wheel_slip_l2(wslip_env, wrcfg, wccfg, wheel_radius=0.10, axis_signs=(1.0, 1.0, 1.0, 1.0), deadband=0.25, scree_deadband=WHEEL_SLIP_SCREE_DEADBAND_MPS)
        self.assertAlmostEqual(float(ws[0]), 0.0, places=5)
        self.assertGreater(float(ws[1]), 0.20)

        # 6. _flat_rolling_lock_gate releases on mountain_boulder_log when blocked forward
        bl_gate_env = NS(
            num_envs=2, device="cpu",
            command_manager=NS(get_command=lambda _: torch.tensor([[0.95, 0.0, 0.0], [0.95, 0.0, 0.0]])),
            scene={"robot": NS(data=NS(
                root_lin_vel_b=NS(torch=torch.tensor([[0.0, 0.0, 0.0], [0.85, 0.0, 0.0]])),
                projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])),
            ))},
        )
        with patch.object(mdp_terms, "_locally_flat_ground_mask", return_value=torch.tensor([True, True])), \
             patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda e, names: torch.tensor([True, True]) if names == ("mountain_boulder_log",) else torch.tensor([False, False])), \
             patch.object(mdp_terms, "_airborne_landing_exempt_mask", return_value=(None, None, None)):
            g = mdp_terms._flat_rolling_lock_gate(bl_gate_env, "base_velocity")
        self.assertAlmostEqual(float(g[0]), 0.0, places=6)
        self.assertAlmostEqual(float(g[1]), 1.0, places=6)

        # Verify tan helper sanity
        self.assertAlmostEqual(math.tan(math.radians(35.0)), 0.7002075, places=5)

    def test_v0018f_strict_standstill_4x_damper_and_c2_wheel_lock(self):
        """v0.0.18f: restores 4x standstill leg torque damper & 18d calf anchor, C2-smooth quadratic wheel lock."""
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            FLAT_DIAG_BALANCE_MAX_PENALTY,
            FLAT_DIAG_STAND_ANCHOR_DEADBAND_RAD,
            FLAT_DIAG_STAND_ANCHOR_LOAD_SLOPE,
            FLAT_DIAG_STAND_CALF_BOWL_WEIGHT,
            FLAT_DIAG_STAND_CREEP_VEL_WEIGHT,
            FLAT_DIAG_STAND_WHEEL_ACTION_WEIGHT,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg, WHEELS
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(FLAT_DIAG_STAND_ANCHOR_LOAD_SLOPE, 0.18)
        self.assertEqual(FLAT_DIAG_STAND_ANCHOR_DEADBAND_RAD, 0.040)
        self.assertEqual(FLAT_DIAG_STAND_CALF_BOWL_WEIGHT, 0.0)
        self.assertEqual(FLAT_DIAG_STAND_WHEEL_ACTION_WEIGHT, 0.0)
        self.assertEqual(FLAT_DIAG_STAND_CREEP_VEL_WEIGHT, 1.20)
        self.assertEqual(FLAT_DIAG_BALANCE_MAX_PENALTY, 18.0)

        rew = FreshRewardsCfg()
        p_db = rew.flat_straight_diag_balance_l2.params
        self.assertEqual(p_db["stand_calf_bowl_weight"], 0.0)
        self.assertEqual(p_db["stand_wheel_action_weight"], 0.0)
        self.assertEqual(p_db["stand_creep_vel_weight"], 1.20)
        self.assertEqual(p_db["wheel_asset_cfg"].joint_names, WHEELS.joint_names)

        # 1. terrain_aware_leg_torques_l2 restores 4.0x damper at pure standstill & straight flat cruise;
        #    flat_wheel_torque_fight_l2 stays active at pure standstill.
        n = 2
        cmds = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        l_tau = torch.full((n, 4), 10.0)
        w_tau = torch.tensor([[4.0, 4.0, -4.0, -4.0], [4.0, 4.0, -4.0, -4.0]])
        tq_env = NS(
            num_envs=n, device="cpu",
            episode_length_buf=torch.tensor([100, 100], dtype=torch.long),
            command_manager=NS(get_command=lambda _: cmds, get_term=lambda _: NS(command_age=torch.tensor([5.0, 5.0]))),
            scene={
                "robot_l": NS(data=NS(applied_torque=NS(torch=l_tau), root_lin_vel_b=NS(torch=cmds.clone()))),
                "robot": NS(data=NS(applied_torque=NS(torch=w_tau), root_lin_vel_b=NS(torch=cmds.clone()))),
            },
        )
        lcfg = SceneEntityCfg("robot_l"); lcfg.joint_ids = [0, 1, 2, 3]
        wcfg = SceneEntityCfg("robot"); wcfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_locally_flat_ground_mask", return_value=torch.tensor([True, True])):
            leg_c = mdp_terms.terrain_aware_leg_torques_l2(tq_env, lcfg, flat_straight_scale=4.0)
            wf_c = mdp_terms.flat_wheel_torque_fight_l2(tq_env, wcfg)
        self.assertAlmostEqual(float(leg_c[0]), 1600.0, places=4)
        self.assertAlmostEqual(float(leg_c[1]), 1600.0, places=4)
        self.assertGreater(float(wf_c[0]), 60.0)

        # 2. C2-smooth quadratic wheel action lock (aw/0.10)^2 capped at 3.0 * weight=2.0 -> 6.0,
        #    gated strictly on ||v_xy|| < 0.15 so hard braking keeps full authority.
        #    Env 0: +20 kg at 2.07 (<=2.073), v=0, aw=0     -> 0.0
        #    Env 1: +20 kg at 2.07, v=0, aw=0.05            -> 2.0 * 0.25 = 0.50 (C2 smooth!)
        #    Env 2: +20 kg at 2.07, v=0, aw=0.01            -> 2.0 * 0.01 = 0.02 (gentle near 0!)
        #    Env 3: +20 kg at 2.07, v=0, aw=0.50            -> capped at 6.0 (never saturates 18.0!)
        #    Env 4: +20 kg at 2.07, v=1.0, aw=-1.0          -> 0.0 during braking!
        m = 5
        forces = torch.full((m, 4, 3), 0.0)
        forces[:, :, 2] = 170.0
        q_pos = torch.tensor([[+2.07, -2.07, -2.07, +2.07]] * m)
        lv = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ])
        act = torch.zeros((m, 16))
        act[1, 12:16] = 0.05
        act[2, 12:16] = 0.01
        act[3, 12:16] = 0.50
        act[4, 12:16] = -1.00
        mass = torch.zeros((m, 17))
        mass[:, 0] = 69.152119
        cmds5 = torch.zeros((m, 3))
        class _F18Scene(dict):
            sensors = {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=forces)))}
        f18_env = NS(
            num_envs=m, device="cpu",
            episode_length_buf=torch.full((m,), 20, dtype=torch.long),
            scene=_F18Scene(robot=NS(
                joint_names=["fr_calf_joint", "fl_calf_joint", "rr_calf_joint", "rl_calf_joint"],
                data=NS(
                    default_mass=mass,
                    joint_pos=NS(torch=q_pos),
                    joint_vel=NS(torch=torch.zeros((m, 4))),
                    projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * m)),
                    root_lin_vel_b=NS(torch=lv),
                    root_ang_vel_b=NS(torch=torch.zeros(m, 3)),
                ),
            )),
            command_manager=NS(get_command=lambda _: cmds5),
            action_manager=NS(action=act),
        )
        fc = SceneEntityCfg("contact_forces"); fc.body_ids = [0, 1, 2, 3]
        cc = SceneEntityCfg("robot"); cc.joint_ids = [0, 1, 2, 3]
        wc = SceneEntityCfg("robot"); wc.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_locally_flat_ground_mask", return_value=torch.ones(m, dtype=torch.bool)):
            res = mdp_terms.flat_straight_diag_balance_l2(
                f18_env, fc, asset_cfg=cc, wheel_asset_cfg=wc,
                max_calf_rad=2.08, max_calf_weight=1.50,
                stand_wheel_action_weight=2.00, stand_creep_vel_weight=1.50,
            )
        self.assertAlmostEqual(float(res[0]), 0.0, places=6)
        self.assertAlmostEqual(float(res[1]), 0.50, places=4)
        self.assertAlmostEqual(float(res[2]), 0.02, places=4)
        self.assertAlmostEqual(float(res[3]), 6.00, places=4)
        self.assertAlmostEqual(float(res[4]), 0.0, places=6)

    def test_v0018g_scree_boulder_log_and_zero_wheel_lock(self):
        """v0.0.18g: disables aw lock (18d zero-osc), boosts scree/log drive, sharpens curvilinear logs & cobbles."""
        from thunder_lab3.tasks.thunder.config import (
            FLAT_DIAG_STAND_CREEP_VEL_WEIGHT,
            FLAT_DIAG_STAND_WHEEL_ACTION_WEIGHT,
            FRESH_TERRAIN_COL_COUNTS,
            SCREE_POSTURE_PITCH_COMP_FRONT,
            SCREE_POSTURE_PITCH_COMP_REAR,
            STAIR_STALL_BOULDER_LOG_SCALE,
            STAIR_STALL_SCREE_SCALE,
            STATIC_TERRAIN_ENV_MULTIPLIERS,
            VERSION,
        )
        from thunder_lab3.tasks.thunder.terrain_builders import (
            build_mountain_boulder_log_mesh,
            build_mountain_scree_slope_mesh,
        )

        self.assertEqual(VERSION, "0.0.18p")
        self.assertEqual(FLAT_DIAG_STAND_WHEEL_ACTION_WEIGHT, 0.0)
        self.assertEqual(FLAT_DIAG_STAND_CREEP_VEL_WEIGHT, 1.20)
        self.assertEqual(STAIR_STALL_SCREE_SCALE, 1.70)
        self.assertEqual(STAIR_STALL_BOULDER_LOG_SCALE, 1.35)
        self.assertEqual(SCREE_POSTURE_PITCH_COMP_FRONT, 0.55)
        self.assertEqual(SCREE_POSTURE_PITCH_COMP_REAR, 0.60)
        total_w = sum(FRESH_TERRAIN_COL_COUNTS[k] * STATIC_TERRAIN_ENV_MULTIPLIERS[k] for k in FRESH_TERRAIN_COL_COUNTS)
        flat_share = FRESH_TERRAIN_COL_COUNTS["flat"] * STATIC_TERRAIN_ENV_MULTIPLIERS["flat"] / total_w
        self.assertGreaterEqual(flat_share, 0.20)

        for lvl in range(10):
            d = lvl / 9.0
            ml, ol = build_mountain_boulder_log_mesh((8.0, 8.0), d)
            self.assertTrue(ml.is_watertight and ml.is_volume and float(ml.volume) > 0.0)
            self.assertAlmostEqual(float(ol[1]), 4.0, places=9)
            ms, os_ = build_mountain_scree_slope_mesh((8.0, 8.0), d)
            self.assertTrue(ms.is_watertight and ms.is_volume and float(ms.volume) > 0.0)
            self.assertAlmostEqual(float(os_[1]), 4.0, places=9)

        # At L9 (d=1.0), verify steep circular skewed log faces (|nx/nz| > 1.5 on top log faces) and
        # guaranteed post-log boulder bump right behind Log 1 (x_tile ~ 3.15 + [0.34..0.72] = [3.49..3.87]).
        import numpy as np
        ml9, _ = build_mountain_boulder_log_mesh((8.0, 8.0), 1.0)
        self.assertLess(len(ml9.faces), 2100)
        log1_faces = (
            (ml9.triangles_center[:, 0] > 2.85) & (ml9.triangles_center[:, 0] < 3.45)
            & (np.abs(ml9.triangles_center[:, 1] - 4.0) < 1.5)
            & (ml9.face_normals[:, 2] > 0.05)
        )
        self.assertTrue(bool(log1_faces.any()))
        max_slope = float(np.max(np.abs(ml9.face_normals[log1_faces, 0]) / ml9.face_normals[log1_faces, 2]))
        self.assertGreater(max_slope, 1.5)
        post_log_v = (
            (ml9.vertices[:, 0] >= 3.45) & (ml9.vertices[:, 0] <= 3.92)
            & (np.abs(ml9.vertices[:, 1] - 4.0) <= 0.85)
        )
        self.assertGreater(float(np.max(ml9.vertices[post_log_v, 2])), 0.05)

        # At L9, scree slope has discrete protruding cobbles >= 2.5 cm above the planar 32-deg ramp.
        ms9, _ = build_mountain_scree_slope_mesh((8.0, 8.0), 1.0)
        self.assertLessEqual(len(ms9.faces), 1650)
        import math
        run, slope_h = 4.40, 4.40 * math.tan(math.radians(32.0))
        vx, vy, vz = ms9.vertices[:, 0] - 4.0, ms9.vertices[:, 1] - 4.0, ms9.vertices[:, 2]
        ramp_top = (vx > -1.75) & (vx < 2.15) & (np.abs(vy) < 1.80) & (vz > ms9.bounds[0, 2] + 0.05)
        z_plane = -slope_h * (1.0 - (vx[ramp_top] - (-2.00)) / run)
        self.assertGreater(float(np.max(vz[ramp_top] - z_plane)), 0.025)

    def test_v0018h_stand_wheel_torque_dc_and_downhill_calf_regen(self):
        """v0.0.18h: torque-level standstill fight+DC drift fix (keeps kd damping) & tighter downhill single-calf regen."""
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            FLAT_DIAG_STAND_WHEEL_ACTION_WEIGHT,
            FLAT_WHEEL_TORQUE_STAND_FIGHT_SCALE,
            FLAT_WHEEL_TORQUE_STAND_MEAN_SCALE,
            REGEN_OVP_BUS_THRESHOLD_W,
            REGEN_STAIRS_DOWN_BUS_THRESHOLD_W,
            REGEN_STAIRS_DOWN_JOINT_THRESHOLD_W,
            REGEN_STAIRS_DOWN_TRANSIENT_SCALE,
            STAIR_SHOVE_DOWN_PROB,
            STAIRS_DOWN_LEG_VEL_SCALE_RAD_S,
            STAIRS_DOWN_MAX_LEG_VEL_RAD_S,
            VERSION,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(VERSION, "0.0.18p")
        self.assertEqual(FLAT_DIAG_STAND_WHEEL_ACTION_WEIGHT, 0.0)
        self.assertEqual(FLAT_WHEEL_TORQUE_STAND_FIGHT_SCALE, 15.0)
        self.assertEqual(FLAT_WHEEL_TORQUE_STAND_MEAN_SCALE, 12.0)
        self.assertEqual(REGEN_STAIRS_DOWN_BUS_THRESHOLD_W, 225.0)
        self.assertEqual(REGEN_STAIRS_DOWN_JOINT_THRESHOLD_W, 70.0)
        self.assertEqual(REGEN_STAIRS_DOWN_TRANSIENT_SCALE, 1.55)
        self.assertEqual(REGEN_OVP_BUS_THRESHOLD_W, 440.0)
        self.assertEqual(STAIRS_DOWN_MAX_LEG_VEL_RAD_S, 5.2)
        self.assertEqual(STAIRS_DOWN_LEG_VEL_SCALE_RAD_S, 2.5)
        self.assertEqual(STAIR_SHOVE_DOWN_PROB, 0.50)

        rew = FreshRewardsCfg()
        wf_p = rew.flat_wheel_torque_fight_l2.params
        self.assertEqual(wf_p["stand_fight_scale"], 15.0)
        self.assertEqual(wf_p["stand_mean_torque_scale"], 12.0)

        # Env 0: settled stand, exact v0018f_m251 opposing front/rear couple -> tau_fwd=[-0.15,-0.70,+0.59,+0.33]
        # Env 1: settled stand, pure equal DC creep -> tau_fwd=[+0.5,+0.5,+0.5,+0.5]
        # Env 2: moving cruise, pure equal drive -> tau_fwd=[+2,+2,+2,+2] -> 0.0
        # Env 3: braking transient (||v_xy||=0.80 >= 0.15) -> tau_fwd=[+0.5,+0.5,+0.5,+0.5] -> 0.0 (unamplified var=0)
        # Note axis_signs=(1,-1,1,-1) converts applied_torque -> tau_fwd.
        tau_w = torch.tensor([
            [-0.15, +0.70, +0.59, -0.33],
            [+0.50, -0.50, +0.50, -0.50],
            [+2.00, -2.00, +2.00, -2.00],
            [+0.50, -0.50, +0.50, -0.50],
        ])
        cmds = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])
        vel = torch.tensor([
            [0.02, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [2.00, 0.0, 0.0],
            [0.80, 0.0, 0.0],
        ])
        w_env = NS(
            num_envs=4,
            device="cpu",
            scene={"robot": NS(data=NS(applied_torque=NS(torch=tau_w), root_lin_vel_b=NS(torch=vel)))},
            command_manager=NS(
                get_command=lambda _: cmds,
                get_term=lambda _: NS(transient_timer=torch.zeros(4)),
            ),
        )
        wcfg = SceneEntityCfg("robot")
        wcfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([True, True, True, True])):
            wf = mdp_terms.flat_wheel_torque_fight_l2(w_env, wcfg, stand_mean_huber_scale=0.0)
        self.assertGreater(float(wf[0]), 14.0)
        self.assertAlmostEqual(float(wf[1]), 12.0, places=4)
        self.assertAlmostEqual(float(wf[2]), 0.0, places=6)
        self.assertAlmostEqual(float(wf[3]), 0.0, places=6)

    def test_v0018i_pure_standstill_anchor_huber_and_level_lock(self):
        """v0.0.18i: C-inf Huber DC torque pull, 3x standstill level lock, and world-frame FlatStandAnchorDrift."""
        import math
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.config import (
            FLAT_DIAG_STAND_WHEEL_ACTION_WEIGHT,
            FLAT_ORIENTATION_STAND_LEVEL_SCALE,
            FLAT_STAND_ANCHOR_DRIFT_WEIGHT,
            FLAT_STAND_ANCHOR_SETTLE_S,
            FLAT_WHEEL_TORQUE_STAND_MEAN_EPS_NM,
            FLAT_WHEEL_TORQUE_STAND_MEAN_HUBER_SCALE,
            VERSION,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(VERSION, "0.0.18p")
        self.assertEqual(FLAT_DIAG_STAND_WHEEL_ACTION_WEIGHT, 0.0)
        self.assertEqual(FLAT_WHEEL_TORQUE_STAND_MEAN_HUBER_SCALE, 20.0)
        self.assertEqual(FLAT_WHEEL_TORQUE_STAND_MEAN_EPS_NM, 0.025)
        self.assertEqual(FLAT_ORIENTATION_STAND_LEVEL_SCALE, 2.0)
        self.assertEqual(FLAT_STAND_ANCHOR_DRIFT_WEIGHT, -3.0)

        rew = FreshRewardsCfg()
        self.assertEqual(rew.flat_orientation_l2.params["stand_level_scale"], 2.0)
        self.assertEqual(rew.flat_wheel_torque_fight_l2.params["stand_mean_huber_scale"], 20.0)
        self.assertIs(rew.flat_stand_anchor_drift.func, mdp_terms.FlatStandAnchorDrift)

        # 1. Pseudo-Huber DC residual boost on tiny +0.0125 Nm/wheel (+0.05 Nm total) at settled standstill.
        tau_w = torch.tensor([
            [+0.0125, -0.0125, +0.0125, -0.0125],  # env 0: pure tiny +0.0125 Nm DC residual
            [0.0, 0.0, 0.0, 0.0],                   # env 1: exact zero -> 0.0
            [+0.0125, -0.0125, +0.0125, -0.0125],  # env 2: moving cruise -> 0.0
        ])
        cmds_w = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
        vels_w = torch.tensor([[0.01, 0.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
        w_env = NS(
            num_envs=3, device="cpu",
            scene={"robot": NS(data=NS(applied_torque=NS(torch=tau_w), root_lin_vel_b=NS(torch=vels_w)))},
            command_manager=NS(get_command=lambda _: cmds_w, get_term=lambda _: NS(transient_timer=torch.zeros(3))),
        )
        wcfg = SceneEntityCfg("robot"); wcfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([True, True, True])):
            wf = mdp_terms.flat_wheel_torque_fight_l2(w_env, wcfg)
        self.assertGreater(float(wf[0]), 0.20)  # ~0.24 vs 0.0075 quadratic-only
        self.assertAlmostEqual(float(wf[1]), 0.0, places=6)
        self.assertAlmostEqual(float(wf[2]), 0.0, places=6)

        # 2. flat_orientation_l2 3x standstill levelness lock (4 deg stand == 3x 4 deg move; 20 deg shove unscaled).
        p4, p20 = math.radians(4.0), math.radians(20.0)
        grav = torch.tensor([
            [math.sin(p4), 0.0, -math.cos(p4)],
            [math.sin(p4), 0.0, -math.cos(p4)],
            [math.sin(p20), 0.0, -math.cos(p20)],
        ])
        fo_env = NS(
            num_envs=3, device="cpu",
            scene={"robot": NS(data=NS(projected_gravity_b=NS(torch=grav), root_lin_vel_b=NS(torch=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))))},
            command_manager=NS(get_command=lambda _: torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])),
        )
        with patch.object(mdp_terms, "_locally_flat_ground_mask", return_value=torch.ones(3, dtype=torch.bool)), \
             patch.object(mdp_terms, "_airborne_landing_exempt_mask", return_value=(None, None, None)):
            fo = mdp_terms.flat_orientation_l2(fo_env, l1_scale=0.15, deadband_rad=0.009, shove_tilt_deg=16.0, stand_level_scale=3.0)
            fo_base = mdp_terms.flat_orientation_l2(fo_env, l1_scale=0.15, deadband_rad=0.009, shove_tilt_deg=16.0, stand_level_scale=1.0)
        torch.testing.assert_close(fo[0], fo_base[0] * 3.0, atol=1e-5, rtol=0)
        torch.testing.assert_close(fo[1], fo_base[1], atol=1e-5, rtol=0)
        torch.testing.assert_close(fo[2], fo_base[2], atol=1e-5, rtol=0)

        # 3. FlatStandAnchorDrift latches after settle_s=0.50 s (25 steps @ 0.02 s), penalizes drift, resets on cmd/shove/non-flat.
        n = 4
        pos = torch.zeros(n, 3)
        yaw_t = torch.zeros(n)
        lv = torch.zeros(n, 3)
        av = torch.zeros(n, 3)
        cmds = torch.zeros(n, 3)
        g_ok = torch.tensor([[0.0, 0.0, -1.0]] * n)
        ep = torch.full((n,), 50, dtype=torch.long)
        on_flat = torch.tensor([True, True, True, False])
        a_env = NS(
            num_envs=n, device="cpu", step_dt=0.02, episode_length_buf=ep,
            scene={"robot": NS(data=NS(
                root_pos_w=NS(torch=pos),
                root_quat_w=NS(torch=quat_from_euler_xyz(torch.zeros(n), torch.zeros(n), yaw_t)),
                root_lin_vel_b=NS(torch=lv),
                root_ang_vel_b=NS(torch=av),
                projected_gravity_b=NS(torch=g_ok),
            ))},
            command_manager=NS(get_command=lambda _: cmds),
        )
        term = mdp_terms.FlatStandAnchorDrift(cfg=NS(), env=a_env)
        with patch.object(mdp_terms, "_locally_flat_ground_mask", return_value=on_flat):
            for _ in range(int(round(FLAT_STAND_ANCHOR_SETTLE_S / 0.02))):
                out0 = term(a_env)
        torch.testing.assert_close(out0, torch.zeros(n), atol=1e-6, rtol=0)
        self.assertTrue(bool(term.anchored[:3].all()))
        self.assertFalse(bool(term.anchored[3]))

        # Drift env 0 by 0.10 m + 0.08 rad yaw; send nonzero cmd on env 1; shove env 2 (v=0.30 m/s)
        pos[0, 0] = 0.10
        yaw_t[0] = 0.08
        cmds[1, 0] = 0.50
        lv[2, 0] = 0.30
        a_env.scene["robot"].data.root_quat_w = NS(torch=quat_from_euler_xyz(torch.zeros(n), torch.zeros(n), yaw_t))
        with patch.object(mdp_terms, "_locally_flat_ground_mask", return_value=on_flat):
            out1 = term(a_env)
        self.assertGreater(float(out1[0]), 0.80)
        torch.testing.assert_close(out1[1:], torch.zeros(3), atol=1e-6, rtol=0)
        self.assertFalse(bool(term.anchored[1]))
        self.assertFalse(bool(term.anchored[2]))

    def test_v0018j_arc_turn_band_pure_yaw_splay_wall_and_33deg_release(self):
        """v0.0.18j: 20% bidirectional arc-turn band, flat pure-yaw anti-splay soft wall, 33 deg regen release, 4x levelness."""
        import math
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            FLAT_ARC_TURN_PROB,
            FLAT_HIGH_SPEED_STRAIGHT_PROB,
            FLAT_LONG_STANDSTILL_FRESH_PROB,
            FLAT_LOW_SPEED_BAND_PROB,
            FLAT_OMNI_STRAFE_PROB,
            FLAT_ORIENTATION_STAND_LEVEL_SCALE,
            FLAT_PURE_YAW_BAND_PROB,
            FLAT_PURE_YAW_HIP_OUTWARD_MARGIN_RAD,
            FLAT_PURE_YAW_HIP_OUTWARD_SCALE,
            REGEN_STAIRS_DOWN_BUS_THRESHOLD_W,
            REGEN_STAIRS_DOWN_JOINT_THRESHOLD_W,
            REGEN_STAIRS_DOWN_TRANSIENT_SCALE,
            STAIRS_DOWN_EMERGENCY_PITCH_DEG,
            STAIRS_DOWN_LEG_VEL_SCALE_RAD_S,
            STAIRS_DOWN_MAX_LEG_VEL_RAD_S,
            VERSION,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms
        from tests.test_commands import fixture as cmd_fixture

        self.assertEqual(VERSION, "0.0.18p")
        self.assertEqual(FLAT_LOW_SPEED_BAND_PROB, 0.12)
        self.assertEqual(FLAT_OMNI_STRAFE_PROB, 0.16)
        self.assertEqual(FLAT_PURE_YAW_BAND_PROB, 0.14)
        self.assertEqual(FLAT_HIGH_SPEED_STRAIGHT_PROB, 0.14)
        self.assertEqual(FLAT_ARC_TURN_PROB, 0.32)
        self.assertEqual(FLAT_LONG_STANDSTILL_FRESH_PROB, 0.08)
        self.assertAlmostEqual(
            FLAT_LOW_SPEED_BAND_PROB
            + FLAT_OMNI_STRAFE_PROB
            + FLAT_PURE_YAW_BAND_PROB
            + FLAT_HIGH_SPEED_STRAIGHT_PROB
            + FLAT_ARC_TURN_PROB
            + FLAT_LONG_STANDSTILL_FRESH_PROB,
            0.96,
            places=6,
        )
        self.assertEqual(FLAT_PURE_YAW_HIP_OUTWARD_SCALE, 1.00)
        self.assertEqual(FLAT_PURE_YAW_HIP_OUTWARD_MARGIN_RAD, 0.060)
        self.assertEqual(STAIRS_DOWN_EMERGENCY_PITCH_DEG, 33.0)
        self.assertEqual(REGEN_STAIRS_DOWN_BUS_THRESHOLD_W, 225.0)
        self.assertEqual(REGEN_STAIRS_DOWN_JOINT_THRESHOLD_W, 70.0)
        self.assertEqual(REGEN_STAIRS_DOWN_TRANSIENT_SCALE, 1.55)
        self.assertEqual(STAIRS_DOWN_MAX_LEG_VEL_RAD_S, 5.2)
        self.assertEqual(STAIRS_DOWN_LEG_VEL_SCALE_RAD_S, 2.5)
        self.assertEqual(FLAT_ORIENTATION_STAND_LEVEL_SCALE, 2.0)

        rew = FreshRewardsCfg()
        hp_p = rew.hip_pos_penalty_l1.params
        self.assertEqual(hp_p["flat_pure_yaw_outward_scale"], 1.00)
        self.assertEqual(hp_p["flat_pure_yaw_outward_margin_rad"], 0.060)
        rb_p = rew.regen_bus_power_barrier_l2.params
        self.assertEqual(rb_p["emergency_pitch_deg"], 33.0)
        self.assertEqual(rew.flat_orientation_l2.params["stand_level_scale"], 2.0)

        # 1. Arc-turn command sampler produces bidirectional (vx, 0, +-wz) commands cleanly.
        torch.manual_seed(18)
        cf, fenv, _ = cmd_fixture(terrain_names=["flat"] * 256, counter=26000 * 24)
        cf.cfg.enable_aggressive_bursts = False
        cf.cfg.flat_low_speed_band_prob = 0.0
        cf.cfg.flat_omni_strafe_prob = 0.0
        cf.cfg.flat_pure_yaw_band_prob = 0.0
        cf.cfg.flat_high_speed_straight_prob = 0.0
        cf.cfg.flat_arc_turn_prob = 1.0
        cf.cfg.flat_long_standstill_fresh_prob = 0.0
        fenv.episode_length_buf[:] = 40
        cf.velocity_command_b[:, 0] = 1.0
        cf.velocity_command_b[:, 1:] = 0.0
        cf._resample(torch.arange(256))
        c_arc = cf.velocity_command_b
        moving = torch.linalg.vector_norm(c_arc[:, :2], dim=1) > 0.10
        self.assertGreater(int(moving.sum()), 120)
        self.assertTrue(bool((c_arc[moving, 0].abs() >= 0.25).all()))
        torch.testing.assert_close(c_arc[moving, 1], torch.zeros(int(moving.sum())), atol=1e-6, rtol=0)
        self.assertTrue(bool((c_arc[moving, 2].abs() >= 0.20).all()))
        self.assertGreater(int((moving & (c_arc[:, 2].abs() < 0.70)).sum()), 30)
        self.assertGreater(int((moving & (c_arc[:, 2] > 0.0)).sum()), 30)
        self.assertGreater(int((moving & (c_arc[:, 2] < 0.0)).sum()), 30)

        # 2. hip_deviation_l1 penalizes flat pure-yaw splay (q_in=-0.10), leaves <=margin (q_in=+0.08),
        #    stairs pure yaw, and flat lateral strafing untouched.
        # inward_signs = (-1, +1, +1, -1) -> q_in = -0.10 => q = (+0.10, -0.10, -0.10, +0.10)
        q_splay = torch.tensor([+0.10, -0.10, -0.10, +0.10])
        q_tuck = torch.tensor([-0.08, +0.08, +0.08, -0.08])
        q_all = torch.stack([q_splay, q_tuck, q_splay, q_splay])
        cmds_h = torch.tensor([
            [0.0, 0.0, 1.2],   # env 0: flat pure yaw, splayed -> extra penalty
            [0.0, 0.0, 1.2],   # env 1: flat pure yaw, tucked -> 0 extra
            [0.0, 0.0, 1.2],   # env 2: stairs pure yaw, splayed -> 0 extra
            [0.0, 0.6, 0.0],   # env 3: flat lateral strafe, splayed -> 0 extra
        ])
        vels_h = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.6, 0.0],
        ])
        h_env = NS(
            num_envs=4,
            device="cpu",
            scene={"robot": NS(
                joint_names=["fr_hip_joint", "fl_hip_joint", "rr_hip_joint", "rl_hip_joint"],
                data=NS(
                    joint_pos=NS(torch=q_all),
                    default_joint_pos=NS(torch=torch.zeros_like(q_all)),
                    root_lin_vel_b=NS(torch=vels_h),
                    root_ang_vel_b=NS(torch=torch.tensor([[0.0, 0.0, 1.2], [0.0, 0.0, 1.2], [0.0, 0.0, 1.2], [0.0, 0.0, 0.0]])),
                ),
            )},
            command_manager=NS(get_command=lambda _: cmds_h),
        )
        hcfg = SceneEntityCfg("robot"); hcfg.joint_ids = [0, 1, 2, 3]
        loc_flat = torch.tensor([True, True, False, True])
        common_kw = dict(
            tuck_target_rad=0.11,
            deadband_rad=0.010,
            lateral_std=0.35,
            straight_scale=2.5,
            flat_move_outward_l1_extra=3.5,
            flat_move_outward_l2_extra=30.0,
            flat_move_min_speed_mps=0.0,
            flat_move_outward_margin_rad=0.105,
            flat_move_front_outward_scale=1.42,
            flat_move_rear_outward_scale=1.38,
        )
        with patch.object(mdp_terms, "_locally_flat_ground_mask", return_value=loc_flat), \
             patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([False, False, True, False])):
            h_new = mdp_terms.hip_deviation_l1(
                h_env, hcfg,
                flat_pure_yaw_outward_scale=0.60,
                flat_pure_yaw_outward_margin_rad=0.055,
                **common_kw,
            )
            h_old = mdp_terms.hip_deviation_l1(
                h_env, hcfg,
                flat_pure_yaw_outward_scale=0.0,
                flat_pure_yaw_outward_margin_rad=0.0,
                **common_kw,
            )
        self.assertGreater(float(h_new[0] - h_old[0]), 2.5)
        torch.testing.assert_close(h_new[1:], h_old[1:], atol=1e-6, rtol=0)

        # 3. regen_bus_power_barrier_l2 releases 1.75x boost starting at 33 deg (halfway at 40 deg, full release >=47 deg).
        degs = [25.0, 33.0, 40.0, 48.0]
        grav = torch.tensor([[math.sin(math.radians(d)), 0.0, -math.cos(math.radians(d))] for d in degs])
        tau_r = torch.zeros(4, 16); vel_r = torch.zeros(4, 16)
        tau_r[:, 2] = -50.0; vel_r[:, 2] = 8.0
        r_env = NS(
            num_envs=4, device="cpu",
            scene={"robot": NS(data=NS(applied_torque=NS(torch=tau_r), joint_vel=NS(torch=vel_r), projected_gravity_b=NS(torch=grav)))},
            command_manager=NS(get_term=lambda _: NS(transient_timer=torch.zeros(4))),
        )
        acfg_all = SceneEntityCfg("robot"); acfg_all.joint_ids = list(range(16))
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(4, dtype=torch.bool)):
            rc = mdp_terms.regen_bus_power_barrier_l2(r_env, acfg_all)
        torch.testing.assert_close(rc[0] / rc[3], torch.tensor(1.55), atol=1e-4, rtol=0)
        torch.testing.assert_close(rc[1] / rc[3], torch.tensor(1.55), atol=1e-4, rtol=0)
        torch.testing.assert_close(rc[2] / rc[3], torch.tensor(1.275), atol=1e-4, rtol=0)

    def test_v0018k_full_spectrum_arc_turn_unlocks_and_straight_invariance(self):
        """v0.0.18k: unlock gentle nav (0.5,+-0.5) & fast (1.5,+-0.6) flat arc turns with zero straight/standstill drift."""
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            FLAT_ARC_TURN_POSTURE_SCALE,
            FLAT_LEG_TORQUE_YAW_STD,
            FLAT_WHEEL_TORQUE_FIGHT_YAW_STD,
            TRACK_YAW_FLAT_ARC_SCALE,
            WHEEL_SLIP_TURN_DEADBAND_MPS,
            YAW_STALL_FLAT_ARC_PROGRESS_RATIO,
            YAW_STALL_FLAT_ARC_SCALE,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        rew = FreshRewardsCfg()
        self.assertEqual(rew.flat_wheel_torque_fight_l2.params["yaw_straight_std"], FLAT_WHEEL_TORQUE_FIGHT_YAW_STD)
        self.assertEqual(rew.joint_torques_l2.params["yaw_straight_std"], FLAT_LEG_TORQUE_YAW_STD)
        self.assertEqual(rew.joint_pos_penalty_l1.params["arc_turn_scale"], FLAT_ARC_TURN_POSTURE_SCALE)
        self.assertEqual(rew.track_ang_vel_z_exp.params["flat_arc_yaw_scale"], TRACK_YAW_FLAT_ARC_SCALE)
        self.assertEqual(rew.yaw_stall_penalty_l2.params["flat_arc_scale"], YAW_STALL_FLAT_ARC_SCALE)
        self.assertEqual(rew.yaw_stall_penalty_l2.params["flat_arc_progress_ratio"], YAW_STALL_FLAT_ARC_PROGRESS_RATIO)
        self.assertEqual(rew.wheel_slip_l2.params["turn_deadband"], WHEEL_SLIP_TURN_DEADBAND_MPS)

        # 1. flat_wheel_torque_fight_l2: full penalty on straight (1.0,0,0), <0.5 at gentle nav (0.5,0,+0.20),
        #    0.0 at (0.5,0,+0.50) and (1.5,0,+0.60) so differential steering torque is never penalized!
        tau_diff = torch.tensor([[+10.0, +10.0, +10.0, +10.0]] * 4)  # URDF signs (+,-,+,-) => tau_fwd=(+10,-10,+10,-10)
        cmds_wf = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.5, 0.0, 0.20],
            [0.5, 0.0, 0.50],
            [1.5, 0.0, 0.60],
        ])
        wf_env = NS(
            num_envs=4, device="cpu",
            scene={"robot": NS(data=NS(applied_torque=NS(torch=tau_diff), root_lin_vel_b=NS(torch=cmds_wf)))},
            command_manager=NS(get_command=lambda _: cmds_wf, get_term=lambda _: NS(transient_timer=torch.zeros(4))),
        )
        wcfg = SceneEntityCfg("robot"); wcfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(4, dtype=torch.bool)):
            wf = mdp_terms.flat_wheel_torque_fight_l2(wf_env, wcfg)
        self.assertAlmostEqual(float(wf[0]), 200.0, places=3)
        self.assertLess(float(wf[1]), 0.5)
        self.assertLess(float(wf[2]), 1e-6)
        self.assertLess(float(wf[3]), 1e-6)

        # 2. _flat_rolling_lock_gate & flat_rolling_posture_l1: 1.0/48x on straight & stand, 0.0/12x on (0.5,0,0.5) & (1.5,0,0.6).
        cmds_g = torch.tensor([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 0.0, 0.5],
            [1.5, 0.0, 0.6],
        ])
        q_p = torch.full((4, 8), 0.1)
        g_env = NS(
            num_envs=4, device="cpu",
            scene={"robot": NS(
                joint_names=["fr_thigh_joint", "fr_calf_joint", "fl_thigh_joint", "fl_calf_joint",
                             "rr_thigh_joint", "rr_calf_joint", "rl_thigh_joint", "rl_calf_joint"],
                data=NS(
                    joint_pos=NS(torch=q_p), default_joint_pos=NS(torch=torch.zeros_like(q_p)),
                    root_lin_vel_b=NS(torch=torch.zeros((4, 3))),
                    root_ang_vel_b=NS(torch=torch.zeros((4, 3))),
                    projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 4)),
                ),
            )},
            command_manager=NS(get_command=lambda _: cmds_g),
        )
        pcfg = SceneEntityCfg("robot"); pcfg.joint_ids = list(range(8))
        with patch.object(mdp_terms, "_locally_flat_ground_mask", return_value=torch.ones(4, dtype=torch.bool)), \
             patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(4, dtype=torch.bool) if "flat" in ts else torch.zeros(4, dtype=torch.bool)), \
             patch.object(mdp_terms, "_airborne_landing_exempt_mask", return_value=(None, None, None)):
            gate = mdp_terms._flat_rolling_lock_gate(g_env, "base_velocity")
            post = mdp_terms.flat_rolling_posture_l1(
                g_env, pcfg, flat_moving_scale=48.0, stand_still_scale=48.0, arc_turn_scale=12.0,
            )
        torch.testing.assert_close(gate, torch.tensor([1.0, 1.0, 0.0, 0.0]), atol=1e-5, rtol=0)
        torch.testing.assert_close(post[0], post[1], atol=1e-5, rtol=0)
        torch.testing.assert_close(post[2], post[1] * 0.25, atol=1e-4, rtol=0)
        torch.testing.assert_close(post[3], post[1] * 0.25, atol=1e-4, rtol=0)

        # 3. smooth_leg_symmetry_l2: straight (1.5,0,0) keeps hs_floor=0.60, arc turns (0.5,0,0.5)/(1.5,0,0.6) relax cleanly!
        q_asym = torch.zeros((3, 12)); q_asym[:, 1] = 0.20  # FR thigh off-symmetry
        cmds_s = torch.tensor([[1.5, 0.0, 0.0], [0.5, 0.0, 0.5], [1.5, 0.0, 0.6]])
        jnames12 = [
            "fr_hip_joint", "fr_thigh_joint", "fr_calf_joint",
            "fl_hip_joint", "fl_thigh_joint", "fl_calf_joint",
            "rr_hip_joint", "rr_thigh_joint", "rr_calf_joint",
            "rl_hip_joint", "rl_thigh_joint", "rl_calf_joint",
        ]
        s_env = NS(
            num_envs=3, device="cpu",
            scene={"robot": NS(joint_names=jnames12, data=NS(
                joint_pos=NS(torch=q_asym), default_joint_pos=NS(torch=torch.zeros_like(q_asym)),
                root_lin_vel_b=NS(torch=torch.zeros((3, 3))), root_ang_vel_b=NS(torch=torch.zeros((3, 3))),
            ))},
            command_manager=NS(get_command=lambda _: cmds_s),
        )
        lcfg12 = SceneEntityCfg("robot"); lcfg12.joint_ids = list(range(12))
        with patch.object(mdp_terms, "_locally_flat_ground_mask", return_value=torch.ones(3, dtype=torch.bool)), \
             patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(3, dtype=torch.bool) if "flat" in ts else torch.zeros(3, dtype=torch.bool)):
            sym = mdp_terms.smooth_leg_symmetry_l2(s_env, lcfg12, flat_highspeed_min_gate=0.60, l1_scale=0.65)
        self.assertLess(float(sym[1]), float(sym[0]) * 0.12)
        self.assertLess(float(sym[2]), float(sym[0]) * 0.10)

        # 4. yaw_stall_penalty_l2 & track_ang_vel_z_dual_exp on flat moving turns vs straight.
        cmds_y = torch.tensor([[1.0, 0.0, 0.0], [0.5, 0.0, 0.5], [0.5, 0.0, 0.5], [1.5, 0.0, 0.6]])
        act_y = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.40], [0.0, 0.0, 0.60]])
        y_env = NS(
            num_envs=4, device="cpu", episode_length_buf=torch.full((4,), 50, dtype=torch.long),
            scene={"robot": NS(data=NS(root_ang_vel_b=NS(torch=act_y), projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 4))))},
            command_manager=NS(get_command=lambda _: cmds_y, get_term=lambda _: NS(transient_timer=torch.zeros(4))),
        )
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(4, dtype=torch.bool) if ts == ("flat",) else torch.zeros(4, dtype=torch.bool)):
            yst = mdp_terms.yaw_stall_penalty_l2(y_env)
            ytr = mdp_terms.track_ang_vel_z_dual_exp(y_env)
        torch.testing.assert_close(yst, torch.tensor([0.0, 4.2, 0.0, 0.0]), atol=1e-5, rtol=0)
        torch.testing.assert_close(ytr[0], torch.tensor(1.0), atol=1e-5, rtol=0)
        torch.testing.assert_close(ytr[3], torch.tensor(1.85), atol=1e-5, rtol=0)

    def test_v0018l_downhill_slow_endo_and_load_scaled_regen(self):
        """v0.0.18l: slow heavy-load 24cm endo catch, early C8_02 shove catch, and load-scaled stairs_down regen."""
        import math
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import NOMINAL_ROBOT_TOTAL_MASS_KG
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 1. Slow heavy-load S2_20kg_down24 tipping (pitch=43 deg, vx=0.15 m/s, rear_pair_air=True) &
        #    early C8_02 shove (pitch=32.5 deg, rear_pair_air=True, wy=0.55, vx=0.80) trigger full anti-endo;
        #    normal 31 deg S2 (vx=0.55) and forward-rolling catch pay 0.
        degs = [43.0, 43.0, 32.5, 31.0]
        grav = torch.tensor([[math.sin(math.radians(d)), 0.0, -math.cos(math.radians(d))] for d in degs])
        forces = torch.zeros(4, 4, 3)
        forces[:, 0:2, 2] = 320.0  # front wheels grounded
        forces[3, 2:4, 2] = 100.0  # env 3 normal S2 has rear wheels grounded; envs 0..2 rear_pair_air=True
        vels = torch.tensor([[0.15, 0.0, -0.1], [0.15, 0.0, -0.1], [0.80, 0.0, -0.1], [0.55, 0.0, -0.1]])
        ang = torch.tensor([[0.0, 0.40, 0.0], [0.0, 0.40, 0.0], [0.0, 0.55, 0.0], [0.0, 0.20, 0.0]])
        dq = torch.tensor([
            [-1.0, +1.0, 0.0, 0.0],  # env 0: slow heavy tipping + reverse brake -> guarded!
            [+6.5, -6.5, 0.0, 0.0],  # env 1: slow heavy tipping + forward roll -> 0 endo!
            [+2.0, -2.0, 0.0, 0.0],  # env 2: early C8_02 shove + braking -> guarded!
            [-1.0, +1.0, 0.0, 0.0],  # env 3: normal 31 deg S2 -> 0 endo!
        ])
        raw_w = torch.tensor([
            [-1.0, +1.0, 0.0, 0.0],  # FR=-5, FL=+5 (braking!)
            [+1.5, -1.5, 0.0, 0.0],  # FR=+7.5, FL=-7.5 (forward catch!)
            [-0.4, +0.4, 0.0, 0.0],  # FR=-2.0, FL=+2.0 (early C8_02 braking!)
            [-1.0, +1.0, 0.0, 0.0],
        ])
        act_mgr = NS(get_term=lambda name: NS(raw_actions=raw_w, _scale=5.0) if name == "joint_vel" else None)
        sd_env = NS(
            num_envs=4, device="cpu", action_manager=act_mgr,
            scene=type("S", (dict,), {"sensors": {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=forces)))}})(
                robot=NS(data=NS(root_lin_vel_b=NS(torch=vels), root_ang_vel_b=NS(torch=ang), joint_vel=NS(torch=dq), projected_gravity_b=NS(torch=grav)))
            ),
        )
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        wh_cfg = SceneEntityCfg("robot"); wh_cfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(4, dtype=torch.bool)):
            sd_c = mdp_terms.stairs_down_soft_descent(sd_env, wcfg, wheel_asset_cfg=wh_cfg)
        self.assertGreater(float(sd_c[0] - sd_c[1]), 18.0)
        self.assertGreater(float(sd_c[2]), 15.0)
        self.assertLess(float(sd_c[3]), 0.1)

        # 2. regen_bus_power_barrier_l2 scales stairs_down thresholds by _robot_load_scale (+20 kg = 1.407x),
        #    leaving 0 kg strictly unchanged while clearing 300 W steady +20 kg downhill gravity power.
        tau_r = torch.zeros(2, 16); vel_r = torch.zeros(2, 16)
        # 4 joints * 75 W = 300 W total (0 kg thresh 225/70 -> positive cost; +20 kg thresh 316.6/98.5 -> 0.0!)
        tau_r[:, :4] = -15.0; vel_r[:, :4] = 5.0
        masses = torch.tensor([[NOMINAL_ROBOT_TOTAL_MASS_KG], [NOMINAL_ROBOT_TOTAL_MASS_KG + 20.0]])
        grav_r = torch.tensor([[math.sin(math.radians(30.0)), 0.0, -math.cos(math.radians(30.0))]] * 2)
        r_env = NS(
            num_envs=2, device="cpu",
            scene={"robot": NS(data=NS(
                applied_torque=NS(torch=tau_r), joint_vel=NS(torch=vel_r),
                projected_gravity_b=NS(torch=grav_r), default_mass=NS(torch=masses),
            ))},
            command_manager=NS(get_term=lambda _: NS(transient_timer=torch.zeros(2))),
        )
        acfg_all = SceneEntityCfg("robot"); acfg_all.joint_ids = list(range(16))
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(2, dtype=torch.bool)):
            rc = mdp_terms.regen_bus_power_barrier_l2(r_env, acfg_all)
        self.assertGreater(float(rc[0]), 0.3)
        torch.testing.assert_close(rc[1], torch.tensor(0.0), atol=1e-6, rtol=0)

    def test_v0018m_downhill_gait_crash_floor_and_standstill_diag(self):
        """v0.0.18m: level-biased downhill gait, unattenuated stairs_down crash calf floor, 2.5x standstill diag guard."""
        import math
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.config import (
            FLAT_DIAG_STAND_FORCE_SCALE,
            KNEE_COLLAPSE_STAIRS_DOWN_CRASH_MIN_CALF_RAD,
            STAIR_UPRIGHT_DOWN_MIN_FRONT_H_M,
            STAIR_UPRIGHT_DOWN_TARGET_PITCH_DEG,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        rew = FreshRewardsCfg()
        self.assertEqual(rew.stair_upright_progress_bonus.params["down_min_front_h_m"], STAIR_UPRIGHT_DOWN_MIN_FRONT_H_M)
        self.assertEqual(rew.knee_collapse_guard_l2.params["stairs_down_crash_min_calf_rad"], KNEE_COLLAPSE_STAIRS_DOWN_CRASH_MIN_CALF_RAD)
        self.assertEqual(rew.flat_straight_diag_balance_l2.params["stand_force_scale"], FLAT_DIAG_STAND_FORCE_SCALE)

        # 1. Level-biased downhill posture: front=0.35m, rear=0.23m, pit=26deg, calf_r=1.25 -> 1.0;
        #    butt-high nose-dive (pit=41deg) drops sharply; collapsed front (0.16m < 0.24m) drops sharply!
        def _mk(fh, rh):
            pos = torch.zeros(12, 3)
            pos[0] = torch.tensor([+0.30, -0.10, 1.0]); pos[1] = torch.tensor([+0.30, +0.10, 1.0])
            pos[2] = torch.tensor([-0.30, -0.10, 1.0]); pos[3] = torch.tensor([-0.30, +0.10, 1.0])
            for li, h in enumerate([fh, fh, rh, rh]):
                pos[8 + li] = pos[li] + torch.tensor([0.0, 0.0, -h])
                pos[4 + li] = pos[8 + li] + torch.tensor([0.0, 0.0, 0.20])
            return pos

        bpos = torch.stack([_mk(0.35, 0.23), _mk(0.35, 0.35), _mk(0.16, 0.23)])
        q_c = torch.tensor([[+1.60, -1.60, -1.25, +1.25]] * 3)
        cmds = torch.tensor([[0.65, 0.0, 0.0]] * 3)
        p_degs = [STAIR_UPRIGHT_DOWN_TARGET_PITCH_DEG, 41.0, STAIR_UPRIGHT_DOWN_TARGET_PITCH_DEG]
        grav = torch.tensor([[math.sin(math.radians(d)), 0.0, -math.cos(math.radians(d))] for d in p_degs])
        dn_env = NS(
            num_envs=3, device="cpu",
            scene={"robot": NS(
                joint_names=["fr_calf_joint", "fl_calf_joint", "rr_calf_joint", "rl_calf_joint"],
                data=NS(
                    body_link_pos_w=NS(torch=bpos),
                    root_quat_w=NS(torch=quat_from_euler_xyz(torch.zeros(3), torch.zeros(3), torch.zeros(3))),
                    root_lin_vel_b=NS(torch=cmds), projected_gravity_b=NS(torch=grav), joint_pos=NS(torch=q_c),
                ),
            )},
            command_manager=NS(get_command=lambda _: cmds),
        )
        ucfg = SceneEntityCfg("robot"); ucfg.body_ids = list(range(12))
        ccfg = SceneEntityCfg("robot"); ccfg.joint_ids = [0, 1, 2, 3]
        with patch.object(
            mdp_terms, "_terrain_type_mask",
            side_effect=lambda _e, ts: torch.ones(3, dtype=torch.bool) if ts == mdp_terms.STAIRS_DOWN_TERRAINS else torch.zeros(3, dtype=torch.bool),
        ):
            bon = mdp_terms.stair_upright_progress_bonus(
                dn_env, ucfg, calf_asset_cfg=ccfg, down_min_front_h_m=STAIR_UPRIGHT_DOWN_MIN_FRONT_H_M,
            )
        torch.testing.assert_close(bon[0], torch.tensor(1.0), atol=1e-4, rtol=0)
        self.assertLess(float(bon[1]), 0.15)
        self.assertLess(float(bon[2]), 0.35)

        # 2. knee_collapse_guard_l2 stairs_down crash floor (0.80 rad): 0 on normal 1.05 rad step,
        #    active on C8_02 0.16 rad belly-tuck even at 45 deg nose-dive, 0 on active stair turns.
        q_k = torch.tensor([
            [+1.10, -1.10, -1.05, +1.05],  # env 0: normal steep step -> 0
            [+1.10, -1.10, -0.16, +1.05],  # env 1: C8_02 RR 9-deg tuck @ 45 deg pitch -> guarded!
            [+1.10, -1.10, -0.16, +1.05],  # env 2: active stair turn -> 0
        ])
        cmds_k = torch.tensor([[0.65, 0.0, 0.0], [0.65, 0.0, 0.0], [0.0, 0.0, 1.0]])
        g45 = torch.tensor([[math.sin(math.radians(45.0)), 0.0, -math.cos(math.radians(45.0))]] * 3)
        k_env = NS(
            num_envs=3, device="cpu",
            scene={"robot": NS(
                joint_names=["fr_calf_joint", "fl_calf_joint", "rr_calf_joint", "rl_calf_joint"],
                data=NS(joint_pos=NS(torch=q_k), projected_gravity_b=NS(torch=g45)),
            )},
            command_manager=NS(get_command=lambda _: cmds_k),
        )
        with patch.object(
            mdp_terms, "_terrain_type_mask",
            side_effect=lambda _e, ts: torch.ones(3, dtype=torch.bool) if ts == mdp_terms.STAIRS_DOWN_TERRAINS else torch.zeros(3, dtype=torch.bool),
        ), patch.object(mdp_terms, "_airborne_landing_exempt_mask", return_value=(None, None, None)):
            kc = mdp_terms.knee_collapse_guard_l2(
                k_env, ccfg, max_calf_rad=2.82, stairs_down_scale=0.0,
                stairs_down_crash_min_calf_rad=KNEE_COLLAPSE_STAIRS_DOWN_CRASH_MIN_CALF_RAD,
            )
        torch.testing.assert_close(kc[0], torch.tensor(0.0), atol=1e-6, rtol=0)
        self.assertGreater(float(kc[1]), 0.10)
        torch.testing.assert_close(kc[2], torch.tensor(0.0), atol=1e-6, rtol=0)

        # 3. flat_straight_diag_balance_l2 amplifies diagonal force rocking by 2.5x strictly at settled standstill
        #    while leaving moving straight cruise at 1.0x and off-center static cargo (df=0) at 0.0.
        f_d = torch.zeros(3, 4, 3)
        f_d[0:2, 0, 2] = 160.0; f_d[0:2, 3, 2] = 160.0; f_d[0:2, 1, 2] = 100.0; f_d[0:2, 2, 2] = 100.0
        f_d[2, 0, 2] = 180.0; f_d[2, 1, 2] = 220.0; f_d[2, 2, 2] = 120.0; f_d[2, 3, 2] = 160.0
        cmds_d = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        vels_d = torch.tensor([[0.01, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        d_env = NS(
            num_envs=3, device="cpu", episode_length_buf=torch.full((3,), 50, dtype=torch.long),
            scene=type("S", (dict,), {"sensors": {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=f_d)))}})(
                robot=NS(data=NS(root_lin_vel_b=NS(torch=vels_d)))
            ),
            command_manager=NS(get_command=lambda _: cmds_d),
        )
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_flat_rolling_lock_gate", return_value=torch.ones(3)):
            dc = mdp_terms.flat_straight_diag_balance_l2(
                d_env, wcfg, stand_creep_vel_weight=0.0, stand_wheel_action_weight=0.0, action_weight=0.0,
            )
        torch.testing.assert_close(dc[0], dc[1] * FLAT_DIAG_STAND_FORCE_SCALE, atol=1e-4, rtol=0)
        torch.testing.assert_close(dc[2], torch.tensor(0.0), atol=1e-6, rtol=0)

        # 4. standstill_to_arc_snap produces bidirectional fast arc launches (vx in [1.0,2.0], |wz| in [0.4,1.0]) on flat.
        from tests.test_commands import fixture as cmd_fixture
        torch.manual_seed(18)
        cf, fenv, _ = cmd_fixture(terrain_names=["flat"] * 64, counter=26000 * 24)
        cf.cfg.enable_aggressive_bursts = True
        cf.cfg.aggressive_burst_prob = 0.0
        cf.cfg.standstill_to_yaw_snap_prob = 0.0
        cf.cfg.standstill_to_sprint_snap_prob = 0.0
        cf.cfg.standstill_to_strafe_snap_prob = 0.0
        cf.cfg.standstill_to_arc_snap_prob = 1.0
        fenv.episode_length_buf[:] = 40
        cf.velocity_command_b[:] = 0.0
        cf._resample(torch.arange(64))
        c_as = cf.velocity_command_b
        self.assertTrue(bool((c_as[:, 0] >= 1.0 - 1e-5).all() and (c_as[:, 0] <= 2.0 + 1e-5).all()))
        torch.testing.assert_close(c_as[:, 1], torch.zeros(64), atol=1e-6, rtol=0)
        self.assertTrue(bool((c_as[:, 2].abs() >= 0.40 - 1e-5).all()))
        self.assertGreater(int((c_as[:, 2] > 0.0).sum()), 15)
        self.assertGreater(int((c_as[:, 2] < 0.0).sum()), 15)

    def test_v0018n_arc_wheel_diff_standstill_loophole_and_vel_endo(self):
        """v0.0.18n: zero-lag arc wheel-diff bootstrap, 1-wheel arc unload, standstill stomping loophole closure, vel-adaptive C8_02 endo."""
        import math
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            FLAT_DIAG_STAND_FORCE_KNEE,
            FLAT_DIAG_STAND_MAX_PENALTY,
            FRESH_FLAT_ARC_ALLOW_AIR_WHEELS,
            HIP_TORQUE_DEADBAND_NM,
            HIP_TORQUE_FLAT_SCALE,
            YAW_STALL_FLAT_ARC_MAX_DEFICIT,
            YAW_STALL_FLAT_ARC_WHEEL_DIFF_GAIN,
            YAW_STALL_FLAT_ARC_WHEEL_DIFF_WEIGHT,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        rew = FreshRewardsCfg()
        self.assertEqual(HIP_TORQUE_DEADBAND_NM, 10.5)
        self.assertEqual(HIP_TORQUE_FLAT_SCALE, 3.20)
        self.assertEqual(rew.yaw_stall_penalty_l2.params["flat_arc_max_deficit"], YAW_STALL_FLAT_ARC_MAX_DEFICIT)
        self.assertEqual(rew.yaw_stall_penalty_l2.params["flat_arc_wheel_diff_weight"], YAW_STALL_FLAT_ARC_WHEEL_DIFF_WEIGHT)
        self.assertEqual(rew.yaw_stall_penalty_l2.params["flat_arc_wheel_diff_gain"], YAW_STALL_FLAT_ARC_WHEEL_DIFF_GAIN)
        self.assertEqual(rew.smooth_wheel_airborne.params["flat_arc_allow_air_wheels"], FRESH_FLAT_ARC_ALLOW_AIR_WHEELS)
        self.assertEqual(rew.flat_straight_diag_balance_l2.params["stand_force_knee"], FLAT_DIAG_STAND_FORCE_KNEE)
        self.assertEqual(rew.flat_straight_diag_balance_l2.params["stand_max_penalty"], FLAT_DIAG_STAND_MAX_PENALTY)

        # 1. yaw_stall_penalty_l2 on flat arc turns:
        #    Env 0: (1.5,+0.6), act_wz=-0.05 (wrong sign!), wR-wL=-0.7 rad/s -> higher than env 1 (no clamp!)
        #    Env 1: (1.5,+0.6), act_wz= 0.00, wR-wL=-0.7 rad/s -> heavy wheel-diff + stall penalty
        #    Env 2: (1.5,+0.6), act_wz= 0.00, wR-wL=+4.0 rad/s -> wheel-diff satisfied (only yaw stall remains)
        #    Env 3: (1.5,-0.6), act_wz= 0.00, wR-wL=+0.7 rad/s -> exact sagittal mirror of env 1!
        #    Env 4: (1.5,+0.6), act_wz=+0.45 (>=68%), wR-wL=-0.7 -> 0.0 (stall_gate==0, zero distortion!)
        #    Env 5: (1.5, 0.0), act_wz= 0.00, wR-wL= 0.0 -> 0.0 (straight)
        cmds_y = torch.tensor([
            [1.5, 0.0, +0.6],
            [1.5, 0.0, +0.6],
            [1.5, 0.0, +0.6],
            [1.5, 0.0, -0.6],
            [1.5, 0.0, +0.6],
            [1.5, 0.0,  0.0],
        ])
        act_y = torch.tensor([
            [0.0, 0.0, -0.05],
            [0.0, 0.0,  0.00],
            [0.0, 0.0,  0.00],
            [0.0, 0.0,  0.00],
            [0.0, 0.0, +0.45],
            [0.0, 0.0,  0.00],
        ])
        # Wheel raw actions [FR(+1), FL(-1), RR(+1), RL(-1)] * 5.0:
        # wR - wL = 5 * (0.5*(FR+RR) - 0.5*(-FL-RL))
        raw_w = torch.tensor([
            [2.93, -3.07, 2.93, -3.07],  # wR=14.65, wL=15.35 -> wR-wL = -0.70 rad/s
            [2.93, -3.07, 2.93, -3.07],  # wR-wL = -0.70 rad/s
            [3.40, -2.60, 3.40, -2.60],  # wR=17.00, wL=13.00 -> wR-wL = +4.00 rad/s (>= 3.90 target!)
            [3.07, -2.93, 3.07, -2.93],  # exact mirror: wR-wL = +0.70 rad/s for -0.6 cmd
            [2.93, -3.07, 2.93, -3.07],  # already turning -> stall_gate == 0
            [3.00, -3.00, 3.00, -3.00],
        ])
        act_mgr_y = NS(get_term=lambda name: NS(raw_actions=raw_w, _scale=5.0) if name == "joint_vel" else None)
        y_env = NS(
            num_envs=6, device="cpu", episode_length_buf=torch.full((6,), 50, dtype=torch.long),
            action_manager=act_mgr_y,
            scene={"robot": NS(data=NS(root_ang_vel_b=NS(torch=act_y), projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 6))))},
            command_manager=NS(get_command=lambda _: cmds_y, get_term=lambda _: NS(transient_timer=torch.zeros(6))),
        )
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(6, dtype=torch.bool) if ts == ("flat",) else torch.zeros(6, dtype=torch.bool)):
            ys = mdp_terms.yaw_stall_penalty_l2(
                y_env,
                flat_arc_max_deficit=YAW_STALL_FLAT_ARC_MAX_DEFICIT,
                flat_arc_wheel_diff_weight=YAW_STALL_FLAT_ARC_WHEEL_DIFF_WEIGHT,
                flat_arc_wheel_diff_gain=YAW_STALL_FLAT_ARC_WHEEL_DIFF_GAIN,
            )
        self.assertGreater(float(ys[0]), float(ys[1]) + 0.5)
        self.assertGreater(float(ys[1]), float(ys[2]) + 3.0)
        torch.testing.assert_close(ys[1], ys[3], atol=1e-4, rtol=0)
        torch.testing.assert_close(ys[4], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(ys[5], torch.tensor(0.0), atol=1e-6, rtol=0)

        # 2. smooth_terrain_wheel_airborne allows 1 wheel unload on flat arc turn, still penalizes 2-air & straight 1-air.
        f_a = torch.zeros(3, 4, 3)
        f_a[0, :, 2] = torch.tensor([120.0, 0.0, 120.0, 120.0])  # arc, 1 air -> 0.0
        f_a[1, :, 2] = torch.tensor([120.0, 0.0, 0.0, 120.0])    # arc, 2 air -> 1.0
        f_a[2, :, 2] = torch.tensor([120.0, 0.0, 120.0, 120.0])  # straight, 1 air -> 1.0
        c_a = torch.tensor([[1.5, 0.0, 0.6], [1.5, 0.0, 0.6], [1.5, 0.0, 0.0]])
        a_env = NS(
            num_envs=3, device="cpu",
            scene=type("S", (dict,), {"sensors": {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=f_a)))}})(
                robot=NS(data=NS(root_lin_vel_b=NS(torch=c_a), root_ang_vel_b=NS(torch=torch.zeros(3, 3))))
            ),
            command_manager=NS(get_command=lambda _: c_a),
        )
        wcfg = SceneEntityCfg("contact_forces"); wcfg.body_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_locally_flat_ground_mask", return_value=torch.ones(3, dtype=torch.bool)), \
             patch.object(mdp_terms, "_terrain_type_mask", side_effect=lambda _e, ts: torch.ones(3, dtype=torch.bool) if "flat" in ts else torch.zeros(3, dtype=torch.bool)), \
             patch.object(mdp_terms, "_airborne_landing_exempt_mask", return_value=(None, None, None)):
            wa = mdp_terms.smooth_terrain_wheel_airborne(a_env, wcfg, flat_arc_allow_air_wheels=FRESH_FLAT_ARC_ALLOW_AIR_WHEELS)
        torch.testing.assert_close(wa, torch.tensor([0.0, 1.0, 1.0]), atol=1e-5, rtol=0)

        # 3. flat_straight_diag_balance_l2 closes settled-standstill lifted-wheel loophole & keeps live gradient up to 600 N!
        #    Env 0: settled standstill, diagonal stomp lifting FL/RR to 0 N (n_gnd=2, df=680 N) -> strong penalty!
        #    Env 1: settled standstill, df=300 N (all 4 grounded) -> strong, strictly less than Env 0 (no 18.0 saturation!)
        #    Env 2: moving straight cruise with FL lifted (n_gnd=3) -> 0.0 (moving cruise preserves all4_gnd)
        f_d = torch.zeros(3, 4, 3)
        f_d[0, :, 2] = torch.tensor([340.0, 0.0, 0.0, 340.0])    # df = 680 N, n_gnd = 2
        f_d[1, :, 2] = torch.tensor([245.0, 95.0, 95.0, 245.0])  # df = 300 N, n_gnd = 4
        f_d[2, :, 2] = torch.tensor([245.0, 0.0, 95.0, 245.0])   # moving, FL lifted -> 0.0
        c_d = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        v_d = torch.tensor([[0.01, 0.0, 0.0], [0.01, 0.0, 0.0], [1.0, 0.0, 0.0]])
        d_env = NS(
            num_envs=3, device="cpu", episode_length_buf=torch.full((3,), 50, dtype=torch.long),
            scene=type("S", (dict,), {"sensors": {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=f_d)))}})(
                robot=NS(data=NS(root_lin_vel_b=NS(torch=v_d)))
            ),
            command_manager=NS(get_command=lambda _: c_d),
        )
        with patch.object(mdp_terms, "_flat_rolling_lock_gate", return_value=torch.ones(3)):
            dc = mdp_terms.flat_straight_diag_balance_l2(
                d_env, wcfg, stand_creep_vel_weight=0.0, stand_wheel_action_weight=0.0, action_weight=0.0,
            )
        self.assertGreater(float(dc[1]), 18.0)
        self.assertGreater(float(dc[0]), float(dc[1]) + 15.0)
        torch.testing.assert_close(dc[2], torch.tensor(0.0), atol=1e-6, rtol=0)

        # 4. stairs_down_soft_descent velocity-adaptive anti-endo wheel catch at C8_02 shove speed (vx=1.4 m/s -> 16 rad/s).
        g43 = torch.tensor([[math.sin(math.radians(43.0)), 0.0, -math.cos(math.radians(43.0))]] * 2)
        f_s = torch.zeros(2, 4, 3); f_s[:, 0:2, 2] = 300.0
        v_s = torch.tensor([[1.40, 0.0, -0.1], [1.40, 0.0, -0.1]])
        w_s = torch.tensor([[0.0, 0.50, 0.0], [0.0, 0.50, 0.0]])
        dq_s = torch.tensor([[+7.0, -7.0, 0.0, 0.0], [+16.5, -16.5, 0.0, 0.0]])
        rw_s = torch.tensor([[+1.4, -1.4, 0.0, 0.0], [+3.3, -3.3, 0.0, 0.0]])  # 7.0 vs 16.5 rad/s
        am_s = NS(get_term=lambda name: NS(raw_actions=rw_s, _scale=5.0) if name == "joint_vel" else None)
        s_env = NS(
            num_envs=2, device="cpu", action_manager=am_s,
            scene=type("S", (dict,), {"sensors": {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=f_s)))}})(
                robot=NS(data=NS(root_lin_vel_b=NS(torch=v_s), root_ang_vel_b=NS(torch=w_s), joint_vel=NS(torch=dq_s), projected_gravity_b=NS(torch=g43)))
            ),
        )
        wh_cfg = SceneEntityCfg("robot"); wh_cfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(2, dtype=torch.bool)):
            sc = mdp_terms.stairs_down_soft_descent(s_env, wcfg, wheel_asset_cfg=wh_cfg)
        self.assertGreater(float(sc[0] - sc[1]), 15.0)

    def test_v0018o_sprint_launch_wheel_boost_and_hip_transient_relax(self):
        """v0.0.18o: 0->3.0/3.5 m/s step-launch wheel-accel bootstrap + 0.35s sprint grace + 0.25x hip transient relax."""
        from isaaclab.managers import SceneEntityCfg
        from thunder_lab3.tasks.thunder.config import (
            FLAT_VEL_STALL_MAX_PENALTY,
            FLAT_VEL_STALL_VX_GRACE_S,
            FLAT_VEL_STALL_VX_SCALE,
            FLAT_VEL_STALL_VX_WHEEL_BOOST_MARGIN_RAD_S,
            FLAT_VEL_STALL_VX_WHEEL_BOOST_WEIGHT,
            HIP_TORQUE_TRANSIENT_SCALE,
            VERSION,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(VERSION, "0.0.18p")
        self.assertEqual(FLAT_VEL_STALL_VX_GRACE_S, 0.35)
        self.assertEqual(FLAT_VEL_STALL_VX_SCALE, 2.20)
        self.assertEqual(FLAT_VEL_STALL_VX_WHEEL_BOOST_WEIGHT, 1.50)
        self.assertEqual(FLAT_VEL_STALL_VX_WHEEL_BOOST_MARGIN_RAD_S, 3.5)
        self.assertEqual(FLAT_VEL_STALL_MAX_PENALTY, 6.0)
        self.assertEqual(HIP_TORQUE_TRANSIENT_SCALE, 0.25)

        rew = FreshRewardsCfg()
        self.assertEqual(rew.hip_torque_deadband_l2.params["transient_scale"], HIP_TORQUE_TRANSIENT_SCALE)
        fv_p = rew.flat_vel_stall_penalty_l2.params
        self.assertEqual(fv_p["vx_transient_grace_s"], FLAT_VEL_STALL_VX_GRACE_S)
        self.assertEqual(fv_p["vx_scale"], FLAT_VEL_STALL_VX_SCALE)
        self.assertEqual(fv_p["vx_wheel_boost_weight"], FLAT_VEL_STALL_VX_WHEEL_BOOST_WEIGHT)
        self.assertEqual(fv_p["vx_wheel_boost_margin_rad_s"], FLAT_VEL_STALL_VX_WHEEL_BOOST_MARGIN_RAD_S)
        self.assertEqual(fv_p["max_penalty"], FLAT_VEL_STALL_MAX_PENALTY)

        # 1. hip_torque_deadband_l2 relaxes flat clamping to 0.25x during transient_timer > 0,
        #    keeps 1.0x on steady cruise (timer == 0), and leaves stairs unchanged.
        tau_h = torch.full((3, 4), 20.0)
        cmds_h = torch.tensor([[3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.6, 0.0, 0.0]])
        timers_h = torch.tensor([1.0, 0.0, 1.0])
        h_env = NS(
            num_envs=3,
            device="cpu",
            scene={"robot": NS(data=NS(applied_torque=NS(torch=tau_h)))},
            command_manager=NS(get_command=lambda _: cmds_h, get_term=lambda _: NS(transient_timer=timers_h)),
        )
        hcfg = SceneEntityCfg("robot")
        hcfg.joint_ids = [0, 1, 2, 3]
        on_smooth = torch.tensor([True, True, False])
        on_flat = torch.tensor([True, True, False])
        with patch.object(
            mdp_terms,
            "_terrain_type_mask",
            side_effect=lambda _e, ts: on_flat if ts == ("flat",) else on_smooth,
        ):
            ht_new = mdp_terms.hip_torque_deadband_l2(h_env, hcfg, transient_scale=HIP_TORQUE_TRANSIENT_SCALE)
            ht_old = mdp_terms.hip_torque_deadband_l2(h_env, hcfg, transient_scale=1.0)
        torch.testing.assert_close(ht_new[0], ht_old[0] * HIP_TORQUE_TRANSIENT_SCALE, atol=1e-4, rtol=0)
        torch.testing.assert_close(ht_new[1], ht_old[1], atol=1e-4, rtol=0)
        torch.testing.assert_close(ht_new[2], ht_old[2], atol=1e-4, rtol=0)

        # 2. flat_vel_stall_penalty_l2 with v0.0.18o sprint wheel-accel bootstrap:
        #    Env 0: (3.0,0,0) stalled @ vx=1.36, wCmd=+12.2 rad/s, t=0.40s (timer=1.10) -> heavy deficit + wheel boost
        #    Env 1: (3.0,0,0) stalled @ vx=1.36, wCmd=+17.5 rad/s, t=0.40s (timer=1.10) -> wheel boost satisfied, strictly < env 0
        #    Env 2: (3.0,0,0) at t=0.20s (timer=1.30, inside 0.35s grace) -> 0.0
        #    Env 3: (3.0,0,0) at vx=2.40 (>=78% = 2.34 m/s) -> 0.0 (zero steady distortion!)
        #    Env 4: (-2.0,0,0) stalled @ vx=-0.80, wCmd=-8.0 rad/s -> active symmetric reverse boost!
        #    Env 5: (1.0,0,1.2) slick tile C5_01 (<1.50 m/s) -> 0.0!
        cmds_v = torch.tensor([
            [3.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [-2.0, 0.0, 0.0],
            [1.0, 0.0, 1.2],
        ])
        vels_v = torch.tensor([
            [1.36, 0.0, 0.0],
            [1.36, 0.0, 0.0],
            [0.50, 0.0, 0.0],
            [2.40, 0.0, 0.0],
            [-0.80, 0.0, 0.0],
            [0.30, 0.0, 0.0],
        ])
        timers_v = torch.tensor([1.10, 1.10, 1.30, 0.0, 0.0, 0.0])
        # Wheel axis signs = (+1, -1, +1, -1); raw_actions * 5.0 = wheel velocity cmd.
        raw_wv = torch.tensor([
            [+2.44, -2.44, +2.44, -2.44],  # +12.2 rad/s (< 17.1 target)
            [+3.50, -3.50, +3.50, -3.50],  # +17.5 rad/s (>= 17.1 target)
            [+1.00, -1.00, +1.00, -1.00],  # inside grace -> 0
            [+2.40, -2.40, +2.40, -2.40],  # vx >= 78% -> 0
            [-1.60, +1.60, -1.60, +1.60],  # -8.0 rad/s (reverse; target -11.5)
            [+0.60, -0.60, +0.60, -0.60],  # C5_01 < 1.50 -> 0
        ])
        am_v = NS(get_term=lambda name: NS(raw_actions=raw_wv, _scale=5.0) if name == "joint_vel" else None)
        v_env = NS(
            num_envs=6,
            device="cpu",
            episode_length_buf=torch.full((6,), 50, dtype=torch.long),
            action_manager=am_v,
            scene={"robot": NS(data=NS(root_lin_vel_b=NS(torch=vels_v), projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 6))))},
            command_manager=NS(get_command=lambda _: cmds_v, get_term=lambda _: NS(transient_timer=timers_v)),
        )
        with patch.object(
            mdp_terms,
            "_terrain_type_mask",
            side_effect=lambda _e, ts: torch.ones(6, dtype=torch.bool) if "flat" in ts else torch.zeros(6, dtype=torch.bool),
        ):
            fv = mdp_terms.flat_vel_stall_penalty_l2(
                v_env,
                vx_transient_grace_s=FLAT_VEL_STALL_VX_GRACE_S,
                vx_scale=FLAT_VEL_STALL_VX_SCALE,
                vx_wheel_boost_weight=FLAT_VEL_STALL_VX_WHEEL_BOOST_WEIGHT,
                vx_wheel_boost_margin_rad_s=FLAT_VEL_STALL_VX_WHEEL_BOOST_MARGIN_RAD_S,
                max_penalty=FLAT_VEL_STALL_MAX_PENALTY,
            )
        self.assertGreater(float(fv[0]), float(fv[1]) + 1.2)
        self.assertGreater(float(fv[1]), 0.30)
        torch.testing.assert_close(fv[2], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(fv[3], torch.tensor(0.0), atol=1e-6, rtol=0)
        self.assertGreater(float(fv[4]), 1.50)
        torch.testing.assert_close(fv[5], torch.tensor(0.0), atol=1e-6, rtol=0)

    def test_v0018p_standstill_common_mode_wheel_bias_and_tight_anchor(self):
        """v0.0.18p: zero-lag common-mode/yaw wheel bias centering (F-R pitch free!) & 5 cm standstill anchor."""
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.config import (
            ENTROPY_ANNEAL_END_LOCAL_ITER,
            ENTROPY_ANNEAL_START_LOCAL_ITER,
            FLAT_DIAG_STAND_CREEP_VEL_SCALE_MPS,
            FLAT_DIAG_STAND_WHEEL_MEAN_ACTION_WEIGHT,
            FLAT_STAND_ANCHOR_DRIFT_WEIGHT,
            FLAT_STAND_ANCHOR_POS_EPS_M,
            FLAT_STAND_ANCHOR_POS_SCALE_M,
            FLAT_STAND_ANCHOR_SETTLE_S,
            VERSION,
            WARMSTART_ENTROPY_COEF,
        )
        from thunder_lab3.tasks.thunder.env_cfg import FreshRewardsCfg
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        self.assertEqual(VERSION, "0.0.18p")
        self.assertEqual(FLAT_DIAG_STAND_WHEEL_MEAN_ACTION_WEIGHT, 2.80)
        self.assertEqual(FLAT_DIAG_STAND_CREEP_VEL_SCALE_MPS, 0.015)
        self.assertEqual(FLAT_STAND_ANCHOR_DRIFT_WEIGHT, -3.0)
        self.assertEqual(FLAT_STAND_ANCHOR_POS_EPS_M, 0.005)
        self.assertEqual(FLAT_STAND_ANCHOR_POS_SCALE_M, 0.05)
        self.assertEqual(WARMSTART_ENTROPY_COEF, 0.0010)
        self.assertEqual(ENTROPY_ANNEAL_START_LOCAL_ITER, 150)
        self.assertEqual(ENTROPY_ANNEAL_END_LOCAL_ITER, 1000)

        rew = FreshRewardsCfg()
        db_p = rew.flat_straight_diag_balance_l2.params
        self.assertEqual(db_p["stand_wheel_mean_action_weight"], FLAT_DIAG_STAND_WHEEL_MEAN_ACTION_WEIGHT)
        self.assertEqual(db_p["stand_creep_vel_scale_mps"], FLAT_DIAG_STAND_CREEP_VEL_SCALE_MPS)
        an_p = rew.flat_stand_anchor_drift.params
        self.assertEqual(an_p["pos_eps_m"], FLAT_STAND_ANCHOR_POS_EPS_M)
        self.assertEqual(an_p["pos_scale_m"], FLAT_STAND_ANCHOR_POS_SCALE_M)

        # 1. Common-mode & yaw-mode wheel centering strictly at settled standstill:
        #    Env 0: settled stand, aw_fwd = [+0.025]*4 (exact 18o_m501 0 kg drift bias!) -> strong penalty
        #    Env 1: settled stand, pure F-R pitch balance aw_fwd = [+0.15, +0.15, -0.15, -0.15] -> 0.0 (unblocked!)
        #    Env 2: settled stand, pure yaw twist aw_fwd = [+0.05, -0.05, +0.05, -0.05] -> penalized
        #    Env 3: braking transient (||v_xy|| = 0.50 >= 0.15) with aw_fwd = [+0.025]*4 -> 0.0
        #    Env 4: moving cruise (cmd_vx = 1.0) with aw_fwd = [+0.20]*4 -> 0.0
        f_eq = torch.zeros(5, 4, 3)
        f_eq[:, :, 2] = 120.0
        # Raw wheel actions before signs=(+1, -1, +1, -1):
        raw_w = torch.tensor([
            [+0.025, -0.025, +0.025, -0.025],  # aw_fwd = [+0.025, +0.025, +0.025, +0.025] -> mean=+0.025
            [+0.150, -0.150, -0.150, +0.150],  # aw_fwd = [+0.150, +0.150, -0.150, -0.150] -> mean=0, yaw=0!
            [+0.050, +0.050, +0.050, +0.050],  # aw_fwd = [+0.050, -0.050, +0.050, -0.050] -> mean=0, yaw=+0.10
            [+0.025, -0.025, +0.025, -0.025],  # braking -> 0
            [+0.200, -0.200, +0.200, -0.200],  # moving -> 0
        ])
        cmds = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ])
        vels = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.50, 0.0, 0.0],
            [1.00, 0.0, 0.0],
        ])
        am = NS(action=None, get_term=lambda name: NS(raw_actions=raw_w) if name == "joint_vel" else None)
        d_env = NS(
            num_envs=5,
            device="cpu",
            episode_length_buf=torch.full((5,), 50, dtype=torch.long),
            action_manager=am,
            scene=type("S", (dict,), {"sensors": {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=f_eq)))}})(
                robot=NS(data=NS(root_lin_vel_b=NS(torch=vels)))
            ),
            command_manager=NS(get_command=lambda _: cmds),
        )
        wcfg = SceneEntityCfg("contact_forces")
        wcfg.body_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_flat_rolling_lock_gate", return_value=torch.ones(5)):
            dc = mdp_terms.flat_straight_diag_balance_l2(
                d_env,
                wcfg,
                action_weight=0.0,
                stand_creep_vel_weight=0.0,
                stand_wheel_action_weight=0.0,
                stand_wheel_mean_action_weight=FLAT_DIAG_STAND_WHEEL_MEAN_ACTION_WEIGHT,
            )
        self.assertGreater(float(dc[0]), 6.0)
        torch.testing.assert_close(dc[1], torch.tensor(0.0), atol=1e-6, rtol=0)
        self.assertGreater(float(dc[2]), 1.5)
        torch.testing.assert_close(dc[3], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(dc[4], torch.tensor(0.0), atol=1e-6, rtol=0)

        # 2. Tightened 5 cm FlatStandAnchorDrift strongly penalizes 5 cm drift after settle.
        pos = torch.zeros(2, 3)
        yaw_t = torch.zeros(2)
        lv = torch.zeros(2, 3)
        av = torch.zeros(2, 3)
        c2 = torch.zeros(2, 3)
        g2 = torch.tensor([[0.0, 0.0, -1.0]] * 2)
        a_env = NS(
            num_envs=2,
            device="cpu",
            step_dt=0.02,
            episode_length_buf=torch.full((2,), 50, dtype=torch.long),
            scene={"robot": NS(data=NS(
                root_pos_w=NS(torch=pos),
                root_quat_w=NS(torch=quat_from_euler_xyz(torch.zeros(2), torch.zeros(2), yaw_t)),
                root_lin_vel_b=NS(torch=lv),
                root_ang_vel_b=NS(torch=av),
                projected_gravity_b=NS(torch=g2),
            ))},
            command_manager=NS(get_command=lambda _: c2),
        )
        term = mdp_terms.FlatStandAnchorDrift(cfg=NS(), env=a_env)
        with patch.object(mdp_terms, "_locally_flat_ground_mask", return_value=torch.ones(2, dtype=torch.bool)):
            for _ in range(int(round(FLAT_STAND_ANCHOR_SETTLE_S / 0.02))):
                term(a_env)
            pos[0, 0] = 0.05
            out = term(a_env)
        self.assertGreater(float(out[0]), 0.85)
        torch.testing.assert_close(out[1], torch.tensor(0.0), atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
