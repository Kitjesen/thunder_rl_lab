"""Dependency-free offline tests for Thunder Locomotion v0.0.1.

Run locally without Isaac Lab / Newton / Go2:
    PYTHONPATH=source python -m unittest tests.test_locomotion_v0_0_1 -v
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch

import thunder_lab3
from thunder_lab3.assets.contract import (
    POSE,
    POSE_CONTACT_HEIGHT,
    POSE_SPAWN_HEIGHT,
    WHEEL_VELOCITY_LIMIT,
    packaged_urdf,
    validate_urdf,
)
from thunder_lab3.tasks.thunder import FRESH_TASK_ID, LEGACY_TASK_ID, LOCOMOTION_TASK_ID
from thunder_lab3.tasks.thunder.config import (
    CONTACT_FORCE_THRESHOLD_N,
    ENTROPY_COEF,
    EVAL_TERRAIN_MAP,
    EXPERIMENT_NAME,
    FRESH_CALF_OVEREXT_SCALE,
    FRESH_CALF_SPLAY_WEIGHT,
    FRESH_EXCESS_TILT_WEIGHT,
    FRESH_FLAT_POSTURE_SCALE,
    FRESH_FLAT_TURN_LEG_VEL_SCALE,
    FRESH_GAIT_CONTACT_THRESHOLD_N,
    FRESH_GAIT_MIN_CMD_SPEED,
    FRESH_HIP_LATERAL_L2_SCALE,
    FRESH_HIP_POS_PENALTY_WEIGHT,
    FRESH_HIP_SPLAY_L2_WEIGHT,
    FRESH_HIP_STRAIGHT_SCALE,
    FRESH_HIP_SYM_L2_SCALE,
    FRESH_HIP_VEL_L2_WEIGHT,
    FRESH_HIP_VEL_LATERAL_SCALE,
    FRESH_JOINT_POS_PENALTY_WEIGHT,
    FRESH_JOINT_TORQUES_L2_WEIGHT,
    FRESH_KNEE_ABOVE_CHASSIS_WEIGHT,
    FRESH_LEG_JOINT_VEL_L2_WEIGHT,
    FRESH_LOCAL_FLAT_LEG_LOCK_L2_WEIGHT,
    FRESH_LOCAL_FLAT_MAX_PTP_M,
    FRESH_LOCAL_FLAT_SYM_SCALE,
    FRESH_LOCAL_FLAT_TURN_SCALE,
    FRESH_LOCAL_FLAT_X,
    FRESH_MAX_CALF_FWD_DEG,
    FRESH_MAX_KNEE_ABOVE_HIP_M,
    FRESH_MAX_PITCH_DEG,
    FRESH_MAX_PITCH_DOWN_DEG,
    FRESH_MAX_ROLL_DEG,
    FRESH_MAX_WHEEL_BEHIND_HIP_M,
    FRESH_MIN_CALF_FWD_DEG,
    FRESH_PITCH_DOWN_SCALE,
    FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_PITCH_DEG,
    FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_SCALE,
    FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_FRONT_SCALE,
    FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_PITCH_DEG,
    FRESH_ROUGH_DOUBLE_FLIGHT_MULTI_AIR_SCALE,
    FRESH_ROUGH_DOUBLE_FLIGHT_WEIGHT,
    FRESH_ROUGH_OVERHANG_MAX_AIR_S,
    FRESH_ROUGH_OVERHANG_PENALTY_WEIGHT,
    FRESH_ROUGH_STRIDE_MAX_AIR_S,
    FRESH_ROUGH_STRIDE_MIN_AIR_S,
    FRESH_ROUGH_STRIDE_REAR_SCALE,
    FRESH_ROUGH_STRIDE_RHYTHM_WEIGHT,
    FRESH_ROUGH_STRIDE_STUTTER_SCALE,
    FRESH_ROUGH_SWING_CLEARANCE_AHEAD_M,
    FRESH_ROUGH_SWING_CLEARANCE_ALLOW_SINGLE,
    FRESH_ROUGH_SWING_CLEARANCE_ENTRY_SCALE,
    FRESH_ROUGH_SWING_CLEARANCE_MAX_DOWN_PITCH_DEG,
    FRESH_ROUGH_SWING_CLEARANCE_OVER_TREAD_M,
    FRESH_ROUGH_SWING_CLEARANCE_TARGET_M,
    FRESH_ROUGH_SWING_CLEARANCE_WEIGHT,
    FRESH_ROUGH_TROT_GAIT_WEIGHT,
    FRESH_SMOOTH_LEG_VEL_SCALE,
    FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_LATERAL_SCALE,
    FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_MULTI_SCALE,
    FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_SCALE,
    FRESH_SMOOTH_WHEEL_AIRBORNE_SLOPE_SCALE,
    FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD,
    FRESH_SMOOTH_WHEEL_AIRBORNE_WEIGHT,
    FRESH_STAIR_DROP_EDGE_FINAL_UPDATE,
    FRESH_STAIR_DROP_EDGE_FINAL_WEIGHT,
    FRESH_STAIR_DROP_EDGE_START_UPDATE,
    FRESH_STAIR_DROP_EDGE_WEIGHT,
    FRESH_STAIR_EDGE_SLIP_MIN_CONTACT_S,
    FRESH_STAIR_EDGE_SLIP_WEIGHT,
    FRESH_STAIR_WHEEL_LOCK_AIR_DEADBAND_MPS,
    FRESH_STAIR_WHEEL_LOCK_AIR_SCALE,
    FRESH_STAIR_WHEEL_LOCK_DEADBAND_MPS,
    FRESH_STAIR_WHEEL_LOCK_GND_SCALE,
    FRESH_STAIR_WHEEL_LOCK_REVERSE_DEADBAND_MPS,
    FRESH_STAIR_WHEEL_LOCK_REVERSE_SCALE,
    FRESH_STAIR_WHEEL_LOCK_WEIGHT,
    FRESH_STAND_STILL_POSTURE_SCALE,
    FRESH_STRAIGHT_VY_L2_WEIGHT,
    FRESH_TRACK_YAW_STD,
    FRESH_TRACK_YAW_WEIGHT,
    FRESH_UNEVEN_STALL_MIN_CMD,
    FRESH_UNEVEN_STALL_MIN_RATIO,
    FRESH_UNEVEN_STALL_WEIGHT,
    FRESH_UNEVEN_STUMBLE_FINAL_UPDATE,
    FRESH_UNEVEN_STUMBLE_FINAL_WEIGHT,
    FRESH_UNEVEN_STUMBLE_FORCE_RATIO,
    FRESH_UNEVEN_STUMBLE_MIN_XY_N,
    FRESH_UNEVEN_STUMBLE_ORTHO_FORCE_SCALE_N,
    FRESH_UNEVEN_STUMBLE_ORTHO_GRACE_STEPS,
    FRESH_UNEVEN_STUMBLE_ORTHO_MIN_XY_N,
    FRESH_UNEVEN_STUMBLE_WALL_SCRUB_SCALE,
    FRESH_UNEVEN_STUMBLE_WEIGHT,
    FRESH_WHEEL_AIR_SPEED_MARGIN,
    FRESH_WHEEL_DAMPING,
    FRESH_WHEEL_GND_SLIP_DEADBAND,
    FRESH_WHEEL_GND_YAW_DEADBAND_SCALE,
    FRESH_WHEEL_RADIUS_M,
    FRESH_WHEEL_RETREAT_WEIGHT,
    FRESH_WHEEL_REVERSE_SCALE,
    FRESH_WHEEL_REVERSE_YAW_SCALE,
    FRESH_WHEEL_SLIP_WEIGHT,
    FRESH_WHEEL_TORQUES_L2_WEIGHT,
    FRESH_WHEEL_YAW_MARGIN_SCALE,
    FRICTION_RANGE,
    IMU_TILT_BIAS_RAD,
    MAX_INIT_TERRAIN_LEVEL,
    MIRROR_LOSS_COEF,
    RANDOM_ROUGH_PROPORTION,
    SOLVER_NJMAX,
    STAIR_COMMAND_RANGES,
    STAIR_COMMAND_RESAMPLING_TIME_S,
    STAIR_DROP_EDGE_MARGIN_M,
    STAIR_DROP_EDGE_MIN_DROP_M,
    STAIR_EXACT_GRID_RES_M,
    STAIR_STEP_WIDTH_RANGE,
    STAIRS_UP_PROPORTION,
    STUDENT_PPO_GRAD_COEF,
    TEACHER_ENV_RATIO,
    TEACHER_HEIGHT_SCAN_MAX_ABS_X,
    TERRAIN_SCHEMA,
    UNDESIRED_CONTACT_FINAL_UPDATE,
    UNDESIRED_CONTACT_FINAL_WEIGHT,
    UNDESIRED_CONTACT_THRESHOLD_N,
    UNDESIRED_CONTACT_WEIGHT,
    VERSION,
    WARMSTART_MAX_LEARNING_RATE,
    apply_gravity_tilt_bias,
    build_exact_stairs_height_and_edge_grids,
    build_exact_stairs_mesh,
    compute_terrain_level_updates,
    interpolate_command_ranges,
)


class LocomotionV001OfflineTests(unittest.TestCase):
    def test_release_version_identifiers_and_cli_terrain_parity(self):
        self.assertEqual(thunder_lab3.__version__, "0.0.1")
        self.assertEqual(VERSION, "0.0.1")
        self.assertEqual(LOCOMOTION_TASK_ID, "Thunder-Locomotion-v0")
        self.assertEqual(FRESH_TASK_ID, "Thunder-Locomotion-v0")
        self.assertEqual(LEGACY_TASK_ID, "Thunder-Newpose-Newton3-v0")
        self.assertEqual(EXPERIMENT_NAME, "thunder_locomotion")
        self.assertEqual(TERRAIN_SCHEMA, "thunder_locomotion_v0_0_1")
        self.assertEqual(ENTROPY_COEF, 0.005)
        self.assertEqual(TEACHER_ENV_RATIO, 0.40)
        self.assertEqual(TEACHER_HEIGHT_SCAN_MAX_ABS_X, 0.55)
        self.assertEqual(STUDENT_PPO_GRAD_COEF, 0.30)
        self.assertEqual(MIRROR_LOSS_COEF, 4.0)
        self.assertEqual(WARMSTART_MAX_LEARNING_RATE, 3.0e-4)
        self.assertEqual(FRESH_WHEEL_DAMPING, 4.0)
        self.assertEqual(FRICTION_RANGE, (0.25, 2.0))
        self.assertEqual(IMU_TILT_BIAS_RAD, 0.04)
        self.assertEqual(SOLVER_NJMAX, 512)
        self.assertEqual(MAX_INIT_TERRAIN_LEVEL, 1)
        self.assertEqual(STAIR_STEP_WIDTH_RANGE, (0.26, 0.30))
        self.assertEqual(STAIR_COMMAND_RANGES, {"lin_vel_x": (-0.5, 0.80), "lin_vel_y": (-0.4, 0.4), "ang_vel_yaw": (-0.8, 0.8)})
        self.assertEqual(STAIR_COMMAND_RESAMPLING_TIME_S, 10.0)
        self.assertEqual(STAIRS_UP_PROPORTION, 0.20)
        self.assertEqual(RANDOM_ROUGH_PROPORTION, 0.10)
        self.assertEqual(CONTACT_FORCE_THRESHOLD_N, 1000.0)
        self.assertEqual(UNDESIRED_CONTACT_THRESHOLD_N, 50.0)
        self.assertEqual(UNDESIRED_CONTACT_WEIGHT, -1.0)
        self.assertEqual(UNDESIRED_CONTACT_FINAL_WEIGHT, -2.0)
        self.assertEqual(UNDESIRED_CONTACT_FINAL_UPDATE, 5000)
        self.assertEqual(FRESH_JOINT_TORQUES_L2_WEIGHT, -2.0e-5)
        self.assertEqual(FRESH_WHEEL_TORQUES_L2_WEIGHT, -5.0e-5)
        self.assertEqual(FRESH_HIP_POS_PENALTY_WEIGHT, -0.15)
        self.assertEqual(FRESH_HIP_STRAIGHT_SCALE, 4.0)
        self.assertEqual(FRESH_HIP_SPLAY_L2_WEIGHT, -2.0)
        self.assertEqual(FRESH_HIP_LATERAL_L2_SCALE, 0.25)
        self.assertEqual(FRESH_HIP_SYM_L2_SCALE, 1.0)
        self.assertEqual(FRESH_HIP_VEL_L2_WEIGHT, -0.015)
        self.assertEqual(FRESH_HIP_VEL_LATERAL_SCALE, 0.15)
        self.assertEqual(FRESH_STRAIGHT_VY_L2_WEIGHT, -0.30)
        self.assertEqual(FRESH_EXCESS_TILT_WEIGHT, -10.0)
        self.assertEqual(FRESH_MAX_PITCH_DEG, 42.0)
        self.assertEqual(FRESH_MAX_PITCH_DOWN_DEG, 26.0)
        self.assertEqual(FRESH_PITCH_DOWN_SCALE, 5.0)
        self.assertEqual(FRESH_MAX_ROLL_DEG, 3.0)
        self.assertEqual(FRESH_TRACK_YAW_WEIGHT, 1.5)
        self.assertEqual(FRESH_TRACK_YAW_STD, 0.35)
        self.assertEqual(FRESH_JOINT_POS_PENALTY_WEIGHT, -0.016)
        self.assertEqual(FRESH_FLAT_POSTURE_SCALE, 5.0)
        self.assertEqual(FRESH_STAND_STILL_POSTURE_SCALE, 6.25)
        self.assertAlmostEqual(FRESH_JOINT_POS_PENALTY_WEIGHT * FRESH_FLAT_POSTURE_SCALE, -0.08, places=12)
        self.assertAlmostEqual(FRESH_JOINT_POS_PENALTY_WEIGHT * FRESH_STAND_STILL_POSTURE_SCALE, -0.10, places=12)
        self.assertEqual(FRESH_LOCAL_FLAT_MAX_PTP_M, 0.03)
        self.assertEqual(FRESH_LOCAL_FLAT_X, (-0.5, 0.55))
        self.assertEqual(FRESH_LOCAL_FLAT_LEG_LOCK_L2_WEIGHT, -1.5)
        self.assertEqual(FRESH_LOCAL_FLAT_SYM_SCALE, 0.5)
        self.assertEqual(FRESH_LOCAL_FLAT_TURN_SCALE, 0.0)
        self.assertEqual(FRESH_CALF_SPLAY_WEIGHT, -3.0)
        self.assertEqual(FRESH_MIN_CALF_FWD_DEG, 8.0)
        self.assertEqual(FRESH_MAX_CALF_FWD_DEG, 52.0)
        self.assertEqual(FRESH_CALF_OVEREXT_SCALE, 2.5)
        self.assertEqual(FRESH_WHEEL_RETREAT_WEIGHT, -4.0)
        self.assertEqual(FRESH_MAX_WHEEL_BEHIND_HIP_M, 0.16)
        self.assertEqual(FRESH_KNEE_ABOVE_CHASSIS_WEIGHT, -100.0)
        self.assertEqual(FRESH_MAX_KNEE_ABOVE_HIP_M, -0.02)
        self.assertEqual(FRESH_LEG_JOINT_VEL_L2_WEIGHT, -1.0e-3)
        self.assertEqual(FRESH_SMOOTH_LEG_VEL_SCALE, 20.0)
        self.assertEqual(FRESH_FLAT_TURN_LEG_VEL_SCALE, 2.0)
        self.assertEqual(FRESH_SMOOTH_WHEEL_AIRBORNE_WEIGHT, -0.80)
        self.assertEqual(FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_SCALE, 0.0)
        self.assertEqual(FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_MULTI_SCALE, 0.0)
        self.assertEqual(FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_LATERAL_SCALE, 0.0)
        self.assertEqual(FRESH_SMOOTH_WHEEL_AIRBORNE_SLOPE_SCALE, 2.5)
        self.assertEqual(FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD, 0.25)
        self.assertEqual(FRESH_ROUGH_DOUBLE_FLIGHT_WEIGHT, -0.5)
        self.assertEqual(FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_PITCH_DEG, 8.0)
        self.assertEqual(FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_SCALE, 4.0)
        self.assertEqual(FRESH_ROUGH_DOUBLE_FLIGHT_MULTI_AIR_SCALE, 3.0)
        self.assertIsNone(FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_PITCH_DEG)
        self.assertEqual(FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_FRONT_SCALE, 1.0)
        self.assertEqual(FRESH_ROUGH_TROT_GAIT_WEIGHT, 0.90)
        self.assertEqual(FRESH_ROUGH_SWING_CLEARANCE_WEIGHT, 4.5)
        self.assertEqual(FRESH_ROUGH_SWING_CLEARANCE_TARGET_M, 0.12)
        self.assertEqual(FRESH_ROUGH_SWING_CLEARANCE_AHEAD_M, 0.18)
        self.assertEqual(FRESH_ROUGH_SWING_CLEARANCE_OVER_TREAD_M, 0.05)
        self.assertTrue(FRESH_ROUGH_SWING_CLEARANCE_ALLOW_SINGLE)
        self.assertEqual(FRESH_ROUGH_SWING_CLEARANCE_MAX_DOWN_PITCH_DEG, 5.0)
        self.assertEqual(FRESH_ROUGH_SWING_CLEARANCE_ENTRY_SCALE, 0.0)
        self.assertEqual(FRESH_ROUGH_OVERHANG_PENALTY_WEIGHT, -4.0)
        self.assertEqual(FRESH_ROUGH_OVERHANG_MAX_AIR_S, 0.28)
        self.assertEqual(FRESH_ROUGH_STRIDE_RHYTHM_WEIGHT, 2.5)
        self.assertEqual(FRESH_ROUGH_STRIDE_MIN_AIR_S, 0.10)
        self.assertEqual(FRESH_ROUGH_STRIDE_MAX_AIR_S, 0.28)
        self.assertEqual(FRESH_ROUGH_STRIDE_REAR_SCALE, 2.0)
        self.assertEqual(FRESH_ROUGH_STRIDE_STUTTER_SCALE, 0.60)
        self.assertEqual(FRESH_STAIR_WHEEL_LOCK_WEIGHT, -0.8)
        self.assertEqual(FRESH_STAIR_WHEEL_LOCK_DEADBAND_MPS, 0.80)
        self.assertEqual(FRESH_STAIR_WHEEL_LOCK_AIR_DEADBAND_MPS, 0.15)
        self.assertEqual(FRESH_STAIR_WHEEL_LOCK_GND_SCALE, 1.0)
        self.assertEqual(FRESH_STAIR_WHEEL_LOCK_AIR_SCALE, 1.0)
        self.assertEqual(FRESH_STAIR_WHEEL_LOCK_REVERSE_SCALE, 5.0)
        self.assertEqual(FRESH_STAIR_WHEEL_LOCK_REVERSE_DEADBAND_MPS, 0.02)
        self.assertEqual(FRESH_STAIR_DROP_EDGE_WEIGHT, 0.0)
        self.assertEqual(FRESH_STAIR_DROP_EDGE_FINAL_WEIGHT, -1.0)
        self.assertEqual(FRESH_STAIR_DROP_EDGE_START_UPDATE, 300)
        self.assertEqual(FRESH_STAIR_DROP_EDGE_FINAL_UPDATE, 1500)
        self.assertEqual(STAIR_EXACT_GRID_RES_M, 0.025)
        self.assertEqual(STAIR_DROP_EDGE_MARGIN_M, 0.055)
        self.assertEqual(STAIR_DROP_EDGE_MIN_DROP_M, 0.08)
        self.assertEqual(FRESH_STAIR_EDGE_SLIP_WEIGHT, -3.0)
        self.assertEqual(FRESH_STAIR_EDGE_SLIP_MIN_CONTACT_S, 0.08)
        self.assertEqual(FRESH_UNEVEN_STUMBLE_WEIGHT, -0.20)
        self.assertEqual(FRESH_UNEVEN_STUMBLE_FINAL_WEIGHT, -0.45)
        self.assertEqual(FRESH_UNEVEN_STUMBLE_FINAL_UPDATE, 1500)
        self.assertEqual(FRESH_UNEVEN_STUMBLE_FORCE_RATIO, 1.8)
        self.assertEqual(FRESH_UNEVEN_STUMBLE_MIN_XY_N, 45.0)
        self.assertEqual(FRESH_UNEVEN_STUMBLE_ORTHO_MIN_XY_N, 60.0)
        self.assertEqual(FRESH_UNEVEN_STUMBLE_ORTHO_FORCE_SCALE_N, 100.0)
        self.assertEqual(FRESH_UNEVEN_STUMBLE_ORTHO_GRACE_STEPS, 3)
        self.assertEqual(FRESH_UNEVEN_STUMBLE_WALL_SCRUB_SCALE, 1.5)
        self.assertEqual(FRESH_GAIT_CONTACT_THRESHOLD_N, 10.0)
        self.assertEqual(FRESH_GAIT_MIN_CMD_SPEED, 0.1)
        self.assertEqual(FRESH_UNEVEN_STALL_WEIGHT, -1.20)
        self.assertEqual(FRESH_UNEVEN_STALL_MIN_RATIO, 0.65)
        self.assertEqual(FRESH_UNEVEN_STALL_MIN_CMD, 0.25)
        self.assertEqual(FRESH_WHEEL_RADIUS_M, 0.10)
        self.assertEqual(FRESH_WHEEL_SLIP_WEIGHT, -0.60)
        self.assertEqual(FRESH_WHEEL_GND_SLIP_DEADBAND, 0.15)
        self.assertEqual(FRESH_WHEEL_GND_YAW_DEADBAND_SCALE, 0.55)
        self.assertEqual(FRESH_WHEEL_AIR_SPEED_MARGIN, 0.35)
        self.assertEqual(FRESH_WHEEL_YAW_MARGIN_SCALE, 0.35)
        self.assertEqual(FRESH_WHEEL_REVERSE_SCALE, 2.5)
        self.assertEqual(FRESH_WHEEL_REVERSE_YAW_SCALE, 1.0)

        launch_path = Path(__file__).resolve().parents[1] / "scripts" / "rsl_rl" / "launch.py"
        spec = importlib.util.spec_from_file_location("thunder_launch_cli", launch_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(tuple(module.EVAL_TERRAINS), ("mixed", *EVAL_TERRAIN_MAP.keys()))

    def test_packaged_urdf_and_pose_contract(self):
        urdf = packaged_urdf()
        self.assertTrue(urdf.is_file())
        self.assertEqual(urdf.name, "thunder_v5.urdf")
        report = validate_urdf(urdf, pose=POSE)
        self.assertEqual(len(report["joint_names"]), 16)
        self.assertAlmostEqual(report["total_urdf_mass_kg"], 49.152118914, places=5)
        self.assertAlmostEqual(report["wheel_velocity_limit"], WHEEL_VELOCITY_LIMIT, places=6)
        self.assertAlmostEqual(POSE_SPAWN_HEIGHT - POSE_CONTACT_HEIGHT, 0.02, places=10)

    def test_interpolate_command_ranges_linear_ramp_and_clamping(self):
        initial = {"lin_vel_x": (-0.5, 0.5), "lin_vel_y": (-0.5, 0.5), "ang_vel_yaw": (-1.0, 1.0)}
        stages = [
            {"iter": 15000, "lin_vel_x": (-2.0, 2.0), "ang_vel_yaw": (-3.0, 3.0)},
            {"iter": 5000, "lin_vel_x": (-1.0, 1.0), "lin_vel_y": (-1.0, 1.0), "ang_vel_yaw": (-2.0, 2.0)},
        ]
        self.assertEqual(interpolate_command_ranges(-10.0, initial, stages), initial)
        self.assertEqual(interpolate_command_ranges(0.0, initial, stages), initial)
        mid1 = interpolate_command_ranges(2500.0, initial, stages)
        self.assertEqual(mid1["lin_vel_x"], (-0.75, 0.75))
        self.assertEqual(mid1["lin_vel_y"], (-0.75, 0.75))
        self.assertEqual(mid1["ang_vel_yaw"], (-1.5, 1.5))
        mid2 = interpolate_command_ranges(10000.0, initial, stages)
        self.assertEqual(mid2["lin_vel_x"], (-1.5, 1.5))
        self.assertEqual(mid2["lin_vel_y"], (-1.0, 1.0))
        self.assertEqual(mid2["ang_vel_yaw"], (-2.5, 2.5))
        after = interpolate_command_ranges(99999.0, initial, stages)
        self.assertEqual(after, {"lin_vel_x": (-2.0, 2.0), "lin_vel_y": (-1.0, 1.0), "ang_vel_yaw": (-3.0, 3.0)})

    def test_compute_terrain_level_updates_clean_climb_and_yaw_guard(self):
        max_dist = torch.tensor([4.2, 4.5, 1.8, 0.4, 0.05])
        terminated = torch.tensor([False, True, False, False, False])
        projected = torch.tensor([4.2, 4.5, 3.5, 0.8, 0.05])
        commanded = torch.tensor([5.0, 5.0, 5.0, 5.0, 0.5])
        up, down = compute_terrain_level_updates(max_dist, 8.0, terminated, projected, commanded)
        self.assertEqual(up.tolist(), [True, False, False, False, False])
        self.assertEqual(down.tolist(), [False, True, False, True, False])
        self.assertFalse(bool((up & down).any()))

    def test_apply_gravity_tilt_bias_preserves_unit_norm_and_direction(self):
        g = torch.tensor([[0.0, 0.0, -1.0]] * 5, dtype=torch.float64)
        roll = torch.tensor([0.0, 0.04, -0.04, 0.0, 0.03], dtype=torch.float64)
        pitch = torch.tensor([0.0, 0.0, 0.0, 0.04, -0.035], dtype=torch.float64)
        rotated = apply_gravity_tilt_bias(g, roll, pitch)
        norms = torch.linalg.vector_norm(rotated, dim=-1)
        torch.testing.assert_close(norms, torch.ones(5, dtype=torch.float64), atol=1e-12, rtol=0.0)
        torch.testing.assert_close(rotated[0], g[0], atol=1e-12, rtol=0.0)
        self.assertAlmostEqual(rotated[3, 0].item(), -np.sin(0.04), places=12)
        self.assertAlmostEqual(rotated[3, 1].item(), 0.0, places=12)
        self.assertAlmostEqual(rotated[3, 2].item(), -np.cos(0.04), places=12)
        self.assertAlmostEqual(rotated[1, 0].item(), 0.0, places=12)
        self.assertAlmostEqual(rotated[1, 1].item(), np.sin(0.04), places=12)
        self.assertAlmostEqual(rotated[1, 2].item(), -np.cos(0.04), places=12)

    def test_build_exact_stairs_mesh_watertight_and_exact_gb_dimensions(self):
        for inverted in (False, True):
            for step_width in (0.26, 0.28, 0.30):
                for step_height in (0.05, 0.15, 0.25):
                    with self.subTest(inverted=inverted, w=step_width, h=step_height):
                        mesh, origin = build_exact_stairs_mesh(
                            size=(8.0, 8.0),
                            border_width=1.0,
                            platform_width=3.0,
                            step_width=step_width,
                            step_height=step_height,
                            inverted=inverted,
                        )
                        self.assertTrue(mesh.is_watertight)
                        self.assertGreater(mesh.volume, 0.0)
                        np.testing.assert_allclose(origin[:2], [4.0, 4.0], atol=1e-12)
                        expected_steps = int((6.0 - 3.0) // (2.0 * step_width))
                        expected_z = (-1.0 if inverted else 1.0) * (expected_steps + 1) * step_height
                        self.assertAlmostEqual(origin[2], expected_z, places=10)
                        np.testing.assert_allclose(mesh.bounds[0, :2], [0.0, 0.0], atol=1e-12)
                        np.testing.assert_allclose(mesh.bounds[1, :2], [8.0, 8.0], atol=1e-12)
                        if inverted:
                            self.assertAlmostEqual(mesh.bounds[1, 2], 0.0, places=10)
                            self.assertAlmostEqual(mesh.bounds[0, 2], expected_z - 0.1, places=10)
                        else:
                            self.assertAlmostEqual(mesh.bounds[1, 2], expected_z, places=10)
                            self.assertAlmostEqual(mesh.bounds[0, 2], -0.1, places=10)

        with self.assertRaises(ValueError):
            build_exact_stairs_mesh((8.0, 8.0), 1.0, 3.0, 0.0, 0.15, inverted=False)
        with self.assertRaises(ValueError):
            build_exact_stairs_mesh((8.0, 8.0), 1.0, 3.0, 2.0, 0.15, inverted=True)

    def test_build_exact_stairs_height_and_edge_grids_match_mesh_and_symmetry(self):
        for inverted in (False, True):
            z_grid, drop_mask = build_exact_stairs_height_and_edge_grids(
                size=(8.0, 8.0),
                border_width=1.0,
                platform_width=3.0,
                step_width=0.28,
                step_height=0.22,
                inverted=inverted,
            )
            self.assertEqual(z_grid.shape, (320, 320))
            self.assertEqual(drop_mask.shape, (320, 320))
            # Exact 4-way mirror symmetry
            np.testing.assert_array_equal(z_grid, z_grid[::-1, :])
            np.testing.assert_array_equal(z_grid, z_grid[:, ::-1])
            np.testing.assert_array_equal(drop_mask, drop_mask[::-1, :])
            np.testing.assert_array_equal(drop_mask, drop_mask[:, ::-1])
            # Outer border is z=0.0; center is sign * 6 * 0.22 = +-1.32 m
            self.assertAlmostEqual(float(z_grid[10, 160]), 0.0, places=5)
            expected_center = -1.32 if inverted else 1.32
            self.assertAlmostEqual(float(z_grid[160, 160]), expected_center, places=5)
            # Lowest surface has zero drop-off edges
            if inverted:
                self.assertFalse(bool(drop_mask[160, 160]))
                # Step 1 (d_border in [1.0+4*0.28, 1.0+5*0.28) = [2.12, 2.40)):
                # inner lip x = 2.38 (2 cm from pit drop at 2.40) -> drop_edge=True;
                # solid tread middle x = 2.26 (14 cm from pit drop) -> drop_edge=False!
                ix_lip = int(2.38 / 0.025)
                ix_mid = int(2.26 / 0.025)
                self.assertAlmostEqual(float(z_grid[ix_lip, 160]), -1.10, places=5)
                self.assertAlmostEqual(float(z_grid[ix_mid, 160]), -1.10, places=5)
                self.assertTrue(bool(drop_mask[ix_lip, 160]))
                self.assertFalse(bool(drop_mask[ix_mid, 160]))
            else:
                self.assertFalse(bool(drop_mask[10, 160]))
                # On stairs_down, top plateau outer lip at x = 2.42 (2 cm from drop at 2.40) -> True;
                # center plateau at x = 4.0 -> False!
                ix_lip = int(2.42 / 0.025)
                self.assertTrue(bool(drop_mask[ix_lip, 160]))
                self.assertFalse(bool(drop_mask[160, 160]))
        # Gentle 5 cm L0 entry steps (< 8 cm drop threshold) must have ZERO drop-edge cliff penalties!
        _, drop_l0 = build_exact_stairs_height_and_edge_grids(
            size=(8.0, 8.0), border_width=1.0, platform_width=3.0,
            step_width=0.28, step_height=0.05, inverted=True,
        )
        self.assertFalse(bool(drop_l0.any()))


if __name__ == "__main__":
    unittest.main()
