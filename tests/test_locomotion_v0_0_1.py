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
    BOXES_PROPORTION,
    CONTACT_FORCE_THRESHOLD_N,
    ENTROPY_COEF,
    EVAL_TERRAIN_MAP,
    EXPERIMENT_NAME,
    FLAT_PROPORTION,
    FRESH_EXCESS_TILT_WEIGHT,
    FRESH_FLAT_ORIENTATION_L2_WEIGHT,
    FRESH_FLAT_POSTURE_SCALE,
    FRESH_HEIGHT_FINAL_SCALE,
    FRESH_HEIGHT_MAX_REF_LAG,
    FRESH_HEIGHT_MAX_REF_SPEED,
    FRESH_HEIGHT_MIN_NORMAL_COS,
    FRESH_HEIGHT_TOLERANCE,
    FRESH_HIP_L2_SCALE,
    FRESH_HIP_LATERAL_STD,
    FRESH_HIP_OUTWARD_L1_SCALE,
    FRESH_HIP_OUTWARD_L2_SCALE,
    FRESH_HIP_OVER_INWARD_L2_SCALE,
    FRESH_HIP_OVER_INWARD_RAD,
    FRESH_HIP_POS_PENALTY_WEIGHT,
    FRESH_HIP_STRAIGHT_SCALE,
    FRESH_HIP_TUCK_TARGET_RAD,
    FRESH_JOINT_POS_PENALTY_WEIGHT,
    FRESH_JOINT_TORQUES_L2_WEIGHT,
    FRESH_LEG_JOINT_VEL_L2_WEIGHT,
    FRESH_MAX_PITCH_DEG,
    FRESH_MAX_ROLL_DEG,
    FRESH_OBSTACLE_STRIDE_MAX_S,
    FRESH_OBSTACLE_STRIDE_MIN_S,
    FRESH_OBSTACLE_STRIDE_WEIGHT,
    FRESH_OBSTACLE_TROT_WEIGHT,
    FRESH_SLOPE_POSTURE_SCALE,
    FRESH_SLOPE_WHEEL_AIR_SCALE,
    FRESH_POSTURE_L2_SCALE,
    FRESH_SMOOTH_LEG_VEL_SCALE,
    FRESH_SMOOTH_SYMMETRY_LAT_STD,
    FRESH_SMOOTH_SYMMETRY_WEIGHT,
    FRESH_SMOOTH_WHEEL_AIR_WEIGHT,
    FRESH_STAIRS_DOWN_POSTURE_SCALE,
    FRESH_STAIRS_DOWN_WHEEL_AIR_SCALE,
    FRESH_STAND_STILL_POSTURE_SCALE,
    FRESH_TARGET_HEIGHT,
    FRESH_TRACK_YAW_STD,
    FRESH_WHEEL_CONTACT_THRESHOLD_N,
    FRESH_WHEEL_TORQUES_L2_WEIGHT,
    FRICTION_RANGE,
    IMU_TILT_BIAS_RAD,
    KNEE_COLLAPSE_GUARD_L2_WEIGHT,
    KNEE_COLLAPSE_MIN_CALF_RAD,
    LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S,
    LEG_JOINT_FRICTION_RANGE_NM,
    MAX_INIT_TERRAIN_LEVEL,
    RANDOM_ROUGH_PROPORTION,
    SLOPE_DOWN_PROPORTION,
    SOLVER_NJMAX,
    STAIR_COMMAND_RANGES,
    STAIR_COMMAND_RESAMPLING_TIME_S,
    STAIR_DROP_EDGE_MARGIN_M,
    STAIR_DROP_EDGE_MIN_DROP_M,
    STAIR_EXACT_GRID_RES_M,
    STAIR_PROMOTION_AXIS_MIN_M,
    STAIR_STEP_WIDTH_RANGE,
    STAIRS_UP_PROPORTION,
    STUDENT_PPO_GRAD_COEF,
    TEACHER_ENV_RATIO,
    TERRAIN_SCHEMA,
    UNDESIRED_CONTACT_FINAL_UPDATE,
    UNDESIRED_CONTACT_FINAL_WEIGHT,
    UNDESIRED_CONTACT_FORCE_SCALE_N,
    UNDESIRED_CONTACT_MAX_FORCE_PENALTY,
    UNDESIRED_CONTACT_MAX_TOTAL,
    UNDESIRED_CONTACT_SMOOTH_SCALE,
    UNDESIRED_CONTACT_SMOOTH_THRESHOLD_N,
    UNDESIRED_CONTACT_THRESHOLD_N,
    UNDESIRED_CONTACT_WEIGHT,
    VERSION,
    WARMSTART_MAX_LEARNING_RATE,
    WARMSTART_SPEED_CATCHUP_RATE,
    WAVE_PROPORTION,
    WHEEL_JOINT_FRICTION_RANGE_NM,
    WHEEL_NO_LOAD_VELOCITY_RAD_S,
    WHEEL_NOMINAL_EFFORT_LIMIT_NM,
    WHEEL_RADIUS_MARGIN_COMPENSATION_M,
    WHEEL_SATURATION_EFFORT_NM,
    WHEEL_SLIP_L2_WEIGHT,
    apply_gravity_tilt_bias,
    build_exact_stairs_height_and_edge_grids,
    build_exact_stairs_mesh,
    compute_terrain_level_updates,
    effective_speed_curriculum_iter,
    interpolate_command_ranges,
)


class LocomotionV001OfflineTests(unittest.TestCase):
    def test_release_version_identifiers_and_cli_terrain_parity(self):
        self.assertEqual(thunder_lab3.__version__, "0.7.23")
        self.assertEqual(VERSION, "0.7.23")
        self.assertEqual(LOCOMOTION_TASK_ID, "Thunder-Locomotion-v0")
        self.assertEqual(FRESH_TASK_ID, "Thunder-Locomotion-v0")
        self.assertEqual(LEGACY_TASK_ID, "Thunder-Newpose-Newton3-v0")
        self.assertEqual(EXPERIMENT_NAME, "thunder_locomotion")
        self.assertEqual(TERRAIN_SCHEMA, "thunder_elbow_v0_7_23")
        self.assertEqual(ENTROPY_COEF, 0.005)
        self.assertEqual(TEACHER_ENV_RATIO, 0.40)
        self.assertEqual(STUDENT_PPO_GRAD_COEF, 0.45)
        self.assertEqual(WARMSTART_MAX_LEARNING_RATE, 1.6e-4)
        self.assertEqual(FRICTION_RANGE, (0.35, 1.50))
        self.assertEqual(IMU_TILT_BIAS_RAD, 0.06)
        self.assertEqual(SOLVER_NJMAX, 512)
        self.assertEqual(MAX_INIT_TERRAIN_LEVEL, 5)
        self.assertEqual(STAIR_STEP_WIDTH_RANGE, (0.26, 0.30))
        self.assertEqual(STAIR_COMMAND_RANGES, {"lin_vel_x": (-0.75, 0.85), "lin_vel_y": (-0.60, 0.60), "ang_vel_yaw": (-1.2, 1.2)})
        self.assertEqual(STAIR_COMMAND_RESAMPLING_TIME_S, 10.0)
        self.assertEqual(STAIR_PROMOTION_AXIS_MIN_M, 3.3)
        self.assertEqual(STAIR_EXACT_GRID_RES_M, 0.025)
        self.assertEqual(STAIR_DROP_EDGE_MARGIN_M, 0.055)
        self.assertEqual(STAIR_DROP_EDGE_MIN_DROP_M, 0.08)
        self.assertAlmostEqual(FLAT_PROPORTION, 1.0 / 32.0)
        self.assertAlmostEqual(BOXES_PROPORTION, 1.0 / 32.0)
        self.assertAlmostEqual(STAIRS_UP_PROPORTION, 6.0 / 32.0)
        self.assertAlmostEqual(RANDOM_ROUGH_PROPORTION, 1.0 / 32.0)
        self.assertAlmostEqual(SLOPE_DOWN_PROPORTION, 1.0 / 32.0)
        self.assertAlmostEqual(WAVE_PROPORTION, 1.0 / 32.0)
        self.assertEqual(KNEE_COLLAPSE_MIN_CALF_RAD, 1.45)
        self.assertEqual(KNEE_COLLAPSE_GUARD_L2_WEIGHT, -15.0)
        self.assertEqual(WHEEL_RADIUS_MARGIN_COMPENSATION_M, 0.01)
        self.assertEqual(WHEEL_SLIP_L2_WEIGHT, -0.08)
        self.assertEqual(LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S, 15.0)
        self.assertEqual(WHEEL_NOMINAL_EFFORT_LIMIT_NM, 17.0)
        self.assertEqual(WHEEL_SATURATION_EFFORT_NM, 24.0)
        self.assertEqual(WHEEL_NO_LOAD_VELOCITY_RAD_S, 42.0)
        self.assertEqual(LEG_JOINT_FRICTION_RANGE_NM, (0.0, 1.5))
        self.assertEqual(WHEEL_JOINT_FRICTION_RANGE_NM, (0.0, 0.30))
        self.assertEqual(CONTACT_FORCE_THRESHOLD_N, 1000.0)
        self.assertEqual(UNDESIRED_CONTACT_THRESHOLD_N, 28.0)
        self.assertEqual(UNDESIRED_CONTACT_FORCE_SCALE_N, 200.0)
        self.assertEqual(UNDESIRED_CONTACT_MAX_FORCE_PENALTY, 3.0)
        self.assertEqual(UNDESIRED_CONTACT_MAX_TOTAL, 10.0)
        self.assertEqual(UNDESIRED_CONTACT_SMOOTH_THRESHOLD_N, 20.0)
        self.assertEqual(UNDESIRED_CONTACT_SMOOTH_SCALE, 1.0)
        self.assertEqual(UNDESIRED_CONTACT_WEIGHT, -1.0)
        self.assertEqual(UNDESIRED_CONTACT_FINAL_WEIGHT, -2.0)
        self.assertEqual(UNDESIRED_CONTACT_FINAL_UPDATE, 5000)
        self.assertEqual(FRESH_JOINT_TORQUES_L2_WEIGHT, -3.0e-5)
        self.assertEqual(FRESH_WHEEL_TORQUES_L2_WEIGHT, -2.5e-4)
        self.assertEqual(FRESH_HIP_POS_PENALTY_WEIGHT, -0.15)
        self.assertEqual(FRESH_HIP_TUCK_TARGET_RAD, 0.08)
        self.assertEqual(FRESH_HIP_STRAIGHT_SCALE, 4.0)
        self.assertEqual(FRESH_HIP_LATERAL_STD, 0.22)
        self.assertEqual(FRESH_HIP_L2_SCALE, 0.0)
        self.assertEqual(FRESH_HIP_OUTWARD_L1_SCALE, 2.5)
        self.assertEqual(FRESH_HIP_OUTWARD_L2_SCALE, 20.0)
        self.assertEqual(FRESH_HIP_OVER_INWARD_RAD, 0.175)
        self.assertEqual(FRESH_HIP_OVER_INWARD_L2_SCALE, 19.0)
        self.assertEqual(FRESH_EXCESS_TILT_WEIGHT, -10.0)
        self.assertEqual(FRESH_MAX_PITCH_DEG, 42.0)
        self.assertEqual(FRESH_MAX_ROLL_DEG, 1.5)
        self.assertEqual(FRESH_FLAT_ORIENTATION_L2_WEIGHT, -5.0)
        self.assertEqual(FRESH_TRACK_YAW_STD, 0.35)
        self.assertEqual(FRESH_JOINT_POS_PENALTY_WEIGHT, -0.016)
        self.assertEqual(FRESH_FLAT_POSTURE_SCALE, 5.0)
        self.assertEqual(FRESH_STAND_STILL_POSTURE_SCALE, 6.25)
        self.assertEqual(FRESH_SLOPE_POSTURE_SCALE, 1.0)
        self.assertEqual(FRESH_STAIRS_DOWN_POSTURE_SCALE, 1.0)
        self.assertEqual(FRESH_LEG_JOINT_VEL_L2_WEIGHT, -1.0e-3)
        self.assertEqual(FRESH_SMOOTH_LEG_VEL_SCALE, 20.0)
        self.assertEqual(FRESH_POSTURE_L2_SCALE, 0.0)
        self.assertEqual(FRESH_SMOOTH_SYMMETRY_WEIGHT, -0.80)
        self.assertEqual(FRESH_SMOOTH_SYMMETRY_LAT_STD, 0.35)
        self.assertEqual(FRESH_SMOOTH_WHEEL_AIR_WEIGHT, -1.00)
        self.assertEqual(FRESH_SLOPE_WHEEL_AIR_SCALE, 0.35)
        self.assertEqual(FRESH_STAIRS_DOWN_WHEEL_AIR_SCALE, 0.25)
        self.assertEqual(FRESH_WHEEL_CONTACT_THRESHOLD_N, 10.0)
        self.assertEqual(FRESH_TARGET_HEIGHT, 0.430)
        self.assertEqual(FRESH_HEIGHT_TOLERANCE, 0.02)
        self.assertEqual(FRESH_HEIGHT_FINAL_SCALE, 8.0)
        self.assertEqual(FRESH_HEIGHT_MAX_REF_SPEED, 2.0)
        self.assertEqual(FRESH_HEIGHT_MAX_REF_LAG, 0.15)
        self.assertAlmostEqual(FRESH_HEIGHT_MIN_NORMAL_COS, np.cos(np.radians(45.0)), places=12)
        self.assertEqual(FRESH_OBSTACLE_TROT_WEIGHT, 0.35)
        self.assertEqual(FRESH_OBSTACLE_STRIDE_WEIGHT, 5.5)
        self.assertEqual(FRESH_OBSTACLE_STRIDE_MIN_S, 0.08)
        self.assertEqual(FRESH_OBSTACLE_STRIDE_MAX_S, 0.30)
        self.assertEqual(WARMSTART_SPEED_CATCHUP_RATE, 5.0)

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

    def test_effective_speed_curriculum_iter_catchup_and_validation(self):
        # Fresh run (prior=0, start=0): exact 1:1 identity
        self.assertEqual(effective_speed_curriculum_iter(0.0), 0.0)
        self.assertEqual(effective_speed_curriculum_iter(2500.0), 2500.0)
        # Caught-up warmstart (prior==start): seamless 1:1 continuation
        self.assertEqual(effective_speed_curriculum_iter(0.0, prior_updates=25000, speed_start_iter=25000.0), 25000.0)
        self.assertEqual(effective_speed_curriculum_iter(500.0, prior_updates=25000, speed_start_iter=25000.0), 25500.0)
        # Lagging warmstart (Stage 7 -> 8: prior=20507, start=3502, rate=5.0 => slope 6x until intersection at 3401)
        self.assertEqual(effective_speed_curriculum_iter(0.0, 20507, 3502.0, 5.0), 3502.0)
        self.assertEqual(effective_speed_curriculum_iter(250.0, 20507, 3502.0, 5.0), 5002.0)
        self.assertEqual(effective_speed_curriculum_iter(1083.0, 20507, 3502.0, 5.0), 10000.0)
        self.assertEqual(effective_speed_curriculum_iter(3401.0, 20507, 3502.0, 5.0), 23908.0)
        self.assertEqual(effective_speed_curriculum_iter(5000.0, 20507, 3502.0, 5.0), 25507.0)
        # Disabled catch-up (rate=0.0) advances 1x from start
        self.assertEqual(effective_speed_curriculum_iter(1000.0, 20507, 3502.0, 0.0), 4502.0)
        for bad_kwargs in (
            {"local_iteration": 0.0, "prior_updates": -1},
            {"local_iteration": 0.0, "prior_updates": True},
            {"local_iteration": 0.0, "speed_start_iter": -0.1},
            {"local_iteration": 0.0, "catchup_rate": -1.0},
            {"local_iteration": float("nan")},
        ):
            with self.assertRaises(ValueError):
                effective_speed_curriculum_iter(**bad_kwargs)

    def test_compute_terrain_level_updates_clean_climb_and_yaw_guard(self):
        max_dist = torch.tensor([4.2, 4.5, 1.8, 0.4, 0.05])
        terminated = torch.tensor([False, True, False, False, False])
        projected = torch.tensor([4.2, 4.5, 3.5, 0.8, 0.05])
        commanded = torch.tensor([5.0, 5.0, 5.0, 5.0, 0.5])
        up, down = compute_terrain_level_updates(max_dist, 8.0, terminated, projected, commanded)
        self.assertEqual(up.tolist(), [True, False, False, False, False])
        self.assertEqual(down.tolist(), [False, True, False, True, False])
        self.assertFalse(bool((up & down).any()))

    def test_compute_terrain_level_updates_blocks_corner_cut_and_stalled_promotion(self):
        # Env 0: 45-deg corner cut (2.83, 2.83) -> d=4.01 > 4.0, axis=2.83 < 3.3 -> blocked on stairs_up
        # Env 1: clean straight top climb (axis=3.5 > 3.3, projected>=50%) -> promoted
        # Env 2: stalled/U-turned (projected=0.5 < 2.5) even with d=4.2 -> blocked & demoted
        # Env 3: non-stair terrain (axis_mask=False) with d=4.1 -> promoted normally
        max_dist = torch.tensor([4.01, 3.55, 4.20, 4.10])
        axis_dist = torch.tensor([2.83, 3.50, 3.50, 2.90])
        stair_mask = torch.tensor([True, True, True, False])
        terminated = torch.tensor([False, False, False, False])
        projected = torch.tensor([4.0, 3.5, 0.5, 4.0])
        commanded = torch.tensor([5.0, 5.0, 5.0, 5.0])
        up, down = compute_terrain_level_updates(
            max_dist,
            8.0,
            terminated,
            projected,
            commanded,
            axis_distance=axis_dist,
            axis_promotion_mask=stair_mask,
            axis_promotion_threshold=STAIR_PROMOTION_AXIS_MIN_M,
        )
        self.assertEqual(up.tolist(), [False, True, False, True])
        self.assertEqual(down.tolist(), [False, False, True, False])

        # v0.6.0 demote_exempt_mask: burst-exempt stalled env holds level (does NOT demote),
        # while a terminated fall STILL demotes even if exempt!
        exempt = torch.tensor([True, True, True, False])
        term2 = torch.tensor([False, False, False, True])
        up_e, down_e = compute_terrain_level_updates(
            max_dist, 8.0, term2, projected, commanded,
            axis_distance=axis_dist, axis_promotion_mask=stair_mask,
            axis_promotion_threshold=STAIR_PROMOTION_AXIS_MIN_M,
            demote_exempt_mask=exempt,
        )
        self.assertEqual(up_e.tolist(), [False, True, True, False])
        self.assertEqual(down_e.tolist(), [False, False, False, True])
        # Terminated + exempt still demotes:
        up_t, down_t = compute_terrain_level_updates(
            torch.tensor([1.0]), 8.0, torch.tensor([True]), torch.tensor([0.5]), torch.tensor([5.0]),
            demote_exempt_mask=torch.tensor([True]),
        )
        self.assertEqual(up_t.tolist(), [False])
        self.assertEqual(down_t.tolist(), [True])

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

    def test_build_exact_stairs_height_and_edge_grids_matches_mesh_and_symmetry(self):
        z_grid, drop_mask = build_exact_stairs_height_and_edge_grids(
            size=(8.0, 8.0),
            border_width=1.0,
            platform_width=3.0,
            step_width=0.30,
            step_height=0.22,
            inverted=True,
            resolution=STAIR_EXACT_GRID_RES_M,
        )
        self.assertEqual(z_grid.shape, (320, 320))
        self.assertEqual(drop_mask.shape, (320, 320))
        # Exact 4-way tile symmetry
        np.testing.assert_allclose(z_grid, z_grid[::-1, :], atol=1e-6)
        np.testing.assert_allclose(z_grid, z_grid[:, ::-1], atol=1e-6)
        np.testing.assert_array_equal(drop_mask, drop_mask[::-1, :])
        np.testing.assert_array_equal(drop_mask, drop_mask[:, ::-1])
        # Center pit is flat at -6 * 0.22 = -1.32 m with zero drop-edge inside center
        self.assertAlmostEqual(float(z_grid[160, 160]), -1.32, places=5)
        self.assertFalse(bool(drop_mask[160, 160]))
        # Outer border top is 0.0 m; inner cliff lip at x=1.025 m is flagged as drop edge
        self.assertAlmostEqual(float(z_grid[5, 160]), 0.0, places=5)
        self.assertTrue(bool(drop_mask.any()))
        # Small 5 cm steps (< 8 cm drop threshold) do not trigger drop-edge mask
        _, low_mask = build_exact_stairs_height_and_edge_grids(
            size=(8.0, 8.0), border_width=1.0, platform_width=3.0, step_width=0.30, step_height=0.05, inverted=True
        )
        self.assertFalse(bool(low_mask.any()))


if __name__ == "__main__":
    unittest.main()
