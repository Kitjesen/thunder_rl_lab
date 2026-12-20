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
    STAIR_STEP_WIDTH_RANGE,
    STAIRS_UP_PROPORTION,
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
    WARMSTART_SPEED_CATCHUP_RATE,
    WAVE_PROPORTION,
    WHEEL_JOINT_FRICTION_RANGE_NM,
    WHEEL_NO_LOAD_VELOCITY_RAD_S,
    WHEEL_NOMINAL_EFFORT_LIMIT_NM,
    WHEEL_RADIUS_MARGIN_COMPENSATION_M,
    WHEEL_SATURATION_EFFORT_NM,
    WHEEL_SLIP_L2_WEIGHT,
    apply_gravity_tilt_bias,
    build_exact_stairs_mesh,
    compute_terrain_level_updates,
    effective_speed_curriculum_iter,
    interpolate_command_ranges,
)


class LocomotionV001OfflineTests(unittest.TestCase):
    def test_release_version_identifiers_and_cli_terrain_parity(self):
        self.assertEqual(thunder_lab3.__version__, "0.0.18k")
        self.assertEqual(VERSION, "0.0.18k")
        self.assertEqual(LOCOMOTION_TASK_ID, "Thunder-Locomotion-v0")
        self.assertEqual(FRESH_TASK_ID, "Thunder-Locomotion-v0")
        self.assertEqual(LEGACY_TASK_ID, "Thunder-Newpose-Newton3-v0")
        self.assertEqual(EXPERIMENT_NAME, "thunder_locomotion")
        self.assertEqual(TERRAIN_SCHEMA, "thunder_locomotion_v0_0_17b")
        self.assertEqual(ENTROPY_COEF, 0.005)
        self.assertEqual(TEACHER_ENV_RATIO, 0.32)
        self.assertEqual(FRICTION_RANGE, (0.70, 1.60))
        self.assertEqual(IMU_TILT_BIAS_RAD, 0.04)
        self.assertEqual(SOLVER_NJMAX, 512)
        self.assertEqual(MAX_INIT_TERRAIN_LEVEL, 1)
        self.assertEqual(STAIR_STEP_WIDTH_RANGE, (0.22, 0.35))
        self.assertEqual(STAIR_COMMAND_RANGES, {"lin_vel_x": (-0.75, 1.0), "lin_vel_y": (-0.5, 0.5), "ang_vel_yaw": (-1.4, 1.4)})
        self.assertEqual(STAIR_COMMAND_RESAMPLING_TIME_S, 10.0)
        self.assertAlmostEqual(FLAT_PROPORTION, 4.0 / 32.0)
        self.assertAlmostEqual(BOXES_PROPORTION, 1.0 / 32.0)
        self.assertAlmostEqual(STAIRS_UP_PROPORTION, 3.0 / 32.0)
        self.assertAlmostEqual(RANDOM_ROUGH_PROPORTION, 1.0 / 32.0)
        self.assertAlmostEqual(SLOPE_DOWN_PROPORTION, 1.0 / 32.0)
        self.assertAlmostEqual(WAVE_PROPORTION, 1.0 / 32.0)
        self.assertEqual(KNEE_COLLAPSE_MIN_CALF_RAD, 1.65)
        self.assertEqual(KNEE_COLLAPSE_GUARD_L2_WEIGHT, -15.0)
        self.assertEqual(WHEEL_RADIUS_MARGIN_COMPENSATION_M, 0.01)
        self.assertEqual(WHEEL_SLIP_L2_WEIGHT, -0.12)
        self.assertEqual(LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S, 20.94)
        self.assertEqual(WHEEL_NOMINAL_EFFORT_LIMIT_NM, 17.0)
        self.assertEqual(WHEEL_SATURATION_EFFORT_NM, 24.0)
        self.assertEqual(WHEEL_NO_LOAD_VELOCITY_RAD_S, 42.93)
        self.assertEqual(LEG_JOINT_FRICTION_RANGE_NM, (0.0, 1.5))
        self.assertEqual(WHEEL_JOINT_FRICTION_RANGE_NM, (0.0, 0.30))
        self.assertEqual(CONTACT_FORCE_THRESHOLD_N, 1000.0)
        self.assertEqual(UNDESIRED_CONTACT_THRESHOLD_N, 25.0)
        self.assertEqual(UNDESIRED_CONTACT_FORCE_SCALE_N, 250.0)
        self.assertEqual(UNDESIRED_CONTACT_MAX_FORCE_PENALTY, 4.0)
        self.assertEqual(UNDESIRED_CONTACT_MAX_TOTAL, 12.0)
        self.assertEqual(UNDESIRED_CONTACT_SMOOTH_THRESHOLD_N, 10.0)
        self.assertEqual(UNDESIRED_CONTACT_SMOOTH_SCALE, 2.0)
        self.assertEqual(UNDESIRED_CONTACT_WEIGHT, -1.0)
        self.assertEqual(UNDESIRED_CONTACT_FINAL_WEIGHT, -2.5)
        self.assertEqual(UNDESIRED_CONTACT_FINAL_UPDATE, 5000)
        self.assertEqual(FRESH_JOINT_TORQUES_L2_WEIGHT, -2.0e-5)
        self.assertEqual(FRESH_WHEEL_TORQUES_L2_WEIGHT, -1.5e-4)
        self.assertEqual(FRESH_HIP_POS_PENALTY_WEIGHT, -0.90)
        self.assertEqual(FRESH_HIP_TUCK_TARGET_RAD, 0.11)
        self.assertEqual(FRESH_HIP_STRAIGHT_SCALE, 2.5)
        self.assertEqual(FRESH_HIP_LATERAL_STD, 0.35)
        self.assertEqual(FRESH_HIP_L2_SCALE, 4.0)
        self.assertEqual(FRESH_HIP_OUTWARD_L1_SCALE, 1.5)
        self.assertEqual(FRESH_HIP_OUTWARD_L2_SCALE, 6.0)
        self.assertEqual(FRESH_HIP_OVER_INWARD_RAD, 0.16)
        self.assertEqual(FRESH_HIP_OVER_INWARD_L2_SCALE, 4.0)
        self.assertEqual(FRESH_EXCESS_TILT_WEIGHT, -8.0)
        self.assertEqual(FRESH_MAX_PITCH_DEG, 48.0)
        self.assertEqual(FRESH_MAX_ROLL_DEG, 10.0)
        self.assertEqual(FRESH_FLAT_ORIENTATION_L2_WEIGHT, -21.0)
        self.assertEqual(FRESH_TRACK_YAW_STD, 0.25)
        self.assertEqual(FRESH_JOINT_POS_PENALTY_WEIGHT, -0.01)
        self.assertEqual(FRESH_FLAT_POSTURE_SCALE, 48.0)
        self.assertEqual(FRESH_STAND_STILL_POSTURE_SCALE, 48.0)
        self.assertEqual(FRESH_SLOPE_POSTURE_SCALE, 15.0)
        self.assertEqual(FRESH_STAIRS_DOWN_POSTURE_SCALE, 0.0)
        self.assertEqual(FRESH_LEG_JOINT_VEL_L2_WEIGHT, -1.0e-3)
        self.assertEqual(FRESH_SMOOTH_LEG_VEL_SCALE, 20.0)
        self.assertEqual(FRESH_POSTURE_L2_SCALE, 3.0)
        self.assertEqual(FRESH_SMOOTH_SYMMETRY_WEIGHT, -3.80)
        self.assertEqual(FRESH_SMOOTH_SYMMETRY_LAT_STD, 0.35)
        self.assertEqual(FRESH_SMOOTH_WHEEL_AIR_WEIGHT, -1.00)
        self.assertEqual(FRESH_SLOPE_WHEEL_AIR_SCALE, 0.15)
        self.assertEqual(FRESH_STAIRS_DOWN_WHEEL_AIR_SCALE, 0.0)
        self.assertEqual(FRESH_WHEEL_CONTACT_THRESHOLD_N, 10.0)
        self.assertEqual(FRESH_TARGET_HEIGHT, 0.450)
        self.assertEqual(FRESH_HEIGHT_TOLERANCE, 0.020)
        self.assertEqual(FRESH_HEIGHT_FINAL_SCALE, 15.0)
        self.assertEqual(FRESH_HEIGHT_MAX_REF_SPEED, 2.0)
        self.assertEqual(FRESH_HEIGHT_MAX_REF_LAG, 0.26)
        self.assertAlmostEqual(FRESH_HEIGHT_MIN_NORMAL_COS, np.cos(np.radians(45.0)), places=12)
        self.assertEqual(FRESH_OBSTACLE_TROT_WEIGHT, 0.18)
        self.assertEqual(FRESH_OBSTACLE_STRIDE_WEIGHT, 2.0)
        self.assertEqual(FRESH_OBSTACLE_STRIDE_MIN_S, 0.12)
        self.assertEqual(FRESH_OBSTACLE_STRIDE_MAX_S, 0.24)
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

    def test_v0015b_analytical_ik_and_omni_gait_reference_offline(self):
        from thunder_lab3.tasks.thunder.config import (
            compute_omni_gait_reference,
            thunder_v5_analytical_ik,
        )
        # 1. Exact X_POSE recovery from body-frame neutral foot positions (<1e-4 rad)
        p_xpose = torch.tensor([
            [+0.36285, -0.24029, -0.35630],
            [+0.36285, +0.24030, -0.35630],
            [-0.36285, -0.24029, -0.35630],
            [-0.36285, +0.24030, -0.35630],
        ], dtype=torch.float64)
        q_rec = thunder_v5_analytical_ik(p_xpose)
        q_true = torch.tensor(
            [-0.12, -0.93, 1.96, 0.12, 0.93, -1.96, 0.12, 0.93, -1.96, -0.12, -0.93, 1.96],
            dtype=torch.float64,
        )
        torch.testing.assert_close(q_rec, q_true, atol=1e-4, rtol=0)

        # 2. Monotonic speed-coupled cadence in v0.0.18b comfort band: 0.3 m/s -> 2.125 Hz / 60.875% duty, 1.0 m/s -> 2.65 Hz / 53% duty
        phi = torch.tensor([0.75, 0.75, 0.25], dtype=torch.float32)
        vy = torch.tensor([0.30, 1.00, 0.00], dtype=torch.float32)
        wz = torch.tensor([0.00, 0.00, 2.00], dtype=torch.float32)
        q_ref, z_lift, is_st, _, freq, duty = compute_omni_gait_reference(phi, vy, wz)
        torch.testing.assert_close(freq, torch.tensor([2.125, 2.65, 2.65]), atol=1e-4, rtol=0)
        torch.testing.assert_close(duty, torch.tensor([0.60875, 0.53, 0.53]), atol=1e-4, rtol=0)
        # At phi=0.75: Pair A (FR=0, RL=3) is in swing, Pair B (FL=1, RR=2) is in stance
        self.assertEqual(is_st[1].tolist(), [False, True, True, False])
        self.assertGreater(float(z_lift[1, 0]), 0.055)
        self.assertAlmostEqual(float(z_lift[1, 1]), 0.0, places=6)
        # Zero amplitude collapses cleanly to exact X_POSE
        q_zero, z_zero, _, _, _, _ = compute_omni_gait_reference(phi, vy, wz, amp_scale=0.0)
        torch.testing.assert_close(q_zero[0], q_true.float(), atol=1e-4, rtol=0)
        torch.testing.assert_close(z_zero, torch.zeros_like(z_zero), atol=1e-6, rtol=0)

    def test_v0018a_back_mounted_cargo_steiner_rigid_body_offline(self):
        from thunder_lab3.tasks.thunder.config import (
            BACK_CARGO_DECK_TOP_Z_M,
            BACK_CARGO_EMPTY_PROB,
            BACK_CARGO_HEAVY_MASS_RANGE_KG,
            BACK_CARGO_HEAVY_PROB,
            BACK_CARGO_MEDIUM_PROB,
            sample_back_mounted_cargo_rigid_body,
        )

        # Exact thunder_v5.urdf base_link inertial properties
        n = 1000
        m0 = np.full(n, 18.699307, dtype=np.float64)
        c0 = np.tile(np.array([0.000814, 0.005326, 0.074539], dtype=np.float64), (n, 1))
        I0_single = np.array([
            [0.134870, -0.000974, 0.006292],
            [-0.000974, 0.614439, 0.000799],
            [0.006292, 0.000799, 0.674927],
        ], dtype=np.float64)
        I0 = np.tile(I0_single, (n, 1, 1))

        res = sample_back_mounted_cargo_rigid_body(m0, c0, I0, seed=42)
        tiers = res["tier_ids"]
        # Exact stratified 40/20/40 mixture
        self.assertEqual(int((tiers == 0).sum()), int(round(n * BACK_CARGO_EMPTY_PROB)))
        self.assertEqual(int((tiers == 1).sum()), int(round(n * BACK_CARGO_MEDIUM_PROB)))
        self.assertEqual(int((tiers == 2).sum()), int(round(n * BACK_CARGO_HEAVY_PROB)))

        # Empty tier preserves nominal mass & low CoM Z
        t0 = tiers == 0
        self.assertTrue(np.all((res["payload_masses"][t0] >= -2.0 - 1e-9) & (res["payload_masses"][t0] <= 4.0 + 1e-9)))
        self.assertLess(float(res["new_coms"][t0, 2].max()), 0.115)

        # Heavy tier elevates CoM Z significantly and multiplies roll inertia I_xx by ~6x-10x via Steiner
        t2 = tiers == 2
        self.assertTrue(np.all(
            (res["payload_masses"][t2] >= BACK_CARGO_HEAVY_MASS_RANGE_KG[0] - 1e-9)
            & (res["payload_masses"][t2] <= BACK_CARGO_HEAVY_MASS_RANGE_KG[1] + 1e-9)
        ))
        self.assertGreater(float(res["new_coms"][t2, 2].mean()), 0.180)
        self.assertGreater(float(res["new_inertias"][t2, 0, 0].mean()), 0.85)  # ~7x-8.5x nominal 0.135!
        self.assertGreater(float(res["new_inertias"][t2, 1, 1].mean()), 1.45)

        # Exact inverse & symmetry across all worlds
        prod = res["new_inertias"] @ res["new_inv_inertias"]
        np.testing.assert_allclose(prod, np.broadcast_to(np.eye(3), (n, 3, 3)), atol=1e-10)
        np.testing.assert_allclose(res["new_inertias"], np.swapaxes(res["new_inertias"], -1, -2), atol=1e-12)

        # Deterministic analytical check: single 20 kg 0.44x0.34x0.34 box centered on deck with zero jitter
        det = sample_back_mounted_cargo_rigid_body(
            m0[:1], c0[:1], I0[:1],
            empty_prob=0.0, medium_prob=0.0, heavy_prob=1.0,
            heavy_mass_range_kg=(20.0, 20.0),
            heavy_box_l_range_m=(0.44, 0.44),
            heavy_box_w_range_m=(0.34, 0.34),
            heavy_box_h_range_m=(0.34, 0.34),
            heavy_x_offset_range_m=(0.0, 0.0),
            heavy_y_offset_range_m=(0.0, 0.0),
            heavy_z_fill_offset_range_m=(0.0, 0.0),
            base_inertia_jitter_range=(1.0, 1.0),
        )
        m_b, m_p = 18.699307, 20.0
        c_p = np.array([0.0, 0.0, BACK_CARGO_DECK_TOP_Z_M + 0.17])
        c_exp = (m_b * c0[0] + m_p * c_p) / (m_b + m_p)
        d = c_p - c0[0]
        I_box = np.diag([
            m_p * (0.34**2 + 0.34**2) / 12.0,
            m_p * (0.44**2 + 0.34**2) / 12.0,
            m_p * (0.44**2 + 0.34**2) / 12.0,
        ])
        I_exp = I0_single + I_box + (m_b * m_p / (m_b + m_p)) * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        self.assertAlmostEqual(float(det["new_masses"][0]), m_b + m_p, places=8)
        np.testing.assert_allclose(det["new_coms"][0], c_exp, atol=1e-10)
        np.testing.assert_allclose(det["new_inertias"][0], I_exp, atol=1e-10)
        self.assertGreater(float(det["new_inertias"][0, 0, 0]) / I0_single[0, 0], 8.0)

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


if __name__ == "__main__":
    unittest.main()
