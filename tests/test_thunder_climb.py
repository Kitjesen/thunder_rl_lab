"""Unit tests for Thunder V5 pure-blind high-platform climbing (offline + guarded Isaac/RSL)."""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from thunder_lab3.tasks.climb.config import (
    CLIMB_ANCHOR_COL_COUNT,
    CLIMB_COMMAND_RANGE_CURRICULUM,
    CLIMB_EFFORT_LIMIT_SCALE_RANGE,
    CLIMB_ENTROPY_COEF,
    CLIMB_FRICTION_RANGE,
    CLIMB_FRICTION_SHAPE_JITTER_RANGE,
    CLIMB_HEIGHT_RANGE_M,
    CLIMB_INITIAL_RANGES,
    CLIMB_MAX_INIT_TERRAIN_LEVEL,
    CLIMB_NOSE_WALL_MAX_PENALTY,
    CLIMB_NOSE_WALL_SAFE_MARGIN_M,
    CLIMB_NUM_COLS,
    CLIMB_NUM_ROWS,
    CLIMB_SPAWN_OBLIQUE_YAW_RANGE_DEG,
    CLIMB_SPAWN_STRAIGHT_PROB,
    CLIMB_SPAWN_STRAIGHT_YAW_DEG,
    CLIMB_TASK_ID,
    CLIMB_TEACHER_ENV_RATIO,
    CLIMB_TERRAIN,
    CLIMB_TERRAIN_FRICTION,
    CLIMB_TERRAIN_MAX_COMMANDS,
    CLIMB_WHEEL_LEAD_MARGIN_M,
    apply_straight_command_snap,
    build_box_ring_up_mesh,
    build_stepped_high_platform_mesh,
    clamp_climb_height_scan,
    climb_level_height_m,
    compute_absolute_height_progress,
    compute_active_climb_zone,
    compute_anchor_level_override,
    compute_anti_dodge_lin_vel_exp,
    compute_climb_airborne_misbehavior,
    compute_climb_bilateral_leg_sync_l2,
    compute_climb_heading_error_l2,
    compute_climb_joint_vel_excess_l2,
    compute_climb_lateral_dodge_l2,
    compute_climb_level_updates,
    compute_climb_over_pitch_penalty,
    compute_climb_raw_action_excess_l2,
    compute_climb_rebound_l2,
    compute_climb_torque_saturation_l2,
    compute_climb_vertical_vel_excess_l2,
    compute_climb_wall_stall,
    compute_climb_wheel_height_sync_l2,
    compute_climb_yaw_rate_error_l2,
    compute_front_wheel_lead_l2,
    compute_nose_wall_closing_penalty,
    compute_on_summit_clean,
    compute_phased_contact_force_excess_l1,
    compute_rear_leg_trailing_l2,
    compute_summit_success_pulse,
    detect_front_wheel_wall_touch,
    difficulty_to_row_index,
    sample_climb_spawn_yaw,
    sample_shared_floor_friction,
    select_anchor_columns,
    wrap_angle_pi,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCH_SCRIPT = REPO_ROOT / "scripts" / "rsl_rl" / "launch.py"


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


HAS_RSL_CTS = _has_module("rsl_rl") and _has_module("tensordict")
HAS_GO2 = _has_module("go2_rl_lab")
HAS_ISAAC_CLIMB = HAS_GO2 and _has_module("isaaclab") and _has_module("isaaclab_newton")


class OfflineClimbConfigTests(unittest.TestCase):
    def test_row_heights_and_difficulty_mapping(self):
        self.assertEqual(CLIMB_NUM_ROWS, 14)
        self.assertAlmostEqual(climb_level_height_m(0), CLIMB_HEIGHT_RANGE_M[0], places=6)
        self.assertAlmostEqual(climb_level_height_m(7), 0.80, places=6)
        self.assertAlmostEqual(climb_level_height_m(13), CLIMB_HEIGHT_RANGE_M[1], places=6)
        heights = [climb_level_height_m(r) for r in range(CLIMB_NUM_ROWS)]
        self.assertEqual(heights, sorted(heights))
        for a, b in zip(heights, heights[1:]):
            self.assertAlmostEqual(b - a, 0.10, places=6)
        self.assertEqual(difficulty_to_row_index(0.0), 0)
        self.assertEqual(difficulty_to_row_index(0.999999), CLIMB_NUM_ROWS - 1)

    def test_box_ring_and_stepped_meshes_are_watertight(self):
        size = CLIMB_TERRAIN["size"]
        for height_m in (0.10, 0.35, 0.70, 1.00, 1.40):
            with self.subTest(mesh="box_ring_up", height_m=height_m):
                mesh, origin = build_box_ring_up_mesh(size=size, platform_width=4.0, wall_height=height_m)
                self.assertTrue(mesh.is_watertight)
                self.assertGreater(float(mesh.volume), 10.0)
                self.assertAlmostEqual(float(mesh.bounds[0, 2]), -0.5, places=6)
                self.assertAlmostEqual(float(mesh.bounds[1, 2]), height_m, places=6)
                np.testing.assert_allclose(origin, [0.5 * size[0], 0.5 * size[1], 0.0], atol=1e-9)

            with self.subTest(mesh="stepped_high_platform", height_m=height_m):
                mesh, origin = build_stepped_high_platform_mesh(size=size, platform_width=4.0, total_height=height_m)
                self.assertTrue(mesh.is_watertight)
                self.assertGreater(float(mesh.volume), 10.0)
                self.assertAlmostEqual(float(mesh.bounds[0, 2]), -0.5, places=6)
                self.assertAlmostEqual(float(mesh.bounds[1, 2]), height_m, places=6)
                z_vals = np.unique(np.round(mesh.vertices[:, 2], 4))
                self.assertIn(round(0.5 * height_m, 4), z_vals)
                np.testing.assert_allclose(origin, [0.5 * size[0], 0.5 * size[1], 0.0], atol=1e-9)

    def test_critic_height_clamp_bitexact_up_to_96cm_and_resolves_156cm(self):
        # Sensor height delta formula: (pos_z ~ 0.46) - ray_hit_z - 0.50
        raw_low = torch.tensor([[-0.96, -0.50, -0.04, 0.25, 1.40]])
        torch.testing.assert_close(clamp_climb_height_scan(raw_low), raw_low.clamp(-1.0, 1.0))

        # Above 96 cm up to 156 cm, standard (-1, 1) saturates while (-1.6, 1.0) stays strictly ordered
        raw_tall = torch.tensor([[-1.04, -1.24, -1.54]])  # ~100 cm, ~120 cm, ~150 cm walls
        clamped = clamp_climb_height_scan(raw_tall)
        torch.testing.assert_close(clamped, raw_tall)
        self.assertGreater(float(clamped[0, 0]), float(clamped[0, 1]))
        self.assertGreater(float(clamped[0, 1]), float(clamped[0, 2]))

    def test_straight_command_snap_and_anti_dodge_tracking(self):
        cmds = torch.tensor([[0.8, 0.2, 0.4], [0.05, 0.2, 0.4], [0.8, -0.2, -0.4]])
        rand_u = torch.tensor([0.1, 0.1, 0.9])
        snapped = apply_straight_command_snap(cmds, straight_prob=0.40, rand_u=rand_u)
        torch.testing.assert_close(snapped[0], torch.tensor([0.8, 0.0, 0.0]))
        torch.testing.assert_close(snapped[1], cmds[1])
        torch.testing.assert_close(snapped[2], cmds[2])

        # Facing desired_yaw=0, moving pure sideways (vy_w = 0.8) while body turned 90 deg:
        # body-frame looks fine on flat, world-frame exposes dodge on heading-locked climb tile.
        lin_vel_b = torch.tensor([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]])
        lin_vel_w = torch.tensor([[0.0, 0.8, 0.0], [0.0, 0.8, 0.0]])
        cmd_xy = torch.tensor([[0.8, 0.0], [0.8, 0.0]])
        desired_yaw = torch.tensor([0.0, 0.0])
        locked = torch.tensor([True, False])
        track = compute_anti_dodge_lin_vel_exp(lin_vel_b, lin_vel_w, cmd_xy, desired_yaw, locked, std=0.5)
        self.assertAlmostEqual(float(track[1]), 1.0, places=5)
        self.assertLess(float(track[0]), 0.1)

    def test_climb_spawn_yaw_distribution_straight_and_oblique(self):
        torch.manual_seed(0)
        yaws = sample_climb_spawn_yaw(
            20000,
            straight_prob=CLIMB_SPAWN_STRAIGHT_PROB,
            straight_yaw_deg=CLIMB_SPAWN_STRAIGHT_YAW_DEG,
            oblique_yaw_range_deg=CLIMB_SPAWN_OBLIQUE_YAW_RANGE_DEG,
        )
        self.assertEqual(yaws.shape, (20000,))
        self.assertTrue(bool(((yaws >= -torch.pi - 1e-5) & (yaws <= torch.pi + 1e-5)).all()))

        cardinal = torch.round(yaws / (0.5 * torch.pi)) * (0.5 * torch.pi)
        rel = wrap_angle_pi(yaws - cardinal)
        abs_deg = rel.abs() * (180.0 / torch.pi)

        straight_frac = float((abs_deg <= 3.01).float().mean())
        oblique_frac = float(((abs_deg >= 9.99) & (abs_deg <= 35.01)).float().mean())
        self.assertAlmostEqual(straight_frac, 0.40, delta=0.03)
        self.assertAlmostEqual(oblique_frac, 0.60, delta=0.03)
        self.assertEqual(int(((abs_deg > 3.01) & (abs_deg < 9.99)).sum()), 0)
        self.assertEqual(int((abs_deg > 35.01).sum()), 0)

        oblique_rel = rel[abs_deg >= 9.99]
        self.assertAlmostEqual(float((oblique_rel > 0.0).float().mean()), 0.50, delta=0.04)

        quad = torch.remainder(torch.round(cardinal / (0.5 * torch.pi)).long(), 4)
        counts = torch.bincount(quad, minlength=4).float() / 20000.0
        for p in counts.tolist():
            self.assertAlmostEqual(p, 0.25, delta=0.03)

    def test_convex_height_progress_blocks_wall_leaning(self):
        dz = torch.tensor([0.30, 0.90])
        target_h = torch.tensor([0.90, 0.90])
        is_climb = torch.tensor([True, True])
        upright = torch.tensor([True, True])
        score = compute_absolute_height_progress(dz, target_h, is_climb, upright)
        # At dz=0.30 on 0.90 wall, convex factor (1/3) reduces score 3x: (0.3/0.5)*(1/3) = 0.20 vs full 1.80
        self.assertAlmostEqual(float(score[0]), 0.20, places=5)
        self.assertAlmostEqual(float(score[1]), 1.80, places=5)

    def test_summit_success_pulse_guards_10cm_pit_and_discounts_recoil_pause(self):
        # Critical Thunder regression: at 10 cm box in z=0 pit, root_z=0.4606 >= 0.10 + 0.22.
        # belly_on_summit=False MUST suppress false step-0 summit pulse; True allows trigger once.
        root_z = torch.tensor([0.4606, 0.5606, 1.4606, 1.4606, 1.4606])
        origin_z = torch.zeros(5)
        target_h = torch.tensor([0.10, 0.10, 0.80, 0.90, 0.90])
        is_climb = torch.ones(5, dtype=torch.bool)
        gravity_b = torch.tensor([[0.0, 0.0, -1.0]] * 5)
        already = torch.tensor([False, False, True, False, False])
        belly = torch.tensor([False, True, True, True, True])
        recoil = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.25])
        pause = torch.tensor([0.0, 0.0, 0.0, 0.05, 0.50])

        pulse, updated = compute_summit_success_pulse(
            root_z=root_z,
            origin_z=origin_z,
            target_h=target_h,
            is_climb=is_climb,
            gravity_b=gravity_b,
            already_reached=already,
            belly_on_summit=belly,
            wall_recoil_m=recoil,
            recoil_decay_m=torch.tensor([0.05, 0.05, 0.05, 0.12, 0.12]),
            recoil_min_scale=torch.tensor([0.25, 0.25, 0.25, 0.45, 0.45]),
            height_bonus_slope=0.60,
            wall_pause_s=pause,
        )
        self.assertEqual(float(pulse[0]), 0.0)
        self.assertFalse(bool(updated[0]))
        self.assertAlmostEqual(float(pulse[1]), 1.0, places=5)
        self.assertTrue(bool(updated[1]))
        self.assertEqual(float(pulse[2]), 0.0)  # already reached -> one-time only
        self.assertGreater(float(pulse[3]), float(pulse[4]))  # recoil + long base pause discounted
        self.assertAlmostEqual(float(pulse[3]), 1.0 + 0.60 * (0.90 - 0.50) / 0.50, places=5)

    def test_on_summit_clean_and_active_climb_zone(self):
        root_z = torch.tensor([0.4606, 0.55])
        origin_z = torch.zeros(2)
        target_h = torch.tensor([0.10, 0.10])
        is_climb = torch.ones(2, dtype=torch.bool)
        gravity_b = torch.tensor([[0.0, 0.0, -1.0]] * 2)
        clean = compute_on_summit_clean(
            root_z,
            origin_z,
            target_h,
            is_climb,
            gravity_b,
            belly_on_summit=torch.tensor([False, True]),
        )
        self.assertEqual(float(clean[0]), 0.0)
        self.assertGreater(float(clean[1]), 0.9)

        zone = compute_active_climb_zone(
            is_climb=torch.tensor([True, True, True, False]),
            on_summit=torch.tensor([False, True, False, False]),
            dz=torch.tensor([0.0, 0.5, 0.2, 0.0]),
            local_terrain_span=torch.tensor([0.0, 0.2, 0.0, 0.2]),
        )
        self.assertEqual(zone.tolist(), [False, False, True, False])

    def test_anti_exploit_penalties_and_thunder_mirrored_bilateral_sync(self):
        lin_vel_w = torch.tensor([[-0.30, 0.0, 0.0], [0.8, 0.0, 0.0]])
        cmd_xy = torch.tensor([[0.8, 0.0], [0.8, 0.0]])
        desired_yaw = torch.zeros(2)
        rebound = compute_climb_rebound_l2(lin_vel_w, cmd_xy, desired_yaw, torch.tensor([True, True]))
        self.assertGreater(float(rebound[0]), 0.0)
        self.assertEqual(float(rebound[1]), 0.0)

        dodge = compute_climb_lateral_dodge_l2(
            torch.tensor([[0.2, 0.55, 0.0]]), cmd_xy[:1], desired_yaw[:1], torch.tensor([True])
        )
        self.assertGreater(float(dodge[0]), 0.0)

        stall = compute_climb_wall_stall(
            torch.tensor([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [0.15, 0.0, 0.15]]),
            torch.tensor([[0.8, 0.0], [0.8, 0.0], [0.8, 0.0]]),
            torch.zeros(3),
            dz=torch.tensor([0.02, 0.02, 0.04]),
            in_climb_zone=torch.tensor([True, True, True]),
        )
        self.assertAlmostEqual(float(stall[0]), 1.0, places=5)
        self.assertEqual(float(stall[1]), 0.0)
        self.assertGreater(float(stall[2]), 0.35)

        # Thunder URDF mirrors L/R flexion with opposite signs (q_R + q_L == 0):
        # Columns: [fr_t, fl_t, rr_t, rl_t, fr_c, fl_c, rr_c, rl_c]
        tc_pos = torch.tensor(
            [
                [-0.80, 0.80, -0.75, 0.75, 1.55, -1.55, 1.50, -1.50],  # symmetric -> 0
                [-1.20, 0.20, -0.75, 0.75, 1.55, -1.55, 1.50, -1.50],  # scissoring front thighs -> penalized
            ]
        )
        sync = compute_climb_bilateral_leg_sync_l2(tc_pos, torch.tensor([True, True]))
        self.assertEqual(float(sync[0]), 0.0)
        self.assertGreater(float(sync[1]), 0.3)

        excess = compute_climb_joint_vel_excess_l2(torch.tensor([[15.0, -4.0]]), torch.tensor([True]))
        self.assertAlmostEqual(float(excess[0]), 25.0, places=5)

    def test_climb_v2_1_wheel_first_phased_contacts_and_sync_guards(self):
        # 1. Angle wrapping across +-pi boundary
        wrapped = wrap_angle_pi(torch.tensor([0.0, torch.pi + 0.25, -torch.pi - 0.25]))
        self.assertAlmostEqual(float(wrapped[0]), 0.0, places=6)
        self.assertAlmostEqual(float(wrapped[1]), -torch.pi + 0.25, places=5)
        self.assertAlmostEqual(float(wrapped[2]), torch.pi - 0.25, places=5)

        # 2. Absolute heading error penalty on locked climb tiles only
        heading_err = compute_climb_heading_error_l2(
            heading_w=torch.tensor([0.02, 0.35, 0.50]),
            desired_yaw=torch.zeros(3),
            is_heading_locked=torch.tensor([True, True, False]),
            deadband_rad=0.06,
        )
        self.assertEqual(float(heading_err[0]), 0.0)
        self.assertAlmostEqual(float(heading_err[1]), 0.29 ** 2, places=5)
        self.assertEqual(float(heading_err[2]), 0.0)

        # 3. Observable IMU yaw-rate error penalty on locked climb tiles
        yaw_rate_err = compute_climb_yaw_rate_error_l2(
            ang_vel_z=torch.tensor([0.05, 0.48, 0.60]),
            cmd_wz=torch.zeros(3),
            is_heading_locked=torch.tensor([True, True, False]),
            deadband_rad_s=0.08,
        )
        self.assertEqual(float(yaw_rate_err[0]), 0.0)
        self.assertAlmostEqual(float(yaw_rate_err[1]), 0.40 ** 2, places=5)
        self.assertEqual(float(yaw_rate_err[2]), 0.0)

        # 4. Front-wheel lead under rotated heading: nominal X-stance (+0.4628 m) pays 0.0, tucked penalized
        wheel_rel_xy = torch.tensor(
            [
                [[0.0, 0.3628], [0.0, 0.3628]],  # nominal X-stance tip = 0.4628 >= 0.461 -> 0 penalty
                [[0.0, 0.260], [0.0, 0.260]],    # tucked tip = 0.360 -> deficit 0.101 -> penalized
                [[0.0, 0.260], [0.0, 0.260]],    # inactive approach -> 0
            ]
        )
        lead_pen = compute_front_wheel_lead_l2(
            wheel_rel_xy=wheel_rel_xy,
            heading_w=torch.full((3,), 0.5 * torch.pi),
            active_approach=torch.tensor([True, True, False]),
            lead_margin_m=0.020,
        )
        self.assertEqual(float(lead_pen[0]), 0.0)
        self.assertAlmostEqual(float(lead_pen[1]), 2.0 * (0.461 - 0.360) ** 2, places=5)
        self.assertEqual(float(lead_pen[2]), 0.0)

        # v2.6 default 55 mm wheel lead margin: nominal 0.4628 m tip is penalized; 0.498 m tip pays 0.0
        self.assertAlmostEqual(CLIMB_WHEEL_LEAD_MARGIN_M, 0.055, places=6)
        wheel_v26 = torch.tensor(
            [
                [[0.0, 0.3628], [0.0, 0.3628]],  # tip 0.4628 < 0.496 -> penalized
                [[0.0, 0.3980], [0.0, 0.3980]],  # tip 0.4980 >= 0.496 -> 0.0
            ]
        )
        lead_v26 = compute_front_wheel_lead_l2(
            wheel_rel_xy=wheel_v26,
            heading_w=torch.full((2,), 0.5 * torch.pi),
            active_approach=torch.tensor([True, True]),
        )
        self.assertAlmostEqual(float(lead_v26[0]), 2.0 * (0.496 - 0.4628) ** 2, places=5)
        self.assertEqual(float(lead_v26[1]), 0.0)

        # 5. L/R wheel height sync inside the active climb zone
        wheel_z = torch.tensor(
            [
                [0.45, 0.43, 0.10, 0.10],  # 2 cm split <= 3 cm deadband -> 0
                [0.50, 0.27, 0.10, 0.10],  # 23 cm front split -> (0.23 - 0.03)^2 = 0.04
                [0.50, 0.27, 0.10, 0.10],  # flat outside climb zone -> 0
            ]
        )
        height_sync = compute_climb_wheel_height_sync_l2(
            wheel_z=wheel_z,
            in_climb_zone=torch.tensor([True, True, False]),
            deadband_m=0.03,
            rear_scale=0.85,
        )
        self.assertEqual(float(height_sync[0]), 0.0)
        self.assertAlmostEqual(float(height_sync[1]), 0.04, places=5)
        self.assertEqual(float(height_sync[2]), 0.0)

        # 6. Phased, capped contact force excess: strict low approach vs relaxed mid-climb
        forces = torch.tensor(
            [
                [[[50.0, 0.0, 0.0]]],    # below low 60 N threshold -> 0
                [[[1500.0, 0.0, 0.0]]],  # low approach 1500 N -> capped at 500 N
                [[[1500.0, 0.0, 0.0]]],  # mid-climb 1500 N -> capped at 500 N * (1/3)
            ]
        )
        force_excess = compute_phased_contact_force_excess_l1(
            forces,
            low_threshold_n=60.0,
            ascent_threshold_n=200.0,
            is_mid_climb=torch.tensor([False, False, True]),
            low_max_excess_n=500.0,
            ascent_max_excess_n=500.0,
            ascent_scale=1.0 / 3.0,
        )
        self.assertEqual(float(force_excess[0]), 0.0)
        self.assertAlmostEqual(float(force_excess[1]), 500.0, places=5)
        self.assertAlmostEqual(float(force_excess[2]), 500.0 / 3.0, places=4)

        # 7. Default summit pulse does not discount world yaw, while relaxed on_summit_clean allows moderate yaw
        default_pulse, _ = compute_summit_success_pulse(
            root_z=torch.tensor([1.0, 1.0]),
            origin_z=torch.zeros(2),
            target_h=torch.tensor([0.70, 0.70]),
            is_climb=torch.ones(2, dtype=torch.bool),
            gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * 2),
            already_reached=torch.zeros(2, dtype=torch.bool),
            yaw_err_rad=torch.tensor([0.0, 0.60]),
        )
        self.assertAlmostEqual(float(default_pulse[0]), float(default_pulse[1]), places=5)

        clean_yaw = compute_on_summit_clean(
            root_z=torch.tensor([1.16, 1.16]),
            origin_z=torch.zeros(2),
            target_h=torch.tensor([0.70, 0.70]),
            is_climb=torch.ones(2, dtype=torch.bool),
            gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * 2),
            yaw_err_rad=torch.tensor([0.0, 0.35]),
        )
        self.assertGreater(float(clean_yaw[0]), 0.99)
        self.assertGreater(float(clean_yaw[1]), 0.55)

        # 8. Rear-leg trailing penalty respects X-stance mirror signs and ignores forward reach / small swing
        rear_default = torch.tensor([[0.93, -0.93]] * 4)
        rear_pos = torch.tensor(
            [
                [0.93, -0.93],
                [0.80, -0.80],
                [1.31, -1.29],
                [1.31, -1.29],
            ]
        )
        trailing = compute_rear_leg_trailing_l2(
            rear_thigh_pos=rear_pos,
            rear_thigh_default=rear_default,
            apply_scale=torch.tensor([1.0, 1.0, 1.0, 0.25]),
        )
        self.assertEqual(float(trailing[0]), 0.0)
        self.assertEqual(float(trailing[1]), 0.0)
        self.assertGreater(float(trailing[2]), 0.20)
        self.assertAlmostEqual(float(trailing[3]), 0.25 * float(trailing[2]), places=5)

        # 9. Summit pulse discounts severe chassis/leg wall impacts, and on_summit_clean gates rear drag
        impact_pulse, _ = compute_summit_success_pulse(
            root_z=torch.tensor([1.0, 1.0, 1.0]),
            origin_z=torch.zeros(3),
            target_h=torch.tensor([0.70, 0.70, 0.70]),
            is_climb=torch.ones(3, dtype=torch.bool),
            gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * 3),
            already_reached=torch.zeros(3, dtype=torch.bool),
            peak_base_impact_n=torch.tensor([120.0, 3500.0, 120.0]),
            peak_leg_impact_n=torch.tensor([100.0, 100.0, 2000.0]),
        )
        self.assertGreater(float(impact_pulse[0]), float(impact_pulse[2]))
        self.assertGreater(float(impact_pulse[2]), float(impact_pulse[1]))

        clean_rear = compute_on_summit_clean(
            root_z=torch.tensor([1.16, 1.16]),
            origin_z=torch.zeros(2),
            target_h=torch.tensor([0.70, 0.70]),
            is_climb=torch.ones(2, dtype=torch.bool),
            gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * 2),
            rear_drag_rad=torch.tensor([0.05, 0.35]),
        )
        self.assertGreater(float(clean_rear[0]), 0.99)
        self.assertLess(float(clean_rear[1]), 0.15)

        # 10. Jump-friendly airborne misbehavior & vertical velocity penalties, plus single-jump summit grace
        wheel_f = torch.tensor(
            [
                [2.0, 1.0, 0.0, 0.0],    # 0 wheels, clean tucked upward/forward jump -> 0
                [40.0, 2.0, 1.0, 0.0],   # 1 wheel grounded push-off with high leg vel -> 0
                [2.0, 1.0, 0.0, 0.0],    # 0 wheels, mid-air drop (vz=-0.65) -> penalized
                [2.0, 1.0, 0.0, 0.0],    # 0 wheels, mid-air backward drift (vx=-0.55) -> penalized
                [2.0, 1.0, 0.0, 0.0],    # 0 wheels, mid-air leg flailing (|dq|=13) -> penalized
                [0.0, 0.0, 0.0, 0.0],    # outside climb zone -> 0
            ]
        )
        lin_vel_w = torch.tensor(
            [
                [0.50, 0.0, 1.80],
                [0.50, 0.0, 1.20],
                [0.20, 0.0, -0.65],
                [-0.55, 0.0, 0.10],
                [0.30, 0.0, 0.50],
                [-0.55, 0.0, -0.65],
            ]
        )
        leg_dq = torch.tensor(
            [
                [4.0] * 12,
                [14.0] * 12,
                [2.0] * 12,
                [2.0] * 12,
                [13.0, -13.0, 13.0, -13.0] + [0.0] * 8,
                [13.0] * 12,
            ]
        )
        air_pen = compute_climb_airborne_misbehavior(
            wheel_forces_n=wheel_f,
            lin_vel_w=lin_vel_w,
            cmd_xy=torch.tensor([[0.85, 0.0]] * 6),
            desired_yaw=torch.zeros(6),
            leg_joint_vel=leg_dq,
            in_climb_zone=torch.tensor([True, True, True, True, True, False]),
        )
        self.assertEqual(float(air_pen[0]), 0.0)
        self.assertEqual(float(air_pen[1]), 0.0)
        self.assertGreater(float(air_pen[2]), 4.0)
        self.assertGreater(float(air_pen[3]), 3.0)
        self.assertGreater(float(air_pen[4]), 5.0)
        self.assertEqual(float(air_pen[5]), 0.0)

        vz_pen = compute_climb_vertical_vel_excess_l2(
            torch.tensor([2.05, 2.75, -0.85, 2.75]),
            torch.tensor([True, True, True, False]),
        )
        self.assertEqual(float(vz_pen[0]), 0.0)
        self.assertAlmostEqual(float(vz_pen[1]), (2.75 - 2.25) ** 2, places=5)
        self.assertAlmostEqual(float(vz_pen[2]), 4.0 * (0.85 - 0.15) ** 2, places=5)
        self.assertEqual(float(vz_pen[3]), 0.0)

        air_pulse, _ = compute_summit_success_pulse(
            root_z=torch.tensor([1.0, 1.0, 1.0]),
            origin_z=torch.zeros(3),
            target_h=torch.tensor([0.70, 0.70, 0.70]),
            is_climb=torch.ones(3, dtype=torch.bool),
            gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * 3),
            already_reached=torch.zeros(3, dtype=torch.bool),
            climb_airborne_s=torch.tensor([0.00, 0.20, 0.70]),
        )
        self.assertAlmostEqual(float(air_pulse[1]) / float(air_pulse[0]), 1.0, places=5)
        self.assertGreater(float(air_pulse[0]), float(air_pulse[2]))
        self.assertAlmostEqual(float(air_pulse[2]) / float(air_pulse[0]), 0.45, places=3)

    def test_curriculum_promotion_demotion_and_anchor_columns(self):
        up, down = compute_climb_level_updates(
            max_z_gain=torch.tensor([0.86, 0.70, 0.50, 0.90]),
            target_height=torch.tensor([1.00, 1.00, 1.00, 1.00]),
            is_climb_tile=torch.tensor([True, True, True, True]),
            terminated=torch.tensor([False, False, False, True]),
            maximum_distance=torch.zeros(4),
            terrain_length=12.0,
            projected_move_distance=torch.full((4,), 2.0),
            commanded_move_distance=torch.full((4,), 2.0),
        )
        self.assertEqual(up.tolist(), [True, False, False, False])
        self.assertEqual(down.tolist(), [False, False, True, True])

        anchors = select_anchor_columns(
            ("box_ring_up", "stepped_high_platform", "flat"),
            (CLIMB_TERRAIN["box_ring_up_proportion"], CLIMB_TERRAIN["stepped_high_platform_proportion"], CLIMB_TERRAIN["flat_proportion"]),
            num_cols=CLIMB_NUM_COLS,
            anchor_count=CLIMB_ANCHOR_COL_COUNT,
        )
        self.assertEqual(anchors, [0, 1, 2])
        overridden = compute_anchor_level_override(
            torch.tensor([34, 34, 34]),
            torch.tensor([True, False, True]),
            torch.tensor([5, 5, 40]),
            max_anchor_row=28,
        )
        self.assertEqual(overridden.tolist(), [5, 34, 28])

    def test_launch_cli_climb_task_and_guards(self):
        def run_plan(*args: str, ok: bool = True) -> dict | None:
            proc = subprocess.run(
                [sys.executable, str(LAUNCH_SCRIPT), *args, "--urdf", "robot.urdf"],
                capture_output=True,
                text=True,
            )
            if ok:
                self.assertEqual(proc.returncode, 0, proc.stderr)
                return json.loads(proc.stdout)
            self.assertNotEqual(proc.returncode, 0)
            return None

        warm = run_plan(
            "train",
            "--task",
            CLIMB_TASK_ID,
            "--updates",
            "5000",
            "--warmstart",
            "--checkpoint",
            "model_5000.pt",
            "--prior-updates",
            "32011",
            "--warmstart-min-std",
            "0.55",
            "--run-name",
            "thunder-v5-climb-v1",
        )
        assert warm is not None
        self.assertEqual(warm["task"], CLIMB_TASK_ID)
        self.assertIn(CLIMB_TASK_ID, warm["argv"])
        self.assertEqual(warm["prior_updates"], 32011)
        self.assertEqual(warm["warmstart_min_std"], 0.55)

        play_max = run_plan(
            "play",
            "--task",
            CLIMB_TASK_ID,
            "--checkpoint",
            "model_500.pt",
            "--terrain",
            "box_ring_up",
            "--level",
            "13",
        )
        assert play_max is not None
        self.assertEqual(play_max["play_terrain"], "box_ring_up")
        self.assertEqual(play_max["play_fixed_level"], 13)

        run_plan("play", "--task", CLIMB_TASK_ID, "--checkpoint", "m.pt", "--terrain", "stepped_high_platform", "--level", "7")
        run_plan("play", "--task", CLIMB_TASK_ID, "--checkpoint", "m.pt", "--terrain", "box_ring_up", "--level", "14", ok=False)
        run_plan("play", "--task", CLIMB_TASK_ID, "--checkpoint", "m.pt", "--terrain", "stairs_up", ok=False)
        run_plan("play", "--checkpoint", "m.pt", "--terrain", "stairs_up", "--level", "10", ok=False)
        run_plan("play", "--checkpoint", "m.pt", "--terrain", "box_ring_up", ok=False)
        run_plan("play", "--task", CLIMB_TASK_ID, "--checkpoint", "m.pt", "--legacy", ok=False)
        run_plan("train", "--task", CLIMB_TASK_ID, "--updates", "2", "--env-override", "gradual_boxes=true", ok=False)

    def test_nose_wall_closing_barrier_and_touch_detection(self):
        def pitch_up_quat(deg: float) -> list[float]:
            a = math.radians(deg)
            return [math.cos(-0.5 * a), 0.0, math.sin(-0.5 * a), 0.0]

        root_pos = torch.tensor(
            [
                [0.880, 0.0, 0.433],  # t=1.280 s: ~79 mm gap, penalty=0
                [0.962, 0.0, 0.503],  # t=1.440 s: ~11 mm gap, vx=0.76 -> penalty ~1.63
                [0.958, 0.0, 0.503],  # vertical climb at 15 mm gap, vx=0 -> penalty=0
                [1.119, 0.0, 0.709],  # t=1.870 s, 51.3 deg pitch: box_4 leads box_3
                [1.020, 0.0, 0.720],  # above 60 cm wall -> no z clip, penalty=0
            ],
            dtype=torch.float32,
        )
        root_quat = torch.tensor(
            [
                pitch_up_quat(1.0),
                pitch_up_quat(14.2),
                pitch_up_quat(14.2),
                pitch_up_quat(51.3),
                pitch_up_quat(20.0),
            ],
            dtype=torch.float32,
        )
        lin_vel = torch.tensor(
            [
                [0.67, 0.0, 0.06],
                [0.76, 0.0, 0.60],
                [0.00, 0.0, 0.80],
                [0.30, 0.0, 0.30],
                [0.60, 0.0, 0.60],
            ],
            dtype=torch.float32,
        )
        ang_vel = torch.zeros_like(lin_vel)
        origins = torch.zeros_like(lin_vel)
        wall_r = torch.full((5,), 1.40)
        wall_z_lo = torch.zeros(5)
        wall_z_hi = torch.tensor([0.80, 0.80, 0.80, 1.40, 0.60])
        wall_face = torch.zeros(5, dtype=torch.long)
        active = torch.ones(5, dtype=torch.bool)

        pen, min_gap, clipped = compute_nose_wall_closing_penalty(
            root_pos,
            root_quat,
            lin_vel,
            ang_vel,
            origins,
            wall_r,
            wall_z_lo,
            wall_z_hi,
            wall_face,
            active,
            safe_margin_m=0.010,
            max_penalty=2.0,
        )
        self.assertAlmostEqual(float(min_gap[0]), 0.079, places=2)
        self.assertEqual(float(pen[0]), 0.0)
        self.assertAlmostEqual(float(min_gap[1]), 0.011, places=2)
        self.assertGreater(float(pen[1]), 1.50)
        self.assertAlmostEqual(float(pen[1]), 1.63, delta=0.10)
        self.assertEqual(float(pen[2]), 0.0)
        self.assertAlmostEqual(float(min_gap[3]), 0.0024, places=3)
        self.assertGreater(float(pen[3]), 0.50)
        self.assertFalse(bool(clipped[4]))
        self.assertEqual(float(pen[4]), 0.0)

        # v2.6 defaults (safe_margin_m=0.020, max_penalty=3.0) tighten closing barrier
        self.assertAlmostEqual(CLIMB_NOSE_WALL_SAFE_MARGIN_M, 0.020, places=6)
        self.assertAlmostEqual(CLIMB_NOSE_WALL_MAX_PENALTY, 3.0, places=6)
        pen_v26, _, _ = compute_nose_wall_closing_penalty(
            root_pos, root_quat, lin_vel, ang_vel, origins, wall_r, wall_z_lo, wall_z_hi, wall_face, active
        )
        self.assertEqual(float(pen_v26[0]), 0.0)
        self.assertGreater(float(pen_v26[1]), float(pen[1]))
        self.assertGreater(float(pen_v26[1]), 1.80)
        # At 15 mm static gap (vx=0), safe_margin_m=20 mm softly nudges (~0.126), well below high-speed closing.
        self.assertAlmostEqual(float(pen_v26[2]), 0.126, delta=0.02)
        self.assertEqual(float(pen_v26[4]), 0.0)

        # Front-wheel cardinal + oblique + stepped stage touch detection
        origins_t = torch.zeros(7, 3)
        wall_meta = torch.tensor(
            [
                [1.0, 1.40, 0.80, 0.0, 0.0],   # +X wall
                [1.0, 1.40, 0.80, 0.0, 0.0],   # -X wall
                [1.0, 1.40, 0.80, 0.0, 0.0],   # +Y wall
                [1.0, 1.40, 0.80, 0.0, 0.0],   # -Y wall
                [1.0, 1.40, 0.80, 0.0, 0.0],   # oblique one-wheel touch (+X)
                [2.0, 1.40, 0.70, 2.45, 1.40], # stepped mid-tread quiet
                [2.0, 1.40, 0.70, 2.45, 1.40], # stepped stage 1 re-arm
            ],
            dtype=torch.float32,
        )
        wheel_pos = torch.tensor(
            [
                [[1.30, -0.25, 0.11], [1.30, 0.25, 0.11]],
                [[-1.30, -0.25, 0.11], [-1.30, 0.25, 0.11]],
                [[-0.25, 1.30, 0.11], [0.25, 1.30, 0.11]],
                [[-0.25, -1.30, 0.11], [0.25, -1.30, 0.11]],
                [[1.15, -0.25, 0.11], [1.30, 0.20, 0.11]],
                [[1.80, -0.25, 0.807], [1.80, 0.25, 0.807]],
                [[2.35, -0.25, 0.807], [2.35, 0.25, 0.807]],
            ],
            dtype=torch.float32,
        )
        wheel_force = torch.tensor(
            [
                [50.0, 50.0],
                [50.0, 50.0],
                [50.0, 50.0],
                [50.0, 50.0],
                [0.0, 40.0],
                [50.0, 50.0],
                [50.0, 50.0],
            ],
            dtype=torch.float32,
        )
        touched, stages, faces = detect_front_wheel_wall_touch(wheel_pos, wheel_force, origins_t, wall_meta)
        self.assertEqual(touched.tolist(), [True, True, True, True, True, False, True])
        self.assertEqual(stages[[0, 1, 2, 3, 4, 6]].tolist(), [0, 0, 0, 0, 0, 1])
        self.assertEqual(faces[[0, 1, 2, 3, 4, 6]].tolist(), [0, 1, 2, 3, 0, 0])

    def test_v2_6_sim2real_torque_saturation_and_dual_std_tracking(self):
        # 1. Fixed-margin DC motor torque-speed saturation envelope (stall=120 Nm, leg_margin=24 Nm, wheel=17 Nm, wheel_margin=3.4 Nm)
        # Row 0: at rest (dq=0), +96 Nm = 0.80*120, wheel 13.6 Nm = 0.80*17 -> 0.0
        # Row 1: dq=+8.74 rad/s -> max_leg = 60 Nm (soft=48), min_leg = -120 Nm (soft=-96):
        #        +54 Nm exceeds 48 Nm by 6 Nm -> (6/24)^2 = 0.0625; -54 Nm stays inside 96 Nm -> 0.0
        # Row 2: wheel at 17.0 Nm -> ((17.0 - 13.6) / 3.4)^2 = 1.0
        # Row 3: high-speed leg vel (17.5 rad/s -> max_leg=0) with 40 Nm residual torque is capped at max_excess^2 = 2.25
        leg_torques = torch.zeros(4, 12)
        leg_vel = torch.zeros(4, 12)
        wheel_torques = torch.zeros(4, 4)

        leg_torques[0, 0] = 96.0
        wheel_torques[0, 0] = 13.6

        leg_vel[1, 0] = 8.74
        leg_torques[1, 0] = 54.0
        leg_vel[1, 1] = 8.74
        leg_torques[1, 1] = -54.0

        wheel_torques[2, 0] = 17.0

        leg_vel[3, 0] = 17.5
        leg_torques[3, 0] = 40.0

        sat = compute_climb_torque_saturation_l2(leg_torques, leg_vel, wheel_torques)
        self.assertAlmostEqual(float(sat[0]), 0.0, places=5)
        self.assertAlmostEqual(float(sat[1]), ((54.0 - 48.0) / 24.0) ** 2, places=5)
        self.assertAlmostEqual(float(sat[2]), 1.0, places=5)
        self.assertAlmostEqual(float(sat[3]), 2.25, places=5)

        # 2. Dual-std anti-dodge linear velocity tracking: sharper std=0.25 outside active climb zone
        lin_vel_b = torch.tensor([[0.50, 0.0, 0.0], [0.50, 0.0, 0.0]])
        lin_vel_w = torch.tensor([[0.50, 0.0, 0.0], [0.50, 0.0, 0.0]])
        cmd_xy = torch.tensor([[0.85, 0.0], [0.85, 0.0]])
        desired_yaw = torch.zeros(2)
        locked = torch.tensor([True, True])
        in_zone = torch.tensor([True, False])
        track = compute_anti_dodge_lin_vel_exp(
            lin_vel_b, lin_vel_w, cmd_xy, desired_yaw, locked, std=0.5, in_climb_zone=in_zone, flat_std=0.25
        )
        err = (0.85 - 0.50) ** 2
        self.assertAlmostEqual(float(track[0]), math.exp(-err / (0.5 ** 2)), places=5)
        self.assertAlmostEqual(float(track[1]), math.exp(-err / (0.25 ** 2)), places=5)
        self.assertGreater(float(track[0]), float(track[1]))

    def test_v2_7_focused_1mps_over_pitch_and_raw_action_guards(self):
        props = (
            CLIMB_TERRAIN["box_ring_up_proportion"],
            CLIMB_TERRAIN["stepped_high_platform_proportion"],
            CLIMB_TERRAIN["flat_proportion"],
        )
        self.assertEqual(props, (0.5625, 0.3125, 0.125))
        self.assertAlmostEqual(sum(props), 1.0, places=9)
        self.assertEqual(
            select_anchor_columns(
                ("box_ring_up", "stepped_high_platform", "flat"),
                props,
                num_cols=CLIMB_NUM_COLS,
                anchor_count=CLIMB_ANCHOR_COL_COUNT,
            ),
            [0, 1, 2],
        )

        self.assertEqual(CLIMB_INITIAL_RANGES["lin_vel_x"], (-0.8, 1.0))
        for stage in CLIMB_COMMAND_RANGE_CURRICULUM:
            self.assertLessEqual(stage["lin_vel_x"][1], 1.0)
        self.assertEqual(CLIMB_TERRAIN_MAX_COMMANDS["flat"]["lin_vel_x"], (-0.8, 1.0))

        # Nose-up rearing angles -> gravity_b = [-sin(theta), 0, -cos(theta)]
        angles_deg = (0.0, 78.0, -30.0, 82.0, 95.0, 95.0)
        gravity_b = torch.tensor(
            [[-math.sin(math.radians(a)), 0.0, -math.cos(math.radians(a))] for a in angles_deg],
            dtype=torch.float32,
        )
        in_climb = torch.tensor([True, True, True, True, True, False])
        over_pen = compute_climb_over_pitch_penalty(gravity_b, in_climb)
        self.assertEqual(float(over_pen[0]), 0.0)
        self.assertAlmostEqual(float(over_pen[1]), 0.0, places=6)
        self.assertEqual(float(over_pen[2]), 0.0)
        self.assertGreater(float(over_pen[3]), 0.0)
        self.assertGreater(float(over_pen[4]), float(over_pen[3]))
        self.assertEqual(float(over_pen[5]), 0.0)

        raw = torch.zeros(3, 16)
        raw[0] = 18.0
        raw[1, 0] = -25.0
        raw[2, 0] = 100.0
        raw_pen = compute_climb_raw_action_excess_l2(raw)
        self.assertEqual(float(raw_pen[0]), 0.0)
        self.assertAlmostEqual(float(raw_pen[1]), 49.0, places=5)
        self.assertAlmostEqual(float(raw_pen[2]), 400.0, places=5)

    def test_v2_7b_shared_floor_friction_and_pure_derating_effort_limits(self):
        self.assertEqual(CLIMB_FRICTION_RANGE, (0.70, 2.0))
        self.assertEqual(CLIMB_EFFORT_LIMIT_SCALE_RANGE, (0.85, 1.00))
        torch.manual_seed(2026)
        samples = sample_shared_floor_friction(num_envs=4096, num_shapes=43)
        self.assertEqual(tuple(samples.shape), (4096, 43))
        f32_lo = float(torch.tensor(CLIMB_FRICTION_RANGE[0], dtype=samples.dtype).item())
        f32_hi = float(torch.tensor(CLIMB_FRICTION_RANGE[1], dtype=samples.dtype).item())
        self.assertGreaterEqual(float(samples.min().item()), f32_lo)
        self.assertLessEqual(float(samples.max().item()), f32_hi)
        # All 43 shapes in the same env stay within +-5% jitter (~1.1053 max ratio).
        ratio = samples.max(dim=1).values / samples.min(dim=1).values
        self.assertLessEqual(float(ratio.max().item()), 1.11)
        # Log-uniform over [0.70, 2.0] yields ~34% <= 1.0 and ~66% > 1.0.
        env_mean = samples.mean(dim=1)
        sub_one_frac = float((env_mean <= 1.0).float().mean().item())
        high_frac = float((env_mean > 1.0).float().mean().item())
        self.assertGreater(sub_one_frac, 0.29)
        self.assertLess(sub_one_frac, 0.39)
        self.assertGreater(high_frac, 0.61)
        self.assertLess(high_frac, 0.71)
        empty = sample_shared_floor_friction(num_envs=0, num_shapes=43)
        self.assertEqual(tuple(empty.shape), (0, 43))


@unittest.skipUnless(HAS_RSL_CTS and HAS_GO2, "Requires rsl_rl, tensordict, and go2_rl_lab")
class PureBlindPpoTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.mode = patch.dict(os.environ, {"NEWPOSE_RUN_MODE": "train"})
        self.mode.start()

    def tearDown(self):
        self.mode.stop()

    def _climb_env(self):
        from tests.test_fresh_runner import NativeSyntheticEnv
        from tests.test_symmetry import make_env

        class Scene(SimpleNamespace):
            def __getitem__(self, name):
                return getattr(self, name)

        env = NativeSyntheticEnv()
        env.cfg.newpose_terrain_schema = "thunder_climb_v1_pure_blind_10_100cm"
        mirror_env, _ = make_env()
        env.scene = Scene(terrain=env.scene.terrain, **mirror_env.scene)
        return env

    def test_pure_blind_ppo_rollout_update_warmstart_and_native_resume(self):
        from tests.test_fresh_runner import runner_config
        from thunder_lab3.training.checkpoint import load_checkpoint, validate_for_algorithm
        from thunder_lab3.training.runner import ThunderMoeCtsRunner

        cts_cfg = runner_config()
        cts_cfg["newpose_compat"]["cumulative_target"] = 100000
        cts_cfg["algorithm"]["symmetry_cfg"] = {
            "use_symmetric_augmentation": True,
            "symmetry_class": "thunder_lab3.tasks.thunder.mdp.symmetry:ThunderSymmetry",
        }
        blind_cfg = copy.deepcopy(cts_cfg)
        blind_cfg["algorithm"]["teacher_env_ratio"] = CLIMB_TEACHER_ENV_RATIO
        blind_cfg["algorithm"]["student_ppo_grad"] = False
        blind_cfg["algorithm"]["student_latent_loss_coef"] = 0.0
        blind_cfg["algorithm"]["entropy_coef"] = CLIMB_ENTROPY_COEF

        with tempfile.TemporaryDirectory(prefix="thunder_pure_blind_") as directory:
            # 1. Create a 50/50 CTS source checkpoint (simulating Thunder Locomotion v0.0.2 m5000)
            src_env = self._climb_env()
            src_env.cfg.newpose_terrain_schema = "thunder_locomotion_v0_0_1"
            src_runner = ThunderMoeCtsRunner(src_env, cts_cfg, str(Path(directory) / "src"), "cpu")
            src_runner.learn(1)
            src_ckpt = Path(directory) / "src" / "model_1.pt"

            # 2. Warmstart 50/50 CTS -> 0.0 pure-blind PPO climb runner
            dst_env = self._climb_env()
            dst_runner = ThunderMoeCtsRunner(dst_env, blind_cfg, str(Path(directory) / "climb"), "cpu")
            self.assertTrue(dst_runner.alg.pure_blind_ppo)
            self.assertEqual(dst_runner.alg.teacher_num_envs, 0)

            with patch.dict(
                os.environ,
                {
                    "NEWPOSE_WARMSTART_WEIGHTS_ONLY": "1",
                    "NEWPOSE_WARMSTART_PRIOR_UPDATES": "32011",
                    "NEWPOSE_WARMSTART_MIN_STD": "0.55",
                },
            ):
                dst_runner.load(src_ckpt)

            teacher_before = {k: v.clone() for k, v in dst_runner.alg.policy.teacher_encoder.state_dict().items()}
            student_before = {k: v.clone() for k, v in dst_runner.alg.policy.student_moe_encoder.state_dict().items()}

            dst_runner.learn(1)
            self.assertEqual(dst_runner.completed_updates, 1)
            self.assertTrue(all(torch.isfinite(p).all() for p in dst_runner.alg.policy.parameters()))
            # Pure-blind PPO optimizes student_moe_encoder & leaves frozen teacher_encoder untouched
            self.assertTrue(
                all(torch.equal(teacher_before[k], v) for k, v in dst_runner.alg.policy.teacher_encoder.state_dict().items())
            )
            self.assertTrue(
                any(
                    not torch.equal(student_before[k], v)
                    for k, v in dst_runner.alg.policy.student_moe_encoder.state_dict().items()
                )
            )
            self.assertEqual(len(dst_runner.alg.optimizer_stu_enc.state_dict()["state"]), 0)

            climb_ckpt = Path(directory) / "climb" / "model_1.pt"
            saved = load_checkpoint(climb_ckpt)
            self.assertEqual(saved["completed_updates"], 1)
            validate_for_algorithm(saved, dst_runner.alg, validate_optimizer=True)

            # 3. Native --resume of pure-blind checkpoint past iter 0 succeeds
            resumed_env = self._climb_env()
            resumed = ThunderMoeCtsRunner(resumed_env, blind_cfg, str(Path(directory) / "climb_resumed"), "cpu")
            resumed.load(climb_ckpt)
            resumed.learn(1)
            self.assertEqual(resumed.completed_updates, 2)

            # 4. Pure-blind warmstart with critic warmup keeps actor/student/std/lr frozen on step 1, then updates both
            wu_env = self._climb_env()
            wu_runner = ThunderMoeCtsRunner(wu_env, blind_cfg, str(Path(directory) / "climb_wu"), "cpu")
            with patch.dict(
                os.environ,
                {
                    "NEWPOSE_WARMSTART_WEIGHTS_ONLY": "1",
                    "NEWPOSE_WARMSTART_LR": "2.5e-5",
                    "NEWPOSE_WARMSTART_CRITIC_WARMUP_ITERS": "1",
                },
            ):
                wu_runner.load(climb_ckpt)
            self.assertAlmostEqual(float(wu_runner.alg.learning_rate), 2.5e-5)
            wu_snap = {k: v.clone() for k, v in wu_runner.alg.policy.state_dict().items()}
            wu_runner.learn(1)
            cur = wu_runner.alg.policy.state_dict()
            for prefix in ("actor.", "student_moe_encoder.", "teacher_encoder."):
                self.assertTrue(all(torch.equal(wu_snap[k], cur[k]) for k in wu_snap if k.startswith(prefix)))
            self.assertTrue(torch.equal(wu_snap["std"], cur["std"]))
            self.assertTrue(any(not torch.equal(wu_snap[k], cur[k]) for k in wu_snap if k.startswith("critic.")))
            self.assertAlmostEqual(float(wu_runner.alg.learning_rate), 2.5e-5)
            wu_runner.learn(1)
            after = wu_runner.alg.policy.state_dict()
            for prefix in ("actor.", "student_moe_encoder."):
                self.assertTrue(any(not torch.equal(wu_snap[k], after[k]) for k in wu_snap if k.startswith(prefix)))
            self.assertTrue(all(torch.isfinite(v).all() for v in after.values()))


@unittest.skipUnless(HAS_ISAAC_CLIMB, "Requires Isaac Lab 3 and Newton extensions")
class ClimbEnvConfigTests(unittest.TestCase):
    def test_task_registered_and_configs_instantiate(self):
        import gymnasium as gym
        from isaacsim.asset.importer.urdf import URDFImporter  # noqa: F401
        from thunder_lab3.assets.contract import packaged_urdf
        import thunder_lab3.tasks.thunder  # noqa: F401
        from thunder_lab3.tasks.climb.env_cfg import (
            ThunderClimbHighPlatformEnvCfg,
            ThunderClimbHighPlatformPlayEnvCfg,
        )
        from thunder_lab3.tasks.climb.terrain_cfg import ThunderClimbTerrainImporterCfg
        from thunder_lab3.tasks.climb.rsl_rl_cfg import ThunderClimbMoeCtsRunnerCfg
        from thunder_lab3.training.fresh_state import training_contract

        self.assertIn(CLIMB_TASK_ID, gym.registry)
        asset = packaged_urdf()
        with tempfile.TemporaryDirectory(prefix="thunder_climb_cfg_") as cache, patch.dict(
            os.environ, {"NEWPOSE_URDF": str(asset), "NEWPOSE_USD_CACHE": cache}
        ):
            env_cfg = ThunderClimbHighPlatformEnvCfg()
            self.assertEqual(env_cfg.episode_length_s, 20.0)
            self.assertEqual(env_cfg.scene.terrain.max_init_terrain_level, CLIMB_MAX_INIT_TERRAIN_LEVEL)
            self.assertEqual(env_cfg.events.reset_root.func.__name__, "reset_climb_root_yaw")
            self.assertAlmostEqual(env_cfg.events.reset_root.params["straight_prob"], 0.40, places=6)
            self.assertEqual(env_cfg.events.reset_root.params["oblique_yaw_range_deg"], (10.0, 35.0))
            self.assertIsNone(getattr(env_cfg.terminations, "stair_base_contact", None))
            for term_name in (
                "climb_heading_error_l2",
                "climb_yaw_rate_error_l2",
                "front_wheel_lead_penalty",
                "nose_wall_closing_penalty",
                "rear_leg_trailing_l2",
                "climb_airborne_misbehavior_penalty",
                "climb_vertical_vel_excess_l2",
                "climb_wheel_height_sync_l2",
                "leg_contact_force_excess",
                "base_contact_force_excess",
                "climb_torque_saturation_l2",
            ):
                self.assertIsNotNone(getattr(env_cfg.rewards, term_name, None))
            self.assertAlmostEqual(env_cfg.rewards.track_lin_vel_xy_exp.weight, 2.5, places=6)
            self.assertAlmostEqual(env_cfg.rewards.track_lin_vel_xy_exp.params["flat_std"], 0.25, places=6)
            self.assertAlmostEqual(env_cfg.rewards.body_roll_l2.weight, -10.0, places=6)
            self.assertAlmostEqual(env_cfg.rewards.flat_or_summit_orientation_l2.weight, -32.0, places=6)
            self.assertAlmostEqual(env_cfg.rewards.climb_wheel_height_sync_l2.weight, -16.0, places=6)
            self.assertAlmostEqual(env_cfg.rewards.nose_wall_closing_penalty.weight, -18.0, places=6)
            self.assertAlmostEqual(
                env_cfg.rewards.nose_wall_closing_penalty.params["safe_margin_m"], 0.020, places=6
            )
            self.assertAlmostEqual(
                env_cfg.rewards.nose_wall_closing_penalty.params["wheel_force_threshold_n"], 10.0, places=6
            )
            self.assertIsNone(getattr(env_cfg.rewards, "climb_ascent_stall_penalty", None))
            self.assertAlmostEqual(env_cfg.rewards.base_contact_force_excess.weight, -0.020, places=6)
            self.assertAlmostEqual(
                env_cfg.rewards.base_contact_force_excess.params["low_max_excess_n"], 3000.0, places=6
            )
            self.assertAlmostEqual(env_cfg.rewards.climb_torque_saturation_l2.weight, -0.35, places=6)
            self.assertAlmostEqual(env_cfg.rewards.climb_over_pitch_penalty.weight, -12.0, places=6)
            self.assertAlmostEqual(env_cfg.rewards.climb_raw_action_excess_l2.weight, -0.002, places=6)
            self.assertEqual(
                env_cfg.commands.base_velocity.terrain_max_command_ranges["flat"]["lin_vel_x"], (-0.8, 1.0)
            )
            self.assertEqual(env_cfg.actions.joint_pos.min_delay_steps, 0)
            self.assertEqual(env_cfg.actions.joint_pos.max_delay_steps, 2)
            self.assertEqual(env_cfg.actions.joint_vel.max_delay_steps, 2)
            self.assertAlmostEqual(env_cfg.scene.terrain.physics_material.static_friction, CLIMB_TERRAIN_FRICTION, places=6)
            self.assertAlmostEqual(env_cfg.scene.terrain.physics_material.dynamic_friction, CLIMB_TERRAIN_FRICTION, places=6)
            self.assertAlmostEqual(env_cfg.sim.physics.default_shape_cfg.mu, 1.0, places=6)
            self.assertEqual(
                env_cfg.events.randomize_rigid_body_material.func.__name__,
                "randomize_climb_floor_material",
            )
            self.assertEqual(env_cfg.events.randomize_rigid_body_material.mode, "reset")
            self.assertEqual(
                env_cfg.events.randomize_rigid_body_material.params["friction_range"],
                CLIMB_FRICTION_RANGE,
            )
            self.assertEqual(
                env_cfg.events.randomize_rigid_body_material.params["shape_jitter_range"],
                CLIMB_FRICTION_SHAPE_JITTER_RANGE,
            )
            self.assertEqual(
                env_cfg.events.randomize_effort_limits.params["limit_scale_range"],
                CLIMB_EFFORT_LIMIT_SCALE_RANGE,
            )
            self.assertIsNotNone(getattr(env_cfg.events, "randomize_joint_friction", None))
            self.assertIsNotNone(getattr(env_cfg.events, "randomize_effort_limits", None))
            self.assertIsInstance(env_cfg.scene.terrain, ThunderClimbTerrainImporterCfg)
            self.assertEqual(
                list(env_cfg.rewards.rear_leg_trailing_l2.params["asset_cfg"].joint_names),
                ["rr_thigh_joint", "rl_thigh_joint"],
            )
            self.assertEqual(
                list(env_cfg.rewards.on_summit_clean.params["rear_thigh_cfg"].joint_names),
                ["rr_thigh_joint", "rl_thigh_joint"],
            )
            self.assertIsNotNone(env_cfg.rewards.climb_summit_success.params.get("base_sensor_cfg"))
            self.assertIsNotNone(env_cfg.rewards.climb_summit_success.params.get("leg_sensor_cfg"))
            self.assertIsNotNone(env_cfg.rewards.climb_summit_success.params.get("wheel_sensor_cfg"))
            self.assertIsNone(getattr(env_cfg.rewards, "climb_wheel_vel_sync_l2", None))
            self.assertEqual(
                list(env_cfg.rewards.front_wheel_lead_penalty.params["asset_cfg"].body_names),
                ["fr_foot_Link", "fl_foot_Link"],
            )
            self.assertEqual(
                list(env_cfg.rewards.climb_wheel_height_sync_l2.params["asset_cfg"].body_names),
                ["fr_foot_Link", "fl_foot_Link", "rr_foot_Link", "rl_foot_Link"],
            )
            self.assertIsNotNone(training_contract(SimpleNamespace(cfg=env_cfg)).get("sha256"))
            play_cfg = ThunderClimbHighPlatformPlayEnvCfg()
            self.assertEqual(play_cfg.scene.num_envs, 64)
            self.assertFalse(play_cfg.observations.policy.enable_corruption)
            self.assertEqual(play_cfg.actions.joint_pos.max_delay_steps, 0)
            self.assertEqual(play_cfg.actions.joint_vel.max_delay_steps, 0)
            self.assertIsNone(getattr(play_cfg.events, "randomize_joint_friction", None))
            self.assertIsNone(getattr(play_cfg.events, "randomize_effort_limits", None))
            self.assertIsNone(getattr(play_cfg.events, "randomize_rigid_body_material", None))
            self.assertAlmostEqual(play_cfg.sim.physics.default_shape_cfg.mu, 1.0, places=6)
            agent_cfg = ThunderClimbMoeCtsRunnerCfg()
            self.assertEqual(agent_cfg.algorithm.teacher_env_ratio, 0.0)
            self.assertEqual(agent_cfg.algorithm.entropy_coef, CLIMB_ENTROPY_COEF)


if __name__ == "__main__":
    unittest.main()
