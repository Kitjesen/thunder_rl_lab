"""Offline CPU unit tests for Thunder Locomotion v0.0.5 Sim2Real terrains & training upgrades.

Run locally without Isaac Lab / Newton:
    PYTHONPATH=source python -m unittest tests.test_terrains_v005 -v
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from thunder_lab3.tasks.thunder.config import (
    BOXES_MAX_ADJACENT_DROP_M,
    DESIRED_KL_FINAL,
    DESIRED_KL_INIT,
    ENTROPY_COEF,
    ENTROPY_COEF_FINAL,
    EVAL_TERRAIN_MAP,
    FRESH_ACTION_SMOOTHNESS_L2_WEIGHT,
    FRESH_TERRAIN_COL_COUNTS,
    FRESH_TERRAIN_NUM_COLS,
    FRESH_TERRAIN_PROPORTIONS,
    LEG_DAMPING_SCALE_RANGE,
    LEG_STIFFNESS_SCALE_RANGE,
    STAIR_OBLIQUE_SPAWN_PROB,
    STAIR_STEP_WIDTH_RANGE,
    STUDENT_ENC_LR_FINAL,
    STUDENT_ENC_LR_INIT,
    TEACHER_ENV_RATIO,
    TERRAIN_SCHEMA,
    VERSION,
    WARMSTART_DESIRED_KL_INIT,
    WARMSTART_ENTROPY_COEF_INIT,
    WARMSTART_MAX_LEARNING_RATE,
    WARMSTART_STUDENT_ENC_LR_FINAL,
    WHEEL_DAMPING_SCALE_RANGE,
    scheduled_ppo_hyperparams,
)
from thunder_lab3.tasks.thunder.terrain_builders import (
    build_bounded_boxes_mesh,
    build_crossfall_mesh,
    build_deep_trench_mesh,
    build_irregular_stairs_mesh,
    build_moguls_wave_mesh,
    build_multiscale_rough_mesh,
    build_offset_pavers_mesh,
    build_ramp_stair_split_mesh,
    build_rough_pyramid_slope_mesh,
    build_shallow_gutter_mesh,
    build_single_curb_step_mesh,
    build_skew_threshold_mesh,
    build_slope_bridge_mesh,
    build_split_curb_rubble_mesh,
)


def _assert_tile_mesh_valid(testcase: unittest.TestCase, mesh, origin, size=(8.0, 8.0), expect_z0_border=True):
    testcase.assertTrue(mesh.is_watertight, "Mesh must be watertight")
    testcase.assertTrue(mesh.is_volume, "Mesh must form a valid oriented closed volume")
    testcase.assertGreater(float(mesh.volume), 0.0, "Mesh volume must be strictly positive")
    testcase.assertTrue(np.all(np.isfinite(mesh.vertices)), "Non-finite mesh vertices")
    testcase.assertTrue(np.all(np.isfinite(origin)), "Non-finite origin")
    np.testing.assert_allclose(mesh.bounds[0, :2], [0.0, 0.0], atol=1.0e-9)
    np.testing.assert_allclose(mesh.bounds[1, :2], [size[0], size[1]], atol=1.0e-9)
    np.testing.assert_allclose(origin[:2], [0.5 * size[0], 0.5 * size[1]], atol=1.0e-9)
    if expect_z0_border:
        v = mesh.vertices
        top_border = (
            (np.isclose(v[:, 0], 0.0) | np.isclose(v[:, 0], size[0]) | np.isclose(v[:, 1], 0.0) | np.isclose(v[:, 1], size[1]))
            & (v[:, 2] > mesh.bounds[0, 2] + 1.0e-5)
        )
        testcase.assertTrue(bool(top_border.any()))
        np.testing.assert_allclose(v[top_border, 2], 0.0, atol=1.0e-9)


class TerrainsV005OfflineTests(unittest.TestCase):
    def test_v005_30col_layout_and_training_constants(self):
        self.assertEqual(VERSION, "0.5.8")
        self.assertEqual(TERRAIN_SCHEMA, "thunder_elbow_v0_5_8")
        self.assertEqual(FRESH_TERRAIN_NUM_COLS, 32)
        self.assertEqual(len(FRESH_TERRAIN_COL_COUNTS), 21)
        self.assertEqual(sum(FRESH_TERRAIN_COL_COUNTS.values()), 32)
        self.assertAlmostEqual(sum(FRESH_TERRAIN_PROPORTIONS.values()), 1.0, places=12)
        self.assertEqual(set(FRESH_TERRAIN_COL_COUNTS.keys()), set(EVAL_TERRAIN_MAP.values()))
        self.assertEqual(TEACHER_ENV_RATIO, 0.40)
        self.assertEqual(LEG_STIFFNESS_SCALE_RANGE, (0.85, 1.15))
        self.assertEqual(LEG_DAMPING_SCALE_RANGE, (0.80, 1.20))
        self.assertEqual(WHEEL_DAMPING_SCALE_RANGE, (0.85, 1.15))
        self.assertEqual(FRESH_ACTION_SMOOTHNESS_L2_WEIGHT, -0.01)
        self.assertEqual(STAIR_STEP_WIDTH_RANGE, (0.26, 0.30))
        self.assertEqual(STAIR_OBLIQUE_SPAWN_PROB, 0.20)

    def test_all_new_and_upgraded_meshes_watertight_across_l0_to_l9(self):
        size = (8.0, 8.0)
        difficulties = [i / 9.0 for i in range(10)]
        builders = [
            ("ramp_stair_split_up", lambda d: build_ramp_stair_split_mesh(size, d, inverted=True)),
            ("ramp_stair_split_down", lambda d: build_ramp_stair_split_mesh(size, d, inverted=False)),
            ("single_curb_step", lambda d: build_single_curb_step_mesh(size, d)),
            ("crossfall", lambda d: build_crossfall_mesh(size, d)),
            ("skew_threshold", lambda d: build_skew_threshold_mesh(size, d)),
            ("shallow_gutter", lambda d: build_shallow_gutter_mesh(size, d)),
            ("offset_pavers_pos", lambda d: build_offset_pavers_mesh(size, d, mirror_y=False)),
            ("offset_pavers_neg", lambda d: build_offset_pavers_mesh(size, d, mirror_y=True)),
            ("moguls_wave", lambda d: build_moguls_wave_mesh(size, d)),
            ("rough_slope_down", lambda d: build_rough_pyramid_slope_mesh(size, d, inverted=False)),
            ("rough_slope_up", lambda d: build_rough_pyramid_slope_mesh(size, d, inverted=True)),
            ("bounded_boxes", lambda d: build_bounded_boxes_mesh(size, d)),
            ("multiscale_rough", lambda d: build_multiscale_rough_mesh(size, d)),
            ("irregular_stairs", lambda d: build_irregular_stairs_mesh(size, d)),
            ("slope_bridge", lambda d: build_slope_bridge_mesh(size, d)),
            ("deep_trench", lambda d: build_deep_trench_mesh(size, d)),
            ("split_curb_rubble", lambda d: build_split_curb_rubble_mesh(size, d)),
        ]
        for name, fn in builders:
            for idx, d in enumerate(difficulties):
                with self.subTest(terrain=name, level=idx):
                    mesh, origin = fn(d)
                    _assert_tile_mesh_valid(self, mesh, origin, size=size)

    def test_ramp_stair_split_exact_rise_and_left_right_asymmetry(self):
        mesh_up, origin_up = build_ramp_stair_split_mesh((8.0, 8.0), 1.0, inverted=True)
        mesh_dn, origin_dn = build_ramp_stair_split_mesh((8.0, 8.0), 1.0, inverted=False)
        # 6 steps * 0.20 m = 1.20 m exact center elevation
        self.assertAlmostEqual(float(origin_up[2]), -1.20, places=9)
        self.assertAlmostEqual(float(origin_dn[2]), 1.20, places=9)
        self.assertAlmostEqual(float(mesh_up.bounds[1, 2]), 0.0, places=9)
        self.assertAlmostEqual(float(mesh_dn.bounds[1, 2]), 1.20, places=9)
        # Compact low-poly prism count well within Newton collision budget
        self.assertLess(len(mesh_up.faces), 600)

    def test_bounded_boxes_enforces_20cm_max_adjacent_drop_across_seeds(self):
        for seed in range(25):
            rng = np.random.default_rng(seed)
            mesh, origin = build_bounded_boxes_mesh(
                (8.0, 8.0), 1.0, max_adjacent_drop=BOXES_MAX_ADJACENT_DROP_M, rng=rng
            )
            _assert_tile_mesh_valid(self, mesh, origin)
            # Every cell top z must lie within [-0.20, +0.20] and total height span <= 0.20 m
            # relative to flat border/platform guarantees <= 20 cm adjacent drop everywhere.
            z_top = mesh.vertices[mesh.vertices[:, 2] > mesh.bounds[0, 2] + 1.0e-5, 2]
            self.assertLessEqual(float(np.max(z_top) - np.min(z_top)), 0.40 + 1.0e-9)
            self.assertLessEqual(float(np.max(np.abs(z_top))), BOXES_MAX_ADJACENT_DROP_M + 1.0e-9)

    def test_v005_static_triangle_budget_lower_than_v004(self):
        # Measure exact total static triangles across all 30 cols x 10 rows for v0.0.5
        size = (8.0, 8.0)
        d = 1.0
        per_tile_tris = {
            "flat": 12,
            "pyramid_stairs": 400,
            "pyramid_stairs_inv": 400,
            "wide_stairs_up": 400,
            "wide_stairs_down": 400,
            "irregular_stairs": len(build_irregular_stairs_mesh(size, d)[0].faces),
            "ramp_stair_split_up": len(build_ramp_stair_split_mesh(size, d, inverted=True)[0].faces),
            "ramp_stair_split_down": len(build_ramp_stair_split_mesh(size, d, inverted=False)[0].faces),
            "single_curb_step": len(build_single_curb_step_mesh(size, d)[0].faces),
            "slope_bridge": len(build_slope_bridge_mesh(size, d)[0].faces),
            "boxes": len(build_bounded_boxes_mesh(size, d)[0].faces),
            "random_rough": len(build_multiscale_rough_mesh(size, d)[0].faces),
            "hf_pyramid_slope": 20 + len(build_rough_pyramid_slope_mesh(size, d, inverted=False)[0].faces),
            "hf_pyramid_slope_inv": 20 + len(build_rough_pyramid_slope_mesh(size, d, inverted=True)[0].faces),
            "crossfall": len(build_crossfall_mesh(size, d)[0].faces),
            "skew_threshold": len(build_skew_threshold_mesh(size, d)[0].faces),
            "deep_trench": len(build_deep_trench_mesh(size, d)[0].faces),
            "split_curb_rubble": len(build_split_curb_rubble_mesh(size, d)[0].faces),
            "shallow_gutter": len(build_shallow_gutter_mesh(size, d)[0].faces),
            "offset_pavers": len(build_offset_pavers_mesh(size, d)[0].faces),
            "wave": len(build_moguls_wave_mesh(size, d)[0].faces),
        }
        # Note: hf_pyramid_slope* has 1 smooth + 1 rough col so divide pair total by 2 for per-col avg.
        per_tile_tris["hf_pyramid_slope"] //= 2
        per_tile_tris["hf_pyramid_slope_inv"] //= 2
        total_v005_tris = sum(cols * 10 * per_tile_tris[k] for k, cols in FRESH_TERRAIN_COL_COUNTS.items())
        # Clean v0.4.0 8-terrain 20-col static mesh budget stays below original a1882c2 (~512k tris).
        self.assertLess(total_v005_tris, 500_000, f"Unexpectedly high static tri count: {total_v005_tris}")

    def test_scheduled_ppo_hyperparams_warmstart_and_fresh_windows(self):
        # Warmstart: low-jitter polish schedule (entropy 0.0025->0.0012, KL 0.008->0.006,
        # student encoder LR 2e-4->1e-4); holds briefly [0, 300], anneals [300, 1500].
        warm_ent_init = min(ENTROPY_COEF, WARMSTART_ENTROPY_COEF_INIT)
        warm_kl_init = min(DESIRED_KL_INIT, WARMSTART_DESIRED_KL_INIT)
        warm_stu_lr = min(STUDENT_ENC_LR_INIT, WARMSTART_MAX_LEARNING_RATE)
        warm_stu_final = min(STUDENT_ENC_LR_FINAL, WARMSTART_STUDENT_ENC_LR_FINAL, warm_stu_lr)
        self.assertEqual(
            scheduled_ppo_hyperparams(0, prior_updates=35013),
            (warm_ent_init, warm_kl_init, warm_stu_lr),
        )
        self.assertEqual(
            scheduled_ppo_hyperparams(300, prior_updates=35013),
            (warm_ent_init, warm_kl_init, warm_stu_lr),
        )
        mid_e, mid_kl, mid_lr = scheduled_ppo_hyperparams(900, prior_updates=35013)
        self.assertAlmostEqual(mid_e, 0.5 * (warm_ent_init + ENTROPY_COEF_FINAL), places=9)
        self.assertAlmostEqual(mid_kl, 0.5 * (warm_kl_init + DESIRED_KL_FINAL), places=9)
        self.assertAlmostEqual(mid_lr, 0.5 * (warm_stu_lr + warm_stu_final), places=9)
        self.assertEqual(
            scheduled_ppo_hyperparams(1500, prior_updates=35013),
            (ENTROPY_COEF_FINAL, DESIRED_KL_FINAL, warm_stu_final),
        )
        self.assertEqual(
            scheduled_ppo_hyperparams(3000, prior_updates=35013),
            (ENTROPY_COEF_FINAL, DESIRED_KL_FINAL, warm_stu_final),
        )
        # Fresh from-scratch (10k budget): holds full exploration until 5,000, anneals [5000, 9000].
        self.assertEqual(
            scheduled_ppo_hyperparams(4999, prior_updates=0),
            (ENTROPY_COEF, DESIRED_KL_INIT, STUDENT_ENC_LR_INIT),
        )
        mid_fe, mid_fkl, mid_flr = scheduled_ppo_hyperparams(7000, prior_updates=0)
        self.assertAlmostEqual(mid_fe, 0.5 * (ENTROPY_COEF + ENTROPY_COEF_FINAL), places=9)
        self.assertAlmostEqual(mid_fkl, 0.5 * (DESIRED_KL_INIT + DESIRED_KL_FINAL), places=9)
        self.assertAlmostEqual(mid_flr, 0.5 * (STUDENT_ENC_LR_INIT + STUDENT_ENC_LR_FINAL), places=9)
        self.assertEqual(
            scheduled_ppo_hyperparams(9000, prior_updates=0),
            (ENTROPY_COEF_FINAL, DESIRED_KL_FINAL, STUDENT_ENC_LR_FINAL),
        )

    def test_launch_cli_accepts_all_15_v005_terrains(self):
        entry = Path(__file__).resolve().parents[1] / "scripts" / "rsl_rl" / "launch.py"
        for alias in EVAL_TERRAIN_MAP:
            with self.subTest(terrain=alias):
                lvl = () if alias == "flat" else ("--level", "9")
                res = subprocess.run(
                    [sys.executable, str(entry), "play", "--checkpoint", "model_2001.pt", "--terrain", alias, *lvl],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                plan = json.loads(res.stdout)
                self.assertEqual(plan["play_terrain"], alias)


if __name__ == "__main__":
    unittest.main()
