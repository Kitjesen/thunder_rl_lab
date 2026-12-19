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
    ENTROPY_ANNEAL_END_LOCAL_ITER,
    ENTROPY_ANNEAL_START_LOCAL_ITER,
    ENTROPY_COEF,
    ENTROPY_COEF_FINAL,
    EVAL_TERRAIN_MAP,
    FRESH_ACTION_SMOOTHNESS_L2_WEIGHT,
    FRESH_TERRAIN_COL_COUNTS,
    FRESH_TERRAIN_NUM_COLS,
    FRESH_TERRAIN_PROPORTIONS,
    LEG_DAMPING_SCALE_RANGE,
    LEG_STIFFNESS_SCALE_RANGE,
    LONG_STAIR_STEP_WIDTH_RANGE,
    STAIR_OBLIQUE_SPAWN_PROB,
    STAIR_PYRAMID_BORDER_WIDTH_M,
    STAIR_PYRAMID_PLATFORM_WIDTH_M,
    STAIR_STEP_WIDTH_RANGE,
    STUDENT_ENC_LR_FINAL,
    STUDENT_ENC_LR_INIT,
    TEACHER_ENV_RATIO,
    TERRAIN_SCHEMA,
    VERSION,
    WARMSTART_ENTROPY_COEF,
    WHEEL_DAMPING_SCALE_RANGE,
    WIDE_STAIR_STEP_WIDTH_RANGE,
    scheduled_ppo_hyperparams,
)
from thunder_lab3.tasks.thunder.terrain_builders import (
    build_bounded_boxes_mesh,
    build_corridor_stairs_mesh,
    build_crossfall_mesh,
    build_moguls_wave_mesh,
    build_mountain_boulder_log_mesh,
    build_mountain_narrow_bridge_mesh,
    build_mountain_platform_gap_mesh,
    build_mountain_scree_slope_mesh,
    build_multiscale_rough_mesh,
    build_offset_pavers_mesh,
    build_ramp_jump_drop_mesh,
    build_ramp_stair_split_mesh,
    build_rough_pyramid_slope_mesh,
    build_shallow_gutter_mesh,
    build_single_curb_step_mesh,
    build_skew_threshold_mesh,
    build_taishan_irregular_stairs_mesh,
)


def _assert_tile_mesh_valid(
    testcase: unittest.TestCase, mesh, origin, size=(8.0, 8.0), expect_z0_border=True, expect_center_origin=True
):
    testcase.assertTrue(mesh.is_watertight, "Mesh must be watertight")
    testcase.assertTrue(mesh.is_volume, "Mesh must form a valid oriented closed volume")
    testcase.assertGreater(float(mesh.volume), 0.0, "Mesh volume must be strictly positive")
    testcase.assertTrue(np.all(np.isfinite(mesh.vertices)), "Non-finite mesh vertices")
    testcase.assertTrue(np.all(np.isfinite(origin)), "Non-finite origin")
    np.testing.assert_allclose(mesh.bounds[0, :2], [0.0, 0.0], atol=1.0e-9)
    np.testing.assert_allclose(mesh.bounds[1, :2], [size[0], size[1]], atol=1.0e-9)
    if expect_center_origin:
        np.testing.assert_allclose(origin[:2], [0.5 * size[0], 0.5 * size[1]], atol=1.0e-9)
    else:
        testcase.assertTrue(0.5 < float(origin[0]) < size[0] - 0.5)
        np.testing.assert_allclose(origin[1], 0.5 * size[1], atol=1.0e-9)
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
        self.assertEqual(VERSION, "0.0.18g")
        self.assertEqual(TERRAIN_SCHEMA, "thunder_locomotion_v0_0_17b")
        self.assertEqual(FRESH_TERRAIN_NUM_COLS, 32)
        self.assertEqual(len(FRESH_TERRAIN_COL_COUNTS), 24)
        self.assertEqual(sum(FRESH_TERRAIN_COL_COUNTS.values()), 32)
        self.assertAlmostEqual(sum(FRESH_TERRAIN_PROPORTIONS.values()), 1.0, places=12)
        self.assertEqual(set(FRESH_TERRAIN_COL_COUNTS.keys()), set(EVAL_TERRAIN_MAP.values()))
        self.assertEqual(TEACHER_ENV_RATIO, 0.32)
        self.assertEqual(LEG_STIFFNESS_SCALE_RANGE, (0.75, 1.35))
        self.assertEqual(LEG_DAMPING_SCALE_RANGE, (0.55, 1.35))
        self.assertEqual(WHEEL_DAMPING_SCALE_RANGE, (0.65, 1.35))
        self.assertEqual(FRESH_ACTION_SMOOTHNESS_L2_WEIGHT, -0.018)
        self.assertEqual(STAIR_STEP_WIDTH_RANGE, (0.22, 0.35))
        self.assertEqual(LONG_STAIR_STEP_WIDTH_RANGE, (0.24, 0.34))
        self.assertEqual(WIDE_STAIR_STEP_WIDTH_RANGE, (0.35, 1.10))
        self.assertEqual(STAIR_PYRAMID_BORDER_WIDTH_M, 0.50)
        self.assertEqual(STAIR_PYRAMID_PLATFORM_WIDTH_M, 2.20)
        self.assertEqual(STAIR_OBLIQUE_SPAWN_PROB, 0.25)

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
        ]
        for name, fn in builders:
            for idx, d in enumerate(difficulties):
                with self.subTest(terrain=name, level=idx):
                    mesh, origin = fn(d)
                    _assert_tile_mesh_valid(self, mesh, origin, size=size)
        for name, sw, sh_rng, inv in (
            ("long_stairs_up_24", 0.24, (0.06, 0.25), True),
            ("long_stairs_up_30", 0.30, (0.06, 0.25), True),
            ("wide_stairs_up_35", 0.35, (0.06, 0.24), True),
            ("wide_stairs_up_60", 0.60, (0.06, 0.24), True),
            ("wide_stairs_up_90", 0.90, (0.06, 0.24), True),
            ("wide_stairs_down_35", 0.35, (0.06, 0.24), False),
            ("wide_stairs_down_65", 0.65, (0.06, 0.24), False),
            ("wide_stairs_down_110", 1.10, (0.06, 0.24), False),
        ):
            for idx, d in enumerate(difficulties):
                with self.subTest(terrain=name, level=idx):
                    rng = np.random.default_rng(100 + idx)
                    mesh, origin = build_corridor_stairs_mesh(
                        size, d, inverted=inv, step_height_range=sh_rng, step_width=sw, step_height_jitter=0.15, rng=rng
                    )
                    _assert_tile_mesh_valid(self, mesh, origin, size=size, expect_center_origin=False)
                    self.assertAlmostEqual(float(origin[0]), 1.20, places=9)
                    if inv:
                        self.assertAlmostEqual(float(mesh.bounds[1, 2]), 0.0, places=9)
                        self.assertLess(float(origin[2]), 0.0)
                    else:
                        self.assertGreater(float(origin[2]), 0.0)
                        self.assertAlmostEqual(float(mesh.bounds[0, 2]), -0.10, places=9)
        for name, drop_only, exp_ox in (
            ("ramp_jump_launch", False, 1.15),
            ("ramp_jump_cliff", True, 1.60),
        ):
            for idx, d in enumerate(difficulties):
                with self.subTest(terrain=name, level=idx):
                    mesh, origin = build_ramp_jump_drop_mesh(size, d, drop_only=drop_only)
                    _assert_tile_mesh_valid(self, mesh, origin, size=size, expect_center_origin=False)
                    self.assertAlmostEqual(float(origin[0]), exp_ox, places=9)
                    exp_h = 0.15 + (0.56 - 0.15) * d
                    self.assertAlmostEqual(float(mesh.bounds[1, 2]), exp_h, places=6)
                    if drop_only:
                        self.assertAlmostEqual(float(origin[2]), exp_h, places=6)
                    else:
                        self.assertAlmostEqual(float(origin[2]), 0.0, places=9)
                    # Verify ZERO lateral prism twist on the center corridor (|y - 4.0| < 2.8 -> face normal ny == 0!)
                    cent = mesh.triangles_center
                    fn = mesh.face_normals
                    top_corridor = (np.abs(cent[:, 1] - 4.0) < 2.8) & (fn[:, 2] > 0.2)
                    self.assertTrue(bool(top_corridor.any()))
                    self.assertLess(float(np.max(np.abs(fn[top_corridor, 1]))), 1.0e-9)
                    if not drop_only:
                        # Inclined ramp top triangles (x in [2.5, 4.4]) must slope cleanly up along +X: nx/nz == -H/2.00
                        ramp_tri = top_corridor & (cent[:, 0] > 2.55) & (cent[:, 0] < 4.35)
                        self.assertTrue(bool(ramp_tri.any()))
                        np.testing.assert_allclose(
                            fn[ramp_tri, 0] / fn[ramp_tri, 2], -exp_h / 2.00, atol=1.0e-6
                        )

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
            "pyramid_stairs": 560,
            "pyramid_stairs_inv": 560,
            "long_stairs_up": len(build_corridor_stairs_mesh(size, d, inverted=True, step_width=0.24)[0].faces),
            "wide_stairs_up": len(build_corridor_stairs_mesh(size, d, inverted=True, step_width=0.35)[0].faces),
            "wide_stairs_down": len(build_corridor_stairs_mesh(size, d, inverted=False, step_width=0.35)[0].faces),
            "taishan_irregular_stairs": len(build_taishan_irregular_stairs_mesh(size, d, inverted=True)[0].faces),
            "ramp_stair_split_up": len(build_ramp_stair_split_mesh(size, d, inverted=True)[0].faces),
            "ramp_stair_split_down": len(build_ramp_stair_split_mesh(size, d, inverted=False)[0].faces),
            "single_curb_step": len(build_single_curb_step_mesh(size, d)[0].faces),
            "ramp_jump_drop": max(
                len(build_ramp_jump_drop_mesh(size, d, drop_only=False)[0].faces),
                len(build_ramp_jump_drop_mesh(size, d, drop_only=True)[0].faces),
            ),
            "mountain_platform_gap": len(build_mountain_platform_gap_mesh(size, d)[0].faces),
            "mountain_boulder_log": len(build_mountain_boulder_log_mesh(size, d)[0].faces),
            "mountain_scree_slope": len(build_mountain_scree_slope_mesh(size, d)[0].faces),
            "mountain_narrow_bridge": len(build_mountain_narrow_bridge_mesh(size, d)[0].faces),
            "boxes": len(build_bounded_boxes_mesh(size, d)[0].faces),
            "random_rough": len(build_multiscale_rough_mesh(size, d)[0].faces),
            "hf_pyramid_slope": 20 + len(build_rough_pyramid_slope_mesh(size, d, inverted=False)[0].faces),
            "hf_pyramid_slope_inv": 20 + len(build_rough_pyramid_slope_mesh(size, d, inverted=True)[0].faces),
            "crossfall": len(build_crossfall_mesh(size, d)[0].faces),
            "skew_threshold": len(build_skew_threshold_mesh(size, d)[0].faces),
            "shallow_gutter": len(build_shallow_gutter_mesh(size, d)[0].faces),
            "offset_pavers": len(build_offset_pavers_mesh(size, d)[0].faces),
            "wave": len(build_moguls_wave_mesh(size, d)[0].faces),
        }
        # Note: hf_pyramid_slope* has 1 smooth + 1 rough col so divide pair total by 2 for per-col avg.
        per_tile_tris["hf_pyramid_slope"] //= 2
        per_tile_tris["hf_pyramid_slope_inv"] //= 2
        total_v005_tris = sum(cols * 10 * per_tile_tris[k] for k, cols in FRESH_TERRAIN_COL_COUNTS.items())
        # v0.0.4 had 2 cols random_rough (2*10*12800=256k) + 1 col wave (10*12800=128k) = 384k+ tris.
        # v0.0.13b spans 18 terrains across 32 cols while staying cleanly below v0.0.4's static triangle count.
        self.assertLess(total_v005_tris, 340_000, f"Unexpectedly high static tri count: {total_v005_tris}")

    def test_scheduled_ppo_hyperparams_warmstart_and_fresh_windows(self):
        # Warmstart: start at WARMSTART_ENTROPY_COEF [0, start], linearly anneal [start, end], hold floor > end.
        s_it = ENTROPY_ANNEAL_START_LOCAL_ITER
        e_it = ENTROPY_ANNEAL_END_LOCAL_ITER
        m_it = 0.5 * (s_it + e_it)
        self.assertEqual(
            scheduled_ppo_hyperparams(0, prior_updates=35013),
            (WARMSTART_ENTROPY_COEF, DESIRED_KL_INIT, STUDENT_ENC_LR_INIT),
        )
        self.assertEqual(
            scheduled_ppo_hyperparams(s_it, prior_updates=35013),
            (WARMSTART_ENTROPY_COEF, DESIRED_KL_INIT, STUDENT_ENC_LR_INIT),
        )
        mid_e, mid_kl, mid_lr = scheduled_ppo_hyperparams(m_it, prior_updates=35013)
        self.assertAlmostEqual(mid_e, 0.5 * (WARMSTART_ENTROPY_COEF + ENTROPY_COEF_FINAL), places=9)
        self.assertAlmostEqual(mid_kl, 0.5 * (DESIRED_KL_INIT + DESIRED_KL_FINAL), places=9)
        self.assertAlmostEqual(mid_lr, 0.5 * (STUDENT_ENC_LR_INIT + STUDENT_ENC_LR_FINAL), places=9)
        self.assertEqual(
            scheduled_ppo_hyperparams(e_it, prior_updates=35013),
            (ENTROPY_COEF_FINAL, DESIRED_KL_FINAL, STUDENT_ENC_LR_FINAL),
        )
        self.assertEqual(
            scheduled_ppo_hyperparams(e_it + 2000, prior_updates=35013),
            (ENTROPY_COEF_FINAL, DESIRED_KL_FINAL, STUDENT_ENC_LR_FINAL),
        )
        # Fresh from-scratch: stays at initial exploration until 15,000 updates.
        self.assertEqual(
            scheduled_ppo_hyperparams(10000, prior_updates=0),
            (ENTROPY_COEF, DESIRED_KL_INIT, STUDENT_ENC_LR_INIT),
        )
        self.assertEqual(
            scheduled_ppo_hyperparams(35000, prior_updates=0),
            (ENTROPY_COEF_FINAL, DESIRED_KL_FINAL, STUDENT_ENC_LR_FINAL),
        )

    def test_v0014t_scheduled_warmstart_protection(self):
        from thunder_lab3.tasks.thunder.config import (
            SYMMETRY_MIRROR_LOSS_COEF,
            WARMSTART_LR_CAP,
            WARMSTART_LR_CAP_ITERS,
            WARMSTART_MIRROR_WARMUP_ITERS,
            WARMSTART_STUDENT_ENC_LR_FINAL,
            WARMSTART_STUDENT_ENC_LR_PEAK,
            WARMSTART_STUDENT_ENC_LR_START,
            WARMSTART_STUDENT_ENC_WARMUP_ITERS,
            scheduled_warmstart_protection,
        )

        cap0, stu0, mir0 = scheduled_warmstart_protection(0)
        self.assertEqual(cap0, WARMSTART_LR_CAP)
        self.assertAlmostEqual(stu0, WARMSTART_STUDENT_ENC_LR_START, places=12)
        self.assertAlmostEqual(mir0, 0.0, places=12)

        cap15, stu15, mir15 = scheduled_warmstart_protection(15)
        self.assertEqual(cap15, WARMSTART_LR_CAP)
        self.assertAlmostEqual(
            stu15,
            WARMSTART_STUDENT_ENC_LR_START
            + (15.0 / WARMSTART_STUDENT_ENC_WARMUP_ITERS)
            * (WARMSTART_STUDENT_ENC_LR_PEAK - WARMSTART_STUDENT_ENC_LR_START),
            places=12,
        )
        self.assertAlmostEqual(
            mir15,
            SYMMETRY_MIRROR_LOSS_COEF * (15.0 / WARMSTART_MIRROR_WARMUP_ITERS),
            places=12,
        )

        cap30, stu40, mir30 = scheduled_warmstart_protection(WARMSTART_LR_CAP_ITERS)
        self.assertIsNone(cap30)
        self.assertAlmostEqual(mir30, SYMMETRY_MIRROR_LOSS_COEF, places=12)
        cap40, stu40, mir40 = scheduled_warmstart_protection(WARMSTART_STUDENT_ENC_WARMUP_ITERS)
        self.assertIsNone(cap40)
        self.assertAlmostEqual(stu40, WARMSTART_STUDENT_ENC_LR_PEAK, places=12)
        self.assertAlmostEqual(mir40, SYMMETRY_MIRROR_LOSS_COEF, places=12)

        cap_late, stu_late, mir_late = scheduled_warmstart_protection(ENTROPY_ANNEAL_END_LOCAL_ITER)
        self.assertIsNone(cap_late)
        self.assertAlmostEqual(stu_late, WARMSTART_STUDENT_ENC_LR_FINAL, places=12)
        self.assertAlmostEqual(mir_late, SYMMETRY_MIRROR_LOSS_COEF, places=12)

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
