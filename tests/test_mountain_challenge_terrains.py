"""Offline CPU unit tests for 2026 Mountain Challenge terrain replicas (ATEC & Taishan).

Run locally without Isaac Lab:
    PYTHONPATH=source python -m unittest tests.test_mountain_challenge_terrains -v
"""
from __future__ import annotations

import math
import unittest
import numpy as np

from thunder_lab3.tasks.thunder.terrain_builders import (
    build_mountain_boulder_log_mesh,
    build_mountain_narrow_bridge_mesh,
    build_mountain_platform_gap_mesh,
    build_mountain_scree_slope_mesh,
    build_taishan_irregular_stairs_mesh,
)


def _assert_watertight_tile(tc: unittest.TestCase, mesh, origin, size=(8.0, 8.0)) -> None:
    tc.assertTrue(mesh.is_watertight, "Mesh must be watertight")
    tc.assertTrue(mesh.is_volume, "Mesh must form a valid oriented volume")
    tc.assertGreater(float(mesh.volume), 0.0, "Volume must be strictly positive")
    tc.assertTrue(np.all(np.isfinite(mesh.vertices)), "Non-finite vertices")
    tc.assertTrue(np.all(np.isfinite(origin)), "Non-finite origin")
    np.testing.assert_allclose(mesh.bounds[0, :2], [0.0, 0.0], atol=1.0e-9)
    np.testing.assert_allclose(mesh.bounds[1, :2], [size[0], size[1]], atol=1.0e-9)
    tc.assertTrue(0.5 < float(origin[0]) < size[0] - 0.5)
    np.testing.assert_allclose(origin[1], 0.5 * size[1], atol=1.0e-9)

    v = mesh.vertices
    top_border = (
        (np.isclose(v[:, 0], 0.0) | np.isclose(v[:, 0], size[0]) | np.isclose(v[:, 1], 0.0) | np.isclose(v[:, 1], size[1]))
        & (v[:, 2] > mesh.bounds[0, 2] + 1.0e-5)
    )
    tc.assertTrue(bool(top_border.any()), "Missing top border vertices")
    np.testing.assert_allclose(v[top_border, 2], 0.0, atol=1.0e-9)


class MountainChallengeTerrainsTests(unittest.TestCase):
    def test_all_five_mountain_builders_watertight_l0_to_l9(self):
        size = (8.0, 8.0)
        diffs = [i / 9.0 for i in range(10)]
        builders = [
            ("mountain_scree_slope", lambda d: build_mountain_scree_slope_mesh(size, d)),
            ("mountain_boulder_log", lambda d: build_mountain_boulder_log_mesh(size, d)),
            ("mountain_platform_gap", lambda d: build_mountain_platform_gap_mesh(size, d)),
            ("taishan_irregular_up", lambda d: build_taishan_irregular_stairs_mesh(size, d, inverted=True)),
            ("taishan_irregular_down", lambda d: build_taishan_irregular_stairs_mesh(size, d, inverted=False)),
            ("mountain_narrow_bridge", lambda d: build_mountain_narrow_bridge_mesh(size, d)),
        ]
        for name, fn in builders:
            for d in diffs:
                with self.subTest(terrain=name, difficulty=round(d, 3)):
                    mesh, origin = fn(d)
                    _assert_watertight_tile(self, mesh, origin, size=size)

    def test_monotonic_progression_and_exact_challenge_dimensions(self):
        size = (8.0, 8.0)

        # 1. Scree slope climbs steeper from L0 (~10 deg) to L9 (~32 deg)
        _, o0 = build_mountain_scree_slope_mesh(size, 0.0)
        _, o9 = build_mountain_scree_slope_mesh(size, 1.0)
        self.assertAlmostEqual(float(o0[2]), -4.40 * math.tan(math.radians(10.0)), places=4)
        self.assertAlmostEqual(float(o9[2]), -4.40 * math.tan(math.radians(32.0)), places=4)
        self.assertLess(float(o9[2]), float(o0[2]) - 1.5)

        # 2. Boulder + log field grows taller from L0 to L9 while spawn stays flat at z=0
        m0, b0 = build_mountain_boulder_log_mesh(size, 0.0)
        m9, b9 = build_mountain_boulder_log_mesh(size, 1.0)
        self.assertAlmostEqual(float(b0[2]), 0.0, places=6)
        self.assertAlmostEqual(float(b9[2]), 0.0, places=6)
        self.assertGreater(float(m9.bounds[1, 2]), float(m0.bounds[1, 2]) + 0.08)
        self.assertGreaterEqual(float(m9.bounds[1, 2]), 0.15)

        # 3. Elevated platform + chasm gaps grow from 0.25 -> 0.70 m height & 0.14 -> 0.38 m gap
        p0, po0 = build_mountain_platform_gap_mesh(size, 0.0)
        p9, po9 = build_mountain_platform_gap_mesh(size, 1.0)
        self.assertAlmostEqual(float(po0[2]), 0.25, places=6)
        self.assertAlmostEqual(float(po9[2]), 0.70, places=6)
        self.assertAlmostEqual(float(p9.bounds[1, 2]), 0.70, places=6)

        # 4. Taishan ancient irregular stairs: non-uniform step widths & heights, clean z=0 exit
        t0, to0 = build_taishan_irregular_stairs_mesh(size, 0.0, inverted=True)
        t9, to9 = build_taishan_irregular_stairs_mesh(size, 1.0, inverted=True)
        self.assertLess(float(to9[2]), float(to0[2]) - 0.8)
        self.assertGreater(float(to0[2]), -2.0)

        # 5. Narrow mountain bridge: deck stays at z=0 while chasm deepens from 0.18 -> 0.45 m
        n0, no0 = build_mountain_narrow_bridge_mesh(size, 0.0)
        n9, no9 = build_mountain_narrow_bridge_mesh(size, 1.0)
        self.assertAlmostEqual(float(no0[2]), 0.0, places=6)
        self.assertAlmostEqual(float(no9[2]), 0.0, places=6)
        self.assertAlmostEqual(float(n0.bounds[0, 2]), -0.18 - 0.12, places=6)
        self.assertAlmostEqual(float(n9.bounds[0, 2]), -0.45 - 0.12, places=6)


if __name__ == "__main__":
    unittest.main()
