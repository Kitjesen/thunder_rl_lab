"""Unit tests verifying Newton MJWarp terrain friction floor across Thunder & Handstand tasks."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "source"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import torch

from thunder_lab3.tasks.handstand.config import HANDSTAND_FRICTION_RANGE
from thunder_lab3.tasks.thunder.config import (
    CERAMIC_TILE_FRICTION_PROB,
    CERAMIC_TILE_FRICTION_RANGE,
    DEFAULT_ROBOT_FRICTION,
    FRICTION_RANGE,
    TERRAIN_BASE_FRICTION,
)
from thunder_lab3.tasks.thunder.mdp.friction_floor import (
    apply_terrain_friction_floor,
    parse_eval_friction,
    sample_shared_floor_friction,
)


class ThunderFrictionFloorTests(unittest.TestCase):
    def test_terrain_friction_below_all_randomized_minima(self):
        self.assertAlmostEqual(TERRAIN_BASE_FRICTION, 0.01)
        self.assertLess(TERRAIN_BASE_FRICTION, FRICTION_RANGE[0])
        self.assertLess(TERRAIN_BASE_FRICTION, HANDSTAND_FRICTION_RANGE[0])
        self.assertGreaterEqual(DEFAULT_ROBOT_FRICTION, 0.7)
        self.assertLessEqual(DEFAULT_ROBOT_FRICTION, 1.0)

    def test_apply_terrain_friction_floor_unmasks_low_friction(self):
        COLLIDE = 0x2
        VISIBLE = 0x1
        builder = types.SimpleNamespace(
            shape_flags=[COLLIDE, COLLIDE | VISIBLE, VISIBLE, COLLIDE],
            shape_body=[-1, 0, 1, 2],
            shape_material_mu=[1.0, 1.0, 0.77, 0.5],
        )
        rep = apply_terrain_friction_floor(builder, collide_flag=COLLIDE)
        self.assertFalse(rep.already_applied)
        self.assertEqual(rep.terrain_shapes, 1)
        self.assertEqual(rep.robot_shapes, 2)
        self.assertAlmostEqual(builder.shape_material_mu[0], TERRAIN_BASE_FRICTION)
        self.assertAlmostEqual(builder.shape_material_mu[1], DEFAULT_ROBOT_FRICTION)
        self.assertAlmostEqual(builder.shape_material_mu[2], 0.77)
        for sample_mu in (0.25, 0.33, 0.45, 0.85, 1.60):
            self.assertAlmostEqual(max(builder.shape_material_mu[0], sample_mu), sample_mu)
        rep2 = apply_terrain_friction_floor(builder, collide_flag=COLLIDE)
        self.assertTrue(rep2.already_applied)
        with self.assertRaises(RuntimeError):
            apply_terrain_friction_floor(builder, terrain_mu=0.05, collide_flag=COLLIDE)

    def test_parse_eval_friction(self):
        key = "_TEST_THUNDER_EVAL_FRICTION"
        os.environ.pop(key, None)
        self.assertIsNone(parse_eval_friction(key))
        try:
            os.environ[key] = "0.33"
            self.assertAlmostEqual(parse_eval_friction(key), 0.33)
            os.environ[key] = "-0.1"
            with self.assertRaises(ValueError):
                parse_eval_friction(key)
        finally:
            os.environ.pop(key, None)

    def test_all_tasks_wire_terrain_friction_floor(self):
        pkg = SRC_ROOT / "thunder_lab3" / "tasks"
        for rel in ("thunder/env_cfg.py", "handstand/env_cfg.py"):
            text = (pkg / rel).read_text(encoding="utf-8")
            self.assertIn("TERRAIN_BASE_FRICTION", text, rel)
            self.assertNotIn("static_friction=1.0", text, rel)
            self.assertNotIn("static_friction=1.", text, rel)
        rand_text = (pkg / "thunder/mdp/randomization.py").read_text(encoding="utf-8")
        self.assertIn("class NewtonThunderMJWarpManager", rand_text)
        self.assertIn("class randomize_floor_material", rand_text)
        self.assertIn("func=randomize_floor_material", rand_text)
        self.assertNotIn("func=mdp.randomize_rigid_body_material", rand_text)
        self.assertIn("terrain_friction_floor=TerrainFrictionFloorCfg()", rand_text)
        hs_text = (pkg / "handstand/env_cfg.py").read_text(encoding="utf-8")
        self.assertIn("func=randomize_floor_material", hs_text)
        self.assertNotIn("func=lab_mdp.randomize_rigid_body_material", hs_text)

    def test_sample_shared_floor_friction_whole_robot_ceramic_tile_coherence(self):
        torch.manual_seed(2026)
        samples = sample_shared_floor_friction(num_envs=4096, num_shapes=43)
        self.assertEqual(tuple(samples.shape), (4096, 43))
        ratio = samples.max(dim=1).values / samples.min(dim=1).values
        self.assertLessEqual(float(ratio.max().item()), 1.11)
        all_tile_frac = float((samples.max(dim=1).values <= CERAMIC_TILE_FRICTION_RANGE[1] * 1.051).float().mean().item())
        self.assertGreater(all_tile_frac, CERAMIC_TILE_FRICTION_PROB - 0.05)
        self.assertLess(all_tile_frac, CERAMIC_TILE_FRICTION_PROB + 0.05)


if __name__ == "__main__":
    unittest.main()
