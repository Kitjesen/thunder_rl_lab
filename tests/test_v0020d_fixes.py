"""Unit tests for v0.0.20d universal non-corridor tile exit, contiguous flat runway, and L6-L9 curriculum protection."""
from __future__ import annotations

import types
import unittest
from unittest import mock

import torch

from go2_rl_lab.utils.terrains.terrain import TerrainPositionLookup
from thunder_lab3.tasks.thunder import commands as CMD
from thunder_lab3.tasks.thunder import config as C
from thunder_lab3.tasks.thunder import env_cfg as E
from thunder_lab3.tasks.thunder.mdp import terms as T


class _Proxy:
    def __init__(self, t: torch.Tensor):
        self.torch = t


class TestV0020dFixes(unittest.TestCase):
    def test_01_config_and_terminations_wiring(self):
        self.assertEqual(C.VERSION, "0.0.20f")
        self.assertAlmostEqual(C.NON_CORRIDOR_TILE_EXIT_MARGIN_M, 0.40, places=4)
        self.assertAlmostEqual(C.FLAT_TILE_EXIT_PROBE_MARGIN_M, 0.50, places=4)
        self.assertAlmostEqual(C.NON_CORRIDOR_PROMOTE_MARGIN_M, 0.60, places=4)
        self.assertAlmostEqual(C.CURRICULUM_HIGHSPEED_DEMOTE_EXEMPT_MPS, 1.25, places=4)
        self.assertGreaterEqual(C.FRESH_TRACK_LIN_WEIGHT, 6.50)
        self.assertGreaterEqual(C.FRESH_TRACK_YAW_WEIGHT, 2.20)
        self.assertAlmostEqual(C.FLAT_ANTI_FLING_WEIGHT, -1.50, places=4)
        tc = E.FreshTerminationsCfg()
        self.assertFalse(hasattr(tc, "terrain_tile_exit"))
        self.assertIs(tc.corridor_tile_exit.func, T.corridor_tile_exit)
        self.assertTrue(tc.corridor_tile_exit.time_out)
        self.assertIs(tc.non_corridor_tile_exit.func, T.non_corridor_tile_exit)
        self.assertTrue(tc.non_corridor_tile_exit.time_out)

    def test_02_non_corridor_tile_exit_flat_runway_and_obstacle_seams(self):
        # Grid: 10 rows x 8 cols (size 8x8 -> x in [-40,+40], y in [-32,+32])
        # cols 0..3 -> flat (y in [-32, 0]); cols 4..7 -> pyramid_stairs (y in [0, +32])
        sub_t = {
            "flat": types.SimpleNamespace(proportion=0.5),
            "pyramid_stairs": types.SimpleNamespace(proportion=0.5),
        }
        gen = types.SimpleNamespace(num_rows=10, num_cols=8, size=(8.0, 8.0), sub_terrains=sub_t, curriculum=True)
        lookup = TerrainPositionLookup(gen, torch.device("cpu"))

        # 6 envs:
        # 0: flat, sprinted 22 m along X inside flat runway (x=+10, y=-16) -> False (keeps sprinting!)
        # 1: flat, 0.40 m from col-4 pyramid_stairs seam (x=0, y=-0.40) -> True (exits BEFORE stairs!)
        # 2: flat, 0.45 m from -X outer border cliff (x=-39.55, y=-16) -> True (exits BEFORE 1 m wall!)
        # 3: pyramid_stairs, 3.45 m from origin -> False (still finishing steps)
        # 4: pyramid_stairs, 3.65 m from origin -> True (cleared all 8 steps, exits BEFORE 4.0 m seam!)
        # 5: corridor_stairs, 3.90 m from origin -> False (corridors handled by corridor_tile_exit)
        origins = torch.tensor([
            [-12.0, -16.0, 0.0],
            [0.0, -4.0, 0.0],
            [-36.0, -16.0, 0.0],
            [4.0, 12.0, 0.0],
            [4.0, 12.0, 0.0],
            [4.0, 20.0, 0.0],
        ], dtype=torch.float32)
        pos = torch.tensor([
            [10.0, -16.0, 0.4],
            [0.0, -0.40, 0.4],
            [-39.55, -16.0, 0.4],
            [7.45, 12.0, 0.4],
            [7.65, 12.0, 0.4],
            [7.90, 20.0, 0.4],
        ], dtype=torch.float32)

        class _Scene(dict):
            pass

        terrain_obj = types.SimpleNamespace(
            cfg=types.SimpleNamespace(terrain_type="generator", terrain_generator=gen),
            _position_lookup=lookup,
        )
        sc = _Scene(robot=types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=_Proxy(pos))))
        sc.terrain = terrain_obj
        sc.env_origins = origins
        env = types.SimpleNamespace(num_envs=6, device=torch.device("cpu"), scene=sc)

        assigned = {
            "flat": torch.tensor([True, True, True, False, False, False]),
            "pyramid_stairs": torch.tensor([False, False, False, True, True, False]),
        }
        with mock.patch.object(T, "get_assigned_terrain_masks", return_value=assigned),              mock.patch.object(T, "corridor_stairs", return_value=torch.tensor([False, False, False, False, False, True])),              mock.patch.object(T, "corridor_slopes", return_value=torch.zeros(6, dtype=torch.bool)),              mock.patch.object(T, "ramp_jump_drops", return_value=torch.zeros(6, dtype=torch.bool)),              mock.patch.object(T, "one_way_mountains", return_value=torch.zeros(6, dtype=torch.bool)):
            out = T.non_corridor_tile_exit(env)
        self.assertEqual(out.tolist(), [False, True, True, False, True, False])

    def test_03_corridor_tile_exit_backward_edge_guard(self):
        pos = torch.tensor([
            [5.80, 0.0, 0.0],   # still climbing -> False
            [6.40, 0.0, 0.0],   # reached exit landing -> True
            [-0.95, 0.0, 0.0],  # backed off start pad toward previous row cliff -> True
            [-0.50, 0.0, 0.0],  # still safely on start pad -> False
        ], dtype=torch.float32)

        class _Scene(dict):
            pass

        sc = _Scene(robot=types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=_Proxy(pos))))
        sc.terrain = types.SimpleNamespace(cfg=types.SimpleNamespace(terrain_generator=types.SimpleNamespace(size=(8.0, 8.0))))
        sc.env_origins = torch.zeros(4, 3)
        env = types.SimpleNamespace(num_envs=4, device=torch.device("cpu"), scene=sc)
        with mock.patch.object(T, "corridor_stairs", return_value=torch.ones(4, dtype=torch.bool)),              mock.patch.object(T, "corridor_slopes", return_value=torch.zeros(4, dtype=torch.bool)),              mock.patch.object(T, "ramp_jump_drops", return_value=torch.zeros(4, dtype=torch.bool)),              mock.patch.object(T, "one_way_mountains", return_value=torch.zeros(4, dtype=torch.bool)):
            ex = T.corridor_tile_exit(env)
        self.assertEqual(ex.tolist(), [False, True, True, False])

    def test_04_curriculum_promote_at_360m_and_highspeed_demote_protection(self):
        # 6 envs:
        # 0: pyramid_stairs_inv, clean tile exit at 3.60 m (normal 1.0 m/s) -> UP=True, DOWN=False
        # 1: pyramid_stairs_inv, crashed at normal 1.0 m/s -> UP=False, DOWN=True (honest demotion!)
        # 2: pyramid_stairs_inv, crashed at exploratory 2.2 m/s -> UP=False, DOWN=False (no L6->L1 collapse!)
        # 3: pyramid_stairs_inv, succeeded at 2.2 m/s (3.60 m) -> UP=True, DOWN=False
        # 4: flat, crashed at 3.5 m/s -> UP=False, DOWN=True (flat NEVER exempt!)
        # 5: boxes, safe progress 1.0 m/s under 2.5 m/s cmd for 10 s (10 m vs 25 m cmd, capped to 15 m*0.5=7.5 m) -> UP=True, DOWN=False
        n = 6
        lvl = object.__new__(CMD.ThunderTerrainLevels)
        lvl._terrain_names = ["flat", "pyramid_stairs_inv", "boxes"]
        lvl._terrain_masks = {
            "flat": torch.tensor([False, False, False, False, True, False]),
            "pyramid_stairs_inv": torch.tensor([True, True, True, True, False, False]),
            "boxes": torch.tensor([False, False, False, False, False, True]),
        }
        lvl._terrain_has_envs = {k: True for k in lvl._terrain_names}
        lvl._up_rate = torch.zeros(3)
        lvl._down_rate = torch.zeros(3)
        lvl._rate_seen = torch.zeros(3, dtype=torch.bool)
        lvl._max_levels_reached = torch.zeros(3)

        recorded = {}

        class _Terrain:
            cfg = types.SimpleNamespace(terrain_generator=types.SimpleNamespace(size=(8.0, 8.0), num_rows=10, sub_terrain_border_width=0.0))
            terrain_levels = torch.full((n,), 6, dtype=torch.long)

            def update_env_origins(self, ids, move_up, move_down):
                recorded["up"] = move_up.tolist()
                recorded["down"] = move_down.tolist()

        cmd = types.SimpleNamespace(
            accumulate=lambda ids: None,
            max_move_distance=torch.tensor([3.60, 1.20, 1.20, 3.60, 2.00, 3.60]),
            projected_move_distance=torch.tensor([3.60, 1.20, 1.20, 3.60, 2.00, 10.0]),
            commanded_move_distance=torch.tensor([4.00, 4.00, 8.00, 6.00, 10.0, 25.0]),
            had_stair_maneuver=torch.zeros(n, dtype=torch.bool),
            had_slope_park=torch.zeros(n, dtype=torch.bool),
            ep_max_cmd_lin=torch.tensor([1.00, 1.00, 2.20, 2.20, 3.50, 2.50]),
            cfg=types.SimpleNamespace(resampling_time=10.0),
        )
        env = types.SimpleNamespace(
            num_envs=n,
            device=torch.device("cpu"),
            step_dt=0.02,
            episode_length_buf=torch.full((n,), 500, dtype=torch.long),
            reset_terminated=torch.tensor([False, True, True, False, True, False]),
            scene=types.SimpleNamespace(terrain=_Terrain()),
            command_manager=types.SimpleNamespace(get_term=lambda name: cmd),
        )
        with mock.patch.object(CMD, "rebalance_reset_env_terrains", return_value=False):
            lvl(env, torch.arange(n))
        self.assertEqual(recorded["up"], [True, False, False, True, False, True])
        self.assertEqual(recorded["down"], [False, True, False, False, True, False])


if __name__ == "__main__":
    unittest.main()
