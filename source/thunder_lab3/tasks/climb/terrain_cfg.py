"""Exact watertight high-platform curriculum meshes (10 cm -> 100 cm) for Thunder V5."""
from __future__ import annotations

import copy

import numpy as np
import torch
import isaaclab.terrains as terrain_gen
from go2_rl_lab.tasks.mixed.terrain import MeshFlatSlabTerrainCfg, PerSubTerrainSlopeThresholdGenerator
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass

from thunder_lab3.tasks.thunder.terrain import ThunderTerrainImporter, ThunderTerrainImporterCfg

from .config import (
    CLIMB_HEIGHT_RANGE_M,
    CLIMB_TERRAIN,
    build_box_ring_up_mesh,
    build_stepped_high_platform_mesh,
    climb_level_height_m,
    difficulty_to_row_index,
)


def _dispatch_in_generator(difficulty: float, cfg: SubTerrainBaseCfg):
    raise RuntimeError("Use ThunderClimbTerrainGenerator to instantiate climb sub-terrains.")


@configclass
class BoxRingUpTerrainCfg(SubTerrainBaseCfg):
    """4-sided single-wall high platform surrounding a flat spawn arena."""

    function = _dispatch_in_generator
    height_range: tuple[float, float] = CLIMB_HEIGHT_RANGE_M
    platform_width_range: tuple[float, float] = CLIMB_TERRAIN["platform_width_range"]
    num_rows: int = CLIMB_TERRAIN["num_rows"]


@configclass
class SteppedHighPlatformTerrainCfg(SubTerrainBaseCfg):
    """2-stage concentric stepped high platform (0 -> 0.5*H -> H)."""

    function = _dispatch_in_generator
    height_range: tuple[float, float] = CLIMB_HEIGHT_RANGE_M
    platform_width_range: tuple[float, float] = CLIMB_TERRAIN["platform_width_range"]
    mid_tread_width: float = CLIMB_TERRAIN["mid_tread_width"]
    num_rows: int = CLIMB_TERRAIN["num_rows"]


class ThunderClimbTerrainGenerator(PerSubTerrainSlopeThresholdGenerator):
    """Mixed mesh generator for Thunder's 14-row (10 cm -> 140 cm, 10 cm/row) high-platform curriculum."""

    def __init__(self, cfg, device: str = "cpu"):
        self._climb_wall_table = np.zeros((int(cfg.num_rows), int(cfg.num_cols), 5), dtype=np.float32)
        self._last_tile_wall_meta = (0.0, 0.0, 0.0, 0.0, 0.0)
        super().__init__(cfg, device=device)
        self.terrain_mesh._thunder_climb_wall_table = self._climb_wall_table

    def _get_terrain_mesh(self, difficulty: float, cfg: SubTerrainBaseCfg):
        work_cfg = copy.deepcopy(cfg)
        if isinstance(work_cfg, BoxRingUpTerrainCfg):
            row_idx = difficulty_to_row_index(difficulty, work_cfg.num_rows)
            h = climb_level_height_m(row_idx, work_cfg.num_rows, work_cfg.height_range)
            lo, hi = work_cfg.platform_width_range
            pw = float(self.np_rng.uniform(float(lo), float(hi))) if hi > lo else float(lo)
            self._last_tile_wall_meta = (1.0, 0.5 * pw, float(h), 0.0, 0.0)
            mesh, origin = build_box_ring_up_mesh(
                size=tuple(float(v) for v in work_cfg.size),
                platform_width=pw,
                wall_height=h,
            )
            transform = np.eye(4)
            transform[:2, 3] = -work_cfg.size[0] * 0.5, -work_cfg.size[1] * 0.5
            mesh.apply_transform(transform)
            return mesh, np.asarray(origin, dtype=np.float64) + transform[:3, 3]

        if isinstance(work_cfg, SteppedHighPlatformTerrainCfg):
            row_idx = difficulty_to_row_index(difficulty, work_cfg.num_rows)
            h = climb_level_height_m(row_idx, work_cfg.num_rows, work_cfg.height_range)
            lo, hi = work_cfg.platform_width_range
            pw = float(self.np_rng.uniform(float(lo), float(hi))) if hi > lo else float(lo)
            self._last_tile_wall_meta = (
                2.0,
                0.5 * pw,
                0.5 * float(h),
                0.5 * pw + float(work_cfg.mid_tread_width),
                float(h),
            )
            mesh, origin = build_stepped_high_platform_mesh(
                size=tuple(float(v) for v in work_cfg.size),
                platform_width=pw,
                total_height=h,
                mid_tread_width=float(work_cfg.mid_tread_width),
            )
            transform = np.eye(4)
            transform[:2, 3] = -work_cfg.size[0] * 0.5, -work_cfg.size[1] * 0.5
            mesh.apply_transform(transform)
            return mesh, np.asarray(origin, dtype=np.float64) + transform[:3, 3]

        self._last_tile_wall_meta = (0.0, 0.0, 0.0, 0.0, 0.0)
        return super()._get_terrain_mesh(difficulty, work_cfg)

    def _add_sub_terrain(self, mesh, origin, row: int, col: int, sub_terrain_cfg: SubTerrainBaseCfg):
        super()._add_sub_terrain(mesh, origin, row, col, sub_terrain_cfg)
        self._climb_wall_table[int(row), int(col)] = self._last_tile_wall_meta


class ThunderClimbTerrainImporter(ThunderTerrainImporter):
    """Terrain importer retaining exact generated per-tile wall coordinates for climb barriers."""

    def import_mesh(self, name: str, mesh) -> None:
        super().import_mesh(name, mesh)
        wall_table = getattr(mesh, "_thunder_climb_wall_table", None)
        if wall_table is not None:
            self.climb_wall_table = torch.as_tensor(wall_table, dtype=torch.float32, device=self.device)


@configclass
class ThunderClimbTerrainImporterCfg(ThunderTerrainImporterCfg):
    class_type: type = ThunderClimbTerrainImporter


def climb_terrain_cfg() -> TerrainGeneratorCfg:
    """Build the 14-row (10 cm -> 140 cm, 10 cm/row) high-platform curriculum generator."""
    sub_terrains: dict[str, SubTerrainBaseCfg] = {
        "box_ring_up": BoxRingUpTerrainCfg(
            proportion=CLIMB_TERRAIN["box_ring_up_proportion"],
            height_range=CLIMB_TERRAIN["height_range"],
            platform_width_range=CLIMB_TERRAIN["platform_width_range"],
            num_rows=CLIMB_TERRAIN["num_rows"],
        ),
        "stepped_high_platform": SteppedHighPlatformTerrainCfg(
            proportion=CLIMB_TERRAIN["stepped_high_platform_proportion"],
            height_range=CLIMB_TERRAIN["height_range"],
            platform_width_range=CLIMB_TERRAIN["platform_width_range"],
            mid_tread_width=CLIMB_TERRAIN["mid_tread_width"],
            num_rows=CLIMB_TERRAIN["num_rows"],
        ),
        "flat": MeshFlatSlabTerrainCfg(
            proportion=CLIMB_TERRAIN["flat_proportion"],
        ),
    }
    return TerrainGeneratorCfg(
        class_type=ThunderClimbTerrainGenerator,
        size=CLIMB_TERRAIN["size"],
        border_width=CLIMB_TERRAIN["border_width"],
        num_rows=CLIMB_TERRAIN["num_rows"],
        num_cols=CLIMB_TERRAIN["num_cols"],
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        difficulty_range=(0.0, 1.0),
        use_cache=False,
        curriculum=True,
        color_scheme="none",
        sub_terrains=sub_terrains,
    )


__all__ = [
    "BoxRingUpTerrainCfg",
    "SteppedHighPlatformTerrainCfg",
    "ThunderClimbTerrainGenerator",
    "ThunderClimbTerrainImporter",
    "ThunderClimbTerrainImporterCfg",
    "ThunderTerrainImporterCfg",
    "build_box_ring_up_mesh",
    "build_stepped_high_platform_mesh",
    "climb_level_height_m",
    "climb_terrain_cfg",
    "difficulty_to_row_index",
]
