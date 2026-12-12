"""All-terrain 10-level curriculum generator for Thunder-Recovery-v0 (flat, slopes, rough, boxes, stairs, curbs, walls)."""
from __future__ import annotations

import math

import isaaclab.terrains as terrain_gen
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass

from go2_rl_lab.tasks.mixed.terrain import MeshFlatSlabTerrainCfg
from thunder_lab3.tasks.thunder.config import STAIR_STEP_WIDTH_DEFAULT, STAIR_STEP_WIDTH_RANGE
from thunder_lab3.tasks.thunder.terrain import (
    ThunderExactStairsGenerator,
    ThunderInvertedPyramidStairsTerrainCfg,
    ThunderPyramidStairsTerrainCfg,
    gradual_random_grid_terrain,
    progressive_rough,
    pyramid_slope,
)
from .config import build_curb_step_ledges_mesh, build_walled_corridor_corners_mesh


def curb_step_ledges_terrain(difficulty: float, cfg: MeshCurbStepLedgesTerrainCfg):
    lo, hi = float(cfg.step_height_range[0]), float(cfg.step_height_range[1])
    step_h = lo + float(difficulty) * (hi - lo)
    mesh, origin = build_curb_step_ledges_mesh(
        size=tuple(float(v) for v in cfg.size),
        step_height=step_h,
        border_width=float(cfg.border_width),
        base_thickness=float(cfg.base_thickness),
    )
    return [mesh], origin


def walled_corridor_corners_terrain(difficulty: float, cfg: MeshWalledCorridorCornersTerrainCfg):
    wide, narrow = float(cfg.aisle_width_range[0]), float(cfg.aisle_width_range[1])
    aisle_w = wide + float(difficulty) * (narrow - wide)
    mesh, origin = build_walled_corridor_corners_mesh(
        size=tuple(float(v) for v in cfg.size),
        aisle_width=aisle_w,
        wall_height=float(cfg.wall_height),
        wall_thickness=float(cfg.wall_thickness),
        border_margin=float(cfg.border_margin),
        base_thickness=float(cfg.base_thickness),
    )
    return [mesh], origin


@configclass
class MeshCurbStepLedgesTerrainCfg(SubTerrainBaseCfg):
    """Watertight alternating unilateral sidewalk-curb drop shelves (8..22 cm)."""

    function = curb_step_ledges_terrain
    step_height_range: tuple[float, float] = (0.08, 0.22)
    border_width: float = 0.60
    base_thickness: float = 0.10


@configclass
class MeshWalledCorridorCornersTerrainCfg(SubTerrainBaseCfg):
    """Watertight narrow cross-corridor (1.55..1.04 m) & 4x 90-deg L-corners with 0.75 m vertical walls."""

    function = walled_corridor_corners_terrain
    aisle_width_range: tuple[float, float] = (1.55, 1.04)
    wall_height: float = 0.75
    wall_thickness: float = 0.22
    border_margin: float = 0.80
    base_thickness: float = 0.10


def recovery_stage1_terrain_cfg() -> TerrainGeneratorCfg:
    """Stage-1 flat-back supine booster arena (60% flat, gentle slopes/rough/stairs, zero vertical walls/curbs).

    Concentrates ~20x more robots on flat-ground dead-flat 180 deg supine & side-to-standing before Stage-2 Polish
    restores the full 10x20 adversarial all-terrain arena (walls, curbs, 28 deg slopes, 20 cm boxes/stairs).
    """
    return TerrainGeneratorCfg(
        class_type=ThunderExactStairsGenerator,
        size=(8.0, 8.0),
        border_width=20.0,
        num_rows=10,
        num_cols=20,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        difficulty_range=(0.0, 1.0),
        use_cache=False,
        curriculum=True,
        color_scheme="none",
        sub_terrains={
            "flat": MeshFlatSlabTerrainCfg(proportion=0.60),
            "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.10,
                border_width=0.25,
                noise_range=(0.01, 0.06),
                noise_step=0.02,
                function=progressive_rough,
            ),
            "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=0.10,
                border_width=0.25,
                slope_range=(0.0, math.tan(math.radians(18.0))),
                platform_width=1.6,
                function=pyramid_slope,
            ),
            "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                proportion=0.10,
                border_width=0.25,
                slope_range=(0.0, math.tan(math.radians(18.0))),
                platform_width=1.6,
                function=pyramid_slope,
            ),
            "pyramid_stairs": ThunderPyramidStairsTerrainCfg(
                proportion=0.05,
                border_width=1.0,
                step_height_range=(0.05, 0.14),
                step_width=STAIR_STEP_WIDTH_DEFAULT,
                step_width_range=STAIR_STEP_WIDTH_RANGE,
                platform_width=2.0,
                holes=False,
            ),
            "pyramid_stairs_inv": ThunderInvertedPyramidStairsTerrainCfg(
                proportion=0.05,
                border_width=1.0,
                step_height_range=(0.05, 0.14),
                step_width=STAIR_STEP_WIDTH_DEFAULT,
                step_width_range=STAIR_STEP_WIDTH_RANGE,
                platform_width=2.0,
                holes=False,
            ),
        },
    )


def recovery_terrain_cfg() -> TerrainGeneratorCfg:
    """Full 10x20 adversarial all-terrain recovery arena (L0 easy -> L9 steep stairs/slopes/curbs/walls/boxes).

    Tile composition (20 columns exact):
      - 15% flat (paired with 50% slippery ceramic-tile mu=0.15..0.45 DR)
      - 10% progressive rough (2..10 cm gravel/uneven)
      - 20% pyramid slopes (up & down, 0..28 deg)
      - 15% discrete random boxes/steps (gradual 1..20 cm)
      - 20% exact box-ring stairs (up & down, 5..20 cm risers, 26..30 cm GB treads)
      - 10% unilateral sidewalk curb ledges (8..22 cm vertical drop lips)
      - 10% walled narrow corridors (1.55..1.04 m) & 90-deg L-corners (0.75 m vertical walls)
    """
    return TerrainGeneratorCfg(
        class_type=ThunderExactStairsGenerator,
        size=(8.0, 8.0),
        border_width=20.0,
        border_height=1.0,
        num_rows=10,
        num_cols=20,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        difficulty_range=(0.0, 1.0),
        use_cache=False,
        curriculum=True,
        color_scheme="none",
        sub_terrains={
            "flat": MeshFlatSlabTerrainCfg(proportion=0.20),
            "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.05,
                border_width=0.25,
                noise_range=(0.02, 0.10),
                noise_step=0.02,
                function=progressive_rough,
            ),
            "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=0.15,
                border_width=0.25,
                slope_range=(0.0, math.tan(math.radians(28.0))),
                platform_width=1.6,
                function=pyramid_slope,
            ),
            "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                proportion=0.15,
                border_width=0.25,
                slope_range=(0.0, math.tan(math.radians(28.0))),
                platform_width=1.6,
                function=pyramid_slope,
            ),
            "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=0.10,
                grid_width=0.45,
                grid_height_range=(0.01, 0.20),
                platform_width=1.6,
                holes=False,
                function=gradual_random_grid_terrain,
            ),
            "pyramid_stairs": ThunderPyramidStairsTerrainCfg(
                proportion=0.10,
                border_width=1.0,
                step_height_range=(0.05, 0.20),
                step_width=STAIR_STEP_WIDTH_DEFAULT,
                step_width_range=STAIR_STEP_WIDTH_RANGE,
                platform_width=2.0,
                holes=False,
            ),
            "pyramid_stairs_inv": ThunderInvertedPyramidStairsTerrainCfg(
                proportion=0.10,
                border_width=1.0,
                step_height_range=(0.05, 0.20),
                step_width=STAIR_STEP_WIDTH_DEFAULT,
                step_width_range=STAIR_STEP_WIDTH_RANGE,
                platform_width=2.0,
                holes=False,
            ),
            "curb_step_ledges": MeshCurbStepLedgesTerrainCfg(
                proportion=0.10,
                step_height_range=(0.08, 0.22),
                border_width=0.60,
            ),
            "walled_corridor_corners": MeshWalledCorridorCornersTerrainCfg(
                proportion=0.05,
                aisle_width_range=(1.55, 1.04),
                wall_height=0.75,
                wall_thickness=0.22,
                border_margin=0.80,
            ),
        },
    )
