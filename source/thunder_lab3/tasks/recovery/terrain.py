"""All-terrain 10-level curriculum generator for Thunder-Recovery-v0 (flat, slopes, rough, boxes, stairs)."""
from __future__ import annotations

import math

import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg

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


def recovery_terrain_cfg() -> TerrainGeneratorCfg:
    """Full 10x20 all-terrain recovery arena (L0 easy -> L9 steep slopes/stairs/boxes/rough).

    Tile composition:
      - 20% flat (paired with 40% slippery ceramic-tile mu=0.22..0.45 DR)
      - 15% progressive rough (2..10 cm gravel/uneven)
      - 25% pyramid slopes (up & down, 0..28 deg)
      - 15% discrete random boxes/steps (gradual 1..20 cm)
      - 25% exact box-ring stairs (up & down, 5..20 cm risers, 26..30 cm GB treads)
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
                proportion=0.15,
                border_width=0.25,
                noise_range=(0.02, 0.10),
                noise_step=0.02,
                function=progressive_rough,
            ),
            "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=0.125,
                border_width=0.25,
                slope_range=(0.0, math.tan(math.radians(28.0))),
                platform_width=1.6,
                function=pyramid_slope,
            ),
            "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                proportion=0.125,
                border_width=0.25,
                slope_range=(0.0, math.tan(math.radians(28.0))),
                platform_width=1.6,
                function=pyramid_slope,
            ),
            "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=0.15,
                grid_width=0.45,
                grid_height_range=(0.01, 0.20),
                platform_width=1.6,
                holes=False,
                function=gradual_random_grid_terrain,
            ),
            "pyramid_stairs": ThunderPyramidStairsTerrainCfg(
                proportion=0.125,
                border_width=1.0,
                step_height_range=(0.05, 0.20),
                step_width=STAIR_STEP_WIDTH_DEFAULT,
                step_width_range=STAIR_STEP_WIDTH_RANGE,
                platform_width=2.0,
                holes=False,
            ),
            "pyramid_stairs_inv": ThunderInvertedPyramidStairsTerrainCfg(
                proportion=0.125,
                border_width=1.0,
                step_height_range=(0.05, 0.20),
                step_width=STAIR_STEP_WIDTH_DEFAULT,
                step_width_range=STAIR_STEP_WIDTH_RANGE,
                platform_width=2.0,
                holes=False,
            ),
        },
    )
