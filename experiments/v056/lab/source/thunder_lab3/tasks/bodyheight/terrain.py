"""Multi-terrain generator for Thunder-BodyHeight-v0 (30% flat + 70% gravel/pavers/gutters/24-deg slopes/waves/crossfall/thresholds)."""
import math

from isaaclab.terrains import TerrainGeneratorCfg
from go2_rl_lab.tasks.mixed.terrain import MeshFlatSlabTerrainCfg

from thunder_lab3.tasks.thunder.terrain import (
    ThunderExactStairsGenerator,
    ThunderHybridInvertedPyramidSlopeTerrainCfg,
    ThunderHybridPyramidSlopeTerrainCfg,
    ThunderMeshTerrainCfg,
    crossfall_terrain,
    moguls_wave_terrain,
    multiscale_rough_terrain,
    offset_pavers_terrain,
    shallow_gutter_terrain,
    skew_threshold_terrain,
)

from .config import (
    BODYHEIGHT_TERRAIN_NUM_COLS,
    BODYHEIGHT_TERRAIN_NUM_ROWS,
    BODYHEIGHT_TERRAIN_PROPORTIONS,
)


def bodyheight_terrain_cfg() -> TerrainGeneratorCfg:
    """Curriculum multi-terrain tailored for moving body-height modulation + outdoor gravel, pavers, gutters & 24-deg ramps."""
    p = BODYHEIGHT_TERRAIN_PROPORTIONS
    max_slope_tan = math.tan(math.radians(24.0))
    return TerrainGeneratorCfg(
        class_type=ThunderExactStairsGenerator,
        size=(8.0, 8.0),
        border_width=20.0,
        num_rows=BODYHEIGHT_TERRAIN_NUM_ROWS,
        num_cols=BODYHEIGHT_TERRAIN_NUM_COLS,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        curriculum=True,
        sub_terrains={
            "flat": MeshFlatSlabTerrainCfg(proportion=p["flat"]),
            "hf_pyramid_slope": ThunderHybridPyramidSlopeTerrainCfg(
                proportion=p["hf_pyramid_slope"],
                slope_range=(0.0, max_slope_tan),  # up to 24 deg garage/outdoor ramps
                platform_width=2.0,
                border_width=0.25,
                hybrid_rough_slope=True,
                rough_slope_deg_range=(0.0, 22.0),
                rough_bump_range=(0.010, 0.032),
            ),
            "hf_pyramid_slope_inv": ThunderHybridInvertedPyramidSlopeTerrainCfg(
                proportion=p["hf_pyramid_slope_inv"],
                slope_range=(0.0, max_slope_tan),
                platform_width=2.0,
                border_width=0.25,
                hybrid_rough_slope=True,
                rough_slope_deg_range=(0.0, 22.0),
                rough_bump_range=(0.010, 0.032),
            ),
            "random_rough": ThunderMeshTerrainCfg(
                function=multiscale_rough_terrain,
                proportion=p["random_rough"],
                noise_range=(0.015, 0.065),
                swell_range=(0.012, 0.035),
                border_width=0.25,
            ),
            "offset_pavers": ThunderMeshTerrainCfg(
                function=offset_pavers_terrain,
                proportion=p["offset_pavers"],
                height_range=(0.015, 0.065),
            ),
            "shallow_gutter": ThunderMeshTerrainCfg(
                function=shallow_gutter_terrain,
                proportion=p["shallow_gutter"],
                depth_range=(0.018, 0.055),
                skew_deg_range=(0.0, 20.0),
            ),
            "wave": ThunderMeshTerrainCfg(
                function=moguls_wave_terrain,
                proportion=p["wave"],
                amp_range=(0.015, 0.085),
                skew_deg_range=(0.0, 20.0),
            ),
            "crossfall": ThunderMeshTerrainCfg(
                function=crossfall_terrain,
                proportion=p["crossfall"],
                angle_deg_range=(2.0, 14.0),
            ),
            "skew_threshold": ThunderMeshTerrainCfg(
                function=skew_threshold_terrain,
                proportion=p["skew_threshold"],
                height_range=(0.015, 0.060),
                skew_deg_range=(0.0, 20.0),
            ),
        },
    )
