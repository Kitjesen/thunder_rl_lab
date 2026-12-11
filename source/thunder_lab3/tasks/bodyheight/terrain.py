"""Multi-terrain generator for Thunder-BodyHeight-v0 (45% flat + 55% slopes/waves/rough/crossfall/thresholds)."""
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
    skew_threshold_terrain,
)

from .config import (
    BODYHEIGHT_TERRAIN_NUM_COLS,
    BODYHEIGHT_TERRAIN_NUM_ROWS,
    BODYHEIGHT_TERRAIN_PROPORTIONS,
)


def bodyheight_terrain_cfg() -> TerrainGeneratorCfg:
    """Curriculum multi-terrain tailored for moving body-height modulation (0.14-0.52 m flat, 0.24-0.50 m uneven)."""
    p = BODYHEIGHT_TERRAIN_PROPORTIONS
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
                slope_range=(0.0, 0.34),  # up to ~18.8 deg
                platform_width=2.0,
                border_width=0.25,
                hybrid_rough_slope=True,
                rough_slope_deg_range=(0.0, 18.0),
                rough_bump_range=(0.008, 0.025),
            ),
            "hf_pyramid_slope_inv": ThunderHybridInvertedPyramidSlopeTerrainCfg(
                proportion=p["hf_pyramid_slope_inv"],
                slope_range=(0.0, 0.34),
                platform_width=2.0,
                border_width=0.25,
                hybrid_rough_slope=True,
                rough_slope_deg_range=(0.0, 18.0),
                rough_bump_range=(0.008, 0.025),
            ),
            "wave": ThunderMeshTerrainCfg(
                function=moguls_wave_terrain,
                proportion=p["wave"],
                amp_range=(0.015, 0.080),
                skew_deg_range=(0.0, 20.0),
            ),
            "random_rough": ThunderMeshTerrainCfg(
                function=multiscale_rough_terrain,
                proportion=p["random_rough"],
                noise_range=(0.012, 0.055),
                swell_range=(0.010, 0.030),
                border_width=0.25,
            ),
            "crossfall": ThunderMeshTerrainCfg(
                function=crossfall_terrain,
                proportion=p["crossfall"],
                angle_deg_range=(2.0, 12.0),
            ),
            "skew_threshold": ThunderMeshTerrainCfg(
                function=skew_threshold_terrain,
                proportion=p["skew_threshold"],
                height_range=(0.015, 0.055),
                skew_deg_range=(0.0, 20.0),
            ),
        },
    )
