"""16-terrain, 32-column all-terrain generator for Thunder-BodyHeight-v0 (v0.4.6).

Preserves 28.1% flat ground for full 0.08-0.52 m height modulation, planted skid-steer spin,
whisper-skim turning, and lateral strafing, while adding stairs up/down (5-22 cm), urban curbs
(5-22 cm), discrete stepping blocks, 32-deg smooth / 28-deg rough slopes, and deeper outdoor terrain.
"""
import math

from isaaclab.terrains import TerrainGeneratorCfg
from go2_rl_lab.tasks.mixed.terrain import MeshFlatSlabTerrainCfg

from thunder_lab3.tasks.thunder.config import (
    BOXES_MAX_ADJACENT_DROP_M,
    CORRIDOR_STAIR_HEIGHT_JITTER,
    LONG_STAIR_STEP_WIDTH_RANGE,
    STAIR_PYRAMID_BORDER_WIDTH_M,
    STAIR_PYRAMID_PLATFORM_WIDTH_M,
    STAIR_STEP_WIDTH_RANGE,
    WIDE_STAIR_STEP_WIDTH_RANGE,
)
from thunder_lab3.tasks.thunder.terrain import (
    ThunderExactStairsGenerator,
    ThunderHybridInvertedPyramidSlopeTerrainCfg,
    ThunderHybridPyramidSlopeTerrainCfg,
    ThunderInvertedPyramidStairsTerrainCfg,
    ThunderMeshTerrainCfg,
    ThunderPyramidStairsTerrainCfg,
    bounded_boxes_terrain,
    corridor_stairs_terrain,
    crossfall_terrain,
    moguls_wave_terrain,
    multiscale_rough_terrain,
    offset_pavers_terrain,
    pyramid_slope,
    shallow_gutter_terrain,
    single_curb_step_terrain,
    skew_threshold_terrain,
)
from thunder_lab3.tasks.thunder.terrain_builders import build_bidirectional_ramp_mesh, build_speed_bump_mesh

from .config import (
    BODYHEIGHT_TERRAIN_NUM_COLS,
    BODYHEIGHT_TERRAIN_NUM_ROWS,
    BODYHEIGHT_TERRAIN_PROPORTIONS,
)


def speed_bump_terrain(difficulty, cfg):
    mesh, origin = build_speed_bump_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        height_range=tuple(float(v) for v in cfg.height_range),
    )
    return [mesh], origin


def bidirectional_ramp_terrain(difficulty, cfg):
    rng = getattr(cfg, "_thunder_rng", None)
    seed = int(rng.integers(0, 100000)) if rng is not None else 0
    mesh, origin = build_bidirectional_ramp_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        slope_deg_range=tuple(float(v) for v in cfg.angle_deg_range),
        bump_range=tuple(float(v) for v in cfg.amp_range),
        seed=seed,
    )
    return [mesh], origin


def bodyheight_terrain_cfg() -> TerrainGeneratorCfg:
    """Unified 18-terrain curriculum: flat + speed bumps + 35-deg bidirectional & pyramid slopes + stairs/curbs/boxes + rough."""
    p = BODYHEIGHT_TERRAIN_PROPORTIONS
    max_slope_tan = math.tan(math.radians(35.0))
    return TerrainGeneratorCfg(
        class_type=ThunderExactStairsGenerator,
        size=(8.0, 8.0),
        border_width=20.0,
        border_height=1.0,
        num_rows=BODYHEIGHT_TERRAIN_NUM_ROWS,
        num_cols=BODYHEIGHT_TERRAIN_NUM_COLS,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        difficulty_range=(0.0, 1.0),
        use_cache=False,
        curriculum=True,
        color_scheme="none",
        sub_terrains={
            "flat": MeshFlatSlabTerrainCfg(proportion=p["flat"]),
            "speed_bump": ThunderMeshTerrainCfg(
                function=speed_bump_terrain,
                proportion=p["speed_bump"],
                height_range=(0.012, 0.035),
                border_width=0.25,
            ),
            "pyramid_stairs_inv": ThunderInvertedPyramidStairsTerrainCfg(
                proportion=p["pyramid_stairs_inv"],
                border_width=STAIR_PYRAMID_BORDER_WIDTH_M,
                step_height_range=(0.05, 0.22),
                step_width=0.30,
                step_width_range=STAIR_STEP_WIDTH_RANGE,
                platform_width=STAIR_PYRAMID_PLATFORM_WIDTH_M,
                holes=False,
            ),
            "pyramid_stairs": ThunderPyramidStairsTerrainCfg(
                proportion=p["pyramid_stairs"],
                border_width=STAIR_PYRAMID_BORDER_WIDTH_M,
                step_height_range=(0.05, 0.22),
                step_width=0.30,
                step_width_range=STAIR_STEP_WIDTH_RANGE,
                platform_width=STAIR_PYRAMID_PLATFORM_WIDTH_M,
                holes=False,
            ),
            "long_stairs_up": ThunderMeshTerrainCfg(
                proportion=p["long_stairs_up"],
                function=corridor_stairs_terrain,
                inverted=True,
                step_height_range=(0.05, 0.22),
                step_width=0.30,
                step_width_range=LONG_STAIR_STEP_WIDTH_RANGE,
                step_height_jitter=CORRIDOR_STAIR_HEIGHT_JITTER,
                max_stair_run=4.80,
            ),
            "wide_stairs_up": ThunderMeshTerrainCfg(
                proportion=p["wide_stairs_up"],
                function=corridor_stairs_terrain,
                inverted=True,
                step_height_range=(0.05, 0.20),
                step_width=0.60,
                step_width_range=WIDE_STAIR_STEP_WIDTH_RANGE,
                step_height_jitter=CORRIDOR_STAIR_HEIGHT_JITTER,
                max_stair_run=4.80,
            ),
            "wide_stairs_down": ThunderMeshTerrainCfg(
                proportion=p["wide_stairs_down"],
                function=corridor_stairs_terrain,
                inverted=False,
                step_height_range=(0.05, 0.20),
                step_width=0.60,
                step_width_range=WIDE_STAIR_STEP_WIDTH_RANGE,
                step_height_jitter=CORRIDOR_STAIR_HEIGHT_JITTER,
                max_stair_run=4.80,
            ),
            "single_curb_step": ThunderMeshTerrainCfg(
                proportion=p["single_curb_step"],
                function=single_curb_step_terrain,
                curb_height_range=(0.05, 0.22),
            ),
            "boxes": ThunderMeshTerrainCfg(
                proportion=p["boxes"],
                function=bounded_boxes_terrain,
                grid_width=0.45,
                platform_width=2.0,
                max_adjacent_drop=BOXES_MAX_ADJACENT_DROP_M,
            ),
            "hf_pyramid_slope": ThunderHybridPyramidSlopeTerrainCfg(
                proportion=p["hf_pyramid_slope"],
                slope_range=(0.0, max_slope_tan),  # up to 35 deg smooth / 30 deg rough ramps
                platform_width=2.0,
                border_width=0.25,
                function=pyramid_slope,
                hybrid_rough_slope=True,
                rough_slope_deg_range=(0.0, 30.0),
                rough_bump_range=(0.012, 0.036),
            ),
            "hf_pyramid_slope_inv": ThunderHybridInvertedPyramidSlopeTerrainCfg(
                proportion=p["hf_pyramid_slope_inv"],
                slope_range=(0.0, max_slope_tan),
                platform_width=2.0,
                border_width=0.25,
                function=pyramid_slope,
                hybrid_rough_slope=True,
                rough_slope_deg_range=(0.0, 30.0),
                rough_bump_range=(0.012, 0.036),
            ),
            "bidirectional_ramp": ThunderMeshTerrainCfg(
                function=bidirectional_ramp_terrain,
                proportion=p["bidirectional_ramp"],
                angle_deg_range=(8.0, 35.0),
                amp_range=(0.010, 0.028),
                border_width=0.35,
            ),
            "random_rough": ThunderMeshTerrainCfg(
                function=multiscale_rough_terrain,
                proportion=p["random_rough"],
                noise_range=(0.020, 0.085),
                swell_range=(0.015, 0.040),
                border_width=0.25,
            ),
            "offset_pavers": ThunderMeshTerrainCfg(
                function=offset_pavers_terrain,
                proportion=p["offset_pavers"],
                height_range=(0.020, 0.080),
            ),
            "shallow_gutter": ThunderMeshTerrainCfg(
                function=shallow_gutter_terrain,
                proportion=p["shallow_gutter"],
                depth_range=(0.020, 0.065),
                skew_deg_range=(0.0, 20.0),
            ),
            "wave": ThunderMeshTerrainCfg(
                function=moguls_wave_terrain,
                proportion=p["wave"],
                amp_range=(0.020, 0.110),
                skew_deg_range=(0.0, 22.0),
            ),
            "crossfall": ThunderMeshTerrainCfg(
                function=crossfall_terrain,
                proportion=p["crossfall"],
                angle_deg_range=(2.0, 16.0),
            ),
            "skew_threshold": ThunderMeshTerrainCfg(
                function=skew_threshold_terrain,
                proportion=p["skew_threshold"],
                height_range=(0.020, 0.075),
                skew_deg_range=(0.0, 22.0),
            ),
        },
    )
