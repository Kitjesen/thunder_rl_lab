"""Thunder's eight terrain definitions with Go2's native generator/importer utilities."""
import copy
import math
import numpy as np
import torch
import trimesh
import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg
from go2_rl_lab.tasks.mixed.terrain import PerSubTerrainSlopeThresholdGenerator,MeshFlatSlabTerrainCfg
from go2_rl_lab.tasks.mixed.terrain_mesh import MixedTerrainImporter
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from .config import (
    BOXES_MAX_ADJACENT_DROP_M,
    CORRIDOR_STAIR_HEIGHT_JITTER,
    FRESH_TERRAIN_NUM_COLS,
    FRESH_TERRAIN_PROPORTIONS,
    LONG_STAIR_STEP_WIDTH_RANGE,
    STAIR_PYRAMID_BORDER_WIDTH_M,
    STAIR_PYRAMID_PLATFORM_WIDTH_M,
    STAIR_STEP_WIDTH_RANGE,
    TERRAIN_L9_RECYCLE_HIGH_PROB,
    TERRAIN_L9_RECYCLE_MIN_LEVEL,
    WIDE_STAIR_STEP_WIDTH_RANGE,
    build_exact_stairs_mesh,
)
from .terrain_builders import (
    boxes_amplitude,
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


@configclass
class ThunderPyramidStairsTerrainCfg(terrain_gen.MeshPyramidStairsTerrainCfg):
    step_width_range: tuple[float, float] | None = None


@configclass
class ThunderInvertedPyramidStairsTerrainCfg(terrain_gen.MeshInvertedPyramidStairsTerrainCfg):
    step_width_range: tuple[float, float] | None = None


@configclass
class ThunderHybridPyramidSlopeTerrainCfg(terrain_gen.HfPyramidSlopedTerrainCfg):
    hybrid_rough_slope: bool = False
    rough_slope_deg_range: tuple[float, float] = (0.0, 35.0)
    rough_bump_range: tuple[float, float] = (0.012, 0.038)


@configclass
class ThunderHybridInvertedPyramidSlopeTerrainCfg(terrain_gen.HfInvertedPyramidSlopedTerrainCfg):
    hybrid_rough_slope: bool = False
    rough_slope_deg_range: tuple[float, float] = (0.0, 35.0)
    rough_bump_range: tuple[float, float] = (0.012, 0.038)


@configclass
class ThunderMeshTerrainCfg(terrain_gen.SubTerrainBaseCfg):
    """Generic closed-mesh sub-terrain config carrying explicit parameter overrides."""
    inverted: bool = False
    step_height_range: tuple[float, float] = (0.04, 0.20)
    step_width: float = 0.30
    step_width_range: tuple[float, float] | None = None
    step_height_jitter: float = 0.0
    max_stair_run: float = 4.80
    num_steps: int = 6
    curb_height_range: tuple[float, float] = (0.05, 0.22)
    drop_height_range: tuple[float, float] = (0.18, 0.72)
    ramp_length: float = 1.80
    crest_length: float = 0.35
    drop_only: bool = False
    slope_deg_range: tuple[float, float] = (10.0, 32.0)
    scree_amp_range: tuple[float, float] = (0.02, 0.085)
    boulder_height_range: tuple[float, float] = (0.05, 0.17)
    log_height_range: tuple[float, float] = (0.07, 0.18)
    platform_height_range: tuple[float, float] = (0.25, 0.75)
    gap_width_range: tuple[float, float] = (0.14, 0.40)
    gap_depth: float = 0.35
    cross_cant_deg_range: tuple[float, float] = (0.0, 3.5)
    bridge_width_range: tuple[float, float] = (1.10, 0.64)
    chasm_depth_range: tuple[float, float] = (0.18, 0.45)
    bridge_length: float = 3.60
    angle_deg_range: tuple[float, float] = (2.0, 14.0)
    height_range: tuple[float, float] = (0.025, 0.085)
    depth_range: tuple[float, float] = (0.02, 0.07)
    skew_deg_range: tuple[float, float] = (0.0, 24.0)
    amp_range: tuple[float, float] = (0.025, 0.13)
    noise_range: tuple[float, float] = (0.02, 0.10)
    swell_range: tuple[float, float] = (0.015, 0.045)
    border_width: float = 0.25
    max_adjacent_drop: float = BOXES_MAX_ADJACENT_DROP_M
    grid_width: float = 0.45
    platform_width: float = 2.0


def ramp_stair_split_terrain(difficulty, cfg):
    mesh, origin = build_ramp_stair_split_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        inverted=bool(getattr(cfg, "inverted", True)),
        step_height_range=tuple(float(v) for v in cfg.step_height_range),
        step_width=float(cfg.step_width),
        num_steps=int(cfg.num_steps),
    )
    return [mesh], origin


def corridor_stairs_terrain(difficulty, cfg):
    rng = getattr(cfg, "_thunder_rng", None)
    width_range = getattr(cfg, "step_width_range", None)
    if width_range is not None and len(width_range) == 2 and float(width_range[1]) > float(width_range[0]):
        if rng is not None:
            step_width = float(rng.uniform(float(width_range[0]), float(width_range[1])))
        else:
            step_width = 0.5 * (float(width_range[0]) + float(width_range[1]))
    else:
        step_width = float(cfg.step_width)
    mesh, origin = build_corridor_stairs_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        inverted=bool(getattr(cfg, "inverted", True)),
        step_height_range=tuple(float(v) for v in cfg.step_height_range),
        step_width=step_width,
        step_height_jitter=float(getattr(cfg, "step_height_jitter", 0.0)),
        rng=rng,
        max_stair_run=float(getattr(cfg, "max_stair_run", 4.80)),
    )
    return [mesh], origin


def single_curb_step_terrain(difficulty, cfg):
    mesh, origin = build_single_curb_step_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        curb_height_range=tuple(float(v) for v in cfg.curb_height_range),
    )
    return [mesh], origin


def ramp_jump_drop_terrain(difficulty, cfg):
    mesh, origin = build_ramp_jump_drop_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        drop_height_range=tuple(float(v) for v in cfg.drop_height_range),
        ramp_length=float(getattr(cfg, "ramp_length", 2.00)),
        crest_length=float(getattr(cfg, "crest_length", 0.30)),
        drop_only=bool(getattr(cfg, "drop_only", False)),
    )
    return [mesh], origin


def mountain_scree_slope_terrain(difficulty, cfg):
    rng = getattr(cfg, "_thunder_rng", None)
    seed = int(rng.integers(0, 100000)) if rng is not None else 2026
    mesh, origin = build_mountain_scree_slope_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        slope_deg_range=tuple(float(v) for v in getattr(cfg, "slope_deg_range", (10.0, 32.0))),
        scree_amp_range=tuple(float(v) for v in getattr(cfg, "scree_amp_range", (0.02, 0.085))),
        seed=seed,
    )
    return [mesh], origin


def mountain_boulder_log_terrain(difficulty, cfg):
    rng = getattr(cfg, "_thunder_rng", None)
    seed = int(rng.integers(0, 100000)) if rng is not None else 2027
    mesh, origin = build_mountain_boulder_log_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        boulder_height_range=tuple(float(v) for v in getattr(cfg, "boulder_height_range", (0.05, 0.17))),
        log_height_range=tuple(float(v) for v in getattr(cfg, "log_height_range", (0.07, 0.18))),
        seed=seed,
    )
    return [mesh], origin


def mountain_platform_gap_terrain(difficulty, cfg):
    mesh, origin = build_mountain_platform_gap_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        platform_height_range=tuple(float(v) for v in getattr(cfg, "platform_height_range", (0.25, 0.75))),
        gap_width_range=tuple(float(v) for v in getattr(cfg, "gap_width_range", (0.14, 0.40))),
        gap_depth=float(getattr(cfg, "gap_depth", 0.35)),
    )
    return [mesh], origin


def taishan_irregular_stairs_terrain(difficulty, cfg):
    rng = getattr(cfg, "_thunder_rng", None)
    mesh, origin = build_taishan_irregular_stairs_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        inverted=bool(getattr(cfg, "inverted", True)),
        step_height_range=tuple(float(v) for v in getattr(cfg, "step_height_range", (0.09, 0.24))),
        step_width_range=tuple(float(v) for v in getattr(cfg, "step_width_range", (0.24, 0.48))),
        cross_cant_deg_range=tuple(float(v) for v in getattr(cfg, "cross_cant_deg_range", (0.0, 3.5))),
        max_stair_run=float(getattr(cfg, "max_stair_run", 4.60)),
        rng=rng,
    )
    return [mesh], origin


def mountain_narrow_bridge_terrain(difficulty, cfg):
    mesh, origin = build_mountain_narrow_bridge_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        bridge_width_range=tuple(float(v) for v in getattr(cfg, "bridge_width_range", (1.10, 0.64))),
        chasm_depth_range=tuple(float(v) for v in getattr(cfg, "chasm_depth_range", (0.18, 0.45))),
        bridge_length=float(getattr(cfg, "bridge_length", 3.60)),
    )
    return [mesh], origin


def crossfall_terrain(difficulty, cfg):
    mesh, origin = build_crossfall_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        angle_deg_range=tuple(float(v) for v in cfg.angle_deg_range),
    )
    return [mesh], origin


def skew_threshold_terrain(difficulty, cfg):
    mesh, origin = build_skew_threshold_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        height_range=tuple(float(v) for v in cfg.height_range),
        skew_deg_range=tuple(float(v) for v in cfg.skew_deg_range),
    )
    return [mesh], origin


def shallow_gutter_terrain(difficulty, cfg):
    mesh, origin = build_shallow_gutter_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        depth_range=tuple(float(v) for v in cfg.depth_range),
        skew_deg_range=tuple(float(v) for v in cfg.skew_deg_range),
    )
    return [mesh], origin


def offset_pavers_terrain(difficulty, cfg):
    mirror_y = (int(round(float(difficulty) * 10.0)) % 2) == 1
    mesh, origin = build_offset_pavers_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        height_range=tuple(float(v) for v in cfg.height_range),
        mirror_y=mirror_y,
    )
    return [mesh], origin


def moguls_wave_terrain(difficulty, cfg):
    mesh, origin = build_moguls_wave_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        amp_range=tuple(float(v) for v in cfg.amp_range),
        skew_deg_range=tuple(float(v) for v in cfg.skew_deg_range),
    )
    return [mesh], origin


def bounded_boxes_terrain(difficulty, cfg):
    rng = getattr(cfg, "_thunder_rng", None)
    mesh, origin = build_bounded_boxes_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        grid_width=float(getattr(cfg, "grid_width", 0.45)),
        platform_width=float(getattr(cfg, "platform_width", 2.0)),
        max_adjacent_drop=float(getattr(cfg, "max_adjacent_drop", BOXES_MAX_ADJACENT_DROP_M)),
        rng=rng,
    )
    return [mesh], origin


def multiscale_rough_terrain(difficulty, cfg):
    rng = getattr(cfg, "_thunder_rng", None)
    mesh, origin = build_multiscale_rough_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        noise_range=tuple(float(v) for v in getattr(cfg, "noise_range", (0.02, 0.10))),
        swell_range=tuple(float(v) for v in getattr(cfg, "swell_range", (0.015, 0.045))),
        border_width=float(getattr(cfg, "border_width", 0.25)),
        rng=rng,
    )
    return [mesh], origin


class ThunderExactStairsGenerator(PerSubTerrainSlopeThresholdGenerator):
    """Exact 90-deg box-ring stair + hybrid smooth/rough slope generator for Thunder v0.0.5."""

    def _get_terrain_mesh(self, difficulty, cfg):
        width_range = getattr(cfg, "step_width_range", None)
        if width_range is not None and isinstance(
            cfg, (terrain_gen.MeshPyramidStairsTerrainCfg, terrain_gen.MeshInvertedPyramidStairsTerrainCfg)
        ):
            step_height = float(cfg.step_height_range[0]) + float(difficulty) * (
                float(cfg.step_height_range[1]) - float(cfg.step_height_range[0])
            )
            if len(width_range) == 2 and float(width_range[1]) > float(width_range[0]):
                step_width = float(self.np_rng.uniform(float(width_range[0]), float(width_range[1])))
            else:
                step_width = float(cfg.step_width)
            inverted = isinstance(cfg, terrain_gen.MeshInvertedPyramidStairsTerrainCfg)
            mesh, origin = build_exact_stairs_mesh(
                size=tuple(float(v) for v in cfg.size),
                border_width=float(cfg.border_width),
                platform_width=float(cfg.platform_width),
                step_width=step_width,
                step_height=step_height,
                inverted=inverted,
            )
            transform = np.eye(4)
            transform[:2, 3] = -float(cfg.size[0]) * 0.5, -float(cfg.size[1]) * 0.5
            mesh.apply_transform(transform)
            return mesh, np.asarray(origin, dtype=np.float64) + transform[:3, 3]

        if getattr(cfg, "hybrid_rough_slope", False):
            counts = getattr(self, "_hybrid_slope_counts", None)
            if counts is None:
                counts = {}
                self._hybrid_slope_counts = counts
            key = (id(cfg), round(float(difficulty), 6))
            col_idx = counts.get(key, 0)
            counts[key] = col_idx + 1
            if col_idx % 2 == 1:
                inverted = bool(getattr(cfg, "inverted", False))
                mesh, origin = build_rough_pyramid_slope_mesh(
                    size=tuple(float(v) for v in cfg.size),
                    difficulty=difficulty,
                    inverted=inverted,
                    slope_deg_range=tuple(float(v) for v in cfg.rough_slope_deg_range),
                    platform_width=float(cfg.platform_width),
                    bump_range=tuple(float(v) for v in cfg.rough_bump_range),
                    seed=int(self.np_rng.integers(0, 100000)),
                )
                transform = np.eye(4)
                transform[:2, 3] = -float(cfg.size[0]) * 0.5, -float(cfg.size[1]) * 0.5
                mesh.apply_transform(transform)
                return mesh, np.asarray(origin, dtype=np.float64) + transform[:3, 3]

        if getattr(cfg, "function", None) is ramp_jump_drop_terrain:
            counts = getattr(self, "_ramp_jump_counts", None)
            if counts is None:
                counts = {}
                self._ramp_jump_counts = counts
            key = (id(cfg), round(float(difficulty), 6))
            col_idx = counts.get(key, 0)
            counts[key] = col_idx + 1
            local_cfg = copy.copy(cfg)
            local_cfg.drop_only = (col_idx % 2) == 1
            return super()._get_terrain_mesh(difficulty, local_cfg)

        if getattr(cfg, "function", None) in (
            bounded_boxes_terrain,
            multiscale_rough_terrain,
            corridor_stairs_terrain,
            taishan_irregular_stairs_terrain,
            mountain_scree_slope_terrain,
            mountain_boulder_log_terrain,
        ):
            local_cfg = copy.copy(cfg)
            local_cfg._thunder_rng = np.random.default_rng(int(self.np_rng.integers(0, 2**31 - 1)))
            return super()._get_terrain_mesh(difficulty, local_cfg)

        return super()._get_terrain_mesh(difficulty, cfg)


class ThunderTerrainImporter(MixedTerrainImporter):
    def _compute_env_origins_curriculum(self,num_envs,origins):
        result=super()._compute_env_origins_curriculum(num_envs,origins)
        level=self.cfg.fixed_level
        if level is None:return result
        if not 0<=level<origins.shape[0]:raise ValueError('fixed terrain level outside generated rows')
        self.terrain_levels[:]=level
        return origins[self.terrain_levels,self.terrain_types]

    def update_env_origins(self, env_ids: torch.Tensor, move_up: torch.Tensor, move_down: torch.Tensor):
        """Update terrain curriculum levels with high-tier L9 recycle (85% -> L6..L9, 15% -> L0..L5).

        Breaks the uniform L9 -> randint(0..9) mathematical ceiling (6.00 max mean level) and
        triples L7-L9 steep-stair training density while retaining ~35% episode share on L0..L5.
        """
        fixed = getattr(getattr(self, "cfg", None), "fixed_level", None)
        if fixed is not None:
            self.terrain_levels[env_ids] = int(fixed)
            self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]
            return
        max_level = int(getattr(self, "max_terrain_level", self.terrain_origins.shape[0]))
        cur = self.terrain_levels[env_ids]
        delta = move_up.to(dtype=cur.dtype) - move_down.to(dtype=cur.dtype)
        updated = cur + delta
        graduated = updated >= max_level
        if bool(graduated.any()):
            hi_lo = min(int(TERRAIN_L9_RECYCLE_MIN_LEVEL), max(0, max_level - 1))
            hi_prob = float(TERRAIN_L9_RECYCLE_HIGH_PROB)
            high_rand = torch.randint(hi_lo, max_level, cur.shape, device=cur.device, dtype=cur.dtype)
            if hi_lo > 0 and hi_prob < 1.0:
                low_rand = torch.randint(0, hi_lo, cur.shape, device=cur.device, dtype=cur.dtype)
                use_high = torch.rand(cur.shape, device=cur.device) < hi_prob
                recycled = torch.where(use_high, high_rand, low_rand)
            else:
                recycled = high_rand
            updated = torch.where(graduated, recycled, updated.clamp(min=0))
        else:
            updated = updated.clamp(min=0)
        self.terrain_levels[env_ids] = updated
        self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]


@configclass
class ThunderTerrainImporterCfg(TerrainImporterCfg):
    class_type: type=ThunderTerrainImporter
    fixed_level: int|None=None


def amplitude(difficulty):
    return boxes_amplitude(difficulty)


def with_amplitude(difficulty, cfg, native_generator):
    local = copy.copy(cfg)
    height = amplitude(difficulty)
    local.grid_height_range = (height, height)
    return native_generator(difficulty, local)


def gradual_random_grid_terrain(difficulty, cfg):
    from isaaclab.terrains.trimesh.mesh_terrains import random_grid_terrain
    return with_amplitude(difficulty, cfg, random_grid_terrain)


def pyramid_slope(difficulty, cfg):
    width, length = cfg.size
    if abs(width-length) > 1e-9:
        raise ValueError('Thunder pyramid slope needs a square tile')
    half = cfg.platform_width/2; run = width/2-half
    if run <= 0: raise ValueError('platform must fit inside tile')
    slope = cfg.slope_range[0]+difficulty*(cfg.slope_range[1]-cfg.slope_range[0])
    z = (-1 if cfg.inverted else 1)*run*slope
    lo,hi=width/2-half,width/2+half
    outer=[(0,0),(width,0),(width,length),(0,length)]
    inner=[(lo,lo),(hi,lo),(hi,hi),(lo,hi)]
    vertices=[(x,y,0) for x,y in outer]+[(x,y,z) for x,y in inner]+[(x,y,min(0,z)-.1) for x,y in outer]
    faces=[]
    for i in range(4):
        j=(i+1)%4;faces.extend([(i,j,4+j),(i,4+j,4+i),(i,8+i,8+j),(i,8+j,j)])
    faces.extend([(4,5,6),(4,6,7),(8,10,9),(8,11,10)])
    mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    if not mesh.is_watertight:raise ValueError('nonclosed slope mesh')
    return [mesh],np.array([width/2,length/2,z])


def progressive_rough(difficulty,cfg):
    from isaaclab.terrains.height_field.hf_terrains import random_uniform_terrain
    local=copy.deepcopy(cfg);lo,hi=local.noise_range;step=local.vertical_scale
    local.noise_range=(lo,lo+int((hi-lo)/step*difficulty)*step);local.noise_step=step
    return random_uniform_terrain(difficulty,local)


def terrain_cfg():
    return TerrainGeneratorCfg(class_type=PerSubTerrainSlopeThresholdGenerator,
        size=(8.,8.),border_width=20.,border_height=1.,num_rows=10,num_cols=20,
        horizontal_scale=.1,vertical_scale=.005,slope_threshold=.75,
        difficulty_range=(0.,1.),use_cache=False,curriculum=True,color_scheme='none',
        sub_terrains={
            'flat':MeshFlatSlabTerrainCfg(proportion=.10),
            'pyramid_stairs':ThunderPyramidStairsTerrainCfg(proportion=.15,border_width=1.,step_height_range=(.05,.25),step_width=.3,platform_width=3.,holes=False),
            'pyramid_stairs_inv':ThunderInvertedPyramidStairsTerrainCfg(proportion=.15,border_width=1.,step_height_range=(.05,.25),step_width=.3,platform_width=3.,holes=False),
            'boxes':terrain_gen.MeshRandomGridTerrainCfg(proportion=.15,grid_width=.45,grid_height_range=(.05,.20),platform_width=2.,holes=False),
            'random_rough':terrain_gen.HfRandomUniformTerrainCfg(proportion=.15,border_width=.25,noise_range=(.02,.10),noise_step=.02,function=progressive_rough),
            'hf_pyramid_slope':terrain_gen.HfPyramidSlopedTerrainCfg(proportion=.10,border_width=.25,slope_range=(0.,math.tan(math.radians(40))),platform_width=2.,function=pyramid_slope),
            'hf_pyramid_slope_inv':terrain_gen.HfInvertedPyramidSlopedTerrainCfg(proportion=.10,border_width=.25,slope_range=(0.,math.tan(math.radians(40))),platform_width=2.,function=pyramid_slope),
            'wave':terrain_gen.HfWaveTerrainCfg(proportion=.10,border_width=.25,amplitude_range=(.02,.10),num_waves=3),
        })


def fresh_terrain_cfg():
    """Full v0.0.5 15-terrain, 30-column Sim2Real terrain suite."""
    p = FRESH_TERRAIN_PROPORTIONS
    return TerrainGeneratorCfg(
        class_type=ThunderExactStairsGenerator,
        size=(8.0, 8.0),
        border_width=20.0,
        border_height=1.0,
        num_rows=10,
        num_cols=FRESH_TERRAIN_NUM_COLS,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        difficulty_range=(0.0, 1.0),
        use_cache=False,
        curriculum=True,
        color_scheme="none",
        sub_terrains={
            "flat": MeshFlatSlabTerrainCfg(proportion=p["flat"]),
            "pyramid_stairs": ThunderPyramidStairsTerrainCfg(
                proportion=p["pyramid_stairs"],
                border_width=STAIR_PYRAMID_BORDER_WIDTH_M,
                step_height_range=(0.05, 0.25),
                step_width=0.30,
                step_width_range=STAIR_STEP_WIDTH_RANGE,
                platform_width=STAIR_PYRAMID_PLATFORM_WIDTH_M,
                holes=False,
            ),
            "pyramid_stairs_inv": ThunderInvertedPyramidStairsTerrainCfg(
                proportion=p["pyramid_stairs_inv"],
                border_width=STAIR_PYRAMID_BORDER_WIDTH_M,
                step_height_range=(0.05, 0.25),
                step_width=0.30,
                step_width_range=STAIR_STEP_WIDTH_RANGE,
                platform_width=STAIR_PYRAMID_PLATFORM_WIDTH_M,
                holes=False,
            ),
            "long_stairs_up": ThunderMeshTerrainCfg(
                proportion=p["long_stairs_up"],
                function=corridor_stairs_terrain,
                inverted=True,
                step_height_range=(0.06, 0.25),
                step_width=0.30,
                step_width_range=LONG_STAIR_STEP_WIDTH_RANGE,
                step_height_jitter=CORRIDOR_STAIR_HEIGHT_JITTER,
                max_stair_run=4.80,
            ),
            "wide_stairs_up": ThunderMeshTerrainCfg(
                proportion=p["wide_stairs_up"],
                function=corridor_stairs_terrain,
                inverted=True,
                step_height_range=(0.06, 0.24),
                step_width=0.60,
                step_width_range=WIDE_STAIR_STEP_WIDTH_RANGE,
                step_height_jitter=CORRIDOR_STAIR_HEIGHT_JITTER,
                max_stair_run=4.80,
            ),
            "wide_stairs_down": ThunderMeshTerrainCfg(
                proportion=p["wide_stairs_down"],
                function=corridor_stairs_terrain,
                inverted=False,
                step_height_range=(0.06, 0.24),
                step_width=0.60,
                step_width_range=WIDE_STAIR_STEP_WIDTH_RANGE,
                step_height_jitter=CORRIDOR_STAIR_HEIGHT_JITTER,
                max_stair_run=4.80,
            ),
            "taishan_irregular_stairs": ThunderMeshTerrainCfg(
                proportion=p["taishan_irregular_stairs"],
                function=taishan_irregular_stairs_terrain,
                inverted=True,
                step_height_range=(0.09, 0.24),
                step_width_range=(0.24, 0.48),
                cross_cant_deg_range=(0.0, 3.5),
                max_stair_run=4.60,
            ),
            "ramp_stair_split_up": ThunderMeshTerrainCfg(
                proportion=p["ramp_stair_split_up"],
                function=ramp_stair_split_terrain,
                inverted=True,
                step_height_range=(0.04, 0.20),
                step_width=0.30,
                num_steps=6,
            ),
            "ramp_stair_split_down": ThunderMeshTerrainCfg(
                proportion=p["ramp_stair_split_down"],
                function=ramp_stair_split_terrain,
                inverted=False,
                step_height_range=(0.04, 0.20),
                step_width=0.30,
                num_steps=6,
            ),
            "single_curb_step": ThunderMeshTerrainCfg(
                proportion=p["single_curb_step"],
                function=single_curb_step_terrain,
                curb_height_range=(0.05, 0.22),
            ),
            "ramp_jump_drop": ThunderMeshTerrainCfg(
                proportion=p["ramp_jump_drop"],
                function=ramp_jump_drop_terrain,
                drop_height_range=(0.15, 0.56),
                ramp_length=2.00,
                crest_length=0.30,
            ),
            "mountain_platform_gap": ThunderMeshTerrainCfg(
                proportion=p["mountain_platform_gap"],
                function=mountain_platform_gap_terrain,
                platform_height_range=(0.25, 0.75),
                gap_width_range=(0.14, 0.40),
                gap_depth=0.35,
            ),
            "mountain_boulder_log": ThunderMeshTerrainCfg(
                proportion=p["mountain_boulder_log"],
                function=mountain_boulder_log_terrain,
                boulder_height_range=(0.05, 0.17),
                log_height_range=(0.07, 0.18),
            ),
            "mountain_scree_slope": ThunderMeshTerrainCfg(
                proportion=p["mountain_scree_slope"],
                function=mountain_scree_slope_terrain,
                slope_deg_range=(10.0, 32.0),
                scree_amp_range=(0.02, 0.085),
            ),
            "mountain_narrow_bridge": ThunderMeshTerrainCfg(
                proportion=p["mountain_narrow_bridge"],
                function=mountain_narrow_bridge_terrain,
                bridge_width_range=(1.10, 0.64),
                chasm_depth_range=(0.18, 0.45),
                bridge_length=3.60,
            ),
            "boxes": ThunderMeshTerrainCfg(
                proportion=p["boxes"],
                function=bounded_boxes_terrain,
                grid_width=0.45,
                platform_width=2.0,
                max_adjacent_drop=BOXES_MAX_ADJACENT_DROP_M,
            ),
            "random_rough": ThunderMeshTerrainCfg(
                proportion=p["random_rough"],
                function=multiscale_rough_terrain,
                noise_range=(0.02, 0.10),
                swell_range=(0.015, 0.045),
                border_width=0.25,
            ),
            "hf_pyramid_slope": ThunderHybridPyramidSlopeTerrainCfg(
                proportion=p["hf_pyramid_slope"],
                border_width=0.25,
                slope_range=(0.0, math.tan(math.radians(40.0))),
                platform_width=2.0,
                function=pyramid_slope,
                hybrid_rough_slope=True,
                rough_slope_deg_range=(0.0, 35.0),
                rough_bump_range=(0.012, 0.038),
            ),
            "hf_pyramid_slope_inv": ThunderHybridInvertedPyramidSlopeTerrainCfg(
                proportion=p["hf_pyramid_slope_inv"],
                border_width=0.25,
                slope_range=(0.0, math.tan(math.radians(40.0))),
                platform_width=2.0,
                function=pyramid_slope,
                hybrid_rough_slope=True,
                rough_slope_deg_range=(0.0, 35.0),
                rough_bump_range=(0.012, 0.038),
            ),
            "crossfall": ThunderMeshTerrainCfg(
                proportion=p["crossfall"],
                function=crossfall_terrain,
                angle_deg_range=(2.0, 14.0),
            ),
            "skew_threshold": ThunderMeshTerrainCfg(
                proportion=p["skew_threshold"],
                function=skew_threshold_terrain,
                height_range=(0.025, 0.085),
                skew_deg_range=(0.0, 24.0),
            ),
            "shallow_gutter": ThunderMeshTerrainCfg(
                proportion=p["shallow_gutter"],
                function=shallow_gutter_terrain,
                depth_range=(0.02, 0.07),
                skew_deg_range=(0.0, 20.0),
            ),
            "offset_pavers": ThunderMeshTerrainCfg(
                proportion=p["offset_pavers"],
                function=offset_pavers_terrain,
                height_range=(0.02, 0.09),
            ),
            "wave": ThunderMeshTerrainCfg(
                proportion=p["wave"],
                function=moguls_wave_terrain,
                amp_range=(0.025, 0.13),
                skew_deg_range=(0.0, 25.0),
            ),
        },
    )
