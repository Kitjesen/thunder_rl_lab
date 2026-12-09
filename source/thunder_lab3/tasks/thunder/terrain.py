"""Thunder's eight terrain definitions with Go2's native generator/importer utilities."""
import copy
import math
import numpy as np
import trimesh
import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg
from go2_rl_lab.tasks.mixed.terrain import PerSubTerrainSlopeThresholdGenerator,MeshFlatSlabTerrainCfg
from go2_rl_lab.tasks.mixed.terrain_mesh import MixedTerrainImporter
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from .config import (
    BOXES_MAX_ADJACENT_DROP_M,
    FRESH_TERRAIN_NUM_COLS,
    FRESH_TERRAIN_PROPORTIONS,
    STAIR_EXACT_GRID_RES_M,
    STAIR_STEP_WIDTH_RANGE,
    WIDE_STAIR_STEP_WIDTH_RANGE,
    build_exact_stairs_height_and_edge_grids,
    build_exact_stairs_mesh,
)
from .terrain_builders import (
    boxes_amplitude,
    build_bounded_boxes_mesh,
    build_crossfall_mesh,
    build_deep_trench_mesh,
    build_irregular_stairs_mesh,
    build_moguls_wave_mesh,
    build_multiscale_rough_mesh,
    build_offset_pavers_mesh,
    build_ramp_stair_split_mesh,
    build_rough_pyramid_slope_mesh,
    build_shallow_gutter_mesh,
    build_single_curb_step_mesh,
    build_skew_threshold_mesh,
    build_slope_bridge_mesh,
    build_split_curb_rubble_mesh,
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
    num_steps: int = 6
    curb_height_range: tuple[float, float] = (0.05, 0.22)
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
    slope_deg_range: tuple[float, float] = (8.0, 30.0)
    crossfall_deg_range: tuple[float, float] = (0.0, 14.0)
    width_range: tuple[float, float] = (0.06, 0.24)
    depth_m: float | None = None
    max_tilt_deg: float = 14.0


def irregular_stairs_terrain(difficulty, cfg):
    rng = getattr(cfg, "_thunder_rng", None)
    mesh, origin = build_irregular_stairs_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        step_height_range=tuple(float(v) for v in cfg.step_height_range),
        rng=rng,
    )
    return [mesh], origin


def slope_bridge_terrain(difficulty, cfg):
    mesh, origin = build_slope_bridge_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        slope_deg_range=tuple(float(v) for v in cfg.slope_deg_range),
        crossfall_deg_range=tuple(float(v) for v in cfg.crossfall_deg_range),
    )
    return [mesh], origin


def deep_trench_terrain(difficulty, cfg):
    depth_m = getattr(cfg, "depth_m", None)
    mesh, origin = build_deep_trench_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        width_range=tuple(float(v) for v in cfg.width_range),
        depth_range=tuple(float(v) for v in cfg.depth_range),
        depth_m=None if depth_m is None else float(depth_m),
    )
    return [mesh], origin


def split_curb_rubble_terrain(difficulty, cfg):
    rng = getattr(cfg, "_thunder_rng", None)
    mesh, origin = build_split_curb_rubble_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        curb_height_range=tuple(float(v) for v in cfg.curb_height_range),
        max_tilt_deg=float(getattr(cfg, "max_tilt_deg", 14.0)),
        rng=rng,
    )
    return [mesh], origin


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


def single_curb_step_terrain(difficulty, cfg):
    mesh, origin = build_single_curb_step_mesh(
        size=tuple(float(v) for v in cfg.size),
        difficulty=difficulty,
        curb_height_range=tuple(float(v) for v in cfg.curb_height_range),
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
    mirror_y = (int(round(float(difficulty) * 9.0)) % 2) == 1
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
    """Exact 90-deg box-ring stair (with 2.5 cm exact height/drop-edge grids) + hybrid smooth/rough slope generator."""

    def __init__(self, cfg: TerrainGeneratorCfg, device: str = "cpu"):
        sx, sy = float(cfg.size[0]), float(cfg.size[1])
        res = float(STAIR_EXACT_GRID_RES_M)
        nx = max(2, int(round(sx / res)))
        ny = max(2, int(round(sy / res)))
        self.stair_grid_resolution = res
        self.tile_height_grids = np.zeros((int(cfg.num_rows), int(cfg.num_cols), nx, ny), dtype=np.float32)
        self.tile_drop_edge_masks = np.zeros((int(cfg.num_rows), int(cfg.num_cols), nx, ny), dtype=np.bool_)
        self.tile_has_exact_grid = np.zeros((int(cfg.num_rows), int(cfg.num_cols)), dtype=np.bool_)
        self._last_exact_grid: tuple[np.ndarray, np.ndarray] | None = None
        super().__init__(cfg, device=device)
        self.terrain_mesh.thunder_tile_height_grids = self.tile_height_grids
        self.terrain_mesh.thunder_tile_drop_edge_masks = self.tile_drop_edge_masks
        self.terrain_mesh.thunder_tile_has_exact_grid = self.tile_has_exact_grid
        self.terrain_mesh.thunder_stair_grid_res = self.stair_grid_resolution

    def _add_sub_terrain(self, mesh, origin, row, col, sub_terrain_cfg):
        super()._add_sub_terrain(mesh, origin, row, col, sub_terrain_cfg)
        if self._last_exact_grid is not None:
            z_grid, drop_mask = self._last_exact_grid
            if 0 <= row < self.tile_height_grids.shape[0] and 0 <= col < self.tile_height_grids.shape[1]:
                self.tile_height_grids[row, col] = z_grid
                self.tile_drop_edge_masks[row, col] = drop_mask
                self.tile_has_exact_grid[row, col] = True
            self._last_exact_grid = None

    def _get_terrain_mesh(self, difficulty, cfg):
        self._last_exact_grid = None
        width_range = getattr(cfg, "step_width_range", None)
        if width_range is not None and isinstance(
            cfg, (terrain_gen.MeshPyramidStairsTerrainCfg, terrain_gen.MeshInvertedPyramidStairsTerrainCfg)
        ):
            step_height = float(cfg.step_height_range[0]) + float(difficulty) * (
                float(cfg.step_height_range[1]) - float(cfg.step_height_range[0])
            )
            if len(width_range) == 2 and float(width_range[1]) > float(width_range[0]):
                lo_w, hi_w = float(width_range[0]), float(width_range[1])
                # v0.7.0: for wide-tread stairs spanning [0.35, 0.95] m, allocate 50% of tiles to the
                # 0.35-0.55 m wheelbase-resonance band (40x25 cm) and 50% to 0.55-0.95 m outdoor plazas.
                if hi_w - lo_w >= 0.40 and lo_w <= 0.40 and hi_w >= 0.80:
                    mid_w = 0.55
                    if float(self.np_rng.random()) < 0.5:
                        step_width = float(self.np_rng.uniform(lo_w, mid_w))
                    else:
                        step_width = float(self.np_rng.uniform(mid_w, hi_w))
                else:
                    step_width = float(self.np_rng.uniform(lo_w, hi_w))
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
            self._last_exact_grid = build_exact_stairs_height_and_edge_grids(
                size=tuple(float(v) for v in cfg.size),
                border_width=float(cfg.border_width),
                platform_width=float(cfg.platform_width),
                step_width=step_width,
                step_height=step_height,
                inverted=inverted,
                resolution=self.stair_grid_resolution,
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
            # Bucket by difficulty row decile so randomized per-tile difficulty still alternates
            # 1 smooth 0-40 deg column and 1 rough 0-35 deg column deterministically per row.
            num_rows = int(getattr(self.cfg, "num_rows", 10) or 10)
            row_bucket = int(min(max(num_rows - 1, 0), max(0, math.floor(float(difficulty) * num_rows))))
            key = (id(cfg), row_bucket)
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

        if getattr(cfg, "function", None) in (
            bounded_boxes_terrain,
            multiscale_rough_terrain,
            irregular_stairs_terrain,
            split_curb_rubble_terrain,
        ):
            local_cfg = copy.copy(cfg)
            local_cfg._thunder_rng = np.random.default_rng(int(self.np_rng.integers(0, 2**31 - 1)))
            return super()._get_terrain_mesh(difficulty, local_cfg)

        return super()._get_terrain_mesh(difficulty, cfg)


class ThunderTerrainImporter(MixedTerrainImporter):
    def import_mesh(self, name, mesh):
        super().import_mesh(name, mesh)
        for attr in (
            "thunder_tile_height_grids",
            "thunder_tile_drop_edge_masks",
            "thunder_tile_has_exact_grid",
            "thunder_stair_grid_res",
        ):
            val = getattr(mesh, attr, None)
            if val is not None:
                setattr(self, attr, val)

    def _compute_env_origins_curriculum(self,num_envs,origins):
        result=super()._compute_env_origins_curriculum(num_envs,origins)
        level=self.cfg.fixed_level
        if level is None:return result
        if not 0<=level<origins.shape[0]:raise ValueError('fixed terrain level outside generated rows')
        self.terrain_levels[:]=level
        return origins[self.terrain_levels,self.terrain_types]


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
    """Clean original 8-terrain, 20-column Sim2Real suite (20% stairs_up, exact 90-deg stairs, 1+1 hybrid slopes)."""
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
                border_width=1.0,
                step_height_range=(0.05, 0.25),
                step_width=0.30,
                step_width_range=STAIR_STEP_WIDTH_RANGE,
                platform_width=3.0,
                holes=False,
            ),
            "pyramid_stairs_inv": ThunderInvertedPyramidStairsTerrainCfg(
                proportion=p["pyramid_stairs_inv"],
                border_width=1.0,
                step_height_range=(0.05, 0.25),
                step_width=0.30,
                step_width_range=STAIR_STEP_WIDTH_RANGE,
                platform_width=3.0,
                holes=False,
            ),
            "wide_stairs_up": ThunderInvertedPyramidStairsTerrainCfg(
                proportion=p["wide_stairs_up"],
                border_width=0.5,
                step_height_range=(0.06, 0.25),
                step_width=0.58,
                step_width_range=WIDE_STAIR_STEP_WIDTH_RANGE,
                platform_width=2.0,
                holes=False,
            ),
            "wide_stairs_down": ThunderPyramidStairsTerrainCfg(
                proportion=p["wide_stairs_down"],
                border_width=0.5,
                step_height_range=(0.06, 0.25),
                step_width=0.58,
                step_width_range=WIDE_STAIR_STEP_WIDTH_RANGE,
                platform_width=2.0,
                holes=False,
            ),
            "irregular_stairs": ThunderMeshTerrainCfg(
                proportion=p["irregular_stairs"],
                function=irregular_stairs_terrain,
                step_height_range=(0.06, 0.23),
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
                curb_height_range=(0.05, 0.24),
            ),
            "slope_bridge": ThunderMeshTerrainCfg(
                proportion=p["slope_bridge"],
                function=slope_bridge_terrain,
                slope_deg_range=(8.0, 30.0),
                crossfall_deg_range=(0.0, 14.0),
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
            "crossfall": ThunderMeshTerrainCfg(
                proportion=p["crossfall"],
                function=crossfall_terrain,
                angle_deg_range=(2.0, 15.0),
            ),
            "skew_threshold": ThunderMeshTerrainCfg(
                proportion=p["skew_threshold"],
                function=skew_threshold_terrain,
                height_range=(0.025, 0.10),
                skew_deg_range=(0.0, 25.0),
            ),
            "deep_trench": ThunderMeshTerrainCfg(
                proportion=p["deep_trench"],
                function=deep_trench_terrain,
                width_range=(0.06, 0.24),
                depth_range=(0.06, 0.15),
                depth_m=None,
            ),
            "split_curb_rubble": ThunderMeshTerrainCfg(
                proportion=p["split_curb_rubble"],
                function=split_curb_rubble_terrain,
                curb_height_range=(0.05, 0.18),
                max_tilt_deg=14.0,
            ),
            "offset_pavers": ThunderMeshTerrainCfg(
                proportion=p["offset_pavers"],
                function=offset_pavers_terrain,
                height_range=(0.03, 0.15),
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
            "wave": ThunderMeshTerrainCfg(
                proportion=p["wave"],
                function=moguls_wave_terrain,
                amp_range=(0.025, 0.13),
                skew_deg_range=(0.0, 25.0),
            ),
        },
    )
