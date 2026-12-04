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
    STAIR_EXACT_GRID_RES_M,
    build_exact_stairs_height_and_edge_grids,
    build_exact_stairs_mesh,
)


@configclass
class ThunderPyramidStairsTerrainCfg(terrain_gen.MeshPyramidStairsTerrainCfg):
    step_width_range: tuple[float, float] | None = None


@configclass
class ThunderInvertedPyramidStairsTerrainCfg(terrain_gen.MeshInvertedPyramidStairsTerrainCfg):
    step_width_range: tuple[float, float] | None = None


class ThunderExactStairsGenerator(PerSubTerrainSlopeThresholdGenerator):
    """Exact 90-deg box-ring stair generator with per-tile GB treads (26-30 cm) and 2.5 cm elevation/edge grids."""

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
    d = float(difficulty)
    if not math.isfinite(d) or not 0 <= d <= 1:
        raise ValueError("difficulty must be finite and in [0, 1]")
    height = 0.01 + d * (0.20 - 0.01)
    if d > 0.1:
        height -= (15.0 / 14.0) * (d - 0.1) ** 2 * (1.0 - d) ** 2
    return height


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
