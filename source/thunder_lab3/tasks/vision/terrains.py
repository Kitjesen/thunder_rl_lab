"""All-terrain + parkour Isaac Lab 3 terrain generator & importer with 5 cm GPU cliff-edge masks."""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import isaaclab.terrains as terrain_gen
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass
from go2_rl_lab.tasks.mixed.terrain import MeshFlatSlabTerrainCfg

from thunder_lab3.tasks.thunder.config import build_exact_stairs_mesh
from thunder_lab3.tasks.thunder.terrain import (
    ThunderExactStairsGenerator,
    ThunderHybridInvertedPyramidSlopeTerrainCfg,
    ThunderInvertedPyramidStairsTerrainCfg,
    ThunderMeshTerrainCfg,
    ThunderPyramidStairsTerrainCfg,
    ThunderTerrainImporter,
    bounded_boxes_terrain,
    single_curb_step_terrain,
)

from .config import (
    VISION_BOX_UP_DOWN_HEIGHT_RANGE_M,
    VISION_BOX_UP_DOWN_RING_WIDTH_M,
    VISION_CURB_HEIGHT_RANGE_M,
    VISION_DISCRETE_BOX_HEIGHT_RANGE_M,
    VISION_EDGE_GRID_RES_M,
    VISION_GAP_CHASM_DEPTH_M,
    VISION_GAP_MIDDLE_DECK_M,
    VISION_GAP_WIDTH_RANGE_M,
    VISION_HIGH_PLATFORM_HEIGHT_RANGE_M,
    VISION_NUM_COLS,
    VISION_NUM_ROWS,
    VISION_SLOPE_MAX_DEG,
    VISION_STAIR_HEIGHT_RANGE_M,
    VISION_STAIR_TREAD_WIDTH_RANGE_M,
    VISION_STONE_CHASM_DEPTH_M,
    VISION_STONE_GAP_RANGE_M,
    VISION_STONE_HEIGHT_JITTER_MAX_M,
    VISION_STONE_WIDTH_RANGE_M,
    VISION_STONE_XY_JITTER_MAX_M,
    VISION_TERRAIN_PROPORTIONS,
    VISION_TILE_SIZE_M,
)
from .terrain_builders import (
    build_box_up_down_mesh,
    build_gap_ring_mesh,
    build_high_platform_mesh,
    build_stepping_stones_mesh,
)


def _interp(lo: float, hi: float, difficulty: float) -> float:
    d = max(0.0, min(1.0, float(difficulty)))
    return float(lo) + d * (float(hi) - float(lo))


@configclass
class VisionHighPlatformCfg(SubTerrainBaseCfg):
    height_range: tuple[float, float] = VISION_HIGH_PLATFORM_HEIGHT_RANGE_M
    platform_width: float = 3.2


@configclass
class VisionBoxUpDownCfg(SubTerrainBaseCfg):
    height_range: tuple[float, float] = VISION_BOX_UP_DOWN_HEIGHT_RANGE_M
    platform_width: float = 3.0
    ring_width: float = VISION_BOX_UP_DOWN_RING_WIDTH_M


@configclass
class VisionGapRingCfg(SubTerrainBaseCfg):
    gap_width_range: tuple[float, float] = VISION_GAP_WIDTH_RANGE_M
    platform_width: float = 3.2
    middle_deck_width: float = VISION_GAP_MIDDLE_DECK_M
    chasm_depth: float = VISION_GAP_CHASM_DEPTH_M


@configclass
class VisionSteppingStonesCfg(SubTerrainBaseCfg):
    stone_width_range: tuple[float, float] = VISION_STONE_WIDTH_RANGE_M
    stone_gap_range: tuple[float, float] = VISION_STONE_GAP_RANGE_M
    platform_width: float = 2.6
    height_jitter_max: float = VISION_STONE_HEIGHT_JITTER_MAX_M
    xy_jitter_max: float = VISION_STONE_XY_JITTER_MAX_M
    chasm_depth: float = VISION_STONE_CHASM_DEPTH_M


def _high_platform_fn(difficulty: float, cfg: VisionHighPlatformCfg):
    h = _interp(cfg.height_range[0], cfg.height_range[1], difficulty)
    mesh, origin = build_high_platform_mesh(
        size=tuple(float(v) for v in cfg.size),
        platform_width=float(cfg.platform_width),
        wall_height=h,
    )
    return [mesh], origin


def _box_up_down_fn(difficulty: float, cfg: VisionBoxUpDownCfg):
    h = _interp(cfg.height_range[0], cfg.height_range[1], difficulty)
    mesh, origin = build_box_up_down_mesh(
        size=tuple(float(v) for v in cfg.size),
        platform_width=float(cfg.platform_width),
        wall_height=h,
        ring_width=float(cfg.ring_width),
    )
    return [mesh], origin


def _gap_ring_fn(difficulty: float, cfg: VisionGapRingCfg):
    gw = _interp(cfg.gap_width_range[0], cfg.gap_width_range[1], difficulty)
    mesh, origin = build_gap_ring_mesh(
        size=tuple(float(v) for v in cfg.size),
        platform_width=float(cfg.platform_width),
        gap_width=gw,
        middle_deck_width=float(cfg.middle_deck_width),
        chasm_depth=float(cfg.chasm_depth),
    )
    return [mesh], origin


def _stepping_stones_fn(difficulty: float, cfg: VisionSteppingStonesCfg):
    sw = _interp(cfg.stone_width_range[0], cfg.stone_width_range[1], difficulty)
    sg = _interp(cfg.stone_gap_range[0], cfg.stone_gap_range[1], difficulty)
    hj = _interp(0.0, cfg.height_jitter_max, difficulty)
    xyj = _interp(0.0, cfg.xy_jitter_max, difficulty)
    rng = getattr(cfg, "_thunder_rng", None)
    mesh, origin = build_stepping_stones_mesh(
        size=tuple(float(v) for v in cfg.size),
        platform_width=float(cfg.platform_width),
        stone_width=sw,
        stone_gap=sg,
        height_jitter=hj,
        xy_jitter=xyj,
        chasm_depth=float(cfg.chasm_depth),
        rng=rng,
    )
    return [mesh], origin


class ThunderVisionTerrainGenerator(ThunderExactStairsGenerator):
    """Generates watertight Thunder parkour tiles + 5 cm cliff-edge masks & per-tile wall heights."""

    def __init__(self, cfg: TerrainGeneratorCfg, device: str = "cpu"):
        sx, sy = float(cfg.size[0]), float(cfg.size[1])
        self._edge_nx = max(2, int(round(sx / VISION_EDGE_GRID_RES_M)))
        self._edge_ny = max(2, int(round(sy / VISION_EDGE_GRID_RES_M)))
        self.edge_masks_np = np.zeros(
            (cfg.num_rows, cfg.num_cols, self._edge_nx, self._edge_ny), dtype=np.bool_
        )
        self.tile_wall_heights_np = np.zeros((cfg.num_rows, cfg.num_cols), dtype=np.float32)
        self._current_rc: tuple[int, int] | None = None
        super().__init__(cfg, device=device)

    def _add_sub_terrain(self, mesh, origin, row: int, col: int, sub_terrain_cfg) -> None:
        self._current_rc = (int(row), int(col))
        super()._add_sub_terrain(mesh, origin, row, col, sub_terrain_cfg)

    def _get_terrain_mesh(self, difficulty: float, cfg):
        size = tuple(float(v) for v in cfg.size)
        mask = None
        wall_h = 0.0
        mesh = None
        origin = None

        if isinstance(cfg, VisionHighPlatformCfg):
            wall_h = _interp(cfg.height_range[0], cfg.height_range[1], difficulty)
            mesh, origin, mask = build_high_platform_mesh(
                size=size, platform_width=float(cfg.platform_width), wall_height=wall_h, return_edge_mask=True
            )
        elif isinstance(cfg, VisionBoxUpDownCfg):
            wall_h = _interp(cfg.height_range[0], cfg.height_range[1], difficulty)
            mesh, origin, mask = build_box_up_down_mesh(
                size=size,
                platform_width=float(cfg.platform_width),
                wall_height=wall_h,
                ring_width=float(cfg.ring_width),
                return_edge_mask=True,
            )
        elif isinstance(cfg, VisionGapRingCfg):
            gw = _interp(cfg.gap_width_range[0], cfg.gap_width_range[1], difficulty)
            mesh, origin, mask = build_gap_ring_mesh(
                size=size,
                platform_width=float(cfg.platform_width),
                gap_width=gw,
                middle_deck_width=float(cfg.middle_deck_width),
                chasm_depth=float(cfg.chasm_depth),
                return_edge_mask=True,
            )
        elif isinstance(cfg, VisionSteppingStonesCfg):
            sw = _interp(cfg.stone_width_range[0], cfg.stone_width_range[1], difficulty)
            sg = _interp(cfg.stone_gap_range[0], cfg.stone_gap_range[1], difficulty)
            hj = _interp(0.0, cfg.height_jitter_max, difficulty)
            xyj = _interp(0.0, cfg.xy_jitter_max, difficulty)
            rng = np.random.default_rng(int(self.np_rng.integers(0, 2**31 - 1)))
            mesh, origin, mask = build_stepping_stones_mesh(
                size=size,
                platform_width=float(cfg.platform_width),
                stone_width=sw,
                stone_gap=sg,
                height_jitter=hj,
                xy_jitter=xyj,
                chasm_depth=float(cfg.chasm_depth),
                rng=rng,
                return_edge_mask=True,
            )

        if mesh is not None and origin is not None:
            transform = np.eye(4)
            transform[:2, 3] = -0.5 * size[0], -0.5 * size[1]
            mesh.apply_transform(transform)
            origin = np.asarray(origin, dtype=np.float64) + transform[:3, 3]
            # Record edge mask / wall height keyed by difficulty & sub-terrain order via list fallback
            if not hasattr(self, "_generated_meta"):
                self._generated_meta = []
            self._generated_meta.append((mask, float(wall_h)))
            return mesh, origin

        if not hasattr(self, "_generated_meta"):
            self._generated_meta = []
        self._generated_meta.append((None, 0.0))
        return super()._get_terrain_mesh(difficulty, cfg)


class ThunderVisionTerrainImporter(ThunderTerrainImporter):
    """Exposes GPU cliff-edge masks and per-tile wall heights built by ``ThunderVisionTerrainGenerator``."""

    def __init__(self, cfg: TerrainImporterCfg):
        super().__init__(cfg)
        gen = getattr(self, "_terrain_generator", None)
        if gen is not None and hasattr(gen, "_generated_meta"):
            rows, cols = int(gen.cfg.num_rows), int(gen.cfg.num_cols)
            meta = gen._generated_meta
            if len(meta) == rows * cols:
                # Curriculum generator iterates col-major (col outer, row inner) in Isaac Lab
                idx = 0
                for c in range(cols):
                    for r in range(rows):
                        mask, wh = meta[idx]
                        if mask is not None and mask.shape == (gen._edge_nx, gen._edge_ny):
                            gen.edge_masks_np[r, c] = mask
                        gen.tile_wall_heights_np[r, c] = wh
                        idx += 1
            self.edge_masks = torch.from_numpy(gen.edge_masks_np).to(device=self.device, dtype=torch.bool)
            self.tile_wall_heights = torch.from_numpy(gen.tile_wall_heights_np).to(
                device=self.device, dtype=torch.float32
            )
            self.edge_grid_res = float(VISION_EDGE_GRID_RES_M)
        else:
            self.edge_masks = None
            self.tile_wall_heights = None
            self.edge_grid_res = float(VISION_EDGE_GRID_RES_M)


@configclass
class ThunderVisionTerrainImporterCfg(TerrainImporterCfg):
    class_type: type = ThunderVisionTerrainImporter


def vision_terrain_cfg() -> TerrainGeneratorCfg:
    """Build the 20x20 Thunder V5 all-terrain + parkour curriculum generator."""
    size = VISION_TILE_SIZE_M
    return TerrainGeneratorCfg(
        class_type=ThunderVisionTerrainGenerator,
        size=size,
        border_width=25.0,
        num_rows=VISION_NUM_ROWS,
        num_cols=VISION_NUM_COLS,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        curriculum=True,
        sub_terrains={
            "flat": MeshFlatSlabTerrainCfg(
                proportion=VISION_TERRAIN_PROPORTIONS["flat"],
                size=size,
            ),
            "rough_slope": ThunderHybridInvertedPyramidSlopeTerrainCfg(
                proportion=VISION_TERRAIN_PROPORTIONS["rough_slope"],
                size=size,
                slope_range=(0.05, math.tan(math.radians(VISION_SLOPE_MAX_DEG))),
                platform_width=2.6,
                border_width=0.25,
                hybrid_rough_slope=True,
                rough_slope_deg_range=(3.0, VISION_SLOPE_MAX_DEG),
                rough_bump_range=(0.015, 0.040),
            ),
            "stairs_up": ThunderInvertedPyramidStairsTerrainCfg(
                proportion=VISION_TERRAIN_PROPORTIONS["stairs_up"],
                size=size,
                step_height_range=VISION_STAIR_HEIGHT_RANGE_M,
                step_width=0.30,
                step_width_range=VISION_STAIR_TREAD_WIDTH_RANGE_M,
                platform_width=2.6,
                border_width=0.5,
            ),
            "stairs_down": ThunderPyramidStairsTerrainCfg(
                proportion=VISION_TERRAIN_PROPORTIONS["stairs_down"],
                size=size,
                step_height_range=VISION_STAIR_HEIGHT_RANGE_M,
                step_width=0.30,
                step_width_range=VISION_STAIR_TREAD_WIDTH_RANGE_M,
                platform_width=2.6,
                border_width=0.5,
            ),
            "single_curb_step": ThunderMeshTerrainCfg(
                function=single_curb_step_terrain,
                proportion=VISION_TERRAIN_PROPORTIONS["single_curb_step"],
                size=size,
                curb_height_range=VISION_CURB_HEIGHT_RANGE_M,
            ),
            "high_platform": VisionHighPlatformCfg(
                function=_high_platform_fn,
                proportion=VISION_TERRAIN_PROPORTIONS["high_platform"],
                size=size,
                height_range=VISION_HIGH_PLATFORM_HEIGHT_RANGE_M,
                platform_width=3.2,
            ),
            "box_up_down": VisionBoxUpDownCfg(
                function=_box_up_down_fn,
                proportion=VISION_TERRAIN_PROPORTIONS["box_up_down"],
                size=size,
                height_range=VISION_BOX_UP_DOWN_HEIGHT_RANGE_M,
                platform_width=3.0,
                ring_width=VISION_BOX_UP_DOWN_RING_WIDTH_M,
            ),
            "gap": VisionGapRingCfg(
                function=_gap_ring_fn,
                proportion=VISION_TERRAIN_PROPORTIONS["gap"],
                size=size,
                gap_width_range=VISION_GAP_WIDTH_RANGE_M,
                platform_width=3.2,
                middle_deck_width=VISION_GAP_MIDDLE_DECK_M,
                chasm_depth=VISION_GAP_CHASM_DEPTH_M,
            ),
            "stepping_stones": VisionSteppingStonesCfg(
                function=_stepping_stones_fn,
                proportion=VISION_TERRAIN_PROPORTIONS["stepping_stones"],
                size=size,
                stone_width_range=VISION_STONE_WIDTH_RANGE_M,
                stone_gap_range=VISION_STONE_GAP_RANGE_M,
                platform_width=2.6,
                height_jitter_max=VISION_STONE_HEIGHT_JITTER_MAX_M,
                xy_jitter_max=VISION_STONE_XY_JITTER_MAX_M,
                chasm_depth=VISION_STONE_CHASM_DEPTH_M,
            ),
            "discrete_boxes": ThunderMeshTerrainCfg(
                function=bounded_boxes_terrain,
                proportion=VISION_TERRAIN_PROPORTIONS["discrete_boxes"],
                size=size,
                max_adjacent_drop=VISION_DISCRETE_BOX_HEIGHT_RANGE_M[1],
                grid_width=0.50,
                platform_width=2.6,
            ),
        },
    )
