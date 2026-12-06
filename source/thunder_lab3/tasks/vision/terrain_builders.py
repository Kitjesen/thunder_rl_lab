"""Pure NumPy + Trimesh watertight parkour terrain builders & 5 cm cliff-edge masks for Thunder V5."""
from __future__ import annotations

import numpy as np
import trimesh

from .config import (
    VISION_BEAM_CHASM_DEPTH_M,
    VISION_BEAM_GAP_LENGTH_M,
    VISION_BOX_UP_DOWN_RING_WIDTH_M,
    VISION_CONSECUTIVE_WALLS_TIER1_WIDTH_M,
    VISION_EDGE_DROP_THRESHOLD_M,
    VISION_EDGE_GRID_RES_M,
    VISION_GAP_CHASM_DEPTH_M,
    VISION_GAP_MIDDLE_DECK_M,
    VISION_PALLET_CHASM_DEPTH_M,
    VISION_STONE_CHASM_DEPTH_M,
)

_BOX_FACES = np.array(
    [
        [0, 2, 1], [0, 3, 2],  # bottom (-z)
        [4, 5, 6], [4, 6, 7],  # top (+z)
        [0, 1, 5], [0, 5, 4],  # front (-y)
        [2, 3, 7], [2, 7, 6],  # back (+y)
        [0, 4, 7], [0, 7, 3],  # left (-x)
        [1, 2, 6], [1, 6, 5],  # right (+x)
    ],
    dtype=np.int64,
)


def _boxes_to_trimesh(
    specs: list[tuple[float, float, float, float, float]],
    bottom_z: float,
) -> trimesh.Trimesh:
    """Vectorized watertight multi-box mesh builder extruded down to ``bottom_z``."""
    tol = 1.0e-9
    valid = [
        (float(x0), float(x1), float(y0), float(y1), float(tz))
        for x0, x1, y0, y1, tz in specs
        if (x1 - x0) > tol and (y1 - y0) > tol and (tz - bottom_z) > tol
    ]
    if not valid:
        raise ValueError("Cannot construct terrain mesh from zero valid boxes")
    arr = np.asarray(valid, dtype=np.float64)
    n = arr.shape[0]
    x0, x1, y0, y1, tz = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
    verts = np.empty((n, 8, 3), dtype=np.float64)
    verts[:, 0, 0] = x0; verts[:, 0, 1] = y0; verts[:, 0, 2] = bottom_z
    verts[:, 1, 0] = x1; verts[:, 1, 1] = y0; verts[:, 1, 2] = bottom_z
    verts[:, 2, 0] = x1; verts[:, 2, 1] = y1; verts[:, 2, 2] = bottom_z
    verts[:, 3, 0] = x0; verts[:, 3, 1] = y1; verts[:, 3, 2] = bottom_z
    verts[:, 4, 0] = x0; verts[:, 4, 1] = y0; verts[:, 4, 2] = tz
    verts[:, 5, 0] = x1; verts[:, 5, 1] = y0; verts[:, 5, 2] = tz
    verts[:, 6, 0] = x1; verts[:, 6, 1] = y1; verts[:, 6, 2] = tz
    verts[:, 7, 0] = x0; verts[:, 7, 1] = y1; verts[:, 7, 2] = tz
    offsets = (np.arange(n, dtype=np.int64) * 8)[:, None, None]
    faces = (_BOX_FACES[None, :, :] + offsets).reshape(-1, 3)
    return trimesh.Trimesh(vertices=verts.reshape(-1, 3), faces=faces, process=False, validate=False)


def _add_ring_specs(
    specs: list[tuple[float, float, float, float, float]],
    ox0: float,
    ox1: float,
    oy0: float,
    oy1: float,
    ix0: float,
    ix1: float,
    iy0: float,
    iy1: float,
    top_z: float,
) -> None:
    specs.append((ox0, ox1, oy0, iy0, top_z))
    specs.append((ox0, ox1, iy1, oy1, top_z))
    specs.append((ox0, ix0, iy0, iy1, top_z))
    specs.append((ix1, ox1, iy0, iy1, top_z))


def rasterize_boxes_edge_mask(
    box_specs: list[tuple[float, float, float, float, float]],
    size: tuple[float, float],
    *,
    default_z: float = 0.0,
    resolution: float = VISION_EDGE_GRID_RES_M,
    drop_threshold: float = VISION_EDGE_DROP_THRESHOLD_M,
) -> np.ndarray:
    """Rasterize box top heights onto a 5 cm grid and mark pixels adjacent to cliff drops."""
    sx, sy = float(size[0]), float(size[1])
    nx = max(2, int(round(sx / resolution)))
    ny = max(2, int(round(sy / resolution)))
    z_grid = np.full((nx, ny), float(default_z), dtype=np.float32)
    for x0, x1, y0, y1, top_z in box_specs:
        ix0 = max(0, min(nx, int(np.floor(x0 / resolution))))
        ix1 = max(0, min(nx, int(np.ceil(x1 / resolution))))
        iy0 = max(0, min(ny, int(np.floor(y0 / resolution))))
        iy1 = max(0, min(ny, int(np.ceil(y1 / resolution))))
        if ix1 > ix0 and iy1 > iy0:
            z_grid[ix0:ix1, iy0:iy1] = np.maximum(z_grid[ix0:ix1, iy0:iy1], float(top_z))

    padded = np.pad(z_grid, pad_width=1, mode="edge")
    min_nb = padded[1:-1, 1:-1].copy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            min_nb = np.minimum(min_nb, padded[1 + dx : 1 + dx + nx, 1 + dy : 1 + dy + ny])
    return (z_grid - min_nb) > float(drop_threshold)


def build_high_platform_mesh(
    size: tuple[float, float],
    platform_width: float,
    wall_height: float,
    *,
    base_thickness: float = 0.15,
    return_edge_mask: bool = False,
):
    """Build watertight single-wall climb ring: center spawn floor (0) -> outer climb deck (+H)."""
    sx, sy = float(size[0]), float(size[1])
    pw = float(platform_width)
    h = float(wall_height)
    if h <= 0.0:
        raise ValueError(f"wall_height must be positive, got {h}")
    if pw >= min(sx, sy) - 1.5:
        raise ValueError(f"platform_width={pw} too large for {sx}x{sy} tile")

    cx, cy = 0.5 * sx, 0.5 * sy
    r0 = 0.5 * pw
    bottom_z = -float(base_thickness)
    specs: list[tuple[float, float, float, float, float]] = [
        (0.0, sx, 0.0, sy, 0.0),
    ]
    _add_ring_specs(specs, 0.0, sx, 0.0, sy, cx - r0, cx + r0, cy - r0, cy + r0, h)
    mesh = _boxes_to_trimesh(specs, bottom_z=bottom_z)
    origin = np.array((cx, cy, 0.0), dtype=np.float64)
    if return_edge_mask:
        return mesh, origin, rasterize_boxes_edge_mask(specs, size, default_z=0.0)
    return mesh, origin


def build_box_up_down_mesh(
    size: tuple[float, float],
    platform_width: float,
    wall_height: float,
    *,
    ring_width: float = VISION_BOX_UP_DOWN_RING_WIDTH_M,
    base_thickness: float = 0.15,
    return_edge_mask: bool = False,
):
    """Build watertight climb-up -> top roll -> drop-down ring: center (0) -> ring (+H) -> outer (0)."""
    sx, sy = float(size[0]), float(size[1])
    pw = float(platform_width)
    h = float(wall_height)
    rw = float(ring_width)
    if h <= 0.0 or rw <= 0.6:
        raise ValueError(f"Invalid box_up_down params: wall_height={h}, ring_width={rw}")
    if pw + 2.0 * rw >= min(sx, sy) - 1.6:
        raise ValueError(f"platform_width={pw} + 2*ring_width={2*rw} leaves insufficient outer deck on {sx}x{sy}")

    cx, cy = 0.5 * sx, 0.5 * sy
    r0 = 0.5 * pw
    r1 = r0 + rw
    bottom_z = -float(base_thickness)
    specs: list[tuple[float, float, float, float, float]] = [
        (0.0, sx, 0.0, sy, 0.0),
    ]
    _add_ring_specs(specs, cx - r1, cx + r1, cy - r1, cy + r1, cx - r0, cx + r0, cy - r0, cy + r0, h)
    mesh = _boxes_to_trimesh(specs, bottom_z=bottom_z)
    origin = np.array((cx, cy, 0.0), dtype=np.float64)
    if return_edge_mask:
        return mesh, origin, rasterize_boxes_edge_mask(specs, size, default_z=0.0)
    return mesh, origin


def build_gap_ring_mesh(
    size: tuple[float, float],
    platform_width: float,
    gap_width: float,
    *,
    middle_deck_width: float = VISION_GAP_MIDDLE_DECK_M,
    chasm_depth: float = VISION_GAP_CHASM_DEPTH_M,
    base_thickness: float = 0.15,
    return_edge_mask: bool = False,
):
    """Build watertight concentric dual-gap chasm tile sized for Thunder V5's 0.92 m wheelbase."""
    sx, sy = float(size[0]), float(size[1])
    pw = float(platform_width)
    gw = float(gap_width)
    mw = float(middle_deck_width)
    chasm_z = -abs(float(chasm_depth))
    if gw <= 0.0:
        raise ValueError(f"gap_width must be positive, got {gw}")
    if pw + 2.0 * gw >= min(sx, sy) - 0.8:
        raise ValueError(f"gap_width={gw} leaves no landing deck on {sx}x{sy} tile")

    cx, cy = 0.5 * sx, 0.5 * sy
    r0 = 0.5 * pw
    r1_in = r0 + gw
    half_tile = 0.5 * min(sx, sy)
    bottom_z = chasm_z - float(base_thickness)
    specs: list[tuple[float, float, float, float, float]] = [
        (0.0, sx, 0.0, sy, chasm_z),
        (cx - r0, cx + r0, cy - r0, cy + r0, 0.0),
    ]
    if r1_in + mw + gw <= half_tile - 0.8:
        r1_out = r1_in + mw
        _add_ring_specs(specs, cx - r1_out, cx + r1_out, cy - r1_out, cy + r1_out, cx - r1_in, cx + r1_in, cy - r1_in, cy + r1_in, 0.0)
        r2_in = r1_out + gw
        _add_ring_specs(specs, 0.0, sx, 0.0, sy, cx - r2_in, cx + r2_in, cy - r2_in, cy + r2_in, 0.0)
    else:
        _add_ring_specs(specs, 0.0, sx, 0.0, sy, cx - r1_in, cx + r1_in, cy - r1_in, cy + r1_in, 0.0)

    mesh = _boxes_to_trimesh(specs, bottom_z=bottom_z)
    origin = np.array((cx, cy, 0.0), dtype=np.float64)
    if return_edge_mask:
        return mesh, origin, rasterize_boxes_edge_mask(specs, size, default_z=chasm_z)
    return mesh, origin


def build_stepping_stones_mesh(
    size: tuple[float, float],
    platform_width: float,
    stone_width: float,
    stone_gap: float,
    *,
    height_jitter: float = 0.0,
    xy_jitter: float = 0.0,
    border_width: float = 0.50,
    chasm_depth: float = VISION_STONE_CHASM_DEPTH_M,
    base_thickness: float = 0.15,
    rng: np.random.Generator | None = None,
    return_edge_mask: bool = False,
):
    """Build watertight brick-staggered stepping-stone rings with a flush outer border (zero perimeter moat)."""
    sx, sy = float(size[0]), float(size[1])
    pw = float(platform_width)
    sw = float(stone_width)
    sg = float(stone_gap)
    bw_min = float(border_width)
    chasm_z = -abs(float(chasm_depth))
    if sw <= 0.15 or sg < 0.04:
        raise ValueError(f"Invalid stepping stone dimensions: width={sw}, gap={sg}")
    if rng is None:
        rng = np.random.default_rng(0)

    cx, cy = 0.5 * sx, 0.5 * sy
    pad_half = 0.5 * pw
    pitch = sw + sg
    bottom_z = chasm_z - float(base_thickness)

    def _outward_rings(half_span: float) -> list[float]:
        rings: list[float] = []
        v = pad_half + sg + 0.5 * sw
        limit = half_span - bw_min - 0.5 * sw - sg
        while v <= limit + 1e-6:
            rings.append(v)
            v += pitch
        return rings

    out_x = _outward_rings(0.5 * sx)
    out_y = _outward_rings(0.5 * sy)
    # Match outer border inner edge flush to (last_stone_edge + sg) so L0/L1 never create a wide perimeter moat
    outer_hx = (out_x[-1] + 0.5 * sw + sg) if out_x else (0.5 * sx - bw_min)
    outer_hy = (out_y[-1] + 0.5 * sw + sg) if out_y else (0.5 * sy - bw_min)
    bx_in = max(bw_min, 0.5 * sx - outer_hx)
    by_in = max(bw_min, 0.5 * sy - outer_hy)

    specs: list[tuple[float, float, float, float, float]] = [
        (0.0, sx, 0.0, sy, chasm_z),
        (cx - pad_half, cx + pad_half, cy - pad_half, cy + pad_half, 0.0),
    ]
    if bx_in > 0.05 or by_in > 0.05:
        _add_ring_specs(specs, 0.0, sx, 0.0, sy, bx_in, sx - bx_in, by_in, sy - by_in, 0.0)

    safe_xy_jit = min(float(xy_jitter), 0.30 * sg)
    margin = 0.5 * sg
    placed: list[tuple[float, float, float, float]] = []

    def _try_add_stone(ox: float, oy: float) -> None:
        jx = float(rng.uniform(-safe_xy_jit, safe_xy_jit)) if safe_xy_jit > 0.0 else 0.0
        jy = float(rng.uniform(-safe_xy_jit, safe_xy_jit)) if safe_xy_jit > 0.0 else 0.0
        jz = float(rng.uniform(-height_jitter, height_jitter)) if height_jitter > 0.0 else 0.0
        x0, x1 = ox + jx - 0.5 * sw, ox + jx + 0.5 * sw
        y0, y1 = oy + jy - 0.5 * sw, oy + jy + 0.5 * sw
        if (
            x1 > -pad_half - margin
            and x0 < pad_half + margin
            and y1 > -pad_half - margin
            and y0 < pad_half + margin
        ):
            return
        if (
            x0 < -outer_hx + margin
            or x1 > outer_hx - margin
            or y0 < -outer_hy + margin
            or y1 > outer_hy - margin
        ):
            return
        for ax0, ax1, ay0, ay1 in placed:
            if x1 > ax0 - 1e-4 and x0 < ax1 + 1e-4 and y1 > ay0 - 1e-4 and y0 < ay1 + 1e-4:
                return
        placed.append((x0, x1, y0, y1))
        specs.append((cx + x0, cx + x1, cy + y0, cy + y1, jz))

    # Concentric 4-way brick-staggered rings: exact pitch = sw + sg and half-pitch stagger across adjacent rings
    n_rings = max(len(out_x), len(out_y))
    for k in range(n_rings):
        stagger = 0.0 if (k % 2 == 0) else 0.5 * pitch
        if k < len(out_x):
            rx = out_x[k]
            y_lim = (out_y[k] if k < len(out_y) else outer_hy - sg - 0.5 * sw) + 1e-6
            ys: list[float] = []
            y = stagger
            while y <= y_lim:
                ys.append(y)
                if y > 1e-9:
                    ys.append(-y)
                y += pitch
            for sx_sgn in (-1.0, 1.0):
                for yc in sorted(ys):
                    _try_add_stone(sx_sgn * rx, yc)
        if k < len(out_y):
            ry = out_y[k]
            x_lim = (out_x[k] if k < len(out_x) else outer_hx - sg - 0.5 * sw) - pitch + 1e-6
            xs: list[float] = []
            x = stagger
            while x <= x_lim:
                xs.append(x)
                if x > 1e-9:
                    xs.append(-x)
                x += pitch
            for sy_sgn in (-1.0, 1.0):
                for xc in sorted(xs):
                    _try_add_stone(xc, sy_sgn * ry)

    mesh = _boxes_to_trimesh(specs, bottom_z=bottom_z)
    origin = np.array((cx, cy, 0.0), dtype=np.float64)
    if return_edge_mask:
        return mesh, origin, rasterize_boxes_edge_mask(specs, size, default_z=chasm_z)
    return mesh, origin


def build_consecutive_walls_mesh(
    size: tuple[float, float],
    platform_width: float,
    total_height: float,
    *,
    tier1_width: float = VISION_CONSECUTIVE_WALLS_TIER1_WIDTH_M,
    base_thickness: float = 0.15,
    return_edge_mask: bool = False,
):
    """Build watertight 2-tier consecutive climb terraces: center (0) -> tier-1 (+H/2) -> outer (+H)."""
    sx, sy = float(size[0]), float(size[1])
    pw = float(platform_width)
    h = float(total_height)
    tw1 = float(tier1_width)
    if h <= 0.0 or tw1 <= 0.6:
        raise ValueError(f"Invalid consecutive_walls params: total_height={h}, tier1_width={tw1}")
    if pw + 2.0 * tw1 >= min(sx, sy) - 1.6:
        raise ValueError(f"platform_width={pw} + 2*tier1_width={2*tw1} leaves insufficient tier-2 deck on {sx}x{sy}")

    cx, cy = 0.5 * sx, 0.5 * sy
    r0 = 0.5 * pw
    r1 = r0 + tw1
    h1 = 0.5 * h
    bottom_z = -float(base_thickness)
    specs: list[tuple[float, float, float, float, float]] = [
        (0.0, sx, 0.0, sy, 0.0),
    ]
    _add_ring_specs(specs, cx - r1, cx + r1, cy - r1, cy + r1, cx - r0, cx + r0, cy - r0, cy + r0, h1)
    _add_ring_specs(specs, 0.0, sx, 0.0, sy, cx - r1, cx + r1, cy - r1, cy + r1, h)
    mesh = _boxes_to_trimesh(specs, bottom_z=bottom_z)
    origin = np.array((cx, cy, 0.0), dtype=np.float64)
    if return_edge_mask:
        return mesh, origin, rasterize_boxes_edge_mask(specs, size, default_z=0.0)
    return mesh, origin


def build_climb_down_mesh(
    size: tuple[float, float],
    platform_width: float,
    drop_height: float,
    *,
    base_thickness: float = 0.15,
    return_edge_mask: bool = False,
):
    """Build watertight high-ledge drop-down tile: raised center plateau (+H) dropping to outer deck (0)."""
    sx, sy = float(size[0]), float(size[1])
    pw = float(platform_width)
    h = float(drop_height)
    if h <= 0.0:
        raise ValueError(f"drop_height must be positive, got {h}")
    if pw >= min(sx, sy) - 2.0:
        raise ValueError(f"platform_width={pw} leaves insufficient landing deck on {sx}x{sy}")

    cx, cy = 0.5 * sx, 0.5 * sy
    r0 = 0.5 * pw
    bottom_z = -float(base_thickness)
    specs: list[tuple[float, float, float, float, float]] = [
        (0.0, sx, 0.0, sy, 0.0),
        (cx - r0, cx + r0, cy - r0, cy + r0, h),
    ]
    mesh = _boxes_to_trimesh(specs, bottom_z=bottom_z)
    origin = np.array((cx, cy, h), dtype=np.float64)
    if return_edge_mask:
        return mesh, origin, rasterize_boxes_edge_mask(specs, size, default_z=0.0)
    return mesh, origin


def build_pallets_mesh(
    size: tuple[float, float],
    platform_width: float,
    slat_width: float,
    slat_gap: float,
    *,
    height_jitter: float = 0.0,
    runway_width: float = 3.0,
    border_width: float = 0.60,
    chasm_depth: float = VISION_PALLET_CHASM_DEPTH_M,
    base_thickness: float = 0.15,
    rng: np.random.Generator | None = None,
    return_edge_mask: bool = False,
):
    """Build watertight 4-way slatted pallet runways radiating from a flat central spawn pad."""
    sx, sy = float(size[0]), float(size[1])
    pw = float(platform_width)
    sw = float(slat_width)
    sg = float(slat_gap)
    rw = float(runway_width)
    bw = float(border_width)
    chasm_z = -abs(float(chasm_depth))
    if sw <= 0.12 or sg < 0.04:
        raise ValueError(f"Invalid pallet dimensions: slat_width={sw}, slat_gap={sg}")
    if rng is None:
        rng = np.random.default_rng(0)

    cx, cy = 0.5 * sx, 0.5 * sy
    r0 = 0.5 * pw
    r_run = 0.5 * rw
    bottom_z = chasm_z - float(base_thickness)
    specs: list[tuple[float, float, float, float, float]] = [
        (0.0, sx, 0.0, sy, chasm_z),
        (cx - r0, cx + r0, cy - r0, cy + r0, 0.0),
    ]
    if bw > 0.05:
        _add_ring_specs(specs, 0.0, sx, 0.0, sy, bw, sx - bw, bw, sy - bw, 0.0)

    pitch = sw + sg
    # +X and -X transverse slats
    for sign in (1.0, -1.0):
        pos = r0 + sg
        limit = 0.5 * sx - bw - sw
        while pos <= limit + 1e-6:
            jz = float(rng.uniform(-height_jitter, height_jitter)) if height_jitter > 0.0 else 0.0
            a = cx + sign * pos
            b = cx + sign * (pos + sw)
            x0, x1 = (a, b) if a < b else (b, a)
            specs.append((x0, x1, cy - r_run, cy + r_run, jz))
            pos += pitch

    # +Y and -Y transverse slats
    for sign in (1.0, -1.0):
        pos = r0 + sg
        limit = 0.5 * sy - bw - sw
        while pos <= limit + 1e-6:
            jz = float(rng.uniform(-height_jitter, height_jitter)) if height_jitter > 0.0 else 0.0
            a = cy + sign * pos
            b = cy + sign * (pos + sw)
            y0, y1 = (a, b) if a < b else (b, a)
            specs.append((cx - r_run, cx + r_run, y0, y1, jz))
            pos += pitch

    mesh = _boxes_to_trimesh(specs, bottom_z=bottom_z)
    origin = np.array((cx, cy, 0.0), dtype=np.float64)
    if return_edge_mask:
        return mesh, origin, rasterize_boxes_edge_mask(specs, size, default_z=chasm_z)
    return mesh, origin


def build_balance_beam_mesh(
    size: tuple[float, float],
    platform_width: float,
    beam_width: float,
    *,
    gap_length: float = VISION_BEAM_GAP_LENGTH_M,
    chasm_depth: float = VISION_BEAM_CHASM_DEPTH_M,
    base_thickness: float = 0.15,
    return_edge_mask: bool = False,
):
    """Build watertight '+' cross balance beams bridging a chasm from center pad to outer deck."""
    sx, sy = float(size[0]), float(size[1])
    pw = float(platform_width)
    bw = float(beam_width)
    gl = float(gap_length)
    chasm_z = -abs(float(chasm_depth))
    if bw <= 0.40 or gl <= 0.50:
        raise ValueError(f"Invalid balance_beam params: beam_width={bw}, gap_length={gl}")

    cx, cy = 0.5 * sx, 0.5 * sy
    r0 = 0.5 * pw
    r_out = r0 + gl
    if r_out >= 0.5 * min(sx, sy) - 0.8:
        raise ValueError(f"platform_width={pw} + 2*gap_length={2*gl} leaves insufficient outer deck on {sx}x{sy}")

    half_b = 0.5 * bw
    bottom_z = chasm_z - float(base_thickness)
    specs: list[tuple[float, float, float, float, float]] = [
        (0.0, sx, 0.0, sy, chasm_z),
        (cx - r0, cx + r0, cy - r0, cy + r0, 0.0),
        # Four narrow bridge arms radiating along +/-X and +/-Y
        (cx + r0, cx + r_out, cy - half_b, cy + half_b, 0.0),
        (cx - r_out, cx - r0, cy - half_b, cy + half_b, 0.0),
        (cx - half_b, cx + half_b, cy + r0, cy + r_out, 0.0),
        (cx - half_b, cx + half_b, cy - r_out, cy - r0, 0.0),
    ]
    _add_ring_specs(specs, 0.0, sx, 0.0, sy, cx - r_out, cx + r_out, cy - r_out, cy + r_out, 0.0)
    mesh = _boxes_to_trimesh(specs, bottom_z=bottom_z)
    origin = np.array((cx, cy, 0.0), dtype=np.float64)
    if return_edge_mask:
        return mesh, origin, rasterize_boxes_edge_mask(specs, size, default_z=chasm_z)
    return mesh, origin
