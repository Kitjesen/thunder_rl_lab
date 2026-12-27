"""Dependency-free vectorized watertight terrain mesh builders for Thunder Locomotion v0.0.5.

Kept free of Isaac Lab / Newton imports so every terrain geometry, L0-L9 progression,
watertight manifoldness, border flatness, and adjacent-drop bound can be unit-tested
offline on CPU.

All builders produce single closed solid ``trimesh.Trimesh`` meshes in tile coordinates
``[0, size_x] x [0, size_y]`` with outer tile borders flush at ``z = 0.0`` and return
``(mesh, origin)`` matching Isaac Lab's ``SubTerrainBaseCfg.function`` convention.
"""
from __future__ import annotations

import math
import numpy as np


_HEX_PRISM_FACES = np.array(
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


def _clamp01(difficulty: float) -> float:
    d = float(difficulty)
    if not math.isfinite(d) or d < 0.0 or d > 1.0:
        raise ValueError(f"difficulty must be finite and in [0, 1], got {difficulty!r}")
    return d


def _lerp(lo: float, hi: float, d: float) -> float:
    return float(lo) + float(d) * (float(hi) - float(lo))


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1.0e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def boxes_amplitude(difficulty: float) -> float:
    """Gradual height amplitude curve in [0.01, 0.20] m for Thunder boxes terrain."""
    d = _clamp01(difficulty)
    height = 0.01 + d * (0.20 - 0.01)
    if d > 0.1:
        height -= (15.0 / 14.0) * (d - 0.1) ** 2 * (1.0 - d) ** 2
    return height


def build_closed_surface_mesh(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    *,
    base_thickness: float = 0.10,
):
    """Extrude a 2D curvilinear surface grid ``(X, Y, Z)`` into one watertight closed solid.

    ``X``, ``Y``, ``Z`` must have identical shape ``(nx, ny)`` with ``nx >= 2, ny >= 2``,
    strictly increasing ``X`` along axis 0 and strictly increasing ``Y`` along axis 1.
    Every edge is shared by exactly two oppositely oriented triangles so
    ``mesh.is_watertight`` and ``mesh.is_volume`` hold by construction.
    """
    import trimesh

    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    if X.ndim != 2 or Y.shape != X.shape or Z.shape != X.shape:
        raise ValueError(f"Expected 2D matching arrays, got shapes {X.shape}, {Y.shape}, {Z.shape}")
    nx, ny = X.shape
    if nx < 2 or ny < 2:
        raise ValueError(f"Grid requires nx >= 2 and ny >= 2, got {(nx, ny)}")
    if not (np.all(np.diff(X, axis=0) > 1.0e-9) and np.all(np.diff(Y, axis=1) > 1.0e-9)):
        raise ValueError("Grid X must strictly increase along axis 0 and Y along axis 1")

    z_bot = float(np.min(Z)) - float(base_thickness)
    n_top = nx * ny
    top_verts = np.stack((X, Y, Z), axis=-1).reshape(n_top, 3)

    # Top surface triangles (CCW from +Z -> outward +Z normal).
    ii = np.arange(nx - 1, dtype=np.int64)[:, None]
    jj = np.arange(ny - 1, dtype=np.int64)[None, :]
    v00 = (ii * ny + jj).ravel()
    v10 = ((ii + 1) * ny + jj).ravel()
    v11 = ((ii + 1) * ny + (jj + 1)).ravel()
    v01 = (ii * ny + (jj + 1)).ravel()
    top_f1 = np.stack((v00, v10, v11), axis=-1)
    top_f2 = np.stack((v00, v11, v01), axis=-1)

    # Perimeter loop in CCW order looking from +Z (matches top boundary half-edges).
    south = np.arange(0, nx - 1, dtype=np.int64) * ny
    east = (nx - 1) * ny + np.arange(0, ny - 1, dtype=np.int64)
    north = np.arange(nx - 1, 0, -1, dtype=np.int64) * ny + (ny - 1)
    west = np.arange(ny - 1, 0, -1, dtype=np.int64)
    p_top = np.concatenate((south, east, north, west))
    m = len(p_top)

    p_bot_verts = top_verts[p_top].copy()
    p_bot_verts[:, 2] = z_bot
    c_bot_vert = np.array(
        [[0.5 * (float(X[0, 0]) + float(X[-1, -1])), 0.5 * (float(Y[0, 0]) + float(Y[-1, -1])), z_bot]],
        dtype=np.float64,
    )
    verts = np.vstack((top_verts, p_bot_verts, c_bot_vert))

    p_bot = n_top + np.arange(m, dtype=np.int64)
    c_bot_idx = n_top + m
    next_idx = (np.arange(m, dtype=np.int64) + 1) % m

    pt0, pt1 = p_top, p_top[next_idx]
    pb0, pb1 = p_bot, p_bot[next_idx]
    side_f1 = np.stack((pt1, pt0, pb0), axis=-1)
    side_f2 = np.stack((pt1, pb0, pb1), axis=-1)
    bot_f = np.stack((np.full(m, c_bot_idx, dtype=np.int64), pb1, pb0), axis=-1)

    faces = np.vstack((top_f1, top_f2, side_f1, side_f2, bot_f))
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False, validate=False)


def build_hex_prisms_mesh(
    prisms: list[tuple[float, float, float, float, float, float, float, float]],
    bottom_z: float,
):
    """Build a vectorized watertight mesh from hexahedral prisms extruded down to ``bottom_z``.

    Each prism tuple is ``(x0, x1, y0, y1, z00, z10, z11, z01)`` with ``x1 > x0``,
    ``y1 > y0``, and all top corner heights strictly greater than ``bottom_z``.
    """
    import trimesh

    arr = np.asarray(prisms, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 8 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty [N, 8] prism specs, got {arr.shape}")
    x0, x1, y0, y1 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    z00, z10, z11, z01 = arr[:, 4], arr[:, 5], arr[:, 6], arr[:, 7]
    if np.any(x1 <= x0) or np.any(y1 <= y0):
        raise ValueError("All prism x1 > x0 and y1 > y0 must hold")
    if np.any(arr[:, 4:] <= bottom_z + 1.0e-9):
        raise ValueError("All prism top heights must exceed bottom_z")

    n = arr.shape[0]
    verts = np.empty((n, 8, 3), dtype=np.float64)
    verts[:, 0, 0] = x0; verts[:, 0, 1] = y0; verts[:, 0, 2] = bottom_z
    verts[:, 1, 0] = x1; verts[:, 1, 1] = y0; verts[:, 1, 2] = bottom_z
    verts[:, 2, 0] = x1; verts[:, 2, 1] = y1; verts[:, 2, 2] = bottom_z
    verts[:, 3, 0] = x0; verts[:, 3, 1] = y1; verts[:, 3, 2] = bottom_z
    verts[:, 4, 0] = x0; verts[:, 4, 1] = y0; verts[:, 4, 2] = z00
    verts[:, 5, 0] = x1; verts[:, 5, 1] = y0; verts[:, 5, 2] = z10
    verts[:, 6, 0] = x1; verts[:, 6, 1] = y1; verts[:, 6, 2] = z11
    verts[:, 7, 0] = x0; verts[:, 7, 1] = y1; verts[:, 7, 2] = z01

    offsets = (np.arange(n, dtype=np.int64) * 8)[:, None, None]
    faces = (_HEX_PRISM_FACES[None, :, :] + offsets).reshape(-1, 3)
    return trimesh.Trimesh(vertices=verts.reshape(-1, 3), faces=faces, process=False, validate=False)


def build_ramp_stair_split_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    inverted: bool,
    step_height_range: tuple[float, float] = (0.04, 0.20),
    step_width: float = 0.30,
    num_steps: int = 6,
    center_half_x: float = 1.10,
    corridor_half_y: float = 2.40,
    cheek_width_y: float = 1.20,
    base_thickness: float = 0.10,
):
    """Build parallel left-ramp / right-stairs split terrain (exact 90-deg stairs beside smooth ramp).

    ``inverted=True`` places the center spawn platform depressed at ``z = -H`` so driving
    outward climbs UP (``ramp_stair_split_up``); ``inverted=False`` elevates the center to
    ``z = +H`` so driving outward climbs DOWN (``ramp_stair_split_down``).

    On ``+x``, left (``y > 0``) is the smooth continuous ramp and right (``y < 0``) is exact
    90-deg stairs. On ``-x``, left/right are mirrored so both left-ramp/right-stair and
    left-stair/right-ramp straddling symmetries exist in every tile.
    """
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    step_h = _lerp(step_height_range[0], step_height_range[1], d)
    n_steps = int(num_steps)
    w = float(step_width)
    run = n_steps * w
    cx = float(center_half_x)
    cy = float(corridor_half_y)
    cw = float(cheek_width_y)
    if cx + run >= hx - 0.2 or cy + cw >= hy - 0.1:
        raise ValueError("Ramp-stair corridor exceeds tile dimensions")

    total_h = n_steps * step_h
    z_center = -total_h if inverted else total_h
    bottom_z = min(0.0, z_center) - float(base_thickness)
    prisms: list[tuple[float, float, float, float, float, float, float, float]] = []

    def add_box(x0: float, x1: float, y0: float, y1: float, z: float) -> None:
        if x1 - x0 > 1.0e-9 and y1 - y0 > 1.0e-9:
            prisms.append((x0 + hx, x1 + hx, y0 + hy, y1 + hy, z, z, z, z))

    def add_prism(
        x0: float, x1: float, y0: float, y1: float,
        z00: float, z10: float, z11: float, z01: float,
    ) -> None:
        if x1 - x0 > 1.0e-9 and y1 - y0 > 1.0e-9:
            prisms.append((x0 + hx, x1 + hx, y0 + hy, y1 + hy, z00, z10, z11, z01))

    x_end = cx + run
    y_outer = cy + cw

    # 1. Outer flat border at z = 0 around all 4 sides.
    add_box(-hx, -x_end, -hy, hy, 0.0)
    add_box(x_end, hx, -hy, hy, 0.0)
    add_box(-x_end, x_end, -hy, -y_outer, 0.0)
    add_box(-x_end, x_end, y_outer, hy, 0.0)

    # 2. Center flat spawn platform at z = z_center (straddling y = 0 seam).
    add_box(-cx, cx, -cy, cy, z_center)
    # Center side cheeks transitioning smoothly from z_center (|y|=cy) to 0 (|y|=y_outer).
    add_prism(-cx, cx, cy, y_outer, z_center, z_center, 0.0, 0.0)
    add_prism(-cx, cx, -y_outer, -cy, 0.0, 0.0, z_center, z_center)

    # 3. +x corridor: left (y in [0, cy]) = smooth ramp, right (y in [-cy, 0]) = exact stairs.
    add_prism(cx, x_end, 0.0, cy, z_center, 0.0, 0.0, z_center)
    # +x north cheek (adjacent to ramp) transitions smoothly from ramp height to 0.
    add_prism(cx, x_end, cy, y_outer, z_center, 0.0, 0.0, 0.0)
    for k in range(n_steps):
        sx0 = cx + k * w
        sx1 = cx + (k + 1) * w
        # Step k+1 moves from z_center toward 0 (inverted: rises +step_h; normal: drops -step_h).
        zk = z_center + (k + 1) * (step_h if inverted else -step_h)
        add_box(sx0, sx1, -cy, 0.0, zk)
        # +x south cheek beside stair step k transitions from zk to 0.
        add_prism(sx0, sx1, -y_outer, -cy, 0.0, 0.0, zk, zk)

    # 4. -x corridor: mirrored! y in [-cy, 0] = smooth ramp, y in [0, cy] = exact stairs.
    add_prism(-x_end, -cx, -cy, 0.0, 0.0, z_center, z_center, 0.0)
    # -x south cheek (adjacent to ramp) transitions smoothly from ramp height to 0.
    add_prism(-x_end, -cx, -y_outer, -cy, 0.0, 0.0, z_center, 0.0)
    for k in range(n_steps):
        sx1 = -cx - k * w
        sx0 = -cx - (k + 1) * w
        zk = z_center + (k + 1) * (step_h if inverted else -step_h)
        add_box(sx0, sx1, 0.0, cy, zk)
        # -x north cheek beside stair step k transitions from zk to 0.
        add_prism(sx0, sx1, cy, y_outer, zk, zk, 0.0, 0.0)

    mesh = build_hex_prisms_mesh(prisms, bottom_z=bottom_z)
    origin = np.array((hx, hy, z_center), dtype=np.float64)
    return mesh, origin


def build_corridor_stairs_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    inverted: bool = True,
    step_height_range: tuple[float, float] = (0.06, 0.25),
    step_width: float = 0.30,
    step_height_jitter: float = 0.0,
    rng: np.random.Generator | None = None,
    max_stair_run: float = 4.80,
    back_ramp_x: float = 0.40,
    pad_length_x: float = 1.60,
    corridor_half_y: float = 2.40,
    cheek_width_y: float = 1.20,
    base_thickness: float = 0.10,
):
    """Build a watertight one-way corridor staircase along +X terminating flush at z = 0.0.

    ``inverted=True`` places the approach pad depressed at ``z = -H`` so driving +X climbs UP
    (``long_stairs_up`` / ``wide_stairs_up``). ``inverted=False`` elevates the approach pad to
    ``z = +H`` so driving +X descends DOWN (``wide_stairs_down``). Optional per-step
    ``step_height_jitter`` (applied on ~35% of tiles when ``rng`` is provided) exposes
    irregular mixed-height flights while keeping the final landing and all 4 outer borders
    strictly flush at ``z = 0.0``.
    """
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    w = float(step_width)
    if w <= 0.0:
        raise ValueError(f"step_width must be positive, got {step_width!r}")
    step_h = _lerp(step_height_range[0], step_height_range[1], d)
    n_steps = max(2, int(math.floor(float(max_stair_run) / w)))
    run = n_steps * w

    x_pad0 = -hx + float(back_ramp_x)
    x_pad1 = x_pad0 + float(pad_length_x)
    x_end = x_pad1 + run
    cy = float(corridor_half_y)
    y_outer = cy + float(cheek_width_y)
    if x_end >= hx - 0.5 or y_outer >= hy - 0.1:
        raise ValueError(
            f"Corridor stairs exceed tile dimensions: x_end={x_end:.3f} vs hx={hx:.3f}, y_outer={y_outer:.3f} vs hy={hy:.3f}"
        )

    jitter = max(0.0, float(step_height_jitter))
    if jitter > 0.0 and rng is not None and float(rng.random()) < 0.35:
        scales = rng.uniform(max(0.5, 1.0 - jitter), 1.0 + jitter, size=n_steps)
        step_heights = np.clip(step_h * scales, 0.04, 0.25)
    else:
        step_heights = np.full(n_steps, step_h, dtype=np.float64)

    total_h = float(np.sum(step_heights))
    z_start = -total_h if inverted else total_h
    bottom_z = min(0.0, z_start) - float(base_thickness)
    prisms: list[tuple[float, float, float, float, float, float, float, float]] = []

    def add_box(x0: float, x1: float, y0: float, y1: float, z: float) -> None:
        if x1 - x0 > 1.0e-9 and y1 - y0 > 1.0e-9:
            prisms.append((x0 + hx, x1 + hx, y0 + hy, y1 + hy, z, z, z, z))

    def add_prism(
        x0: float, x1: float, y0: float, y1: float,
        z00: float, z10: float, z11: float, z01: float,
    ) -> None:
        if x1 - x0 > 1.0e-9 and y1 - y0 > 1.0e-9:
            prisms.append((x0 + hx, x1 + hx, y0 + hy, y1 + hy, z00, z10, z11, z01))

    # 1. Outer flat side strips (|y| >= y_outer) and flat exit landing [x_end, +hx] at z = 0.0.
    add_box(-hx, hx, -hy, -y_outer, 0.0)
    add_box(-hx, hx, y_outer, hy, 0.0)
    add_box(x_end, hx, -y_outer, y_outer, 0.0)

    # 2. Smooth back transition ramp [-hx, x_pad0] keeping x = -hx strictly flush at z = 0.0.
    add_prism(-hx, x_pad0, -cy, cy, 0.0, z_start, z_start, 0.0)
    add_prism(-hx, x_pad0, cy, y_outer, 0.0, z_start, 0.0, 0.0)
    add_prism(-hx, x_pad0, -y_outer, -cy, 0.0, 0.0, z_start, 0.0)

    # 3. Flat approach/spawn pad [x_pad0, x_pad1] at z = z_start with side cheeks.
    add_box(x_pad0, x_pad1, -cy, cy, z_start)
    add_prism(x_pad0, x_pad1, cy, y_outer, z_start, z_start, 0.0, 0.0)
    add_prism(x_pad0, x_pad1, -y_outer, -cy, 0.0, 0.0, z_start, z_start)

    # 4. Exact 90-deg steps [x_pad1, x_end] terminating at z = 0.0 on the final step.
    cum_h = 0.0
    for k in range(n_steps):
        sx0 = x_pad1 + k * w
        sx1 = sx0 + w
        cum_h += float(step_heights[k])
        zk = 0.0 if k == n_steps - 1 else (z_start + cum_h if inverted else z_start - cum_h)
        add_box(sx0, sx1, -cy, cy, zk)
        add_prism(sx0, sx1, cy, y_outer, zk, zk, 0.0, 0.0)
        add_prism(sx0, sx1, -y_outer, -cy, 0.0, 0.0, zk, zk)

    mesh = build_hex_prisms_mesh(prisms, bottom_z=bottom_z)
    origin = np.array((0.5 * (x_pad0 + x_pad1) + hx, hy, z_start), dtype=np.float64)
    return mesh, origin


def build_single_curb_step_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    curb_height_range: tuple[float, float] = (0.08, 0.40),
    base_thickness: float = 0.10,
):
    """Build v0.0.19o short-crest belly-clearance T-ramp/curb obstacles up to 40 cm.

    Every tabletop crest is strictly shorter than Thunder V5's 0.72 m wheelbase (L_top = 0.28..0.54 m),
    training active torso lift and breakover clearance against belly-scraping:
    - +X side (ramp up ~24 deg -> ultra-short 0.28..0.42 m crest, H = 8..40 cm):
        odd difficulty rows (incl. L9 = 40 cm): sharp vertical cliff drop H -> 0;
        even difficulty rows (incl. L8 = 36.4 cm): symmetric steep downhill ramp (A-frame breakover ridge).
    - -X side (90-deg vertical curb climb up to 36 cm -> narrow 0.36..0.54 m tabletop):
        odd rows: steep downhill exit ramp;
        even rows: narrow freestanding vertical wall block (drop off back edge before rear wheels finish climbing!).
    All outer borders lie strictly at z = 0.0 with smooth lateral bevels and watertight hex prisms.
    """
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    h = _lerp(curb_height_range[0], curb_height_range[1], d)
    h_curb = min(0.36, 0.90 * h)
    row_idx = int(round(d * 9.0))
    pos_vertical_drop = (row_idx % 2) == 1  # L1, L3, L5, L7, L9 (40 cm) -> ramp + short crest + vertical drop!

    bottom_z = -float(base_thickness)
    cy = min(2.80, hy - 0.60)
    y_bevel = min(cy + 0.35, hy - 0.20)

    prisms: list[tuple[float, float, float, float, float, float, float, float]] = []

    def add_prism(x0: float, x1: float, y0: float, y1: float, z00: float, z10: float, z11: float, z01: float) -> None:
        if x1 - x0 > 1.0e-9 and y1 - y0 > 1.0e-9:
            prisms.append((x0 + hx, x1 + hx, y0 + hy, y1 + hy, z00, z10, z11, z01))

    # Flat side borders (|y| >= y_bevel) strictly at z = 0.0
    add_prism(-hx, hx, -hy, -y_bevel, 0.0, 0.0, 0.0, 0.0)
    add_prism(-hx, hx, y_bevel, hy, 0.0, 0.0, 0.0, 0.0)

    def add_band(x0: float, x1: float, zx0: float, zx1: float) -> None:
        add_prism(x0, x1, -cy, cy, zx0, zx1, zx1, zx0)
        add_prism(x0, x1, cy, y_bevel, zx0, zx1, 0.0, 0.0)
        add_prism(x0, x1, -y_bevel, -cy, 0.0, 0.0, zx1, zx0)

    # Central flat spawn pad [-1.05, +1.05] (2.10 m wide)
    pad = min(1.05, 0.30 * hx)
    add_band(-pad, pad, 0.0, 0.0)

    # +X obstacle: ~24 deg ramp -> ultra-short belly-scrape crest (0.42 -> 0.28 m) -> drop or symmetric down-ramp
    tan24 = math.tan(math.radians(24.0))
    l_ramp_pos = min(max(h / tan24, 0.42), 0.92)
    l_top_pos = _lerp(0.42, 0.28, d)
    xp0 = pad
    xp1 = min(xp0 + l_ramp_pos, hx - 1.50)
    xp2 = min(xp1 + l_top_pos, hx - 1.15)
    add_band(xp0, xp1, 0.0, h)
    add_band(xp1, xp2, h, h)
    if pos_vertical_drop:
        add_band(xp2, hx, 0.0, 0.0)
    else:
        xp3 = min(xp2 + l_ramp_pos, hx - 0.55)
        add_band(xp2, xp3, h, 0.0)
        add_band(xp3, hx, 0.0, 0.0)

    # -X obstacle: 90-deg vertical curb climb (up to 36 cm) -> narrow tabletop (0.54 -> 0.36 m) -> down-ramp or vertical drop
    l_top_neg = _lerp(0.54, 0.36, d)
    xn1 = -pad
    xn2 = max(xn1 - l_top_neg, -hx + 1.50)
    add_band(xn2, xn1, h_curb, h_curb)
    if pos_vertical_drop:
        l_ramp_neg = min(max(h_curb / tan24, 0.42), 0.85)
        xn3 = max(xn2 - l_ramp_neg, -hx + 0.55)
        add_band(xn3, xn2, 0.0, h_curb)
        add_band(-hx, xn3, 0.0, 0.0)
    else:
        add_band(-hx, xn2, 0.0, 0.0)

    mesh = build_hex_prisms_mesh(prisms, bottom_z=bottom_z)
    origin = np.array((hx, hy, 0.0), dtype=np.float64)
    return mesh, origin


def build_crossfall_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    angle_deg_range: tuple[float, float] = (2.0, 14.0),
    base_thickness: float = 0.10,
):
    """Build bidirectional steady lateral crossfall (2-14 deg) with flat spawn and zero borders."""
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    angle_rad = math.radians(_lerp(angle_deg_range[0], angle_deg_range[1], d))

    xs_c = np.array([-4.0, -3.8, -3.0, -2.1, -1.1, 0.0, 1.1, 2.1, 3.0, 3.8, 4.0], dtype=np.float64)
    ys_c = np.array([-4.0, -3.5, -1.2, 0.0, 1.2, 3.5, 4.0], dtype=np.float64)
    a_vals = np.array([0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    b_vals = np.array([0.0, 0.0, -1.2, 0.0, 1.2, 0.0, 0.0], dtype=np.float64)

    X, Y = np.meshgrid(xs_c + hx, ys_c + hy, indexing="ij")
    Z = np.outer(a_vals, b_vals) * math.tan(angle_rad)
    mesh = build_closed_surface_mesh(X, Y, Z, base_thickness=base_thickness)
    origin = np.array((hx, hy, 0.0), dtype=np.float64)
    return mesh, origin


def build_skew_threshold_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    height_range: tuple[float, float] = (0.025, 0.085),
    skew_deg_range: tuple[float, float] = (0.0, 24.0),
    base_thickness: float = 0.10,
):
    """Build four non-equidistant skewed trapezoidal speed-bump / cable-ramp bars."""
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    h = _lerp(height_range[0], height_range[1], d)
    tan_skew = math.tan(math.radians(_lerp(skew_deg_range[0], skew_deg_range[1], d)))

    ys_c = np.array([-4.0, -3.5, -2.5, -1.2, 1.2, 2.5, 3.5, 4.0], dtype=np.float64)
    y_fade = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    y_clip = np.clip(ys_c, -1.0, 1.0)
    ny = len(ys_c)

    # Bar centers & alternating skew signs (4 bars total: 2 on -x, 2 on +x).
    # 1.50 m pair spacing guarantees >= 0.23 m flat gap between opposite-skewed bars even at 24 deg.
    # Top width = 0.14 m (half 0.07), ramp width = 0.12 m each side (half base 0.19).
    bar_specs = [(-3.00, -1.0), (-1.50, 1.0), (1.50, 1.0), (3.00, -1.0)]
    nx = 2 + 4 * len(bar_specs) + 1  # left border + 4*4 bar nodes + center x=0 + right border
    X = np.empty((nx, ny), dtype=np.float64)
    Y = np.broadcast_to((ys_c + hy)[None, :], (nx, ny)).copy()
    Z = np.zeros((nx, ny), dtype=np.float64)

    X[0, :] = 0.0
    row = 1
    for idx, (cx0, sgn) in enumerate(bar_specs):
        if idx == 2:
            X[row, :] = hx
            Z[row, :] = 0.0
            row += 1
        cx = cx0 + sgn * y_clip * tan_skew + hx
        X[row + 0, :] = cx - 0.19
        X[row + 1, :] = cx - 0.07
        X[row + 2, :] = cx + 0.07
        X[row + 3, :] = cx + 0.19
        Z[row + 1, :] = h * y_fade
        Z[row + 2, :] = h * y_fade
        row += 4
    X[-1, :] = sx

    mesh = build_closed_surface_mesh(X, Y, Z, base_thickness=base_thickness)
    origin = np.array((hx, hy, 0.0), dtype=np.float64)
    return mesh, origin


def build_shallow_gutter_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    depth_range: tuple[float, float] = (0.02, 0.07),
    skew_deg_range: tuple[float, float] = (0.0, 20.0),
    base_thickness: float = 0.10,
):
    """Build two skewed flat-bottom trapezoidal drainage trenches safe for 10 cm wheels."""
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    depth = _lerp(depth_range[0], depth_range[1], d)
    top_half = _lerp(0.17, 0.26, d)
    bot_half = _lerp(0.07, 0.11, d)
    tan_skew = math.tan(math.radians(_lerp(skew_deg_range[0], skew_deg_range[1], d)))

    ys_c = np.array([-4.0, -3.4, -2.6, -1.2, 1.2, 2.6, 3.4, 4.0], dtype=np.float64)
    y_fade = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    y_clip = np.clip(ys_c, -1.0, 1.0)
    ny = len(ys_c)

    gutter_specs = [(-2.15, -1.0), (2.15, 1.0)]
    nx = 2 + 4 * len(gutter_specs) + 1
    X = np.empty((nx, ny), dtype=np.float64)
    Y = np.broadcast_to((ys_c + hy)[None, :], (nx, ny)).copy()
    Z = np.zeros((nx, ny), dtype=np.float64)

    X[0, :] = 0.0
    row = 1
    for idx, (cx0, sgn) in enumerate(gutter_specs):
        if idx == 1:
            X[row, :] = hx
            Z[row, :] = 0.0
            row += 1
        cx = cx0 + sgn * y_clip * tan_skew + hx
        X[row + 0, :] = cx - top_half
        X[row + 1, :] = cx - bot_half
        X[row + 2, :] = cx + bot_half
        X[row + 3, :] = cx + top_half
        Z[row + 1, :] = -depth * y_fade
        Z[row + 2, :] = -depth * y_fade
        row += 4
    X[-1, :] = sx

    mesh = build_closed_surface_mesh(X, Y, Z, base_thickness=base_thickness)
    origin = np.array((hx, hy, 0.0), dtype=np.float64)
    return mesh, origin


def build_offset_pavers_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    height_range: tuple[float, float] = (0.02, 0.09),
    mirror_y: bool = False,
    base_thickness: float = 0.10,
):
    """Build six staggered beveled raised pavers / manhole blocks targeting single-side calf clearance."""
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    h = _lerp(height_range[0], height_range[1], d)
    ym = -1.0 if mirror_y else 1.0

    # (cx, cy, top_half_x, top_half_y, bevel, height_scale)
    blocks = [
        (1.65,  0.38 * ym, 0.23, 0.16, 0.16, 1.00),
        (2.45, -0.38 * ym, 0.23, 0.16, 0.16, 0.85),
        (3.15,  0.42 * ym, 0.23, 0.16, 0.16, 1.00),
        (-1.65, -0.38 * ym, 0.23, 0.16, 0.16, 1.00),
        (-2.45,  0.38 * ym, 0.23, 0.16, 0.16, 0.85),
        (-3.15, -0.42 * ym, 0.23, 0.16, 0.16, 1.00),
    ]
    xs_list = [-hx, 0.0, hx]
    ys_list = [-hy, 0.0, hy]
    for cx, cy, thx, thy, bev, _ in blocks:
        xs_list.extend([cx - thx - bev, cx - thx, cx + thx, cx + thx + bev])
        ys_list.extend([cy - thy - bev, cy - thy, cy + thy, cy + thy + bev])

    def _dedup(vals):
        arr = np.sort(np.asarray(vals, dtype=np.float64))
        keep = [arr[0]]
        for v in arr[1:]:
            if v - keep[-1] > 1.0e-5:
                keep.append(v)
        return np.asarray(keep, dtype=np.float64)

    xs_c = _dedup(xs_list)
    ys_c = _dedup(ys_list)
    Xc, Yc = np.meshgrid(xs_c, ys_c, indexing="ij")
    Z = np.zeros_like(Xc)
    for cx, cy, thx, thy, bev, sc in blocks:
        dx = np.abs(Xc - cx)
        dy = np.abs(Yc - cy)
        px = np.clip(1.0 - np.maximum(dx - thx, 0.0) / bev, 0.0, 1.0)
        py = np.clip(1.0 - np.maximum(dy - thy, 0.0) / bev, 0.0, 1.0)
        Z = np.maximum(Z, np.minimum(px, py) * (h * sc))

    mesh = build_closed_surface_mesh(Xc + hx, Yc + hy, Z, base_thickness=base_thickness)
    origin = np.array((hx, hy, 0.0), dtype=np.float64)
    return mesh, origin


def build_moguls_wave_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    amp_range: tuple[float, float] = (0.025, 0.13),
    skew_deg_range: tuple[float, float] = (0.0, 25.0),
    nx: int = 29,
    ny: int = 25,
    base_thickness: float = 0.10,
):
    """Build upgraded wave terrain transitioning from skewed multi-freq waves to cross-axle moguls."""
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    amp = _lerp(amp_range[0], amp_range[1], d)
    skew_rad = math.radians(_lerp(skew_deg_range[0], skew_deg_range[1], d))

    xs_c = np.linspace(-hx, hx, int(nx), dtype=np.float64)
    ys_c = np.linspace(-hy, hy, int(ny), dtype=np.float64)
    Xc, Yc = np.meshgrid(xs_c, ys_c, indexing="ij")

    env_x = _smoothstep(0.70, 1.35, np.abs(Xc)) * (1.0 - _smoothstep(3.15, 3.85, np.abs(Xc)))
    env_y = 1.0 - _smoothstep(2.70, 3.75, np.abs(Yc))
    env = env_x * env_y

    # Skewed multi-frequency wave (dominant at low difficulty)
    u_skew = Xc * math.cos(skew_rad) + Yc * math.sin(skew_rad)
    z_wave = 0.72 * np.sin(u_skew * math.pi / 1.15) + 0.28 * np.sin(u_skew * math.pi / 0.62 + 0.5)
    # Cross-axle out-of-phase moguls (dominant at medium-high difficulty)
    z_mogul = np.sin((Xc - 1.0) * math.pi / 1.15) * np.sin(Yc * math.pi / 0.85)
    blend = float(np.clip((d - 0.15) / 0.55, 0.0, 1.0))

    Z = amp * env * ((1.0 - blend) * z_wave + blend * z_mogul)
    Z[0, :] = 0.0; Z[-1, :] = 0.0; Z[:, 0] = 0.0; Z[:, -1] = 0.0

    mesh = build_closed_surface_mesh(Xc + hx, Yc + hy, Z, base_thickness=base_thickness)
    origin = np.array((hx, hy, 0.0), dtype=np.float64)
    return mesh, origin


def build_rough_pyramid_slope_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    inverted: bool,
    slope_deg_range: tuple[float, float] = (0.0, 35.0),
    platform_width: float = 2.0,
    bump_range: tuple[float, float] = (0.012, 0.038),
    grid_n: int = 21,
    seed: int = 0,
    base_thickness: float = 0.10,
):
    """Build natural rough dirt/grass pyramid slope (0-35 deg + multi-freq surface bumps)."""
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    half_p = 0.5 * float(platform_width)
    run = hx - half_p
    if run <= 0.0:
        raise ValueError("platform must fit inside tile")

    slope = math.tan(math.radians(slope_deg_range[0])) + d * (
        math.tan(math.radians(slope_deg_range[1])) - math.tan(math.radians(slope_deg_range[0]))
    )
    z_center = (-1.0 if inverted else 1.0) * run * slope
    bump_amp = _lerp(bump_range[0], bump_range[1], d)

    xs_c = np.linspace(-hx, hx, int(grid_n), dtype=np.float64)
    ys_c = np.linspace(-hy, hy, int(grid_n), dtype=np.float64)
    Xc, Yc = np.meshgrid(xs_c, ys_c, indexing="ij")

    r_inf = np.maximum(np.abs(Xc), np.abs(Yc))
    frac = np.clip((hx - r_inf) / run, 0.0, 1.0)
    Z_base = z_center * frac

    # Fade surface undulations smoothly to 0 on center spawn pad and outer tile edges.
    bump_env = _smoothstep(half_p, half_p + 0.45, r_inf) * (1.0 - _smoothstep(hx - 0.55, hx - 0.10, r_inf))
    rng = np.random.default_rng(int(seed) + int(round(d * 1000)) * 31 + (17 if inverted else 3))
    phi1, phi2, phi3 = rng.uniform(0.0, 2.0 * math.pi, size=3)
    undul = (
        0.55 * np.sin(Xc * 2.7 + Yc * 1.9 + phi1)
        + 0.30 * np.cos(Xc * 4.3 - Yc * 3.5 + phi2)
        + 0.15 * rng.uniform(-1.0, 1.0, size=Xc.shape)
    )
    Z = Z_base + bump_amp * bump_env * undul
    Z[0, :] = 0.0; Z[-1, :] = 0.0; Z[:, 0] = 0.0; Z[:, -1] = 0.0

    mesh = build_closed_surface_mesh(Xc + hx, Yc + hy, Z, base_thickness=base_thickness)
    origin = np.array((hx, hy, z_center), dtype=np.float64)
    return mesh, origin


def build_bounded_boxes_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    grid_width: float = 0.45,
    platform_width: float = 2.0,
    max_adjacent_drop: float = 0.20,
    rng: np.random.Generator | None = None,
    base_thickness: float = 0.10,
):
    """Build gradual random-grid boxes with guaranteed 8-neighbor & border drop <= ``max_adjacent_drop``."""
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    gw = float(grid_width)
    half_p = 0.5 * float(platform_width)
    max_drop = float(max_adjacent_drop)
    if gw <= 0.0 or max_drop <= 0.0:
        raise ValueError("grid_width and max_adjacent_drop must be positive")

    nx = max(4, int(round(sx / gw)))
    ny = max(4, int(round(sy / gw)))
    x_edges = np.linspace(0.0, sx, nx + 1, dtype=np.float64)
    y_edges = np.linspace(0.0, sy, ny + 1, dtype=np.float64)
    x_mid = 0.5 * (x_edges[:-1] + x_edges[1:]) - hx
    y_mid = 0.5 * (y_edges[:-1] + y_edges[1:]) - hy

    gen = np.random.default_rng(42 + int(round(d * 1000))) if rng is None else rng
    amp = boxes_amplitude(d)
    H = gen.uniform(-amp, amp, size=(nx, ny))

    # Flat outer border ring and flat center spawn platform at z = 0.
    H[0, :] = 0.0; H[-1, :] = 0.0; H[:, 0] = 0.0; H[:, -1] = 0.0
    in_plat = (np.abs(x_mid)[:, None] <= half_p) & (np.abs(y_mid)[None, :] <= half_p)
    H[in_plat] = 0.0

    # Measure maximum 8-neighbor height difference (including platform & border edges).
    diffs = [
        np.max(np.abs(H[1:, :] - H[:-1, :])),
        np.max(np.abs(H[:, 1:] - H[:, :-1])),
        np.max(np.abs(H[1:, 1:] - H[:-1, :-1])),
        np.max(np.abs(H[1:, :-1] - H[:-1, 1:])),
    ]
    max_seen = float(max(diffs))
    if max_seen > max_drop:
        H *= max_drop / max_seen

    bottom_z = float(np.min(H)) - float(base_thickness)
    prisms: list[tuple[float, float, float, float, float, float, float, float]] = []
    for i in range(nx):
        x0, x1 = float(x_edges[i]), float(x_edges[i + 1])
        for j in range(ny):
            z = float(H[i, j])
            prisms.append((x0, x1, float(y_edges[j]), float(y_edges[j + 1]), z, z, z, z))

    mesh = build_hex_prisms_mesh(prisms, bottom_z=bottom_z)
    origin = np.array((hx, hy, 0.0), dtype=np.float64)
    return mesh, origin


def build_multiscale_rough_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    noise_range: tuple[float, float] = (0.02, 0.10),
    swell_range: tuple[float, float] = (0.015, 0.045),
    horizontal_scale: float = 0.10,
    vertical_step: float = 0.005,
    border_width: float = 0.25,
    rng: np.random.Generator | None = None,
    base_thickness: float = 0.10,
):
    """Build multi-scale gravel/grass rough terrain (low-freq soil swells + quantized gravel noise)."""
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    nx = int(round(sx / float(horizontal_scale))) + 1
    ny = int(round(sy / float(horizontal_scale))) + 1
    xs_c = np.linspace(-hx, hx, nx, dtype=np.float64)
    ys_c = np.linspace(-hy, hy, ny, dtype=np.float64)
    Xc, Yc = np.meshgrid(xs_c, ys_c, indexing="ij")

    gen = np.random.default_rng(1337 + int(round(d * 1000))) if rng is None else rng
    lo, hi = float(noise_range[0]), float(noise_range[1])
    step = float(vertical_step)
    hi_eff = lo + int((hi - lo) / step * d) * step
    n_steps = max(1, int(round((hi_eff - lo) / step)))
    hf_raw = lo + gen.integers(0, n_steps + 1, size=(nx, ny)) * step
    hf = hf_raw - 0.5 * (lo + hi_eff)

    swell_amp = _lerp(swell_range[0], swell_range[1], d)
    p1, p2 = gen.uniform(0.0, 2.0 * math.pi, size=2)
    lf = swell_amp * (
        0.65 * np.sin(Xc * 2.1 + Yc * 1.4 + p1) + 0.35 * np.cos(Xc * 1.3 - Yc * 2.4 + p2)
    )

    bw = float(border_width)
    edge_env = (
        _smoothstep(0.0, bw + 0.20, hx - np.abs(Xc))
        * _smoothstep(0.0, bw + 0.20, hy - np.abs(Yc))
    )
    # Keep tiny center spawn contact zone mildly damped so reset height stays predictable.
    spawn_env = 0.35 + 0.65 * _smoothstep(0.35, 0.90, np.hypot(Xc, Yc))
    Z = edge_env * spawn_env * (hf + lf)
    Z[0, :] = 0.0; Z[-1, :] = 0.0; Z[:, 0] = 0.0; Z[:, -1] = 0.0

    mesh = build_closed_surface_mesh(Xc + hx, Yc + hy, Z, base_thickness=base_thickness)
    origin = np.array((hx, hy, float(Z[nx // 2, ny // 2])), dtype=np.float64)
    return mesh, origin


def build_ramp_jump_drop_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    drop_height_range: tuple[float, float] = (0.15, 0.56),
    ramp_length: float = 2.00,
    crest_length: float = 0.30,
    drop_only: bool = False,
    base_thickness: float = 0.10,
):
    """Build watertight +X high-speed ramp launch / cliff drop-off tile for crest suppression & drop absorption.

    - ``drop_only=False`` (Launch Ramp + Crest + Vertical Drop):
        2.45 m flat acceleration pad -> 2.00 m uphill launch ramp (4.3 -> 15.6 deg) ->
        0.30 m short tabletop crest -> sharp 0.15..0.56 m drop -> 3.25 m flat landing runway.
    - ``drop_only=True`` (High-Plateau Cliff Drop):
        2.90 m elevated flat runway at z = H (0.15..0.56 m) -> sharp vertical cliff drop ->
        4.50 m flat landing runway.
    All outer borders lie strictly at z = 0.0 with sloped lateral bevels.
    """
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    h = _lerp(drop_height_range[0], drop_height_range[1], d)
    bottom_z = -float(base_thickness)
    cy = min(3.00, hy - 0.80)
    y_bevel = min(cy + 0.45, hy - 0.25)

    prisms: list[tuple[float, float, float, float, float, float, float, float]] = []

    def add_prism(x0: float, x1: float, y0: float, y1: float, z00: float, z10: float, z11: float, z01: float) -> None:
        if x1 - x0 > 1.0e-9 and y1 - y0 > 1.0e-9:
            prisms.append((x0 + hx, x1 + hx, y0 + hy, y1 + hy, z00, z10, z11, z01))

    # Flat side borders (|y| >= y_bevel) strictly at z = 0.0
    add_prism(-hx, hx, -hy, -y_bevel, 0.0, 0.0, 0.0, 0.0)
    add_prism(-hx, hx, y_bevel, hy, 0.0, 0.0, 0.0, 0.0)

    def add_band(x0: float, x1: float, zx0: float, zx1: float) -> None:
        # Center corridor [-cy, +cy] + smooth side bevels down to z = 0 at +-y_bevel.
        # Tuple order for build_hex_prisms_mesh is (z00, z10, z11, z01) = ((x0,y0), (x1,y0), (x1,y1), (x0,y1)).
        add_prism(x0, x1, -cy, cy, zx0, zx1, zx1, zx0)
        add_prism(x0, x1, cy, y_bevel, zx0, zx1, 0.0, 0.0)
        add_prism(x0, x1, -y_bevel, -cy, 0.0, 0.0, zx1, zx0)

    if not drop_only:
        x_ramp0 = -1.55
        x_ramp1 = min(x_ramp0 + float(ramp_length), 1.50)
        x_crest1 = min(x_ramp1 + float(crest_length), 2.00)
        add_band(-hx, x_ramp0, 0.0, 0.0)
        add_band(x_ramp0, x_ramp1, 0.0, h)
        add_band(x_ramp1, x_crest1, h, h)
        add_band(x_crest1, hx, 0.0, 0.0)
        # Spawn at x_center = -2.85 (origin_x = 1.15 m) -> 1.30 m flat run-up before ramp
        origin = np.array((1.15, hy, 0.0), dtype=np.float64)
    else:
        x_b0 = -hx + 0.20
        x_up1 = -hx + 0.60
        x_drop = -0.50
        add_band(-hx, x_b0, 0.0, 0.0)
        add_band(x_b0, x_up1, 0.0, h)
        add_band(x_up1, x_drop, h, h)
        add_band(x_drop, hx, 0.0, 0.0)
        # Spawn at x_center = -2.40 (origin_x = 1.60 m, z = h) -> 1.90 m elevated runway before drop
        origin = np.array((1.60, hy, h), dtype=np.float64)

    mesh = build_hex_prisms_mesh(prisms, bottom_z=bottom_z)
    return mesh, origin


def build_mountain_scree_slope_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    slope_deg_range: tuple[float, float] = (10.0, 32.0),
    scree_amp_range: tuple[float, float] = (0.02, 0.085),
    nx: int = 31,
    ny: int = 23,
    seed: int = 2026,
    base_thickness: float = 0.12,
):
    """Build ATEC-2026 style steep wet scree/cobble mountain slope (+X corridor, 10-32 deg).

    Flat spawn pad at depressed start ``z = -H``, smooth inclined scree slope climbing +X up to
    ``z = 0.0`` with multi-scale irregular cobbles/ruts, and smooth lateral cheeks keeping all
    four tile borders strictly flush at ``z = 0.0``.
    """
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    slope_deg = _lerp(slope_deg_range[0], slope_deg_range[1], d)
    scree_amp = _lerp(scree_amp_range[0], scree_amp_range[1], d)

    # Concentrate grid resolution strictly onto the inclined cobble lane ([-2.0, 2.4] x [-2.3, 2.3])
    # while keeping exact outer cheek/border vertices and identical triangle count.
    x_back, x_pad0, x_pad1, x_top = -3.50, -3.30, -2.00, 2.40
    if int(nx) >= 15 and int(ny) >= 11 and hx >= 3.6 and hy >= 3.6:
        n_ramp = int(nx) - 4  # [-hx, x_pad0, x_pad1..x_top, +hx]
        xs_c = np.concatenate([
            np.array([-hx, x_pad0], dtype=np.float64),
            np.linspace(x_pad1, x_top, n_ramp, dtype=np.float64),
            np.array([x_top + 0.35, hx], dtype=np.float64),
        ])
        n_lane_y = int(ny) - 4  # [-hy, -3.55, -2.30..+2.30, +3.55, +hy]
        ys_c = np.concatenate([
            np.array([-hy, -3.55], dtype=np.float64),
            np.linspace(-2.30, 2.30, n_lane_y, dtype=np.float64),
            np.array([3.55, hy], dtype=np.float64),
        ])
    else:
        xs_c = np.linspace(-hx, hx, int(nx), dtype=np.float64)
        ys_c = np.linspace(-hy, hy, int(ny), dtype=np.float64)
    Xc, Yc = np.meshgrid(xs_c, ys_c, indexing="ij")

    # Corridor layout along X:
    # [-4.0, -3.3] back transition from 0 -> -H, [-3.3, -2.0] flat spawn pad at -H,
    # [-2.0, +2.4] 4.4 m scree incline climbing from -H -> 0, [+2.4, +4.0] flat summit exit at 0.
    run = x_top - x_pad1
    total_h = run * math.tan(math.radians(slope_deg))

    # Longitudinal profile in [-total_h, 0]
    prof = np.zeros_like(Xc)
    back_mask = Xc < x_pad0
    prof[back_mask] = -total_h * _smoothstep(-hx, x_pad0, Xc[back_mask])
    pad_mask = (Xc >= x_pad0) & (Xc <= x_pad1)
    prof[pad_mask] = -total_h
    ramp_mask = (Xc > x_pad1) & (Xc < x_top)
    prof[ramp_mask] = -total_h * (1.0 - (Xc[ramp_mask] - x_pad1) / run)

    # Lateral corridor envelope: full depth in |y| <= 2.30, tapering smoothly to 0 at |y| >= 3.55.
    y_env = 1.0 - _smoothstep(2.30, 3.55, np.abs(Yc))
    Z_base = prof * y_env

    # Discrete proud ellipsoid cobbles on the hard inclined slab (matching ATEC-2026 scree_slope eval)
    # plus subtle loose gravel micro-roughness so wheels feel crisp bumps rather than smooth sine waves.
    rng = np.random.default_rng(int(seed) + int(round(d * 1000)) * 19)
    scree_env = _smoothstep(x_pad1 - 0.05, x_pad1 + 0.18, Xc) * (1.0 - _smoothstep(x_top - 0.18, x_top + 0.05, Xc)) * y_env
    cobble_h = np.zeros_like(Xc)
    n_cobbles = 28
    max_cob_z = max(0.025, 0.90 * scree_amp)
    for _ in range(n_cobbles):
        cx = float(rng.uniform(x_pad1 + 0.25, x_top - 0.25))
        cy = float(rng.uniform(-1.65, 1.65))
        rx = float(rng.uniform(0.16, 0.28))
        ry = float(rng.uniform(0.15, 0.27))
        rz = float(rng.uniform(0.55, 1.00)) * max_cob_z
        r2 = ((Xc - cx) / rx) ** 2 + ((Yc - cy) / ry) ** 2
        dome = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        cobble_h = np.maximum(cobble_h, rz * dome)
    gravel = 0.010 * d * rng.uniform(-1.0, 1.0, size=Xc.shape)
    Z = Z_base + scree_env * (cobble_h + gravel)
    Z[0, :] = 0.0; Z[-1, :] = 0.0; Z[:, 0] = 0.0; Z[:, -1] = 0.0

    mesh = build_closed_surface_mesh(Xc + hx, Yc + hy, Z, base_thickness=base_thickness)
    origin = np.array((0.5 * (x_pad0 + x_pad1) + hx, hy, -total_h), dtype=np.float64)
    return mesh, origin


def build_mountain_boulder_log_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    boulder_height_range: tuple[float, float] = (0.05, 0.17),
    log_height_range: tuple[float, float] = (0.07, 0.20),
    nx: int = 41,
    ny: int = 21,
    seed: int = 2027,
    base_thickness: float = 0.10,
):
    """Build ATEC-2026 style boulder scree field + two skewed fallen timber logs (+X corridor).

    Uses a curvilinear X(y) grid sheared parallel to both skewed round log axes so the 14-18 cm
    cylindrical logs render razor-crisp steep circular profiles with zero sawtooth stair-stepping
    inside the same triangle budget, plus guaranteed post-log boulder pincer clusters.
    """
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    h_boulder = _lerp(boulder_height_range[0], boulder_height_range[1], d)
    h_log = _lerp(log_height_range[0], log_height_range[1], d)

    # Two transverse fallen logs with opposite slight skew angles (+10 deg, -12 deg)
    # Radii match rigid 14 cm / 18 cm capsules closely (half_w = 0.080 / 0.100 m).
    log_specs = [
        (-0.85, math.tan(math.radians(10.0)), 0.080, 0.85 * h_log),
        (1.45, -math.tan(math.radians(12.0)), 0.100, 1.00 * h_log),
    ]
    ys_c = np.linspace(-hy, hy, int(ny), dtype=np.float64)
    if hx >= 2.2:
        # Curvilinear X(y) columns aligned exactly with both skewed log cylinders (42 cols -> <2,000 faces!).
        y_clip = np.clip(ys_c, -2.0, 2.0)
        x1_c = log_specs[0][0] + y_clip * log_specs[0][1]
        hw1 = log_specs[0][2]
        x2_c = log_specs[1][0] + y_clip * log_specs[1][1]
        hw2 = log_specs[1][2]
        prof_u = np.array([-1.0, -0.86, -0.55, 0.0, 0.55, 0.86, 1.0], dtype=np.float64)
        pre_u = np.array([0.0, 0.35, 0.58, 0.75, 0.88, 0.95], dtype=np.float64)
        mid_u = np.linspace(0.0, 1.0, 16, dtype=np.float64)[1:-1]  # 14 interior boulder-zone columns
        post_u = np.array([0.06, 0.14, 0.25, 0.38, 0.53, 0.69, 0.84, 1.0], dtype=np.float64)
        x_pre = -hx + pre_u[:, None] * ((x1_c - hw1) + hx)[None, :]
        x_log1 = x1_c[None, :] + prof_u[:, None] * hw1
        x_mid = (x1_c + hw1)[None, :] + mid_u[:, None] * ((x2_c - hw2) - (x1_c + hw1))[None, :]
        x_log2 = x2_c[None, :] + prof_u[:, None] * hw2
        x_post = (x2_c + hw2)[None, :] + post_u[:, None] * (hx - (x2_c + hw2))[None, :]
        Xc = np.concatenate([x_pre, x_log1, x_mid, x_log2, x_post], axis=0)
        Yc = np.broadcast_to(ys_c[None, :], Xc.shape).copy()
    else:
        xs_c = np.linspace(-hx, hx, int(nx), dtype=np.float64)
        Xc, Yc = np.meshgrid(xs_c, ys_c, indexing="ij")
    Z = np.zeros_like(Xc)

    y_fade = 1.0 - _smoothstep(2.40, 3.45, np.abs(Yc))

    for lx0, t_skew, half_w, lh in log_specs:
        dist = np.abs(Xc - (lx0 + np.clip(Yc, -2.0, 2.0) * t_skew))
        arch = np.sqrt(np.clip(1.0 - (dist / half_w) ** 2, 0.0, 1.0))
        Z = np.maximum(Z, lh * arch * y_fade)

    # Scattered mountain boulders & cobbles in [-1.9, +2.8] x [-2.3, +2.3]
    rng = np.random.default_rng(int(seed) + int(round(d * 1000)) * 29)
    n_boulders = 22
    for _ in range(n_boulders):
        bx = float(rng.uniform(-1.85, 2.75))
        by = float(rng.uniform(-2.10, 2.10))
        # Keep log crests clear while allowing realistic boulders right past each log's exit toe.
        c1 = log_specs[0][0] + max(-2.0, min(2.0, by)) * log_specs[0][1]
        c2 = log_specs[1][0] + max(-2.0, min(2.0, by)) * log_specs[1][1]
        if abs(bx - c1) < 0.26:
            bx = c1 + (0.34 if bx >= c1 else -0.34)
        elif abs(bx - c2) < 0.28:
            bx = c2 + (0.36 if bx >= c2 else -0.36)
        rx = float(rng.uniform(0.16, 0.30))
        ry = float(rng.uniform(0.16, 0.32))
        bh = float(rng.uniform(0.55, 1.00)) * h_boulder
        r2 = ((Xc - bx) / rx) ** 2 + ((Yc - by) / ry) ** 2
        dome = np.clip(1.0 - r2, 0.0, 1.0) ** 0.70
        Z = np.maximum(Z, bh * dome * y_fade)

    # 4 guaranteed post-log trap boulders (0.34-0.64 m past Log 1 & Log 2 inside |y|<=0.75 m)
    # matching real-world log+boulder pincer traps where front calves contact a boulder behind the log.
    for log_i in (0, 1):
        lx0, t_skew, _hw, _lh = log_specs[log_i]
        for slot in range(2):
            by = float(rng.uniform(-0.72, 0.72)) if slot == 0 else float(rng.uniform(-0.45, 0.45))
            c_log = lx0 + by * t_skew
            bx = c_log + float(rng.uniform(0.36, 0.62))
            rx = float(rng.uniform(0.18, 0.26))
            ry = float(rng.uniform(0.18, 0.28))
            bh = float(rng.uniform(0.70, 1.00)) * h_boulder
            r2 = ((Xc - bx) / rx) ** 2 + ((Yc - by) / ry) ** 2
            dome = np.clip(1.0 - r2, 0.0, 1.0) ** 0.70
            Z = np.maximum(Z, bh * dome * y_fade)

    # Mild soil micro-roughness in active obstacle zone
    active_env = _smoothstep(-2.10, -1.50, Xc) * (1.0 - _smoothstep(2.60, 3.20, Xc)) * y_fade
    Z = Z + 0.012 * d * active_env * (np.sin(Xc * 4.1 + Yc * 3.2) * np.cos(Xc * 2.5 - Yc * 4.8))
    Z[0, :] = 0.0; Z[-1, :] = 0.0; Z[:, 0] = 0.0; Z[:, -1] = 0.0

    mesh = build_closed_surface_mesh(Xc + hx, Yc + hy, Z, base_thickness=base_thickness)
    origin = np.array((hx - 2.85, hy, 0.0), dtype=np.float64)
    return mesh, origin


def build_mountain_platform_gap_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    platform_height_range: tuple[float, float] = (0.25, 0.70),
    gap_width_range: tuple[float, float] = (0.14, 0.38),
    gap_depth: float = 0.35,
    base_thickness: float = 0.12,
):
    """Build ATEC-2026 style grass-capped elevated stone platforms with chasm gaps and end drop.

    Sequence along +X: elevated spawn plateau (z = H) -> Gap 1 (width W, depth D) ->
    mid stone platform (z = H) -> Gap 2 (width W, depth D) -> takeoff platform (z = H) ->
    sharp vertical drop down to flat z = 0.0 landing zone. Outer borders stay flush at z = 0.0.
    """
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    h = _lerp(platform_height_range[0], platform_height_range[1], d)
    gw = _lerp(gap_width_range[0], gap_width_range[1], d)
    z_gap = max(0.0, h - float(gap_depth)) if h > float(gap_depth) else -0.25
    bottom_z = min(0.0, z_gap) - float(base_thickness)
    cy = 2.50
    y_bevel = 3.20

    prisms: list[tuple[float, float, float, float, float, float, float, float]] = []

    def add_prism(x0: float, x1: float, y0: float, y1: float, z00: float, z10: float, z11: float, z01: float) -> None:
        if x1 - x0 > 1.0e-9 and y1 - y0 > 1.0e-9:
            prisms.append((x0 + hx, x1 + hx, y0 + hy, y1 + hy, z00, z10, z11, z01))

    def add_band(x0: float, x1: float, zx0: float, zx1: float) -> None:
        add_prism(x0, x1, -cy, cy, zx0, zx1, zx1, zx0)
        add_prism(x0, x1, cy, y_bevel, zx0, zx1, 0.0, 0.0)
        add_prism(x0, x1, -y_bevel, -cy, 0.0, 0.0, zx1, zx0)

    # Outer flat borders along Y
    add_prism(-hx, hx, -hy, -y_bevel, 0.0, 0.0, 0.0, 0.0)
    add_prism(-hx, hx, y_bevel, hy, 0.0, 0.0, 0.0, 0.0)

    x_b0 = -hx + 0.20
    x_up = -hx + 0.55
    x_g1_0 = -0.70
    x_g1_1 = x_g1_0 + gw
    x_g2_0 = x_g1_1 + 1.15
    x_g2_1 = x_g2_0 + gw
    x_drop = min(x_g2_1 + 0.90, 2.25)

    add_band(-hx, x_b0, 0.0, 0.0)
    add_band(x_b0, x_up, 0.0, h)
    add_band(x_up, x_g1_0, h, h)
    add_band(x_g1_0, x_g1_1, z_gap, z_gap)
    add_band(x_g1_1, x_g2_0, h, h)
    add_band(x_g2_0, x_g2_1, z_gap, z_gap)
    add_band(x_g2_1, x_drop, h, h)
    add_band(x_drop, hx, 0.0, 0.0)

    mesh = build_hex_prisms_mesh(prisms, bottom_z=bottom_z)
    # Spawn at x_center = -2.80 (origin_x = 1.20 m): gives 2.10 m elevated acceleration runway before Gap 1!
    origin = np.array((1.20, hy, h), dtype=np.float64)
    return mesh, origin


def build_taishan_irregular_stairs_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    inverted: bool = True,
    step_height_range: tuple[float, float] = (0.09, 0.24),
    step_width_range: tuple[float, float] = (0.24, 0.48),
    cross_cant_deg_range: tuple[float, float] = (0.0, 3.5),
    max_stair_run: float = 4.60,
    rng: np.random.Generator | None = None,
    seed: int = 2028,
    base_thickness: float = 0.12,
):
    """Build 2026 Taishan ancient stone steps with irregular riser heights, tread depths & slight cross-cant.

    Every single step randomly varies both riser height (within +-30% around curriculum mean) and
    tread depth (``step_width_range``) plus gentle weathered cross-cant (``+-cross_cant_deg``),
    while terminating cleanly flush at ``z = 0.0`` on all four outer tile borders.
    """
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    gen = np.random.default_rng(int(seed) + int(round(d * 1000)) * 37) if rng is None else rng

    mean_h = _lerp(step_height_range[0], step_height_range[1], d)
    max_cant_rad = math.radians(_lerp(cross_cant_deg_range[0], cross_cant_deg_range[1], d))

    # Sample variable-width steps filling max_stair_run
    widths: list[float] = []
    acc_w = 0.0
    w_lo, w_hi = float(step_width_range[0]), float(step_width_range[1])
    while acc_w + w_lo <= float(max_stair_run) + 1.0e-9:
        rem = float(max_stair_run) - acc_w
        if rem <= w_hi:
            widths.append(rem)
            acc_w += rem
            break
        w_cur = float(gen.uniform(w_lo, min(w_hi, rem - w_lo)))
        widths.append(w_cur)
        acc_w += w_cur
    n_steps = len(widths)
    step_heights = np.clip(mean_h * gen.uniform(0.72, 1.28, size=n_steps), 0.06, 0.25)
    cants = gen.uniform(-max_cant_rad, max_cant_rad, size=n_steps)
    cants[-1] = 0.0  # final landing flush horizontal

    total_h = float(np.sum(step_heights))
    z_start = -total_h if inverted else total_h
    x_pad0 = -hx + 0.40
    x_pad1 = x_pad0 + 1.50
    x_end = x_pad1 + acc_w
    cy = 2.35
    y_outer = 3.55
    bottom_z = min(0.0, z_start) - float(base_thickness) - cy * math.tan(max_cant_rad) - 0.05

    prisms: list[tuple[float, float, float, float, float, float, float, float]] = []

    def add_prism(x0: float, x1: float, y0: float, y1: float, z00: float, z10: float, z11: float, z01: float) -> None:
        if x1 - x0 > 1.0e-9 and y1 - y0 > 1.0e-9:
            prisms.append((x0 + hx, x1 + hx, y0 + hy, y1 + hy, z00, z10, z11, z01))

    # Outer flat borders & exit landing at z = 0.0
    add_prism(-hx, hx, -hy, -y_outer, 0.0, 0.0, 0.0, 0.0)
    add_prism(-hx, hx, y_outer, hy, 0.0, 0.0, 0.0, 0.0)
    add_prism(x_end, hx, -y_outer, y_outer, 0.0, 0.0, 0.0, 0.0)

    # Back transition ramp & flat spawn pad
    add_prism(-hx, x_pad0, -cy, cy, 0.0, z_start, z_start, 0.0)
    add_prism(-hx, x_pad0, cy, y_outer, 0.0, z_start, 0.0, 0.0)
    add_prism(-hx, x_pad0, -y_outer, -cy, 0.0, 0.0, z_start, 0.0)
    add_prism(x_pad0, x_pad1, -cy, cy, z_start, z_start, z_start, z_start)
    add_prism(x_pad0, x_pad1, cy, y_outer, z_start, z_start, 0.0, 0.0)
    add_prism(x_pad0, x_pad1, -y_outer, -cy, 0.0, 0.0, z_start, z_start)

    # Irregular weathered stone steps
    cum_h = 0.0
    cur_x = x_pad1
    for k in range(n_steps):
        sx0 = cur_x
        sx1 = cur_x + widths[k]
        cur_x = sx1
        cum_h += float(step_heights[k])
        zk = 0.0 if k == n_steps - 1 else (z_start + cum_h if inverted else z_start - cum_h)
        dz_y = cy * math.tan(float(cants[k]))
        z_neg_y = zk - dz_y
        z_pos_y = zk + dz_y
        add_prism(sx0, sx1, -cy, cy, z_neg_y, z_neg_y, z_pos_y, z_pos_y)
        add_prism(sx0, sx1, cy, y_outer, z_pos_y, z_pos_y, 0.0, 0.0)
        add_prism(sx0, sx1, -y_outer, -cy, 0.0, 0.0, z_neg_y, z_neg_y)

    mesh = build_hex_prisms_mesh(prisms, bottom_z=bottom_z)
    origin = np.array((0.5 * (x_pad0 + x_pad1) + hx, hy, z_start), dtype=np.float64)
    return mesh, origin


def build_mountain_narrow_bridge_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    bridge_width_range: tuple[float, float] = (1.10, 0.64),
    chasm_depth_range: tuple[float, float] = (0.18, 0.45),
    bridge_length: float = 3.60,
    base_thickness: float = 0.12,
):
    """Build mountain narrow timber/stone bridge over a recessed chasm (+X corridor).

    Width narrows monotonically from ``1.10 m`` (L0) down to ``0.64 m`` (L9, just wider than
    Thunder V5's 53 cm wheel track) with flush ``z = 0.0`` start/exit banks and outer borders.
    """
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    half_bw = 0.5 * _lerp(bridge_width_range[0], bridge_width_range[1], d)
    depth = _lerp(chasm_depth_range[0], chasm_depth_range[1], d)
    bottom_z = -depth - float(base_thickness)

    x_b0 = -1.60
    x_b1 = min(x_b0 + float(bridge_length), 2.40)
    y_chasm = 2.60
    y_bevel = 3.30

    prisms: list[tuple[float, float, float, float, float, float, float, float]] = []

    def add_prism(x0: float, x1: float, y0: float, y1: float, z00: float, z10: float, z11: float, z01: float) -> None:
        if x1 - x0 > 1.0e-9 and y1 - y0 > 1.0e-9:
            prisms.append((x0 + hx, x1 + hx, y0 + hy, y1 + hy, z00, z10, z11, z01))

    # Flat entry/exit banks and outer Y borders at z = 0.0
    add_prism(-hx, x_b0, -hy, hy, 0.0, 0.0, 0.0, 0.0)
    add_prism(x_b1, hx, -hy, hy, 0.0, 0.0, 0.0, 0.0)
    add_prism(x_b0, x_b1, -hy, -y_bevel, 0.0, 0.0, 0.0, 0.0)
    add_prism(x_b0, x_b1, y_bevel, hy, 0.0, 0.0, 0.0, 0.0)

    # Narrow bridge deck at z = 0.0 flanked by depressed chasm troughs at z = -depth
    add_prism(x_b0, x_b1, -half_bw, half_bw, 0.0, 0.0, 0.0, 0.0)
    add_prism(x_b0, x_b1, half_bw, y_chasm, -depth, -depth, -depth, -depth)
    add_prism(x_b0, x_b1, -y_chasm, -half_bw, -depth, -depth, -depth, -depth)
    add_prism(x_b0, x_b1, y_chasm, y_bevel, -depth, -depth, 0.0, 0.0)
    add_prism(x_b0, x_b1, -y_bevel, -y_chasm, 0.0, 0.0, -depth, -depth)

    mesh = build_hex_prisms_mesh(prisms, bottom_z=bottom_z)
    origin = np.array((hx - 2.80, hy, 0.0), dtype=np.float64)
    return mesh, origin


def build_corridor_slope_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    inverted: bool = True,
    slope_deg_range: tuple[float, float] = (4.0, 42.0),
    ramp_run: float = 4.20,
    back_ramp_x: float = 0.45,
    pad_length_x: float = 1.50,
    corridor_half_y: float = 3.30,
    cheek_width_y: float = 0.55,
    base_thickness: float = 0.10,
):
    """Build a watertight one-way +X corridor slope (6.60 m wide) with flat entry/exit pads and flush z=0 borders."""
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    slope_deg = _lerp(slope_deg_range[0], slope_deg_range[1], d)
    run = float(ramp_run)
    x_pad0 = -hx + float(back_ramp_x)
    x_pad1 = x_pad0 + float(pad_length_x)
    x_end = x_pad1 + run
    cy = float(corridor_half_y)
    y_outer = cy + float(cheek_width_y)
    if x_end >= hx - 0.5 or y_outer >= hy - 0.1:
        raise ValueError(
            f"Corridor slope exceeds tile dimensions: x_end={x_end:.3f} vs hx={hx:.3f}, y_outer={y_outer:.3f} vs hy={hy:.3f}"
        )

    total_h = run * math.tan(math.radians(slope_deg))
    z_start = -total_h if inverted else total_h
    bottom_z = min(0.0, z_start) - float(base_thickness)
    prisms: list[tuple[float, float, float, float, float, float, float, float]] = []

    def add_prism(
        x0: float, x1: float, y0: float, y1: float,
        z00: float, z10: float, z11: float, z01: float,
    ) -> None:
        if x1 - x0 > 1.0e-9 and y1 - y0 > 1.0e-9:
            prisms.append((x0 + hx, x1 + hx, y0 + hy, y1 + hy, z00, z10, z11, z01))

    add_prism(-hx, hx, -hy, -y_outer, 0.0, 0.0, 0.0, 0.0)
    add_prism(-hx, hx, y_outer, hy, 0.0, 0.0, 0.0, 0.0)
    add_prism(x_end, hx, -y_outer, y_outer, 0.0, 0.0, 0.0, 0.0)

    add_prism(-hx, x_pad0, -cy, cy, 0.0, z_start, z_start, 0.0)
    add_prism(-hx, x_pad0, cy, y_outer, 0.0, z_start, 0.0, 0.0)
    add_prism(-hx, x_pad0, -y_outer, -cy, 0.0, 0.0, z_start, 0.0)

    add_prism(x_pad0, x_pad1, -cy, cy, z_start, z_start, z_start, z_start)
    add_prism(x_pad0, x_pad1, cy, y_outer, z_start, z_start, 0.0, 0.0)
    add_prism(x_pad0, x_pad1, -y_outer, -cy, 0.0, 0.0, z_start, z_start)

    add_prism(x_pad1, x_end, -cy, cy, z_start, 0.0, 0.0, z_start)
    add_prism(x_pad1, x_end, cy, y_outer, z_start, 0.0, 0.0, 0.0)
    add_prism(x_pad1, x_end, -y_outer, -cy, 0.0, 0.0, 0.0, z_start)

    mesh = build_hex_prisms_mesh(prisms, bottom_z=bottom_z)
    origin = np.array((0.5 * (x_pad0 + x_pad1) + hx, hy, z_start), dtype=np.float64)
    return mesh, origin
