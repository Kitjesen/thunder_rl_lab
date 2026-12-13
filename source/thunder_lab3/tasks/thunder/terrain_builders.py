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


def build_single_curb_step_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    curb_height_range: tuple[float, float] = (0.05, 0.22),
    base_thickness: float = 0.10,
):
    """Build isolated 90-deg sidewalk curb island (+x) and wide 2-step terrace (-x)."""
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    h = _lerp(curb_height_range[0], curb_height_range[1], d)
    h_mid = 0.55 * h
    bottom_z = -float(base_thickness)

    prisms: list[tuple[float, float, float, float, float, float, float, float]] = []

    def add_box(x0: float, x1: float, y0: float, y1: float, z: float) -> None:
        if x1 - x0 > 1.0e-9 and y1 - y0 > 1.0e-9:
            prisms.append((x0 + hx, x1 + hx, y0 + hy, y1 + hy, z, z, z, z))

    # Flat side borders (|y| >= 2.8)
    add_box(-hx, hx, -hy, -2.80, 0.0)
    add_box(-hx, hx, 2.80, hy, 0.0)
    # Central band y in [-2.8, 2.8] partitioned cleanly along x:
    # [-4.0, -3.3] flat, [-3.3, -2.35] upper terrace (h), [-2.35, -1.4] lower terrace (0.55h),
    # [-1.4, 1.4] flat spawn pad, [1.4, 3.1] isolated single curb island (h), [3.1, 4.0] flat exit.
    add_box(-hx, -3.30, -2.80, 2.80, 0.0)
    add_box(-3.30, -2.35, -2.80, 2.80, h)
    add_box(-2.35, -1.40, -2.80, 2.80, h_mid)
    add_box(-1.40, 1.40, -2.80, 2.80, 0.0)
    add_box(1.40, 3.10, -2.80, 2.80, h)
    add_box(3.10, hx, -2.80, 2.80, 0.0)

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
    height_range: tuple[float, float] = (0.025, 0.10),
    skew_deg_range: tuple[float, float] = (0.0, 25.0),
    base_thickness: float = 0.10,
):
    """Build skewed speed-bump / cable-ramp bars (+X) and 44 cm washboard resonance ripples (-X)."""
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    h = _lerp(height_range[0], height_range[1], d)
    h_wash = _lerp(0.015, 0.055, d)
    tan_skew = math.tan(math.radians(_lerp(skew_deg_range[0], skew_deg_range[1], d)))

    ys_c = np.array([-4.0, -3.5, -2.5, -1.2, 1.2, 2.5, 3.5, 4.0], dtype=np.float64)
    y_fade = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    y_clip = np.clip(ys_c, -0.85, 0.85)
    ny = len(ys_c)

    # -X corridor: 5 washboard resonance ridges (wavelength 0.44 m, mild 6 deg skew) from -3.32 to -1.56 m.
    wash_centers = (-3.32, -2.88, -2.44, -2.00, -1.56)
    tan_wash = math.tan(math.radians(_lerp(0.0, 6.0, d)))
    # +X corridor: 2 opposite-skewed trapezoidal speed-bump bars at +1.55 and +3.00 m.
    bar_specs = [(1.55, 1.0), (3.00, -1.0)]

    nx = 1 + 3 * len(wash_centers) + 1 + 4 * len(bar_specs) + 1
    X = np.empty((nx, ny), dtype=np.float64)
    Y = np.broadcast_to((ys_c + hy)[None, :], (nx, ny)).copy()
    Z = np.zeros((nx, ny), dtype=np.float64)

    X[0, :] = 0.0
    row = 1
    for cx0 in wash_centers:
        cx = cx0 + y_clip * tan_wash + hx
        X[row + 0, :] = cx - 0.14
        X[row + 1, :] = cx
        X[row + 2, :] = cx + 0.14
        Z[row + 1, :] = h_wash * y_fade
        row += 3
    X[row, :] = hx
    Z[row, :] = 0.0
    row += 1
    for cx0, sgn in bar_specs:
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
    height_range: tuple[float, float] = (0.03, 0.15),
    mirror_y: bool = False,
    base_thickness: float = 0.10,
):
    """Build sharp staggered alternating garden stepping stones (3-15 cm) along +-X with exact L/R mirroring."""
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    h = _lerp(height_range[0], height_range[1], d)
    bottom_z = -float(base_thickness)

    y_outer = 2.80
    x_pad = 1.15
    x_end = 3.65
    n_rows = 5
    dx = (x_end - x_pad) / float(n_rows)  # 0.50 m cadence matching 6/9 staggered garden pavers
    y_strips = (-y_outer, -1.60, -0.80, 0.0, 0.80, 1.60, y_outer)
    # Per-row (high_scale, low_scale) varying across steps like real garden stepping stones (8-15 cm @ L9)
    row_scales = (
        (0.75, 0.20),
        (0.95, 0.30),
        (1.00, 0.25),
        (0.90, 0.35),
        (0.85, 0.25),
    )

    prisms: list[tuple[float, float, float, float, float, float, float, float]] = []

    def add_box(x0: float, x1: float, y0: float, y1: float, z: float) -> None:
        if x1 - x0 > 1.0e-9 and y1 - y0 > 1.0e-9:
            prisms.append((x0 + hx, x1 + hx, y0 + hy, y1 + hy, z, z, z, z))

    # Flat z=0 perimeter borders and center spawn pad
    add_box(-hx, hx, -hy, -y_outer, 0.0)
    add_box(-hx, hx, y_outer, hy, 0.0)
    add_box(-hx, -x_end, -y_outer, y_outer, 0.0)
    add_box(x_end, hx, -y_outer, y_outer, 0.0)
    add_box(-x_pad, x_pad, -y_outer, y_outer, 0.0)

    phase = 1 if mirror_y else 0
    for row in range(n_rows):
        hi_s, lo_s = row_scales[row]
        px0 = x_pad + row * dx
        px1 = x_end if row == n_rows - 1 else (px0 + dx)
        nx1 = -x_pad - row * dx
        nx0 = -x_end if row == n_rows - 1 else (nx1 - dx)
        for col_idx in range(len(y_strips) - 1):
            y0, y1 = float(y_strips[col_idx]), float(y_strips[col_idx + 1])
            is_high_pos = ((row + col_idx + phase) % 2) == 1
            z_pos = h * (hi_s if is_high_pos else lo_s)
            # Opposite parity on -X guarantees exact L/R parity balance even within a single tile
            z_neg = h * (lo_s if is_high_pos else hi_s)
            add_box(px0, px1, y0, y1, z_pos)
            add_box(nx0, nx1, y0, y1, z_neg)

    mesh = build_hex_prisms_mesh(prisms, bottom_z=bottom_z)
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


def build_irregular_stairs_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    step_height_range: tuple[float, float] = (0.06, 0.23),
    rng: np.random.Generator | None = None,
    base_thickness: float = 0.10,
):
    """Build per-tile randomized variable-tread stairs with mid-landing along +-X (outer border flush at z=0).

    Each side draws 5 steps mixing narrow (26-34 cm), wheelbase-resonance (38-65 cm), and one wide
    landing tread (70-96 cm) plus +-12% per-step height variation summing to exactly 5 * h_nom.
    Forces true step-by-step tactile adaptation rather than fixed periodic stair memorization.
    """
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    h_nom = _lerp(step_height_range[0], step_height_range[1], d)
    gen = np.random.default_rng(2026 + int(round(d * 1000))) if rng is None else rng

    def _sample_side(target_run: float = 2.50):
        # 1 wide landing/pause tread + 2 mid-wide resonance treads + 2 standard treads, shuffled
        raw = np.array([
            float(gen.uniform(0.72, 0.96)),
            float(gen.uniform(0.42, 0.64)),
            float(gen.uniform(0.36, 0.56)),
            float(gen.uniform(0.26, 0.34)),
            float(gen.uniform(0.26, 0.34)),
        ], dtype=np.float64)
        raw = raw * (target_run / float(raw.sum()))
        gen.shuffle(raw)
        hm = gen.uniform(0.88, 1.12, size=5)
        hm = hm * (5.0 / float(hm.sum()))
        return tuple(float(v) for v in raw), tuple(float(v) for v in hm)

    pos_treads, pos_h_mult = _sample_side(2.50)
    neg_treads, neg_h_mult = _sample_side(2.50)
    z_center = -5.0 * h_nom
    bottom_z = z_center - float(base_thickness)

    cx = 1.00
    cy = 2.00
    y_outer = min(hy - 0.35, 3.20)
    x_end = cx + 2.50  # 3.50 m -> 0.50 m flat z=0 border

    prisms: list[tuple[float, float, float, float, float, float, float, float]] = []

    def add_prism(x0: float, x1: float, y0: float, y1: float, z00: float, z10: float, z11: float, z01: float) -> None:
        if x1 - x0 > 1.0e-9 and y1 - y0 > 1.0e-9:
            prisms.append((x0 + hx, x1 + hx, y0 + hy, y1 + hy, z00, z10, z11, z01))

    def add_box(x0: float, x1: float, y0: float, y1: float, z: float) -> None:
        add_prism(x0, x1, y0, y1, z, z, z, z)

    # Flat z=0 outer perimeter strips
    add_box(-hx, hx, -hy, -y_outer, 0.0)
    add_box(-hx, hx, y_outer, hy, 0.0)
    add_box(-hx, -x_end, -y_outer, y_outer, 0.0)
    add_box(x_end, hx, -y_outer, y_outer, 0.0)

    # Center spawn pad at z_center + sloped side cheeks
    add_box(-cx, cx, -cy, cy, z_center)
    add_prism(-cx, cx, -y_outer, -cy, 0.0, 0.0, z_center, z_center)
    add_prism(-cx, cx, cy, y_outer, z_center, z_center, 0.0, 0.0)

    # +X variable-tread staircase rising from z_center back to 0.0
    x_cur = cx
    z_cur = z_center
    for idx_s, (tw, hm) in enumerate(zip(pos_treads, pos_h_mult)):
        z_cur = 0.0 if idx_s == len(pos_treads) - 1 else min(0.0, z_cur + hm * h_nom)
        x_next = x_end if idx_s == len(pos_treads) - 1 else (x_cur + tw)
        add_box(x_cur, x_next, -cy, cy, z_cur)
        add_prism(x_cur, x_next, -y_outer, -cy, 0.0, 0.0, z_cur, z_cur)
        add_prism(x_cur, x_next, cy, y_outer, z_cur, z_cur, 0.0, 0.0)
        x_cur = x_next

    # -X variable-tread staircase rising from z_center back to 0.0
    x_cur = -cx
    z_cur = z_center
    for idx_s, (tw, hm) in enumerate(zip(neg_treads, neg_h_mult)):
        z_cur = 0.0 if idx_s == len(neg_treads) - 1 else min(0.0, z_cur + hm * h_nom)
        x_next = -x_end if idx_s == len(neg_treads) - 1 else (x_cur - tw)
        add_box(x_next, x_cur, -cy, cy, z_cur)
        add_prism(x_next, x_cur, -y_outer, -cy, 0.0, 0.0, z_cur, z_cur)
        add_prism(x_next, x_cur, cy, y_outer, z_cur, z_cur, 0.0, 0.0)
        x_cur = x_next

    mesh = build_hex_prisms_mesh(prisms, bottom_z=bottom_z)
    origin = np.array((hx, hy, z_center), dtype=np.float64)
    return mesh, origin


def build_slope_bridge_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    slope_deg_range: tuple[float, float] = (8.0, 30.0),
    crossfall_deg_range: tuple[float, float] = (0.0, 14.0),
    base_thickness: float = 0.10,
):
    """Build steep ramp -> crisp asymmetric +-14 deg crossfall seam (+X) and V-crest/V-valley (-X)."""
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    up_deg = _lerp(slope_deg_range[0], slope_deg_range[1], d)
    v_deg = _lerp(8.0, 28.0, d)
    cf_rad = math.radians(_lerp(crossfall_deg_range[0], crossfall_deg_range[1], d))

    # +X: flat launch [0, 0.70] -> extended 1.59 m steady-state steep ramp -> crisp 2 cm bank entry seam ->
    #     banked +-14 deg deck -> crisp 2 cm exit seam -> downhill [.., 3.94].
    # v0.7.13: extend uphill ramp from 1.23 m to 1.59 m ([0.70, 2.29]) while keeping exact 2 cm crest seam
    # [2.29, 2.31] / deck [2.31, 3.07] so the policy reaches steady-state climb speed & -17 deg pitch poise
    # BEFORE hitting the sharp crossfall crest (4/9 parity!).
    # Alternate bank sign deterministically across curriculum rows for 50/50 L/R mirror balance.
    # -X: flat launch [0, -1.00] -> sharp uphill to razor V-crest @ -1.85 -> downhill to V-valley @ -2.65 -> recovery to 0 @ -3.70.
    x_s0, x_d0, x_d1, x_s1 = (2.29, 2.31, 3.07, 3.09) if d >= 0.4 else (2.28, 2.35, 3.05, 3.12)
    z_peak = 1.59 * math.tan(math.radians(min(up_deg, 27.5)))
    z_vcrest = 0.85 * math.tan(math.radians(v_deg))
    z_vvalley = -0.35 * z_vcrest
    bank_sign = 1.0 if int(round(d * 9.0)) % 2 == 0 else -1.0
    xs_c = np.array(
        [-4.0, -3.70, -2.65, -1.85, -1.00, 0.0, 0.70, x_s0, x_d0, x_d1, x_s1, 3.94, 4.0],
        dtype=np.float64,
    )
    ys_c = np.array([-4.0, -3.40, -2.20, -1.05, 0.0, 1.05, 2.20, 3.40, 4.0], dtype=np.float64)
    z_prof = np.array([0.0, 0.0, z_vvalley, z_vcrest, 0.0, 0.0, 0.0, z_peak, z_peak, z_peak, z_peak, 0.0, 0.0], dtype=np.float64)
    cf_prof = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, bank_sign, bank_sign, 0.0, 0.0, 0.0], dtype=np.float64)
    y_env = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    y_bank = np.array([0.0, 0.0, -1.05, -1.05, 0.0, 1.05, 1.05, 0.0, 0.0], dtype=np.float64)

    X, Y = np.meshgrid(xs_c + hx, ys_c + hy, indexing="ij")
    Z = np.outer(z_prof, y_env) + np.outer(cf_prof, y_bank) * math.tan(cf_rad)
    Z[0, :] = 0.0; Z[-1, :] = 0.0; Z[:, 0] = 0.0; Z[:, -1] = 0.0

    mesh = build_closed_surface_mesh(X, Y, Z, base_thickness=base_thickness)
    origin = np.array((hx, hy, 0.0), dtype=np.float64)
    return mesh, origin


def build_deep_trench_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    width_range: tuple[float, float] = (0.06, 0.24),
    depth_range: tuple[float, float] = (0.06, 0.15),
    depth_m: float | None = None,
    base_thickness: float = 0.10,
):
    """Build vertical-walled urban drainage trenches spanning shallow 6 cm gutters to 24 cm deep gaps along +-X."""
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    gap_w = _lerp(width_range[0], width_range[1], d)
    half_g = 0.5 * gap_w
    eff_depth = float(depth_m) if depth_m is not None else _lerp(depth_range[0], depth_range[1], d)
    z_bot_trench = -eff_depth
    bottom_z = z_bot_trench - float(base_thickness)

    y_tr = 2.80
    # Four trench centers at x = -2.85, -1.65, +1.65, +2.85 (flat spawn in [-1.53, +1.53])
    x_splits = [
        (-hx, -2.85 - half_g, 0.0),
        (-2.85 - half_g, -2.85 + half_g, z_bot_trench),
        (-2.85 + half_g, -1.65 - half_g, 0.0),
        (-1.65 - half_g, -1.65 + half_g, z_bot_trench),
        (-1.65 + half_g, 1.65 - half_g, 0.0),
        (1.65 - half_g, 1.65 + half_g, z_bot_trench),
        (1.65 + half_g, 2.85 - half_g, 0.0),
        (2.85 - half_g, 2.85 + half_g, z_bot_trench),
        (2.85 + half_g, hx, 0.0),
    ]
    prisms: list[tuple[float, float, float, float, float, float, float, float]] = []

    def add_box(x0: float, x1: float, y0: float, y1: float, z: float) -> None:
        if x1 - x0 > 1.0e-9 and y1 - y0 > 1.0e-9:
            prisms.append((x0 + hx, x1 + hx, y0 + hy, y1 + hy, z, z, z, z))

    add_box(-hx, hx, -hy, -y_tr, 0.0)
    add_box(-hx, hx, y_tr, hy, 0.0)
    for x0, x1, z in x_splits:
        add_box(x0, x1, -y_tr, y_tr, z)

    mesh = build_hex_prisms_mesh(prisms, bottom_z=bottom_z)
    origin = np.array((hx, hy, 0.0), dtype=np.float64)
    return mesh, origin


def build_split_curb_rubble_mesh(
    size: tuple[float, float],
    difficulty: float,
    *,
    curb_height_range: tuple[float, float] = (0.05, 0.18),
    max_tilt_deg: float = 14.0,
    rng: np.random.Generator | None = None,
    base_thickness: float = 0.10,
):
    """Build half-on-curb split-level ledge (+X) and true 3D tilted faceted rock garden (-X)."""
    d = _clamp01(difficulty)
    sx, sy = float(size[0]), float(size[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    h = _lerp(curb_height_range[0], curb_height_range[1], d)
    max_slope = math.tan(math.radians(_lerp(2.0, float(max_tilt_deg), d)))
    gen = np.random.default_rng(7070 + int(round(d * 1000))) if rng is None else rng
    bottom_z = -float(base_thickness) - 0.06

    y_edge = 2.80
    prisms: list[tuple[float, float, float, float, float, float, float, float]] = []

    def add_prism(x0: float, x1: float, y0: float, y1: float, z00: float, z10: float, z11: float, z01: float) -> None:
        if x1 - x0 > 1.0e-9 and y1 - y0 > 1.0e-9:
            prisms.append((x0 + hx, x1 + hx, y0 + hy, y1 + hy, z00, z10, z11, z01))

    def add_box(x0: float, x1: float, y0: float, y1: float, z: float) -> None:
        add_prism(x0, x1, y0, y1, z, z, z, z)

    # Flat perimeter & center spawn pad x in [-1.15, +1.15]
    add_box(-hx, hx, -hy, -y_edge, 0.0)
    add_box(-hx, hx, y_edge, hy, 0.0)
    add_box(-hx, -3.55, -y_edge, y_edge, 0.0)
    add_box(3.55, hx, -y_edge, y_edge, 0.0)
    add_box(-1.15, 1.15, -y_edge, y_edge, 0.0)

    # +X corridor [1.15, 3.55]: alternate raised half-on-curb side 50/50 across curriculum rows for exact L/R balance
    if (int(round(d * 9.0)) % 2) == 0:
        add_box(1.15, 3.55, -y_edge, 0.0, h)
        add_box(1.15, 3.55, 0.0, y_edge, 0.0)
    else:
        add_box(1.15, 3.55, -y_edge, 0.0, 0.0)
        add_box(1.15, 3.55, 0.0, y_edge, h)

    # -X corridor [-3.55, -1.15]: full-width 5x6 3D tilted faceted stone rubble garden (inclined top facets!)
    rubble_x = np.linspace(-3.55, -1.15, 6)
    rubble_y = np.linspace(-y_edge, y_edge, 7)
    z_floor = bottom_z + 0.03
    for i in range(5):
        x0, x1 = float(rubble_x[i]), float(rubble_x[i + 1])
        dx = 0.5 * (x1 - x0)
        for j in range(6):
            y0, y1 = float(rubble_y[j]), float(rubble_y[j + 1])
            dy = 0.5 * (y1 - y0)
            zc = float(gen.uniform(0.0, 0.90)) * h
            sx_t = float(gen.uniform(-max_slope, max_slope))
            sy_t = float(gen.uniform(-max_slope, max_slope))
            z00 = max(z_floor, zc - sx_t * dx - sy_t * dy)
            z10 = max(z_floor, zc + sx_t * dx - sy_t * dy)
            z11 = max(z_floor, zc + sx_t * dx + sy_t * dy)
            z01 = max(z_floor, zc - sx_t * dx + sy_t * dy)
            add_prism(x0, x1, y0, y1, z00, z10, z11, z01)

    mesh = build_hex_prisms_mesh(prisms, bottom_z=bottom_z)
    origin = np.array((hx, hy, 0.0), dtype=np.float64)
    return mesh, origin
