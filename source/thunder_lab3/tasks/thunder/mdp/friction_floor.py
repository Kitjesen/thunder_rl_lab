"""Newton MJWarp terrain friction floor helper (pure Python/NumPy, testable without Isaac Lab)."""
from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import math
import os

import numpy as np
import torch

from thunder_lab3.tasks.thunder.config import (
    CERAMIC_TILE_FRICTION_PROB,
    CERAMIC_TILE_FRICTION_RANGE,
    DEFAULT_ROBOT_FRICTION,
    NORMAL_FLOOR_FRICTION_RANGE,
    PER_SHAPE_FRICTION_JITTER_RANGE,
    TERRAIN_BASE_FRICTION,
)

logger = logging.getLogger(__name__)
_BUILDER_TERRAIN_FRICTION_MARKER = "_thunder_terrain_friction_floor"


@dataclass(frozen=True)
class TerrainFrictionFloorReport:
    terrain_shapes: int
    robot_shapes: int
    original_terrain_mu_range: tuple[float, float]
    applied_terrain_mu: float
    applied_default_robot_mu: float
    already_applied: bool = False


def parse_eval_friction(env_var: str = "NEWPOSE_EVAL_FRICTION") -> float | None:
    """Parse optional playback friction override from environment variable."""
    raw = os.environ.get(env_var)
    if raw is None or not raw.strip():
        return None
    val = float(raw.strip())
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{env_var} must be finite and positive, got {raw!r}")
    return val


def apply_terrain_friction_floor(
    builder,
    *,
    terrain_mu: float = TERRAIN_BASE_FRICTION,
    default_robot_mu: float = DEFAULT_ROBOT_FRICTION,
    collide_flag: int | None = None,
) -> TerrainFrictionFloorReport:
    """Lower static terrain ``shape_material_mu`` so MJWarp ``max(mu_robot, mu_terrain)`` equals ``mu_robot``."""
    t_mu = float(terrain_mu)
    r_mu = float(default_robot_mu)
    if not math.isfinite(t_mu) or t_mu <= 0.0:
        raise ValueError(f"terrain_mu must be finite and positive, got {terrain_mu!r}")
    if not math.isfinite(r_mu) or r_mu <= 0.0:
        raise ValueError(f"default_robot_mu must be finite and positive, got {default_robot_mu!r}")

    signature = (t_mu, r_mu)
    previous = getattr(builder, _BUILDER_TERRAIN_FRICTION_MARKER, None)
    if previous is not None:
        if previous["signature"] != signature:
            raise RuntimeError("Terrain friction floor was already applied with a different configuration.")
        return replace(previous["report"], already_applied=True)

    if collide_flag is None:
        from newton import ShapeFlags

        c_flag = int(ShapeFlags.COLLIDE_SHAPES)
    else:
        c_flag = int(collide_flag)

    sf_arr = np.asarray(builder.shape_flags, dtype=np.int32)
    sb_arr = np.asarray(builder.shape_body, dtype=np.int32)
    colliding = np.flatnonzero((sf_arr & c_flag) != 0)
    orig_terrain_mus: list[float] = []
    terrain_count = 0
    robot_count = 0
    for idx_np in colliding:
        s_idx = int(idx_np)
        if int(sb_arr[s_idx]) < 0:
            orig_terrain_mus.append(float(builder.shape_material_mu[s_idx]))
            builder.shape_material_mu[s_idx] = t_mu
            terrain_count += 1
        else:
            builder.shape_material_mu[s_idx] = r_mu
            robot_count += 1

    orig_range = (min(orig_terrain_mus), max(orig_terrain_mus)) if orig_terrain_mus else (0.0, 0.0)
    report = TerrainFrictionFloorReport(
        terrain_shapes=terrain_count,
        robot_shapes=robot_count,
        original_terrain_mu_range=orig_range,
        applied_terrain_mu=t_mu,
        applied_default_robot_mu=r_mu,
    )
    setattr(builder, _BUILDER_TERRAIN_FRICTION_MARKER, {"signature": signature, "report": report})
    msg = (
        "Applied MJWarp terrain friction floor before finalize: "
        f"terrain_shapes={terrain_count} (orig_mu=[{orig_range[0]:.3f}, {orig_range[1]:.3f}] -> {t_mu:.3f}), "
        f"robot_shapes={robot_count} (default_mu={r_mu:.3f})"
    )
    logger.info(msg)
    print(f"[INFO] {msg}", flush=True)
    return report


def apply_robot_self_collision_margin(
    builder,
    *,
    robot_margin: float = 0.0,
    robot_gap: float | None = 0.005,
    collide_flag: int | None = None,
) -> tuple[int, int]:
    """Set exact CAD margin/gap on robot bodies (body>=0) while preserving terrain mesh margin (body<0).

    NewtonShapeCfg(margin=0.01) is required on static triangle-mesh terrain, but applying 0.01m to every
    robot link inflates pairwise self-collision boundaries by +2 cm (welding thighs into base_link even at POSE).
    Zeroing robot shape_margin keeps 1 cm robot-vs-terrain safety while making self-collision match CAD/MuJoCo.
    """
    r_margin = float(robot_margin)
    if not math.isfinite(r_margin) or r_margin < 0.0:
        raise ValueError(f"robot_margin must be finite and non-negative, got {robot_margin!r}")
    r_gap = None if robot_gap is None else float(robot_gap)
    if r_gap is not None and (not math.isfinite(r_gap) or r_gap < 0.0):
        raise ValueError(f"robot_gap must be finite and non-negative, got {robot_gap!r}")

    if collide_flag is None:
        from newton import ShapeFlags

        c_flag = int(ShapeFlags.COLLIDE_SHAPES)
    else:
        c_flag = int(collide_flag)

    sf_arr = np.asarray(builder.shape_flags, dtype=np.int32)
    sb_arr = np.asarray(builder.shape_body, dtype=np.int32)
    colliding = np.flatnonzero((sf_arr & c_flag) != 0)
    robot_count = 0
    terrain_count = 0
    orig_margins: list[float] = []
    for idx_np in colliding:
        s_idx = int(idx_np)
        if int(sb_arr[s_idx]) >= 0:
            orig_margins.append(float(builder.shape_margin[s_idx]))
            builder.shape_margin[s_idx] = r_margin
            if r_gap is not None:
                builder.shape_gap[s_idx] = r_gap
            robot_count += 1
        else:
            terrain_count += 1

    orig_hi = max(orig_margins) if orig_margins else 0.0
    msg = (
        f"Applied exact CAD self-collision margin before finalize: "
        f"robot_shapes={robot_count} (margin max {orig_hi:.4f} -> {r_margin:.4f}, gap={r_gap}), "
        f"terrain_shapes={terrain_count} unchanged"
    )
    logger.info(msg)
    print(f"[INFO] {msg}", flush=True)
    return robot_count, terrain_count


def sample_shared_floor_friction(
    num_envs: int,
    num_shapes: int,
    *,
    low_prob: float = CERAMIC_TILE_FRICTION_PROB,
    low_range: tuple[float, float] = CERAMIC_TILE_FRICTION_RANGE,
    high_range: tuple[float, float] = NORMAL_FLOOR_FRICTION_RANGE,
    shape_jitter: tuple[float, float] = PER_SHAPE_FRICTION_JITTER_RANGE,
    clamp_range: tuple[float, float] = (0.18, 1.80),
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample a shared per-env floor friction mixture (ceramic tile + normal grip) with small per-shape jitter."""
    n_env = int(num_envs)
    n_shp = int(num_shapes)
    if n_env < 0 or n_shp < 0:
        raise ValueError(f"num_envs and num_shapes must be non-negative, got {(n_env, n_shp)}")
    p_low = float(low_prob)
    if not (0.0 <= p_low <= 1.0):
        raise ValueError(f"low_prob must be in [0, 1], got {low_prob!r}")
    lo_a, lo_b = float(low_range[0]), float(low_range[1])
    hi_a, hi_b = float(high_range[0]), float(high_range[1])
    jit_a, jit_b = float(shape_jitter[0]), float(shape_jitter[1])
    c_lo, c_hi = float(clamp_range[0]), float(clamp_range[1])
    if lo_a > lo_b or hi_a > hi_b or jit_a > jit_b or c_lo > c_hi or lo_a <= 0.0 or jit_a <= 0.0:
        raise ValueError("Invalid friction or jitter bounds")
    if n_env == 0 or n_shp == 0:
        return torch.empty((n_env, n_shp), device=device, dtype=dtype)

    is_low = torch.rand((n_env, 1), device=device, dtype=dtype) < p_low
    low_mu = lo_a + (lo_b - lo_a) * torch.rand((n_env, 1), device=device, dtype=dtype)
    high_mu = hi_a + (hi_b - hi_a) * torch.rand((n_env, 1), device=device, dtype=dtype)
    base_mu = torch.where(is_low, low_mu, high_mu)
    jitter = jit_a + (jit_b - jit_a) * torch.rand((n_env, n_shp), device=device, dtype=dtype)
    return (base_mu * jitter).clamp(min=c_lo, max=c_hi)

