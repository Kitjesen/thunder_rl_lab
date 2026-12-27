"""Fresh-run Go2 randomization, adapted to Thunder's mixed actuator ownership."""

from dataclasses import dataclass, replace
import logging
import math
import re

import numpy as np
import torch
import warp as wp
from newton import GeoType, ModelBuilder, ModelFlags, ShapeFlags

from isaaclab.envs import mdp
from isaaclab.envs.mdp.events import _randomize_prop_by_op, _validate_randomization_params
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.physics import PhysicsManager
from isaaclab.utils.configclass import configclass
from go2_rl_lab.physics import (
    BodyComBucketRandomizationCfg,
    NewtonMJWarpResettableManager,
    RandomizedMJWarpSolverCfg,
)
from go2_rl_lab.tasks.mixed.mdp.events import randomize_action_joint_pos_offset

from ..config import (
    BACK_CARGO_BASE_INERTIA_JITTER_RANGE,
    BACK_CARGO_DECK_TOP_Z_M,
    BACK_CARGO_EMPTY_COM_X_RANGE_M,
    BACK_CARGO_EMPTY_COM_Y_RANGE_M,
    BACK_CARGO_EMPTY_COM_Z_RANGE_M,
    BACK_CARGO_EMPTY_MASS_RANGE_KG,
    BACK_CARGO_EMPTY_PROB,
    BACK_CARGO_HEAVY_BOX_H_RANGE_M,
    BACK_CARGO_HEAVY_BOX_L_RANGE_M,
    BACK_CARGO_HEAVY_BOX_W_RANGE_M,
    BACK_CARGO_HEAVY_MASS_RANGE_KG,
    BACK_CARGO_HEAVY_PROB,
    BACK_CARGO_HEAVY_X_OFFSET_RANGE_M,
    BACK_CARGO_HEAVY_Y_OFFSET_RANGE_M,
    BACK_CARGO_HEAVY_Z_FILL_OFFSET_RANGE_M,
    BACK_CARGO_MEDIUM_BOX_H_RANGE_M,
    BACK_CARGO_MEDIUM_BOX_L_RANGE_M,
    BACK_CARGO_MEDIUM_BOX_W_RANGE_M,
    BACK_CARGO_MEDIUM_MASS_RANGE_KG,
    BACK_CARGO_MEDIUM_PROB,
    BACK_CARGO_MEDIUM_X_OFFSET_RANGE_M,
    BACK_CARGO_MEDIUM_Y_OFFSET_RANGE_M,
    BACK_CARGO_SEED,
    CERAMIC_TILE_FRICTION_PROB,
    CERAMIC_TILE_FRICTION_RANGE,
    DEFAULT_ROBOT_FRICTION,
    FRICTION_RANGE,
    LEG_DAMPING_SCALE_RANGE,
    LEG_JOINT_FRICTION_RANGE_NM,
    LEG_STIFFNESS_SCALE_RANGE,
    MOTOR_STRENGTH_EFFORT_SCALE_RANGE,
    MOTOR_ZERO_OFFSET_RANGE_RAD,
    NORMAL_FLOOR_FRICTION_RANGE,
    OTHER_MASS_SCALE_RANGE,
    PER_SHAPE_FRICTION_JITTER_RANGE,
    PUSH_ANG_RANGE_RAD_S,
    PUSH_VEL_RANGE_MPS,
    SOLVER_NJMAX,
    SPLIT_FRICTION_HIGH_RANGE,
    SPLIT_FRICTION_LOW_RANGE,
    SLOPE_CONCRETE_FRICTION_MIN,
    SLOPE_CONCRETE_FRICTION_RANGE,
    SPLIT_FRICTION_PROB,
    STAIR_SHOVE_DOWN_PROB,
    STAIR_SHOVE_INTERVAL_S,
    STAIR_SHOVE_UP_PROB,
    STAIRS_UP_CERAMIC_FRICTION_PROB,
    TERRAIN_BASE_FRICTION,
    WHEEL_DAMPING_SCALE_RANGE,
    WHEEL_JOINT_FRICTION_RANGE_NM,
    WHEEL_RADIUS_MARGIN_COMPENSATION_M,
    sample_back_mounted_cargo_rigid_body,
    sample_ceramic_tile_floor_friction,
)
from .privileged import LEG_JOINTS, JOINTS

logger = logging.getLogger(__name__)
_BUILDER_WHEEL_MARKER = "_thunder_wheel_radius_margin_compensation"
_BUILDER_TERRAIN_FRICTION_MARKER = "_thunder_terrain_friction_floor"
_BUILDER_BACK_CARGO_MARKER = "_thunder_back_mounted_cargo_payload"


@configclass
class WheelRadiusMarginCompensationCfg:
    """Subtract Newton contact margin from wheel cylinder colliders before finalize.

    Keeps the shipped real-robot URDF (R = 0.100 m) and global triangle-mesh margin
    (0.010 m) unchanged while setting effective rolling radius R_eff = R_col + margin
    to exact 0.100 m (1:1 speed parity with MuJoCo and real hardware).
    """

    body_name_pattern: str = r"(?:^|/)(?:fr|fl|rr|rl)_foot_Link$"
    radius_offset_m: float = WHEEL_RADIUS_MARGIN_COMPENSATION_M
    expected_wheels_per_world: int = 4
    min_radius_m: float = 0.02


@dataclass(frozen=True)
class WheelRadiusCompensationReport:
    num_worlds: int
    compensated_shapes: int
    original_radius_range_m: tuple[float, float]
    compensated_radius_range_m: tuple[float, float]
    already_applied: bool = False


def apply_wheel_radius_margin_compensation(
    builder: ModelBuilder,
    cfg: WheelRadiusMarginCompensationCfg,
) -> WheelRadiusCompensationReport:
    """Reduce wheel collision-cylinder radii in ``builder`` by ``cfg.radius_offset_m``."""
    offset = float(cfg.radius_offset_m)
    min_radius = float(cfg.min_radius_m)
    expected = int(cfg.expected_wheels_per_world)
    if not math.isfinite(offset) or offset < 0.0:
        raise ValueError(f"Wheel radius offset must be finite and non-negative, got {offset!r}")
    if not math.isfinite(min_radius) or min_radius <= 0.0:
        raise ValueError(f"Minimum compensated wheel radius must be positive, got {min_radius!r}")
    if expected < 1:
        raise ValueError(f"expected_wheels_per_world must be positive, got {expected!r}")
    if builder.world_count < 1:
        raise ValueError("Cannot apply wheel radius compensation to a builder without Newton worlds.")

    signature = (cfg.body_name_pattern, offset, expected, min_radius)
    previous = getattr(builder, _BUILDER_WHEEL_MARKER, None)
    if previous is not None:
        if previous["signature"] != signature:
            raise RuntimeError("Wheel radius compensation was already applied with a different configuration.")
        return replace(previous["report"], already_applied=True)

    matcher = re.compile(cfg.body_name_pattern)
    matched_by_world: list[list[int]] = [[] for _ in range(builder.world_count)]
    body_world = builder.body_world
    body_label = builder.body_label
    n_bodies = len(body_world)
    n_worlds = builder.world_count

    # Vectorized C-level NumPy pre-filter skips ~88% non-cylinder/non-colliding shapes,
    # and suffix memoization cuts 65,536 regex matches down to ~17 unique link names.
    st_arr = np.asarray(builder.shape_type, dtype=np.int32)
    sf_arr = np.asarray(builder.shape_flags, dtype=np.int32)
    sb_arr = np.asarray(builder.shape_body, dtype=np.int32)
    cyl_mask = (st_arr == int(GeoType.CYLINDER)) & ((sf_arr & int(ShapeFlags.COLLIDE_SHAPES)) != 0) & (sb_arr >= 0) & (sb_arr < n_bodies)
    candidate_shapes = np.flatnonzero(cyl_mask)

    label_match_cache: dict[str, bool] = {}
    for shape_idx_np in candidate_shapes:
        shape_idx = int(shape_idx_np)
        b_idx = int(sb_arr[shape_idx])
        w_idx = int(body_world[b_idx])
        if not (0 <= w_idx < n_worlds):
            continue
        label = body_label[b_idx]
        if label is None:
            continue
        # Preserve exact full-string regex semantics; memoize by leaf name when pattern matches leaf.
        leaf = label.rsplit("/", 1)[-1]
        cached = label_match_cache.get(leaf)
        if cached is None:
            cached = matcher.search(label) is not None
            # Only cache by leaf if pattern agrees on bare leaf or slash-prefixed leaf.
            if (matcher.search("/" + leaf) is not None) == cached:
                label_match_cache[leaf] = cached
        if cached:
            matched_by_world[w_idx].append(shape_idx)

    invalid = {w: len(idxs) for w, idxs in enumerate(matched_by_world) if len(idxs) != expected}
    if invalid:
        sample = ", ".join(f"world {w}: {c} matches" for w, c in list(invalid.items())[:6])
        raise ValueError(
            f"Wheel pattern {cfg.body_name_pattern!r} must match exactly {expected} cylinder colliders "
            f"per Newton world; {sample}."
        )

    orig_radii: list[float] = []
    comp_radii: list[float] = []
    has_col_radius = hasattr(builder, "shape_collision_radius") and builder.shape_collision_radius is not None
    for shape_idxs in matched_by_world:
        for shape_idx in shape_idxs:
            scale = builder.shape_scale[shape_idx]
            orig_r = float(scale[0])
            half_h = float(scale[1])
            z_val = float(scale[2])
            new_r = orig_r - offset
            if not math.isfinite(new_r) or new_r < min_radius:
                raise ValueError(
                    f"Compensated wheel radius {new_r:.5f} m (from {orig_r:.5f} - {offset:.5f}) "
                    f"below minimum {min_radius:.5f} m at shape {shape_idx}."
                )
            if isinstance(scale, tuple):
                builder.shape_scale[shape_idx] = (new_r, half_h, z_val)
            else:
                builder.shape_scale[shape_idx] = wp.vec3(new_r, half_h, z_val)
            if has_col_radius and shape_idx < len(builder.shape_collision_radius):
                builder.shape_collision_radius[shape_idx] = new_r + half_h
            orig_radii.append(orig_r)
            comp_radii.append(new_r)

    report = WheelRadiusCompensationReport(
        num_worlds=builder.world_count,
        compensated_shapes=len(comp_radii),
        original_radius_range_m=(min(orig_radii), max(orig_radii)),
        compensated_radius_range_m=(min(comp_radii), max(comp_radii)),
    )
    setattr(builder, _BUILDER_WHEEL_MARKER, {"signature": signature, "report": report})
    msg = (
        "Applied Newton wheel collision-radius margin compensation before finalize: "
        f"worlds={report.num_worlds}, shapes={report.compensated_shapes}, "
        f"radius=[{report.original_radius_range_m[0]:.4f}, {report.original_radius_range_m[1]:.4f}] -> "
        f"[{report.compensated_radius_range_m[0]:.4f}, {report.compensated_radius_range_m[1]:.4f}] m "
        f"(offset={offset:.4f} m)"
    )
    logger.info(msg)
    print(f"[INFO] {msg}", flush=True)
    return report


@configclass
class TerrainFrictionFloorCfg:
    """Lower static terrain mu to ``terrain_mu`` so MJWarp ``max(mu_robot, mu_terrain)`` equals ``mu_robot``.

    Newton's MJWarp solver resolves equal-priority contact friction via ``wp.max(g1, g2)``.
    With a default terrain mu of 0.5-1.0, low-friction robot samples (0.20-0.45 ceramic tile)
    were completely masked out to >= 0.5-1.0. Setting static terrain shapes to 0.01 and robot
    defaults to ``default_robot_mu`` exposes true low-friction tile physics in training while
    preserving realistic dry-concrete grip in playback.
    """

    terrain_mu: float = TERRAIN_BASE_FRICTION
    default_robot_mu: float = DEFAULT_ROBOT_FRICTION


@dataclass(frozen=True)
class TerrainFrictionFloorReport:
    terrain_shapes: int
    robot_shapes: int
    original_terrain_mu_range: tuple[float, float]
    applied_terrain_mu: float
    applied_default_robot_mu: float
    already_applied: bool = False


def apply_terrain_friction_floor(
    builder: ModelBuilder,
    cfg: TerrainFrictionFloorCfg,
) -> TerrainFrictionFloorReport:
    """Set static terrain ``shape_material_mu`` low so per-env robot floor friction governs MJWarp contact."""
    terrain_mu = float(cfg.terrain_mu)
    robot_mu = float(cfg.default_robot_mu)
    if not math.isfinite(terrain_mu) or terrain_mu <= 0.0:
        raise ValueError(f"terrain_mu must be finite and positive, got {terrain_mu!r}")
    if not math.isfinite(robot_mu) or robot_mu <= 0.0:
        raise ValueError(f"default_robot_mu must be finite and positive, got {robot_mu!r}")

    signature = (terrain_mu, robot_mu)
    previous = getattr(builder, _BUILDER_TERRAIN_FRICTION_MARKER, None)
    if previous is not None:
        if previous["signature"] != signature:
            raise RuntimeError("Terrain friction floor was already applied with a different configuration.")
        return replace(previous["report"], already_applied=True)

    sf_arr = np.asarray(builder.shape_flags, dtype=np.int32)
    sb_arr = np.asarray(builder.shape_body, dtype=np.int32)
    colliding = np.flatnonzero((sf_arr & int(ShapeFlags.COLLIDE_SHAPES)) != 0)
    orig_terrain_mus: list[float] = []
    terrain_count = 0
    robot_count = 0
    for idx_np in colliding:
        s_idx = int(idx_np)
        if int(sb_arr[s_idx]) < 0:
            orig_terrain_mus.append(float(builder.shape_material_mu[s_idx]))
            builder.shape_material_mu[s_idx] = terrain_mu
            terrain_count += 1
        else:
            builder.shape_material_mu[s_idx] = robot_mu
            robot_count += 1

    orig_range = (min(orig_terrain_mus), max(orig_terrain_mus)) if orig_terrain_mus else (0.0, 0.0)
    report = TerrainFrictionFloorReport(
        terrain_shapes=terrain_count,
        robot_shapes=robot_count,
        original_terrain_mu_range=orig_range,
        applied_terrain_mu=terrain_mu,
        applied_default_robot_mu=robot_mu,
    )
    setattr(builder, _BUILDER_TERRAIN_FRICTION_MARKER, {"signature": signature, "report": report})
    msg = (
        "Applied MJWarp terrain friction floor before finalize: "
        f"terrain_shapes={terrain_count} (orig_mu=[{orig_range[0]:.3f}, {orig_range[1]:.3f}] -> {terrain_mu:.3f}), "
        f"robot_shapes={robot_count} (default_mu={robot_mu:.3f})"
    )
    logger.info(msg)
    print(f"[INFO] {msg}", flush=True)
    return report


@configclass
class BackMountedCargoPayloadCfg:
    """Physically-coupled 3-tier back-mounted cargo box DR applied before Newton finalize.

    Replaces decoupled mass + CoM + diagonal-inertia startup randomization with exact rigid-body
    parallel-axis (Steiner) fusion of the base chassis and a top-deck cargo box (15-20 kg real
    aluminum case + 2 kg headroom), preserving unloaded nominal behavior via a 40/20/40 mixture.
    """

    body_name_pattern: str = r"(?:^|/)Robot/Geometry/base_link$"
    empty_prob: float = BACK_CARGO_EMPTY_PROB
    medium_prob: float = BACK_CARGO_MEDIUM_PROB
    heavy_prob: float = BACK_CARGO_HEAVY_PROB
    empty_mass_range_kg: tuple[float, float] = BACK_CARGO_EMPTY_MASS_RANGE_KG
    empty_com_x_range_m: tuple[float, float] = BACK_CARGO_EMPTY_COM_X_RANGE_M
    empty_com_y_range_m: tuple[float, float] = BACK_CARGO_EMPTY_COM_Y_RANGE_M
    empty_com_z_range_m: tuple[float, float] = BACK_CARGO_EMPTY_COM_Z_RANGE_M
    medium_mass_range_kg: tuple[float, float] = BACK_CARGO_MEDIUM_MASS_RANGE_KG
    medium_box_l_range_m: tuple[float, float] = BACK_CARGO_MEDIUM_BOX_L_RANGE_M
    medium_box_w_range_m: tuple[float, float] = BACK_CARGO_MEDIUM_BOX_W_RANGE_M
    medium_box_h_range_m: tuple[float, float] = BACK_CARGO_MEDIUM_BOX_H_RANGE_M
    medium_x_offset_range_m: tuple[float, float] = BACK_CARGO_MEDIUM_X_OFFSET_RANGE_M
    medium_y_offset_range_m: tuple[float, float] = BACK_CARGO_MEDIUM_Y_OFFSET_RANGE_M
    heavy_mass_range_kg: tuple[float, float] = BACK_CARGO_HEAVY_MASS_RANGE_KG
    heavy_box_l_range_m: tuple[float, float] = BACK_CARGO_HEAVY_BOX_L_RANGE_M
    heavy_box_w_range_m: tuple[float, float] = BACK_CARGO_HEAVY_BOX_W_RANGE_M
    heavy_box_h_range_m: tuple[float, float] = BACK_CARGO_HEAVY_BOX_H_RANGE_M
    heavy_x_offset_range_m: tuple[float, float] = BACK_CARGO_HEAVY_X_OFFSET_RANGE_M
    heavy_y_offset_range_m: tuple[float, float] = BACK_CARGO_HEAVY_Y_OFFSET_RANGE_M
    heavy_z_fill_offset_range_m: tuple[float, float] = BACK_CARGO_HEAVY_Z_FILL_OFFSET_RANGE_M
    deck_top_z_m: float = BACK_CARGO_DECK_TOP_Z_M
    base_inertia_jitter_range: tuple[float, float] = BACK_CARGO_BASE_INERTIA_JITTER_RANGE
    seed: int = BACK_CARGO_SEED


@dataclass(frozen=True)
class BackMountedCargoPayloadReport:
    num_worlds: int
    tier_counts: tuple[int, int, int]
    mass_range_kg: tuple[float, float]
    payload_mass_range_kg: tuple[float, float]
    com_z_range_m: tuple[float, float]
    ixx_range_kg_m2: tuple[float, float]
    iyy_range_kg_m2: tuple[float, float]
    izz_range_kg_m2: tuple[float, float]
    already_applied: bool = False


def _mat33_to_np(val) -> np.ndarray:
    arr = np.asarray(val, dtype=np.float64)
    if arr.shape == (3, 3):
        return arr
    if arr.size == 9:
        return arr.reshape(3, 3)
    return np.array([[float(val[r, c]) for c in range(3)] for r in range(3)], dtype=np.float64)


def apply_back_mounted_cargo_payload(
    builder: ModelBuilder,
    cfg: BackMountedCargoPayloadCfg,
) -> BackMountedCargoPayloadReport:
    """Apply exact 3-tier coupled back-mounted cargo mass, CoM, and 3x3 Steiner inertia before finalize."""
    if builder.world_count < 1:
        raise ValueError("Cannot apply back-mounted cargo payload to a builder without Newton worlds.")

    signature = (
        cfg.body_name_pattern,
        float(cfg.empty_prob), float(cfg.medium_prob), float(cfg.heavy_prob),
        tuple(cfg.empty_mass_range_kg), tuple(cfg.medium_mass_range_kg), tuple(cfg.heavy_mass_range_kg),
        tuple(cfg.heavy_box_l_range_m), tuple(cfg.heavy_box_w_range_m), tuple(cfg.heavy_box_h_range_m),
        float(cfg.deck_top_z_m), tuple(cfg.base_inertia_jitter_range), int(cfg.seed),
    )
    previous = getattr(builder, _BUILDER_BACK_CARGO_MARKER, None)
    if previous is not None:
        if previous["signature"] != signature:
            raise RuntimeError("Back-mounted cargo payload was already applied with a different configuration.")
        return replace(previous["report"], already_applied=True)

    matcher = re.compile(cfg.body_name_pattern)
    n_worlds = int(builder.world_count)
    body_world = builder.body_world
    body_label = builder.body_label
    matched_by_world: list[list[int]] = [[] for _ in range(n_worlds)]
    for b_idx, (w_idx, label) in enumerate(zip(body_world, body_label)):
        if 0 <= int(w_idx) < n_worlds and label is not None and matcher.search(label) is not None:
            matched_by_world[int(w_idx)].append(b_idx)

    invalid = {w: len(ids) for w, ids in enumerate(matched_by_world) if len(ids) != 1}
    if invalid:
        sample = ", ".join(f"world {w}: {c} matches" for w, c in list(invalid.items())[:6])
        raise ValueError(
            f"Back-cargo pattern {cfg.body_name_pattern!r} must match exactly one body per Newton world; {sample}."
        )

    body_ids = [ids[0] for ids in matched_by_world]
    base_masses = np.array([float(builder.body_mass[bid]) for bid in body_ids], dtype=np.float64)
    base_coms = np.array([[float(builder.body_com[bid][a]) for a in range(3)] for bid in body_ids], dtype=np.float64)
    base_inertias = np.stack([_mat33_to_np(builder.body_inertia[bid]) for bid in body_ids], axis=0)

    res = sample_back_mounted_cargo_rigid_body(
        base_masses=base_masses,
        base_coms=base_coms,
        base_inertias=base_inertias,
        empty_prob=cfg.empty_prob,
        medium_prob=cfg.medium_prob,
        heavy_prob=cfg.heavy_prob,
        empty_mass_range_kg=cfg.empty_mass_range_kg,
        empty_com_x_range_m=cfg.empty_com_x_range_m,
        empty_com_y_range_m=cfg.empty_com_y_range_m,
        empty_com_z_range_m=cfg.empty_com_z_range_m,
        medium_mass_range_kg=cfg.medium_mass_range_kg,
        medium_box_l_range_m=cfg.medium_box_l_range_m,
        medium_box_w_range_m=cfg.medium_box_w_range_m,
        medium_box_h_range_m=cfg.medium_box_h_range_m,
        medium_x_offset_range_m=cfg.medium_x_offset_range_m,
        medium_y_offset_range_m=cfg.medium_y_offset_range_m,
        heavy_mass_range_kg=cfg.heavy_mass_range_kg,
        heavy_box_l_range_m=cfg.heavy_box_l_range_m,
        heavy_box_w_range_m=cfg.heavy_box_w_range_m,
        heavy_box_h_range_m=cfg.heavy_box_h_range_m,
        heavy_x_offset_range_m=cfg.heavy_x_offset_range_m,
        heavy_y_offset_range_m=cfg.heavy_y_offset_range_m,
        heavy_z_fill_offset_range_m=cfg.heavy_z_fill_offset_range_m,
        deck_top_z_m=cfg.deck_top_z_m,
        base_inertia_jitter_range=cfg.base_inertia_jitter_range,
        seed=cfg.seed,
    )

    has_inv_mass = hasattr(builder, "body_inv_mass") and builder.body_inv_mass is not None
    has_inv_inertia = hasattr(builder, "body_inv_inertia") and builder.body_inv_inertia is not None
    for w_idx, bid in enumerate(body_ids):
        m_new = float(res["new_masses"][w_idx])
        im_new = float(res["new_inv_masses"][w_idx])
        c_new = res["new_coms"][w_idx]
        I_new = res["new_inertias"][w_idx]
        I_inv = res["new_inv_inertias"][w_idx]

        builder.body_mass[bid] = m_new
        if has_inv_mass and bid < len(builder.body_inv_mass):
            builder.body_inv_mass[bid] = im_new

        orig_com = builder.body_com[bid]
        if isinstance(orig_com, tuple):
            builder.body_com[bid] = (float(c_new[0]), float(c_new[1]), float(c_new[2]))
        elif isinstance(orig_com, np.ndarray):
            builder.body_com[bid] = c_new.astype(orig_com.dtype, copy=True)
        else:
            builder.body_com[bid] = wp.vec3(float(c_new[0]), float(c_new[1]), float(c_new[2]))

        orig_I = builder.body_inertia[bid]
        if isinstance(orig_I, np.ndarray):
            builder.body_inertia[bid] = I_new.astype(orig_I.dtype, copy=True)
            if has_inv_inertia and bid < len(builder.body_inv_inertia):
                builder.body_inv_inertia[bid] = I_inv.astype(orig_I.dtype, copy=True)
        else:
            builder.body_inertia[bid] = wp.mat33(*I_new.ravel().tolist())
            if has_inv_inertia and bid < len(builder.body_inv_inertia):
                builder.body_inv_inertia[bid] = wp.mat33(*I_inv.ravel().tolist())

    tier_ids = res["tier_ids"]
    report = BackMountedCargoPayloadReport(
        num_worlds=n_worlds,
        tier_counts=(int((tier_ids == 0).sum()), int((tier_ids == 1).sum()), int((tier_ids == 2).sum())),
        mass_range_kg=(float(res["new_masses"].min()), float(res["new_masses"].max())),
        payload_mass_range_kg=(float(res["payload_masses"].min()), float(res["payload_masses"].max())),
        com_z_range_m=(float(res["new_coms"][:, 2].min()), float(res["new_coms"][:, 2].max())),
        ixx_range_kg_m2=(float(res["new_inertias"][:, 0, 0].min()), float(res["new_inertias"][:, 0, 0].max())),
        iyy_range_kg_m2=(float(res["new_inertias"][:, 1, 1].min()), float(res["new_inertias"][:, 1, 1].max())),
        izz_range_kg_m2=(float(res["new_inertias"][:, 2, 2].min()), float(res["new_inertias"][:, 2, 2].max())),
    )
    setattr(builder, _BUILDER_BACK_CARGO_MARKER, {"signature": signature, "report": report})
    msg = (
        "Applied 3-tier Steiner back-mounted cargo payload DR before finalize: "
        f"worlds={report.num_worlds} tiers(empty/med/heavy)={report.tier_counts}, "
        f"base_mass=[{report.mass_range_kg[0]:.2f}, {report.mass_range_kg[1]:.2f}] kg "
        f"(payload=[{report.payload_mass_range_kg[0]:+.2f}, {report.payload_mass_range_kg[1]:+.2f}] kg), "
        f"com_z=[{report.com_z_range_m[0]:.4f}, {report.com_z_range_m[1]:.4f}] m, "
        f"I_xx=[{report.ixx_range_kg_m2[0]:.3f}, {report.ixx_range_kg_m2[1]:.3f}] "
        f"I_yy=[{report.iyy_range_kg_m2[0]:.3f}, {report.iyy_range_kg_m2[1]:.3f}] "
        f"I_zz=[{report.izz_range_kg_m2[0]:.3f}, {report.izz_range_kg_m2[1]:.3f}] kg*m^2"
    )
    logger.info(msg)
    print(f"[INFO] {msg}", flush=True)
    return report


@configclass
class ThunderMJWarpSolverCfg(RandomizedMJWarpSolverCfg):
    """MuJoCo Warp solver cfg with coupled Steiner back-cargo DR, 1:1 wheel margin compensation, and terrain friction floor."""

    wheel_radius_compensation: WheelRadiusMarginCompensationCfg | None = None
    terrain_friction_floor: TerrainFrictionFloorCfg | None = None
    back_mounted_cargo: BackMountedCargoPayloadCfg | None = None


class NewtonThunderMJWarpManager(NewtonMJWarpResettableManager):
    """Newton/MJWarp manager applying coupled back-cargo DR, wheel margin compensation, and terrain friction floor.

    Class name intentionally starts with ``Newton`` for Isaac Lab backend dispatch.
    """

    @classmethod
    def _prepare_builder_for_finalize(cls, builder: ModelBuilder) -> None:
        super()._prepare_builder_for_finalize(builder)
        solver_cfg = PhysicsManager._cfg.solver_cfg
        cargo_cfg = getattr(solver_cfg, "back_mounted_cargo", None)
        if cargo_cfg is not None:
            apply_back_mounted_cargo_payload(builder, cargo_cfg)
        wheel_cfg = getattr(solver_cfg, "wheel_radius_compensation", None)
        if wheel_cfg is not None:
            apply_wheel_radius_margin_compensation(builder, wheel_cfg)
        fric_cfg = getattr(solver_cfg, "terrain_friction_floor", None)
        if fric_cfg is not None:
            apply_terrain_friction_floor(builder, fric_cfg)


class randomize_motor_strength(ManagerTermBase):
    """Randomize actuator torque/effort limits across explicit DCMotor and implicit actuators."""

    def __init__(self, cfg: EventTermCfg, env):
        super().__init__(cfg, env)
        self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self.asset = env.scene[self.asset_cfg.name]

        collection = self.asset.actuators
        group_joint_indices = getattr(collection, "_group_joint_indices", None)
        self._effort_actuators = dict(collection.items())
        self._group_joint_indices = {
            name: (group_joint_indices[name] if group_joint_indices is not None else actuator.joint_indices)
            for name, actuator in self._effort_actuators.items()
        }
        self.default_actuator_effort_limit: dict[str, torch.Tensor] = {}
        self.default_saturation_effort: dict[str, torch.Tensor] = {}
        self.default_actuator_velocity_limit: dict[str, torch.Tensor] = {}
        for name, actuator in self._effort_actuators.items():
            if hasattr(actuator, "actuator_effort_limit") and actuator.actuator_effort_limit is not None:
                self.default_actuator_effort_limit[name] = actuator.actuator_effort_limit.clone()
            if hasattr(actuator, "_saturation_effort") and actuator._saturation_effort is not None:
                self.default_saturation_effort[name] = actuator._saturation_effort.clone()
            if hasattr(actuator, "actuator_velocity_limit") and actuator.actuator_velocity_limit is not None:
                self.default_actuator_velocity_limit[name] = actuator.actuator_velocity_limit.clone()

        default_limits = getattr(self.asset.data, "default_joint_effort_limits", None)
        if default_limits is not None:
            self.default_joint_effort_limits = default_limits.torch.clone()
        elif hasattr(self.asset.data, "joint_effort_limits"):
            self.default_joint_effort_limits = self.asset.data.joint_effort_limits.torch.clone()
        else:
            self.default_joint_effort_limits = None

        _validate_randomization_params(cfg, "effort_distribution_params", allow_zero=False)

    def __call__(
        self,
        env,
        env_ids: torch.Tensor | slice | None,
        asset_cfg: SceneEntityCfg,
        effort_distribution_params: tuple[float, float],
        operation: str = "scale",
        distribution: str = "uniform",
    ):
        del env, asset_cfg
        if env_ids is None:
            env_ids = torch.arange(self.asset.num_instances, device=self.asset.device, dtype=torch.long)
        elif isinstance(env_ids, slice):
            env_ids = torch.arange(self.asset.num_instances, device=self.asset.device, dtype=torch.long)[env_ids]

        for actuator_name, actuator in self._effort_actuators.items():
            group_joint_indices = self._group_joint_indices[actuator_name]
            if isinstance(self.asset_cfg.joint_ids, slice):
                actuator_indices = slice(None)
                if isinstance(group_joint_indices, slice):
                    global_indices = slice(None)
                else:
                    global_indices = group_joint_indices.to(self.asset.device)
            elif isinstance(group_joint_indices, slice):
                global_indices = actuator_indices = self.asset_cfg.joint_ids
            else:
                actuator_indices = torch.nonzero(
                    torch.isin(group_joint_indices, self.asset_cfg.joint_ids)
                ).view(-1)
                if len(actuator_indices) == 0:
                    continue
                global_indices = group_joint_indices[actuator_indices]

            if isinstance(global_indices, slice):
                writer_joint_ids = torch.arange(self.asset.num_joints, device=self.asset.device, dtype=torch.long)
            else:
                writer_joint_ids = global_indices.to(device=self.asset.device, dtype=torch.long)

            is_implicit = getattr(actuator, "is_implicit_model", False)
            if is_implicit:
                if self.default_joint_effort_limits is None:
                    continue
                limits = _randomize_prop_by_op(
                    self.default_joint_effort_limits.clone(),
                    effort_distribution_params,
                    env_ids,
                    writer_joint_ids,
                    operation=operation,
                    distribution=distribution,
                )
                row_slice = slice(None) if isinstance(env_ids, slice) else env_ids[:, None]
                self.asset.write_joint_effort_limit_to_sim_index(
                    limits=limits[row_slice, writer_joint_ids].clamp(min=0.0),
                    joint_ids=writer_joint_ids,
                    env_ids=env_ids,
                )
            else:
                base_effort = self.default_actuator_effort_limit.get(actuator_name)
                if base_effort is None:
                    continue
                # Sample one coherent per-env/joint motor strength scale so torque limit, stall intercept,
                # and undervoltage back-EMF no-load velocity drop stay physically coupled.
                unit_scale = _randomize_prop_by_op(
                    torch.ones_like(base_effort),
                    effort_distribution_params,
                    env_ids,
                    actuator_indices,
                    operation=operation,
                    distribution=distribution,
                ).clamp(min=0.0)
                actuator.actuator_effort_limit[env_ids] = (base_effort[env_ids] * unit_scale[env_ids]).clamp(min=0.0)
                if actuator_name in self.default_actuator_velocity_limit:
                    base_vel = self.default_actuator_velocity_limit[actuator_name]
                    vel_scale = unit_scale[env_ids].clamp(0.75, 1.0)
                    actuator.actuator_velocity_limit[env_ids] = base_vel[env_ids] * vel_scale
                if actuator_name in self.default_saturation_effort:
                    base_sat = self.default_saturation_effort[actuator_name]
                    actuator._saturation_effort[env_ids] = (base_sat[env_ids] * unit_scale[env_ids]).clamp(min=1.0e-3)
                    if hasattr(actuator, "_vel_at_effort_lim") and hasattr(actuator, "actuator_velocity_limit"):
                        actuator._vel_at_effort_lim[env_ids] = actuator.actuator_velocity_limit[env_ids] * (
                            1.0 + actuator.actuator_effort_limit[env_ids] / actuator._saturation_effort[env_ids]
                        )


class randomize_joint_friction(ManagerTermBase):
    """Randomize Newton Coulomb dry joint friction (dof_frictionloss, Nm) without altering PD damping."""

    def __init__(self, cfg: EventTermCfg, env):
        super().__init__(cfg, env)
        self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self.asset = env.scene[self.asset_cfg.name]
        self.default_joint_friction_coeff = self.asset.data.joint_friction_coeff.torch.clone()
        _validate_randomization_params(cfg, "friction_distribution_params")

    def __call__(
        self,
        env,
        env_ids: torch.Tensor | slice | None,
        asset_cfg: SceneEntityCfg,
        friction_distribution_params: tuple[float, float],
        operation: str = "abs",
        distribution: str = "uniform",
    ):
        del env, asset_cfg
        if env_ids is None:
            env_ids = slice(None)
        joint_ids = self.asset_cfg.joint_ids
        if not isinstance(env_ids, slice) and not isinstance(joint_ids, slice):
            row_slice = env_ids[:, None]
        else:
            row_slice = env_ids
        friction_coeff = _randomize_prop_by_op(
            self.default_joint_friction_coeff.clone(),
            friction_distribution_params,
            env_ids,
            joint_ids,
            operation=operation,
            distribution=distribution,
        ).clamp(min=0.0)
        self.asset.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=friction_coeff[row_slice, joint_ids],
            joint_dynamic_friction_coeff=None,
            joint_viscous_friction_coeff=None,
            joint_ids=joint_ids,
            env_ids=env_ids,
        )


class randomize_floor_material(ManagerTermBase):
    """Per-env ceramic-tile + normal-grip floor friction randomization for Newton/MJWarp.

    Samples one shared floor regime per environment (``low_friction_prob`` on smooth ceramic tile
    ``low_friction_range``, remainder on ``high_friction_range``) with small per-shape jitter so
    all 4 wheels experience the same slippery tile surface simultaneously.
    """

    def __init__(self, cfg: EventTermCfg, env):
        super().__init__(cfg, env)
        self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self.asset = env.scene[self.asset_cfg.name]
        self._newton_manager = env.sim.physics_manager
        model = self._newton_manager.get_model()
        self._friction_binding = self.asset._root_view.get_attribute("shape_material_mu", model)[:, 0]
        self._restitution_binding = self.asset._root_view.get_attribute("shape_material_restitution", model)[:, 0]
        if self.asset_cfg.body_ids != slice(None) and hasattr(self.asset._root_view, "body_shapes"):
            body_shapes = self.asset._root_view.body_shapes
            backend_body_ids = self.asset.map_body_ids_to_backend(self.asset_cfg.body_ids)
            shape_indices_list = [shape_id for body_id in backend_body_ids for shape_id in body_shapes[body_id]]
            self._shape_indices = torch.tensor(shape_indices_list, dtype=torch.long)
        else:
            n_shapes = int(self._friction_binding.shape[1])
            self._shape_indices = torch.arange(n_shapes, dtype=torch.long)

        # Build left/right leg shape masks for L/R asymmetric split-mu randomization when body metadata is available.
        self._left_shape_mask: torch.Tensor | None = None
        self._right_shape_mask: torch.Tensor | None = None
        body_names = getattr(self.asset, "body_names", None)
        body_shapes = getattr(self.asset._root_view, "body_shapes", None)
        if body_names is not None and body_shapes is not None and hasattr(self.asset, "map_body_ids_to_backend"):
            left_set: set[int] = set()
            right_set: set[int] = set()
            all_b_ids = list(range(len(body_names)))
            backend_all = self.asset.map_body_ids_to_backend(all_b_ids)
            for b_name, backend_bid in zip(body_names, backend_all):
                if b_name.startswith(("fl_", "rl_")):
                    left_set.update(int(s) for s in body_shapes[backend_bid])
                elif b_name.startswith(("fr_", "rr_")):
                    right_set.update(int(s) for s in body_shapes[backend_bid])
            if left_set and right_set:
                idx_list = [int(s) for s in self._shape_indices.tolist()]
                self._left_shape_mask = torch.tensor([s in left_set for s in idx_list], dtype=torch.bool)
                self._right_shape_mask = torch.tensor([s in right_set for s in idx_list], dtype=torch.bool)

    def __call__(
        self,
        env,
        env_ids: torch.Tensor | slice | None,
        asset_cfg: SceneEntityCfg,
        low_friction_range: tuple[float, float] = CERAMIC_TILE_FRICTION_RANGE,
        high_friction_range: tuple[float, float] = NORMAL_FLOOR_FRICTION_RANGE,
        low_friction_prob: float = CERAMIC_TILE_FRICTION_PROB,
        stairs_up_low_friction_prob: float | None = None,
        split_friction_prob: float = 0.0,
        split_low_range: tuple[float, float] = SPLIT_FRICTION_LOW_RANGE,
        split_high_range: tuple[float, float] = SPLIT_FRICTION_HIGH_RANGE,
        shape_jitter_range: tuple[float, float] = PER_SHAPE_FRICTION_JITTER_RANGE,
        restitution_range: tuple[float, float] = (0.0, 0.5),
        clamp_range: tuple[float, float] = (0.18, 1.80),
    ):
        del asset_cfg
        device = env.device
        if env_ids is None:
            env_ids = slice(None)
        env_rows = env_ids if isinstance(env_ids, slice) else env_ids[:, None]
        num_envs = len(range(env.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        if num_envs == 0:
            return
        shape_idx = self._shape_indices.to(device)
        num_shapes = len(shape_idx)
        friction_view = (
            self._friction_binding
            if isinstance(self._friction_binding, torch.Tensor)
            else wp.to_torch(self._friction_binding)
        )
        restitution_view = (
            self._restitution_binding
            if isinstance(self._restitution_binding, torch.Tensor)
            else wp.to_torch(self._restitution_binding)
        )
        low_prob_per_env: torch.Tensor | None = None
        if stairs_up_low_friction_prob is not None and float(stairs_up_low_friction_prob) != float(low_friction_prob):
            try:
                from go2_rl_lab.utils.terrains import get_assigned_terrain_masks
                from .terms import STAIRS_UP_TERRAINS
                masks = get_assigned_terrain_masks(env)
                if masks:
                    sample_m = next(iter(masks.values()))
                    on_up_all = torch.zeros_like(sample_m, dtype=torch.bool)
                    for tname in STAIRS_UP_TERRAINS:
                        tm = masks.get(tname)
                        if tm is not None:
                            on_up_all = on_up_all | tm.to(device=on_up_all.device, dtype=torch.bool)
                    on_up = on_up_all[env_ids] if not isinstance(env_ids, slice) else on_up_all[env_ids]
                    low_prob_per_env = torch.where(
                        on_up.to(device=device),
                        torch.full((num_envs,), float(stairs_up_low_friction_prob), device=device, dtype=friction_view.dtype),
                        torch.full((num_envs,), float(low_friction_prob), device=device, dtype=friction_view.dtype),
                    )
                    print(
                        f"NEWPOSE_FLOOR_MATERIAL_DR stairs_up_envs={int(on_up.sum().item())}/{num_envs} "
                        f"p_low_up={float(stairs_up_low_friction_prob):.2f} "
                        f"p_low_base={float(low_friction_prob):.2f} p_split={float(split_friction_prob):.2f}",
                        flush=True,
                    )
            except Exception as exc:
                print(f"NEWPOSE_FLOOR_MATERIAL_DR fallback=uniform err={exc!r}", flush=True)
                low_prob_per_env = None
        friction_samples = sample_ceramic_tile_floor_friction(
            num_envs=num_envs,
            num_shapes=num_shapes,
            low_prob=low_friction_prob,
            low_range=low_friction_range,
            high_range=high_friction_range,
            shape_jitter=shape_jitter_range,
            clamp_range=clamp_range,
            split_prob=split_friction_prob,
            left_shape_mask=self._left_shape_mask,
            right_shape_mask=self._right_shape_mask,
            split_low_range=split_low_range,
            split_high_range=split_high_range,
            low_prob_per_env=low_prob_per_env,
            device=device,
            dtype=friction_view.dtype,
        )
        # v0.0.19d: Match real MuJoCo 0.85 boundary (clamp_min=0.85 > tan(40)=0.839) strictly on SLOPE_TERRAINS.
        try:
            from go2_rl_lab.utils.terrains import get_assigned_terrain_masks
            from .terms import SLOPE_TERRAINS
            smasks = get_assigned_terrain_masks(env)
            if smasks:
                s0 = next(iter(smasks.values()))
                on_slp_all = torch.zeros_like(s0, dtype=torch.bool)
                for tn in SLOPE_TERRAINS:
                    tm = smasks.get(tn)
                    if tm is not None:
                        on_slp_all = on_slp_all | tm.to(device=on_slp_all.device, dtype=torch.bool)
                on_slp = on_slp_all[env_ids].to(device=device)
                if bool(on_slp.any()):
                    sl_lo, sl_hi = float(SLOPE_CONCRETE_FRICTION_RANGE[0]), float(SLOPE_CONCRETE_FRICTION_RANGE[1])
                    jit_lo, jit_hi = float(shape_jitter_range[0]), float(shape_jitter_range[1])
                    c_lo, c_hi = float(clamp_range[0]), float(clamp_range[1])
                    slp_base = sl_lo + (sl_hi - sl_lo) * torch.rand((num_envs, 1), device=device, dtype=friction_view.dtype)
                    slp_jit = jit_lo + (jit_hi - jit_lo) * torch.rand((num_envs, num_shapes), device=device, dtype=friction_view.dtype)
                    slp_mu = (slp_base * slp_jit).clamp(min=max(c_lo, float(SLOPE_CONCRETE_FRICTION_MIN)), max=c_hi)
                    friction_samples = torch.where(on_slp.unsqueeze(1), slp_mu, friction_samples)
                    if num_envs >= 64:
                        print(
                            f"NEWPOSE_SLOPE_CONCRETE_FRICTION slope_envs={int(on_slp.sum().item())}/{num_envs} "
                            f"range=({sl_lo:.2f}, {sl_hi:.2f}) floor={float(SLOPE_CONCRETE_FRICTION_MIN):.2f}",
                            flush=True,
                        )
        except Exception as exc:
            print(f"NEWPOSE_SLOPE_CONCRETE_FRICTION skip err={exc!r}", flush=True)
        r_lo, r_hi = float(restitution_range[0]), float(restitution_range[1])
        restitution_samples = r_lo + (r_hi - r_lo) * torch.rand(
            (num_envs, num_shapes), device=device, dtype=restitution_view.dtype
        )
        friction_view[env_rows, shape_idx] = friction_samples
        restitution_view[env_rows, shape_idx] = restitution_samples
        min_mu_buf = getattr(env, "_thunder_env_min_mu", None)
        if min_mu_buf is None or min_mu_buf.shape[0] != env.num_envs or min_mu_buf.device != device:
            min_mu_buf = torch.full(
                (env.num_envs,), float(DEFAULT_ROBOT_FRICTION), device=device, dtype=friction_samples.dtype
            )
            env._thunder_env_min_mu = min_mu_buf
        min_mu_buf[env_ids] = friction_samples.amin(dim=1)
        try:
            env._thunder_floor_material_term = self
        except Exception:
            pass
        self._newton_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


def push_stair_shove(
    env,
    env_ids: torch.Tensor | slice | None,
    down_prob: float = STAIR_SHOVE_DOWN_PROB,
    up_prob: float = STAIR_SHOVE_UP_PROB,
    min_episode_steps: int = 80,
    sustained_down_prob: float = 0.65,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Apply heading-aligned external stair shoves (downhill nose-dive shove, uphill riser-snag & lateral shove).

    Directly trains recovery from strong external disturbances on stairs (C8_02 200 N downhill forward +
    nose-down shove, C8_04 22 cm uphill riser-snag kick, and C8_01 220 N lateral shove) without disturbing
    flat, slope, or early spawn-settle steps (``episode_length_buf < min_episode_steps``).
    """
    from isaaclab.utils.math import euler_xyz_from_quat
    from .terms import STAIRS_DOWN_TERRAINS, STAIRS_UP_TERRAINS, _terrain_type_mask

    asset = env.scene[asset_cfg.name]
    device = asset.device
    if env_ids is None:
        ids = torch.arange(env.num_envs, device=device, dtype=torch.long)
    elif isinstance(env_ids, slice):
        ids = torch.arange(env.num_envs, device=device, dtype=torch.long)[env_ids]
    else:
        ids = torch.as_tensor(env_ids, device=device, dtype=torch.long)
    if len(ids) == 0:
        return

    on_down = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)[ids]
    on_up = _terrain_type_mask(env, STAIRS_UP_TERRAINS)[ids] & (~on_down)
    ep_len = getattr(env, "episode_length_buf", None)
    if ep_len is not None and int(min_episode_steps) > 0:
        mature = ep_len[ids] >= int(min_episode_steps)
        on_down = on_down & mature
        on_up = on_up & mature

    down_hit = on_down & (torch.rand(len(ids), device=device) < float(down_prob))
    up_hit = on_up & (torch.rand(len(ids), device=device) < float(up_prob))
    hit_mask = down_hit | up_hit
    if not bool(hit_mask.any()):
        return

    hit_ids = ids[hit_mask]
    shove_flag = getattr(env, '_thunder_had_stair_shove', None)
    if shove_flag is None or shove_flag.shape[0] != env.num_envs:
        shove_flag = torch.zeros(env.num_envs, device=device, dtype=torch.bool)
        env._thunder_had_stair_shove = shove_flag
    if ep_len is not None:
        shove_flag = torch.where(ep_len <= 1, torch.zeros_like(shove_flag), shove_flag)
        env._thunder_had_stair_shove = shove_flag
    shove_flag[hit_ids] = True
    is_dn = down_hit[hit_mask]
    is_up = up_hit[hit_mask]
    k = len(hit_ids)

    raw_vel = asset.data.root_vel_w
    vel_all = raw_vel.torch if hasattr(raw_vel, "torch") else raw_vel
    vel_w = vel_all[hit_ids].clone()
    dtype = vel_w.dtype

    raw_quat = asset.data.root_quat_w
    quat_all = raw_quat.torch if hasattr(raw_quat, "torch") else raw_quat
    _, _, yaw = euler_xyz_from_quat(quat_all[hit_ids])
    cy, sy = torch.cos(yaw).to(dtype), torch.sin(yaw).to(dtype)

    dvx_b = torch.zeros(k, device=device, dtype=dtype)
    dvy_b = torch.zeros(k, device=device, dtype=dtype)
    dwx_b = torch.zeros(k, device=device, dtype=dtype)
    dwy_b = torch.zeros(k, device=device, dtype=dtype)
    dwz_b = torch.zeros(k, device=device, dtype=dtype)

    if bool(is_dn.any()):
        n_dn = int(is_dn.sum())
        # sustained_down_prob (65%) real 0.30-0.44 s sustained forward+nose-down shove matching C8_02
        # (200 N / 49.15 kg = 4.07 m/s^2 & 35 Nm / 2.68 kg*m^2 -> 6.5-11.5 rad/s^2 effective over 15-22 ticks),
        # restricted to forward-walking downhill commands when command_manager is present so downhill spot-yaw
        # (B06) and standstill holds are never hit by forward nose-dive shoves.
        is_sustained = torch.rand(n_dn, device=device) < float(sustained_down_prob)
        cmd_mgr = getattr(env, "command_manager", None)
        if cmd_mgr is not None:
            try:
                cmd_dn = cmd_mgr.get_command("base_velocity")[hit_ids[is_dn]]
                is_sustained = is_sustained & (cmd_dn[:, 0] > 0.20)
            except Exception:
                pass
        inst_vx = 0.80 + 1.00 * torch.rand(n_dn, device=device, dtype=dtype)
        inst_vy = -0.30 + 0.60 * torch.rand(n_dn, device=device, dtype=dtype)
        inst_wy = 0.80 + 2.00 * torch.rand(n_dn, device=device, dtype=dtype)
        inst_wz = -0.30 + 0.60 * torch.rand(n_dn, device=device, dtype=dtype)
        dvx_b[is_dn] = torch.where(is_sustained, torch.zeros_like(inst_vx), inst_vx)
        dvy_b[is_dn] = torch.where(is_sustained, torch.zeros_like(inst_vy), inst_vy)
        dwy_b[is_dn] = torch.where(is_sustained, torch.zeros_like(inst_wy), inst_wy)
        dwz_b[is_dn] = torch.where(is_sustained, torch.zeros_like(inst_wz), inst_wz)

        if bool(is_sustained.any()):
            dn_ids = hit_ids[is_dn][is_sustained]
            m = len(dn_ids)
            buf = getattr(env, "_thunder_sustained_shove", None)
            if buf is None or buf["steps"].shape[0] != env.num_envs:
                buf = {
                    "steps": torch.zeros(env.num_envs, device=device, dtype=torch.long),
                    "ax_b": torch.zeros(env.num_envs, device=device, dtype=dtype),
                    "ay_b": torch.zeros(env.num_envs, device=device, dtype=dtype),
                    "alpha_x_b": torch.zeros(env.num_envs, device=device, dtype=dtype),
                    "alpha_y_b": torch.zeros(env.num_envs, device=device, dtype=dtype),
                    "alpha_z_b": torch.zeros(env.num_envs, device=device, dtype=dtype),
                }
                env._thunder_sustained_shove = buf
            buf["steps"][dn_ids] = torch.randint(15, 23, (m,), device=device, dtype=torch.long)
            buf["ax_b"][dn_ids] = 3.4 + 1.2 * torch.rand(m, device=device, dtype=dtype)
            buf["ay_b"][dn_ids] = -0.6 + 1.2 * torch.rand(m, device=device, dtype=dtype)
            buf["alpha_x_b"][dn_ids] = 0.0
            buf["alpha_y_b"][dn_ids] = 6.5 + 5.0 * torch.rand(m, device=device, dtype=dtype)
            buf["alpha_z_b"][dn_ids] = 0.0

    if bool(is_up.any()):
        # v0.0.19l: True multi-step sustained C8_01 (220N lateral+roll+yaw) & C8_04 (riser snag + -140N/+60Nm pitch-up)!
        n_up = int(is_up.sum())
        up_ids_all = hit_ids[is_up]
        is_snag = torch.rand(n_up, device=device) < 0.35
        snag_vx = -(0.70 + 0.50 * torch.rand(n_up, device=device, dtype=dtype))
        snag_vy = -0.45 + 0.90 * torch.rand(n_up, device=device, dtype=dtype)
        snag_wy = 0.60 + 0.90 * torch.rand(n_up, device=device, dtype=dtype)
        lat_sign = torch.where(torch.rand(n_up, device=device) < 0.5, -1.0, 1.0).to(dtype)
        # C8_01 sustained lateral push starts cleanly without instant spike; C8_04 snag has instant kick + 0.25s sustained drag
        dvx_b[is_up] = torch.where(is_snag, snag_vx, torch.zeros_like(snag_vx))
        dvy_b[is_up] = torch.where(is_snag, snag_vy, torch.zeros_like(snag_vy))
        dwx_b[is_up] = torch.zeros_like(snag_vx)
        dwy_b[is_up] = torch.where(is_snag, snag_wy, torch.zeros_like(snag_wy))
        dwz_b[is_up] = torch.where(is_snag, -0.55 + 1.10 * torch.rand(n_up, device=device, dtype=dtype), torch.zeros_like(snag_vx))

        buf = getattr(env, "_thunder_sustained_shove", None)
        if buf is None or buf["steps"].shape[0] != env.num_envs or "alpha_x_b" not in buf:
            buf = {
                "steps": torch.zeros(env.num_envs, device=device, dtype=torch.long),
                "ax_b": torch.zeros(env.num_envs, device=device, dtype=dtype),
                "ay_b": torch.zeros(env.num_envs, device=device, dtype=dtype),
                "alpha_x_b": torch.zeros(env.num_envs, device=device, dtype=dtype),
                "alpha_y_b": torch.zeros(env.num_envs, device=device, dtype=dtype),
                "alpha_z_b": torch.zeros(env.num_envs, device=device, dtype=dtype),
            }
            env._thunder_sustained_shove = buf
        if bool(is_snag.any()):
            sn_ids = up_ids_all[is_snag]
            ms = len(sn_ids)
            buf["steps"][sn_ids] = torch.randint(10, 16, (ms,), device=device, dtype=torch.long)
            buf["ax_b"][sn_ids] = -(2.2 + 1.0 * torch.rand(ms, device=device, dtype=dtype))
            buf["ay_b"][sn_ids] = -0.5 + 1.0 * torch.rand(ms, device=device, dtype=dtype)
            buf["alpha_x_b"][sn_ids] = -3.0 + 6.0 * torch.rand(ms, device=device, dtype=dtype)
            buf["alpha_y_b"][sn_ids] = 12.0 + 8.0 * torch.rand(ms, device=device, dtype=dtype)
            buf["alpha_z_b"][sn_ids] = -2.0 + 4.0 * torch.rand(ms, device=device, dtype=dtype)
        is_lat = ~is_snag
        if bool(is_lat.any()):
            lt_ids = up_ids_all[is_lat]
            ml = len(lt_ids)
            ls = lat_sign[is_lat]
            buf["steps"][lt_ids] = torch.randint(18, 27, (ml,), device=device, dtype=torch.long)
            buf["ax_b"][lt_ids] = -0.5 + 1.0 * torch.rand(ml, device=device, dtype=dtype)
            buf["ay_b"][lt_ids] = ls * (3.6 + 1.4 * torch.rand(ml, device=device, dtype=dtype))
            buf["alpha_x_b"][lt_ids] = ls * (8.0 + 7.0 * torch.rand(ml, device=device, dtype=dtype))
            buf["alpha_y_b"][lt_ids] = -1.5 + 3.0 * torch.rand(ml, device=device, dtype=dtype)
            buf["alpha_z_b"][lt_ids] = ls * (3.0 + 3.0 * torch.rand(ml, device=device, dtype=dtype))

    vel_w[:, 0] += cy * dvx_b - sy * dvy_b
    vel_w[:, 1] += sy * dvx_b + cy * dvy_b
    vel_w[:, 3] += cy * dwx_b - sy * dwy_b
    vel_w[:, 4] += sy * dwx_b + cy * dwy_b
    vel_w[:, 5] += dwz_b

    asset.write_root_velocity_to_sim_index(root_velocity=vel_w, env_ids=hit_ids)


def apply_sustained_stair_shove(
    env,
    env_ids: torch.Tensor | slice | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Apply active multi-step sustained downhill forward+pitch shoves scheduled by ``push_stair_shove``.

    Runs every policy step (0.02 s) at near-zero overhead when idle; clears automatically on episode reset.
    """
    buf = getattr(env, "_thunder_sustained_shove", None)
    if buf is None:
        return
    steps = buf["steps"]
    ep_len = getattr(env, "episode_length_buf", None)
    if ep_len is not None:
        steps = torch.where(ep_len <= 1, torch.zeros_like(steps), steps)
        buf["steps"] = steps
    active = steps > 0
    if not bool(active.any()):
        return

    from isaaclab.utils.math import euler_xyz_from_quat

    hit_ids = torch.nonzero(active, as_tuple=False).flatten()
    buf["steps"][hit_ids] -= 1

    asset = env.scene[asset_cfg.name]
    raw_vel = asset.data.root_vel_w
    vel_all = raw_vel.torch if hasattr(raw_vel, "torch") else raw_vel
    vel_w = vel_all[hit_ids].clone()
    dtype = vel_w.dtype

    raw_quat = asset.data.root_quat_w
    quat_all = raw_quat.torch if hasattr(raw_quat, "torch") else raw_quat
    _, _, yaw = euler_xyz_from_quat(quat_all[hit_ids])
    cy, sy = torch.cos(yaw).to(dtype), torch.sin(yaw).to(dtype)

    dt = float(getattr(env, "step_dt", 0.02))
    dvx_b = buf["ax_b"][hit_ids].to(dtype) * dt
    dvy_b = buf["ay_b"][hit_ids].to(dtype) * dt
    dwx_b = buf["alpha_x_b"][hit_ids].to(dtype) * dt if "alpha_x_b" in buf else torch.zeros_like(dvx_b)
    dwy_b = buf["alpha_y_b"][hit_ids].to(dtype) * dt
    dwz_b = buf["alpha_z_b"][hit_ids].to(dtype) * dt if "alpha_z_b" in buf else torch.zeros_like(dvx_b)

    vel_w[:, 0] += cy * dvx_b - sy * dvy_b
    vel_w[:, 1] += sy * dvx_b + cy * dvy_b
    vel_w[:, 3] += cy * dwx_b - sy * dwy_b
    vel_w[:, 4] += sy * dwx_b + cy * dwy_b
    vel_w[:, 5] += dwz_b
    asset.write_root_velocity_to_sim_index(root_velocity=vel_w, env_ids=hit_ids)


def configure_randomization(cfg):
    """Add startup/reset/interval Sim2Real domain randomization for braking, rapid velocity changes, and 20 kg back cargo."""
    # Base-link mass, high-CoM shift, and full 3x3 Steiner inertia are applied coherently pre-finalize
    # via ThunderMJWarpSolverCfg.back_mounted_cargo (no conflicting startup base mass/inertia overwrite).
    cfg.events.randomize_rigid_body_mass_others = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="^(?!base_link$).*"),
            "mass_distribution_params": OTHER_MASS_SCALE_RANGE,
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    cfg.events.randomize_rigid_body_material = EventTermCfg(
        func=randomize_floor_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "low_friction_range": CERAMIC_TILE_FRICTION_RANGE,
            "high_friction_range": NORMAL_FLOOR_FRICTION_RANGE,
            "low_friction_prob": CERAMIC_TILE_FRICTION_PROB,
            "stairs_up_low_friction_prob": STAIRS_UP_CERAMIC_FRICTION_PROB,
            "split_friction_prob": SPLIT_FRICTION_PROB,
            "split_low_range": SPLIT_FRICTION_LOW_RANGE,
            "split_high_range": SPLIT_FRICTION_HIGH_RANGE,
            "shape_jitter_range": PER_SHAPE_FRICTION_JITTER_RANGE,
            "restitution_range": (0.0, 0.5),
        },
    )
    cfg.events.randomize_actuator_gains = EventTermCfg(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(LEG_JOINTS), preserve_order=True),
            "stiffness_distribution_params": LEG_STIFFNESS_SCALE_RANGE,
            "damping_distribution_params": LEG_DAMPING_SCALE_RANGE,
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    # Lab recommends initialization-only writes for implicit actuator gains.
    cfg.events.randomize_wheel_gains = EventTermCfg(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(JOINTS[12:]), preserve_order=True),
            "stiffness_distribution_params": None,
            "damping_distribution_params": WHEEL_DAMPING_SCALE_RANGE,
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    cfg.events.randomize_leg_motor_strength = EventTermCfg(
        func=randomize_motor_strength,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(LEG_JOINTS), preserve_order=True),
            "effort_distribution_params": MOTOR_STRENGTH_EFFORT_SCALE_RANGE,
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    cfg.events.randomize_wheel_motor_strength = EventTermCfg(
        func=randomize_motor_strength,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(JOINTS[12:]), preserve_order=True),
            "effort_distribution_params": MOTOR_STRENGTH_EFFORT_SCALE_RANGE,
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    cfg.events.randomize_leg_joint_friction = EventTermCfg(
        func=randomize_joint_friction,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(LEG_JOINTS), preserve_order=True),
            "friction_distribution_params": LEG_JOINT_FRICTION_RANGE_NM,
            "operation": "abs",
            "distribution": "uniform",
        },
    )
    cfg.events.randomize_wheel_joint_friction = EventTermCfg(
        func=randomize_joint_friction,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(JOINTS[12:]), preserve_order=True),
            "friction_distribution_params": WHEEL_JOINT_FRICTION_RANGE_NM,
            "operation": "abs",
            "distribution": "uniform",
        },
    )
    cfg.events.randomize_motor_zero_offset = EventTermCfg(
        func=randomize_action_joint_pos_offset,
        mode="reset",
        params={"action_term_name": "joint_pos", "offset_range": MOTOR_ZERO_OFFSET_RANGE_RAD},
    )
    cfg.events.randomize_push_robot = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(3.0, 5.0),
        params={"velocity_range": {
            "x": (-PUSH_VEL_RANGE_MPS, PUSH_VEL_RANGE_MPS),
            "y": (-PUSH_VEL_RANGE_MPS, PUSH_VEL_RANGE_MPS),
            "roll": (-PUSH_ANG_RANGE_RAD_S, PUSH_ANG_RANGE_RAD_S),
            "pitch": (-PUSH_ANG_RANGE_RAD_S, PUSH_ANG_RANGE_RAD_S),
            "yaw": (-PUSH_ANG_RANGE_RAD_S, PUSH_ANG_RANGE_RAD_S),
        }},
    )
    cfg.events.randomize_stair_shove = EventTermCfg(
        func=push_stair_shove,
        mode="interval",
        interval_range_s=STAIR_SHOVE_INTERVAL_S,
        params={
            "down_prob": STAIR_SHOVE_DOWN_PROB,
            "up_prob": STAIR_SHOVE_UP_PROB,
            "min_episode_steps": 80,
        },
    )
    cfg.events.randomize_stair_shove_sustained = EventTermCfg(
        func=apply_sustained_stair_shove,
        mode="interval",
        interval_range_s=(0.02, 0.02),
        is_global_time=True,
        resample_interval_on_reset=False,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    # Coupled back-cargo Steiner DR & wheel margin compensation must precede model finalization so MJWarp builds exact mass/inertia matrices.
    solver = ThunderMJWarpSolverCfg(
        class_type="thunder_lab3.tasks.thunder.mdp.randomization:NewtonThunderMJWarpManager",
        njmax=SOLVER_NJMAX,
        nconmax=128,
        cone="pyramidal",
        impratio=1,
        integrator="implicitfast",
        update_data_interval=1,
        use_mujoco_contacts=False,
        sensor_bvh_shape_flags=int(ShapeFlags.COLLIDE_SHAPES),
        body_com_buckets=None,
        back_mounted_cargo=BackMountedCargoPayloadCfg(
            body_name_pattern=r"(?:^|/)Robot/Geometry/base_link$",
        ),
        wheel_radius_compensation=WheelRadiusMarginCompensationCfg(
            radius_offset_m=WHEEL_RADIUS_MARGIN_COMPENSATION_M,
        ),
        terrain_friction_floor=TerrainFrictionFloorCfg(
            terrain_mu=TERRAIN_BASE_FRICTION,
            default_robot_mu=DEFAULT_ROBOT_FRICTION,
        ),
    )
    # NewtonCfg derives manager dispatch only in __post_init__; replacing solver_cfg alone skips CoM hooks.
    cfg.sim.physics = replace(cfg.sim.physics, class_type=None, solver_cfg=solver)

