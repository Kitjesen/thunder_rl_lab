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
    BASE_MASS_ADD_RANGE_KG,
    BODY_COM_X_RANGE_M,
    BODY_COM_Y_RANGE_M,
    BODY_COM_Z_RANGE_M,
    CERAMIC_TILE_FRICTION_PROB,
    CERAMIC_TILE_FRICTION_RANGE,
    DEFAULT_ROBOT_FRICTION,
    FRICTION_RANGE,
    INERTIA_SCALE_RANGE,
    LEG_DAMPING_SCALE_RANGE,
    LEG_JOINT_FRICTION_RANGE_NM,
    LEG_STIFFNESS_SCALE_RANGE,
    MOTOR_STRENGTH_EFFORT_SCALE_RANGE,
    NORMAL_FLOOR_FRICTION_RANGE,
    OTHER_MASS_SCALE_RANGE,
    PER_SHAPE_FRICTION_JITTER_RANGE,
    PUSH_ANG_RANGE_RAD_S,
    PUSH_VEL_RANGE_MPS,
    SOLVER_NJMAX,
    SPLIT_FRICTION_HIGH_RANGE,
    SPLIT_FRICTION_LOW_RANGE,
    SPLIT_FRICTION_PROB,
    STAIR_SHOVE_DOWN_PROB,
    STAIR_SHOVE_INTERVAL_S,
    STAIR_SHOVE_UP_PROB,
    TERRAIN_BASE_FRICTION,
    WHEEL_DAMPING_SCALE_RANGE,
    WHEEL_JOINT_FRICTION_RANGE_NM,
    WHEEL_RADIUS_MARGIN_COMPENSATION_M,
    sample_ceramic_tile_floor_friction,
)
from .privileged import LEG_JOINTS, JOINTS

logger = logging.getLogger(__name__)
_BUILDER_WHEEL_MARKER = "_thunder_wheel_radius_margin_compensation"
_BUILDER_TERRAIN_FRICTION_MARKER = "_thunder_terrain_friction_floor"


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
class ThunderMJWarpSolverCfg(RandomizedMJWarpSolverCfg):
    """MuJoCo Warp solver cfg with CoM buckets, 1:1 wheel margin compensation, and terrain friction floor."""

    wheel_radius_compensation: WheelRadiusMarginCompensationCfg | None = None
    terrain_friction_floor: TerrainFrictionFloorCfg | None = None


class NewtonThunderMJWarpManager(NewtonMJWarpResettableManager):
    """Newton/MJWarp manager applying CoM buckets, wheel margin compensation, and terrain friction floor.

    Class name intentionally starts with ``Newton`` for Isaac Lab backend dispatch.
    """

    @classmethod
    def _prepare_builder_for_finalize(cls, builder: ModelBuilder) -> None:
        super()._prepare_builder_for_finalize(builder)
        solver_cfg = PhysicsManager._cfg.solver_cfg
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
        coherent_bus_sag_prob: float = 0.0,
        coherent_bus_sag_range: tuple[float, float] = (0.68, 0.82),
        single_motor_derate_prob: float = 0.0,
        single_motor_derate_range: tuple[float, float] = (0.48, 0.68),
        single_motor_derate_max_joints: int = 2,
    ):
        del asset_cfg
        if env_ids is None:
            env_ids = torch.arange(self.asset.num_instances, device=self.asset.device, dtype=torch.long)
        elif isinstance(env_ids, slice):
            env_ids = torch.arange(self.asset.num_instances, device=self.asset.device, dtype=torch.long)[env_ids]
        n_reset = len(env_ids)
        if n_reset == 0:
            return

        # Shared coherent low-voltage DC-bus sag across leg AND wheel reset events of the same env & step
        bus_sag_factor: torch.Tensor | None = None
        if float(coherent_bus_sag_prob) > 0.0:
            sag_lo, sag_hi = float(coherent_bus_sag_range[0]), float(coherent_bus_sag_range[1])
            step_now = int(getattr(env, "common_step_counter", -1))
            shared = getattr(env, "_thunder_shared_bus_sag", None)
            shared_steps = getattr(env, "_thunder_shared_bus_sag_steps", None)
            if shared is None or shared.shape[0] != self.asset.num_instances or shared.device != self.asset.device:
                shared = torch.ones(self.asset.num_instances, device=self.asset.device)
                shared_steps = torch.full((self.asset.num_instances,), -999999, device=self.asset.device, dtype=torch.long)
                try:
                    env._thunder_shared_bus_sag = shared
                    env._thunder_shared_bus_sag_steps = shared_steps
                except Exception:
                    pass
            need_draw = shared_steps[env_ids] != step_now
            if bool(need_draw.any()):
                draw_ids = env_ids[need_draw]
                sag_hit = torch.rand(len(draw_ids), device=self.asset.device) < float(coherent_bus_sag_prob)
                sag_val = sag_lo + (sag_hi - sag_lo) * torch.rand(len(draw_ids), device=self.asset.device)
                shared[draw_ids] = torch.where(sag_hit, sag_val, torch.ones_like(sag_val))
                shared_steps[draw_ids] = step_now
            bus_sag_factor = shared[env_ids]

        def _apply_single_motor_derate(env_scale: torch.Tensor) -> torch.Tensor:
            if float(single_motor_derate_prob) <= 0.0 or env_scale.shape[1] < 2:
                return env_scale
            d_lo, d_hi = float(single_motor_derate_range[0]), float(single_motor_derate_range[1])
            derate_hit = torch.rand(n_reset, device=self.asset.device) < float(single_motor_derate_prob)
            if bool(derate_hit.any()):
                max_j = max(1, min(int(single_motor_derate_max_joints), env_scale.shape[1]))
                n_hit = int(derate_hit.sum())
                hit_rows = torch.nonzero(derate_hit, as_tuple=False).flatten()
                k_joints = torch.randint(1, max_j + 1, (n_hit,), device=self.asset.device)
                for slot in range(max_j):
                    active_slot = k_joints > slot
                    if not bool(active_slot.any()):
                        continue
                    s_rows = hit_rows[active_slot]
                    j_idx = torch.randint(0, env_scale.shape[1], (len(s_rows),), device=self.asset.device)
                    d_val = d_lo + (d_hi - d_lo) * torch.rand(
                        len(s_rows), device=self.asset.device, dtype=env_scale.dtype
                    )
                    env_scale[s_rows, j_idx] = torch.minimum(env_scale[s_rows, j_idx], d_val)
            return env_scale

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
                unit_scale = _randomize_prop_by_op(
                    torch.ones_like(self.default_joint_effort_limits),
                    effort_distribution_params,
                    env_ids,
                    writer_joint_ids,
                    operation=operation,
                    distribution=distribution,
                ).clamp(min=0.0)
                row_slice = slice(None) if isinstance(env_ids, slice) else env_ids[:, None]
                env_scale = unit_scale[row_slice, writer_joint_ids]
                if bus_sag_factor is not None:
                    env_scale = env_scale * bus_sag_factor.to(dtype=env_scale.dtype).unsqueeze(1)
                env_scale = _apply_single_motor_derate(env_scale)
                sel_limits = self.default_joint_effort_limits[row_slice, writer_joint_ids] * env_scale
                self.asset.write_joint_effort_limit_to_sim_index(
                    limits=sel_limits.clamp(min=0.0),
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
                env_scale = unit_scale[env_ids]
                if bus_sag_factor is not None:
                    env_scale = env_scale * bus_sag_factor.to(dtype=env_scale.dtype).unsqueeze(1)
                env_scale = _apply_single_motor_derate(env_scale)
                actuator.actuator_effort_limit[env_ids] = (base_effort[env_ids] * env_scale).clamp(min=0.0)
                if actuator_name in self.default_actuator_velocity_limit:
                    base_vel = self.default_actuator_velocity_limit[actuator_name]
                    vel_scale = env_scale.clamp(0.75, 1.0)
                    actuator.actuator_velocity_limit[env_ids] = base_vel[env_ids] * vel_scale
                if actuator_name in self.default_saturation_effort:
                    base_sat = self.default_saturation_effort[actuator_name]
                    actuator._saturation_effort[env_ids] = (base_sat[env_ids] * env_scale).clamp(min=1.0e-3)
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

        # Build left/right leg and per-wheel shape masks for split-mu and single-wheel gravel/oil slip DR.
        self._left_shape_mask: torch.Tensor | None = None
        self._right_shape_mask: torch.Tensor | None = None
        self._wheel_shape_masks: list[torch.Tensor] = []
        body_names = getattr(self.asset, "body_names", None)
        body_shapes = getattr(self.asset._root_view, "body_shapes", None)
        if body_names is not None and body_shapes is not None and hasattr(self.asset, "map_body_ids_to_backend"):
            left_set: set[int] = set()
            right_set: set[int] = set()
            wheel_sets: dict[str, set[int]] = {f"{leg}_foot_Link": set() for leg in ("fr", "fl", "rr", "rl")}
            all_b_ids = list(range(len(body_names)))
            backend_all = self.asset.map_body_ids_to_backend(all_b_ids)
            for b_name, backend_bid in zip(body_names, backend_all):
                if b_name.startswith(("fl_", "rl_")):
                    left_set.update(int(s) for s in body_shapes[backend_bid])
                elif b_name.startswith(("fr_", "rr_")):
                    right_set.update(int(s) for s in body_shapes[backend_bid])
                if b_name in wheel_sets:
                    wheel_sets[b_name].update(int(s) for s in body_shapes[backend_bid])
            idx_list = [int(s) for s in self._shape_indices.tolist()]
            if left_set and right_set:
                self._left_shape_mask = torch.tensor([s in left_set for s in idx_list], dtype=torch.bool)
                self._right_shape_mask = torch.tensor([s in right_set for s in idx_list], dtype=torch.bool)
            for leg in ("fr", "fl", "rr", "rl"):
                wset = wheel_sets[f"{leg}_foot_Link"]
                if wset:
                    self._wheel_shape_masks.append(torch.tensor([s in wset for s in idx_list], dtype=torch.bool))

    def __call__(
        self,
        env,
        env_ids: torch.Tensor | slice | None,
        asset_cfg: SceneEntityCfg,
        low_friction_range: tuple[float, float] = CERAMIC_TILE_FRICTION_RANGE,
        high_friction_range: tuple[float, float] = NORMAL_FLOOR_FRICTION_RANGE,
        low_friction_prob: float = CERAMIC_TILE_FRICTION_PROB,
        split_friction_prob: float = 0.0,
        split_low_range: tuple[float, float] = SPLIT_FRICTION_LOW_RANGE,
        split_high_range: tuple[float, float] = SPLIT_FRICTION_HIGH_RANGE,
        single_wheel_slick_prob: float = 0.0,
        single_wheel_slick_range: tuple[float, float] = (0.12, 0.25),
        shape_jitter_range: tuple[float, float] = PER_SHAPE_FRICTION_JITTER_RANGE,
        restitution_range: tuple[float, float] = (0.0, 0.5),
        clamp_range: tuple[float, float] = (0.18, 1.80),
        slope_terrain_names: tuple[str, ...] | None = None,
        slope_min_friction: float = 0.78,
        climb_terrain_names: tuple[str, ...] | None = None,
        climb_min_friction: float = 0.35,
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
            device=device,
            dtype=friction_view.dtype,
        )
        # Optional single-wheel sudden low-grip slip (loose gravel / wet manhole / oil patch under 1 tire)
        if float(single_wheel_slick_prob) > 0.0 and len(self._wheel_shape_masks) == 4:
            hit_sw = torch.rand(num_envs, device=device) < float(single_wheel_slick_prob)
            if bool(hit_sw.any()):
                w_pick = torch.randint(0, 4, (num_envs,), device=device)
                sw_lo, sw_hi = float(single_wheel_slick_range[0]), float(single_wheel_slick_range[1])
                sw_mu = (sw_lo + (sw_hi - sw_lo) * torch.rand((num_envs, 1), device=device, dtype=friction_samples.dtype)).clamp(
                    float(clamp_range[0]), float(clamp_range[1])
                )
                for wi, wmask in enumerate(self._wheel_shape_masks):
                    row_m = hit_sw & (w_pick == wi)
                    if bool(row_m.any()):
                        wm = wmask.to(device=device).unsqueeze(0)
                        friction_samples = torch.where(row_m.unsqueeze(1) & wm, sw_mu, friction_samples)
        # Optional terrain-aware minimum friction floor so steep 25-35 deg slopes & wet stairs remain physically climbable
        # while flat / speed_bump / mild uneven keep the full 0.04 peel & 0.10-0.45 wet film envelope.
        if slope_terrain_names or climb_terrain_names:
            try:
                from go2_rl_lab.utils.terrains import get_assigned_terrain_masks
                t_masks = get_assigned_terrain_masks(env)
            except Exception:
                t_masks = {}
            if t_masks:
                idx_1d = (
                    torch.arange(env.num_envs, device=device, dtype=torch.long)[env_ids]
                    if isinstance(env_ids, slice)
                    else env_ids.to(device=device, dtype=torch.long)
                )
                min_mu = torch.zeros(num_envs, device=device, dtype=friction_samples.dtype)
                if slope_terrain_names:
                    is_sl = torch.zeros(num_envs, device=device, dtype=torch.bool)
                    for nm in slope_terrain_names:
                        if nm in t_masks:
                            is_sl = is_sl | t_masks[nm][idx_1d]
                    if bool(is_sl.any()):
                        terrain = getattr(getattr(env, "scene", None), "terrain", None)
                        levels = getattr(terrain, "terrain_levels", None)
                        if levels is not None:
                            lvl_frac = (levels[idx_1d].to(dtype=friction_samples.dtype) / 9.0).clamp(0.0, 1.0)
                            sl_floor = 0.35 + (float(slope_min_friction) - 0.35) * lvl_frac
                        else:
                            sl_floor = torch.full_like(min_mu, float(slope_min_friction))
                        min_mu = torch.where(is_sl, torch.maximum(min_mu, sl_floor), min_mu)
                if climb_terrain_names:
                    is_cl = torch.zeros(num_envs, device=device, dtype=torch.bool)
                    for nm in climb_terrain_names:
                        if nm in t_masks:
                            is_cl = is_cl | t_masks[nm][idx_1d]
                    if bool(is_cl.any()):
                        cl_floor = torch.full_like(min_mu, float(climb_min_friction))
                        min_mu = torch.where(is_cl, torch.maximum(min_mu, cl_floor), min_mu)
                if bool((min_mu > 0.0).any()):
                    friction_samples = torch.maximum(friction_samples, min_mu.unsqueeze(1))
        r_lo, r_hi = float(restitution_range[0]), float(restitution_range[1])
        restitution_samples = r_lo + (r_hi - r_lo) * torch.rand(
            (num_envs, num_shapes), device=device, dtype=restitution_view.dtype
        )
        friction_view[env_rows, shape_idx] = friction_samples
        restitution_view[env_rows, shape_idx] = restitution_samples
        # Track L/R asymmetric split-mu environments (|mu_L - mu_R| > 0.25) for physics-exact low-stance yaw escape.
        if not hasattr(env, "_thunder_is_split_mu"):
            env._thunder_is_split_mu = torch.zeros(env.num_envs, device=device, dtype=torch.bool)
        is_split_out = torch.zeros(num_envs, device=device, dtype=torch.bool)
        if self._left_shape_mask is not None and self._right_shape_mask is not None:
            l_m = self._left_shape_mask.to(device=device)
            r_m = self._right_shape_mask.to(device=device)
            if bool(l_m.any()) and bool(r_m.any()):
                mu_l = friction_samples[:, l_m].mean(dim=1)
                mu_r = friction_samples[:, r_m].mean(dim=1)
                is_split_out = (mu_l - mu_r).abs() > 0.25
        env._thunder_is_split_mu[env_ids] = is_split_out
        self._newton_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


def push_stair_shove(
    env,
    env_ids: torch.Tensor | slice | None,
    down_prob: float = STAIR_SHOVE_DOWN_PROB,
    up_prob: float = STAIR_SHOVE_UP_PROB,
    min_episode_steps: int = 80,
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
        # Cover full C8_02 downhill forward shove envelope (200 N * 0.4 s -> +1.63 m/s & 35 Nm -> +2.5+ rad/s pitch whip)
        dvx_b[is_dn] = 0.80 + 1.00 * torch.rand(n_dn, device=device, dtype=dtype)
        dvy_b[is_dn] = -0.30 + 0.60 * torch.rand(n_dn, device=device, dtype=dtype)
        dwy_b[is_dn] = 0.80 + 2.00 * torch.rand(n_dn, device=device, dtype=dtype)
        dwz_b[is_dn] = -0.30 + 0.60 * torch.rand(n_dn, device=device, dtype=dtype)

    if bool(is_up.any()):
        n_up = int(is_up.sum())
        is_snag = torch.rand(n_up, device=device) < 0.5
        snag_vx = -(0.55 + 0.55 * torch.rand(n_up, device=device, dtype=dtype))
        snag_vy = -0.45 + 0.90 * torch.rand(n_up, device=device, dtype=dtype)
        snag_wy = 0.50 + 0.85 * torch.rand(n_up, device=device, dtype=dtype)
        lat_sign = torch.where(torch.rand(n_up, device=device) < 0.5, -1.0, 1.0).to(dtype)
        lat_vx = -0.25 + 0.50 * torch.rand(n_up, device=device, dtype=dtype)
        lat_vy = lat_sign * (0.65 + 0.50 * torch.rand(n_up, device=device, dtype=dtype))
        lat_wx = -0.70 + 1.40 * torch.rand(n_up, device=device, dtype=dtype)
        dvx_b[is_up] = torch.where(is_snag, snag_vx, lat_vx)
        dvy_b[is_up] = torch.where(is_snag, snag_vy, lat_vy)
        dwx_b[is_up] = torch.where(is_snag, torch.zeros_like(lat_wx), lat_wx)
        dwy_b[is_up] = torch.where(is_snag, snag_wy, torch.zeros_like(snag_wy))
        dwz_b[is_up] = -0.50 + 1.00 * torch.rand(n_up, device=device, dtype=dtype)

    vel_w[:, 0] += cy * dvx_b - sy * dvy_b
    vel_w[:, 1] += sy * dvx_b + cy * dvy_b
    vel_w[:, 3] += cy * dwx_b - sy * dwy_b
    vel_w[:, 4] += sy * dwx_b + cy * dwy_b
    vel_w[:, 5] += dwz_b

    asset.write_root_velocity_to_sim_index(root_velocity=vel_w, env_ids=hit_ids)


class SustainedExternalPull(ManagerTermBase):
    """Apply sustained 2-4 s horizontal tug/wind forces (0.4-1.5 m/s^2 ~ 20-75 N) & gentle yaw drag.

    Models real-world leash tugs, towing drag, and crosswinds that instantaneous velocity pushes
    cannot cover. Applies exact continuous impulse ``dv = a * dt`` each control step so it works
    100% natively in Newton/MJWarp without depending on PhysX external-wrench buffers.
    """

    def __init__(self, cfg: EventTermCfg, env):
        super().__init__(cfg, env)
        self.asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        self.asset = env.scene[self.asset_cfg.name]
        n = env.num_envs
        dev = env.device
        self.remaining_s = torch.zeros(n, device=dev, dtype=torch.float32)
        self.accel_xy = torch.zeros((n, 2), device=dev, dtype=torch.float32)
        self.ang_accel_z = torch.zeros(n, device=dev, dtype=torch.float32)

    def reset(self, env_ids=None):
        if env_ids is None:
            self.remaining_s.zero_()
            self.accel_xy.zero_()
            self.ang_accel_z.zero_()
        else:
            self.remaining_s[env_ids] = 0.0
            self.accel_xy[env_ids] = 0.0
            self.ang_accel_z[env_ids] = 0.0

    def __call__(
        self,
        env,
        env_ids: torch.Tensor | slice | None,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        start_rate_hz: float = 0.14,
        duration_range_s: tuple[float, float] = (2.0, 4.0),
        accel_range_mps2: tuple[float, float] = (0.40, 1.50),
        yaw_accel_max_rad_s2: float = 0.30,
        min_episode_steps: int = 40,
    ):
        del env_ids, asset_cfg
        dt = float(env.step_dt)
        dev = self.remaining_s.device
        n = self.remaining_s.shape[0]

        ep_len = getattr(env, "episode_length_buf", None)
        if ep_len is not None:
            just_reset = ep_len <= 1
            if bool(just_reset.any()):
                self.remaining_s.masked_fill_(just_reset, 0.0)
            mature = ep_len >= int(min_episode_steps)
        else:
            mature = torch.ones(n, device=dev, dtype=torch.bool)

        idle = (self.remaining_s <= 0.0) & mature
        start_mask = idle & (torch.rand(n, device=dev) < (float(start_rate_hz) * dt))
        if bool(start_mask.any()):
            s_ids = torch.nonzero(start_mask, as_tuple=False).flatten()
            k = len(s_ids)
            d_lo, d_hi = float(duration_range_s[0]), float(duration_range_s[1])
            a_lo, a_hi = float(accel_range_mps2[0]), float(accel_range_mps2[1])
            self.remaining_s[s_ids] = d_lo + (d_hi - d_lo) * torch.rand(k, device=dev)
            theta = 2.0 * math.pi * torch.rand(k, device=dev)
            mag = a_lo + (a_hi - a_lo) * torch.rand(k, device=dev)
            self.accel_xy[s_ids, 0] = mag * torch.cos(theta)
            self.accel_xy[s_ids, 1] = mag * torch.sin(theta)
            ym = float(yaw_accel_max_rad_s2)
            self.ang_accel_z[s_ids] = (2.0 * torch.rand(k, device=dev) - 1.0) * ym

        active = (self.remaining_s > 0.0) & mature
        if not bool(active.any()):
            return
        act_ids = torch.nonzero(active, as_tuple=False).flatten()
        raw_vel = self.asset.data.root_vel_w
        vel_all = raw_vel.torch if hasattr(raw_vel, "torch") else raw_vel
        vel_w = vel_all[act_ids].clone()
        vel_w[:, 0] += self.accel_xy[act_ids, 0].to(vel_w.dtype) * dt
        vel_w[:, 1] += self.accel_xy[act_ids, 1].to(vel_w.dtype) * dt
        vel_w[:, 5] += self.ang_accel_z[act_ids].to(vel_w.dtype) * dt
        self.asset.write_root_velocity_to_sim_index(root_velocity=vel_w, env_ids=act_ids)
        self.remaining_s[act_ids] = (self.remaining_s[act_ids] - dt).clamp_min(0.0)


def configure_randomization(cfg):
    """Add startup/reset/interval Sim2Real domain randomization for braking and rapid velocity changes."""
    cfg.events.randomize_rigid_body_mass_base = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": BASE_MASS_ADD_RANGE_KG,
            "operation": "add",
            "recompute_inertia": True,
        },
    )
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
    cfg.events.randomize_rigid_body_inertia = EventTermCfg(
        func=mdp.randomize_rigid_body_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "inertia_distribution_params": INERTIA_SCALE_RANGE,
            "operation": "scale",
            "distribution": "uniform",
            "diagonal_only": True,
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
        params={"action_term_name": "joint_pos", "offset_range": (-0.025, 0.025)},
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
    # CoM & wheel margin compensation must precede model finalization so MJWarp builds exact geometry & mass matrices.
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
        body_com_buckets=BodyComBucketRandomizationCfg(
            body_name_pattern=r"(?:^|/)Robot/Geometry/base_link$",
            x_offset_range=BODY_COM_X_RANGE_M,
            y_offset_range=BODY_COM_Y_RANGE_M,
            z_offset_range=BODY_COM_Z_RANGE_M,
            num_buckets=16,
            seed=42,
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

