"""Fresh-run Go2 randomization, adapted to Thunder's mixed actuator ownership."""

from dataclasses import dataclass, replace
import logging
import math
import re

import numpy as np
import torch
import warp as wp
from newton import GeoType, ModelBuilder, ShapeFlags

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
    FRICTION_RANGE,
    INERTIA_SCALE_RANGE,
    LEG_DAMPING_SCALE_RANGE,
    LEG_JOINT_FRICTION_RANGE_NM,
    LEG_STIFFNESS_SCALE_RANGE,
    MOTOR_STRENGTH_EFFORT_SCALE_RANGE,
    OTHER_MASS_SCALE_RANGE,
    PUSH_ANG_RANGE_RAD_S,
    PUSH_VEL_RANGE_MPS,
    SOLVER_NJMAX,
    WHEEL_DAMPING_SCALE_RANGE,
    WHEEL_JOINT_FRICTION_RANGE_NM,
    WHEEL_RADIUS_MARGIN_COMPENSATION_M,
)
from .privileged import LEG_JOINTS, JOINTS

logger = logging.getLogger(__name__)
_BUILDER_WHEEL_MARKER = "_thunder_wheel_radius_margin_compensation"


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
class ThunderMJWarpSolverCfg(RandomizedMJWarpSolverCfg):
    """MuJoCo Warp solver cfg with CoM buckets and 1:1 wheel margin compensation."""

    wheel_radius_compensation: WheelRadiusMarginCompensationCfg | None = None


class NewtonThunderMJWarpManager(NewtonMJWarpResettableManager):
    """Newton/MJWarp manager applying CoM buckets and wheel radius margin compensation.

    Class name intentionally starts with ``Newton`` for Isaac Lab backend dispatch.
    """

    @classmethod
    def _prepare_builder_for_finalize(cls, builder: ModelBuilder) -> None:
        super()._prepare_builder_for_finalize(builder)
        solver_cfg = PhysicsManager._cfg.solver_cfg
        wheel_cfg = getattr(solver_cfg, "wheel_radius_compensation", None)
        if wheel_cfg is not None:
            apply_wheel_radius_margin_compensation(builder, wheel_cfg)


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
        for name, actuator in self._effort_actuators.items():
            if hasattr(actuator, "actuator_effort_limit") and actuator.actuator_effort_limit is not None:
                self.default_actuator_effort_limit[name] = actuator.actuator_effort_limit.clone()
            if hasattr(actuator, "_saturation_effort") and actuator._saturation_effort is not None:
                self.default_saturation_effort[name] = actuator._saturation_effort.clone()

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
                randomized_effort = _randomize_prop_by_op(
                    base_effort.clone(),
                    effort_distribution_params,
                    env_ids,
                    actuator_indices,
                    operation=operation,
                    distribution=distribution,
                )
                actuator.actuator_effort_limit[env_ids] = randomized_effort[env_ids].clamp(min=0.0)
                if actuator_name in self.default_saturation_effort:
                    base_sat = self.default_saturation_effort[actuator_name]
                    randomized_sat = _randomize_prop_by_op(
                        base_sat.clone(),
                        effort_distribution_params,
                        env_ids,
                        actuator_indices,
                        operation=operation,
                        distribution=distribution,
                    )
                    actuator._saturation_effort[env_ids] = randomized_sat[env_ids].clamp(min=1.0e-3)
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
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": FRICTION_RANGE,
            "dynamic_friction_range": FRICTION_RANGE,
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
            "make_consistent": True,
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
        params={"action_term_name": "joint_pos", "offset_range": (-0.035, 0.035)},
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
    )
    # NewtonCfg derives manager dispatch only in __post_init__; replacing solver_cfg alone skips CoM hooks.
    cfg.sim.physics = replace(cfg.sim.physics, class_type=None, solver_cfg=solver)

