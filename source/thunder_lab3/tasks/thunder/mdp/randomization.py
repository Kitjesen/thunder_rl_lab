"""Fresh-run Go2 randomization, adapted to Thunder's mixed actuator ownership."""

from dataclasses import replace

import torch
from newton import ShapeFlags

from isaaclab.envs import mdp
from isaaclab.envs.mdp.events import _randomize_prop_by_op, _validate_randomization_params
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from go2_rl_lab.physics import BodyComBucketRandomizationCfg, RandomizedMJWarpSolverCfg
from go2_rl_lab.tasks.mixed.mdp.events import randomize_action_joint_pos_offset

from ..config import (
    BASE_MASS_ADD_RANGE_KG,
    BODY_COM_X_RANGE_M,
    BODY_COM_Y_RANGE_M,
    BODY_COM_Z_RANGE_M,
    FRICTION_RANGE,
    INERTIA_SCALE_RANGE,
    LEG_DAMPING_SCALE_RANGE,
    LEG_STIFFNESS_SCALE_RANGE,
    MOTOR_STRENGTH_EFFORT_SCALE_RANGE,
    OTHER_MASS_SCALE_RANGE,
    PUSH_ANG_RANGE_RAD_S,
    PUSH_VEL_RANGE_MPS,
    SOLVER_NJMAX,
    WHEEL_DAMPING_SCALE_RANGE,
)
from .privileged import LEG_JOINTS, JOINTS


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
    # CoM changes must precede model finalization so MJWarp builds the correct mass matrix.
    solver = RandomizedMJWarpSolverCfg(
        class_type="go2_rl_lab.physics.resettable_mjwarp_manager:NewtonMJWarpResettableManager",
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
    )
    # NewtonCfg derives manager dispatch only in __post_init__; replacing solver_cfg alone skips CoM hooks.
    cfg.sim.physics = replace(cfg.sim.physics, class_type=None, solver_cfg=solver)

