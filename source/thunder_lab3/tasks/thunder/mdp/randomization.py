"""Fresh-run Go2 randomization, adapted to Thunder's mixed actuator ownership."""

from dataclasses import replace

from newton import ModelBuilder, ShapeFlags

from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.physics import PhysicsManager
from isaaclab.utils.configclass import configclass
from go2_rl_lab.physics import (
    BodyComBucketRandomizationCfg,
    NewtonMJWarpResettableManager,
    RandomizedMJWarpSolverCfg,
)
from go2_rl_lab.tasks.mixed.mdp.events import randomize_action_joint_pos_offset

from ..config import DEFAULT_ROBOT_FRICTION, FRICTION_RANGE, SOLVER_NJMAX, TERRAIN_BASE_FRICTION
from .friction_floor import apply_terrain_friction_floor
from .privileged import LEG_JOINTS, JOINTS


@configclass
class TerrainFrictionFloorCfg:
    """Lower static terrain mu to ``terrain_mu`` so MJWarp ``max(mu_robot, mu_terrain)`` equals ``mu_robot``."""

    terrain_mu: float = TERRAIN_BASE_FRICTION
    default_robot_mu: float = DEFAULT_ROBOT_FRICTION


@configclass
class ThunderMJWarpSolverCfg(RandomizedMJWarpSolverCfg):
    """MuJoCo Warp solver cfg with CoM buckets and MJWarp terrain friction floor."""

    terrain_friction_floor: TerrainFrictionFloorCfg | None = None


class NewtonThunderMJWarpManager(NewtonMJWarpResettableManager):
    """Newton/MJWarp manager applying CoM buckets and terrain friction floor before finalize.

    Class name intentionally starts with ``Newton`` for Isaac Lab backend dispatch.
    """

    @classmethod
    def _prepare_builder_for_finalize(cls, builder: ModelBuilder) -> None:
        super()._prepare_builder_for_finalize(builder)
        solver_cfg = PhysicsManager._cfg.solver_cfg
        fric_cfg = getattr(solver_cfg, "terrain_friction_floor", None)
        if fric_cfg is not None:
            apply_terrain_friction_floor(
                builder,
                terrain_mu=fric_cfg.terrain_mu,
                default_robot_mu=fric_cfg.default_robot_mu,
            )


def configure_randomization(cfg):
    """Add startup/reset/interval events without replacing the task's reset events."""
    cfg.events.randomize_rigid_body_mass_base = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            # Relative uncertainty scales with Thunder's 16.868 kg base, not Go2's base mass.
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    cfg.events.randomize_rigid_body_mass_others = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="^(?!base_link$).*"),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
            "recompute_inertia": True,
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
            "stiffness_distribution_params": (0.9, 1.1),
            "damping_distribution_params": (0.9, 1.1),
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
            "damping_distribution_params": (0.9, 1.1),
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
        interval_range_s=(4.0, 4.0),
        params={"velocity_range": {
            "x": (-0.4, 0.4), "y": (-0.4, 0.4),
            "roll": (-0.6, 0.6), "pitch": (-0.6, 0.6), "yaw": (-0.6, 0.6),
        }},
    )
    # CoM & terrain friction floor must precede model finalization so MJWarp builds exact dynamics & friction.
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
            x_offset_range=(-0.05, 0.05),
            y_offset_range=(-0.05, 0.05),
            z_offset_range=(-0.02, 0.02),
            num_buckets=10,
            seed=42,
        ),
        terrain_friction_floor=TerrainFrictionFloorCfg(),
    )
    # NewtonCfg derives manager dispatch only in __post_init__; replacing solver_cfg alone skips CoM hooks.
    cfg.sim.physics = replace(cfg.sim.physics, class_type=None, solver_cfg=solver)

