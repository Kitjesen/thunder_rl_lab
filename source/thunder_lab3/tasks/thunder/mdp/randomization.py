"""Fresh-run Go2 randomization, adapted to Thunder's mixed actuator ownership."""

from dataclasses import replace

import torch
import warp as wp
from newton import ModelBuilder, ModelFlags, ShapeFlags

from isaaclab.envs import mdp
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
    CERAMIC_TILE_FRICTION_PROB,
    CERAMIC_TILE_FRICTION_RANGE,
    DEFAULT_ROBOT_FRICTION,
    FRICTION_RANGE,
    NORMAL_FLOOR_FRICTION_RANGE,
    PER_SHAPE_FRICTION_JITTER_RANGE,
    SOLVER_NJMAX,
    TERRAIN_BASE_FRICTION,
)
from .friction_floor import (
    apply_robot_self_collision_margin,
    apply_terrain_friction_floor,
    sample_shared_floor_friction,
)
from .privileged import LEG_JOINTS, JOINTS


@configclass
class TerrainFrictionFloorCfg:
    """Lower static terrain mu to ``terrain_mu`` so MJWarp ``max(mu_robot, mu_terrain)`` equals ``mu_robot``."""

    terrain_mu: float = TERRAIN_BASE_FRICTION
    default_robot_mu: float = DEFAULT_ROBOT_FRICTION


@configclass
class ThunderMJWarpSolverCfg(RandomizedMJWarpSolverCfg):
    """MuJoCo Warp solver cfg with CoM buckets, MJWarp terrain friction floor, and optional robot CAD margin."""

    terrain_friction_floor: TerrainFrictionFloorCfg | None = None
    robot_shape_margin: float | None = None
    robot_shape_gap: float | None = None


class NewtonThunderMJWarpManager(NewtonMJWarpResettableManager):
    """Newton/MJWarp manager applying CoM buckets, terrain friction floor, and robot CAD margin before finalize.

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
        r_margin = getattr(solver_cfg, "robot_shape_margin", None)
        if r_margin is not None:
            apply_robot_self_collision_margin(
                builder,
                robot_margin=r_margin,
                robot_gap=getattr(solver_cfg, "robot_shape_gap", None),
            )


class randomize_floor_material(ManagerTermBase):
    """Per-env ceramic-tile + normal-grip floor friction randomization for Newton/MJWarp."""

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

    def __call__(
        self,
        env,
        env_ids: torch.Tensor | slice | None,
        asset_cfg: SceneEntityCfg,
        low_friction_range: tuple[float, float] = CERAMIC_TILE_FRICTION_RANGE,
        high_friction_range: tuple[float, float] = NORMAL_FLOOR_FRICTION_RANGE,
        low_friction_prob: float = CERAMIC_TILE_FRICTION_PROB,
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
        friction_samples = sample_shared_floor_friction(
            num_envs=num_envs,
            num_shapes=num_shapes,
            low_prob=low_friction_prob,
            low_range=low_friction_range,
            high_range=high_friction_range,
            shape_jitter=shape_jitter_range,
            clamp_range=clamp_range,
            device=device,
            dtype=friction_view.dtype,
        )
        r_lo, r_hi = float(restitution_range[0]), float(restitution_range[1])
        restitution_samples = r_lo + (r_hi - r_lo) * torch.rand(
            (num_envs, num_shapes), device=device, dtype=restitution_view.dtype
        )
        friction_view[env_rows, shape_idx] = friction_samples
        restitution_view[env_rows, shape_idx] = restitution_samples
        self._newton_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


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
        func=randomize_floor_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "low_friction_range": CERAMIC_TILE_FRICTION_RANGE,
            "high_friction_range": NORMAL_FLOOR_FRICTION_RANGE,
            "low_friction_prob": CERAMIC_TILE_FRICTION_PROB,
            "shape_jitter_range": PER_SHAPE_FRICTION_JITTER_RANGE,
            "restitution_range": (0.0, 0.5),
            "clamp_range": (0.18, 1.80),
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

