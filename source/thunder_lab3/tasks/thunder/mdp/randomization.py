"""Fresh-run Go2 randomization, adapted to Thunder's mixed actuator ownership."""

from dataclasses import replace

import torch
from newton import ShapeFlags

from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from go2_rl_lab.physics import BodyComBucketRandomizationCfg, RandomizedMJWarpSolverCfg
from go2_rl_lab.tasks.mixed.mdp.events import randomize_action_joint_pos_offset

from ..config import (
    FRICTION_RANGE,
    FRICTION_SHAPE_JITTER_RANGE,
    SOLVER_NJMAX,
    sample_shared_floor_friction,
)
from .privileged import LEG_JOINTS, JOINTS


class randomize_shared_floor_material(ManagerTermBase):
    """Per-env log-uniform floor friction with small per-shape jitter on Newton/MJWarp."""

    def __init__(self, cfg: EventTermCfg, env) -> None:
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
            self._shape_indices = torch.tensor(shape_indices_list, dtype=torch.long, device=env.device)
        else:
            n_shapes = int(self._friction_binding.shape[1])
            self._shape_indices = torch.arange(n_shapes, dtype=torch.long, device=env.device)

    def __call__(
        self,
        env,
        env_ids,
        asset_cfg: SceneEntityCfg,
        friction_range: tuple[float, float] = FRICTION_RANGE,
        shape_jitter_range: tuple[float, float] = FRICTION_SHAPE_JITTER_RANGE,
        restitution_range: tuple[float, float] | None = None,
    ) -> None:
        del asset_cfg
        import warp as wp
        from newton import ModelFlags

        device = env.device
        if env_ids is None or isinstance(env_ids, slice):
            slice_obj = slice(None) if env_ids is None else env_ids
            env_rows = slice_obj
            num_envs = len(range(env.num_envs)[slice_obj])
        else:
            env_ids_t = torch.as_tensor(env_ids, dtype=torch.long, device=device)
            num_envs = int(env_ids_t.numel())
            env_rows = env_ids_t[:, None]
        if num_envs == 0 or len(self._shape_indices) == 0:
            return

        shape_idx = self._shape_indices
        if shape_idx.device != torch.device(device):
            shape_idx = shape_idx.to(device)
            self._shape_indices = shape_idx

        friction_view = (
            self._friction_binding
            if isinstance(self._friction_binding, torch.Tensor)
            else wp.to_torch(self._friction_binding)
        )
        friction_samples = sample_shared_floor_friction(
            num_envs=num_envs,
            num_shapes=len(shape_idx),
            friction_range=friction_range,
            shape_jitter_range=shape_jitter_range,
            device=device,
            dtype=friction_view.dtype,
        )
        friction_view[env_rows, shape_idx] = friction_samples
        if restitution_range is not None:
            restitution_view = (
                self._restitution_binding
                if isinstance(self._restitution_binding, torch.Tensor)
                else wp.to_torch(self._restitution_binding)
            )
            r_lo, r_hi = float(restitution_range[0]), float(restitution_range[1])
            restitution_samples = r_lo + (r_hi - r_lo) * torch.rand(
                (num_envs, len(shape_idx)), device=device, dtype=restitution_view.dtype
            )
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
        func=randomize_shared_floor_material,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "friction_range": FRICTION_RANGE,
            "shape_jitter_range": FRICTION_SHAPE_JITTER_RANGE,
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
            x_offset_range=(-0.05, 0.05),
            y_offset_range=(-0.05, 0.05),
            z_offset_range=(-0.02, 0.02),
            num_buckets=10,
            seed=42,
        ),
    )
    # NewtonCfg derives manager dispatch only in __post_init__; replacing solver_cfg alone skips CoM hooks.
    cfg.sim.physics = replace(cfg.sim.physics, class_type=None, solver_cfg=solver)

