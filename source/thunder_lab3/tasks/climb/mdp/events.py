"""Reset and domain-randomization events for Thunder high-platform climbing."""
from __future__ import annotations

import torch
from go2_rl_lab.tasks.mixed.mdp.events import reset_root_state_uniform as go2_reset_root_state_uniform
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import euler_xyz_from_quat, quat_from_euler_xyz

from thunder_lab3.tasks.climb.config import (
    CLIMB_EFFORT_LIMIT_SCALE_RANGE,
    CLIMB_FRICTION_RANGE,
    CLIMB_FRICTION_SHAPE_JITTER_RANGE,
    CLIMB_SPAWN_OBLIQUE_YAW_RANGE_DEG,
    CLIMB_SPAWN_STRAIGHT_PROB,
    CLIMB_SPAWN_STRAIGHT_YAW_DEG,
    sample_climb_spawn_yaw,
    sample_shared_floor_friction,
)
from thunder_lab3.tasks.climb.mdp.rewards import env_is_heading_locked
from thunder_lab3.tasks.thunder.mdp.privileged import tensor
from thunder_lab3.tasks.thunder.mdp.terms import env_indices


def reset_climb_root_yaw(
    env,
    env_ids,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    straight_prob: float = CLIMB_SPAWN_STRAIGHT_PROB,
    straight_yaw_deg: float = CLIMB_SPAWN_STRAIGHT_YAW_DEG,
    oblique_yaw_range_deg: tuple[float, float] = CLIMB_SPAWN_OBLIQUE_YAW_RANGE_DEG,
) -> None:
    """Reset root uniformly, then focus climb-tile spawn yaws on straight + oblique wall angles."""
    ids = env_indices(env_ids, env.num_envs, env.device)
    go2_reset_root_state_uniform(env, ids, pose_range, velocity_range, asset_cfg)
    if len(ids) == 0:
        return
    climb_ids = ids[env_is_heading_locked(env)[ids]]
    if len(climb_ids) == 0:
        return
    robot = env.scene[asset_cfg.name]
    pose = tensor(robot.data.root_pose_w)[climb_ids].clone()
    roll, pitch, _ = euler_xyz_from_quat(pose[:, 3:7])
    yaw = sample_climb_spawn_yaw(
        len(climb_ids),
        device=pose.device,
        straight_prob=straight_prob,
        straight_yaw_deg=straight_yaw_deg,
        oblique_yaw_range_deg=oblique_yaw_range_deg,
    )
    pose[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=climb_ids)


class randomize_climb_floor_material(ManagerTermBase):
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
        friction_range: tuple[float, float] = CLIMB_FRICTION_RANGE,
        shape_jitter_range: tuple[float, float] = CLIMB_FRICTION_SHAPE_JITTER_RANGE,
        restitution_range: tuple[float, float] = (0.0, 0.5),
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
        restitution_view = (
            self._restitution_binding
            if isinstance(self._restitution_binding, torch.Tensor)
            else wp.to_torch(self._restitution_binding)
        )
        friction_samples = sample_shared_floor_friction(
            num_envs=num_envs,
            num_shapes=len(shape_idx),
            friction_range=friction_range,
            shape_jitter_range=shape_jitter_range,
            device=device,
            dtype=friction_view.dtype,
        )
        r_lo, r_hi = float(restitution_range[0]), float(restitution_range[1])
        restitution_samples = r_lo + (r_hi - r_lo) * torch.rand(
            (num_envs, len(shape_idx)), device=device, dtype=restitution_view.dtype
        )
        friction_view[env_rows, shape_idx] = friction_samples
        restitution_view[env_rows, shape_idx] = restitution_samples
        self._newton_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


def randomize_climb_effort_limits(
    env,
    env_ids,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    limit_scale_range: tuple[float, float] = CLIMB_EFFORT_LIMIT_SCALE_RANGE,
) -> None:
    """Scale leg DC motor and wheel effort limits to model battery sag and motor thermal derating."""
    robot = env.scene[asset_cfg.name]
    lo, hi = float(limit_scale_range[0]), float(limit_scale_range[1])
    if lo <= 0.0 or hi < lo:
        raise ValueError(f"Expected 0 < lo <= hi for limit_scale_range, got {limit_scale_range}")
    ids = slice(None) if env_ids is None else env_indices(env_ids, env.num_envs, env.device)
    count = env.num_envs if isinstance(ids, slice) else len(ids)
    if count == 0:
        return
    defaults = getattr(robot, "_climb_default_effort_limits", None)
    if defaults is None:
        defaults = {
            "joint": tensor(robot.data.joint_effort_limits).clone(),
            "actuators": {},
        }
        for act_name, act in robot.actuators.items():
            eff = getattr(act, "actuator_effort_limit", None)
            sat = getattr(act, "_saturation_effort", None)
            defaults["actuators"][act_name] = {
                "effort": eff.clone() if isinstance(eff, torch.Tensor) else None,
                "sat": sat.clone() if isinstance(sat, torch.Tensor) else None,
            }
        robot._climb_default_effort_limits = defaults

    scales = torch.empty((count, robot.num_joints), device=env.device, dtype=torch.float32).uniform_(lo, hi)
    scaled_joint = defaults["joint"][ids] * scales
    robot.write_joint_effort_limit_to_sim_index(
        limits=scaled_joint,
        env_ids=None if isinstance(ids, slice) else ids,
    )
    for act_name, act in robot.actuators.items():
        act_def = defaults["actuators"][act_name]
        j_idx = act.joint_indices
        act_scales = scales if isinstance(j_idx, slice) else scales[:, j_idx]
        if act_def["effort"] is not None:
            act.actuator_effort_limit[ids] = act_def["effort"][ids] * act_scales
        if act_def["sat"] is not None:
            act._saturation_effort[ids] = act_def["sat"][ids] * act_scales


__all__ = ["randomize_climb_effort_limits", "randomize_climb_floor_material", "reset_climb_root_yaw"]
