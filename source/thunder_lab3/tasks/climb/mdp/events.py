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
)
from thunder_lab3.tasks.climb.mdp.rewards import env_is_heading_locked
from thunder_lab3.tasks.thunder.mdp.privileged import tensor
from thunder_lab3.tasks.thunder.mdp.randomization import randomize_shared_floor_material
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


class randomize_climb_floor_material(randomize_shared_floor_material):
    """Per-env log-uniform floor friction with climbing traction bounds on Newton/MJWarp."""

    def __call__(
        self,
        env,
        env_ids,
        asset_cfg: SceneEntityCfg,
        friction_range: tuple[float, float] = CLIMB_FRICTION_RANGE,
        shape_jitter_range: tuple[float, float] = CLIMB_FRICTION_SHAPE_JITTER_RANGE,
        restitution_range: tuple[float, float] | None = None,
    ) -> None:
        return super().__call__(
            env,
            env_ids,
            asset_cfg,
            friction_range=friction_range,
            shape_jitter_range=shape_jitter_range,
            restitution_range=restitution_range,
        )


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
