"""Reset events for Thunder high-platform climbing."""
from __future__ import annotations

from go2_rl_lab.tasks.mixed.mdp.events import reset_root_state_uniform as go2_reset_root_state_uniform
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import euler_xyz_from_quat, quat_from_euler_xyz

from thunder_lab3.tasks.climb.config import (
    CLIMB_SPAWN_OBLIQUE_YAW_RANGE_DEG,
    CLIMB_SPAWN_STRAIGHT_PROB,
    CLIMB_SPAWN_STRAIGHT_YAW_DEG,
    sample_climb_spawn_yaw,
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


__all__ = ["reset_climb_root_yaw"]
