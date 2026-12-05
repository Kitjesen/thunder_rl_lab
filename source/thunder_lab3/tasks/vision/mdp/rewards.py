"""Wheel-leg all-terrain + parkour rewards, cliff-edge guard, and grounded climb progress for Thunder V5."""
from __future__ import annotations

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from go2_rl_lab.utils.terrains import get_terrain_masks

from thunder_lab3.tasks.thunder.mdp.privileged import tensor

from ..config import (
    VISION_CLIMB_CONTACT_THRESHOLD_N,
    compute_grounded_climb_rewards,
)

SMOOTH_ROLLING_VISION_TERRAINS = ("flat", "rough_slope")
CLIMB_VISION_TERRAINS = ("high_platform", "box_up_down")
PARKOUR_VISION_TERRAINS = ("high_platform", "box_up_down", "gap", "stepping_stones")
OBSTACLE_STEP_VISION_TERRAINS = ("stairs_up", "stairs_down", "single_curb_step", "discrete_boxes", "stepping_stones")


def _mask_union(env, names: tuple[str, ...]) -> torch.Tensor:
    masks = get_terrain_masks(env)
    out = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    for name in names:
        if name in masks:
            out |= masks[name]
    return out


class VisionClimbProgress(ManagerTermBase):
    """Stateful grounded climb progress + one-shot summit reward for high_platform & box_up_down."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.max_achieved_z = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
        self.summit_reached = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self._last_step = -1
        self._cached_progress = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
        self._cached_summit = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
        self._cached_clean = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
        env._thunder_vision_climb_tracker = self

    def reset(self, env_ids=None) -> None:
        idx = slice(None) if env_ids is None else env_ids
        self.max_achieved_z[idx] = 0.0
        self.summit_reached[idx] = False

    def _update(self, env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg) -> None:
        step = int(env.common_step_counter)
        if step == self._last_step:
            return
        robot = env.scene[asset_cfg.name]
        sensor = env.scene.sensors[sensor_cfg.name]
        terrain = env.scene.terrain

        root_z = tensor(robot.data.root_pos_w)[:, 2]
        origin_z = env.scene.env_origins[:, 2]
        wheel_z = tensor(robot.data.body_pos_w)[:, asset_cfg.body_ids, 2]
        wheel_f = torch.linalg.norm(tensor(sensor.data.net_normal_forces_w)[:, sensor_cfg.body_ids], dim=-1)
        wheel_contact = wheel_f > float(VISION_CLIMB_CONTACT_THRESHOLD_N)

        tile_heights = getattr(terrain, "tile_wall_heights", None)
        if tile_heights is not None:
            wall_h = tile_heights[terrain.terrain_levels, terrain.terrain_types]
        else:
            wall_h = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

        is_climb = _mask_union(env, CLIMB_VISION_TERRAINS)
        prog, bonus, clean, new_max, new_sum = compute_grounded_climb_rewards(
            root_z=root_z,
            origin_z=origin_z,
            wheel_z=wheel_z,
            wheel_contact=wheel_contact,
            wall_height=wall_h,
            is_climb_tile=is_climb,
            max_achieved_z=self.max_achieved_z,
            summit_reached=self.summit_reached,
        )
        self.max_achieved_z.copy_(new_max)
        self.summit_reached.copy_(new_sum)
        self._cached_progress = prog
        self._cached_summit = bonus
        self._cached_clean = clean
        self._last_step = step

    def __call__(
        self,
        env,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        mode: str = "progress",
    ) -> torch.Tensor:
        self._update(env, sensor_cfg, asset_cfg)
        if mode == "progress":
            return self._cached_progress
        if mode == "summit":
            return self._cached_summit
        if mode == "on_summit_clean":
            return self._cached_clean
        raise ValueError(f"Unknown VisionClimbProgress mode: {mode!r}")


def wheel_edge_penalty(
    env,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    contact_threshold_n: float = VISION_CLIMB_CONTACT_THRESHOLD_N,
) -> torch.Tensor:
    """Penalize grounded wheels stepping onto 5 cm cliff edges (gap, stones, box_up_down, high_platform)."""
    terrain = env.scene.terrain
    edge_masks = getattr(terrain, "edge_masks", None)
    if edge_masks is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    robot = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    wheel_xy = tensor(robot.data.body_pos_w)[:, asset_cfg.body_ids, :2]  # (N, 4, 2)
    origin_xy = env.scene.env_origins[:, :2].unsqueeze(1)
    size = terrain.cfg.terrain_generator.size
    res = float(getattr(terrain, "edge_grid_res", 0.05))
    local_x = wheel_xy[..., 0] - origin_xy[..., 0] + 0.5 * float(size[0])
    local_y = wheel_xy[..., 1] - origin_xy[..., 1] + 0.5 * float(size[1])

    nx, ny = edge_masks.shape[2], edge_masks.shape[3]
    in_bounds = (local_x >= 0.0) & (local_x < float(size[0])) & (local_y >= 0.0) & (local_y < float(size[1]))
    ix = torch.floor(local_x / res).long().clamp(0, nx - 1)
    iy = torch.floor(local_y / res).long().clamp(0, ny - 1)

    rows = terrain.terrain_levels.unsqueeze(1).expand_as(ix)
    cols = terrain.terrain_types.unsqueeze(1).expand_as(iy)
    on_edge = edge_masks[rows, cols, ix, iy] & in_bounds

    wheel_f = torch.linalg.norm(tensor(sensor.data.net_normal_forces_w)[:, sensor_cfg.body_ids], dim=-1)
    grounded = wheel_f > float(contact_threshold_n)
    return (on_edge & grounded).float().sum(dim=1)


def parkour_stall_penalty(env, min_cmd_x: float = 0.25, min_vel_x: float = 0.12) -> torch.Tensor:
    """Penalize stalling in front of walls/gaps/stones when forward velocity is commanded."""
    is_parkour = _mask_union(env, PARKOUR_VISION_TERRAINS)
    cmd_x = env.command_manager.get_command("base_velocity")[:, 0]
    vel_x = tensor(env.scene["robot"].data.root_lin_vel_b)[:, 0]
    stalled = is_parkour & (cmd_x > float(min_cmd_x)) & (vel_x < float(min_vel_x))
    return torch.where(stalled, (float(min_vel_x) - vel_x).clamp(0.0, 0.5) / 0.5, torch.zeros_like(vel_x))


def parkour_rebound_penalty(env, min_cmd_x: float = 0.25) -> torch.Tensor:
    """Penalize backing away from climb walls or gaps when commanded forward."""
    is_parkour = _mask_union(env, PARKOUR_VISION_TERRAINS)
    cmd_x = env.command_manager.get_command("base_velocity")[:, 0]
    vel_x = tensor(env.scene["robot"].data.root_lin_vel_b)[:, 0]
    rebounding = is_parkour & (cmd_x > float(min_cmd_x)) & (vel_x < -0.05)
    return torch.where(rebounding, (-vel_x).clamp(0.0, 1.0), torch.zeros_like(vel_x))


def vision_smooth_wheel_air_penalty(
    env,
    sensor_cfg: SceneEntityCfg,
    contact_threshold_n: float = VISION_CLIMB_CONTACT_THRESHOLD_N,
    slope_scale: float = 0.20,
) -> torch.Tensor:
    """Keep all 4 wheels planted on flat/rough_slope without restricting stepping on stairs/parkour."""
    masks = get_terrain_masks(env)
    zero = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    is_flat = masks.get("flat", zero)
    is_slope = masks.get("rough_slope", zero)
    scale = torch.where(is_flat, 1.0, torch.where(is_slope, float(slope_scale), 0.0))
    sensor = env.scene.sensors[sensor_cfg.name]
    wheel_f = torch.linalg.norm(tensor(sensor.data.net_normal_forces_w)[:, sensor_cfg.body_ids], dim=-1)
    airborne = (wheel_f < float(contact_threshold_n)).float().sum(dim=1)
    return scale * airborne


def vision_obstacle_stride_clearance(
    env,
    sensor_cfg: SceneEntityCfg,
    min_air_s: float = 0.12,
    max_air_s: float = 0.30,
) -> torch.Tensor:
    """Reward crisp leg swing clearance on stairs, curbs, discrete boxes, and stepping stones."""
    active = _mask_union(env, OBSTACLE_STEP_VISION_TERRAINS)
    cmd_norm = torch.linalg.norm(env.command_manager.get_command("base_velocity")[:, :2], dim=1)
    sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = tensor(sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids]
    last_air = tensor(sensor.data.last_air_time)[:, sensor_cfg.body_ids]
    reward = ((last_air.clamp(max=float(max_air_s)) - float(min_air_s)).clamp_min(0.0) * first_contact.float()).sum(dim=1)
    return torch.where(active & (cmd_norm > 0.15), reward, torch.zeros_like(reward))


def airborne_wheel_spin_l2(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    wheel_radius: float = 0.10,
    margin_mps: float = 0.35,
    yaw_lever_m: float = 0.35,
    force_threshold_n: float = 10.0,
    max_penalty: float = 16.0,
) -> torch.Tensor:
    """Suppress lifted-wheel free-spin burnouts on stairs/platforms without blocking rolling."""
    robot = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    rim_speed = tensor(robot.data.joint_vel)[:, asset_cfg.joint_ids].abs() * float(wheel_radius)
    cmd = env.command_manager.get_command("base_velocity")
    allowed = torch.linalg.norm(cmd[:, :2], dim=1) + float(yaw_lever_m) * cmd[:, 2].abs() + float(margin_mps)
    excess = (rim_speed - allowed.unsqueeze(1)).clamp_min(0.0).square()
    forces = torch.linalg.norm(tensor(sensor.data.net_normal_forces_w)[:, sensor_cfg.body_ids], dim=-1)
    airborne = (forces < float(force_threshold_n)).to(dtype=excess.dtype)
    return (excess * airborne).sum(dim=1).clamp(max=float(max_penalty))


def leg_torque_barrier_l2(
    env,
    asset_cfg: SceneEntityCfg,
    barrier_nm: float = 90.0,
    scale_nm: float = 30.0,
    max_penalty: float = 16.0,
) -> torch.Tensor:
    """Soft unilateral RS04 leg torque guard above 90 Nm (clears dynamic climb, blocks 120 Nm slams)."""
    robot = env.scene[asset_cfg.name]
    tau = tensor(robot.actuators.applied_effort)[:, asset_cfg.joint_ids].abs()
    excess = ((tau - float(barrier_nm)).clamp_min(0.0) / float(scale_nm)).square()
    return excess.sum(dim=1).clamp(max=float(max_penalty))
