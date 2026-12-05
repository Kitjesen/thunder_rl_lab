"""Velocity command curriculum, yaw-aware + climb-aware terrain grading, and terminations for Thunder Vision."""
from __future__ import annotations

import math

import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass
from go2_rl_lab.utils.terrains import get_assigned_terrain_masks, get_terrain_masks

from thunder_lab3.tasks.thunder.config import interpolate_command_ranges
from thunder_lab3.tasks.thunder.mdp.privileged import tensor
from thunder_lab3.tasks.thunder.mdp.terms import env_indices

from ..config import (
    VISION_BAD_ORIENTATION_LIMIT_RAD,
    VISION_CLIMB_DEMOTE_RATIO,
    VISION_CLIMB_PROMOTE_RATIO,
    VISION_CMD_CURRICULUM_STAGES,
    VISION_INITIAL_CMD_RANGES,
    VISION_PIT_FALL_DEPTH_M,
    VISION_RESAMPLING_TIME_S,
    VISION_ROLLOUT_STEPS,
    VISION_STALL_DEMOTE_RATIO,
    VISION_TERRAIN_MAX_COMMANDS,
    VISION_TRAVERSE_PROMOTE_DIST_M,
)


class VisionVelocityCommand(UniformVelocityCommand):
    """Per-terrain velocity command sampler with linear speed curriculum and forward parkour bias."""

    cfg: "VisionVelocityCommandCfg"

    def __init__(self, cfg: "VisionVelocityCommandCfg", env):
        super().__init__(cfg, env)
        self.max_distance = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.projected_move_distance = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.commanded_move_distance = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self._last_root_xy = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)

    def _current_global_ranges(self) -> dict[str, tuple[float, float]]:
        it = float(self._env.common_step_counter) / float(self.cfg.num_steps_per_iter)
        return interpolate_command_ranges(it, VISION_INITIAL_CMD_RANGES, VISION_CMD_CURRICULUM_STAGES)

    def _resample_command(self, env_ids) -> None:
        ids = env_indices(env_ids, self.num_envs, self.device)
        if ids.numel() == 0:
            return
        global_r = self._current_global_ranges()
        masks = get_terrain_masks(self._env)

        cmd = torch.zeros((ids.numel(), 3), device=self.device, dtype=torch.float32)
        for t_name, t_bounds in VISION_TERRAIN_MAX_COMMANDS.items():
            if t_name not in masks:
                continue
            local_m = masks[t_name][ids]
            k = int(local_m.sum().item())
            if k == 0:
                continue
            for ax_i, ax_name in enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_yaw")):
                g_lo, g_hi = global_r[ax_name]
                t_lo, t_hi = t_bounds[ax_name]
                lo = max(t_lo, g_lo) if t_lo < 0.0 else min(t_lo, g_hi)
                hi = min(t_hi, g_hi)
                if hi < lo:
                    lo, hi = hi, lo
                cmd[local_m, ax_i] = torch.empty(k, device=self.device).uniform_(lo, hi)

        # Occasional standstill commands only on flat terrain
        if "flat" in masks and self.cfg.rel_standing_envs > 0.0:
            flat_local = masks["flat"][ids]
            stand = flat_local & (torch.rand(ids.numel(), device=self.device) < float(self.cfg.rel_standing_envs))
            cmd[stand] = 0.0

        self.vel_command_b[ids] = cmd

    def _update_metrics(self) -> None:
        super()._update_metrics()
        robot = self._env.scene["robot"]
        root_xy = tensor(robot.data.root_pos_w)[:, :2]
        origin_xy = self._env.scene.terrain.env_origins[:, :2]
        dist_from_origin = torch.linalg.norm(root_xy - origin_xy, dim=-1)
        self.max_distance = torch.maximum(self.max_distance, dist_from_origin)

        # Integrate forward/commanded progress along commanded body velocity
        lin_vel_xy = tensor(robot.data.root_lin_vel_b)[:, :2]
        cmd_xy = self.vel_command_b[:, :2]
        cmd_speed = torch.linalg.norm(cmd_xy, dim=-1)
        cmd_dir = cmd_xy / cmd_speed.clamp_min(1e-5).unsqueeze(-1)
        proj_vel = (lin_vel_xy * cmd_dir).sum(dim=-1).clamp_min(0.0)
        dt = float(self._env.step_dt)
        self.projected_move_distance += torch.where(cmd_speed > 0.15, proj_vel * dt, 0.0)
        self.commanded_move_distance += torch.where(cmd_speed > 0.15, cmd_speed * dt, 0.0)
        self._last_root_xy.copy_(root_xy)

    def reset(self, env_ids=None) -> dict:
        metrics = super().reset(env_ids)
        ids = env_indices(env_ids, self.num_envs, self.device)
        if ids.numel() > 0:
            self.max_distance[ids] = 0.0
            self.projected_move_distance[ids] = 0.0
            self.commanded_move_distance[ids] = 0.0
        return metrics


@configclass
class VisionVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = VisionVelocityCommand
    asset_name: str = "robot"
    resampling_time_range: tuple[float, float] = (VISION_RESAMPLING_TIME_S, VISION_RESAMPLING_TIME_S)
    rel_standing_envs: float = 0.08
    rel_heading_envs: float = 0.0
    heading_command: bool = False
    debug_vis: bool = False
    num_steps_per_iter: int = VISION_ROLLOUT_STEPS
    ranges: UniformVelocityCommandCfg.Ranges = UniformVelocityCommandCfg.Ranges(
        lin_vel_x=VISION_INITIAL_CMD_RANGES["lin_vel_x"],
        lin_vel_y=VISION_INITIAL_CMD_RANGES["lin_vel_y"],
        ang_vel_z=VISION_INITIAL_CMD_RANGES["ang_vel_yaw"],
    )


def vision_terrain_levels(env, env_ids) -> torch.Tensor:
    """Promote on clean parkour traversal or grounded summit; demote on falls or stalls."""
    ids = env_indices(env_ids, env.num_envs, env.device)
    terrain = env.scene.terrain
    if ids.numel() == 0:
        return torch.mean(terrain.terrain_levels.float())

    cmd_term = env.command_manager.get_term("base_velocity")
    terminated = env.termination_manager.terminated[ids]
    max_dist = cmd_term.max_distance[ids]
    proj_dist = cmd_term.projected_move_distance[ids]
    cmd_dist = cmd_term.commanded_move_distance[ids]

    masks = get_assigned_terrain_masks(env)
    zero = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    is_climb = (masks.get("high_platform", zero) | masks.get("box_up_down", zero))[ids]

    # Traversal-based promotion/demotion
    move_up = (max_dist >= float(VISION_TRAVERSE_PROMOTE_DIST_M)) & (~terminated)
    stalled = (cmd_dist >= 1.2) & (proj_dist < cmd_dist * float(VISION_STALL_DEMOTE_RATIO))
    move_down = (terminated | stalled) & (~move_up)

    # Override climb tiles with grounded summit / achieved height ratio
    tracker = getattr(env, "_thunder_vision_climb_tracker", None)
    tile_h = getattr(terrain, "tile_wall_heights", None)
    if tracker is not None and tile_h is not None and bool(is_climb.any()):
        wh = tile_h[terrain.terrain_levels[ids], terrain.terrain_types[ids]].clamp_min(0.10)
        ratio = tracker.max_achieved_z[ids] / wh
        climb_up = (tracker.summit_reached[ids] | (ratio >= float(VISION_CLIMB_PROMOTE_RATIO))) & (~terminated)
        climb_down = (terminated | (ratio < float(VISION_CLIMB_DEMOTE_RATIO))) & (~climb_up)
        move_up = torch.where(is_climb, climb_up, move_up)
        move_down = torch.where(is_climb, climb_down, move_down)

    terrain.update_env_origins(ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def pit_fall_termination(env, max_drop_m: float = VISION_PIT_FALL_DEPTH_M) -> torch.Tensor:
    """Terminate when falling into a gap or stepping-stone chasm."""
    root_z = tensor(env.scene["robot"].data.root_pos_w)[:, 2]
    origin_z = env.scene.terrain.env_origins[:, 2]
    return root_z < (origin_z - float(max_drop_m))


def bad_orientation_vision(env, limit_rad: float = VISION_BAD_ORIENTATION_LIMIT_RAD) -> torch.Tensor:
    """Allow aggressive dynamic pitch up to ~117 deg during high-platform rearing while rejecting flips."""
    gz = tensor(env.scene["robot"].data.projected_gravity_b)[:, 2]
    tilt = torch.acos((-gz).clamp(-1.0, 1.0))
    return tilt > float(limit_rad)
