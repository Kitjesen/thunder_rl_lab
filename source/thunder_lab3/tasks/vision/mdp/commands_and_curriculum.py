"""Velocity command curriculum, per-terrain telemetry grading, and context-gated terminations for Thunder Vision."""
from __future__ import annotations

import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils import configclass
from go2_rl_lab.utils.terrains import get_assigned_terrain_masks, get_terrain_masks

from thunder_lab3.tasks.thunder.config import interpolate_command_ranges
from thunder_lab3.tasks.thunder.mdp.privileged import tensor
from thunder_lab3.tasks.thunder.mdp.terms import env_indices

from ..config import (
    VISION_BAD_ORIENTATION_LIMIT_RAD,
    VISION_BASE_CONTACT_EXEMPT_TERRAINS,
    VISION_BASE_ILLEGAL_CONTACT_N,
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
        origin_xy = self._env.scene.env_origins[:, :2]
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


class VisionTerrainLevels(ManagerTermBase):
    """Per-terrain parkour/climb curriculum with full ``Terrain_Levels/<name>/*`` telemetry."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        gen = getattr(env.scene.terrain.cfg, "terrain_generator", None)
        self._terrain_names = list(gen.sub_terrains.keys()) if (gen is not None and gen.sub_terrains) else []
        n = len(self._terrain_names)
        self._max_reached = torch.zeros(n, dtype=torch.float32, device=env.device)
        self._up_rate = torch.zeros(n, dtype=torch.float32, device=env.device)
        self._down_rate = torch.zeros(n, dtype=torch.float32, device=env.device)
        self._rate_seen = torch.zeros(n, dtype=torch.bool, device=env.device)

    def __call__(self, env, env_ids) -> dict[str, torch.Tensor]:
        ids = env_indices(env_ids, env.num_envs, env.device)
        terrain = env.scene.terrain
        masks = get_assigned_terrain_masks(env)

        move_up = torch.zeros(ids.numel(), device=env.device, dtype=torch.bool)
        move_down = torch.zeros(ids.numel(), device=env.device, dtype=torch.bool)

        if ids.numel() > 0:
            cmd_term = env.command_manager.get_term("base_velocity")
            terminated = env.termination_manager.terminated[ids]
            max_dist = cmd_term.max_distance[ids]
            proj_dist = cmd_term.projected_move_distance[ids]
            cmd_dist = cmd_term.commanded_move_distance[ids]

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

        levels = terrain.terrain_levels.float()
        active_ep = env.episode_length_buf[ids] > 0 if ids.numel() > 0 else torch.zeros(0, device=env.device, dtype=torch.bool)
        stats: dict[str, torch.Tensor] = {"mean_level": torch.mean(levels)}

        for idx, name in enumerate(self._terrain_names):
            t_mask = masks.get(name)
            if t_mask is not None and bool(t_mask.any()):
                t_lvls = levels[t_mask]
                mean_l = torch.mean(t_lvls)
                self._max_reached[idx] = torch.maximum(self._max_reached[idx], torch.max(t_lvls))
                if ids.numel() > 0:
                    reset_m = t_mask[ids] & active_ep
                    if bool(reset_m.any()):
                        b_up = move_up[reset_m].float().mean()
                        b_dn = move_down[reset_m].float().mean()
                        if not bool(self._rate_seen[idx]):
                            self._up_rate[idx] = b_up
                            self._down_rate[idx] = b_dn
                            self._rate_seen[idx] = True
                        else:
                            self._up_rate[idx] = 0.9 * self._up_rate[idx] + 0.1 * b_up
                            self._down_rate[idx] = 0.9 * self._down_rate[idx] + 0.1 * b_dn
            else:
                mean_l = torch.tensor(0.0, device=env.device)

            stats[f"{name}/mean_level"] = mean_l
            stats[f"{name}/max_level"] = self._max_reached[idx]
            stats[f"{name}/up_rate"] = self._up_rate[idx]
            stats[f"{name}/down_rate"] = self._down_rate[idx]
        return stats


def non_climb_base_contact_vision(
    env,
    sensor_cfg: SceneEntityCfg,
    threshold: float = VISION_BASE_ILLEGAL_CONTACT_N,
    exempt_terrains: tuple[str, ...] = VISION_BASE_CONTACT_EXEMPT_TERRAINS,
) -> torch.Tensor:
    """Terminate on hard base_link impact (>180 N) EXCEPT on climb & discrete_boxes tiles."""
    masks = get_terrain_masks(env)
    exempt = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    for name in exempt_terrains:
        if name in masks:
            exempt |= masks[name]
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = tensor(sensor.data.net_normal_forces_w_history)[:, :, sensor_cfg.body_ids, :]
    peak = torch.linalg.norm(forces, dim=-1).amax(dim=1)
    hard_hit = (peak > float(threshold)).any(dim=1)
    return hard_hit & (~exempt)


def pit_fall_termination(env, max_drop_m: float = VISION_PIT_FALL_DEPTH_M) -> torch.Tensor:
    """Terminate when falling into a gap or stepping-stone chasm."""
    masks = get_terrain_masks(env)
    zero = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    is_pit = masks.get("gap", zero) | masks.get("stepping_stones", zero)
    root_z = tensor(env.scene["robot"].data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    return is_pit & (root_z < (origin_z - float(max_drop_m)))


def bad_orientation_vision(env, limit_rad: float = VISION_BAD_ORIENTATION_LIMIT_RAD) -> torch.Tensor:
    """Allow aggressive dynamic pitch up to ~117 deg during high-platform rearing while rejecting flips."""
    gz = tensor(env.scene["robot"].data.projected_gravity_b)[:, 2]
    tilt = torch.acos((-gz).clamp(-1.0, 1.0))
    return tilt > float(limit_rad)
