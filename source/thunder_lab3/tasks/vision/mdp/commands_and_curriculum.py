"""Velocity command curriculum, per-terrain telemetry grading, and context-gated terminations for Thunder Vision."""
from __future__ import annotations

import torch
import isaaclab.utils.math as math_utils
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
    VISION_BEAM_ALIGNED_TERRAINS,
    VISION_BEAM_HEADING_JITTER_RAD,
    VISION_BEAM_MAX_LAT_M,
    VISION_BEAM_YAW_JITTER_RAD,
    VISION_BOX_DOWN_PROMOTE_DIST_M,
    VISION_CARDINAL_ALIGNED_TERRAINS,
    VISION_CARDINAL_YAW_JITTER_RAD,
    VISION_CLIMB_DEMOTE_RATIO,
    VISION_CLIMB_PROMOTE_RATIO,
    VISION_CMD_CURRICULUM_STAGES,
    VISION_CORRIDOR_MAX_LAT_M,
    VISION_GAP_PROMOTE_DIST_M,
    VISION_HEADING_GRACE_S,
    VISION_HEADING_JITTER_RAD,
    VISION_HEADING_KP,
    VISION_HEADING_LOCKED_TERRAINS,
    VISION_HEADING_MAX_WZ_RAD_S,
    VISION_INITIAL_CMD_RANGES,
    VISION_INSTANT_HEADING_ERR_RAD,
    VISION_MAX_HEADING_ERR_RAD,
    VISION_PIT_FALL_DEPTH_M,
    VISION_PIT_FALL_TERRAINS,
    VISION_RESAMPLING_TIME_S,
    VISION_ROLLOUT_STEPS,
    VISION_STAGNATION_MIN_CLIMB_Z_M,
    VISION_STAGNATION_MIN_FWD_M,
    VISION_STAGNATION_TIMEOUT_S,
    VISION_STALL_DEMOTE_RATIO,
    VISION_STONES_MAX_LAT_M,
    VISION_TERRAIN_MAX_COMMANDS,
    VISION_TILE_EXIT_MARGIN_M,
    VISION_TRAVERSE_PROMOTE_DIST_M,
    compute_corridor_projection,
    compute_heading_lock_wz,
    snap_cardinal_yaw,
)


class VisionVelocityCommand(UniformVelocityCommand):
    """Per-terrain velocity command sampler with closed-loop heading lock and corridor/stagnation tracking."""

    cfg: "VisionVelocityCommandCfg"

    def __init__(self, cfg: "VisionVelocityCommandCfg", env):
        # Allocate tracking buffers before super().__init__ in case base init invokes reset/resample
        n, dev = env.num_envs, env.device
        self.max_distance = torch.zeros(n, device=dev, dtype=torch.float32)
        self.projected_move_distance = torch.zeros(n, device=dev, dtype=torch.float32)
        self.commanded_move_distance = torch.zeros(n, device=dev, dtype=torch.float32)
        self._last_root_xy = torch.zeros((n, 2), device=dev, dtype=torch.float32)

        self.cardinal_yaw = torch.zeros(n, device=dev, dtype=torch.float32)
        self.target_heading = torch.zeros(n, device=dev, dtype=torch.float32)
        self.travel_axis = torch.zeros((n, 2), device=dev, dtype=torch.float32)
        self.travel_axis[:, 0] = 1.0
        self.heading_locked = torch.zeros(n, device=dev, dtype=torch.bool)
        self.is_beam = torch.zeros(n, device=dev, dtype=torch.bool)
        self.is_stones = torch.zeros(n, device=dev, dtype=torch.bool)
        self.forward_proj = torch.zeros(n, device=dev, dtype=torch.float32)
        self.forward_peak = torch.zeros(n, device=dev, dtype=torch.float32)
        self.abs_lateral = torch.zeros(n, device=dev, dtype=torch.float32)
        self.max_abs_lateral = torch.zeros(n, device=dev, dtype=torch.float32)
        self.heading_err_abs = torch.zeros(n, device=dev, dtype=torch.float32)
        self.heading_bad_time = torch.zeros(n, device=dev, dtype=torch.float32)
        self.stagnation_anchor_fwd = torch.zeros(n, device=dev, dtype=torch.float32)
        self.stagnation_anchor_z = torch.zeros(n, device=dev, dtype=torch.float32)
        self.stagnation_time = torch.zeros(n, device=dev, dtype=torch.float32)
        super().__init__(cfg, env)

    def _current_global_ranges(self) -> dict[str, tuple[float, float]]:
        it = float(self._env.common_step_counter) / float(self.cfg.num_steps_per_iter)
        return interpolate_command_ranges(it, VISION_INITIAL_CMD_RANGES, VISION_CMD_CURRICULUM_STAGES)

    def _apply_closed_loop_heading(self, ids: torch.Tensor | None = None) -> None:
        robot = self._env.scene["robot"]
        if ids is None:
            locked = self.heading_locked
            if not bool(locked.any()):
                self.heading_err_abs.zero_()
                return
            yaw = math_utils.euler_xyz_from_quat(tensor(robot.data.root_quat_w))[2]
            wz, err_abs = compute_heading_lock_wz(
                yaw,
                self.target_heading,
                kp=VISION_HEADING_KP,
                max_wz=VISION_HEADING_MAX_WZ_RAD_S,
            )
            self.vel_command_b[:, 2] = torch.where(locked, wz, self.vel_command_b[:, 2])
            self.heading_err_abs = torch.where(locked, err_abs, torch.zeros_like(err_abs))
        else:
            locked_sub = self.heading_locked[ids]
            if not bool(locked_sub.any()):
                self.heading_err_abs[ids] = 0.0
                return
            l_ids = ids[locked_sub]
            yaw = math_utils.euler_xyz_from_quat(tensor(robot.data.root_quat_w)[l_ids])[2]
            wz, err_abs = compute_heading_lock_wz(
                yaw,
                self.target_heading[l_ids],
                kp=VISION_HEADING_KP,
                max_wz=VISION_HEADING_MAX_WZ_RAD_S,
            )
            self.vel_command_b[l_ids, 2] = wz
            self.heading_err_abs[ids] = 0.0
            self.heading_err_abs[l_ids] = err_abs

    def _resample_command(self, env_ids) -> None:
        ids = env_indices(env_ids, self.num_envs, self.device)
        if ids.numel() == 0:
            return
        global_r = self._current_global_ranges()
        masks = get_assigned_terrain_masks(self._env)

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
                if t_lo == t_hi:
                    cmd[local_m, ax_i] = float(t_lo)
                else:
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

        # Refresh tiny heading jitter around each locked episode's cardinal travel axis
        locked_local = self.heading_locked[ids]
        if bool(locked_local.any()):
            jit_amp = torch.where(
                self.is_beam[ids],
                torch.full((ids.numel(),), float(VISION_BEAM_HEADING_JITTER_RAD), device=self.device),
                torch.full((ids.numel(),), float(VISION_HEADING_JITTER_RAD), device=self.device),
            )
            jitter = (torch.rand(ids.numel(), device=self.device) * 2.0 - 1.0) * jit_amp
            tgt = self.cardinal_yaw[ids] + jitter
            tgt = torch.atan2(torch.sin(tgt), torch.cos(tgt))
            self.target_heading[ids] = torch.where(locked_local, tgt, self.target_heading[ids])
            self._apply_closed_loop_heading(ids)

    def _update_command(self) -> None:
        super()._update_command()
        self._apply_closed_loop_heading()

    def _update_metrics(self) -> None:
        super()._update_metrics()
        robot = self._env.scene["robot"]
        root_xy = tensor(robot.data.root_pos_w)[:, :2]
        origin_xy = self._env.scene.env_origins[:, :2]
        offset_xy = root_xy - origin_xy
        dist_from_origin = torch.linalg.norm(offset_xy, dim=-1)
        self.max_distance = torch.maximum(self.max_distance, dist_from_origin)

        fwd, lat = compute_corridor_projection(offset_xy, self.travel_axis)
        self.forward_proj = fwd
        self.forward_peak = torch.maximum(self.forward_peak, fwd)
        self.abs_lateral = lat
        # Freeze peak lateral excursion once the robot clears the obstacle (>4.8 m) so post-finish deck drift never voids promotion
        self.max_abs_lateral = torch.where(
            self.forward_peak < 4.8,
            torch.maximum(self.max_abs_lateral, lat),
            self.max_abs_lateral,
        )

        dt = float(self._env.step_dt)
        bad_h = self.heading_locked & (self.heading_err_abs > float(VISION_MAX_HEADING_ERR_RAD))
        self.heading_bad_time = torch.where(bad_h, self.heading_bad_time + dt, torch.zeros_like(self.heading_bad_time))

        # Stagnation timer: resets on meaningful forward progress or vertical climb progress
        tracker = getattr(self._env, "_thunder_vision_climb_tracker", None)
        cur_z = tracker.max_achieved_z if tracker is not None else self.stagnation_anchor_z
        progressed = (fwd >= (self.stagnation_anchor_fwd + float(VISION_STAGNATION_MIN_FWD_M))) | (
            cur_z >= (self.stagnation_anchor_z + float(VISION_STAGNATION_MIN_CLIMB_Z_M))
        )
        self.stagnation_anchor_fwd = torch.where(progressed, torch.maximum(self.stagnation_anchor_fwd, fwd), self.stagnation_anchor_fwd)
        self.stagnation_anchor_z = torch.where(progressed, torch.maximum(self.stagnation_anchor_z, cur_z), self.stagnation_anchor_z)
        watch_stag = self.heading_locked & (fwd < 4.5) & (self.vel_command_b[:, 0] > 0.20)
        self.stagnation_time = torch.where(
            progressed | (~watch_stag),
            torch.zeros_like(self.stagnation_time),
            self.stagnation_time + dt,
        )

        # Integrate forward/commanded progress along commanded body velocity
        lin_vel_xy = tensor(robot.data.root_lin_vel_b)[:, :2]
        cmd_xy = self.vel_command_b[:, :2]
        cmd_speed = torch.linalg.norm(cmd_xy, dim=-1)
        cmd_dir = cmd_xy / cmd_speed.clamp_min(1e-5).unsqueeze(-1)
        proj_vel = (lin_vel_xy * cmd_dir).sum(dim=-1).clamp_min(0.0)
        self.projected_move_distance += torch.where(cmd_speed > 0.15, proj_vel * dt, 0.0)
        self.commanded_move_distance += torch.where(cmd_speed > 0.15, cmd_speed * dt, 0.0)
        self._last_root_xy.copy_(root_xy)

    def reset(self, env_ids=None) -> dict:
        ids = env_indices(env_ids, self.num_envs, self.device)
        if ids.numel() > 0:
            masks = get_assigned_terrain_masks(self._env)
            locked = torch.zeros(ids.numel(), device=self.device, dtype=torch.bool)
            for name in VISION_HEADING_LOCKED_TERRAINS:
                if name in masks:
                    locked |= masks[name][ids]
            beam = torch.zeros(ids.numel(), device=self.device, dtype=torch.bool)
            for name in VISION_BEAM_ALIGNED_TERRAINS:
                if name in masks:
                    beam |= masks[name][ids]
            self.heading_locked[ids] = locked
            self.is_beam[ids] = beam
            self.is_stones[ids] = masks["stepping_stones"][ids] if "stepping_stones" in masks else False

            robot = self._env.scene["robot"]
            spawn_yaw = math_utils.euler_xyz_from_quat(tensor(robot.data.root_quat_w)[ids])[2]
            half_pi = 0.5 * 3.141592653589793
            card = torch.round(spawn_yaw / half_pi) * half_pi
            card = torch.atan2(torch.sin(card), torch.cos(card))
            self.cardinal_yaw[ids] = card
            self.target_heading[ids] = card
            self.travel_axis[ids, 0] = torch.cos(card)
            self.travel_axis[ids, 1] = torch.sin(card)

            self.max_distance[ids] = 0.0
            self.projected_move_distance[ids] = 0.0
            self.commanded_move_distance[ids] = 0.0
            self.forward_proj[ids] = 0.0
            self.forward_peak[ids] = 0.0
            self.abs_lateral[ids] = 0.0
            self.max_abs_lateral[ids] = 0.0
            self.heading_err_abs[ids] = 0.0
            self.heading_bad_time[ids] = 0.0
            self.stagnation_anchor_fwd[ids] = 0.0
            self.stagnation_anchor_z[ids] = 0.0
            self.stagnation_time[ids] = 0.0
        return super().reset(env_ids)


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
    """Per-terrain parkour/climb curriculum with strict forward-axis promotion and full telemetry."""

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
            fwd_peak = cmd_term.forward_peak[ids]
            max_lat = cmd_term.max_abs_lateral[ids]
            proj_dist = cmd_term.projected_move_distance[ids]
            cmd_dist = cmd_term.commanded_move_distance[ids]
            locked = cmd_term.heading_locked[ids]
            is_beam = cmd_term.is_beam[ids]
            is_stones = cmd_term.is_stones[ids]

            zero = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
            is_oneway_climb = (masks.get("high_platform", zero) | masks.get("consecutive_walls", zero))[ids]
            is_box = masks.get("box_up_down", zero)[ids]
            is_gap = masks.get("gap", zero)[ids]

            # Strict forward-projection & corridor discipline on locked terrains; Euclidean on free terrains
            lat_lim = torch.where(
                is_beam,
                torch.full_like(max_lat, float(VISION_BEAM_MAX_LAT_M)),
                torch.where(
                    is_stones,
                    torch.full_like(max_lat, float(VISION_STONES_MAX_LAT_M)),
                    torch.full_like(max_lat, float(VISION_CORRIDOR_MAX_LAT_M)),
                ),
            )
            req_fwd = torch.where(
                is_gap,
                torch.full_like(fwd_peak, float(VISION_GAP_PROMOTE_DIST_M)),
                torch.full_like(fwd_peak, float(VISION_TRAVERSE_PROMOTE_DIST_M)),
            )
            free_up = (max_dist >= float(VISION_TRAVERSE_PROMOTE_DIST_M)) & (~terminated)
            locked_up = (fwd_peak >= req_fwd) & (max_lat <= lat_lim) & (~terminated)
            move_up = torch.where(locked, locked_up, free_up)

            stalled = (cmd_dist >= 1.2) & (proj_dist < cmd_dist * float(VISION_STALL_DEMOTE_RATIO))
            move_down = (terminated | stalled) & (~move_up)

            # One-way climbs require grounded summit & forward advancement; box_up_down requires summit + drop-down past 4.35 m
            tracker = getattr(env, "_thunder_vision_climb_tracker", None)
            tile_h = getattr(terrain, "tile_wall_heights", None)
            if tracker is not None and tile_h is not None and bool((is_oneway_climb | is_box).any()):
                wh = tile_h[terrain.terrain_levels[ids], terrain.terrain_types[ids]].clamp_min(0.10)
                ratio = tracker.max_achieved_z[ids] / wh
                if bool(is_oneway_climb.any()):
                    climb_up = (
                        (tracker.summit_reached[ids] | (ratio >= float(VISION_CLIMB_PROMOTE_RATIO)))
                        & (fwd_peak >= 2.0)
                        & (max_lat <= float(VISION_CORRIDOR_MAX_LAT_M))
                        & (~terminated)
                    )
                    climb_down = (terminated | (ratio < float(VISION_CLIMB_DEMOTE_RATIO))) & (~climb_up)
                    move_up = torch.where(is_oneway_climb, climb_up, move_up)
                    move_down = torch.where(is_oneway_climb, climb_down, move_down)
                if bool(is_box.any()):
                    box_up = (
                        tracker.summit_reached[ids]
                        & (fwd_peak >= float(VISION_BOX_DOWN_PROMOTE_DIST_M))
                        & (max_lat <= float(VISION_CORRIDOR_MAX_LAT_M))
                        & (~terminated)
                    )
                    box_down = (terminated | (ratio < float(VISION_CLIMB_DEMOTE_RATIO)) | stalled) & (~box_up)
                    move_up = torch.where(is_box, box_up, move_up)
                    move_down = torch.where(is_box, box_down, move_down)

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


def pit_fall_termination(
    env,
    max_drop_m: float = VISION_PIT_FALL_DEPTH_M,
    pit_terrains: tuple[str, ...] = VISION_PIT_FALL_TERRAINS,
) -> torch.Tensor:
    """Terminate when falling into a gap, stepping-stone, pallet, or balance-beam chasm."""
    masks = get_terrain_masks(env)
    is_pit = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    for name in pit_terrains:
        if name in masks:
            is_pit |= masks[name]
    root_z = tensor(env.scene["robot"].data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    return is_pit & (root_z < (origin_z - float(max_drop_m)))


def bad_orientation_vision(env, limit_rad: float = VISION_BAD_ORIENTATION_LIMIT_RAD) -> torch.Tensor:
    """Allow aggressive dynamic pitch up to ~117 deg during high-platform rearing while rejecting flips."""
    gz = tensor(env.scene["robot"].data.projected_gravity_b)[:, 2]
    tilt = torch.acos((-gz).clamp(-1.0, 1.0))
    return tilt > float(limit_rad)


def corridor_deviation_termination(
    env,
    heading_grace_s: float = VISION_HEADING_GRACE_S,
    instant_heading_rad: float = VISION_INSTANT_HEADING_ERR_RAD,
    max_lateral_m: float = VISION_CORRIDOR_MAX_LAT_M,
    stones_lateral_m: float = VISION_STONES_MAX_LAT_M,
    beam_lateral_m: float = VISION_BEAM_MAX_LAT_M,
) -> torch.Tensor:
    """Terminate if the policy deliberately turns away (>55 deg sustained / >78 deg instant) or escapes laterally."""
    cmd_term = env.command_manager.get_term("base_velocity")
    active = cmd_term.heading_locked & (cmd_term.forward_proj < 4.8) & (env.episode_length_buf > 5)
    lat_lim = torch.where(
        cmd_term.is_beam,
        torch.full_like(cmd_term.abs_lateral, float(beam_lateral_m)),
        torch.where(
            cmd_term.is_stones,
            torch.full_like(cmd_term.abs_lateral, float(stones_lateral_m)),
            torch.full_like(cmd_term.abs_lateral, float(max_lateral_m)),
        ),
    )
    bad_heading = (cmd_term.heading_bad_time >= float(heading_grace_s)) | (
        cmd_term.heading_err_abs > float(instant_heading_rad)
    )
    escaped_lat = cmd_term.abs_lateral > lat_lim
    return active & (bad_heading | escaped_lat)


def vision_tile_exit_timeout(
    env,
    margin_m: float = VISION_TILE_EXIT_MARGIN_M,
) -> torch.Tensor:
    """Clean time-out truncation right before exiting the assigned 12x12 m tile so neighbor seams never poison grading."""
    gen = env.scene.terrain.cfg.terrain_generator
    xy = tensor(env.scene["robot"].data.root_pos_w)[:, :2]
    sz_cfg = tuple(float(v) for v in gen.size)
    key = (sz_cfg, float(margin_m), xy.device, xy.dtype)
    cache = getattr(env, "_thunder_vision_tile_exit_cache", None)
    if cache is None or cache[0] != key:
        half_limit = torch.tensor(
            [max(1.0, 0.5 * sz_cfg[0] - float(margin_m)), max(1.0, 0.5 * sz_cfg[1] - float(margin_m))],
            device=xy.device,
            dtype=xy.dtype,
        )
        try:
            env._thunder_vision_tile_exit_cache = (key, half_limit)
        except Exception:
            pass
    else:
        half_limit = cache[1]
    offset = (xy - env.scene.env_origins[:, :2]).abs()
    return (offset > half_limit).any(dim=1)


def parkour_stagnation_termination(
    env,
    timeout_s: float = VISION_STAGNATION_TIMEOUT_S,
) -> torch.Tensor:
    """Terminate if stalling in front of an obstacle or camping on a box without forward/climb progress."""
    cmd_term = env.command_manager.get_term("base_velocity")
    active = cmd_term.heading_locked & (cmd_term.forward_proj < 4.5)
    return active & (cmd_term.stagnation_time >= float(timeout_s))


def reset_vision_aligned(
    env,
    env_ids: torch.Tensor | slice | None,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cardinal_terrains: tuple[str, ...] = VISION_CARDINAL_ALIGNED_TERRAINS,
    beam_terrains: tuple[str, ...] = VISION_BEAM_ALIGNED_TERRAINS,
    cardinal_yaw_jitter_rad: float = VISION_CARDINAL_YAW_JITTER_RAD,
    beam_yaw_jitter_rad: float = VISION_BEAM_YAW_JITTER_RAD,
    parkour_xy_limit: float = 0.20,
    beam_xy_limit: float = 0.10,
) -> None:
    """Reset root pose with cardinal yaw alignment on parkour/stair rings and narrow balance beams."""
    asset = env.scene[asset_cfg.name]
    ids = env_indices(env_ids, env.num_envs, env.device)
    if ids.numel() == 0:
        return

    root_states = asset.data.default_root_state.torch[ids].clone()
    pose_ranges = torch.tensor(
        [pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]],
        device=asset.device,
    )
    pose_samples = math_utils.sample_uniform(
        pose_ranges[:, 0],
        pose_ranges[:, 1],
        (ids.numel(), 6),
        device=asset.device,
    )

    masks = get_assigned_terrain_masks(env)
    cardinal_m = torch.zeros(ids.numel(), device=asset.device, dtype=torch.bool)
    for name in cardinal_terrains:
        if name in masks:
            cardinal_m |= masks[name][ids]
    beam_m = torch.zeros(ids.numel(), device=asset.device, dtype=torch.bool)
    for name in beam_terrains:
        if name in masks:
            beam_m |= masks[name][ids]

    if bool(cardinal_m.any()):
        lim = float(parkour_xy_limit)
        pose_samples[cardinal_m, 0] = pose_samples[cardinal_m, 0].clamp(-lim, lim)
        pose_samples[cardinal_m, 1] = pose_samples[cardinal_m, 1].clamp(-lim, lim)
        pose_samples[:, 5] = snap_cardinal_yaw(pose_samples[:, 5], cardinal_m, cardinal_yaw_jitter_rad)

    if bool(beam_m.any()):
        lim_b = float(beam_xy_limit)
        pose_samples[beam_m, 0] = pose_samples[beam_m, 0].clamp(-lim_b, lim_b)
        pose_samples[beam_m, 1] = pose_samples[beam_m, 1].clamp(-lim_b, lim_b)
        pose_samples[:, 5] = snap_cardinal_yaw(pose_samples[:, 5], beam_m, beam_yaw_jitter_rad)

    positions = root_states[:, 0:3] + env.scene.env_origins[ids] + pose_samples[:, 0:3]
    orientation_delta = math_utils.quat_from_euler_xyz(
        pose_samples[:, 3],
        pose_samples[:, 4],
        pose_samples[:, 5],
    )
    orientations = math_utils.quat_mul(root_states[:, 3:7], orientation_delta)

    velocity_ranges = torch.tensor(
        [velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]],
        device=asset.device,
    )
    velocity_samples = math_utils.sample_uniform(
        velocity_ranges[:, 0],
        velocity_ranges[:, 1],
        (ids.numel(), 6),
        device=asset.device,
    )
    velocities = root_states[:, 7:13] + velocity_samples

    asset.write_root_pose_to_sim_index(
        root_pose=torch.cat([positions, orientations], dim=-1),
        env_ids=ids,
    )
    asset.write_root_velocity_to_sim_index(root_velocity=velocities, env_ids=ids)
