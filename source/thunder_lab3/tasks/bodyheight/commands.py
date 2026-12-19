"""Body-height & moving velocity command generators + terrain curriculum for Thunder-BodyHeight-v0."""
from __future__ import annotations

import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from go2_rl_lab.utils.terrains import get_assigned_terrain_masks, get_terrain_masks

from thunder_lab3.tasks.thunder.mdp.privileged import tensor
from thunder_lab3.tasks.thunder.mdp.terms import env_indices
from .config import (
    BODYHEIGHT_CLIMB_TERRAINS,
    BODYHEIGHT_CORRIDOR_STAIR_TERRAINS,
    BODYHEIGHT_PYRAMID_STAIR_TERRAINS,
    BODYHEIGHT_SLOPE_TERRAINS,
    BUMP_VEL_CAP,
    CLIMB_VEL_CAP,
    HEIGHT_BUMP_MAX_M,
    HEIGHT_BUMP_MIN_M,
    HEIGHT_CLIMB_MAX_M,
    HEIGHT_CLIMB_MIN_M,
    HEIGHT_DOCK_M,
    HEIGHT_RAMP_RATE_RANGE_MPS,
    HEIGHT_RESAMPLE_TIME_RANGE_S,
    HEIGHT_RESET_DOCK_START_PROB,
    HEIGHT_RESET_RAMP_RATE_RANGE_MPS,
    HEIGHT_SLOPE_MAX_M,
    HEIGHT_SLOPE_MIN_M,
    HEIGHT_STEP_JUMP_PROB,
    HEIGHT_UNEVEN_MAX_M,
    HEIGHT_UNEVEN_MIN_M,
    LOW_HEIGHT_ATTEN_START_M,
    LOW_HEIGHT_OOD_YAW_CMD_PROB,
    SLOPE_VEL_CAP,
    UNEVEN_VEL_CAP,
    VEL_BURST_MIN_ITER,
    VEL_BURST_PROB,
    VEL_CARVE_PROB,
    VEL_LONG_HOLD_PROB,
    VEL_LONG_HOLD_TIME_RANGE_S,
    VEL_LOW_SPEED_BAND_PROB,
    VEL_LOW_SPEED_RANGE_MPS,
    VEL_OMNI_PROB,
    VEL_PURE_LATERAL_PROB,
    VEL_PURE_YAW_PROB,
    VEL_RESAMPLE_TIME_RANGE_S,
    VEL_SPRINT_BAND_PROB,
    VEL_SPRINT_BAND_RANGE_MPS,
    VEL_STANDSTILL_PROB,
    VEL_STRAIGHT_PROB,
    current_flat_height_bounds,
    flat_level_difficulty_scales,
    hyper_sprint_gate,
    interpolate_velocity_ranges,
    low_height_velocity_caps,
)
from .mdp.rewards import get_bodyheight_ground_tracker


def _terrain_names_mask(env, names: tuple[str, ...]) -> torch.Tensor:
    """Use live (x, y) tile lookup so crossing an 8 m tile edge never misclassifies terrain."""
    masks = {}
    try:
        masks = get_terrain_masks(env)
    except Exception:
        try:
            masks = get_assigned_terrain_masks(env)
        except Exception:
            masks = {}
    if not masks:
        val = "flat" in names
        return torch.full((env.num_envs,), val, device=env.device, dtype=torch.bool)
    out = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    for name in names:
        if name in masks:
            out = out | masks[name]
    return out


def _is_flat_mask(env) -> torch.Tensor:
    return _terrain_names_mask(env, ("flat",))


def _is_bump_mask(env) -> torch.Tensor:
    return _terrain_names_mask(env, ("speed_bump",))


def _is_slope_mask(env) -> torch.Tensor:
    return _terrain_names_mask(env, BODYHEIGHT_SLOPE_TERRAINS)


def _is_climb_mask(env) -> torch.Tensor:
    return _terrain_names_mask(env, BODYHEIGHT_CLIMB_TERRAINS)


def _is_corridor_stair_mask(env) -> torch.Tensor:
    return _terrain_names_mask(env, BODYHEIGHT_CORRIDOR_STAIR_TERRAINS)


def _is_pyramid_stair_mask(env) -> torch.Tensor:
    return _terrain_names_mask(env, BODYHEIGHT_PYRAMID_STAIR_TERRAINS)


def _current_iter(env, num_steps_per_iter: int = 24) -> float:
    local = float(env.common_step_counter) / float(max(1, num_steps_per_iter))
    sched = getattr(env, "_thunder_curriculum_schedule", None)
    prior = int(sched.get("prior_updates", 0)) if sched else 0
    return float(prior) + local


class BodyHeightCommand(CommandTerm):
    """Rate-limited + step-jump body-height command generator (output [N, 1] in raw meters).

    Mirrors Brainstem's ``BodyHeightController`` slew-rate ramps while also training crisp
    step responses and terrain-safe height bounds (0.14-0.52 m flat, 0.24-0.50 m uneven).
    """

    cfg: "BodyHeightCommandCfg"

    def __init__(self, cfg: "BodyHeightCommandCfg", env):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self._current_h = torch.full((n, 1), HEIGHT_DOCK_M, device=dev)
        self._prev_h = torch.full((n,), HEIGHT_DOCK_M, device=dev)
        self.target_height = torch.full((n,), HEIGHT_DOCK_M, device=dev)
        self.ramp_rate_mps = torch.full((n,), 0.20, device=dev)
        self.cmd_rate_mps = torch.zeros(n, device=dev)
        self.is_transitioning = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ep_height_err_sum = torch.zeros(n, device=dev)
        self.ep_height_err_steps = torch.zeros(n, device=dev)
        self.ep_wedge_err_sum = torch.zeros(n, device=dev)
        self.ep_wedge_err_steps = torch.zeros(n, device=dev)
        self._in_reset = False

        self.metrics["error_abs_m"] = torch.zeros(n, device=dev)
        self.metrics["bias_signed_m"] = torch.zeros(n, device=dev)
        self.metrics["error_p95_m"] = torch.zeros(n, device=dev)
        self.metrics["error_ultra_low_abs_m"] = torch.zeros(n, device=dev)
        self.metrics["error_low_abs_m"] = torch.zeros(n, device=dev)
        self.metrics["error_mid_abs_m"] = torch.zeros(n, device=dev)
        self.metrics["error_high_abs_m"] = torch.zeros(n, device=dev)
        self.metrics["cmd_mean_m"] = torch.full((n,), HEIGHT_DOCK_M, device=dev)
        self.metrics["actual_mean_m"] = torch.full((n,), HEIGHT_DOCK_M, device=dev)

    @property
    def command(self) -> torch.Tensor:
        return self._current_h

    def _sample_targets(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k = len(ids)
        dev = self.device
        if self.cfg.fixed_curriculum_iteration is not None:
            it = float(self.cfg.fixed_curriculum_iteration)
        else:
            it = _current_iter(self._env, self.cfg.num_steps_per_iter)
        flat_lo, flat_hi = current_flat_height_bounds(it)
        is_flat = _is_flat_mask(self._env)[ids]
        is_bump = _is_bump_mask(self._env)[ids]
        is_slope = _is_slope_mask(self._env)[ids]
        is_climb = _is_climb_mask(self._env)[ids]

        lo = torch.where(
            is_flat,
            flat_lo,
            torch.where(
                is_bump,
                HEIGHT_BUMP_MIN_M,
                torch.where(is_climb, HEIGHT_CLIMB_MIN_M, torch.where(is_slope, HEIGHT_SLOPE_MIN_M, HEIGHT_UNEVEN_MIN_M)),
            ),
        )
        hi = torch.where(
            is_flat,
            flat_hi,
            torch.where(
                is_bump,
                HEIGHT_BUMP_MAX_M,
                torch.where(is_climb, HEIGHT_CLIMB_MAX_M, torch.where(is_slope, HEIGHT_SLOPE_MAX_M, HEIGHT_UNEVEN_MAX_M)),
            ),
        )

        u = torch.rand(k, device=dev)
        r = torch.rand(k, device=dev)
        # v0.5.1 balanced low/mid/high flat coverage (zero 0.25 m dock pile-up) + 65% low-stance focus on speed_bump (0.13-0.25 m)
        span = (hi - lo).clamp_min(0.01)
        ulow_band = lo + r * torch.minimum(torch.full_like(lo, 0.07), span)  # 0.08-0.15 m on flat
        trans_lo = torch.full_like(lo, 0.15).clamp(lo, hi)
        trans_hi = torch.full_like(hi, 0.25).clamp(lo, hi)
        trans_band = trans_lo + r * (trans_hi - trans_lo).clamp_min(0.0)
        high_band = hi - r * torch.minimum(torch.full_like(hi, 0.06), span)
        unif = lo + r * span
        dock_raw = (HEIGHT_DOCK_M - 0.01 + 0.02 * r).clamp(lo, hi)
        dock_band = torch.where(hi >= 0.40, dock_raw, unif)

        std_target = torch.where(
            u < 0.24,
            ulow_band,
            torch.where(
                u < 0.46,
                trans_band,
                torch.where(u < 0.58, high_band, torch.where(u < 0.72, dock_band, unif)),
            ),
        )
        bump_low = lo + r * (torch.full_like(hi, 0.25).clamp(lo, hi) - lo).clamp_min(0.01)
        bump_hi = torch.full_like(lo, 0.25).clamp(lo, hi) + r * (hi - torch.full_like(lo, 0.25).clamp(lo, hi)).clamp_min(0.01)
        bump_target = torch.where(u < 0.65, bump_low, bump_hi)
        # v0.5.2 slope stance balance: 30% low (0.20-0.28 m), 35% mid (0.28-0.40 m), 35% tall (0.40-0.50 m)
        slope_low_hi = torch.full_like(hi, 0.28).clamp(lo, hi)
        slope_mid_hi = torch.full_like(hi, 0.40).clamp(lo, hi)
        slope_low = lo + r * (slope_low_hi - lo).clamp_min(0.01)
        slope_mid = slope_low_hi + r * (slope_mid_hi - slope_low_hi).clamp_min(0.01)
        slope_tall = slope_mid_hi + r * (hi - slope_mid_hi).clamp_min(0.01)
        slope_target = torch.where(u < 0.30, slope_low, torch.where(u < 0.65, slope_mid, slope_tall))
        climb_target = torch.where(u < 0.55, dock_band, unif)
        target = torch.where(
            is_climb,
            climb_target,
            torch.where(is_bump, bump_target, torch.where(is_slope, slope_target, std_target)),
        )
        return target.clamp(lo, hi), lo, hi

    def reset(self, env_ids=None):
        ids = env_indices(env_ids, self.num_envs, self.device)
        self.ep_height_err_sum[ids] = 0.0
        self.ep_height_err_steps[ids] = 0.0
        self.ep_wedge_err_sum[ids] = 0.0
        self.ep_wedge_err_steps[ids] = 0.0
        self._in_reset = True
        try:
            res = super().reset(ids)
            self._prev_h[ids] = self._current_h[ids, 0]
            return res
        finally:
            self._in_reset = False

    def _resample_command(self, env_ids):
        ids = env_indices(env_ids, self.num_envs, self.device)
        if not len(ids):
            return
        k = len(ids)
        dev = self.device

        if self.cfg.play_mode == "showcase":
            self._apply_showcase(ids)
            return

        target, lo, hi = self._sample_targets(ids)
        self.target_height[ids] = target

        is_reset = torch.full((k,), bool(self._in_reset), dtype=torch.bool, device=dev) | (
            self._env.episode_length_buf[ids] == 0
        )

        # Reset behavior: 55% start from standard X-pose dock height (0.46 m) on flat/uneven; 100% dock-start & no step-jumps on stairs/curbs/boxes.
        is_climb_ids = _is_climb_mask(self._env)[ids]
        dock_start = is_reset & (is_climb_ids | (torch.rand(k, device=dev) < float(self.cfg.reset_dock_start_prob)))
        step_jump = (~dock_start) & (~is_climb_ids) & (torch.rand(k, device=dev) < float(self.cfg.step_jump_prob))

        r_lo, r_hi = self.cfg.ramp_rate_range_mps
        rr_lo, rr_hi = self.cfg.reset_ramp_rate_range_mps
        # Scale flat height-ramp ceiling progressively with flat terrain level L0 (0.32 m/s) -> L9 (0.65 m/s)
        terrain = getattr(getattr(self._env, "scene", None), "terrain", None)
        levels = getattr(terrain, "terrain_levels", None)
        if levels is not None:
            _, flat_max_ramp, _ = flat_level_difficulty_scales(levels[ids])
            is_flat = _is_flat_mask(self._env)[ids]
            eff_r_hi = torch.where(is_flat, flat_max_ramp.to(dtype=target.dtype), torch.full_like(target, float(r_hi)))
        else:
            eff_r_hi = torch.full_like(target, float(r_hi))
        mid_rate = r_lo + (eff_r_hi - r_lo).clamp_min(0.05) * torch.rand(k, device=dev)
        rst_rate = rr_lo + (torch.minimum(eff_r_hi, torch.full_like(eff_r_hi, float(rr_hi))) - rr_lo).clamp_min(0.05) * torch.rand(k, device=dev)
        self.ramp_rate_mps[ids] = torch.where(is_reset, rst_rate, mid_rate)

        cur = self._current_h[ids, 0]
        dock_val = torch.full_like(cur, HEIGHT_DOCK_M).clamp(lo, hi)
        # On episode reset, ALWAYS start cleanly from dock_val (if dock_start) or fresh target (no cross-episode leak!)
        reset_cur = torch.where(dock_start, dock_val, target)
        mid_cur = torch.where(step_jump, target, cur.clamp(lo, hi))
        new_cur = torch.where(is_reset, reset_cur, mid_cur)
        self._current_h[ids, 0] = new_cur

    def _apply_showcase(self, ids: torch.Tensor):
        """Cinematic showcase: 0.46 -> 0.08 slammed supercar -> 0.52 tall -> 0.09 duck+spin -> 0.46."""
        t = self._env.episode_length_buf[ids].float() * float(self._env.step_dt)
        tgt = torch.full_like(t, HEIGHT_DOCK_M)
        tgt = torch.where((t >= 1.5) & (t < 6.5), 0.08, tgt)
        tgt = torch.where((t >= 6.5) & (t < 11.0), 0.52, tgt)
        tgt = torch.where((t >= 11.0) & (t < 16.5), 0.09, tgt)
        tgt = torch.where(t >= 16.5, HEIGHT_DOCK_M, tgt)
        self.target_height[ids] = tgt
        self.ramp_rate_mps[ids] = 0.28
        is_reset = self._env.episode_length_buf[ids] == 0
        if bool(is_reset.any()):
            self._current_h[ids[is_reset], 0] = HEIGHT_DOCK_M

    def _update_command(self):
        if self.cfg.play_mode == "showcase":
            self._apply_showcase(torch.arange(self.num_envs, device=self.device, dtype=torch.long))
        else:
            # Enforce live terrain height bounds on terrain crossing so flat low-crouch smoothly ramps up on uneven tiles
            it = float(self.cfg.fixed_curriculum_iteration) if self.cfg.fixed_curriculum_iteration is not None else _current_iter(self._env, self.cfg.num_steps_per_iter)
            flat_lo, flat_hi = current_flat_height_bounds(it)
            is_flat = _is_flat_mask(self._env)
            is_bump = _is_bump_mask(self._env)
            is_slope = _is_slope_mask(self._env)
            is_climb = _is_climb_mask(self._env)
            lo = torch.where(
                is_flat,
                flat_lo,
                torch.where(
                    is_bump,
                    HEIGHT_BUMP_MIN_M,
                    torch.where(is_climb, HEIGHT_CLIMB_MIN_M, torch.where(is_slope, HEIGHT_SLOPE_MIN_M, HEIGHT_UNEVEN_MIN_M)),
                ),
            )
            hi = torch.where(
                is_flat,
                flat_hi,
                torch.where(
                    is_bump,
                    HEIGHT_BUMP_MAX_M,
                    torch.where(is_climb, HEIGHT_CLIMB_MAX_M, torch.where(is_slope, HEIGHT_SLOPE_MAX_M, HEIGHT_UNEVEN_MAX_M)),
                ),
            )
            self.target_height = self.target_height.clamp(lo, hi)
        dt = float(self._env.step_dt)
        old_h = self._current_h[:, 0]
        max_step = self.ramp_rate_mps * dt
        diff = self.target_height - old_h
        delta = torch.clamp(diff, -max_step, max_step)
        new_h = old_h + delta
        self._current_h[:, 0] = new_h
        # Compute effective rate against _prev_h so step-jumps also report true height rate for vz/regen/transient guards
        eff_delta = (new_h - self._prev_h).clamp(-0.60 * dt, 0.60 * dt)
        self.cmd_rate_mps = eff_delta / max(dt, 1.0e-6)
        self._prev_h = new_h.clone()
        self.is_transitioning = (torch.abs(self.target_height - new_h) > 0.005) | (self.cmd_rate_mps.abs() > 0.04)

    def _update_metrics(self):
        h_actual, active = get_bodyheight_ground_tracker(self._env).update(self._env)
        h_cmd = self._current_h[:, 0]
        signed_err = h_actual - h_cmd
        abs_err = torch.abs(signed_err)
        err = torch.where(active, abs_err, torch.zeros_like(h_cmd))
        self.ep_height_err_sum += err
        self.ep_height_err_steps += active.to(dtype=err.dtype)
        wedge_m = getattr(self._env, "_bh_last_track_wedge_m", None)
        if wedge_m is not None and wedge_m.shape == h_cmd.shape:
            self.ep_wedge_err_sum += wedge_m.to(dtype=err.dtype)
            self.ep_wedge_err_steps += 1.0

        act_f = active.to(dtype=err.dtype)
        act_cnt = act_f.sum().clamp_min(1.0)
        self.metrics["error_abs_m"][:] = (abs_err * act_f).sum() / act_cnt
        self.metrics["bias_signed_m"][:] = (signed_err * act_f).sum() / act_cnt
        if bool(active.any()):
            self.metrics["error_p95_m"][:] = torch.quantile(abs_err[active], 0.95)
        else:
            self.metrics["error_p95_m"][:] = 0.0

        # Non-overlapping height bands weighted strictly over active valid rays (no zero dilution)
        ulow_m = active & (h_cmd < 0.15)
        low_m = active & (h_cmd >= 0.15) & (h_cmd < 0.23)
        mid_m = active & (h_cmd >= 0.23) & (h_cmd <= 0.42)
        high_m = active & (h_cmd > 0.42)
        for key, mask in (
            ("error_ultra_low_abs_m", ulow_m),
            ("error_low_abs_m", low_m),
            ("error_mid_abs_m", mid_m),
            ("error_high_abs_m", high_m),
        ):
            cnt = mask.sum().clamp_min(1)
            band_mean = (abs_err * mask.to(err.dtype)).sum() / cnt
            self.metrics[key][:] = band_mean
        self.metrics["cmd_mean_m"] = h_cmd
        self.metrics["actual_mean_m"] = h_actual


@configclass
class BodyHeightCommandCfg(CommandTermCfg):
    class_type: type = BodyHeightCommand
    resampling_time_range: tuple[float, float] = HEIGHT_RESAMPLE_TIME_RANGE_S
    ramp_rate_range_mps: tuple[float, float] = HEIGHT_RAMP_RATE_RANGE_MPS
    reset_ramp_rate_range_mps: tuple[float, float] = HEIGHT_RESET_RAMP_RATE_RANGE_MPS
    step_jump_prob: float = HEIGHT_STEP_JUMP_PROB
    reset_dock_start_prob: float = HEIGHT_RESET_DOCK_START_PROB
    num_steps_per_iter: int = 24
    fixed_curriculum_iteration: float | None = None
    play_mode: str | None = None
    debug_vis: bool = False


class BodyHeightVelocityCommand(CommandTerm):
    """Omni-directional moving velocity command generator coupled with body-height safety caps."""

    cfg: "BodyHeightVelocityCommandCfg"

    def __init__(self, cfg: "BodyHeightVelocityCommandCfg", env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        n, dev = self.num_envs, self.device
        self._cmd = torch.zeros((n, 3), device=dev)
        self._raw_cmd = torch.zeros((n, 3), device=dev)
        self.projected_move_distance = torch.zeros(n, device=dev)
        self.commanded_move_distance = torch.zeros(n, device=dev)
        self.commanded_yaw_angle = torch.zeros(n, device=dev)
        self.achieved_yaw_angle = torch.zeros(n, device=dev)
        self.ep_hyper_steps = torch.zeros(n, device=dev)
        self.transient_timer = torch.zeros(n, device=dev)
        self._prev_cmd = torch.zeros((n, 3), device=dev)
        self._low_yaw_overspeed_obs = torch.zeros(n, device=dev, dtype=torch.bool)
        self._all_ids = torch.arange(n, device=dev, dtype=torch.long)

        self.metrics["error_vel_xy"] = torch.zeros(n, device=dev)
        self.metrics["error_vel_yaw"] = torch.zeros(n, device=dev)
        self.metrics["error_wz_active"] = torch.zeros(n, device=dev)
        self.metrics["wz_ratio_active"] = torch.zeros(n, device=dev)
        self.metrics["pure_yaw_ratio"] = torch.zeros(n, device=dev)
        self.metrics["carve_yaw_ratio"] = torch.zeros(n, device=dev)
        self.metrics["strafe_ratio_active"] = torch.zeros(n, device=dev)
        self.metrics["speed_curriculum_iter"] = torch.zeros(n, device=dev)

    @property
    def command(self) -> torch.Tensor:
        return self._cmd

    def _current_iteration(self) -> float:
        if self.cfg.fixed_curriculum_iteration is not None:
            return float(self.cfg.fixed_curriculum_iteration)
        return _current_iter(self._env, self.cfg.num_steps_per_iter)

    def _apply_height_and_terrain_caps(self, ids: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        is_flat = _is_flat_mask(self._env)[ids]
        is_bump = _is_bump_mask(self._env)[ids]
        is_slope = _is_slope_mask(self._env)[ids]
        is_climb = _is_climb_mask(self._env)[ids]
        is_corridor = _is_corridor_stair_mask(self._env)[ids]
        out = raw.clone()
        # Terrain caps (speed_bump capped to [-2.4, 3.4] m/s; L6+ steep slopes capped to [-1.8, 2.5] m/s for regen safety)
        terrain = getattr(getattr(self._env, "scene", None), "terrain", None)
        levels = getattr(terrain, "terrain_levels", None)
        steep_slope = is_slope & (levels[ids] >= 6) if levels is not None else torch.zeros_like(is_slope)
        sl_vx_lo = torch.where(steep_slope, -1.8, float(SLOPE_VEL_CAP["lin_vel_x"][0]))
        sl_vx_hi = torch.where(steep_slope, 2.5, float(SLOPE_VEL_CAP["lin_vel_x"][1]))
        vx_lo = torch.where(
            is_flat,
            -10.0,
            torch.where(
                is_bump,
                BUMP_VEL_CAP["lin_vel_x"][0],
                torch.where(
                    is_corridor,
                    0.0,
                    torch.where(
                        is_climb,
                        CLIMB_VEL_CAP["lin_vel_x"][0],
                        torch.where(is_slope, sl_vx_lo, UNEVEN_VEL_CAP["lin_vel_x"][0]),
                    ),
                ),
            ),
        )
        vx_hi = torch.where(
            is_flat,
            10.0,
            torch.where(
                is_bump,
                BUMP_VEL_CAP["lin_vel_x"][1],
                torch.where(
                    is_climb,
                    CLIMB_VEL_CAP["lin_vel_x"][1],
                    torch.where(is_slope, sl_vx_hi, UNEVEN_VEL_CAP["lin_vel_x"][1]),
                ),
            ),
        )
        vy_hi = torch.where(
            is_flat,
            10.0,
            torch.where(
                is_bump,
                BUMP_VEL_CAP["lin_vel_y"][1],
                torch.where(
                    is_corridor,
                    0.0,
                    torch.where(
                        is_climb,
                        CLIMB_VEL_CAP["lin_vel_y"][1],
                        torch.where(is_slope, SLOPE_VEL_CAP["lin_vel_y"][1], UNEVEN_VEL_CAP["lin_vel_y"][1]),
                    ),
                ),
            ),
        )
        wz_hi = torch.where(
            is_flat,
            10.0,
            torch.where(
                is_bump,
                BUMP_VEL_CAP["ang_vel_yaw"][1],
                torch.where(
                    is_corridor,
                    0.25,
                    torch.where(
                        is_climb,
                        CLIMB_VEL_CAP["ang_vel_yaw"][1],
                        torch.where(is_slope, SLOPE_VEL_CAP["ang_vel_yaw"][1], UNEVEN_VEL_CAP["ang_vel_yaw"][1]),
                    ),
                ),
            ),
        )
        out[:, 0] = out[:, 0].clamp(vx_lo, vx_hi)
        out[:, 1] = out[:, 1].clamp(-vy_hi, vy_hi)
        out[:, 2] = out[:, 2].clamp(-wz_hi, wz_hi)

        # Flat terrain-level speed scaling (L0 = 0.65x -> L9 = 1.00x full 4.2 m/s pure-wheel sprint)
        if levels is not None and self.cfg.play_mode is None:
            flat_speed_scale, _, _ = flat_level_difficulty_scales(levels[ids])
            scale_t = torch.where(is_flat, flat_speed_scale.to(dtype=out.dtype), torch.ones_like(out[:, 0]))
            out = out * scale_t.unsqueeze(1)

        # Low-crouch height-aware kinematic attenuation (keeps forward drive brisk while capping lateral splay)
        if getattr(self._env, "command_manager", None) is not None and "body_height" in getattr(
            self._env.command_manager, "_terms", {}
        ):
            h_cmd = self._env.command_manager.get_command("body_height")[ids, 0]
            h_vx, h_vy, h_wz = low_height_velocity_caps(h_cmd)
            out[:, 0] = out[:, 0].clamp(-h_vx, h_vx)
            out[:, 1] = out[:, 1].clamp(-h_vy, h_vy)
            clamped_wz = out[:, 2].clamp(-h_wz, h_wz)
            if self.cfg.play_mode is None and float(LOW_HEIGHT_OOD_YAW_CMD_PROB) > 0.0:
                keep_raw_wz = is_flat & self._low_yaw_overspeed_obs[ids]
                out[:, 2] = torch.where(keep_raw_wz, out[:, 2].clamp(-2.0, 2.0), clamped_wz)
            else:
                out[:, 2] = clamped_wz
        return out

    def reset(self, env_ids=None):
        ids = env_indices(env_ids, self.num_envs, self.device)
        self.projected_move_distance[ids] = 0.0
        self.commanded_move_distance[ids] = 0.0
        self.commanded_yaw_angle[ids] = 0.0
        self.achieved_yaw_angle[ids] = 0.0
        self.ep_hyper_steps[ids] = 0.0
        self.transient_timer[ids] = 0.0
        # Zero _cmd & _raw_cmd before super().reset so step-0 burst sampling never inherits stale episode velocity
        self._cmd[ids] = 0.0
        self._raw_cmd[ids] = 0.0
        self._prev_cmd[ids] = 0.0
        self._low_yaw_overspeed_obs[ids] = False
        return super().reset(ids)

    def _resample_command(self, env_ids):
        ids = env_indices(env_ids, self.num_envs, self.device)
        if not len(ids):
            return
        k = len(ids)
        dev = self.device
        it = self._current_iteration()
        ranges = interpolate_velocity_ranges(it)

        if self.cfg.play_mode == "showcase":
            self._apply_showcase(ids)
            return

        vx_lo, vx_hi = ranges["lin_vel_x"]
        vy_lo, vy_hi = ranges["lin_vel_y"]
        wz_lo, wz_hi = ranges["ang_vel_yaw"]

        cmd = torch.zeros((k, 3), device=dev)
        u = torch.rand(k, device=dev)
        p0 = VEL_STANDSTILL_PROB
        p1 = p0 + VEL_PURE_YAW_PROB
        p2 = p1 + VEL_PURE_LATERAL_PROB
        p3 = p2 + VEL_STRAIGHT_PROB
        p4 = p3 + VEL_CARVE_PROB
        p5 = p4 + VEL_OMNI_PROB

        is_still = u < p0
        is_yaw = (u >= p0) & (u < p1)
        is_lat = (u >= p1) & (u < p2)
        is_str = (u >= p2) & (u < p3)
        is_carve = (u >= p3) & (u < p4)
        is_omni = (u >= p4) & (u < p5)
        # Boost pure-yaw sampling on flat low-stance (<0.22 m) without starving carving or tall lateral strafing
        if getattr(self._env, "command_manager", None) is not None and "body_height" in getattr(
            self._env.command_manager, "_terms", {}
        ):
            is_flat_ids = _is_flat_mask(self._env)[ids]
            h_cur = self._env.command_manager.get_command("body_height")[ids, 0]
            boost_low_yaw = is_flat_ids & (h_cur < 0.22) & (~is_yaw) & (~is_str) & (~is_carve) & (torch.rand(k, device=dev) < 0.25)
            is_yaw = is_yaw | boost_low_yaw
            is_still = is_still & (~boost_low_yaw)
            is_lat = is_lat & (~boost_low_yaw)
            is_omni = is_omni & (~boost_low_yaw)
        # On flat ground, aggressive burst frequency ramps smoothly with flat terrain level L0 (10%) -> L9 (18%)
        terrain = getattr(getattr(self._env, "scene", None), "terrain", None)
        levels = getattr(terrain, "terrain_levels", None)
        if levels is not None and it >= VEL_BURST_MIN_ITER:
            _, _, flat_burst_p = flat_level_difficulty_scales(levels[ids])
            is_flat = _is_flat_mask(self._env)[ids]
            eff_burst_p = torch.where(is_flat, flat_burst_p, torch.full((k,), float(VEL_BURST_PROB), device=dev))
            is_burst = (u >= p5) & (~is_yaw) & (torch.rand(k, device=dev) < (eff_burst_p / max(float(VEL_BURST_PROB), 1e-6)).clamp(0.0, 1.0))
            is_omni = is_omni | ((u >= p5) & (~is_yaw) & (~is_burst))
        else:
            is_burst = (u >= p5) & (~is_yaw) & (it >= VEL_BURST_MIN_ITER)
            is_omni = is_omni | ((u >= p5) & (~is_yaw) & (it < VEL_BURST_MIN_ITER))

        if bool(is_yaw.any()):
            n_y = int(is_yaw.sum().item())
            sign = torch.where(torch.rand(n_y, device=dev) < 0.5, -1.0, 1.0)
            # Sample up to 2.0 rad/s raw (clamped by low_height_velocity_caps except on 25% OOD-stick envs)
            raw_wz_hi = max(float(wz_hi), 2.0)
            mag = 0.30 + (raw_wz_hi - 0.30) * torch.rand(n_y, device=dev)
            cmd[is_yaw, 2] = sign * mag

        if bool(is_lat.any()):
            n_l = int(is_lat.sum().item())
            sign = torch.where(torch.rand(n_l, device=dev) < 0.5, -1.0, 1.0)
            mag = 0.20 + (vy_hi - 0.20) * torch.rand(n_l, device=dev)
            cmd[is_lat, 1] = sign * mag

        if bool(is_str.any()):
            n_s = int(is_str.sum().item())
            u_s = torch.rand(n_s, device=dev)
            low_b = u_s < VEL_LOW_SPEED_BAND_PROB
            sprint_b = (u_s >= VEL_LOW_SPEED_BAND_PROB) & (u_s < (VEL_LOW_SPEED_BAND_PROB + VEL_SPRINT_BAND_PROB))
            sign = torch.where(torch.rand(n_s, device=dev) < 0.5, -1.0, 1.0)
            lo_s, hi_s = VEL_LOW_SPEED_RANGE_MPS
            low_v = sign * (lo_s + (hi_s - lo_s) * torch.rand(n_s, device=dev))
            # High-speed straight hyper-sprint band (3.6..6.5 m/s, 90% fwd / 10% fast reverse)
            sp_lo = min(float(VEL_SPRINT_BAND_RANGE_MPS[0]), float(vx_hi))
            sp_hi = max(sp_lo, min(float(VEL_SPRINT_BAND_RANGE_MPS[1]), float(vx_hi)))
            sp_fwd = torch.rand(n_s, device=dev) < 0.90
            sp_fwd_v = sp_lo + (sp_hi - sp_lo) * torch.rand(n_s, device=dev)
            rev_lo = min(1.8, -float(vx_lo))
            rev_hi = max(rev_lo, -float(vx_lo))
            sp_rev_v = -(rev_lo + (rev_hi - rev_lo) * torch.rand(n_s, device=dev))
            sprint_v = torch.where(sp_fwd, sp_fwd_v, sp_rev_v)
            full_v = vx_lo + (vx_hi - vx_lo) * torch.rand(n_s, device=dev)
            cmd[is_str, 0] = torch.where(low_b, low_v, torch.where(sprint_b, sprint_v, full_v))

        if bool(is_carve.any()):
            # Dedicated pure rolling curve mode (vx <= 3.4 m/s, vy = 0, wz != 0) preventing unphysical 6 m/s lateral rollover
            n_c = int(is_carve.sum().item())
            carve_vx_hi = min(float(vx_hi), 3.4)
            fwd_c = torch.rand(n_c, device=dev) < 0.85
            vx_fwd = 0.65 + max(carve_vx_hi - 0.65, 0.2) * torch.rand(n_c, device=dev)
            vx_rev = -(0.50 + max(-vx_lo - 0.50, 0.2) * torch.rand(n_c, device=dev))
            cmd[is_carve, 0] = torch.where(fwd_c, vx_fwd, vx_rev).clamp(vx_lo, carve_vx_hi)
            wz_sign = torch.where(torch.rand(n_c, device=dev) < 0.5, -1.0, 1.0)
            wz_max_c = min(float(wz_hi), 1.40)
            wz_mag = 0.30 + max(wz_max_c - 0.30, 0.1) * torch.rand(n_c, device=dev)
            cmd[is_carve, 2] = wz_sign * wz_mag

        if bool(is_omni.any()):
            n_o = int(is_omni.sum().item())
            omni_vx_hi = min(float(vx_hi), 3.0)
            cmd[is_omni, 0] = vx_lo + (omni_vx_hi - vx_lo) * torch.rand(n_o, device=dev)
            cmd[is_omni, 1] = vy_lo + (vy_hi - vy_lo) * torch.rand(n_o, device=dev)
            cmd[is_omni, 2] = wz_lo + (wz_hi - wz_lo) * torch.rand(n_o, device=dev)

        # Long-distance endurance hold: 45% of straight, pure-carve & standstill resamples hold steady for 12-24 s
        # with coupled constant body-height hold so slow hip/wheel-track creep is directly exposed & eliminated!
        long_cand = (is_str | is_carve | is_still) & (~is_burst)
        long_mask = long_cand & (torch.rand(k, device=dev) < float(VEL_LONG_HOLD_PROB))
        if bool(long_mask.any()):
            l_idx = ids[long_mask]
            lo_t, hi_t = VEL_LONG_HOLD_TIME_RANGE_S
            hold_s = lo_t + (hi_t - lo_t) * torch.rand(len(l_idx), device=dev)
            self.time_left[l_idx] = hold_s
            if getattr(self._env, "command_manager", None) is not None and "body_height" in getattr(
                self._env.command_manager, "_terms", {}
            ):
                h_term = self._env.command_manager.get_term("body_height")
                if getattr(h_term, "time_left", None) is not None:
                    h_term.time_left[l_idx] = torch.maximum(h_term.time_left[l_idx], hold_s)

        if bool(is_burst.any()):
            b_idx = ids[is_burst]
            prev = self._cmd[b_idx]
            n_b = len(b_idx)
            mode = torch.rand(n_b, device=dev)
            b_cmd = torch.zeros((n_b, 3), device=dev)
            # 5 real-world rapid-switching regimes:
            #   0.00-0.28: Hard E-Stop -> 0
            #   0.28-0.50: Hard vx Reversal (+vx <-> -vx)
            #   0.50-0.68: Snap Launch (0 -> 1.4..3.0 m/s)
            #   0.68-0.84: Gear-Shift Speed Switch (fast <-> slow creep)
            #   0.84-1.00: Yaw Snap / Yaw Reversal (+wz <-> -wz or 0 -> +-1.0..2.0 rad/s)
            rev = (mode >= 0.28) & (mode < 0.50)
            launch = (mode >= 0.50) & (mode < 0.68)
            shift = (mode >= 0.68) & (mode < 0.84)
            yaw_burst = mode >= 0.84

            if bool(rev.any()):
                n_r = int(rev.sum().item())
                rev_vx = torch.where(
                    prev[rev, 0].abs() >= 0.4,
                    -prev[rev, 0],
                    torch.where(torch.rand(n_r, device=dev) < 0.5, -1.6, 1.6),
                )
                b_cmd[rev, 0] = rev_vx.clamp(vx_lo, vx_hi)
            if bool(launch.any()):
                n_la = int(launch.sum().item())
                sign_la = torch.where(torch.rand(n_la, device=dev) < 0.85, 1.0, -1.0)
                mag_la = 1.8 + (max(vx_hi - 1.8, 0.2)) * torch.rand(n_la, device=dev)
                b_cmd[launch, 0] = (sign_la * mag_la).clamp(vx_lo, vx_hi)
            if bool(shift.any()):
                n_sh = int(shift.sum().item())
                was_fast = prev[shift, 0].abs() >= 1.3
                slow_sign = torch.where(
                    prev[shift, 0].abs() > 0.1,
                    torch.sign(prev[shift, 0]),
                    torch.ones(n_sh, device=dev, dtype=prev.dtype),
                )
                slow_v = slow_sign * (0.30 + 0.45 * torch.rand(n_sh, device=dev, dtype=prev.dtype))
                fast_sign = torch.where(torch.rand(n_sh, device=dev) < 0.75, 1.0, -1.0)
                fast_v = fast_sign * (1.8 + max(vx_hi - 1.8, 0.2) * torch.rand(n_sh, device=dev))
                b_cmd[shift, 0] = torch.where(was_fast, slow_v, fast_v).clamp(vx_lo, vx_hi)
            if bool(yaw_burst.any()):
                n_yb = int(yaw_burst.sum().item())
                has_wz = prev[yaw_burst, 2].abs() >= 0.4
                snap_sign = torch.where(torch.rand(n_yb, device=dev) < 0.5, -1.0, 1.0)
                snap_mag = 1.0 + max(wz_hi - 1.0, 0.2) * torch.rand(n_yb, device=dev)
                b_cmd[yaw_burst, 2] = torch.where(has_wz, -prev[yaw_burst, 2], snap_sign * snap_mag).clamp(wz_lo, wz_hi)
            cmd[is_burst] = b_cmd
            # Brisk 1.2-2.4 s hold cadence so policy trains dense back-to-back speed & direction switches
            self.time_left[b_idx] = 1.2 + 1.2 * torch.rand(n_b, device=dev)

        # Dedicated realistic climbing velocity profiles strictly on stairs, curbs, and discrete boxes
        # (leaves flat and all 8 original mild uneven terrains 100% untouched!).
        is_corridor = _is_corridor_stair_mask(self._env)[ids]
        is_pyramid = _is_pyramid_stair_mask(self._env)[ids]
        is_climb_other = _is_climb_mask(self._env)[ids] & (~is_corridor) & (~is_pyramid)
        if bool(is_corridor.any()):
            n_cs = int(is_corridor.sum().item())
            u_cs = torch.rand(n_cs, device=dev)
            c_cmd = torch.zeros((n_cs, 3), device=dev)
            ep_mature = self._env.episode_length_buf[ids[is_corridor]] > 80
            is_cs_stop = (u_cs >= 0.95) & ep_mature
            is_cs_steer = (u_cs >= 0.85) & (~is_cs_stop)
            c_cmd[:, 0] = torch.where(
                is_cs_stop,
                torch.zeros(n_cs, device=dev),
                0.40 + 0.75 * torch.rand(n_cs, device=dev),
            )
            wz_cs_sign = torch.where(torch.rand(n_cs, device=dev) < 0.5, -1.0, 1.0)
            c_cmd[:, 2] = torch.where(
                is_cs_steer,
                wz_cs_sign * (0.10 + 0.15 * torch.rand(n_cs, device=dev)),
                torch.zeros(n_cs, device=dev),
            )
            cmd[is_corridor] = c_cmd
        if bool(is_pyramid.any()):
            n_ps = int(is_pyramid.sum().item())
            u_ps = torch.rand(n_ps, device=dev)
            p_cmd = torch.zeros((n_ps, 3), device=dev)
            ps_str = u_ps < 0.75
            ps_crv = (u_ps >= 0.75) & (u_ps < 0.90)
            ps_yaw = (u_ps >= 0.90) & (u_ps < 0.95)
            p_cmd[ps_str, 0] = 0.40 + 0.85 * torch.rand(int(ps_str.sum().item()), device=dev)
            if bool(ps_crv.any()):
                nc = int(ps_crv.sum().item())
                p_cmd[ps_crv, 0] = 0.40 + 0.60 * torch.rand(nc, device=dev)
                p_cmd[ps_crv, 2] = torch.where(torch.rand(nc, device=dev) < 0.5, -1.0, 1.0) * (
                    0.25 + 0.45 * torch.rand(nc, device=dev)
                )
            if bool(ps_yaw.any()):
                ny = int(ps_yaw.sum().item())
                p_cmd[ps_yaw, 2] = torch.where(torch.rand(ny, device=dev) < 0.5, -1.0, 1.0) * (
                    0.60 + 0.50 * torch.rand(ny, device=dev)
                )
            cmd[is_pyramid] = p_cmd
        if bool(is_climb_other.any()):
            n_co = int(is_climb_other.sum().item())
            u_co = torch.rand(n_co, device=dev)
            o_cmd = torch.zeros((n_co, 3), device=dev)
            co_str = u_co < 0.75
            co_crv = (u_co >= 0.75) & (u_co < 0.90)
            co_yaw = (u_co >= 0.90) & (u_co < 0.95)
            if bool(co_str.any()):
                ns = int(co_str.sum().item())
                fwd = torch.rand(ns, device=dev) < 0.80
                o_cmd[co_str, 0] = torch.where(
                    fwd,
                    0.45 + 0.85 * torch.rand(ns, device=dev),
                    -(0.45 + 0.45 * torch.rand(ns, device=dev)),
                )
            if bool(co_crv.any()):
                nc = int(co_crv.sum().item())
                o_cmd[co_crv, 0] = 0.45 + 0.75 * torch.rand(nc, device=dev)
                o_cmd[co_crv, 2] = torch.where(torch.rand(nc, device=dev) < 0.5, -1.0, 1.0) * (
                    0.25 + 0.65 * torch.rand(nc, device=dev)
                )
            if bool(co_yaw.any()):
                ny = int(co_yaw.sum().item())
                o_cmd[co_yaw, 2] = torch.where(torch.rand(ny, device=dev) < 0.5, -1.0, 1.0) * (
                    0.50 + 0.70 * torch.rand(ny, device=dev)
                )
            cmd[is_climb_other] = o_cmd

        # Dedicated bidirectional hill-transition & steep-slope profile (v0.5.2 Slope-Master)
        is_slope = _is_slope_mask(self._env)[ids]
        is_bidir_ramp = _terrain_names_mask(self._env, ("bidirectional_ramp",))[ids]
        is_pyr_slope = is_slope & (~is_bidir_ramp)
        if bool(is_bidir_ramp.any()):
            n_br = int(is_bidir_ramp.sum().item())
            br_ids = ids[is_bidir_ramp]
            u_br = torch.rand(n_br, device=dev)
            br_cmd = torch.zeros((n_br, 3), device=dev)
            # 70% steady forward flat->up->crest->down->flat traversal, 15% mid-hill E-stop/restart, 10% gentle carve, 5% hill-hold
            br_fwd = u_br < 0.70
            br_burst = (u_br >= 0.70) & (u_br < 0.85)
            br_crv = (u_br >= 0.85) & (u_br < 0.95)
            br_hold = u_br >= 0.95
            if bool(br_fwd.any()):
                nf = int(br_fwd.sum().item())
                br_cmd[br_fwd, 0] = 0.80 + 1.80 * torch.rand(nf, device=dev)
            if bool(br_burst.any()):
                nb = int(br_burst.sum().item())
                prev_br_vx = self._cmd[br_ids[br_burst], 0]
                was_moving = prev_br_vx.abs() >= 0.6
                restart_v = 1.20 + 1.20 * torch.rand(nb, device=dev)
                br_cmd[br_burst, 0] = torch.where(was_moving, torch.zeros_like(restart_v), restart_v)
                self.time_left[br_ids[br_burst]] = 1.6 + 1.4 * torch.rand(nb, device=dev)
            if bool(br_crv.any()):
                nc = int(br_crv.sum().item())
                br_cmd[br_crv, 0] = 0.80 + 1.20 * torch.rand(nc, device=dev)
                br_cmd[br_crv, 2] = torch.where(torch.rand(nc, device=dev) < 0.5, -1.0, 1.0) * (
                    0.15 + 0.25 * torch.rand(nc, device=dev)
                )
            if bool(br_hold.any()):
                nh = int(br_hold.sum().item())
                self.time_left[br_ids[br_hold]] = 2.0 + 1.5 * torch.rand(nh, device=dev)
            cmd[is_bidir_ramp] = br_cmd
        if bool(is_pyr_slope.any()):
            n_sl = int(is_pyr_slope.sum().item())
            sl_ids = ids[is_pyr_slope]
            u_sl = torch.rand(n_sl, device=dev)
            sl_cmd = torch.zeros((n_sl, 3), device=dev)
            # 50% steady climb/descent, 18% slope carve, 16% mid-slope E-stop/restart, 16% pure steep hill-hold
            sl_str = u_sl < 0.50
            sl_crv = (u_sl >= 0.50) & (u_sl < 0.68)
            sl_burst = (u_sl >= 0.68) & (u_sl < 0.84)
            sl_hold = u_sl >= 0.84
            if bool(sl_str.any()):
                ns = int(sl_str.sum().item())
                fwd = torch.rand(ns, device=dev) < 0.80
                sl_cmd[sl_str, 0] = torch.where(
                    fwd,
                    0.80 + 1.80 * torch.rand(ns, device=dev),
                    -(0.80 + 1.20 * torch.rand(ns, device=dev)),
                )
            if bool(sl_crv.any()):
                nc = int(sl_crv.sum().item())
                sl_cmd[sl_crv, 0] = 0.80 + 1.20 * torch.rand(nc, device=dev)
                sl_cmd[sl_crv, 2] = torch.where(torch.rand(nc, device=dev) < 0.5, -1.0, 1.0) * (
                    0.25 + 0.60 * torch.rand(nc, device=dev)
                )
            if bool(sl_burst.any()):
                nb = int(sl_burst.sum().item())
                prev_sl_vx = self._cmd[sl_ids[sl_burst], 0]
                was_moving = prev_sl_vx.abs() >= 0.6
                restart_v = 1.20 + 1.40 * torch.rand(nb, device=dev)
                sl_cmd[sl_burst, 0] = torch.where(was_moving, torch.zeros_like(restart_v), restart_v)
                self.time_left[sl_ids[sl_burst]] = 1.6 + 1.4 * torch.rand(nb, device=dev)
            if bool(sl_hold.any()):
                nh = int(sl_hold.sum().item())
                self.time_left[sl_ids[sl_hold]] = 2.0 + 1.5 * torch.rand(nh, device=dev)
            cmd[is_pyr_slope] = sl_cmd

        # Zero tiny deadband noise so standstill is cleanly zero
        tiny = (cmd[:, :2].norm(dim=1) < 0.08) & (cmd[:, 2].abs() < 0.08)
        cmd[tiny] = 0.0

        self._low_yaw_overspeed_obs[ids] = torch.rand(k, device=dev) < float(LOW_HEIGHT_OOD_YAW_CMD_PROB)
        self._raw_cmd[ids] = cmd
        new_cmd = self._apply_height_and_terrain_caps(ids, cmd)
        dv = torch.linalg.vector_norm(new_cmd[:, :2] - self._cmd[ids, :2], dim=1)
        dwz = torch.abs(new_cmd[:, 2] - self._cmd[ids, 2])
        is_transient = (dv >= 0.5) | (dwz >= 0.8)
        self.transient_timer[ids] = torch.where(is_transient, torch.full_like(dv, 1.0), self.transient_timer[ids])
        self._prev_cmd[ids] = self._cmd[ids]
        self._cmd[ids] = new_cmd

    def _apply_showcase(self, ids: torch.Tensor):
        t = self._env.episode_length_buf[ids].float() * float(self._env.step_dt)
        cmd = torch.zeros((len(ids), 3), device=self.device)
        # 3.0..10.5s: slammed supercar sprint -> mid-motion tall rise at 1.8 m/s
        cmd[:, 0] = torch.where((t >= 3.0) & (t < 10.5), 1.8, cmd[:, 0])
        # 12.0..16.0s: slammed 0.09 m donut spin at 1.6 rad/s
        cmd[:, 2] = torch.where((t >= 12.0) & (t < 16.0), 1.6, cmd[:, 2])
        self._raw_cmd[ids] = cmd
        self._cmd[ids] = self._apply_height_and_terrain_caps(ids, cmd)

    def _update_command(self):
        prev_cmd = self._cmd
        if self.cfg.play_mode == "showcase":
            self._apply_showcase(self._all_ids)
        else:
            # Dynamically enforce height-aware cap if body_height ramps lower or robot crosses terrain mid-command.
            self._cmd = self._apply_height_and_terrain_caps(self._all_ids, self._raw_cmd)
        dt = float(self._env.step_dt)
        self.transient_timer = (self.transient_timer - dt).clamp_min(0.0)
        # Trigger transient protection if terrain-crossing or height clamping drops commanded velocity sharply
        dv_step = torch.linalg.vector_norm(self._cmd[:, :2] - prev_cmd[:, :2], dim=1)
        dwz_step = torch.abs(self._cmd[:, 2] - prev_cmd[:, 2])
        cap_jump = (dv_step >= 0.45) | (dwz_step >= 0.65)
        self.transient_timer = torch.where(cap_jump, self.transient_timer.clamp_min(0.80), self.transient_timer)
        # Couple fast body-height drops (<-0.15 m/s) into transient_timer so coupled e-stop+drop activates full regen protection
        if getattr(self._env, "command_manager", None) is not None and "body_height" in getattr(
            self._env.command_manager, "_terms", {}
        ):
            h_term = self._env.command_manager.get_term("body_height")
            h_rate = getattr(h_term, "cmd_rate_mps", None)
            if h_rate is not None:
                fast_drop = h_rate < -0.15
                self.transient_timer = torch.where(
                    fast_drop, self.transient_timer.clamp_min(0.45), self.transient_timer
                )

    def _update_metrics(self):
        dt = float(self._env.step_dt)
        act_xy = tensor(self.robot.data.root_lin_vel_b)[:, :2]
        act_wz = tensor(self.robot.data.root_ang_vel_b)[:, 2]
        cmd_xy = self._cmd[:, :2]
        cmd_wz = self._cmd[:, 2]
        if getattr(self._env, "command_manager", None) is not None and "body_height" in getattr(
            self._env.command_manager, "_terms", {}
        ):
            h_cmd = self._env.command_manager.get_command("body_height")[:, 0]
            _, _, h_wz = low_height_velocity_caps(h_cmd)
            cmd_wz = cmd_wz.clamp(-h_wz, h_wz)
            self.ep_hyper_steps += (hyper_sprint_gate(h_cmd, self._cmd) > 0.25).to(dtype=self.ep_hyper_steps.dtype)

        cmd_mag = torch.linalg.vector_norm(cmd_xy, dim=1)
        self.commanded_move_distance += cmd_mag * dt
        moving = cmd_mag > 0.1
        unit_dir = cmd_xy / cmd_mag.clamp_min(1.0e-6).unsqueeze(1)
        proj_vel = (act_xy * unit_dir).sum(dim=1).clamp_min(0.0)
        self.projected_move_distance += torch.where(moving, proj_vel * dt, torch.zeros_like(proj_vel))

        wz_abs = cmd_wz.abs()
        yaw_active = wz_abs >= 0.25
        yaw_prog = (act_wz * torch.sign(cmd_wz)).clamp_min(0.0)
        self.commanded_yaw_angle += torch.where(yaw_active, wz_abs * dt, torch.zeros_like(wz_abs))
        self.achieved_yaw_angle += torch.where(yaw_active, yaw_prog * dt, torch.zeros_like(wz_abs))

        self.metrics["error_vel_xy"] = torch.linalg.vector_norm(cmd_xy - act_xy, dim=1)
        self.metrics["error_vel_yaw"] = torch.abs(cmd_wz - act_wz)

        # Active-only spot-yaw & carving yaw telemetry (never diluted by cmd==0 envs)
        wz_cnt = yaw_active.sum().clamp_min(1)
        wz_err_mean = (torch.abs(cmd_wz - act_wz) * yaw_active.float()).sum() / wz_cnt
        wz_ratio = ((act_wz * torch.sign(cmd_wz)) / wz_abs.clamp_min(0.25)).clamp(-1.0, 1.5)
        wz_ratio_mean = (wz_ratio * yaw_active.float()).sum() / wz_cnt
        self.metrics["error_wz_active"][:] = wz_err_mean
        self.metrics["wz_ratio_active"][:] = wz_ratio_mean

        pure_yaw_m = yaw_active & (cmd_mag < 0.18)
        carve_yaw_m = yaw_active & (cmd_mag >= 0.18)
        self.metrics["pure_yaw_ratio"][:] = (wz_ratio * pure_yaw_m.float()).sum() / pure_yaw_m.sum().clamp_min(1)
        self.metrics["carve_yaw_ratio"][:] = (wz_ratio * carve_yaw_m.float()).sum() / carve_yaw_m.sum().clamp_min(1)

        vy_cmd = cmd_xy[:, 1]
        vy_abs = vy_cmd.abs()
        strafe_active = vy_abs >= 0.20
        vy_ratio = ((act_xy[:, 1] * torch.sign(vy_cmd)) / vy_abs.clamp_min(0.20)).clamp(-1.0, 1.5)
        self.metrics["strafe_ratio_active"][:] = (vy_ratio * strafe_active.float()).sum() / strafe_active.sum().clamp_min(1)

        self.metrics["speed_curriculum_iter"].fill_(self._current_iteration())


@configclass
class BodyHeightVelocityCommandCfg(CommandTermCfg):
    class_type: type = BodyHeightVelocityCommand
    asset_name: str = "robot"
    resampling_time_range: tuple[float, float] = VEL_RESAMPLE_TIME_RANGE_S
    num_steps_per_iter: int = 24
    fixed_curriculum_iteration: float | None = None
    play_mode: str | None = None
    debug_vis: bool = False


def bodyheight_terrain_levels(env, env_ids) -> dict[str, torch.Tensor]:
    """Promote/demote ALL terrains (flat L0..L9 speed/maneuver + uneven L0..L9 geometry) by tracking mastery."""
    terrain = env.scene.terrain
    if getattr(terrain, "terrain_levels", None) is None:
        z = torch.tensor(0.0, device=env.device)
        return {"mean_level": z, "flat_level": z, "bump_level": z, "slope_level": z, "uneven_level": z, "climb_level": z}
    ids = env_indices(env_ids, env.num_envs, env.device)
    if len(ids) > 0:
        vel_term = env.command_manager.get_term("base_velocity")
        h_term = env.command_manager.get_term("body_height")

        cmd_dist = vel_term.commanded_move_distance[ids]
        proj_dist = vel_term.projected_move_distance[ids]
        cmd_yaw = vel_term.commanded_yaw_angle[ids]
        ach_yaw = vel_term.achieved_yaw_angle[ids]
        mean_h_err = h_term.ep_height_err_sum[ids] / h_term.ep_height_err_steps[ids].clamp_min(1.0)
        h_valid = h_term.ep_height_err_steps[ids] >= 25.0
        wedge_steps = getattr(h_term, "ep_wedge_err_steps", None)
        if wedge_steps is not None:
            mean_wedge = h_term.ep_wedge_err_sum[ids] / wedge_steps[ids].clamp_min(1.0)
            has_wedge = wedge_steps[ids] >= 25.0
        else:
            mean_wedge = torch.zeros_like(mean_h_err)
            has_wedge = torch.zeros_like(h_valid)
        reset_term = getattr(env, "reset_terminated", None)
        if reset_term is not None:
            fell = reset_term[ids].bool()
        else:
            timed_out = env.termination_manager.time_outs[ids]
            fell = env.termination_manager.terminated[ids] & (~timed_out)

        is_flat = _is_flat_mask(env)[ids]
        is_bump = _is_bump_mask(env)[ids]
        is_slope = _is_slope_mask(env)[ids]
        is_climb = _is_climb_mask(env)[ids]
        # Flat ground promotes on strong move/yaw mastery + tight height error + clean wheel-track geometry!
        had_hyper = vel_term.ep_hyper_steps[ids] >= 25.0
        yaw_ok = (cmd_yaw < 1.5) | (ach_yaw >= 0.55 * cmd_yaw)
        yaw_fail = (cmd_yaw >= 1.5) & (ach_yaw < 0.15 * cmd_yaw)
        flat_wedge_lim = torch.where(had_hyper, 0.065, 0.032)
        flat_h_lim = torch.where(had_hyper, 0.085, 0.035)
        flat_h_down = torch.where(had_hyper, 0.16, 0.09)
        flat_dist_ratio = torch.where(had_hyper, 0.60, 0.70)
        flat_wedge_ok = (~has_wedge) | (mean_wedge <= flat_wedge_lim)
        uneven_wedge_ok = (~has_wedge) | (mean_wedge <= 0.048)
        flat_moving_ok = h_valid & flat_wedge_ok & (cmd_dist >= 2.0) & (proj_dist >= flat_dist_ratio * cmd_dist) & yaw_ok & (mean_h_err <= flat_h_lim)
        flat_still_ok = h_valid & flat_wedge_ok & (cmd_dist < 2.0) & yaw_ok & (mean_h_err <= 0.030)
        flat_up = (~fell) & (flat_moving_ok | flat_still_ok)
        flat_down = fell | yaw_fail | ((cmd_dist >= 2.0) & (proj_dist < 0.40 * cmd_dist)) | (mean_h_err > flat_h_down)

        # Urban speed bumps (1.2-3.5 cm): promote on smooth rollover (<=5 cm avg height ripple)
        bump_up = (~fell) & h_valid & uneven_wedge_ok & (cmd_dist >= 2.0) & (proj_dist >= 0.65 * cmd_dist) & yaw_ok & (mean_h_err <= 0.050)
        bump_down = fell | yaw_fail | ((cmd_dist >= 2.0) & (proj_dist < 0.35 * cmd_dist)) | (mean_h_err > 0.11)

        # Steep uphill/downhill slopes (up to 35 deg smooth / 30 deg rough): promote cleanly through L7-L9 (25-35 deg)
        slope_up = (~fell) & h_valid & (cmd_dist >= 2.0) & (proj_dist >= 0.50 * cmd_dist) & yaw_ok & (mean_h_err <= 0.10)
        slope_down = fell | yaw_fail | ((cmd_dist >= 2.0) & (proj_dist < 0.25 * cmd_dist)) | (mean_h_err > 0.18)

        # Mild uneven terrains (waves, rough, crossfall, pavers, gutters, thresholds)
        uneven_up = (~fell) & h_valid & uneven_wedge_ok & (cmd_dist >= 2.0) & (proj_dist >= 0.65 * cmd_dist) & yaw_ok & (mean_h_err <= 0.055)
        uneven_down = fell | yaw_fail | ((cmd_dist >= 2.0) & (proj_dist < 0.35 * cmd_dist)) | (mean_h_err > 0.12)

        # Climbing obstacle terrains (stairs up/down, urban curbs, discrete boxes): promote on brisk traversal & <=12 cm riser-avg err
        climb_up = (~fell) & h_valid & (cmd_dist >= 1.5) & (proj_dist >= 0.60 * cmd_dist) & yaw_ok & (mean_h_err <= 0.12)
        climb_down = fell | yaw_fail | ((cmd_dist >= 1.5) & (proj_dist < 0.30 * cmd_dist)) | (mean_h_err > 0.22)

        move_up = torch.where(
            is_flat, flat_up, torch.where(is_bump, bump_up, torch.where(is_climb, climb_up, torch.where(is_slope, slope_up, uneven_up)))
        )
        move_down = torch.where(
            is_flat,
            flat_down,
            torch.where(is_bump, bump_down, torch.where(is_climb, climb_down, torch.where(is_slope, slope_down, uneven_down))),
        ) & (~move_up)
        terrain.update_env_origins(ids, move_up, move_down)

    all_levels = terrain.terrain_levels.float()
    all_flat = _is_flat_mask(env)
    all_bump = _is_bump_mask(env)
    all_slope = _is_slope_mask(env)
    all_climb = _is_climb_mask(env)
    all_uneven = (~all_flat) & (~all_bump) & (~all_slope) & (~all_climb)
    flat_cnt = all_flat.sum().clamp_min(1)
    bump_cnt = all_bump.sum().clamp_min(1)
    slope_cnt = all_slope.sum().clamp_min(1)
    uneven_cnt = all_uneven.sum().clamp_min(1)
    climb_cnt = all_climb.sum().clamp_min(1)
    return {
        "mean_level": all_levels.mean(),
        "flat_level": (all_levels * all_flat.float()).sum() / flat_cnt,
        "bump_level": (all_levels * all_bump.float()).sum() / bump_cnt,
        "slope_level": (all_levels * all_slope.float()).sum() / slope_cnt,
        "uneven_level": (all_levels * all_uneven.float()).sum() / uneven_cnt,
        "climb_level": (all_levels * all_climb.float()).sum() / climb_cnt,
    }
