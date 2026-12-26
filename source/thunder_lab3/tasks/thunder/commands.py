"""Go2 command sampling with smooth linear speed curriculum and yaw-aware terrain grading.

Combines Thunder's exact elapsed-interval command budget with lope_rl_lab's
linearly interpolated speed milestones, yaw-invariant demotion guard, clean-climb
promotion (no promotion on early termination), and per-terrain L9 / L7+ / up-down telemetry.
"""

from copy import deepcopy

import torch
from isaaclab.utils import configclass
from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi
from go2_rl_lab.cmd_utils.rl_gym_cmd import (
    RLGymVelCommand,
    RLGymVelCommandCfg,
    _apply_command_clip_rules,
)
from go2_rl_lab.tasks.mixed.env_cfg import CommandsCfg as Go2CommandsCfg
from go2_rl_lab.tasks.mixed.mdp.curriculums import TerrainLevelsVelGym

from .config import (
    AGGRESSIVE_BURST_MAX_S,
    AGGRESSIVE_BURST_MIN_S,
    AGGRESSIVE_BURST_MIN_SPEED_ITER,
    AGGRESSIVE_BURST_PROB,
    ENABLE_AGGRESSIVE_BURSTS,
    FLAT_STRAIGHT_CMD_PROB,
    FRESH_COMMAND_RANGE_CURRICULUM,
    FRESH_HEADING_STRAIGHT_WZ_THRESHOLD,
    FRESH_HEADING_TURN_LEAK_RATE,
    FRESH_INIT_COMMAND_RANGES,
    PURE_YAW_SPIN_PROB,
    STAIR_COMMAND_RANGES,
    STAIR_COMMAND_RESAMPLING_TIME_S,
    STAIR_COUPLED_MAX_VX_MPS,
    STAIR_DOWN_COMMAND_RANGES,
    STAIR_EFFECTIVE_TRACK_MAX_SPEED_MPS,
    STAIR_OMNI_CMD_PROB,
    STAIR_PROMOTION_AXIS_MIN_M,
    STAIR_STRAIGHT_CMD_PROB,
    STAIR_STRAIGHT_COURSE_TERRAINS,
    STAIR_TRANSIENT_BURST_PROB,
    STAIR_TRANSIENT_MAX_S,
    STAIR_TRANSIENT_MIN_S,
    STAIR_UP_COMMAND_RANGES,
    STAIR_UP_HIGH_LEVEL_ANCHOR_FRACTION,
    STAIR_UP_HIGH_LEVEL_ANCHOR_MIN_LEVEL,
    STAIR_UP_HIGH_LEVEL_COUPLED_MAX_VY_MPS,
    STAIR_UP_HIGH_LEVEL_COUPLED_MAX_WZ_RAD_S,
    STAIR_UP_HIGH_LEVEL_MAX_FWD_VX,
    STAIR_UP_HIGH_LEVEL_MIN_LEVEL,
    STAIR_UP_L9_FAST_STRAIGHT_PROB,
    STAIR_UP_L9_FAST_STRAIGHT_VX_RANGE,
    STAIR_UP_LOW_LEVEL_FAST_STRAIGHT_MAX_LEVEL,
    STAIR_UP_LOW_LEVEL_FAST_STRAIGHT_PROB,
    STAIR_UP_LOW_LEVEL_FAST_STRAIGHT_VX_RANGE,
    STAIR_UP_MIN_FWD_VX,
    STAIR_UP_REVERSE_CLIMB_PROB,
    STAIR_UP_REVERSE_MAX_LEVEL,
    STAIR_UP_REVERSE_VX_RANGE,
    WARMSTART_SPEED_CATCHUP_RATE,
    compute_terrain_level_updates,
    effective_speed_curriculum_iter,
    interpolate_command_ranges,
    sample_aggressive_maneuver_commands,
)
from .mdp.terms import STAIRS_UP_TERRAINS, TerrainProgress, _terrain_type_mask, env_indices, ramp_stairs, stairs

_AXES = ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")

# Both pyramid families start in the centre: the inverted one climbs outward.
# New v0.0.5 terrains map to an existing Go2 upstream key, then receive exact range overrides below.
TERRAIN_COMMAND_SOURCE = {
    "flat": "flat",
    "pyramid_stairs": "stairs_down",
    "pyramid_stairs_inv": "stairs_up",
    "wide_stairs_up": "stairs_up",
    "wide_stairs_down": "stairs_down",
    "irregular_stairs": "stairs_up",
    "ramp_stair_split_up": "stairs_up",
    "ramp_stair_split_down": "stairs_down",
    "single_curb_step": "small_squares",
    "slope_bridge": "slope_up",
    "boxes": "small_squares",
    "random_rough": "rough_slope",
    "hf_pyramid_slope": "slope_down",
    "hf_pyramid_slope_inv": "slope_up",
    "crossfall": "slope_down",
    "skew_threshold": "wave",
    "deep_trench": "wave",
    "split_curb_rubble": "small_squares",
    "offset_pavers": "small_squares",
    "wave": "wave",
}

# Non-stair terrains receiving aggressive braking, reversal, sprint, lateral-whip & S-turn bursts.
AGGRESSIVE_BURST_TERRAINS = (
    "flat",
    "boxes",
    "random_rough",
    "hf_pyramid_slope",
    "hf_pyramid_slope_inv",
    "slope_bridge",
    "crossfall",
    "skew_threshold",
    "wave",
)

TERRAIN_COMMAND_OVERRIDES = {
    "pyramid_stairs": STAIR_DOWN_COMMAND_RANGES,
    "pyramid_stairs_inv": STAIR_UP_COMMAND_RANGES,
    "wide_stairs_up": STAIR_UP_COMMAND_RANGES,
    "wide_stairs_down": STAIR_DOWN_COMMAND_RANGES,
    "irregular_stairs": STAIR_UP_COMMAND_RANGES,
    "ramp_stair_split_up": {"lin_vel_x": (-0.7, 1.25), "lin_vel_y": (-0.45, 0.45), "ang_vel_yaw": (-1.0, 1.0)},
    "ramp_stair_split_down": {"lin_vel_x": (-0.7, 1.20), "lin_vel_y": (-0.45, 0.45), "ang_vel_yaw": (-1.0, 1.0)},
    "single_curb_step": {"lin_vel_x": (-0.8, 1.5), "lin_vel_y": (-0.5, 0.5), "ang_vel_yaw": (-1.0, 1.0)},
    "slope_bridge": {"lin_vel_x": (-1.0, 1.8), "lin_vel_y": (-0.5, 0.5), "ang_vel_yaw": (-1.2, 1.2)},
    "crossfall": {"lin_vel_x": (-0.8, 1.4), "lin_vel_y": (-0.4, 0.4), "ang_vel_yaw": (-0.8, 0.8)},
    "skew_threshold": {"lin_vel_x": (-0.8, 1.4), "lin_vel_y": (-0.35, 0.35), "ang_vel_yaw": (-0.8, 0.8)},
    "deep_trench": {"lin_vel_x": (-0.8, 1.3), "lin_vel_y": (-0.35, 0.35), "ang_vel_yaw": (-0.8, 0.8)},
    "split_curb_rubble": {"lin_vel_x": (-0.8, 1.2), "lin_vel_y": (-0.45, 0.45), "ang_vel_yaw": (-1.0, 1.0)},
    "offset_pavers": {"lin_vel_x": (-0.8, 1.2), "lin_vel_y": (-0.45, 0.45), "ang_vel_yaw": (-1.0, 1.0)},
}


def terrain_command_ranges():
    """Translate Thunder names and apply exact velocity bounds across all 15 v0.0.5 terrains."""
    source = RLGymVelCommandCfg().terrain_max_command_ranges
    ranges = {name: deepcopy(source[upstream_name]) for name, upstream_name in TERRAIN_COMMAND_SOURCE.items()}
    for name, override in TERRAIN_COMMAND_OVERRIDES.items():
        ranges[name] = deepcopy(override)
    return ranges


def curriculum_progress(env, num_steps_per_iter: int = 24) -> tuple[float, float]:
    """Return ``(cumulative_iter, effective_speed_iter)`` from step counter and warmstart schedule."""
    local_iter = float(env.common_step_counter) / float(num_steps_per_iter)
    state = getattr(env, "_thunder_curriculum_schedule", None)
    prior_updates = int(state.get("prior_updates", 0)) if state else 0
    speed_start_iter = float(state.get("speed_start_iter", 0.0)) if state else 0.0
    catchup_rate = float(state.get("speed_catchup_rate", WARMSTART_SPEED_CATCHUP_RATE)) if state else WARMSTART_SPEED_CATCHUP_RATE
    cumulative_iter = float(prior_updates) + local_iter
    speed_iter = effective_speed_curriculum_iter(local_iter, prior_updates, speed_start_iter, catchup_rate)
    return cumulative_iter, speed_iter


def thunder_gradual_reward_weight_modification(
    env,
    env_ids,
    term_name: str,
    initial_weight: float,
    final_weight: float,
    start_it: int,
    end_it: int,
    num_steps_per_iter: int = 24,
) -> float:
    """Linearly ramp a reward weight over cumulative iterations across warmstarts."""
    del env_ids
    if end_it <= start_it:
        raise ValueError(f"end_it must be greater than start_it, got {start_it=} and {end_it=}.")

    state = getattr(env, "_thunder_curriculum_schedule", None)
    prior_updates = int(state.get("prior_updates", 0)) if state else 0
    current_iteration = prior_updates + (int(env.common_step_counter) // int(num_steps_per_iter))
    progress = (current_iteration - start_it) / (end_it - start_it)
    progress = max(0.0, min(float(progress), 1.0))
    weight = initial_weight + progress * (final_weight - initial_weight)

    term_cfg = env.reward_manager.get_term_cfg(term_name)
    term_cfg.weight = weight
    env.reward_manager.set_term_cfg(term_name, term_cfg)
    return weight


class ThunderRLGymVelocityCommand(TerrainProgress, RLGymVelCommand):
    """Smoothly interpolated velocity curriculum with yaw-invariant progress tracking."""

    def __init__(self, cfg, env):
        # Upstream consumes curriculum lists with pop(). Keep declarative env.cfg
        # unchanged for hashes/resume and store an immutable copy of stages for linear interpolation.
        self._initial_command_ranges = {
            axis: tuple(getattr(cfg.ranges, axis)) for axis in _AXES
        }
        self._curriculum_stages = [dict(stage) for stage in cfg.command_range_curriculum]
        self._limit_vel_stages = sorted(
            [dict(stage) for stage in cfg.limit_vel_curriculum],
            key=lambda item: float(item["iter"]),
        )
        self._active_limit_vel_idx = None
        super().__init__(deepcopy(cfg), env)
        self._init_travel_statistics()
        self.projected_move_distance = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.commanded_move_distance = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.raw_commanded_move_distance = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.max_axis_distance = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.target_heading_w = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self._heading_prev_cmd = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)
        self._heading_step = -1
        self.speed_curriculum_iter = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.cumulative_updates_metric = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.transient_timer = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.had_disruptive_burst = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._prev_command_b = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)

    def _current_yaw(self, ids=None) -> torch.Tensor:
        quat_attr = getattr(getattr(self, "robot", None), "data", None)
        quat_attr = getattr(quat_attr, "root_quat_w", None) if quat_attr is not None else None
        if quat_attr is None:
            n = self.num_envs if ids is None else len(ids)
            return torch.zeros(n, dtype=torch.float, device=self.device)
        quat = quat_attr if isinstance(quat_attr, torch.Tensor) else quat_attr.torch
        if ids is not None:
            quat = quat[ids]
        return euler_xyz_from_quat(quat)[2]

    def _anchor_heading(self, env_ids) -> None:
        ids = env_indices(env_ids, self.num_envs, self.device)
        if not len(ids):
            return
        self.target_heading_w[ids] = self._current_yaw(ids)
        self._heading_prev_cmd[ids] = self.command[ids]

    def update_target_heading(self) -> None:
        step = int(self._env.common_step_counter)
        if self._heading_step == step:
            return
        yaw_now = self._current_yaw()
        cmd = self.command
        ep_buf = getattr(self._env, "episode_length_buf", None)
        fresh_reset = (
            (ep_buf == 0)
            if ep_buf is not None
            else torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        )
        cmd_jump = torch.linalg.vector_norm(cmd - self._heading_prev_cmd, dim=1) > 0.25
        reanchor = fresh_reset | cmd_jump | (self._heading_step < 0)
        dt = float(self._env.step_dt)
        wz_cmd = cmd[:, 2]
        integrated = wrap_to_pi(self.target_heading_w + wz_cmd * dt)
        turning = wz_cmd.abs() >= float(FRESH_HEADING_STRAIGHT_WZ_THRESHOLD)
        leak = (wz_cmd.abs() * float(FRESH_HEADING_TURN_LEAK_RATE) * dt).clamp(min=0.0, max=0.2)
        decayed = wrap_to_pi(
            integrated
            + torch.where(turning, leak, torch.zeros_like(leak)) * wrap_to_pi(yaw_now - integrated)
        )
        self.target_heading_w = torch.where(reanchor, yaw_now, decayed)
        self._heading_prev_cmd.copy_(cmd)
        self._heading_step = step

    def heading_error(self) -> torch.Tensor:
        self.update_target_heading()
        return wrap_to_pi(self._current_yaw() - self.target_heading_w)

    def _update_command_range_curriculum(self):
        if self._curriculum_stages:
            _, speed_iter = curriculum_progress(self._env, self.cfg.num_steps_per_iter)
            self.command_ranges = interpolate_command_ranges(
                speed_iter,
                self._initial_command_ranges,
                self._curriculum_stages,
            )
            self.max_lin_vel = self._get_max_lin_vel()
        # Advance upstream's zero-command and limit-vel schedules without letting it
        # pop/overwrite our smoothly interpolated command_ranges.
        saved_ranges = dict(self.command_ranges)
        saved_max = self.max_lin_vel
        saved_stages = self.cfg.command_range_curriculum
        self.cfg.command_range_curriculum = []
        try:
            super()._update_command_range_curriculum()
        finally:
            self.cfg.command_range_curriculum = saved_stages
            self.command_ranges = saved_ranges
            self.max_lin_vel = saved_max

    def _update_limit_vel_curriculum(self):
        if not self._limit_vel_stages:
            return
        _, speed_iter = curriculum_progress(self._env, self.cfg.num_steps_per_iter)
        current_iteration = int(speed_iter + 1.0e-9)
        selected_idx = None
        for idx, stage in enumerate(self._limit_vel_stages):
            if float(stage["iter"]) <= current_iteration:
                selected_idx = idx
        if selected_idx is not None and selected_idx != self._active_limit_vel_idx:
            stage = self._limit_vel_stages[selected_idx]
            self.limit_vel = self._resolve_limit_vel_stage(stage)
            self.limit_vel_comb = self._build_limit_vel_comb()
            self._active_limit_vel_idx = selected_idx

    def _get_current_scale(self, config: dict) -> float:
        state = getattr(self._env, "_thunder_curriculum_schedule", None)
        prior_updates = int(state.get("prior_updates", 0)) if state else 0
        current_iteration = prior_updates + (int(self._env.common_step_counter) // int(self.cfg.num_steps_per_iter))
        percentage = (current_iteration - config["start_iter"]) / (
            config["end_iter"] - config["start_iter"]
        )
        percentage = max(min(percentage, 1.0), 0.0)
        return (1.0 - percentage) * config["start_value"] + percentage * config["end_value"]

    def _resample(self, env_ids):
        ids = env_indices(env_ids, self.num_envs, self.device)
        if not len(ids):
            return
        prev_cmd = self.velocity_command_b[ids].clone()
        self._update_command_range_curriculum()
        self._update_env_command_ranges()
        global_max = self.max_lin_vel
        elapsed_budget = self.commands_xy_accumulation[ids].clone()
        try:
            self.max_lin_vel = self._env_command_ranges[ids, :2].abs().amax(dim=(1, 2))
            super()._resample(ids)
        finally:
            self.max_lin_vel = global_max
            # Parent adds a prospective five-second command. Integrate actual
            # control intervals instead, including short stops and tile changes.
            self.commands_xy_accumulation[ids] = elapsed_budget

        stair_mask = (stairs(self._env) | ramp_stairs(self._env))[ids]
        stairs_up_mask = _terrain_type_mask(self._env, STAIRS_UP_TERRAINS)[ids]
        ep_buf = getattr(self._env, "episode_length_buf", None)
        mid_ep = (ep_buf[ids] > 0) if ep_buf is not None else torch.ones(len(ids), dtype=torch.bool, device=self.device)

        # Keep L7-L9 upstairs climbs 100% forward-moving (vx >= STAIR_UP_MIN_FWD_VX) so blind L9 mastery
        # is never drained by backward pit starts, while retaining a controlled demotion-exempt pure-reverse
        # climb slice on L0-L6 upstairs tiles (D5/D6/E15). Downstairs tiles keep full bidirectional sampling.
        up_bwd = stairs_up_mask & (self.velocity_command_b[ids, 0] < -1.0e-6)
        rev_climb_mask = torch.zeros(len(ids), dtype=torch.bool, device=self.device)
        if bool(up_bwd.any()):
            rev_prob = float(getattr(self.cfg, "stair_up_reverse_climb_prob", STAIR_UP_REVERSE_CLIMB_PROB))
            rev_max_lvl = int(getattr(self.cfg, "stair_up_reverse_max_level", STAIR_UP_REVERSE_MAX_LEVEL))
            terrain_obj = getattr(getattr(self._env, "scene", None), "terrain", None)
            t_levels = getattr(terrain_obj, "terrain_levels", None) if terrain_obj is not None else None
            if rev_prob > 0.0 and t_levels is not None:
                low_lvl = t_levels[ids] <= rev_max_lvl
                rev_elig = up_bwd & low_lvl & (self.velocity_command_b[ids, 0] < -0.10)
                rev_climb_mask = rev_elig & (torch.rand(len(ids), device=self.device) < rev_prob)
                if bool(rev_climb_mask.any()):
                    rc_ids = ids[rev_climb_mask]
                    lo_r, hi_r = STAIR_UP_REVERSE_VX_RANGE
                    rc_vx = torch.empty(
                        len(rc_ids), device=self.device, dtype=self.velocity_command_b.dtype
                    ).uniform_(float(lo_r), float(hi_r))
                    rc_vx = torch.clamp(
                        rc_vx,
                        min=self._env_command_ranges[rc_ids, 0, 0],
                        max=self._env_command_ranges[rc_ids, 0, 1],
                    )
                    rc_cmd = torch.zeros(
                        (len(rc_ids), 3), device=self.device, dtype=self.velocity_command_b.dtype
                    )
                    rc_cmd[:, 0] = rc_vx
                    self.velocity_command_b[rc_ids] = rc_cmd
                    self._requested_velocity_command_b[rc_ids] = rc_cmd
                    self.had_disruptive_burst[rc_ids] = True
            flip_bwd = up_bwd & (~rev_climb_mask)
            if bool(flip_bwd.any()):
                ub_ids = ids[flip_bwd]
                raw_vx = self.velocity_command_b[ub_ids, 0]
                hi_vx = self._env_command_ranges[ub_ids, 0, 1]
                min_vx = torch.minimum(torch.full_like(hi_vx, float(STAIR_UP_MIN_FWD_VX)), hi_vx)
                abs_vx = raw_vx.abs()
                fwd_vx = torch.where(raw_vx < -0.10, abs_vx.clamp(min=min_vx, max=hi_vx), abs_vx.clamp(max=hi_vx))
                self.velocity_command_b[ub_ids, 0] = fwd_vx
                self._requested_velocity_command_b[ub_ids, 0] = fwd_vx

        # v0.1.2: Keep L0-L6 (5-22 cm) upstairs training across full 0.25-1.50 m/s while resampling
        # L7-L9 (23-25 cm) extreme blind stairs > hi_max_vx uniformly into [0.35, hi_max_vx] (exact v0.7.12 profile, no pile-up spike).
        if bool(stairs_up_mask.any()):
            terrain_obj = getattr(getattr(self._env, "scene", None), "terrain", None)
            t_levels = getattr(terrain_obj, "terrain_levels", None) if terrain_obj is not None else None
            if t_levels is not None:
                hi_min_lvl = int(getattr(self.cfg, "stair_up_high_level_min_level", STAIR_UP_HIGH_LEVEL_MIN_LEVEL))
                hi_max_vx = float(getattr(self.cfg, "stair_up_high_level_max_fwd_vx", STAIR_UP_HIGH_LEVEL_MAX_FWD_VX))
                hi_stair = stairs_up_mask & (t_levels[ids] >= hi_min_lvl) & (self.velocity_command_b[ids, 0] > hi_max_vx)
                if bool(hi_stair.any()):
                    hs_ids = ids[hi_stair]
                    lo_hi = min(0.35, hi_max_vx)
                    hs_vx = torch.empty(
                        len(hs_ids), device=self.device, dtype=self.velocity_command_b.dtype
                    ).uniform_(lo_hi, hi_max_vx)
                    self.velocity_command_b[hs_ids, 0] = hs_vx
                    self._requested_velocity_command_b[hs_ids, 0] = hs_vx

        burst_eligible = _terrain_type_mask(self._env, AGGRESSIVE_BURST_TERRAINS)[ids] & (~stair_mask)
        burst_mask = torch.zeros(len(ids), dtype=torch.bool, device=self.device)
        _, speed_iter = curriculum_progress(self._env, self.cfg.num_steps_per_iter)
        if getattr(self.cfg, "enable_aggressive_bursts", False) and speed_iter >= float(
            getattr(self.cfg, "aggressive_burst_min_speed_iter", 0.0)
        ):
            prob = float(getattr(self.cfg, "aggressive_burst_prob", 0.0))
            if prob > 0.0:
                burst_mask = burst_eligible & (torch.rand(len(ids), device=self.device) < prob)
                if bool(burst_mask.any()):
                    burst_ids = ids[burst_mask]
                    burst_cmd = sample_aggressive_maneuver_commands(
                        prev_cmd[burst_mask],
                        self._env_command_ranges[burst_ids],
                        pure_yaw_spin_prob=float(getattr(self.cfg, "pure_yaw_spin_prob", PURE_YAW_SPIN_PROB)),
                    )
                    self.velocity_command_b[burst_ids] = burst_cmd
                    self._requested_velocity_command_b[burst_ids] = burst_cmd
                    if getattr(self.cfg, "command_clip_rules", None):
                        _apply_command_clip_rules(
                            self.velocity_command_b, burst_ids, self.cfg.command_clip_rules
                        )
                        self._requested_velocity_command_b[burst_ids] = self.velocity_command_b[burst_ids]
                    min_s = float(getattr(self.cfg, "aggressive_burst_min_s", AGGRESSIVE_BURST_MIN_S))
                    max_s = max(min_s, float(getattr(self.cfg, "aggressive_burst_max_s", AGGRESSIVE_BURST_MAX_S)))
                    self.time_left[burst_ids] = torch.empty(
                        len(burst_ids), device=self.device, dtype=self.time_left.dtype
                    ).uniform_(min_s, max_s)

        # Sample pure-straight (vy=wz=0) commands across ALL stairs, curbs, slopes, crossfalls,
        # trenches, thresholds, pavers, rubble, boxes, rough & wave so StairStraightCourse actively
        # trains straight-line obstacle tracking (not just stairs + single curbs!), while keeping
        # dedicated omnidirectional stair drills and mid-stair / mid-slope transient bursts intact.
        straight_prob = float(getattr(self.cfg, "stair_straight_cmd_prob", STAIR_STRAIGHT_CMD_PROB))
        flat_straight_prob = float(getattr(self.cfg, "flat_straight_cmd_prob", FLAT_STRAIGHT_CMD_PROB))
        omni_prob = float(getattr(self.cfg, "stair_omni_cmd_prob", STAIR_OMNI_CMD_PROB))
        stair_trans_prob = float(getattr(self.cfg, "stair_transient_burst_prob", STAIR_TRANSIENT_BURST_PROB))
        curb_mask = _terrain_type_mask(self._env, ("single_curb_step",))[ids]
        slope_mask = _terrain_type_mask(self._env, ("hf_pyramid_slope", "hf_pyramid_slope_inv", "slope_bridge"))[ids]
        course_mask = _terrain_type_mask(self._env, STAIR_STRAIGHT_COURSE_TERRAINS)[ids]
        flat_mask = _terrain_type_mask(self._env, ("flat",))[ids]
        stair_or_curb = stair_mask | curb_mask
        straight_mask = torch.zeros(len(ids), dtype=torch.bool, device=self.device)
        omni_mask = torch.zeros(len(ids), dtype=torch.bool, device=self.device)
        stair_trans_fired = torch.zeros(len(ids), dtype=torch.bool, device=self.device)
        stair_trans_mask = torch.zeros(len(ids), dtype=torch.bool, device=self.device)
        if straight_prob > 0.0:
            eff_flat_p = max(straight_prob, flat_straight_prob) if straight_prob >= 1.0 else flat_straight_prob
            eff_straight_p = torch.where(
                flat_mask,
                torch.full((len(ids),), eff_flat_p, device=self.device),
                torch.full((len(ids),), straight_prob, device=self.device),
            )
            straight_elig = course_mask & (~burst_mask) & (~rev_climb_mask) & (self.velocity_command_b[ids, 0].abs() > 0.20)
            straight_mask = straight_elig & (torch.rand(len(ids), device=self.device) < eff_straight_p)
            if bool(straight_mask.any()):
                s_ids = ids[straight_mask]
                self.velocity_command_b[s_ids, 1] = 0.0
                self.velocity_command_b[s_ids, 2] = 0.0
                self._requested_velocity_command_b[s_ids, 1] = 0.0
                self._requested_velocity_command_b[s_ids, 2] = 0.0
                # v0.1.20: Inject pure-straight high-speed blind stair climbs across L0-L8 (5-23 cm, incl. 18/20/22 cm)
                # plus a demotion-exempt L9 (24-25 cm) fast-straight slice so blind Students stay in stair-trot mode
                # under 1.05-1.50 m/s commands without weakening flat posture lock or hurting coupled-cmd safety.
                fast_p = float(
                    getattr(self.cfg, "stair_up_low_level_fast_straight_prob", STAIR_UP_LOW_LEVEL_FAST_STRAIGHT_PROB)
                )
                l9_fast_p = float(
                    getattr(self.cfg, "stair_up_l9_fast_straight_prob", STAIR_UP_L9_FAST_STRAIGHT_PROB)
                )
                if (fast_p > 0.0 or l9_fast_p > 0.0) and bool(stairs_up_mask.any()):
                    terrain_obj = getattr(getattr(self._env, "scene", None), "terrain", None)
                    t_levels = getattr(terrain_obj, "terrain_levels", None) if terrain_obj is not None else None
                    if t_levels is not None:
                        fast_max_lvl = int(
                            getattr(
                                self.cfg,
                                "stair_up_low_level_fast_straight_max_level",
                                STAIR_UP_LOW_LEVEL_FAST_STRAIGHT_MAX_LEVEL,
                            )
                        )
                        if fast_p > 0.0:
                            lo_s = (
                                straight_mask
                                & stairs_up_mask
                                & (t_levels[ids] <= fast_max_lvl)
                                & (self.velocity_command_b[ids, 0] > 0.20)
                            )
                            fast_boost = lo_s & (torch.rand(len(ids), device=self.device) < fast_p)
                            if bool(fast_boost.any()):
                                fb_ids = ids[fast_boost]
                                lo_f, hi_f = STAIR_UP_LOW_LEVEL_FAST_STRAIGHT_VX_RANGE
                                hi_cap = self._env_command_ranges[fb_ids, 0, 1]
                                lo_cap = torch.minimum(torch.full_like(hi_cap, float(lo_f)), hi_cap)
                                hi_val = torch.minimum(torch.full_like(hi_cap, float(hi_f)), hi_cap)
                                fb_vx = lo_cap + torch.rand(
                                    len(fb_ids), device=self.device, dtype=self.velocity_command_b.dtype
                                ) * (hi_val - lo_cap)
                                self.velocity_command_b[fb_ids, 0] = fb_vx
                                self._requested_velocity_command_b[fb_ids, 0] = fb_vx
                        if l9_fast_p > 0.0:
                            l9_s = (
                                straight_mask
                                & stairs_up_mask
                                & (t_levels[ids] > fast_max_lvl)
                                & (self.velocity_command_b[ids, 0] > 0.20)
                            )
                            l9_boost = l9_s & (torch.rand(len(ids), device=self.device) < l9_fast_p)
                            if bool(l9_boost.any()):
                                l9_ids = ids[l9_boost]
                                lo_9, hi_9 = STAIR_UP_L9_FAST_STRAIGHT_VX_RANGE
                                hi_cap = self._env_command_ranges[l9_ids, 0, 1]
                                lo_cap = torch.minimum(torch.full_like(hi_cap, float(lo_9)), hi_cap)
                                hi_val = torch.minimum(torch.full_like(hi_cap, float(hi_9)), hi_cap)
                                l9_vx = lo_cap + torch.rand(
                                    len(l9_ids), device=self.device, dtype=self.velocity_command_b.dtype
                                ) * (hi_val - lo_cap)
                                self.velocity_command_b[l9_ids, 0] = l9_vx
                                self._requested_velocity_command_b[l9_ids, 0] = l9_vx
                                self.had_disruptive_burst[l9_ids] = True
        new_moving = torch.linalg.vector_norm(self.velocity_command_b[ids, :2], dim=1) > 0.1
        if omni_prob > 0.0:
            # Only convert moving resamples into omni drills so upstream's standing [0,0,0] budget stays intact!
            # v0.1.5: Compensate conditional probability for (~straight_mask) so effective stair omni share equals omni_prob.
            omni_elig = stair_or_curb & new_moving & (~straight_mask) & (~rev_climb_mask)
            omni_eff_p = min(0.60, omni_prob / max(0.15, 1.0 - straight_prob))
            omni_mask = omni_elig & (torch.rand(len(ids), device=self.device) < omni_eff_p)
            if bool(omni_mask.any()):
                o_ids = ids[omni_mask]
                n_o = len(o_ids)
                dev = self.device
                dtp = self.velocity_command_b.dtype
                mode = torch.randint(0, 3, (n_o,), device=dev)
                # At episode start in an upstairs center pit, use diagonal climb (mode=2) so robots engage
                # the stairs instead of spinning in the flat pit; mid-episode drills all 3 omni modes on-stair.
                pit_start_up = stairs_up_mask[omni_mask] & (~mid_ep[omni_mask])
                mode = torch.where(pit_start_up, torch.full_like(mode, 2), mode)
                sgn_y = torch.where(torch.rand(n_o, device=dev) < 0.5, -1.0, 1.0).to(dtp)
                sgn_w = torch.where(torch.rand(n_o, device=dev) < 0.5, -1.0, 1.0).to(dtp)
                vy_pure = sgn_y * torch.empty(n_o, device=dev, dtype=dtp).uniform_(0.25, 0.50)
                wz_pure = sgn_w * torch.empty(n_o, device=dev, dtype=dtp).uniform_(0.50, 1.20)
                vx_diag = torch.empty(n_o, device=dev, dtype=dtp).uniform_(0.35, 0.70)
                vy_diag = sgn_y * torch.empty(n_o, device=dev, dtype=dtp).uniform_(0.20, 0.45)
                wz_diag = sgn_w * torch.empty(n_o, device=dev, dtype=dtp).uniform_(0.40, 0.95)
                use_lat = torch.rand(n_o, device=dev) < 0.5
                zeros = torch.zeros(n_o, device=dev, dtype=dtp)
                o_vx = torch.where(mode == 2, vx_diag, zeros)
                o_vy = torch.where(mode == 0, vy_pure, torch.where((mode == 2) & use_lat, vy_diag, zeros))
                o_wz = torch.where(mode == 1, wz_pure, torch.where((mode == 2) & (~use_lat), wz_diag, zeros))
                o_cmd = torch.stack((o_vx, o_vy, o_wz), dim=1)
                lo = self._env_command_ranges[o_ids, :, 0]
                hi = self._env_command_ranges[o_ids, :, 1]
                o_cmd = torch.clamp(o_cmd, min=lo, max=hi)
                self.velocity_command_b[o_ids] = o_cmd
                self._requested_velocity_command_b[o_ids] = o_cmd
        if stair_trans_prob > 0.0:
            # Mid-episode resamples on stairs/slopes trigger true on-stair/on-slope E-stop hill-hold,
            # instant reversal/retreat, and brisk spot-yaw; at episode reset (ep_len==0), schedule a
            # short 2.5-4.0s climb-in window on stair_trans_prob fraction so envs actually reach the
            # stairs/slope before receiving their mid-climb transient!
            trans_base = (stair_mask | slope_mask) & (~burst_mask) & (~rev_climb_mask)
            new_moving = torch.linalg.vector_norm(self.velocity_command_b[ids, :2], dim=1) > 0.1
            reset_short_window = trans_base & (~mid_ep) & new_moving & (torch.rand(len(ids), device=self.device) < stair_trans_prob)
            if bool(reset_short_window.any()):
                rs_ids = ids[reset_short_window]
                self.time_left[rs_ids] = torch.empty(
                    len(rs_ids), device=self.device, dtype=self.time_left.dtype
                ).uniform_(2.5, 4.0)
            # Only override moving resamples so upstream's standing-time budget reservation stays intact.
            trans_elig = trans_base & mid_ep & new_moving & (~straight_mask) & (~omni_mask)
            stair_eff_p = min(0.80, stair_trans_prob / max(0.15, 1.0 - straight_prob - omni_prob))
            trans_p = torch.where(stair_mask, torch.full((len(ids),), stair_eff_p, device=self.device),
                                  torch.full((len(ids),), stair_trans_prob, device=self.device))
            stair_trans_fired = trans_elig & (torch.rand(len(ids), device=self.device) < trans_p)
            if bool(stair_trans_fired.any()):
                t_ids = ids[stair_trans_fired]
                n_t = len(t_ids)
                dev = self.device
                dtp = self.velocity_command_b.dtype
                u = torch.rand(n_t, device=dev)
                # 35% E-stop hill-hold [0,0,0], 35% instant reversal / reverse retreat, 30% brisk spot-yaw
                prev_vx = prev_cmd[stair_trans_fired, 0]
                rev_mag = torch.empty(n_t, device=dev, dtype=dtp).uniform_(0.45, 0.75)
                rev_vx = torch.where(prev_vx > 0.15, -rev_mag, torch.where(prev_vx < -0.15, rev_mag, -rev_mag))
                sgn_w = torch.where(torch.rand(n_t, device=dev) < 0.5, -1.0, 1.0).to(dtp)
                yaw_w = sgn_w * torch.empty(n_t, device=dev, dtype=dtp).uniform_(0.90, 1.40)
                zeros = torch.zeros(n_t, device=dev, dtype=dtp)
                t_vx = torch.where((u >= 0.35) & (u < 0.70), rev_vx, zeros)
                t_wz = torch.where(u >= 0.70, yaw_w, zeros)
                t_cmd = torch.stack((t_vx, zeros, t_wz), dim=1)
                lo = self._env_command_ranges[t_ids, :, 0]
                hi = self._env_command_ranges[t_ids, :, 1]
                t_cmd = torch.clamp(t_cmd, min=lo, max=hi)
                self.velocity_command_b[t_ids] = t_cmd
                self._requested_velocity_command_b[t_ids] = t_cmd
                tmin = float(getattr(self.cfg, "stair_transient_min_s", STAIR_TRANSIENT_MIN_S))
                tmax = max(tmin, float(getattr(self.cfg, "stair_transient_max_s", STAIR_TRANSIENT_MAX_S)))
                burst_dur = torch.empty(n_t, device=dev, dtype=self.time_left.dtype).uniform_(tmin, tmax)
                self.time_left[t_ids] = torch.minimum(self.time_left[t_ids], burst_dur)
            stair_trans_mask = stair_trans_fired | reset_short_window

        # v0.1.3: Eliminate 3-axis (vx+vy+wz) coupled commands and high-speed corner slams (1.50, +-0.50, +-1.20)
        # on stairs, and cap L7-L9 coupled climb vy/wz while preserving full 0.25-1.50 m/s straight L0-L6 sweeps
        # and dedicated pure-omni stair drills.
        if bool(stair_mask.any()):
            scmd = self.velocity_command_b[ids]
            both_lat_yaw = stair_mask & (scmd[:, 1].abs() > 0.05) & (scmd[:, 2].abs() > 0.05)
            if bool(both_lat_yaw.any()):
                bl_ids = ids[both_lat_yaw]
                keep_vy = torch.rand(len(bl_ids), device=self.device) < 0.5
                zeros_bl = torch.zeros(len(bl_ids), device=self.device, dtype=self.velocity_command_b.dtype)
                new_vy = torch.where(keep_vy, self.velocity_command_b[bl_ids, 1], zeros_bl)
                new_wz = torch.where(keep_vy, zeros_bl, self.velocity_command_b[bl_ids, 2])
                self.velocity_command_b[bl_ids, 1] = new_vy
                self.velocity_command_b[bl_ids, 2] = new_wz
                self._requested_velocity_command_b[bl_ids, 1] = new_vy
                self._requested_velocity_command_b[bl_ids, 2] = new_wz
            scmd = self.velocity_command_b[ids]
            coupled_stair = stair_mask & ((scmd[:, 1].abs() > 0.05) | (scmd[:, 2].abs() > 0.05))
            coupled_fast_vx = coupled_stair & (scmd[:, 0].abs() > float(STAIR_COUPLED_MAX_VX_MPS))
            if bool(coupled_fast_vx.any()):
                cf_ids = ids[coupled_fast_vx]
                sgn_x = torch.sign(self.velocity_command_b[cf_ids, 0])
                hi_x = float(STAIR_COUPLED_MAX_VX_MPS)
                lo_x = min(0.35, hi_x)
                new_vx = sgn_x * torch.empty(
                    len(cf_ids), device=self.device, dtype=self.velocity_command_b.dtype
                ).uniform_(lo_x, hi_x)
                new_vx = torch.clamp(
                    new_vx,
                    min=self._env_command_ranges[cf_ids, 0, 0],
                    max=self._env_command_ranges[cf_ids, 0, 1],
                )
                self.velocity_command_b[cf_ids, 0] = new_vx
                self._requested_velocity_command_b[cf_ids, 0] = new_vx
            if bool(stairs_up_mask.any()):
                terrain_obj = getattr(getattr(self._env, "scene", None), "terrain", None)
                t_levels = getattr(terrain_obj, "terrain_levels", None) if terrain_obj is not None else None
                if t_levels is not None:
                    hi_min_lvl = int(getattr(self.cfg, "stair_up_high_level_min_level", STAIR_UP_HIGH_LEVEL_MIN_LEVEL))
                    scmd = self.velocity_command_b[ids]
                    hi_coupled = (
                        stairs_up_mask
                        & (t_levels[ids] >= hi_min_lvl)
                        & (scmd[:, 0].abs() > 0.10)
                        & ((scmd[:, 1].abs() > 0.05) | (scmd[:, 2].abs() > 0.05))
                    )
                    if bool(hi_coupled.any()):
                        hc_ids = ids[hi_coupled]
                        max_vy = float(STAIR_UP_HIGH_LEVEL_COUPLED_MAX_VY_MPS)
                        max_wz = float(STAIR_UP_HIGH_LEVEL_COUPLED_MAX_WZ_RAD_S)
                        c_vy = self.velocity_command_b[hc_ids, 1].clamp(-max_vy, max_vy)
                        c_wz = self.velocity_command_b[hc_ids, 2].clamp(-max_wz, max_wz)
                        self.velocity_command_b[hc_ids, 1] = c_vy
                        self.velocity_command_b[hc_ids, 2] = c_wz
                        self._requested_velocity_command_b[hc_ids, 1] = c_vy
                        self._requested_velocity_command_b[hc_ids, 2] = c_wz

        # Exempt episodes that received mid-episode E-stop/reversal/omni/aggressive bursts from false 'stalled'
        # curriculum demotion (falls/early terminations still demote normally).
        disruptive_now = mid_ep & (
            burst_mask
            | stair_trans_fired
            | (omni_mask & (self.velocity_command_b[ids, 0].abs() < 0.20))
        )
        if bool(disruptive_now.any()):
            self.had_disruptive_burst[ids] = self.had_disruptive_burst[ids] | disruptive_now

        # Hold non-transient moving & turning stair commands long enough to climb or execute full stair omni
        # maneuvers without reversing mid-flight; transient bursts keep their fast 1.8-3.2s window.
        stair_hold = float(getattr(self.cfg, "stair_resampling_time", 0.0) or 0.0)
        if stair_hold > float(self.cfg.resampling_time):
            moving_mask = (
                (torch.linalg.vector_norm(self.velocity_command_b[ids, :2], dim=1) > 0.1)
                | (self.velocity_command_b[ids, 2].abs() > 0.1)
            )
            hold_ids = ids[stair_mask & moving_mask & (~stair_trans_mask)]
            if len(hold_ids) > 0:
                self.time_left[hold_ids] = torch.maximum(
                    self.time_left[hold_ids],
                    torch.full((len(hold_ids),), stair_hold, device=self.device, dtype=self.time_left.dtype),
                )

        cmd_delta_xy = torch.linalg.vector_norm(self.velocity_command_b[ids, :2] - prev_cmd[:, :2], dim=1)
        cmd_delta_yaw = (self.velocity_command_b[ids, 2] - prev_cmd[:, 2]).abs()
        transient_mask = (cmd_delta_xy > 0.5) | (cmd_delta_yaw > 0.8) | burst_mask | stair_trans_mask
        if bool(transient_mask.any()):
            self.transient_timer[ids] = torch.where(
                transient_mask,
                torch.full_like(self.transient_timer[ids], 1.5),
                self.transient_timer[ids],
            )
        self._prev_command_b[ids] = self.velocity_command_b[ids]
        self._anchor_heading(ids)

    def accumulate(self, env_ids):
        ids = env_indices(env_ids, self.num_envs, self.device)
        ids = ids[(self._env.episode_length_buf[ids] > 0)
                  & (self.travel_step[ids] != self._env.common_step_counter)]
        if not len(ids):
            return
        self.transient_timer[ids] = (self.transient_timer[ids] - float(self._env.step_dt)).clamp(min=0.0)
        # Preserve upstream units: its sampler multiplies this by resampling_time
        # to get commanded displacement.
        self.commands_xy_accumulation[ids] += self.command[ids, :2] * (
            self._env.step_dt / self.cfg.resampling_time)
        offset_xy = self.robot.data.root_pos_w.torch[ids, :2] - self._env.scene.env_origins[ids, :2]
        distance = offset_xy.norm(dim=1)
        axis_dist = offset_xy.abs().amax(dim=1)
        self.max_move_distance[ids] = self.max_move_distance[ids].maximum(distance)
        self.max_axis_distance[ids] = self.max_axis_distance[ids].maximum(axis_dist)

        # Heading-locked progress along intended XY direction (kills 90/180-deg circular-pit non-demotion)
        cmd_xy = self.command[ids, :2]
        cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
        valid_cmd = cmd_speed > 0.1
        lin_vel_attr = getattr(self.robot.data, "root_lin_vel_b", None)
        if lin_vel_attr is not None:
            cmd_dir = torch.where(
                valid_cmd.unsqueeze(1),
                cmd_xy / cmd_speed.clamp(min=1.0e-6).unsqueeze(1),
                torch.zeros_like(cmd_xy),
            )
            vel_xy = lin_vel_attr.torch[ids, :2]
            yaw_err = self.heading_error()[ids]
            c = torch.cos(yaw_err)
            s = torch.sin(yaw_err)
            vel_int = torch.stack((c * vel_xy[:, 0] - s * vel_xy[:, 1], s * vel_xy[:, 0] + c * vel_xy[:, 1]), dim=1)
            progress_speed = torch.clamp(torch.sum(vel_int * cmd_dir, dim=1), min=0.0)
            dt = float(self._env.step_dt)
            zeros = torch.zeros_like(progress_speed)
            on_stair = (stairs(self._env) | ramp_stairs(self._env))[ids]
            eff_cmd_speed = torch.where(
                on_stair,
                cmd_speed.clamp(max=float(STAIR_EFFECTIVE_TRACK_MAX_SPEED_MPS)),
                cmd_speed,
            )
            self.projected_move_distance[ids] += torch.where(valid_cmd, progress_speed * dt, zeros)
            self.commanded_move_distance[ids] += torch.where(valid_cmd, eff_cmd_speed * dt, zeros)
            self.raw_commanded_move_distance[ids] += torch.where(valid_cmd, cmd_speed * dt, zeros)
        else:
            prev_prog = self.travel_progress[ids].clone()
            prev_exp = self.travel_expected[ids].clone()
            super().accumulate(ids)
            self.projected_move_distance[ids] += (self.travel_progress[ids] - prev_prog)
            delta_exp = self.travel_expected[ids] - prev_exp
            self.commanded_move_distance[ids] += delta_exp
            self.raw_commanded_move_distance[ids] += delta_exp
            return

        super().accumulate(ids)

    def _update_metrics(self):
        super()._update_metrics()
        self.accumulate(None)
        cumulative_iter, speed_iter = curriculum_progress(self._env, self.cfg.num_steps_per_iter)
        self.speed_curriculum_iter.fill_(speed_iter)
        self.cumulative_updates_metric.fill_(cumulative_iter)
        self.metrics["speed_curriculum_iter"] = self.speed_curriculum_iter
        self.metrics["cumulative_updates"] = self.cumulative_updates_metric

    def reset(self, env_ids=None):
        ids = env_indices(env_ids, self.num_envs, self.device)
        self.had_disruptive_burst[ids] = False
        previous_lengths = self._env.episode_length_buf[ids].clone()
        self._env.episode_length_buf[ids] = 0
        try:
            result = super().reset(ids)
        finally:
            self._env.episode_length_buf[ids] = previous_lengths
        self._reset_travel_statistics(ids)
        self.projected_move_distance[ids] = 0.0
        self.commanded_move_distance[ids] = 0.0
        self.raw_commanded_move_distance[ids] = 0.0
        self.max_axis_distance[ids] = 0.0
        self.transient_timer[ids] = 0.0
        self._prev_command_b[ids] = 0.0
        self._anchor_heading(ids)
        return result


class ThunderTerrainLevels(TerrainLevelsVelGym):
    """Yaw-aware clean-climb terrain curriculum with L9/L7+ and up/down rate telemetry."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n_terrains = len(self._terrain_names)
        self._up_rate = torch.zeros(n_terrains, dtype=torch.float, device=env.device)
        self._down_rate = torch.zeros(n_terrains, dtype=torch.float, device=env.device)
        self._rate_seen = torch.zeros(n_terrains, dtype=torch.bool, device=env.device)
        self._high_stair_anchor_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._high_stair_anchor_split_synced = False
        self._sync_high_stair_anchor_mask(env)

    def _sync_high_stair_anchor_mask(self, env) -> None:
        psi_mask = self._terrain_masks.get("pyramid_stairs_inv")
        frac = float(STAIR_UP_HIGH_LEVEL_ANCHOR_FRACTION)
        if psi_mask is None or frac <= 0.0:
            self._high_stair_anchor_split_synced = True
            return
        psi_idx = torch.nonzero(psi_mask, as_tuple=False).flatten()
        if len(psi_idx) < 10:
            self._high_stair_anchor_split_synced = True
            return
        teacher_mask = getattr(env, "_thunder_teacher_env_mask", None)
        has_split = (
            teacher_mask is not None
            and isinstance(teacher_mask, torch.Tensor)
            and teacher_mask.shape == psi_mask.shape
        )
        mask = torch.zeros(env.num_envs, dtype=torch.bool, device=psi_mask.device)
        if has_split:
            t_mask = teacher_mask.to(device=psi_mask.device, dtype=torch.bool)
            for part_mask in (psi_mask & t_mask, psi_mask & (~t_mask)):
                sub_idx = torch.nonzero(part_mask, as_tuple=False).flatten()
                n_sub = len(sub_idx)
                if n_sub > 0:
                    keep = max(1, min(n_sub, int(round(frac * n_sub))))
                    pick = torch.div(
                        torch.arange(keep, device=sub_idx.device) * n_sub,
                        keep,
                        rounding_mode="floor",
                    )
                    mask[sub_idx[pick]] = True
            self._high_stair_anchor_split_synced = True
        else:
            keep = max(1, min(len(psi_idx), int(round(frac * len(psi_idx)))))
            pick = torch.div(
                torch.arange(keep, device=psi_idx.device) * len(psi_idx),
                keep,
                rounding_mode="floor",
            )
            mask[psi_idx[pick]] = True
        self._high_stair_anchor_mask = mask

    def __call__(self, env, env_ids):
        if not self._high_stair_anchor_split_synced:
            self._sync_high_stair_anchor_mask(env)
        ids = env_indices(env_ids, env.num_envs, env.device)
        terrain = env.scene.terrain
        command = env.command_manager.get_term("base_velocity")
        command.accumulate(ids)

        terrain_generator = terrain.cfg.terrain_generator
        if terrain_generator is None:
            return {"mean_level": torch.tensor(0.0, device=env.device)}

        sub_border = getattr(terrain_generator, "sub_terrain_border_width", 0.0) or 0.0
        terrain_length = max(0.0, float(terrain_generator.size[0]) - 2.0 * float(sub_border))

        terminated_buf = getattr(env, "reset_terminated", None)
        if terminated_buf is None:
            tm = getattr(env, "termination_manager", None)
            terminated_buf = getattr(tm, "terminated", None) if tm is not None else None
        if terminated_buf is None:
            terminated = torch.zeros(len(ids), dtype=torch.bool, device=env.device)
        else:
            terminated = terminated_buf[ids].bool()

        # Use projected/commanded distance when tracked; fall back ONLY if a synthetic fixture pre-seeded
        # commands_xy_accumulation without running accumulate() (compare against raw_commanded_move_distance
        # so capped stair commanded_move_distance is NEVER overwritten back to raw 1.50 m/s!).
        projected = command.projected_move_distance[ids]
        commanded = command.commanded_move_distance[ids]
        if hasattr(command, "commands_xy_accumulation"):
            fallback_cmd = torch.norm(command.commands_xy_accumulation[ids], dim=1) * float(command.cfg.resampling_time)
            raw_tracked = getattr(command, "raw_commanded_move_distance", commanded)[ids]
            preseeded = fallback_cmd > raw_tracked + 1.0e-3
            if bool(preseeded.any()):
                commanded = torch.where(preseeded, fallback_cmd, commanded)
                projected = torch.where(preseeded, command.max_move_distance[ids], projected)

        stairs_up_mask = self._terrain_masks.get("pyramid_stairs_inv")
        wide_up_mask = self._terrain_masks.get("wide_stairs_up")
        if stairs_up_mask is not None and wide_up_mask is not None:
            stairs_up_mask = stairs_up_mask | wide_up_mask
        elif stairs_up_mask is None:
            stairs_up_mask = wide_up_mask
        axis_dist = getattr(command, "max_axis_distance", None)
        axis_dist_ids = axis_dist[ids] if axis_dist is not None else None
        axis_mask_ids = stairs_up_mask[ids] if (stairs_up_mask is not None and axis_dist_ids is not None) else None
        burst_exempt = getattr(command, "had_disruptive_burst", None)
        burst_exempt_ids = burst_exempt[ids] if burst_exempt is not None else None
        move_up, move_down = compute_terrain_level_updates(
            maximum_distance=command.max_move_distance[ids],
            terrain_length=terrain_length,
            terminated=terminated,
            projected_move_distance=projected,
            commanded_move_distance=commanded,
            axis_distance=axis_dist_ids,
            axis_promotion_mask=axis_mask_ids,
            axis_promotion_threshold=STAIR_PROMOTION_AXIS_MIN_M if axis_mask_ids is not None else None,
            demote_exempt_mask=burst_exempt_ids,
        )
        terrain.update_env_origins(ids, move_up, move_down)

        # v0.1.6: Keep a permanent 30% L7-L9 practice anchor slice on pyramid_stairs_inv (evenly split
        # across Teacher & Student) so blind Students never starve of 22-25 cm Step-1/Step-2 drills,
        # while the remaining 70% runs the untouched L0-L9 free curriculum.
        if (
            bool(self._high_stair_anchor_mask.any())
            and hasattr(terrain, "terrain_origins")
            and hasattr(terrain, "env_origins")
        ):
            anchor_ids = ids[self._high_stair_anchor_mask[ids]]
            if len(anchor_ids) > 0:
                min_lvl = int(STAIR_UP_HIGH_LEVEL_ANCHOR_MIN_LEVEL)
                max_row = int(terrain_generator.num_rows) - 1
                if max_row >= min_lvl:
                    below = terrain.terrain_levels[anchor_ids] < min_lvl
                    if bool(below.any()):
                        ra_ids = anchor_ids[below]
                        new_lvls = torch.randint(
                            min_lvl,
                            max_row + 1,
                            (len(ra_ids),),
                            device=terrain.terrain_levels.device,
                            dtype=terrain.terrain_levels.dtype,
                        )
                        terrain.terrain_levels[ra_ids] = new_lvls
                        terrain.env_origins[ra_ids] = terrain.terrain_origins[new_lvls, terrain.terrain_types[ra_ids]]

        active_episode = env.episode_length_buf[ids] > 0
        levels = terrain.terrain_levels.float()
        max_level = float(max(0, terrain_generator.num_rows - 1))
        statistics = {"mean_level": torch.mean(levels)}
        teacher_mask = getattr(env, "_thunder_teacher_env_mask", None)
        has_split = (
            teacher_mask is not None
            and isinstance(teacher_mask, torch.Tensor)
            and teacher_mask.shape == levels.shape
        )
        if has_split:
            t_mask = teacher_mask.to(device=levels.device, dtype=torch.bool)
            s_mask = ~t_mask
            if bool(t_mask.any()):
                statistics["teacher_mean_level"] = torch.mean(levels[t_mask])
            if bool(s_mask.any()):
                statistics["student_mean_level"] = torch.mean(levels[s_mask])
        for terrain_index, terrain_name in enumerate(self._terrain_names):
            terrain_mask = self._terrain_masks[terrain_name]
            if self._terrain_has_envs[terrain_name]:
                terrain_levels = levels[terrain_mask]
                mean_level = torch.mean(terrain_levels)
                current_max = torch.max(terrain_levels)
                self._max_levels_reached[terrain_index] = torch.maximum(
                    self._max_levels_reached[terrain_index], current_max
                )
                l9_ratio = torch.mean((terrain_levels >= max_level - 0.5).float())
                l7_plus_ratio = torch.mean((terrain_levels >= max(0.0, max_level - 2.5)).float())
                reset_mask = terrain_mask[ids] & active_episode
                if bool(reset_mask.any()):
                    batch_up = move_up[reset_mask].float().mean()
                    batch_down = move_down[reset_mask].float().mean()
                    if not bool(self._rate_seen[terrain_index]):
                        self._up_rate[terrain_index] = batch_up
                        self._down_rate[terrain_index] = batch_down
                        self._rate_seen[terrain_index] = True
                    else:
                        self._up_rate[terrain_index] = 0.9 * self._up_rate[terrain_index] + 0.1 * batch_up
                        self._down_rate[terrain_index] = 0.9 * self._down_rate[terrain_index] + 0.1 * batch_down
                if has_split and terrain_name in ("pyramid_stairs_inv", "pyramid_stairs", "wide_stairs_up", "hf_pyramid_slope_inv"):
                    tm_sub = terrain_mask & t_mask
                    sm_sub = terrain_mask & s_mask
                    if bool(tm_sub.any()):
                        statistics[f"{terrain_name}/teacher_mean_level"] = torch.mean(levels[tm_sub])
                    if bool(sm_sub.any()):
                        s_lvls = levels[sm_sub]
                        statistics[f"{terrain_name}/student_mean_level"] = torch.mean(s_lvls)
                        statistics[f"{terrain_name}/student_l7_plus_ratio"] = torch.mean(
                            (s_lvls >= max(0.0, max_level - 2.5)).float()
                        )
                        statistics[f"{terrain_name}/student_l9_ratio"] = torch.mean(
                            (s_lvls >= max_level - 0.5).float()
                        )
                        if terrain_name == "pyramid_stairs_inv" and bool(self._high_stair_anchor_mask.any()):
                            free_sm = sm_sub & (~self._high_stair_anchor_mask)
                            if bool(free_sm.any()):
                                statistics["pyramid_stairs_inv/free_student_mean_level"] = torch.mean(levels[free_sm])
            else:
                mean_level = torch.tensor(-1.0, device=env.device)
                l9_ratio = torch.tensor(0.0, device=env.device)
                l7_plus_ratio = torch.tensor(0.0, device=env.device)

            statistics[f"{terrain_name}/mean_level"] = mean_level
            statistics[f"{terrain_name}/max_level_reached"] = self._max_levels_reached[terrain_index]
            statistics[f"{terrain_name}/l9_ratio"] = l9_ratio
            statistics[f"{terrain_name}/l7_plus_ratio"] = l7_plus_ratio
            statistics[f"{terrain_name}/up_rate"] = self._up_rate[terrain_index]
            statistics[f"{terrain_name}/down_rate"] = self._down_rate[terrain_index]
        return statistics


@configclass
class ThunderRLGymVelocityCommandCfg(RLGymVelCommandCfg):
    class_type: type = ThunderRLGymVelocityCommand
    ranges: RLGymVelCommandCfg.Ranges = RLGymVelCommandCfg.Ranges(**FRESH_INIT_COMMAND_RANGES)
    command_range_curriculum: list[dict] = deepcopy(FRESH_COMMAND_RANGE_CURRICULUM)
    limit_vel_curriculum: list[dict] = deepcopy(Go2CommandsCfg().base_velocity.limit_vel_curriculum)
    terrain_max_command_ranges: dict = terrain_command_ranges()
    stair_resampling_time: float = STAIR_COMMAND_RESAMPLING_TIME_S
    stair_up_reverse_climb_prob: float = STAIR_UP_REVERSE_CLIMB_PROB
    stair_up_reverse_max_level: int = STAIR_UP_REVERSE_MAX_LEVEL
    stair_up_low_level_fast_straight_prob: float = STAIR_UP_LOW_LEVEL_FAST_STRAIGHT_PROB
    stair_up_low_level_fast_straight_max_level: int = STAIR_UP_LOW_LEVEL_FAST_STRAIGHT_MAX_LEVEL
    stair_up_l9_fast_straight_prob: float = STAIR_UP_L9_FAST_STRAIGHT_PROB
    stair_straight_cmd_prob: float = STAIR_STRAIGHT_CMD_PROB
    flat_straight_cmd_prob: float = FLAT_STRAIGHT_CMD_PROB
    stair_omni_cmd_prob: float = STAIR_OMNI_CMD_PROB
    stair_transient_burst_prob: float = STAIR_TRANSIENT_BURST_PROB
    stair_transient_min_s: float = STAIR_TRANSIENT_MIN_S
    stair_transient_max_s: float = STAIR_TRANSIENT_MAX_S
    enable_aggressive_bursts: bool = ENABLE_AGGRESSIVE_BURSTS
    aggressive_burst_prob: float = AGGRESSIVE_BURST_PROB
    aggressive_burst_min_s: float = AGGRESSIVE_BURST_MIN_S
    aggressive_burst_max_s: float = AGGRESSIVE_BURST_MAX_S
    aggressive_burst_min_speed_iter: float = AGGRESSIVE_BURST_MIN_SPEED_ITER
    pure_yaw_spin_prob: float = PURE_YAW_SPIN_PROB
