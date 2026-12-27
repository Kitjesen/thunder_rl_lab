"""Go2 command sampling with smooth linear speed curriculum and yaw-aware terrain grading.

Combines Thunder's exact elapsed-interval command budget with lope_rl_lab's
linearly interpolated speed milestones, yaw-invariant demotion guard, clean-climb
promotion (no promotion on early termination), and per-terrain L9 / L7+ / up-down telemetry.
"""

from copy import deepcopy
import math

import torch
from isaaclab.utils import configclass
from isaaclab.utils.math import euler_xyz_from_quat
from go2_rl_lab.cmd_utils.rl_gym_cmd import (
    RLGymVelCommand,
    RLGymVelCommandCfg,
    _apply_command_clip_rules,
)
from go2_rl_lab.tasks.mixed.env_cfg import CommandsCfg as Go2CommandsCfg
from go2_rl_lab.tasks.mixed.mdp.curriculums import TerrainLevelsVelGym
from go2_rl_lab.utils.terrains import get_assigned_terrain_masks

from .dynamic_sampler import (
    DEFAULT_STAIR_SUBMIX_PROBS,
    rebalance_reset_env_terrains,
)

from .config import (
    AGGRESSIVE_BURST_MAX_S,
    AGGRESSIVE_BURST_MIN_S,
    AGGRESSIVE_BURST_MIN_SPEED_ITER,
    AGGRESSIVE_BURST_PROB,
    CORRIDOR_APPROACH_MAX_WZ_RAD_S,
    FLAT_ACCEL_DECEL_STEP_PROB,
    FLAT_ARC_TURN_PROB,
    FLAT_HIGH_SPEED_STRAIGHT_PROB,
    FLAT_LONG_STANDSTILL_FRESH_PROB,
    FLAT_LONG_STANDSTILL_MAX_S,
    FLAT_LONG_STANDSTILL_MIN_S,
    FLAT_LONG_STANDSTILL_PROB,
    FLAT_LOW_SPEED_BAND_PROB,
    FLAT_LOW_SPEED_RANGE_MPS,
    FLAT_OMNI_STRAFE_PROB,
    FLAT_PURE_YAW_BAND_PROB,
    OMNI_TO_STOP_SNAP_PROB,
    PURE_YAW_SPIN_PROB,
    STAIR_COMMAND_RANGES,
    STAIR_COMMAND_RESAMPLING_TIME_S,
    SLOPE_PARKING_PROB,
    STAIR_LATERAL_DIAGONAL_PROB,
    STAIR_LATERAL_HOLD_MAX_S,
    STAIR_LATERAL_HOLD_MIN_S,
    STAIR_MANEUVER_APPROACH_MAX_S,
    STAIR_MANEUVER_APPROACH_MIN_S,
    STAIR_MANEUVER_CORRIDOR_REV_MAX_S,
    STAIR_MANEUVER_CORRIDOR_REV_MIN_X_M,
    STAIR_MANEUVER_HOLD_MAX_S,
    STAIR_MANEUVER_HOLD_MIN_S,
    STAIR_MANEUVER_PROB,
    STAIR_MANEUVER_PROMOTE_PROGRESS_RATIO,
    STAIR_MANEUVER_YAW_HOLD_MAX_S,
    STAIR_MANEUVER_YAW_HOLD_MIN_S,
    STAIR_MID_STOP_MAX_S,
    STAIR_MID_STOP_MIN_S,
    STAIR_MID_STOP_PROB,
    STAIR_SLOW_CREEP_PROB,
    STAIR_SLOW_CREEP_RANGE_MPS,
    STAIR_SPEED_RAMP_END_ITER,
    STAIR_SPEED_RAMP_REV_START_MPS,
    STAIR_SPEED_RAMP_START_ITER,
    STAIR_SPEED_RAMP_START_MPS,
    CURRICULUM_HIGHSPEED_DEMOTE_EXEMPT_MPS,
    CURRICULUM_STALL_SPEED_CAP_MPS,
    NON_CORRIDOR_PROMOTE_MARGIN_M,
    STAIR_STALL_PROGRESS_RATIO,
    STAIR_STRAIGHT_CMD_PROB,
    STANDSTILL_TO_ARC_SNAP_PROB,
    STANDSTILL_TO_SPRINT_MAX_MPS,
    STANDSTILL_TO_SPRINT_MIN_MPS,
    STANDSTILL_TO_SPRINT_SNAP_PROB,
    STANDSTILL_TO_STRAFE_MAX_MPS,
    STANDSTILL_TO_STRAFE_MIN_MPS,
    STANDSTILL_TO_STRAFE_SNAP_PROB,
    STANDSTILL_TO_YAW_SNAP_MAX_RAD_S,
    STANDSTILL_TO_YAW_SNAP_MIN_RAD_S,
    STANDSTILL_TO_YAW_SNAP_PROB,
    WARMSTART_SPEED_CATCHUP_RATE,
    compute_terrain_level_updates,
    effective_speed_curriculum_iter,
    interpolate_command_ranges,
    sample_aggressive_maneuver_commands,
    sample_stair_maneuver_commands,
)
from .mdp.terms import (
    CROSSFALL_TERRAINS,
    ONE_WAY_MOUNTAIN_TERRAINS,
    RAMP_JUMP_TERRAINS,
    SLOPE_TERRAINS,
    STAIRS_UP_TERRAINS,
    TerrainProgress,
    _terrain_type_mask,
    corridor_stairs,
    env_indices,
    ramp_stairs,
    stairs,
)

_AXES = ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")

# Both pyramid families start in the centre: the inverted one climbs outward.
# New v0.0.5 terrains map to an existing Go2 upstream key, then receive exact range overrides below.
TERRAIN_COMMAND_SOURCE = {
    "flat": "flat",
    "pyramid_stairs": "stairs_down",
    "pyramid_stairs_inv": "stairs_up",
    "long_stairs_up": "stairs_up",
    "wide_stairs_up": "stairs_up",
    "wide_stairs_down": "stairs_down",
    "taishan_irregular_stairs": "stairs_up",
    "ramp_stair_split_up": "stairs_up",
    "ramp_stair_split_down": "stairs_down",
    "single_curb_step": "small_squares",
    "ramp_jump_drop": "flat",
    "mountain_platform_gap": "flat",
    "mountain_boulder_log": "small_squares",
    "mountain_scree_slope": "slope_up",
    "mountain_narrow_bridge": "flat",
    "boxes": "small_squares",
    "random_rough": "rough_slope",
    "hf_pyramid_slope": "slope_down",
    "hf_pyramid_slope_inv": "slope_up",
    "crossfall": "slope_down",
    "skew_threshold": "wave",
    "shallow_gutter": "wave",
    "offset_pavers": "small_squares",
    "wave": "wave",
}

# Only the six original non-stair terrains receive 35% aggressive braking/reversal bursts;
# new specialized obstacle/crossfall/ramp-stair terrains stay on steady traversal commands.
AGGRESSIVE_BURST_TERRAINS = (
    "flat",
    "boxes",
    "random_rough",
    "wave",
)

# v0.0.19t: Symmetric [-2.5, +2.5] m/s across all non-flat terrains & [-2.5, +3.8] m/s on flat!
# Guarantees 100% pure-flat Bayesian prior for >2.5 m/s sprints while opening full +-2.5 m/s reverse & all-terrain capability.
TERRAIN_COMMAND_OVERRIDES = {
    "flat": {"lin_vel_x": (-2.5, 3.8), "lin_vel_y": (-1.0, 1.0), "ang_vel_yaw": (-3.0, 3.0)},
    "pyramid_stairs": STAIR_COMMAND_RANGES,
    "pyramid_stairs_inv": STAIR_COMMAND_RANGES,
    "long_stairs_up": {"lin_vel_x": (-2.5, 2.5), "lin_vel_y": (-0.45, 0.45), "ang_vel_yaw": (-1.4, 1.4)},
    "wide_stairs_up": {"lin_vel_x": (-2.5, 2.5), "lin_vel_y": (-0.45, 0.45), "ang_vel_yaw": (-1.4, 1.4)},
    "wide_stairs_down": {"lin_vel_x": (-2.5, 2.5), "lin_vel_y": (-0.45, 0.45), "ang_vel_yaw": (-1.4, 1.4)},
    "taishan_irregular_stairs": {"lin_vel_x": (0.20, 2.5), "lin_vel_y": (-0.30, 0.30), "ang_vel_yaw": (-1.0, 1.0)},
    "ramp_stair_split_up": {"lin_vel_x": (-2.5, 2.5), "lin_vel_y": (-0.4, 0.4), "ang_vel_yaw": (-0.8, 0.8)},
    "ramp_stair_split_down": {"lin_vel_x": (-2.5, 2.5), "lin_vel_y": (-0.4, 0.4), "ang_vel_yaw": (-0.8, 0.8)},
    "single_curb_step": {"lin_vel_x": (-2.5, 2.5), "lin_vel_y": (-0.45, 0.45), "ang_vel_yaw": (-0.9, 0.9)},
    "ramp_jump_drop": {"lin_vel_x": (0.55, 2.5), "lin_vel_y": (-0.25, 0.25), "ang_vel_yaw": (-0.35, 0.35)},
    "mountain_platform_gap": {"lin_vel_x": (0.65, 2.5), "lin_vel_y": (-0.20, 0.20), "ang_vel_yaw": (-0.25, 0.25)},
    "mountain_boulder_log": {"lin_vel_x": (0.45, 2.5), "lin_vel_y": (-0.35, 0.35), "ang_vel_yaw": (-0.8, 0.8)},
    "mountain_scree_slope": {"lin_vel_x": (0.60, 2.5), "lin_vel_y": (-0.35, 0.35), "ang_vel_yaw": (-0.7, 0.7)},
    "mountain_narrow_bridge": {"lin_vel_x": (0.50, 2.5), "lin_vel_y": (-0.10, 0.10), "ang_vel_yaw": (-0.20, 0.20)},
    "hf_pyramid_slope": {"lin_vel_x": (-2.5, 2.5), "lin_vel_y": (-0.3, 0.3), "ang_vel_yaw": (-0.8, 0.8)},
    "hf_pyramid_slope_inv": {"lin_vel_x": (-2.5, 2.5), "lin_vel_y": (-0.3, 0.3), "ang_vel_yaw": (-0.8, 0.8)},
    "crossfall": {"lin_vel_x": (-2.5, 2.5), "lin_vel_y": (-0.4, 0.4), "ang_vel_yaw": (-0.8, 0.8)},
    "skew_threshold": {"lin_vel_x": (-2.5, 2.5), "lin_vel_y": (-0.35, 0.35), "ang_vel_yaw": (-0.8, 0.8)},
    "shallow_gutter": {"lin_vel_x": (-2.5, 2.5), "lin_vel_y": (-0.35, 0.35), "ang_vel_yaw": (-0.8, 0.8)},
    "offset_pavers": {"lin_vel_x": (-2.5, 2.5), "lin_vel_y": (-0.35, 0.35), "ang_vel_yaw": (-0.8, 0.8)},
    "boxes": {"lin_vel_x": (-2.5, 2.5), "lin_vel_y": (-0.6, 0.6), "ang_vel_yaw": (-1.2, 1.2)},
    "random_rough": {"lin_vel_x": (-2.5, 2.5), "lin_vel_y": (-1.0, 1.0), "ang_vel_yaw": (-1.5, 1.5)},
    "wave": {"lin_vel_x": (-2.5, 2.5), "lin_vel_y": (-0.6, 0.6), "ang_vel_yaw": (-1.2, 1.2)},
}

# Terrains where low-friction ceramic-tile climbing naturally runs at 0.35-0.55x max command speed
# without stalling; relax stall demotion threshold from 0.50 -> STAIR_STALL_PROGRESS_RATIO (0.35).
STAIR_STALL_RELAXED_TERRAINS = (
    "pyramid_stairs",
    "pyramid_stairs_inv",
    "long_stairs_up",
    "wide_stairs_up",
    "wide_stairs_down",
    "taishan_irregular_stairs",
    "ramp_stair_split_up",
    "ramp_stair_split_down",
    "hf_pyramid_slope",
    "hf_pyramid_slope_inv",
    "mountain_scree_slope",
    "mountain_boulder_log",
)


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
        self.speed_curriculum_iter = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.cumulative_updates_metric = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.transient_timer = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self._prev_command_b = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)
        self.had_stair_maneuver = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.pending_stair_maneuver = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.had_slope_park = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.pending_slope_park = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.ep_max_cmd_lin = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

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

    def _corridor_cos_yaw_sign(self, env_ids: torch.Tensor, bw_fallback: torch.Tensor) -> torch.Tensor:
        """Return +1 when body +X/+Y align with world +X/+Y (cos(yaw) >= 0) and -1 when facing backward (cos(yaw) < 0).

        Uses live ``robot.data.root_quat_w`` so body-frame corridor safety guards remain exact on both
        ``bw_corr`` (yaw=pi) spawns AND after mid-stair 180-deg spot-yaw turns; falls back cleanly to
        ``bw_fallback`` in minimal unit-test mocks without quaternions.
        """
        robot = getattr(self, "robot", None)
        rdata = getattr(robot, "data", None) if robot is not None else None
        q_raw = getattr(rdata, "root_quat_w", None) if rdata is not None else None
        if q_raw is not None:
            q_t = q_raw.torch if hasattr(q_raw, "torch") else q_raw
            if isinstance(q_t, torch.Tensor) and q_t.ndim == 2 and q_t.shape[1] == 4 and q_t.shape[0] > int(env_ids.max().item()) if len(env_ids) else False:
                _, _, yaw = euler_xyz_from_quat(q_t[env_ids])
                return torch.where(torch.cos(yaw) < 0.0, -1.0, 1.0)
        return torch.where(bw_fallback, -1.0, 1.0)

    def _stair_speed_caps(self) -> tuple[float, float, float]:
        """Return ``(v_rev_cap, v_fwd_cap, alpha_ramp)`` for progressive stair speed curriculum.

        Iter 0..50 holds exact 19n native stair bounds ``[-0.75, +1.00] m/s`` (zero collapse during
        Critic warmup & settle); iter 50..650 smoothly ramps both directions to ``[-2.50, +2.50] m/s``.
        """
        if not getattr(self.cfg, "enable_stair_speed_ramp", True):
            return 2.50, 2.50, 1.0
        steps_per_it = max(float(getattr(self.cfg, "num_steps_per_iter", 24)), 1.0)
        local_it = float(getattr(self._env, "common_step_counter", 0)) / steps_per_it
        ramp_span = max(float(STAIR_SPEED_RAMP_END_ITER - STAIR_SPEED_RAMP_START_ITER), 1.0)
        alpha = max(0.0, min(1.0, (local_it - float(STAIR_SPEED_RAMP_START_ITER)) / ramp_span))
        v_fwd = float(STAIR_SPEED_RAMP_START_MPS) + alpha * (2.50 - float(STAIR_SPEED_RAMP_START_MPS))
        v_rev = float(STAIR_SPEED_RAMP_REV_START_MPS) + alpha * (2.50 - float(STAIR_SPEED_RAMP_REV_START_MPS))
        return v_rev, v_fwd, alpha

    def _update_env_command_ranges(self):
        """Clamp stair ``_env_command_ranges`` directly by progressive stair speed cap (ZERO leaks!)."""
        super()._update_env_command_ranges()
        v_rev_cap, v_fwd_cap, _ = self._stair_speed_caps()
        if (v_rev_cap < 2.50 - 1.0e-5) or (v_fwd_cap < 2.50 - 1.0e-5):
            try:
                stair_all = stairs(self._env) | ramp_stairs(self._env) | corridor_stairs(self._env)
            except Exception:
                stair_all = None
            if stair_all is not None and bool(stair_all.any()):
                self._env_command_ranges[stair_all, 0, 0] = self._env_command_ranges[stair_all, 0, 0].clamp(min=-v_rev_cap)
                self._env_command_ranges[stair_all, 0, 1] = self._env_command_ranges[stair_all, 0, 1].clamp(max=v_fwd_cap)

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

    def _add_limit_yaw_to_zero_commands(self, env_ids: torch.Tensor):
        """Sample realistic joystick pure-yaw snaps in +- [1.0, 2.2] rad/s instead of only +-3.0."""
        if self.cfg.limit_ang_vel_at_zero_command_prob <= 0.0 or len(env_ids) == 0:
            return
        add_yaw_mask = (
            torch.rand(len(env_ids), device=self.device) < self.cfg.limit_ang_vel_at_zero_command_prob
        )
        add_yaw_env_ids = env_ids[add_yaw_mask]
        if len(add_yaw_env_ids) == 0:
            return
        k = len(add_yaw_env_ids)
        sign = torch.where(torch.rand(k, device=self.device) < 0.5, -1.0, 1.0)
        lo_m = float(STANDSTILL_TO_YAW_SNAP_MIN_RAD_S)
        hi_m = float(STANDSTILL_TO_YAW_SNAP_MAX_RAD_S)
        u_y = torch.rand(k, device=self.device)
        m_lo = lo_m + (min(0.72, hi_m) - lo_m) * torch.rand(k, device=self.device)
        m_mid = 0.72 + (min(1.45, hi_m) - 0.72) * torch.rand(k, device=self.device)
        m_hi = 1.45 + max(0.0, hi_m - 1.45) * torch.rand(k, device=self.device)
        mag = torch.where(u_y < 0.40, m_lo, torch.where(u_y < 0.70, m_mid, m_hi))
        wz_lo = self.env_command_ranges["ang_vel_yaw"][add_yaw_env_ids, 0]
        wz_hi = self.env_command_ranges["ang_vel_yaw"][add_yaw_env_ids, 1]
        self.velocity_command_b[add_yaw_env_ids, 2] = (sign * mag).clamp(wz_lo, wz_hi)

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

        corridor_mask = corridor_stairs(self._env)[ids]
        stair_mask = (stairs(self._env) | ramp_stairs(self._env))[ids] | corridor_mask
        # On one-way corridor stairs, steady non-maneuver commands always traverse +X onto the stairs
        # rather than reversing 10 s into the 0.4 m rear transition cliff wall (only bounded <=1.6 s
        # mid-stair maneuvers with rel_x >= STAIR_MANEUVER_CORRIDOR_REV_MIN_X_M may command -vx).
        ep_len = self._env.episode_length_buf[ids]
        origins = getattr(getattr(self._env, "scene", None), "env_origins", None)
        pos_attr = getattr(getattr(self.robot, "data", None), "root_pos_w", None)
        if origins is not None and pos_attr is not None:
            pos_t = pos_attr.torch if hasattr(pos_attr, "torch") else pos_attr
            corridor_rel_x = pos_t[ids, 0] - origins[ids, 0]
            corridor_rel_y = pos_t[ids, 1] - origins[ids, 1]
            corridor_near_back = corridor_mask & ((ep_len < 80) | (corridor_rel_x < float(STAIR_MANEUVER_CORRIDOR_REV_MIN_X_M)))
            corridor_safe_spot_yaw = (
                corridor_mask
                & (ep_len >= 80)
                & (corridor_rel_x >= float(STAIR_MANEUVER_CORRIDOR_REV_MIN_X_M))
                & (corridor_rel_x <= 4.4)
                & (corridor_rel_y.abs() <= 1.3)
            )
        else:
            corridor_near_back = corridor_mask & (ep_len < 80)
            corridor_safe_spot_yaw = torch.zeros_like(corridor_mask)
        bw_buf = getattr(self._env, "_thunder_corridor_backward_spawn", None)
        if bw_buf is not None:
            bw_corr = corridor_mask & bw_buf.to(device=self.device)[ids].bool()
        else:
            bw_corr = torch.zeros_like(corridor_mask)
        fwd_corr = corridor_mask & (~bw_corr)
        corridor_neg_vx = fwd_corr & (self.velocity_command_b[ids, 0] < 0.0)
        if bool(corridor_neg_vx.any()):
            cs_ids = ids[corridor_neg_vx]
            self.velocity_command_b[cs_ids, 0] = self.velocity_command_b[cs_ids, 0].abs().clamp(
                max=self._env_command_ranges[cs_ids, 0, 1]
            )
            self._requested_velocity_command_b[cs_ids, 0] = self.velocity_command_b[cs_ids, 0]
        corridor_bw_pos_vx = bw_corr & (self.velocity_command_b[ids, 0] > 0.0)
        if bool(corridor_bw_pos_vx.any()):
            cs_bw_ids = ids[corridor_bw_pos_vx]
            self.velocity_command_b[cs_bw_ids, 0] = (-self.velocity_command_b[cs_bw_ids, 0].abs()).clamp(
                min=self._env_command_ranges[cs_bw_ids, 0, 0]
            )
            self._requested_velocity_command_b[cs_bw_ids, 0] = self.velocity_command_b[cs_bw_ids, 0]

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

            # Direct standstill -> single-tick pure-yaw snap & straight sprint step-launch so 10-frame
            # Student history densely covers both (0,0,0) -> (0,0,+-wz) AND (0,0,0) -> (+2.0..+3.8,0,0).
            snap_prob = float(getattr(self.cfg, "standstill_to_yaw_snap_prob", STANDSTILL_TO_YAW_SNAP_PROB))
            sprint_prob = float(getattr(self.cfg, "standstill_to_sprint_snap_prob", STANDSTILL_TO_SPRINT_SNAP_PROB))
            strafe_snap_prob = float(getattr(self.cfg, "standstill_to_strafe_snap_prob", STANDSTILL_TO_STRAFE_SNAP_PROB))
            was_standing = (
                burst_eligible
                & (torch.linalg.vector_norm(prev_cmd, dim=1) < 0.15)
                & (self._env.episode_length_buf[ids] >= 15)
            )
            snap_mask = torch.zeros(len(ids), dtype=torch.bool, device=self.device)
            sprint_mask = torch.zeros(len(ids), dtype=torch.bool, device=self.device)
            if snap_prob > 0.0:
                snap_mask = was_standing & (torch.rand(len(ids), device=self.device) < snap_prob)
                if bool(snap_mask.any()):
                    snap_ids = ids[snap_mask]
                    k_snap = len(snap_ids)
                    snap_dir = torch.where(torch.rand(k_snap, device=self.device) < 0.5, -1.0, 1.0)
                    lo_m = float(STANDSTILL_TO_YAW_SNAP_MIN_RAD_S)
                    hi_m = float(STANDSTILL_TO_YAW_SNAP_MAX_RAD_S)
                    u_sn = torch.rand(k_snap, device=self.device)
                    sn_lo = lo_m + (min(0.72, hi_m) - lo_m) * torch.rand(k_snap, device=self.device)
                    sn_mid = 0.72 + (min(1.45, hi_m) - 0.72) * torch.rand(k_snap, device=self.device)
                    sn_hi = 1.45 + max(0.0, hi_m - 1.45) * torch.rand(k_snap, device=self.device)
                    snap_mag = torch.where(u_sn < 0.40, sn_lo, torch.where(u_sn < 0.70, sn_mid, sn_hi))
                    wz_lo = self._env_command_ranges[snap_ids, 2, 0]
                    wz_hi = self._env_command_ranges[snap_ids, 2, 1]
                    snap_cmd = torch.zeros((k_snap, 3), device=self.device, dtype=self.velocity_command_b.dtype)
                    snap_cmd[:, 2] = (snap_dir * snap_mag).clamp(wz_lo, wz_hi)
                    self.velocity_command_b[snap_ids] = snap_cmd
                    self._requested_velocity_command_b[snap_ids] = snap_cmd
                    if getattr(self.cfg, "command_clip_rules", None):
                        _apply_command_clip_rules(
                            self.velocity_command_b, snap_ids, self.cfg.command_clip_rules
                        )
                        self._requested_velocity_command_b[snap_ids] = self.velocity_command_b[snap_ids]
                    self.time_left[snap_ids] = torch.empty(
                        k_snap, device=self.device, dtype=self.time_left.dtype
                    ).uniform_(1.5, 3.0)
                    burst_mask = burst_mask | snap_mask

            if sprint_prob > 0.0:
                on_flat_stand = was_standing & (~snap_mask) & _terrain_type_mask(self._env, ("flat",))[ids]
                sprint_mask = on_flat_stand & (torch.rand(len(ids), device=self.device) < sprint_prob)
                if bool(sprint_mask.any()):
                    sp_ids = ids[sprint_mask]
                    k_sp = len(sp_ids)
                    sp_fwd_m = torch.rand(k_sp, device=self.device) < 0.62
                    sp_sign = torch.where(sp_fwd_m, 1.0, -1.0)
                    lo_s = float(STANDSTILL_TO_SPRINT_MIN_MPS)
                    hi_s = float(STANDSTILL_TO_SPRINT_MAX_MPS)
                    b1 = min(max(1.50, lo_s), hi_s)
                    b2 = min(max(2.50, b1), hi_s)
                    u_sp = torch.rand(k_sp, device=self.device)
                    b_ultra = min(max(2.95, b2), hi_s)
                    sp_low = lo_s + (b1 - lo_s) * torch.rand(k_sp, device=self.device)
                    sp_mid = b1 + (b_ultra - b1) * torch.rand(k_sp, device=self.device)
                    sp_ultra = b_ultra + (hi_s - b_ultra) * torch.rand(k_sp, device=self.device)
                    sp_mag_fwd = torch.where(u_sp < 0.12, sp_low, torch.where(u_sp < 0.35, sp_mid, sp_ultra))
                    sp_mag_rev = torch.where(u_sp < 0.25, lo_s + (1.60 - lo_s) * torch.rand(k_sp, device=self.device), 1.60 + (2.50 - 1.60) * torch.rand(k_sp, device=self.device))
                    sp_mag = torch.where(sp_fwd_m, sp_mag_fwd, sp_mag_rev)
                    vx_lo = self._env_command_ranges[sp_ids, 0, 0]
                    vx_hi = self._env_command_ranges[sp_ids, 0, 1]
                    sp_cmd = torch.zeros((k_sp, 3), device=self.device, dtype=self.velocity_command_b.dtype)
                    sp_cmd[:, 0] = (sp_sign * sp_mag).clamp(vx_lo, vx_hi)
                    self.velocity_command_b[sp_ids] = sp_cmd
                    self._requested_velocity_command_b[sp_ids] = sp_cmd
                    if getattr(self.cfg, "command_clip_rules", None):
                        _apply_command_clip_rules(
                            self.velocity_command_b, sp_ids, self.cfg.command_clip_rules
                        )
                        self._requested_velocity_command_b[sp_ids] = self.velocity_command_b[sp_ids]
                    self.time_left[sp_ids] = torch.empty(
                        k_sp, device=self.device, dtype=self.time_left.dtype
                    ).uniform_(2.0, 3.5)
                    burst_mask = burst_mask | sprint_mask

            strafe_snap_mask = torch.zeros(len(ids), dtype=torch.bool, device=self.device)
            if strafe_snap_prob > 0.0:
                on_flat_strafe_stand = (
                    was_standing
                    & (~snap_mask)
                    & (~sprint_mask)
                    & _terrain_type_mask(self._env, ("flat",))[ids]
                )
                strafe_snap_mask = on_flat_strafe_stand & (torch.rand(len(ids), device=self.device) < strafe_snap_prob)
                if bool(strafe_snap_mask.any()):
                    st_ids = ids[strafe_snap_mask]
                    k_st = len(st_ids)
                    st_sign = torch.where(torch.rand(k_st, device=self.device) < 0.5, -1.0, 1.0)
                    lo_st = float(STANDSTILL_TO_STRAFE_MIN_MPS)
                    hi_st = float(STANDSTILL_TO_STRAFE_MAX_MPS)
                    st_mag = lo_st + (hi_st - lo_st) * torch.rand(k_st, device=self.device)
                    vy_lo = self._env_command_ranges[st_ids, 1, 0]
                    vy_hi = self._env_command_ranges[st_ids, 1, 1]
                    st_cmd = torch.zeros((k_st, 3), device=self.device, dtype=self.velocity_command_b.dtype)
                    st_cmd[:, 1] = (st_sign * st_mag).clamp(vy_lo, vy_hi)
                    self.velocity_command_b[st_ids] = st_cmd
                    self._requested_velocity_command_b[st_ids] = st_cmd
                    if getattr(self.cfg, "command_clip_rules", None):
                        _apply_command_clip_rules(
                            self.velocity_command_b, st_ids, self.cfg.command_clip_rules
                        )
                        self._requested_velocity_command_b[st_ids] = self.velocity_command_b[st_ids]
                    self.time_left[st_ids] = torch.empty(
                        k_st, device=self.device, dtype=self.time_left.dtype
                    ).uniform_(2.0, 3.5)
                    burst_mask = burst_mask | strafe_snap_mask

            arc_snap_prob = float(getattr(self.cfg, "standstill_to_arc_snap_prob", STANDSTILL_TO_ARC_SNAP_PROB))
            if arc_snap_prob > 0.0:
                on_flat_arc_stand = (
                    was_standing
                    & (~snap_mask)
                    & (~sprint_mask)
                    & (~strafe_snap_mask)
                    & _terrain_type_mask(self._env, ("flat",))[ids]
                )
                arc_snap_mask = on_flat_arc_stand & (torch.rand(len(ids), device=self.device) < arc_snap_prob)
                if bool(arc_snap_mask.any()):
                    as_ids = ids[arc_snap_mask]
                    k_as = len(as_ids)
                    dt_as = self.velocity_command_b.dtype
                    as_vx = 1.00 + 1.00 * torch.rand(k_as, device=self.device, dtype=dt_as)
                    as_wz_sign = torch.where(torch.rand(k_as, device=self.device) < 0.5, -1.0, 1.0).to(dt_as)
                    as_wz = as_wz_sign * (0.40 + 0.50 * torch.rand(k_as, device=self.device, dtype=dt_as))
                    as_cmd = torch.zeros((k_as, 3), device=self.device, dtype=dt_as)
                    as_cmd[:, 0] = as_vx.clamp(
                        self._env_command_ranges[as_ids, 0, 0], self._env_command_ranges[as_ids, 0, 1]
                    )
                    as_cmd[:, 2] = as_wz.clamp(
                        self._env_command_ranges[as_ids, 2, 0], self._env_command_ranges[as_ids, 2, 1]
                    )
                    self.velocity_command_b[as_ids] = as_cmd
                    self._requested_velocity_command_b[as_ids] = as_cmd
                    if getattr(self.cfg, "command_clip_rules", None):
                        _apply_command_clip_rules(
                            self.velocity_command_b, as_ids, self.cfg.command_clip_rules
                        )
                        self._requested_velocity_command_b[as_ids] = self.velocity_command_b[as_ids]
                    self.time_left[as_ids] = torch.empty(
                        k_as, device=self.device, dtype=self.time_left.dtype
                    ).uniform_(2.5, 4.0)
                    burst_mask = burst_mask | arc_snap_mask

            # Direct active lateral/pure-yaw -> (0,0,0) velvet-stop snaps on flat ground so stopping from
            # strafing & spinning is densely practiced with smooth velocity-aware stiffness handoff.
            omni_stop_prob = float(getattr(self.cfg, "omni_to_stop_snap_prob", OMNI_TO_STOP_SNAP_PROB))
            if omni_stop_prob > 0.0:
                was_flat_omni = (
                    _terrain_type_mask(self._env, ("flat",))[ids]
                    & (~stair_mask)
                    & (~burst_mask)
                    & (self._env.episode_length_buf[ids] >= 15)
                    & (
                        (prev_cmd[:, 1].abs() >= 0.25)
                        | ((torch.linalg.vector_norm(prev_cmd[:, :2], dim=1) < 0.20) & (prev_cmd[:, 2].abs() >= 0.40))
                    )
                )
                omni_stop_mask = was_flat_omni & (torch.rand(len(ids), device=self.device) < omni_stop_prob)
                if bool(omni_stop_mask.any()):
                    os_ids = ids[omni_stop_mask]
                    self.velocity_command_b[os_ids] = 0.0
                    self._requested_velocity_command_b[os_ids] = 0.0
                    self.time_left[os_ids] = torch.empty(
                        len(os_ids), device=self.device, dtype=self.time_left.dtype
                    ).uniform_(1.5, 2.5)
                    burst_mask = burst_mask | omni_stop_mask

            # v0.0.19h: Dedicated straight flat accel/decel/stop step transitions covering 0.5..2.6 m/s
            ad_prob = float(getattr(self.cfg, "flat_accel_decel_step_prob", FLAT_ACCEL_DECEL_STEP_PROB))
            if ad_prob > 0.0:
                was_flat_straight = (
                    _terrain_type_mask(self._env, ("flat",))[ids]
                    & (~stair_mask)
                    & (~burst_mask)
                    & (self._env.episode_length_buf[ids] >= 15)
                    & (prev_cmd[:, 0].abs() >= 0.25)
                    & (prev_cmd[:, 1].abs() < 0.15)
                    & (prev_cmd[:, 2].abs() < 0.15)
                )
                ad_mask = was_flat_straight & (torch.rand(len(ids), device=self.device) < ad_prob)
                if bool(ad_mask.any()):
                    ad_ids = ids[ad_mask]
                    k_ad = len(ad_ids)
                    dt_ad = self.velocity_command_b.dtype
                    u_ad = torch.rand(k_ad, device=self.device, dtype=dt_ad)
                    ad_cmd = torch.zeros((k_ad, 3), device=self.device, dtype=dt_ad)
                    p_vx = prev_cmd[ad_mask, 0]
                    p_sgn = torch.where(p_vx >= 0.0, 1.0, -1.0).to(dt_ad)
                    # 40% clean stop (0,0,0); 40% straight speed step in [0.5, 2.6]; 20% gentle reversal +-[0.8, 1.8]
                    is_step = (u_ad >= 0.40) & (u_ad < 0.80)
                    is_rev = u_ad >= 0.80
                    # Push speed steps to the opposite side of 1.55 m/s so accel & decel steps have real delta
                    step_hi = 1.55 + 1.05 * torch.rand(k_ad, device=self.device, dtype=dt_ad)
                    step_lo = 0.50 + 0.90 * torch.rand(k_ad, device=self.device, dtype=dt_ad)
                    step_mag = torch.where(p_vx.abs() < 1.55, step_hi, step_lo)
                    rev_mag = 0.80 + 1.00 * torch.rand(k_ad, device=self.device, dtype=dt_ad)
                    ad_vx = torch.where(is_step, p_sgn * step_mag, torch.where(is_rev, -p_sgn * rev_mag, torch.zeros_like(p_vx)))
                    ad_cmd[:, 0] = ad_vx.clamp(
                        self._env_command_ranges[ad_ids, 0, 0], self._env_command_ranges[ad_ids, 0, 1]
                    )
                    self.velocity_command_b[ad_ids] = ad_cmd
                    self._requested_velocity_command_b[ad_ids] = ad_cmd
                    self.time_left[ad_ids] = torch.empty(
                        k_ad, device=self.device, dtype=self.time_left.dtype
                    ).uniform_(1.5, 2.8)
                    burst_mask = burst_mask | ad_mask

        # Dedicated flat low-speed straight cruising band ([0.25, 1.15] m/s), dense omnidirectional
        # pure-lateral (+-0.25..1.00 m/s) & 4-quadrant diagonals, AND dedicated full-spectrum flat pure-yaw
        # (+-0.35..2.20 rad/s) sampling so slow/mid/fast strafe & spin never starve under limit_vel or bursts.
        flat_low_prob = float(getattr(self.cfg, "flat_low_speed_band_prob", FLAT_LOW_SPEED_BAND_PROB))
        flat_omni_prob = float(getattr(self.cfg, "flat_omni_strafe_prob", FLAT_OMNI_STRAFE_PROB))
        flat_yaw_prob = float(getattr(self.cfg, "flat_pure_yaw_band_prob", FLAT_PURE_YAW_BAND_PROB))
        flat_sprint_prob = float(getattr(self.cfg, "flat_high_speed_straight_prob", FLAT_HIGH_SPEED_STRAIGHT_PROB))
        flat_arc_prob = float(getattr(self.cfg, "flat_arc_turn_prob", FLAT_ARC_TURN_PROB))
        flat_bursts_active = getattr(self.cfg, "enable_aggressive_bursts", False) and (
            speed_iter >= float(getattr(self.cfg, "aggressive_burst_min_speed_iter", 0.0))
        )
        flat_long_fresh_prob = (
            float(getattr(self.cfg, "flat_long_standstill_fresh_prob", FLAT_LONG_STANDSTILL_FRESH_PROB))
            if flat_bursts_active
            else 0.0
        )
        flat_long_min_s = float(getattr(self.cfg, "flat_long_standstill_min_s", FLAT_LONG_STANDSTILL_MIN_S))
        flat_long_max_s = max(
            flat_long_min_s,
            float(getattr(self.cfg, "flat_long_standstill_max_s", FLAT_LONG_STANDSTILL_MAX_S)),
        )
        on_flat = _terrain_type_mask(self._env, ("flat",))[ids] & (~stair_mask)
        if (
            flat_low_prob > 0.0
            or flat_omni_prob > 0.0
            or flat_yaw_prob > 0.0
            or flat_sprint_prob > 0.0
            or flat_arc_prob > 0.0
            or flat_long_fresh_prob > 0.0
        ):
            flat_band_elig = (
                on_flat
                & (~burst_mask)
                & (torch.linalg.vector_norm(self.velocity_command_b[ids, :2], dim=1) > 0.10)
            )
            u_fb = torch.rand(len(ids), device=self.device)
            flat_low_mask = flat_band_elig & (u_fb < flat_low_prob) if flat_low_prob > 0.0 else torch.zeros(len(ids), dtype=torch.bool, device=self.device)
            if bool(flat_low_mask.any()):
                fl_ids = ids[flat_low_mask]
                k_fl = len(fl_ids)
                lo_v, hi_v = float(FLAT_LOW_SPEED_RANGE_MPS[0]), float(FLAT_LOW_SPEED_RANGE_MPS[1])
                fl_mag = lo_v + (hi_v - lo_v) * torch.rand(
                    k_fl, device=self.device, dtype=self.velocity_command_b.dtype
                )
                fl_sign = torch.where(torch.rand(k_fl, device=self.device) < 0.65, 1.0, -1.0)
                self.velocity_command_b[fl_ids, 0] = (fl_sign * fl_mag).clamp(
                    self._env_command_ranges[fl_ids, 0, 0], self._env_command_ranges[fl_ids, 0, 1]
                )
                self.velocity_command_b[fl_ids, 1] = 0.0
                self.velocity_command_b[fl_ids, 2] = 0.0
                self._requested_velocity_command_b[fl_ids] = self.velocity_command_b[fl_ids]

            flat_omni_mask = (
                flat_band_elig & (u_fb >= flat_low_prob) & (u_fb < flat_low_prob + flat_omni_prob)
                if flat_omni_prob > 0.0
                else torch.zeros(len(ids), dtype=torch.bool, device=self.device)
            )
            if bool(flat_omni_mask.any()):
                om_ids = ids[flat_omni_mask]
                k_om = len(om_ids)
                dt_om = self.velocity_command_b.dtype
                is_pure_lat = torch.rand(k_om, device=self.device, dtype=dt_om) < 0.55
                vy_sign = torch.where(torch.rand(k_om, device=self.device, dtype=dt_om) < 0.5, -1.0, 1.0)
                hi_lat = torch.rand(k_om, device=self.device, dtype=dt_om) < 0.60
                lat_lo = 0.25 + 0.25 * torch.rand(k_om, device=self.device, dtype=dt_om)
                lat_hi = 0.50 + 0.50 * torch.rand(k_om, device=self.device, dtype=dt_om)
                pure_vy = vy_sign * torch.where(hi_lat, lat_hi, lat_lo)
                diag_vx_sign = torch.where(torch.rand(k_om, device=self.device, dtype=dt_om) < 0.5, -1.0, 1.0)
                diag_vx = diag_vx_sign * (0.40 + 1.40 * torch.rand(k_om, device=self.device, dtype=dt_om))
                diag_vy = vy_sign * (0.35 + 0.65 * torch.rand(k_om, device=self.device, dtype=dt_om))
                has_wz = (~is_pure_lat) & (torch.rand(k_om, device=self.device, dtype=dt_om) < 0.25)
                diag_wz_sign = torch.where(torch.rand(k_om, device=self.device, dtype=dt_om) < 0.5, -1.0, 1.0)
                diag_wz = diag_wz_sign * (0.20 + 0.60 * torch.rand(k_om, device=self.device, dtype=dt_om))
                om_cmd = torch.zeros((k_om, 3), device=self.device, dtype=dt_om)
                om_cmd[:, 0] = torch.where(is_pure_lat, torch.zeros_like(diag_vx), diag_vx).clamp(
                    self._env_command_ranges[om_ids, 0, 0], self._env_command_ranges[om_ids, 0, 1]
                )
                om_cmd[:, 1] = torch.where(is_pure_lat, pure_vy, diag_vy).clamp(
                    self._env_command_ranges[om_ids, 1, 0], self._env_command_ranges[om_ids, 1, 1]
                )
                om_cmd[:, 2] = torch.where(has_wz, diag_wz, torch.zeros_like(diag_wz)).clamp(
                    self._env_command_ranges[om_ids, 2, 0], self._env_command_ranges[om_ids, 2, 1]
                )
                self.velocity_command_b[om_ids] = om_cmd
                self._requested_velocity_command_b[om_ids] = om_cmd
                if getattr(self.cfg, "command_clip_rules", None):
                    _apply_command_clip_rules(
                        self.velocity_command_b, om_ids, self.cfg.command_clip_rules
                    )
                    self._requested_velocity_command_b[om_ids] = self.velocity_command_b[om_ids]

            flat_yaw_mask = (
                flat_band_elig
                & (u_fb >= flat_low_prob + flat_omni_prob)
                & (u_fb < flat_low_prob + flat_omni_prob + flat_yaw_prob)
                if flat_yaw_prob > 0.0
                else torch.zeros(len(ids), dtype=torch.bool, device=self.device)
            )
            if bool(flat_yaw_mask.any()):
                fy_ids = ids[flat_yaw_mask]
                k_fy = len(fy_ids)
                dt_fy = self.velocity_command_b.dtype
                fy_sign = torch.where(torch.rand(k_fy, device=self.device).to(dt_fy) < 0.5, -1.0, 1.0)
                u_fy = torch.rand(k_fy, device=self.device).to(dt_fy)
                fy_lo = 0.22 + 0.50 * torch.rand(k_fy, device=self.device).to(dt_fy)
                fy_mid = 0.72 + 0.73 * torch.rand(k_fy, device=self.device).to(dt_fy)
                fy_hi = 1.45 + 0.95 * torch.rand(k_fy, device=self.device).to(dt_fy)
                fy_mag = torch.where(u_fy < 0.40, fy_lo, torch.where(u_fy < 0.70, fy_mid, fy_hi))
                fy_cmd = torch.zeros((k_fy, 3), device=self.device, dtype=dt_fy)
                fy_cmd[:, 2] = (fy_sign * fy_mag).clamp(
                    self._env_command_ranges[fy_ids, 2, 0], self._env_command_ranges[fy_ids, 2, 1]
                )
                self.velocity_command_b[fy_ids] = fy_cmd
                self._requested_velocity_command_b[fy_ids] = fy_cmd
                if getattr(self.cfg, "command_clip_rules", None):
                    _apply_command_clip_rules(
                        self.velocity_command_b, fy_ids, self.cfg.command_clip_rules
                    )
                    self._requested_velocity_command_b[fy_ids] = self.velocity_command_b[fy_ids]

            flat_sprint_mask = (
                flat_band_elig
                & (u_fb >= flat_low_prob + flat_omni_prob + flat_yaw_prob)
                & (u_fb < flat_low_prob + flat_omni_prob + flat_yaw_prob + flat_sprint_prob)
                if flat_sprint_prob > 0.0
                else torch.zeros(len(ids), dtype=torch.bool, device=self.device)
            )
            if bool(flat_sprint_mask.any()):
                fs_ids = ids[flat_sprint_mask]
                k_fs = len(fs_ids)
                dt_fs = self.velocity_command_b.dtype
                u_fs = torch.rand(k_fs, device=self.device).to(dt_fs)
                fs_ultra = 2.85 + 0.95 * torch.rand(k_fs, device=self.device).to(dt_fs)
                fs_mid = 1.50 + 1.35 * torch.rand(k_fs, device=self.device).to(dt_fs)
                fs_rev = -(1.60 + 0.90 * torch.rand(k_fs, device=self.device).to(dt_fs))
                fs_vx = torch.where(u_fs < 0.55, fs_ultra, torch.where(u_fs < 0.70, fs_mid, fs_rev))
                fs_cmd = torch.zeros((k_fs, 3), device=self.device, dtype=dt_fs)
                fs_cmd[:, 0] = fs_vx.clamp(
                    self._env_command_ranges[fs_ids, 0, 0], self._env_command_ranges[fs_ids, 0, 1]
                )
                self.velocity_command_b[fs_ids] = fs_cmd
                self._requested_velocity_command_b[fs_ids] = fs_cmd

            p_before_arc = flat_low_prob + flat_omni_prob + flat_yaw_prob + flat_sprint_prob
            flat_arc_mask = (
                flat_band_elig
                & (u_fb >= p_before_arc)
                & (u_fb < p_before_arc + flat_arc_prob)
                if flat_arc_prob > 0.0
                else torch.zeros(len(ids), dtype=torch.bool, device=self.device)
            )
            if bool(flat_arc_mask.any()):
                fa_ids = ids[flat_arc_mask]
                k_fa = len(fa_ids)
                dt_fa = self.velocity_command_b.dtype
                fa_fwd = torch.rand(k_fa, device=self.device).to(dt_fa) < 0.75
                fa_fast = torch.rand(k_fa, device=self.device).to(dt_fa) < 0.75
                fa_vx_fwd = torch.where(
                    fa_fast,
                    0.95 + 1.55 * torch.rand(k_fa, device=self.device).to(dt_fa),
                    0.25 + 0.70 * torch.rand(k_fa, device=self.device).to(dt_fa),
                )
                fa_vx = torch.where(
                    fa_fwd,
                    fa_vx_fwd,
                    -(0.35 + 2.15 * torch.rand(k_fa, device=self.device).to(dt_fa)),
                )
                fa_wz_sign = torch.where(torch.rand(k_fa, device=self.device, dtype=dt_fa) < 0.5, -1.0, 1.0)
                fa_gentle = torch.rand(k_fa, device=self.device, dtype=dt_fa) < 0.65
                fa_wz_lo = 0.30 + 0.55 * torch.rand(k_fa, device=self.device, dtype=dt_fa)
                fa_wz_hi = 0.85 + 0.45 * torch.rand(k_fa, device=self.device, dtype=dt_fa)
                fa_wz = fa_wz_sign * torch.where(fa_gentle, fa_wz_lo, fa_wz_hi)
                fa_cmd = torch.zeros((k_fa, 3), device=self.device, dtype=dt_fa)
                fa_cmd[:, 0] = fa_vx.clamp(
                    self._env_command_ranges[fa_ids, 0, 0], self._env_command_ranges[fa_ids, 0, 1]
                )
                fa_cmd[:, 2] = fa_wz.clamp(
                    self._env_command_ranges[fa_ids, 2, 0], self._env_command_ranges[fa_ids, 2, 1]
                )
                self.velocity_command_b[fa_ids] = fa_cmd
                self._requested_velocity_command_b[fa_ids] = fa_cmd
                if getattr(self.cfg, "command_clip_rules", None):
                    _apply_command_clip_rules(
                        self.velocity_command_b, fa_ids, self.cfg.command_clip_rules
                    )
                    self._requested_velocity_command_b[fa_ids] = self.velocity_command_b[fa_ids]

            # v0.0.19u: Re-stratify upstream limit_vel flat pure-yaw snaps (previously 98.8% |wz|>0.7, 0.47% slow!)
            # so 40% of flat pure-yaw samples cover [0.22, 0.72] rad/s AND 25% convert to dense [2.85, 3.80] sprints.
            flat_up_yaw = (
                on_flat
                & (~burst_mask)
                & (~flat_yaw_mask)
                & (torch.linalg.vector_norm(self.velocity_command_b[ids, :2], dim=1) <= 0.10)
                & (self.velocity_command_b[ids, 2].abs() >= 0.20)
            )
            if bool(flat_up_yaw.any()):
                uy_ids = ids[flat_up_yaw]
                k_uy = len(uy_ids)
                dt_uy = self.velocity_command_b.dtype
                u_uy = torch.rand(k_uy, device=self.device).to(dt_uy)
                to_sprint = u_uy < 0.25
                if bool(to_sprint.any()):
                    us_ids = uy_ids[to_sprint]
                    k_us = len(us_ids)
                    us_cmd = torch.zeros((k_us, 3), device=self.device, dtype=dt_uy)
                    us_fwd = torch.rand(k_us, device=self.device).to(dt_uy) < 0.80
                    us_vx = torch.where(
                        us_fwd,
                        2.85 + 0.95 * torch.rand(k_us, device=self.device).to(dt_uy),
                        -(1.80 + 0.70 * torch.rand(k_us, device=self.device).to(dt_uy)),
                    )
                    us_cmd[:, 0] = us_vx.clamp(self._env_command_ranges[us_ids, 0, 0], self._env_command_ranges[us_ids, 0, 1])
                    self.velocity_command_b[us_ids] = us_cmd
                    self._requested_velocity_command_b[us_ids] = us_cmd
                keep_yaw = ~to_sprint
                if bool(keep_yaw.any()):
                    ky_ids = uy_ids[keep_yaw]
                    k_ky = len(ky_ids)
                    ky_sgn = torch.where(torch.rand(k_ky, device=self.device).to(dt_uy) < 0.5, -1.0, 1.0)
                    u_ky = torch.rand(k_ky, device=self.device).to(dt_uy)
                    ky_lo = 0.22 + 0.50 * torch.rand(k_ky, device=self.device).to(dt_uy)
                    ky_mid = 0.72 + 0.73 * torch.rand(k_ky, device=self.device).to(dt_uy)
                    ky_hi = 1.45 + 1.05 * torch.rand(k_ky, device=self.device).to(dt_uy)
                    ky_mag = torch.where(u_ky < 0.40, ky_lo, torch.where(u_ky < 0.70, ky_mid, ky_hi))
                    ky_cmd = torch.zeros((k_ky, 3), device=self.device, dtype=dt_uy)
                    ky_cmd[:, 2] = (ky_sgn * ky_mag).clamp(self._env_command_ranges[ky_ids, 2, 0], self._env_command_ranges[ky_ids, 2, 1])
                    self.velocity_command_b[ky_ids] = ky_cmd
                    self._requested_velocity_command_b[ky_ids] = ky_cmd

            p_flat_cum = p_before_arc + flat_arc_prob
            flat_long_fresh_mask = (
                flat_band_elig
                & (u_fb >= p_flat_cum)
                & (u_fb < p_flat_cum + flat_long_fresh_prob)
                if flat_long_fresh_prob > 0.0
                else torch.zeros(len(ids), dtype=torch.bool, device=self.device)
            )
            if bool(flat_long_fresh_mask.any()):
                lf_ids = ids[flat_long_fresh_mask]
                self.velocity_command_b[lf_ids] = 0.0
                self._requested_velocity_command_b[lf_ids] = 0.0
                self.time_left[lf_ids] = torch.empty(
                    len(lf_ids), device=self.device, dtype=self.time_left.dtype
                ).uniform_(flat_long_min_s, flat_long_max_s)

        # Extend a substantial share of flat standstill holds to 6.5-10.5 s so delayed t>6.5 s
        # straight-leg calf creep & heavy-load diagonal buckling are fully exposed during training.
        flat_long_prob = (
            float(getattr(self.cfg, "flat_long_standstill_prob", FLAT_LONG_STANDSTILL_PROB))
            if flat_bursts_active
            else 0.0
        )
        if flat_long_prob > 0.0:
            flat_stand_elig = (
                on_flat
                & (torch.linalg.vector_norm(self.velocity_command_b[ids], dim=1) < 0.05)
                & (self.time_left[ids] < flat_long_min_s)
            )
            flat_long_mask = flat_stand_elig & (torch.rand(len(ids), device=self.device) < flat_long_prob)
            if bool(flat_long_mask.any()):
                fls_ids = ids[flat_long_mask]
                self.time_left[fls_ids] = torch.empty(
                    len(fls_ids), device=self.device, dtype=self.time_left.dtype
                ).uniform_(flat_long_min_s, flat_long_max_s)

        # Dedicated +X high-speed charging commands on ramp_jump_drop (1.8..3.0 m/s) &
        # mountain_platform_gap (1.85..2.65 m/s, disjoint from >=2.8 m/s flat sprints!).
        on_rjd = _terrain_type_mask(self._env, RAMP_JUMP_TERRAINS)[ids]
        if bool(on_rjd.any()):
            rjd_ids = ids[on_rjd]
            k_rjd = len(rjd_ids)
            dt_rjd = self.velocity_command_b.dtype
            on_gap_sub = _terrain_type_mask(self._env, ("mountain_platform_gap",))[rjd_ids]
            # v0.0.19o: 45% slow-to-medium (0.55-1.40 m/s) controlled drops curing rear-wheel ledge stall,
            # + 55% high-speed (1.45-2.95 m/s) launches; mountain_platform_gap stays 1.85-2.65 m/s.
            rjd_slow = torch.rand(k_rjd, device=self.device).to(dt_rjd) < 0.35
            rjd_drop_vx = torch.where(
                rjd_slow,
                0.55 + 0.85 * torch.rand(k_rjd, device=self.device).to(dt_rjd),
                1.40 + 1.10 * torch.rand(k_rjd, device=self.device).to(dt_rjd),
            )
            gap_slow = torch.rand(k_rjd, device=self.device).to(dt_rjd) < 0.25
            gap_vx = torch.where(
                gap_slow,
                0.65 + 0.70 * torch.rand(k_rjd, device=self.device).to(dt_rjd),
                1.85 + 0.65 * torch.rand(k_rjd, device=self.device).to(dt_rjd),
            )
            rjd_vx = torch.where(on_gap_sub, gap_vx, rjd_drop_vx)
            rjd_straight = torch.rand(k_rjd, device=self.device, dtype=dt_rjd) < 0.85
            rjd_vy = torch.where(
                rjd_straight,
                torch.zeros_like(rjd_vx),
                (-0.20 + 0.40 * torch.rand(k_rjd, device=self.device, dtype=dt_rjd)),
            )
            rjd_wz = torch.where(
                rjd_straight,
                torch.zeros_like(rjd_vx),
                (-0.20 + 0.40 * torch.rand(k_rjd, device=self.device, dtype=dt_rjd)),
            )
            rjd_cmd = torch.zeros((k_rjd, 3), device=self.device, dtype=dt_rjd)
            rjd_cmd[:, 0] = rjd_vx.clamp(
                self._env_command_ranges[rjd_ids, 0, 0], self._env_command_ranges[rjd_ids, 0, 1]
            )
            rjd_cmd[:, 1] = rjd_vy.clamp(
                self._env_command_ranges[rjd_ids, 1, 0], self._env_command_ranges[rjd_ids, 1, 1]
            )
            rjd_cmd[:, 2] = rjd_wz.clamp(
                self._env_command_ranges[rjd_ids, 2, 0], self._env_command_ranges[rjd_ids, 2, 1]
            )
            self.velocity_command_b[rjd_ids] = rjd_cmd
            self._requested_velocity_command_b[rjd_ids] = rjd_cmd

        # v0.0.19t: Phase-separated [-2.5, +2.5] m/s obstacle sampling (zero flat-pad POMDP pollution
        # & full bidirectional +-2.5 m/s traversal once ON obstacles, ep_len >= 60!)
        ep_len_obs = getattr(self._env, "episode_length_buf", None)
        on_curb = _terrain_type_mask(self._env, ("single_curb_step",))[ids]
        if bool(on_curb.any()):
            cb_ids = ids[on_curb]
            k_cb = len(cb_ids)
            dt_cb = self.velocity_command_b.dtype
            cb_drive = torch.rand(k_cb, device=self.device).to(dt_cb) < 0.88
            if bool(cb_drive.any()):
                cd_ids = cb_ids[cb_drive]
                k_cd = len(cd_ids)
                cd_mature = (ep_len_obs[cd_ids] >= 60) if ep_len_obs is not None else torch.ones(k_cd, dtype=torch.bool, device=self.device)
                cb_fwd = torch.rand(k_cd, device=self.device).to(dt_cb) < 0.70
                cb_u = torch.rand(k_cd, device=self.device).to(dt_cb)
                cb_norm_th = torch.where(cd_mature, torch.full((k_cd,), 0.62, device=self.device, dtype=dt_cb), torch.full((k_cd,), 0.88, device=self.device, dtype=dt_cb))
                cb_mag = torch.where(
                    cb_u < cb_norm_th,
                    0.55 + 1.00 * torch.rand(k_cd, device=self.device).to(dt_cb),
                    1.55 + 0.95 * torch.rand(k_cd, device=self.device).to(dt_cb),
                )
                cb_vx = torch.where(cb_fwd, cb_mag, -cb_mag)
                cb_straight = torch.rand(k_cd, device=self.device).to(dt_cb) < 0.80
                cb_vy = torch.where(cb_straight, torch.zeros_like(cb_vx), -0.25 + 0.50 * torch.rand(k_cd, device=self.device).to(dt_cb))
                cb_wz = torch.where(cb_straight, torch.zeros_like(cb_vx), -0.35 + 0.70 * torch.rand(k_cd, device=self.device).to(dt_cb))
                cb_cmd = torch.zeros((k_cd, 3), device=self.device, dtype=dt_cb)
                cb_cmd[:, 0] = cb_vx.clamp(self._env_command_ranges[cd_ids, 0, 0], self._env_command_ranges[cd_ids, 0, 1])
                cb_cmd[:, 1] = cb_vy.clamp(self._env_command_ranges[cd_ids, 1, 0], self._env_command_ranges[cd_ids, 1, 1])
                cb_cmd[:, 2] = cb_wz.clamp(self._env_command_ranges[cd_ids, 2, 0], self._env_command_ranges[cd_ids, 2, 1])
                self.velocity_command_b[cd_ids] = cb_cmd
                self._requested_velocity_command_b[cd_ids] = cb_cmd
                cb_surge = (~cd_mature) & (torch.rand(k_cd, device=self.device) < 0.30)
                if bool(cb_surge.any()):
                    cs_ids = cd_ids[cb_surge]
                    self.time_left[cs_ids] = torch.empty(len(cs_ids), device=self.device, dtype=self.time_left.dtype).uniform_(1.4, 2.6)

        # Dedicated +X traversal commands on one-way mountain corridors (boulder_log, scree_slope, narrow_bridge, up to 2.5 m/s).
        on_mtn = _terrain_type_mask(self._env, ONE_WAY_MOUNTAIN_TERRAINS)[ids]
        if bool(on_mtn.any()):
            mtn_ids = ids[on_mtn]
            k_mtn = len(mtn_ids)
            dt_mtn = self.velocity_command_b.dtype
            mtn_mature = (ep_len_obs[mtn_ids] >= 60) if ep_len_obs is not None else torch.ones(k_mtn, dtype=torch.bool, device=self.device)
            is_scree = _terrain_type_mask(self._env, ("mountain_scree_slope",))[mtn_ids]
            is_bridge = _terrain_type_mask(self._env, ("mountain_narrow_bridge",))[mtn_ids]
            mtn_u = torch.rand(k_mtn, device=self.device).to(dt_mtn)
            scree_th = torch.where(mtn_mature, torch.full((k_mtn,), 0.55, device=self.device, dtype=dt_mtn), torch.full((k_mtn,), 0.88, device=self.device, dtype=dt_mtn))
            bridge_th = torch.where(mtn_mature, torch.full((k_mtn,), 0.55, device=self.device, dtype=dt_mtn), torch.full((k_mtn,), 0.88, device=self.device, dtype=dt_mtn))
            boulder_th = torch.where(mtn_mature, torch.full((k_mtn,), 0.70, device=self.device, dtype=dt_mtn), torch.full((k_mtn,), 0.90, device=self.device, dtype=dt_mtn))
            scree_vx = torch.where(mtn_u < scree_th, 0.75 + 0.85 * torch.rand(k_mtn, device=self.device).to(dt_mtn), 1.60 + 0.90 * torch.rand(k_mtn, device=self.device).to(dt_mtn))
            bridge_vx = torch.where(mtn_u < bridge_th, 0.55 + 0.95 * torch.rand(k_mtn, device=self.device).to(dt_mtn), 1.50 + 1.00 * torch.rand(k_mtn, device=self.device).to(dt_mtn))
            boulder_vx = torch.where(mtn_u < boulder_th, 0.55 + 0.95 * torch.rand(k_mtn, device=self.device).to(dt_mtn), 1.50 + 1.00 * torch.rand(k_mtn, device=self.device).to(dt_mtn))
            mtn_vx = torch.where(is_scree, scree_vx, torch.where(is_bridge, bridge_vx, boulder_vx))
            mtn_straight = is_bridge | (torch.rand(k_mtn, device=self.device).to(dt_mtn) < 0.75)
            mtn_vy = torch.where(
                mtn_straight,
                torch.zeros_like(mtn_vx),
                (-0.25 + 0.50 * torch.rand(k_mtn, device=self.device).to(dt_mtn)),
            )
            mtn_wz = torch.where(
                mtn_straight,
                torch.zeros_like(mtn_vx),
                (-0.45 + 0.90 * torch.rand(k_mtn, device=self.device).to(dt_mtn)),
            )
            mtn_cmd = torch.zeros((k_mtn, 3), device=self.device, dtype=dt_mtn)
            mtn_cmd[:, 0] = mtn_vx.clamp(
                self._env_command_ranges[mtn_ids, 0, 0], self._env_command_ranges[mtn_ids, 0, 1]
            )
            mtn_cmd[:, 1] = mtn_vy.clamp(
                self._env_command_ranges[mtn_ids, 1, 0], self._env_command_ranges[mtn_ids, 1, 1]
            )
            mtn_cmd[:, 2] = mtn_wz.clamp(
                self._env_command_ranges[mtn_ids, 2, 0], self._env_command_ranges[mtn_ids, 2, 1]
            )
            self.velocity_command_b[mtn_ids] = mtn_cmd
            self._requested_velocity_command_b[mtn_ids] = mtn_cmd
            mtn_surge = (~mtn_mature) & (torch.rand(k_mtn, device=self.device) < 0.35)
            if bool(mtn_surge.any()):
                ms_ids = mtn_ids[mtn_surge]
                self.time_left[ms_ids] = torch.empty(len(ms_ids), device=self.device, dtype=self.time_left.dtype).uniform_(1.4, 2.8)

        # v0.0.19t: Phase-separated bidirectional [-2.5, +2.5] m/s corridor slope commands
        on_slp_corr = _terrain_type_mask(self._env, SLOPE_TERRAINS)[ids]
        if bool(on_slp_corr.any()):
            slp_ids = ids[on_slp_corr]
            k_slp = len(slp_ids)
            dt_slp = self.velocity_command_b.dtype
            slp_mature = (ep_len_obs[slp_ids] >= 60) if ep_len_obs is not None else torch.ones(k_slp, dtype=torch.bool, device=self.device)
            is_slp_up = _terrain_type_mask(self._env, ("hf_pyramid_slope_inv",))[slp_ids]
            slp_u = torch.rand(k_slp, device=self.device).to(dt_slp)
            slp_norm_th = torch.where(slp_mature, torch.full((k_slp,), 0.52, device=self.device, dtype=dt_slp), torch.full((k_slp,), 0.88, device=self.device, dtype=dt_slp))
            slp_norm = torch.where(
                is_slp_up,
                0.55 + 0.85 * torch.rand(k_slp, device=self.device).to(dt_slp),
                0.55 + 0.75 * torch.rand(k_slp, device=self.device).to(dt_slp),
            )
            slp_fast = 1.40 + 1.10 * torch.rand(k_slp, device=self.device).to(dt_slp)
            slp_mag = torch.where(slp_u < slp_norm_th, slp_norm, slp_fast)
            # Allow 22% reverse traversal up to -2.5 m/s once squarely ON the slope!
            slp_rev = slp_mature & (torch.rand(k_slp, device=self.device).to(dt_slp) < 0.22)
            slp_vx = torch.where(slp_rev, -slp_mag, slp_mag)
            u_arc = torch.rand(k_slp, device=self.device).to(dt_slp)
            wz_sign = torch.where(torch.rand(k_slp, device=self.device).to(dt_slp) < 0.5, -1.0, 1.0)
            dn_arc = (~is_slp_up) & (u_arc < 0.40)
            up_steer = is_slp_up & (u_arc < 0.25)
            slp_wz = torch.where(
                dn_arc,
                wz_sign * (0.25 + 0.40 * torch.rand(k_slp, device=self.device).to(dt_slp)),
                torch.where(
                    up_steer,
                    wz_sign * (0.15 + 0.35 * torch.rand(k_slp, device=self.device).to(dt_slp)),
                    torch.zeros_like(slp_vx),
                ),
            )
            slp_cmd = torch.zeros((k_slp, 3), device=self.device, dtype=dt_slp)
            slp_cmd[:, 0] = slp_vx.clamp(
                self._env_command_ranges[slp_ids, 0, 0], self._env_command_ranges[slp_ids, 0, 1]
            )
            slp_cmd[:, 2] = slp_wz.clamp(
                self._env_command_ranges[slp_ids, 2, 0], self._env_command_ranges[slp_ids, 2, 1]
            )
            self.velocity_command_b[slp_ids] = slp_cmd
            self._requested_velocity_command_b[slp_ids] = slp_cmd
            slp_surge = (~slp_mature) & (torch.rand(k_slp, device=self.device) < 0.35)
            if bool(slp_surge.any()):
                ss_slp_ids = slp_ids[slp_surge]
                self.time_left[ss_slp_ids] = torch.empty(len(ss_slp_ids), device=self.device, dtype=self.time_left.dtype).uniform_(1.4, 2.8)

        # v0.0.19t: Phase-separate early flat-pad spawns on boxes/rough/wave/crossfall/pavers/thresholds/gutters
        on_misc_obs = _terrain_type_mask(self._env, ("boxes", "random_rough", "wave", "crossfall", "skew_threshold", "shallow_gutter", "offset_pavers"))[ids] & (~burst_mask)
        if bool(on_misc_obs.any()) and ep_len_obs is not None:
            early_misc = on_misc_obs & (ep_len_obs[ids] < 60) & (self.velocity_command_b[ids, 0].abs() > 1.75)
            if bool(early_misc.any()):
                em_ids = ids[early_misc]
                dt_em = self.velocity_command_b.dtype
                pull_em = torch.rand(len(em_ids), device=self.device) < 0.85
                if bool(pull_em.any()):
                    pe_ids = em_ids[pull_em]
                    pe_sgn = torch.where(self.velocity_command_b[pe_ids, 0] < 0.0, -1.0, 1.0).to(dt_em)
                    pe_vx = (pe_sgn * (0.65 + 1.05 * torch.rand(len(pe_ids), device=self.device).to(dt_em))).clamp(
                        self._env_command_ranges[pe_ids, 0, 0], self._env_command_ranges[pe_ids, 0, 1]
                    )
                    self.velocity_command_b[pe_ids, 0] = pe_vx
                    self._requested_velocity_command_b[pe_ids, 0] = pe_vx
                    self.time_left[pe_ids] = torch.empty(len(pe_ids), device=self.device, dtype=self.time_left.dtype).uniform_(1.4, 2.6)

        # v0.0.19t: Real mid-slope parking scheduler on ALL slope/scree/crossfall terrains!
        slp_park_prob = float(getattr(self.cfg, "slope_parking_prob", SLOPE_PARKING_PROB))
        if slp_park_prob > 0.0 and ep_len_obs is not None:
            on_all_slp = _terrain_type_mask(self._env, ("hf_pyramid_slope", "hf_pyramid_slope_inv", "mountain_scree_slope", "crossfall"))[ids]
            if bool(on_all_slp.any()):
                pend_slp = self.pending_slope_park[ids]
                self.pending_slope_park[ids] = False
                mature_all_slp = on_all_slp & (ep_len_obs[ids] >= 60)
                park_now = mature_all_slp & (pend_slp | (torch.rand(len(ids), device=self.device) < slp_park_prob))
                if bool(park_now.any()):
                    pk_ids = ids[park_now]
                    self.velocity_command_b[pk_ids] = 0.0
                    self._requested_velocity_command_b[pk_ids] = 0.0
                    self.time_left[pk_ids] = torch.empty(
                        len(pk_ids), device=self.device, dtype=self.time_left.dtype
                    ).uniform_(7.0, 14.0)
                    self.had_slope_park[pk_ids] = True
                early_slp_park = (
                    on_all_slp
                    & (ep_len_obs[ids] < 60)
                    & (torch.linalg.vector_norm(self.velocity_command_b[ids, :2], dim=1) > 0.25)
                    & (torch.rand(len(ids), device=self.device) < slp_park_prob)
                )
                if bool(early_slp_park.any()):
                    esp_ids = ids[early_slp_park]
                    self.time_left[esp_ids] = torch.empty(
                        len(esp_ids), device=self.device, dtype=self.time_left.dtype
                    ).uniform_(1.8, 3.6)
                    self.pending_slope_park[esp_ids] = True

        # Real mid-stair operator maneuvers (e-stop, instant +vx <-> -vx reversal, spot yaw, slow creep).
        # Short initial approach hold (2.2-4.2 s) ensures mid-stair resamples actually fire while ON steps 3-9
        # instead of being starved until t = 10 s after exiting the stairs.
        stair_bursts_active = getattr(self.cfg, "enable_aggressive_bursts", False) and (
            speed_iter >= float(getattr(self.cfg, "aggressive_burst_min_speed_iter", 0.0))
        )
        mid_stop_prob = float(getattr(self.cfg, "stair_mid_stop_prob", STAIR_MID_STOP_PROB))
        dyn_man = getattr(self._env, "_thunder_dynamic_maneuver_cfg", None)
        stair_maneuver_prob = float(
            dyn_man.get("stair_maneuver_prob", getattr(self.cfg, "stair_maneuver_prob", STAIR_MANEUVER_PROB))
            if isinstance(dyn_man, dict)
            else getattr(self.cfg, "stair_maneuver_prob", STAIR_MANEUVER_PROB)
        )
        stair_submix_probs = tuple(
            dyn_man.get("stair_submix_probs", DEFAULT_STAIR_SUBMIX_PROBS)
            if isinstance(dyn_man, dict)
            else DEFAULT_STAIR_SUBMIX_PROBS
        )
        stair_short_approach = torch.zeros(len(ids), dtype=torch.bool, device=self.device)
        if stair_bursts_active:
            # Explicit pure mid-stop mode (e.g. deterministic unit tests setting mid_stop_prob=1.0, maneuver_prob=0.0)
            if mid_stop_prob > 0.0 and (stair_maneuver_prob <= 0.0 or mid_stop_prob >= 0.999):
                mid_eligible = (
                    stair_mask
                    & (torch.linalg.vector_norm(prev_cmd[:, :2], dim=1) > 0.25)
                    & (ep_len >= 100)
                )
                mid_stop_mask = mid_eligible & (torch.rand(len(ids), device=self.device) < mid_stop_prob)
                if bool(mid_stop_mask.any()):
                    stop_ids = ids[mid_stop_mask]
                    self.velocity_command_b[stop_ids] = 0.0
                    self._requested_velocity_command_b[stop_ids] = 0.0
                    self.time_left[stop_ids] = torch.empty(
                        len(stop_ids), device=self.device, dtype=self.time_left.dtype
                    ).uniform_(float(STAIR_MID_STOP_MIN_S), float(STAIR_MID_STOP_MAX_S))
                    self.had_stair_maneuver[stop_ids] = True
                    burst_mask = burst_mask | mid_stop_mask
            elif stair_maneuver_prob > 0.0:
                mid_maneuver_eligible = stair_mask & (ep_len >= 80)
                pending_here = self.pending_stair_maneuver[ids]
                self.pending_stair_maneuver[ids] = False
                # Fire deterministically on envs that were scheduled via stair_short_approach (eliminates
                # double-roll p^2 starvation), while still allowing fresh mid-flight rolls on later resamples.
                mid_maneuver_mask = mid_maneuver_eligible & (
                    pending_here | (torch.rand(len(ids), device=self.device) < stair_maneuver_prob)
                )
                if bool(mid_maneuver_mask.any()):
                    m_ids = ids[mid_maneuver_mask]
                    m_cmd = sample_stair_maneuver_commands(
                        prev_cmd[mid_maneuver_mask],
                        self._env_command_ranges[m_ids],
                        submix_probs=stair_submix_probs,
                    )
                    # Prevent corridor stairs near the rear boundary from reversing into the back cliff wall.
                    # Allow mid-stair spot_yaw on wide 4.8 m corridors whenever safely mid-flight (rel_x in [1.8, 4.4] m,
                    # |rel_y| <= 1.3 m -> >1.1 m clearance from side cheeks), dramatically multiplying real on-step pitched
                    # spot_yaw exposure (C3_05); only remap spot_yaw near corridor pad/cheeks to e-stop/creep.
                    bw_mid = bw_corr[mid_maneuver_mask]
                    near_back_rev = corridor_near_back[mid_maneuver_mask] & (
                        ((~bw_mid) & (m_cmd[:, 0] < 0.0)) | (bw_mid & (m_cmd[:, 0] > 0.0))
                    )
                    if bool(near_back_rev.any()):
                        m_cmd[near_back_rev] = 0.0
                    m_cos_sgn = self._corridor_cos_yaw_sign(m_ids, bw_mid).to(dtype=m_cmd.dtype, device=m_cmd.device)
                    is_spot_yaw = (m_cmd[:, 0].abs() < 0.05) & (m_cmd[:, 2].abs() > 0.30)
                    corr_yaw_unsafe = corridor_mask[mid_maneuver_mask] & (~corridor_safe_spot_yaw[mid_maneuver_mask]) & is_spot_yaw
                    if bool(corr_yaw_unsafe.any()):
                        m_cmd[corr_yaw_unsafe] = 0.0
                        c_creep = corr_yaw_unsafe & (torch.rand(len(m_ids), device=self.device) < 0.5)
                        if bool(c_creep.any()):
                            # v0.0.20f: Align uphill slow-creep fallback with body heading (+0.20 fwd, -0.20 bw_corr/yaw=pi)
                            # so backward corridors NEVER drive backward into the 80-84 deg rear pit wall!
                            m_cmd[c_creep, 0] = 0.20 * m_cos_sgn[c_creep]
                        is_spot_yaw = is_spot_yaw & (~corr_yaw_unsafe)
                    # On moving curve turns near a corridor side cheek (|rel_y| > 1.1 m), steer inward
                    # toward the centerline (accounting for world travel sign during uphill vs downhill reversals).
                    if origins is not None and pos_attr is not None:
                        m_rel_y = corridor_rel_y[mid_maneuver_mask]
                        corr_curve_edge = (
                            corridor_mask[mid_maneuver_mask]
                            & (~is_spot_yaw)
                            & (m_cmd[:, 2].abs() > 0.25)
                            & (m_rel_y.abs() > 1.1)
                        )
                        if bool(corr_curve_edge.any()):
                            vx_edge = m_cmd[corr_curve_edge, 0]
                            world_vx_sgn = torch.where((vx_edge * m_cos_sgn[corr_curve_edge]) < 0.0, -1.0, 1.0)
                            inward_sign = -torch.sign(m_rel_y[corr_curve_edge]) * world_vx_sgn
                            m_cmd[corr_curve_edge, 2] = inward_sign * m_cmd[corr_curve_edge, 2].abs()
                    self.velocity_command_b[m_ids] = m_cmd
                    self._requested_velocity_command_b[m_ids] = m_cmd
                    hold = torch.empty(
                        len(m_ids), device=self.device, dtype=self.time_left.dtype
                    ).uniform_(float(STAIR_MANEUVER_HOLD_MIN_S), float(STAIR_MANEUVER_HOLD_MAX_S))
                    if bool(is_spot_yaw.any()):
                        yaw_hold = torch.empty(
                            len(m_ids), device=self.device, dtype=self.time_left.dtype
                        ).uniform_(float(STAIR_MANEUVER_YAW_HOLD_MIN_S), float(STAIR_MANEUVER_YAW_HOLD_MAX_S))
                        hold = torch.where(is_spot_yaw, yaw_hold, hold)
                    corr_rev = (fwd_corr[mid_maneuver_mask] & (m_cmd[:, 0] < 0.0)) | (bw_corr[mid_maneuver_mask] & (m_cmd[:, 0] > 0.0))
                    if bool(corr_rev.any()):
                        hold = torch.where(corr_rev, hold.clamp(max=float(STAIR_MANEUVER_CORRIDOR_REV_MAX_S)), hold)
                    self.time_left[m_ids] = hold
                    self.had_stair_maneuver[m_ids] = True
                    burst_mask = burst_mask | mid_maneuver_mask

                # Schedule a short 2.2-4.2 s approach window on stair_maneuver_prob of early stair starts
                # so the mid-stair resample actually fires mid-flight instead of at t = 10 s.
                early_moving_stair = (
                    stair_mask
                    & (~burst_mask)
                    & (ep_len < 80)
                    & (torch.linalg.vector_norm(self.velocity_command_b[ids, :2], dim=1) > 0.1)
                )
                stair_short_approach = early_moving_stair & (
                    torch.rand(len(ids), device=self.device) < stair_maneuver_prob
                )
                if bool(stair_short_approach.any()):
                    sa_ids = ids[stair_short_approach]
                    self.time_left[sa_ids] = torch.empty(
                        len(sa_ids), device=self.device, dtype=self.time_left.dtype
                    ).uniform_(float(STAIR_MANEUVER_APPROACH_MIN_S), float(STAIR_MANEUVER_APPROACH_MAX_S))
                    self.pending_stair_maneuver[sa_ids] = True

            # Inject explicit slow-creep stair climbs/descents (0.12-0.25 m/s) eliminating 0.15 m/s creep stall.
            creep_prob = float(getattr(self.cfg, "stair_slow_creep_prob", STAIR_SLOW_CREEP_PROB))
            if creep_prob > 0.0:
                creep_elig = (
                    stair_mask
                    & (~burst_mask)
                    & (~stair_short_approach)
                    & (torch.linalg.vector_norm(self.velocity_command_b[ids, :2], dim=1) > 0.1)
                )
                creep_mask = creep_elig & (torch.rand(len(ids), device=self.device) < creep_prob)
                if bool(creep_mask.any()):
                    c_ids = ids[creep_mask]
                    c_lo, c_hi = float(STAIR_SLOW_CREEP_RANGE_MPS[0]), float(STAIR_SLOW_CREEP_RANGE_MPS[1])
                    c_mag = c_lo + (c_hi - c_lo) * torch.rand(len(c_ids), device=self.device, dtype=self.velocity_command_b.dtype)
                    cur_vx = self.velocity_command_b[c_ids, 0]
                    c_sign = torch.where(cur_vx < 0.0, -1.0, 1.0)
                    c_cos_sgn = self._corridor_cos_yaw_sign(c_ids, bw_corr[creep_mask]).to(dtype=c_sign.dtype, device=c_sign.device)
                    c_sign = torch.where(corridor_near_back[creep_mask], c_cos_sgn, c_sign)
                    self.velocity_command_b[c_ids, 0] = (c_sign * c_mag).clamp(
                        self._env_command_ranges[c_ids, 0, 0], self._env_command_ranges[c_ids, 0, 1]
                    )
                    self.velocity_command_b[c_ids, 1] = 0.0
                    self.velocity_command_b[c_ids, 2] = 0.0
                    self._requested_velocity_command_b[c_ids] = self.velocity_command_b[c_ids]
                    self.had_stair_maneuver[c_ids] = True

            # v0.0.19i Plan A: Dedicated stair diagonal climb (vx+vy) & mid-stair pure lateral strafe (vy)
            stair_lat_prob = float(getattr(self.cfg, "stair_lateral_diagonal_prob", STAIR_LATERAL_DIAGONAL_PROB))
            if stair_lat_prob > 0.0:
                stair_lat_elig = stair_mask & (~burst_mask) & (~stair_short_approach)
                stair_lat_mask = stair_lat_elig & (torch.rand(len(ids), device=self.device) < stair_lat_prob)
                if bool(stair_lat_mask.any()):
                    sl_ids = ids[stair_lat_mask]
                    k_sl = len(sl_ids)
                    dt_sl = self.velocity_command_b.dtype
                    sl_ep = ep_len[stair_lat_mask]
                    sl_corr = corridor_mask[stair_lat_mask]
                    if origins is not None and pos_attr is not None:
                        sl_rx = corridor_rel_x[stair_lat_mask]
                        sl_ry = corridor_rel_y[stair_lat_mask]
                    else:
                        sl_rx = torch.full((k_sl,), 2.0, device=self.device, dtype=dt_sl)
                        sl_ry = torch.zeros(k_sl, device=self.device, dtype=dt_sl)
                    # Pure lateral allowed mid-stair (ep_len>=80, and rel_x>=1.6 on corridors); otherwise diagonal climb
                    can_pure_lat = (sl_ep >= 80) & ((~sl_corr) | (sl_rx >= 1.6))
                    is_pure_lat = can_pure_lat & (torch.rand(k_sl, device=self.device) < 0.45)
                    # Diagonal vx: +[0.35, 0.75] (or 25% reverse -[0.50, 0.25] on non-corridor mid-stairs)
                    can_rev = (~sl_corr) & (sl_ep >= 80)
                    is_rev_d = can_rev & (torch.rand(k_sl, device=self.device) < 0.25)
                    diag_vx_pos = 0.35 + 0.40 * torch.rand(k_sl, device=self.device, dtype=dt_sl)
                    diag_vx_neg = -(0.25 + 0.25 * torch.rand(k_sl, device=self.device, dtype=dt_sl))
                    diag_vx = torch.where(is_rev_d | bw_corr[stair_lat_mask], diag_vx_neg, diag_vx_pos)
                    sl_vx = torch.where(is_pure_lat, torch.zeros_like(diag_vx), diag_vx)
                    # Lateral vy: +-[0.25, 0.48] (pure lateral) or +-[0.24, 0.44] (diagonal); frame-exact inward guard on corridors!
                    # World inward is -sign(sl_ry)*e_Y_world -> body +Y projection multiplies by cos(yaw) (+1 fwd, -1 bw_corr/yaw=pi).
                    vy_sgn = torch.where(torch.rand(k_sl, device=self.device) < 0.5, -1.0, 1.0).to(dt_sl)
                    sl_cos_sgn = self._corridor_cos_yaw_sign(sl_ids, bw_corr[stair_lat_mask]).to(dtype=dt_sl, device=self.device)
                    near_side = sl_corr & (sl_ry.abs() > 0.85)
                    vy_sgn = torch.where(near_side, -torch.sign(sl_ry).to(dt_sl) * sl_cos_sgn, vy_sgn)
                    vy_pure_mag = 0.25 + 0.23 * torch.rand(k_sl, device=self.device, dtype=dt_sl)
                    vy_diag_mag = 0.24 + 0.20 * torch.rand(k_sl, device=self.device, dtype=dt_sl)
                    sl_vy = vy_sgn * torch.where(is_pure_lat, vy_pure_mag, vy_diag_mag)
                    sl_cmd = torch.zeros((k_sl, 3), device=self.device, dtype=dt_sl)
                    sl_cmd[:, 0] = sl_vx.clamp(self._env_command_ranges[sl_ids, 0, 0], self._env_command_ranges[sl_ids, 0, 1])
                    sl_cmd[:, 1] = sl_vy.clamp(self._env_command_ranges[sl_ids, 1, 0], self._env_command_ranges[sl_ids, 1, 1])
                    self.velocity_command_b[sl_ids] = sl_cmd
                    self._requested_velocity_command_b[sl_ids] = sl_cmd
                    self.time_left[sl_ids] = torch.empty(
                        k_sl, device=self.device, dtype=self.time_left.dtype
                    ).uniform_(float(STAIR_LATERAL_HOLD_MIN_S), float(STAIR_LATERAL_HOLD_MAX_S))
                    self.had_stair_maneuver[sl_ids] = True
                    burst_mask = burst_mask | stair_lat_mask

        straight_prob = float(
            dyn_man.get("stair_straight_cmd_prob", getattr(self.cfg, "stair_straight_cmd_prob", STAIR_STRAIGHT_CMD_PROB))
            if isinstance(dyn_man, dict)
            else getattr(self.cfg, "stair_straight_cmd_prob", STAIR_STRAIGHT_CMD_PROB)
        )
        if straight_prob > 0.0:
            course_mask = stair_mask | _terrain_type_mask(self._env, CROSSFALL_TERRAINS)[ids]
            straight_elig = course_mask & (~burst_mask) & (self.velocity_command_b[ids, 0].abs() > 0.10)
            straight_mask = straight_elig & (torch.rand(len(ids), device=self.device) < straight_prob)
            if bool(straight_mask.any()):
                s_ids = ids[straight_mask]
                self.velocity_command_b[s_ids, 1] = 0.0
                self.velocity_command_b[s_ids, 2] = 0.0
                self._requested_velocity_command_b[s_ids, 1] = 0.0
                self._requested_velocity_command_b[s_ids, 2] = 0.0

        # v0.0.19t: Phase-separated bidirectional [-2.5, +2.5] m/s stair speed distribution split by UP vs DOWN
        stair_spd_elig = stair_mask & (~burst_mask) & (self.velocity_command_b[ids, 0].abs() > 0.10)
        if bool(stair_spd_elig.any()):
            ss_ids = ids[stair_spd_elig]
            k_ss = len(ss_ids)
            dt_ss = self.velocity_command_b.dtype
            on_steps_already = ep_len[stair_spd_elig] >= 75
            is_up_ss = _terrain_type_mask(self._env, STAIRS_UP_TERRAINS)[ss_ids]
            u_band = torch.rand(k_ss, device=self.device).to(dt_ss)
            # v0.0.20c: Synchronized with _update_env_command_ranges() (v_rev_cap 0.75->2.50, v_fwd_cap 1.00->2.50 over iter 50..650).
            # Keeps L5.5-L7.5 stairs intact while densely training direct fast Step-1 approaches (0->35%) & mid-stair 1.0->2.5 surges (35%)!
            v_rev_cap, v_fwd_cap, alpha_ramp = self._stair_speed_caps()
            v_stair_cap = max(v_fwd_cap, v_rev_cap)
            early_th = torch.full((k_ss,), 1.00 - 0.35 * alpha_ramp, device=self.device, dtype=dt_ss)
            app_hi_up = min(1.25, v_fwd_cap)
            app_hi_dn = min(1.35, v_fwd_cap)
            mag_app_norm = torch.where(
                is_up_ss,
                0.30 + max(0.05, app_hi_up - 0.30) * torch.rand(k_ss, device=self.device).to(dt_ss),
                0.30 + max(0.05, app_hi_dn - 0.30) * torch.rand(k_ss, device=self.device).to(dt_ss),
            )
            fast_lo = min(1.25, v_stair_cap)
            mag_app_fast = fast_lo + max(0.0, v_stair_cap - fast_lo) * torch.rand(k_ss, device=self.device).to(dt_ss)
            mag_early = torch.where(u_band < early_th, mag_app_norm, mag_app_fast)
            mag_norm = 0.25 + 0.80 * torch.rand(k_ss, device=self.device).to(dt_ss)
            mag_fast = 1.05 + 0.80 * torch.rand(k_ss, device=self.device).to(dt_ss)
            mag_sprt = 1.85 + 0.65 * torch.rand(k_ss, device=self.device).to(dt_ss)
            up_on = torch.where(u_band < 0.42, mag_norm, torch.where(u_band < 0.70, mag_fast, mag_sprt)).clamp(max=v_stair_cap)
            dn_on = torch.where(u_band < 0.48, mag_norm, torch.where(u_band < 0.75, mag_fast, mag_sprt)).clamp(max=v_stair_cap)
            mag_on_stair = torch.where(is_up_ss, up_on, dn_on)
            new_mag = torch.where(on_steps_already, mag_on_stair, mag_early).clamp(max=v_stair_cap)
            cur_sgn = torch.where(self.velocity_command_b[ss_ids, 0] < 0.0, -1.0, 1.0).to(dt_ss)
            is_high_ss = new_mag > 1.05
            is_fwd_corr_ss = fwd_corr[stair_spd_elig]
            is_bw_corr_ss = bw_corr[stair_spd_elig]
            rand_bidir_sgn = torch.where(
                torch.rand(k_ss, device=self.device) < 0.55,
                torch.ones_like(cur_sgn),
                -torch.ones_like(cur_sgn),
            )
            high_sgn = torch.where(
                is_fwd_corr_ss,
                torch.ones_like(cur_sgn),
                torch.where(is_bw_corr_ss, -torch.ones_like(cur_sgn), rand_bidir_sgn),
            )
            fin_sgn = torch.where(is_high_ss, high_sgn, cur_sgn)
            fin_sgn = torch.where(is_bw_corr_ss & (~on_steps_already), -torch.ones_like(fin_sgn), fin_sgn)
            fin_sgn = torch.where(is_fwd_corr_ss & (~on_steps_already), torch.ones_like(fin_sgn), fin_sgn)
            new_vx = (fin_sgn * new_mag).clamp(self._env_command_ranges[ss_ids, 0, 0], self._env_command_ranges[ss_ids, 0, 1])
            self.velocity_command_b[ss_ids, 0] = new_vx
            self._requested_velocity_command_b[ss_ids, 0] = new_vx
            surge_p = torch.where(is_up_ss, torch.full((k_ss,), 0.45, device=self.device, dtype=dt_ss), torch.full((k_ss,), 0.38, device=self.device, dtype=dt_ss))
            need_surge = (~on_steps_already) & (~stair_short_approach[stair_spd_elig]) & (torch.rand(k_ss, device=self.device).to(dt_ss) < surge_p)
            if bool(need_surge.any()):
                ns_ids = ss_ids[need_surge]
                self.time_left[ns_ids] = torch.empty(len(ns_ids), device=self.device, dtype=self.time_left.dtype).uniform_(1.8, 3.0)

        # High-speed stair runs (|vx| > 1.05 m/s) keep lateral=0 and gentle yaw<=0.25 rad/s (85% pure straight)
        fast_stair_mask = stair_mask & (~burst_mask) & (self.velocity_command_b[ids, 0].abs() > 1.05)
        if bool(fast_stair_mask.any()):
            fs_ids = ids[fast_stair_mask]
            fs_pure = torch.rand(len(fs_ids), device=self.device) < 0.85
            self.velocity_command_b[fs_ids, 1] = 0.0
            self.velocity_command_b[fs_ids, 2] = torch.where(
                fs_pure,
                torch.zeros_like(self.velocity_command_b[fs_ids, 2]),
                self.velocity_command_b[fs_ids, 2].clamp(-0.25, 0.25),
            )
            self._requested_velocity_command_b[fs_ids, 1:] = self.velocity_command_b[fs_ids, 1:]

        # Prevent corridor stairs (long_stairs_up / wide_stairs_up / wide_stairs_down) from spawning
        # with high |cmd_wz| (up to +-1.4 rad/s) on the 1.6 m depressed approach pad and U-turning into
        # the artificial 83-deg rear pit wall; full +-1.4 rad/s steering unlocks once on steps (ep_len >= 80).
        corr_pad_yaw = corridor_mask & (ep_len < 80) & (~burst_mask)
        if bool(corr_pad_yaw.any()):
            cp_ids = ids[corr_pad_yaw]
            wz_cap = float(CORRIDOR_APPROACH_MAX_WZ_RAD_S)
            self.velocity_command_b[cp_ids, 2] = self.velocity_command_b[cp_ids, 2].clamp(-wz_cap, wz_cap)
            self._requested_velocity_command_b[cp_ids, 2] = self.velocity_command_b[cp_ids, 2]

        stair_hold = float(getattr(self.cfg, "stair_resampling_time", 0.0) or 0.0)
        if stair_hold > float(self.cfg.resampling_time):
            moving_mask = torch.linalg.vector_norm(self.velocity_command_b[ids, :2], dim=1) > 0.1
            # Do not overwrite scheduled mid-stair surge timers (1.8-3.0 s) on early stair starts!
            surge_scheduled = (ep_len < 75) & (self.time_left[ids] <= 3.05) & (self.time_left[ids] >= 1.75)
            hold_ids = ids[stair_mask & moving_mask & (~burst_mask) & (~stair_short_approach) & (~surge_scheduled)]
            if len(hold_ids) > 0:
                self.time_left[hold_ids] = torch.maximum(
                    self.time_left[hold_ids],
                    torch.full((len(hold_ids),), stair_hold, device=self.device, dtype=self.time_left.dtype),
                )

        cmd_delta_xy = torch.linalg.vector_norm(self.velocity_command_b[ids, :2] - prev_cmd[:, :2], dim=1)
        cmd_delta_yaw = (self.velocity_command_b[ids, 2] - prev_cmd[:, 2]).abs()
        transient_mask = (cmd_delta_xy > 0.25) | (cmd_delta_yaw > 0.8) | burst_mask
        if bool(transient_mask.any()):
            self.transient_timer[ids] = torch.where(
                transient_mask,
                torch.full_like(self.transient_timer[ids], 1.5),
                self.transient_timer[ids],
            )
        self._prev_command_b[ids] = self.velocity_command_b[ids]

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
        distance = (self.robot.data.root_pos_w.torch[ids, :2]
                    - self._env.scene.env_origins[ids, :2]).norm(dim=1)
        self.max_move_distance[ids] = self.max_move_distance[ids].maximum(distance)

        # Yaw-invariant progress along body-frame commanded XY direction (from lope_rl_lab)
        cmd_xy = self.command[ids, :2]
        cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
        if hasattr(self, 'ep_max_cmd_lin'):
            self.ep_max_cmd_lin[ids] = torch.maximum(self.ep_max_cmd_lin[ids], cmd_speed)
        valid_cmd = cmd_speed > 0.1
        lin_vel_attr = getattr(self.robot.data, "root_lin_vel_b", None)
        if lin_vel_attr is not None:
            cmd_dir = torch.where(
                valid_cmd.unsqueeze(1),
                cmd_xy / cmd_speed.clamp(min=1.0e-6).unsqueeze(1),
                torch.zeros_like(cmd_xy),
            )
            vel_xy = lin_vel_attr.torch[ids, :2]
            progress_speed = torch.clamp(torch.sum(vel_xy * cmd_dir, dim=1), min=0.0)
            dt = float(self._env.step_dt)
            zeros = torch.zeros_like(progress_speed)
            self.projected_move_distance[ids] += torch.where(valid_cmd, progress_speed * dt, zeros)
            self.commanded_move_distance[ids] += torch.where(valid_cmd, cmd_speed * dt, zeros)
        else:
            prev_prog = self.travel_progress[ids].clone()
            prev_exp = self.travel_expected[ids].clone()
            super().accumulate(ids)
            self.projected_move_distance[ids] += (self.travel_progress[ids] - prev_prog)
            self.commanded_move_distance[ids] += (self.travel_expected[ids] - prev_exp)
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
        previous_lengths = self._env.episode_length_buf[ids].clone()
        self._env.episode_length_buf[ids] = 0
        try:
            result = super().reset(ids)
        finally:
            self._env.episode_length_buf[ids] = previous_lengths
        self._reset_travel_statistics(ids)
        self.projected_move_distance[ids] = 0.0
        self.commanded_move_distance[ids] = 0.0
        self.transient_timer[ids] = 0.0
        self._prev_command_b[ids] = 0.0
        self.had_stair_maneuver[ids] = False
        self.pending_stair_maneuver[ids] = False
        self.had_slope_park[ids] = False
        self.pending_slope_park[ids] = False
        if hasattr(self, 'ep_max_cmd_lin'):
            self.ep_max_cmd_lin[ids] = 0.0
        return result


class ThunderTerrainLevels(TerrainLevelsVelGym):
    """Yaw-aware clean-climb terrain curriculum with L9/L7+ and up/down rate telemetry."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n_terrains = len(self._terrain_names)
        self._up_rate = torch.zeros(n_terrains, dtype=torch.float, device=env.device)
        self._down_rate = torch.zeros(n_terrains, dtype=torch.float, device=env.device)
        self._rate_seen = torch.zeros(n_terrains, dtype=torch.bool, device=env.device)

    def __call__(self, env, env_ids):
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

        # Use projected/commanded distance when tracked; fall back if a synthetic fixture pre-seeded commands_xy_accumulation.
        projected = command.projected_move_distance[ids]
        commanded = command.commanded_move_distance[ids]
        if hasattr(command, "commands_xy_accumulation"):
            fallback_cmd = torch.norm(command.commands_xy_accumulation[ids], dim=1) * float(command.cfg.resampling_time)
            preseeded = fallback_cmd > commanded + 1.0e-3
            if bool(preseeded.any()):
                commanded = torch.where(preseeded, fallback_cmd, commanded)
                projected = torch.where(preseeded, command.max_move_distance[ids], projected)

        relaxed_mask = torch.zeros(len(ids), dtype=torch.bool, device=env.device)
        for tname in STAIR_STALL_RELAXED_TERRAINS:
            tmask = self._terrain_masks.get(tname)
            if tmask is not None:
                relaxed_mask |= tmask[ids]
        stall_ratio = torch.where(
            relaxed_mask,
            torch.full((len(ids),), float(STAIR_STALL_PROGRESS_RATIO), dtype=projected.dtype, device=env.device),
            torch.full((len(ids),), 0.5, dtype=projected.dtype, device=env.device),
        )

        maneuver_buf = getattr(command, "had_stair_maneuver", None)
        maneuver_mask = maneuver_buf[ids] if maneuver_buf is not None else None
        # Exempt physically unclimbed low-friction slope episodes (mu < tan(theta)) from stall-only
        # demotion (actual falls/terminations still demote normally).
        stall_exempt_mask = torch.zeros(len(ids), dtype=torch.bool, device=env.device)
        env_min_mu = getattr(env, "_thunder_env_min_mu", None)
        if env_min_mu is not None and env_min_mu.shape[0] == env.num_envs:
            mu_sub = env_min_mu[ids].to(device=env.device, dtype=projected.dtype)
            lvl_sub = terrain.terrain_levels[ids].to(device=env.device, dtype=projected.dtype)
            tan_hf = 0.95 * torch.tan(torch.deg2rad(4.0 + ((lvl_sub + 0.5) / 10.0) * 38.0))
            tan_sc = torch.tan(torch.deg2rad(10.0 + (lvl_sub / 10.0) * 22.0))
            for tname in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
                tmask = self._terrain_masks.get(tname)
                if tmask is not None:
                    stall_exempt_mask |= tmask[ids] & (mu_sub < tan_hf)
            sc_mask = self._terrain_masks.get("mountain_scree_slope")
            if sc_mask is not None:
                stall_exempt_mask |= sc_mask[ids] & (mu_sub < tan_sc)
        # v0.0.19m: Exempt episodes that SURVIVED an external stair shove from stall-only demotion
        # (actual falls still set terminated=True and demote normally -> keeps stairs_up at L6.5+!)
        shove_buf = getattr(env, '_thunder_had_stair_shove', None)
        if shove_buf is not None and shove_buf.shape[0] == env.num_envs:
            stall_exempt_mask |= shove_buf[ids].bool()
            shove_buf[ids] = False
        slope_park_buf = getattr(command, "had_slope_park", None)
        if slope_park_buf is not None and slope_park_buf.shape[0] == env.num_envs:
            stall_exempt_mask |= slope_park_buf[ids].bool()
        # v0.0.19p: Prevent false stall-demotion under uncapped 2.0-3.0 m/s commands on steep stairs/slopes/curbs
        # when the robot climbs safely near motor limits (actual falls still set terminated=True and demote!).
        ep_time_s = (env.episode_length_buf[ids].to(dtype=commanded.dtype) * float(env.step_dt)).clamp_min(1.0)
        stall_cap_mask = relaxed_mask.clone()
        for extra_t in (
            "single_curb_step",
            "ramp_jump_drop",
            "boxes",
            "random_rough",
            "crossfall",
            "wave",
            "skew_threshold",
            "shallow_gutter",
            "offset_pavers",
        ):
            em = self._terrain_masks.get(extra_t)
            if em is not None:
                stall_cap_mask |= em[ids]
        stall_cmd = torch.where(
            stall_cap_mask,
            torch.minimum(commanded, float(CURRICULUM_STALL_SPEED_CAP_MPS) * ep_time_s),
            commanded,
        )
        # v0.0.20d: Geometrically consistent promotion distance for center-spawned non-corridor tiles
        # (exit cleanly at 3.50-3.60 m BEFORE crossing 4.00 m tile seam -> promote cleanly at > 3.40 m,
        # while one-way corridors keep full 4.00 m threshold!).
        corridor_family = torch.zeros(len(ids), dtype=torch.bool, device=env.device)
        for cname in (
            "long_stairs_up",
            "wide_stairs_up",
            "wide_stairs_down",
            "taishan_irregular_stairs",
            "ramp_jump_drop",
            "mountain_platform_gap",
            "mountain_boulder_log",
            "mountain_scree_slope",
            "mountain_narrow_bridge",
        ):
            cm = self._terrain_masks.get(cname)
            if cm is not None:
                corridor_family |= cm[ids]
        non_corr_len = max(0.0, float(terrain_length) - 2.0 * float(NON_CORRIDOR_PROMOTE_MARGIN_M))
        eff_terrain_length = torch.where(
            corridor_family,
            torch.full((len(ids),), float(terrain_length), dtype=projected.dtype, device=env.device),
            torch.full((len(ids),), non_corr_len, dtype=projected.dtype, device=env.device),
        )
        move_up, move_down = compute_terrain_level_updates(
            maximum_distance=command.max_move_distance[ids],
            terrain_length=eff_terrain_length,
            terminated=terminated,
            projected_move_distance=projected,
            commanded_move_distance=commanded,
            stall_progress_ratio=stall_ratio,
            maneuver_mask=maneuver_mask,
            maneuver_promote_ratio=STAIR_MANEUVER_PROMOTE_PROGRESS_RATIO,
            stall_exempt_mask=stall_exempt_mask,
            stall_commanded_move_distance=stall_cmd,
        )
        # v0.0.20d: Stop L6->L1 starvation spiral during exploratory >1.25 m/s non-flat trials!
        # Full RL penalties, early terminations, and move_up stay 100% active; normal <=1.25 m/s
        # episodes (and ALL flat episodes at any speed) grade L0-L9 strictly and honestly.
        ep_max_cmd_buf = getattr(command, "ep_max_cmd_lin", None)
        if ep_max_cmd_buf is not None and ep_max_cmd_buf.shape[0] == env.num_envs:
            flat_mask = self._terrain_masks.get("flat")
            on_flat_ids = flat_mask[ids] if flat_mask is not None else torch.zeros(len(ids), dtype=torch.bool, device=env.device)
            hs_explore = (~on_flat_ids) & (ep_max_cmd_buf[ids] > float(CURRICULUM_HIGHSPEED_DEMOTE_EXEMPT_MPS))
            move_down = move_down & (~hs_explore)
        terrain.update_env_origins(ids, move_up, move_down)

        # Record episode up/down rates against the terrain family each env just finished, BEFORE dynamic migration.
        pre_masks = self._terrain_masks
        active_episode = env.episode_length_buf[ids] > 0
        for terrain_index, terrain_name in enumerate(self._terrain_names):
            pre_mask = pre_masks.get(terrain_name)
            if pre_mask is not None and self._terrain_has_envs.get(terrain_name, False):
                reset_mask = pre_mask[ids] & active_episode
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

        # Rebalance resetting envs across terrain columns when live dynamic_weights.json is active.
        if rebalance_reset_env_terrains(env, ids, self._terrain_names):
            fresh_masks = get_assigned_terrain_masks(env)
            if fresh_masks:
                self._terrain_masks = fresh_masks
                self._terrain_has_envs = {
                    name: bool(fresh_masks[name].any().item())
                    for name in self._terrain_names
                    if name in fresh_masks
                }

        levels = terrain.terrain_levels.float()
        max_level = float(max(0, terrain_generator.num_rows - 1))
        total_envs = float(max(1, env.num_envs))
        statistics = {"mean_level": torch.mean(levels)}
        for terrain_index, terrain_name in enumerate(self._terrain_names):
            terrain_mask = self._terrain_masks[terrain_name]
            if self._terrain_has_envs.get(terrain_name, False):
                terrain_levels = levels[terrain_mask]
                mean_level = torch.mean(terrain_levels)
                current_max = torch.max(terrain_levels)
                self._max_levels_reached[terrain_index] = torch.maximum(
                    self._max_levels_reached[terrain_index], current_max
                )
                l9_ratio = torch.mean((terrain_levels >= max_level - 0.5).float())
                l7_plus_ratio = torch.mean((terrain_levels >= max(0.0, max_level - 2.5)).float())
                env_share = terrain_mask.float().sum() / total_envs
            else:
                mean_level = torch.tensor(-1.0, device=env.device)
                l9_ratio = torch.tensor(0.0, device=env.device)
                l7_plus_ratio = torch.tensor(0.0, device=env.device)
                env_share = torch.tensor(0.0, device=env.device)

            statistics[f"{terrain_name}/mean_level"] = mean_level
            statistics[f"{terrain_name}/max_level_reached"] = self._max_levels_reached[terrain_index]
            statistics[f"{terrain_name}/l9_ratio"] = l9_ratio
            statistics[f"{terrain_name}/l7_plus_ratio"] = l7_plus_ratio
            statistics[f"{terrain_name}/up_rate"] = self._up_rate[terrain_index]
            statistics[f"{terrain_name}/down_rate"] = self._down_rate[terrain_index]
            statistics[f"{terrain_name}/env_share"] = env_share
        return statistics


@configclass
class ThunderRLGymVelocityCommandCfg(RLGymVelCommandCfg):
    class_type: type = ThunderRLGymVelocityCommand
    limit_vel_curriculum: list[dict] = deepcopy(Go2CommandsCfg().base_velocity.limit_vel_curriculum)
    terrain_max_command_ranges: dict = terrain_command_ranges()
    stair_resampling_time: float = STAIR_COMMAND_RESAMPLING_TIME_S
    enable_aggressive_bursts: bool = True
    aggressive_burst_prob: float = AGGRESSIVE_BURST_PROB
    aggressive_burst_min_s: float = AGGRESSIVE_BURST_MIN_S
    aggressive_burst_max_s: float = AGGRESSIVE_BURST_MAX_S
    aggressive_burst_min_speed_iter: float = AGGRESSIVE_BURST_MIN_SPEED_ITER
    pure_yaw_spin_prob: float = PURE_YAW_SPIN_PROB
    standstill_to_yaw_snap_prob: float = STANDSTILL_TO_YAW_SNAP_PROB
    standstill_to_sprint_snap_prob: float = STANDSTILL_TO_SPRINT_SNAP_PROB
    standstill_to_strafe_snap_prob: float = STANDSTILL_TO_STRAFE_SNAP_PROB
    standstill_to_arc_snap_prob: float = STANDSTILL_TO_ARC_SNAP_PROB
    stair_mid_stop_prob: float = STAIR_MID_STOP_PROB
    stair_maneuver_prob: float = STAIR_MANEUVER_PROB
    stair_slow_creep_prob: float = STAIR_SLOW_CREEP_PROB
    stair_lateral_diagonal_prob: float = STAIR_LATERAL_DIAGONAL_PROB
    stair_straight_cmd_prob: float = STAIR_STRAIGHT_CMD_PROB
    flat_low_speed_band_prob: float = FLAT_LOW_SPEED_BAND_PROB
    flat_omni_strafe_prob: float = FLAT_OMNI_STRAFE_PROB
    flat_pure_yaw_band_prob: float = FLAT_PURE_YAW_BAND_PROB
    flat_arc_turn_prob: float = FLAT_ARC_TURN_PROB
    flat_accel_decel_step_prob: float = FLAT_ACCEL_DECEL_STEP_PROB
    omni_to_stop_snap_prob: float = OMNI_TO_STOP_SNAP_PROB
    flat_long_standstill_prob: float = FLAT_LONG_STANDSTILL_PROB
    flat_long_standstill_fresh_prob: float = FLAT_LONG_STANDSTILL_FRESH_PROB
    flat_long_standstill_min_s: float = FLAT_LONG_STANDSTILL_MIN_S
    flat_long_standstill_max_s: float = FLAT_LONG_STANDSTILL_MAX_S
