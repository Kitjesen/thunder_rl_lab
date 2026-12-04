"""Climb-focused velocity commands with elevation ratchet, summit state, and integrated desired yaw."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.utils import configclass

from thunder_lab3.assets.contract import POSE_CONTACT_HEIGHT
from thunder_lab3.tasks.thunder.commands import ThunderRLGymVelocityCommand, ThunderRLGymVelocityCommandCfg
from thunder_lab3.tasks.thunder.mdp.privileged import tensor

from .config import (
    CLIMB_COMMAND_RANGE_CURRICULUM,
    CLIMB_INITIAL_RANGES,
    CLIMB_RESAMPLING_TIME_S,
    CLIMB_STRAIGHT_COMMAND_PROB,
    CLIMB_TERRAIN_MAX_COMMANDS,
    CLIMB_ZERO_COMMAND_CURRICULUM,
    apply_straight_command_snap,
)


class ThunderClimbVelCommand(ThunderRLGymVelocityCommand):
    """Extends ThunderRLGymVelocityCommand with elevation tracking, summit state, and desired heading."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.max_z_gain = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.z_ratchet_delta = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.desired_yaw = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.summit_reached = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.wall_recoil_m = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.wall_base_pause_s = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.peak_base_impact_n = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.peak_leg_impact_n = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.climb_airborne_s = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.nose_wall_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.nose_wall_stage = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.nose_wall_face = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def _resolve_ids(self, env_ids: Sequence[int] | slice | None):
        if env_ids is None or isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device)[env_ids or slice(None)]
        return env_ids

    def _resample(self, env_ids: Sequence[int] | slice):
        resolved = self._resolve_ids(env_ids)
        super()._resample(env_ids)
        if len(resolved) > 0:
            prev_xy = self.velocity_command_b[resolved, :2].clone()
            snapped = apply_straight_command_snap(
                self.velocity_command_b[resolved],
                straight_prob=float(getattr(self.cfg, "straight_command_prob", CLIMB_STRAIGHT_COMMAND_PROB)),
            )
            self.velocity_command_b[resolved] = snapped
            if hasattr(self, "_requested_velocity_command_b"):
                self._requested_velocity_command_b[resolved] = snapped
            self.commands_xy_accumulation[resolved] += (snapped[:, :2] - prev_xy) * (
                float(self._env.step_dt) / max(float(self.cfg.resampling_time), 1.0e-6)
            )
        if hasattr(self, "desired_yaw") and len(resolved) > 0:
            self.desired_yaw[resolved] = tensor(self.robot.data.heading_w)[resolved]

    def reset(self, env_ids: Sequence[int] | slice | None = None):
        resolved = self._resolve_ids(env_ids)
        if hasattr(self, "max_z_gain"):
            self.max_z_gain[resolved] = 0.0
            self.z_ratchet_delta[resolved] = 0.0
            self.summit_reached[resolved] = False
            self.wall_recoil_m[resolved] = 0.0
            self.wall_base_pause_s[resolved] = 0.0
            self.peak_base_impact_n[resolved] = 0.0
            self.peak_leg_impact_n[resolved] = 0.0
            self.climb_airborne_s[resolved] = 0.0
            self.nose_wall_active[resolved] = False
            self.nose_wall_stage[resolved] = 0
            self.nose_wall_face[resolved] = 0
        result = super().reset(env_ids)
        if hasattr(self, "desired_yaw") and len(resolved) > 0:
            self.desired_yaw[resolved] = tensor(self.robot.data.heading_w)[resolved]
        return result

    def _update_command(self):
        super()._update_command()
        dt = float(self._env.step_dt)
        self.desired_yaw.add_(self.velocity_command_b[:, 2] * dt)
        root_z = tensor(self.robot.data.root_pos_w)[:, 2]
        origin_z = self._env.scene.env_origins[:, 2]
        settled = self._env.episode_length_buf >= 5
        z_gain = torch.where(
            settled,
            torch.clamp(root_z - (origin_z + float(POSE_CONTACT_HEIGHT)), min=0.0),
            torch.zeros_like(self.max_z_gain),
        )
        new_max = torch.maximum(self.max_z_gain, z_gain)
        self.z_ratchet_delta = torch.clamp(new_max - self.max_z_gain, min=0.0)
        self.max_z_gain = new_max


@configclass
class ThunderClimbVelCommandCfg(ThunderRLGymVelocityCommandCfg):
    class_type: type = ThunderClimbVelCommand
    straight_command_prob: float = CLIMB_STRAIGHT_COMMAND_PROB


def thunder_climb_velocity_command_cfg() -> ThunderClimbVelCommandCfg:
    """Build velocity command config with uniform symmetric sampling (disables dynamic_resample lock)."""
    cfg = ThunderClimbVelCommandCfg()
    cfg.dynamic_resample_commands = False
    cfg.straight_command_prob = CLIMB_STRAIGHT_COMMAND_PROB
    cfg.ranges.lin_vel_x = CLIMB_INITIAL_RANGES["lin_vel_x"]
    cfg.ranges.lin_vel_y = CLIMB_INITIAL_RANGES["lin_vel_y"]
    cfg.ranges.ang_vel_yaw = CLIMB_INITIAL_RANGES["ang_vel_yaw"]
    cfg.command_range_curriculum = [dict(stage) for stage in CLIMB_COMMAND_RANGE_CURRICULUM]
    cfg.limit_vel_curriculum = []
    cfg.limit_vel_prob = 0.0
    cfg.limit_vel_hold_prob = 0.0
    cfg.terrain_max_command_ranges = {name: dict(axes) for name, axes in CLIMB_TERRAIN_MAX_COMMANDS.items()}
    cfg.command_clip_rules = []
    cfg.zero_command_curriculum = dict(CLIMB_ZERO_COMMAND_CURRICULUM)
    cfg.resampling_time = CLIMB_RESAMPLING_TIME_S
    cfg.resampling_time_range = (CLIMB_RESAMPLING_TIME_S, CLIMB_RESAMPLING_TIME_S)
    cfg.stair_resampling_time = 0.0
    return cfg


@configclass
class ClimbCommandsCfg:
    base_velocity = thunder_climb_velocity_command_cfg()


__all__ = ["ClimbCommandsCfg", "ThunderClimbVelCommand", "ThunderClimbVelCommandCfg", "thunder_climb_velocity_command_cfg"]
