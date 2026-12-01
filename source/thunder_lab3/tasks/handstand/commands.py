"""Command generator for Thunder-Handstand-Spin-v0 (4-wheel, handstand loco, Thomas-flare spin)."""
from __future__ import annotations

import math
import os
import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

from thunder_lab3.tasks.thunder.mdp.terms import env_indices
from .config import (
    HANDSTAND_CMD_DIM,
    PLAY_MODES,
    handstand_curriculum_state,
    horizontal_heading_frame,
    target_gravity_b,
    vertical_spin_rate,
)


def sample_handstand_commands(
    n: int,
    device: torch.device,
    dtype: torch.dtype,
    current_iteration: float,
    *,
    rel_four_wheel: float = 0.15,
    rel_handstand: float = 0.45,
    rel_flare: float = 0.40,
    fixed_mode: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample (command[N, 7], phase[N]) using smoothly annealed speed & spin curricula."""
    sched = handstand_curriculum_state(current_iteration)
    cmd = torch.zeros((n, HANDSTAND_CMD_DIM), device=device, dtype=dtype)
    phase = torch.rand(n, device=device, dtype=dtype) * (2.0 * math.pi)

    if fixed_mode == "handstand":
        is_four = torch.zeros(n, dtype=torch.bool, device=device)
        is_hs = torch.ones(n, dtype=torch.bool, device=device)
        is_flare = torch.zeros(n, dtype=torch.bool, device=device)
    elif fixed_mode == "spin":
        is_four = torch.zeros(n, dtype=torch.bool, device=device)
        is_hs = torch.zeros(n, dtype=torch.bool, device=device)
        is_flare = torch.ones(n, dtype=torch.bool, device=device)
    else:
        u = torch.rand(n, device=device)
        is_four = u < rel_four_wheel
        is_hs = (u >= rel_four_wheel) & (u < rel_four_wheel + rel_handstand)
        is_flare = ~(is_four | is_hs)

    # Mode 0: 4-wheel stance / landing
    if bool(is_four.any()):
        k = int(is_four.sum().item())
        sub = torch.rand(k, device=device)
        vx = (2.0 * torch.rand(k, device=device, dtype=dtype) - 1.0) * 1.0
        vy = (2.0 * torch.rand(k, device=device, dtype=dtype) - 1.0) * 0.5
        wz = (2.0 * torch.rand(k, device=device, dtype=dtype) - 1.0) * 1.5
        zero_mask = sub < 0.30
        vx = torch.where(zero_mask, torch.zeros_like(vx), vx)
        vy = torch.where(zero_mask, torch.zeros_like(vy), vy)
        wz = torch.where(zero_mask, torch.zeros_like(wz), wz)
        cmd[is_four, 0] = vx
        cmd[is_four, 1] = vy
        cmd[is_four, 2] = wz
        cmd[is_four, 3] = 0.0
        cmd[is_four, 4] = 0.0

    # Mode 1: 2-wheel front handstand locomotion
    if bool(is_hs.any()):
        k = int(is_hs.sum().item())
        sub = torch.rand(k, device=device)
        v_max = sched["handstand_lin_vel_max"]
        w_max = sched["handstand_ang_vel_max"]
        vf = (2.0 * torch.rand(k, device=device, dtype=dtype) - 1.0) * v_max
        ws = (2.0 * torch.rand(k, device=device, dtype=dtype) - 1.0) * w_max
        # 20% stationary handstand balance, 30% straight rolling, 25% pure turning, 25% combined
        still = sub < 0.20
        straight = (sub >= 0.20) & (sub < 0.50)
        turn = (sub >= 0.50) & (sub < 0.75)
        vf = torch.where(still | turn, torch.zeros_like(vf), vf)
        ws = torch.where(still | straight, torch.zeros_like(ws), ws)
        cmd[is_hs, 0] = vf
        cmd[is_hs, 1] = 0.0
        cmd[is_hs, 2] = ws
        cmd[is_hs, 3] = 1.0
        cmd[is_hs, 4] = 0.0

    # Mode 2: Thomas-flare high-speed spin on front 2 wheels
    if bool(is_flare.any()):
        k = int(is_flare.sum().item())
        sub = torch.rand(k, device=device)
        w_min = sched["flare_spin_min"]
        w_max = sched["flare_spin_max"]
        mag = w_min + torch.rand(k, device=device, dtype=dtype) * max(w_max - w_min, 0.1)
        sign = torch.where(torch.rand(k, device=device) < 0.5, -1.0, 1.0).to(dtype)
        vf = (2.0 * torch.rand(k, device=device, dtype=dtype) - 1.0) * 0.30
        vf = torch.where(sub < 0.70, torch.zeros_like(vf), vf)
        cmd[is_flare, 0] = vf
        cmd[is_flare, 1] = 0.0
        cmd[is_flare, 2] = sign * mag
        cmd[is_flare, 3] = 1.0
        cmd[is_flare, 4] = 1.0
        cmd[is_flare, 5] = torch.sin(phase[is_flare])
        cmd[is_flare, 6] = torch.cos(phase[is_flare])

    return cmd, phase


class HandstandSpinCommand(CommandTerm):
    """7-D command manager driving 4-wheel stance, handstand locomotion, and Thomas-flare high-speed spin."""

    cfg: HandstandSpinCommandCfg

    def __init__(self, cfg: HandstandSpinCommandCfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self._cmd = torch.zeros((self.num_envs, HANDSTAND_CMD_DIM), device=self.device)
        self.flare_phase = torch.zeros(self.num_envs, device=self.device)
        self.time_since_mode_switch = torch.full((self.num_envs,), 10.0, device=self.device)
        self._prev_hs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.metrics["error_vel_horiz"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_spin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["handstand_align"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["abs_spin_rate"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["flare_abs_spin_rate"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["base_height"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self._cmd

    def _current_iteration(self) -> float:
        if self.cfg.fixed_curriculum_iteration is not None:
            return float(self.cfg.fixed_curriculum_iteration)
        return float(self._env.common_step_counter) / float(max(1, self.cfg.num_steps_per_iter))

    def _resample_command(self, env_ids):
        ids = env_indices(env_ids, self.num_envs, self.device)
        if not len(ids):
            return
        pending = getattr(self._env, "_has_pending_handstand_reset", None)
        if pending is not None and bool(pending[ids].any()):
            take_mask = pending[ids]
            take_ids = ids[take_mask]
            rest_ids = ids[~take_mask]
            self._cmd[take_ids] = self._env._pending_handstand_reset_cmd[take_ids]
            self.flare_phase[take_ids] = self._env._pending_handstand_reset_phase[take_ids]
            pending[take_ids] = False
            # Fresh reset is already posed for its mode; give brief transition grace if starting flat->hs
            hs_now = self._cmd[take_ids, 3] > 0.5
            started_rsi = getattr(self._env, "_handstand_started_rsi", None)
            if started_rsi is not None:
                needs_kickup = hs_now & (~started_rsi[take_ids])
                self.time_since_mode_switch[take_ids] = torch.where(
                    needs_kickup,
                    torch.zeros(len(take_ids), device=self.device),
                    torch.full((len(take_ids),), 10.0, device=self.device),
                )
            else:
                self.time_since_mode_switch[take_ids] = 0.0
            self._prev_hs[take_ids] = hs_now
            if not len(rest_ids):
                return
            ids = rest_ids

        # Mid-episode resample (or non-hybrid reset)
        play_mode = self.cfg.play_mode
        if play_mode == "showcase":
            self._apply_showcase_schedule(ids)
            return

        new_cmd, new_phase = sample_handstand_commands(
            len(ids),
            self.device,
            self._cmd.dtype,
            self._current_iteration(),
            rel_four_wheel=self.cfg.rel_four_wheel,
            rel_handstand=self.cfg.rel_handstand,
            rel_flare=self.cfg.rel_flare,
            fixed_mode=play_mode if play_mode in ("handstand", "spin") else None,
        )
        new_hs = new_cmd[:, 3] > 0.5
        switched = new_hs != self._prev_hs[ids]
        self.time_since_mode_switch[ids] = torch.where(switched, torch.zeros_like(self.time_since_mode_switch[ids]), self.time_since_mode_switch[ids])
        self._cmd[ids] = new_cmd
        self.flare_phase[ids] = new_phase
        self._prev_hs[ids] = new_hs

    def _apply_showcase_schedule(self, ids: torch.Tensor):
        """Deterministic choreography for playback demos: kick-up -> roll -> high-speed Thomas spin -> land."""
        t = self._env.episode_length_buf[ids].float() * float(self._env.step_dt)
        cmd = torch.zeros((len(ids), HANDSTAND_CMD_DIM), device=self.device, dtype=self._cmd.dtype)
        # 0..4s: kick up & balance handstand; 4..8s: handstand forward glide;
        # 8..15s: blazing CCW Thomas flare spin (+8 rad/s); 15..20s: CW Thomas flare spin (-8 rad/s); 20+s: land 4-wheel
        s1 = (t >= 0.0) & (t < 4.0)
        s2 = (t >= 4.0) & (t < 8.0)
        s3 = (t >= 8.0) & (t < 14.0)
        s4 = (t >= 14.0) & (t < 20.0)
        cmd[s1, 3] = 1.0
        cmd[s2, 0] = 0.8
        cmd[s2, 3] = 1.0
        cmd[s3, 2] = 8.0
        cmd[s3, 3] = 1.0
        cmd[s3, 4] = 1.0
        cmd[s4, 2] = -8.0
        cmd[s4, 3] = 1.0
        cmd[s4, 4] = 1.0
        self._cmd[ids] = cmd

    def _update_command(self):
        dt = float(self._env.step_dt)
        self.time_since_mode_switch += dt
        if self.cfg.play_mode == "showcase":
            all_ids = torch.arange(self.num_envs, device=self.device)
            prev_hs = self._cmd[:, 3] > 0.5
            self._apply_showcase_schedule(all_ids)
            switched = (self._cmd[:, 3] > 0.5) != prev_hs
            self.time_since_mode_switch = torch.where(switched, torch.zeros_like(self.time_since_mode_switch), self.time_since_mode_switch)

        # Advance Thomas-flare phase clock smoothly; frequency scales mildly with |w_spin| (even under mirror!)
        is_flare = (self._cmd[:, 3] > 0.5) & (self._cmd[:, 4] > 0.5)
        freq_hz = (0.9 + 0.12 * self._cmd[:, 2].abs()).clamp(1.0, 2.2)
        self.flare_phase = (self.flare_phase + (2.0 * math.pi) * freq_hz * dt) % (2.0 * math.pi)
        self._cmd[:, 5] = torch.where(is_flare, torch.sin(self.flare_phase), torch.zeros_like(self.flare_phase))
        self._cmd[:, 6] = torch.where(is_flare, torch.cos(self.flare_phase), torch.zeros_like(self.flare_phase))

    def _update_metrics(self):
        vel_xy = self.robot.data.root_lin_vel_w.torch[:, :2]
        fh, yh = horizontal_heading_frame(self.robot.data.root_quat_w.torch)
        v_fwd = (vel_xy * fh).sum(dim=-1)
        v_lat = (vel_xy * yh).sum(dim=-1)
        self.metrics["error_vel_horiz"][:] = torch.hypot(v_fwd - self._cmd[:, 0], v_lat - self._cmd[:, 1])

        g = self.robot.data.projected_gravity_b.torch
        w_spin = vertical_spin_rate(self.robot.data.root_ang_vel_b.torch, g)
        self.metrics["error_spin_vel"][:] = (w_spin - self._cmd[:, 2]).abs()
        self.metrics["abs_spin_rate"][:] = w_spin.abs()
        is_flare = (self._cmd[:, 3] > 0.5) & (self._cmd[:, 4] > 0.5)
        self.metrics["flare_abs_spin_rate"][:] = torch.where(is_flare, w_spin.abs(), torch.zeros_like(w_spin))
        g_star = target_gravity_b(self._cmd[:, 3], self._cmd[:, 4])
        self.metrics["handstand_align"][:] = (g * g_star).sum(dim=-1)
        self.metrics["base_height"][:] = self.robot.data.root_pos_w.torch[:, 2]


@configclass
class HandstandSpinCommandCfg(CommandTermCfg):
    class_type: type = HandstandSpinCommand
    asset_name: str = "robot"
    resampling_time_range: tuple[float, float] = (8.0, 12.0)
    num_steps_per_iter: int = 24
    rel_four_wheel: float = 0.15
    rel_handstand: float = 0.45
    rel_flare: float = 0.40
    fixed_curriculum_iteration: float | None = None
    play_mode: str | None = None  # None (training) or one of PLAY_MODES
    debug_vis: bool = False
