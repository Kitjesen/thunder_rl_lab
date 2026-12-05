"""Command generator for Thunder-Handstand-Spin-v0 (v2: 4-D joystick command for 4 unified actions)."""
from __future__ import annotations

import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

from thunder_lab3.tasks.thunder.mdp.terms import env_indices
from .config import (
    HANDSTAND_CMD_DIM,
    HANDSTAND_WHEEL_RADIUS_M,
    HS_HIGH_SPIN_START_RAD_S,
    SPIN4_TUCK_START_RAD_S,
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
    rel_four_loco: float = 0.15,
    rel_four_spin: float = 0.20,
    rel_hs_loco: float = 0.35,
    rel_hs_spin: float = 0.30,
    fixed_mode: str | None = None,
) -> torch.Tensor:
    """Sample 4-D commands [v_fwd, v_lat, w_spin, handstand_cmd] across all 4 unified actions."""
    sched = handstand_curriculum_state(current_iteration)
    cmd = torch.zeros((n, HANDSTAND_CMD_DIM), device=device, dtype=dtype)

    if fixed_mode == "handstand":
        is_four_loco = torch.zeros(n, dtype=torch.bool, device=device)
        is_four_spin = torch.zeros(n, dtype=torch.bool, device=device)
        is_hs_loco = torch.ones(n, dtype=torch.bool, device=device)
        is_hs_spin = torch.zeros(n, dtype=torch.bool, device=device)
    elif fixed_mode == "spin":
        is_four_loco = torch.zeros(n, dtype=torch.bool, device=device)
        is_four_spin = torch.zeros(n, dtype=torch.bool, device=device)
        is_hs_loco = torch.zeros(n, dtype=torch.bool, device=device)
        is_hs_spin = torch.ones(n, dtype=torch.bool, device=device)
    else:
        u = torch.rand(n, device=device)
        c1 = rel_four_loco
        c2 = c1 + rel_four_spin
        c3 = c2 + rel_hs_loco
        is_four_loco = u < c1
        is_four_spin = (u >= c1) & (u < c2)
        is_hs_loco = (u >= c2) & (u < c3)
        is_hs_spin = u >= c3

    # Action 1: Regular 4-wheel locomotion & handstand landing
    if bool(is_four_loco.any()):
        k = int(is_four_loco.sum().item())
        sub = torch.rand(k, device=device)
        vx = (2.0 * torch.rand(k, device=device, dtype=dtype) - 1.0) * 1.0
        vy = (2.0 * torch.rand(k, device=device, dtype=dtype) - 1.0) * 0.5
        wz = (2.0 * torch.rand(k, device=device, dtype=dtype) - 1.0) * 1.5
        zero_mask = sub < 0.30
        cmd[is_four_loco, 0] = torch.where(zero_mask, torch.zeros_like(vx), vx)
        cmd[is_four_loco, 1] = torch.where(zero_mask, torch.zeros_like(vy), vy)
        cmd[is_four_loco, 2] = torch.where(zero_mask, torch.zeros_like(wz), wz)
        cmd[is_four_loco, 3] = 0.0

    # Action 2: Inward-tucked low-crouch 4-wheel high-speed spin (up to +-8 rad/s)
    if bool(is_four_spin.any()):
        k = int(is_four_spin.sum().item())
        sub = torch.rand(k, device=device)
        w_min = sched["spin4_min"]
        w_max = sched["spin4_max"]
        mag = w_min + torch.rand(k, device=device, dtype=dtype) * max(w_max - w_min, 0.1)
        sign = torch.where(torch.rand(k, device=device) < 0.5, -1.0, 1.0).to(dtype)
        vx = (2.0 * torch.rand(k, device=device, dtype=dtype) - 1.0) * 0.20
        vy_drift = (2.0 * torch.rand(k, device=device, dtype=dtype) - 1.0) * 0.15
        cmd[is_four_spin, 0] = torch.where(sub < 0.75, torch.zeros_like(vx), vx)
        cmd[is_four_spin, 1] = torch.where(torch.rand(k, device=device) < 0.20, vy_drift, torch.zeros_like(vy_drift))
        cmd[is_four_spin, 2] = sign * mag
        cmd[is_four_spin, 3] = 0.0

    # Action 3: Pose B (84 deg) front-wheel handstand balance, locomotion & moderate turns
    if bool(is_hs_loco.any()):
        k = int(is_hs_loco.sum().item())
        sub = torch.rand(k, device=device)
        v_max = sched["handstand_lin_vel_max"]
        w_max = sched["handstand_ang_vel_max"]
        vf = (2.0 * torch.rand(k, device=device, dtype=dtype) - 1.0) * v_max
        ws = (2.0 * torch.rand(k, device=device, dtype=dtype) - 1.0) * w_max
        vy_drift = (2.0 * torch.rand(k, device=device, dtype=dtype) - 1.0) * 0.15
        still = sub < 0.50
        straight = (sub >= 0.50) & (sub < 0.72)
        turn = (sub >= 0.72) & (sub < 0.86)
        cmd[is_hs_loco, 0] = torch.where(still | turn, torch.zeros_like(vf), vf)
        cmd[is_hs_loco, 1] = torch.where((~still) & (torch.rand(k, device=device) < 0.20), vy_drift, torch.zeros_like(vy_drift))
        cmd[is_hs_loco, 2] = torch.where(still | straight, torch.zeros_like(ws), ws)
        cmd[is_hs_loco, 3] = 1.0

    # Action 4: Pose D' (89 deg zero-splay) full-speed vertical handstand spin (up to +-11.2 rad/s)
    if bool(is_hs_spin.any()):
        k = int(is_hs_spin.sum().item())
        sub = torch.rand(k, device=device)
        w_min = sched["high_spin_min"]
        w_max = sched["high_spin_max"]
        mag = w_min + torch.rand(k, device=device, dtype=dtype) * max(w_max - w_min, 0.1)
        sign = torch.where(torch.rand(k, device=device) < 0.5, -1.0, 1.0).to(dtype)
        vf = (2.0 * torch.rand(k, device=device, dtype=dtype) - 1.0) * 0.25
        vy_drift = (2.0 * torch.rand(k, device=device, dtype=dtype) - 1.0) * 0.15
        inplace_spin = sub < 0.75
        cmd[is_hs_spin, 0] = torch.where(inplace_spin, torch.zeros_like(vf), vf)
        cmd[is_hs_spin, 1] = torch.where((~inplace_spin) & (torch.rand(k, device=device) < 0.50), vy_drift, torch.zeros_like(vy_drift))
        cmd[is_hs_spin, 2] = sign * mag
        cmd[is_hs_spin, 3] = 1.0

    return cmd


class HandstandSpinCommand(CommandTerm):
    """4-D joystick command manager driving 4-wheel loco, tucked 4-wheel spin, Pose B loco, and Pose D' spin."""

    cfg: HandstandSpinCommandCfg

    def __init__(self, cfg: HandstandSpinCommandCfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self._cmd = torch.zeros((self.num_envs, HANDSTAND_CMD_DIM), device=self.device)
        self.time_since_mode_switch = torch.full((self.num_envs,), 10.0, device=self.device)
        self._prev_hs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.metrics["error_vel_horiz"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_spin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["handstand_align"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["abs_spin_rate"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["four_spin_rate"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["hs_high_spin_rate"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["hs_high_spin_rear_z"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["base_height"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["min_same_side_wheel_gap"] = torch.zeros(self.num_envs, device=self.device)
        self._all_wheel_ids = [
            self.robot.body_names.index(n) for n in ("fr_foot_Link", "fl_foot_Link", "rr_foot_Link", "rl_foot_Link")
        ]
        self._rear_wheel_ids = self._all_wheel_ids[2:]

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
            pending[take_ids] = False
            hs_now = self._cmd[take_ids, 3] > 0.5
            started_rsi = getattr(self._env, "_handstand_started_rsi", None)
            if started_rsi is not None:
                needs_transition = hs_now != started_rsi[take_ids]
                self.time_since_mode_switch[take_ids] = torch.where(
                    needs_transition,
                    torch.zeros(len(take_ids), device=self.device),
                    torch.full((len(take_ids),), 10.0, device=self.device),
                )
            else:
                self.time_since_mode_switch[take_ids] = 0.0
            self._prev_hs[take_ids] = hs_now
            if not len(rest_ids):
                return
            ids = rest_ids

        play_mode = self.cfg.play_mode
        if play_mode == "showcase":
            self._apply_showcase_schedule(ids)
            return

        new_cmd = sample_handstand_commands(
            len(ids),
            self.device,
            self._cmd.dtype,
            self._current_iteration(),
            rel_four_loco=self.cfg.rel_four_loco,
            rel_four_spin=self.cfg.rel_four_spin,
            rel_hs_loco=self.cfg.rel_hs_loco,
            rel_hs_spin=self.cfg.rel_hs_spin,
            fixed_mode=play_mode if play_mode in ("handstand", "spin") else None,
        )
        # On 25% of resamples while actively spinning in Pose D', command a full bidirectional reversal (+w <-> -w)
        # so the policy masters aggressive spin reversals under slopes, battery sag, and encoder bias.
        if play_mode is None:
            prev_cmd = self._cmd[ids]
            was_hs_spin = (prev_cmd[:, 3] > 0.5) & (prev_cmd[:, 2].abs() >= HS_HIGH_SPIN_START_RAD_S)
            do_reverse = was_hs_spin & (torch.rand(len(ids), device=self.device) < 0.25)
            if bool(do_reverse.any()):
                rev_cmd = prev_cmd.clone()
                rev_cmd[:, 2] = -prev_cmd[:, 2]
                new_cmd = torch.where(do_reverse.unsqueeze(-1), rev_cmd, new_cmd)
        new_hs = new_cmd[:, 3] > 0.5
        switched = new_hs != self._prev_hs[ids]
        self.time_since_mode_switch[ids] = torch.where(
            switched,
            torch.zeros_like(self.time_since_mode_switch[ids]),
            self.time_since_mode_switch[ids],
        )
        self._cmd[ids] = new_cmd
        self._prev_hs[ids] = new_hs

    def _apply_showcase_schedule(self, ids: torch.Tensor):
        """Deterministic playback demo with smooth joystick-like ramps across all 4 actions."""
        t = self._env.episode_length_buf[ids].float() * float(self._env.step_dt)
        cmd = torch.zeros((len(ids), HANDSTAND_CMD_DIM), device=self.device, dtype=self._cmd.dtype)
        # 0..3.5s: 4-wheel inward-tucked spin (+6.5 rad/s, smooth 0.5s ramp)
        s0 = (t >= 0.0) & (t < 3.5)
        w0 = 6.5 * (t / 0.5).clamp(0.0, 1.0) * ((3.5 - t) / 0.4).clamp(0.0, 1.0)
        cmd[s0, 2] = w0[s0]
        # 3.5..5.5s: kick-up & Pose B balance
        s1 = (t >= 3.5) & (t < 5.5)
        cmd[s1, 3] = 1.0
        # 5.5..8.5s: Pose B handstand forward glide (+0.9 m/s)
        s2 = (t >= 5.5) & (t < 8.5)
        cmd[s2, 0] = 0.9 * ((t[s2] - 5.5) / 0.5).clamp(0.0, 1.0) * ((8.5 - t[s2]) / 0.4).clamp(0.0, 1.0)
        cmd[s2, 3] = 1.0
        # 8.5..14.0s: smooth ramp into Pose D' full-speed CCW spin (+9.0 rad/s)
        s3 = (t >= 8.5) & (t < 14.0)
        cmd[s3, 2] = 9.0 * ((t[s3] - 8.5) / 1.0).clamp(0.0, 1.0)
        cmd[s3, 3] = 1.0
        # 14.0..19.5s: smooth reversal to Pose D' CW spin (-9.0 rad/s), then decel to 0
        s4 = (t >= 14.0) & (t < 19.5)
        rev = 9.0 - 18.0 * ((t[s4] - 14.0) / 1.4).clamp(0.0, 1.0)
        decel = ((19.5 - t[s4]) / 0.8).clamp(0.0, 1.0)
        cmd[s4, 2] = rev * decel
        cmd[s4, 3] = 1.0
        # 19.5+s: smooth 4-wheel landing & stop (all zeros)
        self._cmd[ids] = cmd

    def _update_command(self):
        dt = float(self._env.step_dt)
        self.time_since_mode_switch += dt
        if self.cfg.play_mode == "showcase":
            all_ids = torch.arange(self.num_envs, device=self.device)
            prev_hs = self._cmd[:, 3] > 0.5
            self._apply_showcase_schedule(all_ids)
            switched = (self._cmd[:, 3] > 0.5) != prev_hs
            self.time_since_mode_switch = torch.where(
                switched,
                torch.zeros_like(self.time_since_mode_switch),
                self.time_since_mode_switch,
            )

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

        is_four_spin = (self._cmd[:, 3] <= 0.5) & (self._cmd[:, 2].abs() >= SPIN4_TUCK_START_RAD_S)
        is_hs_spin = (self._cmd[:, 3] > 0.5) & (self._cmd[:, 2].abs() >= HS_HIGH_SPIN_START_RAD_S)
        self.metrics["four_spin_rate"][:] = torch.where(is_four_spin, w_spin.abs(), torch.zeros_like(w_spin))
        self.metrics["hs_high_spin_rate"][:] = torch.where(is_hs_spin, w_spin.abs(), torch.zeros_like(w_spin))
        wheel_pos = self.robot.data.body_pos_w.torch[:, self._all_wheel_ids, :]
        z_ground = wheel_pos[:, :, 2].amin(dim=-1) - HANDSTAND_WHEEL_RADIUS_M
        rear_z_mean = wheel_pos[:, 2:, 2].mean(dim=-1) - z_ground
        self.metrics["hs_high_spin_rear_z"][:] = torch.where(is_hs_spin, rear_z_mean, torch.zeros_like(rear_z_mean))
        d_fr_rr = torch.linalg.vector_norm(wheel_pos[:, 0] - wheel_pos[:, 2], dim=-1)
        d_fl_rl = torch.linalg.vector_norm(wheel_pos[:, 1] - wheel_pos[:, 3], dim=-1)
        self.metrics["min_same_side_wheel_gap"][:] = torch.minimum(d_fr_rr, d_fl_rl) - 2.0 * HANDSTAND_WHEEL_RADIUS_M

        g_star = target_gravity_b(self._cmd[:, 3], self._cmd[:, 2])
        self.metrics["handstand_align"][:] = (g * g_star).sum(dim=-1)
        # In-place copy avoids aliasing Newton's live state_0.joint_q[:, 2] view!
        self.metrics["base_height"][:] = self.robot.data.root_pos_w.torch[:, 2] - z_ground


@configclass
class HandstandSpinCommandCfg(CommandTermCfg):
    class_type: type = HandstandSpinCommand
    asset_name: str = "robot"
    resampling_time_range: tuple[float, float] = (4.5, 7.5)
    num_steps_per_iter: int = 24
    rel_four_loco: float = 0.20
    rel_four_spin: float = 0.20
    rel_hs_loco: float = 0.30
    rel_hs_spin: float = 0.30
    fixed_curriculum_iteration: float | None = None
    play_mode: str | None = None
    debug_vis: bool = False
