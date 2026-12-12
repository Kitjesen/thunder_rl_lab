"""Control-loop latency & jitter-randomized action terms for Thunder-Handstand-Spin-v0 (Sim2Real)."""
from __future__ import annotations

from collections.abc import Sequence

import torch


class ActionDelayBuffer:
    """Per-environment ring buffer simulating 0..max_delay control-step bus/driver latency + step jitter."""

    def __init__(
        self,
        num_envs: int,
        action_dim: int,
        min_delay: int,
        max_delay: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
        jitter_prob: float = 0.0,
    ):
        if min_delay < 0 or max_delay < min_delay:
            raise ValueError(f"Invalid delay range: min_delay={min_delay}, max_delay={max_delay}")
        self.num_envs = int(num_envs)
        self.action_dim = int(action_dim)
        self.min_delay = int(min_delay)
        self.max_delay = int(max_delay)
        self.jitter_prob = float(jitter_prob)
        self.device = torch.device(device)
        self.dtype = dtype
        self.history = torch.zeros((self.num_envs, self.max_delay + 1, self.action_dim), device=self.device, dtype=self.dtype)
        self.delay_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.initialized = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._has_uninitialized = True
        self._env_idx = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self.reset(None)

    def _resolve_ids(self, env_ids: Sequence[int] | torch.Tensor | slice | None) -> torch.Tensor:
        if env_ids is None or isinstance(env_ids, slice):
            return self._env_idx[env_ids or slice(None)]
        if isinstance(env_ids, torch.Tensor):
            return env_ids.to(device=self.device, dtype=torch.long)
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

    def reset(
        self,
        env_ids: Sequence[int] | torch.Tensor | slice | None = None,
        shared_delay_steps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ids = self._resolve_ids(env_ids)
        if len(ids) == 0:
            return self.delay_steps
        self.history[ids] = 0.0
        self.initialized[ids] = False
        self._has_uninitialized = True
        if shared_delay_steps is not None:
            self.delay_steps[ids] = shared_delay_steps[ids].clamp(self.min_delay, self.max_delay)
        elif self.max_delay == self.min_delay:
            self.delay_steps[ids] = self.min_delay
        elif self.min_delay == 0 and self.max_delay == 2:
            # Balanced real-hardware CAN+IMU+50Hz loop latency: 25% 0ms, 55% 20ms, 20% 40ms
            u = torch.rand(len(ids), device=self.device)
            sampled = torch.where(u < 0.25, 0, torch.where(u < 0.80, 1, 2)).to(torch.long)
            self.delay_steps[ids] = sampled
        else:
            self.delay_steps[ids] = torch.randint(
                self.min_delay,
                self.max_delay + 1,
                (len(ids),),
                device=self.device,
                dtype=torch.long,
            )
        return self.delay_steps

    def push_and_select(
        self,
        actions: torch.Tensor,
        step_jitter_override: torch.Tensor | None = None,
        init_value: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.max_delay == 0:
            return actions, self.delay_steps
        if actions.dtype != self.history.dtype:
            self.history = self.history.to(dtype=actions.dtype)
        # Shift history slots without allocating a temporary clone on every control step.
        for slot in range(self.max_delay, 0, -1):
            self.history[:, slot, :].copy_(self.history[:, slot - 1, :])
        self.history[:, 0, :].copy_(actions)
        if self._has_uninitialized:
            uninit_mask = (~self.initialized).unsqueeze(1).unsqueeze(2)
            if init_value is not None:
                # Backfill past delay slots (1..max_delay) with real initial state q_init (no step-0 teleport shock!)
                if self.max_delay > 0:
                    self.history[:, 1:, :] = torch.where(
                        uninit_mask, init_value.unsqueeze(1), self.history[:, 1:, :]
                    )
            else:
                self.history = torch.where(uninit_mask, actions.unsqueeze(1), self.history)
            self.initialized.fill_(True)
            self._has_uninitialized = False
        if step_jitter_override is not None:
            eff_delay = step_jitter_override.clamp(self.min_delay, self.max_delay)
        elif self.jitter_prob > 0.0:
            spike = (torch.rand(self.num_envs, device=self.device) < self.jitter_prob).to(torch.long)
            eff_delay = (self.delay_steps + spike).clamp(self.min_delay, self.max_delay)
        else:
            eff_delay = self.delay_steps
        return self.history[self._env_idx, eff_delay], eff_delay


def compute_clip_excess_raw(
    raw_actions: torch.Tensor,
    processed_actions: torch.Tensor,
    scale: float | torch.Tensor,
    offset: float | torch.Tensor,
) -> torch.Tensor:
    """Measure raw-action overshoot past action-term clip bounds (exact 0.0 when unsaturated)."""
    unclipped = raw_actions * scale + offset
    scale_t = torch.as_tensor(scale, device=unclipped.device, dtype=unclipped.dtype).abs().clamp_min(1.0e-6)
    return (unclipped - processed_actions).abs() / scale_t


def compute_target_rate_rad_s(
    curr_target: torch.Tensor,
    prev_target: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """Per-joint command slew rate |q_des(t) - q_des(t-1)| / dt in rad/s."""
    return (curr_target - prev_target).abs() / max(float(dt), 1.0e-6)


def apply_target_rate_limit(
    curr_target: torch.Tensor,
    prev_target: torch.Tensor,
    max_rate_rad_s: float | None,
    dt: float,
) -> torch.Tensor:
    """Clamp per-step leg target slew exactly like BrainStem decode_action_exact (rl=12 rad/s)."""
    if max_rate_rad_s is None or max_rate_rad_s <= 0.0:
        return curr_target
    max_delta = float(max_rate_rad_s) * max(float(dt), 1.0e-6)
    return prev_target + (curr_target - prev_target).clamp(-max_delta, max_delta)


try:
    from isaaclab.envs import mdp as lab_mdp
    from isaaclab.utils import configclass
except ModuleNotFoundError:  # pragma: no cover - local CPU tests without Isaac Lab
    lab_mdp = None
    configclass = None


if lab_mdp is not None and configclass is not None:

    class DelayedJointPositionAction(lab_mdp.JointPositionAction):
        """JointPositionAction with per-episode latency and per-step +1 frame bus jitter."""

        cfg: DelayedJointPositionActionCfg

        def __init__(self, cfg: DelayedJointPositionActionCfg, env):
            super().__init__(cfg, env)
            self._delay_buf = ActionDelayBuffer(
                num_envs=self.num_envs,
                action_dim=self.action_dim,
                min_delay=cfg.min_delay,
                max_delay=cfg.max_delay,
                device=self.device,
                dtype=self._processed_actions.dtype,
                jitter_prob=cfg.jitter_prob,
            )
            self._delayed_actions = self._processed_actions.clone()
            self._clip_excess_raw = torch.zeros_like(self._raw_actions)
            self._prev_processed_actions = torch.zeros_like(self._processed_actions)
            self._prev_rate_limited_actions = torch.zeros_like(self._processed_actions)
            self._target_rate_initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self._has_uninit_rate = True
            self._target_step_delta = torch.zeros_like(self._processed_actions)
            self._max_target_rate_rad_s = cfg.max_target_rate_rad_s
            self._scale_abs_clamped = (
                torch.as_tensor(self._scale, device=self.device, dtype=self._processed_actions.dtype)
                .abs()
                .clamp_min(1.0e-6)
            )
            env._handstand_action_delay_steps = self._delay_buf.delay_steps
            env._handstand_step_eff_delay = self._delay_buf.delay_steps.clone()

        @property
        def clip_excess_raw(self) -> torch.Tensor:
            return self._clip_excess_raw

        @property
        def target_step_delta(self) -> torch.Tensor:
            return self._target_step_delta

        def reset(self, env_ids: Sequence[int] | None = None) -> None:
            super().reset(env_ids)
            self._delay_buf.reset(env_ids)
            if env_ids is None:
                self._clip_excess_raw.zero_()
                self._target_step_delta.zero_()
                self._target_rate_initialized.fill_(False)
            else:
                self._clip_excess_raw[env_ids] = 0.0
                self._target_step_delta[env_ids] = 0.0
                self._target_rate_initialized[env_ids] = False
            self._has_uninit_rate = True
            self._env._handstand_action_delay_steps = self._delay_buf.delay_steps

        def process_actions(self, actions: torch.Tensor):
            super().process_actions(actions)
            curr = self._processed_actions
            q_init_fill = None
            if self._has_uninit_rate:
                # Initialize step-0 rate limiter & delay history from robot's REAL current joint position q_init
                # (matches BrainStem & MuJoCo; fixes step-0 teleport-kick Sim2Real bypass!).
                q_seed = curr
                asset_data = getattr(self._asset, "data", None)
                jp_raw = getattr(asset_data, "joint_pos", None) if asset_data is not None else None
                if jp_raw is not None:
                    jp = jp_raw.torch if hasattr(jp_raw, "torch") else jp_raw
                    q_seed = jp[:, self._joint_ids].to(device=curr.device, dtype=curr.dtype)
                    if getattr(self, "_clip", None) is not None:
                        q_seed = torch.clamp(q_seed, min=self._clip[:, :, 0], max=self._clip[:, :, 1])
                q_init_fill = q_seed
                uninit = (~self._target_rate_initialized).unsqueeze(-1)
                self._prev_processed_actions = torch.where(uninit, curr, self._prev_processed_actions)
                self._prev_rate_limited_actions = torch.where(uninit, q_seed, self._prev_rate_limited_actions)
                self._target_rate_initialized.fill_(True)
                self._has_uninit_rate = False
            self._target_step_delta = (curr - self._prev_processed_actions).abs()
            self._prev_processed_actions.copy_(curr)
            self._clip_excess_raw = ((self._raw_actions * self._scale + self._offset) - curr).abs() / self._scale_abs_clamped
            dt = float(getattr(self._env, "step_dt", 0.02))
            rate_limited = apply_target_rate_limit(
                curr, self._prev_rate_limited_actions, self._max_target_rate_rad_s, dt
            )
            self._prev_rate_limited_actions.copy_(rate_limited)
            self._delayed_actions, eff_delay = self._delay_buf.push_and_select(rate_limited, init_value=q_init_fill)
            self._env._handstand_step_eff_delay = eff_delay

        def apply_actions(self):
            self._asset.set_joint_position_target_index(target=self._delayed_actions, joint_ids=self._joint_ids)

    @configclass
    class DelayedJointPositionActionCfg(lab_mdp.JointPositionActionCfg):
        class_type: type = DelayedJointPositionAction
        min_delay: int = 0
        max_delay: int = 0
        jitter_prob: float = 0.0
        max_target_rate_rad_s: float | None = None

    class DelayedJointVelocityAction(lab_mdp.JointVelocityAction):
        """JointVelocityAction sharing per-episode latency and per-step jitter with legs."""

        cfg: DelayedJointVelocityActionCfg

        def __init__(self, cfg: DelayedJointVelocityActionCfg, env):
            super().__init__(cfg, env)
            self._delay_buf = ActionDelayBuffer(
                num_envs=self.num_envs,
                action_dim=self.action_dim,
                min_delay=cfg.min_delay,
                max_delay=cfg.max_delay,
                device=self.device,
                dtype=self._processed_actions.dtype,
                jitter_prob=cfg.jitter_prob,
            )
            shared = getattr(env, "_handstand_action_delay_steps", None)
            if shared is not None:
                self._delay_buf.reset(None, shared_delay_steps=shared)
            self._delayed_actions = self._processed_actions.clone()
            self._clip_excess_raw = torch.zeros_like(self._raw_actions)
            self._passive_zero_prob = float(getattr(cfg, "passive_zero_prob", 0.0))
            self._passive_zero_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            if self._passive_zero_prob > 0.0:
                self._passive_zero_mask.copy_(torch.rand(self.num_envs, device=self.device) < self._passive_zero_prob)
            self._scale_abs_clamped = (
                torch.as_tensor(self._scale, device=self.device, dtype=self._processed_actions.dtype)
                .abs()
                .clamp_min(1.0e-6)
            )

        @property
        def clip_excess_raw(self) -> torch.Tensor:
            return self._clip_excess_raw

        def reset(self, env_ids: Sequence[int] | None = None) -> None:
            super().reset(env_ids)
            shared = getattr(self._env, "_handstand_action_delay_steps", None)
            self._delay_buf.reset(env_ids, shared_delay_steps=shared)
            if env_ids is None:
                self._clip_excess_raw.zero_()
                if self._passive_zero_prob > 0.0:
                    self._passive_zero_mask.copy_(torch.rand(self.num_envs, device=self.device) < self._passive_zero_prob)
                else:
                    self._passive_zero_mask.fill_(False)
            else:
                self._clip_excess_raw[env_ids] = 0.0
                if self._passive_zero_prob > 0.0:
                    n_ids = len(env_ids) if not isinstance(env_ids, slice) else self._passive_zero_mask[env_ids].shape[0]
                    self._passive_zero_mask[env_ids] = torch.rand(n_ids, device=self.device) < self._passive_zero_prob
                else:
                    self._passive_zero_mask[env_ids] = False

        def process_actions(self, actions: torch.Tensor):
            super().process_actions(actions)
            self._clip_excess_raw = (
                ((self._raw_actions * self._scale + self._offset) - self._processed_actions).abs()
                / self._scale_abs_clamped
            )
            eff_override = getattr(self._env, "_handstand_step_eff_delay", None)
            self._delayed_actions, _ = self._delay_buf.push_and_select(
                self._processed_actions, step_jitter_override=eff_override
            )
            if self._passive_zero_prob > 0.0:
                self._delayed_actions = torch.where(
                    self._passive_zero_mask.unsqueeze(-1),
                    torch.zeros_like(self._delayed_actions),
                    self._delayed_actions,
                )

        def apply_actions(self):
            self._asset.set_joint_velocity_target_index(target=self._delayed_actions, joint_ids=self._joint_ids)

    @configclass
    class DelayedJointVelocityActionCfg(lab_mdp.JointVelocityActionCfg):
        class_type: type = DelayedJointVelocityAction
        min_delay: int = 0
        max_delay: int = 0
        jitter_prob: float = 0.0
        passive_zero_prob: float = 0.0
