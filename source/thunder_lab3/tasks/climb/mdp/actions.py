"""Delayed Sim2Real joint position & velocity actions with zero-sync ring buffers."""
from __future__ import annotations

from collections.abc import Sequence
import os

import torch
from isaaclab.envs.mdp import actions as lab_actions
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg, JointVelocityActionCfg
from isaaclab.utils import configclass

from thunder_lab3.assets.contract import validate_urdf
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, LEG_JOINTS
from thunder_lab3.tasks.thunder.scene_cfg import ActionsCfg


class _ActionDelayMixin:
    """Per-episode randomized control-step delay over processed targets (raw_actions stay un-delayed)."""

    def _init_delay_buffer(self) -> None:
        min_d = int(getattr(self.cfg, "min_delay_steps", 0))
        max_d = int(getattr(self.cfg, "max_delay_steps", 0))
        if min_d < 0 or max_d < min_d:
            raise ValueError(f"Expected 0 <= min_delay_steps <= max_delay_steps, got {(min_d, max_d)}.")
        self._min_delay = min_d
        self._max_delay = max_d
        self._buf_len = max_d + 1
        self._write_ptr = 0
        self._term_age = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._env_ar = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        if max_d > 0:
            self._delay_hist = torch.zeros(
                self._buf_len, self.num_envs, self.action_dim, dtype=torch.float32, device=self.device
            )
            self._ensure_shared_delay_steps()
        else:
            self._delay_hist = None

    def _ensure_shared_delay_steps(self) -> torch.Tensor:
        steps = getattr(self._env, "_thunder_climb_action_delay_steps", None)
        if steps is None or steps.shape != (self.num_envs,) or steps.device != torch.device(self.device):
            with torch.inference_mode(False):
                if self._min_delay == self._max_delay:
                    steps = torch.full((self.num_envs,), self._min_delay, dtype=torch.long, device=self.device)
                else:
                    steps = torch.randint(
                        self._min_delay, self._max_delay + 1, (self.num_envs,), dtype=torch.long, device=self.device
                    )
            self._env._thunder_climb_action_delay_steps = steps
            self._env._thunder_climb_action_delay_token = None
            self._env._thunder_climb_action_delay_reset_seen = set()
        return steps

    def _apply_delay_reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None) -> None:
        if self._max_delay <= 0:
            return
        ids = slice(None) if env_ids is None else env_ids
        self._term_age[ids] = 0
        # Avoid .tolist() on GPU tensors to prevent host syncs; ActionManager passes the same env_ids object across terms.
        id_key = None if isinstance(ids, slice) else id(env_ids)
        token = (getattr(self._env, "common_step_counter", None), id_key)
        seen = getattr(self._env, "_thunder_climb_action_delay_reset_seen", None)
        if seen is None:
            seen = set()
            self._env._thunder_climb_action_delay_reset_seen = seen
        if getattr(self._env, "_thunder_climb_action_delay_token", None) != token or self in seen:
            steps = self._ensure_shared_delay_steps()
            count = self.num_envs if isinstance(ids, slice) else len(ids)
            if count > 0:
                if self._min_delay == self._max_delay:
                    steps[ids] = self._min_delay
                else:
                    steps[ids] = torch.randint(
                        self._min_delay, self._max_delay + 1, (count,), dtype=torch.long, device=self.device
                    )
            self._env._thunder_climb_action_delay_token = token
            self._env._thunder_climb_action_delay_reset_seen = {self}
        else:
            seen.add(self)

    def _apply_delay_process(self) -> None:
        if self._max_delay <= 0 or self._delay_hist is None:
            return
        steps = self._ensure_shared_delay_steps()
        self._write_ptr = (self._write_ptr + 1) % self._buf_len
        self._delay_hist[self._write_ptr].copy_(self._processed_actions)
        eff_delay = torch.minimum(steps, self._term_age)
        read_ptr = (self._write_ptr - eff_delay) % self._buf_len
        self._processed_actions = self._delay_hist[read_ptr, self._env_ar]
        self._term_age.add_(1).clamp_(max=self._max_delay)


class DelayedJointPositionAction(_ActionDelayMixin, lab_actions.JointPositionAction):
    """JointPositionAction with Sim2Real integer control-step communication delay."""

    def __init__(self, cfg: DelayedJointPositionActionCfg, env) -> None:
        super().__init__(cfg, env)
        self._init_delay_buffer()

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        self._apply_delay_process()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        self._apply_delay_reset(env_ids)


class DelayedJointVelocityAction(_ActionDelayMixin, lab_actions.JointVelocityAction):
    """JointVelocityAction with Sim2Real integer control-step communication delay."""

    def __init__(self, cfg: DelayedJointVelocityActionCfg, env) -> None:
        super().__init__(cfg, env)
        self._init_delay_buffer()

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        self._apply_delay_process()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        self._apply_delay_reset(env_ids)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    min_delay_steps: int = 0
    max_delay_steps: int = 2


@configclass
class DelayedJointVelocityActionCfg(JointVelocityActionCfg):
    class_type: type = DelayedJointVelocityAction
    min_delay_steps: int = 0
    max_delay_steps: int = 2


def climb_actions_cfg(min_delay_steps: int = 0, max_delay_steps: int = 2) -> ActionsCfg:
    """Build Thunder climb actions bounded by URDF limits with synchronized leg/wheel control delay."""
    asset = validate_urdf(os.environ["NEWPOSE_URDF"])
    actions = ActionsCfg()
    actions.joint_pos = DelayedJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(LEG_JOINTS),
        preserve_order=True,
        scale={".*_hip_joint": 0.125, "^(?!.*_hip_joint).*": 0.25},
        use_default_offset=True,
        clip=asset["joint_position_limits"],
        min_delay_steps=int(min_delay_steps),
        max_delay_steps=int(max_delay_steps),
    )
    actions.joint_vel = DelayedJointVelocityActionCfg(
        asset_name="robot",
        joint_names=list(JOINTS[12:]),
        preserve_order=True,
        scale=5.0,
        use_default_offset=True,
        clip={name: (-limit, limit) for name, limit in asset["wheel_velocity_limits"].items()},
        min_delay_steps=int(min_delay_steps),
        max_delay_steps=int(max_delay_steps),
    )
    return actions


__all__ = [
    "DelayedJointPositionAction",
    "DelayedJointPositionActionCfg",
    "DelayedJointVelocityAction",
    "DelayedJointVelocityActionCfg",
    "climb_actions_cfg",
]
