"""Differentiable world model environment for motion tracking.

Replaces the physics simulator with a learned ``Dynamics`` + ``StateRepresentation``
while a reference motion clip supplies per-frame goals. The env holds state only
after ``reset()``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_mul
from tensordict import TensorDict

from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td
from supermimic.utils.helpers import rotation_error_magnitude

if TYPE_CHECKING:
  from mjlab.rl import RslRlVecEnvWrapper

  from supermimic.models import Dynamics
  from supermimic.replay_buffer import ReplayBuffer
  from supermimic.representations import StateRepresentation


def _quat_lpf_step(
  prev_q: torch.Tensor, target_q: torch.Tensor, alpha: torch.Tensor
) -> torch.Tensor:
  """One sign-aligned spherical-blend LPF step on wxyz quaternions (compile-safe)."""
  dot = (prev_q * target_q).sum(dim=-1, keepdim=True)
  aligned = torch.where(dot < 0.0, -target_q, target_q)
  blended = (1.0 - alpha) * prev_q + alpha * aligned
  return blended / torch.norm(blended, dim=-1, keepdim=True).clamp(min=1e-8)


def _proj_gravity_from_quat(q: torch.Tensor) -> torch.Tensor:
  """Rotate world [0, 0, -1] into body frame via inverse wxyz quaternion."""
  w, x, y, z = q.unbind(dim=-1)
  return torch.stack(
    [
      2.0 * (w * y - x * z),
      -2.0 * (w * x + y * z),
      2.0 * (x * x + y * y) - 1.0,
    ],
    dim=-1,
  )


def _back_integrate_quat(
  quat_wxyz: torch.Tensor, ang_vel_w: torch.Tensor, tau_s: torch.Tensor
) -> torch.Tensor:
  """Synthesize steady-state LPF-lagged quaternion q(t - tau_s) from world omega."""
  dtheta = -ang_vel_w * tau_s
  angle = torch.sqrt((dtheta * dtheta).sum(dim=-1, keepdim=True) + 1e-12)
  clamped = torch.clamp(angle, max=0.95)
  axis = dtheta / angle
  half = 0.5 * clamped
  dq = torch.cat([torch.cos(half), torch.sin(half) * axis], dim=-1)
  q_back = quat_mul(dq, quat_wxyz)
  return q_back / torch.norm(q_back, dim=-1, keepdim=True).clamp(min=1e-8)


def _jitter_quat_pitch(
  q: torch.Tensor, max_rad: float | torch.Tensor
) -> torch.Tensor:
  """Apply i.i.d. body-Y pitch offset in [-max_rad, +max_rad] (compile-safe)."""
  ang = (
    torch.rand(q.shape[:-1] + (1,), device=q.device, dtype=q.dtype) * 2.0 - 1.0
  ) * max_rad
  half = 0.5 * ang
  zeros = torch.zeros_like(half)
  dq = torch.cat([torch.cos(half), zeros, torch.sin(half), zeros], dim=-1)
  out = quat_mul(q, dq)
  return out / torch.norm(out, dim=-1, keepdim=True).clamp(min=1e-8)


class WorldModelEnv:
  """Differentiable world model env for motion tracking.

  Observations hold the sensor ``history`` (B, history_length, sensor_dim), the
  privileged ``critic`` input and one ``goal_<name>`` per task. ``task_specs[0]``
  is the motion task, whose goal is the actor half of the motion target.
  """

  def __init__(
    self,
    dynamics: Dynamics,
    representation: StateRepresentation,
    env: RslRlVecEnvWrapper,
    task_specs: list[TaskSpec],
    history_length: int,
    termination_softness: float,
    full_3d_ori_term: bool = False,
    imu_quat_lpf_max_tau_s: float = 0.0,
    imu_goal_ori_pitch_jitter_rad: float = 0.0,
  ) -> None:
    assert task_specs[0].name == "motion", "task_specs[0] must be the motion task"
    self.dynamics = dynamics
    self.representation = representation
    self.task_specs = task_specs
    self.history_length = history_length
    self._full_3d_ori_term = full_3d_ori_term
    self._imu_quat_lpf_max_tau_s = float(imu_quat_lpf_max_tau_s)
    self._imu_goal_ori_pitch_jitter_rad = float(imu_goal_ori_pitch_jitter_rad)

    # Analytic per-step reward ceiling: positive tracking-reward weights, dt-scaled.
    rc = representation.reward_cfg
    extra_w = max(0.0, rc.global_root_ori_weight - 0.5) + max(0.0, rc.root_ang_vel_weight)
    self.max_step_reward = env.unwrapped.step_dt * (
      sum(term.weight for term in env.cfg.rewards.values() if term.weight > 0.0) + extra_w
    )

    # Reference-motion buffers.
    motion_cmd = env.unwrapped.command_manager.get_term("motion")
    self.motion = motion_cmd.motion
    self._anchor_index = motion_cmd.motion_anchor_body_index

    if termination_softness <= 0.0:
      raise ValueError(
        f"termination_softness must be positive, got {termination_softness}"
      )
    terms = env.cfg.terminations
    self._termination_softness = termination_softness
    self._anchor_pos_threshold = terms["anchor_pos"].params["threshold"]
    self._anchor_ori_threshold = terms["anchor_ori"].params["threshold"]

  def reset(self, batch: TensorDict) -> TensorDict:
    """Reset state, goals and sensor history to ``batch``."""
    full_states = batch["state"]
    self.aux_state = self.representation.extract_aux_state(full_states).detach()
    self.rep_state = self.representation.represent(full_states).detach()
    self.joint_state = self.representation.joint_state(self.rep_state)
    # Raw policy outputs (pre-scale/offset). Dynamics handles the transform;
    # the reward path consumes these directly.
    self.last_actions = batch["prev_action"].detach()
    self.sim_ctx = batch["sim_ctx"]
    self.motion_times = batch["motion_time"]
    if self._imu_quat_lpf_max_tau_s > 0.0:
      self._imu_quat = batch["imu_quat"].detach()
      self._imu_alpha = batch["imu_alpha"].detach()
    self._update_goal()
    if self.history_length > 1:
      self._past_sensors = self._warmstart_past_sensors(batch)
    self._latest_sensor = self._synth_sensor()
    return self.get_observations()

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
    """Advance one step. Termination and reward score the post-step state against
    the pre-step reference frame, as the simulator does before advancing the clip."""
    prev_joint_state = self.joint_state
    prev_base_vz = self.representation.base_lin_vel_z(self.aux_state, self.rep_state)
    self.aux_state, self.rep_state = self.dynamics(
      self.rep_state, actions, self.aux_state, self.sim_ctx
    )
    if self._imu_quat_lpf_max_tau_s > 0.0:
      self._imu_quat = _quat_lpf_step(
        self._imu_quat, self.aux_state[..., 3:7], self._imu_alpha
      )
    self.joint_state = self.representation.joint_state(self.rep_state)
    term_prob = self._compute_term_prob(self.aux_state, *self._ref_body_state[:2])
    rewards = self.representation.compute_wm_reward_from_reference(
      self.rep_state,
      self.aux_state,
      self.joint_state,
      actions,
      self.last_actions,
      *self._ref_body_state,
      prev_joint_state=prev_joint_state,
      prev_base_vz=prev_base_vz,
    )
    self.last_actions = actions

    self._compute_commands()

    if self.history_length > 1:
      self._past_sensors = torch.cat(
        [self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1
      )
    self._latest_sensor = self._synth_sensor()

    return self.get_observations(), rewards, term_prob

  def _synth_sensor(self) -> torch.Tensor:
    """Synthesize the actor's sensor from the current WM state."""
    if self._imu_quat_lpf_max_tau_s > 0.0:
      obs = self.representation.compute_actor_sensor(
        self.rep_state,
        self.sim_ctx,
        aux_state=self.aux_state,
        joint_state=self.joint_state,
        last_action=self.last_actions,
        noisy=False,
      )
      obs = torch.cat(
        [_proj_gravity_from_quat(self._imu_quat), obs[..., 3:]], dim=-1
      )
      return self.representation.add_proprio_noise(obs)
    return self.representation.compute_actor_sensor(
      self.rep_state,
      self.sim_ctx,
      aux_state=self.aux_state,
      joint_state=self.joint_state,
      last_action=self.last_actions,
      noisy=True,
    )

  def get_observations(self) -> TensorDict:
    history = self._latest_sensor.unsqueeze(1)
    if self.history_length > 1:
      history = torch.cat([self._past_sensors, history], dim=1)
    critic = torch.cat([self.rep_state, self._wm_goal_obs, self.sim_ctx], dim=-1)
    return build_actor_obs_td(self._task_goal_obs, history, critic)

  def _compute_term_prob(
    self,
    aux_state: torch.Tensor,
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
  ) -> torch.Tensor:
    """Soft termination from the real threshold rules."""
    anchor_pos_w = ref_body_pos_w[:, self._anchor_index]
    anchor_quat_w = ref_body_quat_w[:, self._anchor_index]
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    height_error = (anchor_pos_w[..., 2] - root_pos[..., 2]).abs()
    if self._full_3d_ori_term:
      ori_error = rotation_error_magnitude(
        matrix_from_quat(root_quat), matrix_from_quat(anchor_quat_w)
      )
    else:
      # Gravity's z in a body frame is 2(x^2 + y^2) - 1 for a unit quaternion.
      ref_gravity_z = 2 * (anchor_quat_w[..., 1:3] ** 2).sum(-1) - 1.0
      root_gravity_z = 2 * (root_quat[..., 1:3] ** 2).sum(-1) - 1.0
      ori_error = (ref_gravity_z - root_gravity_z).abs()
    normalized_error = torch.maximum(
      height_error / self._anchor_pos_threshold,
      ori_error / self._anchor_ori_threshold,
    )
    return torch.sigmoid((normalized_error - 1.0) / self._termination_softness)

  def _compute_commands(self) -> None:
    """Advance the reference clip one frame (clamped at clip ends) and refresh."""
    next_motion_times = self.motion_times + 1
    # Membership in the sorted clip ends; torch.isin syncs the host on long lists.
    ends = self.motion.motion_ends
    pos = torch.searchsorted(ends, next_motion_times).clamp(max=ends.numel() - 1)
    at_end = ends[pos] == next_motion_times
    self.motion_times = torch.where(at_end, self.motion_times, next_motion_times)
    self._update_goal()

  def _update_goal(self) -> None:
    """Compute the reference body state at ``motion_times`` and rebuild goals."""
    self._ref_body_state = self.motion.body_state(self.motion_times)
    self._wm_goal_obs, full_actor_goal = self.representation.compute_wm_goal(
      self.motion, self.motion_times, self.aux_state
    )
    if self._imu_quat_lpf_max_tau_s > 0.0:
      goal_q = self._imu_quat
      if self._imu_goal_ori_pitch_jitter_rad > 0.0:
        goal_q = _jitter_quat_pitch(
          goal_q, self._imu_goal_ori_pitch_jitter_rad * (1.0 - self._imu_alpha)
        )
      imu_aux = torch.cat([self.aux_state[..., :3], goal_q], dim=-1)
      _, actor_goal = self.representation.compute_wm_goal(
        self.motion, self.motion_times, imu_aux
      )
      self._task_goal_obs = {"motion": actor_goal}
      for ts in self.task_specs[1:]:
        self._task_goal_obs[ts.name] = ts.extract_training_goal(
          self.motion, self.motion_times, imu_aux
        )
    else:
      self._task_goal_obs = {"motion": full_actor_goal}
      for ts in self.task_specs[1:]:
        self._task_goal_obs[ts.name] = ts.extract_training_goal(
          self.motion, self.motion_times, self.aux_state
        )

  def _warmstart_past_sensors(self, batch: TensorDict) -> torch.Tensor:
    """Noise the sampled predecessor window; clamp-padded slots (before the
    episode start) share the oldest real frame's single noise realization, the
    way the real-sim ring's reset padding does."""
    noisy = self.representation.add_proprio_noise(batch["sensor_window"][:, :-1])
    pad = batch["pad_mask"][:, :-1]  # padding is a leading run (sample_causal)
    first_real = (~pad).int().argmax(dim=1)
    shared = noisy[torch.arange(len(noisy), device=noisy.device), first_real]
    return torch.where(pad.unsqueeze(-1), shared.unsqueeze(1), noisy)


def sample_start(
  buffer: ReplayBuffer, history_length: int, batch_size: int
) -> TensorDict:
  """Start states for :meth:`WorldModelEnv.reset`. With history_length > 1 each carries
  ``sensor_window``, the H frames ending at it, and ``pad_mask``, their padded slots."""
  if history_length == 1:
    return buffer.sample(1, batch_size).squeeze(1)
  window, padded = buffer.sample_causal(history_length, batch_size)
  return window[:, -1].set("sensor_window", window["actor_obs"]).set("pad_mask", padded)
