"""Gaussian-kernel tracking reward on world-frame bodies.

Mirrors ``mjlab.tasks.tracking.tracking_env_cfg.rewards``: each tracking term is
``weight * exp(-err_sq / std**2)``, plus the action-rate and joint-limit penalties;
body targets are re-anchored to the predicted root xy + yaw, matching
``MotionCommand.update_relative_body_poses`` and ``to_robot_heading``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv, quat_mul, yaw_quat

from supermimic.utils.helpers import rotation_error_magnitude, small_matmul


@dataclass
class TrackingRewardCfg:
  action_rate_weight: float = 0.1
  joint_limit_weight: float = 2.0
  leg_vel_soft_limit: float = 14.5
  leg_vel_excess_weight: float = 0.0
  leg_vel_l2_weight: float = 0.0
  leg_vel_hard_limit: float = 14.0
  leg_vel_hard_weight: float = 0.0
  leg_torque_soft_limit: float = 90.0
  leg_torque_excess_scale: float = 30.0
  leg_torque_excess_weight: float = 0.0
  leg_torque_l2_weight: float = 0.0
  leg_torque_hard_limit: float = 102.0
  leg_torque_hard_weight: float = 0.0
  leg_power_soft_limit: float = 800.0
  leg_power_excess_weight: float = 0.0
  leg_power_l2_weight: float = 0.0
  leg_power_hard_limit: float = 950.0
  leg_power_hard_weight: float = 0.0
  total_power_hard_limit: float = 2800.0
  total_power_hard_weight: float = 0.0
  wheel_torque_soft_limit: float = 10.5
  wheel_torque_excess_scale: float = 5.0
  wheel_torque_excess_weight: float = 0.0
  wheel_torque_l2_weight: float = 0.0
  wheel_torque_hard_limit: float = 12.5
  wheel_torque_hard_weight: float = 0.0
  min_knee_z: float = 0.145
  min_base_z: float = 0.24
  clearance_weight: float = 0.0
  chassis_clearance_weight: float = 0.0
  leg_dv_soft_limit: float = 3.5
  leg_dv_excess_weight: float = 0.0
  leg_dv_l2_weight: float = 0.0
  touchdown_vel_threshold: float = 0.5
  touchdown_vel_weight: float = 0.0
  landing_grf_soft_bw: float = 3.2
  landing_grf_excess_weight: float = 0.0
  off_plane_soft_deg: float = 24.0
  off_plane_weight: float = 0.0
  hold_torque_soft_limit: float = 14.0
  hold_torque_weight: float = 0.0
  self_col_weight: float = 0.0
  min_wheel_sep: float = 0.218
  min_limb_sep: float = 0.152
  min_shin_wheel_sep: float = 0.132
  min_knee_sep: float = 0.142
  min_knee_shin_sep: float = 0.118
  min_rc_ff_sep: float = 0.0
  wheel_vel_soft_limit: float = 16.0
  wheel_vel_excess_weight: float = 0.0
  wheel_landing_vel_soft_limit: float = 8.5
  wheel_landing_vel_weight: float = 0.0
  lr_sym_soft_rad: float = 0.08
  lr_sym_weight: float = 0.0
  hip_abs_soft_rad: float = 0.20
  hip_abs_weight: float = 0.0
  net_regen_soft_limit: float = 80.0
  net_regen_excess_scale: float = 400.0
  net_regen_excess_weight: float = 0.0
  net_regen_hard_limit: float = 400.0
  net_regen_hard_scale: float = 600.0
  net_regen_hard_weight: float = 0.0
  net_regen_l2_weight: float = 0.0
  joint_regen_hard_limit: float = 450.0
  joint_regen_hard_weight: float = 0.0
  sum_regen_soft_limit: float = 160.0
  sum_regen_excess_scale: float = 500.0
  sum_regen_excess_weight: float = 0.0
  sum_regen_hard_limit: float = 650.0
  sum_regen_hard_weight: float = 0.0
  air_net_regen_limit: float = 550.0
  air_net_regen_scale: float = 450.0
  air_net_regen_weight: float = 0.0
  landing_leg_power_hard_limit: float = 460.0
  landing_leg_power_hard_weight: float = 0.0
  landing_total_power_hard_limit: float = 1550.0
  landing_total_power_hard_weight: float = 0.0
  leg_abs_q_soft_limit: float = 2.68
  leg_abs_q_weight: float = 0.0
  max_base_z_soft_limit: float = 0.78
  max_base_z_weight: float = 0.0
  landing_min_wheel_sep: float = 0.305
  landing_wheel_sep_weight: float = 0.0
  global_root_ori_weight: float = 0.5
  root_ang_vel_weight: float = 0.0
  root_ang_vel_std: float = 1.2


def _reanchor_targets(
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  aux_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Re-anchor target bodies to the predicted root xy + yaw in ``aux_state``.

  The frame keeps the target root's z and roll/pitch; velocities only rotate.
  """
  delta_pos = torch.cat([aux_state[..., :2], target_pos[..., 0, 2:3]], dim=-1)
  delta_mat = matrix_from_quat(
    yaw_quat(quat_mul(aux_state[..., 3:7], quat_inv(target_quat[..., 0, :])))
  ).unsqueeze(-3)

  def rotate(vec: torch.Tensor) -> torch.Tensor:
    return small_matmul(delta_mat, vec.unsqueeze(-1))[..., 0]

  tgt_pos = delta_pos.unsqueeze(-2) + rotate(target_pos - target_pos[..., 0:1, :])
  tgt_mat = small_matmul(delta_mat, matrix_from_quat(target_quat))
  return tgt_pos, tgt_mat, rotate(target_lin_vel), rotate(target_ang_vel)


def _estimate_joint_tau_peak(
  joint_pos: torch.Tensor,
  joint_vel: torch.Tensor,
  prev_joint_state: torch.Tensor | None,
  q_des: torch.Tensor,
  joint_kp: torch.Tensor,
  joint_kd: torch.Tensor,
  mask: torch.Tensor,
  dt: float = 0.02,
) -> torch.Tensor:
  """Compile-safe peak PD torque estimate across prev, next, and Hermite mid states."""
  tau_next = (joint_kp * (q_des - joint_pos) - joint_kd * joint_vel) * mask
  if prev_joint_state is not None:
    prev_q, prev_v = prev_joint_state.chunk(2, dim=-1)
    tau_prev = (joint_kp * (q_des - prev_q) - joint_kd * prev_v) * mask
    q_mid = 0.5 * (prev_q + joint_pos)
    v_mid = (1.5 * (joint_pos - prev_q) / dt - 0.25 * (prev_v + joint_vel)).clamp(-25.0, 25.0)
    tau_mid = (joint_kp * (q_des - q_mid) - joint_kd * v_mid) * mask
    return torch.maximum(torch.maximum(tau_prev.abs(), tau_next.abs()), tau_mid.abs())
  return tau_next.abs()


def _joint_torque_penalty(
  joint_pos: torch.Tensor,
  joint_vel: torch.Tensor,
  prev_joint_state: torch.Tensor | None,
  q_des: torch.Tensor,
  joint_kp: torch.Tensor,
  joint_kd: torch.Tensor,
  mask: torch.Tensor,
  soft_limit: float,
  excess_scale: float,
  excess_weight: float,
  l2_weight: float,
  dt: float = 0.02,
) -> torch.Tensor:
  """Compile-safe torque excess and L2 penalty for a static float joint mask."""
  tau_peak = _estimate_joint_tau_peak(
    joint_pos, joint_vel, prev_joint_state, q_des, joint_kp, joint_kd, mask, dt
  )
  tau_ex = ((tau_peak - soft_limit).clamp(min=0.0) / excess_scale) * mask
  return excess_weight * (tau_ex**2).sum(-1) + l2_weight * (tau_peak**2).sum(-1)


def tracking_reward(
  aux_state: torch.Tensor,
  pred_pos: torch.Tensor,
  pred_rot_mat: torch.Tensor,
  pred_lin_vel: torch.Tensor,
  pred_ang_vel: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  dt: float,
  *,
  cfg: TrackingRewardCfg | None = None,
  prev_joint_state: torch.Tensor | None = None,
  prev_base_vz: torch.Tensor | None = None,
  leg_mask: torch.Tensor | None = None,
  action_scale: torch.Tensor | None = None,
  action_offset: torch.Tensor | None = None,
  joint_kp: torch.Tensor | None = None,
  joint_kd: torch.Tensor | None = None,
  calf_body_mask: torch.Tensor | None = None,
  foot_body_mask: torch.Tensor | None = None,
  thigh_body_mask: torch.Tensor | None = None,
  calf_body_ids: torch.Tensor | None = None,
  foot_body_ids: torch.Tensor | None = None,
  front_foot_ids: torch.Tensor | None = None,
  rear_foot_ids: torch.Tensor | None = None,
  front_calf_ids: torch.Tensor | None = None,
  rear_calf_ids: torch.Tensor | None = None,
  chassis_pts_local: torch.Tensor | None = None,
  chassis_pts_min_z: torch.Tensor | None = None,
  lr_left_leg_ids: torch.Tensor | None = None,
  lr_right_leg_ids: torch.Tensor | None = None,
  hip_mask: torch.Tensor | None = None,
) -> torch.Tensor:
  """Gaussian-kernel reward matching the motion-tracking env.

  ``pred_*`` are the predicted bodies in the world frame and ``aux_state`` the
  predicted root pose the targets are re-anchored to.
  """
  c = cfg or TrackingRewardCfg()
  tgt_pos, tgt_mat, tgt_lin_vel, tgt_ang_vel = _reanchor_targets(
    target_pos, target_quat, target_lin_vel, target_ang_vel, aux_state
  )

  terms: list[tuple[torch.Tensor, float, float]] = [
    (torch.sum((pred_pos[..., 0, :] - target_pos[..., 0, :]) ** 2, dim=-1), 0.5, 0.3),
    (
      rotation_error_magnitude(
        pred_rot_mat[..., 0, :, :], matrix_from_quat(target_quat[..., 0, :])
      )
      ** 2,
      c.global_root_ori_weight,
      0.4,
    ),
    (torch.sum((pred_pos - tgt_pos) ** 2, dim=-1).mean(-1), 1.0, 0.3),
    ((rotation_error_magnitude(pred_rot_mat, tgt_mat) ** 2).mean(-1), 1.0, 0.4),
    (torch.sum((pred_lin_vel - tgt_lin_vel) ** 2, dim=-1).mean(-1), 1.0, 1.0),
    (torch.sum((pred_ang_vel - tgt_ang_vel) ** 2, dim=-1).mean(-1), 1.0, 3.14),
  ]
  if c.root_ang_vel_weight > 0.0:
    terms.append((
      torch.sum((pred_ang_vel[..., 0, :] - target_ang_vel[..., 0, :]) ** 2, dim=-1),
      c.root_ang_vel_weight,
      c.root_ang_vel_std,
    ))
  reward = sum(w * torch.exp(-err / std**2) for err, w, std in terms)
  action_rate = torch.sum((action - last_action) ** 2, dim=-1)
  joint_pos, joint_vel = joint_state.chunk(2, dim=-1)
  if prev_joint_state is not None:
    _, prev_joint_vel = prev_joint_state.chunk(2, dim=-1)
    vel_peak = torch.maximum(prev_joint_vel.abs(), joint_vel.abs())
  else:
    vel_peak = joint_vel.abs()
  lo, hi = soft_joint_pos_limits.unbind(-1)
  joint_limit = ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1)
  pen = c.action_rate_weight * action_rate + c.joint_limit_weight * joint_limit

  if c.leg_abs_q_weight > 0.0 and leg_mask is not None:
    q_abs_ex = (joint_pos.abs() - c.leg_abs_q_soft_limit).clamp(min=0.0, max=0.8) * leg_mask
    pen = pen + c.leg_abs_q_weight * (q_abs_ex**2).sum(-1)

  if c.max_base_z_weight > 0.0:
    z_hi_ex = (pred_pos[..., 0, 2] - c.max_base_z_soft_limit).clamp(min=0.0, max=0.4)
    pen = pen + c.max_base_z_weight * (z_hi_ex**2)

  if leg_mask is not None and (
    c.leg_vel_excess_weight > 0.0 or c.leg_vel_l2_weight > 0.0 or c.leg_vel_hard_weight > 0.0
  ):
    vel_abs = vel_peak * leg_mask
    vel_excess = (vel_abs - c.leg_vel_soft_limit).clamp(min=0.0) * leg_mask
    pen = (
      pen
      + c.leg_vel_excess_weight * (vel_excess**2).sum(-1)
      + c.leg_vel_l2_weight * (vel_abs**2).sum(-1)
    )
    if c.leg_vel_hard_weight > 0.0:
      vel_wall = (vel_abs - c.leg_vel_hard_limit).clamp(min=0.0, max=8.0) * leg_mask
      pen = pen + c.leg_vel_hard_weight * (vel_wall**2).sum(-1)

  has_torque_terms = (
    c.leg_torque_excess_weight > 0.0
    or c.leg_torque_l2_weight > 0.0
    or c.leg_torque_hard_weight > 0.0
    or c.wheel_torque_excess_weight > 0.0
    or c.wheel_torque_l2_weight > 0.0
    or c.wheel_torque_hard_weight > 0.0
    or c.leg_power_excess_weight > 0.0
    or c.leg_power_l2_weight > 0.0
    or c.leg_power_hard_weight > 0.0
    or c.total_power_hard_weight > 0.0
    or c.hold_torque_weight > 0.0
    or c.net_regen_excess_weight > 0.0
    or c.net_regen_hard_weight > 0.0
    or c.net_regen_l2_weight > 0.0
    or c.sum_regen_excess_weight > 0.0
    or c.sum_regen_hard_weight > 0.0
    or c.air_net_regen_weight > 0.0
    or c.joint_regen_hard_weight > 0.0
    or c.landing_leg_power_hard_weight > 0.0
    or c.landing_total_power_hard_weight > 0.0
    or c.leg_abs_q_weight > 0.0
  )
  if (
    leg_mask is not None
    and joint_kp is not None
    and joint_kd is not None
    and action_scale is not None
    and action_offset is not None
    and has_torque_terms
  ):
    q_des = action * action_scale + action_offset
    if c.leg_torque_excess_weight > 0.0 or c.leg_torque_l2_weight > 0.0:
      pen = pen + _joint_torque_penalty(
        joint_pos,
        joint_vel,
        prev_joint_state,
        q_des,
        joint_kp,
        joint_kd,
        leg_mask,
        c.leg_torque_soft_limit,
        c.leg_torque_excess_scale,
        c.leg_torque_excess_weight,
        c.leg_torque_l2_weight,
        dt,
      )
    if c.wheel_torque_excess_weight > 0.0 or c.wheel_torque_l2_weight > 0.0:
      pen = pen + _joint_torque_penalty(
        joint_pos,
        joint_vel,
        prev_joint_state,
        q_des,
        joint_kp,
        joint_kd,
        1.0 - leg_mask,
        c.wheel_torque_soft_limit,
        c.wheel_torque_excess_scale,
        c.wheel_torque_excess_weight,
        c.wheel_torque_l2_weight,
        dt,
      )
    if c.wheel_torque_hard_weight > 0.0:
      wheel_mask = 1.0 - leg_mask
      tau_wheel_peak = _estimate_joint_tau_peak(
        joint_pos, joint_vel, prev_joint_state, q_des, joint_kp, joint_kd, wheel_mask, dt
      )
      w_wall = ((tau_wheel_peak - c.wheel_torque_hard_limit).clamp(min=0.0, max=8.0) / 2.5) * wheel_mask
      pen = pen + c.wheel_torque_hard_weight * (w_wall**2).sum(-1)
    if (
      c.leg_torque_hard_weight > 0.0
      or c.leg_power_excess_weight > 0.0
      or c.leg_power_l2_weight > 0.0
      or c.leg_power_hard_weight > 0.0
      or c.total_power_hard_weight > 0.0
      or c.landing_leg_power_hard_weight > 0.0
      or c.landing_total_power_hard_weight > 0.0
      or c.hold_torque_weight > 0.0
    ):
      tau_leg_peak = _estimate_joint_tau_peak(
        joint_pos, joint_vel, prev_joint_state, q_des, joint_kp, joint_kd, leg_mask, dt
      )
      if c.leg_torque_hard_weight > 0.0:
        tau_wall = ((tau_leg_peak - c.leg_torque_hard_limit).clamp(min=0.0, max=25.0) / 10.0) * leg_mask
        pen = pen + c.leg_torque_hard_weight * (tau_wall**2).sum(-1)
      if (
        c.leg_power_excess_weight > 0.0
        or c.leg_power_l2_weight > 0.0
        or c.leg_power_hard_weight > 0.0
        or c.total_power_hard_weight > 0.0
        or c.landing_leg_power_hard_weight > 0.0
        or c.landing_total_power_hard_weight > 0.0
      ):
        power_abs = (tau_leg_peak * vel_peak) * leg_mask
        power_ex = ((power_abs - c.leg_power_soft_limit).clamp(min=0.0) / 400.0) * leg_mask
        pen = (
          pen
          + c.leg_power_excess_weight * (power_ex**2).sum(-1)
          + c.leg_power_l2_weight * ((power_abs / 1000.0) ** 2).sum(-1)
        )
        if c.leg_power_hard_weight > 0.0:
          p_wall = ((power_abs - c.leg_power_hard_limit).clamp(min=0.0, max=1200.0) / 300.0) * leg_mask
          pen = pen + c.leg_power_hard_weight * (p_wall**2).sum(-1)
        if c.total_power_hard_weight > 0.0:
          tot_p_wall = (power_abs.sum(-1) - c.total_power_hard_limit).clamp(min=0.0, max=2500.0) / 600.0
          pen = pen + c.total_power_hard_weight * (tot_p_wall**2)
        if c.landing_leg_power_hard_weight > 0.0 or c.landing_total_power_hard_weight > 0.0:
          desc_gate = ((0.10 - pred_lin_vel[..., 0, 2]) / 0.25).clamp(0.0, 1.0)
          if c.landing_leg_power_hard_weight > 0.0:
            lp_wall = ((power_abs - c.landing_leg_power_hard_limit).clamp(min=0.0, max=1200.0) / 250.0) * leg_mask
            pen = pen + desc_gate * c.landing_leg_power_hard_weight * (lp_wall**2).sum(-1)
          if c.landing_total_power_hard_weight > 0.0:
            ltp_wall = (power_abs.sum(-1) - c.landing_total_power_hard_limit).clamp(min=0.0, max=2500.0) / 500.0
            pen = pen + desc_gate * c.landing_total_power_hard_weight * (ltp_wall**2)
      if c.hold_torque_weight > 0.0:
        static_gate = (
          (1.0 - (target_ang_vel[..., 0, :].norm(dim=-1) / 0.5).clamp(0.0, 1.0))
          * (1.0 - (target_lin_vel[..., 0, :].norm(dim=-1) / 0.2).clamp(0.0, 1.0))
        )
        tau_hold_ex = ((tau_leg_peak - c.hold_torque_soft_limit).clamp(min=0.0) / 10.0) * leg_mask
        pen = pen + c.hold_torque_weight * static_gate * (tau_hold_ex**2).sum(-1)
    if (
      c.net_regen_excess_weight > 0.0
      or c.net_regen_hard_weight > 0.0
      or c.net_regen_l2_weight > 0.0
      or c.sum_regen_excess_weight > 0.0
      or c.sum_regen_hard_weight > 0.0
      or c.air_net_regen_weight > 0.0
      or c.joint_regen_hard_weight > 0.0
    ):
      tau_lim = 120.0 * leg_mask + 17.0 * (1.0 - leg_mask)
      tau_next_raw = joint_kp * (q_des - joint_pos) - joint_kd * joint_vel
      tau_next_s = torch.maximum(torch.minimum(tau_next_raw, tau_lim), -tau_lim)
      p_next_s = tau_next_s * joint_vel
      net_regen = (-p_next_s.sum(dim=-1)).clamp(min=0.0)
      sum_regen = (-p_next_s).clamp(min=0.0).sum(dim=-1)
      if prev_joint_state is not None:
        prev_q, prev_v = prev_joint_state.chunk(2, dim=-1)
        tau_prev_raw = joint_kp * (q_des - prev_q) - joint_kd * prev_v
        tau_prev_s = torch.maximum(torch.minimum(tau_prev_raw, tau_lim), -tau_lim)
        p_prev_s = tau_prev_s * prev_v
        q_mid = 0.5 * (prev_q + joint_pos)
        v_mid = (1.5 * (joint_pos - prev_q) / dt - 0.25 * (prev_v + joint_vel)).clamp(-25.0, 25.0)
        tau_mid_raw = joint_kp * (q_des - q_mid) - joint_kd * v_mid
        tau_mid_s = torch.maximum(torch.minimum(tau_mid_raw, tau_lim), -tau_lim)
        p_mid_s = tau_mid_s * v_mid
        net_regen = torch.maximum(
          torch.maximum(net_regen, (-p_prev_s.sum(dim=-1)).clamp(min=0.0)),
          (-p_mid_s.sum(dim=-1)).clamp(min=0.0),
        )
        sum_regen = torch.maximum(
          torch.maximum(sum_regen, (-p_prev_s).clamp(min=0.0).sum(dim=-1)),
          (-p_mid_s).clamp(min=0.0).sum(dim=-1),
        )
      if c.net_regen_excess_weight > 0.0:
        nr_ex = (net_regen - c.net_regen_soft_limit).clamp(min=0.0, max=2500.0) / c.net_regen_excess_scale
        pen = pen + c.net_regen_excess_weight * (nr_ex + 0.5 * (nr_ex**2))
      if c.net_regen_hard_weight > 0.0:
        ground_gate = 1.0 - ((target_pos[..., 0, 2] - 0.495) / 0.025).clamp(0.0, 1.0)
        nr_wall = (net_regen - c.net_regen_hard_limit).clamp(min=0.0, max=900.0) / c.net_regen_hard_scale
        pen = pen + ground_gate * c.net_regen_hard_weight * (nr_wall**2)
      if c.net_regen_l2_weight > 0.0:
        pen = pen + c.net_regen_l2_weight * ((net_regen.clamp(max=3000.0) / 500.0) ** 2)
      if c.sum_regen_excess_weight > 0.0:
        sr_ex = (sum_regen - c.sum_regen_soft_limit).clamp(min=0.0, max=3000.0) / c.sum_regen_excess_scale
        pen = pen + c.sum_regen_excess_weight * (sr_ex + 0.5 * (sr_ex**2))
      if c.sum_regen_hard_weight > 0.0:
        sr_wall = (sum_regen - c.sum_regen_hard_limit).clamp(min=0.0, max=3000.0) / 700.0
        pen = pen + c.sum_regen_hard_weight * (sr_wall**2)
      if c.air_net_regen_weight > 0.0:
        air_gate = ((target_pos[..., 0, 2] - 0.52) / 0.06).clamp(0.0, 1.0)
        anr_ex = (
          (net_regen - c.air_net_regen_limit).clamp(min=0.0, max=900.0)
          / c.air_net_regen_scale
        )
        pen = pen + air_gate * c.air_net_regen_weight * (0.5 * (anr_ex**2))
      if c.joint_regen_hard_weight > 0.0:
        j_brake = (-p_next_s).clamp(min=0.0) * leg_mask
        if prev_joint_state is not None:
          j_brake = torch.maximum(
            torch.maximum(j_brake, (-p_prev_s).clamp(min=0.0) * leg_mask),
            (-p_mid_s).clamp(min=0.0) * leg_mask,
          )
        jr_wall = ((j_brake - c.joint_regen_hard_limit).clamp(min=0.0, max=600.0) / 250.0) * leg_mask
        pen = pen + c.joint_regen_hard_weight * (jr_wall**2).sum(-1)

  if c.clearance_weight > 0.0:
    base_low = (c.min_base_z - pred_pos[..., 0, 2]).clamp(min=0.0)
    clr_pen = base_low**2
    if calf_body_mask is not None:
      knee_low = (c.min_knee_z - pred_pos[..., :, 2]).clamp(min=0.0) * calf_body_mask
      clr_pen = clr_pen + (knee_low**2).sum(-1)
    if thigh_body_mask is not None:
      thigh_low = (c.min_knee_z - pred_pos[..., :, 2]).clamp(min=0.0) * thigh_body_mask
      clr_pen = clr_pen + (thigh_low**2).sum(-1)
    if calf_body_ids is not None and foot_body_ids is not None:
      mid_calf_z = 0.5 * (pred_pos[..., calf_body_ids, 2] + pred_pos[..., foot_body_ids, 2])
      shin_low = (0.115 - mid_calf_z).clamp(min=0.0)
      desc_shin_gate = ((-pred_lin_vel[..., 0, 2] - 0.22) / 0.25).clamp(0.0, 1.0)
      shin_land_low = (0.140 - mid_calf_z).clamp(min=0.0) * desc_shin_gate.unsqueeze(-1)
      clr_pen = clr_pen + 2.0 * (shin_low**2).sum(-1) + 3.0 * (shin_land_low**2).sum(-1)
    pen = pen + c.clearance_weight * clr_pen

  if (
    c.chassis_clearance_weight > 0.0
    and chassis_pts_local is not None
    and chassis_pts_min_z is not None
  ):
    z_pts = pred_pos[..., 0, 2:3] + (
      pred_rot_mat[..., 0, 2, :] @ chassis_pts_local.T
    )
    pt_low = (chassis_pts_min_z - z_pts).clamp(min=0.0)
    pt_fence = (0.065 - z_pts).clamp(min=0.0)
    pen = pen + c.chassis_clearance_weight * (
      (pt_low**2).sum(-1) + 3.0 * (pt_fence**2).sum(-1)
    )

  if (
    prev_joint_state is not None
    and leg_mask is not None
    and (c.leg_dv_excess_weight > 0.0 or c.leg_dv_l2_weight > 0.0)
  ):
    _, prev_v = prev_joint_state.chunk(2, dim=-1)
    dv_abs = (joint_vel - prev_v).abs() * leg_mask
    dv_ex = (dv_abs - c.leg_dv_soft_limit).clamp(min=0.0) * leg_mask
    descending = (-pred_lin_vel[..., 0, 2]).clamp(0.0, 1.0)
    pen = pen + descending * (
      c.leg_dv_excess_weight * (dv_ex**2).sum(-1)
      + c.leg_dv_l2_weight * (dv_abs**2).sum(-1)
    )

  if c.touchdown_vel_weight > 0.0 and foot_body_mask is not None:
    foot_z = pred_pos[..., :, 2]
    foot_vz = pred_lin_vel[..., :, 2]
    near_ground = ((0.18 - foot_z) / 0.08).clamp(0.0, 1.0)
    vz_down = (-foot_vz - c.touchdown_vel_threshold).clamp(min=0.0)
    pen = pen + c.touchdown_vel_weight * (
      ((near_ground * vz_down) ** 2) * foot_body_mask
    ).sum(-1)
    land_vz_gate = 1.0 - ((target_pos[..., 0, 2] - 0.44) / 0.06).clamp(0.0, 1.0)
    near_land = ((0.40 - foot_z) / 0.26).clamp(0.0, 1.0)
    vz_slam = (-foot_vz - 1.2).clamp(min=0.0, max=3.8)
    pen = pen + (1.40 * c.touchdown_vel_weight) * land_vz_gate * (
      ((near_land * vz_slam) ** 2) * foot_body_mask
    ).sum(-1)

  if prev_base_vz is not None and c.landing_grf_excess_weight > 0.0:
    az_up = (pred_lin_vel[..., 0, 2] - prev_base_vz) / dt
    grf_bw = ((az_up + 9.81) / 9.81).clamp(min=0.0)
    landing_gate = ((-prev_base_vz - 0.10) / 0.35).clamp(0.0, 1.0)
    grf_ex = (grf_bw - c.landing_grf_soft_bw).clamp(min=0.0) * landing_gate
    pen = pen + c.landing_grf_excess_weight * (grf_ex**2)

  if c.off_plane_weight > 0.0:
    cos_lim = math.cos(math.radians(c.off_plane_soft_deg))
    off_ex = (cos_lim - pred_rot_mat[..., 0, 1, 1]).clamp(min=0.0, max=0.40)
    roll_gate = 1.0 - ((target_pos[..., 0, 2] - 0.56) / 0.08).clamp(0.0, 1.0)
    roll_ex = (pred_rot_mat[..., 0, 2, 1].abs() - 0.025).clamp(min=0.0, max=0.35)
    wx_b = (pred_rot_mat[..., 0, :, 0] * pred_ang_vel[..., 0, :]).sum(dim=-1)
    wz_b = (pred_rot_mat[..., 0, :, 2] * pred_ang_vel[..., 0, :]).sum(dim=-1)
    w_lat_ex = (torch.sqrt(wx_b**2 + wz_b**2 + 1e-6) - 0.50).clamp(min=0.0, max=5.0)
    pen = pen + c.off_plane_weight * (
      off_ex + 4.0 * (off_ex**2) + 8.0 * roll_gate * (roll_ex**2) + 0.006 * (w_lat_ex**2)
    )

  if (
    c.self_col_weight > 0.0
    and front_foot_ids is not None
    and rear_foot_ids is not None
    and front_calf_ids is not None
    and rear_calf_ids is not None
  ):
    ff_p = pred_pos[..., front_foot_ids, :]
    rf_p = pred_pos[..., rear_foot_ids, :]
    fc_p = pred_pos[..., front_calf_ids, :]
    rc_p = pred_pos[..., rear_calf_ids, :]
    fm_p = 0.5 * (fc_p + ff_p)
    rm_p = 0.5 * (rc_p + rf_p)

    def _sep_viol(a: torch.Tensor, b: torch.Tensor, min_d: float | torch.Tensor) -> torch.Tensor:
      dist = torch.sqrt(((a - b) ** 2).sum(dim=-1) + 1e-6)
      return (min_d - dist).clamp(min=0.0)

    tgt_rzz = 1.0 - 2.0 * (target_quat[..., 0, 1] ** 2 + target_quat[..., 0, 2] ** 2)
    flip_gate = torch.maximum(
      ((target_pos[..., 0, 2] - 0.48) / 0.05).clamp(0.0, 1.0),
      ((0.80 - tgt_rzz) / 0.25).clamp(0.0, 1.0),
    )
    eff_wheel_sep = (c.min_wheel_sep + 0.056 * flip_gate).unsqueeze(-1)
    rc_ff_min = c.min_rc_ff_sep if c.min_rc_ff_sep > 0.0 else c.min_limb_sep
    sc_pen = (
      2.0 * (_sep_viol(ff_p, rf_p, eff_wheel_sep) ** 2).sum(-1)
      + (_sep_viol(fc_p, rf_p, c.min_limb_sep) ** 2).sum(-1)
      + 2.0 * (_sep_viol(rc_p, ff_p, rc_ff_min) ** 2).sum(-1)
      + (_sep_viol(fm_p, rf_p, c.min_shin_wheel_sep) ** 2).sum(-1)
      + (_sep_viol(rm_p, ff_p, c.min_shin_wheel_sep) ** 2).sum(-1)
      + (_sep_viol(fc_p, rc_p, c.min_knee_sep) ** 2).sum(-1)
      + (_sep_viol(fc_p, rm_p, c.min_knee_shin_sep) ** 2).sum(-1)
      + (_sep_viol(rc_p, fm_p, c.min_knee_shin_sep) ** 2).sum(-1)
    )
    pen = pen + c.self_col_weight * sc_pen

  if (
    c.landing_wheel_sep_weight > 0.0
    and front_foot_ids is not None
    and rear_foot_ids is not None
  ):
    ff_p = pred_pos[..., front_foot_ids, :]
    rf_p = pred_pos[..., rear_foot_ids, :]
    ww_dist = torch.sqrt(((ff_p - rf_p) ** 2).sum(dim=-1) + 1e-6)
    ww_viol = (c.landing_min_wheel_sep - ww_dist).clamp(min=0.0)
    land_sep_gate = (
      ((0.40 - pred_lin_vel[..., 0, 2]) / 0.35).clamp(0.0, 1.0)
      * ((0.58 - pred_pos[..., 0, 2]) / 0.12).clamp(0.0, 1.0)
      * ((pred_rot_mat[..., 0, 2, 2] - 0.50) / 0.35).clamp(0.0, 1.0)
    )
    pen = pen + c.landing_wheel_sep_weight * land_sep_gate * (ww_viol**2).sum(-1)
    if ff_p.shape[-2] == 2 and rf_p.shape[-2] == 2:
      lvl_gate = 1.0 - ((target_pos[..., 0, 2] - 0.50) / 0.08).clamp(0.0, 1.0)
      fz_diff = (ff_p[..., 0, 2] - ff_p[..., 1, 2]).clamp(-0.15, 0.15)
      rz_diff = (rf_p[..., 0, 2] - rf_p[..., 1, 2]).clamp(-0.15, 0.15)
      pen = pen + (0.25 * c.landing_wheel_sep_weight) * lvl_gate * (fz_diff**2 + rz_diff**2)

  if leg_mask is not None and (
    c.wheel_vel_excess_weight > 0.0 or c.wheel_landing_vel_weight > 0.0
  ):
    wheel_mask = 1.0 - leg_mask
    w_vel_abs = vel_peak * wheel_mask
    if c.wheel_vel_excess_weight > 0.0:
      w_vel_ex = (w_vel_abs - c.wheel_vel_soft_limit).clamp(min=0.0) * wheel_mask
      pen = pen + c.wheel_vel_excess_weight * (w_vel_ex**2).sum(-1)
    if c.wheel_landing_vel_weight > 0.0:
      descending = (-pred_lin_vel[..., 0, 2]).clamp(0.0, 1.0)
      w_land_ex = (w_vel_abs - c.wheel_landing_vel_soft_limit).clamp(min=0.0) * wheel_mask
      pen = pen + descending * c.wheel_landing_vel_weight * (w_land_ex**2).sum(-1)

  if (
    c.lr_sym_weight > 0.0
    and lr_left_leg_ids is not None
    and lr_right_leg_ids is not None
  ):
    q_asym = (joint_pos[..., lr_left_leg_ids] + joint_pos[..., lr_right_leg_ids]).abs()
    q_asym_ex = (q_asym - c.lr_sym_soft_rad).clamp(min=0.0)
    v_asym = (joint_vel[..., lr_left_leg_ids] + joint_vel[..., lr_right_leg_ids]).abs()
    v_asym_ex = (v_asym - 1.5).clamp(min=0.0)
    pen = pen + c.lr_sym_weight * (
      (q_asym_ex**2).sum(-1) + 0.02 * (v_asym_ex**2).sum(-1)
    )

  if c.hip_abs_weight > 0.0 and hip_mask is not None:
    hip_ex = (joint_pos.abs() - c.hip_abs_soft_rad).clamp(min=0.0) * hip_mask
    hip_v_gate = 1.0 - ((target_pos[..., 0, 2] - 0.495) / 0.025).clamp(0.0, 1.0)
    hip_v_ex = (vel_peak - 2.5).clamp(min=0.0, max=10.0) * hip_mask
    pen = (
      pen
      + c.hip_abs_weight * (hip_ex**2).sum(-1)
      + (0.010 * c.hip_abs_weight) * hip_v_gate * (hip_v_ex**2).sum(-1)
    )

  return dt * (reward - pen)
