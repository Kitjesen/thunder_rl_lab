"""Observations for Thunder-Handstand-Spin-v0 (v2): 54-D actor frame (x10 = 540) and 132-D privileged critic."""
from __future__ import annotations

import torch
from isaaclab.managers import ManagerTermBase

from thunder_lab3.tasks.thunder.mdp.observations import NewtonWheelMaterial, actuator_ratios
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, WHEEL_BODIES, normalized_features
from ..config import (
    HANDSTAND_CRITIC_DIM,
    HANDSTAND_ENCODER_ZERO_BIAS_RAD,
    HANDSTAND_FRAME_DIM,
    HANDSTAND_GYRO_BIAS_RAD_S,
    HANDSTAND_IMU_TILT_BIAS_RAD,
    HANDSTAND_W_SPIN_OBS_SCALE,
    HANDSTAND_WHEEL_RADIUS_M,
    apply_gravity_tilt_bias_3d,
    horizontal_heading_frame,
    scale_handstand_command_obs,
)

FRONT_WHEEL_BODIES = ("fr_foot_Link", "fl_foot_Link")
REAR_WHEEL_BODIES = ("rr_foot_Link", "rl_foot_Link")


def _joint_ids(env):
    cached = getattr(env, "_handstand_joint_order_t", None)
    if cached is None:
        robot = env.scene["robot"]
        ids = [robot.joint_names.index(n) for n in JOINTS]
        dev = robot.data.joint_pos.torch.device
        env._handstand_joint_order = ids
        env._handstand_joint_order_leg_t = torch.tensor(ids[:12], dtype=torch.long, device=dev)
        env._handstand_joint_order_t = torch.tensor(ids, dtype=torch.long, device=dev)
        cached = env._handstand_joint_order_t
    return cached


def _wheel_body_ids(env):
    if not hasattr(env, "_handstand_wheel_body_ids"):
        robot = env.scene["robot"]
        dev = robot.data.body_pos_w.torch.device
        front = [robot.body_names.index(n) for n in FRONT_WHEEL_BODIES]
        rear = [robot.body_names.index(n) for n in REAR_WHEEL_BODIES]
        env._handstand_wheel_body_ids = {
            "front": torch.tensor(front, dtype=torch.long, device=dev),
            "rear": torch.tensor(rear, dtype=torch.long, device=dev),
            "all": torch.tensor(front + rear, dtype=torch.long, device=dev),
        }
    return env._handstand_wheel_body_ids


def _policy_raw_inputs(env):
    robot = env.scene["robot"]
    ids = _joint_ids(env)
    cmd = env.command_manager.get_command("handstand_spin")
    return (
        robot.data.root_ang_vel_b.torch,
        robot.data.projected_gravity_b.torch,
        cmd,
        (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch)[:, env._handstand_joint_order_leg_t],
        (robot.data.joint_vel.torch - robot.data.default_joint_vel.torch)[:, ids],
        env.action_manager.action,
    )


def handstand_policy_tensor_frame(
    angular_velocity: torch.Tensor,
    gravity: torch.Tensor,
    commands: torch.Tensor,
    relative_legs: torch.Tensor,
    relative_velocities: torch.Tensor,
    actions: torch.Tensor,
) -> torch.Tensor:
    """54 values: omega 3, gravity 3, command 4 (w_spin*0.25), leg q 12, joint dq 16, prev action 16."""
    scaled_cmd = scale_handstand_command_obs(commands.clamp(-100.0, 100.0))
    return torch.cat(
        (
            angular_velocity.clamp(-100.0, 100.0) * 0.25,
            gravity.clamp(-100.0, 100.0),
            scaled_cmd,
            relative_legs.clamp(-100.0, 100.0),
            relative_velocities.clamp(-100.0, 100.0) * 0.05,
            actions.clamp(-100.0, 100.0),
        ),
        dim=-1,
    )


def handstand_policy_frame(env) -> torch.Tensor:
    return handstand_policy_tensor_frame(*_policy_raw_inputs(env))


class _SharedHandstandNoise:
    """Shared per-step sensor noise + per-episode 3D IMU, gyro drift, and encoder zero biases."""

    def __init__(
        self,
        imu_tilt_bias_rad: float = HANDSTAND_IMU_TILT_BIAS_RAD,
        gyro_bias_rad_s: float = HANDSTAND_GYRO_BIAS_RAD_S,
        encoder_zero_bias_rad: float = HANDSTAND_ENCODER_ZERO_BIAS_RAD,
    ):
        self.sample = None
        self.valid = None
        self.step = None
        self.imu_tilt_bias_rad = float(imu_tilt_bias_rad)
        self.gyro_bias_rad_s = float(gyro_bias_rad_s)
        self.encoder_zero_bias_rad = float(encoder_zero_bias_rad)
        self.imu_roll_bias = None
        self.imu_pitch_bias = None
        self.imu_yaw_bias = None
        self.gyro_bias = None
        self.encoder_bias = None
        self.bias_valid = None
        self._bias_dirty = True
        self._sample_dirty = True
        self._reset_generation = 0
        self._amplitude = None
        self._scale = None

    def reset(self, env_ids=None):
        idx = slice(None) if env_ids is None else env_ids
        if self.valid is not None:
            self.valid[idx] = False
        if self.bias_valid is not None:
            self.bias_valid[idx] = False
        self._bias_dirty = True
        self._sample_dirty = True
        self._reset_generation += 1

    def apply(self, raw: torch.Tensor, step: int) -> torch.Tensor:
        if raw.ndim != 2 or raw.shape[1] != HANDSTAND_FRAME_DIM:
            raise ValueError(f"Expected (N, {HANDSTAND_FRAME_DIM}) raw handstand frame, got {tuple(raw.shape)}")
        if self.sample is None:
            self.sample = torch.zeros_like(raw)
            self.valid = torch.zeros(len(raw), dtype=torch.bool, device=raw.device)
            self.imu_roll_bias = torch.zeros(len(raw), dtype=raw.dtype, device=raw.device)
            self.imu_pitch_bias = torch.zeros(len(raw), dtype=raw.dtype, device=raw.device)
            self.imu_yaw_bias = torch.zeros(len(raw), dtype=raw.dtype, device=raw.device)
            self.gyro_bias = torch.zeros((len(raw), 3), dtype=raw.dtype, device=raw.device)
            self.encoder_bias = torch.zeros((len(raw), 12), dtype=raw.dtype, device=raw.device)
            self.bias_valid = torch.zeros(len(raw), dtype=torch.bool, device=raw.device)
            # Noise on gyro(3), gravity(3), leg_q(12), joint_dq(16)=1.5 (exact v2.22 distribution; prevents dq_wheel
            # overfitting and zero-pitch cruise traps under real wheel friction/KD); commands(4) and prev_actions(16) exact.
            self._amplitude = raw.new_tensor([0.2] * 3 + [0.05] * 3 + [0.0] * 4 + [0.03] * 12 + [1.5] * 16 + [0.0] * 16)
            self._scale = raw.new_tensor(
                [0.25] * 3
                + [1.0] * 3
                + [1.0, 1.0, HANDSTAND_W_SPIN_OBS_SCALE, 1.0]
                + [1.0] * 12
                + [0.05] * 16
                + [1.0] * 16
            )
            self._bias_dirty = True
            self._sample_dirty = True
        if self._bias_dirty:
            refresh_bias = ~self.bias_valid
            # Branchless full-tensor refresh eliminates .any()/.sum().item() CUDA-CPU syncs on reset steps.
            if self.imu_tilt_bias_rad > 0.0:
                self.imu_roll_bias.copy_(
                    torch.where(refresh_bias, (2.0 * torch.rand_like(self.imu_roll_bias) - 1.0) * self.imu_tilt_bias_rad, self.imu_roll_bias)
                )
                self.imu_pitch_bias.copy_(
                    torch.where(refresh_bias, (2.0 * torch.rand_like(self.imu_pitch_bias) - 1.0) * self.imu_tilt_bias_rad, self.imu_pitch_bias)
                )
                self.imu_yaw_bias.copy_(
                    torch.where(refresh_bias, (2.0 * torch.rand_like(self.imu_yaw_bias) - 1.0) * self.imu_tilt_bias_rad, self.imu_yaw_bias)
                )
            else:
                self.imu_roll_bias.masked_fill_(refresh_bias, 0.0)
                self.imu_pitch_bias.masked_fill_(refresh_bias, 0.0)
                self.imu_yaw_bias.masked_fill_(refresh_bias, 0.0)
            refresh_col = refresh_bias.unsqueeze(1)
            if self.gyro_bias_rad_s > 0.0:
                self.gyro_bias.copy_(
                    torch.where(refresh_col, (2.0 * torch.rand_like(self.gyro_bias) - 1.0) * self.gyro_bias_rad_s, self.gyro_bias)
                )
            else:
                self.gyro_bias.masked_fill_(refresh_col, 0.0)
            if self.encoder_zero_bias_rad > 0.0:
                self.encoder_bias.copy_(
                    torch.where(refresh_col, (2.0 * torch.rand_like(self.encoder_bias) - 1.0) * self.encoder_zero_bias_rad, self.encoder_bias)
                )
            else:
                self.encoder_bias.masked_fill_(refresh_col, 0.0)
            self.bias_valid.fill_(True)
            self._bias_dirty = False
        if self.step != step:
            # In-place uniform sample for all envs avoids boolean-mask CUDA sync and temp allocations.
            self.sample.uniform_(-1.0, 1.0).mul_(self._amplitude)
            self.valid.fill_(True)
            self.step = step
            self._sample_dirty = False
        elif self._sample_dirty:
            refresh = (~self.valid).unsqueeze(1)
            fresh = (2.0 * torch.rand_like(self.sample) - 1.0) * self._amplitude
            self.sample.copy_(torch.where(refresh, fresh, self.sample))
            self.valid.fill_(True)
            self._sample_dirty = False
        biased = raw.clone()
        if self.gyro_bias_rad_s > 0.0:
            biased[:, 0:3] = biased[:, 0:3] + self.gyro_bias
        if self.imu_tilt_bias_rad > 0.0:
            biased[:, 3:6] = apply_gravity_tilt_bias_3d(
                biased[:, 3:6], self.imu_roll_bias, self.imu_pitch_bias, self.imu_yaw_bias
            )
        if self.encoder_zero_bias_rad > 0.0:
            biased[:, 10:22] = biased[:, 10:22] + self.encoder_bias
        return (biased + self.sample).clamp(-100.0, 100.0) * self._scale


class NoisyHandstandFrame(ManagerTermBase):
    """Consistent 54-D current + history actor observation term."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not hasattr(env, "_thunder_handstand_frame_noise"):
            env._thunder_handstand_frame_noise = _SharedHandstandNoise()
        self.state = env._thunder_handstand_frame_noise

    def reset(self, env_ids=None):
        self.state.reset(env_ids)

    def __call__(self, env):
        observations = env.cfg.observations
        enabled = observations.policy.enable_corruption
        if enabled != observations.single_obs.enable_corruption:
            raise ValueError("Handstand policy and single_obs must use identical corruption settings")
        if not enabled:
            return handstand_policy_frame(env)
        step = int(env.common_step_counter)
        robot = env.scene["robot"]
        cmd = env.command_manager.get_command("handstand_spin")
        sig = (
            step,
            self.state._reset_generation,
            robot.data.root_ang_vel_b.torch._version,
            robot.data.projected_gravity_b.torch._version,
            cmd._version,
            robot.data.joint_pos.torch._version,
            robot.data.joint_vel.torch._version,
            env.action_manager.action._version,
        )
        cached = getattr(env, "_thunder_handstand_frame_out_cache", None)
        if cached is not None and cached[0] == sig:
            return cached[1]
        raw = torch.cat(_policy_raw_inputs(env), dim=-1)
        out = self.state.apply(raw, step)
        env._thunder_handstand_frame_out_cache = (sig, out)
        return out


def handstand_critic_frame(env) -> torch.Tensor:
    """132-D privileged teacher/critic frame for 4-wheel tuck spin, Pose B handstand & Pose D' high-speed spin.

    Layout:
      [0:3]     root_lin_vel_b (3)
      [3:6]     root_ang_vel_b (3)
      [6:9]     projected_gravity_b (3)
      [9:13]    commands scaled (4)
      [13:25]   relative_leg_pos (12)
      [25:41]   relative_joint_vel (16)
      [41:57]   previous_actions (16)
      [57:58]   base_height_w (1)
      [58:60]   base_offset_over_front_wheels in horizontal (f_h, y_h) frame (2)
      [60:62]   rear_wheel_heights_w [RR, RL] (2)
      [62:74]   kp_ratios (12)
      [74:90]   kd_ratios (16)
      [90:92]   wheel_material [mu, restitution] (2)
      [92:108]  joint_acc_scaled (16)
      [108:124] applied_torque_scaled (16)
      [124:128] wheel_normal_force_scaled [FR, FL, RR, RL] (4)
      [128:132] wheel_contact_flags [FR, FL, RR, RL] (4)
    """
    robot = env.scene["robot"]
    ids = _joint_ids(env)
    w_ids = _wheel_body_ids(env)
    sensor = env.scene["contact_forces"]
    if not hasattr(env, "_handstand_material_reader"):
        env._handstand_material_reader = NewtonWheelMaterial(env)
        wheel_order = [sensor.body_names.index(n) for n in WHEEL_BODIES]
        env._handstand_wheel_sensor_order = torch.tensor(
            wheel_order, dtype=torch.long, device=robot.data.joint_pos.torch.device
        )

    cmd_scaled = scale_handstand_command_obs(env.command_manager.get_command("handstand_spin").clamp(-100.0, 100.0))
    core = torch.cat(
        (
            robot.data.root_lin_vel_b.torch,
            robot.data.root_ang_vel_b.torch,
            robot.data.projected_gravity_b.torch,
            cmd_scaled,
            (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch)[:, env._handstand_joint_order_leg_t],
            (robot.data.joint_vel.torch - robot.data.default_joint_vel.torch)[:, ids],
            env.action_manager.action,
        ),
        dim=-1,
    ).clamp(-100.0, 100.0)

    root_pos_w = robot.data.root_pos_w.torch
    body_pos_w = robot.data.body_pos_w.torch
    all_w_ids = w_ids["all"]
    z_ground = body_pos_w[:, all_w_ids, 2].amin(dim=-1, keepdim=True) - HANDSTAND_WHEEL_RADIUS_M
    base_h = (root_pos_w[:, 2:3] - z_ground).clamp(-2.0, 3.0)

    front_mid_xy = body_pos_w[:, w_ids["front"], :2].mean(dim=1)
    delta_xy = root_pos_w[:, :2] - front_mid_xy
    fh, yh = horizontal_heading_frame(robot.data.root_quat_w.torch)
    com_fwd = (delta_xy * fh).sum(dim=-1, keepdim=True)
    com_lat = (delta_xy * yh).sum(dim=-1, keepdim=True)
    com_offset = torch.cat((com_fwd, com_lat), dim=-1).clamp(-2.0, 2.0)

    rear_h = (body_pos_w[:, w_ids["rear"], 2] - z_ground).clamp(-1.0, 3.0)

    kp, kd = actuator_ratios(robot, ids)
    wheel_forces_w = sensor.data.net_normal_forces_w.torch[:, env._handstand_wheel_sensor_order]
    privileged = normalized_features(
        robot.data.joint_acc.torch[:, ids],
        robot.actuators.applied_effort.torch[:, ids],
        wheel_forces_w,
        env.episode_length_buf == 0,
        check_finite=False,
    )
    contact_flags = (torch.linalg.vector_norm(wheel_forces_w, dim=-1) > 15.0).float()

    result = torch.cat(
        (
            core,
            base_h,
            com_offset,
            rear_h,
            kp,
            kd,
            env._handstand_material_reader.read(check_finite=False),
            privileged,
            contact_flags,
        ),
        dim=-1,
    )
    if result.shape != (env.num_envs, HANDSTAND_CRITIC_DIM) or not torch.isfinite(result).all():
        raise RuntimeError(f"Expected finite handstand critic [N,{HANDSTAND_CRITIC_DIM}], got {tuple(result.shape)}")
    return result
