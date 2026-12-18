"""54-D actor frame (x10 = 540-D) & 310-D critic observations for Thunder-BodyHeight-v0.

Matches Brainstem ``doso_policy::ObsTerm::BodyHeightCmd`` bit-for-bit:
  [0:3]   ang_vel * 0.25         (delayed + gyro bias + noise)
  [3:6]   gravity * 1.0          (delayed + IMU roll/pitch bias + noise)
  [6:9]   cmd_vel * 1.0          (undelayed, clean)
  [9:10]  cmd_height * 1.0 [m]   (undelayed, clean)
  [10:22] dof_pos_12 * 1.0       (delayed + encoder zero-offset + noise)
  [22:38] dof_vel_16 * 0.05      (delayed + noise)
  [38:54] last_action * 1.0      (undelayed, clean)
"""
from __future__ import annotations

import torch
from isaaclab.managers import ManagerTermBase

from thunder_lab3.tasks.thunder.config import (
    GYRO_BIAS_RAD_S,
    GYRO_NOISE_XYZ_RAD_S,
    IMU_TILT_BIAS_RAD,
    apply_gravity_tilt_bias,
)
from thunder_lab3.tasks.thunder.mdp.observations import NewtonWheelMaterial, actuator_ratios
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, WHEEL_BODIES, normalized_features
from ..config import BODYHEIGHT_CRITIC_DIM, BODYHEIGHT_FRAME_DIM

# Sensor channels delayed by _SharedBodyHeightFrameNoise (host cmd_vel [6:9], cmd_height [9:10], last_action [38:54] stay undelayed)
_SENSOR_FRAME_INDICES_54 = (0, 1, 2, 3, 4, 5, *range(10, 38))


def _ids(env):
    if not hasattr(env, "_bodyheight_joint_order"):
        env._bodyheight_joint_order = [env.scene["robot"].joint_names.index(n) for n in JOINTS]
    return env._bodyheight_joint_order


def _policy_inputs(env):
    robot = env.scene["robot"]
    ids = _ids(env)
    return (
        robot.data.root_ang_vel_b.torch,
        robot.data.projected_gravity_b.torch,
        env.command_manager.get_command("base_velocity"),
        env.command_manager.get_command("body_height"),
        (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch)[:, ids[:12]],
        (robot.data.joint_vel.torch - robot.data.default_joint_vel.torch)[:, ids],
        env.action_manager.action,
    )


def bodyheight_policy_tensor_frame(
    angular_velocity: torch.Tensor,
    gravity: torch.Tensor,
    vel_commands: torch.Tensor,
    height_commands: torch.Tensor,
    relative_legs: torch.Tensor,
    relative_velocities: torch.Tensor,
    actions: torch.Tensor,
) -> torch.Tensor:
    """54 values: omega(3)*0.25, gravity(3), cmd_vel(3), cmd_height(1), leg_q(12), joint_dq(16)*0.05, prev_act(16)."""
    if height_commands.ndim == 1:
        height_commands = height_commands.unsqueeze(-1)
    return torch.cat(
        (
            angular_velocity.clamp(-100.0, 100.0) * 0.25,
            gravity.clamp(-100.0, 100.0),
            vel_commands.clamp(-100.0, 100.0),
            height_commands.clamp(-100.0, 100.0),
            relative_legs.clamp(-100.0, 100.0),
            relative_velocities.clamp(-100.0, 100.0) * 0.05,
            actions.clamp(-100.0, 100.0),
        ),
        dim=-1,
    )


def bodyheight_policy_frame(env) -> torch.Tensor:
    return bodyheight_policy_tensor_frame(*_policy_inputs(env))


class _SharedBodyHeightFrameNoise:
    """Shared sensor-only delay, noise, and per-episode IMU/gyro bias across policy & single_obs."""

    def __init__(
        self,
        imu_tilt_bias_rad: float = IMU_TILT_BIAS_RAD,
        max_delay_steps: int = 0,
        gyro_bias_rad_s: float = GYRO_BIAS_RAD_S,
        gyro_noise_xyz: tuple[float, float, float] = GYRO_NOISE_XYZ_RAD_S,
        packet_drop_prob: float = 0.0,
    ):
        if int(max_delay_steps) < 0:
            raise ValueError(f"max_delay_steps must be non-negative, got {max_delay_steps!r}")
        if not (0.0 <= float(packet_drop_prob) < 1.0):
            raise ValueError(f"packet_drop_prob must be in [0, 1), got {packet_drop_prob!r}")
        self.sample = None
        self.valid = None
        self.step = None
        self.imu_tilt_bias_rad = float(imu_tilt_bias_rad)
        self.gyro_bias_rad_s = float(gyro_bias_rad_s)
        self.gyro_noise_xyz = tuple(float(v) for v in gyro_noise_xyz)
        self.packet_drop_prob = float(packet_drop_prob)
        self.imu_roll_bias = None
        self.imu_pitch_bias = None
        self.gyro_bias = None
        self.bias_valid = None
        self._bias_dirty = True
        self._all_refresh = True
        self.max_delay_steps = int(max_delay_steps)
        self.sensor_lags = None
        self.sensor_history = None
        self.sensor_step_count = None
        self.delay_valid = None
        self._delay_dirty = True
        self.current_delayed_sensor = None
        self._sensor_idx = None
        self._env_aranges = None
        self._amplitude = None
        self._scale = None
        self._work_buf = None

    def reset(self, env_ids=None):
        idx = slice(None) if env_ids is None else env_ids
        if not isinstance(idx, slice) and len(idx) == 0:
            return
        if self.valid is not None:
            self.valid[idx] = False
        if self.bias_valid is not None:
            self.bias_valid[idx] = False
            self._bias_dirty = True
        if self.delay_valid is not None:
            self.delay_valid[idx] = False
            self.sensor_step_count[idx] = 0
            self.sensor_history[idx] = 0.0
            self._delay_dirty = True
        if isinstance(idx, slice) and idx == slice(None):
            self._all_refresh = True

    def apply(self, raw: torch.Tensor, step: int) -> torch.Tensor:
        if raw.ndim != 2 or raw.shape[1] != BODYHEIGHT_FRAME_DIM:
            raise ValueError(f"Expected one unscaled {BODYHEIGHT_FRAME_DIM}-value frame per environment")
        n = len(raw)
        if self.sample is None:
            self.sample = torch.zeros_like(raw)
            self.valid = torch.zeros(n, dtype=torch.bool, device=raw.device)
            self.imu_roll_bias = torch.zeros(n, dtype=raw.dtype, device=raw.device)
            self.imu_pitch_bias = torch.zeros(n, dtype=raw.dtype, device=raw.device)
            self.gyro_bias = torch.zeros((n, 3), dtype=raw.dtype, device=raw.device)
            self.bias_valid = torch.zeros(n, dtype=torch.bool, device=raw.device)
            self._amplitude = raw.new_tensor(
                list(self.gyro_noise_xyz) + [0.05] * 3 + [0.0] * 4 + [0.03] * 12 + [2.0] * 16 + [0.0] * 16
            )
            self._scale = raw.new_tensor([0.25] * 3 + [1.0] * 19 + [0.05] * 16 + [1.0] * 16)
            self._work_buf = torch.empty_like(raw)
            self._bias_dirty = True
            self._all_refresh = True
            if self.max_delay_steps > 0:
                self._sensor_idx = torch.tensor(_SENSOR_FRAME_INDICES_54, dtype=torch.long, device=raw.device)
                self._env_aranges = torch.arange(n, dtype=torch.long, device=raw.device)
                n_sens = len(_SENSOR_FRAME_INDICES_54)
                self.sensor_history = torch.zeros(
                    n, self.max_delay_steps + 1, n_sens, dtype=raw.dtype, device=raw.device
                )
                self.sensor_lags = torch.zeros(n, dtype=torch.long, device=raw.device)
                self.sensor_step_count = torch.zeros(n, dtype=torch.long, device=raw.device)
                self.delay_valid = torch.zeros(n, dtype=torch.bool, device=raw.device)
                self.current_delayed_sensor = torch.zeros(n, n_sens, dtype=raw.dtype, device=raw.device)
                self._delay_dirty = True
        elif self.sample.shape != raw.shape or self.sample.device != raw.device or self.sample.dtype != raw.dtype:
            raise ValueError("Observation noise cache shape/device/dtype changed")

        if self._bias_dirty:
            refresh_bias = ~self.bias_valid
            if self.imu_tilt_bias_rad > 0.0:
                new_r = (2.0 * torch.rand(n, dtype=raw.dtype, device=raw.device) - 1.0) * self.imu_tilt_bias_rad
                new_p = (2.0 * torch.rand(n, dtype=raw.dtype, device=raw.device) - 1.0) * self.imu_tilt_bias_rad
                self.imu_roll_bias.copy_(torch.where(refresh_bias, new_r, self.imu_roll_bias))
                self.imu_pitch_bias.copy_(torch.where(refresh_bias, new_p, self.imu_pitch_bias))
            else:
                self.imu_roll_bias.masked_fill_(refresh_bias, 0.0)
                self.imu_pitch_bias.masked_fill_(refresh_bias, 0.0)
            if self.gyro_bias_rad_s > 0.0:
                new_gb = (2.0 * torch.rand((n, 3), dtype=raw.dtype, device=raw.device) - 1.0) * self.gyro_bias_rad_s
                self.gyro_bias.copy_(torch.where(refresh_bias.unsqueeze(1), new_gb, self.gyro_bias))
            else:
                self.gyro_bias.masked_fill_(refresh_bias.unsqueeze(1), 0.0)
            self.bias_valid.fill_(True)
            self._bias_dirty = False

        if self.step != step:
            self.valid.zero_()
            self.step = step
            self._all_refresh = True

        if self.max_delay_steps > 0 and self._delay_dirty:
            refresh_delay = ~self.delay_valid
            new_lags = torch.randint(0, self.max_delay_steps + 1, (n,), dtype=torch.long, device=raw.device)
            self.sensor_lags.copy_(torch.where(refresh_delay, new_lags, self.sensor_lags))
            self.sensor_step_count.masked_fill_(refresh_delay, 0)
            self.delay_valid.fill_(True)
            self._delay_dirty = False

        if self._all_refresh:
            if self.max_delay_steps > 0:
                self.sensor_history[:, :-1] = self.sensor_history[:, 1:].clone()
                self.sensor_history[:, -1] = raw.index_select(1, self._sensor_idx)
                eff_lag = torch.minimum(self.sensor_lags, self.sensor_step_count)
                slot = self.max_delay_steps - eff_lag
                fresh_sensor = self.sensor_history[self._env_aranges, slot]
                if self.packet_drop_prob > 0.0:
                    drop = (self.sensor_step_count > 0) & (
                        torch.rand(n, device=raw.device) < self.packet_drop_prob
                    )
                    self.current_delayed_sensor.copy_(
                        torch.where(drop.unsqueeze(1), self.current_delayed_sensor, fresh_sensor)
                    )
                else:
                    self.current_delayed_sensor.copy_(fresh_sensor)
                self.sensor_step_count.add_(1)
            self.sample.uniform_(-1.0, 1.0).mul_(self._amplitude)
            self.valid.fill_(True)
            self._all_refresh = False
        else:
            refresh = ~self.valid
            if bool(refresh.any()):
                r_ids = refresh.nonzero(as_tuple=False).flatten()
                if self.max_delay_steps > 0:
                    self.sensor_history[r_ids, :-1] = self.sensor_history[r_ids, 1:].clone()
                    self.sensor_history[r_ids, -1] = raw.index_select(0, r_ids).index_select(1, self._sensor_idx)
                    eff_lag = torch.minimum(self.sensor_lags[r_ids], self.sensor_step_count[r_ids])
                    slot = self.max_delay_steps - eff_lag
                    self.current_delayed_sensor[r_ids] = self.sensor_history[r_ids, slot]
                    self.sensor_step_count[r_ids] += 1
                self.sample[r_ids] = (
                    2.0 * torch.rand((len(r_ids), BODYHEIGHT_FRAME_DIM), dtype=raw.dtype, device=raw.device) - 1.0
                ) * self._amplitude
                self.valid[r_ids] = True

        self._work_buf.copy_(raw)
        if self.max_delay_steps > 0:
            self._work_buf[:, self._sensor_idx] = self.current_delayed_sensor
        if self.imu_tilt_bias_rad > 0.0:
            self._work_buf[:, 3:6] = apply_gravity_tilt_bias(
                self._work_buf[:, 3:6], self.imu_roll_bias, self.imu_pitch_bias
            )
        if self.gyro_bias_rad_s > 0.0:
            self._work_buf[:, 0:3] = self._work_buf[:, 0:3] + self.gyro_bias
        return (self._work_buf + self.sample).clamp(-100.0, 100.0) * self._scale


class NoisyBodyHeightFrame(ManagerTermBase):
    """Consistent 54-D current + history actor observation term with shared delay & noise."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        params = getattr(cfg, "params", None) or {}
        raw_delay = params.get("max_delay_steps", 0)
        max_delay_steps = 0 if raw_delay is None else int(raw_delay)
        raw_drop = params.get("packet_drop_prob", 0.0)
        packet_drop_prob = 0.0 if raw_drop is None else float(raw_drop)
        if not hasattr(env, "_thunder_bodyheight_frame_noise"):
            env._thunder_bodyheight_frame_noise = _SharedBodyHeightFrameNoise(
                max_delay_steps=max_delay_steps,
                packet_drop_prob=packet_drop_prob,
            )
        elif (
            env._thunder_bodyheight_frame_noise.max_delay_steps != max_delay_steps
            or abs(env._thunder_bodyheight_frame_noise.packet_drop_prob - packet_drop_prob) > 1.0e-9
        ):
            raise ValueError(
                "BodyHeight policy and single_obs must use identical delay/drop settings "
                f"(delay {env._thunder_bodyheight_frame_noise.max_delay_steps} != {max_delay_steps}, "
                f"drop {env._thunder_bodyheight_frame_noise.packet_drop_prob} != {packet_drop_prob})"
            )
        self.state = env._thunder_bodyheight_frame_noise

    def reset(self, env_ids=None):
        self.state.reset(env_ids)

    def __call__(self, env, max_delay_steps: int | None = None, packet_drop_prob: float | None = None):
        observations = env.cfg.observations
        enabled = observations.policy.enable_corruption
        if enabled != observations.single_obs.enable_corruption:
            raise ValueError("BodyHeight policy and single_obs must use identical corruption settings")
        if max_delay_steps is not None and int(max_delay_steps) != self.state.max_delay_steps:
            raise ValueError(
                f"Observation max_delay_steps changed dynamically ({self.state.max_delay_steps} -> {max_delay_steps})"
            )
        if packet_drop_prob is not None and abs(float(packet_drop_prob) - self.state.packet_drop_prob) > 1.0e-9:
            raise ValueError(
                f"Observation packet_drop_prob changed dynamically ({self.state.packet_drop_prob} -> {packet_drop_prob})"
            )
        if not enabled:
            return bodyheight_policy_frame(env)
        inputs = _policy_inputs(env)
        h_cmd = inputs[3].unsqueeze(-1) if inputs[3].ndim == 1 else inputs[3]
        raw = torch.cat((inputs[0], inputs[1], inputs[2], h_cmd, inputs[4], inputs[5], inputs[6]), dim=-1)
        # Physically consistent encoder zero-offset parity with joint_pos action offset.
        get_term = getattr(env.action_manager, "get_term", None)
        if callable(get_term):
            try:
                pos_term = get_term("joint_pos")
            except Exception:
                pos_term = None
            offset = getattr(pos_term, "_offset", None)
            if isinstance(offset, torch.Tensor) and offset.shape == (raw.shape[0], 12):
                robot = env.scene["robot"]
                leg_ids = _ids(env)[:12]
                default_leg = robot.data.default_joint_pos.torch[:, leg_ids]
                raw[:, 10:22] = raw[:, 10:22] + (default_leg - offset.to(device=raw.device, dtype=raw.dtype))
        return self.state.apply(raw, int(env.common_step_counter))


def bodyheight_critic_frame(env) -> torch.Tensor:
    """310-D privileged teacher/critic observation (57 core + 187 height scan + 12 kp + 16 kd + 2 mat + 36 priv)."""
    robot = env.scene["robot"]
    ids = _ids(env)
    sensor = env.scene["contact_forces"]
    if not hasattr(env, "_bodyheight_material_reader"):
        env._bodyheight_material_reader = NewtonWheelMaterial(env)
        env._bodyheight_wheel_order = [sensor.body_names.index(n) for n in WHEEL_BODIES]
    height_scan = (
        env.scene["height_scanner"].data.pos_w.torch[:, 2:3]
        - env.scene["height_scanner"].data.ray_hits_w.torch[..., 2]
        - 0.5
    ).clamp(-1.0, 1.0)
    kp, kd = actuator_ratios(robot, ids)
    acc = robot.data.joint_acc.torch[:, ids]
    eff = robot.actuators.applied_effort.torch[:, ids]
    fw = sensor.data.net_normal_forces_w.torch[:, env._bodyheight_wheel_order]
    bad_env = (
        (~torch.isfinite(acc)).any(dim=-1)
        | (~torch.isfinite(eff)).any(dim=-1)
        | (~torch.isfinite(fw)).reshape(env.num_envs, -1).any(dim=-1)
    )
    has_bad = bool(bad_env.any().item())
    if has_bad:
        acc = torch.nan_to_num(acc, nan=0.0, posinf=0.0, neginf=0.0)
        eff = torch.nan_to_num(eff, nan=0.0, posinf=0.0, neginf=0.0)
        fw = torch.nan_to_num(fw, nan=0.0, posinf=0.0, neginf=0.0)
    privileged = normalized_features(acc, eff, fw, env.episode_length_buf == 0)
    h_cmd = env.command_manager.get_command("body_height")
    if h_cmd.ndim == 1:
        h_cmd = h_cmd.unsqueeze(-1)
    core = torch.cat(
        (
            robot.data.root_lin_vel_b.torch,
            robot.data.root_ang_vel_b.torch,
            robot.data.projected_gravity_b.torch,
            env.command_manager.get_command("base_velocity"),
            h_cmd,
            (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch)[:, ids[:12]],
            (robot.data.joint_vel.torch - robot.data.default_joint_vel.torch)[:, ids],
            env.action_manager.action,
        ),
        dim=-1,
    ).clamp(-100.0, 100.0)
    result = torch.cat((core, height_scan, kp, kd, env._bodyheight_material_reader.read(), privileged), dim=-1)
    if result.shape != (env.num_envs, BODYHEIGHT_CRITIC_DIM):
        raise RuntimeError(f"Expected bodyheight critic obs [N,{BODYHEIGHT_CRITIC_DIM}], got {result.shape}")
    if has_bad:
        # Mark only affected env(s) non-finite so RslRlVecEnvWrapper._find_nonfinite_envs resets them cleanly.
        result = result.clone()
        result[bad_env, :] = float("nan")
    return result
