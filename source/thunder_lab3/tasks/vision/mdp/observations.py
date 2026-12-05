"""AME-2 Teacher, LSIO Student, and Asymmetric MoE Critic observations for Thunder V5."""
from __future__ import annotations

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from thunder_lab3.tasks.thunder.config import (
    IMU_TILT_BIAS_RAD,
    OBS_DELAY_MAX_STEPS,
    apply_gravity_tilt_bias,
)
from thunder_lab3.tasks.thunder.mdp.observations import NewtonWheelMaterial, actuator_ratios
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, tensor

from ..config import (
    POLICY_MAP_HEIGHT_CLAMP,
    POLICY_MAP_L,
    POLICY_MAP_RES_M,
    POLICY_MAP_W,
    TEACHER_MAP_DRIFT_XY_M,
    TEACHER_MAP_NOISE_CURRICULUM_STEPS,
    TEACHER_MAP_NOISE_MAX_M,
    TEACHER_MAP_NOISE_STD_M,
    TEACHER_MAP_XY_NOISE_M,
    VISION_CRITIC_CONTACT_DIM,
    VISION_CRITIC_PROP_DIM,
    VISION_STUDENT_HIST_LEN,
    VISION_STUDENT_HIST_STEP_DIM,
    VISION_TEACHER_PROP_DIM,
    apply_teacher_map_drift_and_noise,
)
from .symmetry import CRITIC_CONTACT_BODIES


def _joint_ids(env) -> list[int]:
    if not hasattr(env, "_thunder_vision_joint_ids"):
        env._thunder_vision_joint_ids = [env.scene["robot"].joint_names.index(n) for n in JOINTS]
    return env._thunder_vision_joint_ids


def _contact_body_ids(env, sensor) -> list[int]:
    if not hasattr(env, "_thunder_vision_contact_body_ids"):
        names = list(sensor.body_names)
        lower_map = {n.lower(): i for i, n in enumerate(names)}
        ids: list[int] = []
        for target in CRITIC_CONTACT_BODIES:
            if target in names:
                ids.append(names.index(target))
            elif target.lower() in lower_map:
                ids.append(lower_map[target.lower()])
            else:
                raise ValueError(f"Contact body {target!r} not found in sensor body_names={names}")
        env._thunder_vision_contact_body_ids = ids
    return env._thunder_vision_contact_body_ids


def _resolve_height_grid_layout(env, sensor_name: str, length: int, width: int):
    """Sort RayCaster grid rays once into canonical (L, W) row-major order (x asc, y asc)."""
    cache_attr = f"_thunder_vision_grid_layout_{sensor_name}"
    cached = getattr(env, cache_attr, None)
    if cached is not None:
        return cached

    sensor = env.scene.sensors[sensor_name]
    starts = tensor(sensor.ray_starts)
    if starts.ndim == 3:
        starts = starts[0]
    xy = starts[:, :2]
    expected = int(length) * int(width)
    if xy.shape[0] != expected:
        raise ValueError(
            f"Sensor {sensor_name!r} produced {xy.shape[0]} rays, expected {length}x{width}={expected}"
        )
    # Sort lexicographically by quantized (x, y) so dim1 = x ascending, dim2 = y ascending
    qx = torch.round(xy[:, 0] / (0.5 * POLICY_MAP_RES_M)).long()
    qy = torch.round(xy[:, 1] / (0.5 * POLICY_MAP_RES_M)).long()
    key = qx * 100000 + qy
    order = torch.argsort(key)
    ordered_xy = xy[order].view(length, width, 2)
    x_norm = 2.0 * (ordered_xy[..., 0] - ordered_xy[..., 0].min()) / (
        ordered_xy[..., 0].max() - ordered_xy[..., 0].min()
    ).clamp_min(1e-6) - 1.0
    y_norm = 2.0 * (ordered_xy[..., 1] - ordered_xy[..., 1].min()) / (
        ordered_xy[..., 1].max() - ordered_xy[..., 1].min()
    ).clamp_min(1e-6) - 1.0
    coord_xy = torch.stack([x_norm, y_norm], dim=-1).unsqueeze(0).contiguous()  # (1, L, W, 2)
    cached = (order, coord_xy)
    setattr(env, cache_attr, cached)
    return cached


def _scaled_prop_components(env):
    robot = env.scene["robot"]
    ids = _joint_ids(env)
    lin_vel = tensor(robot.data.root_lin_vel_b).clamp(-100.0, 100.0)
    ang_vel = tensor(robot.data.root_ang_vel_b).clamp(-100.0, 100.0) * 0.25
    grav = tensor(robot.data.projected_gravity_b).clamp(-100.0, 100.0)
    cmd = env.command_manager.get_command("base_velocity").clamp(-100.0, 100.0)
    leg_q = (tensor(robot.data.joint_pos) - tensor(robot.data.default_joint_pos))[:, ids[:12]].clamp(-100.0, 100.0)
    joint_dq = (tensor(robot.data.joint_vel) - tensor(robot.data.default_joint_vel))[:, ids].clamp(-100.0, 100.0) * 0.05
    last_act = env.action_manager.action.clamp(-100.0, 100.0)
    return lin_vel, ang_vel, grav, cmd, leg_q, joint_dq, last_act


def teacher_prop_obs(env, enable_noise: bool = False) -> torch.Tensor:
    """Privileged Teacher proprioception ``(N, 56)`` including ``base_lin_vel`` and ``cmd_vel``."""
    lin_vel, ang_vel, grav, cmd, leg_q, joint_dq, last_act = _scaled_prop_components(env)
    if enable_noise:
        lin_vel = lin_vel + (2.0 * torch.rand_like(lin_vel) - 1.0) * 0.08
        ang_vel = ang_vel + (2.0 * torch.rand_like(ang_vel) - 1.0) * (0.20 * 0.25)
        grav = grav + (2.0 * torch.rand_like(grav) - 1.0) * 0.04
        leg_q = leg_q + (2.0 * torch.rand_like(leg_q) - 1.0) * 0.02
        joint_dq = joint_dq + (2.0 * torch.rand_like(joint_dq) - 1.0) * (1.50 * 0.05)
    out = torch.cat([lin_vel, ang_vel, grav, cmd, leg_q, joint_dq, last_act], dim=-1)
    if out.shape[-1] != VISION_TEACHER_PROP_DIM:
        raise RuntimeError(f"Expected teacher_prop dim {VISION_TEACHER_PROP_DIM}, got {out.shape[-1]}")
    return out


def elevation_map_from_scanner(
    env,
    sensor_cfg: SceneEntityCfg,
    *,
    length: int = POLICY_MAP_L,
    width: int = POLICY_MAP_W,
    noise_std: float = 0.0,
) -> torch.Tensor:
    """Build ``(N, L, W, 3)`` = ``[x_norm, y_norm, z_rel]`` from yaw-aligned ``RayCaster``."""
    order, coord_xy = _resolve_height_grid_layout(env, sensor_cfg.name, length, width)
    sensor = env.scene.sensors[sensor_cfg.name]
    base_z = tensor(env.scene["robot"].data.root_pos_w)[:, 2:3]
    hits_z = tensor(sensor.data.ray_hits_w)[:, order, 2]
    z_rel = (hits_z - base_z).nan_to_num(nan=POLICY_MAP_HEIGHT_CLAMP[0], posinf=POLICY_MAP_HEIGHT_CLAMP[0], neginf=POLICY_MAP_HEIGHT_CLAMP[0])
    if noise_std > 0.0:
        z_rel = z_rel + torch.randn_like(z_rel) * float(noise_std)
    z_rel = z_rel.clamp(POLICY_MAP_HEIGHT_CLAMP[0], POLICY_MAP_HEIGHT_CLAMP[1]).view(-1, length, width, 1)
    coords = coord_xy.to(device=z_rel.device, dtype=z_rel.dtype).expand(z_rel.shape[0], -1, -1, -1)
    return torch.cat([coords, z_rel], dim=-1)


def teacher_mapping_obs(
    env,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    noise_std: float = 0.0,
    enable_noise: bool = True,
    max_z_noise_m: float = TEACHER_MAP_NOISE_MAX_M,
    max_xy_noise_m: float = TEACHER_MAP_XY_NOISE_M,
    drift_xy_m: float = TEACHER_MAP_DRIFT_XY_M,
    curriculum_steps: int = TEACHER_MAP_NOISE_CURRICULUM_STEPS,
) -> torch.Tensor:
    """Teacher 3-channel map ``[x_norm, y_norm, z_rel]`` with official AME-2 noise curriculum & per-episode XY drift."""
    clean = elevation_map_from_scanner(env, sensor_cfg, noise_std=noise_std)
    if not enable_noise:
        return clean

    n = clean.shape[0]
    dev = clean.device
    drift_tensor = None
    if float(drift_xy_m) > 0.0:
        buf = getattr(env, "_thunder_vision_teacher_map_drift_xy", None)
        if buf is None or buf.shape != (n, 2) or buf.device != dev:
            buf = (2.0 * torch.rand((n, 2), device=dev, dtype=clean.dtype) - 1.0) * float(drift_xy_m)
            env._thunder_vision_teacher_map_drift_xy = buf
        else:
            reset_m = env.episode_length_buf == 0
            if bool(reset_m.any()):
                k = int(reset_m.sum().item())
                buf[reset_m] = (2.0 * torch.rand((k, 2), device=dev, dtype=clean.dtype) - 1.0) * float(drift_xy_m)
        drift_tensor = buf

    coords, z_grid = apply_teacher_map_drift_and_noise(
        clean[..., :2],
        clean[..., 2:3],
        step_counter=int(getattr(env, "common_step_counter", 0)),
        drift_xy_m=drift_tensor,
        max_z_noise_m=max_z_noise_m,
        max_xy_noise_m=max_xy_noise_m,
        curriculum_steps=curriculum_steps,
    )
    return torch.cat([coords, z_grid], dim=-1)


def critic_mapping_obs(
    env,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
) -> torch.Tensor:
    return elevation_map_from_scanner(env, sensor_cfg, noise_std=0.0)


class StudentPropHistTerm(ManagerTermBase):
    """20-step LSIO student proprioception history ``(N, 20, 50)`` with IMU tilt bias, noise & sensor delay."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        params = cfg.params or {}
        self.hist_len = int(params.get("hist_len", VISION_STUDENT_HIST_LEN))
        self.max_delay = int(params.get("max_delay_steps", OBS_DELAY_MAX_STEPS))
        self.imu_tilt_bias_rad = float(params.get("imu_tilt_bias_rad", IMU_TILT_BIAS_RAD))
        self.enable_corruption = bool(params.get("enable_corruption", True))

        n = env.num_envs
        dev = env.device
        self._buf = torch.zeros((n, self.hist_len, VISION_STUDENT_HIST_STEP_DIM), device=dev, dtype=torch.float32)
        self._delay_buf = torch.zeros((n, self.max_delay + 1, 34), device=dev, dtype=torch.float32)
        self._lags = torch.zeros((n,), device=dev, dtype=torch.long)
        self._step_cnt = torch.zeros((n,), device=dev, dtype=torch.long)
        self._roll_bias = torch.zeros((n,), device=dev, dtype=torch.float32)
        self._pitch_bias = torch.zeros((n,), device=dev, dtype=torch.float32)
        self._env_aranges = torch.arange(n, device=dev, dtype=torch.long)
        self._noise_amp = torch.tensor(
            [0.20] * 3 + [0.05] * 3 + [0.03] * 12 + [2.0] * 16 + [0.0] * 16,
            device=dev,
            dtype=torch.float32,
        )
        self._scale = torch.tensor(
            [0.25] * 3 + [1.0] * 15 + [0.05] * 16 + [1.0] * 16,
            device=dev,
            dtype=torch.float32,
        )
        self._last_step = -1
        self.reset(None)

    def reset(self, env_ids=None) -> None:
        idx = slice(None) if env_ids is None else env_ids
        if not isinstance(idx, slice) and len(idx) == 0:
            return
        self._buf[idx] = 0.0
        self._delay_buf[idx] = 0.0
        self._step_cnt[idx] = 0
        count = self._buf.shape[0] if isinstance(idx, slice) else len(idx)
        if self.enable_corruption and self.max_delay > 0:
            self._lags[idx] = torch.randint(0, self.max_delay + 1, (count,), device=self._buf.device)
        else:
            self._lags[idx] = 0
        if self.enable_corruption and self.imu_tilt_bias_rad > 0.0:
            self._roll_bias[idx] = (2.0 * torch.rand(count, device=self._buf.device) - 1.0) * self.imu_tilt_bias_rad
            self._pitch_bias[idx] = (2.0 * torch.rand(count, device=self._buf.device) - 1.0) * self.imu_tilt_bias_rad
        else:
            self._roll_bias[idx] = 0.0
            self._pitch_bias[idx] = 0.0

    def __call__(
        self,
        env,
        hist_len: int = VISION_STUDENT_HIST_LEN,
        max_delay_steps: int = OBS_DELAY_MAX_STEPS,
        imu_tilt_bias_rad: float = IMU_TILT_BIAS_RAD,
        enable_corruption: bool = True,
    ) -> torch.Tensor:
        del hist_len, max_delay_steps, imu_tilt_bias_rad, enable_corruption
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._buf

        robot = env.scene["robot"]
        ids = _joint_ids(env)
        ang = tensor(robot.data.root_ang_vel_b)
        grav = tensor(robot.data.projected_gravity_b)
        leg_q = (tensor(robot.data.joint_pos) - tensor(robot.data.default_joint_pos))[:, ids[:12]]
        dq = (tensor(robot.data.joint_vel) - tensor(robot.data.default_joint_vel))[:, ids]
        act = env.action_manager.action

        raw_sensors = torch.cat([ang, grav, leg_q, dq], dim=-1)  # 34 dims
        if self.enable_corruption and self.max_delay > 0:
            self._delay_buf[:, :-1] = self._delay_buf[:, 1:].clone()
            self._delay_buf[:, -1] = raw_sensors
            eff_lag = torch.minimum(self._lags, self._step_cnt)
            slot = self.max_delay - eff_lag
            delayed_sensors = self._delay_buf[self._env_aranges, slot]
            self._step_cnt.add_(1)
        else:
            delayed_sensors = raw_sensors

        if self.enable_corruption and self.imu_tilt_bias_rad > 0.0:
            biased_grav = apply_gravity_tilt_bias(delayed_sensors[:, 3:6], self._roll_bias, self._pitch_bias)
            delayed_sensors = torch.cat([delayed_sensors[:, :3], biased_grav, delayed_sensors[:, 6:]], dim=-1)

        raw_frame = torch.cat([delayed_sensors, act], dim=-1)  # 50 dims
        if self.enable_corruption:
            raw_frame = raw_frame + (2.0 * torch.rand_like(raw_frame) - 1.0) * self._noise_amp
        frame = raw_frame.clamp(-100.0, 100.0) * self._scale

        # First step after reset fills history with current initial frame to avoid zero-shock transient
        is_first = (self._buf.abs().sum(dim=(1, 2)) == 0.0)
        self._buf[:, :-1] = self._buf[:, 1:].clone()
        self._buf[:, -1] = frame
        if bool(is_first.any()):
            self._buf[is_first] = frame[is_first].unsqueeze(1).expand(-1, self.hist_len, -1)
        self._last_step = step
        return self._buf


def student_cmds_obs(env) -> torch.Tensor:
    """Current joystick velocity command ``(N, 3)`` = ``[vx, vy, wz]``."""
    return env.command_manager.get_command("base_velocity").clamp(-100.0, 100.0)


def neural_map_obs(
    env,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("neural_map"),
) -> torch.Tensor:
    """Student 4-channel AME-2 neural map ``(N, 36, 17, 4)`` = ``[x_norm, y_norm, z_rel, var]``."""
    return env.scene.sensors[sensor_cfg.name].data


def critic_prop_obs(env) -> torch.Tensor:
    """Privileged clean critic proprioception ``(N, 118)``."""
    robot = env.scene["robot"]
    ids = _joint_ids(env)
    if not hasattr(env, "_thunder_vision_mat_reader"):
        env._thunder_vision_mat_reader = NewtonWheelMaterial(env)
    base_56 = teacher_prop_obs(env, enable_noise=False)
    kp, kd = actuator_ratios(robot, ids)
    mat = env._thunder_vision_mat_reader.read()
    is_reset = (env.episode_length_buf == 0).unsqueeze(-1)
    acc = torch.where(is_reset, 0.0, tensor(robot.data.joint_acc)[:, ids] * 0.005).clamp(-10.0, 10.0)
    torque = torch.where(is_reset, 0.0, tensor(robot.actuators.applied_effort)[:, ids] * 0.01).clamp(-10.0, 10.0)
    out = torch.cat([base_56, kp, kd, mat, acc, torque], dim=-1)
    if out.shape[-1] != VISION_CRITIC_PROP_DIM:
        raise RuntimeError(f"Expected critic_prop dim {VISION_CRITIC_PROP_DIM}, got {out.shape[-1]}")
    return out


def critic_contacts_obs(
    env,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    force_threshold: float = 5.0,
) -> torch.Tensor:
    """All-link 17-body binary contact state ``(N, 17)`` gating the AME-2 Asymmetric MoE Critic."""
    sensor = env.scene.sensors[sensor_cfg.name]
    body_ids = _contact_body_ids(env, sensor)
    forces = tensor(sensor.data.net_normal_forces_w)[:, body_ids]
    f_mag = torch.linalg.norm(forces, dim=-1)
    out = (f_mag > float(force_threshold)).to(dtype=forces.dtype)
    if out.shape[-1] != VISION_CRITIC_CONTACT_DIM:
        raise RuntimeError(f"Expected critic_contacts dim {VISION_CRITIC_CONTACT_DIM}, got {out.shape[-1]}")
    return out
