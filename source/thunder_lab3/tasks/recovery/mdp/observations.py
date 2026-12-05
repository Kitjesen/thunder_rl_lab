"""Observations for Thunder-Recovery-v0: 50-D blind student frame (x10=500) and 335-D FR-Net privileged critic."""
from __future__ import annotations

import torch
from isaaclab.managers import ManagerTermBase

from thunder_lab3.tasks.thunder.mdp.observations import NewtonWheelMaterial
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, WHEEL_BODIES, normalized_features
from ..config import (
    RECOVERY_BODY_CONTACT_NAMES,
    RECOVERY_BODY_CONTACT_THRESHOLD_N,
    RECOVERY_CRITIC_DIM,
    RECOVERY_ENCODER_ZERO_BIAS_RAD,
    RECOVERY_FRAME_DIM,
    RECOVERY_GYRO_BIAS_RAD_S,
    RECOVERY_HEIGHT_SCAN_DIM,
    RECOVERY_IMU_TILT_BIAS_RAD,
    RECOVERY_NOMINAL_MASSES_KG,
    RECOVERY_THIGH_CALF_BODY_NAMES,
    RECOVERY_WHEEL_CONTACT_THRESHOLD_N,
    RECOVERY_WHEEL_KD_NOMINAL,
    apply_gravity_tilt_bias_3d,
)


def _joint_ids(env):
    cached = getattr(env, "_recovery_joint_order_t", None)
    if cached is None:
        robot = env.scene["robot"]
        ids = [robot.joint_names.index(n) for n in JOINTS]
        dev = robot.data.joint_pos.torch.device
        env._recovery_joint_order = ids
        env._recovery_joint_order_leg_t = torch.tensor(ids[:12], dtype=torch.long, device=dev)
        env._recovery_joint_order_t = torch.tensor(ids, dtype=torch.long, device=dev)
        cached = env._recovery_joint_order_t
    return cached


def _recovery_actuator_ratios(robot) -> tuple[torch.Tensor, torch.Tensor]:
    kp_src = robot.data.joint_pos.torch
    cache = getattr(robot, "_recovery_actuator_order_cache", None)
    if cache is None or cache[0] != (kp_src.device, kp_src.dtype):
        gain_order = [
            robot.joint_names.index(f"{leg}_{kind}_joint")
            for kind in ("hip", "thigh", "calf", "foot")
            for leg in ("fr", "fl", "rr", "rl")
        ]
        leg_order_t = torch.tensor(gain_order[:12], dtype=torch.long, device=kp_src.device)
        all_order_t = torch.tensor(gain_order, dtype=torch.long, device=kp_src.device)
        normalizer = torch.tensor(
            [6.93] * 12 + [RECOVERY_WHEEL_KD_NOMINAL] * 4,
            device=kp_src.device,
            dtype=kp_src.dtype,
        )
        act_list = [
            (
                act.joint_indices
                if isinstance(act.joint_indices, slice)
                else torch.as_tensor(act.joint_indices, dtype=torch.long, device=kp_src.device),
                act,
            )
            for act in robot.actuators.values()
        ]
        cache = ((kp_src.device, kp_src.dtype), leg_order_t, all_order_t, normalizer, act_list)
        robot._recovery_actuator_order_cache = cache
    _, leg_order_t, all_order_t, normalizer, act_list = cache
    kp = torch.zeros_like(kp_src)
    kd = torch.zeros_like(kp)
    for j_idx, actuator in act_list:
        kp[:, j_idx] = actuator.stiffness
        kd[:, j_idx] = actuator.damping
    return (kp[:, leg_order_t] / 90.0).clamp(0.0, 3.0), (kd[:, all_order_t] / normalizer).clamp(0.0, 3.0)


def _cached_body_mass_ratios(env) -> torch.Tensor:
    """FR-Net 4-D normalized body mass distribution [base, hip, thigh, calf] (cached after startup DR)."""
    cached = getattr(env, "_recovery_body_mass_ratios", None)
    if cached is not None:
        return cached
    robot = env.scene["robot"]
    dev = robot.data.joint_pos.torch.device
    dtype = robot.data.joint_pos.torch.dtype
    n = env.num_envs
    masses = None
    # Try Newton root view attribute first, then Isaac Lab default_mass / physx view
    try:
        import warp as wp

        model = env.sim.physics_manager.get_model()
        view = robot._root_view
        bm = wp.to_torch(view.get_attribute("body_mass", model))
        if bm.ndim == 2 and bm.shape[0] == n:
            masses = bm.to(device=dev, dtype=dtype)
    except Exception:
        masses = None
    if masses is None:
        dm = getattr(robot.data, "default_mass", None)
        if dm is not None:
            t = dm.torch if hasattr(dm, "torch") else dm
            if isinstance(t, torch.Tensor) and t.ndim == 2 and t.shape[0] == n:
                masses = t.to(device=dev, dtype=dtype)
    if masses is None:
        out = torch.ones((n, 4), device=dev, dtype=dtype)
    else:
        bnames = list(robot.body_names)
        base_id = bnames.index("base_link")
        hip_ids = [bnames.index(x) for x in RECOVERY_BODY_CONTACT_NAMES[1:5]]
        thigh_ids = [bnames.index(x) for x in RECOVERY_BODY_CONTACT_NAMES[5:9]]
        calf_ids = [bnames.index(x) for x in RECOVERY_BODY_CONTACT_NAMES[9:13]]
        m_base = masses[:, base_id] / RECOVERY_NOMINAL_MASSES_KG[0]
        m_hip = masses[:, hip_ids].mean(dim=1) / RECOVERY_NOMINAL_MASSES_KG[1]
        m_thigh = masses[:, thigh_ids].mean(dim=1) / RECOVERY_NOMINAL_MASSES_KG[2]
        m_calf = masses[:, calf_ids].mean(dim=1) / RECOVERY_NOMINAL_MASSES_KG[3]
        out = torch.stack((m_base, m_hip, m_thigh, m_calf), dim=-1).clamp(0.5, 1.8)
    env._recovery_body_mass_ratios = out
    return out


def _policy_raw_inputs(env):
    robot = env.scene["robot"]
    ids = _joint_ids(env)
    return (
        robot.data.root_ang_vel_b.torch,
        robot.data.projected_gravity_b.torch,
        (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch)[:, env._recovery_joint_order_leg_t],
        (robot.data.joint_vel.torch - robot.data.default_joint_vel.torch)[:, ids],
        env.action_manager.action,
    )


def recovery_policy_tensor_frame(
    angular_velocity: torch.Tensor,
    gravity: torch.Tensor,
    relative_legs: torch.Tensor,
    relative_velocities: torch.Tensor,
    actions: torch.Tensor,
) -> torch.Tensor:
    """50 values: omega*0.25 (3), gravity (3), leg q (12), joint dq*0.05 (16), prev action (16)."""
    out = torch.cat(
        (
            angular_velocity.clamp(-100.0, 100.0) * 0.25,
            gravity.clamp(-100.0, 100.0),
            relative_legs.clamp(-100.0, 100.0),
            relative_velocities.clamp(-100.0, 100.0) * 0.05,
            actions.clamp(-100.0, 100.0),
        ),
        dim=-1,
    )
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def recovery_policy_frame(env) -> torch.Tensor:
    return recovery_policy_tensor_frame(*_policy_raw_inputs(env))


class _SharedRecoveryNoise:
    """Branchless per-step sensor noise + per-episode 3D IMU, gyro drift, and encoder zero biases."""

    def __init__(
        self,
        imu_tilt_bias_rad: float = RECOVERY_IMU_TILT_BIAS_RAD,
        gyro_bias_rad_s: float = RECOVERY_GYRO_BIAS_RAD_S,
        encoder_zero_bias_rad: float = RECOVERY_ENCODER_ZERO_BIAS_RAD,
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
        if raw.ndim != 2 or raw.shape[1] != RECOVERY_FRAME_DIM:
            raise ValueError(f"Expected (N, {RECOVERY_FRAME_DIM}) raw recovery frame, got {tuple(raw.shape)}")
        if self.sample is None:
            self.sample = torch.zeros_like(raw)
            self.valid = torch.zeros(len(raw), dtype=torch.bool, device=raw.device)
            self.imu_roll_bias = torch.zeros(len(raw), dtype=raw.dtype, device=raw.device)
            self.imu_pitch_bias = torch.zeros(len(raw), dtype=raw.dtype, device=raw.device)
            self.imu_yaw_bias = torch.zeros(len(raw), dtype=raw.dtype, device=raw.device)
            self.gyro_bias = torch.zeros((len(raw), 3), dtype=raw.dtype, device=raw.device)
            self.encoder_bias = torch.zeros((len(raw), 12), dtype=raw.dtype, device=raw.device)
            self.bias_valid = torch.zeros(len(raw), dtype=torch.bool, device=raw.device)
            self._amplitude = raw.new_tensor([0.2] * 3 + [0.05] * 3 + [0.03] * 12 + [2.0] * 16 + [0.0] * 16)
            self._scale = raw.new_tensor([0.25] * 3 + [1.0] * 3 + [1.0] * 12 + [0.05] * 16 + [1.0] * 16)
            self._bias_dirty = True
            self._sample_dirty = True
        if self._bias_dirty:
            refresh_bias = ~self.bias_valid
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
            biased[:, 6:18] = biased[:, 6:18] + self.encoder_bias
        out = (biased + self.sample).clamp(-100.0, 100.0) * self._scale
        return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class NoisyRecoveryFrame(ManagerTermBase):
    """Consistent 50-D current + history actor observation term."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not hasattr(env, "_thunder_recovery_frame_noise"):
            env._thunder_recovery_frame_noise = _SharedRecoveryNoise(
                imu_tilt_bias_rad=float(getattr(env.cfg, "recovery_imu_tilt_bias_rad", RECOVERY_IMU_TILT_BIAS_RAD)),
                gyro_bias_rad_s=float(getattr(env.cfg, "recovery_gyro_bias_rad_s", RECOVERY_GYRO_BIAS_RAD_S)),
                encoder_zero_bias_rad=float(getattr(env.cfg, "recovery_encoder_zero_bias_rad", RECOVERY_ENCODER_ZERO_BIAS_RAD)),
            )
        self.state = env._thunder_recovery_frame_noise

    def reset(self, env_ids=None):
        self.state.reset(env_ids)

    def __call__(self, env):
        observations = env.cfg.observations
        enabled = observations.policy.enable_corruption
        if enabled != observations.single_obs.enable_corruption:
            raise ValueError("Recovery policy and single_obs must use identical corruption settings")
        if not enabled:
            return recovery_policy_frame(env)
        step = int(env.common_step_counter)
        robot = env.scene["robot"]
        sig = (
            step,
            self.state._reset_generation,
            robot.data.root_ang_vel_b.torch._version,
            robot.data.projected_gravity_b.torch._version,
            robot.data.joint_pos.torch._version,
            robot.data.joint_vel.torch._version,
            env.action_manager.action._version,
        )
        cached = getattr(env, "_thunder_recovery_frame_out_cache", None)
        if cached is not None and cached[0] == sig:
            return cached[1]
        raw = torch.cat(_policy_raw_inputs(env), dim=-1)
        out = self.state.apply(raw, step)
        env._thunder_recovery_frame_out_cache = (sig, out)
        return out


def _sensor_index_cache(env):
    cached = getattr(env, "_recovery_sensor_indices", None)
    if cached is None:
        sensor = env.scene["contact_forces"]
        dev = env.scene["robot"].data.joint_pos.torch.device
        bnames = list(sensor.body_names)
        wheel_ids = torch.tensor([bnames.index(n) for n in WHEEL_BODIES], dtype=torch.long, device=dev)
        body13_ids = torch.tensor([bnames.index(n) for n in RECOVERY_BODY_CONTACT_NAMES], dtype=torch.long, device=dev)
        tc8_ids = torch.tensor([bnames.index(n) for n in RECOVERY_THIGH_CALF_BODY_NAMES], dtype=torch.long, device=dev)
        base_id = bnames.index("base_link")
        cached = (wheel_ids, body13_ids, tc8_ids, base_id)
        env._recovery_sensor_indices = cached
    return cached


def recovery_critic_frame(env) -> torch.Tensor:
    """335-D privileged teacher/critic frame combining FR-Net Mass-Contact + 187-ray terrain + actuators."""
    robot = env.scene["robot"]
    ids = _joint_ids(env)
    sensor = env.scene["contact_forces"]
    wheel_ids, body13_ids, tc8_ids, base_id = _sensor_index_cache(env)
    if not hasattr(env, "_recovery_material_reader"):
        env._recovery_material_reader = NewtonWheelMaterial(env)

    core = torch.cat(
        (
            robot.data.root_lin_vel_b.torch,
            robot.data.root_ang_vel_b.torch,
            robot.data.projected_gravity_b.torch,
            (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch)[:, env._recovery_joint_order_leg_t],
            (robot.data.joint_vel.torch - robot.data.default_joint_vel.torch)[:, ids],
            env.action_manager.action,
        ),
        dim=-1,
    ).clamp(-100.0, 100.0)

    # Local 187-ray terrain height scan (finite-safe when rays graze border)
    scanner = env.scene["height_scanner"]
    base_z = scanner.data.pos_w.torch[:, 2:3]
    hits_z = scanner.data.ray_hits_w.torch[..., 2]
    finite = torch.isfinite(hits_z)
    safe_hits = torch.where(finite, hits_z, base_z - 0.5)
    height_scan = (base_z - safe_hits - 0.5).clamp(-1.0, 1.0)
    if height_scan.shape[1] != RECOVERY_HEIGHT_SCAN_DIM:
        raise RuntimeError(f"Expected {RECOVERY_HEIGHT_SCAN_DIM} height rays, got {height_scan.shape[1]}")

    # Center ground estimate directly beneath base_link (center ray index 93 of 17x11 grid)
    center_ray = RECOVERY_HEIGHT_SCAN_DIM // 2
    center_ground_z = torch.where(finite[:, center_ray : center_ray + 1], safe_hits[:, center_ray : center_ray + 1], safe_hits.mean(dim=1, keepdim=True))
    base_height_rel = (robot.data.root_pos_w.torch[:, 2:3] - center_ground_z).clamp(-0.5, 1.5)

    mass_ratios = _cached_body_mass_ratios(env)
    kp, kd = _recovery_actuator_ratios(robot)
    mat = env._recovery_material_reader.read(check_finite=False)

    forces_all_w = sensor.data.net_normal_forces_w.torch
    wheel_forces_w = forces_all_w[:, wheel_ids]
    privileged = normalized_features(
        robot.data.joint_acc.torch[:, ids],
        robot.actuators.applied_effort.torch[:, ids],
        wheel_forces_w,
        env.episode_length_buf == 0,
        check_finite=False,
    )
    wheel_flags = (torch.linalg.vector_norm(wheel_forces_w, dim=-1) > RECOVERY_WHEEL_CONTACT_THRESHOLD_N).float()

    # FR-Net 13-body contact states (base + 4 hips + 4 thighs + 4 calves)
    body13_forces = forces_all_w[:, body13_ids]
    body13_flags = (torch.linalg.vector_norm(body13_forces, dim=-1) > RECOVERY_BODY_CONTACT_THRESHOLD_N).float()

    # FR-Net per-leg horizontal shear force norm (thigh + calf)
    tc8_xy = torch.linalg.vector_norm(forces_all_w[:, tc8_ids, :2], dim=-1)  # (N, 8): 4 thighs then 4 calves
    leg_horiz_shear = ((tc8_xy[:, :4] + tc8_xy[:, 4:8]) * 0.002).clamp(0.0, 10.0)

    # Base / top-LiDAR impact & exposure summary (3-D, L/R invariant)
    f_base = forces_all_w[:, base_id, :]
    f_base_norm = (torch.linalg.vector_norm(f_base, dim=-1, keepdim=True) * 0.001).clamp(0.0, 10.0)
    f_base_xy = (torch.linalg.vector_norm(f_base[:, :2], dim=-1, keepdim=True) * 0.001).clamp(0.0, 10.0)
    lidar2_exposure = robot.data.projected_gravity_b.torch[:, 2:3].clamp(0.0, 1.0)
    base_summary = torch.cat((f_base_norm, f_base_xy, lidar2_exposure), dim=-1)

    result = torch.cat(
        (
            core,
            height_scan,
            base_height_rel,
            mass_ratios,
            kp,
            kd,
            mat,
            privileged,
            wheel_flags,
            body13_flags,
            leg_horiz_shear,
            base_summary,
        ),
        dim=-1,
    )
    if result.shape != (env.num_envs, RECOVERY_CRITIC_DIM):
        raise RuntimeError(f"Expected recovery critic [N,{RECOVERY_CRITIC_DIM}], got {tuple(result.shape)}")
    return torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
