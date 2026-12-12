"""Real Newton 53/309 observations with explicit material-schema change."""
import torch
from isaaclab.managers import ManagerTermBase

from ..config import (
    GYRO_BIAS_RAD_S,
    GYRO_NOISE_XYZ_RAD_S,
    IMU_GRAVITY_LPF_MAX_MS,
    IMU_TILT_BIAS_RAD,
    apply_gravity_tilt_bias,
)
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, LEG_JOINTS, WHEEL_BODIES, normalized_features


def _ids(env):
    if not hasattr(env, "_newpose_joint_order"):
        env._newpose_joint_order = [env.scene["robot"].joint_names.index(n) for n in JOINTS]
    return env._newpose_joint_order


def policy_frame(env):
    return policy_tensor_frame(*_policy_inputs(env))


def _policy_inputs(env):
    robot = env.scene["robot"]
    ids = _ids(env)
    return (robot.data.root_ang_vel_b.torch, robot.data.projected_gravity_b.torch,
        env.command_manager.get_command("base_velocity"),
        (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch)[:, ids[:12]],
        (robot.data.joint_vel.torch - robot.data.default_joint_vel.torch)[:, ids], env.action_manager.action)


def policy_tensor_frame(angular_velocity, gravity, commands, relative_legs, relative_velocities, actions):
    """53 values: body omega 3, gravity 3, command 3, leg q 12, joint dq 16, previous action 16."""
    # Preserve the old reference contract: observation terms are clipped before scaling.
    return torch.cat(tuple(value.clamp(-100,100) * scale for value, scale in (
        (angular_velocity,.25),(gravity,1.),(commands,1.),(relative_legs,1.),
        (relative_velocities,.05),(actions,1.))), dim=-1)


_SENSOR_FRAME_INDICES = (0, 1, 2, 3, 4, 5, *range(9, 37))


class _SharedFrameNoise:
    """Shared sensor-only delay, sensor noise, and per-episode IMU tilt bias across actor groups.

    Guarantees ``single_obs`` and the newest frame of ``policy`` history are bit-identical
    every step, while keeping host-side ``cmd_vel`` [6:9] and ``last_action`` [37:53] undelayed.
    Uses cached GPU constant tensors and branchless/dirty-flagged updates (zero CUDA syncs on normal steps).
    """
    def __init__(
        self,
        imu_tilt_bias_rad=IMU_TILT_BIAS_RAD,
        max_delay_steps: int = 0,
        gyro_bias_rad_s: float = GYRO_BIAS_RAD_S,
        gyro_noise_xyz: tuple[float, float, float] = GYRO_NOISE_XYZ_RAD_S,
        gravity_lpf_max_ms: float = 0.0,
        gravity_lpf_dt_s: float = 0.02,
    ):
        if int(max_delay_steps) < 0:
            raise ValueError(f"max_delay_steps must be non-negative, got {max_delay_steps!r}")
        if float(gravity_lpf_max_ms) < 0.0:
            raise ValueError(f"gravity_lpf_max_ms must be non-negative, got {gravity_lpf_max_ms!r}")
        self.sample = None
        self.valid = None
        self.step = None
        self.imu_tilt_bias_rad = float(imu_tilt_bias_rad)
        self.gyro_bias_rad_s = float(gyro_bias_rad_s)
        self.gyro_noise_xyz = tuple(float(v) for v in gyro_noise_xyz)
        self.gravity_lpf_max_ms = float(gravity_lpf_max_ms)
        self.gravity_lpf_dt_s = float(gravity_lpf_dt_s)
        self.imu_roll_bias = None
        self.imu_pitch_bias = None
        self.gyro_bias = None
        self.gravity_lpf_alpha = None
        self.gravity_lpf_state = None
        self.gravity_lpf_init = None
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

    def set_sensor_lags(self, lags: torch.Tensor) -> None:
        if self.max_delay_steps == 0:
            return
        if self.sensor_lags is None:
            raise RuntimeError("Call apply() once before setting deterministic sensor lags")
        if lags.shape != self.sensor_lags.shape:
            raise ValueError(f"Expected lags shape {tuple(self.sensor_lags.shape)}, got {tuple(lags.shape)}")
        self.sensor_lags.copy_(lags.to(device=self.sensor_lags.device, dtype=torch.long).clamp(0, self.max_delay_steps))
        self.delay_valid.fill_(True)
        self._delay_dirty = False

    def reset(self, env_ids=None):
        idx = slice(None) if env_ids is None else env_ids
        if not isinstance(idx, slice) and len(idx) == 0:
            return
        if self.valid is not None:
            self.valid[idx] = False
        if self.bias_valid is not None:
            self.bias_valid[idx] = False
            self._bias_dirty = True
        if self.gravity_lpf_init is not None:
            self.gravity_lpf_init[idx] = False
            self.gravity_lpf_state[idx] = 0.0
        if self.delay_valid is not None:
            self.delay_valid[idx] = False
            self.sensor_step_count[idx] = 0
            self.sensor_history[idx] = 0.0
            self._delay_dirty = True
        if isinstance(idx, slice) and idx == slice(None):
            self._all_refresh = True

    def apply(self, raw, step):
        if raw.ndim != 2 or raw.shape[1] != 53:
            raise ValueError("Expected one unscaled 53-value Thunder frame per environment")
        n = len(raw)
        if self.sample is None:
            self.sample = torch.zeros_like(raw)
            self.valid = torch.zeros(n, dtype=torch.bool, device=raw.device)
            self.imu_roll_bias = torch.zeros(n, dtype=raw.dtype, device=raw.device)
            self.imu_pitch_bias = torch.zeros(n, dtype=raw.dtype, device=raw.device)
            self.gyro_bias = torch.zeros((n, 3), dtype=raw.dtype, device=raw.device)
            if self.gravity_lpf_max_ms > 0.0:
                self.gravity_lpf_alpha = torch.ones((n, 1), dtype=raw.dtype, device=raw.device)
                self.gravity_lpf_state = torch.zeros((n, 3), dtype=raw.dtype, device=raw.device)
                self.gravity_lpf_init = torch.zeros(n, dtype=torch.bool, device=raw.device)
            self.bias_valid = torch.zeros(n, dtype=torch.bool, device=raw.device)
            self._amplitude = raw.new_tensor(
                list(self.gyro_noise_xyz) + [.05]*3 + [0.]*3 + [.03]*12 + [2.]*16 + [0.]*16
            )
            self._scale = raw.new_tensor([.25]*3 + [1.]*18 + [.05]*16 + [1.]*16)
            self._work_buf = torch.empty_like(raw)
            self._bias_dirty = True
            self._all_refresh = True
            if self.max_delay_steps > 0:
                self._sensor_idx = torch.tensor(_SENSOR_FRAME_INDICES, dtype=torch.long, device=raw.device)
                self._env_aranges = torch.arange(n, dtype=torch.long, device=raw.device)
                n_sens = len(_SENSOR_FRAME_INDICES)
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
            if self.gravity_lpf_max_ms > 0.0:
                tau_s = torch.rand((n, 1), dtype=raw.dtype, device=raw.device) * (self.gravity_lpf_max_ms * 1.0e-3)
                new_alpha = self.gravity_lpf_dt_s / (tau_s + self.gravity_lpf_dt_s)
                self.gravity_lpf_alpha.copy_(torch.where(refresh_bias.unsqueeze(1), new_alpha, self.gravity_lpf_alpha))
            self.bias_valid.fill_(True)
            self._bias_dirty = False

        new_step = self.step != step
        if new_step:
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
                self.current_delayed_sensor.copy_(self.sensor_history[self._env_aranges, slot])
                self.sensor_step_count.add_(1)
            if self.gravity_lpf_max_ms > 0.0:
                g_in = self.current_delayed_sensor[:, 3:6] if self.max_delay_steps > 0 else raw[:, 3:6]
                blended = (1.0 - self.gravity_lpf_alpha) * self.gravity_lpf_state + self.gravity_lpf_alpha * g_in
                blended = blended / blended.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
                self.gravity_lpf_state.copy_(torch.where(self.gravity_lpf_init.unsqueeze(1), blended, g_in))
                self.gravity_lpf_init.fill_(True)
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
                if self.gravity_lpf_max_ms > 0.0:
                    g_in = self.current_delayed_sensor[r_ids, 3:6] if self.max_delay_steps > 0 else raw[r_ids, 3:6]
                    a = self.gravity_lpf_alpha[r_ids]
                    blended = (1.0 - a) * self.gravity_lpf_state[r_ids] + a * g_in
                    blended = blended / blended.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
                    self.gravity_lpf_state[r_ids] = torch.where(
                        self.gravity_lpf_init[r_ids].unsqueeze(1), blended, g_in
                    )
                    self.gravity_lpf_init[r_ids] = True
                self.sample[r_ids] = (2.0 * torch.rand((len(r_ids), 53), dtype=raw.dtype, device=raw.device) - 1.0) * self._amplitude
                self.valid[r_ids] = True

        self._work_buf.copy_(raw)
        if self.max_delay_steps > 0:
            self._work_buf[:, self._sensor_idx] = self.current_delayed_sensor
        if self.gravity_lpf_max_ms > 0.0:
            self._work_buf[:, 3:6] = self.gravity_lpf_state
        if self.imu_tilt_bias_rad > 0.0:
            self._work_buf[:, 3:6] = apply_gravity_tilt_bias(
                self._work_buf[:, 3:6], self.imu_roll_bias, self.imu_pitch_bias
            )
        if self.gyro_bias_rad_s > 0.0:
            self._work_buf[:, 0:3] = self._work_buf[:, 0:3] + self.gyro_bias
        return (self._work_buf + self.sample).clamp(-100.0, 100.0) * self._scale


class NoisyPolicyFrame(ManagerTermBase):
    """Fresh actor term with consistent current/history delay, noise, and partial reset.

    Use this class for both policy.frame and single_obs.frame. Their corruption
    and max_delay_steps flags must agree; disabling corruption also disables this
    term's noise and delay. Delaying sensors here (instead of separate ObservationTermCfg
    delay buffers) preserves ``single_obs == policy[:, -53:]`` while leaving host-known
    ``cmd_vel`` and ``last_action`` undelayed.
    The critic continues to call critic_frame directly and remains clean.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        params = getattr(cfg, "params", None) or {}
        raw_delay = params.get("max_delay_steps", 0)
        max_delay_steps = 0 if raw_delay is None else int(raw_delay)
        raw_lpf = params.get("gravity_lpf_max_ms", 0.0)
        gravity_lpf_max_ms = 0.0 if raw_lpf is None else float(raw_lpf)
        if not hasattr(env, "_thunder_policy_frame_noise"):
            env._thunder_policy_frame_noise = _SharedFrameNoise(
                max_delay_steps=max_delay_steps,
                gravity_lpf_max_ms=gravity_lpf_max_ms,
            )
        elif (
            env._thunder_policy_frame_noise.max_delay_steps != max_delay_steps
            or abs(env._thunder_policy_frame_noise.gravity_lpf_max_ms - gravity_lpf_max_ms) > 1.0e-6
        ):
            raise ValueError(
                "Thunder policy and single_obs must use identical max_delay_steps and gravity_lpf_max_ms "
                f"({(env._thunder_policy_frame_noise.max_delay_steps, env._thunder_policy_frame_noise.gravity_lpf_max_ms)} "
                f"!= {(max_delay_steps, gravity_lpf_max_ms)})"
            )
        self.state = env._thunder_policy_frame_noise

    def reset(self, env_ids=None):
        self.state.reset(env_ids)

    def __call__(self, env, max_delay_steps: int | None = None, gravity_lpf_max_ms: float | None = None):
        observations = env.cfg.observations
        enabled = observations.policy.enable_corruption
        if enabled != observations.single_obs.enable_corruption:
            raise ValueError("Thunder policy and single_obs must use identical corruption settings")
        if max_delay_steps is not None and int(max_delay_steps) != self.state.max_delay_steps:
            raise ValueError(
                f"Observation max_delay_steps changed dynamically ({self.state.max_delay_steps} -> {max_delay_steps})"
            )
        if gravity_lpf_max_ms is not None and abs(float(gravity_lpf_max_ms) - self.state.gravity_lpf_max_ms) > 1.0e-6:
            raise ValueError(
                f"Observation gravity_lpf_max_ms changed dynamically ({self.state.gravity_lpf_max_ms} -> {gravity_lpf_max_ms})"
            )
        if not enabled:
            return policy_frame(env)
        raw = torch.cat(_policy_inputs(env), dim=-1)
        # Physically consistent encoder zero-offset: when action offset = q_default - e,
        # real firmware measures q_enc = q_true + e, so rel_q_obs shifts by e = q_default - _offset.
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
                raw[:, 9:21] = raw[:, 9:21] + (default_leg - offset.to(device=raw.device, dtype=raw.dtype))
        return self.state.apply(raw, int(env.common_step_counter))


def actuator_ratios(robot, canonical):
    # Explicit PD stores gains in its actuator, while implicit gains belong to the articulation.
    q_ref = robot.data.joint_pos.torch
    kp = torch.zeros_like(q_ref)
    kd = torch.zeros_like(q_ref)
    for actuator in robot.actuators.values():
        kp[:, actuator.joint_indices] = actuator.stiffness
        kd[:, actuator.joint_indices] = actuator.damping
    # Cache canonical gain_order & normalizer per (device, dtype) to eliminate per-step string lookups & H2D copies.
    cache = getattr(robot, "_thunder_actuator_ratio_cache", None)
    key = (q_ref.device, q_ref.dtype)
    if cache is None or cache[0] != key:
        gain_order = [robot.joint_names.index(f"{leg}_{kind}_joint")
                      for kind in ("hip", "thigh", "calf", "foot") for leg in ("fr", "fl", "rr", "rl")]
        gain_order_t = torch.tensor(gain_order, device=q_ref.device, dtype=torch.long)
        inv_norm = torch.tensor([1.0 / 6.93] * 12 + [1.0] * 4, device=q_ref.device, dtype=q_ref.dtype)
        cache = (key, gain_order_t[:12], gain_order_t, inv_norm)
        robot._thunder_actuator_ratio_cache = cache
    _, leg_order_t, gain_order_t, inv_norm = cache
    return (kp.index_select(1, leg_order_t) * (1.0 / 90.0)).clamp(0.0, 3.0), (kd.index_select(1, gain_order_t) * inv_norm).clamp(0.0, 3.0)


class NewtonWheelMaterial:
    """Read actual live wheel-shape mu/restitution; no PhysX dynamic-friction placeholder."""
    def __init__(self, env):
        robot = env.scene["robot"]
        model = env.sim.physics_manager.get_model()
        view = robot._root_view
        self.mu = view.get_attribute("shape_material_mu", model)[:, 0]
        self.restitution = view.get_attribute("shape_material_restitution", model)[:, 0]
        body_ids = [robot.body_names.index(name) for name in WHEEL_BODIES]
        backend_ids = robot.map_body_ids_to_backend(body_ids)
        shapes = [shape for body in backend_ids for shape in view.body_shapes[body]]
        if not shapes:
            raise ValueError("Wheel material observation has no collision shapes")
        self.shapes = torch.tensor(shapes, device=env.device, dtype=torch.long)

    def read(self):
        import warp as wp
        values = torch.stack((wp.to_torch(self.mu)[:, self.shapes].mean(dim=1),
                              wp.to_torch(self.restitution)[:, self.shapes].mean(dim=1)), dim=-1)
        if not torch.isfinite(values).all():
            raise RuntimeError("Nonfinite Newton wheel materials")
        return values.clamp(0,2)


def critic_frame(env):
    robot = env.scene["robot"]
    ids = _ids(env)
    sensor = env.scene["contact_forces"]
    if not hasattr(env, "_newpose_material_reader"):
        env._newpose_material_reader = NewtonWheelMaterial(env)
        env._newpose_wheel_order = [sensor.body_names.index(n) for n in WHEEL_BODIES]
    height = (env.scene["height_scanner"].data.pos_w.torch[:, 2:3]
        - env.scene["height_scanner"].data.ray_hits_w.torch[..., 2] - 0.5).clamp(-1, 1)
    kp, kd = actuator_ratios(robot, ids)
    privileged = normalized_features(robot.data.joint_acc.torch[:, ids],
        robot.actuators.applied_effort.torch[:, ids],
        sensor.data.net_normal_forces_w.torch[:, env._newpose_wheel_order], env.episode_length_buf == 0)
    core = torch.cat((robot.data.root_lin_vel_b.torch, robot.data.root_ang_vel_b.torch,
        robot.data.projected_gravity_b.torch, env.command_manager.get_command("base_velocity"),
        (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch)[:, ids[:12]],
        (robot.data.joint_vel.torch - robot.data.default_joint_vel.torch)[:, ids],
        env.action_manager.action), dim=-1).clamp(-100,100)
    result = torch.cat((core,height,kp,kd,env._newpose_material_reader.read(),privileged),dim=-1)
    if result.shape != (env.num_envs, 309) or not torch.isfinite(result).all():
        raise RuntimeError(f"Expected finite real-physics teacher observations [N,309], got {result.shape}")
    return result


def verify_student_contract(env, *, fresh=False):
    """Exercise actual Lab action processing; select fresh URDF bounds explicitly."""
    from thunder_lab3.assets.contract import validate_urdf
    robot=env.scene["robot"]
    position=env.action_manager.get_term("joint_pos")
    velocity=env.action_manager.get_term("joint_vel")
    if tuple(robot.joint_names[i] for i in position._joint_ids) != LEG_JOINTS:
        raise RuntimeError("Student leg action order does not match 19538")
    if tuple(robot.joint_names[i] for i in velocity._joint_ids) != JOINTS[12:]:
        raise RuntimeError("Student wheel action order does not match 19538")
    ids=_ids(env)
    pose=env.cfg.scene.robot.init_state.joint_pos
    expected=torch.tensor([pose[n] for n in JOINTS],device=env.device)
    torch.testing.assert_close(robot.data.default_joint_pos.torch[:,ids],expected[None].expand(env.num_envs,-1))
    offset=position._offset
    if not isinstance(offset,torch.Tensor) or offset.shape!=(env.num_envs,12) or not torch.isfinite(offset).all():
        raise ValueError("Expected finite per-environment position-action offsets [N,12]")
    nominal=expected[None,:12].expand_as(offset)
    delta=offset-nominal
    event=getattr(getattr(env.cfg,"events",None),"randomize_motor_zero_offset",None)
    allowed=None
    if event is None:
        torch.testing.assert_close(offset,nominal,atol=0.,rtol=0.)
    else:
        if event.params.get("action_term_name")!="joint_pos":
            raise ValueError("Motor zero-offset event must target joint_pos")
        allowed=torch.as_tensor(event.params.get("offset_range"),device=offset.device,dtype=offset.dtype)
        if allowed.shape!=(2,) or not torch.isfinite(allowed).all() or allowed[0]>allowed[1]:
            raise ValueError("Expected finite ordered motor zero-offset range")
        # Allow only floating-point subtraction error, not an unbounded offset.
        tolerance=4*torch.finfo(offset.dtype).eps*nominal.abs().clamp_min(1.)
        if ((delta<allowed[0]-tolerance)|(delta>allowed[1]+tolerance)).any():
            raise ValueError("Actual motor zero offset exceeds the configured randomization range")
    probe=torch.arange(16,device=env.device,dtype=torch.float32)[None].repeat(env.num_envs,1)-4
    probe[:,-1]=100.
    probe[1::2].neg_()
    env.action_manager.process_action(probe)
    scales=torch.tensor([.125,.25,.25]*4,device=env.device)
    targets=probe[:,:12]*scales+offset
    if fresh:
        import os
        asset=validate_urdf(os.environ["NEWPOSE_URDF"],pose=pose)
        limits=asset["joint_position_limits"]
        bounds=torch.tensor([limits[name] for name in LEG_JOINTS],device=env.device)
        targets=targets.clamp(min=bounds[:,0],max=bounds[:,1])
        wheel_limits=torch.tensor([asset["wheel_velocity_limits"][name] for name in JOINTS[12:]],device=env.device)
        wheel_targets=(probe[:,12:]*5.).clamp(min=-wheel_limits,max=wheel_limits)
    else:
        targets=targets.clamp(-100,100)
        wheel_targets=(probe[:,12:]*5.).clamp(-44,44)
    torch.testing.assert_close(position.processed_actions,targets)
    torch.testing.assert_close(velocity.processed_actions,wheel_targets)
    return {"action_order":list(JOINTS),"pose":dict(pose),"observation_clip_before_scale":True,
            "action_clip_after_scale":True,
            "motor_zero_offset":{"enabled":event is not None,
                "configured_range_rad":None if allowed is None else allowed.detach().cpu().tolist(),
                "measured_range_rad":[float(delta.min()),float(delta.max())]},
            "leg_target_bounds":"URDF hard limits" if fresh else "historical +/-100 rad",
            "history":"10 frames, oldest first, frame-major",
            "noise":("shared raw sensor noise before clip/scale" if env.cfg.observations.policy.enable_corruption
                     else "disabled")}
