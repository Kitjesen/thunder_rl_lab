"""Real Newton 53/309 observations with explicit material-schema change."""
import torch
from isaaclab.managers import ManagerTermBase

from ..config import IMU_TILT_BIAS_RAD, apply_gravity_tilt_bias
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, LEG_JOINTS, WHEEL_BODIES, normalized_features


def _t_ver(t: torch.Tensor) -> int:
    return -1 if t.is_inference() else int(t._version)


def _ids(env):
    cached = getattr(env, "_newpose_joint_order_t", None)
    if cached is None:
        robot = env.scene["robot"]
        ids = [robot.joint_names.index(n) for n in JOINTS]
        dev = robot.data.default_joint_pos.torch.device
        env._newpose_joint_order = ids
        env._newpose_joint_order_leg_t = torch.tensor(ids[:12], dtype=torch.long, device=dev)
        env._newpose_joint_order_t = torch.tensor(ids, dtype=torch.long, device=dev)
        cached = env._newpose_joint_order_t
    return cached


def policy_frame(env):
    return policy_tensor_frame(*_policy_inputs(env))


def _policy_inputs(env):
    robot = env.scene["robot"]
    ids = _ids(env)
    return (robot.data.root_ang_vel_b.torch, robot.data.projected_gravity_b.torch,
        env.command_manager.get_command("base_velocity"),
        (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch)[:, env._newpose_joint_order_leg_t],
        (robot.data.joint_vel.torch - robot.data.default_joint_vel.torch)[:, ids], env.action_manager.action)


def policy_tensor_frame(angular_velocity, gravity, commands, relative_legs, relative_velocities, actions):
    """53 values: body omega 3, gravity 3, command 3, leg q 12, joint dq 16, previous action 16."""
    # Preserve the old reference contract: observation terms are clipped before scaling.
    return torch.cat(tuple(value.clamp(-100,100) * scale for value, scale in (
        (angular_velocity,.25),(gravity,1.),(commands,1.),(relative_legs,1.),
        (relative_velocities,.05),(actions,1.))), dim=-1)


class _SharedFrameNoise:
    """One sensor-noise sample + per-episode IMU tilt bias per physics observation, shared by both actor groups."""
    def __init__(self, imu_tilt_bias_rad=IMU_TILT_BIAS_RAD):
        self.sample = None
        self.valid = None
        self.step = None
        self.imu_tilt_bias_rad = float(imu_tilt_bias_rad)
        self.imu_roll_bias = None
        self.imu_pitch_bias = None
        self.bias_valid = None
        self._amplitude = None
        self._scale = None
        self._bias_dirty = True
        self._noise_dirty = True
        self._reset_generation = 0

    def reset(self, env_ids=None):
        idx = slice(None) if env_ids is None else env_ids
        if self.valid is not None:
            self.valid[idx] = False
        if self.bias_valid is not None:
            self.bias_valid[idx] = False
        self._bias_dirty = True
        self._noise_dirty = True
        self._reset_generation += 1

    def apply(self, raw, step):
        if raw.ndim != 2 or raw.shape[1] != 53:
            raise ValueError("Expected one unscaled 53-value Thunder frame per environment")
        if self.sample is None:
            with torch.inference_mode(False):
                self.sample = torch.zeros(raw.shape, dtype=raw.dtype, device=raw.device)
                self.valid = torch.zeros(len(raw), dtype=torch.bool, device=raw.device)
                self.imu_roll_bias = torch.zeros(len(raw), dtype=raw.dtype, device=raw.device)
                self.imu_pitch_bias = torch.zeros(len(raw), dtype=raw.dtype, device=raw.device)
                self.bias_valid = torch.zeros(len(raw), dtype=torch.bool, device=raw.device)
                # Go2 raw sensor amplitudes; commands and previous actions stay exact.
                self._amplitude = torch.tensor(
                    [.2] * 3 + [.05] * 3 + [0.] * 3 + [.03] * 12 + [2.] * 16 + [0.] * 16,
                    dtype=raw.dtype,
                    device=raw.device,
                )
                self._scale = torch.tensor(
                    [.25] * 3 + [1.] * 18 + [.05] * 16 + [1.] * 16,
                    dtype=raw.dtype,
                    device=raw.device,
                )
            self._bias_dirty = True
            self._noise_dirty = True
        elif self.sample.shape != raw.shape or self.sample.device != raw.device or self.sample.dtype != raw.dtype:
            raise ValueError("Observation noise cache shape/device/dtype changed")
        if self._bias_dirty:
            refresh_bias = ~self.bias_valid
            if self.imu_tilt_bias_rad > 0.0:
                rand_roll = (2.0 * torch.rand_like(self.imu_roll_bias) - 1.0) * self.imu_tilt_bias_rad
                rand_pitch = (2.0 * torch.rand_like(self.imu_pitch_bias) - 1.0) * self.imu_tilt_bias_rad
                self.imu_roll_bias.copy_(torch.where(refresh_bias, rand_roll, self.imu_roll_bias))
                self.imu_pitch_bias.copy_(torch.where(refresh_bias, rand_pitch, self.imu_pitch_bias))
            else:
                self.imu_roll_bias.masked_fill_(refresh_bias, 0.0)
                self.imu_pitch_bias.masked_fill_(refresh_bias, 0.0)
            self.bias_valid.fill_(True)
            self._bias_dirty = False
        if self.step != step:
            self.valid.zero_()
            self.step = step
            self._noise_dirty = True
        if self._noise_dirty:
            refresh = ~self.valid
            fresh_noise = (2.0 * torch.rand_like(self.sample) - 1.0) * self._amplitude
            self.sample.copy_(torch.where(refresh.unsqueeze(1), fresh_noise, self.sample))
            self.valid.fill_(True)
            self._noise_dirty = False
        if self.imu_tilt_bias_rad > 0.0:
            biased = raw.clone()
            biased[:, 3:6] = apply_gravity_tilt_bias(raw[:, 3:6], self.imu_roll_bias, self.imu_pitch_bias)
        else:
            biased = raw
        return (biased + self.sample).clamp(-100, 100) * self._scale


class NoisyPolicyFrame(ManagerTermBase):
    """Fresh actor term with consistent current/history noise and partial reset.

    Use this class for both policy.frame and single_obs.frame. Their corruption
    flags must agree; disabling both also disables this term's noise. Sampling
    precedes clipping/scaling and ObservationManager owns the history afterward.
    The critic continues to call critic_frame directly and remains clean.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not hasattr(env, "_thunder_policy_frame_noise"):
            env._thunder_policy_frame_noise = _SharedFrameNoise()
        self.state = env._thunder_policy_frame_noise

    def reset(self, env_ids=None):
        self.state.reset(env_ids)

    def __call__(self, env):
        observations = env.cfg.observations
        enabled = observations.policy.enable_corruption
        if enabled != observations.single_obs.enable_corruption:
            raise ValueError("Thunder policy and single_obs must use identical corruption settings")
        if not enabled:
            return policy_frame(env)
        step = int(env.common_step_counter)
        cached = getattr(env, "_thunder_policy_frame_out_cache", None)
        robot = env.scene["robot"]
        ang = robot.data.root_ang_vel_b.torch
        grav = robot.data.projected_gravity_b.torch
        cmd = env.command_manager.get_command("base_velocity")
        q = robot.data.joint_pos.torch
        dq = robot.data.joint_vel.torch
        act = env.action_manager.action
        sig = (
            step,
            self.state._reset_generation,
            ang.data_ptr(),
            _t_ver(ang),
            grav.data_ptr(),
            _t_ver(grav),
            cmd.data_ptr(),
            _t_ver(cmd),
            q.data_ptr(),
            _t_ver(q),
            dq.data_ptr(),
            _t_ver(dq),
            act.data_ptr(),
            _t_ver(act),
        )
        if cached is not None and cached[0] == sig:
            return cached[1]
        raw = torch.cat(_policy_inputs(env), dim=-1)
        out = self.state.apply(raw, step)
        env._thunder_policy_frame_out_cache = (sig, out)
        return out


def actuator_ratios(robot, canonical):
    # Explicit PD stores gains in its actuator, while implicit gains belong to the articulation.
    kp_src = robot.data.joint_pos.torch
    cache = getattr(robot, "_newpose_actuator_order_cache", None)
    if cache is None or cache[0] != (kp_src.device, kp_src.dtype):
        gain_order = [robot.joint_names.index(f"{leg}_{kind}_joint")
                      for kind in ("hip", "thigh", "calf", "foot") for leg in ("fr", "fl", "rr", "rl")]
        leg_order_t = torch.tensor(gain_order[:12], dtype=torch.long, device=kp_src.device)
        all_order_t = torch.tensor(gain_order, dtype=torch.long, device=kp_src.device)
        normalizer = torch.tensor([6.93] * 12 + [1.0] * 4, device=kp_src.device, dtype=kp_src.dtype)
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
        robot._newpose_actuator_order_cache = cache
    _, leg_order_t, all_order_t, normalizer, act_list = cache
    kp = torch.zeros_like(kp_src)
    kd = torch.zeros_like(kp)
    for j_idx, actuator in act_list:
        kp[:, j_idx] = actuator.stiffness
        kd[:, j_idx] = actuator.damping
    return (kp[:, leg_order_t] / 90.).clamp(0, 3), (kd[:, all_order_t] / normalizer).clamp(0, 3)


class NewtonWheelMaterial:
    """Read actual live wheel-shape mu/restitution; no PhysX dynamic-friction placeholder."""
    def __init__(self, env):
        import warp as wp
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
        self._mu_torch = wp.to_torch(self.mu)
        self._rest_torch = wp.to_torch(self.restitution)

    def read(self, check_finite: bool = True):
        values = torch.stack((self._mu_torch[:, self.shapes].mean(dim=1),
                              self._rest_torch[:, self.shapes].mean(dim=1)), dim=-1)
        if check_finite and not torch.isfinite(values).all():
            raise RuntimeError("Nonfinite Newton wheel materials")
        return values.clamp(0, 2)


def critic_frame(env):
    robot = env.scene["robot"]
    ids = _ids(env)
    sensor = env.scene["contact_forces"]
    if not hasattr(env, "_newpose_material_reader"):
        env._newpose_material_reader = NewtonWheelMaterial(env)
        wheel_order = [sensor.body_names.index(n) for n in WHEEL_BODIES]
        env._newpose_wheel_order = torch.tensor(wheel_order, dtype=torch.long, device=robot.data.joint_pos.torch.device)
    height = (env.scene["height_scanner"].data.pos_w.torch[:, 2:3]
        - env.scene["height_scanner"].data.ray_hits_w.torch[..., 2] - 0.5).clamp(-1, 1)
    kp, kd = actuator_ratios(robot, ids)
    privileged = normalized_features(robot.data.joint_acc.torch[:, ids],
        robot.actuators.applied_effort.torch[:, ids],
        sensor.data.net_normal_forces_w.torch[:, env._newpose_wheel_order], env.episode_length_buf == 0,
        check_finite=False)
    core = torch.cat((robot.data.root_lin_vel_b.torch, robot.data.root_ang_vel_b.torch,
        robot.data.projected_gravity_b.torch, env.command_manager.get_command("base_velocity"),
        (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch)[:, env._newpose_joint_order_leg_t],
        (robot.data.joint_vel.torch - robot.data.default_joint_vel.torch)[:, ids],
        env.action_manager.action), dim=-1).clamp(-100,100)
    reader = env._newpose_material_reader
    material = reader.read(check_finite=False) if isinstance(reader, NewtonWheelMaterial) else reader.read()
    result = torch.cat((core, height, kp, kd, material, privileged), dim=-1)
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
