"""Thunder rewards, restricted stair commands and command-aware terrain grading.

Ported from the frozen NEWPOSE mixed branch, using Lab 3 XYZW/ProxyArray APIs.
Newton contact terms explicitly use net normal forces; backend equivalence is not claimed.
"""
from dataclasses import dataclass, replace
import math
import torch
from isaaclab.envs import mdp as lab_mdp
from isaaclab.managers import SceneEntityCfg,ManagerTermBase
from isaaclab.utils import configclass
from isaaclab.utils.math import euler_xyz_from_quat,quat_apply_inverse,quat_from_euler_xyz,wrap_to_pi
from go2_rl_lab.utils.terrains import get_terrain_masks,get_assigned_terrain_masks
from go2_rl_lab.tasks.mixed.mdp.events import reset_root_state_uniform as go2_reset_root_state_uniform
from .privileged import tensor


@dataclass
class HeightOptions:
    # Lab 3 configclass recursively assigns fields while resolving config values.
    target_height: float
    tolerance: float
    max_reference_speed: float
    max_reference_lag: float
    min_valid_fraction: float = 1.0

    def __post_init__(self):
        values = (self.target_height, self.tolerance, self.max_reference_speed,
                  self.max_reference_lag, self.min_valid_fraction)
        if not all(math.isfinite(x) for x in values):
            raise ValueError("height settings must be finite")
        if self.target_height <= 0 or not 0 <= self.tolerance < self.target_height:
            raise ValueError("require target_height > tolerance >= 0")
        if self.max_reference_speed <= 0 or self.max_reference_lag <= 0:
            raise ValueError("reference speed and lag must be positive")
        if not 0 < self.min_valid_fraction <= 1:
            raise ValueError("min_valid_fraction must be in (0, 1]")


class HeightReference:
    """Track a cropped ground estimate; return an unweighted squared height cost.

    During a scan discontinuity the reference is rate-limited and the cost is
    suppressed while it lags too far. This does not estimate a support plane.
    """
    def __init__(self, count, device, dtype, dt, options):
        if count <= 0 or not math.isfinite(dt) or dt <= 0:
            raise ValueError("count and dt must be positive")
        self.options = replace(options)  # Revalidate composed values and isolate runtime state.
        self.max_step = self.options.max_reference_speed * dt
        self.ground_z = torch.zeros(count, device=device, dtype=dtype)
        self.initialized = torch.zeros(count, device=device, dtype=torch.bool)
        self.active = torch.zeros_like(self.initialized)
        self.lag = torch.zeros_like(self.ground_z)
        self.relative_height = torch.zeros_like(self.ground_z)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.ground_z[ids] = 0
        self.initialized[ids] = False
        self.active[ids] = False
        self.lag[ids] = 0
        self.relative_height[ids] = 0

    def step(self, base_z, hits_z):
        if base_z.shape != self.ground_z.shape or hits_z.ndim != 2:
            raise ValueError("expected base_z [N], hits_z [N, rays]")
        if hits_z.shape[0] != len(base_z) or hits_z.shape[1] == 0:
            raise ValueError("height scan requires at least one ray per environment")
        if base_z.device != self.ground_z.device or hits_z.device != base_z.device:
            raise ValueError("state, base, and rays must use the same device")
        finite = torch.isfinite(hits_z)
        count = finite.sum(dim=1)
        enough = count >= math.ceil(hits_z.shape[1] * self.options.min_valid_fraction)
        valid = enough & torch.isfinite(base_z)
        raw = torch.where(finite, hits_z, 0).sum(dim=1) / count.clamp_min(1)
        first = valid & ~self.initialized
        previous = self.ground_z
        limited = previous + torch.clamp(raw - previous, -self.max_step, self.max_step)
        self.ground_z = torch.where(first, raw, torch.where(valid, limited, previous))
        self.initialized |= valid
        self.lag = torch.where(valid, torch.abs(raw - self.ground_z), 0)
        self.active = valid & (self.lag <= self.options.max_reference_lag)
        # Missing data never produces a fabricated height penalty.
        self.relative_height = torch.where(valid, base_z - self.ground_z, 0)
        error = (torch.abs(self.relative_height - self.options.target_height)
                 - self.options.tolerance).clamp_min(0)
        return torch.where(self.active, error.square(), 0)


class CroppedGroundHeight(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        p = cfg.params
        sensor = env.scene.sensors[p['sensor_cfg'].name]
        if getattr(sensor.cfg, 'ray_alignment', None) != 'yaw':
            raise ValueError('height candidate requires a yaw-aligned scanner')
        if sensor.cfg.update_period > env.step_dt + 1e-9:
            raise ValueError('height scanner must update at least once per policy step')
        # Crop the yaw-aligned ray pattern, not the variable hit positions.
        local = tensor(sensor.ray_starts)[0, :, :2]
        tolerance = max(1e-6, float(getattr(sensor.cfg.pattern_cfg, 'resolution', 0)) * 1e-5)
        x, y = p['x_range'], p['y_range']
        self.crop = ((local[:, 0] >= x[0] - tolerance) & (local[:, 0] <= x[1] + tolerance)
                     & (local[:, 1] >= y[0] - tolerance) & (local[:, 1] <= y[1] + tolerance))
        if not bool(self.crop.any()):
            raise ValueError('height reward crop contains no scanner rays')
        base = tensor(env.scene[p['asset_cfg'].name].data.root_pos_w)
        self.reference = HeightReference(env.num_envs, base.device, base.dtype,
                                         env.step_dt, p['options'])

    def reset(self, env_ids=None):
        self.reference.reset(env_ids)

    def __call__(self, env, options, asset_cfg, sensor_cfg, x_range, y_range):
        base_z = tensor(env.scene[asset_cfg.name].data.root_pos_w)[:, 2]
        hits_z = tensor(env.scene.sensors[sensor_cfg.name].data.ray_hits_w)[:, self.crop, 2]
        return self.reference.step(base_z, hits_z)


def follow_play_camera(env, env_ids, eye_offset=(2.,-2.,1.2)):
    """Point official visualizers at environment zero; never write robot or command state."""
    target=tuple(env.scene['robot'].data.root_pos_w.torch[0].detach().cpu().tolist())
    eye=tuple(position+offset for position,offset in zip(target,eye_offset))
    env.sim.set_camera_view(eye=eye,target=target)


def env_indices(env_ids,num_envs,device):
    """Normalize Lab 3 whole/partial reset selectors to explicit backend indices."""
    if env_ids is None:return torch.arange(num_envs,device=device,dtype=torch.long)
    if isinstance(env_ids,slice):
        return torch.tensor(list(range(*env_ids.indices(num_envs))),device=device,dtype=torch.long)
    ids=torch.as_tensor(env_ids,device=device)
    if ids.ndim!=1:raise ValueError('environment indices must be one-dimensional')
    if ids.dtype==torch.bool:
        if len(ids)!=num_envs:raise ValueError('environment mask length must match num_envs')
        return ids.nonzero().flatten()
    if ids.numel() and (ids.is_floating_point() or ids.is_complex()):
        raise TypeError('environment indices must be integral')
    ids=ids.long()
    if torch.any((ids<0)|(ids>=num_envs)):raise IndexError('environment index out of range')
    return ids


def stairs(env,assigned=False):
    masks=(get_assigned_terrain_masks if assigned else get_terrain_masks)(env)
    zero=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
    return masks.get('pyramid_stairs',zero)|masks.get('pyramid_stairs_inv',zero)


def upright_scale(env):
    return (-env.scene['robot'].data.projected_gravity_b.torch[:,2]).clamp(0,.7)/.7


def moving_stairs(env):
    return stairs(env)&(env.command_manager.get_command('base_velocity')[:,0]>.1)


def track_xy(env,std=.5,command_name='base_velocity',stair_std=.25):
    err=(env.command_manager.get_command(command_name)[:,:2]-env.scene['robot'].data.root_lin_vel_b.torch[:,:2]).square().sum(1)
    variance=torch.where(moving_stairs(env),stair_std**2,std**2)
    return torch.exp(-err/variance)*upright_scale(env)


def track_yaw(env,std=.5,command_name='base_velocity'):
    return lab_mdp.track_ang_vel_z_exp(env,std,command_name)*upright_scale(env)


def vertical(env):
    cost=env.scene['robot'].data.root_lin_vel_b.torch[:,2].square()*upright_scale(env)
    return torch.where(moving_stairs(env),0.,cost)


def angular_xy(env):
    return env.scene['robot'].data.root_ang_vel_b.torch[:,:2].square().sum(1)*upright_scale(env)


def lateral_rate(env):
    cmd=env.command_manager.get_command('base_velocity')
    cost=env.scene['robot'].data.root_ang_vel_b.torch[:,:2].square().sum(1)
    return torch.where(cmd[:,1].abs()>=.2,cost,0.)


def upward(env):
    value=(1-env.scene['robot'].data.projected_gravity_b.torch[:,2]).square()
    return torch.where(moving_stairs(env),.25*value,value)


def power(env,asset_cfg):
    data=env.scene[asset_cfg.name].data;ids=asset_cfg.joint_ids
    return (data.joint_vel.torch[:,ids]*data.applied_torque.torch[:,ids]).abs().sum(1)


def stand_still(env,asset_cfg,command_name='base_velocity',command_threshold=.1):
    value=lab_mdp.joint_deviation_l1(env,asset_cfg)
    return value*(env.command_manager.get_command(command_name).norm(dim=1)<command_threshold)*upright_scale(env)


def posture(env,asset_cfg,stand_still_scale=5.,velocity_threshold=.5,command_threshold=.1,command_name='base_velocity'):
    data=env.scene[asset_cfg.name].data
    deviation=(data.joint_pos.torch[:,asset_cfg.joint_ids]-data.default_joint_pos.torch[:,asset_cfg.joint_ids]).norm(dim=1)
    moving=(env.command_manager.get_command(command_name).norm(dim=1)>command_threshold)|(data.root_lin_vel_b.torch[:,:2].norm(dim=1)>velocity_threshold)
    cost=torch.where(moving,deviation,stand_still_scale*deviation)*upright_scale(env)
    return torch.where(moving_stairs(env),.25*cost,cost)


def diagonal_mirror(env):
    robot=env.scene['robot'];data=robot.data
    q=data.joint_pos.torch-data.default_joint_pos.torch
    costs=[]
    for a,b in [('fr','rl'),('fl','rr')]:
        ai=[robot.joint_names.index(f'{a}_{kind}_joint') for kind in ('hip','thigh','calf')]
        bi=[robot.joint_names.index(f'{b}_{kind}_joint') for kind in ('hip','thigh','calf')]
        costs.append((q[:,ai]-q[:,bi]).square().sum(1))
    return .5*(costs[0]+costs[1])*upright_scale(env)


SMOOTH_ROLLING_TERRAINS = ('flat', 'hf_pyramid_slope', 'hf_pyramid_slope_inv')


def _terrain_type_mask(env, terrain_names):
    """Return a boolean mask for environments currently positioned on any named sub-terrain."""
    terrain = getattr(env.scene, 'terrain', None)
    if terrain is None or not hasattr(terrain, 'terrain_types'):
        fill = 'flat' in terrain_names
        return torch.full((env.num_envs,), fill, dtype=torch.bool, device=env.device)
    generator = terrain.cfg.terrain_generator
    if terrain.cfg.terrain_type != 'generator' or generator is None:
        fill = 'flat' in terrain_names
        return torch.full((env.num_envs,), fill, dtype=torch.bool, device=env.device)
    if generator.sub_terrains is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    masks = get_terrain_masks(env)
    result = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in terrain_names:
        mask = masks.get(name)
        if mask is not None:
            result = result | mask
    return result


def _local_flat_mask(env, sensor_cfg=None, x_range=(-0.5, 0.6), y_range=(-0.4, 0.4), max_ptp_m=0.03):
    """Return True where the yaw-aligned height scan over the wheel footprint + lookahead is locally flat."""
    if sensor_cfg is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    sensors = getattr(env.scene, 'sensors', None)
    if sensors is None or sensor_cfg.name not in sensors:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    sensor = sensors[sensor_cfg.name]
    cache_key = (sensor_cfg.name, tuple(x_range), tuple(y_range))
    cache = getattr(env, '_local_flat_crop_cache', None)
    if cache is None:
        cache = {}
        env._local_flat_crop_cache = cache
    crop = cache.get(cache_key)
    if crop is None:
        local = tensor(sensor.ray_starts)
        if local.ndim == 3:
            local = local[0]
        local_xy = local[:, :2]
        res = float(getattr(getattr(sensor.cfg, 'pattern_cfg', None), 'resolution', 0.0) or 0.0)
        tol = max(1e-6, res * 1e-5)
        crop = ((local_xy[:, 0] >= x_range[0] - tol) & (local_xy[:, 0] <= x_range[1] + tol)
                & (local_xy[:, 1] >= y_range[0] - tol) & (local_xy[:, 1] <= y_range[1] + tol))
        if not bool(crop.any()):
            raise ValueError('local flatness crop contains no height-scanner rays')
        cache[cache_key] = crop
    hits_z = tensor(sensor.data.ray_hits_w)[:, crop, 2]
    finite = torch.isfinite(hits_z)
    all_finite = finite.all(dim=1)
    safe_z = torch.where(finite, hits_z, 0.0)
    ptp = safe_z.amax(dim=1) - safe_z.amin(dim=1)
    return all_finite & (ptp < float(max_ptp_m))


def flat_rolling_posture_l1(env, asset_cfg, command_name='base_velocity', flat_moving_scale=8.0,
                            stand_still_scale=10.0, stand_cmd_idxs=(0, 1, 2),
                            sensor_cfg=None, local_flat_x=(-0.5, 0.6), local_flat_y=(-0.4, 0.4),
                            local_flat_max_ptp_m=0.03):
    """Keep flat and local-flat (e.g. stair/slope pit floor) rolling posture close to POSE."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    dev = (data.joint_pos.torch[:, ids] - data.default_joint_pos.torch[:, ids]).abs().sum(dim=1)
    cmd = env.command_manager.get_command(command_name)[:, list(stand_cmd_idxs)]
    standing = torch.linalg.vector_norm(cmd, dim=1) < 1.0e-3
    on_flat = _terrain_type_mask(env, ('flat',)) | _local_flat_mask(
        env, sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
    )
    scale = torch.where(on_flat & standing, float(stand_still_scale),
                        torch.where(on_flat, float(flat_moving_scale), 1.0))
    return scale * dev


def local_flat_leg_lock_l2(env, asset_cfg, command_name='base_velocity', sensor_cfg=None,
                           local_flat_x=(-0.5, 0.6), local_flat_y=(-0.4, 0.4),
                           local_flat_max_ptp_m=0.03, sym_scale=0.5,
                           lateral_cmd_idxs=(1, 2), lateral_threshold=0.05,
                           turn_scale=1.0, turn_cmd_threshold=0.25):
    """Quadratic thigh/calf POSE lock and L/R mirror symmetry strictly on flat / local-flat ground.

    Active only where the footprint height scan is flat (flat tiles and stair/slope starting
    platforms), shutting off immediately to 0 as soon as steps/slopes enter the lookahead zone.
    When ``turn_scale < 1.0``, relaxes leg POSE lock during active flat turning/sidestepping
    (``||(vy, wz)|| >= turn_cmd_threshold``) while keeping full straight-rolling POSE lock.
    Expects ``asset_cfg`` in canonical 8-joint order:
    (fr_thigh, fr_calf, fl_thigh, fl_calf, rr_thigh, rr_calf, rl_thigh, rl_calf).
    """
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    dq = data.joint_pos.torch[:, ids] - data.default_joint_pos.torch[:, ids]
    on_flat = _terrain_type_mask(env, ('flat',)) | _local_flat_mask(
        env, sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
    )
    cost = dq.square().sum(dim=1)
    cmd_lat = None
    if sym_scale > 0.0 and dq.shape[1] == 8:
        # Opposite signed URDF axes: mirrored left/right deflections satisfy dq_R + dq_L == 0.
        cmd_lat = env.command_manager.get_command(command_name)[:, list(lateral_cmd_idxs)]
        straight = torch.linalg.vector_norm(cmd_lat, dim=1) < float(lateral_threshold)
        front_asym = (dq[:, 0:2] + dq[:, 2:4]).square().sum(dim=1)
        rear_asym = (dq[:, 4:6] + dq[:, 6:8]).square().sum(dim=1)
        cost = cost + torch.where(straight, float(sym_scale) * (front_asym + rear_asym), 0.0)
    if float(turn_scale) != 1.0:
        if cmd_lat is None:
            cmd_lat = env.command_manager.get_command(command_name)[:, list(lateral_cmd_idxs)]
        turning = torch.linalg.vector_norm(cmd_lat, dim=1) >= float(turn_cmd_threshold)
        cost = torch.where(turning, float(turn_scale) * cost, cost)
    return torch.where(on_flat, cost, 0.0)


def smooth_terrain_leg_vel_l2(env, asset_cfg, smooth_scale=20.0,
                              smooth_terrains=SMOOTH_ROLLING_TERRAINS, max_penalty=500.0,
                              sensor_cfg=None, local_flat_x=(-0.5, 0.6), local_flat_y=(-0.4, 0.4),
                              local_flat_max_ptp_m=0.03, command_name='base_velocity',
                              flat_turn_smooth_scale=None, turn_cmd_threshold=0.25):
    """Damp oscillatory leg pumping strongly on flat straight, pit floors & slopes; light on stairs/boxes."""
    data = env.scene[asset_cfg.name].data
    vel_sq = data.joint_vel.torch[:, asset_cfg.joint_ids].square().sum(dim=1).clamp(max=float(max_penalty))
    on_smooth = _terrain_type_mask(env, smooth_terrains) | _local_flat_mask(
        env, sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
    )
    if flat_turn_smooth_scale is not None:
        on_slope = _terrain_type_mask(env, ('hf_pyramid_slope', 'hf_pyramid_slope_inv'))
        cmd = env.command_manager.get_command(command_name)
        turning = torch.hypot(cmd[:, 1], cmd[:, 2]) >= float(turn_cmd_threshold)
        eff_smooth = torch.where(
            on_smooth & (~on_slope) & turning, float(flat_turn_smooth_scale), float(smooth_scale)
        )
        return torch.where(on_smooth, eff_smooth, 1.0) * vel_sq
    return torch.where(on_smooth, float(smooth_scale), 1.0) * vel_sq


def hip_deviation_l1(env, asset_cfg, command_name='base_velocity', lateral_cmd_idxs=(1, 2),
                     straight_scale=4.0, lateral_threshold=0.05):
    """Penalize hip abduction deviation from default pose across all terrains.

    Unlike Go2's flat-only stand_still gate, applies straight_scale whenever lateral/yaw
    commands are near zero on stairs, slopes, boxes, and flat alike, while relaxing to 1x
    during active lateral/yaw motion so sidestepping and turning remain natural.
    """
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    dev = (data.joint_pos.torch[:, ids] - data.default_joint_pos.torch[:, ids]).abs().sum(dim=1)
    cmd = env.command_manager.get_command(command_name)[:, list(lateral_cmd_idxs)]
    straight = torch.linalg.vector_norm(cmd, dim=1) < lateral_threshold
    return torch.where(straight, straight_scale * dev, dev)


def hip_deviation_l2(env, asset_cfg, command_name='base_velocity', lateral_cmd_idxs=(1, 2),
                     lateral_scale=0.25, lateral_threshold=0.05, sym_scale=0.0):
    """Quadratic hip anti-splay and straight-motion L/R centering guard.

    When ``sym_scale > 0`` and ``asset_cfg`` provides the 4 hips in canonical [FR, FL, RR, RL]
    order, adds ``sym_scale * ((dq_FR + dq_FL)^2 + (dq_RR + dq_RL)^2)`` during straight/standing
    commands (mirrored stance has ``dq_R + dq_L == 0``), eliminating same-sign pelvis shift.
    """
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    dq = data.joint_pos.torch[:, ids] - data.default_joint_pos.torch[:, ids]
    dev_sq = dq.square().sum(dim=1)
    cmd = env.command_manager.get_command(command_name)[:, list(lateral_cmd_idxs)]
    straight = torch.linalg.vector_norm(cmd, dim=1) < float(lateral_threshold)
    cost = torch.where(straight, dev_sq, float(lateral_scale) * dev_sq)
    if float(sym_scale) > 0.0 and dq.shape[1] == 4:
        asym = (dq[:, 0] + dq[:, 1]).square() + (dq[:, 2] + dq[:, 3]).square()
        cost = cost + torch.where(straight, float(sym_scale) * asym, 0.0)
    return cost


def straight_hip_vel_l2(env, asset_cfg, command_name='base_velocity', lateral_cmd_idxs=(1, 2),
                        lateral_scale=0.15, lateral_threshold=0.15, max_penalty=200.0):
    """Damp hip abduction angular velocity during straight/standing motion (eliminates stair/slope butt wobble).

    Applies full 1.0x damping on hip velocities whenever commanded lateral/yaw speed is below
    ``lateral_threshold`` across all terrains (stairs, slopes, flat, boxes, rough), relaxing to
    ``lateral_scale`` during active turns/strafing. 100% L/R mirror invariant.
    """
    data = env.scene[asset_cfg.name].data
    vel_sq = data.joint_vel.torch[:, asset_cfg.joint_ids].square().sum(dim=1).clamp(max=float(max_penalty))
    cmd = env.command_manager.get_command(command_name)[:, list(lateral_cmd_idxs)]
    straight = torch.linalg.vector_norm(cmd, dim=1) < float(lateral_threshold)
    return torch.where(straight, vel_sq, float(lateral_scale) * vel_sq)


def straight_lateral_vel_l2(env, command_name='base_velocity', vy_cmd_threshold=0.05,
                            yaw_cmd_threshold=0.15, max_penalty=10.0):
    """Penalize unintended body-frame lateral sway (vy) during straight climbing and rolling.

    Strictly 0.0 whenever deliberate lateral strafing (``|cmd_vy| >= vy_cmd_threshold``) or
    active yaw turning (``|cmd_wz| >= yaw_cmd_threshold``) is commanded. 100% L/R mirror invariant.
    """
    cmd = env.command_manager.get_command(command_name)
    straight = (cmd[:, 1].abs() < float(vy_cmd_threshold)) & (cmd[:, 2].abs() < float(yaw_cmd_threshold))
    vy_sq = tensor(env.scene['robot'].data.root_lin_vel_b)[:, 1].square().clamp(max=float(max_penalty))
    return torch.where(straight, vy_sq, 0.0)


def excess_tilt_l2(env, max_pitch_deg=42.0, max_roll_deg=10.0, max_pitch_down_deg=None, pitch_down_scale=1.0):
    """Quadratic penalty for pitch/roll exceeding comfortable stair/slope deadbands.

    Uses decoupled pitch/roll elevation angles from projected gravity so a 40-deg pitch
    slope never inflates lateral roll, leaves pitch <= max_pitch_deg and roll <= max_roll_deg
    unpenalized, and strongly penalizes 50-69 deg rearing. When ``max_pitch_down_deg`` is
    provided, applies a separate tighter nose-down deadband (``g_x > 0``) weighted by
    ``pitch_down_scale`` so L9 downstairs never nose-dives past +32 deg while 40-deg uphill
    ramps and L9 upstairs remain unpenalized. 100% L/R mirror invariant.
    """
    g = env.scene['robot'].data.projected_gravity_b.torch
    down = (-g[:, 2]).clamp_min(1.0e-6)
    roll = torch.atan2(g[:, 1].abs(), torch.hypot(g[:, 0], down))
    roll_excess = (roll - math.radians(max_roll_deg)).clamp_min(0.0)
    if max_pitch_down_deg is None:
        pitch = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
        pitch_excess = (pitch - math.radians(max_pitch_deg)).clamp_min(0.0)
        return pitch_excess.square() + roll_excess.square()
    # In FLU body frame, g_x = +sin(pitch): positive is nose-down, negative is nose-up.
    pitch_signed = torch.atan2(g[:, 0], torch.hypot(g[:, 1], down))
    pitch_up_excess = (-pitch_signed - math.radians(max_pitch_deg)).clamp_min(0.0)
    pitch_down_excess = (pitch_signed - math.radians(max_pitch_down_deg)).clamp_min(0.0)
    return pitch_up_excess.square() + float(pitch_down_scale) * pitch_down_excess.square() + roll_excess.square()


def _body_frame_link_vectors(env, from_cfg, to_cfg):
    """Return body-frame vectors from ``from_cfg`` bodies to ``to_cfg`` bodies, shape (N, K, 3)."""
    if from_cfg.name != to_cfg.name:
        raise ValueError("Paired body link configs must reference the same robot asset")
    from_ids = from_cfg.body_ids
    to_ids = to_cfg.body_ids
    if len(from_ids) != len(to_ids):
        raise ValueError("Paired body link configs must have identical body counts")
    data = env.scene[from_cfg.name].data
    body_pos_w = tensor(data.body_pos_w)
    root_quat_w = tensor(data.root_quat_w)
    diff_w = body_pos_w[:, to_ids, :] - body_pos_w[:, from_ids, :]
    n, k, _ = diff_w.shape
    quat_flat = root_quat_w[:, None, :].expand(n, k, 4).reshape(-1, 4)
    return quat_apply_inverse(quat_flat, diff_w.reshape(-1, 3)).reshape(n, k, 3)


def calf_backward_splay_l2(env, calf_cfg, wheel_cfg, min_calf_fwd_deg=15.0, max_calf_fwd_deg=None,
                           upper_scale=1.0):
    """Deadbanded quadratic guard keeping calves inside the parallel-elbow forward-down window.

    Measures each leg's body-frame calf vector (knee -> wheel) forward sine ``dx / ||v||``.
    Zero whenever ``min_calf_fwd_deg <= angle <= max_calf_fwd_deg`` (clearing flat POSE +46 deg,
    40-deg ramps +19..50 deg, and clean stair climbs +20..48 deg); quadratically penalizes
    backward calf splay (< min) and horizontal stiff-crutch over-extension (> max, weighted by
    ``upper_scale``).
    """
    calf_vec_b = _body_frame_link_vectors(env, calf_cfg, wheel_cfg)
    calf_len = torch.linalg.vector_norm(calf_vec_b, dim=-1).clamp_min(1.0e-6)
    fwd_sin = calf_vec_b[..., 0] / calf_len
    min_sin = math.sin(math.radians(float(min_calf_fwd_deg)))
    deficit = (min_sin - fwd_sin).clamp_min(0.0)
    cost = deficit.square()
    if max_calf_fwd_deg is not None:
        max_sin = math.sin(math.radians(float(max_calf_fwd_deg)))
        excess = (fwd_sin - max_sin).clamp_min(0.0)
        cost = cost + float(upper_scale) * excess.square()
    return cost.sum(dim=1)


def wheel_backward_retreat_l2(env, thigh_cfg, wheel_cfg, max_behind_hip_m=0.13):
    """One-sided quadratic guard preventing wheels from retreating far behind their hips.

    Measures each wheel's body-frame X coordinate relative to its own thigh/hip pivot
    (identical +0.056 m across all four legs in POSE). Zero whenever ``wheel_x - hip_x >=
    -max_behind_hip_m``, blocking front belly-tuck and rear tail-drag without restricting
    vertical knee flexion onto 18-22 cm stair steps.
    """
    rel_b = _body_frame_link_vectors(env, thigh_cfg, wheel_cfg)
    retreat = (-float(max_behind_hip_m) - rel_b[..., 0]).clamp_min(0.0)
    return retreat.square().sum(dim=1)


def knee_above_chassis_l2(env, thigh_cfg, calf_cfg, max_knee_above_hip_m=-0.01):
    """One-sided quadratic guard preventing thighs/knees from rising above the chassis roof.

    Measures each knee's body-frame Z coordinate relative to its own thigh/hip pivot
    (hip pivot at z=+0.081 m, chassis top deck at z=+0.158 m, knee housing radius ~0.073 m).
    Zero whenever ``knee_z - hip_z <= max_knee_above_hip_m`` (clearing POSE -0.195 m, 40-deg
    ramps <= -0.12 m, and 22 cm L9 stair climbs with >= 24 cm wheel lift); quadratically
    penalizes over-lifting the thigh/elbow above the chassis deck in any direction.
    """
    rel_b = _body_frame_link_vectors(env, thigh_cfg, calf_cfg)
    excess = (rel_b[..., 2] - float(max_knee_above_hip_m)).clamp_min(0.0)
    return excess.square().sum(dim=1)


def _wheel_contact_mask(env, sensor_cfg, contact_threshold_n=10.0):
    """Return float (N, 4) wheel ground-contact indicator in canonical [FR, FL, RR, RL] order."""
    sensor = env.scene.sensors[sensor_cfg.name]
    raw = getattr(sensor.data, 'net_normal_forces_w', None)
    if raw is None:
        raw = sensor.data.net_forces_w
    forces = tensor(raw)[:, sensor_cfg.body_ids]
    if forces.ndim != 3 or forces.shape[1] != 4:
        raise ValueError(f'Expected 4 wheel contacts in [FR, FL, RR, RL] order, got {tuple(forces.shape)}')
    return (torch.linalg.vector_norm(forces, dim=-1) > float(contact_threshold_n)).float()


def _uneven_moving_mask(env, command_name='base_velocity', height_sensor_cfg=None,
                        smooth_terrains=SMOOTH_ROLLING_TERRAINS,
                        local_flat_x=(-0.5, 0.6), local_flat_y=(-0.4, 0.4),
                        local_flat_max_ptp_m=0.03, min_cmd_speed=0.1,
                        flat_turn_cmd_threshold=None):
    """Return True when gait stepping is active (uneven motion, plus optional non-slope flat turns/strafe)."""
    on_smooth = _terrain_type_mask(env, smooth_terrains) | _local_flat_mask(
        env, height_sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
    )
    cmd = env.command_manager.get_command(command_name)
    moving_xy = torch.linalg.vector_norm(cmd[:, :2], dim=1) > float(min_cmd_speed)
    if flat_turn_cmd_threshold is None:
        return (~on_smooth) & moving_xy
    turning = torch.hypot(cmd[:, 1], cmd[:, 2]) >= float(flat_turn_cmd_threshold)
    on_slope = _terrain_type_mask(env, ('hf_pyramid_slope', 'hf_pyramid_slope_inv'))
    return ((~on_smooth) & (moving_xy | turning)) | (on_smooth & (~on_slope) & turning)


def smooth_wheel_airborne_penalty(env, sensor_cfg, height_sensor_cfg=None,
                                  smooth_terrains=SMOOTH_ROLLING_TERRAINS,
                                  local_flat_x=(-0.5, 0.6), local_flat_y=(-0.4, 0.4),
                                  local_flat_max_ptp_m=0.03, contact_threshold_n=10.0,
                                  command_name='base_velocity', flat_turn_scale=1.0,
                                  turn_cmd_threshold=0.25, slope_scale=1.0,
                                  flat_turn_multi_scale=None, flat_lateral_scale=None):
    """Penalize airborne wheels strictly on flat ground, smooth slopes, and local-flat platforms.

    Returns the weighted count of lifted wheels (0..4) on smooth/local-flat terrain and exact 0.0
    on stairs, boxes, random rough, and wave terrains. ``slope_scale`` amplifies contact
    enforcement on smooth slopes (blocking 40-deg ramp-foot trotting/wheelies). On non-slope
    flat ground: deliberate lateral strafing (``|vy| >= turn_cmd_threshold``) uses
    ``flat_lateral_scale`` (allowing crab-stepping since wheels cannot roll sideways); pure yaw
    turns use ``flat_turn_scale`` for single-wheel unloading (3-wheel pivot support) and
    ``flat_turn_multi_scale`` for >=2 airborne wheels (strictly banning flat 2-wheel trotting).
    100% L/R mirror invariant.
    """
    c = _wheel_contact_mask(env, sensor_cfg, contact_threshold_n)
    on_smooth = _terrain_type_mask(env, smooth_terrains) | _local_flat_mask(
        env, height_sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
    )
    air_count = (1.0 - c).sum(dim=1)
    if (
        float(flat_turn_scale) != 1.0
        or float(slope_scale) != 1.0
        or flat_turn_multi_scale is not None
        or flat_lateral_scale is not None
    ):
        on_slope = _terrain_type_mask(env, ('hf_pyramid_slope', 'hf_pyramid_slope_inv'))
        scale = torch.where(on_slope, float(slope_scale), 1.0)
        if float(flat_turn_scale) != 1.0 or flat_turn_multi_scale is not None or flat_lateral_scale is not None:
            cmd = env.command_manager.get_command(command_name)
            on_flat_only = on_smooth & (~on_slope)
            turning = torch.hypot(cmd[:, 1], cmd[:, 2]) >= float(turn_cmd_threshold)
            multi_scale = float(flat_turn_scale) if flat_turn_multi_scale is None else float(flat_turn_multi_scale)
            turn_scale = torch.where(air_count <= 1.0, float(flat_turn_scale), multi_scale)
            scale = torch.where(on_flat_only & turning, turn_scale, scale)
            if flat_lateral_scale is not None:
                lateral = cmd[:, 1].abs() >= float(turn_cmd_threshold)
                scale = torch.where(on_flat_only & lateral, float(flat_lateral_scale), scale)
        air_count = scale * air_count
    return torch.where(on_smooth, air_count, 0.0)


def _rising_entry_mask(env, command_name, height_sensor_cfg, smooth_terrains,
                       local_flat_x, local_flat_y, local_flat_max_ptp_m,
                       min_cmd_speed, entry_pitch_deg, pitch_signed):
    """True strictly when driving forward on level non-smooth terrain into a rising step ahead.

    Distinguishes rising Step-1 risers / raised boxes (front rays higher than rear rays by >
    ``local_flat_max_ptp_m``) from downhill drop-off ledges (``stairs_down`` top edge, where
    ``front_max_z <= rear_mean_z``). 100% L/R mirror invariant.
    """
    on_smooth = _terrain_type_mask(env, smooth_terrains) | _local_flat_mask(
        env, height_sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
    )
    cmd = env.command_manager.get_command(command_name)
    forward = cmd[:, 0] > float(min_cmd_speed)
    level = pitch_signed.abs() < math.radians(float(entry_pitch_deg))
    mask = (~on_smooth) & forward & level
    if height_sensor_cfg is None or height_sensor_cfg.name not in env.scene.sensors:
        return mask & (~_terrain_type_mask(env, ('pyramid_stairs',)))
    sensor = env.scene.sensors[height_sensor_cfg.name]
    cache_key = ('rising_entry', height_sensor_cfg.name, tuple(local_flat_x), tuple(local_flat_y))
    cache = getattr(env, '_local_flat_crop_cache', None)
    if cache is None:
        cache = {}
        env._local_flat_crop_cache = cache
    crops = cache.get(cache_key)
    if crops is None:
        local = tensor(sensor.ray_starts)
        if local.ndim == 3:
            local = local[0]
        local_xy = local[:, :2]
        res = float(getattr(getattr(sensor.cfg, 'pattern_cfg', None), 'resolution', 0.0) or 0.0)
        tol = max(1e-6, res * 1e-5)
        in_y = (local_xy[:, 1] >= local_flat_y[0] - tol) & (local_xy[:, 1] <= local_flat_y[1] + tol)
        front = in_y & (local_xy[:, 0] > tol) & (local_xy[:, 0] <= local_flat_x[1] + tol)
        rear = in_y & (local_xy[:, 0] >= local_flat_x[0] - tol) & (local_xy[:, 0] <= tol)
        if not bool(front.any()) or not bool(rear.any()):
            raise ValueError('rising entry crop requires both front and rear height-scanner rays')
        crops = (front, rear)
        cache[cache_key] = crops
    front_crop, rear_crop = crops
    hits_z = tensor(sensor.data.ray_hits_w)[..., 2]
    f_z = hits_z[:, front_crop]
    r_z = hits_z[:, rear_crop]
    f_fin = torch.isfinite(f_z)
    r_fin = torch.isfinite(r_z)
    valid = f_fin.any(dim=1) & r_fin.any(dim=1)
    f_max = torch.where(f_fin, f_z, -1.0e9).amax(dim=1)
    r_mean = torch.where(r_fin, r_z, 0.0).sum(dim=1) / r_fin.float().sum(dim=1).clamp_min(1.0)
    rising_ahead = valid & ((f_max - r_mean) > float(local_flat_max_ptp_m))
    return mask & rising_ahead


def rough_double_flight_penalty(env, sensor_cfg, command_name='base_velocity',
                                height_sensor_cfg=None, smooth_terrains=SMOOTH_ROLLING_TERRAINS,
                                local_flat_x=(-0.5, 0.6), local_flat_y=(-0.4, 0.4),
                                local_flat_max_ptp_m=0.03, contact_threshold_n=10.0,
                                min_cmd_speed=0.1, flat_turn_cmd_threshold=None,
                                down_pitch_deg=None, down_scale=1.0,
                                entry_pitch_deg=None, entry_front_scale=1.0,
                                down_terrains=(), multi_air_scale=0.0):
    """Penalize simultaneous front-pair, rear-pair, or >=3-wheel flight on uneven terrain / flat turns.

    Strictly 0 on straight flat tiles, straight pit floors (local-flat), smooth slopes, and standing.
    Eliminates front-wheel double-hop pouncing and thin-air stair drop-offs while keeping diagonal
    trot completely unpenalized. When ``down_pitch_deg`` or ``down_terrains`` is provided, amplifies
    pair/multi-flight penalties by ``down_scale`` during descent (including the very first top ledge
    of ``pyramid_stairs`` before pitch builds) to eliminate ``[^^GG]`` / ``[^^G^]`` ledge free-falls.
    When ``multi_air_scale > 0``, adds ``multi_air_scale * (air_count - 2)+`` whenever >=3 wheels
    lose ground contact simultaneously. 100% L/R mirror invariant.
    """
    c = _wheel_contact_mask(env, sensor_cfg, contact_threshold_n)
    front_double_air = (1.0 - c[:, 0]) * (1.0 - c[:, 1])
    rear_double_air = (1.0 - c[:, 2]) * (1.0 - c[:, 3])
    active = _uneven_moving_mask(
        env, command_name, height_sensor_cfg, smooth_terrains,
        local_flat_x, local_flat_y, local_flat_max_ptp_m, min_cmd_speed,
        flat_turn_cmd_threshold=flat_turn_cmd_threshold,
    )
    pitch_signed = None
    need_pitch = (down_pitch_deg is not None and float(down_scale) != 1.0) or (
        entry_pitch_deg is not None and float(entry_front_scale) != 1.0
    )
    if need_pitch:
        g = env.scene['robot'].data.projected_gravity_b.torch
        down = (-g[:, 2]).clamp_min(1.0e-6)
        pitch_signed = torch.atan2(g[:, 0], torch.hypot(g[:, 1], down))
    front_cost = front_double_air
    if entry_pitch_deg is not None and float(entry_front_scale) != 1.0:
        level_rising_entry = _rising_entry_mask(
            env, command_name, height_sensor_cfg, smooth_terrains,
            local_flat_x, local_flat_y, local_flat_max_ptp_m,
            min_cmd_speed, entry_pitch_deg, pitch_signed,
        )
        front_cost = torch.where(level_rising_entry, float(entry_front_scale) * front_cost, front_cost)
    cost = front_cost + rear_double_air
    if float(multi_air_scale) > 0.0:
        air_count = (1.0 - c).sum(dim=1)
        cost = cost + float(multi_air_scale) * (air_count - 2.0).clamp_min(0.0)
    if float(down_scale) != 1.0 and (down_pitch_deg is not None or down_terrains):
        descending = torch.zeros(c.shape[0], dtype=torch.bool, device=c.device)
        if down_pitch_deg is not None:
            descending = descending | (pitch_signed > math.radians(float(down_pitch_deg)))
        if down_terrains:
            descending = descending | _terrain_type_mask(env, down_terrains)
        cost = torch.where(descending, float(down_scale) * cost, cost)
    return torch.where(active, cost, 0.0)


def rough_trot_gait_reward(env, sensor_cfg, command_name='base_velocity',
                           height_sensor_cfg=None, smooth_terrains=SMOOTH_ROLLING_TERRAINS,
                           local_flat_x=(-0.5, 0.6), local_flat_y=(-0.4, 0.4),
                           local_flat_max_ptp_m=0.03, contact_threshold_n=10.0,
                           min_cmd_speed=0.1, flat_turn_cmd_threshold=None,
                           max_air_s=None):
    """Pure diagonal trot-phase reward on uneven terrain & optional flat turns/strafe (100% L/R mirror invariant).

    Scores 1.0 strictly for clean 2-wheel diagonal trot (FR+RL or FL+RR grounded while the
    opposite diagonal swings), and 0.0 for 3-wheel limping, 4-wheel drag, 1-wheel balance,
    front/rear double-hop, same-side pace, straight flat, smooth slopes, or standing.
    When ``max_air_s`` is provided, cuts off reward to 0.0 as soon as either swinging leg
    exceeds ``max_air_s`` continuous air duration so hanging legs cannot farm trot reward.
    """
    c = _wheel_contact_mask(env, sensor_cfg, contact_threshold_n)
    diag_a = c[:, 0] * c[:, 3] * (1.0 - c[:, 1]) * (1.0 - c[:, 2])
    diag_b = c[:, 1] * c[:, 2] * (1.0 - c[:, 0]) * (1.0 - c[:, 3])
    if max_air_s is not None:
        sensor = env.scene.sensors[sensor_cfg.name]
        cur_air_raw = getattr(sensor.data, 'current_air_time', None)
        if cur_air_raw is not None:
            cur_air = tensor(cur_air_raw)[:, sensor_cfg.body_ids]
            lim = float(max_air_s)
            diag_a = diag_a * ((cur_air[:, 1] <= lim) & (cur_air[:, 2] <= lim)).float()
            diag_b = diag_b * ((cur_air[:, 0] <= lim) & (cur_air[:, 3] <= lim)).float()
    active = _uneven_moving_mask(
        env, command_name, height_sensor_cfg, smooth_terrains,
        local_flat_x, local_flat_y, local_flat_max_ptp_m, min_cmd_speed,
        flat_turn_cmd_threshold=flat_turn_cmd_threshold,
    )
    return torch.where(active, diag_a + diag_b, 0.0)


def _sample_exact_stair_grid(env, xy_w):
    """Look up exact 2.5 cm world-Z elevation and drop-edge flag at world XY points ``(N, K, 2)``.

    Returns ``(valid_env [N], z_w [N, K], on_drop_edge [N, K])``. Cleanly returns all-False
    ``valid_env`` when the scene terrain does not carry precomputed exact stair grids.
    """
    n, k = xy_w.shape[0], xy_w.shape[1]
    terrain = getattr(env.scene, 'terrain', None)
    if terrain is None or not hasattr(terrain, 'terrain_levels') or not hasattr(terrain, 'terrain_types'):
        return (
            torch.zeros(n, dtype=torch.bool, device=xy_w.device),
            torch.zeros((n, k), dtype=xy_w.dtype, device=xy_w.device),
            torch.zeros((n, k), dtype=torch.bool, device=xy_w.device),
        )
    cache = getattr(env, '_thunder_exact_stair_grid_gpu', None)
    if cache is None:
        h_raw = getattr(terrain, 'thunder_tile_height_grids', None)
        e_raw = getattr(terrain, 'thunder_tile_drop_edge_masks', None)
        v_raw = getattr(terrain, 'thunder_tile_has_exact_grid', None)
        res = getattr(terrain, 'thunder_stair_grid_res', None)
        if h_raw is None or e_raw is None or v_raw is None or res is None:
            gen = getattr(terrain, 'terrain_generator', None)
            if gen is not None:
                h_raw = getattr(gen, 'tile_height_grids', None)
                e_raw = getattr(gen, 'tile_drop_edge_masks', None)
                v_raw = getattr(gen, 'tile_has_exact_grid', None)
                res = getattr(gen, 'stair_grid_resolution', None)
        if h_raw is None or e_raw is None or v_raw is None or res is None:
            return (
                torch.zeros(n, dtype=torch.bool, device=xy_w.device),
                torch.zeros((n, k), dtype=xy_w.dtype, device=xy_w.device),
                torch.zeros((n, k), dtype=torch.bool, device=xy_w.device),
            )
        gen_cfg = getattr(getattr(terrain, 'cfg', None), 'terrain_generator', None)
        if gen_cfg is None:
            return (
                torch.zeros(n, dtype=torch.bool, device=xy_w.device),
                torch.zeros((n, k), dtype=xy_w.dtype, device=xy_w.device),
                torch.zeros((n, k), dtype=torch.bool, device=xy_w.device),
            )
        cache = (
            torch.as_tensor(h_raw, dtype=torch.float32, device=xy_w.device),
            torch.as_tensor(e_raw, dtype=torch.bool, device=xy_w.device),
            torch.as_tensor(v_raw, dtype=torch.bool, device=xy_w.device),
            float(res),
            float(gen_cfg.size[0]),
            float(gen_cfg.size[1]),
        )
        env._thunder_exact_stair_grid_gpu = cache
    h_grid, e_grid, v_grid, res, sx, sy = cache
    num_rows, num_cols, nx, ny = h_grid.shape
    levels = tensor(terrain.terrain_levels).long().clamp(0, num_rows - 1)
    types = tensor(terrain.terrain_types).long().clamp(0, num_cols - 1)
    valid_env = v_grid[levels, types]
    origins_xy = tensor(env.scene.env_origins)[:, None, :2]
    local_x = xy_w[..., 0] - origins_xy[..., 0] + 0.5 * sx
    local_y = xy_w[..., 1] - origins_xy[..., 1] + 0.5 * sy
    ix = torch.floor(local_x / res).long().clamp(0, nx - 1)
    iy = torch.floor(local_y / res).long().clamp(0, ny - 1)
    lv_exp = levels[:, None].expand_as(ix)
    ty_exp = types[:, None].expand_as(ix)
    z_w = h_grid[lv_exp, ty_exp, ix, iy].to(dtype=xy_w.dtype)
    on_edge = e_grid[lv_exp, ty_exp, ix, iy]
    return valid_env, z_w, on_edge


def rough_swing_clearance_reward(env, sensor_cfg, thigh_cfg, wheel_cfg, command_name='base_velocity',
                                 height_sensor_cfg=None, smooth_terrains=SMOOTH_ROLLING_TERRAINS,
                                 local_flat_x=(-0.5, 0.55), local_flat_y=(-0.4, 0.4),
                                 local_flat_max_ptp_m=0.03, contact_threshold_n=10.0,
                                 min_cmd_speed=0.1, target_clearance_m=0.12,
                                 entry_pitch_deg=None, entry_scale=0.0,
                                 max_air_s=None, max_down_pitch_deg=None,
                                 exclude_terrains=(), tent_decay=False,
                                 wheel_radius_m=0.10, ahead_look_m=0.12,
                                 over_tread_margin_m=0.05, allow_single_swing=False):
    """Reward crisp, terrain-accurate swing clearance over stair risers on non-downhill uneven terrain.

    When exact 2.5 cm stair height grids are available, measures each swinging tire bottom's actual
    elevation above ``max(z_under, z_ahead)`` targeting ``(z_ref - z_under) + over_tread_margin_m``
    with a tent peak so low steps get low clean steps and 22 cm L9 risers get exact step-clearing
    lift without sky-high knees. Falls back to body-frame contralateral lift on non-stair uneven
    terrains (boxes/rough/wave). When ``allow_single_swing=True``, rewards both clean 2-wheel
    diagonal trot and adaptive single-wheel tripod step-up (e.g. instant Step-1 reflex lift) while
    strictly zeroing double-front/rear hops, same-side pace, >=3 airborne wheels, hanging legs
    ``> max_air_s``, downhill stairs, flat, slopes, and standing. 100% L/R mirror invariant.
    """
    c = _wheel_contact_mask(env, sensor_cfg, contact_threshold_n)
    diag_a = c[:, 0] * c[:, 3] * (1.0 - c[:, 1]) * (1.0 - c[:, 2])
    diag_b = c[:, 1] * c[:, 2] * (1.0 - c[:, 0]) * (1.0 - c[:, 3])
    single_mask = ((1.0 - c).sum(dim=1) == 1.0).float()
    fresh_air = None
    if max_air_s is not None:
        sensor = env.scene.sensors[sensor_cfg.name]
        cur_air_raw = getattr(sensor.data, 'current_air_time', None)
        if cur_air_raw is not None:
            cur_air = tensor(cur_air_raw)[:, sensor_cfg.body_ids]
            lim = float(max_air_s)
            fresh_air = (cur_air <= lim).float()
            diag_a = diag_a * ((cur_air[:, 1] <= lim) & (cur_air[:, 2] <= lim)).float()
            diag_b = diag_b * ((cur_air[:, 0] <= lim) & (cur_air[:, 3] <= lim)).float()
    if allow_single_swing:
        single_swing = single_mask[:, None] * (1.0 - c)
        if fresh_air is not None:
            single_swing = single_swing * fresh_air
        allowed_swing = torch.stack((
            diag_b + single_swing[:, 0],
            diag_a + single_swing[:, 1],
            diag_a + single_swing[:, 2],
            diag_b + single_swing[:, 3],
        ), dim=1).clamp(max=1.0)
    else:
        allowed_swing = torch.stack((diag_b, diag_a, diag_a, diag_b), dim=1)
    rel_z = _body_frame_link_vectors(env, thigh_cfg, wheel_cfg)[..., 2]
    cap = float(target_clearance_m)
    def _lift_shape(dz):
        h = dz.clamp_min(0.0)
        if tent_decay:
            return (cap - (h - cap).abs()).clamp_min(0.0)
        return h.clamp(max=cap)
    contra_dz = torch.stack((
        rel_z[:, 0] - rel_z[:, 1],
        rel_z[:, 1] - rel_z[:, 0],
        rel_z[:, 2] - rel_z[:, 3],
        rel_z[:, 3] - rel_z[:, 2],
    ), dim=1)
    score_body = (allowed_swing * _lift_shape(contra_dz)).sum(dim=1)

    robot_data = env.scene[wheel_cfg.name].data
    wheel_pos_w = tensor(robot_data.body_pos_w)[:, wheel_cfg.body_ids, :]
    valid_exact, z_under, _ = _sample_exact_stair_grid(env, wheel_pos_w[..., :2])
    if bool(valid_exact.any()):
        cmd_xy = env.command_manager.get_command(command_name)[:, :2]
        cmd_norm = torch.linalg.vector_norm(cmd_xy, dim=1, keepdim=True).clamp_min(1.0e-6)
        dir_b = cmd_xy / cmd_norm
        yaw = euler_xyz_from_quat(tensor(robot_data.root_quat_w))[2]
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        dir_w = torch.stack((cy * dir_b[:, 0] - sy * dir_b[:, 1], sy * dir_b[:, 0] + cy * dir_b[:, 1]), dim=-1)
        _, z_mid, _ = _sample_exact_stair_grid(env, wheel_pos_w[..., :2] + dir_w[:, None, :] * (0.5 * float(ahead_look_m)))
        _, z_ahead, _ = _sample_exact_stair_grid(env, wheel_pos_w[..., :2] + dir_w[:, None, :] * float(ahead_look_m))
        z_ref = torch.maximum(z_under, torch.maximum(z_mid, z_ahead))
        min_target = max(float(target_clearance_m), float(over_tread_margin_m))
        target_h = torch.maximum(
            (z_ref - z_under).clamp(min=0.0, max=0.26) + float(over_tread_margin_m),
            torch.full_like(z_under, min_target),
        )
        wheel_bottom_z = wheel_pos_w[..., 2] - float(wheel_radius_m)
        h_above = (wheel_bottom_z - z_under).clamp_min(0.0)
        lift_exact = (target_h - (h_above - target_h).abs()).clamp_min(0.0)
        score_exact = (allowed_swing * lift_exact).sum(dim=1)
        score = torch.where(valid_exact, score_exact, score_body)
    else:
        score = score_body

    pitch_signed = None
    if (entry_pitch_deg is not None and float(entry_scale) > 0.0) or max_down_pitch_deg is not None:
        g = env.scene['robot'].data.projected_gravity_b.torch
        down = (-g[:, 2]).clamp_min(1.0e-6)
        pitch_signed = torch.atan2(g[:, 0], torch.hypot(g[:, 1], down))
    if entry_pitch_deg is not None and float(entry_scale) > 0.0:
        level_rising_entry = _rising_entry_mask(
            env, command_name, height_sensor_cfg, smooth_terrains,
            local_flat_x, local_flat_y, local_flat_max_ptp_m,
            min_cmd_speed, entry_pitch_deg, pitch_signed,
        )
        front_mount = (1.0 - c[:, 0]) * (1.0 - c[:, 1]) * c[:, 2] * c[:, 3]
        entry_lift = _lift_shape(rel_z[:, 0] - rel_z[:, 2]) + _lift_shape(rel_z[:, 1] - rel_z[:, 3])
        score = score + torch.where(level_rising_entry, float(entry_scale) * front_mount * entry_lift, 0.0)
    active = _uneven_moving_mask(
        env, command_name, height_sensor_cfg, smooth_terrains,
        local_flat_x, local_flat_y, local_flat_max_ptp_m, min_cmd_speed,
        flat_turn_cmd_threshold=None,
    )
    if exclude_terrains:
        active = active & (~_terrain_type_mask(env, exclude_terrains))
    if max_down_pitch_deg is not None:
        active = active & (pitch_signed <= math.radians(float(max_down_pitch_deg)))
    return torch.where(active, score, 0.0)


def rough_leg_overhang_penalty(env, sensor_cfg, command_name='base_velocity',
                               height_sensor_cfg=None, smooth_terrains=SMOOTH_ROLLING_TERRAINS,
                               local_flat_x=(-0.5, 0.55), local_flat_y=(-0.4, 0.4),
                               local_flat_max_ptp_m=0.03, min_cmd_speed=0.1,
                               max_air_s=0.28, flat_turn_cmd_threshold=None):
    """Penalize any wheel staying continuously airborne longer than ``max_air_s`` while stepping.

    Uses ``ContactSensorData.current_air_time`` in canonical [FR, FL, RR, RL] order. Exact 0.0
    for crisp swings (``<= max_air_s``), straight flat, smooth slopes, and standing; rises
    linearly per second of excess airborne duration on stairs, boxes, rough, wave, and flat
    turns/strafe so hanging legs (500-1000 ms) are decisively eliminated. 100% L/R mirror invariant.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    cur_air = tensor(sensor.data.current_air_time)[:, sensor_cfg.body_ids]
    if cur_air.ndim != 2 or cur_air.shape[1] != 4:
        raise ValueError(f'Expected 4-wheel current_air_time (N,4), got {tuple(cur_air.shape)}')
    overhang = (cur_air - float(max_air_s)).clamp_min(0.0).sum(dim=1)
    active = _uneven_moving_mask(
        env, command_name, height_sensor_cfg, smooth_terrains,
        local_flat_x, local_flat_y, local_flat_max_ptp_m, min_cmd_speed,
        flat_turn_cmd_threshold=flat_turn_cmd_threshold,
    )
    return torch.where(active, overhang, 0.0)


def rough_stride_rhythm_reward(env, sensor_cfg, command_name='base_velocity',
                               height_sensor_cfg=None, smooth_terrains=SMOOTH_ROLLING_TERRAINS,
                               local_flat_x=(-0.5, 0.6), local_flat_y=(-0.4, 0.4),
                               local_flat_max_ptp_m=0.03, min_cmd_speed=0.1,
                               min_air_s=0.12, max_air_s=0.30, rear_scale=2.0,
                               stutter_scale=0.0, flat_turn_cmd_threshold=None):
    """Reward clean swing strides on touchdown and optionally penalize choppy < min_air_s micro-taps.

    Uses ``compute_first_contact`` and ``last_air_time`` in canonical [FR, FL, RR, RL] order
    with ``rear_scale`` extra emphasis on rear wheels so RR/RL lift in crisp 120-300 ms diagonal
    strides instead of dragging or 20-60 ms micro-hopping. When ``stutter_scale > 0``, touchdowns
    after ``< min_air_s`` receive a negative penalty ``-stutter_scale * (min_air_s - last_air)``.
    Exact 0.0 on straight flat, smooth slopes, and standing. 100% L/R mirror invariant.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    first = sensor.compute_first_contact(env.step_dt)
    if not isinstance(first, torch.Tensor):
        first = first.torch
    first_w = first[:, sensor_cfg.body_ids].float()
    last_air = tensor(sensor.data.last_air_time)[:, sensor_cfg.body_ids]
    if first_w.shape[1] != 4 or last_air.shape[1] != 4:
        raise ValueError(f'Expected 4 wheels in [FR, FL, RR, RL] order, got {tuple(first_w.shape)}')
    clean_gain = (last_air.clamp(max=float(max_air_s)) - float(min_air_s)).clamp_min(0.0)
    if float(stutter_scale) > 0.0:
        stutter_pen = (float(min_air_s) - last_air).clamp_min(0.0)
        stride_gain = torch.where(
            last_air >= float(min_air_s),
            clean_gain,
            -float(stutter_scale) * stutter_pen,
        )
    else:
        stride_gain = clean_gain
    leg_w = first_w.new_tensor([1.0, 1.0, float(rear_scale), float(rear_scale)])
    active = _uneven_moving_mask(
        env, command_name, height_sensor_cfg, smooth_terrains,
        local_flat_x, local_flat_y, local_flat_max_ptp_m, min_cmd_speed,
        flat_turn_cmd_threshold=flat_turn_cmd_threshold,
    )
    return torch.where(active, (first_w * stride_gain * leg_w).sum(dim=1), 0.0)


def stair_wheel_lock_l2(env, wheel_joint_cfg, sensor_cfg,
                        command_name='base_velocity',
                        height_sensor_cfg=None,
                        stair_terrains=('pyramid_stairs', 'pyramid_stairs_inv', 'boxes'),
                        local_flat_x=(-0.5, 0.55), local_flat_y=(-0.4, 0.4),
                        local_flat_max_ptp_m=0.03, wheel_radius_m=0.10,
                        contact_threshold_n=10.0, deadband_mps=0.35,
                        airborne_deadband_mps=None,
                        grounded_scale=1.0, airborne_scale=1.0,
                        reverse_scale=0.0, reverse_deadband_mps=0.02,
                        reverse_cmd_threshold=0.15, max_per_wheel=2.0):
    """Directional wheel speed & anti-backroll brake strictly on sharp step/box terrains.

    Active only on ``stair_terrains`` when the local footprint is non-flat (exact 0.0 on flat
    tiles, flat stair platforms/pit floors, smooth slopes, random rough, and wave). Caps grounded
    rolling speed beyond ``deadband_mps``, stops airborne tire overspin beyond
    ``airborne_deadband_mps`` before landing, and when ``reverse_scale > 0`` strongly locks
    grounded backward roll against commanded ``vx`` beyond ``reverse_deadband_mps`` so wheels
    never roll backwards off stair edges while retaining smooth forward climb/descent traction.
    100% L/R mirror invariant.
    """
    data = env.scene[wheel_joint_cfg.name].data
    w_vel = tensor(data.joint_vel)[:, wheel_joint_cfg.joint_ids]
    if w_vel.ndim != 2 or w_vel.shape[1] != 4:
        raise ValueError(f'Expected 4 wheel joints in [FR, FL, RR, RL] order, got {tuple(w_vel.shape)}')
    w_sign = w_vel.new_tensor([1.0, -1.0, 1.0, -1.0])
    v_rim = w_vel * w_sign * float(wheel_radius_m)
    v_rim_abs = v_rim.abs()
    air_db = float(deadband_mps) if airborne_deadband_mps is None else float(airborne_deadband_mps)
    gnd_err_sq = (v_rim_abs - float(deadband_mps)).clamp_min(0.0).square()
    air_err_sq = (v_rim_abs - air_db).clamp_min(0.0).square()
    gnd_cost = float(grounded_scale) * gnd_err_sq
    if float(reverse_scale) > 0.0:
        cmd_vx = env.command_manager.get_command(command_name)[:, 0:1]
        fwd = cmd_vx > float(reverse_cmd_threshold)
        bwd = cmd_vx < -float(reverse_cmd_threshold)
        rev_err = torch.where(
            fwd,
            (-v_rim - float(reverse_deadband_mps)).clamp_min(0.0),
            torch.where(bwd, (v_rim - float(reverse_deadband_mps)).clamp_min(0.0), 0.0),
        )
        gnd_cost = gnd_cost + float(reverse_scale) * rev_err.square()
    c = _wheel_contact_mask(env, sensor_cfg, contact_threshold_n)
    per_wheel = torch.where(c > 0.5, gnd_cost, float(airborne_scale) * air_err_sq)
    cost = per_wheel.clamp(max=float(max_per_wheel)).sum(dim=1)
    on_steps = _terrain_type_mask(env, stair_terrains) & (
        ~_local_flat_mask(env, height_sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m)
    )
    return torch.where(on_steps, cost, 0.0)


def stair_drop_edge_penalty(env, wheel_cfg, sensor_cfg, command_name='base_velocity',
                            stair_terrains=('pyramid_stairs', 'pyramid_stairs_inv'),
                            contact_threshold_n=10.0, min_cmd_speed=0.1):
    """Penalize grounded wheels placed within 5.5 cm of a >4 cm stair drop-off cliff edge.

    Uses the exact 2.5 cm ``thunder_tile_drop_edge_masks`` precomputed by ``ThunderExactStairsGenerator``
    so the policy plants wheels squarely in the middle of 26-30 cm stair treads instead of perching
    on the 90-deg nosing. Exact 0.0 on flat pit floors, slopes, non-stair terrains, and standing.
    100% L/R mirror invariant.
    """
    wheel_xy_w = tensor(env.scene[wheel_cfg.name].data.body_pos_w)[:, wheel_cfg.body_ids, :2]
    valid_exact, _, on_drop_edge = _sample_exact_stair_grid(env, wheel_xy_w)
    if not bool(valid_exact.any()):
        return torch.zeros(env.num_envs, dtype=wheel_xy_w.dtype, device=wheel_xy_w.device)
    c = _wheel_contact_mask(env, sensor_cfg, contact_threshold_n)
    cmd = env.command_manager.get_command(command_name)
    moving = torch.linalg.vector_norm(cmd[:, :2], dim=1) > float(min_cmd_speed)
    on_stairs = _terrain_type_mask(env, stair_terrains)
    count = (on_drop_edge.float() * c).sum(dim=1)
    return torch.where(valid_exact & on_stairs & moving, count, 0.0)


def stair_edge_slip_penalty(env, sensor_cfg, command_name='base_velocity',
                            height_sensor_cfg=None, smooth_terrains=SMOOTH_ROLLING_TERRAINS,
                            local_flat_x=(-0.5, 0.55), local_flat_y=(-0.4, 0.4),
                            local_flat_max_ptp_m=0.03, min_cmd_speed=0.1,
                            min_contact_s=0.10):
    """Penalize brief step-edge touches (< ``min_contact_s``) that immediately slip back into air.

    Uses ``ContactSensor.compute_first_air`` and ``last_contact_time`` in canonical [FR, FL, RR, RL]
    order. Fires once on the exact liftoff frame when a wheel only held ground contact for
    ``0 < last_contact_time < min_contact_s`` (the signature of grazing a stair nosing or slipping
    off a step edge). Exact 0.0 for solid stances (``>= min_contact_s``), episode spawn
    (``last_contact_time == 0``), flat ground, pit floors, slopes, and standing.
    100% L/R mirror invariant.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    first_air = sensor.compute_first_air(env.step_dt)
    if not isinstance(first_air, torch.Tensor):
        first_air = first_air.torch
    first_air_w = first_air[:, sensor_cfg.body_ids].float()
    last_contact = tensor(sensor.data.last_contact_time)[:, sensor_cfg.body_ids]
    if first_air_w.shape[1] != 4 or last_contact.shape[1] != 4:
        raise ValueError(f'Expected 4 wheels in [FR, FL, RR, RL] order, got {tuple(first_air_w.shape)}')
    min_c = float(min_contact_s)
    brief_touch = (last_contact > 1.0e-4) & (last_contact < min_c)
    slip_sev = torch.where(brief_touch, (min_c - last_contact) / max(min_c, 1.0e-6), 0.0)
    active = _uneven_moving_mask(
        env, command_name, height_sensor_cfg, smooth_terrains,
        local_flat_x, local_flat_y, local_flat_max_ptp_m, min_cmd_speed,
        flat_turn_cmd_threshold=None,
    )
    return torch.where(active, (first_air_w * slip_sev).sum(dim=1), 0.0)


def uneven_wheel_stumble_penalty(env, sensor_cfg, command_name='base_velocity',
                                 height_sensor_cfg=None, smooth_terrains=SMOOTH_ROLLING_TERRAINS,
                                 local_flat_x=(-0.5, 0.52), local_flat_y=(-0.4, 0.4),
                                 local_flat_max_ptp_m=0.03, force_ratio=3.0,
                                 min_xy_force=30.0, min_cmd_speed=0.1,
                                 turn_cmd_threshold=0.25, ortho_terrains=(),
                                 ortho_min_xy_force=25.0, ortho_force_scale_n=100.0,
                                 ortho_max_force_bonus=1.0, ortho_grace_steps=0,
                                 wheel_joint_cfg=None, wall_scrub_scale=1.0,
                                 wheel_radius_m=0.10):
    """Penalize wheels striking or squeezing against vertical risers on uneven terrain.

    Uses net normal contact force history (pure geometric surface normals, zero friction).
    On pure 90-deg ``ortho_terrains`` (stairs/boxes), horizontal tread normals have exact ``F_xy=0``
    so ANY ``F_xy > ortho_min_xy_force`` detects riser contact even while carrying 200 N of floor
    ``F_z``. When ``ortho_grace_steps > 0`` (e.g. 3 steps = 60 ms), brief blind tactile touches that
    immediately lift within the grace window pay exact 0.0 while sustained wall-squeezing beyond
    ``ortho_grace_steps`` pays full horizontal-force + ``wall_scrub_scale`` penalty. On sloped
    uneven terrains (rough/wave), retains the slope-safe ratio ``F_xy > force_ratio * F_z``.
    Exact 0.0 on flat tiles and 40-deg smooth slopes. 100% L/R mirror invariant.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    raw = getattr(sensor.data, 'net_normal_forces_w_history', None)
    if raw is None:
        raw = sensor.data.net_forces_w_history
    forces = tensor(raw)[:, :, sensor_cfg.body_ids, :]
    if forces.ndim != 4 or forces.shape[2] != 4:
        raise ValueError(f'Expected 4-wheel force history (N,H,4,3), got {tuple(forces.shape)}')
    f_xy = torch.linalg.vector_norm(forces[..., :2], dim=-1).amax(dim=1)
    f_z = forces[..., 2].abs().amax(dim=1)
    ratio_stumble = ((f_xy > float(force_ratio) * f_z) & (f_xy > float(min_xy_force))).float().sum(dim=1)
    on_smooth = _terrain_type_mask(env, smooth_terrains) | _local_flat_mask(
        env, height_sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
    )
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.linalg.vector_norm(cmd[:, :2], dim=1) > float(min_cmd_speed)) | (
        torch.hypot(cmd[:, 1], cmd[:, 2]) >= float(turn_cmd_threshold)
    )
    if ortho_terrains:
        on_ortho = _terrain_type_mask(env, ortho_terrains)
        hit = f_xy > float(ortho_min_xy_force)
        grace = int(ortho_grace_steps)
        if grace > 0:
            active_hit = hit & on_ortho[:, None] & moving[:, None]
            step_id = int(getattr(env, 'common_step_counter', -1))
            buf = getattr(env, '_thunder_ortho_hit_steps', None)
            prev_step = getattr(env, '_thunder_ortho_hit_step_id', None)
            if buf is None or buf.shape != hit.shape or buf.device != hit.device:
                buf = torch.zeros(hit.shape, dtype=torch.int32, device=hit.device)
                prev_step = None
            if prev_step != step_id or step_id < 0:
                ep_len = getattr(env, 'episode_length_buf', None)
                if ep_len is not None:
                    ep_t = tensor(ep_len)
                    if ep_t.shape[0] == hit.shape[0]:
                        buf = torch.where((ep_t == 0)[:, None], torch.zeros_like(buf), buf)
                buf = torch.where(active_hit, buf + 1, torch.zeros_like(buf))
                env._thunder_ortho_hit_steps = buf
                env._thunder_ortho_hit_step_id = step_id
            hit_pen = active_hit & (buf > grace)
        else:
            hit_pen = hit
        mag = ((f_xy - float(ortho_min_xy_force)).clamp_min(0.0) / max(float(ortho_force_scale_n), 1.0e-6)).clamp(
            max=float(ortho_max_force_bonus)
        )
        per_wheel = torch.where(hit_pen, 1.0 + mag, torch.zeros_like(mag))
        if wheel_joint_cfg is not None and float(wall_scrub_scale) > 1.0:
            w_vel = tensor(env.scene[wheel_joint_cfg.name].data.joint_vel)[:, wheel_joint_cfg.joint_ids]
            w_sign = w_vel.new_tensor([1.0, -1.0, 1.0, -1.0])
            v_rim = w_vel * w_sign * float(wheel_radius_m)
            cmd_vx = cmd[:, 0:1]
            scrubbing = hit_pen & (
                ((cmd_vx > 0.1) & (v_rim > 0.05)) | ((cmd_vx < -0.1) & (v_rim < -0.05))
            )
            per_wheel = torch.where(scrubbing, float(wall_scrub_scale) * per_wheel, per_wheel)
        ortho_stumble = per_wheel.sum(dim=1)
        # On 90-deg stair/box terrains, flat pit floors have F_xy==0 naturally, so no local_flat gate is needed:
        # sustained riser squeezing triggers immediately after the tactile grace window from any approach angle.
        non_ortho_cost = torch.where((~on_smooth) & (~on_ortho), ratio_stumble, 0.0)
        ortho_cost = torch.where(on_ortho, ortho_stumble, 0.0)
        return torch.where(moving, ortho_cost + non_ortho_cost, 0.0)
    return torch.where((~on_smooth) & moving, ratio_stumble, 0.0)


def wheel_slip_and_overspin_l2(env, wheel_joint_cfg, wheel_body_cfg, sensor_cfg,
                               command_name='base_velocity', wheel_radius_m=0.10,
                               contact_threshold_n=10.0, gnd_slip_deadband=0.25,
                               gnd_yaw_deadband_scale=0.0,
                               air_margin=0.35, yaw_margin_scale=0.35,
                               reverse_scale=2.0, reverse_cmd_threshold=0.2,
                               reverse_yaw_scale=0.35,
                               reverse_deadband=0.05, max_per_wheel=25.0):
    """Penalize grounded wheel skid/reverse-roll and airborne wheel overspin (100% mirror invariant).

    Expects canonical [FR, FL, RR, RL] ordering across ``wheel_joint_cfg``, ``wheel_body_cfg``,
    and ``sensor_cfg`` (matching URDF wheel axes +Y, -Y, +Y, -Y). Exact 0 during pure rolling on
    flat ground, 40-deg ramps, curves, and spot turns. Grounded ``reverse_scale`` blocks rolling
    backward against commanded ``vx`` during near-straight motion (eliminating Step-1 back-off
    freeze and step-lip drop-offs), while ``gnd_yaw_deadband_scale`` and ``reverse_yaw_scale``
    allow natural skid-steer longitudinal slip and inner-wheel counter-braking during active turns.
    """
    data = env.scene[wheel_joint_cfg.name].data
    w_vel = tensor(data.joint_vel)[:, wheel_joint_cfg.joint_ids]
    v_foot_w = tensor(data.body_lin_vel_w)[:, wheel_body_cfg.body_ids, :]
    root_quat_w = tensor(data.root_quat_w)
    if w_vel.shape[1] != 4 or v_foot_w.shape[1] != 4:
        raise ValueError(f'Expected 4 wheels in [FR, FL, RR, RL] order, got {tuple(w_vel.shape)} / {tuple(v_foot_w.shape)}')
    w_sign = w_vel.new_tensor([1.0, -1.0, 1.0, -1.0])
    v_rim = w_vel * w_sign * float(wheel_radius_m)

    n = v_foot_w.shape[0]
    quat_flat = root_quat_w[:, None, :].expand(n, 4, 4).reshape(-1, 4)
    v_foot_b_x = quat_apply_inverse(quat_flat, v_foot_w.reshape(-1, 3)).reshape(n, 4, 3)[..., 0]

    cmd = env.command_manager.get_command(command_name)
    c = _wheel_contact_mask(env, sensor_cfg, contact_threshold_n)
    gnd_db = float(gnd_slip_deadband) + float(gnd_yaw_deadband_scale) * cmd[:, 2:3].abs()
    gnd_err = ((v_rim - v_foot_b_x).abs() - gnd_db).clamp_min(0.0)
    gnd_cost = c * gnd_err.square()

    if float(reverse_scale) > 0.0:
        cmd_vx = cmd[:, 0:1]
        # Only penalize reverse wheel spin when yaw command is modest (skid-steer turns oppose inner/outer wheels).
        non_spot = cmd_vx.abs() > (float(reverse_cmd_threshold) + float(reverse_yaw_scale) * cmd[:, 2:3].abs())
        fwd_rev = (cmd_vx > 0.0) & non_spot
        bwd_rev = (cmd_vx < 0.0) & non_spot
        rev_err = torch.where(
            fwd_rev,
            (-v_rim - float(reverse_deadband)).clamp_min(0.0),
            torch.where(bwd_rev, (v_rim - float(reverse_deadband)).clamp_min(0.0), 0.0),
        )
        gnd_cost = gnd_cost + float(reverse_scale) * c * rev_err.square()

    margin = float(air_margin) + float(yaw_margin_scale) * cmd[:, 2:3].abs()
    lo = cmd[:, 0:1].clamp_max(0.0) - margin
    hi = cmd[:, 0:1].clamp_min(0.0) + margin
    air_err = (v_rim - hi).clamp_min(0.0) + (lo - v_rim).clamp_min(0.0)
    air_cost = (1.0 - c) * air_err.square()

    return (gnd_cost + air_cost).clamp(max=float(max_per_wheel)).sum(dim=1)


def uneven_stall_penalty(env, command_name='base_velocity', height_sensor_cfg=None,
                         smooth_terrains=SMOOTH_ROLLING_TERRAINS,
                         local_flat_x=(-0.5, 0.52), local_flat_y=(-0.4, 0.4),
                         local_flat_max_ptp_m=0.03, min_speed_ratio=0.50,
                         min_cmd_speed=0.25):
    """Penalize stalling against steps/obstacles on uneven terrain so Step-1 touch triggers instant lift.

    Strictly 0 on flat tiles, pit floors (local-flat), 40-deg smooth slopes, standing/low commands,
    and whenever planar velocity along the commanded direction stays >= ``min_speed_ratio * ||cmd_xy||``.
    100% L/R mirror invariant.
    """
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
    v_xy = tensor(env.scene['robot'].data.root_lin_vel_b)[:, :2]
    v_proj = (v_xy * cmd_xy).sum(dim=1) / cmd_speed.clamp_min(1.0e-6)
    deficit = (float(min_speed_ratio) * cmd_speed - v_proj).clamp_min(0.0) / cmd_speed.clamp_min(1.0e-6)
    active = _uneven_moving_mask(
        env, command_name, height_sensor_cfg, smooth_terrains,
        local_flat_x, local_flat_y, local_flat_max_ptp_m, min_cmd_speed,
    )
    return torch.where(active, deficit.clamp(max=1.5), 0.0)


def nonwheel_contact_cost(env,threshold,sensor_cfg):
    forces=env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w_history.torch
    peak=forces[:,:,sensor_cfg.body_ids].norm(dim=-1).amax(1)
    return 4.*(peak>threshold).float().sum(1)+(peak/100.).clamp(max=10.).sum(1)


def leg_contact_failure(env,sensor_cfg):
    if not hasattr(env,'_leg_contact'):
        env._leg_contact={'duration':torch.zeros(env.num_envs,device=env.device),
            'touched':torch.zeros(env.num_envs,device=env.device,dtype=torch.bool),
            'failed':torch.zeros(env.num_envs,device=env.device,dtype=torch.bool),'step':-1}
    state=env._leg_contact
    if state['step']!=env.common_step_counter:
        force=env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w_history.torch
        peak=force[:,:,sensor_cfg.body_ids].norm(dim=-1).amax((1,2))
        state['duration']=torch.where(peak>20.,state['duration']+env.step_dt,0.)
        state['touched']|=peak>5.;state['failed']|=(peak>=500.)|(state['duration']>=.1)
        state['step']=env.common_step_counter
    return state['failed']


def fresh_leg_contact_failure(env, sensor_cfg):
    """Count consecutive physics samples, not whole windows containing one contact."""
    sensor = env.scene.sensors[sensor_cfg.name]
    if not hasattr(env, '_leg_contact'):
        sample_dt = float(sensor.cfg.update_period)
        history = sensor.data.net_normal_forces_w_history.torch
        if (not math.isfinite(sample_dt) or sample_dt <= 0
                or not math.isclose(sample_dt, env.physics_dt, rel_tol=1.e-6, abs_tol=1.e-9)
                or history.shape[1] != sensor.cfg.history_length
                or not math.isclose(history.shape[1] * sample_dt, env.step_dt, rel_tol=1.e-6, abs_tol=1.e-9)
                or env.cfg.scene.lazy_sensor_update
                or getattr(env, '_physics_handles_decimation', False)):
            raise ValueError('Fresh leg contact duration requires one eager sensor update per physics sample and one nonoverlapping control window')
        env._leg_contact = {
            'duration': torch.zeros(env.num_envs, device=env.device),
            'samples': torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
            'touched': torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
            'failed': torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
            'step': -1,
            'sample_dt': sample_dt,
            'failure_samples': math.ceil(.1 / sample_dt - 1.e-9),
        }
    state = env._leg_contact
    if state['step'] != env.common_step_counter:
        history = sensor.data.net_normal_forces_w_history.torch
        peaks = history[:, :, sensor_cfg.body_ids].norm(dim=-1).amax(dim=2)
        state['touched'] |= peaks.amax(dim=1) > 5.
        state['failed'] |= peaks.amax(dim=1) >= 500.
        # Newton stores newest first; a below-threshold sample breaks continuity.
        for index in range(peaks.shape[1] - 1, -1, -1):
            state['samples'] = torch.where(peaks[:, index] > 20., state['samples'] + 1, 0)
            state['failed'] |= state['samples'] >= state['failure_samples']
        state['duration'].copy_((state['samples'].double() * state['sample_dt']).to(state['duration'].dtype))
        state['step'] = env.common_step_counter
    return state['failed']


def base_contact(env,sensor_cfg,threshold=1.):
    return stairs(env)&lab_mdp.illegal_contact(env,threshold,sensor_cfg)


def feet_contact_without_cmd(env,sensor_cfg,command_name='base_velocity'):
    first=env.scene.sensors[sensor_cfg.name].compute_first_contact(env.step_dt)
    if not isinstance(first,torch.Tensor):first=first.torch
    return first[:,sensor_cfg.body_ids].sum(1).float()*(env.command_manager.get_command(command_name).norm(dim=1)<.1)*upright_scale(env)


class TouchdownVelocity(ManagerTermBase):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        asset=cfg.params['asset_cfg'];sensor=cfg.params['sensor_cfg']
        asset_names=[env.scene[asset.name].body_names[i] for i in asset.body_ids]
        sensor_names=[env.scene.sensors[sensor.name].body_names[i] for i in sensor.body_ids]
        if asset_names!=sensor_names:raise ValueError('Touchdown robot/sensor body order differs')
        self.previous=torch.zeros((env.num_envs,len(asset.body_ids)),device=env.device)

    def reset(self,env_ids=None):
        self.previous[env_indices(env_ids,self.previous.shape[0],self.previous.device)]=0.

    def __call__(self,env,asset_cfg,sensor_cfg,velocity_threshold):
        first=env.scene.sensors[sensor_cfg.name].compute_first_contact(env.step_dt)
        if not isinstance(first,torch.Tensor):first=first.torch
        cost=(first[:,sensor_cfg.body_ids].float()*(-self.previous-velocity_threshold).clamp_min(0).square()).sum(1)
        self.previous.copy_(env.scene[asset_cfg.name].data.body_lin_vel_w.torch[:,asset_cfg.body_ids,2])
        return cost


def tilt_flags(gravity):
    roll=torch.atan2(-gravity[:,1],-gravity[:,2]).abs()
    pitch=torch.atan2(gravity[:,0],gravity[:,1:].norm(dim=1)).abs()
    return (roll>math.radians(50))|(pitch>math.radians(60)),gravity[:,2]>=0


def reset_stair_aligned(env,env_ids,pose_range,velocity_range,asset_cfg=SceneEntityCfg('robot')):
    ids=env_indices(env_ids,env.num_envs,env.device)
    # Lab 3's namesake is a manager class; Go2 supplies the reusable function.
    go2_reset_root_state_uniform(env,ids,pose_range,velocity_range,asset_cfg)
    ids=ids[stairs(env,assigned=True)[ids]]
    if not len(ids):return
    robot=env.scene[asset_cfg.name];pose=robot.data.root_pose_w.torch[ids].clone()
    roll,pitch,yaw=euler_xyz_from_quat(pose[:,3:7]);yaw=torch.round(yaw/(math.pi/2))*(math.pi/2)
    pose[:,3:7]=quat_from_euler_xyz(roll,pitch,yaw)
    robot.write_root_pose_to_sim_index(root_pose=pose,env_ids=ids)


class TerrainProgress:
    """Shared tracking for the unchanged Thunder terrain-promotion gate."""

    def _init_travel_statistics(self):
        zeros=torch.zeros(self.num_envs,device=self.device)
        self.travel_expected=zeros.clone();self.travel_progress=zeros.clone()
        self.travel_peak=zeros.clone();self.travel_radius=zeros.clone()
        self.travel_failed=zeros.bool();self.tilt_duration=zeros.clone()
        self.travel_previous=self.robot.data.root_pos_w.torch[:,:2].clone()
        self.travel_yaw=euler_xyz_from_quat(self.robot.data.root_quat_w.torch)[2].clone()
        self.travel_axis=torch.zeros((self.num_envs,2),device=self.device)
        self.travel_step=torch.full((self.num_envs,),-1,device=self.device,dtype=torch.long)

    def _reset_travel_statistics(self,ids):
        state=getattr(self._env,'_leg_contact',None)
        if state is not None:
            for key in ('duration','touched','failed'):state[key][ids]=0
            if 'samples' in state:state['samples'][ids]=0
        for name in ('travel_expected','travel_progress','travel_peak','travel_radius','tilt_duration'):getattr(self,name)[ids]=0
        self.travel_failed[ids]=False;self.travel_previous[ids]=self.robot.data.root_pos_w.torch[ids,:2];self.travel_step[ids]=-1
        yaw=euler_xyz_from_quat(self.robot.data.root_quat_w.torch[ids])[2];self.travel_yaw[ids]=yaw
        yaw=torch.round(yaw/(math.pi/2))*(math.pi/2);self.travel_axis[ids]=torch.stack((yaw.cos(),yaw.sin()),1)

    def accumulate(self,ids):
        ids=env_indices(ids,self.num_envs,self.device)
        step=self._env.common_step_counter
        ids=ids[(self._env.episode_length_buf[ids]>0)&(self.travel_step[ids]!=step)]
        if not len(ids):return
        position=self.robot.data.root_pos_w.torch[ids,:2];delta=position-self.travel_previous[ids]
        command=self.command[ids,:2];speed=command.norm(dim=1);yaw=self.travel_yaw[ids]
        direction=torch.stack((yaw.cos()*command[:,0]-yaw.sin()*command[:,1],yaw.sin()*command[:,0]+yaw.cos()*command[:,1]),1)/speed.clamp_min(1e-6)[:,None]
        budget=speed*self._env.step_dt;self.travel_expected[ids]+=budget
        self.travel_progress[ids]+=torch.minimum((delta*direction).sum(1).clamp_min(0),budget)
        offset=position-self._env.scene.env_origins[ids,:2]
        self.travel_peak[ids]=torch.maximum(self.travel_peak[ids],(offset*self.travel_axis[ids]).sum(1))
        self.travel_radius[ids]=torch.maximum(self.travel_radius[ids],offset.abs().amax(1))
        bad,inverted=tilt_flags(self.robot.data.projected_gravity_b.torch[ids])
        self.tilt_duration[ids]=torch.where(bad,self.tilt_duration[ids]+self._env.step_dt,0.)
        self.travel_failed[ids]|=inverted|(self.tilt_duration[ids]>=.2)
        self.travel_previous[ids]=position;self.travel_yaw[ids]=euler_xyz_from_quat(self.robot.data.root_quat_w.torch[ids])[2]
        self.travel_step[ids]=step


class ThunderVelocityCommand(TerrainProgress,lab_mdp.UniformVelocityCommand):
    """Legacy command sampler retained for existing policy diagnostics."""

    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        if cfg.rel_standing_envs+cfg.rel_pure_yaw_envs+cfg.rel_pure_lateral_envs>1:
            raise ValueError('command mode proportions exceed one')
        self.is_pure_yaw_env=torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)
        self.is_pure_lateral_env=torch.zeros_like(self.is_pure_yaw_env)
        self.was_on_stairs=torch.zeros_like(self.is_pure_yaw_env)
        self.stair_heading=torch.zeros(self.num_envs,device=self.device)
        self._init_travel_statistics()

    def _set_stair_targets(self,ids):
        if not len(ids):return
        yaw=euler_xyz_from_quat(self.robot.data.root_quat_w.torch[ids])[2]
        self.stair_heading[ids]=torch.round(yaw/(math.pi/2))*(math.pi/2)+torch.empty(len(ids),device=self.device).uniform_(-math.pi/18,math.pi/18)
        self.vel_command_b[ids,0]=torch.empty(len(ids),device=self.device).uniform_(.25,.5)
        self.vel_command_b[ids,1]=0.;self.is_pure_yaw_env[ids]=False;self.is_pure_lateral_env[ids]=False;self.is_heading_env[ids]=False

    def _constrain_stairs(self,mask):
        ids=mask.nonzero().flatten()
        if not len(ids):return
        yaw=euler_xyz_from_quat(self.robot.data.root_quat_w.torch[ids])[2]
        self.vel_command_b[ids,0]=self.vel_command_b[ids,0].clamp(.25,.5)
        self.vel_command_b[ids,1]=0.
        self.vel_command_b[ids,2]=(.5*wrap_to_pi(self.stair_heading[ids]-yaw)).clamp(-.2,.2)
        self.vel_command_b[ids[self.is_standing_env[ids]]]=0.

    def _resample_command(self,env_ids):
        ids=env_indices(env_ids,self.num_envs,self.device)
        probability=self.cfg.rel_standing_envs;self.cfg.rel_standing_envs=0.
        try:super()._resample_command(ids)
        finally:self.cfg.rel_standing_envs=probability
        self.vel_command_b[ids,:2]*=(self.vel_command_b[ids,:2].norm(dim=1)>.2)[:,None]
        mode=torch.rand(len(ids),device=self.device);yaw_end=probability+self.cfg.rel_pure_yaw_envs
        standing=mode<probability;pure_yaw=(mode>=probability)&(mode<yaw_end)
        lateral=(mode>=yaw_end)&(mode<yaw_end+self.cfg.rel_pure_lateral_envs)
        self.is_standing_env[ids]=standing;self.is_pure_yaw_env[ids]=pure_yaw;self.is_pure_lateral_env[ids]=lateral
        self.is_heading_env[ids[standing|pure_yaw|lateral]]=False;self.vel_command_b[ids[standing]]=0.
        for mask,axis,limits in ((pure_yaw,2,self.cfg.ranges.ang_vel_z),(lateral,1,self.cfg.ranges.lin_vel_y)):
            selected=ids[mask]
            if len(selected):
                value=torch.empty(len(selected),device=self.device).uniform_(*limits)
                value=torch.where(value>=0,value.clamp(min=.2),value.clamp(max=-.2))
                self.vel_command_b[selected]=0.;self.vel_command_b[selected,axis]=value
        mask=stairs(self._env);self._set_stair_targets(ids[mask[ids]]);self._constrain_stairs(mask)

    def _update_command(self):
        super()._update_command();mask=stairs(self._env)
        leaving=self.was_on_stairs&~mask
        if leaving.any():self._resample_command(leaving.nonzero().flatten())
        self._set_stair_targets((mask&~self.was_on_stairs).nonzero().flatten())
        self._constrain_stairs(mask);self.was_on_stairs=mask

    def reset(self,env_ids=None):
        ids=env_indices(env_ids,self.num_envs,self.device)
        result=super().reset(ids)
        self._reset_travel_statistics(ids)
        return result

    def _update_metrics(self):
        super()._update_metrics();self.accumulate(torch.arange(self.num_envs,device=self.device))

@configclass
class ThunderVelocityCommandCfg(lab_mdp.UniformVelocityCommandCfg):
    class_type: type=ThunderVelocityCommand
    rel_pure_yaw_envs: float=.1
    rel_pure_lateral_envs: float=.1


def terrain_levels(env,env_ids):
    ids=env_indices(env_ids,env.num_envs,env.device)
    terrain=env.scene.terrain;robot=env.scene['robot'];term=env.command_manager.get_term('base_velocity')
    term.accumulate(ids);expected=term.travel_expected[ids]
    delta=robot.data.root_pos_w.torch[ids,:2]-env.scene.env_origins[ids,:2]
    forward=(delta*term.travel_axis[ids]).sum(1);lateral=delta[:,0]*term.travel_axis[ids,1]-delta[:,1]*term.travel_axis[ids,0]
    failed=term.travel_failed[ids]|env.termination_manager.terminated[ids]
    bad,inverted=tilt_flags(robot.data.projected_gravity_b.torch[ids]);stable=~bad&~inverted
    contacts=getattr(env,'_leg_contact',None)
    if contacts is not None:stable&=~contacts['touched'][ids]
    stair=stairs(env,assigned=True)[ids]
    crossed=torch.where(stair,torch.minimum(torch.maximum(forward,term.travel_peak[ids]),forward),term.travel_radius[ids])
    stable&=~stair|(lateral.abs()<1.5)
    moving=expected>.5;tracked=term.travel_progress[ids]>=expected*.5
    up=moving&~failed&stable&tracked&(crossed>terrain.cfg.terrain_generator.size[0]/2)
    down=~up&(failed|(moving&~tracked))
    terrain.update_env_origins(ids,up,down)
    return terrain.terrain_levels.float().mean()


def terrain_out_of_bounds(env,distance_buffer=3.):
    gen=env.scene.terrain.cfg.terrain_generator;xy=env.scene['robot'].data.root_pos_w.torch[:,:2]
    extent=torch.tensor([gen.num_rows*gen.size[0],gen.num_cols*gen.size[1]],device=env.device)/2+gen.border_width-distance_buffer
    return (xy.abs()>extent).any(1)


def terrain_tile_exit(env):
    """End at the assigned tile boundary before neighbouring terrain affects its grade."""
    size=torch.tensor(env.scene.terrain.cfg.terrain_generator.size,device=env.device)
    offset=env.scene['robot'].data.root_pos_w.torch[:,:2]-env.scene.env_origins[:,:2]
    return (offset.abs()>size/2).any(1)


def body_inverted(env):
    """A body tilted past vertical is a failure; a normal 40-degree climb is not."""
    return env.scene['robot'].data.projected_gravity_b.torch[:,2]>=0
