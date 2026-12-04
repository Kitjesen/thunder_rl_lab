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
from isaaclab.utils.math import euler_xyz_from_quat,quat_from_euler_xyz,wrap_to_pi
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
    use_surface_normal: bool = False
    min_normal_cos: float = math.cos(math.radians(45.0))

    def __post_init__(self):
        if not isinstance(self.use_surface_normal, bool):
            raise ValueError("use_surface_normal must be a boolean")
        values = (self.target_height, self.tolerance, self.max_reference_speed,
                  self.max_reference_lag, self.min_valid_fraction, self.min_normal_cos)
        if not all(math.isfinite(x) for x in values):
            raise ValueError("height settings must be finite")
        if self.target_height <= 0 or not 0 <= self.tolerance < self.target_height:
            raise ValueError("require target_height > tolerance >= 0")
        if self.max_reference_speed <= 0 or self.max_reference_lag <= 0:
            raise ValueError("reference speed and lag must be positive")
        if not 0 < self.min_valid_fraction <= 1:
            raise ValueError("min_valid_fraction must be in (0, 1]")
        if not 0 < self.min_normal_cos <= 1:
            raise ValueError("min_normal_cos must be in (0, 1]")


def _surface_normal_cos(hits_w: torch.Tensor, min_cos: float) -> torch.Tensor:
    """Estimate terrain cos(slope_angle) by fitting z = a*x + b*y + c over finite crop rays."""
    finite = torch.isfinite(hits_w).all(dim=-1)
    fin_cnt = finite.sum(dim=1)
    pts = torch.where(finite.unsqueeze(-1), hits_w, 0.0)
    mean = pts.sum(dim=1, keepdim=True) / fin_cnt.clamp_min(1).view(-1, 1, 1)
    centered = torch.where(finite.unsqueeze(-1), pts - mean, 0.0)
    dx, dy, dz = centered[:, :, 0], centered[:, :, 1], centered[:, :, 2]
    sxx = (dx * dx).sum(dim=1)
    syy = (dy * dy).sum(dim=1)
    sxy = (dx * dy).sum(dim=1)
    sxz = (dx * dz).sum(dim=1)
    syz = (dy * dz).sum(dim=1)
    det = sxx * syy - sxy * sxy
    well_cond = (fin_cnt >= 3) & (det > 1.0e-6)
    safe_det = torch.where(well_cond, det, 1.0)
    a = torch.where(well_cond, (sxz * syy - syz * sxy) / safe_det, 0.0)
    b = torch.where(well_cond, (sxx * syz - sxy * sxz) / safe_det, 0.0)
    return torch.rsqrt(1.0 + a * a + b * b).clamp(min=float(min_cos), max=1.0)


class HeightReference:
    """Track a cropped ground estimate; return an unweighted squared height cost.

    When ``normal_cos`` is supplied (via ``use_surface_normal=True``), multiplies vertical
    ground clearance by the terrain plane normal cosine so 40-deg slopes measure true
    surface-normal clearance rather than squashing the chassis vertically.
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

    def step(self, base_z, hits_z, normal_cos=None):
        if base_z.shape != self.ground_z.shape or hits_z.ndim != 2:
            raise ValueError("expected base_z [N], hits_z [N, rays]")
        if hits_z.shape[0] != len(base_z) or hits_z.shape[1] == 0:
            raise ValueError("height scan requires at least one ray per environment")
        if base_z.device != self.ground_z.device or hits_z.device != base_z.device:
            raise ValueError("state, base, and rays must use the same device")
        cos_val = 1.0
        if normal_cos is not None:
            if normal_cos.shape != self.ground_z.shape:
                raise ValueError("expected normal_cos [N]")
            if normal_cos.device != self.ground_z.device:
                raise ValueError("state, base, rays, and normal_cos must use the same device")
            cos_val = torch.where(
                torch.isfinite(normal_cos),
                normal_cos.clamp(min=self.options.min_normal_cos, max=1.0),
                1.0,
            )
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
        self.relative_height = torch.where(valid, (base_z - self.ground_z) * cos_val, 0)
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
        hits_w = tensor(env.scene.sensors[sensor_cfg.name].data.ray_hits_w)[:, self.crop, :]
        hits_z = hits_w[:, :, 2]
        normal_cos = (
            _surface_normal_cos(hits_w, self.reference.options.min_normal_cos)
            if self.reference.options.use_surface_normal
            else None
        )
        return self.reference.step(base_z, hits_z, normal_cos=normal_cos)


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
SLOPE_TERRAINS = ('hf_pyramid_slope', 'hf_pyramid_slope_inv')
STAIRS_DOWN_TERRAINS = ('pyramid_stairs',)
CLIMBING_OBSTACLE_TERRAINS = ('pyramid_stairs_inv', 'boxes', 'random_rough', 'wave')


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


def flat_rolling_posture_l1(env, asset_cfg, command_name='base_velocity', flat_moving_scale=8.0,
                            stand_still_scale=10.0, slope_scale=1.0, stairs_down_scale=1.0,
                            stand_cmd_idxs=(0, 1, 2), l2_scale=0.0):
    """Hold tight POSE on flat, prevent slope/stairs_down leg sprawl, and leave climbing obstacles compliant."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    diff = data.joint_pos.torch[:, ids] - data.default_joint_pos.torch[:, ids]
    dev = diff.abs().sum(dim=1)
    if float(l2_scale) != 0.0:
        dev = dev + float(l2_scale) * diff.square().sum(dim=1)
    cmd = env.command_manager.get_command(command_name)[:, list(stand_cmd_idxs)]
    standing = torch.linalg.vector_norm(cmd, dim=1) < 1.0e-3
    on_flat = _terrain_type_mask(env, ('flat',))
    on_slope = _terrain_type_mask(env, SLOPE_TERRAINS)
    on_stairs_down = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
    scale = torch.where(
        on_flat & standing, float(stand_still_scale),
        torch.where(
            on_flat, float(flat_moving_scale),
            torch.where(
                on_slope, float(slope_scale),
                torch.where(on_stairs_down, float(stairs_down_scale), 1.0),
            ),
        ),
    )
    return scale * dev


def flat_orientation_l2(env):
    """Penalize chassis pitch/roll (gx^2 + gy^2) strictly on flat terrain; zero on slopes/stairs/obstacles."""
    g = env.scene['robot'].data.projected_gravity_b.torch
    tilt_sq = g[:, 0].square() + g[:, 1].square()
    return torch.where(_terrain_type_mask(env, ('flat',)), tilt_sq, 0.0)


def smooth_terrain_leg_vel_l2(env, asset_cfg, smooth_scale=20.0,
                              smooth_terrains=SMOOTH_ROLLING_TERRAINS, max_penalty=500.0):
    """Damp oscillatory leg pumping strongly on flat/slopes while staying light on stairs/boxes."""
    data = env.scene[asset_cfg.name].data
    vel_sq = data.joint_vel.torch[:, asset_cfg.joint_ids].square().sum(dim=1).clamp(max=float(max_penalty))
    on_smooth = _terrain_type_mask(env, smooth_terrains)
    return torch.where(on_smooth, float(smooth_scale), 1.0) * vel_sq


def smooth_leg_symmetry_l2(env, asset_cfg, command_name='base_velocity', lateral_cmd_idxs=(1, 2),
                           lateral_std=0.35, smooth_terrains=SMOOTH_ROLLING_TERRAINS,
                           slope_scale=1.0, max_penalty=4.0):
    """Penalize L/R sagittal asymmetry ((q_R + q_L)^2) on flat and smooth slopes, gated down on turns."""
    robot = env.scene[asset_cfg.name]
    data = robot.data
    ids = list(asset_cfg.joint_ids)
    q = data.joint_pos.torch
    joint_names = getattr(robot, 'joint_names', None)
    right_ids, left_ids = [], []
    if joint_names is not None:
        by_name = {joint_names[idx]: idx for idx in ids}
        for idx in ids:
            name = joint_names[idx]
            if name.startswith('fr_'):
                mate = by_name.get('fl_' + name[3:])
            elif name.startswith('rr_'):
                mate = by_name.get('rl_' + name[3:])
            else:
                mate = None
            if mate is not None:
                right_ids.append(idx)
                left_ids.append(mate)
    if not right_ids:
        if len(ids) == 12:
            right_ids = ids[0:3] + ids[6:9]
            left_ids = ids[3:6] + ids[9:12]
        elif len(ids) % 2 == 0:
            right_ids = ids[0::2]
            left_ids = ids[1::2]
    asym_sq = (q[:, right_ids] + q[:, left_ids]).square().sum(dim=1).clamp(max=float(max_penalty))
    cmd_all = env.command_manager.get_command(command_name)
    cmd = cmd_all[:, 1:3] if tuple(lateral_cmd_idxs) == (1, 2) else cmd_all[:, list(lateral_cmd_idxs)]
    lat_sq = (
        cmd[:, 0].square() + (0.5 * cmd[:, 1]).square()
        if cmd.shape[1] == 2
        else cmd.square().sum(dim=1)
    )
    lat_gate = torch.exp(-lat_sq / (float(lateral_std) ** 2))
    on_smooth = _terrain_type_mask(env, smooth_terrains)
    if float(slope_scale) != 1.0:
        on_slope = on_smooth & _terrain_type_mask(env, SLOPE_TERRAINS)
        terrain_scale = torch.where(on_slope, float(slope_scale), torch.where(on_smooth, 1.0, 0.0))
    else:
        terrain_scale = on_smooth.float()
    return terrain_scale * lat_gate * asym_sq


def smooth_terrain_wheel_airborne(env, sensor_cfg, force_threshold=10.0,
                                  smooth_terrains=SMOOTH_ROLLING_TERRAINS, slope_scale=1.0,
                                  stairs_down_scale=0.0):
    """Count airborne wheels (< force_threshold) on flat (1x), slopes (slope_scale), and stairs_down."""
    forces = tensor(env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w)[:, sensor_cfg.body_ids].norm(dim=-1)
    airborne = (forces < float(force_threshold)).float().sum(dim=1)
    on_smooth = _terrain_type_mask(env, smooth_terrains)
    on_slope = on_smooth & _terrain_type_mask(env, SLOPE_TERRAINS)
    on_stairs_down = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
    scale = torch.where(
        on_slope,
        float(slope_scale),
        torch.where(on_smooth, 1.0, torch.where(on_stairs_down, float(stairs_down_scale), 0.0)),
    )
    return scale * airborne


def obstacle_trot_cadence(env, sensor_cfg, command_name='base_velocity', force_threshold=10.0,
                          cmd_threshold=0.1, obstacle_terrains=CLIMBING_OBSTACLE_TERRAINS):
    """Reward crisp 2-beat diagonal trot contact (FR+RL vs FL+RR) on climbing obstacles (excludes stairs_down)."""
    forces = tensor(env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w)[:, sensor_cfg.body_ids].norm(dim=-1)
    grounded = forces > float(force_threshold)
    # Canonical WHEEL_CONTACTS order (preserve_order=True): [0:FR, 1:FL, 2:RR, 3:RL].
    trot = (grounded[:, 0] == grounded[:, 3]) & (grounded[:, 1] == grounded[:, 2]) & (grounded[:, 0] != grounded[:, 1])
    moving = torch.linalg.vector_norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > float(cmd_threshold)
    on_obstacle = _terrain_type_mask(env, obstacle_terrains)
    return (trot & moving & on_obstacle).float()


def obstacle_stride_clearance(env, sensor_cfg, command_name='base_velocity', min_air_time=0.12,
                              max_air_time=0.32, cmd_threshold=0.1,
                              obstacle_terrains=CLIMBING_OBSTACLE_TERRAINS):
    """Reward deliberate stair/obstacle foot swing clearance (0.12-0.32 s) on climbing obstacles (excludes stairs_down)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = tensor(sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids].float()
    last_air = tensor(sensor.data.last_air_time)[:, sensor_cfg.body_ids]
    max_span = max(float(max_air_time) - float(min_air_time), 0.0)
    bonus = (last_air - float(min_air_time)).clamp(min=0.0, max=max_span)
    moving = torch.linalg.vector_norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > float(cmd_threshold)
    on_obstacle = _terrain_type_mask(env, obstacle_terrains)
    return (bonus * first_contact).sum(dim=1) * (moving & on_obstacle).float()


def hip_deviation_l1(env, asset_cfg, command_name='base_velocity', lateral_cmd_idxs=(1, 2),
                     straight_scale=4.0, lateral_threshold=0.05, target_pos=None,
                     lateral_std=None, inward_scale=1.0, inward_signs=(-1.0, 1.0, 1.0, -1.0),
                     tuck_target_rad=None, l2_scale=0.0, outward_l1_scale=1.0,
                     outward_l2_scale=0.0, over_inward_rad=None, over_inward_l2_scale=0.0):
    """Penalize hip abduction deviation across all terrains, with stronger inward anti-pinch.

    Defaults preserve historical behavior; setting ``target_pos=0.0``, ``inward_scale=1.5``,
    and ``lateral_std=0.35`` holds legs near vertical on straight runs & slopes while relaxing
    smoothly during lateral/yaw maneuvering.
    """
    robot = env.scene[asset_cfg.name]
    data = robot.data
    ids = asset_cfg.joint_ids
    q_all = data.joint_pos.torch
    if isinstance(ids, slice):
        q = q_all[:, ids]
        ref_slice = ids
    else:
        ids_tuple = tuple(ids)
        ids_key = (ids_tuple, q_all.device)
        ids_cache = getattr(robot, "_thunder_hip_ids_t_cache", None)
        if ids_cache is not None and ids_cache[0] == ids_key:
            ids_t = ids_cache[1]
        else:
            ids_t = torch.as_tensor(ids_tuple, dtype=torch.long, device=q_all.device)
            robot._thunder_hip_ids_t_cache = (ids_key, ids_t)
        q = q_all.index_select(1, ids_t)
        ref_slice = ids_t
    need_signs = (
        tuck_target_rad is not None
        or float(inward_scale) != 1.0
        or float(outward_l1_scale) != 1.0
        or float(outward_l2_scale) != 0.0
        or (over_inward_rad is not None and float(over_inward_l2_scale) != 0.0)
    )
    signs = None
    if need_signs:
        sign_ids = ids_tuple if not isinstance(ids, slice) else tuple(range(q_all.shape[1])[ids])
        cache_key = (sign_ids, q.device, q.dtype)
        sign_cache = getattr(robot, "_thunder_hip_inward_signs_cache", None)
        if sign_cache is not None and sign_cache[0] == cache_key:
            signs = sign_cache[1]
        else:
            joint_names = getattr(robot, 'joint_names', None)
            if joint_names is not None and all(joint_names[idx].startswith(('fr_', 'fl_', 'rr_', 'rl_')) for idx in sign_ids):
                sign_list = [(-1.0 if joint_names[idx].startswith(('fr_', 'rl_')) else 1.0) for idx in sign_ids]
            else:
                sign_list = list(inward_signs[:len(sign_ids)])
            signs = torch.as_tensor(sign_list, device=q.device, dtype=q.dtype)
            robot._thunder_hip_inward_signs_cache = (cache_key, signs)
    if tuck_target_rad is not None:
        ref = float(tuck_target_rad) * signs
    elif target_pos is None:
        def_pos = data.default_joint_pos.torch
        ref = def_pos[:, ref_slice] if isinstance(ref_slice, slice) else def_pos.index_select(1, ref_slice)
    else:
        ref = float(target_pos)
    err = q - ref
    mag = err.abs()
    if float(inward_scale) != 1.0:
        inward = (q * signs) > 0.0
        mag = torch.where(inward, float(inward_scale) * mag, mag)
    per_joint = mag
    if float(l2_scale) != 0.0:
        per_joint = per_joint + float(l2_scale) * err.square()
    if signs is not None:
        q_in = q * signs
        if float(outward_l1_scale) != 1.0 or float(outward_l2_scale) != 0.0:
            out = (-q_in).clamp(min=0.0)
            if float(outward_l1_scale) != 1.0:
                per_joint = per_joint + (float(outward_l1_scale) - 1.0) * out
            if float(outward_l2_scale) != 0.0:
                per_joint = per_joint + float(outward_l2_scale) * out.square()
        if over_inward_rad is not None and float(over_inward_l2_scale) != 0.0:
            over_in = (q_in - float(over_inward_rad)).clamp(min=0.0)
            per_joint = per_joint + float(over_inward_l2_scale) * over_in.square()
    dev = per_joint.sum(dim=1)
    cmd_all = env.command_manager.get_command(command_name)
    cmd = cmd_all[:, 1:3] if tuple(lateral_cmd_idxs) == (1, 2) else cmd_all[:, list(lateral_cmd_idxs)]
    if lateral_std is not None:
        lat_sq = (
            cmd[:, 0].square() + (0.5 * cmd[:, 1]).square()
            if cmd.shape[1] == 2
            else cmd.square().sum(dim=1)
        )
        scale = 1.0 + (float(straight_scale) - 1.0) * torch.exp(-lat_sq / (float(lateral_std) ** 2))
        return scale * dev
    straight = torch.linalg.vector_norm(cmd, dim=1) < lateral_threshold
    return torch.where(straight, straight_scale * dev, dev)


def terrain_aware_undesired_contacts(env, threshold, sensor_cfg, smooth_threshold=10.0,
                                     smooth_scale=2.0, smooth_terrains=SMOOTH_ROLLING_TERRAINS):
    """Penalize non-wheel contacts with tighter threshold and higher weight on flat/slopes."""
    forces = tensor(env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w_history)
    peak = torch.linalg.norm(forces[:, :, sensor_cfg.body_ids], dim=-1).amax(dim=1)
    on_smooth = _terrain_type_mask(env, smooth_terrains)
    eff_thresh = torch.where(on_smooth, float(smooth_threshold), float(threshold)).unsqueeze(1)
    scale = torch.where(on_smooth, float(smooth_scale), 1.0)
    return (peak > eff_thresh).float().sum(dim=1) * scale


def excess_tilt_l2(env, max_pitch_deg=42.0, max_roll_deg=10.0):
    """Quadratic penalty for pitch/roll exceeding comfortable stair/slope deadbands.

    Uses decoupled pitch/roll elevation angles from projected gravity so a 40-deg pitch
    slope never inflates lateral roll, leaves pitch <= max_pitch_deg and roll <= max_roll_deg
    unpenalized, and strongly penalizes 50-69 deg rearing.
    """
    g = env.scene['robot'].data.projected_gravity_b.torch
    down = (-g[:, 2]).clamp_min(1.0e-6)
    pitch = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
    roll = torch.atan2(g[:, 1].abs(), torch.hypot(g[:, 0], down))
    pitch_excess = (pitch - math.radians(max_pitch_deg)).clamp_min(0.0)
    roll_excess = (roll - math.radians(max_roll_deg)).clamp_min(0.0)
    return pitch_excess.square() + roll_excess.square()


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

    def _accumulate_mask(self,active,step):
        """Branchless full-batch travel accumulation avoiding GPU->CPU nonzero syncs."""
        position=self.robot.data.root_pos_w.torch[:,:2];delta=position-self.travel_previous
        command=self.command[:,:2];speed=command.norm(dim=1);yaw=self.travel_yaw
        direction=torch.stack((yaw.cos()*command[:,0]-yaw.sin()*command[:,1],yaw.sin()*command[:,0]+yaw.cos()*command[:,1]),1)/speed.clamp_min(1e-6)[:,None]
        budget=speed*self._env.step_dt
        self.travel_expected.copy_(torch.where(active,self.travel_expected+budget,self.travel_expected))
        self.travel_progress.copy_(torch.where(active,self.travel_progress+torch.minimum((delta*direction).sum(1).clamp_min(0),budget),self.travel_progress))
        offset=position-self._env.scene.env_origins[:,:2]
        self.travel_peak.copy_(torch.where(active,torch.maximum(self.travel_peak,(offset*self.travel_axis).sum(1)),self.travel_peak))
        self.travel_radius.copy_(torch.where(active,torch.maximum(self.travel_radius,offset.abs().amax(1)),self.travel_radius))
        bad,inverted=tilt_flags(self.robot.data.projected_gravity_b.torch)
        self.tilt_duration.copy_(torch.where(active,torch.where(bad,self.tilt_duration+self._env.step_dt,0.),self.tilt_duration))
        self.travel_failed.copy_(torch.where(active,self.travel_failed|inverted|(self.tilt_duration>=.2),self.travel_failed))
        active_col=active.unsqueeze(1)
        self.travel_previous.copy_(torch.where(active_col,position,self.travel_previous))
        self.travel_yaw.copy_(torch.where(active,euler_xyz_from_quat(self.robot.data.root_quat_w.torch)[2],self.travel_yaw))
        self.travel_step.copy_(torch.where(active,step,self.travel_step))

    def accumulate(self,ids):
        if ids is None:
            step=self._env.common_step_counter
            active=(self._env.episode_length_buf>0)&(self.travel_step!=step)
            self._accumulate_mask(active,step)
            return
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
    xy=env.scene['robot'].data.root_pos_w.torch[:,:2]
    extent = getattr(env, '_thunder_oob_extent', None)
    if extent is None or extent.device != xy.device or extent.dtype != xy.dtype:
        gen=env.scene.terrain.cfg.terrain_generator
        extent=torch.tensor([gen.num_rows*gen.size[0],gen.num_cols*gen.size[1]],device=xy.device,dtype=xy.dtype)/2+gen.border_width-distance_buffer
        env._thunder_oob_extent = extent
    return (xy.abs()>extent).any(1)


def terrain_tile_exit(env):
    """End at the assigned tile boundary before neighbouring terrain affects its grade."""
    offset=env.scene['robot'].data.root_pos_w.torch[:,:2]-env.scene.env_origins[:,:2]
    size = getattr(env, '_thunder_tile_half_size', None)
    if size is None or size.device != offset.device or size.dtype != offset.dtype:
        size=torch.tensor(env.scene.terrain.cfg.terrain_generator.size,device=offset.device,dtype=offset.dtype)/2
        env._thunder_tile_half_size = size
    return (offset.abs()>size).any(1)


def body_inverted(env):
    """A body tilted past vertical is a failure; a normal 40-degree climb is not."""
    return env.scene['robot'].data.projected_gravity_b.torch[:,2]>=0
