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
from ..config import (
    KNEE_COLLAPSE_EXT_SIGNS,
    KNEE_COLLAPSE_MAX_FLEX_RAD,
    STAIRS_DOWN_IMPACT_SCALE_N,
    STAIRS_DOWN_IMPACT_THRESHOLD_N,
    STAIRS_DOWN_MAX_VZ_MPS,
    STAIRS_DOWN_SOFT_DESCENT_MAX_PENALTY,
    STAIR_STRAIGHT_MAX_PENALTY,
    STAIR_STRAIGHT_YAW_DEADBAND_RAD,
    THUNDER_WHEEL_RADIUS_M,
    URDF_WHEEL_AXIS_SIGNS,
    WHEEL_SLIP_DEADBAND_MPS,
)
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
    l1_scale: float = 0.0
    climb_target_boost_m: float = 0.0
    climb_upper_tolerance_m: float = 0.0
    climb_min_ptp_m: float = 0.03
    climb_nose_margin_m: float = 0.0

    def __post_init__(self):
        if not isinstance(self.use_surface_normal, bool):
            raise ValueError("use_surface_normal must be a boolean")
        values = (self.target_height, self.tolerance, self.max_reference_speed,
                  self.max_reference_lag, self.min_valid_fraction, self.min_normal_cos,
                  self.l1_scale, self.climb_target_boost_m, self.climb_upper_tolerance_m,
                  self.climb_min_ptp_m, self.climb_nose_margin_m)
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
        if (self.l1_scale < 0 or self.climb_target_boost_m < 0 or self.climb_upper_tolerance_m < 0
                or self.climb_min_ptp_m < 0 or self.climb_nose_margin_m < 0):
            raise ValueError("l1_scale and climb height boosts must be non-negative")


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

    def step(self, base_z, hits_z, normal_cos=None, climb_mask=None):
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
        if climb_mask is not None and self.options.climb_nose_margin_m > 0.0:
            cm_nose = climb_mask.to(device=base_z.device, dtype=torch.bool) & valid
            if bool(cm_nose.any()):
                neg_inf = torch.full_like(hits_z, -float("inf"))
                max_z = torch.where(finite, hits_z, neg_inf).max(dim=1).values
                nose_floor = torch.where(cm_nose, max_z - float(self.options.climb_nose_margin_m), raw)
                raw = torch.where(cm_nose, torch.maximum(raw, nose_floor), raw)
        first = valid & ~self.initialized
        previous = self.ground_z
        limited = previous + torch.clamp(raw - previous, -self.max_step, self.max_step)
        self.ground_z = torch.where(first, raw, torch.where(valid, limited, previous))
        self.initialized |= valid
        self.lag = torch.where(valid, torch.abs(raw - self.ground_z), 0)
        self.active = valid & (self.lag <= self.options.max_reference_lag)
        # Missing data never produces a fabricated height penalty.
        self.relative_height = torch.where(valid, (base_z - self.ground_z) * cos_val, 0)
        if climb_mask is not None and (
            self.options.climb_target_boost_m > 0.0 or self.options.climb_upper_tolerance_m > 0.0
        ):
            cm = climb_mask.to(device=base_z.device, dtype=torch.bool)
            target = torch.where(
                cm,
                torch.full_like(self.relative_height, self.options.target_height + self.options.climb_target_boost_m),
                torch.full_like(self.relative_height, self.options.target_height),
            )
            hi_tol = torch.where(
                cm,
                torch.full_like(self.relative_height, self.options.tolerance + self.options.climb_upper_tolerance_m),
                torch.full_like(self.relative_height, self.options.tolerance),
            )
            diff = self.relative_height - target
            error = torch.where(
                diff >= 0.0,
                (diff - hi_tol).clamp_min(0.0),
                (-diff - self.options.tolerance).clamp_min(0.0),
            )
        else:
            error = (torch.abs(self.relative_height - self.options.target_height)
                     - self.options.tolerance).clamp_min(0)
        cost = error.square()
        if self.options.l1_scale > 0.0:
            cost = cost + float(self.options.l1_scale) * error
        return torch.where(self.active, cost, 0)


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
        climb_mask = None
        if (
            self.reference.options.climb_target_boost_m > 0.0
            or self.reference.options.climb_upper_tolerance_m > 0.0
            or self.reference.options.climb_nose_margin_m > 0.0
        ):
            finite = torch.isfinite(hits_z)
            z_hi = torch.where(finite, hits_z, torch.full_like(hits_z, -1.0e6)).max(dim=1).values
            z_lo = torch.where(finite, hits_z, torch.full_like(hits_z, 1.0e6)).min(dim=1).values
            non_flat = (finite.sum(dim=1) >= 2) & ((z_hi - z_lo) > float(self.reference.options.climb_min_ptp_m))
            try:
                on_stairs_up = _terrain_type_mask(env, STAIRS_UP_TERRAINS)
                climb_mask = on_stairs_up & non_flat
            except Exception:
                climb_mask = None
        return self.reference.step(base_z, hits_z, normal_cos=normal_cos, climb_mask=climb_mask)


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
    return (
        masks.get('pyramid_stairs',zero)
        |masks.get('pyramid_stairs_inv',zero)
        |masks.get('wide_stairs_up',zero)
        |masks.get('wide_stairs_down',zero)
    )


def ramp_stairs(env,assigned=False):
    masks=(get_assigned_terrain_masks if assigned else get_terrain_masks)(env)
    zero=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
    return (
        masks.get('ramp_stair_split_up',zero)
        |masks.get('ramp_stair_split_down',zero)
        |masks.get('irregular_stairs',zero)
    )


def corridor_x_terrains(env,assigned=False):
    """Terrains whose primary travel corridor runs along +-X (align spawn yaw to 0 or pi)."""
    masks=(get_assigned_terrain_masks if assigned else get_terrain_masks)(env)
    zero=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
    out=zero
    for name in (
        'ramp_stair_split_up',
        'ramp_stair_split_down',
        'irregular_stairs',
        'slope_bridge',
        'single_curb_step',
        'split_curb_rubble',
        'offset_pavers',
        'deep_trench',
        'skew_threshold',
    ):
        out=out|masks.get(name,zero)
    return out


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
    return (tensor(data.joint_vel)[:,ids]*tensor(data.applied_torque)[:,ids]).abs().sum(1)


def terrain_aware_joint_torques_l2(
    env,
    asset_cfg,
    hip_cfg=None,
    smooth_hip_scale=0.0,
    stand_hip_scale=0.0,
    stand_cmd_max=0.05,
    stand_vel_max=0.15,
    smooth_terrains=None,
    height_sensor_cfg=None,
    local_flat_x=(-0.5, 0.55),
    local_flat_y=(-0.4, 0.4),
    local_flat_max_ptp_m=0.03,
    command_name='base_velocity',
    lateral_cmd_idxs=(1, 2),
    lateral_std=0.22,
):
    """L2 torque cost on thigh+calf everywhere plus smooth-straight & standing hip thermal relief.

    Stairs, boxes, pavers, rough, and active lateral/yaw maneuvers keep hips 100% exempt so stair
    anti-splay stiffness and omnidirectional swing torque are completely unaffected. L/R mirror invariant.
    """
    data = env.scene[asset_cfg.name].data
    tau = tensor(data.applied_torque)
    cost = tau[:, asset_cfg.joint_ids].square().sum(dim=1)
    if hip_cfg is not None and (float(smooth_hip_scale) > 0.0 or float(stand_hip_scale) > 0.0):
        hip_tau_sq = tau[:, hip_cfg.joint_ids].square().sum(dim=1)
        s_terrains = SMOOTH_ROLLING_TERRAINS if smooth_terrains is None else smooth_terrains
        on_smooth = _terrain_type_mask(env, s_terrains) | _local_flat_mask_cfg(
            env, height_sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
        )
        gate = _lateral_maneuver_gate(env, command_name, lateral_cmd_idxs, lateral_std=lateral_std)
        if gate is None:
            gate = torch.ones_like(hip_tau_sq)
        hip_mult = float(smooth_hip_scale) * gate
        if float(stand_hip_scale) > 0.0:
            cmd = env.command_manager.get_command(command_name)
            cmd_zero = torch.linalg.vector_norm(cmd, dim=1) < float(stand_cmd_max)
            if getattr(data, 'root_lin_vel_b', None) is not None:
                vel_low = torch.linalg.vector_norm(tensor(data.root_lin_vel_b)[:, :2], dim=1) < float(stand_vel_max)
            else:
                vel_low = torch.ones_like(cmd_zero)
            standing = cmd_zero & vel_low
            hip_mult = torch.where(standing, torch.clamp_min(hip_mult, float(stand_hip_scale)), hip_mult)
        cost = cost + torch.where(on_smooth, hip_mult * hip_tau_sq, 0.0)
    return cost


def terrain_aware_wheel_torques_l2(
    env,
    asset_cfg,
    opposing_brake_scale: float = 0.0,
    opposing_brake_power_scale: float = 0.0,
    max_opposing_power_w: float = 80.0,
    stand_wheel_scale: float = 0.0,
    stand_cmd_max: float = 0.05,
    stand_vel_max: float = 0.12,
    smooth_terrains=None,
    height_sensor_cfg=None,
    local_flat_x=(-0.5, 0.55),
    local_flat_y=(-0.4, 0.4),
    local_flat_max_ptp_m=0.03,
    command_name: str = 'base_velocity',
    min_cmd_vx: float = 0.25,
    max_lat_cmd: float = 0.05,
):
    """L2 wheel torque cost + linear opposing-brake negative-power guard + standing wheel relief.

    Forward uphill thrust on 28-40 deg ramps pays only the gentle baseline wheel_torques_l2 weight,
    while wheels braking against the commanded straight driving direction on flat/smooth terrain pay
    both quadratic opposing-torque and linear negative mechanical power penalties. Standing on smooth
    ground additionally suppresses front-vs-rear static wheel tug-of-war. Exact L/R mirror invariant.
    """
    data = env.scene[asset_cfg.name].data
    tau = tensor(data.applied_torque)[:, asset_cfg.joint_ids]
    tau_sq_sum = tau.square().sum(dim=1)
    cost = tau_sq_sum
    need_smooth = (
        (float(opposing_brake_scale) > 0.0 or float(opposing_brake_power_scale) > 0.0 or float(stand_wheel_scale) > 0.0)
        and tau.shape[1] == 4
    )
    if need_smooth:
        cmd = env.command_manager.get_command(command_name)
        s_terrains = SMOOTH_ROLLING_TERRAINS if smooth_terrains is None else smooth_terrains
        on_smooth = _terrain_type_mask(env, s_terrains) | _local_flat_mask_cfg(
            env, height_sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
        )
        if float(opposing_brake_scale) > 0.0 or float(opposing_brake_power_scale) > 0.0:
            cmd_vx = cmd[:, 0]
            straight_cruise = (
                (cmd_vx.abs() >= float(min_cmd_vx))
                & (cmd[:, 1].abs() < float(max_lat_cmd))
                & (cmd[:, 2].abs() < float(max_lat_cmd))
            )
            vel_x = tensor(data.root_lin_vel_b)[:, 0] if getattr(data, 'root_lin_vel_b', None) is not None else cmd_vx
            sign_cmd = torch.sign(cmd_vx)
            moving_with_cmd = (vel_x * cmd_vx) > 0.05
            active = on_smooth & straight_cruise & moving_with_cmd
            not_overspeed = (vel_x * sign_cmd) <= (cmd_vx.abs() + 0.10)
            if getattr(data, 'projected_gravity_b', None) is not None:
                # projected_gravity_b[:, 0] > 0 is nose-down; product > 0 means descending along commanded vx.
                not_downhill = (tensor(data.projected_gravity_b)[:, 0] * sign_cmd) <= 0.08
            else:
                not_downhill = torch.ones_like(not_overspeed)
            level_cruise = active & not_overspeed & not_downhill
            if float(opposing_brake_scale) > 0.0:
                w_sign = tau.new_tensor(URDF_WHEEL_AXIS_SIGNS)
                tau_fwd = tau * w_sign * sign_cmd.unsqueeze(1)
                opp_brake = (-tau_fwd).clamp_min(0.0)
                cost = cost + torch.where(level_cruise, float(opposing_brake_scale) * opp_brake.square().sum(dim=1), 0.0)
            if float(opposing_brake_power_scale) > 0.0 and getattr(data, 'joint_vel', None) is not None:
                w_vel = tensor(data.joint_vel)[:, asset_cfg.joint_ids]
                # Exact axis-sign and L/R mirror invariant wheel mechanical power decomposition:
                # - On level/uphill steady cruise: any negative braking power is pure waste.
                # - On downhill slopes or deceleration: only simultaneous drive-vs-brake fighting
                #   min(P_drive, P_brake) is penalized, leaving clean 4-wheel gravity braking 100% free.
                pos_power_w = (tau * w_vel).clamp_min(0.0).sum(dim=1)
                neg_power_w = (-tau * w_vel).clamp_min(0.0).sum(dim=1)
                fight_power_w = torch.minimum(pos_power_w, neg_power_w)
                waste_power_w = torch.where(not_overspeed & not_downhill, neg_power_w, fight_power_w)
                waste_power_w = waste_power_w.clamp(max=float(max_opposing_power_w))
                cost = cost + torch.where(active, float(opposing_brake_power_scale) * waste_power_w, 0.0)
        if float(stand_wheel_scale) > 0.0:
            cmd_zero = torch.linalg.vector_norm(cmd, dim=1) < float(stand_cmd_max)
            if getattr(data, 'root_lin_vel_b', None) is not None:
                vel_low = torch.linalg.vector_norm(tensor(data.root_lin_vel_b)[:, :2], dim=1) < float(stand_vel_max)
            else:
                vel_low = torch.ones_like(cmd_zero)
            if getattr(data, 'projected_gravity_b', None) is not None:
                level_pitch = tensor(data.projected_gravity_b)[:, 0].abs() <= 0.08
            else:
                level_pitch = ~_terrain_type_mask(env, SLOPE_TERRAINS)
            cost = cost + torch.where(on_smooth & cmd_zero & vel_low & level_pitch, float(stand_wheel_scale) * tau_sq_sum, 0.0)
    return cost


def leg_torque_excess_l2(
    env,
    asset_cfg,
    threshold_nm: float = 80.0,
    scale_nm: float = 20.0,
    max_penalty: float = 8.0,
):
    """Soft quadratic wall on per-joint leg torque exceeding ``threshold_nm`` (stops 120 Nm hard-leg slams).

    Zero penalty during normal standing, rolling, and smooth climbing (|tau| <= threshold_nm), while
    strongly incentivizing compliant knee absorption on 22-25 cm forward/reverse stair drops. L/R mirror invariant.
    """
    data = env.scene[asset_cfg.name].data
    tau = tensor(data.applied_torque)[:, asset_cfg.joint_ids]
    excess = ((tau.abs() - float(threshold_nm)) / max(float(scale_nm), 1.0)).clamp_min(0.0)
    return excess.square().sum(dim=1).clamp(max=float(max_penalty))


def total_power_cap_l2(
    env,
    asset_cfg,
    cap_w=550.0,
    scale_w=300.0,
    max_penalty=4.0,
    climb_cap_w=None,
    climb_terrains=None,
    climb_level_gated_terrains=None,
    climb_max_level=None,
):
    """Soft quadratic wall on whole-robot positive mechanical power above ``cap_w`` Watts.

    Leaves steady cruising, slopes, and normal stair climbs (<= cap_w) completely unpenalized
    while suppressing violent impulsive push-off spikes (> 750-1100 W). Optionally allows higher
    sustained climb wattage (``climb_cap_w``) on uphill ``climb_terrains`` and level-gated
    ``climb_level_gated_terrains`` (levels <= ``climb_max_level``) so brisk 49 kg climbing is not
    throttled by the flat-ground power cap while extreme L7-L9 stairs keep the tighter cap.
    L/R mirror-invariant.
    """
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    p_pos = (tensor(data.joint_vel)[:, ids] * tensor(data.applied_torque)[:, ids]).clamp_min(0.0).sum(dim=1)
    if climb_cap_w is not None and (climb_terrains or climb_level_gated_terrains):
        on_climb = (
            _terrain_type_mask(env, climb_terrains)
            if climb_terrains
            else torch.zeros(p_pos.shape, dtype=torch.bool, device=p_pos.device)
        )
        if climb_level_gated_terrains:
            on_climb = on_climb | _level_gated_terrain_mask(
                env, climb_level_gated_terrains, climb_max_level, p_pos.device
            )
        eff_cap = torch.where(on_climb, float(climb_cap_w), float(cap_w))
    else:
        eff_cap = float(cap_w)
    excess = ((p_pos - eff_cap) / max(float(scale_w), 1.0)).clamp_min(0.0)
    return excess.square().clamp(max=float(max_penalty))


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


SMOOTH_ROLLING_TERRAINS = ('flat', 'hf_pyramid_slope', 'hf_pyramid_slope_inv', 'slope_bridge')
CROSSFALL_TERRAINS = ('crossfall',)
SLOPE_TERRAINS = ('hf_pyramid_slope', 'hf_pyramid_slope_inv', 'slope_bridge')
STAIRS_UP_TERRAINS = ('pyramid_stairs_inv', 'wide_stairs_up', 'irregular_stairs', 'ramp_stair_split_up')
STAIRS_DOWN_TERRAINS = ('pyramid_stairs', 'wide_stairs_down', 'ramp_stair_split_down')
RAMP_STAIR_TERRAINS = ('ramp_stair_split_up', 'ramp_stair_split_down', 'irregular_stairs')
ASYMMETRIC_SPLIT_TERRAINS = ('ramp_stair_split_up', 'ramp_stair_split_down')
UPHILL_POWER_TERRAINS = STAIRS_UP_TERRAINS + ('hf_pyramid_slope_inv', 'slope_bridge')
HILL_HOLD_TERRAINS = STAIRS_UP_TERRAINS + STAIRS_DOWN_TERRAINS + SLOPE_TERRAINS + CROSSFALL_TERRAINS
ORTHO_STEP_TERRAINS = (
    'pyramid_stairs',
    'pyramid_stairs_inv',
    'wide_stairs_up',
    'wide_stairs_down',
    'irregular_stairs',
    'ramp_stair_split_up',
    'ramp_stair_split_down',
    'single_curb_step',
    'split_curb_rubble',
    'offset_pavers',
    'deep_trench',
    'boxes',
)
EXACT_STAIR_GRID_TERRAINS = ('pyramid_stairs', 'pyramid_stairs_inv', 'wide_stairs_up', 'wide_stairs_down')
NON_CLIMBING_VERTICAL_TERRAINS = (
    'flat',
    'hf_pyramid_slope',
    'pyramid_stairs',
    'wide_stairs_down',
    'ramp_stair_split_down',
    'crossfall',
)
LEVEL_PITCH_TERRAINS = (
    'flat',
    'boxes',
    'offset_pavers',
    'shallow_gutter',
    'deep_trench',
    'skew_threshold',
    'split_curb_rubble',
    'random_rough',
    'crossfall',
)
CLIMBING_OBSTACLE_TERRAINS = (
    'pyramid_stairs_inv',
    'wide_stairs_up',
    'irregular_stairs',
    'ramp_stair_split_up',
    'single_curb_step',
    'split_curb_rubble',
    'offset_pavers',
    'deep_trench',
    'skew_threshold',
    'boxes',
    'random_rough',
    'wave',
)


def _lateral_maneuver_gate(env, command_name='base_velocity', lateral_cmd_idxs=(1, 2), lateral_std=None, yaw_weight=0.5):
    """Smooth L/R-symmetric Gaussian gate in (0, 1]: 1.0 on straight runs, relaxes on vy/wz maneuvers."""
    if lateral_std is None:
        return None
    cmd = env.command_manager.get_command(command_name)[:, list(lateral_cmd_idxs)]
    lat_sq = (
        cmd[:, 0].square() + (float(yaw_weight) * cmd[:, 1]).square()
        if cmd.shape[1] == 2
        else cmd.square().sum(dim=1)
    )
    return torch.exp(-lat_sq / (float(lateral_std) ** 2))


def intended_lin_vel_xy(env, command_name: str = 'base_velocity') -> torch.Tensor:
    """Rotate body-frame XY velocity into the command's intended-heading frame.

    When ``cmd_term`` tracks ``target_heading_w``, returns ``R(yaw - target_heading_w) @ v_body_xy``:
    identical to ``v_body_xy`` when aligned with commanded heading, drops to 0 on a 90-deg stair dodge,
    and flips sign on a 180-deg U-turn (closing the body-frame spin-escape loophole without slope
    cosine distortion). Falls back to ``v_body_xy`` for legacy/mock commands without heading state.
    """
    vel_xy = tensor(env.scene['robot'].data.root_lin_vel_b)[:, :2]
    cmd_mgr = getattr(env, 'command_manager', None)
    if cmd_mgr is None or not hasattr(cmd_mgr, 'get_term'):
        return vel_xy
    try:
        cmd_term = cmd_mgr.get_term(command_name)
    except Exception:
        return vel_xy
    if cmd_term is None or not hasattr(cmd_term, 'heading_error'):
        return vel_xy
    yaw_err = cmd_term.heading_error()
    c = torch.cos(yaw_err)
    s = torch.sin(yaw_err)
    vx = c * vel_xy[:, 0] - s * vel_xy[:, 1]
    vy = s * vel_xy[:, 0] + c * vel_xy[:, 1]
    return torch.stack((vx, vy), dim=1)


def _level_gated_terrain_mask(env, terrains, max_level: int | None, device) -> torch.Tensor:
    """Boolean mask for ``terrains``, optionally restricted to ``terrain_levels <= max_level``."""
    mask = _terrain_type_mask(env, terrains)
    if max_level is not None:
        scene = getattr(env, 'scene', None)
        terrain = getattr(scene, 'terrain', None) if scene is not None else None
        if terrain is None and isinstance(scene, dict):
            terrain = scene.get('terrain')
        t_levels = getattr(terrain, 'terrain_levels', None) if terrain is not None else None
        if t_levels is not None:
            lv = tensor(t_levels).to(device=device, dtype=torch.long)
            mask = mask & (lv <= int(max_level))
    return mask


def intended_track_lin_vel_xy_exp(
    env,
    std: float = 0.5,
    command_name: str = 'base_velocity',
    smooth_std: float | None = None,
    smooth_terrains: tuple[str, ...] | None = None,
    medium_std: float | None = None,
    medium_terrains: tuple[str, ...] | None = None,
    medium_level_gated_terrains: tuple[str, ...] | None = None,
    medium_max_level: int | None = None,
    max_cmd_speed: float | None = None,
    max_cmd_speed_terrains: tuple[str, ...] | None = None,
    height_sensor_cfg=None,
    local_flat_x=(-0.5, 0.55),
    local_flat_y=(-0.4, 0.4),
    local_flat_max_ptp_m=0.03,
) -> torch.Tensor:
    """Exponential XY velocity tracking evaluated in the intended-heading frame.

    Supports three optional precision tiers while staying 100% L/R mirror invariant:
    - ``std`` (default 0.50): calm baseline on extreme blind L7-L9 stairs & rough/pavers;
    - ``medium_std`` (e.g. 0.40): sharper tracking on slopes, crossfall, curbs, downstairs & L0-L6 upstairs;
    - ``smooth_std`` (e.g. 0.30): tightest tracking strictly on flat ground.
    When ``max_cmd_speed`` and ``max_cmd_speed_terrains`` are set (e.g. 0.78 m/s on stairs), high
    joystick inputs (1.0-1.5 m/s) remain intact in policy observations while the physical tracking
    target smoothly caps to ``max_cmd_speed`` along the commanded direction (exact L/R symmetric).
    When ``height_sensor_cfg`` is supplied, locally flat center pits/landings stay uncapped so the
    sighted Teacher and blind Student share identical tracking targets on flat ground and Teacher
    actively demonstrates fast-approach Step-1 braking/lifting upon stair contact.
    """
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    if max_cmd_speed is not None and max_cmd_speed_terrains:
        on_cap = _terrain_type_mask(env, max_cmd_speed_terrains)
        if height_sensor_cfg is not None:
            on_cap = on_cap & (~_local_flat_mask_cfg(
                env, height_sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
            ))
        cmd_norm = torch.linalg.vector_norm(cmd_xy, dim=1, keepdim=True).clamp_min(1.0e-6)
        cap_scale = torch.clamp(float(max_cmd_speed) / cmd_norm, max=1.0)
        cmd_xy = torch.where(on_cap.unsqueeze(1), cmd_xy * cap_scale, cmd_xy)
    vel_xy = intended_lin_vel_xy(env, command_name=command_name)
    err_sq = torch.sum(torch.square(cmd_xy - vel_xy), dim=1)
    var: float | torch.Tensor = float(std) ** 2
    if medium_std is not None and (medium_terrains or medium_level_gated_terrains):
        on_medium = (
            _terrain_type_mask(env, medium_terrains)
            if medium_terrains
            else torch.zeros(err_sq.shape, dtype=torch.bool, device=err_sq.device)
        )
        if medium_level_gated_terrains:
            on_medium = on_medium | _level_gated_terrain_mask(
                env, medium_level_gated_terrains, medium_max_level, err_sq.device
            )
        base_var = var if isinstance(var, torch.Tensor) else torch.full_like(err_sq, var)
        var = torch.where(on_medium, torch.full_like(err_sq, float(medium_std) ** 2), base_var)
    if smooth_std is not None and smooth_terrains:
        on_smooth = _terrain_type_mask(env, smooth_terrains)
        base_var = var if isinstance(var, torch.Tensor) else torch.full_like(err_sq, var)
        var = torch.where(on_smooth, torch.full_like(err_sq, float(smooth_std) ** 2), base_var)
    return torch.exp(-err_sq / var)


def ang_vel_z_err_l2(
    env,
    command_name: str = 'base_velocity',
    max_penalty: float = 9.0,
) -> torch.Tensor:
    """Bounded quadratic yaw-rate disobedience penalty ``(wz - wz_cmd)^2``."""
    wz_cmd = env.command_manager.get_command(command_name)[:, 2]
    wz = tensor(env.scene['robot'].data.root_ang_vel_b)[:, 2]
    return torch.square(wz - wz_cmd).clamp(max=float(max_penalty))


def velocity_stall_penalty(
    env,
    command_name: str = 'base_velocity',
    min_cmd_speed: float = 0.20,
    target_ratio: float = 0.50,
    max_deficit: float = 1.5,
    grace_steps: int = 20,
    smooth_target_ratio: float | None = None,
    smooth_terrains=None,
    flat_target_ratio: float | None = None,
    stairs_down_target_ratio: float | None = None,
    stairs_down_terrains=STAIRS_DOWN_TERRAINS,
    stairs_up_low_target_ratio: float | None = None,
    stairs_up_low_terrains=STAIRS_UP_TERRAINS,
    stairs_up_low_max_level: int | None = None,
    deep_stall_ratio: float = 0.0,
    deep_stall_scale: float = 0.0,
    deep_stall_terrains=None,
    deep_stall_level_gated_terrains=None,
    deep_stall_max_level: int | None = None,
    hold_drift_scale: float = 0.0,
    hold_l1_scale: float = 0.0,
    hold_cmd_max: float = 0.05,
    hold_deadband_mps: float = 0.04,
    hold_terrains=None,
    max_cmd_speed: float | None = None,
    max_cmd_speed_terrains: tuple[str, ...] | None = None,
    height_sensor_cfg=None,
    local_flat_x=(-0.5, 0.55),
    local_flat_y=(-0.4, 0.4),
    local_flat_max_ptp_m=0.03,
) -> torch.Tensor:
    """Penalize stalling/U-turning below ``target_ratio`` and optional hill-hold drift on stairs/slopes.

    Evaluated in the intended-heading frame (``intended_lin_vel_xy``): exact 0.0 when advancing at
    >= ``target_ratio`` along intended heading; optionally enforces distinct ratios on smooth slopes
    (``smooth_target_ratio``), flat ground (``flat_target_ratio``), descending stairs
    (``stairs_down_target_ratio``), and level-gated L0-L6 ascending stairs
    (``stairs_up_low_target_ratio``), plus an optional convex deep-stall kicker strictly below
    ``deep_stall_ratio`` on ``deep_stall_terrains`` and ``deep_stall_level_gated_terrains``
    (levels <= ``deep_stall_max_level``) to crush Step-1/2 & slope-crest hesitation without rushing
    extreme L7-L9 blind climbs. Exact L/R mirror invariant.
    """
    cmd = env.command_manager.get_command(command_name)
    cmd_xy = cmd[:, :2]
    cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
    eff_cmd_speed = cmd_speed
    if max_cmd_speed is not None and max_cmd_speed_terrains:
        on_cap = _terrain_type_mask(env, max_cmd_speed_terrains)
        if height_sensor_cfg is not None:
            on_cap = on_cap & (~_local_flat_mask_cfg(
                env, height_sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
            ))
        eff_cmd_speed = torch.where(on_cap, cmd_speed.clamp(max=float(max_cmd_speed)), cmd_speed)
    vel_xy = intended_lin_vel_xy(env, command_name=command_name)
    v_proj = (vel_xy[:, 0] * cmd_xy[:, 0] + vel_xy[:, 1] * cmd_xy[:, 1]) / cmd_speed.clamp_min(1.0e-6)
    ratio = v_proj / eff_cmd_speed.clamp_min(1.0e-6)
    eff_ratio = torch.full_like(ratio, max(float(target_ratio), 1.0e-3))
    if smooth_target_ratio is not None:
        s_terrains = SMOOTH_ROLLING_TERRAINS if smooth_terrains is None else smooth_terrains
        on_smooth = _terrain_type_mask(env, s_terrains)
        eff_ratio = torch.where(on_smooth, max(float(smooth_target_ratio), 1.0e-3), eff_ratio)
    if flat_target_ratio is not None:
        on_flat = _terrain_type_mask(env, ('flat',))
        eff_ratio = torch.where(on_flat, max(float(flat_target_ratio), 1.0e-3), eff_ratio)
    if stairs_down_target_ratio is not None and stairs_down_terrains:
        on_down = _terrain_type_mask(env, stairs_down_terrains)
        eff_ratio = torch.where(on_down, max(float(stairs_down_target_ratio), 1.0e-3), eff_ratio)
    if stairs_up_low_target_ratio is not None and stairs_up_low_terrains:
        on_up_low = _level_gated_terrain_mask(env, stairs_up_low_terrains, stairs_up_low_max_level, ratio.device)
        eff_ratio = torch.where(on_up_low, max(float(stairs_up_low_target_ratio), 1.0e-3), eff_ratio)
    deficit = (1.0 - ratio / eff_ratio).clamp(min=0.0, max=float(max_deficit))
    if float(deep_stall_ratio) > 0.0 and float(deep_stall_scale) > 0.0:
        deep_def = (1.0 - ratio / max(float(deep_stall_ratio), 1.0e-3)).clamp(min=0.0, max=1.5)
        deep_add = float(deep_stall_scale) * deep_def.square()
        if deep_stall_terrains or deep_stall_level_gated_terrains:
            on_deep = (
                _terrain_type_mask(env, deep_stall_terrains)
                if deep_stall_terrains
                else torch.zeros(ratio.shape, dtype=torch.bool, device=ratio.device)
            )
            if deep_stall_level_gated_terrains:
                on_deep = on_deep | _level_gated_terrain_mask(
                    env, deep_stall_level_gated_terrains, deep_stall_max_level, ratio.device
                )
            deep_add = torch.where(on_deep, deep_add, 0.0)
        deficit = (deficit + deep_add).clamp(max=float(max_deficit))
    active = cmd_speed > float(min_cmd_speed)
    ep_buf = getattr(env, 'episode_length_buf', None)
    past_grace = (ep_buf >= int(grace_steps)) if (ep_buf is not None and int(grace_steps) > 0) else torch.ones_like(active)
    cost = torch.where(active & past_grace, deficit, 0.0)
    if float(hold_drift_scale) > 0.0 or float(hold_l1_scale) > 0.0:
        h_terrains = HILL_HOLD_TERRAINS if hold_terrains is None else hold_terrains
        on_hold = _terrain_type_mask(env, h_terrains)
        holding = (cmd_speed <= float(hold_cmd_max)) & (cmd[:, 2].abs() <= float(hold_cmd_max))
        vel_mag = torch.linalg.vector_norm(vel_xy, dim=1)
        excess_v = (vel_mag - float(hold_deadband_mps)).clamp_min(0.0) / 0.25
        drift = float(hold_drift_scale) * excess_v.square() + float(hold_l1_scale) * excess_v
        hold_pen = drift.clamp(max=float(max_deficit))
        cost = cost + torch.where(on_hold & holding & past_grace, hold_pen, 0.0)
    return cost


def non_climbing_lin_vel_z_l2(env, active_terrains=NON_CLIMBING_VERTICAL_TERRAINS):
    """Penalize vertical velocity bouncing on flat/downhill/crossfall without resisting stairs_up or slope_up."""
    vz_sq = tensor(env.scene['robot'].data.root_lin_vel_b)[:, 2].square()
    return torch.where(_terrain_type_mask(env, active_terrains), vz_sq, 0.0)


def _robot_cache(robot) -> dict:
    cache = getattr(robot, "_thunder_term_cache", None)
    if cache is None:
        cache = {}
        try:
            robot._thunder_term_cache = cache
        except Exception:
            pass
    return cache


def _terrain_masks_cached(env):
    """Cache get_terrain_masks(env) per (step, root_pos_w version) so 10+ rewards reuse one pass."""
    step = getattr(env, "common_step_counter", None)
    if step is None:
        return get_terrain_masks(env), None
    robot = env.scene["robot"] if isinstance(env.scene, dict) else env.scene["robot"]
    pos_attr = getattr(getattr(robot, "data", None), "root_pos_w", None)
    if pos_attr is None:
        return get_terrain_masks(env), None
    pos_t = tensor(pos_attr)
    key = (int(step), id(pos_t), getattr(pos_t, "_version", -1))
    cache = getattr(env, "_thunder_terrain_mask_step_cache", None)
    if cache is not None and cache[0] == key:
        return cache[1], cache[2]
    masks = get_terrain_masks(env)
    derived: dict[tuple[str, ...], torch.Tensor] = {}
    try:
        env._thunder_terrain_mask_step_cache = (key, masks, derived)
    except Exception:
        pass
    return masks, derived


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
    names_key = tuple(terrain_names)
    masks, derived = _terrain_masks_cached(env)
    if derived is not None and names_key in derived:
        return derived[names_key]
    result = None
    for name in names_key:
        mask = masks.get(name)
        if mask is not None:
            result = mask if result is None else (result | mask)
    if result is None:
        result = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if derived is not None:
        derived[names_key] = result
    return result


def flat_rolling_posture_l1(env, asset_cfg, command_name='base_velocity', flat_moving_scale=8.0,
                            stand_still_scale=10.0, slope_scale=1.0, stairs_down_scale=1.0,
                            stand_cmd_idxs=(0, 1, 2), l2_scale=0.0,
                            lateral_cmd_idxs=(1, 2), lateral_std=None, yaw_weight=0.5,
                            sensor_cfg=None, local_flat_x=(-0.5, 0.55), local_flat_y=(-0.4, 0.4),
                            local_flat_max_ptp_m=0.03):
    """Hold tight POSE on straight flat/local-flat/slopes, relax smoothly on maneuvers, and leave climbs compliant."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    diff = data.joint_pos.torch[:, ids] - data.default_joint_pos.torch[:, ids]
    dev = diff.abs().sum(dim=1)
    if float(l2_scale) != 0.0:
        dev = dev + float(l2_scale) * diff.square().sum(dim=1)
    cmd = env.command_manager.get_command(command_name)[:, list(stand_cmd_idxs)]
    standing = torch.linalg.vector_norm(cmd, dim=1) < 1.0e-3
    on_flat = _terrain_type_mask(env, ('flat',))
    if sensor_cfg is not None:
        on_flat = on_flat | _local_flat_mask_cfg(env, sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m)
    on_slope = _terrain_type_mask(env, SLOPE_TERRAINS)
    on_stairs_down = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
    lat_gate = _lateral_maneuver_gate(env, command_name, lateral_cmd_idxs, lateral_std, yaw_weight=yaw_weight)
    flat_eff = float(flat_moving_scale) if lat_gate is None else (1.0 + (float(flat_moving_scale) - 1.0) * lat_gate)
    slope_eff = float(slope_scale) if lat_gate is None else (1.0 + (float(slope_scale) - 1.0) * lat_gate)
    scale = torch.where(
        on_flat & standing, float(stand_still_scale),
        torch.where(
            on_flat, flat_eff,
            torch.where(
                on_slope, slope_eff,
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
                              smooth_terrains=SMOOTH_ROLLING_TERRAINS, max_penalty=500.0,
                              command_name='base_velocity', lateral_cmd_idxs=(1, 2), lateral_std=None,
                              yaw_weight=0.5, sensor_cfg=None, local_flat_x=(-0.5, 0.55),
                              local_flat_y=(-0.4, 0.4), local_flat_max_ptp_m=0.03,
                              flat_turn_smooth_scale=None, turn_cmd_threshold=0.25,
                              hill_hold_terrains=None, hill_hold_cmd_max=0.05,
                              hill_hold_scale=0.0):
    """Damp oscillatory leg pumping strongly on straight flat/pit/slopes and zero-cmd stair hill-hold."""
    data = env.scene[asset_cfg.name].data
    vel_sq = data.joint_vel.torch[:, asset_cfg.joint_ids].square().sum(dim=1).clamp(max=float(max_penalty))
    on_smooth = _terrain_type_mask(env, smooth_terrains)
    if sensor_cfg is not None:
        on_smooth = on_smooth | _local_flat_mask_cfg(env, sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m)
    cmd = None
    if flat_turn_smooth_scale is not None:
        on_slope = _terrain_type_mask(env, SLOPE_TERRAINS)
        cmd = env.command_manager.get_command(command_name)
        turning = torch.hypot(cmd[:, 1], cmd[:, 2]) >= float(turn_cmd_threshold)
        eff_smooth = torch.where(
            on_smooth & (~on_slope) & turning, float(flat_turn_smooth_scale), float(smooth_scale)
        )
        mult = torch.where(on_smooth, eff_smooth, 1.0)
    else:
        lat_gate = _lateral_maneuver_gate(env, command_name, lateral_cmd_idxs, lateral_std, yaw_weight=yaw_weight)
        smooth_eff = float(smooth_scale) if lat_gate is None else (1.0 + (float(smooth_scale) - 1.0) * lat_gate)
        mult = torch.where(on_smooth, smooth_eff, 1.0)
    if float(hill_hold_scale) > 0.0 and hill_hold_terrains:
        if cmd is None:
            cmd = env.command_manager.get_command(command_name)
        holding = torch.linalg.vector_norm(cmd, dim=1) < float(hill_hold_cmd_max)
        on_hold = _terrain_type_mask(env, hill_hold_terrains) & holding
        mult = torch.where(on_hold, torch.clamp_min(mult, float(hill_hold_scale)), mult)
    return mult * vel_sq


def smooth_leg_symmetry_l2(env, asset_cfg, command_name='base_velocity', lateral_cmd_idxs=(1, 2),
                           lateral_std=0.35, smooth_terrains=SMOOTH_ROLLING_TERRAINS,
                           slope_scale=1.0, max_penalty=4.0):
    """Penalize L/R sagittal asymmetry ((q_R + q_L)^2) on flat and smooth slopes, gated down on turns."""
    robot = env.scene[asset_cfg.name]
    data = robot.data
    ids = tuple(asset_cfg.joint_ids)
    q = data.joint_pos.torch
    joint_names = getattr(robot, 'joint_names', None)
    cache = _robot_cache(robot)
    ckey = ('sym_pairs', ids, tuple(joint_names) if joint_names is not None else None, q.device)
    pair = cache.get(ckey)
    if pair is None:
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
                right_ids = list(ids[0:3]) + list(ids[6:9])
                left_ids = list(ids[3:6]) + list(ids[9:12])
            elif len(ids) % 2 == 0:
                right_ids = list(ids[0::2])
                left_ids = list(ids[1::2])
        pair = (
            torch.tensor(right_ids, device=q.device, dtype=torch.long),
            torch.tensor(left_ids, device=q.device, dtype=torch.long),
        )
        cache[ckey] = pair
    right_t, left_t = pair
    asym_sq = (q.index_select(1, right_t) + q.index_select(1, left_t)).square().sum(dim=1).clamp(max=float(max_penalty))
    cmd = env.command_manager.get_command(command_name)[:, list(lateral_cmd_idxs)]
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


def _local_flat_mask(
    env,
    sensor_name: str | None,
    z_span_threshold: float = 0.04,
    x_range: tuple[float, float] = (-0.50, 0.50),
    y_range: tuple[float, float] = (-0.35, 0.35),
) -> torch.Tensor | None:
    """Detect locally flat ground directly under/ahead of the robot via height-scanner z-span.

    Returns ``True`` on flat terrain AND on flat pits/top landings inside stair/box tiles,
    while returning ``False`` as soon as any >=4 cm step or slope enters the 1.0 m x 0.7 m crop.
    """
    if not sensor_name:
        return None
    sensors = getattr(env.scene, 'sensors', None)
    if sensors is None or sensor_name not in sensors:
        return None
    sensor = sensors[sensor_name]
    hits_w = tensor(sensor.data.ray_hits_w)
    cache = getattr(sensor, '_thunder_local_flat_cache', None)
    if cache is None:
        cache = {}
        try:
            sensor._thunder_local_flat_cache = cache
        except Exception:
            pass
    ckey = (tuple(x_range), tuple(y_range), hits_w.device)
    crop = cache.get(ckey)
    if crop is None:
        local = tensor(sensor.ray_starts)[0, :, :2]
        tol = 1.0e-4
        crop = (
            (local[:, 0] >= float(x_range[0]) - tol)
            & (local[:, 0] <= float(x_range[1]) + tol)
            & (local[:, 1] >= float(y_range[0]) - tol)
            & (local[:, 1] <= float(y_range[1]) + tol)
        ).to(device=hits_w.device)
        cache[ckey] = crop
    if not bool(crop.any()):
        return None
    hz = hits_w[:, crop, 2]
    finite = torch.isfinite(hz)
    enough = finite.sum(dim=1) >= max(3, int(0.8 * hz.shape[1]))
    z_hi = torch.where(finite, hz, torch.full_like(hz, -1.0e9)).amax(dim=1)
    z_lo = torch.where(finite, hz, torch.full_like(hz, 1.0e9)).amin(dim=1)
    return enough & ((z_hi - z_lo) < float(z_span_threshold))


def smooth_terrain_wheel_airborne(env, sensor_cfg, force_threshold=10.0,
                                  smooth_terrains=SMOOTH_ROLLING_TERRAINS, slope_scale=1.0,
                                  stairs_down_scale=0.0, crossfall_scale=0.0,
                                  crossfall_terrains=CROSSFALL_TERRAINS,
                                  command_name='base_velocity', lateral_cmd_idxs=(1, 2), lateral_std=None,
                                  yaw_weight=0.5, height_sensor_name=None, flat_z_span_threshold=0.04):
    """Count airborne wheels (< force_threshold) on flat/locally-flat ground, slopes, crossfall, and stairs_down."""
    forces = tensor(env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w)[:, sensor_cfg.body_ids].norm(dim=-1)
    airborne = (forces < float(force_threshold)).float().sum(dim=1)
    on_smooth = _terrain_type_mask(env, smooth_terrains)
    on_slope = on_smooth & _terrain_type_mask(env, SLOPE_TERRAINS)
    on_stairs_down = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
    locally_flat = _local_flat_mask(env, height_sensor_name, z_span_threshold=flat_z_span_threshold)
    if float(crossfall_scale) != 0.0:
        on_crossfall = _terrain_type_mask(env, crossfall_terrains)
    else:
        on_crossfall = torch.zeros_like(on_smooth)
    lat_gate = _lateral_maneuver_gate(env, command_name, lateral_cmd_idxs, lateral_std, yaw_weight=yaw_weight)
    flat_eff = 1.0 if lat_gate is None else lat_gate
    scale = torch.where(
        on_slope,
        float(slope_scale),
        torch.where(
            on_smooth,
            flat_eff,
            torch.where(
                on_crossfall,
                float(crossfall_scale),
                torch.where(on_stairs_down, float(stairs_down_scale), 0.0),
            ),
        ),
    )
    if locally_flat is not None:
        scale = torch.where(locally_flat, flat_eff if isinstance(flat_eff, torch.Tensor) else torch.full_like(scale, float(flat_eff)), scale)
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


def wheel_riser_stumble(
    env,
    sensor_cfg,
    ratio: float = 0.80,
    threshold: float = 25.0,
    force_scale: float = 150.0,
    max_force_penalty: float = 3.0,
    max_total_penalty: float = 8.0,
    obstacle_terrains=CLIMBING_OBSTACLE_TERRAINS,
) -> torch.Tensor:
    """Penalize horizontal normal-force wheel impacts against vertical stair/curb/box risers.

    Uses ``net_normal_forces_w_history`` (normal forces only, excluding tangential tire friction),
    so flat ground and horizontal treads return exact 0.0 even under peak wheel drive, while
    wheels slamming or grinding into 90-deg vertical risers pay a bounded, L/R-symmetric impulse cost.
    """
    forces = tensor(env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w_history)[:, :, sensor_cfg.body_ids, :]
    f_xy = torch.hypot(forces[:, :, :, 0], forces[:, :, :, 1])
    f_z = forces[:, :, :, 2].clamp_min(0.0)
    margin = f_xy - float(ratio) * f_z
    hit = (margin > 0.0) & (f_xy > float(threshold))
    per_step = hit.float()
    if float(force_scale) > 0.0:
        excess = (margin.clamp_min(0.0) / float(force_scale)).clamp(max=float(max_force_penalty))
        per_step = per_step + hit.float() * excess
    per_wheel = per_step.amax(dim=1)
    total = per_wheel.sum(dim=1).clamp(max=float(max_total_penalty))
    total = total * upright_scale(env)
    on_obstacle = _terrain_type_mask(env, obstacle_terrains)
    return torch.where(on_obstacle, total, 0.0)


def hip_deviation_l1(env, asset_cfg, command_name='base_velocity', lateral_cmd_idxs=(1, 2),
                     straight_scale=4.0, lateral_threshold=0.05, target_pos=None,
                     lateral_std=None, inward_scale=1.0, inward_signs=(-1.0, 1.0, 1.0, -1.0),
                     tuck_target_rad=None, l2_scale=0.0, outward_l1_scale=1.0,
                     outward_l2_scale=0.0, over_inward_rad=None, over_inward_l2_scale=0.0,
                     wall_lateral_floor=1.0, smooth_deadband_rad=0.0, smooth_terrains=None,
                     height_sensor_cfg=None, local_flat_x=(-0.5, 0.55), local_flat_y=(-0.4, 0.4),
                     local_flat_max_ptp_m=0.03,
                     flat_move_deadband_rad=None, flat_move_cmd_min=0.25, flat_move_scale=1.0,
                     outward_start_inward_rad=0.0):
    """Penalize hip abduction deviation across all terrains, with stronger inward anti-pinch.

    Defaults preserve historical behavior; setting ``target_pos=0.0``, ``inward_scale=1.5``,
    and ``lateral_std=0.35`` holds legs near vertical on straight runs & slopes while relaxing
    smoothly during lateral/yaw maneuvering. Setting ``wall_lateral_floor < 1.0`` (with
    ``lateral_std``) additionally relaxes the directional outward/over-inward walls during
    active lateral/yaw commands while keeping 100% wall strength on straight runs.
    Setting ``smooth_deadband_rad > 0`` grants a small compliance deadband strictly on flat/smooth
    ground so standing/cruising hips can shed static gravity torque via floor friction without
    relaxing stair anti-splay or the outward/over-inward safety walls.
    """
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    q = data.joint_pos.torch[:, ids]
    need_signs = (
        tuck_target_rad is not None
        or float(inward_scale) != 1.0
        or float(outward_l1_scale) != 1.0
        or float(outward_l2_scale) != 0.0
        or (over_inward_rad is not None and float(over_inward_l2_scale) != 0.0)
    )
    signs = None
    if need_signs:
        robot = env.scene[asset_cfg.name]
        joint_names = getattr(robot, 'joint_names', None)
        cache = _robot_cache(robot)
        skey = ('hip_signs', tuple(ids), tuple(joint_names) if joint_names is not None else None,
                tuple(inward_signs), q.device, q.dtype)
        signs = cache.get(skey)
        if signs is None:
            if joint_names is not None and all(joint_names[idx].startswith(('fr_', 'fl_', 'rr_', 'rl_')) for idx in ids):
                sign_list = [(-1.0 if joint_names[idx].startswith(('fr_', 'rl_')) else 1.0) for idx in ids]
            else:
                sign_list = list(inward_signs[:len(ids)])
            signs = torch.tensor(sign_list, device=q.device, dtype=q.dtype)
            cache[skey] = signs
    if tuck_target_rad is not None:
        ref = float(tuck_target_rad) * signs
    elif target_pos is None:
        ref = data.default_joint_pos.torch[:, ids]
    else:
        ref = float(target_pos)
    err = q - ref
    mag = err.abs()
    flat_moving_steady = None
    if (flat_move_deadband_rad is not None and float(flat_move_deadband_rad) < float(smooth_deadband_rad)) or float(flat_move_scale) != 1.0:
        on_true_flat = _terrain_type_mask(env, ('flat',))
        cmd_vx = env.command_manager.get_command(command_name)[:, 0].abs()
        flat_moving_steady = (
            on_true_flat
            & (cmd_vx >= float(flat_move_cmd_min))
            & _steady_mask(env, command_name, q.shape[0], q.device)
        )
    if float(smooth_deadband_rad) > 0.0:
        s_terrains = SMOOTH_ROLLING_TERRAINS if smooth_terrains is None else smooth_terrains
        on_smooth = _terrain_type_mask(env, s_terrains) | _local_flat_mask_cfg(
            env, height_sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
        )
        eff_db = torch.full((q.shape[0],), float(smooth_deadband_rad), device=q.device, dtype=q.dtype)
        if flat_moving_steady is not None and flat_move_deadband_rad is not None and float(flat_move_deadband_rad) < float(smooth_deadband_rad):
            eff_db = torch.where(flat_moving_steady, torch.full_like(eff_db, float(flat_move_deadband_rad)), eff_db)
        mag = torch.where(on_smooth[:, None], (mag - eff_db[:, None]).clamp_min(0.0), mag)
    if flat_moving_steady is not None and float(flat_move_scale) != 1.0:
        mag = torch.where(flat_moving_steady[:, None], float(flat_move_scale) * mag, mag)
    if float(inward_scale) != 1.0:
        inward = (q * signs) > 0.0
        mag = torch.where(inward, float(inward_scale) * mag, mag)
    per_joint = mag
    if float(l2_scale) != 0.0:
        per_joint = per_joint + float(l2_scale) * mag.square()
    cmd = env.command_manager.get_command(command_name)[:, list(lateral_cmd_idxs)]
    lat_gate = None
    if lateral_std is not None:
        lat_sq = (
            cmd[:, 0].square() + (0.5 * cmd[:, 1]).square()
            if cmd.shape[1] == 2
            else cmd.square().sum(dim=1)
        )
        lat_gate = torch.exp(-lat_sq / (float(lateral_std) ** 2))
    if signs is not None:
        q_in = q * signs
        wall_extra = torch.zeros_like(per_joint)
        if float(outward_l1_scale) != 1.0 or float(outward_l2_scale) != 0.0:
            out = (float(outward_start_inward_rad) - q_in).clamp(min=0.0)
            if float(outward_l1_scale) != 1.0:
                wall_extra = wall_extra + (float(outward_l1_scale) - 1.0) * out
            if float(outward_l2_scale) != 0.0:
                wall_extra = wall_extra + float(outward_l2_scale) * out.square()
        if over_inward_rad is not None and float(over_inward_l2_scale) != 0.0:
            over_in = (q_in - float(over_inward_rad)).clamp(min=0.0)
            wall_extra = wall_extra + float(over_inward_l2_scale) * over_in.square()
        if lat_gate is not None and float(wall_lateral_floor) < 1.0:
            wf = float(wall_lateral_floor)
            wall_scale = (wf + (1.0 - wf) * lat_gate)[:, None]
            wall_extra = wall_scale * wall_extra
        per_joint = per_joint + wall_extra
    dev = per_joint.sum(dim=1)
    if lat_gate is not None:
        scale = 1.0 + (float(straight_scale) - 1.0) * lat_gate
        return scale * dev
    straight = torch.linalg.vector_norm(cmd, dim=1) < lateral_threshold
    return torch.where(straight, straight_scale * dev, dev)


def terrain_aware_undesired_contacts(
    env,
    threshold,
    sensor_cfg,
    smooth_threshold=10.0,
    smooth_scale=2.0,
    smooth_terrains=SMOOTH_ROLLING_TERRAINS,
    force_scale=0.0,
    max_force_penalty=4.0,
    max_total_penalty=None,
):
    """Penalize non-wheel contacts with tighter smooth thresholds and optional bounded impulse weighting."""
    forces = tensor(env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w_history)
    peak = torch.linalg.norm(forces[:, :, sensor_cfg.body_ids], dim=-1).amax(dim=1)
    on_smooth = _terrain_type_mask(env, smooth_terrains)
    eff_thresh = torch.where(on_smooth, float(smooth_threshold), float(threshold)).unsqueeze(1)
    scale = torch.where(on_smooth, float(smooth_scale), 1.0)
    per_body = (peak > eff_thresh).float()
    if float(force_scale) > 0.0:
        excess = ((peak - eff_thresh).clamp_min(0.0) / float(force_scale)).clamp(max=float(max_force_penalty))
        per_body = per_body + excess
    total = per_body.sum(dim=1) * scale
    if max_total_penalty is not None:
        total = total.clamp(max=float(max_total_penalty))
    return total


def base_belly_contact_penalty(
    env,
    sensor_cfg,
    threshold: float = 5.0,
    force_scale: float = 60.0,
    max_penalty: float = 4.0,
):
    """Low-threshold continuous penalty on base_link belly contact using net_forces_w_history.

    Matches `base_contact` termination's exact sensor tensor (`net_forces_w_history`) so even
    light Step-1/Step-2 stair belly grazes (5-149 N) emit a smooth, bounded upward-clearance
    gradient well before hitting the 150 N fatal `stair_base_contact` wall, with 0 penalty
    whenever the belly stays clear (< 5 N).
    """
    data = env.scene.sensors[sensor_cfg.name].data
    raw = getattr(data, "net_forces_w_history", None)
    if raw is None:
        raw = data.net_normal_forces_w_history
    forces = tensor(raw)
    peak = torch.linalg.norm(forces[:, :, sensor_cfg.body_ids], dim=-1).amax(dim=1)
    touched = (peak > float(threshold)).float()
    excess = (peak - float(threshold)).clamp_min(0.0) / max(float(force_scale), 1.0e-6)
    return (touched + excess).sum(dim=1).clamp(max=float(max_penalty))


def excess_tilt_l2(
    env,
    max_pitch_deg=42.0,
    max_roll_deg=10.0,
    max_pitch_down_deg=None,
    pitch_down_scale=1.0,
    roll_scale=1.0,
    level_pitch_deg=None,
    level_pitch_scale=1.0,
    level_terrains=LEVEL_PITCH_TERRAINS,
    climb_max_pitch_down_deg=None,
    climb_pitch_down_scale=1.0,
    climb_terrains=('pyramid_stairs_inv',),
    command_name: str | None = None,
    maneuver_max_roll_deg: float | None = None,
    maneuver_cmd_threshold: float = 0.15,
    asymmetric_max_roll_deg: float | None = None,
    asymmetric_terrains=None,
    flat_pitch_deg: float | None = None,
    flat_pitch_scale: float = 1.0,
    flat_pitch_l1_scale: float = 0.0,
    flat_pitch_max_cost: float | None = None,
    flat_pitch_terrains=('flat',),
    flat_pitch_height_sensor_cfg=None,
    flat_pitch_local_flat_x=(-0.5, 0.55),
    flat_pitch_local_flat_y=(-0.4, 0.4),
    flat_pitch_local_flat_max_ptp_m: float = 0.03,
    flat_pitch_exclude_terrains=None,
    climb_entry_height_sensor_cfg=None,
    climb_entry_rear_x=(-0.50, 0.12),
    climb_entry_front_x=(0.20, 0.52),
    climb_entry_y=(-0.30, 0.30),
    climb_entry_rear_flat_max_ptp_m: float = 0.03,
    climb_entry_min_step_m: float = 0.08,
    climb_entry_min_cmd_vx: float = 0.10,
    climb_entry_wheelbase_m: float = 0.655,
    climb_entry_pitch_ratio: float = 0.52,
    climb_entry_max_target_deg: float = 10.0,
    climb_entry_pitch_scale: float = 0.0,
    climb_entry_pitch_l1_scale: float = 0.0,
    climb_entry_max_cost: float | None = 0.40,
):
    """Quadratic penalty for pitch/roll exceeding comfortable stair/slope deadbands.

    Uses decoupled pitch/roll elevation angles from projected gravity so a 40-deg pitch
    slope never inflates lateral roll, leaves pitch <= max_pitch_deg and roll <= max_roll_deg
    unpenalized, and strongly penalizes 50-69 deg rearing. When ``max_pitch_down_deg`` is
    provided, applies a separate tighter nose-down deadband (``g_x > 0``) weighted by
    ``pitch_down_scale`` so L9 downstairs stays level while 40-deg uphill ramps remain free.
    When ``climb_max_pitch_down_deg`` is provided, applies a tight leading-end dip guard strictly
    on ``climb_terrains``: nose-down guard during forward climb (``cmd_vx >= -0.05``) and flipped
    tail-dip guard during reverse stair climbing (``cmd_vx < -0.05``, when ``command_name`` is set),
    so reverse climbing up stairs is never choked by nose-down pitch.
    Optionally widens roll deadband during active lateral/yaw commands (``maneuver_max_roll_deg``)
    and on asymmetric split ramp-stair terrains (``asymmetric_max_roll_deg``), preserving exact
    L/R mirror invariance.
    """
    g = tensor(env.scene['robot'].data.projected_gravity_b)
    down = (-g[:, 2]).clamp_min(1.0e-6)
    roll = torch.atan2(g[:, 1].abs(), torch.hypot(g[:, 0], down))
    cmd_val = None
    reversing_cmd = None
    if command_name is not None and getattr(env, 'command_manager', None) is not None:
        try:
            cmd_val = env.command_manager.get_command(command_name)
            reversing_cmd = cmd_val[:, 0] < -0.05
        except Exception:
            cmd_val = None
            reversing_cmd = None
    eff_roll_rad = torch.full_like(roll, math.radians(float(max_roll_deg)))
    if maneuver_max_roll_deg is not None and cmd_val is not None:
        maneuvering = torch.hypot(cmd_val[:, 1], cmd_val[:, 2]) >= float(maneuver_cmd_threshold)
        maneuver_rad = math.radians(max(float(max_roll_deg), float(maneuver_max_roll_deg)))
        eff_roll_rad = torch.where(maneuvering, torch.full_like(roll, maneuver_rad), eff_roll_rad)
    if asymmetric_max_roll_deg is not None and asymmetric_terrains:
        on_asym = _terrain_type_mask(env, asymmetric_terrains)
        asym_rad = math.radians(max(float(max_roll_deg), float(asymmetric_max_roll_deg)))
        eff_roll_rad = torch.where(on_asym, torch.maximum(eff_roll_rad, torch.full_like(roll, asym_rad)), eff_roll_rad)
    roll_excess = (roll - eff_roll_rad).clamp_min(0.0)
    roll_cost = float(roll_scale) * roll_excess.square()
    pitch_signed = None
    if max_pitch_down_deg is None:
        pitch = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
        pitch_cost = (pitch - math.radians(max_pitch_deg)).clamp_min(0.0).square()
    else:
        # In FLU body frame, g_x = +sin(pitch): positive is nose-down, negative is nose-up.
        pitch_signed = torch.atan2(g[:, 0], torch.hypot(g[:, 1], down))
        pitch_up_excess = (-pitch_signed - math.radians(max_pitch_deg)).clamp_min(0.0)
        eff_dn_rad = math.radians(max_pitch_down_deg)
        if reversing_cmd is not None:
            # When reversing UP a stair (nose pointing downhill), allow up to 38 deg nose-down.
            eff_dn_rad_t = torch.where(
                reversing_cmd,
                torch.full_like(pitch_signed, math.radians(min(float(max_pitch_deg), 38.0))),
                torch.full_like(pitch_signed, eff_dn_rad),
            )
            pitch_down_excess = (pitch_signed - eff_dn_rad_t).clamp_min(0.0)
        else:
            pitch_down_excess = (pitch_signed - eff_dn_rad).clamp_min(0.0)
        pitch_cost = pitch_up_excess.square() + float(pitch_down_scale) * pitch_down_excess.square()
    if climb_max_pitch_down_deg is not None and climb_terrains:
        if pitch_signed is None:
            pitch_signed = torch.atan2(g[:, 0], torch.hypot(g[:, 1], down))
        on_climb = _terrain_type_mask(env, climb_terrains)
        # Forward climb: guard nose-down (+pitch > climb_max_pitch_down_deg);
        # Reverse climb (cmd_vx < -0.05): guard tail-dip (-pitch > climb_max_pitch_down_deg) while nose-down is free!
        fwd_up_ex = (-pitch_signed - math.radians(max_pitch_deg)).clamp_min(0.0)
        fwd_dn_ex = (pitch_signed - math.radians(climb_max_pitch_down_deg)).clamp_min(0.0)
        climb_cost = fwd_up_ex.square() + float(climb_pitch_down_scale) * fwd_dn_ex.square()
        if reversing_cmd is not None:
            rev_up_ex = (pitch_signed - math.radians(max_pitch_deg)).clamp_min(0.0)
            rev_dn_ex = (-pitch_signed - math.radians(climb_max_pitch_down_deg)).clamp_min(0.0)
            rev_cost = rev_up_ex.square() + float(climb_pitch_down_scale) * rev_dn_ex.square()
            climb_cost = torch.where(reversing_cmd, rev_cost, climb_cost)
        pitch_cost = torch.where(on_climb, climb_cost, pitch_cost)
    if level_pitch_deg is not None:
        on_level = _terrain_type_mask(env, level_terrains)
        pitch_abs = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
        level_excess = (pitch_abs - math.radians(level_pitch_deg)).clamp_min(0.0)
        level_cost = float(level_pitch_scale) * level_excess.square()
        pitch_cost = torch.where(on_level, level_cost, pitch_cost)
    if flat_pitch_deg is not None and flat_pitch_terrains:
        on_flat_p = _terrain_type_mask(env, flat_pitch_terrains)
        if flat_pitch_height_sensor_cfg is not None:
            on_loc_flat = _local_flat_mask_cfg(
                env,
                flat_pitch_height_sensor_cfg,
                flat_pitch_local_flat_x,
                flat_pitch_local_flat_y,
                flat_pitch_local_flat_max_ptp_m,
            )
            if flat_pitch_exclude_terrains:
                on_loc_flat = on_loc_flat & (~_terrain_type_mask(env, flat_pitch_exclude_terrains))
            on_flat_p = on_flat_p | on_loc_flat
        on_flat_p = on_flat_p & _steady_mask(env, command_name, g.shape[0], g.device)
        pitch_abs = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
        flat_excess = (pitch_abs - math.radians(flat_pitch_deg)).clamp_min(0.0)
        flat_cost = float(flat_pitch_scale) * flat_excess.square()
        if float(flat_pitch_l1_scale) > 0.0:
            flat_cost = flat_cost + float(flat_pitch_l1_scale) * flat_excess
        if flat_pitch_max_cost is not None:
            flat_cost = flat_cost.clamp(max=float(flat_pitch_max_cost))
        pitch_cost = torch.where(on_flat_p, flat_cost, pitch_cost)
    if (
        climb_terrains
        and climb_entry_height_sensor_cfg is not None
        and (float(climb_entry_pitch_scale) > 0.0 or float(climb_entry_pitch_l1_scale) > 0.0)
    ):
        if pitch_signed is None:
            pitch_signed = torch.atan2(g[:, 0], torch.hypot(g[:, 1], down))
        rear_ok, rear_min, rear_max, rear_mean = _height_scan_region_stats(
            env, climb_entry_height_sensor_cfg, climb_entry_rear_x, climb_entry_y
        )
        front_ok, _, front_max, _ = _height_scan_region_stats(
            env, climb_entry_height_sensor_cfg, climb_entry_front_x, climb_entry_y
        )
        if rear_ok is not None and front_ok is not None:
            on_climb_e = _terrain_type_mask(env, climb_terrains)
            rear_flat = rear_ok & ((rear_max - rear_min) < float(climb_entry_rear_flat_max_ptp_m))
            step_dh = (front_max - rear_mean).clamp_min(0.0)
            entry_active = on_climb_e & rear_flat & front_ok & (step_dh >= float(climb_entry_min_step_m))
            if cmd_val is not None:
                entry_active = entry_active & (cmd_val[:, 0] > float(climb_entry_min_cmd_vx))
            min_pitch_up = (
                float(climb_entry_pitch_ratio)
                * torch.atan2(step_dh, torch.full_like(step_dh, float(climb_entry_wheelbase_m)))
            ).clamp(max=math.radians(float(climb_entry_max_target_deg)))
            # pitch_signed > 0 is nose-down, < 0 is nose-up; deficit > 0 when nose-up < min_pitch_up
            entry_def = (pitch_signed + min_pitch_up).clamp_min(0.0)
            entry_cost = (
                float(climb_entry_pitch_scale) * entry_def.square()
                + float(climb_entry_pitch_l1_scale) * entry_def
            )
            if climb_entry_max_cost is not None:
                entry_cost = entry_cost.clamp(max=float(climb_entry_max_cost))
            pitch_cost = pitch_cost + torch.where(entry_active, entry_cost, 0.0)
    return pitch_cost + roll_cost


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
    return (stairs(env)|ramp_stairs(env))&lab_mdp.illegal_contact(env,threshold,sensor_cfg)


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


def reset_stair_aligned(
    env,
    env_ids,
    pose_range,
    velocity_range,
    asset_cfg=SceneEntityCfg('robot'),
    oblique_prob: float = 0.0,
    oblique_max_rad: float = 0.0,
    low_level_oblique_max_rad: float = 0.0,
    low_level_oblique_max_level: int = -1,
    ramp_stair_oblique_max_rad: float = 0.0,
    ramp_stair_seam_prob: float = 0.0,
    ramp_stair_seam_half_y_m: float = 0.10,
):
    ids=env_indices(env_ids,env.num_envs,env.device)
    # Lab 3's namesake is a manager class; Go2 supplies the reusable function.
    go2_reset_root_state_uniform(env,ids,pose_range,velocity_range,asset_cfg)
    stair_ids=ids[stairs(env,assigned=True)[ids]]
    robot=env.scene[asset_cfg.name]
    if len(stair_ids):
        pose=robot.data.root_pose_w.torch[stair_ids].clone()
        roll,pitch,yaw=euler_xyz_from_quat(pose[:,3:7])
        yaw=torch.round(yaw/(math.pi/2))*(math.pi/2)
        if float(oblique_prob) > 0.0 and (float(oblique_max_rad) > 0.0 or float(low_level_oblique_max_rad) > 0.0):
            oblique_mask = torch.rand(len(stair_ids), device=env.device) < float(oblique_prob)
            if bool(oblique_mask.any()):
                max_rad = torch.full((len(stair_ids),), float(oblique_max_rad), device=env.device, dtype=yaw.dtype)
                if float(low_level_oblique_max_rad) > 0.0 and int(low_level_oblique_max_level) >= 0:
                    terrain = getattr(env.scene, 'terrain', None)
                    t_levels = getattr(terrain, 'terrain_levels', None) if terrain is not None else None
                    if t_levels is not None:
                        lv = tensor(t_levels).to(device=env.device, dtype=torch.long)[stair_ids]
                        max_rad = torch.where(
                            lv <= int(low_level_oblique_max_level),
                            torch.full_like(max_rad, float(low_level_oblique_max_rad)),
                            max_rad,
                        )
                unit = torch.empty(len(stair_ids), device=env.device, dtype=yaw.dtype).uniform_(-1.0, 1.0)
                yaw = torch.where(oblique_mask, yaw + unit * max_rad, yaw)
        pose[:,3:7]=quat_from_euler_xyz(roll,pitch,yaw)
        robot.write_root_pose_to_sim_index(root_pose=pose,env_ids=stair_ids)
    # Corridor terrains along +-X (ramp-stair splits, irregular stairs, slope bridges, split curbs,
    # deep trenches, single curbs, skewed bumps): align to 0 or pi with optional oblique jitter on stairs/curbs.
    corr_ids = ids[corridor_x_terrains(env, assigned=True)[ids]]
    if len(corr_ids):
        pose = robot.data.root_pose_w.torch[corr_ids].clone()
        roll, pitch, yaw = euler_xyz_from_quat(pose[:, 3:7])
        yaw = torch.where(torch.cos(yaw) >= 0.0, torch.zeros_like(yaw), torch.full_like(yaw, math.pi))
        if float(oblique_prob) > 0.0 and float(ramp_stair_oblique_max_rad) > 0.0:
            oblique_mask = torch.rand(len(corr_ids), device=env.device) < float(oblique_prob)
            if bool(oblique_mask.any()):
                jitter = torch.empty(len(corr_ids), device=env.device, dtype=yaw.dtype).uniform_(
                    -float(ramp_stair_oblique_max_rad), float(ramp_stair_oblique_max_rad)
                )
                yaw = torch.where(oblique_mask, yaw + jitter, yaw)
        pose[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
        robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=corr_ids)
    # Center a configurable fraction of ramp_stair_split spawns near the y=0 ramp/stair seam
    # (symmetric +-half_y around env_origins[:, 1]) so the 0.46 m wheel track trains true L/R straddling.
    if float(ramp_stair_seam_prob) > 0.0 and float(ramp_stair_seam_half_y_m) >= 0.0:
        masks = get_assigned_terrain_masks(env)
        zero = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        split_mask = masks.get('ramp_stair_split_up', zero) | masks.get('ramp_stair_split_down', zero)
        split_ids = ids[split_mask[ids]]
        if len(split_ids):
            seam_mask = torch.rand(len(split_ids), device=env.device) < float(ramp_stair_seam_prob)
            if bool(seam_mask.any()):
                sel = split_ids[seam_mask]
                pose = robot.data.root_pose_w.torch[sel].clone()
                y_off = torch.empty(len(sel), device=env.device, dtype=pose.dtype).uniform_(
                    -float(ramp_stair_seam_half_y_m), float(ramp_stair_seam_half_y_m)
                )
                pose[:, 1] = env.scene.env_origins[sel, 1].to(device=env.device, dtype=pose.dtype) + y_off
                robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=sel)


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
    key=(gen.num_rows,gen.num_cols,tuple(gen.size),float(gen.border_width),float(distance_buffer),xy.device,xy.dtype)
    cache=getattr(env,'_thunder_oob_cache',None)
    if cache is None or cache[0]!=key:
        extent=torch.tensor([gen.num_rows*gen.size[0],gen.num_cols*gen.size[1]],device=xy.device,dtype=xy.dtype)/2+gen.border_width-distance_buffer
        try: env._thunder_oob_cache=(key,extent)
        except Exception: pass
    else:
        extent=cache[1]
    return (xy.abs()>extent).any(1)


def terrain_tile_exit(env):
    """End at the assigned tile boundary before neighbouring terrain affects its grade."""
    xy=env.scene['robot'].data.root_pos_w.torch[:,:2]
    sz_cfg=tuple(env.scene.terrain.cfg.terrain_generator.size)
    key=(sz_cfg,xy.device,xy.dtype)
    cache=getattr(env,'_thunder_tile_exit_cache',None)
    if cache is None or cache[0]!=key:
        half_size=torch.tensor(sz_cfg,device=xy.device,dtype=xy.dtype)/2
        try: env._thunder_tile_exit_cache=(key,half_size)
        except Exception: pass
    else:
        half_size=cache[1]
    offset=xy-env.scene.env_origins[:,:2]
    return (offset.abs()>half_size).any(1)


def climb_tile_exit(env, terrains=('pyramid_stairs_inv', 'hf_pyramid_slope_inv'), margin: float = 0.2):
    """End climbing episodes cleanly past the assigned tile edge so robots don't farm neighbor tiles."""
    xy = tensor(env.scene['robot'].data.root_pos_w)[:, :2]
    sz_cfg = tuple(env.scene.terrain.cfg.terrain_generator.size)
    half_size = xy.new_tensor(sz_cfg) * 0.5 + float(margin)
    offset = xy - env.scene.env_origins[:, :2]
    exited = (offset.abs() > half_size).any(1)
    assigned = get_assigned_terrain_masks(env)
    mask = torch.zeros(env.num_envs, device=xy.device, dtype=torch.bool)
    for name in terrains:
        m = assigned.get(name)
        if m is not None:
            mask |= m
    return mask & exited


def body_inverted(env):
    """A body tilted past vertical is a failure; a normal 40-degree climb is not."""
    return env.scene['robot'].data.projected_gravity_b.torch[:,2]>=0


def braking_pitch_roll_rate_l2(env, command_name: str = "base_velocity", transient_boost: float = 1.0) -> torch.Tensor:
    """Penalize roll/pitch angular rate spikes, boosted during sharp command transients."""
    robot = env.scene["robot"]
    ang_xy_sq = torch.sum(torch.square(tensor(robot.data.root_ang_vel_b)[:, :2]), dim=1)
    boost = float(max(0.0, transient_boost))
    if boost <= 0.0:
        return ang_xy_sq
    cmd_manager = getattr(env, "command_manager", None)
    if cmd_manager is None:
        return ang_xy_sq
    try:
        cmd_term = cmd_manager.get_term(command_name)
    except Exception:
        cmd_term = None
    timer = getattr(cmd_term, "transient_timer", None)
    if timer is None:
        return ang_xy_sq
    scale = 1.0 + boost * (timer > 0.0).to(dtype=ang_xy_sq.dtype)
    return ang_xy_sq * scale


def wheel_slip_l2(
    env,
    asset_cfg,
    sensor_cfg,
    wheel_radius: float = THUNDER_WHEEL_RADIUS_M,
    axis_signs: tuple[float, ...] = URDF_WHEEL_AXIS_SIGNS,
    deadband: float = WHEEL_SLIP_DEADBAND_MPS,
    force_threshold: float = 10.0,
    lat_deadband: float = 0.0,
    lat_scale: float = 0.0,
    max_penalty: float | None = None,
) -> torch.Tensor:
    """Penalize grounded wheel rim speed vs hub ground speed excess (plus optional lateral hub scrub)."""
    robot = env.scene[asset_cfg.name]
    wheel_vel = tensor(robot.data.joint_vel)[:, asset_cfg.joint_ids]
    cache = _robot_cache(robot)
    skey = ('wheel_slip_signs', tuple(axis_signs), wheel_vel.device, wheel_vel.dtype)
    signs = cache.get(skey)
    if signs is None:
        signs = wheel_vel.new_tensor(axis_signs)
        cache[skey] = signs
    rim_vel_x = wheel_vel * signs * float(wheel_radius)
    body_ids = getattr(asset_cfg, "body_ids", None)
    has_body_ids = body_ids is not None and not isinstance(body_ids, slice) and len(body_ids) == wheel_vel.shape[1]
    hub_vel_y = None
    if has_body_ids and hasattr(robot.data, "body_lin_vel_w") and hasattr(robot.data, "root_quat_w"):
        wheel_vel_w = tensor(robot.data.body_lin_vel_w)[:, body_ids, :]
        root_q = tensor(robot.data.root_quat_w)[:, None, :].expand(-1, wheel_vel_w.shape[1], -1)
        hub_vel_b = quat_apply_inverse(root_q.reshape(-1, 4), wheel_vel_w.reshape(-1, 3)).reshape(wheel_vel_w.shape)
        hub_vel_x = hub_vel_b[:, :, 0]
        hub_vel_y = hub_vel_b[:, :, 1]
    else:
        hub_vel_x = tensor(robot.data.root_lin_vel_b)[:, 0:1].expand_as(rim_vel_x)
    slip = (rim_vel_x - hub_vel_x).abs() - float(deadband)
    excess_slip_sq = slip.clamp_min(0.0).square()
    if hub_vel_y is not None and float(lat_scale) > 0.0:
        lat_slip = (hub_vel_y.abs() - float(lat_deadband)).clamp_min(0.0)
        excess_slip_sq = excess_slip_sq + float(lat_scale) * lat_slip.square()
    sensor_data = env.scene.sensors[sensor_cfg.name].data
    raw_forces = getattr(sensor_data, "net_normal_forces_w", None)
    if raw_forces is None:
        raw_forces = sensor_data.net_forces_w
    forces = tensor(raw_forces)[:, sensor_cfg.body_ids, :].norm(dim=-1)
    in_contact = (forces > float(force_threshold)).to(excess_slip_sq.dtype)
    total = torch.sum(excess_slip_sq * in_contact, dim=1)
    if max_penalty is not None:
        total = total.clamp(max=float(max_penalty))
    return total


def airborne_wheel_vel_l2(
    env,
    asset_cfg,
    sensor_cfg,
    command_name: str = 'base_velocity',
    wheel_radius: float = THUNDER_WHEEL_RADIUS_M,
    axis_signs: tuple[float, ...] = URDF_WHEEL_AXIS_SIGNS,
    track_half_width: float = 0.24,
    deadband: float = 0.25,
    force_threshold: float = 10.0,
    max_penalty: float = 16.0,
) -> torch.Tensor:
    """Penalize airborne wheel rim speed deviating from commanded differential speed ``vx +- y_w*wz``."""
    robot = env.scene[asset_cfg.name]
    wheel_vel = tensor(robot.data.joint_vel)[:, asset_cfg.joint_ids]
    ids = tuple(asset_cfg.joint_ids)
    joint_names = getattr(robot, 'joint_names', None)
    cache = _robot_cache(robot)
    skey = ('air_wheel_signs', ids, tuple(axis_signs), tuple(joint_names) if joint_names is not None else None,
            wheel_vel.device, wheel_vel.dtype)
    cached = cache.get(skey)
    if cached is None:
        a_signs = wheel_vel.new_tensor(axis_signs[:len(ids)])
        if joint_names is not None and all(joint_names[idx].startswith(('fr_', 'fl_', 'rr_', 'rl_')) for idx in ids):
            # Right wheels (y < 0) accelerate on +wz (CCW left turn); left wheels (y > 0) decelerate.
            y_signs = wheel_vel.new_tensor([
                1.0 if joint_names[idx].startswith(('fr_', 'rr_')) else -1.0 for idx in ids
            ])
        else:
            y_signs = wheel_vel.new_tensor((1.0, -1.0, 1.0, -1.0)[:len(ids)])
        cached = (a_signs, y_signs)
        cache[skey] = cached
    a_signs, y_signs = cached
    rim_vel_x = wheel_vel * a_signs * float(wheel_radius)
    cmd = env.command_manager.get_command(command_name)
    v_ref = cmd[:, 0:1] + float(track_half_width) * cmd[:, 2:3] * y_signs.unsqueeze(0)
    err = ((rim_vel_x - v_ref).abs() - float(deadband)).clamp_min(0.0)
    sensor_data = env.scene.sensors[sensor_cfg.name].data
    raw_forces = getattr(sensor_data, 'net_normal_forces_w', None)
    if raw_forces is None:
        raw_forces = sensor_data.net_forces_w
    forces = tensor(raw_forces)[:, sensor_cfg.body_ids, :].norm(dim=-1)
    is_airborne = (forces < float(force_threshold)).to(err.dtype)
    total = (err.square() * is_airborne).sum(dim=1).clamp(max=float(max_penalty))
    if getattr(robot.data, 'projected_gravity_b', None) is not None:
        total = total * upright_scale(env)
    return total


def knee_over_chassis_penalty(
    env,
    asset_cfg,
    max_knee_z_b: float = -0.02,
    l1_scale: float = 0.25,
    max_penalty: float = 0.25,
) -> torch.Tensor:
    """Unilateral soft wall when any knee (``*_calf_Link`` origin) rises above ``max_knee_z_b`` in body frame."""
    robot = env.scene[asset_cfg.name]
    data = robot.data
    body_pos_w = tensor(data.body_pos_w)[:, asset_cfg.body_ids, :]
    root_pos_w = tensor(data.root_pos_w)[:, None, :]
    root_q = tensor(data.root_quat_w)[:, None, :].expand(-1, body_pos_w.shape[1], -1)
    rel_w = body_pos_w - root_pos_w
    knee_z_b = quat_apply_inverse(root_q.reshape(-1, 4), rel_w.reshape(-1, 3)).reshape(rel_w.shape)[:, :, 2]
    excess = (knee_z_b - float(max_knee_z_b)).clamp_min(0.0)
    per_knee = excess.square() + float(l1_scale) * excess
    total = per_knee.sum(dim=1).clamp(max=float(max_penalty))
    if getattr(data, 'projected_gravity_b', None) is not None:
        total = total * upright_scale(env)
    return total


def calf_forward_elbow_guard(
    env,
    calf_cfg,
    foot_cfg,
    min_forward_x: float = 0.0,
    l1_scale: float = 0.25,
    max_penalty: float = 1.5,
) -> torch.Tensor:
    """Unilateral guard forbidding backward calf inversion (``calf_v_b.x < min_forward_x``) in all-elbow ``>>`` stance.

    In Thunder V5's parallel all-elbow stance, every clean posture (flat, lateral, slopes, and
    22 cm L9 stair lifting) keeps the calf vector ``foot_pos_b - knee_pos_b`` pointing forward
    (``dir_x > 0``). Returns exact 0.0 for all forward-elbow postures and penalizes backward
    knee collapse/inversion (``c_ang < 0``), with exact L/R mirror invariance.
    """
    robot = env.scene[calf_cfg.name]
    data = robot.data
    body_pos_w = tensor(data.body_pos_w)
    calf_pos_w = body_pos_w[:, calf_cfg.body_ids, :]
    foot_pos_w = body_pos_w[:, foot_cfg.body_ids, :]
    root_q = tensor(data.root_quat_w)[:, None, :].expand(-1, calf_pos_w.shape[1], -1)
    vec_w = foot_pos_w - calf_pos_w
    vec_b = quat_apply_inverse(root_q.reshape(-1, 4), vec_w.reshape(-1, 3)).reshape(vec_w.shape)
    dir_x = vec_b[:, :, 0] / torch.linalg.vector_norm(vec_b, dim=-1).clamp_min(1.0e-4)
    deficit = (float(min_forward_x) - dir_x).clamp_min(0.0)
    per_leg = deficit.square() + float(l1_scale) * deficit
    total = per_leg.sum(dim=1).clamp(max=float(max_penalty))
    if getattr(data, 'projected_gravity_b', None) is not None:
        total = total * upright_scale(env)
    return total


def excess_air_time_penalty(
    env,
    sensor_cfg,
    max_air_time: float = 0.30,
    max_penalty: float = 2.0,
) -> torch.Tensor:
    """Penalize keeping any wheel continuously suspended in mid-air longer than ``max_air_time``.

    Returns exact 0.0 during 4-wheel rolling and crisp <=300 ms stair/lateral steps, while
    paying a continuous per-step penalty on dangling legs (>300 ms) across all terrains.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    cur_air = tensor(sensor.data.current_air_time)[:, sensor_cfg.body_ids]
    excess = (cur_air - float(max_air_time)).clamp_min(0.0)
    total = excess.sum(dim=1).clamp(max=float(max_penalty))
    robot = env.scene['robot'] if isinstance(env.scene, dict) else getattr(env.scene, 'robot', None)
    if robot is None and hasattr(env.scene, '__getitem__'):
        try:
            robot = env.scene['robot']
        except Exception:
            robot = None
    if robot is not None and getattr(getattr(robot, 'data', None), 'projected_gravity_b', None) is not None:
        total = total * upright_scale(env)
    return total


def short_swing_drag_penalty(
    env,
    sensor_cfg,
    min_air_time: float = 0.10,
    grace_steps: int = 10,
) -> torch.Tensor:
    """Penalize micro-skip/ground-scraping touchdowns (``0 < last_air_time < min_air_time``).

    Returns exact 0.0 during continuous 4-wheel rolling (``first_contact == False``) and for
    clean stepping (``last_air_time >= min_air_time``), eliminating 20-80 ms floor scuffing
    without adding any positive hop-farmable bonus.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = tensor(sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids].bool()
    last_air = tensor(sensor.data.last_air_time)[:, sensor_cfg.body_ids]
    min_t = max(float(min_air_time), 1.0e-3)
    short_ratio = ((min_t - last_air).clamp_min(0.0) / min_t)
    valid = first_contact & (last_air > 1.0e-6)
    total = torch.where(valid, short_ratio, 0.0).sum(dim=1)
    ep_buf = getattr(env, 'episode_length_buf', None)
    if ep_buf is not None and int(grace_steps) > 0:
        total = torch.where(ep_buf >= int(grace_steps), total, 0.0)
    robot = env.scene['robot'] if isinstance(env.scene, dict) else getattr(env.scene, 'robot', None)
    if robot is None and hasattr(env.scene, '__getitem__'):
        try:
            robot = env.scene['robot']
        except Exception:
            robot = None
    if robot is not None and getattr(getattr(robot, 'data', None), 'projected_gravity_b', None) is not None:
        total = total * upright_scale(env)
    return total


def wheel_action_rate_l2(env) -> torch.Tensor:
    """Penalize L2 rate of change of the 4 wheel velocity commands (`action[:, 12:]`)."""
    diff = env.action_manager.action[:, 12:] - env.action_manager.prev_action[:, 12:]
    return torch.sum(torch.square(diff), dim=1)


def knee_collapse_guard_l2(
    env,
    asset_cfg,
    max_flex_rad: float = KNEE_COLLAPSE_MAX_FLEX_RAD,
    smooth_terrains=SMOOTH_ROLLING_TERRAINS,
    ext_signs: tuple[float, ...] = KNEE_COLLAPSE_EXT_SIGNS,
    max_penalty: float = 4.0,
) -> torch.Tensor:
    """Unilateral quadratic penalty when any knee collapses beyond ``max_flex_rad`` from POSE on flat/slopes.

    In Thunder V5 all-elbow POSE (FR:+1.76, FL:-1.76, RR:-4.44, RL:+4.44), positive ``dq * ext_sign``
    extends the leg taller and negative ``dq * ext_sign`` collapses/buckles toward the chassis, with
    ``ext_signs = (+1, -1, +1, -1)`` for [FR, FL, RR, RL]. Zero on stairs/boxes so climbing retains
    full leg-tuck clearance, clamped & upright-gated to prevent fallen-robot value-function spikes,
    and exactly L/R sagittal mirror invariant.
    """
    robot = env.scene[asset_cfg.name]
    data = robot.data
    ids = tuple(asset_cfg.joint_ids)
    q = tensor(data.joint_pos)[:, ids]
    q_def = tensor(data.default_joint_pos)[:, ids]
    joint_names = getattr(robot, 'joint_names', None)
    cache = _robot_cache(robot)
    ckey = ('calf_ext_signs', ids, tuple(joint_names) if joint_names is not None else None,
            tuple(ext_signs), q.device, q.dtype)
    signs = cache.get(ckey)
    if signs is None:
        if joint_names is not None and all(joint_names[idx].startswith(('fr_', 'fl_', 'rr_', 'rl_')) for idx in ids):
            sign_list = [(1.0 if joint_names[idx].startswith(('fr_', 'rr_')) else -1.0) for idx in ids]
        else:
            sign_list = list(ext_signs[:len(ids)])
        signs = q.new_tensor(sign_list)
        cache[ckey] = signs
    signed_ext = (q - q_def) * signs
    deficit = (-float(max_flex_rad) - signed_ext).clamp_min(0.0)
    cost = deficit.square().sum(dim=1).clamp(max=float(max_penalty))
    if getattr(data, 'projected_gravity_b', None) is not None:
        cost = cost * (-tensor(data.projected_gravity_b)[:, 2]).clamp(0.0, 0.7) / 0.7
    on_smooth = _terrain_type_mask(env, smooth_terrains)
    return torch.where(on_smooth, cost, 0.0)


# ---------------------------------------------------------------------------
# v0.5.0 restored v0.2.5 proven all-elbow posture, zero-twist hip, and diagonal
# stair/turn gait shaping terms (cached per-step, zero extra CUDA syncs).
# ---------------------------------------------------------------------------


def _height_scan_region_stats(env, sensor_cfg=None, x_range=(-0.50, -0.10), y_range=(-0.30, 0.30)):
    """Return ``(all_finite, z_min, z_max, z_mean)`` over a yaw-aligned height-scanner box."""
    if sensor_cfg is None:
        return None, None, None, None
    sensors = getattr(env.scene, 'sensors', None)
    if sensors is None or sensor_cfg.name not in sensors:
        return None, None, None, None
    sensor = sensors[sensor_cfg.name]
    hits_w = tensor(sensor.data.ray_hits_w)
    cache_key = (sensor_cfg.name, tuple(x_range), tuple(y_range), hits_w.device)
    crop_cache = getattr(env, '_local_flat_crop_cache', None)
    if crop_cache is None:
        crop_cache = {}
        try:
            env._local_flat_crop_cache = crop_cache
        except Exception:
            pass
    crop = crop_cache.get(cache_key)
    if crop is None:
        local = tensor(sensor.ray_starts)
        if local.ndim == 3:
            local = local[0]
        local_xy = local[:, :2]
        res = float(getattr(getattr(sensor.cfg, 'pattern_cfg', None), 'resolution', 0.0) or 0.0)
        tol = max(1e-6, res * 1e-5)
        crop = (
            (local_xy[:, 0] >= x_range[0] - tol) & (local_xy[:, 0] <= x_range[1] + tol)
            & (local_xy[:, 1] >= y_range[0] - tol) & (local_xy[:, 1] <= y_range[1] + tol)
        ).to(device=hits_w.device)
        if not bool(crop.any()):
            raise ValueError(f'height scan crop {x_range}x{y_range} contains no rays')
        crop_cache[cache_key] = crop
    hits_z = hits_w[:, crop, 2]
    finite = torch.isfinite(hits_z)
    all_finite = finite.all(dim=1)
    safe_z = torch.where(finite, hits_z, 0.0)
    return all_finite, safe_z.amin(dim=1), safe_z.amax(dim=1), safe_z.mean(dim=1)


def _local_flat_mask_cfg(env, sensor_cfg=None, x_range=(-0.5, 0.55), y_range=(-0.4, 0.4), max_ptp_m=0.03):
    """Return True where the yaw-aligned height scan over the wheel footprint + lookahead is locally flat."""
    if sensor_cfg is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    sensors = getattr(env.scene, 'sensors', None)
    if sensors is None or sensor_cfg.name not in sensors:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    sensor = sensors[sensor_cfg.name]
    hits_w = tensor(sensor.data.ray_hits_w)
    step = getattr(env, 'common_step_counter', None)
    val_key = (
        step, id(hits_w), getattr(hits_w, '_version', -1),
        sensor_cfg.name, tuple(x_range), tuple(y_range), float(max_ptp_m),
    )
    step_cache = getattr(env, '_thunder_local_flat_val_cache', None)
    if step is not None and step_cache is not None and step_cache[0] == val_key:
        return step_cache[1]

    cache_key = (sensor_cfg.name, tuple(x_range), tuple(y_range), hits_w.device)
    crop_cache = getattr(env, '_local_flat_crop_cache', None)
    if crop_cache is None:
        crop_cache = {}
        try:
            env._local_flat_crop_cache = crop_cache
        except Exception:
            pass
    crop = crop_cache.get(cache_key)
    if crop is None:
        local = tensor(sensor.ray_starts)
        if local.ndim == 3:
            local = local[0]
        local_xy = local[:, :2]
        res = float(getattr(getattr(sensor.cfg, 'pattern_cfg', None), 'resolution', 0.0) or 0.0)
        tol = max(1e-6, res * 1e-5)
        crop = (
            (local_xy[:, 0] >= x_range[0] - tol) & (local_xy[:, 0] <= x_range[1] + tol)
            & (local_xy[:, 1] >= y_range[0] - tol) & (local_xy[:, 1] <= y_range[1] + tol)
        ).to(device=hits_w.device)
        if not bool(crop.any()):
            raise ValueError('local flatness crop contains no height-scanner rays')
        crop_cache[cache_key] = crop
    hits_z = hits_w[:, crop, 2]
    finite = torch.isfinite(hits_z)
    all_finite = finite.all(dim=1)
    safe_z = torch.where(finite, hits_z, 0.0)
    ptp = safe_z.amax(dim=1) - safe_z.amin(dim=1)
    res_mask = all_finite & (ptp < float(max_ptp_m))
    if step is not None:
        try:
            env._thunder_local_flat_val_cache = (val_key, res_mask)
        except Exception:
            pass
    return res_mask


def _steady_mask(env, command_name: str | None, n: int, device) -> torch.Tensor:
    """Return True for envs not in an active command-jump / braking transient window."""
    if command_name is not None and getattr(env, 'command_manager', None) is not None:
        get_term = getattr(env.command_manager, 'get_term', None)
        if callable(get_term):
            try:
                cmd_term = get_term(command_name)
                t_timer = getattr(cmd_term, 'transient_timer', None)
                if t_timer is not None:
                    return tensor(t_timer) <= 0.0
            except Exception:
                pass
    return torch.ones(n, dtype=torch.bool, device=device)


def local_flat_leg_lock_l2(env, asset_cfg, command_name='base_velocity', sensor_cfg=None,
                           local_flat_x=(-0.5, 0.55), local_flat_y=(-0.4, 0.4),
                           local_flat_max_ptp_m=0.03, sym_scale=0.5,
                           lateral_cmd_idxs=(1, 2), lateral_threshold=0.05,
                           turn_scale=1.0, turn_cmd_threshold=0.25,
                           flat_scale=1.0, flat_l1_scale=0.0,
                           apply_flat_scale_to_local_flat=False):
    """Quadratic thigh/calf POSE lock and L/R mirror symmetry strictly on flat / local-flat ground."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    dq = data.joint_pos.torch[:, ids] - data.default_joint_pos.torch[:, ids]
    on_true_flat = _terrain_type_mask(env, ('flat',))
    on_local_flat = _local_flat_mask_cfg(
        env, sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
    )
    on_flat = on_true_flat | on_local_flat
    cost = dq.square().sum(dim=1)
    cmd_lat = None
    if sym_scale > 0.0 and dq.shape[1] == 8:
        cmd_lat = env.command_manager.get_command(command_name)[:, list(lateral_cmd_idxs)]
        straight = torch.linalg.vector_norm(cmd_lat, dim=1) < float(lateral_threshold)
        front_asym = (dq[:, 0:2] + dq[:, 2:4]).square().sum(dim=1)
        rear_asym = (dq[:, 4:6] + dq[:, 6:8]).square().sum(dim=1)
        cost = cost + torch.where(straight, float(sym_scale) * (front_asym + rear_asym), 0.0)
    if float(flat_scale) != 1.0 or float(flat_l1_scale) > 0.0:
        flat_region = on_true_flat
        if bool(apply_flat_scale_to_local_flat):
            flat_region = flat_region | (on_local_flat & (~_terrain_type_mask(env, SLOPE_TERRAINS)))
        steady_flat = flat_region & _steady_mask(env, command_name, dq.shape[0], dq.device)
        flat_cost = float(flat_scale) * cost
        if float(flat_l1_scale) > 0.0:
            flat_cost = flat_cost + float(flat_l1_scale) * dq.abs().sum(dim=1)
        cost = torch.where(steady_flat, flat_cost, cost)
    if float(turn_scale) != 1.0:
        if cmd_lat is None:
            cmd_lat = env.command_manager.get_command(command_name)[:, list(lateral_cmd_idxs)]
        turning = torch.linalg.vector_norm(cmd_lat, dim=1) >= float(turn_cmd_threshold)
        cost = torch.where(turning, float(turn_scale) * cost, cost)
    return torch.where(on_flat, cost, 0.0)


def hip_deviation_l2(env, asset_cfg, command_name='base_velocity', lateral_cmd_idxs=(1, 2),
                     lateral_scale=0.25, lateral_threshold=0.05, sym_scale=0.0, lateral_std=None,
                     smooth_deadband_rad=0.0, smooth_terrains=None, height_sensor_cfg=None,
                     local_flat_x=(-0.5, 0.55), local_flat_y=(-0.4, 0.4), local_flat_max_ptp_m=0.03,
                     flat_move_deadband_rad=None, flat_move_cmd_min=0.25, flat_move_scale=1.0):
    """Quadratic hip anti-splay and straight-motion L/R centering guard (canonical [FR, FL, RR, RL] hips)."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    dq = data.joint_pos.torch[:, ids] - data.default_joint_pos.torch[:, ids]
    flat_moving_steady = None
    if (flat_move_deadband_rad is not None and float(flat_move_deadband_rad) < float(smooth_deadband_rad)) or float(flat_move_scale) != 1.0:
        on_true_flat = _terrain_type_mask(env, ('flat',))
        cmd_vx = env.command_manager.get_command(command_name)[:, 0].abs()
        flat_moving_steady = (
            on_true_flat
            & (cmd_vx >= float(flat_move_cmd_min))
            & _steady_mask(env, command_name, dq.shape[0], dq.device)
        )
    if float(smooth_deadband_rad) > 0.0:
        s_terrains = SMOOTH_ROLLING_TERRAINS if smooth_terrains is None else smooth_terrains
        on_smooth = _terrain_type_mask(env, s_terrains) | _local_flat_mask_cfg(
            env, height_sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
        )
        eff_db = torch.full((dq.shape[0],), float(smooth_deadband_rad), device=dq.device, dtype=dq.dtype)
        if flat_moving_steady is not None and flat_move_deadband_rad is not None and float(flat_move_deadband_rad) < float(smooth_deadband_rad):
            eff_db = torch.where(flat_moving_steady, torch.full_like(eff_db, float(flat_move_deadband_rad)), eff_db)
        dq_db = (dq.abs() - eff_db[:, None]).clamp_min(0.0) * dq.sign()
        dq_for_dev = torch.where(on_smooth[:, None], dq_db, dq)
    else:
        dq_for_dev = dq
    dev_sq = dq_for_dev.square().sum(dim=1)
    if flat_moving_steady is not None and float(flat_move_scale) != 1.0:
        dev_sq = torch.where(flat_moving_steady, float(flat_move_scale) * dev_sq, dev_sq)
    gate = _lateral_maneuver_gate(env, command_name, lateral_cmd_idxs, lateral_std=lateral_std)
    if gate is not None:
        scale = float(lateral_scale) + (1.0 - float(lateral_scale)) * gate
        cost = scale * dev_sq
        if float(sym_scale) > 0.0 and dq.shape[1] == 4:
            # Keep exact L/R pelvis symmetry tight even inside the smooth static-torque deadband.
            asym = (dq[:, 0] + dq[:, 1]).square() + (dq[:, 2] + dq[:, 3]).square()
            cost = cost + float(sym_scale) * gate * asym
        return cost
    cmd = env.command_manager.get_command(command_name)[:, list(lateral_cmd_idxs)]
    straight = torch.linalg.vector_norm(cmd, dim=1) < float(lateral_threshold)
    cost = torch.where(straight, dev_sq, float(lateral_scale) * dev_sq)
    if float(sym_scale) > 0.0 and dq.shape[1] == 4:
        asym = (dq[:, 0] + dq[:, 1]).square() + (dq[:, 2] + dq[:, 3]).square()
        cost = cost + torch.where(straight, float(sym_scale) * asym, 0.0)
    return cost


def straight_hip_vel_l2(env, asset_cfg, command_name='base_velocity', lateral_cmd_idxs=(1, 2),
                        lateral_scale=0.15, lateral_threshold=0.15, max_penalty=200.0):
    """Damp hip abduction angular velocity during straight/standing motion across all terrains."""
    data = env.scene[asset_cfg.name].data
    vel_sq = data.joint_vel.torch[:, asset_cfg.joint_ids].square().sum(dim=1).clamp(max=float(max_penalty))
    cmd = env.command_manager.get_command(command_name)[:, list(lateral_cmd_idxs)]
    straight = torch.linalg.vector_norm(cmd, dim=1) < float(lateral_threshold)
    return torch.where(straight, vel_sq, float(lateral_scale) * vel_sq)


def straight_lateral_vel_l2(env, command_name='base_velocity', vy_cmd_threshold=0.05,
                            yaw_cmd_threshold=0.15, max_penalty=10.0):
    """Penalize unintended body-frame lateral sway (vy) during straight climbing and rolling."""
    cmd = env.command_manager.get_command(command_name)
    straight = (cmd[:, 1].abs() < float(vy_cmd_threshold)) & (cmd[:, 2].abs() < float(yaw_cmd_threshold))
    vy_sq = tensor(env.scene['robot'].data.root_lin_vel_b)[:, 1].square().clamp(max=float(max_penalty))
    return torch.where(straight, vy_sq, 0.0)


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


def calf_backward_splay_l2(env, calf_cfg, wheel_cfg, min_calf_fwd_deg=8.0, max_calf_fwd_deg=None,
                           upper_scale=1.0, command_name=None, reverse_min_calf_fwd_deg=None,
                           reverse_cmd_threshold=0.10, l1_scale=0.0, max_penalty=None,
                           climb_terrains=None, climb_min_pitch_up_deg=10.0,
                           climb_lower_scale=1.0, climb_lower_l1_scale=0.0,
                           climb_inv_terrains=None, climb_inv_deg=0.0,
                           climb_inv_l2_scale=0.0, climb_inv_l1_scale=0.0,
                           climb_inv_max_penalty=None,
                           down_terrains=None, down_max_calf_fwd_deg=None,
                           down_upper_scale=None, down_upper_l1_scale=0.0):
    """Deadbanded two-sided quadratic (+ optional terrain/inversion/downhill L1) parallel-elbow calf guard.

    - Relaxes lower calf floor during active reverse motion (``cmd_vx < -reverse_cmd_threshold``).
    - Optional ``climb_inv_terrains`` + ``climb_inv_deg``/``climb_inv_l2_scale``/``climb_inv_l1_scale``
      penalizes true backward calf inversion (``calf < climb_inv_deg``, e.g. ``0 deg``) strictly during
      forward/omni climbing on ``climb_inv_terrains`` (0% interference on ``[0, +8] deg`` Step-1 touch
      compression and reverse climbs!). Paired with climbing knee-roof release so forward-elbow legs
      clear 22-25 cm risers symmetrically without locking backward.
    - Optional ``down_terrains`` + ``down_max_calf_fwd_deg``/``down_upper_scale``/``down_upper_l1_scale``
      curbs downhill rear-leg stiff-crutch over-extension (+68..70 deg) strictly on downstairs without
      affecting uphill push-off or ramps. Exact L/R mirror invariant.
    """
    calf_vec_b = _body_frame_link_vectors(env, calf_cfg, wheel_cfg)
    calf_len = torch.linalg.vector_norm(calf_vec_b, dim=-1).clamp_min(1.0e-6)
    fwd_sin = calf_vec_b[..., 0] / calf_len
    min_sin_fwd = math.sin(math.radians(float(min_calf_fwd_deg)))
    reversing = None
    if command_name is not None and (reverse_min_calf_fwd_deg is not None or climb_inv_terrains):
        cmd = env.command_manager.get_command(command_name)
        reversing = (cmd[:, 0] < -float(reverse_cmd_threshold)).unsqueeze(1)
    if reversing is not None and reverse_min_calf_fwd_deg is not None:
        min_sin_rev = math.sin(math.radians(float(reverse_min_calf_fwd_deg)))
        min_sin = torch.where(reversing, torch.full_like(fwd_sin, min_sin_rev), torch.full_like(fwd_sin, min_sin_fwd))
    else:
        min_sin = min_sin_fwd
    deficit = (min_sin - fwd_sin).clamp_min(0.0)
    lower_cost = deficit.square()
    if float(l1_scale) > 0.0:
        lower_cost = lower_cost + float(l1_scale) * deficit
    if climb_terrains and (float(climb_lower_scale) != 1.0 or float(climb_lower_l1_scale) > 0.0):
        data = env.scene[calf_cfg.name].data
        g_raw = getattr(data, 'projected_gravity_b', None)
        if g_raw is not None:
            g = tensor(g_raw)
            down = (-g[:, 2]).clamp_min(1.0e-6)
            pitch_up = -torch.atan2(g[:, 0], torch.hypot(g[:, 1], down))
            on_mid_climb = _terrain_type_mask(env, climb_terrains) & (
                pitch_up >= math.radians(float(climb_min_pitch_up_deg))
            )
            eff_l1 = max(float(l1_scale), float(climb_lower_l1_scale))
            climb_cost = float(climb_lower_scale) * deficit.square() + eff_l1 * deficit
            lower_cost = torch.where(on_mid_climb[:, None], climb_cost, lower_cost)
    inv_extra = None
    if climb_inv_terrains and (float(climb_inv_l2_scale) > 0.0 or float(climb_inv_l1_scale) > 0.0):
        inv_sin = math.sin(math.radians(float(climb_inv_deg)))
        inv_def = (inv_sin - fwd_sin).clamp_min(0.0)
        inv_per_leg = float(climb_inv_l2_scale) * inv_def.square() + float(climb_inv_l1_scale) * inv_def
        on_inv_climb = _terrain_type_mask(env, climb_inv_terrains)[:, None]
        if reversing is not None:
            on_inv_climb = on_inv_climb & (~reversing)
        inv_sum = torch.where(on_inv_climb, inv_per_leg, 0.0).sum(dim=1)
        if climb_inv_max_penalty is not None:
            inv_sum = inv_sum.clamp(max=float(climb_inv_max_penalty))
        inv_extra = inv_sum
    cost = lower_cost
    if max_calf_fwd_deg is not None:
        max_sin = math.sin(math.radians(float(max_calf_fwd_deg)))
        excess = (fwd_sin - max_sin).clamp_min(0.0)
        upper_cost = float(upper_scale) * excess.square()
        if down_terrains and (
            down_max_calf_fwd_deg is not None
            or down_upper_scale is not None
            or float(down_upper_l1_scale) > 0.0
        ):
            on_down = _terrain_type_mask(env, down_terrains)
            d_max_deg = float(max_calf_fwd_deg) if down_max_calf_fwd_deg is None else float(down_max_calf_fwd_deg)
            d_scale = float(upper_scale) if down_upper_scale is None else float(down_upper_scale)
            d_excess = (fwd_sin - math.sin(math.radians(d_max_deg))).clamp_min(0.0)
            d_upper = d_scale * d_excess.square()
            if float(down_upper_l1_scale) > 0.0:
                d_upper = d_upper + float(down_upper_l1_scale) * d_excess
            upper_cost = torch.where(on_down[:, None], d_upper, upper_cost)
        cost = cost + upper_cost
    total = cost.sum(dim=1)
    if inv_extra is not None:
        total = total + inv_extra
    if max_penalty is not None:
        total = total.clamp(max=float(max_penalty))
    return total


def wheel_backward_retreat_l2(env, thigh_cfg, wheel_cfg, max_behind_hip_m=0.16,
                              command_name=None, reverse_max_behind_hip_m=None,
                              reverse_cmd_threshold=0.10, l1_scale=0.0, max_penalty=None):
    """One-sided quadratic (+ optional L1) guard preventing wheels from retreating far behind their hips.

    Relaxes ``max_behind_hip_m`` to ``reverse_max_behind_hip_m`` strictly during active reverse motion
    (``cmd_vx < -reverse_cmd_threshold``) so rear wheels can step backward onto 18-22 cm stair risers.
    """
    rel_b = _body_frame_link_vectors(env, thigh_cfg, wheel_cfg)
    if command_name is not None and reverse_max_behind_hip_m is not None:
        cmd = env.command_manager.get_command(command_name)
        reversing = (cmd[:, 0] < -float(reverse_cmd_threshold)).unsqueeze(1)
        lim = torch.where(
            reversing,
            torch.full_like(rel_b[..., 0], float(reverse_max_behind_hip_m)),
            torch.full_like(rel_b[..., 0], float(max_behind_hip_m)),
        )
    else:
        lim = float(max_behind_hip_m)
    retreat = (-lim - rel_b[..., 0]).clamp_min(0.0)
    cost = retreat.square()
    if float(l1_scale) > 0.0:
        cost = cost + float(l1_scale) * retreat
    total = cost.sum(dim=1)
    if max_penalty is not None:
        total = total.clamp(max=float(max_penalty))
    return total


def same_side_wheel_clearance_l2(
    env,
    wheel_cfg,
    min_wheel_dx_m: float = 0.36,
    l1_scale: float = 0.25,
    max_penalty: float | None = 1.5,
) -> torch.Tensor:
    """Guard longitudinal separation between same-side front & rear wheels in body frame ([FR, FL, RR, RL]).

    Standing wheelbase is ~0.60 m; clean climbing keeps ``x_front - x_rear >= 0.36 m`` (exact 0.0 cost).
    Directly penalizes Step-1 riser jams where a front wheel folds backward under the belly toward the
    same-side rear wheel (~0.20 m tire collision), with exact L/R mirror invariance and bounded cap.
    """
    data = env.scene[wheel_cfg.name].data
    body_pos_w = tensor(data.body_pos_w)[:, wheel_cfg.body_ids, :]
    if body_pos_w.shape[1] != 4:
        raise ValueError(f"Expected 4 wheels in [FR, FL, RR, RL] order, got {body_pos_w.shape[1]}")
    root_pos_w = tensor(data.root_pos_w)
    root_q = tensor(data.root_quat_w)[:, None, :].expand(-1, 4, -1)
    rel_w = body_pos_w - root_pos_w[:, None, :]
    pos_b = quat_apply_inverse(root_q.reshape(-1, 4), rel_w.reshape(-1, 3)).reshape(rel_w.shape)
    dx_r = pos_b[:, 0, 0] - pos_b[:, 2, 0]
    dx_l = pos_b[:, 1, 0] - pos_b[:, 3, 0]
    def_r = (float(min_wheel_dx_m) - dx_r).clamp_min(0.0)
    def_l = (float(min_wheel_dx_m) - dx_l).clamp_min(0.0)
    total = def_r.square() + def_l.square()
    if float(l1_scale) > 0.0:
        total = total + float(l1_scale) * (def_r + def_l)
    if max_penalty is not None:
        total = total.clamp(max=float(max_penalty))
    if getattr(data, 'projected_gravity_b', None) is not None:
        total = total * upright_scale(env)
    return total


def knee_above_chassis_l2(env, thigh_cfg, calf_cfg, max_knee_above_hip_m=-0.02,
                          climb_terrains=None, climb_max_knee_above_hip_m=None):
    """One-sided quadratic guard preventing knees from rising excessively above hips.

    Optionally relaxes the ceiling strictly on ``climb_terrains`` (e.g. ``+11 cm`` on ``STAIRS_UP``)
    so forward-elbow legs can lift wheels cleanly over 22-25 cm risers without folding calves backward.
    """
    rel_b = _body_frame_link_vectors(env, thigh_cfg, calf_cfg)
    if climb_terrains and climb_max_knee_above_hip_m is not None:
        on_climb = _terrain_type_mask(env, climb_terrains)[:, None]
        lim = torch.where(
            on_climb,
            torch.full_like(rel_b[..., 2], float(climb_max_knee_above_hip_m)),
            torch.full_like(rel_b[..., 2], float(max_knee_above_hip_m)),
        )
    else:
        lim = float(max_knee_above_hip_m)
    excess = (rel_b[..., 2] - lim).clamp_min(0.0)
    return excess.square().sum(dim=1)


def stair_entry_rear_stilt_l2(
    env,
    thigh_cfg,
    height_sensor_cfg,
    command_name: str = 'base_velocity',
    climb_terrains=STAIRS_UP_TERRAINS,
    rear_x_range=(-0.50, 0.12),
    rear_y_range=(-0.30, 0.30),
    rear_flat_max_ptp_m: float = 0.03,
    front_x_range=None,
    min_step_m: float = 0.08,
    max_rear_hip_height_m: float = 0.520,
    min_cmd_vx: float = 0.10,
    l1_scale: float = 0.25,
    max_penalty: float | None = 0.045,
) -> torch.Tensor:
    """Penalize rear-leg stilt over-extension strictly during the Step-0 entry window.

    Active on ``climb_terrains`` when moving forward (``cmd_vx > min_cmd_vx``), the rear+belly
    ground box (``rear_x_range``, e.g. ``[-0.50, +0.12]``) is still locally flat (so it auto-shuts
    off at ``x >= 1.10 m`` before the belly crosses Step 0 into Step 1-2, preserving 25 cm L9
    clearance!), and—when ``front_x_range`` is provided—a real ``>= min_step_m`` riser has entered
    the front contact box (exact 0 on flat pit & top landings). Exact L/R mirror invariant.
    """
    data = env.scene[thigh_cfg.name].data
    body_pos_w = tensor(data.body_pos_w)[:, thigh_cfg.body_ids, :]
    if body_pos_w.shape[1] != 4:
        raise ValueError(f'Expected 4 thigh links in [FR, FL, RR, RL] order, got {body_pos_w.shape[1]}')
    rear_ok, rear_min, rear_max, rear_mean = _height_scan_region_stats(
        env, height_sensor_cfg, rear_x_range, rear_y_range
    )
    if rear_ok is None:
        return torch.zeros(body_pos_w.shape[0], device=body_pos_w.device, dtype=body_pos_w.dtype)
    on_climb = _terrain_type_mask(env, climb_terrains)
    rear_flat = rear_ok & ((rear_max - rear_min) < float(rear_flat_max_ptp_m))
    active = on_climb & rear_flat
    if front_x_range is not None and float(min_step_m) > 0.0:
        front_ok, _, front_max, _ = _height_scan_region_stats(
            env, height_sensor_cfg, front_x_range, rear_y_range
        )
        if front_ok is None:
            return torch.zeros(body_pos_w.shape[0], device=body_pos_w.device, dtype=body_pos_w.dtype)
        active = active & front_ok & ((front_max - rear_mean) >= float(min_step_m))
    if command_name is not None and getattr(env, 'command_manager', None) is not None:
        cmd = env.command_manager.get_command(command_name)
        active = active & (cmd[:, 0] > float(min_cmd_vx))
    rear_hip_h = body_pos_w[:, 2:4, 2] - rear_mean.unsqueeze(1)
    excess = (rear_hip_h - float(max_rear_hip_height_m)).clamp_min(0.0)
    per_leg = excess.square()
    if float(l1_scale) > 0.0:
        per_leg = per_leg + float(l1_scale) * excess
    total = 0.5 * per_leg.sum(dim=1)
    if max_penalty is not None:
        total = total.clamp(max=float(max_penalty))
    total = torch.where(active, total, 0.0)
    if getattr(data, 'projected_gravity_b', None) is not None:
        total = total * upright_scale(env)
    return total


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
                        local_flat_x=(-0.5, 0.55), local_flat_y=(-0.4, 0.4),
                        local_flat_max_ptp_m=0.03, min_cmd_speed=0.1,
                        flat_turn_cmd_threshold=None):
    """Return True when gait stepping is active (uneven motion, plus optional non-slope flat turns/strafe)."""
    on_smooth = _terrain_type_mask(env, smooth_terrains) | _local_flat_mask_cfg(
        env, height_sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
    )
    cmd = env.command_manager.get_command(command_name)
    moving_xy = torch.linalg.vector_norm(cmd[:, :2], dim=1) > float(min_cmd_speed)
    if flat_turn_cmd_threshold is None:
        return (~on_smooth) & moving_xy
    turning = torch.hypot(cmd[:, 1], cmd[:, 2]) >= float(flat_turn_cmd_threshold)
    on_slope = _terrain_type_mask(env, SLOPE_TERRAINS + CROSSFALL_TERRAINS)
    return ((~on_smooth) & (moving_xy | turning)) | (on_smooth & (~on_slope) & turning)


def smooth_wheel_airborne_penalty(env, sensor_cfg, height_sensor_cfg=None,
                                  smooth_terrains=SMOOTH_ROLLING_TERRAINS,
                                  local_flat_x=(-0.5, 0.55), local_flat_y=(-0.4, 0.4),
                                  local_flat_max_ptp_m=0.03, contact_threshold_n=10.0,
                                  command_name='base_velocity', flat_turn_scale=1.0,
                                  turn_cmd_threshold=0.25, slope_scale=1.0,
                                  flat_turn_multi_scale=None, flat_lateral_scale=None,
                                  hill_hold_terrains=None, hill_hold_cmd_max=0.05,
                                  hill_hold_scale=0.0):
    """Penalize airborne wheels on straight flat, local-flat platforms, slopes, and zero-cmd stair/slope hill-hold."""
    c = _wheel_contact_mask(env, sensor_cfg, contact_threshold_n)
    on_smooth = _terrain_type_mask(env, smooth_terrains) | _local_flat_mask_cfg(
        env, height_sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
    )
    raw_air = (1.0 - c).sum(dim=1)
    air_count = raw_air
    cmd = None
    if (
        float(flat_turn_scale) != 1.0
        or float(slope_scale) != 1.0
        or flat_turn_multi_scale is not None
        or flat_lateral_scale is not None
    ):
        on_slope = _terrain_type_mask(env, SLOPE_TERRAINS + CROSSFALL_TERRAINS)
        scale = torch.where(on_slope, float(slope_scale), 1.0)
        if float(flat_turn_scale) != 1.0 or flat_turn_multi_scale is not None or flat_lateral_scale is not None:
            cmd = env.command_manager.get_command(command_name)
            on_flat_only = on_smooth & (~on_slope)
            turning = torch.hypot(cmd[:, 1], cmd[:, 2]) >= float(turn_cmd_threshold)
            multi_scale = float(flat_turn_scale) if flat_turn_multi_scale is None else float(flat_turn_multi_scale)
            turn_scale = torch.where(raw_air <= 1.0, float(flat_turn_scale), multi_scale)
            scale = torch.where(on_flat_only & turning, turn_scale, scale)
            if flat_lateral_scale is not None:
                lateral = cmd[:, 1].abs() >= float(turn_cmd_threshold)
                scale = torch.where(on_flat_only & lateral, float(flat_lateral_scale), scale)
        air_count = scale * raw_air
    out = torch.where(on_smooth, air_count, 0.0)
    if float(hill_hold_scale) > 0.0 and hill_hold_terrains:
        if cmd is None:
            cmd = env.command_manager.get_command(command_name)
        holding = torch.linalg.vector_norm(cmd, dim=1) < float(hill_hold_cmd_max)
        on_hold = _terrain_type_mask(env, hill_hold_terrains) & holding
        out = torch.where(on_hold, torch.maximum(out, float(hill_hold_scale) * raw_air), out)
    return out


def _rising_entry_mask(env, command_name, height_sensor_cfg, smooth_terrains,
                       local_flat_x, local_flat_y, local_flat_max_ptp_m,
                       min_cmd_speed, entry_pitch_deg, pitch_signed):
    """True strictly when driving forward on level non-smooth terrain into a rising step ahead."""
    on_smooth = _terrain_type_mask(env, smooth_terrains) | _local_flat_mask_cfg(
        env, height_sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
    )
    cmd = env.command_manager.get_command(command_name)
    forward = cmd[:, 0] > float(min_cmd_speed)
    level = pitch_signed.abs() < math.radians(float(entry_pitch_deg))
    mask = (~on_smooth) & forward & level
    if height_sensor_cfg is None or height_sensor_cfg.name not in env.scene.sensors:
        return mask & (~_terrain_type_mask(env, ('pyramid_stairs',)))
    sensor = env.scene.sensors[height_sensor_cfg.name]
    hits_z = tensor(sensor.data.ray_hits_w)[..., 2]
    cache_key = ('rising_entry', height_sensor_cfg.name, tuple(local_flat_x), tuple(local_flat_y), hits_z.device)
    cache = getattr(env, '_local_flat_crop_cache', None)
    if cache is None:
        cache = {}
        try:
            env._local_flat_crop_cache = cache
        except Exception:
            pass
    crops = cache.get(cache_key)
    if crops is None:
        local = tensor(sensor.ray_starts)
        if local.ndim == 3:
            local = local[0]
        local_xy = local[:, :2]
        res = float(getattr(getattr(sensor.cfg, 'pattern_cfg', None), 'resolution', 0.0) or 0.0)
        tol = max(1e-6, res * 1e-5)
        in_y = (local_xy[:, 1] >= local_flat_y[0] - tol) & (local_xy[:, 1] <= local_flat_y[1] + tol)
        front = (in_y & (local_xy[:, 0] > tol) & (local_xy[:, 0] <= local_flat_x[1] + tol)).to(device=hits_z.device)
        rear = (in_y & (local_xy[:, 0] >= local_flat_x[0] - tol) & (local_xy[:, 0] <= tol)).to(device=hits_z.device)
        if not bool(front.any()) or not bool(rear.any()):
            raise ValueError('rising entry crop requires both front and rear height-scanner rays')
        crops = (front, rear)
        cache[cache_key] = crops
    front_crop, rear_crop = crops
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
                                local_flat_x=(-0.5, 0.55), local_flat_y=(-0.4, 0.4),
                                local_flat_max_ptp_m=0.03, contact_threshold_n=10.0,
                                min_cmd_speed=0.1, flat_turn_cmd_threshold=None,
                                down_pitch_deg=None, down_scale=1.0,
                                entry_pitch_deg=None, entry_front_scale=1.0,
                                down_terrains=(), multi_air_scale=0.0):
    """Penalize simultaneous front-pair, rear-pair, or >=3-wheel flight on uneven terrain / flat turns."""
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
        cmd = env.command_manager.get_command(command_name)
        descending = descending & (cmd[:, 0] >= -float(min_cmd_speed))
        cost = torch.where(descending, float(down_scale) * cost, cost)
    return torch.where(active, cost, 0.0)


def rough_trot_gait_reward(env, sensor_cfg, command_name='base_velocity',
                           height_sensor_cfg=None, smooth_terrains=SMOOTH_ROLLING_TERRAINS,
                           local_flat_x=(-0.5, 0.55), local_flat_y=(-0.4, 0.4),
                           local_flat_max_ptp_m=0.03, contact_threshold_n=10.0,
                           min_cmd_speed=0.1, flat_turn_cmd_threshold=None,
                           max_air_s=None):
    """Pure 2-wheel diagonal trot reward on uneven terrain & flat turns/strafe, capped at ``max_air_s``."""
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

    Returns ``(has_any_exact_bool, valid_env [N], z_w [N, K], on_drop_edge [N, K])``.
    Caches GPU tables and a Python ``has_any_exact`` flag to avoid per-step CUDA syncs.
    """
    n, k = xy_w.shape[0], xy_w.shape[1]
    terrain = getattr(env.scene, 'terrain', None)
    if terrain is None or not hasattr(terrain, 'terrain_levels') or not hasattr(terrain, 'terrain_types'):
        return (
            False,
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
        gen_cfg = getattr(getattr(terrain, 'cfg', None), 'terrain_generator', None)
        if h_raw is None or e_raw is None or v_raw is None or res is None or gen_cfg is None:
            return (
                False,
                torch.zeros(n, dtype=torch.bool, device=xy_w.device),
                torch.zeros((n, k), dtype=xy_w.dtype, device=xy_w.device),
                torch.zeros((n, k), dtype=torch.bool, device=xy_w.device),
            )
        v_tensor = torch.as_tensor(v_raw, dtype=torch.bool, device=xy_w.device)
        has_any = bool(v_tensor.any().item())
        cache = (
            torch.as_tensor(h_raw, dtype=torch.float32, device=xy_w.device),
            torch.as_tensor(e_raw, dtype=torch.bool, device=xy_w.device),
            v_tensor,
            float(res),
            float(gen_cfg.size[0]),
            float(gen_cfg.size[1]),
            has_any,
        )
        try:
            env._thunder_exact_stair_grid_gpu = cache
        except Exception:
            pass
    h_grid, e_grid, v_grid, res, sx, sy, has_any = cache
    if not has_any:
        return (
            False,
            torch.zeros(n, dtype=torch.bool, device=xy_w.device),
            torch.zeros((n, k), dtype=xy_w.dtype, device=xy_w.device),
            torch.zeros((n, k), dtype=torch.bool, device=xy_w.device),
        )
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
    return True, valid_env, z_w, on_edge


def rough_swing_clearance_reward(env, sensor_cfg, thigh_cfg, wheel_cfg, command_name='base_velocity',
                                 height_sensor_cfg=None, smooth_terrains=SMOOTH_ROLLING_TERRAINS,
                                 local_flat_x=(-0.5, 0.55), local_flat_y=(-0.4, 0.4),
                                 local_flat_max_ptp_m=0.03, contact_threshold_n=10.0,
                                 min_cmd_speed=0.1, target_clearance_m=0.12,
                                 entry_pitch_deg=None, entry_scale=0.0,
                                 max_air_s=None, max_down_pitch_deg=None,
                                 exclude_terrains=(), tent_decay=False,
                                 wheel_radius_m=0.10, ahead_look_m=0.18,
                                 over_tread_margin_m=0.05, allow_single_swing=True,
                                 single_swing_scale=1.0,
                                 flat_turn_cmd_threshold=None,
                                 flat_turn_target_clearance_m=0.075,
                                 flat_turn_scale=1.0):
    """Reward terrain-accurate stair-riser swing clearance and optional flat spot-yaw/lateral wheel lift."""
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
        s_scale = max(float(single_swing_scale), 0.0)
        allowed_swing = torch.stack((
            diag_b + s_scale * single_swing[:, 0],
            diag_a + s_scale * single_swing[:, 1],
            diag_a + s_scale * single_swing[:, 2],
            diag_b + s_scale * single_swing[:, 3],
        ), dim=1).clamp(max=1.0)
    else:
        allowed_swing = torch.stack((diag_b, diag_a, diag_a, diag_b), dim=1)
    rel_z = _body_frame_link_vectors(env, thigh_cfg, wheel_cfg)[..., 2]
    cap = float(target_clearance_m)

    def _lift_shape(dz, cap_m=cap):
        h = dz.clamp_min(0.0)
        if tent_decay:
            return (cap_m - (h - cap_m).abs()).clamp_min(0.0)
        return h.clamp(max=cap_m)

    contra_dz = torch.stack((
        rel_z[:, 0] - rel_z[:, 1],
        rel_z[:, 1] - rel_z[:, 0],
        rel_z[:, 2] - rel_z[:, 3],
        rel_z[:, 3] - rel_z[:, 2],
    ), dim=1)
    score_body = (allowed_swing * _lift_shape(contra_dz)).sum(dim=1)

    robot_data = env.scene[wheel_cfg.name].data
    wheel_pos_w = tensor(robot_data.body_pos_w)[:, wheel_cfg.body_ids, :]
    has_any_exact, valid_exact, z_under, _ = _sample_exact_stair_grid(env, wheel_pos_w[..., :2])
    if has_any_exact:
        cmd_xy = env.command_manager.get_command(command_name)[:, :2]
        cmd_xy_norm = torch.linalg.vector_norm(cmd_xy, dim=1, keepdim=True)
        has_xy_dir = cmd_xy_norm.squeeze(1) > float(min_cmd_speed)
        dir_b = cmd_xy / cmd_xy_norm.clamp_min(1.0e-6)
        yaw = euler_xyz_from_quat(tensor(robot_data.root_quat_w))[2]
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        dir_w = torch.stack((cy * dir_b[:, 0] - sy * dir_b[:, 1], sy * dir_b[:, 0] + cy * dir_b[:, 1]), dim=-1)
        _, _, z_mid, _ = _sample_exact_stair_grid(env, wheel_pos_w[..., :2] + dir_w[:, None, :] * (0.5 * float(ahead_look_m)))
        _, _, z_ahead, _ = _sample_exact_stair_grid(env, wheel_pos_w[..., :2] + dir_w[:, None, :] * float(ahead_look_m))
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
        # Pure-yaw spins on stairs have no linear XY lookahead direction; use body-frame clearance target.
        score = torch.where(valid_exact & has_xy_dir, score_exact, score_body)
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
    on_smooth = _terrain_type_mask(env, smooth_terrains) | _local_flat_mask_cfg(
        env, height_sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
    )
    cmd = env.command_manager.get_command(command_name)
    moving_xy = torch.linalg.vector_norm(cmd[:, :2], dim=1) > float(min_cmd_speed)
    if flat_turn_cmd_threshold is not None:
        turning = torch.hypot(cmd[:, 1], cmd[:, 2]) >= float(flat_turn_cmd_threshold)
        active = (~on_smooth) & (moving_xy | turning)
    else:
        turning = None
        active = (~on_smooth) & moving_xy
    reversing_up = cmd[:, 0] < -float(min_cmd_speed)
    if exclude_terrains:
        # Suppress swing-lift bonus when descending stairs_down, but RE-ENABLE when reversing UP!
        active = active & ((~_terrain_type_mask(env, exclude_terrains)) | reversing_up)
    if max_down_pitch_deg is not None:
        # Nose-down pitch > max_down_pitch_deg suppresses forward downhill lift, not reverse uphill climb!
        active = active & ((pitch_signed <= math.radians(float(max_down_pitch_deg))) | reversing_up)
    result = torch.where(active, score, 0.0)
    if flat_turn_cmd_threshold is not None and float(flat_turn_scale) > 0.0:
        on_slope_or_crossfall = _terrain_type_mask(env, SLOPE_TERRAINS + CROSSFALL_TERRAINS)
        flat_turn_active = on_smooth & (~on_slope_or_crossfall) & turning & (~active)
        ft_score = float(flat_turn_scale) * (
            allowed_swing * _lift_shape(contra_dz, float(flat_turn_target_clearance_m))
        ).sum(dim=1)
        result = torch.where(flat_turn_active, ft_score, result)
    return result


def rough_leg_overhang_penalty(env, sensor_cfg, command_name='base_velocity',
                               height_sensor_cfg=None, smooth_terrains=SMOOTH_ROLLING_TERRAINS,
                               local_flat_x=(-0.5, 0.55), local_flat_y=(-0.4, 0.4),
                               local_flat_max_ptp_m=0.03, min_cmd_speed=0.1,
                               max_air_s=0.28, flat_turn_cmd_threshold=None):
    """Penalize any wheel staying continuously airborne longer than ``max_air_s`` while stepping."""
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
                               local_flat_x=(-0.5, 0.55), local_flat_y=(-0.4, 0.4),
                               local_flat_max_ptp_m=0.03, min_cmd_speed=0.1,
                               min_air_s=0.10, max_air_s=0.28, rear_scale=2.0,
                               stutter_scale=0.60, flat_turn_cmd_threshold=None):
    """Reward clean swing strides on touchdown (100-280 ms, 2x rear) with anti-chatter stutter guard."""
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
                        contact_threshold_n=10.0, deadband_mps=0.85,
                        low_level_deadband_mps=None,
                        low_level_terrains=None,
                        low_level_max_level=None,
                        airborne_deadband_mps=0.15,
                        grounded_scale=1.0, airborne_scale=1.0,
                        reverse_scale=5.0, reverse_deadband_mps=0.02,
                        reverse_cmd_threshold=0.15, reverse_yaw_scale=0.0,
                        hill_hold_terrains=None, hill_hold_cmd_max=0.05,
                        hill_hold_deadband_mps=0.02, hill_hold_scale=0.0,
                        hill_hold_l1_scale=0.0,
                        max_per_wheel=2.0):
    """Directional wheel speed, anti-backroll brake on steps, plus zero-cmd hill-hold wheel lock on stairs/slopes."""
    data = env.scene[wheel_joint_cfg.name].data
    w_vel = tensor(data.joint_vel)[:, wheel_joint_cfg.joint_ids]
    if w_vel.ndim != 2 or w_vel.shape[1] != 4:
        raise ValueError(f'Expected 4 wheel joints in [FR, FL, RR, RL] order, got {tuple(w_vel.shape)}')
    w_sign = w_vel.new_tensor([1.0, -1.0, 1.0, -1.0])
    v_rim = w_vel * w_sign * float(wheel_radius_m)
    v_rim_abs = v_rim.abs()
    air_db = float(deadband_mps) if airborne_deadband_mps is None else float(airborne_deadband_mps)
    eff_db: float | torch.Tensor = float(deadband_mps)
    if low_level_deadband_mps is not None and low_level_terrains:
        on_low = _level_gated_terrain_mask(env, low_level_terrains, low_level_max_level, w_vel.device)
        eff_db = torch.where(
            on_low[:, None],
            torch.full_like(v_rim_abs, float(low_level_deadband_mps)),
            torch.full_like(v_rim_abs, float(deadband_mps)),
        )
    gnd_err_sq = (v_rim_abs - eff_db).clamp_min(0.0).square()
    air_err_sq = (v_rim_abs - air_db).clamp_min(0.0).square()
    gnd_cost = float(grounded_scale) * gnd_err_sq
    cmd = None
    need_hill_hold = (float(hill_hold_scale) > 0.0 or float(hill_hold_l1_scale) > 0.0) and hill_hold_terrains is not None
    if float(reverse_scale) > 0.0 or need_hill_hold:
        cmd = env.command_manager.get_command(command_name)
    if float(reverse_scale) > 0.0:
        cmd_vx = cmd[:, 0:1]
        thresh = float(reverse_cmd_threshold) + float(reverse_yaw_scale) * cmd[:, 2:3].abs()
        fwd = cmd_vx > thresh
        bwd = cmd_vx < -thresh
        rev_err = torch.where(
            fwd,
            (-v_rim - float(reverse_deadband_mps)).clamp_min(0.0),
            torch.where(bwd, (v_rim - float(reverse_deadband_mps)).clamp_min(0.0), 0.0),
        )
        gnd_cost = gnd_cost + float(reverse_scale) * rev_err.square()
    c = _wheel_contact_mask(env, sensor_cfg, contact_threshold_n)
    per_wheel = torch.where(c > 0.5, gnd_cost, float(airborne_scale) * air_err_sq)
    step_cost = per_wheel.clamp(max=float(max_per_wheel)).sum(dim=1)
    on_steps = _terrain_type_mask(env, stair_terrains) & (
        ~_local_flat_mask_cfg(env, height_sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m)
    )
    out = torch.where(on_steps, step_cost, 0.0)
    if need_hill_hold:
        is_hold = torch.linalg.vector_norm(cmd, dim=1) < float(hill_hold_cmd_max)
        on_hold = _terrain_type_mask(env, hill_hold_terrains) & is_hold
        hold_err = (v_rim_abs - float(hill_hold_deadband_mps)).clamp_min(0.0)
        hold_gnd = float(hill_hold_scale) * hold_err.square() + float(hill_hold_l1_scale) * hold_err
        hold_pw = torch.where(c > 0.5, hold_gnd, float(airborne_scale) * air_err_sq)
        hold_cost = hold_pw.clamp(max=float(max_per_wheel)).sum(dim=1)
        out = torch.where(on_hold, hold_cost, out)
    return out


def stair_drop_edge_penalty(env, wheel_cfg, sensor_cfg, command_name='base_velocity',
                            stair_terrains=('pyramid_stairs', 'pyramid_stairs_inv'),
                            contact_threshold_n=10.0, min_cmd_speed=0.1):
    """Penalize grounded wheels placed within 5.5 cm of a >8 cm stair drop-off cliff edge."""
    wheel_xy_w = tensor(env.scene[wheel_cfg.name].data.body_pos_w)[:, wheel_cfg.body_ids, :2]
    has_any_exact, valid_exact, _, on_drop_edge = _sample_exact_stair_grid(env, wheel_xy_w)
    if not has_any_exact:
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
                            min_contact_s=0.08):
    """Penalize brief step-edge touches (< ``min_contact_s``) that immediately slip back into air."""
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
                                 local_flat_x=(-0.5, 0.55), local_flat_y=(-0.4, 0.4),
                                 local_flat_max_ptp_m=0.03, force_ratio=1.8,
                                 min_xy_force=45.0, min_cmd_speed=0.1,
                                 turn_cmd_threshold=0.25, ortho_terrains=(),
                                 ortho_min_xy_force=60.0, ortho_force_scale_n=100.0,
                                 ortho_max_force_bonus=1.0, ortho_grace_steps=3,
                                 wheel_joint_cfg=None, wall_scrub_scale=1.5,
                                 reverse_scrub_scale=1.0, wheel_radius_m=0.10):
    """Penalize sustained vertical-riser squeezing (with 60 ms blind tactile grace) and wall scrubbing."""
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
    on_smooth = _terrain_type_mask(env, smooth_terrains) | _local_flat_mask_cfg(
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
                        # episode_length_buf is incremented to 1 before rewards execute on the first step
                        buf = torch.where((ep_t <= 1)[:, None], torch.zeros_like(buf), buf)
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
        if wheel_joint_cfg is not None and (float(wall_scrub_scale) > 1.0 or float(reverse_scrub_scale) > 1.0):
            w_vel = tensor(env.scene[wheel_joint_cfg.name].data.joint_vel)[:, wheel_joint_cfg.joint_ids]
            w_sign = w_vel.new_tensor([1.0, -1.0, 1.0, -1.0])
            v_rim = w_vel * w_sign * float(wheel_radius_m)
            cmd_vx = cmd[:, 0:1]
            if float(wall_scrub_scale) > 1.0:
                scrubbing = hit_pen & (
                    ((cmd_vx > 0.1) & (v_rim > 0.05)) | ((cmd_vx < -0.1) & (v_rim < -0.05))
                )
                per_wheel = torch.where(scrubbing, float(wall_scrub_scale) * per_wheel, per_wheel)
            if float(reverse_scrub_scale) > 1.0:
                back_spin = hit_pen & (
                    ((cmd_vx > 0.1) & (v_rim < -0.05)) | ((cmd_vx < -0.1) & (v_rim > 0.05))
                )
                per_wheel = torch.where(back_spin, float(reverse_scrub_scale) * per_wheel, per_wheel)
        ortho_stumble = per_wheel.sum(dim=1)
        non_ortho_cost = torch.where((~on_smooth) & (~on_ortho), ratio_stumble, 0.0)
        ortho_cost = torch.where(on_ortho, ortho_stumble, 0.0)
        return torch.where(moving, ortho_cost + non_ortho_cost, 0.0)
    return torch.where((~on_smooth) & moving, ratio_stumble, 0.0)


def wheel_slip_and_overspin_l2(env, wheel_joint_cfg, wheel_body_cfg, sensor_cfg,
                               command_name='base_velocity', wheel_radius_m=0.10,
                               contact_threshold_n=10.0, gnd_slip_deadband=0.15,
                               gnd_yaw_deadband_scale=0.55,
                               gnd_lat_deadband=0.08, gnd_lat_scale=0.0,
                               gnd_lat_maneuver_deadband=None,
                               gnd_lat_maneuver_cmd_threshold=0.15,
                               gnd_lat_smooth_terrains=None,
                               height_sensor_cfg=None,
                               local_flat_x=(-0.5, 0.55), local_flat_y=(-0.4, 0.4),
                               local_flat_max_ptp_m=0.03,
                               air_margin=0.35, yaw_margin_scale=0.35,
                               reverse_scale=2.5, reverse_cmd_threshold=0.2,
                               reverse_yaw_scale=1.0,
                               reverse_deadband=0.05, max_per_wheel=25.0):
    """Penalize grounded wheel longitudinal/lateral scrub, reverse-roll, and airborne overspin (100% mirror invariant)."""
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
    v_foot_b = quat_apply_inverse(quat_flat, v_foot_w.reshape(-1, 3)).reshape(n, 4, 3)
    v_foot_b_x = v_foot_b[..., 0]

    cmd = env.command_manager.get_command(command_name)
    c = _wheel_contact_mask(env, sensor_cfg, contact_threshold_n)
    gnd_db = float(gnd_slip_deadband) + float(gnd_yaw_deadband_scale) * cmd[:, 2:3].abs()
    gnd_err = ((v_rim - v_foot_b_x).abs() - gnd_db).clamp_min(0.0)
    gnd_cost = c * gnd_err.square()
    if float(gnd_lat_scale) > 0.0:
        eff_lat_db = v_foot_b.new_full((n, 1), float(gnd_lat_deadband))
        if gnd_lat_maneuver_deadband is not None:
            maneuvering = torch.hypot(cmd[:, 1], cmd[:, 2]) >= float(gnd_lat_maneuver_cmd_threshold)
            man_db = max(float(gnd_lat_deadband), float(gnd_lat_maneuver_deadband))
            eff_lat_db = torch.where(maneuvering[:, None], v_foot_b.new_full((n, 1), man_db), eff_lat_db)
        gnd_lat_err = (v_foot_b[..., 1].abs() - eff_lat_db).clamp_min(0.0)
        lat_cost = float(gnd_lat_scale) * c * gnd_lat_err.square()
        if gnd_lat_smooth_terrains is not None:
            on_smooth = _terrain_type_mask(env, gnd_lat_smooth_terrains) | _local_flat_mask_cfg(
                env, height_sensor_cfg, local_flat_x, local_flat_y, local_flat_max_ptp_m
            )
            lat_cost = torch.where(on_smooth[:, None], lat_cost, 0.0)
        gnd_cost = gnd_cost + lat_cost

    if float(reverse_scale) > 0.0:
        cmd_vx = cmd[:, 0:1]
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


def stairs_down_soft_descent(
    env,
    sensor_cfg,
    force_threshold: float = 10.0,
    impact_threshold_n: float = STAIRS_DOWN_IMPACT_THRESHOLD_N,
    impact_scale_n: float = STAIRS_DOWN_IMPACT_SCALE_N,
    impact_l1_scale: float = 0.0,
    max_vz_mps: float = STAIRS_DOWN_MAX_VZ_MPS,
    max_penalty: float = STAIRS_DOWN_SOFT_DESCENT_MAX_PENALTY,
) -> torch.Tensor:
    """Eliminate stiff hard-slam bouncing on stairs_down without restricting compliant stepping."""
    sensor_data = env.scene.sensors[sensor_cfg.name].data
    raw_forces = getattr(sensor_data, "net_normal_forces_w", None)
    if raw_forces is None:
        raw_forces = sensor_data.net_forces_w
    forces = tensor(raw_forces)[:, sensor_cfg.body_ids, :].norm(dim=-1)
    airborne_cnt = (forces < float(force_threshold)).float().sum(dim=1)
    full_air_cost = (airborne_cnt - 2.0).clamp_min(0.0).square()

    raw_hist = getattr(sensor_data, "net_normal_forces_w_history", None)
    if raw_hist is not None:
        peak_f = tensor(raw_hist)[:, :, sensor_cfg.body_ids, :].norm(dim=-1).amax(dim=1)
    else:
        peak_f = forces
    imp_ex = (peak_f - float(impact_threshold_n)).clamp_min(0.0) / max(float(impact_scale_n), 1.0e-6)
    impact_per_wheel = imp_ex.square()
    if float(impact_l1_scale) > 0.0:
        impact_per_wheel = impact_per_wheel + float(impact_l1_scale) * imp_ex
    impact_cost = impact_per_wheel.sum(dim=1)

    data = env.scene["robot"].data
    vz_b = tensor(data.root_lin_vel_b)[:, 2]
    max_vz = float(max_vz_mps)
    down_excess = (-vz_b - max_vz).clamp_min(0.0)
    up_excess = (vz_b - 0.4 * max_vz).clamp_min(0.0)
    vz_cost = down_excess.square() + up_excess.square()
    wy_cost = 0.25 * tensor(data.root_ang_vel_b)[:, 1].square()

    total = (full_air_cost + impact_cost + vz_cost + wy_cost).clamp(max=float(max_penalty))
    if getattr(data, "projected_gravity_b", None) is not None:
        total = total * (-tensor(data.projected_gravity_b)[:, 2]).clamp(0.0, 0.7) / 0.7
    on_sd = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
    return torch.where(on_sd, total, 0.0)


class StairStraightCourse(ManagerTermBase):
    """Velocity-independent straight-course heading + cross-track lateral drift hold (100% mirror invariant)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.ref_yaw = torch.zeros(env.num_envs, device=env.device)
        self.ref_pos_xy = torch.zeros(env.num_envs, 2, device=env.device)
        self.prev_vx_sign = torch.zeros(env.num_envs, device=env.device)
        self.active_prev = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    def reset(self, env_ids=None):
        ids = env_indices(env_ids, self.ref_yaw.shape[0], self.ref_yaw.device)
        self.active_prev[ids] = False
        if hasattr(self, "prev_vx_sign"):
            self.prev_vx_sign[ids] = 0.0

    def __call__(
        self,
        env,
        command_name: str = "base_velocity",
        terrains: tuple[str, ...] = ("pyramid_stairs_inv", "pyramid_stairs", "single_curb_step"),
        min_vx_mps: float = 0.20,
        max_vy_mps: float = 0.05,
        max_wz_rad_s: float = 0.05,
        yaw_deadband_rad: float = STAIR_STRAIGHT_YAW_DEADBAND_RAD,
        yaw_l2_scale: float = 2.5,
        yaw_l1_scale: float = 0.0,
        vy_l2_scale: float = 0.5,
        wz_l2_scale: float = 0.25,
        firm_terrains: tuple[str, ...] = (),
        firm_level_gated_terrains: tuple[str, ...] = (),
        firm_max_level: int | None = None,
        firm_yaw_deadband_rad: float | None = None,
        firm_yaw_l1_scale: float | None = None,
        firm_vy_l2_scale: float | None = None,
        firm_wz_l2_scale: float | None = None,
        lat_deadband_m: float = 0.0,
        lat_l2_scale: float = 0.0,
        lat_l1_scale: float = 0.0,
        max_penalty: float = STAIR_STRAIGHT_MAX_PENALTY,
    ) -> torch.Tensor:
        cmd = env.command_manager.get_command(command_name)
        on_course = _terrain_type_mask(env, terrains)
        straight_cmd = (
            on_course
            & (cmd[:, 0].abs() > float(min_vx_mps))
            & (cmd[:, 1].abs() < float(max_vy_mps))
            & (cmd[:, 2].abs() < float(max_wz_rad_s))
        )
        data = env.scene["robot"].data
        _, _, yaw = euler_xyz_from_quat(tensor(data.root_quat_w))

        vx_sign = torch.sign(cmd[:, 0])
        if not hasattr(self, "prev_vx_sign") or self.prev_vx_sign.shape != yaw.shape:
            self.prev_vx_sign = torch.zeros_like(yaw)
        entered = straight_cmd & (~self.active_prev)
        entered = entered | (straight_cmd & self.active_prev & ((vx_sign * self.prev_vx_sign) < 0.0))
        ep_len = getattr(env, "episode_length_buf", None)
        if ep_len is not None:
            entered = entered | (straight_cmd & (ep_len <= 1))
        self.ref_yaw = torch.where(entered, yaw, self.ref_yaw)
        self.prev_vx_sign = torch.where(straight_cmd, vx_sign, torch.zeros_like(vx_sign))
        self.active_prev = straight_cmd

        dyaw = wrap_to_pi(yaw - self.ref_yaw)
        vy = tensor(data.root_lin_vel_b)[:, 1] if getattr(data, "root_lin_vel_b", None) is not None else torch.zeros_like(yaw)
        wz = tensor(data.root_ang_vel_b)[:, 2]

        has_firm_override = (
            firm_yaw_deadband_rad is not None
            or firm_yaw_l1_scale is not None
            or firm_vy_l2_scale is not None
            or firm_wz_l2_scale is not None
        )
        on_firm = None
        if (firm_terrains or firm_level_gated_terrains) and has_firm_override:
            on_firm = (
                _terrain_type_mask(env, firm_terrains)
                if firm_terrains
                else torch.zeros(yaw.shape, dtype=torch.bool, device=yaw.device)
            )
            if firm_level_gated_terrains:
                on_gated = _terrain_type_mask(env, firm_level_gated_terrains)
                if firm_max_level is not None:
                    terrain = getattr(env.scene, "terrain", None)
                    t_levels = getattr(terrain, "terrain_levels", None) if terrain is not None else None
                    if t_levels is not None:
                        lv = tensor(t_levels).to(device=yaw.device, dtype=torch.long)
                        on_gated = on_gated & (lv <= int(firm_max_level))
                on_firm = on_firm | on_gated

        eff_yaw_db: float | torch.Tensor = float(yaw_deadband_rad)
        eff_yaw_l1: float | torch.Tensor = float(yaw_l1_scale)
        vy_scale: float | torch.Tensor = float(vy_l2_scale)
        wz_scale: float | torch.Tensor = float(wz_l2_scale)
        if on_firm is not None:
            if firm_yaw_deadband_rad is not None:
                eff_yaw_db = torch.where(
                    on_firm,
                    torch.full_like(yaw, float(firm_yaw_deadband_rad)),
                    torch.full_like(yaw, float(yaw_deadband_rad)),
                )
            if firm_yaw_l1_scale is not None:
                eff_yaw_l1 = torch.where(
                    on_firm,
                    torch.full_like(yaw, float(firm_yaw_l1_scale)),
                    torch.full_like(yaw, float(yaw_l1_scale)),
                )
            if firm_vy_l2_scale is not None:
                vy_scale = torch.where(
                    on_firm,
                    torch.full_like(vy, float(firm_vy_l2_scale)),
                    torch.full_like(vy, float(vy_l2_scale)),
                )
            if firm_wz_l2_scale is not None:
                wz_scale = torch.where(
                    on_firm,
                    torch.full_like(wz, float(firm_wz_l2_scale)),
                    torch.full_like(wz, float(wz_l2_scale)),
                )

        yaw_excess = (dyaw.abs() - eff_yaw_db).clamp_min(0.0)

        lat_cost = torch.zeros_like(yaw)
        if (float(lat_l2_scale) > 0.0 or float(lat_l1_scale) > 0.0) and getattr(data, "root_pos_w", None) is not None:
            pos_xy = tensor(data.root_pos_w)[:, :2]
            if not hasattr(self, "ref_pos_xy") or self.ref_pos_xy.shape != pos_xy.shape:
                self.ref_pos_xy = pos_xy.clone()
            self.ref_pos_xy = torch.where(entered.unsqueeze(1), pos_xy, self.ref_pos_xy)
            dxy = pos_xy - self.ref_pos_xy
            lat_disp = -dxy[:, 0] * torch.sin(self.ref_yaw) + dxy[:, 1] * torch.cos(self.ref_yaw)
            lat_excess = (lat_disp.abs() - float(lat_deadband_m)).clamp_min(0.0)
            lat_cost = float(lat_l2_scale) * lat_excess.square() + float(lat_l1_scale) * lat_excess

        cost = (
            float(yaw_l2_scale) * yaw_excess.square()
            + eff_yaw_l1 * yaw_excess
            + vy_scale * vy.square()
            + wz_scale * wz.square()
            + lat_cost
        ).clamp(max=float(max_penalty))
        if getattr(data, "projected_gravity_b", None) is not None:
            cost = cost * (-tensor(data.projected_gravity_b)[:, 2]).clamp(0.0, 0.7) / 0.7
        return torch.where(straight_cmd, cost, 0.0)
