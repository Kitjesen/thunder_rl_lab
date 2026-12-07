"""Context-gated wheel-leg all-terrain + parkour rewards for Thunder V5 Vision."""
from __future__ import annotations

import math
import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from go2_rl_lab.tasks.mixed.mdp import rewards as go2_rewards
from go2_rl_lab.utils.terrains import get_terrain_masks

from thunder_lab3.assets.contract import POSE_CONTACT_HEIGHT
from thunder_lab3.tasks.thunder.config import (
    FRESH_HEIGHT_TOLERANCE,
    FRESH_TARGET_HEIGHT,
    UNDESIRED_CONTACT_FORCE_SCALE_N,
    UNDESIRED_CONTACT_MAX_FORCE_PENALTY,
    UNDESIRED_CONTACT_MAX_TOTAL,
    UNDESIRED_CONTACT_SMOOTH_SCALE,
    UNDESIRED_CONTACT_SMOOTH_THRESHOLD_N,
    UNDESIRED_CONTACT_THRESHOLD_N,
)
from thunder_lab3.tasks.thunder.mdp import terms as thunder_mdp
from thunder_lab3.tasks.thunder.mdp.privileged import tensor

from ..config import (
    POLICY_MAP_L,
    POLICY_MAP_RES_M,
    POLICY_MAP_W,
    VISION_BOX_DROP_ZONE_M,
    VISION_CALF_MAX_RAD_GENERAL,
    VISION_CALF_MAX_RAD_PARKOUR,
    VISION_CLIMB_AIRBORNE_FLIGHT_BASE,
    VISION_CLIMB_AIRBORNE_SINGLE_WHEEL,
    VISION_CLIMB_BILATERAL_SYNC_DEADBAND_RAD,
    VISION_CLIMB_BILATERAL_SYNC_REAR_SCALE,
    VISION_CLIMB_CONTACT_THRESHOLD_N,
    VISION_CLIMB_FRONT_OVERSHOOT_L1_SCALE,
    VISION_CLIMB_FRONT_OVERSHOOT_MARGIN_M,
    VISION_CLIMB_MIN_DECK_Z_M,
    VISION_CLIMB_NOSE_TIP_X_M,
    VISION_CLIMB_PROGRESS_REF_M,
    VISION_CLIMB_SUMMIT_AIRBORNE_DECAY_S,
    VISION_CLIMB_SUMMIT_AIRBORNE_GRACE_S,
    VISION_CLIMB_SUMMIT_AIRBORNE_MIN_SCALE,
    VISION_CLIMB_SUMMIT_HEIGHT_BONUS_SLOPE,
    VISION_CLIMB_WHEEL_HEIGHT_SYNC_DEADBAND_M,
    VISION_CLIMB_WHEEL_HEIGHT_SYNC_REAR_SCALE,
    VISION_CLIMB_WHEEL_LEAD_MARGIN_M,
    VISION_CLIMB_WHEEL_LEAD_SCALE,
    VISION_DESCENT_KNEE_LOCK_DEADBAND_RAD,
    VISION_FRONT_KNEE_INVERSION_SCALE,
    VISION_FRONT_KNEE_MAX_SWEEP_RAD,
    VISION_GAP_NEAR_CHASM_DROP_M,
    VISION_STAIRS_KNEE_LOCK_DEADBAND_RAD,
    VISION_STAIRS_VERTICAL_SUPPORT_N,
    VISION_VOID_CLEARANCE_GAP_M,
    VISION_VOID_CLEARANCE_STONES_M,
    VISION_VOID_DROP_THRESHOLD_M,
    VISION_WHEEL_RADIUS_M,
    _linear_height_ramp,
    compute_calf_overextension_penalty,
    compute_chasm_wheel_wall_penalty,
    compute_climb_airborne_misbehavior,
    compute_climb_bilateral_leg_sync_l2,
    compute_climb_bridging_kick_penalty,
    compute_climb_convex_height_progress,
    compute_climb_front_wheel_lead_l2,
    compute_climb_front_wheel_overshoot_l2,
    compute_climb_rear_leg_trailing_l2,
    compute_climb_vertical_vel_excess_l2,
    compute_climb_wheel_height_sync_l2,
    compute_descent_knee_lock_l2,
    compute_front_knee_inversion_l2,
    compute_gap_leap_and_bridge,
    compute_grounded_climb_rewards,
    compute_obstacle_alternating_gait_reward,
    compute_stairs_sync_hop_penalty,
)

SMOOTH_ROLLING_VISION_TERRAINS = ("flat", "rough_slope")
CLIMB_VISION_TERRAINS = ("high_platform", "box_up_down", "consecutive_walls")
PIT_VISION_TERRAINS = ("gap", "stepping_stones", "pallets", "balance_beam")
STAIR_VISION_TERRAINS = ("stairs_up", "stairs_down", "single_curb_step")
PARKOUR_VISION_TERRAINS = (
    "high_platform",
    "box_up_down",
    "consecutive_walls",
    "climb_down",
    "gap",
    "stepping_stones",
    "pallets",
    "balance_beam",
)
# Alternating stepping terrains only (exclude vertical climbs, drop-downs, gap leaps, and balance_beam)
OBSTACLE_STEP_VISION_TERRAINS = (
    "stairs_up",
    "stairs_down",
    "single_curb_step",
    "discrete_boxes",
    "stepping_stones",
    "pallets",
)


def _mask_union(env, names: tuple[str, ...]) -> torch.Tensor:
    masks = get_terrain_masks(env)
    out = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    for name in names:
        if name in masks:
            out |= masks[name]
    return out


def compute_scan_ray_masks(
    starts_xy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``(under_body, belly_core, forward_wall, forward_drop)`` masks from RayCaster ``ray_starts[:, :2]``.

    Note: Isaac Lab ``RayCaster.ray_starts`` ALREADY incorporates ``sensor.cfg.offset.pos`` in base-yaw frame
    (e.g. ``x in [-0.80, +2.00]``, ``y in [-0.64, +0.64]``). Never add ``offset.pos`` a second time.
    """
    xs = starts_xy[:, 0]
    ys = starts_xy[:, 1]
    eps = 1.0e-4
    under_body = (xs >= -0.36 - eps) & (xs <= 0.36 + eps) & (ys.abs() <= 0.28 + eps)
    belly_core = (xs.abs() <= 0.24 + eps) & (ys.abs() <= 0.20 + eps)
    forward_wall = (xs >= -0.32 - eps) & (xs <= 1.04 + eps) & (ys.abs() <= 0.40 + eps)
    # Extend backward to -0.75 m so is_near_chasm stays True until BOTH trailing rear wheels clear the chasm
    forward_drop = (xs >= -0.75 - eps) & (xs <= 1.12 + eps) & (ys.abs() <= 0.40 + eps)
    for name, m in (
        ("under_body", under_body),
        ("belly_core", belly_core),
        ("forward_wall", forward_wall),
        ("forward_drop", forward_drop),
    ):
        if not bool(m.any()):
            raise RuntimeError(f"Vision height_scanner ray mask {name!r} matched 0 rays")
    return under_body, belly_core, forward_wall, forward_drop


def _scan_body_and_forward_terrain(
    env,
    sensor_name: str = "height_scanner",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached per-step probes ``(local_z_max, belly_median_z, fwd_max_rise, fwd_min_drop, belly_normal_cos)``."""
    step = int(getattr(env, "common_step_counter", -1))
    cache = getattr(env, "_thunder_vision_scan_step_cache", None)
    if cache is not None and cache[0] == step:
        return cache[1]

    sensor = env.scene.sensors[sensor_name]
    hits_w = tensor(sensor.data.ray_hits_w)
    hits_z = hits_w[..., 2]
    valid_z = torch.nan_to_num(hits_z, nan=-2.0, posinf=-2.0, neginf=-2.0)

    masks = getattr(env, "_thunder_vision_scan_ray_masks", None)
    if masks is None:
        starts = tensor(sensor.ray_starts)
        if starts.ndim == 3:
            starts = starts[0]
        masks = compute_scan_ray_masks(starts[:, :2])
        env._thunder_vision_scan_ray_masks = masks
        xs, ys = starts[:, 0], starts[:, 1]
        eps = 1.0e-4
        # Tight v0.4.2-matched early-trigger climb window [-0.40, +0.72] m (20 cm ahead of +0.52 m front bumper)
        env._thunder_vision_climb_near_mask = (xs >= -0.40 - eps) & (xs <= 0.72 + eps) & (ys.abs() <= 0.40 + eps)

    under_body, belly_core, forward_wall, forward_drop = masks
    climb_near = env._thunder_vision_climb_near_mask
    local_z_max = valid_z[:, under_body].max(dim=1).values
    belly_median_z = valid_z[:, belly_core].median(dim=1).values
    fwd_max_rise = valid_z[:, forward_wall].max(dim=1).values - belly_median_z
    fwd_min_drop = local_z_max - valid_z[:, forward_drop].min(dim=1).values
    near_z = valid_z[:, climb_near]
    env._thunder_vision_climb_near_span = (near_z.max(dim=1).values - near_z.min(dim=1).values).clamp_min(0.0)
    belly_normal_cos = thunder_mdp._surface_normal_cos(hits_w[:, belly_core, :], math.cos(math.radians(45.0)))
    res = (local_z_max, belly_median_z, fwd_max_rise, fwd_min_drop, belly_normal_cos)
    env._thunder_vision_scan_step_cache = (step, res)
    return res


def _wheel_ground_z_from_scanner(
    env,
    wheel_pos_w: torch.Tensor,
    sensor_name: str = "height_scanner",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample exact terrain Z directly beneath each of the 4 wheels from the yaw-aligned 36x17 height_scanner."""
    step = int(getattr(env, "common_step_counter", -1))
    cache = getattr(env, "_thunder_vision_wheel_ground_cache", None)
    if cache is not None and cache[0] == step:
        return cache[1]

    sensor = env.scene.sensors[sensor_name]
    meta = getattr(env, "_thunder_vision_wheel_grid_meta", None)
    if meta is None:
        starts = tensor(sensor.ray_starts)
        if starts.ndim == 3:
            starts = starts[0]
        xy = starts[:, :2]
        qx = torch.round(xy[:, 0] / (0.5 * POLICY_MAP_RES_M)).long()
        qy = torch.round(xy[:, 1] / (0.5 * POLICY_MAP_RES_M)).long()
        order = torch.argsort(qx * 100000 + qy)
        ordered_xy = xy[order].view(POLICY_MAP_L, POLICY_MAP_W, 2)
        x_min = float(ordered_xy[0, 0, 0].item())
        y_min = float(ordered_xy[0, 0, 1].item())
        meta = (order, x_min, y_min, float(POLICY_MAP_RES_M))
        env._thunder_vision_wheel_grid_meta = meta
    order, x_min, y_min, res = meta

    robot = env.scene["robot"]
    root_xy = tensor(robot.data.root_pos_w)[:, :2].unsqueeze(1)
    yaw = tensor(robot.data.heading_w).unsqueeze(1)
    dx = wheel_pos_w[..., 0] - root_xy[..., 0]
    dy = wheel_pos_w[..., 1] - root_xy[..., 1]
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    wx_b = dx * cy + dy * sy
    wy_b = -dx * sy + dy * cy

    ix_f = torch.round((wx_b - x_min) / res).long()
    iy_f = torch.round((wy_b - y_min) / res).long()
    in_grid = (ix_f >= 0) & (ix_f < POLICY_MAP_L) & (iy_f >= 0) & (iy_f < POLICY_MAP_W)
    ix = ix_f.clamp(0, POLICY_MAP_L - 1)
    iy = iy_f.clamp(0, POLICY_MAP_W - 1)

    hits_z = torch.nan_to_num(tensor(sensor.data.ray_hits_w)[..., 2], nan=-2.0, posinf=-2.0, neginf=-2.0)
    grid_z = hits_z.index_select(1, order).view(env.num_envs, POLICY_MAP_L, POLICY_MAP_W)
    env_idx = torch.arange(env.num_envs, device=env.device).unsqueeze(1).expand_as(ix)
    ground_z = grid_z[env_idx, ix, iy]
    res_pair = (ground_z, in_grid)
    env._thunder_vision_wheel_ground_cache = (step, res_pair)
    return res_pair


def _tile_climb_heights(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(wall_h, active_step_h, active_wall_top_h)`` per env (handles 2-tier ``consecutive_walls``)."""
    terrain = env.scene.terrain
    tile_heights = getattr(terrain, "tile_wall_heights", None)
    if tile_heights is not None:
        wall_h = tile_heights[terrain.terrain_levels, terrain.terrain_types]
    else:
        wall_h = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    is_consec = _mask_union(env, ("consecutive_walls",))
    _, belly_median_z, _, _, _ = _scan_body_and_forward_terrain(env)
    origin_z = env.scene.env_origins[:, 2]
    active_step_h = torch.where(is_consec, 0.5 * wall_h, wall_h)
    active_wall_top_h = torch.where(
        is_consec & (belly_median_z < (origin_z + 0.35 * wall_h)),
        0.5 * wall_h,
        wall_h,
    )
    return wall_h, active_step_h, active_wall_top_h


def is_active_climb_zone(env) -> torch.Tensor:
    """True on ``high_platform`` / ``box_up_down`` / ``consecutive_walls`` near or ascending a wall before summit."""
    on_climb = _mask_union(env, CLIMB_VISION_TERRAINS)
    if not bool(on_climb.any()):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    tracker = getattr(env, "_thunder_vision_climb_tracker", None)
    summit = tracker.summit_reached if tracker is not None else torch.zeros_like(on_climb)
    _, belly_median_z, _, _, _ = _scan_body_and_forward_terrain(env)
    climb_span = getattr(env, "_thunder_vision_climb_near_span", torch.zeros_like(belly_median_z))
    origin_z = env.scene.env_origins[:, 2]
    root_z = tensor(env.scene["robot"].data.root_pos_w)[:, 2]
    dz = root_z - (origin_z + float(POSE_CONTACT_HEIGHT))
    near_wall = (climb_span >= 0.08) | (dz >= 0.08) | ((belly_median_z - origin_z) > float(VISION_CLIMB_MIN_DECK_Z_M))
    return on_climb & (~summit) & near_wall


def is_drop_zone(env) -> torch.Tensor:
    """True on ``box_up_down`` (after summit) or ``climb_down`` when approaching a drop ledge."""
    on_box = _mask_union(env, ("box_up_down",))
    on_down = _mask_union(env, ("climb_down",))
    if not bool((on_box | on_down).any()):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    tracker = getattr(env, "_thunder_vision_climb_tracker", None)
    summit = tracker.summit_reached if tracker is not None else torch.zeros_like(on_box)
    _, _, _, fwd_drop, _ = _scan_body_and_forward_terrain(env)
    return ((on_box & summit) | on_down) & (fwd_drop > float(VISION_BOX_DROP_ZONE_M))


def is_near_chasm(env) -> torch.Tensor:
    """True on ``gap`` / ``pallets`` / ``stepping_stones`` when approaching or crossing a chasm drop (>25 cm)."""
    on_chasm = _mask_union(env, ("gap", "pallets", "stepping_stones"))
    if not bool(on_chasm.any()):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    _, _, _, fwd_drop, _ = _scan_body_and_forward_terrain(env)
    return on_chasm & (fwd_drop > float(VISION_GAP_NEAR_CHASM_DROP_M))


def _unobstructed_parkour_mask(env) -> torch.Tensor:
    """Envs actively climbing a vertical wall, leaping a chasm, or dropping off a box."""
    return is_active_climb_zone(env) | is_near_chasm(env) | is_drop_zone(env)


class _SharedClimbTracker:
    """Single per-env climb progress / summit state shared across climb reward terms and curriculum."""

    def __init__(self, num_envs: int, device) -> None:
        self.max_achieved_z = torch.zeros(num_envs, device=device, dtype=torch.float32)
        self.summit_reached = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.climb_airborne_s = torch.zeros(num_envs, device=device, dtype=torch.float32)
        self.last_step = -1
        self.cached_progress = torch.zeros(num_envs, device=device, dtype=torch.float32)
        self.cached_summit = torch.zeros(num_envs, device=device, dtype=torch.float32)
        self.cached_clean = torch.zeros(num_envs, device=device, dtype=torch.float32)

    def reset(self, env_ids=None) -> None:
        idx = slice(None) if env_ids is None else env_ids
        self.max_achieved_z[idx] = 0.0
        self.summit_reached[idx] = False
        self.climb_airborne_s[idx] = 0.0

    def update(self, env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg) -> None:
        step = int(env.common_step_counter)
        if step == self.last_step:
            return
        robot = env.scene[asset_cfg.name]
        sensor = env.scene.sensors[sensor_cfg.name]

        root_z = tensor(robot.data.root_pos_w)[:, 2]
        origin_z = env.scene.env_origins[:, 2]
        wheel_z = tensor(robot.data.body_pos_w)[:, asset_cfg.body_ids, 2]
        # Use 4-substep (20 ms) peak contact history matching v0.4.2 so 5 ms substep bounce chatter never nukes summit bonus
        wf_hist = tensor(sensor.data.net_normal_forces_w_history)[:, :, sensor_cfg.body_ids, :]
        wheel_f = torch.linalg.norm(wf_hist, dim=-1).amax(dim=1)
        wheel_contact = wheel_f > float(VISION_CLIMB_CONTACT_THRESHOLD_N)
        n_grounded = wheel_contact.sum(dim=1)

        wall_h, _, _ = _tile_climb_heights(env)
        is_climb = _mask_union(env, CLIMB_VISION_TERRAINS)
        in_climb_zone = is_active_climb_zone(env)
        air_mask = in_climb_zone & (~self.summit_reached) & (env.episode_length_buf >= 5) & (n_grounded == 0)
        self.climb_airborne_s.add_(torch.where(air_mask, float(env.step_dt), 0.0))

        _, bonus_raw, clean, new_max, new_sum = compute_grounded_climb_rewards(
            root_z=root_z,
            origin_z=origin_z,
            wheel_z=wheel_z,
            wheel_contact=wheel_contact,
            wall_height=wall_h,
            is_climb_tile=is_climb,
            max_achieved_z=self.max_achieved_z,
            summit_reached=self.summit_reached,
        )
        # v0.4.2 height-scaled summit bonus with airborne discount: grounded bridging keeps 100%, jumping drops to 5%
        air_ex = (self.climb_airborne_s - float(VISION_CLIMB_SUMMIT_AIRBORNE_GRACE_S)).clamp_min(0.0)
        air_scale = torch.exp(
            -air_ex / max(float(VISION_CLIMB_SUMMIT_AIRBORNE_DECAY_S), 1.0e-6)
        ).clamp(min=float(VISION_CLIMB_SUMMIT_AIRBORNE_MIN_SCALE))
        height_scale = 1.0 + float(VISION_CLIMB_SUMMIT_HEIGHT_BONUS_SLOPE) * wall_h.clamp_min(0.0)
        bonus = bonus_raw * height_scale * air_scale

        # v0.4.2 per-step convex height progress (dense shaping that blocks low leaning & mid-air pogoing)
        dz = root_z - (origin_z + float(POSE_CONTACT_HEIGHT))
        upright = (-tensor(robot.data.projected_gravity_b)[:, 2]) > 0.0
        cmd_xy = env.command_manager.get_command("base_velocity")[:, :2]
        vel_xy = tensor(robot.data.root_lin_vel_b)[:, :2]
        vel_track = torch.exp(-((cmd_xy - vel_xy).square().sum(dim=1)) / 0.25)
        cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
        vel_gate = torch.where(cmd_speed > 0.10, vel_track, torch.ones_like(vel_track))
        on_box = _mask_union(env, ("box_up_down",))
        prog = compute_climb_convex_height_progress(
            dz=dz,
            wall_height=wall_h,
            is_climb=is_climb,
            upright=upright,
            has_ground_support=(n_grounded >= 2),
            on_summit=new_sum,
            exclude_summit_hold=on_box,
            vel_gate=vel_gate,
            ref_m=VISION_CLIMB_PROGRESS_REF_M,
        )

        self.max_achieved_z.copy_(new_max)
        self.summit_reached.copy_(new_sum)
        self.cached_progress = prog
        self.cached_summit = bonus
        self.cached_clean = clean
        self.last_step = step


class VisionClimbProgress(ManagerTermBase):
    """Stateful grounded climb progress + one-shot summit reward for high_platform & box_up_down."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        tracker = getattr(env, "_thunder_vision_climb_tracker", None)
        if tracker is None:
            tracker = _SharedClimbTracker(env.num_envs, env.device)
            env._thunder_vision_climb_tracker = tracker
            self._owns_reset = True
        else:
            self._owns_reset = False
        self._tracker = tracker

    def reset(self, env_ids=None) -> None:
        if self._owns_reset:
            self._tracker.reset(env_ids)

    def __call__(
        self,
        env,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        mode: str = "progress",
    ) -> torch.Tensor:
        self._tracker.update(env, sensor_cfg, asset_cfg)
        if mode == "progress":
            return self._tracker.cached_progress
        if mode == "summit":
            return self._tracker.cached_summit
        if mode == "on_summit_clean":
            # Exclude box_up_down so it never camps on top of the box instead of dropping down to the far deck
            on_box = _mask_union(env, ("box_up_down",))
            return torch.where(on_box, torch.zeros_like(self._tracker.cached_clean), self._tracker.cached_clean)
        raise ValueError(f"Unknown VisionClimbProgress mode: {mode!r}")


def vision_base_height_l2(
    env,
    target_height: float = FRESH_TARGET_HEIGHT,
    tolerance: float = FRESH_HEIGHT_TOLERANCE,
) -> torch.Tensor:
    """Surface-normal upright height on stairs/slopes/stones/flat; 0 during active wall climb, chasm leap, or drop."""
    root_z = tensor(env.scene["robot"].data.root_pos_w)[:, 2]
    local_z_max, belly_median_z, _, _, belly_cos = _scan_body_and_forward_terrain(env)
    # Match blind locomotion: measure true surface-normal clearance (root_z - belly_median_z) * cos(slope) on stairs/slopes
    use_normal = _mask_union(env, ("stairs_up", "stairs_down", "rough_slope"))
    ref_z = torch.where(use_normal, belly_median_z, local_z_max)
    rel_h = torch.where(use_normal, (root_z - ref_z) * belly_cos, root_z - ref_z)
    err = ((rel_h - float(target_height)).abs() - float(tolerance)).clamp_min(0.0).square()

    scale = torch.ones_like(err)
    scale = torch.where(_mask_union(env, ("stairs_up",)), torch.full_like(scale, 2.00), scale)
    scale = torch.where(_mask_union(env, ("stepping_stones", "pallets")), torch.full_like(scale, 0.80), scale)
    scale = torch.where(_mask_union(env, ("stairs_down", "rough_slope", "single_curb_step")), torch.full_like(scale, 0.70), scale)
    scale = torch.where(_mask_union(env, ("discrete_boxes", "balance_beam")), torch.full_like(scale, 0.60), scale)
    scale = torch.where(_unobstructed_parkour_mask(env), torch.zeros_like(scale), scale)
    return (err * scale).clamp(max=1.0)


def vision_track_lin_vel_xy_exp(
    env,
    command_name: str = "base_velocity",
    std: float = 0.50,
    gap_sprint_margin_mps: float = 1.00,
) -> torch.Tensor:
    """Velocity tracking matching standard exp kernel, with free forward takeoff sprint near gap chasms."""
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    vel_xy = tensor(env.scene["robot"].data.root_lin_vel_b)[:, :2]
    err_x = cmd_xy[:, 0] - vel_xy[:, 0]
    err_y = cmd_xy[:, 1] - vel_xy[:, 1]

    gap_sprint = _mask_union(env, ("gap",)) & is_near_chasm(env) & (cmd_xy[:, 0] > 0.30)
    # Allow voluntary forward sprint up to cmd_x + gap_sprint_margin_mps when leaping a wide chasm
    sprint_err_x = torch.where(
        vel_xy[:, 0] >= cmd_xy[:, 0],
        (vel_xy[:, 0] - (cmd_xy[:, 0] + float(gap_sprint_margin_mps))).clamp_min(0.0),
        err_x,
    )
    eff_err_x = torch.where(gap_sprint, sprint_err_x, err_x)
    err_sq = eff_err_x.square() + err_y.square()
    return torch.exp(-err_sq / (float(std) ** 2))


def vision_lin_vel_z_l2(env) -> torch.Tensor:
    """Suppress vertical bobbing on flat/summit & stairs_up bouncing, 0 on climb/chasm/stones."""
    vz_w = tensor(env.scene["robot"].data.root_lin_vel_w)[:, 2]
    pen = vz_w.square()

    sd_ex = (vz_w - 0.15).clamp_min(0.0) + (-0.95 - vz_w).clamp_min(0.0)
    pen = torch.where(_mask_union(env, ("stairs_down",)), 0.80 * sd_ex.square(), pen)

    # Restore stairs_up bounce damping: allow smooth ascent [-0.12, +0.85] m/s, penalize hopping slams/launches
    st_up_ex = (vz_w - 0.85).clamp_min(0.0)
    st_dn_ex = (-0.12 - vz_w).clamp_min(0.0)
    pen = torch.where(_mask_union(env, ("stairs_up",)), st_up_ex.square() + 2.0 * st_dn_ex.square(), pen)

    su_ex = (vz_w - 0.95).clamp_min(0.0) + (-0.45 - vz_w).clamp_min(0.0)
    pen = torch.where(_mask_union(env, ("rough_slope",)), 0.40 * su_ex.square(), pen)

    inc_ex = (vz_w.abs() - 0.45).clamp_min(0.0)
    on_inc = _mask_union(env, ("single_curb_step", "discrete_boxes", "balance_beam"))
    pen = torch.where(on_inc, 0.50 * inc_ex.square(), pen)

    exempt = _unobstructed_parkour_mask(env) | _mask_union(env, ("stepping_stones", "pallets"))
    return torch.where(exempt, torch.zeros_like(pen), pen).clamp(max=4.0)


def vision_undesired_contacts(
    env,
    sensor_cfg: SceneEntityCfg,
    threshold: float = UNDESIRED_CONTACT_THRESHOLD_N,
    smooth_threshold: float = UNDESIRED_CONTACT_SMOOTH_THRESHOLD_N,
    smooth_scale: float = UNDESIRED_CONTACT_SMOOTH_SCALE,
    ascent_threshold: float = 80.0,
    ascent_scale: float = 0.20,
    force_scale: float = UNDESIRED_CONTACT_FORCE_SCALE_N,
    max_force_penalty: float = UNDESIRED_CONTACT_MAX_FORCE_PENALTY,
    max_total_penalty: float = UNDESIRED_CONTACT_MAX_TOTAL,
) -> torch.Tensor:
    """Context-gated non-wheel contact cost: tight on flat/slopes, relaxed during active wall climb & box drop."""
    forces = tensor(env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w_history)
    peak = torch.linalg.norm(forces[:, :, sensor_cfg.body_ids], dim=-1).amax(dim=1)

    on_smooth = _mask_union(env, SMOOTH_ROLLING_VISION_TERRAINS)
    on_ascent = is_active_climb_zone(env) | is_drop_zone(env)

    eff_thresh = torch.where(
        on_ascent,
        float(ascent_threshold),
        torch.where(on_smooth, float(smooth_threshold), float(threshold)),
    ).unsqueeze(1)
    scale = torch.where(
        on_ascent,
        float(ascent_scale),
        torch.where(on_smooth, float(smooth_scale), 1.0),
    )

    per_body = (peak > eff_thresh).float()
    if float(force_scale) > 0.0:
        excess = ((peak - eff_thresh).clamp_min(0.0) / float(force_scale)).clamp(max=float(max_force_penalty))
        per_body = per_body + excess
    return (per_body.sum(dim=1) * scale).clamp(max=float(max_total_penalty))


def _pit_dip_margins(env, dtype: torch.dtype) -> torch.Tensor:
    """Per-env chasm dip tolerance (m): tight 3 cm on flat-deck gap/beam, clears stone/pallet z-jitter."""
    margins = torch.full((env.num_envs,), 1.0e6, device=env.device, dtype=dtype)
    margins = torch.where(_mask_union(env, ("gap", "balance_beam")), torch.full_like(margins, 0.03), margins)
    margins = torch.where(_mask_union(env, ("stepping_stones",)), torch.full_like(margins, 0.11), margins)
    margins = torch.where(_mask_union(env, ("pallets",)), torch.full_like(margins, 0.14), margins)
    return margins


def _pit_void_clearances(env, dtype: torch.dtype) -> torch.Tensor:
    """Required airborne wheel-bottom clearance above deck while crossing an open chasm/stone/pallet void."""
    clr = torch.zeros(env.num_envs, device=env.device, dtype=dtype)
    clr = torch.where(_mask_union(env, ("gap", "balance_beam")), torch.full_like(clr, VISION_VOID_CLEARANCE_GAP_M), clr)
    clr = torch.where(
        _mask_union(env, ("stepping_stones", "pallets")),
        torch.full_like(clr, VISION_VOID_CLEARANCE_STONES_M),
        clr,
    )
    return clr


def wheel_edge_penalty(
    env,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    contact_threshold_n: float = VISION_CLIMB_CONTACT_THRESHOLD_N,
) -> torch.Tensor:
    """Penalize 5 cm cliff edges, low-dragging airborne wheels over voids (<+8..10 cm), and chasm wall hits."""
    terrain = env.scene.terrain
    edge_masks = getattr(terrain, "edge_masks", None)
    robot = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    wheel_pos_w = tensor(robot.data.body_pos_w)[:, asset_cfg.body_ids, :]  # (N, 4, 3)
    wheel_f = torch.linalg.norm(tensor(sensor.data.net_normal_forces_w)[:, sensor_cfg.body_ids], dim=-1)
    grounded = wheel_f > float(contact_threshold_n)

    edge_pen = torch.zeros(env.num_envs, device=env.device, dtype=wheel_pos_w.dtype)
    if edge_masks is not None:
        wheel_xy = wheel_pos_w[..., :2]
        origin_xy = env.scene.env_origins[:, :2].unsqueeze(1)
        size = terrain.cfg.terrain_generator.size
        res = float(getattr(terrain, "edge_grid_res", 0.05))
        local_x = wheel_xy[..., 0] - origin_xy[..., 0] + 0.5 * float(size[0])
        local_y = wheel_xy[..., 1] - origin_xy[..., 1] + 0.5 * float(size[1])

        nx, ny = edge_masks.shape[2], edge_masks.shape[3]
        in_bounds = (local_x >= 0.0) & (local_x < float(size[0])) & (local_y >= 0.0) & (local_y < float(size[1]))
        ix = torch.floor(local_x / res).long().clamp(0, nx - 1)
        iy = torch.floor(local_y / res).long().clamp(0, ny - 1)

        rows = terrain.terrain_levels.unsqueeze(1).expand_as(ix)
        cols = terrain.terrain_types.unsqueeze(1).expand_as(iy)
        on_edge = edge_masks[rows, cols, ix, iy] & in_bounds
        edge_pen = (on_edge & grounded).float().sum(dim=1)
        # Never punish climb tiles for touching wall lips on approach, climb, or summit transition
        edge_pen = torch.where(_mask_union(env, CLIMB_VISION_TERRAINS), torch.zeros_like(edge_pen), edge_pen)

    dip_margins = _pit_dip_margins(env, wheel_pos_w.dtype)
    void_clr = _pit_void_clearances(env, wheel_pos_w.dtype)
    origin_z = env.scene.env_origins[:, 2]
    ground_z, in_grid = _wheel_ground_z_from_scanner(env, wheel_pos_w)
    over_void = in_grid & (ground_z < (origin_z.unsqueeze(1) - float(VISION_VOID_DROP_THRESHOLD_M)))
    chasm_pen, _ = compute_chasm_wheel_wall_penalty(
        wheel_z=wheel_pos_w[..., 2],
        origin_z=origin_z,
        wheel_contact=grounded,
        dip_margin_m=dip_margins,
        over_void=over_void,
        void_clearance_m=void_clr,
        wheel_radius_m=VISION_WHEEL_RADIUS_M,
    )
    return (edge_pen + chasm_pen).clamp(max=10.0)


def parkour_stall_penalty(env, min_cmd_x: float = 0.12) -> torch.Tensor:
    """Penalize stalling at walls/gaps/stones/stairs_up (7x = -14.0 effective across pre-summit climb approach & ascent)."""
    is_parkour = _mask_union(env, PARKOUR_VISION_TERRAINS + ("stairs_up",))
    cmd_x = env.command_manager.get_command("base_velocity")[:, 0]
    vel_x = tensor(env.scene["robot"].data.root_lin_vel_b)[:, 0]
    vz = tensor(env.scene["robot"].data.root_lin_vel_w)[:, 2].clamp_min(0.0)

    on_climb = _mask_union(env, CLIMB_VISION_TERRAINS)
    tracker = getattr(env, "_thunder_vision_climb_tracker", None)
    summit = tracker.summit_reached if tracker is not None else torch.zeros_like(on_climb)
    in_climb = is_active_climb_zone(env)
    allow_vz = is_near_chasm(env) | _mask_union(env, ("stairs_up",))
    # v0.4.2 wall stall: v_eff = vx+ + 1.6 * vz+, req = clamp(0.65 * cmd_x, max=0.35), active across ENTIRE pre-summit climb
    # (blocks vision policy from parking at ~0.85 m outside +0.72 m climb_near_mask to dodge -14.0!)
    wall_h, _, _ = _tile_climb_heights(env)
    origin_z = env.scene.env_origins[:, 2]
    dz = tensor(env.scene["robot"].data.root_pos_w)[:, 2] - (origin_z + float(POSE_CONTACT_HEIGHT))
    not_at_top = dz < (wall_h - 0.05).clamp_min(0.12)
    settled = env.episode_length_buf >= 15
    climb_stall_active = on_climb & (~summit) & not_at_top & (in_climb | settled)

    climb_flow = vel_x.clamp_min(0.0) + 1.6 * vz
    climb_req = (0.65 * cmd_x).clamp(min=0.18, max=0.35)
    climb_deficit = ((climb_req - climb_flow) / climb_req.clamp_min(1e-3)).clamp(0.0, 1.0)

    gen_flow = vel_x + torch.where(allow_vz, 0.8 * vz, torch.zeros_like(vz))
    gen_req = (cmd_x * 0.45).clamp(min=0.18, max=0.45)
    gen_deficit = ((gen_req - gen_flow) / gen_req.clamp_min(1e-3)).clamp(0.0, 1.0)

    raw = torch.where(climb_stall_active, 7.0 * climb_deficit, torch.where(in_climb, torch.zeros_like(gen_deficit), gen_deficit))
    return torch.where(is_parkour & (cmd_x > float(min_cmd_x)), raw, torch.zeros_like(raw))


def parkour_rebound_penalty(env, min_cmd_x: float = 0.20) -> torch.Tensor:
    """Penalize backing away from climb walls, gaps, or stairs_up when commanded forward."""
    is_parkour = _mask_union(env, PARKOUR_VISION_TERRAINS + ("stairs_up",))
    cmd_x = env.command_manager.get_command("base_velocity")[:, 0]
    vel_x = tensor(env.scene["robot"].data.root_lin_vel_b)[:, 0]
    back = (-vel_x - 0.06).clamp(0.0, 1.0)
    pen = back + 2.0 * back.square()
    on_climb = _mask_union(env, CLIMB_VISION_TERRAINS)
    tracker = getattr(env, "_thunder_vision_climb_tracker", None)
    summit = tracker.summit_reached if tracker is not None else torch.zeros_like(on_climb)
    scale = torch.where(on_climb & (~summit), torch.full_like(pen, 2.5), torch.ones_like(pen))
    return torch.where(is_parkour & (cmd_x > float(min_cmd_x)), pen * scale, torch.zeros_like(pen))


def vision_smooth_wheel_air_penalty(
    env,
    sensor_cfg: SceneEntityCfg,
    contact_threshold_n: float = VISION_CLIMB_CONTACT_THRESHOLD_N,
    slope_scale: float = 0.20,
) -> torch.Tensor:
    """Keep all 4 wheels planted on flat/rough_slope without restricting stepping on stairs/parkour."""
    masks = get_terrain_masks(env)
    zero = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    is_flat = masks.get("flat", zero)
    is_slope = masks.get("rough_slope", zero)
    scale = torch.where(is_flat, 1.0, torch.where(is_slope, float(slope_scale), 0.0))
    sensor = env.scene.sensors[sensor_cfg.name]
    wheel_f = torch.linalg.norm(tensor(sensor.data.net_normal_forces_w)[:, sensor_cfg.body_ids], dim=-1)
    airborne = (wheel_f < float(contact_threshold_n)).float().sum(dim=1)
    return scale * airborne


class VisionObstacleStrideClearance(ManagerTermBase):
    """Reward crisp alternating leg swing when peak lift clears >= 3..10 cm AND same-end partner stayed grounded."""

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        self.swing_peak_clear = torch.zeros((env.num_envs, 4), device=env.device, dtype=torch.float32)
        self.swing_was_sync = torch.zeros((env.num_envs, 4), device=env.device, dtype=torch.bool)
        self._partner_idx = torch.tensor([1, 0, 3, 2], device=env.device, dtype=torch.long)

    def reset(self, env_ids=None) -> None:
        idx = slice(None) if env_ids is None else env_ids
        self.swing_peak_clear[idx] = 0.0
        self.swing_was_sync[idx] = False

    def __call__(
        self,
        env,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        min_air_s: float = 0.05,
        max_air_s: float = 0.26,
        min_clear_m: float = 0.03,
        full_clear_m: float = 0.09,
        contact_threshold_n: float = VISION_CLIMB_CONTACT_THRESHOLD_N,
    ) -> torch.Tensor:
        active = _mask_union(env, OBSTACLE_STEP_VISION_TERRAINS)
        cmd_norm = torch.linalg.norm(env.command_manager.get_command("base_velocity")[:, :2], dim=1)
        moving = cmd_norm > 0.15
        sensor = env.scene.sensors[sensor_cfg.name]
        robot = env.scene[asset_cfg.name]

        wheel_pos_w = tensor(robot.data.body_pos_w)[:, asset_cfg.body_ids, :]
        # Use vertical |Fz| support so horizontal stair-riser scraping never disguises airborne/sync-hop wheels
        wheel_fz = tensor(sensor.data.net_normal_forces_w)[:, sensor_cfg.body_ids, 2].abs()
        grounded = wheel_fz > float(VISION_STAIRS_VERTICAL_SUPPORT_N)
        first_contact = tensor(sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids].bool()
        last_air = tensor(sensor.data.last_air_time)[:, sensor_cfg.body_ids]

        # Latch True if both wheels on the same axle (FR+FL or RR+RL) are airborne together (blocks rabbit-hopping!)
        partner_grounded = grounded[:, self._partner_idx]
        sync_air = (~grounded) & (~partner_grounded)
        self.swing_was_sync = torch.where(~grounded, self.swing_was_sync | sync_air, self.swing_was_sync)

        origin_z = env.scene.env_origins[:, 2].unsqueeze(1)
        ground_z, in_grid = _wheel_ground_z_from_scanner(env, wheel_pos_w)
        on_pit = _mask_union(env, PIT_VISION_TERRAINS).unsqueeze(1)
        # On pit/stone/pallet terrains, clearance must be ABOVE deck level (not just above the -1.1 m chasm bottom)
        ref_z = torch.where(on_pit, torch.maximum(ground_z, origin_z), torch.where(in_grid, ground_z, origin_z))
        cur_clear = (wheel_pos_w[..., 2] - float(VISION_WHEEL_RADIUS_M) - ref_z).clamp_min(0.0)
        self.swing_peak_clear = torch.where(
            ~grounded,
            torch.maximum(self.swing_peak_clear, cur_clear),
            self.swing_peak_clear,
        )

        # Exclude below-deck chasm wall hits and synchronous pair-hops from touchdown reward
        dip_margins = _pit_dip_margins(env, wheel_pos_w.dtype)
        _, below_deck = compute_chasm_wheel_wall_penalty(
            wheel_z=wheel_pos_w[..., 2],
            origin_z=env.scene.env_origins[:, 2],
            wheel_contact=first_contact,
            dip_margin_m=dip_margins,
            wheel_radius_m=VISION_WHEEL_RADIUS_M,
        )
        valid_td = first_contact & (~below_deck) & (~self.swing_was_sync)
        span = max(float(full_clear_m) - float(min_clear_m), 1.0e-3)
        clear_gate = ((self.swing_peak_clear - float(min_clear_m)) / span).clamp(0.0, 1.0)
        reward = ((last_air.clamp(max=float(max_air_s)) - float(min_air_s)).clamp_min(0.0) * clear_gate * valid_td.float()).sum(dim=1)
        self.swing_peak_clear = torch.where(grounded, torch.zeros_like(self.swing_peak_clear), self.swing_peak_clear)
        self.swing_was_sync = torch.where(grounded, torch.zeros_like(self.swing_was_sync), self.swing_was_sync)
        return torch.where(active & moving, reward, torch.zeros_like(reward))


def vision_obstacle_trot_cadence(
    env,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg | None = None,
    contact_threshold_n: float = VISION_STAIRS_VERTICAL_SUPPORT_N,
) -> torch.Tensor:
    """Reward crisp 2-beat diagonal trot (+1.0) & clean 3-grounded/1-swinging alternating steps (+0.45) using vertical |Fz|."""
    on_trot = _mask_union(env, ("stairs_up", "single_curb_step", "discrete_boxes", "stepping_stones", "pallets"))
    cmd_norm = torch.linalg.norm(env.command_manager.get_command("base_velocity")[:, :2], dim=1)
    moving = cmd_norm > 0.15
    sensor = env.scene.sensors[sensor_cfg.name]
    fz = tensor(sensor.data.net_normal_forces_w)[:, sensor_cfg.body_ids, 2].abs()
    grounded = fz > float(contact_threshold_n)
    if asset_cfg is not None:
        wheel_z = tensor(env.scene[asset_cfg.name].data.body_pos_w)[:, asset_cfg.body_ids, 2]
        return compute_obstacle_alternating_gait_reward(grounded, wheel_z, on_trot & moving)
    trot = (grounded[:, 0] == grounded[:, 3]) & (grounded[:, 1] == grounded[:, 2]) & (grounded[:, 0] != grounded[:, 1])
    return (trot & on_trot & moving).float()


def vision_calf_overextension_l2(
    env,
    asset_cfg: SceneEntityCfg,
    general_max_rad: float = VISION_CALF_MAX_RAD_GENERAL,
    parkour_max_rad: float = VISION_CALF_MAX_RAD_PARKOUR,
) -> torch.Tensor:
    """Dedicated anti-stilt guard capping calf extension (<=2.30 rad stairs/stones, <=2.50 rad gaps/walls)."""
    calf_pos = tensor(env.scene[asset_cfg.name].data.joint_pos)[:, asset_cfg.joint_ids]
    on_parkour_reach = _mask_union(env, ("gap", "climb_down")) | is_active_climb_zone(env)
    max_rad = torch.where(
        on_parkour_reach,
        torch.full((env.num_envs,), float(parkour_max_rad), device=env.device, dtype=calf_pos.dtype),
        torch.full((env.num_envs,), float(general_max_rad), device=env.device, dtype=calf_pos.dtype),
    )
    return compute_calf_overextension_penalty(calf_pos, max_rad)


def airborne_wheel_spin_l2(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    wheel_radius: float = 0.10,
    margin_mps: float = 0.35,
    yaw_lever_m: float = 0.35,
    force_threshold_n: float = 10.0,
    max_penalty: float = 16.0,
) -> torch.Tensor:
    """Suppress lifted-wheel free-spin burnouts on stairs/platforms without blocking rolling."""
    robot = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    rim_speed = tensor(robot.data.joint_vel)[:, asset_cfg.joint_ids].abs() * float(wheel_radius)
    cmd = env.command_manager.get_command("base_velocity")
    allowed = torch.linalg.norm(cmd[:, :2], dim=1) + float(yaw_lever_m) * cmd[:, 2].abs() + float(margin_mps)
    excess = (rim_speed - allowed.unsqueeze(1)).clamp_min(0.0).square()
    forces = torch.linalg.norm(tensor(sensor.data.net_normal_forces_w)[:, sensor_cfg.body_ids], dim=-1)
    airborne = (forces < float(force_threshold_n)).to(dtype=excess.dtype)
    return (excess * airborne).sum(dim=1).clamp(max=float(max_penalty))


def leg_torque_barrier_l2(
    env,
    asset_cfg: SceneEntityCfg,
    barrier_nm: float = 90.0,
    parkour_barrier_nm: float = 112.0,
    scale_nm: float = 30.0,
    max_penalty: float = 16.0,
) -> torch.Tensor:
    """Soft unilateral RS04 leg torque guard (>90 Nm general, >112 Nm during explosive gap leaps & high-wall climbs)."""
    robot = env.scene[asset_cfg.name]
    tau = tensor(robot.actuators.applied_effort)[:, asset_cfg.joint_ids].abs()
    dynamic = is_near_chasm(env) | is_active_climb_zone(env)
    eff_barrier = torch.where(dynamic, float(parkour_barrier_nm), float(barrier_nm)).unsqueeze(1)
    excess = ((tau - eff_barrier).clamp_min(0.0) / float(scale_nm)).square()
    return excess.sum(dim=1).clamp(max=float(max_penalty))


def vision_action_smoothness_l2(
    env,
    max_penalty: float = 50.0,
    parkour_scale: float = 0.35,
) -> torch.Tensor:
    """Full action-smoothness damping on flat/slopes; relaxed (0.35x) on dynamic parkour/stair tiles."""
    raw = go2_rewards.clipped_action_smoothness_l2(env, max_penalty=max_penalty)
    on_smooth = _mask_union(env, SMOOTH_ROLLING_VISION_TERRAINS)
    return torch.where(on_smooth, raw, float(parkour_scale) * raw)


def vision_hip_deviation_l1(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    straight_scale: float,
    tuck_target_rad: float,
    lateral_std: float,
    l2_scale: float,
    outward_l1_scale: float,
    outward_l2_scale: float,
    over_inward_rad: float,
    over_inward_l2_scale: float,
    active_parkour_scale: float = 0.30,
    chasm_leap_scale: float = 0.75,
) -> torch.Tensor:
    """Tight hip discipline on flat/slopes/beam, compact 0.75x on sagittal gap leaps, 0.30x on wall climbs/stones."""
    raw = thunder_mdp.hip_deviation_l1(
        env,
        command_name=command_name,
        asset_cfg=asset_cfg,
        straight_scale=straight_scale,
        tuck_target_rad=tuck_target_rad,
        lateral_std=lateral_std,
        l2_scale=l2_scale,
        outward_l1_scale=outward_l1_scale,
        outward_l2_scale=outward_l2_scale,
        over_inward_rad=over_inward_rad,
        over_inward_l2_scale=over_inward_l2_scale,
    )
    relax_climb = is_active_climb_zone(env) | _mask_union(env, ("stepping_stones", "pallets", "stairs_up"))
    relax_leap = _mask_union(env, ("gap", "climb_down")) & (~relax_climb)
    scale = torch.where(
        relax_climb,
        torch.full_like(raw, float(active_parkour_scale)),
        torch.where(relax_leap, torch.full_like(raw, float(chasm_leap_scale)), torch.ones_like(raw)),
    )
    return scale * raw


def vision_orientation_l2(
    env,
    chasm_max_pitch_deg: float = 38.0,
    chasm_roll_scale: float = 1.50,
    chasm_pitch_scale: float = 0.25,
    inclined_max_pitch_deg: float = 36.0,
    inclined_max_roll_deg: float = 10.0,
    inclined_scale: float = 0.70,
    climb_roll_scale: float = 2.00,
    climb_over_pitch_scale: float = 3.20,
    drop_max_pitch_deg: float = 48.0,
    drop_pitch_scale: float = 0.40,
) -> torch.Tensor:
    """Level torso on flat/approach/summit; v0.4.2 zero-deadband roll (-10x) + adaptive over-pitch in climb zone."""
    g = tensor(env.scene["robot"].data.projected_gravity_b)
    flat_pen = g[:, 0].square() + g[:, 1].square()

    down = (-g[:, 2]).clamp_min(1.0e-6)
    pitch = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
    nose_up_pitch = torch.atan2(-g[:, 0], down)
    roll = torch.atan2(g[:, 1].abs(), torch.hypot(g[:, 0], down))

    pitch_ex = (pitch - math.radians(float(chasm_max_pitch_deg))).clamp_min(0.0)
    chasm_pen = float(chasm_roll_scale) * g[:, 1].square() + float(chasm_pitch_scale) * pitch_ex.square()

    inc_p_ex = (pitch - math.radians(float(inclined_max_pitch_deg))).clamp_min(0.0)
    inc_r_ex = (roll - math.radians(float(inclined_max_roll_deg))).clamp_min(0.0)
    inclined_pen = float(inclined_scale) * (inc_p_ex.square() + inc_r_ex.square())

    # Ported v0.4.2 climb orientation: zero-deadband roll (-10.0 eff) + height-adaptive nose-up over-pitch guard (20->74 deg)
    _, active_step_h, _ = _tile_climb_heights(env)
    pitch_db = _linear_height_ramp(active_step_h, 0.20, 1.20, math.radians(20.0), math.radians(74.0))
    over_p_ex = (nose_up_pitch - pitch_db).clamp_min(0.0)
    over_p_pen = float(climb_over_pitch_scale) * (0.25 * over_p_ex + over_p_ex.square())
    active_climb_pen = float(climb_roll_scale) * g[:, 1].square() + over_p_pen

    drop_p_ex = (pitch - math.radians(float(drop_max_pitch_deg))).clamp_min(0.0)
    drop_pen = float(climb_roll_scale) * g[:, 1].square() + float(drop_pitch_scale) * drop_p_ex.square()

    in_climb = is_active_climb_zone(env)
    in_drop = is_drop_zone(env)
    climb_or_drop_pen = torch.where(in_climb, active_climb_pen, torch.where(in_drop, drop_pen, flat_pen))

    on_flat = _mask_union(env, ("flat",))
    on_chasm = _mask_union(env, ("gap", "balance_beam", "stepping_stones", "pallets"))
    on_inclined = _mask_union(env, ("stairs_up", "stairs_down", "rough_slope"))
    on_climb_or_drop = _mask_union(env, CLIMB_VISION_TERRAINS + ("climb_down",))
    return torch.where(
        on_flat,
        flat_pen,
        torch.where(
            on_chasm,
            chasm_pen,
            torch.where(
                on_inclined,
                inclined_pen,
                torch.where(on_climb_or_drop, climb_or_drop_pen, torch.zeros_like(flat_pen)),
            ),
        ),
    )


def vision_smooth_symmetry_l2(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    lateral_std: float,
    smooth_terrains: tuple[str, ...] = SMOOTH_ROLLING_VISION_TERRAINS,
    leap_terrains: tuple[str, ...] = ("gap", "balance_beam", "climb_down"),
    leap_scale: float = 0.12,
    climb_flat_scale: float = 0.50,
    climb_active_scale: float = 0.10,
) -> torch.Tensor:
    """Enforce L/R sagittal symmetry on flat/slopes (1.0x), climb flat approach/summit (0.5x), and gentle guard during leaps/climbs."""
    smooth = thunder_mdp.smooth_leg_symmetry_l2(
        env,
        command_name=command_name,
        asset_cfg=asset_cfg,
        lateral_std=lateral_std,
        smooth_terrains=smooth_terrains,
    )
    leap = thunder_mdp.smooth_leg_symmetry_l2(
        env,
        command_name=command_name,
        asset_cfg=asset_cfg,
        lateral_std=lateral_std,
        smooth_terrains=leap_terrains,
    )
    climb_raw = thunder_mdp.smooth_leg_symmetry_l2(
        env,
        command_name=command_name,
        asset_cfg=asset_cfg,
        lateral_std=lateral_std,
        smooth_terrains=CLIMB_VISION_TERRAINS,
    )
    climb_scale = torch.where(
        is_active_climb_zone(env),
        torch.full_like(climb_raw, float(climb_active_scale)),
        torch.full_like(climb_raw, float(climb_flat_scale)),
    )
    return smooth + float(leap_scale) * leap + climb_scale * climb_raw


def vision_posture_l1(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    flat_moving_scale: float,
    stand_still_scale: float,
    slope_scale: float,
    stairs_down_scale: float,
    stairs_up_scale: float = 2.0,
    l2_scale: float = 0.0,
    leap_deadband_rad: float = 1.00,
    leap_excess_scale: float = 1.2,
    climb_flat_scale: float = 0.60,
    climb_deadband_rad: float = 1.05,
    climb_excess_scale: float = 1.5,
) -> torch.Tensor:
    """Vision-native terrain posture discipline (fixes name mismatch for rough_slope/stairs_down + climb/leap guards)."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    diff = (tensor(data.joint_pos)[:, ids] - tensor(data.default_joint_pos)[:, ids]).abs()
    dev = diff.sum(dim=1)
    if float(l2_scale) != 0.0:
        dev = dev + float(l2_scale) * diff.square().sum(dim=1)

    cmd = env.command_manager.get_command(command_name)[:, :3]
    standing = torch.linalg.vector_norm(cmd, dim=1) < 1.0e-3
    on_flat = _mask_union(env, ("flat",))
    on_slope = _mask_union(env, ("rough_slope",))
    on_stairs_down = _mask_union(env, ("stairs_down",))
    on_stairs_up = _mask_union(env, ("stairs_up",))

    scale = torch.where(
        on_flat & standing,
        torch.full_like(dev, float(stand_still_scale)),
        torch.where(
            on_flat,
            torch.full_like(dev, float(flat_moving_scale)),
            torch.where(
                on_slope,
                torch.full_like(dev, float(slope_scale)),
                torch.where(
                    on_stairs_down,
                    torch.full_like(dev, float(stairs_down_scale)),
                    torch.where(on_stairs_up, torch.full_like(dev, float(stairs_up_scale)), torch.ones_like(dev)),
                ),
            ),
        ),
    )
    out = scale * dev

    leap_ex = (diff - float(leap_deadband_rad)).clamp_min(0.0)
    leap_pen = float(leap_excess_scale) * (leap_ex.sum(dim=1) + float(l2_scale) * leap_ex.square().sum(dim=1))
    on_gap = _mask_union(env, ("gap",))
    if bool(on_gap.any()):
        gap_cost = torch.where(is_near_chasm(env), leap_pen, 6.0 * dev)
        out = torch.where(on_gap, gap_cost, out)
    on_other_leap = _mask_union(env, ("balance_beam", "climb_down"))
    out = torch.where(on_other_leap, out + leap_pen, out)

    on_climb = _mask_union(env, CLIMB_VISION_TERRAINS)
    if bool(on_climb.any()):
        active_climb = is_active_climb_zone(env)
        flat_dev = float(climb_flat_scale) * float(flat_moving_scale) * dev
        # Match v0.4.2 flat_or_summit_rolling_posture_l1: gentle 1.0x inside climb zone, crisp flat X-stance outside
        climb_cost = torch.where(active_climb, dev, flat_dev)
        out = torch.where(on_climb, climb_cost, out)
    return out


def vision_knee_collapse_guard_l2(
    env,
    asset_cfg: SceneEntityCfg,
    min_calf_rad: float,
    smooth_terrains: tuple[str, ...] = SMOOTH_ROLLING_VISION_TERRAINS,
    max_penalty: float = 4.0,
) -> torch.Tensor:
    """Protect normal knee extension strictly on flat/rough_slope and non-climb flat decks (never restricts wall climbs, gaps, or stairs)."""
    smooth_cost = thunder_mdp.knee_collapse_guard_l2(
        env,
        asset_cfg=asset_cfg,
        min_calf_rad=min_calf_rad,
        smooth_terrains=smooth_terrains + CLIMB_VISION_TERRAINS,
        max_penalty=max_penalty,
    )
    return torch.where(is_active_climb_zone(env), torch.zeros_like(smooth_cost), smooth_cost)


def vision_climb_wheel_height_sync_l2(
    env,
    asset_cfg: SceneEntityCfg,
    deadband_m: float = VISION_CLIMB_WHEEL_HEIGHT_SYNC_DEADBAND_M,
    rear_scale: float = VISION_CLIMB_WHEEL_HEIGHT_SYNC_REAR_SCALE,
) -> torch.Tensor:
    """Ported v0.4.2 bilateral wheel-height sync (FR-FL and RR-RL) killing 1-wheel crooked wall clawing."""
    wheel_z = tensor(env.scene[asset_cfg.name].data.body_pos_w)[:, asset_cfg.body_ids, 2]
    return compute_climb_wheel_height_sync_l2(
        wheel_z=wheel_z,
        in_climb_zone=is_active_climb_zone(env),
        deadband_m=deadband_m,
        rear_scale=rear_scale,
    )


def vision_climb_bilateral_leg_sync_l2(
    env,
    asset_cfg: SceneEntityCfg,
    deadband_rad: float = VISION_CLIMB_BILATERAL_SYNC_DEADBAND_RAD,
    rear_scale: float = VISION_CLIMB_BILATERAL_SYNC_REAR_SCALE,
) -> torch.Tensor:
    """Ported v0.4.2 mirrored L/R thigh+calf sync during active vertical wall climbing."""
    tc_pos = tensor(env.scene[asset_cfg.name].data.joint_pos)[:, asset_cfg.joint_ids]
    return compute_climb_bilateral_leg_sync_l2(
        tc_pos=tc_pos,
        in_climb_zone=is_active_climb_zone(env),
        deadband_rad=deadband_rad,
        rear_scale=rear_scale,
    )


def vision_climb_front_wheel_overshoot_l2(
    env,
    asset_cfg: SceneEntityCfg,
    margin_m: float = VISION_CLIMB_FRONT_OVERSHOOT_MARGIN_M,
    l1_scale: float = VISION_CLIMB_FRONT_OVERSHOOT_L1_SCALE,
) -> torch.Tensor:
    """Ported v0.4.2 wall-hugging front-wheel overshoot (<= wall_top_h + 3.5 cm) + level-approach front-wheel lead."""
    robot = env.scene[asset_cfg.name]
    fw_pos_w = tensor(robot.data.body_pos_w)[:, asset_cfg.body_ids, :]
    fw_z = fw_pos_w[..., 2]
    origin_z = env.scene.env_origins[:, 2]
    _, _, active_wall_top_h = _tile_climb_heights(env)
    overshoot = compute_climb_front_wheel_overshoot_l2(
        front_wheel_z=fw_z,
        origin_z=origin_z,
        wall_top_h=active_wall_top_h,
        in_up_zone=is_active_climb_zone(env),
        wheel_radius_m=VISION_WHEEL_RADIUS_M,
        margin_m=margin_m,
        l1_scale=l1_scale,
    )
    # Ported v0.4.2 front-wheel lead during level wall approach (blocks tucking front wheels under chest like push-up arms)
    on_climb = _mask_union(env, CLIMB_VISION_TERRAINS)
    tracker = getattr(env, "_thunder_vision_climb_tracker", None)
    summit = tracker.summit_reached if tracker is not None else torch.zeros_like(on_climb)
    root_pos_w = tensor(robot.data.root_pos_w)
    dz = root_pos_w[:, 2] - (origin_z + float(POSE_CONTACT_HEIGHT))
    cmd_x = env.command_manager.get_command("base_velocity")[:, 0]
    g_b_x = tensor(robot.data.projected_gravity_b)[:, 0]
    active_approach = on_climb & (~summit) & (dz < 0.05) & (cmd_x > 0.12) & (g_b_x >= -0.05)
    lead_pen = compute_climb_front_wheel_lead_l2(
        wheel_rel_xy=fw_pos_w[..., :2] - root_pos_w[:, :2].unsqueeze(1),
        heading_w=tensor(robot.data.heading_w),
        active_approach=active_approach,
        nose_tip_x_m=VISION_CLIMB_NOSE_TIP_X_M,
        wheel_radius_m=VISION_WHEEL_RADIUS_M,
        lead_margin_m=VISION_CLIMB_WHEEL_LEAD_MARGIN_M,
    )
    return overshoot + float(VISION_CLIMB_WHEEL_LEAD_SCALE) * lead_pen


def vision_climb_bridging_kick_penalty(
    env,
    front_wheels_cfg: SceneEntityCfg,
    wheel_sensor_cfg: SceneEntityCfg,
    rear_legs_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Ported v0.4.2 grounded 4-wheel bridge discipline (curbs lip hovering and <=80 cm rear kick-pops)."""
    robot = env.scene[front_wheels_cfg.name]
    fw_z = tensor(robot.data.body_pos_w)[:, front_wheels_cfg.body_ids, 2]
    sensor = env.scene.sensors[wheel_sensor_cfg.name]
    wf_hist = tensor(sensor.data.net_normal_forces_w_history)[:, :, wheel_sensor_cfg.body_ids, :]
    wheel_forces = torch.linalg.norm(wf_hist, dim=-1).amax(dim=1)
    lin_vel_z = tensor(robot.data.root_lin_vel_w)[:, 2]
    rear_dq = tensor(robot.data.joint_vel)[:, rear_legs_cfg.joint_ids]
    _, active_step_h, active_wall_top_h = _tile_climb_heights(env)
    return compute_climb_bridging_kick_penalty(
        front_wheel_z=fw_z,
        wheel_forces_n=wheel_forces,
        origin_z=env.scene.env_origins[:, 2],
        wall_top_h=active_wall_top_h,
        active_step_h=active_step_h,
        lin_vel_z=lin_vel_z,
        rear_leg_vel=rear_dq,
        in_up_zone=is_active_climb_zone(env),
    )


def vision_climb_airborne_misbehavior(
    env,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Ported v0.4.2 0-wheel/1-wheel airborne hopping guard during active wall climbing."""
    robot = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    wf_hist = tensor(sensor.data.net_normal_forces_w_history)[:, :, sensor_cfg.body_ids, :]
    wheel_forces = torch.linalg.norm(wf_hist, dim=-1).amax(dim=1)
    lin_vel_z = tensor(robot.data.root_lin_vel_w)[:, 2]
    vel_x = tensor(robot.data.root_lin_vel_b)[:, 0]
    cmd_x = env.command_manager.get_command("base_velocity")[:, 0]
    leg_dq = tensor(robot.data.joint_vel)[:, asset_cfg.joint_ids]
    return compute_climb_airborne_misbehavior(
        wheel_forces_n=wheel_forces,
        lin_vel_z=lin_vel_z,
        vel_x=vel_x,
        cmd_x=cmd_x,
        leg_joint_vel=leg_dq,
        in_up_zone=is_active_climb_zone(env),
        flight_base_penalty=VISION_CLIMB_AIRBORNE_FLIGHT_BASE,
        single_wheel_penalty=VISION_CLIMB_AIRBORNE_SINGLE_WHEEL,
    )


def vision_climb_vertical_vel_excess_l2(env) -> torch.Tensor:
    """Ported v0.4.2 height-adaptive ascent vz ceiling (0.32->1.15 m/s) & descent slam guard."""
    lin_vel_z = tensor(env.scene["robot"].data.root_lin_vel_w)[:, 2]
    _, active_step_h, _ = _tile_climb_heights(env)
    return compute_climb_vertical_vel_excess_l2(
        lin_vel_z=lin_vel_z,
        active_step_h=active_step_h,
        in_up_zone=is_active_climb_zone(env),
    )


def vision_climb_rear_leg_trailing_l2(
    env,
    asset_cfg: SceneEntityCfg,
    deadband_rad: float = 0.08,
    stairs_deadband_rad: float = 0.22,
    l1_scale: float = 0.15,
    ascent_scale: float = 0.25,
    stairs_scale: float = 0.60,
) -> torch.Tensor:
    """Anti-knee-inversion & anti-rear-drag guard: kills forward-elbow push-up arms everywhere + trailing rear poles on climb/stairs."""
    data = env.scene[asset_cfg.name].data
    q = tensor(data.joint_pos)[:, asset_cfg.joint_ids]
    q0 = tensor(data.default_joint_pos)[:, asset_cfg.joint_ids]
    if q.shape[1] == 4:
        # Canonical ALL_THIGHS order: [fr_thigh, fl_thigh, rr_thigh, rl_thigh]
        q_front, q0_front = q[:, :2], q0[:, :2]
        q_rear, q0_rear = q[:, 2:], q0[:, 2:]
        front_inv = float(VISION_FRONT_KNEE_INVERSION_SCALE) * compute_front_knee_inversion_l2(
            q_front,
            q0_front,
            max_sweep_rad=VISION_FRONT_KNEE_MAX_SWEEP_RAD,
        )
    else:
        q_rear, q0_rear = q, q0
        front_inv = torch.zeros(env.num_envs, device=env.device, dtype=q.dtype)

    on_climb_or_down = _mask_union(env, CLIMB_VISION_TERRAINS + ("climb_down",))
    in_active = is_active_climb_zone(env) | is_drop_zone(env)
    climb_scale = torch.where(
        on_climb_or_down,
        torch.where(in_active, torch.full((env.num_envs,), float(ascent_scale), device=env.device), torch.ones(env.num_envs, device=env.device)),
        torch.zeros(env.num_envs, device=env.device),
    )
    rear_climb = compute_climb_rear_leg_trailing_l2(q_rear, q0_rear, climb_scale, deadband_rad=deadband_rad, l1_scale=l1_scale)

    on_step = _mask_union(env, OBSTACLE_STEP_VISION_TERRAINS)
    step_scale = torch.where(on_step, torch.full((env.num_envs,), float(stairs_scale), device=env.device), torch.zeros(env.num_envs, device=env.device))
    rear_step = compute_climb_rear_leg_trailing_l2(q_rear, q0_rear, step_scale, deadband_rad=stairs_deadband_rad, l1_scale=l1_scale)
    return front_inv + rear_climb + rear_step


def vision_descent_knee_lock_l2(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    deadband_rad: float = VISION_DESCENT_KNEE_LOCK_DEADBAND_RAD,
    stairs_deadband_rad: float = VISION_STAIRS_KNEE_LOCK_DEADBAND_RAD,
) -> torch.Tensor:
    """Straight-knee guard on drop-down descents AND stairs (keeps full 3.14 rad calf reach unlocked on walls & gaps)."""
    calf_pos = tensor(env.scene[asset_cfg.name].data.joint_pos)[:, asset_cfg.joint_ids]
    sensor = env.scene.sensors[sensor_cfg.name]
    wf_hist = tensor(sensor.data.net_normal_forces_w_history)[:, :, sensor_cfg.body_ids, :]
    wheel_forces = torch.linalg.norm(wf_hist, dim=-1).amax(dim=1)
    tracker = getattr(env, "_thunder_vision_climb_tracker", None)
    box_summit = tracker.summit_reached if tracker is not None else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    settled = env.episode_length_buf >= 5
    is_descent = (_mask_union(env, ("climb_down",)) | (_mask_union(env, ("box_up_down",)) & box_summit)) & settled
    drop_pen = compute_descent_knee_lock_l2(
        calf_pos=calf_pos,
        wheel_forces_n=wheel_forces,
        is_descent=is_descent,
        in_drop_zone=is_drop_zone(env) & settled,
        deadband_rad=deadband_rad,
    )
    on_stairs = _mask_union(env, ("stairs_up", "stairs_down")) & settled
    stairs_ex = (calf_pos.abs() - float(stairs_deadband_rad)).clamp_min(0.0)
    stairs_pen = torch.where(on_stairs, (0.20 * stairs_ex + stairs_ex.square()).sum(dim=1), torch.zeros_like(drop_pen))
    return drop_pen + stairs_pen


def vision_stairs_sync_hop_penalty(
    env,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg | None = None,
    contact_threshold_n: float = VISION_STAIRS_VERTICAL_SUPPORT_N,
) -> torch.Tensor:
    """Penalize same-axle vertical unloading & synchronized upward launch on stairs (immune to horizontal riser scraping)."""
    on_stairs = _mask_union(env, ("stairs_up", "stairs_down"))
    cmd_norm = torch.linalg.norm(env.command_manager.get_command("base_velocity")[:, :2], dim=1)
    active = on_stairs & (cmd_norm > 0.15)
    sensor = env.scene.sensors[sensor_cfg.name]
    fz = tensor(sensor.data.net_normal_forces_w)[:, sensor_cfg.body_ids, 2].abs()
    grounded = fz > float(contact_threshold_n)
    wheel_vz_rel = None
    if asset_cfg is not None:
        robot = env.scene[asset_cfg.name]
        wheel_vz = tensor(robot.data.body_lin_vel_w)[:, asset_cfg.body_ids, 2]
        base_vz = tensor(robot.data.root_lin_vel_w)[:, 2:3]
        wheel_vz_rel = wheel_vz - base_vz
    return compute_stairs_sync_hop_penalty(grounded, active, wheel_vz_rel=wheel_vz_rel)


def _gap_leap_bridge_pair(
    env,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
) -> tuple[torch.Tensor, torch.Tensor]:
    step = int(getattr(env, "common_step_counter", -1))
    cache = getattr(env, "_thunder_vision_gap_leap_cache", None)
    if cache is not None and cache[0] == step:
        return cache[1]
    robot = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    vel_x = tensor(robot.data.root_lin_vel_b)[:, 0]
    lin_vel_z = tensor(robot.data.root_lin_vel_w)[:, 2]
    wheel_z = tensor(robot.data.body_pos_w)[:, asset_cfg.body_ids, 2]
    wf = torch.linalg.norm(tensor(sensor.data.net_normal_forces_w)[:, sensor_cfg.body_ids], dim=-1)
    grounded = wf > float(VISION_CLIMB_CONTACT_THRESHOLD_N)
    _, belly_median_z, _, _, _ = _scan_body_and_forward_terrain(env)
    belly_over_chasm = belly_median_z < (origin_z - float(VISION_VOID_DROP_THRESHOLD_M))
    upright = (-tensor(robot.data.projected_gravity_b)[:, 2]) > 0.70
    cmd_x = env.command_manager.get_command("base_velocity")[:, 0]
    pair = compute_gap_leap_and_bridge(
        root_z=root_z,
        origin_z=origin_z,
        vel_x=vel_x,
        lin_vel_z=lin_vel_z,
        wheel_z=wheel_z,
        wheel_grounded=grounded,
        belly_over_chasm=belly_over_chasm,
        near_chasm=is_near_chasm(env),
        is_gap=_mask_union(env, ("gap",)),
        upright=upright,
        cmd_x=cmd_x,
    )
    env._thunder_vision_gap_leap_cache = (step, pair)
    return pair


def vision_gap_ballistic_leap(
    env,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward direct 4-wheel ballistic flight over gap chasms with tucked wheels and dynamic takeoff."""
    return _gap_leap_bridge_pair(env, sensor_cfg, asset_cfg)[0]


def vision_gap_bridge_penalty(
    env,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize straddle-bridging (front on far deck + rear on near deck) and low belly crawls over gap chasms."""
    return _gap_leap_bridge_pair(env, sensor_cfg, asset_cfg)[1]
