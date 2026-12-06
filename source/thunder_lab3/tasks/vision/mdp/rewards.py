"""Context-gated wheel-leg all-terrain + parkour rewards for Thunder V5 Vision."""
from __future__ import annotations

import math
import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from go2_rl_lab.tasks.mixed.mdp import rewards as go2_rewards
from go2_rl_lab.utils.terrains import get_terrain_masks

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
    VISION_CLIMB_CONTACT_THRESHOLD_N,
    VISION_CLIMB_MIN_DECK_Z_M,
    VISION_GAP_NEAR_CHASM_DROP_M,
    VISION_VOID_CLEARANCE_GAP_M,
    VISION_VOID_CLEARANCE_STONES_M,
    VISION_VOID_DROP_THRESHOLD_M,
    VISION_WHEEL_RADIUS_M,
    compute_calf_overextension_penalty,
    compute_chasm_wheel_wall_penalty,
    compute_grounded_climb_rewards,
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
# Include climb walls, gaps, and pallets so wheels get active leg-lift reward (exclude balance_beam so it rolls cleanly)
OBSTACLE_STEP_VISION_TERRAINS = (
    "stairs_up",
    "stairs_down",
    "single_curb_step",
    "discrete_boxes",
    "high_platform",
    "box_up_down",
    "consecutive_walls",
    "climb_down",
    "gap",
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

    under_body, belly_core, forward_wall, forward_drop = masks
    local_z_max = valid_z[:, under_body].max(dim=1).values
    belly_median_z = valid_z[:, belly_core].median(dim=1).values
    fwd_max_rise = valid_z[:, forward_wall].max(dim=1).values - belly_median_z
    fwd_min_drop = local_z_max - valid_z[:, forward_drop].min(dim=1).values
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


def is_active_climb_zone(env) -> torch.Tensor:
    """True on ``high_platform`` / ``box_up_down`` near or ascending a wall before reaching summit."""
    on_climb = _mask_union(env, CLIMB_VISION_TERRAINS)
    if not bool(on_climb.any()):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    tracker = getattr(env, "_thunder_vision_climb_tracker", None)
    summit = tracker.summit_reached if tracker is not None else torch.zeros_like(on_climb)
    _, belly_median_z, fwd_rise, _, _ = _scan_body_and_forward_terrain(env)
    origin_z = env.scene.env_origins[:, 2]
    near_wall = (fwd_rise > 0.08) | ((belly_median_z - origin_z) > float(VISION_CLIMB_MIN_DECK_Z_M))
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
        self.last_step = -1
        self.cached_progress = torch.zeros(num_envs, device=device, dtype=torch.float32)
        self.cached_summit = torch.zeros(num_envs, device=device, dtype=torch.float32)
        self.cached_clean = torch.zeros(num_envs, device=device, dtype=torch.float32)

    def reset(self, env_ids=None) -> None:
        idx = slice(None) if env_ids is None else env_ids
        self.max_achieved_z[idx] = 0.0
        self.summit_reached[idx] = False

    def update(self, env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg) -> None:
        step = int(env.common_step_counter)
        if step == self.last_step:
            return
        robot = env.scene[asset_cfg.name]
        sensor = env.scene.sensors[sensor_cfg.name]
        terrain = env.scene.terrain

        root_z = tensor(robot.data.root_pos_w)[:, 2]
        origin_z = env.scene.env_origins[:, 2]
        wheel_z = tensor(robot.data.body_pos_w)[:, asset_cfg.body_ids, 2]
        wheel_f = torch.linalg.norm(tensor(sensor.data.net_normal_forces_w)[:, sensor_cfg.body_ids], dim=-1)
        wheel_contact = wheel_f > float(VISION_CLIMB_CONTACT_THRESHOLD_N)

        tile_heights = getattr(terrain, "tile_wall_heights", None)
        if tile_heights is not None:
            wall_h = tile_heights[terrain.terrain_levels, terrain.terrain_types]
        else:
            wall_h = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

        is_climb = _mask_union(env, CLIMB_VISION_TERRAINS)
        prog, bonus, clean, new_max, new_sum = compute_grounded_climb_rewards(
            root_z=root_z,
            origin_z=origin_z,
            wheel_z=wheel_z,
            wheel_contact=wheel_contact,
            wall_height=wall_h,
            is_climb_tile=is_climb,
            max_achieved_z=self.max_achieved_z,
            summit_reached=self.summit_reached,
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
    scale = torch.where(_mask_union(env, ("stairs_up",)), torch.full_like(scale, 1.00), scale)
    scale = torch.where(_mask_union(env, ("stepping_stones", "pallets")), torch.full_like(scale, 0.80), scale)
    scale = torch.where(_mask_union(env, ("stairs_down", "rough_slope", "single_curb_step")), torch.full_like(scale, 0.70), scale)
    scale = torch.where(_mask_union(env, ("discrete_boxes", "balance_beam")), torch.full_like(scale, 0.60), scale)
    scale = torch.where(_unobstructed_parkour_mask(env), torch.zeros_like(scale), scale)
    return (err * scale).clamp(max=1.0)


def vision_lin_vel_z_l2(env) -> torch.Tensor:
    """Suppress vertical bobbing on flat/summit, 0 on stairs_up/climb/chasm/stones for crisp athletic lift."""
    vz_w = tensor(env.scene["robot"].data.root_lin_vel_w)[:, 2]
    pen = vz_w.square()

    sd_ex = (vz_w - 0.15).clamp_min(0.0) + (-0.95 - vz_w).clamp_min(0.0)
    pen = torch.where(_mask_union(env, ("stairs_down",)), 0.80 * sd_ex.square(), pen)

    su_ex = (vz_w - 0.95).clamp_min(0.0) + (-0.45 - vz_w).clamp_min(0.0)
    pen = torch.where(_mask_union(env, ("rough_slope",)), 0.40 * su_ex.square(), pen)

    inc_ex = (vz_w.abs() - 0.45).clamp_min(0.0)
    on_inc = _mask_union(env, ("single_curb_step", "discrete_boxes", "balance_beam"))
    pen = torch.where(on_inc, 0.50 * inc_ex.square(), pen)

    exempt = _unobstructed_parkour_mask(env) | _mask_union(env, ("stairs_up", "stepping_stones", "pallets"))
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


def parkour_stall_penalty(env, min_cmd_x: float = 0.20) -> torch.Tensor:
    """Penalize stalling in front of walls/gaps/stones/stairs_up; upward climb speed counts as progress."""
    is_parkour = _mask_union(env, PARKOUR_VISION_TERRAINS + ("stairs_up",))
    cmd_x = env.command_manager.get_command("base_velocity")[:, 0]
    vel_x = tensor(env.scene["robot"].data.root_lin_vel_b)[:, 0]
    vz = tensor(env.scene["robot"].data.root_lin_vel_w)[:, 2].clamp_min(0.0)

    in_climb = is_active_climb_zone(env)
    allow_vz = in_climb | is_near_chasm(env) | _mask_union(env, ("stairs_up",))
    flow = vel_x + torch.where(allow_vz, 0.8 * vz, torch.zeros_like(vz))
    req = (cmd_x * 0.45).clamp(min=0.18, max=0.45)
    deficit = ((req - flow) / req.clamp_min(1e-3)).clamp(0.0, 1.0)
    scale = torch.where(in_climb, torch.full_like(deficit, 1.6), torch.ones_like(deficit))
    return torch.where(is_parkour & (cmd_x > float(min_cmd_x)), deficit * scale, torch.zeros_like(deficit))


def parkour_rebound_penalty(env, min_cmd_x: float = 0.20) -> torch.Tensor:
    """Penalize backing away from climb walls, gaps, or stairs_up when commanded forward."""
    is_parkour = _mask_union(env, PARKOUR_VISION_TERRAINS + ("stairs_up",))
    cmd_x = env.command_manager.get_command("base_velocity")[:, 0]
    vel_x = tensor(env.scene["robot"].data.root_lin_vel_b)[:, 0]
    back = (-vel_x - 0.06).clamp(0.0, 1.0)
    pen = back + 2.0 * back.square()
    scale = torch.where(is_active_climb_zone(env), torch.full_like(pen, 2.5), torch.ones_like(pen))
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
    """Reward crisp leg swing ONLY when peak wheel lift clears >= 4..10 cm above tread/deck (blocks low-drag exploit)."""

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        self.swing_peak_clear = torch.zeros((env.num_envs, 4), device=env.device, dtype=torch.float32)

    def reset(self, env_ids=None) -> None:
        idx = slice(None) if env_ids is None else env_ids
        self.swing_peak_clear[idx] = 0.0

    def __call__(
        self,
        env,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        min_air_s: float = 0.10,
        max_air_s: float = 0.30,
        min_clear_m: float = 0.03,
        full_clear_m: float = 0.10,
        contact_threshold_n: float = VISION_CLIMB_CONTACT_THRESHOLD_N,
    ) -> torch.Tensor:
        active = _mask_union(env, OBSTACLE_STEP_VISION_TERRAINS)
        cmd_norm = torch.linalg.norm(env.command_manager.get_command("base_velocity")[:, :2], dim=1)
        moving = cmd_norm > 0.15
        sensor = env.scene.sensors[sensor_cfg.name]
        robot = env.scene[asset_cfg.name]

        wheel_pos_w = tensor(robot.data.body_pos_w)[:, asset_cfg.body_ids, :]
        wheel_f = torch.linalg.norm(tensor(sensor.data.net_normal_forces_w)[:, sensor_cfg.body_ids], dim=-1)
        grounded = wheel_f > float(contact_threshold_n)
        first_contact = tensor(sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids].bool()
        last_air = tensor(sensor.data.last_air_time)[:, sensor_cfg.body_ids]

        origin_z = env.scene.env_origins[:, 2].unsqueeze(1)
        ground_z, in_grid = _wheel_ground_z_from_scanner(env, wheel_pos_w)
        on_pit = _mask_union(env, PIT_VISION_TERRAINS).unsqueeze(1)
        # On pit/gap/stone terrains, clearance must be ABOVE deck level (not just above the -1.3 m chasm bottom)
        ref_z = torch.where(on_pit, torch.maximum(ground_z, origin_z), torch.where(in_grid, ground_z, origin_z))
        cur_clear = (wheel_pos_w[..., 2] - float(VISION_WHEEL_RADIUS_M) - ref_z).clamp_min(0.0)
        self.swing_peak_clear = torch.where(
            ~grounded,
            torch.maximum(self.swing_peak_clear, cur_clear),
            self.swing_peak_clear,
        )

        # Exclude below-deck chasm wall hits from touchdown reward
        dip_margins = _pit_dip_margins(env, wheel_pos_w.dtype)
        _, below_deck = compute_chasm_wheel_wall_penalty(
            wheel_z=wheel_pos_w[..., 2],
            origin_z=env.scene.env_origins[:, 2],
            wheel_contact=first_contact,
            dip_margin_m=dip_margins,
            wheel_radius_m=VISION_WHEEL_RADIUS_M,
        )
        valid_td = first_contact & (~below_deck)
        span = max(float(full_clear_m) - float(min_clear_m), 1.0e-3)
        clear_gate = ((self.swing_peak_clear - float(min_clear_m)) / span).clamp(0.0, 1.0)
        reward = ((last_air.clamp(max=float(max_air_s)) - float(min_air_s)).clamp_min(0.0) * clear_gate * valid_td.float()).sum(dim=1)
        self.swing_peak_clear = torch.where(grounded, torch.zeros_like(self.swing_peak_clear), self.swing_peak_clear)
        return torch.where(active & moving, reward, torch.zeros_like(reward))


def vision_obstacle_trot_cadence(
    env,
    sensor_cfg: SceneEntityCfg,
    contact_threshold_n: float = VISION_CLIMB_CONTACT_THRESHOLD_N,
) -> torch.Tensor:
    """Dedicated 2-beat diagonal trot cadence reward (FR+RL vs FL+RR) on stairs, curbs, boxes, stones, pallets."""
    on_trot = _mask_union(env, ("stairs_up", "single_curb_step", "discrete_boxes", "stepping_stones", "pallets"))
    cmd_norm = torch.linalg.norm(env.command_manager.get_command("base_velocity")[:, :2], dim=1)
    moving = cmd_norm > 0.15
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = torch.linalg.norm(tensor(sensor.data.net_normal_forces_w)[:, sensor_cfg.body_ids], dim=-1)
    grounded = forces > float(contact_threshold_n)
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
    scale_nm: float = 30.0,
    max_penalty: float = 16.0,
) -> torch.Tensor:
    """Soft unilateral RS04 leg torque guard above 90 Nm (clears dynamic climb, blocks 120 Nm slams)."""
    robot = env.scene[asset_cfg.name]
    tau = tensor(robot.actuators.applied_effort)[:, asset_cfg.joint_ids].abs()
    excess = ((tau - float(barrier_nm)).clamp_min(0.0) / float(scale_nm)).square()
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
    chasm_max_pitch_deg: float = 30.0,
    chasm_roll_scale: float = 0.50,
    chasm_pitch_scale: float = 0.30,
    inclined_max_pitch_deg: float = 36.0,
    inclined_max_roll_deg: float = 10.0,
    inclined_scale: float = 0.70,
    climb_max_roll_deg: float = 14.0,
    climb_roll_scale: float = 0.50,
    drop_max_pitch_deg: float = 48.0,
    drop_pitch_scale: float = 0.40,
) -> torch.Tensor:
    """Level torso on flat (1x); deadbanded tilt guards on chasms, stairs/slopes, wall-climb roll, and box drops."""
    g = tensor(env.scene["robot"].data.projected_gravity_b)
    flat_pen = g[:, 0].square() + g[:, 1].square()

    down = (-g[:, 2]).clamp_min(1.0e-6)
    pitch = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
    roll = torch.atan2(g[:, 1].abs(), torch.hypot(g[:, 0], down))

    pitch_ex = (pitch - math.radians(float(chasm_max_pitch_deg))).clamp_min(0.0)
    chasm_pen = float(chasm_roll_scale) * g[:, 1].square() + float(chasm_pitch_scale) * pitch_ex.square()

    inc_p_ex = (pitch - math.radians(float(inclined_max_pitch_deg))).clamp_min(0.0)
    inc_r_ex = (roll - math.radians(float(inclined_max_roll_deg))).clamp_min(0.0)
    inclined_pen = float(inclined_scale) * (inc_p_ex.square() + inc_r_ex.square())

    climb_r_ex = (roll - math.radians(float(climb_max_roll_deg))).clamp_min(0.0)
    drop_p_ex = (pitch - math.radians(float(drop_max_pitch_deg))).clamp_min(0.0)
    climb_pen = float(climb_roll_scale) * climb_r_ex.square() + torch.where(
        is_drop_zone(env),
        float(drop_pitch_scale) * drop_p_ex.square(),
        torch.zeros_like(drop_p_ex),
    )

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
                torch.where(on_climb_or_drop, climb_pen, torch.zeros_like(flat_pen)),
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
    on_leap = _mask_union(env, ("gap", "balance_beam", "climb_down"))
    out = torch.where(on_leap, out + leap_pen, out)

    on_climb = _mask_union(env, CLIMB_VISION_TERRAINS)
    if bool(on_climb.any()):
        active_climb = is_active_climb_zone(env)
        flat_dev = float(climb_flat_scale) * float(flat_moving_scale) * dev
        climb_ex = (diff - float(climb_deadband_rad)).clamp_min(0.0)
        climb_pen = float(climb_excess_scale) * (climb_ex.sum(dim=1) + float(l2_scale) * climb_ex.square().sum(dim=1))
        climb_cost = torch.where(active_climb, climb_pen, flat_dev)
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
