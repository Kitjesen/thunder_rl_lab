"""All-pose, all-terrain fallen-state initialization & upright perturbation pushes for Thunder-Recovery-v0."""
from __future__ import annotations

import math
import torch
try:
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils.math import quat_from_euler_xyz
    from thunder_lab3.tasks.thunder.mdp.terms import env_indices
except ModuleNotFoundError:  # pragma: no cover - local CPU unit tests without Isaac Lab
    class SceneEntityCfg:  # type: ignore[no-redef]
        def __init__(self, name: str = "robot", **kwargs):
            self.name = name

    quat_from_euler_xyz = None

    def env_indices(env_ids, num_envs: int, device):  # type: ignore[no-redef]
        if env_ids is None:
            return torch.arange(num_envs, device=device, dtype=torch.long)
        return torch.as_tensor(env_ids, device=device, dtype=torch.long)

from thunder_lab3.assets.contract import POSE
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS
from ..config import (
    RECOVERY_ASYM_WHEEL_PROB,
    RECOVERY_EFFORT_SCALE_LEG_RANGE,
    RECOVERY_EFFORT_SCALE_WHEEL_RANGE,
    RECOVERY_LEG_TARGET_BOUNDS,
    RECOVERY_LOCKED_WHEEL_PROB,
    RECOVERY_PRONE_COLLAPSE_POSE,
    RECOVERY_PUSH_ANG_VEL_RANGE,
    RECOVERY_PUSH_LIN_VEL_RANGE,
    RECOVERY_SCISSOR_LEFT_POSE,
    RECOVERY_SCISSOR_RIGHT_POSE,
    RECOVERY_SINGLE_LEG_FAULT_PROB,
    RECOVERY_WALL_RAY_JUMP_M,
    RECOVERY_WHEEL_KD_RANGE,
    hard_pose_probability,
)


def _quat_mul_wxyz(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def compute_slope_aligned_quat(
    slope_gx: torch.Tensor,
    slope_gy: torch.Tensor,
    local_roll: torch.Tensor,
    local_pitch: torch.Tensor,
    local_yaw: torch.Tensor,
) -> torch.Tensor:
    """Compose exact (w,x,y,z) quaternion aligned to planar slope z = gx*x + gy*y with local (roll, pitch, yaw).

    local_yaw=0 points nose uphill (+slope gradient), 180 deg points downhill, +-90 deg lies sideways across slope.
    """
    slope_mag = torch.sqrt(slope_gx * slope_gx + slope_gy * slope_gy + 1.0e-12)
    theta = torch.atan(slope_mag)
    psi = torch.atan2(slope_gy, slope_gx)
    z0 = torch.zeros_like(theta)

    def _qz(a: torch.Tensor) -> torch.Tensor:
        return torch.stack((torch.cos(0.5 * a), z0, z0, torch.sin(0.5 * a)), dim=-1)

    def _qy(a: torch.Tensor) -> torch.Tensor:
        return torch.stack((torch.cos(0.5 * a), z0, torch.sin(0.5 * a), z0), dim=-1)

    def _qx(a: torch.Tensor) -> torch.Tensor:
        return torch.stack((torch.cos(0.5 * a), torch.sin(0.5 * a), z0, z0), dim=-1)

    q_slope = _quat_mul_wxyz(_qz(psi), _qy(-theta))
    q_local = _quat_mul_wxyz(_quat_mul_wxyz(_qz(local_yaw), _qy(local_pitch)), _qx(local_roll))
    q = _quat_mul_wxyz(q_slope, q_local)
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1.0e-8)


def _extract_local_slope_from_hits(
    hits_z: torch.Tensor,
    valid: torch.Tensor,
    *,
    inner_offset_m: float = 0.32,
    wall_jump_m: float = RECOVERY_WALL_RAY_JUMP_M,
    min_slope_deg: float = 10.0,
    max_slope_deg: float = 32.0,
    max_planarity_err_m: float = 0.045,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit local planar slope (gx=dz/dx, gy=dz/dy, is_slope) from inner 5 rays [0,+x,-x,+y,-y] with zero extra raycasts."""
    safe_lo = torch.where(valid, hits_z, torch.full_like(hits_z, 1.0e6))
    z_min = torch.where(valid.any(dim=1), safe_lo.amin(dim=1), torch.zeros(hits_z.shape[0], device=hits_z.device, dtype=hits_z.dtype))
    floor_ok = valid & ((hits_z - z_min.unsqueeze(1)) <= float(wall_jump_m))
    inner_ok = floor_ok[:, :5].all(dim=1)
    span = 2.0 * float(inner_offset_m)
    gx = torch.where(inner_ok, (hits_z[:, 1] - hits_z[:, 2]) / span, torch.zeros_like(z_min))
    gy = torch.where(inner_ok, (hits_z[:, 3] - hits_z[:, 4]) / span, torch.zeros_like(z_min))
    mid_err = (0.25 * (hits_z[:, 1] + hits_z[:, 2] + hits_z[:, 3] + hits_z[:, 4]) - hits_z[:, 0]).abs()
    slope_mag = torch.sqrt(gx * gx + gy * gy)
    is_slope = (
        inner_ok
        & (mid_err <= float(max_planarity_err_m))
        & (slope_mag >= math.tan(math.radians(min_slope_deg)))
        & (slope_mag <= math.tan(math.radians(max_slope_deg)))
    )
    return gx, gy, is_slope


def _filter_wall_rays_from_hits(
    hits_z: torch.Tensor,
    valid: torch.Tensor,
    fallback_z: torch.Tensor,
    *,
    wall_jump_m: float = RECOVERY_WALL_RAY_JUMP_M,
    inner_count: int = 5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Filter vertical wall tops (> z_min + wall_jump_m) from footprint rays while preserving stairs/curbs/slopes.

    Returns (z_ground, z_span, inner_wall_clip):
      - z_ground: max finite floor hit strictly excluding vertical wall tops (>= 0.50 m jump).
      - z_span: floor elevation span (z_ground - z_min_all) across valid floor rays.
      - inner_wall_clip: True if center or any inner torso-clearance ray (first inner_count rays) hits a wall top.
    """
    safe_lo = torch.where(valid, hits_z, torch.full_like(hits_z, 1.0e6))
    any_fin = valid.any(dim=1)
    z_min = torch.where(any_fin, safe_lo.amin(dim=1), fallback_z)

    is_wall = valid & ((hits_z - z_min.unsqueeze(1)) > float(wall_jump_m))
    floor_valid = valid & (~is_wall)
    any_floor = floor_valid.any(dim=1)

    safe_floor_hi = torch.where(floor_valid, hits_z, torch.full_like(hits_z, -1.0e6))
    safe_all_hi = torch.where(valid, hits_z, torch.full_like(hits_z, -1.0e6))
    z_max = torch.where(any_floor, safe_floor_hi.amax(dim=1), torch.where(any_fin, safe_all_hi.amax(dim=1), fallback_z))
    z_span = torch.where(any_fin, (z_max - z_min).clamp_min(0.0), torch.zeros_like(fallback_z))
    k_in = min(int(inner_count), hits_z.shape[1])
    inner_wall_clip = is_wall[:, :k_in].any(dim=1)
    return z_max, z_span, inner_wall_clip


def _query_footprint_ground_stats(
    env, xy: torch.Tensor, fallback_z: torch.Tensor, *, return_slope: bool = False
):
    """Query exact 13-point wall-proof footprint ground height, floor span, inner wall-clip & optional local slope on GPU."""
    n = xy.shape[0]
    dev = xy.device
    dtype = xy.dtype
    # First 5 rays = center + inner +-0.32 m torso-clearance ring (must stay clear of 0.75 m vertical walls);
    # Remaining 8 rays = full +-0.50 x +-0.42 m outer leg/wheel footprint.
    offsets = torch.tensor(
        [
            [0.0, 0.0],
            [0.32, 0.0], [-0.32, 0.0],
            [0.0, 0.32], [0.0, -0.32],
            [0.50, 0.0], [-0.50, 0.0],
            [0.0, 0.42], [0.0, -0.42],
            [0.44, 0.34], [0.44, -0.34],
            [-0.44, 0.34], [-0.44, -0.34],
        ],
        device=dev,
        dtype=dtype,
    )
    num_rays = offsets.shape[0]
    pts_xy = xy.unsqueeze(1) + offsets.unsqueeze(0)  # (N, 13, 2)
    z_start = 20.0
    starts = torch.cat((pts_xy, torch.full((n, num_rays, 1), z_start, device=dev, dtype=dtype)), dim=-1)
    dirs = torch.tensor([0.0, 0.0, -1.0], device=dev, dtype=dtype).view(1, 1, 3).expand(n, num_rays, 3).contiguous()

    hits_z = None
    valid = None
    method = "fallback"

    try:
        scanner = env.scene["height_scanner"]
    except Exception:
        scanner = None

    # 1. Primary path: Newton live scene BVH (NewtonRaycastSensor does NOT populate BaseRayCaster.meshes!)
    if scanner is not None:
        backend = getattr(scanner, "backend", None)
        model = getattr(backend, "model", None) if backend is not None else None
        if model is not None:
            try:
                import newton
                import warp as wp

                starts_f32 = starts.reshape(-1, 3).to(dtype=torch.float32).contiguous()
                dirs_f32 = dirs.reshape(-1, 3).to(dtype=torch.float32).contiguous()
                k = starts_f32.shape[0]
                wp_dev = str(starts_f32.device)
                out_dist = wp.empty(k, dtype=wp.float32, device=wp_dev)
                out_norm = wp.empty(k, dtype=wp.vec3f, device=wp_dev)
                newton.intersect_ray(
                    model,
                    ray_origins=wp.from_torch(starts_f32, dtype=wp.vec3f),
                    ray_directions=wp.from_torch(dirs_f32, dtype=wp.vec3f),
                    ray_worlds=wp.full(k, -1, dtype=wp.int32, device=wp_dev),
                    enable_global_world=False,
                    out_dist=out_dist,
                    out_normal=out_norm,
                )
                dist_t = wp.to_torch(out_dist).reshape(n, num_rays).to(dtype=dtype)
                valid = torch.isfinite(dist_t) & (dist_t >= 0.0) & (dist_t <= 100.0)
                hits_z = z_start - dist_t
                method = "newton_bvh"
            except Exception as exc:
                if not getattr(env, "_recovery_newton_ray_err_logged", False):
                    print(f"[RECOVERY RESET WARN] newton.intersect_ray failed: {exc!r}", flush=True)
                    env._recovery_newton_ray_err_logged = True

    # 2. Secondary path: PhysX BaseRayCaster.meshes
    if hits_z is None and scanner is not None:
        try:
            from isaaclab.sensors.ray_caster import BaseRayCaster
            from isaaclab.utils.warp import raycast_mesh

            mesh = BaseRayCaster.meshes.get((scanner.cfg.mesh_prim_paths[0], scanner._device))
            if mesh is not None:
                hits, _, _, _ = raycast_mesh(starts.reshape(-1, 3), dirs.reshape(-1, 3), mesh, max_dist=100.0)
                hits_z = hits.reshape(n, num_rays, 3)[..., 2]
                valid = torch.isfinite(hits_z)
                method = "warp_mesh"
        except Exception:
            pass

    if hits_z is None or valid is None:
        z0 = torch.zeros_like(fallback_z)
        b0 = torch.zeros(n, dtype=torch.bool, device=dev)
        if return_slope:
            return fallback_z, z0, b0, "fallback", z0, z0, b0
        return fallback_z, z0, b0, "fallback"

    z_max, z_span, inner_wall_clip = _filter_wall_rays_from_hits(hits_z, valid, fallback_z, inner_count=5)
    if return_slope:
        slope_gx, slope_gy, is_slope = _extract_local_slope_from_hits(hits_z, valid)
        return z_max, z_span, inner_wall_clip, method, slope_gx, slope_gy, is_slope
    return z_max, z_span, inner_wall_clip, method


def _query_footprint_max_ground_z(env, xy: torch.Tensor, fallback_z: torch.Tensor) -> torch.Tensor:
    z_max, _, _, _ = _query_footprint_ground_stats(env, xy, fallback_z)
    return z_max


def _joint_bounds_tensors(robot, device, dtype):
    key = (tuple(robot.joint_names), device, dtype)
    cache = getattr(robot, "_recovery_joint_bounds_cache", None)
    if cache is not None and cache[0] == key:
        return cache[1], cache[2], cache[3], cache[4]
    lo = []
    hi = []
    default_q = []
    prone_q = []
    for name in robot.joint_names:
        default_q.append(float(POSE[name]))
        prone_q.append(float(RECOVERY_PRONE_COLLAPSE_POSE[name]))
        if name in RECOVERY_LEG_TARGET_BOUNDS:
            l_v, u_v = RECOVERY_LEG_TARGET_BOUNDS[name]
            lo.append(float(l_v))
            hi.append(float(u_v))
        else:
            lo.append(-3.14)
            hi.append(3.14)
    out = (
        torch.tensor(lo, device=device, dtype=dtype),
        torch.tensor(hi, device=device, dtype=dtype),
        torch.tensor(default_q, device=device, dtype=dtype),
        torch.tensor(prone_q, device=device, dtype=dtype),
    )
    robot._recovery_joint_bounds_cache = (key, *out)
    return out


def _scissor_pose_tensors(robot, device, dtype):
    key = (tuple(robot.joint_names), device, dtype)
    cache = getattr(robot, "_recovery_scissor_pose_cache", None)
    if cache is not None and cache[0] == key:
        return cache[1], cache[2]
    q_r = torch.tensor([float(RECOVERY_SCISSOR_RIGHT_POSE[name]) for name in robot.joint_names], device=device, dtype=dtype)
    q_l = torch.tensor([float(RECOVERY_SCISSOR_LEFT_POSE[name]) for name in robot.joint_names], device=device, dtype=dtype)
    robot._recovery_scissor_pose_cache = (key, q_r, q_l)
    return q_r, q_l


def reset_recovery_full_pose(
    env,
    env_ids,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    num_steps_per_iter: int = 24,
    fixed_pose_mode: str | None = None,
    pose_profile: str = "all_pose",
):
    """Spawn physically collision-free fallen poses across ALL orientations and ALL terrains.

    Pose strata (smoothly ramping hard-fall fraction from 55% -> 80% over iter 0..400):
      - Supine (upside-down on back, incl. 12% dead-center |roll - pi| < 0.03 rad symmetry-breaking)
      - Left / Right side-lying (|roll| ~ 90 deg, bottom legs pinned & top legs extended/tucked)
      - Prone / collapsed / splayed / tangled legs (|roll| < 32 deg)
      - Extreme pitch / nose-down / tail-down / dynamic mid-tumble drops (+residual linear/angular vel)

    Terrain placement:
      - Samples across the entire 8x8 m tile (70% radius 1.1..2.8 m directly onto stairs/slopes/boxes,
        30% radius 0.0..1.1 m on platforms/edges) and raycasts the exact 5-point footprint max Z on GPU.
    """
    ids = env_indices(env_ids, env.num_envs, env.device)
    if not len(ids):
        return

    robot = env.scene[asset_cfg.name]
    dev = env.device
    dtype = robot.data.root_pos_w.torch.dtype
    n = len(ids)

    if not hasattr(env, "_recovery_init_xy"):
        env._recovery_init_xy = torch.zeros((env.num_envs, 2), device=dev, dtype=dtype)
        env._recovery_init_cat = torch.zeros(env.num_envs, device=dev, dtype=torch.long)
        env._recovery_prev_theta = torch.zeros(env.num_envs, device=dev, dtype=dtype)
        env._recovery_upright_streak = torch.zeros(env.num_envs, device=dev, dtype=torch.long)
        env._recovery_ever_succeeded = torch.zeros(env.num_envs, device=dev, dtype=torch.bool)
        env._recovery_last_success = torch.zeros(env.num_envs, device=dev, dtype=torch.bool)

    current_it = float(env.common_step_counter) / float(max(1, num_steps_per_iter))
    p_hard = hard_pose_probability(current_it)

    # 1. Sample XY using Chebyshev square-ring [1.10, 2.75] m (80%) so robots land STRICTLY on
    #    actual stairs, slope faces, curbs, walled corridors/L-corners, discrete boxes & rough rocks,
    #    with vectorized wall-clip rejection so ZERO robots ever spawn on top of or intersecting 0.75 m walls!
    origins = env.scene.env_origins[ids].to(device=dev, dtype=dtype)

    def _sample_tile_xy(count: int) -> torch.Tensor:
        on_feat = torch.rand(count, device=dev) < 0.80
        maj = 1.10 + torch.rand(count, device=dev, dtype=dtype) * 1.65
        minr = (torch.rand(count, device=dev, dtype=dtype) * 2.0 - 1.0) * maj
        sgn_v = torch.where(torch.rand(count, device=dev) < 0.5, 1.0, -1.0).to(dtype=dtype)
        swap = torch.rand(count, device=dev) < 0.5
        dx_o = torch.where(swap, minr, sgn_v * maj)
        dy_o = torch.where(swap, sgn_v * maj, minr)
        dx_i = (torch.rand(count, device=dev, dtype=dtype) * 2.0 - 1.0) * 1.10
        dy_i = (torch.rand(count, device=dev, dtype=dtype) * 2.0 - 1.0) * 1.10
        return torch.stack((torch.where(on_feat, dx_o, dx_i), torch.where(on_feat, dy_o, dy_i)), dim=-1)

    xy = origins[:, :2] + _sample_tile_xy(n)
    z_ground, z_span, wall_clip, ray_method, slope_gx, slope_gy, is_slope = _query_footprint_ground_stats(
        env, xy, origins[:, 2], return_slope=True
    )
    wall_resamples = int(wall_clip.sum().item()) if wall_clip.any() else 0
    for _pass in range(3):
        if not wall_clip.any():
            break
        bad_idx = torch.nonzero(wall_clip, as_tuple=False).squeeze(-1)
        xy_try = origins[bad_idx, :2] + _sample_tile_xy(len(bad_idx))
        zg_t, zs_t, wc_t, _, gx_t, gy_t, sl_t = _query_footprint_ground_stats(
            env, xy_try, origins[bad_idx, 2], return_slope=True
        )
        xy[bad_idx] = xy_try
        z_ground[bad_idx] = zg_t
        z_span[bad_idx] = zs_t
        wall_clip[bad_idx] = wc_t
        slope_gx[bad_idx] = gx_t
        slope_gy[bad_idx] = gy_t
        is_slope[bad_idx] = sl_t
    if wall_clip.any():
        # Final guarantee: snap any remaining wall-clipping env cleanly to open cross-corridor center (origin)
        bad_idx = torch.nonzero(wall_clip, as_tuple=False).squeeze(-1)
        xy[bad_idx] = origins[bad_idx, :2]
        zg_t, zs_t, wc_t, _, gx_t, gy_t, sl_t = _query_footprint_ground_stats(
            env, xy[bad_idx], origins[bad_idx, 2], return_slope=True
        )
        z_ground[bad_idx] = zg_t
        z_span[bad_idx] = zs_t
        wall_clip[bad_idx] = wc_t
        slope_gx[bad_idx] = gx_t
        slope_gy[bad_idx] = gy_t
        is_slope[bad_idx] = sl_t

    # Loud one-time reset coordinate audit so silent fallback or wall-top spawns can NEVER go unnoticed!
    if n >= 64 and not getattr(env, "_recovery_reset_audited", False):
        dz = z_ground - origins[:, 2]
        moved_pct = float((dz.abs() > 0.05).float().mean().item()) * 100.0
        uneven_pct = float((z_span > 0.05).float().mean().item()) * 100.0
        rem_wall = int(wall_clip.sum().item())
        print(
            f"[RECOVERY RESET AUDIT] method={ray_method} n={n} "
            f"|z_ground-orig_z|>5cm={moved_pct:.1f}% dz=[{float(dz.min().item()):+.2f},{float(dz.max().item()):+.2f}]m "
            f"footprint_span>5cm={uneven_pct:.1f}% wall_resampled={wall_resamples} wall_rem={rem_wall}",
            flush=True,
        )
        env._recovery_reset_audited = True
        if ray_method == "fallback" and getattr(getattr(env.scene, "terrain", None), "cfg", None) is not None:
            if getattr(env.scene.terrain.cfg, "terrain_type", None) == "generator":
                raise RuntimeError(
                    "Recovery reset terrain height query fell back to env_origins[:, 2] on generator terrain! "
                    "Refusing to spawn robots underground/mid-air."
                )

    # 2. Sample stratified continuous-roll fallen pose category (ZERO roll-angle gaps from 0 to 180 deg!)
    # Category indices: 0=prone (0..35 deg), 1=bridge (35..75 deg), 2=side (75..115 deg),
    #                   3=supine (115..180 deg, incl. dead-center 180 deg), 4=extreme-pitch/tumble
    if fixed_pose_mode == "prone":
        cat = torch.zeros(n, device=dev, dtype=torch.long)
    elif fixed_pose_mode == "bridge":
        cat = torch.ones(n, device=dev, dtype=torch.long)
    elif fixed_pose_mode == "side":
        cat = torch.full((n,), 2, device=dev, dtype=torch.long)
    elif fixed_pose_mode == "supine":
        cat = torch.full((n,), 3, device=dev, dtype=torch.long)
    elif fixed_pose_mode == "tumble":
        cat = torch.full((n,), 4, device=dev, dtype=torch.long)
    elif pose_profile == "stage1_supine":
        # Stage-1 unbroken stepping-stone chain: 15% prone (0..35) -> 20% bridge (35..75) -> 25% side (75..115) -> 40% supine (115..180)
        # Preserves PPO's backward bootstrap (prone -> bridge -> side -> supine) while delivering ~10x flat-back dead_flat density!
        u = torch.rand(n, device=dev)
        cat = torch.where(
            u < 0.15,
            0,
            torch.where(u < 0.35, 1, torch.where(u < 0.60, 2, 3)),
        ).to(torch.long)
    elif pose_profile == "polish_balanced":
        # Stage-2 anti-forgetting mix: preserves 40% supine alongside full prone/bridge/side/tumble all-terrain coverage
        u = torch.rand(n, device=dev)
        cat = torch.where(
            u < 0.12,
            0,
            torch.where(u < 0.27, 1, torch.where(u < 0.50, 2, torch.where(u < 0.90, 3, 4))),
        ).to(torch.long)
    else:
        u = torch.rand(n, device=dev)
        p_prone = 1.0 - p_hard
        # Split p_hard into 20% bridge, 28% side, 38% supine (dense fully-inverted coverage), 14% extreme-pitch/tumble
        t_bridge = p_prone + 0.20 * p_hard
        t_side = t_bridge + 0.28 * p_hard
        t_sup = t_side + 0.38 * p_hard
        cat = torch.where(
            u < p_prone,
            0,
            torch.where(u < t_bridge, 1, torch.where(u < t_side, 2, torch.where(u < t_sup, 3, 4))),
        ).to(torch.long)

    yaw = (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * math.pi
    roll = torch.zeros(n, device=dev, dtype=dtype)
    pitch = torch.zeros(n, device=dev, dtype=dtype)
    clearance = torch.full((n,), 0.30, device=dev, dtype=dtype)
    side_sign = torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0).to(dtype=dtype)

    # Cat 0: Prone / collapsed / sprawled (|roll| in [0, 35 deg])
    m0 = cat == 0
    roll = torch.where(m0, (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * math.radians(35.0), roll)
    pitch = torch.where(m0, (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * math.radians(26.0), pitch)
    clearance = torch.where(m0, 0.30 + torch.rand(n, device=dev, dtype=dtype) * 0.12, clearance)

    # Cat 1: Bridge roll (|roll| in [35, 75 deg]) — closes the prone-to-side bootstrap gap
    m1 = cat == 1
    roll = torch.where(
        m1,
        side_sign * (math.radians(35.0) + torch.rand(n, device=dev, dtype=dtype) * math.radians(40.0)),
        roll,
    )
    pitch = torch.where(m1, (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * math.radians(25.0), pitch)
    clearance = torch.where(m1, 0.34 + torch.rand(n, device=dev, dtype=dtype) * 0.10, clearance)

    # Cat 2: Left / Right side-lying (|roll| in [75, 115 deg])
    m2 = cat == 2
    roll = torch.where(
        m2,
        side_sign * (math.radians(75.0) + torch.rand(n, device=dev, dtype=dtype) * math.radians(40.0)),
        roll,
    )
    pitch = torch.where(m2, (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * math.radians(24.0), pitch)
    clearance = torch.where(m2, 0.36 + torch.rand(n, device=dev, dtype=dtype) * 0.10, clearance)

    # Cat 3: Supine (|roll| in [115, 180 deg], incl. real-robot dead-flat 180 deg backplate rests on flat-back URDF!)
    m3 = cat == 3
    if pose_profile == "stage1_supine":
        static_prob = torch.where(z_span >= 0.05, 0.55, 0.60)
        dead_flat_prob = 0.60
        zero_leg_prob = 0.35
    else:
        static_prob = torch.where(z_span >= 0.05, 0.55, 0.45)
        dead_flat_prob = 0.50
        zero_leg_prob = 0.25
    static_flat = m3 & (torch.rand(n, device=dev) < static_prob)
    # High-density flat-ground static supine strictly dead-flat (|roll| in [177, 180] deg, |pitch| <= 3 deg,
    # flush clearance 0.175..0.205 m directly on base_link z=+0.158 m flat top, zero initial velocity!)
    dead_flat = static_flat & (z_span < 0.05) & (torch.rand(n, device=dev) < dead_flat_prob)
    dead_center = (~static_flat) & (torch.rand(n, device=dev) < 0.25)
    sup_mag = torch.where(
        dead_flat,
        math.pi - torch.rand(n, device=dev, dtype=dtype) * math.radians(3.0),
        torch.where(
            static_flat,
            math.radians(150.0) + torch.rand(n, device=dev, dtype=dtype) * math.radians(30.0),
            torch.where(
                dead_center,
                math.pi - torch.rand(n, device=dev, dtype=dtype) * math.radians(5.0),
                math.radians(115.0) + torch.rand(n, device=dev, dtype=dtype) * math.radians(65.0),
            ),
        ),
    )
    roll = torch.where(m3, side_sign * sup_mag, roll)
    pitch = torch.where(
        dead_flat,
        (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * math.radians(3.0),
        torch.where(
            static_flat,
            (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * math.radians(12.0),
            torch.where(m3, (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * math.radians(22.0), pitch),
        ),
    )
    clearance = torch.where(
        dead_flat,
        0.175 + torch.rand(n, device=dev, dtype=dtype) * 0.030,  # Flush on flat backplate (base_link top z=0.158 m)
        torch.where(
            static_flat,
            torch.where(
                z_span >= 0.06,
                0.28 + torch.rand(n, device=dev, dtype=dtype) * 0.06,  # Safe clear settle onto stairs/curbs/boxes
                0.20 + torch.rand(n, device=dev, dtype=dtype) * 0.04,  # Resting flush on flat back shell (no lidar2)
            ),
            torch.where(m3, 0.38 + torch.rand(n, device=dev, dtype=dtype) * 0.10, clearance),
        ),
    )

    # Cat 4: Extreme pitch / nose-down / tail-down / full SO(3) tumble
    m4 = cat == 4
    pitch_sign = torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0).to(dtype=dtype)
    roll = torch.where(m4, (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * math.pi, roll)
    pitch = torch.where(m4, pitch_sign * (math.radians(38.0) + torch.rand(n, device=dev, dtype=dtype) * math.radians(40.0)), pitch)
    clearance = torch.where(m4, 0.52 + torch.rand(n, device=dev, dtype=dtype) * 0.16, clearance)

    # 3. Slope-aligned longitudinal supine (yaw=0/180) & cross-slope side-lying (roll=+-92, yaw=0/180/+-90) injection
    #    on 10..32 deg planar slopes (65% density, biased toward hard downhill yaw=180 & cross-slope +-90 orientations!)
    slope_align_mask = is_slope & (m2 | m3) & (torch.rand(n, device=dev) < 0.65)
    is_dynamic = (m4 | (torch.rand(n, device=dev) < 0.30)) & (~static_flat) & (~slope_align_mask)
    extra_drop = torch.where(is_dynamic & (~m4), 0.14 + torch.rand(n, device=dev, dtype=dtype) * 0.24, torch.zeros_like(clearance))
    slope_clr = torch.where(m3, 0.22 + torch.rand(n, device=dev, dtype=dtype) * 0.04, 0.30 + torch.rand(n, device=dev, dtype=dtype) * 0.05)
    eff_clearance = torch.where(slope_align_mask, slope_clr, clearance)
    pos_z = z_ground + eff_clearance + extra_drop

    quat = quat_from_euler_xyz(roll, pitch, yaw)
    if slope_align_mask.any():
        # Hard-biased cardinal slope headings: 25% nose uphill (0), 35% nose downhill (180), 40% cross-slope (+-90) + +-10 deg jitter
        hy = torch.rand(n, device=dev)
        yaw_card = torch.where(
            hy < 0.25,
            torch.zeros(n, device=dev, dtype=dtype),
            torch.where(
                hy < 0.60,
                torch.full((n,), math.pi, device=dev, dtype=dtype),
                side_sign * (0.5 * math.pi),
            ),
        )
        loc_yaw = yaw_card + (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * math.radians(10.0)
        loc_roll = torch.where(
            m3,
            side_sign * (math.pi - torch.rand(n, device=dev, dtype=dtype) * math.radians(4.0)),
            side_sign * (math.radians(92.0) + (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * math.radians(8.0)),
        )
        loc_pitch = (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * math.radians(3.0)
        q_slope_aligned = compute_slope_aligned_quat(slope_gx, slope_gy, loc_roll, loc_pitch, loc_yaw)
        quat = torch.where(slope_align_mask.unsqueeze(-1), q_slope_aligned, quat)
    root_pose = torch.cat((xy, pos_z.unsqueeze(-1), quat), dim=-1)

    root_vel = torch.zeros((n, 6), device=dev, dtype=dtype)
    dyn_lin = (torch.rand((n, 3), device=dev, dtype=dtype) * 2.0 - 1.0) * torch.tensor([0.55, 0.55, 0.25], device=dev, dtype=dtype)
    dyn_ang = (torch.rand((n, 3), device=dev, dtype=dtype) * 2.0 - 1.0) * 1.8
    root_vel[:, :3] = torch.where(is_dynamic.unsqueeze(-1), dyn_lin, root_vel[:, :3])
    root_vel[:, 3:6] = torch.where(is_dynamic.unsqueeze(-1), dyn_ang, root_vel[:, 3:6])

    # 4. Sample diverse valid joint configurations strictly inside hardware-safe limits
    q_lo, q_hi, q_default, q_prone = _joint_bounds_tensors(robot, dev, dtype)
    # 40% wide uniform random tangled legs, 35% perturbed collapsed/tucked pose, 25% perturbed standing pose
    ju = torch.rand(n, device=dev)
    margin = torch.where((q_hi - q_lo) > 1.0, 0.20, 0.04)
    q_rand = (q_lo + margin) + torch.rand((n, len(q_lo)), device=dev, dtype=dtype) * ((q_hi - q_lo) - 2.0 * margin).clamp_min(0.01)
    q_col = (q_prone.unsqueeze(0) + (torch.rand((n, len(q_lo)), device=dev, dtype=dtype) * 2.0 - 1.0) * 0.45).clamp(q_lo + 0.03, q_hi - 0.03)
    q_def = (q_default.unsqueeze(0) + (torch.rand((n, len(q_lo)), device=dev, dtype=dtype) * 2.0 - 1.0) * 0.55).clamp(q_lo + 0.03, q_hi - 0.03)
    q_init = torch.where((ju < 0.40).unsqueeze(-1), q_rand, torch.where((ju < 0.75).unsqueeze(-1), q_col, q_def))
    # Real-robot flat-back test coverage: 25-35% of dead_flat resets start with near-zero/relaxed legs (q ~ 0 +- 0.18)
    # matching a powered-off dog3 placed flat upside-down on the floor before Recovery.Start.
    zero_leg_mask = dead_flat & (torch.rand(n, device=dev) < zero_leg_prob)
    if zero_leg_mask.any():
        q_zero = ((torch.rand((n, len(q_lo)), device=dev, dtype=dtype) * 2.0 - 1.0) * 0.18).clamp(
            q_lo + 0.03, q_hi - 0.03
        )
        q_init = torch.where(zero_leg_mask.unsqueeze(-1), q_zero, q_init)
    # Anti-forgetting: 25% of supine resets explicitly start in pre-crossed ipsilateral shin tangles (50/50 R/L)
    # so PPO continuously practices clean leg uncrossing through 3,000+ iters (prevents late-stage #4/#5/#66 drift).
    scissor_mask = m3 & (~zero_leg_mask) & (torch.rand(n, device=dev) < 0.25)
    if scissor_mask.any():
        q_sc_r, q_sc_l = _scissor_pose_tensors(robot, dev, dtype)
        use_r = (torch.rand(n, device=dev) < 0.50).unsqueeze(-1)
        q_sc_base = torch.where(use_r, q_sc_r.unsqueeze(0), q_sc_l.unsqueeze(0))
        hip_mask = torch.tensor([name.endswith("_hip_joint") for name in robot.joint_names], device=dev)
        jitter_scale = torch.where(hip_mask, 0.12, 0.28).to(dtype=dtype).unsqueeze(0)
        q_sc = (q_sc_base + (torch.rand((n, len(q_lo)), device=dev, dtype=dtype) * 2.0 - 1.0) * jitter_scale).clamp(
            q_lo + 0.05, q_hi - 0.05
        )
        q_init = torch.where(scissor_mask.unsqueeze(-1), q_sc, q_init)
    # Zero wheel initial angles (continuous joints)
    wheel_mask = torch.tensor([name.endswith("_foot_joint") for name in robot.joint_names], device=dev)
    q_init = torch.where(wheel_mask.unsqueeze(0), torch.zeros_like(q_init), q_init)

    dq_init = torch.zeros_like(q_init)
    dq_dyn = (torch.rand_like(q_init) * 2.0 - 1.0) * 1.5
    dq_init = torch.where(is_dynamic.unsqueeze(-1), dq_dyn, dq_init)

    robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=ids)
    robot.write_joint_state_to_sim_index(position=q_init, velocity=dq_init, env_ids=ids)

    # Track per-episode fall origin, category & reset upright streak counters (exact tilt from final quat!)
    env._recovery_init_xy[ids] = xy
    env._recovery_init_cat[ids] = cat
    neg_gz_init = (1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())).clamp(-0.9999, 0.9999)
    env._recovery_prev_theta[ids] = torch.acos(neg_gz_init)
    env._recovery_upright_streak[ids] = 0
    env._recovery_ever_succeeded[ids] = False


def push_upright_recovery_robots(
    env,
    env_ids,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    lin_vel_range: tuple[float, float] = RECOVERY_PUSH_LIN_VEL_RANGE,
    ang_vel_range: tuple[float, float] = RECOVERY_PUSH_ANG_VEL_RANGE,
):
    """Apply gentle external perturbation ONLY to robots already upright (tests post-stand stability)."""
    ids = env_indices(env_ids, env.num_envs, env.device)
    if not len(ids):
        return
    robot = env.scene[asset_cfg.name]
    neg_gz = -robot.data.projected_gravity_b.torch[ids, 2]
    upright_mask = (neg_gz > 0.85) & (env.episode_length_buf[ids] > 180)
    active = ids[upright_mask]
    if not len(active):
        return
    vel = robot.data.root_vel_w.torch[active].clone()
    lo_l, hi_l = float(lin_vel_range[0]), float(lin_vel_range[1])
    lo_a, hi_a = float(ang_vel_range[0]), float(ang_vel_range[1])
    vel[:, :2] += lo_l + torch.rand((len(active), 2), device=env.device, dtype=vel.dtype) * (hi_l - lo_l)
    vel[:, 3:6] += lo_a + torch.rand((len(active), 3), device=env.device, dtype=vel.dtype) * (hi_a - lo_a)
    robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=active)


def _actuator_leg_groups(robot, act) -> list[list[int]]:
    """Map actuator local column indices into [FR, FL, RR, RL] 3-joint groups regardless of USD joint ordering."""
    names = getattr(act, "joint_names", None)
    if names is None:
        j_idx = getattr(act, "joint_indices", None)
        if isinstance(j_idx, slice):
            names = list(robot.joint_names[j_idx])
        elif j_idx is not None:
            names = [robot.joint_names[int(i)] for i in j_idx]
        else:
            names = [n for n in robot.joint_names if not n.endswith("_foot_joint")]
    groups: list[list[int]] = []
    for prefix in ("fr_", "fl_", "rr_", "rl_"):
        cols = [col for col, name in enumerate(names) if str(name).startswith(prefix)]
        if cols:
            groups.append(cols)
    return groups


def randomize_recovery_effort_and_faults(
    env,
    env_ids,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    leg_scale_range: tuple[float, float] = RECOVERY_EFFORT_SCALE_LEG_RANGE,
    wheel_scale_range: tuple[float, float] = RECOVERY_EFFORT_SCALE_WHEEL_RANGE,
    single_leg_fault_prob: float = RECOVERY_SINGLE_LEG_FAULT_PROB,
    dead_leg_fraction: float = 0.0,
    crippled_scale_range: tuple[float, float] = (0.18, 0.45),
):
    """Per-episode battery sag + emergency single-leg fault DR (0 Nm dead leg & 8-30% crippled leg)."""
    ids = env_indices(env_ids, env.num_envs, env.device)
    if not len(ids):
        return
    robot = env.scene[asset_cfg.name]
    n = len(ids)

    # 1. Leg actuators: uniform voltage-sag scale + occasional single-leg emergency power loss
    leg_act = robot.actuators.get("legs")
    if leg_act is not None:
        lo, hi = float(leg_scale_range[0]), float(leg_scale_range[1])
        base_scale = lo + torch.rand((n, 1), device=env.device) * (hi - lo)
        # Build per-joint multiplier tensor (N, num_leg_joints)
        num_leg_j = None
        for attr in ("effort_limit", "saturation_effort"):
            v = getattr(leg_act, attr, None)
            if isinstance(v, torch.Tensor) and v.ndim == 2 and v.shape[0] == env.num_envs:
                num_leg_j = v.shape[1]
                break
        if num_leg_j is not None:
            scale_mat = base_scale.expand(n, num_leg_j).clone()
            if float(single_leg_fault_prob) > 0.0:
                groups = _actuator_leg_groups(robot, leg_act)
                if groups:
                    fault_mask = torch.rand(n, device=env.device) < float(single_leg_fault_prob)
                    if fault_mask.any():
                        f_rows = torch.nonzero(fault_mask, as_tuple=False).squeeze(-1)
                        leg_pick = torch.randint(0, len(groups), (len(f_rows),), device=env.device)
                        is_dead = torch.rand(len(f_rows), device=env.device) < float(dead_leg_fraction)
                        c_lo, c_hi = float(crippled_scale_range[0]), float(crippled_scale_range[1])
                        crip = c_lo + torch.rand(len(f_rows), device=env.device) * (c_hi - c_lo)
                        f_scale = torch.where(is_dead, torch.zeros_like(crip), crip)
                        for g_idx, cols in enumerate(groups):
                            sel = f_rows[leg_pick == g_idx]
                            if len(sel):
                                sel_s = f_scale[leg_pick == g_idx].unsqueeze(-1)
                                for c in cols:
                                    scale_mat[sel, c] = sel_s.squeeze(-1)
            for attr in ("effort_limit", "saturation_effort"):
                val = getattr(leg_act, attr, None)
                if isinstance(val, torch.Tensor) and val.ndim == 2 and val.shape[0] == env.num_envs:
                    cache_key = f"_rec_default_legs_{attr}"
                    default = getattr(env, cache_key, None)
                    if default is None:
                        default = val.clone()
                        setattr(env, cache_key, default)
                    val[ids] = default[ids] * scale_mat.to(dtype=val.dtype)

    # 2. Wheel actuators: safe low-torque range + Newton backend sync
    whl_act = robot.actuators.get("wheels")
    if whl_act is not None:
        lo, hi = float(wheel_scale_range[0]), float(wheel_scale_range[1])
        w_scale = lo + torch.rand((n, 1), device=env.device) * (hi - lo)
        for attr in ("effort_limit", "saturation_effort"):
            val = getattr(whl_act, attr, None)
            if isinstance(val, torch.Tensor) and val.ndim == 2 and val.shape[0] == env.num_envs:
                cache_key = f"_rec_default_wheels_{attr}"
                default = getattr(env, cache_key, None)
                if default is None:
                    default = val.clone()
                    setattr(env, cache_key, default)
                val[ids] = default[ids] * w_scale.to(dtype=val.dtype)
        if hasattr(robot, "write_joint_effort_limit_to_sim"):
            lim = getattr(whl_act, "effort_limit", None)
            if isinstance(lim, torch.Tensor) and lim.ndim == 2:
                robot.write_joint_effort_limit_to_sim(lim[ids], joint_ids=whl_act.joint_indices, env_ids=ids)


def randomize_recovery_wheel_gains(
    env,
    env_ids,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    normal_damping_scale_range: tuple[float, float] = RECOVERY_WHEEL_KD_RANGE,
    locked_wheel_prob: float = RECOVERY_LOCKED_WHEEL_PROB,
    locked_damping_scale_range: tuple[float, float] = (1.50, 2.20),
    asym_wheel_prob: float = 0.0,
    asym_damping_scale_range: tuple[float, float] = (2.40, 4.20),
):
    """Startup wheel damping DR: normal slope-braking kd, locked-brake kd, plus optional asymmetric left/right muddy drag."""
    ids = env_indices(env_ids, env.num_envs, env.device)
    if not len(ids):
        return
    robot = env.scene[asset_cfg.name]
    whl_act = robot.actuators.get("wheels")
    if whl_act is None:
        return
    damp = getattr(whl_act, "damping", None)
    if not isinstance(damp, torch.Tensor) or damp.ndim != 2 or damp.shape[0] != env.num_envs:
        return
    cache_key = "_rec_default_wheels_damping"
    default = getattr(env, cache_key, None)
    if default is None:
        default = damp.clone()
        setattr(env, cache_key, default)
    n = len(ids)
    n_lo, n_hi = float(normal_damping_scale_range[0]), float(normal_damping_scale_range[1])
    l_lo, l_hi = float(locked_damping_scale_range[0]), float(locked_damping_scale_range[1])
    norm_s = n_lo + torch.rand((n, 1), device=env.device, dtype=damp.dtype) * (n_hi - n_lo)
    lock_s = l_lo + torch.rand((n, 1), device=env.device, dtype=damp.dtype) * (l_hi - l_lo)
    u = torch.rand((n, 1), device=env.device)
    is_locked = u < float(locked_wheel_prob)
    scale = torch.where(is_locked, lock_s, norm_s).expand(n, damp.shape[1]).clone()
    if float(asym_wheel_prob) > 0.0 and damp.shape[1] == 4:
        a_lo, a_hi = float(asym_damping_scale_range[0]), float(asym_damping_scale_range[1])
        is_asym = (~is_locked) & (u < float(locked_wheel_prob) + float(asym_wheel_prob))
        asym_s = a_lo + torch.rand((n, 1), device=env.device, dtype=damp.dtype) * (a_hi - a_lo)
        muddy_left = torch.rand((n, 1), device=env.device) < 0.5
        # Wheel order in JOINTS[12:]: [FR(0), FL(1), RR(2), RL(3)] -> right=[0,2], left=[1,3]
        side_mask = torch.cat((~muddy_left, muddy_left, ~muddy_left, muddy_left), dim=1)
        scale = torch.where(is_asym & side_mask, asym_s.expand(n, 4), scale)
    damp[ids] = default[ids] * scale
    if hasattr(robot, "write_joint_damping_to_sim"):
        robot.write_joint_damping_to_sim(damp[ids], joint_ids=whl_act.joint_indices, env_ids=ids)
