"""All-pose, all-terrain fallen-state initialization & upright perturbation pushes for Thunder-Recovery-v0."""
from __future__ import annotations

import math
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_from_euler_xyz

from thunder_lab3.assets.contract import POSE
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS
from thunder_lab3.tasks.thunder.mdp.terms import env_indices
from ..config import (
    RECOVERY_LEG_TARGET_BOUNDS,
    RECOVERY_PRONE_COLLAPSE_POSE,
    RECOVERY_PUSH_ANG_VEL_RANGE,
    RECOVERY_PUSH_LIN_VEL_RANGE,
    RECOVERY_SCISSOR_LEFT_POSE,
    RECOVERY_SCISSOR_RIGHT_POSE,
    hard_pose_probability,
)


def _query_footprint_ground_stats(
    env, xy: torch.Tensor, fallback_z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Query exact 9-point footprint max terrain height & height span on GPU (Newton BVH primary, Warp mesh fallback)."""
    n = xy.shape[0]
    dev = xy.device
    dtype = xy.dtype
    offsets = torch.tensor(
        [
            [0.0, 0.0],
            [0.50, 0.0], [-0.50, 0.0],
            [0.0, 0.42], [0.0, -0.42],
            [0.44, 0.34], [0.44, -0.34],
            [-0.44, 0.34], [-0.44, -0.34],
        ],
        device=dev,
        dtype=dtype,
    )
    pts_xy = xy.unsqueeze(1) + offsets.unsqueeze(0)  # (N, 9, 2)
    z_start = 20.0
    starts = torch.cat((pts_xy, torch.full((n, 9, 1), z_start, device=dev, dtype=dtype)), dim=-1)
    dirs = torch.tensor([0.0, 0.0, -1.0], device=dev, dtype=dtype).view(1, 1, 3).expand(n, 9, 3).contiguous()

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
                dist_t = wp.to_torch(out_dist).reshape(n, 9).to(dtype=dtype)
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
                hits_z = hits.reshape(n, 9, 3)[..., 2]
                valid = torch.isfinite(hits_z)
                method = "warp_mesh"
        except Exception:
            pass

    if hits_z is None or valid is None:
        return fallback_z, torch.zeros_like(fallback_z), "fallback"

    safe_hi = torch.where(valid, hits_z, torch.full_like(hits_z, -1.0e6))
    safe_lo = torch.where(valid, hits_z, torch.full_like(hits_z, 1.0e6))
    any_fin = valid.any(dim=1)
    z_max = torch.where(any_fin, safe_hi.amax(dim=1), fallback_z)
    z_min = torch.where(any_fin, safe_lo.amin(dim=1), fallback_z)
    z_span = torch.where(any_fin, (z_max - z_min).clamp_min(0.0), torch.zeros_like(fallback_z))
    return z_max, z_span, method


def _query_footprint_max_ground_z(env, xy: torch.Tensor, fallback_z: torch.Tensor) -> torch.Tensor:
    z_max, _, _ = _query_footprint_ground_stats(env, xy, fallback_z)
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
    #    actual stairs, slope faces, discrete boxes & rough rocks (outside the 1.6-2.0 m flat center
    #    platform and inside the 3.0 m outer border), plus 20% inner/platform-edge transitions.
    origins = env.scene.env_origins[ids].to(device=dev, dtype=dtype)
    on_feature = torch.rand(n, device=dev) < 0.80
    major = 1.10 + torch.rand(n, device=dev, dtype=dtype) * 1.65  # [1.10, 2.75] m on real features
    minor = (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * major
    sgn = torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0).to(dtype=dtype)
    swap_xy = torch.rand(n, device=dev) < 0.5
    dx_out = torch.where(swap_xy, minor, sgn * major)
    dy_out = torch.where(swap_xy, sgn * major, minor)
    dx_in = (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * 1.10
    dy_in = (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * 1.10
    dx = torch.where(on_feature, dx_out, dx_in)
    dy = torch.where(on_feature, dy_out, dy_in)
    xy = origins[:, :2] + torch.stack((dx, dy), dim=-1)
    z_ground, z_span, ray_method = _query_footprint_ground_stats(env, xy, origins[:, 2])

    # Loud one-time reset coordinate audit so silent fallback to origin_z can NEVER go unnoticed again!
    if n >= 64 and not getattr(env, "_recovery_reset_audited", False):
        dz = z_ground - origins[:, 2]
        moved_pct = float((dz.abs() > 0.05).float().mean().item()) * 100.0
        uneven_pct = float((z_span > 0.05).float().mean().item()) * 100.0
        print(
            f"[RECOVERY RESET AUDIT] method={ray_method} n={n} "
            f"|z_ground-orig_z|>5cm={moved_pct:.1f}% dz=[{float(dz.min().item()):+.2f},{float(dz.max().item()):+.2f}]m "
            f"footprint_span>5cm={uneven_pct:.1f}%",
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

    # Cat 3: Supine (|roll| in [115, 180 deg], incl. 40% static flat-on-back [150..180 deg] zero-vel ridge starts!)
    m3 = cat == 3
    static_flat = m3 & (torch.rand(n, device=dev) < 0.40)
    dead_center = (~static_flat) & (torch.rand(n, device=dev) < 0.25)
    sup_mag = torch.where(
        static_flat,
        math.radians(150.0) + torch.rand(n, device=dev, dtype=dtype) * math.radians(30.0),
        torch.where(
            dead_center,
            math.pi - torch.rand(n, device=dev, dtype=dtype) * math.radians(5.0),
            math.radians(115.0) + torch.rand(n, device=dev, dtype=dtype) * math.radians(65.0),
        ),
    )
    roll = torch.where(m3, side_sign * sup_mag, roll)
    pitch = torch.where(
        static_flat,
        (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * math.radians(12.0),
        torch.where(m3, (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * math.radians(22.0), pitch),
    )
    clearance = torch.where(
        static_flat,
        torch.where(
            z_span >= 0.06,
            0.28 + torch.rand(n, device=dev, dtype=dtype) * 0.06,  # Safe clear settle onto stairs/curbs/boxes
            0.23 + torch.rand(n, device=dev, dtype=dtype) * 0.05,  # Resting flat on flat back shell (zero drop-bounce!)
        ),
        torch.where(m3, 0.38 + torch.rand(n, device=dev, dtype=dtype) * 0.10, clearance),
    )

    # Cat 4: Extreme pitch / nose-down / tail-down / full SO(3) tumble
    m4 = cat == 4
    pitch_sign = torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0).to(dtype=dtype)
    roll = torch.where(m4, (torch.rand(n, device=dev, dtype=dtype) * 2.0 - 1.0) * math.pi, roll)
    pitch = torch.where(m4, pitch_sign * (math.radians(38.0) + torch.rand(n, device=dev, dtype=dtype) * math.radians(40.0)), pitch)
    clearance = torch.where(m4, 0.52 + torch.rand(n, device=dev, dtype=dtype) * 0.16, clearance)

    # 3. Dynamic drop / residual tumble velocity for 30% of episodes (or all Cat 4; NEVER on static_flat!)
    is_dynamic = (m4 | (torch.rand(n, device=dev) < 0.30)) & (~static_flat)
    extra_drop = torch.where(is_dynamic & (~m4), 0.14 + torch.rand(n, device=dev, dtype=dtype) * 0.24, torch.zeros_like(clearance))
    pos_z = z_ground + clearance + extra_drop

    quat = quat_from_euler_xyz(roll, pitch, yaw)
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
    # Anti-forgetting: 25% of supine resets explicitly start in pre-crossed ipsilateral shin tangles (50/50 R/L)
    # so PPO continuously practices clean leg uncrossing through 3,000+ iters (prevents late-stage #4/#5/#66 drift).
    scissor_mask = m3 & (torch.rand(n, device=dev) < 0.25)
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

    # Track per-episode fall origin, category & reset upright streak counters
    env._recovery_init_xy[ids] = xy
    env._recovery_init_cat[ids] = cat
    env._recovery_prev_theta[ids] = torch.acos((torch.cos(roll) * torch.cos(pitch)).clamp(-0.9999, 0.9999))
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
