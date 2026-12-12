"""Safety-first, all-terrain fall recovery rewards combining L2R (DS/CW + wheel-leg) & FR-Net (stability)."""
from __future__ import annotations

import math
import torch

from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, WHEEL_BODIES
try:
    from thunder_lab3.tasks.thunder.mdp.terms import _surface_normal_cos
except ModuleNotFoundError:  # pragma: no cover - local CPU unit tests without Isaac Lab
    _surface_normal_cos = None
from ..config import (
    BRAINSTEM_UPRIGHT_HOLD_STEPS,
    RECOVERY_BASE_IMPACT_THRESHOLD_N,
    RECOVERY_BODY_CONTACT_NAMES,
    RECOVERY_BODY_CONTACT_THRESHOLD_N,
    RECOVERY_COMPACT_ROLLOVER_HEIGHT_M,
    RECOVERY_HEIGHT_SCAN_DIM,
    RECOVERY_LEG_TORQUE_SOFT_LIMIT_NM,
    RECOVERY_SAFE_BASE_OMEGA_RAD_S,
    RECOVERY_SAFE_LEG_VEL_RAD_S,
    RECOVERY_TARGET_HEIGHT,
    RECOVERY_THIGH_CALF_BODY_NAMES,
    RECOVERY_WHEEL_CONTACT_THRESHOLD_N,
    RECOVERY_WHEEL_KD_NOMINAL,
    RECOVERY_WHEEL_MIN_GAP_M,
    RECOVERY_WHEEL_RADIUS_M,
    auxiliary_curriculum_weight,
    dynamic_shaping_factor,
    is_brainstem_upright,
    upright_gate,
)


def _step_cache(env) -> dict | None:
    step = getattr(env, "common_step_counter", None)
    if not isinstance(step, int):
        return None
    cache = getattr(env, "_recovery_reward_step_cache", None)
    if cache is None or cache[0] != step:
        cache = (step, {})
        env._recovery_reward_step_cache = cache
    return cache[1]


def _indices(env):
    cached = getattr(env, "_recovery_reward_indices", None)
    if cached is None:
        robot = env.scene["robot"]
        sensor = env.scene["contact_forces"]
        dev = robot.data.joint_pos.torch.device
        j_all = [robot.joint_names.index(n) for n in JOINTS]
        r_wheels = [robot.body_names.index(n) for n in WHEEL_BODIES]
        r_calves = [robot.body_names.index(n) for n in RECOVERY_THIGH_CALF_BODY_NAMES[4:]]
        s_names = list(sensor.body_names)
        s_wheels = [s_names.index(n) for n in WHEEL_BODIES]
        s_nonwheel = [s_names.index(n) for n in RECOVERY_BODY_CONTACT_NAMES]
        s_limbs = [s_names.index(n) for n in RECOVERY_BODY_CONTACT_NAMES[1:]]
        s_tc = [s_names.index(n) for n in RECOVERY_THIGH_CALF_BODY_NAMES]
        s_thighs = [s_names.index(n) for n in RECOVERY_THIGH_CALF_BODY_NAMES[:4]]
        s_base = s_names.index("base_link")
        scrape_names = ("base_link",) + tuple(RECOVERY_THIGH_CALF_BODY_NAMES)
        s_scrape = [s_names.index(n) for n in scrape_names]
        r_scrape = [robot.body_names.index(n) for n in scrape_names]
        cached = {
            "j_leg": torch.tensor(j_all[:12], dtype=torch.long, device=dev),
            "j_whl": torch.tensor(j_all[12:], dtype=torch.long, device=dev),
            "j_all": torch.tensor(j_all, dtype=torch.long, device=dev),
            "r_wheels": torch.tensor(r_wheels, dtype=torch.long, device=dev),
            "r_calves": torch.tensor(r_calves, dtype=torch.long, device=dev),
            "r_scrape": torch.tensor(r_scrape, dtype=torch.long, device=dev),
            "s_wheels": torch.tensor(s_wheels, dtype=torch.long, device=dev),
            "s_nonwheel": torch.tensor(s_nonwheel, dtype=torch.long, device=dev),
            "s_limbs": torch.tensor(s_limbs, dtype=torch.long, device=dev),
            "s_tc": torch.tensor(s_tc, dtype=torch.long, device=dev),
            "s_thighs": torch.tensor(s_thighs, dtype=torch.long, device=dev),
            "s_scrape": torch.tensor(s_scrape, dtype=torch.long, device=dev),
            "s_base": s_base,
        }
        env._recovery_reward_indices = cached
    return cached


def _estimate_wheel_torque(env, dq_whl: torch.Tensor) -> torch.Tensor:
    """Compute exact implicit-damping wheel torque clamp(kd_w * (v_tgt - dq_w), -lim, lim)."""
    robot = env.scene["robot"]
    acts = getattr(robot, "actuators", None)
    w_act = acts.get("wheels") if acts is not None and hasattr(acts, "get") else None
    kd_w = getattr(w_act, "damping", None) if w_act is not None else None
    lim_w = getattr(w_act, "effort_limit", None) if w_act is not None else None
    v_tgt = None
    am = getattr(env, "action_manager", None)
    if am is not None and hasattr(am, "get_term"):
        try:
            w_term = am.get_term("joint_vel")
            v_tgt = getattr(w_term, "_delayed_actions", None)
            if v_tgt is None:
                v_tgt = getattr(w_term, "processed_actions", None)
        except Exception:
            v_tgt = None
    if v_tgt is None:
        v_tgt = torch.zeros_like(dq_whl)
    kd = kd_w.to(device=dq_whl.device, dtype=dq_whl.dtype) if isinstance(kd_w, torch.Tensor) else float(RECOVERY_WHEEL_KD_NOMINAL)
    tau = kd * (v_tgt.to(device=dq_whl.device, dtype=dq_whl.dtype) - dq_whl)
    if isinstance(lim_w, torch.Tensor):
        lim = lim_w.to(device=dq_whl.device, dtype=dq_whl.dtype).abs()
        tau = tau.clamp(-lim, lim)
    else:
        tau = tau.clamp(-17.0, 17.0)
    return torch.nan_to_num(tau, nan=0.0, posinf=0.0, neginf=0.0)


def _shared_state(env) -> dict[str, torch.Tensor]:
    """Compute and memoize common recovery physics quantities once per control step (zero CPU sync)."""
    cache = _step_cache(env)
    if cache is not None and "state" in cache:
        return cache["state"]

    robot = env.scene["robot"]
    sensor = env.scene["contact_forces"]
    idx = _indices(env)

    grav = torch.nan_to_num(robot.data.projected_gravity_b.torch, nan=0.0, posinf=0.0, neginf=0.0)
    ang_vel = torch.nan_to_num(robot.data.root_ang_vel_b.torch, nan=0.0, posinf=0.0, neginf=0.0)
    lin_vel = torch.nan_to_num(robot.data.root_lin_vel_b.torch, nan=0.0, posinf=0.0, neginf=0.0)
    root_lin_vel_w = torch.nan_to_num(robot.data.root_lin_vel_w.torch, nan=0.0, posinf=0.0, neginf=0.0)
    root_pos = torch.nan_to_num(robot.data.root_pos_w.torch, nan=0.0, posinf=0.0, neginf=0.0)
    ugate = upright_gate(grav)

    ep_time_s = env.episode_length_buf.float() * float(getattr(env, "step_dt", 0.02))
    ds = dynamic_shaping_factor(ep_time_s)
    cur_iter = float(getattr(env, "common_step_counter", 0)) / 24.0
    cw_override = getattr(getattr(env, "cfg", None), "recovery_cw_override", None)
    cw = float(cw_override) if cw_override is not None else auxiliary_curriculum_weight(cur_iter)

    # Terrain-relative perpendicular base clearance using wall-proof RayCaster center patch + surface normal cosine
    scanner = env.scene["height_scanner"]
    hits_w = scanner.data.ray_hits_w.torch
    hits_z = hits_w[..., 2]
    finite = torch.isfinite(hits_z)
    center = RECOVERY_HEIGHT_SCAN_DIM // 2
    # Use small 3x3-like local crop around center ray (indices center-12..center+12) for robust step averaging
    local_slice = slice(max(0, center - 12), min(RECOVERY_HEIGHT_SCAN_DIM, center + 13))
    local_hits = hits_w[:, local_slice, :]
    local_z = hits_z[:, local_slice]
    local_fin = finite[:, local_slice]
    # Exclude adjacent vertical wall tops (> center_z + 0.35 m) from ground_z so standing beside a 0.75 m wall
    # reports true floor clearance (~0.46 m), while <=0.22 m stairs/curbs/slopes remain 100% included!
    center_z = torch.where(finite[:, center], hits_z[:, center], env.scene.env_origins[:, 2])
    floor_fin = local_fin & ((local_z - center_z.unsqueeze(1)) <= 0.35)
    use_fin = torch.where(floor_fin.any(dim=1, keepdim=True), floor_fin, local_fin)
    ground_z = torch.where(use_fin, local_z, 0.0).sum(dim=1) / use_fin.sum(dim=1).clamp_min(1)
    any_fin = local_fin.any(dim=1)
    ground_z = torch.where(any_fin, ground_z, env.scene.env_origins[:, 2])
    z_hi = torch.where(local_fin, local_z, torch.full_like(local_z, -1.0e6)).amax(dim=1)
    z_lo = torch.where(local_fin, local_z, torch.full_like(local_z, 1.0e6)).amin(dim=1)
    terrain_span = torch.where(any_fin, (z_hi - z_lo).clamp(0.0, 0.35), torch.zeros_like(ground_z))
    # Smooth terrain flatness gate: 1.0 on open flat floor (span<=3cm), -> 0.0 on slopes/stairs/curbs/boxes/walls
    flat_gate = torch.exp(-((terrain_span - 0.03).clamp_min(0.0) / 0.06).square())
    # Clamp wall-top rays down to ground_z when fitting local surface normal so vertical walls don't distort normal_cos
    floor_hits_z = torch.where(use_fin, local_z, ground_z.unsqueeze(1))
    floor_hits = torch.cat((local_hits[..., :2], floor_hits_z.unsqueeze(-1)), dim=-1)
    normal_cos = _surface_normal_cos(floor_hits, min_cos=math.cos(math.radians(40.0)))
    h_rel = (root_pos[:, 2] - ground_z) * normal_cos

    forces_w = torch.nan_to_num(sensor.data.net_normal_forces_w.torch, nan=0.0, posinf=0.0, neginf=0.0)
    forces_hist_raw = getattr(sensor.data, "net_normal_forces_w_history", None)
    if forces_hist_raw is not None:
        fh = getattr(forces_hist_raw, "torch", forces_hist_raw)
        peak_forces_norm = torch.linalg.vector_norm(
            torch.nan_to_num(fh, nan=0.0, posinf=0.0, neginf=0.0), dim=-1
        ).amax(dim=1)
    else:
        peak_forces_norm = torch.linalg.vector_norm(forces_w, dim=-1)
    w_forces = forces_w[:, idx["s_wheels"], :]
    w_force_norm = torch.linalg.vector_norm(w_forces, dim=-1)
    w_contact = w_force_norm > RECOVERY_WHEEL_CONTACT_THRESHOLD_N
    w_count = w_contact.sum(dim=1).float()

    init_xy = getattr(env, "_recovery_init_xy", None)
    if init_xy is None:
        xy_disp = torch.zeros(env.num_envs, device=root_pos.device, dtype=root_pos.dtype)
    else:
        xy_disp = torch.linalg.vector_norm(root_pos[:, :2] - init_xy, dim=-1)

    # Update continuous BrainStem-compliant upright streak tracker once per step (strict in-place window on slopes/stairs!)
    if hasattr(env, "_recovery_upright_streak"):
        max_xy_ok = torch.where(flat_gate > 0.5, 1.20, 1.35).to(dtype=xy_disp.dtype)
        ok_now = is_brainstem_upright(grav, ang_vel, h_rel, w_count, xy_disp, max_xy_disp=max_xy_ok)
        env._recovery_upright_streak = torch.where(ok_now, env._recovery_upright_streak + 1, torch.zeros_like(env._recovery_upright_streak))
        env._recovery_ever_succeeded |= env._recovery_upright_streak >= BRAINSTEM_UPRIGHT_HOLD_STEPS

    neg_gz = -grav[:, 2]
    theta = torch.acos(neg_gz.clamp(-0.9999, 0.9999))
    prev_theta = getattr(env, "_recovery_prev_theta", None)
    if prev_theta is None:
        theta_delta = torch.zeros_like(theta)
    else:
        theta_delta = torch.where(env.episode_length_buf <= 1, torch.zeros_like(theta), theta - prev_theta)
        prev_theta.copy_(theta)

    dq_leg = torch.nan_to_num(robot.data.joint_vel.torch[:, idx["j_leg"]], nan=0.0, posinf=0.0, neginf=0.0)
    dq_whl = torch.nan_to_num(robot.data.joint_vel.torch[:, idx["j_whl"]], nan=0.0, posinf=0.0, neginf=0.0)
    q_leg = torch.nan_to_num(robot.data.joint_pos.torch[:, idx["j_leg"]], nan=0.0, posinf=0.0, neginf=0.0)
    q_leg_def = robot.data.default_joint_pos.torch[:, idx["j_leg"]]
    pose_abs = (q_leg - q_leg_def).abs()
    pose_gate = torch.exp(-(pose_abs.mean(dim=1) / 0.14).square() - (pose_abs.amax(dim=1) / 0.30).square())

    # Track previous-step leg velocity & torso angular velocity safely across episode resets (once per step)
    ep_reset = (env.episode_length_buf <= 1).unsqueeze(-1)
    prev_dq_buf = getattr(env, "_recovery_prev_dq_leg", None)
    if prev_dq_buf is None or prev_dq_buf.shape != dq_leg.shape or prev_dq_buf.device != dq_leg.device:
        prev_dq_buf = dq_leg.clone()
        env._recovery_prev_dq_leg = prev_dq_buf
    prev_dq_leg = torch.where(ep_reset, dq_leg, prev_dq_buf)
    prev_dq_buf.copy_(dq_leg)

    prev_w_buf = getattr(env, "_recovery_prev_ang_vel", None)
    if prev_w_buf is None or prev_w_buf.shape != ang_vel.shape or prev_w_buf.device != ang_vel.device:
        prev_w_buf = ang_vel.clone()
        env._recovery_prev_ang_vel = prev_w_buf
    prev_ang_vel = torch.where(ep_reset, ang_vel, prev_w_buf)
    prev_w_buf.copy_(ang_vel)

    state = {
        "grav": grav,
        "neg_gz": neg_gz,
        "theta": theta,
        "theta_delta": theta_delta,
        "ang_vel": ang_vel,
        "prev_ang_vel": prev_ang_vel,
        "lin_vel": lin_vel,
        "root_lin_vel_w": root_lin_vel_w,
        "root_pos": root_pos,
        "ugate": ugate,
        "pose_gate": pose_gate,
        "terrain_span": terrain_span,
        "flat_gate": flat_gate,
        "ds": ds,
        "cw": cw,
        "motion_gate": cw * (0.10 + 0.90 * ds * ugate),
        "ground_z": ground_z,
        "h_rel": h_rel,
        "forces_w": forces_w,
        "peak_forces_norm": peak_forces_norm,
        "w_contact": w_contact,
        "w_count": w_count,
        "xy_disp": xy_disp,
        "q_leg": q_leg,
        "q_leg_def": q_leg_def,
        "dq_leg": dq_leg,
        "prev_dq_leg": prev_dq_leg,
        "dq_whl": dq_whl,
        "ddq_all": torch.nan_to_num(robot.data.joint_acc.torch[:, idx["j_all"]], nan=0.0, posinf=0.0, neginf=0.0),
        "tau_leg": torch.nan_to_num(robot.actuators.applied_effort.torch[:, idx["j_leg"]], nan=0.0, posinf=0.0, neginf=0.0),
        "tau_whl": _estimate_wheel_torque(env, dq_whl),
    }
    if cache is not None:
        cache["state"] = state
    return state


# ---------------------------------------------------------------------------
# 1. Task rewards: orientation, height, pose, 4-wheel support & BrainStem stillness
# ---------------------------------------------------------------------------

def upright_progress(env) -> torch.Tensor:
    """Strictly monotonic orientation progress 1 - arccos(-g_z)/pi: non-zero escape slope even at roll=180 deg!"""
    s = _shared_state(env)
    return 1.0 - s["theta"] / math.pi


def _pose_gate(s: dict[str, torch.Tensor]) -> torch.Tensor:
    pg = s.get("pose_gate")
    if pg is None:
        pose_abs = (s["q_leg"] - s["q_leg_def"]).abs()
        pg = torch.exp(-(pose_abs.mean(dim=1) / 0.14).square() - (pose_abs.amax(dim=1) / 0.30).square())
    # Flat ground demands canonical POSE before stillness reward; slopes/stairs/boxes allow adaptive leg lengths!
    fg = s.get("flat_gate", 1.0)
    return 1.0 - fg * (1.0 - pg)


def _settled_stand_gate(s: dict[str, torch.Tensor]) -> torch.Tensor:
    """Smooth 0->1 gate active ONLY once upright, lifted near standing height (>=0.40 m), and in clean POSE.

    Keeps full-strength quiet-hold torque/power/regen penalties strictly AFTER the crisp final stand-up lift!
    """
    ug = s.get("ugate", 1.0)
    h_rel = s.get("h_rel")
    h_gate = ((h_rel - 0.36) / 0.05).clamp(0.0, 1.0) if h_rel is not None else 1.0
    if "pose_gate" in s or ("q_leg" in s and "q_leg_def" in s):
        pg = _pose_gate(s)
    else:
        pg = 1.0
    return ug * h_gate * pg


def upright_rate_progress(
    env,
    rollback_penalty_scale: float = 1.0,
    active_after_step: int = 5,
    max_rate: float = 3.5,
) -> torch.Tensor:
    """Angular progress -d(theta)/dt with terrain-aware anti-rollback (3.5x on flat, 1.0x on curbs/stairs for direction reversal)."""
    s = _shared_state(env)
    dt = max(float(getattr(env, "step_dt", 0.02)), 1.0e-6)
    active = (env.episode_length_buf >= int(active_after_step)).float()
    rate = (-s["theta_delta"] / dt).clamp(-float(max_rate), float(max_rate))
    if float(rollback_penalty_scale) != 1.0:
        fg = s.get("flat_gate", 1.0)
        eff_rb = 1.0 + fg * (float(rollback_penalty_scale) - 1.0)
        rate = torch.where(rate >= 0.0, rate, eff_rb * rate)
    return active * rate


def supine_roll_kick_guide(
    env,
    max_omega: float = 2.4,
    supine_gz_min: float = 0.75,
) -> torch.Tensor:
    """Stage-1 flat-back escape guide: gentle capped |omega_x| credit strictly while inverted (g_z > 0.75, >138 deg).

    Breaks the zero-gradient dead point at 180 deg on a flat backplate without rewarding yaw spin or upright motion.
    """
    s = _shared_state(env)
    gate = ((s["grav"][:, 2] - float(supine_gz_min)) / 0.20).clamp(0.0, 1.0)
    return gate * (s["ang_vel"][:, 0].abs() / max(float(max_omega), 1.0e-4)).clamp(0.0, 1.0)


def side_to_upright_lift_guide(
    env,
    h_lo: float = 0.20,
    h_hi: float = 0.40,
    max_right_rate: float = 2.5,
) -> torch.Tensor:
    """Stage-1 side-to-upright bridge guide: directional righting rate (w_x*g_y - w_y*g_x > 0) + side torso lift.

    Strictly active across tilt ~32..99 deg (-0.15 <= -g_z <= 0.88), zero at 180 deg or once standing upright.
    """
    s = _shared_state(env)
    neg_gz = s["neg_gz"]
    in_band = ((neg_gz + 0.15) / 0.20).clamp(0.0, 1.0) * ((0.88 - neg_gz) / 0.18).clamp(0.0, 1.0)
    v_right = (
        s["ang_vel"][:, 0] * s["grav"][:, 1] - s["ang_vel"][:, 1] * s["grav"][:, 0]
    ).clamp(0.0, float(max_right_rate)) / max(float(max_right_rate), 1.0e-4)
    lift = ((s["h_rel"] - float(h_lo)) / max(float(h_hi) - float(h_lo), 1.0e-4)).clamp(0.0, 1.0)
    tilt_prog = ((neg_gz + 0.15) / 0.85).clamp(0.0, 1.0)
    return in_band * (0.55 * v_right + 0.45 * lift * tilt_prog)


def upright_sharp(
    env,
    sigma: float = 0.35,
    level_l1_weight: float = 0.0,
    level_l1_scale: float = 0.15,
    level_gauss_weight: float = 0.0,
    level_gauss_sigma: float = 0.18,
    uneven_boost: float = 0.8,
) -> torch.Tensor:
    """Strictly monotonic orientation lock peaking at g_z = -1.0 (smooth C-inf Gaussian cone avoids 0-deg cusp jitter!)."""
    s = _shared_state(env)
    err = s["grav"][:, 2] + 1.0
    rew = torch.exp(-(err * err) / (2.0 * float(sigma) * float(sigma)))
    if float(level_gauss_weight) > 0.0:
        fg = s.get("flat_gate", 1.0)
        boost = 1.0 + float(uneven_boost) * (1.0 - fg)
        sin2 = s["grav"][:, 0].square() + s["grav"][:, 1].square()
        hemi = s["neg_gz"].clamp(0.0, 1.0).square()
        rew = rew + float(level_gauss_weight) * boost * hemi * torch.exp(
            -sin2 / (2.0 * float(level_gauss_sigma) * float(level_gauss_sigma))
        )
    if float(level_l1_weight) > 0.0:
        fg = s.get("flat_gate", 1.0)
        boost = 1.0 + float(uneven_boost) * (1.0 - fg)
        tilt_xy = torch.sqrt(s["grav"][:, 0].square() + s["grav"][:, 1].square() + 1.0e-8)
        hemi = s["neg_gz"].clamp(0.0, 1.0).square()
        rew = rew + float(level_l1_weight) * boost * hemi * torch.exp(-tilt_xy / float(level_l1_scale))
    return rew


def flat_xy_tilt(env) -> torch.Tensor:
    """Upright-gated levelness penalty (g_x^2 + g_y^2): NEVER creates a potential well at supine roll=180 deg!"""
    s = _shared_state(env)
    return s["ugate"] * (s["grav"][:, 0].square() + s["grav"][:, 1].square())


def base_height_gated(
    env,
    target_height: float = RECOVERY_TARGET_HEIGHT,
    sigma: float = 0.14,
    symmetric: bool = False,
) -> torch.Tensor:
    """Upright-gated surface-normal standing height reward (symmetric mode peaks uniquely at canonical POSE height)."""
    s = _shared_state(env)
    delta = s["h_rel"] - float(target_height)
    if symmetric:
        sq = delta.square()
    else:
        err = delta.clamp(max=0.05)  # Focus strongly on reaching >= target_height
        err_pos = delta.clamp(min=0.0)
        sq = err.square() + 0.5 * err_pos.square()
    return s["ugate"] * torch.exp(-sq / (sigma * sigma))


def target_pose_gated(
    env,
    sigma_sq: float = 0.25,
    sharp_l1_scale: float | None = None,
    use_ds: bool = True,
) -> torch.Tensor:
    """Upright-gated standing POSE convergence (free early rollover, crisp immediate final stance)."""
    s = _shared_state(env)
    diff = s["q_leg"] - s["q_leg_def"]
    mse = diff.square().mean(dim=1)
    coarse = torch.exp(-mse / float(sigma_sq))
    if sharp_l1_scale is not None:
        mae = diff.abs().mean(dim=1)
        coarse = 0.5 * coarse + 0.5 * torch.exp(-mae / float(sharp_l1_scale))
    gate = s["ugate"] * s["ds"] if use_ds else s["ugate"]
    fg = s.get("flat_gate", 1.0)
    return gate * (0.15 + 0.85 * fg) * coarse


def standing_pose_error_penalty(
    env,
    uneven_floor: float = 0.0,
    hip_uneven_floor: float = 0.0,
) -> torch.Tensor:
    """Standing canonical POSE penalty (relaxes on slopes/stairs while keeping optional floor for clean Loco handover)."""
    s = _shared_state(env)
    diff = (s["q_leg"] - s["q_leg_def"]).abs()
    eps = 0.01
    l1_mean = (torch.sqrt(diff.square() + eps * eps) - eps).mean(dim=1)
    l1_max = torch.sqrt(diff.amax(dim=1).square() + eps * eps) - eps
    l2_mean = diff.square().mean(dim=1)
    fg = s.get("flat_gate", 1.0)
    uf = float(uneven_floor)
    gate = uf + (1.0 - uf) * fg if uf > 0.0 else fg
    pen = gate * (1.5 * l1_mean + 1.2 * l1_max + 2.0 * l2_mean)
    if float(hip_uneven_floor) > 0.0:
        hip_diff = diff[:, [0, 3, 6, 9]]
        hip_l1 = (torch.sqrt(hip_diff.square() + eps * eps) - eps).mean(dim=1)
        pen = pen + float(hip_uneven_floor) * (1.0 - fg) * (1.5 * hip_l1 + 2.0 * hip_diff.square().mean(dim=1))
    return s["cw"] * s["ugate"] * pen.clamp(max=2.5)


def standing_lr_symmetry_penalty(env) -> torch.Tensor:
    """Flat-ground sagittal L/R & X-stance symmetry penalty (relaxes smoothly on slopes/stairs/boxes)."""
    s = _shared_state(env)
    q = s["q_leg"]
    fr, fl, rr, rl = q[:, 0:3], q[:, 3:6], q[:, 6:9], q[:, 9:12]
    lr_err = (fr + fl).abs().mean(dim=1) + (rr + rl).abs().mean(dim=1)
    x_err = (fr - rl).abs().mean(dim=1) + (fl - rr).abs().mean(dim=1)
    fg = s.get("flat_gate", 1.0)
    return s["cw"] * fg * s["ugate"] * (lr_err + 0.5 * x_err).clamp(max=2.0)


def fallen_leg_flail_penalty(env, active_after_step: int = 8, dq_threshold: float = 3.5) -> torch.Tensor:
    """Penalizes frantic back-and-forth leg thrashing while fallen without blocking a calm 1-shot tuck-and-push."""
    s = _shared_state(env)
    active = (env.episode_length_buf >= int(active_after_step)).float()
    fallen = (1.0 - s["ugate"]).clamp(0.0, 1.0)
    ddq_leg = s["ddq_all"][:, :12]
    acc_term = (ddq_leg / 30.0).square().clamp(max=6.0).mean(dim=1)
    vel_ex = ((s["dq_leg"].abs() - float(dq_threshold)).clamp_min(0.0) / 2.5).square().clamp(max=6.0).mean(dim=1)
    act_term = torch.zeros_like(acc_term)
    am = getattr(env, "action_manager", None)
    if am is not None and hasattr(am, "action") and hasattr(am, "prev_action"):
        act_diff = am.action[:, :12] - am.prev_action[:, :12]
        act_term = act_diff.square().clamp(max=16.0).mean(dim=1)
    return active * s["cw"] * fallen * (act_term + 0.8 * acc_term + 1.5 * vel_ex).clamp(max=10.0)


def airborne_leg_flail_penalty(
    env,
    dq_threshold: float = 2.6,
    contact_threshold_n: float = 15.0,
    active_after_step: int = 8,
    l1_weight: float = 0.0,
) -> torch.Tensor:
    """Kills both fast air-whipping and slow aimless mid-air leg waving (l1_weight>0); grounded legs stay free to push."""
    s = _shared_state(env)
    idx = _indices(env)
    active = (env.episode_length_buf >= int(active_after_step)).float()
    fallen = (1.0 - s["ugate"]).clamp(0.0, 1.0)
    if "peak_forces_norm" in s:
        fn = s["peak_forces_norm"]
    else:
        fn = torch.linalg.vector_norm(s["forces_w"], dim=-1)
    # Per-leg max ground/contact force across [wheel, thigh, calf] -> (N, 4) for [FR, FL, RR, RL]
    f_whl = fn[:, idx["s_wheels"]]          # (N, 4)
    f_tc = fn[:, idx["s_tc"]]               # (N, 8): 4 thighs + 4 calves
    f_leg_max = torch.maximum(f_whl, torch.maximum(f_tc[:, :4], f_tc[:, 4:]))
    leg_airborne = (f_leg_max < float(contact_threshold_n)).float()  # (N, 4)
    j_air = leg_airborne.repeat_interleave(3, dim=1)                 # (N, 12)

    vel_ex = ((s["dq_leg"].abs() - float(dq_threshold)).clamp_min(0.0) / 2.5).square().clamp(max=8.0)
    pen = (j_air * vel_ex).sum(dim=1) / 4.0
    if float(l1_weight) > 0.0:
        eps = 0.05
        air_l1 = (torch.sqrt(s["dq_leg"].square() + eps * eps) - eps).clamp(max=8.0) / 3.0
        pen = pen + float(l1_weight) * (j_air * air_l1).sum(dim=1) / 4.0
    am = getattr(env, "action_manager", None)
    if am is not None and hasattr(am, "action") and hasattr(am, "prev_action"):
        act_diff = (am.action[:, :12] - am.prev_action[:, :12]).square().clamp(max=9.0)
        pen = pen + 0.35 * (j_air * act_diff).sum(dim=1) / 4.0
    return active * s["cw"] * fallen * pen.clamp(max=10.0)


def fallen_reversal_penalty(
    env,
    active_after_step: int = 10,
    joint_deadband: float = 0.25,
    roll_deadband: float = 0.30,
    roll_weight: float = 1.5,
    uneven_floor: float = 1.0,
) -> torch.Tensor:
    """Penalizes back-and-forth leg sign reversals and roll rocking on flat while relaxing on walls/stairs/rubble for escape."""
    s = _shared_state(env)
    active = (env.episode_length_buf >= int(active_after_step)).float()
    fallen = (1.0 - s["ugate"]).clamp(0.0, 1.0)
    prev_dq = s.get("prev_dq_leg", s["dq_leg"])
    prev_w = s.get("prev_ang_vel", s["ang_vel"])

    j_prod = -(s["dq_leg"] * prev_dq)
    j_rev_spd = torch.sqrt((j_prod - float(joint_deadband) ** 2).clamp_min(0.0))
    j_rev = (j_rev_spd / 2.0).clamp(max=3.0).mean(dim=1)

    wx = s["ang_vel"][:, 0]
    p_wx = prev_w[:, 0]
    r_prod = -(wx * p_wx)
    r_rev_spd = torch.sqrt((r_prod - float(roll_deadband) ** 2).clamp_min(0.0))
    r_mask = (s["neg_gz"] < 0.82).float()  # Only while tilted > ~35 deg (never penalizes upright roll damping)
    r_rev = r_mask * (r_rev_spd / 1.5).clamp(max=3.0)
    uf = float(uneven_floor)
    terrain_gate = (uf + (1.0 - uf) * s.get("flat_gate", 1.0)) if uf < 1.0 else 1.0
    return active * s["cw"] * terrain_gate * fallen * (j_rev + float(roll_weight) * r_rev).clamp(max=8.0)


def fallen_stall_penalty(
    env,
    min_omega: float = 0.50,
    max_neg_gz: float = 0.35,
    active_after_s: float = 0.35,
) -> torch.Tensor:
    """Eliminates static hesitation dimples (e.g. +-158..167 deg ridge) using roll/pitch rate ||omega_xy|| (ignores yaw spin)."""
    s = _shared_state(env)
    ep_time_s = env.episode_length_buf.float() * float(getattr(env, "step_dt", 0.02))
    active = ((ep_time_s >= float(active_after_s)) & (s["neg_gz"] < float(max_neg_gz))).float()
    w_xy = torch.linalg.vector_norm(s["ang_vel"][:, :2], dim=-1)
    stall = ((float(min_omega) - w_xy) / max(float(min_omega), 1.0e-6)).clamp(0.0, 1.0).square()
    return active * stall


def fallen_time_penalty(env, active_after_s: float = 0.30) -> torch.Tensor:
    """Direct time-urgency penalty while not yet upright (1 - ugate), cutting slow hesitation/re-cocking."""
    s = _shared_state(env)
    ep_time_s = env.episode_length_buf.float() * float(getattr(env, "step_dt", 0.02))
    active = (ep_time_s >= float(active_after_s)).float()
    return active * (1.0 - s["ugate"])


def four_wheel_support(env) -> torch.Tensor:
    """Rewards simultaneous 4-wheel grounding once upright."""
    s = _shared_state(env)
    return s["ugate"] * (s["w_count"] / 4.0)


def upright_stillness_hold(
    env,
    w_var: float = 0.15,
    v_var: float = 0.12,
    dw_var: float = 2.0,
    dq_leg_var: float | None = None,
    sharp_leg_l1: float | None = None,
    sharp_whl_l1: float | None = None,
    use_pose_gate: bool = False,
) -> torch.Tensor:
    """Direct alignment with BrainStem RecoveryRuntime handover: ||omega||->0, v_xy->0, dq_w->0, dq_leg->0 when standing."""
    s = _shared_state(env)
    standing = (s["h_rel"] > 0.32).float() * s["ugate"]
    if use_pose_gate:
        standing = standing * _pose_gate(s)
    w2 = s["ang_vel"].square().sum(dim=1)
    v2 = s["lin_vel"][:, :2].square().sum(dim=1)
    dw2 = s["dq_whl"].square().mean(dim=1)
    rew = standing * torch.exp(-w2 / float(w_var)) * torch.exp(-v2 / float(v_var)) * torch.exp(-dw2 / float(dw_var))
    if dq_leg_var is not None:
        dq2 = s["dq_leg"].square().mean(dim=1)
        leg_term = torch.exp(-dq2 / float(dq_leg_var))
        if sharp_leg_l1 is not None:
            leg_term = 0.5 * leg_term + 0.5 * torch.exp(-s["dq_leg"].abs().mean(dim=1) / float(sharp_leg_l1))
        rew = rew * leg_term
    if sharp_whl_l1 is not None:
        whl_sharp = 0.5 + 0.5 * torch.exp(-s["dq_whl"].abs().mean(dim=1) / float(sharp_whl_l1))
        rew = rew * whl_sharp
    return rew


def standing_joint_freeze_l2(
    env,
    min_height: float = 0.36,
    min_neg_gz: float = 0.94,
    l1_leg_weight: float = 0.0,
    l1_whl_weight: float = 0.0,
    whl_cmd_weight: float = 0.0,
    use_pose_gate: bool = False,
    flat_gate_whl_cmd: bool = False,
) -> torch.Tensor:
    """Strictly standing-gated physical joint-velocity freeze (flat_gate_whl_cmd lets slopes hold uphill braking v_tgt!)."""
    s = _shared_state(env)
    standing = ((s["h_rel"] > float(min_height)) & (s["neg_gz"] > float(min_neg_gz))).float()
    if use_pose_gate:
        standing = standing * _pose_gate(s)
    dq_leg = s["dq_leg"]
    dq_whl = s["dq_whl"]
    dq_leg2 = dq_leg.square().clamp(max=25.0).sum(dim=1)
    dq_whl2 = dq_whl.square().clamp(max=25.0).sum(dim=1)
    pen = 0.15 * dq_leg2 + 0.10 * dq_whl2 if (l1_leg_weight > 0.0 or l1_whl_weight > 0.0) else (dq_leg2 + 0.30 * dq_whl2)
    if l1_leg_weight > 0.0:
        eps = 0.005
        leg_l1 = (torch.sqrt(dq_leg.square() + eps * eps) - eps).clamp(max=5.0).mean(dim=1)
        pen = pen + float(l1_leg_weight) * leg_l1
    if l1_whl_weight > 0.0:
        eps = 0.005
        whl_l1 = (torch.sqrt(dq_whl.square() + eps * eps) - eps).clamp(max=5.0).mean(dim=1)
        pen = pen + float(l1_whl_weight) * whl_l1
    if whl_cmd_weight > 0.0:
        am = getattr(env, "action_manager", None)
        v_tgt = None
        if am is not None and hasattr(am, "get_term"):
            try:
                w_term = am.get_term("joint_vel")
                v_tgt = getattr(w_term, "processed_actions", None)
            except Exception:
                v_tgt = None
        if v_tgt is not None:
            eps = 0.005
            cmd_l1 = (torch.sqrt(v_tgt.square() + eps * eps) - eps).clamp(max=6.0).mean(dim=1)
            cmd_gate = s.get("flat_gate", 1.0) if flat_gate_whl_cmd else 1.0
            pen = pen + float(whl_cmd_weight) * cmd_gate * cmd_l1
    return s["cw"] * standing * pen


# ---------------------------------------------------------------------------
# 2. Safety & hardware protection rewards (wheels, LiDAR, stairs anti-tumble, self-collision)
# ---------------------------------------------------------------------------

def airborne_wheel_spin(env) -> torch.Tensor:
    """Heavy penalty on spinning unloaded/airborne wheels (safe around people when upside-down!)."""
    s = _shared_state(env)
    airborne = (~s["w_contact"]).float()
    return max(0.15, s["cw"]) * (airborne * s["dq_whl"].square().clamp(max=25.0)).sum(dim=1)


def grounded_wheel_vel(env) -> torch.Tensor:
    """Light L2R speed regularization on grounded wheels so wheel assist stays controlled & settles to 0."""
    s = _shared_state(env)
    grounded = s["w_contact"].float()
    return s["motion_gate"] * (grounded * s["dq_whl"].square().clamp(max=36.0)).sum(dim=1)


def lidar_and_base_impact(
    env,
    inv_scale_val: float = 0.20,
    max_excess_n: float = 1000.0,
    use_peak_history: bool = False,
    threshold_n: float = RECOVERY_BASE_IMPACT_THRESHOLD_N,
) -> torch.Tensor:
    """Protects base_link & top lidar2_Link from slamming/grinding without penalizing gentle supine push-off."""
    s = _shared_state(env)
    idx = _indices(env)
    active = (env.episode_length_buf >= 25).float()  # Exclude uncontrollable spawn drop landing
    if use_peak_history and "peak_forces_norm" in s:
        f_norm = s["peak_forces_norm"][:, idx["s_base"]]
    else:
        f_base = s["forces_w"][:, idx["s_base"], :]
        f_norm = torch.linalg.vector_norm(f_base, dim=-1)
    # 1) High-force base/LiDAR impact penalty (unclamped up to max_excess_n in polish so 4000N slams hurt far more than 1200N)
    inv_scale = torch.where(s["neg_gz"] < 0.0, float(inv_scale_val), 1.00)
    excess_force = inv_scale * ((f_norm - float(threshold_n)).clamp(0.0, float(max_excess_n)) / 500.0).square()
    # 2) Nose/tail pitch-grinding penalty (always active: protects lidar1 at nose and lidar2 on top-rear -> prefer side roll)
    base_in_contact = (f_norm > RECOVERY_BODY_CONTACT_THRESHOLD_N).float()
    pitch_grind = base_in_contact * (s["grav"][:, 0].abs() - 0.65).clamp_min(0.0).square()
    # 3) Downward base slam speed when colliding
    v_down = (-torch.nan_to_num(env.scene["robot"].data.root_lin_vel_w.torch[:, 2], nan=0.0, posinf=0.0, neginf=0.0)).clamp(0.0, 3.0)
    slam = inv_scale * base_in_contact * v_down.square()
    return active * s["cw"] * (excess_force + 1.5 * pitch_grind + 0.5 * slam)


def limb_impact_excess(
    env,
    threshold_n: float = 450.0,
    scale_n: float = 450.0,
    max_excess_n: float = 3500.0,
    active_after_step: int = 25,
) -> torch.Tensor:
    """Suppresses violent non-wheel limb (hip/thigh/calf) ground-slam and self-collision force spikes above 1G."""
    s = _shared_state(env)
    idx = _indices(env)
    active = (env.episode_length_buf >= int(active_after_step)).float()
    if "peak_forces_norm" in s:
        f_limbs = s["peak_forces_norm"][:, idx["s_limbs"]]
    else:
        f_limbs = torch.linalg.vector_norm(s["forces_w"][:, idx["s_limbs"], :], dim=-1)
    excess = ((f_limbs - float(threshold_n)).clamp(0.0, float(max_excess_n)) / float(scale_n)).square().sum(dim=1)
    return active * s["cw"] * excess


def wheel_touchdown_impact(
    env,
    threshold_n: float = 600.0,
    scale_n: float = 500.0,
    max_excess_n: float = 3000.0,
    active_after_step: int = 25,
) -> torch.Tensor:
    """Encourages compliant soft-knee landing by penalizing hard single-wheel touchdown spikes above threshold_n."""
    s = _shared_state(env)
    idx = _indices(env)
    active = (env.episode_length_buf >= int(active_after_step)).float()
    if "peak_forces_norm" in s:
        f_whls = s["peak_forces_norm"][:, idx["s_wheels"]]
    else:
        f_whls = torch.linalg.vector_norm(s["forces_w"][:, idx["s_wheels"], :], dim=-1)
    excess = ((f_whls - float(threshold_n)).clamp(0.0, float(max_excess_n)) / float(scale_n)).square().sum(dim=1)
    return active * s["cw"] * excess


def impact_spike_redline(
    env,
    base_threshold_n: float = 1200.0,
    limb_threshold_n: float = 1500.0,
    scale_n: float = 400.0,
    max_excess_n: float = 3500.0,
    active_after_step: int = 25,
) -> torch.Tensor:
    """High-threshold anti-slam redline wall targeting worst single-frame >1200N base or >1500N limb spikes.

    Zero cost for normal rolling push-off (<=1200/1500 N) while slamming 1-frame 5G-10G outliers sharply.
    """
    s = _shared_state(env)
    idx = _indices(env)
    active = (env.episode_length_buf >= int(active_after_step)).float()
    if "peak_forces_norm" in s:
        f_base = s["peak_forces_norm"][:, idx["s_base"]]
        f_limb_peak = s["peak_forces_norm"][:, idx["s_limbs"]].amax(dim=1)
    else:
        f_base = torch.linalg.vector_norm(s["forces_w"][:, idx["s_base"], :], dim=-1)
        f_limb_peak = torch.linalg.vector_norm(s["forces_w"][:, idx["s_limbs"], :], dim=-1).amax(dim=1)
    base_ex = ((f_base - float(base_threshold_n)).clamp(0.0, float(max_excess_n)) / float(scale_n)).square()
    limb_ex = ((f_limb_peak - float(limb_threshold_n)).clamp(0.0, float(max_excess_n)) / float(scale_n)).square()
    return active * s["cw"] * (1.2 * base_ex + limb_ex).clamp(max=25.0)


def nonwheel_contact_upright(env) -> torch.Tensor:
    """Penalizes knee/thigh/hip/belly resting on ground once upright (L2R DS-ramped so early rollover is free)."""
    s = _shared_state(env)
    idx = _indices(env)
    f_nw = torch.linalg.vector_norm(s["forces_w"][:, idx["s_nonwheel"], :], dim=-1)
    count = (f_nw > RECOVERY_BODY_CONTACT_THRESHOLD_N).float().sum(dim=1)
    return s["ugate"] * s["ds"] * count


def frnet_horiz_shear_force(env) -> torch.Tensor:
    """FR-Net Eq. 10: penalizes horizontal contact forces on thighs/calves/base to prevent stair tumbling."""
    s = _shared_state(env)
    idx = _indices(env)
    tc_xy = torch.linalg.vector_norm(s["forces_w"][:, idx["s_tc"], :2], dim=-1).sum(dim=1)
    base_xy = torch.linalg.vector_norm(s["forces_w"][:, idx["s_base"], :2], dim=-1)
    return s["cw"] * ((tc_xy + base_xy) / 100.0).clamp(max=15.0)


def nonwheel_ground_scrape_shear(
    env,
    force_threshold_n: float = 40.0,
    active_after_step: int = 25,
) -> torch.Tensor:
    """Penalizes Coulomb tangential scraping on flat/sloped ground: loaded base/thigh/calf sliding horizontally."""
    s = _shared_state(env)
    idx = _indices(env)
    active = (env.episode_length_buf >= int(active_after_step)).float()
    if "peak_forces_norm" in s:
        f_n = s["peak_forces_norm"][:, idx["s_scrape"]]
    else:
        f_n = torch.linalg.vector_norm(s["forces_w"][:, idx["s_scrape"], :], dim=-1)
    load = (f_n - float(force_threshold_n)).clamp(0.0, 2000.0) / 500.0
    v_xy = s.get("scrape_v_xy")
    if v_xy is None:
        robot = env.scene["robot"]
        bv = getattr(robot.data, "body_lin_vel_w", None)
        if bv is None:
            return torch.zeros(f_n.shape[0], device=f_n.device, dtype=f_n.dtype)
        bv_t = bv.torch if hasattr(bv, "torch") else bv
        v_xy = torch.linalg.vector_norm(
            torch.nan_to_num(bv_t[:, idx["r_scrape"], :2], nan=0.0, posinf=0.0, neginf=0.0), dim=-1
        )
    scrape = (load * v_xy.clamp(0.0, 3.0)).sum(dim=1).clamp(max=15.0)
    return active * s["cw"] * scrape


def thigh_chassis_pinch_guard(
    env,
    hip_threshold_rad: float = 0.34,
    hip_margin_rad: float = 0.06,
    force_scale_n: float = 500.0,
    active_after_step: int = 25,
    fallen_scale: float = 1.0,
) -> torch.Tensor:
    """Suppresses base_link <-> thigh_Link self-collision pinching when hip is jammed past +-0.34 rad under load."""
    s = _shared_state(env)
    idx = _indices(env)
    active = (env.episode_length_buf >= int(active_after_step)).float()
    hips = s["q_leg"][:, [0, 3, 6, 9]]
    hip_ex = ((hips.abs() - float(hip_threshold_rad)).clamp_min(0.0) / float(hip_margin_rad)).clamp(max=3.0).square()
    if "peak_forces_norm" in s:
        f_thigh = s["peak_forces_norm"][:, idx["s_thighs"]]
    else:
        f_thigh = torch.linalg.vector_norm(s["forces_w"][:, idx["s_thighs"], :], dim=-1)
    load = (f_thigh / float(force_scale_n)).clamp(0.0, 3.0)
    fl = float(fallen_scale)
    gate = (fl + (1.0 - fl) * s.get("ugate", 1.0)) if fl < 1.0 else 1.0
    return active * s["cw"] * gate * (hip_ex * load).sum(dim=1).clamp(max=15.0)


def action_clip_excess_l1(
    env,
    max_excess: float = 12.0,
    use_log1p: bool = False,
    upright_boost: float = 1.0,
    raw_soft_cap: float | None = None,
) -> torch.Tensor:
    """Penalty on raw action overshoot past physical clip bounds (upright_boost kills raw=+-44 clip-noise cheating)."""
    s = _shared_state(env)
    am = getattr(env, "action_manager", None)
    if am is None or not hasattr(am, "get_term"):
        return torch.zeros(s["q_leg"].shape[0], device=s["q_leg"].device, dtype=s["q_leg"].dtype)
    leg_term = am.get_term("joint_pos")
    leg_ex = getattr(leg_term, "clip_excess_raw", None)
    pen = torch.zeros(s["q_leg"].shape[0], device=s["q_leg"].device, dtype=s["q_leg"].dtype)
    if leg_ex is not None:
        if use_log1p:
            pen = pen + torch.log1p(leg_ex.clamp_min(0.0)).mean(dim=1)
        else:
            pen = pen + leg_ex.clamp(0.0, float(max_excess)).mean(dim=1)
    try:
        whl_term = am.get_term("joint_vel")
        whl_ex = getattr(whl_term, "clip_excess_raw", None)
        if whl_ex is not None:
            if use_log1p:
                pen = pen + 0.5 * torch.log1p(whl_ex.clamp_min(0.0)).mean(dim=1)
            else:
                pen = pen + 0.5 * whl_ex.clamp(0.0, float(max_excess)).mean(dim=1)
    except Exception:
        pass
    if raw_soft_cap is not None and hasattr(am, "action"):
        raw_ex = (am.action.abs() - float(raw_soft_cap)).clamp_min(0.0)
        pen = pen + 0.5 * torch.log1p(raw_ex).mean(dim=1)
    boost = 1.0
    if float(upright_boost) > 1.0 and "ugate" in s:
        boost = 1.0 + (float(upright_boost) - 1.0) * s["ugate"]
    return s["cw"] * boost * pen


def body_xy_anchor(
    env,
    deadband_m: float = 0.35,
    max_clip_m: float = 4.0,
    uneven_floor: float = 0.25,
) -> torch.Tensor:
    """FR-Net body-bias anchor preventing downhill slope/stair runaway while allowing short local rollover."""
    s = _shared_state(env)
    fg = s.get("flat_gate", 1.0)
    uf = float(uneven_floor)
    return max(0.20, s["cw"]) * (uf + (1.0 - uf) * fg) * (s["xy_disp"] - float(deadband_m)).clamp(0.0, float(max_clip_m))


def slope_slide_brake_penalty(
    env,
    v_deadband: float = 0.08,
    v_scale: float = 0.35,
    down_z_weight: float = 1.5,
    fallen_scale: float = 0.65,
    active_after_step: int = 12,
    l1_weight: float = 0.0,
    fallen_v_deadband: float | None = None,
) -> torch.Tensor:
    """Arrests downhill sliding & wet-slope creep once upright while permitting calm rollover motion on slopes/stairs."""
    s = _shared_state(env)
    active = (env.episode_length_buf >= int(active_after_step)).float()
    fg = s.get("flat_gate", 1.0)
    uneven = (1.0 - fg).clamp(0.0, 1.0)
    v_w = s["root_lin_vel_w"]
    v_xy = torch.linalg.vector_norm(v_w[:, :2], dim=-1)
    v_down = (-v_w[:, 2]).clamp_min(0.0)
    xy_lin = (v_xy - float(v_deadband)).clamp(0.0, 2.5) / float(v_scale)
    xy_ex = xy_lin.square()
    if float(l1_weight) > 0.0:
        xy_ex = xy_ex + float(l1_weight) * xy_lin
    down_ex = ((v_down - 0.05).clamp(0.0, 2.5) / float(v_scale)).square()
    if fallen_v_deadband is not None:
        # Decouple upright precision braking (v_deadband=0.03 m/s) from fallen rollover freedom (fallen_v_deadband=0.65 m/s)
        # so robots NEVER freeze motionless at 100..160 deg on 20-25 deg slopes or 16 cm stairs to avoid slide penalty!
        f_db = float(fallen_v_deadband)
        f_xy_lin = (v_xy - f_db).clamp(0.0, 2.5) / float(v_scale)
        f_xy_ex = f_xy_lin.square() + (float(l1_weight) * f_xy_lin if float(l1_weight) > 0.0 else 0.0)
        f_down_ex = ((v_down - max(0.30, 0.70 * f_db)).clamp(0.0, 2.5) / float(v_scale)).square()
        fallen_pen = float(fallen_scale) * uneven * (1.0 - s["ugate"]).clamp(0.0, 1.0) * (
            f_xy_ex + float(down_z_weight) * uneven * f_down_ex
        ).clamp(max=12.0)
        upright_pen = s["ugate"] * (0.30 + 0.70 * uneven) * (
            xy_ex + float(down_z_weight) * uneven * down_ex
        ).clamp(max=12.0)
        return active * s["cw"] * (fallen_pen + upright_pen).clamp(max=12.0)
    phase = float(fallen_scale) * uneven + (1.0 - float(fallen_scale)) * s["ugate"] * (0.30 + 0.70 * uneven)
    return active * s["cw"] * phase * (xy_ex + float(down_z_weight) * uneven * down_ex).clamp(max=12.0)


def _point_segment_dist(pt: torch.Tensor, s0: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
    """Exact 3D point-to-segment distance for batched tensors (..., 3)."""
    v = s1 - s0
    v2 = (v * v).sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
    t = ((pt - s0) * v).sum(dim=-1, keepdim=True) / v2
    closest = s0 + t.clamp(0.0, 1.0) * v
    return torch.linalg.vector_norm(pt - closest, dim=-1)


def _segment_segment_dist(a0: torch.Tensor, a1: torch.Tensor, b0: torch.Tensor, b1: torch.Tensor) -> torch.Tensor:
    """Exact batched 3D segment-segment distance (interior stationary point + 4 exact boundary edges)."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = (u * u).sum(dim=-1, keepdim=True)
    b = (u * v).sum(dim=-1, keepdim=True)
    c = (v * v).sum(dim=-1, keepdim=True)
    d = (u * w).sum(dim=-1, keepdim=True)
    e = (v * w).sum(dim=-1, keepdim=True)
    denom = (a * c - b * b).clamp_min(1.0e-8)
    s_int = ((b * e - c * d) / denom).clamp(0.0, 1.0)
    t_int = ((a * e - b * d) / denom).clamp(0.0, 1.0)
    best = torch.linalg.vector_norm((a0 + s_int * u) - (b0 + t_int * v), dim=-1)
    best = torch.minimum(best, _point_segment_dist(a0, b0, b1))
    best = torch.minimum(best, _point_segment_dist(a1, b0, b1))
    best = torch.minimum(best, _point_segment_dist(b0, a0, a1))
    best = torch.minimum(best, _point_segment_dist(b1, a0, a1))
    return best


def wheel_self_collision_guard(
    env,
    min_gap_m: float = RECOVERY_WHEEL_MIN_GAP_M,
    min_calf_gap_m: float = 0.17,
    min_wheel_calf_gap_m: float = 0.20,
) -> torch.Tensor:
    """Penalizes ipsilateral front-rear wheel-wheel, wheel-shin, and shin-shin scissor crossing/self-collision."""
    idx = _indices(env)
    bpos = torch.nan_to_num(env.scene["robot"].data.body_pos_w.torch, nan=0.0, posinf=0.0, neginf=0.0)
    wpos = bpos[:, idx["r_wheels"], :]  # [FR, FL, RR, RL] wheel centers
    gap_r = torch.linalg.vector_norm(wpos[:, 0] - wpos[:, 2], dim=-1) - 2.0 * RECOVERY_WHEEL_RADIUS_M
    gap_l = torch.linalg.vector_norm(wpos[:, 1] - wpos[:, 3], dim=-1) - 2.0 * RECOVERY_WHEEL_RADIUS_M
    pen = (
        ((float(min_gap_m) - gap_r).clamp_min(0.0) / float(min_gap_m)).square().clamp(max=6.0)
        + ((float(min_gap_m) - gap_l).clamp_min(0.0) / float(min_gap_m)).square().clamp(max=6.0)
    )
    if "r_calves" in idx:
        cpos = bpos[:, idx["r_calves"], :]  # [FR, FL, RR, RL] knee/calf origins
        for f_i, r_i in ((0, 2), (1, 3)):  # Right pair (FR, RR) and Left pair (FL, RL)
            d_cc = _segment_segment_dist(cpos[:, f_i], wpos[:, f_i], cpos[:, r_i], wpos[:, r_i])
            d_fw_rc = _point_segment_dist(wpos[:, f_i], cpos[:, r_i], wpos[:, r_i])
            d_rw_fc = _point_segment_dist(wpos[:, r_i], cpos[:, f_i], wpos[:, f_i])
            if float(min_calf_gap_m) > 0.0:
                pen = pen + ((float(min_calf_gap_m) - d_cc).clamp_min(0.0) / 0.06).square().clamp(max=6.0)
            if float(min_wheel_calf_gap_m) > 0.0:
                pen = pen + ((float(min_wheel_calf_gap_m) - d_fw_rc).clamp_min(0.0) / 0.06).square().clamp(max=6.0)
                pen = pen + ((float(min_wheel_calf_gap_m) - d_rw_fc).clamp_min(0.0) / 0.06).square().clamp(max=6.0)
    return pen


def leg_torque_jam_penalty(
    env,
    torque_threshold_nm: float = 45.0,
    torque_scale_nm: float = 25.0,
    dq_scale: float = 0.35,
    min_omega: float = 0.80,
    max_neg_gz: float = 0.45,
    active_after_s: float = 0.35,
) -> torch.Tensor:
    """Breaks mechanical leg scissor-jams: penalizes high-torque zero-velocity leg stalls while fallen & not rolling."""
    s = _shared_state(env)
    ep_time_s = env.episode_length_buf.float() * float(getattr(env, "step_dt", 0.02))
    active = ((ep_time_s >= float(active_after_s)) & (s["neg_gz"] < float(max_neg_gz))).float()
    w_xy = torch.linalg.vector_norm(s["ang_vel"][:, :2], dim=-1)
    torso_stall = ((float(min_omega) - w_xy) / max(float(min_omega), 1.0e-6)).clamp(0.0, 1.0)
    tau_ex = ((s["tau_leg"].abs() - float(torque_threshold_nm)).clamp_min(0.0) / float(torque_scale_nm)).square().clamp(max=4.0)
    joint_stuck = torch.exp(-(s["dq_leg"] / float(dq_scale)).square())
    return active * torso_stall * (tau_ex * joint_stuck).sum(dim=1).clamp(max=8.0)


def safe_flip_speed_cap(
    env,
    base_cap: float = RECOVERY_SAFE_BASE_OMEGA_RAD_S,
    leg_cap: float = RECOVERY_SAFE_LEG_VEL_RAD_S,
    leg_weight: float = 0.15,
    unbounded: bool = False,
) -> torch.Tensor:
    """Caps excessive torso tumbling angular speed and reckless leg whipping for human/hardware safety."""
    s = _shared_state(env)
    w_norm = torch.linalg.vector_norm(s["ang_vel"], dim=-1)
    if unbounded:
        base_excess = (w_norm - float(base_cap)).clamp(0.0, 12.0).square()
        leg_excess = (s["dq_leg"].abs() - float(leg_cap)).clamp(0.0, 18.0).square().sum(dim=1)
    else:
        base_excess = (w_norm - float(base_cap)).clamp(0.0, 3.0).square()
        leg_excess = (s["dq_leg"].abs() - float(leg_cap)).clamp(0.0, 4.0).square().sum(dim=1)
    return max(0.10, s["cw"]) * (base_excess + float(leg_weight) * leg_excess)


def leg_peak_vel_redline(
    env,
    threshold_rad_s: float = 5.8,
    scale_rad_s: float = 1.5,
    max_excess: float = 12.0,
    sum_weight: float = 0.35,
) -> torch.Tensor:
    """Hard single-joint instantaneous velocity redline (max_i |dq_i|) that crushes unloading whip spikes without dragging <=5.8 rad/s push-offs."""
    s = _shared_state(env)
    dq_abs = s["dq_leg"].abs()
    peak_ex = ((dq_abs.amax(dim=1) - float(threshold_rad_s)).clamp(0.0, float(max_excess)) / float(scale_rad_s)).square()
    sum_ex = ((dq_abs - float(threshold_rad_s)).clamp(0.0, float(max_excess)) / float(scale_rad_s)).square().sum(dim=1)
    return s["cw"] * (peak_ex + float(sum_weight) * sum_ex)


def compact_rollover_height_cap(
    env,
    max_height_m: float = RECOVERY_COMPACT_ROLLOVER_HEIGHT_M,
    scale_m: float = 0.15,
    active_after_step: int = 10,
) -> torch.Tensor:
    """Teaches a low-profile tucked rollover (<=0.60 m vertical clearance) for under-table / low-ceiling recovery."""
    s = _shared_state(env)
    idx = _indices(env)
    active = (env.episode_length_buf >= int(active_after_step)).float()
    fallen = (1.0 - s["ugate"]).clamp(0.0, 1.0)
    bpos = torch.nan_to_num(env.scene["robot"].data.body_pos_w.torch, nan=0.0, posinf=0.0, neginf=0.0)
    gz = s["ground_z"].unsqueeze(1)
    w_top = bpos[:, idx["r_wheels"], 2] + RECOVERY_WHEEL_RADIUS_M - gz
    c_top = bpos[:, idx["r_calves"], 2] + 0.06 - gz
    b_top = s["root_pos"][:, 2:3] + 0.14 - gz
    all_top = torch.cat((w_top, c_top, b_top), dim=1)
    ex = ((all_top - float(max_height_m)).clamp(0.0, 0.80) / float(scale_m)).square()
    pen = ex.amax(dim=1) + 0.25 * ex.mean(dim=1)
    return active * s["cw"] * fallen * pen.clamp(max=10.0)


def leg_pd_tracking_excess(
    env,
    max_err_rad: float = 0.55,
    scale_rad: float = 0.30,
    max_excess: float = 2.0,
    fallen_floor: float = 1.0,
) -> torch.Tensor:
    """Prevents elastic PD windup snaps while relaxing static breakaway leverage when pinned fallen (fallen_floor < 1.0)."""
    s = _shared_state(env)
    am = getattr(env, "action_manager", None)
    q_tgt = None
    if am is not None and hasattr(am, "get_term"):
        try:
            term = am.get_term("joint_pos")
            q_tgt = getattr(term, "_delayed_actions", None)
            if q_tgt is None:
                q_tgt = getattr(term, "_prev_rate_limited_actions", None)
            if q_tgt is None:
                q_tgt = getattr(term, "processed_actions", None)
        except Exception:
            q_tgt = None
    if q_tgt is None:
        return torch.zeros(s["q_leg"].shape[0], device=s["q_leg"].device, dtype=s["q_leg"].dtype)
    q_tgt = torch.nan_to_num(q_tgt.to(device=s["q_leg"].device, dtype=s["q_leg"].dtype), nan=0.0, posinf=0.0, neginf=0.0)
    err = (q_tgt - s["q_leg"]).abs()
    ex = ((err - float(max_err_rad)).clamp(0.0, float(max_excess)) / float(scale_rad)).square().sum(dim=1)
    fl = float(fallen_floor)
    gate = (fl + (1.0 - fl) * s.get("ugate", 1.0)) if fl < 1.0 else 1.0
    return s["cw"] * gate * ex


# ---------------------------------------------------------------------------
# 3. Motor thermal, smoothness & joint limit protection (L2R CW curriculum-ramped)
# ---------------------------------------------------------------------------

def leg_torque_l2(env) -> torch.Tensor:
    s = _shared_state(env)
    return s["cw"] * s["tau_leg"].square().sum(dim=1)


def leg_torque_soft_excess(
    env,
    threshold_nm: float = RECOVERY_LEG_TORQUE_SOFT_LIMIT_NM,
    scale_nm: float = 32.0,
    fallen_scale: float = 1.0,
    gate_on_settled: bool = False,
) -> torch.Tensor:
    """Penalizes leg torques exceeding threshold_nm (gate_on_settled preserves crisp final stand-up lift)."""
    s = _shared_state(env)
    excess = ((s["tau_leg"].abs() - float(threshold_nm)).clamp_min(0.0) / float(scale_nm)).square().sum(dim=1)
    fl = float(fallen_scale)
    if fl < 1.0:
        base_g = _settled_stand_gate(s) if gate_on_settled else s.get("ugate", 1.0)
        gate = fl + (1.0 - fl) * base_g
    else:
        gate = 1.0
    return s["cw"] * gate * excess


def leg_peak_torque_excess(
    env,
    threshold_nm: float = 65.0,
    scale_nm: float = 20.0,
    fallen_scale: float = 1.0,
    gate_on_settled: bool = False,
) -> torch.Tensor:
    """Directly suppresses the worst single-joint peak torque spike across all 12 leg actuators."""
    s = _shared_state(env)
    peak = s["tau_leg"].abs().amax(dim=1)
    fl = float(fallen_scale)
    if fl < 1.0:
        base_g = _settled_stand_gate(s) if gate_on_settled else s.get("ugate", 1.0)
        gate = fl + (1.0 - fl) * base_g
    else:
        gate = 1.0
    return s["cw"] * gate * ((peak - float(threshold_nm)).clamp_min(0.0) / float(scale_nm)).square()


def leg_mech_power_l2(
    env,
    scale_w: float = 300.0,
    include_wheels: bool = False,
    fallen_scale: float = 1.0,
    gate_on_settled: bool = False,
) -> torch.Tensor:
    """Penalizes high instantaneous mechanical power sum(|tau_i * dq_i|) to cut current spikes & battery sag."""
    s = _shared_state(env)
    p_mech = (s["tau_leg"] * s["dq_leg"]).abs().sum(dim=1)
    if include_wheels and "tau_whl" in s and "dq_whl" in s:
        p_mech = p_mech + (s["tau_whl"] * s["dq_whl"]).abs().sum(dim=1)
    fl = float(fallen_scale)
    if fl < 1.0:
        base_g = _settled_stand_gate(s) if gate_on_settled else s.get("ugate", 1.0)
        gate = fl + (1.0 - fl) * base_g
    else:
        gate = 1.0
    return s["cw"] * gate * (p_mech / float(scale_w)).clamp(max=10.0).square()


def bus_regen_power_excess(
    env,
    threshold_w: float = 160.0,
    scale_w: float = 160.0,
    max_excess: float = 15.0,
    fallen_scale: float = 1.0,
    gate_on_settled: bool = False,
) -> torch.Tensor:
    """Suppresses shared-bus regenerative back-drive spikes sum(max(-tau_i * dq_i, 0)) across all 16 motors (prevents OV trips)."""
    s = _shared_state(env)
    p_reg = (-(s["tau_leg"] * s["dq_leg"])).clamp_min(0.0).sum(dim=1)
    if "tau_whl" in s and "dq_whl" in s:
        p_reg = p_reg + (-(s["tau_whl"] * s["dq_whl"])).clamp_min(0.0).sum(dim=1)
    ex = ((p_reg - float(threshold_w)).clamp_min(0.0) / float(scale_w)).square().clamp(max=float(max_excess))
    fl = float(fallen_scale)
    if fl < 1.0:
        base_g = _settled_stand_gate(s) if gate_on_settled else s.get("ugate", 1.0)
        gate = fl + (1.0 - fl) * base_g
    else:
        gate = 1.0
    return s["cw"] * gate * ex


def wheel_torque_l2(env, uneven_floor: float = 1.0) -> torch.Tensor:
    """Penalizes sustained wheel motor waste on flat while relaxing on slopes/stairs so 4-9 Nm parking brake is free."""
    s = _shared_state(env)
    uf = float(uneven_floor)
    gate = (uf + (1.0 - uf) * s.get("flat_gate", 1.0)) if uf < 1.0 else 1.0
    return s["cw"] * gate * s["tau_whl"].square().sum(dim=1)


def wheel_torque_soft_excess(
    env,
    threshold_nm: float = 4.5,
    scale_nm: float = 2.0,
    uneven_floor: float = 1.0,
) -> torch.Tensor:
    """Directly suppresses wheel torque spikes above threshold_nm on flat while relaxing on steep slopes for active braking."""
    s = _shared_state(env)
    excess = ((s["tau_whl"].abs() - float(threshold_nm)).clamp_min(0.0) / float(scale_nm)).square().sum(dim=1)
    uf = float(uneven_floor)
    gate = (uf + (1.0 - uf) * s.get("flat_gate", 1.0)) if uf < 1.0 else 1.0
    return s["cw"] * gate * excess


def _smooth_gate(s: dict[str, torch.Tensor], fallen_floor: float) -> torch.Tensor:
    if abs(float(fallen_floor) - 0.10) < 1e-6:
        return s["motion_gate"]
    fl = float(fallen_floor)
    return s["cw"] * (fl + (1.0 - fl) * s["ds"] * s["ugate"])


def joint_acc_l2(env, fallen_floor: float = 0.10) -> torch.Tensor:
    s = _shared_state(env)
    return _smooth_gate(s, fallen_floor) * s["ddq_all"].square().clamp(max=1.0e6).sum(dim=1)


def leg_joint_vel_l2(env, fallen_floor: float = 0.10) -> torch.Tensor:
    s = _shared_state(env)
    return _smooth_gate(s, fallen_floor) * s["dq_leg"].square().sum(dim=1)


def leg_action_rate_l2(env, fallen_floor: float = 0.10) -> torch.Tensor:
    """Penalizes leg action jumps while keeping smooth hydraulic rollover responsive."""
    s = _shared_state(env)
    diff = env.action_manager.action[:, :12] - env.action_manager.prev_action[:, :12]
    return _smooth_gate(s, fallen_floor) * diff.square().sum(dim=1)


def leg_target_rate_l2(env, fallen_floor: float = 0.10, rate_scale: float = 7.5) -> torch.Tensor:
    s = _shared_state(env)
    term = env.action_manager.get_term("joint_pos")
    delta = getattr(term, "target_step_delta", None)
    if delta is None:
        return torch.zeros(env.num_envs, device=env.device)
    rate = delta / max(float(getattr(env, "step_dt", 0.02)), 1.0e-6)
    return _smooth_gate(s, fallen_floor) * (rate / float(rate_scale)).square().sum(dim=1)


def leg_pos_soft_limits(
    env,
    normalized: bool = False,
    hip_soft: float = 0.37,
    hip_margin: float = 0.04,
    thigh_soft: float = 2.88,
    thigh_margin: float = 0.12,
    calf_lo_soft: float = 0.08,
    calf_hi_soft: float = 2.92,
    calf_margin: float = 0.14,
    fallen_scale: float = 1.0,
) -> torch.Tensor:
    """Penalizes legs crowding hard boundaries while leaving safe rollover range free (normalized mode for polish)."""
    s = _shared_state(env)
    q = s["q_leg"]
    # FR(0,1,2), FL(3,4,5), RR(6,7,8), RL(9,10,11)
    hips = q[:, [0, 3, 6, 9]]
    thighs = q[:, [1, 4, 7, 10]]
    calves_pos = q[:, [2, 11]]
    calves_neg = q[:, [5, 8]]
    h_ex = (hips.abs() - float(hip_soft)).clamp_min(0.0)
    t_ex = (thighs.abs() - float(thigh_soft)).clamp_min(0.0)
    cp_lo = (float(calf_lo_soft) - calves_pos).clamp_min(0.0)
    cp_hi = (calves_pos - float(calf_hi_soft)).clamp_min(0.0)
    cn_lo = (calves_neg + float(calf_lo_soft)).clamp_min(0.0)
    cn_hi = (-float(calf_hi_soft) - calves_neg).clamp_min(0.0)
    if normalized:
        pen = (
            (h_ex / float(hip_margin)).square().clamp(max=6.0).sum(dim=1)
            + (t_ex / float(thigh_margin)).square().clamp(max=6.0).sum(dim=1)
            + (cp_lo / float(calf_margin)).square().clamp(max=6.0).sum(dim=1)
            + (cp_hi / float(calf_margin)).square().clamp(max=6.0).sum(dim=1)
            + (cn_lo / float(calf_margin)).square().clamp(max=6.0).sum(dim=1)
            + (cn_hi / float(calf_margin)).square().clamp(max=6.0).sum(dim=1)
        )
    else:
        pen = (
            h_ex.square().sum(dim=1)
            + t_ex.square().sum(dim=1)
            + cp_lo.square().sum(dim=1)
            + cp_hi.square().sum(dim=1)
            + cn_lo.square().sum(dim=1)
            + cn_hi.square().sum(dim=1)
        )
    fl = float(fallen_scale)
    gate = (fl + (1.0 - fl) * s.get("ugate", 1.0)) if fl < 1.0 else 1.0
    return s["cw"] * gate * pen


def fell_out_of_world(env, min_z: float = -5.0, max_lin_vel: float = 40.0) -> torch.Tensor:
    """Numerical safety guard: resets any rare edge-contact NaN/Inf/impulse blowup cleanly."""
    robot = env.scene["robot"]
    pos = robot.data.root_pos_w.torch
    vel = robot.data.root_vel_w.torch
    q = robot.data.joint_pos.torch
    bad = (
        (~torch.isfinite(pos).all(dim=-1))
        | (~torch.isfinite(vel).all(dim=-1))
        | (~torch.isfinite(q).all(dim=-1))
        | (pos[:, 2] < float(min_z))
        | (vel[:, :3].abs().amax(dim=-1) > float(max_lin_vel))
    )
    return bad
