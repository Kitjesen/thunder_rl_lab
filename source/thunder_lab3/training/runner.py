"""Small boundary adapter around the unmodified upstream MoeCtsRunner."""

import copy
import math
import os
import re
import uuid
from pathlib import Path

import torch
from rsl_rl.moe_cts.runner import MoeCtsRunner
from thunder_lab3.tasks.thunder.config import (
    CAPS_BATCH_SIZE,
    CAPS_LR_SCALE,
    CAPS_MAX_GRAD_NORM,
    CAPS_MAX_LR,
    CAPS_OBS_NOISE_ANG_VEL,
    CAPS_OBS_NOISE_DQ,
    CAPS_OBS_NOISE_GRAV,
    CAPS_OBS_NOISE_LAST_ACT_LEG,
    CAPS_OBS_NOISE_Q_LEG,
    CAPS_SPATIAL_WEIGHT,
    CAPS_TEMPORAL_WEIGHT,
    SMOOTH_TERRAIN_MIRROR_BATCH_SIZE,
    SMOOTH_TERRAIN_MIRROR_LR_SCALE,
    SMOOTH_TERRAIN_MIRROR_MAX_GRAD_NORM,
    SMOOTH_TERRAIN_MIRROR_MAX_LR,
    SMOOTH_TERRAIN_MIRROR_WEIGHT,
    SYMMETRY_MIRROR_MIN_LAT_MPS,
    SYMMETRY_MIRROR_MIN_SPEED_MPS,
    SYMMETRY_MIRROR_MIN_YAW_RAD_S,
    WARMSTART_INIT_LR,
    WARMSTART_SPEED_CATCHUP_RATE,
    WARMSTART_CRITIC_WARMUP_ITERS,
    WARMSTART_MAX_STD,
    WARMSTART_SLOPE_HIGH_LEVEL_FRACTION,
    WARMSTART_SLOPE_HIGH_LEVEL_RANGE,
    WARMSTART_STAIR_HIGH_LEVEL_FRACTION,
    WARMSTART_STAIR_HIGH_LEVEL_RANGE,
    effective_speed_curriculum_iter,
    scheduled_ppo_hyperparams,
    scheduled_warmstart_protection,
)
from thunder_lab3.tasks.thunder.dynamic_sampler import (
    apply_static_terrain_shares,
    poll_dynamic_weights,
)

from . import HISTORY_LAYOUT, UPSTREAM_COMMIT
from .checkpoint import FORMAT, FRESH_FORMAT, fresh_signature, load_checkpoint, validate_for_algorithm
from .exporter import export_jit, export_onnx
from .history import validate_observations
from .timeout import terminal_timeout_reward
from thunder_lab3.legacy.environment_state import describe_state, require_formal_continuation
from .fresh_state import capture_course, restore_course, training_contract, validate_course


def apply_warmstart_stair_stratification(
    raw_env,
    *,
    teacher_env_idxs: torch.Tensor | None = None,
    student_env_idxs: torch.Tensor | None = None,
    fraction: float = WARMSTART_STAIR_HIGH_LEVEL_FRACTION,
    level_range: tuple[int, int] = WARMSTART_STAIR_HIGH_LEVEL_RANGE,
) -> int:
    """Stratify a fraction of old-stair envs directly into L6-L9 once on warmstart init.

    Prevents early warmstart forgetting of 20-25 cm stair climbing while new terrains start at L0-L1.
    """
    scene = getattr(raw_env, "scene", None)
    terrain = getattr(scene, "terrain", None) if scene is not None else None
    if terrain is None or getattr(getattr(terrain, "cfg", None), "fixed_level", None) is not None:
        return 0
    if not (
        hasattr(terrain, "terrain_levels")
        and hasattr(terrain, "terrain_types")
        and hasattr(terrain, "terrain_origins")
        and hasattr(terrain, "env_origins")
    ):
        return 0
    gen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    if gen is None or getattr(gen, "sub_terrains", None) is None:
        return 0
    lo, hi = int(level_range[0]), int(level_range[1])
    num_rows = int(terrain.terrain_origins.shape[0])
    if hi >= num_rows or lo > hi or float(fraction) <= 0.0:
        return 0

    try:
        from go2_rl_lab.utils.terrains import get_assigned_terrain_masks
        masks = get_assigned_terrain_masks(raw_env)
    except Exception:
        return 0
    zero = torch.zeros_like(terrain.terrain_levels, dtype=torch.bool)
    stair_mask = (
        masks.get("pyramid_stairs", zero)
        | masks.get("pyramid_stairs_inv", zero)
        | masks.get("long_stairs_up", zero)
        | masks.get("wide_stairs_up", zero)
        | masks.get("wide_stairs_down", zero)
    )
    if not bool(stair_mask.any()):
        return 0

    # Stratify evenly across teacher and student partitions when known.
    selected_chunks = []
    if teacher_env_idxs is not None and student_env_idxs is not None:
        t_idxs = teacher_env_idxs.to(device=stair_mask.device, dtype=torch.long)
        s_idxs = student_env_idxs.to(device=stair_mask.device, dtype=torch.long)
        groups = (t_idxs[stair_mask[t_idxs]], s_idxs[stair_mask[s_idxs]])
    else:
        groups = (torch.nonzero(stair_mask, as_tuple=False).flatten(),)
    for grp in groups:
        k = int(round(len(grp) * float(fraction)))
        if k > 0:
            step_idx = torch.linspace(0, len(grp) - 1, steps=k, device=grp.device).round().long()
            selected_chunks.append(grp[step_idx])
    if not selected_chunks:
        return 0
    selected = torch.unique(torch.cat(selected_chunks))
    span = hi - lo + 1
    target_levels = lo + (torch.arange(len(selected), device=selected.device, dtype=terrain.terrain_levels.dtype) % span)
    terrain.terrain_levels[selected] = target_levels
    terrain.env_origins[selected] = terrain.terrain_origins[target_levels, terrain.terrain_types[selected]]
    if hasattr(raw_env, "_reset_idx"):
        try:
            raw_env._reset_idx(selected)
        except Exception:
            pass
    print(
        f"NEWPOSE_WARMSTART_STAIR_STRATIFICATION count={len(selected)} levels={lo}..{hi}",
        flush=True,
    )
    s_lo, s_hi = int(WARMSTART_SLOPE_HIGH_LEVEL_RANGE[0]), int(WARMSTART_SLOPE_HIGH_LEVEL_RANGE[1])
    s_frac = float(WARMSTART_SLOPE_HIGH_LEVEL_FRACTION)
    slope_count = 0
    if s_frac > 0.0 and s_lo <= s_hi < num_rows:
        slope_mask = masks.get("hf_pyramid_slope", zero) | masks.get("hf_pyramid_slope_inv", zero)
        if bool(slope_mask.any()):
            slp_chunks = []
            if teacher_env_idxs is not None and student_env_idxs is not None:
                t_idxs = teacher_env_idxs.to(device=slope_mask.device, dtype=torch.long)
                s_idxs = student_env_idxs.to(device=slope_mask.device, dtype=torch.long)
                s_groups = (t_idxs[slope_mask[t_idxs]], s_idxs[slope_mask[s_idxs]])
            else:
                s_groups = (torch.nonzero(slope_mask, as_tuple=False).flatten(),)
            for grp in s_groups:
                k = int(round(len(grp) * s_frac))
                if k > 0:
                    step_idx = torch.linspace(0, len(grp) - 1, steps=k, device=grp.device).round().long()
                    slp_chunks.append(grp[step_idx])
            if slp_chunks:
                slp_sel = torch.unique(torch.cat(slp_chunks))
                s_span = s_hi - s_lo + 1
                s_lvls = s_lo + (torch.arange(len(slp_sel), device=slp_sel.device, dtype=terrain.terrain_levels.dtype) % s_span)
                terrain.terrain_levels[slp_sel] = s_lvls
                terrain.env_origins[slp_sel] = terrain.terrain_origins[s_lvls, terrain.terrain_types[slp_sel]]
                if hasattr(raw_env, "_reset_idx"):
                    try:
                        raw_env._reset_idx(slp_sel)
                    except Exception:
                        pass
                slope_count = int(len(slp_sel))
                print(
                    f"NEWPOSE_WARMSTART_SLOPE_STRATIFICATION count={slope_count} levels={s_lo}..{s_hi}",
                    flush=True,
                )
    return int(len(selected)) + slope_count


def _build_caps_noise_scale(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Latest-frame proprioception/leg-feedback perturbation vector (zero noise on cmd & wheels)."""
    scale = torch.zeros(530, device=device, dtype=dtype)
    base = 9 * 53
    scale[base + 0 : base + 3] = float(CAPS_OBS_NOISE_ANG_VEL)
    scale[base + 3 : base + 6] = float(CAPS_OBS_NOISE_GRAV)
    scale[base + 9 : base + 21] = float(CAPS_OBS_NOISE_Q_LEG)
    scale[base + 21 : base + 37] = float(CAPS_OBS_NOISE_DQ)
    scale[base + 37 : base + 49] = float(CAPS_OBS_NOISE_LAST_ACT_LEG)
    return scale


def sample_caps_student_pairs(
    alg, max_batch: int = CAPS_BATCH_SIZE
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor] | None:
    """Snapshot consecutive non-terminal student policy histories (obs_{t-2}, obs_{t-1}, obs_t) before storage.clear()."""
    storage = getattr(alg, "storage", None)
    if storage is None:
        return None
    obs_td = getattr(storage, "observations", None)
    dones = getattr(storage, "dones", None)
    if obs_td is None or dones is None:
        return None
    try:
        has_policy = "policy" in obs_td.keys()
    except Exception:
        has_policy = False
    if not has_policy:
        return None
    pol = obs_td["policy"]
    if pol.dim() != 3 or pol.shape[0] < 2 or pol.shape[-1] != 530:
        return None
    t_envs = int(getattr(alg, "teacher_num_envs", 0))
    stu_pol = pol[:, t_envs:, :]
    if stu_pol.shape[1] < 1:
        return None
    if pol.shape[0] >= 3:
        d0 = dones[:-2, t_envs:].squeeze(-1)
        d1 = dones[1:-1, t_envs:].squeeze(-1)
        valid = (d0 == 0) & (d1 == 0)
        if bool(valid.any()):
            obs_prev2 = stu_pol[:-2][valid]
            obs_prev = stu_pol[1:-1][valid]
            obs_curr = stu_pol[2:][valid]
            if obs_curr.shape[0] > int(max_batch):
                idx = torch.randperm(obs_curr.shape[0], device=obs_curr.device)[: int(max_batch)]
                obs_prev2 = obs_prev2[idx]
                obs_prev = obs_prev[idx]
                obs_curr = obs_curr[idx]
            return obs_prev2.detach().clone(), obs_prev.detach().clone(), obs_curr.detach().clone()
    stu_dones = dones[:-1, t_envs:].squeeze(-1)
    valid = stu_dones == 0
    if not bool(valid.any()):
        return None
    obs_prev = stu_pol[:-1][valid]
    obs_curr = stu_pol[1:][valid]
    if obs_curr.shape[0] > int(max_batch):
        idx = torch.randperm(obs_curr.shape[0], device=obs_curr.device)[: int(max_batch)]
        obs_prev = obs_prev[idx]
        obs_curr = obs_curr[idx]
    return None, obs_prev.detach().clone(), obs_curr.detach().clone()


def apply_leg_caps_smoothness_step(
    policy,
    caps_optimizer: torch.optim.Optimizer,
    obs_prev: torch.Tensor,
    obs_curr: torch.Tensor,
    *,
    lr: float,
    obs_prev2: torch.Tensor | None = None,
    temporal_weight: float = CAPS_TEMPORAL_WEIGHT,
    spatial_weight: float = CAPS_SPATIAL_WEIGHT,
    max_grad_norm: float = CAPS_MAX_GRAD_NORM,
) -> tuple[float, float]:
    """One differentiable 2nd-order CAPS temporal-jerk + spatial smoothness step on deterministic student leg outputs.

    When ``obs_prev2`` is provided, minimizes 2nd-order acceleration ``||mu_leg(s_t) - 2*mu_leg(s_{t-1}) + mu_leg(s_{t-2})||^2``
    so smooth fast 24 cm step-up leg lifts pay near-zero cost while 12-25 Hz sawtooth reversals are sharply damped,
    plus spatial Lipschitz ``||mu_leg(s_t) - mu_leg(s_t + delta)||^2`` over ``actions[:, :12]`` (4 wheels untouched).
    """
    if float(temporal_weight) <= 0.0 and float(spatial_weight) <= 0.0:
        return 0.0, 0.0
    required = ("student_moe_encoder", "actor", "actor_obs_normalizer", "single_obs_normalizer")
    if not all(hasattr(policy, attr) for attr in required):
        return 0.0, 0.0

    for group in caps_optimizer.param_groups:
        group["lr"] = float(lr)

    def _student_leg_mean(history: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            norm_hist = policy.actor_obs_normalizer(history)
            norm_frame = policy.single_obs_normalizer(history[:, -53:])
        latent, _ = policy.student_moe_encoder(norm_hist)
        return policy.actor(torch.cat((latent, norm_frame), dim=-1))[:, :12]

    noise_scale = _build_caps_noise_scale(obs_curr.device, obs_curr.dtype)
    obs_pert = obs_curr + torch.randn_like(obs_curr) * noise_scale
    mu_curr = _student_leg_mean(obs_curr)
    mu_prev = _student_leg_mean(obs_prev)
    mu_pert = _student_leg_mean(obs_pert)

    if obs_prev2 is not None:
        mu_prev2 = _student_leg_mean(obs_prev2)
        loss_t = (mu_curr - 2.0 * mu_prev + mu_prev2).square().sum(dim=-1).mean()
    else:
        loss_t = (mu_curr - mu_prev).square().sum(dim=-1).mean()
    loss_s = (mu_curr - mu_pert).square().sum(dim=-1).mean()
    total = float(temporal_weight) * loss_t + float(spatial_weight) * loss_s
    if not bool(torch.isfinite(total)):
        return 0.0, 0.0

    caps_optimizer.zero_grad(set_to_none=True)
    total.backward()
    params = [p for g in caps_optimizer.param_groups for p in g["params"] if p.grad is not None]
    if params and float(max_grad_norm) > 0.0:
        torch.nn.utils.clip_grad_norm_(params, float(max_grad_norm))
    caps_optimizer.step()
    return float(loss_t.detach().item()), float(loss_s.detach().item())


SMOOTH_MIRROR_TERRAINS = ("flat", "hf_pyramid_slope", "hf_pyramid_slope_inv")


def extract_smooth_mirror_mask(raw_env, alg) -> torch.Tensor | None:
    """Return a [num_envs] bool mask in [teacher, student] storage order (True strictly on flat/slopes)."""
    if raw_env is None or alg is None:
        return None
    try:
        from go2_rl_lab.utils.terrains import get_assigned_terrain_masks
        masks = get_assigned_terrain_masks(raw_env)
    except Exception:
        return None
    if not masks:
        return None
    t_idxs = getattr(alg, "teacher_env_idxs", None)
    s_idxs = getattr(alg, "student_env_idxs", None)
    if t_idxs is None or s_idxs is None:
        return None
    sample_mask = next(iter(masks.values()))
    smooth = torch.zeros_like(sample_mask, dtype=torch.bool)
    for name in SMOOTH_MIRROR_TERRAINS:
        m = masks.get(name)
        if m is not None:
            smooth = smooth | m.to(device=smooth.device, dtype=torch.bool)
    t_idxs = t_idxs.to(device=smooth.device, dtype=torch.long)
    s_idxs = s_idxs.to(device=smooth.device, dtype=torch.long)
    return torch.cat([smooth[t_idxs], smooth[s_idxs]], dim=0)


class TerrainMaskedPpoMirror:
    """Ground-truth terrain-masked PPO joint mirror adapter (0% rsl_rl edits, 0% stair-platform leakage).

    Records exact assigned smooth-terrain masks (flat / hf_pyramid_slope / hf_pyramid_slope_inv) at every
    rollout step before ``env.step()`` and intersects them with geometric planarity (``min_speed_mps=0.0``)
    inside ``MoECTS._mirror_planar_mask`` so PPO's joint ``mirror_loss`` and Student Encoder's
    ``stu_mirror_loss`` cover the full ``0.0-3.5 m/s`` flat speed band without ever touching stair platforms.
    """

    def __init__(self, alg, raw_env):
        self.alg = alg
        self.raw_env = raw_env
        self._rollout_mask: torch.Tensor | None = None
        self._t_mask: torch.Tensor | None = None
        self._s_mask: torch.Tensor | None = None
        self._upstream_act = alg.act
        self._upstream_mbg = alg._mini_batch_generator
        self._upstream_mpm = alg._mirror_planar_mask

    def record_step(self) -> bool:
        storage = getattr(self.alg, "storage", None)
        if storage is None:
            return False
        m_step = extract_smooth_mirror_mask(self.raw_env, self.alg)
        if m_step is None:
            return False
        t_steps = int(getattr(storage, "num_transitions_per_env", 0))
        step_idx = int(getattr(storage, "step", -1))
        if t_steps <= 0 or not (0 <= step_idx < t_steps):
            return False
        if (
            self._rollout_mask is None
            or self._rollout_mask.shape != (t_steps, len(m_step))
            or self._rollout_mask.device != m_step.device
        ):
            self._rollout_mask = torch.zeros((t_steps, len(m_step)), dtype=torch.bool, device=m_step.device)
        self._rollout_mask[step_idx].copy_(m_step)
        return True

    def wrapped_act(self, obs):
        self.record_step()
        return self._upstream_act(obs)

    def wrapped_mini_batch_generator(self, teacher_samples, batch_indices):
        teacher_indices, student_indices = batch_indices
        num_mb = int(self.alg.num_mini_batches)
        tbs = len(teacher_indices) // num_mb
        sbs = len(student_indices) // num_mb
        smooth_flat = (
            self._rollout_mask.transpose(0, 1).flatten(0, 1)
            if self._rollout_mask is not None
            else None
        )
        gen = self._upstream_mbg(teacher_samples, batch_indices)
        try:
            for batch_i, batch in enumerate(gen):
                if smooth_flat is not None:
                    mb = batch_i % num_mb
                    ti = teacher_indices[mb * tbs : (mb + 1) * tbs].to(device=smooth_flat.device)
                    si = student_indices[mb * sbs : (mb + 1) * sbs].to(device=smooth_flat.device)
                    self._t_mask = smooth_flat[ti]
                    self._s_mask = smooth_flat[si]
                else:
                    self._t_mask = None
                    self._s_mask = None
                yield batch
        finally:
            self._t_mask = None
            self._s_mask = None

    def mirror_planar_mask(self, obs_batch, start: int, count: int, ref: torch.Tensor) -> torch.Tensor:
        terr_mask = self._t_mask if int(start) == 0 else self._s_mask
        if terr_mask is None or int(terr_mask.shape[0]) != int(count):
            return self._upstream_mpm(obs_batch, start, count, ref)
        out = terr_mask.to(device=ref.device, dtype=ref.dtype)
        mapper = getattr(getattr(self.alg, "symmetry", None), "mapper", None)
        if mapper is not None and hasattr(mapper, "planar_mask") and "critic" in obs_batch.keys():
            critic_slice = obs_batch["critic"][start : start + count]
            if critic_slice.shape[-1] == 309:
                with torch.no_grad():
                    geom = mapper.planar_mask(critic_slice, min_speed_mps=0.0).to(device=ref.device, dtype=ref.dtype)
                out = out * geom
        return out

    def install(self) -> None:
        self.alg.act = self.wrapped_act
        self.alg._mini_batch_generator = self.wrapped_mini_batch_generator
        self.alg._mirror_planar_mask = self.mirror_planar_mask

    def uninstall(self) -> None:
        self.alg.act = self._upstream_act
        self.alg._mini_batch_generator = self._upstream_mbg
        self.alg._mirror_planar_mask = self._upstream_mpm


def sample_smooth_terrain_mirror_batch(
    alg,
    raw_env,
    max_batch: int = SMOOTH_TERRAIN_MIRROR_BATCH_SIZE,
) -> torch.Tensor | None:
    """Snapshot student 530-dim histories strictly from smooth rolling terrains (0% stair platforms).

    Uses exact assigned terrain masks (flat / hf_pyramid_slope / hf_pyramid_slope_inv) intersected
    with a suffix-done mask so no step prior to a terrain-rebalancing reset can ever leak stair
    approach platforms into mirror consistency, while covering all flat speeds (0.0-3.5 m/s).
    """
    storage = getattr(alg, "storage", None)
    if storage is None or raw_env is None:
        return None
    obs_td = getattr(storage, "observations", None)
    dones = getattr(storage, "dones", None)
    if obs_td is None or dones is None:
        return None
    try:
        has_policy = "policy" in obs_td.keys()
    except Exception:
        has_policy = False
    if not has_policy:
        return None
    pol = obs_td["policy"]
    if pol.dim() != 3 or pol.shape[0] < 1 or pol.shape[-1] != 530:
        return None
    t_envs = int(getattr(alg, "teacher_num_envs", 0))
    stu_pol = pol[:, t_envs:, :]
    if stu_pol.shape[1] < 1:
        return None
    try:
        from go2_rl_lab.utils.terrains import get_assigned_terrain_masks
        masks = get_assigned_terrain_masks(raw_env)
    except Exception:
        return None
    if not masks:
        return None
    num_envs = int(pol.shape[1])
    smooth_mask = torch.zeros(num_envs, dtype=torch.bool, device=pol.device)
    matched = False
    for name in SMOOTH_MIRROR_TERRAINS:
        m = masks.get(name)
        if m is not None and int(m.numel()) == num_envs:
            smooth_mask |= m.to(device=pol.device, dtype=torch.bool)
            matched = True
    if not matched:
        return None
    stu_smooth = smooth_mask[t_envs:]
    if not bool(stu_smooth.any()):
        return None
    stu_dones = (dones[:, t_envs:].squeeze(-1) > 0).to(dtype=torch.long)
    suffix_dones = torch.flip(torch.cumsum(torch.flip(stu_dones, dims=[0]), dim=0), dims=[0])
    valid = (suffix_dones == 0) & stu_smooth.unsqueeze(0)
    if not bool(valid.any()):
        return None
    samples = stu_pol[valid]
    if samples.shape[0] > int(max_batch):
        idx = torch.randperm(samples.shape[0], device=samples.device)[: int(max_batch)]
        samples = samples[idx]
    return samples.detach().clone()


def apply_smooth_mirror_consistency_step(
    policy,
    mapper,
    optimizer: torch.optim.Optimizer,
    obs_hist: torch.Tensor,
    *,
    lr: float,
    weight: float = SMOOTH_TERRAIN_MIRROR_WEIGHT,
    max_grad_norm: float = SMOOTH_TERRAIN_MIRROR_MAX_GRAD_NORM,
) -> float:
    """One bounded sagittal mirror-consistency step on deterministic 16-DoF student outputs.

    Enforces ``mu(s) == reverse_joints(mu(mirror(s)))`` across all speeds (including 0.6-1.0 m/s
    where PPO's high-speed planar_mask is inactive) exclusively on verified flat/slope histories.
    """
    if float(weight) <= 0.0 or mapper is None or obs_hist is None or obs_hist.shape[0] == 0:
        return 0.0
    required = ("student_moe_encoder", "actor", "actor_obs_normalizer", "single_obs_normalizer")
    if not all(hasattr(policy, attr) for attr in required):
        return 0.0

    for group in optimizer.param_groups:
        group["lr"] = float(lr)

    with torch.no_grad():
        obs_mir = mapper.reverse_frame(obs_hist.reshape(obs_hist.shape[0], 10, 53)).reshape_as(obs_hist)
        norm_h = policy.actor_obs_normalizer(obs_hist)
        norm_f = policy.single_obs_normalizer(obs_hist[:, -53:])
        norm_hm = policy.actor_obs_normalizer(obs_mir)
        norm_fm = policy.single_obs_normalizer(obs_mir[:, -53:])

    def _student_mean(nh: torch.Tensor, nf: torch.Tensor) -> torch.Tensor:
        latent, _ = policy.student_moe_encoder(nh)
        out = policy.actor(torch.cat((latent, nf), dim=-1))
        return out[:, 0, :] if getattr(policy, "state_dependent_std", False) else out

    mu = _student_mean(norm_h, norm_f)
    mu_m = _student_mean(norm_hm, norm_fm)
    loss_raw = (mu - mapper.reverse_joints(mu_m)).square().mean()
    total = float(weight) * loss_raw
    if not bool(torch.isfinite(total)):
        return 0.0

    optimizer.zero_grad(set_to_none=True)
    total.backward()
    params = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
    if params and float(max_grad_norm) > 0.0:
        torch.nn.utils.clip_grad_norm_(params, float(max_grad_norm))
    optimizer.step()
    return float(loss_raw.detach().item())


class ThunderMoeCtsRunner(MoeCtsRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        train_cfg = copy.deepcopy(train_cfg)  # upstream consumes class_name keys
        contract = train_cfg.get("newpose_compat", {})
        self.critic_dim = int(contract.get("critic_dim", 309))
        self.cumulative_target = int(contract.get("cumulative_target", 20000))
        if self.cumulative_target not in (20000, 100000) or contract.get("history_layout") != HISTORY_LAYOUT:
            raise ValueError("Explicit Thunder history layout and supported cumulative target are required")
        symmetry = train_cfg.get("algorithm", {}).get("symmetry_cfg") or {}
        if symmetry.get("use_symmetric_augmentation", False) and symmetry.get("symmetry_class") != (
                "thunder_lab3.tasks.thunder.mdp.symmetry:ThunderSymmetry"):
            raise ValueError("Thunder requires its own 16-action symmetry mapping")
        if train_cfg.get("robogauge", {}).get("enabled", False):
            raise ValueError("Go2 RoboGauge export/task must be disabled for Thunder")
        declared_layout = getattr(env.cfg, "newpose_history_layout", None)
        if declared_layout != HISTORY_LAYOUT:
            raise ValueError("Environment must explicitly declare frame-major Thunder history")
        if getattr(env.cfg, "newpose_timeout_bootstrap", None) != "terminal_observation":
            raise ValueError("Environment must declare terminal-observation timeout bootstrapping")
        if not getattr(env.cfg, "compute_final_obs", False):
            raise ValueError("compute_final_obs=True is required for the old NEWPOSE timeout semantics")
        if getattr(env.cfg, "is_finite_horizon", False):
            raise ValueError("Old NEWPOSE uses time-limit bootstrapping, not a finite-horizon terminal value")
        validate_observations(env.get_observations(), self.critic_dim)
        self.completed_updates = 0
        self._prior_cumulative_updates = 0
        self._curriculum_schedule = None
        self._warmstart_sync_pending = False
        self._is_warmstart_run = False
        self._active_actor_lr_cap = None
        self._checkpoint_loaded = False
        self._native_run = getattr(env.cfg, "newpose_physics_schema", None) == "newton_mjwarp_triangle_v1"
        self._optimizer_loaded = self._native_run
        self._resume_course_pending = False
        self._compat_signature = None
        self._compat_provenance = None
        self._environment_state = None
        raw_env = getattr(env, "unwrapped", env)
        if log_dir is not None:
            try:
                raw_env._thunder_log_dir = str(log_dir)
            except Exception:
                pass
        self._training_contract = training_contract(raw_env) if self._native_run else None
        if self._native_run:
            self._training_contract.update(network=copy.deepcopy(train_cfg["policy"]),
                                           algorithm=copy.deepcopy(train_cfg["algorithm"]),
                                           rollout_steps=train_cfg["num_steps_per_env"],
                                           clip_rewards=train_cfg.get("clip_rewards"),
                                           clip_actions=train_cfg.get("clip_actions"))
            self._training_contract['cumulative_target'] = self.cumulative_target
            self._compat_signature = fresh_signature(self.critic_dim)
            self._compat_provenance = {
                "initialization": "random",
                "run_id": uuid.uuid4().hex,
                "upstream_commit": UPSTREAM_COMMIT,
                "prior_cumulative_updates": 0,
                "cumulative_updates": 0,
                "speed_curriculum_iter": 0.0,
            }
            self.environment_resume_status = {"mode": "fresh_random_initialization", "start_update": 0}
        super().__init__(env, train_cfg, log_dir, device)
        self._base_mirror_loss_coef = float(getattr(self.alg, "mirror_loss_coef", 0.0) or 0.0)
        self._caps_optimizer = None
        if self._native_run and hasattr(self.alg, "policy"):
            pol = self.alg.policy
            if hasattr(pol, "student_moe_encoder") and hasattr(pol, "actor"):
                caps_params = list(pol.actor.parameters()) + list(pol.student_moe_encoder.parameters())
                if caps_params:
                    self._caps_optimizer = torch.optim.Adam(caps_params, lr=float(CAPS_MAX_LR))

    def load(self, path, load_optimizer=True, map_location=None):
        warmstart = os.environ.get("NEWPOSE_WARMSTART_WEIGHTS_ONLY") == "1"
        # The upstream play entry loads with its default True; playback and warmstart never resume optimizers/course.
        if os.environ.get("NEWPOSE_RUN_MODE") == "play" or warmstart:
            load_optimizer = False
        saved = load_checkpoint(path, self.critic_dim, map_location or self.device)
        validate_for_algorithm(saved, self.alg)
        native = saved["compat_format"] == FRESH_FORMAT
        if native != self._native_run:
            raise ValueError("Checkpoint lineage and task differ: select the fresh task, or --legacy for 19538 playback")
        raw_env = getattr(self.env, "unwrapped", self.env)
        if warmstart:
            if not native:
                raise ValueError("Warmstart weights-only requires a native fresh-run checkpoint")
            allow_urdf_change = os.environ.get("NEWPOSE_WARMSTART_ALLOW_URDF_CHANGE") == "1"
            locked_fields = ("network",) if allow_urdf_change else ("urdf_sha256", "network")
            for key in locked_fields:
                if self._training_contract.get(key) != saved["training_contract"].get(key):
                    raise ValueError(f"Thunder warmstart mismatch on locked field: {key}")
            infos = super()._load_checkpoint_state(saved, load_optimizer=False)
            self.completed_updates = 0
            self.current_learning_iteration = 0
            self._checkpoint_loaded = True
            self._optimizer_loaded = True
            self._resume_course_pending = False
            self._environment_state = None
            saved_prov = saved.get("compat_provenance") or {}
            source_local_updates = int(saved["completed_updates"])
            prior_env = os.environ.get("NEWPOSE_WARMSTART_PRIOR_UPDATES")
            if prior_env:
                prior_updates = int(prior_env)
                if prior_updates < source_local_updates:
                    raise ValueError(
                        f"NEWPOSE_WARMSTART_PRIOR_UPDATES ({prior_updates}) cannot be less than "
                        f"source completed_updates ({source_local_updates})"
                    )
            else:
                prior_updates = max(int(saved_prov.get("cumulative_updates") or 0), source_local_updates)

            start_env = os.environ.get("NEWPOSE_WARMSTART_SPEED_START_ITER")
            if start_env:
                speed_start_iter = float(start_env)
                if not math.isfinite(speed_start_iter) or speed_start_iter < 0.0:
                    raise ValueError("NEWPOSE_WARMSTART_SPEED_START_ITER must be finite and non-negative")
            elif saved_prov.get("speed_curriculum_iter") is not None:
                speed_start_iter = float(saved_prov["speed_curriculum_iter"])
            else:
                saved_steps = (saved.get("environment_state") or {}).get("common_step_counter")
                rollout_steps = (
                    (saved.get("training_contract") or {}).get("rollout_steps")
                    or self.cfg.get("num_steps_per_env")
                    or 24
                )
                speed_start_iter = (
                    float(saved_steps) / float(rollout_steps)
                    if saved_steps is not None
                    else float(source_local_updates)
                )

            rate_env = os.environ.get("NEWPOSE_WARMSTART_SPEED_CATCHUP_RATE")
            if rate_env:
                speed_catchup_rate = float(rate_env)
                if not math.isfinite(speed_catchup_rate) or speed_catchup_rate < 0.0:
                    raise ValueError("NEWPOSE_WARMSTART_SPEED_CATCHUP_RATE must be finite and non-negative")
            else:
                speed_catchup_rate = float(WARMSTART_SPEED_CATCHUP_RATE)

            min_std_env = os.environ.get("NEWPOSE_WARMSTART_MIN_STD")
            warmstart_min_std = None
            if min_std_env:
                warmstart_min_std = float(min_std_env)
                if not math.isfinite(warmstart_min_std) or warmstart_min_std <= 0.0:
                    raise ValueError("NEWPOSE_WARMSTART_MIN_STD must be finite and positive")
                policy = self.alg.policy
                clamped = False
                with torch.no_grad():
                    if getattr(policy, "std", None) is not None:
                        policy.std.clamp_min_(warmstart_min_std)
                        clamped = True
                    if getattr(policy, "log_std", None) is not None:
                        policy.log_std.clamp_min_(math.log(warmstart_min_std))
                        clamped = True
                if not clamped:
                    raise ValueError("Policy exposes neither std nor log_std for NEWPOSE_WARMSTART_MIN_STD")

            max_std_env = os.environ.get("NEWPOSE_WARMSTART_MAX_STD")
            if max_std_env:
                warmstart_max_std = float(max_std_env)
                if not math.isfinite(warmstart_max_std) or warmstart_max_std <= 0.0:
                    raise ValueError("NEWPOSE_WARMSTART_MAX_STD must be finite and positive")
                policy = self.alg.policy
                with torch.no_grad():
                    if getattr(policy, "std", None) is not None:
                        policy.std.clamp_max_(warmstart_max_std)
                    if getattr(policy, "log_std", None) is not None:
                        policy.log_std.clamp_max_(math.log(warmstart_max_std))
                print(f"NEWPOSE_WARMSTART_MAX_STD applied={warmstart_max_std:.4f}", flush=True)
            self._prior_cumulative_updates = int(prior_updates)
            self._is_warmstart_run = True
            self._curriculum_schedule = {
                "prior_updates": int(prior_updates),
                "speed_start_iter": float(speed_start_iter),
                "speed_catchup_rate": float(speed_catchup_rate),
            }
            raw_env._thunder_curriculum_schedule = dict(self._curriculum_schedule)
            self._warmstart_sync_pending = True
            # Cold-Adam warmstart protection: clamp initial Actor & Student MoE encoder LRs before it=1
            # so zero-momentum Adam never triggers KL=23.21 actor scramble or it=5 MoE router flip.
            init_lr = float(WARMSTART_INIT_LR)
            if hasattr(self.alg, "learning_rate"):
                self.alg.learning_rate = min(float(self.alg.learning_rate), init_lr)
            for opt_name in ("optimizer", "optimizer_stu_enc"):
                opt = getattr(self.alg, opt_name, None)
                if opt is not None:
                    for group in opt.param_groups:
                        group["lr"] = min(float(group["lr"]), init_lr)

            self._compat_signature = saved["signature"]
            self._compat_provenance = copy.deepcopy(self._compat_provenance)
            self._compat_provenance.update(
                initialization="warmstart_weights_only",
                warmstart_source_updates=source_local_updates,
                warmstart_source_contract_sha256=saved["training_contract"].get("sha256"),
                warmstart_source_urdf_sha256=saved["training_contract"].get("urdf_sha256"),
                warmstart_allow_urdf_change=allow_urdf_change,
                warmstart_source_run_id=saved_prov.get("run_id"),
                warmstart_min_std=warmstart_min_std,
                prior_cumulative_updates=int(prior_updates),
                cumulative_updates=int(prior_updates),
                speed_curriculum_start_iter=float(speed_start_iter),
                speed_curriculum_catchup_rate=float(speed_catchup_rate),
                speed_curriculum_iter=float(speed_start_iter),
            )
            self.environment_resume_status = {
                "mode": "warmstart_weights_only",
                "start_update": 0,
                "source_updates": source_local_updates,
                "prior_cumulative_updates": int(prior_updates),
                "speed_start_iter": float(speed_start_iter),
                "speed_catchup_rate": float(speed_catchup_rate),
                "warmstart_min_std": warmstart_min_std,
                "allow_urdf_change": allow_urdf_change,
                "course_restored": False,
                "physics_state_restored": False,
            }
            print("NEWPOSE_ENVIRONMENT_RESUME", self.environment_resume_status, flush=True)
            return infos
        if native and load_optimizer:
            if self._training_contract != saved["training_contract"]:
                raise ValueError("Native resume requires the saved task/asset/control/reward configuration")
            validate_course(raw_env, saved["environment_state"], saved["completed_updates"])
        infos = super()._load_checkpoint_state(saved, load_optimizer)
        # The upstream loader restores Adam lr but not alg.learning_rate.
        self.alg.learning_rate = float(saved["learning_rate"])
        self.completed_updates = int(saved["completed_updates"])
        self.current_learning_iteration = self.completed_updates
        self._checkpoint_loaded = True
        self._optimizer_loaded = bool(load_optimizer)
        self._native_run = native
        self._compat_signature = saved["signature"]
        self._compat_provenance = saved["compat_provenance"]
        self._environment_state = saved.get("environment_state")
        if native:
            saved_prov = self._compat_provenance or {}
            self._prior_cumulative_updates = int(saved_prov.get("prior_cumulative_updates", 0))
            self._is_warmstart_run = (
                saved_prov.get("initialization") == "warmstart_weights_only"
                or self._prior_cumulative_updates > 0
            )
            env_sched = (self._environment_state or {}).get("curriculum_schedule")
            self._curriculum_schedule = dict(env_sched) if env_sched is not None else None
            self._warmstart_sync_pending = False
            self._training_contract = saved["training_contract"]
            self._resume_course_pending = bool(load_optimizer)
            self.environment_resume_status = {"mode": "native_resume_pending" if load_optimizer else "diagnostic_fresh_course",
                                              "course_restored": False, "physics_state_restored": False}
        else:
            self.environment_resume_status = describe_state(self._environment_state, optimizer_loaded=load_optimizer)
        print("NEWPOSE_ENVIRONMENT_RESUME", self.environment_resume_status, flush=True)
        return infos

    def _validate_formal_continuation(self):
        require_formal_continuation(self)

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if not self._optimizer_loaded or (not self._native_run and not self._checkpoint_loaded):
            raise ValueError("Learning requires fresh native initialization or a verified resumable checkpoint")
        if isinstance(num_learning_iterations, bool) or not isinstance(num_learning_iterations, int):
            raise ValueError("Update budget must be an integer")
        if not 0 < num_learning_iterations <= self.cumulative_target - self.completed_updates:
            raise ValueError("Requested updates exceed remaining cumulative budget or are nonpositive")
        if self._native_run:
            if self._resume_course_pending:
                # Upstream train.py rewrites counters with iter+1 after load; restore at this boundary.
                self.environment_resume_status = restore_course(
                    getattr(self.env, "unwrapped", self.env), self._environment_state, self.completed_updates)
                self._resume_course_pending = False
                init_at_random_ep_len = False
            elif self._warmstart_sync_pending:
                # Upstream train.py sets common_step_counter = (iter + 1) * num_steps_per_env after load();
                # reset local step counter to 0 and synchronize mature reward/command schedules before rollout.
                raw_env = getattr(self.env, "unwrapped", self.env)
                raw_env.common_step_counter = 0
                if self._curriculum_schedule is not None:
                    raw_env._thunder_curriculum_schedule = dict(self._curriculum_schedule)
                if getattr(raw_env, "reward_manager", None) is not None:
                    curriculum_cfg = getattr(getattr(raw_env, "cfg", None), "curriculum", None)
                    for name in ("base_linear_velocity_z", "base_height", "undesired_contacts"):
                        term = getattr(curriculum_cfg, name, None)
                        if term is not None:
                            term.func(raw_env, env_ids=None, **term.params)
                if getattr(raw_env, "command_manager", None) is not None:
                    cmd = raw_env.command_manager.get_term("base_velocity")
                    if cmd is not None and hasattr(cmd, "_update_command_range_curriculum"):
                        cmd._update_command_range_curriculum()
                        if hasattr(cmd, "_update_limit_vel_curriculum"):
                            cmd._update_limit_vel_curriculum()
                        if hasattr(cmd, "_update_env_command_ranges"):
                            cmd._update_env_command_ranges()
                        if hasattr(cmd, "reset"):
                            cmd.reset()
                apply_warmstart_stair_stratification(
                    raw_env,
                    teacher_env_idxs=getattr(self.alg, "teacher_env_idxs", None),
                    student_env_idxs=getattr(self.alg, "student_env_idxs", None),
                )
                self._warmstart_sync_pending = False
            apply_static_terrain_shares(getattr(self.env, "unwrapped", self.env))
        else:
            self._validate_formal_continuation()
        self.current_learning_iteration = self.completed_updates
        if self._native_run and self.completed_updates == 0 and self.logger.log_dir is not None:
            self.save(Path(self.logger.log_dir) / "model_0.pt")
        upstream_update = self.alg.update
        upstream_process = self.alg.process_env_step
        upstream_adapt = getattr(self.alg, "_adapt_learning_rate", None)

        def _clamp_actor_lr(cap: float | None):
            if cap is None:
                return
            if hasattr(self.alg, "learning_rate") and float(self.alg.learning_rate) > cap:
                self.alg.learning_rate = float(cap)
            opt = getattr(self.alg, "optimizer", None)
            if opt is not None:
                for group in opt.param_groups:
                    if float(group["lr"]) > cap:
                        group["lr"] = float(cap)

        def capped_adapt(*args, **kwargs):
            out = upstream_adapt(*args, **kwargs)
            _clamp_actor_lr(self._active_actor_lr_cap)
            return out

        def counted_update():
            caps_pairs = None
            smooth_mirror_batch = None
            if self._native_run:
                raw_env = getattr(self.env, "unwrapped", self.env)
                poll_dynamic_weights(raw_env, iteration=self.completed_updates, poll_interval_iters=10)
                ent, kl, stu_lr = scheduled_ppo_hyperparams(
                    self.completed_updates,
                    self._prior_cumulative_updates,
                )
                actor_lr_cap = None
                if self._is_warmstart_run:
                    in_critic_warmup = int(self.completed_updates) < int(WARMSTART_CRITIC_WARMUP_ITERS)
                    if hasattr(self.alg, "critic_only_warmup"):
                        prev_w = bool(getattr(self.alg, "critic_only_warmup", False))
                        self.alg.critic_only_warmup = in_critic_warmup
                        if self.completed_updates == 0 and in_critic_warmup:
                            print(f"NEWPOSE_CRITIC_WARMUP_START iters={int(WARMSTART_CRITIC_WARMUP_ITERS)}", flush=True)
                        elif prev_w and not in_critic_warmup:
                            print(f"NEWPOSE_CRITIC_WARMUP_DONE at_iter={int(self.completed_updates)}", flush=True)
                    actor_lr_cap, stu_lr, mir_coef = scheduled_warmstart_protection(
                        self.completed_updates,
                        self._base_mirror_loss_coef,
                    )
                    if hasattr(self.alg, "mirror_loss_coef") and self._base_mirror_loss_coef > 0.0:
                        self.alg.mirror_loss_coef = mir_coef
                self._active_actor_lr_cap = actor_lr_cap
                _clamp_actor_lr(actor_lr_cap)
                if hasattr(self.alg, "entropy_coef"):
                    self.alg.entropy_coef = ent
                if hasattr(self.alg, "desired_kl"):
                    self.alg.desired_kl = kl
                stu_opt = getattr(self.alg, "optimizer_stu_enc", None)
                if stu_opt is not None:
                    for group in stu_opt.param_groups:
                        group["lr"] = stu_lr
                if self._caps_optimizer is not None and (CAPS_TEMPORAL_WEIGHT > 0.0 or CAPS_SPATIAL_WEIGHT > 0.0):
                    caps_pairs = sample_caps_student_pairs(self.alg)
                if (
                    self._caps_optimizer is not None
                    and SMOOTH_TERRAIN_MIRROR_WEIGHT > 0.0
                    and getattr(getattr(self.alg, "symmetry", None), "mapper", None) is not None
                ):
                    smooth_mirror_batch = sample_smooth_terrain_mirror_batch(self.alg, raw_env)
            result = upstream_update()
            if self._native_run:
                _clamp_actor_lr(self._active_actor_lr_cap)
            if caps_pairs is not None and self._caps_optimizer is not None:
                caps_lr = min(
                    float(CAPS_MAX_LR),
                    float(getattr(self.alg, "learning_rate", CAPS_MAX_LR)) * float(CAPS_LR_SCALE),
                )
                caps_t, caps_s = apply_leg_caps_smoothness_step(
                    self.alg.policy,
                    self._caps_optimizer,
                    caps_pairs[1],
                    caps_pairs[2],
                    lr=caps_lr,
                    obs_prev2=caps_pairs[0],
                )
                if isinstance(result, dict):
                    result["caps_temporal"] = caps_t
                    result["caps_spatial"] = caps_s
            if smooth_mirror_batch is not None and self._caps_optimizer is not None:
                mir_lr = min(
                    float(SMOOTH_TERRAIN_MIRROR_MAX_LR),
                    float(getattr(self.alg, "learning_rate", SMOOTH_TERRAIN_MIRROR_MAX_LR))
                    * float(SMOOTH_TERRAIN_MIRROR_LR_SCALE),
                )
                sm_loss = apply_smooth_mirror_consistency_step(
                    self.alg.policy,
                    self.alg.symmetry.mapper,
                    self._caps_optimizer,
                    smooth_mirror_batch,
                    lr=mir_lr,
                )
                if isinstance(result, dict):
                    result["smooth_mirror"] = sm_loss
            self.completed_updates += 1
            return result

        def terminal_process(obs, rewards, dones, extras):
            raw_env = getattr(self.env, "unwrapped", self.env)
            terminated = getattr(raw_env, "reset_terminated", None)
            corrected, clean_extras, count = terminal_timeout_reward(
                self.alg, rewards, dones, extras, terminated)
            self.terminal_bootstraps += count
            return upstream_process(obs, corrected, dones, clean_extras)

        self.terminal_bootstraps = 0
        self.alg.update = counted_update
        self.alg.process_env_step = terminal_process
        if upstream_adapt is not None:
            self.alg._adapt_learning_rate = capped_adapt
        if self._native_run:
            print(
                f"NEWPOSE_PLANAR_MIRROR min_speed={SYMMETRY_MIRROR_MIN_SPEED_MPS:.2f} "
                f"min_yaw={SYMMETRY_MIRROR_MIN_YAW_RAD_S:.2f} "
                f"min_lat={SYMMETRY_MIRROR_MIN_LAT_MPS:.2f} "
                f"warmstart_protect={self._is_warmstart_run}",
                flush=True,
            )
        try:
            return super().learn(num_learning_iterations, init_at_random_ep_len)
        finally:
            self.alg.update = upstream_update
            self.alg.process_env_step = upstream_process
            if upstream_adapt is not None:
                self.alg._adapt_learning_rate = upstream_adapt
            self._active_actor_lr_cap = None
            self.current_learning_iteration = self.completed_updates

    def _checkpoint_state(self, infos):
        if not self._optimizer_loaded or (not self._native_run and not self._checkpoint_loaded):
            raise ValueError("A training checkpoint requires initialized or restored model and both optimizers")
        result = super()._checkpoint_state(infos)
        prov = copy.deepcopy(self._compat_provenance)
        if self._native_run:
            self._environment_state = capture_course(getattr(self.env, "unwrapped", self.env), self.completed_updates)
            sched = self._curriculum_schedule or {}
            prior = int(self._prior_cumulative_updates)
            start = float(sched.get("speed_start_iter", 0.0))
            rate = float(sched.get("speed_catchup_rate", WARMSTART_SPEED_CATCHUP_RATE))
            prov["prior_cumulative_updates"] = prior
            prov["cumulative_updates"] = prior + int(self.completed_updates)
            prov["speed_curriculum_iter"] = float(
                effective_speed_curriculum_iter(self.completed_updates, prior, start, rate)
            )
            self._compat_provenance = prov
        result.update(compat_format=FRESH_FORMAT if self._native_run else FORMAT, history_layout=HISTORY_LAYOUT,
                      signature=self._compat_signature, compat_provenance=prov,
                      completed_updates=self.completed_updates, iter=self.completed_updates,
                      timeout_bootstrap="terminal_observation",
                      environment_state=self._environment_state,
                      environment_resume_status=self.environment_resume_status,
                      learning_rate=float(self.alg.learning_rate), upstream_commit=UPSTREAM_COMMIT)
        if self._native_run:
            result["training_contract"] = self._training_contract
        return result

    def save(self, path, infos=None, *, iteration=None, final=False):
        # Upstream names files by zero-based it; label by successful updates here.
        destination = Path(path)
        if re.fullmatch(r"model_\d+\.pt", destination.name):
            destination = destination.with_name(f"model_{self.completed_updates}.pt")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        torch.save(self._checkpoint_state(infos), temporary)
        os.replace(temporary, destination)
        self._after_save(self.completed_updates, final)

    def export_policy_as_jit(self, path, normalizer=None, filename="policy.pt", **kwargs):
        if normalizer is not None and normalizer is not self.alg.policy.actor_obs_normalizer:
            raise ValueError("A substituted normalizer changes the frozen deployment contract")
        return export_jit(self.alg.policy, path, filename)

    def export_policy_as_onnx(self, path, normalizer=None, filename="policy.onnx", verbose=False):
        if normalizer is not None and normalizer is not self.alg.policy.actor_obs_normalizer:
            raise ValueError("A substituted normalizer changes the frozen deployment contract")
        return export_onnx(self.alg.policy, path, filename, verbose)
