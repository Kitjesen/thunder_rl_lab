"""Live dynamic scenario/ratio hot-reloader and MuJoCo weakness-to-ratio policy engine.

Pure Python + Torch (zero Isaac Lab imports) so every bound, normalization rule, EMA smoothing
step, terrain rebalancing transition, and MuJoCo-eval decision rule is unit-tested offline.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
from typing import Any

import torch

from .config import (
    CERAMIC_TILE_FRICTION_PROB,
    FRESH_TERRAIN_COL_COUNTS,
    SPLIT_FRICTION_PROB,
    STAIR_MANEUVER_PROB,
    STAIR_STRAIGHT_CMD_PROB,
    STATIC_TERRAIN_ENV_MULTIPLIERS,
)

DYNAMIC_TERRAIN_MIN_MULT = 0.40
DYNAMIC_TERRAIN_MAX_MULT = 2.50
DYNAMIC_REWARD_MIN_MULT = 0.65
DYNAMIC_REWARD_MAX_MULT = 1.50
DYNAMIC_FRICTION_MIN_PROB = 0.18
DYNAMIC_FRICTION_MAX_LOW_PROB = 0.26
DYNAMIC_FRICTION_MAX_SPLIT_PROB = 0.12
DYNAMIC_FRICTION_MAX_SUM_PROB = 0.36
DYNAMIC_REWARD_FORBIDDEN_TERMS = frozenset({
    "lin_vel_z_l2",
    "cropped_ground_height",
    "undesired_contacts",
})
DEFAULT_STAIR_SUBMIX_PROBS: tuple[float, float, float, float] = (0.14, 0.20, 0.32, 0.34)


def _clamp_finite(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(f):
        return float(default)
    return max(float(lo), min(float(hi), f))


def clamp_and_normalize_terrain_shares(
    terrain_multipliers: Mapping[str, float] | None,
    nominal_cols: Mapping[str, int] = FRESH_TERRAIN_COL_COUNTS,
    *,
    min_mult: float = DYNAMIC_TERRAIN_MIN_MULT,
    max_mult: float = DYNAMIC_TERRAIN_MAX_MULT,
    allow_zero: bool = False,
) -> dict[str, float]:
    """Clamp per-terrain multipliers to ``[min_mult, max_mult]`` (preserving exact 0.0 when ``allow_zero=True``)."""
    mults = terrain_multipliers or {}
    raw: dict[str, float] = {}
    for name, cols in nominal_cols.items():
        if int(cols) <= 0:
            continue
        v_raw = mults.get(name, 1.0)
        if allow_zero:
            try:
                vf = float(v_raw)
            except (TypeError, ValueError):
                vf = 1.0
            if math.isfinite(vf) and vf <= 0.0:
                raw[name] = 0.0
                continue
        m = _clamp_finite(v_raw, min_mult, max_mult, 1.0)
        raw[name] = float(cols) * m
    total = sum(raw.values())
    if total <= 0.0:
        n = max(1, len(raw))
        return {name: 1.0 / n for name in raw}
    return {name: v / total for name, v in raw.items()}


def terrain_shares_to_column_probs(
    terrain_shares: Mapping[str, float],
    column_terrain_names: list[str] | tuple[str, ...],
) -> list[float]:
    """Spread normalized terrain family shares evenly across each family's generator columns."""
    counts: dict[str, int] = {}
    for name in column_terrain_names:
        counts[name] = counts.get(name, 0) + 1
    probs = [max(0.0, float(terrain_shares.get(name, 0.0))) / float(counts[name]) for name in column_terrain_names]
    total = sum(probs)
    if total <= 0.0:
        n = max(1, len(column_terrain_names))
        return [1.0 / n for _ in column_terrain_names]
    return [p / total for p in probs]


def sanitize_dynamic_payload(
    payload: Mapping[str, Any],
    nominal_cols: Mapping[str, int] = FRESH_TERRAIN_COL_COUNTS,
) -> dict[str, Any]:
    """Validate and bound a loaded ``dynamic_weights.json`` payload."""
    t_mults_in = payload.get("terrain_multipliers")
    if not isinstance(t_mults_in, Mapping):
        t_mults_in = {}
    t_mults = {
        name: _clamp_finite(t_mults_in.get(name, 1.0), DYNAMIC_TERRAIN_MIN_MULT, DYNAMIC_TERRAIN_MAX_MULT, 1.0)
        for name in nominal_cols
    }
    t_shares = clamp_and_normalize_terrain_shares(t_mults, nominal_cols)

    m_in = payload.get("maneuver_probs")
    if not isinstance(m_in, Mapping):
        m_in = {}
    submix_in = m_in.get("stair_submix_probs", DEFAULT_STAIR_SUBMIX_PROBS)
    if isinstance(submix_in, (list, tuple)) and len(submix_in) == 4:
        raw_sub = [_clamp_finite(v, 0.05, 0.60, d) for v, d in zip(submix_in, DEFAULT_STAIR_SUBMIX_PROBS)]
    else:
        raw_sub = list(DEFAULT_STAIR_SUBMIX_PROBS)
    s_sum = sum(raw_sub)
    submix = tuple(v / s_sum for v in raw_sub)
    maneuver_cfg = {
        "stair_maneuver_prob": _clamp_finite(m_in.get("stair_maneuver_prob", STAIR_MANEUVER_PROB), 0.15, 0.50, STAIR_MANEUVER_PROB),
        "stair_straight_cmd_prob": _clamp_finite(m_in.get("stair_straight_cmd_prob", STAIR_STRAIGHT_CMD_PROB), 0.42, 0.78, STAIR_STRAIGHT_CMD_PROB),
        "stair_submix_probs": submix,
    }

    f_in = payload.get("friction_probs")
    if not isinstance(f_in, Mapping):
        f_in = {}
    p_low = _clamp_finite(f_in.get("low_friction_prob", CERAMIC_TILE_FRICTION_PROB), DYNAMIC_FRICTION_MIN_PROB, DYNAMIC_FRICTION_MAX_LOW_PROB, CERAMIC_TILE_FRICTION_PROB)
    p_split = _clamp_finite(f_in.get("split_friction_prob", SPLIT_FRICTION_PROB), 0.05, DYNAMIC_FRICTION_MAX_SPLIT_PROB, SPLIT_FRICTION_PROB)
    if p_low + p_split > DYNAMIC_FRICTION_MAX_SUM_PROB:
        scale = DYNAMIC_FRICTION_MAX_SUM_PROB / (p_low + p_split)
        p_low *= scale
        p_split *= scale
    friction_cfg = {
        "low_friction_prob": p_low,
        "split_friction_prob": p_split,
    }

    r_in = payload.get("reward_multipliers")
    if not isinstance(r_in, Mapping):
        r_in = {}
    reward_mults: dict[str, float] = {}
    for k, v in r_in.items():
        if not isinstance(k, str) or k in DYNAMIC_REWARD_FORBIDDEN_TERMS:
            continue
        reward_mults[k] = _clamp_finite(v, DYNAMIC_REWARD_MIN_MULT, DYNAMIC_REWARD_MAX_MULT, 1.0)

    return {
        "version": int(payload.get("version", 1)),
        "source_ckpt": str(payload.get("source_ckpt", "")),
        "terrain_multipliers": t_mults,
        "terrain_shares": t_shares,
        "maneuver_probs": maneuver_cfg,
        "friction_probs": friction_cfg,
        "reward_multipliers": reward_mults,
        "reasons": list(payload.get("reasons", [])) if isinstance(payload.get("reasons"), list) else [],
    }


def apply_static_terrain_shares(
    env,
    multipliers: Mapping[str, float] | None = STATIC_TERRAIN_ENV_MULTIPLIERS,
    nominal_cols: Mapping[str, int] = FRESH_TERRAIN_COL_COUNTS,
) -> bool:
    """Install immutable static per-terrain env-share targets once at startup (zero mid-run drift).

    Runs only on full mixed-terrain training environments (never on playback, fixed-level, or
    single-terrain eval envs) and never overwrites an active ``dynamic_weights.json`` assignment.
    """
    if not multipliers or getattr(env, "_thunder_dynamic_col_probs", None) is not None:
        return False
    terrain = getattr(getattr(env, "scene", None), "terrain", None)
    if terrain is None or getattr(getattr(terrain, "cfg", None), "fixed_level", None) is not None:
        return False
    gen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    sub_terrains = getattr(gen, "sub_terrains", None) if gen is not None else None
    if not sub_terrains or set(sub_terrains.keys()) != set(nominal_cols.keys()):
        return False

    lookup = getattr(terrain, "_position_lookup", None)
    if lookup is None:
        try:
            from go2_rl_lab.utils.terrains import get_terrain_position_lookup
            lookup = get_terrain_position_lookup(env)
        except Exception:
            lookup = None
    if lookup is None:
        return False

    shares = clamp_and_normalize_terrain_shares(
        multipliers,
        nominal_cols,
        min_mult=DYNAMIC_TERRAIN_MIN_MULT,
        max_mult=3.5,
        allow_zero=True,
    )
    col_names = [lookup.names[int(idx)] for idx in lookup.column_types.detach().cpu().tolist()]
    col_probs_list = terrain_shares_to_column_probs(shares, col_names)
    col_probs_t = torch.tensor(col_probs_list, dtype=torch.float32, device=env.device)
    env._thunder_dynamic_col_probs = col_probs_t
    env._thunder_dynamic_col_types = lookup.column_types.to(device=env.device, dtype=torch.long)
    env._thunder_dynamic_terrain_shares = dict(shares)
    # Immediately evacuate any initial envs placed on disabled (0.0-share) columns (e.g. mountain_platform_gap)
    t_types = getattr(terrain, "terrain_types", None)
    t_lvls = getattr(terrain, "terrain_levels", None)
    t_origins = getattr(terrain, "terrain_origins", None)
    e_origins = getattr(terrain, "env_origins", None)
    if t_types is not None and t_lvls is not None and t_origins is not None and e_origins is not None:
        if len(col_probs_t) > 0 and float(col_probs_t.sum()) > 0.0:
            zero_mask = col_probs_t[t_types.long()] <= 0.0
            if bool(zero_mask.any()):
                z_ids = torch.nonzero(zero_mask, as_tuple=False).flatten()
                new_cols = torch.multinomial(col_probs_t, len(z_ids), replacement=True).to(dtype=t_types.dtype)
                t_types[z_ids] = new_cols
                e_origins[z_ids] = t_origins[t_lvls[z_ids].long(), new_cols.long()]
                if hasattr(env, "_reset_idx"):
                    try:
                        env._reset_idx(z_ids)
                    except Exception:
                        pass

    top_shares = sorted(shares.items(), key=lambda kv: -kv[1])[:6]
    share_str = ", ".join(f"{k}:{v*100:.1f}%" for k, v in top_shares)
    print(f"NEWPOSE_STATIC_TERRAIN_SHARES top=[{share_str}]", flush=True)
    return True


def resolve_dynamic_weights_path(env) -> Path | None:
    """Resolve ``THUNDER_DYNAMIC_WEIGHTS_PATH`` or ``<log_dir>/dynamic_weights.json``."""
    override = os.environ.get("THUNDER_DYNAMIC_WEIGHTS_PATH", "").strip()
    if override:
        return Path(override)
    log_dir = getattr(env, "_thunder_log_dir", None)
    if log_dir:
        return Path(log_dir) / "dynamic_weights.json"
    return None


def _apply_reward_multipliers(env, reward_mults: Mapping[str, float]) -> dict[str, float]:
    rm = getattr(env, "reward_manager", None)
    if rm is None or not reward_mults:
        return {}
    baselines: dict[str, float] | None = getattr(env, "_thunder_baseline_reward_weights", None)
    if baselines is None:
        baselines = {}
        env._thunder_baseline_reward_weights = baselines
    applied: dict[str, float] = {}
    for term_name, mult in reward_mults.items():
        if term_name in DYNAMIC_REWARD_FORBIDDEN_TERMS:
            continue
        try:
            term_cfg = rm.get_term_cfg(term_name)
        except Exception:
            continue
        if term_name not in baselines:
            baselines[term_name] = float(term_cfg.weight)
        new_weight = float(baselines[term_name]) * float(mult)
        term_cfg.weight = new_weight
        rm.set_term_cfg(term_name, term_cfg)
        applied[term_name] = new_weight
    return applied


def _maybe_refresh_friction(env, friction_cfg: Mapping[str, float]) -> bool:
    prev = getattr(env, "_thunder_applied_friction_cfg", None)
    p_low = float(friction_cfg["low_friction_prob"])
    p_split = float(friction_cfg["split_friction_prob"])
    if prev is not None and abs(prev[0] - p_low) < 1e-4 and abs(prev[1] - p_split) < 1e-4:
        return False
    em = getattr(env, "event_manager", None)
    if em is None:
        return False
    try:
        term_cfg = em.get_term_cfg("randomize_rigid_body_material")
    except Exception:
        return False
    params = getattr(term_cfg, "params", None)
    if not isinstance(params, dict):
        return False
    params["low_friction_prob"] = p_low
    params["split_friction_prob"] = p_split
    try:
        term_obj = term_cfg.func
        if callable(term_obj) and hasattr(env, "num_envs"):
            all_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
            term_obj(env, all_ids, **params)
            env._thunder_applied_friction_cfg = (p_low, p_split)
            return True
    except Exception:
        return False
    return False


def poll_dynamic_weights(env, iteration: int, *, poll_interval_iters: int = 10) -> bool:
    """Cheaply poll ``dynamic_weights.json`` every ``poll_interval_iters`` iterations and apply updates."""
    if int(poll_interval_iters) > 1 and int(iteration) > 0 and (int(iteration) % int(poll_interval_iters)) != 0:
        return False
    path = resolve_dynamic_weights_path(env)
    if path is None or not path.is_file():
        return False
    try:
        stat = path.stat()
    except OSError:
        return False
    sig = (str(path), stat.st_mtime_ns, stat.st_size)
    if getattr(env, "_thunder_dynamic_weights_sig", None) == sig:
        return False
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(raw, Mapping):
        return False

    terrain = getattr(getattr(env, "scene", None), "terrain", None)
    gen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None) if terrain is not None else None
    nominal_cols = FRESH_TERRAIN_COL_COUNTS
    if gen is not None and getattr(gen, "sub_terrains", None):
        sub_names = list(gen.sub_terrains.keys())
        if set(sub_names) != set(nominal_cols.keys()):
            nominal_cols = {k: max(1, round(float(v.proportion) * int(gen.num_cols))) for k, v in gen.sub_terrains.items()}

    sanitized = sanitize_dynamic_payload(raw, nominal_cols=nominal_cols)

    # Resolve column probabilities against the generator's exact column -> terrain_name mapping.
    if terrain is not None and gen is not None and getattr(gen, "sub_terrains", None):
        lookup = getattr(terrain, "_position_lookup", None)
        if lookup is None:
            try:
                from go2_rl_lab.utils.terrains import get_terrain_position_lookup
                lookup = get_terrain_position_lookup(env)
            except Exception:
                lookup = None
        if lookup is not None:
            col_names = [lookup.names[int(idx)] for idx in lookup.column_types.detach().cpu().tolist()]
            col_probs_list = terrain_shares_to_column_probs(sanitized["terrain_shares"], col_names)
            env._thunder_dynamic_col_probs = torch.tensor(col_probs_list, dtype=torch.float32, device=env.device)
            env._thunder_dynamic_col_types = lookup.column_types.to(device=env.device, dtype=torch.long)

    env._thunder_dynamic_terrain_shares = dict(sanitized["terrain_shares"])
    env._thunder_dynamic_maneuver_cfg = dict(sanitized["maneuver_probs"])
    applied_rewards = _apply_reward_multipliers(env, sanitized["reward_multipliers"])
    friction_refreshed = _maybe_refresh_friction(env, sanitized["friction_probs"])
    env._thunder_dynamic_weights_sig = sig

    top_shares = sorted(sanitized["terrain_shares"].items(), key=lambda kv: -kv[1])[:6]
    share_str = ", ".join(f"{k}:{v*100:.1f}%" for k, v in top_shares)
    print(
        f"NEWPOSE_DYNAMIC_WEIGHTS_APPLIED iter={iteration} ckpt={sanitized['source_ckpt']} "
        f"top=[{share_str}] man={sanitized['maneuver_probs']['stair_maneuver_prob']:.2f} "
        f"submix={tuple(round(x, 2) for x in sanitized['maneuver_probs']['stair_submix_probs'])} "
        f"rew_updates={len(applied_rewards)} fric_refreshed={friction_refreshed}",
        flush=True,
    )
    return True


def rebalance_reset_env_terrains(
    env,
    reset_ids: torch.Tensor,
    terrain_names: list[str] | tuple[str, ...],
) -> bool:
    """Re-assign ONLY surplus resetting ``reset_ids`` into deficit families to match live shares.

    Surplus-only deficit migration eliminates the Wright-Fisher curriculum extinction bug where
    unconditional multinomial resampling evicted 80-97% of promoted L7-L9 environments out of
    their terrain family on every reset. Families at or below their target share experience 0%
    eviction so 100% of curriculum promotions are preserved; once target shares converge, steady-
    state migration drops to near zero.
    """
    col_probs = getattr(env, "_thunder_dynamic_col_probs", None)
    col_types = getattr(env, "_thunder_dynamic_col_types", None)
    if col_probs is None or col_types is None or len(reset_ids) == 0:
        return False
    terrain = getattr(getattr(env, "scene", None), "terrain", None)
    if terrain is None or getattr(getattr(terrain, "cfg", None), "fixed_level", None) is not None:
        return False
    if not (hasattr(terrain, "terrain_types") and hasattr(terrain, "terrain_levels") and hasattr(terrain, "terrain_origins")):
        return False

    device = terrain.terrain_types.device
    ids = reset_ids.to(device=device, dtype=torch.long)
    probs = col_probs.to(device=device, dtype=torch.float32)
    ctype = col_types.to(device=device, dtype=torch.long)
    num_fams = int(ctype.max().item()) + 1
    total_envs = int(terrain.terrain_types.shape[0])

    # Target and current per-family counts across ALL envs.
    fam_target_share = torch.zeros(num_fams, device=device, dtype=torch.float32)
    fam_target_share.scatter_add_(0, ctype, probs)
    s_tot = fam_target_share.sum().clamp_min(1.0e-9)
    fam_target_cnt = (fam_target_share / s_tot) * float(total_envs)

    all_fams = ctype[terrain.terrain_types]
    cur_cnt = torch.bincount(all_fams, minlength=num_fams).to(dtype=torch.float32)
    surplus = (cur_cnt - fam_target_cnt).clamp_min(0.0)
    deficit = (fam_target_cnt - cur_cnt).clamp_min(0.0)
    if float(deficit.sum().item()) <= 0.5 or float(surplus.sum().item()) <= 0.5:
        return False

    old_fams = all_fams[ids]
    reset_fam_cnt = torch.bincount(old_fams, minlength=num_fams).to(dtype=torch.float32).clamp_min(1.0)
    p_evict_fam = (surplus / reset_fam_cnt).clamp(0.0, 1.0)
    p_evict = p_evict_fam[old_fams]
    migrate_mask = (p_evict > 0.0) & (torch.rand(len(ids), device=device) < p_evict)
    if not bool(migrate_mask.any()):
        return False

    mig_pos = torch.nonzero(migrate_mask, as_tuple=False).flatten()
    mig_ids = ids[mig_pos]
    dest_probs = deficit / deficit.sum().clamp_min(1.0e-9)
    new_fams = torch.multinomial(dest_probs, num_samples=len(mig_ids), replacement=True).to(dtype=torch.long)

    # Map each destination family to one of its columns (weighted by probs within that family)
    # and draw a level from the destination family's live pool so curriculum is never shocked.
    new_cols = terrain.terrain_types[mig_ids].clone()
    new_levels = terrain.terrain_levels[mig_ids].clone()
    for fam_id in torch.unique(new_fams).tolist():
        dst_sel = new_fams == fam_id
        k_dst = int(dst_sel.sum().item())
        fam_cols = torch.nonzero(ctype == fam_id, as_tuple=False).flatten()
        if len(fam_cols) == 1:
            new_cols[dst_sel] = fam_cols[0].to(dtype=new_cols.dtype)
        elif len(fam_cols) > 1:
            fc_probs = probs[fam_cols]
            if float(fc_probs.sum().item()) <= 0.0:
                pick_c = torch.randint(0, len(fam_cols), (k_dst,), device=device)
            else:
                pick_c = torch.multinomial(fc_probs, num_samples=k_dst, replacement=True)
            new_cols[dst_sel] = fam_cols[pick_c].to(dtype=new_cols.dtype)
        src_pool = terrain.terrain_levels[all_fams == fam_id]
        if len(src_pool) > 0:
            pick_l = torch.randint(0, len(src_pool), (k_dst,), device=device)
            new_levels[dst_sel] = src_pool[pick_l]

    terrain.terrain_types[mig_ids] = new_cols
    terrain.terrain_levels[mig_ids] = new_levels
    terrain.env_origins[mig_ids] = terrain.terrain_origins[new_levels, new_cols]
    # Invalidate cached assigned terrain masks so reset_stair_aligned & curriculum stats see fresh assignments.
    if hasattr(terrain, "_assigned_terrain_masks"):
        terrain._assigned_terrain_masks = None
    min_mu = getattr(env, "_thunder_env_min_mu", None)
    f_term = getattr(env, "_thunder_floor_material_term", None)
    if min_mu is not None and f_term is not None:
        try:
            slope_fam_ids = [i for i, nm in enumerate(terrain_names) if nm in ("hf_pyramid_slope", "hf_pyramid_slope_inv")]
            if slope_fam_ids:
                in_slp_mig = torch.zeros(len(mig_ids), device=device, dtype=torch.bool)
                for sfid in slope_fam_ids:
                    in_slp_mig |= (new_fams == sfid)
                need_grip = in_slp_mig & (min_mu[mig_ids].to(device=device) < 0.85)
                if bool(need_grip.any()):
                    grip_ids = mig_ids[need_grip]
                    em = getattr(env, "event_manager", None)
                    params = dict(em.get_term_cfg("randomize_rigid_body_material").params) if em is not None else {}
                    if params:
                        f_term(env, grip_ids, **params)
        except Exception:
            pass
    return True


def compute_dynamic_weights_from_eval(
    metrics: Mapping[str, Any],
    prev_payload: Mapping[str, Any] | None = None,
    nominal_cols: Mapping[str, int] = FRESH_TERRAIN_COL_COUNTS,
    *,
    ema_alpha: float = 0.45,
    source_ckpt: str = "",
) -> dict[str, Any]:
    """Map real MuJoCo 76-scenario evaluation metrics to bounded live training ratios.

    Every adjustment is monotonic, bounded, EMA-smoothed against ``prev_payload``, and accompanied
    by explicit diagnostic ``reasons`` for full engineering auditability.
    """
    t_target: dict[str, float] = {k: 1.0 for k in nominal_cols}
    r_target: dict[str, float] = {
        "stair_straight_course_l2": 1.0,
        "stair_straight_alignment_bonus": 1.0,
        "hip_torque_deadband_l2": 1.0,
        "regen_bus_power_barrier_l2": 1.0,
        "pure_yaw_trot_rhythm": 1.0,
        "track_lin_vel_xy_exp": 1.0,
    }
    stair_man_prob = float(STAIR_MANEUVER_PROB)
    straight_cmd_prob = float(STAIR_STRAIGHT_CMD_PROB)
    sub_stop, sub_rev, sub_yaw, sub_creep = DEFAULT_STAIR_SUBMIX_PROBS
    p_low_fric = float(CERAMIC_TILE_FRICTION_PROB)
    p_split_fric = float(SPLIT_FRICTION_PROB)
    reasons: list[str] = []

    def _f(key: str, default: float) -> float:
        return _clamp_finite(metrics.get(key, default), -1e9, 1e9, default)

    # 1. Straightness / +y drift across 17/24cm & 25-step long stairs
    y17 = abs(_f("up17_080_y", 0.0))
    y24 = abs(_f("up24_080_y", 0.0))
    y_long = max(abs(_f("long25_17_y", 0.0)), abs(_f("long25_24_y", 0.0)))
    if max(y17, y24) > 0.12 or y_long > 0.25:
        sev = min(1.0, max((max(y17, y24) - 0.10) / 0.20, (y_long - 0.20) / 0.50))
        t_target["long_stairs_up"] = max(t_target["long_stairs_up"], 1.0 + 0.80 * sev)
        t_target["pyramid_stairs_inv"] = max(t_target["pyramid_stairs_inv"], 1.0 + 0.35 * sev)
        r_target["stair_straight_course_l2"] = max(r_target["stair_straight_course_l2"], 1.0 + 0.30 * sev)
        r_target["stair_straight_alignment_bonus"] = max(r_target["stair_straight_alignment_bonus"], 1.0 + 0.25 * sev)
        straight_cmd_prob = max(straight_cmd_prob, float(STAIR_STRAIGHT_CMD_PROB) + 0.10 * sev)
        reasons.append(f"straight_drift(y17={y17:.2f},y24={y24:.2f},yL={y_long:.2f})->boost long/up+straight")

    # 2. Wide-tread stairs (0.45 / 0.60 / 0.65 / 0.90 m & shin contact)
    w45_stp = _f("wide45_stp", 10.0)
    w60_y = abs(_f("wide60_y", 0.0))
    c4_03_y = abs(_f("c4_03_y", 0.0))
    w90_shin = _f("wide90_shin", 0.0)
    if w45_stp < 9.0 or w60_y > 0.30 or c4_03_y > 0.45 or w90_shin > 0.0:
        sev = min(1.0, max((10.0 - w45_stp) / 4.0, (w60_y - 0.25) / 0.60, (c4_03_y - 0.40) / 0.80, 1.0 if w90_shin > 0 else 0.0))
        t_target["wide_stairs_up"] = max(t_target["wide_stairs_up"], 1.0 + 0.85 * sev)
        t_target["wide_stairs_down"] = max(t_target["wide_stairs_down"], 1.0 + 0.50 * sev)
        reasons.append(f"wide_stairs(w45={w45_stp:.0f}/10,w60y={w60_y:.2f},c403y={c4_03_y:.2f},shin={w90_shin:.0f})->boost wide")

    # 3. Mid-stair 180 deg spot-yaw (C3_05) & moving stair turns
    c3_05_yaw = abs(_f("c3_05_yaw_deg", 180.0))
    if c3_05_yaw < 90.0:
        sev = min(1.0, (90.0 - c3_05_yaw) / 80.0)
        stair_man_prob = max(stair_man_prob, float(STAIR_MANEUVER_PROB) + 0.08 * sev)
        sub_yaw += 0.16 * sev
        sub_creep += 0.06 * sev
        r_target["pure_yaw_trot_rhythm"] = max(r_target["pure_yaw_trot_rhythm"], 1.0 + 0.35 * sev)
        reasons.append(f"mid_stair_yaw(C3_05={c3_05_yaw:.1f}deg<90)->boost spot_yaw+curve+trot_lift")

    # 4. Downstairs speed, mid-reversal stall (C2_03), shove falls (C8_02), and regen spikes (S2/C2_06/C8_02)
    c2_03_fail = str(metrics.get("c2_03_status", "PASS")).startswith("FAIL")
    c8_02_fail = str(metrics.get("c8_02_status", "PASS")).startswith("FAIL")
    dn17_095_vx = _f("dn17_095_vx", 0.65)
    s2_reg = _f("s2_reg_w", 400.0)
    c8_02_reg = _f("c8_02_reg_w", 1500.0)
    c2_06_reg = _f("c2_06_reg_w", 800.0)
    regen_high = s2_reg > 540.0 or c8_02_reg > 1950.0 or c2_06_reg > 950.0
    if c2_03_fail or c8_02_fail or dn17_095_vx < 0.56 or regen_high:
        sev = min(
            1.0,
            max(
                0.85 if (c2_03_fail or c8_02_fail) else 0.0,
                (0.60 - dn17_095_vx) / 0.25,
                (s2_reg - 500.0) / 300.0,
                (c8_02_reg - 1900.0) / 1000.0,
                (c2_06_reg - 900.0) / 500.0,
            ),
        )
        t_target["pyramid_stairs"] = max(t_target["pyramid_stairs"], 1.0 + 0.70 * sev)
        t_target["wide_stairs_down"] = max(t_target["wide_stairs_down"], 1.0 + 0.40 * sev)
        sub_rev += 0.10 * sev
        if c2_03_fail or dn17_095_vx < 0.40:
            # Never pile extra regen penalty onto a genuinely stalling downstairs policy; relax regen slightly first.
            # Decoupled from c8_02_fail so C8_02 shove flips boost pyramid_stairs without locking S2 regen at 0.85x.
            r_target["regen_bus_power_barrier_l2"] = min(r_target["regen_bus_power_barrier_l2"], 0.85)
            reasons.append(f"downstairs_stall(C2_03_fail={c2_03_fail},C8_02_fail={c8_02_fail},dn095={dn17_095_vx:.2f})->boost down+relax_regen")
        else:
            if regen_high:
                reg_sev = min(
                    1.0,
                    max((s2_reg - 500.0) / 300.0, (c8_02_reg - 1900.0) / 1000.0, (c2_06_reg - 900.0) / 500.0),
                )
                r_target["regen_bus_power_barrier_l2"] = max(r_target["regen_bus_power_barrier_l2"], 1.0 + 0.15 * reg_sev)
            reasons.append(f"downstairs(C2_03_fail={c2_03_fail},C8_02_fail={c8_02_fail},dn095={dn17_095_vx:.2f},S2={s2_reg:.0f}W,C802={c8_02_reg:.0f}W)->boost down" + ("+regen" if regen_high else ""))

    # 5. Upward stair velocity tracking (17/24cm)
    up17_vx = _f("up17_080_vx", 0.85)
    up24_vx = _f("up24_080_vx", 0.76)
    if up17_vx < 0.80 or up24_vx < 0.72:
        sev = min(1.0, max((0.83 - up17_vx) / 0.15, (0.75 - up24_vx) / 0.15))
        t_target["pyramid_stairs_inv"] = max(t_target["pyramid_stairs_inv"], 1.0 + 0.45 * sev)
        r_target["track_lin_vel_xy_exp"] = max(r_target["track_lin_vel_xy_exp"], 1.0 + 0.25 * sev)
        reasons.append(f"stair_speed(up17={up17_vx:.2f},up24={up24_vx:.2f})->boost track_lin+up")

    # 6. Flat copper heat (0.6/1.0/2.0 m/s), hip thermal leakage, & flat speed tracking (0.6/3.0 m/s)
    h06 = _f("flat_heat_06", 950.0)
    h10 = _f("flat_heat_10", 1200.0)
    h20 = _f("flat_heat_20", 1600.0)
    hip10 = _f("flat_hip_10", 100.0)
    vx30_r = _f("flat_vx30_ratio", 0.96)
    vx06_r = _f("flat_vx06_ratio", 0.90)
    if h06 > 1150.0 or h10 > 1300.0 or h20 > 1650.0 or hip10 > 200.0 or vx30_r < 0.92 or vx06_r < 0.84:
        sev = min(
            1.0,
            max(
                (h06 - 1100.0) / 500.0,
                (h10 - 1250.0) / 1000.0,
                (h20 - 1600.0) / 700.0,
                (hip10 - 180.0) / 500.0,
                (0.95 - vx30_r) / 0.20,
                (0.88 - vx06_r) / 0.15,
            ),
        )
        t_target["flat"] = max(t_target["flat"], 1.0 + 1.00 * sev)
        if vx06_r < 0.78:
            # Never pile extra hip torque penalty onto a stalling/hesitant flat low-speed band.
            r_target["hip_torque_deadband_l2"] = min(r_target["hip_torque_deadband_l2"], 0.85)
        elif hip10 > 200.0:
            r_target["hip_torque_deadband_l2"] = max(r_target["hip_torque_deadband_l2"], 1.0 + 0.40 * sev)
        if vx30_r < 0.92 or vx06_r < 0.84:
            r_target["track_lin_vel_xy_exp"] = max(r_target["track_lin_vel_xy_exp"], 1.0 + 0.20 * sev)
        flat_act = "+relax_hip" if vx06_r < 0.78 else ("+hip_deadband" if hip10 > 200.0 else "")
        reasons.append(
            f"flat(h10={h10:.0f}/hip={hip10:.0f},h20={h20:.0f},vx06={vx06_r*100:.0f}%,vx30={vx30_r*100:.0f}%)->boost flat{flat_act}"
        )

    # 7. Wet / split-mu / ice stairs
    mu045_stp = _f("mu045_24cm_stp", 8.0)
    c5_04_fail = str(metrics.get("c5_04_status", "PASS")).startswith("FAIL")
    c5_05_fail = str(metrics.get("c5_05_status", "PASS")).startswith("FAIL")
    if mu045_stp < 7.0 or c5_04_fail or c5_05_fail:
        sev = min(1.0, max((7.5 - mu045_stp) / 4.0, 0.8 if c5_04_fail else 0.0, 0.5 if c5_05_fail else 0.0))
        p_low_fric = min(DYNAMIC_FRICTION_MAX_LOW_PROB, CERAMIC_TILE_FRICTION_PROB + 0.06 * sev)
        p_split_fric = min(DYNAMIC_FRICTION_MAX_SPLIT_PROB, SPLIT_FRICTION_PROB + 0.04 * sev)
        reasons.append(f"wet_ice(mu045={mu045_stp:.0f}/10,C504_fail={c5_04_fail},C505_fail={c5_05_fail})->boost friction DR")

    # Gently trim secondary mastered terrains when primary targets are boosted so budget actually shifts,
    # and enforce a flat floor >= 1.45 so boosted stairs never dilute flat below ~20-22% (eliminates blind flat-vs-stair confusion).
    primary_boosted = any(t_target[k] > 1.15 for k in ("flat", "pyramid_stairs", "pyramid_stairs_inv", "long_stairs_up", "wide_stairs_up", "wide_stairs_down"))
    if primary_boosted:
        if "flat" in t_target:
            t_target["flat"] = max(t_target["flat"], 1.45)
        for sec in ("boxes", "random_rough", "skew_threshold", "shallow_gutter", "offset_pavers", "wave"):
            if sec in t_target:
                t_target[sec] = 0.65

    # Smooth EMA blend with previous state to prevent oscillatory reallocations.
    alpha = _clamp_finite(ema_alpha, 0.1, 1.0, 0.45)
    prev = sanitize_dynamic_payload(prev_payload, nominal_cols=nominal_cols) if prev_payload else None
    if prev is not None:
        t_mults = {k: (1.0 - alpha) * prev["terrain_multipliers"].get(k, 1.0) + alpha * v for k, v in t_target.items()}
        r_mults = {k: (1.0 - alpha) * prev["reward_multipliers"].get(k, 1.0) + alpha * v for k, v in r_target.items()}
        pm = prev["maneuver_probs"]
        stair_man_prob = (1.0 - alpha) * pm["stair_maneuver_prob"] + alpha * stair_man_prob
        straight_cmd_prob = (1.0 - alpha) * pm["stair_straight_cmd_prob"] + alpha * straight_cmd_prob
        sub_norm_sum = sub_stop + sub_rev + sub_yaw + sub_creep
        sub_t = (sub_stop / sub_norm_sum, sub_rev / sub_norm_sum, sub_yaw / sub_norm_sum, sub_creep / sub_norm_sum)
        submix = tuple((1.0 - alpha) * o + alpha * n for o, n in zip(pm["stair_submix_probs"], sub_t))
        pf = prev["friction_probs"]
        p_low_fric = (1.0 - alpha) * pf["low_friction_prob"] + alpha * p_low_fric
        p_split_fric = (1.0 - alpha) * pf["split_friction_prob"] + alpha * p_split_fric
    else:
        t_mults = t_target
        r_mults = r_target
        sub_norm_sum = sub_stop + sub_rev + sub_yaw + sub_creep
        submix = (sub_stop / sub_norm_sum, sub_rev / sub_norm_sum, sub_yaw / sub_norm_sum, sub_creep / sub_norm_sum)

    return sanitize_dynamic_payload(
        {
            "version": (int(prev["version"]) + 1) if prev is not None else 1,
            "source_ckpt": source_ckpt,
            "terrain_multipliers": t_mults,
            "maneuver_probs": {
                "stair_maneuver_prob": stair_man_prob,
                "stair_straight_cmd_prob": straight_cmd_prob,
                "stair_submix_probs": list(submix),
            },
            "friction_probs": {
                "low_friction_prob": p_low_fric,
                "split_friction_prob": p_split_fric,
            },
            "reward_multipliers": r_mults,
            "reasons": reasons or ["all_gates_healthy->hold_balanced_ratios"],
        },
        nominal_cols=nominal_cols,
    )
