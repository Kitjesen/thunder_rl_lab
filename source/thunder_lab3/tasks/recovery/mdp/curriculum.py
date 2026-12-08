"""All-terrain L0->L9 recovery curriculum driven by BrainStem-compliant upright hold success."""
from __future__ import annotations

import torch

from thunder_lab3.tasks.thunder.mdp.terms import env_indices
from ..config import (
    BRAINSTEM_UPRIGHT_HOLD_STEPS,
    RECOVERY_DEMOTE_MAX_XY_DISP,
    RECOVERY_PROMOTE_MIN_HEIGHT,
)


def recovery_terrain_levels(env, env_ids) -> dict[str, torch.Tensor]:
    """Promote envs that held BrainStem upright recovery >= 0.5 s without tumbling; demote failures."""
    terrain = env.scene.terrain
    ids = env_indices(env_ids, env.num_envs, env.device)
    if len(ids) and getattr(terrain, "terrain_levels", None) is not None:
        robot = env.scene["robot"]
        neg_gz = -robot.data.projected_gravity_b.torch[ids, 2]
        init_xy = getattr(env, "_recovery_init_xy", None)
        if init_xy is not None:
            xy_disp = torch.linalg.vector_norm(robot.data.root_pos_w.torch[ids, :2] - init_xy[ids], dim=-1)
        else:
            xy_disp = torch.zeros_like(neg_gz)

        ever_ok = getattr(env, "_recovery_ever_succeeded", None)
        streak = getattr(env, "_recovery_upright_streak", None)
        lvl_ids = terrain.terrain_levels[ids]
        # v0.0.13: Strictly reject downhill stair/ramp sliding escape (rolling 1.6 m down to flat floor NO LONGER promotes!)
        max_promote_xy = torch.where(lvl_ids > 1, 1.25, 1.20).to(dtype=xy_disp.dtype)
        max_demote_xy = torch.where(lvl_ids > 1, 1.85, float(RECOVERY_DEMOTE_MAX_XY_DISP)).to(dtype=xy_disp.dtype)
        if ever_ok is not None and streak is not None:
            # Promote only when the robot held BrainStem upright >= 0.4 s AND leveled cleanly (<=18.2 deg) inside XY window
            move_up = ever_ok[ids] & (neg_gz >= 0.95) & (xy_disp <= max_promote_xy)
            move_down = (~ever_ok[ids]) | (neg_gz < 0.88) | (xy_disp > max_demote_xy)
            env._recovery_last_success[ids] = move_up
        else:
            move_up = (neg_gz >= 0.94) & (xy_disp <= 1.25)
            move_down = ~move_up

        # Avoid grading step-0 initial reset before any episode actually ran
        ran = env.episode_length_buf[ids] > 50
        move_up = move_up & ran
        move_down = move_down & ran & (~move_up)
        terrain.update_env_origins(ids, move_up, move_down)

    levels = terrain.terrain_levels.float()
    last_ok = getattr(env, "_recovery_last_success", None)
    succ_rate = last_ok.float().mean() if last_ok is not None else torch.zeros((), device=env.device)
    upright_mask = (-env.scene["robot"].data.projected_gravity_b.torch[:, 2] >= 0.92).float()
    out = {
        "terrain_level_mean": levels.mean(),
        "terrain_level_max": levels.max(),
        "recovery_success_rate": succ_rate,
        "upright_now_rate": upright_mask.mean(),
    }
    init_cat = getattr(env, "_recovery_init_cat", None)
    if init_cat is not None:
        for cid, cname in (
            (0, "prone_upright_rate"),
            (1, "bridge_upright_rate"),
            (2, "side_upright_rate"),
            (3, "supine_upright_rate"),
            (4, "tumble_upright_rate"),
        ):
            m = init_cat == cid
            cnt = m.sum()
            out[cname] = (upright_mask * m.float()).sum() / cnt.clamp_min(1)
    return out
