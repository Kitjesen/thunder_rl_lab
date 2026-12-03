"""Elevation-based curriculum for Thunder V5 high-platform climbing (10 cm -> 100 cm) with anti-forgetting anchors."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from go2_rl_lab.tasks.mixed.mdp.curriculums import TerrainLevelsVelGym

from thunder_lab3.tasks.climb.config import (
    CLIMB_ANCHOR_COL_COUNT,
    CLIMB_ANCHOR_MAX_HEIGHT_M,
    CLIMB_ANCHOR_MIN_UPPER_M,
    CLIMB_DEMOTE_HEIGHT_RATIO,
    CLIMB_HEIGHT_RANGE_M,
    CLIMB_PROMOTE_HEIGHT_RATIO,
    climb_level_height_m,
    compute_anchor_level_override,
    compute_climb_level_updates,
    select_anchor_columns,
)
from thunder_lab3.tasks.climb.mdp.rewards import env_target_climb_height
from thunder_lab3.tasks.thunder.mdp.terms import env_indices

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class ThunderClimbCurriculum(TerrainLevelsVelGym):
    """53-row elevation curriculum with 65% anti-jam demotion and uniform 10-100 cm anchor columns."""

    def __init__(self, cfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        n_terrains = len(self._terrain_names)
        self._up_rate = torch.zeros(n_terrains, dtype=torch.float, device=env.device)
        self._down_rate = torch.zeros(n_terrains, dtype=torch.float, device=env.device)
        self._rate_seen = torch.zeros(n_terrains, dtype=torch.bool, device=env.device)

        terrain = env.scene.terrain
        gen_cfg = terrain.cfg.terrain_generator
        self._anchor_env_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._anchor_max_row = 0
        self._anchor_min_upper_row = 0
        self._box_terrain_index = (
            self._terrain_names.index("box_ring_up") if "box_ring_up" in self._terrain_names else -1
        )
        if gen_cfg is not None:
            names = list(gen_cfg.sub_terrains.keys())
            props = [float(gen_cfg.sub_terrains[k].proportion) for k in names]
            anchor_cols = select_anchor_columns(
                names,
                props,
                int(gen_cfg.num_cols),
                target_name="box_ring_up",
                anchor_count=CLIMB_ANCHOR_COL_COUNT,
            )
            if anchor_cols:
                anchor_col_t = torch.tensor(anchor_cols, dtype=terrain.terrain_types.dtype, device=env.device)
                self._anchor_env_mask = torch.isin(terrain.terrain_types, anchor_col_t)
            num_rows = int(gen_cfg.num_rows)
            h_min, h_max = CLIMB_HEIGHT_RANGE_M
            span = max(1.0e-6, float(h_max - h_min))
            self._anchor_max_row = min(
                num_rows - 1,
                max(0, int(round((float(CLIMB_ANCHOR_MAX_HEIGHT_M) - float(h_min)) / span * max(1, num_rows - 1)))),
            )
            self._anchor_min_upper_row = min(
                self._anchor_max_row,
                max(0, int(round((float(CLIMB_ANCHOR_MIN_UPPER_M) - float(h_min)) / span * max(1, num_rows - 1)))),
            )

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int] | slice,
    ) -> dict[str, torch.Tensor]:
        ids = env_indices(env_ids, env.num_envs, env.device)
        terrain = env.scene.terrain
        command = env.command_manager.get_term("base_velocity")
        command.accumulate(ids)

        terrain_generator = terrain.cfg.terrain_generator
        if terrain_generator is None:
            return {"mean_level": torch.tensor(0.0, device=env.device)}

        sub_border = getattr(terrain_generator, "sub_terrain_border_width", 0.0) or 0.0
        terrain_length = max(0.0, float(terrain_generator.size[0]) - 2.0 * float(sub_border))

        terminated_buf = getattr(env, "reset_terminated", None)
        if terminated_buf is None:
            tm = getattr(env, "termination_manager", None)
            terminated_buf = getattr(tm, "terminated", None) if tm is not None else None
        if terminated_buf is None:
            terminated = torch.zeros(len(ids), dtype=torch.bool, device=env.device)
        else:
            terminated = terminated_buf[ids].bool()

        projected = command.projected_move_distance[ids]
        commanded = command.commanded_move_distance[ids]
        if hasattr(command, "commands_xy_accumulation"):
            fallback_cmd = torch.norm(command.commands_xy_accumulation[ids], dim=1) * float(command.cfg.resampling_time)
            preseeded = fallback_cmd > commanded + 1.0e-3
            if bool(preseeded.any()):
                commanded = torch.where(preseeded, fallback_cmd, commanded)
                projected = torch.where(preseeded, command.max_move_distance[ids], projected)

        target_h = env_target_climb_height(env)[ids]
        is_climb = target_h > 0.05

        move_up, move_down = compute_climb_level_updates(
            max_z_gain=command.max_z_gain[ids],
            target_height=target_h,
            is_climb_tile=is_climb,
            terminated=terminated,
            maximum_distance=command.max_move_distance[ids],
            terrain_length=terrain_length,
            projected_move_distance=projected,
            commanded_move_distance=commanded,
            promote_ratio=CLIMB_PROMOTE_HEIGHT_RATIO,
            demote_ratio=CLIMB_DEMOTE_HEIGHT_RATIO,
        )
        terrain.update_env_origins(ids, move_up, move_down)

        active_episode = env.episode_length_buf[ids] > 0

        if bool(self._anchor_env_mask.any()) and len(ids) > 0:
            is_anchor_reset = self._anchor_env_mask[ids]
            if bool(is_anchor_reset.any()):
                box_max = (
                    int(self._max_levels_reached[self._box_terrain_index].item())
                    if self._box_terrain_index >= 0
                    else self._anchor_max_row
                )
                upper_row = min(self._anchor_max_row, max(self._anchor_min_upper_row, box_max))
                rand_lvls = torch.randint(
                    0,
                    upper_row + 1,
                    (len(ids),),
                    device=env.device,
                    dtype=terrain.terrain_levels.dtype,
                )
                terrain.terrain_levels[ids] = compute_anchor_level_override(
                    terrain.terrain_levels[ids],
                    is_anchor_reset,
                    rand_lvls,
                    max_anchor_row=upper_row,
                )
                anchor_ids = ids[is_anchor_reset]
                terrain.env_origins[anchor_ids] = terrain.terrain_origins[
                    terrain.terrain_levels[anchor_ids], terrain.terrain_types[anchor_ids]
                ]

        levels = terrain.terrain_levels.float()
        num_rows = int(terrain_generator.num_rows)
        max_level = float(max(1, num_rows - 1))
        h_min, h_max = CLIMB_HEIGHT_RANGE_M
        heights_cm = (h_min + (levels / max_level) * (h_max - h_min)) * 100.0

        statistics = {
            "mean_level": torch.mean(levels),
            "mean_height_cm": torch.mean(heights_cm),
        }
        for terrain_index, terrain_name in enumerate(self._terrain_names):
            terrain_mask = self._terrain_masks[terrain_name]
            if self._terrain_has_envs[terrain_name]:
                t_levels = levels[terrain_mask]
                t_heights_cm = heights_cm[terrain_mask]
                mean_level = torch.mean(t_levels)
                mean_h_cm = torch.mean(t_heights_cm)
                current_max_level = torch.max(t_levels)
                self._max_levels_reached[terrain_index] = torch.maximum(
                    self._max_levels_reached[terrain_index], current_max_level
                )
                max_h_cm = torch.tensor(
                    climb_level_height_m(int(self._max_levels_reached[terrain_index].item()), num_rows) * 100.0,
                    device=env.device,
                )
                h40_plus_ratio = torch.mean((t_heights_cm >= 39.5).float())
                h60_plus_ratio = torch.mean((t_heights_cm >= 59.5).float())
                h70_plus_ratio = torch.mean((t_heights_cm >= 69.5).float())
                h80_plus_ratio = torch.mean((t_heights_cm >= 79.5).float())
                h90_plus_ratio = torch.mean((t_heights_cm >= 89.5).float())
                h100_plus_ratio = torch.mean((t_heights_cm >= 99.5).float())
                h120_plus_ratio = torch.mean((t_heights_cm >= 119.5).float())
                frontier_mask = terrain_mask & (~self._anchor_env_mask)
                if terrain_name == "box_ring_up" and bool(frontier_mask.any()):
                    f_heights_cm = heights_cm[frontier_mask]
                    statistics[f"{terrain_name}/frontier_mean_height_cm"] = torch.mean(f_heights_cm)
                    statistics[f"{terrain_name}/frontier_h80_plus_ratio"] = torch.mean((f_heights_cm >= 79.5).float())
                    statistics[f"{terrain_name}/frontier_h90_plus_ratio"] = torch.mean((f_heights_cm >= 89.5).float())
                    statistics[f"{terrain_name}/frontier_h100_plus_ratio"] = torch.mean((f_heights_cm >= 99.5).float())
                    statistics[f"{terrain_name}/frontier_h120_plus_ratio"] = torch.mean((f_heights_cm >= 119.5).float())
                    reset_mask = frontier_mask[ids] & active_episode
                else:
                    reset_mask = terrain_mask[ids] & active_episode
                if bool(reset_mask.any()):
                    batch_up = move_up[reset_mask].float().mean()
                    batch_down = move_down[reset_mask].float().mean()
                    if not bool(self._rate_seen[terrain_index]):
                        self._up_rate[terrain_index] = batch_up
                        self._down_rate[terrain_index] = batch_down
                        self._rate_seen[terrain_index] = True
                    else:
                        self._up_rate[terrain_index] = 0.9 * self._up_rate[terrain_index] + 0.1 * batch_up
                        self._down_rate[terrain_index] = 0.9 * self._down_rate[terrain_index] + 0.1 * batch_down
            else:
                mean_level = torch.tensor(-1.0, device=env.device)
                mean_h_cm = torch.tensor(0.0, device=env.device)
                max_h_cm = torch.tensor(0.0, device=env.device)
                h40_plus_ratio = torch.tensor(0.0, device=env.device)
                h60_plus_ratio = torch.tensor(0.0, device=env.device)
                h70_plus_ratio = torch.tensor(0.0, device=env.device)
                h80_plus_ratio = torch.tensor(0.0, device=env.device)
                h90_plus_ratio = torch.tensor(0.0, device=env.device)
                h100_plus_ratio = torch.tensor(0.0, device=env.device)
                h120_plus_ratio = torch.tensor(0.0, device=env.device)

            statistics[f"{terrain_name}/mean_level"] = mean_level
            statistics[f"{terrain_name}/mean_height_cm"] = mean_h_cm
            statistics[f"{terrain_name}/max_level_reached"] = self._max_levels_reached[terrain_index]
            statistics[f"{terrain_name}/max_height_cm_reached"] = max_h_cm
            statistics[f"{terrain_name}/h40_plus_ratio"] = h40_plus_ratio
            statistics[f"{terrain_name}/h60_plus_ratio"] = h60_plus_ratio
            statistics[f"{terrain_name}/h70_plus_ratio"] = h70_plus_ratio
            statistics[f"{terrain_name}/h80_plus_ratio"] = h80_plus_ratio
            statistics[f"{terrain_name}/h90_plus_ratio"] = h90_plus_ratio
            statistics[f"{terrain_name}/h100_plus_ratio"] = h100_plus_ratio
            statistics[f"{terrain_name}/h120_plus_ratio"] = h120_plus_ratio
            statistics[f"{terrain_name}/up_rate"] = self._up_rate[terrain_index]
            statistics[f"{terrain_name}/down_rate"] = self._down_rate[terrain_index]
        return statistics


__all__ = [
    "ThunderClimbCurriculum",
    "compute_anchor_level_override",
    "compute_climb_level_updates",
    "select_anchor_columns",
]
