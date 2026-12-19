"""Small boundary adapter around the unmodified upstream MoeCtsRunner."""

import copy
import math
import os
import re
import uuid
from pathlib import Path

import torch
from rsl_rl.moe_cts.runner import MoeCtsRunner
from thunder_lab3.tasks.bodyheight.config import scheduled_bodyheight_ppo_hyperparams
from thunder_lab3.tasks.thunder.config import (
    WARMSTART_SPEED_CATCHUP_RATE,
    WARMSTART_STAIR_HIGH_LEVEL_FRACTION,
    WARMSTART_STAIR_HIGH_LEVEL_RANGE,
    effective_speed_curriculum_iter,
    scheduled_ppo_hyperparams,
)
from thunder_lab3.tasks.thunder.dynamic_sampler import poll_dynamic_weights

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
    return int(len(selected))


def apply_warmstart_bodyheight_stratification(
    raw_env,
    *,
    teacher_env_idxs: torch.Tensor | None = None,
    student_env_idxs: torch.Tensor | None = None,
    flat_fraction: float = 0.55,
    flat_range: tuple[int, int] = (3, 8),
    bump_fraction: float = 0.50,
    bump_range: tuple[int, int] = (2, 7),
    slope_fraction: float = 0.70,
    slope_range: tuple[int, int] = (4, 9),
    climb_fraction: float = 0.55,
    climb_range: tuple[int, int] = (4, 8),
) -> dict[str, int]:
    """Stratify unified v0.5.2 flat, speed_bump, steep slopes + bidirectional hills (L4-L9 = 15-35 deg) & climbs (L4-L8) on warmstart."""
    scene = getattr(raw_env, "scene", None)
    terrain = getattr(scene, "terrain", None) if scene is not None else None
    if terrain is None or getattr(getattr(terrain, "cfg", None), "fixed_level", None) is not None:
        return {"flat": 0, "bump": 0, "slope": 0, "climb": 0}
    if not (
        hasattr(terrain, "terrain_levels")
        and hasattr(terrain, "terrain_types")
        and hasattr(terrain, "terrain_origins")
        and hasattr(terrain, "env_origins")
    ):
        return {"flat": 0, "bump": 0, "slope": 0, "climb": 0}
    try:
        from go2_rl_lab.utils.terrains import get_assigned_terrain_masks
        masks = get_assigned_terrain_masks(raw_env)
    except Exception:
        return {"flat": 0, "bump": 0, "slope": 0, "climb": 0}

    num_rows = int(terrain.terrain_origins.shape[0])
    zero = torch.zeros_like(terrain.terrain_levels, dtype=torch.bool)
    buckets = (
        ("flat", masks.get("flat", zero), flat_fraction, flat_range),
        ("bump", masks.get("speed_bump", zero), bump_fraction, bump_range),
        (
            "slope",
            masks.get("hf_pyramid_slope", zero)
            | masks.get("hf_pyramid_slope_inv", zero)
            | masks.get("bidirectional_ramp", zero),
            slope_fraction,
            slope_range,
        ),
        (
            "climb",
            masks.get("pyramid_stairs", zero)
            | masks.get("pyramid_stairs_inv", zero)
            | masks.get("long_stairs_up", zero)
            | masks.get("wide_stairs_up", zero)
            | masks.get("wide_stairs_down", zero)
            | masks.get("single_curb_step", zero)
            | masks.get("boxes", zero),
            climb_fraction,
            climb_range,
        ),
    )

    counts: dict[str, int] = {"flat": 0, "bump": 0, "slope": 0, "climb": 0}
    all_selected: list[torch.Tensor] = []
    for name, mask, frac, (lo, hi) in buckets:
        lo_i, hi_i = int(lo), min(int(hi), num_rows - 1)
        if not bool(mask.any()) or float(frac) <= 0.0 or lo_i > hi_i:
            continue
        if teacher_env_idxs is not None and student_env_idxs is not None:
            t_idxs = teacher_env_idxs.to(device=mask.device, dtype=torch.long)
            s_idxs = student_env_idxs.to(device=mask.device, dtype=torch.long)
            groups = (t_idxs[mask[t_idxs]], s_idxs[mask[s_idxs]])
        else:
            groups = (torch.nonzero(mask, as_tuple=False).flatten(),)
        chunks = []
        for grp in groups:
            k = int(round(len(grp) * float(frac)))
            if k > 0:
                step_idx = torch.linspace(0, len(grp) - 1, steps=k, device=grp.device).round().long()
                chunks.append(grp[step_idx])
        if not chunks:
            continue
        selected = torch.unique(torch.cat(chunks))
        span = hi_i - lo_i + 1
        target_levels = lo_i + (torch.arange(len(selected), device=selected.device, dtype=terrain.terrain_levels.dtype) % span)
        terrain.terrain_levels[selected] = target_levels
        terrain.env_origins[selected] = terrain.terrain_origins[target_levels, terrain.terrain_types[selected]]
        counts[name] = int(len(selected))
        all_selected.append(selected)
    if all_selected:
        merged = torch.unique(torch.cat(all_selected))
        if hasattr(raw_env, "_reset_idx"):
            try:
                raw_env._reset_idx(merged)
            except Exception:
                pass
        print(
            f"NEWPOSE_WARMSTART_BODYHEIGHT_STRATIFICATION flat={counts['flat']}({flat_range[0]}..{flat_range[1]}) "
            f"bump={counts['bump']}({bump_range[0]}..{bump_range[1]}) "
            f"slope={counts['slope']}({slope_range[0]}..{slope_range[1]}) "
            f"climb={counts['climb']}({climb_range[0]}..{climb_range[1]})",
            flush=True,
        )
    return counts


class ThunderMoeCtsRunner(MoeCtsRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        train_cfg = copy.deepcopy(train_cfg)  # upstream consumes class_name keys
        contract = train_cfg.get("newpose_compat", {})
        self.critic_dim = int(contract.get("critic_dim", 309))
        self.frame_dim = int(contract.get("frame_dim", 53))
        self.cumulative_target = int(contract.get("cumulative_target", 20000))
        if self.cumulative_target not in (20000, 100000) or contract.get("history_layout") != HISTORY_LAYOUT:
            raise ValueError("Explicit Thunder history layout and supported cumulative target are required")
        symmetry = train_cfg.get("algorithm", {}).get("symmetry_cfg") or {}
        allowed_symmetries = {
            "thunder_lab3.tasks.thunder.mdp.symmetry:ThunderSymmetry",
            "thunder_lab3.tasks.bodyheight.mdp.symmetry:BodyHeightSymmetry",
        }
        if symmetry.get("use_symmetric_augmentation", False) and symmetry.get("symmetry_class") not in allowed_symmetries:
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
        validate_observations(env.get_observations(), self.critic_dim, frame_dim=self.frame_dim)
        self.completed_updates = 0
        self._prior_cumulative_updates = 0
        self._curriculum_schedule = None
        self._warmstart_sync_pending = False
        self._checkpoint_loaded = False
        self._physics_schema = getattr(env.cfg, "newpose_physics_schema", None)
        self._native_run = self._physics_schema in ("newton_mjwarp_triangle_v1", "newton_mjwarp_bodyheight_v1")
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
            self._compat_signature = fresh_signature(self.critic_dim, frame_dim=self.frame_dim)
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

    def load(self, path, load_optimizer=True, map_location=None):
        warmstart = os.environ.get("NEWPOSE_WARMSTART_WEIGHTS_ONLY") == "1"
        # The upstream play entry loads with its default True; playback and warmstart never resume optimizers/course.
        if os.environ.get("NEWPOSE_RUN_MODE") == "play" or warmstart:
            load_optimizer = False
        saved = load_checkpoint(path, self.critic_dim, map_location or self.device, frame_dim=self.frame_dim)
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

            wheel_std_env = os.environ.get("NEWPOSE_WARMSTART_WHEEL_MIN_STD")
            warmstart_wheel_min_std = None
            if wheel_std_env:
                warmstart_wheel_min_std = float(wheel_std_env)
                if not math.isfinite(warmstart_wheel_min_std) or warmstart_wheel_min_std <= 0.0:
                    raise ValueError("NEWPOSE_WARMSTART_WHEEL_MIN_STD must be finite and positive")
                policy = self.alg.policy
                clamped_w = False
                with torch.no_grad():
                    if getattr(policy, "std", None) is not None and policy.std.shape[-1] >= 16:
                        policy.std[..., 12:16].clamp_min_(warmstart_wheel_min_std)
                        clamped_w = True
                    if getattr(policy, "log_std", None) is not None and policy.log_std.shape[-1] >= 16:
                        policy.log_std[..., 12:16].clamp_min_(math.log(warmstart_wheel_min_std))
                        clamped_w = True
                if not clamped_w:
                    raise ValueError("Policy exposes neither 16-D std nor log_std for NEWPOSE_WARMSTART_WHEEL_MIN_STD")

            # Cap initial fresh-Adam lr near the source checkpoint's converged lr so minibatch 1
            # (where KL==0 bumps lr by 1.5x with zero Adam moments) never detonates a converged MoE-CTS policy.
            saved_lr = saved.get("learning_rate")
            if saved_lr is not None and math.isfinite(float(saved_lr)) and float(saved_lr) > 0.0:
                ws_lr = min(float(self.alg.learning_rate), max(float(saved_lr) * 2.0, 4.0e-5))
                self.alg.learning_rate = ws_lr
                opt = getattr(self.alg, "optimizer", None)
                if opt is not None:
                    for group in opt.param_groups:
                        group["lr"] = ws_lr

            self._prior_cumulative_updates = int(prior_updates)
            self._curriculum_schedule = {
                "prior_updates": int(prior_updates),
                "speed_start_iter": float(speed_start_iter),
                "speed_catchup_rate": float(speed_catchup_rate),
            }
            raw_env._thunder_curriculum_schedule = dict(self._curriculum_schedule)
            self._warmstart_source_terrain_schema = (saved.get("training_contract") or {}).get("terrain_schema")
            self._warmstart_sync_pending = True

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
                warmstart_wheel_min_std=warmstart_wheel_min_std,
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
                "warmstart_wheel_min_std": warmstart_wheel_min_std,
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
                if (
                    self._physics_schema == "newton_mjwarp_bodyheight_v1"
                    and os.environ.get("NEWPOSE_WARMSTART_BODYHEIGHT_STRAT", "0") == "1"
                ):
                    apply_warmstart_bodyheight_stratification(
                        raw_env,
                        teacher_env_idxs=getattr(self.alg, "teacher_env_idxs", None),
                        student_env_idxs=getattr(self.alg, "student_env_idxs", None),
                    )
                else:
                    strat_env = os.environ.get("NEWPOSE_WARMSTART_STAIR_FRACTION")
                    if strat_env is not None:
                        strat_frac = float(strat_env)
                    elif (
                        self._physics_schema == "newton_mjwarp_bodyheight_v1"
                        and getattr(self, "_warmstart_source_terrain_schema", None)
                        != (self._training_contract or {}).get("terrain_schema")
                    ):
                        # First-time stair introduction from a non-stair checkpoint: start at gentle L0-L2 curriculum!
                        strat_frac = 0.0
                    else:
                        strat_frac = float(WARMSTART_STAIR_HIGH_LEVEL_FRACTION)
                    if strat_frac > 0.0:
                        apply_warmstart_stair_stratification(
                            raw_env,
                            teacher_env_idxs=getattr(self.alg, "teacher_env_idxs", None),
                            student_env_idxs=getattr(self.alg, "student_env_idxs", None),
                            fraction=strat_frac,
                        )
                self._warmstart_sync_pending = False
        else:
            self._validate_formal_continuation()
        self.current_learning_iteration = self.completed_updates
        if self._native_run and self.completed_updates == 0 and self.logger.log_dir is not None:
            self.save(Path(self.logger.log_dir) / "model_0.pt")
        upstream_update = self.alg.update
        upstream_process = self.alg.process_env_step

        def counted_update():
            if self._native_run:
                raw_env = getattr(self.env, "unwrapped", self.env)
                if self._physics_schema == "newton_mjwarp_bodyheight_v1":
                    ent, kl, stu_lr = scheduled_bodyheight_ppo_hyperparams(
                        self.completed_updates,
                        self._prior_cumulative_updates,
                    )
                else:
                    poll_dynamic_weights(raw_env, iteration=self.completed_updates, poll_interval_iters=10)
                    ent, kl, stu_lr = scheduled_ppo_hyperparams(
                        self.completed_updates,
                        self._prior_cumulative_updates,
                    )
                if hasattr(self.alg, "entropy_coef"):
                    self.alg.entropy_coef = ent
                if hasattr(self.alg, "desired_kl"):
                    self.alg.desired_kl = kl
                stu_opt = getattr(self.alg, "optimizer_stu_enc", None)
                if stu_opt is not None:
                    for group in stu_opt.param_groups:
                        group["lr"] = stu_lr
            result = upstream_update()
            self.completed_updates += 1
            return result

        def terminal_process(obs, rewards, dones, extras):
            raw_env = getattr(self.env, "unwrapped", self.env)
            terminated = getattr(raw_env, "reset_terminated", None)
            corrected, clean_extras, count = terminal_timeout_reward(
                self.alg, rewards, dones, extras, terminated, frame_dim=self.frame_dim)
            self.terminal_bootstraps += count
            return upstream_process(obs, corrected, dones, clean_extras)

        self.terminal_bootstraps = 0
        self.alg.update = counted_update
        self.alg.process_env_step = terminal_process
        try:
            return super().learn(num_learning_iterations, init_at_random_ep_len)
        finally:
            self.alg.update = upstream_update
            self.alg.process_env_step = upstream_process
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
