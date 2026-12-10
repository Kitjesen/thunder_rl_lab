"""Same-backend course/RNG resume; episodes restart, physics trajectories do not."""

import hashlib
import json
import math
import random
from enum import Enum
from pathlib import Path

import numpy as np
import torch


def canonical_configuration(value):
    """Retain resolved Lab configuration types without repr addresses or key coercion."""
    if isinstance(value, dict):
        if all(isinstance(key, str) for key in value):
            return {key: canonical_configuration(item) for key, item in value.items()}
        pairs = [[canonical_configuration(key), canonical_configuration(item)] for key, item in value.items()]
        pairs.sort(key=lambda pair: json.dumps(pair[0], sort_keys=True, allow_nan=False))
        return {"__mapping__": pairs}
    if isinstance(value, tuple):
        return {"__tuple__": [canonical_configuration(item) for item in value]}
    if isinstance(value, list):
        return [canonical_configuration(item) for item in value]
    if isinstance(value, slice):
        return {"__slice__": canonical_configuration([value.start, value.stop, value.step])}
    if isinstance(value, (torch.device, torch.dtype)):
        return {"__" + type(value).__name__ + "__": str(value)}
    if isinstance(value, np.ndarray):
        return {"__numpy_array__": {"dtype": str(value.dtype), "values": canonical_configuration(value.tolist())}}
    if isinstance(value, np.generic):
        return canonical_configuration(value.item())
    if isinstance(value, Enum):
        return {"__enum__": type(value).__module__ + ":" + type(value).__qualname__,
                "value": canonical_configuration(value.value)}
    if callable(value):
        return {"__callable__": value.__module__ + ":" + value.__qualname__}
    if hasattr(value, "to_dict"):
        return canonical_configuration(value.to_dict())
    if isinstance(value, Path):
        return {"__path__": str(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError("Unserializable training configuration: " + type(value).__name__)


def training_contract(env):
    """Bind a fresh run to the actual task, asset and control/reward settings."""
    cfg = env.cfg
    if not hasattr(cfg, "to_dict"):
        # Synthetic runner tests supply an explicit, small contract.
        return dict(cfg.newpose_test_contract)
    values = cfg.to_dict()
    selected = {key: values.get(key) for key in (
        "seed", "decimation", "episode_length_s", "actions", "observations", "commands",
        "events", "rewards", "terminations", "curriculum", "newpose_terrain_schema",
        "newpose_physics_schema")}
    scene = values["scene"]
    selected["terrain"] = scene["terrain"]
    if "height_scanner" in scene:
        selected["height_scanner"] = scene["height_scanner"]
    selected["contact_forces"] = scene["contact_forces"]
    selected["robot"] = {key: scene["robot"][key] for key in ("init_state", "actuators", "soft_joint_pos_limit_factor")}
    selected["sim"] = {key: values["sim"][key] for key in ("dt", "physics", "use_newton_actuators")}
    asset = Path(scene["robot"]["spawn"]["asset_path"])
    selected["urdf_sha256"] = hashlib.sha256(asset.read_bytes()).hexdigest()
    project = Path(__file__).resolve().parents[1]
    source_files = (
        "tasks/thunder/env_cfg.py", "tasks/thunder/config.py", "tasks/thunder/commands.py",
        "tasks/thunder/mdp/terms.py", "tasks/thunder/terrain.py",
        "tasks/thunder/scene_cfg.py", "tasks/thunder/mdp/observations.py", "tasks/thunder/mdp/privileged.py",
        "assets/contract.py", "assets/robot.py",
        "tasks/thunder/mdp/randomization.py", "tasks/thunder/mdp/symmetry.py",
        "training/runner.py", "training/checkpoint.py", "training/fresh_state.py",
        "training/history.py", "training/timeout.py",
    )
    if getattr(cfg, "newpose_physics_schema", None) == "newton_mjwarp_plane_handstand_v1":
        source_files = source_files + (
            "tasks/handstand/config.py", "tasks/handstand/commands.py", "tasks/handstand/env_cfg.py",
            "tasks/handstand/rsl_rl_cfg.py", "tasks/handstand/mdp/actions.py",
            "tasks/handstand/mdp/observations.py", "tasks/handstand/mdp/rewards.py",
            "tasks/handstand/mdp/resets.py", "tasks/handstand/mdp/symmetry.py",
        )
    elif getattr(cfg, "newpose_physics_schema", None) in (
        "newton_mjwarp_recovery_v1",
        "newton_mjwarp_recovery_flatback_v2",
    ):
        source_files = source_files + (
            "tasks/recovery/config.py", "tasks/recovery/terrain.py", "tasks/recovery/env_cfg.py",
            "tasks/recovery/rsl_rl_cfg.py", "tasks/recovery/mdp/observations.py",
            "tasks/recovery/mdp/rewards.py", "tasks/recovery/mdp/resets.py",
            "tasks/recovery/mdp/symmetry.py", "tasks/recovery/mdp/curriculum.py",
            "tasks/handstand/mdp/actions.py", "tasks/handstand/mdp/resets.py",
        )
    selected["task_source_sha256"] = {name: hashlib.sha256((project / name).read_bytes()).hexdigest()
        for name in source_files}

    canonical = json.dumps(canonical_configuration(selected), sort_keys=True, allow_nan=False)
    return {"sha256": hashlib.sha256(canonical.encode()).hexdigest(),
            "terrain_schema": cfg.newpose_terrain_schema,
            "physics_schema": cfg.newpose_physics_schema,
            "urdf_sha256": selected["urdf_sha256"]}


def capture_course(env, completed_updates):
    terrain = env.scene.terrain
    has_grid = (
        getattr(terrain, "terrain_origins", None) is not None
        and getattr(terrain, "terrain_levels", None) is not None
        and getattr(terrain, "terrain_types", None) is not None
    )
    state = {"format": "thunder_newton_course_v1", "num_envs": env.num_envs,
             "completed_updates": completed_updates,
             "terrain_mode": "generator" if has_grid else "plane",
             "common_step_counter": int(env.common_step_counter),
             "sim_step_counter": int(getattr(env, "_sim_step_counter", 0)),
             "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
             "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}
    if has_grid:
        state["terrain_levels"] = terrain.terrain_levels.detach().cpu().clone()
        state["terrain_types"] = terrain.terrain_types.detach().cpu().clone()
        state["terrain_origins"] = terrain.terrain_origins.detach().cpu().clone()
    schedule = getattr(env, "_thunder_curriculum_schedule", None)
    if schedule is not None:
        state["curriculum_schedule"] = dict(schedule)
    return state


def _validate_schedule(schedule):
    if not isinstance(schedule, dict):
        raise ValueError("Invalid saved curriculum_schedule")
    prior = schedule.get("prior_updates")
    if isinstance(prior, bool) or not isinstance(prior, int) or prior < 0:
        raise ValueError("Invalid curriculum_schedule prior_updates")
    for key in ("speed_start_iter", "speed_catchup_rate"):
        val = schedule.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0.0:
            raise ValueError(f"Invalid curriculum_schedule {key}")


def validate_course(env, state, completed_updates):
    if state.get("format") != "thunder_newton_course_v1":
        raise ValueError("Missing native Newton course state")
    if state["num_envs"] != env.num_envs or state["completed_updates"] != completed_updates:
        raise ValueError("Resume requires the saved environment count and update count")
    terrain = env.scene.terrain
    has_grid = (
        getattr(terrain, "terrain_origins", None) is not None
        and getattr(terrain, "terrain_levels", None) is not None
        and getattr(terrain, "terrain_types", None) is not None
    )
    saved_mode = state.get("terrain_mode", "generator")
    if saved_mode == "plane":
        if has_grid:
            raise ValueError("Saved plane course cannot be resumed on a curriculum terrain grid")
    else:
        if not has_grid:
            raise ValueError("Saved terrain grid course cannot be resumed on a flat arena")
        origins_cpu = terrain.terrain_origins.detach().cpu()
        if not torch.equal(origins_cpu, state["terrain_origins"].cpu()):
            raise ValueError("Generated terrain geometry layout differs; use the saved task/seed")
        for key, maximum in (("terrain_levels", origins_cpu.shape[0]), ("terrain_types", origins_cpu.shape[1])):
            value = state[key]
            if value.shape != (env.num_envs,) or value.dtype not in (torch.int32, torch.int64):
                raise ValueError("Invalid saved " + key)
            if (value < 0).any() or (value >= maximum).any():
                raise ValueError("Saved course index is out of bounds")
    if int(state["common_step_counter"]) < 0 or int(state["sim_step_counter"]) < 0:
        raise ValueError("Invalid saved simulation counters")
    if "curriculum_schedule" in state and state["curriculum_schedule"] is not None:
        _validate_schedule(state["curriculum_schedule"])
    if len(state["cuda_rng"]) != (torch.cuda.device_count() if torch.cuda.is_initialized() else 0):
        raise ValueError("Resume requires the saved CUDA device count")


def restore_course(env, state, completed_updates):
    validate_course(env, state, completed_updates)
    if "curriculum_schedule" in state and state["curriculum_schedule"] is not None:
        env._thunder_curriculum_schedule = dict(state["curriculum_schedule"])
    elif hasattr(env, "_thunder_curriculum_schedule"):
        delattr(env, "_thunder_curriculum_schedule")
    terrain = env.scene.terrain
    if state.get("terrain_mode", "generator") != "plane":
        terrain.terrain_levels.copy_(state["terrain_levels"].to(terrain.terrain_levels.device))
        terrain.terrain_types.copy_(state["terrain_types"].to(terrain.terrain_types.device))
        terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    env.common_step_counter = state["common_step_counter"]
    env._sim_step_counter = state["sim_step_counter"]
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"].cpu())
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng"]])
    # A resume reset must not count the abandoned partial episode as a curriculum failure.
    compute = env.curriculum_manager.compute
    env.curriculum_manager.compute = lambda **kwargs: None
    try:
        env.reset()
    finally:
        env.curriculum_manager.compute = compute
    # Reset above must skip terrain promotion/demotion, but a newly built reward
    # manager still has the initial weights. Restore just the two timed schedules
    # before collecting the first resumed transition.
    curriculum_cfg = getattr(getattr(env, "cfg", None), "curriculum", None)
    for name in ("base_linear_velocity_z", "base_height", "undesired_contacts"):
        term = getattr(curriculum_cfg, name, None)
        if term is not None:
            term.func(env, env_ids=None, **term.params)
    return {"mode": "native_resume_episode_reset", "course_restored": True,
            "rng_restored_before_reset": True, "physics_state_restored": False}
