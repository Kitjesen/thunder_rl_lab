"""Plan or run pinned Go2 train/play entry points with the Thunder task registered.

Example (prints a plan only): python scripts/rsl_rl/launch.py train --updates 2
Add --execute to run. Fresh training loads no checkpoint; --resume or --warmstart must be explicit.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import sys
import uuid

_SOURCE = Path(__file__).resolve().parents[2] / "source"
if str(_SOURCE) not in sys.path:
    sys.path.insert(0, str(_SOURCE))

from thunder_lab3.assets.contract import packaged_urdf

LOCOMOTION_TASK_ID = "Thunder-Locomotion-v0"
HANDSTAND_TASK_ID = "Thunder-Handstand-Spin-v0"
CLIMB_TASK_ID = "Thunder-Climb-High-Platform-v0"
PLAY_MODES = ("showcase", "handstand", "spin", "auto")
CLIMB_NUM_ROWS = 14
WARMSTART_DEFAULT_CRITIC_WARMUP_ITERS = 15

SUPPORTED_TASKS = (
    LOCOMOTION_TASK_ID,
    HANDSTAND_TASK_ID,
    CLIMB_TASK_ID,
)

EVAL_TERRAINS = (
    "mixed",
    "flat",
    "stairs_up",
    "stairs_down",
    "boxes",
    "random_rough",
    "slope_down",
    "slope_up",
    "wave",
)
CLIMB_EVAL_TERRAINS = (
    "mixed",
    "box_ring_up",
    "stepped_high_platform",
    "flat",
)
ALL_EVAL_TERRAINS = EVAL_TERRAINS + tuple(t for t in CLIMB_EVAL_TERRAINS if t not in EVAL_TERRAINS)


def main():
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "play"))
    parser.add_argument("--task", choices=SUPPORTED_TASKS, default=LOCOMOTION_TASK_ID,
                        help="Registered Gym task to train or evaluate")
    parser.add_argument("--play-mode", choices=PLAY_MODES, default=None,
                        help="Playback choreography mode for Thunder-Handstand-Spin-v0")
    parser.add_argument("--go2-root", type=Path, default=project / "upstream" / "go2_rl_lab")
    parser.add_argument("--urdf", type=Path, default=packaged_urdf())
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true", help="Resume a native fresh-run checkpoint")
    parser.add_argument("--warmstart", action="store_true",
                        help="Load neural weights only from --checkpoint and reset optimizers/curriculum to iter 0")
    parser.add_argument("--allow-urdf-change", action="store_true",
                        help="With --warmstart only: allow loading weights across compatible URDF edits while keeping network locked")
    parser.add_argument("--prior-updates", type=int, default=None,
                        help="With --warmstart only: cumulative lineage updates completed before this run")
    parser.add_argument("--speed-start-iter", type=float, default=None,
                        help="With --warmstart only: starting speed-curriculum iteration (defaults to checkpoint value)")
    parser.add_argument("--speed-catchup-rate", type=float, default=None,
                        help="With --warmstart only: extra speed-curriculum iterations caught up per update")
    parser.add_argument("--warmstart-min-std", type=float, default=None,
                        help="With --warmstart only: minimum policy action noise std floor applied on load")
    parser.add_argument("--warmstart-lr", type=float, default=None,
                        help="With --warmstart only: initial PPO learning rate override (defaults to safe capped checkpoint lr)")
    parser.add_argument("--warmstart-critic-warmup", type=int, default=None,
                        help="With --warmstart only: critic-only warmup updates before updating actor (default: 15)")
    parser.add_argument("--legacy", action="store_true", help="Playback only: use the frozen 19538 environment")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default="")
    parser.add_argument("--usd-cache", type=Path, default=project / "generated" / "thunder_usd")
    parser.add_argument("--num-envs", type=int, default=None,
                        help="Override the task default (fresh training: 16384)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--updates", type=int, help="Additional updates; adapter enforces completed + updates <= 100000")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--video-length", type=int, default=600)
    parser.add_argument("--terrain", choices=ALL_EVAL_TERRAINS,
                        help="Playback scene selection; does not change the training curriculum")
    parser.add_argument("--level", type=int, help="Fixed playback terrain row (0..9 locomotion, 0..13 climb)")
    parser.add_argument("--env-override", action="append", default=[], metavar="FIELD=JSON",
                        help="Candidate override: gradual_boxes, height_weight, height_options, hip_extra_weight")
    parser.add_argument("--execute", action="store_true", help="Run the printed plan; omitted means no simulation or learning")
    args = parser.parse_args()
    if args.num_envs is not None and (args.num_envs < 4 or args.num_envs % 4):
        parser.error("num-envs must be a positive multiple of four for the teacher/student split")
    if args.mode == "train" and (args.updates is None or not 1 <= args.updates <= 100000):
        parser.error("Training requires an explicit --updates value in [1,100000]")
    if args.mode == "play" and args.updates is not None:
        parser.error("--updates only applies to training")
    if args.mode == "play" and args.checkpoint is None:
        parser.error("Playback requires --checkpoint")
    if args.resume and args.warmstart:
        parser.error("--resume and --warmstart are mutually exclusive")
    if args.resume and (args.mode != "train" or args.checkpoint is None):
        parser.error("--resume requires training and an explicit --checkpoint")
    if args.warmstart and (args.mode != "train" or args.checkpoint is None):
        parser.error("--warmstart requires training and an explicit --checkpoint")
    if args.allow_urdf_change and not args.warmstart:
        parser.error("--allow-urdf-change requires --warmstart")
    for flag_name, value in (
        ("--prior-updates", args.prior_updates),
        ("--speed-start-iter", args.speed_start_iter),
        ("--speed-catchup-rate", args.speed_catchup_rate),
    ):
        if value is not None:
            if not args.warmstart:
                parser.error(f"{flag_name} requires --warmstart")
            if not math.isfinite(float(value)) or float(value) < 0.0:
                parser.error(f"{flag_name} must be finite and non-negative")
    if args.warmstart_min_std is not None:
        if not args.warmstart:
            parser.error("--warmstart-min-std requires --warmstart")
        if not math.isfinite(float(args.warmstart_min_std)) or float(args.warmstart_min_std) <= 0.0:
            parser.error("--warmstart-min-std must be finite and positive")
    if args.warmstart_lr is not None:
        if not args.warmstart:
            parser.error("--warmstart-lr requires --warmstart")
        if not math.isfinite(float(args.warmstart_lr)) or float(args.warmstart_lr) <= 0.0:
            parser.error("--warmstart-lr must be finite and positive")
    if args.warmstart_critic_warmup is not None:
        if not args.warmstart:
            parser.error("--warmstart-critic-warmup requires --warmstart")
        if args.warmstart_critic_warmup < 0:
            parser.error("--warmstart-critic-warmup must be non-negative")
    if args.mode == "train" and args.checkpoint is not None and not (args.resume or args.warmstart):
        parser.error("Fresh training loads no checkpoint; use --resume or --warmstart explicitly")
    if args.legacy and args.mode != "play":
        parser.error("Legacy checkpoints are playback-only; fresh training uses the new task")
    if args.legacy and args.task != LOCOMOTION_TASK_ID:
        parser.error("--legacy cannot be combined with non-locomotion tasks")
    if args.play_mode is not None and (args.mode != "play" or args.task != HANDSTAND_TASK_ID):
        parser.error("--play-mode is only valid when playing Thunder-Handstand-Spin-v0")
    if args.mode != "play" and (args.terrain is not None or args.level is not None):
        parser.error("--terrain and --level are playback-only")
    task = "Thunder-Newpose-Newton3-v0" if args.legacy else args.task
    allowed_terrains = CLIMB_EVAL_TERRAINS if task == CLIMB_TASK_ID else EVAL_TERRAINS
    if args.terrain is not None and args.terrain not in allowed_terrains:
        parser.error(f"--terrain {args.terrain!r} is not supported by task {task}")
    max_level = (CLIMB_NUM_ROWS - 1) if task == CLIMB_TASK_ID else 9
    if args.level is not None and not 0 <= args.level <= max_level:
        parser.error(f"--level must be in 0..{max_level} for task {task}")
    if args.terrain == "flat" and args.level not in (None, 0):
        parser.error("Flat playback has no L1+ difficulty; omit --level or use 0")
    if task == CLIMB_TASK_ID and args.env_override:
        parser.error("--env-override applies only to locomotion tasks")
    if args.video_length < 1:
        parser.error("--video-length must be positive")
    candidate_overrides = {}
    for item in args.env_override:
        field, separator, value = item.partition("=")
        if not separator or field not in {"gradual_boxes", "height_weight", "height_options", "hip_extra_weight"}:
            parser.error("Unknown candidate override; use FIELD=JSON with one of the four documented fields")
        try:
            candidate_overrides[field] = json.loads(value)
        except json.JSONDecodeError as exc:
            parser.error(f"Invalid JSON value for {field}: {exc}")
    go2 = args.go2_root.resolve()
    local_entry = project / "scripts" / "rsl_rl" / f"{args.mode}.py"
    entry = local_entry if local_entry.is_file() else go2 / "scripts" / "rsl_rl" / f"{args.mode}.py"
    play_output = (project / "results" / ("play_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                   + "_" + uuid.uuid4().hex[:8])) if args.mode == "play" else None
    checkpoint = (play_output / args.checkpoint.name if play_output else args.checkpoint.resolve()) if args.checkpoint else None
    upstream_args = [str(entry), "--task", task, "--device", args.device]
    if args.num_envs is not None:
        upstream_args += ["--num_envs", str(args.num_envs)]
    if checkpoint is not None:
        upstream_args += ["--checkpoint", str(checkpoint)]
    if args.mode == "train":
        upstream_args += ["--max_iterations", str(args.updates), "--logger", "tensorboard", "--seed", str(args.seed)]
        if args.resume or args.warmstart:
            upstream_args += ["--resume"]
        if args.run_name:
            upstream_args += ["--run_name", args.run_name]
    if args.video:
        # Leaving the visualizer unspecified lets Go2 select its official headless Newton GL recorder.
        upstream_args += ["--video", "--video_length", str(args.video_length)]
    else:
        upstream_args += ["--visualizer", "none"]
    warmstart_critic_warmup = (
        (WARMSTART_DEFAULT_CRITIC_WARMUP_ITERS if args.warmstart_critic_warmup is None else args.warmstart_critic_warmup)
        if args.warmstart
        else None
    )
    plan = {"execute": args.execute, "task": task, "upstream_entry": str(entry), "argv": upstream_args[1:],
            "working_directory": str(project), "urdf": str(args.urdf.resolve()),
            "usd_cache": str(args.usd_cache.resolve()), "cumulative_target": 20000 if args.legacy else 100000,
            "play_terrain": args.terrain or "mixed" if args.mode == "play" else None,
            "play_fixed_level": args.level,
            "candidate_overrides": candidate_overrides,
            "seed": args.seed,
            "checkpoint_source": str(args.checkpoint.resolve()) if args.checkpoint else None,
            "play_output": str(play_output) if play_output else None,
            "training_state": ("playback" if args.mode == "play" else
                               "warmstart_weights_only_from_0" if args.warmstart else
                               "native_resume_with_episode_reset" if args.resume else "fresh_random_initialization_from_0"),
            "checkpoint_validation": ("native format/task/course checked for resume; warmstart locks network (URDF override enabled); legacy continuation remains blocked"
                                      if args.allow_urdf_change else
                                      "native format/task/course checked for resume; warmstart locks URDF/network; legacy continuation remains blocked"),
            "allow_urdf_change": bool(args.allow_urdf_change),
            "prior_updates": args.prior_updates,
            "speed_start_iter": args.speed_start_iter,
            "speed_catchup_rate": args.speed_catchup_rate,
            "warmstart_min_std": args.warmstart_min_std,
            "warmstart_lr": args.warmstart_lr,
            "warmstart_critic_warmup": warmstart_critic_warmup,
            "recording": "Go2 video_utils / env.video_recorders / Newton GL" if args.video else "disabled"}
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute:
        return 0
    for path in (entry, args.urdf, *([args.checkpoint] if args.checkpoint else [])):
        if not path.is_file():
            parser.error(f"Required file is missing: {path}")
    if play_output:
        def digest(path):
            with path.open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest()
        play_output.mkdir(parents=True, exist_ok=False)
        source_digest = digest(args.checkpoint)
        shutil.copy2(args.checkpoint, checkpoint)
        if digest(checkpoint) != source_digest:
            raise RuntimeError("Isolated playback checkpoint copy failed SHA-256 verification")
        # Preserve source parameter provenance; upstream writes exports/videos only beside this copy.
        for name in ("agent.yaml", "env.yaml"):
            source = args.checkpoint.parent / "params" / name
            if not source.is_file():
                source = args.checkpoint.parent / name
            if source.is_file():
                (play_output / "params").mkdir(exist_ok=True)
                shutil.copy2(source, play_output / "params" / name)
        (play_output / "playback_input.json").write_text(json.dumps({
            "source": str(args.checkpoint.resolve()), "copy": str(checkpoint), "sha256": source_digest,
            "mode": "diagnostic_fresh_course", "formal_progress_changed": False,
            "candidate_overrides": candidate_overrides}, indent=2), encoding="utf-8")
    paths = [project / "source", project / "scripts" / "rsl_rl", project / "source" / "rsl_rl", go2 / "scripts" / "rsl_rl", go2 / "source" / "rsl_rl", go2 / "source" / "go2_rl_lab"]
    sys.path[:0] = [str(path) for path in paths]
    os.environ["NEWPOSE_URDF"] = str(args.urdf.resolve())
    os.environ["NEWPOSE_USD_CACHE"] = str(args.usd_cache.resolve())
    os.environ["NEWPOSE_CANDIDATE_OVERRIDES"] = json.dumps(candidate_overrides)
    os.environ["NEWPOSE_RUN_MODE"] = args.mode
    os.environ["NEWPOSE_SEED"] = str(args.seed)
    if args.warmstart:
        os.environ["NEWPOSE_WARMSTART_WEIGHTS_ONLY"] = "1"
    else:
        os.environ.pop("NEWPOSE_WARMSTART_WEIGHTS_ONLY", None)
    if args.allow_urdf_change:
        os.environ["NEWPOSE_WARMSTART_ALLOW_URDF_CHANGE"] = "1"
    else:
        os.environ.pop("NEWPOSE_WARMSTART_ALLOW_URDF_CHANGE", None)
    for env_key, arg_val in (
        ("NEWPOSE_WARMSTART_PRIOR_UPDATES", args.prior_updates),
        ("NEWPOSE_WARMSTART_SPEED_START_ITER", args.speed_start_iter),
        ("NEWPOSE_WARMSTART_SPEED_CATCHUP_RATE", args.speed_catchup_rate),
        ("NEWPOSE_WARMSTART_MIN_STD", args.warmstart_min_std),
        ("NEWPOSE_WARMSTART_LR", args.warmstart_lr),
        ("NEWPOSE_WARMSTART_CRITIC_WARMUP_ITERS", warmstart_critic_warmup),
    ):
        if arg_val is not None:
            os.environ[env_key] = str(arg_val)
        else:
            os.environ.pop(env_key, None)
    if args.mode == "play":
        os.environ["NEWPOSE_EVAL_TERRAIN"] = args.terrain or "mixed"
        if args.play_mode is not None:
            os.environ["THUNDER_HANDSTAND_PLAY_MODE"] = args.play_mode
        else:
            os.environ.pop("THUNDER_HANDSTAND_PLAY_MODE", None)
        if args.level is not None:
            os.environ["NEWPOSE_EVAL_LEVEL"] = str(args.level)
        else:
            os.environ.pop("NEWPOSE_EVAL_LEVEL", None)
    os.chdir(project)
    # Register the official isolated importer's USD schemas before any Lab schema lookup.
    from isaacsim.asset.importer.urdf import URDFImporter  # noqa: F401
    import thunder_lab3.tasks.thunder  # noqa: F401
    import thunder_lab3.tasks.handstand  # noqa: F401
    if args.mode == "play":
        from rsl_rl import utils as rsl_utils
        import yaml
        upstream_export_config = rsl_utils.export_model_config

        def export_thunder_config(**kwargs):
            # Upstream assumes a zero-based iteration; our adapter carries completed update count.
            destination = Path(upstream_export_config(**kwargs))
            metadata = yaml.safe_load(destination.read_text(encoding="utf-8"))
            completed = int(kwargs["checkpoint_iteration"])
            metadata["training_progress"]["completed_learning_iterations"] = completed
            metadata["training_progress"]["estimated_environment_steps"] = None
            metadata["training_progress"]["count_semantics"] = "completed_updates; environment count may change across migration"
            metadata["checkpoint"]["completed_updates"] = completed
            num_single = int(kwargs.get("num_single_obs", 53))
            num_actor = int(kwargs.get("num_actor_obs", num_single * 10))
            metadata["deployment_model"].update({
                "policy_input": f"{num_actor} values: ten frame-major {num_single}-value observations, oldest first",
                "policy_output": "16 actions: leg-major FR/FL/RR/RL hip/thigh/calf, then FR/FL/RR/RL wheels",
                "history_layout": "frame_major_current_last", "history_owned_by_caller": True,
                "checkpoint_transfer_equivalence_validated": False,
                "evaluation_mode": "diagnostic_fresh_course",
            })
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            temporary.write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")
            temporary.replace(destination)
            return str(destination)

        rsl_utils.export_model_config = export_thunder_config
    sys.argv = upstream_args
    runpy.run_path(str(entry), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
