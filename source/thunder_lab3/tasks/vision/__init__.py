"""Thunder V5 AME-2 Vision Teacher & Student Gym task registration."""
from __future__ import annotations

import os

try:
    import gymnasium as gym
except ModuleNotFoundError:
    gym = None

from .config import VISION_STUDENT_TASK_ID, VISION_TEACHER_TASK_ID

TEACHER_TASK_ID = VISION_TEACHER_TASK_ID
STUDENT_TASK_ID = VISION_STUDENT_TASK_ID


def make_vision_env(cfg, **kwargs):
    from isaaclab.envs import ManagerBasedRLEnv

    seed = os.environ.get("NEWPOSE_SEED")
    if seed is not None:
        seed_int = int(seed)
        if not 0 <= seed_int < 2**32:
            raise ValueError("NEWPOSE_SEED must be in [0, 2**32)")
        cfg.seed = seed_int
    return ManagerBasedRLEnv(cfg=cfg, **kwargs)


def register_vision_tasks() -> None:
    if gym is None:
        raise ModuleNotFoundError("gymnasium is required to register Thunder Vision Gym tasks")
    if TEACHER_TASK_ID not in gym.envs.registry:
        gym.register(
            id=TEACHER_TASK_ID,
            entry_point="thunder_lab3.tasks.vision:make_vision_env",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": "thunder_lab3.tasks.vision.env_cfg:ThunderVisionTeacherEnvCfg",
                "play_env_cfg_entry_point": "thunder_lab3.tasks.vision.env_cfg:ThunderVisionTeacherPlayEnvCfg",
                "rsl_rl_cfg_entry_point": "thunder_lab3.tasks.vision.rsl_rl_cfg:ThunderVisionTeacherRunnerCfg",
            },
        )
    if STUDENT_TASK_ID not in gym.envs.registry:
        gym.register(
            id=STUDENT_TASK_ID,
            entry_point="thunder_lab3.tasks.vision:make_vision_env",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": "thunder_lab3.tasks.vision.env_cfg:ThunderVisionStudentEnvCfg",
                "play_env_cfg_entry_point": "thunder_lab3.tasks.vision.env_cfg:ThunderVisionStudentPlayEnvCfg",
                "rsl_rl_cfg_entry_point": "thunder_lab3.tasks.vision.rsl_rl_cfg:ThunderVisionStudentRunnerCfg",
            },
        )


if gym is not None:
    register_vision_tasks()
