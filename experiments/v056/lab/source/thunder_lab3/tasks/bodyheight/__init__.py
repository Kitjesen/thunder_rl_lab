"""Registration for Thunder-BodyHeight-v0 (Thunder V5 moving body-height control)."""
import os

try:
    import gymnasium as gym
except ModuleNotFoundError:
    gym = None

from .config import BODYHEIGHT_TASK_ID


def make_bodyheight_env(cfg, **kwargs):
    from isaaclab.envs import ManagerBasedRLEnv

    seed = os.environ.get("NEWPOSE_SEED")
    if seed is not None:
        seed = int(seed)
        if not 0 <= seed < 2**32:
            raise ValueError("NEWPOSE_SEED must be in [0, 2**32)")
        cfg.seed = seed
    return ManagerBasedRLEnv(cfg=cfg, **kwargs)


def register_bodyheight_tasks():
    if gym is None:
        raise ModuleNotFoundError("gymnasium is required to register Thunder body-height tasks")
    if BODYHEIGHT_TASK_ID in gym.envs.registry:
        return
    gym.register(
        id=BODYHEIGHT_TASK_ID,
        entry_point="thunder_lab3.tasks.bodyheight:make_bodyheight_env",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "thunder_lab3.tasks.bodyheight.env_cfg:ThunderBodyHeightEnvCfg",
            "play_env_cfg_entry_point": "thunder_lab3.tasks.bodyheight.env_cfg:ThunderBodyHeightPlayEnvCfg",
            "rsl_rl_cfg_entry_point": "thunder_lab3.tasks.bodyheight.rsl_rl_cfg:ThunderBodyHeightMoeCtsRunnerCfg",
        },
    )


if gym is not None:
    register_bodyheight_tasks()
