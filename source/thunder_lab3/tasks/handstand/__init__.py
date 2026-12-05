"""Registration for Thunder-Handstand-Spin-v0."""
import os

try:
    import gymnasium as gym
except ModuleNotFoundError:
    gym = None

from .config import HANDSTAND_TASK_ID


def make_handstand_env(cfg, **kwargs):
    from isaaclab.envs import ManagerBasedRLEnv

    seed = os.environ.get("NEWPOSE_SEED")
    if seed is not None:
        seed = int(seed)
        if not 0 <= seed < 2**32:
            raise ValueError("NEWPOSE_SEED must be in [0, 2**32)")
        cfg.seed = seed
    return ManagerBasedRLEnv(cfg=cfg, **kwargs)


def register_handstand_tasks():
    if gym is None:
        raise ModuleNotFoundError("gymnasium is required to register Thunder handstand tasks")
    if HANDSTAND_TASK_ID in gym.envs.registry:
        return
    gym.register(
        id=HANDSTAND_TASK_ID,
        entry_point="thunder_lab3.tasks.handstand:make_handstand_env",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "thunder_lab3.tasks.handstand.env_cfg:ThunderHandstandEnvCfg",
            "play_env_cfg_entry_point": "thunder_lab3.tasks.handstand.env_cfg:ThunderHandstandPlayEnvCfg",
            "rsl_rl_cfg_entry_point": "thunder_lab3.tasks.handstand.rsl_rl_cfg:ThunderHandstandMoeCtsRunnerCfg",
        },
    )


if gym is not None:
    register_handstand_tasks()
