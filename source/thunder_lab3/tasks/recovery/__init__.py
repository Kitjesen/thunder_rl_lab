"""Registration for Thunder-Recovery-v0 (all-pose, all-terrain fall recovery)."""
import os

try:
    import gymnasium as gym
except ModuleNotFoundError:
    gym = None

from .config import RECOVERY_POLISH_TASK_ID, RECOVERY_TASK_ID


def make_recovery_env(cfg, **kwargs):
    from isaaclab.envs import ManagerBasedRLEnv

    seed = os.environ.get("NEWPOSE_SEED")
    if seed is not None:
        seed = int(seed)
        if not 0 <= seed < 2**32:
            raise ValueError("NEWPOSE_SEED must be in [0, 2**32)")
        cfg.seed = seed
    return ManagerBasedRLEnv(cfg=cfg, **kwargs)


def register_recovery_tasks():
    if gym is None:
        raise ModuleNotFoundError("gymnasium is required to register Thunder recovery tasks")
    if RECOVERY_TASK_ID not in gym.envs.registry:
        gym.register(
            id=RECOVERY_TASK_ID,
            entry_point="thunder_lab3.tasks.recovery:make_recovery_env",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": "thunder_lab3.tasks.recovery.env_cfg:ThunderRecoveryEnvCfg",
                "play_env_cfg_entry_point": "thunder_lab3.tasks.recovery.env_cfg:ThunderRecoveryPlayEnvCfg",
                "rsl_rl_cfg_entry_point": "thunder_lab3.tasks.recovery.rsl_rl_cfg:ThunderRecoveryMoeCtsRunnerCfg",
            },
        )
    if RECOVERY_POLISH_TASK_ID not in gym.envs.registry:
        gym.register(
            id=RECOVERY_POLISH_TASK_ID,
            entry_point="thunder_lab3.tasks.recovery:make_recovery_env",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": "thunder_lab3.tasks.recovery.env_cfg:ThunderRecoveryPolishEnvCfg",
                "play_env_cfg_entry_point": "thunder_lab3.tasks.recovery.env_cfg:ThunderRecoveryPlayEnvCfg",
                "rsl_rl_cfg_entry_point": "thunder_lab3.tasks.recovery.rsl_rl_cfg:ThunderRecoveryPolishMoeCtsRunnerCfg",
            },
        )


if gym is not None:
    register_recovery_tasks()
