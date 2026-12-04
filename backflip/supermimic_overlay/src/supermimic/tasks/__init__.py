"""Register SuperMimic tasks."""

from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task

from .env_cfgs import gencoord_env_cfg, maxcoord_env_cfg
from .thunder_v5 import (
  thunder_v5_gencoord_env_cfg,
  thunder_v5_sim2real_env_cfg,
  thunder_v5_spinjump_sim2real_env_cfg,
)

# We reuse the RL config from the base tracking task
BASE_TASK_ID = "Mjlab-Tracking-Flat-Unitree-G1"

try:
  register_mjlab_task(
    task_id="SuperMimic-GenCoord-G1",
    env_cfg=gencoord_env_cfg(),
    play_env_cfg=gencoord_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass

try:
  register_mjlab_task(
    task_id="SuperMimic-MaxCoord-G1",
    env_cfg=maxcoord_env_cfg(),
    play_env_cfg=maxcoord_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass

try:
  register_mjlab_task(
    task_id="SuperMimic-GenCoord-ThunderV5",
    env_cfg=thunder_v5_gencoord_env_cfg(),
    play_env_cfg=thunder_v5_gencoord_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  pass

try:
  register_mjlab_task(
    task_id="SuperMimic-GenCoord-ThunderV5-Sim2Real",
    env_cfg=thunder_v5_sim2real_env_cfg(),
    play_env_cfg=thunder_v5_sim2real_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  pass

try:
  register_mjlab_task(
    task_id="SuperMimic-GenCoord-ThunderV5-Flat120",
    env_cfg=thunder_v5_gencoord_env_cfg(
      leg_effort_limit=120.0,
      leg_saturation_effort=240.0,
      leg_velocity_limit=17.48,
    ),
    play_env_cfg=thunder_v5_gencoord_env_cfg(
      play=True,
      leg_effort_limit=120.0,
      leg_saturation_effort=240.0,
      leg_velocity_limit=17.48,
    ),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  pass

try:
  register_mjlab_task(
    task_id="SuperMimic-GenCoord-ThunderV5-SpinJump-Sim2Real",
    env_cfg=thunder_v5_spinjump_sim2real_env_cfg(),
    play_env_cfg=thunder_v5_spinjump_sim2real_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  pass
