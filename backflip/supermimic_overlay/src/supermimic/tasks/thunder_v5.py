"""Thunder V5 wheeled-quadruped robot and SuperMimic environment configurations."""

from __future__ import annotations

from pathlib import Path

import mjlab.envs.mdp as mdp
import mujoco
from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.utils.spec_config import CollisionCfg

from supermimic.tasks.env_cfgs import (
  _goal_obs_group,
  _sensor_actor_group,
  joint_pos,
  joint_vel,
  root_ang_vel,
  root_lin_vel,
  root_ori,
  root_pos,
)

THUNDER_V5_XML: Path = (
  Path(__file__).resolve().parent.parent / "assets" / "thunder_v5" / "thunder_v5.xml"
)
assert THUNDER_V5_XML.exists(), f"Missing Thunder V5 MJCF: {THUNDER_V5_XML}"

THUNDER_V5_POSE: dict[str, float] = {
  "fr_hip_joint": -0.12,
  "fr_thigh_joint": -0.93,
  "fr_calf_joint": 1.96,
  "fr_foot_joint": 0.0,
  "fl_hip_joint": 0.12,
  "fl_thigh_joint": 0.93,
  "fl_calf_joint": -1.96,
  "fl_foot_joint": 0.0,
  "rr_hip_joint": 0.12,
  "rr_thigh_joint": 0.93,
  "rr_calf_joint": -1.96,
  "rr_foot_joint": 0.0,
  "rl_hip_joint": -0.12,
  "rl_thigh_joint": -0.93,
  "rl_calf_joint": 1.96,
  "rl_foot_joint": 0.0,
}

THUNDER_V5_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.4606423667),
  joint_pos=THUNDER_V5_POSE,
  joint_vel={".*": 0.0},
)

_FOOT_REGEX = r"^(fr|fl|rr|rl)_foot_collision$"
_COLLISION_REGEX = r".*_collision\d*"

THUNDER_V5_COLLISION = CollisionCfg(
  geom_names_expr=(_COLLISION_REGEX,),
  contype=1,
  conaffinity=1,
  condim={_FOOT_REGEX: 4, _COLLISION_REGEX: 1},
  priority={_FOOT_REGEX: 1, ".*": 0},
  friction={_FOOT_REGEX: (1.0, 5e-3, 1e-4)},
  solref={_FOOT_REGEX: (0.004, 1.0), _COLLISION_REGEX: (0.01, 1.0)},
)

THUNDER_V5_ACTION_SCALE: dict[str, float] = {
  ".*_hip_joint": 0.5,
  ".*_thigh_joint": 0.5,
  ".*_calf_joint": 0.5,
  ".*_foot_joint": 2.0,
}


def get_thunder_v5_robot_cfg(
  leg_effort_limit: float = 120.0,
  leg_saturation_effort: float = 120.0,
  leg_velocity_limit: float = 17.48,
  delay_min_lag: int = 0,
  delay_max_lag: int = 0,
  delay_hold_prob: float = 0.0,
  delay_update_period: int = 0,
) -> EntityCfg:
  """Build Thunder V5 EntityCfg with configurable DC-motor torque-speed bounds."""
  articulation = EntityArticulationInfoCfg(
    soft_joint_pos_limit_factor=0.9,
    actuators=(
      DcMotorActuatorCfg(
        target_names_expr=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"),
        stiffness=90.0,
        damping=6.93,
        effort_limit=leg_effort_limit,
        saturation_effort=leg_saturation_effort,
        velocity_limit=leg_velocity_limit,
        delay_min_lag=delay_min_lag,
        delay_max_lag=delay_max_lag,
        delay_hold_prob=delay_hold_prob,
        delay_update_period=delay_update_period,
      ),
      DcMotorActuatorCfg(
        target_names_expr=(".*_foot_joint",),
        stiffness=17.0,
        damping=1.0,
        effort_limit=17.0,
        saturation_effort=17.0,
        velocity_limit=40.0,
        delay_min_lag=delay_min_lag,
        delay_max_lag=delay_max_lag,
        delay_hold_prob=delay_hold_prob,
        delay_update_period=delay_update_period,
      ),
    ),
  )
  return EntityCfg(
    init_state=THUNDER_V5_INIT_STATE,
    collisions=(THUNDER_V5_COLLISION,),
    spec_fn=lambda: mujoco.MjSpec.from_file(str(THUNDER_V5_XML)),
    articulation=articulation,
    sort_actuators=True,
  )


def thunder_v5_gencoord_env_cfg(
  play: bool = False,
  leg_effort_limit: float = 120.0,
  leg_saturation_effort: float = 120.0,
  leg_velocity_limit: float = 17.48,
  delay_min_lag: int = 0,
  delay_max_lag: int = 0,
  delay_hold_prob: float = 0.0,
  delay_update_period: int = 0,
) -> ManagerBasedRlEnvCfg:
  """Create generalized-coordinate SuperMimic tracking env config for Thunder V5."""
  cfg = make_tracking_env_cfg()

  cfg.scene.entities = {
    "robot": get_thunder_v5_robot_cfg(
      leg_effort_limit=leg_effort_limit,
      leg_saturation_effort=leg_saturation_effort,
      leg_velocity_limit=leg_velocity_limit,
      delay_min_lag=delay_min_lag,
      delay_max_lag=delay_max_lag,
      delay_hold_prob=delay_hold_prob,
      delay_update_period=delay_update_period,
    )
  }
  cfg.scene.sensors = ()

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = THUNDER_V5_ACTION_SCALE

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.anchor_body_name = "base_link"
  motion_cmd.body_names = (
    "base_link",
    "fr_thigh_Link",
    "fr_calf_Link",
    "fr_foot_Link",
    "fl_thigh_Link",
    "fl_calf_Link",
    "fl_foot_Link",
    "rr_thigh_Link",
    "rr_calf_Link",
    "rr_foot_Link",
    "rl_thigh_Link",
    "rl_calf_Link",
    "rl_foot_Link",
  )
  motion_cmd.pose_range = {
    "x": (-0.03, 0.03),
    "y": (-0.03, 0.03),
    "z": (-0.01, 0.01),
    "roll": (-0.06, 0.06),
    "pitch": (-0.08, 0.08),
    "yaw": (-0.1, 0.1),
  }
  motion_cmd.velocity_range = {
    "x": (-0.15, 0.15),
    "y": (-0.15, 0.15),
    "z": (-0.15, 0.15),
    "roll": (-0.25, 0.25),
    "pitch": (-0.25, 0.25),
    "yaw": (-0.25, 0.25),
  }
  motion_cmd.joint_position_range = (-0.05, 0.05)

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = _FOOT_REGEX
  cfg.events["foot_friction"].params["ranges"] = (0.65, 1.2)
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.015, 0.015),
    1: (-0.015, 0.015),
    2: (-0.015, 0.015),
  }
  cfg.events["encoder_bias"].params["bias_range"] = (-0.01, 0.01)
  cfg.events = {
    name: term
    for name, term in cfg.events.items()
    if name in {"foot_friction", "base_com", "encoder_bias"}
  }

  cfg.observations["actor"] = _sensor_actor_group()
  cfg.observations["full_state"] = ObservationGroupCfg(
    terms={
      "root_pos": ObservationTermCfg(func=root_pos),
      "root_ori": ObservationTermCfg(func=root_ori),
      "joint_pos": ObservationTermCfg(func=joint_pos),
      "root_lin_vel": ObservationTermCfg(func=root_lin_vel),
      "root_ang_vel": ObservationTermCfg(func=root_ang_vel),
      "joint_vel": ObservationTermCfg(func=joint_vel),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )
  cfg.observations["goal"] = _goal_obs_group()

  cfg.rewards.pop("self_collisions", None)
  cfg.rewards["joint_limit"].weight = -2.0

  cfg.terminations.pop("ee_body_pos", None)
  cfg.terminations["anchor_pos"].params["threshold"] = 0.35
  cfg.terminations["anchor_ori"].params["threshold"] = 1.0

  cfg.sim = SimulationCfg(
    nconmax=64,
    njmax=250,
    mujoco=MujocoCfg(
      timestep=0.005,
      iterations=10,
      ls_iterations=20,
    ),
  )
  cfg.decimation = 4
  cfg.episode_length_s = 5.0
  cfg.viewer.body_name = "base_link"

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.joint_position_range = (0.0, 0.0)
    motion_cmd.sampling_mode = "start"

  return cfg


def thunder_v5_sim2real_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Thunder V5 Sim2Real env config with latency, extended inertia/motor DR, and disturbances."""
  cfg = thunder_v5_gencoord_env_cfg(
    play=play,
    leg_effort_limit=120.0,
    leg_saturation_effort=120.0,
    leg_velocity_limit=17.48,
    delay_min_lag=0,
    delay_max_lag=2,
    delay_hold_prob=0.5,
    delay_update_period=4,
  )

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  if not play:
    motion_cmd.pose_range = {
      "x": (-0.03, 0.03),
      "y": (-0.03, 0.03),
      "z": (-0.01, 0.01),
      "roll": (-0.10, 0.10),
      "pitch": (-0.10, 0.10),
      "yaw": (-0.10, 0.10),
    }
    motion_cmd.velocity_range = {
      "x": (-0.20, 0.20),
      "y": (-0.20, 0.20),
      "z": (-0.20, 0.20),
      "roll": (-0.30, 0.30),
      "pitch": (-0.30, 0.30),
      "yaw": (-0.30, 0.30),
    }
    motion_cmd.joint_position_range = (-0.06, 0.06)

  foot_friction = cfg.events["foot_friction"]
  foot_friction.params["ranges"] = (0.45, 1.35)
  base_com = cfg.events["base_com"]
  base_com.params["ranges"] = {0: (-0.03, 0.03), 1: (-0.03, 0.03), 2: (-0.03, 0.03)}
  encoder_bias = cfg.events["encoder_bias"]
  encoder_bias.params["bias_range"] = (-0.025, 0.025)

  events: dict[str, EventTermCfg] = {
    "base_mass_inertia": EventTermCfg(
      func=dr.pseudo_inertia,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)),
        "alpha_range": (-0.04, 0.04),
      },
    ),
    "foot_friction": foot_friction,
    "base_com": base_com,
    "encoder_bias": encoder_bias,
    "actuator_pd_gains": EventTermCfg(
      func=dr.pd_gains,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "kp_range": (0.90, 1.10),
        "kd_range": (0.90, 1.10),
        "operation": "scale",
        "distribution": "uniform",
      },
    ),
    "actuator_effort_limits": EventTermCfg(
      func=dr.effort_limits,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "effort_limit_range": (0.85, 1.00),
        "operation": "scale",
        "distribution": "uniform",
      },
    ),
  }
  if not play:
    events["push_robot"] = EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(2.0, 3.0),
      params={
        "velocity_range": {
          "x": (-0.12, 0.12),
          "y": (-0.12, 0.12),
          "roll": (-0.20, 0.20),
          "pitch": (-0.20, 0.20),
          "yaw": (-0.20, 0.20),
        }
      },
    )
  cfg.events = events

  cfg.rewards["action_rate_l2"].weight = -0.2
  cfg.rewards["joint_limit"].weight = -2.0
  return cfg


THUNDER_V5_SPINJUMP_ACTION_SCALE: dict[str, float] = {
  ".*_hip_joint": 0.5,
  ".*_thigh_joint": 0.5,
  ".*_calf_joint": 0.5,
  ".*_foot_joint": 4.5,
}


def thunder_v5_spinjump_sim2real_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Thunder V5 Sim2Real env config tailored for acrobatic 180°/360° spin-jumps."""
  cfg = thunder_v5_sim2real_env_cfg(play=play)
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = THUNDER_V5_SPINJUMP_ACTION_SCALE
  cfg.rewards["action_rate_l2"].weight = -0.15
  cfg.terminations["anchor_ori"].params["threshold"] = 0.80
  return cfg
