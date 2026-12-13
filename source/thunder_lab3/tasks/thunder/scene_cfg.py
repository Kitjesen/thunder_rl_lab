"""Scene sensors and wheel-leg actions shared by fresh and legacy playback tasks."""
import os
from collections.abc import Sequence
from dataclasses import MISSING

import torch
from isaaclab.envs import mdp
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from thunder_lab3.assets.contract import REAR_CALF_ELBOW_MAX_RAD, validate_urdf
from thunder_lab3.tasks.thunder.config import (
    ACTION_DELAY_MAX_STEPS,
    ACTION_DELAY_TAIL_PROB,
    ACTION_DELAY_TAIL_STEPS,
    WHEEL_NO_LOAD_VELOCITY_RAD_S,
    WHEEL_NOMINAL_EFFORT_LIMIT_NM,
    WHEEL_SATURATION_EFFORT_NM,
    ActionDelayBuffer,
    SharedActionDelaySchedule,
    clamp_wheel_velocity_target_back_emf,
)
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, LEG_JOINTS


def _shared_action_delay(
    env,
    max_delay_steps: int,
    device,
    tail_delay_steps: int = 0,
    tail_delay_prob: float = 0.0,
) -> SharedActionDelaySchedule | None:
    """Return one shared per-env CAN lag schedule across leg and wheel action terms."""
    max_steps = int(max_delay_steps)
    t_steps = int(tail_delay_steps)
    t_prob = float(tail_delay_prob)
    if max_steps <= 0:
        return None
    schedule = getattr(env, "_thunder_shared_action_delay", None)
    if schedule is None:
        schedule = SharedActionDelaySchedule(
            num_envs=env.num_envs,
            max_delay_steps=max_steps,
            device=device,
            tail_delay_steps=t_steps,
            tail_delay_prob=t_prob,
        )
        env._thunder_shared_action_delay = schedule
    elif (
        schedule.max_delay_steps != max_steps
        or schedule.num_envs != env.num_envs
        or schedule.tail_delay_steps != t_steps
        or schedule.tail_delay_prob != t_prob
    ):
        raise ValueError(
            "Leg and wheel action terms must share identical delay settings and num_envs "
            f"(existing={(schedule.num_envs, schedule.max_delay_steps, schedule.tail_delay_steps, schedule.tail_delay_prob)}, "
            f"got={(env.num_envs, max_steps, t_steps, t_prob)})"
        )
    return schedule


class DelayedJointPositionAction(mdp.JointPositionAction):
    """JointPositionAction with shared per-episode CAN TX integer step delay."""

    def __init__(self, cfg: "DelayedJointPositionActionCfg", env):
        super().__init__(cfg, env)
        self._shared_delay = _shared_action_delay(
            env,
            int(cfg.max_delay_steps),
            self.device,
            tail_delay_steps=int(getattr(cfg, "tail_delay_steps", 0)),
            tail_delay_prob=float(getattr(cfg, "tail_delay_prob", 0.0)),
        )
        buf_max = 0 if self._shared_delay is None else self._shared_delay.effective_max_delay_steps
        self._delay_buffer = ActionDelayBuffer(
            num_envs=self.num_envs,
            action_dim=self.action_dim,
            max_delay_steps=buf_max,
            device=self.device,
            dtype=self._raw_actions.dtype,
            shared_lags=None if self._shared_delay is None else self._shared_delay.lags,
        )

    def process_actions(self, actions: torch.Tensor):
        # Preserve raw_actions as un-delayed command so obs previous_action matches deployed firmware.
        self._raw_actions[:] = actions
        if self._shared_delay is not None:
            self._shared_delay.materialize()
        delayed = self._delay_buffer.compute(actions)
        self._processed_actions = delayed * self._scale
        self._processed_actions.add_(self._offset)
        if self.cfg.clip is not None:
            self._processed_actions.clamp_(min=self._clip[:, :, 0], max=self._clip[:, :, 1])

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if self._shared_delay is not None:
            self._shared_delay.mark_reset(env_ids)
            self._delay_buffer.reset(env_ids, resample_lag=False)
        else:
            self._delay_buffer.reset(env_ids)


class DelayedJointVelocityAction(mdp.JointVelocityAction):
    """JointVelocityAction with shared CAN TX delay and RS02 back-EMF velocity-target clamping."""

    def __init__(self, cfg: "DelayedJointVelocityActionCfg", env):
        super().__init__(cfg, env)
        self._shared_delay = _shared_action_delay(
            env,
            int(cfg.max_delay_steps),
            self.device,
            tail_delay_steps=int(getattr(cfg, "tail_delay_steps", 0)),
            tail_delay_prob=float(getattr(cfg, "tail_delay_prob", 0.0)),
        )
        buf_max = 0 if self._shared_delay is None else self._shared_delay.effective_max_delay_steps
        self._delay_buffer = ActionDelayBuffer(
            num_envs=self.num_envs,
            action_dim=self.action_dim,
            max_delay_steps=buf_max,
            device=self.device,
            dtype=self._raw_actions.dtype,
            shared_lags=None if self._shared_delay is None else self._shared_delay.lags,
        )

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        if self._shared_delay is not None:
            self._shared_delay.materialize()
        delayed = self._delay_buffer.compute(actions)
        self._processed_actions = delayed * self._scale
        self._processed_actions.add_(self._offset)
        if self.cfg.clip is not None:
            self._processed_actions.clamp_(min=self._clip[:, :, 0], max=self._clip[:, :, 1])

    def apply_actions(self):
        target = self.processed_actions
        if getattr(self.cfg, "enable_back_emf_clip", False):
            data = self._asset.data
            target = clamp_wheel_velocity_target_back_emf(
                target,
                joint_vel=data.joint_vel.torch[:, self._joint_ids],
                damping=data.joint_damping.torch[:, self._joint_ids],
                effort_limit=data.joint_effort_limits.torch[:, self._joint_ids],
                nominal_effort_limit=float(self.cfg.nominal_effort_limit),
                saturation_effort=float(self.cfg.saturation_effort),
                no_load_velocity=float(self.cfg.no_load_velocity),
            )
        self._asset.set_joint_velocity_target_index(target=target, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if self._shared_delay is not None:
            self._shared_delay.mark_reset(env_ids)
            self._delay_buffer.reset(env_ids, resample_lag=False)
        else:
            self._delay_buffer.reset(env_ids)


@configclass
class DelayedJointPositionActionCfg(mdp.JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    max_delay_steps: int = 0
    tail_delay_steps: int = 0
    tail_delay_prob: float = 0.0


@configclass
class DelayedJointVelocityActionCfg(mdp.JointVelocityActionCfg):
    class_type: type = DelayedJointVelocityAction
    max_delay_steps: int = 0
    tail_delay_steps: int = 0
    tail_delay_prob: float = 0.0
    enable_back_emf_clip: bool = False
    nominal_effort_limit: float = WHEEL_NOMINAL_EFFORT_LIMIT_NM
    saturation_effort: float = WHEEL_SATURATION_EFFORT_NM
    no_load_velocity: float = WHEEL_NO_LOAD_VELOCITY_RAD_S


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane")
    robot = None
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", update_period=0., history_length=3)
    height_scanner = RayCasterCfg(prim_path="{ENV_REGEX_NS}/Robot/.*base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.,0.,20.)),
        pattern_cfg=patterns.GridPatternCfg(resolution=.1,size=(1.6,1.0)),ray_alignment="yaw",
        mesh_prim_paths=["/World/ground"], global_world_only=True, max_distance=100., update_period=0.02)


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(asset_name="robot",joint_names=list(LEG_JOINTS),preserve_order=True,
        scale={".*_hip_joint":.125,"^(?!.*_hip_joint).*":.25},use_default_offset=True,clip={".*":(-100.,100.)})
    joint_vel = mdp.JointVelocityActionCfg(asset_name="robot",joint_names=list(JOINTS[12:]),preserve_order=True,
        scale=5.,use_default_offset=True,clip={".*":(-44.,44.)})


def fresh_actions_cfg(
    max_delay_steps: int = ACTION_DELAY_MAX_STEPS,
    tail_delay_steps: int = ACTION_DELAY_TAIL_STEPS,
    tail_delay_prob: float = ACTION_DELAY_TAIL_PROB,
):
    """Bound fresh-policy leg targets (aligned to 5.65 rad rear-calf elbow bound) and wheel velocity targets."""
    asset = validate_urdf(os.environ["NEWPOSE_URDF"])
    leg_limits = dict(asset["joint_position_limits"])
    if "rr_calf_joint" in leg_limits:
        lo, hi = leg_limits["rr_calf_joint"]
        leg_limits["rr_calf_joint"] = (max(lo, -REAR_CALF_ELBOW_MAX_RAD), hi)
    if "rl_calf_joint" in leg_limits:
        lo, hi = leg_limits["rl_calf_joint"]
        leg_limits["rl_calf_joint"] = (lo, min(hi, REAR_CALF_ELBOW_MAX_RAD))
    return ActionsCfg(
        joint_pos=DelayedJointPositionActionCfg(
            asset_name="robot",
            joint_names=list(LEG_JOINTS),
            preserve_order=True,
            scale={".*_hip_joint": .125, "^(?!.*_hip_joint).*": .25},
            use_default_offset=True,
            clip=leg_limits,
            max_delay_steps=int(max_delay_steps),
            tail_delay_steps=int(tail_delay_steps),
            tail_delay_prob=float(tail_delay_prob),
        ),
        joint_vel=DelayedJointVelocityActionCfg(
            asset_name="robot",
            joint_names=list(JOINTS[12:]),
            preserve_order=True,
            scale=5.,
            use_default_offset=True,
            clip={name: (-limit, limit) for name, limit in asset["wheel_velocity_limits"].items()},
            max_delay_steps=int(max_delay_steps),
            tail_delay_steps=int(tail_delay_steps),
            tail_delay_prob=float(tail_delay_prob),
            enable_back_emf_clip=True,
            nominal_effort_limit=WHEEL_NOMINAL_EFFORT_LIMIT_NM,
            saturation_effort=WHEEL_SATURATION_EFFORT_NM,
            no_load_velocity=WHEEL_NO_LOAD_VELOCITY_RAD_S,
        ),
    )
