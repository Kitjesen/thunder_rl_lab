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
from thunder_lab3.assets.contract import validate_urdf
from thunder_lab3.tasks.thunder.config import ACTION_DELAY_MAX_STEPS, ActionDelayBuffer
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, LEG_JOINTS


class DelayedJointPositionAction(mdp.JointPositionAction):
    """JointPositionAction with random per-episode CAN TX integer step delay."""

    def __init__(self, cfg: "DelayedJointPositionActionCfg", env):
        super().__init__(cfg, env)
        self._delay_buffer = ActionDelayBuffer(
            num_envs=self.num_envs,
            action_dim=self.action_dim,
            max_delay_steps=int(cfg.max_delay_steps),
            device=self.device,
            dtype=self._raw_actions.dtype,
        )

    def process_actions(self, actions: torch.Tensor):
        # Preserve raw_actions as un-delayed command so obs previous_action matches deployed firmware.
        self._raw_actions[:] = actions
        delayed = self._delay_buffer.compute(actions)
        self._processed_actions = delayed * self._scale
        self._processed_actions.add_(self._offset)
        if self.cfg.clip is not None:
            self._processed_actions.clamp_(min=self._clip[:, :, 0], max=self._clip[:, :, 1])

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        self._delay_buffer.reset(env_ids)


class DelayedJointVelocityAction(mdp.JointVelocityAction):
    """JointVelocityAction with random per-episode CAN TX integer step delay."""

    def __init__(self, cfg: "DelayedJointVelocityActionCfg", env):
        super().__init__(cfg, env)
        self._delay_buffer = ActionDelayBuffer(
            num_envs=self.num_envs,
            action_dim=self.action_dim,
            max_delay_steps=int(cfg.max_delay_steps),
            device=self.device,
            dtype=self._raw_actions.dtype,
        )

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        delayed = self._delay_buffer.compute(actions)
        self._processed_actions = delayed * self._scale
        self._processed_actions.add_(self._offset)
        if self.cfg.clip is not None:
            self._processed_actions.clamp_(min=self._clip[:, :, 0], max=self._clip[:, :, 1])

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        self._delay_buffer.reset(env_ids)


@configclass
class DelayedJointPositionActionCfg(mdp.JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    max_delay_steps: int = 0


@configclass
class DelayedJointVelocityActionCfg(mdp.JointVelocityActionCfg):
    class_type: type = DelayedJointVelocityAction
    max_delay_steps: int = 0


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


def fresh_actions_cfg(max_delay_steps: int = ACTION_DELAY_MAX_STEPS):
    """Bound fresh-policy leg targets and wheel velocity targets by URDF limits with CAN action delay."""
    asset = validate_urdf(os.environ["NEWPOSE_URDF"])
    return ActionsCfg(
        joint_pos=DelayedJointPositionActionCfg(
            asset_name="robot",
            joint_names=list(LEG_JOINTS),
            preserve_order=True,
            scale={".*_hip_joint": .125, "^(?!.*_hip_joint).*": .25},
            use_default_offset=True,
            clip=asset["joint_position_limits"],
            max_delay_steps=int(max_delay_steps),
        ),
        joint_vel=DelayedJointVelocityActionCfg(
            asset_name="robot",
            joint_names=list(JOINTS[12:]),
            preserve_order=True,
            scale=5.,
            use_default_offset=True,
            clip={name: (-limit, limit) for name, limit in asset["wheel_velocity_limits"].items()},
            max_delay_steps=int(max_delay_steps),
        ),
    )
