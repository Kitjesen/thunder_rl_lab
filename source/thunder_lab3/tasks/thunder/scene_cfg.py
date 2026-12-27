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
from thunder_lab3.tasks.thunder.config import (
    ACTION_DELAY_MAX_STEPS,
    ACTION_PACKET_DROP_PROB,
    WHEEL_NO_LOAD_VELOCITY_RAD_S,
    WHEEL_NOMINAL_EFFORT_LIMIT_NM,
    WHEEL_SATURATION_EFFORT_NM,
    ActionDelayBuffer,
    SharedActionDelaySchedule,
    clamp_wheel_velocity_target_back_emf,
)
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, LEG_JOINTS


def _shared_action_delay(env, max_delay_steps: int, device) -> SharedActionDelaySchedule | None:
    """Return one shared per-env CAN lag schedule across leg and wheel action terms."""
    max_steps = int(max_delay_steps)
    if max_steps <= 0:
        return None
    schedule = getattr(env, "_thunder_shared_action_delay", None)
    if schedule is None:
        schedule = SharedActionDelaySchedule(num_envs=env.num_envs, max_delay_steps=max_steps, device=device)
        env._thunder_shared_action_delay = schedule
    elif schedule.max_delay_steps != max_steps or schedule.num_envs != env.num_envs:
        raise ValueError(
            "Leg and wheel action terms must share identical max_delay_steps and num_envs "
            f"(existing={(schedule.num_envs, schedule.max_delay_steps)}, got={(env.num_envs, max_steps)})"
        )
    return schedule


class DelayedJointPositionAction(mdp.JointPositionAction):
    """JointPositionAction with shared per-episode CAN TX integer step delay."""

    def __init__(self, cfg: "DelayedJointPositionActionCfg", env):
        super().__init__(cfg, env)
        self._shared_delay = _shared_action_delay(env, int(cfg.max_delay_steps), self.device)
        self._delay_buffer = ActionDelayBuffer(
            num_envs=self.num_envs,
            action_dim=self.action_dim,
            max_delay_steps=int(cfg.max_delay_steps),
            device=self.device,
            dtype=self._raw_actions.dtype,
            shared_lags=None if self._shared_delay is None else self._shared_delay.lags,
            packet_drop_prob=float(getattr(cfg, "packet_drop_prob", 0.0)),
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
        self._shared_delay = _shared_action_delay(env, int(cfg.max_delay_steps), self.device)
        self._delay_buffer = ActionDelayBuffer(
            num_envs=self.num_envs,
            action_dim=self.action_dim,
            max_delay_steps=int(cfg.max_delay_steps),
            device=self.device,
            dtype=self._raw_actions.dtype,
            shared_lags=None if self._shared_delay is None else self._shared_delay.lags,
            packet_drop_prob=float(getattr(cfg, "packet_drop_prob", 0.0)),
        )
        # v0.0.19l: Track exact 200 Hz substep peak wheel regen power across all 4 physics substeps
        self._peak_wheel_regen_w = torch.zeros((self.num_envs, self.action_dim), device=self.device, dtype=self._raw_actions.dtype)
        env._thunder_wheel_substep_peak_regen = self._peak_wheel_regen_w

    def process_actions(self, actions: torch.Tensor):
        self._peak_wheel_regen_w.zero_()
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
        data = self._asset.data
        has_dyn = hasattr(data, 'joint_vel') and hasattr(data, 'joint_damping') and hasattr(data, 'joint_effort_limits')
        if getattr(self.cfg, "enable_back_emf_clip", False):
            dq_w = data.joint_vel.torch[:, self._joint_ids]
            kd_w = data.joint_damping.torch[:, self._joint_ids]
            eff_w = data.joint_effort_limits.torch[:, self._joint_ids]
            target = clamp_wheel_velocity_target_back_emf(
                target,
                joint_vel=dq_w,
                damping=kd_w,
                effort_limit=eff_w,
                nominal_effort_limit=float(self.cfg.nominal_effort_limit),
                saturation_effort=float(self.cfg.saturation_effort),
                no_load_velocity=float(self.cfg.no_load_velocity),
            )
            tau_w = (kd_w * (target - dq_w)).clamp(-eff_w, eff_w)
            p_reg_w = (-tau_w * dq_w).clamp_min(0.0)
            torch.maximum(self._peak_wheel_regen_w, p_reg_w, out=self._peak_wheel_regen_w)
        elif has_dyn:
            dq_w = data.joint_vel.torch[:, self._joint_ids]
            kd_w = data.joint_damping.torch[:, self._joint_ids]
            eff_w = data.joint_effort_limits.torch[:, self._joint_ids]
            tau_w = (kd_w * (target - dq_w)).clamp(-eff_w, eff_w)
            p_reg_w = (-tau_w * dq_w).clamp_min(0.0)
            torch.maximum(self._peak_wheel_regen_w, p_reg_w, out=self._peak_wheel_regen_w)
        self._asset.set_joint_velocity_target_index(target=target, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            self._peak_wheel_regen_w.zero_()
        else:
            self._peak_wheel_regen_w[env_ids] = 0.0
        if self._shared_delay is not None:
            self._shared_delay.mark_reset(env_ids)
            self._delay_buffer.reset(env_ids, resample_lag=False)
        else:
            self._delay_buffer.reset(env_ids)


@configclass
class DelayedJointPositionActionCfg(mdp.JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    max_delay_steps: int = 0
    packet_drop_prob: float = 0.0


@configclass
class DelayedJointVelocityActionCfg(mdp.JointVelocityActionCfg):
    class_type: type = DelayedJointVelocityAction
    max_delay_steps: int = 0
    packet_drop_prob: float = 0.0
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
    packet_drop_prob: float = ACTION_PACKET_DROP_PROB,
):
    """Bound fresh-policy leg targets and wheel velocity targets by URDF limits with CAN action delay & packet drop."""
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
            packet_drop_prob=float(packet_drop_prob),
        ),
        joint_vel=DelayedJointVelocityActionCfg(
            asset_name="robot",
            joint_names=list(JOINTS[12:]),
            preserve_order=True,
            scale=5.,
            use_default_offset=True,
            clip={name: (-limit, limit) for name, limit in asset["wheel_velocity_limits"].items()},
            max_delay_steps=int(max_delay_steps),
            packet_drop_prob=float(packet_drop_prob),
            enable_back_emf_clip=True,
            nominal_effort_limit=WHEEL_NOMINAL_EFFORT_LIMIT_NM,
            saturation_effort=WHEEL_SATURATION_EFFORT_NM,
            no_load_velocity=WHEEL_NO_LOAD_VELOCITY_RAD_S,
        ),
    )
