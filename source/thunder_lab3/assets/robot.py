"""Thunder URDF import and actuator configuration for Newton."""
import os
import math
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.converters import UrdfConverterCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

from .contract import POSE, validate_urdf


def robot_cfg(
    *,
    pose=None,
    spawn_height=0.46,
    leg_velocity_limit=20.94,
    leg_saturation_effort=240.0,
    leg_armature=0.032,
    leg_viscous_friction=0.05,
    wheel_armature=0.003,
    wheel_viscous_friction=0.01,
):
    """Build a robot with exact RoboStride RS04 (legs) & RS02 (wheels) 48V datasheet parameters."""
    pose = dict(POSE if pose is None else pose)
    if not math.isfinite(spawn_height) or spawn_height <= 0:
        raise ValueError("Spawn height must be finite and positive")
    if not math.isfinite(leg_velocity_limit) or leg_velocity_limit <= 0:
        raise ValueError("Leg velocity limit must be finite and positive")
    if not math.isfinite(leg_saturation_effort) or leg_saturation_effort < 120.0:
        raise ValueError("Leg saturation effort must be finite and >= 120 Nm")
    if not math.isfinite(leg_armature) or leg_armature < 0.0:
        raise ValueError("Leg armature must be finite and non-negative")
    if not math.isfinite(leg_viscous_friction) or leg_viscous_friction < 0.0:
        raise ValueError("Leg viscous friction must be finite and non-negative")
    if not math.isfinite(wheel_armature) or wheel_armature < 0.0:
        raise ValueError("Wheel armature must be finite and non-negative")
    if not math.isfinite(wheel_viscous_friction) or wheel_viscous_friction < 0.0:
        raise ValueError("Wheel viscous friction must be finite and non-negative")
    asset = validate_urdf(os.environ["NEWPOSE_URDF"], pose=pose)
    cache = str(Path(os.environ["NEWPOSE_USD_CACHE"]).resolve())
    return ArticulationCfg(prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UrdfFileCfg(asset_path=asset["urdf"], usd_dir=cache,
            force_usd_conversion=True, fix_base=False, merge_fixed_joints=True,
            collision_from_visuals=False, collision_type="Convex Hull", self_collision=False,
            joint_drive=UrdfConverterCfg.JointDriveCfg(gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0., damping=0.)),
            activate_contact_sensors=True, articulation_props=[NewtonArticulationCfg(self_collision_enabled=False)]),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,spawn_height),rot=(0.,0.,0.,1.),joint_pos=pose,joint_vel={".*":0.}),
        soft_joint_pos_limit_factor=0.9,
        actuators={"legs": DCMotorCfg(joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
            actuator_effort_limit=120., actuator_velocity_limit=float(leg_velocity_limit),
            joint_effort_limit=120., joint_velocity_limit=float(leg_velocity_limit),
            saturation_effort=float(leg_saturation_effort), armature=float(leg_armature),
            stiffness=90., damping=6.93, friction=0., viscous_friction=float(leg_viscous_friction)),
            "wheels": ImplicitActuatorCfg(joint_names_expr=[".*_foot_joint"],joint_effort_limit=17.,
                joint_velocity_limit=asset["wheel_velocity_limit"],armature=float(wheel_armature),
                stiffness=0.,damping=1.,friction=0.,viscous_friction=float(wheel_viscous_friction))})
