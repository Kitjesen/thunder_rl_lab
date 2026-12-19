"""Manager-based environment configuration for Thunder-BodyHeight-v0 (Thunder V5 + Newton/MJWarp)."""
from __future__ import annotations

from dataclasses import replace
import math
import os

import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as lab_mdp
from isaaclab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from go2_rl_lab.tasks.mixed.mdp import rewards as go2_rewards

from thunder_lab3.assets.contract import POSE, POSE_SPAWN_HEIGHT
from thunder_lab3.assets.robot import robot_cfg
from thunder_lab3.tasks.thunder.config import (
    ACTION_DELAY_MAX_STEPS,
    AIRBORNE_WHEEL_SPIN_MAX_PENALTY,
    AIRBORNE_WHEEL_SPIN_YAW_LEVER_M,
    LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S,
    LEG_ROTOR_ARMATURE_KG_M2,
    LEG_SATURATION_EFFORT_NM,
    LEG_TORQUE_BARRIER_MAX_PENALTY,
    LEG_TORQUE_BARRIER_NM,
    LEG_TORQUE_BARRIER_SCALE_NM,
    LEG_VISCOUS_FRICTION_NMS_RAD,
    OBS_DELAY_MAX_STEPS,
    REGEN_BUS_POWER_SCALE_W,
    REGEN_BUS_POWER_THRESHOLD_W,
    REGEN_JOINT_POWER_SCALE_W,
    REGEN_JOINT_POWER_THRESHOLD_W,
    REGEN_POWER_BARRIER_LINEAR_KNEE,
    REGEN_POWER_BARRIER_MAX_PENALTY,
    STAIR_MISSTEP_AIR_TIME_SCALE_S,
    STAIR_MISSTEP_FRONT_PAIR_PENALTY,
    STAIR_MISSTEP_MAX_AIR_TIME_S,
    STAIR_MISSTEP_MAX_PENALTY,
    STAIR_RISER_IMPACT_MAX_PENALTY,
    STAIR_RISER_IMPACT_SCALE_N,
    STAIR_RISER_IMPACT_THRESHOLD_N,
    STAIR_STALL_MIN_CMD_MPS,
    STAIR_STALL_TARGET_PROGRESS_RATIO,
    STAIR_STANDSTILL_AIR_WHEEL_WEIGHT,
    STAIR_STANDSTILL_GRACE_S,
    STAIR_STANDSTILL_LEG_VEL_WEIGHT,
    STAIR_STANDSTILL_MAX_PENALTY,
    STAIR_STANDSTILL_VEL_SCALE_MPS,
    STAIRS_DOWN_EMERGENCY_PITCH_DEG,
    STAIRS_DOWN_IMPACT_SCALE_N,
    STAIRS_DOWN_IMPACT_THRESHOLD_N,
    STAIRS_DOWN_LEG_VEL_SCALE_RAD_S,
    STAIRS_DOWN_MAX_LEG_VEL_RAD_S,
    STAIRS_DOWN_MAX_VZ_MPS,
    STAIRS_DOWN_SOFT_DESCENT_MAX_PENALTY,
    TERRAIN_BASE_FRICTION,
    THUNDER_WHEEL_RADIUS_M,
    URDF_WHEEL_AXIS_SIGNS,
    WHEEL_ROTOR_ARMATURE_KG_M2,
    WHEEL_SLIP_DEADBAND_MPS,
    WHEEL_VISCOUS_FRICTION_NMS_RAD,
)
from thunder_lab3.tasks.thunder.mdp import terms as thunder_mdp
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, LEG_JOINTS, WHEEL_BODIES
from thunder_lab3.tasks.thunder.mdp.randomization import SustainedExternalPull, configure_randomization
from thunder_lab3.tasks.thunder.scene_cfg import SceneCfg, fresh_actions_cfg
from thunder_lab3.tasks.thunder.terrain import ThunderTerrainImporterCfg

from .commands import (
    BodyHeightCommandCfg,
    BodyHeightVelocityCommandCfg,
    bodyheight_terrain_levels,
)
from .config import (
    BASE_CONTACT_TERM_GRACE_STEPS,
    BASE_CONTACT_TERM_THRESHOLD_N,
    BODYHEIGHT_BASE_MASS_ADD_RANGE_KG,
    BODYHEIGHT_CLIMB_LEG_TORQUE_BARRIER_NM,
    BODYHEIGHT_CLIMB_MIN_FRICTION,
    BODYHEIGHT_CLIMB_STEP_TERRAINS,
    BODYHEIGHT_CLIMB_TERRAINS,
    BODYHEIGHT_COM_Z_RANGE_M,
    BODYHEIGHT_EVAL_TERRAIN_MAP,
    BODYHEIGHT_HYPER_LEG_TORQUE_BARRIER_NM,
    BODYHEIGHT_LEG_TORQUE_BARRIER_NM,
    BODYHEIGHT_LEG_TORQUE_BARRIER_SCALE_NM,
    BODYHEIGHT_MAX_INIT_TERRAIN_LEVEL,
    BODYHEIGHT_REGEN_BUS_SCALE_W,
    BODYHEIGHT_REGEN_BUS_THRESHOLD_W,
    BODYHEIGHT_REGEN_JOINT_SCALE_W,
    BODYHEIGHT_REGEN_JOINT_THRESHOLD_W,
    BODYHEIGHT_REGEN_TRANSIENT_SCALE,
    BODYHEIGHT_RESTITUTION_RANGE,
    BODYHEIGHT_SLOPE_MIN_FRICTION,
    BODYHEIGHT_SLOPE_REGEN_BUS_THRESHOLD_W,
    BODYHEIGHT_SLOPE_REGEN_JOINT_THRESHOLD_W,
    BODYHEIGHT_SLOPE_TERRAINS,
    BODYHEIGHT_STAIRS_DOWN_REGEN_BUS_THRESHOLD_W,
    BODYHEIGHT_STAIRS_DOWN_REGEN_JOINT_THRESHOLD_W,
    BODYHEIGHT_STAIRS_UP_TERRAINS,
    BODYHEIGHT_STAIR_TERRAINS,
    BODYHEIGHT_WHEEL_CMD_LIMIT_RAD_S,
    BODYHEIGHT_WHEEL_FRICTION_RANGE_NM,
    COHERENT_BUS_SAG_PROB,
    COHERENT_BUS_SAG_RANGE,
    DEFAULT_NUM_ENVS,
    DRY_FLOOR_FRICTION_RANGE,
    FLOOR_FRICTION_CLAMP_RANGE,
    MOTOR_ZERO_OFFSET_RANGE_RAD,
    OBS_PACKET_DROP_PROB,
    PHYSICS_SCHEMA,
    PUSH_ANG_RANGE_RAD_S,
    PUSH_VEL_RANGE_MPS,
    SINGLE_MOTOR_DERATE_MAX_JOINTS,
    SINGLE_MOTOR_DERATE_PROB,
    SINGLE_MOTOR_DERATE_RANGE,
    SINGLE_WHEEL_SLICK_PROB,
    SINGLE_WHEEL_SLICK_RANGE,
    SLICK_FLOOR_FRICTION_PROB,
    SLICK_FLOOR_FRICTION_RANGE,
    SPLIT_FLOOR_FRICTION_PROB,
    SPLIT_FLOOR_HIGH_RANGE,
    SPLIT_FLOOR_LOW_RANGE,
    SUSTAINED_PULL_ACCEL_RANGE_MPS2,
    SUSTAINED_PULL_DURATION_RANGE_S,
    SUSTAINED_PULL_START_RATE_HZ,
    TERRAIN_SCHEMA,
    UNDESIRED_CLIMB_THRESHOLD_N,
    UNDESIRED_FLAT_THRESHOLD_N,
    UNDESIRED_UNEVEN_THRESHOLD_N,
)
from .mdp.observations import NoisyBodyHeightFrame, bodyheight_critic_frame
from .mdp.rewards import (
    BodyHeightLegActionSmoothness,
    BodyHeightLowYawAntiVibration,
    BodyHeightPureYawTrotRhythm,
    BodyHeightTouchdownVelocity,
    BodyHeightWheelImpactForce,
    body_height_error_l2,
    body_height_vz_tracking,
    bodyheight_airborne_wheel_spin_l2,
    bodyheight_base_contact_termination,
    bodyheight_excess_tilt_l2,
    bodyheight_flat_orientation_l2,
    bodyheight_flat_wheel_torque_fight_l2,
    bodyheight_foot_track_geometry_l2,
    bodyheight_foot_x_excursion_l2,
    bodyheight_hip_torque_deadband_l2,
    bodyheight_hip_tuck_l1,
    bodyheight_hyper_sprint_stride_bonus,
    bodyheight_joint_acc_l2,
    bodyheight_joint_power,
    bodyheight_leg_action_rate_l2,
    bodyheight_leg_symmetry_l2,
    bodyheight_leg_torque_barrier_l2,
    bodyheight_leg_torques_l2,
    bodyheight_leg_vel_l2,
    bodyheight_low_yaw_wheel_drive_deficit_l2,
    bodyheight_regen_bus_power_barrier_l2,
    bodyheight_same_side_wheel_fight_l2,
    bodyheight_sprint_slope_progress_bonus,
    bodyheight_sprint_slope_stall_l2,
    bodyheight_standstill_drift_l2,
    bodyheight_strafe_progress_bonus,
    bodyheight_strafe_stall_penalty_l2,
    bodyheight_thigh_antiflip_l2,
    bodyheight_track_ang_vel_z_exp,
    bodyheight_undesired_contacts,
    bodyheight_wheel_airborne,
    bodyheight_wheel_power,
    bodyheight_wheel_slip_l2,
    bodyheight_wheel_torques_l2,
    bodyheight_yaw_progress_bonus,
    bodyheight_yaw_stall_penalty_l2,
    height_adaptive_posture_l2,
    reset_bodyheight_ground_tracker,
    track_body_height_exp,
)
from .terrain import bodyheight_terrain_cfg


LEGS = SceneEntityCfg("robot", joint_names=list(LEG_JOINTS), preserve_order=True)
THIGH_CALF = SceneEntityCfg("robot", joint_names=[n for n in LEG_JOINTS if "_hip_" not in n], preserve_order=True)
HIPS = SceneEntityCfg("robot", joint_names=["fr_hip_joint", "fl_hip_joint", "rr_hip_joint", "rl_hip_joint"], preserve_order=True)
ALL_ACTUATED = SceneEntityCfg("robot", joint_names=list(JOINTS), preserve_order=True)
WHEELS = SceneEntityCfg("robot", joint_names=list(JOINTS[12:]), preserve_order=True)
WHEEL_SLIP_ROBOT = SceneEntityCfg(
    "robot", joint_names=list(JOINTS[12:]), body_names=list(WHEEL_BODIES), preserve_order=True
)
WHEEL_CONTACTS = SceneEntityCfg("contact_forces", body_names=list(WHEEL_BODIES), preserve_order=True)
NONWHEEL_CONTACTS = SceneEntityCfg("contact_forces", body_names=[r"^(?!.*_foot_Link).*"])
BASE_CONTACT = SceneEntityCfg("contact_forces", body_names="base_link")


@configclass
class BodyHeightObservationsCfg:
    @configclass
    class Policy(ObservationGroupCfg):
        frame = ObservationTermCfg(
            func=NoisyBodyHeightFrame,
            params={"max_delay_steps": OBS_DELAY_MAX_STEPS, "packet_drop_prob": OBS_PACKET_DROP_PROB},
            history_length=10,
            flatten_history_dim=True,
        )
        enable_corruption = True
        concatenate_terms = True

    @configclass
    class SingleObs(ObservationGroupCfg):
        frame = ObservationTermCfg(
            func=NoisyBodyHeightFrame,
            params={"max_delay_steps": OBS_DELAY_MAX_STEPS, "packet_drop_prob": OBS_PACKET_DROP_PROB},
        )
        enable_corruption = True
        concatenate_terms = True

    @configclass
    class Critic(ObservationGroupCfg):
        frame = ObservationTermCfg(func=bodyheight_critic_frame)
        enable_corruption = False
        concatenate_terms = True

    policy = Policy()
    single_obs = SingleObs()
    critic = Critic()


@configclass
class BodyHeightCommandsCfg:
    # body_height precedes base_velocity so velocity commands can read live height caps cleanly.
    body_height = BodyHeightCommandCfg(debug_vis=False)
    base_velocity = BodyHeightVelocityCommandCfg(debug_vis=False)


@configclass
class BodyHeightEventsCfg:
    reset_scene = EventTermCfg(func=lab_mdp.reset_scene_to_default, mode="reset")
    reset_root = EventTermCfg(
        func=thunder_mdp.reset_stair_aligned,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (0.0, 0.03),
                "roll": (-0.08, 0.08),
                "pitch": (-0.08, 0.08),
                "yaw": (-3.14159, 3.14159),
            },
            "velocity_range": {key: (0.0, 0.0) for key in ("x", "y", "z", "roll", "pitch", "yaw")},
            "oblique_prob": 0.25,
            "oblique_max_rad": math.radians(15.0),
        },
    )
    reset_height_tracker = EventTermCfg(func=reset_bodyheight_ground_tracker, mode="reset")


@configclass
class BodyHeightRewardsCfg:
    # Survival & anti-crash baseline (guarantees staying upright strictly beats early crash on warmstart)
    is_alive = RewardTermCfg(func=lab_mdp.is_alive, weight=1.0)
    is_terminated = RewardTermCfg(func=lab_mdp.is_terminated, weight=-200.0)

    # Primary objectives: wide-range body-height tracking (0.08-0.52 m) + showcase omni velocity tracking
    track_body_height_exp = RewardTermCfg(
        func=track_body_height_exp,
        weight=4.8,
        params={"command_name": "body_height"},
    )
    body_height_error_l2 = RewardTermCfg(
        func=body_height_error_l2,
        weight=-2.25,
        params={"command_name": "body_height"},
    )
    body_height_vz_tracking = RewardTermCfg(
        func=body_height_vz_tracking,
        weight=-0.8,
        params={"command_name": "body_height"},
    )
    track_lin_vel_xy_exp = RewardTermCfg(
        func=thunder_mdp.track_lin_vel_xy_dual_exp,
        weight=4.8,
        params={
            "command_name": "base_velocity",
            "std": 0.35,
            "wide_std": 2.60,
            "wide_weight": 0.38,
            "wide_min_cmd": 0.30,
        },
    )
    sprint_slope_progress_bonus = RewardTermCfg(
        func=bodyheight_sprint_slope_progress_bonus,
        weight=2.2,
        params={"command_name": "base_velocity", "height_command_name": "body_height"},
    )
    sprint_slope_stall_l2 = RewardTermCfg(
        func=bodyheight_sprint_slope_stall_l2,
        weight=-3.2,
        params={"command_name": "base_velocity", "height_command_name": "body_height"},
    )
    hyper_sprint_stride_bonus = None
    track_ang_vel_z_exp = RewardTermCfg(
        func=bodyheight_track_ang_vel_z_exp,
        weight=3.0,
        params={
            "vel_command_name": "base_velocity",
            "height_command_name": "body_height",
            "std": 0.35,
            "wide_std": 1.50,
            "wide_weight": 0.30,
            "wide_min_cmd": 0.15,
        },
    )
    yaw_progress_bonus = RewardTermCfg(
        func=bodyheight_yaw_progress_bonus,
        weight=2.6,
        params={"command_name": "base_velocity", "height_command_name": "body_height"},
    )
    yaw_stall_l2 = RewardTermCfg(
        func=bodyheight_yaw_stall_penalty_l2,
        weight=-1.8,
        params={"command_name": "base_velocity", "height_command_name": "body_height"},
    )
    strafe_progress_bonus = RewardTermCfg(
        func=bodyheight_strafe_progress_bonus,
        weight=3.6,
        params={"command_name": "base_velocity", "height_command_name": "body_height"},
    )
    strafe_stall_l2 = RewardTermCfg(
        func=bodyheight_strafe_stall_penalty_l2,
        weight=-2.8,
        params={"command_name": "base_velocity", "height_command_name": "body_height"},
    )
    pure_yaw_trot_rhythm = RewardTermCfg(
        func=BodyHeightPureYawTrotRhythm,
        weight=2.0,
        params={
            "asset_cfg": WHEEL_SLIP_ROBOT,
            "sensor_cfg": WHEEL_CONTACTS,
            "vel_command_name": "base_velocity",
            "height_command_name": "body_height",
        },
    )
    low_yaw_anti_vibration_l2 = RewardTermCfg(
        func=BodyHeightLowYawAntiVibration,
        weight=-0.85,
        params={
            "asset_cfg": LEGS,
            "vel_command_name": "base_velocity",
            "height_command_name": "body_height",
        },
    )
    low_yaw_wheel_drive_deficit_l2 = RewardTermCfg(
        func=bodyheight_low_yaw_wheel_drive_deficit_l2,
        weight=-6.5,
        params={
            "asset_cfg": WHEELS,
            "sensor_cfg": WHEEL_CONTACTS,
            "vel_command_name": "base_velocity",
            "height_command_name": "body_height",
            "ref_action": 3.2,
            "carve_ref_action": 2.4,
        },
    )

    # Chassis levelness & angular damping (v0.4.2 0.5-deg deadbanded L1+L2 kills 3-5 deg static/dynamic pitch drift)
    flat_orientation_l2 = RewardTermCfg(func=bodyheight_flat_orientation_l2, weight=-6.0)
    excess_tilt_l2 = RewardTermCfg(
        func=bodyheight_excess_tilt_l2,
        weight=-8.0,
        params={"max_pitch_deg": 24.0, "max_roll_deg": 10.0, "slope_max_pitch_deg": 40.0},
    )
    ang_vel_xy_l2 = RewardTermCfg(func=lab_mdp.ang_vel_xy_l2, weight=-0.10)
    braking_pitch_roll_rate_l2 = RewardTermCfg(
        func=thunder_mdp.braking_pitch_roll_rate_l2,
        weight=-0.28,
        params={"command_name": "base_velocity", "transient_boost": 2.0},
    )

    # Height-adaptive Style A Flat 4-Leg Supercar FK posture, two-sided anti-kick, foot-X pocket, hip camber & strong F/R+diag symmetry (v0.4.2)
    height_adaptive_posture_l2 = RewardTermCfg(
        func=height_adaptive_posture_l2,
        weight=-8.0,
        params={"height_command_name": "body_height", "vel_command_name": "base_velocity"},
    )
    thigh_antiflip_l2 = RewardTermCfg(
        func=bodyheight_thigh_antiflip_l2,
        weight=-6.0,
        params={"height_command_name": "body_height", "vel_command_name": "base_velocity"},
    )
    foot_x_excursion_l2 = RewardTermCfg(
        func=bodyheight_foot_x_excursion_l2,
        weight=-1.1,
        params={
            "asset_cfg": WHEEL_SLIP_ROBOT,
            "height_command_name": "body_height",
            "vel_command_name": "base_velocity",
        },
    )
    foot_track_geometry_l2 = RewardTermCfg(
        func=bodyheight_foot_track_geometry_l2,
        weight=-0.85,
        params={
            "asset_cfg": WHEEL_SLIP_ROBOT,
            "height_command_name": "body_height",
            "vel_command_name": "base_velocity",
        },
    )
    hip_tuck_l1 = RewardTermCfg(
        func=bodyheight_hip_tuck_l1,
        weight=-2.2,
        params={"vel_command_name": "base_velocity", "height_command_name": "body_height"},
    )
    leg_symmetry_l2 = RewardTermCfg(
        func=bodyheight_leg_symmetry_l2,
        weight=-4.8,
        params={"vel_command_name": "base_velocity", "height_command_name": "body_height"},
    )

    # Ground contact, standstill/spot-yaw planar anchor, airborne wheel spin brake, anti-slip & non-wheel clearance
    standstill_drift_l2 = RewardTermCfg(
        func=bodyheight_standstill_drift_l2,
        weight=-1.8,
        params={"vel_command_name": "base_velocity", "height_command_name": "body_height"},
    )
    wheel_airborne = RewardTermCfg(
        func=bodyheight_wheel_airborne,
        weight=-1.3,
        params={
            "sensor_cfg": WHEEL_CONTACTS,
            "asset_cfg": WHEEL_SLIP_ROBOT,
            "vel_command_name": "base_velocity",
            "height_command_name": "body_height",
        },
    )
    airborne_wheel_spin_l2 = RewardTermCfg(
        func=bodyheight_airborne_wheel_spin_l2,
        weight=-1.10,
        params={
            "asset_cfg": WHEELS,
            "sensor_cfg": WHEEL_CONTACTS,
            "command_name": "base_velocity",
            "height_command_name": "body_height",
            "wheel_radius": THUNDER_WHEEL_RADIUS_M,
            "margin_mps": 0.15,
            "yaw_lever_m": AIRBORNE_WHEEL_SPIN_YAW_LEVER_M,
            "force_threshold": 10.0,
            "max_penalty": 28.0,
            "low_yaw_scale": 0.10,
        },
    )
    undesired_contacts = RewardTermCfg(
        func=bodyheight_undesired_contacts,
        weight=-2.5,
        params={
            "sensor_cfg": NONWHEEL_CONTACTS,
            "flat_threshold": UNDESIRED_FLAT_THRESHOLD_N,
            "uneven_threshold": UNDESIRED_UNEVEN_THRESHOLD_N,
            "climb_threshold": UNDESIRED_CLIMB_THRESHOLD_N,
        },
    )
    contact_forces = RewardTermCfg(
        func=BodyHeightWheelImpactForce,
        weight=-1.45,
        params={
            "threshold_n": 245.0,
            "touchdown_threshold_n": 185.0,
            "strafe_touchdown_threshold_n": 265.0,
            "strafe_scale": 0.45,
            "scale_n": 85.0,
            "sensor_cfg": WHEEL_CONTACTS,
            "vel_command_name": "base_velocity",
            "height_command_name": "body_height",
        },
    )
    touchdown_velocity_l2 = RewardTermCfg(
        func=BodyHeightTouchdownVelocity,
        weight=-3.60,
        params={
            "velocity_threshold": 0.05,
            "strafe_scale": 0.42,
            "sensor_cfg": WHEEL_CONTACTS,
            "asset_cfg": SceneEntityCfg("robot", body_names=list(WHEEL_BODIES), preserve_order=True),
            "vel_command_name": "base_velocity",
            "height_command_name": "body_height",
            "stairs_down_scale": 1.0,
            "max_penalty": 18.0,
        },
    )
    wheel_slip_l2 = RewardTermCfg(
        func=bodyheight_wheel_slip_l2,
        weight=-0.55,
        params={
            "asset_cfg": WHEEL_SLIP_ROBOT,
            "sensor_cfg": WHEEL_CONTACTS,
            "command_name": "base_velocity",
            "height_command_name": "body_height",
            "wheel_radius": THUNDER_WHEEL_RADIUS_M,
            "axis_signs": URDF_WHEEL_AXIS_SIGNS,
            "deadband": 0.20,
            "force_threshold": 10.0,
        },
    )
    flat_wheel_torque_fight_l2 = RewardTermCfg(
        func=bodyheight_flat_wheel_torque_fight_l2,
        weight=-0.035,
        params={
            "asset_cfg": WHEELS,
            "command_name": "base_velocity",
            "height_command_name": "body_height",
            "axis_signs": URDF_WHEEL_AXIS_SIGNS,
            "lateral_std": 0.35,
            "yaw_std": 0.12,
        },
    )
    same_side_wheel_fight_l2 = RewardTermCfg(
        func=bodyheight_same_side_wheel_fight_l2,
        weight=-0.055,
        params={
            "asset_cfg": WHEELS,
            "sensor_cfg": WHEEL_CONTACTS,
            "vel_command_name": "base_velocity",
            "height_command_name": "body_height",
            "axis_signs": URDF_WHEEL_AXIS_SIGNS,
            "force_threshold": 10.0,
        },
    )

    # Hardware-safe ultra-low power, unified RS04/RS02 I^2*R copper heat, torque & transient regen discipline (v0.5.3)
    # Unified real-Watt copper loss covers ALL 12 LEGS (hips + thighs + calves) so hips get identical per-Watt discipline.
    joint_pos_limits = RewardTermCfg(func=lab_mdp.joint_pos_limits, weight=-5.0, params={"asset_cfg": LEGS})
    leg_torques_l2 = RewardTermCfg(
        func=bodyheight_leg_torques_l2,
        weight=-7.5e-4,
        params={
            "asset_cfg": LEGS,
            "command_name": "base_velocity",
            "height_command_name": "body_height",
            "flat_straight_scale": 3.8,
            "sprint_straight_scale": 1.2,
            "turn_yaw_scale": 0.55,
            "slope_scale": 0.15,
            "climb_scale": 0.20,
            "uneven_scale": 0.60,
            "lateral_std": 0.35,
            "hyper_scale": 0.15,
        },
    )
    hip_torques_base_l2 = None
    hip_torque_deadband_l2 = RewardTermCfg(
        func=bodyheight_hip_torque_deadband_l2,
        weight=-3.6e-3,
        params={
            "asset_cfg": HIPS,
            "sensor_cfg": WHEEL_CONTACTS,
            "height_command_name": "body_height",
            "vel_command_name": "base_velocity",
        },
    )
    leg_torque_barrier_l2 = RewardTermCfg(
        func=bodyheight_leg_torque_barrier_l2,
        weight=-0.85,
        params={
            "asset_cfg": LEGS,
            "torque_threshold_nm": BODYHEIGHT_LEG_TORQUE_BARRIER_NM,
            "climb_torque_threshold_nm": BODYHEIGHT_CLIMB_LEG_TORQUE_BARRIER_NM,
            "hyper_torque_threshold_nm": BODYHEIGHT_HYPER_LEG_TORQUE_BARRIER_NM,
            "scale_nm": BODYHEIGHT_LEG_TORQUE_BARRIER_SCALE_NM,
            "max_penalty": LEG_TORQUE_BARRIER_MAX_PENALTY,
        },
    )
    wheel_torques_l2 = RewardTermCfg(
        func=bodyheight_wheel_torques_l2,
        weight=-6.0e-4,
        params={
            "asset_cfg": WHEELS,
            "vel_command_name": "base_velocity",
            "height_command_name": "body_height",
            "low_yaw_scale": 0.22,
        },
    )
    leg_joint_vel_l2 = RewardTermCfg(
        func=bodyheight_leg_vel_l2,
        weight=-0.024,
        params={
            "asset_cfg": LEGS,
            "height_command_name": "body_height",
            "vel_command_name": "base_velocity",
        },
    )
    joint_acc_l2 = RewardTermCfg(
        func=bodyheight_joint_acc_l2,
        weight=-8.0e-6,
        params={"asset_cfg": LEGS, "climb_scale": 0.20, "max_penalty": 2.0e5},
    )
    joint_power = RewardTermCfg(
        func=bodyheight_joint_power,
        weight=-8.0e-5,
        params={
            "asset_cfg": LEGS,
            "vel_command_name": "base_velocity",
            "height_command_name": "body_height",
            "neg_power_scale": 2.0,
            "slope_scale": 0.20,
            "climb_scale": 0.18,
            "hyper_scale": 0.15,
        },
    )
    wheel_power = RewardTermCfg(
        func=bodyheight_wheel_power,
        weight=-5.5e-5,
        params={
            "asset_cfg": WHEELS,
            "vel_command_name": "base_velocity",
            "height_command_name": "body_height",
            "neg_power_scale": 1.8,
            "low_yaw_scale": 0.35,
        },
    )
    regen_bus_power_barrier_l2 = RewardTermCfg(
        func=bodyheight_regen_bus_power_barrier_l2,
        weight=-2.40,
        params={
            "asset_cfg": ALL_ACTUATED,
            "vel_command_name": "base_velocity",
            "carve_scale": 0.15,
            "total_threshold_w": BODYHEIGHT_REGEN_BUS_THRESHOLD_W,
            "total_scale_w": BODYHEIGHT_REGEN_BUS_SCALE_W,
            "joint_threshold_w": BODYHEIGHT_REGEN_JOINT_THRESHOLD_W,
            "joint_scale_w": BODYHEIGHT_REGEN_JOINT_SCALE_W,
            "stairs_down_total_threshold_w": BODYHEIGHT_STAIRS_DOWN_REGEN_BUS_THRESHOLD_W,
            "stairs_down_joint_threshold_w": BODYHEIGHT_STAIRS_DOWN_REGEN_JOINT_THRESHOLD_W,
            "slope_total_threshold_w": BODYHEIGHT_SLOPE_REGEN_BUS_THRESHOLD_W,
            "slope_joint_threshold_w": BODYHEIGHT_SLOPE_REGEN_JOINT_THRESHOLD_W,
            "linear_knee": REGEN_POWER_BARRIER_LINEAR_KNEE,
            "max_penalty": REGEN_POWER_BARRIER_MAX_PENALTY,
            "stairs_down_transient_scale": BODYHEIGHT_REGEN_TRANSIENT_SCALE,
        },
    )
    action_rate_l2 = RewardTermCfg(
        func=bodyheight_leg_action_rate_l2,
        weight=-0.060,
        params={"max_penalty": 20.0},
    )
    action_smoothness_l2 = RewardTermCfg(
        func=BodyHeightLegActionSmoothness,
        weight=-0.080,
        params={"max_penalty": 50.0},
    )
    wheel_action_rate_l2 = RewardTermCfg(func=thunder_mdp.wheel_action_rate_l2, weight=-0.020)

    # All-terrain stairs/curbs/boxes climbing rewards (v0.4.6; strictly 0.0 on flat & original 8 mild terrains!)
    obstacle_trot_cadence = RewardTermCfg(
        func=thunder_mdp.obstacle_trot_cadence,
        weight=0.65,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": WHEEL_CONTACTS,
            "force_threshold": 10.0,
            "obstacle_terrains": BODYHEIGHT_CLIMB_STEP_TERRAINS,
        },
    )
    obstacle_stride_clearance = RewardTermCfg(
        func=thunder_mdp.obstacle_stride_clearance,
        weight=0.90,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": WHEEL_CONTACTS,
            "min_air_time": 0.10,
            "max_air_time": 0.30,
            "obstacle_terrains": BODYHEIGHT_CLIMB_STEP_TERRAINS,
        },
    )
    stair_stall_penalty_l2 = RewardTermCfg(
        func=thunder_mdp.stair_stall_penalty_l2,
        weight=-3.0,
        params={
            "command_name": "base_velocity",
            "min_cmd_mps": STAIR_STALL_MIN_CMD_MPS,
            "target_progress_ratio": STAIR_STALL_TARGET_PROGRESS_RATIO,
            "stair_terrains": BODYHEIGHT_CLIMB_TERRAINS,
        },
    )
    stairs_down_soft_descent = RewardTermCfg(
        func=thunder_mdp.stairs_down_soft_descent,
        weight=-2.6,
        params={
            "sensor_cfg": WHEEL_CONTACTS,
            "force_threshold": 10.0,
            "impact_threshold_n": STAIRS_DOWN_IMPACT_THRESHOLD_N,
            "impact_scale_n": STAIRS_DOWN_IMPACT_SCALE_N,
            "max_vz_mps": STAIRS_DOWN_MAX_VZ_MPS,
            "max_penalty": STAIRS_DOWN_SOFT_DESCENT_MAX_PENALTY,
            "asset_cfg": THIGH_CALF,
            "max_leg_vel_rad_s": STAIRS_DOWN_MAX_LEG_VEL_RAD_S,
            "leg_vel_scale_rad_s": STAIRS_DOWN_LEG_VEL_SCALE_RAD_S,
            "emergency_pitch_deg": STAIRS_DOWN_EMERGENCY_PITCH_DEG,
        },
    )
    stair_misstep_guard_l2 = RewardTermCfg(
        func=thunder_mdp.stair_misstep_guard_l2,
        weight=-1.2,
        params={
            "sensor_cfg": WHEEL_CONTACTS,
            "command_name": "base_velocity",
            "force_threshold": 10.0,
            "max_air_time_s": STAIR_MISSTEP_MAX_AIR_TIME_S,
            "air_time_scale_s": STAIR_MISSTEP_AIR_TIME_SCALE_S,
            "front_pair_penalty": STAIR_MISSTEP_FRONT_PAIR_PENALTY,
            "max_penalty": STAIR_MISSTEP_MAX_PENALTY,
        },
    )
    stair_riser_impact_l2 = RewardTermCfg(
        func=thunder_mdp.stair_riser_impact_l2,
        weight=-1.0,
        params={
            "sensor_cfg": WHEEL_CONTACTS,
            "threshold_n": STAIR_RISER_IMPACT_THRESHOLD_N,
            "scale_n": STAIR_RISER_IMPACT_SCALE_N,
            "max_penalty": STAIR_RISER_IMPACT_MAX_PENALTY,
            "terrains": BODYHEIGHT_STAIRS_UP_TERRAINS + ("single_curb_step",),
            "command_name": "base_velocity",
        },
    )
    stair_standstill_hold_l2 = RewardTermCfg(
        func=thunder_mdp.stair_standstill_hold_l2,
        weight=-1.5,
        params={
            "asset_cfg": LEGS,
            "sensor_cfg": WHEEL_CONTACTS,
            "command_name": "base_velocity",
            "force_threshold": 10.0,
            "vel_scale_mps": STAIR_STANDSTILL_VEL_SCALE_MPS,
            "air_wheel_weight": STAIR_STANDSTILL_AIR_WHEEL_WEIGHT,
            "leg_vel_weight": STAIR_STANDSTILL_LEG_VEL_WEIGHT,
            "transient_grace_s": STAIR_STANDSTILL_GRACE_S,
            "max_penalty": STAIR_STANDSTILL_MAX_PENALTY,
            "stair_terrains": BODYHEIGHT_STAIR_TERRAINS,
        },
    )


@configclass
class BodyHeightTerminationsCfg:
    time_out = TerminationTermCfg(func=lab_mdp.time_out, time_out=True)
    terrain_out_of_bounds = TerminationTermCfg(func=thunder_mdp.terrain_out_of_bounds, time_out=True)
    corridor_tile_exit = TerminationTermCfg(func=thunder_mdp.corridor_tile_exit, time_out=True)
    body_inverted = TerminationTermCfg(func=thunder_mdp.body_inverted)
    base_contact = TerminationTermCfg(
        func=bodyheight_base_contact_termination,
        params={
            "sensor_cfg": BASE_CONTACT,
            "threshold_n": BASE_CONTACT_TERM_THRESHOLD_N,
            "grace_steps": BASE_CONTACT_TERM_GRACE_STEPS,
        },
    )


@configclass
class BodyHeightCurriculumCfg:
    terrain_levels = CurriculumTermCfg(func=bodyheight_terrain_levels)


@configclass
class ThunderBodyHeightEnvCfg(ManagerBasedRLEnvCfg):
    """From-scratch Thunder V5 moving body-height control environment (Isaac Lab 3.0 + Newton/MJWarp)."""

    scene = SceneCfg(num_envs=DEFAULT_NUM_ENVS, env_spacing=2.5, lazy_sensor_update=False)
    observations = BodyHeightObservationsCfg()
    actions = None
    commands = BodyHeightCommandsCfg()
    events = BodyHeightEventsCfg()
    rewards = BodyHeightRewardsCfg()
    terminations = BodyHeightTerminationsCfg()
    curriculum = BodyHeightCurriculumCfg()

    newpose_history_layout: str = "frame_major_current_last"
    newpose_timeout_bootstrap: str = "terminal_observation"
    compute_final_obs: bool = True
    newpose_terrain_schema: str = TERRAIN_SCHEMA
    newpose_physics_schema: str = PHYSICS_SCHEMA

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 35.0
        self.scene.robot = robot_cfg(
            pose=POSE,
            spawn_height=POSE_SPAWN_HEIGHT,
            leg_velocity_limit=LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S,
            leg_saturation_effort=LEG_SATURATION_EFFORT_NM,
            leg_armature=LEG_ROTOR_ARMATURE_KG_M2,
            leg_viscous_friction=LEG_VISCOUS_FRICTION_NMS_RAD,
            wheel_armature=WHEEL_ROTOR_ARMATURE_KG_M2,
            wheel_viscous_friction=WHEEL_VISCOUS_FRICTION_NMS_RAD,
        )
        # Unlock full RS02 MIT +-44.0 rad/s velocity command cap (matching Brainstem mod.rs:625)
        # while DelayedJointVelocityAction still enforces exact 48V RS02 back-EMF (42.93 rad/s no-load).
        self.scene.robot.actuators["wheels"].joint_velocity_limit = float(BODYHEIGHT_WHEEL_CMD_LIMIT_RAD_S)
        terrain_mat = sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="average",
            static_friction=TERRAIN_BASE_FRICTION,
            dynamic_friction=TERRAIN_BASE_FRICTION,
            restitution=0.0,
        )
        self.scene.terrain = ThunderTerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=bodyheight_terrain_cfg(),
            max_init_terrain_level=BODYHEIGHT_MAX_INIT_TERRAIN_LEVEL,
            collision_group=-1,
            visual_material=None,
            physics_material=terrain_mat,
        )
        self.scene.height_scanner.mesh_prim_paths = ["/World/ground/terrain/mesh"]
        self.scene.contact_forces.track_air_time = True
        self.scene.contact_forces.update_period = 0.005
        self.scene.contact_forces.history_length = self.decimation
        self.sim = sim_utils.SimulationCfg(
            dt=0.005,
            render_interval=self.decimation,
            use_newton_actuators=False,
            physics_material=terrain_mat,
            physics=NewtonCfg(
                solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False, integrator="implicitfast", nconmax=128),
                num_substeps=1,
                collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
                default_shape_cfg=NewtonShapeCfg(margin=0.01),
            ),
        )
        self.actions = fresh_actions_cfg(max_delay_steps=ACTION_DELAY_MAX_STEPS)
        w_lim = float(BODYHEIGHT_WHEEL_CMD_LIMIT_RAD_S)
        self.actions.joint_vel.clip = {name: (-w_lim, w_lim) for name in JOINTS[12:]}
        configure_randomization(self)
        # v0.5.1 terrain-aware reset-mode wet/peel/split-mu friction DR + damped rubber restitution + balanced impratio=2
        self.sim.physics.solver_cfg.impratio = 2
        self.events.randomize_rigid_body_material.mode = "reset"
        self.events.randomize_rigid_body_material.params.update(
            {
                "low_friction_prob": SLICK_FLOOR_FRICTION_PROB,
                "low_friction_range": SLICK_FLOOR_FRICTION_RANGE,
                "high_friction_range": DRY_FLOOR_FRICTION_RANGE,
                "split_friction_prob": SPLIT_FLOOR_FRICTION_PROB,
                "split_low_range": SPLIT_FLOOR_LOW_RANGE,
                "split_high_range": SPLIT_FLOOR_HIGH_RANGE,
                "single_wheel_slick_prob": SINGLE_WHEEL_SLICK_PROB,
                "single_wheel_slick_range": SINGLE_WHEEL_SLICK_RANGE,
                "restitution_range": BODYHEIGHT_RESTITUTION_RANGE,
                "clamp_range": FLOOR_FRICTION_CLAMP_RANGE,
                "slope_terrain_names": BODYHEIGHT_SLOPE_TERRAINS,
                "slope_min_friction": BODYHEIGHT_SLOPE_MIN_FRICTION,
                "climb_terrain_names": BODYHEIGHT_CLIMB_TERRAINS,
                "climb_min_friction": BODYHEIGHT_CLIMB_MIN_FRICTION,
            }
        )
        self.events.randomize_motor_zero_offset.params["offset_range"] = MOTOR_ZERO_OFFSET_RANGE_RAD
        # v0.3.8 payload (0-20 kg), high-CoM backpack/gimbal shift (+12 cm Z), gravel drag (0-2.8 Nm), 42V sag & thermal foldback
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = BODYHEIGHT_BASE_MASS_ADD_RANGE_KG
        self.events.randomize_wheel_joint_friction.params["friction_distribution_params"] = BODYHEIGHT_WHEEL_FRICTION_RANGE_NM
        if getattr(self.sim.physics.solver_cfg, "body_com_buckets", None) is not None:
            self.sim.physics.solver_cfg.body_com_buckets = replace(
                self.sim.physics.solver_cfg.body_com_buckets,
                z_offset_range=BODYHEIGHT_COM_Z_RANGE_M,
                num_buckets=24,
            )
        self.events.randomize_sustained_pull = EventTermCfg(
            func=SustainedExternalPull,
            mode="interval",
            interval_range_s=(0.02, 0.02),
            is_global_time=True,
            resample_interval_on_reset=False,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "start_rate_hz": SUSTAINED_PULL_START_RATE_HZ,
                "duration_range_s": SUSTAINED_PULL_DURATION_RANGE_S,
                "accel_range_mps2": SUSTAINED_PULL_ACCEL_RANGE_MPS2,
                "yaw_accel_max_rad_s2": 0.30,
                "min_episode_steps": 40,
            },
        )
        self.events.randomize_leg_motor_strength.params.update(
            {
                "coherent_bus_sag_prob": COHERENT_BUS_SAG_PROB,
                "coherent_bus_sag_range": COHERENT_BUS_SAG_RANGE,
                "single_motor_derate_prob": SINGLE_MOTOR_DERATE_PROB,
                "single_motor_derate_range": SINGLE_MOTOR_DERATE_RANGE,
                "single_motor_derate_max_joints": SINGLE_MOTOR_DERATE_MAX_JOINTS,
            }
        )
        # Run wheel strength on reset too so legs & wheels share the exact same per-env 42V bus-sag factor
        self.events.randomize_wheel_motor_strength.mode = "reset"
        self.events.randomize_wheel_motor_strength.params.update(
            {
                "coherent_bus_sag_prob": COHERENT_BUS_SAG_PROB,
                "coherent_bus_sag_range": COHERENT_BUS_SAG_RANGE,
                "single_motor_derate_prob": 0.12,
                "single_motor_derate_range": (0.55, 0.75),
                "single_motor_derate_max_joints": 1,
            }
        )
        # Keep randomize_stair_shove active for the 9 climb columns (stairs/curbs/boxes) + strong flat/slick push bounds.
        self.events.randomize_push_robot.params["velocity_range"] = {
            "x": (-PUSH_VEL_RANGE_MPS, PUSH_VEL_RANGE_MPS),
            "y": (-PUSH_VEL_RANGE_MPS, PUSH_VEL_RANGE_MPS),
            "roll": (-PUSH_ANG_RANGE_RAD_S, PUSH_ANG_RANGE_RAD_S),
            "pitch": (-PUSH_ANG_RANGE_RAD_S, PUSH_ANG_RANGE_RAD_S),
            "yaw": (-PUSH_ANG_RANGE_RAD_S, PUSH_ANG_RANGE_RAD_S),
        }


@configclass
class ThunderBodyHeightPlayEnvCfg(ThunderBodyHeightEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.curriculum = None
        self.events.play_camera_reset = EventTermCfg(func=thunder_mdp.follow_play_camera, mode="reset")
        self.events.play_camera_interval = EventTermCfg(
            func=thunder_mdp.follow_play_camera,
            mode="interval",
            interval_range_s=(0.02, 0.02),
            is_global_time=True,
            resample_interval_on_reset=False,
        )
        self.observations.policy.enable_corruption = False
        self.observations.single_obs.enable_corruption = False
        self.observations.policy.frame.params = {"max_delay_steps": 0, "packet_drop_prob": 0.0}
        self.observations.single_obs.frame.params = {"max_delay_steps": 0, "packet_drop_prob": 0.0}
        self.actions.joint_pos.max_delay_steps = 0
        self.actions.joint_vel.max_delay_steps = 0
        for name in list(vars(self.events)):
            if name.startswith("randomize_"):
                setattr(self.events, name, None)
        self.sim.physics.solver_cfg.body_com_buckets = None

        play_mode = os.environ.get("THUNDER_BODYHEIGHT_PLAY_MODE")
        if play_mode:
            self.commands.body_height.play_mode = play_mode
            self.commands.base_velocity.play_mode = play_mode
        self.commands.body_height.fixed_curriculum_iteration = 10000.0
        self.commands.base_velocity.fixed_curriculum_iteration = 10000.0

        choice = os.environ.get("NEWPOSE_EVAL_TERRAIN", "mixed")
        if choice != "mixed":
            if choice not in BODYHEIGHT_EVAL_TERRAIN_MAP:
                raise ValueError(f"Unknown bodyheight NEWPOSE_EVAL_TERRAIN: {choice!r}")
            key = BODYHEIGHT_EVAL_TERRAIN_MAP[choice]
            selected = self.scene.terrain.terrain_generator.sub_terrains[key]
            selected.proportion = 1.0
            self.scene.terrain.terrain_generator.sub_terrains = {key: selected}
        level = os.environ.get("NEWPOSE_EVAL_LEVEL")
        if level is not None:
            level_i = int(level)
            if not 0 <= level_i <= 9:
                raise ValueError("NEWPOSE_EVAL_LEVEL must be 0..9")
            self.scene.terrain.fixed_level = level_i
        eval_mu = os.environ.get("NEWPOSE_EVAL_FRICTION")
        if eval_mu is not None and getattr(self.sim.physics.solver_cfg, "terrain_friction_floor", None) is not None:
            mu_val = float(eval_mu)
            if not math.isfinite(mu_val) or mu_val <= 0.0:
                raise ValueError("NEWPOSE_EVAL_FRICTION must be finite and positive")
            self.sim.physics.solver_cfg.terrain_friction_floor.default_robot_mu = mu_val
