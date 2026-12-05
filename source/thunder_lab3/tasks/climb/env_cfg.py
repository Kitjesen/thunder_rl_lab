"""Pure-blind high-platform climbing task (10 cm -> 140 cm) on 49.15 kg Thunder V5."""
from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from go2_rl_lab.tasks.mixed.mdp import rewards as go2_rewards
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as lab_mdp
from isaaclab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg

from thunder_lab3.assets.contract import POSE, POSE_SPAWN_HEIGHT
from thunder_lab3.assets.robot import robot_cfg
from thunder_lab3.tasks.climb.commands_cfg import ClimbCommandsCfg
from thunder_lab3.tasks.climb.config import (
    CLIMB_ACTION_RATE_WEIGHT,
    CLIMB_ACTION_SMOOTHNESS_WEIGHT,
    CLIMB_ACTIVE_ZONE_REBOUND_SCALE,
    CLIMB_AIRBORNE_BACK_DEADBAND_MPS,
    CLIMB_AIRBORNE_BACK_SCALE,
    CLIMB_AIRBORNE_DOWN_DEADBAND_MPS,
    CLIMB_AIRBORNE_DOWN_SCALE,
    CLIMB_AIRBORNE_LEG_VEL_DEADBAND_RAD_S,
    CLIMB_AIRBORNE_LEG_VEL_SCALE,
    CLIMB_AIRBORNE_MISBEHAVIOR_WEIGHT,
    CLIMB_ANG_VEL_XY_WEIGHT,
    CLIMB_BAD_ORIENTATION_LIMIT_RAD,
    CLIMB_BASE_ASCENT_CONTACT_SCALE,
    CLIMB_BASE_ASCENT_CONTACT_THRESHOLD_N,
    CLIMB_BASE_FORCE_EXCESS_ASCENT_MAX_N,
    CLIMB_BASE_FORCE_EXCESS_ASCENT_SCALE,
    CLIMB_BASE_FORCE_EXCESS_ASCENT_THRESHOLD_N,
    CLIMB_BASE_FORCE_EXCESS_LOW_MAX_N,
    CLIMB_BASE_FORCE_EXCESS_THRESHOLD_N,
    CLIMB_BASE_FORCE_EXCESS_WEIGHT,
    CLIMB_BASE_UNDESIRED_CONTACT_THRESHOLD_N,
    CLIMB_BASE_UNDESIRED_CONTACT_WEIGHT,
    CLIMB_BODY_ROLL_WEIGHT,
    CLIMB_CONTACT_PHASE_DZ_M,
    CLIMB_DESCENT_VZ_SCALE,
    CLIMB_EFFORT_LIMIT_SCALE_RANGE,
    CLIMB_EPISODE_LENGTH_S,
    CLIMB_EVAL_TERRAIN_MAP,
    CLIMB_FLAT_OR_SUMMIT_HEIGHT_WEIGHT,
    CLIMB_FLAT_OR_SUMMIT_LIN_VEL_Z_WEIGHT,
    CLIMB_FLAT_OR_SUMMIT_ORIENT_WEIGHT,
    CLIMB_FLAT_OR_SUMMIT_SYMMETRY_LAT_STD,
    CLIMB_FLAT_OR_SUMMIT_SYMMETRY_WEIGHT,
    CLIMB_FLAT_OR_SUMMIT_WHEEL_AIR_WEIGHT,
    CLIMB_FLAT_SUMMIT_LEG_VEL_SCALE,
    CLIMB_FLAT_SUMMIT_POSTURE_SCALE,
    CLIMB_FRICTION_RANGE,
    CLIMB_FRICTION_SHAPE_JITTER_RANGE,
    CLIMB_FRONT_FWD_POSTURE_DEADBAND_RAD,
    CLIMB_FRONT_SYNC_DEADBAND_RAD,
    CLIMB_FRONT_SYNC_MIN_DZ_M,
    CLIMB_FRONT_SYNC_WEIGHT,
    CLIMB_HEADING_DEADBAND_RAD,
    CLIMB_HEADING_ERROR_WEIGHT,
    CLIMB_HEIGHT_PROGRESS_WEIGHT,
    CLIMB_HEIGHT_TOLERANCE_M,
    CLIMB_HIP_ASCENT_SCALE,
    CLIMB_HIP_POS_WEIGHT,
    CLIMB_JOINT_ACC_WEIGHT,
    CLIMB_JOINT_POS_LIMITS_WEIGHT,
    CLIMB_JOINT_POWER_WEIGHT,
    CLIMB_JOINT_TORQUE_WEIGHT,
    CLIMB_JOINT_VEL_DEADBAND_RAD_S,
    CLIMB_JOINT_VEL_EXCESS_WEIGHT,
    CLIMB_LATERAL_DODGE_DEADBAND_MPS,
    CLIMB_LATERAL_DODGE_WEIGHT,
    CLIMB_LEG_ASCENT_CONTACT_SCALE,
    CLIMB_LEG_ASCENT_CONTACT_THRESHOLD_N,
    CLIMB_LEG_FORCE_EXCESS_ASCENT_MAX_N,
    CLIMB_LEG_FORCE_EXCESS_ASCENT_SCALE,
    CLIMB_LEG_FORCE_EXCESS_ASCENT_THRESHOLD_N,
    CLIMB_LEG_FORCE_EXCESS_LOW_MAX_N,
    CLIMB_LEG_FORCE_EXCESS_THRESHOLD_N,
    CLIMB_LEG_FORCE_EXCESS_WEIGHT,
    CLIMB_LEG_NO_LOAD_VEL_RAD_S,
    CLIMB_LEG_STALL_TORQUE_NM,
    CLIMB_LEG_UNDESIRED_CONTACT_THRESHOLD_N,
    CLIMB_LEG_UNDESIRED_CONTACT_WEIGHT,
    CLIMB_LEG_VEL_WEIGHT,
    CLIMB_MAX_ASCENT_VZ_MPS,
    CLIMB_MAX_DESCENT_VZ_MPS,
    CLIMB_MAX_INIT_TERRAIN_LEVEL,
    CLIMB_NOSE_TIP_X_M,
    CLIMB_NOSE_WALL_CLOSING_WEIGHT,
    CLIMB_NOSE_WALL_DECEL_MPS2,
    CLIMB_NOSE_WALL_DISENGAGE_GAP_M,
    CLIMB_NOSE_WALL_MAX_PENALTY,
    CLIMB_NOSE_WALL_RESPONSE_TIME_S,
    CLIMB_NOSE_WALL_SAFE_MARGIN_M,
    CLIMB_NOSE_WALL_SCALE_M,
    CLIMB_NOSE_WALL_WHEEL_FORCE_THRESHOLD_N,
    CLIMB_NOSE_WALL_WHEEL_TOL_M,
    CLIMB_NUM_ROWS,
    CLIMB_ON_SUMMIT_CLEAN_WEIGHT,
    CLIMB_ON_SUMMIT_REAR_DEADBAND_RAD,
    CLIMB_ON_SUMMIT_REAR_STD,
    CLIMB_ON_SUMMIT_TILT_STD,
    CLIMB_ON_SUMMIT_YAW_STD,
    CLIMB_OVER_PITCH_DEADBAND_RAD,
    CLIMB_OVER_PITCH_L1_SCALE,
    CLIMB_OVER_PITCH_WEIGHT,
    CLIMB_PHYSICS_SCHEMA,
    CLIMB_POSTURE_L2_SCALE,
    CLIMB_POSTURE_WEIGHT,
    CLIMB_RAW_ACTION_DEADBAND,
    CLIMB_RAW_ACTION_EXCESS_WEIGHT,
    CLIMB_RAW_ACTION_MAX_EXCESS,
    CLIMB_REAR_SYNC_SCALE,
    CLIMB_REAR_TRAILING_ASCENT_SCALE,
    CLIMB_REAR_TRAILING_DEADBAND_RAD,
    CLIMB_REAR_TRAILING_L1_SCALE,
    CLIMB_REAR_TRAILING_WEIGHT,
    CLIMB_REBOUND_DEADBAND_MPS,
    CLIMB_REBOUND_L1_WEIGHT,
    CLIMB_REBOUND_L2_WEIGHT,
    CLIMB_REBOUND_WEIGHT,
    CLIMB_SPAWN_OBLIQUE_YAW_RANGE_DEG,
    CLIMB_SPAWN_STRAIGHT_PROB,
    CLIMB_SPAWN_STRAIGHT_YAW_DEG,
    CLIMB_STAND_STILL_POSTURE_SCALE,
    CLIMB_SUMMIT_AIRBORNE_DECAY_S,
    CLIMB_SUMMIT_AIRBORNE_GRACE_S,
    CLIMB_SUMMIT_AIRBORNE_MIN_SCALE,
    CLIMB_SUMMIT_BASE_IMPACT_DEADBAND_N,
    CLIMB_SUMMIT_BASE_IMPACT_DECAY_N,
    CLIMB_SUMMIT_BASE_IMPACT_MIN_SCALE,
    CLIMB_SUMMIT_HEIGHT_BONUS_SLOPE,
    CLIMB_SUMMIT_LEG_IMPACT_DEADBAND_N,
    CLIMB_SUMMIT_LEG_IMPACT_DECAY_N,
    CLIMB_SUMMIT_LEG_IMPACT_MIN_SCALE,
    CLIMB_SUMMIT_PAUSE_DECAY_S,
    CLIMB_SUMMIT_PAUSE_GRACE_S,
    CLIMB_SUMMIT_PAUSE_MAX_DZ_M,
    CLIMB_SUMMIT_PAUSE_MAX_VX_MPS,
    CLIMB_SUMMIT_PAUSE_MAX_VZ_MPS,
    CLIMB_SUMMIT_PAUSE_MIN_SCALE,
    CLIMB_SUMMIT_SUCCESS_WEIGHT,
    CLIMB_SUMMIT_YAW_DEADBAND_RAD,
    CLIMB_SUMMIT_YAW_DECAY_RAD,
    CLIMB_SUMMIT_YAW_MIN_SCALE,
    CLIMB_TALL_WALL_REBOUND_DEADBAND_MPS,
    CLIMB_TALL_WALL_REBOUND_SCALE,
    CLIMB_TALL_WALL_RECOIL_DECAY_M,
    CLIMB_TALL_WALL_RECOIL_MIN_SCALE,
    CLIMB_TALL_WALL_THRESHOLD_M,
    CLIMB_TARGET_HEIGHT_M,
    CLIMB_TERRAIN_FRICTION,
    CLIMB_TERRAIN_SCHEMA,
    CLIMB_TORQUE_SATURATION_SOFT_RATIO,
    CLIMB_TORQUE_SATURATION_WEIGHT,
    CLIMB_TRACK_LIN_FLAT_STD,
    CLIMB_TRACK_LIN_STD,
    CLIMB_TRACK_LIN_WEIGHT,
    CLIMB_TRACK_YAW_STD,
    CLIMB_TRACK_YAW_WEIGHT,
    CLIMB_VZ_EXCESS_WEIGHT,
    CLIMB_WALL_STALL_MIN_DZ_M,
    CLIMB_WALL_STALL_MIN_VX_MPS,
    CLIMB_WALL_STALL_TOP_MARGIN_M,
    CLIMB_WALL_STALL_VZ_SCALE,
    CLIMB_WALL_STALL_WEIGHT,
    CLIMB_WHEEL_CONTACT_FORCE_THRESHOLD_N,
    CLIMB_WHEEL_CONTACT_FORCE_WEIGHT,
    CLIMB_WHEEL_CONTACT_THRESHOLD_N,
    CLIMB_WHEEL_EFFORT_LIMIT_NM,
    CLIMB_WHEEL_HEIGHT_SYNC_DEADBAND_M,
    CLIMB_WHEEL_HEIGHT_SYNC_REAR_SCALE,
    CLIMB_WHEEL_HEIGHT_SYNC_WEIGHT,
    CLIMB_WHEEL_LEAD_L1_SCALE,
    CLIMB_WHEEL_LEAD_MARGIN_M,
    CLIMB_WHEEL_LEAD_MAX_DZ_M,
    CLIMB_WHEEL_LEAD_MIN_CMD_VX_MPS,
    CLIMB_WHEEL_LEAD_REAR_PITCH_GX,
    CLIMB_WHEEL_LEAD_WEIGHT,
    CLIMB_WHEEL_RADIUS_M,
    CLIMB_WHEEL_TORQUE_WEIGHT,
    CLIMB_YAW_RATE_DEADBAND_RAD_S,
    CLIMB_YAW_RATE_ERROR_WEIGHT,
)
from thunder_lab3.tasks.climb.mdp.actions import climb_actions_cfg
from thunder_lab3.tasks.climb.mdp.curriculums import ThunderClimbCurriculum
from thunder_lab3.tasks.climb.mdp.events import (
    randomize_climb_effort_limits,
    randomize_climb_floor_material,
    reset_climb_root_yaw,
)
from thunder_lab3.tasks.climb.mdp.observations import climb_critic_frame
from thunder_lab3.tasks.climb.mdp.rewards import (
    body_roll_l2,
    climb_airborne_misbehavior_penalty,
    climb_aware_undesired_contacts,
    climb_bad_orientation,
    climb_bilateral_leg_sync_l2,
    climb_contact_force_excess_l1,
    climb_heading_error_l2,
    climb_height_progress,
    climb_joint_vel_excess_l2,
    climb_lateral_dodge_penalty,
    climb_over_pitch_penalty,
    climb_raw_action_excess_l2,
    climb_rear_leg_trailing_l2,
    climb_rebound_penalty,
    climb_summit_success,
    climb_torque_saturation_l2,
    climb_vertical_vel_excess_l2,
    climb_wall_stall_penalty,
    climb_wheel_height_sync_l2,
    climb_yaw_rate_error_l2,
    flat_or_summit_base_height_l2,
    flat_or_summit_hip_pos_l1,
    flat_or_summit_leg_vel_l2,
    flat_or_summit_lin_vel_z_l2,
    flat_or_summit_orientation_l2,
    flat_or_summit_rolling_posture_l1,
    flat_or_summit_symmetry_l2,
    flat_or_summit_wheel_airborne,
    front_wheel_lead_penalty,
    nose_wall_closing_penalty,
    on_summit_clean,
    track_lin_vel_xy_anti_dodge,
)
from thunder_lab3.tasks.climb.terrain_cfg import ThunderClimbTerrainImporterCfg, climb_terrain_cfg
from thunder_lab3.tasks.thunder.config import (
    FRESH_HIP_L2_SCALE,
    FRESH_HIP_LATERAL_STD,
    FRESH_HIP_OUTWARD_L1_SCALE,
    FRESH_HIP_OUTWARD_L2_SCALE,
    FRESH_HIP_OVER_INWARD_L2_SCALE,
    FRESH_HIP_OVER_INWARD_RAD,
    FRESH_HIP_STRAIGHT_SCALE,
    FRESH_HIP_TUCK_TARGET_RAD,
)
from thunder_lab3.tasks.thunder.env_cfg import (
    HIPS,
    LEG_CONTACTS,
    LEGS,
    THIGH_CALF,
    WHEEL_CONTACTS,
    WHEELS,
    EventsCfg,
    ObservationsCfg,
)
from thunder_lab3.tasks.thunder.mdp import terms as thunder_mdp
from thunder_lab3.tasks.thunder.mdp.observations import NoisyPolicyFrame
from thunder_lab3.tasks.thunder.mdp.privileged import WHEEL_BODIES
from thunder_lab3.tasks.thunder.mdp.randomization import configure_randomization
from thunder_lab3.tasks.thunder.scene_cfg import ActionsCfg, SceneCfg, fresh_actions_cfg

ROBOT = SceneEntityCfg("robot")
BASE_CONTACT = SceneEntityCfg("contact_forces", body_names="base_link")
HEIGHT_SENSOR = SceneEntityCfg("height_scanner")
FRONT_WHEELS = SceneEntityCfg("robot", body_names=["fr_foot_Link", "fl_foot_Link"], preserve_order=True)
FRONT_WHEEL_CONTACTS = SceneEntityCfg("contact_forces", body_names=["fr_foot_Link", "fl_foot_Link"], preserve_order=True)
ALL_WHEEL_BODIES = SceneEntityCfg("robot", body_names=list(WHEEL_BODIES), preserve_order=True)
THIGH_CALF_PAIRS = SceneEntityCfg(
    "robot",
    joint_names=[
        "fr_thigh_joint",
        "fl_thigh_joint",
        "rr_thigh_joint",
        "rl_thigh_joint",
        "fr_calf_joint",
        "fl_calf_joint",
        "rr_calf_joint",
        "rl_calf_joint",
    ],
    preserve_order=True,
)
REAR_THIGHS = SceneEntityCfg("robot", joint_names=["rr_thigh_joint", "rl_thigh_joint"], preserve_order=True)


@configclass
class ClimbRewardsCfg:
    """Anti-dodge climbing guidance, convex height progress, summit pulse, and flat/summit wheel rolling."""

    track_lin_vel_xy_exp = RewardTermCfg(
        func=track_lin_vel_xy_anti_dodge,
        weight=CLIMB_TRACK_LIN_WEIGHT,
        params={
            "command_name": "base_velocity",
            "std": CLIMB_TRACK_LIN_STD,
            "flat_std": CLIMB_TRACK_LIN_FLAT_STD,
            "asset_cfg": ROBOT,
        },
    )
    track_ang_vel_z_exp = RewardTermCfg(
        func=go2_rewards.track_ang_vel_z_exp,
        weight=CLIMB_TRACK_YAW_WEIGHT,
        params={"command_name": "base_velocity", "std": CLIMB_TRACK_YAW_STD},
    )
    climb_height_progress = RewardTermCfg(
        func=climb_height_progress,
        weight=CLIMB_HEIGHT_PROGRESS_WEIGHT,
        params={"command_name": "base_velocity", "asset_cfg": ROBOT},
    )
    climb_summit_success = RewardTermCfg(
        func=climb_summit_success,
        weight=CLIMB_SUMMIT_SUCCESS_WEIGHT,
        params={
            "command_name": "base_velocity",
            "asset_cfg": ROBOT,
            "base_sensor_cfg": BASE_CONTACT,
            "leg_sensor_cfg": LEG_CONTACTS,
            "wheel_sensor_cfg": WHEEL_CONTACTS,
            "height_bonus_slope": CLIMB_SUMMIT_HEIGHT_BONUS_SLOPE,
            "tall_wall_threshold_m": CLIMB_TALL_WALL_THRESHOLD_M,
            "tall_recoil_decay_m": CLIMB_TALL_WALL_RECOIL_DECAY_M,
            "tall_recoil_min_scale": CLIMB_TALL_WALL_RECOIL_MIN_SCALE,
            "pause_max_dz_m": CLIMB_SUMMIT_PAUSE_MAX_DZ_M,
            "pause_max_vx_mps": CLIMB_SUMMIT_PAUSE_MAX_VX_MPS,
            "pause_max_vz_mps": CLIMB_SUMMIT_PAUSE_MAX_VZ_MPS,
            "pause_grace_s": CLIMB_SUMMIT_PAUSE_GRACE_S,
            "pause_decay_s": CLIMB_SUMMIT_PAUSE_DECAY_S,
            "pause_min_scale": CLIMB_SUMMIT_PAUSE_MIN_SCALE,
            "yaw_deadband_rad": CLIMB_SUMMIT_YAW_DEADBAND_RAD,
            "yaw_decay_rad": CLIMB_SUMMIT_YAW_DECAY_RAD,
            "yaw_min_scale": CLIMB_SUMMIT_YAW_MIN_SCALE,
            "base_impact_deadband_n": CLIMB_SUMMIT_BASE_IMPACT_DEADBAND_N,
            "base_impact_decay_n": CLIMB_SUMMIT_BASE_IMPACT_DECAY_N,
            "base_impact_min_scale": CLIMB_SUMMIT_BASE_IMPACT_MIN_SCALE,
            "leg_impact_deadband_n": CLIMB_SUMMIT_LEG_IMPACT_DEADBAND_N,
            "leg_impact_decay_n": CLIMB_SUMMIT_LEG_IMPACT_DECAY_N,
            "leg_impact_min_scale": CLIMB_SUMMIT_LEG_IMPACT_MIN_SCALE,
            "wheel_contact_threshold_n": CLIMB_WHEEL_CONTACT_THRESHOLD_N,
            "airborne_grace_s": CLIMB_SUMMIT_AIRBORNE_GRACE_S,
            "airborne_decay_s": CLIMB_SUMMIT_AIRBORNE_DECAY_S,
            "airborne_min_scale": CLIMB_SUMMIT_AIRBORNE_MIN_SCALE,
        },
    )
    on_summit_clean = RewardTermCfg(
        func=on_summit_clean,
        weight=CLIMB_ON_SUMMIT_CLEAN_WEIGHT,
        params={
            "asset_cfg": ROBOT,
            "rear_thigh_cfg": REAR_THIGHS,
            "target_height": CLIMB_TARGET_HEIGHT_M,
            "command_name": "base_velocity",
            "tilt_std": CLIMB_ON_SUMMIT_TILT_STD,
            "yaw_std": CLIMB_ON_SUMMIT_YAW_STD,
            "rear_drag_deadband_rad": CLIMB_ON_SUMMIT_REAR_DEADBAND_RAD,
            "rear_drag_std": CLIMB_ON_SUMMIT_REAR_STD,
        },
    )
    body_roll_l2 = RewardTermCfg(
        func=body_roll_l2,
        weight=CLIMB_BODY_ROLL_WEIGHT,
        params={"asset_cfg": ROBOT},
    )
    climb_heading_error_l2 = RewardTermCfg(
        func=climb_heading_error_l2,
        weight=CLIMB_HEADING_ERROR_WEIGHT,
        params={
            "command_name": "base_velocity",
            "asset_cfg": ROBOT,
            "deadband_rad": CLIMB_HEADING_DEADBAND_RAD,
        },
    )
    climb_yaw_rate_error_l2 = RewardTermCfg(
        func=climb_yaw_rate_error_l2,
        weight=CLIMB_YAW_RATE_ERROR_WEIGHT,
        params={
            "command_name": "base_velocity",
            "asset_cfg": ROBOT,
            "deadband_rad_s": CLIMB_YAW_RATE_DEADBAND_RAD_S,
        },
    )
    front_wheel_lead_penalty = RewardTermCfg(
        func=front_wheel_lead_penalty,
        weight=CLIMB_WHEEL_LEAD_WEIGHT,
        params={
            "asset_cfg": FRONT_WHEELS,
            "command_name": "base_velocity",
            "nose_tip_x_m": CLIMB_NOSE_TIP_X_M,
            "wheel_radius_m": CLIMB_WHEEL_RADIUS_M,
            "lead_margin_m": CLIMB_WHEEL_LEAD_MARGIN_M,
            "l1_scale": CLIMB_WHEEL_LEAD_L1_SCALE,
            "max_dz_m": CLIMB_WHEEL_LEAD_MAX_DZ_M,
            "min_cmd_vx_mps": CLIMB_WHEEL_LEAD_MIN_CMD_VX_MPS,
            "rear_pitch_gx": CLIMB_WHEEL_LEAD_REAR_PITCH_GX,
        },
    )
    nose_wall_closing_penalty = RewardTermCfg(
        func=nose_wall_closing_penalty,
        weight=CLIMB_NOSE_WALL_CLOSING_WEIGHT,
        params={
            "asset_cfg": ROBOT,
            "front_wheels_cfg": FRONT_WHEELS,
            "front_wheel_contacts_cfg": FRONT_WHEEL_CONTACTS,
            "command_name": "base_velocity",
            "safe_margin_m": CLIMB_NOSE_WALL_SAFE_MARGIN_M,
            "response_time_s": CLIMB_NOSE_WALL_RESPONSE_TIME_S,
            "decel_mps2": CLIMB_NOSE_WALL_DECEL_MPS2,
            "scale_m": CLIMB_NOSE_WALL_SCALE_M,
            "max_penalty": CLIMB_NOSE_WALL_MAX_PENALTY,
            "wheel_tol_m": CLIMB_NOSE_WALL_WHEEL_TOL_M,
            "wheel_force_threshold_n": CLIMB_NOSE_WALL_WHEEL_FORCE_THRESHOLD_N,
            "disengage_gap_m": CLIMB_NOSE_WALL_DISENGAGE_GAP_M,
        },
    )
    climb_rebound_penalty = RewardTermCfg(
        func=climb_rebound_penalty,
        weight=CLIMB_REBOUND_WEIGHT,
        params={
            "command_name": "base_velocity",
            "asset_cfg": ROBOT,
            "deadband_mps": CLIMB_REBOUND_DEADBAND_MPS,
            "tall_deadband_mps": CLIMB_TALL_WALL_REBOUND_DEADBAND_MPS,
            "tall_wall_threshold_m": CLIMB_TALL_WALL_THRESHOLD_M,
            "wall_base_scale": CLIMB_ACTIVE_ZONE_REBOUND_SCALE,
            "tall_wall_scale": CLIMB_TALL_WALL_REBOUND_SCALE,
            "l1_weight": CLIMB_REBOUND_L1_WEIGHT,
            "l2_weight": CLIMB_REBOUND_L2_WEIGHT,
        },
    )
    climb_lateral_dodge_penalty = RewardTermCfg(
        func=climb_lateral_dodge_penalty,
        weight=CLIMB_LATERAL_DODGE_WEIGHT,
        params={
            "command_name": "base_velocity",
            "asset_cfg": ROBOT,
            "deadband_mps": CLIMB_LATERAL_DODGE_DEADBAND_MPS,
        },
    )
    climb_wall_stall_penalty = RewardTermCfg(
        func=climb_wall_stall_penalty,
        weight=CLIMB_WALL_STALL_WEIGHT,
        params={
            "command_name": "base_velocity",
            "asset_cfg": ROBOT,
            "min_dz_m": CLIMB_WALL_STALL_MIN_DZ_M,
            "min_vx_mps": CLIMB_WALL_STALL_MIN_VX_MPS,
            "top_margin_m": CLIMB_WALL_STALL_TOP_MARGIN_M,
            "vz_scale": CLIMB_WALL_STALL_VZ_SCALE,
        },
    )
    climb_bilateral_leg_sync_l2 = RewardTermCfg(
        func=climb_bilateral_leg_sync_l2,
        weight=CLIMB_FRONT_SYNC_WEIGHT,
        params={
            "asset_cfg": THIGH_CALF_PAIRS,
            "deadband_rad": CLIMB_FRONT_SYNC_DEADBAND_RAD,
            "min_dz_m": CLIMB_FRONT_SYNC_MIN_DZ_M,
            "rear_scale": CLIMB_REAR_SYNC_SCALE,
        },
    )
    climb_wheel_height_sync_l2 = RewardTermCfg(
        func=climb_wheel_height_sync_l2,
        weight=CLIMB_WHEEL_HEIGHT_SYNC_WEIGHT,
        params={
            "asset_cfg": ALL_WHEEL_BODIES,
            "deadband_m": CLIMB_WHEEL_HEIGHT_SYNC_DEADBAND_M,
            "rear_scale": CLIMB_WHEEL_HEIGHT_SYNC_REAR_SCALE,
        },
    )
    climb_joint_vel_excess_l2 = RewardTermCfg(
        func=climb_joint_vel_excess_l2,
        weight=CLIMB_JOINT_VEL_EXCESS_WEIGHT,
        params={"asset_cfg": LEGS, "deadband_rad_s": CLIMB_JOINT_VEL_DEADBAND_RAD_S},
    )
    climb_airborne_misbehavior_penalty = RewardTermCfg(
        func=climb_airborne_misbehavior_penalty,
        weight=CLIMB_AIRBORNE_MISBEHAVIOR_WEIGHT,
        params={
            "sensor_cfg": WHEEL_CONTACTS,
            "asset_cfg": LEGS,
            "command_name": "base_velocity",
            "force_threshold_n": CLIMB_WHEEL_CONTACT_THRESHOLD_N,
            "down_deadband_mps": CLIMB_AIRBORNE_DOWN_DEADBAND_MPS,
            "back_deadband_mps": CLIMB_AIRBORNE_BACK_DEADBAND_MPS,
            "leg_vel_deadband_rad_s": CLIMB_AIRBORNE_LEG_VEL_DEADBAND_RAD_S,
            "down_scale": CLIMB_AIRBORNE_DOWN_SCALE,
            "back_scale": CLIMB_AIRBORNE_BACK_SCALE,
            "leg_vel_scale": CLIMB_AIRBORNE_LEG_VEL_SCALE,
        },
    )
    climb_vertical_vel_excess_l2 = RewardTermCfg(
        func=climb_vertical_vel_excess_l2,
        weight=CLIMB_VZ_EXCESS_WEIGHT,
        params={
            "asset_cfg": ROBOT,
            "max_ascent_vz": CLIMB_MAX_ASCENT_VZ_MPS,
            "max_descent_vz": CLIMB_MAX_DESCENT_VZ_MPS,
            "descent_scale": CLIMB_DESCENT_VZ_SCALE,
        },
    )
    flat_or_summit_orientation_l2 = RewardTermCfg(
        func=flat_or_summit_orientation_l2,
        weight=CLIMB_FLAT_OR_SUMMIT_ORIENT_WEIGHT,
        params={"asset_cfg": ROBOT},
    )
    flat_or_summit_base_height_l2 = RewardTermCfg(
        func=flat_or_summit_base_height_l2,
        weight=CLIMB_FLAT_OR_SUMMIT_HEIGHT_WEIGHT,
        params={
            "asset_cfg": ROBOT,
            "sensor_cfg": HEIGHT_SENSOR,
            "target_height": CLIMB_TARGET_HEIGHT_M,
            "tolerance_m": CLIMB_HEIGHT_TOLERANCE_M,
            "x_range": (-0.20, 0.20),
            "y_range": (-0.15, 0.15),
        },
    )
    flat_or_summit_lin_vel_z_l2 = RewardTermCfg(
        func=flat_or_summit_lin_vel_z_l2,
        weight=CLIMB_FLAT_OR_SUMMIT_LIN_VEL_Z_WEIGHT,
        params={"asset_cfg": ROBOT},
    )
    flat_or_summit_wheel_airborne = RewardTermCfg(
        func=flat_or_summit_wheel_airborne,
        weight=CLIMB_FLAT_OR_SUMMIT_WHEEL_AIR_WEIGHT,
        params={"sensor_cfg": WHEEL_CONTACTS, "force_threshold": CLIMB_WHEEL_CONTACT_THRESHOLD_N},
    )
    flat_or_summit_symmetry_l2 = RewardTermCfg(
        func=flat_or_summit_symmetry_l2,
        weight=CLIMB_FLAT_OR_SUMMIT_SYMMETRY_WEIGHT,
        params={
            "asset_cfg": LEGS,
            "command_name": "base_velocity",
            "lateral_std": CLIMB_FLAT_OR_SUMMIT_SYMMETRY_LAT_STD,
        },
    )
    flat_or_summit_hip_pos_l1 = RewardTermCfg(
        func=flat_or_summit_hip_pos_l1,
        weight=CLIMB_HIP_POS_WEIGHT,
        params={
            "command_name": "base_velocity",
            "asset_cfg": HIPS,
            "ascent_scale": CLIMB_HIP_ASCENT_SCALE,
            "straight_scale": FRESH_HIP_STRAIGHT_SCALE,
            "tuck_target_rad": FRESH_HIP_TUCK_TARGET_RAD,
            "lateral_std": FRESH_HIP_LATERAL_STD,
            "l2_scale": FRESH_HIP_L2_SCALE,
            "outward_l1_scale": FRESH_HIP_OUTWARD_L1_SCALE,
            "outward_l2_scale": FRESH_HIP_OUTWARD_L2_SCALE,
            "over_inward_rad": FRESH_HIP_OVER_INWARD_RAD,
            "over_inward_l2_scale": FRESH_HIP_OVER_INWARD_L2_SCALE,
        },
    )
    flat_or_summit_rolling_posture_l1 = RewardTermCfg(
        func=flat_or_summit_rolling_posture_l1,
        weight=CLIMB_POSTURE_WEIGHT,
        params={
            "command_name": "base_velocity",
            "asset_cfg": THIGH_CALF,
            "flat_summit_scale": CLIMB_FLAT_SUMMIT_POSTURE_SCALE,
            "stand_still_scale": CLIMB_STAND_STILL_POSTURE_SCALE,
            "l2_scale": CLIMB_POSTURE_L2_SCALE,
            "front_fwd_deadband_rad": CLIMB_FRONT_FWD_POSTURE_DEADBAND_RAD,
            "min_cmd_vx_mps": CLIMB_WHEEL_LEAD_MIN_CMD_VX_MPS,
        },
    )
    rear_leg_trailing_l2 = RewardTermCfg(
        func=climb_rear_leg_trailing_l2,
        weight=CLIMB_REAR_TRAILING_WEIGHT,
        params={
            "asset_cfg": REAR_THIGHS,
            "deadband_rad": CLIMB_REAR_TRAILING_DEADBAND_RAD,
            "l1_scale": CLIMB_REAR_TRAILING_L1_SCALE,
            "ascent_scale": CLIMB_REAR_TRAILING_ASCENT_SCALE,
        },
    )
    flat_or_summit_leg_vel_l2 = RewardTermCfg(
        func=flat_or_summit_leg_vel_l2,
        weight=CLIMB_LEG_VEL_WEIGHT,
        params={"asset_cfg": LEGS, "flat_summit_scale": CLIMB_FLAT_SUMMIT_LEG_VEL_SCALE},
    )
    leg_undesired_contacts = RewardTermCfg(
        func=climb_aware_undesired_contacts,
        weight=CLIMB_LEG_UNDESIRED_CONTACT_WEIGHT,
        params={
            "sensor_cfg": LEG_CONTACTS,
            "normal_threshold": CLIMB_LEG_UNDESIRED_CONTACT_THRESHOLD_N,
            "climb_threshold": CLIMB_LEG_ASCENT_CONTACT_THRESHOLD_N,
            "climb_scale": CLIMB_LEG_ASCENT_CONTACT_SCALE,
            "climb_min_dz_m": CLIMB_CONTACT_PHASE_DZ_M,
        },
    )
    leg_contact_force_excess = RewardTermCfg(
        func=climb_contact_force_excess_l1,
        weight=CLIMB_LEG_FORCE_EXCESS_WEIGHT,
        params={
            "sensor_cfg": LEG_CONTACTS,
            "threshold_n": CLIMB_LEG_FORCE_EXCESS_THRESHOLD_N,
            "ascent_threshold_n": CLIMB_LEG_FORCE_EXCESS_ASCENT_THRESHOLD_N,
            "low_max_excess_n": CLIMB_LEG_FORCE_EXCESS_LOW_MAX_N,
            "ascent_max_excess_n": CLIMB_LEG_FORCE_EXCESS_ASCENT_MAX_N,
            "ascent_scale": CLIMB_LEG_FORCE_EXCESS_ASCENT_SCALE,
            "climb_min_dz_m": CLIMB_CONTACT_PHASE_DZ_M,
        },
    )
    base_undesired_contacts = RewardTermCfg(
        func=climb_aware_undesired_contacts,
        weight=CLIMB_BASE_UNDESIRED_CONTACT_WEIGHT,
        params={
            "sensor_cfg": BASE_CONTACT,
            "normal_threshold": CLIMB_BASE_UNDESIRED_CONTACT_THRESHOLD_N,
            "climb_threshold": CLIMB_BASE_ASCENT_CONTACT_THRESHOLD_N,
            "climb_scale": CLIMB_BASE_ASCENT_CONTACT_SCALE,
            "climb_min_dz_m": CLIMB_CONTACT_PHASE_DZ_M,
        },
    )
    base_contact_force_excess = RewardTermCfg(
        func=climb_contact_force_excess_l1,
        weight=CLIMB_BASE_FORCE_EXCESS_WEIGHT,
        params={
            "sensor_cfg": BASE_CONTACT,
            "threshold_n": CLIMB_BASE_FORCE_EXCESS_THRESHOLD_N,
            "ascent_threshold_n": CLIMB_BASE_FORCE_EXCESS_ASCENT_THRESHOLD_N,
            "low_max_excess_n": CLIMB_BASE_FORCE_EXCESS_LOW_MAX_N,
            "ascent_max_excess_n": CLIMB_BASE_FORCE_EXCESS_ASCENT_MAX_N,
            "ascent_scale": CLIMB_BASE_FORCE_EXCESS_ASCENT_SCALE,
            "climb_min_dz_m": CLIMB_CONTACT_PHASE_DZ_M,
        },
    )
    ang_vel_xy_l2 = RewardTermCfg(
        func=go2_rewards.ang_vel_xy_l2,
        weight=CLIMB_ANG_VEL_XY_WEIGHT,
    )
    joint_torques_l2 = RewardTermCfg(
        func=lab_mdp.joint_torques_l2,
        weight=CLIMB_JOINT_TORQUE_WEIGHT,
        params={"asset_cfg": THIGH_CALF},
    )
    wheel_torques_l2 = RewardTermCfg(
        func=lab_mdp.joint_torques_l2,
        weight=CLIMB_WHEEL_TORQUE_WEIGHT,
        params={"asset_cfg": WHEELS},
    )
    joint_acc_l2 = RewardTermCfg(
        func=go2_rewards.clipped_joint_acc_l2,
        weight=CLIMB_JOINT_ACC_WEIGHT,
        params={"asset_cfg": LEGS, "max_penalty": 1.0e8},
    )
    joint_power = RewardTermCfg(
        func=go2_rewards.joint_power,
        weight=CLIMB_JOINT_POWER_WEIGHT,
        params={"asset_cfg": LEGS},
    )
    joint_pos_limits = RewardTermCfg(
        func=lab_mdp.joint_pos_limits,
        weight=CLIMB_JOINT_POS_LIMITS_WEIGHT,
        params={"asset_cfg": LEGS},
    )
    action_rate_l2 = RewardTermCfg(
        func=go2_rewards.clipped_action_rate_l2,
        weight=CLIMB_ACTION_RATE_WEIGHT,
        params={"max_penalty": 20.0},
    )
    action_smoothness_l2 = RewardTermCfg(
        func=go2_rewards.clipped_action_smoothness_l2,
        weight=CLIMB_ACTION_SMOOTHNESS_WEIGHT,
        params={"max_penalty": 50.0},
    )
    contact_forces = RewardTermCfg(
        func=lab_mdp.contact_forces,
        weight=CLIMB_WHEEL_CONTACT_FORCE_WEIGHT,
        params={"threshold": CLIMB_WHEEL_CONTACT_FORCE_THRESHOLD_N, "sensor_cfg": WHEEL_CONTACTS},
    )
    climb_torque_saturation_l2 = RewardTermCfg(
        func=climb_torque_saturation_l2,
        weight=CLIMB_TORQUE_SATURATION_WEIGHT,
        params={
            "leg_cfg": LEGS,
            "wheel_cfg": WHEELS,
            "leg_stall_nm": CLIMB_LEG_STALL_TORQUE_NM,
            "leg_no_load_rad_s": CLIMB_LEG_NO_LOAD_VEL_RAD_S,
            "wheel_limit_nm": CLIMB_WHEEL_EFFORT_LIMIT_NM,
            "soft_ratio": CLIMB_TORQUE_SATURATION_SOFT_RATIO,
        },
    )
    climb_over_pitch_penalty = RewardTermCfg(
        func=climb_over_pitch_penalty,
        weight=CLIMB_OVER_PITCH_WEIGHT,
        params={
            "asset_cfg": ROBOT,
            "deadband_rad": CLIMB_OVER_PITCH_DEADBAND_RAD,
            "l1_scale": CLIMB_OVER_PITCH_L1_SCALE,
        },
    )
    climb_raw_action_excess_l2 = RewardTermCfg(
        func=climb_raw_action_excess_l2,
        weight=CLIMB_RAW_ACTION_EXCESS_WEIGHT,
        params={
            "deadband": CLIMB_RAW_ACTION_DEADBAND,
            "max_excess": CLIMB_RAW_ACTION_MAX_EXCESS,
        },
    )


@configclass
class ClimbTerminationsCfg:
    """Allow aggressive sagittal rearing (<=117 deg) while terminating on timeout, bounds, or flips."""

    time_out = TerminationTermCfg(func=lab_mdp.time_out, time_out=True)
    terrain_out_of_bounds = TerminationTermCfg(func=thunder_mdp.terrain_out_of_bounds, time_out=True)
    bad_orientation = TerminationTermCfg(
        func=climb_bad_orientation,
        params={"asset_cfg": ROBOT, "limit_angle": CLIMB_BAD_ORIENTATION_LIMIT_RAD},
    )


@configclass
class ClimbCurriculumCfg:
    terrain_levels = CurriculumTermCfg(func=ThunderClimbCurriculum)


@configclass
class ClimbEventsCfg(EventsCfg):
    """Spawn cleanly inside the central arena with 40% straight (+-3 deg) and 60% oblique (+-10..35 deg) climb yaws."""

    reset_root = EventTermCfg(
        func=reset_climb_root_yaw,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.35, 0.35),
                "y": (-0.35, 0.35),
                "z": (0.0, 0.01),
                "roll": (-0.05, 0.05),
                "pitch": (-0.05, 0.05),
                "yaw": (-3.14, 3.14),
            },
            "velocity_range": {key: (0.0, 0.0) for key in ("x", "y", "z", "roll", "pitch", "yaw")},
            "straight_prob": CLIMB_SPAWN_STRAIGHT_PROB,
            "straight_yaw_deg": CLIMB_SPAWN_STRAIGHT_YAW_DEG,
            "oblique_yaw_range_deg": CLIMB_SPAWN_OBLIQUE_YAW_RANGE_DEG,
        },
    )
    randomize_joint_friction = EventTermCfg(
        func=lab_mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": ROBOT,
            "friction_distribution_params": (0.0, 0.08),
            "operation": "add",
            "distribution": "uniform",
        },
    )
    randomize_effort_limits = EventTermCfg(
        func=randomize_climb_effort_limits,
        mode="startup",
        params={
            "asset_cfg": ROBOT,
            "limit_scale_range": CLIMB_EFFORT_LIMIT_SCALE_RANGE,
        },
    )


@configclass
class ThunderClimbHighPlatformEnvCfg(ManagerBasedRLEnvCfg):
    """16-DoF wheeled-legged pure-blind high-platform climbing task (10 cm -> 140 cm)."""

    scene = SceneCfg(num_envs=16384, env_spacing=2.5, lazy_sensor_update=False)
    observations = ObservationsCfg()
    actions = ActionsCfg()
    commands = ClimbCommandsCfg()
    events = ClimbEventsCfg()
    rewards = ClimbRewardsCfg()
    terminations = ClimbTerminationsCfg()
    curriculum = ClimbCurriculumCfg()
    newpose_history_layout: str = "frame_major_current_last"
    newpose_timeout_bootstrap: str = "terminal_observation"
    compute_final_obs: bool = True
    gradual_boxes: bool = False
    height_weight: float = 0.0
    height_options: object = None
    hip_extra_weight: float = 0.0
    newpose_terrain_schema: str = CLIMB_TERRAIN_SCHEMA
    newpose_physics_schema: str = CLIMB_PHYSICS_SCHEMA

    def __post_init__(self):
        self.scene.robot = robot_cfg(pose=POSE, spawn_height=POSE_SPAWN_HEIGHT)
        self.scene.terrain = ThunderClimbTerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=climb_terrain_cfg(),
            max_init_terrain_level=CLIMB_MAX_INIT_TERRAIN_LEVEL,
            collision_group=-1,
            visual_material=None,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="average",
                restitution_combine_mode="average",
                static_friction=CLIMB_TERRAIN_FRICTION,
                dynamic_friction=CLIMB_TERRAIN_FRICTION,
                restitution=0.0,
            ),
        )
        self.scene.height_scanner.mesh_prim_paths = ["/World/ground/terrain/mesh"]
        self.decimation = 4
        self.episode_length_s = CLIMB_EPISODE_LENGTH_S
        self.sim = sim_utils.SimulationCfg(
            dt=0.005,
            render_interval=4,
            use_newton_actuators=False,
            physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False), num_substeps=1),
        )
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physics.collision_cfg = NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000)
        self.sim.physics.solver_cfg.integrator = "implicitfast"
        self.sim.physics.solver_cfg.nconmax = 128
        self.sim.physics.default_shape_cfg = NewtonShapeCfg(margin=0.01, mu=1.0)
        self.actions = climb_actions_cfg(min_delay_steps=0, max_delay_steps=2)
        self.observations.policy.frame.func = NoisyPolicyFrame
        self.observations.single_obs.frame.func = NoisyPolicyFrame
        self.observations.critic.frame.func = climb_critic_frame
        self.observations.policy.enable_corruption = True
        self.observations.single_obs.enable_corruption = True
        self.scene.contact_forces.track_air_time = True
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.contact_forces.history_length = self.decimation
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        configure_randomization(self)
        self.events.randomize_rigid_body_material = EventTermCfg(
            func=randomize_climb_floor_material,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "friction_range": CLIMB_FRICTION_RANGE,
                "shape_jitter_range": CLIMB_FRICTION_SHAPE_JITTER_RANGE,
                "restitution_range": (0.0, 0.5),
            },
        )

    def apply_candidate_features(self):
        return self


def configure_climb_playback(cfg) -> None:
    """Configure 64-env evaluation playback over the 14 climb levels (L0..L13)."""
    cfg.scene.num_envs = 64
    cfg.curriculum = None
    cfg.events.play_camera_reset = EventTermCfg(func=thunder_mdp.follow_play_camera, mode="reset")
    cfg.events.play_camera_interval = EventTermCfg(
        func=thunder_mdp.follow_play_camera,
        mode="interval",
        interval_range_s=(0.02, 0.02),
        is_global_time=True,
        resample_interval_on_reset=False,
    )
    choice = os.environ.get("NEWPOSE_EVAL_TERRAIN", "mixed")
    if choice not in CLIMB_EVAL_TERRAIN_MAP:
        raise ValueError(f"Unknown climb playback terrain {choice!r}")
    if choice != "mixed":
        key = CLIMB_EVAL_TERRAIN_MAP[choice]
        selected = cfg.scene.terrain.terrain_generator.sub_terrains[key]
        selected.proportion = 1.0
        cfg.scene.terrain.terrain_generator.sub_terrains = {key: selected}
    level = os.environ.get("NEWPOSE_EVAL_LEVEL")
    if level is not None:
        level_idx = int(level)
        if not 0 <= level_idx <= CLIMB_NUM_ROWS - 1:
            raise ValueError(f"NEWPOSE_EVAL_LEVEL must be in 0..{CLIMB_NUM_ROWS - 1}, got {level_idx}")
        cfg.scene.terrain.fixed_level = level_idx


@configclass
class ThunderClimbHighPlatformPlayEnvCfg(ThunderClimbHighPlatformEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_climb_playback(self)
        self.actions = climb_actions_cfg(min_delay_steps=0, max_delay_steps=0)
        self.observations.policy.enable_corruption = False
        self.observations.single_obs.enable_corruption = False
        for name in vars(self.events):
            if name.startswith("randomize_"):
                setattr(self.events, name, None)
        self.sim.physics.solver_cfg.body_com_buckets = None


__all__ = [
    "ClimbCurriculumCfg",
    "ClimbRewardsCfg",
    "ClimbTerminationsCfg",
    "ThunderClimbHighPlatformEnvCfg",
    "ThunderClimbHighPlatformPlayEnvCfg",
    "configure_climb_playback",
]
