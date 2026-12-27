"""Full eight-terrain Thunder task using pinned Go2/Lab3 utilities.

Nominal Newton dynamics are the comparison baseline, not a claim that the entire
19538 PhysX randomization/solver distribution has been migrated unchanged.
"""
import math
import os
from collections.abc import Mapping
import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnvCfg,mdp as lab_mdp
from isaaclab.managers import (ObservationGroupCfg,ObservationTermCfg,EventTermCfg,
    RewardTermCfg,CurriculumTermCfg,TerminationTermCfg,SceneEntityCfg)
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import NewtonCfg,MJWarpSolverCfg,NewtonCollisionPipelineCfg,NewtonShapeCfg
from thunder_lab3.assets.robot import robot_cfg
from thunder_lab3.assets.contract import POSE,POSE_CONTACT_HEIGHT,POSE_SPAWN_HEIGHT
from go2_rl_lab.tasks.mixed.mdp import rewards as go2_rewards
from .commands import (
    ThunderRLGymVelocityCommandCfg,
    ThunderTerrainLevels,
    thunder_gradual_reward_weight_modification,
)
from .config import (
    ACTION_DELAY_MAX_STEPS,
    AIRBORNE_WHEEL_DESCENT_FLAT_SCALE,
    AIRBORNE_WHEEL_DESCENT_FLAT_THRESH_MPS,
    AIRBORNE_WHEEL_DESCENT_L1_SCALE,
    AIRBORNE_WHEEL_DESCENT_MAX_PENALTY,
    AIRBORNE_WHEEL_DESCENT_STAIRS_DOWN_SCALE,
    AIRBORNE_WHEEL_DESCENT_STAIRS_DOWN_THRESH_MPS,
    AIRBORNE_WHEEL_DESCENT_STAIRS_UP_SCALE,
    AIRBORNE_WHEEL_DESCENT_STAIR_TURN_SCALE,
    AIRBORNE_WHEEL_DESCENT_WEIGHT,
    AIRBORNE_WHEEL_SPIN_L2_WEIGHT,
    AIRBORNE_WHEEL_SPIN_MARGIN_MPS,
    AIRBORNE_WHEEL_SPIN_MAX_PENALTY,
    AIRBORNE_WHEEL_SPIN_YAW_LEVER_M,
    BASE_CONTACT_PYRAMID_THRESHOLD_N,
    BASE_CONTACT_UPRIGHT_HOLD_STEPS,
    BASE_CONTACT_UPRIGHT_MIN_GZ,
    BRAKING_PITCH_ROLL_RATE_L2_WEIGHT,
    CONTACT_FORCE_THRESHOLD_N,
    DROP_RESET_FLAT_PROB,
    DROP_RESET_HEIGHT_RANGE_M,
    DROP_RESET_PITCH_MAX_RAD,
    DROP_RESET_RAMP_PROB,
    DROP_RESET_ROLL_MAX_RAD,
    DROP_RESET_VX_RANGE_MPS,
    DROP_RESET_VY_RANGE_MPS,
    EVAL_TERRAIN_MAP,
    FLAT_ARC_TURN_POSTURE_SCALE,
    FLAT_DIAG_ACTION_DEADBAND,
    FLAT_DIAG_ACTION_WEIGHT,
    FLAT_DIAG_BALANCE_MAX_PENALTY,
    FLAT_DIAG_FORCE_DEADBAND_N,
    FLAT_DIAG_FORCE_SCALE_N,
    FLAT_DIAG_MAX_CALF_RAD,
    FLAT_DIAG_MAX_CALF_WEIGHT,
    FLAT_DIAG_STAND_ANCHOR_DEADBAND_RAD,
    FLAT_DIAG_STAND_ANCHOR_LOAD_SLOPE,
    FLAT_DIAG_STAND_CALF_BOWL_WEIGHT,
    FLAT_DIAG_STAND_CREEP_VEL_SCALE_MPS,
    FLAT_DIAG_STAND_CREEP_VEL_WEIGHT,
    FLAT_DIAG_STAND_FORCE_KNEE,
    FLAT_DIAG_STAND_FORCE_SCALE,
    FLAT_DIAG_STAND_MAX_PENALTY,
    FLAT_DIAG_STAND_WHEEL_ACTION_WEIGHT,
    FLAT_DIAG_STAND_WHEEL_MEAN_ACTION_WEIGHT,
    FLAT_ORIENTATION_STAND_LEVEL_SCALE,
    FLAT_STAND_ANCHOR_DRIFT_WEIGHT,
    FLAT_STAND_ANCHOR_MAX_PENALTY,
    FLAT_STAND_ANCHOR_POS_EPS_M,
    FLAT_BRAKE_LOOKAHEAD_S,
    FLAT_BRAKE_POWER_CAP_W,
    FLAT_STAND_ANCHOR_POS_SCALE_M,
    FLAT_STAND_ANCHOR_SLOPE_POS_SCALE_M,
    FLAT_STAND_ANCHOR_SLOPE_SCALE,
    FLAT_STAND_ANCHOR_SLOPE_SHOVE_TILT_DEG,
    FLAT_STAND_ANCHOR_SETTLE_S,
    FLAT_STAND_ANCHOR_YAW_WEIGHT,
    FLAT_HIGHSPEED_HIP_MIN_SCALE,
    FLAT_LATERAL_SMOOTHNESS_SCALE,
    FLAT_LEG_TORQUE_STRAIGHT_SCALE,
    FLAT_LEG_TORQUE_YAW_STD,
    FLAT_MOVE_HIP_FRONT_OUTWARD_SCALE,
    FLAT_MOVE_HIP_MIN_SPEED_MPS,
    FLAT_MOVE_HIP_OUTWARD_L1_EXTRA,
    FLAT_MOVE_HIP_OUTWARD_L2_EXTRA,
    FLAT_MOVE_HIP_OUTWARD_MARGIN_RAD,
    FLAT_MOVE_HIP_REAR_OUTWARD_SCALE,
    FLAT_OMNI_TOUCHDOWN_SCALE,
    FLAT_PURE_YAW_HIP_OUTWARD_MARGIN_RAD,
    FLAT_PURE_YAW_HIP_OUTWARD_SCALE,
    FLAT_PURE_YAW_SMOOTHNESS_SCALE,
    FLAT_ROLLING_LOCK_MAX_VY_MPS,
    FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
    FLAT_STAND_WHEEL_AIR_SCALE,
    FLAT_STAND_WHEEL_AIR_VEL_STD,
    FLAT_STRAIGHT_COURSE_SCALE,
    FLAT_STRAIGHT_DIAG_BALANCE_WEIGHT,
    FLAT_VEL_STALL_MAX_PENALTY,
    FLAT_VEL_STALL_MIN_VX_MPS,
    FLAT_VEL_STALL_MIN_VY_MPS,
    FLAT_VEL_STALL_PENALTY_WEIGHT,
    FLAT_VEL_STALL_VX_GRACE_S,
    FLAT_VEL_STALL_VX_PROGRESS_RATIO,
    FLAT_VEL_STALL_VX_SCALE,
    FLAT_VEL_STALL_VX_WHEEL_BOOST_MARGIN_RAD_S,
    FLAT_VEL_STALL_VX_WHEEL_BOOST_WEIGHT,
    FLAT_VEL_STALL_VY_PROGRESS_RATIO,
    FLAT_WHEEL_TORQUE_FIGHT_WEIGHT,
    FLAT_LIN_VEL_Z_TRANSIENT_SCALE,
    FLAT_TRANSIENT_LEG_VEL_SCALE,
    FLAT_TRANSIENT_POSTURE_SCALE,
    FLAT_WHEEL_TORQUE_FIGHT_TRANSIENT_MIN_GATE,
    FLAT_WHEEL_TORQUE_FIGHT_YAW_STD,
    FLAT_WHEEL_TORQUE_STAND_FIGHT_SCALE,
    FLAT_WHEEL_TORQUE_STAND_MEAN_EPS_NM,
    FLAT_WHEEL_TORQUE_STAND_MEAN_HUBER_SCALE,
    FLAT_WHEEL_TORQUE_STAND_MEAN_SCALE,
    FRESH_ACTION_RATE_L2_WEIGHT,
    FRESH_ACTION_SMOOTHNESS_L2_WEIGHT,
    FRESH_ANG_VEL_XY_FLAT_ONLY_SCALE,
    FRESH_ANG_VEL_XY_FLAT_SCALE,
    FRESH_ANG_VEL_XY_STAIRS_DOWN_SCALE,
    FRESH_ANG_VEL_XY_STAIRS_UP_SCALE,
    FRESH_ANG_VEL_XY_STAIR_TURN_SCALE,
    FRESH_ANG_VEL_XY_WEIGHT,
    FRESH_CROSSFALL_WHEEL_AIR_SCALE,
    FRESH_EXCESS_TILT_WEIGHT,
    FRESH_FLAT_ARC_ALLOW_AIR_WHEELS,
    FRESH_FLAT_HIGHSPEED_POSTURE_SCALE,
    FRESH_FLAT_LATERAL_ALLOW_AIR_WHEELS,
    FRESH_FLAT_LATERAL_LEG_VEL_SCALE,
    FRESH_FLAT_LATERAL_POSTURE_SCALE,
    FRESH_FLAT_LIN_VEL_Z_WEIGHT,
    FRESH_FLAT_ONLY_LEG_VEL_SCALE,
    FRESH_FLAT_ORIENTATION_DEADBAND_RAD,
    FRESH_FLAT_ORIENTATION_L1_SCALE,
    FRESH_FLAT_ORIENTATION_L2_WEIGHT,
    FRESH_FLAT_POSTURE_SCALE,
    FRESH_HEIGHT_FINAL_SCALE,
    FRESH_HEIGHT_MAX_REF_LAG,
    FRESH_HEIGHT_MAX_REF_SPEED,
    FRESH_HEIGHT_MIN_NORMAL_COS,
    FRESH_HEIGHT_SLOPE_CROUCH_BONUS_M,
    FRESH_HEIGHT_STAIR_CROUCH_BONUS_M,
    FRESH_HEIGHT_STAIR_YAW_UP_BONUS_M,
    FRESH_HEIGHT_TOLERANCE,
    FRESH_HIP_DEADBAND_RAD,
    FRESH_HIP_L2_SCALE,
    FRESH_HIP_LATERAL_SCALE,
    FRESH_HIP_LATERAL_STD,
    FRESH_HIP_LATERAL_WALL_SCALE,
    FRESH_HIP_OUTWARD_L1_SCALE,
    FRESH_HIP_OUTWARD_L2_SCALE,
    FRESH_HIP_OVER_INWARD_L2_SCALE,
    FRESH_HIP_OVER_INWARD_RAD,
    FRESH_HIP_POS_PENALTY_WEIGHT,
    FRESH_HIP_STAIR_YAW_SCALE,
    FRESH_HIP_STAIR_YAW_WALL_SCALE,
    FRESH_HIP_STRAIGHT_SCALE,
    FRESH_HIP_TUCK_TARGET_RAD,
    FRESH_JOINT_NEG_POWER_SCALE,
    FRESH_JOINT_POS_LIMITS_WEIGHT,
    FRESH_JOINT_POS_PENALTY_WEIGHT,
    FRESH_JOINT_POWER_WEIGHT,
    FRESH_JOINT_TORQUES_L2_WEIGHT,
    FRESH_LEG_JOINT_ACC_L2_WEIGHT,
    FRESH_LEG_JOINT_ACC_MAX_PENALTY,
    FRESH_LEG_JOINT_VEL_L2_WEIGHT,
    FRESH_MAX_PITCH_DEG,
    FRESH_MAX_ROLL_DEG,
    FRESH_OBSTACLE_STRIDE_MAX_S,
    FRESH_OBSTACLE_STRIDE_MIN_S,
    FRESH_OBSTACLE_STRIDE_WEIGHT,
    FRESH_OBSTACLE_TROT_WEIGHT,
    FRESH_POSTURE_L2_SCALE,
    FRESH_PURE_YAW_ALLOW_AIR_WHEELS,
    FRESH_PURE_YAW_LEG_VEL_SCALE,
    FRESH_PURE_YAW_POSTURE_SCALE,
    FRESH_SCREE_POSTURE_SCALE,
    FRESH_SCREE_SYMMETRY_SCALE,
    FRESH_SLOPE_POSTURE_SCALE,
    KNEE_COLLAPSE_STEEP_SLOPE_MIN_CALF_RAD,
    REGEN_SLOPE_BUS_THRESHOLD_W,
    REGEN_SLOPE_JOINT_THRESHOLD_W,
    REGEN_FLAT_BUS_SCALE_W,
    REGEN_FLAT_BUS_THRESHOLD_W,
    REGEN_FLAT_JOINT_SCALE_W,
    REGEN_FLAT_JOINT_THRESHOLD_W,
    REGEN_FLAT_OVP_SCALE_W,
    REGEN_FLAT_OVP_THRESHOLD_W,
    REGEN_FLAT_OVP_WEIGHT,
    REGEN_SLOPE_OVP_THRESHOLD_W,
    SLOPE_POSTURE_PITCH_CLAMP_RAD,
    SLOPE_POSTURE_PITCH_COMP_FRONT,
    SLOPE_POSTURE_PITCH_COMP_REAR,
    STEEP_SLOPE_HF_MIN_LEG_CLR_M,
    FRESH_SLOPE_WHEEL_AIR_SCALE,
    FRESH_SMOOTH_LEG_VEL_SCALE,
    FRESH_SMOOTH_SYMMETRY_HIGHSPEED_FLOOR,
    FRESH_SMOOTH_SYMMETRY_L1_SCALE,
    FRESH_SMOOTH_SYMMETRY_LATERAL_DIAG_SCALE,
    FRESH_SMOOTH_SYMMETRY_LAT_STD,
    FRESH_SMOOTH_SYMMETRY_PURE_YAW_DIAG_SCALE,
    FRESH_SMOOTH_SYMMETRY_PURE_YAW_FLOOR,
    FRESH_SMOOTH_SYMMETRY_WEIGHT,
    FRESH_SMOOTH_WHEEL_AIR_WEIGHT,
    FLAT_ANTI_FLING_AXLE_DEADBAND_M,
    FLAT_ANTI_FLING_CALF_DEADBAND_RAD,
    FLAT_ANTI_FLING_CALF_LOAD_SLOPE,
    FLAT_ANTI_FLING_CALF_UP_DEADBAND_RAD,
    FLAT_ANTI_FLING_MAX_PENALTY,
    FLAT_ANTI_FLING_SCALE_RAD,
    FLAT_ANTI_FLING_SCISSOR_DEADBAND_M,
    FLAT_ANTI_FLING_SCISSOR_WEIGHT,
    FLAT_ANTI_FLING_SHEAR_DEADBAND_M,
    FLAT_ANTI_FLING_SHEAR_WEIGHT,
    FLAT_ANTI_FLING_THIGH_DEADBAND_RAD,
    FLAT_ANTI_FLING_WB_DEADBAND_M,
    FLAT_ANTI_FLING_WB_NOM_M,
    FLAT_ANTI_FLING_WB_SCALE_M,
    FLAT_ANTI_FLING_WB_WEIGHT,
    FLAT_ANTI_FLING_WEIGHT,
    FRESH_STAIR_LATERAL_MAX_ROLL_DEG,
    FRESH_STAIR_YAW_MAX_ROLL_DEG,
    FRESH_STAIRS_DOWN_POSTURE_SCALE,
    FRESH_STAIRS_DOWN_SYMMETRY_SCALE,
    FRESH_STAIRS_DOWN_WHEEL_AIR_SCALE,
    FRESH_STAIRS_UP_POSTURE_SCALE,
    FRESH_STAIRS_UP_SYMMETRY_SCALE,
    FRESH_STAND_STILL_POSTURE_SCALE,
    FRESH_TARGET_HEIGHT,
    FRESH_TOUCHDOWN_FLAT_SCALE,
    FRESH_TOUCHDOWN_L1_SCALE,
    FRESH_TOUCHDOWN_STAIRS_DOWN_SCALE,
    FRESH_TOUCHDOWN_STAIRS_UP_SCALE,
    FRESH_TOUCHDOWN_STAIR_TURN_SCALE,
    FRESH_TOUCHDOWN_VEL_THRESHOLD_MPS,
    FRESH_TOUCHDOWN_VEL_WEIGHT,
    FRESH_TRACK_LIN_STAIRS_UP_SCALE,
    FRESH_TRACK_LIN_STD,
    FRESH_TRACK_LIN_WEIGHT,
    FRESH_TRACK_LIN_WIDE_MIN_CMD_MPS,
    FRESH_TRACK_LIN_WIDE_STD,
    FRESH_TRACK_LIN_WIDE_WEIGHT,
    FRESH_TRACK_YAW_STD,
    FRESH_TRACK_YAW_WEIGHT,
    FRESH_TRACK_YAW_WIDE_MIN_CMD_RAD_S,
    FRESH_TRACK_YAW_WIDE_STD,
    FRESH_TRACK_YAW_WIDE_WEIGHT,
    FRESH_WHEEL_CONTACT_THRESHOLD_N,
    FRESH_WHEEL_TORQUES_L2_WEIGHT,
    HIP_TORQUE_DEADBAND_MAX_PENALTY,
    HIP_TORQUE_DEADBAND_NM,
    HIP_TORQUE_DEADBAND_WEIGHT,
    HIP_TORQUE_FLAT_SCALE,
    HIP_TORQUE_NON_SMOOTH_DEADBAND_NM,
    HIP_TORQUE_NON_SMOOTH_SCALE,
    HIP_TORQUE_TRANSIENT_SCALE,
    IMU_GRAVITY_LPF_MAX_MS,
    KNEE_COLLAPSE_GUARD_L2_WEIGHT,
    KNEE_COLLAPSE_LATERAL_MIN_CALF_RAD,
    KNEE_COLLAPSE_MAX_CALF_RAD,
    KNEE_COLLAPSE_MIN_CALF_RAD,
    KNEE_COLLAPSE_PURE_YAW_MIN_CALF_RAD,
    KNEE_COLLAPSE_SCREE_MIN_CALF_RAD,
    KNEE_COLLAPSE_SCREE_SCALE,
    KNEE_COLLAPSE_STAIRS_DOWN_CRASH_MIN_CALF_RAD,
    KNEE_COLLAPSE_STAIRS_DOWN_LEADING_MIN_CALF_RAD,
    KNEE_COLLAPSE_STAIRS_DOWN_SCALE,
    KNEE_COLLAPSE_STAIRS_DOWN_TRAILING_MIN_CALF_RAD,
    KNEE_COLLAPSE_STAIRS_DOWN_TRAILING_THIGH_MARGIN_RAD,
    KNEE_COLLAPSE_STAIRS_UP_MIN_CALF_RAD,
    KNEE_COLLAPSE_STAIRS_UP_SCALE,
    LEG_ACTION_RATE_FLAT_ONLY_SCALE,
    LEG_ACTION_RATE_FLAT_SCALE,
    LEG_ACTION_RATE_L2_WEIGHT,
    LEG_ACTION_RATE_MAX_PENALTY,
    LEG_ACTION_RATE_STAIRS_DOWN_SCALE,
    LEG_ACTION_RATE_STAIRS_UP_SCALE,
    LEG_ACTION_SMOOTHNESS_FLAT_ONLY_SCALE,
    LEG_ACTION_SMOOTHNESS_FLAT_SCALE,
    LEG_ACTION_SMOOTHNESS_L2_WEIGHT,
    LEG_ACTION_SMOOTHNESS_MAX_PENALTY,
    LEG_ACTION_SMOOTHNESS_STAIRS_DOWN_SCALE,
    LEG_ACTION_SMOOTHNESS_STANCE_SCALE,
    LEG_ACTION_STAIRS_UP_SCALE,
    LEG_ACTION_STAIR_TURN_SCALE,
    LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S,
    LEG_JOINT_ACC_FLAT_ONLY_SCALE,
    LEG_JOINT_ACC_FLAT_SCALE,
    LEG_JOINT_ACC_STAIRS_DOWN_SCALE,
    LEG_JOINT_ACC_STAIRS_UP_SCALE,
    LEG_ROTOR_ARMATURE_KG_M2,
    LEG_SATURATION_EFFORT_NM,
    LEG_VISCOUS_FRICTION_NMS_RAD,
    LEG_TORQUE_BARRIER_MAX_PENALTY,
    LEG_TORQUE_BARRIER_NM,
    LEG_TORQUE_BARRIER_SCALE_NM,
    LEG_TORQUE_BARRIER_WEIGHT,
    LEG_TORQUE_RATE_FLAT_ONLY_SCALE,
    LEG_TORQUE_RATE_FLAT_SCALE,
    LEG_TORQUE_RATE_L2_WEIGHT,
    LEG_TORQUE_RATE_MAX_PENALTY,
    LEG_TORQUE_RATE_STAIRS_DOWN_SCALE,
    LEG_TORQUE_RATE_STAIRS_UP_SCALE,
    LEG_TORQUE_RATE_STAIR_TURN_SCALE,
    MAX_INIT_TERRAIN_LEVEL,
    OBS_DELAY_MAX_STEPS,
    OMNI_BAD_GAIT_PENALTY_WEIGHT,
    OMNI_REF_TRACK_CONTACT_GRACE,
    OMNI_REF_TRACK_JOINT_STD_RAD,
    OMNI_REF_TRACK_LIFT_STD_M,
    OMNI_REF_TRACK_PLL_GAIN,
    OMNI_REF_TRACK_PLL_MAX_ERR,
    OMNI_REF_TRACK_WEIGHT,
    OMNI_TROT_LATERAL_SCALE,
    OMNI_TROT_LIFT_CAP_M,
    OMNI_TROT_MAX_DUTY,
    OMNI_TROT_MAX_FREQ_HZ,
    OMNI_TROT_MAX_LIFT_M,
    OMNI_TROT_MIN_DUTY,
    OMNI_TROT_MIN_FREQ_HZ,
    OMNI_TROT_MIN_LIFT_M,
    OMNI_TROT_MIN_VY_MPS,
    OMNI_TROT_OVER_FREQ_PENALTY,
    OMNI_TROT_PAIR_SYNC_MAX_S,
    OMNI_TROT_PERIOD_STD_FRAC,
    OMNI_TROT_PHASE_STD_FRAC,
    PHYSICS_SCHEMA,
    PURE_YAW_AIR_TIME_HALF_WIDTH_S,
    PURE_YAW_MAX_LIN_CMD_MPS,
    PURE_YAW_MIN_CMD_RAD_S,
    PURE_YAW_SLOPE_SCALE,
    PURE_YAW_STAIR_MAX_LIFT_M,
    PURE_YAW_STAIR_MIN_WZ_RAD_S,
    PURE_YAW_STAIR_LATERAL_SCALE,
    PURE_YAW_STAIR_MOVING_SCALE,
    PURE_YAW_STAIR_SCALE,
    PURE_YAW_STAIR_TARGET_LIFT_M,
    PURE_YAW_TARGET_AIR_TIME_S,
    PURE_YAW_TARGET_LIFT_M,
    PURE_YAW_TROT_RHYTHM_WEIGHT,
    RAMP_AIR_PREFLEX_CALF_DELTA_RAD,
    RAMP_AIR_TILT_DEADBAND_DEG,
    RAMP_CREST_MAX_VZ_UP_MPS,
    RAMP_FLIGHT_CONTROL_MAX_PENALTY,
    RAMP_FLIGHT_CONTROL_WEIGHT,
    RAMP_GAP_FRONT_PLUNGE_CALF_MARGIN_RAD,
    RAMP_GAP_FRONT_PLUNGE_WEIGHT,
    RAMP_LANDING_IMPACT_SCALE_N,
    RAMP_LANDING_IMPACT_THRESH_N,
    RAMP_LANDING_MIN_AIR_S,
    RAMP_LANDING_REBOUND_VZ_MPS,
    RAMP_LANDING_STIFF_CALF_MAX_RAD,
    RAMP_LANDING_WINDOW_S,
    RAMP_STAIR_OBLIQUE_MAX_RAD,
    REGEN_BUS_POWER_SCALE_W,
    REGEN_BUS_POWER_THRESHOLD_W,
    REGEN_JOINT_POWER_SCALE_W,
    REGEN_JOINT_POWER_THRESHOLD_W,
    REGEN_OVP_BUS_SCALE_W,
    REGEN_OVP_BUS_THRESHOLD_W,
    REGEN_OVP_BUS_WEIGHT,
    REGEN_POWER_BARRIER_LINEAR_KNEE,
    REGEN_POWER_BARRIER_MAX_PENALTY,
    REGEN_POWER_BARRIER_WEIGHT,
    REGEN_STAIRS_DOWN_BUS_THRESHOLD_W,
    REGEN_STAIRS_DOWN_JOINT_THRESHOLD_W,
    REGEN_STAIRS_DOWN_OVP_THRESHOLD_W,
    REGEN_STAIRS_DOWN_TERRAIN_SCALE,
    REGEN_STAIRS_DOWN_TRANSIENT_SCALE,
    REGEN_STAIR_TURN_SCALE,
    SCREE_POSTURE_PITCH_COMP_FRONT,
    SCREE_POSTURE_PITCH_COMP_REAR,
    SCREE_STRAIGHT_COURSE_SCALE,
    STAIR_MISSTEP_AIR_TIME_SCALE_S,
    STAIR_MISSTEP_DOWN_PAIR_PENALTY,
    STAIR_MISSTEP_FRONT_PAIR_PENALTY,
    STAIR_MISSTEP_GUARD_WEIGHT,
    STAIR_MISSTEP_MAX_AIR_TIME_S,
    STAIR_MISSTEP_MAX_PENALTY,
    STAIRS_DOWN_ALT_MAX_AIR_S,
    STAIRS_DOWN_ALT_MAX_ROLL_DEG,
    STAIRS_DOWN_ALT_MIN_AIR_S,
    STAIRS_DOWN_ALT_MIN_DZ_M,
    STAIRS_DOWN_ALT_PAIR_AIR_COOLDOWN_STEPS,
    STAIRS_DOWN_ALT_STEP_WEIGHT,
    STAIRS_DOWN_ALT_TARGET_DZ_M,
    STAIR_NORMAL_REALIGN_PROB,
    STAIR_OBLIQUE_MAX_RAD,
    STAIR_OBLIQUE_SPAWN_PROB,
    STAIR_CROSS_SLOPE_YAW_SPAWN_PROB,
    STAIR_RISER_IMPACT_MAX_PENALTY,
    STAIR_RISER_IMPACT_SCALE_N,
    STAIR_RISER_IMPACT_THRESHOLD_N,
    STAIR_RISER_IMPACT_WEIGHT,
    STAIR_STALL_BOULDER_LOG_SCALE,
    STAIR_STALL_RAMP_DROP_SCALE,
    STAIR_STALL_LATERAL_MIN_VY_MPS,
    STAIR_STALL_LATERAL_SCALE,
    STAIR_STALL_LATERAL_TARGET_RATIO,
    STAIR_STALL_MIN_CMD_MPS,
    STAIR_STALL_PENALTY_WEIGHT,
    STAIR_STALL_SCREE_SCALE,
    STAIR_STALL_SLOPE_PROGRESS_RATIO,
    STAIR_STALL_SLOPE_UP_SCALE,
    STAIR_STALL_STAIRS_DOWN_SCALE,
    STAIR_STALL_STAIRS_UP_SCALE,
    STAIR_STALL_TARGET_PROGRESS_RATIO,
    STAIR_STANDSTILL_AIR_WHEEL_WEIGHT,
    STAIR_STANDSTILL_GRACE_S,
    STAIR_STANDSTILL_HOLD_WEIGHT,
    STAIR_STANDSTILL_LEG_VEL_WEIGHT,
    STAIR_STANDSTILL_MAX_PENALTY,
    STAIR_STANDSTILL_VEL_SCALE_MPS,
    STAIR_STRAIGHT_ALIGN_BONUS_WEIGHT,
    STAIR_STRAIGHT_ALIGN_YAW_STD_RAD,
    STAIR_STRAIGHT_COURSE_WEIGHT,
    STAIR_STRAIGHT_DOWN_ROLL_DEADBAND,
    STAIR_STRAIGHT_DOWN_ROLL_L1_WEIGHT,
    STAIR_STRAIGHT_DOWN_ROLL_WEIGHT,
    STAIR_STRAIGHT_DOWN_SCALE,
    STAIR_STRAIGHT_MAX_PENALTY,
    STAIR_STRAIGHT_ROLL_DEADBAND,
    STAIR_STRAIGHT_ROLL_L1_WEIGHT,
    STAIR_STRAIGHT_ROLL_WEIGHT,
    STAIR_STRAIGHT_VY_DEADBAND_MPS,
    STAIR_STRAIGHT_VY_L1_WEIGHT,
    STAIR_STRAIGHT_VY_WEIGHT,
    STAIR_STRAIGHT_WZ_DEADBAND_RAD_S,
    STAIR_STRAIGHT_WZ_WEIGHT,
    STAIR_STRAIGHT_YAW_DEADBAND_RAD,
    STAIR_STRAIGHT_YAW_L1_WEIGHT,
    STAIR_STRAIGHT_YAW_WEIGHT,
    STAIR_UP_HIP_OUTWARD_L1_EXTRA,
    STAIR_UP_HIP_OUTWARD_L2_EXTRA,
    STAIR_UP_HIP_OUTWARD_MARGIN_RAD,
    STAIR_UPRIGHT_COS_FLOOR,
    STAIR_UPRIGHT_COS_STD,
    STAIR_UPRIGHT_DOWN_LEAD_MAX_LAG_M,
    STAIR_UPRIGHT_DOWN_LEAD_STD_M,
    STAIR_UPRIGHT_DOWN_MAX_LEAD_M,
    STAIR_UPRIGHT_DOWN_MIN_FRONT_H_M,
    STAIR_UPRIGHT_DOWN_MIN_LEG_CALF_RAD,
    STAIR_UPRIGHT_DOWN_MIN_LEG_H_M,
    STAIR_UPRIGHT_DOWN_PITCH_STD_DEG,
    STAIR_UPRIGHT_DOWN_REAR_CALF_STD_RAD,
    STAIR_UPRIGHT_DOWN_REAR_H_STD_M,
    STAIR_UPRIGHT_DOWN_ROLL_STD_DEG,
    STAIR_UPRIGHT_DOWN_TARGET_FRONT_H_M,
    STAIR_UPRIGHT_DOWN_TARGET_PITCH_DEG,
    STAIR_UPRIGHT_DOWN_TARGET_REAR_CALF_RAD,
    STAIR_UPRIGHT_DOWN_TARGET_REAR_H_M,
    STAIR_UPRIGHT_DOWN_TARGET_ROLL_DEG,
    STAIR_UPRIGHT_LAG_SPAN_M,
    STAIR_UPRIGHT_LAG_STD_M,
    STAIR_UPRIGHT_PROGRESS_UP_SCALE,
    STAIR_UPRIGHT_PROGRESS_WEIGHT,
    STAIR_UPRIGHT_ROLL_STD_DEG,
    STAIR_UPRIGHT_TARGET_DOWN_COS,
    STAIR_UPRIGHT_TARGET_LAG_M,
    STAIR_UPRIGHT_TARGET_ROLL_DEG,
    STAIR_UPRIGHT_UP_FRONT_H_STD_M,
    STAIR_POSTURE_DIRECT_DOWN_CALF_SCALE_RAD,
    STAIR_POSTURE_DIRECT_DOWN_LAG_SCALE_M,
    STAIR_POSTURE_DIRECT_DOWN_MIN_REAR_CALF_RAD,
    STAIR_POSTURE_DIRECT_DOWN_MIN_REAR_LAG_M,
    STAIR_POSTURE_DIRECT_DOWN_MIN_REAR_THIGH_RAD,
    STAIR_POSTURE_DIRECT_DOWN_THIGH_SCALE_RAD,
    STAIR_POSTURE_DIRECT_MAX_PENALTY,
    STAIR_POSTURE_DIRECT_UP_CALF_SCALE_RAD,
    STAIR_POSTURE_DIRECT_UP_MAX_REAR_CALF_RAD,
    STAIR_POSTURE_DIRECT_WEIGHT,
    STAIR_UPRIGHT_UP_MAX_REAR_CALF_RAD,
    STAIR_UPRIGHT_UP_REAR_CALF_STD_RAD,
    STAIR_UPRIGHT_UP_TARGET_FRONT_H_M,
    STAIRS_DOWN_EMERGENCY_PITCH_DEG,
    STAIRS_DOWN_ENDO_BRAKE_MAX_PENALTY,
    STAIRS_DOWN_ENDO_BRAKE_MIN_WHEEL_RAD_S,
    STAIRS_DOWN_ENDO_FLIP_TILT_DEG,
    STAIRS_DOWN_IMPACT_SCALE_N,
    STAIRS_DOWN_IMPACT_THRESHOLD_N,
    STAIRS_DOWN_LEG_VEL_SCALE_RAD_S,
    STAIRS_DOWN_MAX_LEG_VEL_RAD_S,
    STAIRS_DOWN_MAX_VZ_MPS,
    STAIRS_DOWN_SOFT_DESCENT_MAX_PENALTY,
    STAIRS_DOWN_SOFT_DESCENT_WEIGHT,
    STAIRS_POSTURE_PITCH_CLAMP_RAD,
    STAIRS_POSTURE_PITCH_COMP_FRONT,
    STAIRS_POSTURE_PITCH_COMP_REAR,
    STEEP_SLOPE_MAX_FRONT_REACH_M,
    STEEP_SLOPE_MAX_REAR_REACH_M,
    STEEP_SLOPE_MIN_LEG_CLR_M,
    STEEP_SLOPE_SPRAWL_GUARD_WEIGHT,
    STEEP_SLOPE_SPRAWL_MAX_PENALTY,
    STEEP_SLOPE_SPRAWL_SCALE_M,
    TERRAIN_BASE_FRICTION,
    TERRAIN_SCHEMA,
    THUNDER_WHEEL_RADIUS_M,
    TRACK_YAW_FLAT_ARC_SCALE,
    TRACK_YAW_STAIR_MOVING_MIN_CMD_RAD_S,
    TRACK_YAW_STAIR_MOVING_SCALE,
    TRACK_YAW_STAIR_PURE_SCALE,
    UNDESIRED_CONTACT_FINAL_UPDATE,
    UNDESIRED_CONTACT_FINAL_WEIGHT,
    UNDESIRED_CONTACT_FORCE_SCALE_N,
    UNDESIRED_CONTACT_MAX_FORCE_PENALTY,
    UNDESIRED_CONTACT_MAX_TOTAL,
    UNDESIRED_CONTACT_SMOOTH_SCALE,
    UNDESIRED_CONTACT_SMOOTH_THRESHOLD_N,
    UNDESIRED_CONTACT_THRESHOLD_N,
    UNDESIRED_CONTACT_WEIGHT,
    URDF_WHEEL_AXIS_SIGNS,
    WHEEL_ACTION_RATE_L2_WEIGHT,
    WHEEL_IMPACT_RATE_FLAT_SCALE,
    WHEEL_IMPACT_RATE_L1_SCALE,
    WHEEL_IMPACT_RATE_MAX_PENALTY,
    WHEEL_IMPACT_RATE_SCALE_N,
    WHEEL_IMPACT_RATE_STAIRS_DOWN_SCALE,
    WHEEL_IMPACT_RATE_STAIRS_UP_SCALE,
    WHEEL_IMPACT_RATE_STAIR_TURN_SCALE,
    WHEEL_IMPACT_RATE_THRESHOLD_N,
    WHEEL_IMPACT_RATE_WEIGHT,
    WHEEL_ROTOR_ARMATURE_KG_M2,
    WHEEL_SLIP_DEADBAND_MPS,
    WHEEL_SLIP_L2_WEIGHT,
    WHEEL_SLIP_SCREE_DEADBAND_MPS,
    WHEEL_SLIP_TURN_DEADBAND_MPS,
    WHEEL_VISCOUS_FRICTION_NMS_RAD,
    YAW_STALL_FLAT_ARC_MAX_DEFICIT,
    YAW_STALL_FLAT_ARC_PROGRESS_RATIO,
    YAW_STALL_FLAT_ARC_SCALE,
    YAW_STALL_FLAT_ARC_WHEEL_DIFF_GAIN,
    YAW_STALL_FLAT_ARC_WHEEL_DIFF_WEIGHT,
    STAIRS_UP_TRACK_CAP_HIGH_MPS,
    STAIRS_UP_TRACK_CAP_LOW_MPS,
    STAIRS_UP_WHEELIE_AIR_PITCH_DEG,
    STAIRS_UP_WHEELIE_GUARD_WEIGHT,
    STAIRS_UP_WHEELIE_MAX_PENALTY,
    STAIR_RISER_SNAG_RECOVERY_WEIGHT,
    STAIRS_UP_WHEELIE_PITCH_DEG,
    WHEEL_TORQUE_SLOPE_STAND_SCALE,
    YAW_STALL_FLAT_HIGH_YAW_SCALE,
    YAW_STALL_FLAT_PURE_SCALE,
    YAW_STALL_FLAT_PURE_WHEEL_DIFF_GAIN,
    YAW_STALL_FLAT_PURE_WHEEL_DIFF_MIN_RAD_S,
    YAW_STALL_FLAT_PURE_WHEEL_DIFF_WEIGHT,
    YAW_STALL_MAX_LIN_CMD_MPS,
    YAW_STALL_MIN_CMD_RAD_S,
    YAW_STALL_PENALTY_WEIGHT,
    YAW_STALL_STAIR_MOVING_SCALE,
    YAW_STALL_STAIR_PROGRESS_RATIO,
    YAW_STALL_STAIR_SCALE,
    YAW_STALL_TARGET_PROGRESS_RATIO,
)
from .scene_cfg import SceneCfg,ActionsCfg,fresh_actions_cfg
from thunder_lab3.tasks.thunder.mdp.observations import policy_frame,critic_frame,NoisyPolicyFrame
from .mdp.randomization import configure_randomization
from thunder_lab3.tasks.thunder.mdp.privileged import LEG_JOINTS,JOINTS,WHEEL_BODIES
from .terrain import (
    ThunderTerrainImporterCfg,
    bounded_boxes_terrain,
    fresh_terrain_cfg,
    gradual_random_grid_terrain,
    terrain_cfg,
)
from .mdp import terms as mdp


LEGS=SceneEntityCfg('robot',joint_names=list(LEG_JOINTS),preserve_order=True)
ALL_ACTUATED=SceneEntityCfg('robot',joint_names=list(JOINTS),preserve_order=True)
HIPS=SceneEntityCfg('robot',joint_names=['fr_hip_joint','fl_hip_joint','rr_hip_joint','rl_hip_joint'],preserve_order=True)
THIGHS=SceneEntityCfg('robot',joint_names=['fr_thigh_joint','fl_thigh_joint','rr_thigh_joint','rl_thigh_joint'],preserve_order=True)
CALVES=SceneEntityCfg('robot',joint_names=['fr_calf_joint','fl_calf_joint','rr_calf_joint','rl_calf_joint'],preserve_order=True)
THIGH_CALF=SceneEntityCfg('robot',joint_names=[j for j in LEG_JOINTS if not j.endswith('_hip_joint')],preserve_order=True)
WHEELS=SceneEntityCfg('robot',joint_names=list(JOINTS[12:]),preserve_order=True)
WHEEL_SLIP_ROBOT=SceneEntityCfg('robot',joint_names=list(JOINTS[12:]),body_names=list(WHEEL_BODIES),preserve_order=True)
OMNI_REF_ROBOT=SceneEntityCfg('robot',joint_names=list(LEG_JOINTS),body_names=list(WHEEL_BODIES),preserve_order=True)
WHEEL_CONTACTS=SceneEntityCfg('contact_forces',body_names=list(WHEEL_BODIES),preserve_order=True)
STAIR_POSTURE_BODIES=SceneEntityCfg('robot',body_names=[
    'fr_hip_link','fl_hip_Link','rr_hip_Link','rl_hip_Link',
    'fr_calf_Link','fl_calf_Link','rr_calf_Link','rl_calf_Link',
    'fr_foot_Link','fl_foot_Link','rr_foot_Link','rl_foot_Link',
],preserve_order=True)
LEG_CONTACTS=SceneEntityCfg('contact_forces',body_names=['.*_(thigh|calf)_Link'])
NONWHEEL_CONTACTS=SceneEntityCfg('contact_forces',body_names=['^(?!.*_foot_Link).*'])


@configclass
class ObservationsCfg:
    @configclass
    class Policy(ObservationGroupCfg):
        frame=ObservationTermCfg(func=policy_frame,history_length=10,flatten_history_dim=True)
        enable_corruption=False
        concatenate_terms=True
    @configclass
    class SingleObs(ObservationGroupCfg):
        frame=ObservationTermCfg(func=policy_frame)
        enable_corruption=False
        concatenate_terms=True
    @configclass
    class Critic(ObservationGroupCfg):
        frame=ObservationTermCfg(func=critic_frame)
        enable_corruption=False
        concatenate_terms=True
    policy=Policy()
    single_obs=SingleObs()
    critic=Critic()


@configclass
class CommandsCfg:
    base_velocity=mdp.ThunderVelocityCommandCfg(asset_name='robot',resampling_time_range=(10.,10.),
        rel_standing_envs=.1,rel_pure_yaw_envs=.1,rel_pure_lateral_envs=.1,heading_command=False,
        rel_heading_envs=0.,debug_vis=False,
        ranges=lab_mdp.UniformVelocityCommandCfg.Ranges(lin_vel_x=(-1.,1.),lin_vel_y=(-1.,1.),ang_vel_z=(-1.5,1.5)))


@configclass
class FreshCommandsCfg:
    base_velocity=ThunderRLGymVelocityCommandCfg(debug_vis=False)


@configclass
class EventsCfg:
    reset_scene=EventTermCfg(func=lab_mdp.reset_scene_to_default,mode='reset')
    reset_root=EventTermCfg(func=mdp.reset_stair_aligned,mode='reset',params={
        'pose_range':{'x':(-.5,.5),'y':(-.5,.5),'z':(0.,.05),'roll':(-.1,.1),'pitch':(-.1,.1),'yaw':(-3.14,3.14)},
        'velocity_range':{key:(0.,0.) for key in ('x','y','z','roll','pitch','yaw')}})


@configclass
class RewardsCfg:
    lin_vel_z_l2=RewardTermCfg(func=mdp.vertical,weight=-2.)
    ang_vel_xy_l2=RewardTermCfg(func=mdp.angular_xy,weight=-.05)
    joint_torques_l2=RewardTermCfg(func=lab_mdp.joint_torques_l2,weight=-3.e-5,params={'asset_cfg':LEGS})
    joint_acc_l2=RewardTermCfg(func=lab_mdp.joint_acc_l2,weight=-1.e-7,params={'asset_cfg':LEGS})
    joint_acc_wheel_l2=RewardTermCfg(func=lab_mdp.joint_acc_l2,weight=-2.5e-10,params={'asset_cfg':WHEELS})
    joint_pos_limits=RewardTermCfg(func=lab_mdp.joint_pos_limits,weight=-5.,params={'asset_cfg':LEGS})
    joint_power=RewardTermCfg(func=mdp.power,weight=-1.e-5,params={'asset_cfg':LEGS})
    wheel_torques_l2=RewardTermCfg(func=lab_mdp.joint_torques_l2,weight=-.0015,params={'asset_cfg':WHEELS})
    wheel_power=RewardTermCfg(func=mdp.power,weight=-3.e-5,params={'asset_cfg':WHEELS})
    stand_still=RewardTermCfg(func=mdp.stand_still,weight=-2.,params={'asset_cfg':LEGS})
    joint_pos_penalty=RewardTermCfg(func=mdp.posture,weight=-1.,params={'asset_cfg':LEGS})
    joint_mirror=RewardTermCfg(func=mdp.diagonal_mirror,weight=-.05)
    action_rate_l2=RewardTermCfg(func=lab_mdp.action_rate_l2,weight=-.01)
    undesired_contacts=RewardTermCfg(func=mdp.nonwheel_contact_cost,weight=-1.,params={'threshold':1.,'sensor_cfg':NONWHEEL_CONTACTS})
    contact_forces=RewardTermCfg(func=lab_mdp.contact_forces,weight=-.01,params={'threshold':450.,'sensor_cfg':WHEEL_CONTACTS})
    touchdown_velocity_l2=RewardTermCfg(func=mdp.TouchdownVelocity,weight=-.2,params={'velocity_threshold':.15,
        'sensor_cfg':WHEEL_CONTACTS,'asset_cfg':SceneEntityCfg('robot',body_names=list(WHEEL_BODIES),preserve_order=True)})
    track_lin_vel_xy_exp=RewardTermCfg(func=mdp.track_xy,weight=3.75)
    track_ang_vel_z_exp=RewardTermCfg(func=mdp.track_yaw,weight=1.875)
    upward=RewardTermCfg(func=mdp.upward,weight=3.)
    feet_contact_without_cmd=RewardTermCfg(func=mdp.feet_contact_without_cmd,weight=.1,params={'sensor_cfg':WHEEL_CONTACTS})
    flat_lateral_ang_vel_l2=RewardTermCfg(func=mdp.lateral_rate,weight=-.02)


@configclass
class FreshRewardsCfg(RewardsCfg):
    # Contact onsets reward bouncing, and diagonal joint signs are not a verified symmetry.
    feet_contact_without_cmd=None
    joint_mirror=None
    # Velocity rewards already gate on uprightness; avoid a large stand-still survival bonus.
    upward=None
    # v0.0.13w slim-down: prune redundant/noise terms covered by action_rate/smoothness, ang_vel_xy,
    # flat_orientation, wheel_torques, regen_barrier, and PureYawTrotRhythm.
    # v0.0.14d restores clipped leg-only joint_acc_l2 + dedicated leg_action_rate_l2 & stance-weighted
    # leg_action_smoothness_l2 to crush 12-25 Hz leg chatter without slowing wheel response.
    ang_vel_xy_l2=RewardTermCfg(func=mdp.terrain_aware_ang_vel_xy_l2,weight=FRESH_ANG_VEL_XY_WEIGHT,
        params={'command_name':'base_velocity',
                'flat_scale':FRESH_ANG_VEL_XY_FLAT_SCALE,
                'flat_only_scale':FRESH_ANG_VEL_XY_FLAT_ONLY_SCALE,
                'shove_tilt_deg':FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
                'stairs_down_scale':FRESH_ANG_VEL_XY_STAIRS_DOWN_SCALE,
                'stairs_up_scale':FRESH_ANG_VEL_XY_STAIRS_UP_SCALE,
                'stair_turn_scale':FRESH_ANG_VEL_XY_STAIR_TURN_SCALE,
                'emergency_pitch_deg':STAIRS_DOWN_EMERGENCY_PITCH_DEG})
    flat_lin_vel_z_l2=RewardTermCfg(func=mdp.flat_lin_vel_z_l2,weight=FRESH_FLAT_LIN_VEL_Z_WEIGHT,
        params={'command_name':'base_velocity','shove_tilt_deg':FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
                'transient_scale':FLAT_LIN_VEL_Z_TRANSIENT_SCALE})
    flat_anti_fling_l2=RewardTermCfg(func=mdp.flat_anti_fling_l2,weight=FLAT_ANTI_FLING_WEIGHT,
        params={'asset_cfg':THIGH_CALF,'wheel_asset_cfg':WHEEL_SLIP_ROBOT,'command_name':'base_velocity',
                'thigh_deadband_rad':FLAT_ANTI_FLING_THIGH_DEADBAND_RAD,
                'calf_deadband_rad':FLAT_ANTI_FLING_CALF_DEADBAND_RAD,
                'calf_up_deadband_rad':FLAT_ANTI_FLING_CALF_UP_DEADBAND_RAD,
                'calf_load_slope':FLAT_ANTI_FLING_CALF_LOAD_SLOPE,
                'scale_rad':FLAT_ANTI_FLING_SCALE_RAD,
                'wheelbase_nom_m':FLAT_ANTI_FLING_WB_NOM_M,
                'wheelbase_deadband_m':FLAT_ANTI_FLING_WB_DEADBAND_M,
                'wheelbase_scale_m':FLAT_ANTI_FLING_WB_SCALE_M,
                'axle_deadband_m':FLAT_ANTI_FLING_AXLE_DEADBAND_M,
                'shear_deadband_m':FLAT_ANTI_FLING_SHEAR_DEADBAND_M,
                'scissor_deadband_m':FLAT_ANTI_FLING_SCISSOR_DEADBAND_M,
                'wheelbase_weight':FLAT_ANTI_FLING_WB_WEIGHT,
                'shear_weight':FLAT_ANTI_FLING_SHEAR_WEIGHT,
                'scissor_weight':FLAT_ANTI_FLING_SCISSOR_WEIGHT,
                'flat_lateral_min_vy':FLAT_ROLLING_LOCK_MAX_VY_MPS,
                'shove_tilt_deg':FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
                'max_penalty':FLAT_ANTI_FLING_MAX_PENALTY})
    joint_acc_l2=RewardTermCfg(func=mdp.clipped_leg_joint_acc_l2,weight=FRESH_LEG_JOINT_ACC_L2_WEIGHT,
        params={'asset_cfg':LEGS,'command_name':'base_velocity',
                'stair_turn_scale':LEG_ACTION_STAIR_TURN_SCALE,
                'flat_scale':LEG_JOINT_ACC_FLAT_SCALE,
                'flat_only_scale':LEG_JOINT_ACC_FLAT_ONLY_SCALE,
                'flat_lateral_min_vy':FLAT_ROLLING_LOCK_MAX_VY_MPS,
                'shove_tilt_deg':FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
                'stairs_down_scale':LEG_JOINT_ACC_STAIRS_DOWN_SCALE,
                'stairs_up_scale':LEG_JOINT_ACC_STAIRS_UP_SCALE,
                'pure_yaw_scale':FLAT_PURE_YAW_SMOOTHNESS_SCALE,
                'flat_lateral_scale':FLAT_LATERAL_SMOOTHNESS_SCALE,
                'max_penalty':FRESH_LEG_JOINT_ACC_MAX_PENALTY})
    joint_acc_wheel_l2=None
    wheel_power=None
    flat_lateral_ang_vel_l2=None
    obstacle_trot_cadence=None
    braking_pitch_roll_rate_l2=RewardTermCfg(func=mdp.braking_pitch_roll_rate_l2,weight=BRAKING_PITCH_ROLL_RATE_L2_WEIGHT,
        params={'command_name':'base_velocity','transient_boost':0.0,
                'flat_only':True,'transient_only':True,
                'shove_tilt_deg':FLAT_ROLLING_LOCK_SHOVE_TILT_DEG})
    wheel_action_rate_l2=None
    leg_torque_barrier_l2=None
    track_lin_vel_xy_exp=RewardTermCfg(func=mdp.track_lin_vel_xy_dual_exp,weight=FRESH_TRACK_LIN_WEIGHT,
        params={'command_name':'base_velocity','std':FRESH_TRACK_LIN_STD,
                'wide_std':FRESH_TRACK_LIN_WIDE_STD,'wide_weight':FRESH_TRACK_LIN_WIDE_WEIGHT,
                'wide_min_cmd':FRESH_TRACK_LIN_WIDE_MIN_CMD_MPS,
                'stairs_up_scale':FRESH_TRACK_LIN_STAIRS_UP_SCALE,
                'stairs_up_cap_low_mps':STAIRS_UP_TRACK_CAP_LOW_MPS,
                'stairs_up_cap_high_mps':STAIRS_UP_TRACK_CAP_HIGH_MPS,
                'flat_brake_power_cap_w':FLAT_BRAKE_POWER_CAP_W,
                'flat_brake_lookahead_s':FLAT_BRAKE_LOOKAHEAD_S})
    track_ang_vel_z_exp=RewardTermCfg(func=mdp.track_ang_vel_z_dual_exp,weight=FRESH_TRACK_YAW_WEIGHT,
        params={'command_name':'base_velocity','std':FRESH_TRACK_YAW_STD,
                'wide_std':FRESH_TRACK_YAW_WIDE_STD,'wide_weight':FRESH_TRACK_YAW_WIDE_WEIGHT,
                'wide_min_cmd':FRESH_TRACK_YAW_WIDE_MIN_CMD_RAD_S,
                'stair_pure_yaw_scale':TRACK_YAW_STAIR_PURE_SCALE,
                'stair_moving_yaw_scale':TRACK_YAW_STAIR_MOVING_SCALE,
                'stair_moving_min_cmd':TRACK_YAW_STAIR_MOVING_MIN_CMD_RAD_S,
                'flat_arc_yaw_scale':TRACK_YAW_FLAT_ARC_SCALE})
    lin_vel_z_l2=RewardTermCfg(func=go2_rewards.lin_vel_z_l2,weight=-2.)
    # Scaled for 49.15 kg Thunder V5 (120 Nm legs, 17 Nm wheels); thigh/calf add 4x straight flat cruise
    # discipline, hips use 8 Nm deadband + 2x flat scale, and flat wheels penalize opposing torque fight.
    joint_torques_l2=RewardTermCfg(func=mdp.terrain_aware_leg_torques_l2,weight=FRESH_JOINT_TORQUES_L2_WEIGHT,
        params={'asset_cfg':THIGH_CALF,'command_name':'base_velocity',
                'flat_straight_scale':FLAT_LEG_TORQUE_STRAIGHT_SCALE,'lateral_std':FRESH_HIP_LATERAL_STD,
                'yaw_straight_std':FLAT_LEG_TORQUE_YAW_STD})
    hip_torque_deadband_l2=RewardTermCfg(func=mdp.hip_torque_deadband_l2,weight=HIP_TORQUE_DEADBAND_WEIGHT,
        params={'asset_cfg':HIPS,'command_name':'base_velocity','deadband_nm':HIP_TORQUE_DEADBAND_NM,
                'lateral_std':FRESH_HIP_LATERAL_STD,'flat_scale':HIP_TORQUE_FLAT_SCALE,
                'non_smooth_scale':HIP_TORQUE_NON_SMOOTH_SCALE,
                'non_smooth_deadband_nm':HIP_TORQUE_NON_SMOOTH_DEADBAND_NM,
                'transient_scale':HIP_TORQUE_TRANSIENT_SCALE,
                'max_penalty':HIP_TORQUE_DEADBAND_MAX_PENALTY})
    wheel_torques_l2=RewardTermCfg(func=mdp.terrain_aware_wheel_torques_l2,weight=FRESH_WHEEL_TORQUES_L2_WEIGHT,
        params={'asset_cfg':WHEELS,'command_name':'base_velocity','slope_stand_scale':WHEEL_TORQUE_SLOPE_STAND_SCALE})
    stairs_up_wheelie_guard_l2=RewardTermCfg(func=mdp.stairs_up_wheelie_guard_l2,weight=STAIRS_UP_WHEELIE_GUARD_WEIGHT,
        params={'asset_cfg':WHEELS,'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N,'axis_signs':URDF_WHEEL_AXIS_SIGNS,
                'pitch_deg':STAIRS_UP_WHEELIE_PITCH_DEG,'air_pitch_deg':STAIRS_UP_WHEELIE_AIR_PITCH_DEG,
                'max_penalty':STAIRS_UP_WHEELIE_MAX_PENALTY})
    stair_riser_snag_recovery_bonus=RewardTermCfg(func=mdp.stair_riser_snag_recovery_bonus,weight=STAIR_RISER_SNAG_RECOVERY_WEIGHT,
        params={'asset_cfg':SceneEntityCfg('robot',body_names=list(WHEEL_BODIES),preserve_order=True),
                'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N})
    flat_wheel_torque_fight_l2=RewardTermCfg(func=mdp.flat_wheel_torque_fight_l2,weight=FLAT_WHEEL_TORQUE_FIGHT_WEIGHT,
        params={'asset_cfg':WHEELS,'command_name':'base_velocity','axis_signs':URDF_WHEEL_AXIS_SIGNS,
                'lateral_std':FRESH_HIP_LATERAL_STD,
                'yaw_straight_std':FLAT_WHEEL_TORQUE_FIGHT_YAW_STD,
                'stand_fight_scale':FLAT_WHEEL_TORQUE_STAND_FIGHT_SCALE,
                'stand_mean_torque_scale':FLAT_WHEEL_TORQUE_STAND_MEAN_SCALE,
                'stand_mean_huber_scale':FLAT_WHEEL_TORQUE_STAND_MEAN_HUBER_SCALE,
                'stand_mean_eps_nm':FLAT_WHEEL_TORQUE_STAND_MEAN_EPS_NM,
                'transient_min_gate':FLAT_WHEEL_TORQUE_FIGHT_TRANSIENT_MIN_GATE})
    joint_power=RewardTermCfg(func=mdp.asymmetric_joint_power,weight=FRESH_JOINT_POWER_WEIGHT,
        params={'asset_cfg':LEGS,'neg_power_scale':FRESH_JOINT_NEG_POWER_SCALE})
    joint_pos_limits=RewardTermCfg(func=lab_mdp.joint_pos_limits,weight=FRESH_JOINT_POS_LIMITS_WEIGHT,params={'asset_cfg':LEGS})
    action_rate_l2=RewardTermCfg(func=go2_rewards.clipped_action_rate_l2,weight=FRESH_ACTION_RATE_L2_WEIGHT,
        params={'max_penalty':20.})
    action_smoothness_l2=RewardTermCfg(func=go2_rewards.clipped_action_smoothness_l2,
        weight=FRESH_ACTION_SMOOTHNESS_L2_WEIGHT,params={'max_penalty':50.})
    leg_action_rate_l2=RewardTermCfg(func=mdp.leg_action_rate_l2,weight=LEG_ACTION_RATE_L2_WEIGHT,
        params={'command_name':'base_velocity','stair_turn_scale':LEG_ACTION_STAIR_TURN_SCALE,
                'flat_scale':LEG_ACTION_RATE_FLAT_SCALE,
                'flat_only_scale':LEG_ACTION_RATE_FLAT_ONLY_SCALE,
                'flat_lateral_min_vy':FLAT_ROLLING_LOCK_MAX_VY_MPS,
                'shove_tilt_deg':FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
                'stairs_down_scale':LEG_ACTION_RATE_STAIRS_DOWN_SCALE,
                'stairs_up_scale':LEG_ACTION_RATE_STAIRS_UP_SCALE,
                'pure_yaw_scale':FLAT_PURE_YAW_SMOOTHNESS_SCALE,
                'flat_lateral_scale':FLAT_LATERAL_SMOOTHNESS_SCALE,
                'max_penalty':LEG_ACTION_RATE_MAX_PENALTY})
    leg_action_smoothness_l2=RewardTermCfg(func=mdp.LegActionSmoothnessL2,weight=LEG_ACTION_SMOOTHNESS_L2_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N,
                'stance_scale':LEG_ACTION_SMOOTHNESS_STANCE_SCALE,
                'stair_turn_scale':LEG_ACTION_STAIR_TURN_SCALE,
                'flat_scale':LEG_ACTION_SMOOTHNESS_FLAT_SCALE,
                'flat_only_scale':LEG_ACTION_SMOOTHNESS_FLAT_ONLY_SCALE,
                'flat_lateral_min_vy':FLAT_ROLLING_LOCK_MAX_VY_MPS,
                'shove_tilt_deg':FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
                'stairs_down_scale':LEG_ACTION_SMOOTHNESS_STAIRS_DOWN_SCALE,
                'stairs_up_scale':LEG_ACTION_STAIRS_UP_SCALE,
                'pure_yaw_scale':FLAT_PURE_YAW_SMOOTHNESS_SCALE,
                'flat_lateral_scale':FLAT_LATERAL_SMOOTHNESS_SCALE,
                'max_penalty':LEG_ACTION_SMOOTHNESS_MAX_PENALTY})
    leg_torque_rate_l2=RewardTermCfg(func=mdp.LegTorqueRateL2,weight=LEG_TORQUE_RATE_L2_WEIGHT,
        params={'asset_cfg':LEGS,'command_name':'base_velocity',
                'stair_turn_scale':LEG_TORQUE_RATE_STAIR_TURN_SCALE,
                'flat_scale':LEG_TORQUE_RATE_FLAT_SCALE,
                'flat_only_scale':LEG_TORQUE_RATE_FLAT_ONLY_SCALE,
                'flat_lateral_min_vy':FLAT_ROLLING_LOCK_MAX_VY_MPS,
                'shove_tilt_deg':FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
                'stairs_down_scale':LEG_TORQUE_RATE_STAIRS_DOWN_SCALE,
                'stairs_up_scale':LEG_TORQUE_RATE_STAIRS_UP_SCALE,
                'pure_yaw_scale':FLAT_PURE_YAW_SMOOTHNESS_SCALE,
                'flat_lateral_scale':FLAT_LATERAL_SMOOTHNESS_SCALE,
                'emergency_pitch_deg':STAIRS_DOWN_EMERGENCY_PITCH_DEG,
                'max_penalty':LEG_TORQUE_RATE_MAX_PENALTY})
    # Wheel impact guard (~2.07x static weight = 1000 N; downhill guarded separately at 450 N) + terrain-gated
    # cat-paw airborne descent, L1+L2 touchdown cushioning & 200 Hz substep impact-rate suppression.
    contact_forces=RewardTermCfg(func=mdp.terrain_aware_contact_forces,weight=-.01,
        params={'threshold':CONTACT_FORCE_THRESHOLD_N,'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity'})
    touchdown_velocity_l2=RewardTermCfg(func=mdp.TouchdownVelocity,weight=FRESH_TOUCHDOWN_VEL_WEIGHT,
        params={'velocity_threshold':FRESH_TOUCHDOWN_VEL_THRESHOLD_MPS,'sensor_cfg':WHEEL_CONTACTS,
                'asset_cfg':SceneEntityCfg('robot',body_names=list(WHEEL_BODIES),preserve_order=True),
                'flat_scale':FRESH_TOUCHDOWN_FLAT_SCALE,
                'stairs_down_scale':FRESH_TOUCHDOWN_STAIRS_DOWN_SCALE,
                'stairs_up_scale':FRESH_TOUCHDOWN_STAIRS_UP_SCALE,
                'stair_turn_scale':FRESH_TOUCHDOWN_STAIR_TURN_SCALE,
                'pure_yaw_scale':FLAT_OMNI_TOUCHDOWN_SCALE,
                'flat_lateral_scale':FLAT_OMNI_TOUCHDOWN_SCALE,
                'command_name':'base_velocity',
                'emergency_pitch_deg':STAIRS_DOWN_EMERGENCY_PITCH_DEG,
                'l1_scale':FRESH_TOUCHDOWN_L1_SCALE,'max_penalty':16.0})
    airborne_wheel_descent_l2=RewardTermCfg(func=mdp.airborne_wheel_descent_l2,weight=AIRBORNE_WHEEL_DESCENT_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,
                'asset_cfg':SceneEntityCfg('robot',body_names=list(WHEEL_BODIES),preserve_order=True),
                'command_name':'base_velocity',
                'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N,
                'flat_vel_threshold':AIRBORNE_WHEEL_DESCENT_FLAT_THRESH_MPS,
                'stairs_down_vel_threshold':AIRBORNE_WHEEL_DESCENT_STAIRS_DOWN_THRESH_MPS,
                'l1_scale':AIRBORNE_WHEEL_DESCENT_L1_SCALE,
                'flat_scale':AIRBORNE_WHEEL_DESCENT_FLAT_SCALE,
                'stairs_down_scale':AIRBORNE_WHEEL_DESCENT_STAIRS_DOWN_SCALE,
                'stairs_up_scale':AIRBORNE_WHEEL_DESCENT_STAIRS_UP_SCALE,
                'stair_turn_scale':AIRBORNE_WHEEL_DESCENT_STAIR_TURN_SCALE,
                'pure_yaw_scale':FLAT_OMNI_TOUCHDOWN_SCALE,
                'flat_lateral_scale':FLAT_OMNI_TOUCHDOWN_SCALE,
                'emergency_pitch_deg':STAIRS_DOWN_EMERGENCY_PITCH_DEG,
                'max_penalty':AIRBORNE_WHEEL_DESCENT_MAX_PENALTY})
    wheel_impact_rate_l2=RewardTermCfg(func=mdp.WheelImpactRateL2,weight=WHEEL_IMPACT_RATE_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'threshold_n':WHEEL_IMPACT_RATE_THRESHOLD_N,'scale_n':WHEEL_IMPACT_RATE_SCALE_N,
                'l1_scale':WHEEL_IMPACT_RATE_L1_SCALE,
                'flat_scale':WHEEL_IMPACT_RATE_FLAT_SCALE,
                'stairs_down_scale':WHEEL_IMPACT_RATE_STAIRS_DOWN_SCALE,
                'stairs_up_scale':WHEEL_IMPACT_RATE_STAIRS_UP_SCALE,
                'stair_turn_scale':WHEEL_IMPACT_RATE_STAIR_TURN_SCALE,
                'pure_yaw_scale':FLAT_OMNI_TOUCHDOWN_SCALE,
                'flat_lateral_scale':FLAT_OMNI_TOUCHDOWN_SCALE,
                'emergency_pitch_deg':STAIRS_DOWN_EMERGENCY_PITCH_DEG,
                'max_penalty':WHEEL_IMPACT_RATE_MAX_PENALTY})
    stairs_down_soft_descent=RewardTermCfg(func=mdp.stairs_down_soft_descent,weight=STAIRS_DOWN_SOFT_DESCENT_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N,
                'impact_threshold_n':STAIRS_DOWN_IMPACT_THRESHOLD_N,'impact_scale_n':STAIRS_DOWN_IMPACT_SCALE_N,
                'max_vz_mps':STAIRS_DOWN_MAX_VZ_MPS,'max_penalty':STAIRS_DOWN_SOFT_DESCENT_MAX_PENALTY,
                'asset_cfg':THIGH_CALF,'max_leg_vel_rad_s':STAIRS_DOWN_MAX_LEG_VEL_RAD_S,
                'leg_vel_scale_rad_s':STAIRS_DOWN_LEG_VEL_SCALE_RAD_S,
                'emergency_pitch_deg':STAIRS_DOWN_EMERGENCY_PITCH_DEG,
                'wheel_asset_cfg':WHEELS,'endo_min_wheel_rad_s':STAIRS_DOWN_ENDO_BRAKE_MIN_WHEEL_RAD_S,
                'endo_max_penalty':STAIRS_DOWN_ENDO_BRAKE_MAX_PENALTY,
                'wheel_axis_signs':URDF_WHEEL_AXIS_SIGNS})
    stair_straight_course_l2=RewardTermCfg(func=mdp.StairStraightCourse,weight=STAIR_STRAIGHT_COURSE_WEIGHT,
        params={'command_name':'base_velocity','yaw_deadband_rad':STAIR_STRAIGHT_YAW_DEADBAND_RAD,
                'roll_deadband':STAIR_STRAIGHT_ROLL_DEADBAND,'roll_l1_weight':STAIR_STRAIGHT_ROLL_L1_WEIGHT,
                'roll_weight':STAIR_STRAIGHT_ROLL_WEIGHT,
                'down_roll_deadband':STAIR_STRAIGHT_DOWN_ROLL_DEADBAND,
                'down_roll_l1_weight':STAIR_STRAIGHT_DOWN_ROLL_L1_WEIGHT,
                'down_roll_weight':STAIR_STRAIGHT_DOWN_ROLL_WEIGHT,
                'emergency_pitch_deg':STAIRS_DOWN_EMERGENCY_PITCH_DEG,
                'yaw_l1_weight':STAIR_STRAIGHT_YAW_L1_WEIGHT,
                'yaw_weight':STAIR_STRAIGHT_YAW_WEIGHT,
                'vy_deadband_mps':STAIR_STRAIGHT_VY_DEADBAND_MPS,'vy_l1_weight':STAIR_STRAIGHT_VY_L1_WEIGHT,
                'vy_weight':STAIR_STRAIGHT_VY_WEIGHT,
                'wz_deadband_rad_s':STAIR_STRAIGHT_WZ_DEADBAND_RAD_S,'wz_weight':STAIR_STRAIGHT_WZ_WEIGHT,
                'normal_realign_prob':STAIR_NORMAL_REALIGN_PROB,'stairs_down_scale':STAIR_STRAIGHT_DOWN_SCALE,
                'flat_scale':FLAT_STRAIGHT_COURSE_SCALE,
                'scree_scale':SCREE_STRAIGHT_COURSE_SCALE,
                'max_penalty':STAIR_STRAIGHT_MAX_PENALTY})
    stair_straight_alignment_bonus=RewardTermCfg(func=mdp.StairStraightAlignmentBonus,
        weight=STAIR_STRAIGHT_ALIGN_BONUS_WEIGHT,
        params={'command_name':'base_velocity','yaw_std_rad':STAIR_STRAIGHT_ALIGN_YAW_STD_RAD})
    stair_riser_impact_l2=RewardTermCfg(func=mdp.stair_riser_impact_l2,weight=STAIR_RISER_IMPACT_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'threshold_n':STAIR_RISER_IMPACT_THRESHOLD_N,
                'scale_n':STAIR_RISER_IMPACT_SCALE_N,'max_penalty':STAIR_RISER_IMPACT_MAX_PENALTY})
    # 25 N threshold + bounded force-proportional impulse on stairs/rough/curbs; tightened 10 N x 2x on flat/slopes/crossfall.
    undesired_contacts=RewardTermCfg(func=mdp.terrain_aware_undesired_contacts,weight=UNDESIRED_CONTACT_WEIGHT,
        params={'threshold':UNDESIRED_CONTACT_THRESHOLD_N,'sensor_cfg':NONWHEEL_CONTACTS,
                'smooth_threshold':UNDESIRED_CONTACT_SMOOTH_THRESHOLD_N,'smooth_scale':UNDESIRED_CONTACT_SMOOTH_SCALE,
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS + mdp.CROSSFALL_TERRAINS,
                'force_scale':UNDESIRED_CONTACT_FORCE_SCALE_N,'max_force_penalty':UNDESIRED_CONTACT_MAX_FORCE_PENALTY,
                'max_total_penalty':UNDESIRED_CONTACT_MAX_TOTAL})
    # Replace the old whole-leg posture costs instead of stacking both objectives.
    stand_still=None
    joint_pos_penalty=None
    # All-terrain hip anti-splay/anti-pinch centered on vertical 0.0 rad (1.5x inward, Gaussian lateral relaxation).
    hip_pos_penalty_l1=RewardTermCfg(func=mdp.hip_deviation_l1,weight=FRESH_HIP_POS_PENALTY_WEIGHT,
        params={'command_name':'base_velocity','asset_cfg':HIPS,
                'straight_scale':FRESH_HIP_STRAIGHT_SCALE,'tuck_target_rad':FRESH_HIP_TUCK_TARGET_RAD,
                'deadband_rad':FRESH_HIP_DEADBAND_RAD,
                'lateral_std':FRESH_HIP_LATERAL_STD,'l2_scale':FRESH_HIP_L2_SCALE,
                'outward_l1_scale':FRESH_HIP_OUTWARD_L1_SCALE,'outward_l2_scale':FRESH_HIP_OUTWARD_L2_SCALE,
                'over_inward_rad':FRESH_HIP_OVER_INWARD_RAD,'over_inward_l2_scale':FRESH_HIP_OVER_INWARD_L2_SCALE,
                'stair_yaw_wall_scale':FRESH_HIP_STAIR_YAW_WALL_SCALE,
                'stair_yaw_scale':FRESH_HIP_STAIR_YAW_SCALE,
                'lateral_wall_scale':FRESH_HIP_LATERAL_WALL_SCALE,
                'lateral_hip_scale':FRESH_HIP_LATERAL_SCALE,
                'flat_move_outward_l1_extra':FLAT_MOVE_HIP_OUTWARD_L1_EXTRA,
                'flat_move_outward_l2_extra':FLAT_MOVE_HIP_OUTWARD_L2_EXTRA,
                'flat_move_min_speed_mps':FLAT_MOVE_HIP_MIN_SPEED_MPS,
                'flat_move_outward_margin_rad':FLAT_MOVE_HIP_OUTWARD_MARGIN_RAD,
                'flat_move_front_outward_scale':FLAT_MOVE_HIP_FRONT_OUTWARD_SCALE,
                'flat_move_rear_outward_scale':FLAT_MOVE_HIP_REAR_OUTWARD_SCALE,
                'flat_move_max_vy_mps':FLAT_ROLLING_LOCK_MAX_VY_MPS,
                'flat_pure_yaw_outward_scale':FLAT_PURE_YAW_HIP_OUTWARD_SCALE,
                'flat_pure_yaw_outward_margin_rad':FLAT_PURE_YAW_HIP_OUTWARD_MARGIN_RAD,
                'stair_up_outward_l1_extra':STAIR_UP_HIP_OUTWARD_L1_EXTRA,
                'stair_up_outward_l2_extra':STAIR_UP_HIP_OUTWARD_L2_EXTRA,
                'stair_up_outward_margin_rad':STAIR_UP_HIP_OUTWARD_MARGIN_RAD,
                'flat_highspeed_min_scale':FLAT_HIGHSPEED_HIP_MIN_SCALE})
    # Deadbanded anti-rearing & roll guard: free up to 48 deg pitch / 10 deg roll (38 deg during mid-stair yaw turns).
    excess_tilt_l2=RewardTermCfg(func=mdp.excess_tilt_l2,weight=FRESH_EXCESS_TILT_WEIGHT,
        params={'max_pitch_deg':FRESH_MAX_PITCH_DEG,'max_roll_deg':FRESH_MAX_ROLL_DEG,
                'stair_yaw_max_roll_deg':FRESH_STAIR_YAW_MAX_ROLL_DEG,
                'stair_lat_max_roll_deg':FRESH_STAIR_LATERAL_MAX_ROLL_DEG,
                'command_name':'base_velocity'})
    # Flat-only gimbal body levelness (L2 + deadbanded L1 above 0.5 deg, auto-released >16 deg shove; 0 on slopes/steps).
    flat_orientation_l2=RewardTermCfg(func=mdp.flat_orientation_l2,weight=FRESH_FLAT_ORIENTATION_L2_WEIGHT,
        params={'l1_scale':FRESH_FLAT_ORIENTATION_L1_SCALE,
                'deadband_rad':FRESH_FLAT_ORIENTATION_DEADBAND_RAD,
                'shove_tilt_deg':FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
                'command_name':'base_velocity',
                'stand_level_scale':FLAT_ORIENTATION_STAND_LEVEL_SCALE})
    joint_pos_penalty_l1=RewardTermCfg(func=mdp.flat_rolling_posture_l1,weight=FRESH_JOINT_POS_PENALTY_WEIGHT,
        params={'command_name':'base_velocity','asset_cfg':SceneEntityCfg('robot',joint_names=['.*_(thigh|calf)_joint']),
                'flat_moving_scale':FRESH_FLAT_POSTURE_SCALE,'stand_still_scale':FRESH_STAND_STILL_POSTURE_SCALE,
                'slope_scale':FRESH_SLOPE_POSTURE_SCALE,'stairs_down_scale':FRESH_STAIRS_DOWN_POSTURE_SCALE,
                'stairs_up_scale':FRESH_STAIRS_UP_POSTURE_SCALE,
                'l2_scale':FRESH_POSTURE_L2_SCALE,'pure_yaw_scale':FRESH_PURE_YAW_POSTURE_SCALE,
                'flat_lateral_scale':FRESH_FLAT_LATERAL_POSTURE_SCALE,
                'arc_turn_scale':FLAT_ARC_TURN_POSTURE_SCALE,
                'flat_shove_tilt_deg':FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
                'flat_highspeed_scale':FRESH_FLAT_HIGHSPEED_POSTURE_SCALE,
                'stairs_pitch_comp_front':STAIRS_POSTURE_PITCH_COMP_FRONT,
                'stairs_pitch_comp_rear':STAIRS_POSTURE_PITCH_COMP_REAR,
                'stairs_pitch_clamp_rad':STAIRS_POSTURE_PITCH_CLAMP_RAD,
                'scree_scale':FRESH_SCREE_POSTURE_SCALE,
                'scree_pitch_comp_front':SCREE_POSTURE_PITCH_COMP_FRONT,
                'scree_pitch_comp_rear':SCREE_POSTURE_PITCH_COMP_REAR,
                'slope_pitch_comp_front':SLOPE_POSTURE_PITCH_COMP_FRONT,
                'slope_pitch_comp_rear':SLOPE_POSTURE_PITCH_COMP_REAR,
                'slope_pitch_clamp_rad':SLOPE_POSTURE_PITCH_CLAMP_RAD,
                'flat_transient_scale':FLAT_TRANSIENT_POSTURE_SCALE,
                'emergency_pitch_deg':STAIRS_DOWN_EMERGENCY_PITCH_DEG})
    smooth_leg_symmetry_l2=RewardTermCfg(func=mdp.smooth_leg_symmetry_l2,weight=FRESH_SMOOTH_SYMMETRY_WEIGHT,
        params={'command_name':'base_velocity','asset_cfg':LEGS,'lateral_std':FRESH_SMOOTH_SYMMETRY_LAT_STD,
                'stairs_down_scale':FRESH_STAIRS_DOWN_SYMMETRY_SCALE,
                'stairs_up_scale':FRESH_STAIRS_UP_SYMMETRY_SCALE,
                'scree_scale':FRESH_SCREE_SYMMETRY_SCALE,
                'pure_yaw_min_gate':FRESH_SMOOTH_SYMMETRY_PURE_YAW_FLOOR,
                'pure_yaw_diag_scale':FRESH_SMOOTH_SYMMETRY_PURE_YAW_DIAG_SCALE,
                'lateral_diag_scale':FRESH_SMOOTH_SYMMETRY_LATERAL_DIAG_SCALE,
                'flat_highspeed_min_gate':FRESH_SMOOTH_SYMMETRY_HIGHSPEED_FLOOR,
                'l1_scale':FRESH_SMOOTH_SYMMETRY_L1_SCALE})
    flat_straight_diag_balance_l2=RewardTermCfg(func=mdp.flat_straight_diag_balance_l2,
        weight=FLAT_STRAIGHT_DIAG_BALANCE_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'asset_cfg':CALVES,'wheel_asset_cfg':WHEELS,'command_name':'base_velocity',
                'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N,
                'force_deadband_n':FLAT_DIAG_FORCE_DEADBAND_N,
                'force_scale_n':FLAT_DIAG_FORCE_SCALE_N,
                'action_deadband':FLAT_DIAG_ACTION_DEADBAND,
                'action_weight':FLAT_DIAG_ACTION_WEIGHT,
                'max_calf_rad':FLAT_DIAG_MAX_CALF_RAD,
                'max_calf_weight':FLAT_DIAG_MAX_CALF_WEIGHT,
                'stand_anchor_load_slope':FLAT_DIAG_STAND_ANCHOR_LOAD_SLOPE,
                'stand_anchor_deadband_rad':FLAT_DIAG_STAND_ANCHOR_DEADBAND_RAD,
                'stand_calf_bowl_weight':FLAT_DIAG_STAND_CALF_BOWL_WEIGHT,
                'stand_wheel_action_weight':FLAT_DIAG_STAND_WHEEL_ACTION_WEIGHT,
                'stand_wheel_mean_action_weight':FLAT_DIAG_STAND_WHEEL_MEAN_ACTION_WEIGHT,
                'stand_creep_vel_weight':FLAT_DIAG_STAND_CREEP_VEL_WEIGHT,
                'stand_creep_vel_scale_mps':FLAT_DIAG_STAND_CREEP_VEL_SCALE_MPS,
                'wheel_axis_signs':URDF_WHEEL_AXIS_SIGNS,
                'stand_force_scale':FLAT_DIAG_STAND_FORCE_SCALE,
                'stand_force_knee':FLAT_DIAG_STAND_FORCE_KNEE,
                'stand_max_penalty':FLAT_DIAG_STAND_MAX_PENALTY,
                'flat_lateral_min_vy':FLAT_ROLLING_LOCK_MAX_VY_MPS,
                'shove_tilt_deg':FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
                'max_penalty':FLAT_DIAG_BALANCE_MAX_PENALTY})
    flat_stand_anchor_drift=RewardTermCfg(func=mdp.FlatStandAnchorDrift,
        weight=FLAT_STAND_ANCHOR_DRIFT_WEIGHT,
        params={'command_name':'base_velocity',
                'pos_eps_m':FLAT_STAND_ANCHOR_POS_EPS_M,
                'pos_scale_m':FLAT_STAND_ANCHOR_POS_SCALE_M,
                'yaw_weight':FLAT_STAND_ANCHOR_YAW_WEIGHT,
                'settle_s':FLAT_STAND_ANCHOR_SETTLE_S,
                'shove_tilt_deg':FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
                'slope_shove_tilt_deg':FLAT_STAND_ANCHOR_SLOPE_SHOVE_TILT_DEG,
                'slope_scale':FLAT_STAND_ANCHOR_SLOPE_SCALE,
                'slope_pos_scale_m':FLAT_STAND_ANCHOR_SLOPE_POS_SCALE_M,
                'max_penalty':FLAT_STAND_ANCHOR_MAX_PENALTY})
    steep_slope_sprawl_guard_l2=RewardTermCfg(func=mdp.steep_slope_sprawl_guard_l2,
        weight=STEEP_SLOPE_SPRAWL_GUARD_WEIGHT,
        params={'asset_cfg':STAIR_POSTURE_BODIES,'command_name':'base_velocity',
                'max_front_reach_m':STEEP_SLOPE_MAX_FRONT_REACH_M,
                'max_rear_reach_m':STEEP_SLOPE_MAX_REAR_REACH_M,
                'min_leg_clr_m':STEEP_SLOPE_MIN_LEG_CLR_M,
                'scale_m':STEEP_SLOPE_SPRAWL_SCALE_M,
                'max_penalty':STEEP_SLOPE_SPRAWL_MAX_PENALTY,
                'hf_slope_min_leg_clr_m':STEEP_SLOPE_HF_MIN_LEG_CLR_M})
    leg_joint_vel_l2=RewardTermCfg(func=mdp.smooth_terrain_leg_vel_l2,weight=FRESH_LEG_JOINT_VEL_L2_WEIGHT,
        params={'asset_cfg':LEGS,'smooth_scale':FRESH_SMOOTH_LEG_VEL_SCALE,
                'flat_only_scale':FRESH_FLAT_ONLY_LEG_VEL_SCALE,
                'flat_lateral_min_vy':FLAT_ROLLING_LOCK_MAX_VY_MPS,
                'flat_lateral_scale':FRESH_FLAT_LATERAL_LEG_VEL_SCALE,
                'flat_transient_scale':FLAT_TRANSIENT_LEG_VEL_SCALE,
                'shove_tilt_deg':FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
                'command_name':'base_velocity','pure_yaw_scale':FRESH_PURE_YAW_LEG_VEL_SCALE})
    smooth_wheel_airborne=RewardTermCfg(func=mdp.smooth_terrain_wheel_airborne,weight=FRESH_SMOOTH_WHEEL_AIR_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N,
                'slope_scale':FRESH_SLOPE_WHEEL_AIR_SCALE,'stairs_down_scale':FRESH_STAIRS_DOWN_WHEEL_AIR_SCALE,
                'crossfall_scale':FRESH_CROSSFALL_WHEEL_AIR_SCALE,
                'command_name':'base_velocity','pure_yaw_allow_air_wheels':FRESH_PURE_YAW_ALLOW_AIR_WHEELS,
                'lateral_allow_air_wheels':FRESH_FLAT_LATERAL_ALLOW_AIR_WHEELS,
                'flat_arc_allow_air_wheels':FRESH_FLAT_ARC_ALLOW_AIR_WHEELS,
                'flat_stand_scale':FLAT_STAND_WHEEL_AIR_SCALE,
                'flat_stand_vel_std':FLAT_STAND_WHEEL_AIR_VEL_STD})
    pure_yaw_trot_rhythm=RewardTermCfg(func=mdp.PureYawTrotRhythm,weight=PURE_YAW_TROT_RHYTHM_WEIGHT,
        params={'asset_cfg':WHEEL_SLIP_ROBOT,'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N,'min_yaw_cmd':PURE_YAW_MIN_CMD_RAD_S,
                'max_lin_cmd':PURE_YAW_MAX_LIN_CMD_MPS,'target_air_time_s':PURE_YAW_TARGET_AIR_TIME_S,
                'air_time_half_width_s':PURE_YAW_AIR_TIME_HALF_WIDTH_S,'target_lift_m':PURE_YAW_TARGET_LIFT_M,
                'stair_min_wz':PURE_YAW_STAIR_MIN_WZ_RAD_S,'stair_scale':PURE_YAW_STAIR_SCALE,
                'slope_scale':PURE_YAW_SLOPE_SCALE,
                'stair_target_lift_m':PURE_YAW_STAIR_TARGET_LIFT_M,
                'stair_max_lift_m':PURE_YAW_STAIR_MAX_LIFT_M,
                'stair_moving_scale':PURE_YAW_STAIR_MOVING_SCALE,
                'stair_lat_scale':PURE_YAW_STAIR_LATERAL_SCALE,
                'lateral_scale':OMNI_TROT_LATERAL_SCALE,
                'min_lat_cmd':OMNI_TROT_MIN_VY_MPS,
                'min_freq_hz':OMNI_TROT_MIN_FREQ_HZ,
                'max_freq_hz':OMNI_TROT_MAX_FREQ_HZ,
                'min_duty':OMNI_TROT_MIN_DUTY,
                'max_duty':OMNI_TROT_MAX_DUTY,
                'min_lift_m':OMNI_TROT_MIN_LIFT_M,
                'max_lift_m':OMNI_TROT_MAX_LIFT_M,
                'lift_cap_m':OMNI_TROT_LIFT_CAP_M,
                'period_std_frac':OMNI_TROT_PERIOD_STD_FRAC,
                'phase_std_frac':OMNI_TROT_PHASE_STD_FRAC,
                'pair_sync_max_s':OMNI_TROT_PAIR_SYNC_MAX_S,
                'over_freq_penalty':OMNI_TROT_OVER_FREQ_PENALTY})
    omni_bad_gait_penalty_l2=RewardTermCfg(func=mdp.omni_bad_gait_penalty_l2,weight=OMNI_BAD_GAIT_PENALTY_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N,
                'min_vy_mps':OMNI_TROT_MIN_VY_MPS,
                'shove_tilt_deg':FLAT_ROLLING_LOCK_SHOVE_TILT_DEG})
    omni_kinematic_ref_track=RewardTermCfg(func=mdp.OmniKinematicRefTrack,weight=OMNI_REF_TRACK_WEIGHT,
        params={'asset_cfg':OMNI_REF_ROBOT,'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N,
                'min_vy_mps':OMNI_TROT_MIN_VY_MPS,
                'min_yaw_cmd':PURE_YAW_MIN_CMD_RAD_S,
                'max_lin_cmd':PURE_YAW_MAX_LIN_CMD_MPS,
                'min_freq_hz':OMNI_TROT_MIN_FREQ_HZ,
                'max_freq_hz':OMNI_TROT_MAX_FREQ_HZ,
                'min_duty':OMNI_TROT_MIN_DUTY,
                'max_duty':OMNI_TROT_MAX_DUTY,
                'min_lift_m':OMNI_TROT_MIN_LIFT_M,
                'max_lift_m':OMNI_TROT_MAX_LIFT_M,
                'pll_gain':OMNI_REF_TRACK_PLL_GAIN,
                'pll_max_err':OMNI_REF_TRACK_PLL_MAX_ERR,
                'contact_grace':OMNI_REF_TRACK_CONTACT_GRACE,
                'lift_std_m':OMNI_REF_TRACK_LIFT_STD_M,
                'joint_std_rad':OMNI_REF_TRACK_JOINT_STD_RAD,
                'shove_tilt_deg':FLAT_ROLLING_LOCK_SHOVE_TILT_DEG})
    obstacle_stride_clearance=RewardTermCfg(func=mdp.obstacle_stride_clearance,weight=FRESH_OBSTACLE_STRIDE_WEIGHT,
        params={'command_name':'base_velocity','sensor_cfg':WHEEL_CONTACTS,
                'min_air_time':FRESH_OBSTACLE_STRIDE_MIN_S,'max_air_time':FRESH_OBSTACLE_STRIDE_MAX_S})
    wheel_slip_l2=RewardTermCfg(func=mdp.wheel_slip_l2,weight=WHEEL_SLIP_L2_WEIGHT,
        params={'asset_cfg':WHEEL_SLIP_ROBOT,'sensor_cfg':WHEEL_CONTACTS,
                'wheel_radius':THUNDER_WHEEL_RADIUS_M,'axis_signs':URDF_WHEEL_AXIS_SIGNS,
                'deadband':WHEEL_SLIP_DEADBAND_MPS,'scree_deadband':WHEEL_SLIP_SCREE_DEADBAND_MPS,
                'turn_deadband':WHEEL_SLIP_TURN_DEADBAND_MPS,'command_name':'base_velocity',
                'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N})
    airborne_wheel_spin_l2=RewardTermCfg(func=mdp.airborne_wheel_spin_l2,weight=AIRBORNE_WHEEL_SPIN_L2_WEIGHT,
        params={'asset_cfg':WHEELS,'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'wheel_radius':THUNDER_WHEEL_RADIUS_M,'margin_mps':AIRBORNE_WHEEL_SPIN_MARGIN_MPS,
                'yaw_lever_m':AIRBORNE_WHEEL_SPIN_YAW_LEVER_M,'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N,
                'max_penalty':AIRBORNE_WHEEL_SPIN_MAX_PENALTY})
    stair_stall_penalty_l2=RewardTermCfg(func=mdp.stair_stall_penalty_l2,weight=STAIR_STALL_PENALTY_WEIGHT,
        params={'command_name':'base_velocity','min_cmd_mps':STAIR_STALL_MIN_CMD_MPS,
                'target_progress_ratio':STAIR_STALL_TARGET_PROGRESS_RATIO,
                'stairs_up_scale':STAIR_STALL_STAIRS_UP_SCALE,
                'stairs_down_scale':STAIR_STALL_STAIRS_DOWN_SCALE,
                'scree_scale':STAIR_STALL_SCREE_SCALE,
                'slope_up_scale':STAIR_STALL_SLOPE_UP_SCALE,
                'boulder_log_scale':STAIR_STALL_BOULDER_LOG_SCALE,
                'ramp_drop_scale':STAIR_STALL_RAMP_DROP_SCALE,
                'slope_target_progress_ratio':STAIR_STALL_SLOPE_PROGRESS_RATIO,
                'lateral_min_vy_mps':STAIR_STALL_LATERAL_MIN_VY_MPS,
                'lateral_target_ratio':STAIR_STALL_LATERAL_TARGET_RATIO,
                'lateral_scale':STAIR_STALL_LATERAL_SCALE})
    stair_standstill_hold_l2=RewardTermCfg(func=mdp.stair_standstill_hold_l2,weight=STAIR_STANDSTILL_HOLD_WEIGHT,
        params={'asset_cfg':LEGS,'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N,
                'vel_scale_mps':STAIR_STANDSTILL_VEL_SCALE_MPS,
                'air_wheel_weight':STAIR_STANDSTILL_AIR_WHEEL_WEIGHT,
                'leg_vel_weight':STAIR_STANDSTILL_LEG_VEL_WEIGHT,
                'transient_grace_s':STAIR_STANDSTILL_GRACE_S,
                'max_penalty':STAIR_STANDSTILL_MAX_PENALTY})
    stair_misstep_guard_l2=RewardTermCfg(func=mdp.stair_misstep_guard_l2,weight=STAIR_MISSTEP_GUARD_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N,
                'max_air_time_s':STAIR_MISSTEP_MAX_AIR_TIME_S,
                'air_time_scale_s':STAIR_MISSTEP_AIR_TIME_SCALE_S,
                'front_pair_penalty':STAIR_MISSTEP_FRONT_PAIR_PENALTY,
                'down_pair_penalty':STAIR_MISSTEP_DOWN_PAIR_PENALTY,
                'emergency_pitch_deg':STAIRS_DOWN_EMERGENCY_PITCH_DEG,
                'max_penalty':STAIR_MISSTEP_MAX_PENALTY})
    stairs_down_alternating_step=RewardTermCfg(func=mdp.StairsDownAlternatingStep,weight=STAIRS_DOWN_ALT_STEP_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'asset_cfg':WHEEL_SLIP_ROBOT,'command_name':'base_velocity',
                'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N,
                'min_air_s':STAIRS_DOWN_ALT_MIN_AIR_S,
                'max_air_s':STAIRS_DOWN_ALT_MAX_AIR_S,
                'pair_air_cooldown_steps':STAIRS_DOWN_ALT_PAIR_AIR_COOLDOWN_STEPS,
                'min_dz_m':STAIRS_DOWN_ALT_MIN_DZ_M,
                'target_dz_m':STAIRS_DOWN_ALT_TARGET_DZ_M,
                'max_roll_deg':STAIRS_DOWN_ALT_MAX_ROLL_DEG})
    yaw_stall_penalty_l2=RewardTermCfg(func=mdp.yaw_stall_penalty_l2,weight=YAW_STALL_PENALTY_WEIGHT,
        params={'command_name':'base_velocity','min_yaw_cmd':YAW_STALL_MIN_CMD_RAD_S,
                'max_lin_cmd':YAW_STALL_MAX_LIN_CMD_MPS,
                'target_progress_ratio':YAW_STALL_TARGET_PROGRESS_RATIO,
                'flat_pure_scale':YAW_STALL_FLAT_PURE_SCALE,
                'flat_pure_wheel_diff_weight':YAW_STALL_FLAT_PURE_WHEEL_DIFF_WEIGHT,
                'flat_pure_wheel_diff_min':YAW_STALL_FLAT_PURE_WHEEL_DIFF_MIN_RAD_S,
                'flat_pure_wheel_diff_gain':YAW_STALL_FLAT_PURE_WHEEL_DIFF_GAIN,
                'flat_high_yaw_scale':YAW_STALL_FLAT_HIGH_YAW_SCALE,
                'stair_scale':YAW_STALL_STAIR_SCALE,
                'stair_target_progress_ratio':YAW_STALL_STAIR_PROGRESS_RATIO,
                'stair_moving_scale':YAW_STALL_STAIR_MOVING_SCALE,
                'flat_arc_scale':YAW_STALL_FLAT_ARC_SCALE,
                'flat_arc_progress_ratio':YAW_STALL_FLAT_ARC_PROGRESS_RATIO,
                'flat_arc_max_deficit':YAW_STALL_FLAT_ARC_MAX_DEFICIT,
                'flat_arc_wheel_diff_weight':YAW_STALL_FLAT_ARC_WHEEL_DIFF_WEIGHT,
                'flat_arc_wheel_diff_gain':YAW_STALL_FLAT_ARC_WHEEL_DIFF_GAIN,
                'wheel_axis_signs':URDF_WHEEL_AXIS_SIGNS})
    flat_vel_stall_penalty_l2=RewardTermCfg(func=mdp.flat_vel_stall_penalty_l2,weight=FLAT_VEL_STALL_PENALTY_WEIGHT,
        params={'command_name':'base_velocity',
                'min_vy_mps':FLAT_VEL_STALL_MIN_VY_MPS,
                'vy_progress_ratio':FLAT_VEL_STALL_VY_PROGRESS_RATIO,
                'min_vx_mps':FLAT_VEL_STALL_MIN_VX_MPS,
                'vx_progress_ratio':FLAT_VEL_STALL_VX_PROGRESS_RATIO,
                'vx_transient_grace_s':FLAT_VEL_STALL_VX_GRACE_S,
                'vx_scale':FLAT_VEL_STALL_VX_SCALE,
                'vx_wheel_boost_weight':FLAT_VEL_STALL_VX_WHEEL_BOOST_WEIGHT,
                'vx_wheel_boost_margin_rad_s':FLAT_VEL_STALL_VX_WHEEL_BOOST_MARGIN_RAD_S,
                'wheel_axis_signs':URDF_WHEEL_AXIS_SIGNS,
                'max_penalty':FLAT_VEL_STALL_MAX_PENALTY})
    regen_bus_power_barrier_l2=RewardTermCfg(func=mdp.regen_bus_power_barrier_l2,weight=REGEN_POWER_BARRIER_WEIGHT,
        params={'asset_cfg':ALL_ACTUATED,'total_threshold_w':REGEN_BUS_POWER_THRESHOLD_W,
                'total_scale_w':REGEN_BUS_POWER_SCALE_W,'joint_threshold_w':REGEN_JOINT_POWER_THRESHOLD_W,
                'joint_scale_w':REGEN_JOINT_POWER_SCALE_W,
                'stairs_down_total_threshold_w':REGEN_STAIRS_DOWN_BUS_THRESHOLD_W,
                'stairs_down_joint_threshold_w':REGEN_STAIRS_DOWN_JOINT_THRESHOLD_W,
                'linear_knee':REGEN_POWER_BARRIER_LINEAR_KNEE,
                'max_penalty':REGEN_POWER_BARRIER_MAX_PENALTY,
                'stairs_down_transient_scale':REGEN_STAIRS_DOWN_TRANSIENT_SCALE,
                'stairs_down_terrain_scale':REGEN_STAIRS_DOWN_TERRAIN_SCALE,
                'stairs_down_ovp_threshold_w':REGEN_STAIRS_DOWN_OVP_THRESHOLD_W,
                'stair_turn_scale':REGEN_STAIR_TURN_SCALE,
                'ovp_bus_threshold_w':REGEN_OVP_BUS_THRESHOLD_W,
                'ovp_bus_scale_w':REGEN_OVP_BUS_SCALE_W,
                'ovp_bus_weight':REGEN_OVP_BUS_WEIGHT,
                'emergency_pitch_deg':STAIRS_DOWN_EMERGENCY_PITCH_DEG,
                'slope_total_threshold_w':REGEN_SLOPE_BUS_THRESHOLD_W,
                'slope_joint_threshold_w':REGEN_SLOPE_JOINT_THRESHOLD_W,
                'slope_ovp_threshold_w':REGEN_SLOPE_OVP_THRESHOLD_W,
                'flat_total_threshold_w':REGEN_FLAT_BUS_THRESHOLD_W,
                'flat_total_scale_w':REGEN_FLAT_BUS_SCALE_W,
                'flat_joint_threshold_w':REGEN_FLAT_JOINT_THRESHOLD_W,
                'flat_joint_scale_w':REGEN_FLAT_JOINT_SCALE_W,
                'flat_ovp_threshold_w':REGEN_FLAT_OVP_THRESHOLD_W,
                'flat_ovp_scale_w':REGEN_FLAT_OVP_SCALE_W,
                'flat_ovp_weight':REGEN_FLAT_OVP_WEIGHT})
    knee_collapse_guard_l2=RewardTermCfg(func=mdp.knee_collapse_guard_l2,weight=KNEE_COLLAPSE_GUARD_L2_WEIGHT,
        params={'asset_cfg':CALVES,'thigh_asset_cfg':THIGHS,'min_calf_rad':KNEE_COLLAPSE_MIN_CALF_RAD,
                'max_calf_rad':KNEE_COLLAPSE_MAX_CALF_RAD,
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS + mdp.CROSSFALL_TERRAINS,
                'command_name':'base_velocity','pure_yaw_min_calf_rad':KNEE_COLLAPSE_PURE_YAW_MIN_CALF_RAD,
                'lateral_min_calf_rad':KNEE_COLLAPSE_LATERAL_MIN_CALF_RAD,
                'stairs_down_trailing_min_calf_rad':KNEE_COLLAPSE_STAIRS_DOWN_TRAILING_MIN_CALF_RAD,
                'stairs_down_leading_min_calf_rad':KNEE_COLLAPSE_STAIRS_DOWN_LEADING_MIN_CALF_RAD,
                'stairs_down_trailing_thigh_margin_rad':KNEE_COLLAPSE_STAIRS_DOWN_TRAILING_THIGH_MARGIN_RAD,
                'stairs_down_scale':KNEE_COLLAPSE_STAIRS_DOWN_SCALE,
                'stairs_down_crash_min_calf_rad':KNEE_COLLAPSE_STAIRS_DOWN_CRASH_MIN_CALF_RAD,
                'stairs_up_min_calf_rad':KNEE_COLLAPSE_STAIRS_UP_MIN_CALF_RAD,
                'stairs_up_scale':KNEE_COLLAPSE_STAIRS_UP_SCALE,
                'steep_slope_min_calf_rad':KNEE_COLLAPSE_STEEP_SLOPE_MIN_CALF_RAD,
                'scree_min_calf_rad':KNEE_COLLAPSE_SCREE_MIN_CALF_RAD,
                'scree_scale':KNEE_COLLAPSE_SCREE_SCALE,
                'emergency_pitch_deg':STAIRS_DOWN_EMERGENCY_PITCH_DEG})
    stair_upright_progress_bonus=RewardTermCfg(func=mdp.stair_upright_progress_bonus,weight=STAIR_UPRIGHT_PROGRESS_WEIGHT,
        params={'asset_cfg':STAIR_POSTURE_BODIES,'command_name':'base_velocity',
                'up_scale':STAIR_UPRIGHT_PROGRESS_UP_SCALE,
                'target_down_cos':STAIR_UPRIGHT_TARGET_DOWN_COS,
                'cos_std':STAIR_UPRIGHT_COS_STD,
                'cos_floor':STAIR_UPRIGHT_COS_FLOOR,
                'target_lag_m':STAIR_UPRIGHT_TARGET_LAG_M,
                'lag_std_m':STAIR_UPRIGHT_LAG_STD_M,
                'lag_span_m':STAIR_UPRIGHT_LAG_SPAN_M,
                'down_max_lead_m':STAIR_UPRIGHT_DOWN_MAX_LEAD_M,
                'down_lead_std_m':STAIR_UPRIGHT_DOWN_LEAD_STD_M,
                'down_lead_max_lag_m':STAIR_UPRIGHT_DOWN_LEAD_MAX_LAG_M,
                'down_target_pitch_deg':STAIR_UPRIGHT_DOWN_TARGET_PITCH_DEG,
                'down_pitch_std_deg':STAIR_UPRIGHT_DOWN_PITCH_STD_DEG,
                'down_target_rear_h_m':STAIR_UPRIGHT_DOWN_TARGET_REAR_H_M,
                'down_target_front_h_m':STAIR_UPRIGHT_DOWN_TARGET_FRONT_H_M,
                'down_min_leg_h_m':STAIR_UPRIGHT_DOWN_MIN_LEG_H_M,
                'down_min_front_h_m':STAIR_UPRIGHT_DOWN_MIN_FRONT_H_M,
                'down_rear_h_std_m':STAIR_UPRIGHT_DOWN_REAR_H_STD_M,
                'calf_asset_cfg':CALVES,
                'down_target_rear_calf_rad':STAIR_UPRIGHT_DOWN_TARGET_REAR_CALF_RAD,
                'down_min_leg_calf_rad':STAIR_UPRIGHT_DOWN_MIN_LEG_CALF_RAD,
                'down_rear_calf_std_rad':STAIR_UPRIGHT_DOWN_REAR_CALF_STD_RAD,
                'target_roll_deg':STAIR_UPRIGHT_TARGET_ROLL_DEG,
                'roll_std_deg':STAIR_UPRIGHT_ROLL_STD_DEG,
                'down_target_roll_deg':STAIR_UPRIGHT_DOWN_TARGET_ROLL_DEG,
                'down_roll_std_deg':STAIR_UPRIGHT_DOWN_ROLL_STD_DEG,
                'emergency_pitch_deg':STAIRS_DOWN_EMERGENCY_PITCH_DEG,
                'up_target_front_h_m':STAIR_UPRIGHT_UP_TARGET_FRONT_H_M,
                'up_front_h_std_m':STAIR_UPRIGHT_UP_FRONT_H_STD_M,
                'up_max_rear_calf_rad':STAIR_UPRIGHT_UP_MAX_REAR_CALF_RAD,
                'up_rear_calf_std_rad':STAIR_UPRIGHT_UP_REAR_CALF_STD_RAD})
    stair_posture_direct_l2=RewardTermCfg(func=mdp.stair_posture_direct_l2,weight=STAIR_POSTURE_DIRECT_WEIGHT,
        params={'asset_cfg':STAIR_POSTURE_BODIES,'thigh_asset_cfg':THIGHS,'calf_asset_cfg':CALVES,
                'command_name':'base_velocity',
                'up_max_rear_calf_rad':STAIR_POSTURE_DIRECT_UP_MAX_REAR_CALF_RAD,
                'up_calf_scale_rad':STAIR_POSTURE_DIRECT_UP_CALF_SCALE_RAD,
                'down_min_rear_lag_m':STAIR_POSTURE_DIRECT_DOWN_MIN_REAR_LAG_M,
                'down_lag_scale_m':STAIR_POSTURE_DIRECT_DOWN_LAG_SCALE_M,
                'down_min_rear_thigh_rad':STAIR_POSTURE_DIRECT_DOWN_MIN_REAR_THIGH_RAD,
                'down_thigh_scale_rad':STAIR_POSTURE_DIRECT_DOWN_THIGH_SCALE_RAD,
                'down_min_rear_calf_rad':STAIR_POSTURE_DIRECT_DOWN_MIN_REAR_CALF_RAD,
                'down_calf_scale_rad':STAIR_POSTURE_DIRECT_DOWN_CALF_SCALE_RAD,
                'emergency_pitch_deg':STAIRS_DOWN_EMERGENCY_PITCH_DEG,
                'max_penalty':STAIR_POSTURE_DIRECT_MAX_PENALTY})
    ramp_flight_control_l2=RewardTermCfg(func=mdp.RampFlightAndLandingControl,weight=RAMP_FLIGHT_CONTROL_WEIGHT,
        params={'asset_cfg':LEGS,'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N,
                'crest_max_vz_up_mps':RAMP_CREST_MAX_VZ_UP_MPS,
                'air_tilt_deadband_deg':RAMP_AIR_TILT_DEADBAND_DEG,
                'air_preflex_calf_delta_rad':RAMP_AIR_PREFLEX_CALF_DELTA_RAD,
                'landing_window_s':RAMP_LANDING_WINDOW_S,
                'landing_min_air_s':RAMP_LANDING_MIN_AIR_S,
                'landing_impact_thresh_n':RAMP_LANDING_IMPACT_THRESH_N,
                'landing_impact_scale_n':RAMP_LANDING_IMPACT_SCALE_N,
                'landing_stiff_calf_max_rad':RAMP_LANDING_STIFF_CALF_MAX_RAD,
                'gap_front_plunge_calf_margin_rad':RAMP_GAP_FRONT_PLUNGE_CALF_MARGIN_RAD,
                'gap_front_plunge_weight':RAMP_GAP_FRONT_PLUNGE_WEIGHT,
                'landing_rebound_vz_mps':RAMP_LANDING_REBOUND_VZ_MPS,
                'max_penalty':RAMP_FLIGHT_CONTROL_MAX_PENALTY})


@configclass
class TerminationsCfg:
    time_out=TerminationTermCfg(func=lab_mdp.time_out,time_out=True)
    terrain_out_of_bounds=TerminationTermCfg(func=mdp.terrain_out_of_bounds,time_out=True)
    stair_base_contact=TerminationTermCfg(func=mdp.base_contact,params={'threshold':1.,'sensor_cfg':SceneEntityCfg('contact_forces',body_names='base_link')})
    leg_contact=TerminationTermCfg(func=mdp.leg_contact_failure,params={'sensor_cfg':LEG_CONTACTS})


@configclass
class FreshTerminationsCfg(TerminationsCfg):
    # Box-ring 90-deg stairs amplify single-step calf impulses under Newton; use soft
    # undesired_contacts (-1 -> -2.5, 25 N) instead of instant calf-spike kill, matching lope_rl_lab.
    # Pyramid stair chassis termination uses 80 N belly-crash threshold (eliminating 12.6% 1 N graze deaths).
    stair_base_contact=TerminationTermCfg(func=mdp.base_contact,params={
        'threshold':BASE_CONTACT_PYRAMID_THRESHOLD_N,
        'upright_hold_steps':BASE_CONTACT_UPRIGHT_HOLD_STEPS,
        'upright_min_gz':BASE_CONTACT_UPRIGHT_MIN_GZ,
        'sensor_cfg':SceneEntityCfg('contact_forces',body_names='base_link')})
    corridor_tile_exit=TerminationTermCfg(func=mdp.corridor_tile_exit,time_out=True)
    non_corridor_tile_exit=TerminationTermCfg(func=mdp.non_corridor_tile_exit,time_out=True)
    leg_contact=None
    body_inverted=TerminationTermCfg(func=mdp.body_inverted)
    stairs_down_endo_flip=TerminationTermCfg(func=mdp.stairs_down_endo_flip,
        params={'max_tilt_deg':STAIRS_DOWN_ENDO_FLIP_TILT_DEG})


@configclass
class CurriculumCfg:
    terrain_levels=CurriculumTermCfg(func=mdp.terrain_levels)


@configclass
class FreshCurriculumCfg(CurriculumCfg):
    terrain_levels=CurriculumTermCfg(func=ThunderTerrainLevels)
    base_linear_velocity_z=CurriculumTermCfg(func=thunder_gradual_reward_weight_modification,
        params={'term_name':'lin_vel_z_l2','initial_weight':-2.,'final_weight':0.,
                'start_it':0,'end_it':1500})
    base_height=CurriculumTermCfg(func=thunder_gradual_reward_weight_modification,
        params={'term_name':'cropped_ground_height','initial_weight':-1.,'final_weight':-FRESH_HEIGHT_FINAL_SCALE,
                'start_it':0,'end_it':5000})
    undesired_contacts=CurriculumTermCfg(func=thunder_gradual_reward_weight_modification,
        params={'term_name':'undesired_contacts','initial_weight':UNDESIRED_CONTACT_WEIGHT,
                'final_weight':UNDESIRED_CONTACT_FINAL_WEIGHT,'start_it':0,
                'end_it':UNDESIRED_CONTACT_FINAL_UPDATE})


@configclass
class ThunderNewposeEnvCfg(ManagerBasedRLEnvCfg):
    scene=SceneCfg(num_envs=4096,env_spacing=2.5,lazy_sensor_update=False)
    observations=ObservationsCfg()
    actions=ActionsCfg()
    commands=CommandsCfg()
    events=EventsCfg()
    rewards=RewardsCfg()
    terminations=TerminationsCfg()
    curriculum=CurriculumCfg()
    newpose_history_layout: str='frame_major_current_last'
    newpose_timeout_bootstrap: str='terminal_observation'
    compute_final_obs: bool=True
    gradual_boxes: bool=False
    height_weight: float=0.
    height_options: object=None
    height_stair_yaw_up_bonus_m: float=0.
    height_slope_crouch_bonus_m: float=0.
    height_stair_crouch_bonus_m: float=0.
    hip_extra_weight: float=0.
    def __post_init__(self):
        self.scene.robot=robot_cfg()
        self.scene.terrain=ThunderTerrainImporterCfg(prim_path='/World/ground',
            terrain_type='generator',terrain_generator=terrain_cfg(),max_init_terrain_level=5,
            collision_group=-1,visual_material=None,
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.,dynamic_friction=1.,restitution=0.))
        self.scene.height_scanner.mesh_prim_paths=['/World/ground/terrain/mesh']
        self.scene.contact_forces.track_air_time=True
        self.scene.contact_forces.update_period=.005
        self.scene.contact_forces.history_length=3
        self.decimation=8;self.episode_length_s=20.
        # Match Go2's triangle-mesh collision path; keep other contact settings unchanged.
        self.sim=sim_utils.SimulationCfg(dt=.0025,render_interval=8,use_newton_actuators=False,
            physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False),num_substeps=1))
        self.apply_candidate_features()

    def apply_candidate_features(self):
        """Idempotently resolve explicit candidates after composition, before gym.make."""
        if self.hip_extra_weight>0 or not math.isfinite(self.hip_extra_weight):
            raise ValueError('hip_extra_weight must be finite/nonpositive')
        if not isinstance(self.gradual_boxes,bool):raise TypeError('gradual_boxes must be boolean')
        options=mdp.HeightOptions(**self.height_options) if isinstance(self.height_options,Mapping) else self.height_options
        if not math.isfinite(self.height_weight) or self.height_weight>0:
            raise ValueError('height_weight must be finite and nonpositive')
        if self.height_weight and not isinstance(options,mdp.HeightOptions):
            raise ValueError('an enabled height cost requires explicit HeightOptions')
        generator=self.scene.terrain.terrain_generator
        boxes=generator.sub_terrains.get('boxes')
        if self.gradual_boxes and boxes is None:raise ValueError('gradual_boxes requires a boxes terrain')
        # Construct before assignment so an invalid override cannot erase the existing reward.
        height_params={'options':options,'asset_cfg':SceneEntityCfg('robot'),
                       'sensor_cfg':SceneEntityCfg('height_scanner'),
                       'x_range':(-.2,.2),'y_range':(-.15,.15)}
        if float(getattr(self, 'height_stair_yaw_up_bonus_m', 0.0)) > 0.0:
            height_params['stair_yaw_up_bonus_m']=float(getattr(self, 'height_stair_yaw_up_bonus_m', 0.0))
            height_params['command_name']='base_velocity'
        if float(getattr(self, 'height_slope_crouch_bonus_m', 0.0)) > 0.0:
            height_params['slope_crouch_bonus_m']=float(getattr(self, 'height_slope_crouch_bonus_m', 0.0))
        if float(getattr(self, 'height_stair_crouch_bonus_m', 0.0)) > 0.0:
            height_params['stair_crouch_bonus_m']=float(getattr(self, 'height_stair_crouch_bonus_m', 0.0))
        height_term=(RewardTermCfg(func=mdp.CroppedGroundHeight,weight=self.height_weight,
            params=height_params) if self.height_weight else None)
        self.height_options=options
        if height_term is not None:self.rewards.cropped_ground_height=height_term
        elif hasattr(self.rewards,'cropped_ground_height'):delattr(self.rewards,'cropped_ground_height')
        if isinstance(self.curriculum,FreshCurriculumCfg):
            self.curriculum.base_height=(CurriculumTermCfg(func=thunder_gradual_reward_weight_modification,
                params={'term_name':'cropped_ground_height','initial_weight':self.height_weight,
                        'final_weight':FRESH_HEIGHT_FINAL_SCALE*self.height_weight,'start_it':0,'end_it':5000})
                if self.height_weight else None)
        if self.gradual_boxes:
            if boxes.function is not bounded_boxes_terrain:
                if boxes.function is not gradual_random_grid_terrain:
                    self._baseline_boxes_function=boxes.function
                boxes.function=gradual_random_grid_terrain
            generator.use_cache=False
        elif boxes is not None and boxes.function is gradual_random_grid_terrain:
            boxes.function=self._baseline_boxes_function
        if self.hip_extra_weight:
            self.rewards.hip_extra=RewardTermCfg(func=lab_mdp.joint_deviation_l1,weight=self.hip_extra_weight,
                params={'asset_cfg':SceneEntityCfg('robot',joint_names=['.*_hip_joint'])})
        elif hasattr(self.rewards,'hip_extra'):delattr(self.rewards,'hip_extra')
        return self


def configure_playback(cfg):
    cfg.scene.num_envs=64
    cfg.curriculum=None
    cfg.events.play_camera_reset=EventTermCfg(func=mdp.follow_play_camera,mode='reset')
    cfg.events.play_camera_interval=EventTermCfg(func=mdp.follow_play_camera,mode='interval',
        interval_range_s=(.02,.02),is_global_time=True,resample_interval_on_reset=False)
    choice=os.environ.get('NEWPOSE_EVAL_TERRAIN','mixed')
    if choice!='mixed':
        if choice not in EVAL_TERRAIN_MAP:raise ValueError('unknown NEWPOSE_EVAL_TERRAIN')
        key=EVAL_TERRAIN_MAP[choice];selected=cfg.scene.terrain.terrain_generator.sub_terrains[key]
        selected.proportion=1.;cfg.scene.terrain.terrain_generator.sub_terrains={key:selected}
        if key!='boxes':
            cfg.gradual_boxes=False
    level=os.environ.get('NEWPOSE_EVAL_LEVEL')
    if level is not None:
        level=int(level)
        if not 0<=level<=9:raise ValueError('NEWPOSE_EVAL_LEVEL must be 0..9')
        cfg.scene.terrain.fixed_level=level


@configclass
class ThunderNewposePlayEnvCfg(ThunderNewposeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_playback(self)


@configclass
class ThunderFreshEnvCfg(ThunderNewposeEnvCfg):
    """Independent from-scratch baseline; old policy playback retains its original contract."""
    scene=SceneCfg(num_envs=16384,env_spacing=2.5,lazy_sensor_update=False)
    commands=FreshCommandsCfg()
    curriculum=FreshCurriculumCfg()
    rewards=FreshRewardsCfg()
    terminations=FreshTerminationsCfg()
    gradual_boxes: bool=True
    height_weight: float=-1.
    height_stair_yaw_up_bonus_m: float=FRESH_HEIGHT_STAIR_YAW_UP_BONUS_M
    height_slope_crouch_bonus_m: float=FRESH_HEIGHT_SLOPE_CROUCH_BONUS_M
    height_stair_crouch_bonus_m: float=FRESH_HEIGHT_STAIR_CROUCH_BONUS_M
    height_options: object=mdp.HeightOptions(
        target_height=FRESH_TARGET_HEIGHT,tolerance=FRESH_HEIGHT_TOLERANCE,
        max_reference_speed=FRESH_HEIGHT_MAX_REF_SPEED,max_reference_lag=FRESH_HEIGHT_MAX_REF_LAG,
        min_valid_fraction=.8,use_surface_normal=True,min_normal_cos=FRESH_HEIGHT_MIN_NORMAL_COS)
    newpose_terrain_schema: str=TERRAIN_SCHEMA
    newpose_physics_schema: str=PHYSICS_SCHEMA

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot=robot_cfg(pose=POSE,spawn_height=POSE_SPAWN_HEIGHT,
            leg_velocity_limit=LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S,
            leg_saturation_effort=LEG_SATURATION_EFFORT_NM,
            leg_armature=LEG_ROTOR_ARMATURE_KG_M2,
            leg_viscous_friction=LEG_VISCOUS_FRICTION_NMS_RAD,
            wheel_armature=WHEEL_ROTOR_ARMATURE_KG_M2,
            wheel_viscous_friction=WHEEL_VISCOUS_FRICTION_NMS_RAD)
        self.scene.terrain.physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode='average',restitution_combine_mode='average',
            static_friction=TERRAIN_BASE_FRICTION,dynamic_friction=TERRAIN_BASE_FRICTION,restitution=0.)
        self.decimation=4
        self.episode_length_s=25.
        self.sim.dt=.005
        self.sim.render_interval=self.decimation
        self.sim.physics_material=self.scene.terrain.physics_material
        self.observations.policy.frame.func=NoisyPolicyFrame
        self.observations.single_obs.frame.func=NoisyPolicyFrame
        # Shared sensor-only delay lives inside NoisyPolicyFrame/_SharedFrameNoise so
        # single_obs == policy[:, -53:] holds 100% while host cmd/last_action stay undelayed.
        self.observations.policy.frame.params={'max_delay_steps':OBS_DELAY_MAX_STEPS,'gravity_lpf_max_ms':IMU_GRAVITY_LPF_MAX_MS}
        self.observations.single_obs.frame.params={'max_delay_steps':OBS_DELAY_MAX_STEPS,'gravity_lpf_max_ms':IMU_GRAVITY_LPF_MAX_MS}
        self.observations.policy.frame.delay_min_lag=0
        self.observations.policy.frame.delay_max_lag=0
        self.observations.single_obs.frame.delay_min_lag=0
        self.observations.single_obs.frame.delay_max_lag=0
        self.observations.policy.enable_corruption=True
        self.observations.single_obs.enable_corruption=True
        # Match Go2's allocation: the 1M default overflows contact hashing at 16384 environments.
        self.sim.physics.collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000)
        self.sim.physics.solver_cfg.integrator='implicitfast'
        self.sim.physics.solver_cfg.nconmax=128
        self.sim.physics.default_shape_cfg=NewtonShapeCfg(margin=.01)
        self.actions=fresh_actions_cfg()
        self.scene.terrain.max_init_terrain_level=MAX_INIT_TERRAIN_LEVEL
        self.scene.terrain.terrain_generator=fresh_terrain_cfg()
        self.events.reset_root.params.update({
            'oblique_prob': STAIR_OBLIQUE_SPAWN_PROB,
            'oblique_max_rad': STAIR_OBLIQUE_MAX_RAD,
            'ramp_stair_oblique_max_rad': RAMP_STAIR_OBLIQUE_MAX_RAD,
            'cross_slope_prob': STAIR_CROSS_SLOPE_YAW_SPAWN_PROB,
            'drop_reset_flat_prob': DROP_RESET_FLAT_PROB,
            'drop_reset_ramp_prob': DROP_RESET_RAMP_PROB,
            'drop_height_range': DROP_RESET_HEIGHT_RANGE_M,
            'drop_vx_range': DROP_RESET_VX_RANGE_MPS,
            'drop_vy_range': DROP_RESET_VY_RANGE_MPS,
            'drop_roll_max_rad': DROP_RESET_ROLL_MAX_RAD,
            'drop_pitch_max_rad': DROP_RESET_PITCH_MAX_RAD,
        })
        self.scene.contact_forces.update_period=self.sim.dt
        self.scene.contact_forces.history_length=self.decimation
        configure_randomization(self)


@configclass
class ThunderFreshPlayEnvCfg(ThunderFreshEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_playback(self)
        self.observations.policy.enable_corruption=False
        self.observations.single_obs.enable_corruption=False
        self.observations.policy.frame.params={'max_delay_steps':0,'gravity_lpf_max_ms':0.0}
        self.observations.single_obs.frame.params={'max_delay_steps':0,'gravity_lpf_max_ms':0.0}
        self.observations.policy.frame.delay_min_lag=0
        self.observations.policy.frame.delay_max_lag=0
        self.observations.single_obs.frame.delay_min_lag=0
        self.observations.single_obs.frame.delay_max_lag=0
        if getattr(self.actions,'joint_pos',None) is not None and hasattr(self.actions.joint_pos,'max_delay_steps'):
            self.actions.joint_pos.max_delay_steps=0
            if hasattr(self.actions.joint_pos,'packet_drop_prob'):
                self.actions.joint_pos.packet_drop_prob=0.0
        if getattr(self.actions,'joint_vel',None) is not None and hasattr(self.actions.joint_vel,'max_delay_steps'):
            self.actions.joint_vel.max_delay_steps=0
            if hasattr(self.actions.joint_vel,'packet_drop_prob'):
                self.actions.joint_vel.packet_drop_prob=0.0
        if getattr(self.commands,'base_velocity',None) is not None and hasattr(self.commands.base_velocity,'enable_aggressive_bursts'):
            self.commands.base_velocity.enable_aggressive_bursts=False
        if getattr(self.events,'reset_root',None) is not None and isinstance(getattr(self.events.reset_root,'params',None),dict):
            self.events.reset_root.params['drop_reset_flat_prob']=0.0
            self.events.reset_root.params['drop_reset_ramp_prob']=0.0
        for name in vars(self.events):
            if name.startswith('randomize_'):
                setattr(self.events,name,None)
        self.sim.physics.solver_cfg.body_com_buckets=None
        self.sim.physics.solver_cfg.back_mounted_cargo=None
        eval_mu=os.environ.get('NEWPOSE_EVAL_FRICTION')
        if eval_mu is not None and getattr(self.sim.physics.solver_cfg,'terrain_friction_floor',None) is not None:
            mu_val=float(eval_mu)
            if not math.isfinite(mu_val) or mu_val<=0.:
                raise ValueError('NEWPOSE_EVAL_FRICTION must be finite and positive')
            self.sim.physics.solver_cfg.terrain_friction_floor.default_robot_mu=mu_val
