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
    CLIMB_TILE_EXIT_MARGIN_M,
    CONTACT_FORCE_THRESHOLD_N,
    EVAL_TERRAIN_MAP,
    FRESH_ACTION_RATE_L2_WEIGHT,
    FRESH_ACTION_RATE_STAIRS_UP_SCALE,
    FRESH_ACTION_SMOOTHNESS_L2_WEIGHT,
    FRESH_ACTION_SMOOTHNESS_STAIRS_UP_SCALE,
    FRESH_ANG_VEL_XY_L2_WEIGHT,
    FRESH_ANG_VEL_Z_ERR_L2_MAX,
    FRESH_ANG_VEL_Z_ERR_L2_WEIGHT,
    FRESH_ASYMMETRIC_MAX_ROLL_DEG,
    FRESH_BASE_CONTACT_SLOPE_THRESHOLD_N,
    FRESH_BASE_CONTACT_STAIRS_UP_THRESHOLD_N,
    FRESH_BASE_CONTACT_TERM_THRESHOLD_N,
    FRESH_CALF_OVEREXT_SCALE,
    FRESH_CALF_SPLAY_WEIGHT,
    FRESH_CLIMB_MAX_PITCH_DOWN_DEG,
    FRESH_CLIMB_PITCH_DOWN_SCALE,
    FRESH_EXCESS_TILT_WEIGHT,
    FRESH_FLAT_POSTURE_SCALE,
    FRESH_FLAT_TURN_LEG_VEL_SCALE,
    FRESH_FLAT_TURN_SWING_CLEARANCE_SCALE,
    FRESH_FLAT_TURN_SWING_CLEARANCE_TARGET_M,
    FRESH_GAIT_CONTACT_THRESHOLD_N,
    FRESH_GAIT_MIN_CMD_SPEED,
    FRESH_HEIGHT_CLIMB_BOOST_M,
    FRESH_HEIGHT_CLIMB_MIN_PTP_M,
    FRESH_HEIGHT_CLIMB_NOSE_MARGIN_M,
    FRESH_HEIGHT_CLIMB_UPPER_TOL_M,
    FRESH_HEIGHT_COLLAPSE_FLOOR_M,
    FRESH_HEIGHT_COLLAPSE_FLOOR_MAX,
    FRESH_HEIGHT_COLLAPSE_FLOOR_SCALE,
    FRESH_HEIGHT_FINAL_SCALE,
    FRESH_HEIGHT_INIT_WEIGHT,
    FRESH_HEIGHT_L1_SCALE,
    FRESH_HEIGHT_LOW_L1_SCALE,
    FRESH_HEIGHT_LOW_SCALE,
    FRESH_HEIGHT_MAX_REF_LAG,
    FRESH_HEIGHT_MAX_REF_SPEED,
    FRESH_HEIGHT_MIN_NORMAL_COS,
    FRESH_HEIGHT_TOLERANCE,
    FRESH_HILL_HOLD_CMD_MAX,
    FRESH_HILL_HOLD_DEADBAND_MPS,
    FRESH_HILL_HOLD_DRIFT_SCALE,
    FRESH_HILL_HOLD_L1_SCALE,
    FRESH_HIP_ASYMMETRIC_L2_SCALE,
    FRESH_HIP_INWARD_WALL_LATERAL_FLOOR,
    FRESH_HIP_LATERAL_L2_SCALE,
    FRESH_HIP_LATERAL_STD,
    FRESH_HIP_OUTWARD_L1_SCALE,
    FRESH_HIP_OUTWARD_L2_SCALE,
    FRESH_HIP_OVER_INWARD_L2_SCALE,
    FRESH_HIP_OVER_INWARD_RAD,
    FRESH_HIP_POS_PENALTY_WEIGHT,
    FRESH_HIP_SMOOTH_DEADBAND_RAD,
    FRESH_HIP_SPLAY_L2_WEIGHT,
    FRESH_HIP_STRAIGHT_SCALE,
    FRESH_HIP_SYM_L2_SCALE,
    FRESH_HIP_VEL_L2_WEIGHT,
    FRESH_HIP_VEL_LATERAL_SCALE,
    FRESH_HIP_WALL_LATERAL_FLOOR,
    FRESH_JOINT_ACC_L2_WEIGHT,
    FRESH_JOINT_ACC_STAIRS_UP_SCALE,
    FRESH_JOINT_POS_PENALTY_WEIGHT,
    FRESH_JOINT_POWER_WEIGHT,
    FRESH_JOINT_TORQUES_L2_WEIGHT,
    FRESH_KNEE_ABOVE_CHASSIS_WEIGHT,
    FRESH_LEG_JOINT_VEL_L2_WEIGHT,
    FRESH_LEG_TORQUE_EXCESS_MAX_PENALTY,
    FRESH_LEG_TORQUE_EXCESS_SCALE_NM,
    FRESH_LEG_TORQUE_EXCESS_THRESHOLD_NM,
    FRESH_LEG_TORQUE_EXCESS_WEIGHT,
    FRESH_LEG_TORQUE_RATE_DEADBAND_NM,
    FRESH_LEG_TORQUE_RATE_MAX_PENALTY,
    FRESH_LEG_TORQUE_RATE_SCALE_NM,
    FRESH_LEG_TORQUE_RATE_WEIGHT,
    FRESH_LEVEL_PITCH_DEG,
    FRESH_LEVEL_PITCH_SCALE,
    FRESH_LIN_VEL_Z_END_IT,
    FRESH_LIN_VEL_Z_FINAL_WEIGHT,
    FRESH_LOCAL_FLAT_LEG_LOCK_L2_WEIGHT,
    FRESH_LOCAL_FLAT_MAX_PTP_M,
    FRESH_LOCAL_FLAT_SYM_SCALE,
    FRESH_LOCAL_FLAT_TURN_SCALE,
    FRESH_LOCAL_FLAT_X,
    FRESH_MANEUVER_MAX_ROLL_DEG,
    FRESH_MAX_CALF_FWD_DEG,
    FRESH_MAX_KNEE_ABOVE_HIP_M,
    FRESH_MAX_PITCH_DEG,
    FRESH_MAX_PITCH_DOWN_DEG,
    FRESH_MAX_ROLL_DEG,
    FRESH_MAX_WHEEL_BEHIND_HIP_M,
    FRESH_MIN_CALF_FWD_DEG,
    FRESH_PITCH_DOWN_SCALE,
    FRESH_REVERSE_MAX_CALF_FWD_DEG,
    FRESH_REVERSE_MAX_WHEEL_BEHIND_HIP_M,
    FRESH_REVERSE_MIN_CALF_FWD_DEG,
    FRESH_ROLL_TILT_SCALE,
    FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_PITCH_DEG,
    FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_SCALE,
    FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_FRONT_SCALE,
    FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_PITCH_DEG,
    FRESH_ROUGH_DOUBLE_FLIGHT_MULTI_AIR_SCALE,
    FRESH_ROUGH_DOUBLE_FLIGHT_WEIGHT,
    FRESH_ROUGH_OVERHANG_MAX_AIR_S,
    FRESH_ROUGH_OVERHANG_PENALTY_WEIGHT,
    FRESH_ROUGH_STRIDE_MAX_AIR_S,
    FRESH_ROUGH_STRIDE_MIN_AIR_S,
    FRESH_ROUGH_STRIDE_REAR_SCALE,
    FRESH_ROUGH_STRIDE_RHYTHM_WEIGHT,
    FRESH_ROUGH_STRIDE_STUTTER_SCALE,
    FRESH_ROUGH_SWING_CLEARANCE_AHEAD_M,
    FRESH_ROUGH_SWING_CLEARANCE_ALLOW_SINGLE,
    FRESH_ROUGH_SWING_CLEARANCE_SINGLE_SCALE,
    FRESH_ROUGH_SWING_CLEARANCE_ENTRY_SCALE,
    FRESH_ROUGH_SWING_CLEARANCE_MAX_DOWN_PITCH_DEG,
    FRESH_ROUGH_SWING_CLEARANCE_OVER_TREAD_M,
    FRESH_ROUGH_SWING_CLEARANCE_TARGET_M,
    FRESH_ROUGH_SWING_CLEARANCE_WEIGHT,
    FRESH_ROUGH_TROT_GAIT_WEIGHT,
    FRESH_SLOPE_MAX_PITCH_UP_DEG,
    FRESH_SLOPE_PITCH_UP_L1_SCALE,
    FRESH_SLOPE_PITCH_UP_SCALE,
    FRESH_SLOPE_PITCH_UP_TERRAINS,
    FRESH_SMOOTH_HIP_TORQUE_SCALE,
    FRESH_SMOOTH_LEG_VEL_SCALE,
    FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_LATERAL_SCALE,
    FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_MULTI_SCALE,
    FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_SCALE,
    FRESH_SMOOTH_WHEEL_AIRBORNE_SLOPE_SCALE,
    FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD,
    FRESH_SMOOTH_WHEEL_AIRBORNE_WEIGHT,
    FRESH_STAIR_DROP_EDGE_FINAL_UPDATE,
    FRESH_STAIR_DROP_EDGE_FINAL_WEIGHT,
    FRESH_STAIR_DROP_EDGE_START_UPDATE,
    FRESH_STAIR_DROP_EDGE_WEIGHT,
    FRESH_STAIR_EDGE_SLIP_MIN_CONTACT_S,
    FRESH_STAIR_EDGE_SLIP_WEIGHT,
    FRESH_STAIR_WHEEL_LOCK_AIR_DEADBAND_MPS,
    FRESH_STAIR_WHEEL_LOCK_AIR_SCALE,
    FRESH_STAIR_WHEEL_LOCK_DEADBAND_MPS,
    FRESH_STAIR_WHEEL_LOCK_GND_SCALE,
    FRESH_STAIR_WHEEL_LOCK_HILL_HOLD_CMD_MAX,
    FRESH_STAIR_WHEEL_LOCK_HILL_HOLD_DEADBAND_MPS,
    FRESH_STAIR_WHEEL_LOCK_HILL_HOLD_L1_SCALE,
    FRESH_STAIR_WHEEL_LOCK_HILL_HOLD_SCALE,
    FRESH_STAIR_WHEEL_LOCK_LOW_LEVEL_DEADBAND_MPS,
    FRESH_STAIR_WHEEL_LOCK_LOW_LEVEL_MAX_LEVEL,
    FRESH_STAIR_WHEEL_LOCK_REVERSE_DEADBAND_MPS,
    FRESH_STAIR_WHEEL_LOCK_REVERSE_SCALE,
    FRESH_STAIR_WHEEL_LOCK_REVERSE_YAW_SCALE,
    FRESH_STAIR_WHEEL_LOCK_WEIGHT,
    FRESH_STAIR_WHEEL_LOCK_YAW_DEADBAND_SCALE,
    FRESH_STAND_HIP_TORQUE_SCALE,
    FRESH_STAND_STILL_POSTURE_SCALE,
    FRESH_STRAIGHT_VY_L2_WEIGHT,
    FRESH_TARGET_HEIGHT,
    FRESH_TOTAL_POWER_CAP_CLIMB_MAX_LEVEL,
    FRESH_TOTAL_POWER_CAP_CLIMB_W,
    FRESH_TOTAL_POWER_CAP_W,
    FRESH_TOTAL_POWER_CAP_WEIGHT,
    FRESH_TOTAL_POWER_MAX_PENALTY,
    FRESH_TOTAL_POWER_SCALE_W,
    FRESH_TOUCHDOWN_VEL_MAX_PENALTY,
    FRESH_TOUCHDOWN_VEL_OTHER_SCALE,
    FRESH_TOUCHDOWN_VEL_THRESHOLD_MPS,
    FRESH_TOUCHDOWN_VEL_WEIGHT,
    FRESH_TRACK_ANG_VEL_Z_WEIGHT,
    FRESH_TRACK_LIN_VEL_XY_MEDIUM_LEVEL_GATED_TERRAINS,
    FRESH_TRACK_LIN_VEL_XY_MEDIUM_MAX_LEVEL,
    FRESH_TRACK_LIN_VEL_XY_MEDIUM_STD,
    FRESH_TRACK_LIN_VEL_XY_MEDIUM_TERRAINS,
    FRESH_TRACK_LIN_VEL_XY_SMOOTH_STD,
    FRESH_TRACK_LIN_VEL_XY_STD,
    FRESH_TRACK_LIN_VEL_XY_WEIGHT,
    FRESH_TRACK_YAW_STD,
    FRESH_UNEVEN_STUMBLE_FINAL_UPDATE,
    FRESH_UNEVEN_STUMBLE_FINAL_WEIGHT,
    FRESH_UNEVEN_STUMBLE_FORCE_RATIO,
    FRESH_UNEVEN_STUMBLE_MIN_XY_N,
    FRESH_UNEVEN_STUMBLE_ORTHO_FORCE_SCALE_N,
    FRESH_UNEVEN_STUMBLE_ORTHO_GRACE_STEPS,
    FRESH_UNEVEN_STUMBLE_ORTHO_MIN_XY_N,
    FRESH_UNEVEN_STUMBLE_REVERSE_SCRUB_SCALE,
    FRESH_UNEVEN_STUMBLE_WALL_SCRUB_SCALE,
    FRESH_UNEVEN_STUMBLE_WEIGHT,
    FRESH_VELOCITY_STALL_DEEP_RATIO,
    FRESH_VELOCITY_STALL_DEEP_SCALE,
    FRESH_VELOCITY_STALL_FLAT_OVERSPEED_MIN_CMD,
    FRESH_VELOCITY_STALL_FLAT_OVERSPEED_RATIO,
    FRESH_VELOCITY_STALL_FLAT_OVERSPEED_SCALE,
    FRESH_VELOCITY_STALL_FLAT_TARGET_RATIO,
    FRESH_VELOCITY_STALL_GRACE_STEPS,
    FRESH_VELOCITY_STALL_MAX_DEFICIT,
    FRESH_VELOCITY_STALL_MIN_CMD,
    FRESH_VELOCITY_STALL_SMOOTH_TARGET_RATIO,
    FRESH_VELOCITY_STALL_STAIRS_DOWN_TARGET_RATIO,
    FRESH_VELOCITY_STALL_STAIRS_UP_LOW_MAX_LEVEL,
    FRESH_VELOCITY_STALL_STAIRS_UP_LOW_TARGET_RATIO,
    FRESH_VELOCITY_STALL_TARGET_RATIO,
    FRESH_VELOCITY_STALL_WEIGHT,
    FRESH_VELOCITY_STALL_YAW_MIN_CMD,
    FRESH_VELOCITY_STALL_YAW_SCALE,
    FRESH_VELOCITY_STALL_YAW_TARGET_RATIO,
    FRESH_WAVE_MAX_PITCH_DEG,
    FRESH_WAVE_PITCH_SCALE,
    FRESH_WAVE_PITCH_TERRAINS,
    FRESH_WHEEL_AIR_SPEED_MARGIN,
    FRESH_WHEEL_GND_LAT_DEADBAND,
    FRESH_WHEEL_GND_LAT_MANEUVER_DEADBAND,
    FRESH_WHEEL_GND_LAT_SCALE,
    FRESH_WHEEL_GND_SLIP_DEADBAND,
    FRESH_WHEEL_GND_YAW_DEADBAND_SCALE,
    FRESH_WHEEL_IMPACT_JUMP_SCALE,
    FRESH_WHEEL_IMPACT_JUMP_THRESHOLD_N,
    FRESH_WHEEL_IMPACT_MAX_PENALTY,
    FRESH_WHEEL_IMPACT_ROUGH_THRESHOLD_N,
    FRESH_WHEEL_IMPACT_SCALE_N,
    FRESH_WHEEL_IMPACT_SMOOTH_THRESHOLD_N,
    FRESH_WHEEL_IMPACT_WEIGHT,
    FRESH_WHEEL_OPPOSING_BRAKE_MAX_W,
    FRESH_WHEEL_OPPOSING_BRAKE_POWER_SCALE,
    FRESH_WHEEL_OPPOSING_BRAKE_SCALE,
    FRESH_WHEEL_POWER_WEIGHT,
    FRESH_WHEEL_RADIUS_M,
    FRESH_WHEEL_RETREAT_WEIGHT,
    FRESH_WHEEL_REVERSE_SCALE,
    FRESH_WHEEL_REVERSE_YAW_SCALE,
    FRESH_WHEEL_SLIP_WEIGHT,
    FRESH_WHEEL_STAND_TORQUE_SCALE,
    FRESH_WHEEL_TORQUES_L2_WEIGHT,
    FRESH_WHEEL_YAW_MARGIN_SCALE,
    KNEE_COLLAPSE_EXT_SIGNS,
    KNEE_COLLAPSE_GUARD_L2_WEIGHT,
    KNEE_COLLAPSE_MAX_FLEX_RAD,
    LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S,
    MAX_INIT_TERRAIN_LEVEL,
    OBS_DELAY_MAX_STEPS,
    PHYSICS_SCHEMA,
    RAMP_STAIR_OBLIQUE_MAX_RAD,
    RAMP_STAIR_SEAM_HALF_Y_M,
    RAMP_STAIR_SEAM_SPAWN_PROB,
    STAIRS_DOWN_IMPACT_SCALE_N,
    STAIRS_DOWN_IMPACT_THRESHOLD_N,
    STAIRS_DOWN_MAX_VZ_MPS,
    STAIRS_DOWN_SOFT_DESCENT_MAX_PENALTY,
    STAIRS_DOWN_SOFT_DESCENT_WEIGHT,
    STAIR_LOW_LEVEL_OBLIQUE_MAX_LEVEL,
    STAIR_LOW_LEVEL_OBLIQUE_MAX_RAD,
    STAIR_LOW_LEVEL_OBLIQUE_PROB,
    STAIR_OBLIQUE_EXEMPT_MIN_RAD,
    STAIR_OBLIQUE_MAX_RAD,
    STAIR_OBLIQUE_SPAWN_PROB,
    STAIR_STRAIGHT_COURSE_TERRAINS,
    STAIR_STRAIGHT_COURSE_WEIGHT,
    STAIR_STRAIGHT_FIRM_LEVEL_GATED_TERRAINS,
    STAIR_STRAIGHT_FIRM_MAX_LEVEL,
    STAIR_STRAIGHT_FIRM_TERRAINS,
    STAIR_STRAIGHT_FIRM_VY_L2_SCALE,
    STAIR_STRAIGHT_FIRM_WZ_L2_SCALE,
    STAIR_STRAIGHT_FIRM_YAW_DEADBAND_RAD,
    STAIR_STRAIGHT_FIRM_YAW_L1_SCALE,
    STAIR_STRAIGHT_LAT_DEADBAND_M,
    STAIR_STRAIGHT_LAT_L1_SCALE,
    STAIR_STRAIGHT_LAT_L2_SCALE,
    STAIR_STRAIGHT_MAX_PENALTY,
    STAIR_STRAIGHT_VY_L2_SCALE,
    STAIR_STRAIGHT_YAW_DEADBAND_RAD,
    STAIR_STRAIGHT_YAW_L1_SCALE,
    STAIR_STRAIGHT_YAW_L2_SCALE,
    STAIR_STRAIGHT_WZ_L2_SCALE,
    TERRAIN_BASE_FRICTION,
    TERRAIN_SCHEMA,
    UNDESIRED_CONTACT_FINAL_UPDATE,
    UNDESIRED_CONTACT_FINAL_WEIGHT,
    UNDESIRED_CONTACT_FORCE_SCALE_N,
    UNDESIRED_CONTACT_MAX_FORCE_PENALTY,
    UNDESIRED_CONTACT_MAX_TOTAL,
    UNDESIRED_CONTACT_SMOOTH_SCALE,
    UNDESIRED_CONTACT_SMOOTH_THRESHOLD_N,
    UNDESIRED_CONTACT_THRESHOLD_N,
    UNDESIRED_CONTACT_WEIGHT,
)
from .scene_cfg import SceneCfg,ActionsCfg,fresh_actions_cfg
from thunder_lab3.tasks.thunder.mdp.observations import policy_frame,critic_frame,NoisyPolicyFrame
from .mdp.randomization import configure_randomization
from thunder_lab3.tasks.thunder.mdp.privileged import CALF_BODIES,LEG_JOINTS,JOINTS,THIGH_BODIES,WHEEL_BODIES
from .terrain import (
    ThunderTerrainImporterCfg,
    bounded_boxes_terrain,
    fresh_terrain_cfg,
    gradual_random_grid_terrain,
    terrain_cfg,
)
from .mdp import terms as mdp


LEGS=SceneEntityCfg('robot',joint_names=list(LEG_JOINTS),preserve_order=True)
HIPS=SceneEntityCfg('robot',joint_names=['fr_hip_joint','fl_hip_joint','rr_hip_joint','rl_hip_joint'],preserve_order=True)
CALVES=SceneEntityCfg('robot',joint_names=['fr_calf_joint','fl_calf_joint','rr_calf_joint','rl_calf_joint'],preserve_order=True)
THIGH_CALF=SceneEntityCfg('robot',joint_names=[j for j in LEG_JOINTS if not j.endswith('_hip_joint')],preserve_order=True)
WHEELS=SceneEntityCfg('robot',joint_names=list(JOINTS[12:]),preserve_order=True)
ALL_JOINTS=SceneEntityCfg('robot',joint_names=list(JOINTS),preserve_order=True)
THIGH_LINKS=SceneEntityCfg('robot',body_names=list(THIGH_BODIES),preserve_order=True)
CALF_LINKS=SceneEntityCfg('robot',body_names=list(CALF_BODIES),preserve_order=True)
FOOT_LINKS=SceneEntityCfg('robot',body_names=list(WHEEL_BODIES),preserve_order=True)
HEIGHT_SCANNER=SceneEntityCfg('height_scanner')
WHEEL_SLIP_ROBOT=SceneEntityCfg('robot',joint_names=list(JOINTS[12:]),body_names=list(WHEEL_BODIES),preserve_order=True)
WHEEL_CONTACTS=SceneEntityCfg('contact_forces',body_names=list(WHEEL_BODIES),preserve_order=True)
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
    # v0.5.0: v0.2.5 proven all-elbow posture/gait architecture + v0.4.2 intended-heading anti-cheat & force-scaled contacts.
    feet_contact_without_cmd=None
    joint_mirror=None
    upward=None
    stand_still=None
    joint_pos_penalty=None
    flat_lateral_ang_vel_l2=None
    joint_acc_wheel_l2=None
    # Heading-locked intended-frame XY tracking (3-tier: flat 0.30, slopes/curbs/down/L0-L6 up 0.40, L7-L9 & rough 0.50).
    track_lin_vel_xy_exp=RewardTermCfg(func=mdp.intended_track_lin_vel_xy_exp,weight=FRESH_TRACK_LIN_VEL_XY_WEIGHT,
        params={'command_name':'base_velocity','std':FRESH_TRACK_LIN_VEL_XY_STD,
                'smooth_std':FRESH_TRACK_LIN_VEL_XY_SMOOTH_STD,
                'smooth_terrains':('flat',),
                'medium_std':FRESH_TRACK_LIN_VEL_XY_MEDIUM_STD,
                'medium_terrains':FRESH_TRACK_LIN_VEL_XY_MEDIUM_TERRAINS,
                'medium_level_gated_terrains':FRESH_TRACK_LIN_VEL_XY_MEDIUM_LEVEL_GATED_TERRAINS,
                'medium_max_level':FRESH_TRACK_LIN_VEL_XY_MEDIUM_MAX_LEVEL})
    track_ang_vel_z_exp=RewardTermCfg(func=go2_rewards.track_ang_vel_z_exp,weight=FRESH_TRACK_ANG_VEL_Z_WEIGHT,
        params={'command_name':'base_velocity','std':FRESH_TRACK_YAW_STD})
    ang_vel_z_err_l2=RewardTermCfg(func=mdp.ang_vel_z_err_l2,weight=FRESH_ANG_VEL_Z_ERR_L2_WEIGHT,
        params={'command_name':'base_velocity','max_penalty':FRESH_ANG_VEL_Z_ERR_L2_MAX})
    # Intended-heading anti-stall: 92% flat, 75% slope, 62% down, 54% L0-L6 up, 50% L7-L9/rough + <30% kicker (upstairs exempt!).
    velocity_stall_penalty=RewardTermCfg(func=mdp.velocity_stall_penalty,weight=FRESH_VELOCITY_STALL_WEIGHT,
        params={'command_name':'base_velocity','min_cmd_speed':FRESH_VELOCITY_STALL_MIN_CMD,
                'target_ratio':FRESH_VELOCITY_STALL_TARGET_RATIO,'max_deficit':FRESH_VELOCITY_STALL_MAX_DEFICIT,
                'grace_steps':FRESH_VELOCITY_STALL_GRACE_STEPS,
                'smooth_target_ratio':FRESH_VELOCITY_STALL_SMOOTH_TARGET_RATIO,
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS,
                'flat_target_ratio':FRESH_VELOCITY_STALL_FLAT_TARGET_RATIO,
                'stairs_down_target_ratio':FRESH_VELOCITY_STALL_STAIRS_DOWN_TARGET_RATIO,
                'stairs_down_terrains':mdp.STAIRS_DOWN_TERRAINS,
                'stairs_up_low_target_ratio':FRESH_VELOCITY_STALL_STAIRS_UP_LOW_TARGET_RATIO,
                'stairs_up_low_terrains':mdp.STAIRS_UP_TERRAINS,
                'stairs_up_low_max_level':FRESH_VELOCITY_STALL_STAIRS_UP_LOW_MAX_LEVEL,
                'deep_stall_ratio':FRESH_VELOCITY_STALL_DEEP_RATIO,
                'deep_stall_scale':FRESH_VELOCITY_STALL_DEEP_SCALE,
                'deep_stall_terrains':mdp.STAIRS_DOWN_TERRAINS+('slope_bridge','crossfall','single_curb_step'),
                'hold_drift_scale':FRESH_HILL_HOLD_DRIFT_SCALE,
                'hold_l1_scale':FRESH_HILL_HOLD_L1_SCALE,
                'hold_cmd_max':FRESH_HILL_HOLD_CMD_MAX,
                'hold_deadband_mps':FRESH_HILL_HOLD_DEADBAND_MPS,
                'hold_terrains':mdp.HILL_HOLD_TERRAINS,
                'flat_overspeed_ratio':FRESH_VELOCITY_STALL_FLAT_OVERSPEED_RATIO,
                'flat_overspeed_scale':FRESH_VELOCITY_STALL_FLAT_OVERSPEED_SCALE,
                'flat_overspeed_min_cmd':FRESH_VELOCITY_STALL_FLAT_OVERSPEED_MIN_CMD,
                'yaw_stall_min_cmd':FRESH_VELOCITY_STALL_YAW_MIN_CMD,
                'yaw_stall_target_ratio':FRESH_VELOCITY_STALL_YAW_TARGET_RATIO,
                'yaw_stall_scale':FRESH_VELOCITY_STALL_YAW_SCALE})
    lin_vel_z_l2=RewardTermCfg(func=mdp.non_climbing_lin_vel_z_l2,weight=-2.)
    ang_vel_xy_l2=RewardTermCfg(func=mdp.angular_xy,weight=FRESH_ANG_VEL_XY_L2_WEIGHT)
    # v0.6.0 power, copper-loss, 80 Nm hard-leg torque wall & linear opposing-brake/standing wheel fight suppression:
    joint_torques_l2=RewardTermCfg(func=mdp.terrain_aware_joint_torques_l2,weight=FRESH_JOINT_TORQUES_L2_WEIGHT,
        params={'asset_cfg':THIGH_CALF,'hip_cfg':HIPS,'smooth_hip_scale':FRESH_SMOOTH_HIP_TORQUE_SCALE,
                'stand_hip_scale':FRESH_STAND_HIP_TORQUE_SCALE,
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS,
                'height_sensor_cfg':HEIGHT_SCANNER,'local_flat_x':FRESH_LOCAL_FLAT_X,
                'local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M,
                'command_name':'base_velocity','lateral_std':FRESH_HIP_LATERAL_STD})
    leg_torque_excess_l2=RewardTermCfg(func=mdp.leg_torque_excess_l2,weight=FRESH_LEG_TORQUE_EXCESS_WEIGHT,
        params={'asset_cfg':LEGS,'threshold_nm':FRESH_LEG_TORQUE_EXCESS_THRESHOLD_NM,
                'scale_nm':FRESH_LEG_TORQUE_EXCESS_SCALE_NM,
                'max_penalty':FRESH_LEG_TORQUE_EXCESS_MAX_PENALTY})
    leg_torque_rate_l2=RewardTermCfg(func=mdp.LegTorqueRateGuard,weight=FRESH_LEG_TORQUE_RATE_WEIGHT,
        params={'asset_cfg':LEGS,'deadband_nm':FRESH_LEG_TORQUE_RATE_DEADBAND_NM,
                'scale_nm':FRESH_LEG_TORQUE_RATE_SCALE_NM,
                'max_penalty':FRESH_LEG_TORQUE_RATE_MAX_PENALTY,
                'exempt_terrains':mdp.STAIRS_UP_TERRAINS,'exempt_scale':0.0})
    wheel_torques_l2=RewardTermCfg(func=mdp.terrain_aware_wheel_torques_l2,weight=FRESH_WHEEL_TORQUES_L2_WEIGHT,
        params={'asset_cfg':WHEELS,'opposing_brake_scale':FRESH_WHEEL_OPPOSING_BRAKE_SCALE,
                'opposing_brake_power_scale':FRESH_WHEEL_OPPOSING_BRAKE_POWER_SCALE,
                'max_opposing_power_w':FRESH_WHEEL_OPPOSING_BRAKE_MAX_W,
                'stand_wheel_scale':FRESH_WHEEL_STAND_TORQUE_SCALE,
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS+mdp.CROSSFALL_TERRAINS,
                'height_sensor_cfg':HEIGHT_SCANNER,'local_flat_x':FRESH_LOCAL_FLAT_X,
                'local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M,
                'command_name':'base_velocity'})
    joint_acc_l2=RewardTermCfg(func=mdp.terrain_aware_joint_acc_l2,weight=FRESH_JOINT_ACC_L2_WEIGHT,
        params={'asset_cfg':LEGS,'max_penalty':1.e8,
                'exempt_terrains':mdp.STAIRS_UP_TERRAINS,'exempt_scale':FRESH_JOINT_ACC_STAIRS_UP_SCALE})
    joint_power=RewardTermCfg(func=go2_rewards.joint_power,weight=FRESH_JOINT_POWER_WEIGHT,params={'asset_cfg':LEGS})
    wheel_power=RewardTermCfg(func=mdp.power,weight=FRESH_WHEEL_POWER_WEIGHT,params={'asset_cfg':WHEELS})
    total_power_cap_l2=RewardTermCfg(func=mdp.total_power_cap_l2,weight=FRESH_TOTAL_POWER_CAP_WEIGHT,
        params={'asset_cfg':ALL_JOINTS,'cap_w':FRESH_TOTAL_POWER_CAP_W,
                'scale_w':FRESH_TOTAL_POWER_SCALE_W,'max_penalty':FRESH_TOTAL_POWER_MAX_PENALTY,
                'climb_cap_w':FRESH_TOTAL_POWER_CAP_CLIMB_W,
                'climb_terrains':('hf_pyramid_slope_inv','slope_bridge'),
                'climb_level_gated_terrains':mdp.STAIRS_UP_TERRAINS,
                'climb_max_level':FRESH_TOTAL_POWER_CAP_CLIMB_MAX_LEVEL})
    joint_pos_limits=RewardTermCfg(func=lab_mdp.joint_pos_limits,weight=-2.,params={'asset_cfg':LEGS})
    action_rate_l2=RewardTermCfg(func=mdp.terrain_aware_action_rate_l2,weight=FRESH_ACTION_RATE_L2_WEIGHT,
        params={'max_penalty':20.,'exempt_terrains':mdp.STAIRS_UP_TERRAINS,
                'exempt_scale':FRESH_ACTION_RATE_STAIRS_UP_SCALE})
    action_smoothness_l2=RewardTermCfg(func=mdp.terrain_aware_action_smoothness_l2,
        weight=FRESH_ACTION_SMOOTHNESS_L2_WEIGHT,
        params={'max_penalty':50.,'exempt_terrains':mdp.STAIRS_UP_TERRAINS,
                'exempt_scale':FRESH_ACTION_SMOOTHNESS_STAIRS_UP_SCALE})
    # Wheel impact guard scaled to ~2.07x static weight (482 N): clears normal L7/L9 climb load (<889 N p99.5).
    contact_forces=RewardTermCfg(func=lab_mdp.contact_forces,weight=-.01,
        params={'threshold':CONTACT_FORCE_THRESHOLD_N,'sensor_cfg':WHEEL_CONTACTS})
    # v0.7.18 fixed-PD soft-footstep ("cat-like" landing) guards: strictly isolated to flat/slopes/crossfall/downstairs
    # so upstairs, bumps, curbs & rough keep exact v0.7.15 anti-collapse leg force headroom (zero collapse trade-off!).
    touchdown_velocity_l2=RewardTermCfg(func=mdp.TouchdownVelocity,weight=FRESH_TOUCHDOWN_VEL_WEIGHT,
        params={'velocity_threshold':FRESH_TOUCHDOWN_VEL_THRESHOLD_MPS,
                'max_penalty':FRESH_TOUCHDOWN_VEL_MAX_PENALTY,
                'soft_terrains':mdp.SMOOTH_ROLLING_TERRAINS+mdp.CROSSFALL_TERRAINS+mdp.STAIRS_DOWN_TERRAINS,
                'other_scale':FRESH_TOUCHDOWN_VEL_OTHER_SCALE,
                'sensor_cfg':WHEEL_CONTACTS,
                'asset_cfg':SceneEntityCfg('robot',body_names=list(WHEEL_BODIES),preserve_order=True)})
    wheel_impact_l2=RewardTermCfg(func=mdp.WheelImpactGuard,weight=FRESH_WHEEL_IMPACT_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,
                'smooth_threshold_n':FRESH_WHEEL_IMPACT_SMOOTH_THRESHOLD_N,
                'rough_threshold_n':FRESH_WHEEL_IMPACT_ROUGH_THRESHOLD_N,
                'jump_threshold_n':FRESH_WHEEL_IMPACT_JUMP_THRESHOLD_N,
                'jump_scale':FRESH_WHEEL_IMPACT_JUMP_SCALE,
                'force_scale_n':FRESH_WHEEL_IMPACT_SCALE_N,
                'max_penalty':FRESH_WHEEL_IMPACT_MAX_PENALTY,
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS+mdp.CROSSFALL_TERRAINS+mdp.STAIRS_DOWN_TERRAINS,
                'active_terrains':mdp.SMOOTH_ROLLING_TERRAINS+mdp.CROSSFALL_TERRAINS+mdp.STAIRS_DOWN_TERRAINS})
    # Bounded force-scaled non-wheel contact guard (50 N stair / 20 N smooth, force_scale=200 N, ramps -1 -> -2 over 5k updates).
    undesired_contacts=RewardTermCfg(func=mdp.terrain_aware_undesired_contacts,weight=UNDESIRED_CONTACT_WEIGHT,
        params={'threshold':UNDESIRED_CONTACT_THRESHOLD_N,'sensor_cfg':NONWHEEL_CONTACTS,
                'smooth_threshold':UNDESIRED_CONTACT_SMOOTH_THRESHOLD_N,'smooth_scale':UNDESIRED_CONTACT_SMOOTH_SCALE,
                'force_scale':UNDESIRED_CONTACT_FORCE_SCALE_N,'max_force_penalty':UNDESIRED_CONTACT_MAX_FORCE_PENALTY,
                'max_total_penalty':UNDESIRED_CONTACT_MAX_TOTAL})
    # v0.6.0 bidirectional anti-splay/anti-pinch hip centering + +-2.58 deg smooth-ground static-torque compliance deadband.
    hip_pos_penalty_l1=RewardTermCfg(func=mdp.hip_deviation_l1,weight=FRESH_HIP_POS_PENALTY_WEIGHT,
        params={'command_name':'base_velocity','asset_cfg':HIPS,
                'straight_scale':FRESH_HIP_STRAIGHT_SCALE,
                'lateral_std':FRESH_HIP_LATERAL_STD,
                'outward_l1_scale':FRESH_HIP_OUTWARD_L1_SCALE,
                'outward_l2_scale':FRESH_HIP_OUTWARD_L2_SCALE,
                'over_inward_rad':FRESH_HIP_OVER_INWARD_RAD,
                'over_inward_l2_scale':FRESH_HIP_OVER_INWARD_L2_SCALE,
                'wall_lateral_floor':FRESH_HIP_WALL_LATERAL_FLOOR,
                'inward_wall_lateral_floor':FRESH_HIP_INWARD_WALL_LATERAL_FLOOR,
                'smooth_deadband_rad':FRESH_HIP_SMOOTH_DEADBAND_RAD,
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS,
                'height_sensor_cfg':HEIGHT_SCANNER,
                'local_flat_x':FRESH_LOCAL_FLAT_X,
                'local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M})
    hip_splay_l2=RewardTermCfg(func=mdp.hip_deviation_l2,weight=FRESH_HIP_SPLAY_L2_WEIGHT,
        params={'command_name':'base_velocity','asset_cfg':HIPS,
                'lateral_scale':FRESH_HIP_LATERAL_L2_SCALE,'sym_scale':FRESH_HIP_SYM_L2_SCALE,
                'lateral_std':FRESH_HIP_LATERAL_STD,
                'smooth_deadband_rad':FRESH_HIP_SMOOTH_DEADBAND_RAD,
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS,
                'height_sensor_cfg':HEIGHT_SCANNER,
                'local_flat_x':FRESH_LOCAL_FLAT_X,
                'local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M,
                'asymmetric_scale':FRESH_HIP_ASYMMETRIC_L2_SCALE,
                'asymmetric_terrains':mdp.ASYMMETRIC_SPLIT_TERRAINS})
    straight_hip_vel_l2=RewardTermCfg(func=mdp.straight_hip_vel_l2,weight=FRESH_HIP_VEL_L2_WEIGHT,
        params={'command_name':'base_velocity','asset_cfg':HIPS,
                'lateral_scale':FRESH_HIP_VEL_LATERAL_SCALE})
    straight_lateral_vel_l2=RewardTermCfg(func=mdp.straight_lateral_vel_l2,weight=FRESH_STRAIGHT_VY_L2_WEIGHT,
        params={'command_name':'base_velocity'})
    # v0.7.0 direction- & maneuver-aware roll/pitch guard: 1.5 deg straight roll, 5.0 deg maneuver roll, 8.0 deg asymmetric split roll.
    excess_tilt_l2=RewardTermCfg(func=mdp.excess_tilt_l2,weight=FRESH_EXCESS_TILT_WEIGHT,
        params={'max_pitch_deg':FRESH_MAX_PITCH_DEG,'max_roll_deg':FRESH_MAX_ROLL_DEG,
                'max_pitch_down_deg':FRESH_MAX_PITCH_DOWN_DEG,'pitch_down_scale':FRESH_PITCH_DOWN_SCALE,
                'roll_scale':FRESH_ROLL_TILT_SCALE,'level_pitch_deg':FRESH_LEVEL_PITCH_DEG,
                'level_pitch_scale':FRESH_LEVEL_PITCH_SCALE,'level_terrains':mdp.LEVEL_PITCH_TERRAINS,
                'climb_max_pitch_down_deg':FRESH_CLIMB_MAX_PITCH_DOWN_DEG,
                'climb_pitch_down_scale':FRESH_CLIMB_PITCH_DOWN_SCALE,
                'climb_terrains':mdp.STAIRS_UP_TERRAINS,
                'command_name':'base_velocity',
                'maneuver_max_roll_deg':FRESH_MANEUVER_MAX_ROLL_DEG,
                'maneuver_cmd_threshold':FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD,
                'asymmetric_max_roll_deg':FRESH_ASYMMETRIC_MAX_ROLL_DEG,
                'asymmetric_terrains':mdp.ASYMMETRIC_SPLIT_TERRAINS,
                'slope_max_pitch_up_deg':FRESH_SLOPE_MAX_PITCH_UP_DEG,
                'slope_pitch_up_scale':FRESH_SLOPE_PITCH_UP_SCALE,
                'slope_pitch_up_l1_scale':FRESH_SLOPE_PITCH_UP_L1_SCALE,
                'slope_pitch_terrains':FRESH_SLOPE_PITCH_UP_TERRAINS,
                'wave_max_pitch_deg':FRESH_WAVE_MAX_PITCH_DEG,
                'wave_pitch_scale':FRESH_WAVE_PITCH_SCALE,
                'wave_terrains':FRESH_WAVE_PITCH_TERRAINS})
    # v0.7.14: re-enabled unilateral knee-collapse wall on flat/slopes/crossfall/speed-bumps (stairs/boxes exempt!).
    knee_collapse_guard_l2=RewardTermCfg(func=mdp.knee_collapse_guard_l2,weight=KNEE_COLLAPSE_GUARD_L2_WEIGHT,
        params={'asset_cfg':CALVES,'max_flex_rad':KNEE_COLLAPSE_MAX_FLEX_RAD,
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS+mdp.CROSSFALL_TERRAINS+('wave','skew_threshold'),
                'ext_signs':KNEE_COLLAPSE_EXT_SIGNS})
    # Flat & local-flat rolling suspension discipline (straight flat/pit/slopes 4-wheel locked; flat turns/strafe diagonal stepping).
    joint_pos_penalty_l1=RewardTermCfg(func=mdp.flat_rolling_posture_l1,weight=FRESH_JOINT_POS_PENALTY_WEIGHT,
        params={'command_name':'base_velocity','asset_cfg':THIGH_CALF,
                'flat_moving_scale':FRESH_FLAT_POSTURE_SCALE,'stand_still_scale':FRESH_STAND_STILL_POSTURE_SCALE,
                'sensor_cfg':HEIGHT_SCANNER,'local_flat_x':FRESH_LOCAL_FLAT_X,'local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M})
    local_flat_leg_lock_l2=RewardTermCfg(func=mdp.local_flat_leg_lock_l2,weight=FRESH_LOCAL_FLAT_LEG_LOCK_L2_WEIGHT,
        params={'command_name':'base_velocity','asset_cfg':THIGH_CALF,'sensor_cfg':HEIGHT_SCANNER,
                'local_flat_x':FRESH_LOCAL_FLAT_X,'local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M,
                'sym_scale':FRESH_LOCAL_FLAT_SYM_SCALE,
                'turn_scale':FRESH_LOCAL_FLAT_TURN_SCALE,
                'turn_cmd_threshold':FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD})
    # Direct parallel-elbow (>>) stair-posture guards: calf [+8,+52] deg forward ([-20,+52] reverse), wheel retreat & knee roof cap.
    calf_backward_splay_l2=RewardTermCfg(func=mdp.calf_backward_splay_l2,weight=FRESH_CALF_SPLAY_WEIGHT,
        params={'calf_cfg':CALF_LINKS,'wheel_cfg':FOOT_LINKS,'min_calf_fwd_deg':FRESH_MIN_CALF_FWD_DEG,
                'max_calf_fwd_deg':FRESH_MAX_CALF_FWD_DEG,'upper_scale':FRESH_CALF_OVEREXT_SCALE,
                'command_name':'base_velocity','reverse_min_calf_fwd_deg':FRESH_REVERSE_MIN_CALF_FWD_DEG,
                'reverse_max_calf_fwd_deg':FRESH_REVERSE_MAX_CALF_FWD_DEG})
    wheel_backward_retreat_l2=RewardTermCfg(func=mdp.wheel_backward_retreat_l2,weight=FRESH_WHEEL_RETREAT_WEIGHT,
        params={'thigh_cfg':THIGH_LINKS,'wheel_cfg':FOOT_LINKS,'max_behind_hip_m':FRESH_MAX_WHEEL_BEHIND_HIP_M,
                'command_name':'base_velocity','reverse_max_behind_hip_m':FRESH_REVERSE_MAX_WHEEL_BEHIND_HIP_M})
    knee_above_chassis_l2=RewardTermCfg(func=mdp.knee_above_chassis_l2,weight=FRESH_KNEE_ABOVE_CHASSIS_WEIGHT,
        params={'thigh_cfg':THIGH_LINKS,'calf_cfg':CALF_LINKS,'max_knee_above_hip_m':FRESH_MAX_KNEE_ABOVE_HIP_M})
    leg_joint_vel_l2=RewardTermCfg(func=mdp.smooth_terrain_leg_vel_l2,weight=FRESH_LEG_JOINT_VEL_L2_WEIGHT,
        params={'asset_cfg':LEGS,'smooth_scale':FRESH_SMOOTH_LEG_VEL_SCALE,
                'sensor_cfg':HEIGHT_SCANNER,'local_flat_x':FRESH_LOCAL_FLAT_X,'local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M,
                'command_name':'base_velocity','flat_turn_smooth_scale':FRESH_FLAT_TURN_LEG_VEL_SCALE,
                'turn_cmd_threshold':FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD})
    # Smooth-terrain 4-wheel contact (2.5x slopes, 1.0x straight flat/landings/crossfall; 0.0 on flat turns/strafe).
    smooth_wheel_airborne_penalty=RewardTermCfg(func=mdp.smooth_wheel_airborne_penalty,
        weight=FRESH_SMOOTH_WHEEL_AIRBORNE_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'height_sensor_cfg':HEIGHT_SCANNER,
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS+mdp.CROSSFALL_TERRAINS,
                'local_flat_x':FRESH_LOCAL_FLAT_X,'local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M,
                'contact_threshold_n':FRESH_GAIT_CONTACT_THRESHOLD_N,
                'command_name':'base_velocity',
                'flat_turn_scale':FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_SCALE,
                'flat_turn_multi_scale':FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_MULTI_SCALE,
                'flat_lateral_scale':FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_LATERAL_SCALE,
                'turn_cmd_threshold':FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD,
                'slope_scale':FRESH_SMOOTH_WHEEL_AIRBORNE_SLOPE_SCALE})
    # Unified diagonal trot rhythm, 2.5 cm exact stair clearance & anti-overhang/anti-stutter shaping.
    rough_double_flight_penalty=RewardTermCfg(func=mdp.rough_double_flight_penalty,
        weight=FRESH_ROUGH_DOUBLE_FLIGHT_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS+mdp.CROSSFALL_TERRAINS,
                'height_sensor_cfg':HEIGHT_SCANNER,'local_flat_x':FRESH_LOCAL_FLAT_X,'local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M,
                'contact_threshold_n':FRESH_GAIT_CONTACT_THRESHOLD_N,'min_cmd_speed':FRESH_GAIT_MIN_CMD_SPEED,
                'flat_turn_cmd_threshold':FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD,
                'down_pitch_deg':FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_PITCH_DEG,
                'down_scale':FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_SCALE,
                'down_terrains':mdp.STAIRS_DOWN_TERRAINS,
                'multi_air_scale':FRESH_ROUGH_DOUBLE_FLIGHT_MULTI_AIR_SCALE,
                'entry_pitch_deg':FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_PITCH_DEG,
                'entry_front_scale':FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_FRONT_SCALE})
    rough_trot_gait_reward=RewardTermCfg(func=mdp.rough_trot_gait_reward,
        weight=FRESH_ROUGH_TROT_GAIT_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS+mdp.CROSSFALL_TERRAINS,
                'height_sensor_cfg':HEIGHT_SCANNER,'local_flat_x':FRESH_LOCAL_FLAT_X,'local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M,
                'contact_threshold_n':FRESH_GAIT_CONTACT_THRESHOLD_N,'min_cmd_speed':FRESH_GAIT_MIN_CMD_SPEED,
                'flat_turn_cmd_threshold':FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD,
                'max_air_s':FRESH_ROUGH_OVERHANG_MAX_AIR_S})
    rough_swing_clearance_reward=RewardTermCfg(func=mdp.rough_swing_clearance_reward,
        weight=FRESH_ROUGH_SWING_CLEARANCE_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'thigh_cfg':THIGH_LINKS,'wheel_cfg':FOOT_LINKS,
                'command_name':'base_velocity','height_sensor_cfg':HEIGHT_SCANNER,
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS+mdp.CROSSFALL_TERRAINS,
                'local_flat_x':FRESH_LOCAL_FLAT_X,'local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M,
                'contact_threshold_n':FRESH_GAIT_CONTACT_THRESHOLD_N,'min_cmd_speed':FRESH_GAIT_MIN_CMD_SPEED,
                'target_clearance_m':FRESH_ROUGH_SWING_CLEARANCE_TARGET_M,
                'entry_pitch_deg':FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_PITCH_DEG,
                'entry_scale':FRESH_ROUGH_SWING_CLEARANCE_ENTRY_SCALE,
                'max_air_s':FRESH_ROUGH_OVERHANG_MAX_AIR_S,
                'max_down_pitch_deg':FRESH_ROUGH_SWING_CLEARANCE_MAX_DOWN_PITCH_DEG,
                'exclude_terrains':mdp.STAIRS_DOWN_TERRAINS,
                'tent_decay':True,
                'wheel_radius_m':FRESH_WHEEL_RADIUS_M,
                'ahead_look_m':FRESH_ROUGH_SWING_CLEARANCE_AHEAD_M,
                'over_tread_margin_m':FRESH_ROUGH_SWING_CLEARANCE_OVER_TREAD_M,
                'allow_single_swing':FRESH_ROUGH_SWING_CLEARANCE_ALLOW_SINGLE,
                'single_swing_scale':FRESH_ROUGH_SWING_CLEARANCE_SINGLE_SCALE,
                'flat_turn_cmd_threshold':FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD,
                'flat_turn_target_clearance_m':FRESH_FLAT_TURN_SWING_CLEARANCE_TARGET_M,
                'flat_turn_scale':FRESH_FLAT_TURN_SWING_CLEARANCE_SCALE})
    rough_leg_overhang_penalty=RewardTermCfg(func=mdp.rough_leg_overhang_penalty,
        weight=FRESH_ROUGH_OVERHANG_PENALTY_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS+mdp.CROSSFALL_TERRAINS,
                'height_sensor_cfg':HEIGHT_SCANNER,'local_flat_x':FRESH_LOCAL_FLAT_X,'local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M,
                'min_cmd_speed':FRESH_GAIT_MIN_CMD_SPEED,'max_air_s':FRESH_ROUGH_OVERHANG_MAX_AIR_S,
                'flat_turn_cmd_threshold':FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD})
    rough_stride_rhythm_reward=RewardTermCfg(func=mdp.rough_stride_rhythm_reward,
        weight=FRESH_ROUGH_STRIDE_RHYTHM_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS+mdp.CROSSFALL_TERRAINS,
                'height_sensor_cfg':HEIGHT_SCANNER,'local_flat_x':FRESH_LOCAL_FLAT_X,'local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M,
                'min_cmd_speed':FRESH_GAIT_MIN_CMD_SPEED,'min_air_s':FRESH_ROUGH_STRIDE_MIN_AIR_S,
                'max_air_s':FRESH_ROUGH_STRIDE_MAX_AIR_S,'rear_scale':FRESH_ROUGH_STRIDE_REAR_SCALE,
                'stutter_scale':FRESH_ROUGH_STRIDE_STUTTER_SCALE,
                'flat_turn_cmd_threshold':FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD})
    # Stair/curb wheel traction + zero-cmd omni hill-hold wheel lock, exact 2.5 cm drop-edge placement, edge-slip & riser stumble.
    stair_wheel_lock_l2=RewardTermCfg(func=mdp.stair_wheel_lock_l2,
        weight=FRESH_STAIR_WHEEL_LOCK_WEIGHT,
        params={'wheel_joint_cfg':WHEELS,'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'stair_terrains':mdp.ORTHO_STEP_TERRAINS,
                'height_sensor_cfg':HEIGHT_SCANNER,'local_flat_x':FRESH_LOCAL_FLAT_X,'local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M,
                'wheel_radius_m':FRESH_WHEEL_RADIUS_M,'contact_threshold_n':FRESH_GAIT_CONTACT_THRESHOLD_N,
                'deadband_mps':FRESH_STAIR_WHEEL_LOCK_DEADBAND_MPS,
                'low_level_deadband_mps':FRESH_STAIR_WHEEL_LOCK_LOW_LEVEL_DEADBAND_MPS,
                'low_level_terrains':mdp.STAIRS_UP_TERRAINS,
                'low_level_max_level':FRESH_STAIR_WHEEL_LOCK_LOW_LEVEL_MAX_LEVEL,
                'airborne_deadband_mps':FRESH_STAIR_WHEEL_LOCK_AIR_DEADBAND_MPS,
                'grounded_scale':FRESH_STAIR_WHEEL_LOCK_GND_SCALE,
                'airborne_scale':FRESH_STAIR_WHEEL_LOCK_AIR_SCALE,
                'reverse_scale':FRESH_STAIR_WHEEL_LOCK_REVERSE_SCALE,
                'reverse_deadband_mps':FRESH_STAIR_WHEEL_LOCK_REVERSE_DEADBAND_MPS,
                'reverse_yaw_scale':FRESH_STAIR_WHEEL_LOCK_REVERSE_YAW_SCALE,
                'yaw_deadband_scale':FRESH_STAIR_WHEEL_LOCK_YAW_DEADBAND_SCALE,
                'hill_hold_terrains':mdp.HILL_HOLD_TERRAINS,
                'hill_hold_cmd_max':FRESH_STAIR_WHEEL_LOCK_HILL_HOLD_CMD_MAX,
                'hill_hold_deadband_mps':FRESH_STAIR_WHEEL_LOCK_HILL_HOLD_DEADBAND_MPS,
                'hill_hold_scale':FRESH_STAIR_WHEEL_LOCK_HILL_HOLD_SCALE,
                'hill_hold_l1_scale':FRESH_STAIR_WHEEL_LOCK_HILL_HOLD_L1_SCALE})
    stair_drop_edge_penalty=RewardTermCfg(func=mdp.stair_drop_edge_penalty,
        weight=FRESH_STAIR_DROP_EDGE_WEIGHT,
        params={'wheel_cfg':FOOT_LINKS,'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'stair_terrains':mdp.EXACT_STAIR_GRID_TERRAINS,
                'contact_threshold_n':FRESH_GAIT_CONTACT_THRESHOLD_N,'min_cmd_speed':FRESH_GAIT_MIN_CMD_SPEED})
    stair_edge_slip_penalty=RewardTermCfg(func=mdp.stair_edge_slip_penalty,
        weight=FRESH_STAIR_EDGE_SLIP_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS+mdp.CROSSFALL_TERRAINS,
                'height_sensor_cfg':HEIGHT_SCANNER,'local_flat_x':FRESH_LOCAL_FLAT_X,'local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M,
                'min_cmd_speed':FRESH_GAIT_MIN_CMD_SPEED,'min_contact_s':FRESH_STAIR_EDGE_SLIP_MIN_CONTACT_S})
    uneven_wheel_stumble_penalty=RewardTermCfg(func=mdp.uneven_wheel_stumble_penalty,
        weight=FRESH_UNEVEN_STUMBLE_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS+mdp.CROSSFALL_TERRAINS,
                'height_sensor_cfg':HEIGHT_SCANNER,'local_flat_x':FRESH_LOCAL_FLAT_X,'local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M,
                'force_ratio':FRESH_UNEVEN_STUMBLE_FORCE_RATIO,'min_xy_force':FRESH_UNEVEN_STUMBLE_MIN_XY_N,
                'min_cmd_speed':FRESH_GAIT_MIN_CMD_SPEED,
                'turn_cmd_threshold':FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD,
                'ortho_terrains':mdp.ORTHO_STEP_TERRAINS,
                'ortho_min_xy_force':FRESH_UNEVEN_STUMBLE_ORTHO_MIN_XY_N,
                'ortho_force_scale_n':FRESH_UNEVEN_STUMBLE_ORTHO_FORCE_SCALE_N,
                'ortho_grace_steps':FRESH_UNEVEN_STUMBLE_ORTHO_GRACE_STEPS,
                'wheel_joint_cfg':WHEELS,
                'wall_scrub_scale':FRESH_UNEVEN_STUMBLE_WALL_SCRUB_SCALE,
                'reverse_scrub_scale':FRESH_UNEVEN_STUMBLE_REVERSE_SCRUB_SCALE,
                'wheel_radius_m':FRESH_WHEEL_RADIUS_M})
    stairs_down_soft_descent=RewardTermCfg(func=mdp.stairs_down_soft_descent,
        weight=STAIRS_DOWN_SOFT_DESCENT_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,
                'force_threshold':FRESH_GAIT_CONTACT_THRESHOLD_N,
                'impact_threshold_n':STAIRS_DOWN_IMPACT_THRESHOLD_N,
                'impact_scale_n':STAIRS_DOWN_IMPACT_SCALE_N,
                'max_vz_mps':STAIRS_DOWN_MAX_VZ_MPS,
                'max_penalty':STAIRS_DOWN_SOFT_DESCENT_MAX_PENALTY})
    stair_straight_course_l2=RewardTermCfg(func=mdp.StairStraightCourse,
        weight=STAIR_STRAIGHT_COURSE_WEIGHT,
        params={'command_name':'base_velocity',
                'terrains':STAIR_STRAIGHT_COURSE_TERRAINS,
                'yaw_deadband_rad':STAIR_STRAIGHT_YAW_DEADBAND_RAD,
                'yaw_l2_scale':STAIR_STRAIGHT_YAW_L2_SCALE,
                'yaw_l1_scale':STAIR_STRAIGHT_YAW_L1_SCALE,
                'vy_l2_scale':STAIR_STRAIGHT_VY_L2_SCALE,
                'wz_l2_scale':STAIR_STRAIGHT_WZ_L2_SCALE,
                'firm_terrains':STAIR_STRAIGHT_FIRM_TERRAINS,
                'firm_level_gated_terrains':STAIR_STRAIGHT_FIRM_LEVEL_GATED_TERRAINS,
                'firm_max_level':STAIR_STRAIGHT_FIRM_MAX_LEVEL,
                'firm_yaw_deadband_rad':STAIR_STRAIGHT_FIRM_YAW_DEADBAND_RAD,
                'firm_yaw_l1_scale':STAIR_STRAIGHT_FIRM_YAW_L1_SCALE,
                'firm_vy_l2_scale':STAIR_STRAIGHT_FIRM_VY_L2_SCALE,
                'firm_wz_l2_scale':STAIR_STRAIGHT_FIRM_WZ_L2_SCALE,
                'lat_deadband_m':STAIR_STRAIGHT_LAT_DEADBAND_M,
                'lat_l2_scale':STAIR_STRAIGHT_LAT_L2_SCALE,
                'lat_l1_scale':STAIR_STRAIGHT_LAT_L1_SCALE,
                'max_penalty':STAIR_STRAIGHT_MAX_PENALTY,
                'pure_lateral_heading':True})
    wheel_slip_and_overspin_l2=RewardTermCfg(func=mdp.wheel_slip_and_overspin_l2,
        weight=FRESH_WHEEL_SLIP_WEIGHT,
        params={'wheel_joint_cfg':WHEELS,'wheel_body_cfg':FOOT_LINKS,'sensor_cfg':WHEEL_CONTACTS,
                'command_name':'base_velocity','wheel_radius_m':FRESH_WHEEL_RADIUS_M,
                'contact_threshold_n':FRESH_GAIT_CONTACT_THRESHOLD_N,
                'gnd_slip_deadband':FRESH_WHEEL_GND_SLIP_DEADBAND,
                'gnd_yaw_deadband_scale':FRESH_WHEEL_GND_YAW_DEADBAND_SCALE,
                'gnd_lat_deadband':FRESH_WHEEL_GND_LAT_DEADBAND,
                'gnd_lat_maneuver_deadband':FRESH_WHEEL_GND_LAT_MANEUVER_DEADBAND,
                'gnd_lat_maneuver_cmd_threshold':FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD,
                'gnd_lat_scale':FRESH_WHEEL_GND_LAT_SCALE,
                'gnd_lat_smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS+mdp.CROSSFALL_TERRAINS,
                'height_sensor_cfg':HEIGHT_SCANNER,
                'local_flat_x':FRESH_LOCAL_FLAT_X,
                'local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M,
                'air_margin':FRESH_WHEEL_AIR_SPEED_MARGIN,'yaw_margin_scale':FRESH_WHEEL_YAW_MARGIN_SCALE,
                'reverse_scale':FRESH_WHEEL_REVERSE_SCALE,
                'reverse_yaw_scale':FRESH_WHEEL_REVERSE_YAW_SCALE})


@configclass
class TerminationsCfg:
    time_out=TerminationTermCfg(func=lab_mdp.time_out,time_out=True)
    terrain_out_of_bounds=TerminationTermCfg(func=mdp.terrain_out_of_bounds,time_out=True)
    stair_base_contact=TerminationTermCfg(func=mdp.base_contact,params={'threshold':1.,'sensor_cfg':SceneEntityCfg('contact_forces',body_names='base_link')})
    leg_contact=TerminationTermCfg(func=mdp.leg_contact_failure,params={'sensor_cfg':LEG_CONTACTS})


@configclass
class FreshTerminationsCfg(TerminationsCfg):
    # Box-ring 90-deg stairs amplify single-step calf impulses under Newton; use soft
    # undesired_contacts (-1 -> -2, 50 N) instead of instant calf-spike kill, matching lope_rl_lab.
    # Terminate only real stair belly slams (150 N ~ 31% of 482 N weight), not 1 N exploratory grazes.
    leg_contact=None
    climb_tile_exit=TerminationTermCfg(func=mdp.climb_tile_exit,time_out=True,params={
        'terrains':('pyramid_stairs_inv','wide_stairs_up','irregular_stairs','ramp_stair_split_up','hf_pyramid_slope_inv'),'margin':CLIMB_TILE_EXIT_MARGIN_M})
    stair_base_contact=TerminationTermCfg(func=mdp.base_contact,params={
        'threshold':FRESH_BASE_CONTACT_TERM_THRESHOLD_N,
        'sensor_cfg':SceneEntityCfg('contact_forces',body_names='base_link'),
        'all_terrains':True,
        'exempt_terrains':mdp.SLOPE_TERRAINS,
        'stairs_up_threshold_n':FRESH_BASE_CONTACT_STAIRS_UP_THRESHOLD_N})
    body_inverted=TerminationTermCfg(func=mdp.body_inverted)


@configclass
class CurriculumCfg:
    terrain_levels=CurriculumTermCfg(func=mdp.terrain_levels)


@configclass
class FreshCurriculumCfg(CurriculumCfg):
    terrain_levels=CurriculumTermCfg(func=ThunderTerrainLevels)
    base_linear_velocity_z=CurriculumTermCfg(func=thunder_gradual_reward_weight_modification,
        params={'term_name':'lin_vel_z_l2','initial_weight':-2.,'final_weight':FRESH_LIN_VEL_Z_FINAL_WEIGHT,
                'start_it':0,'end_it':FRESH_LIN_VEL_Z_END_IT})
    base_height=CurriculumTermCfg(func=thunder_gradual_reward_weight_modification,
        params={'term_name':'cropped_ground_height','initial_weight':FRESH_HEIGHT_INIT_WEIGHT,
                'final_weight':FRESH_HEIGHT_INIT_WEIGHT*FRESH_HEIGHT_FINAL_SCALE,
                'start_it':0,'end_it':5000})
    undesired_contacts=CurriculumTermCfg(func=thunder_gradual_reward_weight_modification,
        params={'term_name':'undesired_contacts','initial_weight':UNDESIRED_CONTACT_WEIGHT,
                'final_weight':UNDESIRED_CONTACT_FINAL_WEIGHT,'start_it':0,
                'end_it':UNDESIRED_CONTACT_FINAL_UPDATE})
    uneven_stumble=CurriculumTermCfg(func=thunder_gradual_reward_weight_modification,
        params={'term_name':'uneven_wheel_stumble_penalty','initial_weight':FRESH_UNEVEN_STUMBLE_WEIGHT,
                'final_weight':FRESH_UNEVEN_STUMBLE_FINAL_WEIGHT,'start_it':0,
                'end_it':FRESH_UNEVEN_STUMBLE_FINAL_UPDATE})
    stair_drop_edge=CurriculumTermCfg(func=thunder_gradual_reward_weight_modification,
        params={'term_name':'stair_drop_edge_penalty','initial_weight':FRESH_STAIR_DROP_EDGE_WEIGHT,
                'final_weight':FRESH_STAIR_DROP_EDGE_FINAL_WEIGHT,'start_it':FRESH_STAIR_DROP_EDGE_START_UPDATE,
                'end_it':FRESH_STAIR_DROP_EDGE_FINAL_UPDATE})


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
        height_term=(RewardTermCfg(func=mdp.CroppedGroundHeight,weight=self.height_weight,
            params={'options':options,'asset_cfg':SceneEntityCfg('robot'),
                    'sensor_cfg':SceneEntityCfg('height_scanner'),
                    'x_range':(-.2,.2),'y_range':(-.15,.15)}) if self.height_weight else None)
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
    height_weight: float=FRESH_HEIGHT_INIT_WEIGHT
    height_options: object=mdp.HeightOptions(
        target_height=FRESH_TARGET_HEIGHT,tolerance=FRESH_HEIGHT_TOLERANCE,
        max_reference_speed=FRESH_HEIGHT_MAX_REF_SPEED,max_reference_lag=FRESH_HEIGHT_MAX_REF_LAG,
        min_valid_fraction=.8,use_surface_normal=True,min_normal_cos=FRESH_HEIGHT_MIN_NORMAL_COS,
        l1_scale=FRESH_HEIGHT_L1_SCALE,climb_target_boost_m=FRESH_HEIGHT_CLIMB_BOOST_M,
        climb_upper_tolerance_m=FRESH_HEIGHT_CLIMB_UPPER_TOL_M,
        climb_min_ptp_m=FRESH_HEIGHT_CLIMB_MIN_PTP_M,
        climb_nose_margin_m=FRESH_HEIGHT_CLIMB_NOSE_MARGIN_M,
        low_scale=FRESH_HEIGHT_LOW_SCALE,
        low_l1_scale=FRESH_HEIGHT_LOW_L1_SCALE,
        collapse_floor_m=FRESH_HEIGHT_COLLAPSE_FLOOR_M,
        collapse_floor_scale=FRESH_HEIGHT_COLLAPSE_FLOOR_SCALE,
        collapse_floor_max=FRESH_HEIGHT_COLLAPSE_FLOOR_MAX)
    newpose_terrain_schema: str=TERRAIN_SCHEMA
    newpose_physics_schema: str=PHYSICS_SCHEMA

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot=robot_cfg(pose=POSE,spawn_height=POSE_SPAWN_HEIGHT,
            leg_velocity_limit=LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S)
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
        self.observations.policy.frame.params={'max_delay_steps':OBS_DELAY_MAX_STEPS}
        self.observations.single_obs.frame.params={'max_delay_steps':OBS_DELAY_MAX_STEPS}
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
            'low_level_oblique_prob': STAIR_LOW_LEVEL_OBLIQUE_PROB,
            'low_level_oblique_max_rad': STAIR_LOW_LEVEL_OBLIQUE_MAX_RAD,
            'low_level_oblique_max_level': STAIR_LOW_LEVEL_OBLIQUE_MAX_LEVEL,
            'oblique_exempt_min_rad': STAIR_OBLIQUE_EXEMPT_MIN_RAD,
            'ramp_stair_oblique_max_rad': RAMP_STAIR_OBLIQUE_MAX_RAD,
            'ramp_stair_seam_prob': RAMP_STAIR_SEAM_SPAWN_PROB,
            'ramp_stair_seam_half_y_m': RAMP_STAIR_SEAM_HALF_Y_M,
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
        self.observations.policy.frame.params={'max_delay_steps':0}
        self.observations.single_obs.frame.params={'max_delay_steps':0}
        self.observations.policy.frame.delay_min_lag=0
        self.observations.policy.frame.delay_max_lag=0
        self.observations.single_obs.frame.delay_min_lag=0
        self.observations.single_obs.frame.delay_max_lag=0
        if getattr(self.actions,'joint_pos',None) is not None and hasattr(self.actions.joint_pos,'max_delay_steps'):
            self.actions.joint_pos.max_delay_steps=0
            if hasattr(self.actions.joint_pos,'tail_delay_prob'):
                self.actions.joint_pos.tail_delay_prob=0.0
        if getattr(self.actions,'joint_vel',None) is not None and hasattr(self.actions.joint_vel,'max_delay_steps'):
            self.actions.joint_vel.max_delay_steps=0
            if hasattr(self.actions.joint_vel,'tail_delay_prob'):
                self.actions.joint_vel.tail_delay_prob=0.0
        if getattr(self.commands,'base_velocity',None) is not None and hasattr(self.commands.base_velocity,'enable_aggressive_bursts'):
            self.commands.base_velocity.enable_aggressive_bursts=False
        if getattr(self.commands,'base_velocity',None) is not None and hasattr(self.commands.base_velocity,'stair_transient_burst_prob'):
            self.commands.base_velocity.stair_transient_burst_prob=0.0
        for name in vars(self.events):
            if name.startswith('randomize_'):
                setattr(self.events,name,None)
        self.sim.physics.solver_cfg.body_com_buckets=None
        if getattr(self.terminations,'climb_tile_exit',None) is not None:
            self.terminations.climb_tile_exit=None
        eval_mu = os.environ.get('NEWPOSE_EVAL_FRICTION')
        if eval_mu is not None:
            mu_val = float(eval_mu)
            if not math.isfinite(mu_val) or mu_val <= 0.0:
                raise ValueError(f'NEWPOSE_EVAL_FRICTION must be finite and positive, got {eval_mu!r}')
            fric_cfg = getattr(self.sim.physics.solver_cfg, 'terrain_friction_floor', None)
            if fric_cfg is not None:
                fric_cfg.default_robot_mu = mu_val
