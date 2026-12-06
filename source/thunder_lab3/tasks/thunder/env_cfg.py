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
    BRAKING_PITCH_ROLL_RATE_L2_WEIGHT,
    CLIMB_TILE_EXIT_MARGIN_M,
    CONTACT_FORCE_THRESHOLD_N,
    EVAL_TERRAIN_MAP,
    FRESH_ACTION_SMOOTHNESS_L2_WEIGHT,
    FRESH_AIRBORNE_WHEEL_TRACK_HALF_WIDTH_M,
    FRESH_AIRBORNE_WHEEL_VEL_DEADBAND_MPS,
    FRESH_AIRBORNE_WHEEL_VEL_MAX_PENALTY,
    FRESH_AIRBORNE_WHEEL_VEL_WEIGHT,
    FRESH_ANG_VEL_Z_ERR_L2_MAX,
    FRESH_ANG_VEL_Z_ERR_L2_WEIGHT,
    FRESH_BASE_CONTACT_TERM_THRESHOLD_N,
    FRESH_CALF_FORWARD_ELBOW_WEIGHT,
    FRESH_CALF_FORWARD_L1_SCALE,
    FRESH_CALF_FORWARD_MAX_PENALTY,
    FRESH_CALF_FORWARD_MIN_X,
    FRESH_CROSSFALL_WHEEL_AIR_SCALE,
    FRESH_EXCESS_AIR_TIME_MAX_PENALTY,
    FRESH_EXCESS_AIR_TIME_MAX_S,
    FRESH_EXCESS_AIR_TIME_WEIGHT,
    FRESH_EXCESS_TILT_WEIGHT,
    FRESH_FLAT_LOCAL_Z_SPAN_M,
    FRESH_FLAT_MANEUVER_LAT_STD,
    FRESH_FLAT_MANEUVER_YAW_WEIGHT,
    FRESH_FLAT_ORIENTATION_L2_WEIGHT,
    FRESH_FLAT_POSTURE_SCALE,
    FRESH_FLAT_WHEEL_AIRBORNE_WEIGHT,
    FRESH_HEIGHT_FINAL_SCALE,
    FRESH_HEIGHT_INIT_WEIGHT,
    FRESH_HEIGHT_L1_SCALE,
    FRESH_HEIGHT_MAX_REF_LAG,
    FRESH_HEIGHT_MAX_REF_SPEED,
    FRESH_HEIGHT_MIN_NORMAL_COS,
    FRESH_HEIGHT_TOLERANCE,
    FRESH_HIP_L2_SCALE,
    FRESH_HIP_LATERAL_STD,
    FRESH_HIP_OUTWARD_L1_SCALE,
    FRESH_HIP_OUTWARD_L2_SCALE,
    FRESH_HIP_OVER_INWARD_L2_SCALE,
    FRESH_HIP_OVER_INWARD_RAD,
    FRESH_HIP_POS_PENALTY_WEIGHT,
    FRESH_HIP_STRAIGHT_SCALE,
    FRESH_HIP_TUCK_TARGET_RAD,
    FRESH_JOINT_POS_PENALTY_WEIGHT,
    FRESH_JOINT_TORQUES_L2_WEIGHT,
    FRESH_KNEE_OVER_CHASSIS_L1_SCALE,
    FRESH_KNEE_OVER_CHASSIS_MAX_PENALTY,
    FRESH_KNEE_OVER_CHASSIS_MAX_Z_M,
    FRESH_KNEE_OVER_CHASSIS_WEIGHT,
    FRESH_LEG_JOINT_VEL_L2_WEIGHT,
    FRESH_LIN_VEL_Z_END_IT,
    FRESH_MAX_PITCH_DEG,
    FRESH_MAX_ROLL_DEG,
    FRESH_OBSTACLE_BOOTSTRAP_END_IT,
    FRESH_OBSTACLE_BOOTSTRAP_START_IT,
    FRESH_OBSTACLE_STRIDE_INIT_WEIGHT,
    FRESH_OBSTACLE_STRIDE_MAX_S,
    FRESH_OBSTACLE_STRIDE_MIN_S,
    FRESH_OBSTACLE_STRIDE_WEIGHT,
    FRESH_OBSTACLE_TROT_INIT_WEIGHT,
    FRESH_OBSTACLE_TROT_WEIGHT,
    FRESH_POSTURE_L2_SCALE,
    FRESH_SHORT_SWING_DRAG_WEIGHT,
    FRESH_SHORT_SWING_GRACE_STEPS,
    FRESH_SHORT_SWING_MIN_AIR_S,
    FRESH_SLOPE_POSTURE_SCALE,
    FRESH_SLOPE_WHEEL_AIR_SCALE,
    FRESH_SMOOTH_LEG_VEL_SCALE,
    FRESH_SMOOTH_SYMMETRY_LAT_STD,
    FRESH_SMOOTH_SYMMETRY_WEIGHT,
    FRESH_SMOOTH_WHEEL_AIR_END_IT,
    FRESH_SMOOTH_WHEEL_AIR_INIT_WEIGHT,
    FRESH_SMOOTH_WHEEL_AIR_START_IT,
    FRESH_SMOOTH_WHEEL_AIR_WEIGHT,
    FRESH_STAIRS_DOWN_POSTURE_SCALE,
    FRESH_STAIRS_DOWN_WHEEL_AIR_SCALE,
    FRESH_STAND_STILL_POSTURE_SCALE,
    FRESH_TARGET_HEIGHT,
    FRESH_TRACK_ANG_VEL_Z_WEIGHT,
    FRESH_TRACK_LIN_VEL_XY_WEIGHT,
    FRESH_TRACK_YAW_STD,
    FRESH_VELOCITY_STALL_GRACE_STEPS,
    FRESH_VELOCITY_STALL_MAX_DEFICIT,
    FRESH_VELOCITY_STALL_MIN_CMD,
    FRESH_VELOCITY_STALL_TARGET_RATIO,
    FRESH_VELOCITY_STALL_WEIGHT,
    FRESH_WHEEL_CONTACT_THRESHOLD_N,
    FRESH_WHEEL_RISER_STUMBLE_FORCE_SCALE_N,
    FRESH_WHEEL_RISER_STUMBLE_MAX_FORCE_PENALTY,
    FRESH_WHEEL_RISER_STUMBLE_MAX_TOTAL,
    FRESH_WHEEL_RISER_STUMBLE_RATIO,
    FRESH_WHEEL_RISER_STUMBLE_THRESHOLD_N,
    FRESH_WHEEL_RISER_STUMBLE_WEIGHT,
    FRESH_WHEEL_TORQUES_L2_WEIGHT,
    KNEE_COLLAPSE_EXT_SIGNS,
    KNEE_COLLAPSE_GUARD_L2_WEIGHT,
    KNEE_COLLAPSE_MAX_FLEX_RAD,
    LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S,
    MAX_INIT_TERRAIN_LEVEL,
    OBS_DELAY_MAX_STEPS,
    PHYSICS_SCHEMA,
    RAMP_STAIR_OBLIQUE_MAX_RAD,
    STAIR_OBLIQUE_MAX_RAD,
    STAIR_OBLIQUE_SPAWN_PROB,
    TERRAIN_BASE_FRICTION,
    TERRAIN_SCHEMA,
    THUNDER_WHEEL_RADIUS_M,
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
    WHEEL_SLIP_DEADBAND_MPS,
    WHEEL_SLIP_L2_WEIGHT,
    WHEEL_SLIP_LAT_DEADBAND_MPS,
    WHEEL_SLIP_LAT_SCALE,
    WHEEL_SLIP_MAX_PENALTY,
)
from .scene_cfg import SceneCfg,ActionsCfg,fresh_actions_cfg
from thunder_lab3.tasks.thunder.mdp.observations import policy_frame,critic_frame,NoisyPolicyFrame
from .mdp.randomization import configure_randomization
from thunder_lab3.tasks.thunder.mdp.privileged import CALF_BODIES,LEG_JOINTS,JOINTS,WHEEL_BODIES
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
CALF_LINKS=SceneEntityCfg('robot',body_names=list(CALF_BODIES),preserve_order=True)
FOOT_LINKS=SceneEntityCfg('robot',body_names=list(WHEEL_BODIES),preserve_order=True)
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
    # Clean original a1882c2 minimal reward architecture (no gait/stumble/airborne/duplicate patches).
    feet_contact_without_cmd=None
    joint_mirror=None
    upward=None
    stand_still=None
    joint_pos_penalty=None
    flat_lateral_ang_vel_l2=None
    joint_acc_wheel_l2=None
    wheel_power=None
    # Heading-locked intended-frame XY tracking + yaw disobedience guard (kills 90/180-deg stair U-turn cheat).
    track_lin_vel_xy_exp=RewardTermCfg(func=mdp.intended_track_lin_vel_xy_exp,weight=FRESH_TRACK_LIN_VEL_XY_WEIGHT,
        params={'command_name':'base_velocity','std':.5})
    track_ang_vel_z_exp=RewardTermCfg(func=go2_rewards.track_ang_vel_z_exp,weight=FRESH_TRACK_ANG_VEL_Z_WEIGHT,
        params={'command_name':'base_velocity','std':FRESH_TRACK_YAW_STD})
    ang_vel_z_err_l2=RewardTermCfg(func=mdp.ang_vel_z_err_l2,weight=FRESH_ANG_VEL_Z_ERR_L2_WEIGHT,
        params={'command_name':'base_velocity','max_penalty':FRESH_ANG_VEL_Z_ERR_L2_MAX})
    # Zero-gait anti-stall & anti-U-turn guard in intended heading frame: 0.0 when v_proj >= 50% cmd, -1.8..-2.7 when stalling or U-turning.
    velocity_stall_penalty=RewardTermCfg(func=mdp.velocity_stall_penalty,weight=FRESH_VELOCITY_STALL_WEIGHT,
        params={'command_name':'base_velocity','min_cmd_speed':FRESH_VELOCITY_STALL_MIN_CMD,
                'target_ratio':FRESH_VELOCITY_STALL_TARGET_RATIO,'max_deficit':FRESH_VELOCITY_STALL_MAX_DEFICIT,
                'grace_steps':FRESH_VELOCITY_STALL_GRACE_STEPS})
    lin_vel_z_l2=RewardTermCfg(func=mdp.non_climbing_lin_vel_z_l2,weight=-2.)
    # Scaled for 49.15 kg Thunder V5 (120 Nm legs, 17 Nm wheels); exclude hip joints so static
    # lateral cantilever torque never incentivizes inward leg pinching under the chassis.
    joint_torques_l2=RewardTermCfg(func=lab_mdp.joint_torques_l2,weight=FRESH_JOINT_TORQUES_L2_WEIGHT,params={'asset_cfg':THIGH_CALF})
    wheel_torques_l2=RewardTermCfg(func=lab_mdp.joint_torques_l2,weight=FRESH_WHEEL_TORQUES_L2_WEIGHT,params={'asset_cfg':WHEELS})
    joint_acc_l2=RewardTermCfg(func=go2_rewards.clipped_joint_acc_l2,weight=-3.e-7,
        params={'asset_cfg':LEGS,'max_penalty':1.e8})
    joint_power=RewardTermCfg(func=go2_rewards.joint_power,weight=-1.5e-5,params={'asset_cfg':LEGS})
    joint_pos_limits=RewardTermCfg(func=lab_mdp.joint_pos_limits,weight=-2.,params={'asset_cfg':LEGS})
    action_rate_l2=RewardTermCfg(func=go2_rewards.clipped_action_rate_l2,weight=-.01,
        params={'max_penalty':20.})
    action_smoothness_l2=RewardTermCfg(func=go2_rewards.clipped_action_smoothness_l2,
        weight=FRESH_ACTION_SMOOTHNESS_L2_WEIGHT,params={'max_penalty':50.})
    # Wheel impact guard scaled to ~2.07x static weight (482 N): clears normal L7/L9 climb load (<889 N p99.5).
    contact_forces=RewardTermCfg(func=lab_mdp.contact_forces,weight=-.01,
        params={'threshold':CONTACT_FORCE_THRESHOLD_N,'sensor_cfg':WHEEL_CONTACTS})
    # Bounded force-scaled non-wheel contact guard (50 N stair / 20 N smooth, force_scale=200 N, ramps -1 -> -2 over 5k updates).
    undesired_contacts=RewardTermCfg(func=mdp.terrain_aware_undesired_contacts,weight=UNDESIRED_CONTACT_WEIGHT,
        params={'threshold':UNDESIRED_CONTACT_THRESHOLD_N,'sensor_cfg':NONWHEEL_CONTACTS,
                'smooth_threshold':UNDESIRED_CONTACT_SMOOTH_THRESHOLD_N,'smooth_scale':UNDESIRED_CONTACT_SMOOTH_SCALE,
                'force_scale':UNDESIRED_CONTACT_FORCE_SCALE_N,'max_force_penalty':UNDESIRED_CONTACT_MAX_FORCE_PENALTY,
                'max_total_penalty':UNDESIRED_CONTACT_MAX_TOTAL})
    # Original clean all-terrain hip anti-splay (4x straight, smoothly relaxed on vy/wz maneuvers).
    hip_pos_penalty_l1=RewardTermCfg(func=mdp.hip_deviation_l1,weight=FRESH_HIP_POS_PENALTY_WEIGHT,
        params={'command_name':'base_velocity','asset_cfg':HIPS,
                'straight_scale':FRESH_HIP_STRAIGHT_SCALE,'lateral_std':FRESH_HIP_LATERAL_STD})
    # Deadbanded anti-rearing & roll guard: free up to 42 deg pitch / 10 deg roll, quadratic above.
    excess_tilt_l2=RewardTermCfg(func=mdp.excess_tilt_l2,weight=FRESH_EXCESS_TILT_WEIGHT,
        params={'max_pitch_deg':FRESH_MAX_PITCH_DEG,'max_roll_deg':FRESH_MAX_ROLL_DEG})
    # Rolling suspension discipline on flat (15x straight/stand, calm wheel turns via yaw_weight=0.25, free on vy & climbs/slopes).
    joint_pos_penalty_l1=RewardTermCfg(func=mdp.flat_rolling_posture_l1,weight=FRESH_JOINT_POS_PENALTY_WEIGHT,
        params={'command_name':'base_velocity','asset_cfg':SceneEntityCfg('robot',joint_names=['.*_(thigh|calf)_joint']),
                'flat_moving_scale':FRESH_FLAT_POSTURE_SCALE,'stand_still_scale':FRESH_STAND_STILL_POSTURE_SCALE,
                'slope_scale':FRESH_SLOPE_POSTURE_SCALE,'stairs_down_scale':FRESH_STAIRS_DOWN_POSTURE_SCALE,
                'l2_scale':FRESH_POSTURE_L2_SCALE,'lateral_std':FRESH_FLAT_MANEUVER_LAT_STD,
                'yaw_weight':FRESH_FLAT_MANEUVER_YAW_WEIGHT})
    # 20x leg damping on flat only (unlocked to 1x on 40-deg slopes/stairs/boxes/rough/wave).
    leg_joint_vel_l2=RewardTermCfg(func=mdp.smooth_terrain_leg_vel_l2,weight=FRESH_LEG_JOINT_VEL_L2_WEIGHT,
        params={'command_name':'base_velocity','asset_cfg':LEGS,'smooth_scale':FRESH_SMOOTH_LEG_VEL_SCALE,
                'smooth_terrains':('flat',),'lateral_std':FRESH_FLAT_MANEUVER_LAT_STD,
                'yaw_weight':FRESH_FLAT_MANEUVER_YAW_WEIGHT})
    # 4-wheel grounding on flat & locally-flat stair landings (-1.50/wheel, yaw_weight=0.0 so turns stay grounded; vy free) + slope/stairs_down rolling.
    flat_wheel_airborne=RewardTermCfg(func=mdp.smooth_terrain_wheel_airborne,weight=FRESH_FLAT_WHEEL_AIRBORNE_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N,
                'smooth_terrains':mdp.SMOOTH_ROLLING_TERRAINS,'slope_scale':FRESH_SLOPE_WHEEL_AIR_SCALE,
                'stairs_down_scale':FRESH_STAIRS_DOWN_WHEEL_AIR_SCALE,'crossfall_scale':0.,
                'command_name':'base_velocity','lateral_std':FRESH_FLAT_MANEUVER_LAT_STD,
                'yaw_weight':FRESH_FLAT_MANEUVER_YAW_WEIGHT,
                'height_sensor_name':'height_scanner','flat_z_span_threshold':FRESH_FLAT_LOCAL_Z_SPAN_M})
    # v0.4.4 stair posture, anti-dangling & wheel discipline (strictly non-positive, L/R mirror invariant, 0.0 on clean motion).
    knee_over_chassis=RewardTermCfg(func=mdp.knee_over_chassis_penalty,weight=FRESH_KNEE_OVER_CHASSIS_WEIGHT,
        params={'asset_cfg':CALF_LINKS,'max_knee_z_b':FRESH_KNEE_OVER_CHASSIS_MAX_Z_M,
                'l1_scale':FRESH_KNEE_OVER_CHASSIS_L1_SCALE,'max_penalty':FRESH_KNEE_OVER_CHASSIS_MAX_PENALTY})
    calf_forward_elbow=RewardTermCfg(func=mdp.calf_forward_elbow_guard,weight=FRESH_CALF_FORWARD_ELBOW_WEIGHT,
        params={'calf_cfg':CALF_LINKS,'foot_cfg':FOOT_LINKS,'min_forward_x':FRESH_CALF_FORWARD_MIN_X,
                'l1_scale':FRESH_CALF_FORWARD_L1_SCALE,'max_penalty':FRESH_CALF_FORWARD_MAX_PENALTY})
    wheel_hang_penalty=RewardTermCfg(func=mdp.excess_air_time_penalty,weight=FRESH_EXCESS_AIR_TIME_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'max_air_time':FRESH_EXCESS_AIR_TIME_MAX_S,
                'max_penalty':FRESH_EXCESS_AIR_TIME_MAX_PENALTY})
    airborne_wheel_vel_l2=RewardTermCfg(func=mdp.airborne_wheel_vel_l2,weight=FRESH_AIRBORNE_WHEEL_VEL_WEIGHT,
        params={'asset_cfg':WHEELS,'sensor_cfg':WHEEL_CONTACTS,'command_name':'base_velocity',
                'wheel_radius':THUNDER_WHEEL_RADIUS_M,'axis_signs':URDF_WHEEL_AXIS_SIGNS,
                'track_half_width':FRESH_AIRBORNE_WHEEL_TRACK_HALF_WIDTH_M,
                'deadband':FRESH_AIRBORNE_WHEEL_VEL_DEADBAND_MPS,
                'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N,
                'max_penalty':FRESH_AIRBORNE_WHEEL_VEL_MAX_PENALTY})
    wheel_slip_l2=RewardTermCfg(func=mdp.wheel_slip_l2,weight=WHEEL_SLIP_L2_WEIGHT,
        params={'asset_cfg':WHEEL_SLIP_ROBOT,'sensor_cfg':WHEEL_CONTACTS,
                'wheel_radius':THUNDER_WHEEL_RADIUS_M,'axis_signs':URDF_WHEEL_AXIS_SIGNS,
                'deadband':WHEEL_SLIP_DEADBAND_MPS,'force_threshold':FRESH_WHEEL_CONTACT_THRESHOLD_N,
                'lat_deadband':WHEEL_SLIP_LAT_DEADBAND_MPS,'lat_scale':WHEEL_SLIP_LAT_SCALE,
                'max_penalty':WHEEL_SLIP_MAX_PENALTY})
    wheel_riser_stumble=RewardTermCfg(func=mdp.wheel_riser_stumble,weight=FRESH_WHEEL_RISER_STUMBLE_WEIGHT,
        params={'sensor_cfg':WHEEL_CONTACTS,'ratio':FRESH_WHEEL_RISER_STUMBLE_RATIO,
                'threshold':FRESH_WHEEL_RISER_STUMBLE_THRESHOLD_N,
                'force_scale':FRESH_WHEEL_RISER_STUMBLE_FORCE_SCALE_N,
                'max_force_penalty':FRESH_WHEEL_RISER_STUMBLE_MAX_FORCE_PENALTY,
                'max_total_penalty':FRESH_WHEEL_RISER_STUMBLE_MAX_TOTAL})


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
        'terrains':('pyramid_stairs_inv','hf_pyramid_slope_inv'),'margin':CLIMB_TILE_EXIT_MARGIN_M})
    stair_base_contact=TerminationTermCfg(func=mdp.base_contact,params={
        'threshold':FRESH_BASE_CONTACT_TERM_THRESHOLD_N,
        'sensor_cfg':SceneEntityCfg('contact_forces',body_names='base_link')})
    body_inverted=TerminationTermCfg(func=mdp.body_inverted)


@configclass
class CurriculumCfg:
    terrain_levels=CurriculumTermCfg(func=mdp.terrain_levels)


@configclass
class FreshCurriculumCfg(CurriculumCfg):
    terrain_levels=CurriculumTermCfg(func=ThunderTerrainLevels)
    base_linear_velocity_z=CurriculumTermCfg(func=thunder_gradual_reward_weight_modification,
        params={'term_name':'lin_vel_z_l2','initial_weight':-2.,'final_weight':0.,
                'start_it':0,'end_it':FRESH_LIN_VEL_Z_END_IT})
    base_height=CurriculumTermCfg(func=thunder_gradual_reward_weight_modification,
        params={'term_name':'cropped_ground_height','initial_weight':FRESH_HEIGHT_INIT_WEIGHT,
                'final_weight':FRESH_HEIGHT_INIT_WEIGHT*FRESH_HEIGHT_FINAL_SCALE,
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
        l1_scale=FRESH_HEIGHT_L1_SCALE)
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
            'ramp_stair_oblique_max_rad': RAMP_STAIR_OBLIQUE_MAX_RAD,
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
        if getattr(self.actions,'joint_vel',None) is not None and hasattr(self.actions.joint_vel,'max_delay_steps'):
            self.actions.joint_vel.max_delay_steps=0
        if getattr(self.commands,'base_velocity',None) is not None and hasattr(self.commands.base_velocity,'enable_aggressive_bursts'):
            self.commands.base_velocity.enable_aggressive_bursts=False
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
