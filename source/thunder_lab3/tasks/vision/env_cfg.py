"""Thunder V5 AME-2 Vision Teacher (Phase 1) and Depth+LiDAR Student (Phase 2) environment configs."""
from __future__ import annotations

import math
import os
from dataclasses import replace

import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp as lab_mdp
from isaaclab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab_newton.physics import (
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonShapeCfg,
)
from go2_rl_lab.tasks.mixed.mdp.events import reset_root_state_uniform as go2_reset_root_state_uniform
from go2_rl_lab.tasks.mixed.mdp import rewards as go2_rewards

from thunder_lab3.assets.contract import POSE, POSE_SPAWN_HEIGHT
from thunder_lab3.assets.robot import robot_cfg
from thunder_lab3.tasks.thunder.config import (
    ACTION_DELAY_MAX_STEPS,
    CONTACT_FORCE_THRESHOLD_N,
    DEFAULT_ROBOT_FRICTION,
    FRESH_ACTION_SMOOTHNESS_L2_WEIGHT,
    FRESH_FLAT_ORIENTATION_L2_WEIGHT,
    FRESH_FLAT_POSTURE_SCALE,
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
    FRESH_POSTURE_L2_SCALE,
    FRESH_SLOPE_POSTURE_SCALE,
    FRESH_SMOOTH_SYMMETRY_LAT_STD,
    FRESH_SMOOTH_SYMMETRY_WEIGHT,
    FRESH_STAIRS_DOWN_POSTURE_SCALE,
    FRESH_STAND_STILL_POSTURE_SCALE,
    FRESH_TARGET_HEIGHT,
    FRESH_TRACK_YAW_STD,
    FRESH_WHEEL_TORQUES_L2_WEIGHT,
    KNEE_COLLAPSE_GUARD_L2_WEIGHT,
    KNEE_COLLAPSE_MIN_CALF_RAD,
    LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S,
    OBS_DELAY_MAX_STEPS,
    PHYSICS_SCHEMA,
    TERRAIN_BASE_FRICTION,
    THUNDER_WHEEL_RADIUS_M,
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
)
from thunder_lab3.tasks.thunder.mdp import terms as thunder_mdp
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, LEG_JOINTS, WHEEL_BODIES
from thunder_lab3.tasks.thunder.mdp.randomization import configure_randomization
from thunder_lab3.tasks.thunder.scene_cfg import ActionsCfg, fresh_actions_cfg

from .config import (
    POLICY_MAP_RES_M,
    POLICY_MAP_X_MID_M,
    POLICY_MAP_X_SPAN_M,
    POLICY_MAP_Y_SPAN_M,
    TEACHER_MAP_NOISE_STD_M,
    VISION_BASE_HEIGHT_WEIGHT,
    VISION_BASE_ILLEGAL_CONTACT_N,
    VISION_CLIMB_AIRBORNE_WEIGHT,
    VISION_CLIMB_BILATERAL_SYNC_DEADBAND_RAD,
    VISION_CLIMB_BILATERAL_SYNC_REAR_SCALE,
    VISION_CLIMB_BILATERAL_SYNC_WEIGHT,
    VISION_CLIMB_BRIDGING_KICK_WEIGHT,
    VISION_CLIMB_FRONT_OVERSHOOT_L1_SCALE,
    VISION_CLIMB_FRONT_OVERSHOOT_MARGIN_M,
    VISION_CLIMB_FRONT_OVERSHOOT_WEIGHT,
    VISION_CLIMB_ON_SUMMIT_CLEAN_WEIGHT,
    VISION_CLIMB_PROGRESS_WEIGHT,
    VISION_CLIMB_REAR_TRAILING_WEIGHT,
    VISION_CLIMB_SUMMIT_SUCCESS_WEIGHT,
    VISION_CLIMB_VZ_EXCESS_WEIGHT,
    VISION_CLIMB_WHEEL_HEIGHT_SYNC_DEADBAND_M,
    VISION_CLIMB_WHEEL_HEIGHT_SYNC_REAR_SCALE,
    VISION_CLIMB_WHEEL_HEIGHT_SYNC_WEIGHT,
    VISION_DESCENT_KNEE_LOCK_DEADBAND_RAD,
    VISION_DESCENT_KNEE_LOCK_WEIGHT,
    VISION_EPISODE_LENGTH_S,
    VISION_EVAL_TERRAIN_MAP,
    VISION_GAP_BRIDGE_WEIGHT,
    VISION_GAP_LEAP_WEIGHT,
    VISION_LIN_VEL_Z_WEIGHT,
    VISION_MAX_INIT_TERRAIN_LEVEL,
    VISION_NUM_ROWS,
    VISION_OBSTACLE_STRIDE_WEIGHT,
    VISION_OBSTACLE_TROT_WEIGHT,
    VISION_PARKOUR_REBOUND_WEIGHT,
    VISION_PARKOUR_STALL_WEIGHT,
    VISION_STAIRS_SYNC_HOP_WEIGHT,
    VISION_STUDENT_HIST_LEN,
    VISION_STUDENT_NUM_ENVS,
    VISION_TEACHER_NUM_ENVS,
    VISION_TERRAIN_SCHEMA,
    VISION_TRACK_LIN_WEIGHT,
    VISION_TRACK_YAW_WEIGHT,
    VISION_UNDESIRED_CONTACT_WEIGHT,
    VISION_WHEEL_EDGE_PENALTY_WEIGHT,
)
from .mdp.commands_and_curriculum import (
    VisionTerrainLevels,
    VisionVelocityCommandCfg,
    bad_orientation_vision,
    corridor_deviation_termination,
    non_climb_base_contact_vision,
    parkour_stagnation_termination,
    pit_fall_termination,
    reset_vision_aligned,
    vision_tile_exit_timeout,
)
from .mdp.observations import (
    StudentPropHistTerm,
    critic_contacts_obs,
    critic_mapping_obs,
    critic_prop_obs,
    neural_map_obs,
    student_cmds_obs,
    teacher_mapping_obs,
    teacher_prop_obs,
)
from .mdp.rewards import (
    SMOOTH_ROLLING_VISION_TERRAINS,
    VisionClimbProgress,
    VisionObstacleStrideClearance,
    airborne_wheel_spin_l2,
    leg_torque_barrier_l2,
    parkour_rebound_penalty,
    parkour_stall_penalty,
    vision_action_smoothness_l2,
    vision_base_height_l2,
    vision_climb_airborne_misbehavior,
    vision_climb_bilateral_leg_sync_l2,
    vision_climb_bridging_kick_penalty,
    vision_climb_front_wheel_overshoot_l2,
    vision_climb_rear_leg_trailing_l2,
    vision_climb_vertical_vel_excess_l2,
    vision_climb_wheel_height_sync_l2,
    vision_descent_knee_lock_l2,
    vision_gap_ballistic_leap,
    vision_gap_bridge_penalty,
    vision_hip_deviation_l1,
    vision_knee_collapse_guard_l2,
    vision_lin_vel_z_l2,
    vision_obstacle_trot_cadence,
    vision_orientation_l2,
    vision_posture_l1,
    vision_smooth_symmetry_l2,
    vision_smooth_wheel_air_penalty,
    vision_stairs_sync_hop_penalty,
    vision_track_lin_vel_xy_exp,
    vision_undesired_contacts,
    wheel_edge_penalty,
)
from .sensors import DepthLidarNeuralMapSensorCfg, front_depth_camera_cfg, front_lidar_cfg
from .terrains import ThunderVisionTerrainImporterCfg, vision_terrain_cfg

LEGS = SceneEntityCfg("robot", joint_names=list(LEG_JOINTS), preserve_order=True)
HIPS = SceneEntityCfg("robot", joint_names=["fr_hip_joint", "fl_hip_joint", "rr_hip_joint", "rl_hip_joint"], preserve_order=True)
CALVES = SceneEntityCfg("robot", joint_names=["fr_calf_joint", "fl_calf_joint", "rr_calf_joint", "rl_calf_joint"], preserve_order=True)
THIGH_CALF = SceneEntityCfg("robot", joint_names=[j for j in LEG_JOINTS if not j.endswith("_hip_joint")], preserve_order=True)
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
ALL_THIGHS = SceneEntityCfg(
    "robot",
    joint_names=["fr_thigh_joint", "fl_thigh_joint", "rr_thigh_joint", "rl_thigh_joint"],
    preserve_order=True,
)
REAR_THIGHS = SceneEntityCfg("robot", joint_names=["rr_thigh_joint", "rl_thigh_joint"], preserve_order=True)
REAR_LEGS = SceneEntityCfg(
    "robot",
    joint_names=["rr_thigh_joint", "rl_thigh_joint", "rr_calf_joint", "rl_calf_joint"],
    preserve_order=True,
)
WHEELS = SceneEntityCfg("robot", joint_names=list(JOINTS[12:]), preserve_order=True)
WHEEL_BODIES_CFG = SceneEntityCfg("robot", body_names=list(WHEEL_BODIES), preserve_order=True)
FRONT_WHEEL_BODIES_CFG = SceneEntityCfg("robot", body_names=["fr_foot_Link", "fl_foot_Link"], preserve_order=True)
WHEEL_SLIP_ROBOT = SceneEntityCfg("robot", joint_names=list(JOINTS[12:]), body_names=list(WHEEL_BODIES), preserve_order=True)
WHEEL_CONTACTS = SceneEntityCfg("contact_forces", body_names=list(WHEEL_BODIES), preserve_order=True)
NONWHEEL_CONTACTS = SceneEntityCfg("contact_forces", body_names=["^(?!.*_foot_Link).*"])
BASE_CONTACTS = SceneEntityCfg("contact_forces", body_names=["base_link"])


@configclass
class VisionTeacherSceneCfg(InteractiveSceneCfg):
    """Phase 1 Teacher scene: exact 36x17 height scanner + 20x20 parkour terrain (no depth/LiDAR raycast overhead)."""

    terrain = ThunderVisionTerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=None,
        max_init_terrain_level=VISION_MAX_INIT_TERRAIN_LEVEL,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="average",
            static_friction=TERRAIN_BASE_FRICTION,
            dynamic_friction=TERRAIN_BASE_FRICTION,
            restitution=0.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.46, 0.50, 0.54),
            roughness=0.90,
            metallic=0.0,
        ),
        debug_vis=False,
    )
    robot = None
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", update_period=0.005, history_length=4, track_air_time=True)
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(POLICY_MAP_X_MID_M, 0.0, 20.0)),
        pattern_cfg=patterns.GridPatternCfg(
            resolution=POLICY_MAP_RES_M,
            size=(POLICY_MAP_X_SPAN_M, POLICY_MAP_Y_SPAN_M),
        ),
        ray_alignment="yaw",
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
        max_distance=100.0,
        update_period=0.02,
    )


@configclass
class VisionStudentSceneCfg(VisionTeacherSceneCfg):
    """Phase 2 Student scene: adds camera1_Link D435i + lidar1_Link Mid-360 + fused AME-2 neural map sensor."""

    front_depth_camera = front_depth_camera_cfg()
    front_lidar = front_lidar_cfg()
    neural_map = DepthLidarNeuralMapSensorCfg()


@configclass
class VisionTeacherObservationsCfg:
    @configclass
    class TeacherProp(ObservationGroupCfg):
        frame = ObservationTermCfg(func=teacher_prop_obs, params={"enable_noise": True})
        enable_corruption = False
        concatenate_terms = True

    @configclass
    class TeacherMapping(ObservationGroupCfg):
        grid = ObservationTermCfg(
            func=teacher_mapping_obs,
            params={"sensor_cfg": SceneEntityCfg("height_scanner"), "enable_noise": True},
        )
        enable_corruption = False
        concatenate_terms = True

    @configclass
    class CriticProp(ObservationGroupCfg):
        frame = ObservationTermCfg(func=critic_prop_obs)
        enable_corruption = False
        concatenate_terms = True

    @configclass
    class CriticContacts(ObservationGroupCfg):
        contacts = ObservationTermCfg(
            func=critic_contacts_obs,
            params={"sensor_cfg": SceneEntityCfg("contact_forces"), "force_threshold": 5.0},
        )
        enable_corruption = False
        concatenate_terms = True

    @configclass
    class CriticMapping(ObservationGroupCfg):
        grid = ObservationTermCfg(
            func=critic_mapping_obs,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        )
        enable_corruption = False
        concatenate_terms = True

    teacher_prop = TeacherProp()
    teacher_mapping = TeacherMapping()
    critic_prop = CriticProp()
    critic_contacts = CriticContacts()
    critic_mapping = CriticMapping()


@configclass
class VisionStudentObservationsCfg(VisionTeacherObservationsCfg):
    """Includes Student LSIO + fused neural map alongside Teacher groups (for Phase 2 PPO_IL distillation)."""

    @configclass
    class StudentPropHist(ObservationGroupCfg):
        hist = ObservationTermCfg(
            func=StudentPropHistTerm,
            params={
                "hist_len": VISION_STUDENT_HIST_LEN,
                "max_delay_steps": OBS_DELAY_MAX_STEPS,
                "enable_corruption": True,
            },
        )
        enable_corruption = False
        concatenate_terms = True

    @configclass
    class StudentCmds(ObservationGroupCfg):
        cmds = ObservationTermCfg(func=student_cmds_obs)
        enable_corruption = False
        concatenate_terms = True

    @configclass
    class NeuralMap(ObservationGroupCfg):
        grid = ObservationTermCfg(
            func=neural_map_obs,
            params={"sensor_cfg": SceneEntityCfg("neural_map")},
        )
        enable_corruption = False
        concatenate_terms = True

    student_prop_hist = StudentPropHist()
    student_cmds = StudentCmds()
    neural_map = NeuralMap()


@configclass
class VisionCommandsCfg:
    base_velocity = VisionVelocityCommandCfg()


@configclass
class VisionEventsCfg:
    reset_scene = EventTermCfg(func=lab_mdp.reset_scene_to_default, mode="reset")
    reset_root = EventTermCfg(
        func=reset_vision_aligned,
        mode="reset",
        params={
            "pose_range": {"x": (-0.35, 0.35), "y": (-0.35, 0.35), "z": (0.0, 0.04), "roll": (-0.08, 0.08), "pitch": (-0.08, 0.08), "yaw": (-math.pi, math.pi)},
            "velocity_range": {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")},
        },
    )


@configclass
class VisionRewardsCfg:
    # Command tracking (allows voluntary forward takeoff sprint near gap chasms)
    track_lin_vel_xy_exp = RewardTermCfg(
        func=vision_track_lin_vel_xy_exp,
        weight=VISION_TRACK_LIN_WEIGHT,
        params={"command_name": "base_velocity", "std": 0.50, "gap_sprint_margin_mps": 1.00},
    )
    track_ang_vel_z_exp = RewardTermCfg(
        func=go2_rewards.track_ang_vel_z_exp,
        weight=VISION_TRACK_YAW_WEIGHT,
        params={"command_name": "base_velocity", "std": FRESH_TRACK_YAW_STD},
    )

    # Ported v0.4.2 grounded symmetric high-platform climb & controlled drop-down core
    climb_progress = RewardTermCfg(
        func=VisionClimbProgress,
        weight=VISION_CLIMB_PROGRESS_WEIGHT,
        params={"sensor_cfg": WHEEL_CONTACTS, "asset_cfg": WHEEL_BODIES_CFG, "mode": "progress"},
    )
    climb_summit_success = RewardTermCfg(
        func=VisionClimbProgress,
        weight=VISION_CLIMB_SUMMIT_SUCCESS_WEIGHT,
        params={"sensor_cfg": WHEEL_CONTACTS, "asset_cfg": WHEEL_BODIES_CFG, "mode": "summit"},
    )
    climb_on_summit_clean = RewardTermCfg(
        func=VisionClimbProgress,
        weight=VISION_CLIMB_ON_SUMMIT_CLEAN_WEIGHT,
        params={"sensor_cfg": WHEEL_CONTACTS, "asset_cfg": WHEEL_BODIES_CFG, "mode": "on_summit_clean"},
    )
    climb_wheel_height_sync_l2 = RewardTermCfg(
        func=vision_climb_wheel_height_sync_l2,
        weight=VISION_CLIMB_WHEEL_HEIGHT_SYNC_WEIGHT,
        params={
            "asset_cfg": WHEEL_BODIES_CFG,
            "deadband_m": VISION_CLIMB_WHEEL_HEIGHT_SYNC_DEADBAND_M,
            "rear_scale": VISION_CLIMB_WHEEL_HEIGHT_SYNC_REAR_SCALE,
        },
    )
    climb_bilateral_leg_sync_l2 = RewardTermCfg(
        func=vision_climb_bilateral_leg_sync_l2,
        weight=VISION_CLIMB_BILATERAL_SYNC_WEIGHT,
        params={
            "asset_cfg": THIGH_CALF_PAIRS,
            "deadband_rad": VISION_CLIMB_BILATERAL_SYNC_DEADBAND_RAD,
            "rear_scale": VISION_CLIMB_BILATERAL_SYNC_REAR_SCALE,
        },
    )
    climb_front_wheel_overshoot_l2 = RewardTermCfg(
        func=vision_climb_front_wheel_overshoot_l2,
        weight=VISION_CLIMB_FRONT_OVERSHOOT_WEIGHT,
        params={
            "asset_cfg": FRONT_WHEEL_BODIES_CFG,
            "margin_m": VISION_CLIMB_FRONT_OVERSHOOT_MARGIN_M,
            "l1_scale": VISION_CLIMB_FRONT_OVERSHOOT_L1_SCALE,
        },
    )
    climb_bridging_kick_penalty = RewardTermCfg(
        func=vision_climb_bridging_kick_penalty,
        weight=VISION_CLIMB_BRIDGING_KICK_WEIGHT,
        params={
            "front_wheels_cfg": FRONT_WHEEL_BODIES_CFG,
            "wheel_sensor_cfg": WHEEL_CONTACTS,
            "rear_legs_cfg": REAR_LEGS,
        },
    )
    climb_airborne_misbehavior = RewardTermCfg(
        func=vision_climb_airborne_misbehavior,
        weight=VISION_CLIMB_AIRBORNE_WEIGHT,
        params={"sensor_cfg": WHEEL_CONTACTS, "asset_cfg": LEGS},
    )
    climb_vertical_vel_excess_l2 = RewardTermCfg(
        func=vision_climb_vertical_vel_excess_l2,
        weight=VISION_CLIMB_VZ_EXCESS_WEIGHT,
    )
    climb_rear_leg_trailing_l2 = RewardTermCfg(
        func=vision_climb_rear_leg_trailing_l2,
        weight=VISION_CLIMB_REAR_TRAILING_WEIGHT,
        params={"asset_cfg": ALL_THIGHS},
    )
    descent_knee_lock_l2 = RewardTermCfg(
        func=vision_descent_knee_lock_l2,
        weight=VISION_DESCENT_KNEE_LOCK_WEIGHT,
        params={
            "asset_cfg": CALVES,
            "sensor_cfg": WHEEL_CONTACTS,
            "deadband_rad": VISION_DESCENT_KNEE_LOCK_DEADBAND_RAD,
        },
    )
    wheel_edge_penalty = RewardTermCfg(
        func=wheel_edge_penalty,
        weight=VISION_WHEEL_EDGE_PENALTY_WEIGHT,
        params={"sensor_cfg": WHEEL_CONTACTS, "asset_cfg": WHEEL_BODIES_CFG},
    )
    parkour_stall = RewardTermCfg(func=parkour_stall_penalty, weight=VISION_PARKOUR_STALL_WEIGHT)
    parkour_rebound = RewardTermCfg(func=parkour_rebound_penalty, weight=VISION_PARKOUR_REBOUND_WEIGHT)

    # Gap ballistic leap vs flat straddle-bridge discipline
    gap_ballistic_leap = RewardTermCfg(
        func=vision_gap_ballistic_leap,
        weight=VISION_GAP_LEAP_WEIGHT,
        params={"sensor_cfg": WHEEL_CONTACTS, "asset_cfg": WHEEL_BODIES_CFG},
    )
    gap_bridge_penalty = RewardTermCfg(
        func=vision_gap_bridge_penalty,
        weight=VISION_GAP_BRIDGE_WEIGHT,
        params={"sensor_cfg": WHEEL_CONTACTS, "asset_cfg": WHEEL_BODIES_CFG},
    )

    # Wheel-leg rolling vs alternating stepping discipline (blocks stair rabbit-hopping)
    smooth_wheel_air = RewardTermCfg(
        func=vision_smooth_wheel_air_penalty,
        weight=-1.0,
        params={"sensor_cfg": WHEEL_CONTACTS},
    )
    obstacle_stride = RewardTermCfg(
        func=VisionObstacleStrideClearance,
        weight=VISION_OBSTACLE_STRIDE_WEIGHT,
        params={
            "sensor_cfg": WHEEL_CONTACTS,
            "asset_cfg": WHEEL_BODIES_CFG,
            "min_air_s": 0.05,
            "max_air_s": 0.26,
            "min_clear_m": 0.03,
            "full_clear_m": 0.09,
        },
    )
    obstacle_trot = RewardTermCfg(
        func=vision_obstacle_trot_cadence,
        weight=VISION_OBSTACLE_TROT_WEIGHT,
        params={"sensor_cfg": WHEEL_CONTACTS, "asset_cfg": WHEEL_BODIES_CFG},
    )
    stairs_sync_hop_penalty = RewardTermCfg(
        func=vision_stairs_sync_hop_penalty,
        weight=VISION_STAIRS_SYNC_HOP_WEIGHT,
        params={"sensor_cfg": WHEEL_CONTACTS, "asset_cfg": WHEEL_BODIES_CFG},
    )
    wheel_slip_l2 = RewardTermCfg(
        func=thunder_mdp.wheel_slip_l2,
        weight=WHEEL_SLIP_L2_WEIGHT,
        params={
            "asset_cfg": WHEEL_SLIP_ROBOT,
            "sensor_cfg": WHEEL_CONTACTS,
            "wheel_radius": THUNDER_WHEEL_RADIUS_M,
            "axis_signs": URDF_WHEEL_AXIS_SIGNS,
            "deadband": WHEEL_SLIP_DEADBAND_MPS,
        },
    )
    airborne_wheel_spin_l2 = RewardTermCfg(
        func=airborne_wheel_spin_l2,
        weight=-0.25,
        params={"asset_cfg": WHEELS, "sensor_cfg": WHEEL_CONTACTS},
    )
    wheel_action_rate_l2 = RewardTermCfg(func=thunder_mdp.wheel_action_rate_l2, weight=WHEEL_ACTION_RATE_L2_WEIGHT)

    # Context-gated posture, height, vertical damping, and hardware torque/knee/contact safety
    base_height = RewardTermCfg(
        func=vision_base_height_l2,
        weight=VISION_BASE_HEIGHT_WEIGHT,
        params={
            "target_height": FRESH_TARGET_HEIGHT,
            "tolerance": FRESH_HEIGHT_TOLERANCE,
        },
    )
    hip_pos_penalty_l1 = RewardTermCfg(
        func=vision_hip_deviation_l1,
        weight=FRESH_HIP_POS_PENALTY_WEIGHT,
        params={
            "command_name": "base_velocity",
            "asset_cfg": HIPS,
            "straight_scale": FRESH_HIP_STRAIGHT_SCALE,
            "tuck_target_rad": FRESH_HIP_TUCK_TARGET_RAD,
            "lateral_std": FRESH_HIP_LATERAL_STD,
            "l2_scale": FRESH_HIP_L2_SCALE,
            "outward_l1_scale": FRESH_HIP_OUTWARD_L1_SCALE,
            "outward_l2_scale": FRESH_HIP_OUTWARD_L2_SCALE,
            "over_inward_rad": FRESH_HIP_OVER_INWARD_RAD,
            "over_inward_l2_scale": FRESH_HIP_OVER_INWARD_L2_SCALE,
            "active_parkour_scale": 0.30,
            "chasm_leap_scale": 0.40,
        },
    )
    flat_orientation_l2 = RewardTermCfg(
        func=vision_orientation_l2,
        weight=FRESH_FLAT_ORIENTATION_L2_WEIGHT,
        params={
            "chasm_max_pitch_deg": 38.0,
            "chasm_roll_scale": 1.50,
            "chasm_pitch_scale": 0.25,
            "inclined_max_pitch_deg": 36.0,
            "inclined_max_roll_deg": 10.0,
            "inclined_scale": 0.70,
            "climb_roll_scale": 2.00,
            "climb_over_pitch_scale": 3.20,
            "drop_max_pitch_deg": 48.0,
            "drop_pitch_scale": 0.40,
        },
    )
    joint_pos_penalty_l1 = RewardTermCfg(
        func=vision_posture_l1,
        weight=FRESH_JOINT_POS_PENALTY_WEIGHT,
        params={
            "command_name": "base_velocity",
            "asset_cfg": THIGH_CALF,
            "flat_moving_scale": FRESH_FLAT_POSTURE_SCALE,
            "stand_still_scale": FRESH_STAND_STILL_POSTURE_SCALE,
            "slope_scale": 10.0,
            "stairs_down_scale": FRESH_STAIRS_DOWN_POSTURE_SCALE,
            "stairs_up_scale": 3.5,
            "l2_scale": FRESH_POSTURE_L2_SCALE,
            "leap_deadband_rad": 1.25,
            "leap_excess_scale": 0.50,
            "climb_flat_scale": 0.60,
            "climb_deadband_rad": 1.05,
            "climb_excess_scale": 1.0,
        },
    )
    smooth_symmetry_l2 = RewardTermCfg(
        func=vision_smooth_symmetry_l2,
        weight=FRESH_SMOOTH_SYMMETRY_WEIGHT,
        params={
            "command_name": "base_velocity",
            "asset_cfg": LEGS,
            "lateral_std": FRESH_SMOOTH_SYMMETRY_LAT_STD,
            "smooth_terrains": SMOOTH_ROLLING_VISION_TERRAINS,
            "leap_terrains": ("gap", "balance_beam", "climb_down"),
            "leap_scale": 0.18,
            "climb_flat_scale": 0.50,
            "climb_active_scale": 0.0,
        },
    )
    knee_collapse_guard_l2 = RewardTermCfg(
        func=vision_knee_collapse_guard_l2,
        weight=KNEE_COLLAPSE_GUARD_L2_WEIGHT,
        params={
            "asset_cfg": CALVES,
            "min_calf_rad": KNEE_COLLAPSE_MIN_CALF_RAD,
            "smooth_terrains": SMOOTH_ROLLING_VISION_TERRAINS,
        },
    )
    lin_vel_z_l2 = RewardTermCfg(func=vision_lin_vel_z_l2, weight=VISION_LIN_VEL_Z_WEIGHT)
    ang_vel_xy_l2 = RewardTermCfg(func=thunder_mdp.angular_xy, weight=-0.04)
    joint_torques_l2 = RewardTermCfg(func=lab_mdp.joint_torques_l2, weight=FRESH_JOINT_TORQUES_L2_WEIGHT, params={"asset_cfg": THIGH_CALF})
    wheel_torques_l2 = RewardTermCfg(func=lab_mdp.joint_torques_l2, weight=FRESH_WHEEL_TORQUES_L2_WEIGHT, params={"asset_cfg": WHEELS})
    leg_torque_barrier = RewardTermCfg(func=leg_torque_barrier_l2, weight=-0.30, params={"asset_cfg": LEGS})
    joint_acc_l2 = RewardTermCfg(func=go2_rewards.clipped_joint_acc_l2, weight=-3.0e-7, params={"asset_cfg": LEGS, "max_penalty": 1.0e8})
    joint_power = RewardTermCfg(func=go2_rewards.joint_power, weight=-1.5e-5, params={"asset_cfg": LEGS})
    joint_pos_limits = RewardTermCfg(func=lab_mdp.joint_pos_limits, weight=-2.0, params={"asset_cfg": LEGS})
    action_rate_l2 = RewardTermCfg(func=go2_rewards.clipped_action_rate_l2, weight=-0.01, params={"max_penalty": 20.0})
    action_smoothness_l2 = RewardTermCfg(
        func=vision_action_smoothness_l2,
        weight=FRESH_ACTION_SMOOTHNESS_L2_WEIGHT,
        params={"max_penalty": 50.0, "parkour_scale": 0.35},
    )
    contact_forces = RewardTermCfg(
        func=lab_mdp.contact_forces,
        weight=-0.01,
        params={"threshold": CONTACT_FORCE_THRESHOLD_N, "sensor_cfg": WHEEL_CONTACTS},
    )
    undesired_contacts = RewardTermCfg(
        func=vision_undesired_contacts,
        weight=VISION_UNDESIRED_CONTACT_WEIGHT,
        params={
            "threshold": UNDESIRED_CONTACT_THRESHOLD_N,
            "sensor_cfg": NONWHEEL_CONTACTS,
            "smooth_threshold": UNDESIRED_CONTACT_SMOOTH_THRESHOLD_N,
            "smooth_scale": UNDESIRED_CONTACT_SMOOTH_SCALE,
            "ascent_threshold": 80.0,
            "ascent_scale": 0.20,
            "force_scale": UNDESIRED_CONTACT_FORCE_SCALE_N,
            "max_force_penalty": UNDESIRED_CONTACT_MAX_FORCE_PENALTY,
            "max_total_penalty": UNDESIRED_CONTACT_MAX_TOTAL,
        },
    )


@configclass
class VisionCurriculumCfg:
    terrain_levels = CurriculumTermCfg(func=VisionTerrainLevels)


@configclass
class VisionTerminationsCfg:
    time_out = TerminationTermCfg(func=lab_mdp.time_out, time_out=True)
    tile_exit = TerminationTermCfg(func=vision_tile_exit_timeout, time_out=True)
    terrain_out_of_bounds = TerminationTermCfg(func=thunder_mdp.terrain_out_of_bounds, params={"distance_buffer": 3.0})
    pit_fall = TerminationTermCfg(func=pit_fall_termination)
    bad_orientation = TerminationTermCfg(func=bad_orientation_vision)
    corridor_deviation = TerminationTermCfg(func=corridor_deviation_termination)
    parkour_stagnation = TerminationTermCfg(func=parkour_stagnation_termination)
    base_contact = TerminationTermCfg(
        func=non_climb_base_contact_vision,
        params={"sensor_cfg": BASE_CONTACTS, "threshold": VISION_BASE_ILLEGAL_CONTACT_N},
    )


def _configure_vision_playback(cfg) -> None:
    cfg.curriculum = None
    if hasattr(cfg.terminations, "tile_exit"):
        cfg.terminations.tile_exit = None
    cfg.events.play_camera_reset = EventTermCfg(func=thunder_mdp.follow_play_camera, mode="reset")
    cfg.events.play_camera_interval = EventTermCfg(
        func=thunder_mdp.follow_play_camera,
        mode="interval",
        interval_range_s=(0.02, 0.02),
        is_global_time=True,
        resample_interval_on_reset=False,
    )
    choice = os.environ.get("NEWPOSE_EVAL_TERRAIN", "mixed")
    if choice != "mixed":
        if choice not in VISION_EVAL_TERRAIN_MAP:
            raise ValueError(f"Unknown NEWPOSE_EVAL_TERRAIN={choice!r}; expected one of {sorted(VISION_EVAL_TERRAIN_MAP)}")
        key = VISION_EVAL_TERRAIN_MAP[choice]
        selected = cfg.scene.terrain.terrain_generator.sub_terrains[key]
        selected.proportion = 1.0
        cfg.scene.terrain.terrain_generator.sub_terrains = {key: selected}
    level = os.environ.get("NEWPOSE_EVAL_LEVEL")
    if level is not None:
        lvl = int(level)
        if not 0 <= lvl < VISION_NUM_ROWS:
            raise ValueError(f"NEWPOSE_EVAL_LEVEL must be in 0..{VISION_NUM_ROWS - 1}")
        cfg.scene.terrain.fixed_level = lvl

    for name in list(vars(cfg.events)):
        if name.startswith("randomize_"):
            setattr(cfg.events, name, None)
    cfg.sim.physics.solver_cfg.body_com_buckets = None
    if getattr(cfg.actions, "joint_pos", None) is not None and hasattr(cfg.actions.joint_pos, "max_delay_steps"):
        cfg.actions.joint_pos.max_delay_steps = 0
    if getattr(cfg.actions, "joint_vel", None) is not None and hasattr(cfg.actions.joint_vel, "max_delay_steps"):
        cfg.actions.joint_vel.max_delay_steps = 0

    eval_mu = os.environ.get("NEWPOSE_EVAL_FRICTION")
    if eval_mu is not None:
        mu_val = float(eval_mu)
        if not math.isfinite(mu_val) or mu_val <= 0.0:
            raise ValueError(f"NEWPOSE_EVAL_FRICTION must be finite and positive, got {eval_mu!r}")
        fric_cfg = getattr(cfg.sim.physics.solver_cfg, "terrain_friction_floor", None)
        if fric_cfg is not None:
            fric_cfg.default_robot_mu = mu_val


@configclass
class ThunderVisionTeacherEnvCfg(ManagerBasedRLEnvCfg):
    """Phase 1: AME-2 Privileged Teacher over 20x20 Thunder V5 all-terrain + parkour suite."""

    scene: VisionTeacherSceneCfg = VisionTeacherSceneCfg(
        num_envs=VISION_TEACHER_NUM_ENVS, env_spacing=2.5, lazy_sensor_update=False
    )
    observations: VisionTeacherObservationsCfg = VisionTeacherObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: VisionCommandsCfg = VisionCommandsCfg()
    events: VisionEventsCfg = VisionEventsCfg()
    rewards: VisionRewardsCfg = VisionRewardsCfg()
    terminations: VisionTerminationsCfg = VisionTerminationsCfg()
    curriculum: VisionCurriculumCfg = VisionCurriculumCfg()

    compute_final_obs: bool = True
    is_finite_horizon: bool = False
    vision_terrain_schema: str = VISION_TERRAIN_SCHEMA
    vision_physics_schema: str = PHYSICS_SCHEMA

    def __post_init__(self) -> None:
        super().__post_init__()
        self.decimation = 4
        self.episode_length_s = VISION_EPISODE_LENGTH_S
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.scene.robot = robot_cfg(
            pose=POSE,
            spawn_height=POSE_SPAWN_HEIGHT,
            leg_velocity_limit=LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S,
        )
        self.scene.terrain.terrain_generator = vision_terrain_cfg()
        self.scene.terrain.physics_material = sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="average",
            static_friction=TERRAIN_BASE_FRICTION,
            dynamic_friction=TERRAIN_BASE_FRICTION,
            restitution=0.0,
        )
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physics = NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=512,
                nconmax=128,
                cone="pyramidal",
                impratio=1,
                integrator="implicitfast",
                update_data_interval=1,
                use_mujoco_contacts=False,
            ),
            collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
            default_shape_cfg=NewtonShapeCfg(margin=0.01),
        )
        self.actions = fresh_actions_cfg(max_delay_steps=ACTION_DELAY_MAX_STEPS)
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.contact_forces.history_length = self.decimation
        # Installs CoM buckets, 1:1 wheel margin compensation, AND two-layer ceramic-tile floor friction!
        configure_randomization(self)


@configclass
class ThunderVisionTeacherPlayEnvCfg(ThunderVisionTeacherEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.teacher_prop.frame.params = {"enable_noise": False}
        self.observations.teacher_mapping.grid.params = {
            "sensor_cfg": SceneEntityCfg("height_scanner"),
            "enable_noise": False,
        }
        _configure_vision_playback(self)


@configclass
class ThunderVisionStudentEnvCfg(ThunderVisionTeacherEnvCfg):
    """Phase 2: AME-2 LSIO Student with fused camera1_Link Depth + lidar1_Link Mid-360 Neural Map."""

    scene: VisionStudentSceneCfg = VisionStudentSceneCfg(
        num_envs=VISION_STUDENT_NUM_ENVS, env_spacing=2.5, lazy_sensor_update=False
    )
    observations: VisionStudentObservationsCfg = VisionStudentObservationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        # Keep teacher observations clean inside Student env so frozen JIT Teacher gives exact targets
        self.observations.teacher_prop.frame.params = {"enable_noise": False}
        self.observations.teacher_mapping.grid.params = {
            "sensor_cfg": SceneEntityCfg("height_scanner"),
            "enable_noise": False,
        }


@configclass
class ThunderVisionStudentPlayEnvCfg(ThunderVisionStudentEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.student_prop_hist.hist.params = {
            "hist_len": VISION_STUDENT_HIST_LEN,
            "max_delay_steps": 0,
            "enable_corruption": False,
        }
        self.scene.neural_map.enable_corruption = False
        self.scene.neural_map.enable_modality_dropout = False
        _configure_vision_playback(self)
