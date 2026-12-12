"""Environment configuration for Thunder-Handstand-Spin-v0 (handstand locomotion & Thomas-flare spin)."""
from __future__ import annotations

from dataclasses import replace
import os
from newton import ShapeFlags

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp as lab_mdp
from isaaclab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg

from go2_rl_lab.physics import BodyComBucketRandomizationCfg, RandomizedMJWarpSolverCfg
from go2_rl_lab.tasks.mixed.mdp import rewards as go2_rewards
from go2_rl_lab.tasks.mixed.mdp.events import randomize_action_joint_pos_offset
from go2_rl_lab.tasks.mixed.terrain import MeshFlatSlabTerrainCfg, PerSubTerrainSlopeThresholdGenerator

from thunder_lab3.assets.contract import POSE, POSE_SPAWN_HEIGHT, validate_urdf
from thunder_lab3.assets.robot import robot_cfg
from thunder_lab3.tasks.thunder.config import (
    CERAMIC_TILE_FRICTION_PROB,
    PER_SHAPE_FRICTION_JITTER_RANGE,
    TERRAIN_BASE_FRICTION,
)
from thunder_lab3.tasks.thunder.mdp import terms as thunder_terms
from thunder_lab3.tasks.thunder.mdp.friction_floor import parse_eval_friction
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, LEG_JOINTS, WHEEL_BODIES
from thunder_lab3.tasks.thunder.mdp.randomization import (
    TerrainFrictionFloorCfg,
    ThunderMJWarpSolverCfg,
    randomize_floor_material,
)

from .commands import HandstandSpinCommandCfg
from .config import (
    HANDSTAND_ACTION_DELAY_JITTER_PROB,
    HANDSTAND_ACTION_DELAY_MAX_STEPS,
    HANDSTAND_BASE_COM_BUCKETS,
    HANDSTAND_BASE_COM_RANGE,
    HANDSTAND_DEFAULT_NUM_ENVS,
    HANDSTAND_EFFORT_SCALE_LEG_RANGE,
    HANDSTAND_EFFORT_SCALE_WHEEL_RANGE,
    HANDSTAND_FRICTION_RANGE,
    HANDSTAND_HIP_ACTION_SCALE,
    HANDSTAND_HISTORY_LEN,
    HANDSTAND_JOINT_ARMATURE_LEG_RANGE,
    HANDSTAND_JOINT_FRICTION_LEG_RANGE,
    HANDSTAND_JOINT_FRICTION_WHEEL_RANGE,
    HANDSTAND_KD_SCALE_LEG_RANGE,
    HANDSTAND_KD_SCALE_WHEEL_RANGE,
    HANDSTAND_KP_SCALE_RANGE,
    HANDSTAND_LEG_ACTION_SCALE,
    HANDSTAND_LEG_TARGET_RATE_LIMIT,
    HANDSTAND_MASS_SCALE_RANGE,
    HANDSTAND_PHYSICS_SCHEMA,
    HANDSTAND_PUSH_ANG_VEL_RANGE,
    HANDSTAND_PUSH_INTERVAL_RANGE_S,
    HANDSTAND_PUSH_LIN_VEL_RANGE,
    HANDSTAND_SOLVER_NJMAX,
    HANDSTAND_TERRAIN_SCHEMA,
    HANDSTAND_WHEEL_ACTION_SCALE,
    PLAY_MODES,
)
from .mdp import rewards as hs_mdp
from .mdp.actions import DelayedJointPositionActionCfg, DelayedJointVelocityActionCfg
from .mdp.observations import NoisyHandstandFrame, handstand_critic_frame
from .mdp.resets import randomize_actuator_effort_limits, reset_handstand_hybrid

LEGS = SceneEntityCfg("robot", joint_names=list(LEG_JOINTS), preserve_order=True)
WHEELS = SceneEntityCfg("robot", joint_names=list(JOINTS[12:]), preserve_order=True)
WHEEL_BODIES_CFG = SceneEntityCfg("robot", body_names=list(WHEEL_BODIES), preserve_order=True)
FRONT_WHEELS = SceneEntityCfg("robot", joint_names=["fr_foot_joint", "fl_foot_joint"], preserve_order=True)
REAR_WHEELS = SceneEntityCfg("robot", joint_names=["rr_foot_joint", "rl_foot_joint"], preserve_order=True)
WHEEL_CONTACTS = SceneEntityCfg("contact_forces", body_names=list(WHEEL_BODIES), preserve_order=True)
NONWHEEL_CONTACTS = SceneEntityCfg("contact_forces", body_names=["^(?!.*_foot_Link).*"])
BASE_CONTACTS = SceneEntityCfg("contact_forces", body_names="base_link")


def flat_arena_terrain_cfg() -> TerrainGeneratorCfg:
    """Purely local flat slab mesh (used for deterministic showcase playback)."""
    return TerrainGeneratorCfg(
        class_type=PerSubTerrainSlopeThresholdGenerator,
        size=(32.0, 32.0),
        border_width=24.0,
        border_height=0.5,
        num_rows=1,
        num_cols=4,
        horizontal_scale=0.5,
        vertical_scale=0.005,
        slope_threshold=0.75,
        difficulty_range=(0.0, 0.0),
        use_cache=False,
        curriculum=True,
        color_scheme="none",
        sub_terrains={"flat": MeshFlatSlabTerrainCfg(proportion=1.0)},
    )


def sim2real_arena_terrain_cfg() -> TerrainGeneratorCfg:
    """Real-world floor generalization mix: 45% flat, 35% sustained +-3..5 deg waves, 20% +-1.5 cm micro-rough."""
    return TerrainGeneratorCfg(
        class_type=PerSubTerrainSlopeThresholdGenerator,
        size=(32.0, 32.0),
        border_width=24.0,
        border_height=0.5,
        num_rows=2,
        num_cols=5,
        horizontal_scale=0.25,
        vertical_scale=0.004,
        slope_threshold=0.75,
        difficulty_range=(0.0, 1.0),
        use_cache=False,
        curriculum=True,
        color_scheme="none",
        sub_terrains={
            "flat": MeshFlatSlabTerrainCfg(proportion=0.45),
            "gentle_wave": terrain_gen.HfWaveTerrainCfg(
                proportion=0.35, border_width=0.5, amplitude_range=(0.06, 0.15), num_waves=3
            ),
            "micro_rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.20, border_width=0.5, noise_range=(-0.015, 0.015), noise_step=0.005
            ),
        },
    )


@configclass
class HandstandSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=sim2real_arena_terrain_cfg(),
        collision_group=-1,
        visual_material=None,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="average",
            static_friction=TERRAIN_BASE_FRICTION,
            dynamic_friction=TERRAIN_BASE_FRICTION,
            restitution=0.0,
        ),
    )
    robot = None
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", update_period=0.005, history_length=4)


@configclass
class HandstandActionsCfg:
    joint_pos = DelayedJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(LEG_JOINTS),
        preserve_order=True,
        scale={".*_hip_joint": HANDSTAND_HIP_ACTION_SCALE, "^(?!.*_hip_joint).*": HANDSTAND_LEG_ACTION_SCALE},
        use_default_offset=True,
        clip={".*": (-100.0, 100.0)},
        min_delay=0,
        max_delay=HANDSTAND_ACTION_DELAY_MAX_STEPS,
        jitter_prob=HANDSTAND_ACTION_DELAY_JITTER_PROB,
        max_target_rate_rad_s=HANDSTAND_LEG_TARGET_RATE_LIMIT,
    )
    joint_vel = DelayedJointVelocityActionCfg(
        asset_name="robot",
        joint_names=list(JOINTS[12:]),
        preserve_order=True,
        scale=HANDSTAND_WHEEL_ACTION_SCALE,
        use_default_offset=True,
        clip={".*": (-37.7, 37.7)},
        min_delay=0,
        max_delay=HANDSTAND_ACTION_DELAY_MAX_STEPS,
        jitter_prob=HANDSTAND_ACTION_DELAY_JITTER_PROB,
    )


def handstand_actions_cfg() -> HandstandActionsCfg:
    asset = validate_urdf(os.environ["NEWPOSE_URDF"])
    actions = HandstandActionsCfg()
    actions.joint_pos.clip = asset["joint_position_limits"]
    actions.joint_vel.clip = {name: (-limit, limit) for name, limit in asset["wheel_velocity_limits"].items()}
    return actions


@configclass
class HandstandObservationsCfg:
    @configclass
    class Policy(ObservationGroupCfg):
        frame = ObservationTermCfg(func=NoisyHandstandFrame, history_length=HANDSTAND_HISTORY_LEN, flatten_history_dim=True)
        enable_corruption = True
        concatenate_terms = True

    @configclass
    class SingleObs(ObservationGroupCfg):
        frame = ObservationTermCfg(func=NoisyHandstandFrame)
        enable_corruption = True
        concatenate_terms = True

    @configclass
    class Critic(ObservationGroupCfg):
        frame = ObservationTermCfg(func=handstand_critic_frame)
        enable_corruption = False
        concatenate_terms = True

    policy = Policy()
    single_obs = SingleObs()
    critic = Critic()


@configclass
class HandstandCommandsCfg:
    handstand_spin = HandstandSpinCommandCfg()


@configclass
class HandstandEventsCfg:
    reset_scene = EventTermCfg(func=lab_mdp.reset_scene_to_default, mode="reset")
    reset_handstand = EventTermCfg(func=reset_handstand_hybrid, mode="reset", params={"num_steps_per_iter": 24})
    randomize_rigid_body_mass_base = EventTermCfg(
        func=lab_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": HANDSTAND_MASS_SCALE_RANGE,
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    randomize_rigid_body_mass_others = EventTermCfg(
        func=lab_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="^(?!base_link$).*"),
            "mass_distribution_params": HANDSTAND_MASS_SCALE_RANGE,
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    randomize_rigid_body_material = EventTermCfg(
        func=randomize_floor_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "low_friction_range": (HANDSTAND_FRICTION_RANGE[0], 0.55),
            "high_friction_range": (0.55, HANDSTAND_FRICTION_RANGE[1]),
            "low_friction_prob": CERAMIC_TILE_FRICTION_PROB,
            "shape_jitter_range": PER_SHAPE_FRICTION_JITTER_RANGE,
            "restitution_range": (0.0, 0.3),
            "clamp_range": HANDSTAND_FRICTION_RANGE,
        },
    )
    randomize_actuator_gains = EventTermCfg(
        func=lab_mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(LEG_JOINTS), preserve_order=True),
            "stiffness_distribution_params": HANDSTAND_KP_SCALE_RANGE,
            "damping_distribution_params": HANDSTAND_KD_SCALE_LEG_RANGE,
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    randomize_wheel_gains = EventTermCfg(
        func=lab_mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(JOINTS[12:]), preserve_order=True),
            "stiffness_distribution_params": None,
            "damping_distribution_params": HANDSTAND_KD_SCALE_WHEEL_RANGE,
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    randomize_effort_limits = EventTermCfg(
        func=randomize_actuator_effort_limits,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "leg_scale_range": HANDSTAND_EFFORT_SCALE_LEG_RANGE,
            "wheel_scale_range": HANDSTAND_EFFORT_SCALE_WHEEL_RANGE,
        },
    )
    randomize_joint_params_legs = EventTermCfg(
        func=lab_mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(LEG_JOINTS), preserve_order=True),
            "friction_distribution_params": HANDSTAND_JOINT_FRICTION_LEG_RANGE,
            "armature_distribution_params": HANDSTAND_JOINT_ARMATURE_LEG_RANGE,
            "operation": "abs",
            "distribution": "uniform",
        },
    )
    randomize_joint_params_wheels = EventTermCfg(
        func=lab_mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(JOINTS[12:]), preserve_order=True),
            "friction_distribution_params": HANDSTAND_JOINT_FRICTION_WHEEL_RANGE,
            "operation": "abs",
            "distribution": "uniform",
        },
    )
    randomize_motor_zero_offset = EventTermCfg(
        func=randomize_action_joint_pos_offset,
        mode="reset",
        params={"action_term_name": "joint_pos", "offset_range": (-0.035, 0.035)},
    )
    randomize_push_robot = EventTermCfg(
        func=lab_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=HANDSTAND_PUSH_INTERVAL_RANGE_S,
        params={
            "velocity_range": {
                "x": HANDSTAND_PUSH_LIN_VEL_RANGE,
                "y": HANDSTAND_PUSH_LIN_VEL_RANGE,
                "roll": HANDSTAND_PUSH_ANG_VEL_RANGE,
                "pitch": HANDSTAND_PUSH_ANG_VEL_RANGE,
                "yaw": HANDSTAND_PUSH_ANG_VEL_RANGE,
            }
        },
    )


@configclass
class HandstandRewardsCfg:
    # Core attitude & 2-wheel / 4-wheel support structure
    orientation_shaping = RewardTermCfg(func=hs_mdp.orientation_shaping, weight=4.0, params={"sigma": 0.25})
    orientation_precision = RewardTermCfg(func=hs_mdp.orientation_precision, weight=2.0, params={"sigma": 0.03})
    mode_wheel_contacts = RewardTermCfg(
        func=hs_mdp.mode_wheel_contacts,
        weight=2.5,
        params={"sensor_cfg": WHEEL_CONTACTS, "force_threshold": 15.0},
    )
    rear_wheels_height = RewardTermCfg(
        func=hs_mdp.rear_wheels_height,
        weight=2.2,
        params={"min_h": 0.15, "span_b": 0.80, "span_d": 1.55},
    )
    mode_base_height = RewardTermCfg(
        func=hs_mdp.mode_base_height_exp,
        weight=2.0,
        params={"hs_std": 0.12, "flat_std": 0.07},
    )

    # Singularity-free horizontal locomotion & high-speed vertical spin tracking
    track_lin_vel_horiz = RewardTermCfg(
        func=hs_mdp.track_lin_vel_horiz_exp,
        weight=3.6,
        params={"std": 0.5, "inplace_fine_std": 0.12, "inplace_fine_weight": 0.35},
    )
    handstand_standstill_precision = RewardTermCfg(
        func=hs_mdp.handstand_standstill_precision_exp,
        weight=4.5,
        params={
            "asset_cfg": FRONT_WHEELS,
            "vel_std": 0.04,
            "wheel_std": 0.35,
            "broad_vel_std": 0.25,
            "broad_wheel_std": 2.5,
            "broad_weight": 0.40,
        },
    )
    handstand_standstill_brake = RewardTermCfg(
        func=hs_mdp.handstand_standstill_brake_l2,
        weight=-3.5,
        params={"asset_cfg": FRONT_WHEELS, "wheel_weight": 0.08, "vel_weight": 5.0},
    )
    handstand_standstill_zero_wheel_torque = RewardTermCfg(
        func=hs_mdp.handstand_standstill_zero_wheel_torque_l2,
        weight=-0.45,
        params={
            "asset_cfg": FRONT_WHEELS,
            "torque_scale_nm": 2.0,
            "cmd_vel_scale_rad_s": 2.0,
            "cmd_weight": 0.25,
            "max_penalty": 16.0,
        },
    )
    handstand_inplace_anchor = RewardTermCfg(
        func=hs_mdp.handstand_inplace_anchor_l2,
        weight=-0.60,
        params={
            "lin_deadband": 0.05,
            "grace_s": 1.2,
            "ema_tau_s": 2.0,
            "deadband_m": 0.02,
            "scale_m": 0.10,
            "max_penalty": 3.0,
            "standstill_boost": 2.0,
        },
    )
    track_spin_vel = RewardTermCfg(
        func=hs_mdp.track_spin_vel_exp,
        weight=3.8,
        params={"fine_std": 0.5, "high_spin_boost": 1.35, "four_spin_boost": 1.65, "broad_ratio": 0.45},
    )

    # Mode-specific clean postures: Pose B (84 deg) -> zero-splay Pose D' (89 deg), and 4-wheel POSE -> low tuck spin
    handstand_rear_posture = RewardTermCfg(
        func=hs_mdp.handstand_rear_posture_exp,
        weight=3.0,
        params={"broad_sigma": 14.0, "fine_sigma": 0.85},
    )
    four_wheel_posture = RewardTermCfg(
        func=hs_mdp.four_wheel_posture_exp,
        weight=2.2,
        params={"broad_sigma": 1.5, "fine_sigma": 0.50},
    )
    four_wheel_hip_deviation = RewardTermCfg(
        func=hs_mdp.four_wheel_hip_deviation_l2,
        weight=-6.0,
        params={"spin_boost": 0.5, "deadband_rad": 0.08},
    )
    four_wheel_leg_symmetry = RewardTermCfg(
        func=hs_mdp.four_wheel_leg_symmetry_l2,
        weight=-2.0,
        params={"front_rear_weight": 0.6, "hip_weight": 2.0},
    )
    front_hip_splay = RewardTermCfg(func=hs_mdp.front_hip_splay_l1, weight=-0.80)
    rear_hip_splay = RewardTermCfg(func=hs_mdp.rear_hip_splay_l1, weight=-0.80)

    # Hard two-zone geometric wheel anti-collision barrier matched to T2 (+9 cm static: soft <+7.5cm, 10x wall <+4cm)
    wheel_self_clearance = RewardTermCfg(
        func=hs_mdp.wheel_self_clearance_l2,
        weight=-25.0,
        params={
            "min_same_side_dist": 0.275,
            "min_lr_dist": 0.24,
            "scale": 0.06,
            "hard_same_side_dist": 0.24,
            "hard_scale": 0.04,
            "hard_boost": 10.0,
        },
    )

    # Stability, smoothness & hardware protection (zero penalty on pure vertical spin!)
    non_spin_ang_vel = RewardTermCfg(func=hs_mdp.non_spin_ang_vel_l2, weight=-0.08)
    world_lin_vel_z = RewardTermCfg(func=hs_mdp.world_lin_vel_z_l2, weight=-0.50)
    undesired_contacts = RewardTermCfg(
        func=lab_mdp.undesired_contacts,
        weight=-3.0,
        params={"threshold": 20.0, "sensor_cfg": NONWHEEL_CONTACTS},
    )
    contact_forces = RewardTermCfg(
        func=lab_mdp.contact_forces,
        weight=-0.05,
        params={"threshold": 550.0, "sensor_cfg": WHEEL_CONTACTS},
    )
    wheel_descent_vel = RewardTermCfg(
        func=hs_mdp.wheel_descent_vel_l2,
        weight=-6.0,
        params={
            "touchdown_speed_cap": 0.75,
            "high_speed_cap": 1.20,
            "cap_ramp_height": 0.60,
            "handstand_active_height": 0.35,
        },
    )
    touchdown_velocity_l2 = RewardTermCfg(
        func=thunder_terms.TouchdownVelocity,
        weight=-20.0,
        params={"velocity_threshold": 0.20, "sensor_cfg": WHEEL_CONTACTS, "asset_cfg": WHEEL_BODIES_CFG},
    )
    kickup_pitch_rate_excess = RewardTermCfg(
        func=hs_mdp.kickup_pitch_rate_excess_l2,
        weight=-0.65,
        params={"max_pitch_rate": 3.0, "window_s": 1.5},
    )
    kickup_leg_torque_excess = RewardTermCfg(
        func=hs_mdp.kickup_leg_torque_excess_l2,
        weight=-0.025,
        params={"asset_cfg": LEGS, "threshold": 78.0, "window_s": 1.5, "max_penalty": 2500.0},
    )
    kickup_front_leg_symmetry = RewardTermCfg(
        func=hs_mdp.kickup_front_leg_symmetry_l2,
        weight=-1.5,
        params={"window_s": 1.5, "pos_weight": 1.5, "tau_scale_nm": 40.0, "tau_weight": 1.0, "max_penalty": 20.0},
    )
    landing_leg_torque_excess = RewardTermCfg(
        func=hs_mdp.landing_leg_torque_excess_l2,
        weight=-0.045,
        params={"asset_cfg": LEGS, "threshold": 75.0, "window_s": 1.5, "max_penalty": 2500.0},
    )
    landing_front_leg_symmetry = RewardTermCfg(
        func=hs_mdp.landing_front_leg_symmetry_l2,
        weight=-1.5,
        params={"window_s": 1.5, "pos_weight": 1.5, "tau_scale_nm": 40.0, "tau_weight": 1.0, "max_penalty": 20.0},
    )
    leg_torque_excess = RewardTermCfg(
        func=hs_mdp.leg_torque_excess_l2,
        weight=-1.5e-2,
        params={"asset_cfg": LEGS, "threshold": 80.0},
    )
    leg_torque_redline = RewardTermCfg(
        func=hs_mdp.leg_torque_excess_l2,
        weight=-0.12,
        params={"asset_cfg": LEGS, "threshold": 92.0},
    )
    leg_target_rate_excess = RewardTermCfg(
        func=hs_mdp.leg_target_rate_excess_l2,
        weight=-1.5,
        params={"max_rate_rad_s": 11.0, "scale_rad_s": 10.0, "max_penalty": 60.0},
    )
    joint_pos_limits = RewardTermCfg(func=lab_mdp.joint_pos_limits, weight=-3.0, params={"asset_cfg": LEGS})
    joint_torques_l2 = RewardTermCfg(func=lab_mdp.joint_torques_l2, weight=-1.5e-5, params={"asset_cfg": LEGS})
    wheel_torques_l2 = RewardTermCfg(func=lab_mdp.joint_torques_l2, weight=-2.0e-4, params={"asset_cfg": WHEELS})
    joint_acc_l2 = RewardTermCfg(
        func=go2_rewards.clipped_joint_acc_l2,
        weight=-2.0e-7,
        params={"asset_cfg": LEGS, "max_penalty": 1.0e8},
    )
    joint_power = RewardTermCfg(func=go2_rewards.joint_power, weight=-1.0e-5, params={"asset_cfg": LEGS})
    rear_wheel_idle = RewardTermCfg(
        func=hs_mdp.rear_wheel_idle_vel_l2,
        weight=-0.05,
        params={"asset_cfg": REAR_WHEELS, "min_air_clearance": 0.15},
    )
    action_rate_l2 = RewardTermCfg(
        func=go2_rewards.clipped_action_rate_l2,
        weight=-0.015,
        params={"max_penalty": 20.0},
    )
    action_smoothness_l2 = RewardTermCfg(
        func=go2_rewards.clipped_action_smoothness_l2,
        weight=-0.012,
        params={"max_penalty": 50.0},
    )
    action_clip_excess = RewardTermCfg(
        func=hs_mdp.action_clip_excess_penalty,
        weight=-0.5,
        params={"quad_coef": 0.05, "wheel_weight": 0.0},
    )


@configclass
class HandstandTerminationsCfg:
    time_out = TerminationTermCfg(func=lab_mdp.time_out, time_out=True)
    base_contact = TerminationTermCfg(
        func=lab_mdp.illegal_contact,
        params={"threshold": 15.0, "sensor_cfg": BASE_CONTACTS},
    )
    collapsed_or_flipped = TerminationTermCfg(func=hs_mdp.base_collapsed_or_flipped)
    wheel_self_contact = TerminationTermCfg(func=hs_mdp.wheel_self_contact)


@configclass
class ThunderHandstandEnvCfg(ManagerBasedRLEnvCfg):
    scene = HandstandSceneCfg(num_envs=HANDSTAND_DEFAULT_NUM_ENVS, env_spacing=3.0, lazy_sensor_update=False)
    observations = HandstandObservationsCfg()
    actions = HandstandActionsCfg()
    commands = HandstandCommandsCfg()
    events = HandstandEventsCfg()
    rewards = HandstandRewardsCfg()
    terminations = HandstandTerminationsCfg()
    curriculum = None
    newpose_history_layout: str = "frame_major_current_last"
    newpose_timeout_bootstrap: str = "terminal_observation"
    compute_final_obs: bool = True
    newpose_terrain_schema: str = HANDSTAND_TERRAIN_SCHEMA
    newpose_physics_schema: str = HANDSTAND_PHYSICS_SCHEMA

    def __post_init__(self):
        self.scene.robot = robot_cfg(pose=POSE, spawn_height=POSE_SPAWN_HEIGHT)
        self.scene.contact_forces.track_air_time = True
        self.decimation = 4
        self.episode_length_s = 24.0
        self.sim = sim_utils.SimulationCfg(
            dt=0.005,
            render_interval=self.decimation,
            use_newton_actuators=False,
            physics_material=self.scene.terrain.physics_material,
            physics=NewtonCfg(
                solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False),
                num_substeps=1,
                collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
                default_shape_cfg=NewtonShapeCfg(margin=0.01),
            ),
        )
        solver = ThunderMJWarpSolverCfg(
            class_type="thunder_lab3.tasks.thunder.mdp.randomization:NewtonThunderMJWarpManager",
            njmax=HANDSTAND_SOLVER_NJMAX,
            nconmax=128,
            cone="pyramidal",
            impratio=1,
            integrator="implicitfast",
            update_data_interval=1,
            use_mujoco_contacts=False,
            sensor_bvh_shape_flags=int(ShapeFlags.COLLIDE_SHAPES),
            body_com_buckets=BodyComBucketRandomizationCfg(
                body_name_pattern=r"(?:^|/)Robot/Geometry/base_link$",
                x_offset_range=HANDSTAND_BASE_COM_RANGE["x"],
                y_offset_range=HANDSTAND_BASE_COM_RANGE["y"],
                z_offset_range=HANDSTAND_BASE_COM_RANGE["z"],
                num_buckets=HANDSTAND_BASE_COM_BUCKETS,
                seed=42,
            ),
            terrain_friction_floor=TerrainFrictionFloorCfg(),
        )
        self.sim.physics = replace(self.sim.physics, class_type=None, solver_cfg=solver)
        self.actions = handstand_actions_cfg()

    def apply_candidate_features(self):
        return self


@configclass
class ThunderHandstandPlayEnvCfg(ThunderHandstandEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.observations.single_obs.enable_corruption = False
        for name in list(vars(self.events)):
            if name.startswith("randomize_"):
                setattr(self.events, name, None)
        self.sim.physics.solver_cfg.body_com_buckets = None
        eval_mu = parse_eval_friction()
        if eval_mu is not None and self.sim.physics.solver_cfg.terrain_friction_floor is not None:
            self.sim.physics.solver_cfg.terrain_friction_floor.default_robot_mu = eval_mu
        self.scene.terrain.terrain_generator = flat_arena_terrain_cfg()
        self.actions.joint_pos.max_delay = 0
        self.actions.joint_pos.jitter_prob = 0.0
        self.actions.joint_vel.max_delay = 0
        self.actions.joint_vel.jitter_prob = 0.0
        # Always start flat on 4 wheels during playback so demos prove true kick-up -> spin -> land!
        self.events.reset_handstand.params["fixed_rsi_prob"] = 0.0
        self.events.reset_handstand.params["landing_rsi_prob"] = 0.0
        self.events.reset_handstand.params["spin_landing_rsi_prob"] = 0.0
        mode = os.environ.get("THUNDER_HANDSTAND_PLAY_MODE", "showcase")
        if mode not in PLAY_MODES:
            raise ValueError(f"Unknown THUNDER_HANDSTAND_PLAY_MODE={mode!r}; expected one of {PLAY_MODES}")
        self.commands.handstand_spin.play_mode = mode
        self.commands.handstand_spin.fixed_curriculum_iteration = 8000.0
        self.events.play_camera_reset = EventTermCfg(
            func=thunder_terms.follow_play_camera, mode="reset", params={"eye_offset": (2.2, -2.2, 1.3)}
        )
        self.events.play_camera_interval = EventTermCfg(
            func=thunder_terms.follow_play_camera,
            mode="interval",
            interval_range_s=(0.02, 0.02),
            is_global_time=True,
            resample_interval_on_reset=False,
            params={"eye_offset": (2.2, -2.2, 1.3)},
        )
