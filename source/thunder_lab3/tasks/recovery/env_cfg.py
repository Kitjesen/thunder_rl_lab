"""Environment configuration for Thunder-Recovery-v0 (all-pose, all-terrain safe fall recovery)."""
from __future__ import annotations

from dataclasses import replace
import os
from newton import ShapeFlags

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
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

from go2_rl_lab.physics import BodyComBucketRandomizationCfg
from go2_rl_lab.tasks.mixed.mdp.events import randomize_action_joint_pos_offset

from thunder_lab3.assets.contract import POSE, POSE_SPAWN_HEIGHT
from thunder_lab3.assets.robot import robot_cfg
from thunder_lab3.tasks.handstand.mdp.actions import DelayedJointPositionActionCfg, DelayedJointVelocityActionCfg
from thunder_lab3.tasks.thunder.config import PER_SHAPE_FRICTION_JITTER_RANGE, TERRAIN_BASE_FRICTION
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, LEG_JOINTS
from thunder_lab3.tasks.thunder.mdp.randomization import (
    TerrainFrictionFloorCfg,
    ThunderMJWarpSolverCfg,
    randomize_floor_material,
)
from thunder_lab3.tasks.thunder.terrain import ThunderTerrainImporterCfg

from .config import (
    RECOVERY_ACTION_DELAY_JITTER_PROB,
    RECOVERY_ACTION_DELAY_MAX_STEPS,
    RECOVERY_ASYM_WHEEL_PROB,
    RECOVERY_BASE_COM_BUCKETS,
    RECOVERY_BASE_COM_RANGE,
    RECOVERY_CALF_ACTION_SCALE,
    RECOVERY_COMPACT_ROLLOVER_HEIGHT_M,
    RECOVERY_DEFAULT_NUM_ENVS,
    RECOVERY_EFFORT_SCALE_LEG_RANGE,
    RECOVERY_EFFORT_SCALE_WHEEL_RANGE,
    RECOVERY_EPISODE_LENGTH_S,
    RECOVERY_FRICTION_RANGE,
    RECOVERY_HIGH_FRICTION_RANGE,
    RECOVERY_HIP_ACTION_SCALE,
    RECOVERY_HISTORY_LEN,
    RECOVERY_JOINT_ARMATURE_LEG_RANGE,
    RECOVERY_JOINT_FRICTION_LEG_RANGE,
    RECOVERY_JOINT_FRICTION_WHEEL_RANGE,
    RECOVERY_KD_SCALE_LEG_RANGE,
    RECOVERY_KP_SCALE_RANGE,
    RECOVERY_LEG_ACTION_SCALE,
    RECOVERY_LEG_KD_NOMINAL,
    RECOVERY_LEG_KP_NOMINAL,
    RECOVERY_LEG_TARGET_BOUNDS,
    RECOVERY_LEG_TARGET_RATE_LIMIT,
    RECOVERY_LOCKED_WHEEL_PROB,
    RECOVERY_LOW_FRICTION_PROB,
    RECOVERY_LOW_FRICTION_RANGE,
    RECOVERY_MASS_SCALE_RANGE,
    RECOVERY_MAX_INIT_TERRAIN_LEVEL,
    RECOVERY_PHYSICS_SCHEMA,
    RECOVERY_POLISH_LEG_TARGET_RATE_LIMIT,
    RECOVERY_PUSH_ANG_VEL_RANGE,
    RECOVERY_PUSH_INTERVAL_RANGE_S,
    RECOVERY_PUSH_LIN_VEL_RANGE,
    RECOVERY_SINGLE_LEG_FAULT_PROB,
    RECOVERY_SOLVER_NJMAX,
    RECOVERY_TERRAIN_SCHEMA,
    RECOVERY_THIGH_ACTION_SCALE,
    RECOVERY_WHEEL_ACTION_SCALE,
    RECOVERY_WHEEL_KD_NOMINAL,
    RECOVERY_WHEEL_KD_RANGE,
    RECOVERY_WHEEL_PASSIVE_ZERO_PROB,
    RECOVERY_WHEEL_VEL_CLIP,
)
from .mdp import curriculum as rec_curr
from .mdp import rewards as rec_mdp
from .mdp.observations import NoisyRecoveryFrame, recovery_critic_frame
from .mdp.resets import (
    push_upright_recovery_robots,
    randomize_recovery_effort_and_faults,
    randomize_recovery_wheel_gains,
    reset_recovery_full_pose,
)
from .terrain import recovery_stage1_terrain_cfg, recovery_terrain_cfg


@configclass
class RecoverySceneCfg(InteractiveSceneCfg):
    terrain = ThunderTerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=recovery_terrain_cfg(),
        max_init_terrain_level=RECOVERY_MAX_INIT_TERRAIN_LEVEL,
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
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.6, 1.0)),
        ray_alignment="yaw",
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
        max_distance=100.0,
        update_period=0.02,
    )


@configclass
class RecoveryActionsCfg:
    joint_pos = DelayedJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(LEG_JOINTS),
        preserve_order=True,
        scale={
            ".*_hip_joint": RECOVERY_HIP_ACTION_SCALE,
            ".*_thigh_joint": RECOVERY_THIGH_ACTION_SCALE,
            ".*_calf_joint": RECOVERY_CALF_ACTION_SCALE,
        },
        use_default_offset=True,
        clip=dict(RECOVERY_LEG_TARGET_BOUNDS),
        min_delay=0,
        max_delay=RECOVERY_ACTION_DELAY_MAX_STEPS,
        jitter_prob=RECOVERY_ACTION_DELAY_JITTER_PROB,
        max_target_rate_rad_s=RECOVERY_LEG_TARGET_RATE_LIMIT,
    )
    joint_vel = DelayedJointVelocityActionCfg(
        asset_name="robot",
        joint_names=list(JOINTS[12:]),
        preserve_order=True,
        scale=RECOVERY_WHEEL_ACTION_SCALE,
        use_default_offset=True,
        clip={name: (-RECOVERY_WHEEL_VEL_CLIP, RECOVERY_WHEEL_VEL_CLIP) for name in JOINTS[12:]},
        min_delay=0,
        max_delay=RECOVERY_ACTION_DELAY_MAX_STEPS,
        jitter_prob=RECOVERY_ACTION_DELAY_JITTER_PROB,
        passive_zero_prob=RECOVERY_WHEEL_PASSIVE_ZERO_PROB,
    )


@configclass
class RecoveryObservationsCfg:
    @configclass
    class Policy(ObservationGroupCfg):
        frame = ObservationTermCfg(func=NoisyRecoveryFrame, history_length=RECOVERY_HISTORY_LEN, flatten_history_dim=True)
        enable_corruption = True
        concatenate_terms = True

    @configclass
    class SingleObs(ObservationGroupCfg):
        frame = ObservationTermCfg(func=NoisyRecoveryFrame)
        enable_corruption = True
        concatenate_terms = True

    @configclass
    class Critic(ObservationGroupCfg):
        frame = ObservationTermCfg(func=recovery_critic_frame)
        enable_corruption = False
        concatenate_terms = True

    policy = Policy()
    single_obs = SingleObs()
    critic = Critic()


@configclass
class RecoveryCommandsCfg:
    pass


@configclass
class RecoveryEventsCfg:
    reset_scene = EventTermCfg(func=lab_mdp.reset_scene_to_default, mode="reset")
    reset_fallen = EventTermCfg(func=reset_recovery_full_pose, mode="reset", params={"num_steps_per_iter": 24})
    randomize_rigid_body_mass_base = EventTermCfg(
        func=lab_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": RECOVERY_MASS_SCALE_RANGE,
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    randomize_rigid_body_mass_others = EventTermCfg(
        func=lab_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="^(?!base_link$).*"),
            "mass_distribution_params": RECOVERY_MASS_SCALE_RANGE,
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    randomize_rigid_body_material = EventTermCfg(
        func=randomize_floor_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "low_friction_range": RECOVERY_LOW_FRICTION_RANGE,
            "high_friction_range": RECOVERY_HIGH_FRICTION_RANGE,
            "low_friction_prob": RECOVERY_LOW_FRICTION_PROB,
            "shape_jitter_range": PER_SHAPE_FRICTION_JITTER_RANGE,
            "restitution_range": (0.0, 0.25),
            "clamp_range": RECOVERY_FRICTION_RANGE,
        },
    )
    randomize_actuator_gains = EventTermCfg(
        func=lab_mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(LEG_JOINTS), preserve_order=True),
            "stiffness_distribution_params": RECOVERY_KP_SCALE_RANGE,
            "damping_distribution_params": RECOVERY_KD_SCALE_LEG_RANGE,
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    randomize_wheel_gains = EventTermCfg(
        func=randomize_recovery_wheel_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "normal_damping_scale_range": RECOVERY_WHEEL_KD_RANGE,
            "locked_wheel_prob": RECOVERY_LOCKED_WHEEL_PROB,
            "locked_damping_scale_range": (1.50, 2.20),
            "asym_wheel_prob": RECOVERY_ASYM_WHEEL_PROB,
            "asym_damping_scale_range": (2.40, 4.20),
        },
    )
    randomize_effort_limits = EventTermCfg(
        func=randomize_recovery_effort_and_faults,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "leg_scale_range": RECOVERY_EFFORT_SCALE_LEG_RANGE,
            "wheel_scale_range": RECOVERY_EFFORT_SCALE_WHEEL_RANGE,
            "single_leg_fault_prob": RECOVERY_SINGLE_LEG_FAULT_PROB,
            "dead_leg_fraction": 0.0,
            "crippled_scale_range": (0.18, 0.45),
        },
    )
    randomize_joint_params_legs = EventTermCfg(
        func=lab_mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(LEG_JOINTS), preserve_order=True),
            "friction_distribution_params": RECOVERY_JOINT_FRICTION_LEG_RANGE,
            "armature_distribution_params": RECOVERY_JOINT_ARMATURE_LEG_RANGE,
            "operation": "abs",
            "distribution": "uniform",
        },
    )
    randomize_joint_params_wheels = EventTermCfg(
        func=lab_mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(JOINTS[12:]), preserve_order=True),
            "friction_distribution_params": RECOVERY_JOINT_FRICTION_WHEEL_RANGE,
            "operation": "abs",
            "distribution": "uniform",
        },
    )
    randomize_motor_zero_offset = EventTermCfg(
        func=randomize_action_joint_pos_offset,
        mode="reset",
        params={"action_term_name": "joint_pos", "offset_range": (-0.025, 0.025)},
    )
    push_upright_robot = EventTermCfg(
        func=push_upright_recovery_robots,
        mode="interval",
        interval_range_s=RECOVERY_PUSH_INTERVAL_RANGE_S,
        params={
            "lin_vel_range": RECOVERY_PUSH_LIN_VEL_RANGE,
            "ang_vel_range": RECOVERY_PUSH_ANG_VEL_RANGE,
        },
    )


@configclass
class RecoveryRewardsCfg:
    """v0.0.15 Stage-1 from-scratch flat-back recovery: full 180->87->0 exploration headroom with BrainStem hardware safety."""

    # 1. Task: Proven v0.0.4 monotonic rollover (zero hackable zone rewards; unbroken prone->bridge->side->supine chain)
    upright_progress = RewardTermCfg(func=rec_mdp.upright_progress, weight=7.5)
    upright_rate_progress = RewardTermCfg(
        func=rec_mdp.upright_rate_progress,
        weight=6.0,
        params={"rollback_penalty_scale": 1.6, "active_after_step": 10, "max_rate": 4.0},
    )
    fallen_time_penalty = RewardTermCfg(
        func=rec_mdp.fallen_time_penalty, weight=-4.5, params={"active_after_s": 0.15}
    )
    fallen_stall_penalty = RewardTermCfg(
        func=rec_mdp.fallen_stall_penalty,
        weight=-1.5,
        params={"min_omega": 0.60, "max_neg_gz": 0.35, "active_after_s": 0.45},
    )
    fallen_leg_flail = RewardTermCfg(
        func=rec_mdp.fallen_leg_flail_penalty,
        weight=-0.30,
        params={"active_after_step": 10, "dq_threshold": 5.5},
    )
    fallen_reversal = RewardTermCfg(
        func=rec_mdp.fallen_reversal_penalty,
        weight=-0.35,
        params={
            "active_after_step": 12,
            "joint_deadband": 0.35,
            "roll_deadband": 0.40,
            "roll_weight": 1.0,
            "uneven_floor": 0.25,
        },
    )
    airborne_leg_flail = RewardTermCfg(
        func=rec_mdp.airborne_leg_flail_penalty,
        weight=-0.30,
        params={"dq_threshold": 4.5, "contact_threshold_n": 15.0, "active_after_step": 10, "l1_weight": 0.0},
    )
    upright_sharp = RewardTermCfg(
        func=rec_mdp.upright_sharp,
        weight=4.0,
        params={"sigma": 0.25, "level_gauss_weight": 0.75, "level_gauss_sigma": 0.18, "uneven_boost": 0.80},
    )
    flat_xy_tilt = RewardTermCfg(func=rec_mdp.flat_xy_tilt, weight=-3.8)
    base_height_gated = RewardTermCfg(
        func=rec_mdp.base_height_gated, weight=5.0, params={"sigma": 0.10, "symmetric": True}
    )
    # Exact canonical X-stance POSE convergence BEFORE razor-sharp 0.001 dead-still lock
    target_pose_gated = RewardTermCfg(
        func=rec_mdp.target_pose_gated,
        weight=6.8,
        params={"sigma_sq": 0.04, "sharp_l1_scale": 0.06, "use_ds": False},
    )
    standing_pose_error = RewardTermCfg(
        func=rec_mdp.standing_pose_error_penalty,
        weight=-3.4,
        params={"uneven_floor": 0.25, "hip_uneven_floor": 0.45},
    )
    standing_lr_symmetry = RewardTermCfg(func=rec_mdp.standing_lr_symmetry_penalty, weight=-1.5)
    four_wheel_support = RewardTermCfg(func=rec_mdp.four_wheel_support, weight=3.0)
    upright_stillness_hold = RewardTermCfg(
        func=rec_mdp.upright_stillness_hold,
        weight=9.0,
        params={
            "w_var": 0.04,
            "v_var": 0.06,
            "dw_var": 0.35,
            "dq_leg_var": 0.18,
            "sharp_leg_l1": 0.05,
            "sharp_whl_l1": 0.08,
            "use_pose_gate": True,
        },
    )
    standing_joint_freeze = RewardTermCfg(
        func=rec_mdp.standing_joint_freeze_l2,
        weight=-2.4,
        params={
            "min_height": 0.38,
            "min_neg_gz": 0.94,
            "l1_leg_weight": 1.5,
            "l1_whl_weight": 1.1,
            "whl_cmd_weight": 0.7,
            "use_pose_gate": True,
            "flat_gate_whl_cmd": True,
        },
    )

    # 2. Safety: smooth ground leverage headroom + strict anti-slam redline + zero wheel self-collision + calm speed cap
    airborne_wheel_spin = RewardTermCfg(func=rec_mdp.airborne_wheel_spin, weight=-0.30)
    grounded_wheel_vel = RewardTermCfg(func=rec_mdp.grounded_wheel_vel, weight=-0.02)
    lidar_and_base_impact = RewardTermCfg(
        func=rec_mdp.lidar_and_base_impact,
        weight=-1.20,
        params={"inv_scale_val": 0.35, "max_excess_n": 3500.0, "use_peak_history": True, "threshold_n": 850.0},
    )
    limb_impact_excess = RewardTermCfg(
        func=rec_mdp.limb_impact_excess,
        weight=-0.25,
        params={"threshold_n": 850.0, "scale_n": 650.0, "max_excess_n": 2500.0, "active_after_step": 25},
    )
    wheel_touchdown_impact = RewardTermCfg(
        func=rec_mdp.wheel_touchdown_impact,
        weight=-0.35,
        params={"threshold_n": 800.0, "scale_n": 600.0, "max_excess_n": 2500.0, "active_after_step": 25},
    )
    impact_spike_redline = RewardTermCfg(
        func=rec_mdp.impact_spike_redline,
        weight=-1.20,
        params={"base_threshold_n": 1350.0, "limb_threshold_n": 1600.0, "scale_n": 400.0, "max_excess_n": 3500.0, "active_after_step": 25},
    )
    nonwheel_contact_upright = RewardTermCfg(func=rec_mdp.nonwheel_contact_upright, weight=-2.0)
    frnet_horiz_shear_force = RewardTermCfg(func=rec_mdp.frnet_horiz_shear_force, weight=-0.12)
    nonwheel_ground_scrape_shear = RewardTermCfg(
        func=rec_mdp.nonwheel_ground_scrape_shear,
        weight=-0.15,
        params={"force_threshold_n": 60.0, "active_after_step": 25},
    )
    thigh_chassis_pinch_guard = RewardTermCfg(
        func=rec_mdp.thigh_chassis_pinch_guard,
        weight=-1.20,
        params={"hip_threshold_rad": 0.22, "hip_margin_rad": 0.08, "force_scale_n": 500.0, "active_after_step": 25},
    )
    body_xy_anchor = RewardTermCfg(
        func=rec_mdp.body_xy_anchor, weight=-0.75, params={"deadband_m": 0.35, "uneven_floor": 0.65}
    )
    slope_slide_brake = RewardTermCfg(
        func=rec_mdp.slope_slide_brake_penalty,
        weight=-2.80,
        params={
            "v_deadband": 0.03,
            "v_scale": 0.28,
            "down_z_weight": 1.5,
            "fallen_scale": 0.65,
            "active_after_step": 12,
            "l1_weight": 0.60,
        },
    )
    wheel_self_collision = RewardTermCfg(
        func=rec_mdp.wheel_self_collision_guard,
        weight=-15.0,
        params={"min_gap_m": 0.08, "min_calf_gap_m": 0.12, "min_wheel_calf_gap_m": 0.14},
    )
    leg_torque_jam = RewardTermCfg(
        func=rec_mdp.leg_torque_jam_penalty,
        weight=-2.2,
        params={
            "torque_threshold_nm": 68.0,
            "torque_scale_nm": 25.0,
            "dq_scale": 0.35,
            "min_omega": 0.80,
            "max_neg_gz": 0.45,
            "active_after_s": 0.85,
        },
    )
    safe_flip_speed_cap = RewardTermCfg(
        func=rec_mdp.safe_flip_speed_cap,
        weight=-0.50,
        params={"base_cap": 5.0, "leg_cap": 10.5, "leg_weight": 0.12, "unbounded": True},
    )
    leg_peak_vel_redline = RewardTermCfg(
        func=rec_mdp.leg_peak_vel_redline,
        weight=-0.35,
        params={"threshold_rad_s": 8.5, "scale_rad_s": 2.0, "max_excess": 12.0, "sum_weight": 0.20},
    )
    leg_pd_tracking_excess = RewardTermCfg(
        func=rec_mdp.leg_pd_tracking_excess,
        weight=-0.25,
        params={"max_err_rad": 0.70, "scale_rad": 0.35, "max_excess": 2.0, "fallen_floor": 0.10},
    )

    # 3. Hardware thermal, hydraulic smoothness, unclipped raw actions & joint limits
    action_clip_excess_l1 = RewardTermCfg(
        func=rec_mdp.action_clip_excess_l1,
        weight=-1.50,
        params={"use_log1p": True, "upright_boost": 3.0, "raw_soft_cap": 3.0},
    )
    leg_torque_l2 = RewardTermCfg(func=rec_mdp.leg_torque_l2, weight=-3.5e-5)
    leg_torque_soft_excess = RewardTermCfg(
        func=rec_mdp.leg_torque_soft_excess,
        weight=-2.5,
        params={"threshold_nm": 70.0, "scale_nm": 20.0},
    )
    leg_peak_torque_excess = RewardTermCfg(
        func=rec_mdp.leg_peak_torque_excess,
        weight=-3.0,
        params={"threshold_nm": 82.0, "scale_nm": 18.0},
    )
    leg_mech_power_l2 = RewardTermCfg(
        func=rec_mdp.leg_mech_power_l2,
        weight=-0.25,
        params={"scale_w": 700.0},
    )
    wheel_torque_l2 = RewardTermCfg(func=rec_mdp.wheel_torque_l2, weight=-3.0e-3, params={"uneven_floor": 0.25})
    wheel_torque_soft_excess = RewardTermCfg(
        func=rec_mdp.wheel_torque_soft_excess,
        weight=-2.5,
        params={"threshold_nm": 10.0, "scale_nm": 3.0},
    )
    joint_acc_l2 = RewardTermCfg(func=rec_mdp.joint_acc_l2, weight=-2.5e-7, params={"fallen_floor": 0.10})
    leg_joint_vel_l2 = RewardTermCfg(func=rec_mdp.leg_joint_vel_l2, weight=-0.005, params={"fallen_floor": 0.10})
    leg_action_rate_l2 = RewardTermCfg(func=rec_mdp.leg_action_rate_l2, weight=-0.015, params={"fallen_floor": 0.10})
    leg_target_rate_l2 = RewardTermCfg(
        func=rec_mdp.leg_target_rate_l2, weight=-0.010, params={"fallen_floor": 0.10, "rate_scale": 7.4}
    )
    leg_pos_soft_limits = RewardTermCfg(
        func=rec_mdp.leg_pos_soft_limits,
        weight=-1.00,
        params={
            "normalized": False,
            "hip_soft": 0.34,
            "hip_margin": 0.06,
            "thigh_soft": 2.86,
            "thigh_margin": 0.13,
            "calf_lo_soft": 0.10,
            "calf_hi_soft": 2.90,
            "calf_margin": 0.15,
        },
    )


@configclass
class RecoveryPolishRewardsCfg(RecoveryRewardsCfg):
    """v0.0.15 Stage-2 v6 crisp-snappy (5.8 rad/s), settled-gated low-torque/regen & slope-aligned polish."""

    upright_progress = RewardTermCfg(func=rec_mdp.upright_progress, weight=14.5)
    upright_rate_progress = RewardTermCfg(
        func=rec_mdp.upright_rate_progress,
        weight=10.0,
        params={"rollback_penalty_scale": 2.0, "active_after_step": 10, "max_rate": 4.5},
    )
    fallen_time_penalty = RewardTermCfg(
        func=rec_mdp.fallen_time_penalty, weight=-9.0, params={"active_after_s": 0.10}
    )
    fallen_stall_penalty = RewardTermCfg(
        func=rec_mdp.fallen_stall_penalty,
        weight=-7.5,
        params={"min_omega": 0.60, "max_neg_gz": 0.45, "active_after_s": 0.30},
    )
    base_height_gated = RewardTermCfg(
        func=rec_mdp.base_height_gated, weight=6.5, params={"sigma": 0.10, "symmetric": True}
    )
    target_pose_gated = RewardTermCfg(
        func=rec_mdp.target_pose_gated,
        weight=8.0,
        params={"sigma_sq": 0.04, "sharp_l1_scale": 0.06, "use_ds": False},
    )
    # Delay hard joint freeze until height >= 0.412 m & tilt <= 14 deg so final crouch->stand lift snaps crisply!
    standing_joint_freeze = RewardTermCfg(
        func=rec_mdp.standing_joint_freeze_l2,
        weight=-2.4,
        params={
            "min_height": 0.412,
            "min_neg_gz": 0.97,
            "l1_leg_weight": 1.5,
            "l1_whl_weight": 1.1,
            "whl_cmd_weight": 0.7,
            "use_pose_gate": True,
            "flat_gate_whl_cmd": True,
        },
    )
    fallen_leg_flail = RewardTermCfg(
        func=rec_mdp.fallen_leg_flail_penalty,
        weight=-0.45,
        params={"active_after_step": 10, "dq_threshold": 5.2},
    )
    fallen_reversal = RewardTermCfg(
        func=rec_mdp.fallen_reversal_penalty,
        weight=-0.80,
        params={
            "active_after_step": 12,
            "joint_deadband": 0.30,
            "roll_deadband": 0.35,
            "roll_weight": 1.2,
            "uneven_floor": 0.25,
        },
    )
    airborne_leg_flail = RewardTermCfg(
        func=rec_mdp.airborne_leg_flail_penalty,
        weight=-0.50,
        params={"dq_threshold": 3.8, "contact_threshold_n": 15.0, "active_after_step": 10, "l1_weight": 0.20},
    )
    airborne_wheel_spin = RewardTermCfg(func=rec_mdp.airborne_wheel_spin, weight=-0.65)
    wheel_touchdown_impact = RewardTermCfg(
        func=rec_mdp.wheel_touchdown_impact,
        weight=-0.50,
        params={"threshold_n": 640.0, "scale_n": 450.0, "max_excess_n": 2500.0, "active_after_step": 25},
    )
    thigh_chassis_pinch_guard = RewardTermCfg(
        func=rec_mdp.thigh_chassis_pinch_guard,
        weight=-1.20,
        params={
            "hip_threshold_rad": 0.30,
            "hip_margin_rad": 0.08,
            "force_scale_n": 500.0,
            "active_after_step": 25,
            "fallen_scale": 0.45,
        },
    )
    slope_slide_brake = RewardTermCfg(
        func=rec_mdp.slope_slide_brake_penalty,
        weight=-6.00,
        params={
            "v_deadband": 0.03,
            "fallen_v_deadband": 0.65,
            "v_scale": 0.20,
            "down_z_weight": 2.5,
            "fallen_scale": 0.20,
            "active_after_step": 12,
            "l1_weight": 0.90,
        },
    )
    wheel_self_collision = RewardTermCfg(
        func=rec_mdp.wheel_self_collision_guard,
        weight=-15.0,
        params={"min_gap_m": 0.08, "min_calf_gap_m": 0.15, "min_wheel_calf_gap_m": 0.17},
    )
    safe_flip_speed_cap = RewardTermCfg(
        func=rec_mdp.safe_flip_speed_cap,
        weight=-0.40,
        params={"base_cap": 4.4, "leg_cap": 7.0, "leg_weight": 0.18, "unbounded": True},
    )
    leg_peak_vel_redline = RewardTermCfg(
        func=rec_mdp.leg_peak_vel_redline,
        weight=-0.45,
        params={"threshold_rad_s": 7.4, "scale_rad_s": 1.8, "max_excess": 12.0, "sum_weight": 0.20},
    )
    leg_pd_tracking_excess = RewardTermCfg(
        func=rec_mdp.leg_pd_tracking_excess,
        weight=-0.45,
        params={"max_err_rad": 0.56, "scale_rad": 0.30, "max_excess": 2.0, "fallen_floor": 0.20},
    )
    # v7 calibrated torque/power/regen envelope: free normal crisp 220-450W rollover (zero late-stage timidity),
    # steep uncapped redline wall above 360W regen (crushes 16cm stair 1914W spikes) & zero wheel-brake drag on slopes!
    leg_torque_l2 = RewardTermCfg(func=rec_mdp.leg_torque_l2, weight=-5.0e-5)
    leg_torque_soft_excess = RewardTermCfg(
        func=rec_mdp.leg_torque_soft_excess,
        weight=-1.35,
        params={"threshold_nm": 52.0, "scale_nm": 18.0, "fallen_scale": 0.40, "gate_on_settled": True},
    )
    leg_peak_torque_excess = RewardTermCfg(
        func=rec_mdp.leg_peak_torque_excess,
        weight=-2.40,
        params={"threshold_nm": 60.0, "scale_nm": 16.0, "fallen_scale": 0.45, "gate_on_settled": True},
    )
    leg_mech_power_l2 = RewardTermCfg(
        func=rec_mdp.leg_mech_power_l2,
        weight=-0.45,
        params={"scale_w": 480.0, "include_wheels": False, "fallen_scale": 0.40, "gate_on_settled": True},
    )
    bus_regen_power_excess = RewardTermCfg(
        func=rec_mdp.bus_regen_power_excess,
        weight=-1.60,
        params={"threshold_w": 360.0, "scale_w": 240.0, "max_excess": 25.0, "fallen_scale": 0.80, "gate_on_settled": True},
    )
    wheel_torque_l2 = RewardTermCfg(func=rec_mdp.wheel_torque_l2, weight=-5.5e-3, params={"uneven_floor": 0.05})
    wheel_torque_soft_excess = RewardTermCfg(
        func=rec_mdp.wheel_torque_soft_excess,
        weight=-1.20,
        params={"threshold_nm": 5.5, "scale_nm": 2.5, "uneven_floor": 0.0},
    )
    joint_acc_l2 = RewardTermCfg(func=rec_mdp.joint_acc_l2, weight=-4.0e-7, params={"fallen_floor": 0.18})
    leg_joint_vel_l2 = RewardTermCfg(func=rec_mdp.leg_joint_vel_l2, weight=-0.008, params={"fallen_floor": 0.18})
    leg_action_rate_l2 = RewardTermCfg(func=rec_mdp.leg_action_rate_l2, weight=-0.022, params={"fallen_floor": 0.18})
    leg_target_rate_l2 = RewardTermCfg(
        func=rec_mdp.leg_target_rate_l2, weight=-0.010, params={"fallen_floor": 0.18, "rate_scale": 5.8}
    )
    leg_pos_soft_limits = RewardTermCfg(
        func=rec_mdp.leg_pos_soft_limits,
        weight=-0.70,
        params={
            "normalized": True,
            "hip_soft": 0.33,
            "hip_margin": 0.06,
            "thigh_soft": 2.66,
            "thigh_margin": 0.12,
            "calf_lo_soft": 0.14,
            "calf_hi_soft": 2.49,
            "calf_margin": 0.12,
            "fallen_scale": 0.45,
        },
    )


@configclass
class RecoveryTerminationsCfg:
    time_out = TerminationTermCfg(func=lab_mdp.time_out, time_out=True)
    out_of_world = TerminationTermCfg(func=rec_mdp.fell_out_of_world, time_out=False)


@configclass
class RecoveryCurriculumCfg:
    terrain_levels = CurriculumTermCfg(func=rec_curr.recovery_terrain_levels)


@configclass
class ThunderRecoveryEnvCfg(ManagerBasedRLEnvCfg):
    seed: int = 42
    decimation: int = 4
    episode_length_s: float = RECOVERY_EPISODE_LENGTH_S
    is_finite_horizon: bool = False
    compute_final_obs: bool = True
    newpose_history_layout: str = "frame_major_current_last"
    newpose_timeout_bootstrap: str = "terminal_observation"
    newpose_terrain_schema: str = RECOVERY_TERRAIN_SCHEMA
    newpose_physics_schema: str = RECOVERY_PHYSICS_SCHEMA
    recovery_supine_gy_deadband: float | None = 0.18

    scene: RecoverySceneCfg = RecoverySceneCfg(num_envs=RECOVERY_DEFAULT_NUM_ENVS, env_spacing=2.5, lazy_sensor_update=False)
    observations: RecoveryObservationsCfg = RecoveryObservationsCfg()
    actions: RecoveryActionsCfg = RecoveryActionsCfg()
    commands: RecoveryCommandsCfg = RecoveryCommandsCfg()
    events: RecoveryEventsCfg = RecoveryEventsCfg()
    rewards: RecoveryRewardsCfg = RecoveryRewardsCfg()
    terminations: RecoveryTerminationsCfg = RecoveryTerminationsCfg()
    curriculum: RecoveryCurriculumCfg = RecoveryCurriculumCfg()

    def __post_init__(self):
        # Stage-1 20x flat-back supine booster: 60% flat terrain, 55% supine + 35% side resets, no fault clutter
        self.scene.terrain.terrain_generator = recovery_stage1_terrain_cfg()
        self.events.reset_fallen.params["pose_profile"] = "stage1_supine"
        self.events.randomize_effort_limits.params["single_leg_fault_prob"] = 0.0
        self.events.randomize_wheel_gains.params["locked_wheel_prob"] = 0.0
        self.events.randomize_wheel_gains.params["asym_wheel_prob"] = 0.0
        self.scene.robot = robot_cfg(pose=POSE, spawn_height=POSE_SPAWN_HEIGHT)
        # v0.0.4 BrainStem-aligned crisp PD gains (Kp=75, Kd=6.0) & gentle wheel damping (1.2)
        self.scene.robot.actuators["legs"].stiffness = RECOVERY_LEG_KP_NOMINAL
        self.scene.robot.actuators["legs"].damping = RECOVERY_LEG_KD_NOMINAL
        self.scene.robot.actuators["wheels"].damping = RECOVERY_WHEEL_KD_NOMINAL
        # Enable full physical self-collision (calf/wheel/thigh/base) for all-pose fall recovery on real flat-back URDF.
        # Isolate USD cache ("recovery_flatback_real_limits") so Newton rebuilds exact no-above-torso joint hard stops.
        self.scene.robot.spawn.self_collision = True
        self.scene.robot.spawn.usd_dir = os.path.join(self.scene.robot.spawn.usd_dir, "recovery_flatback_real_limits_v2")
        self.scene.robot.spawn.articulation_props = [NewtonArticulationCfg(self_collision_enabled=True)]
        self.scene.contact_forces.track_air_time = True
        self.decimation = 4
        self.episode_length_s = RECOVERY_EPISODE_LENGTH_S
        self.sim = sim_utils.SimulationCfg(
            dt=0.005,
            render_interval=self.decimation,
            use_newton_actuators=False,
            physics_material=self.scene.terrain.physics_material,
            physics=NewtonCfg(
                solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False),
                num_substeps=1,
                collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=4_000_000),
                default_shape_cfg=NewtonShapeCfg(margin=0.01),
            ),
        )
        solver = ThunderMJWarpSolverCfg(
            class_type="thunder_lab3.tasks.thunder.mdp.randomization:NewtonThunderMJWarpManager",
            njmax=RECOVERY_SOLVER_NJMAX,
            nconmax=160,
            cone="pyramidal",
            impratio=1,
            integrator="implicitfast",
            update_data_interval=1,
            use_mujoco_contacts=False,
            sensor_bvh_shape_flags=int(ShapeFlags.COLLIDE_SHAPES),
            body_com_buckets=BodyComBucketRandomizationCfg(
                body_name_pattern=r"(?:^|/)Robot/Geometry/base_link$",
                x_offset_range=RECOVERY_BASE_COM_RANGE["x"],
                y_offset_range=RECOVERY_BASE_COM_RANGE["y"],
                z_offset_range=RECOVERY_BASE_COM_RANGE["z"],
                num_buckets=RECOVERY_BASE_COM_BUCKETS,
                seed=42,
            ),
            terrain_friction_floor=TerrainFrictionFloorCfg(),
            robot_shape_margin=0.0,
            robot_shape_gap=0.005,
        )
        self.sim.physics = replace(self.sim.physics, class_type=None, solver_cfg=solver)

    def apply_candidate_features(self):
        return self


@configclass
class ThunderRecoveryPolishEnvCfg(ThunderRecoveryEnvCfg):
    """v0.0.5 warmstart graceful hydraulic-smooth rollover & harsh-Sim2Real polish (from v0.0.4 model_4000.pt)."""

    recovery_cw_override: float = 1.0
    recovery_supine_gy_deadband: float | None = 0.18
    recovery_imu_tilt_bias_rad: float = 0.055
    recovery_gyro_bias_rad_s: float = 0.14
    recovery_encoder_zero_bias_rad: float = 0.040
    rewards: RecoveryPolishRewardsCfg = RecoveryPolishRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        # Stage-2 Polish restores the full 10x20 adversarial all-terrain arena with 40% anti-forgetting supine mix
        self.scene.terrain.terrain_generator = recovery_terrain_cfg()
        self.events.reset_fallen.params["pose_profile"] = "polish_balanced"
        # Start gently at L0..L2 and climb organically to L9 so flat-back supine stays >65% throughout torque polish
        self.scene.terrain.max_init_terrain_level = 2

        # v0.0.5 BrainStem-aligned crisp PD gains (Kp=75, Kd=6.0) + calm 6.0 rad/s hydraulic leg slew ceiling
        self.scene.robot.actuators["legs"].stiffness = RECOVERY_LEG_KP_NOMINAL
        self.scene.robot.actuators["legs"].damping = RECOVERY_LEG_KD_NOMINAL
        self.scene.robot.actuators["wheels"].damping = RECOVERY_WHEEL_KD_NOMINAL

        self.actions.joint_pos.min_delay = 0
        self.actions.joint_pos.max_delay = 3
        self.actions.joint_pos.jitter_prob = 0.25
        self.actions.joint_pos.max_target_rate_rad_s = RECOVERY_POLISH_LEG_TARGET_RATE_LIMIT
        self.actions.joint_vel.min_delay = 0
        self.actions.joint_vel.max_delay = 3
        self.actions.joint_vel.jitter_prob = 0.25
        self.actions.joint_vel.clip = {name: (-RECOVERY_WHEEL_VEL_CLIP, RECOVERY_WHEEL_VEL_CLIP) for name in JOINTS[12:]}
        self.actions.joint_vel.passive_zero_prob = RECOVERY_WHEEL_PASSIVE_ZERO_PROB

        # Harsh Sim2Real DR + 72-102 Nm leg ceiling & BrainStem-aligned 12.8-17.0 Nm slope-parking wheel brake!
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (0.80, 1.25)
        self.events.randomize_rigid_body_mass_others.params["mass_distribution_params"] = (0.80, 1.25)
        self.events.randomize_rigid_body_material.params["low_friction_range"] = (0.15, 0.45)
        self.events.randomize_rigid_body_material.params["high_friction_range"] = (0.45, 1.80)
        self.events.randomize_rigid_body_material.params["low_friction_prob"] = 0.50
        self.events.randomize_rigid_body_material.params["clamp_range"] = (0.15, 1.80)
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.78, 1.22)
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.78, 1.22)
        self.events.randomize_wheel_gains.params["normal_damping_scale_range"] = RECOVERY_WHEEL_KD_RANGE
        self.events.randomize_wheel_gains.params["locked_wheel_prob"] = RECOVERY_LOCKED_WHEEL_PROB
        self.events.randomize_wheel_gains.params["locked_damping_scale_range"] = (1.50, 2.20)
        self.events.randomize_wheel_gains.params["asym_wheel_prob"] = RECOVERY_ASYM_WHEEL_PROB
        self.events.randomize_wheel_gains.params["asym_damping_scale_range"] = (2.40, 4.20)
        self.events.randomize_effort_limits.params["leg_scale_range"] = (0.55, 0.85)
        self.events.randomize_effort_limits.params["wheel_scale_range"] = (0.75, 1.00)
        self.events.randomize_effort_limits.params["single_leg_fault_prob"] = 0.03
        self.events.randomize_effort_limits.params["dead_leg_fraction"] = 0.0
        self.events.randomize_effort_limits.params["crippled_scale_range"] = (0.18, 0.45)
        self.events.randomize_joint_params_legs.params["friction_distribution_params"] = (0.0, 3.5)
        self.events.randomize_joint_params_legs.params["armature_distribution_params"] = (0.0, 0.10)
        self.events.randomize_joint_params_wheels.params["friction_distribution_params"] = (0.0, 0.65)
        self.events.randomize_motor_zero_offset.params["offset_range"] = (-0.04, 0.04)
        self.events.push_upright_robot.interval_range_s = (3.0, 5.0)
        self.events.push_upright_robot.params["lin_vel_range"] = (-0.45, 0.45)
        self.events.push_upright_robot.params["ang_vel_range"] = (-0.50, 0.50)

        # Wider asymmetric CoM bucket shift
        solver = replace(
            self.sim.physics.solver_cfg,
            body_com_buckets=BodyComBucketRandomizationCfg(
                body_name_pattern=r"(?:^|/)Robot/Geometry/base_link$",
                x_offset_range=(-0.08, 0.08),
                y_offset_range=(-0.05, 0.05),
                z_offset_range=(-0.04, 0.06),
                num_buckets=RECOVERY_BASE_COM_BUCKETS,
                seed=42,
            ),
        )
        self.sim.physics = replace(self.sim.physics, class_type=None, solver_cfg=solver)


@configclass
class ThunderRecoveryPlayEnvCfg(ThunderRecoveryEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = recovery_terrain_cfg()
        self.events.reset_fallen.params["pose_profile"] = "all_pose"
        self.scene.num_envs = 16
        self.scene.terrain.max_init_terrain_level = None
        eval_level = os.environ.get("NEWPOSE_EVAL_LEVEL")
        if eval_level is not None:
            self.scene.terrain.fixed_level = int(eval_level)
        self.observations.policy.enable_corruption = False
        self.observations.single_obs.enable_corruption = False
        self.actions.joint_pos.min_delay = 1
        self.actions.joint_pos.max_delay = 1
        self.actions.joint_pos.jitter_prob = 0.0
        self.actions.joint_vel.min_delay = 1
        self.actions.joint_vel.max_delay = 1
        self.actions.joint_vel.jitter_prob = 0.0
        self.actions.joint_vel.passive_zero_prob = 0.0
        self.scene.robot.actuators["wheels"].damping = RECOVERY_WHEEL_KD_NOMINAL
        for name in list(vars(self.events)):
            if name.startswith("randomize_"):
                setattr(self.events, name, None)
        self.events.push_upright_robot = None
        self.curriculum.terrain_levels = None
        solver = ThunderMJWarpSolverCfg(
            class_type="thunder_lab3.tasks.thunder.mdp.randomization:NewtonThunderMJWarpManager",
            njmax=RECOVERY_SOLVER_NJMAX,
            nconmax=160,
            cone="pyramidal",
            impratio=1,
            integrator="implicitfast",
            update_data_interval=1,
            use_mujoco_contacts=False,
            sensor_bvh_shape_flags=int(ShapeFlags.COLLIDE_SHAPES),
            body_com_buckets=None,
            terrain_friction_floor=TerrainFrictionFloorCfg(),
            robot_shape_margin=0.0,
            robot_shape_gap=0.005,
        )
        self.sim.physics = replace(self.sim.physics, class_type=None, solver_cfg=solver)
