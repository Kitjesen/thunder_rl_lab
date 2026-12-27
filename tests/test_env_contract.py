"""CPU checks of commands, curriculum and the full terrain/reward contract."""
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np
import torch
import yaml

from thunder_lab3.tasks.thunder.env_cfg import (RewardsCfg,FreshRewardsCfg,CommandsCfg,ObservationsCfg,
    ThunderNewposeEnvCfg,ThunderNewposePlayEnvCfg,ThunderFreshEnvCfg,ThunderFreshPlayEnvCfg,
    ALL_JOINTS,CALF_LINKS,FOOT_LINKS,HEIGHT_SCANNER,HIPS,LEGS,THIGH_CALF,THIGH_LINKS,WHEELS)
from thunder_lab3.tasks.thunder.config import (
    BOXES_MAX_ADJACENT_DROP_M,BOXES_PROPORTION,CLIMB_TILE_EXIT_MARGIN_M,CONTACT_FORCE_THRESHOLD_N,EVAL_TERRAIN_MAP,FLAT_PROPORTION,
    FRESH_ACTION_SMOOTHNESS_L2_WEIGHT,FRESH_ANG_VEL_XY_L2_WEIGHT,
    FRESH_ANG_VEL_Z_ERR_L2_MAX,FRESH_ANG_VEL_Z_ERR_L2_WEIGHT,
    FRESH_BASE_CONTACT_TERM_THRESHOLD_N,
    FRESH_CALF_OVEREXT_SCALE,FRESH_CALF_SPLAY_WEIGHT,
    FRESH_CLIMB_MAX_PITCH_DOWN_DEG,FRESH_CLIMB_PITCH_DOWN_SCALE,
    FRESH_EXCESS_TILT_WEIGHT,FRESH_FLAT_MANEUVER_LAT_STD,FRESH_FLAT_POSTURE_SCALE,FRESH_FLAT_TURN_LEG_VEL_SCALE,
    FRESH_GAIT_CONTACT_THRESHOLD_N,FRESH_GAIT_MIN_CMD_SPEED,
    FRESH_HEIGHT_FINAL_SCALE,FRESH_HEIGHT_INIT_WEIGHT,FRESH_HEIGHT_L1_SCALE,FRESH_HEIGHT_MAX_REF_LAG,FRESH_HEIGHT_MAX_REF_SPEED,FRESH_HEIGHT_MIN_NORMAL_COS,
    FRESH_HEIGHT_TOLERANCE,FRESH_HILL_HOLD_CMD_MAX,FRESH_HILL_HOLD_DEADBAND_MPS,FRESH_HILL_HOLD_DRIFT_SCALE,FRESH_HILL_HOLD_L1_SCALE,
    FRESH_HIP_LATERAL_L2_SCALE,FRESH_HIP_POS_PENALTY_WEIGHT,FRESH_HIP_SMOOTH_DEADBAND_RAD,
    FRESH_HIP_SPLAY_L2_WEIGHT,FRESH_HIP_STRAIGHT_SCALE,FRESH_HIP_SYM_L2_SCALE,
    FRESH_HIP_VEL_L2_WEIGHT,FRESH_HIP_VEL_LATERAL_SCALE,
    FRESH_JOINT_POS_PENALTY_WEIGHT,FRESH_JOINT_POWER_WEIGHT,FRESH_JOINT_TORQUES_L2_WEIGHT,
    FRESH_KNEE_ABOVE_CHASSIS_WEIGHT,
    FRESH_LEG_JOINT_VEL_L2_WEIGHT,FRESH_LEG_TORQUE_EXCESS_SCALE_NM,FRESH_LEG_TORQUE_EXCESS_THRESHOLD_NM,FRESH_LEG_TORQUE_EXCESS_WEIGHT,
    FRESH_LEVEL_PITCH_DEG,FRESH_LEVEL_PITCH_SCALE,FRESH_LIN_VEL_Z_END_IT,FRESH_LIN_VEL_Z_FINAL_WEIGHT,
    FRESH_LOCAL_FLAT_LEG_LOCK_L2_WEIGHT,FRESH_LOCAL_FLAT_MAX_PTP_M,FRESH_LOCAL_FLAT_SYM_SCALE,FRESH_LOCAL_FLAT_TURN_SCALE,FRESH_LOCAL_FLAT_X,
    FRESH_MAX_CALF_FWD_DEG,FRESH_MAX_KNEE_ABOVE_HIP_M,FRESH_MAX_PITCH_DEG,FRESH_MAX_PITCH_DOWN_DEG,FRESH_MAX_ROLL_DEG,FRESH_MAX_WHEEL_BEHIND_HIP_M,
    FRESH_MIN_CALF_FWD_DEG,FRESH_PITCH_DOWN_SCALE,FRESH_ROLL_TILT_SCALE,
    FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_PITCH_DEG,FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_SCALE,FRESH_ROUGH_DOUBLE_FLIGHT_MULTI_AIR_SCALE,FRESH_ROUGH_DOUBLE_FLIGHT_WEIGHT,
    FRESH_ROUGH_OVERHANG_MAX_AIR_S,FRESH_ROUGH_OVERHANG_PENALTY_WEIGHT,
    FRESH_ROUGH_STRIDE_MAX_AIR_S,FRESH_ROUGH_STRIDE_MIN_AIR_S,FRESH_ROUGH_STRIDE_REAR_SCALE,FRESH_ROUGH_STRIDE_RHYTHM_WEIGHT,FRESH_ROUGH_STRIDE_STUTTER_SCALE,
    FRESH_ROUGH_SWING_CLEARANCE_AHEAD_M,FRESH_ROUGH_SWING_CLEARANCE_ALLOW_SINGLE,FRESH_ROUGH_SWING_CLEARANCE_OVER_TREAD_M,FRESH_ROUGH_SWING_CLEARANCE_TARGET_M,FRESH_ROUGH_SWING_CLEARANCE_WEIGHT,
    FRESH_ROUGH_TROT_GAIT_WEIGHT,
    FRESH_SMOOTH_HIP_TORQUE_SCALE,FRESH_SMOOTH_LEG_VEL_SCALE,
    FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_LATERAL_SCALE,FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_MULTI_SCALE,FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_SCALE,
    FRESH_SMOOTH_WHEEL_AIRBORNE_SLOPE_SCALE,FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD,FRESH_SMOOTH_WHEEL_AIRBORNE_WEIGHT,
    FRESH_STAIR_DROP_EDGE_FINAL_UPDATE,FRESH_STAIR_DROP_EDGE_FINAL_WEIGHT,FRESH_STAIR_DROP_EDGE_START_UPDATE,FRESH_STAIR_DROP_EDGE_WEIGHT,
    FRESH_STAIR_EDGE_SLIP_MIN_CONTACT_S,FRESH_STAIR_EDGE_SLIP_WEIGHT,
    FRESH_STAIR_WHEEL_LOCK_AIR_DEADBAND_MPS,FRESH_STAIR_WHEEL_LOCK_DEADBAND_MPS,FRESH_STAIR_WHEEL_LOCK_HILL_HOLD_L1_SCALE,FRESH_STAIR_WHEEL_LOCK_HILL_HOLD_SCALE,FRESH_STAIR_WHEEL_LOCK_REVERSE_SCALE,FRESH_STAIR_WHEEL_LOCK_WEIGHT,
    FRESH_STAND_HIP_TORQUE_SCALE,FRESH_STAND_STILL_POSTURE_SCALE,FRESH_STRAIGHT_VY_L2_WEIGHT,FRESH_TARGET_HEIGHT,
    FRESH_TOTAL_POWER_CAP_W,FRESH_TOTAL_POWER_CAP_WEIGHT,FRESH_TOTAL_POWER_MAX_PENALTY,FRESH_TOTAL_POWER_SCALE_W,
    FRESH_TRACK_ANG_VEL_Z_WEIGHT,FRESH_TRACK_LIN_VEL_XY_WEIGHT,FRESH_TRACK_YAW_STD,
    FRESH_UNEVEN_STUMBLE_FINAL_UPDATE,FRESH_UNEVEN_STUMBLE_FINAL_WEIGHT,FRESH_UNEVEN_STUMBLE_ORTHO_GRACE_STEPS,FRESH_UNEVEN_STUMBLE_WEIGHT,
    FRESH_VELOCITY_STALL_GRACE_STEPS,FRESH_VELOCITY_STALL_MAX_DEFICIT,FRESH_VELOCITY_STALL_MIN_CMD,
    FRESH_VELOCITY_STALL_SMOOTH_TARGET_RATIO,FRESH_VELOCITY_STALL_TARGET_RATIO,FRESH_VELOCITY_STALL_WEIGHT,
    FRESH_WHEEL_OPPOSING_BRAKE_POWER_SCALE,FRESH_WHEEL_OPPOSING_BRAKE_SCALE,FRESH_WHEEL_POWER_WEIGHT,FRESH_WHEEL_RETREAT_WEIGHT,FRESH_WHEEL_RISER_STUMBLE_FORCE_SCALE_N,FRESH_WHEEL_RISER_STUMBLE_MAX_FORCE_PENALTY,
    FRESH_WHEEL_RISER_STUMBLE_MAX_TOTAL,FRESH_WHEEL_RISER_STUMBLE_RATIO,FRESH_WHEEL_RISER_STUMBLE_THRESHOLD_N,
    FRESH_WHEEL_SLIP_WEIGHT,FRESH_WHEEL_STAND_TORQUE_SCALE,FRESH_WHEEL_TORQUES_L2_WEIGHT,
    MAX_INIT_TERRAIN_LEVEL,RANDOM_ROUGH_PROPORTION,SLOPE_DOWN_PROPORTION,SOLVER_NJMAX,
    STAIR_STEP_WIDTH_RANGE,STAIRS_UP_PROPORTION,TERRAIN_SCHEMA,
    UNDESIRED_CONTACT_FINAL_UPDATE,UNDESIRED_CONTACT_FINAL_WEIGHT,
    UNDESIRED_CONTACT_FORCE_SCALE_N,UNDESIRED_CONTACT_MAX_FORCE_PENALTY,UNDESIRED_CONTACT_MAX_TOTAL,
    UNDESIRED_CONTACT_SMOOTH_SCALE,UNDESIRED_CONTACT_SMOOTH_THRESHOLD_N,
    UNDESIRED_CONTACT_THRESHOLD_N,UNDESIRED_CONTACT_WEIGHT,WAVE_PROPORTION)
from thunder_lab3.tasks.thunder.mdp.terms import HeightOptions
from thunder_lab3.tasks.thunder.terrain import (terrain_cfg,pyramid_slope,gradual_random_grid_terrain,
    bounded_boxes_terrain,ThunderExactStairsGenerator)
from thunder_lab3.tasks.thunder.mdp import terms as mdp
from thunder_lab3.tasks.thunder import make_env
from thunder_lab3.assets.contract import POSE,POSE_CONTACT_HEIGHT,POSE_SPAWN_HEIGHT


class FullContractTest(unittest.TestCase):
    @staticmethod
    def contact_fixture(count=1):
        history=torch.zeros(count,8,1,3)
        sensor=NS(cfg=NS(update_period=.0025,history_length=8),
            data=NS(net_normal_forces_w_history=NS(torch=history)))
        env=NS(num_envs=count,device='cpu',physics_dt=.0025,step_dt=.02,common_step_counter=0,
            cfg=NS(scene=NS(lazy_sensor_update=False)),scene=NS(sensors={'contact_forces':sensor}),
            _physics_handles_decimation=False)
        return env,NS(name='contact_forces',body_ids=[0]),history

    def test_fresh_contact_does_not_turn_sparse_impacts_into_continuous_duration(self):
        env,cfg,history=self.contact_fixture()
        for step in range(1,6):
            env.common_step_counter=step;history.zero_();history[:,3,0,2]=30.
            self.assertFalse(bool(mdp.fresh_leg_contact_failure(env,cfg).any()))
            self.assertEqual(env._leg_contact['samples'].item(),0)
            self.assertEqual(env._leg_contact['duration'].item(),0.)
        self.assertTrue(env._leg_contact['touched'].item())

    def test_fresh_contact_exactly_forty_consecutive_samples_fail_not_thirty_nine(self):
        env,cfg,history=self.contact_fixture(2)
        history[:,:,:,2]=30.
        for step in range(1,5):
            env.common_step_counter=step
            self.assertFalse(bool(mdp.fresh_leg_contact_failure(env,cfg).any()))
        env.common_step_counter=5
        history[1,0,0,2]=0.
        self.assertEqual(mdp.fresh_leg_contact_failure(env,cfg).tolist(),[True,False])
        self.assertEqual(env._leg_contact['samples'].tolist(),[40,0])
        self.assertAlmostEqual(env._leg_contact['duration'][0].item(),.1,places=7)

    def test_fresh_contact_retains_peak_and_touch_thresholds(self):
        env,cfg,history=self.contact_fixture(3)
        history[:,4,0,2]=torch.tensor([500.,499.,5.])
        self.assertEqual(mdp.fresh_leg_contact_failure(env,cfg).tolist(),[True,False,False])
        self.assertEqual(env._leg_contact['touched'].tolist(),[True,True,False])
        self.assertEqual(env._leg_contact['duration'].tolist(),[0.,0.,0.])

    def test_five_ms_contact_still_requires_100ms_not_200ms(self):
        env,cfg,_=self.contact_fixture(2)
        history=torch.zeros(2,4,1,3)
        sensor=env.scene.sensors['contact_forces']
        sensor.cfg.update_period=env.physics_dt=.005
        sensor.cfg.history_length=4
        sensor.data.net_normal_forces_w_history.torch=history
        history[:,:,:,2]=30.
        for step in range(1,5):
            env.common_step_counter=step
            self.assertFalse(bool(mdp.fresh_leg_contact_failure(env,cfg).any()))
        env.common_step_counter=5
        history[1,0,0,2]=0.
        self.assertEqual(mdp.fresh_leg_contact_failure(env,cfg).tolist(),[True,False])
        self.assertEqual(env._leg_contact['samples'].tolist(),[20,0])
        self.assertAlmostEqual(env._leg_contact['duration'][0].item(),.1,places=7)

    def test_fresh_contact_rejects_overlapping_or_lazy_history(self):
        for key,value in (('period',.005),('length',7),('physics',.005),('lazy',True),('decimation',True)):
            env,cfg,_=self.contact_fixture()
            sensor=env.scene.sensors['contact_forces']
            if key=='period':sensor.cfg.update_period=value
            elif key=='length':sensor.cfg.history_length=value
            elif key=='physics':env.physics_dt=value
            elif key=='lazy':env.cfg.scene.lazy_sensor_update=value
            else:env._physics_handles_decimation=value
            with self.assertRaises(ValueError):mdp.fresh_leg_contact_failure(env,cfg)

    def test_fresh_contact_partial_reset_and_duplicate_calls_do_not_recount_samples(self):
        env,cfg,history=self.contact_fixture(2)
        history[:,:,:,2]=30.
        env.common_step_counter=1
        mdp.fresh_leg_contact_failure(env,cfg)
        mdp.fresh_leg_contact_failure(env,cfg)
        self.assertEqual(env._leg_contact['samples'].tolist(),[8,8])
        term=object.__new__(mdp.ThunderVelocityCommand);term._env=env
        term.robot=NS(data=NS(root_pos_w=NS(torch=torch.zeros(2,3)),
            root_quat_w=NS(torch=torch.tensor([[0.,0.,0.,1.]]).repeat(2,1))))
        for name in ('travel_expected','travel_progress','travel_peak','travel_radius','tilt_duration'):
            setattr(term,name,torch.ones(2))
        term.travel_failed=torch.ones(2,dtype=torch.bool)
        term.travel_previous=torch.ones(2,2);term.travel_step=torch.ones(2,dtype=torch.long)
        term.travel_yaw=torch.ones(2);term.travel_axis=torch.ones(2,2)
        with patch.object(mdp.lab_mdp.UniformVelocityCommand,'reset',return_value={}):term.reset([0])
        self.assertEqual(env._leg_contact['samples'].tolist(),[0,8])
        mdp.fresh_leg_contact_failure(env,cfg)
        self.assertEqual(env._leg_contact['samples'].tolist(),[0,8])
        env.common_step_counter=2
        mdp.fresh_leg_contact_failure(env,cfg)
        self.assertEqual(env._leg_contact['samples'].tolist(),[8,16])

    def test_explicit_seed_reaches_environment_before_construction(self):
        cfg=NS(seed=0,apply_candidate_features=lambda:None)
        with patch.dict('os.environ',{'NEWPOSE_SEED':'17','NEWPOSE_CANDIDATE_OVERRIDES':'{}'}), \
                patch('isaaclab.envs.ManagerBasedRLEnv',return_value='created') as constructor:
            self.assertEqual(make_env(cfg),'created')
            self.assertEqual(cfg.seed,17)
            constructor.assert_called_once_with(cfg=cfg)
        with patch.dict('os.environ',{'NEWPOSE_SEED':'-1','NEWPOSE_CANDIDATE_OVERRIDES':'{}'}):
            with self.assertRaises(ValueError):make_env(cfg)

    def test_fresh_defaults_are_independent_of_legacy_and_match_go2_initial_levels(self):
        with patch('thunder_lab3.tasks.thunder.env_cfg.robot_cfg',return_value=None), \
                patch('thunder_lab3.tasks.thunder.env_cfg.fresh_actions_cfg',return_value=NS(fresh_actions=True)):
            fresh=ThunderFreshEnvCfg();legacy=ThunderNewposeEnvCfg()
        self.assertEqual(fresh.newpose_terrain_schema,TERRAIN_SCHEMA)
        self.assertEqual(fresh.newpose_physics_schema,'newton_mjwarp_triangle_v1')
        self.assertEqual(fresh.scene.terrain.max_init_terrain_level,MAX_INIT_TERRAIN_LEVEL)
        self.assertEqual(legacy.scene.terrain.max_init_terrain_level,5)
        self.assertEqual(fresh.sim.physics_material,fresh.scene.terrain.physics_material)
        self.assertIs(fresh.scene.terrain.terrain_generator.class_type,ThunderExactStairsGenerator)
        self.assertEqual(fresh.scene.terrain.terrain_generator.sub_terrains['pyramid_stairs'].step_width_range,STAIR_STEP_WIDTH_RANGE)
        self.assertEqual(fresh.scene.terrain.terrain_generator.sub_terrains['pyramid_stairs_inv'].step_width_range,STAIR_STEP_WIDTH_RANGE)
        self.assertIsNone(legacy.scene.terrain.terrain_generator.sub_terrains['pyramid_stairs'].step_width_range)
        self.assertTrue(fresh.actions.fresh_actions)
        self.assertEqual(fresh.episode_length_s,25.)
        self.assertEqual(fresh.scene.contact_forces.update_period,.005)
        self.assertEqual(fresh.scene.contact_forces.history_length,4)
        self.assertAlmostEqual(fresh.scene.contact_forces.update_period*fresh.scene.contact_forces.history_length,
            fresh.sim.dt*fresh.decimation)
        self.assertEqual(legacy.scene.contact_forces.history_length,3)
        self.assertIs(fresh.scene.terrain.terrain_generator.sub_terrains['boxes'].function,bounded_boxes_terrain)
        self.assertEqual(fresh.scene.terrain.terrain_generator.sub_terrains['boxes'].max_adjacent_drop,BOXES_MAX_ADJACENT_DROP_M)
        self.assertIsNot(legacy.scene.terrain.terrain_generator.sub_terrains['boxes'].function,gradual_random_grid_terrain)
        self.assertEqual((fresh.height_weight,fresh.hip_extra_weight),(FRESH_HEIGHT_INIT_WEIGHT,0.))
        self.assertEqual((legacy.height_weight,legacy.hip_extra_weight),(0.,0.))
        from isaaclab.envs import mdp as lab_mdp
        self.assertEqual(fresh.rewards.contact_forces.params['threshold'],CONTACT_FORCE_THRESHOLD_N)
        self.assertEqual(legacy.rewards.contact_forces.params['threshold'],450.)
        self.assertIs(fresh.rewards.undesired_contacts.func,mdp.terrain_aware_undesired_contacts)
        self.assertIs(legacy.rewards.undesired_contacts.func,mdp.nonwheel_contact_cost)
        self.assertEqual(fresh.rewards.undesired_contacts.weight,UNDESIRED_CONTACT_WEIGHT)
        self.assertEqual(fresh.rewards.undesired_contacts.params['threshold'],UNDESIRED_CONTACT_THRESHOLD_N)
        self.assertEqual(fresh.rewards.undesired_contacts.params['force_scale'],UNDESIRED_CONTACT_FORCE_SCALE_N)
        self.assertEqual(fresh.rewards.undesired_contacts.params['smooth_threshold'],UNDESIRED_CONTACT_SMOOTH_THRESHOLD_N)
        self.assertEqual(fresh.curriculum.undesired_contacts.params,dict(
            term_name='undesired_contacts',initial_weight=UNDESIRED_CONTACT_WEIGHT,
            final_weight=UNDESIRED_CONTACT_FINAL_WEIGHT,start_it=0,end_it=UNDESIRED_CONTACT_FINAL_UPDATE))
        self.assertFalse(hasattr(fresh.terminations,'terrain_tile_exit'))
        self.assertIs(fresh.terminations.climb_tile_exit.func,mdp.climb_tile_exit)
        self.assertTrue(fresh.terminations.climb_tile_exit.time_out)
        self.assertEqual(fresh.terminations.climb_tile_exit.params['margin'],CLIMB_TILE_EXIT_MARGIN_M)
        self.assertIs(fresh.terminations.terrain_out_of_bounds.func,mdp.terrain_out_of_bounds)
        self.assertTrue(fresh.terminations.terrain_out_of_bounds.time_out)
        self.assertTrue(fresh.terminations.time_out.time_out)
        self.assertFalse(fresh.terminations.body_inverted.time_out)
        self.assertIsNone(fresh.terminations.leg_contact)
        self.assertEqual(fresh.terminations.stair_base_contact.params['threshold'],FRESH_BASE_CONTACT_TERM_THRESHOLD_N)
        self.assertEqual(legacy.terminations.stair_base_contact.params['threshold'],1.)
        self.assertIs(legacy.terminations.leg_contact.func,mdp.leg_contact_failure)
        self.assertEqual(fresh.scene.terrain.terrain_generator.sub_terrains['flat'].proportion,FLAT_PROPORTION)
        self.assertEqual(fresh.scene.terrain.terrain_generator.sub_terrains['boxes'].proportion,BOXES_PROPORTION)
        self.assertEqual(fresh.scene.terrain.terrain_generator.sub_terrains['pyramid_stairs_inv'].proportion,STAIRS_UP_PROPORTION)
        self.assertEqual(fresh.scene.terrain.terrain_generator.sub_terrains['random_rough'].proportion,RANDOM_ROUGH_PROPORTION)
        self.assertEqual(fresh.scene.terrain.terrain_generator.sub_terrains['hf_pyramid_slope'].proportion,SLOPE_DOWN_PROPORTION)
        self.assertEqual(fresh.scene.terrain.terrain_generator.sub_terrains['wave'].proportion,WAVE_PROPORTION)
        self.assertAlmostEqual(sum(x.proportion for x in fresh.scene.terrain.terrain_generator.sub_terrains.values()),1.)

    def test_fresh_pose_height_and_reward_course_do_not_mutate_legacy(self):
        from go2_rl_lab.tasks.mixed.env_cfg import PhysicsCfg as Go2PhysicsCfg
        from isaaclab_newton.physics import NewtonCollisionPipelineCfg

        def asset(**kwargs):
            return NS(init_state=NS(joint_pos=dict(kwargs.get('pose',POSE)),
                pos=(0.,0.,kwargs.get('spawn_height',.46))))
        with patch('thunder_lab3.tasks.thunder.env_cfg.robot_cfg',side_effect=asset), \
                patch('thunder_lab3.tasks.thunder.env_cfg.fresh_actions_cfg',return_value=None):
            fresh=ThunderFreshEnvCfg();legacy=ThunderNewposeEnvCfg();other=ThunderFreshEnvCfg()
        self.assertEqual(fresh.scene.robot.init_state.joint_pos,POSE)
        self.assertEqual(fresh.scene.robot.init_state.pos[2],POSE_SPAWN_HEIGHT)
        self.assertEqual(legacy.scene.robot.init_state.joint_pos,POSE)
        self.assertEqual(legacy.scene.robot.init_state.pos[2],.46)
        self.assertEqual(fresh.scene.num_envs,16384)
        self.assertEqual(legacy.scene.num_envs,4096)
        self.assertEqual(fresh.sim.physics.collision_cfg.max_triangle_pairs,2_500_000)
        self.assertEqual(fresh.sim.physics.collision_cfg.max_triangle_pairs,
            Go2PhysicsCfg().newton_mjwarp.collision_cfg.max_triangle_pairs)
        self.assertIsNone(legacy.sim.physics.collision_cfg)
        self.assertEqual(NewtonCollisionPipelineCfg().max_triangle_pairs,1_000_000)
        official=Go2PhysicsCfg().newton_mjwarp
        for name in ('integrator','nconmax','cone','impratio','update_data_interval','use_mujoco_contacts'):
            self.assertEqual(getattr(fresh.sim.physics.solver_cfg,name),getattr(official.solver_cfg,name))
        self.assertEqual(fresh.sim.physics.solver_cfg.njmax,SOLVER_NJMAX)
        self.assertEqual(fresh.sim.physics.default_shape_cfg.margin,official.default_shape_cfg.margin)
        self.assertEqual((legacy.sim.physics.solver_cfg.integrator,legacy.sim.physics.solver_cfg.nconmax,
            legacy.sim.physics.default_shape_cfg.margin),('euler',None,0.))
        self.assertEqual((fresh.sim.dt,fresh.decimation,fresh.episode_length_s),(.005,4,25.))
        self.assertEqual(fresh.height_options.target_height,FRESH_TARGET_HEIGHT)
        self.assertEqual(fresh.height_options.tolerance,FRESH_HEIGHT_TOLERANCE)
        self.assertEqual(fresh.height_options.max_reference_speed,FRESH_HEIGHT_MAX_REF_SPEED)
        self.assertEqual(fresh.height_options.max_reference_lag,FRESH_HEIGHT_MAX_REF_LAG)
        self.assertEqual(fresh.height_options.min_valid_fraction,.8)
        self.assertTrue(fresh.height_options.use_surface_normal)
        self.assertAlmostEqual(fresh.height_options.min_normal_cos,FRESH_HEIGHT_MIN_NORMAL_COS)
        self.assertEqual(fresh.height_options.l1_scale,FRESH_HEIGHT_L1_SCALE)
        self.assertEqual(fresh.rewards.cropped_ground_height.weight,FRESH_HEIGHT_INIT_WEIGHT)
        self.assertFalse(hasattr(legacy.rewards,'cropped_ground_height'))
        self.assertEqual(fresh.curriculum.base_linear_velocity_z.params,
            dict(term_name='lin_vel_z_l2',initial_weight=-2.,final_weight=FRESH_LIN_VEL_Z_FINAL_WEIGHT,start_it=0,end_it=FRESH_LIN_VEL_Z_END_IT))
        self.assertEqual(fresh.curriculum.base_height.params,
            dict(term_name='cropped_ground_height',initial_weight=FRESH_HEIGHT_INIT_WEIGHT,
                 final_weight=FRESH_HEIGHT_INIT_WEIGHT*FRESH_HEIGHT_FINAL_SCALE,start_it=0,end_it=5000))
        self.assertFalse(hasattr(legacy.curriculum,'base_height'))
        fresh.scene.robot.init_state.joint_pos['fr_thigh_joint']=0.
        fresh.height_options.target_height=.5
        self.assertEqual(other.scene.robot.init_state.joint_pos,POSE)
        self.assertEqual(other.height_options.target_height,FRESH_TARGET_HEIGHT)
        self.assertEqual(legacy.scene.robot.init_state.joint_pos,POSE)

    def test_fresh_height_ablation_removes_and_restores_its_schedule(self):
        with patch('thunder_lab3.tasks.thunder.env_cfg.robot_cfg',return_value=None), \
                patch('thunder_lab3.tasks.thunder.env_cfg.fresh_actions_cfg',return_value=None):
            cfg=ThunderFreshEnvCfg()
        cfg.height_weight=0.;cfg.apply_candidate_features()
        self.assertFalse(hasattr(cfg.rewards,'cropped_ground_height'))
        self.assertIsNone(cfg.curriculum.base_height)
        cfg.height_weight=-.5;cfg.apply_candidate_features()
        self.assertEqual(cfg.rewards.cropped_ground_height.weight,-.5)
        self.assertEqual(cfg.curriculum.base_height.params['initial_weight'],-.5)
        self.assertEqual(cfg.curriculum.base_height.params['final_weight'],-.5*FRESH_HEIGHT_FINAL_SCALE)

    def test_playback_disables_new_uncertainty_without_mutating_training(self):
        with patch('thunder_lab3.tasks.thunder.env_cfg.robot_cfg',return_value=None), \
                patch('thunder_lab3.tasks.thunder.env_cfg.fresh_actions_cfg',return_value=None):
            play=ThunderFreshPlayEnvCfg();train=ThunderFreshEnvCfg()
        self.assertFalse(play.observations.policy.enable_corruption)
        self.assertFalse(play.observations.single_obs.enable_corruption)
        self.assertTrue(train.observations.policy.enable_corruption)
        self.assertIsNone(play.sim.physics.solver_cfg.body_com_buckets)
        self.assertIsNotNone(train.sim.physics.solver_cfg.body_com_buckets)
        self.assertIsNone(play.terminations.climb_tile_exit)
        self.assertIsNotNone(train.terminations.climb_tile_exit)
        for name in vars(train.events):
            if name.startswith('randomize_'):
                self.assertIsNotNone(getattr(train.events,name))
                self.assertIsNone(getattr(play.events,name))

    def test_fresh_reward_changes_remove_contact_onset_bonus_and_unverified_mirror(self):
        old=RewardsCfg();fresh=FreshRewardsCfg()
        def weights(cfg):return {k:v.weight for k,v in vars(cfg).items() if hasattr(v,'weight') and v.weight}
        from go2_rl_lab.tasks.mixed.env_cfg import RewardsCfg as Go2RewardsCfg
        official=Go2RewardsCfg()
        for name in ('joint_acc_l2',
                'joint_pos_limits','action_rate_l2'):
            expected=getattr(official,name).weight
            self.assertEqual(getattr(fresh,name).weight,getattr(expected,'newton_mjwarp',expected),name)
        self.assertEqual(fresh.joint_power.weight,FRESH_JOINT_POWER_WEIGHT)
        self.assertEqual(fresh.wheel_power.weight,FRESH_WHEEL_POWER_WEIGHT)
        self.assertIs(fresh.wheel_power.func,mdp.power)
        self.assertEqual(fresh.wheel_power.params['asset_cfg'].joint_names,WHEELS.joint_names)
        self.assertIs(fresh.total_power_cap_l2.func,mdp.total_power_cap_l2)
        self.assertEqual(fresh.total_power_cap_l2.weight,FRESH_TOTAL_POWER_CAP_WEIGHT)
        self.assertEqual(fresh.total_power_cap_l2.params['asset_cfg'].joint_names,ALL_JOINTS.joint_names)
        self.assertEqual(fresh.total_power_cap_l2.params['cap_w'],FRESH_TOTAL_POWER_CAP_W)
        self.assertEqual(fresh.ang_vel_xy_l2.weight,FRESH_ANG_VEL_XY_L2_WEIGHT)
        self.assertIs(fresh.track_lin_vel_xy_exp.func,mdp.intended_track_lin_vel_xy_exp)
        self.assertEqual(fresh.track_lin_vel_xy_exp.weight,FRESH_TRACK_LIN_VEL_XY_WEIGHT)
        self.assertEqual(fresh.track_ang_vel_z_exp.weight,FRESH_TRACK_ANG_VEL_Z_WEIGHT)
        self.assertIs(fresh.ang_vel_z_err_l2.func,mdp.ang_vel_z_err_l2)
        self.assertEqual(fresh.ang_vel_z_err_l2.weight,FRESH_ANG_VEL_Z_ERR_L2_WEIGHT)
        self.assertEqual(fresh.ang_vel_z_err_l2.params,{'command_name':'base_velocity','max_penalty':FRESH_ANG_VEL_Z_ERR_L2_MAX})
        self.assertFalse(hasattr(old,'ang_vel_z_err_l2'))
        self.assertIs(fresh.velocity_stall_penalty.func,mdp.velocity_stall_penalty)
        self.assertEqual(fresh.velocity_stall_penalty.weight,FRESH_VELOCITY_STALL_WEIGHT)
        self.assertEqual(fresh.velocity_stall_penalty.params,dict(
            command_name='base_velocity',min_cmd_speed=FRESH_VELOCITY_STALL_MIN_CMD,
            target_ratio=FRESH_VELOCITY_STALL_TARGET_RATIO,max_deficit=FRESH_VELOCITY_STALL_MAX_DEFICIT,
            grace_steps=FRESH_VELOCITY_STALL_GRACE_STEPS,
            smooth_target_ratio=FRESH_VELOCITY_STALL_SMOOTH_TARGET_RATIO,
            smooth_terrains=mdp.SMOOTH_ROLLING_TERRAINS,
            flat_target_ratio=0.92,
            stairs_down_target_ratio=0.62,
            stairs_down_terrains=mdp.STAIRS_DOWN_TERRAINS,
            stairs_up_low_target_ratio=0.54,
            stairs_up_low_terrains=mdp.STAIRS_UP_TERRAINS,
            stairs_up_low_max_level=6,
            deep_stall_ratio=0.30,
            deep_stall_scale=0.70,
            deep_stall_terrains=mdp.STAIRS_DOWN_TERRAINS + ('slope_bridge', 'crossfall', 'single_curb_step'),
            hold_drift_scale=FRESH_HILL_HOLD_DRIFT_SCALE,
            hold_l1_scale=FRESH_HILL_HOLD_L1_SCALE,
            hold_cmd_max=FRESH_HILL_HOLD_CMD_MAX,
            hold_deadband_mps=FRESH_HILL_HOLD_DEADBAND_MPS,
            hold_terrains=mdp.HILL_HOLD_TERRAINS,
            max_cmd_speed=0.78,
            max_cmd_speed_terrains=mdp.STAIRS_UP_TERRAINS + mdp.STAIRS_DOWN_TERRAINS))
        self.assertFalse(hasattr(old,'velocity_stall_penalty'))
        self.assertEqual(fresh.action_smoothness_l2.weight,FRESH_ACTION_SMOOTHNESS_L2_WEIGHT)
        self.assertEqual(fresh.joint_torques_l2.weight,FRESH_JOINT_TORQUES_L2_WEIGHT)
        self.assertEqual(fresh.joint_torques_l2.params['asset_cfg'].joint_names,THIGH_CALF.joint_names)
        self.assertEqual(old.joint_torques_l2.weight,-3.e-5)
        self.assertEqual(fresh.wheel_torques_l2.weight,FRESH_WHEEL_TORQUES_L2_WEIGHT)
        self.assertEqual(old.wheel_torques_l2.weight,-.0015)
        self.assertEqual(fresh.contact_forces.params['threshold'],CONTACT_FORCE_THRESHOLD_N)
        self.assertEqual(old.contact_forces.params['threshold'],450.)
        # v0.5.0 restored v0.2.5 zero-twist hip, parallel-elbow stair posture & unified diagonal gait terms
        self.assertIs(fresh.hip_pos_penalty_l1.func,mdp.hip_deviation_l1)
        self.assertEqual(fresh.hip_pos_penalty_l1.weight,FRESH_HIP_POS_PENALTY_WEIGHT)
        self.assertEqual(fresh.hip_pos_penalty_l1.params['asset_cfg'].joint_names,HIPS.joint_names)
        self.assertEqual(fresh.hip_pos_penalty_l1.params['straight_scale'],FRESH_HIP_STRAIGHT_SCALE)
        self.assertIs(fresh.hip_splay_l2.func,mdp.hip_deviation_l2)
        self.assertEqual(fresh.hip_splay_l2.weight,FRESH_HIP_SPLAY_L2_WEIGHT)
        self.assertEqual(fresh.hip_splay_l2.params['lateral_scale'],FRESH_HIP_LATERAL_L2_SCALE)
        self.assertEqual(fresh.hip_splay_l2.params['sym_scale'],FRESH_HIP_SYM_L2_SCALE)
        self.assertIs(fresh.straight_hip_vel_l2.func,mdp.straight_hip_vel_l2)
        self.assertEqual(fresh.straight_hip_vel_l2.weight,FRESH_HIP_VEL_L2_WEIGHT)
        self.assertIs(fresh.straight_lateral_vel_l2.func,mdp.straight_lateral_vel_l2)
        self.assertEqual(fresh.straight_lateral_vel_l2.weight,FRESH_STRAIGHT_VY_L2_WEIGHT)
        self.assertIs(fresh.excess_tilt_l2.func,mdp.excess_tilt_l2)
        self.assertEqual(fresh.excess_tilt_l2.weight,FRESH_EXCESS_TILT_WEIGHT)
        from thunder_lab3.tasks.thunder.config import (
            FRESH_ASYMMETRIC_MAX_ROLL_DEG,
            FRESH_CLIMB_ENTRY_FRONT_X,
            FRESH_CLIMB_ENTRY_MAX_COST,
            FRESH_CLIMB_ENTRY_MAX_TARGET_DEG,
            FRESH_CLIMB_ENTRY_MIN_CMD_VX,
            FRESH_CLIMB_ENTRY_MIN_STEP_M,
            FRESH_CLIMB_ENTRY_PITCH_L1_SCALE,
            FRESH_CLIMB_ENTRY_PITCH_RATIO,
            FRESH_CLIMB_ENTRY_PITCH_SCALE,
            FRESH_CLIMB_ENTRY_REAR_X,
            FRESH_CLIMB_ENTRY_WHEELBASE_M,
            FRESH_CLIMB_ENTRY_Y,
            FRESH_FLAT_PITCH_DEG,
            FRESH_FLAT_PITCH_L1_SCALE,
            FRESH_FLAT_PITCH_MAX_COST,
            FRESH_FLAT_PITCH_SCALE,
            FRESH_MANEUVER_MAX_ROLL_DEG,
            FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD,
            FRESH_STAIR_ENTRY_MAX_REAR_HIP_H_M,
            FRESH_STAIR_ENTRY_REAR_STILT_L1_SCALE,
            FRESH_STAIR_ENTRY_REAR_STILT_MAX_PENALTY,
            FRESH_STAIR_ENTRY_REAR_STILT_WEIGHT,
            FRESH_TOTAL_POWER_CAP_CLIMB_W,
            FRESH_TRACK_LIN_VEL_XY_SMOOTH_STD,
            FRESH_TRACK_LIN_VEL_XY_STD,
            STAIR_STRAIGHT_FIRM_TERRAINS,
            STAIR_STRAIGHT_FIRM_VY_L2_SCALE,
            STAIR_STRAIGHT_FIRM_WZ_L2_SCALE,
        )
        self.assertEqual(fresh.track_lin_vel_xy_exp.params['std'],FRESH_TRACK_LIN_VEL_XY_STD)
        self.assertEqual(fresh.track_lin_vel_xy_exp.params['smooth_std'],FRESH_TRACK_LIN_VEL_XY_SMOOTH_STD)
        self.assertEqual(fresh.track_lin_vel_xy_exp.params['smooth_terrains'],('flat',))
        self.assertEqual(fresh.total_power_cap_l2.params['climb_cap_w'],FRESH_TOTAL_POWER_CAP_CLIMB_W)
        self.assertEqual(fresh.total_power_cap_l2.params['climb_terrains'],('hf_pyramid_slope_inv','slope_bridge'))
        self.assertEqual(fresh.total_power_cap_l2.params['climb_level_gated_terrains'],mdp.STAIRS_UP_TERRAINS)
        self.assertEqual(fresh.total_power_cap_l2.params['climb_max_level'],9)
        self.assertEqual(fresh.excess_tilt_l2.params,{
            'max_pitch_deg':FRESH_MAX_PITCH_DEG,'max_roll_deg':FRESH_MAX_ROLL_DEG,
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
            'flat_pitch_deg':FRESH_FLAT_PITCH_DEG,
            'flat_pitch_scale':FRESH_FLAT_PITCH_SCALE,
            'flat_pitch_l1_scale':FRESH_FLAT_PITCH_L1_SCALE,
            'flat_pitch_max_cost':FRESH_FLAT_PITCH_MAX_COST,
            'flat_pitch_height_sensor_cfg':HEIGHT_SCANNER,
            'flat_pitch_local_flat_x':FRESH_LOCAL_FLAT_X,
            'flat_pitch_local_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M,
            'flat_pitch_exclude_terrains':mdp.SLOPE_TERRAINS+mdp.CROSSFALL_TERRAINS+mdp.STAIRS_UP_TERRAINS,
            'climb_entry_height_sensor_cfg':HEIGHT_SCANNER,
            'climb_entry_rear_x':FRESH_CLIMB_ENTRY_REAR_X,
            'climb_entry_front_x':FRESH_CLIMB_ENTRY_FRONT_X,
            'climb_entry_y':FRESH_CLIMB_ENTRY_Y,
            'climb_entry_rear_flat_max_ptp_m':FRESH_LOCAL_FLAT_MAX_PTP_M,
            'climb_entry_min_step_m':FRESH_CLIMB_ENTRY_MIN_STEP_M,
            'climb_entry_min_cmd_vx':FRESH_CLIMB_ENTRY_MIN_CMD_VX,
            'climb_entry_wheelbase_m':FRESH_CLIMB_ENTRY_WHEELBASE_M,
            'climb_entry_pitch_ratio':FRESH_CLIMB_ENTRY_PITCH_RATIO,
            'climb_entry_max_target_deg':FRESH_CLIMB_ENTRY_MAX_TARGET_DEG,
            'climb_entry_pitch_scale':FRESH_CLIMB_ENTRY_PITCH_SCALE,
            'climb_entry_pitch_l1_scale':FRESH_CLIMB_ENTRY_PITCH_L1_SCALE,
            'climb_entry_max_cost':FRESH_CLIMB_ENTRY_MAX_COST})
        self.assertIs(fresh.stair_entry_rear_stilt_l2.func,mdp.stair_entry_rear_stilt_l2)
        self.assertEqual(fresh.stair_entry_rear_stilt_l2.weight,FRESH_STAIR_ENTRY_REAR_STILT_WEIGHT)
        self.assertEqual(fresh.stair_entry_rear_stilt_l2.params['max_rear_hip_height_m'],FRESH_STAIR_ENTRY_MAX_REAR_HIP_H_M)
        self.assertEqual(fresh.stair_entry_rear_stilt_l2.params['rear_x_range'],FRESH_CLIMB_ENTRY_REAR_X)
        self.assertEqual(fresh.stair_entry_rear_stilt_l2.params['front_x_range'],FRESH_CLIMB_ENTRY_FRONT_X)
        self.assertEqual(fresh.stair_entry_rear_stilt_l2.params['min_step_m'],FRESH_CLIMB_ENTRY_MIN_STEP_M)
        self.assertEqual(fresh.stair_entry_rear_stilt_l2.params['l1_scale'],FRESH_STAIR_ENTRY_REAR_STILT_L1_SCALE)
        self.assertEqual(fresh.stair_entry_rear_stilt_l2.params['max_penalty'],FRESH_STAIR_ENTRY_REAR_STILT_MAX_PENALTY)
        self.assertFalse(hasattr(old,'stair_entry_rear_stilt_l2'))
        self.assertFalse(hasattr(old,'excess_tilt_l2'))
        self.assertIs(fresh.lin_vel_z_l2.func,mdp.non_climbing_lin_vel_z_l2)
        self.assertEqual(fresh.lin_vel_z_l2.weight,-2.)
        self.assertIs(fresh.joint_pos_penalty_l1.func,mdp.flat_rolling_posture_l1)
        self.assertEqual(fresh.joint_pos_penalty_l1.weight,FRESH_JOINT_POS_PENALTY_WEIGHT)
        self.assertEqual(fresh.joint_pos_penalty_l1.params['flat_moving_scale'],FRESH_FLAT_POSTURE_SCALE)
        self.assertEqual(fresh.joint_pos_penalty_l1.params['stand_still_scale'],FRESH_STAND_STILL_POSTURE_SCALE)
        self.assertEqual(fresh.joint_pos_penalty_l1.params['local_flat_x'],FRESH_LOCAL_FLAT_X)
        self.assertIs(fresh.local_flat_leg_lock_l2.func,mdp.local_flat_leg_lock_l2)
        self.assertEqual(fresh.local_flat_leg_lock_l2.weight,FRESH_LOCAL_FLAT_LEG_LOCK_L2_WEIGHT)
        self.assertEqual(fresh.local_flat_leg_lock_l2.params['turn_scale'],FRESH_LOCAL_FLAT_TURN_SCALE)
        self.assertIs(fresh.calf_backward_splay_l2.func,mdp.calf_backward_splay_l2)
        self.assertEqual(fresh.calf_backward_splay_l2.weight,FRESH_CALF_SPLAY_WEIGHT)
        self.assertEqual(fresh.calf_backward_splay_l2.params['min_calf_fwd_deg'],FRESH_MIN_CALF_FWD_DEG)
        self.assertEqual(fresh.calf_backward_splay_l2.params['max_calf_fwd_deg'],FRESH_MAX_CALF_FWD_DEG)
        self.assertEqual(fresh.calf_backward_splay_l2.params['upper_scale'],FRESH_CALF_OVEREXT_SCALE)
        self.assertIs(fresh.wheel_backward_retreat_l2.func,mdp.wheel_backward_retreat_l2)
        self.assertEqual(fresh.wheel_backward_retreat_l2.weight,FRESH_WHEEL_RETREAT_WEIGHT)
        self.assertIs(fresh.knee_above_chassis_l2.func,mdp.knee_above_chassis_l2)
        self.assertEqual(fresh.knee_above_chassis_l2.weight,FRESH_KNEE_ABOVE_CHASSIS_WEIGHT)
        self.assertIs(fresh.leg_joint_vel_l2.func,mdp.smooth_terrain_leg_vel_l2)
        self.assertEqual(fresh.leg_joint_vel_l2.weight,FRESH_LEG_JOINT_VEL_L2_WEIGHT)
        self.assertEqual(fresh.leg_joint_vel_l2.params['smooth_scale'],FRESH_SMOOTH_LEG_VEL_SCALE)
        self.assertEqual(fresh.leg_joint_vel_l2.params['flat_turn_smooth_scale'],FRESH_FLAT_TURN_LEG_VEL_SCALE)
        self.assertIs(fresh.smooth_wheel_airborne_penalty.func,mdp.smooth_wheel_airborne_penalty)
        self.assertEqual(fresh.smooth_wheel_airborne_penalty.weight,FRESH_SMOOTH_WHEEL_AIRBORNE_WEIGHT)
        self.assertEqual(fresh.smooth_wheel_airborne_penalty.params['flat_turn_scale'],FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_SCALE)
        self.assertEqual(fresh.smooth_wheel_airborne_penalty.params['slope_scale'],FRESH_SMOOTH_WHEEL_AIRBORNE_SLOPE_SCALE)
        self.assertIs(fresh.rough_double_flight_penalty.func,mdp.rough_double_flight_penalty)
        self.assertEqual(fresh.rough_double_flight_penalty.weight,FRESH_ROUGH_DOUBLE_FLIGHT_WEIGHT)
        self.assertIs(fresh.rough_trot_gait_reward.func,mdp.rough_trot_gait_reward)
        self.assertEqual(fresh.rough_trot_gait_reward.weight,FRESH_ROUGH_TROT_GAIT_WEIGHT)
        self.assertIs(fresh.rough_swing_clearance_reward.func,mdp.rough_swing_clearance_reward)
        self.assertEqual(fresh.rough_swing_clearance_reward.weight,FRESH_ROUGH_SWING_CLEARANCE_WEIGHT)
        self.assertIs(fresh.rough_leg_overhang_penalty.func,mdp.rough_leg_overhang_penalty)
        self.assertEqual(fresh.rough_leg_overhang_penalty.weight,FRESH_ROUGH_OVERHANG_PENALTY_WEIGHT)
        self.assertIs(fresh.rough_stride_rhythm_reward.func,mdp.rough_stride_rhythm_reward)
        self.assertEqual(fresh.rough_stride_rhythm_reward.weight,FRESH_ROUGH_STRIDE_RHYTHM_WEIGHT)
        self.assertIs(fresh.stair_wheel_lock_l2.func,mdp.stair_wheel_lock_l2)
        self.assertEqual(fresh.stair_wheel_lock_l2.weight,FRESH_STAIR_WHEEL_LOCK_WEIGHT)
        self.assertIs(fresh.stair_drop_edge_penalty.func,mdp.stair_drop_edge_penalty)
        self.assertEqual(fresh.stair_drop_edge_penalty.weight,FRESH_STAIR_DROP_EDGE_WEIGHT)
        self.assertIs(fresh.stair_edge_slip_penalty.func,mdp.stair_edge_slip_penalty)
        self.assertEqual(fresh.stair_edge_slip_penalty.weight,FRESH_STAIR_EDGE_SLIP_WEIGHT)
        self.assertIs(fresh.uneven_wheel_stumble_penalty.func,mdp.uneven_wheel_stumble_penalty)
        self.assertEqual(fresh.uneven_wheel_stumble_penalty.weight,FRESH_UNEVEN_STUMBLE_WEIGHT)
        self.assertEqual(fresh.uneven_wheel_stumble_penalty.params['ortho_grace_steps'],FRESH_UNEVEN_STUMBLE_ORTHO_GRACE_STEPS)
        self.assertIs(fresh.wheel_slip_and_overspin_l2.func,mdp.wheel_slip_and_overspin_l2)
        self.assertEqual(fresh.wheel_slip_and_overspin_l2.weight,FRESH_WHEEL_SLIP_WEIGHT)
        self.assertFalse(hasattr(old,'leg_joint_vel_l2'))
        for removed in (
            'flat_orientation_l2','smooth_leg_symmetry_l2','smooth_wheel_airborne',
            'obstacle_trot_cadence','obstacle_stride_clearance',
            'braking_pitch_roll_rate_l2','wheel_action_rate_l2',
            'knee_collapse_guard_l2','flat_wheel_airborne','knee_over_chassis',
            'calf_forward_elbow','wheel_hang_penalty','airborne_wheel_vel_l2',
            'wheel_slip_l2','wheel_riser_stumble','short_swing_drag',
        ):
            self.assertFalse(hasattr(fresh,removed),removed)
            self.assertFalse(hasattr(old,removed),removed)
        for name in (
            'feet_contact_without_cmd','joint_mirror','upward','stand_still','joint_pos_penalty',
            'flat_lateral_ang_vel_l2','joint_acc_wheel_l2',
        ):
            self.assertIsNone(getattr(fresh,name),name)
        from thunder_lab3.tasks.thunder.config import (
            FRESH_TRACK_LIN_VEL_XY_MEDIUM_LEVEL_GATED_TERRAINS,
            FRESH_TRACK_LIN_VEL_XY_MEDIUM_MAX_LEVEL,
            FRESH_TRACK_LIN_VEL_XY_MEDIUM_STD,
            FRESH_TRACK_LIN_VEL_XY_MEDIUM_TERRAINS,
        )
        self.assertEqual(fresh.track_lin_vel_xy_exp.params,{
            'command_name':'base_velocity','std':FRESH_TRACK_LIN_VEL_XY_STD,
            'smooth_std':FRESH_TRACK_LIN_VEL_XY_SMOOTH_STD,
            'smooth_terrains':('flat',),
            'medium_std':FRESH_TRACK_LIN_VEL_XY_MEDIUM_STD,
            'medium_terrains':FRESH_TRACK_LIN_VEL_XY_MEDIUM_TERRAINS,
            'medium_level_gated_terrains':FRESH_TRACK_LIN_VEL_XY_MEDIUM_LEVEL_GATED_TERRAINS,
            'medium_max_level':FRESH_TRACK_LIN_VEL_XY_MEDIUM_MAX_LEVEL,
            'max_cmd_speed':0.78,
            'max_cmd_speed_terrains':mdp.STAIRS_UP_TERRAINS+mdp.STAIRS_DOWN_TERRAINS})
        self.assertEqual(fresh.track_ang_vel_z_exp.params,{'command_name':'base_velocity','std':FRESH_TRACK_YAW_STD})
        self.assertEqual(fresh.action_rate_l2.params,{'max_penalty':20.})
        self.assertEqual(fresh.action_smoothness_l2.params,{'max_penalty':50.})
        self.assertEqual(old.touchdown_velocity_l2.weight,fresh.touchdown_velocity_l2.weight)
        # 44 non-zero initial terms (+ stair_drop_edge_penalty starting at 0.0 -> -1.0 via curriculum)
        self.assertEqual(len(weights(fresh)),44)
        self.assertIs(fresh.joint_torques_l2.func,mdp.terrain_aware_joint_torques_l2)
        self.assertEqual(fresh.joint_torques_l2.params['smooth_hip_scale'],FRESH_SMOOTH_HIP_TORQUE_SCALE)
        self.assertEqual(fresh.joint_torques_l2.params['stand_hip_scale'],FRESH_STAND_HIP_TORQUE_SCALE)
        self.assertIs(fresh.leg_torque_excess_l2.func,mdp.leg_torque_excess_l2)
        self.assertEqual(fresh.leg_torque_excess_l2.weight,FRESH_LEG_TORQUE_EXCESS_WEIGHT)
        self.assertEqual(fresh.leg_torque_excess_l2.params['threshold_nm'],FRESH_LEG_TORQUE_EXCESS_THRESHOLD_NM)
        self.assertEqual(fresh.leg_torque_excess_l2.params['scale_nm'],FRESH_LEG_TORQUE_EXCESS_SCALE_NM)
        self.assertIs(fresh.wheel_torques_l2.func,mdp.terrain_aware_wheel_torques_l2)
        self.assertEqual(fresh.wheel_torques_l2.params['opposing_brake_scale'],FRESH_WHEEL_OPPOSING_BRAKE_SCALE)
        self.assertEqual(fresh.wheel_torques_l2.params['opposing_brake_power_scale'],FRESH_WHEEL_OPPOSING_BRAKE_POWER_SCALE)
        self.assertEqual(fresh.wheel_torques_l2.params['stand_wheel_scale'],FRESH_WHEEL_STAND_TORQUE_SCALE)
        self.assertEqual(fresh.hip_pos_penalty_l1.params['smooth_deadband_rad'],FRESH_HIP_SMOOTH_DEADBAND_RAD)
        self.assertEqual(fresh.hip_splay_l2.params['smooth_deadband_rad'],FRESH_HIP_SMOOTH_DEADBAND_RAD)
        self.assertEqual(fresh.stair_wheel_lock_l2.params['hill_hold_scale'],FRESH_STAIR_WHEEL_LOCK_HILL_HOLD_SCALE)
        self.assertEqual(fresh.stair_wheel_lock_l2.params['hill_hold_l1_scale'],FRESH_STAIR_WHEEL_LOCK_HILL_HOLD_L1_SCALE)
        self.assertEqual(fresh.stair_wheel_lock_l2.params['hill_hold_terrains'],mdp.HILL_HOLD_TERRAINS+('flat',))
        self.assertEqual(fresh.stair_straight_course_l2.params['wz_l2_scale'],1.8)
        self.assertEqual(fresh.stair_straight_course_l2.params['vy_l2_scale'],1.0)
        self.assertEqual(fresh.stair_straight_course_l2.params['firm_terrains'],STAIR_STRAIGHT_FIRM_TERRAINS)
        self.assertEqual(fresh.stair_straight_course_l2.params['firm_wz_l2_scale'],STAIR_STRAIGHT_FIRM_WZ_L2_SCALE)
        self.assertEqual(fresh.stair_straight_course_l2.params['firm_vy_l2_scale'],STAIR_STRAIGHT_FIRM_VY_L2_SCALE)
        self.assertEqual(fresh.stair_straight_course_l2.params['lat_deadband_m'],0.03)
        self.assertEqual(fresh.stair_straight_course_l2.params['lat_l2_scale'],0.0)
        self.assertEqual(fresh.stair_straight_course_l2.params['lat_l1_scale'],0.0)
        self.assertEqual(fresh.hip_pos_penalty_l1.params['outward_l2_scale'],20.0)
        self.assertEqual(fresh.hip_pos_penalty_l1.params['over_inward_l2_scale'],17.0)
        self.assertEqual(fresh.hip_pos_penalty_l1.params['wall_lateral_floor'],0.05)
        self.assertEqual(fresh.hip_splay_l2.params['lateral_std'],0.22)
        self.assertEqual(fresh.stair_wheel_lock_l2.params['reverse_yaw_scale'],0.8)
        self.assertEqual(fresh.stair_straight_course_l2.params['yaw_l2_scale'],16.0)
        self.assertEqual(fresh.stair_straight_course_l2.params['yaw_l1_scale'],1.5)
        self.assertEqual(fresh.rough_swing_clearance_reward.params['flat_turn_cmd_threshold'],0.15)
        self.assertEqual(fresh.rough_swing_clearance_reward.params['flat_turn_target_clearance_m'],0.075)
        self.assertEqual(fresh.rough_swing_clearance_reward.params['flat_turn_scale'],1.5)
        self.assertEqual(fresh.wheel_slip_and_overspin_l2.params['gnd_lat_deadband'],0.12)
        self.assertEqual(fresh.wheel_slip_and_overspin_l2.params['gnd_lat_maneuver_deadband'],0.22)
        self.assertEqual(fresh.wheel_slip_and_overspin_l2.params['gnd_lat_scale'],1.5)
        self.assertEqual(
            fresh.wheel_slip_and_overspin_l2.params['gnd_lat_smooth_terrains'],
            mdp.SMOOTH_ROLLING_TERRAINS+mdp.CROSSFALL_TERRAINS,
        )
        self.assertEqual(fresh.uneven_wheel_stumble_penalty.params['reverse_scrub_scale'],2.0)
        self.assertIs(fresh.stairs_down_soft_descent.func,mdp.stairs_down_soft_descent)
        self.assertIs(fresh.stair_straight_course_l2.func,mdp.StairStraightCourse)
        self.assertIn('crossfall',fresh.stair_straight_course_l2.params['terrains'])
        self.assertIn('deep_trench',fresh.stair_straight_course_l2.params['terrains'])
        self.assertIn('split_curb_rubble',fresh.stair_straight_course_l2.params['terrains'])
        self.assertIn('offset_pavers',fresh.stair_straight_course_l2.params['terrains'])
        self.assertIn('random_rough',fresh.stair_straight_course_l2.params['terrains'])
        self.assertIn('wave',fresh.stair_straight_course_l2.params['terrains'])
        self.assertIn('flat',fresh.stair_straight_course_l2.params['terrains'])

    def test_velocity_stall_penalty_semantics_and_mirror_invariance(self):
        # Envs: 0=stalled fwd, 1=moving >=50% fwd, 2=standing, 3=spot turn,
        # 4=stalled during grace (<20), 5=diagonal left, 6=exact L/R mirror of 5, 7=pushed backward (clamped 1.5)
        cmds=torch.tensor([
            [0.8, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.8, 0.0, 0.0],
            [0.6, 0.4, 0.2],
            [0.6,-0.4,-0.2],
            [0.8, 0.0, 0.0],
        ])
        vels=torch.tensor([
            [ 0.0, 0.0, 0.0],
            [ 0.45,0.0, 0.0],
            [ 0.0, 0.0, 0.0],
            [ 0.0, 0.0, 0.0],
            [ 0.0, 0.0, 0.0],
            [ 0.1, 0.1, 0.0],
            [ 0.1,-0.1, 0.0],
            [-0.5, 0.0, 0.0],
        ])
        ep_len=torch.tensor([50, 50, 50, 50, 10, 50, 50, 50])
        env=NS(scene={'robot':NS(data=NS(root_lin_vel_b=NS(torch=vels)))},
               command_manager=NS(get_command=lambda _:cmds),
               episode_length_buf=ep_len)
        vals=mdp.velocity_stall_penalty(env,min_cmd_speed=0.20,target_ratio=0.50,max_deficit=1.5,grace_steps=20)
        torch.testing.assert_close(vals[:5],torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]),atol=1e-6,rtol=0.)
        torch.testing.assert_close(vals[5],vals[6],atol=1e-6,rtol=0.)
        self.assertGreater(float(vals[5]),0.0)
        torch.testing.assert_close(vals[7],torch.tensor(1.5),atol=1e-6,rtol=0.)
        # Confirm net step reward when stalled or U-turning at (0.8, 0, 0) is strictly negative.
        stalled_net=FRESH_TRACK_LIN_VEL_XY_WEIGHT*math.exp(-(0.8**2)/0.25)+FRESH_TRACK_ANG_VEL_Z_WEIGHT+FRESH_VELOCITY_STALL_WEIGHT*float(vals[0])
        self.assertLess(stalled_net,0.0)

    def test_intended_heading_anti_uturn_payoff_ordering_and_mirror_invariance(self):
        # Envs: 0=honest climb (v=+0.5, yaw_err=0), 1=passive stall (v=0, yaw_err=0),
        # 2=90-deg dodge (v_body=+0.8, yaw_err=+90deg), 3=180-deg U-turn (v_body=+0.8, yaw_err=180deg),
        # 4=left-drift mirror pair, 5=right-drift mirror pair
        cmds=torch.tensor([
            [0.8, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.6, 0.2, 0.0],
            [0.6,-0.2, 0.0],
        ])
        vels=torch.tensor([
            [0.5, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.6, 0.1, 0.0],
            [0.6,-0.1, 0.0],
        ])
        ang_vels=torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.4],
            [0.0, 0.0,-0.4],
        ])
        yaw_errs=torch.tensor([0.0, 0.0, math.pi/2, math.pi, 0.35, -0.35])
        cmd_term=NS(heading_error=lambda: yaw_errs)
        env=NS(
            scene={'robot':NS(data=NS(root_lin_vel_b=NS(torch=vels),root_ang_vel_b=NS(torch=ang_vels)))},
            command_manager=NS(get_command=lambda _:cmds,get_term=lambda _:cmd_term),
            episode_length_buf=torch.full((6,),50),
        )
        trk_xy=mdp.intended_track_lin_vel_xy_exp(env,std=0.5)
        stl=mdp.velocity_stall_penalty(env,min_cmd_speed=0.20,target_ratio=0.50,max_deficit=1.5,grace_steps=20)
        wz_l2=mdp.ang_vel_z_err_l2(env,max_penalty=FRESH_ANG_VEL_Z_ERR_L2_MAX)
        # Exact L/R mirror invariance on envs 4 & 5
        torch.testing.assert_close(trk_xy[4],trk_xy[5],atol=1e-6,rtol=0.)
        torch.testing.assert_close(stl[4],stl[5],atol=1e-6,rtol=0.)
        torch.testing.assert_close(wz_l2[4],wz_l2[5],atol=1e-6,rtol=0.)
        # Turning 90/180 deg crushes track_xy to ~0 and triggers full stall/U-turn deficit
        self.assertLess(float(trk_xy[2]),0.02)
        self.assertLess(float(trk_xy[3]),0.001)
        torch.testing.assert_close(stl[0],torch.tensor(0.0),atol=1e-6,rtol=0.)
        torch.testing.assert_close(stl[2],torch.tensor(1.0),atol=1e-6,rtol=0.)
        torch.testing.assert_close(stl[3],torch.tensor(1.5),atol=1e-6,rtol=0.)
        # Net reward ordering: honest climb >> passive stall > 90-deg dodge > 180-deg U-turn (all cheats strictly negative!)
        net=(
            FRESH_TRACK_LIN_VEL_XY_WEIGHT*trk_xy
            + FRESH_VELOCITY_STALL_WEIGHT*stl
            + FRESH_ANG_VEL_Z_ERR_L2_WEIGHT*wz_l2
            + FRESH_TRACK_ANG_VEL_Z_WEIGHT*torch.exp(-wz_l2/(FRESH_TRACK_YAW_STD**2))
        )
        self.assertGreater(float(net[0]),3.0)
        self.assertLess(float(net[1]),0.0)
        self.assertLess(float(net[2]),-1.5)
        self.assertLess(float(net[3]),-1.4)
        self.assertGreater(float(net[0]),float(net[1]))
        self.assertGreater(float(net[1]),float(net[3]))

    def test_height_reference_l1_slope_and_climb_tile_exit(self):
        opts_l2=HeightOptions(target_height=0.430,tolerance=0.015,max_reference_speed=2.0,max_reference_lag=0.15,l1_scale=0.0)
        opts_l1=HeightOptions(target_height=0.430,tolerance=0.015,max_reference_speed=2.0,max_reference_lag=0.15,l1_scale=FRESH_HEIGHT_L1_SCALE)
        ref_l2=mdp.HeightReference(2,'cpu',torch.float32,0.02,opts_l2)
        ref_l1=mdp.HeightReference(2,'cpu',torch.float32,0.02,opts_l1)
        base_z=torch.tensor([0.435, 0.474])
        hits=torch.zeros(2,4)
        c_l2=ref_l2.step(base_z,hits)
        c_l1=ref_l1.step(base_z,hits)
        self.assertEqual(float(c_l1[0]),0.0)
        self.assertGreater(float(c_l1[1]),4.0*float(c_l2[1]))
        # climb_tile_exit fires only for assigned climbing terrains beyond half_size + margin
        class _Scene(dict):
            pass
        scene=_Scene(robot=NS(data=NS(root_pos_w=NS(torch=torch.tensor([[4.3,0.,0.],[4.3,0.,0.],[3.9,0.,0.],[0.,-4.3,0.]])))))
        scene.terrain=NS(cfg=NS(terrain_generator=NS(size=(8.0,8.0))))
        scene.env_origins=torch.zeros(4,3)
        env=NS(num_envs=4,scene=scene)
        masks={
            'flat':torch.tensor([True,False,False,False]),
            'pyramid_stairs_inv':torch.tensor([False,True,True,False]),
            'hf_pyramid_slope_inv':torch.tensor([False,False,False,True]),
        }
        with patch.object(mdp,'get_assigned_terrain_masks',return_value=masks):
            self.assertEqual(mdp.climb_tile_exit(env,margin=0.2).tolist(),[False,True,False,True])

    def test_v043_posture_cadence_and_wheel_discipline_rewards(self):
        # 1. knee_over_chassis_penalty: 0 below -0.02 m, L1+L2 above, clamped, upright-gated, L/R mirror invariant
        q_id = mdp.quat_from_euler_xyz(torch.zeros(5), torch.zeros(5), torch.zeros(5))
        root_pos = torch.tensor([[0.0, 0.0, 0.43]]).repeat(5, 1)
        body_pos = torch.zeros(5, 4, 3)
        body_pos[:, :, 2] = 0.43 - 0.136  # nominal POSE (-0.136 m) -> 0
        body_pos[1, 0, 2] = 0.43 + 0.08   # FR knee +0.08 m -> excess = 0.10 m
        body_pos[2, 1, 2] = 0.43 + 0.08   # FL mirror of env 1
        body_pos[3, :, 2] = 0.43 + 0.30   # extreme all-4 overfold -> clamped at 0.25
        body_pos[4, 0, 2] = 0.43 + 0.12   # inverted robot -> upright_scale == 0
        grav = torch.tensor([[0.,0.,-1.],[0.,0.,-1.],[0.,0.,-1.],[0.,0.,-1.],[0.,0.,0.5]])
        class _Scene(dict):
            pass
        scene_k = _Scene(robot=NS(data=NS(
            body_pos_w=NS(torch=body_pos),
            root_pos_w=NS(torch=root_pos),
            root_quat_w=NS(torch=q_id),
            projected_gravity_b=NS(torch=grav),
        )))
        env_k = NS(scene=scene_k, num_envs=5, device='cpu')
        kvals = mdp.knee_over_chassis_penalty(
            env_k, NS(name='robot', body_ids=[0, 1, 2, 3]),
            max_knee_z_b=-0.02, l1_scale=0.20, max_penalty=0.25,
        )
        torch.testing.assert_close(kvals[0], torch.tensor(0.0), atol=1e-6, rtol=0.)
        torch.testing.assert_close(kvals[1], torch.tensor(0.10**2 + 0.20 * 0.10), atol=1e-5, rtol=0.)
        torch.testing.assert_close(kvals[1], kvals[2], atol=1e-6, rtol=0.)
        torch.testing.assert_close(kvals[3], torch.tensor(0.25), atol=1e-6, rtol=0.)
        torch.testing.assert_close(kvals[4], torch.tensor(0.0), atol=1e-6, rtol=0.)

        # 2. airborne_wheel_vel_l2: 0 when grounded or within deadband of vx +- y_w*wz; L/R mirror invariant
        # wheel joint order: [FR(+1), FL(-1), RR(+1), RL(-1)], R=0.10 m, y_w=0.24 m
        # env 0: all grounded + 30 rad/s spin -> 0
        # env 1: airborne matching (vx=0.6, wz=+1.0) -> vref=[0.84, 0.36, 0.84, 0.36] -> 0
        # env 2: airborne FR spinning +3.0 m/s (+30 rad/s) on (vx=0.6, wz=+1.0) -> err = |3.0 - 0.84| - 0.25 = 1.91
        # env 3: exact L/R mirror of env 2 (FL spinning +3.0 m/s -> -30 rad/s on vx=0.6, wz=-1.0)
        wvel = torch.tensor([
            [ 30.0, -30.0,  30.0, -30.0],
            [  8.4,  -3.6,   8.4,  -3.6],
            [ 30.0,  -3.6,   8.4,  -3.6],
            [  3.6, -30.0,   3.6,  -8.4],
        ])
        wforces = torch.zeros(4, 4, 3)
        wforces[0, :, 2] = 100.0  # env 0 grounded; envs 1..3 all airborne
        wcmds = torch.tensor([
            [0.6, 0.0,  1.0],
            [0.6, 0.0,  1.0],
            [0.6, 0.0,  1.0],
            [0.6, 0.0, -1.0],
        ])
        wrobot = NS(
            joint_names=['fr_foot_joint', 'fl_foot_joint', 'rr_foot_joint', 'rl_foot_joint'],
            data=NS(joint_vel=NS(torch=wvel), projected_gravity_b=NS(torch=grav[:4])),
        )
        scene_w = _Scene(robot=wrobot)
        scene_w.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w=NS(torch=wforces)))}
        env_w = NS(scene=scene_w, num_envs=4, device='cpu', command_manager=NS(get_command=lambda _: wcmds))
        avals = mdp.airborne_wheel_vel_l2(
            env_w, NS(name='robot', joint_ids=[0, 1, 2, 3]), NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
            wheel_radius=0.10, track_half_width=0.24, deadband=0.25, force_threshold=10.0, max_penalty=16.0,
        )
        torch.testing.assert_close(avals[0], torch.tensor(0.0), atol=1e-6, rtol=0.)
        torch.testing.assert_close(avals[1], torch.tensor(0.0), atol=1e-6, rtol=0.)
        torch.testing.assert_close(avals[2], torch.tensor((3.0 - 0.84 - 0.25) ** 2), atol=1e-5, rtol=0.)
        torch.testing.assert_close(avals[2], avals[3], atol=1e-6, rtol=0.)

        # 3. short_swing_drag_penalty: 0 for continuous rolling, >=0.10 s steps, and grace steps; penalizes 20-80 ms scuffs
        fc = torch.tensor([
            [False, False, False, False],  # rolling -> 0
            [True,  False, False, False],  # clean 120 ms step -> 0
            [True,  False, False, False],  # 20 ms FR scuff -> 0.8
            [False, True,  False, False],  # 20 ms FL mirror scuff -> 0.8
            [True,  False, False, False],  # 20 ms during grace (ep_len=5 < 10) -> 0
        ])
        lat = torch.tensor([
            [0.00, 0.00, 0.00, 0.00],
            [0.12, 0.00, 0.00, 0.00],
            [0.02, 0.00, 0.00, 0.00],
            [0.00, 0.02, 0.00, 0.00],
            [0.02, 0.00, 0.00, 0.00],
        ])
        grav_s = grav[:5].clone()
        grav_s[4, 2] = -1.0
        scene_s = _Scene(robot=NS(data=NS(projected_gravity_b=NS(torch=grav_s))))
        scene_s.sensors = {'contact_forces': NS(
            data=NS(last_air_time=NS(torch=lat)),
            compute_first_contact=lambda dt: fc,
        )}
        env_s = NS(scene=scene_s, num_envs=5, device='cpu', step_dt=0.02,
                   episode_length_buf=torch.tensor([50, 50, 50, 50, 5]))
        svals = mdp.short_swing_drag_penalty(
            env_s, NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
            min_air_time=0.10, grace_steps=10,
        )
        torch.testing.assert_close(svals, torch.tensor([0.0, 0.0, 0.8, 0.8, 0.0]), atol=1e-6, rtol=0.)

        # 4. wheel_slip_l2 lateral hub scrub extension (backward-compatible default lat_scale=0.0)
        bvel = torch.zeros(3, 4, 3)
        bvel[0, :, 1] = 0.10   # gentle curve below 0.15 m/s deadband -> 0
        bvel[1, :, 1] = 0.45   # sideways drag 0.45 m/s (+Y) -> 4 * 1.5 * 0.30^2 = 0.54
        bvel[2, :, 1] = -0.45  # mirror (-Y) -> 0.54
        sl_robot = NS(data=NS(
            joint_vel=NS(torch=torch.zeros(3, 4)),
            body_lin_vel_w=NS(torch=bvel),
            root_quat_w=NS(torch=q_id[:3]),
        ))
        scene_sl = _Scene(robot=sl_robot)
        scene_sl.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w=NS(torch=torch.full((3, 4, 3), 100.0))))}
        env_sl = NS(scene=scene_sl, num_envs=3, device='cpu')
        sl_cfg = NS(name='robot', joint_ids=[0, 1, 2, 3], body_ids=[0, 1, 2, 3])
        sl_scfg = NS(name='contact_forces', body_ids=[0, 1, 2, 3])
        torch.testing.assert_close(mdp.wheel_slip_l2(env_sl, sl_cfg, sl_scfg), torch.zeros(3), atol=1e-6, rtol=0.)
        sl_lat = mdp.wheel_slip_l2(env_sl, sl_cfg, sl_scfg, lat_deadband=0.15, lat_scale=1.5, max_penalty=16.0)
        torch.testing.assert_close(sl_lat, torch.tensor([0.0, 4 * 1.5 * (0.30 ** 2), 4 * 1.5 * (0.30 ** 2)]), atol=1e-5, rtol=0.)

        # 5. calf_forward_elbow_guard: 0 for forward-pointing calves (c_ang >= 0), penalizes backward inversion, L/R mirror invariant
        # body layout: 0..3 = calf knees, 4..7 = wheel feet
        cpos = torch.zeros(5, 8, 3)
        # env 0: all 4 calves point forward-down (+0.17, 0, -0.17) -> dir_x = +0.707 -> 0
        cpos[0, 4:8, 0] = 0.17; cpos[0, 4:8, 2] = -0.17
        # env 1: FR calf points backward (-0.12, 0, -0.16) -> norm=0.20, dir_x=-0.60 -> deficit=0.60
        cpos[1, 4:8, 0] = 0.17; cpos[1, 4:8, 2] = -0.17
        cpos[1, 4, 0] = -0.12; cpos[1, 4, 2] = -0.16
        # env 2: exact L/R mirror (FL calf points backward)
        cpos[2, 4:8, 0] = 0.17; cpos[2, 4:8, 2] = -0.17
        cpos[2, 5, 0] = -0.12; cpos[2, 5, 2] = -0.16
        # env 3: all 4 backward (-1.0) -> clamped at 1.5
        cpos[3, 4:8, 0] = -0.20
        # env 4: inverted robot -> upright_scale == 0
        cpos[4, 4:8, 0] = -0.20
        env_cf = NS(scene=_Scene(robot=NS(data=NS(
            body_pos_w=NS(torch=cpos), root_quat_w=NS(torch=q_id), projected_gravity_b=NS(torch=grav),
        ))), num_envs=5, device='cpu')
        cf_vals = mdp.calf_forward_elbow_guard(
            env_cf, NS(name='robot', body_ids=[0, 1, 2, 3]), NS(name='robot', body_ids=[4, 5, 6, 7]),
            min_forward_x=0.0, l1_scale=0.25, max_penalty=1.5,
        )
        torch.testing.assert_close(cf_vals[0], torch.tensor(0.0), atol=1e-6, rtol=0.)
        torch.testing.assert_close(cf_vals[1], torch.tensor(0.60**2 + 0.25 * 0.60), atol=1e-5, rtol=0.)
        torch.testing.assert_close(cf_vals[1], cf_vals[2], atol=1e-6, rtol=0.)
        torch.testing.assert_close(cf_vals[3], torch.tensor(1.5), atol=1e-6, rtol=0.)
        torch.testing.assert_close(cf_vals[4], torch.tensor(0.0), atol=1e-6, rtol=0.)

        # 6. excess_air_time_penalty: 0 for rolling & <=0.30 s steps; penalizes >0.30 s dangling legs; L/R mirror invariant
        cur_air = torch.tensor([
            [0.0, 0.0, 0.0, 0.0],
            [0.25, 0.0, 0.0, 0.25],
            [0.90, 0.0, 0.0, 0.0],
            [0.0, 0.90, 0.0, 0.0],
            [1.50, 1.50, 1.50, 1.50],
        ])
        scene_h = _Scene(robot=NS(data=NS(projected_gravity_b=NS(torch=torch.tensor([[0.,0.,-1.]]).repeat(5, 1)))))
        scene_h.sensors = {'contact_forces': NS(data=NS(current_air_time=NS(torch=cur_air)))}
        h_vals = mdp.excess_air_time_penalty(
            NS(scene=scene_h, num_envs=5, device='cpu'),
            NS(name='contact_forces', body_ids=[0, 1, 2, 3]), max_air_time=0.30, max_penalty=2.0,
        )
        torch.testing.assert_close(h_vals, torch.tensor([0.0, 0.0, 0.60, 0.60, 2.0]), atol=1e-6, rtol=0.)

        # 7. smooth_terrain_wheel_airborne local flatness catches flat landings inside stairs_up tiles
        ray_starts = torch.tensor([[[x, y, 0.0] for x in (-0.4, 0.0, 0.4) for y in (-0.2, 0.2)]])
        hits = torch.zeros(3, 6, 3)
        hits[0, :, 2] = 0.0  # env 0: stairs_up tile but locally flat landing (z_span=0 < 0.04) -> active!
        hits[1, 3:, 2] = 0.20  # env 1: stairs_up tile on actual 20 cm step (z_span=0.20 >= 0.04) -> 0!
        hits[2, :, 2] = 0.0  # env 2: stairs_up flat landing, pure lateral vy=0.5 -> gated down by lat_gate!
        lf_forces = torch.zeros(3, 4, 3)
        lf_forces[:, :, 2] = 100.0
        lf_forces[:, 0, :] = 0.0  # FR wheel airborne in all 3 envs
        lf_cmds = torch.tensor([[0.8, 0.0, 0.8], [0.8, 0.0, 0.0], [0.0, 0.5, 0.0]])
        lf_scene = _Scene()
        lf_scene.terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'pyramid_stairs_inv': None})),
                              terrain_types=torch.zeros(3, dtype=torch.long))
        lf_scene.sensors = {
            'contact_forces': NS(data=NS(net_normal_forces_w=NS(torch=lf_forces))),
            'height_scanner': NS(ray_starts=NS(torch=ray_starts), data=NS(ray_hits_w=NS(torch=hits))),
        }
        lf_env = NS(scene=lf_scene, num_envs=3, device='cpu', command_manager=NS(get_command=lambda _: lf_cmds))
        with patch.object(mdp, 'get_terrain_masks', return_value={'pyramid_stairs_inv': torch.ones(3, dtype=torch.bool)}):
            lf_vals = mdp.smooth_terrain_wheel_airborne(
                lf_env, NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                force_threshold=10.0, smooth_terrains=mdp.SMOOTH_ROLLING_TERRAINS,
                slope_scale=0.35, stairs_down_scale=0.25,
                lateral_std=0.25, yaw_weight=0.0,
                height_sensor_name='height_scanner', flat_z_span_threshold=0.04,
            )
        torch.testing.assert_close(lf_vals[0], torch.tensor(1.0), atol=1e-6, rtol=0.)
        torch.testing.assert_close(lf_vals[1], torch.tensor(0.0), atol=1e-6, rtol=0.)
        torch.testing.assert_close(lf_vals[2], torch.tensor(math.exp(-4.0)), atol=1e-5, rtol=0.)

    def test_fresh_stair_tracking_signal_and_normal_slope_upright_gate(self):
        data=NS(root_lin_vel_b=NS(torch=torch.zeros(2,3)),
            projected_gravity_b=NS(torch=torch.tensor([[0.,0.,-1.],[math.sin(math.radians(40)),0.,-math.cos(math.radians(40))]])))
        env=NS(scene={'robot':NS(data=data)},command_manager=NS(get_command=lambda _:torch.tensor([[.5,0.,0.],[.5,0.,0.]])))
        with patch.object(mdp,'moving_stairs',return_value=torch.ones(2,dtype=torch.bool)):
            legacy=mdp.track_xy(env);fresh=mdp.track_xy(env,stair_std=.5)
        torch.testing.assert_close(legacy,torch.full((2,),math.exp(-4)))
        torch.testing.assert_close(fresh,torch.full((2,),math.exp(-1)))
        self.assertFalse(bool(mdp.body_inverted(env).any()))
        data.projected_gravity_b.torch[1,2]=.1
        self.assertEqual(mdp.body_inverted(env).tolist(),[False,True])

    def test_hip_deviation_l1_and_excess_tilt_l2_semantics_and_mirror_invariance(self):
        default=torch.tensor([[-.12,.12,.12,-.12]]).repeat(3,1)
        pos=default+torch.tensor([[-.20,.20,.20,-.20],[-.20,.20,.20,-.20],[-.20,.20,.20,-.20]])
        cmds=torch.tensor([[.65,0.,0.],[0.,0.,0.],[.5,.3,0.]])
        env=NS(scene={'robot':NS(data=NS(joint_pos=NS(torch=pos),default_joint_pos=NS(torch=default)))},
               command_manager=NS(get_command=lambda _:cmds))
        cfg=NS(name='robot',joint_ids=[0,1,2,3])
        # Straight forward & standing both receive 4x anti-splay on any terrain; lateral relaxes to 1x.
        vals=mdp.hip_deviation_l1(env,cfg,straight_scale=4.)
        torch.testing.assert_close(vals,torch.tensor([3.2,3.2,.8]))

        # Vertical 0.0 rad target + 1.5x inward anti-pinch + smooth Gaussian relaxation & L/R mirror invariance.
        pos_vert=torch.tensor([
            [-.20,.20,.20,-.20],  # inward adduction on all 4 legs -> 1.5x
            [.20,-.20,-.20,.20],  # outward abduction on all 4 legs -> 1.0x
            [-.20,.0,.0,-.20],    # asymmetric FR+RL inward
            [.0,.20,.20,.0],      # exact L/R mirror of row 2
            [-.20,.20,.20,-.20],  # inward with vy=0.35 (Gaussian exp(-1))
            [-.20,.20,.20,-.20],  # inward with wz=0.70 (0.5*wz == 0.35 -> identical Gaussian)
        ])
        cmds_vert=torch.tensor([
            [2.0,0.,0.],[2.0,0.,0.],[2.0,0.,0.],[2.0,0.,0.],[1.0,.35,0.],[1.0,0.,.70]
        ])
        robot_v=NS(joint_names=['fr_hip_joint','fl_hip_joint','rr_hip_joint','rl_hip_joint'],
                   data=NS(joint_pos=NS(torch=pos_vert),default_joint_pos=NS(torch=default[:1].repeat(6,1))))
        env_v=NS(scene={'robot':robot_v},command_manager=NS(get_command=lambda _:cmds_vert))
        vals_v=mdp.hip_deviation_l1(env_v,cfg,straight_scale=2.5,target_pos=0.,lateral_std=.35,inward_scale=1.5)
        expected_lat_scale=1.0+1.5*math.exp(-1.0)
        torch.testing.assert_close(vals_v,torch.tensor([
            2.5*(4*.20*1.5),2.5*(4*.20),2.5*(2*.20*1.5),2.5*(2*.20*1.5),
            expected_lat_scale*(4*.20*1.5),expected_lat_scale*(4*.20*1.5),
        ]))

        # Slight 0.08 rad inward tuck + L2 + outward/over-inward barriers (exact minimum at 0.08, mirror-invariant)
        q_tuck=torch.tensor([
            [-0.08, 0.08, 0.08,-0.08],  # exact 0.08 rad tuck -> 0
            [ 0.12,-0.12,-0.12, 0.12],  # 0.12 rad outward splay on all 4 hips
            [-0.12, 0.08, 0.24,-0.02],  # asymmetric + over-inward rr
            [-0.08, 0.12, 0.02,-0.24],  # sagittal mirror of env 2
            [-0.24, 0.24, 0.24,-0.24],  # over-inward (+0.24 rad) hitting barrier above 0.14
        ])
        env_tuck=NS(scene={'robot':NS(joint_names=['fr_hip_joint','fl_hip_joint','rr_hip_joint','rl_hip_joint'],
            data=NS(joint_pos=NS(torch=q_tuck),default_joint_pos=NS(torch=torch.zeros_like(q_tuck))))},
            command_manager=NS(get_command=lambda _:torch.zeros(5,3)))
        vals_tuck=mdp.hip_deviation_l1(
            env_tuck,cfg,straight_scale=2.5,lateral_std=.35,
            tuck_target_rad=0.08,l2_scale=2.0,outward_l1_scale=1.5,outward_l2_scale=6.0,
            over_inward_rad=0.14,over_inward_l2_scale=4.0)
        torch.testing.assert_close(vals_tuck[0],torch.tensor(0.0))
        torch.testing.assert_close(vals_tuck[1],torch.tensor(2.5*4*(0.20+2.0*0.04+0.5*0.12+6.0*0.0144)),atol=1e-5,rtol=0.)
        torch.testing.assert_close(vals_tuck[2],vals_tuck[3])
        torch.testing.assert_close(vals_tuck[4],torch.tensor(2.5*4*(0.16+2.0*0.0256+4.0*0.01)),atol=1e-5,rtol=0.)
        self.assertGreater(float(vals_tuck[1]),float(vals_tuck[4]))

        # Excess tilt: 0 inside 38 deg pitch / 8 deg roll deadband, quadratic above, L/R mirror invariant.
        def grav(p_deg,r_deg):
            sx,sy=math.sin(math.radians(p_deg)),math.sin(math.radians(r_deg))
            return [-sx,sy,-math.sqrt(max(1.-sx*sx-sy*sy,1e-9))]
        g=torch.tensor([grav(0,0),grav(38,8),grav(50,0),grav(0,15),grav(0,-15)])
        env_t=NS(scene={'robot':NS(data=NS(projected_gravity_b=NS(torch=g)))})
        tilt=mdp.excess_tilt_l2(env_t,max_pitch_deg=38.,max_roll_deg=8.)
        self.assertAlmostEqual(float(tilt[0]),0.,places=7)
        self.assertAlmostEqual(float(tilt[1]),0.,places=6)
        self.assertAlmostEqual(float(tilt[2]),math.radians(12.)**2,places=5)
        self.assertAlmostEqual(float(tilt[3]),math.radians(7.)**2,places=5)
        self.assertAlmostEqual(float(tilt[3]),float(tilt[4]),places=7)

    def test_terrain_aware_undesired_contacts_tightens_flat_and_slopes(self):
        n=5
        history=torch.zeros(n,4,2,3)
        history[:,:,0,2]=20.   # 20 N light knee/thigh scrape
        history[4,:,1,2]=60.   # 60 N hard hit on stairs_up
        sensor=NS(data=NS(net_normal_forces_w_history=NS(torch=history)))
        masks={
            'flat':torch.tensor([True,False,False,False,False]),
            'hf_pyramid_slope':torch.tensor([False,True,False,False,False]),
            'hf_pyramid_slope_inv':torch.tensor([False,False,True,False,False]),
            'pyramid_stairs':torch.tensor([False,False,False,True,False]),
            'pyramid_stairs_inv':torch.tensor([False,False,False,False,True]),
        }
        terrain=NS(cfg=NS(terrain_type='generator',terrain_generator=NS(sub_terrains={'flat':None})),
                   terrain_types=torch.arange(n))
        class Scene(dict):
            sensors={'contact_forces':sensor}
        scene=Scene();scene.terrain=terrain
        env=NS(scene=scene,num_envs=n,device='cpu')
        scfg=NS(name='contact_forces',body_ids=[0,1])
        with patch.object(mdp,'get_terrain_masks',return_value=masks):
            vals=mdp.terrain_aware_undesired_contacts(env,50.,scfg,smooth_threshold=10.,smooth_scale=2.)
            torch.testing.assert_close(vals,torch.tensor([2.,2.,2.,0.,1.]))
            history[4,:,1,2]=1025.  # 1025 N violent stair calf smash vs 25 N threshold -> 1 + min(4, 1000/250) = 5.0
            vals_imp=mdp.terrain_aware_undesired_contacts(
                env,25.,scfg,smooth_threshold=10.,smooth_scale=2.,force_scale=250.,max_force_penalty=4.,max_total_penalty=12.
            )
            self.assertAlmostEqual(float(vals_imp[4]),5.0,places=5)
            history[0,:,:,2]=5000.  # fallen-robot saturation must clamp strictly to max_total_penalty
            vals_cap=mdp.terrain_aware_undesired_contacts(
                env,25.,scfg,smooth_threshold=10.,smooth_scale=2.,force_scale=250.,max_force_penalty=4.,max_total_penalty=12.
            )
            self.assertAlmostEqual(float(vals_cap[0]),12.0,places=5)

    def test_flat_rolling_posture_and_smooth_leg_vel_terrain_gating_and_clamp(self):
        n=5
        default=torch.zeros(n,3)
        pos=torch.full((n,3),0.2)
        vel=torch.tensor([[1.,0.,0.],[1.,0.,0.],[1.,0.,0.],[1.,0.,0.],[30.,0.,0.]])
        cmds=torch.tensor([[0.,0.,0.],[0.65,0.,0.],[0.65,0.,0.],[0.65,0.,0.],[0.65,0.,0.]])
        grav=torch.tensor([[0.1,-0.05,-0.99],[0.1,0.05,-0.99],[0.64,0.,-0.76],[0.4,0.,-0.91],[0.64,0.,-0.76]])
        masks={
            'flat':torch.tensor([True,True,False,False,False]),
            'hf_pyramid_slope_inv':torch.tensor([False,False,True,False,False]),
            'pyramid_stairs':torch.tensor([False,False,False,True,False]),
            'pyramid_stairs_inv':torch.tensor([False,False,False,False,True]),
        }
        terrain=NS(cfg=NS(terrain_type='generator',terrain_generator=NS(sub_terrains={'flat':None})),
            terrain_types=torch.arange(n))
        class Scene(dict):pass
        scene=Scene(robot=NS(data=NS(joint_pos=NS(torch=pos),default_joint_pos=NS(torch=default),
            joint_vel=NS(torch=vel),projected_gravity_b=NS(torch=grav))));scene.terrain=terrain
        env=NS(scene=scene,num_envs=n,device='cpu',command_manager=NS(get_command=lambda _:cmds))
        cfg_pos=NS(name='robot',joint_ids=[0,1,2])
        with patch.object(mdp,'get_terrain_masks',return_value=masks):
            posture_vals=mdp.flat_rolling_posture_l1(env,cfg_pos,flat_moving_scale=20.,
                stand_still_scale=25.,slope_scale=8.,stairs_down_scale=4.)
            vel_vals=mdp.smooth_terrain_leg_vel_l2(env,cfg_pos,smooth_scale=20.,max_penalty=500.)
            orient_vals=mdp.flat_orientation_l2(env)
        # flat stand -> 25x * 0.6 = 15.0; flat move -> 20x * 0.6 = 12.0; slope -> 8x = 4.8; stairs_down -> 4x = 2.4; stairs_up -> 1x = 0.6
        torch.testing.assert_close(posture_vals,torch.tensor([15.0,12.0,4.8,2.4,0.6]))
        # flat & slope_inv -> 20x * 1^2 = 20; stairs_down (1x) = 1.0; stairs_up with vel=30 (clamped to 500) -> 500
        torch.testing.assert_close(vel_vals,torch.tensor([20.0,20.0,20.0,1.0,500.0]))
        # flat_orientation_l2: L/R mirror invariant on flat (0.1^2 + 0.05^2 = 0.0125), strictly 0 off flat
        torch.testing.assert_close(orient_vals,torch.tensor([0.0125,0.0125,0.0,0.0,0.0]))
        # Non-generator plane fallback treats all envs as flat
        terrain.cfg.terrain_type='plane'
        plane_vel=mdp.smooth_terrain_leg_vel_l2(env,cfg_pos,smooth_scale=20.,max_penalty=500.)
        torch.testing.assert_close(plane_vel,torch.tensor([20.0,20.0,20.0,20.0,10000.0]))
        self.assertGreater(float(mdp.flat_orientation_l2(env)[2]),0.0)

        # Flat posture L1+L2 and smooth L/R leg mirror symmetry (active on flat/slopes, gated on turns, 0 on stairs)
        leg_names=[
            'fr_hip_joint','fr_thigh_joint','fr_calf_joint',
            'fl_hip_joint','fl_thigh_joint','fl_calf_joint',
            'rr_hip_joint','rr_thigh_joint','rr_calf_joint',
            'rl_hip_joint','rl_thigh_joint','rl_calf_joint',
        ]
        q_sym_base=torch.tensor([-0.08,-0.93,1.96, 0.08,0.93,-1.96, 0.08,0.93,-1.96, -0.08,-0.93,1.96])
        q_sym=q_sym_base.repeat(6,1)
        q_sym[1,1]+=0.50; q_sym[2,1]+=0.50; q_sym[3,1]+=0.50  # fr_thigh asymmetry -> (q_fr+q_fl)^2 = 0.25
        q_sym[4,1]+=3.00                                        # huge asymmetry on stairs -> gated to 0
        q_sym[5,4]-=0.50                                        # mirrored asymmetry on fl_thigh -> identical to env 1
        cmd_sym=torch.tensor([[2.,0.,0.],[2.,0.,0.],[1.5,0.,0.],[1.0,0.,0.7],[0.6,0.,0.],[2.,0.,0.]])
        terr_sym=['flat','flat','hf_pyramid_slope','hf_pyramid_slope_inv','stairs_up','flat']
        env_sym=NS(
            scene={'robot':NS(joint_names=leg_names,data=NS(joint_pos=NS(torch=q_sym),
                default_joint_pos=NS(torch=q_sym_base.repeat(6,1))))},
            command_manager=NS(get_command=lambda _:cmd_sym))
        cfg_legs=NS(name='robot',joint_ids=list(range(12)))
        with patch.object(mdp,'_terrain_type_mask',side_effect=lambda _e,ts:torch.tensor([t in ts for t in terr_sym])):
            sym_vals=mdp.smooth_leg_symmetry_l2(env_sym,cfg_legs,lateral_std=0.35)
            p_l1=mdp.flat_rolling_posture_l1(env_sym,cfg_legs,flat_moving_scale=20.,l2_scale=0.0)
            p_l12=mdp.flat_rolling_posture_l1(env_sym,cfg_legs,flat_moving_scale=20.,l2_scale=3.0)
        torch.testing.assert_close(sym_vals,torch.tensor([
            0.0,0.25,0.25,0.25*math.exp(-1.0),0.0,0.25
        ]),atol=1e-6,rtol=0.)
        torch.testing.assert_close(p_l1[1],torch.tensor(20.0*0.50))
        torch.testing.assert_close(p_l12[1],torch.tensor(20.0*(0.50+3.0*0.25)))

    def test_smooth_wheel_airborne_and_obstacle_cadence_and_stride_clearance(self):
        # 11 environments checking terrain gating (including stairs_down exclusion), diagonal trot, and stride bounds
        n=11
        forces=torch.zeros(n,4,3)
        # Default grounded pattern: all 4 wheels > 10 N
        forces[:,:,2]=100.
        # env 0 (flat): 2 front wheels airborne (<10 N)
        forces[0,0,2]=0.;forces[0,1,2]=5.
        # env 1 (slope_inv): 1 front wheel airborne
        forces[1,1,2]=0.
        # env 2 (stairs_up): all 4 grounded -> smooth_wheel=0, trot=0
        # env 3 (stairs_up): FR+RL grounded, FL+RR airborne -> trot=1
        forces[3,1,2]=0.;forces[3,2,2]=0.
        # env 4 (stairs_up): FL+RR grounded, FR+RL airborne (L/R mirror of env 3) -> trot=1
        forces[4,0,2]=0.;forces[4,3,2]=0.
        # env 5 (stairs_up): bounding FR+FL grounded, RR+RL airborne -> trot=0
        forces[5,2,2]=0.;forces[5,3,2]=0.
        # env 6 (stairs_up): pacing FR+RR grounded, FL+RL airborne -> trot=0
        forces[6,1,2]=0.;forces[6,3,2]=0.
        # env 7 (stairs_up): 3 grounded -> trot=0
        forces[7,0,2]=0.
        # env 8 (stairs_up): all airborne -> trot=0
        forces[8,:,2]=0.
        # env 9 (stairs_up): diagonal trot pattern, but standing command -> trot=0, stride=0
        forces[9,1,2]=0.;forces[9,2,2]=0.
        # env 10 (stairs_down): diagonal trot + 2 airborne + 0.22s touchdown -> smooth_wheel=0.50 (0.25*2), trot=0, stride=0
        forces[10,1,2]=0.;forces[10,2,2]=0.

        first_contact=torch.zeros(n,4,dtype=torch.bool)
        last_air=torch.zeros(n,4)
        # env 0 (flat): valid air touchdown ignored on smooth terrain
        first_contact[0,0]=True;last_air[0,0]=0.25
        # env 2 (stairs_up): micro-hop 0.08 s < 0.12 s -> 0
        first_contact[2,0]=True;last_air[2,0]=0.08
        # env 3 (stairs_up): 0.22 s -> +0.10
        first_contact[3,0]=True;last_air[3,0]=0.22
        # env 4 (stairs_up): mirror FL 0.22 s -> +0.10
        first_contact[4,1]=True;last_air[4,1]=0.22
        # env 5 (stairs_up): exaggerated leap 0.60 s -> capped at 0.32 - 0.12 = 0.20
        first_contact[5,2]=True;last_air[5,2]=0.60
        # env 9 (stairs_up standing): 0.25 s ignored when standing -> 0
        first_contact[9,0]=True;last_air[9,0]=0.25
        # env 10 (stairs_down): excluded from climbing jump bonuses -> 0
        first_contact[10,0]=True;last_air[10,0]=0.22

        cmds=torch.full((n,3),0.65);cmds[:,1:]=0.
        cmds[9,0]=0.0
        masks={
            'flat':torch.tensor([i==0 for i in range(n)]),
            'hf_pyramid_slope_inv':torch.tensor([i==1 for i in range(n)]),
            'pyramid_stairs':torch.tensor([i==10 for i in range(n)]),
            'pyramid_stairs_inv':torch.tensor([2<=i<=9 for i in range(n)]),
        }
        sensor=NS(
            data=NS(net_normal_forces_w=NS(torch=forces),last_air_time=NS(torch=last_air)),
            compute_first_contact=lambda dt:first_contact,
        )
        terrain=NS(cfg=NS(terrain_type='generator',terrain_generator=NS(sub_terrains={'flat':None})),
            terrain_types=torch.arange(n))
        class Scene(dict):
            sensors={'contact_forces':sensor}
        scene=Scene();scene.terrain=terrain
        env=NS(scene=scene,num_envs=n,device='cpu',step_dt=0.02,
            command_manager=NS(get_command=lambda _:cmds))
        scfg=NS(name='contact_forces',body_ids=[0,1,2,3])
        with patch.object(mdp,'get_terrain_masks',return_value=masks):
            air_vals=mdp.smooth_terrain_wheel_airborne(env,scfg,force_threshold=10.,stairs_down_scale=0.25)
            slope_air_vals=mdp.smooth_terrain_wheel_airborne(
                env,scfg,force_threshold=10.,slope_scale=0.15,stairs_down_scale=0.25)
            trot_vals=mdp.obstacle_trot_cadence(env,scfg,force_threshold=10.)
            stride_vals=mdp.obstacle_stride_clearance(env,scfg,min_air_time=0.12,max_air_time=0.32)
        torch.testing.assert_close(air_vals,torch.tensor([2.,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.5]))
        torch.testing.assert_close(slope_air_vals,torch.tensor([2.,0.15,0.,0.,0.,0.,0.,0.,0.,0.,0.5]))
        torch.testing.assert_close(trot_vals,torch.tensor([0.,0.,0.,1.,1.,0.,0.,0.,0.,0.,0.]))
        torch.testing.assert_close(stride_vals,torch.tensor([0.,0.,0.,.10,.10,.20,0.,0.,0.,0.,0.]),atol=1e-6,rtol=0.)

    def test_v031_lateral_maneuver_gating_and_non_climbing_vertical_vel(self):
        # 8 envs:
        # 0: flat standing (0,0,0)
        # 1: flat straight (0.8,0,0)
        # 2: flat lateral +vy (0,0.5,0)
        # 3: flat lateral -vy (0,-0.5,0)  [L/R mirror of env 2]
        # 4: flat spot turn +wz (0,0,0.8)
        # 5: flat spot turn -wz (0,0,-0.8) [L/R mirror of env 4]
        # 6: stairs_up moving (0.8,0,0) -> non_climbing_lin_vel_z_l2 must be 0
        # 7: slope_up moving (0.8,0,0) -> non_climbing_lin_vel_z_l2 must be 0
        n = 8
        cmds = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, -0.5, 0.0],
            [0.0, 0.0, 0.8],
            [0.0, 0.0, -0.8],
            [0.8, 0.0, 0.0],
            [0.8, 0.0, 0.0],
        ])
        forces = torch.zeros(n, 4, 3)
        forces[:, :, 2] = 100.0
        # Lift 2 diagonal wheels on every env so airborne count == 2
        forces[:, 1, 2] = 0.0
        forces[:, 2, 2] = 0.0
        q_def = torch.zeros(n, 8)
        q_pos = torch.full((n, 8), 0.1)  # L1 dev = 0.8
        q_vel = torch.ones(n, 8)         # vel_sq = 8.0
        lin_vel_b = torch.zeros(n, 3)
        lin_vel_b[:, 2] = 0.5            # vz^2 = 0.25
        robot = NS(data=NS(
            joint_pos=NS(torch=q_pos),
            default_joint_pos=NS(torch=q_def),
            joint_vel=NS(torch=q_vel),
            root_lin_vel_b=NS(torch=lin_vel_b),
        ))
        sensor = NS(data=NS(net_normal_forces_w=NS(torch=forces)))
        masks = {
            'flat': torch.tensor([i < 6 for i in range(n)]),
            'pyramid_stairs_inv': torch.tensor([i == 6 for i in range(n)]),
            'hf_pyramid_slope_inv': torch.tensor([i == 7 for i in range(n)]),
        }
        terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None})),
                     terrain_types=torch.arange(n))
        class Scene(dict):
            sensors = {'contact_forces': sensor}
        scene = Scene(robot=robot)
        scene.terrain = terrain
        env = NS(scene=scene, num_envs=n, device='cpu',
                 command_manager=NS(get_command=lambda _: cmds))
        scfg = NS(name='contact_forces', body_ids=[0, 1, 2, 3])
        acfg = NS(name='robot', joint_ids=list(range(8)))
        lat_std = FRESH_FLAT_MANEUVER_LAT_STD
        g_vy = math.exp(-(0.5 ** 2) / (lat_std ** 2))
        g_wz = math.exp(-((0.5 * 0.8) ** 2) / (lat_std ** 2))

        with patch.object(mdp, 'get_terrain_masks', return_value=masks):
            air = mdp.smooth_terrain_wheel_airborne(
                env, scfg, force_threshold=10.0, slope_scale=0.15, stairs_down_scale=0.20, lateral_std=lat_std
            )
            post = mdp.flat_rolling_posture_l1(
                env, acfg, flat_moving_scale=20.0, stand_still_scale=25.0, slope_scale=15.0,
                stairs_down_scale=4.0, lateral_std=lat_std
            )
            lvel = mdp.smooth_terrain_leg_vel_l2(
                env, acfg, smooth_scale=20.0, lateral_std=lat_std
            )
            vz = mdp.non_climbing_lin_vel_z_l2(env)

        # Airborne: straight flat = 2.0, lateral drops sharply to 2*g_vy (~0.26 < 1.26 vy reward), mirror exact
        torch.testing.assert_close(air[0], torch.tensor(2.0), atol=1e-6, rtol=0.)
        torch.testing.assert_close(air[1], torch.tensor(2.0), atol=1e-6, rtol=0.)
        torch.testing.assert_close(air[2], torch.tensor(2.0 * g_vy), atol=1e-6, rtol=0.)
        torch.testing.assert_close(air[2], air[3], atol=1e-7, rtol=0.)
        torch.testing.assert_close(air[4], torch.tensor(2.0 * g_wz), atol=1e-6, rtol=0.)
        torch.testing.assert_close(air[4], air[5], atol=1e-7, rtol=0.)
        self.assertLess(float(air[2]), 0.30)
        # Posture: standing keeps 25x, straight keeps 20x, lateral/turn relax smoothly and stay L/R symmetric
        torch.testing.assert_close(post[0], torch.tensor(25.0 * 0.8), atol=1e-5, rtol=0.)
        torch.testing.assert_close(post[1], torch.tensor(20.0 * 0.8), atol=1e-5, rtol=0.)
        torch.testing.assert_close(post[2], torch.tensor((1.0 + 19.0 * g_vy) * 0.8), atol=1e-5, rtol=0.)
        torch.testing.assert_close(post[2], post[3], atol=1e-7, rtol=0.)
        torch.testing.assert_close(post[4], post[5], atol=1e-7, rtol=0.)
        # Leg vel: straight keeps 20x, lateral/turn relax smoothly and stay L/R symmetric
        torch.testing.assert_close(lvel[1], torch.tensor(20.0 * 8.0), atol=1e-5, rtol=0.)
        torch.testing.assert_close(lvel[2], torch.tensor((1.0 + 19.0 * g_vy) * 8.0), atol=1e-5, rtol=0.)
        torch.testing.assert_close(lvel[2], lvel[3], atol=1e-7, rtol=0.)
        torch.testing.assert_close(lvel[4], lvel[5], atol=1e-7, rtol=0.)
        # Non-climbing vertical velocity: active on flat (0.25), strictly 0 on stairs_up & slope_up
        torch.testing.assert_close(vz[:6], torch.full((6,), 0.25), atol=1e-6, rtol=0.)
        torch.testing.assert_close(vz[6:], torch.zeros(2), atol=1e-6, rtol=0.)

    def test_v032_wheel_riser_stumble_and_two_phase_curriculum(self):
        from thunder_lab3.tasks.thunder.commands import thunder_gradual_reward_weight_modification

        # 8 envs, 4 physics substeps, 4 wheels:
        # 0: flat horizontal tread (F_xy=0, F_z=200) -> 0
        # 1: stairs_up horizontal tread (F_xy=0, F_z=200) -> 0
        # 2: stairs_up 20-deg ramp-like normal (F_xy=70, F_z=200, ratio 0.35 < 0.8) -> 0
        # 3: stairs_up grounded FR wheel grinding riser on substep 2 (F_xy=160, F_z=120 -> margin=64) -> 1 + 64/150
        # 4: stairs_up grounded FL wheel mirror of env 3 (F_x=160, F_y=0, F_z=120) -> identical to env 3
        # 5: stairs_up airborne FR+FL slamming riser (F_xy=120, F_z=0 each) -> 2 * (1 + 120/150) = 3.6
        # 6: stairs_up huge all-4 slam capped at max_total=8.0, and inverted env 7 -> 0.0
        # 7: stairs_up inverted robot -> 0.0 (upright gate prevents fallen spikes)
        n, h, w = 8, 4, 4
        hist = torch.zeros(n, h, w, 3)
        hist[:, :, :, 2] = 200.0
        hist[2, :, 0, 0] = 70.0
        hist[3, 2, 0, :] = torch.tensor([160.0, 0.0, 120.0])
        hist[4, 2, 1, :] = torch.tensor([160.0, 0.0, 120.0])
        hist[5, 1, 0, :] = torch.tensor([0.0, 120.0, 0.0])
        hist[5, 3, 1, :] = torch.tensor([0.0, -120.0, 0.0])
        hist[6, :, :, 0] = 2000.0
        hist[6, :, :, 2] = 0.0
        hist[7, :, :, 0] = 500.0
        hist[7, :, :, 2] = 0.0

        grav = torch.tensor([[0.0, 0.0, -1.0]] * n)
        grav[7] = torch.tensor([0.0, 0.0, 1.0])  # inverted
        robot = NS(data=NS(projected_gravity_b=NS(torch=grav)))
        sensor = NS(data=NS(net_normal_forces_w_history=NS(torch=hist)))
        masks = {
            'flat': torch.tensor([i == 0 for i in range(n)]),
            'pyramid_stairs_inv': torch.tensor([i >= 1 for i in range(n)]),
        }
        terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None})),
                     terrain_types=torch.arange(n))
        class Scene(dict):
            sensors = {'contact_forces': sensor}
        scene = Scene(robot=robot)
        scene.terrain = terrain
        env = NS(scene=scene, num_envs=n, device='cpu')
        scfg = NS(name='contact_forces', body_ids=[0, 1, 2, 3])
        with patch.object(mdp, 'get_terrain_masks', return_value=masks):
            vals = mdp.wheel_riser_stumble(
                env, scfg,
                ratio=FRESH_WHEEL_RISER_STUMBLE_RATIO,
                threshold=FRESH_WHEEL_RISER_STUMBLE_THRESHOLD_N,
                force_scale=FRESH_WHEEL_RISER_STUMBLE_FORCE_SCALE_N,
                max_force_penalty=FRESH_WHEEL_RISER_STUMBLE_MAX_FORCE_PENALTY,
                max_total_penalty=FRESH_WHEEL_RISER_STUMBLE_MAX_TOTAL,
            )
        torch.testing.assert_close(vals[0], torch.tensor(0.0), atol=1e-6, rtol=0.)
        torch.testing.assert_close(vals[1], torch.tensor(0.0), atol=1e-6, rtol=0.)
        torch.testing.assert_close(vals[2], torch.tensor(0.0), atol=1e-6, rtol=0.)
        want_grind = 1.0 + (160.0 - 0.80 * 120.0) / 150.0
        torch.testing.assert_close(vals[3], torch.tensor(want_grind), atol=1e-5, rtol=0.)
        torch.testing.assert_close(vals[3], vals[4], atol=1e-7, rtol=0.)
        torch.testing.assert_close(vals[5], torch.tensor(2.0 * (1.0 + 120.0 / 150.0)), atol=1e-5, rtol=0.)
        torch.testing.assert_close(vals[6], torch.tensor(FRESH_WHEEL_RISER_STUMBLE_MAX_TOTAL), atol=1e-6, rtol=0.)
        torch.testing.assert_close(vals[7], torch.tensor(0.0), atol=1e-6, rtol=0.)

        # Verify clean v0.4.0 curriculum keeps only terrain_levels + the 3 original reward ramps.
        with patch('thunder_lab3.tasks.thunder.env_cfg.robot_cfg', return_value=None), \
                patch('thunder_lab3.tasks.thunder.env_cfg.fresh_actions_cfg', return_value=None):
            fresh_cfg = ThunderFreshEnvCfg()
        for removed_cur in ('smooth_wheel_airborne', 'obstacle_trot_cadence', 'obstacle_stride_clearance'):
            self.assertFalse(hasattr(fresh_cfg.curriculum, removed_cur), removed_cur)
        self.assertEqual(
            set(k for k, v in vars(fresh_cfg.curriculum).items() if v is not None),
            {'terrain_levels', 'base_linear_velocity_z', 'base_height', 'undesired_contacts',
             'uneven_stumble', 'stair_drop_edge'},
        )
        weights = {
            'lin_vel_z_l2': NS(weight=-2.0),
            'undesired_contacts': NS(weight=UNDESIRED_CONTACT_WEIGHT),
            'uneven_wheel_stumble_penalty': NS(weight=FRESH_UNEVEN_STUMBLE_WEIGHT),
            'stair_drop_edge_penalty': NS(weight=FRESH_STAIR_DROP_EDGE_WEIGHT),
        }
        cenv = NS(
            common_step_counter=0,
            reward_manager=NS(
                get_term_cfg=lambda k: weights[k],
                set_term_cfg=lambda k, v: weights.update({k: v}),
            ),
        )
        cenv.common_step_counter = 500 * 24
        self.assertAlmostEqual(
            thunder_gradual_reward_weight_modification(cenv, None, **fresh_cfg.curriculum.base_linear_velocity_z.params),
            0.5 * (-2.0 + FRESH_LIN_VEL_Z_FINAL_WEIGHT), places=6,
        )
        cenv.common_step_counter = 2500 * 24
        self.assertAlmostEqual(
            thunder_gradual_reward_weight_modification(cenv, None, **fresh_cfg.curriculum.undesired_contacts.params),
            0.5 * (UNDESIRED_CONTACT_WEIGHT + UNDESIRED_CONTACT_FINAL_WEIGHT), places=6,
        )
        cenv.common_step_counter = 5000 * 24
        self.assertAlmostEqual(
            thunder_gradual_reward_weight_modification(cenv, None, **fresh_cfg.curriculum.undesired_contacts.params),
            UNDESIRED_CONTACT_FINAL_WEIGHT, places=6,
        )
        cenv.common_step_counter = 1000 * 24
        self.assertAlmostEqual(
            thunder_gradual_reward_weight_modification(cenv, None, **fresh_cfg.curriculum.uneven_stumble.params),
            FRESH_UNEVEN_STUMBLE_FINAL_WEIGHT, places=6,
        )
        self.assertAlmostEqual(
            thunder_gradual_reward_weight_modification(cenv, None, **fresh_cfg.curriculum.stair_drop_edge.params),
            FRESH_STAIR_DROP_EDGE_FINAL_WEIGHT, places=6,
        )

    def test_v050_restored_posture_hip_gait_and_tactile_grace_rewards(self):
        class _Scene(dict):
            pass

        # 1. hip_deviation_l2: zero-twist quadratic centering + straight L/R symmetry
        default_h = torch.zeros(4, 4)
        pos_h = torch.tensor([
            [0.2,  0.2,  0.2,  0.2],   # env 0: straight same-sign pelvis shift -> pays base + sym_scale
            [0.2, -0.2,  0.2, -0.2],   # env 1: straight mirrored outward -> pays base only (asym == 0)
            [0.2,  0.2,  0.2,  0.2],   # env 2: active yaw turn -> 0.25x base, zero sym penalty
            [-0.2,-0.2, -0.2, -0.2],   # env 3: exact L/R mirror of env 2
        ])
        cmds_h = torch.tensor([[0.6, 0.0, 0.0], [0.6, 0.0, 0.0], [0.0, 0.0, 0.8], [0.0, 0.0, -0.8]])
        env_h = NS(
            scene=_Scene(robot=NS(data=NS(joint_pos=NS(torch=pos_h), default_joint_pos=NS(torch=default_h)))),
            command_manager=NS(get_command=lambda _: cmds_h),
        )
        hv = mdp.hip_deviation_l2(env_h, NS(name='robot', joint_ids=[0, 1, 2, 3]), lateral_scale=0.25, sym_scale=1.0)
        torch.testing.assert_close(hv[0], torch.tensor(4 * 0.04 + 2 * 0.16), atol=1e-6, rtol=0.)
        torch.testing.assert_close(hv[1], torch.tensor(4 * 0.04), atol=1e-6, rtol=0.)
        torch.testing.assert_close(hv[2], torch.tensor(0.25 * 4 * 0.04), atol=1e-6, rtol=0.)
        torch.testing.assert_close(hv[2], hv[3], atol=1e-6, rtol=0.)

        # 2. calf_backward_splay_l2: two-sided [+8, +52] deg window with 2.5x upper scale
        q_id = mdp.quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.zeros(4))
        bpos = torch.zeros(4, 8, 3)  # 0..3 calf, 4..7 wheel
        # env 0: +30 deg forward-down -> inside [+8, +52] -> 0
        bpos[0, 4:8, 0] = math.sin(math.radians(30.0)); bpos[0, 4:8, 2] = -math.cos(math.radians(30.0))
        # env 1: FR backward -30 deg -> deficit = sin(8) - (-0.5)
        bpos[1, 4:8, 0] = math.sin(math.radians(30.0)); bpos[1, 4:8, 2] = -math.cos(math.radians(30.0))
        bpos[1, 4, 0] = -0.5; bpos[1, 4, 2] = -math.sqrt(0.75)
        # env 2: FL mirror of env 1
        bpos[2, 4:8, 0] = math.sin(math.radians(30.0)); bpos[2, 4:8, 2] = -math.cos(math.radians(30.0))
        bpos[2, 5, 0] = -0.5; bpos[2, 5, 2] = -math.sqrt(0.75)
        # env 3: FR stiff-crutch +75 deg -> excess = sin(75) - sin(52), weighted 2.5x
        bpos[3, 4:8, 0] = math.sin(math.radians(30.0)); bpos[3, 4:8, 2] = -math.cos(math.radians(30.0))
        bpos[3, 4, 0] = math.sin(math.radians(75.0)); bpos[3, 4, 2] = -math.cos(math.radians(75.0))
        env_c = NS(scene=_Scene(robot=NS(data=NS(body_pos_w=NS(torch=bpos), root_quat_w=NS(torch=q_id)))))
        cv = mdp.calf_backward_splay_l2(
            env_c, NS(name='robot', body_ids=[0, 1, 2, 3]), NS(name='robot', body_ids=[4, 5, 6, 7]),
            min_calf_fwd_deg=8.0, max_calf_fwd_deg=52.0, upper_scale=2.5,
        )
        torch.testing.assert_close(cv[0], torch.tensor(0.0), atol=1e-6, rtol=0.)
        torch.testing.assert_close(cv[1], torch.tensor((math.sin(math.radians(8.0)) + 0.5) ** 2), atol=1e-5, rtol=0.)
        torch.testing.assert_close(cv[1], cv[2], atol=1e-6, rtol=0.)
        torch.testing.assert_close(
            cv[3], torch.tensor(2.5 * ((math.sin(math.radians(75.0)) - math.sin(math.radians(52.0))) ** 2)),
            atol=1e-5, rtol=0.,
        )

        # 3. smooth_wheel_airborne_penalty: straight flat=1x, 40-deg slope=2.5x, flat turn/strafe=0x
        wforces = torch.zeros(4, 4, 3)
        wforces[:, :, 2] = 100.0
        wforces[:, [1, 2], :] = 0.0  # diagonal pair FL+RR airborne (2 wheels)
        wcmds = torch.tensor([[0.8, 0.0, 0.0], [0.0, 0.0, 0.8], [0.0, 0.5, 0.0], [0.8, 0.0, 0.8]])
        masks_s = {
            'flat': torch.tensor([True, True, True, False]),
            'hf_pyramid_slope_inv': torch.tensor([False, False, False, True]),
        }
        sc_s = _Scene()
        sc_s.terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None})),
                          terrain_types=torch.arange(4))
        sc_s.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w=NS(torch=wforces)))}
        env_s = NS(scene=sc_s, num_envs=4, device='cpu', command_manager=NS(get_command=lambda _: wcmds))
        with patch.object(mdp, 'get_terrain_masks', return_value=masks_s):
            sv = mdp.smooth_wheel_airborne_penalty(
                env_s, NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                flat_turn_scale=0.0, flat_turn_multi_scale=0.0, flat_lateral_scale=0.0,
                turn_cmd_threshold=0.25, slope_scale=2.5,
            )
            tr = mdp.rough_trot_gait_reward(
                env_s, NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                flat_turn_cmd_threshold=0.25,
            )
        torch.testing.assert_close(sv, torch.tensor([2.0, 0.0, 0.0, 5.0]), atol=1e-6, rtol=0.)
        torch.testing.assert_close(tr, torch.tensor([0.0, 1.0, 1.0, 0.0]), atol=1e-6, rtol=0.)

        # 4. uneven_wheel_stumble_penalty: 60 ms (3-step) blind tactile grace + 1.5x wall-scrub
        hist_u = torch.zeros(2, 4, 4, 3)
        hist_u[:, :, 0, 0] = 110.0  # FR pushing 110 N horizontally into vertical riser
        hist_u[:, :, :, 2] = 150.0
        wvel_u = torch.tensor([[0.0, 0.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0]])  # env 1 scrubs tire forward (+0.5 m/s)
        sc_u = _Scene(robot=NS(data=NS(joint_vel=NS(torch=wvel_u))))
        sc_u.terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'pyramid_stairs_inv': None})),
                          terrain_types=torch.zeros(2, dtype=torch.long))
        sc_u.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w_history=NS(torch=hist_u)))}
        env_u = NS(
            scene=sc_u, num_envs=2, device='cpu', common_step_counter=0,
            episode_length_buf=torch.tensor([10, 10]),
            command_manager=NS(get_command=lambda _: torch.tensor([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]])),
        )
        with patch.object(mdp, 'get_terrain_masks', return_value={'pyramid_stairs_inv': torch.ones(2, dtype=torch.bool)}):
            for step_i in range(1, 4):
                env_u.common_step_counter = step_i
                uv = mdp.uneven_wheel_stumble_penalty(
                    env_u, NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                    ortho_terrains=('pyramid_stairs_inv',), ortho_min_xy_force=60.0,
                    ortho_force_scale_n=100.0, ortho_grace_steps=3,
                    wheel_joint_cfg=NS(name='robot', joint_ids=[0, 1, 2, 3]), wall_scrub_scale=1.5,
                )
                torch.testing.assert_close(uv, torch.zeros(2), atol=1e-6, rtol=0.)
            env_u.common_step_counter = 4
            uv4 = mdp.uneven_wheel_stumble_penalty(
                env_u, NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                ortho_terrains=('pyramid_stairs_inv',), ortho_min_xy_force=60.0,
                ortho_force_scale_n=100.0, ortho_grace_steps=3,
                wheel_joint_cfg=NS(name='robot', joint_ids=[0, 1, 2, 3]), wall_scrub_scale=1.5,
            )
            torch.testing.assert_close(uv4[0], torch.tensor(1.5), atol=1e-5, rtol=0.)
            torch.testing.assert_close(uv4[1], torch.tensor(2.25), atol=1e-5, rtol=0.)

    def test_tile_exit_and_promotion_use_the_same_boundary(self):
        n=3;called=[]
        positions=torch.tensor([[4.,0.,.5],[4.001,0.,.5],[-4.001,0.,.5]])
        term=NS(accumulate=lambda ids:None,travel_expected=torch.full((n,),5.),
            travel_progress=torch.full((n,),4.5),travel_axis=torch.tensor([[1.,0.]]).repeat(n,1),
            travel_failed=torch.zeros(n,dtype=torch.bool),travel_peak=positions[:,0].clone(),travel_radius=positions[:,0].abs())
        robot=NS(data=NS(root_pos_w=NS(torch=positions),projected_gravity_b=NS(torch=torch.tensor([[0.,0.,-1.]]).repeat(n,1))))
        terrain=NS(cfg=NS(terrain_generator=NS(size=(8.,8.))),terrain_levels=torch.zeros(n,dtype=torch.long),
            update_env_origins=lambda ids,up,down:called.append((up.clone(),down.clone())))
        class Scene(dict):pass
        scene=Scene(robot=robot);scene.terrain=terrain;scene.env_origins=torch.zeros(n,3)
        env=NS(scene=scene,num_envs=n,device='cpu',command_manager=NS(get_term=lambda _:term),
            termination_manager=NS(terminated=torch.zeros(n,dtype=torch.bool)))
        self.assertEqual(mdp.terrain_tile_exit(env).tolist(),[False,True,True])
        with patch.object(mdp,'stairs',return_value=torch.ones(n,dtype=torch.bool)):
            mdp.terrain_levels(env,None)
        self.assertEqual(called[-1][0].tolist(),[False,True,False])
        self.assertEqual(called[-1][1].tolist(),[False,False,False])

    def test_fresh_playback_holds_exact_stair_level_and_disables_curriculum(self):
        with patch('thunder_lab3.tasks.thunder.env_cfg.robot_cfg',return_value=None), \
                patch('thunder_lab3.tasks.thunder.env_cfg.fresh_actions_cfg',return_value=None):
            for alias,key in EVAL_TERRAIN_MAP.items():
                level='0' if alias=='flat' else '9'
                with self.subTest(terrain=alias), patch.dict('os.environ',
                        {'NEWPOSE_EVAL_TERRAIN':alias,'NEWPOSE_EVAL_LEVEL':level}):
                    cfg=ThunderFreshPlayEnvCfg()
                    self.assertIsNone(cfg.curriculum)
                    self.assertEqual(list(cfg.scene.terrain.terrain_generator.sub_terrains),[key])
                    self.assertEqual(cfg.scene.terrain.fixed_level,int(level))
                    self.assertEqual(cfg.gradual_boxes,key=='boxes')
                    cfg.apply_candidate_features()

    def test_play_camera_tracks_far_environment_without_changing_robot_or_training(self):
        positions=torch.tensor([[80.,-24.,.5],[0.,0.,1.]])
        before=positions.clone();calls=[]
        env=NS(scene={'robot':NS(data=NS(root_pos_w=NS(torch=positions)))},
            sim=NS(set_camera_view=lambda **kwargs:calls.append(kwargs)))
        mdp.follow_play_camera(env,None)
        self.assertEqual(calls,[{'eye':(82.,-26.,1.7),'target':(80.,-24.,.5)}])
        torch.testing.assert_close(positions,before)
        with patch('thunder_lab3.tasks.thunder.env_cfg.robot_cfg',return_value=None):
            training=ThunderNewposeEnvCfg();play=ThunderNewposePlayEnvCfg()
        self.assertIsNotNone(training.curriculum)
        self.assertFalse(hasattr(training.events,'play_camera_interval'))
        self.assertIsNone(play.curriculum)
        self.assertEqual(play.events.play_camera_interval.interval_range_s,(.02,.02))
        self.assertTrue(play.events.play_camera_interval.is_global_time)
        self.assertIs(play.events.play_camera_reset.func,mdp.follow_play_camera)

    def test_flat_mesh_is_closed_volume_with_unchanged_zero_height_surface(self):
        generator=terrain_cfg();cfg=generator.sub_terrains['flat'];cfg.size=generator.size
        for difficulty in (0.,1.):
            meshes,origin=cfg.function(difficulty,cfg)
            self.assertEqual(len(meshes),1)
            mesh=meshes[0]
            self.assertTrue(mesh.is_watertight)
            self.assertTrue(mesh.is_volume)
            np.testing.assert_allclose(mesh.bounds,[[0.,0.,-.1],[8.,8.,0.]],atol=1e-12)
            np.testing.assert_allclose(origin,[4.,4.,0.],atol=1e-12)
            self.assertAlmostEqual(mesh.volume,6.4)

    def test_terrain_shape_and_nominal_limits(self):
        cfg=terrain_cfg()
        self.assertEqual((cfg.num_rows,cfg.num_cols,cfg.size),(10,20,(8.,8.)))
        self.assertEqual(list(cfg.sub_terrains),['flat','pyramid_stairs','pyramid_stairs_inv','boxes','random_rough','hf_pyramid_slope','hf_pyramid_slope_inv','wave'])
        self.assertAlmostEqual(sum(x.proportion for x in cfg.sub_terrains.values()),1.)
        self.assertEqual(cfg.sub_terrains['pyramid_stairs_inv'].step_height_range,(.05,.25))
        self.assertAlmostEqual(math.atan(cfg.sub_terrains['hf_pyramid_slope'].slope_range[1]),math.radians(40))
        for key in ('hf_pyramid_slope','hf_pyramid_slope_inv'):
            sub=cfg.sub_terrains[key];sub.size=cfg.size
            meshes,origin=pyramid_slope(1.,sub)
            self.assertTrue(meshes[0].is_watertight)
            self.assertAlmostEqual(origin[2],(-1 if sub.inverted else 1)*3.*math.tan(math.radians(40)))

    def test_nonzero_reward_weights_match_frozen_formal_yaml(self):
        frozen=Path(__file__).resolve().parent/'fixtures/legacy_19538_env.yaml'
        with frozen.open(encoding='utf-8') as file:old=yaml.load(file,Loader=yaml.BaseLoader)['rewards']
        expected={k:float(v['weight']) for k,v in old.items() if isinstance(v,dict) and float(v['weight'])!=0}
        cfg=RewardsCfg();actual={k:v.weight for k,v in vars(cfg).items() if hasattr(v,'weight') and v.weight!=0}
        self.assertEqual(actual,expected)

    def test_observation_history_and_global_commands(self):
        obs=ObservationsCfg();cmd=CommandsCfg().base_velocity
        self.assertEqual(obs.policy.frame.history_length,10)
        self.assertTrue(obs.policy.frame.flatten_history_dim)
        self.assertIs(obs.policy.frame.func,obs.single_obs.frame.func)
        self.assertFalse(obs.policy.enable_corruption)
        self.assertEqual(cmd.ranges.lin_vel_x,(-1.,1.))
        self.assertEqual(cmd.ranges.lin_vel_y,(-1.,1.))
        self.assertEqual(cmd.ranges.ang_vel_z,(-1.5,1.5))
        self.assertEqual(cmd.resampling_time_range,(10.,10.))

    def test_full_terrain_uses_newton_triangle_collision_path(self):
        with patch('thunder_lab3.tasks.thunder.env_cfg.robot_cfg',return_value=None):
            cfg=ThunderNewposeEnvCfg()
        self.assertFalse(cfg.sim.physics.solver_cfg.use_mujoco_contacts)
        self.assertIsNone(cfg.sim.physics.collision_cfg)
        self.assertEqual(cfg.sim.physics.default_shape_cfg.margin,0.)
        self.assertEqual(cfg.sim.dt,.0025)
        self.assertEqual(cfg.decimation,8)

    def test_stairs_remove_lateral_and_bound_yaw_keep_standing(self):
        term=NS(device='cpu')
        term.robot=NS(data=NS(root_quat_w=NS(torch=torch.tensor([[0.,0.,0.,1.]]).repeat(3,1))))
        term.vel_command_b=torch.tensor([[-1.,1.,1.5],[1.,-1.,-1.5],[.4,1.,1.]])
        term.stair_heading=torch.tensor([1.,-1.,1.])
        term.is_standing_env=torch.tensor([False,False,True])
        mdp.ThunderVelocityCommand._constrain_stairs(term,torch.ones(3,dtype=torch.bool))
        torch.testing.assert_close(term.vel_command_b,torch.tensor([[.25,0.,.2],[.5,0.,-.2],[0.,0.,0.]]))

    def test_curriculum_rejects_leg_touch_and_untracked_progress(self):
        n=3;called=[]
        term=NS(accumulate=lambda ids:None,travel_expected=torch.tensor([5.,5.,5.]),
            travel_progress=torch.tensor([4.,4.,1.]),travel_axis=torch.tensor([[1.,0.]]).repeat(n,1),
            travel_failed=torch.zeros(n,dtype=torch.bool),travel_peak=torch.full((n,),5.),travel_radius=torch.full((n,),5.))
        robot=NS(data=NS(root_pos_w=NS(torch=torch.tensor([[5.,0.,0.]]).repeat(n,1)),
                        projected_gravity_b=NS(torch=torch.tensor([[0.,0.,-1.]]).repeat(n,1))))
        terrain=NS(cfg=NS(terrain_generator=NS(size=(8.,8.))),terrain_levels=torch.zeros(n,dtype=torch.long),
                   update_env_origins=lambda ids,up,down:called.append((up.clone(),down.clone())))
        class Scene(dict):pass
        scene=Scene(robot=robot);scene.terrain=terrain;scene.env_origins=torch.zeros(n,3)
        env=NS(scene=scene,device='cpu',num_envs=n,command_manager=NS(get_term=lambda _:term),
            termination_manager=NS(terminated=torch.zeros(n,dtype=torch.bool)),
            _leg_contact={'touched':torch.tensor([False,True,False])})
        for ids,want_up,want_down in ((None,[True,False,False],[False,False,True]),
                (slice(None),[True,False,False],[False,False,True]),
                (slice(1,3),[False,False],[False,True]),
                ([0,2],[True,False],[False,True])):
            with patch.object(mdp,'stairs',return_value=torch.ones(n,dtype=torch.bool)):
                mdp.terrain_levels(env,ids)
            self.assertEqual(called[-1][0].tolist(),want_up)
            self.assertEqual(called[-1][1].tolist(),want_down)

    def test_reset_selector_normalization_and_invalid_indices(self):
        for selector,expected in ((None,[0,1,2,3]),(slice(None),[0,1,2,3]),
                (slice(1,None,2),[1,3]),(slice(None,None,-1),[3,2,1,0]),
                ([2,0],[2,0]),(torch.tensor([1,3]),[1,3]),([],[]),
                (torch.tensor([False,True,False,True]),[1,3])):
            ids=mdp.env_indices(selector,4,'cpu')
            self.assertEqual(ids.tolist(),expected);self.assertEqual(ids.dtype,torch.long)
        for invalid in ([.5],[-1],[4],[[1]],torch.tensor([True,False])):
            with self.assertRaises((ValueError,TypeError,IndexError)):
                mdp.env_indices(invalid,4,'cpu')

    def test_command_reset_only_clears_selected_environments(self):
        term=object.__new__(mdp.ThunderVelocityCommand);n=3
        term._env=NS(num_envs=n,device='cpu',_leg_contact={
            'duration':torch.ones(n),'touched':torch.ones(n,dtype=torch.bool),'failed':torch.ones(n,dtype=torch.bool)})
        term.robot=NS(data=NS(root_pos_w=NS(torch=torch.zeros(n,3)),
            root_quat_w=NS(torch=torch.tensor([[0.,0.,0.,1.]]).repeat(n,1))))
        def fill():
            for name in ('travel_expected','travel_progress','travel_peak','travel_radius','tilt_duration'):
                setattr(term,name,torch.ones(n))
            term.travel_failed=torch.ones(n,dtype=torch.bool)
            term.travel_previous=torch.ones(n,2);term.travel_step=torch.ones(n,dtype=torch.long)
            term.travel_yaw=torch.ones(n);term.travel_axis=torch.ones(n,2)
        fill()
        with patch.object(mdp.lab_mdp.UniformVelocityCommand,'reset',return_value={}):
            term.reset(slice(1,2))
            self.assertEqual(term.travel_expected.tolist(),[1.,0.,1.])
            self.assertEqual(term.travel_step.tolist(),[1,-1,1])
            self.assertEqual(term._env._leg_contact['touched'].tolist(),[True,False,True])
            self.assertEqual(term.travel_axis[1].tolist(),[1.,0.])
            term.reset(None)
            self.assertEqual(term.travel_expected.tolist(),[0.,0.,0.])
            self.assertFalse(bool(term.travel_failed.any()))
            self.assertFalse(bool(term._env._leg_contact['touched'].any()))

    def test_root_reset_uses_actual_go2_api_and_aligns_only_selected_stairs(self):
        n=4
        defaults=torch.zeros(n,13);defaults[:,2]=.46;defaults[:,6]=1.;defaults[:,7]=1.
        pose=torch.full((n,7),99.);velocity=torch.full((n,6),99.)
        def write_pose(root_pose,env_ids):pose[env_ids]=root_pose
        def write_velocity(root_velocity,env_ids):velocity[env_ids]=root_velocity
        robot=NS(device='cpu',data=NS(default_root_state=NS(torch=defaults),root_pose_w=NS(torch=pose)),
            write_root_pose_to_sim_index=write_pose,write_root_velocity_to_sim_index=write_velocity)
        class Scene(dict):pass
        scene=Scene(robot=robot);scene.num_envs=n
        scene.env_origins=torch.tensor([[10.,0.,0.],[20.,0.,0.],[30.,0.,0.],[40.,0.,0.]])
        env=NS(scene=scene,num_envs=n,device='cpu')
        for selected in (slice(1,3),None,slice(None)):
            pose.fill_(99.);velocity.fill_(99.)
            ids=mdp.env_indices(selected,n,'cpu')
            with patch.object(mdp,'stairs',return_value=torch.tensor([False,True,True,False])):
                mdp.reset_stair_aligned(env,selected,{'x':(.1,.1),'yaw':(.6,.6)},{'x':(.2,.2)})
            torch.testing.assert_close(pose[ids,0],scene.env_origins[ids,0]+.1)
            torch.testing.assert_close(pose[ids,2],torch.full((len(ids),),.46))
            torch.testing.assert_close(velocity[ids,0],torch.full((len(ids),),1.2))
            want_yaw=torch.tensor([.6,0.,0.,.6])[ids]
            torch.testing.assert_close(mdp.euler_xyz_from_quat(pose[ids,3:7])[2],want_yaw)
            if len(ids)==2:
                self.assertTrue(bool((pose[[0,3]]==99.).all()))
                self.assertTrue(bool((velocity[[0,3]]==99.).all()))

    def test_cropped_height_tensor_proxy_and_manager_reset(self):
        class Proxy:
            def __init__(self,value):self.torch=value
        for wrap in (lambda x:x,Proxy):
            sensor=NS(ray_starts=wrap(torch.tensor([[[-.2,0,0],[.2,0,0],[1.,0,0]]])),
                cfg=NS(pattern_cfg=NS(resolution=.1),ray_alignment='yaw',update_period=.02),
                data=NS(ray_hits_w=wrap(torch.tensor([[[0.,0,0],[0.,0,0],[0.,0,10.]]]))))
            class Scene(dict):pass
            scene=Scene(robot=NS(data=NS(root_pos_w=wrap(torch.tensor([[0.,0,.42]])))))
            scene.sensors={'height_scanner':sensor}
            env=NS(scene=scene,num_envs=1,step_dt=.02)
            params={'asset_cfg':NS(name='robot'),'sensor_cfg':NS(name='height_scanner'),
                'x_range':(-.2,.2),'y_range':(-.15,.15),
                'options':HeightOptions(.42,.02,.5,.04)}
            with patch.object(mdp.ManagerTermBase,'__init__',return_value=None):
                term=mdp.CroppedGroundHeight(NS(params=params),env)
            self.assertEqual(term.crop.tolist(),[True,True,False])
            self.assertEqual(term(env,**params).tolist(),[0.])
            term.reset(torch.tensor([0]))
            self.assertFalse(bool(term.reference.initialized.any()))

    def test_candidate_composition_is_explicit_idempotent_and_reversible(self):
        cfg=NS(scene=NS(terrain=NS(terrain_generator=terrain_cfg())),rewards=RewardsCfg(),
            gradual_boxes=False,height_weight=0.,height_options=None,hip_extra_weight=0.,curriculum=None)
        apply=lambda:ThunderNewposeEnvCfg.apply_candidate_features(cfg)
        boxes=cfg.scene.terrain.terrain_generator.sub_terrains['boxes'];baseline=boxes.function
        apply();apply()
        self.assertIs(boxes.function,baseline)
        self.assertFalse(hasattr(cfg.rewards,'cropped_ground_height'))
        cfg.gradual_boxes=True;cfg.height_weight=-.5;cfg.hip_extra_weight=-.1
        cfg.height_options=dict(target_height=.46,tolerance=.03,max_reference_speed=.5,max_reference_lag=.04)
        apply();apply()
        self.assertIs(boxes.function,gradual_random_grid_terrain)
        self.assertIsInstance(cfg.height_options,HeightOptions)
        self.assertEqual(cfg.rewards.cropped_ground_height.weight,-.5)
        self.assertEqual(cfg.rewards.hip_extra.weight,-.1)
        previous=cfg.rewards.cropped_ground_height
        for invalid in (.5,math.inf,math.nan):
            cfg.height_weight=invalid
            with self.assertRaises(ValueError):apply()
            self.assertIs(cfg.rewards.cropped_ground_height,previous)
        cfg.height_weight=-.5;cfg.height_options=None
        with self.assertRaises(ValueError):apply()
        self.assertIs(cfg.rewards.cropped_ground_height,previous)
        cfg.gradual_boxes=False;cfg.height_weight=0.;cfg.hip_extra_weight=0.
        apply();apply()
        self.assertIs(boxes.function,baseline)
        self.assertFalse(hasattr(cfg.rewards,'cropped_ground_height'))
        self.assertFalse(hasattr(cfg.rewards,'hip_extra'))

    def test_v052_hip_walls_reverse_snag_soft_descent_and_straight_course(self):
        # 1) Smooth lateral_std hip_deviation_l2 + bidirectional outward/over-inward walls
        hips_cfg = NS(name='robot', joint_ids=[0, 1, 2, 3])
        joint_names = ['fr_hip_joint', 'fl_hip_joint', 'rr_hip_joint', 'rl_hip_joint']
        default_q = torch.tensor([[-0.12, 0.12, 0.12, -0.12]])
        # Env 0: clean stand; Env 1: +20 deg outward splay on front legs; Env 2: +18 deg inward pinch on front legs
        q_mat = torch.tensor([
            [-0.12, 0.12, 0.12, -0.12],
            [0.35, -0.35, 0.12, -0.12],
            [-0.32, 0.32, 0.12, -0.12],
        ])
        cmd = torch.tensor([[0.8, 0.15, 0.0], [0.8, 0.15, 0.0], [0.8, 0.15, 0.0]])
        env = NS(
            num_envs=3, device=torch.device('cpu'),
            scene={'robot': NS(joint_names=joint_names, data=NS(
                joint_pos=NS(torch=q_mat), default_joint_pos=NS(torch=default_q.expand(3, -1))))},
            command_manager=NS(get_command=lambda name: cmd),
        )
        c_l1 = mdp.hip_deviation_l1(
            env, hips_cfg, straight_scale=4.0, lateral_std=0.35,
            outward_l1_scale=1.5, outward_l2_scale=8.0, over_inward_rad=0.175, over_inward_l2_scale=6.0,
        )
        self.assertAlmostEqual(float(c_l1[0]), 0.0, places=6)
        self.assertGreater(float(c_l1[1]), 5.0)
        self.assertGreater(float(c_l1[2]), 1.5)
        c_l2_smooth = mdp.hip_deviation_l2(env, hips_cfg, lateral_scale=0.25, sym_scale=1.0, lateral_std=0.35)
        c_l2_hard = mdp.hip_deviation_l2(env, hips_cfg, lateral_scale=0.25, sym_scale=1.0, lateral_std=None)
        # With vy=0.15, smooth Gaussian preserves much higher hip wall than 0.05 hard cliff (0.25x)!
        self.assertGreater(float(c_l2_smooth[1]), float(c_l2_hard[1]) * 2.5)

        # 2) uneven_wheel_stumble_penalty penalizes reverse-spin riser snag by 2.0x
        f_hist = torch.zeros(2, 4, 4, 3)
        f_hist[:, :, 0, 0] = 120.0  # FR wheel jammed horizontally against riser
        f_hist[:, :, 0, 2] = 50.0
        w_vel = torch.tensor([[0.0, 0.0, 0.0, 0.0], [-5.0, 0.0, 0.0, 0.0]])  # Env 1 back-spinning FR wheel
        s_env = NS(
            num_envs=2, device=torch.device('cpu'), common_step_counter=10,
            episode_length_buf=torch.tensor([10, 10]),
            scene=NS(
                terrain=NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'pyramid_stairs_inv': None})),
                           terrain_types=torch.tensor([0, 0])),
                sensors={'contact_forces': NS(data=NS(net_normal_forces_w_history=f_hist))},
                __getitem__=lambda self, k: NS(data=NS(joint_vel=w_vel)),
            ),
            command_manager=NS(get_command=lambda name: torch.tensor([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]])),
        )
        # Allow dict-style indexing on mock scene
        class _MockScene(dict):
            pass
        sc = _MockScene(robot=NS(data=NS(joint_vel=w_vel)))
        sc.terrain = s_env.scene.terrain
        sc.sensors = s_env.scene.sensors
        s_env.scene = sc
        with patch.object(mdp, 'get_terrain_masks', return_value={'pyramid_stairs_inv': torch.tensor([True, True])}):
            for step_idx in (10, 11, 12):
                s_env.common_step_counter = step_idx
                st = mdp.uneven_wheel_stumble_penalty(
                    s_env, NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                    ortho_terrains=('pyramid_stairs_inv',), ortho_grace_steps=2,
                    wheel_joint_cfg=NS(name='robot', joint_ids=[0, 1, 2, 3]),
                    wall_scrub_scale=1.5, reverse_scrub_scale=2.0,
                )
        self.assertAlmostEqual(float(st[1]), 2.0 * float(st[0]), places=5)

        # 3) StairStraightCourse +-3 deg deadband & strict zero off stairs (Lab 3 XYZW quaternions!)
        quat_0 = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
        yaw10 = math.radians(10.0)
        quat_10 = torch.tensor([[0.0, 0.0, math.sin(yaw10 / 2), math.cos(yaw10 / 2)], [0.0, 0.0, 0.0, 1.0]])
        g_up = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
        c_scene = _MockScene(robot=NS(data=NS(
            root_quat_w=quat_0, root_lin_vel_b=torch.zeros(2, 3),
            root_ang_vel_b=torch.zeros(2, 3), projected_gravity_b=g_up,
        )))
        c_scene.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'pyramid_stairs_inv': None, 'flat': None})),
            terrain_types=torch.tensor([0, 1]),
        )
        c_env = NS(
            num_envs=2, device=torch.device('cpu'), episode_length_buf=torch.tensor([1, 1]),
            scene=c_scene,
            command_manager=NS(get_command=lambda name: torch.tensor([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]])),
        )
        with patch.object(mdp.ManagerTermBase, '__init__', return_value=None):
            course = mdp.StairStraightCourse(NS(params={}), c_env)
        course.ref_yaw = torch.zeros(2)
        course.active_prev = torch.zeros(2, dtype=torch.bool)
        c_masks = {'pyramid_stairs_inv': torch.tensor([True, False]), 'flat': torch.tensor([False, True])}
        with patch.object(mdp, 'get_terrain_masks', return_value=c_masks):
            self.assertEqual(course(c_env).tolist(), [0.0, 0.0])
            c_env.episode_length_buf = torch.tensor([5, 5])
            c_scene['robot'].data.root_quat_w = quat_10
            out = course(c_env)
        self.assertGreater(float(out[0]), 0.03)
        self.assertEqual(float(out[1]), 0.0)

    def test_v053_power_cap_and_terrain_aware_roll_pitch_stability(self):
        class _MockScene(dict):
            pass

        # 1) total_power_cap_l2: zero below cap_w=550W (incl. regenerative negative power), quadratic above, bounded at max_penalty
        qd = torch.tensor([
            [5.0, -5.0, 2.0, 0.0],    # env 0: +100W + -100W (clamped 0) + +40W = 140W -> 0.0
            [10.0, 10.0, 10.0, 10.0], # env 1: 4*200 = 800W -> ((250/300)^2) = 0.6944
            [20.0, 20.0, 20.0, 20.0], # env 2: 4*800 = 3200W -> capped at 4.0
        ])
        tau = torch.tensor([
            [20.0, 20.0, 20.0, 0.0],
            [20.0, 20.0, 20.0, 20.0],
            [40.0, 40.0, 40.0, 40.0],
        ])
        p_env = NS(scene=_MockScene(robot=NS(data=NS(joint_vel=qd, applied_torque=tau))))
        cap = mdp.total_power_cap_l2(p_env, NS(name='robot', joint_ids=[0, 1, 2, 3]), cap_w=550.0, scale_w=300.0, max_penalty=4.0)
        self.assertAlmostEqual(float(cap[0]), 0.0, places=6)
        self.assertAlmostEqual(float(cap[1]), (250.0 / 300.0) ** 2, places=5)
        self.assertAlmostEqual(float(cap[2]), 4.0, places=6)

        # 2) excess_tilt_l2: level_pitch_deg=4 deg applies on flat/crossfall/boxes, while stairs/slopes stay free up to 42/-26 deg
        def _g_from_pr(pitch_deg, roll_deg):
            p, r = math.radians(pitch_deg), math.radians(roll_deg)
            return [math.sin(p), math.sin(r) * math.cos(p), -math.cos(p) * math.cos(r)]

        g = torch.tensor([
            _g_from_pr(10.0, 0.0),   # env 0: flat, 10 deg pitch -> penalized beyond 4 deg!
            _g_from_pr(10.0, 0.0),   # env 1: stairs_up, 10 deg pitch -> 0.0 (within 42 deg)!
            _g_from_pr(0.0, 6.0),    # env 2: flat, 6 deg roll -> 2.5x beyond 2 deg!
            _g_from_pr(0.0, -6.0),   # env 3: mirrored -6 deg roll -> exact mirror invariance!
        ])
        t_scene = _MockScene(robot=NS(data=NS(projected_gravity_b=g)))
        t_scene.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None, 'pyramid_stairs_inv': None})),
            terrain_types=torch.tensor([0, 1, 0, 0]),
        )
        t_env = NS(num_envs=4, device=torch.device('cpu'), scene=t_scene)
        masks = {
            'flat': torch.tensor([True, False, True, True]),
            'pyramid_stairs_inv': torch.tensor([False, True, False, False]),
        }
        with patch.object(mdp, 'get_terrain_masks', return_value=masks):
            tilt = mdp.excess_tilt_l2(
                t_env, max_pitch_deg=42.0, max_roll_deg=2.0, max_pitch_down_deg=26.0,
                pitch_down_scale=5.0, roll_scale=2.5, level_pitch_deg=4.0, level_pitch_scale=2.0,
                level_terrains=('flat',),
            )
        self.assertAlmostEqual(float(tilt[0]), 2.0 * math.radians(6.0) ** 2, places=4)
        self.assertAlmostEqual(float(tilt[1]), 0.0, places=6)
        self.assertAlmostEqual(float(tilt[2]), 2.5 * math.radians(4.0) ** 2, places=4)
        self.assertAlmostEqual(float(tilt[2]), float(tilt[3]), places=6)

    def test_v055_flat_turn_clearance_lat_slip_and_balanced_inward_wall(self):
        class _MockScene(dict):
            pass

        # 1) rough_swing_clearance_reward flat-turn/lateral branch: 0 on flat straight & crossfall,
        #    peaks at 7.5 cm on flat spot-yaw/lateral, penalizes low 3 cm scuffing, exact L/R mirror invariant.
        # Bodies: 0..3 thighs (z=0), 4..7 feet (z=-0.43 grounded, raised by lift when airborne).
        n = 5
        body_pos = torch.zeros(n, 8, 3)
        body_pos[:, 4:8, 2] = -0.43
        # Env 0: flat straight, FL+RR lifted 7.5cm (must stay 0.0!)
        body_pos[0, 5, 2] = -0.355; body_pos[0, 6, 2] = -0.355
        # Env 1: flat spot yaw +0.8, FL+RR lifted 7.5cm
        body_pos[1, 5, 2] = -0.355; body_pos[1, 6, 2] = -0.355
        # Env 2: flat slow lateral vy=+0.20, FR+RL lifted only 3.0cm
        body_pos[2, 4, 2] = -0.400; body_pos[2, 7, 2] = -0.400
        # Env 3: exact L/R mirror of Env 1 (wz=-0.8, FR+RL lifted 7.5cm)
        body_pos[3, 4, 2] = -0.355; body_pos[3, 7, 2] = -0.355
        # Env 4: crossfall with vy=+0.50, FL+RR lifted 7.5cm (must stay 0.0!)
        body_pos[4, 5, 2] = -0.355; body_pos[4, 6, 2] = -0.355

        forces = torch.zeros(n, 4, 3)
        for ei, gnd_ids in ((0, (0, 3)), (1, (0, 3)), (2, (1, 2)), (3, (1, 2)), (4, (0, 3))):
            for wi in gnd_ids:
                forces[ei, wi, 2] = 120.0
        q_id = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(n, -1)
        g_up = torch.tensor([0.0, 0.0, -1.0]).expand(n, -1)
        cmds = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.8],
            [0.0, 0.20, 0.0],
            [0.0, 0.0, -0.8],
            [0.0, 0.50, 0.0],
        ])
        sc = _MockScene(robot=NS(data=NS(
            body_pos_w=body_pos, root_quat_w=q_id, projected_gravity_b=NS(torch=g_up),
        )))
        sc.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w=forces, current_air_time=torch.full((n, 4), 0.12)))}
        sc.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None, 'crossfall': None})),
            terrain_types=torch.tensor([0, 0, 0, 0, 1]),
        )
        env = NS(num_envs=n, device=torch.device('cpu'), scene=sc, command_manager=NS(get_command=lambda _: cmds))
        masks = {
            'flat': torch.tensor([True, True, True, True, False]),
            'crossfall': torch.tensor([False, False, False, False, True]),
        }
        with patch.object(mdp, 'get_terrain_masks', return_value=masks):
            cl = mdp.rough_swing_clearance_reward(
                env, NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                NS(name='robot', body_ids=[0, 1, 2, 3]), NS(name='robot', body_ids=[4, 5, 6, 7]),
                smooth_terrains=('flat', 'crossfall'), tent_decay=True,
                max_air_s=0.28, max_down_pitch_deg=5.0,
                flat_turn_cmd_threshold=0.15, flat_turn_target_clearance_m=0.075, flat_turn_scale=1.5,
            )
        self.assertAlmostEqual(float(cl[0]), 0.0, places=6)
        self.assertAlmostEqual(float(cl[1]), 1.5 * 2.0 * 0.075, places=5)
        self.assertAlmostEqual(float(cl[2]), 1.5 * 2.0 * 0.030, places=5)
        self.assertAlmostEqual(float(cl[1]), float(cl[3]), places=6)
        self.assertAlmostEqual(float(cl[4]), 0.0, places=6)

        # 2) wheel_slip_and_overspin_l2 grounded lateral drag penalty: 0 inside 0.08 deadband & airborne,
        #    quadratic on grounded lateral drag, exact L/R mirror invariant.
        m = 4
        w_vel = torch.zeros(m, 4)
        v_foot = torch.zeros(m, 4, 3)
        f_lat = torch.zeros(m, 4, 3)
        # Env 0: all 4 grounded, small vy=0.04 < 0.08 -> 0.0
        f_lat[0, :, 2] = 120.0; v_foot[0, :, 1] = 0.04
        # Env 1: FR+RL grounded dragging sideways at +0.28 m/s (excess 0.20)
        f_lat[1, [0, 3], 2] = 120.0; v_foot[1, [0, 3], 1] = 0.28
        # Env 2: airborne wheels moving sideways at +0.40 m/s -> 0.0
        v_foot[2, :, 1] = 0.40
        # Env 3: exact L/R mirror of Env 1 (FL+RR grounded dragging at -0.28 m/s)
        f_lat[3, [1, 2], 2] = 120.0; v_foot[3, [1, 2], 1] = -0.28
        sc2 = _MockScene(robot=NS(data=NS(
            joint_vel=w_vel, body_lin_vel_w=v_foot, root_quat_w=torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(m, -1),
        )))
        sc2.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w=f_lat))}
        env2 = NS(num_envs=m, device=torch.device('cpu'), scene=sc2,
                  command_manager=NS(get_command=lambda _: torch.tensor([[0.0, 0.5, 0.0]] * m)))
        sl = mdp.wheel_slip_and_overspin_l2(
            env2, NS(name='robot', joint_ids=[0, 1, 2, 3]), NS(name='robot', body_ids=[0, 1, 2, 3]),
            NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
            gnd_lat_deadband=0.08, gnd_lat_scale=2.5,
        )
        self.assertAlmostEqual(float(sl[0]), 0.0, places=6)
        self.assertAlmostEqual(float(sl[1]), 2.0 * 2.5 * (0.20 ** 2), places=5)
        self.assertAlmostEqual(float(sl[2]), 0.0, places=6)
        self.assertAlmostEqual(float(sl[1]), float(sl[3]), places=6)

        # 3) v0.5.6: smooth-only grounded lateral drag exempts stairs (frees L9 Step 1-2 compliance)
        #    while still penalizing flat & crossfall scuffing with exact L/R symmetry.
        sc2.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None, 'pyramid_stairs_inv': None, 'crossfall': None})),
            terrain_types=torch.tensor([0, 0, 1, 2]),
        )
        v_foot3 = torch.zeros(m, 4, 3)
        f_lat3 = torch.zeros(m, 4, 3)
        # Env 0: flat dragging +0.32 (excess 0.20 beyond 0.12 deadband)
        f_lat3[0, [0, 3], 2] = 120.0; v_foot3[0, [0, 3], 1] = 0.32
        # Env 1: flat exact L/R mirror (-0.32)
        f_lat3[1, [1, 2], 2] = 120.0; v_foot3[1, [1, 2], 1] = -0.32
        # Env 2: pyramid_stairs_inv with lateral compliance +0.32 -> MUST be 0.0 (exempt!)
        f_lat3[2, [0, 3], 2] = 120.0; v_foot3[2, [0, 3], 1] = 0.32
        # Env 3: crossfall dragging +0.32 -> penalized identically to flat
        f_lat3[3, [0, 3], 2] = 120.0; v_foot3[3, [0, 3], 1] = 0.32
        sc2['robot'].data.body_lin_vel_w = v_foot3
        sc2.sensors['contact_forces'].data.net_normal_forces_w = f_lat3
        lat_masks = {
            'flat': torch.tensor([True, True, False, False]),
            'pyramid_stairs_inv': torch.tensor([False, False, True, False]),
            'crossfall': torch.tensor([False, False, False, True]),
        }
        with patch.object(mdp, 'get_terrain_masks', return_value=lat_masks):
            sl_smooth = mdp.wheel_slip_and_overspin_l2(
                env2, NS(name='robot', joint_ids=[0, 1, 2, 3]), NS(name='robot', body_ids=[0, 1, 2, 3]),
                NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                gnd_lat_deadband=0.12, gnd_lat_scale=1.5,
                gnd_lat_smooth_terrains=('flat', 'crossfall'),
            )
        expected_lat = 2.0 * 1.5 * (0.20 ** 2)
        self.assertAlmostEqual(float(sl_smooth[0]), expected_lat, places=5)
        self.assertAlmostEqual(float(sl_smooth[1]), expected_lat, places=5)
        self.assertAlmostEqual(float(sl_smooth[2]), 0.0, places=6)
        self.assertAlmostEqual(float(sl_smooth[3]), expected_lat, places=5)

    def test_v057_climb_nose_dip_smooth_hip_torque_and_stair_omni_freedom(self):
        class _MockScene(dict):
            pass

        # 1) terrain_aware_joint_torques_l2: penalizes smooth-straight hip torque (kills 20Nm stand/flat heat),
        #    leaves stairs 100% exempt, relaxes on lateral/yaw maneuvers, exact L/R mirror invariant.
        tau = torch.zeros(4, 12)
        tau[:, 0:4] = torch.tensor([
            [-5.0, 5.0, 20.0, -20.0],   # env 0: flat straight -> hip_sq = 850 * 2.0
            [ 5.0,-5.0,-20.0,  20.0],   # env 1: flat straight mirrored -> exact match
            [-5.0, 5.0, 20.0, -20.0],   # env 2: pyramid_stairs_inv -> hip term 0.0
            [-5.0, 5.0, 20.0, -20.0],   # env 3: flat lateral vy=0.5 -> hip term strongly relaxed
        ])
        tau[:, 4:12] = 10.0  # thigh+calf = 8 * 100 = 800 everywhere
        sc = _MockScene(robot=NS(data=NS(applied_torque=tau)))
        sc.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None, 'pyramid_stairs_inv': None})),
            terrain_types=torch.tensor([0, 0, 1, 0]),
        )
        cmds = torch.tensor([
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.0, 0.5, 0.0],
        ])
        env = NS(num_envs=4, device=torch.device('cpu'), scene=sc, command_manager=NS(get_command=lambda _: cmds))
        t_masks = {'flat': torch.tensor([True, True, False, True]), 'pyramid_stairs_inv': torch.tensor([False, False, True, False])}
        with patch.object(mdp, 'get_terrain_masks', return_value=t_masks):
            jt = mdp.terrain_aware_joint_torques_l2(
                env, NS(name='robot', joint_ids=list(range(4, 12))),
                hip_cfg=NS(name='robot', joint_ids=[0, 1, 2, 3]),
                smooth_hip_scale=2.0, smooth_terrains=('flat',), lateral_std=0.22,
            )
        self.assertAlmostEqual(float(jt[0]), 800.0 + 2.0 * 850.0, places=4)
        self.assertAlmostEqual(float(jt[0]), float(jt[1]), places=5)
        self.assertAlmostEqual(float(jt[2]), 800.0, places=4)
        self.assertLess(float(jt[3]), 820.0)

        # 2) excess_tilt_l2 climbing nose-dip guard: blocks +3.8 deg nose-down on pyramid_stairs_inv,
        #    stays 0.0 on -25 deg nose-up climb and +20 deg nose-down stairs_down.
        def _g_pr(p_deg, r_deg=0.0):
            p, r = math.radians(p_deg), math.radians(r_deg)
            return [math.sin(p), math.sin(r) * math.cos(p), -math.cos(p) * math.cos(r)]

        g = torch.tensor([_g_pr(3.8), _g_pr(-25.0), _g_pr(20.0)])
        sc_t = _MockScene(robot=NS(data=NS(projected_gravity_b=g)))
        sc_t.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'pyramid_stairs_inv': None, 'pyramid_stairs': None})),
            terrain_types=torch.tensor([0, 0, 1]),
        )
        env_t = NS(num_envs=3, device=torch.device('cpu'), scene=sc_t)
        c_masks = {'pyramid_stairs_inv': torch.tensor([True, True, False]), 'pyramid_stairs': torch.tensor([False, False, True])}
        with patch.object(mdp, 'get_terrain_masks', return_value=c_masks):
            tl = mdp.excess_tilt_l2(
                env_t, max_pitch_deg=42.0, max_roll_deg=1.5, max_pitch_down_deg=26.0,
                pitch_down_scale=5.0, roll_scale=4.5,
                climb_max_pitch_down_deg=1.0, climb_pitch_down_scale=8.0,
                climb_terrains=('pyramid_stairs_inv',),
            )
        self.assertAlmostEqual(float(tl[0]), 8.0 * math.radians(2.8) ** 2, places=4)
        self.assertAlmostEqual(float(tl[1]), 0.0, places=6)
        self.assertAlmostEqual(float(tl[2]), 0.0, places=6)

        # 3) hip_deviation_l1 wall_lateral_floor=0.15: 100% wall on straight, relaxed on vy=0.45 omni.
        jnames = ['fr_hip_joint', 'fl_hip_joint', 'rr_hip_joint', 'rl_hip_joint']
        def_q = torch.tensor([[-0.12, 0.12, 0.12, -0.12]])
        q_out = torch.tensor([[0.25, -0.25, 0.12, -0.12], [0.25, -0.25, 0.12, -0.12]])
        h_env = NS(
            num_envs=2, device=torch.device('cpu'),
            scene={'robot': NS(joint_names=jnames, data=NS(
                joint_pos=NS(torch=q_out), default_joint_pos=NS(torch=def_q.expand(2, -1))))},
            command_manager=NS(get_command=lambda _: torch.tensor([[0.8, 0.0, 0.0], [0.5, 0.45, 0.0]])),
        )
        hips = NS(name='robot', joint_ids=[0, 1, 2, 3])
        c_fixed = mdp.hip_deviation_l1(
            h_env, hips, straight_scale=4.0, lateral_std=0.22,
            outward_l1_scale=2.5, outward_l2_scale=20.0, over_inward_rad=0.175, over_inward_l2_scale=14.0,
            wall_lateral_floor=1.0,
        )
        c_omni = mdp.hip_deviation_l1(
            h_env, hips, straight_scale=4.0, lateral_std=0.22,
            outward_l1_scale=2.5, outward_l2_scale=20.0, over_inward_rad=0.175, over_inward_l2_scale=14.0,
            wall_lateral_floor=0.15,
        )
        self.assertAlmostEqual(float(c_omni[0]), float(c_fixed[0]), places=6)
        self.assertLess(float(c_omni[1]), float(c_fixed[1]) * 0.45)

        # 4) stair_wheel_lock_l2 reverse_yaw_scale=0.8: locks backroll on straight climb, frees inner wheels on Climb+Yaw.
        w_vel = torch.tensor([[-3.0, 3.0, -3.0, 3.0], [-3.0, 3.0, -3.0, 3.0]])  # v_rim = -0.3 m/s on all 4 wheels
        f_gnd = torch.zeros(2, 4, 3); f_gnd[:, :, 2] = 120.0
        sc_w = _MockScene(robot=NS(data=NS(joint_vel=w_vel)))
        sc_w.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w=f_gnd))}
        sc_w.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'pyramid_stairs_inv': None})),
            terrain_types=torch.tensor([0, 0]),
        )
        env_w = NS(
            num_envs=2, device=torch.device('cpu'), scene=sc_w,
            command_manager=NS(get_command=lambda _: torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.5]])),
        )
        with patch.object(mdp, 'get_terrain_masks', return_value={'pyramid_stairs_inv': torch.tensor([True, True])}):
            wl = mdp.stair_wheel_lock_l2(
                env_w, NS(name='robot', joint_ids=[0, 1, 2, 3]), NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                reverse_scale=5.0, reverse_deadband_mps=0.02, reverse_cmd_threshold=0.15, reverse_yaw_scale=0.8,
            )
        self.assertGreater(float(wl[0]), 1.0)
        self.assertAlmostEqual(float(wl[1]), 0.0, places=6)

    def test_v058_opposing_brake_hill_hold_and_reverse_stair_climb(self):
        class _MockScene(dict):
            pass

        # 1) terrain_aware_wheel_torques_l2: zero extra penalty on uphill forward thrust (+8 Nm),
        #    8x extra penalty on flat front-wheel opposing brake (-2 Nm while vx_cmd=+1.0), L/R mirror invariant.
        tau_w = torch.tensor([
            [ 8.0, -8.0,  8.0, -8.0],  # env 0: all 4 pushing forward (+8 Nm) on slope -> base 256 only
            [-2.0,  2.0,  3.0, -3.0],  # env 1: front braking (-2), rear pushing (+3) on flat -> base 26 + 8*(4+4)
            [-2.0,  2.0,  3.0, -3.0],  # env 2: exact mirror check on flat -> matches env 1
            [-2.0,  2.0,  3.0, -3.0],  # env 3: on stairs (exempt from opposing_brake) -> base 26 only
        ])
        vels_w = torch.tensor([[1.0, 0.0, 0.0]] * 4)
        cmds_w = torch.tensor([[1.0, 0.0, 0.0]] * 4)
        sc_w = _MockScene(robot=NS(data=NS(applied_torque=tau_w, root_lin_vel_b=vels_w)))
        sc_w.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None, 'pyramid_stairs_inv': None})),
            terrain_types=torch.tensor([0, 0, 0, 1]),
        )
        env_w = NS(num_envs=4, device=torch.device('cpu'), scene=sc_w, command_manager=NS(get_command=lambda _: cmds_w))
        wm = {'flat': torch.tensor([True, True, True, False]), 'pyramid_stairs_inv': torch.tensor([False, False, False, True])}
        with patch.object(mdp, 'get_terrain_masks', return_value=wm):
            wt = mdp.terrain_aware_wheel_torques_l2(
                env_w, NS(name='robot', joint_ids=[0, 1, 2, 3]),
                opposing_brake_scale=8.0, smooth_terrains=('flat',),
            )
        self.assertAlmostEqual(float(wt[0]), 256.0, places=4)
        self.assertAlmostEqual(float(wt[1]), 26.0 + 8.0 * 8.0, places=4)
        self.assertAlmostEqual(float(wt[1]), float(wt[2]), places=5)
        self.assertAlmostEqual(float(wt[3]), 26.0, places=4)

        # 2) velocity_stall_penalty: smooth_target_ratio=0.65 catches 55% ramp speed drop,
        #    and hold_drift_scale=2.0 catches backward creep during [0,0,0] hill-hold on stairs/slopes.
        cmds_h = torch.tensor([
            [1.0, 0.0, 0.0],  # env 0: flat at 0.55 m/s (< 0.65 smooth_target_ratio -> penalized!)
            [1.0, 0.0, 0.0],  # env 1: stair at 0.55 m/s (>= 0.50 stair target -> 0.0)
            [0.0, 0.0, 0.0],  # env 2: slope E-stop sliding -0.29 m/s -> hill-hold penalty!
            [0.0, 0.0, 0.0],  # env 3: slope E-stop locked at 0.02 m/s (<= 0.04 deadband) -> 0.0
        ])
        vels_h = torch.tensor([
            [ 0.55, 0.0, 0.0],
            [ 0.55, 0.0, 0.0],
            [-0.29, 0.0, 0.0],
            [-0.02, 0.0, 0.0],
        ])
        sc_h = _MockScene(robot=NS(data=NS(root_lin_vel_b=NS(torch=vels_h))))
        sc_h.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None, 'pyramid_stairs_inv': None})),
            terrain_types=torch.tensor([0, 1, 0, 0]),
        )
        env_h = NS(
            num_envs=4, device=torch.device('cpu'), scene=sc_h,
            command_manager=NS(get_command=lambda _: cmds_h),
            episode_length_buf=torch.full((4,), 50),
        )
        hm = {'flat': torch.tensor([True, False, True, True]), 'pyramid_stairs_inv': torch.tensor([False, True, False, False])}
        with patch.object(mdp, 'get_terrain_masks', return_value=hm):
            st = mdp.velocity_stall_penalty(
                env_h, target_ratio=0.50, smooth_target_ratio=0.65, smooth_terrains=('flat',),
                hold_drift_scale=2.0, hold_cmd_max=0.05, hold_deadband_mps=0.04, hold_terrains=('flat', 'pyramid_stairs_inv'),
            )
        self.assertGreater(float(st[0]), 0.10)
        self.assertAlmostEqual(float(st[1]), 0.0, places=6)
        self.assertAlmostEqual(float(st[2]), 1.5, places=5)  # clamped max_deficit
        self.assertAlmostEqual(float(st[3]), 0.0, places=6)

        # 3) excess_tilt_l2 reverse-climb symmetry: nose-down +20 deg on pyramid_stairs_inv is penalized
        #    when climbing FORWARD (vx=+0.7), but 0.0 when climbing in REVERSE (vx=-0.7)!
        def _g_p(p_deg):
            p = math.radians(p_deg)
            return [math.sin(p), 0.0, -math.cos(p)]

        g_rev = torch.tensor([_g_p(20.0), _g_p(20.0), _g_p(-5.0)])
        cmds_r = torch.tensor([[0.7, 0.0, 0.0], [-0.7, 0.0, 0.0], [-0.7, 0.0, 0.0]])
        sc_r = _MockScene(robot=NS(data=NS(projected_gravity_b=g_rev)))
        sc_r.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'pyramid_stairs_inv': None})),
            terrain_types=torch.tensor([0, 0, 0]),
        )
        env_r = NS(num_envs=3, device=torch.device('cpu'), scene=sc_r, command_manager=NS(get_command=lambda _: cmds_r))
        with patch.object(mdp, 'get_terrain_masks', return_value={'pyramid_stairs_inv': torch.tensor([True, True, True])}):
            tr = mdp.excess_tilt_l2(
                env_r, max_pitch_deg=42.0, max_roll_deg=1.5, max_pitch_down_deg=26.0, pitch_down_scale=5.0,
                roll_scale=4.5, climb_max_pitch_down_deg=1.0, climb_pitch_down_scale=8.0,
                climb_terrains=('pyramid_stairs_inv',), command_name='base_velocity',
            )
        self.assertGreater(float(tr[0]), 0.5)   # forward climb nose-dipping +20 deg -> heavily penalized
        self.assertAlmostEqual(float(tr[1]), 0.0, places=6)  # reverse climb nose-down +20 deg -> 100% FREE!
        self.assertGreater(float(tr[2]), 0.03)  # reverse climb tail-dipping -5 deg -> guarded!

    def test_v060_torque_wall_hip_thermal_wheel_power_and_hill_hold_lock(self):
        class _MockScene(dict):
            pass

        # 1) leg_torque_excess_l2: 0 below 80 Nm, quadratic above, L/R mirror invariant, clamped at 8.0.
        tau_leg = torch.tensor([
            [10.0, -10.0, 50.0, -50.0, 79.9, -79.9],     # env 0: all <= 80 Nm -> 0.0
            [ 0.0,   0.0, 120.0,  0.0,  0.0,   0.0],     # env 1: single 120 Nm slam -> ((40)/20)^2 = 4.0
            [ 0.0,   0.0,  0.0, -120.0, 0.0,   0.0],     # env 2: exact L/R mirror -> 4.0
            [120.0, -120.0, 120.0, -120.0, 0.0, 0.0],    # env 3: 4 joints at 120 Nm -> 16.0 clamped to 8.0
        ])
        env_t = NS(scene={'robot': NS(data=NS(applied_torque=tau_leg))})
        t_exc = mdp.leg_torque_excess_l2(
            env_t, NS(name='robot', joint_ids=list(range(6))),
            threshold_nm=80.0, scale_nm=20.0, max_penalty=8.0,
        )
        torch.testing.assert_close(t_exc, torch.tensor([0.0, 4.0, 4.0, 8.0]), atol=1e-5, rtol=0.0)

        # 2) terrain_aware_joint_torques_l2 stand_hip_scale + hip_deviation_l1/l2 smooth_deadband_rad:
        #    Standing on flat gets 25x hip torque relief & +-0.045 rad deadband; stairs get 0 extra relief & 0 deadband.
        tau_j = torch.zeros(3, 12)
        tau_j[:, :4] = 10.0  # 4 hips at 10 Nm -> sum(tau^2) = 400
        q_def = torch.tensor([[-0.12, 0.12, 0.12, -0.12]] * 3)
        q_rel = torch.tensor([[-0.085, 0.085, 0.085, -0.085]] * 3)  # relaxed 0.035 rad (< 0.045 deadband), symmetric!
        cmds_j = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        vels_j = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        sc_j = _MockScene(robot=NS(
            joint_names=['fr_hip_joint', 'fl_hip_joint', 'rr_hip_joint', 'rl_hip_joint'],
            data=NS(
                applied_torque=tau_j,
                root_lin_vel_b=vels_j,
                joint_pos=NS(torch=q_rel),
                default_joint_pos=NS(torch=q_def),
            ),
        ))
        sc_j.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None, 'pyramid_stairs_inv': None})),
            terrain_types=torch.tensor([0, 0, 1]),
        )
        env_j = NS(num_envs=3, device=torch.device('cpu'), scene=sc_j, command_manager=NS(get_command=lambda _: cmds_j))
        jm = {'flat': torch.tensor([True, True, False]), 'pyramid_stairs_inv': torch.tensor([False, False, True])}
        with patch.object(mdp, 'get_terrain_masks', return_value=jm):
            jt = mdp.terrain_aware_joint_torques_l2(
                env_j, NS(name='robot', joint_ids=list(range(4, 12))),
                hip_cfg=NS(name='robot', joint_ids=[0, 1, 2, 3]),
                smooth_hip_scale=12.0, stand_hip_scale=25.0, smooth_terrains=('flat',),
            )
            hl1 = mdp.hip_deviation_l1(
                env_j, NS(name='robot', joint_ids=[0, 1, 2, 3]),
                straight_scale=4.0, lateral_std=0.22,
                outward_l1_scale=2.5, outward_l2_scale=20.0, over_inward_rad=0.175, over_inward_l2_scale=14.0,
                smooth_deadband_rad=0.045, smooth_terrains=('flat',),
            )
            hl2 = mdp.hip_deviation_l2(
                env_j, NS(name='robot', joint_ids=[0, 1, 2, 3]),
                lateral_scale=0.12, sym_scale=1.0, lateral_std=0.22,
                smooth_deadband_rad=0.045, smooth_terrains=('flat',),
            )
        torch.testing.assert_close(jt, torch.tensor([25.0 * 400.0, 12.0 * 400.0, 0.0]), atol=1e-4, rtol=0.0)
        self.assertAlmostEqual(float(hl1[0]), 0.0, places=6)  # flat inside +-0.045 deadband -> 0!
        self.assertAlmostEqual(float(hl2[0]), 0.0, places=6)  # flat symmetric inside deadband -> 0!
        self.assertGreater(float(hl1[2]), 0.5)               # stair outside flat -> full anti-splay!
        self.assertGreater(float(hl2[2]), 0.004)             # stair outside flat -> full quadratic lock!

        # 3) terrain_aware_wheel_torques_l2: linear opposing-brake power kills flat wheel fight,
        #    while clean 4-wheel downhill gravity braking pays 0 opposing-power penalty, and standing wheel fight is taxed!
        #    URDF wheel signs (+1, -1, +1, -1). At vx=1.0, w_vel = (+10, -10, +10, -10) rad/s.
        w_vel = torch.tensor([
            [10.0, -10.0, 10.0, -10.0],  # env 0: flat cruise fighting (front drives +2Nm=+40W, rear brakes -2Nm=-40W)
            [10.0, -10.0, 10.0, -10.0],  # env 1: 30-deg downhill clean 4-wheel gravity braking (-4Nm all -> pos=0, fight=0!)
            [ 0.0,   0.0,  0.0,   0.0],  # env 2: flat standing wheel tug-of-war (+1,-1,-1,+1 Nm) -> stand_wheel_scale=15x
            [ 0.0,   0.0,  0.0,   0.0],  # env 3: 30-deg slope standing hill-hold (+5,-5,+5,-5 Nm) -> level_pitch=False -> 1x only
        ])
        tau_w = torch.tensor([
            [ 2.0, -2.0, -2.0,  2.0],
            [-4.0,  4.0, -4.0,  4.0],
            [ 1.0, -1.0, -1.0,  1.0],
            [ 5.0, -5.0,  5.0, -5.0],
        ])
        g_w = torch.tensor([
            [0.0, 0.0, -1.0],      # level flat
            [0.5, 0.0, -0.866],    # 30-deg nose-down downhill!
            [0.0, 0.0, -1.0],      # level flat
            [-0.5, 0.0, -0.866],   # 30-deg nose-up slope hill-hold
        ])
        vels_w = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        cmds_w = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        sc_w = _MockScene(robot=NS(data=NS(applied_torque=tau_w, joint_vel=w_vel, root_lin_vel_b=vels_w, projected_gravity_b=g_w)))
        sc_w.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None, 'hf_pyramid_slope': None})),
            terrain_types=torch.tensor([0, 1, 0, 1]),
        )
        env_w = NS(num_envs=4, device=torch.device('cpu'), scene=sc_w, command_manager=NS(get_command=lambda _: cmds_w))
        wm = {'flat': torch.tensor([True, False, True, False]), 'hf_pyramid_slope': torch.tensor([False, True, False, True])}
        with patch.object(mdp, 'get_terrain_masks', return_value=wm):
            wt = mdp.terrain_aware_wheel_torques_l2(
                env_w, NS(name='robot', joint_ids=[0, 1, 2, 3]),
                opposing_brake_scale=8.0, opposing_brake_power_scale=100.0, max_opposing_power_w=80.0,
                stand_wheel_scale=15.0, smooth_terrains=('flat', 'hf_pyramid_slope'),
            )
        # env 0: base 16 + quad 8*(4+4)=64 + linear power 100*(40W) = 4080
        self.assertAlmostEqual(float(wt[0]), 16.0 + 64.0 + 4000.0, places=3)
        # env 1: clean downhill braking -> base 64 only (ZERO opposing-brake penalty!)
        self.assertAlmostEqual(float(wt[1]), 64.0, places=3)
        # env 2: flat standing tug-of-war -> (1 + 15) * 4 = 64
        self.assertAlmostEqual(float(wt[2]), 64.0, places=3)
        # env 3: sloped standing hill-hold -> base 100 only (ZERO stand_wheel_scale conflict!)
        self.assertAlmostEqual(float(wt[3]), 100.0, places=3)

        # 4) stair_wheel_lock_l2 zero-cmd hill-hold wheel lock across slopes & stairs (both directions!).
        w_hh = torch.tensor([[3.0, -3.0, 3.0, -3.0], [-3.0, 3.0, -3.0, 3.0], [0.1, -0.1, 0.1, -0.1]])  # +0.3, -0.3, +0.01 m/s
        f_hh = torch.zeros(3, 4, 3); f_hh[:, :, 2] = 120.0
        sc_hh = _MockScene(robot=NS(data=NS(joint_vel=w_hh)))
        sc_hh.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w=f_hh))}
        sc_hh.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'hf_pyramid_slope_inv': None})),
            terrain_types=torch.tensor([0, 0, 0]),
        )
        env_hh = NS(
            num_envs=3, device=torch.device('cpu'), scene=sc_hh,
            command_manager=NS(get_command=lambda _: torch.zeros(3, 3)),
        )
        with patch.object(mdp, 'get_terrain_masks', return_value={'hf_pyramid_slope_inv': torch.tensor([True, True, True])}):
            hh = mdp.stair_wheel_lock_l2(
                env_hh, NS(name='robot', joint_ids=[0, 1, 2, 3]), NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                hill_hold_terrains=mdp.HILL_HOLD_TERRAINS, hill_hold_cmd_max=0.05,
                hill_hold_deadband_mps=0.02, hill_hold_scale=8.0,
            )
        # env 0 (+0.3 m/s) and env 1 (-0.3 m/s) both penalized symmetrically; env 2 (0.01 <= 0.02 deadband) -> 0!
        self.assertAlmostEqual(float(hh[0]), float(hh[1]), places=5)
        self.assertAlmostEqual(float(hh[0]), 4.0 * 8.0 * (0.28 ** 2), places=4)
        self.assertAlmostEqual(float(hh[2]), 0.0, places=6)

        # 5) v0.6.1 L1 + quadratic hill-hold lock delivers sharp anti-creep gradient at slow 0.08 m/s slide
        #    while staying exact 0 inside 8 mm/s deadband and symmetric in +/- directions.
        w_l1 = torch.tensor([[0.8, -0.8, 0.8, -0.8], [-0.8, 0.8, -0.8, 0.8], [0.05, -0.05, 0.05, -0.05]])
        sc_hh.robot = NS(data=NS(joint_vel=w_l1))
        sc_hh['robot'] = sc_hh.robot
        with patch.object(mdp, 'get_terrain_masks', return_value={'hf_pyramid_slope_inv': torch.tensor([True, True, True])}):
            hh_l1 = mdp.stair_wheel_lock_l2(
                env_hh, NS(name='robot', joint_ids=[0, 1, 2, 3]), NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                hill_hold_terrains=mdp.HILL_HOLD_TERRAINS, hill_hold_cmd_max=0.05,
                hill_hold_deadband_mps=0.008, hill_hold_scale=8.0, hill_hold_l1_scale=2.5,
            )
        err0 = 0.08 - 0.008
        self.assertAlmostEqual(float(hh_l1[0]), float(hh_l1[1]), places=5)
        self.assertAlmostEqual(float(hh_l1[0]), 4.0 * (8.0 * err0 ** 2 + 2.5 * err0), places=5)
        self.assertAlmostEqual(float(hh_l1[2]), 0.0, places=6)

        # 6) v0.6.3 102 Nm threshold clears +12 kg heavy climbs while preserving full -6.0 slam wall at 120 Nm.
        tau_102 = torch.tensor([[95.0, 102.0], [120.0, 0.0]])
        env_t102 = NS(scene={'robot': NS(data=NS(applied_torque=tau_102))})
        ex_102 = mdp.leg_torque_excess_l2(
            env_t102, NS(name='robot', joint_ids=[0, 1]),
            threshold_nm=FRESH_LEG_TORQUE_EXCESS_THRESHOLD_NM,
            scale_nm=FRESH_LEG_TORQUE_EXCESS_SCALE_NM,
        )
        self.assertAlmostEqual(float(ex_102[0]), 0.0, places=6)
        self.assertAlmostEqual(float(ex_102[1]), 4.0, places=5)

    def test_v064_climb_height_clearance_boost_strictly_on_nonflat_stairs_up(self):
        opts = HeightOptions(
            target_height=0.430, tolerance=0.020, max_reference_speed=2.0, max_reference_lag=0.15,
            l1_scale=0.10, climb_target_boost_m=0.025, climb_upper_tolerance_m=0.025, climb_min_ptp_m=0.03,
        )
        # 4 envs: 0=stairs_up non-flat at 0.48 m (inside [0.435,0.500] -> 0),
        # 1=stairs_up non-flat sagging to 0.415 m (below 0.435 -> penalized!),
        # 2=flat at 0.48 m (above 0.450 -> penalized!),
        # 3=stairs_up local-flat landing at 0.48 m (ptp=0 -> locked at 0.430 -> penalized!).
        ref = mdp.HeightReference(4, 'cpu', torch.float32, 0.02, opts)
        base_z = torch.tensor([0.480, 0.415, 0.480, 0.480])
        hits_z = torch.zeros(4, 4)
        climb_mask = torch.tensor([True, True, False, False])
        c = ref.step(base_z, hits_z, climb_mask=climb_mask)
        self.assertAlmostEqual(float(c[0]), 0.0, places=6)
        self.assertGreater(float(c[1]), 0.0)
        self.assertGreater(float(c[2]), 0.0)
        self.assertAlmostEqual(float(c[2]), float(c[3]), places=6)
        # CroppedGroundHeight gates climb_mask by STAIRS_UP_TERRAINS & footprint ptp > 0.03 m.
        ray_starts = torch.tensor([[[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]]]).repeat(4, 1, 1)
        ray_hits = torch.zeros(4, 2, 3)
        ray_hits[0, 1, 2] = 0.22  # non-flat stairs_up (ptp=0.22 > 0.03)
        ray_hits[1, 1, 2] = 0.22  # non-flat stairs_down (ptp=0.22, NOT stairs_up)
        ray_hits[2, 1, 2] = 0.00  # local-flat stairs_up landing (ptp=0.00 <= 0.03)
        ray_hits[3, 1, 2] = 0.00  # flat
        sensor = NS(
            cfg=NS(ray_alignment='yaw', update_period=0.02, pattern_cfg=NS(resolution=0.1)),
            ray_starts=NS(torch=ray_starts),
            data=NS(ray_hits_w=NS(torch=ray_hits)),
        )
        root_pos = torch.tensor([[0.0, 0.0, 0.590], [0.0, 0.0, 0.590], [0.0, 0.0, 0.480], [0.0, 0.0, 0.480]])
        class _Scene(dict):
            pass
        scene = _Scene(robot=NS(data=NS(root_pos_w=NS(torch=root_pos))))
        scene.sensors = {'scanner': sensor}
        scene.terrain = NS(
            terrain_types=torch.zeros(4, dtype=torch.long),
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'pyramid_stairs_inv': None})),
        )
        env = NS(num_envs=4, device='cpu', step_dt=0.02, scene=scene)
        term_cfg = NS(params={
            'options': opts,
            'asset_cfg': NS(name='robot'),
            'sensor_cfg': NS(name='scanner'),
            'x_range': (-0.5, 0.5),
            'y_range': (-0.5, 0.5),
        })
        term = mdp.CroppedGroundHeight(term_cfg, env)
        masks = {
            'pyramid_stairs_inv': torch.tensor([True, False, True, False]),
            'pyramid_stairs': torch.tensor([False, True, False, False]),
            'flat': torch.tensor([False, False, False, True]),
        }
        with patch.object(mdp, 'get_terrain_masks', return_value=masks):
            out = term(env, **term_cfg.params)
        # Env 0: mean hit z=0.11, base_z=0.59 -> rel=0.48 in [0.435,0.500] -> 0.0!
        # Env 1: stairs_down at same rel=0.48 -> penalized (>0)!
        # Env 2 & 3: flat/landing at rel=0.48 -> penalized identically (>0)!
        self.assertAlmostEqual(float(out[0]), 0.0, places=6)
        self.assertGreater(float(out[1]), 0.0)
        self.assertGreater(float(out[2]), 0.0)
        self.assertAlmostEqual(float(out[2]), float(out[3]), places=6)

    def test_v065_crossfall_airborne_lock_and_continuous_height_target(self):
        from thunder_lab3.tasks.thunder.config import (
            FRESH_HEIGHT_CLIMB_BOOST_M,
            FRESH_HEIGHT_CLIMB_UPPER_TOL_M,
            STAIR_STRAIGHT_WZ_L2_SCALE,
        )
        self.assertAlmostEqual(FRESH_HEIGHT_CLIMB_BOOST_M, 0.0, places=6)
        self.assertAlmostEqual(FRESH_HEIGHT_CLIMB_UPPER_TOL_M, 0.035, places=6)
        self.assertAlmostEqual(STAIR_STRAIGHT_WZ_L2_SCALE, 1.8, places=6)

        # Crossfall must keep 2.5x 4-wheel planted penalty BOTH when driving straight AND when turning/strafing,
        # and must not activate rough_trot_gait_reward on turns (prevents hanging downhill wheel -> +14 deg yaw).
        class _Scene(dict):
            pass
        wforces = torch.zeros(3, 4, 3)
        wforces[:, :, 2] = 100.0
        wforces[:, [1, 2], :] = 0.0  # 2 airborne wheels
        wcmds = torch.tensor([[1.0, 0.0, 0.0], [0.8, 0.0, 0.8], [0.0, 0.5, 0.0]])
        masks_cf = {
            'flat': torch.tensor([False, False, False]),
            'crossfall': torch.tensor([True, True, True]),
        }
        sc = _Scene()
        sc.terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'crossfall': None})),
                        terrain_types=torch.zeros(3, dtype=torch.long))
        sc.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w=NS(torch=wforces)))}
        env_cf = NS(scene=sc, num_envs=3, device='cpu', command_manager=NS(get_command=lambda _: wcmds))
        with patch.object(mdp, 'get_terrain_masks', return_value=masks_cf):
            sv = mdp.smooth_wheel_airborne_penalty(
                env_cf, NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                smooth_terrains=mdp.SMOOTH_ROLLING_TERRAINS + mdp.CROSSFALL_TERRAINS,
                flat_turn_scale=0.0, flat_turn_multi_scale=0.0, flat_lateral_scale=0.0,
                turn_cmd_threshold=0.15, slope_scale=2.5,
            )
            tr = mdp.rough_trot_gait_reward(
                env_cf, NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                smooth_terrains=mdp.SMOOTH_ROLLING_TERRAINS + mdp.CROSSFALL_TERRAINS,
                flat_turn_cmd_threshold=0.15,
            )
        torch.testing.assert_close(sv, torch.tensor([5.0, 5.0, 5.0]), atol=1e-6, rtol=0.)
        torch.testing.assert_close(tr, torch.tensor([0.0, 0.0, 0.0]), atol=1e-6, rtol=0.)

    def test_v066_obstacle_straight_course_cross_track_and_mirror_invariance(self):
        from thunder_lab3.tasks.thunder.config import (
            MIRROR_LOSS_COEF,
            STAIR_STRAIGHT_COURSE_TERRAINS,
            STAIR_STRAIGHT_LAT_DEADBAND_M,
            STAIR_STRAIGHT_LAT_L1_SCALE,
            STAIR_STRAIGHT_LAT_L2_SCALE,
            STAIR_STRAIGHT_VY_L2_SCALE,
            STAIR_STRAIGHT_WZ_L2_SCALE,
        )
        self.assertAlmostEqual(MIRROR_LOSS_COEF, 8.0, places=6)
        self.assertAlmostEqual(STAIR_STRAIGHT_VY_L2_SCALE, 1.0, places=6)
        self.assertAlmostEqual(STAIR_STRAIGHT_WZ_L2_SCALE, 1.8, places=6)
        self.assertAlmostEqual(STAIR_STRAIGHT_LAT_DEADBAND_M, 0.03, places=6)
        self.assertAlmostEqual(STAIR_STRAIGHT_LAT_L2_SCALE, 0.0, places=6)
        self.assertAlmostEqual(STAIR_STRAIGHT_LAT_L1_SCALE, 0.0, places=6)
        for name in ('offset_pavers', 'deep_trench', 'skew_threshold', 'split_curb_rubble', 'boxes', 'random_rough', 'wave'):
            self.assertIn(name, STAIR_STRAIGHT_COURSE_TERRAINS)
        self.assertIn('offset_pavers', mdp.ORTHO_STEP_TERRAINS)
        self.assertIn('offset_pavers', mdp.LEVEL_PITCH_TERRAINS)
        self.assertIn('offset_pavers', mdp.CLIMBING_OBSTACLE_TERRAINS)

        class _Scene(dict):
            pass

        # Envs: 0=offset_pavers (+0.25m left drift), 1=offset_pavers (-0.25m right drift, exact mirror!),
        #       2=deep_trench (+0.02m within 3cm deadband -> 0.0), 3=off_course_test (+0.50m drift -> 0.0 off course)
        q0 = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 4)
        g_up = torch.tensor([[0.0, 0.0, -1.0]] * 4)
        pos0 = torch.tensor([[1.0, 0.0, 0.43], [1.0, 0.0, 0.43], [1.0, 0.0, 0.43], [1.0, 0.0, 0.43]])
        sc = _Scene(robot=NS(data=NS(
            root_quat_w=q0, root_pos_w=pos0.clone(),
            root_lin_vel_b=torch.zeros(4, 3), root_ang_vel_b=torch.zeros(4, 3),
            projected_gravity_b=g_up,
        )))
        sc.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={
                'offset_pavers': None, 'deep_trench': None, 'off_course_test': None,
            })),
            terrain_types=torch.tensor([0, 0, 1, 2]),
        )
        cmd_box = [torch.tensor([[0.85, 0.0, 0.0]] * 4)]
        env_c = NS(
            num_envs=4, device=torch.device('cpu'), episode_length_buf=torch.tensor([1, 1, 1, 1]),
            scene=sc, command_manager=NS(get_command=lambda name: cmd_box[0]),
        )
        with patch.object(mdp.ManagerTermBase, '__init__', return_value=None):
            course = mdp.StairStraightCourse(NS(params={}), env_c)
        course.ref_yaw = torch.zeros(4)
        course.ref_pos_xy = torch.zeros(4, 2)
        course.prev_vx_sign = torch.zeros(4)
        course.active_prev = torch.zeros(4, dtype=torch.bool)
        masks = {
            'offset_pavers': torch.tensor([True, True, False, False]),
            'deep_trench': torch.tensor([False, False, True, False]),
            'off_course_test': torch.tensor([False, False, False, True]),
        }
        kw = dict(
            terrains=STAIR_STRAIGHT_COURSE_TERRAINS,
            vy_l2_scale=STAIR_STRAIGHT_VY_L2_SCALE,
            wz_l2_scale=STAIR_STRAIGHT_WZ_L2_SCALE,
            lat_deadband_m=STAIR_STRAIGHT_LAT_DEADBAND_M,
            lat_l2_scale=8.0,
            lat_l1_scale=1.5,
        )
        with patch.object(mdp, 'get_terrain_masks', return_value=masks):
            # Step 1: anchor ref_pos_xy & ref_yaw -> zero cost
            self.assertEqual(course(env_c, **kw).tolist(), [0.0, 0.0, 0.0, 0.0])
            # Step 10: env 0 drifts +0.25m left, env 1 drifts -0.25m right, env 2 +0.02m (deadband), env 3 flat
            env_c.episode_length_buf = torch.tensor([10, 10, 10, 10])
            sc['robot'].data.root_pos_w = torch.tensor([
                [2.5, +0.25, 0.43],
                [2.5, -0.25, 0.43],
                [2.5, +0.02, 0.43],
                [2.5, +0.50, 0.43],
            ])
            out = course(env_c, **kw)
            expected_lat = 8.0 * (0.22 ** 2) + 1.5 * 0.22
            self.assertAlmostEqual(float(out[0]), expected_lat, places=5)
            self.assertAlmostEqual(float(out[0]), float(out[1]), places=6)  # exact L/R mirror invariance
            self.assertAlmostEqual(float(out[2]), 0.0, places=6)            # within 3 cm deadband
            self.assertAlmostEqual(float(out[3]), 0.0, places=6)            # flat stays zero
            # Step 11: sign flip to reverse re-anchors cleanly without jump
            cmd_box[0] = torch.tensor([[-0.60, 0.0, 0.0]] * 4)
            out_rev = course(env_c, **kw)
            self.assertEqual(out_rev.tolist(), [0.0, 0.0, 0.0, 0.0])

    def test_v070_climb_power_relief_and_maneuver_asymmetric_roll_guards(self):
        from thunder_lab3.tasks.thunder.config import (
            FRESH_ANG_VEL_Z_ERR_L2_WEIGHT,
            FRESH_ASYMMETRIC_MAX_ROLL_DEG,
            FRESH_HEIGHT_CLIMB_NOSE_MARGIN_M,
            FRESH_MANEUVER_MAX_ROLL_DEG,
            FRESH_STAIR_WHEEL_LOCK_DEADBAND_MPS,
            FRESH_TOTAL_POWER_CAP_CLIMB_W,
            FRESH_TOTAL_POWER_CAP_W,
            FRESH_TRACK_ANG_VEL_Z_WEIGHT,
            FRESH_TRACK_LIN_VEL_XY_SMOOTH_STD,
            FRESH_TRACK_LIN_VEL_XY_STD,
            FRESH_TRACK_LIN_VEL_XY_WEIGHT,
            FRESH_VELOCITY_STALL_SMOOTH_TARGET_RATIO,
            FRESH_VELOCITY_STALL_TARGET_RATIO,
            FRESH_WHEEL_GND_LAT_DEADBAND,
            FRESH_WHEEL_GND_LAT_MANEUVER_DEADBAND,
            RAMP_STAIR_SEAM_HALF_Y_M,
            RAMP_STAIR_SEAM_SPAWN_PROB,
            STAIR_OMNI_CMD_PROB,
            STAIR_STRAIGHT_CMD_PROB,
            STAIR_STRAIGHT_FIRM_TERRAINS,
            STAIR_STRAIGHT_FIRM_VY_L2_SCALE,
            STAIR_STRAIGHT_FIRM_WZ_L2_SCALE,
            STAIR_UP_COMMAND_RANGES,
            STAIR_UP_REVERSE_CLIMB_PROB,
            STAIR_UP_REVERSE_MAX_LEVEL,
        )
        self.assertAlmostEqual(FRESH_TRACK_LIN_VEL_XY_WEIGHT, 3.5, places=6)
        self.assertAlmostEqual(FRESH_TRACK_LIN_VEL_XY_STD, 0.50, places=6)
        self.assertAlmostEqual(FRESH_TRACK_LIN_VEL_XY_SMOOTH_STD, 0.30, places=6)
        self.assertAlmostEqual(FRESH_TRACK_ANG_VEL_Z_WEIGHT, 1.5, places=6)
        self.assertAlmostEqual(FRESH_ANG_VEL_Z_ERR_L2_WEIGHT, -0.5, places=6)
        self.assertAlmostEqual(FRESH_VELOCITY_STALL_TARGET_RATIO, 0.50, places=6)
        self.assertAlmostEqual(FRESH_VELOCITY_STALL_SMOOTH_TARGET_RATIO, 0.75, places=6)
        self.assertAlmostEqual(FRESH_TOTAL_POWER_CAP_W, 450.0, places=6)
        self.assertAlmostEqual(FRESH_TOTAL_POWER_CAP_CLIMB_W, 620.0, places=6)
        self.assertAlmostEqual(FRESH_STAIR_WHEEL_LOCK_DEADBAND_MPS, 0.85, places=6)
        self.assertAlmostEqual(FRESH_MANEUVER_MAX_ROLL_DEG, 5.0, places=6)
        self.assertAlmostEqual(FRESH_ASYMMETRIC_MAX_ROLL_DEG, 14.0, places=6)
        self.assertAlmostEqual(FRESH_WHEEL_GND_LAT_DEADBAND, 0.12, places=6)
        self.assertAlmostEqual(FRESH_WHEEL_GND_LAT_MANEUVER_DEADBAND, 0.22, places=6)
        self.assertAlmostEqual(STAIR_STRAIGHT_CMD_PROB, 0.45, places=6)
        self.assertAlmostEqual(STAIR_OMNI_CMD_PROB, 0.22, places=6)
        self.assertEqual(STAIR_UP_REVERSE_MAX_LEVEL, 6)
        self.assertAlmostEqual(STAIR_UP_REVERSE_CLIMB_PROB, 0.20, places=6)
        self.assertEqual(STAIR_UP_COMMAND_RANGES["lin_vel_x"], (-0.75, 1.50))
        self.assertAlmostEqual(FRESH_HEIGHT_CLIMB_NOSE_MARGIN_M, 0.0, places=6)
        self.assertAlmostEqual(RAMP_STAIR_SEAM_SPAWN_PROB, 0.50, places=6)
        self.assertAlmostEqual(RAMP_STAIR_SEAM_HALF_Y_M, 0.10, places=6)
        self.assertAlmostEqual(STAIR_STRAIGHT_FIRM_WZ_L2_SCALE, 2.1, places=6)
        self.assertAlmostEqual(STAIR_STRAIGHT_FIRM_VY_L2_SCALE, 1.15, places=6)
        self.assertIn('offset_pavers', STAIR_STRAIGHT_FIRM_TERRAINS)
        self.assertIn('slope_bridge', STAIR_STRAIGHT_FIRM_TERRAINS)
        self.assertNotIn('pyramid_stairs_inv', STAIR_STRAIGHT_FIRM_TERRAINS)

        class _Scene(dict):
            pass

        # 1) total_power_cap_l2: 600 W positive mechanical power is penalized on flat & stairs_down,
        #    but 0.0 on stairs_up & slope_up (climb_cap_w=650 W).
        sc_p = _Scene(robot=NS(data=NS(
            joint_vel=torch.full((4, 2), 6.0),
            applied_torque=torch.full((4, 2), 50.0),  # 2 * 6 * 50 = 600 W
        )))
        sc_p.terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={
            'flat': None, 'pyramid_stairs': None, 'pyramid_stairs_inv': None, 'hf_pyramid_slope_inv': None,
        })), terrain_types=torch.tensor([0, 1, 2, 3]))
        env_p = NS(num_envs=4, device=torch.device('cpu'), scene=sc_p)
        p_masks = {
            'flat': torch.tensor([True, False, False, False]),
            'pyramid_stairs': torch.tensor([False, True, False, False]),
            'pyramid_stairs_inv': torch.tensor([False, False, True, False]),
            'hf_pyramid_slope_inv': torch.tensor([False, False, False, True]),
        }
        with patch.object(mdp, 'get_terrain_masks', return_value=p_masks):
            p_out = mdp.total_power_cap_l2(
                env_p, NS(name='robot', joint_ids=[0, 1]),
                cap_w=450.0, scale_w=200.0, max_penalty=4.0,
                climb_cap_w=650.0, climb_terrains=mdp.UPHILL_POWER_TERRAINS,
            )
        self.assertAlmostEqual(float(p_out[0]), (150.0 / 200.0) ** 2, places=6)
        self.assertAlmostEqual(float(p_out[1]), (150.0 / 200.0) ** 2, places=6)
        self.assertAlmostEqual(float(p_out[2]), 0.0, places=6)
        self.assertAlmostEqual(float(p_out[3]), 0.0, places=6)

        # 2) excess_tilt_l2 maneuver + asymmetric roll relaxation & exact L/R mirror invariance:
        #    Env 0: flat straight @ +4 deg roll -> penalized (>1.5 deg)
        #    Env 1: flat lateral vy=+0.5 @ +4 deg roll -> 0.0 (<=5.0 deg maneuver deadband)
        #    Env 2: flat lateral vy=-0.5 @ -4 deg roll -> 0.0 (exact L/R mirror)
        #    Env 3: ramp_stair_split_up straight @ +7 deg roll -> 0.0 (<=8.0 deg asymmetric deadband)
        #    Env 4: crossfall straight @ +7 deg roll -> penalized (>1.5 deg; crossfall stays razor-flat!)
        def _g_roll(deg):
            r = math.radians(deg)
            return [0.0, math.sin(r), -math.cos(r)]
        sc_r = _Scene(robot=NS(data=NS(
            projected_gravity_b=torch.tensor([
                _g_roll(+4.0), _g_roll(+4.0), _g_roll(-4.0), _g_roll(+7.0), _g_roll(+7.0),
            ], dtype=torch.float32),
        )))
        sc_r.terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={
            'flat': None, 'ramp_stair_split_up': None, 'crossfall': None,
        })), terrain_types=torch.tensor([0, 0, 0, 1, 2]))
        cmds_r = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, +0.5, 0.0],
            [0.0, -0.5, 0.0],
            [0.7, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ])
        env_r = NS(num_envs=5, device=torch.device('cpu'), scene=sc_r, command_manager=NS(get_command=lambda _: cmds_r))
        r_masks = {
            'flat': torch.tensor([True, True, True, False, False]),
            'ramp_stair_split_up': torch.tensor([False, False, False, True, False]),
            'crossfall': torch.tensor([False, False, False, False, True]),
        }
        with patch.object(mdp, 'get_terrain_masks', return_value=r_masks):
            r_out = mdp.excess_tilt_l2(
                env_r, max_pitch_deg=42.0, max_roll_deg=1.5, roll_scale=4.5,
                command_name='base_velocity',
                maneuver_max_roll_deg=5.0, maneuver_cmd_threshold=0.15,
                asymmetric_max_roll_deg=8.0, asymmetric_terrains=mdp.ASYMMETRIC_SPLIT_TERRAINS,
            )
        self.assertGreater(float(r_out[0]), 0.0)
        self.assertAlmostEqual(float(r_out[1]), 0.0, places=6)
        self.assertAlmostEqual(float(r_out[2]), 0.0, places=6)
        self.assertAlmostEqual(float(r_out[3]), 0.0, places=6)
        self.assertGreater(float(r_out[4]), 0.0)

    def test_v072_decoupled_wheel_lat_deadband_and_mirror_invariance(self):
        # Env 0: straight on crossfall with |v_foot_y|=0.18 m/s -> penalized (>0.10 m/s tight straight deadband)
        # Env 1: active lateral vy=+0.50 on flat with v_foot_y=+0.18 m/s -> 0.0 (<=0.22 m/s maneuver deadband)
        # Env 2: active lateral vy=-0.50 on flat with v_foot_y=-0.18 m/s -> 0.0 (exact L/R mirror)
        # Env 3: active lateral vy=+0.50 on flat with v_foot_y=+0.32 m/s -> penalized (>0.22 m/s)
        # Env 4: active lateral vy=-0.50 on flat with v_foot_y=-0.32 m/s -> exact L/R mirror of Env 3
        class _Scene(dict):
            pass
        v_foot_w = torch.zeros(5, 4, 3)
        v_foot_w[0, :, 1] = +0.18
        v_foot_w[1, :, 1] = +0.18
        v_foot_w[2, :, 1] = -0.18
        v_foot_w[3, :, 1] = +0.32
        v_foot_w[4, :, 1] = -0.32
        q_id = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 5)
        wforces = torch.zeros(5, 4, 3)
        wforces[:, :, 2] = 100.0
        sc = _Scene(robot=NS(data=NS(
            joint_vel=torch.zeros(5, 4),
            body_lin_vel_w=v_foot_w,
            root_quat_w=q_id,
        )))
        sc.terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={
            'crossfall': None, 'flat': None,
        })), terrain_types=torch.tensor([0, 1, 1, 1, 1]))
        sc.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w=NS(torch=wforces)))}
        cmds = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, +0.5, 0.0],
            [0.0, -0.5, 0.0],
            [0.0, +0.5, 0.0],
            [0.0, -0.5, 0.0],
        ])
        env_w = NS(num_envs=5, device=torch.device('cpu'), scene=sc, command_manager=NS(get_command=lambda _: cmds))
        w_masks = {
            'crossfall': torch.tensor([True, False, False, False, False]),
            'flat': torch.tensor([False, True, True, True, True]),
        }
        with patch.object(mdp, 'get_terrain_masks', return_value=w_masks):
            out = mdp.wheel_slip_and_overspin_l2(
                env_w,
                NS(name='robot', joint_ids=[0, 1, 2, 3]),
                NS(name='robot', body_ids=[0, 1, 2, 3]),
                NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                gnd_slip_deadband=0.15,
                gnd_lat_deadband=0.10,
                gnd_lat_maneuver_deadband=0.22,
                gnd_lat_maneuver_cmd_threshold=0.15,
                gnd_lat_scale=1.5,
                gnd_lat_smooth_terrains=mdp.SMOOTH_ROLLING_TERRAINS + mdp.CROSSFALL_TERRAINS,
            )
        self.assertAlmostEqual(float(out[0]), 4.0 * 1.5 * (0.08 ** 2), places=5)
        self.assertAlmostEqual(float(out[1]), 0.0, places=6)
        self.assertAlmostEqual(float(out[2]), 0.0, places=6)
        self.assertAlmostEqual(float(out[3]), 4.0 * 1.5 * (0.10 ** 2), places=5)
        self.assertAlmostEqual(float(out[3]), float(out[4]), places=6)

    def test_v073_decoupled_track_firm_course_nose_floor_and_split_seam(self):
        from thunder_lab3.tasks.thunder.config import (
            FRESH_HEIGHT_CLIMB_NOSE_MARGIN_M,
            RAMP_STAIR_SEAM_HALF_Y_M,
            RAMP_STAIR_SEAM_SPAWN_PROB,
            STAIR_STRAIGHT_COURSE_TERRAINS,
            STAIR_STRAIGHT_FIRM_TERRAINS,
            STAIR_STRAIGHT_FIRM_VY_L2_SCALE,
            STAIR_STRAIGHT_FIRM_WZ_L2_SCALE,
            STAIR_STRAIGHT_VY_L2_SCALE,
            STAIR_STRAIGHT_WZ_L2_SCALE,
        )

        class _Scene(dict):
            pass

        # 1) Decoupled intended_track_lin_vel_xy_exp: flat/crossfall uses smooth_std=0.40 while stairs/trench keep std=0.50
        #    and exact L/R mirror invariance holds for +-vy.
        cmds = torch.tensor([
            [-1.0, 0.0, 0.0],   # 0: flat reverse
            [0.8, 0.0, 0.0],    # 1: stairs_up
            [0.8, 0.0, 0.0],    # 2: deep_trench
            [0.0, +0.5, 0.0],   # 3: flat lateral +y
            [0.0, -0.5, 0.0],   # 4: flat lateral -y (mirror of 3)
        ])
        vels = torch.tensor([
            [-0.7, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, +0.2, 0.0],
            [0.0, -0.2, 0.0],
        ])
        sc_t = _Scene(robot=NS(data=NS(root_lin_vel_b=NS(torch=vels))))
        sc_t.terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={
            'flat': None, 'pyramid_stairs_inv': None, 'deep_trench': None,
        })), terrain_types=torch.tensor([0, 1, 2, 0, 0]))
        env_t = NS(num_envs=5, device=torch.device('cpu'), scene=sc_t,
                   command_manager=NS(get_command=lambda _: cmds, get_term=lambda _: None))
        t_masks = {
            'flat': torch.tensor([True, False, False, True, True]),
            'pyramid_stairs_inv': torch.tensor([False, True, False, False, False]),
            'deep_trench': torch.tensor([False, False, True, False, False]),
        }
        with patch.object(mdp, 'get_terrain_masks', return_value=t_masks):
            trk = mdp.intended_track_lin_vel_xy_exp(
                env_t, std=0.50, smooth_std=0.40,
                smooth_terrains=mdp.SMOOTH_ROLLING_TERRAINS + mdp.CROSSFALL_TERRAINS,
            )
        self.assertAlmostEqual(float(trk[0]), math.exp(-0.09 / 0.16), places=6)
        self.assertAlmostEqual(float(trk[1]), math.exp(-0.09 / 0.25), places=6)
        self.assertAlmostEqual(float(trk[1]), float(trk[2]), places=6)
        self.assertLess(float(trk[0]), float(trk[1]))  # sharper gradient on flat than stairs!
        self.assertAlmostEqual(float(trk[3]), float(trk[4]), places=6)  # exact L/R mirror

        # 2) Terrain-isolated StairStraightCourse: firm_terrains (offset_pavers/crossfall) use (3.2, 1.8)
        #    while pyramid_stairs_inv & deep_trench stay at calm v0.6.7 (1.8, 1.0), mirror-invariant.
        q0 = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 4)
        g_up = torch.tensor([[0.0, 0.0, -1.0]] * 4)
        sc_c = _Scene(robot=NS(data=NS(
            root_quat_w=q0,
            root_lin_vel_b=torch.tensor([[0.8, +0.2, 0.0], [0.8, -0.2, 0.0], [0.8, +0.2, 0.0], [0.8, +0.2, 0.0]]),
            root_ang_vel_b=torch.tensor([[0.0, 0.0, +0.5], [0.0, 0.0, -0.5], [0.0, 0.0, +0.5], [0.0, 0.0, +0.5]]),
            projected_gravity_b=g_up,
        )))
        sc_c.terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={
            'offset_pavers': None, 'pyramid_stairs_inv': None, 'deep_trench': None,
        })), terrain_types=torch.tensor([0, 0, 1, 2]))
        env_c = NS(num_envs=4, device=torch.device('cpu'), episode_length_buf=torch.tensor([1, 1, 1, 1]),
                   scene=sc_c, command_manager=NS(get_command=lambda _: torch.tensor([[0.8, 0.0, 0.0]] * 4)))
        with patch.object(mdp.ManagerTermBase, '__init__', return_value=None):
            course = mdp.StairStraightCourse(NS(params={}), env_c)
        course.ref_yaw = torch.zeros(4)
        course.ref_pos_xy = torch.zeros(4, 2)
        course.prev_vx_sign = torch.zeros(4)
        course.active_prev = torch.zeros(4, dtype=torch.bool)
        c_masks = {
            'offset_pavers': torch.tensor([True, True, False, False]),
            'pyramid_stairs_inv': torch.tensor([False, False, True, False]),
            'deep_trench': torch.tensor([False, False, False, True]),
        }
        with patch.object(mdp, 'get_terrain_masks', return_value=c_masks):
            c_out = course(
                env_c,
                terrains=STAIR_STRAIGHT_COURSE_TERRAINS,
                vy_l2_scale=STAIR_STRAIGHT_VY_L2_SCALE,
                wz_l2_scale=STAIR_STRAIGHT_WZ_L2_SCALE,
                firm_terrains=('offset_pavers',),
                firm_vy_l2_scale=1.8,
                firm_wz_l2_scale=3.2,
            )
        exp_firm = 1.8 * (0.2 ** 2) + 3.2 * (0.5 ** 2)
        exp_calm = STAIR_STRAIGHT_VY_L2_SCALE * (0.2 ** 2) + STAIR_STRAIGHT_WZ_L2_SCALE * (0.5 ** 2)
        self.assertAlmostEqual(float(c_out[0]), exp_firm, places=5)
        self.assertAlmostEqual(float(c_out[0]), float(c_out[1]), places=6)  # exact L/R mirror
        self.assertAlmostEqual(float(c_out[2]), exp_calm, places=5)        # stairs stay calm!
        self.assertAlmostEqual(float(c_out[3]), exp_calm, places=5)        # deep_trench stays calm!

        # 3) HeightReference stair-nose floor (climb_nose_margin_m=0.06 helper test):
        with self.assertRaises(ValueError):
            HeightOptions(0.43, 0.02, 2.0, 0.15, climb_nose_margin_m=-0.01)
        opts_nose = HeightOptions(
            target_height=0.430, tolerance=0.020, max_reference_speed=2.0, max_reference_lag=0.15,
            l1_scale=0.10, climb_upper_tolerance_m=0.020, climb_nose_margin_m=0.06,
        )
        ref_n = mdp.HeightReference(4, 'cpu', torch.float64, 0.02, opts_nose)
        hits_n = torch.tensor([
            [0.22, 0.22, 0.44, 0.44],
            [0.00, 0.00, 0.10, 0.10],
            [0.22, 0.22, 0.44, 0.44],
            [0.00, 0.00, 0.00, 0.00],
        ], dtype=torch.float64)
        # Belly sits at 0.33 + 0.43 = 0.76 m (zero penalty under old mean, but 0.05 m low vs 0.38 m nose floor!)
        base_n = torch.tensor([0.76, 0.48, 0.76, 0.43], dtype=torch.float64)
        cm_n = torch.tensor([True, True, False, False])
        cost_n = ref_n.step(base_n, hits_n, climb_mask=cm_n)
        torch.testing.assert_close(ref_n.ground_z, torch.tensor([0.38, 0.05, 0.33, 0.00], dtype=torch.float64), atol=1e-9, rtol=0.)
        self.assertGreater(float(cost_n[0]), 0.0)          # fires upward lift gradient before belly hits 0.44 m nose!
        self.assertAlmostEqual(float(cost_n[1]), 0.0, places=9)
        self.assertAlmostEqual(float(cost_n[2]), 0.0, places=9)
        self.assertAlmostEqual(float(cost_n[3]), 0.0, places=9)
        # Exact vertical translation invariance (+37 m):
        ref_shift = mdp.HeightReference(4, 'cpu', torch.float64, 0.02, opts_nose)
        cost_shift = ref_shift.step(base_n + 37.0, hits_n + 37.0, climb_mask=cm_n)
        torch.testing.assert_close(cost_n, cost_shift, atol=1e-12, rtol=0.)

        # 4) reset_stair_aligned seam straddling: clamps ramp_stair_split_up/down y into env_origins[:, 1] +- 0.10
        #    while leaving flat & pyramid_stairs_inv y untouched.
        n_s = 4
        defaults = torch.zeros(n_s, 13); defaults[:, 2] = 0.46; defaults[:, 6] = 1.0
        pose = torch.zeros(n_s, 7); velocity = torch.zeros(n_s, 6)
        def _w_pose(root_pose, env_ids): pose[env_ids] = root_pose
        def _w_vel(root_velocity, env_ids): velocity[env_ids] = root_velocity
        robot_s = NS(device='cpu', data=NS(default_root_state=NS(torch=defaults), root_pose_w=NS(torch=pose)),
                     write_root_pose_to_sim_index=_w_pose, write_root_velocity_to_sim_index=_w_vel)
        sc_s = _Scene(robot=robot_s); sc_s.num_envs = n_s
        sc_s.env_origins = torch.tensor([[0.0, 10.0, 0.0], [0.0, 20.0, 0.0], [0.0, 30.0, 0.0], [0.0, 40.0, 0.0]])
        env_s = NS(scene=sc_s, num_envs=n_s, device='cpu')
        s_masks = {
            'ramp_stair_split_up': torch.tensor([True, False, False, False]),
            'ramp_stair_split_down': torch.tensor([False, True, False, False]),
            'pyramid_stairs_inv': torch.tensor([False, False, True, False]),
            'flat': torch.tensor([False, False, False, True]),
        }
        with patch.object(mdp, 'get_assigned_terrain_masks', return_value=s_masks):
            mdp.reset_stair_aligned(
                env_s, None, {'y': (0.45, 0.45), 'yaw': (0.0, 0.0)}, {'x': (0.0, 0.0)},
                ramp_stair_seam_prob=1.0, ramp_stair_seam_half_y_m=RAMP_STAIR_SEAM_HALF_Y_M,
            )
        self.assertLessEqual(abs(float(pose[0, 1] - 10.0)), RAMP_STAIR_SEAM_HALF_Y_M + 1e-6)
        self.assertLessEqual(abs(float(pose[1, 1] - 20.0)), RAMP_STAIR_SEAM_HALF_Y_M + 1e-6)
        self.assertAlmostEqual(float(pose[2, 1] - 30.0), 0.45, places=5)
        self.assertAlmostEqual(float(pose[3, 1] - 40.0), 0.45, places=5)

        # 5) ThunderFreshEnvCfg wires all v0.7.4 anti-hesitation & slope-preserving params cleanly
        from thunder_lab3.tasks.thunder.config import (
            FRESH_ROUGH_SWING_CLEARANCE_SINGLE_SCALE,
            FRESH_VELOCITY_STALL_DEEP_RATIO,
            FRESH_VELOCITY_STALL_DEEP_SCALE,
            FRESH_VELOCITY_STALL_FLAT_TARGET_RATIO,
            FRESH_VELOCITY_STALL_STAIRS_DOWN_TARGET_RATIO,
        )
        with patch('thunder_lab3.tasks.thunder.env_cfg.robot_cfg', return_value=None), \
                patch('thunder_lab3.tasks.thunder.env_cfg.fresh_actions_cfg', return_value=None):
            fresh_v74 = ThunderFreshEnvCfg()
        self.assertAlmostEqual(fresh_v74.height_options.climb_nose_margin_m, 0.0, places=6)
        self.assertEqual(fresh_v74.rewards.track_lin_vel_xy_exp.params['smooth_terrains'], ('flat',))
        self.assertEqual(fresh_v74.rewards.total_power_cap_l2.params['climb_level_gated_terrains'], mdp.STAIRS_UP_TERRAINS)
        self.assertAlmostEqual(fresh_v74.rewards.velocity_stall_penalty.params['smooth_target_ratio'], FRESH_VELOCITY_STALL_SMOOTH_TARGET_RATIO, places=6)
        self.assertAlmostEqual(fresh_v74.rewards.velocity_stall_penalty.params['flat_target_ratio'], FRESH_VELOCITY_STALL_FLAT_TARGET_RATIO, places=6)
        self.assertAlmostEqual(fresh_v74.rewards.velocity_stall_penalty.params['stairs_down_target_ratio'], FRESH_VELOCITY_STALL_STAIRS_DOWN_TARGET_RATIO, places=6)
        self.assertAlmostEqual(fresh_v74.rewards.velocity_stall_penalty.params['deep_stall_ratio'], FRESH_VELOCITY_STALL_DEEP_RATIO, places=6)
        self.assertAlmostEqual(fresh_v74.rewards.velocity_stall_penalty.params['deep_stall_scale'], FRESH_VELOCITY_STALL_DEEP_SCALE, places=6)
        self.assertAlmostEqual(fresh_v74.rewards.rough_swing_clearance_reward.params['single_swing_scale'], FRESH_ROUGH_SWING_CLEARANCE_SINGLE_SCALE, places=6)
        self.assertAlmostEqual(fresh_v74.events.reset_root.params['ramp_stair_seam_prob'], RAMP_STAIR_SEAM_SPAWN_PROB, places=6)
        self.assertAlmostEqual(fresh_v74.events.reset_root.params['ramp_stair_seam_half_y_m'], RAMP_STAIR_SEAM_HALF_Y_M, places=6)

    def test_v074_anti_hesitation_stall_and_single_swing_scale_mirror_invariance(self):
        class _Scene(dict):
            pass

        # 1) velocity_stall_penalty: slope_bridge stays exact v0.6.7 (0.65, no deep kicker),
        #    flat uses 0.75, stairs_down uses 0.62, stairs_up keeps 0.50 steady + <0.25 deep kicker.
        cmds = torch.tensor([
            [1.0, 0.0, 0.0],  # 0: slope_bridge @ v=0.65 -> exact 0.0!
            [1.0, 0.0, 0.0],  # 1: slope_bridge @ v=0.10 -> linear 1 - 0.10/0.65 (NO deep kicker!)
            [1.0, 0.0, 0.0],  # 2: flat @ v=0.65 -> penalized (0.65 < 0.75)
            [1.0, 0.0, 0.0],  # 3: stairs_down @ v=0.50 -> penalized (0.50 < 0.62)
            [1.0, 0.0, 0.0],  # 4: stairs_up @ v=0.30 -> exact v0.6.7 linear 1 - 0.30/0.50 (NO deep kicker >=0.25!)
            [1.0, 0.0, 0.0],  # 5: stairs_up @ v=0.10 -> linear (0.80) + 0.8*(1 - 0.10/0.25)^2 = 1.088!
        ])
        vels = torch.tensor([
            [0.65, 0.0, 0.0],
            [0.10, 0.0, 0.0],
            [0.65, 0.0, 0.0],
            [0.50, 0.0, 0.0],
            [0.30, 0.0, 0.0],
            [0.10, 0.0, 0.0],
        ])
        sc = _Scene(robot=NS(data=NS(root_lin_vel_b=NS(torch=vels))))
        sc.terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={
            'slope_bridge': None, 'flat': None, 'pyramid_stairs': None, 'pyramid_stairs_inv': None,
        })), terrain_types=torch.tensor([0, 0, 1, 2, 3, 3]))
        env = NS(num_envs=6, device=torch.device('cpu'), episode_length_buf=torch.full((6,), 30),
                 scene=sc, command_manager=NS(get_command=lambda _: cmds, get_term=lambda _: None))
        masks = {
            'slope_bridge': torch.tensor([True, True, False, False, False, False]),
            'flat': torch.tensor([False, False, True, False, False, False]),
            'pyramid_stairs': torch.tensor([False, False, False, True, False, False]),
            'pyramid_stairs_inv': torch.tensor([False, False, False, False, True, True]),
        }
        with patch.object(mdp, 'get_terrain_masks', return_value=masks):
            out = mdp.velocity_stall_penalty(
                env, target_ratio=0.50, smooth_target_ratio=0.65,
                smooth_terrains=mdp.SMOOTH_ROLLING_TERRAINS,
                flat_target_ratio=0.75, stairs_down_target_ratio=0.62,
                stairs_down_terrains=mdp.STAIRS_DOWN_TERRAINS,
                deep_stall_ratio=0.25, deep_stall_scale=0.80,
                deep_stall_terrains=mdp.STAIRS_UP_TERRAINS + mdp.STAIRS_DOWN_TERRAINS,
            )
        self.assertAlmostEqual(float(out[0]), 0.0, places=6)
        self.assertAlmostEqual(float(out[1]), 1.0 - 0.10 / 0.65, places=6)
        self.assertAlmostEqual(float(out[2]), 1.0 - 0.65 / 0.75, places=6)
        self.assertAlmostEqual(float(out[3]), 1.0 - 0.50 / 0.62, places=6)
        self.assertAlmostEqual(float(out[4]), 1.0 - 0.30 / 0.50, places=6)
        self.assertAlmostEqual(float(out[5]), (1.0 - 0.10 / 0.50) + 0.80 * ((1.0 - 0.10 / 0.25) ** 2), places=6)

        # 2) rough_swing_clearance_reward single_swing_scale=0.35:
        #    Env 0: single FR lift (10 cm) -> 0.35 * 0.10
        #    Env 1: single FL lift (10 cm) -> 0.35 * 0.10 (exact L/R mirror!)
        #    Env 2: diagonal FR+RL lift (10 cm each) -> 2 * 1.0 * 0.10 (5.71x single-leg reward!)
        q0 = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 3)  # identity (xyzw)
        # Body order: 0..3 thighs at z=0.40, 4..7 feet [FR, FL, RR, RL]
        bpos = torch.zeros(3, 8, 3)
        bpos[:, 0:4, 2] = 0.40
        bpos[:, 4:8, 2] = 0.00
        bpos[0, 4, 2] = 0.10  # FR lifted 10 cm
        bpos[1, 5, 2] = 0.10  # FL lifted 10 cm
        bpos[2, 4, 2] = 0.10  # FR lifted 10 cm
        bpos[2, 7, 2] = 0.10  # RL lifted 10 cm (diagonal trot!)
        forces = torch.zeros(3, 4, 3)
        forces[:, :, 2] = 100.0
        forces[0, 0, 2] = 0.0
        forces[1, 1, 2] = 0.0
        forces[2, 0, 2] = 0.0
        forces[2, 3, 2] = 0.0
        sc_g = _Scene(robot=NS(data=NS(root_quat_w=q0, body_pos_w=bpos)))
        sc_g.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w=NS(torch=forces)))}
        sc_g.terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={
            'pyramid_stairs_inv': None,
        })), terrain_types=torch.tensor([0, 0, 0]))
        env_g = NS(num_envs=3, device=torch.device('cpu'), scene=sc_g,
                   command_manager=NS(get_command=lambda _: torch.tensor([[0.8, 0.0, 0.0]] * 3)))
        with patch.object(mdp, 'get_terrain_masks', return_value={'pyramid_stairs_inv': torch.tensor([True, True, True])}):
            g_out = mdp.rough_swing_clearance_reward(
                env_g,
                NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                NS(name='robot', body_ids=[0, 1, 2, 3]),
                NS(name='robot', body_ids=[4, 5, 6, 7]),
                target_clearance_m=0.12,
                allow_single_swing=True,
                single_swing_scale=0.35,
            )
        self.assertAlmostEqual(float(g_out[0]), 0.35 * 0.10, places=6)
        self.assertAlmostEqual(float(g_out[0]), float(g_out[1]), places=6)  # exact L/R mirror!
        self.assertAlmostEqual(float(g_out[2]), 2.0 * 0.10, places=6)
        self.assertGreater(float(g_out[2]) / float(g_out[0]), 5.7)

    def test_v078_alignment_mirror_l1_and_low_level_oblique_gate(self):
        from thunder_lab3.tasks.thunder.config import (
            FRESH_HIP_OVER_INWARD_L2_SCALE,
            FRESH_WHEEL_GND_LAT_DEADBAND,
            MIRROR_LOSS_COEF,
            MIRROR_LOSS_L1_SCALE,
            STAIR_LOW_LEVEL_OBLIQUE_MAX_LEVEL,
            STAIR_LOW_LEVEL_OBLIQUE_MAX_RAD,
            STAIR_OBLIQUE_MAX_RAD,
            STAIR_STRAIGHT_VY_L2_SCALE,
            STAIR_STRAIGHT_WZ_L2_SCALE,
            STAIR_STRAIGHT_YAW_DEADBAND_RAD,
            STAIR_STRAIGHT_YAW_L1_SCALE,
        )
        from thunder_lab3.tasks.thunder.rsl_rl_cfg import ThunderFreshMoeCtsRunnerCfg

        self.assertAlmostEqual(MIRROR_LOSS_COEF, 8.0, places=6)
        self.assertAlmostEqual(MIRROR_LOSS_L1_SCALE, 0.07, places=6)
        self.assertAlmostEqual(FRESH_HIP_OVER_INWARD_L2_SCALE, 17.0, places=6)
        self.assertAlmostEqual(FRESH_WHEEL_GND_LAT_DEADBAND, 0.12, places=6)
        self.assertAlmostEqual(STAIR_STRAIGHT_YAW_DEADBAND_RAD, math.radians(1.0), places=6)
        self.assertAlmostEqual(STAIR_STRAIGHT_YAW_L1_SCALE, 1.5, places=6)
        self.assertAlmostEqual(STAIR_STRAIGHT_WZ_L2_SCALE, 1.8, places=6)
        self.assertAlmostEqual(STAIR_STRAIGHT_VY_L2_SCALE, 1.0, places=6)
        self.assertAlmostEqual(STAIR_LOW_LEVEL_OBLIQUE_MAX_RAD, math.radians(32.0), places=6)
        self.assertEqual(STAIR_LOW_LEVEL_OBLIQUE_MAX_LEVEL, 5)

        runner_cfg = ThunderFreshMoeCtsRunnerCfg()
        self.assertAlmostEqual(runner_cfg.algorithm.mirror_loss_coef, 8.0, places=6)
        self.assertAlmostEqual(runner_cfg.algorithm.mirror_loss_l1_scale, 0.07, places=6)

        with patch('thunder_lab3.tasks.thunder.env_cfg.robot_cfg', return_value=None), \
                patch('thunder_lab3.tasks.thunder.env_cfg.fresh_actions_cfg', return_value=None):
            fresh_v78 = ThunderFreshEnvCfg()
        self.assertAlmostEqual(fresh_v78.events.reset_root.params['low_level_oblique_max_rad'], STAIR_LOW_LEVEL_OBLIQUE_MAX_RAD, places=6)
        self.assertEqual(fresh_v78.events.reset_root.params['low_level_oblique_max_level'], 5)

        # Verify level-gated oblique spawn: L0-L5 sample up to +-32 deg, while L6-L9 stay strictly <= +-20 deg!
        class _Scene(dict):
            pass

        torch.manual_seed(42)
        n_s = 256
        defaults = torch.zeros(n_s, 13); defaults[:, 2] = 0.46; defaults[:, 6] = 1.0
        pose = torch.zeros(n_s, 7); velocity = torch.zeros(n_s, 6)
        def _w_pose(root_pose, env_ids): pose[env_ids] = root_pose
        def _w_vel(root_velocity, env_ids): velocity[env_ids] = root_velocity
        robot_s = NS(device='cpu', data=NS(default_root_state=NS(torch=defaults), root_pose_w=NS(torch=pose)),
                     write_root_pose_to_sim_index=_w_pose, write_root_velocity_to_sim_index=_w_vel)
        sc_s = _Scene(robot=robot_s); sc_s.num_envs = n_s
        sc_s.env_origins = torch.zeros(n_s, 3)
        # First 128 envs at L0..L5, second 128 envs at L6..L9
        sc_s.terrain = NS(terrain_levels=torch.cat([
            torch.arange(128) % 6,
            6 + (torch.arange(128) % 4),
        ]))
        env_s = NS(scene=sc_s, num_envs=n_s, device='cpu')
        stair_mask = torch.ones(n_s, dtype=torch.bool)
        with patch.object(mdp, 'stairs', return_value=stair_mask), \
                patch.object(mdp, 'corridor_x_terrains', return_value=torch.zeros(n_s, dtype=torch.bool)):
            mdp.reset_stair_aligned(
                env_s, None, {'yaw': (0.0, 0.0)}, {'x': (0.0, 0.0)},
                oblique_prob=1.0,
                oblique_max_rad=STAIR_OBLIQUE_MAX_RAD,
                low_level_oblique_max_rad=STAIR_LOW_LEVEL_OBLIQUE_MAX_RAD,
                low_level_oblique_max_level=STAIR_LOW_LEVEL_OBLIQUE_MAX_LEVEL,
            )
        _, _, yaws = mdp.euler_xyz_from_quat(pose[:, 3:7])
        yaws = torch.atan2(torch.sin(yaws), torch.cos(yaws))
        low_max = float(yaws[:128].abs().max())
        high_max = float(yaws[128:].abs().max())
        self.assertGreater(low_max, math.radians(24.0))
        self.assertLessEqual(low_max, math.radians(32.0) + 1e-4)
        self.assertLessEqual(high_max, math.radians(20.0) + 1e-4)

    def test_v0710_level_gated_firm_straight_course_and_slope_deep_stall(self):
        from thunder_lab3.tasks.thunder.config import (
            STAIR_STRAIGHT_COURSE_TERRAINS,
            STAIR_STRAIGHT_FIRM_LEVEL_GATED_TERRAINS,
            STAIR_STRAIGHT_FIRM_MAX_LEVEL,
            STAIR_STRAIGHT_FIRM_TERRAINS,
            STAIR_STRAIGHT_FIRM_VY_L2_SCALE,
            STAIR_STRAIGHT_FIRM_WZ_L2_SCALE,
            STAIR_STRAIGHT_FIRM_YAW_DEADBAND_RAD,
            STAIR_STRAIGHT_FIRM_YAW_L1_SCALE,
            STAIR_STRAIGHT_VY_L2_SCALE,
            STAIR_STRAIGHT_WZ_L2_SCALE,
            STAIR_STRAIGHT_YAW_DEADBAND_RAD,
            STAIR_STRAIGHT_YAW_L1_SCALE,
            STAIR_STRAIGHT_YAW_L2_SCALE,
        )

        self.assertEqual(STAIR_STRAIGHT_FIRM_MAX_LEVEL, 6)
        self.assertAlmostEqual(STAIR_STRAIGHT_FIRM_YAW_DEADBAND_RAD, math.radians(0.6), places=6)
        self.assertAlmostEqual(STAIR_STRAIGHT_FIRM_YAW_L1_SCALE, 2.2, places=6)
        self.assertIn('pyramid_stairs_inv', STAIR_STRAIGHT_FIRM_LEVEL_GATED_TERRAINS)
        self.assertIn('offset_pavers', STAIR_STRAIGHT_FIRM_TERRAINS)
        self.assertIn('slope_bridge', STAIR_STRAIGHT_FIRM_TERRAINS)
        self.assertIn('crossfall', STAIR_STRAIGHT_FIRM_TERRAINS)

        with patch('thunder_lab3.tasks.thunder.env_cfg.robot_cfg', return_value=None), \
                patch('thunder_lab3.tasks.thunder.env_cfg.fresh_actions_cfg', return_value=None):
            fresh_v710 = ThunderFreshEnvCfg()
        sc_params = fresh_v710.rewards.stair_straight_course_l2.params
        self.assertEqual(sc_params['firm_level_gated_terrains'], STAIR_STRAIGHT_FIRM_LEVEL_GATED_TERRAINS)
        self.assertEqual(sc_params['firm_max_level'], 6)
        self.assertAlmostEqual(sc_params['firm_yaw_deadband_rad'], STAIR_STRAIGHT_FIRM_YAW_DEADBAND_RAD, places=6)
        self.assertAlmostEqual(sc_params['firm_yaw_l1_scale'], STAIR_STRAIGHT_FIRM_YAW_L1_SCALE, places=6)
        deep_terr = fresh_v710.rewards.velocity_stall_penalty.params['deep_stall_terrains']
        self.assertIn('slope_bridge', deep_terr)
        self.assertIn('crossfall', deep_terr)
        self.assertNotIn('pyramid_stairs_inv', deep_terr)

        # Verify level-gating:
        # env0: pyramid_stairs_inv @ L6 (+3 deg, mirror of env1) -> FIRM (0.6 deg, 2.2, 2.1, 1.15)
        # env1: pyramid_stairs_inv @ L6 (-3 deg, exact mirror!)  -> FIRM (exact same cost as env0)
        # env2: pyramid_stairs_inv @ L7 (+3 deg)                 -> CALM v0.7.7 (1.0 deg, 1.5, 1.8, 1.0)
        # env3: offset_pavers      @ L9 (+3 deg)                 -> FIRM even at L9!
        class _Scene(dict):
            pass

        q_step1 = mdp.quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.zeros(4))
        q_step2 = mdp.quat_from_euler_xyz(
            torch.zeros(4),
            torch.zeros(4),
            torch.tensor([math.radians(+3.0), math.radians(-3.0), math.radians(+3.0), math.radians(+3.0)]),
        )
        g_up = torch.tensor([[0.0, 0.0, -1.0]] * 4)
        sc = _Scene(robot=NS(data=NS(
            root_quat_w=q_step1,
            root_lin_vel_b=torch.tensor([[0.8, +0.2, 0.0], [0.8, -0.2, 0.0], [0.8, +0.2, 0.0], [0.8, +0.2, 0.0]]),
            root_ang_vel_b=torch.tensor([[0.0, 0.0, +0.4], [0.0, 0.0, -0.4], [0.0, 0.0, +0.4], [0.0, 0.0, +0.4]]),
            projected_gravity_b=g_up,
        )))
        sc.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={
                'pyramid_stairs_inv': None, 'offset_pavers': None,
            })),
            terrain_types=torch.tensor([0, 0, 0, 1]),
            terrain_levels=torch.tensor([6, 6, 7, 9]),
        )
        env_c = NS(num_envs=4, device=torch.device('cpu'), episode_length_buf=torch.tensor([1, 1, 1, 1]),
                   scene=sc, command_manager=NS(get_command=lambda _: torch.tensor([[0.8, 0.0, 0.0]] * 4)))
        with patch.object(mdp.ManagerTermBase, '__init__', return_value=None):
            course = mdp.StairStraightCourse(NS(params={}), env_c)
        course.ref_yaw = torch.zeros(4)
        course.ref_pos_xy = torch.zeros(4, 2)
        course.prev_vx_sign = torch.zeros(4)
        course.active_prev = torch.zeros(4, dtype=torch.bool)
        masks = {
            'pyramid_stairs_inv': torch.tensor([True, True, True, False]),
            'offset_pavers': torch.tensor([False, False, False, True]),
        }
        kw = dict(
            terrains=STAIR_STRAIGHT_COURSE_TERRAINS,
            yaw_deadband_rad=STAIR_STRAIGHT_YAW_DEADBAND_RAD,
            yaw_l2_scale=STAIR_STRAIGHT_YAW_L2_SCALE,
            yaw_l1_scale=STAIR_STRAIGHT_YAW_L1_SCALE,
            vy_l2_scale=STAIR_STRAIGHT_VY_L2_SCALE,
            wz_l2_scale=STAIR_STRAIGHT_WZ_L2_SCALE,
            firm_terrains=STAIR_STRAIGHT_FIRM_TERRAINS,
            firm_level_gated_terrains=STAIR_STRAIGHT_FIRM_LEVEL_GATED_TERRAINS,
            firm_max_level=STAIR_STRAIGHT_FIRM_MAX_LEVEL,
            firm_yaw_deadband_rad=STAIR_STRAIGHT_FIRM_YAW_DEADBAND_RAD,
            firm_yaw_l1_scale=STAIR_STRAIGHT_FIRM_YAW_L1_SCALE,
            firm_vy_l2_scale=STAIR_STRAIGHT_FIRM_VY_L2_SCALE,
            firm_wz_l2_scale=STAIR_STRAIGHT_FIRM_WZ_L2_SCALE,
        )
        with patch.object(mdp, 'get_terrain_masks', return_value=masks):
            course(env_c, **kw)  # step 1 anchors ref_yaw = 0
            env_c.episode_length_buf = torch.tensor([10, 10, 10, 10])
            sc['robot'].data.root_quat_w = q_step2
            out = course(env_c, **kw)

        ex_firm = math.radians(3.0) - STAIR_STRAIGHT_FIRM_YAW_DEADBAND_RAD
        exp_firm = (
            STAIR_STRAIGHT_YAW_L2_SCALE * (ex_firm ** 2)
            + STAIR_STRAIGHT_FIRM_YAW_L1_SCALE * ex_firm
            + STAIR_STRAIGHT_FIRM_VY_L2_SCALE * (0.2 ** 2)
            + STAIR_STRAIGHT_FIRM_WZ_L2_SCALE * (0.4 ** 2)
        )
        ex_calm = math.radians(3.0) - STAIR_STRAIGHT_YAW_DEADBAND_RAD
        exp_calm = (
            STAIR_STRAIGHT_YAW_L2_SCALE * (ex_calm ** 2)
            + STAIR_STRAIGHT_YAW_L1_SCALE * ex_calm
            + STAIR_STRAIGHT_VY_L2_SCALE * (0.2 ** 2)
            + STAIR_STRAIGHT_WZ_L2_SCALE * (0.4 ** 2)
        )
        self.assertAlmostEqual(float(out[0]), exp_firm, places=5)
        self.assertAlmostEqual(float(out[0]), float(out[1]), places=6)  # exact L/R mirror!
        self.assertAlmostEqual(float(out[2]), exp_calm, places=5)        # L7 pyramid_stairs_inv stays 100% calm v0.7.7!
        self.assertAlmostEqual(float(out[3]), exp_firm, places=5)        # L9 offset_pavers stays firm!
        self.assertGreater(float(out[0]), float(out[2]))

    def test_v0711_anti_hesitation_velocity_tracking_and_slope_bridge_friction(self):
        from thunder_lab3.tasks.thunder.config import (
            FRESH_TRACK_LIN_VEL_XY_MEDIUM_LEVEL_GATED_TERRAINS,
            FRESH_TRACK_LIN_VEL_XY_MEDIUM_MAX_LEVEL,
            FRESH_TRACK_LIN_VEL_XY_MEDIUM_STD,
            FRESH_TRACK_LIN_VEL_XY_MEDIUM_TERRAINS,
            FRESH_TRACK_LIN_VEL_XY_SMOOTH_STD,
            FRESH_TRACK_LIN_VEL_XY_STD,
            FRESH_VELOCITY_STALL_DEEP_MAX_LEVEL,
            FRESH_VELOCITY_STALL_DEEP_RATIO,
            FRESH_VELOCITY_STALL_DEEP_SCALE,
            FRESH_VELOCITY_STALL_FLAT_TARGET_RATIO,
            FRESH_VELOCITY_STALL_SMOOTH_TARGET_RATIO,
            FRESH_VELOCITY_STALL_STAIRS_UP_LOW_MAX_LEVEL,
            FRESH_VELOCITY_STALL_STAIRS_UP_LOW_TARGET_RATIO,
            PER_SHAPE_FRICTION_JITTER_RANGE,
            SLOPE_BRIDGE_FRICTION_RANGE,
            UPHILL_SLOPE_LOW_FRICTION_RANGE,
        )
        from thunder_lab3.tasks.thunder.terrain_builders import build_slope_bridge_mesh

        # 1) Physics floor check: slope_bridge covers real dry concrete mu=0.85 and stays climbable at 30 deg
        self.assertLess(SLOPE_BRIDGE_FRICTION_RANGE[0], 0.85)
        self.assertGreater(SLOPE_BRIDGE_FRICTION_RANGE[1], 0.85)
        self.assertGreater(
            SLOPE_BRIDGE_FRICTION_RANGE[0] * PER_SHAPE_FRICTION_JITTER_RANGE[0],
            math.tan(math.radians(30.0)),
        )
        self.assertGreater(
            UPHILL_SLOPE_LOW_FRICTION_RANGE[0] * PER_SHAPE_FRICTION_JITTER_RANGE[0],
            math.tan(math.radians(40.0)),
        )
        # Sharp 2 cm seam at d >= 0.4 while staying watertight
        sb_hi, _ = build_slope_bridge_mesh((8.0, 8.0), 0.8)
        self.assertTrue(sb_hi.is_watertight)
        xs_unique = np.unique(np.round(sb_hi.vertices[:, 0], 4))
        self.assertIn(6.29, xs_unique)  # 4.0 + 2.29
        self.assertIn(6.31, xs_unique)  # 4.0 + 2.31

        # 2) 3-tier intended_track_lin_vel_xy_exp + level-gated velocity_stall_penalty + mirror invariance
        # Envs:
        # 0: flat @ L0 (+err)              -> smooth_std=0.30, flat_target_ratio=0.92, no deep_stall
        # 1: flat @ L0 (-err, L/R mirror)  -> exact same tracking & stall as env 0
        # 2: slope_bridge @ L9             -> medium_std=0.40, smooth_target_ratio=0.72, WITH deep_stall
        # 3: pyramid_stairs_inv @ L6       -> medium_std=0.40, stairs_up_low=0.56, WITH deep_stall
        # 4: pyramid_stairs_inv @ L7       -> calm std=0.50, target_ratio=0.50, NO deep_stall (L9 protected!)
        # 5: offset_pavers @ L9            -> calm std=0.50, target_ratio=0.50, NO deep_stall
        class _Scene(dict):
            pass

        cmds = torch.tensor([
            [0.8, +0.2, 0.0],
            [0.8, -0.2, 0.0],
            [1.0,  0.0, 0.0],
            [1.0,  0.0, 0.0],
            [1.0,  0.0, 0.0],
            [1.0,  0.0, 0.0],
        ])
        vels = torch.tensor([
            [0.6, +0.1, 0.0],
            [0.6, -0.1, 0.0],
            [0.2,  0.0, 0.0],
            [0.2,  0.0, 0.0],
            [0.2,  0.0, 0.0],
            [0.2,  0.0, 0.0],
        ])
        sc = _Scene(robot=NS(data=NS(root_lin_vel_b=NS(torch=vels))))
        sc.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={
                'flat': None, 'slope_bridge': None, 'pyramid_stairs_inv': None, 'offset_pavers': None,
            })),
            terrain_types=torch.tensor([0, 0, 1, 2, 2, 3]),
            terrain_levels=torch.tensor([0, 0, 9, 6, 7, 9]),
        )
        env = NS(
            num_envs=6,
            device=torch.device('cpu'),
            episode_length_buf=torch.full((6,), 40),
            scene=sc,
            command_manager=NS(get_command=lambda _: cmds, get_term=lambda _: None),
        )
        masks = {
            'flat': torch.tensor([True, True, False, False, False, False]),
            'slope_bridge': torch.tensor([False, False, True, False, False, False]),
            'pyramid_stairs_inv': torch.tensor([False, False, False, True, True, False]),
            'offset_pavers': torch.tensor([False, False, False, False, False, True]),
        }
        with patch.object(mdp, 'get_terrain_masks', return_value=masks):
            trk = mdp.intended_track_lin_vel_xy_exp(
                env,
                std=FRESH_TRACK_LIN_VEL_XY_STD,
                smooth_std=FRESH_TRACK_LIN_VEL_XY_SMOOTH_STD,
                smooth_terrains=('flat',),
                medium_std=FRESH_TRACK_LIN_VEL_XY_MEDIUM_STD,
                medium_terrains=FRESH_TRACK_LIN_VEL_XY_MEDIUM_TERRAINS,
                medium_level_gated_terrains=FRESH_TRACK_LIN_VEL_XY_MEDIUM_LEVEL_GATED_TERRAINS,
                medium_max_level=FRESH_TRACK_LIN_VEL_XY_MEDIUM_MAX_LEVEL,
            )
            stl = mdp.velocity_stall_penalty(
                env,
                target_ratio=0.50,
                smooth_target_ratio=FRESH_VELOCITY_STALL_SMOOTH_TARGET_RATIO,
                smooth_terrains=mdp.SMOOTH_ROLLING_TERRAINS,
                flat_target_ratio=FRESH_VELOCITY_STALL_FLAT_TARGET_RATIO,
                stairs_down_target_ratio=0.62,
                stairs_down_terrains=mdp.STAIRS_DOWN_TERRAINS,
                stairs_up_low_target_ratio=FRESH_VELOCITY_STALL_STAIRS_UP_LOW_TARGET_RATIO,
                stairs_up_low_terrains=mdp.STAIRS_UP_TERRAINS,
                stairs_up_low_max_level=FRESH_VELOCITY_STALL_STAIRS_UP_LOW_MAX_LEVEL,
                deep_stall_ratio=FRESH_VELOCITY_STALL_DEEP_RATIO,
                deep_stall_scale=FRESH_VELOCITY_STALL_DEEP_SCALE,
                deep_stall_terrains=mdp.STAIRS_DOWN_TERRAINS + ('slope_bridge', 'crossfall', 'single_curb_step'),
                deep_stall_level_gated_terrains=mdp.STAIRS_UP_TERRAINS,
                deep_stall_max_level=6,
            )

        # Tracking exactness & mirror invariance
        self.assertAlmostEqual(float(trk[0]), math.exp(-(0.2**2 + 0.1**2) / (0.30**2)), places=6)
        self.assertAlmostEqual(float(trk[0]), float(trk[1]), places=6)  # exact L/R mirror!
        self.assertAlmostEqual(float(trk[2]), math.exp(-(0.8**2) / (0.38**2)), places=6)
        self.assertAlmostEqual(float(trk[3]), math.exp(-(0.8**2) / (0.38**2)), places=6)
        self.assertAlmostEqual(float(trk[4]), math.exp(-(0.8**2) / (0.50**2)), places=6)  # L7 calm v0.1.8 (preserves 32/32 Teacher!)
        self.assertAlmostEqual(float(trk[5]), math.exp(-(0.8**2) / (0.50**2)), places=6)  # pavers!
        self.assertLess(float(trk[3]), float(trk[4]))  # sharper gradient on L6 than L7

        # Stall exactness & level gating (L7+ stairs & pavers stay calm 0.50 without deep_stall)
        self.assertAlmostEqual(float(stl[0]), float(stl[1]), places=6)  # exact L/R mirror!
        deep_kicker = FRESH_VELOCITY_STALL_DEEP_SCALE * ((1.0 - 0.20 / FRESH_VELOCITY_STALL_DEEP_RATIO) ** 2)
        self.assertAlmostEqual(float(stl[2]), (1.0 - 0.20 / 0.75) + deep_kicker, places=5)
        self.assertAlmostEqual(float(stl[3]), (1.0 - 0.20 / 0.54) + deep_kicker, places=5)
        self.assertAlmostEqual(float(stl[4]), 1.0 - 0.20 / 0.50, places=5)  # L7 calm 0.50 floor, deep_stall exempt!
        self.assertAlmostEqual(float(stl[5]), 1.0 - 0.20 / 0.50, places=5)  # pavers exempt!
        self.assertGreater(float(stl[3]), float(stl[4]))

    def test_v0712_level_gated_power_wheel_headroom_and_no_upstairs_deep_stall(self):
        from thunder_lab3.tasks.thunder.config import (
            FRESH_STAIR_WHEEL_LOCK_DEADBAND_MPS,
            FRESH_STAIR_WHEEL_LOCK_LOW_LEVEL_DEADBAND_MPS,
            FRESH_STAIR_WHEEL_LOCK_LOW_LEVEL_MAX_LEVEL,
            FRESH_TERRAIN_COL_COUNTS,
            FRESH_TOTAL_POWER_CAP_CLIMB_MAX_LEVEL,
            FRESH_TOTAL_POWER_CAP_CLIMB_W,
            FRESH_TOTAL_POWER_CAP_W,
        )

        self.assertEqual(FRESH_TERRAIN_COL_COUNTS['slope_bridge'], 2)
        self.assertEqual(FRESH_TERRAIN_COL_COUNTS['pyramid_stairs'], 2)
        self.assertEqual(sum(FRESH_TERRAIN_COL_COUNTS.values()), 32)
        self.assertAlmostEqual(FRESH_TOTAL_POWER_CAP_CLIMB_W, 620.0, places=6)
        self.assertEqual(FRESH_TOTAL_POWER_CAP_CLIMB_MAX_LEVEL, 9)
        self.assertAlmostEqual(FRESH_STAIR_WHEEL_LOCK_LOW_LEVEL_DEADBAND_MPS, 1.05, places=6)
        self.assertEqual(FRESH_STAIR_WHEEL_LOCK_LOW_LEVEL_MAX_LEVEL, 6)

        with patch('thunder_lab3.tasks.thunder.env_cfg.robot_cfg', return_value=None), \
                patch('thunder_lab3.tasks.thunder.env_cfg.fresh_actions_cfg', return_value=None):
            fresh_v712 = ThunderFreshEnvCfg()
        self.assertNotIn('deep_stall_level_gated_terrains', fresh_v712.rewards.velocity_stall_penalty.params)
        self.assertNotIn('pyramid_stairs_inv', fresh_v712.rewards.velocity_stall_penalty.params['deep_stall_terrains'])

        class _Scene(dict):
            pass

        # Envs: 0=L6 stairs_up, 1=L7 stairs_up, 2=slope_bridge L9, 3=offset_pavers L9
        # Positive mechanical power = 550 W (clears 620 W -> 0.0; exceeds 450 W -> ((550-450)/200)^2 = 0.25)
        jv = torch.zeros((4, 16))
        jt = torch.zeros((4, 16))
        jv[:, 0] = 5.5
        jt[:, 0] = 100.0
        # Wheel velocities = 10.0 rad/s -> v_rim = 1.00 m/s (clears 1.05 L0-L6 -> 0.0; exceeds 0.85 L7-L9 -> 4*(0.15)^2 = 0.09)
        jv[:, 12:16] = torch.tensor([[10.0, -10.0, 10.0, -10.0]] * 4)
        sc = _Scene(
            robot=NS(data=NS(joint_vel=jv, applied_torque=jt)),
            contact_forces=NS(data=NS(net_forces_w=torch.full((4, 4, 3), 50.0))),
        )
        sc.sensors = {'contact_forces': sc['contact_forces']}
        sc.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={
                'pyramid_stairs_inv': None, 'slope_bridge': None, 'offset_pavers': None,
            })),
            terrain_types=torch.tensor([0, 0, 1, 2]),
            terrain_levels=torch.tensor([6, 7, 9, 9]),
        )
        env = NS(
            num_envs=4,
            device=torch.device('cpu'),
            scene=sc,
            command_manager=NS(get_command=lambda _: torch.tensor([[0.8, 0.0, 0.0]] * 4)),
        )
        masks = {
            'pyramid_stairs_inv': torch.tensor([True, True, False, False]),
            'slope_bridge': torch.tensor([False, False, True, False]),
            'offset_pavers': torch.tensor([False, False, False, True]),
        }
        all_j = NS(name='robot', joint_ids=list(range(16)))
        whl_j = NS(name='robot', joint_ids=[12, 13, 14, 15])
        whl_c = NS(name='contact_forces', body_ids=[0, 1, 2, 3])
        with patch.object(mdp, 'get_terrain_masks', return_value=masks):
            pwr = mdp.total_power_cap_l2(
                env, all_j, cap_w=FRESH_TOTAL_POWER_CAP_W, scale_w=200.0, max_penalty=4.0,
                climb_cap_w=FRESH_TOTAL_POWER_CAP_CLIMB_W,
                climb_terrains=('hf_pyramid_slope_inv', 'slope_bridge'),
                climb_level_gated_terrains=mdp.STAIRS_UP_TERRAINS,
                climb_max_level=FRESH_TOTAL_POWER_CAP_CLIMB_MAX_LEVEL,
            )
            wlk = mdp.stair_wheel_lock_l2(
                env, whl_j, whl_c,
                stair_terrains=mdp.ORTHO_STEP_TERRAINS,
                deadband_mps=FRESH_STAIR_WHEEL_LOCK_DEADBAND_MPS,
                low_level_deadband_mps=FRESH_STAIR_WHEEL_LOCK_LOW_LEVEL_DEADBAND_MPS,
                low_level_terrains=mdp.STAIRS_UP_TERRAINS,
                low_level_max_level=FRESH_STAIR_WHEEL_LOCK_LOW_LEVEL_MAX_LEVEL,
            )
        self.assertAlmostEqual(float(pwr[0]), 0.0, places=6)   # L6 stairs_up <= 620 W
        self.assertAlmostEqual(float(pwr[1]), 0.0, places=6)   # v0.1.6: L7-L9 stairs_up also get 620 W climb headroom!
        self.assertAlmostEqual(float(pwr[2]), 0.0, places=6)   # slope_bridge <= 620 W
        self.assertAlmostEqual(float(pwr[3]), 0.25, places=6)  # offset_pavers stays 450 W!
        self.assertAlmostEqual(float(wlk[0]), 0.0, places=6)   # L6 stairs_up <= 1.35 m/s
        self.assertAlmostEqual(float(wlk[1]), 4.0 * (0.15 ** 2), places=6)  # L7 stairs_up stays 0.85 m/s!

    def test_v010_mirror_drift_fix_and_level_gated_stair_speed_band(self):
        from thunder_lab3.tasks.thunder.config import (
            FRESH_STAIR_WHEEL_LOCK_LOW_LEVEL_DEADBAND_MPS,
            MIRROR_LOSS_L1_SCALE,
            STAIR_DOWN_COMMAND_RANGES,
            STAIR_EFFECTIVE_TRACK_MAX_SPEED_MPS,
            STAIR_UP_COMMAND_RANGES,
            STAIR_UP_HIGH_LEVEL_MAX_FWD_VX,
            STAIR_UP_HIGH_LEVEL_MIN_LEVEL,
            VERSION,
        )
        self.assertEqual(VERSION, "0.1.22")
        self.assertAlmostEqual(MIRROR_LOSS_L1_SCALE, 0.07, places=6)
        self.assertEqual(STAIR_UP_COMMAND_RANGES["lin_vel_x"], (-0.75, 1.50))
        self.assertEqual(STAIR_DOWN_COMMAND_RANGES["lin_vel_x"], (-0.75, 1.35))
        self.assertAlmostEqual(FRESH_STAIR_WHEEL_LOCK_LOW_LEVEL_DEADBAND_MPS, 1.05, places=6)
        self.assertAlmostEqual(STAIR_EFFECTIVE_TRACK_MAX_SPEED_MPS, 0.78, places=6)
        self.assertEqual(STAIR_UP_HIGH_LEVEL_MIN_LEVEL, 7)
        self.assertAlmostEqual(STAIR_UP_HIGH_LEVEL_MAX_FWD_VX, 0.85, places=6)

        with patch('thunder_lab3.tasks.thunder.env_cfg.robot_cfg', return_value=None), \
                patch('thunder_lab3.tasks.thunder.env_cfg.fresh_actions_cfg', return_value=None):
            fresh_v011 = ThunderFreshEnvCfg()
        self.assertAlmostEqual(fresh_v011.rewards.track_lin_vel_xy_exp.params['max_cmd_speed'], 0.78, places=6)
        self.assertAlmostEqual(fresh_v011.rewards.velocity_stall_penalty.params['max_cmd_speed'], 0.78, places=6)

        class _Scene(dict):
            pass

        sc = _Scene(robot=NS(data=NS(root_lin_vel_b=NS(torch=torch.tensor([[0.58, 0.0, 0.0], [0.58, 0.0, 0.0]])))))
        sc.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'pyramid_stairs_inv': None, 'flat': None})),
            terrain_types=torch.tensor([0, 1]),
            terrain_levels=torch.tensor([6, 6]),
        )
        cmd_term = NS(heading_error=lambda: torch.zeros(2))
        env = NS(
            num_envs=2,
            device=torch.device('cpu'),
            scene=sc,
            episode_length_buf=torch.tensor([50, 50]),
            command_manager=NS(
                get_command=lambda _: torch.tensor([[1.50, 0.0, 0.0], [1.50, 0.0, 0.0]]),
                get_term=lambda _: cmd_term,
            ),
        )
        masks = {'pyramid_stairs_inv': torch.tensor([True, False]), 'flat': torch.tensor([False, True])}
        with patch.object(mdp, 'get_terrain_masks', return_value=masks):
            trk = mdp.intended_track_lin_vel_xy_exp(
                env, std=0.50, smooth_std=0.30, smooth_terrains=('flat',),
                medium_std=0.38, medium_level_gated_terrains=('pyramid_stairs_inv',), medium_max_level=6,
                max_cmd_speed=0.85, max_cmd_speed_terrains=('pyramid_stairs_inv',),
            )
            stl = mdp.velocity_stall_penalty(
                env, target_ratio=0.50, flat_target_ratio=0.92,
                stairs_up_low_target_ratio=0.54, stairs_up_low_terrains=('pyramid_stairs_inv',),
                stairs_up_low_max_level=6,
                max_cmd_speed=0.85, max_cmd_speed_terrains=('pyramid_stairs_inv',),
            )
        self.assertGreater(float(trk[0]), 0.59)
        self.assertAlmostEqual(float(stl[0]), 0.0, places=6)
        self.assertLess(float(trk[1]), 0.01)
        self.assertGreater(float(stl[1]), 0.50)

    def test_v013_flat_pit_uncapped_tracking_stumble_reset_and_ortho_dedup(self):
        # 1) ORTHO_STEP_TERRAINS has no duplicates
        self.assertEqual(len(mdp.ORTHO_STEP_TERRAINS), len(set(mdp.ORTHO_STEP_TERRAINS)))

        # 2) Flat center pit on pyramid_stairs_inv stays uncapped (Teacher==Student),
        #    while active riser approach (ptp > 3 cm) engages max_cmd_speed=0.78.
        class _Scene(dict):
            pass

        starts = torch.tensor([[x, 0.0, 0.0] for x in (-0.4, 0.0, 0.4)], dtype=torch.float32)
        # Env 0: flat center pit (ptp=0.0); Env 1: approaching 18 cm Step-1 riser (ptp=0.18)
        hits_w = torch.zeros(2, 3, 3)
        hits_w[1, 2, 2] = 0.18
        scanner = NS(
            cfg=NS(pattern_cfg=NS(resolution=0.1)),
            ray_starts=NS(torch=starts[None].repeat(2, 1, 1)),
            data=NS(ray_hits_w=NS(torch=hits_w)),
        )
        sc = _Scene(robot=NS(data=NS(root_lin_vel_b=NS(torch=torch.tensor([[0.78, 0.0, 0.0], [0.78, 0.0, 0.0]])))))
        sc.sensors = {'height_scanner': scanner}
        sc.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'pyramid_stairs_inv': None})),
            terrain_types=torch.tensor([0, 0]),
            terrain_levels=torch.tensor([6, 6]),
        )
        cmd_term = NS(heading_error=lambda: torch.zeros(2))
        env = NS(
            num_envs=2,
            device=torch.device('cpu'),
            common_step_counter=10,
            scene=sc,
            episode_length_buf=torch.tensor([50, 50]),
            command_manager=NS(
                get_command=lambda _: torch.tensor([[1.50, 0.0, 0.0], [1.50, 0.0, 0.0]]),
                get_term=lambda _: cmd_term,
            ),
        )
        h_cfg = NS(name='height_scanner')
        with patch.object(mdp, 'get_terrain_masks', return_value={'pyramid_stairs_inv': torch.tensor([True, True])}):
            trk = mdp.intended_track_lin_vel_xy_exp(
                env, std=0.50, medium_std=0.38, medium_level_gated_terrains=('pyramid_stairs_inv',),
                medium_max_level=6, max_cmd_speed=0.78, max_cmd_speed_terrains=('pyramid_stairs_inv',),
                height_sensor_cfg=h_cfg, local_flat_x=(-0.5, 0.55), local_flat_max_ptp_m=0.03,
            )
            stl = mdp.velocity_stall_penalty(
                env, target_ratio=0.50, stairs_up_low_target_ratio=0.54,
                stairs_up_low_terrains=('pyramid_stairs_inv',), stairs_up_low_max_level=6,
                max_cmd_speed=0.78, max_cmd_speed_terrains=('pyramid_stairs_inv',),
                height_sensor_cfg=h_cfg, local_flat_x=(-0.5, 0.55), local_flat_max_ptp_m=0.03,
            )
        # Env 0 (flat pit, uncapped 1.50 m/s): 0.78 vs 1.50 has large error & small stall deficit (0.78/1.50=0.52 < 0.54)
        self.assertLess(float(trk[0]), 0.05)
        self.assertGreater(float(stl[0]), 0.0)
        # Env 1 (on riser, capped 0.78 m/s): 0.78 vs 0.78 is exact tracking 1.0 and 0.0 stall!
        self.assertAlmostEqual(float(trk[1]), 1.0, places=5)
        self.assertAlmostEqual(float(stl[1]), 0.0, places=6)

        # 3) uneven_wheel_stumble_penalty resets grace counter at episode_length_buf == 1
        hist = torch.zeros(2, 4, 4, 3)
        hist[:, :, 0, 0] = 100.0
        hist[:, :, 0, 2] = 100.0
        sc_s = _Scene(robot=NS(data=NS(joint_vel=NS(torch=torch.zeros(2, 4)))))
        sc_s.terrain = sc.terrain
        sc_s.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w_history=NS(torch=hist)))}
        env_s = NS(
            scene=sc_s, num_envs=2, device='cpu', common_step_counter=1,
            episode_length_buf=torch.tensor([10, 10]),
            command_manager=NS(get_command=lambda _: torch.tensor([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]])),
        )
        with patch.object(mdp, 'get_terrain_masks', return_value={'pyramid_stairs_inv': torch.tensor([True, True])}):
            for s in (1, 2, 3):
                env_s.common_step_counter = s
                out = mdp.uneven_wheel_stumble_penalty(
                    env_s, NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                    ortho_terrains=('pyramid_stairs_inv',), ortho_grace_steps=2,
                )
            self.assertGreater(float(out[0]), 0.0)
            self.assertGreater(float(out[1]), 0.0)
            # Env 0 just reset (episode_length_buf == 1 on its first step in IsaacLab): grace must reset to 0!
            env_s.common_step_counter = 4
            env_s.episode_length_buf = torch.tensor([1, 13])
            out_reset = mdp.uneven_wheel_stumble_penalty(
                env_s, NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                ortho_terrains=('pyramid_stairs_inv',), ortho_grace_steps=2,
            )
            self.assertAlmostEqual(float(out_reset[0]), 0.0, places=6)
            self.assertGreater(float(out_reset[1]), 0.0)

    def test_v018_base_belly_contact_soft_guard_and_min_std(self):
        from thunder_lab3.tasks.thunder.config import (
            FRESH_BASE_BELLY_CONTACT_FORCE_SCALE_N,
            FRESH_BASE_BELLY_CONTACT_MAX_PENALTY,
            FRESH_BASE_BELLY_CONTACT_THRESHOLD_N,
            FRESH_BASE_BELLY_CONTACT_WEIGHT,
            MIN_POLICY_STD,
        )
        self.assertAlmostEqual(MIN_POLICY_STD, 0.115, places=6)
        with patch('thunder_lab3.tasks.thunder.env_cfg.robot_cfg', return_value=None), \
                patch('thunder_lab3.tasks.thunder.env_cfg.fresh_actions_cfg', return_value=None):
            fresh_v018 = ThunderFreshEnvCfg()
        term = fresh_v018.rewards.base_belly_contact
        self.assertIs(term.func, mdp.base_belly_contact_penalty)
        self.assertAlmostEqual(term.weight, FRESH_BASE_BELLY_CONTACT_WEIGHT, places=6)
        self.assertAlmostEqual(term.params['threshold'], FRESH_BASE_BELLY_CONTACT_THRESHOLD_N, places=6)
        self.assertAlmostEqual(term.params['force_scale'], FRESH_BASE_BELLY_CONTACT_FORCE_SCALE_N, places=6)
        self.assertAlmostEqual(term.params['max_penalty'], FRESH_BASE_BELLY_CONTACT_MAX_PENALTY, places=6)
        self.assertEqual(term.params['sensor_cfg'].body_names, 'base_link')

        # 4 envs: 0 N (clear), 4.9 N (below 5 N), 65 N (1 + 60/60 = 2.0), 400 N (capped at 4.0)
        hist = torch.zeros(4, 4, 1, 3)
        hist[1, 2, 0, 2] = 4.9
        hist[2, 1, 0, 2] = 65.0
        hist[3, 0, 0, 0] = 400.0
        sc = NS(sensors={'contact_forces': NS(data=NS(net_forces_w_history=NS(torch=hist)))})
        env_b = NS(scene=sc, num_envs=4, device='cpu')
        vals = mdp.base_belly_contact_penalty(
            env_b,
            NS(name='contact_forces', body_ids=[0]),
            threshold=5.0,
            force_scale=60.0,
            max_penalty=4.0,
        )
        torch.testing.assert_close(vals, torch.tensor([0.0, 0.0, 2.0, 4.0]), atol=1e-5, rtol=0.0)

    def test_v019_flat_pitch_poise_and_posture_fixes(self):
        from thunder_lab3.tasks.thunder.config import (
            FLAT_STRAIGHT_CMD_PROB,
            FRESH_ASYMMETRIC_MAX_ROLL_DEG,
            FRESH_BASE_BELLY_CONTACT_WEIGHT,
            FRESH_FLAT_PITCH_DEG,
            FRESH_FLAT_PITCH_L1_SCALE,
            FRESH_FLAT_PITCH_MAX_COST,
            FRESH_FLAT_PITCH_SCALE,
            FRESH_HEIGHT_L1_SCALE,
            FRESH_HIP_FLAT_MOVE_DEADBAND_RAD,
            FRESH_HIP_FLAT_MOVE_SCALE,
            FRESH_HIP_SMOOTH_DEADBAND_RAD,
            FRESH_HIP_SPLAY_L2_WEIGHT,
            FRESH_LOCAL_FLAT_LEG_LOCK_FLAT_L1_SCALE,
            FRESH_LOCAL_FLAT_LEG_LOCK_FLAT_SCALE,
            FRESH_LOCAL_FLAT_LEG_LOCK_L2_WEIGHT,
            MIRROR_LOSS_L1_SCALE,
            STAIR_STRAIGHT_COURSE_TERRAINS,
            STAIR_STRAIGHT_FIRM_TERRAINS,
        )
        self.assertIn('flat', STAIR_STRAIGHT_COURSE_TERRAINS)
        self.assertIn('flat', STAIR_STRAIGHT_FIRM_TERRAINS)
        self.assertAlmostEqual(FLAT_STRAIGHT_CMD_PROB, 0.60, places=6)
        self.assertAlmostEqual(FRESH_FLAT_PITCH_DEG, 0.5, places=6)
        self.assertAlmostEqual(FRESH_FLAT_PITCH_SCALE, 4.0, places=6)
        self.assertAlmostEqual(FRESH_FLAT_PITCH_L1_SCALE, 2.5, places=6)
        self.assertAlmostEqual(FRESH_FLAT_PITCH_MAX_COST, 0.38, places=6)
        self.assertAlmostEqual(FRESH_LOCAL_FLAT_LEG_LOCK_L2_WEIGHT, -1.5, places=6)
        self.assertAlmostEqual(FRESH_LOCAL_FLAT_LEG_LOCK_FLAT_SCALE, 2.5, places=6)
        self.assertAlmostEqual(FRESH_LOCAL_FLAT_LEG_LOCK_FLAT_L1_SCALE, 0.55, places=6)
        self.assertAlmostEqual(FRESH_HIP_SMOOTH_DEADBAND_RAD, 0.045, places=6)
        self.assertAlmostEqual(FRESH_HIP_FLAT_MOVE_DEADBAND_RAD, 0.010, places=6)
        self.assertAlmostEqual(FRESH_HIP_FLAT_MOVE_SCALE, 2.5, places=6)
        self.assertAlmostEqual(FRESH_HIP_SPLAY_L2_WEIGHT, -3.0, places=6)
        self.assertAlmostEqual(FRESH_ASYMMETRIC_MAX_ROLL_DEG, 14.0, places=6)
        self.assertAlmostEqual(FRESH_BASE_BELLY_CONTACT_WEIGHT, -3.5, places=6)
        self.assertAlmostEqual(FRESH_HEIGHT_L1_SCALE, 0.10, places=6)
        self.assertAlmostEqual(MIRROR_LOSS_L1_SCALE, 0.07, places=6)

        # Verify flat_pitch_deg/scale/l1/max_cost acts ONLY on steady flat (bypassed during braking transient_timer > 0)
        p5 = math.radians(5.0)
        p18 = math.radians(18.0)
        p20 = math.radians(-20.0)
        grav = torch.tensor([
            [math.sin(p5), 0.0, -math.cos(p5)],   # 0: flat steady (5 deg -> 4*(4.2d)^2 + 1.5*(4.2d))
            [math.sin(p18), 0.0, -math.cos(p18)], # 1: flat steady extreme (capped at 0.25)
            [math.sin(p5), 0.0, -math.cos(p5)],   # 2: flat braking transient -> falls back to level_pitch (2*(2.5d)^2)
            [math.sin(p5), 0.0, -math.cos(p5)],   # 3: offset_pavers -> level_pitch (2*(2.5d)^2)
            [math.sin(p20), 0.0, -math.cos(p20)], # 4: pyramid_stairs_inv -> 0.0
        ], dtype=torch.float32)
        class _Scene(dict):
            pass
        sc = _Scene(robot=NS(data=NS(projected_gravity_b=NS(torch=grav))))
        sc.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None, 'offset_pavers': None, 'pyramid_stairs_inv': None})),
            terrain_types=torch.tensor([0, 0, 0, 1, 2]),
        )
        t_term = NS(transient_timer=torch.tensor([0.0, 0.0, 0.8, 0.0, 0.0]))
        cmds_p = torch.tensor([[1.5, 0.0, 0.0]] * 5)
        env_p = NS(
            scene=sc, num_envs=5, device='cpu',
            command_manager=NS(get_command=lambda _: cmds_p, get_term=lambda _: t_term),
        )
        masks = {
            'flat': torch.tensor([True, True, True, False, False]),
            'offset_pavers': torch.tensor([False, False, False, True, False]),
            'pyramid_stairs_inv': torch.tensor([False, False, False, False, True]),
        }
        with patch.object(mdp, 'get_terrain_masks', return_value=masks):
            out = mdp.excess_tilt_l2(
                env_p,
                max_pitch_deg=42.0, max_roll_deg=1.5,
                level_pitch_deg=2.5, level_pitch_scale=2.0,
                level_terrains=('flat', 'offset_pavers'),
                command_name='base_velocity',
                flat_pitch_deg=0.8, flat_pitch_scale=4.0, flat_pitch_l1_scale=1.5, flat_pitch_max_cost=0.25,
            )
        ex5 = math.radians(5.0 - 0.8)
        self.assertAlmostEqual(float(out[0]), 4.0 * (ex5 ** 2) + 1.5 * ex5, places=5)
        self.assertAlmostEqual(float(out[1]), 0.25, places=6)
        self.assertAlmostEqual(float(out[2]), 2.0 * (math.radians(5.0 - 2.5) ** 2), places=5)
        self.assertAlmostEqual(float(out[3]), 2.0 * (math.radians(5.0 - 2.5) ** 2), places=5)
        self.assertAlmostEqual(float(out[4]), 0.0, places=6)

        # Verify hip_deviation_l2 flat_move_deadband_rad + flat_move_scale:
        # env 0 standing flat -> 0.0; env 1 steady moving flat -> 2.5x with 0.010 db;
        # env 2 braking transient moving flat -> 0.0 (falls back to 0.045 db); env 3 moving slope -> 0.0
        q_hip = torch.tensor([[-0.085, 0.085, 0.085, -0.085]] * 4)
        def_hip = torch.tensor([[-0.12, 0.12, 0.12, -0.12]] * 4)
        sc_h = _Scene(robot=NS(data=NS(joint_pos=NS(torch=q_hip), default_joint_pos=NS(torch=def_hip))))
        sc_h.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None, 'slope_bridge': None})),
            terrain_types=torch.tensor([0, 0, 0, 1]),
        )
        cmds_h = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 0.0, 0.0]])
        t_h = NS(transient_timer=torch.tensor([0.0, 0.0, 0.8, 0.0]))
        env_h = NS(
            scene=sc_h, num_envs=4, device='cpu',
            command_manager=NS(get_command=lambda _: cmds_h, get_term=lambda _: t_h),
        )
        h_masks = {'flat': torch.tensor([True, True, True, False]), 'slope_bridge': torch.tensor([False, False, False, True])}
        with patch.object(mdp, 'get_terrain_masks', return_value=h_masks):
            hl2 = mdp.hip_deviation_l2(
                env_h, NS(name='robot', joint_ids=[0, 1, 2, 3]),
                lateral_scale=0.06, sym_scale=1.0, lateral_std=0.22,
                smooth_deadband_rad=0.045, flat_move_deadband_rad=0.010, flat_move_scale=2.5,
                smooth_terrains=('flat', 'slope_bridge'),
            )
        self.assertAlmostEqual(float(hl2[0]), 0.0, places=6)
        self.assertAlmostEqual(float(hl2[1]), 2.5 * 4.0 * (0.025 ** 2), places=6)
        self.assertAlmostEqual(float(hl2[2]), 0.0, places=6)
        self.assertAlmostEqual(float(hl2[3]), 0.0, places=6)

        # Verify local_flat_leg_lock_l2 flat_scale + flat_l1_scale bypassed on braking transient & turns
        q_tc = torch.tensor([[0.10, -0.10, -0.10, 0.10, 0.10, -0.10, -0.10, 0.10]] * 3)
        def_tc = torch.zeros_like(q_tc)
        sc_l = _Scene(robot=NS(data=NS(joint_pos=NS(torch=q_tc), default_joint_pos=NS(torch=def_tc))))
        sc_l.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None})),
            terrain_types=torch.tensor([0, 0, 0]),
        )
        cmds_l = torch.tensor([[1.5, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 0.5, 0.0]])
        t_l = NS(transient_timer=torch.tensor([0.0, 0.9, 0.0]))
        env_l = NS(
            scene=sc_l, num_envs=3, device='cpu',
            command_manager=NS(get_command=lambda _: cmds_l, get_term=lambda _: t_l),
        )
        with patch.object(mdp, 'get_terrain_masks', return_value={'flat': torch.tensor([True, True, True])}):
            ll = mdp.local_flat_leg_lock_l2(
                env_l, NS(name='robot', joint_ids=list(range(8))),
                sym_scale=0.5, turn_scale=0.0, turn_cmd_threshold=0.15,
                flat_scale=2.5, flat_l1_scale=0.30,
            )
        base_sq = 8.0 * (0.10 ** 2)
        self.assertAlmostEqual(float(ll[0]), 2.5 * base_sq + 0.30 * 0.80, places=5)
        self.assertAlmostEqual(float(ll[1]), base_sq, places=5)  # transient -> calm 1.0x
        self.assertAlmostEqual(float(ll[2]), 0.0, places=6)      # turning -> 0.0

    def test_v0113_step1_anti_contortion_and_flat_level_guards(self):
        from thunder_lab3.tasks.thunder.config import (
            FRESH_CALF_OVEREXT_SCALE,
            FRESH_CALF_SPLAY_L1_SCALE,
            FRESH_CALF_SPLAY_MAX_PENALTY,
            FRESH_CALF_SPLAY_WEIGHT,
            FRESH_HIP_FLAT_MOVE_L1_SCALE,
            FRESH_HIP_OUTWARD_START_INWARD_RAD,
            FRESH_HIP_SYM_L2_SCALE,
            FRESH_SAME_SIDE_WHEEL_CLEARANCE_WEIGHT,
            FRESH_SAME_SIDE_WHEEL_L1_SCALE,
            FRESH_SAME_SIDE_WHEEL_MAX_PENALTY,
            FRESH_SAME_SIDE_WHEEL_MIN_DX_M,
            FRESH_SMOOTH_HIP_TORQUE_SCALE,
            FRESH_WHEEL_RETREAT_L1_SCALE,
            FRESH_WHEEL_RETREAT_MAX_PENALTY,
            FRESH_WHEEL_RETREAT_WEIGHT,
        )
        self.assertAlmostEqual(FRESH_SMOOTH_HIP_TORQUE_SCALE, 2.0, places=6)
        self.assertAlmostEqual(FRESH_HIP_FLAT_MOVE_L1_SCALE, 2.0, places=6)
        self.assertAlmostEqual(FRESH_HIP_OUTWARD_START_INWARD_RAD, 0.0, places=6)
        self.assertAlmostEqual(FRESH_HIP_SYM_L2_SCALE, 1.0, places=6)
        self.assertAlmostEqual(FRESH_CALF_SPLAY_WEIGHT, -3.0, places=6)
        self.assertAlmostEqual(FRESH_CALF_SPLAY_L1_SCALE, 0.0, places=6)
        self.assertIsNone(FRESH_CALF_SPLAY_MAX_PENALTY)
        self.assertAlmostEqual(FRESH_CALF_OVEREXT_SCALE, 2.5, places=6)
        self.assertAlmostEqual(FRESH_WHEEL_RETREAT_WEIGHT, -4.0, places=6)
        self.assertAlmostEqual(FRESH_WHEEL_RETREAT_L1_SCALE, 0.0, places=6)
        self.assertIsNone(FRESH_WHEEL_RETREAT_MAX_PENALTY)
        self.assertAlmostEqual(FRESH_SAME_SIDE_WHEEL_CLEARANCE_WEIGHT, 0.0, places=6)
        self.assertAlmostEqual(FRESH_SAME_SIDE_WHEEL_MIN_DX_M, 0.36, places=6)
        self.assertAlmostEqual(FRESH_SAME_SIDE_WHEEL_L1_SCALE, 0.25, places=6)
        self.assertAlmostEqual(FRESH_SAME_SIDE_WHEEL_MAX_PENALTY, 1.5, places=6)

        # 1. same_side_wheel_clearance_l2: 0 at 60cm/36cm, fires at 20cm collision, exact L/R symmetry & cap
        class _Scene(dict):
            pass
        q_id = mdp.quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.zeros(4))
        rpos = torch.zeros(4, 3)
        grav_up = torch.tensor([[0.0, 0.0, -1.0]] * 4)
        # body order: [FR, FL, RR, RL]
        wpos = torch.tensor([
            [[0.30, -0.25, -0.4], [0.30, 0.25, -0.4], [-0.30, -0.25, -0.4], [-0.30, 0.25, -0.4]],  # 0: 60cm normal
            [[0.00, -0.25, -0.4], [0.30, 0.25, -0.4], [-0.20, -0.25, -0.4], [-0.30, 0.25, -0.4]],  # 1: FR-RR 20cm jam
            [[0.30, -0.25, -0.4], [0.00, 0.25, -0.4], [-0.30, -0.25, -0.4], [-0.20, 0.25, -0.4]],  # 2: FL-RL mirror of 1
            [[-0.80, -0.25, -0.4], [-0.80, 0.25, -0.4], [0.50, -0.25, -0.4], [0.50, 0.25, -0.4]], # 3: extreme -> capped 1.5
        ], dtype=torch.float32)
        env_w = NS(scene=_Scene(robot=NS(data=NS(
            body_pos_w=NS(torch=wpos), root_pos_w=NS(torch=rpos),
            root_quat_w=NS(torch=q_id), projected_gravity_b=NS(torch=grav_up),
        ))))
        wc = mdp.same_side_wheel_clearance_l2(
            env_w, NS(name='robot', body_ids=[0, 1, 2, 3]),
            min_wheel_dx_m=0.36, l1_scale=0.25, max_penalty=1.5,
        )
        d_jam = 0.36 - 0.20
        self.assertAlmostEqual(float(wc[0]), 0.0, places=6)
        self.assertAlmostEqual(float(wc[1]), d_jam ** 2 + 0.25 * d_jam, places=5)
        self.assertAlmostEqual(float(wc[1]), float(wc[2]), places=6)
        self.assertAlmostEqual(float(wc[3]), 1.5, places=6)

        # 2. calf_backward_splay_l2 L1+L2 anti-inversion + bounded cap
        bpos = torch.zeros(3, 8, 3)
        bpos[:, 4:8, 0] = math.sin(math.radians(30.0)); bpos[:, 4:8, 2] = -math.cos(math.radians(30.0))
        bpos[1, 4, 0] = -0.26; bpos[1, 4, 2] = -math.sqrt(1.0 - 0.26 ** 2)
        bpos[2, 4:8, 0] = -0.95; bpos[2, 4:8, 2] = -math.sqrt(1.0 - 0.95 ** 2)
        env_c = NS(scene=_Scene(robot=NS(data=NS(body_pos_w=NS(torch=bpos), root_quat_w=NS(torch=q_id[:3])))))
        cv = mdp.calf_backward_splay_l2(
            env_c, NS(name='robot', body_ids=[0, 1, 2, 3]), NS(name='robot', body_ids=[4, 5, 6, 7]),
            min_calf_fwd_deg=8.0, max_calf_fwd_deg=52.0, upper_scale=1.25, l1_scale=0.55, max_penalty=2.0,
        )
        df = math.sin(math.radians(8.0)) + 0.26
        self.assertAlmostEqual(float(cv[0]), 0.0, places=6)
        self.assertAlmostEqual(float(cv[1]), df ** 2 + 0.55 * df, places=5)
        self.assertAlmostEqual(float(cv[2]), 2.0, places=6)

        # 3. hip_deviation_l1 outward_start_inward_rad=0.050 + flat_move_deadband_rad=0.010/scale=2.0
        def_h = torch.tensor([[-0.12, 0.12, 0.12, -0.12]] * 3)
        q_h = torch.tensor([
            [-0.12, 0.12, 0.12, -0.12],    # 0: standing pose -> 0.0 (inside 0.050 inward wall!)
            [-0.085, 0.085, 0.085, -0.085],# 1: steady moving flat (0.035 outward -> still inward +0.085 > 0.050, pays 2x L1 past 0.010)
            [0.055, -0.055, -0.055, 0.055],# 2: +10 deg outward flare on stairs (q_in=-0.055 -> out=0.105 past 0.050 wall!)
        ], dtype=torch.float32)
        sc_h = _Scene(robot=NS(data=NS(joint_pos=NS(torch=q_h), default_joint_pos=NS(torch=def_h)),
                               joint_names=['fr_hip_joint', 'fl_hip_joint', 'rr_hip_joint', 'rl_hip_joint']))
        sc_h.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None, 'pyramid_stairs_inv': None})),
            terrain_types=torch.tensor([0, 0, 1]),
        )
        cmds_h = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.8, 0.0, 0.0]])
        t_h = NS(transient_timer=torch.zeros(3))
        env_h = NS(scene=sc_h, num_envs=3, device='cpu', command_manager=NS(get_command=lambda _: cmds_h, get_term=lambda _: t_h))
        with patch.object(mdp, 'get_terrain_masks', return_value={'flat': torch.tensor([True, True, False]), 'pyramid_stairs_inv': torch.tensor([False, False, True])}):
            hl1 = mdp.hip_deviation_l1(
                env_h, NS(name='robot', joint_ids=[0, 1, 2, 3]),
                straight_scale=4.0, lateral_std=0.22,
                outward_l1_scale=2.5, outward_l2_scale=20.0, outward_start_inward_rad=0.050,
                over_inward_rad=0.175, over_inward_l2_scale=17.0, wall_lateral_floor=0.05,
                smooth_deadband_rad=0.045, flat_move_deadband_rad=0.010, flat_move_scale=2.0,
                smooth_terrains=('flat',),
            )
        self.assertAlmostEqual(float(hl1[0]), 0.0, places=6)
        self.assertAlmostEqual(float(hl1[1]), 4.0 * 4.0 * 2.0 * (0.035 - 0.010), places=5)
        out2 = 0.050 - (-0.055)
        self.assertAlmostEqual(float(hl1[2]), 4.0 * 4.0 * (0.175 + 1.5 * out2 + 20.0 * (out2 ** 2)), places=4)

        # 4. excess_tilt_l2 flat_pitch extends to non-slope steady local_flat and excludes slopes
        p5 = math.radians(5.0)
        grav_l = torch.tensor([[math.sin(p5), 0.0, -math.cos(p5)]] * 3, dtype=torch.float32)
        sc_p = _Scene(robot=NS(data=NS(projected_gravity_b=NS(torch=grav_l))))
        sc_p.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None, 'pyramid_stairs_inv': None, 'hf_pyramid_slope': None})),
            terrain_types=torch.tensor([0, 1, 2]),
        )
        env_p = NS(scene=sc_p, num_envs=3, device='cpu', command_manager=NS(get_command=lambda _: torch.tensor([[1.0, 0.0, 0.0]] * 3), get_term=lambda _: NS(transient_timer=torch.zeros(3))))
        pmasks = {'flat': torch.tensor([True, False, False]), 'pyramid_stairs_inv': torch.tensor([False, True, False]), 'hf_pyramid_slope': torch.tensor([False, False, True])}
        with patch.object(mdp, 'get_terrain_masks', return_value=pmasks), patch.object(mdp, '_local_flat_mask_cfg', return_value=torch.tensor([True, True, True])):
            tp = mdp.excess_tilt_l2(
                env_p, max_pitch_deg=42.0, max_roll_deg=1.5,
                flat_pitch_deg=0.5, flat_pitch_scale=4.0, flat_pitch_l1_scale=2.5, flat_pitch_max_cost=0.38,
                command_name='base_velocity',
                flat_pitch_height_sensor_cfg=NS(name='height_scanner'),
                flat_pitch_exclude_terrains=('hf_pyramid_slope',),
            )
        ex = math.radians(5.0 - 0.5)
        want_flat = 4.0 * (ex ** 2) + 2.5 * ex
        self.assertAlmostEqual(float(tp[0]), want_flat, places=5)
        self.assertAlmostEqual(float(tp[1]), want_flat, places=5)  # stair flat approach -> flat pitch active!
        self.assertAlmostEqual(float(tp[2]), 0.0, places=6)        # slope excluded -> 0.0!

    def test_v0115_stair_gait_isolation_and_soft_descent(self):
        from thunder_lab3.tasks.thunder.config import (
            FRESH_CALF_CLIMB_LOWER_L1_SCALE,
            FRESH_CALF_CLIMB_LOWER_SCALE,
            FRESH_CALF_CLIMB_MIN_PITCH_UP_DEG,
            FRESH_CALF_DOWN_MAX_FWD_DEG,
            FRESH_CALF_DOWN_UPPER_L1_SCALE,
            FRESH_CALF_DOWN_UPPER_SCALE,
            FRESH_ROUGH_STRIDE_STUTTER_SCALE,
            FRESH_STAIR_EDGE_SLIP_WEIGHT,
            STAIRS_DOWN_IMPACT_L1_SCALE,
            STAIRS_DOWN_IMPACT_SCALE_N,
            STAIRS_DOWN_IMPACT_THRESHOLD_N,
            STAIRS_DOWN_MAX_VZ_MPS,
            STAIRS_DOWN_SOFT_DESCENT_MAX_PENALTY,
            STAIRS_DOWN_SOFT_DESCENT_WEIGHT,
        )
        self.assertAlmostEqual(FRESH_CALF_CLIMB_MIN_PITCH_UP_DEG, 10.0, places=6)
        self.assertAlmostEqual(FRESH_CALF_CLIMB_LOWER_SCALE, 1.0, places=6)
        self.assertAlmostEqual(FRESH_CALF_CLIMB_LOWER_L1_SCALE, 0.0, places=6)
        self.assertAlmostEqual(FRESH_CALF_DOWN_MAX_FWD_DEG, 48.0, places=6)
        self.assertAlmostEqual(FRESH_CALF_DOWN_UPPER_SCALE, 5.5, places=6)
        self.assertAlmostEqual(FRESH_CALF_DOWN_UPPER_L1_SCALE, 0.45, places=6)
        self.assertAlmostEqual(FRESH_ROUGH_STRIDE_STUTTER_SCALE, 0.60, places=6)
        self.assertAlmostEqual(FRESH_STAIR_EDGE_SLIP_WEIGHT, -3.0, places=6)
        self.assertAlmostEqual(STAIRS_DOWN_SOFT_DESCENT_WEIGHT, -0.75, places=6)
        self.assertAlmostEqual(STAIRS_DOWN_IMPACT_THRESHOLD_N, 550.0, places=6)
        self.assertAlmostEqual(STAIRS_DOWN_IMPACT_SCALE_N, 280.0, places=6)
        self.assertAlmostEqual(STAIRS_DOWN_IMPACT_L1_SCALE, 0.40, places=6)
        self.assertAlmostEqual(STAIRS_DOWN_MAX_VZ_MPS, 0.72, places=6)
        self.assertAlmostEqual(STAIRS_DOWN_SOFT_DESCENT_MAX_PENALTY, 7.0, places=6)

        class _Scene(dict):
            pass

        # 5 envs for calf_backward_splay_l2:
        # 0: stairs_up at Step 1 (pitch=-5d, FL folded -20d) -> base L2 only (0% Step-1 extra!)
        # 1: stairs_up mid-climb (pitch=-15d, FL folded -20d) -> 2.0*def^2 + 0.35*def
        # 2: stairs_up mid-climb mirror (pitch=-15d, FR folded -20d) -> exact mirror of env 1
        # 3: stairs_down (+68d rear-crutch on RR/RL) -> 2*(5.5*ex^2 + 0.45*ex)
        # 4: stairs_down (+46d healthy bent calves) -> exact 0.0
        p_deg = [-5.0, -15.0, -15.0, 20.0, 20.0]
        grav = torch.tensor(
            [[math.sin(math.radians(p)), 0.0, -math.cos(math.radians(p))] for p in p_deg],
            dtype=torch.float32,
        )
        q_id = mdp.quat_from_euler_xyz(torch.zeros(5), torch.zeros(5), torch.zeros(5))
        bpos = torch.zeros(5, 8, 3)
        bpos[:, 4:8, 0] = math.sin(math.radians(30.0))
        bpos[:, 4:8, 2] = -math.cos(math.radians(30.0))
        s20, c20 = math.sin(math.radians(-20.0)), math.cos(math.radians(-20.0))
        bpos[0, 5, 0], bpos[0, 5, 2] = s20, -c20
        bpos[1, 5, 0], bpos[1, 5, 2] = s20, -c20
        bpos[2, 4, 0], bpos[2, 4, 2] = s20, -c20
        s68, c68 = math.sin(math.radians(68.0)), math.cos(math.radians(68.0))
        bpos[3, 6, 0], bpos[3, 6, 2] = s68, -c68
        bpos[3, 7, 0], bpos[3, 7, 2] = s68, -c68
        s46, c46 = math.sin(math.radians(46.0)), math.cos(math.radians(46.0))
        bpos[4, 4:8, 0], bpos[4, 4:8, 2] = s46, -c46

        sc = _Scene(robot=NS(data=NS(body_pos_w=NS(torch=bpos), root_quat_w=NS(torch=q_id), projected_gravity_b=NS(torch=grav))))
        sc.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'pyramid_stairs_inv': None, 'pyramid_stairs': None})),
            terrain_types=torch.tensor([0, 0, 0, 1, 1]),
        )
        env = NS(scene=sc, num_envs=5, device='cpu', command_manager=NS(get_command=lambda _: torch.tensor([[0.8, 0.0, 0.0]] * 5)))
        tmasks = {
            'pyramid_stairs_inv': torch.tensor([True, True, True, False, False]),
            'pyramid_stairs': torch.tensor([False, False, False, True, True]),
        }
        with patch.object(mdp, 'get_terrain_masks', return_value=tmasks):
            out = mdp.calf_backward_splay_l2(
                env, NS(name='robot', body_ids=[0, 1, 2, 3]), NS(name='robot', body_ids=[4, 5, 6, 7]),
                min_calf_fwd_deg=8.0, max_calf_fwd_deg=52.0, upper_scale=2.5,
                command_name='base_velocity', reverse_min_calf_fwd_deg=-20.0,
                max_penalty=2.5,
                climb_terrains=('pyramid_stairs_inv',), climb_min_pitch_up_deg=10.0,
                climb_lower_scale=2.0, climb_lower_l1_scale=0.35,
                down_terrains=('pyramid_stairs',), down_max_calf_fwd_deg=48.0,
                down_upper_scale=5.5, down_upper_l1_scale=0.45,
            )
        df = math.sin(math.radians(8.0)) - s20
        ex68 = s68 - math.sin(math.radians(48.0))
        self.assertAlmostEqual(float(out[0]), df ** 2, places=5)
        self.assertAlmostEqual(float(out[1]), 2.0 * (df ** 2) + 0.35 * df, places=5)
        self.assertAlmostEqual(float(out[1]), float(out[2]), places=6)
        self.assertAlmostEqual(float(out[3]), 2.0 * (5.5 * (ex68 ** 2) + 0.45 * ex68), places=5)
        self.assertAlmostEqual(float(out[4]), 0.0, places=6)

        # Verify stairs_down_soft_descent impact_l1_scale=0.55 & strict stairs_down isolation
        f_hist = torch.zeros(3, 2, 4, 3)
        f_hist[:, :, :, 2] = 200.0
        f_hist[0, 0, 0, 2] = 780.0  # 1.0*scale excess above 520N on stairs_down -> 1.0^2 + 0.55*1.0 = 1.55
        f_hist[1, 0, 0, 2] = 780.0  # same impact on stairs_up -> exact 0.0!
        f_hist[2, 0, 0, 2] = 480.0  # soft landing < 520N on stairs_down -> 0.0
        sd_sensor = NS(data=NS(net_normal_forces_w=NS(torch=f_hist[:, 0]), net_normal_forces_w_history=NS(torch=f_hist)))
        sc_sd = _Scene(robot=NS(data=NS(
            root_lin_vel_b=NS(torch=torch.zeros(3, 3)),
            root_ang_vel_b=NS(torch=torch.zeros(3, 3)),
            projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 3)),
        )))
        sc_sd.sensors = {'contact_forces': sd_sensor}
        sc_sd.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'pyramid_stairs': None, 'pyramid_stairs_inv': None})),
            terrain_types=torch.tensor([0, 1, 0]),
        )
        env_sd = NS(scene=sc_sd, num_envs=3, device='cpu')
        with patch.object(mdp, 'get_terrain_masks', return_value={
            'pyramid_stairs': torch.tensor([True, False, True]),
            'pyramid_stairs_inv': torch.tensor([False, True, False]),
        }):
            sd_out = mdp.stairs_down_soft_descent(
                env_sd, NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                force_threshold=10.0, impact_threshold_n=520.0, impact_scale_n=260.0,
                impact_l1_scale=0.55, max_vz_mps=0.65, max_penalty=8.0,
            )
        self.assertAlmostEqual(float(sd_out[0]), 1.55, places=5)
        self.assertAlmostEqual(float(sd_out[1]), 0.0, places=6)
        self.assertAlmostEqual(float(sd_out[2]), 0.0, places=6)

    def test_v0119_exact_v0116_stairs_lr_floor_flat_lock_and_l9_student_boost(self):
        from thunder_lab3.tasks.thunder.config import (
            DESIRED_KL_FINAL,
            FRESH_BASE_BELLY_CONTACT_WEIGHT,
            FRESH_CALF_CLIMB_INV_DEG,
            FRESH_CALF_CLIMB_INV_L1_SCALE,
            FRESH_CALF_CLIMB_INV_L2_SCALE,
            FRESH_CALF_CLIMB_INV_MAX_PENALTY,
            FRESH_CLIMB_MAX_KNEE_ABOVE_HIP_M,
            FRESH_HEIGHT_CLIMB_UPPER_TOL_M,
            FRESH_HILL_HOLD_AIRBORNE_SCALE,
            FRESH_HILL_HOLD_LEG_VEL_SCALE,
            MIN_LEARNING_RATE,
            STAIR_UP_HIGH_LEVEL_ANCHOR_FRACTION,
            STAIR_UP_LOW_LEVEL_FAST_STRAIGHT_PROB,
            STUDENT_DISTILL_TEACHER_RATIO,
            WARMSTART_DESIRED_KL_INIT,
        )
        from thunder_lab3.tasks.thunder.rsl_rl_cfg import ThunderFreshMoeCtsRunnerCfg

        self.assertAlmostEqual(MIN_LEARNING_RATE, 2.0e-5, places=8)
        self.assertAlmostEqual(WARMSTART_DESIRED_KL_INIT, 0.0075, places=6)
        self.assertAlmostEqual(DESIRED_KL_FINAL, 0.006, places=6)
        self.assertAlmostEqual(FRESH_CLIMB_MAX_KNEE_ABOVE_HIP_M, 0.04, places=6)
        self.assertAlmostEqual(FRESH_CALF_CLIMB_INV_DEG, 0.0, places=6)
        self.assertAlmostEqual(FRESH_CALF_CLIMB_INV_L2_SCALE, 0.0, places=6)
        self.assertAlmostEqual(FRESH_CALF_CLIMB_INV_L1_SCALE, 0.0, places=6)
        self.assertAlmostEqual(FRESH_CALF_CLIMB_INV_MAX_PENALTY, 4.0, places=6)
        self.assertAlmostEqual(FRESH_HILL_HOLD_AIRBORNE_SCALE, 0.0, places=6)
        self.assertAlmostEqual(FRESH_HILL_HOLD_LEG_VEL_SCALE, 0.0, places=6)
        self.assertAlmostEqual(FRESH_HEIGHT_CLIMB_UPPER_TOL_M, 0.035, places=6)
        self.assertAlmostEqual(FRESH_BASE_BELLY_CONTACT_WEIGHT, -3.5, places=6)
        self.assertAlmostEqual(STAIR_UP_LOW_LEVEL_FAST_STRAIGHT_PROB, 0.0, places=6)
        self.assertAlmostEqual(STAIR_UP_HIGH_LEVEL_ANCHOR_FRACTION, 0.18, places=6)
        self.assertAlmostEqual(STUDENT_DISTILL_TEACHER_RATIO, 0.40, places=6)
        runner_cfg = ThunderFreshMoeCtsRunnerCfg()
        self.assertAlmostEqual(runner_cfg.algorithm.min_learning_rate, 2.0e-5, places=8)
        self.assertAlmostEqual(runner_cfg.algorithm.student_distill_teacher_ratio, 0.40, places=6)
        fresh = FreshRewardsCfg()
        self.assertNotIn('climb_inv_l2_scale', fresh.calf_backward_splay_l2.params)
        self.assertNotIn('climb_max_knee_above_hip_m', fresh.knee_above_chassis_l2.params)
        self.assertNotIn('hill_hold_scale', fresh.smooth_wheel_airborne_penalty.params)
        self.assertNotIn('hill_hold_scale', fresh.leg_joint_vel_l2.params)
        self.assertIn('flat', fresh.stair_wheel_lock_l2.params['hill_hold_terrains'])

        class _Scene(dict):
            pass

        q_id = mdp.quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.zeros(4))
        # 1. knee_above_chassis_l2: +10cm knee is 0 on stairs_up (+11cm cap) but penalized on flat (+4cm cap)
        kpos = torch.zeros(4, 8, 3)
        kpos[:, 4:8, 2] = 0.10  # all 4 knees at +10 cm above hip
        kpos[3, 4, 2] = 0.13    # one knee at +13 cm on stairs_up -> (0.02)^2
        sc_k = _Scene(robot=NS(data=NS(body_pos_w=NS(torch=kpos), root_quat_w=NS(torch=q_id))))
        sc_k.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None, 'pyramid_stairs_inv': None})),
            terrain_types=torch.tensor([0, 1, 1, 1]),
        )
        env_k = NS(scene=sc_k, num_envs=4, device='cpu')
        with patch.object(mdp, 'get_terrain_masks', return_value={
            'flat': torch.tensor([True, False, False, False]),
            'pyramid_stairs_inv': torch.tensor([False, True, True, True]),
        }):
            kv = mdp.knee_above_chassis_l2(
                env_k, NS(name='robot', body_ids=[0, 1, 2, 3]), NS(name='robot', body_ids=[4, 5, 6, 7]),
                max_knee_above_hip_m=0.04, climb_terrains=('pyramid_stairs_inv',),
                climb_max_knee_above_hip_m=0.11,
            )
        self.assertAlmostEqual(float(kv[0]), 4.0 * (0.06 ** 2), places=6)
        self.assertAlmostEqual(float(kv[1]), 0.0, places=6)
        self.assertAlmostEqual(float(kv[3]), 0.02 ** 2, places=6)

        # 2. calf_backward_splay_l2 climb_inv: 0 extra at +4 deg (Step-1), fires at -25 deg fwd, 0 extra on reverse & L/R mirror
        bpos = torch.zeros(4, 8, 3)
        bpos[:, 4:8, 0] = math.sin(math.radians(30.0)); bpos[:, 4:8, 2] = -math.cos(math.radians(30.0))
        s4, c4 = math.sin(math.radians(4.0)), math.cos(math.radians(4.0))
        s25, c25 = math.sin(math.radians(-25.0)), math.cos(math.radians(-25.0))
        bpos[0, 4, 0], bpos[0, 4, 2] = s4, -c4     # +4 deg -> base L2 only, 0 extra climb_inv!
        bpos[1, 4, 0], bpos[1, 4, 2] = s25, -c25   # FR -25 deg fwd stairs_up -> base + extra inv
        bpos[2, 5, 0], bpos[2, 5, 2] = s25, -c25   # FL -25 deg mirror of env 1
        bpos[3, 4, 0], bpos[3, 4, 2] = s25, -c25   # FR -25 deg reverse climb (-0.5 m/s) -> 0 extra inv
        sc_c = _Scene(robot=NS(data=NS(body_pos_w=NS(torch=bpos), root_quat_w=NS(torch=q_id))))
        sc_c.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'pyramid_stairs_inv': None})),
            terrain_types=torch.zeros(4, dtype=torch.long),
        )
        cmds_c = torch.tensor([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0], [0.8, 0.0, 0.0], [-0.5, 0.0, 0.0]])
        env_c = NS(scene=sc_c, num_envs=4, device='cpu', command_manager=NS(get_command=lambda _: cmds_c))
        with patch.object(mdp, 'get_terrain_masks', return_value={'pyramid_stairs_inv': torch.tensor([True, True, True, True])}):
            cv = mdp.calf_backward_splay_l2(
                env_c, NS(name='robot', body_ids=[0, 1, 2, 3]), NS(name='robot', body_ids=[4, 5, 6, 7]),
                min_calf_fwd_deg=8.0, max_calf_fwd_deg=52.0, upper_scale=2.5,
                command_name='base_velocity', reverse_min_calf_fwd_deg=-20.0,
                climb_inv_terrains=('pyramid_stairs_inv',), climb_inv_deg=0.0,
                climb_inv_l2_scale=2.0, climb_inv_l1_scale=0.25, climb_inv_max_penalty=4.0,
            )
        d4 = math.sin(math.radians(8.0)) - s4
        d25 = math.sin(math.radians(8.0)) - s25
        inv25 = -s25
        d25_rev = math.sin(math.radians(-20.0)) - s25
        self.assertAlmostEqual(float(cv[0]), d4 ** 2, places=6)
        self.assertAlmostEqual(float(cv[1]), d25 ** 2 + 2.0 * (inv25 ** 2) + 0.25 * inv25, places=5)
        self.assertAlmostEqual(float(cv[1]), float(cv[2]), places=6)
        self.assertAlmostEqual(float(cv[3]), d25_rev ** 2, places=6)

        # 3. Hill-hold airborne & leg-vel lock: fires on parked stair (cmd=0), exact 0 extra when moving on stair
        f_w = torch.zeros(2, 4, 3)
        f_w[:, :3, 2] = 120.0  # 1 wheel airborne in both envs
        jvel = torch.ones(2, 12)
        sc_hh = _Scene(robot=NS(data=NS(joint_vel=NS(torch=jvel))))
        sc_hh.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w=NS(torch=f_w)))}
        sc_hh.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'pyramid_stairs_inv': None})),
            terrain_types=torch.zeros(2, dtype=torch.long),
        )
        cmds_hh = torch.tensor([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]])
        env_hh = NS(scene=sc_hh, num_envs=2, device='cpu', command_manager=NS(get_command=lambda _: cmds_hh))
        with patch.object(mdp, 'get_terrain_masks', return_value={'pyramid_stairs_inv': torch.tensor([True, True])}):
            air_v = mdp.smooth_wheel_airborne_penalty(
                env_hh, NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                smooth_terrains=('flat',), command_name='base_velocity',
                hill_hold_terrains=('pyramid_stairs_inv',), hill_hold_cmd_max=0.05, hill_hold_scale=2.0,
            )
            vel_v = mdp.smooth_terrain_leg_vel_l2(
                env_hh, NS(name='robot', joint_ids=list(range(12))),
                smooth_scale=20.0, smooth_terrains=('flat',), command_name='base_velocity',
                flat_turn_smooth_scale=2.0, turn_cmd_threshold=0.15,
                hill_hold_terrains=('pyramid_stairs_inv',), hill_hold_cmd_max=0.05, hill_hold_scale=8.0,
            )
        self.assertAlmostEqual(float(air_v[0]), 2.0, places=6)
        self.assertAlmostEqual(float(air_v[1]), 0.0, places=6)
        self.assertAlmostEqual(float(vel_v[0]), 8.0 * 12.0, places=6)
        self.assertAlmostEqual(float(vel_v[1]), 1.0 * 12.0, places=6)

        # 4. Flat zero-cmd wheel lock in stair_wheel_lock_l2: fires at cmd=0 on flat (>8mm/s), exact 0.0 when moving on flat
        wvel_f = torch.tensor([[0.5, -0.5, 0.5, -0.5], [10.0, -10.0, 10.0, -10.0]])  # 0.05 m/s parked, 1.0 m/s moving
        fw_f = torch.zeros(2, 4, 3)
        fw_f[:, :, 2] = 120.0
        sc_fl = _Scene(robot=NS(data=NS(joint_vel=NS(torch=wvel_f))))
        sc_fl.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w=NS(torch=fw_f)))}
        sc_fl.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None})),
            terrain_types=torch.zeros(2, dtype=torch.long),
        )
        cmds_fl = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        env_fl = NS(scene=sc_fl, num_envs=2, device='cpu', command_manager=NS(get_command=lambda _: cmds_fl))
        with patch.object(mdp, 'get_terrain_masks', return_value={'flat': torch.tensor([True, True])}):
            fl_v = mdp.stair_wheel_lock_l2(
                env_fl, NS(name='robot', joint_ids=[0, 1, 2, 3]), NS(name='contact_forces', body_ids=[0, 1, 2, 3]),
                command_name='base_velocity', stair_terrains=mdp.ORTHO_STEP_TERRAINS,
                wheel_radius_m=0.10, hill_hold_terrains=mdp.HILL_HOLD_TERRAINS + ('flat',),
                hill_hold_cmd_max=0.05, hill_hold_deadband_mps=0.008, hill_hold_scale=8.0, hill_hold_l1_scale=4.0,
            )
        err_f = 0.05 - 0.008
        self.assertAlmostEqual(float(fl_v[0]), 4.0 * (8.0 * err_f * err_f + 4.0 * err_f), places=6)
        self.assertAlmostEqual(float(fl_v[1]), 0.0, places=6)

    def test_v0122_surgical_step0_window_anti_bow_and_rear_stilt_guard(self):
        from thunder_lab3.tasks.thunder.config import (
            FRESH_CLIMB_ENTRY_FRONT_X,
            FRESH_CLIMB_ENTRY_MAX_COST,
            FRESH_CLIMB_ENTRY_MAX_TARGET_DEG,
            FRESH_CLIMB_ENTRY_MIN_CMD_VX,
            FRESH_CLIMB_ENTRY_MIN_STEP_M,
            FRESH_CLIMB_ENTRY_PITCH_L1_SCALE,
            FRESH_CLIMB_ENTRY_PITCH_RATIO,
            FRESH_CLIMB_ENTRY_PITCH_SCALE,
            FRESH_CLIMB_ENTRY_REAR_X,
            FRESH_CLIMB_ENTRY_WHEELBASE_M,
            FRESH_CLIMB_ENTRY_Y,
            FRESH_LOCAL_FLAT_X,
            FRESH_STAIR_ENTRY_MAX_REAR_HIP_H_M,
            FRESH_STAIR_ENTRY_REAR_STILT_L1_SCALE,
            FRESH_STAIR_ENTRY_REAR_STILT_MAX_PENALTY,
            FRESH_STAIR_ENTRY_REAR_STILT_WEIGHT,
            VERSION,
        )

        self.assertEqual(VERSION, "0.1.22")
        self.assertEqual(FRESH_LOCAL_FLAT_X, (-0.5, 0.55))
        self.assertEqual(FRESH_CLIMB_ENTRY_REAR_X, (-0.50, 0.12))
        self.assertEqual(FRESH_CLIMB_ENTRY_FRONT_X, (0.20, 0.52))
        self.assertAlmostEqual(FRESH_STAIR_ENTRY_REAR_STILT_WEIGHT, -80.0, places=6)
        self.assertAlmostEqual(FRESH_STAIR_ENTRY_MAX_REAR_HIP_H_M, 0.520, places=6)
        self.assertAlmostEqual(FRESH_STAIR_ENTRY_REAR_STILT_L1_SCALE, 0.25, places=6)
        self.assertAlmostEqual(FRESH_STAIR_ENTRY_REAR_STILT_MAX_PENALTY, 0.045, places=6)
        self.assertAlmostEqual(FRESH_CLIMB_ENTRY_PITCH_RATIO, 0.52, places=6)
        self.assertAlmostEqual(FRESH_CLIMB_ENTRY_MAX_TARGET_DEG, 10.0, places=6)
        self.assertAlmostEqual(FRESH_CLIMB_ENTRY_PITCH_SCALE, 8.0, places=6)
        self.assertAlmostEqual(FRESH_CLIMB_ENTRY_PITCH_L1_SCALE, 0.60, places=6)
        self.assertAlmostEqual(FRESH_CLIMB_ENTRY_MAX_COST, 0.40, places=6)

        class _Scene(dict):
            pass

        # 7 scanner rays: 4 rear+belly in [-0.50, +0.12] (-0.4, -0.2, 0.0, +0.1) and 3 front in [+0.20, +0.52] (+0.2, +0.4, +0.5)
        ray_xy = torch.tensor([
            [-0.40, -0.20, 0.0], [-0.20, 0.00, 0.0], [0.00, 0.00, 0.0], [0.10, 0.20, 0.0],
            [0.20, -0.20, 0.0], [0.40, 0.00, 0.0], [0.50, 0.20, 0.0],
        ])

        # 1) stair_entry_rear_stilt_l2: 11 cases including flat pit (env 10, no front step -> 0.0)
        #    and Step 1-2 belly crossing (env 4, +0.10 m ray hits step -> auto-off 0.0!).
        n_s = 11
        hits_s = torch.zeros(n_s, 7, 3)
        hits_s[:10, 4:, 2] = 0.22  # front step present for envs 0..9; env 10 is flat pit (all 0.0)
        hits_s[4, 3, 2] = 0.22     # env 4: +0.10 m ray hits Step 0 (x >= 1.10 m, Step 1-2 -> auto-off!)
        bpos_s = torch.zeros(n_s, 4, 3)
        bpos_s[:, :, 2] = 0.500
        bpos_s[1, 2:4, 2] = 0.520          # deadband edge -> exact 0.0
        bpos_s[2, 2, 2], bpos_s[2, 3, 2] = 0.580, 0.560  # RR +6cm, RL +4cm stilt
        bpos_s[3, 2, 2], bpos_s[3, 3, 2] = 0.560, 0.580  # exact L/R mirror of env 2
        bpos_s[4:9, 2:4, 2] = 0.600        # stilts on Step 1-2 / reverse / stand / flat / down -> all 0.0
        bpos_s[9, 2:4, 2] = 0.900          # extreme stilt -> clamped at max_penalty=0.045
        bpos_s[10, 2:4, 2] = 0.600         # flat pit before Step 0 -> exact 0.0!
        cmds_s = torch.tensor([[0.8, 0.0, 0.0]] * n_s)
        cmds_s[5, 0] = -0.5                # reverse climb
        cmds_s[6, 0] = 0.0                 # standing hill-hold
        g_up = torch.tensor([[0.0, 0.0, -1.0]] * n_s)
        sc_s = _Scene(robot=NS(data=NS(body_pos_w=NS(torch=bpos_s), projected_gravity_b=NS(torch=g_up))))
        sc_s.sensors = {
            'height_scanner': NS(
                cfg=NS(pattern_cfg=NS(resolution=0.1)),
                ray_starts=NS(torch=ray_xy.unsqueeze(0).repeat(n_s, 1, 1)),
                data=NS(ray_hits_w=NS(torch=hits_s)),
            )
        }
        sc_s.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={
                'pyramid_stairs_inv': None, 'flat': None, 'pyramid_stairs': None,
            })),
            terrain_types=torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 2, 0, 0]),
        )
        env_s = NS(scene=sc_s, num_envs=n_s, device='cpu', command_manager=NS(get_command=lambda _: cmds_s))
        masks_s = {
            'pyramid_stairs_inv': torch.tensor([True, True, True, True, True, True, True, False, False, True, True]),
            'flat': torch.tensor([False, False, False, False, False, False, False, True, False, False, False]),
            'pyramid_stairs': torch.tensor([False, False, False, False, False, False, False, False, True, False, False]),
        }
        with patch.object(mdp, 'get_terrain_masks', return_value=masks_s):
            sv = mdp.stair_entry_rear_stilt_l2(
                env_s, NS(name='robot', body_ids=[0, 1, 2, 3]), NS(name='height_scanner'),
                command_name='base_velocity', climb_terrains=mdp.STAIRS_UP_TERRAINS,
                rear_x_range=FRESH_CLIMB_ENTRY_REAR_X, rear_y_range=FRESH_CLIMB_ENTRY_Y,
                rear_flat_max_ptp_m=0.03,
                front_x_range=FRESH_CLIMB_ENTRY_FRONT_X, min_step_m=FRESH_CLIMB_ENTRY_MIN_STEP_M,
                max_rear_hip_height_m=FRESH_STAIR_ENTRY_MAX_REAR_HIP_H_M,
                min_cmd_vx=FRESH_CLIMB_ENTRY_MIN_CMD_VX,
                l1_scale=FRESH_STAIR_ENTRY_REAR_STILT_L1_SCALE,
                max_penalty=FRESH_STAIR_ENTRY_REAR_STILT_MAX_PENALTY,
            )
        self.assertAlmostEqual(float(sv[0]), 0.0, places=6)
        self.assertAlmostEqual(float(sv[1]), 0.0, places=6)
        e_rr, e_rl = 0.06, 0.04
        exp_2 = 0.5 * ((e_rr ** 2 + 0.25 * e_rr) + (e_rl ** 2 + 0.25 * e_rl))
        self.assertAlmostEqual(float(sv[2]), exp_2, places=6)
        self.assertAlmostEqual(float(sv[3]), float(sv[2]), places=6)
        for idx in (4, 5, 6, 7, 8, 10):
            self.assertAlmostEqual(float(sv[idx]), 0.0, places=6)
        self.assertAlmostEqual(float(sv[9]), 0.045, places=6)

        # 2) excess_tilt_l2 Step-0 surgical nose-up guidance: 8 cases.
        def _g_pr(p_deg, r_deg=0.0):
            p, r = math.radians(p_deg), math.radians(r_deg)
            return [math.sin(p), math.sin(r) * math.cos(p), -math.cos(p) * math.cos(r)]

        n_p = 8
        hits_p = torch.zeros(n_p, 7, 3)
        hits_p[1:, 6, 2] = 0.22   # +0.50 m ray hits 22 cm Step 0 right on tire contact (env 0 stays flat pit!)
        hits_p[4, 3, 2] = 0.22    # env 4: +0.10 m ray hits Step 0 (x >= 1.10 m -> auto-off!)
        g_p = torch.tensor([
            _g_pr(0.0),         # env 0: flat pit before Step 0 -> 0.0
            _g_pr(-1.8, 0.5),   # env 1: Step-0 flat-bowed (-1.8 deg < 9.7 deg nose-up target) -> penalized
            _g_pr(-1.8, -0.5),  # env 2: exact L/R mirror of env 1
            _g_pr(-10.5),       # env 3: proud nose-up (-10.5 deg >= 9.7 deg target) -> exact 0.0
            _g_pr(-1.8),        # env 4: Step 1-2 (+0.10 m ray on step) -> exact 0.0
            _g_pr(15.0),        # env 5: reverse climb tail-up (+15 deg nose-down) -> exact 0.0
            _g_pr(0.0),         # env 6: standing hill-hold -> exact 0.0
            _g_pr(0.0),         # env 7: downstairs -> exact 0.0
        ])
        cmds_p = torch.tensor([[0.8, 0.0, 0.0]] * n_p)
        cmds_p[5, 0] = -0.5
        cmds_p[6, 0] = 0.0
        sc_p = _Scene(robot=NS(data=NS(projected_gravity_b=g_p)))
        sc_p.sensors = {
            'height_scanner': NS(
                cfg=NS(pattern_cfg=NS(resolution=0.1)),
                ray_starts=NS(torch=ray_xy.unsqueeze(0).repeat(n_p, 1, 1)),
                data=NS(ray_hits_w=NS(torch=hits_p)),
            )
        }
        sc_p.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={
                'pyramid_stairs_inv': None, 'pyramid_stairs': None,
            })),
            terrain_types=torch.tensor([0, 0, 0, 0, 0, 0, 0, 1]),
        )
        env_p = NS(scene=sc_p, num_envs=n_p, device='cpu', command_manager=NS(get_command=lambda _: cmds_p))
        masks_p = {
            'pyramid_stairs_inv': torch.tensor([True, True, True, True, True, True, True, False]),
            'pyramid_stairs': torch.tensor([False, False, False, False, False, False, False, True]),
        }
        with patch.object(mdp, 'get_terrain_masks', return_value=masks_p):
            pv = mdp.excess_tilt_l2(
                env_p, max_pitch_deg=42.0, max_roll_deg=1.5, max_pitch_down_deg=26.0,
                pitch_down_scale=5.0, roll_scale=4.5,
                climb_max_pitch_down_deg=1.0, climb_pitch_down_scale=8.0,
                climb_terrains=mdp.STAIRS_UP_TERRAINS, command_name='base_velocity',
                climb_entry_height_sensor_cfg=NS(name='height_scanner'),
                climb_entry_rear_x=FRESH_CLIMB_ENTRY_REAR_X,
                climb_entry_front_x=FRESH_CLIMB_ENTRY_FRONT_X,
                climb_entry_y=FRESH_CLIMB_ENTRY_Y,
                climb_entry_rear_flat_max_ptp_m=0.03,
                climb_entry_min_step_m=FRESH_CLIMB_ENTRY_MIN_STEP_M,
                climb_entry_min_cmd_vx=FRESH_CLIMB_ENTRY_MIN_CMD_VX,
                climb_entry_wheelbase_m=FRESH_CLIMB_ENTRY_WHEELBASE_M,
                climb_entry_pitch_ratio=FRESH_CLIMB_ENTRY_PITCH_RATIO,
                climb_entry_max_target_deg=FRESH_CLIMB_ENTRY_MAX_TARGET_DEG,
                climb_entry_pitch_scale=FRESH_CLIMB_ENTRY_PITCH_SCALE,
                climb_entry_pitch_l1_scale=FRESH_CLIMB_ENTRY_PITCH_L1_SCALE,
                climb_entry_max_cost=FRESH_CLIMB_ENTRY_MAX_COST,
            )
        target_22 = min(math.radians(10.0), 0.52 * math.atan2(0.22, 0.655))
        d_1 = math.radians(-1.8) + target_22
        exp_p1 = 8.0 * (d_1 ** 2) + 0.60 * d_1
        self.assertAlmostEqual(float(pv[0]), 0.0, places=6)
        self.assertAlmostEqual(float(pv[1]), exp_p1, places=5)
        self.assertAlmostEqual(float(pv[2]), float(pv[1]), places=6)
        for idx in (3, 4, 5, 6, 7):
            self.assertAlmostEqual(float(pv[idx]), 0.0, places=6)



if __name__=='__main__':unittest.main()
