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
    ThunderNewposeEnvCfg,ThunderNewposePlayEnvCfg,ThunderFreshEnvCfg,ThunderFreshPlayEnvCfg)
from thunder_lab3.tasks.thunder.config import (
    CONTACT_FORCE_THRESHOLD_N,EVAL_TERRAIN_MAP,FRESH_CALF_OVEREXT_SCALE,FRESH_CALF_SPLAY_WEIGHT,FRESH_EXCESS_TILT_WEIGHT,
    FRESH_FLAT_POSTURE_SCALE,FRESH_FLAT_TURN_LEG_VEL_SCALE,FRESH_GAIT_CONTACT_THRESHOLD_N,FRESH_GAIT_MIN_CMD_SPEED,
    FRESH_HIP_LATERAL_L2_SCALE,FRESH_HIP_POS_PENALTY_WEIGHT,
    FRESH_HIP_SPLAY_L2_WEIGHT,FRESH_HIP_STRAIGHT_SCALE,FRESH_HIP_SYM_L2_SCALE,
    FRESH_HIP_VEL_L2_WEIGHT,FRESH_HIP_VEL_LATERAL_SCALE,
    FRESH_JOINT_POS_PENALTY_WEIGHT,FRESH_JOINT_TORQUES_L2_WEIGHT,
    FRESH_KNEE_ABOVE_CHASSIS_WEIGHT,FRESH_LEG_JOINT_VEL_L2_WEIGHT,
    FRESH_LOCAL_FLAT_LEG_LOCK_L2_WEIGHT,FRESH_LOCAL_FLAT_MAX_PTP_M,FRESH_LOCAL_FLAT_SYM_SCALE,
    FRESH_LOCAL_FLAT_TURN_SCALE,FRESH_LOCAL_FLAT_X,FRESH_MAX_CALF_FWD_DEG,
    FRESH_MAX_KNEE_ABOVE_HIP_M,FRESH_MAX_PITCH_DEG,FRESH_MAX_PITCH_DOWN_DEG,FRESH_MAX_ROLL_DEG,
    FRESH_MAX_WHEEL_BEHIND_HIP_M,FRESH_MIN_CALF_FWD_DEG,FRESH_PITCH_DOWN_SCALE,
    FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_PITCH_DEG,FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_SCALE,
    FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_FRONT_SCALE,FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_PITCH_DEG,
    FRESH_ROUGH_DOUBLE_FLIGHT_MULTI_AIR_SCALE,
    FRESH_ROUGH_DOUBLE_FLIGHT_WEIGHT,FRESH_ROUGH_OVERHANG_MAX_AIR_S,FRESH_ROUGH_OVERHANG_PENALTY_WEIGHT,
    FRESH_ROUGH_STRIDE_MAX_AIR_S,FRESH_ROUGH_STRIDE_MIN_AIR_S,
    FRESH_ROUGH_STRIDE_REAR_SCALE,FRESH_ROUGH_STRIDE_RHYTHM_WEIGHT,FRESH_ROUGH_STRIDE_STUTTER_SCALE,
    FRESH_ROUGH_SWING_CLEARANCE_AHEAD_M,FRESH_ROUGH_SWING_CLEARANCE_ALLOW_SINGLE,
    FRESH_ROUGH_SWING_CLEARANCE_ENTRY_SCALE,FRESH_ROUGH_SWING_CLEARANCE_MAX_DOWN_PITCH_DEG,
    FRESH_ROUGH_SWING_CLEARANCE_OVER_TREAD_M,
    FRESH_ROUGH_SWING_CLEARANCE_TARGET_M,FRESH_ROUGH_SWING_CLEARANCE_WEIGHT,
    FRESH_ROUGH_TROT_GAIT_WEIGHT,
    FRESH_SMOOTH_LEG_VEL_SCALE,FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_LATERAL_SCALE,
    FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_MULTI_SCALE,
    FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_SCALE,
    FRESH_SMOOTH_WHEEL_AIRBORNE_SLOPE_SCALE,
    FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD,FRESH_SMOOTH_WHEEL_AIRBORNE_WEIGHT,
    FRESH_STAIR_DROP_EDGE_FINAL_UPDATE,FRESH_STAIR_DROP_EDGE_FINAL_WEIGHT,
    FRESH_STAIR_DROP_EDGE_START_UPDATE,FRESH_STAIR_DROP_EDGE_WEIGHT,
    FRESH_STAIR_EDGE_SLIP_MIN_CONTACT_S,FRESH_STAIR_EDGE_SLIP_WEIGHT,
    FRESH_STAIR_WHEEL_LOCK_AIR_DEADBAND_MPS,FRESH_STAIR_WHEEL_LOCK_AIR_SCALE,
    FRESH_STAIR_WHEEL_LOCK_DEADBAND_MPS,FRESH_STAIR_WHEEL_LOCK_GND_SCALE,
    FRESH_STAIR_WHEEL_LOCK_REVERSE_DEADBAND_MPS,FRESH_STAIR_WHEEL_LOCK_REVERSE_SCALE,
    FRESH_STAIR_WHEEL_LOCK_WEIGHT,
    FRESH_STAND_STILL_POSTURE_SCALE,FRESH_STRAIGHT_VY_L2_WEIGHT,FRESH_TRACK_YAW_STD,FRESH_TRACK_YAW_WEIGHT,
    FRESH_UNEVEN_STALL_MIN_CMD,FRESH_UNEVEN_STALL_MIN_RATIO,FRESH_UNEVEN_STALL_WEIGHT,
    FRESH_UNEVEN_STUMBLE_FINAL_UPDATE,FRESH_UNEVEN_STUMBLE_FINAL_WEIGHT,
    FRESH_UNEVEN_STUMBLE_FORCE_RATIO,FRESH_UNEVEN_STUMBLE_MIN_XY_N,
    FRESH_UNEVEN_STUMBLE_ORTHO_FORCE_SCALE_N,FRESH_UNEVEN_STUMBLE_ORTHO_GRACE_STEPS,
    FRESH_UNEVEN_STUMBLE_ORTHO_MIN_XY_N,
    FRESH_UNEVEN_STUMBLE_WALL_SCRUB_SCALE,FRESH_UNEVEN_STUMBLE_WEIGHT,
    FRESH_WHEEL_AIR_SPEED_MARGIN,FRESH_WHEEL_DAMPING,FRESH_WHEEL_GND_SLIP_DEADBAND,FRESH_WHEEL_GND_YAW_DEADBAND_SCALE,
    FRESH_WHEEL_RADIUS_M,
    FRESH_WHEEL_RETREAT_WEIGHT,FRESH_WHEEL_REVERSE_SCALE,FRESH_WHEEL_REVERSE_YAW_SCALE,
    FRESH_WHEEL_SLIP_WEIGHT,
    FRESH_WHEEL_TORQUES_L2_WEIGHT,FRESH_WHEEL_YAW_MARGIN_SCALE,
    MAX_INIT_TERRAIN_LEVEL,RANDOM_ROUGH_PROPORTION,SOLVER_NJMAX,
    STAIR_STEP_WIDTH_RANGE,STAIRS_UP_PROPORTION,TERRAIN_SCHEMA,
    UNDESIRED_CONTACT_FINAL_UPDATE,UNDESIRED_CONTACT_FINAL_WEIGHT,UNDESIRED_CONTACT_THRESHOLD_N,
    UNDESIRED_CONTACT_WEIGHT)
from thunder_lab3.tasks.thunder.mdp.terms import HeightOptions
from thunder_lab3.tasks.thunder.terrain import (terrain_cfg,pyramid_slope,gradual_random_grid_terrain,
    ThunderExactStairsGenerator)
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
        self.assertIs(fresh.scene.terrain.terrain_generator.sub_terrains['boxes'].function,gradual_random_grid_terrain)
        self.assertEqual(fresh.scene.terrain.terrain_generator.sub_terrains['boxes'].grid_height_range,(.01,.20))
        self.assertIsNot(legacy.scene.terrain.terrain_generator.sub_terrains['boxes'].function,gradual_random_grid_terrain)
        self.assertEqual((fresh.height_weight,fresh.hip_extra_weight),(-1.,0.))
        self.assertEqual((legacy.height_weight,legacy.hip_extra_weight),(0.,0.))
        from isaaclab.envs import mdp as lab_mdp
        self.assertEqual(fresh.rewards.contact_forces.params['threshold'],CONTACT_FORCE_THRESHOLD_N)
        self.assertEqual(legacy.rewards.contact_forces.params['threshold'],450.)
        self.assertIs(fresh.rewards.undesired_contacts.func,lab_mdp.undesired_contacts)
        self.assertIs(legacy.rewards.undesired_contacts.func,mdp.nonwheel_contact_cost)
        self.assertEqual(fresh.rewards.undesired_contacts.weight,UNDESIRED_CONTACT_WEIGHT)
        self.assertEqual(fresh.rewards.undesired_contacts.params['threshold'],UNDESIRED_CONTACT_THRESHOLD_N)
        self.assertEqual(fresh.curriculum.undesired_contacts.params,dict(
            term_name='undesired_contacts',initial_weight=UNDESIRED_CONTACT_WEIGHT,
            final_weight=UNDESIRED_CONTACT_FINAL_WEIGHT,start_it=0,end_it=UNDESIRED_CONTACT_FINAL_UPDATE))
        self.assertIs(fresh.terminations.terrain_tile_exit.func,mdp.terrain_tile_exit)
        self.assertTrue(fresh.terminations.terrain_tile_exit.time_out)
        self.assertFalse(fresh.terminations.body_inverted.time_out)
        self.assertIsNone(fresh.terminations.leg_contact)
        self.assertIs(legacy.terminations.leg_contact.func,mdp.leg_contact_failure)
        self.assertEqual(fresh.scene.terrain.terrain_generator.sub_terrains['pyramid_stairs_inv'].proportion,STAIRS_UP_PROPORTION)
        self.assertEqual(fresh.scene.terrain.terrain_generator.sub_terrains['random_rough'].proportion,RANDOM_ROUGH_PROPORTION)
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
        self.assertEqual(fresh.height_options.target_height,POSE_CONTACT_HEIGHT)
        self.assertEqual(fresh.height_options.tolerance,.02)
        self.assertEqual(fresh.height_options.max_reference_speed,.5)
        self.assertEqual(fresh.height_options.max_reference_lag,.1)
        self.assertEqual(fresh.height_options.min_valid_fraction,.8)
        self.assertEqual(fresh.rewards.cropped_ground_height.weight,-1.)
        self.assertFalse(hasattr(legacy.rewards,'cropped_ground_height'))
        self.assertEqual(fresh.curriculum.base_linear_velocity_z.params,
            dict(term_name='lin_vel_z_l2',initial_weight=-2.,final_weight=0.,start_it=0,end_it=1500))
        self.assertEqual(fresh.curriculum.base_height.params,
            dict(term_name='cropped_ground_height',initial_weight=-1.,final_weight=-10.,start_it=0,end_it=5000))
        self.assertEqual(fresh.curriculum.uneven_stumble.params,
            dict(term_name='uneven_wheel_stumble_penalty',initial_weight=FRESH_UNEVEN_STUMBLE_WEIGHT,
                 final_weight=FRESH_UNEVEN_STUMBLE_FINAL_WEIGHT,start_it=0,end_it=FRESH_UNEVEN_STUMBLE_FINAL_UPDATE))
        self.assertEqual(fresh.curriculum.stair_drop_edge.params,
            dict(term_name='stair_drop_edge_penalty',initial_weight=FRESH_STAIR_DROP_EDGE_WEIGHT,
                 final_weight=FRESH_STAIR_DROP_EDGE_FINAL_WEIGHT,start_it=FRESH_STAIR_DROP_EDGE_START_UPDATE,
                 end_it=FRESH_STAIR_DROP_EDGE_FINAL_UPDATE))
        self.assertFalse(hasattr(legacy.curriculum,'base_height'))
        fresh.scene.robot.init_state.joint_pos['fr_thigh_joint']=0.
        fresh.height_options.target_height=.5
        self.assertEqual(other.scene.robot.init_state.joint_pos,POSE)
        self.assertEqual(other.height_options.target_height,POSE_CONTACT_HEIGHT)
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
        self.assertEqual(cfg.curriculum.base_height.params['final_weight'],-5.)

    def test_playback_disables_new_uncertainty_without_mutating_training(self):
        with patch('thunder_lab3.tasks.thunder.env_cfg.robot_cfg',return_value=None), \
                patch('thunder_lab3.tasks.thunder.env_cfg.fresh_actions_cfg',return_value=None):
            play=ThunderFreshPlayEnvCfg();train=ThunderFreshEnvCfg()
        self.assertFalse(play.observations.policy.enable_corruption)
        self.assertFalse(play.observations.single_obs.enable_corruption)
        self.assertTrue(train.observations.policy.enable_corruption)
        self.assertIsNone(play.sim.physics.solver_cfg.body_com_buckets)
        self.assertIsNotNone(train.sim.physics.solver_cfg.body_com_buckets)
        for name in vars(train.events):
            if name.startswith('randomize_'):
                self.assertIsNotNone(getattr(train.events,name))
                self.assertIsNone(getattr(play.events,name))

    def test_fresh_reward_changes_remove_contact_onset_bonus_and_unverified_mirror(self):
        old=RewardsCfg();fresh=FreshRewardsCfg()
        def weights(cfg):return {k:v.weight for k,v in vars(cfg).items() if hasattr(v,'weight') and v.weight}
        from go2_rl_lab.tasks.mixed.env_cfg import RewardsCfg as Go2RewardsCfg
        official=Go2RewardsCfg()
        for name in ('track_lin_vel_xy_exp','joint_acc_l2','joint_power',
                'joint_pos_limits','action_rate_l2','action_smoothness_l2'):
            expected=getattr(official,name).weight
            self.assertEqual(getattr(fresh,name).weight,getattr(expected,'newton_mjwarp',expected),name)
        self.assertEqual(fresh.track_ang_vel_z_exp.weight,FRESH_TRACK_YAW_WEIGHT)
        self.assertEqual(fresh.joint_torques_l2.weight,FRESH_JOINT_TORQUES_L2_WEIGHT)
        self.assertEqual(old.joint_torques_l2.weight,-3.e-5)
        self.assertEqual(fresh.wheel_torques_l2.weight,FRESH_WHEEL_TORQUES_L2_WEIGHT)
        self.assertEqual(old.wheel_torques_l2.weight,-.0015)
        self.assertEqual(fresh.contact_forces.params['threshold'],CONTACT_FORCE_THRESHOLD_N)
        self.assertEqual(old.contact_forces.params['threshold'],450.)
        self.assertIs(fresh.hip_pos_penalty_l1.func,mdp.hip_deviation_l1)
        self.assertEqual(fresh.hip_pos_penalty_l1.weight,FRESH_HIP_POS_PENALTY_WEIGHT)
        self.assertEqual(fresh.hip_pos_penalty_l1.params['straight_scale'],FRESH_HIP_STRAIGHT_SCALE)
        self.assertIs(fresh.hip_splay_l2.func,mdp.hip_deviation_l2)
        self.assertEqual(fresh.hip_splay_l2.weight,FRESH_HIP_SPLAY_L2_WEIGHT)
        self.assertEqual(fresh.hip_splay_l2.params['lateral_scale'],FRESH_HIP_LATERAL_L2_SCALE)
        self.assertEqual(fresh.hip_splay_l2.params['sym_scale'],FRESH_HIP_SYM_L2_SCALE)
        self.assertFalse(hasattr(old,'hip_splay_l2'))
        self.assertIs(fresh.straight_hip_vel_l2.func,mdp.straight_hip_vel_l2)
        self.assertEqual(fresh.straight_hip_vel_l2.weight,FRESH_HIP_VEL_L2_WEIGHT)
        self.assertEqual(fresh.straight_hip_vel_l2.params['lateral_scale'],FRESH_HIP_VEL_LATERAL_SCALE)
        self.assertFalse(hasattr(old,'straight_hip_vel_l2'))
        self.assertIs(fresh.straight_lateral_vel_l2.func,mdp.straight_lateral_vel_l2)
        self.assertEqual(fresh.straight_lateral_vel_l2.weight,FRESH_STRAIGHT_VY_L2_WEIGHT)
        self.assertFalse(hasattr(old,'straight_lateral_vel_l2'))
        self.assertIs(fresh.excess_tilt_l2.func,mdp.excess_tilt_l2)
        self.assertEqual(fresh.excess_tilt_l2.weight,FRESH_EXCESS_TILT_WEIGHT)
        self.assertEqual(fresh.excess_tilt_l2.params,{
            'max_pitch_deg':FRESH_MAX_PITCH_DEG,'max_roll_deg':FRESH_MAX_ROLL_DEG,
            'max_pitch_down_deg':FRESH_MAX_PITCH_DOWN_DEG,'pitch_down_scale':FRESH_PITCH_DOWN_SCALE})
        self.assertFalse(hasattr(old,'excess_tilt_l2'))
        self.assertIs(fresh.joint_pos_penalty_l1.func,mdp.flat_rolling_posture_l1)
        self.assertEqual(fresh.joint_pos_penalty_l1.weight,FRESH_JOINT_POS_PENALTY_WEIGHT)
        self.assertEqual(fresh.joint_pos_penalty_l1.params['flat_moving_scale'],FRESH_FLAT_POSTURE_SCALE)
        self.assertEqual(fresh.joint_pos_penalty_l1.params['stand_still_scale'],FRESH_STAND_STILL_POSTURE_SCALE)
        self.assertEqual(fresh.joint_pos_penalty_l1.params['local_flat_x'],FRESH_LOCAL_FLAT_X)
        self.assertEqual(fresh.joint_pos_penalty_l1.params['local_flat_max_ptp_m'],FRESH_LOCAL_FLAT_MAX_PTP_M)
        self.assertIs(fresh.local_flat_leg_lock_l2.func,mdp.local_flat_leg_lock_l2)
        self.assertEqual(fresh.local_flat_leg_lock_l2.weight,FRESH_LOCAL_FLAT_LEG_LOCK_L2_WEIGHT)
        self.assertEqual(fresh.local_flat_leg_lock_l2.params['local_flat_x'],FRESH_LOCAL_FLAT_X)
        self.assertEqual(fresh.local_flat_leg_lock_l2.params['local_flat_max_ptp_m'],FRESH_LOCAL_FLAT_MAX_PTP_M)
        self.assertEqual(fresh.local_flat_leg_lock_l2.params['sym_scale'],FRESH_LOCAL_FLAT_SYM_SCALE)
        self.assertEqual(fresh.local_flat_leg_lock_l2.params['turn_scale'],FRESH_LOCAL_FLAT_TURN_SCALE)
        self.assertFalse(hasattr(old,'local_flat_leg_lock_l2'))
        self.assertIs(fresh.calf_backward_splay_l2.func,mdp.calf_backward_splay_l2)
        self.assertEqual(fresh.calf_backward_splay_l2.weight,FRESH_CALF_SPLAY_WEIGHT)
        self.assertEqual(fresh.calf_backward_splay_l2.params['min_calf_fwd_deg'],FRESH_MIN_CALF_FWD_DEG)
        self.assertEqual(fresh.calf_backward_splay_l2.params['max_calf_fwd_deg'],FRESH_MAX_CALF_FWD_DEG)
        self.assertEqual(fresh.calf_backward_splay_l2.params['upper_scale'],FRESH_CALF_OVEREXT_SCALE)
        self.assertFalse(hasattr(old,'calf_backward_splay_l2'))
        self.assertIs(fresh.wheel_backward_retreat_l2.func,mdp.wheel_backward_retreat_l2)
        self.assertEqual(fresh.wheel_backward_retreat_l2.weight,FRESH_WHEEL_RETREAT_WEIGHT)
        self.assertEqual(fresh.wheel_backward_retreat_l2.params['max_behind_hip_m'],FRESH_MAX_WHEEL_BEHIND_HIP_M)
        self.assertFalse(hasattr(old,'wheel_backward_retreat_l2'))
        self.assertIs(fresh.knee_above_chassis_l2.func,mdp.knee_above_chassis_l2)
        self.assertEqual(fresh.knee_above_chassis_l2.weight,FRESH_KNEE_ABOVE_CHASSIS_WEIGHT)
        self.assertEqual(fresh.knee_above_chassis_l2.params['max_knee_above_hip_m'],FRESH_MAX_KNEE_ABOVE_HIP_M)
        self.assertFalse(hasattr(old,'knee_above_chassis_l2'))
        self.assertIs(fresh.leg_joint_vel_l2.func,mdp.smooth_terrain_leg_vel_l2)
        self.assertEqual(fresh.leg_joint_vel_l2.weight,FRESH_LEG_JOINT_VEL_L2_WEIGHT)
        self.assertEqual(fresh.leg_joint_vel_l2.params['smooth_scale'],FRESH_SMOOTH_LEG_VEL_SCALE)
        self.assertEqual(fresh.leg_joint_vel_l2.params['flat_turn_smooth_scale'],FRESH_FLAT_TURN_LEG_VEL_SCALE)
        self.assertFalse(hasattr(old,'leg_joint_vel_l2'))
        self.assertIs(fresh.smooth_wheel_airborne_penalty.func,mdp.smooth_wheel_airborne_penalty)
        self.assertEqual(fresh.smooth_wheel_airborne_penalty.weight,FRESH_SMOOTH_WHEEL_AIRBORNE_WEIGHT)
        self.assertEqual(fresh.smooth_wheel_airborne_penalty.params['contact_threshold_n'],FRESH_GAIT_CONTACT_THRESHOLD_N)
        self.assertEqual(fresh.smooth_wheel_airborne_penalty.params['flat_turn_scale'],FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_SCALE)
        self.assertEqual(fresh.smooth_wheel_airborne_penalty.params['flat_turn_multi_scale'],FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_MULTI_SCALE)
        self.assertEqual(fresh.smooth_wheel_airborne_penalty.params['flat_lateral_scale'],FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_LATERAL_SCALE)
        self.assertEqual(fresh.smooth_wheel_airborne_penalty.params['turn_cmd_threshold'],FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD)
        self.assertEqual(fresh.smooth_wheel_airborne_penalty.params['slope_scale'],FRESH_SMOOTH_WHEEL_AIRBORNE_SLOPE_SCALE)
        self.assertFalse(hasattr(old,'smooth_wheel_airborne_penalty'))
        self.assertIs(fresh.rough_double_flight_penalty.func,mdp.rough_double_flight_penalty)
        self.assertEqual(fresh.rough_double_flight_penalty.weight,FRESH_ROUGH_DOUBLE_FLIGHT_WEIGHT)
        self.assertEqual(fresh.rough_double_flight_penalty.params['contact_threshold_n'],FRESH_GAIT_CONTACT_THRESHOLD_N)
        self.assertEqual(fresh.rough_double_flight_penalty.params['min_cmd_speed'],FRESH_GAIT_MIN_CMD_SPEED)
        self.assertEqual(fresh.rough_double_flight_penalty.params['flat_turn_cmd_threshold'],FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD)
        self.assertEqual(fresh.rough_double_flight_penalty.params['down_pitch_deg'],FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_PITCH_DEG)
        self.assertEqual(fresh.rough_double_flight_penalty.params['down_scale'],FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_SCALE)
        self.assertEqual(fresh.rough_double_flight_penalty.params['down_terrains'],('pyramid_stairs',))
        self.assertEqual(fresh.rough_double_flight_penalty.params['multi_air_scale'],FRESH_ROUGH_DOUBLE_FLIGHT_MULTI_AIR_SCALE)
        self.assertEqual(fresh.rough_double_flight_penalty.params['entry_pitch_deg'],FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_PITCH_DEG)
        self.assertEqual(fresh.rough_double_flight_penalty.params['entry_front_scale'],FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_FRONT_SCALE)
        self.assertFalse(hasattr(old,'rough_double_flight_penalty'))
        self.assertIs(fresh.rough_trot_gait_reward.func,mdp.rough_trot_gait_reward)
        self.assertEqual(fresh.rough_trot_gait_reward.weight,FRESH_ROUGH_TROT_GAIT_WEIGHT)
        self.assertEqual(fresh.rough_trot_gait_reward.params['contact_threshold_n'],FRESH_GAIT_CONTACT_THRESHOLD_N)
        self.assertEqual(fresh.rough_trot_gait_reward.params['min_cmd_speed'],FRESH_GAIT_MIN_CMD_SPEED)
        self.assertEqual(fresh.rough_trot_gait_reward.params['flat_turn_cmd_threshold'],FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD)
        self.assertEqual(fresh.rough_trot_gait_reward.params['max_air_s'],FRESH_ROUGH_OVERHANG_MAX_AIR_S)
        self.assertFalse(hasattr(old,'rough_trot_gait_reward'))
        self.assertIs(fresh.rough_swing_clearance_reward.func,mdp.rough_swing_clearance_reward)
        self.assertEqual(fresh.rough_swing_clearance_reward.weight,FRESH_ROUGH_SWING_CLEARANCE_WEIGHT)
        self.assertEqual(fresh.rough_swing_clearance_reward.params['target_clearance_m'],FRESH_ROUGH_SWING_CLEARANCE_TARGET_M)
        self.assertEqual(fresh.rough_swing_clearance_reward.params['entry_pitch_deg'],FRESH_ROUGH_DOUBLE_FLIGHT_ENTRY_PITCH_DEG)
        self.assertEqual(fresh.rough_swing_clearance_reward.params['entry_scale'],FRESH_ROUGH_SWING_CLEARANCE_ENTRY_SCALE)
        self.assertEqual(fresh.rough_swing_clearance_reward.params['max_air_s'],FRESH_ROUGH_OVERHANG_MAX_AIR_S)
        self.assertEqual(fresh.rough_swing_clearance_reward.params['max_down_pitch_deg'],FRESH_ROUGH_SWING_CLEARANCE_MAX_DOWN_PITCH_DEG)
        self.assertEqual(fresh.rough_swing_clearance_reward.params['exclude_terrains'],('pyramid_stairs',))
        self.assertTrue(fresh.rough_swing_clearance_reward.params['tent_decay'])
        self.assertEqual(fresh.rough_swing_clearance_reward.params['ahead_look_m'],FRESH_ROUGH_SWING_CLEARANCE_AHEAD_M)
        self.assertEqual(fresh.rough_swing_clearance_reward.params['over_tread_margin_m'],FRESH_ROUGH_SWING_CLEARANCE_OVER_TREAD_M)
        self.assertEqual(fresh.rough_swing_clearance_reward.params['allow_single_swing'],FRESH_ROUGH_SWING_CLEARANCE_ALLOW_SINGLE)
        self.assertFalse(hasattr(old,'rough_swing_clearance_reward'))
        self.assertIs(fresh.rough_leg_overhang_penalty.func,mdp.rough_leg_overhang_penalty)
        self.assertEqual(fresh.rough_leg_overhang_penalty.weight,FRESH_ROUGH_OVERHANG_PENALTY_WEIGHT)
        self.assertEqual(fresh.rough_leg_overhang_penalty.params['max_air_s'],FRESH_ROUGH_OVERHANG_MAX_AIR_S)
        self.assertEqual(fresh.rough_leg_overhang_penalty.params['flat_turn_cmd_threshold'],FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD)
        self.assertFalse(hasattr(old,'rough_leg_overhang_penalty'))
        self.assertIs(fresh.rough_stride_rhythm_reward.func,mdp.rough_stride_rhythm_reward)
        self.assertEqual(fresh.rough_stride_rhythm_reward.weight,FRESH_ROUGH_STRIDE_RHYTHM_WEIGHT)
        self.assertEqual(fresh.rough_stride_rhythm_reward.params['min_air_s'],FRESH_ROUGH_STRIDE_MIN_AIR_S)
        self.assertEqual(fresh.rough_stride_rhythm_reward.params['max_air_s'],FRESH_ROUGH_STRIDE_MAX_AIR_S)
        self.assertEqual(fresh.rough_stride_rhythm_reward.params['rear_scale'],FRESH_ROUGH_STRIDE_REAR_SCALE)
        self.assertEqual(fresh.rough_stride_rhythm_reward.params['stutter_scale'],FRESH_ROUGH_STRIDE_STUTTER_SCALE)
        self.assertEqual(fresh.rough_stride_rhythm_reward.params['flat_turn_cmd_threshold'],FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD)
        self.assertFalse(hasattr(old,'rough_stride_rhythm_reward'))
        self.assertIs(fresh.stair_wheel_lock_l2.func,mdp.stair_wheel_lock_l2)
        self.assertEqual(fresh.stair_wheel_lock_l2.weight,FRESH_STAIR_WHEEL_LOCK_WEIGHT)
        self.assertEqual(fresh.stair_wheel_lock_l2.params['deadband_mps'],FRESH_STAIR_WHEEL_LOCK_DEADBAND_MPS)
        self.assertEqual(fresh.stair_wheel_lock_l2.params['airborne_deadband_mps'],FRESH_STAIR_WHEEL_LOCK_AIR_DEADBAND_MPS)
        self.assertEqual(fresh.stair_wheel_lock_l2.params['grounded_scale'],FRESH_STAIR_WHEEL_LOCK_GND_SCALE)
        self.assertEqual(fresh.stair_wheel_lock_l2.params['airborne_scale'],FRESH_STAIR_WHEEL_LOCK_AIR_SCALE)
        self.assertEqual(fresh.stair_wheel_lock_l2.params['reverse_scale'],FRESH_STAIR_WHEEL_LOCK_REVERSE_SCALE)
        self.assertEqual(fresh.stair_wheel_lock_l2.params['reverse_deadband_mps'],FRESH_STAIR_WHEEL_LOCK_REVERSE_DEADBAND_MPS)
        self.assertFalse(hasattr(old,'stair_wheel_lock_l2'))
        self.assertIs(fresh.stair_drop_edge_penalty.func,mdp.stair_drop_edge_penalty)
        self.assertEqual(fresh.stair_drop_edge_penalty.weight,FRESH_STAIR_DROP_EDGE_WEIGHT)
        self.assertFalse(hasattr(old,'stair_drop_edge_penalty'))
        self.assertIs(fresh.stair_edge_slip_penalty.func,mdp.stair_edge_slip_penalty)
        self.assertEqual(fresh.stair_edge_slip_penalty.weight,FRESH_STAIR_EDGE_SLIP_WEIGHT)
        self.assertEqual(fresh.stair_edge_slip_penalty.params['min_contact_s'],FRESH_STAIR_EDGE_SLIP_MIN_CONTACT_S)
        self.assertFalse(hasattr(old,'stair_edge_slip_penalty'))
        self.assertIs(fresh.uneven_wheel_stumble_penalty.func,mdp.uneven_wheel_stumble_penalty)
        self.assertEqual(fresh.uneven_wheel_stumble_penalty.weight,FRESH_UNEVEN_STUMBLE_WEIGHT)
        self.assertEqual(fresh.uneven_wheel_stumble_penalty.params['force_ratio'],FRESH_UNEVEN_STUMBLE_FORCE_RATIO)
        self.assertEqual(fresh.uneven_wheel_stumble_penalty.params['min_xy_force'],FRESH_UNEVEN_STUMBLE_MIN_XY_N)
        self.assertEqual(fresh.uneven_wheel_stumble_penalty.params['ortho_terrains'],('pyramid_stairs','pyramid_stairs_inv','boxes'))
        self.assertEqual(fresh.uneven_wheel_stumble_penalty.params['ortho_min_xy_force'],FRESH_UNEVEN_STUMBLE_ORTHO_MIN_XY_N)
        self.assertEqual(fresh.uneven_wheel_stumble_penalty.params['ortho_force_scale_n'],FRESH_UNEVEN_STUMBLE_ORTHO_FORCE_SCALE_N)
        self.assertEqual(fresh.uneven_wheel_stumble_penalty.params['ortho_grace_steps'],FRESH_UNEVEN_STUMBLE_ORTHO_GRACE_STEPS)
        self.assertEqual(fresh.uneven_wheel_stumble_penalty.params['wall_scrub_scale'],FRESH_UNEVEN_STUMBLE_WALL_SCRUB_SCALE)
        self.assertFalse(hasattr(old,'uneven_wheel_stumble_penalty'))
        self.assertIs(fresh.wheel_slip_and_overspin_l2.func,mdp.wheel_slip_and_overspin_l2)
        self.assertEqual(fresh.wheel_slip_and_overspin_l2.weight,FRESH_WHEEL_SLIP_WEIGHT)
        self.assertEqual(fresh.wheel_slip_and_overspin_l2.params['wheel_radius_m'],FRESH_WHEEL_RADIUS_M)
        self.assertEqual(fresh.wheel_slip_and_overspin_l2.params['gnd_slip_deadband'],FRESH_WHEEL_GND_SLIP_DEADBAND)
        self.assertEqual(fresh.wheel_slip_and_overspin_l2.params['gnd_yaw_deadband_scale'],FRESH_WHEEL_GND_YAW_DEADBAND_SCALE)
        self.assertEqual(fresh.wheel_slip_and_overspin_l2.params['air_margin'],FRESH_WHEEL_AIR_SPEED_MARGIN)
        self.assertEqual(fresh.wheel_slip_and_overspin_l2.params['yaw_margin_scale'],FRESH_WHEEL_YAW_MARGIN_SCALE)
        self.assertEqual(fresh.wheel_slip_and_overspin_l2.params['reverse_scale'],FRESH_WHEEL_REVERSE_SCALE)
        self.assertEqual(fresh.wheel_slip_and_overspin_l2.params['reverse_yaw_scale'],FRESH_WHEEL_REVERSE_YAW_SCALE)
        self.assertFalse(hasattr(old,'wheel_slip_and_overspin_l2'))
        self.assertIs(fresh.uneven_stall_penalty.func,mdp.uneven_stall_penalty)
        self.assertEqual(fresh.uneven_stall_penalty.weight,FRESH_UNEVEN_STALL_WEIGHT)
        self.assertEqual(fresh.uneven_stall_penalty.params['smooth_terrains'],('flat',))
        self.assertEqual(fresh.uneven_stall_penalty.params['min_speed_ratio'],FRESH_UNEVEN_STALL_MIN_RATIO)
        self.assertEqual(fresh.uneven_stall_penalty.params['min_cmd_speed'],FRESH_UNEVEN_STALL_MIN_CMD)
        self.assertFalse(hasattr(old,'uneven_stall_penalty'))
        self.assertFalse(hasattr(fresh,'rough_wheel_riser_impact'))
        for name in ('feet_contact_without_cmd','joint_mirror','upward','stand_still','joint_pos_penalty'):
            self.assertIsNone(getattr(fresh,name))
        self.assertEqual(fresh.track_lin_vel_xy_exp.params,{'command_name':'base_velocity','std':.5})
        self.assertEqual(fresh.track_ang_vel_z_exp.params,{'command_name':'base_velocity','std':FRESH_TRACK_YAW_STD})
        self.assertEqual(fresh.action_rate_l2.params,{'max_penalty':20.})
        self.assertEqual(fresh.action_smoothness_l2.params,{'max_penalty':50.})
        for name in ('wheel_power','joint_acc_wheel_l2','touchdown_velocity_l2'):
            self.assertEqual(getattr(old,name).weight,getattr(fresh,name).weight)
        self.assertIsNone(fresh.upward)
        self.assertFalse(any('air_time' in name or 'lift' in name for name in weights(fresh)))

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
        vals_l2=mdp.hip_deviation_l2(env,cfg,lateral_scale=.25)
        torch.testing.assert_close(vals_l2,torch.tensor([.16,.16,.04]))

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

    def test_calf_backward_splay_and_wheel_retreat_guards_deadband_rotation_and_mirror(self):
        # 12 bodies per env: 0..3 thighs (FR,FL,RR,RL), 4..7 calves, 8..11 wheels
        # Env 0: POSE (+46 deg calf, wheel +0.056m ahead of hip) -> 0
        # Env 1: 40-deg slope (+20 deg calf, wheel -0.12m behind hip) -> 0
        # Env 2: collapsed stair (FR calf -44 deg, wheel -0.35m behind hip; other 3 clean) -> positive
        # Env 3: exact sagittal mirror of Env 2 (FL collapsed instead of FR) -> identical cost
        # Env 4: Env 2 pitched nose-up 30 deg & yawed 90 deg -> rotation invariant
        def make_bodies(fr_cf_deg, fl_cf_deg, fr_dx, fl_dx):
            thigh = torch.tensor([[0.327,-0.25,0.072],[0.327,0.25,0.072],[-0.328,-0.25,0.072],[-0.328,0.25,0.072]])
            L = 0.25
            ang = [math.radians(fr_cf_deg), math.radians(fl_cf_deg), math.radians(30.0), math.radians(30.0)]
            dxs = [fr_dx, fl_dx, -0.05, -0.05]
            wheel = thigh.clone()
            calf = thigh.clone()
            for i in range(4):
                wheel[i, 0] = thigh[i, 0] + dxs[i]
                wheel[i, 2] = thigh[i, 2] - 0.30
                calf[i, 0] = wheel[i, 0] - L * math.sin(ang[i])
                calf[i, 2] = wheel[i, 2] + L * math.cos(ang[i])
            return torch.cat([thigh, calf, wheel], dim=0)

        b0 = make_bodies(46.0, 46.0, 0.056, 0.056)
        b1 = make_bodies(20.0, 20.0, -0.12, -0.12)
        b2 = make_bodies(-44.0, 46.0, -0.35, 0.056)
        b3 = make_bodies(46.0, -44.0, 0.056, -0.35)
        # Rotate b2 by pitch=-30 deg, yaw=+90 deg using Isaac Lab quat_from_euler_xyz
        q_rot = mdp.quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([math.radians(-30.0)]), torch.tensor([math.radians(90.0)]))
        from isaaclab.utils.math import quat_apply
        b4 = quat_apply(q_rot.expand(12, 4), b2) + torch.tensor([5.0, -3.0, 1.2])

        body_pos_w = torch.stack([b0, b1, b2, b3, b4], dim=0)
        q_id = mdp.quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]))
        root_quat_w = torch.cat([q_id, q_id, q_id, q_id, q_rot], dim=0)
        env = NS(scene={'robot': NS(data=NS(body_pos_w=NS(torch=body_pos_w), root_quat_w=NS(torch=root_quat_w)))})
        thigh_cfg = NS(name='robot', body_ids=[0, 1, 2, 3])
        calf_cfg = NS(name='robot', body_ids=[4, 5, 6, 7])
        wheel_cfg = NS(name='robot', body_ids=[8, 9, 10, 11])

        splay = mdp.calf_backward_splay_l2(env, calf_cfg, wheel_cfg, min_calf_fwd_deg=15.0)
        retreat = mdp.wheel_backward_retreat_l2(env, thigh_cfg, wheel_cfg, max_behind_hip_m=0.13)

        self.assertAlmostEqual(float(splay[0]), 0.0, places=7)
        self.assertAlmostEqual(float(splay[1]), 0.0, places=7)
        expected_splay = (math.sin(math.radians(15.0)) - math.sin(math.radians(-44.0))) ** 2
        self.assertAlmostEqual(float(splay[2]), expected_splay, places=5)
        self.assertAlmostEqual(float(splay[2]), float(splay[3]), places=6)
        self.assertAlmostEqual(float(splay[2]), float(splay[4]), places=5)

        # Upper-bound stiff-crutch guard: +46 deg & +55 deg -> 0; +70 deg -> (sin70 - sin55)^2, mirror invariant
        b_crutch = torch.stack([make_bodies(46.0, 55.0, 0.056, 0.056), make_bodies(70.0, 30.0, 0.056, 0.056), make_bodies(30.0, 70.0, 0.056, 0.056)], dim=0)
        env_c = NS(scene={'robot': NS(data=NS(body_pos_w=NS(torch=b_crutch), root_quat_w=NS(torch=q_id.repeat(3, 1))))})
        crutch = mdp.calf_backward_splay_l2(env_c, calf_cfg, wheel_cfg, min_calf_fwd_deg=15.0, max_calf_fwd_deg=55.0)
        self.assertAlmostEqual(float(crutch[0]), 0.0, places=7)
        expected_crutch = (math.sin(math.radians(70.0)) - math.sin(math.radians(55.0))) ** 2
        self.assertAlmostEqual(float(crutch[1]), expected_crutch, places=5)
        self.assertAlmostEqual(float(crutch[1]), float(crutch[2]), places=6)

        self.assertAlmostEqual(float(retreat[0]), 0.0, places=7)
        self.assertAlmostEqual(float(retreat[1]), 0.0, places=7)
        expected_retreat = (0.35 - 0.13) ** 2
        self.assertAlmostEqual(float(retreat[2]), expected_retreat, places=5)
        self.assertAlmostEqual(float(retreat[2]), float(retreat[3]), places=6)
        self.assertAlmostEqual(float(retreat[2]), float(retreat[4]), places=5)

    def test_knee_above_chassis_l2_deadband_mirror_and_rotation_invariance(self):
        # 8 bodies per env: 0..3 thighs (FR,FL,RR,RL at z=0.081), 4..7 calves
        # Env 0: POSE knees 0.195m below hip -> 0
        # Env 1: knees right at max_knee_above_hip_m=-0.01 -> 0
        # Env 2: FR knee 0.14m above hip (0.15m above -0.01 limit) -> 0.15^2
        # Env 3: exact sagittal mirror of Env 2 (FL knee 0.14m above hip) -> identical cost
        # Env 4: Env 2 pitched nose-up 35 deg & yawed 90 deg -> identical body-frame cost
        thigh = torch.tensor([[0.327,-0.25,0.081],[0.327,0.25,0.081],[-0.328,-0.25,0.081],[-0.328,0.25,0.081]])
        def make_b(dzs):
            calf = thigh.clone()
            for i, dz in enumerate(dzs):
                calf[i, 0] -= 0.20
                calf[i, 2] += dz
            return torch.cat([thigh, calf], dim=0)
        b0 = make_b([-0.195, -0.195, -0.195, -0.195])
        b1 = make_b([-0.01, -0.01, -0.05, -0.05])
        b2 = make_b([+0.14, -0.05, -0.05, -0.05])
        b3 = make_b([-0.05, +0.14, -0.05, -0.05])
        q_rot = mdp.quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([math.radians(-35.0)]), torch.tensor([math.radians(90.0)]))
        from isaaclab.utils.math import quat_apply
        b4 = quat_apply(q_rot.expand(8, 4), b2) + torch.tensor([3.0, -2.0, 1.5])
        body_pos_w = torch.stack([b0, b1, b2, b3, b4], dim=0)
        q_id = mdp.quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]))
        root_quat_w = torch.cat([q_id, q_id, q_id, q_id, q_rot], dim=0)
        env = NS(scene={'robot': NS(data=NS(body_pos_w=NS(torch=body_pos_w), root_quat_w=NS(torch=root_quat_w)))})
        thigh_cfg = NS(name='robot', body_ids=[0, 1, 2, 3])
        calf_cfg = NS(name='robot', body_ids=[4, 5, 6, 7])
        cost = mdp.knee_above_chassis_l2(env, thigh_cfg, calf_cfg, max_knee_above_hip_m=-0.01)
        self.assertAlmostEqual(float(cost[0]), 0.0, places=7)
        self.assertAlmostEqual(float(cost[1]), 0.0, places=7)
        self.assertAlmostEqual(float(cost[2]), 0.15 ** 2, places=6)
        self.assertAlmostEqual(float(cost[2]), float(cost[3]), places=6)
        self.assertAlmostEqual(float(cost[2]), float(cost[4]), places=5)

    def test_flat_rolling_posture_and_smooth_leg_vel_terrain_gating_and_clamp(self):
        n=4
        default=torch.zeros(n,3)
        pos=torch.full((n,3),0.2)
        vel=torch.tensor([[1.,0.,0.],[1.,0.,0.],[1.,0.,0.],[30.,0.,0.]])
        cmds=torch.tensor([[0.,0.,0.],[0.65,0.,0.],[0.65,0.,0.],[0.65,0.,0.]])
        masks={
            'flat':torch.tensor([True,True,False,False]),
            'hf_pyramid_slope_inv':torch.tensor([False,False,True,False]),
            'pyramid_stairs_inv':torch.tensor([False,False,False,True]),
        }
        terrain=NS(cfg=NS(terrain_type='generator',terrain_generator=NS(sub_terrains={'flat':None})),
            terrain_types=torch.arange(n))
        class Scene(dict):pass
        scene=Scene(robot=NS(data=NS(joint_pos=NS(torch=pos),default_joint_pos=NS(torch=default),
            joint_vel=NS(torch=vel))));scene.terrain=terrain
        env=NS(scene=scene,num_envs=n,device='cpu',command_manager=NS(get_command=lambda _:cmds))
        cfg_pos=NS(name='robot',joint_ids=[0,1,2])
        with patch.object(mdp,'get_terrain_masks',return_value=masks):
            posture_vals=mdp.flat_rolling_posture_l1(env,cfg_pos,flat_moving_scale=8.,stand_still_scale=10.)
            vel_vals=mdp.smooth_terrain_leg_vel_l2(env,cfg_pos,smooth_scale=20.,max_penalty=500.)
        # flat stand -> 10x * 0.6 = 6.0; flat move -> 8x * 0.6 = 4.8; slope/stairs move -> 1x * 0.6 = 0.6
        torch.testing.assert_close(posture_vals,torch.tensor([6.0,4.8,0.6,0.6]))
        # flat & slope_inv -> 20x * 1^2 = 20; stairs with vel=30 (900 clamped to 500) -> 1x * 500 = 500
        torch.testing.assert_close(vel_vals,torch.tensor([20.0,20.0,20.0,500.0]))
        # Non-generator plane fallback treats all envs as flat
        terrain.cfg.terrain_type='plane'
        plane_vel=mdp.smooth_terrain_leg_vel_l2(env,cfg_pos,smooth_scale=20.,max_penalty=500.)
        torch.testing.assert_close(plane_vel,torch.tensor([20.0,20.0,20.0,10000.0]))

    def test_local_flat_scanner_activates_on_stair_pit_floor_and_disables_at_step(self):
        # 4 envs all on pyramid_stairs_inv tile:
        #   env 0: flat pit floor (ptp=0.00m), symmetric deflection -> local_flat=True, sym_err=0
        #   env 1: flat pit floor (ptp=0.01m), asymmetric RR kick -> local_flat=True, extra sym penalty
        #   env 2: flat pit floor (ptp=0.01m), exact mirror of env 1 -> identical cost
        #   env 3: front lookahead ray hits 18cm step (ptp=0.18m) -> local_flat=False -> 0 lock, 1x vel/posture
        rays=torch.tensor([[[-0.4,0.,0.],[0.0,0.,0.],[0.55,0.,0.],[0.8,0.,0.]]])  # 4th ray outside (-0.5, 0.6)
        hits=torch.zeros(4,4,3)
        hits[0,:,2]=torch.tensor([-0.7,-0.7,-0.7,-0.52])  # step only outside crop -> local_flat=True
        hits[1,:,2]=torch.tensor([-0.7,-0.7,-0.69,-0.52])
        hits[2,:,2]=torch.tensor([-0.7,-0.7,-0.69,-0.52])
        hits[3,:,2]=torch.tensor([-0.7,-0.7,-0.52,-0.34])  # step inside crop -> ptp=0.18 -> local_flat=False
        sensor=NS(ray_starts=rays,cfg=NS(pattern_cfg=NS(resolution=.1)),data=NS(ray_hits_w=hits))
        default=torch.zeros(4,8)
        # 8 joints: fr_t, fr_c, fl_t, fl_c, rr_t, rr_c, rl_t, rl_c (mirrored pairs have opposite sign)
        pos=torch.tensor([
            [ 0.1,  0.0, -0.1,  0.0,  0.1,  0.0, -0.1,  0.0],  # symmetric
            [ 0.0,  0.0,  0.0,  0.0,  0.3,  0.0, -0.1,  0.0],  # asymmetric RR
            [ 0.0,  0.0,  0.0,  0.0,  0.1,  0.0, -0.3,  0.0],  # mirror of env 1
            [ 0.0,  0.0,  0.0,  0.0,  0.3,  0.0, -0.1,  0.0],  # on step -> off
        ])
        vel=torch.ones(4,8)
        cmds=torch.tensor([[0.8,0.,0.]]*4)
        masks={'flat':torch.zeros(4,dtype=torch.bool),'pyramid_stairs_inv':torch.ones(4,dtype=torch.bool)}
        terrain=NS(cfg=NS(terrain_type='generator',terrain_generator=NS(sub_terrains={'pyramid_stairs_inv':None})),
            terrain_types=torch.zeros(4,dtype=torch.long))
        class Scene(dict):pass
        scene=Scene(robot=NS(data=NS(joint_pos=NS(torch=pos),default_joint_pos=NS(torch=default),
            joint_vel=NS(torch=vel))))
        scene.terrain=terrain;scene.sensors={'height_scanner':sensor}
        env=NS(scene=scene,num_envs=4,device='cpu',command_manager=NS(get_command=lambda _:cmds))
        cfg8=NS(name='robot',joint_ids=list(range(8)))
        scfg=NS(name='height_scanner')
        with patch.object(mdp,'get_terrain_masks',return_value=masks):
            lock=mdp.local_flat_leg_lock_l2(env,cfg8,sensor_cfg=scfg,local_flat_max_ptp_m=.03,sym_scale=.5)
            p_l1=mdp.flat_rolling_posture_l1(env,cfg8,flat_moving_scale=3.2,stand_still_scale=4.,sensor_cfg=scfg)
            v_l2=mdp.smooth_terrain_leg_vel_l2(env,cfg8,smooth_scale=20.,sensor_cfg=scfg)
        self.assertAlmostEqual(float(lock[0]),0.04,places=6)  # 4*0.01 + 0 asym
        self.assertAlmostEqual(float(lock[1]),0.10+0.5*0.04,places=6)  # (0.09+0.01) + 0.5*(0.3-0.1)^2
        self.assertAlmostEqual(float(lock[1]),float(lock[2]),places=6)  # exact mirror invariance
        self.assertAlmostEqual(float(lock[3]),0.0,places=7)  # disabled on steps
        self.assertAlmostEqual(float(p_l1[0]),3.2*0.4,places=5)  # pit floor gets flat scale
        self.assertAlmostEqual(float(p_l1[3]),1.0*0.4,places=5)  # step gets 1x scale
        self.assertAlmostEqual(float(v_l2[0]),20.0*8.0,places=5)  # pit floor gets 20x damping
        self.assertAlmostEqual(float(v_l2[3]),1.0*8.0,places=5)  # step gets 1x damping

    def test_rough_gait_terms_gate_smooth_flat_and_score_all_contact_patterns(self):
        # 14 envs:
        #   0: flat tile moving (trot contact) -> gated 0, 0
        #   1: slope_inv moving (front double-air) -> gated 0, 0
        #   2: stairs pit floor local_flat (ptp=0.01) moving (front double-air) -> gated 0, 0
        #   3: stairs step (ptp=0.18) standing (0,0,0) -> gated 0, 0
        #   4: stairs step (ptp=0.18) spot-turn (0,0,0.8) -> gated 0, 0
        #   5..13: stairs step (ptp=0.18) moving (0.8,0,0) across contact patterns:
        #     5: (1,0,0,1) trot A      -> df=0, trot=1.0
        #     6: (0,1,1,0) trot B      -> df=0, trot=1.0 (mirror of 5)
        #     7: (0,0,1,1) front hop   -> df=1, trot=0.0
        #     8: (1,1,0,0) rear hop    -> df=1, trot=0.0
        #     9: (0,0,0,0) full air    -> df=2, trot=0.0
        #    10: (1,1,1,1) all ground  -> df=0, trot=0.0
        #    11: (1,0,1,0) pace        -> df=0, trot=0.0
        #    12: (1,0,1,1) 3-wheel A   -> df=0, trot=0.25
        #    13: (0,1,1,1) 3-wheel B   -> df=0, trot=0.25 (mirror of 12)
        #    14: (0,0,0,1) 1-wheel     -> df=1, trot=0.0
        patterns=[
            (1,0,0,1),(0,0,1,1),(0,0,1,1),(0,0,1,1),(0,0,1,1),
            (1,0,0,1),(0,1,1,0),(0,0,1,1),(1,1,0,0),(0,0,0,0),
            (1,1,1,1),(1,0,1,0),(1,0,1,1),(0,1,1,1),(0,0,0,1),
        ]
        n=len(patterns)
        forces=torch.zeros(n,4,3)
        for i,pat in enumerate(patterns):
            for j,gnd in enumerate(pat):
                forces[i,j,2]=120.0 if gnd else 0.0
        rays=torch.tensor([[[-0.4,0.,0.],[0.0,0.,0.],[0.55,0.,0.]]])
        hits=torch.zeros(n,3,3)
        hits[2,:,2]=torch.tensor([-0.7,-0.7,-0.69])  # pit floor local_flat
        for i in range(3,n):
            hits[i,:,2]=torch.tensor([-0.7,-0.7,-0.52])  # step ptp=0.18
        cmds=torch.tensor([[0.8,0.,0.]]*n)
        cmds[3]=torch.tensor([0.,0.,0.])
        cmds[4]=torch.tensor([0.,0.,0.8])
        masks={
            'flat':torch.tensor([i==0 for i in range(n)],dtype=torch.bool),
            'hf_pyramid_slope_inv':torch.tensor([i==1 for i in range(n)],dtype=torch.bool),
            'pyramid_stairs_inv':torch.tensor([i>=2 for i in range(n)],dtype=torch.bool),
        }
        terrain=NS(cfg=NS(terrain_type='generator',terrain_generator=NS(sub_terrains={'pyramid_stairs_inv':None})),
            terrain_types=torch.zeros(n,dtype=torch.long))
        class Scene(dict):pass
        scene=Scene()
        scene.terrain=terrain
        scene.sensors={
            'contact_forces':NS(data=NS(net_normal_forces_w=NS(torch=forces))),
            'height_scanner':NS(ray_starts=rays,cfg=NS(pattern_cfg=NS(resolution=.1)),data=NS(ray_hits_w=hits)),
        }
        env=NS(scene=scene,num_envs=n,device='cpu',command_manager=NS(get_command=lambda _:cmds))
        wcfg=NS(name='contact_forces',body_ids=[0,1,2,3])
        hcfg=NS(name='height_scanner')
        with patch.object(mdp,'get_terrain_masks',return_value=masks):
            df=mdp.rough_double_flight_penalty(env,wcfg,height_sensor_cfg=hcfg)
            trot=mdp.rough_trot_gait_reward(env,wcfg,height_sensor_cfg=hcfg)
            smooth_air=mdp.smooth_wheel_airborne_penalty(env,wcfg,height_sensor_cfg=hcfg)
        torch.testing.assert_close(df,torch.tensor([
            0.,0.,0.,0.,0.,
            0.,0.,1.,1.,2.,0.,0.,0.,0.,1.,
        ]))
        torch.testing.assert_close(trot,torch.tensor([
            0.,0.,0.,0.,0.,
            1.,1.,0.,0.,0.,0.,0.,0.,0.,0.,
        ]))
        # smooth_wheel_airborne_penalty: env 0 flat(2 air), env 1 slope(2 air), env 2 pit floor(2 air), envs 3..14 stairs(0)
        torch.testing.assert_close(smooth_air,torch.tensor([
            2.,2.,2.,0.,0.,
            0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,
        ]))

    def test_v9_stride_rhythm_and_hip_centering_gating_and_mirror(self):
        # 8 envs for rough_stride_rhythm_reward:
        #   0: flat moving (rear 0.22s touchdown) -> 0
        #   1: slope moving (rear 0.22s touchdown) -> 0
        #   2: stairs pit local_flat moving (rear 0.22s touchdown) -> 0
        #   3: stairs step standing (rear 0.22s touchdown) -> 0
        #   4: stairs step moving, choppy 0.08s rear micro-hop -> 0
        #   5: stairs step moving, FR 0.22s + RL 0.22s touchdown -> (0.10*1 + 0.10*2) = 0.30
        #   6: stairs step moving, exact mirror FL 0.22s + RR 0.22s -> 0.30
        #   7: stairs step moving, RR 0.50s (clamped to 0.30s) -> (0.18*2) = 0.36
        n=8
        first=torch.zeros(n,4,dtype=torch.bool)
        air=torch.zeros(n,4)
        for i in (0,1,2,3):
            first[i,2]=True; air[i,2]=0.22
        first[4,2]=True; air[4,2]=0.08
        first[5,0]=True; air[5,0]=0.22; first[5,3]=True; air[5,3]=0.22
        first[6,1]=True; air[6,1]=0.22; first[6,2]=True; air[6,2]=0.22
        first[7,2]=True; air[7,2]=0.50
        rays=torch.tensor([[[-0.4,0.,0.],[0.0,0.,0.],[0.50,0.,0.]]])
        hits=torch.zeros(n,3,3)
        hits[2,:,2]=torch.tensor([-0.7,-0.7,-0.69])
        for i in range(3,n):
            hits[i,:,2]=torch.tensor([-0.7,-0.7,-0.52])
        cmds=torch.tensor([[0.8,0.,0.]]*n)
        cmds[3]=torch.tensor([0.,0.,0.])
        masks={
            'flat':torch.tensor([i==0 for i in range(n)],dtype=torch.bool),
            'hf_pyramid_slope_inv':torch.tensor([i==1 for i in range(n)],dtype=torch.bool),
            'pyramid_stairs_inv':torch.tensor([i>=2 for i in range(n)],dtype=torch.bool),
        }
        terrain=NS(cfg=NS(terrain_type='generator',terrain_generator=NS(sub_terrains={'pyramid_stairs_inv':None})),
            terrain_types=torch.zeros(n,dtype=torch.long))
        class Scene(dict):pass
        scene=Scene()
        scene.terrain=terrain
        scene.sensors={
            'contact_forces':NS(compute_first_contact=lambda dt:first,data=NS(last_air_time=NS(torch=air))),
            'height_scanner':NS(ray_starts=rays,cfg=NS(pattern_cfg=NS(resolution=.1)),data=NS(ray_hits_w=hits)),
        }
        env=NS(scene=scene,num_envs=n,device='cpu',step_dt=0.02,command_manager=NS(get_command=lambda _:cmds))
        wcfg=NS(name='contact_forces',body_ids=[0,1,2,3])
        hcfg=NS(name='height_scanner')
        with patch.object(mdp,'get_terrain_masks',return_value=masks):
            rhythm=mdp.rough_stride_rhythm_reward(env,wcfg,height_sensor_cfg=hcfg,min_air_s=0.12,max_air_s=0.30,rear_scale=2.0)
        torch.testing.assert_close(rhythm,torch.tensor([0.,0.,0.,0.,0.,0.30,0.30,0.36]),atol=1e-6,rtol=0.)

        # hip_deviation_l2 with sym_scale=1.0: symmetric opposite signs -> 0 extra; same-sign limp -> penalized; mirror invariant
        dq=torch.tensor([
            [ 0.1, -0.1,  0.1, -0.1],  # mirrored stance -> asym=0
            [ 0.0,  0.0, -0.02, -0.10],  # left-rear limp -> asym=0.12^2
            [ 0.0,  0.0,  0.10,  0.02],  # exact mirror of env 1 -> identical cost
            [ 0.0,  0.0, -0.02, -0.10],  # lateral turn -> relaxed, asym=0
        ])
        hcmds=torch.tensor([[0.8,0.,0.],[0.8,0.,0.],[0.8,0.,0.],[0.5,0.4,0.]])
        hscene=Scene(robot=NS(data=NS(joint_pos=NS(torch=dq),default_joint_pos=NS(torch=torch.zeros_like(dq)))))
        henv=NS(scene=hscene,num_envs=4,device='cpu',command_manager=NS(get_command=lambda _:hcmds))
        hcfg4=NS(name='robot',joint_ids=[0,1,2,3])
        hcost=mdp.hip_deviation_l2(henv,hcfg4,lateral_scale=0.25,sym_scale=1.0)
        self.assertAlmostEqual(float(hcost[0]),0.04,places=6)
        self.assertAlmostEqual(float(hcost[1]),0.02**2+0.10**2+0.12**2,places=6)
        self.assertAlmostEqual(float(hcost[1]),float(hcost[2]),places=6)
        self.assertAlmostEqual(float(hcost[3]),0.25*(0.02**2+0.10**2),places=6)

    def test_wheel_slip_reverse_roll_and_uneven_stall_semantics_gating_and_mirror(self):
        # 7 envs:
        #   0: clean pure rolling on flat (v_rim=0.8 == v_hub=0.8, vx=0.0 stalled on flat) -> slip=0, stall=0
        #   1: clean spot-turn (FR/RR +0.4, FL/RL -0.4 matching v_foot_b_x, wz=1.5) -> slip=0, stall=0
        #   2: 40-deg smooth slope pure roll (stalled vx=0.1 on smooth slope -> stall gated 0) -> slip=0, stall=0
        #   3: stairs pit floor local_flat (stalled vx=0.1 on pit floor -> stall gated 0) -> slip=0, stall=0
        #   4: stairs step brisk climb (vx=0.5 >= 0.5*0.8, calm air FR v_rim=0.9) -> slip=0, stall=0
        #   5: stairs step FR airborne overspin (v_rim=2.15, excess=1.0 -> 1.0^2) + RR grounded reverse-roll (v_rim=-0.25, hub=0.0, slip=0, rev_err=0.20 -> 2*0.04) + stalled (vx=0.20 vs 0.40 -> deficit=0.25)
        #   6: exact sagittal mirror of env 5 (FL airborne overspin, RL grounded reverse-roll, same stall) -> identical costs
        n=7
        def omegas(v_fr, v_fl, v_rr, v_rl):
            return [v_fr/0.1, -v_fl/0.1, v_rr/0.1, -v_rl/0.1]
        w_vel=torch.tensor([
            omegas(0.8, 0.8, 0.8, 0.8),
            omegas(0.4, -0.4, 0.4, -0.4),
            omegas(0.8, 0.8, 0.8, 0.8),
            omegas(0.8, 0.8, 0.8, 0.8),
            omegas(0.9, 0.8, 0.8, 0.8),
            omegas(2.15, 0.8, -0.25, 0.8),
            omegas(0.8, 2.15, 0.8, -0.25),
        ], dtype=torch.float32)
        v_foot=torch.zeros(n, 4, 3)
        v_foot[0,:,0]=0.8
        v_foot[1,:,0]=torch.tensor([0.4, -0.4, 0.4, -0.4])
        v_foot[2,:,0]=0.8
        v_foot[3,:,0]=0.8
        v_foot[4,:,0]=0.8
        v_foot[5,:,0]=torch.tensor([1.0, 0.8, 0.0, 0.8])
        v_foot[6,:,0]=torch.tensor([0.8, 1.0, 0.8, 0.0])

        q_id=mdp.quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]))
        q_40=mdp.quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([math.radians(-40.0)]), torch.tensor([0.0]))
        from isaaclab.utils.math import quat_apply
        v_foot[2]=quat_apply(q_40.expand(4, 4), v_foot[2])
        root_quat=torch.cat([q_id, q_id, q_40, q_id, q_id, q_id, q_id], dim=0)

        root_lin_vel=torch.tensor([
            [0.0,0.,0.],[0.0,0.,0.],[0.1,0.,0.],[0.1,0.,0.],[0.5,0.,0.],[0.2,0.,0.],[0.2,0.,0.],
        ], dtype=torch.float32)

        nn=torch.zeros(n, 4, 3)
        nn[:,:,2]=150.0
        nn[4,0,:]=0.0
        nn[5,0,:]=0.0
        nn[6,1,:]=0.0

        cmds=torch.tensor([[0.8,0.,0.]]*n)
        cmds[1]=torch.tensor([0.,0.,1.5])
        rays=torch.tensor([[[-0.4,0.,0.],[0.0,0.,0.],[0.50,0.,0.]]])
        hits=torch.zeros(n, 3, 3)
        hits[3,:,2]=torch.tensor([-0.7,-0.7,-0.69])  # local_flat
        for i in (4,5,6):
            hits[i,:,2]=torch.tensor([-0.7,-0.7,-0.52])  # stairs step ptp=0.18
        masks={
            'flat':torch.tensor([True,True,False,False,False,False,False]),
            'hf_pyramid_slope_inv':torch.tensor([False,False,True,False,False,False,False]),
            'pyramid_stairs_inv':torch.tensor([False,False,False,True,True,True,True]),
        }
        terrain=NS(cfg=NS(terrain_type='generator',terrain_generator=NS(sub_terrains={'pyramid_stairs_inv':None})),
            terrain_types=torch.zeros(n,dtype=torch.long))
        class Scene(dict):pass
        scene=Scene(robot=NS(data=NS(joint_vel=NS(torch=w_vel),body_lin_vel_w=NS(torch=v_foot),
            root_quat_w=NS(torch=root_quat),root_lin_vel_b=NS(torch=root_lin_vel))))
        scene.terrain=terrain
        scene.sensors={
            'contact_forces':NS(data=NS(net_normal_forces_w=NS(torch=nn))),
            'height_scanner':NS(ray_starts=rays,cfg=NS(pattern_cfg=NS(resolution=.1)),data=NS(ray_hits_w=hits)),
        }
        env=NS(scene=scene,num_envs=n,device='cpu',command_manager=NS(get_command=lambda _:cmds))
        wj=NS(name='robot',joint_ids=[0,1,2,3])
        wb=NS(name='robot',body_ids=[0,1,2,3])
        wc=NS(name='contact_forces',body_ids=[0,1,2,3])
        hc=NS(name='height_scanner')

        slip=mdp.wheel_slip_and_overspin_l2(env,wj,wb,wc)
        torch.testing.assert_close(slip[:5], torch.zeros(5), atol=1e-5, rtol=0.0)
        self.assertAlmostEqual(float(slip[5]), 1.0**2 + 2.0 * (0.20**2), places=5)
        self.assertAlmostEqual(float(slip[5]), float(slip[6]), places=6)

        with patch.object(mdp,'get_terrain_masks',return_value=masks):
            stall=mdp.uneven_stall_penalty(env,height_sensor_cfg=hc)
        torch.testing.assert_close(stall[:5], torch.zeros(5), atol=1e-6, rtol=0.0)
        self.assertAlmostEqual(float(stall[5]), 0.25, places=5)
        self.assertAlmostEqual(float(stall[5]), float(stall[6]), places=6)

    def test_v10_flat_turn_skid_steer_relaxation_keeps_slopes_and_straight_stairs_locked(self):
        # 5 envs for smooth_wheel_airborne_penalty (each with 2 airborne wheels):
        #   0: flat straight (vx=0.8, wz=0.0) -> 2.0 (full lock)
        #   1: flat left turn (vx=0.6, wz=+0.8) -> 0.5 (0.25x relaxed)
        #   2: flat right turn mirror (vx=0.6, wz=-0.8) -> 0.5 (exact L/R mirror)
        #   3: 40-deg slope turning (vx=0.6, wz=+0.8) -> 2.0 (slopes ALWAYS stay 1.0x locked)
        #   4: stairs turning (vx=0.6, wz=+0.8) -> 0.0 (uneven always 0)
        n=5
        nn=torch.zeros(n, 4, 3)
        nn[:, :2, 2]=150.0  # 2 grounded, 2 airborne
        cmds=torch.tensor([
            [0.8, 0.0, 0.0],
            [0.6, 0.0, 0.8],
            [0.6, 0.0, -0.8],
            [0.6, 0.0, 0.8],
            [0.6, 0.0, 0.8],
        ], dtype=torch.float32)
        masks={
            'flat': torch.tensor([True, True, True, False, False]),
            'hf_pyramid_slope_inv': torch.tensor([False, False, False, True, False]),
            'pyramid_stairs_inv': torch.tensor([False, False, False, False, True]),
        }
        terrain=NS(cfg=NS(terrain_type='generator',terrain_generator=NS(sub_terrains={'pyramid_stairs_inv':None})),
            terrain_types=torch.zeros(n,dtype=torch.long))
        class Scene(dict):pass
        scene=Scene()
        scene.terrain=terrain
        scene.sensors={'contact_forces':NS(data=NS(net_normal_forces_w=NS(torch=nn)))}
        env=NS(scene=scene,num_envs=n,device='cpu',command_manager=NS(get_command=lambda _:cmds))
        wcfg=NS(name='contact_forces',body_ids=[0,1,2,3])
        with patch.object(mdp,'get_terrain_masks',return_value=masks):
            air_2=mdp.smooth_wheel_airborne_penalty(
                env, wcfg, flat_turn_scale=FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_SCALE,
                flat_turn_multi_scale=FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_MULTI_SCALE,
                turn_cmd_threshold=FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD,
                slope_scale=FRESH_SMOOTH_WHEEL_AIRBORNE_SLOPE_SCALE,
            )
            # Test 1-wheel unload (3 wheels grounded) across the same 5 terrain/cmd regimes
            nn_1air=nn.clone(); nn_1air[:, 2, 2]=150.0  # 3 grounded, 1 airborne
            scene.sensors['contact_forces'].data.net_normal_forces_w.torch=nn_1air
            air_1=mdp.smooth_wheel_airborne_penalty(
                env, wcfg, flat_turn_scale=FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_SCALE,
                flat_turn_multi_scale=FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_MULTI_SCALE,
                turn_cmd_threshold=FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD,
                slope_scale=FRESH_SMOOTH_WHEEL_AIRBORNE_SLOPE_SCALE,
            )
        # Flat turns unified at 0.0 (diagonal stepping via trot/stride/double-flight); slopes strictly slope_scale; stairs 0.0
        torch.testing.assert_close(
            air_2, torch.tensor([2.0, 0.0, 0.0, 2.0 * FRESH_SMOOTH_WHEEL_AIRBORNE_SLOPE_SCALE, 0.0]), atol=1e-6, rtol=0.0
        )
        torch.testing.assert_close(
            air_1, torch.tensor([1.0, 0.0, 0.0, 1.0 * FRESH_SMOOTH_WHEEL_AIRBORNE_SLOPE_SCALE, 0.0]), atol=1e-6, rtol=0.0
        )

        # Verify v12 flat-turn leg lock and smooth leg velocity relaxation stay 1.0x on straight flat & 40-deg slopes
        dq8=torch.ones(n, 8)
        jv12=torch.ones(n, 12)
        scene['robot']=NS(data=NS(joint_pos=NS(torch=dq8),default_joint_pos=NS(torch=torch.zeros_like(dq8)),
            joint_vel=NS(torch=jv12)))
        tc_cfg=NS(name='robot',joint_ids=list(range(8)))
        leg_cfg=NS(name='robot',joint_ids=list(range(12)))
        with patch.object(mdp,'get_terrain_masks',return_value=masks):
            fl_lock=mdp.local_flat_leg_lock_l2(env, tc_cfg, sym_scale=0.0, turn_scale=FRESH_LOCAL_FLAT_TURN_SCALE,
                turn_cmd_threshold=FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD)
            vel_cost=mdp.smooth_terrain_leg_vel_l2(env, leg_cfg, smooth_scale=FRESH_SMOOTH_LEG_VEL_SCALE,
                flat_turn_smooth_scale=FRESH_FLAT_TURN_LEG_VEL_SCALE,
                turn_cmd_threshold=FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD)
        torch.testing.assert_close(fl_lock, torch.tensor([8.0, 0.0, 0.0, 0.0, 0.0]), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(vel_cost, torch.tensor([240.0, 24.0, 24.0, 240.0, 12.0]), atol=1e-6, rtol=0.0)

        # 4 envs for wheel_slip_and_overspin_l2 with v10 skid-steer parameters:
        #   0: flat left arc (vx=0.6, wz=+0.8), inner RL counter-braking (-0.4 vs hub +0.2 -> slip=0.6 < 0.25+0.44=0.69) -> 0.0
        #   1: exact right-turn mirror (vx=0.6, wz=-0.8), inner RR counter-braking (-0.4 vs hub +0.2) -> 0.0
        #   2: straight stairs (vx=0.8, wz=0.0), RR reverse-rolling (-0.25 vs hub 0.0) -> 3.0 * 0.20^2 = 0.12 (strictly penalized!)
        #   3: flat left arc excessive outer slip (+1.6 vs hub +0.8 -> err=0.80-0.69=0.11 -> 0.11^2) -> bounded & mirror-safe
        def omegas(v_fr, v_fl, v_rr, v_rl):
            return [v_fr/0.1, -v_fl/0.1, v_rr/0.1, -v_rl/0.1]
        w_vel=torch.tensor([
            omegas(1.1, 0.1, 1.1, -0.4),
            omegas(0.1, 1.1, -0.4, 1.1),
            omegas(0.8, 0.8, -0.25, 0.8),
            omegas(1.6, 0.4, 0.8, 0.4),
        ], dtype=torch.float32)
        v_foot=torch.zeros(4, 4, 3)
        v_foot[0,:,0]=torch.tensor([0.8, 0.4, 0.8, 0.2])
        v_foot[1,:,0]=torch.tensor([0.4, 0.8, 0.2, 0.8])
        v_foot[2,:,0]=torch.tensor([0.8, 0.8, 0.0, 0.8])
        v_foot[3,:,0]=torch.tensor([0.8, 0.4, 0.8, 0.4])
        q_id=mdp.quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0])).repeat(4, 1)
        nn4=torch.zeros(4, 4, 3); nn4[:,:,2]=150.0
        cmds4=torch.tensor([
            [0.6, 0.0, 0.8],
            [0.6, 0.0, -0.8],
            [0.8, 0.0, 0.0],
            [0.6, 0.0, 0.8],
        ], dtype=torch.float32)
        sc4=Scene(robot=NS(data=NS(joint_vel=NS(torch=w_vel),body_lin_vel_w=NS(torch=v_foot),root_quat_w=NS(torch=q_id))))
        sc4.sensors={'contact_forces':NS(data=NS(net_normal_forces_w=NS(torch=nn4)))}
        env4=NS(scene=sc4,num_envs=4,device='cpu',command_manager=NS(get_command=lambda _:cmds4))
        wj=NS(name='robot',joint_ids=[0,1,2,3])
        wb=NS(name='robot',body_ids=[0,1,2,3])
        slip4=mdp.wheel_slip_and_overspin_l2(
            env4, wj, wb, wcfg,
            gnd_slip_deadband=0.25,
            gnd_yaw_deadband_scale=FRESH_WHEEL_GND_YAW_DEADBAND_SCALE,
            air_margin=FRESH_WHEEL_AIR_SPEED_MARGIN,
            yaw_margin_scale=FRESH_WHEEL_YAW_MARGIN_SCALE,
            reverse_scale=FRESH_WHEEL_REVERSE_SCALE,
            reverse_yaw_scale=FRESH_WHEEL_REVERSE_YAW_SCALE,
        )
        torch.testing.assert_close(slip4[:2], torch.zeros(2), atol=1e-6, rtol=0.0)
        self.assertAlmostEqual(float(slip4[2]), FRESH_WHEEL_REVERSE_SCALE * (0.20**2), places=5)
        self.assertAlmostEqual(float(slip4[3]), (0.80 - (0.25 + 0.55 * 0.8))**2, places=5)

    def test_v13_butt_wobble_dampers_flat_lateral_stepping_and_calf_overext_scale(self):
        # 5 envs: straight, flat turn, flat lateral strafe, flat mirror strafe, slope lateral strafe
        n=5
        cmds=torch.tensor([
            [0.8, 0.0, 0.0],
            [0.6, 0.0, 0.8],
            [0.0, 0.5, 0.0],
            [0.0, -0.5, 0.0],
            [0.0, 0.5, 0.0],
        ], dtype=torch.float32)
        hvel=torch.tensor([[1.0, -1.0, 0.5, -0.5]]*n, dtype=torch.float32)  # sum_sq = 2.5
        lin_vel_b=torch.tensor([[0.8, 0.3, 0.0],[0.6, 0.3, 0.0],[0.0, 0.5, 0.0],[0.0, -0.5, 0.0],[0.0, 0.5, 0.0]], dtype=torch.float32)
        nn=torch.zeros(n, 4, 3); nn[:, :2, 2]=150.0  # 2 grounded, 2 airborne
        masks={
            'flat': torch.tensor([True, True, True, True, False]),
            'hf_pyramid_slope_inv': torch.tensor([False, False, False, False, True]),
        }
        terrain=NS(cfg=NS(terrain_type='generator',terrain_generator=NS(sub_terrains={'flat':None,'hf_pyramid_slope_inv':None})),
            terrain_types=torch.zeros(n,dtype=torch.long))
        class Scene(dict):pass
        scene=Scene(robot=NS(data=NS(joint_vel=NS(torch=hvel),root_lin_vel_b=NS(torch=lin_vel_b))))
        scene.terrain=terrain
        scene.sensors={'contact_forces':NS(data=NS(net_normal_forces_w=NS(torch=nn)))}
        env=NS(scene=scene,num_envs=n,device='cpu',command_manager=NS(get_command=lambda _:cmds))
        hcfg=NS(name='robot',joint_ids=[0,1,2,3])
        wcfg=NS(name='contact_forces',body_ids=[0,1,2,3])

        hv_cost=mdp.straight_hip_vel_l2(env, hcfg, lateral_scale=FRESH_HIP_VEL_LATERAL_SCALE)
        torch.testing.assert_close(hv_cost, torch.tensor([2.5, 0.375, 0.375, 0.375, 0.375]), atol=1e-6, rtol=0.0)
        vy_cost=mdp.straight_lateral_vel_l2(env)
        torch.testing.assert_close(vy_cost, torch.tensor([0.09, 0.0, 0.0, 0.0, 0.0]), atol=1e-6, rtol=0.0)

        with patch.object(mdp,'get_terrain_masks',return_value=masks):
            air=mdp.smooth_wheel_airborne_penalty(
                env, wcfg,
                flat_turn_scale=FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_SCALE,
                flat_turn_multi_scale=FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_TURN_MULTI_SCALE,
                flat_lateral_scale=FRESH_SMOOTH_WHEEL_AIRBORNE_FLAT_LATERAL_SCALE,
                turn_cmd_threshold=FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD,
                slope_scale=FRESH_SMOOTH_WHEEL_AIRBORNE_SLOPE_SCALE,
            )
        # env0 straight flat(2.0), env1 flat turn freed(0.0), env2/3 flat lateral freed(0.0), env4 slope stays 2*slope_scale
        torch.testing.assert_close(
            air, torch.tensor([2.0, 0.0, 0.0, 0.0, 2.0 * FRESH_SMOOTH_WHEEL_AIRBORNE_SLOPE_SCALE]), atol=1e-6, rtol=0.0
        )

        # v14 unified gait activation on flat turns/strafe + stutter penalty + uneven riser stumble guard
        trot_f=torch.zeros(n, 4, 3); trot_f[:, [0, 3], 2]=150.0  # FR+RL grounded diagonal trot
        first=torch.zeros(n, 4, dtype=torch.bool); first[:, 2]=True  # RR touchdown
        air_t=torch.full((n, 4), 0.04)  # choppy 40 ms micro-tap (< 0.12 s)
        hist=torch.zeros(n, 4, 4, 3)
        hist[:, 2, 0, 0]=120.0; hist[:, 2, 0, 2]=10.0  # FR hits vertical riser (F_xy=120 > 3*10)
        masks_v14={
            'flat': torch.tensor([True, True, True, False, False]),
            'hf_pyramid_slope_inv': torch.tensor([False, False, False, True, False]),
            'pyramid_stairs_inv': torch.tensor([False, False, False, False, True]),
        }
        cmds_v14=torch.tensor([
            [0.8, 0.0, 0.0],   # 0: straight flat -> gait 0, stumble 0
            [0.0, 0.0, 0.8],   # 1: flat spot turn -> trot=1, stutter=-0.5*(0.08)*2=-0.08, stumble 0
            [0.0, 0.5, 0.0],   # 2: flat lateral -> trot=1, stutter=-0.08, stumble 0
            [0.6, 0.0, 0.8],   # 3: slope turn -> gait 0, stumble 0
            [0.8, 0.0, 0.0],   # 4: stairs -> trot=1, stutter=-0.08, stumble=1.0
        ], dtype=torch.float32)
        sc_g=Scene()
        sc_g.terrain=NS(cfg=NS(terrain_type='generator',terrain_generator=NS(sub_terrains={'flat':None,'hf_pyramid_slope_inv':None,'pyramid_stairs_inv':None})),
            terrain_types=torch.zeros(n,dtype=torch.long))
        sc_g.sensors={'contact_forces':NS(
            compute_first_contact=lambda dt:first,
            data=NS(net_normal_forces_w=NS(torch=trot_f),last_air_time=NS(torch=air_t),
                    net_normal_forces_w_history=NS(torch=hist)))}
        env_g=NS(scene=sc_g,num_envs=n,device='cpu',step_dt=0.02,command_manager=NS(get_command=lambda _:cmds_v14))
        with patch.object(mdp,'get_terrain_masks',return_value=masks_v14):
            trot_v14=mdp.rough_trot_gait_reward(env_g, wcfg, flat_turn_cmd_threshold=FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD)
            rhythm_v14=mdp.rough_stride_rhythm_reward(env_g, wcfg, min_air_s=0.12, max_air_s=0.30, rear_scale=2.0,
                stutter_scale=FRESH_ROUGH_STRIDE_STUTTER_SCALE, flat_turn_cmd_threshold=FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD)
            rhythm_stutter=mdp.rough_stride_rhythm_reward(env_g, wcfg, min_air_s=0.12, max_air_s=0.30, rear_scale=2.0,
                stutter_scale=0.5, flat_turn_cmd_threshold=FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD)
            stumble_v14=mdp.uneven_wheel_stumble_penalty(env_g, wcfg, force_ratio=FRESH_UNEVEN_STUMBLE_FORCE_RATIO,
                min_xy_force=FRESH_UNEVEN_STUMBLE_MIN_XY_N)
        torch.testing.assert_close(trot_v14, torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0]), atol=1e-6, rtol=0.0)
        exp_stut = -FRESH_ROUGH_STRIDE_STUTTER_SCALE * (0.12 - 0.04) * 2.0
        torch.testing.assert_close(rhythm_v14, torch.tensor([0.0, exp_stut, exp_stut, 0.0, exp_stut]), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(rhythm_stutter, torch.tensor([0.0, -0.08, -0.08, 0.0, -0.08]), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(stumble_v14, torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0]), atol=1e-6, rtol=0.0)

        # v1.3 asymmetric nose-down pitch guard, downstairs double-flight boost, and diagonal swing clearance
        def grav_signed(p_deg, r_deg=0.0):
            sx, sy = math.sin(math.radians(p_deg)), math.sin(math.radians(r_deg))
            return [sx, sy, -math.sqrt(max(1.0 - sx*sx - sy*sy, 1e-9))]
        g_asym = torch.tensor([
            grav_signed(-38.0),      # 0: uphill -38 deg -> 0 (<= 42 deg up)
            grav_signed(+32.0),      # 1: downhill +32 deg -> 0 (<= 32 deg down)
            grav_signed(+50.0),      # 2: downstairs nose-dive +50 deg -> 3.5 * (18 deg)^2
            grav_signed(+50.0, 8.0), # 3: mirror roll check +8 deg
            grav_signed(+50.0, -8.0),# 4: mirror roll check -8 deg
        ], dtype=torch.float32)
        env_asym = NS(scene={'robot': NS(data=NS(projected_gravity_b=NS(torch=g_asym)))})
        tilt_a = mdp.excess_tilt_l2(env_asym, max_pitch_deg=42.0, max_roll_deg=3.0,
                                    max_pitch_down_deg=32.0, pitch_down_scale=3.5)
        self.assertAlmostEqual(float(tilt_a[0]), 0.0, places=6)
        self.assertAlmostEqual(float(tilt_a[1]), 0.0, places=6)
        self.assertAlmostEqual(float(tilt_a[2]), 3.5 * (math.radians(18.0) ** 2), places=5)
        self.assertAlmostEqual(float(tilt_a[3]), float(tilt_a[4]), places=6)

        # Downstairs double-flight amplification: +25 deg nose-down gets 2.5x, -25 deg nose-up stays 1.0x
        df_f = torch.zeros(3, 4, 3); df_f[:, 2:4, 2] = 150.0  # front double-flight [^^GG]
        df_g = torch.tensor([grav_signed(-25.0), grav_signed(+25.0), grav_signed(+5.0)], dtype=torch.float32)
        sc_df = Scene(robot=NS(data=NS(projected_gravity_b=NS(torch=df_g))))
        sc_df.terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'pyramid_stairs': None})),
                           terrain_types=torch.zeros(3, dtype=torch.long))
        sc_df.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w=NS(torch=df_f)))}
        env_df = NS(scene=sc_df, num_envs=3, device='cpu', command_manager=NS(get_command=lambda _: torch.tensor([[0.8, 0.0, 0.0]]*3)))
        with patch.object(mdp, 'get_terrain_masks', return_value={'pyramid_stairs': torch.ones(3, dtype=torch.bool)}):
            df_vals = mdp.rough_double_flight_penalty(env_df, wcfg, down_pitch_deg=10.0, down_scale=2.5)
        torch.testing.assert_close(df_vals, torch.tensor([1.0, 2.5, 1.0]), atol=1e-6, rtol=0.0)

        # rough_swing_clearance_reward: diagonal A & exact mirror B score equal; flat/3-wheel/squat score 0
        # 5 envs: 0=flat trot A (0), 1=stairs trot A (FL+0.18, RR+0.25->cap 0.20 => 0.38),
        #         2=stairs trot B mirror (FR+0.18, RL+0.25 => 0.38), 3=stairs 3-wheel limp (0), 4=stairs double-hop (0)
        q5 = mdp.quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0])).repeat(5, 1)
        th5 = torch.tensor([[0.32,-0.25,0.08],[0.32,0.25,0.08],[-0.32,-0.25,0.08],[-0.32,0.25,0.08]]).unsqueeze(0).repeat(5, 1, 1)
        wh5 = th5.clone(); wh5[:, :, 2] -= 0.41
        # env 0 & 1: FL +0.18, RR +0.25; env 2: FR +0.18, RL +0.25; env 3: FR +0.20 (3-wheel); env 4: FR+FL +0.20 (double-hop)
        wh5[0, 1, 2] += 0.18; wh5[0, 2, 2] += 0.25
        wh5[1, 1, 2] += 0.18; wh5[1, 2, 2] += 0.25
        wh5[2, 0, 2] += 0.18; wh5[2, 3, 2] += 0.25
        wh5[3, 0, 2] += 0.20
        wh5[4, 0, 2] += 0.20; wh5[4, 1, 2] += 0.20
        bpos5 = torch.cat([th5, wh5], dim=1)
        cf5 = torch.zeros(5, 4, 3)
        cf5[0, [0, 3], 2] = 150.0  # trot A on flat
        cf5[1, [0, 3], 2] = 150.0  # trot A on stairs
        cf5[2, [1, 2], 2] = 150.0  # trot B on stairs
        cf5[3, [1, 2, 3], 2] = 150.0  # 3-wheel limp on stairs
        cf5[4, [2, 3], 2] = 150.0  # front double-hop on stairs
        sc_cl = Scene(robot=NS(data=NS(body_pos_w=NS(torch=bpos5), root_quat_w=NS(torch=q5))))
        sc_cl.terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={'flat': None, 'pyramid_stairs_inv': None})),
                           terrain_types=torch.zeros(5, dtype=torch.long))
        sc_cl.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w=NS(torch=cf5)))}
        env_cl = NS(scene=sc_cl, num_envs=5, device='cpu', command_manager=NS(get_command=lambda _: torch.tensor([[0.8, 0.0, 0.0]]*5)))
        tcfg5 = NS(name='robot', body_ids=[0, 1, 2, 3])
        wlink5 = NS(name='robot', body_ids=[4, 5, 6, 7])
        masks5 = {'flat': torch.tensor([True, False, False, False, False]), 'pyramid_stairs_inv': torch.tensor([False, True, True, True, True])}
        with patch.object(mdp, 'get_terrain_masks', return_value=masks5):
            cl_vals = mdp.rough_swing_clearance_reward(env_cl, wcfg, tcfg5, wlink5, target_clearance_m=0.20)
        torch.testing.assert_close(cl_vals, torch.tensor([0.0, 0.38, 0.38, 0.0, 0.0]), atol=1e-5, rtol=0.0)

        # v1.4 Step-1 level rising entry: releases front double-flight & rewards symmetric front mount
        # strictly on forward level rising steps; keeps stairs_down top ledge, Steps 2..N, flat turns,
        # and rear double-hop strictly locked.
        # 6 envs with height_scanner (2 rays: rear x=-0.2, front x=+0.4):
        #   0: stairs_up Step 1 (pitch=0, front +0.20m rising, [^^GG] front lift +0.18m) -> df=0.0, entry_cl=0.5*0.36=0.18
        #   1: stairs_up Step 1 rear-hop [GG^^] (pitch=0, front +0.20m rising) -> df=1.0, entry_cl=0.0
        #   2: stairs_up Steps 2..8 (pitch=-20 deg, front +0.20m rising, [^^GG]) -> df=1.0, entry_cl=0.0
        #   3: stairs_down top ledge (pitch=0, front -0.20m drop-off, [^^GG]) -> df=1.0, entry_cl=0.0
        #   4: stairs_down mid (pitch=+25 deg, front -0.20m drop-off, [^^GG]) -> df=2.5, entry_cl=0.0
        #   5: flat turn (pitch=0, flat rays 0.0, cmd wz=0.8, [^^GG]) -> df=1.0, entry_cl=0.0
        n6 = 6
        rays_xy = torch.tensor([[-0.2, 0.0, 0.0], [0.4, 0.0, 0.0]], dtype=torch.float32)
        hits_w = torch.zeros(n6, 2, 3, dtype=torch.float32)
        hits_w[[0, 1, 2], 1, 2] = 0.20   # rising step ahead
        hits_w[[3, 4], 1, 2] = -0.20     # drop-off ledge ahead
        h_sens = NS(cfg=NS(pattern_cfg=NS(resolution=0.1)), ray_starts=rays_xy,
                    data=NS(ray_hits_w=NS(torch=hits_w)))
        g6 = torch.tensor([
            grav_signed(0.0), grav_signed(0.0), grav_signed(-20.0),
            grav_signed(0.0), grav_signed(+25.0), grav_signed(0.0),
        ], dtype=torch.float32)
        cf6 = torch.zeros(n6, 4, 3)
        cf6[[0, 2, 3, 4, 5], 2:4, 2] = 150.0  # [^^GG] front double-air, rear planted
        cf6[1, 0:2, 2] = 150.0                # [GG^^] rear double-air, front planted
        q6 = mdp.quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0])).repeat(n6, 1)
        th6 = th5[0:1].repeat(n6, 1, 1)
        wh6 = th6.clone(); wh6[:, :, 2] -= 0.41
        wh6[:, 0:2, 2] += 0.18  # front wheels lifted +18 cm above rear wheels
        bpos6 = torch.cat([th6, wh6], dim=1)
        cmds6 = torch.tensor([
            [0.8, 0.0, 0.0], [0.8, 0.0, 0.0], [0.8, 0.0, 0.0],
            [0.8, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.0, 0.8],
        ], dtype=torch.float32)
        masks6 = {
            'flat': torch.tensor([False, False, False, False, False, True]),
            'pyramid_stairs_inv': torch.tensor([True, True, True, False, False, False]),
            'pyramid_stairs': torch.tensor([False, False, False, True, True, False]),
        }
        sc6 = Scene(robot=NS(data=NS(projected_gravity_b=NS(torch=g6), body_pos_w=NS(torch=bpos6), root_quat_w=NS(torch=q6))))
        sc6.terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={
            'flat': None, 'pyramid_stairs_inv': None, 'pyramid_stairs': None})),
            terrain_types=torch.zeros(n6, dtype=torch.long))
        sc6.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w=NS(torch=cf6))), 'height_scanner': h_sens}
        env6 = NS(scene=sc6, num_envs=n6, device='cpu', command_manager=NS(get_command=lambda _: cmds6))
        hcfg6 = NS(name='height_scanner')
        with patch.object(mdp, 'get_terrain_masks', return_value=masks6):
            df6 = mdp.rough_double_flight_penalty(
                env6, wcfg, height_sensor_cfg=hcfg6, local_flat_x=FRESH_LOCAL_FLAT_X,
                flat_turn_cmd_threshold=FRESH_SMOOTH_WHEEL_AIRBORNE_TURN_CMD,
                down_pitch_deg=FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_PITCH_DEG,
                down_scale=FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_SCALE,
                entry_pitch_deg=8.0,
                entry_front_scale=0.0,
            )
            cl6 = mdp.rough_swing_clearance_reward(
                env6, wcfg, tcfg5, wlink5, height_sensor_cfg=hcfg6, local_flat_x=FRESH_LOCAL_FLAT_X,
                target_clearance_m=0.20,
                entry_pitch_deg=8.0,
                entry_scale=0.5,
            )
        torch.testing.assert_close(df6, torch.tensor([0.0, 1.0, 1.0, 1.0, float(FRESH_ROUGH_DOUBLE_FLIGHT_DOWN_SCALE), 1.0]), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(cl6, torch.tensor([0.18, 0.0, 0.0, 0.0, 0.0, 0.0]), atol=1e-5, rtol=0.0)

        # v1.5 air-time overhang cutoff, downhill swing-clearance shutoff, and tent-decay peak at 0.12 m:
        # 5 envs all in diagonal trot A (FR+RL grounded, FL+RR swinging):
        #   0: stairs_up, pitch=-15 deg, cur_air=[0,0.20,0.20,0], FL+0.12 RR+0.12 -> trot=1, cl=0.24, overhang=0.0
        #   1: stairs_up, pitch=-15 deg, cur_air=[0,0.60,0.20,0] (FL hung!) -> trot=0, cl=0.0, overhang=0.32
        #   2: stairs_up, pitch=-15 deg, cur_air=[0,0.20,0.20,0], FL+0.20 RR+0.25 (sky-high!) -> trot=1, cl=0.04+0.0=0.04, overhang=0.0
        #   3: stairs_down (pyramid_stairs), pitch=+15 deg, cur_air=[0,0.50,0.50,0] -> trot=0, cl=0.0, overhang=0.44
        #   4: flat straight, pitch=0, cur_air=[0,0.50,0.50,0] -> trot=0, cl=0.0, overhang=0.0
        n5 = 5
        cf_v15 = torch.zeros(n5, 4, 3); cf_v15[:, [0, 3], 2] = 150.0
        cur_air5 = torch.tensor([
            [0.0, 0.20, 0.20, 0.0],
            [0.0, 0.60, 0.20, 0.0],
            [0.0, 0.20, 0.20, 0.0],
            [0.0, 0.50, 0.50, 0.0],
            [0.0, 0.50, 0.50, 0.0],
        ], dtype=torch.float32)
        g_v15 = torch.tensor([
            grav_signed(-15.0), grav_signed(-15.0), grav_signed(-15.0),
            grav_signed(+15.0), grav_signed(0.0),
        ], dtype=torch.float32)
        wh_v15 = th5.clone(); wh_v15[:, :, 2] -= 0.41
        wh_v15[[0, 1, 3, 4], 1, 2] += 0.12; wh_v15[[0, 1, 3, 4], 2, 2] += 0.12
        wh_v15[2, 1, 2] += 0.20; wh_v15[2, 2, 2] += 0.25  # over-lifted
        bpos_v15 = torch.cat([th5, wh_v15], dim=1)
        masks_v15 = {
            'flat': torch.tensor([False, False, False, False, True]),
            'pyramid_stairs_inv': torch.tensor([True, True, True, False, False]),
            'pyramid_stairs': torch.tensor([False, False, False, True, False]),
        }
        sc_v15 = Scene(robot=NS(data=NS(projected_gravity_b=NS(torch=g_v15), body_pos_w=NS(torch=bpos_v15), root_quat_w=NS(torch=q5))))
        sc_v15.terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={
            'flat': None, 'pyramid_stairs_inv': None, 'pyramid_stairs': None})),
            terrain_types=torch.zeros(n5, dtype=torch.long))
        sc_v15.sensors = {'contact_forces': NS(data=NS(net_normal_forces_w=NS(torch=cf_v15), current_air_time=NS(torch=cur_air5)))}
        env_v15 = NS(scene=sc_v15, num_envs=n5, device='cpu', command_manager=NS(get_command=lambda _: torch.tensor([[0.8, 0.0, 0.0]]*n5)))
        with patch.object(mdp, 'get_terrain_masks', return_value=masks_v15):
            trot_v15 = mdp.rough_trot_gait_reward(env_v15, wcfg, max_air_s=0.28)
            cl_v15 = mdp.rough_swing_clearance_reward(
                env_v15, wcfg, tcfg5, wlink5, target_clearance_m=0.12,
                max_air_s=0.28, max_down_pitch_deg=5.0, exclude_terrains=('pyramid_stairs',), tent_decay=True,
            )
            ov_v15 = mdp.rough_leg_overhang_penalty(env_v15, wcfg, max_air_s=0.28)
        torch.testing.assert_close(trot_v15, torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0]), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(cl_v15, torch.tensor([0.24, 0.0, 0.04, 0.0, 0.0]), atol=1e-5, rtol=0.0)
        torch.testing.assert_close(ov_v15, torch.tensor([0.0, 0.32, 0.0, 0.44, 0.0]), atol=1e-5, rtol=0.0)

        # v1.6 stair wheel-lock, brief edge-slip penalty, and full-pyramid_stairs + >=3-air amplification:
        # 5 envs:
        #   0: stairs_up, wheels locked (w_vel=0), solid 200ms stance liftoff -> lock=0, slip=0
        #   1: stairs_up, FR+RL grounded rolling 0.85 m/s (err=0.80) & FL+RR airborne 1.05 m/s (err=1.0),
        #      FL 40ms edge-slip liftoff -> lock=2*(1.5*0.64 + 0.5*1.0)=2.92, slip=(0.10-0.04)/0.10=0.60
        #   2: stairs_down top ledge (pitch=+3 deg < 8 deg!), [^^G^] 3-wheel thin air, RL 0.0ms spawn ->
        #      df = 4.0 * (1.0 front_df + 3.0 * 1.0 three_air) = 16.0, slip=0.0
        #   3: flat tile rolling 1.0 m/s -> lock=0, slip=0
        #   4: slope_up rolling 1.0 m/s -> lock=0, slip=0
        wvel_v16 = torch.tensor([
            [0.0, 0.0, 0.0, 0.0],
            [8.5, -10.5, 10.5, -8.5],
            [0.0, 0.0, 0.0, 0.0],
            [10.0, -10.0, 10.0, -10.0],
            [10.0, -10.0, 10.0, -10.0],
        ], dtype=torch.float32)
        cf_v16 = torch.zeros(5, 4, 3)
        cf_v16[0, :, 2] = 150.0
        cf_v16[1, [0, 3], 2] = 150.0   # FR+RL grounded, FL+RR airborne
        cf_v16[2, 2, 2] = 150.0        # [^^G^] 3 wheels airborne on stairs_down top ledge!
        cf_v16[3:, :, 2] = 150.0
        first_air_v16 = torch.zeros(5, 4, dtype=torch.bool)
        first_air_v16[0, 1] = True     # solid 200ms liftoff -> 0
        first_air_v16[1, 1] = True     # 40ms edge-slip -> 0.60
        first_air_v16[2, 3] = True     # 0ms reset spawn -> 0
        first_air_v16[3, 1] = True     # flat -> 0
        first_air_v16[4, 1] = True     # slope -> 0
        last_c_v16 = torch.tensor([
            [0.20, 0.20, 0.20, 0.20],
            [0.20, 0.04, 0.20, 0.20],
            [0.0,  0.0,  0.20, 0.0],
            [0.04, 0.04, 0.04, 0.04],
            [0.04, 0.04, 0.04, 0.04],
        ], dtype=torch.float32)
        g_v16 = torch.tensor([grav_signed(-15.0), grav_signed(-15.0), grav_signed(+3.0), grav_signed(0.0), grav_signed(-30.0)], dtype=torch.float32)
        masks_v16 = {
            'flat': torch.tensor([False, False, False, True, False]),
            'hf_pyramid_slope_inv': torch.tensor([False, False, False, False, True]),
            'pyramid_stairs_inv': torch.tensor([True, True, False, False, False]),
            'pyramid_stairs': torch.tensor([False, False, True, False, False]),
        }
        sc_v16 = Scene(robot=NS(data=NS(joint_vel=NS(torch=wvel_v16), projected_gravity_b=NS(torch=g_v16))))
        sc_v16.terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=NS(sub_terrains={
            'flat': None, 'hf_pyramid_slope_inv': None, 'pyramid_stairs_inv': None, 'pyramid_stairs': None})),
            terrain_types=torch.zeros(5, dtype=torch.long))
        sc_v16.sensors = {'contact_forces': NS(
            compute_first_air=lambda dt: first_air_v16,
            data=NS(net_normal_forces_w=NS(torch=cf_v16), last_contact_time=NS(torch=last_c_v16)),
        )}
        env_v16 = NS(scene=sc_v16, num_envs=5, device='cpu', step_dt=0.02,
                     command_manager=NS(get_command=lambda _: torch.tensor([[0.8, 0.0, 0.0]]*5)))
        wj_v16 = NS(name='robot', joint_ids=[0, 1, 2, 3])
        with patch.object(mdp, 'get_terrain_masks', return_value=masks_v16):
            lk_v16 = mdp.stair_wheel_lock_l2(env_v16, wj_v16, wcfg, deadband_mps=0.05, grounded_scale=1.5, airborne_scale=0.5)
            sl_v16 = mdp.stair_edge_slip_penalty(env_v16, wcfg, min_contact_s=0.10)
            df_v16 = mdp.rough_double_flight_penalty(
                env_v16, wcfg, down_pitch_deg=8.0, down_scale=4.0,
                down_terrains=('pyramid_stairs',), multi_air_scale=3.0,
            )
            # v1.7 directional stair wheel lock: +0.30 m/s grounded forward is free (0.0);
            # -0.32 m/s grounded backward roll pays 4.0 * 0.30^2 = 0.36 per wheel;
            # +0.65 m/s airborne spin pays (0.65 - 0.15)^2 = 0.25 per wheel.
            wvel_v17 = torch.tensor([
                [3.0, -3.0, 3.0, -3.0],       # 0: +0.30 m/s grounded forward -> 0.0
                [-3.2, -6.5, 6.5, 3.2],       # 1: FR&RL grounded -0.32 m/s back-roll (2*0.36=0.72), FL&RR airborne +0.65 (2*0.25=0.50) -> 1.22
                [0.0, 0.0, 0.0, 0.0],
                [-5.0, 5.0, -5.0, 5.0],       # 3: flat -> 0.0
                [-5.0, 5.0, -5.0, 5.0],       # 4: slope -> 0.0
            ], dtype=torch.float32)
            sc_v16['robot'].data.joint_vel.torch = wvel_v17
            lk_v17 = mdp.stair_wheel_lock_l2(
                env_v16, wj_v16, wcfg,
                deadband_mps=FRESH_STAIR_WHEEL_LOCK_DEADBAND_MPS,
                airborne_deadband_mps=FRESH_STAIR_WHEEL_LOCK_AIR_DEADBAND_MPS,
                grounded_scale=FRESH_STAIR_WHEEL_LOCK_GND_SCALE,
                airborne_scale=FRESH_STAIR_WHEEL_LOCK_AIR_SCALE,
                reverse_scale=FRESH_STAIR_WHEEL_LOCK_REVERSE_SCALE,
                reverse_deadband_mps=FRESH_STAIR_WHEEL_LOCK_REVERSE_DEADBAND_MPS,
            )
        torch.testing.assert_close(lk_v16, torch.tensor([0.0, 2.92, 0.0, 0.0, 0.0]), atol=1e-5, rtol=0.0)
        exp_rev = 2.0 * (float(FRESH_STAIR_WHEEL_LOCK_REVERSE_SCALE) * (0.30 ** 2)) + 2.0 * (0.50 ** 2)
        torch.testing.assert_close(lk_v17, torch.tensor([0.0, exp_rev, 0.0, 0.0, 0.0]), atol=1e-5, rtol=0.0)
        torch.testing.assert_close(sl_v16, torch.tensor([0.0, 0.60, 0.0, 0.0, 0.0]), atol=1e-5, rtol=0.0)
        torch.testing.assert_close(df_v16, torch.tensor([0.0, 0.0, 16.0, 0.0, 0.0]), atol=1e-5, rtol=0.0)

        # v2.0 ortho-stair 90-deg riser squeeze detector (catches Step-1 wall push even with F_z=250N on floor!),
        # wall-scrub 2x multiplier, exact 2.5cm drop-edge placement penalty, and single-leg terrain-relative clearance:
        from thunder_lab3.tasks.thunder.config import build_exact_stairs_height_and_edge_grids
        zg_up, em_up = build_exact_stairs_height_and_edge_grids((8.0, 8.0), 1.0, 3.0, 0.28, 0.22, inverted=True)
        h_grids = np.zeros((1, 2, zg_up.shape[0], zg_up.shape[1]), dtype=np.float32)
        e_masks = np.zeros((1, 2, zg_up.shape[0], zg_up.shape[1]), dtype=np.bool_)
        v_grids = np.zeros((1, 2), dtype=np.bool_)
        h_grids[0, 1] = zg_up; e_masks[0, 1] = em_up; v_grids[0, 1] = True
        fh_v2 = torch.zeros(4, 2, 4, 3)
        fh_v2[:, :, :, 2] = 150.0
        fh_v2[0, :, 0, 0] = -125.0; fh_v2[0, :, 0, 2] = 250.0  # Step-1 wall-squeeze on floor!
        fh_v2[1, :, 1, :] = 0.0                                 # FL airborne single-leg lift!
        fh_v2[3, :, 0, 0] = -125.0                              # 40-deg smooth slope normal
        cf_v2 = fh_v2[:, 0, :, :].clone()
        wvel_v2 = torch.zeros(4, 4)
        wvel_v2[0, 0] = 5.0  # FR spinning forward +0.50 m/s into wall!
        q_v2 = mdp.quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.tensor([0.0, math.pi, 0.0, 0.0]))
        th_v2 = torch.zeros(4, 4, 3)
        wh_v2 = torch.zeros(4, 4, 3)
        wh_v2[:, :, 2] = -1.22  # bottom at -1.32 (pit floor)
        wh_v2[0, 0, 0] = -1.62; wh_v2[0, 0, 2] = -1.00  # Step-1 inner drop lip (local_x=2.38)
        wh_v2[1, :, 0] = -1.55; wh_v2[1, 1, 2] = -0.95  # facing -X toward Step 1 (local_x=2.40); FL bottom=-1.05 (h=0.27)
        bpos_v2 = torch.cat([th_v2, wh_v2], dim=1)
        g_v2 = torch.tensor([grav_signed(0.0)] * 4, dtype=torch.float32)
        cmds_v2 = torch.tensor([[0.55, 0.0, 0.0]] * 4, dtype=torch.float32)
        masks_v2 = {
            'pyramid_stairs_inv': torch.tensor([True, True, True, False]),
            'hf_pyramid_slope_inv': torch.tensor([False, False, False, True]),
        }
        sc_v2 = Scene(robot=NS(data=NS(
            joint_vel=NS(torch=wvel_v2), projected_gravity_b=NS(torch=g_v2),
            body_pos_w=NS(torch=bpos_v2), root_quat_w=NS(torch=q_v2),
        )))
        sc_v2.env_origins = torch.zeros(4, 3)
        sc_v2.terrain = NS(
            cfg=NS(terrain_type='generator', terrain_generator=NS(size=(8.0, 8.0), sub_terrains={
                'hf_pyramid_slope_inv': None, 'pyramid_stairs_inv': None})),
            terrain_levels=torch.zeros(4, dtype=torch.long),
            terrain_types=torch.tensor([1, 1, 1, 0], dtype=torch.long),
            thunder_tile_height_grids=h_grids,
            thunder_tile_drop_edge_masks=e_masks,
            thunder_tile_has_exact_grid=v_grids,
            thunder_stair_grid_res=0.025,
        )
        sc_v2.sensors = {'contact_forces': NS(data=NS(
            net_normal_forces_w=NS(torch=cf_v2),
            net_normal_forces_w_history=NS(torch=fh_v2),
            current_air_time=NS(torch=torch.full((4, 4), 0.10)),
        ))}
        env_v2 = NS(scene=sc_v2, num_envs=4, device='cpu', command_manager=NS(get_command=lambda _: cmds_v2))
        tcfg_v2 = NS(name='robot', body_ids=[0, 1, 2, 3])
        wlink_v2 = NS(name='robot', body_ids=[4, 5, 6, 7])
        with patch.object(mdp, 'get_terrain_masks', return_value=masks_v2):
            st_v2 = mdp.uneven_wheel_stumble_penalty(
                env_v2, wcfg, ortho_terrains=('pyramid_stairs', 'pyramid_stairs_inv', 'boxes'),
                ortho_min_xy_force=25.0, ortho_force_scale_n=100.0,
                wheel_joint_cfg=wj_v16, wall_scrub_scale=2.0,
            )
            de_v2 = mdp.stair_drop_edge_penalty(env_v2, wlink_v2, wcfg)
            cl_v2 = mdp.rough_swing_clearance_reward(
                env_v2, wcfg, tcfg_v2, wlink_v2, max_air_s=0.28, max_down_pitch_deg=5.0,
                exclude_terrains=('pyramid_stairs',), tent_decay=True,
                wheel_radius_m=0.10, ahead_look_m=0.12, over_tread_margin_m=0.05, allow_single_swing=True,
            )
        torch.testing.assert_close(st_v2, torch.tensor([4.0, 0.0, 0.0, 0.0]), atol=1e-5, rtol=0.0)
        torch.testing.assert_close(de_v2, torch.tensor([1.0, 0.0, 0.0, 0.0]), atol=1e-5, rtol=0.0)
        torch.testing.assert_close(cl_v2, torch.tensor([0.0, 0.27, 0.0, 0.0]), atol=1e-4, rtol=0.0)
        # v2.2 60 ms tactile-touch grace window (ortho_grace_steps=3): steps 1..3 pay 0.0, step 4+ pays full 4.0,
        # idempotent within same step counter, and resets immediately on liftoff or episode reset!
        env_v2.common_step_counter = 10
        env_v2.episode_length_buf = torch.tensor([5, 5, 5, 5])
        with patch.object(mdp, 'get_terrain_masks', return_value=masks_v2):
            for step_i in (10, 10, 11, 12):  # repeated step 10 must not double-count
                env_v2.common_step_counter = step_i
                st_g = mdp.uneven_wheel_stumble_penalty(
                    env_v2, wcfg, ortho_terrains=('pyramid_stairs', 'pyramid_stairs_inv', 'boxes'),
                    ortho_min_xy_force=25.0, ortho_force_scale_n=100.0, ortho_grace_steps=3,
                    wheel_joint_cfg=wj_v16, wall_scrub_scale=2.0,
                )
                torch.testing.assert_close(st_g, torch.zeros(4), atol=1e-5, rtol=0.0)
            env_v2.common_step_counter = 13  # 4th consecutive contact step -> full sustained-squeeze penalty!
            st_g4 = mdp.uneven_wheel_stumble_penalty(
                env_v2, wcfg, ortho_terrains=('pyramid_stairs', 'pyramid_stairs_inv', 'boxes'),
                ortho_min_xy_force=25.0, ortho_force_scale_n=100.0, ortho_grace_steps=3,
                wheel_joint_cfg=wj_v16, wall_scrub_scale=2.0,
            )
            torch.testing.assert_close(st_g4, torch.tensor([4.0, 0.0, 0.0, 0.0]), atol=1e-5, rtol=0.0)
            # Episode reset clears consecutive-contact counter immediately
            env_v2.common_step_counter = 14
            env_v2.episode_length_buf = torch.tensor([0, 5, 5, 5])
            st_gr = mdp.uneven_wheel_stumble_penalty(
                env_v2, wcfg, ortho_terrains=('pyramid_stairs', 'pyramid_stairs_inv', 'boxes'),
                ortho_min_xy_force=25.0, ortho_force_scale_n=100.0, ortho_grace_steps=3,
                wheel_joint_cfg=wj_v16, wall_scrub_scale=2.0,
            )
            torch.testing.assert_close(st_gr, torch.zeros(4), atol=1e-5, rtol=0.0)
        # Verify flat-tread floor: on a flat tread (z_ahead == z_under), lifting 12 cm earns full 0.12 (not clamped to 0 by 0.05 margin!)
        wh_v2_flat = wh_v2.clone()
        wh_v2_flat[1, :, 0] = -1.74  # center of Step 1 tread (local_x=2.26, z_under=z_ahead=-1.10)
        wh_v2_flat[1, :, 2] = -1.00  # grounded bottom=-1.10
        wh_v2_flat[1, 1, 2] = -0.88  # FL lifted 12 cm above tread (bottom=-0.98)
        sc_v2['robot'].data.body_pos_w.torch = torch.cat([th_v2, wh_v2_flat], dim=1)
        with patch.object(mdp, 'get_terrain_masks', return_value=masks_v2):
            cl_v2_tread = mdp.rough_swing_clearance_reward(
                env_v2, wcfg, tcfg_v2, wlink_v2, target_clearance_m=0.12, max_air_s=0.28, max_down_pitch_deg=5.0,
                exclude_terrains=('pyramid_stairs',), tent_decay=True,
                wheel_radius_m=0.10, ahead_look_m=0.12, over_tread_margin_m=0.05, allow_single_swing=True,
            )
        torch.testing.assert_close(cl_v2_tread, torch.tensor([0.0, 0.12, 0.0, 0.0]), atol=1e-4, rtol=0.0)

        # calf_backward_splay_l2 upper_scale=2.5 amplifies >52 deg crutch over-extension without affecting <10 deg
        q_id=mdp.quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0])).repeat(2, 1)
        bpos=torch.zeros(2, 8, 3)
        # env 0: 70 deg forward (over-extended), env 1: 0 deg vertical (<10 deg)
        bpos[0, 4:8, 0]=math.sin(math.radians(70.0)); bpos[0, 4:8, 2]=-math.cos(math.radians(70.0))
        bpos[1, 4:8, 0]=0.0; bpos[1, 4:8, 2]=-1.0
        sc_c=Scene(robot=NS(data=NS(body_pos_w=NS(torch=bpos),root_quat_w=NS(torch=q_id))))
        env_c=NS(scene=sc_c,num_envs=2,device='cpu')
        ccfg=NS(name='robot',body_ids=[0,1,2,3]); wfcfg=NS(name='robot',body_ids=[4,5,6,7])
        c_cost=mdp.calf_backward_splay_l2(env_c, ccfg, wfcfg, min_calf_fwd_deg=10.0, max_calf_fwd_deg=52.0, upper_scale=2.5)
        exp0=4.0 * 2.5 * (math.sin(math.radians(70.0)) - math.sin(math.radians(52.0)))**2
        exp1=4.0 * (math.sin(math.radians(10.0)) - 0.0)**2
        self.assertAlmostEqual(float(c_cost[0]), exp0, places=5)
        self.assertAlmostEqual(float(c_cost[1]), exp1, places=5)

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


if __name__=='__main__':unittest.main()
