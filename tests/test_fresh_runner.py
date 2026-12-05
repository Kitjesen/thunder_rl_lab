"""Real upstream CTS CPU update/resume/export test: python -m unittest tests.test_fresh_runner."""

import copy
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from thunder_lab3.training.checkpoint import FRESH_FORMAT, load_checkpoint, normalize_checkpoint, validate_for_algorithm
from thunder_lab3.training.history import FrameHistory
from thunder_lab3.training.runner import ThunderMoeCtsRunner
from tools.legacy.verify_bridge import equal_nested, runner_config as legacy_runner_config, verify_timeout_boundary
from tools.legacy.verify_timeout_runner import TimeoutEnv


def runner_config():
    cfg=legacy_runner_config()
    cfg['policy']['noise_std_type']='scalar'
    cfg['clip_rewards']=10.
    return cfg


class NativeSyntheticEnv(TimeoutEnv):
    def __init__(self):
        super().__init__()
        self.cfg.newpose_physics_schema = "newton_mjwarp_triangle_v1"
        self.cfg.newpose_terrain_schema = "thunder_fresh_10level_v1"
        self.cfg.newpose_test_contract = {"fixture": "native_synthetic_v1"}
        origins = torch.arange(10 * 2 * 3, dtype=torch.float32).reshape(10, 2, 3)
        levels, types = torch.arange(8) % 10, torch.arange(8) % 2
        self.scene = SimpleNamespace(terrain=SimpleNamespace(
            terrain_origins=origins, terrain_levels=levels, terrain_types=types,
            env_origins=origins[levels, types].clone()))
        self.common_step_counter = 0
        self._sim_step_counter = 0
        self.curriculum_calls = self.reset_calls = 0
        self.curriculum_manager = SimpleNamespace(compute=self._advance_curriculum)

    def _advance_curriculum(self, **kwargs):
        self.curriculum_calls += 1
        self.scene.terrain.terrain_levels.zero_()

    def reset(self):
        self.curriculum_manager.compute(env_ids=slice(None))
        self.reset_calls += 1
        self.episode_length_buf.zero_()
        self.history = FrameHistory(torch.randn(8, 53) * .1)
        self.critic = torch.randn(8, 309) * .1
        return self.get_observations(), {}

    def step(self, actions):
        self.common_step_counter += 1
        self._sim_step_counter += 8
        return super().step(actions)


class FreshRunnerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.mode = patch.dict(os.environ, {"NEWPOSE_RUN_MODE": "train"})
        self.mode.start()

    def tearDown(self):
        self.mode.stop()

    def test_thunder_mirrored_cts_update_and_100k_budget(self):
        from tests.test_symmetry import make_env
        class Scene(SimpleNamespace):
            def __getitem__(self,name):return getattr(self,name)
        env=NativeSyntheticEnv()
        mirror_env,_=make_env()
        env.scene=Scene(terrain=env.scene.terrain,**mirror_env.scene)
        cfg=runner_config()
        cfg['newpose_compat']['cumulative_target']=100000
        cfg['algorithm']['symmetry_cfg']={
            'use_symmetric_augmentation':True,
            'symmetry_class':'thunder_lab3.tasks.thunder.mdp.symmetry:ThunderSymmetry'}
        cfg['algorithm']['mirror_loss_coef']=4.0
        cfg['algorithm']['student_ppo_grad_coef']=0.30
        cfg['policy']['teacher_height_scan_max_abs_x']=0.30
        with tempfile.TemporaryDirectory(prefix='thunder_mirror_cpu_') as directory:
            runner=ThunderMoeCtsRunner(env,cfg,directory,'cpu')
            # Verify blind-ahead teacher mask zeroes forward/rear lookahead rays (|x|>0.30m) while keeping belly & state_dict untouched
            mask = runner.alg.policy._teacher_obs_mask
            self.assertIsNotNone(mask)
            self.assertEqual(mask.shape, (309,))
            self.assertTrue(torch.equal(mask[:56], torch.ones(56)))
            self.assertTrue(torch.equal(mask[243:], torch.ones(66)))
            self.assertGreater(int((mask[56:243] == 0.0).sum().item()), 0)
            self.assertGreater(int((mask[56:243] == 1.0).sum().item()), 0)
            self.assertNotIn('_teacher_obs_mask', runner.alg.policy.state_dict())
            # Deliberately break actor & std symmetry before update to prove mirror_loss drives it down
            # even when mirrored PPO importance ratios would otherwise vanish.
            with torch.no_grad():
                runner.alg.policy.actor.network[-1].bias.copy_(torch.linspace(-1.5, 1.5, 16))
                runner.alg.policy.std.copy_(torch.linspace(0.3, 0.8, 16))
            obs0 = env.get_observations()
            obs0_m = runner.alg.symmetry.mapper.reverse_obs(obs0)
            def sym_err():
                with torch.no_grad():
                    a = runner.alg.policy.act_inference(obs0)
                    am = runner.alg.policy.act_inference(obs0_m)
                    return float((am - runner.alg.symmetry.mapper.reverse_joints(a)).pow(2).mean())
            err_before = sym_err()
            before={key:value.clone() for key,value in runner.alg.policy.state_dict().items()}
            losses = []
            orig_log = runner.logger.log
            def rec(**kwargs):
                losses.append(dict(kwargs['loss_dict']))
                return orig_log(**kwargs)
            runner.logger.log = rec
            runner.learn(3)
            self.assertEqual(runner.completed_updates,3)
            self.assertAlmostEqual(float(runner.alg.optimizer_stu_enc.param_groups[0]['lr']), float(cfg['algorithm']['student_encoder_learning_rate']), places=9)
            self.assertIn('mirror', losses[-1])
            self.assertTrue(math.isfinite(losses[-1]['mirror']))
            self.assertLess(sym_err(), err_before * 0.5)
            after=runner.alg.policy.state_dict()
            self.assertTrue(all(torch.isfinite(value).all() for value in after.values()))
            for prefix in ('teacher_encoder.','student_moe_encoder.','actor.','critic.'):
                self.assertTrue(any(not torch.equal(before[key],value) for key,value in after.items()
                    if key.startswith(prefix)))
            runner.completed_updates=100000
            runner.save(Path(directory)/'model_100000.pt')
            saved=load_checkpoint(Path(directory)/'model_100000.pt')
            self.assertEqual(saved['completed_updates'],100000)
            with self.assertRaises(ValueError):runner.learn(1)
            cfg['algorithm']['symmetry_cfg']['symmetry_class']='go2_rl_lab.utils.symmetry:Go2Symmetry'
            with self.assertRaises(ValueError):ThunderMoeCtsRunner(env,cfg,device='cpu')

    def test_actual_cts_updates_roundtrip_and_export(self):
        verify_timeout_boundary()
        with tempfile.TemporaryDirectory(prefix="thunder_fresh_cpu_") as directory:
            runner = ThunderMoeCtsRunner(NativeSyntheticEnv(), runner_config(), directory, "cpu")
            before = {key: value.clone() for key, value in runner.alg.policy.state_dict().items()}
            self.assertFalse(runner._checkpoint_loaded)
            self.assertFalse(runner.alg.optimizer.state)
            self.assertFalse(runner.alg.optimizer_stu_enc.state)
            losses = []
            original_log = runner.logger.log

            def record(**kwargs):
                losses.append(kwargs["loss_dict"])
                return original_log(**kwargs)

            runner.logger.log = record
            runner.learn(2)
            self.assertEqual(runner.completed_updates, 2)
            self.assertEqual(runner.current_learning_iteration, 2)
            self.assertEqual(runner.terminal_bootstraps, 28)
            self.assertEqual(len(losses), 2)
            self.assertTrue(all(math.isfinite(value) for row in losses for value in row.values()))
            after = runner.alg.policy.state_dict()
            for prefix in ("teacher_encoder.", "actor.", "critic.", "student_moe_encoder."):
                self.assertTrue(any(not torch.equal(value, after[key]) for key, value in before.items() if key.startswith(prefix)))
            for optimizer in (runner.alg.optimizer, runner.alg.optimizer_stu_enc):
                self.assertTrue(optimizer.state)
                self.assertTrue(all(int(value["step"]) == 8 for value in optimizer.state.values()))
            self.assertTrue(all(torch.isfinite(value).all() for value in after.values()))
            initial = load_checkpoint(Path(directory) / "model_0.pt")
            self.assertEqual(initial["completed_updates"], 0)
            validate_for_algorithm(initial, runner.alg)
            saved = load_checkpoint(Path(directory) / "model_2.pt")
            self.assertEqual(saved["compat_format"], FRESH_FORMAT)
            self.assertEqual(saved["iter"], 2)
            self.assertEqual(saved["environment_state"]["common_step_counter"], 8)
            self.assertNotIn("formal_source_sha256", saved["compat_provenance"])

            resumed = ThunderMoeCtsRunner(NativeSyntheticEnv(), runner_config(), str(Path(directory) / "resume"), "cpu")
            resumed.load(Path(directory) / "model_2.pt")
            self.assertTrue(equal_nested(resumed.alg.optimizer.state_dict(), runner.alg.optimizer.state_dict()))
            self.assertTrue(equal_nested(resumed.alg.optimizer_stu_enc.state_dict(), runner.alg.optimizer_stu_enc.state_dict()))
            resumed.env.common_step_counter = 999  # upstream train.py's derived counter must not win
            resumed.learn(1, init_at_random_ep_len=True)
            self.assertEqual(resumed.completed_updates, 3)
            self.assertEqual(resumed.env.common_step_counter, 12)
            self.assertEqual(resumed.env._sim_step_counter, 96)
            self.assertEqual(resumed.env.reset_calls, 1)
            self.assertEqual(resumed.env.curriculum_calls, 0)
            self.assertTrue(torch.equal(resumed.env.scene.terrain.terrain_levels, saved["environment_state"]["terrain_levels"]))
            self.assertFalse(resumed.environment_resume_status["physics_state_restored"])

            obs = resumed.env.get_observations()
            expected = resumed.get_inference_policy("cpu")(obs)
            path = resumed.export_policy_as_jit(directory)
            serialized = torch.jit.load(str(path))
            with torch.inference_mode():
                torch.testing.assert_close(serialized(obs["policy"]), expected)
                self.assertEqual(tuple(serialized(torch.zeros(3, 530)).shape), (3, 16))
            with self.assertRaises(ValueError):
                resumed.learn(20000)
            invalid = copy.deepcopy(saved)
            invalid["iter"] = 3
            with self.assertRaises(ValueError):
                normalize_checkpoint(invalid, "unused")

            diagnostic = ThunderMoeCtsRunner(NativeSyntheticEnv(), runner_config(), device="cpu")
            diagnostic.load(Path(directory) / "model_2.pt", load_optimizer=False)
            with self.assertRaises(ValueError):
                diagnostic.learn(1)
            with self.assertRaises(ValueError):
                diagnostic.save(Path(directory) / "diagnostic.pt")

    def test_resume_rejects_different_task_before_model_mutation(self):
        with tempfile.TemporaryDirectory(prefix="thunder_contract_cpu_") as directory:
            runner = ThunderMoeCtsRunner(NativeSyntheticEnv(), runner_config(), device="cpu")
            runner.save(Path(directory) / "model_0.pt")
            env = NativeSyntheticEnv()
            env.cfg.newpose_test_contract["changed_reward"] = True
            other = ThunderMoeCtsRunner(env, runner_config(), device="cpu")
            before = {key: value.clone() for key, value in other.alg.policy.state_dict().items()}
            with self.assertRaises(ValueError):
                other.load(Path(directory) / "model_0.pt")
            self.assertTrue(equal_nested(before, other.alg.policy.state_dict()))
            for field,value in (("clip_rewards",5.),("clip_actions",2.)):
                with self.subTest(changed_field=field):
                    changed=runner_config();changed[field]=value
                    other=ThunderMoeCtsRunner(NativeSyntheticEnv(),changed,device="cpu")
                    before={key:value.clone() for key,value in other.alg.policy.state_dict().items()}
                    with self.assertRaises(ValueError):
                        other.load(Path(directory) / "model_0.pt")
                    self.assertTrue(equal_nested(before,other.alg.policy.state_dict()))

    def test_resume_restores_reward_course_before_any_step_without_terrain_advance(self):
        from go2_rl_lab.tasks.mixed.mdp.curriculums import gradual_reward_weight_modification
        from thunder_lab3.training.fresh_state import capture_course,restore_course

        env=NativeSyntheticEnv()
        env.common_step_counter=5000*24
        env._sim_step_counter=env.common_step_counter*8
        env.cfg.rewards=SimpleNamespace(lin_vel_z_l2=SimpleNamespace(weight=-2.),
            cropped_ground_height=SimpleNamespace(weight=-1.),
            undesired_contacts=SimpleNamespace(weight=-1.))
        weights=copy.deepcopy(vars(env.cfg.rewards))
        env.reward_manager=SimpleNamespace(get_term_cfg=lambda name:weights[name],
            set_term_cfg=lambda name,cfg:weights.update({name:cfg}))
        def schedule(term_name,initial,final,end):
            return SimpleNamespace(func=gradual_reward_weight_modification,
                params=dict(term_name=term_name,initial_weight=initial,final_weight=final,start_it=0,end_it=end))
        env.cfg.curriculum=SimpleNamespace(
            base_linear_velocity_z=schedule('lin_vel_z_l2',-2.,0.,1500),
            base_height=schedule('cropped_ground_height',-1.,-10.,5000),
            undesired_contacts=schedule('undesired_contacts',-1.,-2.,5000))
        state=capture_course(env,5000)
        env.common_step_counter=0
        env.scene.terrain.terrain_levels.zero_()
        restore_course(env,state,5000)
        self.assertEqual(weights['lin_vel_z_l2'].weight,0.)
        self.assertEqual(weights['cropped_ground_height'].weight,-10.)
        self.assertEqual(weights['undesired_contacts'].weight,-2.)
        self.assertEqual(env.cfg.rewards.lin_vel_z_l2.weight,-2.)
        self.assertEqual(env.cfg.rewards.cropped_ground_height.weight,-1.)
        self.assertEqual(env.cfg.rewards.undesired_contacts.weight,-1.)
        self.assertEqual(env.common_step_counter,5000*24)
        self.assertEqual(env.curriculum_calls,0)
        self.assertEqual(env.reset_calls,1)
        torch.testing.assert_close(env.scene.terrain.terrain_levels,state['terrain_levels'])

    def test_warmstart_weights_only_resets_counters_and_validates_locked_fields(self):
        with tempfile.TemporaryDirectory(prefix="thunder_warmstart_cpu_") as directory:
            source_env = NativeSyntheticEnv()
            source_env.cfg.newpose_test_contract["urdf_sha256"] = "abc123"
            source = ThunderMoeCtsRunner(source_env, runner_config(), directory, "cpu")
            source.learn(2)
            ckpt = Path(directory) / "model_2.pt"
            source_weights = {k: v.clone() for k, v in source.alg.policy.state_dict().items()}

            target_env = NativeSyntheticEnv()
            target_env.cfg.newpose_test_contract["urdf_sha256"] = "abc123"
            target_env.cfg.newpose_test_contract["changed_reward"] = True
            target = ThunderMoeCtsRunner(target_env, runner_config(), str(Path(directory) / "warm"), "cpu")
            with patch.dict(os.environ, {"NEWPOSE_WARMSTART_WEIGHTS_ONLY": "1"}):
                target.load(ckpt)
            self.assertEqual(target.completed_updates, 0)
            self.assertEqual(target.current_learning_iteration, 0)
            self.assertAlmostEqual(target.alg.learning_rate, 3.0e-4, places=12)
            self.assertTrue(all(g["lr"] <= 3.0e-4 for g in target.alg.optimizer.param_groups))
            self.assertTrue(all(g["lr"] <= 3.0e-4 for g in target.alg.optimizer_stu_enc.param_groups))
            self.assertFalse(target.alg.optimizer.state)
            self.assertFalse(target.alg.optimizer_stu_enc.state)
            self.assertTrue(equal_nested(target.alg.policy.state_dict(), source_weights))
            self.assertEqual(target._compat_provenance["initialization"], "warmstart_weights_only")
            self.assertEqual(target._compat_provenance["warmstart_source_updates"], 2)
            target.learn(1)
            self.assertEqual(target.completed_updates, 1)
            saved = load_checkpoint(Path(directory) / "warm" / "model_1.pt")
            self.assertEqual(saved["completed_updates"], 1)
            self.assertEqual(saved["compat_provenance"]["initialization"], "warmstart_weights_only")

            bad_env = NativeSyntheticEnv()
            bad_env.cfg.newpose_test_contract["urdf_sha256"] = "different_urdf"
            bad = ThunderMoeCtsRunner(bad_env, runner_config(), device="cpu")
            with patch.dict(os.environ, {"NEWPOSE_WARMSTART_WEIGHTS_ONLY": "1"}):
                with self.assertRaisesRegex(ValueError, "urdf_sha256"):
                    bad.load(ckpt)

            # Explicit opt-in allows compatible URDF edits while keeping network locked and recording provenance.
            with patch.dict(os.environ, {"NEWPOSE_WARMSTART_WEIGHTS_ONLY": "1",
                                         "NEWPOSE_WARMSTART_ALLOW_URDF_CHANGE": "1"}):
                bad.load(ckpt)
            self.assertEqual(bad.completed_updates, 0)
            self.assertTrue(equal_nested(bad.alg.policy.state_dict(), source_weights))
            self.assertTrue(bad._compat_provenance["warmstart_allow_urdf_change"])
            self.assertEqual(bad._compat_provenance["warmstart_source_urdf_sha256"], "abc123")

            wrong_net = ThunderMoeCtsRunner(bad_env, runner_config(), device="cpu")
            wrong_net._training_contract["network"]["expert_num"] = 4
            with patch.dict(os.environ, {"NEWPOSE_WARMSTART_WEIGHTS_ONLY": "1",
                                         "NEWPOSE_WARMSTART_ALLOW_URDF_CHANGE": "1"}):
                with self.assertRaisesRegex(ValueError, "network"):
                    wrong_net.load(ckpt)

            # Changing only teacher_height_scan_max_abs_x (a runtime input mask, not a parameter shape) is warmstart-compatible.
            remasked = ThunderMoeCtsRunner(target_env, runner_config(), device="cpu")
            remasked._training_contract["network"]["teacher_height_scan_max_abs_x"] = 0.55
            with patch.dict(os.environ, {"NEWPOSE_WARMSTART_WEIGHTS_ONLY": "1"}):
                remasked.load(ckpt)
            self.assertEqual(remasked.completed_updates, 0)
            self.assertTrue(equal_nested(remasked.alg.policy.state_dict(), source_weights))

    def test_act_and_evaluate_matches_separate_act_and_evaluate(self):
        env = NativeSyntheticEnv()
        runner = ThunderMoeCtsRunner(env, runner_config(), device="cpu")
        policy = runner.alg.policy
        obs = env.get_observations()
        actions = torch.randn(obs.batch_size[0], 16)
        for is_teacher, detach_stu in ((True, True), (False, True), (False, False)):
            policy.act(obs, is_teacher, detach_student_encoder=detach_stu)
            ref_lp = policy.get_actions_log_prob(actions)
            ref_val = policy.evaluate(obs, is_teacher)
            ref_mu = policy.action_mean
            ref_std = policy.action_std
            ref_ent = policy.entropy
            _, val, lp, mu, std, ent = policy.act_and_evaluate(
                obs, actions, is_teacher=is_teacher, detach_student_encoder=detach_stu, use_bf16=False
            )
            torch.testing.assert_close(val, ref_val, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(lp, ref_lp, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(mu, ref_mu, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(std, ref_std, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(ent, ref_ent, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
