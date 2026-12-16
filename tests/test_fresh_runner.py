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
        with tempfile.TemporaryDirectory(prefix='thunder_mirror_cpu_') as directory:
            runner=ThunderMoeCtsRunner(env,cfg,directory,'cpu')
            before={key:value.clone() for key,value in runner.alg.policy.state_dict().items()}
            runner.learn(1)
            self.assertEqual(runner.completed_updates,1)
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

    def test_warmstart_cumulative_updates_and_curriculum_schedule_roundtrip(self):
        with tempfile.TemporaryDirectory(prefix="thunder_cumul_cpu_") as directory:
            s1_env = NativeSyntheticEnv()
            s1 = ThunderMoeCtsRunner(s1_env, runner_config(), str(Path(directory) / "s1"), "cpu")
            s1.learn(2)
            ckpt1 = Path(directory) / "s1" / "model_2.pt"
            saved1 = load_checkpoint(ckpt1)
            self.assertEqual(saved1["compat_provenance"]["prior_cumulative_updates"], 0)
            self.assertEqual(saved1["compat_provenance"]["cumulative_updates"], 2)
            self.assertAlmostEqual(saved1["compat_provenance"]["speed_curriculum_iter"], 2.0, places=6)

            # Stage 2 warmstart automatically inherits cumulative_updates=2 and speed_curriculum_iter=2.0
            s2_env = NativeSyntheticEnv()
            weights = {"cropped_ground_height": SimpleNamespace(weight=-1.0)}
            s2_env.reward_manager = SimpleNamespace(
                get_term_cfg=lambda name: weights[name],
                set_term_cfg=lambda name, c: weights.update({name: c}),
            )
            s2_env.cfg.curriculum = SimpleNamespace(
                base_height=SimpleNamespace(
                    func=lambda env, env_ids=None, **kw: weights["cropped_ground_height"].__setattr__(
                        "weight",
                        -1.0 - 9.0 * min(1.0, (env._thunder_curriculum_schedule["prior_updates"] + env.common_step_counter // 4) / 4.0),
                    ) or weights["cropped_ground_height"].weight,
                    params={},
                )
            )
            s2 = ThunderMoeCtsRunner(s2_env, runner_config(), str(Path(directory) / "s2"), "cpu")
            with patch.dict(os.environ, {"NEWPOSE_WARMSTART_WEIGHTS_ONLY": "1"}):
                s2.load(ckpt1)
            self.assertEqual(s2._compat_provenance["prior_cumulative_updates"], 2)
            self.assertEqual(s2._compat_provenance["cumulative_updates"], 2)
            # Simulate train.py overwriting common_step_counter=(0+1)*4 before learn()
            s2_env.common_step_counter = 24
            s2.learn(2)
            self.assertEqual(s2_env.common_step_counter, 8)  # reset to 0 before learn(), then 2 * 4 steps
            ckpt2 = Path(directory) / "s2" / "model_2.pt"
            saved2 = load_checkpoint(ckpt2)
            self.assertEqual(saved2["compat_provenance"]["prior_cumulative_updates"], 2)
            self.assertEqual(saved2["compat_provenance"]["cumulative_updates"], 4)
            self.assertAlmostEqual(saved2["compat_provenance"]["speed_curriculum_iter"], 4.0, places=6)
            self.assertEqual(saved2["environment_state"]["curriculum_schedule"]["prior_updates"], 2)

            # Native resume mid-Stage-2 preserves curriculum_schedule and prior_cumulative_updates
            s2_resumed = ThunderMoeCtsRunner(NativeSyntheticEnv(), runner_config(), str(Path(directory) / "s2_res"), "cpu")
            s2_resumed.load(ckpt2)
            s2_resumed.learn(1)
            ckpt2b = Path(directory) / "s2_res" / "model_3.pt"
            saved2b = load_checkpoint(ckpt2b)
            self.assertEqual(saved2b["compat_provenance"]["prior_cumulative_updates"], 2)
            self.assertEqual(saved2b["compat_provenance"]["cumulative_updates"], 5)
            self.assertEqual(s2_resumed.env._thunder_curriculum_schedule["prior_updates"], 2)

            # Stage 3 warmstart inherits cumulative_updates=5 automatically with no CLI flags
            s3 = ThunderMoeCtsRunner(NativeSyntheticEnv(), runner_config(), str(Path(directory) / "s3"), "cpu")
            with patch.dict(os.environ, {"NEWPOSE_WARMSTART_WEIGHTS_ONLY": "1"}):
                s3.load(ckpt2b)
            s3.learn(1)
            saved3 = load_checkpoint(Path(directory) / "s3" / "model_1.pt")
            self.assertEqual(saved3["compat_provenance"]["prior_cumulative_updates"], 5)
            self.assertEqual(saved3["compat_provenance"]["cumulative_updates"], 6)

            # Explicit backfill override with bounded catch-up & invalid prior check
            s_backfill = ThunderMoeCtsRunner(NativeSyntheticEnv(), runner_config(), str(Path(directory) / "sb"), "cpu")
            with patch.dict(os.environ, {
                "NEWPOSE_WARMSTART_WEIGHTS_ONLY": "1",
                "NEWPOSE_WARMSTART_PRIOR_UPDATES": "20",
                "NEWPOSE_WARMSTART_SPEED_START_ITER": "4",
                "NEWPOSE_WARMSTART_SPEED_CATCHUP_RATE": "5",
            }):
                s_backfill.load(ckpt1)
            s_backfill.learn(1)
            saved_bf = load_checkpoint(Path(directory) / "sb" / "model_1.pt")
            self.assertEqual(saved_bf["compat_provenance"]["cumulative_updates"], 21)
            self.assertAlmostEqual(saved_bf["compat_provenance"]["speed_curriculum_iter"], 10.0, places=6)

            s_bad = ThunderMoeCtsRunner(NativeSyntheticEnv(), runner_config(), device="cpu")
            with patch.dict(os.environ, {"NEWPOSE_WARMSTART_WEIGHTS_ONLY": "1", "NEWPOSE_WARMSTART_PRIOR_UPDATES": "1"}):
                with self.assertRaisesRegex(ValueError, "NEWPOSE_WARMSTART_PRIOR_UPDATES"):
                    s_bad.load(ckpt1)
            with patch.dict(os.environ, {"NEWPOSE_WARMSTART_WEIGHTS_ONLY": "1", "NEWPOSE_WARMSTART_MIN_STD": "0"}):
                with self.assertRaisesRegex(ValueError, "NEWPOSE_WARMSTART_MIN_STD"):
                    s_bad.load(ckpt1)

            # Warmstart min-std floor lifts shrunk scalar/log exploration noise while keeping larger dims intact
            s_src = ThunderMoeCtsRunner(NativeSyntheticEnv(), runner_config(), str(Path(directory) / "s_src"), "cpu")
            s_src.learn(1)
            with torch.no_grad():
                init_std = torch.full_like(s_src.alg.policy.std, 0.35)
                init_std[-1] = 1.2
                s_src.alg.policy.std.copy_(init_std)
            ckpt_min = Path(directory) / "s_src" / "model_1.pt"
            s_src.save(ckpt_min)

            s_min = ThunderMoeCtsRunner(NativeSyntheticEnv(), runner_config(), str(Path(directory) / "s_min"), "cpu")
            with patch.dict(os.environ, {
                "NEWPOSE_WARMSTART_WEIGHTS_ONLY": "1",
                "NEWPOSE_WARMSTART_MIN_STD": "0.75",
            }):
                s_min.load(ckpt_min)
            expected_std = torch.full_like(s_min.alg.policy.std, 0.75)
            expected_std[-1] = 1.2
            self.assertTrue(torch.allclose(s_min.alg.policy.std.detach(), expected_std, atol=1e-6))
            self.assertAlmostEqual(s_min.environment_resume_status["warmstart_min_std"], 0.75)
            self.assertAlmostEqual(s_min._compat_provenance["warmstart_min_std"], 0.75)
            s_min.learn(1)
            saved_min = load_checkpoint(Path(directory) / "s_min" / "model_1.pt")
            self.assertAlmostEqual(saved_min["compat_provenance"]["warmstart_min_std"], 0.75)

            cfg_log = runner_config()
            cfg_log["policy"]["noise_std_type"] = "log"
            s_log_src = ThunderMoeCtsRunner(NativeSyntheticEnv(), cfg_log, str(Path(directory) / "s_log_src"), "cpu")
            s_log_src.learn(1)
            with torch.no_grad():
                init_log = torch.full_like(s_log_src.alg.policy.log_std, math.log(0.4))
                init_log[-1] = math.log(1.1)
                s_log_src.alg.policy.log_std.copy_(init_log)
            ckpt_log = Path(directory) / "s_log_src" / "model_1.pt"
            s_log_src.save(ckpt_log)

            s_log_min = ThunderMoeCtsRunner(NativeSyntheticEnv(), cfg_log, str(Path(directory) / "s_log_min"), "cpu")
            with patch.dict(os.environ, {
                "NEWPOSE_WARMSTART_WEIGHTS_ONLY": "1",
                "NEWPOSE_WARMSTART_MIN_STD": "0.75",
            }):
                s_log_min.load(ckpt_log)
            expected_log_std = torch.full_like(s_log_min.alg.policy.log_std, 0.75)
            expected_log_std[-1] = 1.1
            self.assertTrue(torch.allclose(s_log_min.alg.policy.log_std.detach().exp(), expected_log_std, atol=1e-6))

            # Warmstart max-std ceiling caps inflated std while preserving smaller dims intact
            s_max = ThunderMoeCtsRunner(NativeSyntheticEnv(), runner_config(), str(Path(directory) / "s_max"), "cpu")
            with patch.dict(os.environ, {
                "NEWPOSE_WARMSTART_WEIGHTS_ONLY": "1",
                "NEWPOSE_WARMSTART_MAX_STD": "0.50",
            }):
                s_max.load(ckpt_min)
            expected_capped = torch.full_like(s_max.alg.policy.std, 0.35)
            expected_capped[-1] = 0.50
            self.assertTrue(torch.allclose(s_max.alg.policy.std.detach(), expected_capped, atol=1e-6))
            self.assertAlmostEqual(s_max.environment_resume_status["warmstart_max_std"], 0.50)
            self.assertAlmostEqual(s_max._compat_provenance["warmstart_max_std"], 0.50)

    def test_v013_mirrored_old_lp_separate_adv_kl_lr_and_teacher_distill(self):
        from tests.test_symmetry import make_env

        class Scene(SimpleNamespace):
            def __getitem__(self, name):
                return getattr(self, name)

        env = NativeSyntheticEnv()
        mirror_env, _ = make_env()
        env.scene = Scene(terrain=env.scene.terrain, **mirror_env.scene)
        cfg = runner_config()
        cfg["algorithm"]["num_learning_epochs"] = 3
        cfg["algorithm"]["num_mini_batches"] = 2
        cfg["algorithm"]["learning_rate"] = 1.0e-3
        cfg["algorithm"]["desired_kl"] = 0.01
        cfg["algorithm"]["student_distill_teacher_ratio"] = 0.25
        cfg["algorithm"]["symmetry_cfg"] = {
            "use_symmetric_augmentation": True,
            "symmetry_class": "thunder_lab3.tasks.thunder.mdp.symmetry:ThunderSymmetry",
        }
        with tempfile.TemporaryDirectory(prefix="thunder_v013_cpu_") as directory:
            runner = ThunderMoeCtsRunner(env, cfg, directory, "cpu")
            alg = runner.alg
            # Intentionally bias actor output strongly asymmetrically so log_prob(a|s) != log_prob(a_mir|s_mir)
            with torch.no_grad():
                last_lin = [m for m in alg.policy.actor.modules() if isinstance(m, torch.nn.Linear)][-1]
                last_lin.bias.copy_(torch.linspace(-1.5, 1.5, last_lin.bias.numel()))
                alg.policy.std.fill_(0.20)
            obs = env.get_observations()
            for step_i in range(cfg["num_steps_per_env"]):
                actions = alg.act(obs)
                obs, rewards, dones, extras = env.step(actions)
                # Shift teacher rewards far above student to verify separate Teacher/Student advantage normalization
                rewards = rewards.clone()
                rewards[alg.teacher_env_idxs] += 10.0
                alg.process_env_step(obs, rewards, dones, extras)
            alg.compute_returns(obs)
            t_adv = alg.storage.advantages[:, : alg.teacher_num_envs]
            s_adv = alg.storage.advantages[:, alg.teacher_num_envs :]
            self.assertAlmostEqual(float(t_adv.mean()), 0.0, places=5)
            self.assertAlmostEqual(float(s_adv.mean()), 0.0, places=5)
            self.assertAlmostEqual(float(t_adv.std(unbiased=False)), 1.0, places=4)
            self.assertAlmostEqual(float(s_adv.std(unbiased=False)), 1.0, places=4)

            # Verify recomputed mirrored old_actions_log_prob yields exact ratio == 1.0 before step 0
            t_orig = alg.teacher_num_envs * alg.storage.num_transitions_per_env // alg.num_mini_batches
            s_orig = alg.student_num_envs * alg.storage.num_transitions_per_env // alg.num_mini_batches
            batch_indices = alg.storage.generate_mini_batch_indices()
            raw_batches = list(alg._mini_batch_generator(t_orig, batch_indices, num_epochs=1))
            fixed_batches = alg._recompute_augmented_old_log_probs(raw_batches, t_orig, s_orig, t_orig * 2, s_orig * 2)
            obs_b, act_b, _, _, _, fixed_lp, _, _ = fixed_batches[0]
            raw_lp = raw_batches[0][5]
            with torch.no_grad():
                cur_t_lp = alg._batch_policy_results(obs_b[: t_orig * 2], act_b[: t_orig * 2], True)[0]
                cur_s_lp = alg._batch_policy_results(
                    obs_b[t_orig * 2 : t_orig * 2 + s_orig * 2],
                    act_b[t_orig * 2 : t_orig * 2 + s_orig * 2],
                    False,
                )[0]
                cur_lp = torch.cat([cur_t_lp, cur_s_lp], dim=0)
            ratio_fixed = torch.exp(cur_lp - fixed_lp.squeeze(-1))
            ratio_raw = torch.exp(cur_lp - raw_lp.squeeze(-1))
            # Raw mirrored ratios are corrupted far from 1.0 on an asymmetric policy; fixed ratios are exact 1.0!
            self.assertGreater(float((ratio_raw - 1.0).abs().max()), 0.5)
            torch.testing.assert_close(ratio_fixed, torch.ones_like(ratio_fixed), atol=1e-4, rtol=0.0)

            # Verify student distillation mixes L/R-paired teacher samples when student_distill_teacher_ratio > 0
            captured_shapes = []
            orig_stu_fwd = alg.policy.student_moe_encoder.forward

            def spy_stu(x):
                captured_shapes.append(int(x.shape[0]))
                return orig_stu_fwd(x)

            # Run full update() and verify KL LR updates at most once per iteration (never collapses 1.5^6)
            lr_before = float(alg.learning_rate)
            with patch.object(alg.policy.student_moe_encoder, "forward", side_effect=spy_stu):
                losses = alg.update()
            self.assertTrue(all(math.isfinite(v) for v in losses.values()))
            # With 3 epochs x 2 minibatches, at most 1 mid-iter safety damp + 1 final-epoch step => lr >= lr_before / 2.25
            self.assertGreaterEqual(float(alg.learning_rate), lr_before / (1.5 * 1.5) - 1e-12)
            # Expected student distillation batch size = 2 * s_orig + 2 * max(1, round(t_orig * 0.25)) > 2 * s_orig
            expected_n_t_mix = max(1, int(round(t_orig * 0.25)))
            expected_distill_n = s_orig * 2 + expected_n_t_mix * 2
            self.assertIn(expected_distill_n, captured_shapes)

    def test_v013_dual_clip_ppo_prevents_exp_overflow_nan_on_extreme_negative_adv_outlier(self):
        env = NativeSyntheticEnv()
        cfg = runner_config()
        cfg["algorithm"]["num_learning_epochs"] = 2
        cfg["algorithm"]["num_mini_batches"] = 2
        cfg["algorithm"]["min_policy_std"] = 0.10
        with tempfile.TemporaryDirectory(prefix="thunder_dualclip_cpu_") as directory:
            runner = ThunderMoeCtsRunner(env, cfg, directory, "cpu")
            alg = runner.alg
            with torch.no_grad():
                alg.policy.std.fill_(0.05)
            obs = env.get_observations()
            for _ in range(cfg["num_steps_per_env"]):
                actions = alg.act(obs)
                obs, rewards, dones, extras = env.step(actions)
                alg.process_env_step(obs, rewards, dones, extras)
            alg.compute_returns(obs)
            # Inject an extreme log_ratio (+250 > FP32 exp overflow 88.7) on a negative-advantage sample
            alg.storage.actions_log_prob[0, 0, 0] -= 250.0
            alg.storage.advantages[0, 0, 0] = -2.0
            losses = alg.update()
            self.assertTrue(all(math.isfinite(v) for v in losses.values()))
            self.assertLess(losses["surrogate"], 10.0)
            self.assertTrue(all(torch.isfinite(p).all() for p in alg.policy.parameters()))
            self.assertTrue(bool((alg.policy.std >= 0.10 - 1e-6).all()))


if __name__ == "__main__":
    unittest.main()
