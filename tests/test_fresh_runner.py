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
        cfg['algorithm']['mirror_loss_coef']=0.25
        cfg['algorithm']['symmetry_cfg']={
            'use_symmetric_augmentation':True,
            'symmetry_class':'thunder_lab3.tasks.thunder.mdp.symmetry:ThunderSymmetry'}
        # Mix planar height scans (even envs) and non-planar stair height scans (odd envs)
        env.critic[:,56:243]=0.0
        env.critic[1::2,56:150]=-0.17
        with tempfile.TemporaryDirectory(prefix='thunder_mirror_cpu_') as directory:
            runner=ThunderMoeCtsRunner(env,cfg,directory,'cpu')
            losses=[]
            orig_log=runner.logger.log
            runner.logger.log=lambda **kw:(losses.append(kw['loss_dict']),orig_log(**kw))[1]
            before={key:value.clone() for key,value in runner.alg.policy.state_dict().items()}
            runner.learn(1)
            self.assertEqual(runner.completed_updates,1)
            self.assertIn('mirror',losses[-1])
            self.assertIn('mean_student_mirror_loss',losses[-1])
            self.assertTrue(math.isfinite(losses[-1]['mirror']) and losses[-1]['mirror']>=0.0)
            self.assertTrue(math.isfinite(losses[-1]['mean_student_mirror_loss']) and losses[-1]['mean_student_mirror_loss']>=0.0)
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

    def test_v0014l_smooth_terrain_mirror_batch_and_step(self):
        from tests.test_symmetry import make_env
        from thunder_lab3.tasks.thunder.mdp.symmetry import ThunderSymmetryMapper
        from thunder_lab3.training.runner import (
            apply_smooth_mirror_consistency_step,
            sample_smooth_terrain_mirror_batch,
        )

        # 6 envs: 0-1 teacher, 2-5 student; env 2=flat (done at t=1 -> only t=2..3 valid),
        # env 3=hf_pyramid_slope (no dones -> t=0..3 valid), env 4=pyramid_stairs_inv (excluded!),
        # env 5=long_stairs_up (excluded!).
        T, N = 4, 6
        pol = torch.zeros(T, N, 530)
        for t in range(T):
            for e in range(N):
                pol[t, e, :] = float(e * 100 + t)
        dones = torch.zeros(T, N, 1)
        dones[1, 2, 0] = 1.0  # env 2 reset at step 1 -> t=0,1 excluded, t=2,3 kept
        alg = SimpleNamespace(
            teacher_num_envs=2,
            storage=SimpleNamespace(observations={"policy": pol}, dones=dones),
        )
        fake_masks = {
            "flat": torch.tensor([True, False, True, False, False, False]),
            "hf_pyramid_slope": torch.tensor([False, False, False, True, False, False]),
            "hf_pyramid_slope_inv": torch.zeros(N, dtype=torch.bool),
            "pyramid_stairs_inv": torch.tensor([False, True, False, False, True, False]),
            "long_stairs_up": torch.tensor([False, False, False, False, False, True]),
        }
        with patch("go2_rl_lab.utils.terrains.get_assigned_terrain_masks", return_value=fake_masks):
            batch = sample_smooth_terrain_mirror_batch(alg, SimpleNamespace(), max_batch=64)
        self.assertIsNotNone(batch)
        tags = sorted(int(round(v)) for v in batch[:, 0].tolist())
        # Strictly env 2 (t=2,3) and env 3 (t=0,1,2,3); zero teacher envs, zero stair envs, zero pre-reset steps!
        self.assertEqual(tags, [202, 203, 300, 301, 302, 303])

        # Verify apply_smooth_mirror_consistency_step reduces deterministic mirror discrepancy on low-speed flat inputs.
        mirror_env, _ = make_env()
        mapper = ThunderSymmetryMapper(mirror_env)
        with tempfile.TemporaryDirectory(prefix="thunder_sm_mirror_") as directory:
            runner = ThunderMoeCtsRunner(NativeSyntheticEnv(), runner_config(), directory, "cpu")
            obs_batch = torch.randn(32, 530) * 0.2
            # Force low-speed flat command vx=1.0 m/s (< 1.15 m/s) in all 10 frames
            obs_batch.view(32, 10, 53)[:, :, 6] = 1.0
            obs_batch.view(32, 10, 53)[:, :, 7:9] = 0.0
            opt = runner._caps_optimizer
            self.assertIsNotNone(opt)
            losses = [
                apply_smooth_mirror_consistency_step(
                    runner.alg.policy, mapper, opt, obs_batch, lr=1e-3, weight=1.0, max_grad_norm=1.0
                )
                for _ in range(20)
            ]
            self.assertGreater(losses[0], 0.0)
            self.assertLess(losses[-1], losses[0] * 0.5)

    def test_v0014t_warmstart_protection_clamps_actor_student_lr_and_ramps_mirror(self):
        from thunder_lab3.tasks.thunder.config import (
            WARMSTART_INIT_LR,
            WARMSTART_LR_CAP,
            WARMSTART_MIRROR_WARMUP_ITERS,
            WARMSTART_STUDENT_ENC_LR_PEAK,
            WARMSTART_STUDENT_ENC_LR_START,
            WARMSTART_STUDENT_ENC_WARMUP_ITERS,
        )

        with tempfile.TemporaryDirectory(prefix="thunder_ws_protect_") as directory:
            src_env = NativeSyntheticEnv()
            src = ThunderMoeCtsRunner(src_env, runner_config(), str(Path(directory) / "src"), "cpu")
            src.learn(1)
            ckpt = Path(directory) / "src" / "model_1.pt"

            cfg = runner_config()
            cfg["algorithm"]["learning_rate"] = 1.0e-3
            cfg["algorithm"]["student_encoder_learning_rate"] = 1.0e-3
            cfg["algorithm"]["mirror_loss_coef"] = 0.035
            ws = ThunderMoeCtsRunner(NativeSyntheticEnv(), cfg, str(Path(directory) / "ws"), "cpu")
            with patch.dict(os.environ, {"NEWPOSE_WARMSTART_WEIGHTS_ONLY": "1"}):
                ws.load(ckpt)

            # Immediately after warmstart load, both actor and student encoder LRs are cooled to WARMSTART_INIT_LR.
            self.assertTrue(ws._is_warmstart_run)
            self.assertAlmostEqual(float(ws.alg.learning_rate), WARMSTART_INIT_LR, places=10)
            self.assertAlmostEqual(float(ws.alg.optimizer.param_groups[0]["lr"]), WARMSTART_INIT_LR, places=10)
            self.assertAlmostEqual(float(ws.alg.optimizer_stu_enc.param_groups[0]["lr"]), WARMSTART_INIT_LR, places=10)

            seen_mir = []
            seen_stu = []
            seen_lr = []
            orig_update = ws.alg.update

            def spy_update():
                seen_mir.append(float(ws.alg.mirror_loss_coef))
                seen_stu.append(float(ws.alg.optimizer_stu_enc.param_groups[0]["lr"]))
                out = orig_update()
                seen_lr.append(float(ws.alg.learning_rate))
                return out

            ws.alg.update = spy_update
            ws.learn(2)
            # Update 0: mirror=0.0, student_lr=WARMSTART_STUDENT_ENC_LR_START; update 1: linear ramp.
            self.assertAlmostEqual(seen_mir[0], 0.0, places=10)
            self.assertAlmostEqual(seen_mir[1], 0.035 / WARMSTART_MIRROR_WARMUP_ITERS, places=10)
            self.assertAlmostEqual(seen_stu[0], WARMSTART_STUDENT_ENC_LR_START, places=10)
            self.assertAlmostEqual(
                seen_stu[1],
                WARMSTART_STUDENT_ENC_LR_START
                + (1.0 / WARMSTART_STUDENT_ENC_WARMUP_ITERS)
                * (WARMSTART_STUDENT_ENC_LR_PEAK - WARMSTART_STUDENT_ENC_LR_START),
                places=10,
            )
            # Adaptive KL cannot push actor LR past WARMSTART_LR_CAP during warmup updates.
            self.assertTrue(all(lr <= WARMSTART_LR_CAP + 1e-12 for lr in seen_lr))
            self.assertLessEqual(float(ws.alg.optimizer.param_groups[0]["lr"]), WARMSTART_LR_CAP + 1e-12)


if __name__ == "__main__":
    unittest.main()
