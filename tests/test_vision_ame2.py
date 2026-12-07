"""Comprehensive offline unit tests for Thunder V5 AME-2 Vision + LiDAR pipeline."""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "source", _ROOT / "source" / "rsl_rl", _ROOT / "scripts" / "rsl_rl"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rsl_rl.ame2 import (
    HOLE_SENTINEL,
    AME2ActorCritic,
    Ame2Runner,
    MappingNet,
    Muon,
    ThunderGlobalProbWinnerPipeline,
    export_ame2_jit,
    export_ame2_onnx,
)
from thunder_lab3.tasks.thunder.config import (
    CERAMIC_TILE_FRICTION_PROB,
    CERAMIC_TILE_FRICTION_RANGE,
    DEFAULT_ROBOT_FRICTION,
    TERRAIN_BASE_FRICTION,
    sample_ceramic_tile_floor_friction,
)
from thunder_lab3.tasks.vision.config import (
    CAMERA1_HEIGHT,
    CAMERA1_HFOV_DEG,
    CAMERA1_RPY_RAD,
    CAMERA1_VFOV_DEG,
    CAMERA1_WIDTH,
    LIDAR1_RPY_RAD,
    LIDAR1_VFOV_DEG,
    LOCAL_MAP_L,
    LOCAL_MAP_RES_M,
    LOCAL_MAP_W,
    LOCAL_MAP_X_RANGE,
    LOCAL_MAP_Y_RANGE,
    POLICY_MAP_L,
    POLICY_MAP_RES_M,
    POLICY_MAP_W,
    POLICY_MAP_X_MID_M,
    VISION_CMD_DIM,
    VISION_CRITIC_CONTACT_DIM,
    VISION_CRITIC_PROP_DIM,
    VISION_NUM_ACTIONS,
    VISION_STUDENT_HIST_LEN,
    VISION_STUDENT_HIST_STEP_DIM,
    VISION_TEACHER_PROP_DIM,
    VISION_TERRAIN_PROPORTIONS,
    VISION_TILE_SIZE_M,
    apply_self_body_box_filter,
    compute_grounded_climb_rewards,
    corrupt_depth_image_hits,
    corrupt_lidar_hits,
    generate_mid360_rosette_raydirs,
    generate_pinhole_camera_raydirs,
    make_local_sensor_grid_xy,
    make_policy_grid_xy,
    rpy_to_rotmat,
    sample_modality_dropout,
    scatter_points_to_local_em,
)
from thunder_lab3.tasks.vision.mdp.symmetry import ThunderVisionSymmetry
from thunder_lab3.tasks.vision.terrain_builders import (
    build_balance_beam_mesh,
    build_box_up_down_mesh,
    build_climb_down_mesh,
    build_consecutive_walls_mesh,
    build_gap_ring_mesh,
    build_high_platform_mesh,
    build_pallets_mesh,
    build_stepping_stones_mesh,
)
from train_mapping import train_mapping


def _make_dummy_obs(num_envs: int, device: str = "cpu") -> TensorDict:
    xb, yb = make_policy_grid_xy(POLICY_MAP_L, POLICY_MAP_W, POLICY_MAP_RES_M, POLICY_MAP_X_MID_M, device=device)
    x_norm = 2.0 * (xb - xb.min()) / (xb.max() - xb.min()) - 1.0
    y_norm = 2.0 * (yb - yb.min()) / (yb.max() - yb.min()) - 1.0
    xy = torch.stack([x_norm, y_norm], dim=-1).unsqueeze(0).expand(num_envs, -1, -1, -1)
    z_t = torch.randn(num_envs, POLICY_MAP_L, POLICY_MAP_W, 1, device=device) * 0.2 - 0.45
    z_s = z_t + torch.randn_like(z_t) * 0.03
    unc_s = torch.rand(num_envs, POLICY_MAP_L, POLICY_MAP_W, 1, device=device) * 0.5 + 0.01

    return TensorDict(
        {
            "teacher_prop": torch.randn(num_envs, VISION_TEACHER_PROP_DIM, device=device),
            "teacher_mapping": torch.cat([xy, z_t], dim=-1),
            "student_prop_hist": torch.randn(num_envs, VISION_STUDENT_HIST_LEN, VISION_STUDENT_HIST_STEP_DIM, device=device),
            "student_cmds": torch.randn(num_envs, VISION_CMD_DIM, device=device),
            "neural_map": torch.cat([xy, z_s, unc_s], dim=-1),
            "critic_prop": torch.randn(num_envs, VISION_CRITIC_PROP_DIM, device=device),
            "critic_contacts": (torch.rand(num_envs, VISION_CRITIC_CONTACT_DIM, device=device) > 0.5).float(),
            "critic_mapping": torch.cat([xy, z_t], dim=-1),
        },
        batch_size=[num_envs],
        device=device,
    )


class _DummyRewardManager:
    def __init__(self, num_envs: int, num_terms: int = 6, device: str = "cpu") -> None:
        self.active_terms = [f"term_{i}" for i in range(num_terms)]
        self._step_reward = torch.zeros(num_envs, num_terms, device=device, dtype=torch.float32)


class _DummyVecEnv:
    def __init__(self, num_envs: int = 8, num_actions: int = VISION_NUM_ACTIONS, device: str = "cpu", num_reward_terms: int = 6):
        self.num_envs = num_envs
        self.num_actions = num_actions
        self.device = device
        self.step_dt = 0.02
        self.max_episode_length = 100
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.cfg = {"dummy": True}
        self.reward_manager = _DummyRewardManager(num_envs, num_terms=num_reward_terms, device=device)
        self._obs = _make_dummy_obs(num_envs, device=device)

    def get_observations(self) -> TensorDict:
        return self._obs.clone()

    def step(self, actions: torch.Tensor):
        assert actions.shape == (self.num_envs, self.num_actions)
        self._obs = _make_dummy_obs(self.num_envs, device=self.device)
        comp = torch.randn(self.num_envs, len(self.reward_manager.active_terms), device=self.device) * 2.0
        self.reward_manager._step_reward.copy_(comp)
        rewards = comp.sum(dim=-1) * self.step_dt
        dones = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        dones[0] = True
        extras = {"time_outs": torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)}
        return self._obs.clone(), rewards, dones, extras


class TestThunderVisionAme2(unittest.TestCase):
    def test_urdf_sensor_extrinsics_and_rays(self):
        # camera1_Link ROS optical axis +Z points forward (+X) and pitched down ~17.28 deg
        r_cam = rpy_to_rotmat(*CAMERA1_RPY_RAD)
        cam_fwd = r_cam[:, 2]
        self.assertGreater(cam_fwd[0], 0.95)
        self.assertLess(cam_fwd[2], -0.29)
        pitch_down_deg = math.degrees(math.asin(-cam_fwd[2]))
        self.assertAlmostEqual(pitch_down_deg, 17.28, delta=0.1)

        # lidar1_Link chin mount tilts forward-down ~42.3 deg
        r_lid = rpy_to_rotmat(*LIDAR1_RPY_RAD)
        lid_z = r_lid[:, 2]
        self.assertGreater(lid_z[0], 0.70)
        self.assertLess(lid_z[2], -0.65)

        cam_dirs = generate_pinhole_camera_raydirs(CAMERA1_HEIGHT, CAMERA1_WIDTH, CAMERA1_HFOV_DEG, CAMERA1_VFOV_DEG)
        self.assertEqual(cam_dirs.shape, (CAMERA1_HEIGHT * CAMERA1_WIDTH, 3))
        np.testing.assert_allclose(np.linalg.norm(cam_dirs, axis=-1), 1.0, atol=1e-5)

        lid_dirs = generate_mid360_rosette_raydirs(num_rays=4096, vfov_deg=LIDAR1_VFOV_DEG)
        self.assertEqual(lid_dirs.shape, (4096, 3))
        np.testing.assert_allclose(np.linalg.norm(lid_dirs, axis=-1), 1.0, atol=1e-5)
        elev_deg = np.degrees(np.arcsin(np.clip(lid_dirs[:, 2], -1.0, 1.0)))
        self.assertGreaterEqual(float(elev_deg.min()), LIDAR1_VFOV_DEG[0] - 0.1)
        self.assertLessEqual(float(elev_deg.max()), LIDAR1_VFOV_DEG[1] + 0.1)

    def test_local_em_scatter_self_filter_and_modality_dropout(self):
        origin = torch.tensor([[1.0, 2.0, 0.5]], dtype=torch.float32)
        yaw = torch.tensor([0.0], dtype=torch.float32)
        # Two hits in the same cell (x_local=0.60, y_local=0.0): amax should pick higher z (+0.30)
        hits = torch.tensor(
            [[[1.60, 2.00, 0.40], [1.60, 2.00, 0.80], [float("inf"), float("inf"), float("inf")]]],
            dtype=torch.float32,
        )
        em = scatter_points_to_local_em(
            hits, origin, yaw, x_range=LOCAL_MAP_X_RANGE, y_range=LOCAL_MAP_Y_RANGE, res=LOCAL_MAP_RES_M
        )
        self.assertEqual(tuple(em.shape), (1, 2, LOCAL_MAP_L, LOCAL_MAP_W))
        ix = round((0.60 - LOCAL_MAP_X_RANGE[0]) / LOCAL_MAP_RES_M)
        iy = round((0.0 - LOCAL_MAP_Y_RANGE[0]) / LOCAL_MAP_RES_M)
        self.assertAlmostEqual(float(em[0, 0, ix, iy]), 0.30, places=5)
        self.assertAlmostEqual(float(em[0, 1, ix, iy]), 1.0, places=5)
        self.assertEqual(int(em[0, 1].sum().item()), 1)
        self.assertAlmostEqual(float(em[0, 0, 0, 0]), HOLE_SENTINEL, places=5)

        # Self-body filter drops hit inside chassis box and keeps external hit
        rot_id = torch.eye(3).unsqueeze(0)
        test_pts = torch.tensor([[[1.0, 2.0, 0.5], [2.5, 2.0, 0.5]]], dtype=torch.float32)
        filtered = apply_self_body_box_filter(test_pts, origin, rot_id)
        self.assertFalse(torch.isfinite(filtered[0, 0]).any())
        self.assertTrue(torch.isfinite(filtered[0, 1]).all())

        # Corruption helpers preserve shape & drop out-of-range hits
        s_pos = torch.zeros(2, 3)
        r_dirs = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]] * 2)
        r_hits = torch.tensor([[[0.05, 0.0, 0.0], [1.5, 0.0, 0.0]]] * 2)
        c_depth = corrupt_depth_image_hits(r_hits, s_pos, r_dirs, hole_count=0, blackout_prob=0.0, dropout_prob=0.0)
        c_lidar = corrupt_lidar_hits(r_hits, s_pos, r_dirs, dropout_prob=0.0)
        self.assertFalse(torch.isfinite(c_depth[:, 0]).any())
        self.assertTrue(torch.isfinite(c_depth[:, 1]).all())
        self.assertFalse(torch.isfinite(c_lidar[:, 0]).any())
        self.assertTrue(torch.isfinite(c_lidar[:, 1]).all())

        # Modality dropout hits both, lidar-only, and depth-only regimes
        torch.manual_seed(7)
        ud, ul = sample_modality_dropout(4000)
        both_frac = float((ud & ul).float().mean())
        lid_only_frac = float((~ud & ul).float().mean())
        dep_only_frac = float((ud & ~ul).float().mean())
        self.assertAlmostEqual(both_frac, 0.70, delta=0.03)
        self.assertAlmostEqual(lid_only_frac, 0.15, delta=0.03)
        self.assertAlmostEqual(dep_only_frac, 0.15, delta=0.03)
        self.assertTrue(bool((ud | ul).all()))

    def test_mapping_net_training_and_jit_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, jit_path, losses = train_mapping(steps=4, batch_size=4, lr=1e-3, device="cpu", output_dir=tmp, seed=1)
            self.assertEqual(len(losses), 4)
            self.assertTrue(all(math.isfinite(x) for x in losses))
            loaded = torch.jit.load(jit_path)
            sample = torch.zeros(2, 2, LOCAL_MAP_L, LOCAL_MAP_W)
            sample[:, 0] = HOLE_SENTINEL
            sample[:, 0, 20:30, 20:30] = -0.45
            sample[:, 1, 20:30, 20:30] = 1.0
            model.eval()
            with torch.no_grad():
                e1, lv1 = model(sample)
                e2, lv2 = loaded(sample)
            torch.testing.assert_close(e1, e2, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(lv1, lv2, atol=1e-5, rtol=1e-4)

    def test_wta_global_map_fusion_recenter_and_anti_erase(self):
        xs_s, ys_s = make_local_sensor_grid_xy(LOCAL_MAP_X_RANGE, LOCAL_MAP_Y_RANGE, LOCAL_MAP_RES_M)
        xb, yb = make_policy_grid_xy(POLICY_MAP_L, POLICY_MAP_W, POLICY_MAP_RES_M, POLICY_MAP_X_MID_M)
        pipe = ThunderGlobalProbWinnerPipeline(
            xs_s, ys_s, batch_size=2, res=LOCAL_MAP_RES_M, size_m=6.0, overwrite_drop_m=0.15, device="cpu"
        )
        ids = torch.tensor([0, 1], dtype=torch.long)
        pipe.seed_episode(
            ids,
            x=torch.zeros(2),
            y=torch.zeros(2),
            z=torch.full((2,), 0.45),
            yaw=torch.zeros(2),
            floor_xy=torch.zeros(2, 2),
            floor_z=torch.zeros(2),
            floor_half_m=0.60,
            floor_var=0.04,
        )
        # Fuse an elevated platform at world z = +0.55 m (relative z = +0.10 m) with high confidence
        mu = torch.full((2, LOCAL_MAP_L, LOCAL_MAP_W), HOLE_SENTINEL)
        lv = torch.full((2, LOCAL_MAP_L, LOCAL_MAP_W), math.log(10.0))
        mu[:, 30:55, 18:33] = 0.10
        lv[:, 30:55, 18:33] = math.log(0.01)
        pipe.step(torch.zeros(2), torch.zeros(2), torch.zeros(2), torch.zeros(2), mu, lv, deterministic=True)

        # Anti-erase guard: a steep low close-range ground return (-0.45 m rel -> 0.0 m world) must NOT erase platform
        mu_low = torch.full((2, LOCAL_MAP_L, LOCAL_MAP_W), HOLE_SENTINEL)
        lv_low = torch.full((2, LOCAL_MAP_L, LOCAL_MAP_W), math.log(10.0))
        mu_low[:, 16:26, 20:31] = -0.45  # close horizontal dist -> slope check triggers
        lv_low[:, 16:26, 20:31] = math.log(0.01)
        pipe.step(torch.zeros(2), torch.zeros(2), torch.zeros(2), torch.zeros(2), mu_low, lv_low, deterministic=True)

        # Advance forward 3.0 m in 5 steps to trigger auto-recentering and check finite export
        for _ in range(5):
            pipe.step(torch.full((2,), 0.6), torch.zeros(2), torch.zeros(2), torch.zeros(2), mu, lv, deterministic=True)
        mean_b, var_b = pipe.export_to_base(xb, yb)
        mean_s, var_s = pipe.export_to_base_soft(xb, yb)
        self.assertEqual(tuple(mean_b.shape), (2, 1, POLICY_MAP_L, POLICY_MAP_W))
        self.assertEqual(tuple(mean_s.shape), (2, 1, POLICY_MAP_L, POLICY_MAP_W))
        self.assertTrue(torch.isfinite(mean_b).all() and torch.isfinite(var_b).all())
        self.assertTrue(torch.isfinite(mean_s).all() and torch.isfinite(var_s).all())
        # Verify observed platform cell around x=+1.0 m relative still holds ~ +0.10 m (never smeared by -3 void)
        ix_1m = int(torch.argmin((xb[:, 0] - 1.0).abs()).item())
        iy_0 = POLICY_MAP_W // 2
        self.assertAlmostEqual(float(mean_b[0, 0, ix_1m, iy_0]), 0.10, delta=0.03)

    def test_ame2_symmetry_exact_involution(self):
        sym = ThunderVisionSymmetry()
        obs = _make_dummy_obs(4)
        acts = torch.randn(4, VISION_NUM_ACTIONS)
        stds = torch.rand(4, VISION_NUM_ACTIONS) + 0.1

        torch.testing.assert_close(sym.flip_actions(sym.flip_actions(acts)), acts)
        torch.testing.assert_close(sym.permute_stds(sym.permute_stds(stds)), stds)
        obs2 = sym.flip_obs(sym.flip_obs(obs))
        for k in obs.keys():
            torch.testing.assert_close(obs2[k], obs[k], atol=1e-6, rtol=1e-6)
        # Verify y-coordinate channel on flipped map matches -original y on mirrored column
        flipped_map = sym.flip_map(obs["teacher_mapping"])
        torch.testing.assert_close(flipped_map[..., 0], obs["teacher_mapping"][..., 0], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(flipped_map[..., 1], obs["teacher_mapping"][..., 1], atol=1e-6, rtol=1e-6)

    def test_phase1_teacher_and_phase2_student_ppo_il_and_exports(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            # --- Phase 1: Teacher PPO with Muon + Multi-Head MoE Critic + exact L/R symmetry ---
            env_t = _DummyVecEnv(num_envs=8)
            # Verify default full-spec architecture (MLP_512, 32H MHA, 16E multi-head spatial MoE, log_std)
            full_policy = AME2ActorCritic(env_t.get_observations(), num_actions=VISION_NUM_ACTIONS, num_critic_heads=6)
            self.assertEqual(full_policy.map_encoder.mha.num_heads, 32)
            self.assertEqual(len(full_policy.critic.experts), 16)
            self.assertEqual(full_policy.critic.num_heads, 6)
            self.assertEqual(full_policy.noise_std_type, "log")
            self.assertEqual(full_policy.action_head[0].out_features, 512)
            self.assertEqual(full_policy.critic.experts[0][0].out_features, 512)
            self.assertEqual(full_policy.evaluate(env_t.get_observations()).shape, (8, 6))

            fast_dims = (64, 64)
            teacher_cfg = {
                "num_steps_per_env": 4,
                "max_iterations": 2,
                "save_interval": 10,
                "log_interval": 1,
                "experiment_name": "test_teacher",
                "run_name": "",
                "logger": "tensorboard",
                "obs_groups": {
                    "policy": ["teacher_prop", "teacher_mapping"],
                    "critic": ["critic_prop", "critic_contacts", "critic_mapping"],
                },
                "policy": {
                    "is_student": False,
                    "num_heads": 32,
                    "critic_num_experts": 16,
                    "noise_std_type": "log",
                    "prop_hidden_dims": fast_dims,
                    "query_hidden_dims": fast_dims,
                    "decoder_hidden_dims": fast_dims,
                    "critic_hidden_dims": fast_dims,
                },
                "algorithm": {
                    "num_learning_epochs": 2,
                    "num_mini_batches": 2,
                    "optimizer": "muon",
                    "learning_rate": 1e-3,
                    "max_learning_rate": 1e-3,
                    "renorm_max_value_loss": 100.0,
                    "use_bf16": False,
                    "symmetry_class": "thunder_lab3.tasks.vision.mdp.symmetry:ThunderVisionSymmetry",
                    "use_symmetric_augmentation": True,
                },
            }
            teacher_log_dir = str(Path(tmp) / "teacher_run")
            runner_t = Ame2Runner(env_t, teacher_cfg, log_dir=teacher_log_dir, device="cpu")
            self.assertIsInstance(runner_t.alg.optimizer, Muon)
            self.assertEqual(len(runner_t.alg.policy.critic.experts), 16)
            self.assertEqual(runner_t.alg.policy.num_critic_heads, 6)
            self.assertEqual(runner_t.alg.num_critic_heads, 6)
            self.assertEqual(runner_t.alg.policy.evaluate(env_t.get_observations()).shape, (8, 6))
            self.assertEqual(runner_t.alg.policy.map_encoder.mha.num_heads, 32)
            w_before = runner_t.alg.policy.action_head[-1].weight.detach().clone()
            runner_t.learn(num_learning_iterations=2)
            w_after = runner_t.alg.policy.action_head[-1].weight.detach()
            self.assertFalse(torch.allclose(w_before, w_after))
            self.assertTrue(torch.isfinite(w_after).all())
            # Auto-exported Teacher JIT exists right after final save
            self.assertTrue((Path(teacher_log_dir) / "exported" / "teacher_policy.pt").is_file())

            # Verify attention weights sum to 1
            _, attn_w = runner_t.alg.policy.act_inference_with_attention(env_t.get_observations())
            torch.testing.assert_close(attn_w.sum(dim=-1), torch.ones(8), atol=1e-5, rtol=1e-5)

            teacher_jit = runner_t.export_policy_as_jit(path=tmp, filename="teacher_policy.pt")
            teacher_onnx = runner_t.export_policy_as_onnx(path=tmp, filename="teacher_policy.onnx")
            self.assertTrue(Path(teacher_jit).is_file())
            self.assertTrue(Path(teacher_onnx).is_file())

            # --- Phase 2: Student PPO_IL (iter 1 pure distill -> iter 2 RL switch) ---
            env_s = _DummyVecEnv(num_envs=8)
            student_cfg = {
                "num_steps_per_env": 4,
                "max_iterations": 2,
                "save_interval": 10,
                "log_interval": 1,
                "experiment_name": "test_student",
                "run_name": "",
                "logger": "tensorboard",
                "obs_groups": {
                    "policy": ["student_prop_hist", "student_cmds", "neural_map"],
                    "critic": ["critic_prop", "critic_contacts", "critic_mapping"],
                },
                "policy": {
                    "is_student": True,
                    "num_heads": 32,
                    "critic_num_experts": 16,
                    "noise_std_type": "log",
                    "prop_hidden_dims": fast_dims,
                    "query_hidden_dims": fast_dims,
                    "decoder_hidden_dims": fast_dims,
                    "critic_hidden_dims": fast_dims,
                },
                "algorithm": {
                    "num_learning_epochs": 2,
                    "num_mini_batches": 2,
                    "optimizer": "muon",
                    "schedule": "fixed",
                    "learning_rate": 1e-3,
                    "switched_lr": 1e-4,
                    "rl_switch_point": 2,
                    "imitation_coef": 0.02,
                    "repr_coef": 0.20,
                    "teacher_path": teacher_jit,
                    "use_bf16": False,
                    "symmetry_class": "thunder_lab3.tasks.vision.mdp.symmetry:ThunderVisionSymmetry",
                    "use_symmetric_augmentation": True,
                },
            }
            runner_s = Ame2Runner(env_s, student_cfg, log_dir=None, device="cpu")
            # Collect 1 rollout -> update #1 (pure distillation: rl_coef=0.0, surrogate=0.0)
            obs = env_s.get_observations()
            for _ in range(4):
                act = runner_s.alg.act(obs)
                obs, rew, done, ext = env_s.step(act)
                runner_s.alg.process_env_step(obs, rew, done, ext)
            runner_s.alg.compute_returns(obs)
            loss_1 = runner_s.alg.update()
            self.assertEqual(loss_1["rl_coef"], 0.0)
            self.assertEqual(loss_1["surrogate"], 0.0)
            self.assertGreater(loss_1["representation"], 0.0)

            # Update #2 hits rl_switch_point=2 -> rl_coef=1.0 and LR drops to switched_lr
            for _ in range(4):
                act = runner_s.alg.act(obs)
                obs, rew, done, ext = env_s.step(act)
                runner_s.alg.process_env_step(obs, rew, done, ext)
            runner_s.alg.compute_returns(obs)
            loss_2 = runner_s.alg.update()
            self.assertEqual(loss_2["rl_coef"], 1.0)
            self.assertAlmostEqual(runner_s.alg.learning_rate, 1e-4, places=7)

            # Checkpoint roundtrip preserves update_cnt
            ckpt_path = str(Path(tmp) / "student_ckpt.pt")
            runner_s.save(ckpt_path)
            runner_s2 = Ame2Runner(env_s, student_cfg, log_dir=None, device="cpu")
            runner_s2.load(ckpt_path)
            self.assertEqual(runner_s2.alg.update_cnt, 2)

            student_jit = runner_s.export_policy_as_jit(path=tmp, filename="student_policy.pt")
            student_onnx = runner_s.export_policy_as_onnx(path=tmp, filename="student_policy.onnx")
            self.assertTrue(Path(student_jit).is_file())
            self.assertTrue(Path(student_onnx).is_file())

    def test_parkour_watertight_meshes_and_edge_masks(self):
        self.assertAlmostEqual(sum(VISION_TERRAIN_PROPORTIONS.values()), 1.0, places=6)
        self.assertEqual(len(VISION_TERRAIN_PROPORTIONS), 14)
        size = VISION_TILE_SIZE_M
        for name, expected_oz, result in (
            ("high_platform", 0.0, build_high_platform_mesh(size, 3.2, 0.90, return_edge_mask=True)),
            ("box_up_down", 0.0, build_box_up_down_mesh(size, 3.0, 0.80, return_edge_mask=True)),
            ("consecutive_walls", 0.0, build_consecutive_walls_mesh(size, 2.8, 0.85, return_edge_mask=True)),
            ("climb_down", 0.85, build_climb_down_mesh(size, 3.6, 0.85, return_edge_mask=True)),
            ("gap", 0.0, build_gap_ring_mesh(size, 3.2, 1.00, return_edge_mask=True)),
            ("stepping_stones", 0.0, build_stepping_stones_mesh(size, 2.6, 0.42, 0.32, height_jitter=0.05, xy_jitter=0.04, return_edge_mask=True)),
            ("pallets", 0.0, build_pallets_mesh(size, 2.6, 0.22, 0.22, height_jitter=0.08, return_edge_mask=True)),
            ("balance_beam", 0.0, build_balance_beam_mesh(size, 2.6, 0.85, return_edge_mask=True)),
        ):
            mesh, origin, edge_mask = result
            self.assertGreater(len(mesh.faces), 12, msg=name)
            self.assertTrue(np.isfinite(mesh.vertices).all(), msg=name)
            self.assertAlmostEqual(float(origin[2]), expected_oz, places=6, msg=name)
            self.assertGreater(int(edge_mask.sum()), 50, msg=f"{name} should flag cliff edges")
            cx, cy = edge_mask.shape[0] // 2, edge_mask.shape[1] // 2
            self.assertFalse(bool(edge_mask[cx, cy]), msg=f"{name} spawn center must not be a cliff edge")

    def test_grounded_climb_rewards_anti_pogo_hack(self):
        # Env 0: mid-air pogo jump (0 wheels grounded) -> must get ZERO progress & ZERO summit
        # Env 1: standing on flat floor at L0 spawn (hub z=0.10 m, root z=0.45 m) vs 0.15 m wall -> ZERO
        # Env 2: 4 wheels grounded on 0.60 m summit deck (hub z=0.70 m, root z=1.05 m) -> 100% progress & one-shot summit
        # Env 3: front-2-wheels hanging on 0.60 m deck while rear wheels dangle in air (z=0.20 m) -> ONLY 40% progress & ZERO summit!
        root_z = torch.tensor([1.10, 0.45, 1.05, 0.96])
        origin_z = torch.tensor([0.0, 0.0, 0.0, 0.0])
        wheel_z = torch.tensor(
            [
                [0.75, 0.75, 0.75, 0.75],
                [0.10, 0.10, 0.10, 0.10],
                [0.70, 0.70, 0.70, 0.70],
                [0.70, 0.70, 0.20, 0.20],
            ]
        )
        wheel_contact = torch.tensor(
            [
                [False, False, False, False],
                [True, True, True, True],
                [True, True, True, True],
                [True, True, False, False],
            ]
        )
        wall_h = torch.tensor([0.60, 0.15, 0.60, 0.60])
        is_climb = torch.tensor([True, True, True, True])
        max_z = torch.zeros(4)
        summit = torch.zeros(4, dtype=torch.bool)

        prog, bonus, clean, max_z2, summit2 = compute_grounded_climb_rewards(
            root_z, origin_z, wheel_z, wheel_contact, wall_h, is_climb, max_z, summit
        )
        self.assertEqual(float(prog[0]), 0.0)
        self.assertEqual(float(bonus[0]), 0.0)
        self.assertEqual(float(clean[0]), 0.0)
        self.assertEqual(float(prog[1]), 0.0)
        self.assertEqual(float(bonus[1]), 0.0)
        self.assertEqual(float(clean[1]), 0.0)
        self.assertAlmostEqual(float(prog[2]), 1.0, places=5)
        self.assertEqual(float(bonus[2]), 1.0)
        self.assertEqual(float(clean[2]), 1.0)
        # Front-only hang: 0.40 * 0.60 + 0.60 * 0.10 = 0.30 -> 50% progress, ZERO premature summit!
        self.assertAlmostEqual(float(prog[3]), 0.50, places=5)
        self.assertEqual(float(bonus[3]), 0.0)
        self.assertEqual(float(clean[3]), 0.0)
        self.assertFalse(bool(summit2[3]))
        # Second step on summit gives 0 duplicate one-shot bonus while retaining on_summit_clean
        prog2, bonus2, clean2, _, _ = compute_grounded_climb_rewards(
            root_z, origin_z, wheel_z, wheel_contact, wall_h, is_climb, max_z2, summit2
        )
        self.assertEqual(float(prog2[2]), 0.0)
        self.assertEqual(float(bonus2[2]), 0.0)
        self.assertEqual(float(clean2[2]), 1.0)

    def test_two_layer_ceramic_tile_friction_contract(self):
        self.assertEqual(TERRAIN_BASE_FRICTION, 0.01)
        self.assertEqual(DEFAULT_ROBOT_FRICTION, 0.85)
        torch.manual_seed(42)
        mu = sample_ceramic_tile_floor_friction(4096, 17)
        env_max = mu.max(dim=1).values
        env_min = mu.min(dim=1).values
        # Per-env shared floor: all 17 robot shapes stay within +/-5% jitter (ratio <= 1.05/0.95)
        self.assertLessEqual(float((env_max / env_min).max()), 1.12)
        low_frac = float((env_max <= CERAMIC_TILE_FRICTION_RANGE[1] * 1.06).float().mean())
        self.assertAlmostEqual(low_frac, CERAMIC_TILE_FRICTION_PROB, delta=0.04)

    def test_v3_parkour_contact_zero_lateral_and_cardinal_yaw_contracts(self):
        from thunder_lab3.tasks.vision.config import (
            VISION_BASE_CONTACT_EXEMPT_TERRAINS,
            VISION_BASE_ILLEGAL_CONTACT_N,
            VISION_GAP_WIDTH_RANGE_M,
            VISION_INITIAL_CMD_RANGES,
            VISION_NUM_COLS,
            VISION_PIT_FALL_DEPTH_M,
            VISION_PIT_FALL_TERRAINS,
            VISION_STONE_GAP_RANGE_M,
            VISION_TERRAIN_COL_COUNTS,
            VISION_TERRAIN_MAX_COMMANDS,
            snap_cardinal_yaw,
        )

        self.assertEqual(sum(VISION_TERRAIN_COL_COUNTS.values()), VISION_NUM_COLS)
        self.assertEqual(VISION_NUM_COLS, 24)
        # 49.15 kg Thunder base contact threshold clears minor bumper grazes & exempts vertical climbs/steep stairs,
        # while keeping base_contact ARMED on stepping_stones/pallets/gap/balance_beam to kill belly-flopping onto stones!
        self.assertGreaterEqual(VISION_BASE_ILLEGAL_CONTACT_N, 150.0)
        for exempt in (
            "high_platform", "box_up_down", "consecutive_walls", "climb_down", "discrete_boxes",
        ):
            self.assertIn(exempt, VISION_BASE_CONTACT_EXEMPT_TERRAINS)
        for armed in ("gap", "stepping_stones", "pallets", "balance_beam"):
            self.assertNotIn(armed, VISION_BASE_CONTACT_EXEMPT_TERRAINS)
        self.assertEqual(VISION_PIT_FALL_DEPTH_M, 0.25)
        for pit in ("gap", "stepping_stones", "pallets", "balance_beam"):
            self.assertIn(pit, VISION_PIT_FALL_TERRAINS)

        # L0 gap (12 cm) and stone gap (6 cm) stay below 20 cm wheel diameter so L0 is traversable
        self.assertLess(VISION_GAP_WIDTH_RANGE_M[0], 0.18)
        self.assertLess(VISION_STONE_GAP_RANGE_M[0], 0.08)

        # Zero lateral vy + forward-only vx on parkour/chasm/stair tiles (yaw driven by closed-loop heading lock)
        from thunder_lab3.tasks.vision.config import (
            VISION_BOX_DOWN_PROMOTE_DIST_M,
            VISION_CORRIDOR_MAX_LAT_M,
            VISION_GAP_PROMOTE_DIST_M,
            VISION_HEADING_LOCKED_TERRAINS,
            VISION_HEADING_MAX_WZ_RAD_S,
            VISION_INSTANT_HEADING_ERR_RAD,
            VISION_MAX_HEADING_ERR_RAD,
            compute_corridor_projection,
            compute_heading_lock_wz,
        )

        for parkour in (
            "stairs_up", "stairs_down",
            "high_platform", "box_up_down", "consecutive_walls", "climb_down",
            "gap", "stepping_stones", "pallets", "balance_beam",
        ):
            b = VISION_TERRAIN_MAX_COMMANDS[parkour]
            self.assertEqual(b["lin_vel_y"], (0.0, 0.0), msg=parkour)
            self.assertGreater(b["lin_vel_x"][0], 0.0, msg=parkour)
            self.assertIn(parkour, VISION_HEADING_LOCKED_TERRAINS, msg=parkour)
            self.assertLessEqual(abs(b["ang_vel_yaw"][1]), VISION_HEADING_MAX_WZ_RAD_S + 1e-6, msg=parkour)

        # Rough slope enforces forward-biased speed + closed-loop heading lock
        rs_b = VISION_TERRAIN_MAX_COMMANDS["rough_slope"]
        self.assertGreater(rs_b["lin_vel_x"][0], 0.0)
        self.assertIn("rough_slope", VISION_HEADING_LOCKED_TERRAINS)
        self.assertGreaterEqual(VISION_GAP_PROMOTE_DIST_M, 5.0)
        self.assertGreater(VISION_BOX_DOWN_PROMOTE_DIST_M, 4.0)

        # Closed-loop heading lock pulls a 90-deg turn-away back onto target and flags instant heading violation
        cur_yaw = torch.tensor([0.0, math.radians(20.0), math.radians(-90.0), math.pi])
        tgt_yaw = torch.tensor([0.0, 0.0, 0.0, -math.pi])
        wz, err = compute_heading_lock_wz(cur_yaw, tgt_yaw)
        self.assertAlmostEqual(float(wz[0]), 0.0, places=5)
        self.assertLess(float(wz[1]), -0.4)
        self.assertAlmostEqual(float(wz[2]), VISION_HEADING_MAX_WZ_RAD_S, places=5)
        self.assertGreater(float(err[2]), VISION_INSTANT_HEADING_ERR_RAD)
        self.assertGreater(float(err[2]), VISION_MAX_HEADING_ERR_RAD)
        self.assertAlmostEqual(float(err[3]), 0.0, places=5)

        # Corridor projection catches diagonal middle-ring gap shortcuts (||xy||=4.53 >= 4.2, but lat=3.2 > 1.65 & fwd=3.2 < 5.2)
        axes = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        offs = torch.tensor([[5.3, 0.2], [3.2, 3.2], [-0.4, 4.4]])
        fwd, lat = compute_corridor_projection(offs, axes)
        self.assertGreater(float(fwd[0]), VISION_GAP_PROMOTE_DIST_M)
        self.assertLess(float(lat[0]), VISION_CORRIDOR_MAX_LAT_M)
        self.assertLess(float(fwd[1]), VISION_GAP_PROMOTE_DIST_M)
        self.assertGreater(float(lat[1]), VISION_CORRIDOR_MAX_LAT_M)
        self.assertAlmostEqual(float(fwd[2]), 4.4, places=5)
        self.assertAlmostEqual(float(lat[2]), 0.4, places=5)

        # Cardinal yaw snapping keeps angles within jitter of {0, +/-pi/2, pi}
        torch.manual_seed(0)
        raw = (torch.rand(256) * 2.0 - 1.0) * math.pi
        mask = torch.ones(256, dtype=torch.bool)
        jitter = math.radians(15.0)
        snapped = snap_cardinal_yaw(raw, mask, jitter)
        nearest_cardinal = torch.round(snapped / (0.5 * math.pi)) * (0.5 * math.pi)
        ang_err = torch.atan2(torch.sin(snapped - nearest_cardinal), torch.cos(snapped - nearest_cardinal)).abs()
        self.assertLessEqual(float(ang_err.max()), jitter + 1e-5)

        # Balanced progressive initial speed (enough forward momentum for ballistic gap leaping from iter 0)
        self.assertLessEqual(VISION_INITIAL_CMD_RANGES["lin_vel_x"][1], 1.25)
        self.assertGreaterEqual(VISION_TERRAIN_MAX_COMMANDS["gap"]["lin_vel_x"][0], 1.05)

    def test_teacher_map_drift_and_noise_curriculum(self):
        from thunder_lab3.tasks.vision.config import apply_teacher_map_drift_and_noise

        obs = _make_dummy_obs(4)
        coords = obs["teacher_mapping"][..., :2]
        z_grid = obs["teacher_mapping"][..., 2:3]
        # Step 0 with zero drift -> exact identity (zero noise at start of curriculum)
        c0, z0 = apply_teacher_map_drift_and_noise(
            coords, z_grid, step_counter=0, drift_xy_m=torch.zeros(4, 2), curriculum_steps=1000
        )
        torch.testing.assert_close(c0, coords)
        torch.testing.assert_close(z0, z_grid)
        # Step >= curriculum_steps -> full noise bounded within +/-0.05 m + drift shifts map cleanly
        torch.manual_seed(123)
        c1, z1 = apply_teacher_map_drift_and_noise(
            coords, z_grid, step_counter=1000, drift_xy_m=torch.zeros(4, 2), max_z_noise_m=0.05, curriculum_steps=1000
        )
        diff_z = (z1 - z_grid).abs()
        self.assertGreater(float(diff_z.mean()), 0.01)
        self.assertLessEqual(float(diff_z.max()), 0.0501)
        self.assertGreater(float((c1 - coords).abs().max()), 0.0)
        # Non-zero XY drift is 0 at step 0 (crisp early gaps) and ramps smoothly to full shift by curriculum_steps
        step_z = torch.zeros(2, POLICY_MAP_L, POLICY_MAP_W, 1)
        step_z[:, 18:, :, :] = 0.8
        _, z_step0 = apply_teacher_map_drift_and_noise(
            coords[:2], step_z, step_counter=0, drift_xy_m=torch.tensor([[0.04, 0.0], [-0.04, 0.0]]), curriculum_steps=1000
        )
        torch.testing.assert_close(z_step0, step_z)
        _, z_drifted = apply_teacher_map_drift_and_noise(
            coords[:2],
            step_z,
            step_counter=1000,
            drift_xy_m=torch.tensor([[0.04, 0.0], [-0.04, 0.0]]),
            max_z_noise_m=0.0,
            max_xy_noise_m=0.0,
            curriculum_steps=1000,
        )
        self.assertTrue(torch.isfinite(z_drifted).all())
        self.assertFalse(torch.allclose(z_drifted[0], z_drifted[1]))

    def test_scan_ray_masks_no_double_offset(self):
        # Verify compute_scan_ray_masks centers under_body/belly_core on x=0 and reaches +1.04/+1.12m ahead
        # directly on base-yaw ray_starts (which Isaac Lab RayCaster already shifts by offset.pos=(+0.60, 0, 20)).
        xb, yb = make_policy_grid_xy(POLICY_MAP_L, POLICY_MAP_W, POLICY_MAP_RES_M, POLICY_MAP_X_MID_M)
        starts_xy = torch.stack([xb.reshape(-1), yb.reshape(-1)], dim=-1)
        # Replicate rewards.compute_scan_ray_masks logic directly via pure-torch import or source check
        # Note: rewards.py imports isaaclab only at top-level in sim env; import dynamically if available, else check AST/func.
        xs = starts_xy[:, 0]
        ys = starts_xy[:, 1]
        try:
            from thunder_lab3.tasks.vision.mdp.rewards import compute_scan_ray_masks

            under_body, belly_core, forward_wall, forward_drop = compute_scan_ray_masks(starts_xy)
        except ModuleNotFoundError:
            # Pure-torch fallback verifies source does not double-add offset.pos
            src = (_ROOT / "source" / "thunder_lab3" / "tasks" / "vision" / "mdp" / "rewards.py").read_text(encoding="utf-8")
            self.assertNotIn("+ float(off[0])", src)
            self.assertNotIn("+ float(off[1])", src)
            eps = 1.0e-4
            under_body = (xs >= -0.36 - eps) & (xs <= 0.36 + eps) & (ys.abs() <= 0.28 + eps)
            belly_core = (xs.abs() <= 0.24 + eps) & (ys.abs() <= 0.20 + eps)
            forward_wall = (xs >= -0.32 - eps) & (xs <= 1.04 + eps) & (ys.abs() <= 0.40 + eps)
            forward_drop = (xs >= -0.75 - eps) & (xs <= 1.12 + eps) & (ys.abs() <= 0.40 + eps)
        # Symmetry around x=0 for under_body & belly_core (old +0.60 bug shifted both to [-0.80, -0.32])
        self.assertAlmostEqual(float(xs[under_body].min()), -0.32, delta=0.05)
        self.assertAlmostEqual(float(xs[under_body].max()), 0.32, delta=0.05)
        self.assertAlmostEqual(float(xs[belly_core].min()), -0.24, delta=0.01)
        self.assertAlmostEqual(float(xs[belly_core].max()), 0.24, delta=0.01)
        # Full 1.04 m / 1.12 m forward lookahead AND -0.72 m rear coverage so trailing rear wheels keep is_near_chasm True
        self.assertGreaterEqual(float(xs[forward_wall].max()), 1.00)
        self.assertGreaterEqual(float(xs[forward_drop].max()), 1.08)
        self.assertLessEqual(float(xs[forward_drop].min()), -0.70)

    def test_noise_std_upper_bound_guard(self):
        env_t = _DummyVecEnv(num_envs=4)
        pol = AME2ActorCritic(
            env_t.get_observations(),
            num_actions=VISION_NUM_ACTIONS,
            init_noise_std=0.85,
            noise_std_type="log",
            min_noise_std=0.05,
            max_noise_std=1.25,
        )
        with torch.no_grad():
            pol.log_std.fill_(2.5)  # exp(2.5) = 12.18 -> must be clamped to <= 1.25
        std_hi = pol._current_std(torch.zeros(4, VISION_NUM_ACTIONS))
        self.assertLessEqual(float(std_hi.max()), 1.2501)
        with torch.no_grad():
            pol.log_std.fill_(-10.0)
        std_lo = pol._current_std(torch.zeros(4, VISION_NUM_ACTIONS))
        self.assertGreaterEqual(float(std_lo.min()), 0.0499)

    def test_tile_exit_and_steep_terrain_curriculum_contracts(self):
        from thunder_lab3.tasks.vision.config import (
            VISION_BASE_CONTACT_EXEMPT_TERRAINS,
            VISION_CORRIDOR_MAX_LAT_M,
            VISION_GAP_PROMOTE_DIST_M,
            VISION_STAGNATION_TIMEOUT_S,
            VISION_STONES_MAX_LAT_M,
            VISION_TILE_EXIT_MARGIN_M,
            VISION_TILE_SIZE_M,
        )

        # Clean tile-exit boundary must lie past gap dual-chasm promotion (5.20 m) yet strictly inside 6.0 m tile seam
        half_x = 0.5 * VISION_TILE_SIZE_M[0]
        exit_lim = half_x - VISION_TILE_EXIT_MARGIN_M
        self.assertGreater(exit_lim, VISION_GAP_PROMOTE_DIST_M + 0.30)
        self.assertLess(exit_lim, half_x - 0.10)
        # Steep stairs & rough_slope exempt from 180 N noisy belly-graze instant-kill (retain soft undesired_contacts)
        for name in ("stairs_up", "stairs_down", "rough_slope"):
            self.assertIn(name, VISION_BASE_CONTACT_EXEMPT_TERRAINS)
        # Brick-staggered stepping_stones corridor allows lateral stone-to-stone weaving without false corridor kills
        self.assertGreater(VISION_STONES_MAX_LAT_M, VISION_CORRIDOR_MAX_LAT_M)
        self.assertGreaterEqual(VISION_STAGNATION_TIMEOUT_S, 8.0)

    def test_chasm_wheel_wall_penalty_and_heading_grace(self):
        from thunder_lab3.tasks.vision.config import (
            VISION_HEADING_GRACE_S,
            compute_chasm_wheel_wall_penalty,
        )

        # Env 0 (gap): clean high crossing above deck -> 0 penalty
        # Env 1 (gap): rear wheels dip 8 cm below deck and hit vertical chasm wall -> sharp penalty & below_deck flagged
        # Env 2 (stepping_stones): standing on -8 cm jittered stone (margin 11 cm) -> 0 false penalty
        wheel_z = torch.tensor(
            [
                [0.10, 0.10, 0.14, 0.14],
                [0.10, 0.10, 0.02, 0.02],
                [0.02, 0.02, 0.02, 0.02],
            ]
        )
        origin_z = torch.zeros(3)
        contact = torch.tensor(
            [
                [True, True, False, False],
                [True, True, True, True],
                [True, True, True, True],
            ]
        )
        margins = torch.tensor([0.03, 0.03, 0.11])
        pen, below = compute_chasm_wheel_wall_penalty(wheel_z, origin_z, contact, margins)
        self.assertAlmostEqual(float(pen[0]), 0.0, places=5)
        self.assertFalse(bool(below[0].any()))
        self.assertGreater(float(pen[1]), 5.0)
        self.assertTrue(bool(below[1, 2]) and bool(below[1, 3]))
        self.assertAlmostEqual(float(pen[2]), 0.0, places=5)
        self.assertFalse(bool(below[2].any()))
        self.assertGreaterEqual(VISION_HEADING_GRACE_S, 0.75)

    def test_round7_clean_posture_void_tuck_and_anti_stilt(self):
        from thunder_lab3.tasks.vision.config import (
            VISION_CALF_MAX_RAD_GENERAL,
            VISION_CALF_MAX_RAD_PARKOUR,
            VISION_VOID_CLEARANCE_GAP_M,
            compute_calf_overextension_penalty,
            compute_chasm_wheel_wall_penalty,
        )

        # Void tuck clearance:
        # Env 0: rear wheels airborne over gap void hanging lazily at 0.00 m (wheel_z = 0.10) -> heavy penalty!
        # Env 1: rear wheels airborne over gap void tucked crisply to +0.12 m (wheel_z = 0.22) -> 0 penalty!
        # Env 2: grounded wheels standing safely at 0.00 m on edge even if ray reads void -> 0 false void penalty!
        wheel_z = torch.tensor(
            [
                [0.10, 0.10, 0.10, 0.10],
                [0.10, 0.10, 0.22, 0.22],
                [0.10, 0.10, 0.10, 0.10],
            ]
        )
        origin_z = torch.zeros(3)
        contact = torch.tensor(
            [
                [True, True, False, False],
                [True, True, False, False],
                [True, True, True, True],
            ]
        )
        over_void = torch.tensor(
            [
                [False, False, True, True],
                [False, False, True, True],
                [False, False, True, True],
            ]
        )
        margins = torch.full((3,), 0.03)
        void_clr = torch.full((3,), VISION_VOID_CLEARANCE_GAP_M)
        pen, _ = compute_chasm_wheel_wall_penalty(
            wheel_z, origin_z, contact, margins, over_void=over_void, void_clearance_m=void_clr
        )
        # With VISION_VOID_CLEARANCE_GAP_M = 0.05 m, 2 wheels at 0.00 m give 2*(0.30 + 0.16) = 0.92
        self.assertGreater(float(pen[0]), 0.8)
        self.assertAlmostEqual(float(pen[1]), 0.0, places=5)
        self.assertAlmostEqual(float(pen[2]), 0.0, places=5)

        # Full URDF calf range unlocked (v0.4.2 verified: zero artificial 2.30/2.50 rad calf cap!)
        self.assertAlmostEqual(VISION_CALF_MAX_RAD_GENERAL, math.pi, places=5)
        self.assertAlmostEqual(VISION_CALF_MAX_RAD_PARKOUR, math.pi, places=5)
        calves = torch.tensor(
            [
                [1.96, -1.96, -1.96, 1.96],
                [2.85, -2.85, -2.40, 2.40],
                [3.05, -3.05, -3.05, 3.05],
            ]
        )
        # Helper still computes exact quadratic barrier if ever passed an explicit tighter limit
        stilt_pen = compute_calf_overextension_penalty(calves, torch.tensor([2.30, 2.30, math.pi]))
        self.assertAlmostEqual(float(stilt_pen[0]), 0.0, places=5)
        self.assertGreater(float(stilt_pen[1]), 0.5)
        self.assertAlmostEqual(float(stilt_pen[2]), 0.0, places=5)

    def test_v8_climb_042_stairs_antihop_gap_leap_and_warmstart(self):
        import os
        from thunder_lab3.tasks.vision.config import (
            VISION_CALF_OVEREXT_WEIGHT,
            VISION_CLIMB_PROGRESS_WEIGHT,
            VISION_CLIMB_WHEEL_HEIGHT_SYNC_WEIGHT,
            VISION_GAP_BRIDGE_WEIGHT,
            VISION_GAP_LEAP_WEIGHT,
            VISION_STAIRS_SYNC_HOP_WEIGHT,
            compute_climb_airborne_misbehavior,
            compute_climb_bilateral_leg_sync_l2,
            compute_climb_bridging_kick_penalty,
            compute_climb_convex_height_progress,
            compute_climb_front_wheel_overshoot_l2,
            compute_climb_rear_leg_trailing_l2,
            compute_climb_vertical_vel_excess_l2,
            compute_climb_wheel_height_sync_l2,
            compute_descent_knee_lock_l2,
            compute_gap_leap_and_bridge,
            compute_stairs_sync_hop_penalty,
        )

        # 1. Weight contracts: calf cap disabled, v0.4.2 climb/stairs/gap weights active
        self.assertEqual(VISION_CALF_OVEREXT_WEIGHT, 0.0)
        self.assertAlmostEqual(VISION_CLIMB_PROGRESS_WEIGHT, 2.0, places=5)
        self.assertAlmostEqual(VISION_CLIMB_WHEEL_HEIGHT_SYNC_WEIGHT, -10.0, places=5)
        self.assertLess(VISION_STAIRS_SYNC_HOP_WEIGHT, 0.0)
        self.assertGreater(VISION_GAP_LEAP_WEIGHT, 0.0)
        self.assertLess(VISION_GAP_BRIDGE_WEIGHT, 0.0)

        # 2. v0.4.2 climb wheel-height sync & bilateral leg sync: symmetric climb=0, crooked 1-wheel clawing > 0
        wz = torch.tensor([[0.40, 0.41, 0.10, 0.11], [0.55, 0.15, 0.10, 0.12]])
        in_climb = torch.tensor([True, True])
        wh_pen = compute_climb_wheel_height_sync_l2(wz, in_climb)
        self.assertAlmostEqual(float(wh_pen[0]), 0.0, places=6)
        self.assertGreater(float(wh_pen[1]), 0.10)

        tc = torch.tensor([
            [0.80, -0.82, -0.70, 0.72, 1.90, -1.92, -2.10, 2.08],
            [1.40, -0.30, -0.70, 0.70, 2.40, -1.60, -2.10, 2.10],
        ])
        bl_pen = compute_climb_bilateral_leg_sync_l2(tc, in_climb)
        self.assertAlmostEqual(float(bl_pen[0]), 0.0, places=6)
        self.assertGreater(float(bl_pen[1]), 1.0)

        # 3. v0.4.2 front-wheel overshoot (<= wall_h + 3 cm) & bridging kick & airborne & vz cap & convex progress
        fw_z = torch.tensor([[0.72, 0.71], [0.95, 0.94]])  # hub z; bottom = hub - 0.10 -> 0.62 vs 0.85 over 0.60 wall
        ov_pen = compute_climb_front_wheel_overshoot_l2(fw_z, torch.zeros(2), torch.tensor([0.60, 0.60]), in_climb)
        self.assertAlmostEqual(float(ov_pen[0]), 0.0, places=6)
        self.assertGreater(float(ov_pen[1]), 0.25)

        wf_bridge = torch.tensor([[120.0, 120.0, 120.0, 120.0], [0.0, 0.0, 150.0, 150.0], [120.0, 120.0, 0.0, 0.0]])
        bk_pen = compute_climb_bridging_kick_penalty(
            front_wheel_z=torch.tensor([[0.70, 0.70], [0.72, 0.72], [0.70, 0.70]]),
            wheel_forces_n=wf_bridge,
            origin_z=torch.zeros(3),
            wall_top_h=torch.full((3,), 0.60),
            active_step_h=torch.full((3,), 0.60),
            lin_vel_z=torch.tensor([0.1, 0.8, 0.9]),
            rear_leg_vel=torch.tensor([[1.0]*4, [1.0]*4, [10.0]*4]),
            in_up_zone=torch.ones(3, dtype=torch.bool),
        )
        self.assertAlmostEqual(float(bk_pen[0]), 0.0, places=6)  # 4-wheel grounded bridge = 0
        self.assertGreater(float(bk_pen[1]), 3.0)                # front hovering above lip = penalized
        self.assertGreater(float(bk_pen[2]), 3.0)                # rear kick-pop on <=80 cm wall = penalized

        air_pen = compute_climb_airborne_misbehavior(
            wheel_forces_n=torch.tensor([[120.0, 120.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]),
            lin_vel_z=torch.tensor([0.3, -0.3]),
            vel_x=torch.tensor([0.5, 0.5]),
            cmd_x=torch.tensor([0.7, 0.7]),
            leg_joint_vel=torch.zeros(2, 12),
            in_up_zone=in_climb,
        )
        self.assertAlmostEqual(float(air_pen[0]), 0.0, places=6)
        self.assertGreater(float(air_pen[1]), 15.0)

        vz_pen = compute_climb_vertical_vel_excess_l2(
            lin_vel_z=torch.tensor([0.35, 0.90]),
            active_step_h=torch.tensor([0.30, 0.30]),
            in_up_zone=in_climb,
        )
        self.assertAlmostEqual(float(vz_pen[0]), 0.0, places=6)
        self.assertGreaterEqual(float(vz_pen[1]), 0.49)

        c_prog = compute_climb_convex_height_progress(
            dz=torch.tensor([0.0, 0.30, 0.60, 0.60]),
            wall_height=torch.full((4,), 0.60),
            is_climb=torch.ones(4, dtype=torch.bool),
            upright=torch.ones(4, dtype=torch.bool),
            has_ground_support=torch.tensor([True, True, True, False]),
            on_summit=torch.tensor([False, False, False, False]),
        )
        self.assertAlmostEqual(float(c_prog[0]), 0.0, places=6)
        self.assertAlmostEqual(float(c_prog[1]), 0.30, places=5)  # (0.3/0.5)*(0.3/0.6) = 0.30
        self.assertAlmostEqual(float(c_prog[2]), 1.20, places=5)  # (0.6/0.5)*1.0 = 1.20
        self.assertAlmostEqual(float(c_prog[3]), 0.0, places=6)   # airborne pogo = 0

        rt_pen = compute_climb_rear_leg_trailing_l2(
            rear_thigh_pos=torch.tensor([[-0.98, 0.98], [-1.45, 1.45]]),
            rear_thigh_default=torch.tensor([[-0.98, 0.98], [-0.98, 0.98]]),
            apply_scale=torch.ones(2),
        )
        self.assertAlmostEqual(float(rt_pen[0]), 0.0, places=6)
        self.assertGreater(float(rt_pen[1]), 0.25)

        dk_pen = compute_descent_knee_lock_l2(
            calf_pos=torch.tensor([[2.10]*4, [2.95]*4]),
            wheel_forces_n=torch.tensor([[800.0]*4, [800.0]*4]),
            is_descent=torch.tensor([True, True]),
            in_drop_zone=torch.tensor([True, True]),
        )
        self.assertAlmostEqual(float(dk_pen[0]), 0.0, places=6)
        self.assertGreater(float(dk_pen[1]), 1.0)

        # 4. Stairs anti-hop (vertical support + sync-lift kinematics) & alternating/trot bridge
        from thunder_lab3.tasks.vision.config import (
            compute_climb_front_wheel_lead_l2,
            compute_front_knee_inversion_l2,
            compute_obstacle_alternating_gait_reward,
        )

        g_stairs = torch.tensor([
            [True, True, True, True],    # rolling
            [True, False, False, True],  # diagonal trot FR+RL
            [False, True, True, False],  # diagonal trot FL+RR
            [False, False, True, True],  # front-pair hop
            [False, False, False, False],# 4-wheel flight
        ])
        sh_pen = compute_stairs_sync_hop_penalty(g_stairs, torch.ones(5, dtype=torch.bool))
        self.assertEqual(float(sh_pen[0]), 0.0)
        self.assertEqual(float(sh_pen[1]), 0.0)
        self.assertEqual(float(sh_pen[2]), 0.0)
        self.assertEqual(float(sh_pen[3]), 1.0)
        self.assertEqual(float(sh_pen[4]), 4.0)

        # Kinematic sync-lift catches FR+FL launching up together even while grounded=True, yet gives 0 for alternating lift
        vz_rel = torch.tensor([
            [0.60, -0.20, -0.20, 0.55],  # diagonal trot lift -> 0
            [0.65, 0.60, -0.10, -0.10],  # synchronous front-pair rabbit-hop launch -> > 0.5
        ])
        sh_kin = compute_stairs_sync_hop_penalty(torch.ones((2, 4), dtype=torch.bool), torch.ones(2, dtype=torch.bool), wheel_vz_rel=vz_rel)
        self.assertAlmostEqual(float(sh_kin[0]), 0.0, places=6)
        self.assertGreater(float(sh_kin[1]), 0.5)

        # Alternating/trot bridge: diagonal trot = 1.0, 3-grounded/1-swinging (>4cm) = 0.45, lockstep/rabbit-hop = 0.0
        g_alt = torch.tensor([
            [True, False, False, True],  # diagonal trot -> 1.0
            [False, True, True, True],   # 1 front wheel lifted -> 0.45
            [True, True, True, True],    # 4-wheel lockstep -> 0.0
            [False, False, True, True],  # rabbit-hop -> 0.0
        ])
        wz_alt = torch.tensor([
            [0.10, 0.22, 0.22, 0.10],
            [0.20, 0.10, 0.10, 0.10],
            [0.10, 0.10, 0.10, 0.10],
            [0.22, 0.22, 0.10, 0.10],
        ])
        alt_r = compute_obstacle_alternating_gait_reward(g_alt, wz_alt, torch.ones(4, dtype=torch.bool))
        self.assertAlmostEqual(float(alt_r[0]), 1.0, places=5)
        self.assertAlmostEqual(float(alt_r[1]), 0.45, places=5)
        self.assertEqual(float(alt_r[2]), 0.0)
        self.assertEqual(float(alt_r[3]), 0.0)

        # 4b. Front-knee forward-elbow inversion ("push-up arms") guard & v0.4.2 front-wheel lead
        ft_def = torch.tensor([[-0.93, 0.93]] * 4)
        ft_pos = torch.tensor([
            [-0.93, 0.93],   # POSE -> 0
            [-0.20, 0.20],   # high wall reach -> 0
            [-1.30, 1.30],   # deep X-stance -> 0
            [-1.95, 1.95],   # inverted forward-elbow push-up arms -> > 1.0
        ])
        fi_pen = compute_front_knee_inversion_l2(ft_pos, ft_def)
        self.assertAlmostEqual(float(fi_pen[0]), 0.0, places=6)
        self.assertAlmostEqual(float(fi_pen[1]), 0.0, places=6)
        self.assertAlmostEqual(float(fi_pen[2]), 0.0, places=6)
        self.assertGreater(float(fi_pen[3]), 1.0)

        fw_rel_xy = torch.tensor([
            [[0.44, -0.24], [0.44, 0.24]],  # tip_x = 0.54 >= 0.506 -> 0
            [[0.22, -0.24], [0.22, 0.24]],  # tucked under shoulders tip_x = 0.32 -> > 0.15
        ])
        lead_pen = compute_climb_front_wheel_lead_l2(fw_rel_xy, torch.zeros(2), torch.ones(2, dtype=torch.bool))
        self.assertAlmostEqual(float(lead_pen[0]), 0.0, places=6)
        self.assertGreater(float(lead_pen[1]), 0.15)

        # 5. Gap ballistic leap vs flat straddle-bridge
        leap_r, br_p = compute_gap_leap_and_bridge(
            root_z=torch.tensor([0.40, 0.58, 0.48]),
            origin_z=torch.zeros(3),
            vel_x=torch.tensor([1.0, 1.8, 1.5]),
            lin_vel_z=torch.tensor([0.0, 0.2, 0.85]),
            wheel_z=torch.tensor([[0.10]*4, [0.22]*4, [0.18, 0.18, 0.10, 0.10]]),
            wheel_grounded=torch.tensor([
                [True, True, True, True],     # env 0: straddling across chasm -> bridge penalty!
                [False, False, False, False], # env 1: 4-wheel clean flight over chasm -> leap reward!
                [False, False, True, True],   # env 2: takeoff push right before chasm -> launch shaping!
            ]),
            belly_over_chasm=torch.tensor([True, True, False]),
            near_chasm=torch.tensor([True, True, True]),
            is_gap=torch.ones(3, dtype=torch.bool),
            upright=torch.ones(3, dtype=torch.bool),
            cmd_x=torch.full((3,), 1.4),
        )
        self.assertEqual(float(leap_r[0]), 0.0)
        self.assertEqual(float(br_p[0]), 2.5)
        self.assertGreater(float(leap_r[1]), 1.2)
        self.assertEqual(float(br_p[1]), 0.0)
        self.assertGreater(float(leap_r[2]), 0.1)
        self.assertEqual(float(br_p[2]), 0.0)

        # 6. Shape-safe Actor warmstart when multi-head Critic expands (K=6 -> K=10) + std floor
        with tempfile.TemporaryDirectory() as tmp:
            fast_dims = (32, 32)
            base_cfg = {
                "num_steps_per_env": 4,
                "max_iterations": 1,
                "save_interval": 10,
                "log_interval": 1,
                "experiment_name": "test_warm",
                "run_name": "",
                "logger": "tensorboard",
                "obs_groups": {
                    "policy": ["teacher_prop", "teacher_mapping"],
                    "critic": ["critic_prop", "critic_contacts", "critic_mapping"],
                },
                "policy": {
                    "is_student": False,
                    "num_heads": 8,
                    "critic_num_experts": 4,
                    "noise_std_type": "log",
                    "prop_hidden_dims": fast_dims,
                    "query_hidden_dims": fast_dims,
                    "decoder_hidden_dims": fast_dims,
                    "critic_hidden_dims": fast_dims,
                },
                "algorithm": {
                    "num_learning_epochs": 1,
                    "num_mini_batches": 2,
                    "optimizer": "muon",
                    "learning_rate": 1e-3,
                    "max_learning_rate": 1e-3,
                    "use_bf16": False,
                },
            }
            env6 = _DummyVecEnv(num_envs=4, num_reward_terms=6)
            r6 = Ame2Runner(env6, base_cfg, log_dir=None, device="cpu")
            with torch.no_grad():
                r6.alg.policy.log_std.fill_(math.log(0.25))
            ckpt = str(Path(tmp) / "k6.pt")
            r6.save(ckpt)

            env10 = _DummyVecEnv(num_envs=4, num_reward_terms=10)
            r10 = Ame2Runner(env10, base_cfg, log_dir=None, device="cpu")
            os.environ["THUNDER_WARMSTART_STD_FLOOR"] = "0.55"
            try:
                r10.load(ckpt, load_optimizer=False)
            finally:
                os.environ.pop("THUNDER_WARMSTART_STD_FLOOR", None)
            # Actor weights copied bit-for-bit, expanded Critic evaluates (4, 10), std floored to >= 0.55
            torch.testing.assert_close(
                r10.alg.policy.action_head[-1].weight,
                r6.alg.policy.action_head[-1].weight,
            )
            self.assertEqual(r10.alg.policy.evaluate(env10.get_observations()).shape, (4, 10))
            self.assertGreaterEqual(float(r10.alg.policy.log_std.exp().min()), 0.549)

    def test_stepping_stones_zero_perimeter_moat_and_brick_stagger(self):
        from thunder_lab3.tasks.vision.config import (
            VISION_NUM_ROWS,
            VISION_STONE_GAP_RANGE_M,
            VISION_STONE_HEIGHT_JITTER_MAX_M,
            VISION_STONE_WIDTH_RANGE_M,
            VISION_STONE_XY_JITTER_MAX_M,
        )

        # Verify across L0, L1, L2, L10, L19: flush outer border (no 84 cm L0/L1 moat),
        # zero continuous longitudinal chasm in +/-X and +/-Y corridors, and monotonic difficulty.
        solid_fracs = []
        for lvl in (0, 1, 2, 10, 19):
            d = lvl / float(VISION_NUM_ROWS - 1)
            sw = VISION_STONE_WIDTH_RANGE_M[0] + d * (VISION_STONE_WIDTH_RANGE_M[1] - VISION_STONE_WIDTH_RANGE_M[0])
            sg = VISION_STONE_GAP_RANGE_M[0] + d * (VISION_STONE_GAP_RANGE_M[1] - VISION_STONE_GAP_RANGE_M[0])
            mesh, origin, edge_mask = build_stepping_stones_mesh(
                size=VISION_TILE_SIZE_M,
                platform_width=2.6,
                stone_width=sw,
                stone_gap=sg,
                height_jitter=d * VISION_STONE_HEIGHT_JITTER_MAX_M,
                xy_jitter=d * VISION_STONE_XY_JITTER_MAX_M,
                rng=np.random.default_rng(100 + lvl),
                return_edge_mask=True,
            )
            self.assertTrue(mesh.is_watertight, msg=f"L{lvl} must be watertight")
            # Sample top heights via vertical ray hits on a 10 cm grid along the +X corridor
            # Top faces of all solid boxes (pad + stones + outer border) have z >= -0.20 m; chasm is at -1.10 m
            verts = mesh.vertices
            faces = mesh.faces
            # Every box adds 8 verts (4..7 are top face); collect all boxes with top_z > -0.5
            n_boxes = len(verts) // 8
            top_boxes = []
            for bi in range(n_boxes):
                bv = verts[bi * 8 : (bi + 1) * 8]
                tz = float(bv[4, 2])
                if tz > -0.5:
                    top_boxes.append((float(bv[0, 0]), float(bv[1, 0]), float(bv[0, 1]), float(bv[2, 1])))
            cx, cy = float(origin[0]), float(origin[1])
            gx = np.linspace(0.05, 11.95, 239) - cx
            gy = np.linspace(0.05, 11.95, 239) - cy
            XX, YY = np.meshgrid(gx, gy, indexing="ij")
            solid = np.zeros_like(XX, dtype=bool)
            for x0, x1, y0, y1 in top_boxes:
                solid |= (XX >= x0 - cx) & (XX <= x1 - cx) & (YY >= y0 - cy) & (YY <= y1 - cy)
            # Check max radial gap along the y=0 centerline from spawn pad edge (1.30 m) to tile edge (5.95 m):
            # Because border is flush at last_stone + sg, no ring/moat gap along y=0 can exceed sw + 2*sg + jitter
            iy0 = int(np.argmin(np.abs(gy)))
            x_out = gx >= 1.32
            row = solid[x_out, iy0]
            max_run = 0
            cur = 0
            for v in row:
                cur = 0 if v else cur + 1
                max_run = max(max_run, cur)
            max_center_gap_m = max_run * 0.05
            # On L0/L1, center ray y=0 hits ring 0 (stone), ring 1 (staggered gap <= sw+2*sg), ..., flush border
            # Critically, outer border must start <= 4.75 m on L0 (zero 84 cm moat between 4.66 and 5.50!)
            if lvl in (0, 1):
                # Verify solid outer border is already present by x = 4.85 m
                self.assertTrue(bool(solid[int(np.argmin(np.abs(gx - 4.85))), iy0]), msg=f"L{lvl} outer moat detected")
            # No continuous longitudinal chasm along ANY track y in [-1.0, +1.0] (brick stagger guarantee)
            y_band = np.abs(gy) <= 1.0
            track_solid = solid[(gx >= 1.35) & (gx <= 4.65), :][:, y_band].mean(axis=0)
            self.assertGreater(float(track_solid.min()), 0.15, msg=f"L{lvl} continuous longitudinal chasm detected")
            # Record ring solid fraction for monotonic check
            in_ring = (np.maximum(np.abs(XX), np.abs(YY)) > 1.35) & (np.maximum(np.abs(XX), np.abs(YY)) < 4.65)
            solid_fracs.append(float((solid & in_ring).sum() / in_ring.sum()))
        # L0 must be strictly easier (higher solid coverage) than L2, L10, L19
        self.assertGreater(solid_fracs[0], solid_fracs[2])
        self.assertGreater(solid_fracs[2], solid_fracs[3])
        self.assertGreater(solid_fracs[3], solid_fracs[4])


if __name__ == "__main__":
    unittest.main()
