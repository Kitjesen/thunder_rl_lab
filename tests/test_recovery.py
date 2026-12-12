"""Offline unit tests for Thunder-Recovery-v0 math, safety bounds, symmetry, rewards & 500/50/16 export."""
from __future__ import annotations

import math
import pathlib
import sys
import unittest

import torch

_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (_ROOT / "source", _ROOT / "source" / "rsl_rl"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from thunder_lab3.assets.contract import POSE, packaged_urdf, validate_urdf
from thunder_lab3.tasks.recovery.config import (
    BRAINSTEM_UPRIGHT_NEG_GZ,
    RECOVERY_ACTION_PERM_16,
    RECOVERY_ACTOR_OBS_DIM,
    RECOVERY_BODY_CONTACT_PERM_13,
    RECOVERY_CRITIC_DIM,
    RECOVERY_FRAME_DIM,
    RECOVERY_FRAME_PERM_50,
    RECOVERY_FRAME_SIGN_50,
    RECOVERY_HEIGHT_SCAN_DIM,
    RECOVERY_HISTORY_LEN,
    RECOVERY_LEG_TARGET_BOUNDS,
    RECOVERY_PRONE_COLLAPSE_POSE,
    apply_gravity_tilt_bias_3d,
    auxiliary_curriculum_weight,
    dynamic_shaping_factor,
    hard_pose_probability,
    is_brainstem_upright,
    upright_gate,
)
from thunder_lab3.tasks.recovery.mdp.symmetry import build_critic_perm_and_sign


class TestRecoveryConfigAndSafety(unittest.TestCase):
    def test_leg_target_bounds_strictly_inside_brainstem_safety_gate_and_urdf(self):
        asset = validate_urdf(packaged_urdf())
        urdf_limits = asset["joint_position_limits"]
        self.assertEqual(len(RECOVERY_LEG_TARGET_BOUNDS), 12)
        for name, (lo, hi) in RECOVERY_LEG_TARGET_BOUNDS.items():
            u_lo, u_hi = urdf_limits[name]
            self.assertLess(lo, hi, name)
            self.assertGreaterEqual(lo, u_lo, f"{name} lo below URDF")
            self.assertLessEqual(hi, u_hi, f"{name} hi above URDF")
            # BrainStem SafetyGate hardstop: DEFAULT_MAX_LEG_JOINT_RAD = 3.14
            self.assertLess(abs(lo), 3.10, f"{name} lo too close to 3.14 SafetyGate")
            self.assertLess(abs(hi), 3.10, f"{name} hi too close to 3.14 SafetyGate")
            # Default POSE and collapsed prone pose must lie strictly inside safe target bounds
            self.assertTrue(lo < POSE[name] < hi, f"POSE[{name}] outside bounds")
            self.assertTrue(lo < RECOVERY_PRONE_COLLAPSE_POSE[name] < hi, f"PRONE[{name}] outside bounds")

    def test_symmetry_involution_for_action_frame_and_335d_critic(self):
        # 1. Action 16 involution
        act_p = torch.tensor(RECOVERY_ACTION_PERM_16, dtype=torch.long)
        x16 = torch.randn(8, 16)
        m16 = -x16.index_select(-1, act_p)
        mm16 = -m16.index_select(-1, act_p)
        torch.testing.assert_close(mm16, x16)

        # 2. Actor 50-D frame involution
        f_p = torch.tensor(RECOVERY_FRAME_PERM_50, dtype=torch.long)
        f_s = torch.tensor(RECOVERY_FRAME_SIGN_50, dtype=torch.float32)
        self.assertEqual(len(RECOVERY_FRAME_PERM_50), RECOVERY_FRAME_DIM)
        self.assertEqual(len(RECOVERY_FRAME_SIGN_50), RECOVERY_FRAME_DIM)
        x50 = torch.randn(8, RECOVERY_FRAME_DIM)
        m50 = x50.index_select(-1, f_p) * f_s
        mm50 = m50.index_select(-1, f_p) * f_s
        torch.testing.assert_close(mm50, x50)

        # 3. 13-body contact permutation involution
        b_p = torch.tensor(RECOVERY_BODY_CONTACT_PERM_13, dtype=torch.long)
        self.assertTrue(torch.equal(b_p[b_p], torch.arange(13)))

        # 4. 335-D critic involution with a realistic symmetric 17x11 height ray reflection
        xs = torch.linspace(-0.8, 0.8, 17)
        ys = torch.linspace(-0.5, 0.5, 11)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        starts = torch.stack((gx.reshape(-1), gy.reshape(-1), torch.zeros(RECOVERY_HEIGHT_SCAN_DIM)), dim=-1)
        ref = starts * torch.tensor([1.0, -1.0, 1.0])
        h_perm = torch.cdist(ref, starts).argmin(dim=1)
        c_p, c_s = build_critic_perm_and_sign(h_perm)
        self.assertEqual(len(c_p), RECOVERY_CRITIC_DIM)
        x335 = torch.randn(6, RECOVERY_CRITIC_DIM)
        m335 = x335.index_select(-1, c_p) * c_s
        mm335 = m335.index_select(-1, c_p) * c_s
        torch.testing.assert_close(mm335, x335)

    def test_schedules_and_gates_monotonic(self):
        # Upright gate: 0 on supine/side, smooth ramp, 1 upright
        grav = torch.tensor([
            [0.0, 0.0, 1.0],   # supine
            [0.0, 1.0, 0.0],   # side
            [0.0, 0.0, -0.80], # mid-upright
            [0.0, 0.0, -0.98], # upright
        ])
        g = upright_gate(grav)
        self.assertEqual(float(g[0]), 0.0)
        self.assertEqual(float(g[1]), 0.0)
        self.assertTrue(0.4 < float(g[2]) < 0.6)
        self.assertEqual(float(g[3]), 1.0)

        # L2R Dynamic shaping factor: starts at floor (0.20) -> 1.0 at t=2.5s
        ts = torch.tensor([0.0, 1.25, 2.5, 5.0])
        ds = dynamic_shaping_factor(ts)
        self.assertAlmostEqual(float(ds[0]), 0.20, places=5)
        self.assertTrue(0.20 < float(ds[1]) < 0.50)
        self.assertAlmostEqual(float(ds[2]), 1.00, places=5)
        self.assertAlmostEqual(float(ds[3]), 1.00, places=5)

        # L2R CW auxiliary curriculum weight & hard pose curriculum (v0.0.4 schedule)
        self.assertAlmostEqual(auxiliary_curriculum_weight(0), 0.05, places=5)
        self.assertAlmostEqual(auxiliary_curriculum_weight(150), 0.05, places=5)
        self.assertAlmostEqual(auxiliary_curriculum_weight(1600), 1.00, places=5)
        self.assertAlmostEqual(auxiliary_curriculum_weight(4000), 1.00, places=5)
        self.assertAlmostEqual(hard_pose_probability(0), 0.75, places=5)
        self.assertAlmostEqual(hard_pose_probability(600), 0.86, places=5)

    def test_orientation_reward_strictly_monotonic_from_supine_to_upright(self):
        # Guarantee ZERO supine potential well anywhere from 180 deg down to 0 deg (v0.0.4 weights 7.5 / 4.0 / -2.5)
        degs = torch.linspace(180.0, 0.0, 181)
        rads = degs * (math.pi / 180.0)
        grav = torch.stack((torch.zeros_like(rads), torch.sin(rads), -torch.cos(rads)), dim=-1)
        ug = upright_gate(grav)
        r_prog = 7.5 * (1.0 - torch.acos((-grav[:, 2]).clamp(-0.9999, 0.9999)) / math.pi)
        r_sharp = 4.0 * torch.exp(-((grav[:, 2] + 1.0).square()) / (2.0 * 0.35 * 0.35))
        r_flat = -2.5 * ug * (grav[:, 0].square() + grav[:, 1].square())
        r_tot = r_prog + r_sharp + r_flat
        diffs = r_tot[1:] - r_tot[:-1]
        self.assertTrue((diffs > 0.0).all(), f"Non-monotonic orientation reward! min diff={float(diffs.min()):.6f}")
        # Verify meaningful escape slope right off dead-center supine (180 -> 170 deg)
        self.assertGreater(float(r_tot[10] - r_tot[0]), 0.35)

    def test_brainstem_upright_acceptance_criteria(self):
        grav = torch.tensor([
            [0.0, 0.0, -0.99],  # PASS
            [0.0, 0.0, -0.88],  # FAIL tilt (< 0.92)
            [0.0, 0.0, -0.99],  # FAIL spinning too fast (> 0.80 rad/s)
            [0.0, 0.0, -0.99],  # FAIL collapsed belly (< 0.33 m)
            [0.0, 0.0, -0.99],  # FAIL rolled 2m away (> 1.35 m)
        ])
        omega = torch.tensor([
            [0.05, 0.05, 0.05],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.20],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])
        h = torch.tensor([0.45, 0.45, 0.45, 0.20, 0.45])
        wc = torch.tensor([4.0, 4.0, 4.0, 4.0, 4.0])
        xy = torch.tensor([0.20, 0.20, 0.20, 0.20, 2.00])
        ok = is_brainstem_upright(grav, omega, h, wc, xy)
        self.assertEqual(ok.tolist(), [True, False, False, False, False])

    def test_3d_gravity_bias_preserves_norm(self):
        g = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
        b = torch.tensor([0.04, -0.03, 0.02])
        rot = apply_gravity_tilt_bias_3d(g, b, -b, b * 0.5)
        torch.testing.assert_close(torch.linalg.vector_norm(rot, dim=-1), torch.ones(3), atol=1e-6, rtol=0.0)

    def test_thunder_history_policy_supports_500_50_16_without_exact_symmetry(self):
        from thunder_lab3.training.exporter import ThunderHistoryPolicy

        try:
            from tensordict import TensorDict
            from rsl_rl.moe_cts.modules.actor_critic import ActorCriticMoECTS

            obs = TensorDict(
                {
                    "policy": torch.zeros(1, RECOVERY_ACTOR_OBS_DIM),
                    "single_obs": torch.zeros(1, RECOVERY_FRAME_DIM),
                    "critic": torch.zeros(1, RECOVERY_CRITIC_DIM),
                },
                batch_size=[1],
            )
            pol = ActorCriticMoECTS(
                obs,
                {"policy": ["policy"], "critic": ["critic"]},
                16,
                actor_obs_normalization=False,
                critic_obs_normalization=False,
                actor_hidden_dims=[512, 256, 128],
                critic_hidden_dims=[512, 256, 128],
                teacher_encoder_hidden_dims=[512, 256],
                student_encoder_hidden_dims=[512, 256, 256],
                expert_num=8,
                latent_dim=32,
                norm_type="l2norm",
                activation="elu",
            ).eval()
        except ModuleNotFoundError:
            class _StubEnc(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.fc = torch.nn.Linear(RECOVERY_ACTOR_OBS_DIM, 32)

                def forward(self, x: torch.Tensor):
                    return self.fc(x), torch.zeros(1)

            class _StubPol:
                num_actor_obs = RECOVERY_ACTOR_OBS_DIM
                num_single_obs = RECOVERY_FRAME_DIM
                num_actions = 16
                state_dependent_std = False
                student_moe_encoder = _StubEnc()
                actor = torch.nn.Linear(32 + RECOVERY_FRAME_DIM, 16)
                actor_obs_normalizer = torch.nn.Identity()
                single_obs_normalizer = torch.nn.Identity()

            pol = _StubPol()

        mod = ThunderHistoryPolicy(pol, exact_symmetry=False).eval()
        self.assertFalse(mod.exact_symmetry)
        x = torch.randn(2, RECOVERY_ACTOR_OBS_DIM)
        y = mod(x)
        self.assertEqual(tuple(y.shape), (2, 16))
        self.assertTrue(torch.isfinite(y).all())
        scripted = torch.jit.script(mod)
        torch.testing.assert_close(scripted(x), y)

    def test_stage2_polish_torque_spike_power_and_unbounded_speed_penalties(self):
        from thunder_lab3.tasks.recovery.mdp.rewards import (
            _estimate_wheel_torque,
            leg_mech_power_l2,
            leg_peak_torque_excess,
            leg_torque_soft_excess,
            safe_flip_speed_cap,
            wheel_torque_l2,
            wheel_torque_soft_excess,
        )

        class _MockEnv:
            common_step_counter = 100
            _recovery_reward_step_cache = (
                100,
                {
                    "state": {
                        "cw": 1.0,
                        "tau_leg": torch.tensor([
                            [40.0] * 12,                     # safe low torque
                            [40.0] * 11 + [118.0],           # single-joint spike
                        ]),
                        "tau_whl": torch.tensor([
                            [2.0, -3.0, 4.0, 1.0],           # safe low wheel torque
                            [2.0, -3.0, 9.5, -14.0],         # wheel torque spikes
                        ]),
                        "dq_leg": torch.tensor([
                            [2.0] * 12,
                            [2.0] * 11 + [14.0],
                        ]),
                        "ang_vel": torch.tensor([
                            [1.0, 0.0, 0.0],
                            [9.0, 0.0, 0.0],
                        ]),
                    }
                },
            )

        env = _MockEnv()
        pk = leg_peak_torque_excess(env, threshold_nm=65.0, scale_nm=20.0)
        soft = leg_torque_soft_excess(env, threshold_nm=68.0, scale_nm=20.0)
        pwr = leg_mech_power_l2(env, scale_w=300.0)
        spd_unb = safe_flip_speed_cap(env, base_cap=3.0, leg_cap=5.5, leg_weight=0.50, unbounded=True)
        spd_bnd = safe_flip_speed_cap(env, base_cap=3.0, leg_cap=5.5, unbounded=False)
        w_l2 = wheel_torque_l2(env)
        w_soft = wheel_torque_soft_excess(env, threshold_nm=4.5, scale_nm=2.0)

        self.assertEqual(float(pk[0]), 0.0)
        self.assertGreater(float(pk[1]), 6.0)
        self.assertEqual(float(soft[0]), 0.0)
        self.assertGreater(float(soft[1]), 6.0)
        self.assertGreater(float(pwr[1]), float(pwr[0]) * 5.0)
        self.assertEqual(float(spd_unb[0]), 0.0)
        self.assertGreater(float(spd_unb[1]), float(spd_bnd[1]) * 3.0)
        self.assertEqual(float(w_soft[0]), 0.0)
        self.assertGreater(float(w_soft[1]), 20.0)
        self.assertGreater(float(w_l2[1]), float(w_l2[0]) * 5.0)

        # Verify exact implicit wheel torque estimator clamps at per-env effort_limit
        class _FakeAct:
            damping = torch.tensor([[1.2] * 4, [1.5] * 4])
            effort_limit = torch.tensor([[7.0] * 4, [8.0] * 4])

        class _FakeTerm:
            _delayed_actions = torch.tensor([[2.0, 0.0, -10.0, 1.0], [6.0, -6.0, 0.0, 0.0]])

        class _FakeAM:
            def get_term(self, name):
                assert name == "joint_vel"
                return _FakeTerm()

        class _FakeRobot:
            actuators = {"wheels": _FakeAct()}

        class _FakeWheelEnv:
            scene = {"robot": _FakeRobot()}
            action_manager = _FakeAM()

        dq_w = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0]])
        tau_w = _estimate_wheel_torque(_FakeWheelEnv(), dq_w)
        torch.testing.assert_close(
            tau_w,
            torch.tensor([[2.4, 0.0, -7.0, 1.2], [8.0, -8.0, 0.0, 0.0]]),
        )

    def test_recovery_checkpoint_signature_allowed_for_warmstart_and_resume(self):
        from thunder_lab3.training.checkpoint import fresh_signature, validate_signature

        sig = fresh_signature(critic_dim=RECOVERY_CRITIC_DIM, frame_dim=RECOVERY_FRAME_DIM)
        validate_signature(sig, RECOVERY_CRITIC_DIM, frame_dim=RECOVERY_FRAME_DIM)

    def test_robot_self_collision_margin_preserves_terrain_and_zeroes_robot(self):
        from thunder_lab3.tasks.thunder.mdp.friction_floor import apply_robot_self_collision_margin

        class _MockBuilder:
            shape_flags = [1, 1, 0, 1]
            shape_body = [-1, 0, 0, 3]
            shape_margin = [0.01, 0.01, 0.0, 0.01]
            shape_gap = [0.01, 0.01, 0.01, 0.01]

        b = _MockBuilder()
        rc, tc = apply_robot_self_collision_margin(b, robot_margin=0.0, robot_gap=0.005, collide_flag=1)
        self.assertEqual((rc, tc), (2, 1))
        self.assertEqual(b.shape_margin, [0.01, 0.0, 0.0, 0.0])
        self.assertEqual(b.shape_gap, [0.01, 0.005, 0.01, 0.005])

    def test_soft_impact_and_landing_penalties_have_clean_deadband_and_unclamped_slam_gradient(self):
        from thunder_lab3.tasks.recovery.mdp.rewards import limb_impact_excess, wheel_touchdown_impact

        class _MockImpactEnv:
            common_step_counter = 200
            episode_length_buf = torch.tensor([10, 60, 60])  # row 0: spawn drop (<25), row 1: gentle, row 2: hard slam
            _recovery_reward_indices = {
                "s_base": 0,
                "s_limbs": torch.tensor([1, 2, 3, 4], dtype=torch.long),
                "s_wheels": torch.tensor([5, 6, 7, 8], dtype=torch.long),
            }
            _recovery_reward_step_cache = (
                200,
                {
                    "state": {
                        "cw": 1.0,
                        "peak_forces_norm": torch.tensor([
                            [4000.0, 4000.0, 0.0, 0.0, 0.0, 2500.0, 0.0, 0.0, 0.0],  # spawn drop -> masked 0
                            [300.0,  400.0,  200.0, 0.0, 0.0, 500.0, 400.0, 0.0, 0.0],  # gentle -> inside deadband -> 0
                            [3500.0, 3900.0, 100.0, 0.0, 0.0, 2200.0, 300.0, 0.0, 0.0],  # violent slam -> strong penalty
                        ]),
                    }
                },
            )

        env = _MockImpactEnv()
        l_pen = limb_impact_excess(env, threshold_n=450.0, scale_n=450.0, max_excess_n=3500.0, active_after_step=25)
        w_pen = wheel_touchdown_impact(env, threshold_n=600.0, scale_n=500.0, max_excess_n=3000.0, active_after_step=25)
        self.assertEqual(float(l_pen[0]), 0.0)
        self.assertEqual(float(l_pen[1]), 0.0)
        self.assertGreater(float(l_pen[2]), 50.0)
        self.assertEqual(float(w_pen[0]), 0.0)
        self.assertEqual(float(w_pen[1]), 0.0)
        self.assertGreater(float(w_pen[2]), 10.0)

    def test_standing_joint_freeze_and_tight_stillness_only_engage_when_standing(self):
        from thunder_lab3.tasks.recovery.mdp.rewards import (
            fallen_time_penalty,
            standing_joint_freeze_l2,
            target_pose_gated,
            upright_stillness_hold,
        )

        class _FakeWheelTerm:
            processed_actions = torch.tensor([[3.0] * 4, [0.0] * 4, [0.25] * 4])

        class _FakeAM:
            action = torch.tensor([[1.0] * 16, [0.0] * 16, [0.3] * 16])
            prev_action = torch.tensor([[0.0] * 16, [0.0] * 16, [0.0] * 16])

            def get_term(self, name):
                assert name == "joint_vel"
                return _FakeWheelTerm()

        class _MockFreezeEnv:
            common_step_counter = 300
            step_dt = 0.02
            episode_length_buf = torch.tensor([50, 50, 50])
            action_manager = _FakeAM()
            _recovery_reward_step_cache = (
                300,
                {
                    "state": {
                        "cw": 1.0,
                        "ds": torch.tensor([1.0, 1.0, 1.0]),
                        "h_rel": torch.tensor([0.20, 0.45, 0.45]),      # row 0 fallen, row 1 still, row 2 creeping
                        "neg_gz": torch.tensor([0.10, 0.99, 0.99]),
                        "ugate": torch.tensor([0.0, 1.0, 1.0]),
                        "q_leg": torch.tensor([[0.0] * 12, [0.0] * 12, [0.05] * 12]),
                        "q_leg_def": torch.zeros(3, 12),
                        "ang_vel": torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.02, 0.0, 0.0]]),
                        "lin_vel": torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.01, 0.0, 0.0]]),
                        "dq_leg": torch.tensor([[4.0] * 12, [0.0] * 12, [0.03] * 12]),
                        "dq_whl": torch.tensor([[3.0] * 4, [0.0] * 4, [0.15] * 4]),
                    }
                },
            )

        env = _MockFreezeEnv()
        frz = standing_joint_freeze_l2(
            env, l1_leg_weight=1.2, l1_whl_weight=0.9, whl_cmd_weight=0.5
        )
        stl = upright_stillness_hold(
            env, w_var=0.08, v_var=0.08, dw_var=0.45, dq_leg_var=0.25, sharp_leg_l1=0.08, sharp_whl_l1=0.12
        )
        tpose = target_pose_gated(env, sigma_sq=0.08, sharp_l1_scale=0.08)
        fpen = fallen_time_penalty(env, active_after_s=0.30)
        self.assertEqual(float(frz[0]), 0.0)     # Zero freeze penalty during rollover
        self.assertEqual(float(frz[1]), 0.0)     # Zero freeze penalty when dead-still
        self.assertGreater(float(frz[2]), 0.25)  # Strong L1+cmd gradient even on tiny 0.03 rad/s leg / 0.15 rad/s wheel creep
        self.assertAlmostEqual(float(stl[1]), 1.0, places=5)
        self.assertLess(float(stl[2]), 0.65)     # Sharp L1 stillness drop on tiny standing creep
        self.assertAlmostEqual(float(tpose[1]), 1.0, places=5)
        self.assertLess(float(tpose[2]), 0.80)
        self.assertAlmostEqual(float(fpen[0]), 1.0, places=5)
        self.assertAlmostEqual(float(fpen[1]), 0.0, places=5)

    def test_hard_limit_pinch_clip_excess_and_scrape_shear_guards(self):
        from thunder_lab3.tasks.recovery.mdp.rewards import (
            action_clip_excess_l1,
            leg_pos_soft_limits,
            nonwheel_ground_scrape_shear,
            thigh_chassis_pinch_guard,
        )

        class _FakePosTerm:
            clip_excess_raw = torch.tensor([[0.0] * 12, [40.0, 0.0, 0.0] * 4])

        class _FakeVelTerm:
            clip_excess_raw = torch.tensor([[0.0] * 4, [2.0] * 4])

        class _FakeAM:
            def get_term(self, name):
                return _FakePosTerm() if name == "joint_pos" else _FakeVelTerm()

        class _MockForceEnv:
            common_step_counter = 400
            episode_length_buf = torch.tensor([60, 60])
            action_manager = _FakeAM()
            _recovery_reward_indices = {
                "s_thighs": torch.tensor([1, 2, 3, 4], dtype=torch.long),
                "s_scrape": torch.tensor([0, 1, 2, 3, 4], dtype=torch.long),
            }
            _recovery_reward_step_cache = (
                400,
                {
                    "state": {
                        "cw": 1.0,
                        # row 0: safe POSE inside all deadbands; row 1: hip jammed past 0.40 + calf at 0.02
                        "q_leg": torch.tensor([
                            [-0.12, -0.93, 1.96, 0.12, 0.93, -1.96, -0.12, 0.93, -1.96, 0.12, -0.93, 1.96],
                            [-0.41, -0.25, 0.02, 0.42, -0.25, -0.02, -0.40, 0.0, -1.5, -0.43, -0.25, 1.7],
                        ]),
                        "peak_forces_norm": torch.tensor([
                            [0.0, 0.0, 0.0, 0.0, 0.0],
                            [500.0, 900.0, 600.0, 0.0, 850.0],
                        ]),
                        "scrape_v_xy": torch.tensor([
                            [0.0, 0.0, 0.0, 0.0, 0.0],
                            [1.2, 1.0, 0.8, 0.0, 1.5],
                        ]),
                    }
                },
            )

        env = _MockForceEnv()
        clip_p = action_clip_excess_l1(env, max_excess=12.0)
        lim_p = leg_pos_soft_limits(
            env, normalized=True, hip_soft=0.31, hip_margin=0.06, thigh_soft=2.82, thigh_margin=0.13,
            calf_lo_soft=0.15, calf_hi_soft=2.85, calf_margin=0.15,
        )
        pinch_p = thigh_chassis_pinch_guard(env, hip_threshold_rad=0.34, hip_margin_rad=0.06)
        scrape_p = nonwheel_ground_scrape_shear(env, force_threshold_n=40.0, active_after_step=25)
        self.assertEqual(float(clip_p[0]), 0.0)
        self.assertAlmostEqual(float(clip_p[1]), 5.0, places=4)  # (4*12/12) + 0.5*2.0
        self.assertEqual(float(lim_p[0]), 0.0)
        self.assertGreater(float(lim_p[1]), 8.0)   # strong normalized barrier when hips/calves jam hard stops
        self.assertEqual(float(pinch_p[0]), 0.0)
        self.assertGreater(float(pinch_p[1]), 5.0)  # strong guard on loaded thigh with |hip| > 0.34
        self.assertEqual(float(scrape_p[0]), 0.0)
        self.assertGreater(float(scrape_p[1]), 4.0)  # strong guard on loaded horizontal scraping

    def test_v003_log1p_clip_redline_wall_and_conditional_symmetry_mask(self):
        from thunder_lab3.tasks.recovery.mdp.rewards import action_clip_excess_l1, impact_spike_redline
        from thunder_lab3.tasks.recovery.mdp.symmetry import compute_conditional_mirror_mask

        class _FakePosTerm:
            clip_excess_raw = torch.tensor([[0.0] * 12, [15.0, 0.0, 0.0] * 4, [50.0, 0.0, 0.0] * 4])

        class _FakeVelTerm:
            clip_excess_raw = torch.zeros(3, 4)

        class _FakeAM:
            def get_term(self, name):
                return _FakePosTerm() if name == "joint_pos" else _FakeVelTerm()

        class _MockV003Env:
            common_step_counter = 500
            episode_length_buf = torch.tensor([60, 60, 60])
            action_manager = _FakeAM()
            _recovery_reward_indices = {
                "s_base": 0,
                "s_limbs": torch.tensor([1, 2, 3, 4], dtype=torch.long),
            }
            _recovery_reward_step_cache = (
                500,
                {
                    "state": {
                        "cw": 1.0,
                        "q_leg": torch.zeros(3, 12),
                        # row 0: gentle push-off inside redline deadband; row 1: 1800N moderate; row 2: 4500N violent slam
                        "peak_forces_norm": torch.tensor([
                            [900.0, 1200.0, 400.0, 0.0, 0.0],
                            [1400.0, 1800.0, 200.0, 0.0, 0.0],
                            [2800.0, 4500.0, 100.0, 0.0, 0.0],
                        ]),
                    }
                },
            )

        env = _MockV003Env()
        log_p = action_clip_excess_l1(env, use_log1p=True)
        self.assertEqual(float(log_p[0]), 0.0)
        # Strictly increasing past 12.0 (no gradient vanishing at |raw|=50!)
        self.assertGreater(float(log_p[2]), float(log_p[1]))
        self.assertLess(float(log_p[2]), 2.0)  # Bounded & safe for critic value loss

        red = impact_spike_redline(env, base_threshold_n=1200.0, limb_threshold_n=1500.0, scale_n=400.0)
        self.assertEqual(float(red[0]), 0.0)
        self.assertGreater(float(red[1]), 0.5)
        self.assertAlmostEqual(float(red[2]), 25.0, places=4)

        # Conditional mirror mask: legacy narrow-deadband mode + v0.0.7 full-supine (g_z > 0.35) mode
        critic = torch.zeros(4, 335)
        critic[0, 6:9] = torch.tensor([0.0, 0.02, 0.99])   # dead-center supine (180 deg) -> False
        critic[1, 6:9] = torch.tensor([0.0, 0.98, 0.10])   # side fall (~96 deg) -> True (mirrored!)
        critic[2, 6:9] = torch.tensor([0.0, -0.28, 0.96])  # +-164 deg back-shell ridge -> False in v0.0.7!
        critic[3, 6:9] = torch.tensor([0.0, 0.01, -0.99])  # upright standing -> True (mirrored!)
        mask_legacy = compute_conditional_mirror_mask({"critic": critic}, supine_gz_threshold=0.50, supine_gy_deadband=0.12)
        self.assertEqual(mask_legacy.tolist(), [False, True, True, True])
        mask_v007 = compute_conditional_mirror_mask({"critic": critic})
        self.assertEqual(mask_v007.tolist(), [False, True, False, True])

    def test_v004_antiflail_antiroback_pose_gate_and_standing_symmetry(self):
        from thunder_lab3.tasks.recovery.mdp.rewards import (
            action_clip_excess_l1,
            base_height_gated,
            fallen_leg_flail_penalty,
            standing_joint_freeze_l2,
            standing_lr_symmetry_penalty,
            standing_pose_error_penalty,
            upright_rate_progress,
            upright_stillness_hold,
        )
        from thunder_lab3.tasks.recovery.config import RECOVERY_TARGET_HEIGHT

        pose_vec = torch.tensor([
            -0.12, -0.93, 1.96,   # FR
             0.12,  0.93, -1.96,  # FL
             0.12,  0.93, -1.96,  # RR
            -0.12, -0.93, 1.96,   # RL
        ])
        crooked = pose_vec.clone()
        crooked[0] = 0.01       # fr_hip splayed +7 deg
        crooked[2] = 2.38       # fr_calf over-bent +24 deg

        class _FakePosTerm:
            clip_excess_raw = torch.tensor([[10.0] + [0.0] * 11, [10.0] + [0.0] * 11, [0.0] * 12])

        class _FakeVelTerm:
            clip_excess_raw = torch.zeros(3, 4)

        class _FakeAM:
            # row 0: fallen thrashing; row 1: upright crooked & high raw; row 2: upright exact POSE & clean raw
            action = torch.tensor([[4.0] * 16, [44.0] + [0.0] * 15, [0.5] * 16])
            prev_action = torch.tensor([[-4.0] * 16, [44.0] + [0.0] * 15, [0.5] * 16])

            def get_term(self, name):
                return _FakePosTerm() if name == "joint_pos" else _FakeVelTerm()

        class _MockV004Env:
            common_step_counter = 600
            step_dt = 0.02
            episode_length_buf = torch.tensor([30, 120, 120])
            action_manager = _FakeAM()
            _recovery_reward_step_cache = (
                600,
                {
                    "state": {
                        "cw": 1.0,
                        "ds": torch.tensor([0.3, 1.0, 1.0]),
                        "ugate": torch.tensor([0.0, 1.0, 1.0]),
                        "neg_gz": torch.tensor([-0.9, 0.99, 0.99]),
                        "h_rel": torch.tensor([0.21, RECOVERY_TARGET_HEIGHT + 0.05, RECOVERY_TARGET_HEIGHT]),
                        "theta_delta": torch.tensor([+0.04, -0.04, 0.0]),  # row 0 bouncing back, row 1 rolling forward
                        "q_leg": torch.stack([crooked, crooked, pose_vec]),
                        "q_leg_def": pose_vec.unsqueeze(0).expand(3, -1),
                        "dq_leg": torch.tensor([[6.0] * 12, [0.2] * 12, [0.2] * 12]),
                        "dq_whl": torch.tensor([[2.0] * 4, [0.0] * 4, [0.0] * 4]),
                        "ddq_all": torch.tensor([[50.0] * 16, [0.0] * 16, [0.0] * 16]),
                        "ang_vel": torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                        "lin_vel": torch.tensor([[0.2, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                    }
                },
            )

        env = _MockV004Env()
        # 1. Asymmetric anti-rollback: bouncing back (+0.04) hurts 2x harder than rolling forward (-0.04)
        prog = upright_rate_progress(env, rollback_penalty_scale=2.0, active_after_step=10, max_rate=4.0)
        self.assertAlmostEqual(float(prog[1]), 2.0, places=4)
        self.assertAlmostEqual(float(prog[0]), -4.0, places=4)

        # 2. Anti-flail only penalizes fallen thrashing, zero once upright
        flail = fallen_leg_flail_penalty(env, active_after_step=10)
        self.assertGreater(float(flail[0]), 4.0)
        self.assertEqual(float(flail[1]), 0.0)
        self.assertEqual(float(flail[2]), 0.0)

        # 3. Standing pose error & L/R symmetry: zero when fallen or exact POSE, strong on crooked stance
        perr = standing_pose_error_penalty(env)
        symp = standing_lr_symmetry_penalty(env)
        self.assertEqual(float(perr[0]), 0.0)
        self.assertGreater(float(perr[1]), 0.50)
        self.assertAlmostEqual(float(perr[2]), 0.0, places=5)
        self.assertEqual(float(symp[0]), 0.0)
        self.assertGreater(float(symp[1]), 0.2)
        self.assertAlmostEqual(float(symp[2]), 0.0, places=5)

        # 4. Pose-first-then-freeze: crooked standing loses >80% stillness reward & unlocks freeze so legs can adjust
        stl = upright_stillness_hold(env, dq_leg_var=0.25, sharp_leg_l1=0.08, use_pose_gate=True)
        frz = standing_joint_freeze_l2(env, l1_leg_weight=1.2, use_pose_gate=True)
        self.assertLess(float(stl[1]), float(stl[2]) * 0.25)
        self.assertLess(float(frz[1]), float(frz[2]) * 0.25)

        # 5. Upright-boosted clip excess kills raw=44 standing cheat (exact 3x boost on identical clip excess + raw_soft_cap)
        clip_no_cap = action_clip_excess_l1(env, use_log1p=True, upright_boost=3.0, raw_soft_cap=None)
        self.assertAlmostEqual(float(clip_no_cap[1]), float(clip_no_cap[0]) * 3.0, places=5)
        self.assertEqual(float(clip_no_cap[2]), 0.0)
        clip = action_clip_excess_l1(env, use_log1p=True, upright_boost=3.0, raw_soft_cap=3.0)
        self.assertGreater(float(clip[1]), float(clip_no_cap[1]))
        self.assertEqual(float(clip[2]), 0.0)

        # 6. Symmetric base_height_gated peaks uniquely at exact POSE_CONTACT_HEIGHT
        bh = base_height_gated(env, sigma=0.10, symmetric=True)
        self.assertAlmostEqual(float(bh[2]), 1.0, places=5)
        self.assertLess(float(bh[1]), 0.80)

    def test_v005_airborne_leg_flail_fallen_stall_and_smooth_gate(self):
        from thunder_lab3.tasks.recovery.mdp.rewards import (
            airborne_leg_flail_penalty,
            fallen_stall_penalty,
            leg_joint_vel_l2,
        )

        class _FakeAM:
            action = torch.tensor([[0.0] * 16, [0.0] * 16, [2.0] * 16, [2.0] * 16])
            prev_action = torch.tensor([[0.0] * 16, [0.0] * 16, [-2.0] * 16, [2.0] * 16])

        class _MockV005Env:
            common_step_counter = 700
            step_dt = 0.02
            # row 0: grounded fast push (fallen), row 1: airborne calm glide (fallen),
            # row 2: airborne frantic whipping + stalled torso at 158 deg (fallen), row 3: upright dead-still
            episode_length_buf = torch.tensor([50, 50, 50, 150])
            action_manager = _FakeAM()
            _recovery_reward_indices = {
                "s_wheels": torch.tensor([0, 1, 2, 3], dtype=torch.long),
                "s_tc": torch.tensor([4, 5, 6, 7, 8, 9, 10, 11], dtype=torch.long),
            }
            _recovery_reward_step_cache = (
                700,
                {
                    "state": {
                        "cw": 1.0,
                        "ds": torch.tensor([0.3, 0.3, 0.3, 1.0]),
                        "ugate": torch.tensor([0.0, 0.0, 0.0, 1.0]),
                        "motion_gate": torch.tensor([0.1, 0.1, 0.1, 1.0]),
                        "neg_gz": torch.tensor([-0.8, -0.8, -0.93, 0.99]),
                        "ang_vel": torch.tensor([
                            [1.5, 0.0, 0.0],   # steady roll -> 0 stall
                            [1.2, 0.0, 0.0],   # steady roll -> 0 stall
                            [0.01, 0.0, 0.0],  # stalled at 158 deg -> ~1.0 stall!
                            [0.0, 0.0, 0.0],   # upright dead-still -> 0 stall!
                        ]),
                        "dq_leg": torch.tensor([
                            [5.5] * 12,  # grounded support push
                            [2.0] * 12,  # airborne calm glide (<= 2.6)
                            [8.0] * 12,  # airborne frantic whipping
                            [0.0] * 12,
                        ]),
                        "peak_forces_norm": torch.tensor([
                            [120.0] * 4 + [0.0] * 8,  # all 4 legs grounded
                            [0.0] * 12,               # all 4 legs airborne
                            [0.0] * 12,               # all 4 legs airborne
                            [120.0] * 4 + [0.0] * 8,
                        ]),
                    }
                },
            )

        env = _MockV005Env()
        air = airborne_leg_flail_penalty(env, dq_threshold=2.6, contact_threshold_n=15.0, active_after_step=8)
        self.assertEqual(float(air[0]), 0.0)   # Grounded legs free to push
        self.assertEqual(float(air[1]), 0.0)   # Calm airborne glide <= 2.6 rad/s free
        self.assertGreater(float(air[2]), 5.0) # Frantic airborne 8 rad/s whipping heavily penalized
        self.assertEqual(float(air[3]), 0.0)   # Zero once upright

        stl = fallen_stall_penalty(env, min_omega=0.50, max_neg_gz=0.35, active_after_s=0.35)
        self.assertEqual(float(stl[0]), 0.0)
        self.assertEqual(float(stl[1]), 0.0)
        self.assertGreater(float(stl[2]), 0.95)
        self.assertEqual(float(stl[3]), 0.0)

        v_old = leg_joint_vel_l2(env, fallen_floor=0.10)
        v_new = leg_joint_vel_l2(env, fallen_floor=0.40)
        self.assertAlmostEqual(float(v_new[0]), float(v_old[0]) * 4.0, places=4)

    def test_v006_fallen_reversal_and_zero_deadband_airborne_l1(self):
        from thunder_lab3.tasks.recovery.mdp.rewards import (
            airborne_leg_flail_penalty,
            fallen_reversal_penalty,
        )

        class _FakeAM:
            action = torch.zeros(4, 16)
            prev_action = torch.zeros(4, 16)

        class _MockV006Env:
            common_step_counter = 800
            step_dt = 0.02
            # row 0: monotonic smooth roll (fallen), row 1: slow 2.0 rad/s air-wave + tiny noise (fallen),
            # row 2: leg + torso roll reversal (fallen), row 3: upright
            episode_length_buf = torch.tensor([50, 50, 50, 150])
            action_manager = _FakeAM()
            _recovery_reward_indices = {
                "s_wheels": torch.tensor([0, 1, 2, 3], dtype=torch.long),
                "s_tc": torch.tensor([4, 5, 6, 7, 8, 9, 10, 11], dtype=torch.long),
            }
            _recovery_reward_step_cache = (
                800,
                {
                    "state": {
                        "cw": 1.0,
                        "ugate": torch.tensor([0.0, 0.0, 0.0, 1.0]),
                        "neg_gz": torch.tensor([-0.6, -0.8, -0.7, 0.99]),
                        "dq_leg": torch.tensor([
                            [+2.5] * 12,   # monotonic forward sweep
                            [+2.0] * 12,   # slow aimless mid-air wave (below 2.4 quad threshold)
                            [-3.0] * 12,   # reversed from +3.0 -> -3.0!
                            [-3.0] * 12,   # upright -> masked 0
                        ]),
                        "prev_dq_leg": torch.tensor([
                            [+2.0] * 12,
                            [+2.0] * 12,
                            [+3.0] * 12,
                            [+3.0] * 12,
                        ]),
                        "ang_vel": torch.tensor([
                            [+1.8, 0.0, 0.0],
                            [+0.1, 0.0, 0.0],
                            [-1.8, 0.0, 0.0],
                            [-1.8, 0.0, 0.0],
                        ]),
                        "prev_ang_vel": torch.tensor([
                            [+1.5, 0.0, 0.0],
                            [-0.1, 0.0, 0.0],  # tiny noise < 0.30 deadband -> 0
                            [+1.8, 0.0, 0.0],  # roll reversed +1.8 -> -1.8!
                            [+1.8, 0.0, 0.0],
                        ]),
                        "peak_forces_norm": torch.tensor([
                            [120.0] * 4 + [0.0] * 8,  # grounded
                            [0.0] * 12,               # airborne
                            [0.0] * 12,               # airborne
                            [120.0] * 4 + [0.0] * 8,
                        ]),
                    }
                },
            )

        env = _MockV006Env()
        rev = fallen_reversal_penalty(env, active_after_step=10, joint_deadband=0.25, roll_deadband=0.30, roll_weight=1.5)
        self.assertEqual(float(rev[0]), 0.0)   # Smooth monotonic roll -> zero reversal penalty
        self.assertEqual(float(rev[1]), 0.0)   # Tiny noise < deadband -> zero reversal penalty
        self.assertGreater(float(rev[2]), 3.0) # Joint + torso roll reversal heavily penalized
        self.assertEqual(float(rev[3]), 0.0)   # Upright -> zero

        # Zero-deadband airborne L1 catches slow 2.0 rad/s aimless waving (row 1 > 0) while grounded row 0 stays 0!
        air_l1 = airborne_leg_flail_penalty(env, dq_threshold=2.4, contact_threshold_n=15.0, active_after_step=8, l1_weight=1.2)
        self.assertEqual(float(air_l1[0]), 0.0)
        self.assertGreater(float(air_l1[1]), 1.5)
        self.assertEqual(float(air_l1[3]), 0.0)

    def test_v007_student_unmirror_delay_qinit_and_yawproof_stall(self):
        from thunder_lab3.tasks.handstand.mdp.actions import ActionDelayBuffer
        from thunder_lab3.tasks.recovery.mdp.rewards import fallen_stall_penalty
        from thunder_lab3.tasks.recovery.mdp.symmetry import ThunderRecoverySymmetry

        # 1. ActionDelayBuffer step-0 init_value holds real q_init across delay slots (no step-0 teleport kick!)
        buf = ActionDelayBuffer(num_envs=2, action_dim=4, min_delay=2, max_delay=2, device="cpu")
        q_init = torch.tensor([[1.0, -1.0, 2.0, -2.0], [0.5, 0.5, -0.5, -0.5]])
        step0_rl = torch.tensor([[1.15, -0.85, 1.85, -1.85], [0.65, 0.35, -0.35, -0.65]])
        out0, _ = buf.push_and_select(step0_rl, init_value=q_init)
        torch.testing.assert_close(out0, q_init)
        step1_rl = step0_rl + 0.15
        out1, _ = buf.push_and_select(step1_rl)
        torch.testing.assert_close(out1, q_init)
        step2_rl = step1_rl + 0.15
        out2, _ = buf.push_and_select(step2_rl)
        torch.testing.assert_close(out2, step0_rl)

        # 2. fallen_stall_penalty ignores yaw spin (omega_z=2.0) and only rewards true roll/pitch (omega_xy)
        class _MockYawEnv:
            common_step_counter = 900
            step_dt = 0.02
            episode_length_buf = torch.tensor([50, 50])
            _recovery_reward_step_cache = (
                900,
                {
                    "state": {
                        "neg_gz": torch.tensor([-0.96, -0.96]),
                        "ang_vel": torch.tensor([
                            [0.0, 0.0, 2.5],  # spinning in place on back -> STILL a full stall!
                            [1.2, 0.0, 0.0],  # true roll -> 0 stall
                        ]),
                    }
                },
            )

        stl = fallen_stall_penalty(_MockYawEnv(), min_omega=0.70, max_neg_gz=0.35, active_after_s=0.25)
        self.assertAlmostEqual(float(stl[0]), 1.0, places=5)
        self.assertAlmostEqual(float(stl[1]), 0.0, places=5)

        # 3. ThunderRecoverySymmetry.augment_student_pair masks supine (g_z > 0.35) identically to PPO
        class _StubMapper:
            def reverse_policy_history(self, x):
                return -x

            def reverse_critic(self, x):
                return -x

        sym = object.__new__(ThunderRecoverySymmetry)
        sym.mapper = _StubMapper()
        sym.supine_gz_threshold = 0.35
        sym.supine_gy_deadband = None
        critic = torch.ones(2, 335)
        critic[0, 6:9] = torch.tensor([0.0, -0.28, 0.96])  # +-164 deg supine -> NOT mirrored
        critic[1, 6:9] = torch.tensor([0.0, 0.98, 0.10])   # side fall -> mirrored
        actor = torch.ones(2, 500) * 3.0
        aug_a, aug_c = sym.augment_student_pair({"critic": critic}, actor, critic)
        torch.testing.assert_close(aug_a[2], actor[0])   # row 0 un-mirrored!
        torch.testing.assert_close(aug_a[3], -actor[1])  # row 1 mirrored!
        torch.testing.assert_close(aug_c[2], critic[0])
        torch.testing.assert_close(aug_c[3], -critic[1])

    def test_v008_calf_scissor_guard_and_torque_jam_breaker(self):
        from thunder_lab3.tasks.recovery.mdp.rewards import leg_torque_jam_penalty, wheel_self_collision_guard

        # 1. Full ipsilateral wheel+shin clearance: standing=0, crossed shins (wheels apart!) heavily penalized
        bpos = torch.zeros(2, 8, 3)  # [0..3]=wheels FR,FL,RR,RL ; [4..7]=calves FR,FL,RR,RL
        # Row 0: normal standing POSE (front x=+0.36, rear x=-0.36, wheel z=0.10, knee z=0.35)
        bpos[0, 0] = torch.tensor([0.36, -0.25, 0.10])
        bpos[0, 1] = torch.tensor([0.36, 0.25, 0.10])
        bpos[0, 2] = torch.tensor([-0.36, -0.25, 0.10])
        bpos[0, 3] = torch.tensor([-0.36, 0.25, 0.10])
        bpos[0, 4] = torch.tensor([0.25, -0.25, 0.35])
        bpos[0, 5] = torch.tensor([0.25, 0.25, 0.35])
        bpos[0, 6] = torch.tensor([-0.25, -0.25, 0.35])
        bpos[0, 7] = torch.tensor([-0.25, 0.25, 0.35])
        # Row 1: X-scissor crossed right shins (wheels 0.32 m apart so wheel-wheel gap=0.12 > 0.08 -> 0,
        # yet FR shin & RR shin literally intersect at x=0, y=-0.25, z=0.22!)
        bpos[1] = bpos[0].clone()
        bpos[1, 4] = torch.tensor([0.10, -0.25, 0.12])   # FR knee
        bpos[1, 0] = torch.tensor([-0.16, -0.25, 0.32])  # FR wheel swung back
        bpos[1, 6] = torch.tensor([-0.10, -0.25, 0.12])  # RR knee
        bpos[1, 2] = torch.tensor([0.16, -0.25, 0.32])   # RR wheel swung forward (d_ww=0.32m!)

        class _WrapTensor:
            def __init__(self, t):
                self.torch = t

        class _FakeRobot:
            class _Data:
                body_pos_w = _WrapTensor(bpos)
            data = _Data()

        class _MockScissorEnv:
            scene = {"robot": _FakeRobot()}
            _recovery_reward_indices = {
                "r_wheels": torch.tensor([0, 1, 2, 3], dtype=torch.long),
                "r_calves": torch.tensor([4, 5, 6, 7], dtype=torch.long),
            }

        sc = wheel_self_collision_guard(_MockScissorEnv(), min_gap_m=0.08, min_calf_gap_m=0.17, min_wheel_calf_gap_m=0.20)
        self.assertEqual(float(sc[0]), 0.0)
        self.assertGreaterEqual(float(sc[1]), 6.0)  # Exact d_cc=0.0 catches X-crossed calves even when wheel-wheel gap > 0.08!

        # 2. leg_torque_jam_penalty: 0 when upright or actively moving; strong when fallen + stalled + 80 Nm zero-vel jam
        class _MockJamEnv:
            common_step_counter = 1000
            step_dt = 0.02
            episode_length_buf = torch.tensor([60, 60, 60])
            _recovery_reward_step_cache = (
                1000,
                {
                    "state": {
                        "neg_gz": torch.tensor([0.99, -0.92, -0.92]),  # row 0 upright, row 1 rolling, row 2 jammed
                        "ang_vel": torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.01, 0.0, 0.0]]),
                        "tau_leg": torch.tensor([
                            [80.0] + [0.0] * 11,
                            [80.0] + [0.0] * 11,
                            [-80.0, -50.0] + [0.0] * 10,
                        ]),
                        "dq_leg": torch.tensor([
                            [0.0] * 12,
                            [0.0] * 12,
                            [0.01, 0.02] + [0.0] * 10,
                        ]),
                    }
                },
            )

        jam = leg_torque_jam_penalty(_MockJamEnv())
        self.assertEqual(float(jam[0]), 0.0)    # Upright -> zero
        self.assertEqual(float(jam[1]), 0.0)    # Actively rolling -> zero
        self.assertGreater(float(jam[2]), 1.8)  # Fallen + stalled + 80 Nm zero-vel -> strong unjam signal

    def test_v009_scissor_poses_valid_symmetric_and_rate_limit_aligned(self):
        from thunder_lab3.tasks.recovery.config import (
            RECOVERY_LEG_TARGET_RATE_LIMIT,
            RECOVERY_SCISSOR_LEFT_POSE,
            RECOVERY_SCISSOR_RIGHT_POSE,
        )
        from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS

        self.assertTrue(6.0 <= RECOVERY_LEG_TARGET_RATE_LIMIT <= 9.0)
        for name, (lo, hi) in RECOVERY_LEG_TARGET_BOUNDS.items():
            self.assertTrue(lo + 0.05 < RECOVERY_SCISSOR_RIGHT_POSE[name] < hi - 0.05, f"RIGHT[{name}]")
            self.assertTrue(lo + 0.05 < RECOVERY_SCISSOR_LEFT_POSE[name] < hi - 0.05, f"LEFT[{name}]")
        # Exact sagittal mirror: mirror(RIGHT) == LEFT under RECOVERY_ACTION_PERM_16 with negation
        vec_r = torch.tensor([RECOVERY_SCISSOR_RIGHT_POSE[n] for n in JOINTS], dtype=torch.float32)
        vec_l = torch.tensor([RECOVERY_SCISSOR_LEFT_POSE[n] for n in JOINTS], dtype=torch.float32)
        perm = torch.tensor(RECOVERY_ACTION_PERM_16, dtype=torch.long)
        torch.testing.assert_close(-vec_r.index_select(0, perm), vec_l)

    def test_v010_peak_vel_redline_and_pd_anti_snap(self):
        from thunder_lab3.tasks.recovery.mdp.rewards import leg_pd_tracking_excess, leg_peak_vel_redline

        class _FakePosTerm:
            _delayed_actions = torch.tensor([
                [0.40] * 12,                     # err = 0.40 <= 0.55 -> 0
                [1.15] + [0.0] * 11,             # single joint wound up by 1.15 rad -> strong penalty
            ])

        class _FakeAM:
            def get_term(self, name):
                assert name == "joint_pos"
                return _FakePosTerm()

        class _MockV010Env:
            common_step_counter = 1100
            action_manager = _FakeAM()
            _recovery_reward_step_cache = (
                1100,
                {
                    "state": {
                        "cw": 1.0,
                        "q_leg": torch.zeros(2, 12),
                        "dq_leg": torch.tensor([
                            [5.5] * 12,                  # all joints <= 5.8 -> exact 0
                            [11.8] + [1.0] * 11,         # single joint spikes to 11.8 rad/s -> massive penalty
                        ]),
                    }
                },
            )

        env = _MockV010Env()
        vel_p = leg_peak_vel_redline(env, threshold_rad_s=5.8, scale_rad_s=1.5)
        pd_p = leg_pd_tracking_excess(env, max_err_rad=0.55, scale_rad=0.30)
        self.assertEqual(float(vel_p[0]), 0.0)
        self.assertGreater(float(vel_p[1]), 20.0)  # (6/1.5)^2 * 1.35 = 21.6
        self.assertEqual(float(pd_p[0]), 0.0)
        self.assertAlmostEqual(float(pd_p[1]), 4.0, places=4)  # ((1.15-0.55)/0.30)^2 = 4.0

    def test_v011_terrain_adaptive_flat_gate_and_bidirectional_wedged_supine(self):
        from thunder_lab3.tasks.recovery.mdp.rewards import (
            body_xy_anchor,
            standing_lr_symmetry_penalty,
            standing_pose_error_penalty,
            upright_rate_progress,
            upright_stillness_hold,
        )
        from thunder_lab3.tasks.recovery.mdp.symmetry import compute_conditional_mirror_mask

        pose_vec = torch.tensor([
            -0.12, -0.93, 1.96, 0.12, 0.93, -1.96, 0.12, 0.93, -1.96, -0.12, -0.93, 1.96,
        ])
        slope_adapted = pose_vec.clone()
        slope_adapted[1] += 0.45   # uphill front leg tucked to level torso on 20-deg slope
        slope_adapted[4] -= 0.45

        class _MockTerrainEnv:
            common_step_counter = 1200
            step_dt = 0.02
            episode_length_buf = torch.tensor([80, 80])
            _recovery_reward_step_cache = (
                1200,
                {
                    "state": {
                        "cw": 1.0,
                        "ds": torch.tensor([1.0, 1.0]),
                        "ugate": torch.tensor([1.0, 1.0]),
                        "flat_gate": torch.tensor([1.0, 0.0]),  # row 0 flat floor, row 1 steep slope/stairs
                        "h_rel": torch.tensor([0.46, 0.46]),
                        "theta_delta": torch.tensor([+0.04, +0.04]),  # rollback step (+2.0 rad/s)
                        "xy_disp": torch.tensor([1.35, 1.35]),
                        "q_leg": torch.stack([slope_adapted, slope_adapted]),
                        "q_leg_def": pose_vec.unsqueeze(0).expand(2, -1),
                        "ang_vel": torch.zeros(2, 3),
                        "lin_vel": torch.zeros(2, 3),
                        "dq_leg": torch.zeros(2, 12),
                        "dq_whl": torch.zeros(2, 4),
                    }
                },
            )

        env = _MockTerrainEnv()
        # 1. Flat floor penalizes asymmetric legs; steep slope/stairs (flat_gate=0) releases legs to adapt!
        perr = standing_pose_error_penalty(env)
        symp = standing_lr_symmetry_penalty(env)
        self.assertGreater(float(perr[0]), 0.5)
        self.assertEqual(float(perr[1]), 0.0)
        self.assertGreater(float(symp[0]), 0.1)
        self.assertEqual(float(symp[1]), 0.0)

        # 2. Upright stillness hold still gives full 1.0 on uneven terrain with adapted asymmetric legs!
        stl = upright_stillness_hold(env, use_pose_gate=True)
        self.assertLess(float(stl[0]), 0.25)
        self.assertAlmostEqual(float(stl[1]), 1.0, places=5)

        # 3. Rollback penalty: 3.5x on flat floor (-7.0), 1.0x on uneven terrain (-2.0) to allow curb-block reversal!
        prog = upright_rate_progress(env, rollback_penalty_scale=3.5, active_after_step=12, max_rate=3.8)
        self.assertAlmostEqual(float(prog[0]), -7.0, places=4)
        self.assertAlmostEqual(float(prog[1]), -2.0, places=4)

        # 4. Anchor is 4x gentler on stairs/slopes than flat
        anc = body_xy_anchor(env, deadband_m=0.35)
        self.assertAlmostEqual(float(anc[0]), 1.0, places=4)
        self.assertAlmostEqual(float(anc[1]), 0.25, places=4)

        # 5. Symmetry with gy_deadband=0.18: dead-center 180 un-mirrored, curb-wedged 155 deg mirrored both ways!
        critic = torch.zeros(3, 335)
        critic[0, 6:9] = torch.tensor([0.0, 0.05, 0.99])   # 177 deg dead-center -> False
        critic[1, 6:9] = torch.tensor([0.0, 0.40, 0.91])   # 156 deg wedged on curb/box -> True (bidirectional!)
        critic[2, 6:9] = torch.tensor([0.0, 0.98, 0.10])   # side fall -> True
        mask = compute_conditional_mirror_mask({"critic": critic}, supine_gz_threshold=0.35, supine_gy_deadband=0.18)
        self.assertEqual(mask.tolist(), [False, True, True])

        # 6. is_brainstem_upright accepts tensor max_xy_disp (1.35 flat vs 2.50 stairs)
        ok = is_brainstem_upright(
            torch.tensor([[0.0, 0.0, -0.98], [0.0, 0.0, -0.98]]),
            torch.zeros(2, 3),
            torch.tensor([0.44, 0.44]),
            torch.tensor([4.0, 4.0]),
            torch.tensor([1.80, 1.80]),
            max_xy_disp=torch.tensor([1.35, 2.50]),
        )
        self.assertEqual(ok.tolist(), [False, True])

    def test_v012_adversarial_terrains_wall_filter_compact_cap_monotonic_level_and_fault_dr(self):
        from thunder_lab3.tasks.recovery.config import (
            RECOVERY_VERSION,
            build_curb_step_ledges_mesh,
            build_walled_corridor_corners_mesh,
        )
        from thunder_lab3.tasks.recovery.mdp.resets import (
            _filter_wall_rays_from_hits,
            randomize_recovery_effort_and_faults,
            randomize_recovery_wheel_gains,
        )
        from thunder_lab3.tasks.recovery.mdp.rewards import (
            compact_rollover_height_cap,
            standing_pose_error_penalty,
            upright_sharp,
        )
        from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS

        self.assertGreaterEqual(RECOVERY_VERSION, "0.0.12")

        # 1. Watertightness & finite bounds of curb_step_ledges and walled_corridor_corners meshes
        try:
            import trimesh  # noqa: F401

            curb_m, curb_orig = build_curb_step_ledges_mesh(size=(8.0, 8.0), step_height=0.20)
            self.assertTrue(curb_m.is_watertight)
            self.assertAlmostEqual(float(curb_m.bounds[1, 2]), 0.20, places=5)
            self.assertAlmostEqual(float(curb_orig[2]), 0.0, places=5)

            wall_m, wall_orig = build_walled_corridor_corners_mesh(size=(8.0, 8.0), aisle_width=1.15, wall_height=0.75)
            self.assertTrue(wall_m.is_watertight)
            self.assertAlmostEqual(float(wall_m.bounds[1, 2]), 0.75, places=5)
            self.assertAlmostEqual(float(wall_orig[2]), 0.0, places=5)
        except ModuleNotFoundError:
            pass

        # 2. Wall-ray filter excludes 0.75 m vertical wall tops while keeping 0.22 m curbs/stairs intact!
        hits = torch.tensor([
            # row 0: robot on floor next to 0.75 m wall on outer ray (index 5) -> z_ground=0.0, wall_clip=False!
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # row 1: robot inner ray (index 1) clipping 0.75 m wall -> wall_clip=True, z_ground still 0.0!
            [0.0, 0.75, 0.0, 0.0, 0.0, 0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # row 2: robot straddling 0.22 m curb ledge (inner & outer hits at +0.22) -> z_ground=0.22, wall_clip=False!
            [0.0, 0.22, 0.0, 0.22, 0.0, 0.22, 0.0, 0.22, 0.0, 0.22, 0.0, 0.0, 0.0],
        ])
        valid = torch.ones_like(hits, dtype=torch.bool)
        z_g, z_sp, w_clip = _filter_wall_rays_from_hits(hits, valid, torch.zeros(3))
        torch.testing.assert_close(z_g, torch.tensor([0.0, 0.0, 0.22]))
        torch.testing.assert_close(z_sp, torch.tensor([0.0, 0.0, 0.22]))
        self.assertEqual(w_clip.tolist(), [False, True, False])

        # 3. Strictly monotonic v0.0.12 orientation reward from 180 deg -> 0 deg on BOTH flat AND steep stairs!
        degs = torch.linspace(180.0, 0.0, 181)
        rads = degs * (math.pi / 180.0)
        grav = torch.stack((torch.zeros_like(rads), torch.sin(rads), -torch.cos(rads)), dim=-1)
        ug = upright_gate(grav)
        for fg_val in (1.0, 0.0):
            class _MonoEnv:
                common_step_counter = 1300
                _recovery_reward_step_cache = (
                    1300,
                    {
                        "state": {
                            "grav": grav,
                            "neg_gz": -grav[:, 2],
                            "flat_gate": torch.full((181,), fg_val),
                        }
                    },
                )

            r_prog = 7.5 * (1.0 - rads / math.pi)
            r_sharp = 4.0 * upright_sharp(_MonoEnv(), sigma=0.22, level_l1_weight=0.80, level_l1_scale=0.15, uneven_boost=0.80)
            r_flat = -3.8 * ug * (grav[:, 0].square() + grav[:, 1].square())
            r_tot = r_prog + r_sharp + r_flat
            diffs = r_tot[1:] - r_tot[:-1]
            self.assertTrue((diffs > 0.0).all(), f"Non-monotonic v0.0.12 orientation reward (fg={fg_val}) min={float(diffs.min()):.6f}")
            # Verify strong leveling pull between 22 deg and 4 deg on steep stairs!
            if fg_val == 0.0:
                self.assertGreater(float(r_tot[176] - r_tot[158]), 3.5)

        # 4. compact_rollover_height_cap: 0 when tucked (<=0.60m) or upright; strong penalty when flailing at 0.85m
        bpos = torch.zeros(3, 8, 3)
        bpos[0, :4, 2] = 0.45  # tucked wheels: 0.45+0.10=0.55 <= 0.60 -> 0
        bpos[1, 0, 2] = 0.78   # high sky-kick wheel: 0.78+0.10=0.88 > 0.60 -> strong penalty
        bpos[2, 0, 2] = 0.78   # upright -> masked 0!

        class _WT:
            def __init__(self, t):
                self.torch = t

        class _CapRobot:
            class _D:
                body_pos_w = _WT(bpos)
            data = _D()

        class _CapEnv:
            common_step_counter = 1310
            episode_length_buf = torch.tensor([40, 40, 100])
            scene = {"robot": _CapRobot()}
            _recovery_reward_indices = {
                "r_wheels": torch.tensor([0, 1, 2, 3], dtype=torch.long),
                "r_calves": torch.tensor([4, 5, 6, 7], dtype=torch.long),
            }
            _recovery_reward_step_cache = (
                1310,
                {
                    "state": {
                        "cw": 1.0,
                        "ugate": torch.tensor([0.0, 0.0, 1.0]),
                        "ground_z": torch.zeros(3),
                        "root_pos": torch.tensor([[0.0, 0.0, 0.25], [0.0, 0.0, 0.25], [0.0, 0.0, 0.46]]),
                    }
                },
            )

        cap = compact_rollover_height_cap(_CapEnv(), max_height_m=0.60, scale_m=0.15)
        self.assertEqual(float(cap[0]), 0.0)
        self.assertGreater(float(cap[1]), 3.0)
        self.assertEqual(float(cap[2]), 0.0)

        # 5. Handover-friendly uneven pose floor keeps modest slope pose gravity without locking legs
        pose_vec = torch.tensor([-0.12, -0.93, 1.96, 0.12, 0.93, -1.96, 0.12, 0.93, -1.96, -0.12, -0.93, 1.96])
        splayed = pose_vec.clone()
        splayed[0] += 0.25
        splayed[1] += 0.45

        class _PoseFloorEnv:
            common_step_counter = 1320
            _recovery_reward_step_cache = (
                1320,
                {
                    "state": {
                        "cw": 1.0,
                        "ugate": torch.tensor([1.0, 1.0]),
                        "flat_gate": torch.tensor([1.0, 0.0]),
                        "q_leg": torch.stack([splayed, splayed]),
                        "q_leg_def": pose_vec.unsqueeze(0).expand(2, -1),
                    }
                },
            )

        pf = standing_pose_error_penalty(_PoseFloorEnv(), uneven_floor=0.18, hip_uneven_floor=0.40)
        self.assertGreater(float(pf[1]), 0.10)        # gentle slope handover gravity
        self.assertLess(float(pf[1]), float(pf[0]) * 0.45)  # still much freer than flat floor!

        # 6. Single-leg 0 Nm emergency fault DR zeroes EXACTLY 3 joints of 1 leg, and locked wheel DR boosts kd!
        torch.manual_seed(12)
        n_envs = 200

        class _FakeAct:
            def __init__(self, jnames, init_lim, init_damp=None):
                self.joint_names = list(jnames)
                self.joint_indices = list(range(len(jnames)))
                self.effort_limit = torch.full((n_envs, len(jnames)), init_lim)
                self.saturation_effort = torch.full((n_envs, len(jnames)), init_lim)
                if init_damp is not None:
                    self.damping = torch.full((n_envs, len(jnames)), init_damp)

        class _FakeFaultRobot:
            joint_names = list(JOINTS)
            actuators = {
                "legs": _FakeAct(JOINTS[:12], 120.0),
                "wheels": _FakeAct(JOINTS[12:], 17.0, init_damp=1.2),
            }

        class _FakeFaultEnv:
            num_envs = n_envs
            device = torch.device("cpu")
            scene = {"robot": _FakeFaultRobot()}

        fenv = _FakeFaultEnv()
        randomize_recovery_effort_and_faults(
            fenv, None, single_leg_fault_prob=0.50, dead_leg_fraction=0.50
        )
        lim = fenv.scene["robot"].actuators["legs"].effort_limit
        zero_per_env = (lim == 0.0).sum(dim=1)
        # Every dead-leg env MUST have EXACTLY 3 zeroed joints (one full leg!), never 1, 2, or 12!
        self.assertTrue(((zero_per_env == 0) | (zero_per_env == 3)).all())
        self.assertGreater(int((zero_per_env == 3).sum().item()), 20)

        randomize_recovery_wheel_gains(
            fenv, None, normal_damping_scale_range=(0.85, 1.60), locked_wheel_prob=0.25, locked_damping_scale_range=(4.0, 7.5)
        )
        wd = fenv.scene["robot"].actuators["wheels"].damping
        self.assertGreater(int((wd[:, 0] > 4.0).sum().item()), 25)
        self.assertGreater(int((wd[:, 0] < 2.2).sum().item()), 100)

    def test_v013_slope_braking_smooth_gaussian_leveling_and_slide_arrest(self):
        from thunder_lab3.tasks.recovery.config import (
            RECOVERY_EFFORT_SCALE_WHEEL_RANGE,
            RECOVERY_VERSION,
            RECOVERY_WHEEL_KD_NOMINAL,
        )
        from thunder_lab3.tasks.recovery.mdp.rewards import (
            slope_slide_brake_penalty,
            standing_joint_freeze_l2,
            upright_sharp,
            wheel_torque_l2,
        )

        self.assertGreaterEqual(RECOVERY_VERSION, "0.0.13")
        self.assertGreaterEqual(RECOVERY_WHEEL_KD_NOMINAL, 4.0)
        self.assertGreaterEqual(RECOVERY_EFFORT_SCALE_WHEEL_RANGE[0], 0.70)

        # 1. Smooth C-infinity Gaussian leveling cone: strictly monotonic 180->0 on flat & stairs AND zero derivative at 0 deg!
        degs = torch.linspace(180.0, 0.0, 181)
        rads = degs * (math.pi / 180.0)
        grav = torch.stack((torch.zeros_like(rads), torch.sin(rads), -torch.cos(rads)), dim=-1)
        ug = upright_gate(grav)
        for fg_val in (1.0, 0.0):
            class _MonoV13Env:
                common_step_counter = 1400
                _recovery_reward_step_cache = (
                    1400,
                    {"state": {"grav": grav, "neg_gz": -grav[:, 2], "flat_gate": torch.full((181,), fg_val)}},
                )

            r_prog = 7.5 * (1.0 - rads / math.pi)
            r_sharp = 4.0 * upright_sharp(
                _MonoV13Env(), sigma=0.25, level_gauss_weight=0.75, level_gauss_sigma=0.18, uneven_boost=0.80
            )
            r_flat = -3.8 * ug * (grav[:, 0].square() + grav[:, 1].square())
            r_tot = r_prog + r_sharp + r_flat
            diffs = r_tot[1:] - r_tot[:-1]
            self.assertTrue((diffs > 0.0).all(), f"Non-monotonic v0.0.13 reward (fg={fg_val}) min={float(diffs.min()):.6f}")
            if fg_val == 0.0:
                # Massive steep-stair leveling pull from 22 deg -> 4 deg, yet ultra-gentle slope at 0->1 deg (zero jitter!)
                self.assertGreater(float(r_tot[176] - r_tot[158]), 4.0)
                self.assertLess(float(r_tot[180] - r_tot[179]), 0.12)

        # 2. flat_gate_whl_cmd frees uphill feedforward v_tgt on slopes (fg=0) while zeroing v_tgt on flat (fg=1)!
        class _FakeWTerm:
            processed_actions = torch.tensor([[3.5] * 4, [3.5] * 4])

        class _FakeWAM:
            def get_term(self, name):
                assert name == "joint_vel"
                return _FakeWTerm()

        class _MockBrakeEnv:
            common_step_counter = 1410
            episode_length_buf = torch.tensor([60, 60])
            action_manager = _FakeWAM()
            _recovery_reward_step_cache = (
                1410,
                {
                    "state": {
                        "cw": 1.0,
                        "ugate": torch.tensor([1.0, 1.0]),
                        "neg_gz": torch.tensor([0.99, 0.99]),
                        "h_rel": torch.tensor([0.46, 0.46]),
                        "flat_gate": torch.tensor([1.0, 0.0]),  # row 0 flat, row 1 steep slope
                        "dq_leg": torch.zeros(2, 12),
                        "dq_whl": torch.zeros(2, 4),
                        "tau_whl": torch.tensor([[6.0] * 4, [6.0] * 4]),
                        "root_lin_vel_w": torch.tensor([
                            [0.0, 0.0, 0.0],     # row 0: flat standing still -> 0 slide penalty
                            [-0.40, 0.0, -0.15], # row 1: sliding downhill on 20-deg slope -> strong slide penalty!
                        ]),
                    }
                },
            )

        benv = _MockBrakeEnv()
        frz = standing_joint_freeze_l2(benv, l1_leg_weight=1.5, l1_whl_weight=1.1, whl_cmd_weight=0.7, flat_gate_whl_cmd=True)
        self.assertGreater(float(frz[0]), 2.0)  # Flat floor penalizes non-zero v_tgt
        self.assertAlmostEqual(float(frz[1]), 0.0, places=5)  # Slope allows uphill v_tgt when dq_whl == 0!

        wt = wheel_torque_l2(benv, uneven_floor=0.25)
        self.assertAlmostEqual(float(wt[1]), float(wt[0]) * 0.25, places=5)

        sld = slope_slide_brake_penalty(benv)
        self.assertEqual(float(sld[0]), 0.0)
        self.assertGreater(float(sld[1]), 0.90)

    def test_v014_breakaway_unstick_narrow_corridor_asym_wheel_and_tight_brake(self):
        from thunder_lab3.tasks.recovery.config import (
            RECOVERY_ASYM_WHEEL_PROB,
            RECOVERY_VERSION,
            build_walled_corridor_corners_mesh,
        )
        from thunder_lab3.tasks.recovery.mdp.resets import randomize_recovery_wheel_gains
        from thunder_lab3.tasks.recovery.mdp.rewards import (
            fallen_reversal_penalty,
            leg_pd_tracking_excess,
            slope_slide_brake_penalty,
        )
        from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS

        self.assertGreaterEqual(tuple(int(x) for x in RECOVERY_VERSION.split(".")), (0, 0, 14))
        self.assertGreater(RECOVERY_ASYM_WHEEL_PROB, 0.0)

        # 1. 1.04 m narrow elevator-doorway corridor mesh is watertight and clear of +-0.32 m center rays
        try:
            import trimesh  # noqa: F401

            wall_m, wall_orig = build_walled_corridor_corners_mesh(size=(8.0, 8.0), aisle_width=1.04, wall_height=0.75)
            self.assertTrue(wall_m.is_watertight)
            self.assertAlmostEqual(float(wall_m.bounds[1, 2]), 0.75, places=5)
            self.assertAlmostEqual(float(wall_orig[2]), 0.0, places=5)
        except ModuleNotFoundError:
            pass

        # 2. fallen_reversal uneven_floor=0.25 keeps 100% penalty on flat (fg=1) & relaxes 4x on walls/stairs (fg=0)
        class _MockV14RevEnv:
            common_step_counter = 1500
            episode_length_buf = torch.tensor([40, 40])
            _recovery_reward_step_cache = (
                1500,
                {
                    "state": {
                        "cw": 1.0,
                        "ugate": torch.tensor([0.0, 0.0]),
                        "neg_gz": torch.tensor([-0.7, -0.7]),
                        "flat_gate": torch.tensor([1.0, 0.0]),
                        "dq_leg": torch.tensor([[-3.0] * 12, [-3.0] * 12]),
                        "prev_dq_leg": torch.tensor([[+3.0] * 12, [+3.0] * 12]),
                        "ang_vel": torch.tensor([[-1.8, 0.0, 0.0], [-1.8, 0.0, 0.0]]),
                        "prev_ang_vel": torch.tensor([[+1.8, 0.0, 0.0], [+1.8, 0.0, 0.0]]),
                    }
                },
            )

        rev = fallen_reversal_penalty(_MockV14RevEnv(), uneven_floor=0.25)
        self.assertGreater(float(rev[0]), 3.0)
        self.assertAlmostEqual(float(rev[1]), float(rev[0]) * 0.25, places=5)

        # 3. leg_pd_tracking_excess fallen_floor=0.40 frees static breakaway leverage when fallen while preserving upright anti-snap
        class _FakePosTerm14:
            _delayed_actions = torch.tensor([[1.12] + [0.0] * 11, [1.12] + [0.0] * 11])

        class _FakeAM14:
            def get_term(self, name):
                assert name == "joint_pos"
                return _FakePosTerm14()

        class _MockV14PdEnv:
            common_step_counter = 1510
            action_manager = _FakeAM14()
            _recovery_reward_step_cache = (
                1510,
                {
                    "state": {
                        "cw": 1.0,
                        "ugate": torch.tensor([1.0, 0.0]),  # row 0 upright, row 1 pinned fallen
                        "q_leg": torch.zeros(2, 12),
                    }
                },
            )

        pd_p = leg_pd_tracking_excess(_MockV14PdEnv(), max_err_rad=0.52, scale_rad=0.30, fallen_floor=0.40)
        self.assertAlmostEqual(float(pd_p[0]), 4.0, places=4)
        self.assertAlmostEqual(float(pd_p[1]), 1.6, places=4)

        # 4. Tight v_deadband=0.03 catches slow 0.06 m/s wet-slope creep that escaped v0.0.13's 0.08 m/s deadband!
        class _MockV14CreepEnv:
            common_step_counter = 1520
            episode_length_buf = torch.tensor([60, 60])
            _recovery_reward_step_cache = (
                1520,
                {
                    "state": {
                        "cw": 1.0,
                        "ugate": torch.tensor([1.0, 1.0]),
                        "flat_gate": torch.tensor([0.0, 0.0]),
                        "root_lin_vel_w": torch.tensor([
                            [0.01, 0.0, 0.0],    # dead-still -> 0
                            [-0.06, 0.0, -0.02], # slow 0.06 m/s wet-slope creep -> strictly penalized!
                        ]),
                    }
                },
            )

        creep_old = slope_slide_brake_penalty(_MockV14CreepEnv(), v_deadband=0.08, v_scale=0.35)
        creep_new = slope_slide_brake_penalty(_MockV14CreepEnv(), v_deadband=0.03, v_scale=0.28, l1_weight=0.60)
        self.assertEqual(float(creep_old[1]), 0.0)
        self.assertEqual(float(creep_new[0]), 0.0)
        self.assertGreater(float(creep_new[1]), 0.07)

        # 5. Asymmetric muddy-wheel DR applies high kd strictly to one side (L=[1,3] or R=[0,2]) while opposite stays normal!
        torch.manual_seed(14)
        n_envs = 300

        class _FakeWAct14:
            joint_names = list(JOINTS[12:])
            joint_indices = [12, 13, 14, 15]
            damping = torch.full((n_envs, 4), 4.5)

        class _FakeWRobot14:
            actuators = {"wheels": _FakeWAct14()}

        class _FakeWEnv14:
            num_envs = n_envs
            device = torch.device("cpu")
            scene = {"robot": _FakeWRobot14()}

        wenv = _FakeWEnv14()
        randomize_recovery_wheel_gains(
            wenv,
            None,
            normal_damping_scale_range=(0.67, 1.45),
            locked_wheel_prob=0.10,
            locked_damping_scale_range=(1.50, 2.20),
            asym_wheel_prob=0.30,
            asym_damping_scale_range=(2.40, 4.20),
        )
        wd = wenv.scene["robot"].actuators["wheels"].damping
        left_muddy = (wd[:, 1] > 10.5) & (wd[:, 3] > 10.5) & (wd[:, 0] < 7.0) & (wd[:, 2] < 7.0)
        right_muddy = (wd[:, 0] > 10.5) & (wd[:, 2] > 10.5) & (wd[:, 1] < 7.0) & (wd[:, 3] < 7.0)
        self.assertGreater(int(left_muddy.sum().item()), 20)
        self.assertGreater(int(right_muddy.sum().item()), 20)
        # Same-side wheels always stay paired (FR==RR and FL==RL)
        torch.testing.assert_close(wd[:, 0], wd[:, 2])
        torch.testing.assert_close(wd[:, 1], wd[:, 3])

    def test_v015_flatback_urdf_no_lidar2_default_launch_and_pinch_guard(self):
        import json
        import subprocess
        import sys
        import xml.etree.ElementTree as ET
        from pathlib import Path
        from thunder_lab3.assets.contract import packaged_flatback_urdf, validate_urdf
        from thunder_lab3.tasks.recovery.config import RECOVERY_PHYSICS_SCHEMA, RECOVERY_VERSION
        from thunder_lab3.tasks.recovery.mdp.rewards import thigh_chassis_pinch_guard

        self.assertEqual(RECOVERY_VERSION, "0.0.15")
        self.assertEqual(RECOVERY_PHYSICS_SCHEMA, "newton_mjwarp_recovery_flatback_v2")

        # 1. Flat-back URDF passes full asset validation, removes protruding lidar2, and enforces no-above-torso thigh stops
        fb = packaged_flatback_urdf()
        self.assertTrue(fb.is_file())
        rep = validate_urdf(fb)
        self.assertEqual(len(rep["joint_names"]), 16)
        fb_lim = rep["joint_position_limits"]
        self.assertLessEqual(fb_lim["fr_thigh_joint"][1], 0.0)
        self.assertGreaterEqual(fb_lim["fl_thigh_joint"][0], 0.0)
        self.assertGreaterEqual(fb_lim["rr_thigh_joint"][0], 0.0)
        self.assertLessEqual(fb_lim["rl_thigh_joint"][1], 0.0)
        for name, (lo, hi) in RECOVERY_LEG_TARGET_BOUNDS.items():
            self.assertGreaterEqual(lo, fb_lim[name][0], f"{name} lo below flatback URDF")
            self.assertLessEqual(hi, fb_lim[name][1], f"{name} hi above flatback URDF")
        root = ET.parse(fb).getroot()
        link_names = {lk.attrib["name"] for lk in root.findall("link")}
        self.assertNotIn("lidar2_Link", link_names)
        base_top_z = max(
            float(c.find("origin").attrib["xyz"].split()[2]) + 0.5 * float(c.find("geometry/box").attrib["size"].split()[2])
            for lk in root.findall("link")
            if lk.attrib["name"] == "base_link"
            for c in lk.findall("collision")
        )
        self.assertLessEqual(base_top_z, 0.160)

        # 2. launch.py defaults Recovery tasks to thunder_v5_flatback.urdf while keeping Locomotion on thunder_v5.urdf
        entry = Path(__file__).resolve().parents[1] / "scripts" / "rsl_rl" / "launch.py"
        r_rec = subprocess.run(
            [sys.executable, str(entry), "train", "--task", "Thunder-Recovery-v0", "--updates", "2"],
            capture_output=True, text=True, check=True,
        )
        self.assertTrue(json.loads(r_rec.stdout)["urdf"].endswith("thunder_v5_flatback.urdf"))
        r_loc = subprocess.run(
            [sys.executable, str(entry), "train", "--task", "Thunder-Locomotion-v0", "--updates", "2"],
            capture_output=True, text=True, check=True,
        )
        self.assertTrue(json.loads(r_loc.stdout)["urdf"].endswith("thunder_v5.urdf"))

        # 3. Tightened thigh_chassis_pinch_guard (hip_threshold=0.18) stays 0 at nominal +-0.12 standing hips
        #    and catches inward adduction at 0.24 rad under thigh load (eliminates v0.0.14 rl/rr_thigh pinch)
        class _MockV15PinchEnv:
            common_step_counter = 1600
            episode_length_buf = torch.tensor([60, 60])
            _recovery_reward_indices = {"s_thighs": torch.tensor([0, 1, 2, 3], dtype=torch.long)}
            _recovery_reward_step_cache = (
                1600,
                {
                    "state": {
                        "cw": 1.0,
                        "q_leg": torch.tensor([
                            [-0.12, -0.93, 1.96, 0.12, 0.93, -1.96, 0.12, 0.93, -1.96, -0.12, -0.93, 1.96],
                            [-0.12, -0.93, 1.96, 0.12, 0.93, -1.96, 0.24, 0.93, -1.96, -0.24, -0.93, 1.96],
                        ]),
                        "peak_forces_norm": torch.tensor([
                            [500.0, 500.0, 500.0, 500.0],
                            [0.0, 0.0, 450.0, 450.0],
                        ]),
                    }
                },
            )

        p = thigh_chassis_pinch_guard(_MockV15PinchEnv(), hip_threshold_rad=0.18, hip_margin_rad=0.08, force_scale_n=450.0)
        self.assertEqual(float(p[0]), 0.0)
        self.assertGreater(float(p[1]), 1.0)

        # 4. RECOVERY_PHYSICS_SCHEMA is registered in both native runner and fresh_state contract hashing
        src_root = Path(__file__).resolve().parents[1] / "source" / "thunder_lab3" / "training"
        self.assertIn(RECOVERY_PHYSICS_SCHEMA, (src_root / "runner.py").read_text(encoding="utf-8"))
        self.assertIn(RECOVERY_PHYSICS_SCHEMA, (src_root / "fresh_state.py").read_text(encoding="utf-8"))

        # 5. Stage-1 flat-back guidance rewards: unhackable, strictly gated, zero upright / yaw-spin
        from thunder_lab3.tasks.recovery.mdp.rewards import side_to_upright_lift_guide, supine_roll_kick_guide

        class _MockGuideEnv:
            common_step_counter = 1700
            _recovery_reward_step_cache = (
                1700,
                {
                    "state": {
                        # row 0: flat supine rolling |wx|=1.2
                        # row 1: flat supine pure yaw spin wz=5.0 -> 0
                        # row 2: upright standing rolling |wx|=1.2 -> 0
                        # row 3: side 60deg rolling TOWARD upright (wx*gy > 0) & lifting h=0.36
                        # row 4: side 87deg motionless at h=0.20 -> ~0
                        "grav": torch.tensor([
                            [0.0, 0.0, 1.0],
                            [0.0, 0.0, 1.0],
                            [0.0, 0.0, -1.0],
                            [0.0, 0.866, -0.50],
                            [0.0, 0.998, -0.05],
                        ]),
                        "neg_gz": torch.tensor([-1.0, -1.0, 1.0, 0.50, 0.05]),
                        "ang_vel": torch.tensor([
                            [1.2, 0.0, 0.0],
                            [0.0, 0.0, 5.0],
                            [1.2, 0.0, 0.0],
                            [1.8, 0.0, 0.0],
                            [-1.5, 0.0, 0.0],
                        ]),
                        "h_rel": torch.tensor([0.16, 0.16, 0.45, 0.36, 0.20]),
                    }
                },
            )

        kick = supine_roll_kick_guide(_MockGuideEnv())
        self.assertAlmostEqual(float(kick[0]), 0.5, places=4)
        self.assertEqual(float(kick[1]), 0.0)
        self.assertEqual(float(kick[2]), 0.0)
        self.assertEqual(float(kick[3]), 0.0)

        lift = side_to_upright_lift_guide(_MockGuideEnv())
        self.assertEqual(float(lift[0]), 0.0)
        self.assertEqual(float(lift[2]), 0.0)
        self.assertGreater(float(lift[3]), 0.55)
        self.assertAlmostEqual(float(lift[4]), 0.0, places=4)

        # 6. Tight calf/thigh envelope + bus_regen_power_excess & 16-joint leg_mech_power_l2
        from thunder_lab3.tasks.recovery.mdp.rewards import bus_regen_power_excess, leg_mech_power_l2

        self.assertLessEqual(fb_lim["fr_calf_joint"][1], 2.65)
        self.assertGreaterEqual(fb_lim["fl_calf_joint"][0], -2.65)
        self.assertLessEqual(abs(fb_lim["fr_thigh_joint"][0]), 2.76)

        class _MockRegenEnv:
            common_step_counter = 1800
            _recovery_reward_step_cache = (
                1800,
                {
                    "state": {
                        "cw": 1.0,
                        # row 0: pure motoring (+600 W legs, +80 W wheels) -> 0 regen
                        # row 1: gentle regen (120 W <= 160 W threshold) -> 0 regen excess
                        # row 2: hard landing back-drive regen (600 W legs + 200 W wheels = 800 W) -> strong penalty
                        "tau_leg": torch.tensor([
                            [50.0] + [0.0] * 11,
                            [-30.0] + [0.0] * 11,
                            [-60.0] + [0.0] * 11,
                        ]),
                        "dq_leg": torch.tensor([
                            [12.0] + [0.0] * 11,
                            [4.0] + [0.0] * 11,
                            [10.0] + [0.0] * 11,
                        ]),
                        "tau_whl": torch.tensor([
                            [10.0, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 0.0],
                            [-10.0, -10.0, 0.0, 0.0],
                        ]),
                        "dq_whl": torch.tensor([
                            [8.0, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 0.0],
                            [10.0, 10.0, 0.0, 0.0],
                        ]),
                    }
                },
            )

        reg = bus_regen_power_excess(_MockRegenEnv(), threshold_w=160.0, scale_w=160.0, max_excess=15.0)
        self.assertEqual(float(reg[0]), 0.0)
        self.assertEqual(float(reg[1]), 0.0)
        self.assertAlmostEqual(float(reg[2]), 15.0, places=4)  # ((800-160)/160)^2 = 16 -> clamped to 15
        p_leg = leg_mech_power_l2(_MockRegenEnv(), scale_w=320.0, include_wheels=False)
        p_all = leg_mech_power_l2(_MockRegenEnv(), scale_w=320.0, include_wheels=True)
        self.assertGreater(float(p_all[0]), float(p_leg[0]))
        self.assertGreater(float(p_all[2]), float(p_leg[2]))

        # 7. Phase-gated torque/power/regen (fallen_scale) + uneven slope wheel-brake relaxation (uneven_floor)
        from thunder_lab3.tasks.recovery.mdp.rewards import (
            leg_peak_torque_excess,
            leg_torque_soft_excess,
            wheel_torque_soft_excess,
        )

        class _MockPhaseEnv:
            common_step_counter = 1850
            _recovery_reward_step_cache = (
                1850,
                {
                    "state": {
                        "cw": 1.0,
                        # row 0: fallen on flat; row 1: upright on steep slope (flat_gate=0)
                        "ugate": torch.tensor([0.0, 1.0]),
                        "flat_gate": torch.tensor([1.0, 0.0]),
                        "tau_leg": torch.tensor([[64.0] + [0.0] * 11, [64.0] + [0.0] * 11]),
                        "dq_leg": torch.tensor([[8.0] + [0.0] * 11, [8.0] + [0.0] * 11]),
                        "tau_whl": torch.tensor([[10.5, 0.0, 0.0, 0.0], [10.5, 0.0, 0.0, 0.0]]),
                        "dq_whl": torch.tensor([[-4.0, 0.0, 0.0, 0.0], [-4.0, 0.0, 0.0, 0.0]]),
                    }
                },
            )

        pe = _MockPhaseEnv()
        ts = leg_torque_soft_excess(pe, threshold_nm=46.0, scale_nm=18.0, fallen_scale=0.45)
        tp = leg_peak_torque_excess(pe, threshold_nm=54.0, scale_nm=16.0, fallen_scale=0.45)
        pm = leg_mech_power_l2(pe, scale_w=380.0, include_wheels=True, fallen_scale=0.50)
        pr = bus_regen_power_excess(pe, threshold_w=20.0, scale_w=20.0, fallen_scale=0.65)
        wt = wheel_torque_soft_excess(pe, threshold_nm=5.5, scale_nm=2.5, uneven_floor=0.15)
        self.assertAlmostEqual(float(ts[0] / ts[1]), 0.45, places=4)
        self.assertAlmostEqual(float(tp[0] / tp[1]), 0.45, places=4)
        self.assertAlmostEqual(float(pm[0] / pm[1]), 0.50, places=4)
        self.assertAlmostEqual(float(pr[0] / pr[1]), 0.65, places=4)
        self.assertAlmostEqual(float(wt[1] / wt[0]), 0.15, places=4)

        # 8. Decoupled slope_slide_brake_penalty: zero penalty for calm fallen rollover (0.45 m/s),
        #    strong penalty for upright slope creep (0.45 m/s) and runaway fallen tumble (1.40 m/s)
        from thunder_lab3.tasks.recovery.mdp.rewards import slope_slide_brake_penalty

        class _MockSlopeBrakeEnv:
            common_step_counter = 1860
            episode_length_buf = torch.tensor([50, 50, 50])
            _recovery_reward_step_cache = (
                1860,
                {
                    "state": {
                        "cw": 1.0,
                        "ugate": torch.tensor([0.0, 1.0, 0.0]),
                        "flat_gate": torch.tensor([0.0, 0.0, 0.0]),
                        "root_lin_vel_w": torch.tensor([
                            [0.45, 0.0, -0.25],  # fallen rolling calmly on 20 deg slope -> exact 0
                            [0.45, 0.0, -0.15],  # upright creeping downhill on wet slope -> strong brake
                            [1.40, 0.0, -0.90],  # fallen runaway stair/slope tumble -> strong guard
                        ]),
                    }
                },
            )

        sb = slope_slide_brake_penalty(
            _MockSlopeBrakeEnv(),
            v_deadband=0.03,
            fallen_v_deadband=0.65,
            v_scale=0.25,
            down_z_weight=2.0,
            fallen_scale=0.25,
            l1_weight=0.80,
        )
        self.assertEqual(float(sb[0]), 0.0)
        self.assertGreater(float(sb[1]), 4.0)
        self.assertGreater(float(sb[2]), 2.0)

        # 9. v6 crisp-snappy settled-gating, rollover soft-limit relaxation, and exact slope-aligned reset quaternion
        from thunder_lab3.tasks.recovery.mdp.resets import (
            _extract_local_slope_from_hits,
            compute_slope_aligned_quat,
        )
        from thunder_lab3.tasks.recovery.mdp.rewards import leg_pos_soft_limits, thigh_chassis_pinch_guard

        class _MockSettledEnv:
            common_step_counter = 1870
            episode_length_buf = torch.tensor([50, 50, 50])
            _recovery_reward_indices = {"s_thighs": torch.tensor([0, 1, 2, 3], dtype=torch.long)}
            _recovery_reward_step_cache = (
                1870,
                {
                    "state": {
                        "cw": 1.0,
                        # row 0: fallen; row 1: mid-stand crouch (ugate=1, h=0.35 -> NOT settled yet!); row 2: fully settled
                        "ugate": torch.tensor([0.0, 1.0, 1.0]),
                        "h_rel": torch.tensor([0.20, 0.35, 0.43]),
                        "pose_gate": torch.tensor([0.0, 0.5, 1.0]),
                        "flat_gate": torch.tensor([1.0, 1.0, 1.0]),
                        "tau_leg": torch.tensor([[64.0] + [0.0] * 11] * 3),
                        "dq_leg": torch.tensor([[8.0] + [0.0] * 11] * 3),
                        "tau_whl": torch.zeros(3, 4),
                        "dq_whl": torch.zeros(3, 4),
                        "q_leg": torch.tensor([[0.38, -2.72, 0.5] + [0.0] * 9] * 3),
                        "peak_forces_norm": torch.full((3, 4), 500.0),
                    }
                },
            )

        se = _MockSettledEnv()
        ts_s = leg_torque_soft_excess(se, threshold_nm=48.0, scale_nm=18.0, fallen_scale=0.45, gate_on_settled=True)
        self.assertAlmostEqual(float(ts_s[0] / ts_s[2]), 0.45, places=4)  # fallen -> 0.45x
        self.assertAlmostEqual(float(ts_s[1] / ts_s[2]), 0.45, places=4)  # mid-lift h=0.35 -> STILL 0.45x (crisp lift!)
        pl_s = leg_pos_soft_limits(se, normalized=True, hip_soft=0.33, thigh_soft=2.66, fallen_scale=0.45)
        self.assertAlmostEqual(float(pl_s[0] / pl_s[2]), 0.45, places=4)
        pc_s = thigh_chassis_pinch_guard(se, hip_threshold_rad=0.30, fallen_scale=0.45)
        self.assertAlmostEqual(float(pc_s[0] / pc_s[2]), 0.45, places=4)

        # Exact planar slope extraction (20 deg rising toward +X) and slope-aligned supine gravity vector g=(-sin20, 0, +cos20)
        t20 = math.tan(math.radians(20.0))
        hits = torch.tensor([
            [0.0, 0.32 * t20, -0.32 * t20, 0.0, 0.0] + [0.0] * 8,  # exact 20 deg planar slope
            [0.0, 0.0, 0.0, 0.0, 0.0] + [0.0] * 8,                 # flat floor -> False
        ])
        gx, gy, is_sl = _extract_local_slope_from_hits(hits, torch.ones_like(hits, dtype=torch.bool))
        self.assertTrue(bool(is_sl[0]))
        self.assertFalse(bool(is_sl[1]))
        self.assertAlmostEqual(float(gx[0]), t20, places=4)
        q_sup = compute_slope_aligned_quat(
            gx[:1], gy[:1], torch.tensor([math.pi]), torch.tensor([0.0]), torch.tensor([0.0])
        )[0]
        # Rotate world gravity (0, 0, -1) into body frame: g_b = R(q)^T @ [0, 0, -1]
        qw, qx, qy, qz = [float(v) for v in q_sup]
        g_bx = -(2.0 * (qx * qz - qw * qy))
        g_by = -(2.0 * (qy * qz + qw * qx))
        g_bz = -(1.0 - 2.0 * (qx * qx + qy * qy))
        self.assertAlmostEqual(g_bx, -math.sin(math.radians(20.0)), places=4)
        self.assertAlmostEqual(g_by, 0.0, places=4)
        self.assertAlmostEqual(g_bz, math.cos(math.radians(20.0)), places=4)


if __name__ == "__main__":
    unittest.main()
