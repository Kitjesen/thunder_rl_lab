"""Offline and IsaacLab CPU tests for v0.0.13c straightness, dual-exp tracking, and dynamic ratio updater."""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from thunder_lab3.tasks.thunder.config import (
    FRESH_TERRAIN_COL_COUNTS,
    STAIR_STRAIGHT_ALIGN_YAW_STD_RAD,
)
from thunder_lab3.tasks.thunder.dynamic_sampler import (
    DYNAMIC_REWARD_FORBIDDEN_TERMS,
    DYNAMIC_REWARD_MAX_MULT,
    DYNAMIC_REWARD_MIN_MULT,
    DYNAMIC_TERRAIN_MAX_MULT,
    DYNAMIC_TERRAIN_MIN_MULT,
    clamp_and_normalize_terrain_shares,
    compute_dynamic_weights_from_eval,
    poll_dynamic_weights,
    rebalance_reset_env_terrains,
    sanitize_dynamic_payload,
    terrain_shares_to_column_probs,
)

try:
    import isaaclab  # noqa: F401
    import isaaclab_newton  # noqa: F401
    import go2_rl_lab.tasks  # noqa: F401
    HAS_ISAACLAB = True
except ImportError:
    HAS_ISAACLAB = False


class DynamicSamplerOfflineTests(unittest.TestCase):
    def test_clamp_and_normalize_terrain_shares_and_column_probs(self):
        shares = clamp_and_normalize_terrain_shares(
            {"long_stairs_up": 99.0, "wave": 0.01, "flat": float("nan")},
            FRESH_TERRAIN_COL_COUNTS,
        )
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=9)
        # long_stairs_up (3 cols * 2.5 = 7.5) vs wave (1 col * 0.4 = 0.4) -> exact ratio 18.75
        self.assertAlmostEqual(
            shares["long_stairs_up"] / shares["wave"],
            (FRESH_TERRAIN_COL_COUNTS["long_stairs_up"] * DYNAMIC_TERRAIN_MAX_MULT)
            / (FRESH_TERRAIN_COL_COUNTS["wave"] * DYNAMIC_TERRAIN_MIN_MULT),
            places=6,
        )
        col_names = [k for k, c in FRESH_TERRAIN_COL_COUNTS.items() for _ in range(c)]
        col_probs = terrain_shares_to_column_probs(shares, col_names)
        self.assertEqual(len(col_probs), 32)
        self.assertAlmostEqual(sum(col_probs), 1.0, places=9)
        # Sum of column probs per family must equal family share
        for fam in ("flat", "long_stairs_up", "wide_stairs_up", "wave"):
            fam_sum = sum(p for p, nm in zip(col_probs, col_names) if nm == fam)
            self.assertAlmostEqual(fam_sum, shares[fam], places=9)

    def test_sanitize_dynamic_payload_bounds_and_forbids_curriculum_terms(self):
        san = sanitize_dynamic_payload({
            "version": 3,
            "source_ckpt": "model_501.pt",
            "terrain_multipliers": {"flat": 10.0, "wave": -5.0},
            "maneuver_probs": {
                "stair_maneuver_prob": 0.99,
                "stair_straight_cmd_prob": 0.10,
                "stair_submix_probs": [0.0, 2.0, 2.0, 0.0],
            },
            "friction_probs": {"low_friction_prob": 0.9, "split_friction_prob": 0.9},
            "reward_multipliers": {
                "lin_vel_z_l2": 1.4,
                "cropped_ground_height": 1.4,
                "undesired_contacts": 1.4,
                "hip_torque_deadband_l2": 5.0,
                "stair_straight_course_l2": 0.1,
            },
        })
        self.assertLessEqual(san["maneuver_probs"]["stair_maneuver_prob"], 0.50)
        self.assertGreaterEqual(san["maneuver_probs"]["stair_straight_cmd_prob"], 0.42)
        self.assertAlmostEqual(sum(san["maneuver_probs"]["stair_submix_probs"]), 1.0, places=9)
        self.assertLessEqual(
            san["friction_probs"]["low_friction_prob"] + san["friction_probs"]["split_friction_prob"],
            0.36 + 1e-6,
        )
        for bad in DYNAMIC_REWARD_FORBIDDEN_TERMS:
            self.assertNotIn(bad, san["reward_multipliers"])
        self.assertEqual(san["reward_multipliers"]["hip_torque_deadband_l2"], DYNAMIC_REWARD_MAX_MULT)
        self.assertEqual(san["reward_multipliers"]["stair_straight_course_l2"], DYNAMIC_REWARD_MIN_MULT)

    def test_poll_dynamic_weights_mtime_idempotent_rewards_and_rebalance_levels(self):
        with tempfile.TemporaryDirectory() as tmp:
            wpath = Path(tmp) / "dynamic_weights.json"
            payload = {
                "version": 1,
                "source_ckpt": "model_251.pt",
                "terrain_multipliers": {"flat": 0.5, "long_stairs_up": 2.4},
                "maneuver_probs": {
                    "stair_maneuver_prob": 0.40,
                    "stair_straight_cmd_prob": 0.78,
                    "stair_submix_probs": [0.18, 0.32, 0.40, 0.10],
                },
                "reward_multipliers": {"hip_torque_deadband_l2": 1.30, "undesired_contacts": 1.40},
            }
            wpath.write_text(json.dumps(payload), encoding="utf-8")

            terms = {
                "hip_torque_deadband_l2": NS(weight=-1.6e-3),
                "undesired_contacts": NS(weight=-2.5),
            }
            rm = NS(
                get_term_cfg=lambda nm: terms[nm],
                set_term_cfg=lambda nm, cfg: terms.__setitem__(nm, cfg),
            )
            # 2-terrain synthetic grid: col 0 = flat (L9), col 1 = long_stairs_up (L3)
            num_envs = 200
            terrain_types = torch.cat([torch.zeros(100, dtype=torch.long), torch.ones(100, dtype=torch.long)])
            terrain_levels = torch.cat([torch.full((100,), 9, dtype=torch.long), torch.full((100,), 3, dtype=torch.long)])
            origins = torch.zeros(10, 2, 3)
            for r in range(10):
                for c in range(2):
                    origins[r, c] = torch.tensor([float(r), float(c * 10), 0.0])
            lookup = NS(names=("flat", "long_stairs_up"), column_types=torch.tensor([0, 1], dtype=torch.long))
            sub_terrains = {"flat": NS(proportion=0.5), "long_stairs_up": NS(proportion=0.5)}
            terrain = NS(
                cfg=NS(fixed_level=None, terrain_generator=NS(num_cols=2, sub_terrains=sub_terrains)),
                _position_lookup=lookup,
                _assigned_terrain_masks={"stale": True},
                terrain_types=terrain_types,
                terrain_levels=terrain_levels,
                terrain_origins=origins,
                env_origins=origins[terrain_levels, terrain_types].clone(),
            )
            env = NS(
                num_envs=num_envs,
                device="cpu",
                _thunder_log_dir=tmp,
                scene=NS(terrain=terrain),
                reward_manager=rm,
            )

            # First poll applies cleanly; second poll with same mtime is a no-op
            self.assertTrue(poll_dynamic_weights(env, iteration=10, poll_interval_iters=10))
            self.assertFalse(poll_dynamic_weights(env, iteration=20, poll_interval_iters=10))
            self.assertAlmostEqual(terms["hip_torque_deadband_l2"].weight, -1.6e-3 * 1.30, places=9)
            self.assertEqual(terms["undesired_contacts"].weight, -2.5)
            self.assertAlmostEqual(env._thunder_dynamic_maneuver_cfg["stair_maneuver_prob"], 0.40, places=6)

            # Update file again with multiplier=1.20 -> must apply to BASELINE (-1.6e-3), NOT compound 1.30*1.20!
            payload["version"] = 2
            payload["reward_multipliers"]["hip_torque_deadband_l2"] = 1.20
            wpath.write_text(json.dumps(payload) + " ", encoding="utf-8")
            self.assertTrue(poll_dynamic_weights(env, iteration=30, poll_interval_iters=10))
            self.assertAlmostEqual(terms["hip_torque_deadband_l2"].weight, -1.6e-3 * 1.20, places=9)

            # Rebalance all envs: migrating flat->long_stairs_up must inherit L3 (not L9!), and invalidate mask cache
            torch.manual_seed(7)
            changed = rebalance_reset_env_terrains(env, torch.arange(num_envs), ("flat", "long_stairs_up"))
            self.assertTrue(changed)
            self.assertIsNone(terrain._assigned_terrain_masks)
            long_mask = terrain.terrain_types == 1
            flat_mask = terrain.terrain_types == 0
            # Expected long share = 2.4 / (0.5 + 2.4) = 82.8%
            self.assertGreater(float(long_mask.float().mean()), 0.72)
            # Every env now on long_stairs_up must have level 3 (never shocked to L9!)
            self.assertTrue(bool((terrain.terrain_levels[long_mask] == 3).all()))
            self.assertTrue(bool((terrain.terrain_levels[flat_mask] == 9).all()))
            torch.testing.assert_close(terrain.env_origins, origins[terrain.terrain_levels, terrain.terrain_types])

            # Surplus-only equilibrium check: once shares match targets, ZERO envs migrate and 100% of
            # promoted L9 levels are preserved (regression guard against Wright-Fisher curriculum extinction).
            eq_types = torch.cat([torch.zeros(35, dtype=torch.long), torch.ones(165, dtype=torch.long)])
            eq_levels = torch.cat([torch.full((35,), 9, dtype=torch.long), torch.full((165,), 8, dtype=torch.long)])
            terrain.terrain_types = eq_types.clone()
            terrain.terrain_levels = eq_levels.clone()
            terrain.env_origins = origins[eq_levels, eq_types].clone()
            eq_changed = rebalance_reset_env_terrains(env, torch.arange(num_envs), ("flat", "long_stairs_up"))
            # At most 1 boundary env can be within rounding; no mass churn out of long_stairs_up!
            self.assertGreaterEqual(int((terrain.terrain_types == 1).sum().item()), 165)
            self.assertTrue(bool((terrain.terrain_levels[terrain.terrain_types == 1] == 8).all()))
            self.assertTrue(bool((terrain.terrain_levels[terrain.terrain_types == 0] == 9).all()))
            if not eq_changed:
                torch.testing.assert_close(terrain.terrain_types, eq_types)

    def test_compute_dynamic_weights_from_eval_targets_weaknesses_and_ema_smooths(self):
        # Simulate v0.0.13b m1001 weaknesses: +y drift, C3_05 yaw=9 deg, C2_03 fail, flat 1.0 heat=2937
        w1 = compute_dynamic_weights_from_eval(
            {
                "up17_080_y": 0.16,
                "up24_080_y": 0.20,
                "long25_17_y": 0.63,
                "wide45_stp": 7,
                "wide60_y": 0.75,
                "c4_03_y": 1.11,
                "c3_05_yaw_deg": 9.1,
                "c2_03_status": "FAIL_STALL",
                "dn17_095_vx": 0.44,
                "s2_reg_w": 679.0,
                "c8_02_reg_w": 2622.0,
                "up17_080_vx": 0.73,
                "up24_080_vx": 0.66,
                "flat_heat_10": 2937.0,
                "flat_hip_10": 2133.0,
                "flat_heat_20": 1940.0,
                "flat_vx30_ratio": 0.832,
                "mu045_24cm_stp": 7,
                "c5_05_status": "FAIL_STALL",
            },
            source_ckpt="model_1001.pt",
        )
        self.assertGreater(w1["terrain_multipliers"]["long_stairs_up"], 1.5)
        self.assertGreater(w1["terrain_multipliers"]["wide_stairs_up"], 1.5)
        self.assertGreater(w1["terrain_multipliers"]["pyramid_stairs"], 1.4)
        self.assertGreater(w1["terrain_multipliers"]["flat"], 1.7)
        self.assertLess(w1["terrain_multipliers"]["wave"], 0.8)
        self.assertGreater(w1["maneuver_probs"]["stair_maneuver_prob"], 0.38)
        self.assertGreater(w1["maneuver_probs"]["stair_submix_probs"][2], 0.35)  # spot_yaw boosted
        self.assertGreater(w1["reward_multipliers"]["hip_torque_deadband_l2"], 1.25)
        self.assertGreater(w1["reward_multipliers"]["stair_straight_course_l2"], 1.20)
        # Anti-stall guard: when C2_03 stalls (dn095=0.44), never pile extra regen on top — relax toward 0.85!
        self.assertAlmostEqual(w1["reward_multipliers"]["regen_bus_power_barrier_l2"], 0.85, places=6)
        self.assertGreaterEqual(len(w1["reasons"]), 5)

        # Brisk downstairs (dn095=0.58, C2_03 healthy) with high S2/C8_02 regen DOES boost regen multiplier (capped <=1.15x).
        w_reg = compute_dynamic_weights_from_eval(
            {"c2_03_status": "WARN_HW", "dn17_095_vx": 0.58, "s2_reg_w": 750.0, "c8_02_reg_w": 3000.0},
            source_ckpt="model_751.pt",
        )
        self.assertGreaterEqual(w_reg["reward_multipliers"]["regen_bus_power_barrier_l2"], 1.14)
        self.assertLessEqual(w_reg["reward_multipliers"]["regen_bus_power_barrier_l2"], 1.15 + 1e-6)
        # Early flat hip-heat guard (>200) + elevated flat floor (>=1.45 when stairs boosted)
        w_hip = compute_dynamic_weights_from_eval(
            {"flat_heat_10": 1162.0, "flat_hip_10": 615.0, "flat_heat_20": 1350.0},
            source_ckpt="model_2000.pt",
        )
        self.assertGreater(w_hip["reward_multipliers"]["hip_torque_deadband_l2"], 1.25)
        self.assertGreaterEqual(w_hip["terrain_multipliers"]["flat"], 1.45)

        # Flat low-speed stall guard (v0.0.13h): when flat vx=0.60 stalls (-0.30) with low hip heat (393),
        # relax hip_torque_deadband_l2 -> 0.85 instead of piling extra torque penalty onto stalling flat envs.
        w_fstall = compute_dynamic_weights_from_eval(
            {"flat_heat_10": 2312.0, "flat_hip_10": 393.0, "flat_heat_20": 934.0, "flat_vx06_ratio": -0.30, "flat_vx30_ratio": 0.98},
            source_ckpt="model_501.pt",
        )
        self.assertAlmostEqual(w_fstall["reward_multipliers"]["hip_torque_deadband_l2"], 0.85, places=6)
        self.assertGreater(w_fstall["terrain_multipliers"]["flat"], 1.7)
        self.assertGreater(w_fstall["reward_multipliers"]["track_lin_vel_xy_exp"], 1.15)

        # Second step with healthy eval smoothly relaxes back via EMA (never jumps straight to 1.0)
        w2 = compute_dynamic_weights_from_eval({}, prev_payload=w1, ema_alpha=0.45, source_ckpt="model_1251.pt")
        self.assertEqual(w2["version"], 2)
        self.assertLess(w2["terrain_multipliers"]["flat"], w1["terrain_multipliers"]["flat"])
        self.assertGreater(w2["terrain_multipliers"]["flat"], 1.15)


@unittest.skipUnless(HAS_ISAACLAB, "Requires Isaac Lab runtime")
class V0013cRewardTermsTests(unittest.TestCase):
    def test_track_lin_vel_xy_dual_exp_breaks_3mps_deadzone(self):
        from thunder_lab3.tasks.thunder.mdp.terms import track_lin_vel_xy_dual_exp

        cmds = torch.tensor([[3.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.0, 0.0]])
        vels = torch.tensor([[0.0, 0.0, 0.0], [0.7, 0.0, 0.0], [0.0, 0.0, 0.0]])
        env = NS(
            scene={"robot": NS(data=NS(root_lin_vel_b=NS(torch=vels)))},
            command_manager=NS(get_command=lambda _: cmds),
        )
        r = track_lin_vel_xy_dual_exp(env)
        # At 0 -> 3.0 m/s, classic exp(-9/0.25) = 2e-16; dual_exp provides >0.015 live pull!
        self.assertGreater(float(r[0]), 0.015)
        self.assertGreater(float(r[1]), 0.85)
        torch.testing.assert_close(r[2], torch.tensor(1.0), atol=1e-6, rtol=0)

    def test_stair_straight_alignment_bonus_and_cardinal_realign_and_regen_down_boost(self):
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms

        # 1. Cardinal realign snaps oblique +8 deg (0.14 rad) straight entry to 0.0 rad when prob=1.0,
        #    and StairStraightAlignmentBonus rewards fast & straight (0 deg) while zeroing +5.8 deg crooked & standstill.
        cmd = torch.tensor([
            [0.8, 0.0, 0.0],  # env 0: dead-straight 0 deg, fast 0.8 m/s -> bonus ~ 1.0
            [0.8, 0.0, 0.0],  # env 1: crooked +5.8 deg (0.101 rad), fast -> bonus < 0.001
            [0.8, 0.0, 0.0],  # env 2: dead-straight 0 deg, stalled 0.0 m/s -> bonus = 0.0
            [0.8, 0.0, 0.0],  # env 3: oblique +8 deg spawn snapped to 0.0 -> strong course penalty
        ])
        quat = quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.tensor([0.0, 0.0, 0.0, 0.14]))
        lin = torch.tensor([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.0, 0.0], [0.8, 0.0, 0.0]])
        ang = torch.zeros(4, 3)
        grav = torch.tensor([[0.0, 0.0, -1.0]] * 4)
        env = NS(
            num_envs=4,
            device="cpu",
            episode_length_buf=torch.ones(4, dtype=torch.long),
            scene={"robot": NS(data=NS(root_quat_w=NS(torch=quat), root_lin_vel_b=NS(torch=lin),
                                       root_ang_vel_b=NS(torch=ang), projected_gravity_b=NS(torch=grav)))},
            command_manager=NS(get_command=lambda _: cmd),
        )
        course = mdp_terms.StairStraightCourse(NS(params={}), env)
        bonus = mdp_terms.StairStraightAlignmentBonus(NS(params={}), env)
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(4, dtype=torch.bool)):
            c1 = course(env, normal_realign_prob=1.0, stairs_down_scale=1.0)
            self.assertAlmostEqual(float(course.ref_yaw[3]), 0.0, places=5)
            self.assertGreater(float(c1[3]), 0.5)  # snapped oblique spawn immediately penalized!
            # Now step 2: env 1 drifts to +5.8 deg (0.101 rad)
            env.episode_length_buf[:] = 20
            quat[:] = quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.tensor([0.0, 0.101, 0.0, 0.0]))
            c2 = course(env, normal_realign_prob=0.0, stairs_down_scale=1.0)
            b2 = bonus(env)
            self.assertGreater(float(c2[1]), 0.35)  # sharp L1+L2+vy_course penalty at +5.8 deg
            torch.testing.assert_close(b2[0], torch.tensor(1.0), atol=1e-5, rtol=0)
            self.assertLess(float(b2[1]), 0.005)
            torch.testing.assert_close(b2[2], torch.tensor(0.0), atol=1e-6, rtol=0)

        # 2. regen_bus_power_barrier_l2: RS04-calibrated 230W/85W headroom on stairs_down (180W/45W -> 0!),
        #    1.55x boost on reversal transient (>220W) and on stairs_down single-calf slams (>230W/85W).
        tau = torch.tensor([
            [-19.0, -19.0, -19.0, -19.0],  # env 0 (up): 380W tot (95W/jnt) -> penalized (>220W)
            [-9.0,  -9.0,  -9.0,  -9.0],   # env 1 (stairs_down): 180W tot (45W/jnt) -> 0.0 (steady descent <=230/85W!)
            [-19.0, -19.0, -19.0, -19.0],  # env 2 (up + transient): 380W -> 1.55x env 0
            [-140.0, -10.0, -10.0, -10.0], # env 3 (stairs_down single-calf slam 700W): strongly penalized (>15.0)
        ])
        vel = torch.tensor([[5.0, 5.0, 5.0, 5.0]] * 4)
        r_env = NS(
            num_envs=4,
            device="cpu",
            scene={"robot": NS(data=NS(applied_torque=NS(torch=tau), joint_vel=NS(torch=vel)))},
            command_manager=NS(get_term=lambda _: NS(transient_timer=torch.tensor([0.0, 0.0, 1.0, 0.0]))),
        )
        rcfg = SceneEntityCfg("robot")
        rcfg.joint_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([False, True, False, True])):
            reg = mdp_terms.regen_bus_power_barrier_l2(r_env, rcfg)
        self.assertGreater(float(reg[0]), 1.0)
        torch.testing.assert_close(reg[1], torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(reg[2], reg[0] * 1.55, atol=1e-4, rtol=0)
        self.assertGreater(float(reg[3]), 15.0)

        # 2b. v0.0.14j stairs_down_soft_descent leg compression velocity guard (5.2 rad/s deadband, scale=2.5) +
        #     stair pure-yaw 2.5x boost + stair_riser_impact_l2 pure-yaw exemption.
        sd_forces = torch.zeros(2, 4, 3)
        sd_forces[:, :, 2] = 300.0
        sd_dq = torch.tensor([[4.5, -5.2, 3.0, -3.0], [7.7, -5.2, 0.0, 0.0]])  # env1: (7.7-5.2)/2.5 = 1 -> +1.0
        sd_env = NS(
            num_envs=2,
            device="cpu",
            scene=type("S", (dict,), {"sensors": {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=sd_forces)))}})({
                "robot": NS(data=NS(
                    root_lin_vel_b=NS(torch=torch.tensor([[0.6, 0.0, -0.3], [0.6, 0.0, -0.3]])),
                    root_ang_vel_b=NS(torch=torch.zeros(2, 3)),
                    projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 2)),
                    joint_vel=NS(torch=sd_dq),
                ))
            }),
            command_manager=NS(get_command=lambda _: torch.tensor([[0.0, 0.0, 1.2], [0.6, 0.0, 0.0]])),
        )
        lcfg = SceneEntityCfg("robot"); lcfg.joint_ids = [0, 1, 2, 3]
        wscfg = SceneEntityCfg("contact_forces"); wscfg.body_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([True, True])):
            sd_v = mdp_terms.stairs_down_soft_descent(sd_env, wscfg, asset_cfg=lcfg)
            yaw_r = mdp_terms.track_ang_vel_z_dual_exp(sd_env, stair_pure_yaw_scale=2.5)
            ris_f = torch.zeros(2, 4, 3); ris_f[:, 0, 0] = 800.0
            sd_env.scene.sensors["contact_forces"].data.net_normal_forces_w = NS(torch=ris_f)
            ris_v = mdp_terms.stair_riser_impact_l2(sd_env, wscfg)
        torch.testing.assert_close(sd_v, torch.tensor([0.0, 1.0]), atol=1e-5, rtol=0)
        self.assertGreater(float(yaw_r[0]), 0.15)  # 2.5x stair spot-yaw boost active at wz=0 vs cmd=1.2
        torch.testing.assert_close(ris_v[0], torch.tensor(0.0), atol=1e-6, rtol=0)
        self.assertGreater(float(ris_v[1]), 3.5)

        # 3. excess_tilt_l2: relaxes roll deadband to 38 deg on stairs during active yaw (C3_05 31 deg sideways roll -> 0.0)
        #    while strictly keeping 10 deg roll guard on straight stair climbs.
        roll_31 = math.radians(31.0)
        g_roll = torch.tensor([[0.0, math.sin(roll_31), -math.cos(roll_31)]] * 2)
        t_env = NS(
            num_envs=2,
            device="cpu",
            scene={"robot": NS(data=NS(projected_gravity_b=NS(torch=g_roll)))},
            command_manager=NS(get_command=lambda _: torch.tensor([[0.65, 0.0, 0.0], [0.0, 0.0, 1.2]])),
        )
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([True, True])):
            tilt = mdp_terms.excess_tilt_l2(t_env, max_pitch_deg=48.0, max_roll_deg=10.0, stair_yaw_max_roll_deg=38.0)
        self.assertGreater(float(tilt[0]), 0.10)
        torch.testing.assert_close(tilt[1], torch.tensor(0.0), atol=1e-6, rtol=0)

        # 4. PureYawTrotRhythm unlocks wz=0.0 diagonal lifting on pitched stairs (breaks riser wedging!)
        #    using body-frame lift (zero false step-elevation lift).
        forces = torch.zeros(2, 4, 3)
        forces[:, [1, 2], 2] = 100.0  # FL+RR grounded, FR+RL airborne (diag_b)
        pitch = math.radians(-30.0)  # nose-up 30 deg climb
        rq = quat_from_euler_xyz(torch.zeros(2), torch.full((2,), pitch), torch.zeros(2))
        from isaaclab.utils.math import quat_apply
        w_body = torch.tensor([
            [[0.30, -0.22, -0.385], [0.30, 0.22, -0.45], [-0.30, -0.22, -0.45], [-0.30, 0.22, -0.385]],  # 6.5cm lift
            [[0.30, -0.22, -0.445], [0.30, 0.22, -0.45], [-0.30, -0.22, -0.45], [-0.30, 0.22, -0.445]],  # 0.5cm skim
        ])
        w_world = quat_apply(rq[:, None, :].expand(-1, 4, -1).reshape(-1, 4), w_body.reshape(-1, 3)).reshape(2, 4, 3)
        p_sensor = NS(
            data=NS(net_normal_forces_w=NS(torch=forces), last_air_time=NS(torch=torch.zeros(2, 4))),
            compute_first_contact=lambda dt: torch.zeros(2, 4, dtype=torch.bool),
        )
        p_robot = NS(
            data=NS(
                root_ang_vel_b=NS(torch=torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])),
                root_pos_w=NS(torch=torch.zeros(2, 3)),
                root_quat_w=NS(torch=rq),
                body_pos_w=NS(torch=w_world),
                projected_gravity_b=NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 2)),
            )
        )
        p_env = NS(
            num_envs=2,
            device="cpu",
            step_dt=0.02,
            scene=type("S", (dict,), {"sensors": {"contact_forces": p_sensor}})(robot=p_robot),
            command_manager=NS(get_command=lambda _: torch.tensor([[0.0, 0.0, 1.2], [0.0, 0.0, 1.2]])),
        )
        py_term = mdp_terms.PureYawTrotRhythm(NS(params={}), p_env)
        acfg = NS(name="robot", body_ids=[0, 1, 2, 3])
        scfg = NS(name="contact_forces", body_ids=[0, 1, 2, 3])
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.ones(2, dtype=torch.bool)):
            py = py_term(p_env, acfg, scfg)
        self.assertGreater(float(py[0]), 0.30)
        self.assertGreater(float(py[0]), 2.5 * float(py[1]))

    def test_v0013h_retreat_penalty_flat_low_band_and_cross_slope_spawn(self):
        from thunder_lab3.tasks.thunder.config import (
            FLAT_LOW_SPEED_BAND_PROB,
            FLAT_LOW_SPEED_RANGE_MPS,
            STAIR_CROSS_SLOPE_YAW_SPAWN_PROB,
        )
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms
        from isaaclab.utils.math import euler_xyz_from_quat, quat_from_euler_xyz

        # 1. stair_stall_penalty_l2: frozen vx=0 -> 1.0, wrong-sign retreat vx=-0.60 -> 1.35^2 (1.8225)
        cmd = torch.tensor([[0.60, 0.0, 0.0], [0.60, 0.0, 0.0], [0.60, 0.0, 0.0]])
        vel = torch.tensor([[0.0, 0.0, 0.0], [-0.60, 0.0, 0.0], [0.50, 0.0, 0.0]])
        grav = torch.tensor([[0.0, 0.0, -1.0]] * 3)
        ep_len = torch.tensor([50, 50, 50], dtype=torch.long)
        env = NS(
            num_envs=3,
            device="cpu",
            episode_length_buf=ep_len,
            scene={"robot": NS(data=NS(root_lin_vel_b=NS(torch=vel), projected_gravity_b=NS(torch=grav)))},
            command_manager=NS(get_command=lambda _: cmd),
        )
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([True, True, True])):
            loss = mdp_terms.stair_stall_penalty_l2(env)
        torch.testing.assert_close(loss, torch.tensor([1.0, 1.35 ** 2, 0.0]), atol=1e-5, rtol=0)

        # 2. Config bounds & reset_stair_aligned cross_slope_prob=1.0 preserves full cross-slope yaw (e.g. 0.72 rad)
        self.assertGreaterEqual(FLAT_LOW_SPEED_BAND_PROB, 0.24)
        self.assertLessEqual(FLAT_LOW_SPEED_RANGE_MPS[0], 0.30)
        self.assertGreaterEqual(FLAT_LOW_SPEED_RANGE_MPS[1], 1.10)
        self.assertGreater(STAIR_CROSS_SLOPE_YAW_SPAWN_PROB, 0.0)

        written = {}
        init_q = quat_from_euler_xyz(torch.zeros(2), torch.zeros(2), torch.tensor([0.72, -1.10]))
        init_pose = torch.cat([torch.zeros(2, 3), init_q], dim=1)
        robot = NS(
            data=NS(root_pose_w=NS(torch=init_pose)),
            write_root_pose_to_sim_index=lambda root_pose, env_ids: written.update({"pose": root_pose.clone()}),
        )
        r_env = NS(num_envs=2, device="cpu", scene={"robot": robot})
        with patch.object(mdp_terms, "go2_reset_root_state_uniform"), \
             patch.object(mdp_terms, "stairs", return_value=torch.tensor([True, True])), \
             patch.object(mdp_terms, "ramp_stairs", return_value=torch.tensor([False, False])), \
             patch.object(mdp_terms, "corridor_stairs", return_value=torch.tensor([False, False])):
            mdp_terms.reset_stair_aligned(
                r_env, torch.tensor([0, 1]), {}, {}, cross_slope_prob=1.0
            )
        _, _, out_yaw = euler_xyz_from_quat(written["pose"][:, 3:7])
        torch.testing.assert_close(out_yaw, torch.tensor([0.72, -1.10]), atol=1e-4, rtol=0)

        # 3. Dedicated flat low-speed straight band samples |vx| in [0.25, 1.15], vy=0, wz=0 on flat.
        from tests.test_commands import fixture

        torch.manual_seed(23)
        fcfg = fixture()[2]
        fcfg.enable_aggressive_bursts = False
        fcfg.flat_low_speed_band_prob = 1.0
        term, fenv, _ = fixture(("flat",) * 32, counter=2400, cfg=fcfg)
        fenv.episode_length_buf[:] = 0
        term._resample(torch.arange(32))
        moving = term.velocity_command_b[:, :2].norm(dim=1) > 0.10
        self.assertGreater(int(moving.sum()), 10)
        vx_abs = term.velocity_command_b[moving, 0].abs()
        self.assertTrue(bool((vx_abs >= FLAT_LOW_SPEED_RANGE_MPS[0] - 1e-5).all()))
        self.assertTrue(bool((vx_abs <= FLAT_LOW_SPEED_RANGE_MPS[1] + 1e-5).all()))
        torch.testing.assert_close(term.velocity_command_b[moving, 1], torch.zeros(int(moving.sum())), atol=1e-6, rtol=0)
        torch.testing.assert_close(term.velocity_command_b[moving, 2], torch.zeros(int(moving.sum())), atol=1e-6, rtol=0)

        # 4. corridor_tile_exit (v0.0.13i): gracefully concludes completed corridor runs on the exit landing
        #    (rel_x >= 6.30 m on 8m tile) BEFORE the next row's 4.75 m cliff drop, while staying False on non-corridors.
        pos = torch.tensor([
            [5.80, 0.0, 0.0],  # env 0: corridor, still on final step (< 6.30) -> False
            [6.40, 0.0, 0.0],  # env 1: corridor, on flat exit landing (>= 6.30) -> True
            [3.00, 3.60, 0.0], # env 2: corridor, exited lateral cheek (|y| >= 3.50) -> True
            [7.50, 0.0, 0.0],  # env 3: flat/pyramid (non-corridor), far beyond 6.30 -> False
        ])
        c_scene = type("S", (dict,), {
            "terrain": NS(cfg=NS(terrain_generator=NS(size=(8.0, 8.0)))),
            "env_origins": torch.zeros(4, 3),
        })(robot=NS(data=NS(root_pos_w=NS(torch=pos))))
        c_env = NS(num_envs=4, device="cpu", scene=c_scene)
        with patch.object(mdp_terms, "corridor_stairs", return_value=torch.tensor([True, True, True, False])):
            ex = mdp_terms.corridor_tile_exit(c_env)
        self.assertEqual(ex.tolist(), [False, True, True, False])

    def test_v0013j_pitched_yaw_unification_emergency_pitch_and_stair_shove(self):
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.mdp import terms as mdp_terms
        from thunder_lab3.tasks.thunder.mdp.randomization import push_stair_shove

        # 1. Pitched slope pure-yaw unification: flat_rolling_posture_l1 relaxes slope_scale -> pure_yaw_scale,
        #    smooth_terrain_wheel_airborne allows 2 lifted wheels on slopes during pure yaw, and
        #    knee_collapse_guard_l2 relaxes min_calf_rad to 1.30 on slopes during pure yaw.
        n = 2
        cmds = torch.tensor([[0.0, 0.0, 1.2], [0.8, 0.0, 0.0]])
        q_legs = torch.tensor([[1.45, -1.96, -1.96, 1.45]] * n)
        q_def = torch.tensor([[1.96, -1.96, -1.96, 1.96]] * n)
        forces = torch.zeros(n, 4, 3)
        forces[:, [1, 2], 2] = 100.0  # 2 diagonal wheels airborne
        grav_p = torch.tensor([[math.sin(math.radians(25.0)), 0.0, -math.cos(math.radians(25.0))]] * n)
        s_robot = NS(
            joint_names=["fr_calf_joint", "fl_calf_joint", "rr_calf_joint", "rl_calf_joint"],
            data=NS(
                joint_pos=NS(torch=q_legs),
                default_joint_pos=NS(torch=q_def),
                projected_gravity_b=NS(torch=grav_p),
            ),
        )
        s_sensor = NS(data=NS(net_normal_forces_w=NS(torch=forces)))
        s_env = NS(
            num_envs=n,
            device="cpu",
            scene=type("S", (dict,), {"sensors": {"contact_forces": s_sensor}})(robot=s_robot),
            command_manager=NS(get_command=lambda _: cmds),
        )
        acfg = NS(name="robot", joint_ids=[0, 1, 2, 3])
        scfg = NS(name="contact_forces", body_ids=[0, 1, 2, 3])
        slope_only = lambda _e, ts: torch.ones(n, dtype=torch.bool) if any("slope" in t for t in ts) else torch.zeros(n, dtype=torch.bool)
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=slope_only):
            pos_pen = mdp_terms.flat_rolling_posture_l1(s_env, acfg, slope_scale=15.0, pure_yaw_scale=1.5)
            air_pen = mdp_terms.smooth_terrain_wheel_airborne(s_env, scfg, slope_scale=0.15, pure_yaw_allow_air_wheels=2.0)
            knee_pen = mdp_terms.knee_collapse_guard_l2(s_env, acfg, min_calf_rad=1.65, pure_yaw_min_calf_rad=1.30)
        # Pure yaw on slope gets 1.5x posture (10x looser than 15x straight), 0 air penalty for 2 wheels, 0 knee penalty at 1.45 rad!
        torch.testing.assert_close(pos_pen[1] / pos_pen[0], torch.tensor(10.0), atol=1e-4, rtol=0)
        torch.testing.assert_close(air_pen[0], torch.tensor(0.0), atol=1e-6, rtol=0)
        self.assertGreater(float(air_pen[1]), 0.25)
        torch.testing.assert_close(knee_pen[0], torch.tensor(0.0), atol=1e-6, rtol=0)
        self.assertGreater(float(knee_pen[1]), 0.05)

        # 2. stairs_down_soft_descent emergency nose-dive attenuation: at pitch=28 deg leg_vel=7.7 pays 1.0;
        #    at pitch=58 deg (>56 deg emergency anti-flip) leg_vel penalty attenuates to 0.0.
        sd_f = torch.zeros(2, 4, 3); sd_f[:, :, 2] = 300.0
        sd_dq = torch.tensor([[7.7, 0.0, 0.0, 0.0], [7.7, 0.0, 0.0, 0.0]])
        g_em = torch.tensor([
            [math.sin(math.radians(28.0)), 0.0, -math.cos(math.radians(28.0))],
            [math.sin(math.radians(58.0)), 0.0, -math.cos(math.radians(58.0))],
        ])
        em_env = NS(
            num_envs=2,
            device="cpu",
            scene=type("S", (dict,), {"sensors": {"contact_forces": NS(data=NS(net_normal_forces_w=NS(torch=sd_f)))}})({
                "robot": NS(data=NS(
                    root_lin_vel_b=NS(torch=torch.tensor([[0.6, 0.0, -0.3]] * 2)),
                    root_ang_vel_b=NS(torch=torch.zeros(2, 3)),
                    projected_gravity_b=NS(torch=g_em),
                    joint_vel=NS(torch=sd_dq),
                ))
            }),
        )
        lcfg = SceneEntityCfg("robot"); lcfg.joint_ids = [0, 1, 2, 3]
        wscfg = SceneEntityCfg("contact_forces"); wscfg.body_ids = [0, 1, 2, 3]
        with patch.object(mdp_terms, "_terrain_type_mask", return_value=torch.tensor([True, True])):
            em_v = mdp_terms.stairs_down_soft_descent(em_env, wscfg, asset_cfg=lcfg)
        torch.testing.assert_close(em_v[0], torch.tensor(1.0), atol=1e-5, rtol=0)
        torch.testing.assert_close(em_v[1], torch.tensor(0.0), atol=1e-5, rtol=0)

        # 3. push_stair_shove: heading-aligned downhill shove on stairs_down (yaw=pi/2 -> +Y vel, -X ang_vel!),
        #    uphill snag/lateral on stairs_up, zero effect on flat or immature ep_len < 80.
        torch.manual_seed(7)
        written = {}
        init_vel = torch.zeros(4, 6)
        init_q = quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.tensor([math.pi / 2.0, 0.0, 0.0, 0.0]))
        shove_robot = NS(
            device="cpu",
            data=NS(root_vel_w=NS(torch=init_vel), root_quat_w=NS(torch=init_q)),
            write_root_velocity_to_sim_index=lambda root_velocity, env_ids: written.update(
                {"vel": root_velocity.clone(), "ids": env_ids.clone()}
            ),
        )
        shove_env = NS(
            num_envs=4,
            device="cpu",
            episode_length_buf=torch.tensor([120, 120, 120, 20], dtype=torch.long),
            scene={"robot": shove_robot},
        )
        def fake_stair_mask(_e, ts):
            if ts == mdp_terms.STAIRS_DOWN_TERRAINS:
                return torch.tensor([True, False, False, True])  # env 3 immature -> must skip!
            if ts == mdp_terms.STAIRS_UP_TERRAINS:
                return torch.tensor([False, True, False, False])
            return torch.zeros(4, dtype=torch.bool)
        with patch.object(mdp_terms, "_terrain_type_mask", side_effect=fake_stair_mask):
            push_stair_shove(shove_env, None, down_prob=1.0, up_prob=1.0, min_episode_steps=80, sustained_down_prob=0.0)
        self.assertEqual(written["ids"].tolist(), [0, 1])  # env 2 (flat) & env 3 (immature) untouched!
        # env 0 faces +Y (yaw=pi/2): forward shove (+vx_b) maps to +Y world vel, nose-down (+wy_b) maps to -X world ang vel!
        self.assertGreaterEqual(float(written["vel"][0, 1]), 0.75)
        self.assertLessEqual(float(written["vel"][0, 3]), -0.60)
        # env 1 on stairs_up receives either backward snag (vx <= -0.55) or lateral shove (|vy| >= 0.65)
        up_vx, up_vy = float(written["vel"][1, 0]), abs(float(written["vel"][1, 1]))
        self.assertTrue(up_vx <= -0.55 or up_vy >= 0.65)


if __name__ == "__main__":
    unittest.main()
