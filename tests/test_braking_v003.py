"""Unit tests for Thunder Locomotion v0.0.3 braking, latency, and Sim2Real anti-flip additions."""

import math
from types import SimpleNamespace as NS
import unittest
import xml.etree.ElementTree as ET

import torch

from thunder_lab3.assets.contract import packaged_urdf
from thunder_lab3.tasks.thunder.config import (
    ACTION_DELAY_MAX_STEPS,
    AGGRESSIVE_BURST_MAX_S,
    AGGRESSIVE_BURST_MIN_S,
    KNEE_COLLAPSE_GUARD_L2_WEIGHT,
    KNEE_COLLAPSE_MIN_CALF_RAD,
    OBS_DELAY_MAX_STEPS,
    THUNDER_WHEEL_RADIUS_M,
    URDF_WHEEL_AXIS_SIGNS,
    WHEEL_RADIUS_MARGIN_COMPENSATION_M,
    ActionDelayBuffer,
    sample_aggressive_maneuver_commands,
)

try:
    import isaaclab  # noqa: F401
    import isaaclab_newton  # noqa: F401
    import go2_rl_lab.tasks  # noqa: F401
    HAS_ISAACLAB = True
except ImportError:
    HAS_ISAACLAB = False


class BrakingV003OfflineTests(unittest.TestCase):
    def test_action_delay_buffer_respects_lags_and_reset_clamp(self):
        buf = ActionDelayBuffer(num_envs=3, action_dim=2, max_delay_steps=2, device="cpu")
        buf.set_lags(torch.tensor([0, 1, 2]))

        a0 = torch.tensor([[1.0, -1.0], [2.0, -2.0], [3.0, -3.0]])
        a1 = a0 + 10.0
        a2 = a0 + 20.0

        # Step 0: effective lag clamps to 0 for all envs so reset produces immediate valid actions.
        out0 = buf.compute(a0)
        torch.testing.assert_close(out0, a0)

        # Step 1: env 0 -> a1, env 1 -> a0, env 2 clamped to 1 step -> a0.
        out1 = buf.compute(a1)
        torch.testing.assert_close(out1[0], a1[0])
        torch.testing.assert_close(out1[1], a0[1])
        torch.testing.assert_close(out1[2], a0[2])

        # Step 2: env 0 -> a2, env 1 -> a1, env 2 -> a0 (full 2-step lag).
        out2 = buf.compute(a2)
        torch.testing.assert_close(out2[0], a2[0])
        torch.testing.assert_close(out2[1], a1[1])
        torch.testing.assert_close(out2[2], a0[2])

        # Partial reset keeps untouched envs and zeroes/re-clamps reset env.
        buf.reset(torch.tensor([2]), resample_lag=False)
        a3 = a0 + 30.0
        out3 = buf.compute(a3)
        torch.testing.assert_close(out3[0], a3[0])
        torch.testing.assert_close(out3[1], a2[1])
        torch.testing.assert_close(out3[2], a3[2])

        # Slice resets (Isaac Lab passes slice(None) on full env.reset()) must resample cleanly.
        buf.reset(slice(None), resample_lag=True)
        torch.testing.assert_close(buf.compute(a0), a0)
        buf.reset(slice(0, 2), resample_lag=True)
        self.assertEqual(int(buf._step_count[0]), 0)
        self.assertEqual(int(buf._step_count[1]), 0)
        self.assertEqual(int(buf._step_count[2]), 1)

    def test_zero_delay_buffer_returns_identity(self):
        buf = ActionDelayBuffer(num_envs=2, action_dim=4, max_delay_steps=0, device="cpu")
        act = torch.randn(2, 4)
        self.assertIs(buf.compute(act), act)

    def test_aggressive_maneuver_sampler_bounds_and_regimes(self):
        torch.manual_seed(7)
        n = 400
        prev_cmd = torch.zeros(n, 3)
        prev_cmd[:, 0] = 2.5
        ranges = torch.tensor([[[-3.0, 3.0], [-1.0, 1.0], [-2.5, 2.5]]]).repeat(n, 1, 1)
        sampled = sample_aggressive_maneuver_commands(prev_cmd, ranges, pure_yaw_spin_prob=0.10)
        self.assertEqual(sampled.shape, (n, 3))
        self.assertTrue(((sampled >= ranges[:, :, 0]) & (sampled <= ranges[:, :, 1])).all())

        is_stop = (sampled.abs().sum(dim=1) == 0.0)
        is_rev = sampled[:, 0] < -1.0
        is_launch = sampled[:, 0] > 1.0
        is_spin = (sampled[:, 0] == 0.0) & (sampled[:, 1] == 0.0) & (sampled[:, 2].abs() >= 0.8)
        self.assertGreater(int(is_stop.sum()), 80)
        self.assertGreater(int(is_rev.sum()), 70)
        self.assertGreater(int(is_launch.sum()), 30)
        self.assertGreater(int(is_spin.sum()), 15)

    def test_urdf_wheel_joint_axes_match_signed_spin_constants(self):
        root = ET.parse(packaged_urdf()).getroot()
        axis_map = {}
        for joint in root.findall("joint"):
            name = joint.attrib.get("name", "")
            if name.endswith("_foot_joint"):
                axis_el = joint.find("axis")
                axis_map[name] = tuple(float(v) for v in axis_el.attrib["xyz"].split())
        expected_joints = ("fr_foot_joint", "fl_foot_joint", "rr_foot_joint", "rl_foot_joint")
        observed_signs = tuple(axis_map[name][1] for name in expected_joints)
        self.assertEqual(observed_signs, URDF_WHEEL_AXIS_SIGNS)


@unittest.skipUnless(HAS_ISAACLAB, "Requires full IsaacLab/Newton Python environment")
class BrakingV003IsaacLabTests(unittest.TestCase):
    def test_braking_rewards_and_wheel_slip_physics(self):
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils.math import quat_from_euler_xyz
        from thunder_lab3.tasks.thunder.mdp.terms import (
            braking_pitch_roll_rate_l2,
            wheel_action_rate_l2,
            wheel_slip_l2,
        )

        # 1. Pitch/roll angular rate doubles during active command transient.
        robot = NS(data=NS(root_ang_vel_b=NS(torch=torch.tensor([[1.0, 2.0, 0.5], [1.0, 2.0, 0.5]]))))
        cmd_term = NS(transient_timer=torch.tensor([1.0, 0.0]))
        env = NS(
            scene={"robot": robot},
            command_manager=NS(get_term=lambda name: cmd_term),
        )
        res = braking_pitch_roll_rate_l2(env, transient_boost=1.0)
        torch.testing.assert_close(res, torch.tensor([10.0, 5.0]))

        # 2. Wheel slip: env 0 matches forward rolling (w*signs*R == 2.0) -> 0 penalty;
        # env 1 locks wheels while moving at 2.0 m/s -> slip=(2.0 - 0.25)^2 * 4 grounded wheels;
        # env 2 airborne -> 0 penalty; env 3 pure yaw spin with matching wheel tangential vel -> 0 penalty.
        q_yaw = quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.tensor([0.0, 0.0, 0.0, math.pi / 2]))
        base_vx = torch.tensor([2.0, 2.0, 2.0, 0.0])
        wheel_spd = 2.0 / THUNDER_WHEEL_RADIUS_M
        signs = torch.tensor(URDF_WHEEL_AXIS_SIGNS)
        wheel_vel = torch.stack([
            wheel_spd * signs,
            torch.zeros(4),
            torch.zeros(4),
            torch.tensor([0.5, -0.5, 0.5, -0.5]) / THUNDER_WHEEL_RADIUS_M * signs,
        ])
        # World velocity for env 3 rotated +90 deg so body +X points along +Y world.
        body_vel_w = torch.zeros(4, 4, 3)
        body_vel_w[0, :, 0] = 2.0
        body_vel_w[1, :, 0] = 2.0
        body_vel_w[2, :, 0] = 2.0
        body_vel_w[3, :, 1] = torch.tensor([0.5, -0.5, 0.5, -0.5])  # right wheels forward in body +X
        forces = torch.zeros(4, 4, 3)
        forces[0, :, 2] = 100.0
        forces[1, :, 2] = 100.0
        forces[2, :, 2] = 0.0
        forces[3, :, 2] = 100.0
        robot_slip = NS(
            data=NS(
                joint_vel=NS(torch=wheel_vel),
                root_lin_vel_b=NS(torch=torch.stack([base_vx, torch.zeros(4), torch.zeros(4)], dim=-1)),
                body_lin_vel_w=NS(torch=body_vel_w),
                root_quat_w=NS(torch=q_yaw),
            )
        )
        sensor = NS(data=NS(net_normal_forces_w=NS(torch=forces)))
        env_slip = NS(scene=type("SlipScene", (dict,), {"sensors": {"contact_forces": sensor}})({"robot": robot_slip}))
        asset_cfg = SceneEntityCfg("robot")
        asset_cfg.joint_ids = [0, 1, 2, 3]
        asset_cfg.body_ids = [0, 1, 2, 3]
        sensor_cfg = SceneEntityCfg("contact_forces")
        sensor_cfg.body_ids = [0, 1, 2, 3]
        slip_loss = wheel_slip_l2(env_slip, asset_cfg, sensor_cfg, deadband=0.25, force_threshold=10.0)
        torch.testing.assert_close(slip_loss[0], torch.tensor(0.0), atol=1e-5, rtol=0)
        torch.testing.assert_close(slip_loss[1], torch.tensor(4.0 * (1.75 ** 2)), atol=1e-4, rtol=0)
        torch.testing.assert_close(slip_loss[2], torch.tensor(0.0), atol=1e-5, rtol=0)
        torch.testing.assert_close(slip_loss[3], torch.tensor(0.0), atol=1e-4, rtol=0)

        # 3. wheel_action_rate_l2 ignores leg deltas [0:12] and penalizes wheel deltas [12:16].
        act = torch.zeros(2, 16)
        prev = torch.zeros(2, 16)
        act[0, :12] = 5.0
        act[1, 12:] = torch.tensor([1.0, -2.0, 0.0, 0.5])
        env_act = NS(action_manager=NS(action=act, prev_action=prev))
        torch.testing.assert_close(wheel_action_rate_l2(env_act), torch.tensor([0.0, 5.25]))

    def test_delayed_action_terms_preserve_raw_obs_and_delay_processed_targets(self):
        from thunder_lab3.tasks.thunder.scene_cfg import DelayedJointPositionActionCfg

        cfg = DelayedJointPositionActionCfg(
            asset_name="robot",
            joint_names=["j0", "j1"],
            scale=0.5,
            use_default_offset=False,
            clip={".*": (-10.0, 10.0)},
            max_delay_steps=2,
        )
        class _JointProxy:
            def __init__(self, idx):
                self.torch = idx

            def __len__(self):
                return len(self.torch)

        asset = NS(
            num_joints=2,
            find_joints=lambda names, preserve_order=True, as_proxy=True: (_JointProxy(torch.tensor([0, 1])), ["j0", "j1"]),
            data=NS(default_joint_pos=NS(torch=torch.zeros(2, 2))),
        )
        env = NS(num_envs=2, device="cpu", scene={"robot": asset})
        term = cfg.class_type(cfg, env)
        term._delay_buffer.set_lags(torch.tensor([0, 2]))

        a0 = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
        a1 = torch.tensor([[3.0, 3.0], [4.0, 4.0]])
        a2 = torch.tensor([[5.0, 5.0], [6.0, 6.0]])
        term.process_actions(a0)
        term.process_actions(a1)
        term.process_actions(a2)
        # raw_actions retains latest policy output for obs['last_action'] consistency;
        # env 1 processed_actions lags 2 steps behind (0.5 * a0 = 1.0).
        torch.testing.assert_close(term.raw_actions, a2)
        torch.testing.assert_close(term.processed_actions[0], torch.tensor([2.5, 2.5]))
        torch.testing.assert_close(term.processed_actions[1], torch.tensor([1.0, 1.0]))

    def test_command_burst_resampling_only_activates_off_stairs_after_warmup_iter(self):
        from tests.test_commands import fixture

        cfg = fixture()[2]
        cfg.enable_aggressive_bursts = True
        cfg.aggressive_burst_prob = 1.0
        cfg.aggressive_burst_min_speed_iter = 100.0
        term, env, _ = fixture(("flat", "pyramid_stairs_inv"), counter=2400, cfg=cfg)
        term._env_command_ranges[:] = torch.tensor([[[-3.0, 3.0], [-1.0, 1.0], [-2.5, 2.5]]])
        term.velocity_command_b[0, 0] = 2.0
        term._resample([0, 1])

        self.assertGreaterEqual(float(term.time_left[0]), AGGRESSIVE_BURST_MIN_S - 1e-6)
        self.assertLessEqual(float(term.time_left[0]), AGGRESSIVE_BURST_MAX_S + 1e-6)
        self.assertGreaterEqual(float(term.transient_timer[0]), 1.49)
        self.assertGreater(float(term.time_left[1]), AGGRESSIVE_BURST_MAX_S)

    def test_randomize_motor_strength_scales_explicit_and_implicit_actuators(self):
        from isaaclab.managers import EventTermCfg, SceneEntityCfg
        from thunder_lab3.tasks.thunder.mdp.randomization import randomize_motor_strength

        written = {}
        explicit_act = NS(
            is_implicit_model=False,
            joint_indices=torch.tensor([0, 1]),
            actuator_effort_limit=torch.full((2, 2), 120.0),
            _saturation_effort=torch.full((2, 2), 120.0),
            actuator_velocity_limit=torch.full((2, 2), 17.48),
            _vel_at_effort_lim=torch.full((2, 2), 34.96),
        )
        implicit_act = NS(is_implicit_model=True, joint_indices=torch.tensor([2, 3]))
        asset = NS(
            num_instances=2,
            num_joints=4,
            device="cpu",
            actuators={"legs": explicit_act, "wheels": implicit_act},
            data=NS(joint_effort_limits=NS(torch=torch.tensor([[120.0, 120.0, 17.0, 17.0]] * 2))),
            write_joint_effort_limit_to_sim_index=lambda **kw: written.update(kw),
        )
        env = NS(scene={"robot": asset})
        asset_cfg = SceneEntityCfg("robot")
        asset_cfg.joint_ids = torch.tensor([0, 1, 2, 3])
        cfg = EventTermCfg(
            func=randomize_motor_strength,
            mode="reset",
            params={"asset_cfg": asset_cfg, "effort_distribution_params": (0.8, 0.8)},
        )
        term = randomize_motor_strength(cfg, env)
        term(env, torch.tensor([0, 1]), asset_cfg, (0.8, 0.8))
        torch.testing.assert_close(explicit_act.actuator_effort_limit, torch.full((2, 2), 96.0))
        torch.testing.assert_close(explicit_act._saturation_effort, torch.full((2, 2), 96.0))
        torch.testing.assert_close(written["limits"], torch.tensor([[13.6, 13.6]] * 2))

    def test_train_enables_obs_delay_and_playback_disables_all_delays_and_bursts(self):
        from unittest.mock import patch
        from thunder_lab3.tasks.thunder.env_cfg import ThunderFreshEnvCfg, ThunderFreshPlayEnvCfg

        with patch("thunder_lab3.tasks.thunder.env_cfg.robot_cfg", return_value=None):
            with patch.dict("os.environ", {"NEWPOSE_URDF": str(packaged_urdf())}):
                train = ThunderFreshEnvCfg()
                play = ThunderFreshPlayEnvCfg()
        self.assertEqual(train.observations.policy.frame.delay_min_lag, 0)
        self.assertEqual(train.observations.policy.frame.delay_max_lag, OBS_DELAY_MAX_STEPS)
        self.assertEqual(train.actions.joint_pos.max_delay_steps, ACTION_DELAY_MAX_STEPS)
        self.assertEqual(train.actions.joint_vel.max_delay_steps, ACTION_DELAY_MAX_STEPS)
        self.assertTrue(train.commands.base_velocity.enable_aggressive_bursts)

        self.assertEqual(play.observations.policy.frame.delay_min_lag, 0)
        self.assertEqual(play.observations.policy.frame.delay_max_lag, 0)
        self.assertEqual(play.observations.single_obs.frame.delay_min_lag, 0)
        self.assertEqual(play.observations.single_obs.frame.delay_max_lag, 0)
        self.assertEqual(play.actions.joint_pos.max_delay_steps, 0)
        self.assertEqual(play.actions.joint_vel.max_delay_steps, 0)
        self.assertFalse(play.commands.base_velocity.enable_aggressive_bursts)
        self.assertEqual(train.rewards.knee_collapse_guard_l2.weight, KNEE_COLLAPSE_GUARD_L2_WEIGHT)
        self.assertEqual(train.rewards.knee_collapse_guard_l2.params["min_calf_rad"], KNEE_COLLAPSE_MIN_CALF_RAD)
        # 1:1 wheel margin compensation stays active in both train and play (both use Newton margin=0.01).
        self.assertEqual(
            train.sim.physics.solver_cfg.wheel_radius_compensation.radius_offset_m,
            WHEEL_RADIUS_MARGIN_COMPENSATION_M,
        )
        self.assertEqual(
            play.sim.physics.solver_cfg.wheel_radius_compensation.radius_offset_m,
            WHEEL_RADIUS_MARGIN_COMPENSATION_M,
        )

    def test_knee_collapse_guard_l2_unilateral_terrain_gating_and_mirror_invariance(self):
        from unittest.mock import patch
        from thunder_lab3.tasks.thunder.mdp import terms as mdp

        calf_names = ["fr_calf_joint", "fl_calf_joint", "rr_calf_joint", "rl_calf_joint"]
        q = torch.tensor([
            [1.96, -1.96, -1.96, 1.96],  # env 0: nominal POSE on flat -> 0
            [1.70, -2.35, -1.65, 2.50],  # env 1: safe crouch & over-extension on slope_down -> 0
            [1.96, -1.15, -1.96, 1.96],  # env 2: FL knee collapses by 0.50 rad on slope_down -> 0.25
            [1.15, -1.96, -1.96, 1.96],  # env 3: exact L/R mirror (FR collapses 0.50 rad) on slope_down -> 0.25
            [1.25, -1.25, -1.96, 1.96],  # env 4: both front knees collapse 0.40 rad on slope_up -> 2 * 0.16 = 0.32
            [0.50, -0.50, -0.50, 0.50],  # env 5: deep tuck on stairs_up -> 0 (gated off)
            [0.50, -0.50, -0.50, 0.50],  # env 6: deep tuck on stairs_down -> 0 (gated off)
            [1.96, -1.96, -1.15, 1.96],  # env 7: RR knee collapses 0.50 rad on flat -> 0.25
        ])
        terrains = [
            "flat",
            "hf_pyramid_slope",
            "hf_pyramid_slope",
            "hf_pyramid_slope",
            "hf_pyramid_slope_inv",
            "pyramid_stairs_inv",
            "pyramid_stairs",
            "flat",
        ]
        env = NS(scene={"robot": NS(joint_names=calf_names, data=NS(joint_pos=NS(torch=q)))})
        cfg = NS(name="robot", joint_ids=[0, 1, 2, 3])
        with patch.object(
            mdp,
            "_terrain_type_mask",
            side_effect=lambda _e, ts: torch.tensor([t in ts for t in terrains]),
        ):
            vals = mdp.knee_collapse_guard_l2(env, cfg, min_calf_rad=1.65)
        expected = torch.tensor([0.0, 0.0, 0.25, 0.25, 0.32, 0.0, 0.0, 0.25])
        torch.testing.assert_close(vals, expected, atol=1e-6, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
