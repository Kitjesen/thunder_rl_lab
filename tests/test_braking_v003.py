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
    KNEE_COLLAPSE_EXT_SIGNS,
    KNEE_COLLAPSE_GUARD_L2_WEIGHT,
    KNEE_COLLAPSE_MAX_FLEX_RAD,
    KNEE_COLLAPSE_MIN_CALF_RAD,
    LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S,
    LEG_JOINT_FRICTION_RANGE_NM,
    OBS_DELAY_MAX_STEPS,
    THUNDER_WHEEL_RADIUS_M,
    URDF_WHEEL_AXIS_SIGNS,
    WHEEL_JOINT_FRICTION_RANGE_NM,
    WHEEL_NO_LOAD_VELOCITY_RAD_S,
    WHEEL_NOMINAL_EFFORT_LIMIT_NM,
    WHEEL_RADIUS_MARGIN_COMPENSATION_M,
    WHEEL_SATURATION_EFFORT_NM,
    WHEEL_SLIP_L2_WEIGHT,
    ActionDelayBuffer,
    SharedActionDelaySchedule,
    clamp_wheel_velocity_target_back_emf,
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
        n = 600
        prev_cmd = torch.zeros(n, 3)
        prev_cmd[:, 0] = 2.5
        prev_cmd[:, 1] = 0.8
        prev_cmd[:, 2] = 1.2
        ranges = torch.tensor([[[-3.0, 3.0], [-1.0, 1.0], [-2.5, 2.5]]]).repeat(n, 1, 1)
        sampled = sample_aggressive_maneuver_commands(prev_cmd, ranges, pure_yaw_spin_prob=0.10)
        self.assertEqual(sampled.shape, (n, 3))
        self.assertTrue(((sampled >= ranges[:, :, 0]) & (sampled <= ranges[:, :, 1])).all())

        is_stop = (sampled.abs().sum(dim=1) == 0.0)
        is_rev = sampled[:, 0] < -1.0
        is_launch = (sampled[:, 0] > 2.2) & (sampled[:, 2].abs() <= 0.76)
        is_corner = (sampled[:, 0].abs() >= 1.6) & (sampled[:, 2] < -1.5)
        is_latrev = (sampled[:, 1] <= -0.65) & (sampled[:, 0].abs() <= 1.25)
        is_spin = (sampled[:, 0] == 0.0) & (sampled[:, 1] == 0.0) & (sampled[:, 2].abs() >= 0.6) & (sampled[:, 2].abs() <= 1.5001)
        self.assertGreater(int(is_stop.sum()), 110)
        self.assertGreater(int(is_rev.sum()), 100)
        self.assertGreater(int(is_launch.sum()), 45)
        self.assertGreater(int(is_corner.sum()), 60)
        self.assertGreater(int(is_latrev.sum()), 50)
        self.assertGreater(int(is_spin.sum()), 30)

    def test_shared_action_delay_schedule_keeps_legs_and_wheels_synchronized(self):
        torch.manual_seed(11)
        sched = SharedActionDelaySchedule(num_envs=32, max_delay_steps=2, device="cpu")
        leg_buf = ActionDelayBuffer(32, 12, 2, device="cpu", shared_lags=sched.lags)
        whl_buf = ActionDelayBuffer(32, 4, 2, device="cpu", shared_lags=sched.lags)
        self.assertTrue(torch.equal(leg_buf.lags, whl_buf.lags))
        before = sched.lags.clone()
        # Both action terms mark reset for the same subset; materialize resamples once.
        sched.mark_reset(torch.tensor([0, 3, 7]))
        sched.mark_reset(torch.tensor([0, 3, 7]))
        leg_buf.reset(torch.tensor([0, 3, 7]), resample_lag=False)
        whl_buf.reset(torch.tensor([0, 3, 7]), resample_lag=False)
        sched.materialize()
        self.assertTrue(torch.equal(leg_buf.lags, whl_buf.lags))
        keep = [i for i in range(32) if i not in (0, 3, 7)]
        self.assertTrue(torch.equal(sched.lags[keep], before[keep]))

    def test_wheel_back_emf_clamp_enforces_dc_motor_envelope_without_distorting_braking(self):
        kd = torch.full((4,), 1.0)
        eff = torch.tensor([17.0, 17.0, 12.75, 17.0])  # env 2 has 0.75x battery sag
        # Env 0: low speed (10 rad/s < corner 12.25 rad/s) -> full 17 Nm allowed, target untouched.
        # Env 1: high speed (30 rad/s), forward accel target 37.7 -> tau_max = 24*(1 - 30/42) = 6.857 -> v <= 36.857.
        # Env 2: high speed (30 rad/s) with 0.75x sag -> tau_max = 18*(1 - 30/42) = 5.143 -> v <= 35.143.
        # Env 3: high speed (30 rad/s), hard braking target -37.7 -> untouched (-37.7) so implicit solver brakes cleanly.
        v = torch.tensor([10.0, 30.0, 30.0, 30.0])
        target = torch.tensor([37.7, 37.7, 37.7, -37.7])
        clamped = clamp_wheel_velocity_target_back_emf(target, v, kd, eff)
        torch.testing.assert_close(clamped[0], torch.tensor(37.7), atol=1e-5, rtol=0.0)
        torch.testing.assert_close(clamped[1], torch.tensor(30.0 + 24.0 * (1.0 - 30.0 / 42.0)), atol=1e-5, rtol=0.0)
        torch.testing.assert_close(clamped[2], torch.tensor(30.0 + 18.0 * (1.0 - 30.0 / 42.0)), atol=1e-5, rtol=0.0)
        torch.testing.assert_close(clamped[3], torch.tensor(-37.7), atol=1e-5, rtol=0.0)

        # Overspeed (> 42 rad/s downhill coast): upper bound drops below current v -> regen back-EMF drag.
        overspeed = clamp_wheel_velocity_target_back_emf(
            torch.tensor([45.0]), torch.tensor([45.0]), torch.tensor([1.0]), torch.tensor([17.0])
        )
        self.assertLess(float(overspeed[0]), 45.0)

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

    def test_delayed_action_terms_share_lags_preserve_raw_obs_and_clamp_wheel_back_emf(self):
        from thunder_lab3.tasks.thunder.scene_cfg import (
            DelayedJointPositionActionCfg,
            DelayedJointVelocityActionCfg,
        )

        pos_cfg = DelayedJointPositionActionCfg(
            asset_name="robot",
            joint_names=["j0", "j1"],
            scale=0.5,
            use_default_offset=False,
            clip={".*": (-10.0, 10.0)},
            max_delay_steps=2,
        )
        vel_cfg = DelayedJointVelocityActionCfg(
            asset_name="robot",
            joint_names=["w0", "w1"],
            scale=5.0,
            use_default_offset=False,
            clip={".*": (-37.7, 37.7)},
            max_delay_steps=2,
            enable_back_emf_clip=True,
        )

        class _JointProxy:
            def __init__(self, idx):
                self.torch = idx

            def __len__(self):
                return len(self.torch)

        applied_vel = {}
        asset = NS(
            num_joints=4,
            find_joints=lambda names, preserve_order=True, as_proxy=True: (
                _JointProxy(torch.tensor([0, 1] if names[0] == "j0" else [2, 3])),
                list(names),
            ),
            data=NS(
                default_joint_pos=NS(torch=torch.zeros(2, 4)),
                default_joint_vel=NS(torch=torch.zeros(2, 4)),
                joint_vel=NS(torch=torch.tensor([[0.0, 0.0, 30.0, 30.0], [0.0, 0.0, 30.0, 30.0]])),
                joint_damping=NS(torch=torch.ones(2, 4)),
                joint_effort_limits=NS(torch=torch.tensor([[120.0, 120.0, 17.0, 17.0]] * 2)),
            ),
            set_joint_velocity_target_index=lambda **kw: applied_vel.update(kw),
        )
        env = NS(num_envs=2, device="cpu", scene={"robot": asset})
        pos_term = pos_cfg.class_type(pos_cfg, env)
        vel_term = vel_cfg.class_type(vel_cfg, env)
        self.assertTrue(torch.equal(pos_term._delay_buffer.lags, vel_term._delay_buffer.lags))
        pos_term._delay_buffer.set_lags(torch.tensor([0, 2]))
        self.assertTrue(torch.equal(vel_term._delay_buffer.lags, torch.tensor([0, 2])))

        a0 = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
        a1 = torch.tensor([[3.0, 3.0], [4.0, 4.0]])
        a2 = torch.tensor([[5.0, 5.0], [6.0, 6.0]])
        pos_term.process_actions(a0)
        pos_term.process_actions(a1)
        pos_term.process_actions(a2)
        # raw_actions retains latest policy output for obs['last_action'] consistency;
        # env 1 processed_actions lags 2 steps behind (0.5 * a0 = 1.0).
        torch.testing.assert_close(pos_term.raw_actions, a2)
        torch.testing.assert_close(pos_term.processed_actions[0], torch.tensor([2.5, 2.5]))
        torch.testing.assert_close(pos_term.processed_actions[1], torch.tensor([1.0, 1.0]))

        # Wheel velocity action applies RS02 back-EMF envelope in apply_actions() without altering processed_actions.
        vel_term.process_actions(torch.full((2, 2), 8.0))  # 8 * 5 = 40 -> clipped to 37.7
        torch.testing.assert_close(vel_term.processed_actions, torch.full((2, 2), 37.7))
        vel_term.apply_actions()
        expected_clamped = 30.0 + WHEEL_SATURATION_EFFORT_NM * (1.0 - 30.0 / WHEEL_NO_LOAD_VELOCITY_RAD_S)
        torch.testing.assert_close(applied_vel["target"], torch.full((2, 2), expected_clamped), atol=1e-5, rtol=0.0)

    def test_command_burst_resampling_only_activates_off_stairs_after_warmup_iter(self):
        from tests.test_commands import fixture

        cfg = fixture()[2]
        cfg.enable_aggressive_bursts = True
        cfg.aggressive_burst_prob = 1.0
        cfg.aggressive_burst_min_speed_iter = 100.0
        cfg.stair_transient_burst_prob = 0.0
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
            actuator_velocity_limit=torch.full((2, 2), LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S),
            _vel_at_effort_lim=torch.full((2, 2), 2.0 * LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S),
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
        # Non-degenerate range: effort limit and saturation effort must share the exact same scale multiplier
        torch.manual_seed(99)
        term(env, torch.tensor([0, 1]), asset_cfg, (0.85, 1.10))
        torch.testing.assert_close(
            explicit_act.actuator_effort_limit / 120.0,
            explicit_act._saturation_effort / 120.0,
            atol=1e-6,
            rtol=0.0,
        )

    def test_train_enables_synced_obs_delay_and_playback_disables_all_delays_and_bursts(self):
        from unittest.mock import patch
        from thunder_lab3.tasks.thunder.env_cfg import ThunderFreshEnvCfg, ThunderFreshPlayEnvCfg

        captured_robot_kwargs = []

        def _capture_robot(**kwargs):
            captured_robot_kwargs.append(kwargs)
            return None

        with patch("thunder_lab3.tasks.thunder.env_cfg.robot_cfg", side_effect=_capture_robot):
            with patch.dict("os.environ", {"NEWPOSE_URDF": str(packaged_urdf())}):
                train = ThunderFreshEnvCfg()
                play = ThunderFreshPlayEnvCfg()
        # Separate ObservationManager DelayBuffers stay at 0; shared sensor-only delay is passed via params.
        self.assertEqual(train.observations.policy.frame.delay_min_lag, 0)
        self.assertEqual(train.observations.policy.frame.delay_max_lag, 0)
        self.assertEqual(train.observations.single_obs.frame.delay_min_lag, 0)
        self.assertEqual(train.observations.single_obs.frame.delay_max_lag, 0)
        self.assertEqual(train.observations.policy.frame.params["max_delay_steps"], OBS_DELAY_MAX_STEPS)
        self.assertEqual(train.observations.single_obs.frame.params["max_delay_steps"], OBS_DELAY_MAX_STEPS)
        self.assertEqual(train.actions.joint_pos.max_delay_steps, ACTION_DELAY_MAX_STEPS)
        self.assertEqual(train.actions.joint_vel.max_delay_steps, ACTION_DELAY_MAX_STEPS)
        self.assertTrue(train.actions.joint_vel.enable_back_emf_clip)
        self.assertTrue(train.commands.base_velocity.enable_aggressive_bursts)
        # super().__post_init__() calls legacy robot_cfg() first; ThunderFreshEnvCfg overrides with RS04 15.0 rad/s.
        self.assertEqual(captured_robot_kwargs[1]["leg_velocity_limit"], LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S)
        self.assertEqual(captured_robot_kwargs[-1]["leg_velocity_limit"], LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S)

        self.assertEqual(play.observations.policy.frame.delay_min_lag, 0)
        self.assertEqual(play.observations.policy.frame.delay_max_lag, 0)
        self.assertEqual(play.observations.single_obs.frame.delay_min_lag, 0)
        self.assertEqual(play.observations.single_obs.frame.delay_max_lag, 0)
        self.assertEqual(play.observations.policy.frame.params["max_delay_steps"], 0)
        self.assertEqual(play.observations.single_obs.frame.params["max_delay_steps"], 0)
        self.assertEqual(play.actions.joint_pos.max_delay_steps, 0)
        self.assertEqual(play.actions.joint_vel.max_delay_steps, 0)
        self.assertTrue(play.actions.joint_vel.enable_back_emf_clip)
        self.assertFalse(play.commands.base_velocity.enable_aggressive_bursts)
        for removed in ("knee_collapse_guard_l2", "braking_pitch_roll_rate_l2", "wheel_action_rate_l2"):
            self.assertFalse(hasattr(train.rewards, removed), removed)
        self.assertTrue(hasattr(train.rewards, "wheel_slip_and_overspin_l2"))
        self.assertIsNone(play.events.randomize_leg_joint_friction)
        self.assertIsNone(play.events.randomize_wheel_joint_friction)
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
        default_calves = torch.tensor([[1.76, -1.76, -4.44, 4.44]])
        # All-elbow POSE: FR:+1.76, FL:-1.76, RR:-4.44, RL:+4.44; ext_signs = (+1, -1, +1, -1).
        # Max safe flexion = 0.31 rad -> floor is FR>=1.45, FL<=-1.45, RR>=-4.75, RL<=+4.75.
        q = torch.tensor([
            [1.76, -1.76, -4.44, 4.44],  # env 0: nominal all-elbow POSE on flat -> 0
            [1.50, -2.10, -4.70, 4.00],  # env 1: safe crouch (<0.31) & extension on slope_down -> 0
            [1.76, -0.95, -4.44, 4.44],  # env 2: FL collapses 0.50 rad past 0.31 margin -> 0.25
            [0.95, -1.76, -4.44, 4.44],  # env 3: exact L/R mirror (FR collapses 0.50 rad past margin) -> 0.25
            [1.05, -1.05, -4.44, 4.44],  # env 4: both front knees collapse 0.40 rad past margin -> 2 * 0.16 = 0.32
            [0.50, -0.50, -5.50, 5.50],  # env 5: deep tuck on stairs_up -> 0 (gated off)
            [0.50, -0.50, -5.50, 5.50],  # env 6: deep tuck on stairs_down -> 0 (gated off)
            [1.76, -1.76, -5.25, 4.44],  # env 7: RR collapses 0.50 rad past -4.75 on flat -> 0.25
            [1.76, -1.76, -4.44, 5.25],  # env 8: exact L/R mirror (RL collapses 0.50 rad past +4.75) -> 0.25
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
            "flat",
        ]
        env = NS(scene={"robot": NS(
            joint_names=calf_names,
            data=NS(joint_pos=NS(torch=q), default_joint_pos=NS(torch=default_calves.expand_as(q))),
        )})
        cfg = NS(name="robot", joint_ids=[0, 1, 2, 3])
        with patch.object(
            mdp,
            "_terrain_type_mask",
            side_effect=lambda _e, ts: torch.tensor([t in ts for t in terrains]),
        ):
            vals = mdp.knee_collapse_guard_l2(env, cfg, max_flex_rad=0.31)
        expected = torch.tensor([0.0, 0.0, 0.25, 0.25, 0.32, 0.0, 0.0, 0.25, 0.25])
        torch.testing.assert_close(vals, expected, atol=1e-6, rtol=0.0)

        # Clamped at max_penalty=4.0 and gated to 0 when inverted (prevents fallen-robot vloss spikes).
        q_ext = torch.tensor([[0.0, 0.0, -6.20, 6.20], [0.0, 0.0, -6.20, 6.20]])  # 4 collapsed legs -> clamp 4.0
        g_ext = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 0.2]])  # env 0 upright (1.0), env 1 inverted (0.0)
        env_ext = NS(scene={"robot": NS(joint_names=calf_names, data=NS(
            joint_pos=NS(torch=q_ext),
            default_joint_pos=NS(torch=default_calves.expand_as(q_ext)),
            projected_gravity_b=NS(torch=g_ext)))})
        with patch.object(mdp, "_terrain_type_mask", return_value=torch.tensor([True, True])):
            ext_vals = mdp.knee_collapse_guard_l2(env_ext, cfg, max_flex_rad=0.31, max_penalty=4.0)
        torch.testing.assert_close(ext_vals, torch.tensor([4.0, 0.0]), atol=1e-6, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
