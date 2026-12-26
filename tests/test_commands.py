"""Run the real pinned Go2 sampler against a CPU scene and current-tile lookup.

These tests exercise manager reset/compute and command budgets, not simulation
stability or learned performance; those require the native Newton probe.
"""

from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from isaaclab.managers import CurriculumTermCfg
from go2_rl_lab.cmd_utils import rl_gym_cmd as upstream
from go2_rl_lab.tasks.mixed.env_cfg import CommandsCfg as Go2CommandsCfg
from thunder_lab3.tasks.thunder.commands import (
    TERRAIN_COMMAND_OVERRIDES,
    TERRAIN_COMMAND_SOURCE,
    ThunderRLGymVelocityCommand,
    ThunderRLGymVelocityCommandCfg,
    ThunderTerrainLevels,
    curriculum_progress,
    thunder_gradual_reward_weight_modification,
)
from thunder_lab3.tasks.thunder.config import (
    FRESH_COMMAND_RANGE_CURRICULUM,
    FRESH_INIT_COMMAND_RANGES,
    STAIR_COMMAND_RANGES,
    STAIR_COMMAND_RESAMPLING_TIME_S,
)


class Scene(dict):
    pass


def fixture(terrain_names=("flat",), *, counter=0, cfg=None):
    names = tuple(TERRAIN_COMMAND_SOURCE)
    n_cols = len(names)
    n = len(terrain_names)
    positions = torch.zeros(n, 3)
    y0 = -4.0 * (n_cols - 1)
    positions[:, 1] = torch.tensor([y0 + 8.0 * names.index(name) for name in terrain_names])
    robot = NS(data=NS(root_pos_w=NS(torch=positions),
        root_quat_w=NS(torch=torch.tensor([[0., 0., 0., 1.]]).repeat(n, 1)),
        projected_gravity_b=NS(torch=torch.tensor([[0., 0., -1.]]).repeat(n, 1))))
    scene = Scene(robot=robot)
    scene.env_origins = positions.clone()
    scene.terrain = NS(cfg=NS(terrain_type="generator", terrain_generator=NS(
        curriculum=True, num_rows=1, num_cols=n_cols, size=(8., 8.),
        sub_terrains={name: NS(proportion=1.0 / n_cols) for name in names})))
    env = NS(num_envs=n, device="cpu", scene=scene, common_step_counter=counter,
        step_dt=.02, max_episode_length=1000, max_episode_length_s=20.,
        episode_length_buf=torch.zeros(n, dtype=torch.long),
        sim=NS(vis_marker_registry=NS(clear_debug_vis_callback=lambda _: None)))
    cfg = cfg if cfg is not None else ThunderRLGymVelocityCommandCfg(debug_vis=False)
    term = ThunderRLGymVelocityCommand(cfg, env)
    return term, env, cfg


def differing_terrain_caps_cfg():
    """Exercise budget correctness when flat-ground commands exceed stair limits."""
    cfg = ThunderRLGymVelocityCommandCfg(debug_vis=False)
    cfg.ranges = upstream.RLGymVelCommandCfg.Ranges(
        lin_vel_x=(-2., 2.), lin_vel_y=(-1., 1.), ang_vel_yaw=(-3., 3.))
    cfg.command_range_curriculum = []
    source = upstream.RLGymVelCommandCfg().terrain_max_command_ranges
    cfg.terrain_max_command_ranges = {
        terrain: deepcopy(source[original]) for terrain, original in TERRAIN_COMMAND_SOURCE.items()}
    return cfg


class CommandTests(unittest.TestCase):
    def test_official_mechanism_full_curriculum_and_terrain_caps(self):
        cfg = ThunderRLGymVelocityCommandCfg()
        official = upstream.RLGymVelCommandCfg()
        self.assertTrue(issubclass(cfg.class_type, upstream.RLGymVelCommand))
        for name in ("zero_command_curriculum", "limit_vel_prob", "command_clip_rules",
                     "limit_ang_vel_at_zero_command_prob", "resampling_time", "num_steps_per_iter",
                     "dynamic_resample_commands", "limit_vel_invert_when_continuous"):
            self.assertEqual(getattr(cfg, name), getattr(official, name))
        self.assertEqual(cfg.command_range_curriculum, FRESH_COMMAND_RANGE_CURRICULUM)
        self.assertEqual((cfg.ranges.lin_vel_x, cfg.ranges.lin_vel_y, cfg.ranges.ang_vel_yaw),
                         (FRESH_INIT_COMMAND_RANGES["lin_vel_x"], FRESH_INIT_COMMAND_RANGES["lin_vel_y"],
                          FRESH_INIT_COMMAND_RANGES["ang_vel_yaw"]))
        self.assertEqual(cfg.limit_vel_curriculum, Go2CommandsCfg().base_velocity.limit_vel_curriculum)
        self.assertEqual(set(cfg.terrain_max_command_ranges), set(TERRAIN_COMMAND_SOURCE))
        self.assertEqual(TERRAIN_COMMAND_SOURCE["random_rough"], "rough_slope")
        self.assertEqual(cfg.terrain_max_command_ranges["random_rough"], {
            "lin_vel_x": (-1.5, 1.5), "lin_vel_y": (-1., 1.), "ang_vel_yaw": (-1.5, 1.5)})
        self.assertFalse(hasattr(cfg, "rel_pure_lateral_envs"))
        self.assertFalse(hasattr(cfg, "rel_pure_yaw_envs"))
        self.assertIs(ThunderRLGymVelocityCommand._apply_terrain_command_limits,
                      upstream.RLGymVelCommand._apply_terrain_command_limits)
        self.assertEqual(cfg.stair_resampling_time, STAIR_COMMAND_RESAMPLING_TIME_S)
        for terrain, original in TERRAIN_COMMAND_SOURCE.items():
            expected = TERRAIN_COMMAND_OVERRIDES.get(terrain, official.terrain_max_command_ranges[original])
            self.assertEqual(cfg.terrain_max_command_ranges[terrain], expected)

    def test_exact_iteration_boundary_and_resume_do_not_mutate_declarative_cfg(self):
        cfg = ThunderRLGymVelocityCommandCfg(debug_vis=False)
        original = deepcopy(cfg.to_dict())
        term, env, _ = fixture(cfg=cfg)
        stages = [(0, (-.6, .8), (-.5, .5), (-1., 1.)),
                  (1500, (-1., 1.2), (-.8, .8), (-1.5, 1.5)),
                  (4000, (-1.5, 2.), (-1., 1.), (-2., 2.)),
                  (7000, (-2., 2.5), (-1., 1.), (-2., 2.))]
        # Exact milestone bounds plus linear midpoints in monotonic iteration order.
        checkpoints = sorted(
            [(it, 0, bounds) for it, *bounds in stages]
            + [
                (750, 0, ((-.8, 1.0), (-.65, .65), (-1.25, 1.25))),
                (2750, 0, ((-1.25, 1.6), (-.9, .9), (-1.75, 1.75))),
            ],
            key=lambda item: (item[0], item[1]),
        )
        for iteration, remainder, expected in checkpoints:
            env.common_step_counter = iteration * 24 + remainder
            term.reset()
            for axis, want in zip(("lin_vel_x", "lin_vel_y", "ang_vel_yaw"), expected):
                self.assertAlmostEqual(term.command_ranges[axis][0], want[0], places=6)
                self.assertAlmostEqual(term.command_ranges[axis][1], want[1], places=6)
            self.assertEqual(term.limit_vel["lin_vel_y"], [0] if iteration >= 25000 else [-1, 1])
        self.assertEqual(cfg.to_dict(), original)
        for iteration, *expected in stages[1:]:
            resumed, resume_env, _ = fixture(cfg=cfg)
            # Mirrors restore_course: construct first, restore counter, then reset.
            resume_env.common_step_counter = iteration * 24
            resumed.reset()
            for axis, want in zip(("lin_vel_x", "lin_vel_y", "ang_vel_yaw"), expected):
                self.assertAlmostEqual(resumed.command_ranges[axis][0], want[0], places=6)
                self.assertAlmostEqual(resumed.command_ranges[axis][1], want[1], places=6)
            self.assertEqual(resumed.limit_vel["lin_vel_y"], [0] if iteration >= 25000 else [-1, 1])
            self.assertEqual(resumed.zero_command_prob, .1)
        self.assertEqual(cfg.to_dict(), original)

    def test_current_tile_clips_stairs_then_restores_saved_flat_request(self):
        names = tuple(TERRAIN_COMMAND_SOURCE)
        y0 = -4.0 * (len(names) - 1)
        y_flat = y0 + 8.0 * names.index("flat")
        y_stairs_up = y0 + 8.0 * names.index("pyramid_stairs_inv")
        term, env, _ = fixture(counter=5000 * 24, cfg=differing_terrain_caps_cfg())
        term.reset()
        for direction in (-1., 1.):
            request = torch.tensor([[1.8, -.8, 1.4]]) * direction
            term._requested_velocity_command_b[:] = request
            term._update_command()
            torch.testing.assert_close(term.command, request)
            env.scene["robot"].data.root_pos_w.torch[:, 1] = y_stairs_up  # inverted pyramid: upstairs
            term._update_command()
            torch.testing.assert_close(term.command, torch.tensor([[1., -.8, 1.4]]) * direction)
            torch.testing.assert_close(term._requested_velocity_command_b, request)
            env.scene["robot"].data.root_pos_w.torch[:, 1] = y_flat
            term._update_command()
            torch.testing.assert_close(term.command, request)

    def test_stairs_preserve_zero_command(self):
        term, _, _ = fixture(("pyramid_stairs", "pyramid_stairs_inv"))
        term.reset()
        term._requested_velocity_command_b[:] = 0.
        term._update_command()
        torch.testing.assert_close(term.command, torch.zeros(2, 3))

    def test_all_eight_terrains_stay_within_cap_through_training(self):
        torch.manual_seed(42)
        term, env, _ = fixture(tuple(TERRAIN_COMMAND_SOURCE) * 16)
        stair = torch.tensor([name.startswith("pyramid_stairs") for name in tuple(TERRAIN_COMMAND_SOURCE) * 16])
        for iteration in (0, 750, 1500, 4999, 5000, 15000, 19999, 25000, 35000, 45000):
            env.common_step_counter = iteration * 24
            term.reset()
            env.episode_length_buf[:] = 1
            env.common_step_counter += 1
            term.compute(env.step_dt)
            self.assertTrue(bool(torch.isfinite(term.command).all()))
            self.assertTrue(bool((term.command >= term._env_command_ranges[:, :, 0]).all()))
            self.assertTrue(bool((term.command <= term._env_command_ranges[:, :, 1]).all()))
            self.assertTrue(bool((term.command[stair, 0] < 0.).any()))
            self.assertTrue(bool((term.command[stair, 1].abs() > .2).any()))
            self.assertTrue(bool((term.command[stair, 2].abs() > .2).any()))

    def test_final_caps_and_ordered_high_speed_coupling(self):
        names = tuple(TERRAIN_COMMAND_SOURCE)
        n_t = len(names)
        term, _, cfg = fixture(names * 2, counter=45000 * 24)
        term.reset()
        term._requested_velocity_command_b[:n_t] = 100.
        term._requested_velocity_command_b[n_t:] = -100.
        term._update_command()
        upper_rows, lower_rows = [], []
        final_ranges = term.command_ranges
        for name in names:
            r = cfg.terrain_max_command_ranges[name]
            vx_lo = max(float(r["lin_vel_x"][0]), float(final_ranges["lin_vel_x"][0]))
            vx_hi = min(float(r["lin_vel_x"][1]), float(final_ranges["lin_vel_x"][1]))
            vy_lo = max(float(r["lin_vel_y"][0]), float(final_ranges["lin_vel_y"][0]))
            vy_hi = min(float(r["lin_vel_y"][1]), float(final_ranges["lin_vel_y"][1]))
            wz_lo = max(float(r["ang_vel_yaw"][0]), float(final_ranges["ang_vel_yaw"][0]))
            wz_hi = min(float(r["ang_vel_yaw"][1]), float(final_ranges["ang_vel_yaw"][1]))
            # High-speed coupling rule: |vx| > 2.0 clips |vy| <= 0.5 and |wz| <= 1.0.
            u_vy = min(vy_hi, 0.5) if abs(vx_hi) > 2.0 else vy_hi
            u_wz = min(wz_hi, 1.0) if abs(vx_hi) > 2.0 else wz_hi
            l_vy = max(vy_lo, -0.5) if abs(vx_lo) > 2.0 else vy_lo
            l_wz = max(wz_lo, -1.0) if abs(vx_lo) > 2.0 else wz_lo
            upper_rows.append([vx_hi, u_vy, u_wz])
            lower_rows.append([vx_lo, l_vy, l_wz])
        upper = torch.tensor(upper_rows, dtype=torch.float32)
        lower = torch.tensor(lower_rows, dtype=torch.float32)
        torch.testing.assert_close(term.command, torch.cat((upper, lower)))
        flat, _, _ = fixture(("flat",) * 4, counter=45000 * 24)
        flat.reset()
        flat._requested_velocity_command_b[:] = torch.tensor(
            [[2., 1., 2.], [2.0001, 1., 2.], [-2.0, -1., -2.], [1.8, .8, 2.]])
        flat._update_command()
        torch.testing.assert_close(flat.command, torch.tensor(
            [[2., 1., 2.], [2.0001, .5, 1.], [-2.0, -1., -2.], [1.8, .8, 2.]]))

    def test_applied_budget_counts_once_and_partial_reset_clears_only_selected(self):
        term, env, _ = fixture(("flat", "pyramid_stairs_inv"), counter=5000 * 24,
                               cfg=differing_terrain_caps_cfg())
        term.reset()
        torch.testing.assert_close(term.commands_xy_accumulation, torch.zeros(2, 2))
        term._requested_velocity_command_b[:] = torch.tensor([1.8, .8, 1.4])
        term._update_command()
        env.episode_length_buf[:] = 1
        env.common_step_counter += 1
        term.compute(env.step_dt)
        term.accumulate(None)
        # Integrate the clipped stair command, not the faster requested flat one.
        expected_xy = torch.tensor([[1.8, .8], [1., .8]]) * .02
        torch.testing.assert_close(term.commands_xy_accumulation * 5., expected_xy)
        torch.testing.assert_close(term.travel_expected, expected_xy.norm(dim=1))
        second_budget = term.commands_xy_accumulation[1].clone()
        term.reset([0])
        torch.testing.assert_close(term.commands_xy_accumulation[0], torch.zeros(2))
        torch.testing.assert_close(term.commands_xy_accumulation[1], second_budget)
        self.assertEqual(term.travel_expected[0].item(), 0.)
        self.assertAlmostEqual(term.travel_expected[1].item(), expected_xy[1].norm().item())

    def test_dynamic_sampling_uses_elapsed_applied_displacement(self):
        term, env, _ = fixture(("pyramid_stairs_inv",), counter=5000 * 24)
        term.reset()
        env.episode_length_buf[:] = 500
        term.commands_xy_accumulation[:] = torch.tensor([.4, 0.])  # 2 commanded metres already elapsed
        with patch.object(upstream, "_sample_disjoint_intervals", wraps=upstream._sample_disjoint_intervals) as sample:
            term._resample([0])
        lower_bound = sample.call_args_list[0].args[1]
        torch.testing.assert_close(lower_bound, torch.tensor([3. / (501 * .02)]))
        torch.testing.assert_close(term.commands_xy_accumulation, torch.tensor([[.4, 0.]]))

    def test_episode_reset_samples_against_full_horizon_before_lab_clears_buffer(self):
        term, env, _ = fixture(("flat", "pyramid_stairs_inv"), counter=5000 * 24)
        env.episode_length_buf[:] = torch.tensor([1000, 400])
        with patch.object(upstream, "_sample_disjoint_intervals", wraps=upstream._sample_disjoint_intervals) as sample:
            term.reset([0])
        torch.testing.assert_close(sample.call_args_list[0].args[1], torch.tensor([5. / (1001 * .02)]))
        # Preserve the framework's ordering and do not touch unselected episodes.
        self.assertEqual(env.episode_length_buf.tolist(), [1000, 400])

    def test_standing_time_reserves_motion_at_the_effective_stair_cap(self):
        cfg = differing_terrain_caps_cfg()
        cfg.enable_aggressive_bursts = False
        term, env, _ = fixture(("flat", "pyramid_stairs_inv"), counter=5000 * 24, cfg=cfg)
        term.reset()
        env.episode_length_buf[:] = 700
        term.commands_xy_accumulation[:] = torch.tensor([.4, 0.])
        # .25 selects zero mode after the .20 boundary region, but not its .20 yaw addition.
        with patch.object(upstream.torch, "rand", side_effect=lambda n, device=None: torch.full((n,), .25, device=device)):
            term._resample([0, 1])
        torch.testing.assert_close(term.command, torch.zeros(2, 3))
        # 6 s left, 3 m command budget left: flat reserves 3/1.6, stairs 3/.8.
        torch.testing.assert_close(term.time_left, torch.tensor([4.125, 2.25]))
        self.assertEqual(term.max_lin_vel, 2.)

    def test_terminal_stair_crossing_promotes_forward_reverse_and_lateral(self):
        for counter in (4999 * 24 + 23, 5000 * 24):
            term, env, _ = fixture(("pyramid_stairs_inv",) * 4, counter=counter)
            term.reset()
            terrain = env.scene.terrain
            terrain.terrain_types = torch.full((4,), 2, dtype=torch.long)
            terrain.terrain_levels = torch.full((4,), 3, dtype=torch.long)
            decisions = []

            def update_origins(ids, up, down):
                decisions.append((up.clone(), down.clone()))
                terrain.terrain_levels[ids] += up.long() - down.long()

            terrain.update_env_origins = update_origins
            env.command_manager = NS(get_term=lambda _: term)
            course = ThunderTerrainLevels(CurriculumTermCfg(func=ThunderTerrainLevels), env)
            directions = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [1., 0.]])
            term._requested_velocity_command_b[:, :2] = directions
            term._requested_velocity_command_b[:, 2] = 0.
            term._update_command()
            term.commands_xy_accumulation[:] = directions * .8
            before_budget = term.commands_xy_accumulation.clone()
            # Previous frame was exactly on the 4 m boundary. The reset happens
            # on the next frame, before CommandTerm.compute can record 4.01 m.
            term.max_move_distance[:] = torch.tensor([4., 4., 4., .1])
            env.scene["robot"].data.root_pos_w.torch[:, :2] += (
                directions * torch.tensor([[4.01], [4.01], [4.01], [.1]]))
            env.episode_length_buf[:] = 1000
            env.common_step_counter += 1
            result = course(env, torch.arange(4))
            self.assertEqual(decisions[-1][0].tolist(), [True, True, True, False])
            self.assertEqual(decisions[-1][1].tolist(), [False, False, False, True])
            self.assertEqual(terrain.terrain_levels.tolist(), [4, 4, 4, 2])
            self.assertEqual(result["pyramid_stairs_inv/max_level_reached"].item(), 4.)
            for key in ("l9_ratio", "l7_plus_ratio", "up_rate", "down_rate"):
                self.assertIn(f"pyramid_stairs_inv/{key}", result)
            self.assertAlmostEqual(result["pyramid_stairs_inv/up_rate"].item(), 0.75, places=6)
            self.assertAlmostEqual(result["pyramid_stairs_inv/down_rate"].item(), 0.25, places=6)
            torch.testing.assert_close(term.commands_xy_accumulation,
                before_budget + term.command[:, :2] * (.02 / 5.))

    def test_early_termination_blocks_promotion_and_yaw_curve_avoids_false_demotion(self):
        term, env, _ = fixture(("pyramid_stairs_inv",) * 3, counter=5000 * 24)
        env.scene["robot"].data.root_lin_vel_b = NS(torch=torch.tensor([[1., 0., 0.], [1., 0., 0.], [0.1, 0., 0.]]))
        term.reset()
        terrain = env.scene.terrain
        terrain.terrain_types = torch.full((3,), 2, dtype=torch.long)
        terrain.terrain_levels = torch.full((3,), 5, dtype=torch.long)
        decisions = []
        terrain.update_env_origins = lambda ids, up, down: decisions.append((up.clone(), down.clone()))
        env.command_manager = NS(get_term=lambda _: term)
        # Env 0: terminated early even though max_move_distance > 4 m -> must demote, NOT promote.
        # Env 1: followed curved yaw path (projected 4.0 / commanded 5.0 >= 50%), net radial 1.5 m -> hold level.
        # Env 2: genuinely stalled (projected 0.5 / commanded 5.0 < 50%) -> demote.
        env.reset_terminated = torch.tensor([True, False, False])
        course = ThunderTerrainLevels(CurriculumTermCfg(func=ThunderTerrainLevels), env)
        term._requested_velocity_command_b[:] = torch.tensor([[1., 0., 0.], [1., 0., 1.], [1., 0., 0.]])
        term._update_command()
        term.max_move_distance[:] = torch.tensor([4.5, 1.5, 0.5])
        term.projected_move_distance[:] = torch.tensor([4.5, 4.0, 0.5])
        term.commanded_move_distance[:] = torch.tensor([5.0, 5.0, 5.0])
        env.episode_length_buf[:] = 250
        env.common_step_counter += 1
        course(env, torch.arange(3))
        self.assertEqual(decisions[-1][0].tolist(), [False, False, False])
        self.assertEqual(decisions[-1][1].tolist(), [True, False, True])

    def test_stair_moving_commands_hold_longer_without_changing_flat_or_standing(self):
        cfg = ThunderRLGymVelocityCommandCfg(debug_vis=False)
        cfg.enable_aggressive_bursts = False
        term, env, _ = fixture(("flat", "pyramid_stairs", "pyramid_stairs_inv"), counter=5000 * 24, cfg=cfg)
        # .95 bypasses limit_vel (.20) and zero_command (.10), producing normal moving commands.
        with patch.object(upstream.torch, "rand", side_effect=lambda n, device=None: torch.full((n,), .95, device=device)):
            term._resample([0, 1, 2])
        self.assertAlmostEqual(float(term.time_left[0]), 5.0, places=6)
        self.assertAlmostEqual(float(term.time_left[1]), STAIR_COMMAND_RESAMPLING_TIME_S, places=6)
        self.assertAlmostEqual(float(term.time_left[2]), STAIR_COMMAND_RESAMPLING_TIME_S, places=6)
        # Standing / zero command must keep upstream budget reservation (<= 5.0 s).
        env.episode_length_buf[:] = 700
        term.commands_xy_accumulation[:] = torch.tensor([.6, 0.])
        with patch.object(upstream.torch, "rand", side_effect=lambda n, device=None: torch.full((n,), .25, device=device)):
            term._resample([0, 1, 2])
        torch.testing.assert_close(term.command, torch.zeros(3, 3))
        self.assertLessEqual(float(term.time_left.max()), 5.0)

    def test_warmstart_curriculum_schedule_catchup_and_mature_rewards(self):
        cfg = ThunderRLGymVelocityCommandCfg(debug_vis=False)
        term, env, _ = fixture(("flat",), counter=0, cfg=cfg)
        self.assertEqual(curriculum_progress(env, 24), (0.0, 0.0))

        # Mature warmstart schedule: 20507 prior updates, speed starting at 3502 with 5x catch-up
        env._thunder_curriculum_schedule = {
            "prior_updates": 20507,
            "speed_start_iter": 3502.0,
            "speed_catchup_rate": 5.0,
        }
        term.reset()
        # 3502 in [1500, 4000] -> 1.2 + (2002 / 2500) * 0.8 = 1.84064
        self.assertAlmostEqual(term.command_ranges["lin_vel_x"][1], 1.84064, places=4)
        self.assertEqual(term.limit_vel["lin_vel_y"], [-1, 1])
        self.assertAlmostEqual(term.zero_command_prob, 0.1, places=6)

        # Reward schedules read cumulative iteration -> immediately reach final weights at iter 0
        weights = {
            "lin_vel_z_l2": NS(weight=-2.0),
            "cropped_ground_height": NS(weight=-1.0),
            "undesired_contacts": NS(weight=-1.0),
        }
        env.reward_manager = NS(
            get_term_cfg=lambda name: weights[name],
            set_term_cfg=lambda name, c: weights.update({name: c}),
        )
        self.assertEqual(thunder_gradual_reward_weight_modification(env, None, "lin_vel_z_l2", -2.0, 0.0, 0, 1000), 0.0)
        self.assertEqual(thunder_gradual_reward_weight_modification(env, None, "cropped_ground_height", -1.0, -10.0, 0, 5000), -10.0)
        self.assertEqual(thunder_gradual_reward_weight_modification(env, None, "undesired_contacts", -1.0, -2.0, 0, 5000), -2.0)

        # Smooth catch-up progression and limit_vel switch at effective iter 25000 (local 4493)
        for local_iter, want_eff, want_vx, want_vy_lim in (
            (250, 5002.0, 2.0 + (1002.0 / 3000.0) * 0.5, [-1, 1]),
            (3401, 23908.0, 2.5, [-1, 1]),
            (4493, 25000.0, 2.5, [0]),
        ):
            env.common_step_counter = local_iter * 24
            term.reset()
            cum, spd = curriculum_progress(env, 24)
            self.assertAlmostEqual(cum, 20507.0 + local_iter, places=6)
            self.assertAlmostEqual(spd, want_eff, places=6)
            self.assertAlmostEqual(term.command_ranges["lin_vel_x"][1], want_vx, places=4)
            self.assertEqual(term.limit_vel["lin_vel_y"], want_vy_lim)

        env.episode_length_buf[:] = 1
        env.common_step_counter += 1
        term.compute(env.step_dt)
        self.assertAlmostEqual(float(term.metrics["speed_curriculum_iter"][0]), 25000.0 + 1.0 / 24.0, places=2)
        self.assertAlmostEqual(float(term.metrics["cumulative_updates"][0]), 25000.0 + 1.0 / 24.0, places=2)

    def test_v060_upstairs_forward_start_and_disruptive_burst_demote_exemption(self):
        torch.manual_seed(123)
        cfg = ThunderRLGymVelocityCommandCfg(debug_vis=False)
        cfg.stair_transient_burst_prob = 0.0
        term, env, _ = fixture(("pyramid_stairs_inv",) * 32 + ("pyramid_stairs",) * 32, counter=5000 * 24, cfg=cfg)
        names = list(TERRAIN_COMMAND_SOURCE)
        env.scene.terrain.terrain_types = torch.tensor(
            [names.index("pyramid_stairs_inv")] * 32 + [names.index("pyramid_stairs")] * 32, dtype=torch.long
        )
        term.reset()
        # Upstairs reset resamples never assign backward pit-start commands (vx >= 0),
        # while downstairs preserves full bidirectional (-0.75, 0.85) sampling.
        self.assertTrue(bool((term.command[:32, 0] >= -1.0e-6).all()))
        self.assertTrue(bool((term.command[32:, 0] < -0.15).any()))
        self.assertTrue(bool((term.command[32:, 0] > 0.15).any()))

        # Burst-exempt stalled episode holds level, while terminated burst episode still demotes!
        term2, env2, _ = fixture(("pyramid_stairs_inv",) * 3, counter=5000 * 24)
        env2.scene["robot"].data.root_lin_vel_b = NS(torch=torch.zeros(3, 3))
        term2.reset()
        terrain = env2.scene.terrain
        terrain.terrain_types = torch.full((3,), list(TERRAIN_COMMAND_SOURCE).index("pyramid_stairs_inv"), dtype=torch.long)
        terrain.terrain_levels = torch.full((3,), 9, dtype=torch.long)
        decisions = []
        terrain.update_env_origins = lambda ids, up, down: decisions.append((up.clone(), down.clone()))
        env2.command_manager = NS(get_term=lambda _: term2)
        course = ThunderTerrainLevels(CurriculumTermCfg(func=ThunderTerrainLevels), env2)
        term2._requested_velocity_command_b[:] = torch.tensor([[0.6, 0.0, 0.0]] * 3)
        term2._update_command()
        term2.max_move_distance[:] = torch.tensor([1.0, 1.0, 1.0])
        term2.projected_move_distance[:] = torch.tensor([0.5, 0.5, 0.5])
        term2.commanded_move_distance[:] = torch.tensor([5.0, 5.0, 5.0])
        # Env 0: normal stall -> demotes; Env 1: mid-stair burst stall -> holds L9!; Env 2: mid-stair burst + fell -> demotes!
        term2.had_disruptive_burst[:] = torch.tensor([False, True, True])
        env2.reset_terminated = torch.tensor([False, False, True])
        env2.episode_length_buf[:] = 250
        env2.common_step_counter += 1
        course(env2, torch.arange(3))
        self.assertEqual(decisions[-1][0].tolist(), [False, False, False])
        self.assertEqual(decisions[-1][1].tolist(), [True, False, True])

    def test_v061_controlled_reverse_climb_on_low_levels_only(self):
        torch.manual_seed(42)
        cfg = ThunderRLGymVelocityCommandCfg(debug_vis=False)
        cfg.stair_transient_burst_prob = 0.0
        n_lo, n_hi = 180, 64
        term, env, _ = fixture(("pyramid_stairs_inv",) * (n_lo + n_hi), counter=5000 * 24, cfg=cfg)
        names = list(TERRAIN_COMMAND_SOURCE)
        env.scene.terrain.terrain_types = torch.full((n_lo + n_hi,), names.index("pyramid_stairs_inv"), dtype=torch.long)
        # v0.1.5: L0-L6 (<=18 cm) include demotion-exempt pure reverse climb drills; L7-L9 (21-25 cm) stay 100% forward/omni.
        env.scene.terrain.terrain_levels = torch.tensor(
            [i % 7 for i in range(n_lo)] + [7 + (i % 3) for i in range(n_hi)], dtype=torch.long
        )
        term.reset()
        # L7-L9 upstairs envs stay 100% forward (vx >= 0).
        self.assertTrue(bool((term.command[n_lo:, 0] >= -1.0e-6).all()))
        # L0-L6 upstairs envs retain pure straight reverse-climb drills (-0.75..-0.40, vy=wz=0)
        # with had_disruptive_burst preserved across reset() so they never falsely demote!
        lo_cmd = term.command[:n_lo]
        rev = lo_cmd[:, 0] < -0.10
        self.assertGreater(int(rev.sum()), 8)
        self.assertTrue(bool(((lo_cmd[rev, 0] >= -0.751) & (lo_cmd[rev, 0] <= -0.399)).all()))
        torch.testing.assert_close(lo_cmd[rev, 1:], torch.zeros_like(lo_cmd[rev, 1:]))
        self.assertTrue(bool(term.had_disruptive_burst[:n_lo][rev].all()))

    def test_v066_obstacle_straight_cmd_sampling(self):
        torch.manual_seed(77)
        cfg = ThunderRLGymVelocityCommandCfg(debug_vis=False)
        cfg.stair_straight_cmd_prob = 1.0
        cfg.enable_aggressive_bursts = False
        cfg.stair_transient_burst_prob = 0.0
        obs_terrains = ("offset_pavers", "deep_trench", "skew_threshold", "split_curb_rubble", "boxes", "crossfall", "random_rough", "wave")
        per_t = 16
        seq = tuple(t for t in obs_terrains for _ in range(per_t)) + ("flat",) * per_t
        term, env, _ = fixture(seq, counter=5000 * 24, cfg=cfg)
        names = list(TERRAIN_COMMAND_SOURCE)
        env.scene.terrain.terrain_types = torch.tensor([names.index(t) for t in seq], dtype=torch.long)
        term.reset()
        n_obs = len(obs_terrains) * per_t
        obs_cmd = term.command[:n_obs]
        moving_obs = obs_cmd[:, 0].abs() > 0.20
        self.assertGreater(int(moving_obs.sum()), n_obs // 2)
        # Every moving non-burst obstacle env must get exact pure-straight (vy=0, wz=0) when straight_prob=1.0!
        torch.testing.assert_close(obs_cmd[moving_obs, 1:], torch.zeros_like(obs_cmd[moving_obs, 1:]))
        # v0.1.11: Flat terrain ALSO receives pure-straight (vy=0, wz=0) sampling when straight_prob=1.0
        # so flat high-speed cruise (1.0-2.5 m/s) trains under local_flat_leg_lock_l2, hip_splay_l2 & StairStraightCourse;
        # under default straight_prob (0.45), flat retains both pure-straight and full omnidirectional vy/wz!
        flat_cmd = term.command[n_obs:]
        moving_flat = flat_cmd[:, 0].abs() > 0.20
        self.assertGreater(int(moving_flat.sum()), 0)
        torch.testing.assert_close(flat_cmd[moving_flat, 1:], torch.zeros_like(flat_cmd[moving_flat, 1:]))
        cfg_def = ThunderRLGymVelocityCommandCfg(debug_vis=False)
        cfg_def.enable_aggressive_bursts = False
        term_def, env_def, _ = fixture(("flat",) * 64, counter=5000 * 24, cfg=cfg_def)
        env_def.scene.terrain.terrain_types = torch.full((64,), names.index("flat"), dtype=torch.long)
        term_def.reset()
        f_def = term_def.command
        self.assertTrue(bool(((f_def[:, 0].abs() > 0.20) & (f_def[:, 1:].abs().sum(dim=1) < 1e-5)).any()))
        self.assertTrue(bool((f_def[:, 1:].abs().sum(dim=1) > 0.1).any()))

    def test_v010_level_gated_stair_speed_ceiling(self):
        torch.manual_seed(123)
        cfg = ThunderRLGymVelocityCommandCfg(debug_vis=False)
        cfg.stair_transient_burst_prob = 0.0
        cfg.stair_omni_cmd_prob = 0.0
        cfg.stair_up_low_level_fast_straight_prob = 0.0
        cfg.stair_up_l9_fast_straight_prob = 0.0
        n_lo, n_hi = 256, 256
        term, env, _ = fixture(("pyramid_stairs_inv",) * (n_lo + n_hi), counter=8000 * 24, cfg=cfg)
        names = list(TERRAIN_COMMAND_SOURCE)
        env.scene.terrain.terrain_types = torch.full((n_lo + n_hi,), names.index("pyramid_stairs_inv"), dtype=torch.long)
        env.scene.terrain.terrain_levels = torch.tensor(
            [i % 7 for i in range(n_lo)] + [7 + (i % 3) for i in range(n_hi)], dtype=torch.long
        )
        term.reset()
        lo_vx = term.command[:n_lo, 0]
        hi_vx = term.command[n_lo:, 0]
        # L0-L6 stairs sample cleanly above 1.00 m/s up to 1.50 m/s while preserving [0.25, 0.50] low-speed reps
        self.assertGreater(int((lo_vx > 1.00).sum()), 20)
        self.assertTrue(bool((lo_vx <= 1.501).all()))
        self.assertGreater(int(((lo_vx >= 0.249) & (lo_vx <= 0.501)).sum()), 20)
        # L7-L9 extreme blind stairs stay strictly <= 0.85 m/s and avoid pile-up spikes at the ceiling
        self.assertTrue(bool((hi_vx <= 0.851).all()))
        self.assertTrue(bool((hi_vx >= -1.0e-6).all()))
        self.assertLess(int((hi_vx >= 0.84).sum()), 30)

    def test_v012_stair_curriculum_end_to_end_never_overridden_by_raw_accumulation(self):
        # End-to-end regression for v0.1.1 bug where commands_xy_accumulation (1.50 m/s raw)
        # silently triggered ThunderTerrainLevels' preseeded fallback and falsely demoted clean climbs!
        term, env, _ = fixture(("pyramid_stairs_inv", "pyramid_stairs_inv", "pyramid_stairs_inv", "flat"), counter=8000 * 24)
        names = list(TERRAIN_COMMAND_SOURCE)
        up_idx = names.index("pyramid_stairs_inv")
        flat_idx = names.index("flat")
        terrain = env.scene.terrain
        terrain.terrain_types = torch.tensor([up_idx, up_idx, up_idx, flat_idx], dtype=torch.long)
        terrain.terrain_levels = torch.tensor([5, 5, 5, 5], dtype=torch.long)
        decisions = []
        terrain.update_env_origins = lambda ids, up, down: decisions.append((up.clone(), down.clone()))
        env.command_manager = NS(get_term=lambda _: term)
        # Env 0: stair @ 1.50 m/s cmd, clean climb 0.50 m/s reaching top (3.8 m) -> MUST PROMOTE (up=True, down=False)
        # Env 1: stair @ 1.50 m/s cmd, clean climb 0.45 m/s mid-flight (2.7 m) -> MUST HOLD (up=False, down=False)
        # Env 2: stair @ 1.50 m/s cmd, genuinely stalled 0.10 m/s (0.6 m) -> MUST DEMOTE (up=False, down=True)
        # Env 3: flat  @ 1.50 m/s cmd, sluggish 0.50 m/s (uncapped 1.50 -> 0.50/1.50=0.33 < 0.50) -> MUST DEMOTE
        env.scene["robot"].data.root_lin_vel_b = NS(
            torch=torch.tensor([[0.50, 0.0, 0.0], [0.45, 0.0, 0.0], [0.10, 0.0, 0.0], [0.50, 0.0, 0.0]])
        )
        term.reset()
        term.velocity_command_b[:] = torch.tensor([[1.50, 0.0, 0.0]] * 4)
        term._requested_velocity_command_b[:] = torch.tensor([[1.50, 0.0, 0.0]] * 4)
        for step in range(1, 201):
            env.episode_length_buf[:] = step
            env.common_step_counter += 1
            term.accumulate(None)
        # Verify capped vs raw accumulation after 200 steps (4.0 s):
        self.assertAlmostEqual(float(term.commanded_move_distance[0]), 0.78 * 4.0, places=4)
        self.assertAlmostEqual(float(term.raw_commanded_move_distance[0]), 1.50 * 4.0, places=4)
        self.assertAlmostEqual(float(term.commanded_move_distance[3]), 1.50 * 4.0, places=4)
        # Simulate final reached positions before calling ThunderTerrainLevels:
        term.max_move_distance[:] = torch.tensor([3.8, 2.7, 0.6, 2.0])
        term.max_axis_distance[:] = torch.tensor([3.8, 2.7, 0.6, 2.0])
        course = ThunderTerrainLevels(CurriculumTermCfg(func=ThunderTerrainLevels), env)
        env.episode_length_buf[:] = 201
        env.common_step_counter += 1
        course(env, torch.arange(4))
        self.assertEqual(decisions[-1][0].tolist(), [True, False, False, False])
        self.assertEqual(decisions[-1][1].tolist(), [False, False, True, True])

    def test_v013_stair_zero_3axis_coupling_and_coupled_vx_and_hi_level_caps(self):
        torch.manual_seed(2026)
        cfg = ThunderRLGymVelocityCommandCfg(debug_vis=False)
        cfg.stair_transient_burst_prob = 0.0
        n_lo, n_hi, n_dn = 384, 384, 256
        seq = ("pyramid_stairs_inv",) * (n_lo + n_hi) + ("pyramid_stairs",) * n_dn
        term, env, _ = fixture(seq, counter=8000 * 24, cfg=cfg)
        names = list(TERRAIN_COMMAND_SOURCE)
        env.scene.terrain.terrain_types = torch.tensor(
            [names.index("pyramid_stairs_inv")] * (n_lo + n_hi) + [names.index("pyramid_stairs")] * n_dn,
            dtype=torch.long,
        )
        env.scene.terrain.terrain_levels = torch.tensor(
            [i % 7 for i in range(n_lo)] + [7 + (i % 3) for i in range(n_hi)] + [i % 10 for i in range(n_dn)],
            dtype=torch.long,
        )
        term.reset()
        cmd = term.command
        # 1) Zero 3-axis coupled commands (simultaneous |vy| > 0.05 and |wz| > 0.05) across ALL stairs
        both_lat_yaw = (cmd[:, 1].abs() > 0.05) & (cmd[:, 2].abs() > 0.05)
        self.assertEqual(int(both_lat_yaw.sum()), 0)
        # 2) Coupled stair commands (nonzero vy or wz) never exceed STAIR_COUPLED_MAX_VX_MPS (0.80)
        coupled = (cmd[:, 1].abs() > 0.05) | (cmd[:, 2].abs() > 0.05)
        self.assertGreater(int(coupled.sum()), 50)
        self.assertTrue(bool((cmd[coupled, 0].abs() <= 0.801).all()))
        # 3) Pure straight L0-L6 upstairs still spans high speeds > 1.0 up to 1.50 m/s
        lo_cmd = cmd[:n_lo]
        lo_straight = (lo_cmd[:, 1].abs() <= 0.05) & (lo_cmd[:, 2].abs() <= 0.05)
        self.assertGreater(int((lo_straight & (lo_cmd[:, 0] > 1.00)).sum()), 30)
        # 4) L7-L9 coupled climbs (|vx| > 0.10) stay inside clean |vy| <= 0.35, |wz| <= 0.75 bounds
        hi_cmd = cmd[n_lo : n_lo + n_hi]
        hi_coupled = (hi_cmd[:, 0].abs() > 0.10) & ((hi_cmd[:, 1].abs() > 0.05) | (hi_cmd[:, 2].abs() > 0.05))
        self.assertGreater(int(hi_coupled.sum()), 10)
        self.assertTrue(bool((hi_cmd[hi_coupled, 1].abs() <= 0.351).all()))
        self.assertTrue(bool((hi_cmd[hi_coupled, 2].abs() <= 0.751).all()))

    def test_v015_omni_compensation_fast_straight_and_l6_reverse(self):
        torch.manual_seed(2027)
        cfg = ThunderRLGymVelocityCommandCfg(debug_vis=False)
        cfg.stair_transient_burst_prob = 0.0
        cfg.stair_up_low_level_fast_straight_prob = 0.25
        cfg.stair_up_low_level_fast_straight_max_level = 6
        cfg.stair_up_l9_fast_straight_prob = 0.0
        n_lo, n_hi = 700, 300
        term, env, _ = fixture(("pyramid_stairs_inv",) * (n_lo + n_hi), counter=8000 * 24, cfg=cfg)
        names = list(TERRAIN_COMMAND_SOURCE)
        env.scene.terrain.terrain_types = torch.full((n_lo + n_hi,), names.index("pyramid_stairs_inv"), dtype=torch.long)
        env.scene.terrain.terrain_levels = torch.tensor(
            [i % 7 for i in range(n_lo)] + [7 + (i % 3) for i in range(n_hi)], dtype=torch.long
        )
        # Mid-episode resample so omni_mask exercises all 3 modes (pure lat, pure yaw, diag)
        env.episode_length_buf[:] = 120
        term._resample(torch.arange(n_lo + n_hi))
        cmd = term.command
        lo_cmd = cmd[:n_lo]
        hi_cmd = cmd[n_lo:]
        # 1) Compensated omni_mask yields substantial pure-lateral & pure-yaw stair drills
        pure_lat = (cmd[:, 0].abs() < 0.05) & (cmd[:, 1].abs() >= 0.24) & (cmd[:, 2].abs() < 0.05)
        pure_yaw = (cmd[:, 0].abs() < 0.05) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() >= 0.49)
        self.assertGreater(int(pure_lat.sum()), 35)
        self.assertGreater(int(pure_yaw.sum()), 35)
        # 2) L0-L6 fast-straight boost gives strong [1.00, 1.50] pure-straight exposure (>=14% of L0-L6)
        lo_fast_straight = (lo_cmd[:, 0] >= 1.00) & (lo_cmd[:, 1].abs() <= 0.05) & (lo_cmd[:, 2].abs() <= 0.05)
        self.assertGreater(int(lo_fast_straight.sum()), int(0.14 * n_lo))
        # 3) L6 specifically receives pure reverse climbs in [-0.75, -0.40]; L7-L9 stay strictly >= 0 and <= 0.85
        l6_mask = env.scene.terrain.terrain_levels[:n_lo] == 6
        l6_rev = l6_mask & (lo_cmd[:, 0] < -0.10)
        self.assertGreater(int(l6_rev.sum()), 0)
        self.assertTrue(bool(((lo_cmd[l6_rev, 0] >= -0.751) & (lo_cmd[l6_rev, 0] <= -0.399)).all()))
        self.assertTrue(bool((hi_cmd[:, 0] >= -1.0e-6).all()))
        self.assertTrue(bool((hi_cmd[:, 0] <= 0.851).all()))

    def test_v016_l7_l9_anchor_slice_and_free_student_telemetry(self):
        torch.manual_seed(2028)
        n = 40
        term, env, _ = fixture(("pyramid_stairs_inv",) * n, counter=8000 * 24)
        names = list(TERRAIN_COMMAND_SOURCE)
        up_idx = names.index("pyramid_stairs_inv")
        terrain = env.scene.terrain
        terrain.cfg.terrain_generator.num_rows = 10
        terrain.terrain_types = torch.full((n,), up_idx, dtype=torch.long)
        terrain.terrain_levels = torch.full((n,), 7, dtype=torch.long)
        terrain.terrain_origins = torch.zeros((10, len(names), 3), dtype=torch.float)
        for r in range(10):
            terrain.terrain_origins[r, up_idx, 2] = float(r)
        terrain.env_origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types].clone()

        def _update(ids, up, down):
            lv = terrain.terrain_levels[ids] + up.long() - down.long()
            terrain.terrain_levels[ids] = lv.clamp(0, 9)
            terrain.env_origins[ids] = terrain.terrain_origins[terrain.terrain_levels[ids], terrain.terrain_types[ids]]

        terrain.update_env_origins = _update
        env.command_manager = NS(get_term=lambda _: term)
        # Simulate real Runner lifecycle: ThunderTerrainLevels.__init__ runs BEFORE _thunder_teacher_env_mask
        # is attached with period-5 interleaved 40% Teacher / 60% Student indices!
        course = ThunderTerrainLevels(CurriculumTermCfg(func=ThunderTerrainLevels), env)
        env._thunder_teacher_env_mask = torch.tensor([(i % 5) in (2, 4) for i in range(n)], dtype=torch.bool)
        # Force all 40 envs to demote (terminated=True at L7 -> would drop to L6)
        term.max_move_distance[:] = 0.5
        term.projected_move_distance[:] = 0.5
        term.commanded_move_distance[:] = 5.0
        env.reset_terminated = torch.ones(n, dtype=torch.bool)
        env.episode_length_buf[:] = 100
        env.common_step_counter += 1
        stats = course(env, torch.arange(n))
        # Exactly STAIR_UP_HIGH_LEVEL_ANCHOR_FRACTION (18%) anchored independently inside Teacher (3/16) and Student (4/24) = 7/40 total!
        amask = course._high_stair_anchor_mask
        t_mask = env._thunder_teacher_env_mask
        self.assertEqual(int((amask & t_mask).sum()), 3)
        self.assertEqual(int((amask & (~t_mask)).sum()), 4)
        self.assertEqual(int(amask.sum()), 7)
        self.assertTrue(bool(((terrain.terrain_levels[amask] >= 7) & (terrain.terrain_levels[amask] <= 9)).all()))
        self.assertTrue(bool((terrain.terrain_levels[~amask] == 6).all()))
        torch.testing.assert_close(terrain.env_origins[amask, 2], terrain.terrain_levels[amask].float())
        # Honest free-student mean level reports exact 6.0 (uninflated by anchor!)
        self.assertIn("pyramid_stairs_inv/free_student_mean_level", stats)
        self.assertAlmostEqual(float(stats["pyramid_stairs_inv/free_student_mean_level"]), 6.0, places=5)

    def test_v0120_l0_l8_and_l9_fast_straight_stair_coverage(self):
        torch.manual_seed(2029)
        cfg = ThunderRLGymVelocityCommandCfg(debug_vis=False)
        cfg.stair_transient_burst_prob = 0.0
        n_l6, n_l78, n_l9 = 400, 600, 600
        total = n_l6 + n_l78 + n_l9
        term, env, _ = fixture(("pyramid_stairs_inv",) * total, counter=8000 * 24, cfg=cfg)
        names = list(TERRAIN_COMMAND_SOURCE)
        env.scene.terrain.terrain_types = torch.full((total,), names.index("pyramid_stairs_inv"), dtype=torch.long)
        env.scene.terrain.terrain_levels = torch.tensor(
            [6] * n_l6 + [7 + (i % 2) for i in range(n_l78)] + [9] * n_l9,
            dtype=torch.long,
        )
        term.reset()
        cmd = term.command
        l6_cmd = cmd[:n_l6]
        l78_cmd = cmd[n_l6 : n_l6 + n_l78]
        l9_cmd = cmd[n_l6 + n_l78 :]
        l9_exempt = term.had_disruptive_burst[n_l6 + n_l78 :]

        # 1) L6 (18 cm) and L7-L8 (20-22 cm) both get strong pure-straight [1.05, 1.50] exposure
        l6_fast = (l6_cmd[:, 0] >= 1.05) & (l6_cmd[:, 1].abs() <= 0.05) & (l6_cmd[:, 2].abs() <= 0.05)
        l78_fast = (l78_cmd[:, 0] >= 1.05) & (l78_cmd[:, 1].abs() <= 0.05) & (l78_cmd[:, 2].abs() <= 0.05)
        self.assertGreater(int(l6_fast.sum()), int(0.14 * n_l6))
        self.assertGreater(int(l78_fast.sum()), int(0.08 * n_l78))
        self.assertTrue(bool((l78_cmd[:, 0] <= 1.501).all()))
        self.assertTrue(bool((l78_cmd[:, 0] >= -1.0e-6).all()))

        # 2) L9 (24-25 cm) gets demotion-exempt pure-straight [1.00, 1.35] drills while base L9 stays <= 0.85
        l9_fast = (l9_cmd[:, 0] > 0.851) & (l9_cmd[:, 1].abs() <= 0.05) & (l9_cmd[:, 2].abs() <= 0.05)
        self.assertGreater(int(l9_fast.sum()), 15)
        self.assertTrue(bool(((l9_cmd[l9_fast, 0] >= 0.999) & (l9_cmd[l9_fast, 0] <= 1.351)).all()))
        self.assertTrue(bool(l9_exempt[l9_fast].all()))
        self.assertFalse(bool(l9_exempt[~l9_fast].any()))
        self.assertTrue(bool((l9_cmd[:, 0] >= -1.0e-6).all()))

        # 3) Coupled commands (nonzero vy or wz) stay strictly capped <= 0.80 across ALL levels
        coupled = (cmd[:, 1].abs() > 0.05) | (cmd[:, 2].abs() > 0.05)
        self.assertGreater(int(coupled.sum()), 80)
        self.assertTrue(bool((cmd[coupled, 0].abs() <= 0.801).all()))


if __name__ == "__main__":
    unittest.main()
