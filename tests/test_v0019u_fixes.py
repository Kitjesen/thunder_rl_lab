"""Unit tests verifying v0.0.19u low-speed pure-yaw fix, L/R mirror symmetry, and flat 3.5-3.8 m/s sprint density."""
from __future__ import annotations
import types
import unittest
import torch

from thunder_lab3.tasks.thunder import config as cfg
from thunder_lab3.tasks.thunder.commands import (
    TERRAIN_COMMAND_SOURCE,
    ThunderRLGymVelocityCommandCfg,
    terrain_command_ranges,
)
from thunder_lab3.tasks.thunder.mdp import terms
from thunder_lab3.tasks.thunder.mdp.symmetry import ThunderSymmetryMapper
from tests.test_commands import fixture
from tests.test_symmetry import make_env as make_sym_env
from tests.test_v0019t_fixes import _make_env


class TestV0019uFixes(unittest.TestCase):
    def test_version_and_low_yaw_stall_penalty_and_wheel_diff(self):
        self.assertEqual(cfg.VERSION, "0.0.20f")
        self.assertLessEqual(cfg.YAW_STALL_MIN_CMD_RAD_S, 0.20)
        self.assertGreaterEqual(cfg.YAW_STALL_TARGET_PROGRESS_RATIO, 0.70)
        # Env 0: cmd=+0.3, act_wz=0.0 (frozen!) -> high penalty (>= 3.0!)
        # Env 1: cmd=+0.3, act_wz=+0.25 (>= 75% of 0.3=0.225 -> exact 0.0!)
        # Env 2: cmd=-0.3, act_wz=0.0 (frozen!) -> exact same penalty as Env 0!
        # Env 3: cmd=0.0 (standstill) -> exact 0.0!
        cmd = torch.tensor([[0.0, 0.0, 0.30], [0.0, 0.0, 0.30], [0.0, 0.0, -0.30], [0.0, 0.0, 0.0]])
        vel = torch.zeros(4, 3)
        env = _make_env(["flat"] * 4, cmd, vel)
        env.scene["robot"].data.root_ang_vel_b = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.25],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])
        c = terms.yaw_stall_penalty_l2(env)
        self.assertGreaterEqual(c[0].item(), 2.95)
        self.assertAlmostEqual(c[1].item(), 0.0, places=6)
        self.assertAlmostEqual(c[0].item(), c[2].item(), places=6)
        self.assertAlmostEqual(c[3].item(), 0.0, places=6)

    def test_symmetry_planar_mask_mirrors_low_speed_pure_yaw_without_stair_turn_leak(self):
        env, starts = make_sym_env()
        mapper = ThunderSymmetryMapper(env)
        critic = torch.zeros(6, 309)
        critic[:, 56:243] = -0.03
        critic[0, 11] = +0.30   # flat pure yaw +0.30 -> 1.0!
        critic[1, 11] = -0.30   # flat pure yaw -0.30 -> 1.0!
        critic[2, 11] = +0.50   # flat pure yaw +0.50 -> 1.0!
        critic[3, 9] = 0.50; critic[3, 11] = +1.00  # moving turn <1.45 -> 0.0 (zero stair-turn leak!)
        critic[4, 11] = +0.10   # tiny <0.20 -> 0.0
        # 5: standstill (0,0,0) -> 0.0
        mask = mapper.planar_mask(critic)
        self.assertEqual(mask.tolist(), [1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(mapper.planar_mask(mapper.reverse_critic(critic)).tolist(), [1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

    def test_mature_flat_sampling_density_low_yaw_and_3p4_sprints(self):
        ccfg = ThunderRLGymVelocityCommandCfg(debug_vis=False)
        names = ["flat"] * 4000
        all_names = tuple(TERRAIN_COMMAND_SOURCE)
        term, env, _ = fixture(names, counter=2400000, cfg=ccfg)
        env.scene.terrain.terrain_types = torch.tensor([all_names.index(t) for t in names], dtype=torch.long)
        term._update_command_range_curriculum()
        term._update_env_command_ranges()
        torch.manual_seed(0)
        env.episode_length_buf[:] = 100
        term._resample(torch.arange(4000))
        vx = term.velocity_command_b[:, 0]
        vy = term.velocity_command_b[:, 1]
        wz = term.velocity_command_b[:, 2]
        low_yaw_mask = (vx.abs() < 0.10) & (vy.abs() < 0.10) & (wz.abs() >= 0.20) & (wz.abs() <= 0.75)
        low_yaw_frac = float(low_yaw_mask.float().mean().item())
        hi_sprint_frac = float((vx >= 3.40).float().mean().item())
        rev_frac = float((vx <= -2.00).float().mean().item())
        print(f"  [19u flat dist] low_yaw={low_yaw_frac:.3f} hi_sprint>=3.4={hi_sprint_frac:.3f} rev<=-2.0={rev_frac:.3f}")
        self.assertGreater(low_yaw_frac, 0.08)   # was 0.0047 in 19t -> >17x denser!
        self.assertGreater(hi_sprint_frac, 0.08) # denser >=3.4 m/s flat sprint exposure!
        self.assertGreater(rev_frac, 0.045)

    def test_flat_vel_stall_ultra_scale_above_3p05_still_load_aware(self):
        cmd = torch.tensor([[3.5, 0.0, 0.0], [3.5, 0.0, 0.0], [3.5, 0.0, 0.0]])
        vel = torch.tensor([[1.75, 0.0, 0.0], [2.95, 0.0, 0.0], [3.15, 0.0, 0.0]])
        # Env 0: 0kg stalled at 1.75 -> heavy ultra penalty
        # Env 1: +20kg at 2.95 (> 0.833*3.5=2.91 -> 0.0! Zero 0kg overshoot!)
        # Env 2: 0kg at 3.15 (> 0.88*3.5=3.08 -> 0.0!)
        env = _make_env(["flat"] * 3, cmd, vel, mass_kg=[49.152, 69.152, 49.152])
        c = terms.flat_vel_stall_penalty_l2(
            env,
            vx_progress_ratio=cfg.FLAT_VEL_STALL_VX_PROGRESS_RATIO,
            vx_scale=cfg.FLAT_VEL_STALL_VX_SCALE,
            max_penalty=cfg.FLAT_VEL_STALL_MAX_PENALTY,
        )
        self.assertGreater(c[0].item(), 0.45)
        self.assertAlmostEqual(c[1].item(), 0.0, places=6)
        self.assertAlmostEqual(c[2].item(), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
