"""Unit tests verifying v0.0.19t: all-terrain [-2.5, +2.5], flat [-2.5, +3.8], load-aware sprint floor, stairs_up traction, yaw lift, slope park."""
from __future__ import annotations
import types
import unittest
import torch

from thunder_lab3.tasks.thunder import config as cfg
from thunder_lab3.tasks.thunder.commands import (
    TERRAIN_COMMAND_OVERRIDES,
    TERRAIN_COMMAND_SOURCE,
    ThunderRLGymVelocityCommandCfg,
    terrain_command_ranges,
)
from thunder_lab3.tasks.thunder.mdp import terms
from tests.test_commands import fixture


class _FakeTensorProp:
    def __init__(self, t: torch.Tensor):
        self.torch = t


def _make_env(terrain_names: list[str], cmd_xyz: torch.Tensor, vel_xyz: torch.Tensor, mass_kg: list[float] | None = None, wheel_forces_n: float = 120.0, ep_len: int = 100):
    n = len(terrain_names)
    dev = cmd_xyz.device
    all_names = tuple(TERRAIN_COMMAND_SOURCE)
    n_cols = len(all_names)
    y0 = -4.0 * (n_cols - 1)
    pos_xy = torch.zeros(n, 2, device=dev)
    pos_xy[:, 1] = torch.tensor([y0 + 8.0 * all_names.index(t) for t in terrain_names], device=dev)
    grav_b = torch.tensor([[0.0, 0.0, -1.0]], device=dev).repeat(n, 1)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).repeat(n, 1)
    root_pos_w = torch.cat([pos_xy, torch.full((n, 1), 0.48, device=dev)], dim=1)
    cur_mass = torch.tensor([[m] for m in mass_kg], device=dev) if mass_kg is not None else torch.full((n, 1), 49.152, device=dev)
    default_mass = cur_mass.clone()
    data = types.SimpleNamespace(
        root_lin_vel_b=vel_xyz,
        root_ang_vel_b=torch.zeros(n, 3, device=dev),
        root_pos_w=_FakeTensorProp(root_pos_w),
        root_quat_w=_FakeTensorProp(quat),
        projected_gravity_b=_FakeTensorProp(grav_b),
        joint_pos=_FakeTensorProp(torch.zeros(n, 16, device=dev)),
        default_joint_pos=_FakeTensorProp(torch.zeros(n, 16, device=dev)),
        joint_vel=torch.zeros(n, 16, device=dev),
        applied_torque=torch.zeros(n, 16, device=dev),
        default_mass=default_mass,
        body_mass=cur_mass,
    )
    robot = types.SimpleNamespace(data=data, joint_names=[f"j{i}" for i in range(16)])
    t_types = torch.tensor([all_names.index(t) for t in terrain_names], dtype=torch.long, device=dev)
    sub_cfgs = {t: types.SimpleNamespace(proportion=1.0 / n_cols) for t in all_names}
    terrain = types.SimpleNamespace(
        terrain_types=t_types,
        terrain_levels=torch.full((n,), 6, dtype=torch.long, device=dev),
        cfg=types.SimpleNamespace(
            terrain_type="generator",
            terrain_generator=types.SimpleNamespace(
                curriculum=True, num_rows=1, num_cols=n_cols, size=(8.0, 8.0), sub_terrains=sub_cfgs
            ),
        ),
    )
    cmd_term = types.SimpleNamespace(transient_timer=torch.zeros(n, device=dev))
    cmd_mgr = types.SimpleNamespace(
        get_command=lambda name="base_velocity": cmd_xyz,
        get_term=lambda name="base_velocity": cmd_term,
    )
    f_arr = torch.zeros(n, 4, 3, device=dev)
    f_arr[:, :, 2] = float(wheel_forces_n)
    sensor = types.SimpleNamespace(data=types.SimpleNamespace(net_normal_forces_w=f_arr, net_forces_w=f_arr))
    class _Scene(dict):
        pass
    sc = _Scene({"robot": robot})
    sc.terrain = terrain
    sc.sensors = {"contact_forces": sensor}
    sc.env_origins = root_pos_w.clone()
    return types.SimpleNamespace(
        num_envs=n,
        device=dev,
        step_dt=0.02,
        episode_length_buf=torch.full((n,), ep_len, dtype=torch.long, device=dev),
        scene=sc,
        command_manager=cmd_mgr,
        action_manager=None,
    )


class TestV0019tFixes(unittest.TestCase):
    def test_exact_speed_envelopes_flat_3p8_and_nonflat_pm2p5(self):
        self.assertEqual(cfg.VERSION, "0.0.20f")
        ranges = terrain_command_ranges()
        # Flat: [-2.5, +3.8]
        self.assertEqual(ranges["flat"]["lin_vel_x"], (-2.5, 3.8))
        # All 23 non-flat terrains: max == 2.5 (100% pure-flat prior above 2.5!), bidirectional min == -2.5!
        one_way = {"taishan_irregular_stairs", "ramp_jump_drop", "mountain_platform_gap", "mountain_boulder_log", "mountain_scree_slope", "mountain_narrow_bridge"}
        for name, r in ranges.items():
            if name == "flat":
                continue
            self.assertAlmostEqual(r["lin_vel_x"][1], 2.5, places=6, msg=f"{name} upper != 2.5: {r}")
            if name not in one_way:
                self.assertAlmostEqual(r["lin_vel_x"][0], -2.5, places=6, msg=f"{name} lower != -2.5: {r}")

    def test_load_aware_flat_vel_stall_and_reverse_2p5_support(self):
        # Env 0: 0kg flat cmd=+3.0, vx=2.55 (< 0.88*3.0=2.64 -> penalizes!)
        # Env 1: +20kg flat cmd=+3.0, vx=2.55 (> 0.833*3.0=2.50 -> 0 penalty! Prevents 0kg overshoot!)
        # Env 2: 0kg flat cmd=-2.5, vx=-1.80 (< 0.88*2.5=2.20 -> penalizes reverse sandbagging!)
        # Env 3: 0kg flat cmd=-2.5, vx=-2.25 (> 0.88*2.5=2.20 -> 0!)
        cmd = torch.tensor([[3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [-2.5, 0.0, 0.0], [-2.5, 0.0, 0.0]])
        vel = torch.tensor([[2.55, 0.0, 0.0], [2.55, 0.0, 0.0], [-1.80, 0.0, 0.0], [-2.25, 0.0, 0.0]])
        env = _make_env(["flat"] * 4, cmd, vel, mass_kg=[49.15, 69.15, 49.15, 49.15])
        c = terms.flat_vel_stall_penalty_l2(
            env,
            vx_progress_ratio=cfg.FLAT_VEL_STALL_VX_PROGRESS_RATIO,
            vx_scale=cfg.FLAT_VEL_STALL_VX_SCALE,
            max_penalty=cfg.FLAT_VEL_STALL_MAX_PENALTY,
        )
        self.assertGreater(c[0].item(), 0.002)
        self.assertAlmostEqual(c[1].item(), 0.0, places=6)
        self.assertGreater(c[2].item(), 0.05)
        self.assertAlmostEqual(c[3].item(), 0.0, places=6)

    def test_stairs_up_8x_slip_and_1p55_airborne_cap(self):
        cmd = torch.tensor([[3.5, 0.0, 0.0], [2.5, 0.0, 0.0], [0.8, 0.0, 0.0]])
        vel = torch.tensor([[3.3, 0.0, 0.0], [0.2, 0.0, 0.0], [0.7, 0.0, 0.0]])
        env_air = _make_env(["flat", "long_stairs_up", "long_stairs_up"], cmd, vel, wheel_forces_n=0.0)
        env_air.scene["robot"].data.joint_vel[:, 12:16] = torch.tensor([
            [35.0, -35.0, 35.0, -35.0],
            [30.0, -30.0, 30.0, -30.0],
            [10.0, -10.0, 10.0, -10.0],
        ])
        acfg = types.SimpleNamespace(name="robot", joint_ids=[12, 13, 14, 15])
        scfg = types.SimpleNamespace(name="contact_forces", body_ids=[0, 1, 2, 3])
        c_air = terms.airborne_wheel_spin_l2(env_air, acfg, scfg)
        self.assertAlmostEqual(c_air[0].item(), 0.0, places=5)
        self.assertGreater(c_air[1].item(), 1.0)
        self.assertAlmostEqual(c_air[2].item(), 0.0, places=5)

    def test_pure_yaw_lift_and_reverse_flat_sampling(self):
        self.assertGreaterEqual(cfg.OMNI_TROT_MIN_LIFT_M, 0.042)
        self.assertGreaterEqual(cfg.PURE_YAW_TROT_RHYTHM_WEIGHT, 2.7)
        names = ["flat"] * 80 + ["hf_pyramid_slope_inv"] * 48 + ["pyramid_stairs_inv"] * 48
        all_names = tuple(TERRAIN_COMMAND_SOURCE)
        ccfg = ThunderRLGymVelocityCommandCfg(debug_vis=False)
        ccfg.terrain_max_command_ranges = terrain_command_ranges()
        ccfg.ranges.lin_vel_x = (-2.5, 3.8)
        ccfg.command_range_curriculum = []
        term, env, _ = fixture(names, counter=200000, cfg=ccfg)
        env.scene.terrain.terrain_types = torch.tensor([all_names.index(t) for t in names], dtype=torch.long)
        term._update_command_range_curriculum()
        torch.manual_seed(7)
        env.episode_length_buf[:] = 100
        term._resample(torch.arange(len(names)))
        flat_vx = term.velocity_command_b[:80, 0]
        nonflat_vx = term.velocity_command_b[80:, 0]
        # Flat reaches > 3.0 m/s forward AND < -2.0 m/s reverse; non-flat stays strictly within [-2.5, +2.5]!
        self.assertGreater(float(flat_vx.max().item()), 3.0)
        self.assertLess(float(flat_vx.min().item()), -2.0)
        self.assertLessEqual(float(nonflat_vx.max().item()), 2.5001)
        self.assertGreaterEqual(float(nonflat_vx.min().item()), -2.5001)


if __name__ == "__main__":
    unittest.main()
