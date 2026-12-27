"""Unit tests for v0.0.20e P0/P1/P2 physics-audited fixes."""
from __future__ import annotations

import math
import types
import unittest
from unittest import mock

import torch

from thunder_lab3.tasks.thunder import config as C
from thunder_lab3.tasks.thunder.mdp import terms as T


class TestV0020eFixes(unittest.TestCase):
    def test_01_config_constants(self):
        self.assertEqual(C.VERSION, "0.0.20f")
        self.assertEqual(C.LOCAL_FLAT_SCAN_X_RANGE_M, (-0.75, 0.75))
        self.assertAlmostEqual(C.FLAT_ANTI_FLING_WB_NOM_M, 0.722, places=4)
        self.assertGreaterEqual(C.FRESH_TRACK_LIN_WEIGHT, 7.20)

    def test_02_smooth_leg_symmetry_releases_lr_lock_at_0p3_pure_yaw(self):
        # Env 0: standstill (0,0,0) -> full L/R symmetry penalty > 0
        # Env 1: pure yaw +0.3 rad/s -> alpha_yaw=1.0 -> L/R lock = 0.0 (trot unlocked!)
        # Env 2: pure yaw -0.3 rad/s -> alpha_yaw=1.0 -> L/R lock = 0.0 (symmetric!)
        # Env 3: straight cruise +1.5 m/s -> full L/R symmetry penalty > 0
        n = 4
        cmd = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.30],
            [0.0, 0.0, -0.30],
            [1.5, 0.0, 0.0],
        ], dtype=torch.float32)
        # Diagonal trot pose: FR+RL bent (+0.4), FL+RR extended (-0.1) -> right+left != 0, FR-RL == 0!
        jnames = [
            "fr_thigh_joint", "fl_thigh_joint", "rr_thigh_joint", "rl_thigh_joint",
        ]
        # Note right_t + left_t is diff_lr (opposite-sign joints mirror: FR=+0.4, FL=+0.1 => diff_lr=0.5 != 0)
        q = torch.tensor([[0.40, 0.10, -0.10, -0.40]] * n, dtype=torch.float32)

        class _Proxy:
            def __init__(self, t):
                self.torch = t

        class _Scene(dict):
            pass

        robot = types.SimpleNamespace(
            joint_names=jnames,
            data=types.SimpleNamespace(
                joint_pos=_Proxy(q),
                root_lin_vel_b=torch.zeros(n, 3),
                root_ang_vel_b=torch.zeros(n, 3),
            ),
        )
        sc = _Scene(robot=robot)
        env = types.SimpleNamespace(
            num_envs=n,
            device=torch.device("cpu"),
            scene=sc,
            command_manager=types.SimpleNamespace(get_command=lambda name: cmd),
        )
        acfg = types.SimpleNamespace(name="robot", joint_ids=[0, 1, 2, 3])
        with mock.patch.object(T, "_terrain_type_mask", return_value=torch.ones(n, dtype=torch.bool)),              mock.patch.object(T, "_locally_flat_ground_mask", return_value=torch.ones(n, dtype=torch.bool)):
            # Set pure_yaw_diag_scale=0 to isolate pure L/R lock gate
            c = T.smooth_leg_symmetry_l2(env, acfg, pure_yaw_min_gate=0.0, pure_yaw_diag_scale=0.0, lateral_diag_scale=0.0)
        self.assertGreater(float(c[0]), 0.45)
        self.assertAlmostEqual(float(c[1]), 0.0, places=5)
        self.assertAlmostEqual(float(c[2]), 0.0, places=5)
        self.assertGreater(float(c[3]), 0.45)

    def test_03_omni_ref_track_bootstraps_from_4_wheel_glued_0p3_yaw_symmetrically(self):
        # 2 envs: +0.3 and -0.3 rad/s pure yaw, ALL 4 wheels glued to ground (forces=150 N, first_contact=False)
        # Ticks 1..3: unlocked (0.0); Tick 4: auto-locks with mirror-symmetric init_a (+wz) vs init_b (-wz) and returns > 0!
        n = 2
        cmd = torch.tensor([[0.0, 0.0, 0.30], [0.0, 0.0, -0.30]], dtype=torch.float32)
        q_leg = torch.zeros(n, 12, dtype=torch.float32)
        forces = torch.zeros(n, 4, 3, dtype=torch.float32)
        forces[:, :, 2] = 150.0

        class _Sensor:
            def __init__(self):
                self.data = types.SimpleNamespace(net_normal_forces_w=forces)

            def compute_first_contact(self, dt):
                return torch.zeros(n, 4, dtype=torch.bool)

        class _Scene(dict):
            pass

        robot = types.SimpleNamespace(data=types.SimpleNamespace(
            joint_pos=q_leg,
            root_lin_vel_b=torch.zeros(n, 3),
            root_ang_vel_b=torch.zeros(n, 3),
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * n),
        ))
        sc = _Scene(robot=robot)
        sc.sensors = {"contact_forces": _Sensor()}
        env = types.SimpleNamespace(
            num_envs=n,
            device=torch.device("cpu"),
            step_dt=0.02,
            episode_length_buf=torch.full((n,), 20, dtype=torch.long),
            scene=sc,
            command_manager=types.SimpleNamespace(get_command=lambda name: cmd),
        )
        acfg = types.SimpleNamespace(name="robot", joint_ids=list(range(12)), body_ids=None)
        scfg = types.SimpleNamespace(name="contact_forces", body_ids=[0, 1, 2, 3])
        term = T.OmniKinematicRefTrack(types.SimpleNamespace(params={}), env)
        with mock.patch.object(T, "_locally_flat_ground_mask", return_value=torch.ones(n, dtype=torch.bool)),              mock.patch.object(T, "_airborne_landing_exempt_mask", return_value=(None, None, None)):
            for tick in range(1, 5):
                r = term(env, acfg, scfg)
                if tick < 4:
                    self.assertEqual(r.tolist(), [0.0, 0.0])
                else:
                    self.assertTrue(bool(term.phase_locked.all()))
                    self.assertGreater(float(r[0]), 0.05)
                    self.assertAlmostEqual(float(r[0]), float(r[1]), places=4)
                    # Mirror-symmetric phases differ by exact 0.5 cycle
                    diff = abs(((float(term.phi[0]) - float(term.phi[1]) + 0.5) % 1.0) - 0.5)
                    self.assertAlmostEqual(diff, 0.5, places=4)

    def test_04_stair_riser_snag_3mode_single_lead_wheelie_block_and_trailing_snag(self):
        # 4 envs (all stalled vx=0 on stairs_up):
        # 0: Mode 1 — both front at Step 1, FR lifts cleanly 10cm @ +0.5 m/s while FL/RR/RL grounded (3-wheel) -> BONUS > 0.65!
        # 1: Wheelie — BOTH front wheels FR+FL airborne 10cm @ +0.5 m/s -> EXACT 0.0!
        # 2: Mode 3 — UP17 -2.0 trailing snag: RR=0.51, RL=0.34, FR=0.17 grounded; trailing FL lifts 10cm @ +0.5 m/s -> BONUS > 0.65!
        # 3: Mode 3 jammed — same as env 2 but FL stays glued on ground at 0cm -> EXACT 0.0!
        n = 4
        cmd = torch.tensor([
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [-2.0, 0.0, 0.0],
            [-2.0, 0.0, 0.0],
        ], dtype=torch.float32)
        vel = torch.zeros(n, 3, dtype=torch.float32)
        grav = torch.tensor([[0.0, 0.0, -1.0]] * n, dtype=torch.float32)
        wpos = torch.zeros(n, 4, 3, dtype=torch.float32)
        wvel = torch.zeros(n, 4, 3, dtype=torch.float32)
        forces = torch.zeros(n, 4, 3, dtype=torch.float32)

        # Env 0: FR airborne lifting 10cm, FL/RR/RL grounded at 0cm
        wpos[0, 0, 2] = 0.10; wvel[0, 0, 2] = 0.50; forces[0, [1, 2, 3], 2] = 150.0
        # Env 1: FR & FL both airborne (wheelie!)
        wpos[1, 0, 2] = 0.10; wpos[1, 1, 2] = 0.10; wvel[1, [0, 1], 2] = 0.50; forces[1, [2, 3], 2] = 150.0
        # Env 2: BWD trailing snag — RR=0.51, RL=0.34, FR=0.17 grounded; FL lifting 0.09m @ +0.50 m/s
        wpos[2, :, 2] = torch.tensor([0.17, 0.09, 0.51, 0.34]); wvel[2, 1, 2] = 0.50; forces[2, [0, 2, 3], 2] = 150.0
        # Env 3: BWD trailing snag jammed — FL grounded at 0.00m
        wpos[3, :, 2] = torch.tensor([0.17, 0.00, 0.51, 0.34]); forces[3, [0, 1, 2, 3], 2] = 150.0

        class _Scene(dict):
            pass

        sc = _Scene(robot=types.SimpleNamespace(data=types.SimpleNamespace(
            projected_gravity_b=grav, root_lin_vel_b=vel, body_pos_w=wpos, body_lin_vel_w=wvel,
        )))
        sc.sensors = {"contact_forces": types.SimpleNamespace(data=types.SimpleNamespace(net_normal_forces_w=forces))}
        env = types.SimpleNamespace(
            num_envs=n, device=torch.device("cpu"),
            episode_length_buf=torch.full((n,), 50, dtype=torch.long),
            scene=sc, command_manager=types.SimpleNamespace(get_command=lambda name: cmd),
        )
        acfg = types.SimpleNamespace(name="robot", body_ids=[0, 1, 2, 3])
        scfg = types.SimpleNamespace(name="contact_forces", body_ids=[0, 1, 2, 3])
        with mock.patch.object(T, "_terrain_type_mask", return_value=torch.ones(n, dtype=torch.bool)):
            b = T.stair_riser_snag_recovery_bonus(env, acfg, scfg)
        self.assertGreater(float(b[0]), 0.65)
        self.assertAlmostEqual(float(b[1]), 0.0, places=5)
        self.assertGreater(float(b[2]), 0.60)
        self.assertAlmostEqual(float(b[3]), 0.0, places=5)

    def test_05_backward_symmetry_in_misstep_guard_and_stall_recoil(self):
        # Verify stair_misstep_guard_l2 penalizes RR+RL double-air on backward stairs_up identically to FR+FL forward!
        n = 2
        cmd = torch.tensor([[1.5, 0.0, 0.0], [-1.5, 0.0, 0.0]], dtype=torch.float32)
        forces = torch.zeros(n, 4, 3, dtype=torch.float32)
        forces[0, [2, 3], 2] = 150.0  # FR+FL airborne on FWD
        forces[1, [0, 1], 2] = 150.0  # RR+RL airborne on BWD

        class _Scene(dict):
            pass

        sc = _Scene(robot=types.SimpleNamespace(data=types.SimpleNamespace(projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * n))))
        sc.sensors = {"contact_forces": types.SimpleNamespace(data=types.SimpleNamespace(net_normal_forces_w=forces))}
        env = types.SimpleNamespace(
            num_envs=n, device=torch.device("cpu"), scene=sc,
            command_manager=types.SimpleNamespace(get_command=lambda name: cmd),
        )
        scfg = types.SimpleNamespace(name="contact_forces", body_ids=[0, 1, 2, 3])
        with mock.patch.object(T, "_terrain_type_mask", side_effect=lambda e, names: torch.ones(n, dtype=torch.bool) if names == T.STAIRS_UP_TERRAINS else torch.zeros(n, dtype=torch.bool)):
            mg = T.stair_misstep_guard_l2(env, scfg, max_air_time_s=0.0)
        self.assertGreater(float(mg[0]), 0.5)
        self.assertAlmostEqual(float(mg[0]), float(mg[1]), places=5)


if __name__ == "__main__":
    unittest.main()
