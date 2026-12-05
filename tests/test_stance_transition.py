"""Offline unit tests for Thunder V5 4-wheel-grounded symmetric X (><) <-> Elbow (>>) transition.

Run locally without Isaac Lab / MuJoCo:
    PYTHONPATH=source python -m unittest tests.test_stance_transition -v
"""
from __future__ import annotations

import time
import unittest

import numpy as np

from thunder_lab3.control.stance_transition import (
    E_HEIGHT,
    E_POSE,
    LEG_KD,
    LEG_KP,
    Q_MAX,
    Q_MIN,
    ROBOT_TOTAL_MASS_KG,
    X_HEIGHT,
    X_POSE,
    StanceTransitionController,
    ThunderV5Kinematics,
    build_4wheel_x_to_elbow_manifold,
    solve_vertical_support_forces,
)


class StanceTransitionUnitTests(unittest.TestCase):
    def setUp(self):
        self.kin = ThunderV5Kinematics()

    def test_total_mass_and_nominal_stance_heights_match_urdf(self):
        self.assertAlmostEqual(ROBOT_TOTAL_MASS_KG, 49.1521189, places=4)
        x_feet, x_com = self.kin.fk_feet_and_com(X_POSE)
        e_feet, e_com = self.kin.fk_feet_and_com(E_POSE)
        self.assertLess(float(np.ptp(x_feet[:, 2])), 5e-4)
        self.assertLess(float(np.ptp(e_feet[:, 2])), 5e-4)
        self.assertAlmostEqual(float(0.10 - x_feet[:, 2].mean()), X_HEIGHT, delta=0.004)
        self.assertAlmostEqual(float(0.10 - e_feet[:, 2].mean()), E_HEIGHT, delta=0.004)
        self.assertAlmostEqual(float(x_com[0]), 0.0004, delta=0.002)
        self.assertAlmostEqual(float(e_com[0]), -0.0227, delta=0.002)

    def test_4wheel_manifold_is_coplanar_symmetric_bounded_and_exact_at_endpoints(self):
        q_grid, feet_grid = build_4wheel_x_to_elbow_manifold(self.kin)
        # Exact endpoints
        np.testing.assert_allclose(q_grid[0], X_POSE, atol=1e-12)
        np.testing.assert_allclose(q_grid[-1], E_POSE, atol=1e-12)
        # Strict joint limits throughout
        self.assertTrue(np.all(q_grid >= Q_MIN[None, :] - 1e-9))
        self.assertTrue(np.all(q_grid <= Q_MAX[None, :] + 1e-9))
        # Exact 4-wheel floor coplanarity (< 0.5 mm across entire flip!)
        z_ptp = np.ptp(feet_grid[:, :, 2], axis=1)
        self.assertLess(float(z_ptp.max()), 5e-4)
        # Exact L/R sagittal symmetry on rear legs (q_RL == -q_RR) and smooth continuity
        np.testing.assert_allclose(q_grid[:, 9:12], -q_grid[:, 6:9], atol=1e-12)
        max_step_dq = float(np.abs(np.diff(q_grid, axis=0)).max())
        self.assertLess(max_step_dq, 0.08)
        # Rear wheels stay behind rear hips during crossing and wheelbase stays strictly monotonic W_X -> W_E!
        wb = feet_grid[:, 0, 0] - feet_grid[:, 2, 0]
        self.assertGreater(float(wb.min()), 0.65)
        self.assertLess(float(wb.max()), 0.73)
        self.assertTrue(np.all(np.diff(wb) <= 1e-4))

    def test_reverse_manifold_is_exact_time_reversal(self):
        c_fwd = StanceTransitionController("x_to_elbow", kin=self.kin)
        c_rev = StanceTransitionController("elbow_to_x", kin=self.kin)
        np.testing.assert_allclose(c_rev.q_grid, c_fwd.q_grid[::-1], atol=1e-12)
        np.testing.assert_allclose(c_rev.feet_grid, c_fwd.feet_grid[::-1], atol=1e-12)

    def test_analytical_jacobian_matches_finite_difference(self):
        eps = 1e-6
        for pose in (X_POSE, E_POSE):
            for leg_i in range(4):
                q3 = pose[3 * leg_i : 3 * leg_i + 3]
                J = self.kin.leg_jacobian(leg_i, q3)
                J_fd = np.zeros((3, 3), dtype=np.float64)
                for k in range(3):
                    dq = np.zeros(3); dq[k] = eps
                    J_fd[:, k] = (self.kin.fk_leg(leg_i, q3 + dq) - self.kin.fk_leg(leg_i, q3 - dq)) / (2.0 * eps)
                np.testing.assert_allclose(J, J_fd, atol=1e-5, rtol=1e-5)

    def test_fsm_bidirectional_always_4wheel_grounded_standard_gains_and_realtime(self):
        for direction in ("x_to_elbow", "elbow_to_x"):
            ctrl = StanceTransitionController(direction=direction, kin=self.kin)
            q_init = X_POSE if direction == "x_to_elbow" else E_POSE
            ctrl.reset(q12_init=q_init, qw_init=np.zeros(4))
            t0 = time.perf_counter()
            n_steps = int(round((ctrl.total_duration + 0.1) / 0.02))
            seen_phases = []
            cmd = None
            for _ in range(n_steps):
                cmd = ctrl.step(0.02, q_init, np.zeros(4), 0.0, 0.0, 0.0, 0.0)
                if not seen_phases or seen_phases[-1] != cmd.phase:
                    seen_phases.append(cmd.phase)
                self.assertEqual(cmd.leg_kp, LEG_KP)
                self.assertEqual(cmd.leg_kd, LEG_KD)
                self.assertTrue(bool(cmd.grounded.all()))
                # Rear wheels must stay strictly stationary on the ground (zero world angular roll!)
                for r_idx in (2, 3):
                    theta_world = q_init[3 * r_idx + 1] + q_init[3 * r_idx + 2] + cmd.q_wheel_des[r_idx]
                    self.assertAlmostEqual(float(theta_world), float(ctrl.wheel_ref_sum[r_idx]), places=9)
                self.assertTrue(np.all(np.isfinite(cmd.q_leg_des)))
                self.assertTrue(np.all(cmd.q_leg_des >= Q_MIN - 1e-9))
                self.assertTrue(np.all(cmd.q_leg_des <= Q_MAX + 1e-9))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_steps
            self.assertLess(elapsed_ms, 2.0)
            self.assertTrue(cmd.done)
            self.assertEqual(seen_phases, ["ENTRY_BLEND", "ROLL_FLIP", "DONE"])


if __name__ == "__main__":
    unittest.main()
