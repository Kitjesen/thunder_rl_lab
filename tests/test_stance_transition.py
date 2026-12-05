"""Offline unit tests for Thunder V5 standing 3-point-support X (><) <-> Elbow (>>) transition.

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
    Q_MAX,
    Q_MIN,
    ROBOT_TOTAL_MASS_KG,
    X_HEIGHT,
    X_POSE,
    StanceTransitionController,
    ThunderV5Kinematics,
    solve_vertical_support_forces,
)


class StanceTransitionUnitTests(unittest.TestCase):
    def setUp(self):
        self.kin = ThunderV5Kinematics()

    def test_total_mass_and_nominal_stance_heights_match_urdf(self):
        self.assertAlmostEqual(ROBOT_TOTAL_MASS_KG, 49.1521189, places=4)
        x_feet, x_com = self.kin.fk_feet_and_com(X_POSE)
        e_feet, e_com = self.kin.fk_feet_and_com(E_POSE)
        # Four wheels coplanar within 0.5 mm and matching nominal contact heights (wheel center z_b = 0.10 - H)
        self.assertLess(float(np.ptp(x_feet[:, 2])), 5e-4)
        self.assertLess(float(np.ptp(e_feet[:, 2])), 5e-4)
        self.assertAlmostEqual(float(0.10 - x_feet[:, 2].mean()), X_HEIGHT, delta=0.004)
        self.assertAlmostEqual(float(0.10 - e_feet[:, 2].mean()), E_HEIGHT, delta=0.004)
        # X stance front/rear wheel X symmetry; Elbow stance front wheel leads rear wheel cleanly
        self.assertAlmostEqual(float(x_feet[0, 0]), -float(x_feet[2, 0]), places=3)
        self.assertAlmostEqual(float(e_feet[0, 0]), 0.3826, places=3)
        self.assertAlmostEqual(float(e_feet[2, 0]), -0.2723, places=3)
        self.assertAlmostEqual(float(x_com[0]), 0.0004, delta=0.002)
        self.assertAlmostEqual(float(e_com[0]), -0.0227, delta=0.002)

    def test_analytical_jacobian_matches_finite_difference_on_both_branches(self):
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

    def test_ik_roundtrip_preserves_x_and_elbow_branches(self):
        for pose in (X_POSE, E_POSE):
            feet, _ = self.kin.fk_feet_and_com(pose)
            for leg_i in range(4):
                seed = pose[3 * leg_i : 3 * leg_i + 3]
                target = feet[leg_i] + np.array([-0.06, 0.04, 0.03])
                q_sol = self.kin.solve_leg_ik(leg_i, target, seed)
                self.assertTrue(np.all(q_sol >= Q_MIN[3 * leg_i : 3 * leg_i + 3] - 1e-9))
                self.assertTrue(np.all(q_sol <= Q_MAX[3 * leg_i : 3 * leg_i + 3] + 1e-9))
                err = float(np.linalg.norm(self.kin.fk_leg(leg_i, q_sol) - target))
                self.assertLess(err, 1e-4)

    def test_support_forces_balance_gravity_and_moments_on_3_and_4_legs(self):
        feet, com = self.kin.fk_feet_and_com(X_POSE)
        for grounded, test_com in (
            (np.array([True, True, True, True]), com[:2]),
            (np.array([True, True, False, True]), np.array([0.10, 0.08])),
            (np.array([True, True, True, False]), np.array([0.10, -0.08])),
        ):
            fz = solve_vertical_support_forces(feet, test_com, grounded)
            self.assertAlmostEqual(float(fz.sum()), 49.1521189 * 9.81, places=2)
            self.assertAlmostEqual(float((feet[:, 0] * fz).sum() / fz.sum()), float(test_com[0]), places=4)
            self.assertAlmostEqual(float((feet[:, 1] * fz).sum() / fz.sum()), float(test_com[1]), places=4)
            self.assertTrue(np.all(fz[grounded] > 20.0))
            self.assertTrue(np.all(fz[~grounded] == 0.0))

    def test_fsm_bidirectional_bounds_and_realtime_speed(self):
        for direction in ("x_to_elbow", "elbow_to_x"):
            ctrl = StanceTransitionController(direction=direction, kin=self.kin)
            q_init = X_POSE if direction == "x_to_elbow" else E_POSE
            ctrl.reset(q12_init=q_init, qw_init=np.zeros(4))
            t0 = time.perf_counter()
            n_steps = int(round((ctrl.total_duration + 0.2) / 0.02))
            seen_phases = []
            cmd = None
            for _ in range(n_steps):
                cmd = ctrl.step(0.02, q_init, np.zeros(4), 0.0, 0.0, 0.0, 0.0)
                if not seen_phases or seen_phases[-1] != cmd.phase:
                    seen_phases.append(cmd.phase)
                self.assertTrue(np.all(np.isfinite(cmd.q_leg_des)))
                self.assertTrue(np.all(cmd.q_leg_des >= Q_MIN - 1e-9))
                self.assertTrue(np.all(cmd.q_leg_des <= Q_MAX + 1e-9))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_steps
            self.assertLess(elapsed_ms, 5.0)
            self.assertTrue(cmd.done)
            self.assertEqual(
                seen_phases,
                ["SETTLE", "SHIFT_FOR_RR", "FLIP_RR", "SHIFT_FOR_RL", "FLIP_RL", "RECENTER", "DONE"],
            )


if __name__ == "__main__":
    unittest.main()
