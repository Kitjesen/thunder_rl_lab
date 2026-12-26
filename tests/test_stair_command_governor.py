"""Offline unit tests for the onboard proprioceptive + optional-lookahead StairCommandGovernor."""
from __future__ import annotations

import math
import time
import unittest
import numpy as np

from thunder_lab3.control import ELBOW_STAND_CALF_RAD, StairCommandGovernor


class StairCommandGovernorTests(unittest.TestCase):
    def test_flat_sprint_estop_and_reaccel_never_false_trigger(self):
        gov = StairCommandGovernor()
        v_w = 0.0
        for k in range(250):  # 5.0 s: 0->2.5 sprint, 2.5->0 E-stop, 0->2.0 re-accel
            if k < 110:
                cmd = np.array([2.5, 0.0, 0.0])
            elif k < 170:
                cmd = np.array([0.0, 0.0, 0.0])
            else:
                cmd = np.array([2.0, 0.0, 0.0])
            v_w = 0.78 * v_w + 0.22 * cmd[0]
            out = gov.filter(cmd, v_wheel_mps=v_w, pitch_deg=-0.4, calf_dev_deg=2.5, dt=0.02, v_front_wheel_mps=v_w)
            self.assertAlmostEqual(out[0], cmd[0], places=6)
            self.assertEqual(gov.blend, 0.0)
            self.assertFalse(gov.in_stair_mode)

    def test_instant_impact_pulse_and_flat_landing_release(self):
        gov = StairCommandGovernor()
        cmd = np.array([1.4, 0.15, -0.25])
        # Smooth approach on flat for 0.6 s
        for _ in range(30):
            out = gov.filter(cmd, v_wheel_mps=1.35, pitch_deg=-0.3, calf_dev_deg=3.0, dt=0.02, v_front_wheel_mps=1.35)
            self.assertAlmostEqual(out[0], 1.4, places=6)

        # Sudden 1-frame front-wheel riser impact at 1.35 m/s -> adaptive deep decompression pulse (~0.15 m/s)
        out_hit = gov.filter(cmd, v_wheel_mps=0.55, pitch_deg=-0.4, calf_dev_deg=4.0, dt=0.02, v_front_wheel_mps=0.45)
        self.assertTrue(gov.in_stair_mode)
        self.assertGreaterEqual(out_hit[0], 0.10)
        self.assertLessEqual(out_hit[0], 0.25)
        self.assertAlmostEqual(out_hit[1], 0.15, places=6)
        self.assertAlmostEqual(out_hit[2], -0.25, places=6)

        # After 0.14 s decompression pulse expires, transitions cleanly to 0.85 m/s stair climb
        for _ in range(10):
            out = gov.filter(cmd, v_wheel_mps=0.50, pitch_deg=-5.0, calf_dev_deg=28.0, dt=0.02, v_front_wheel_mps=0.45)
        self.assertAlmostEqual(out[0], 0.85, places=4)

        # Long 10 s flight must not saturate internal timers
        for _ in range(500):
            out = gov.filter(cmd, v_wheel_mps=0.75, pitch_deg=-18.0, calf_dev_deg=24.0, dt=0.02, v_front_wheel_mps=0.75)
        self.assertAlmostEqual(out[0], 0.85, places=4)

        # Flat top landing: wheels track effective cmd -> releases back to 1.40 <= 1.0 s
        v_w = 0.85
        for _ in range(50):
            out = gov.filter(cmd, v_wheel_mps=v_w, pitch_deg=-0.5, calf_dev_deg=2.0, dt=0.02, v_front_wheel_mps=v_w)
            v_w = 0.85 * v_w + 0.15 * out[0]
        self.assertFalse(gov.in_stair_mode)
        self.assertAlmostEqual(out[0], 1.4, places=4)

    def test_optional_forward_lookahead_pre_decelerates_and_releases(self):
        gov = StairCommandGovernor()
        cmd = np.array([1.4, 0.0, 0.0])
        # Far from obstacle (> 0.55 m): 100% pass-through
        for _ in range(15):
            out = gov.filter(cmd, v_wheel_mps=1.4, pitch_deg=0.0, calf_dev_deg=2.0, dt=0.02, front_obstacle_dist_m=1.2)
            self.assertAlmostEqual(out[0], 1.4, places=6)
        # Within 0.55 m of Step 0: pre-decelerates smoothly to 0.80 m/s BEFORE impact
        for _ in range(15):
            out = gov.filter(cmd, v_wheel_mps=1.1, pitch_deg=0.0, calf_dev_deg=2.0, dt=0.02, front_obstacle_dist_m=0.35)
        self.assertAlmostEqual(out[0], 0.80, places=4)
        # Path clears (> 0.55 m): ramps smoothly back up to 1.40 m/s
        for _ in range(15):
            out = gov.filter(cmd, v_wheel_mps=1.1, pitch_deg=0.0, calf_dev_deg=2.0, dt=0.02, front_obstacle_dist_m=2.0)
        self.assertAlmostEqual(out[0], 1.40, places=4)

    def test_low_speed_and_reverse_commands_pass_through(self):
        gov = StairCommandGovernor()
        for vx in (-0.80, 0.0, 0.50, 0.85):
            cmd = np.array([vx, 0.3, -0.4])
            out = gov.filter(cmd, v_wheel_mps=0.2, pitch_deg=-22.0, calf_dev_deg=40.0, dt=0.02)
            np.testing.assert_allclose(out, cmd, atol=1e-9)

    def test_raw_sensor_helper_and_realtime_budget(self):
        gov = StairCommandGovernor()
        cmd = np.array([1.2, 0.0, 0.0])
        calf_step = ELBOW_STAND_CALF_RAD.copy()
        calf_step[0] -= math.radians(25.0)
        wvel = np.array([5.0, -5.0, 5.0, -5.0])  # 0.5 m/s rim speed
        t0 = time.perf_counter()
        for _ in range(100):
            out = gov.filter_from_sensors(cmd, calf_step, wvel, pitch_rad=math.radians(-14.0), dt=0.02)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
        self.assertAlmostEqual(out[0], 0.85, places=4)
        self.assertLess(avg_ms, 0.5)


if __name__ == "__main__":
    unittest.main()
