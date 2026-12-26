"""Offline unit tests for the onboard proprioceptive StairCommandGovernor."""
from __future__ import annotations

import math
import time
import unittest
import numpy as np

from thunder_lab3.control import ELBOW_STAND_CALF_RAD, StairCommandGovernor


class StairCommandGovernorTests(unittest.TestCase):
    def test_flat_sprint_and_startup_accel_never_false_trigger(self):
        gov = StairCommandGovernor()
        cmd = np.array([2.5, 0.0, 0.0])
        for k in range(150):  # 3.0 s of 0 -> 2.5 m/s flat ramp-up & steady sprint
            v_w = min(2.5, k * 0.14)  # ramps to 2.5 m/s in ~0.36 s
            out = gov.filter(cmd, v_wheel_mps=v_w, pitch_deg=-0.5, calf_dev_deg=2.5, dt=0.02)
            self.assertAlmostEqual(out[0], 2.5, places=6)
            self.assertEqual(gov.blend, 0.0)
            self.assertFalse(gov.in_stair_mode)

    def test_stair_entry_engages_smoothly_and_releases_on_flat_landing(self):
        gov = StairCommandGovernor()
        cmd = np.array([1.4, 0.15, -0.25])
        # Approach on flat for 0.6 s
        for _ in range(30):
            out = gov.filter(cmd, v_wheel_mps=1.35, pitch_deg=-0.3, calf_dev_deg=3.0, dt=0.02)
            self.assertAlmostEqual(out[0], 1.4, places=6)

        # Hit Step 1: calf lifts 28 deg + wheel slows; governor must reach 0.85 within 0.2 s
        for _ in range(10):
            out = gov.filter(cmd, v_wheel_mps=0.55, pitch_deg=-3.0, calf_dev_deg=28.0, dt=0.02)
        self.assertTrue(gov.in_stair_mode)
        self.assertAlmostEqual(out[0], 0.85, places=4)
        # Lateral & yaw commands are always untouched
        self.assertAlmostEqual(out[1], 0.15, places=6)
        self.assertAlmostEqual(out[2], -0.25, places=6)

        # Mid-stair pitched hold for a long 10 s flight (must never saturate internal timers!)
        for _ in range(500):
            out = gov.filter(cmd, v_wheel_mps=0.75, pitch_deg=-18.0, calf_dev_deg=24.0, dt=0.02)
        self.assertAlmostEqual(out[0], 0.85, places=4)

        # Back on flat top landing: wheels track effective command with realistic lag -> releases cleanly <= 1.0 s
        v_w = 0.85
        for _ in range(50):
            out = gov.filter(cmd, v_wheel_mps=v_w, pitch_deg=-0.5, calf_dev_deg=2.0, dt=0.02)
            v_w = 0.85 * v_w + 0.15 * out[0]
        self.assertFalse(gov.in_stair_mode)
        self.assertAlmostEqual(out[0], 1.4, places=4)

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
