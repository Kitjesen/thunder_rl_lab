"""Hardware-deployable onboard proprioceptive stair speed governor for Thunder V5.

Sits directly upstream of the locomotion policy's velocity command input ``[vx, vy, wz]``:
- On flat ground (0..2.5 m/s cruise, sprint, lateral strafe, spot-yaw): 100% pass-through.
- On stair entry (detected purely from onboard calf joint encoders + wheel encoders + IMU
  pitch, with zero vision/lidar): smoothly caps policy ``cmd_vx`` to ``0.85 m/s`` so the
  blind policy stays inside its optimal diagonal stair-trot regime instead of freezing
  against risers at ``1.2–2.0 m/s``.
- On reaching a flat landing: smoothly releases back to full commanded speed.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

# Exact Thunder V5 All-Elbow (>>) standing calf angles [FR, FL, RR, RL] in radians.
ELBOW_STAND_CALF_RAD = np.array([1.76, -1.76, -4.44, 4.44], dtype=np.float64)
WHEEL_SIGNS = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
WHEEL_RADIUS_M = 0.10


@dataclass(frozen=True)
class StairGovernorConfig:
    """Tunable parameters for the proprioceptive stair command governor."""

    cap_vx_mps: float = 0.85
    step_calf_deg: float = 19.0
    release_calf_hysteresis_deg: float = 4.0
    hold_pitch_deg: float = 6.0
    wheel_block_ratio: float = 0.62
    wheel_block_max_mps: float = 0.92
    startup_accel_delta_mps: float = 0.35
    startup_grace_s: float = 0.45
    engage_delay_s: float = 0.04
    engage_tau_s: float = 0.08
    release_delay_s: float = 0.45
    release_tau_s: float = 0.35
    wheel_radius_m: float = WHEEL_RADIUS_M


class StairCommandGovernor:
    """Zero-dependency 50 Hz command governor using only onboard IMU and joint/wheel encoders."""

    def __init__(
        self,
        cfg: StairGovernorConfig | None = None,
        stand_calf_rad: np.ndarray | None = None,
    ):
        self.cfg = cfg or StairGovernorConfig()
        self.stand_calf_rad = (
            np.asarray(stand_calf_rad, dtype=np.float64).reshape(4)
            if stand_calf_rad is not None
            else ELBOW_STAND_CALF_RAD.copy()
        )
        self.reset()

    def reset(self) -> None:
        self.blend: float = 0.0
        self.in_stair_mode: bool = False
        self._step_timer: float = 0.0
        self._clear_timer: float = 0.0
        self._cmd_start_timer: float = 0.0
        self._prev_cmd_vx: float = 0.0

    def filter(
        self,
        cmd_xyz: np.ndarray,
        v_wheel_mps: float,
        pitch_deg: float,
        calf_dev_deg: float,
        dt: float = 0.02,
    ) -> np.ndarray:
        """Filter raw ``[vx, vy, wz]`` command using precomputed scalar onboard metrics."""
        out = np.asarray(cmd_xyz, dtype=np.float64).copy()
        vx_c = float(out[0])
        c = self.cfg

        if vx_c - self._prev_cmd_vx > c.startup_accel_delta_mps:
            self._cmd_start_timer = c.startup_grace_s
        self._prev_cmd_vx = vx_c
        if self._cmd_start_timer > 0.0:
            self._cmd_start_timer = max(0.0, self._cmd_start_timer - dt)

        if vx_c <= c.cap_vx_mps:
            self.in_stair_mode = False
            self._step_timer = 0.0
            self.blend = max(0.0, self.blend - dt / max(c.release_tau_s, 1.0e-3))
            return out

        stepping = calf_dev_deg >= c.step_calf_deg
        eff_vx_prev = vx_c * (1.0 - self.blend) + c.cap_vx_mps * self.blend
        wheel_blocked = (
            self._cmd_start_timer <= 0.0
            and v_wheel_mps < c.wheel_block_ratio * eff_vx_prev
            and v_wheel_mps < c.wheel_block_max_mps
        )

        if stepping or wheel_blocked:
            self._step_timer = min(c.engage_delay_s, self._step_timer + dt)
        else:
            self._step_timer = max(0.0, self._step_timer - 2.0 * dt)

        if self._step_timer >= c.engage_delay_s:
            self.in_stair_mode = True
            self._clear_timer = 0.0
        elif self.in_stair_mode:
            keep_calf = c.step_calf_deg - c.release_calf_hysteresis_deg
            if abs(pitch_deg) >= c.hold_pitch_deg or calf_dev_deg >= keep_calf:
                self._clear_timer = 0.0
            else:
                self._clear_timer += dt
                if self._clear_timer >= c.release_delay_s:
                    self.in_stair_mode = False

        if self.in_stair_mode:
            self.blend = min(1.0, self.blend + dt / max(c.engage_tau_s, 1.0e-3))
        else:
            self.blend = max(0.0, self.blend - dt / max(c.release_tau_s, 1.0e-3))

        out[0] = vx_c * (1.0 - self.blend) + c.cap_vx_mps * self.blend
        return out

    def filter_from_sensors(
        self,
        cmd_xyz: np.ndarray,
        calf_angles_rad: np.ndarray,
        wheel_vel_rad_s: np.ndarray,
        pitch_rad: float,
        dt: float = 0.02,
    ) -> np.ndarray:
        """Direct hardware helper from raw ``[FR, FL, RR, RL]`` calf & wheel encoders + IMU pitch."""
        calf = np.asarray(calf_angles_rad, dtype=np.float64).reshape(4)
        wvel = np.asarray(wheel_vel_rad_s, dtype=np.float64).reshape(4)
        v_wheel_mps = float(np.mean(wvel * WHEEL_SIGNS * self.cfg.wheel_radius_m))
        calf_dev_deg = float(np.degrees(np.abs(calf - self.stand_calf_rad)).max())
        pitch_deg = math.degrees(float(pitch_rad))
        return self.filter(cmd_xyz, v_wheel_mps, pitch_deg, calf_dev_deg, dt=dt)
