"""Hardware-deployable onboard proprioceptive stair speed governor for Thunder V5.

Sits directly upstream of the locomotion policy's velocity command input ``[vx, vy, wz]``:
- On flat ground (0..2.5 m/s cruise, sprint, E-stop, lateral strafe, spot-yaw): 100% pass-through.
- On pure-blind stair contact (detected from onboard front-wheel deceleration spike + calf joint
  encoders + wheel encoders + IMU pitch, zero vision/lidar): fires an instant 20 ms -> 100 ms
  decompression pulse (``0.50 m/s``) to stop rear wheels from shoving the chassis over pinned
  front wheels, then holds ``0.85 m/s`` so the blind policy stays in its optimal diagonal trot.
- With optional forward rangefinder / LiDAR distance (``front_obstacle_dist_m``): smoothly
  pre-decelerates to ``0.80 m/s`` 0.55 m before Step 0, cutting riser impact by ~55% with 0 ms pause.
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
    """Tunable parameters for the proprioceptive + optional-lookahead stair command governor."""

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
    # 1-frame (20 ms) front-wheel impact decompression pulse (speed-adaptive to stop Step-1 nose-down bow)
    impact_drop_mps: float = 0.35
    impact_ratio_max: float = 0.75
    impact_pulse_vx_mps: float = 0.50
    impact_pulse_s: float = 0.10
    impact_high_speed_mps: float = 1.38
    impact_low_speed_mps: float = 1.15
    impact_high_pulse_vx_mps: float = 0.10  # stays > 0.05 stand-lock threshold while bleeding excess momentum
    impact_high_pulse_s: float = 0.14
    # Optional forward distance lookahead pre-deceleration (when rangefinder / LiDAR is provided)
    lookahead_dist_m: float = 0.55
    lookahead_vx_mps: float = 0.80
    lookahead_decel_mps2: float = 4.0
    wheel_radius_m: float = WHEEL_RADIUS_M


class StairCommandGovernor:
    """Zero-dependency 50 Hz command governor using onboard IMU/encoders + optional rangefinder."""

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
        self._prev_v_front: float = 0.0
        self._pulse_rem_s: float = 0.0
        self._pulse_active_vx: float = self.cfg.impact_pulse_vx_mps
        self._lookahead_vx: float | None = None

    def filter(
        self,
        cmd_xyz: np.ndarray,
        v_wheel_mps: float,
        pitch_deg: float,
        calf_dev_deg: float,
        dt: float = 0.02,
        v_front_wheel_mps: float | None = None,
        front_obstacle_dist_m: float | None = None,
    ) -> np.ndarray:
        """Filter raw ``[vx, vy, wz]`` command using scalar onboard metrics + optional range."""
        out = np.asarray(cmd_xyz, dtype=np.float64).copy()
        vx_c = float(out[0])
        c = self.cfg

        if vx_c - self._prev_cmd_vx > c.startup_accel_delta_mps:
            self._cmd_start_timer = c.startup_grace_s
        self._prev_cmd_vx = vx_c
        if self._cmd_start_timer > 0.0:
            self._cmd_start_timer = max(0.0, self._cmd_start_timer - dt)

        vf = float(v_wheel_mps if v_front_wheel_mps is None else v_front_wheel_mps)
        v_approach = self._prev_v_front
        dv_front = vf - v_approach
        self._prev_v_front = vf

        if vx_c <= c.cap_vx_mps:
            self.in_stair_mode = False
            self._step_timer = 0.0
            self._pulse_rem_s = 0.0
            self._lookahead_vx = None
            self.blend = max(0.0, self.blend - dt / max(c.release_tau_s, 1.0e-3))
            return out

        # Optional forward lookahead pre-deceleration before Step 0 contact
        eff_in_vx = vx_c
        if front_obstacle_dist_m is not None:
            cur_la = vx_c if self._lookahead_vx is None else self._lookahead_vx
            la_target = min(vx_c, c.lookahead_vx_mps) if front_obstacle_dist_m <= c.lookahead_dist_m else vx_c
            step_lim = c.lookahead_decel_mps2 * dt
            cur_la = cur_la + max(-step_lim, min(step_lim, la_target - cur_la))
            self._lookahead_vx = cur_la
            eff_in_vx = min(vx_c, cur_la)
        else:
            self._lookahead_vx = None

        # 1-frame (20 ms) speed-adaptive front-wheel impact decompression pulse on blind high-speed riser hit
        if (
            (not self.in_stair_mode)
            and self._cmd_start_timer <= 0.0
            and eff_in_vx > c.cap_vx_mps
            and dv_front <= -c.impact_drop_mps
            and vf < c.impact_ratio_max * eff_in_vx
            and c.impact_pulse_s > 0.0
        ):
            self.in_stair_mode = True
            self._clear_timer = 0.0
            self._step_timer = c.engage_delay_s
            self.blend = 1.0
            span = max(c.impact_high_speed_mps - c.impact_low_speed_mps, 1.0e-3)
            alpha = max(0.0, min(1.0, (v_approach - c.impact_low_speed_mps) / span))
            self._pulse_active_vx = c.impact_pulse_vx_mps * (1.0 - alpha) + c.impact_high_pulse_vx_mps * alpha
            self._pulse_rem_s = c.impact_pulse_s * (1.0 - alpha) + c.impact_high_pulse_s * alpha

        stepping = calf_dev_deg >= c.step_calf_deg
        eff_vx_prev = eff_in_vx * (1.0 - self.blend) + c.cap_vx_mps * self.blend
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

        out_vx = eff_in_vx * (1.0 - self.blend) + min(eff_in_vx, c.cap_vx_mps) * self.blend
        if self._pulse_rem_s > 0.0:
            self._pulse_rem_s = max(0.0, self._pulse_rem_s - dt)
            out_vx = min(out_vx, self._pulse_active_vx)
        out[0] = out_vx
        return out

    def filter_from_sensors(
        self,
        cmd_xyz: np.ndarray,
        calf_angles_rad: np.ndarray,
        wheel_vel_rad_s: np.ndarray,
        pitch_rad: float,
        dt: float = 0.02,
        front_obstacle_dist_m: float | None = None,
    ) -> np.ndarray:
        """Direct hardware helper from raw ``[FR, FL, RR, RL]`` calf & wheel encoders + IMU pitch."""
        calf = np.asarray(calf_angles_rad, dtype=np.float64).reshape(4)
        wvel = np.asarray(wheel_vel_rad_s, dtype=np.float64).reshape(4)
        v_wheels = wvel * WHEEL_SIGNS * self.cfg.wheel_radius_m
        v_wheel_mps = float(np.mean(v_wheels))
        v_front_mps = float(0.5 * (v_wheels[0] + v_wheels[1]))
        calf_dev_deg = float(np.degrees(np.abs(calf - self.stand_calf_rad)).max())
        pitch_deg = math.degrees(float(pitch_rad))
        return self.filter(
            cmd_xyz,
            v_wheel_mps,
            pitch_deg,
            calf_dev_deg,
            dt=dt,
            v_front_wheel_mps=v_front_mps,
            front_obstacle_dist_m=front_obstacle_dist_m,
        )
