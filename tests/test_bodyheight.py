"""Offline CPU unit tests for Thunder-BodyHeight-v0 (config, FK, obs, symmetry, checkpoint, exporter, CLI)."""
from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "source"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
if str(SOURCE / "rsl_rl") not in sys.path:
    sys.path.insert(0, str(SOURCE / "rsl_rl"))

from thunder_lab3.tasks.bodyheight.config import (
    BODYHEIGHT_ACTOR_OBS_DIM,
    BODYHEIGHT_CLIMB_TERRAINS,
    BODYHEIGHT_CRITIC_DIM,
    BODYHEIGHT_FRAME_DIM,
    BODYHEIGHT_HISTORY_LEN,
    BODYHEIGHT_TASK_ID,
    BODYHEIGHT_TERRAIN_PROPORTIONS,
    BODYHEIGHT_WHEEL_CMD_LIMIT_RAD_S,
    BODYHEIGHT_BASE_MASS_ADD_RANGE_KG,
    BODYHEIGHT_COM_Z_RANGE_M,
    BODYHEIGHT_RESTITUTION_RANGE,
    BODYHEIGHT_WHEEL_FRICTION_RANGE_NM,
    COHERENT_BUS_SAG_PROB,
    FLAT_MAX_VX_MPS,
    FLAT_MIN_VX_MPS,
    FLOOR_FRICTION_CLAMP_RANGE,
    HEIGHT_BUMP_MAX_M,
    HEIGHT_BUMP_MIN_M,
    HEIGHT_CLIMB_MAX_M,
    HEIGHT_CLIMB_MIN_M,
    HEIGHT_CURRICULUM_END_ITER,
    HEIGHT_DOCK_M,
    HEIGHT_FLAT_MAX_M,
    HEIGHT_FLAT_MIN_M,
    HEIGHT_INIT_MAX_M,
    HEIGHT_INIT_MIN_M,
    HEIGHT_SLOPE_MAX_M,
    HEIGHT_SLOPE_MIN_M,
    HIP_GRAVITY_DEADBAND_HIGH_NM,
    HIP_GRAVITY_DEADBAND_LOW_NM,
    LOW_HEIGHT_OOD_YAW_CMD_PROB,
    OBS_PACKET_DROP_PROB,
    SINGLE_MOTOR_DERATE_PROB,
    SINGLE_WHEEL_SLICK_PROB,
    SLOPE_VEL_CAP,
    SLICK_FLOOR_FRICTION_PROB,
    SLICK_FLOOR_FRICTION_RANGE,
    SPLIT_FLOOR_FRICTION_PROB,
    SUSTAINED_PULL_ACCEL_RANGE_MPS2,
    SYMMETRY_MIRROR_LOSS_COEF,
    VEL_BURST_PROB,
    VEL_CARVE_PROB,
    VEL_OMNI_PROB,
    VEL_PURE_LATERAL_PROB,
    VEL_PURE_YAW_PROB,
    VEL_STANDSTILL_PROB,
    VEL_STRAIGHT_PROB,
    VERSION,
    WHEEL_RS02_THERMAL_BARRIER_NM,
    WHEEL_RS02_THERMAL_SCALE_NM,
    current_flat_height_bounds,
    elevated_trot_gate,
    fk_reference_foot_x,
    fk_reference_leg_pose,
    fk_reference_track_width,
    flat_level_difficulty_scales,
    high_carve_gate,
    high_speed_sprint_gate,
    high_whisper_yaw_gate,
    hip_gravity_deadband_nm,
    hyper_sprint_gate,
    interpolate_velocity_ranges,
    low_height_velocity_caps,
    low_stance_yaw_gate,
    omni_stall_deficit_sq,
    planted_yaw_gate,
    pure_yaw_target_lift_m,
    rolling_carve_gate,
    scheduled_bodyheight_ppo_hyperparams,
    steady_straight_gate,
    strafe_motion_gate,
    thigh_antiflip_penalty,
)
from thunder_lab3.training.checkpoint import fresh_signature, validate_signature
from thunder_lab3.training.exporter import ThunderHistoryPolicy
from thunder_lab3.training.history import validate_observations


def _ensure_isaaclab_stub():
    """Minimal stub so observations/symmetry modules can be imported offline without Isaac Lab installed."""
    if "isaaclab" in sys.modules:
        return
    isaaclab_mod = types.ModuleType("isaaclab")
    managers_mod = types.ModuleType("isaaclab.managers")

    class _DummyManagerTermBase:
        def __init__(self, cfg, env):
            self.cfg = cfg
            self._env = env

    managers_mod.ManagerTermBase = _DummyManagerTermBase
    isaaclab_mod.managers = managers_mod
    sys.modules["isaaclab"] = isaaclab_mod
    sys.modules["isaaclab.managers"] = managers_mod

    go2_mod = types.ModuleType("go2_rl_lab")
    go2_utils = types.ModuleType("go2_rl_lab.utils")
    go2_sym = types.ModuleType("go2_rl_lab.utils.symmetry")

    class _DummyGo2Symmetry:
        pass

    go2_sym.Go2Symmetry = _DummyGo2Symmetry
    sys.modules["go2_rl_lab"] = go2_mod
    sys.modules["go2_rl_lab.utils"] = go2_utils
    sys.modules["go2_rl_lab.utils.symmetry"] = go2_sym


def test_flat_height_curriculum_midpoint():
    lo, hi = current_flat_height_bounds(HEIGHT_CURRICULUM_END_ITER / 2)
    assert abs(lo - (HEIGHT_INIT_MIN_M + HEIGHT_FLAT_MIN_M) / 2) < 1e-9
    assert abs(hi - (HEIGHT_INIT_MAX_M + HEIGHT_FLAT_MAX_M) / 2) < 1e-9


def test_bodyheight_config_and_fk_symmetry():
    assert BODYHEIGHT_FRAME_DIM == 54
    assert BODYHEIGHT_HISTORY_LEN == 10
    assert BODYHEIGHT_ACTOR_OBS_DIM == 540
    assert BODYHEIGHT_CRITIC_DIM == 310
    assert abs(sum(BODYHEIGHT_TERRAIN_PROPORTIONS.values()) - 1.0) < 1e-9

    assert current_flat_height_bounds(0) == (HEIGHT_INIT_MIN_M, HEIGHT_INIT_MAX_M)
    assert current_flat_height_bounds(400) == (HEIGHT_FLAT_MIN_M, HEIGHT_FLAT_MAX_M)
    assert current_flat_height_bounds(5000) == (HEIGHT_FLAT_MIN_M, HEIGHT_FLAT_MAX_M)
    assert HEIGHT_FLAT_MIN_M == 0.08
    assert HEIGHT_FLAT_MAX_M == 0.52

    r0 = interpolate_velocity_ranges(0)
    r1 = interpolate_velocity_ranges(1500)
    r2 = interpolate_velocity_ranges(2500)
    assert r0["lin_vel_x"][1] < r1["lin_vel_x"][1] < r2["lin_vel_x"][1]
    assert r2["lin_vel_x"] == (FLAT_MIN_VX_MPS, FLAT_MAX_VX_MPS) == (-2.8, 4.2)
    assert r2["ang_vel_yaw"] == (-1.5, 1.5)
    assert SLOPE_VEL_CAP["lin_vel_x"] == (-2.0, 2.8)
    assert abs(BODYHEIGHT_WHEEL_CMD_LIMIT_RAD_S - 44.0) < 1e-6

    vx_lo, vy_lo, wz_lo = low_height_velocity_caps(torch.tensor([0.08, 0.18, 0.20, 0.22, 0.24, 0.34, 0.46]))
    assert abs(vx_lo[0].item() - 3.40) < 1e-5
    assert abs(vx_lo[3].item() - 4.20) < 1e-5 and abs(vx_lo[4].item() - 4.20) < 1e-5
    assert abs(vx_lo[5].item() - 4.20) < 1e-5 and abs(vx_lo[6].item() - 4.20) < 1e-5
    # Height-staged lateral strafing: strictly 0.0 across 0.08-0.18 m, 0.25 @ 0.20 m, 0.50 @ 0.22 m, 0.80 @ >=0.34 m
    assert vy_lo[0].item() == 0.0 and vy_lo[1].item() == 0.0
    assert abs(vy_lo[2].item() - 0.25) < 1e-5
    assert abs(vy_lo[3].item() - 0.50) < 1e-5
    assert abs(vy_lo[6].item() - 0.80) < 1e-5
    assert abs(wz_lo[0].item() - 0.90) < 1e-5 and wz_lo[0].item() < wz_lo[6].item()

    hs = torch.linspace(0.08, 0.52, 23)
    q = fk_reference_leg_pose(hs)
    assert q.shape == (23, 12)
    assert torch.isfinite(q).all()
    # Exact X-pose L/R & F/R antisymmetry: FR == -FL == -RR == +RL across full 0.08-0.52 m range
    torch.testing.assert_close(q[:, 0:3], -q[:, 3:6])
    torch.testing.assert_close(q[:, 0:3], -q[:, 6:9])
    torch.testing.assert_close(q[:, 0:3], q[:, 9:12])
    # Strictly monotonic Style A supercar FR hip (widens at low h), thigh, calf
    assert bool((q[1:, 0] <= q[:-1, 0] + 1e-6).all())
    assert bool((q[1:, 1] <= q[:-1, 1] + 1e-6).all())
    assert bool((q[1:, 2] >= q[:-1, 2] - 1e-6).all())
    # Wide-track at 0.08 m (+0.10 rad) and exact X_POSE at 0.46 m (-0.12, -0.93, +1.96)
    q_low = fk_reference_leg_pose(torch.tensor([0.08]))[0]
    assert abs(q_low[0].item() - 0.10) < 1e-5
    q_dock = fk_reference_leg_pose(torch.tensor([HEIGHT_DOCK_M]))[0]
    assert abs(q_dock[0].item() - (-0.12)) < 1e-5
    assert abs(q_dock[1].item() - (-0.93)) < 1e-5
    assert abs(q_dock[2].item() - 1.96) < 1e-5

    ent0, kl0, lr0 = scheduled_bodyheight_ppo_hyperparams(0)
    ent1, kl1, lr1 = scheduled_bodyheight_ppo_hyperparams(10000)
    assert ent0 > ent1 > 0.0
    assert kl0 > kl1 > 0.0
    assert lr0 > lr1 > 0.0
    ent_ws0, kl_ws0, lr_ws0 = scheduled_bodyheight_ppo_hyperparams(0, prior_updates=2251)
    ent_ws1, kl_ws1, lr_ws1 = scheduled_bodyheight_ppo_hyperparams(1500, prior_updates=2251)
    ent_ws2, kl_ws2, lr_ws2 = scheduled_bodyheight_ppo_hyperparams(2500, prior_updates=2251)
    assert 0.0 < ent_ws2 < ent_ws1 < ent_ws0 <= 0.003
    assert kl_ws2 < kl_ws1 < kl_ws0 and lr_ws2 < lr_ws1 < lr_ws0

    # v0.3.5 RS04/RS02 official motor datasheet parity & hardware-hardening checks
    from thunder_lab3.tasks.thunder.config import (
        LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S,
        LEG_ROTOR_ARMATURE_KG_M2,
        LEG_SATURATION_EFFORT_NM,
        LEG_VISCOUS_FRICTION_NMS_RAD,
        WHEEL_NO_LOAD_VELOCITY_RAD_S,
        WHEEL_ROTOR_ARMATURE_KG_M2,
        WHEEL_VISCOUS_FRICTION_NMS_RAD,
    )
    assert VERSION == "0.5.2"
    assert abs(SPLIT_FLOOR_FRICTION_PROB - 0.20) < 1e-6
    assert abs(WHEEL_RS02_THERMAL_BARRIER_NM - 11.5) < 1e-6
    assert abs(WHEEL_RS02_THERMAL_SCALE_NM - 3.5) < 1e-6
    assert abs(HEIGHT_BUMP_MIN_M - 0.13) < 1e-6 and abs(HEIGHT_BUMP_MAX_M - 0.50) < 1e-6
    assert abs(HEIGHT_CLIMB_MIN_M - 0.36) < 1e-6 and abs(HEIGHT_CLIMB_MAX_M - 0.50) < 1e-6
    assert abs(HEIGHT_SLOPE_MIN_M - 0.20) < 1e-6 and abs(HEIGHT_SLOPE_MAX_M - 0.50) < 1e-6
    assert len(BODYHEIGHT_TERRAIN_PROPORTIONS) == 18
    assert "speed_bump" in BODYHEIGHT_TERRAIN_PROPORTIONS and BODYHEIGHT_TERRAIN_PROPORTIONS["speed_bump"] >= 0.06
    assert "bidirectional_ramp" in BODYHEIGHT_TERRAIN_PROPORTIONS and BODYHEIGHT_TERRAIN_PROPORTIONS["bidirectional_ramp"] >= 0.09
    assert BODYHEIGHT_TERRAIN_PROPORTIONS["flat"] >= 0.25
    assert (
        BODYHEIGHT_TERRAIN_PROPORTIONS["hf_pyramid_slope"]
        + BODYHEIGHT_TERRAIN_PROPORTIONS["hf_pyramid_slope_inv"]
        + BODYHEIGHT_TERRAIN_PROPORTIONS["bidirectional_ramp"]
    ) >= 0.21
    for cname in BODYHEIGHT_CLIMB_TERRAINS:
        assert cname in BODYHEIGHT_TERRAIN_PROPORTIONS and BODYHEIGHT_TERRAIN_PROPORTIONS[cname] > 0.0
    assert 0.15 <= LOW_HEIGHT_OOD_YAW_CMD_PROB <= 0.50
    g_hs = torch.tensor([0.08, 0.165, 0.175, 0.26, 0.28, 0.30, 0.40, 0.08, 0.08, 0.14])
    g_cmds = torch.tensor([
        [0.0, 0.0, 0.9],   # 0.08 m pure yaw -> low=1.0, planted=1.0, whisper=0.0, elev=0.0
        [0.0, 0.0, -2.0],  # 0.165 m boundary OOD -> low=1.0, planted=1.0, whisper=0.0, elev=0.0
        [0.0, 0.0, 1.5],   # 0.175 m pure yaw -> low=0.5, planted=1.0, whisper=0.0, elev=0.0
        [0.0, 0.0, 1.5],   # 0.26 m pure yaw -> planted=1.0, whisper=0.0 (exact tipping boundary!)
        [0.0, 0.0, 1.5],   # 0.28 m pure yaw -> planted=0.5, whisper=0.5 (smooth unit-sum crossfade!)
        [0.0, 0.0, 1.5],   # 0.30 m pure yaw -> planted=0.0, whisper=1.0 (whisper-soft glide zone!)
        [0.0, 0.0, 1.5],   # 0.40 m pure yaw -> planted=0.0, whisper=1.0, elev=0.0
        [0.0, 0.0, 0.0],   # standstill -> 0.0
        [1.8, 0.0, 0.0],   # straight sprint -> 0.0
        [1.8, 0.0, 1.4],   # fast S-curve -> ~0.0 (handled by rolling_carve_gate)
    ])
    g_test = low_stance_yaw_gate(g_hs, g_cmds)
    p_test = planted_yaw_gate(g_hs, g_cmds)
    w_test = high_whisper_yaw_gate(g_hs, g_cmds)
    e_test = elevated_trot_gate(g_hs, g_cmds)
    assert abs(g_test[0].item() - 1.0) < 1e-5 and abs(p_test[0].item() - 1.0) < 1e-5 and w_test[0].item() == 0.0 and e_test[0].item() == 0.0
    assert abs(g_test[1].item() - 1.0) < 1e-5 and abs(p_test[1].item() - 1.0) < 1e-5 and w_test[1].item() == 0.0 and e_test[1].item() == 0.0
    assert abs(g_test[2].item() - 0.5) < 1e-5 and abs(p_test[2].item() - 1.0) < 1e-5 and w_test[2].item() == 0.0 and e_test[2].item() == 0.0
    assert g_test[3].item() == 0.0 and abs(p_test[3].item() - 1.0) < 1e-5 and w_test[3].item() == 0.0 and e_test[3].item() == 0.0
    assert abs(p_test[4].item() - 0.5) < 1e-5 and abs(w_test[4].item() - 0.5) < 1e-5 and e_test[4].item() == 0.0
    assert p_test[5].item() == 0.0 and abs(w_test[5].item() - 1.0) < 1e-5 and e_test[5].item() == 0.0
    assert p_test[6].item() == 0.0 and abs(w_test[6].item() - 1.0) < 1e-5 and e_test[6].item() == 0.0
    assert p_test[7].item() == 0.0 and w_test[7].item() == 0.0 and p_test[8].item() == 0.0 and w_test[8].item() == 0.0
    assert p_test[9].item() < 1e-3 and w_test[9].item() < 1e-3
    # Combined strafe+yaw disables BOTH planted_yaw_gate and high_whisper_yaw_gate, enabling elevated_trot_gate
    p_sy = planted_yaw_gate(torch.tensor([0.40]), torch.tensor([[0.0, 0.6, 0.6]]))
    w_sy = high_whisper_yaw_gate(torch.tensor([0.40]), torch.tensor([[0.0, 0.6, 0.6]]))
    e_sy = elevated_trot_gate(torch.tensor([0.40]), torch.tensor([[0.0, 0.6, 0.6]]))
    assert p_sy[0].item() == 0.0 and w_sy[0].item() == 0.0 and abs(e_sy[0].item() - 1.0) < 1e-5
    # high_carve_gate separates low planted curves (0.08-0.26 m) from tall curves (0.30-0.52 m)
    hc_test = high_carve_gate(torch.tensor([0.25, 0.28, 0.40]), torch.tensor([[1.8, 0.0, 0.8], [1.8, 0.0, 0.8], [1.8, 0.0, 0.8]]))
    assert hc_test[0].item() == 0.0 and abs(hc_test[1].item() - 0.5) < 1e-5 and abs(hc_test[2].item() - 1.0) < 1e-5
    # Elevated lateral strafe activates elevated_trot_gate smoothly across 0.165-0.185 m when |vx| is low,
    # while decoupling high-speed diagonal/omni runs (|vx| >= 1.1 m/s) from spot-trot rhythm!
    e_strafe = elevated_trot_gate(
        torch.tensor([0.14, 0.175, 0.35, 0.40]),
        torch.tensor([[0.0, 0.5, 0.0], [0.0, 0.5, 0.0], [0.0, -0.8, 0.0], [1.5, 0.5, 0.0]]),
    )
    assert e_strafe[0].item() == 0.0 and abs(e_strafe[1].item() - 0.5) < 1e-5
    assert abs(e_strafe[2].item() - 1.0) < 1e-5 and e_strafe[3].item() == 0.0
    sm_diag = strafe_motion_gate(torch.tensor([0.40]), torch.tensor([[1.5, 0.5, 0.0]]))
    assert abs(sm_diag[0].item() - 1.0) < 1e-5
    # Rolling carve gate & steady straight gate decouple curved cruising from spot-yaw & strafe
    rc_test = rolling_carve_gate(torch.tensor([[1.8, 0.0, 0.8], [0.0, 0.0, 1.5], [1.8, 0.0, 0.0], [1.5, 0.5, 0.8]]))
    assert abs(rc_test[0].item() - 1.0) < 1e-5
    assert rc_test[1].item() == 0.0 and rc_test[2].item() == 0.0 and rc_test[3].item() == 0.0
    ss_test = steady_straight_gate(torch.tensor([[2.0, 0.0, 0.0], [1.8, 0.0, 0.8], [0.0, 0.0, 0.0]]))
    assert abs(ss_test[0].item() - 1.0) < 1e-5 and ss_test[1].item() == 0.0 and ss_test[2].item() == 0.0
    sp_test = high_speed_sprint_gate(torch.tensor([[2.4, 0.0, 0.0], [2.6, 0.0, 0.0], [3.8, 0.0, 0.0], [3.5, 0.0, 0.5], [0.0, 0.8, 0.0]]))
    assert sp_test[0].item() == 0.0 and abs(sp_test[1].item() - 0.5) < 1e-5 and abs(sp_test[2].item() - 1.0) < 1e-5
    assert sp_test[3].item() == 0.0 and sp_test[4].item() == 0.0
    # Dual-regime hyper_sprint_gate: strictly 0.0 across all v0.5.1 pure-wheel speeds (<=4.50 m/s), reverse, slammed h<=0.24 m, or carving/strafe
    hg_test = hyper_sprint_gate(
        torch.tensor([0.46, 0.46, 0.24, 0.40, 0.46, 0.46, 0.46]),
        torch.tensor([[4.2, 0.0, 0.0], [-2.8, 0.0, 0.0], [5.5, 0.0, 0.0], [4.85, 0.0, 0.0], [5.5, 0.0, 0.0], [5.5, 0.0, 0.4], [5.5, 0.3, 0.0]]),
    )
    assert hg_test[0].item() == 0.0 and hg_test[1].item() == 0.0 and hg_test[2].item() == 0.0
    assert abs(hg_test[3].item() - 0.5) < 1e-5 and abs(hg_test[4].item() - 1.0) < 1e-5
    assert hg_test[5].item() == 0.0 and hg_test[6].item() == 0.0
    # Mode probabilities sum strictly to 1.0
    mode_sum = (
        VEL_STANDSTILL_PROB + VEL_PURE_YAW_PROB + VEL_PURE_LATERAL_PROB
        + VEL_STRAIGHT_PROB + VEL_CARVE_PROB + VEL_OMNI_PROB + VEL_BURST_PROB
    )
    assert abs(mode_sum - 1.0) < 1e-9
    # Exact wheel-track reference curve (0.5972 m @ 0.08 m -> 0.4806 m @ 0.46 m)
    trk = fk_reference_track_width(torch.tensor([0.08, 0.46, 0.52]))
    assert abs(trk[0].item() - 0.5972) < 1e-4
    assert abs(trk[1].item() - 0.4806) < 1e-4
    assert trk[0].item() > trk[1].item() > trk[2].item()
    assert BODYHEIGHT_BASE_MASS_ADD_RANGE_KG == (-3.0, 20.0)
    assert BODYHEIGHT_COM_Z_RANGE_M == (-0.04, 0.12)
    assert BODYHEIGHT_WHEEL_FRICTION_RANGE_NM == (0.0, 2.8)
    assert SINGLE_WHEEL_SLICK_PROB > 0.0 and SUSTAINED_PULL_ACCEL_RANGE_MPS2[1] >= 1.4
    assert abs(VEL_BURST_PROB - 0.18) < 1e-6
    assert "offset_pavers" in BODYHEIGHT_TERRAIN_PROPORTIONS
    assert "shallow_gutter" in BODYHEIGHT_TERRAIN_PROPORTIONS
    assert BODYHEIGHT_TERRAIN_PROPORTIONS["random_rough"] >= 0.03
    assert sum(BODYHEIGHT_TERRAIN_PROPORTIONS[k] for k in BODYHEIGHT_CLIMB_TERRAINS) >= 0.25
    assert COHERENT_BUS_SAG_PROB > 0.0 and SINGLE_MOTOR_DERATE_PROB > 0.0
    assert 0.0 < OBS_PACKET_DROP_PROB <= 0.05
    db = hip_gravity_deadband_nm(torch.tensor([0.08, 0.16, 0.26, 0.46, 0.52]))
    assert abs(db[0].item() - HIP_GRAVITY_DEADBAND_LOW_NM) < 1e-5
    assert abs(db[1].item() - HIP_GRAVITY_DEADBAND_LOW_NM) < 1e-5  # Flat 0.08-0.16 m wide-track plateau
    assert abs(db[3].item() - HIP_GRAVITY_DEADBAND_HIGH_NM) < 1e-5
    assert abs(db[4].item() - HIP_GRAVITY_DEADBAND_HIGH_NM) < 1e-5
    assert db[1].item() > db[2].item() > db[3].item()
    assert abs(LEG_SATURATION_EFFORT_NM - 240.0) < 1e-6
    assert abs(LEG_ACTUATOR_VELOCITY_LIMIT_RAD_S - 20.94) < 1e-6
    assert abs(LEG_ROTOR_ARMATURE_KG_M2 - 0.032) < 1e-6
    assert abs(LEG_VISCOUS_FRICTION_NMS_RAD - 0.05) < 1e-6
    assert abs(WHEEL_NO_LOAD_VELOCITY_RAD_S - 42.93) < 1e-6
    assert abs(WHEEL_ROTOR_ARMATURE_KG_M2 - 0.003) < 1e-6
    assert abs(WHEEL_VISCOUS_FRICTION_NMS_RAD - 0.01) < 1e-6
    assert abs(SYMMETRY_MIRROR_LOSS_COEF - 0.25) < 1e-6
    assert q[:, 1].max().item() <= 0.025  # FR thigh stays flat horizontal (never flipped upward)
    assert thigh_antiflip_penalty(q, heights_m=hs).max().item() == 0.0
    fx = fk_reference_foot_x(hs)
    assert fx.shape == (23, 4)
    torch.testing.assert_close(fx[:, 0], fx[:, 1])
    torch.testing.assert_close(fx[:, 0], -fx[:, 2])
    torch.testing.assert_close(fx[:, 0], -fx[:, 3])
    # Clean 3.8 cm vertical diagonal trot lift at 0.40 m (dqt=+0.095, dqc=-0.222) pays strictly 0.0 penalty
    q_trot = fk_reference_leg_pose(torch.tensor([0.40]))
    q_trot[0, 1] += 0.095
    q_trot[0, 2] -= 0.222
    q_trot[0, 10] += 0.095
    q_trot[0, 11] -= 0.222
    assert (
        thigh_antiflip_penalty(
            q_trot,
            heights_m=torch.tensor([0.40]),
            rel_thigh_margin_rad=0.15,
            calf_underflex_margin_rad=0.26,
        ).item()
        == 0.0
    )
    # Backward-flying calf kick (dqc=-0.55 on FR & RL) hits strong two-sided anti-kick barrier!
    q_kick = fk_reference_leg_pose(torch.tensor([0.40]))
    q_kick[0, 2] -= 0.55
    q_kick[0, 11] -= 0.55
    assert (
        thigh_antiflip_penalty(
            q_kick,
            heights_m=torch.tensor([0.40]),
            rel_thigh_margin_rad=0.15,
            calf_underflex_margin_rad=0.26,
        ).item()
        > 1.2
    )
    # v0_3_3 ugly 0.40 m belly-tuck distortion (RR thigh collapsed to -0.06, FR calf +1.86) hits strong barrier
    q_ugly = fk_reference_leg_pose(torch.tensor([0.40]))
    q_ugly[0, 7] = +0.06  # RR signed_thigh = -0.06 (collapsed +0.72 rad horizontal!)
    q_ugly[0, 2] = 1.95   # FR calf folded under belly (+0.36 above 1.59)
    assert thigh_antiflip_penalty(q_ugly, heights_m=torch.tensor([0.40]), rel_thigh_margin_rad=0.15).item() > 1.5
    # Simulated rear-leg upward flip (like old v0_2_0 rr=-0.25, rl=+0.25) triggers strong barrier
    q_flip = q[0:1].clone()
    q_flip[0, 7] = -0.25  # rr_thigh flipped up
    q_flip[0, 10] = 0.25  # rl_thigh flipped up
    assert thigh_antiflip_penalty(q_flip, heights_m=torch.tensor([0.08])).item() > 0.50
    # Height-adaptive quiet strafe wheel lift: 0 below 0.165 m, 1.8 cm @ 0.165 m -> 2.8 cm @ >=0.36 m
    lifts = pure_yaw_target_lift_m(torch.tensor([0.08, 0.16, 0.165, 0.40]), torch.tensor([1.5, 1.5, 1.5, 1.5]))
    assert lifts[0].item() == 0.0 and lifts[1].item() == 0.0
    assert 0.016 <= lifts[2].item() <= 0.020
    assert 0.026 <= lifts[3].item() <= 0.030
    # Omni stall deficit: zero when moving >= target_ratio, 1.0 when frozen
    d_ok = omni_stall_deficit_sq(torch.tensor([1.0, -1.0, 0.0]), torch.tensor([0.70, -0.70, 0.0]), min_cmd=0.2, target_ratio=0.65)
    assert d_ok.max().item() == 0.0
    d_freeze = omni_stall_deficit_sq(torch.tensor([1.0, -1.0]), torch.tensor([0.0, 0.0]), min_cmd=0.2, target_ratio=0.65)
    assert abs(d_freeze[0].item() - 1.0) < 1e-5 and abs(d_freeze[1].item() - 1.0) < 1e-5

    # v0.5.2 flat L0..L9 difficulty scales (0.80x floor preserving sprint headroom), true 0.04 peel clamp, and damped rubber restitution
    sp, rm, bp = flat_level_difficulty_scales(torch.tensor([0, 9]))
    assert abs(sp[0].item() - 0.80) < 1e-5 and abs(sp[1].item() - 1.0) < 1e-5
    assert rm[0].item() < rm[1].item()
    assert bp[0].item() < bp[1].item()
    assert abs((SLICK_FLOOR_FRICTION_PROB + SPLIT_FLOOR_FRICTION_PROB) - 0.50) < 1e-6
    assert FLOOR_FRICTION_CLAMP_RANGE[0] <= 0.04 + 1e-6
    assert SLICK_FLOOR_FRICTION_RANGE[0] <= 0.10 + 1e-6
    assert BODYHEIGHT_RESTITUTION_RANGE[1] <= 0.10 + 1e-6


def test_bodyheight_obs_layout_and_shared_noise_delay():
    _ensure_isaaclab_stub()
    from thunder_lab3.tasks.bodyheight.mdp.observations import (
        _SharedBodyHeightFrameNoise,
        bodyheight_policy_tensor_frame,
    )

    n = 8
    ang = torch.full((n, 3), 2.0)
    grav = torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1)
    cmd_v = torch.tensor([[1.0, -0.5, 0.7]]).repeat(n, 1)
    cmd_h = torch.linspace(0.14, 0.52, n).unsqueeze(-1)
    leg_q = torch.full((n, 12), 0.1)
    j_dq = torch.full((n, 16), 20.0)
    act = torch.full((n, 16), 0.25)

    frame = bodyheight_policy_tensor_frame(ang, grav, cmd_v, cmd_h, leg_q, j_dq, act)
    assert frame.shape == (n, 54)
    torch.testing.assert_close(frame[:, 0:3], ang * 0.25)
    torch.testing.assert_close(frame[:, 3:6], grav)
    torch.testing.assert_close(frame[:, 6:9], cmd_v)
    torch.testing.assert_close(frame[:, 9:10], cmd_h)  # Brainstem raw meters scale 1.0
    torch.testing.assert_close(frame[:, 10:22], leg_q)
    torch.testing.assert_close(frame[:, 22:38], j_dq * 0.05)
    torch.testing.assert_close(frame[:, 38:54], act)

    noise = _SharedBodyHeightFrameNoise(max_delay_steps=1)
    raw = torch.cat((ang, grav, cmd_v, cmd_h, leg_q, j_dq, act), dim=-1)
    out1 = noise.apply(raw, step=1)
    out2 = noise.apply(raw, step=1)
    # Same step must return bit-identical frame for single_obs == policy[:, -54:]
    assert torch.equal(out1, out2)
    # Host-side cmd_vel [6:9], cmd_height [9:10], and last_action [38:54] remain exact & undelayed
    torch.testing.assert_close(out1[:, 6:9], cmd_v)
    torch.testing.assert_close(out1[:, 9:10], cmd_h)
    torch.testing.assert_close(out1[:, 38:54], act)

    # CAN packet-drop test: sensor channels can freeze 1 tick while host commands & last_action stay live
    drop_noise = _SharedBodyHeightFrameNoise(
        imu_tilt_bias_rad=0.0,
        max_delay_steps=1,
        gyro_bias_rad_s=0.0,
        gyro_noise_xyz=(0.0, 0.0, 0.0),
        packet_drop_prob=0.999999,
    )
    raw1 = raw.clone()
    raw2 = raw.clone()
    raw2[:, 10:22] = 0.77  # new leg positions on step 2
    raw2[:, 9:10] = 0.25   # new host height command on step 2
    _ = drop_noise.apply(raw1, step=0)
    # Zero out additive white noise to inspect pure sensor-drop behavior deterministically
    drop_noise._amplitude.zero_()
    out_s1 = drop_noise.apply(raw1, step=1).clone()
    out_s2 = drop_noise.apply(raw2, step=2).clone()
    # Host cmd_height must reflect fresh 0.25 immediately even on dropped sensor frame
    torch.testing.assert_close(out_s2[:, 9:10], raw2[:, 9:10])
    # Dropped sensor leg_q stays stale at step 1 value (0.10), not 0.77
    torch.testing.assert_close(out_s2[:, 10:22], out_s1[:, 10:22])


def test_bodyheight_symmetry_involution_and_planar_mask():
    _ensure_isaaclab_stub()
    from thunder_lab3.tasks.bodyheight.mdp.symmetry import BodyHeightSymmetryMapper
    from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS

    # Construct symmetric 17x11 = 187-ray grid matching SceneCfg
    xs = torch.linspace(-0.8, 0.8, 17)
    ys = torch.linspace(-0.5, 0.5, 11)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    starts = torch.stack((gx.reshape(-1), gy.reshape(-1), torch.full((187,), 20.0)), dim=-1)
    dirs = torch.tensor([[0.0, 0.0, -1.0]]).repeat(187, 1)
    x_pose = torch.tensor([[-0.12, -0.93, 1.96, 0.12, 0.93, -1.96, 0.12, 0.93, -1.96, -0.12, -0.93, 1.96, 0, 0, 0, 0]])
    fake_env = SimpleNamespace(
        scene={
            "robot": SimpleNamespace(
                joint_names=list(JOINTS),
                data=SimpleNamespace(default_joint_pos=x_pose),
            ),
            "height_scanner": SimpleNamespace(ray_starts=starts, ray_directions=dirs),
        }
    )
    mapper = BodyHeightSymmetryMapper(fake_env)

    frame = torch.randn(4, 54)
    rev_f = mapper.reverse_frame(frame)
    torch.testing.assert_close(mapper.reverse_frame(rev_f), frame)
    # Verify cmd_vel (+vx, -vy, -wz) and cmd_height (+h)
    torch.testing.assert_close(rev_f[:, 6], frame[:, 6])
    torch.testing.assert_close(rev_f[:, 7], -frame[:, 7])
    torch.testing.assert_close(rev_f[:, 8], -frame[:, 8])
    torch.testing.assert_close(rev_f[:, 9], frame[:, 9])

    critic = torch.randn(4, 310)
    rev_c = mapper.reverse_critic(critic)
    torch.testing.assert_close(mapper.reverse_critic(rev_c), critic)
    torch.testing.assert_close(rev_c[:, 12], critic[:, 12])

    actions = torch.randn(4, 16)
    torch.testing.assert_close(mapper.reverse_joints(mapper.reverse_joints(actions)), actions)

    # Planar mask check on [57:244]
    c_test = torch.zeros(2, 310)
    c_test[0, 57:244] = 0.2 * starts[:, 0] - 0.1 * starts[:, 1] + 0.05  # exact tilted plane
    c_test[1, 57:244] = torch.where(starts[:, 0] > 0.0, 0.15, 0.0)       # 15 cm step
    mask = mapper.planar_mask(c_test)
    assert mask[0].item() == 1.0
    assert mask[1].item() == 0.0


def test_history_checkpoint_and_exporter_54_310():
    frame = torch.randn(4, 54)
    hist = frame[:, None, :].repeat(1, 10, 1).flatten(1)
    critic = torch.randn(4, 310)
    obs = TensorDict({"policy": hist, "single_obs": frame, "critic": critic}, batch_size=[4])
    validate_observations(obs, critic_dim=310, frame_dim=54)

    sig = fresh_signature(critic_dim=310, frame_dim=54)
    validate_signature(sig, critic_dim=310, frame_dim=54)

    with pytest.raises(ValueError):
        validate_signature(sig, critic_dim=309, frame_dim=53)

    # Minimal mock ActorCriticMoECTS interface for ThunderHistoryPolicy JIT script check
    class _DummyEnc(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(540, 32)

        def forward(self, x: torch.Tensor):
            return self.lin(x), torch.tensor(0.0)

    mock_policy = SimpleNamespace(
        num_actor_obs=540,
        num_single_obs=54,
        num_actions=16,
        state_dependent_std=False,
        student_moe_encoder=_DummyEnc(),
        actor=torch.nn.Linear(32 + 54, 16),
        actor_obs_normalizer=torch.nn.Identity(),
        single_obs_normalizer=torch.nn.Identity(),
    )
    wrapper = ThunderHistoryPolicy(mock_policy).eval()
    scripted = torch.jit.script(wrapper)
    out = scripted(hist)
    assert out.shape == (4, 16)
    assert torch.isfinite(out).all()


def test_launch_cli_plan_bodyheight():
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT / "scripts" / "rsl_rl" / "launch.py"),
            "train",
            "--task",
            BODYHEIGHT_TASK_ID,
            "--updates",
            "10000",
            "--num-envs",
            "8192",
            "--run-name",
            "v0_1_0",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["execute"] is False
    assert "--task" in plan["argv"]
    idx = plan["argv"].index("--task")
    assert plan["argv"][idx + 1] == BODYHEIGHT_TASK_ID
    assert plan["training_state"] == "fresh_random_initialization_from_0"
