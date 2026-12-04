"""Evaluate a trained SuperMimic Thunder V5 policy in MuJoCo-Warp simulation and run Sim2Real stress tests."""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import math
import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mjlab.tasks  # noqa: F401
import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.torch import configure_torch_backends
from PIL import Image, ImageDraw, ImageFont

import supermimic.tasks  # noqa: F401
from supermimic.runners.supermimic_runner import (
  SuperMimicRunnerCfg,
  build_actor,
  build_world_model,
)
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic.tasks.thunder_v5 import THUNDER_V5_XML

PANEL_W = 640
PANEL_H = 540
COMP_W = PANEL_W * 2
COMP_H = PANEL_H


def build_render_model(xml_path: Path) -> tuple[mujoco.MjModel, mujoco.MjData]:
  spec = mujoco.MjSpec.from_file(str(xml_path))
  spec.visual.global_.offwidth = 1280
  spec.visual.global_.offheight = 720
  spec.visual.quality.shadowsize = 2048

  sky = spec.add_texture()
  sky.name = "studio_sky"
  sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
  sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
  sky.rgb1 = [0.22, 0.27, 0.34]
  sky.rgb2 = [0.07, 0.09, 0.13]
  sky.width = 256
  sky.height = 256

  chk = spec.add_texture()
  chk.name = "floor_checker"
  chk.type = mujoco.mjtTexture.mjTEXTURE_2D
  chk.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
  chk.rgb1 = [0.25, 0.28, 0.33]
  chk.rgb2 = [0.19, 0.22, 0.27]
  chk.mark = mujoco.mjtMark.mjMARK_EDGE
  chk.markrgb = [0.36, 0.42, 0.50]
  chk.width = 256
  chk.height = 256

  mat = spec.add_material()
  mat.name = "floor_mat"
  mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = "floor_checker"
  mat.texrepeat = [1.0, 1.0]
  mat.texuniform = True
  mat.reflectance = 0.08
  mat.shininess = 0.25

  floor = spec.worldbody.add_geom()
  floor.name = "ground_plane"
  floor.type = mujoco.mjtGeom.mjGEOM_PLANE
  floor.size = [0.0, 0.0, 0.05]
  floor.pos = [0.0, 0.0, 0.0]
  floor.material = "floor_mat"
  floor.group = 0

  for x_mark, col, half_w in (
    (0.0, [0.95, 0.45, 0.20, 0.90], 0.008),
    (-0.5, [0.55, 0.65, 0.78, 0.55], 0.004),
    (0.5, [0.55, 0.65, 0.78, 0.55], 0.004),
    (-1.0, [0.55, 0.65, 0.78, 0.45], 0.004),
    (1.0, [0.55, 0.65, 0.78, 0.45], 0.004),
  ):
    tick = spec.worldbody.add_geom()
    tick.name = f"x_tick_{x_mark:+.1f}"
    tick.type = mujoco.mjtGeom.mjGEOM_BOX
    tick.size = [half_w, 0.85, 0.001]
    tick.pos = [x_mark, 0.0, 0.001]
    tick.rgba = col
    tick.group = 0

  l_key = spec.worldbody.add_light()
  l_key.name = "key_light"
  l_key.pos = [1.4, -1.8, 3.4]
  l_key.dir = [-0.30, 0.40, -0.86]
  l_key.diffuse = [0.90, 0.90, 0.92]
  l_key.ambient = [0.22, 0.24, 0.27]
  l_key.specular = [0.30, 0.30, 0.32]
  l_key.castshadow = True

  l_fill = spec.worldbody.add_light()
  l_fill.name = "fill_light"
  l_fill.pos = [-1.6, 1.4, 2.3]
  l_fill.dir = [0.45, -0.35, -0.82]
  l_fill.diffuse = [0.42, 0.46, 0.54]
  l_fill.ambient = [0.0, 0.0, 0.0]
  l_fill.specular = [0.10, 0.10, 0.12]
  l_fill.castshadow = False

  model = spec.compile()
  data = mujoco.MjData(model)
  return model, data


def make_camera(
  azimuth: float, elevation: float, distance: float, lookat: list[float]
) -> mujoco.MjvCamera:
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.azimuth = azimuth
  cam.elevation = elevation
  cam.distance = distance
  cam.lookat[:] = lookat
  return cam


def get_fonts():
  for p in (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
  ):
    if Path(p).exists():
      return ImageFont.truetype(p, 18), ImageFont.truetype(p, 15)
  f = ImageFont.load_default()
  return f, f


def build_extended_motion(src_npz: Path, dst_npz: Path, hold_frames: int) -> int:
  with np.load(src_npz) as d:
    base_len = int(d["joint_pos"].shape[0])
    if hold_frames <= 0:
      np.savez(dst_npz, **{k: d[k] for k in d.files})
      return base_len
    out = {}
    for k in d.files:
      arr = d[k]
      if k in ("joint_names", "fps"):
        out[k] = arr
      elif k in ("root_lin_vel_w", "root_ang_vel_w", "joint_vel"):
        pad = np.zeros((hold_frames, *arr.shape[1:]), dtype=arr.dtype)
        out[k] = np.concatenate([arr, pad], axis=0)
      else:
        pad = np.repeat(arr[-1:], hold_frames, axis=0)
        out[k] = np.concatenate([arr, pad], axis=0)
    np.savez(dst_npz, **out)
    return base_len


def geom_bottom_z(model: mujoco.MjModel, data: mujoco.MjData, gid: int) -> float:
  gp = data.geom_xpos[gid]
  R = data.geom_xmat[gid].reshape(3, 3)
  sz = model.geom_size[gid]
  if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
    drop = abs(R[2, 0]) * sz[0] + abs(R[2, 1]) * sz[1] + abs(R[2, 2]) * sz[2]
  else:
    u_z = R[2, 2]
    drop = sz[0] * math.sqrt(max(0.0, 1.0 - u_z * u_z)) + sz[1] * abs(u_z)
  return float(gp[2] - drop)


def unwrap_pitch_deg(quats_wxyz: np.ndarray) -> np.ndarray:
  w, x, y, z = quats_wxyz[:, 0], quats_wxyz[:, 1], quats_wxyz[:, 2], quats_wxyz[:, 3]
  r02 = 2.0 * (x * z + w * y)
  r20 = 2.0 * (x * z - w * y)
  r00 = 1.0 - 2.0 * (y * y + z * z)
  r22 = 1.0 - 2.0 * (x * x + y * y)
  angles = np.arctan2(r02 - r20, r00 + r22)
  return np.degrees(np.unwrap(angles))


def _refresh_after_override(raw_env: ManagerBasedRlEnv) -> None:
  raw_env.sim.recompute_constants(mjwarp.SetConstGroup.ALL)
  raw_env.sim.forward()
  raw_env.sim.sense()
  all_ids = torch.arange(raw_env.num_envs, dtype=torch.int64, device=raw_env.device)
  raw_env.obs_buf = raw_env.observation_manager.compute(
    update_history=True, env_ids=all_ids
  )


def _apply_nominal_physics(raw_env: ManagerBasedRlEnv) -> None:
  robot = raw_env.scene["robot"]
  for field in ("body_mass", "body_ipos", "body_inertia", "body_iquat", "geom_friction"):
    default = raw_env.sim.get_default_field(field)
    arr = getattr(raw_env.sim.model, field)
    arr[:] = default.unsqueeze(0)
  if hasattr(robot.data, "encoder_bias"):
    robot.data.encoder_bias.zero_()
  for act in robot.actuators:
    if getattr(act, "default_stiffness", None) is not None:
      act.set_gains(slice(None), kp=act.default_stiffness, kd=act.default_damping)
    if getattr(act, "default_force_limit", None) is not None:
      act.set_effort_limit(slice(None), effort_limit=act.default_force_limit)


def _apply_scenario_override(raw_env: ManagerBasedRlEnv, scenario_name: str) -> None:
  if scenario_name == "noisy_full_dr":
    return
  _apply_nominal_physics(raw_env)
  robot = raw_env.scene["robot"]
  if scenario_name == "voltage_sag_100nm":
    for act in robot.actuators:
      if "_foot_joint" not in act.target_names[0] and getattr(act, "default_force_limit", None) is not None:
        act.set_effort_limit(slice(None), torch.full_like(act.default_force_limit, 100.0))
  elif scenario_name == "wheel_sag_12nm":
    for act in robot.actuators:
      if "_foot_joint" in act.target_names[0] and getattr(act, "default_force_limit", None) is not None:
        act.set_effort_limit(slice(None), torch.full_like(act.default_force_limit, 12.0))
  elif scenario_name == "slick_floor_mu045":
    local_gids, _ = robot.find_geoms(r"^(fr|fl|rr|rl)_foot_collision$")
    global_gids = robot.indexing.geom_ids[local_gids]
    raw_env.sim.model.geom_friction[:, global_gids, 0] = 0.45
  elif scenario_name == "heavy_payload_plus10pct":
    body_gids = robot.indexing.body_ids
    raw_env.sim.model.body_mass[:, body_gids] *= 1.10
    raw_env.sim.model.body_inertia[:, body_gids, :] *= 1.10
    base_gid = int(body_gids[robot.body_names.index("base_link")].item())
    com_delta = (
      torch.rand((raw_env.num_envs, 3), device=raw_env.device, dtype=raw_env.sim.model.body_ipos.dtype)
      * 2.0
      - 1.0
    ) * 0.02
    raw_env.sim.model.body_ipos[:, base_gid, :] += com_delta
  _refresh_after_override(raw_env)


def _build_env_and_models(
  args: argparse.Namespace,
  ext_npz: Path,
  device: str,
  delay_spec: tuple[int, int, float, int] | None,
):
  ckpt_dir = Path(args.checkpoint_dir)
  env_cfg = load_env_cfg(args.task_id, play=True)
  env_cfg.scene.num_envs = args.num_eval_envs
  env_cfg.observations["actor"].enable_corruption = False
  command_term = env_cfg.commands["motion"]
  assert isinstance(command_term, MotionCommandCfg)
  command_term.motion_file = str(ext_npz)
  command_term.sampling_mode = "start"

  if delay_spec is not None:
    d_min, d_max, d_hold, d_period = delay_spec
    robot_cfg = env_cfg.scene.entities["robot"]
    new_acts = tuple(
      dataclasses.replace(
        act,
        delay_min_lag=d_min,
        delay_max_lag=d_max,
        delay_hold_prob=d_hold,
        delay_update_period=d_period,
      )
      for act in robot_cfg.articulation.actuators
    )
    robot_cfg.articulation = dataclasses.replace(robot_cfg.articulation, actuators=new_acts)

  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
  runner_cfg = SuperMimicRunnerCfg(
    actor_obs=args.actor_obs,
    history_length=args.history_length,
    dynamics_hidden_dims=tuple(args.dynamics_hidden_dims),
    actor_hidden_dims=tuple(args.actor_hidden_dims),
  )
  wm = build_world_model(runner_cfg, env, device)
  wm.load_bundle(torch.load(ckpt_dir / "world_model.pt", map_location=device))
  wm.dynamics.eval()

  actor = build_actor(runner_cfg, wm, device)
  actor.load_state_dict(torch.load(ckpt_dir / "actor.pt", map_location=device))
  actor.eval()
  return env, wm, actor, runner_cfg


def _run_rollout(
  args: argparse.Namespace,
  env: RslRlVecEnvWrapper,
  wm,
  actor,
  runner_cfg: SuperMimicRunnerCfg,
  total_steps: int,
  device: str,
  scenario_name: str,
  noisy: bool,
  render_artifacts: bool,
  out_dir: Path,
  rmodel: mujoco.MjModel,
  rdata: mujoco.MjData,
) -> dict:
  robot = env.unwrapped.scene["robot"]
  motion_cmd = env.unwrapped.command_manager.get_term("motion")
  motion = motion_cmd.motion
  active_task_specs = [
    ts for ts in actor.task_specs if runner_cfg.slot_mix.get(ts.name, 0.0) > 0.0
  ]
  leg_mask = np.array([not n.endswith("_foot_joint") for n in robot.joint_names], dtype=bool)
  wheel_mask = ~leg_mask
  proprio = runner_cfg.actor_obs == "proprio"
  H = runner_cfg.history_length

  E = args.num_eval_envs
  T = total_steps + 1
  root_pos_hist = np.zeros((T, E, 3), dtype=np.float64)
  root_quat_hist = np.zeros((T, E, 4), dtype=np.float64)
  jpos_hist = np.zeros((T, E, 16), dtype=np.float64)
  jvel_hist = np.zeros((T, E, 16), dtype=np.float64)
  tau_hist = np.zeros((T, E, 16), dtype=np.float64)
  root_ang_vel_hist = np.zeros((T, E, 3), dtype=np.float64)
  anchor_pos_err = np.zeros((T, E), dtype=np.float64)
  anchor_rot_err = np.zeros((T, E), dtype=np.float64)
  survived = np.ones(E, dtype=bool)

  obs, _ = env.reset()
  _apply_scenario_override(env.unwrapped, scenario_name)
  obs = env.get_observations()

  def _sensor_from_obs(obs_td):
    curr_states = obs_td["full_state"].to(device)
    sim_actor_obs = obs_td["actor"].to(device)
    rep_state = wm.representation.represent(curr_states)
    aux_state = wm.representation.extract_aux_state(curr_states)
    sim_ctx = wm.sim_context.read(env.unwrapped)
    return wm.representation.compute_actor_sensor(
      rep_state,
      sim_ctx,
      aux_state=aux_state,
      sim_actor_obs=sim_actor_obs if proprio else None,
      noisy=noisy and proprio,
    )

  sim_history: torch.Tensor | None = None
  if H > 1:
    seed_sensor = _sensor_from_obs(obs)
    sim_history = seed_sensor.unsqueeze(1).repeat(1, H, 1)

  def record_step(k: int) -> None:
    root_pos_hist[k] = (robot.data.root_link_pos_w - env.unwrapped.scene.env_origins).cpu().numpy()
    root_quat_hist[k] = robot.data.root_link_quat_w.cpu().numpy()
    jpos_hist[k] = robot.data.joint_pos.cpu().numpy()
    jvel_hist[k] = robot.data.joint_vel.cpu().numpy()
    tau_hist[k] = robot.data.actuator_force.cpu().numpy()
    root_ang_vel_hist[k] = robot.data.root_link_ang_vel_b.cpu().numpy()
    anchor_pos_err[k] = motion_cmd.metrics["error_anchor_pos"].cpu().numpy()
    anchor_rot_err[k] = motion_cmd.metrics["error_anchor_rot"].cpu().numpy()

  record_step(0)
  with torch.no_grad():
    for step in range(total_steps):
      obs = env.get_observations()
      curr_states = obs["full_state"].to(device)
      aux_state = wm.representation.extract_aux_state(curr_states)
      motion_times = motion_cmd.time_steps.to(device).clone()

      if H > 1:
        assert sim_history is not None
        hist_tensor = sim_history
      else:
        hist_tensor = _sensor_from_obs(obs).unsqueeze(1)

      goals = {
        ts.name: ts.extract_training_goal(motion, motion_times, aux_state)
        for ts in active_task_specs
      }
      actor_td = build_actor_obs_td(goals, hist_tensor)
      actions = actor(actor_td)

      next_obs, _, dones, extras = env.step(actions)
      truncated = extras.get(
        "time_outs",
        torch.zeros(E, dtype=torch.bool, device=device),
      )
      failed_step = (dones.bool() & ~truncated).cpu().numpy()
      survived &= ~failed_step
      record_step(step + 1)

      if H > 1:
        assert sim_history is not None
        next_sensor = _sensor_from_obs(next_obs)
        shifted = torch.cat([sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
        reset_mask = dones.bool().view(-1, 1, 1)
        sim_history = torch.where(reset_mask, next_sensor.unsqueeze(1), shifted)

  surviving_ids = np.where(survived)[0]
  cohort_ids = surviving_ids if len(surviving_ids) > 0 else np.arange(E)
  best_env = int(cohort_ids[0])

  wheel_gids = {leg: rmodel.geom(f"{leg}_foot_collision").id for leg in ("fr", "fl", "rr", "rl")}
  nose_gids = [rmodel.geom("base_collision3").id, rmodel.geom("base_collision4").id]
  front_sensor_bids = [rmodel.body("lidar1_Link").id, rmodel.body("camera1_Link").id]
  nonwheel_col_gids = [
    gid
    for gid in range(rmodel.ngeom)
    if rmodel.geom_group[gid] == 3 and gid not in set(wheel_gids.values())
  ]
  j_order = [
    mujoco.mj_id2name(rmodel, mujoco.mjtObj.mjOBJ_JOINT, jid)
    for jid in range(rmodel.njnt)
    if rmodel.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE
  ]
  sim_to_xml = [list(robot.joint_names).index(jn) for jn in j_order]

  times = np.arange(T, dtype=np.float64) * 0.02
  com_x = np.zeros(T)
  com_z = np.zeros(T)
  min_nw_z = np.zeros(T)
  min_w_z = np.zeros(T)
  nose_z = np.zeros(T)
  front_sensor_z = np.zeros(T)
  wheelbase = np.zeros(T)
  off_plane_deg = np.zeros(T)
  lateral_tilt_deg = np.zeros(T)
  yaw_twist_deg = np.zeros(T)
  max_self_pen = 0.0
  self_col_frames = 0
  worst_self_pair = "none"
  min_wheel_pair_gap = 99.0
  for k in range(T):
    rdata.qpos[0:3] = root_pos_hist[k, best_env]
    rdata.qpos[3:7] = root_quat_hist[k, best_env]
    rdata.qpos[7:] = jpos_hist[k, best_env, sim_to_xml]
    mujoco.mj_forward(rmodel, rdata)
    frame_has_sc = False
    for ci in range(rdata.ncon):
      con = rdata.contact[ci]
      g1, g2 = int(con.geom1), int(con.geom2)
      if rmodel.geom_bodyid[g1] == 0 or rmodel.geom_bodyid[g2] == 0:
        continue
      pen = max(0.0, float(-con.dist))
      if pen > 0.0:
        frame_has_sc = True
        if pen > max_self_pen:
          max_self_pen = pen
          n1 = mujoco.mj_id2name(rmodel, mujoco.mjtObj.mjOBJ_GEOM, g1) or str(g1)
          n2 = mujoco.mj_id2name(rmodel, mujoco.mjtObj.mjOBJ_GEOM, g2) or str(g2)
          worst_self_pair = f"{n1}<->{n2}@k={k}"
    if frame_has_sc:
      self_col_frames += 1
    d_r = float(np.linalg.norm(rdata.geom_xpos[wheel_gids["fr"]] - rdata.geom_xpos[wheel_gids["rr"]])) - 0.200
    d_l = float(np.linalg.norm(rdata.geom_xpos[wheel_gids["fl"]] - rdata.geom_xpos[wheel_gids["rl"]])) - 0.200
    min_wheel_pair_gap = min(min_wheel_pair_gap, d_r, d_l)
    r_base = rdata.xmat[1].reshape(3, 3)
    by = r_base[:, 1]
    off_plane_deg[k] = math.degrees(math.acos(float(np.clip(by[1], -1.0, 1.0))))
    lateral_tilt_deg[k] = math.degrees(math.asin(float(np.clip(by[2], -1.0, 1.0))))
    yaw_twist_deg[k] = math.degrees(math.asin(float(np.clip(-by[0], -1.0, 1.0))))
    com = rdata.subtree_com[1]
    com_x[k], com_z[k] = float(com[0]), float(com[2])
    min_nw_z[k] = min(geom_bottom_z(rmodel, rdata, gid) for gid in nonwheel_col_gids)
    min_w_z[k] = min(geom_bottom_z(rmodel, rdata, wheel_gids[leg]) for leg in ("fr", "fl", "rr", "rl"))
    nose_z[k] = min(geom_bottom_z(rmodel, rdata, gid) for gid in nose_gids)
    front_sensor_z[k] = min(float(rdata.xpos[bid][2]) for bid in front_sensor_bids)
    wheelbase[k] = float(rdata.geom_xpos[wheel_gids["fr"]][0] - rdata.geom_xpos[wheel_gids["rr"]][0])

  pitch_deg = unwrap_pitch_deg(root_quat_hist[:, best_env, :])
  omega_y = root_ang_vel_hist[:, best_env, 1]
  tau_leg_signed = tau_hist[:, best_env, :][:, leg_mask]
  vel_leg_signed = jvel_hist[:, best_env, :][:, leg_mask]
  tau_wheel_signed = tau_hist[:, best_env, :][:, wheel_mask]
  vel_wheel_signed = jvel_hist[:, best_env, :][:, wheel_mask]
  tau_leg_abs = np.abs(tau_leg_signed)
  tau_leg_max = np.max(tau_leg_abs, axis=1)
  tau_wheel_abs = np.abs(tau_wheel_signed)
  tau_wheel_max = np.max(tau_wheel_abs, axis=1)
  vel_leg_max = np.max(np.abs(vel_leg_signed), axis=1)
  leg_power_abs = np.abs(tau_leg_signed * vel_leg_signed)
  wheel_power_abs = np.abs(tau_wheel_signed * vel_wheel_signed)
  total_mech_power_W = np.sum(leg_power_abs, axis=1) + np.sum(wheel_power_abs, axis=1)

  air_frames = np.where(min_w_z > 0.015)[0]
  flight_dur = float(len(air_frames) * 0.02)
  t_lo = float(times[air_frames[0]]) if len(air_frames) > 0 else 0.0
  t_td = float(times[air_frames[-1]]) if len(air_frames) > 0 else 0.0
  p_signed_best = tau_hist[:, best_env, :] * jvel_hist[:, best_env, :]
  net_regen_best = np.maximum(0.0, -np.sum(p_signed_best, axis=1))
  sum_regen_best = np.sum(np.maximum(0.0, -p_signed_best), axis=1)
  p_signed_cohort = tau_hist[:, cohort_ids, :] * jvel_hist[:, cohort_ids, :]
  net_regen_cohort = np.maximum(0.0, -np.sum(p_signed_cohort, axis=2))
  if len(air_frames) > 0:
    pre_lo = times < t_lo
    mid_air = (times >= t_lo) & (times < t_td)
    post_td = times >= t_td
  else:
    pre_lo = times < 0.75
    mid_air = (times >= 0.75) & (times < 1.35)
    post_td = times >= 1.35
  post_air = np.where(times >= t_td)[0] if len(air_frames) > 0 else np.arange(T // 2, T)

  robot_mass = 49.152
  a_com_z = np.zeros(T, dtype=np.float64)
  if T >= 3:
    a_com_z[1:-1] = (com_z[2:] - 2.0 * com_z[1:-1] + com_z[:-2]) / (0.02**2)
  grf_z_N = robot_mass * np.maximum(0.0, a_com_z + 9.81)
  land_start_k = max(1, int(round(max(0.0, t_td - 0.04) / 0.02))) if len(air_frames) > 0 else max(1, T // 2)
  land_grf_slice = grf_z_N[land_start_k : max(land_start_k + 1, T - 1)]
  peak_landing_grf_N = float(np.max(land_grf_slice))
  leg_acc = np.abs(np.diff(vel_leg_signed, axis=0)) / 0.02
  peak_leg_acc = float(np.max(leg_acc))
  peak_landing_leg_acc = float(np.max(leg_acc[min(land_start_k, len(leg_acc) - 1) :]))

  metrics = {
    "scenario": scenario_name,
    "task_id": args.task_id,
    "checkpoint_dir": str(args.checkpoint_dir),
    "num_eval_envs": E,
    "survival_rate": float(np.mean(survived)),
    "best_env_idx": best_env,
    "apex_com_z_m": float(np.max(com_z)),
    "flight_duration_s": flight_dur,
    "t_liftoff_s": t_lo,
    "t_touchdown_s": t_td,
    "min_pitch_deg": float(np.min(pitch_deg)),
    "final_pitch_deg": float(pitch_deg[-1]),
    "max_off_plane_deg": float(np.max(off_plane_deg)),
    "max_abs_lateral_tilt_deg": float(np.max(np.abs(lateral_tilt_deg))),
    "max_abs_yaw_twist_deg": float(np.max(np.abs(yaw_twist_deg))),
    "net_x_displacement_m": float(com_x[-1] - com_x[0]),
    "max_leg_torque_Nm": float(np.max(tau_leg_max)),
    "p99_leg_torque_Nm": float(np.percentile(tau_leg_abs, 99)),
    "rms_leg_torque_Nm": float(np.sqrt(np.mean(tau_leg_abs**2))),
    "worst_cohort_max_leg_torque_Nm": float(np.max(np.abs(tau_hist[:, cohort_ids, :][:, :, leg_mask]))),
    "max_wheel_torque_Nm": float(np.max(tau_wheel_max)),
    "p99_wheel_torque_Nm": float(np.percentile(tau_wheel_abs, 99)),
    "rms_wheel_torque_Nm": float(np.sqrt(np.mean(tau_wheel_abs**2))),
    "worst_cohort_max_wheel_torque_Nm": float(np.max(np.abs(tau_hist[:, cohort_ids, :][:, :, wheel_mask]))),
    "max_leg_joint_vel_rad_s": float(np.max(vel_leg_max)),
    "worst_cohort_max_leg_vel_rad_s": float(np.max(np.abs(jvel_hist[:, cohort_ids, :][:, :, leg_mask]))),
    "peak_leg_mech_power_W": float(np.max(leg_power_abs)),
    "peak_total_mech_power_W": float(np.max(total_mech_power_W)),
    "peak_net_regen_W": float(np.max(net_regen_best)),
    "worst_cohort_peak_net_regen_W": float(np.max(net_regen_cohort)),
    "peak_sum_regen_W": float(np.max(sum_regen_best)),
    "crouch_peak_net_regen_W": float(np.max(net_regen_best[pre_lo])) if np.any(pre_lo) else 0.0,
    "air_peak_net_regen_W": float(np.max(net_regen_best[mid_air])) if np.any(mid_air) else 0.0,
    "landing_peak_net_regen_W": float(np.max(net_regen_best[post_td])) if np.any(post_td) else 0.0,
    "total_regen_energy_J": float(np.sum(net_regen_best) * 0.02),
    "total_leg_mech_energy_J": float(np.sum(leg_power_abs) * 0.02),
    "total_wheel_mech_energy_J": float(np.sum(wheel_power_abs) * 0.02),
    "leg_copper_loss_Nm2s": float(np.sum(tau_leg_signed**2) * 0.02),
    "wheel_copper_loss_Nm2s": float(np.sum(tau_wheel_signed**2) * 0.02),
    "min_nonwheel_z_all_m": float(np.min(min_nw_z)),
    "min_nose_z_m": float(np.min(nose_z)),
    "min_front_sensor_z_m": float(np.min(front_sensor_z)),
    "min_nonwheel_z_midair_m": (
      float(np.min(min_nw_z[air_frames[len(air_frames) // 5 : -max(1, len(air_frames) // 5)]]))
      if len(air_frames) >= 5
      else float(np.min(min_nw_z))
    ),
    "max_self_penetration_m": float(max_self_pen),
    "self_collision_frames": int(self_col_frames),
    "worst_self_collision_pair": worst_self_pair,
    "min_wheel_pair_gap_m": float(min_wheel_pair_gap),
    "peak_landing_grf_N": peak_landing_grf_N,
    "peak_landing_grf_bw": peak_landing_grf_N / (robot_mass * 9.81),
    "peak_total_grf_N": float(np.max(grf_z_N)),
    "peak_leg_acc_rad_s2": peak_leg_acc,
    "peak_landing_leg_acc_rad_s2": peak_landing_leg_acc,
    "max_landing_wheelbase_m": float(np.max(wheelbase[post_air])),
    "min_landing_wheelbase_m": float(np.min(wheelbase[post_air])),
    "mean_anchor_pos_err_m": float(np.mean(anchor_pos_err[:, best_env])),
    "mean_anchor_rot_err_rad": float(np.mean(anchor_rot_err[:, best_env])),
  }

  if render_artifacts:
    np.savez(
      out_dir / f"{args.render_prefix}_motor_curves.npz",
      times=times,
      joint_names=np.asarray(list(robot.joint_names)),
      leg_mask=leg_mask,
      wheel_mask=wheel_mask,
      jpos=jpos_hist[:, best_env],
      jvel=jvel_hist[:, best_env],
      tau=tau_hist[:, best_env],
      grf_z_N=grf_z_N,
      com_x=com_x,
      com_z=com_z,
      pitch_deg=pitch_deg,
      off_plane_deg=off_plane_deg,
      lateral_tilt_deg=lateral_tilt_deg,
      yaw_twist_deg=yaw_twist_deg,
      omega_y=omega_y,
      nose_z=nose_z,
      min_nw_z=min_nw_z,
    )
    _render_motor_curves(
      out_dir=out_dir,
      prefix=args.render_prefix,
      metrics=metrics,
      times=times,
      joint_names=list(robot.joint_names),
      jvel_env=jvel_hist[:, best_env],
      tau_env=tau_hist[:, best_env],
      leg_mask=leg_mask,
      wheel_mask=wheel_mask,
      t_lo=t_lo,
      t_td=t_td,
      has_air=len(air_frames) > 0,
    )
    _render_visuals(
      out_dir=out_dir,
      prefix=args.render_prefix,
      metrics=metrics,
      times=times,
      com_x=com_x,
      com_z=com_z,
      pitch_deg=pitch_deg,
      omega_y=omega_y,
      tau_leg_max=tau_leg_max,
      tau_wheel_max=tau_wheel_max,
      vel_leg_max=vel_leg_max,
      min_nw_z=min_nw_z,
      min_w_z=min_w_z,
      nose_z=nose_z,
      wheelbase=wheelbase,
      air_frames=air_frames,
      root_pos_hist=root_pos_hist,
      root_quat_hist=root_quat_hist,
      jpos_hist=jpos_hist,
      best_env=best_env,
      sim_to_xml=sim_to_xml,
      rmodel=rmodel,
      rdata=rdata,
    )

  return metrics


def _render_visuals(
  *,
  out_dir: Path,
  prefix: str,
  metrics: dict,
  times: np.ndarray,
  com_x: np.ndarray,
  com_z: np.ndarray,
  pitch_deg: np.ndarray,
  omega_y: np.ndarray,
  tau_leg_max: np.ndarray,
  tau_wheel_max: np.ndarray,
  vel_leg_max: np.ndarray,
  min_nw_z: np.ndarray,
  min_w_z: np.ndarray,
  nose_z: np.ndarray,
  wheelbase: np.ndarray,
  air_frames: np.ndarray,
  root_pos_hist: np.ndarray,
  root_quat_hist: np.ndarray,
  jpos_hist: np.ndarray,
  best_env: int,
  sim_to_xml: list[int],
  rmodel: mujoco.MjModel,
  rdata: mujoco.MjData,
) -> None:
  T = len(times)
  font_lg, font_sm = get_fonts()

  # Keyframe strip (8 frames)
  kw, kh = 520, 420
  renderer = mujoco.Renderer(rmodel, height=kh, width=kw)
  cam_kf = make_camera(azimuth=-82.0, elevation=-10.0, distance=2.15, lookat=[0.0, 0.0, 0.48])
  apex_i = int(np.argmax(com_z))
  inv_i = int(np.argmin(np.abs(pitch_deg + 180.0)))
  lo_i = int(air_frames[0]) if len(air_frames) > 0 else max(0, apex_i - 10)
  td_i = int(air_frames[-1]) if len(air_frames) > 0 else min(T - 1, apex_i + 10)
  crouch_i = max(0, lo_i - 12)
  nose_win_end = min(T, max(apex_i + 1, td_i + 10))
  pre_land_i = int(np.argmin(nose_z[apex_i:nose_win_end]) + apex_i) if nose_win_end > apex_i else max(0, td_i - 3)
  land_i = min(T - 1, td_i + 4)
  recover_i = min(T - 1, td_i + 16)
  picks = [
    (0, "Start"),
    (crouch_i, "Crouch"),
    (lo_i, "Takeoff"),
    (inv_i, "Inverted"),
    (pre_land_i, "Pre-Land"),
    (land_i, "Landing"),
    (recover_i, "Recover"),
    (T - 1, "Hold"),
  ]
  hdr_h, cap_h = 44, 34
  canvas = Image.new("RGB", (4 * kw, hdr_h + 2 * (kh + cap_h)), (15, 20, 29))
  draw = ImageDraw.Draw(canvas)
  title = (
    f"Thunder V5 Backflip Rollout  |  Survival {100.0 * metrics['survival_rate']:.0f}%  |  "
    f"Apex {metrics['apex_com_z_m']:.2f} m  |  Peak Tau {metrics['max_leg_torque_Nm']:.1f} Nm  |  "
    f"Peak Vel {metrics['max_leg_joint_vel_rad_s']:.2f} rad/s"
  )
  draw.text((20, 12), title, font=font_lg, fill=(241, 245, 249))
  for idx_cell, (k, label) in enumerate(picks):
    r, c = divmod(idx_cell, 4)
    rdata.qpos[0:3] = root_pos_hist[k, best_env]
    rdata.qpos[3:7] = root_quat_hist[k, best_env]
    rdata.qpos[7:] = jpos_hist[k, best_env, sim_to_xml]
    mujoco.mj_forward(rmodel, rdata)
    cam_kf.lookat[0] = 0.65 * float(com_x[k])
    cam_kf.lookat[2] = 0.48
    renderer.update_scene(rdata, camera=cam_kf)
    tile = Image.fromarray(renderer.render(), mode="RGB")
    x0, y0 = c * kw, hdr_h + r * (kh + cap_h)
    canvas.paste(tile, (x0, y0))
    draw.rectangle([(x0, y0 + kh), (x0 + kw, y0 + kh + cap_h)], fill=(22, 29, 41))
    cap = f"{label}   t={times[k]:.2f}s   z={com_z[k]:.2f}m   pitch={pitch_deg[k]:+.0f}deg"
    draw.text((x0 + kw // 2, y0 + kh + cap_h // 2), cap, font=font_sm, fill=(226, 232, 240), anchor="mm")
  renderer.close()
  canvas.save(out_dir / f"{prefix}_keyframes.png")

  # Dynamics figure
  plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#475569", "axes.grid": True, "grid.alpha": 0.25})
  fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.6), sharex=True)
  axes[0, 0].plot(times, com_z, color="#2563eb", lw=2.0, label="CoM z (m)")
  axes[0, 0].plot(times, com_x, color="#ea580c", lw=1.6, ls="--", label="CoM x (m)")
  axes[0, 0].set_ylabel("Position (m)")
  axes[0, 0].set_title("CoM Trajectory")
  axes[0, 0].legend(loc="upper right", fontsize=8)

  ax_p = axes[0, 1]
  ax_p.plot(times, pitch_deg, color="#0f766e", lw=2.0, label="Pitch (deg)")
  ax_p2 = ax_p.twinx()
  ax_p2.plot(times, omega_y, color="#dc2626", lw=1.4, ls="--", label="wy (rad/s)")
  ax_p.set_ylabel("Pitch (deg)", color="#0f766e")
  ax_p2.set_ylabel("wy (rad/s)", color="#dc2626")
  ax_p.set_title("Pitch Rotation")

  ax_t = axes[1, 0]
  l1, = ax_t.plot(times, tau_leg_max, color="#dc2626", lw=2.0, label="Peak Leg Tau (Nm)")
  l2 = ax_t.axhline(120.0, color="#dc2626", ls=":", lw=1.2, label="120 Nm Limit")
  l3, = ax_t.plot(times, tau_wheel_max * 5.0, color="#0891b2", lw=1.5, label="5x Wheel Tau (Nm)")
  ax_t2 = ax_t.twinx()
  l4, = ax_t2.plot(times, vel_leg_max, color="#4f46e5", lw=1.5, alpha=0.85, label="Peak Leg Vel (rad/s)")
  l5 = ax_t2.axhline(17.48, color="#4f46e5", ls="--", lw=1.0, label="17.48 rad/s Limit")
  ax_t.set_ylabel("Torque (Nm)")
  ax_t2.set_ylabel("Joint Vel (rad/s)", color="#4f46e5")
  ax_t.set_xlabel("Time (s)")
  ax_t.set_title("Actuator Torque & Speed")
  lines = [l1, l2, l3, l4, l5]
  ax_t.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=7.5)

  ax_c = axes[1, 1]
  ax_c.plot(times, min_nw_z, color="#059669", lw=1.8, label="Min Body Clearance (m)")
  ax_c.plot(times, nose_z, color="#d97706", lw=1.4, ls="-.", label="Front Nose Min z (m)")
  ax_c.plot(times, min_w_z, color="#334155", lw=1.5, ls="--", label="Min Wheel Bottom (m)")
  ax_c.plot(times, wheelbase, color="#7c3aed", lw=1.6, label="Wheelbase (m)")
  ax_c.axhline(0.726, color="#7c3aed", ls=":", lw=1.0, label="Stand Wheelbase")
  ax_c.set_ylabel("Meters (m)")
  ax_c.set_xlabel("Time (s)")
  ax_c.set_title("Clearance & Wheelbase")
  ax_c.legend(loc="upper right", fontsize=7.0)

  fig.suptitle(
    f"Thunder V5 Backflip  |  TauL={metrics['max_leg_torque_Nm']:.1f}Nm  TauW={metrics['max_wheel_torque_Nm']:.1f}Nm  "
    f"Vel={metrics['max_leg_joint_vel_rad_s']:.2f}rad/s  NoseClr={metrics['min_nose_z_m']*1000:.0f}mm  LandGRF={metrics['peak_landing_grf_bw']:.1f}BW",
    fontsize=10.5,
    fontweight="bold",
  )
  fig.tight_layout(rect=[0, 0, 1, 0.95])
  fig.savefig(out_dir / f"{prefix}_dynamics.png", dpi=150)
  plt.close(fig)

  # Dual-view MP4 (1.0x + 0.4x slow-mo)
  renderer = mujoco.Renderer(rmodel, height=PANEL_H, width=PANEL_W)
  cam_sag = make_camera(azimuth=-90.0, elevation=-6.0, distance=2.28, lookat=[0.0, 0.0, 0.45])
  cam_iso = make_camera(azimuth=-50.0, elevation=-18.0, distance=2.18, lookat=[0.0, 0.0, 0.45])
  base_frames: list[Image.Image] = []
  for k in range(T):
    rdata.qpos[0:3] = root_pos_hist[k, best_env]
    rdata.qpos[3:7] = root_quat_hist[k, best_env]
    rdata.qpos[7:] = jpos_hist[k, best_env, sim_to_xml]
    mujoco.mj_forward(rmodel, rdata)
    cx = 0.65 * float(com_x[k])
    cam_sag.lookat[0], cam_sag.lookat[2] = cx, 0.46
    renderer.update_scene(rdata, camera=cam_sag)
    img_l = renderer.render()
    cam_iso.lookat[0], cam_iso.lookat[2] = cx, 0.46
    renderer.update_scene(rdata, camera=cam_iso)
    img_r = renderer.render()
    base_frames.append(Image.fromarray(np.concatenate([img_l, img_r], axis=1), mode="RGB"))
  renderer.close()

  dur_s = float(times[-1])
  out_mp4 = out_dir / f"{prefix}_rollout.mp4"
  ffmpeg_exe = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
  ff_cmd = [
    ffmpeg_exe,
    "-y",
    "-f",
    "rawvideo",
    "-vcodec",
    "rawvideo",
    "-s",
    f"{COMP_W}x{COMP_H}",
    "-pix_fmt",
    "rgb24",
    "-r",
    "50",
    "-i",
    "-",
    "-c:v",
    "libx264",
    "-pix_fmt",
    "yuv420p",
    "-crf",
    "18",
    "-movflags",
    "+faststart",
    str(out_mp4),
  ]
  proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
  assert proc.stdin is not None

  def draw_hud(img: Image.Image, speed_tag: str, k: int) -> Image.Image:
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([(0, 0), (COMP_W, 40)], fill=(12, 16, 24, 195))
    prog_w = int(COMP_W * np.clip(times[k] / max(dur_s, 1e-6), 0.0, 1.0))
    d.rectangle([(0, 40), (prog_w, 43)], fill=(56, 189, 248, 255))
    d.line([(PANEL_W, 0), (PANEL_W, COMP_H)], fill=(255, 255, 255, 70), width=2)
    left_txt = f"{speed_tag}  |  t = {times[k]:4.2f} s  |  TauL = {tau_leg_max[k]:5.1f} Nm"
    right_txt = f"CoM z = {com_z[k]:4.2f} m   Pitch = {pitch_deg[k]:+6.1f} deg   wy = {omega_y[k]:+5.1f} rad/s"
    d.text((16, 10), left_txt, font=font_lg, fill=(241, 245, 249, 255))
    d.text((COMP_W - 16, 10), right_txt, font=font_lg, fill=(226, 232, 240, 255), anchor="ra")
    d.rectangle([(14, COMP_H - 34), (112, COMP_H - 10)], fill=(12, 16, 24, 175))
    d.text((63, COMP_H - 22), "Sagittal", font=font_sm, fill=(226, 232, 240, 255), anchor="mm")
    d.rectangle([(PANEL_W + 14, COMP_H - 34), (PANEL_W + 122, COMP_H - 10)], fill=(12, 16, 24, 175))
    d.text((PANEL_W + 68, COMP_H - 22), "3/4 View", font=font_sm, fill=(226, 232, 240, 255), anchor="mm")
    return img

  for k in range(T):
    proc.stdin.write(draw_hud(base_frames[k].copy(), "1.0x", k).tobytes())
  n_slow = int(round(T / 0.4))
  for j in range(n_slow):
    k = min(int(round(j * 0.4)), T - 1)
    proc.stdin.write(draw_hud(base_frames[k].copy(), "0.4x", k).tobytes())
  proc.stdin.close()
  stderr_b = proc.stderr.read() if proc.stderr else b""
  rc = proc.wait()
  if rc != 0:
    raise RuntimeError(f"ffmpeg failed ({rc}): {stderr_b.decode('utf-8', 'replace')}")
  print(f"[EVAL DONE] Saved {prefix} MP4 + keyframes + dynamics in {out_dir}", flush=True)


def _render_motor_curves(
  *,
  out_dir: Path,
  prefix: str,
  metrics: dict,
  times: np.ndarray,
  joint_names: list[str],
  jvel_env: np.ndarray,
  tau_env: np.ndarray,
  leg_mask: np.ndarray,
  wheel_mask: np.ndarray,
  t_lo: float,
  t_td: float,
  has_air: bool,
) -> None:
  plt.rcParams.update(
    {"font.size": 9, "axes.edgecolor": "#475569", "axes.grid": True, "grid.alpha": 0.25}
  )
  fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))

  groups = [
    ("Hip", "_hip_joint", "#0284c7"),
    ("Thigh", "_thigh_joint", "#dc2626"),
    ("Calf", "_calf_joint", "#059669"),
  ]

  ax_tq = axes[0, 0]
  for label, suffix, color in groups:
    idxs = [i for i, n in enumerate(joint_names) if n.endswith(suffix)]
    if idxs:
      ax_tq.plot(times, np.max(np.abs(tau_env[:, idxs]), axis=1), color=color, lw=1.8, label=label)
  ax_tq.axhline(120.0, color="#dc2626", ls="--", lw=1.2, label="120 Nm Limit")
  ax_tq.axhline(100.0, color="#ea580c", ls=":", lw=1.2, label="100 Nm Sag")
  ax_tq.set_ylabel("Peak |Torque| (Nm)")
  ax_tq.set_title("Leg Motor Peak Torque by Group")
  ax_tq.legend(loc="upper right", fontsize=8)

  ax_sp = axes[0, 1]
  for label, suffix, color in groups:
    idxs = [i for i, n in enumerate(joint_names) if n.endswith(suffix)]
    if idxs:
      ax_sp.plot(times, np.max(np.abs(jvel_env[:, idxs]), axis=1), color=color, lw=1.8, label=label)
  ax_sp.axhline(17.48, color="#4f46e5", ls="--", lw=1.2, label="17.48 rad/s Knee")
  ax_sp.set_ylabel("Peak |Joint Vel| (rad/s)")
  ax_sp.set_title("Leg Joint Peak Speed by Group")
  ax_sp.legend(loc="upper right", fontsize=8)

  ax_wh = axes[1, 0]
  wheels = [
    ("FR", "fr_foot_joint", "#2563eb"),
    ("FL", "fl_foot_joint", "#16a34a"),
    ("RR", "rr_foot_joint", "#d97706"),
    ("RL", "rl_foot_joint", "#9333ea"),
  ]
  for label, jname, color in wheels:
    if jname in joint_names:
      idx = joint_names.index(jname)
      ax_wh.plot(times, np.abs(tau_env[:, idx]), color=color, lw=1.5, alpha=0.9, label=label)
  ax_wh.axhline(17.0, color="#dc2626", ls="--", lw=1.2, label="17 Nm Limit")
  ax_wh.axhline(12.0, color="#64748b", ls=":", lw=1.2, label="12 Nm Target")
  ax_wh.set_xlabel("Time (s)")
  ax_wh.set_ylabel("|Wheel Torque| (Nm)")
  ax_wh.set_title("Wheel Hub Torque per Wheel")
  ax_wh.legend(loc="upper right", fontsize=7.5)

  ax_env = axes[1, 1]
  if has_air:
    m_to = times <= t_lo
    m_fl = (times > t_lo) & (times <= t_td)
    m_ld = times > t_td
  else:
    m_to = times <= 1.0
    m_fl = np.zeros_like(times, dtype=bool)
    m_ld = times > 1.0
  phases = [
    ("Takeoff", m_to, "#2563eb"),
    ("Flight", m_fl, "#ea580c"),
    ("Landing/Hold", m_ld, "#059669"),
  ]
  for p_label, p_mask, p_col in phases:
    if np.any(p_mask):
      vs = np.abs(jvel_env[p_mask][:, leg_mask]).ravel()
      ts = np.abs(tau_env[p_mask][:, leg_mask]).ravel()
      ax_env.scatter(vs, ts, s=10, alpha=0.55, color=p_col, label=p_label)
  max_v = float(np.max(np.abs(jvel_env[:, leg_mask])))
  x_hi = max(19.0, max_v + 1.0)
  v_grid = np.linspace(0.5, x_hi, 200)
  ax_env.plot(v_grid, np.minimum(125.0, 850.0 / v_grid), color="#0ea5e9", ls="-.", lw=1.1, label="850 W")
  ax_env.plot(v_grid, np.minimum(125.0, 1200.0 / v_grid), color="#a855f7", ls="-.", lw=1.1, label="1200 W")
  ax_env.axvline(17.48, color="#4f46e5", ls="--", lw=1.2)
  ax_env.axhline(120.0, color="#dc2626", ls="--", lw=1.2)
  ax_env.set_xlim(0.0, x_hi)
  ax_env.set_ylim(0.0, 128.0)
  ax_env.set_xlabel("|Joint Vel| (rad/s)")
  ax_env.set_ylabel("|Joint Torque| (Nm)")
  ax_env.set_title("Leg Motor Torque-Speed Operating Envelope")
  ax_env.legend(loc="upper right", fontsize=7.5)

  fig.suptitle(
    f"Thunder V5 Motor Curves  |  MaxTauL={metrics['max_leg_torque_Nm']:.1f}Nm  "
    f"MaxVel={metrics['max_leg_joint_vel_rad_s']:.2f}rad/s  "
    f"PeakP={metrics['peak_total_mech_power_W']:.0f}W  "
    f"I2t={metrics['leg_copper_loss_Nm2s']:.0f}Nm2s  "
    f"OffPlane={metrics['max_off_plane_deg']:.1f}deg",
    fontsize=10.5,
    fontweight="bold",
  )
  fig.tight_layout(rect=[0, 0, 1, 0.95])
  fig.savefig(out_dir / f"{prefix}_motor_curves.png", dpi=150)
  plt.close(fig)


def verify_onnx_export(ckpt_dir: Path) -> dict:
  onnx_path = ckpt_dir / "policy_motion.onnx"
  info: dict = {"exists": onnx_path.exists(), "verified": False}
  if not onnx_path.exists():
    return info
  try:
    import onnx

    model_onnx = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_onnx)
    info = {
      "exists": True,
      "verified": True,
      "path": str(onnx_path),
      "size_bytes": onnx_path.stat().st_size,
      "inputs": [inp.name for inp in model_onnx.graph.input],
      "outputs": [out.name for out in model_onnx.graph.output],
    }
    print(f"[ONNX OK] {onnx_path} ({info['size_bytes']} bytes)", flush=True)
  except Exception as exc:
    info["error"] = str(exc)
    print(f"[ONNX WARN] {exc}", flush=True)
  return info


def eval_policy(args: argparse.Namespace) -> None:
  configure_torch_backends()
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  ckpt_dir = Path(args.checkpoint_dir)

  ext_npz = out_dir / "_eval_motion_extended.npz"
  base_len = build_extended_motion(Path(args.motion_file), ext_npz, args.post_hold_frames)
  total_steps = base_len + args.post_hold_frames - 2
  rmodel, rdata = build_render_model(THUNDER_V5_XML)

  if args.nominal_clean_only:
    env, wm, actor, runner_cfg = _build_env_and_models(
      args, ext_npz, device, delay_spec=(0, 0, 1.0, 0)
    )
    nominal_metrics = _run_rollout(
      args,
      env,
      wm,
      actor,
      runner_cfg,
      total_steps,
      device,
      scenario_name="nominal_clean",
      noisy=False,
      render_artifacts=True,
      out_dir=out_dir,
      rmodel=rmodel,
      rdata=rdata,
    )
    env.close()
    verify_onnx_export(ckpt_dir)
    (out_dir / "sim2real_metrics.json").write_text(
      json.dumps(nominal_metrics, indent=2), encoding="utf-8"
    )
    print("[NOMINAL CLEAN]", json.dumps(nominal_metrics, indent=2), flush=True)
    return

  if not args.run_stress_suite:
    env, wm, actor, runner_cfg = _build_env_and_models(args, ext_npz, device, delay_spec=None)
    metrics = _run_rollout(
      args,
      env,
      wm,
      actor,
      runner_cfg,
      total_steps,
      device,
      scenario_name="nominal_dr",
      noisy=False,
      render_artifacts=True,
      out_dir=out_dir,
      rmodel=rmodel,
      rdata=rdata,
    )
    env.close()
    (out_dir / "rl_rollout_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[METRICS]", json.dumps(metrics, indent=2), flush=True)
    return

  scenario_groups: list[tuple[tuple[int, int, float, int] | None, list[tuple[str, bool, bool]]]] = [
    (
      (0, 0, 1.0, 0),
      [
        ("nominal_clean", False, True),
        ("voltage_sag_100nm", True, False),
        ("wheel_sag_12nm", True, False),
        ("slick_floor_mu045", True, False),
        ("heavy_payload_plus10pct", True, False),
      ],
    ),
    (None, [("noisy_full_dr", True, False)]),
    ((3, 3, 1.0, 0), [("heavy_delay_15ms", True, False)]),
  ]

  report_scenarios: dict[str, dict] = {}
  nominal_metrics: dict | None = None
  for delay_spec, items in scenario_groups:
    env, wm, actor, runner_cfg = _build_env_and_models(args, ext_npz, device, delay_spec=delay_spec)
    for sc_name, noisy, do_render in items:
      sc_metrics = _run_rollout(
        args,
        env,
        wm,
        actor,
        runner_cfg,
        total_steps,
        device,
        scenario_name=sc_name,
        noisy=noisy,
        render_artifacts=do_render,
        out_dir=out_dir,
        rmodel=rmodel,
        rdata=rdata,
      )
      report_scenarios[sc_name] = sc_metrics
      print(f"[SCENARIO {sc_name}]", json.dumps(sc_metrics, indent=2), flush=True)
      if sc_name == "nominal_clean":
        nominal_metrics = sc_metrics
    env.close()
    del env, wm, actor
    gc.collect()
    if torch.cuda.is_available():
      torch.cuda.empty_cache()

  onnx_info = verify_onnx_export(ckpt_dir)
  if nominal_metrics is not None:
    (out_dir / "sim2real_metrics.json").write_text(
      json.dumps(nominal_metrics, indent=2), encoding="utf-8"
    )
  stress_report = {
    "task_id": args.task_id,
    "checkpoint_dir": str(ckpt_dir),
    "actor_obs": args.actor_obs,
    "history_length": args.history_length,
    "onnx": onnx_info,
    "scenarios": report_scenarios,
  }
  (out_dir / "sim2real_stress_report.json").write_text(
    json.dumps(stress_report, indent=2), encoding="utf-8"
  )


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--task-id", default="SuperMimic-GenCoord-ThunderV5")
  ap.add_argument("--checkpoint-dir", required=True)
  ap.add_argument("--motion-file", required=True)
  ap.add_argument("--out-dir", required=True)
  ap.add_argument("--dynamics-hidden-dims", type=int, nargs="+", default=[1024, 1024, 1024])
  ap.add_argument("--actor-hidden-dims", type=int, nargs="+", default=[1024, 512, 256])
  ap.add_argument("--actor-obs", default="rep_state")
  ap.add_argument("--history-length", type=int, default=1)
  ap.add_argument("--num-eval-envs", type=int, default=32)
  ap.add_argument("--post-hold-frames", type=int, default=40)
  ap.add_argument("--run-stress-suite", action="store_true")
  ap.add_argument("--nominal-clean-only", action="store_true")
  ap.add_argument("--render-prefix", default="thunder_v5_backflip_rl")
  ap.add_argument("--device", default=None)
  args = ap.parse_args()
  eval_policy(args)


if __name__ == "__main__":
  main()
