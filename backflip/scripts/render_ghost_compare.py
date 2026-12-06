"""Render 3D ghost-overlay videos, keyframe strips, and tracking plots comparing Reference vs V6/V7."""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
  sys.path.insert(0, str(THIS_DIR))

from mjlab.utils.torch import configure_torch_backends  # noqa: E402
from supermimic.tasks.task_spec import build_actor_obs_td  # noqa: E402

from eval_thunder_supermimic import (  # noqa: E402
  COMP_H,
  COMP_W,
  PANEL_H,
  PANEL_W,
  THUNDER_V5_XML,
  _apply_scenario_override,
  _build_env_and_models,
  build_extended_motion,
  build_render_model,
  geom_bottom_z,
  get_fonts,
  make_camera,
  unwrap_pitch_deg,
)

TASK_ID = "SuperMimic-GenCoord-ThunderV5-Sim2Real"
MOTION_FILE = Path("/root/autodl-tmp/supermimic_ws/thunder_backflip/thunder_v5_backflip_50hz.npz")
CANDIDATES = [
  ("v6", Path("/root/autodl-tmp/supermimic_ws/supermimic/logs/SuperMimic-GenCoord-ThunderV5-Sim2Real/2026-12-02_23-16-31")),
  ("v7", Path("/root/autodl-tmp/supermimic_ws/supermimic/logs/SuperMimic-GenCoord-ThunderV5-Sim2Real/2026-12-02_23-45-36")),
]


def _make_ghost_vopt() -> mujoco.MjvOption:
  vopt = mujoco.MjvOption()
  mujoco.mjv_defaultOption(vopt)
  vopt.geomgroup[:] = 0
  vopt.geomgroup[2] = 1
  vopt.sitegroup[:] = 0
  return vopt


def _update_scene_with_ghost(
  renderer: mujoco.Renderer,
  rmodel: mujoco.MjModel,
  rdata_real: mujoco.MjData,
  rdata_ghost: mujoco.MjData,
  vopt_ghost: mujoco.MjvOption,
  cam: mujoco.MjvCamera,
  foot_mat_id: int,
) -> None:
  """Render actual robot cleanly, then overlay translucent cyan reference ghost."""
  renderer.update_scene(rdata_real, camera=cam)
  scene = renderer.scene
  n0 = scene.ngeom
  mujoco.mjv_addGeoms(
    rmodel,
    rdata_ghost,
    vopt_ghost,
    mujoco.MjvPerturb(),
    mujoco.mjtCatBit.mjCAT_DYNAMIC,
    scene,
  )
  n1 = scene.ngeom
  for idx in range(n0, n1):
    g = scene.geoms[idx]
    is_wheel = (
      g.objtype == mujoco.mjtObj.mjOBJ_GEOM
      and 0 <= g.objid < rmodel.ngeom
      and int(rmodel.geom_matid[g.objid]) == foot_mat_id
    )
    g.matid = -1
    if is_wheel:
      g.rgba[:] = [0.04, 0.58, 0.90, 0.42]
    else:
      g.rgba[:] = [0.10, 0.85, 1.00, 0.34]
    g.emission = 0.28
    g.specular = 0.15
    g.shininess = 0.20


def _rollout_candidate(
  tag: str,
  ckpt_dir: Path,
  ext_npz: Path,
  total_steps: int,
  out_dir: Path,
  rmodel: mujoco.MjModel,
  rdata_real: mujoco.MjData,
  rdata_ghost: mujoco.MjData,
  device: str,
) -> dict:
  args = SimpleNamespace(
    task_id=TASK_ID,
    checkpoint_dir=str(ckpt_dir),
    num_eval_envs=8,
    actor_obs="proprio",
    history_length=5,
    dynamics_hidden_dims=[1024, 1024, 1024],
    actor_hidden_dims=[1024, 512, 256],
  )
  env, wm, actor, runner_cfg = _build_env_and_models(
    args, ext_npz, device, delay_spec=(0, 0, 1.0, 0)
  )
  robot = env.unwrapped.scene["robot"]
  motion_cmd = env.unwrapped.command_manager.get_term("motion")
  motion = motion_cmd.motion
  active_task_specs = [
    ts for ts in actor.task_specs if runner_cfg.slot_mix.get(ts.name, 0.0) > 0.0
  ]
  H = runner_cfg.history_length
  E = args.num_eval_envs
  T = total_steps + 1

  root_pos_hist = np.zeros((T, E, 3), dtype=np.float64)
  root_quat_hist = np.zeros((T, E, 4), dtype=np.float64)
  jpos_hist = np.zeros((T, E, len(robot.joint_names)), dtype=np.float64)
  anchor_pos_err = np.zeros((T, E), dtype=np.float64)
  anchor_rot_err = np.zeros((T, E), dtype=np.float64)
  survived = np.ones(E, dtype=bool)

  obs, _ = env.reset()
  _apply_scenario_override(env.unwrapped, "nominal_clean")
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
      sim_actor_obs=sim_actor_obs,
      noisy=False,
    )

  sim_history = _sensor_from_obs(obs).unsqueeze(1).repeat(1, H, 1)

  def record_step(k: int) -> None:
    root_pos_hist[k] = (
      (robot.data.root_link_pos_w - env.unwrapped.scene.env_origins).cpu().numpy()
    )
    root_quat_hist[k] = robot.data.root_link_quat_w.cpu().numpy()
    jpos_hist[k] = robot.data.joint_pos.cpu().numpy()
    anchor_pos_err[k] = motion_cmd.metrics["error_anchor_pos"].cpu().numpy()
    anchor_rot_err[k] = motion_cmd.metrics["error_anchor_rot"].cpu().numpy()

  record_step(0)
  with torch.no_grad():
    for step in range(total_steps):
      obs = env.get_observations()
      curr_states = obs["full_state"].to(device)
      aux_state = wm.representation.extract_aux_state(curr_states)
      motion_times = motion_cmd.time_steps.to(device).clone()
      goals = {
        ts.name: ts.extract_training_goal(motion, motion_times, aux_state)
        for ts in active_task_specs
      }
      actions = actor(build_actor_obs_td(goals, sim_history))
      next_obs, _, dones, extras = env.step(actions)
      truncated = extras.get("time_outs", torch.zeros(E, dtype=torch.bool, device=device))
      survived &= ~(dones.bool() & ~truncated).cpu().numpy()
      record_step(step + 1)

      next_sensor = _sensor_from_obs(next_obs)
      shifted = torch.cat([sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
      sim_history = torch.where(dones.bool().view(-1, 1, 1), next_sensor.unsqueeze(1), shifted)

  sim_joint_names = list(robot.joint_names)
  env.close()
  del env, wm, actor
  gc.collect()
  if torch.cuda.is_available():
    torch.cuda.empty_cache()

  surv_ids = np.where(survived)[0]
  best_env = int(surv_ids[0]) if len(surv_ids) > 0 else 0

  j_order = [
    mujoco.mj_id2name(rmodel, mujoco.mjtObj.mjOBJ_JOINT, jid)
    for jid in range(rmodel.njnt)
    if rmodel.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE
  ]
  sim_to_xml = [sim_joint_names.index(jn) for jn in j_order]

  with np.load(ext_npz) as d:
    ref_pos_raw = np.asarray(d["root_pos_w"], dtype=np.float64)[:T]
    ref_quat = np.asarray(d["root_quat_w"], dtype=np.float64)[:T]
    ref_jpos_raw = np.asarray(d["joint_pos"], dtype=np.float64)[:T]
    ref_jnames = [str(x) for x in d["joint_names"]]
  ref_to_xml = [ref_jnames.index(jn) for jn in j_order]

  real_pos = root_pos_hist[:, best_env]
  real_quat = root_quat_hist[:, best_env]
  real_jpos_xml = jpos_hist[:, best_env, sim_to_xml]
  ref_jpos_xml = ref_jpos_raw[:, ref_to_xml]

  xy_offset = real_pos[0, :2] - ref_pos_raw[0, :2]
  ref_pos = ref_pos_raw.copy()
  ref_pos[:, :2] += xy_offset
  print(
    f"[{tag.upper()} ALIGN] real[0]={real_pos[0].round(4)} ref[0]={ref_pos[0].round(4)} "
    f"surv={np.mean(survived)*100:.0f}%",
    flush=True,
  )

  wheel_gids = {leg: rmodel.geom(f"{leg}_foot_collision").id for leg in ("fr", "fl", "rr", "rl")}
  nose_gids = [rmodel.geom("base_collision3").id, rmodel.geom("base_collision4").id]

  times = np.arange(T, dtype=np.float64) * 0.02
  com_x = np.zeros(T)
  com_z = np.zeros(T)
  ref_com_x = np.zeros(T)
  ref_com_z = np.zeros(T)
  min_w_z = np.zeros(T)
  nose_z = np.zeros(T)
  off_plane_deg = np.zeros(T)

  for k in range(T):
    rdata_real.qpos[0:3] = real_pos[k]
    rdata_real.qpos[3:7] = real_quat[k]
    rdata_real.qpos[7:] = real_jpos_xml[k]
    mujoco.mj_forward(rmodel, rdata_real)
    com_r = rdata_real.subtree_com[1]
    com_x[k], com_z[k] = float(com_r[0]), float(com_r[2])
    min_w_z[k] = min(geom_bottom_z(rmodel, rdata_real, wheel_gids[lg]) for lg in wheel_gids)
    nose_z[k] = min(geom_bottom_z(rmodel, rdata_real, gid) for gid in nose_gids)
    by = rdata_real.xmat[1].reshape(3, 3)[:, 1]
    off_plane_deg[k] = math.degrees(math.acos(float(np.clip(by[1], -1.0, 1.0))))

    rdata_ghost.qpos[0:3] = ref_pos[k]
    rdata_ghost.qpos[3:7] = ref_quat[k]
    rdata_ghost.qpos[7:] = ref_jpos_xml[k]
    mujoco.mj_forward(rmodel, rdata_ghost)
    com_g = rdata_ghost.subtree_com[1]
    ref_com_x[k], ref_com_z[k] = float(com_g[0]), float(com_g[2])

  pitch_deg = unwrap_pitch_deg(real_quat)
  ref_pitch_deg = unwrap_pitch_deg(ref_quat)
  root_err_m = np.linalg.norm(real_pos - ref_pos, axis=1)

  air_frames = np.where(min_w_z > 0.015)[0]
  apex_i = int(np.argmax(com_z))
  inv_i = int(np.argmin(np.abs(pitch_deg + 180.0)))
  lo_i = int(air_frames[0]) if len(air_frames) > 0 else max(0, apex_i - 10)
  td_i = int(air_frames[-1]) if len(air_frames) > 0 else min(T - 1, apex_i + 10)
  crouch_i = max(0, lo_i - 12)
  nose_win_end = min(T, max(apex_i + 1, td_i + 10))
  pre_land_i = (
    int(np.argmin(nose_z[apex_i:nose_win_end]) + apex_i)
    if nose_win_end > apex_i
    else max(0, td_i - 3)
  )
  picks = [
    (0, "Start"),
    (crouch_i, "Crouch"),
    (lo_i, "Takeoff"),
    (inv_i, "Inverted"),
    (pre_land_i, "Pre-Land"),
    (min(T - 1, td_i + 4), "Landing"),
    (min(T - 1, td_i + 16), "Recover"),
    (T - 1, "Hold"),
  ]

  vopt_ghost = _make_ghost_vopt()
  foot_mat_id = rmodel.material("foot_dark").id
  font_lg, font_sm = get_fonts()

  # 1. Keyframe strip
  kw, kh = 520, 420
  hdr_h, cap_h = 44, 34
  canvas = Image.new("RGB", (4 * kw, hdr_h + 2 * (kh + cap_h)), (15, 20, 29))
  draw = ImageDraw.Draw(canvas)
  hdr_txt = (
    f"Thunder V5 {tag.upper()}: Solid = Actual Policy  |  "
    f"Cyan Ghost = Reference Motion  |  Mean Err {np.mean(root_err_m)*100:.1f} cm  |  "
    f"OffPlane {np.max(off_plane_deg):.1f} deg"
  )
  draw.text((20, 12), hdr_txt, font=font_lg, fill=(241, 245, 249))

  renderer = mujoco.Renderer(rmodel, height=kh, width=kw)
  cam_kf = make_camera(azimuth=-70.0, elevation=-14.0, distance=2.20, lookat=[0.0, 0.0, 0.48])
  for idx_cell, (k, label) in enumerate(picks):
    r_idx, c_idx = divmod(idx_cell, 4)
    rdata_real.qpos[0:3] = real_pos[k]
    rdata_real.qpos[3:7] = real_quat[k]
    rdata_real.qpos[7:] = real_jpos_xml[k]
    mujoco.mj_forward(rmodel, rdata_real)
    rdata_ghost.qpos[0:3] = ref_pos[k]
    rdata_ghost.qpos[3:7] = ref_quat[k]
    rdata_ghost.qpos[7:] = ref_jpos_xml[k]
    mujoco.mj_forward(rmodel, rdata_ghost)

    cam_kf.lookat[0] = 0.5 * (float(com_x[k]) + float(ref_com_x[k])) * 0.65
    cam_kf.lookat[2] = 0.48
    _update_scene_with_ghost(renderer, rmodel, rdata_real, rdata_ghost, vopt_ghost, cam_kf, foot_mat_id)
    tile = Image.fromarray(renderer.render(), mode="RGB")
    x0, y0 = c_idx * kw, hdr_h + r_idx * (kh + cap_h)
    canvas.paste(tile, (x0, y0))
    draw.rectangle([(x0, y0 + kh), (x0 + kw, y0 + kh + cap_h)], fill=(22, 29, 41))
    cap = (
      f"{label}  t={times[k]:.2f}s  z={com_z[k]:.2f}({ref_com_z[k]:.2f})  "
      f"p={pitch_deg[k]:+.0f}({ref_pitch_deg[k]:+.0f})"
    )
    draw.text((x0 + kw // 2, y0 + kh + cap_h // 2), cap, font=font_sm, fill=(226, 232, 240), anchor="mm")
  renderer.close()
  kf_path = out_dir / f"thunder_v5_backflip_{tag}_vs_ghost_keyframes.png"
  canvas.save(kf_path)

  # 2. Dual-view MP4 (Sagittal + 3/4 view, 1.0x + 0.4x)
  renderer = mujoco.Renderer(rmodel, height=PANEL_H, width=PANEL_W)
  cam_sag = make_camera(azimuth=-90.0, elevation=-6.0, distance=2.28, lookat=[0.0, 0.0, 0.46])
  cam_iso = make_camera(azimuth=-50.0, elevation=-18.0, distance=2.18, lookat=[0.0, 0.0, 0.46])
  base_frames: list[Image.Image] = []
  for k in range(T):
    rdata_real.qpos[0:3] = real_pos[k]
    rdata_real.qpos[3:7] = real_quat[k]
    rdata_real.qpos[7:] = real_jpos_xml[k]
    mujoco.mj_forward(rmodel, rdata_real)
    rdata_ghost.qpos[0:3] = ref_pos[k]
    rdata_ghost.qpos[3:7] = ref_quat[k]
    rdata_ghost.qpos[7:] = ref_jpos_xml[k]
    mujoco.mj_forward(rmodel, rdata_ghost)

    cx = 0.5 * (float(com_x[k]) + float(ref_com_x[k])) * 0.65
    cam_sag.lookat[0], cam_sag.lookat[2] = cx, 0.46
    _update_scene_with_ghost(renderer, rmodel, rdata_real, rdata_ghost, vopt_ghost, cam_sag, foot_mat_id)
    img_l = renderer.render()

    cam_iso.lookat[0], cam_iso.lookat[2] = cx, 0.46
    _update_scene_with_ghost(renderer, rmodel, rdata_real, rdata_ghost, vopt_ghost, cam_iso, foot_mat_id)
    img_r = renderer.render()
    base_frames.append(Image.fromarray(np.concatenate([img_l, img_r], axis=1), mode="RGB"))
  renderer.close()

  dur_s = float(times[-1])
  mp4_path = out_dir / f"thunder_v5_backflip_{tag}_vs_ghost.mp4"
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
    str(mp4_path),
  ]
  proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
  assert proc.stdin is not None

  def draw_hud(img: Image.Image, speed_tag: str, k: int) -> Image.Image:
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([(0, 0), (COMP_W, 40)], fill=(12, 16, 24, 200))
    prog_w = int(COMP_W * np.clip(times[k] / max(dur_s, 1e-6), 0.0, 1.0))
    d.rectangle([(0, 40), (prog_w, 43)], fill=(56, 189, 248, 255))
    d.line([(PANEL_W, 0), (PANEL_W, COMP_H)], fill=(255, 255, 255, 70), width=2)
    left_txt = f"{speed_tag} | t={times[k]:4.2f}s | [Solid] {tag.upper()}  vs  [Cyan] Reference"
    right_txt = (
      f"z={com_z[k]:.2f}({ref_com_z[k]:.2f})m  "
      f"p={pitch_deg[k]:+.0f}({ref_pitch_deg[k]:+.0f})deg  err={root_err_m[k]*100:4.1f}cm"
    )
    d.text((16, 10), left_txt, font=font_lg, fill=(241, 245, 249, 255))
    d.text((COMP_W - 16, 10), right_txt, font=font_lg, fill=(103, 232, 249, 255), anchor="ra")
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

  idx_thigh = j_order.index("fr_thigh_joint")
  idx_calf = j_order.index("fr_calf_joint")
  return {
    "tag": tag,
    "times": times,
    "com_z": com_z,
    "com_x": com_x,
    "ref_com_z": ref_com_z,
    "ref_com_x": ref_com_x,
    "pitch_deg": pitch_deg,
    "ref_pitch_deg": ref_pitch_deg,
    "root_err_m": root_err_m,
    "fr_thigh": real_jpos_xml[:, idx_thigh],
    "ref_fr_thigh": ref_jpos_xml[:, idx_thigh],
    "fr_calf": real_jpos_xml[:, idx_calf],
    "ref_fr_calf": ref_jpos_xml[:, idx_calf],
    "summary": {
      "survival_rate": float(np.mean(survived)),
      "apex_real_m": float(np.max(com_z)),
      "apex_ref_m": float(np.max(ref_com_z)),
      "mean_root_err_m": float(np.mean(root_err_m)),
      "max_root_err_m": float(np.max(root_err_m)),
      "mean_anchor_pos_err_m": float(np.mean(anchor_pos_err[:, best_env])),
      "mean_anchor_rot_err_deg": float(math.degrees(np.mean(anchor_rot_err[:, best_env]))),
      "max_off_plane_deg": float(np.max(off_plane_deg)),
      "final_pitch_deg": float(pitch_deg[-1]),
      "ref_final_pitch_deg": float(ref_pitch_deg[-1]),
    },
  }


def _render_traj_plot(runs: list[dict], out_dir: Path) -> None:
  plt.rcParams.update(
    {"font.size": 9, "axes.edgecolor": "#475569", "axes.grid": True, "grid.alpha": 0.25}
  )
  fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.4), sharex=True)
  ref = runs[0]
  t = ref["times"]
  style_map = {
    "v6": ("V6 (Diagonal)", "#2563eb"),
    "v7": ("V7 (Power-Opt)", "#dc2626"),
    "v8": ("V8 (Fusion)", "#059669"),
  }

  # (0, 0) CoM z(t)
  ax = axes[0, 0]
  ax.plot(t, ref["ref_com_z"], color="#0891b2", ls="--", lw=2.2, label=f"Reference (Apex {ref['summary']['apex_ref_m']:.3f} m)")
  for r in runs:
    lbl, col = style_map[r["tag"]]
    ax.plot(r["times"], r["com_z"], color=col, lw=1.9, label=f"{lbl} (Apex {r['summary']['apex_real_m']:.3f} m)")
  ax.set_ylabel("CoM Height z (m)")
  ax.set_title("CoM Height: Reference vs Actual Policies")
  ax.legend(loc="upper right", fontsize=8)

  # (0, 1) Pitch(t)
  ax = axes[0, 1]
  ax.plot(t, ref["ref_pitch_deg"], color="#0891b2", ls="--", lw=2.2, label="Reference Pitch")
  for r in runs:
    lbl, col = style_map[r["tag"]]
    ax.plot(r["times"], r["pitch_deg"], color=col, lw=1.9, label=f"{lbl} (OffPlane {r['summary']['max_off_plane_deg']:.1f} deg)")
  ax.set_ylabel("Pitch (deg)")
  ax.set_title("Flip Pitch Trajectory")
  ax.legend(loc="upper right", fontsize=8)

  # (1, 0) CoM x(t) + 3D Root Error
  ax_x = axes[1, 0]
  ax_e = ax_x.twinx()
  lns = [ax_x.plot(t, ref["ref_com_x"], color="#0891b2", ls="--", lw=2.1, label="Reference CoM x (m)")[0]]
  for r in runs:
    lbl, col = style_map[r["tag"]]
    lns.append(ax_x.plot(r["times"], r["com_x"], color=col, lw=1.8, label=f"{lbl} CoM x (m)")[0])
    lns.append(
      ax_e.plot(
        r["times"],
        r["root_err_m"] * 100.0,
        color=col,
        ls=":",
        lw=1.7,
        label=f"{lbl} Root Err (mean {r['summary']['mean_root_err_m']*100:.1f} cm)",
      )[0]
    )
  ax_x.set_xlabel("Time (s)")
  ax_x.set_ylabel("CoM x (m)")
  ax_e.set_ylabel("3D Root Error (cm)")
  ax_x.set_title("Horizontal Displacement & 3D Tracking Error")
  ax_x.legend(lns, [ln.get_label() for ln in lns], loc="lower left", fontsize=7.0)

  # (1, 1) FR Thigh & FR Calf joint tracking
  ax_j = axes[1, 1]
  ax_j.plot(t, ref["ref_fr_thigh"], color="#0891b2", ls="--", lw=2.0, label="Ref FR Thigh")
  ax_j.plot(t, ref["ref_fr_calf"], color="#0284c7", ls="-.", lw=1.7, alpha=0.85, label="Ref FR Calf")
  for r in runs:
    lbl, col = style_map[r["tag"]]
    ax_j.plot(r["times"], r["fr_thigh"], color=col, ls="-", lw=1.7, label=f"{lbl} FR Thigh")
    ax_j.plot(r["times"], r["fr_calf"], color=col, ls=":", lw=1.7, alpha=0.85, label=f"{lbl} FR Calf")
  ax_j.set_xlabel("Time (s)")
  ax_j.set_ylabel("Joint Angle (rad)")
  ax_j.set_title("Leg Joint Tracking (FR Thigh & Calf)")
  ax_j.legend(loc="lower right", fontsize=7.2, ncol=2)

  fig.suptitle(
    "Thunder V5 Backflip: Learned Reference Motion vs Sim2Real Policies (V6 & V7)",
    fontsize=11,
    fontweight="bold",
  )
  fig.tight_layout(rect=[0, 0, 1, 0.95])
  fig.savefig(out_dir / "thunder_v5_backflip_ref_vs_real_traj.png", dpi=150)
  plt.close(fig)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--out-dir", required=True)
  ap.add_argument("--motion-file", default=str(MOTION_FILE))
  ap.add_argument("--candidate", action="append", default=[], help="Optional tag=ckpt_dir overrides")
  ap.add_argument("--skip-traj-plot", action="store_true")
  ap.add_argument("--device", default=None)
  args = ap.parse_args()

  configure_torch_backends()
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  if args.candidate:
    candidates = []
    for item in args.candidate:
      tag, ckpt_str = item.split("=", 1)
      candidates.append((tag.strip(), Path(ckpt_str.strip())))
  else:
    candidates = CANDIDATES

  ext_npz = out_dir / "_eval_motion_extended.npz"
  base_len = build_extended_motion(Path(args.motion_file), ext_npz, hold_frames=40)
  total_steps = base_len + 40 - 2

  rmodel, rdata_real = build_render_model(THUNDER_V5_XML)
  rdata_ghost = mujoco.MjData(rmodel)

  runs = []
  summaries = {}
  for tag, ckpt in candidates:
    res = _rollout_candidate(
      tag=tag,
      ckpt_dir=ckpt,
      ext_npz=ext_npz,
      total_steps=total_steps,
      out_dir=out_dir,
      rmodel=rmodel,
      rdata_real=rdata_real,
      rdata_ghost=rdata_ghost,
      device=device,
    )
    runs.append(res)
    summaries[tag] = res["summary"]

  if not args.skip_traj_plot:
    _render_traj_plot(runs, out_dir)
  (out_dir / "ghost_tracking_summary.json").write_text(
    json.dumps(summaries, indent=2), encoding="utf-8"
  )
  print("[GHOST COMPARE SUMMARY]", json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
  main()
