"""Privileged-teacher DAgger distillation for IMU attitude-lag & delay immunity."""
from __future__ import annotations

import argparse
import copy
import os
import time
from dataclasses import replace
from pathlib import Path

import mjlab.tasks  # noqa: F401
import numpy as np
import onnx
import torch
import torch.nn.functional as F
from mjlab.tasks.registry import load_env_cfg
from tensordict import TensorDict

import supermimic.tasks  # noqa: F401
from supermimic.envs.world_model_env import (
    _back_integrate_quat,
    _proj_gravity_from_quat,
    _quat_lpf_step,
)
from supermimic.runners.exporter import _SingleEncoderOnnx, _export_motion
from supermimic.runners.supermimic_runner import (
    SuperMimicRunnerCfg,
    build_actor,
    build_world_model,
)
from supermimic.scripts.train_utils import create_env, setup_device


def sample_lag_params(n: int, dt: float, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample per-env regime: 20% nominal, 55% LPF U(15..105ms), 25% pure delay 20..80ms."""
    u = torch.rand((n,), device=device)
    is_nom = u < 0.20
    is_lpf = (u >= 0.20) & (u < 0.75)

    tau_lpf = 0.015 + 0.090 * torch.rand((n,), device=device)
    tau_s = torch.where(is_lpf, tau_lpf, torch.zeros((n,), device=device)).unsqueeze(-1)
    alpha = torch.where(
        is_lpf.unsqueeze(-1),
        dt / (tau_s + dt),
        torch.ones((n, 1), device=device),
    )
    raw_delay = torch.randint(1, 5, (n,), device=device)
    is_del = ~(is_nom | is_lpf)
    delay_steps = torch.where(is_del, raw_delay, torch.zeros((n,), device=device, dtype=torch.long))
    return is_nom, tau_s, alpha, delay_steps


def seed_imu_ring(
    true_quat: torch.Tensor, ang_vel_w: torch.Tensor, tau_s: torch.Tensor, dt: float
) -> torch.Tensor:
    """Fill (N, 5, 4) FIFO quaternion ring where slot 4 is current lagged quat and slot 4-k is k steps back."""
    slots = []
    for k in range(4, -1, -1):
        slots.append(_back_integrate_quat(true_quat, ang_vel_w, tau_s + float(k) * dt))
    return torch.stack(slots, dim=1)


def verify_exported_onnx_mask(
    onnx_path: Path, student: torch.nn.Module, term_widths: list[int]
) -> float:
    """Verify exported model graph dimensions and strict invariance to trailing 60 ori dims."""
    model = onnx.load(str(onnx_path))
    obs_dim = int(model.graph.input[0].type.tensor_type.shape.dim[1].dim_value)
    assert obs_dim == 5 * 54 + 380, f"Unexpected ONNX obs_dim={obs_dim}"
    rng = np.random.default_rng(0)
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        max_diff = 0.0
        for _ in range(4):
            obs1 = rng.standard_normal((1, obs_dim), dtype=np.float32)
            obs2 = obs1.copy()
            obs2[:, -60:] += 10.0
            ts = np.array([[50.0]], dtype=np.float32)
            a1 = sess.run(["actions"], {"obs": obs1, "time_step": ts})[0]
            a2 = sess.run(["actions"], {"obs": obs2, "time_step": ts})[0]
            max_diff = max(max_diff, float(np.max(np.abs(a1 - a2))))
    except ImportError:
        single = copy.deepcopy(_SingleEncoderOnnx(student, "motion", term_widths)).cpu().eval()
        obs1_t = torch.from_numpy(rng.standard_normal((4, obs_dim), dtype=np.float32))
        obs2_t = obs1_t.clone()
        obs2_t[:, -60:] += 10.0
        with torch.no_grad():
            max_diff = float((single(obs1_t) - single(obs2_t)).abs().max().item())
    assert max_diff == 0.0, f"Exported ONNX ori invariance failed: max_diff={max_diff}"
    return max_diff


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--motion-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=2200)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = setup_device(None)

    task_id = "SuperMimic-GenCoord-ThunderV5-Sim2Real"
    env_cfg = load_env_cfg(task_id, play=False)
    env_cfg.commands["motion"].motion_file = os.path.expanduser(args.motion_file)
    env_cfg.commands["motion"].sampling_mode = "uniform"
    env = create_env(env_cfg, args.num_envs, device)

    base_cfg = SuperMimicRunnerCfg(
        actor_obs="proprio",
        history_length=5,
        dynamics_hidden_dims=(1024, 1024, 1024),
        actor_hidden_dims=(1024, 512, 256),
        freeze_normalizers=True,
        latent_bc_weight=0.0,
        slot_mix={"motion": 1.0, "velocity": 0.0},
    )
    wm = build_world_model(base_cfg, env, device)
    rep = wm.representation
    dt = float(rep.dt)
    num_joints = int(rep.num_joints)
    num_actions = int(wm.num_actions)

    actor_pt = Path(args.teacher_ckpt) / "actor.pt"
    sd = torch.load(actor_pt, map_location=device)

    teacher = build_actor(replace(base_cfg, mask_motion_goal_ori=False), wm, device)
    teacher.load_state_dict(sd, strict=True)
    teacher.eval()
    teacher.requires_grad_(False)

    student = build_actor(replace(base_cfg, mask_motion_goal_ori=True), wm, device)
    student.load_state_dict(sd, strict=True)
    student.obs_normalizer.eval()
    student.goal_normalizers.eval()
    for p in student.obs_normalizer.parameters():
        p.requires_grad_(False)
    for p in student.goal_normalizers.parameters():
        p.requires_grad_(False)
    for k, enc in student.encoders.items():
        if k != "motion":
            enc.eval()
            for p in enc.parameters():
                p.requires_grad_(False)

    obs_norm_refs = [b.detach().clone() for b in student.obs_normalizer.buffers()]
    goal_norm_refs = [b.detach().clone() for b in student.goal_normalizers["motion"].buffers()]

    # Preflight invariance check on student before training
    student.eval()
    with torch.no_grad():
        h_test = torch.randn(4, 5, 54, device=device)
        g1 = torch.randn(4, 380, device=device)
        g2 = g1.clone()
        g2[:, -60:] += 10.0
        d_pre = float(
            (
                student(TensorDict({"history": h_test, "goal_motion": g1}, batch_size=[4], device=device))
                - student(TensorDict({"history": h_test, "goal_motion": g2}, batch_size=[4], device=device))
            )
            .abs()
            .max()
            .item()
        )
    assert d_pre == 0.0, f"Preflight student ori mask diff={d_pre}"
    print(f"[PREFLIGHT] teacher={actor_pt} student_mask_diff={d_pre:.1e}")

    train_params = list(student.encoders["motion"].parameters()) + list(student.decoder.parameters())
    optimizer = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=1e-4)
    total_opt_steps = ((args.total_steps - 64) // 2) * 8 + 16
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=1e-5)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    term_widths = rep.proprio_term_widths(num_actions)

    # Circular GPU replay buffer
    N = args.num_envs
    buf_cap = 256
    buf_hist = torch.empty((buf_cap, N, 5, 54), dtype=torch.float16, device=device)
    buf_goal = torch.empty((buf_cap, N, 380), dtype=torch.float16, device=device)
    buf_act = torch.empty((buf_cap, N, num_actions), dtype=torch.float32, device=device)
    buf_pos = 0
    buf_len = 0

    env.reset()
    obs0 = env.get_observations()
    curr_full = obs0["full_state"].to(device)
    curr_actor = obs0["actor"].to(device)
    motion_cmd = env.unwrapped.command_manager.get_term("motion")
    motion = motion_cmd.motion

    is_nom, tau_s, imu_alpha, delay_steps = sample_lag_params(N, dt, device)
    w0 = curr_full[:, 10 + num_joints : 13 + num_joints]
    imu_q_ring = seed_imu_ring(curr_full[:, 3:7], w0, tau_s, dt)
    env_ids = torch.arange(N, device=device)

    teacher_hist = curr_actor.unsqueeze(1).repeat(1, 5, 1)
    lagged0 = curr_actor.clone()
    imu_obs_q = imu_q_ring[env_ids, 4 - delay_steps]
    lagged0[:, :3] = _proj_gravity_from_quat(imu_obs_q)
    student_hist = rep.add_proprio_noise(lagged0).unsqueeze(1).repeat(1, 5, 1)

    act_delay_mask = torch.rand((N,), device=device) < 0.10
    prev_exec_action = torch.zeros((N, num_actions), device=device)
    just_reset = torch.ones((N,), dtype=torch.bool, device=device)

    cur_ep_len = torch.zeros((N,), dtype=torch.float32, device=device)
    win_done_lens: list[float] = []
    win_done_count = 0
    win_ori_terms = 0
    win_loss = 0.0
    win_opt_steps = 0
    win_sq_all = 0.0
    win_cnt_all = 0
    win_sq_nom = 0.0
    win_cnt_nom = 0
    win_sq_lag = 0.0
    win_cnt_lag = 0
    t_start = time.time()

    def save_snapshot(fname: str) -> None:
        student.eval()
        student.obs_normalizer.eval()
        student.goal_normalizers.eval()
        with torch.no_grad():
            _export_motion(
                actor=student,
                env=env.unwrapped,
                path=str(out_dir),
                run_name=args.run_name,
                filename=fname,
                term_widths=term_widths,
            )
        dst_p = Path(out_dir) / fname
        chk = verify_exported_onnx_mask(dst_p, student, term_widths)
        print(f"[SNAP] Saved {dst_p} (ori_diff={chk:.1e})")

    for step in range(1, args.total_steps + 1):
        if step <= 200:
            beta = 1.0
        elif step < 600:
            beta = 1.0 - (step - 200) / 400.0
        else:
            beta = 0.0

        with torch.no_grad():
            motion_times = motion_cmd.time_steps.to(device).clone()
            aux_true = rep.extract_aux_state(curr_full)
            _, goal_true = rep.compute_wm_goal(motion, motion_times, aux_true)

            imu_obs_q = imu_q_ring[env_ids, 4 - delay_steps]
            aux_imu = torch.cat([aux_true[:, :3], imu_obs_q], dim=-1)
            _, goal_imu = rep.compute_wm_goal(motion, motion_times, aux_imu)

            t_td = TensorDict({"history": teacher_hist, "goal_motion": goal_true}, batch_size=[N], device=device)
            t_act = teacher(t_td)

            student.eval()
            s_td = TensorDict({"history": student_hist, "goal_motion": goal_imu}, batch_size=[N], device=device)
            s_act = student(s_td)

            diff_act = s_act - t_act
            sq_per_env = (diff_act * diff_act).mean(dim=-1)
            win_sq_all += float(sq_per_env.sum().item())
            win_cnt_all += N
            nom_n = int(is_nom.sum().item())
            if nom_n > 0:
                win_sq_nom += float(sq_per_env[is_nom].sum().item())
                win_cnt_nom += nom_n
            lag_n = N - nom_n
            if lag_n > 0:
                win_sq_lag += float(sq_per_env[~is_nom].sum().item())
                win_cnt_lag += lag_n

            buf_hist[buf_pos] = student_hist.half()
            buf_goal[buf_pos] = goal_imu.half()
            buf_act[buf_pos] = t_act
            buf_pos = (buf_pos + 1) % buf_cap
            buf_len = min(buf_cap, buf_len + 1)

            exec_act = beta * t_act + (1.0 - beta) * s_act
            if step >= 600:
                delay_active = act_delay_mask & (~just_reset)
                cmd_act = torch.where(delay_active.unsqueeze(-1), prev_exec_action, exec_act)
            else:
                cmd_act = exec_act
            prev_exec_action = exec_act.clone()

            next_obs, _, dones, _ = env.step(cmd_act)
            done_mask = dones.bool()
            cur_ep_len += 1.0
            n_d = int(done_mask.sum().item())
            if n_d > 0:
                win_done_lens.extend(cur_ep_len[done_mask].tolist())
                win_done_count += n_d
                ori_term = env.unwrapped.termination_manager.get_term("anchor_ori").to(device, torch.bool)
                win_ori_terms += int((ori_term & done_mask).sum().item())
                cur_ep_len[done_mask] = 0.0

            next_full = next_obs["full_state"].to(device)
            next_actor = next_obs["actor"].to(device)
            next_true_quat = next_full[:, 3:7]
            filt_q = _quat_lpf_step(imu_q_ring[:, 4], next_true_quat, imu_alpha)
            next_ring = torch.cat([imu_q_ring[:, 1:], filt_q.unsqueeze(1)], dim=1)

            if n_d > 0:
                is_nom_new, tau_new, alpha_new, delay_new = sample_lag_params(N, dt, device)
                w_next = next_full[:, 10 + num_joints : 13 + num_joints]
                reset_ring = seed_imu_ring(next_true_quat, w_next, tau_new, dt)
                imu_q_ring = torch.where(done_mask.view(-1, 1, 1), reset_ring, next_ring)
                is_nom = torch.where(done_mask, is_nom_new, is_nom)
                imu_alpha = torch.where(done_mask.unsqueeze(-1), alpha_new, imu_alpha)
                delay_steps = torch.where(done_mask, delay_new, delay_steps)
                act_delay_mask = torch.where(done_mask, torch.rand((N,), device=device) < 0.10, act_delay_mask)
            else:
                imu_q_ring = next_ring

            just_reset = done_mask
            next_obs_q = imu_q_ring[env_ids, 4 - delay_steps]
            next_lagged = next_actor.clone()
            next_lagged[:, :3] = _proj_gravity_from_quat(next_obs_q)
            s_next = rep.add_proprio_noise(next_lagged)

            t_shift = torch.cat([teacher_hist[:, 1:], next_actor.unsqueeze(1)], dim=1)
            s_shift = torch.cat([student_hist[:, 1:], s_next.unsqueeze(1)], dim=1)
            teacher_hist = torch.where(done_mask.view(-1, 1, 1), next_actor.unsqueeze(1), t_shift)
            student_hist = torch.where(done_mask.view(-1, 1, 1), s_next.unsqueeze(1), s_shift)

            curr_full = next_full
            curr_actor = next_actor

        if step >= 64 and step % 2 == 0:
            student.encoders["motion"].train()
            student.decoder.train()
            student.obs_normalizer.eval()
            student.goal_normalizers.eval()
            for _ in range(8):
                b_t = torch.randint(0, buf_len, (4096,), device=device)
                b_e = torch.randint(0, N, (4096,), device=device)
                bh = buf_hist[b_t, b_e].float()
                bg = buf_goal[b_t, b_e].float()
                bt = buf_act[b_t, b_e]
                pred = student(TensorDict({"history": bh, "goal_motion": bg}, batch_size=[4096], device=device))
                loss = F.smooth_l1_loss(pred, bt, beta=0.5) + 0.5 * F.mse_loss(pred, bt)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                optimizer.step()
                scheduler.step()
                win_loss += float(loss.item())
                win_opt_steps += 1

        if step % 200 == 0:
            rmse_all = float(np.sqrt(win_sq_all / max(1, win_cnt_all)))
            rmse_nom = float(np.sqrt(win_sq_nom / max(1, win_cnt_nom)))
            rmse_lag = float(np.sqrt(win_sq_lag / max(1, win_cnt_lag)))
            mean_ep = float(np.mean(win_done_lens)) if win_done_lens else float(cur_ep_len.mean().item())
            ori_rate = float(win_ori_terms) / max(1, win_done_count)
            avg_loss = win_loss / max(1, win_opt_steps)
            lr_now = float(optimizer.param_groups[0]["lr"])
            elapsed = time.time() - t_start
            print(
                f"[STEP {step:4d}/{args.total_steps}] beta={beta:.2f} loss={avg_loss:.4f} "
                f"rmse_all={rmse_all:.4f} rmse_nom={rmse_nom:.4f} rmse_lag={rmse_lag:.4f} "
                f"mean_ep_len={mean_ep:.2f} anchor_ori_rate={ori_rate:.4f} dones={win_done_count} "
                f"lr={lr_now:.2e} elapsed={elapsed:.1f}s"
            )
            win_done_lens.clear()
            win_done_count = 0
            win_ori_terms = 0
            win_loss = 0.0
            win_opt_steps = 0
            win_sq_all = 0.0
            win_cnt_all = 0
            win_sq_nom = 0.0
            win_cnt_nom = 0
            win_sq_lag = 0.0
            win_cnt_lag = 0

        if step == 1600:
            save_snapshot("step1600_policy_motion.onnx")
        elif step == 2000:
            save_snapshot("step2000_policy_motion.onnx")

    obs_norm_delta = max(
        (float((b - r).abs().max().item()) for b, r in zip(student.obs_normalizer.buffers(), obs_norm_refs, strict=True)),
        default=0.0,
    )
    goal_norm_delta = max(
        (float((b - r).abs().max().item()) for b, r in zip(student.goal_normalizers["motion"].buffers(), goal_norm_refs, strict=True)),
        default=0.0,
    )
    assert obs_norm_delta == 0.0 and goal_norm_delta == 0.0, (obs_norm_delta, goal_norm_delta)
    torch.save(student.state_dict(), str(out_dir / "actor.pt"))
    save_snapshot("policy_motion.onnx")
    print(f"DAGGER_DONE_OK out_dir={out_dir} norm_delta=({obs_norm_delta:.1e},{goal_norm_delta:.1e})")
    if hasattr(env, "close"):
        env.close()


if __name__ == "__main__":
    main()
