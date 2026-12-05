"""Phase 0 offline MappingNet training for Thunder V5 (camera1_Link depth + lidar1_Link Mid-360).

Requires only PyTorch and NumPy (no Isaac Sim). Synthesizes realistic Thunder parkour & rough
terrain patches (stairs, high platforms, box-up-down, gaps, stepping stones, slopes, curbs),
simulates camera1 + lidar1 visibility cones, occlusion shadows, sensor noise, and modality
dropout (70% fused / 15% LiDAR-only / 15% depth-only), trains ``MappingNet`` with AME-2
beta-NLL (beta=0.5) + Total Variation edge reweighting, and exports ``mapping_net.pt``.

Usage:
    python scripts/rsl_rl/train_mapping.py --steps 30000 --batch_size 64 --device cuda:0
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.optim as optim

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _p in (_PROJECT_ROOT / "source", _PROJECT_ROOT / "source" / "rsl_rl"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rsl_rl.ame2.exporter import export_mapping_net_jit
from rsl_rl.ame2.modules.mapping_net import HOLE_SENTINEL, MappingNet
from thunder_lab3.tasks.vision.config import (
    CAMERA1_HFOV_DEG,
    CAMERA1_MAX_M,
    CAMERA1_MIN_M,
    CAMERA1_POS_B,
    FUSION_BOTH_PROB,
    FUSION_LIDAR_ONLY_PROB,
    LIDAR1_MAX_RANGE_M,
    LIDAR1_MIN_RANGE_M,
    LIDAR1_POS_B,
    LOCAL_MAP_L,
    LOCAL_MAP_RES_M,
    LOCAL_MAP_W,
    LOCAL_MAP_X_RANGE,
    LOCAL_MAP_Y_RANGE,
    make_local_sensor_grid_xy,
    sample_modality_dropout,
)


def synthesize_terrain_batch(
    batch_size: int,
    xs: torch.Tensor,
    ys: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Synthesize diverse base-relative GT elevation grids ``(B, 1, Ls, Ws)`` for Phase 0."""
    ls, ws = xs.shape
    gt = torch.full((batch_size, ls, ws), -0.45, device=device, dtype=torch.float32)
    # Randomize base height around 0.45 m (-0.55 .. -0.35 m floor z_rel)
    base_floor = -0.45 + (2.0 * torch.rand(batch_size, 1, 1, device=device) - 1.0) * 0.10
    gt = base_floor.expand(batch_size, ls, ws).clone()

    kind = torch.randint(0, 6, (batch_size,), device=device)
    x_grid = xs.unsqueeze(0)
    y_grid = ys.unsqueeze(0)

    # 0: Slopes (up to 35 deg in random azimuth)
    m = kind == 0
    if bool(m.any()):
        k = int(m.sum().item())
        ang = torch.rand(k, 1, 1, device=device) * (2.0 * math.pi)
        slope = torch.empty(k, 1, 1, device=device).uniform_(0.05, math.tan(math.radians(35.0)))
        gt[m] += slope * (torch.cos(ang) * x_grid + torch.sin(ang) * y_grid)

    # 1: Stairs up / down (5..24 cm steps, 26..34 cm treads)
    m = kind == 1
    if bool(m.any()):
        k = int(m.sum().item())
        sign = torch.where(torch.rand(k, 1, 1, device=device) < 0.5, 1.0, -1.0)
        step_w = torch.empty(k, 1, 1, device=device).uniform_(0.26, 0.34)
        step_h = torch.empty(k, 1, 1, device=device).uniform_(0.05, 0.24)
        phase = torch.empty(k, 1, 1, device=device).uniform_(0.0, 0.4)
        yaw = torch.empty(k, 1, 1, device=device).uniform_(-0.45, 0.45)
        u = torch.cos(yaw) * x_grid + torch.sin(yaw) * y_grid + phase
        steps = torch.floor(u / step_w).clamp(-4.0, 6.0)
        gt[m] += sign * steps * step_h

    # 2: High platform / box-up-down (0.12..0.90 m walls)
    m = kind == 2
    if bool(m.any()):
        k = int(m.sum().item())
        h = torch.empty(k, 1, 1, device=device).uniform_(0.12, 0.90)
        x_start = torch.empty(k, 1, 1, device=device).uniform_(0.15, 1.40)
        x_end = x_start + torch.empty(k, 1, 1, device=device).uniform_(1.20, 3.00)
        raised = (x_grid >= x_start) & (x_grid <= x_end)
        gt[m] += torch.where(raised, h, torch.zeros_like(h))

    # 3: Gap chasm (0.20..1.00 m wide, -1.30 m drop)
    m = kind == 3
    if bool(m.any()):
        k = int(m.sum().item())
        x_start = torch.empty(k, 1, 1, device=device).uniform_(0.20, 1.20)
        gw = torch.empty(k, 1, 1, device=device).uniform_(0.20, 1.00)
        in_gap = (x_grid >= x_start) & (x_grid <= (x_start + gw))
        gt[m] += torch.where(in_gap, torch.full_like(x_grid, -1.30), torch.zeros_like(x_grid))

    # 4: Stepping stones (0.42..0.75 m pillars, 0.10..0.32 m gap)
    m = kind == 4
    if bool(m.any()):
        k = int(m.sum().item())
        sw = torch.empty(k, 1, 1, device=device).uniform_(0.42, 0.75)
        sg = torch.empty(k, 1, 1, device=device).uniform_(0.10, 0.32)
        pitch = sw + sg
        ox = torch.empty(k, 1, 1, device=device).uniform_(0.0, 0.8)
        oy = torch.empty(k, 1, 1, device=device).uniform_(0.0, 0.8)
        on_x = ((x_grid + ox).remainder(pitch)) < sw
        on_y = ((y_grid + oy).remainder(pitch)) < sw
        on_stone = on_x & on_y
        gt[m] += torch.where(on_stone, torch.zeros_like(x_grid), torch.full_like(x_grid, -1.10))

    # 5: Discrete boxes / rough curbs (+/- 0.04..0.24 m)
    m = kind == 5
    if bool(m.any()):
        k = int(m.sum().item())
        coarse = (torch.rand(k, 1, 8, 6, device=device) * 2.0 - 1.0) * 0.22
        blocks = torch.nn.functional.interpolate(coarse, size=(ls, ws), mode="nearest").squeeze(1)
        gt[m] += blocks

    return gt.clamp(-2.0, 2.0).unsqueeze(1)


def simulate_fused_depth_lidar_observation(
    gt_elev: torch.Tensor,
    xs: torch.Tensor,
    ys: torch.Tensor,
) -> torch.Tensor:
    """Simulate camera1_Link + lidar1_Link frustums, shadows, noise & modality dropout -> ``(B, 2, Ls, Ws)``."""
    b, _, ls, ws = gt_elev.shape
    device = gt_elev.device
    gt = gt_elev[:, 0]

    # Camera1 horizontal frustum ahead of front nose (+X >= 0.41 m, |atan2(y, dx)| <= HFOV/2)
    dx_cam = (xs - CAMERA1_POS_B[0]).unsqueeze(0)
    dy_cam = (ys - CAMERA1_POS_B[1]).unsqueeze(0)
    dist_cam = torch.sqrt(dx_cam.square() + dy_cam.square() + (gt - CAMERA1_POS_B[2]).square())
    half_hfov = math.radians(0.5 * CAMERA1_HFOV_DEG)
    cam_in_fov = (
        (dx_cam > 0.15)
        & (torch.atan2(dy_cam.abs(), dx_cam.clamp_min(1e-4)) <= half_hfov)
        & (dist_cam >= CAMERA1_MIN_M)
        & (dist_cam <= CAMERA1_MAX_M)
    )
    cam_vis = cam_in_fov & (torch.rand_like(gt) > 0.04)

    # Lidar1 tilted front-chin 360-deg sparse rosette hits (sparser per scan, wider angle incl. sides/under-front)
    dx_lid = (xs - LIDAR1_POS_B[0]).unsqueeze(0)
    dy_lid = (ys - LIDAR1_POS_B[1]).unsqueeze(0)
    dist_lid = torch.sqrt(dx_lid.square() + dy_lid.square() + (gt - LIDAR1_POS_B[2]).square())
    # Sparse hit density decays slightly with distance; self-body chassis block occluded behind front nose
    not_self = ~((xs.unsqueeze(0) > -0.45) & (xs.unsqueeze(0) < 0.35) & (ys.unsqueeze(0).abs() < 0.36))
    hit_prob = (0.55 / (1.0 + 0.35 * dist_lid)).clamp(0.10, 0.55)
    lid_vis = (dist_lid >= LIDAR1_MIN_RANGE_M) & (dist_lid <= LIDAR1_MAX_RANGE_M) & not_self & (torch.rand_like(gt) < hit_prob)

    # Modality dropout DR (70% fused / 15% LiDAR-only / 15% Depth-only)
    use_depth, use_lidar = sample_modality_dropout(
        b, device, both_prob=FUSION_BOTH_PROB, lidar_only_prob=FUSION_LIDAR_ONLY_PROB
    )
    obs_mask = (cam_vis & use_depth.view(b, 1, 1)) | (lid_vis & use_lidar.view(b, 1, 1))

    # Realistic elevation shadow occlusion behind steep risers/walls
    dz_fwd = torch.zeros_like(gt)
    dz_fwd[:, 1:, :] = gt[:, 1:, :] - gt[:, :-1, :]
    shadow = dz_fwd < -0.18
    obs_mask = obs_mask & (~shadow | (torch.rand_like(gt) < 0.15))

    # Add distance-dependent depth/lidar height noise
    noise_std = 0.012 + 0.008 * dist_cam.clamp(0.0, 4.0)
    noisy_z = (gt + torch.randn_like(gt) * noise_std).clamp(-2.5, 2.0)
    z_raw = torch.where(obs_mask, noisy_z, torch.full_like(noisy_z, HOLE_SENTINEL))
    return torch.stack([z_raw, obs_mask.to(dtype=gt.dtype)], dim=1)


def train_mapping(
    *,
    steps: int = 30000,
    batch_size: int = 64,
    lr: float = 1.0e-3,
    device: str = "cpu",
    output_dir: str | Path = "logs/mapping_net",
    seed: int = 42,
) -> tuple[MappingNet, str, list[float]]:
    torch.manual_seed(int(seed))
    dev = torch.device(device)
    xs, ys = make_local_sensor_grid_xy(LOCAL_MAP_X_RANGE, LOCAL_MAP_Y_RANGE, LOCAL_MAP_RES_M, device=dev)
    model = MappingNet(in_channels=2, base_channels=24).to(dev)
    optimizer = optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(steps)), eta_min=1e-5)

    losses: list[float] = []
    model.train()
    for step in range(1, int(steps) + 1):
        gt = synthesize_terrain_batch(int(batch_size), xs, ys, dev)
        obs = simulate_fused_depth_lidar_observation(gt, xs, ys)
        pred_elev, log_var = model(obs)
        tv_w = MappingNet.total_variation_weight(gt)
        loss = MappingNet.beta_nll_loss(pred_elev, log_var, gt, beta=0.5, tv_weights=tv_w)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.item()))
        if step == 1 or step % 500 == 0 or step == int(steps):
            mae = float((pred_elev.detach() - gt).abs().mean().item())
            print(f"[MappingNet] step={step}/{steps} beta_nll={loss.item():.4f} mae={mae:.4f}m", flush=True)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "steps": int(steps)}, out_dir / "mapping_net_ckpt.pt")
    jit_path = export_mapping_net_jit(model, height=LOCAL_MAP_L, width=LOCAL_MAP_W, path=out_dir, filename="mapping_net.pt")
    print(f"[MappingNet] Exported TorchScript model to {jit_path}", flush=True)
    return model, jit_path, losses


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", type=str, default="logs/mapping_net")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_mapping(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
