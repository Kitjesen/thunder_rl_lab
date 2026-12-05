"""AME-2 per-frame neural elevation MappingNet and GPU Probabilistic WTA global map fuser.

Adapted for Thunder V5 depth-camera (camera1_Link) + tilted LiDAR (lidar1_Link) early
point-cloud fusion into a single base-yaw local elevation grid.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

HOLE_SENTINEL: float = -3.0
"""Unobserved / void sentinel shared by raw sensor grids, MappingNet, and the WTA global fuser."""


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def advance_pose_world_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    yaw: torch.Tensor,
    dx_l: torch.Tensor,
    dy_l: torch.Tensor,
    dz: torch.Tensor,
    dyaw: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Integrate local-frame odometry deltas ``(dx_l, dy_l, dz, dyaw)`` into world pose ``(x, y, z, yaw)``."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    dx_w = c * dx_l - s * dy_l
    dy_w = s * dx_l + c * dy_l
    return x + dx_w, y + dy_w, z + dz, wrap_angle(yaw + dyaw)


def mesh_local_to_world_batched(
    x_local: torch.Tensor,
    y_local: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    yaw: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Transform a shared local grid ``(L, W)`` into world XY coordinates for each env ``(B, L, W)``."""
    batch = x.shape[0]
    c = torch.cos(yaw).view(batch, 1, 1)
    s = torch.sin(yaw).view(batch, 1, 1)
    xl = x_local.unsqueeze(0)
    yl = y_local.unsqueeze(0)
    xw = c * xl - s * yl + x.view(batch, 1, 1)
    yw = s * xl + c * yl + y.view(batch, 1, 1)
    return xw, yw


class MappingNet(nn.Module):
    """Lightweight gated U-Net predicting per-cell elevation mean and log-variance.

    Input: ``(B, 2, H, W)`` where channel 0 is fused sparse raw height (``HOLE_SENTINEL``
    for empty cells) and channel 1 is binary hit mask ``{0.0, 1.0}``.
    Output: ``(elev, log_var)`` each ``(B, 1, H, W)``.
    """

    def __init__(
        self,
        in_channels: int = 2,
        base_channels: int = 24,
        pool_kernel: int = 3,
        pool_stride: int = 3,
        log_var_clamp: tuple[float, float] = (-8.0, 4.0),
    ) -> None:
        super().__init__()
        ch = int(base_channels)
        self.in_channels = int(in_channels)
        self.log_var_min = float(log_var_clamp[0])
        self.log_var_max = float(log_var_clamp[1])

        self.enc = nn.Sequential(
            nn.Conv2d(self.in_channels, ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool2d(kernel_size=pool_kernel, stride=pool_stride)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(ch, ch * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch * 2, ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.dec = nn.Sequential(
            nn.Conv2d(ch * 2, ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.head_elev = nn.Conv2d(ch, 1, kernel_size=1)
        self.head_unc = nn.Conv2d(ch, 1, kernel_size=1)
        self.head_gate = nn.Conv2d(ch, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict ``(elev, log_var)`` from ``x: (B, 2, H, W)``."""
        z_raw = x[:, 0:1]
        valid_mask = x[:, 1:2] if self.in_channels >= 2 else (z_raw > (HOLE_SENTINEL + 0.5)).to(x.dtype)

        skip = self.enc(x)
        pooled = self.bottleneck(self.pool(skip))
        up = F.interpolate(pooled, size=skip.shape[2:], mode="bilinear", align_corners=False)
        feat = self.dec(torch.cat([up, skip], dim=1))

        raw_elev = self.head_elev(feat)
        log_var = self.head_unc(feat).clamp(min=self.log_var_min, max=self.log_var_max)
        gate = torch.sigmoid(self.head_gate(feat))
        obs_blend = gate * raw_elev + (1.0 - gate) * z_raw
        elev = torch.where(valid_mask > 0.5, obs_blend, raw_elev)
        return elev, log_var

    @staticmethod
    def total_variation_weight(target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """AME-2 Eq. (10) per-sample total variation reweighting over ``target: (B, 1, H, W)``."""
        h, w = target.shape[2], target.shape[3]
        dy = (target[:, :, 1:, :] - target[:, :, :-1, :]).abs().sum(dim=(1, 2, 3))
        dx = (target[:, :, :, 1:] - target[:, :, :, :-1]).abs().sum(dim=(1, 2, 3))
        tv = (dy + dx) / float(max(h * w, 1))
        return tv / (tv.sum() + eps)

    @staticmethod
    def beta_nll_loss(
        pred_elev: torch.Tensor,
        log_var: torch.Tensor,
        target: torch.Tensor,
        beta: float = 0.5,
        valid_gt_mask: torch.Tensor | None = None,
        tv_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """AME-2 Eq. (9) beta-NLL loss (Seitzer et al. 2022) with stop-gradient ``var**beta``."""
        var = torch.exp(log_var).clamp_min(1e-6)
        nll = 0.5 * log_var + 0.5 * (target - pred_elev).square() / var
        weighted = (var.pow(float(beta)).detach()) * nll
        if valid_gt_mask is not None:
            mask = valid_gt_mask.to(dtype=weighted.dtype)
            per_sample = (weighted * mask).sum(dim=(1, 2, 3)) / mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
        else:
            per_sample = weighted.mean(dim=(1, 2, 3))
        if tv_weights is not None:
            return (per_sample * tv_weights).sum()
        return per_sample.mean()


class GlobalElevationGrid:
    """World-aligned batched elevation/variance grid ``(B, 1, Ny, Nx)`` with lattice-locked recentering."""

    def __init__(
        self,
        *,
        batch_size: int,
        size_m: float = 8.0,
        res: float = 0.04,
        init_var: float = 10.0,
        device: torch.device | str = "cpu",
        h_bias: float = HOLE_SENTINEL,
    ) -> None:
        self.device = torch.device(device)
        self.res = float(res)
        self.size_m = float(size_m)
        self.nx = int(round(self.size_m / self.res))
        self.ny = int(round(self.size_m / self.res))
        self.h_bias = float(h_bias)
        self.init_var = float(init_var)

        b = int(batch_size)
        start_min = -0.5 * self.size_m + 0.5 * self.res
        self.x_min = torch.full((b,), start_min, device=self.device, dtype=torch.float32)
        self.y_min = torch.full((b,), start_min, device=self.device, dtype=torch.float32)
        self.mean = torch.full((b, 1, self.ny, self.nx), self.h_bias, device=self.device, dtype=torch.float32)
        self.var = torch.full((b, 1, self.ny, self.nx), self.init_var, device=self.device, dtype=torch.float32)

    def centers(self) -> Tuple[torch.Tensor, torch.Tensor]:
        half_span = 0.5 * (self.nx - 1) * self.res
        return self.x_min + half_span, self.y_min + half_span

    def world_to_norm(self, xw: torch.Tensor, yw: torch.Tensor) -> torch.Tensor:
        lx = (xw - self.x_min.view(-1, 1, 1)) / self.res
        ly = (yw - self.y_min.view(-1, 1, 1)) / self.res
        x_norm = 2.0 * (lx / max(self.nx - 1, 1)) - 1.0
        y_norm = 2.0 * (ly / max(self.ny - 1, 1)) - 1.0
        return torch.stack([x_norm, y_norm], dim=-1).contiguous()

    @torch.no_grad()
    def recenter(
        self,
        mask: torch.Tensor,
        cx: torch.Tensor,
        cy: torch.Tensor,
        fill_world: Optional[torch.Tensor] = None,
    ) -> None:
        if not bool(mask.any()):
            return
        cx = cx.to(dtype=self.x_min.dtype, device=self.device)
        cy = cy.to(dtype=self.y_min.dtype, device=self.device)
        halfspan = 0.5 * self.size_m - 0.5 * self.res
        x_min_new_all = cx - halfspan
        y_min_new_all = cy - halfspan

        for b in torch.nonzero(mask, as_tuple=False).flatten().tolist():
            fb = self.h_bias if fill_world is None else float(fill_world[b].item())
            sx = int(torch.round((self.x_min[b] - x_min_new_all[b]) / self.res).item())
            sy = int(torch.round((self.y_min[b] - y_min_new_all[b]) / self.res).item())
            self.x_min[b] = self.x_min[b] - sx * self.res
            self.y_min[b] = self.y_min[b] - sy * self.res
            if sx == 0 and sy == 0:
                continue
            m = torch.roll(self.mean[b : b + 1], shifts=(sy, sx), dims=(-2, -1))
            v = torch.roll(self.var[b : b + 1], shifts=(sy, sx), dims=(-2, -1))
            if sx > 0:
                m[:, :, :, :sx] = fb
                v[:, :, :, :sx] = self.init_var
            elif sx < 0:
                m[:, :, :, sx:] = fb
                v[:, :, :, sx:] = self.init_var
            if sy > 0:
                m[:, :, :sy, :] = fb
                v[:, :, :sy, :] = self.init_var
            elif sy < 0:
                m[:, :, sy:, :] = fb
                v[:, :, sy:, :] = self.init_var
            self.mean[b : b + 1] = m
            self.var[b : b + 1] = v

    @torch.no_grad()
    def reset(
        self,
        mask: torch.Tensor,
        cx: torch.Tensor,
        cy: torch.Tensor,
        fill_world: Optional[torch.Tensor] = None,
    ) -> None:
        if not bool(mask.any()):
            return
        cx = cx.to(dtype=self.x_min.dtype, device=self.device)
        cy = cy.to(dtype=self.y_min.dtype, device=self.device)
        halfspan = 0.5 * self.size_m - 0.5 * self.res
        self.x_min[mask] = cx[mask] - halfspan
        self.y_min[mask] = cy[mask] - halfspan
        if fill_world is None:
            self.mean[mask] = self.h_bias
        else:
            self.mean[mask] = fill_world.to(self.mean.dtype)[mask].view(-1, 1, 1, 1)
        self.var[mask] = self.init_var

    @torch.no_grad()
    def stamp_floor_square(
        self,
        ids: torch.Tensor,
        cx: torch.Tensor,
        cy: torch.Tensor,
        yaw: torch.Tensor,
        floor_z: torch.Tensor,
        half_m: float,
        floor_var: float,
    ) -> None:
        """Stamp a yaw-aligned confident floor patch under the robot on spawn."""
        if ids.numel() == 0 or half_m <= 0.0:
            return
        half_cells = int(round(half_m / self.res))
        if half_cells <= 0:
            return
        dt = self.mean.dtype
        offs = torch.arange(-half_cells, half_cells + 1, device=self.device, dtype=dt) * self.res
        ox, oy = torch.meshgrid(offs, offs, indexing="ij")
        ox_f = ox.reshape(1, -1)
        oy_f = oy.reshape(1, -1)
        c = torch.cos(yaw.to(dt)).unsqueeze(1)
        s = torch.sin(yaw.to(dt)).unsqueeze(1)
        wx = cx.to(dt).unsqueeze(1) + c * ox_f - s * oy_f
        wy = cy.to(dt).unsqueeze(1) + s * ox_f + c * oy_f
        ix = torch.round((wx - self.x_min[ids].unsqueeze(1)) / self.res).long().clamp_(0, self.nx - 1)
        iy = torch.round((wy - self.y_min[ids].unsqueeze(1)) / self.res).long().clamp_(0, self.ny - 1)
        env_idx = ids.unsqueeze(1).expand_as(ix)
        vals = floor_z.to(dt).unsqueeze(1).expand_as(ix)
        self.mean[env_idx.reshape(-1), 0, iy.reshape(-1), ix.reshape(-1)] = vals.reshape(-1)
        self.var[env_idx.reshape(-1), 0, iy.reshape(-1), ix.reshape(-1)] = float(floor_var)


class ThunderGlobalProbWinnerPipeline:
    """Vectorized Probabilistic Winner-Take-All (WTA) global map fusion pipeline (AME-2 Sec. V).

    Ingests 10 Hz per-frame ``MappingNet`` predictions ``(mu_s, logv_s)`` in base-yaw frame,
    fuses them into a world-aligned sliding elevation map per env, and exports 50 Hz
    base-relative ``(mean, var)`` policy grids with nearest-neighbor sampling (zero ``-3``
    boundary halos) plus optional confidence infill and odometry drift randomization.
    """

    def __init__(
        self,
        xs_local: torch.Tensor,
        ys_local: torch.Tensor,
        *,
        batch_size: int,
        res: float = 0.04,
        size_m: float = 8.0,
        init_var: float = 10.0,
        tau_min: float = 0.5,
        recenter_margin_ratio: float = 0.30,
        hole_value: float = HOLE_SENTINEL,
        overwrite_drop_m: float = 0.15,
        overwrite_std_max: float = 0.20,
        ground_reject_slope: float = 0.80,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.grid = GlobalElevationGrid(
            batch_size=batch_size,
            size_m=size_m,
            res=res,
            init_var=init_var,
            device=self.device,
            h_bias=hole_value,
        )
        self.xs_local = xs_local.to(device=self.device, dtype=torch.float32)
        self.ys_local = ys_local.to(device=self.device, dtype=torch.float32)
        self.tau_min = float(tau_min)
        self.hole_value = float(hole_value)
        self.overwrite_drop_m = float(overwrite_drop_m)
        self.overwrite_std_max = float(overwrite_std_max)
        self.ground_reject_slope = float(ground_reject_slope)
        self.recenter_margin_ratio = float(recenter_margin_ratio)

        b = int(batch_size)
        self.x = torch.zeros(b, device=self.device, dtype=torch.float32)
        self.y = torch.zeros(b, device=self.device, dtype=torch.float32)
        self.z = torch.zeros(b, device=self.device, dtype=torch.float32)
        self.yaw = torch.zeros(b, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def _auto_recentre_if_needed(self) -> None:
        cx_map, cy_map = self.grid.centers()
        half = 0.5 * self.grid.size_m
        margin = self.recenter_margin_ratio * self.grid.size_m
        need = ((self.x - cx_map).abs() > (half - margin)) | ((self.y - cy_map).abs() > (half - margin))
        if bool(need.any()):
            self.grid.recenter(need, self.x, self.y)

    @torch.no_grad()
    def set_pose(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        yaw: torch.Tensor,
        indices: Optional[torch.Tensor] = None,
    ) -> None:
        if indices is None:
            self.x.copy_(x)
            self.y.copy_(y)
            self.z.copy_(z)
            self.yaw.copy_(yaw)
        else:
            self.x[indices] = x
            self.y[indices] = y
            self.z[indices] = z
            self.yaw[indices] = yaw

    @torch.no_grad()
    def reset(self, mask_b: torch.Tensor) -> None:
        mask_b = mask_b.to(dtype=torch.bool, device=self.device)
        self.grid.reset(mask_b, self.x, self.y)

    @torch.no_grad()
    def seed_episode(
        self,
        idx: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        yaw: torch.Tensor,
        *,
        floor_xy: Optional[torch.Tensor] = None,
        floor_z: Optional[torch.Tensor] = None,
        floor_half_m: float = 0.65,
        floor_var: float = 0.04,
    ) -> None:
        """Spawn-aligned hard reset with optional confident floor pad under the 4 wheels."""
        if idx.numel() == 0:
            return
        self.set_pose(x, y, z, yaw, indices=idx)
        mask = torch.zeros(self.grid.mean.shape[0], dtype=torch.bool, device=self.device)
        mask[idx] = True
        self.grid.reset(mask, self.x, self.y)
        if floor_half_m > 0.0 and floor_xy is not None and floor_z is not None:
            self.grid.stamp_floor_square(
                idx,
                floor_xy[:, 0],
                floor_xy[:, 1],
                yaw,
                floor_z,
                half_m=float(floor_half_m),
                floor_var=float(floor_var),
            )

    @torch.no_grad()
    def step(
        self,
        dx: torch.Tensor,
        dy: torch.Tensor,
        dz: torch.Tensor,
        dyaw: torch.Tensor,
        mu_s: torch.Tensor,
        logv_s: torch.Tensor,
        ids: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> None:
        """Fuse one batch of base-relative local ``MappingNet`` predictions into global maps."""
        if mu_s.ndim == 3:
            mu_s = mu_s.unsqueeze(1)
        if logv_s.ndim == 3:
            logv_s = logv_s.unsqueeze(1)
        n, _, ls, ws = mu_s.shape
        ny, nx = self.grid.ny, self.grid.nx
        if ids is None:
            ids = torch.arange(self.grid.mean.shape[0], device=self.device, dtype=torch.long)
        if ids.numel() != n:
            raise ValueError(f"ids ({ids.numel()}) must match batch size ({n})")

        valid_pix = mu_s[:, 0] > (self.hole_value + 0.5)
        xs, ys, zs, yaws = advance_pose_world_batch(
            self.x[ids], self.y[ids], self.z[ids], self.yaw[ids], dx, dy, dz, dyaw
        )
        self.x[ids], self.y[ids], self.z[ids], self.yaw[ids] = xs, ys, zs, yaws
        mu_world = mu_s[:, 0] + zs.view(n, 1, 1)
        self._auto_recentre_if_needed()

        var_s = torch.exp(logv_s[:, 0]).clamp_min(1e-6)
        xw, yw = mesh_local_to_world_batched(self.xs_local, self.ys_local, xs, ys, yaws)

        res = self.grid.res
        ix = torch.round((xw - self.grid.x_min[ids].view(-1, 1, 1)) / res).long()
        iy = torch.round((yw - self.grid.y_min[ids].view(-1, 1, 1)) / res).long()
        inb = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & valid_pix
        if not bool(inb.any()):
            return

        base_offset = ids.view(n, 1, 1) * (ny * nx)
        lin_idx = (base_offset + (iy * nx + ix))[inb].reshape(-1)
        mean_flat = self.grid.mean.view(-1)
        var_flat = self.grid.var.view(-1)

        m_prior = mean_flat[lin_idx]
        p_prior = var_flat[lin_idx]
        m_meas = mu_world[inb].reshape(-1)
        r_meas = var_s[inb].reshape(-1)

        eps = 1e-8
        r_eff = torch.maximum(r_meas, self.tau_min * p_prior)
        better = (r_eff < p_prior * (1.0 + self.tau_min)) | (r_eff < 0.04)
        p_meas = torch.zeros_like(r_eff)
        if bool(better.any()):
            prec_eff = 1.0 / (r_eff[better] + eps)
            prec_prior = 1.0 / (p_prior[better] + eps)
            p_meas[better] = prec_eff / (prec_eff + prec_prior + eps)

        if deterministic:
            take = p_meas > 0.5
        else:
            take = torch.rand_like(p_meas) < p_meas

        if self.overwrite_drop_m > 0.0:
            rx = xs.view(n, 1, 1).expand(n, ls, ws)[inb]
            ry = ys.view(n, 1, 1).expand(n, ls, ws)[inb]
            rz = zs.view(n, 1, 1).expand(n, ls, ws)[inb]
            xw_sel, yw_sel = xw[inb], yw[inb]
            protected = (
                (m_prior > (self.hole_value + 0.1))
                & (p_prior < (self.overwrite_std_max**2))
                & ((m_prior - m_meas) >= self.overwrite_drop_m)
            )
            horiz = torch.sqrt((xw_sel - rx).square() + (yw_sel - ry).square())
            close_ground = (rz - m_meas) > (self.ground_reject_slope * horiz)
            take = take & ~(protected & close_ground)

        if bool(take.any()):
            w_idx = lin_idx[take]
            w_var = r_eff[take]
            w_mean = m_meas[take]
            # Descending variance order guarantees lowest-variance pixel wins collisions
            order = torch.argsort(w_var, descending=True)
            mean_flat[w_idx[order]] = w_mean[order]
            var_flat[w_idx[order]] = w_var[order]

    @torch.no_grad()
    def _export(
        self,
        mean_src: torch.Tensor,
        var_src: torch.Tensor,
        xb_local: torch.Tensor,
        yb_local: torch.Tensor,
        drift_xy: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        xb_local = xb_local.to(device=self.device, dtype=torch.float32)
        yb_local = yb_local.to(device=self.device, dtype=torch.float32)
        xw_b, yw_b = mesh_local_to_world_batched(xb_local, yb_local, self.x, self.y, self.yaw)
        if drift_xy is not None:
            b = xw_b.shape[0]
            drift_xy = drift_xy.to(device=self.device, dtype=xw_b.dtype)
            xw_b = xw_b + drift_xy[:, 0].view(b, 1, 1)
            yw_b = yw_b + drift_xy[:, 1].view(b, 1, 1)
        grid = self.grid.world_to_norm(xw_b, yw_b)
        mean_b = F.grid_sample(mean_src, grid, mode="nearest", padding_mode="zeros", align_corners=True)
        var_b = F.grid_sample(var_src, grid, mode="nearest", padding_mode="zeros", align_corners=True)
        is_void = mean_b <= (self.hole_value + 0.1)
        mean_rel = (mean_b - self.z.view(-1, 1, 1, 1)).clamp(self.hole_value, 2.0)
        mean_rel = torch.where(is_void, torch.full_like(mean_rel, self.hole_value), mean_rel)
        oob = (grid.abs() > 1.0).any(dim=-1).unsqueeze(1)
        mean_rel = torch.where(oob, torch.full_like(mean_rel, self.hole_value), mean_rel)
        var_b = torch.where(oob | is_void, torch.full_like(var_b, self.grid.init_var), var_b)
        return mean_rel, var_b

    @torch.no_grad()
    def export_to_base(
        self,
        xb_local: torch.Tensor,
        yb_local: torch.Tensor,
        drift_xy: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Export base-relative ``(mean, var)`` grids ``(B, 1, Lb, Wb)`` using nearest sampling."""
        return self._export(self.grid.mean, self.grid.var, xb_local, yb_local, drift_xy)

    @torch.no_grad()
    def export_to_base_soft(
        self,
        xb_local: torch.Tensor,
        yb_local: torch.Tensor,
        std_ratio: float = 0.5,
        min_confident: int = 3,
        drift_xy: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Confidence-infilled export from 8-neighborhood confident cells (stored global map untouched)."""
        eps = 1e-8
        mean = self.grid.mean
        var = self.grid.var
        std = var.clamp_min(0.0).sqrt()
        ny, nx = self.grid.ny, self.grid.nx

        big = 1e12
        mean_p = F.pad(mean, (1, 1, 1, 1), mode="constant", value=0.0)
        var_p = F.pad(var, (1, 1, 1, 1), mode="constant", value=big)
        std_p = F.pad(std, (1, 1, 1, 1), mode="constant", value=big)
        valid_p = F.pad((mean > (self.hole_value + 0.1)).to(mean.dtype), (1, 1, 1, 1), mode="constant", value=0.0)

        thresh = float(std_ratio) * std
        conf_count = torch.zeros_like(mean)
        prec_sum = torch.zeros_like(mean)
        mprec_sum = torch.zeros_like(mean)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nb_m = mean_p[:, :, 1 + dy : 1 + dy + ny, 1 + dx : 1 + dx + nx]
                nb_v = var_p[:, :, 1 + dy : 1 + dy + ny, 1 + dx : 1 + dx + nx]
                nb_s = std_p[:, :, 1 + dy : 1 + dy + ny, 1 + dx : 1 + dx + nx]
                nb_ok = valid_p[:, :, 1 + dy : 1 + dy + ny, 1 + dx : 1 + dx + nx]
                confident = ((nb_s < thresh).to(mean.dtype)) * nb_ok
                conf_count += confident
                prec = confident / (nb_v + eps)
                prec_sum += prec
                mprec_sum += prec * nb_m

        replace = conf_count >= float(min_confident)
        fused_mean = mprec_sum / prec_sum.clamp_min(eps)
        fused_var = 1.0 / prec_sum.clamp_min(eps)
        new_mean = torch.where(replace, fused_mean, mean)
        new_var = torch.where(replace, fused_var, var)
        return self._export(new_mean, new_var, xb_local, yb_local, drift_xy)
