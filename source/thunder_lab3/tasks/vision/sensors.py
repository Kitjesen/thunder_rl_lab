"""Isaac Lab 3 Warp raycasters (D435i camera1 + Mid-360 lidar1) and AME-2 Depth+LiDAR Neural Map Sensor."""
from __future__ import annotations

import math
import os
from collections.abc import Sequence
from typing import Callable

import numpy as np
import torch

from isaaclab.sensors import RayCaster, RayCasterCfg
from isaaclab.sensors.ray_caster.patterns.patterns_cfg import PatternBaseCfg
from isaaclab.sensors.sensor_base import SensorBase
from isaaclab.sensors.sensor_base_cfg import SensorBaseCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat, quat_apply

from rsl_rl.ame2.modules.mapping_net import HOLE_SENTINEL, ThunderGlobalProbWinnerPipeline
from thunder_lab3.tasks.thunder.mdp.privileged import tensor

from .config import (
    CAMERA1_HEIGHT,
    CAMERA1_HFOV_DEG,
    CAMERA1_MAX_M,
    CAMERA1_MIN_M,
    CAMERA1_POS_B,
    CAMERA1_QUAT_WXYZ,
    CAMERA1_UPDATE_PERIOD_S,
    CAMERA1_VFOV_DEG,
    CAMERA1_WIDTH,
    DEPTH_BLACKOUT_PROB,
    DEPTH_DROPOUT_PROB,
    DEPTH_FREEZE_PROB,
    DEPTH_HOLE_COUNT,
    DEPTH_HOLE_MAX_PX,
    DEPTH_NOISE_BASE_M,
    DEPTH_NOISE_QUAD_M,
    FUSION_BOTH_PROB,
    FUSION_LIDAR_ONLY_PROB,
    LIDAR1_MAX_RANGE_M,
    LIDAR1_MIN_RANGE_M,
    LIDAR1_POS_B,
    LIDAR1_QUAT_WXYZ,
    LIDAR1_RAYS_PER_SCAN,
    LIDAR1_TABLE_SIZE,
    LIDAR1_UPDATE_PERIOD_S,
    LIDAR_DROPOUT_PROB,
    LIDAR_RANGE_NOISE_STD_M,
    LOCAL_MAP_RES_M,
    LOCAL_MAP_X_RANGE,
    LOCAL_MAP_Y_RANGE,
    ODOM_QUERY_DRIFT_XY_M,
    ODOM_QUERY_DRIFT_Z_M,
    POLICY_MAP_L,
    POLICY_MAP_RES_M,
    POLICY_MAP_W,
    POLICY_MAP_X_MID_M,
    WTA_GLOBAL_SIZE_M,
    WTA_GROUND_REJECT_SLOPE,
    WTA_INIT_VAR,
    WTA_OVERWRITE_DROP_M,
    WTA_OVERWRITE_STD_MAX,
    WTA_RESET_FLOOR_HALF_M,
    WTA_RESET_FLOOR_VAR,
    WTA_TAU_MIN,
    WTA_VOID_STD,
    apply_self_body_box_filter,
    corrupt_depth_image_hits,
    corrupt_lidar_hits,
    generate_mid360_rosette_raydirs,
    generate_pinhole_camera_raydirs,
    make_local_sensor_grid_xy,
    make_policy_grid_xy,
    sample_modality_dropout,
    scatter_points_to_local_em,
)


def _pinhole_pattern(cfg: "PinholeDepthPatternCfg", device: str) -> tuple[torch.Tensor, torch.Tensor]:
    dirs = torch.from_numpy(
        generate_pinhole_camera_raydirs(cfg.height, cfg.width, cfg.hfov_deg, cfg.vfov_deg)
    ).to(device=device, dtype=torch.float32)
    return torch.zeros_like(dirs), dirs


@configclass
class PinholeDepthPatternCfg(PatternBaseCfg):
    """Pinhole depth ray pattern in ROS optical frame (+Z forward, +X right, +Y down)."""

    func: Callable = _pinhole_pattern
    height: int = CAMERA1_HEIGHT
    width: int = CAMERA1_WIDTH
    hfov_deg: float = CAMERA1_HFOV_DEG
    vfov_deg: float = CAMERA1_VFOV_DEG


def _mid360_pattern(cfg: "Mid360RosettePatternCfg", device: str) -> tuple[torch.Tensor, torch.Tensor]:
    table = cfg.load_table(device)
    window = table[: cfg.rays_per_scan]
    return torch.zeros_like(window), window.clone()


@configclass
class Mid360RosettePatternCfg(PatternBaseCfg):
    """Livox Mid-360 non-repetitive rosette scan pattern (optional external .npy table override)."""

    func: Callable = _mid360_pattern
    raydirs_npy_path: str | None = None
    table_size: int = LIDAR1_TABLE_SIZE
    rays_per_scan: int = LIDAR1_RAYS_PER_SCAN

    def load_table(self, device: str) -> torch.Tensor:
        if not hasattr(self, "_table_cache"):
            if self.raydirs_npy_path and os.path.isfile(self.raydirs_npy_path):
                arr = np.load(self.raydirs_npy_path).astype(np.float32)
                arr /= np.linalg.norm(arr, axis=-1, keepdims=True).clip(min=1e-8)
            else:
                arr = generate_mid360_rosette_raydirs(num_rays=self.table_size)
            self._table_cache = torch.from_numpy(arr)
        if str(self._table_cache.device) != str(device):
            self._table_cache = self._table_cache.to(device=device, dtype=torch.float32)
        return self._table_cache


def front_depth_camera_cfg(update_period: float = CAMERA1_UPDATE_PERIOD_S) -> RayCasterCfg:
    """Attach D435i pinhole depth raycaster to base_link at exact camera1_Link URDF pose."""
    return RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*base_link",
        offset=RayCasterCfg.OffsetCfg(pos=CAMERA1_POS_B, rot=CAMERA1_QUAT_WXYZ),
        ray_alignment="base",
        pattern_cfg=PinholeDepthPatternCfg(),
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
        max_distance=CAMERA1_MAX_M,
        update_period=update_period,
        debug_vis=False,
    )


def front_lidar_cfg(
    update_period: float = LIDAR1_UPDATE_PERIOD_S,
    raydirs_npy_path: str | None = None,
) -> RayCasterCfg:
    """Attach Livox Mid-360 raycaster to base_link at exact lidar1_Link URDF pose."""
    return RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*base_link",
        offset=RayCasterCfg.OffsetCfg(pos=LIDAR1_POS_B, rot=LIDAR1_QUAT_WXYZ),
        ray_alignment="base",
        pattern_cfg=Mid360RosettePatternCfg(raydirs_npy_path=raydirs_npy_path),
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
        max_distance=LIDAR1_MAX_RANGE_M,
        update_period=update_period,
        debug_vis=False,
    )


def _yaw_from_quat_wxyz(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rel_delta_in_current_yaw(curr: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
    dx = curr[:, 0] - last[:, 0]
    dy = curr[:, 1] - last[:, 1]
    dz = curr[:, 2] - last[:, 2]
    dyaw = (curr[:, 3] - last[:, 3] + math.pi) % (2.0 * math.pi) - math.pi
    yaw = curr[:, 3]
    c, s = torch.cos(-yaw), torch.sin(-yaw)
    return torch.stack([c * dx - s * dy, s * dx + c * dy, dz, dyaw], dim=-1)


class DepthLidarNeuralMapSensor(SensorBase):
    """Fuses camera1_Link depth + lidar1_Link Mid-360 hits into an AME-2 WTA neural map.

    * At 10 Hz: collects camera1 & lidar1 world hits, applies sensor noise, self-body box
      filter, and random modality dropout (70% fused / 15% LiDAR-only / 15% depth-only),
      scatters into the shared ``(2, 76, 51)`` base-yaw local EM grid, runs ``MappingNet``
      (if loaded; otherwise passes directly observed cells with calibrated variance), and
      fuses into ``ThunderGlobalProbWinnerPipeline``.
    * At 50 Hz (every ``.data`` access): exports ``(E, L_b, W_b, 4)`` = ``[x, y, z_rel, var]``
      in base-yaw frame with per-episode odometry drift DR.
    """

    cfg: "DepthLidarNeuralMapSensorCfg"

    def _initialize_impl(self) -> None:
        import gc
        from isaaclab.scene import InteractiveScene

        super()._initialize_impl()
        self._scene = next(
            o for o in gc.get_objects() if isinstance(o, InteractiveScene) and "robot" in o.articulations
        )
        self._torch_device = torch.device(self._device)

        self._is_first_update = torch.ones(self._num_envs, dtype=torch.bool, device=self._torch_device)
        self._last_xyzyaw = torch.zeros((self._num_envs, 4), device=self._torch_device)
        self._query_drift = torch.zeros((self._num_envs, 3), device=self._torch_device)

        # Optional per-frame frozen Depth frame buffer for USB freeze simulation
        self._prev_depth_hits: torch.Tensor | None = None

        # Precompute sensor and policy base-yaw grids
        self.xs_s, self.ys_s = make_local_sensor_grid_xy(
            self.cfg.local_x_range, self.cfg.local_y_range, self.cfg.local_res, device=self._torch_device
        )
        self.xb, self.yb = make_policy_grid_xy(
            self.cfg.policy_l, self.cfg.policy_w, self.cfg.policy_res, self.cfg.policy_x_mid, device=self._torch_device
        )
        # Normalized coordinate channels in [-1, 1] matching Teacher map layout
        x_norm = 2.0 * (self.xb - self.xb.min()) / (self.xb.max() - self.xb.min()).clamp_min(1e-6) - 1.0
        y_norm = 2.0 * (self.yb - self.yb.min()) / (self.yb.max() - self.yb.min()).clamp_min(1e-6) - 1.0
        self._coord_xy = torch.stack([x_norm, y_norm], dim=-1).unsqueeze(0)  # (1, L_b, W_b, 2)

        # Optional pretrained TorchScript MappingNet (env var overrides cfg)
        model_path = os.environ.get("THUNDER_VISION_MAPPING_NET") or self.cfg.mapping_net_path
        self.mapping_model = None
        if model_path and os.path.isfile(model_path):
            self.mapping_model = torch.jit.load(model_path, map_location=self._torch_device).eval()

        self.pipeline = ThunderGlobalProbWinnerPipeline(
            xs_local=self.xs_s,
            ys_local=self.ys_s,
            batch_size=self._num_envs,
            res=self.cfg.local_res,
            size_m=self.cfg.global_size_m,
            init_var=self.cfg.init_var,
            tau_min=self.cfg.tau_min,
            hole_value=HOLE_SENTINEL,
            overwrite_drop_m=self.cfg.overwrite_drop_m,
            overwrite_std_max=self.cfg.overwrite_std_max,
            ground_reject_slope=self.cfg.ground_reject_slope,
            device=self._torch_device,
        )
        self._data_output = torch.zeros(
            (self._num_envs, self.cfg.policy_l, self.cfg.policy_w, 4), device=self._torch_device
        )

    @property
    def data(self) -> torch.Tensor:
        self._update_outdated_buffers()
        robot = self._scene["robot"]
        base_pos = tensor(robot.data.root_pos_w)
        base_quat = tensor(robot.data.root_quat_w)
        base_yaw = _yaw_from_quat_wxyz(base_quat)

        self.pipeline.set_pose(base_pos[:, 0], base_pos[:, 1], base_pos[:, 2], base_yaw)
        if self.cfg.soft_export:
            mean_b, var_b = self.pipeline.export_to_base_soft(
                self.xb, self.yb, drift_xy=self._query_drift[:, :2]
            )
        else:
            mean_b, var_b = self.pipeline.export_to_base(
                self.xb, self.yb, drift_xy=self._query_drift[:, :2]
            )

        mean_rel = (mean_b[:, 0] - self._query_drift[:, 2].view(-1, 1, 1)).clamp(HOLE_SENTINEL, 2.0)
        var_rel = var_b[:, 0].clamp(0.0, self.cfg.init_var)
        coords = self._coord_xy.expand(self._num_envs, -1, -1, -1)
        self._data_output = torch.cat([coords, mean_rel.unsqueeze(-1), var_rel.unsqueeze(-1)], dim=-1)
        return self._data_output

    def reset(self, env_ids: Sequence[int] | None = None, env_mask=None) -> None:
        import warp as wp

        resolved_mask = self._resolve_indices_and_mask(env_ids, env_mask)
        mask = wp.to_torch(resolved_mask).bool()
        ids = mask.nonzero(as_tuple=False).flatten()
        if ids.numel() > 0:
            self.pipeline.reset(mask)
            self._is_first_update[ids] = True
            self._last_xyzyaw[ids] = 0.0
            if self.cfg.enable_corruption and (self.cfg.odom_drift_xy_m > 0.0 or self.cfg.odom_drift_z_m > 0.0):
                self._query_drift[ids, :2] = torch.empty((len(ids), 2), device=self._torch_device).uniform_(
                    -self.cfg.odom_drift_xy_m, self.cfg.odom_drift_xy_m
                )
                self._query_drift[ids, 2] = torch.empty((len(ids),), device=self._torch_device).uniform_(
                    -self.cfg.odom_drift_z_m, self.cfg.odom_drift_z_m
                )
            else:
                self._query_drift[ids] = 0.0
        super().reset(env_ids=env_ids, env_mask=resolved_mask)

    def _update_buffers_impl(self, env_mask) -> None:
        import warp as wp

        if isinstance(env_mask, wp.array):
            ids = wp.to_torch(env_mask).bool().nonzero(as_tuple=False).flatten()
        elif isinstance(env_mask, torch.Tensor) and env_mask.dtype == torch.bool:
            ids = env_mask.nonzero(as_tuple=False).flatten()
        elif isinstance(env_mask, torch.Tensor):
            ids = env_mask.to(device=self._torch_device, dtype=torch.long).reshape(-1)
        else:
            ids = torch.as_tensor(env_mask, device=self._torch_device, dtype=torch.long).reshape(-1)
        n = ids.numel()
        if n == 0:
            return

        robot = self._scene["robot"]
        base_pos = tensor(robot.data.root_pos_w)[ids]
        base_quat = tensor(robot.data.root_quat_w)[ids]
        base_yaw = _yaw_from_quat_wxyz(base_quat)
        base_xyzyaw = torch.cat([base_pos, base_yaw.unsqueeze(-1)], dim=-1)
        # Rotation world -> base for self-body box filter
        rot_b_to_w = matrix_from_quat(base_quat)
        rot_w_to_b = rot_b_to_w.transpose(1, 2)

        # Fetch camera1 depth hits + lidar1 Mid-360 hits
        cam = self._scene.sensors[self.cfg.depth_sensor_name]
        lid = self._scene.sensors[self.cfg.lidar_sensor_name]
        cam_hits = tensor(cam.data.ray_hits_w)[ids]
        cam_pos = tensor(cam.data.pos_w)[ids]
        cam_dirs = (cam_hits - cam_pos.unsqueeze(1))
        cam_dirs = cam_dirs / torch.linalg.norm(cam_dirs, dim=-1, keepdim=True).clamp_min(1e-6)
        cam_hits = corrupt_depth_image_hits(
            cam_hits, cam_pos, cam_dirs, enable_corruption=self.cfg.enable_corruption
        )
        # Whole-frame USB freeze simulation on camera1
        if self.cfg.enable_corruption and self.cfg.depth_freeze_prob > 0.0:
            if self._prev_depth_hits is None or self._prev_depth_hits.shape[1:] != cam_hits.shape[1:]:
                self._prev_depth_hits = torch.full(
                    (self._num_envs, *cam_hits.shape[1:]), float("inf"), device=self._torch_device, dtype=cam_hits.dtype
                )
            freeze = (torch.rand(n, device=self._torch_device) < self.cfg.depth_freeze_prob) & (~self._is_first_update[ids])
            cam_hits = torch.where(freeze.view(n, 1, 1), self._prev_depth_hits[ids], cam_hits)
            self._prev_depth_hits[ids] = cam_hits

        lid_hits = tensor(lid.data.ray_hits_w)[ids]
        lid_pos = tensor(lid.data.pos_w)[ids]
        lid_dirs = lid_hits - lid_pos.unsqueeze(1)
        lid_dirs = lid_dirs / torch.linalg.norm(lid_dirs, dim=-1, keepdim=True).clamp_min(1e-6)
        lid_hits = corrupt_lidar_hits(
            lid_hits, lid_pos, lid_dirs, enable_corruption=self.cfg.enable_corruption
        )
        lid_hits = apply_self_body_box_filter(lid_hits, base_pos, rot_w_to_b)

        # Per-env modality fusion dropout DR (forces graceful camera-only / lidar-only fallback)
        if self.cfg.enable_corruption and self.cfg.enable_modality_dropout:
            use_depth, use_lidar = sample_modality_dropout(
                n, self._torch_device, both_prob=self.cfg.fusion_both_prob, lidar_only_prob=self.cfg.fusion_lidar_only_prob
            )
            cam_hits = torch.where(use_depth.view(n, 1, 1), cam_hits, torch.full_like(cam_hits, float("inf")))
            lid_hits = torch.where(use_lidar.view(n, 1, 1), lid_hits, torch.full_like(lid_hits, float("inf")))

        fused_hits = torch.cat([cam_hits, lid_hits], dim=1)
        em_in = scatter_points_to_local_em(
            fused_hits,
            base_pos,
            base_yaw,
            x_range=self.cfg.local_x_range,
            y_range=self.cfg.local_y_range,
            res=self.cfg.local_res,
            hole_value=HOLE_SENTINEL,
        )

        # Run frozen per-frame MappingNet (or direct analytical passthrough if no weights loaded yet)
        if self.mapping_model is not None:
            chunk = self.cfg.inference_chunk if self.cfg.inference_chunk > 0 else n
            preds, logvs = [], []
            with torch.inference_mode():
                for i in range(0, n, chunk):
                    p, lv = self.mapping_model(em_in[i : i + chunk])
                    preds.append(p.squeeze(1))
                    logvs.append(lv.squeeze(1))
            pred_elev = torch.cat(preds, dim=0).clone()
            pred_logv = torch.cat(logvs, dim=0).clone()
        else:
            pred_elev = em_in[:, 0]
            obs_logv = math.log(0.03**2)
            void_logv = math.log(self.cfg.void_std**2)
            pred_logv = torch.where(em_in[:, 1] > 0.5, torch.full_like(pred_elev, obs_logv), torch.full_like(pred_elev, void_logv))

        void_logv = math.log(self.cfg.void_std**2)
        is_void = pred_elev <= (HOLE_SENTINEL + 0.1)
        pred_logv = torch.where(is_void, torch.full_like(pred_logv, void_logv), pred_logv)

        first = self._is_first_update[ids]
        if bool(first.any()):
            seed_ids = ids[first]
            self._last_xyzyaw[seed_ids] = base_xyzyaw[first]
            self.pipeline.seed_episode(
                seed_ids,
                base_xyzyaw[first, 0],
                base_xyzyaw[first, 1],
                base_xyzyaw[first, 2],
                base_xyzyaw[first, 3],
                floor_xy=base_pos[first, :2],
                floor_z=base_pos[first, 2] - self.cfg.nominal_base_height_m,
                floor_half_m=self.cfg.reset_floor_half_m,
                floor_var=self.cfg.reset_floor_var,
            )
            self._is_first_update[seed_ids] = False

        last = self._last_xyzyaw[ids]
        d_tf = _rel_delta_in_current_yaw(curr=base_xyzyaw, last=last)
        self.pipeline.set_pose(last[:, 0], last[:, 1], last[:, 2], last[:, 3], indices=ids)
        self.pipeline.step(
            d_tf[:, 0], d_tf[:, 1], d_tf[:, 2], d_tf[:, 3], pred_elev, pred_logv, ids=ids
        )
        self._last_xyzyaw[ids] = base_xyzyaw


@configclass
class DepthLidarNeuralMapSensorCfg(SensorBaseCfg):
    """Configuration for Thunder V5's fused camera1 + lidar1 AME-2 neural elevation map sensor."""

    class_type: type = DepthLidarNeuralMapSensor
    prim_path: str = "{ENV_REGEX_NS}/Robot/.*base_link"
    update_period: float = CAMERA1_UPDATE_PERIOD_S
    depth_sensor_name: str = "front_depth_camera"
    lidar_sensor_name: str = "front_lidar"
    mapping_net_path: str | None = None

    local_x_range: tuple[float, float] = LOCAL_MAP_X_RANGE
    local_y_range: tuple[float, float] = LOCAL_MAP_Y_RANGE
    local_res: float = LOCAL_MAP_RES_M

    policy_l: int = POLICY_MAP_L
    policy_w: int = POLICY_MAP_W
    policy_res: float = POLICY_MAP_RES_M
    policy_x_mid: float = POLICY_MAP_X_MID_M

    global_size_m: float = WTA_GLOBAL_SIZE_M
    init_var: float = WTA_INIT_VAR
    tau_min: float = WTA_TAU_MIN
    overwrite_drop_m: float = WTA_OVERWRITE_DROP_M
    overwrite_std_max: float = WTA_OVERWRITE_STD_MAX
    ground_reject_slope: float = WTA_GROUND_REJECT_SLOPE
    void_std: float = WTA_VOID_STD

    nominal_base_height_m: float = 0.45
    reset_floor_half_m: float = WTA_RESET_FLOOR_HALF_M
    reset_floor_var: float = WTA_RESET_FLOOR_VAR
    soft_export: bool = True
    inference_chunk: int = 1024

    enable_corruption: bool = True
    enable_modality_dropout: bool = True
    fusion_both_prob: float = FUSION_BOTH_PROB
    fusion_lidar_only_prob: float = FUSION_LIDAR_ONLY_PROB
    depth_freeze_prob: float = DEPTH_FREEZE_PROB
    odom_drift_xy_m: float = ODOM_QUERY_DRIFT_XY_M
    odom_drift_z_m: float = ODOM_QUERY_DRIFT_Z_M
