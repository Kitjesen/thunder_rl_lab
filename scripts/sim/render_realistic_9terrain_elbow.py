"""9-Terrain Realistic Architectural MuJoCo Studio Dual-Robot Benchmark & Showcase
for Thunder V5 All-Elbow (>>) 0.430 m Locomotion Policies.

Compares two ONNX policies side-by-side in 100% symmetric dual lanes with zero
inter-robot collision, procedural architectural textures, daylight shadows,
zero-occlusion cameras, clean Chinese HUD, 3x3 keyframe contact sheet, and
quantitative per-scene + yaw/rolling gait diagnostics.

Usage:
    python render_realistic_9terrain_elbow.py <r1.onnx> <r1_label> <r2.onnx> <r2_label> <out_stem>
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
import xml.etree.ElementTree as ET

import imageio.v2 as imageio
import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

SKILL_SCRIPTS = Path(r"C:\Users\99563\.gemini\config\skills\mujoco-studio-video\scripts")
if str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))
from scene_builder import (  # noqa: E402
    add_architectural_staircase,
    add_courtyard_ground,
    inject_studio_lighting_and_assets,
)

XML_SRC = Path(r"D:\DOSO\reinfore\supermimic_ws\thunder_backflip\assets\thunder_v5.xml")

POLICY_JOINTS = [
    "fr_hip_joint", "fr_thigh_joint", "fr_calf_joint",
    "fl_hip_joint", "fl_thigh_joint", "fl_calf_joint",
    "rr_hip_joint", "rr_thigh_joint", "rr_calf_joint",
    "rl_hip_joint", "rl_thigh_joint", "rl_calf_joint",
    "fr_foot_joint", "fl_foot_joint", "rr_foot_joint", "rl_foot_joint",
]

# Exact Thunder V5 All-Elbow (>>) 0.430 m stance pose
STANDING_POSE = np.array([
    -0.12, -0.89,  1.76,   # FR
     0.12,  0.89, -1.76,   # FL
     0.12,  1.92, -4.44,   # RR
    -0.12, -1.92,  4.44,   # RL
     0.0,   0.0,   0.0,   0.0,
], dtype=np.float64)

ACTION_SCALES = np.array([
    0.125, 0.25, 0.25,
    0.125, 0.25, 0.25,
    0.125, 0.25, 0.25,
    0.125, 0.25, 0.25,
    5.0,   5.0,  5.0,  5.0,
], dtype=np.float64)

LOWER_LIM = np.array([
    -0.41, -3.14,  0.0,
    -0.41, -3.14, -3.14,
    -0.41, -3.14, -6.28,
    -0.41, -3.14,  0.0,
    -37.699112, -37.699112, -37.699112, -37.699112,
], dtype=np.float64)

UPPER_LIM = np.array([
    0.41, 3.14, 3.14,
    0.41, 3.14, 0.0,
    0.41, 3.14, 0.0,
    0.41, 3.14, 6.28,
    37.699112, 37.699112, 37.699112, 37.699112,
], dtype=np.float64)

KP = np.array([90.0] * 12 + [0.0] * 4, dtype=np.float64)
KD = np.array([6.93] * 12 + [1.0] * 4, dtype=np.float64)
TAU_LIM = np.array([120.0] * 12 + [17.0] * 4, dtype=np.float64)
WHEEL_RADIUS = 0.10

W, H = 960, 544
FPS = 25
RENDER_EVERY = 2
LANE_Y_R1 = +0.96   # Left lane: Orange
LANE_Y_R2 = -0.96   # Right lane: Blue
STAIR_HALF_W = 2.60


def load_font(size: int):
    for p in (
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


FONT_TITLE = load_font(18)
FONT_ROW = load_font(15)
FONT_SUB = load_font(14)


def quat_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    qv = np.array([x, y, z], dtype=np.float64)
    t = 2.0 * np.cross(qv, v)
    return v - w * t + np.cross(qv, t)


def quat_to_rpy_deg(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = q
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.degrees(math.atan2(sinr, cosr))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.degrees(math.asin(sinp))
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.degrees(math.atan2(siny, cosy))
    return roll, pitch, yaw


def _clone_robot_body(base_body: ET.Element, prefix: str, body_mat: str, hip_mat: str, bitmask: str) -> ET.Element:
    clone = copy.deepcopy(base_body)
    for elem in clone.iter():
        if "name" in elem.attrib:
            elem.set("name", f"{prefix}{elem.attrib['name']}")
        if elem.tag == "geom":
            cls = elem.get("class", "")
            if cls == "collision":
                elem.set("contype", bitmask)
                elem.set("conaffinity", bitmask)
            elif cls == "visual":
                mat = elem.get("material", "")
                if mat == "body_silver":
                    elem.set("material", body_mat)
                elif mat == "hip_blue":
                    elem.set("material", hip_mat)
    return clone


def _add_lane_strip(wb: ET.Element, name: str, x0: float, x1: float, y: float, z: float, mat: str, hw: float = 0.020):
    xc = 0.5 * (x0 + x1)
    hx = max(0.01, 0.5 * abs(x1 - x0))
    ET.SubElement(
        wb, "geom", name=name, type="box",
        size=f"{hx:.4f} {hw:.4f} 0.0014",
        pos=f"{xc:.4f} {y:.4f} {z + 0.0015:.4f}",
        material=mat, contype="0", conaffinity="0",
    )


def _add_stair_lanes(wb: ET.Element, mode: str, step_h: float, step_w: float = 0.28, n_steps: int = 10):
    lanes = (
        ("r1", LANE_Y_R1, "mat_lane_r1", 0.022),
        ("r2", LANE_Y_R2, "mat_lane_r2", 0.022),
        ("mid", 0.0, "mat_lane_mid", 0.012),
    )
    h_max = n_steps * step_h
    if mode == "stairs_up":
        for tag, ly, mat, hw in lanes:
            _add_lane_strip(wb, f"vis_l_{tag}_app", -0.6, 1.2, ly, 0.0, mat, hw)
            for i in range(n_steps):
                x0 = 1.2 + i * step_w
                _add_lane_strip(wb, f"vis_l_{tag}_s{i}", x0 + 0.01, x0 + step_w - 0.01, ly, (i + 1) * step_h, mat, hw)
            _add_lane_strip(wb, f"vis_l_{tag}_top", 1.2 + n_steps * step_w, 1.2 + n_steps * step_w + 2.9, ly, h_max, mat, hw)
    elif mode == "stairs_down":
        for tag, ly, mat, hw in lanes:
            _add_lane_strip(wb, f"vis_l_{tag}_top", -1.7, 1.2, ly, h_max, mat, hw)
            for i in range(n_steps):
                h_top = (n_steps - 1 - i) * step_h
                if h_top <= 1e-4:
                    continue
                x0 = 1.2 + i * step_w
                _add_lane_strip(wb, f"vis_l_{tag}_s{i}", x0 + 0.01, x0 + step_w - 0.01, ly, h_top, mat, hw)
            _add_lane_strip(wb, f"vis_l_{tag}_bot", 1.2 + n_steps * step_w, 1.2 + n_steps * step_w + 2.8, ly, 0.0, mat, hw)


def _add_beveled_ramp_box(
    wb: ET.Element, name: str, x0: float, z0: float, x1: float, z1: float,
    y_c: float, half_y: float, thick: float, mat: str, contype: str = "3",
):
    """Place a box whose exact top surface runs seamlessly from (x0, z0) to (x1, z1)."""
    dx, dz = x1 - x0, z1 - z0
    length = math.hypot(dx, dz)
    alpha = math.atan2(dz, dx)
    theta = -alpha
    hh = 0.5 * thick
    xm, zm = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
    cx = xm + hh * math.sin(alpha)
    cz = zm - hh * math.cos(alpha)
    qw, qy = math.cos(0.5 * theta), math.sin(0.5 * theta)
    ET.SubElement(
        wb, "geom", name=name, type="box",
        size=f"{0.5 * length:.4f} {half_y:.4f} {hh:.4f}",
        pos=f"{cx:.4f} {y_c:.4f} {cz:.4f}",
        quat=f"{qw:.6f} 0 {qy:.6f} 0",
        material=mat, contype=contype, conaffinity=contype, condim="4", friction="0.01 0.005 0.0001",
    )


def add_campus_road_terrain(wb: ET.Element):
    """Realistic campus asphalt road with rubber speed bumps, real 14 cm drainage trench gap, and granite curbs."""
    # Base courtyard sub-floor at z = -0.14 so drainage trenches have real recessed depth!
    ET.SubElement(
        wb, "geom", name="ground_subfloor", type="plane", size="45 45 0.1",
        pos="0 0 -0.14", material="mat_shadow_lip",
        contype="3", conaffinity="3", condim="4", friction="0.01 0.005 0.0001",
    )
    # Roadway deck slabs split by two real 14 cm drainage trenches at x in [3.55, 3.69] and [6.65, 6.79]
    deck_spans = [(-4.0, 3.55), (3.69, 6.65), (6.79, 14.0)]
    for i, (x0, x1) in enumerate(deck_spans):
        xc, hx = 0.5 * (x0 + x1), 0.5 * (x1 - x0)
        ET.SubElement(
            wb, "geom", name=f"ground_deck_{i}", type="box",
            size=f"{hx:.4f} 8.0 0.07", pos=f"{xc:.4f} 0 -0.07",
            material="mat_floor", contype="3", conaffinity="3", condim="4", friction="0.01 0.005 0.0001",
        )
    # Visual metallic grate trim bars at bottom of each drainage trench (contype=0)
    for ti, gx in enumerate((3.62, 6.72)):
        for k in range(-9, 10):
            ET.SubElement(
                wb, "geom", name=f"vis_grate_{ti}_{k}", type="box",
                size="0.066 0.012 0.006", pos=f"{gx:.4f} {k * 0.26:.4f} -0.075",
                material="mat_steel", contype="0", conaffinity="0",
            )
        # Edge metal channel lips
        for side, sx in (("l", gx - 0.073), ("r", gx + 0.073)):
            ET.SubElement(
                wb, "geom", name=f"vis_trench_lip_{ti}_{side}", type="box",
                size="0.008 2.60 0.004", pos=f"{sx:.4f} 0 -0.003",
                material="mat_steel", contype="0", conaffinity="0",
            )

    for tag, ly, mat, hw in (
        ("r1", LANE_Y_R1, "mat_lane_r1", 0.020),
        ("r2", LANE_Y_R2, "mat_lane_r2", 0.020),
        ("mid", 0.0, "mat_lane_mid", 0.012),
    ):
        for di, (x0, x1) in enumerate(((-0.6, 3.53), (3.71, 6.63), (6.81, 10.5))):
            _add_lane_strip(wb, f"vis_sb_{tag}_{di}", x0, x1, ly, 0.0, mat, hw)

    bumps = [
        # (x_center, height_m, top_w, bevel_w, is_sharp_curb)
        (1.45, 0.085, 0.16, 0.16, False),  # beveled speed bump 1
        (2.55, 0.105, 0.18, 0.18, False),  # beveled speed bump 2
        # -> x=3.55..3.69: real 14 cm drainage trench 1
        (4.55, 0.100, 0.24, 0.00, True),   # sharp granite threshold
        (5.65, 0.120, 0.18, 0.20, False),  # tall speed bump
        # -> x=6.65..6.79: real 14 cm drainage trench 2
        (7.70, 0.115, 0.26, 0.00, True),   # tall granite curb beam
    ]
    for i, (xc, h, tw, bw, sharp) in enumerate(bumps):
        if sharp:
            ET.SubElement(
                wb, "geom", name=f"step_curb_{i}", type="box",
                size=f"{0.5 * tw:.4f} {STAIR_HALF_W:.4f} {0.5 * h:.4f}",
                pos=f"{xc:.4f} 0 {0.5 * h:.4f}",
                material="mat_riser", contype="3", conaffinity="3", condim="4", friction="0.01 0.005 0.0001",
            )
            ET.SubElement(
                wb, "geom", name=f"vis_curbcap_{i}", type="box",
                size=f"{0.5 * tw + 0.003:.4f} {STAIR_HALF_W:.4f} 0.012",
                pos=f"{xc:.4f} 0 {h - 0.011:.4f}",
                material="mat_landing", contype="0", conaffinity="0",
            )
        else:
            ET.SubElement(
                wb, "geom", name=f"step_bump_top_{i}", type="box",
                size=f"{0.5 * tw:.4f} {STAIR_HALF_W:.4f} {0.5 * h:.4f}",
                pos=f"{xc:.4f} 0 {0.5 * h:.4f}",
                material="mat_nosing", contype="3", conaffinity="3", condim="4", friction="0.01 0.005 0.0001",
            )
            _add_beveled_ramp_box(wb, f"step_bump_up_{i}", xc - 0.5 * tw - bw, 0.0, xc - 0.5 * tw, h, 0.0, STAIR_HALF_W, 0.04, "mat_riser")
            _add_beveled_ramp_box(wb, f"step_bump_dn_{i}", xc + 0.5 * tw, h, xc + 0.5 * tw + bw, 0.0, 0.0, STAIR_HALF_W, 0.04, "mat_riser")


def add_offset_pavers_terrain(wb: ET.Element):
    """Staggered garden stepping stones + irregular granite rubble strips (symmetric per lane)."""
    add_courtyard_ground(wb)
    _add_lane_strip(wb, "vis_pv_mid", -0.6, 8.8, 0.0, 0.0, "mat_lane_mid", 0.012)
    pattern = [
        (0.08, 0.02), (0.03, 0.11), (0.14, 0.04), (0.05, 0.15), (0.13, 0.03),
        (0.04, 0.14), (0.15, 0.05), (0.06, 0.13), (0.12, 0.04), (0.03, 0.10),
    ]
    dx = 0.54
    for lane_idx, (ly, lmat) in enumerate(((LANE_Y_R1, "mat_lane_r1"), (LANE_Y_R2, "mat_lane_r2"))):
        _add_lane_strip(wb, f"vis_pv_app_{lane_idx}", -0.6, 1.1, ly, 0.0, lmat, 0.020)
        for row, (h_left, h_right) in enumerate(pattern):
            xc = 1.15 + (row + 0.5) * dx
            for side, (dy_off, h) in enumerate(((+0.42, h_left), (-0.42, h_right))):
                if h < 0.025:
                    continue
                ET.SubElement(
                    wb, "geom", name=f"step_pv_{lane_idx}_{row}_{side}", type="box",
                    size=f"{0.45 * dx:.4f} 0.39 {0.5 * h:.4f}",
                    pos=f"{xc:.4f} {ly + dy_off:.4f} {0.5 * h:.4f}",
                    material="mat_riser", contype="3", conaffinity="3", condim="4", friction="0.01 0.005 0.0001",
                )
                ET.SubElement(
                    wb, "geom", name=f"vis_pvcap_{lane_idx}_{row}_{side}", type="box",
                    size=f"{0.455 * dx:.4f} 0.392 0.014",
                    pos=f"{xc:.4f} {ly + dy_off:.4f} {h - 0.013:.4f}",
                    material="mat_tread" if (row + side) % 2 == 0 else "mat_landing",
                    contype="0", conaffinity="0",
                )
        # Trailing granite cobble ribs at x in [6.8..8.3]
        for ci, (cx, ch, cy_off) in enumerate(((6.95, 0.065, +0.25), (7.35, 0.075, -0.25), (7.75, 0.080, +0.20), (8.15, 0.060, -0.20))):
            ET.SubElement(
                wb, "geom", name=f"step_cob_{lane_idx}_{ci}", type="box",
                size=f"0.13 0.36 {0.5 * ch:.4f}",
                pos=f"{cx:.4f} {ly + cy_off:.4f} {0.5 * ch:.4f}",
                material="mat_cheek", contype="3", conaffinity="3", condim="4", friction="0.01 0.005 0.0001",
            )


def add_slope_crossfall_terrain(wb: ET.Element):
    """Steep 28-deg ramp up -> 14-deg lateral crossfall banked bridge -> -22-deg downhill ramp."""
    add_courtyard_ground(wb)
    # tan(28 deg) = 0.5317 -> over dx=2.15 m, z_top = 1.14 m
    x_up0, x_up1 = 1.00, 3.15
    z_top = 1.14
    x_cf0, x_cf1 = 3.15, 5.95  # 2.80 m banked 14-deg crossfall deck
    x_dn0, x_dn1 = 5.95, 8.77  # 2.82 m downhill (-22.0 deg) back to z=0
    lane_hw = 0.86
    phi = math.radians(14.0)
    hh_cf = 0.055

    for idx, (ly, lmat) in enumerate(((LANE_Y_R1, "mat_lane_r1"), (LANE_Y_R2, "mat_lane_r2"))):
        _add_lane_strip(wb, f"vis_sc_app_{idx}", -0.6, x_up0, ly, 0.0, lmat, 0.020)
        _add_beveled_ramp_box(wb, f"step_sc_up_{idx}", x_up0, 0.0, x_up1, z_top, ly, lane_hw, 0.11, "mat_tread")
        # Architectural support pier
        ET.SubElement(
            wb, "geom", name=f"vis_sc_pier_{idx}", type="box",
            size=f"{0.5 * (x_cf1 - x_cf0):.4f} {lane_hw - 0.06:.4f} {0.5 * (z_top - 0.24):.4f}",
            pos=f"{0.5 * (x_cf0 + x_cf1):.4f} {ly:.4f} {0.5 * (z_top - 0.24):.4f}",
            material="mat_cheek", contype="0", conaffinity="0",
        )
        xm_cf = 0.5 * (x_cf0 + x_cf1)
        cy = ly + hh_cf * math.sin(phi)
        cz = z_top - hh_cf * math.cos(phi)
        qw, qx = math.cos(0.5 * phi), math.sin(0.5 * phi)
        ET.SubElement(
            wb, "geom", name=f"step_sc_cf_{idx}", type="box",
            size=f"{0.5 * (x_cf1 - x_cf0) + 0.05:.4f} {lane_hw:.4f} {hh_cf:.4f}",
            pos=f"{xm_cf:.4f} {cy:.4f} {cz:.4f}",
            quat=f"{qw:.6f} {qx:.6f} 0 0",
            material="mat_landing", contype="3", conaffinity="3", condim="4", friction="0.01 0.005 0.0001",
        )
        ET.SubElement(
            wb, "geom", name=f"vis_sc_cfl_{idx}", type="box",
            size=f"{0.5 * (x_cf1 - x_cf0):.4f} 0.020 0.0015",
            pos=f"{xm_cf:.4f} {ly - 0.002 * math.sin(phi):.4f} {z_top + 0.002 * math.cos(phi):.4f}",
            quat=f"{qw:.6f} {qx:.6f} 0 0",
            material=lmat, contype="0", conaffinity="0",
        )
        _add_beveled_ramp_box(wb, f"step_sc_dn_{idx}", x_dn0, z_top, x_dn1, 0.0, ly, lane_hw, 0.11, "mat_tread")
        _add_lane_strip(wb, f"vis_sc_out_{idx}", x_dn1, x_dn1 + 2.5, ly, 0.0, lmat, 0.020)


def add_curb_terrace_terrain(wb: ET.Element, curb_h: float = 0.20):
    """20 cm urban granite curb step-up -> raised terrace -> 20 cm drop-off -> courtyard stop zone."""
    add_courtyard_ground(wb)
    x0, x1 = 1.25, 3.35
    xc, hx = 0.5 * (x0 + x1), 0.5 * (x1 - x0)
    ET.SubElement(
        wb, "geom", name="step_terrace", type="box",
        size=f"{hx:.4f} {STAIR_HALF_W:.4f} {0.5 * curb_h:.4f}",
        pos=f"{xc:.4f} 0 {0.5 * curb_h:.4f}",
        material="mat_riser", contype="3", conaffinity="3", condim="4", friction="0.01 0.005 0.0001",
    )
    ET.SubElement(
        wb, "geom", name="vis_terrace_cap", type="box",
        size=f"{hx + 0.003:.4f} {STAIR_HALF_W + 0.003:.4f} 0.018",
        pos=f"{xc:.4f} 0 {curb_h - 0.017:.4f}",
        material="mat_landing", contype="0", conaffinity="0",
    )
    for tag, x_edge in (("in", x0 + 0.019), ("out", x1 - 0.019)):
        ET.SubElement(
            wb, "geom", name=f"vis_curb_nos_{tag}", type="box",
            size=f"0.018 {STAIR_HALF_W - 0.02:.4f} 0.003",
            pos=f"{x_edge:.4f} 0 {curb_h - 0.001:.4f}",
            material="mat_nosing", contype="0", conaffinity="0",
        )
    for tag, ly, mat, hw in (
        ("r1", LANE_Y_R1, "mat_lane_r1", 0.022),
        ("r2", LANE_Y_R2, "mat_lane_r2", 0.022),
        ("mid", 0.0, "mat_lane_mid", 0.012),
    ):
        _add_lane_strip(wb, f"vis_ct_{tag}_0", -0.6, x0, ly, 0.0, mat, hw)
        _add_lane_strip(wb, f"vis_ct_{tag}_1", x0 + 0.04, x1 - 0.04, ly, curb_h, mat, hw)
        _add_lane_strip(wb, f"vis_ct_{tag}_2", x1, x1 + 3.2, ly, 0.0, mat, hw)


def add_flat_pad_terrain(wb: ET.Element, with_crosshair: bool = True):
    add_courtyard_ground(wb)
    if with_crosshair:
        for tag, ly, mat in (("r1", LANE_Y_R1, "mat_lane_r1"), ("r2", LANE_Y_R2, "mat_lane_r2")):
            _add_lane_strip(wb, f"vis_yp_x_{tag}", -0.65, 2.20, ly, 0.0, mat, 0.014)
            ET.SubElement(
                wb, "geom", name=f"vis_yp_y_{tag}", type="box",
                size="0.014 0.65 0.0014", pos=f"0.0 {ly:.4f} 0.0015",
                material=mat, contype="0", conaffinity="0",
            )
    else:
        for tag, ly, mat, hw in (
            ("r1", LANE_Y_R1, "mat_lane_r1", 0.020),
            ("r2", LANE_Y_R2, "mat_lane_r2", 0.020),
            ("mid", 0.0, "mat_lane_mid", 0.012),
        ):
            _add_lane_strip(wb, f"vis_fl_{tag}", -0.6, 5.5, ly, 0.0, mat, hw)


def build_dual_scene(terrain: str, step_h: float = 0.18) -> str:
    tree = ET.parse(XML_SRC)
    root = tree.getroot()
    root.find("compiler").set("meshdir", str((XML_SRC.parent / "meshes").resolve()))
    for j in root.iter("joint"):
        if j.get("name", "").endswith("_foot_joint"):
            j.set("limited", "false")
            j.attrib.pop("range", None)

    sens = root.find("sensor")
    if sens is not None:
        root.remove(sens)

    opt = root.find("option")
    if opt is None:
        opt = ET.Element("option")
        root.insert(0, opt)
    opt.set("timestep", "0.005")
    opt.set("integrator", "implicitfast")

    inject_studio_lighting_and_assets(root, width=W, height=H, cast_shadow=True)

    asset = root.find("asset")
    ET.SubElement(asset, "material", name="r1_body", rgba="0.92 0.37 0.15 1", reflectance="0.16", shininess="0.55", specular="0.45")
    ET.SubElement(asset, "material", name="r1_hip",  rgba="0.68 0.22 0.08 1", reflectance="0.12", shininess="0.45", specular="0.35")
    ET.SubElement(asset, "material", name="r2_body", rgba="0.13 0.50 0.94 1", reflectance="0.16", shininess="0.55", specular="0.45")
    ET.SubElement(asset, "material", name="r2_hip",  rgba="0.07 0.28 0.65 1", reflectance="0.12", shininess="0.45", specular="0.35")
    ET.SubElement(asset, "material", name="mat_lane_r1",  rgba="0.96 0.48 0.22 0.90", reflectance="0.0", shininess="0.1", specular="0.1")
    ET.SubElement(asset, "material", name="mat_lane_r2",  rgba="0.22 0.62 0.98 0.90", reflectance="0.0", shininess="0.1", specular="0.1")
    ET.SubElement(asset, "material", name="mat_lane_mid", rgba="0.92 0.93 0.95 0.72", reflectance="0.0", shininess="0.1", specular="0.1")

    wb = root.find("worldbody")
    orig_base = wb.find("body")
    wb.remove(orig_base)

    wb.append(_clone_robot_body(orig_base, "r1_", "r1_body", "r1_hip", "1"))
    wb.append(_clone_robot_body(orig_base, "r2_", "r2_body", "r2_hip", "2"))

    act = ET.SubElement(root, "actuator")
    for pfx in ("r1_", "r2_"):
        for jname in POLICY_JOINTS:
            lim = "17" if jname.endswith("_foot_joint") else "120"
            ET.SubElement(
                act, "motor", name=f"{pfx}m_{jname}", joint=f"{pfx}{jname}",
                ctrllimited="true", ctrlrange=f"-{lim} {lim}",
            )

    if terrain in ("stairs_up", "stairs_down"):
        add_architectural_staircase(wb, mode=terrain, step_h=step_h, step_w=0.28, n_steps=10, half_width=STAIR_HALF_W)
        _add_stair_lanes(wb, terrain, step_h=step_h)
    elif terrain == "campus_road":
        add_campus_road_terrain(wb)
    elif terrain == "offset_pavers":
        add_offset_pavers_terrain(wb)
    elif terrain == "slope_crossfall":
        add_slope_crossfall_terrain(wb)
    elif terrain == "curb_terrace":
        add_curb_terrace_terrain(wb, curb_h=0.20)
    elif terrain == "flat_yaw":
        add_flat_pad_terrain(wb, with_crosshair=True)
    elif terrain == "flat_roll_lat":
        add_flat_pad_terrain(wb, with_crosshair=False)

    for g in wb.findall("geom"):
        if g.get("contype", "0") != "0":
            g.set("contype", "3")
            g.set("conaffinity", "3")

    return ET.tostring(root, encoding="unicode")


class RobotHandle:
    def __init__(self, model: mujoco.MjModel, prefix: str, sess: ort.InferenceSession, y0: float, ctrl_offset: int):
        self.sess = sess
        self.inp = sess.get_inputs()[0].name
        self.y0 = y0
        self.ctrl_offset = ctrl_offset
        fj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}floating_base_joint")
        self.base_qp = int(model.jnt_qposadr[fj_id])
        self.base_qv = int(model.jnt_dofadr[fj_id])
        self.qp = np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{n}")] for n in POLICY_JOINTS])
        self.qv = np.array([model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{n}")] for n in POLICY_JOINTS])
        self.wb = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}{b}") for b in ("fr_foot_Link", "fl_foot_Link", "rr_foot_Link", "rl_foot_Link")]
        self.hist = None
        self.la = np.zeros(16, dtype=np.float32)
        self.last_tau = np.zeros(16, dtype=np.float64)

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData, ground_z: float):
        # Measure exact foot-bottom clearance at STANDING_POSE so spawn has 0 drop shock
        data.qpos[self.base_qp:self.base_qp + 3] = [0.0, self.y0, ground_z + 0.50]
        data.qpos[self.base_qp + 3:self.base_qp + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[self.qp] = STANDING_POSE
        mujoco.mj_kinematics(model, data)
        min_foot_z = min(float(data.xpos[w, 2]) - WHEEL_RADIUS for w in self.wb)
        z0 = (ground_z + 0.50) - (min_foot_z - ground_z) + 0.002
        data.qpos[self.base_qp + 2] = z0
        self.hist = None
        self.la[:] = 0.0
        self.last_tau[:] = 0.0
        return z0

    def compute_target(self, data: mujoco.MjData, cmd: np.ndarray) -> np.ndarray:
        quat = data.qpos[self.base_qp + 3:self.base_qp + 7]
        angvel = data.qvel[self.base_qv + 3:self.base_qv + 6]
        grav_b = quat_rotate_inv(quat, np.array([0.0, 0.0, -1.0]))
        f = np.concatenate([
            np.clip(angvel, -100, 100) * 0.25,
            np.clip(grav_b, -100, 100),
            np.clip(cmd, -100, 100),
            np.clip(data.qpos[self.qp[:12]] - STANDING_POSE[:12], -100, 100),
            np.clip(data.qvel[self.qv], -100, 100) * 0.05,
            np.clip(self.la, -100, 100),
        ]).astype(np.float32)
        self.hist = np.tile(f, (10, 1)) if self.hist is None else np.vstack([self.hist[1:], f])
        ra = np.clip(self.sess.run(None, {self.inp: self.hist.reshape(1, 530)})[0][0], -100.0, 100.0)
        self.la = ra.astype(np.float32)
        return np.clip(STANDING_POSE + ACTION_SCALES * ra, LOWER_LIM, UPPER_LIM)

    def apply_pd(self, data: mujoco.MjData, tgt: np.ndarray):
        q, dq = data.qpos[self.qp], data.qvel[self.qv]
        tau = np.clip(np.concatenate([
            KP[:12] * (tgt[:12] - q[:12]) - KD[:12] * dq[:12],
            KD[12:] * (tgt[12:] - dq[12:]),
        ]), -TAU_LIM, TAU_LIM)
        self.last_tau = tau
        data.ctrl[self.ctrl_offset:self.ctrl_offset + 16] = tau

    def telemetry(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict:
        pos = data.qpos[self.base_qp:self.base_qp + 3]
        quat = data.qpos[self.base_qp + 3:self.base_qp + 7]
        grav_b = quat_rotate_inv(quat, np.array([0.0, 0.0, -1.0]))
        lin_b = quat_rotate_inv(quat, data.qvel[self.base_qv:self.base_qv + 3])
        roll, pitch, yaw = quat_to_rpy_deg(quat)
        wz = float(data.qvel[self.base_qv + 5])
        foot_z = np.array([float(data.xpos[w, 2]) - WHEEL_RADIUS for w in self.wb])
        wf = np.zeros(4)
        for ci in range(data.ncon):
            con = data.contact[ci]
            b1, b2 = model.geom_bodyid[con.geom1], model.geom_bodyid[con.geom2]
            for wi, w in enumerate(self.wb):
                if b1 == w or b2 == w:
                    cf = np.zeros(6)
                    mujoco.mj_contactForce(model, data, ci, cf)
                    wf[wi] = max(wf[wi], abs(cf[0]))
        hips = data.qpos[self.qp[[0, 3, 6, 9]]] - STANDING_POSE[[0, 3, 6, 9]]
        hip_v = data.qvel[self.qv[[0, 3, 6, 9]]]
        return dict(
            x=float(pos[0]), dy=float(pos[1] - self.y0), z=float(pos[2]),
            roll=roll, pitch=pitch, yaw=yaw, gz=float(grav_b[2]),
            vx=float(lin_b[0]), vy=float(lin_b[1]), wz=wz,
            foot_z=foot_z, wf=wf, hips=hips, hip_v=hip_v,
            tau_leg_max=float(np.abs(self.last_tau[:12]).max()),
        )


def draw_hud(img_np: np.ndarray, title: str, phase_txt: str, r1_txt: str, r2_txt: str) -> np.ndarray:
    im = Image.fromarray(img_np)
    draw = ImageDraw.Draw(im, "RGBA")
    draw.rounded_rectangle([(14, 12), (668, 108)], radius=10, fill=(14, 18, 24, 212))
    draw.text((26, 18), title, font=FONT_TITLE, fill=(255, 255, 255, 255))
    draw.text((470, 21), phase_txt, font=FONT_SUB, fill=(155, 222, 255, 255))

    draw.rounded_rectangle([(26, 51), (42, 67)], radius=4, fill=(238, 96, 40, 255))
    draw.text((50, 48), r1_txt, font=FONT_ROW, fill=(255, 216, 194, 255))

    draw.rounded_rectangle([(26, 78), (42, 94)], radius=4, fill=(36, 134, 242, 255))
    draw.text((50, 75), r2_txt, font=FONT_ROW, fill=(196, 228, 255, 255))
    return np.asarray(im)


def summarize_robot(label: str, recs: list[dict], terrain: str, step_h: float, cmds: list[tuple[float, float, float]]) -> dict:
    xs = [r["x"] for r in recs]
    dys = [r["dy"] for r in recs]
    yaws = [r["yaw"] for r in recs]
    rolls = [r["roll"] for r in recs]
    gzs = [r["gz"] for r in recs]
    taus = [r["tau_leg_max"] for r in recs]
    fell = any(g > -0.35 for g in gzs)
    out = dict(
        label=label,
        end_x=round(xs[-1], 2),
        max_x=round(max(xs), 2),
        end_dy=round(dys[-1], 2),
        end_yaw=round(yaws[-1], 1),
        max_abs_roll=round(max(abs(v) for v in rolls), 1),
        tau_max_nm=round(max(taus), 1),
        fell=fell,
    )
    if terrain == "stairs_up":
        t_step1 = None
        for idx, r in enumerate(recs):
            if r["z"] - recs[0]["z"] >= step_h * 0.85 and r["x"] >= 1.35:
                t_step1 = round(idx * 0.02, 2)
                break
        out["t_step1_s"] = t_step1
        out["end_dz"] = round(recs[-1]["z"] - recs[0]["z"], 2)
    elif terrain == "stairs_down":
        out["end_dz"] = round(recs[-1]["z"] - recs[0]["z"], 2)
    elif terrain == "flat_yaw":
        spot_idx = [i for i, c in enumerate(cmds) if abs(c[0]) < 0.05 and abs(c[2]) >= 0.8]
        if spot_idx:
            air = np.array([recs[i]["wf"] < 10.0 for i in spot_idx], dtype=bool)
            fz = np.array([recs[i]["foot_z"] for i in spot_idx])
            trot = ((air[:, 0] == air[:, 3]) & (air[:, 1] == air[:, 2]) & (air[:, 0] != air[:, 1]))
            dhip_deg = np.degrees(np.abs(np.array([recs[i]["hips"] for i in spot_idx])).mean(axis=0))
            hip_v_rms = float(np.sqrt(np.mean(np.square([recs[i]["hip_v"] for i in spot_idx]))))
            spot_roll = max(abs(recs[i]["roll"]) for i in spot_idx)
            out["spot_trot_pct"] = round(100.0 * float(trot.mean()), 1)
            out["spot_roll_max"] = round(spot_roll, 1)
            out["spot_dhip_deg"] = round(float(dhip_deg.max()), 1)
            out["spot_hip_v_rms"] = round(hip_v_rms, 2)
            out["spot_lift_p95_cm"] = [round(float(v), 1) for v in 100.0 * np.percentile(np.maximum(fz, 0.0), 95, axis=0)]
    elif terrain == "flat_roll_lat":
        str_idx = [i for i, c in enumerate(cmds) if c[0] >= 0.8 and abs(c[1]) < 0.05]
        lat_idx = [i for i, c in enumerate(cmds) if abs(c[1]) >= 0.4]
        if str_idx:
            gnd = np.array([recs[i]["wf"] >= 10.0 for i in str_idx], dtype=bool)
            out["straight_all4_pct"] = round(100.0 * float(gnd.all(axis=1).mean()), 1)
            out["straight_mean_vx"] = round(float(np.mean([recs[i]["vx"] for i in str_idx])), 2)
        if lat_idx:
            air = np.array([recs[i]["wf"] < 10.0 for i in lat_idx], dtype=bool)
            trot = ((air[:, 0] == air[:, 3]) & (air[:, 1] == air[:, 2]) & (air[:, 0] != air[:, 1]))
            out["lat_trot_pct"] = round(100.0 * float(trot.mean()), 1)
            out["lat_mean_vy"] = round(float(np.mean([recs[i]["vy"] for i in lat_idx])), 2)
    return out


def record_clip(sess1, tag1: str, sess2, tag2: str, title: str, terrain: str, cmd_fn, duration_s: float, step_h: float, cam_cfg):
    t0 = time.time()
    xml = build_dual_scene(terrain=terrain, step_h=step_h)
    model = mujoco.MjModel.from_xml_string(xml)
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        model.geom_friction[gid, 0] = 0.01 if name.startswith(("ground_", "step_", "top_")) else 0.85

    data = mujoco.MjData(model)
    r1 = RobotHandle(model, "r1_", sess1, LANE_Y_R1, 0)
    r2 = RobotHandle(model, "r2_", sess2, LANE_Y_R2, 16)
    ground_z = 10 * step_h if terrain == "stairs_down" else 0.0
    z0_1 = r1.reset(model, data, ground_z)
    z0_2 = r2.reset(model, data, ground_z)
    z0 = 0.5 * (z0_1 + z0_2)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    cam_az, cam_el, cam_dist = cam_cfg
    renderer = mujoco.Renderer(model, height=H, width=W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = cam_az
    cam.elevation = cam_el
    cam.distance = cam_dist
    look = np.array([0.2, 0.0, z0 - 0.08], dtype=np.float64)

    frames, recs1, recs2, cmds = [], [], [], []
    ema_vx1, ema_vx2 = 0.0, 0.0
    n_steps = int(duration_s / 0.02)

    for k in range(n_steps):
        t = k * 0.02
        cvec, phase_txt = cmd_fn(t)
        cmd = np.array(cvec, dtype=np.float64)
        cmds.append(tuple(float(v) for v in cvec))
        tgt1 = r1.compute_target(data, cmd)
        tgt2 = r2.compute_target(data, cmd)
        for _ in range(4):
            r1.apply_pd(data, tgt1)
            r2.apply_pd(data, tgt2)
            mujoco.mj_step(model, data)

        s1 = r1.telemetry(model, data)
        s2 = r2.telemetry(model, data)
        recs1.append(s1)
        recs2.append(s2)
        ema_vx1 = 0.78 * ema_vx1 + 0.22 * s1["vx"]
        ema_vx2 = 0.78 * ema_vx2 + 0.22 * s2["vx"]

        mid_x = 0.5 * (s1["x"] + s2["x"])
        mid_y = 0.5 * ((s1["dy"] + LANE_Y_R1) + (s2["dy"] + LANE_Y_R2)) * 0.45
        mid_z = 0.5 * (s1["z"] + s2["z"]) - 0.08
        look = 0.86 * look + 0.14 * np.array([mid_x, mid_y, mid_z])

        if k % RENDER_EVERY != 0:
            continue
        cam.lookat[:] = look
        renderer.update_scene(data, camera=cam)
        rgb = renderer.render()

        if terrain == "flat_yaw":
            l1 = 100.0 * max(0.0, float(s1["foot_z"].max()))
            l2 = 100.0 * max(0.0, float(s2["foot_z"].max()))
            a1 = int((s1["wf"] < 10.0).sum())
            a2 = int((s2["wf"] < 10.0).sum())
            r1_txt = f"{tag1:13s} wz={s1['wz']:+.2f}  倾角 {s1['roll']:+4.1f}°  抬轮 {l1:4.1f}cm  离地 {a1}轮"
            r2_txt = f"{tag2:13s} wz={s2['wz']:+.2f}  倾角 {s2['roll']:+4.1f}°  抬轮 {l2:4.1f}cm  离地 {a2}轮"
        elif terrain == "flat_roll_lat":
            g1 = int((s1["wf"] >= 10.0).sum())
            g2 = int((s2["wf"] >= 10.0).sum())
            r1_txt = f"{tag1:13s} vx={ema_vx1:+.2f} vy={s1['vy']:+.2f}  倾角 {s1['roll']:+4.1f}°  着地 {g1}轮"
            r2_txt = f"{tag2:13s} vx={ema_vx2:+.2f} vy={s2['vy']:+.2f}  倾角 {s2['roll']:+4.1f}°  着地 {g2}轮"
        else:
            r1_txt = f"{tag1:13s} vx={ema_vx1:+.2f} m/s  进距 {s1['x']:4.2f}m  偏航 {s1['yaw']:+5.1f}°  侧偏 {s1['dy']:+.2f}m"
            r2_txt = f"{tag2:13s} vx={ema_vx2:+.2f} m/s  进距 {s2['x']:4.2f}m  偏航 {s2['yaw']:+5.1f}°  侧偏 {s2['dy']:+.2f}m"

        frames.append(draw_hud(rgb, title, phase_txt, r1_txt, r2_txt))

    renderer.close()
    sum1 = summarize_robot(tag1, recs1, terrain, step_h, cmds)
    sum2 = summarize_robot(tag2, recs2, terrain, step_h, cmds)
    print(f"[{time.time() - t0:4.1f}s] {title}\n  R1: {sum1}\n  R2: {sum2}", flush=True)
    return frames, dict(title=title, terrain=terrain, r1=sum1, r2=sum2)


def main():
    if len(sys.argv) < 6:
        raise SystemExit(
            "Usage: render_realistic_9terrain_elbow.py <r1.onnx> <r1_label> <r2.onnx> <r2_label> <out_stem>"
        )
    model_r1 = Path(sys.argv[1])
    tag_r1 = sys.argv[2]
    model_r2 = Path(sys.argv[3])
    tag_r2 = sys.argv[4]
    out_stem = sys.argv[5]

    out_dir = Path(r"d:\DOSO\reinfore\videos")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / f"{out_stem}.mp4"
    out_sheet = out_dir / f"{out_stem}_keyframes.png"
    out_json = out_dir / f"{out_stem}_metrics.json"

    sess1 = ort.InferenceSession(str(model_r1), providers=["CPUExecutionProvider"])
    sess2 = ort.InferenceSession(str(model_r2), providers=["CPUExecutionProvider"])

    clips = [
        (
            "1/9 18 cm 实景楼梯上行 (0.80 m/s)",
            "stairs_up",
            lambda t: (([0, 0, 0], "起步") if t < 0.3 else ([0.80, 0, 0], "指令 vx=+0.80")),
            6.2, 0.18, (22.0, -31.0, 4.35), 0.62,
        ),
        (
            "2/9 22 cm 陡梯盲爬上行 (0.80 m/s)",
            "stairs_up",
            lambda t: (([0, 0, 0], "起步") if t < 0.3 else ([0.80, 0, 0], "指令 vx=+0.80")),
            6.2, 0.22, (22.0, -32.0, 4.45), 0.58,
        ),
        (
            "3/9 22 cm 实景楼梯下楼 (0.80 m/s)",
            "stairs_down",
            lambda t: (([0, 0, 0], "顶台起步") if t < 0.35 else ([0.80, 0, 0], "指令 vx=+0.80")),
            5.6, 0.22, (158.0, -28.0, 4.35), 0.58,
        ),
        (
            "4/9 28° 陡坡 + 14° 横坡侧倾 + 下坡",
            "slope_crossfall",
            lambda t: (([0, 0, 0], "起步") if t < 0.3 else ([1.05, 0, 0], "指令 vx=+1.05")),
            6.8, 0.0, (38.0, -24.0, 4.75), 0.60,
        ),
        (
            "5/9 减速带 + 14 cm 排水沟缝 + 石坎路",
            "campus_road",
            lambda t: (([0, 0, 0], "起步") if t < 0.3 else ([1.20, 0, 0], "指令 vx=+1.20")),
            6.2, 0.0, (40.0, -24.0, 4.45), 0.56,
        ),
        (
            "6/9 错落花坛石阶 + 碎石凸块路",
            "offset_pavers",
            lambda t: (([0, 0, 0], "起步") if t < 0.3 else ([0.85, 0, 0], "指令 vx=+0.85")),
            6.4, 0.0, (32.0, -28.0, 4.35), 0.62,
        ),
        (
            "7/9 20 cm 城市路缘上台 + 下台急停",
            "curb_terrace",
            lambda t: (
                ([0, 0, 0], "起步") if t < 0.3 else
                ([0.90, 0, 0], "20cm 路缘上台") if t < 2.8 else
                ([1.05, 0, 0], "20cm 路缘下台") if t < 4.9 else
                ([0.0, 0, 0], "落地急停")
            ),
            6.0, 0.0, (44.0, -23.0, 4.45), 0.65,
        ),
        (
            "8/9 平地 S 弯 + 原地自转特写 (±1.2)",
            "flat_yaw",
            lambda t: (
                ([0, 0, 0], "站稳") if t < 0.3 else
                ([0.60, 0, +0.8], "左弧 S 弯") if t < 1.6 else
                ([0.60, 0, -0.8], "右弧 S 弯") if t < 2.9 else
                ([0.0, 0, +1.2], "原地左转 +1.2") if t < 4.4 else
                ([0.0, 0, -1.2], "原地右转 -1.2")
            ),
            5.8, 0.0, (128.0, -16.0, 3.35), 0.72,
        ),
        (
            "9/9 平地四轮直行 + 横移 + 急停",
            "flat_roll_lat",
            lambda t: (
                ([0, 0, 0], "站稳") if t < 0.3 else
                ([1.00, 0, 0], "直行滚行 vx=1.0") if t < 2.5 else
                ([0.0, +0.50, 0], "横向平移 vy=+0.5") if t < 4.6 else
                ([0.0, 0, 0], "急停稳态")
            ),
            5.6, 0.0, (124.0, -18.0, 3.65), 0.62,
        ),
    ]

    all_frames, thumbs, metrics = [], [], []
    for title, terr, cfn, dur, sh, cam_cfg, thumb_frac in clips:
        frs, met = record_clip(sess1, tag_r1, sess2, tag_r2, title, terr, cfn, dur, sh, cam_cfg)
        all_frames.extend(frs)
        thumbs.append(frs[min(len(frs) - 1, int(len(frs) * thumb_frac))])
        metrics.append(met)

    writer = imageio.get_writer(str(out_mp4), fps=FPS, codec="libx264", quality=8, macro_block_size=16)
    for fr in all_frames:
        writer.append_data(fr)
    writer.close()

    # 3x3 high-res keyframe contact sheet (1440 x 816)
    tw, th = 480, 272
    sheet = Image.new("RGB", (tw * 3, th * 3), (16, 18, 22))
    for i, fr in enumerate(thumbs[:9]):
        im = Image.fromarray(fr).resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(im, ((i % 3) * tw, (i // 3) * th))
    sheet.save(out_sheet)
    out_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"SAVED VIDEO: {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB, {len(all_frames) / FPS:.1f}s)")
    print(f"SAVED SHEET: {out_sheet}")
    print(f"SAVED JSON:  {out_json}")


if __name__ == "__main__":
    main()
