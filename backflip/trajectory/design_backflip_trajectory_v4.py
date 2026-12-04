"""Hardware-feasible V4 trajectory optimizer and physics auditor for Thunder V5 standing backflip.

V4 improvements over V2:
- Compact apex ceiling (0.715..0.775 m) to reduce landing impact energy.
- Lower joint angular velocity soft/hard ceilings (<= 11.8 rad/s takeoff/flight, <= 10.8 rad/s landing).
- Wide front-rear wheel-rim clearance throughout flight (>= 65 mm) and landing (>= 100 mm).
- Flatter touchdown pitch (-326..-344 deg) + capped calf fold (<= 2.65 rad) + soft landing GRF (<= 2.75 BW).
- Extended 3.00 s duration for gentle stand-up recovery.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

OUT_DIR = Path(__file__).resolve().parent
_XML_CANDIDATES = (
    OUT_DIR / "assets" / "thunder_v5.xml",
    OUT_DIR.parent / "supermimic" / "src" / "supermimic" / "assets" / "thunder_v5" / "thunder_v5.xml",
)
XML_PATH = next((p for p in _XML_CANDIDATES if p.exists()), _XML_CANDIDATES[-1])

POSE = {
    "fr_hip_joint": -0.12,
    "fr_thigh_joint": -0.93,
    "fr_calf_joint": 1.96,
    "fr_foot_joint": 0.0,
    "fl_hip_joint": 0.12,
    "fl_thigh_joint": 0.93,
    "fl_calf_joint": -1.96,
    "fl_foot_joint": 0.0,
    "rr_hip_joint": 0.12,
    "rr_thigh_joint": 0.93,
    "rr_calf_joint": -1.96,
    "rr_foot_joint": 0.0,
    "rl_hip_joint": -0.12,
    "rl_thigh_joint": -0.93,
    "rl_calf_joint": 1.96,
    "rl_foot_joint": 0.0,
}

GRAVITY = 9.81
MAX_LEG_TORQUE = 120.0
MAX_LEG_VEL = 17.48
MAX_WHEEL_TORQUE = 17.0
WHEEL_RADIUS = 0.100
WHEEL_DIAMETER = 0.200
FRICTION_MU = 0.75


def quintic(s: float) -> tuple[float, float, float]:
  s = float(np.clip(s, 0.0, 1.0))
  h = s * s * s * (10.0 + s * (-15.0 + 6.0 * s))
  dh = 30.0 * s * s * (1.0 - s) * (1.0 - s)
  ddh = 60.0 * s * (1.0 - s) * (1.0 - 2.0 * s)
  return h, dh, ddh


def pitch_quat_wxyz(theta: float) -> np.ndarray:
  return np.array([math.cos(0.5 * theta), 0.0, math.sin(0.5 * theta), 0.0], dtype=np.float64)


class ThunderModelHelper:
  def __init__(self, xml_path: Path) -> None:
    self.model = mujoco.MjModel.from_xml_path(str(xml_path))
    self.data = mujoco.MjData(self.model)
    self.total_mass = float(self.model.body_mass.sum())

    self.joint_names: list[str] = []
    self.qadr: dict[str, int] = {}
    self.vadr: dict[str, int] = {}
    self.soft_limits: dict[str, tuple[float, float]] = {}
    self.hard_limits: dict[str, tuple[float, float]] = {}

    for jid in range(self.model.njnt):
      if self.model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
        continue
      name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
      self.joint_names.append(name)
      self.qadr[name] = int(self.model.jnt_qposadr[jid])
      self.vadr[name] = int(self.model.jnt_dofadr[jid])
      lo, hi = float(self.model.jnt_range[jid, 0]), float(self.model.jnt_range[jid, 1])
      self.hard_limits[name] = (lo, hi)
      mid, half = 0.5 * (lo + hi), 0.45 * (hi - lo)
      self.soft_limits[name] = (mid - half, mid + half)

    self.wheel_gids = {leg: self.model.geom(f"{leg}_foot_collision").id for leg in ("fr", "fl", "rr", "rl")}
    self.wheel_bids = {leg: int(self.model.geom_bodyid[gid]) for leg, gid in self.wheel_gids.items()}
    self.nonwheel_col_gids = [
        gid for gid in range(self.model.ngeom)
        if self.model.geom_group[gid] == 3 and gid not in set(self.wheel_gids.values())
    ]
    self.torso_col_gids = [
        gid for gid in self.nonwheel_col_gids
        if not any(
            part in (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[gid])) or "").lower()
            for part in ("calf", "thigh", "foot")
        )
    ]
    if not self.torso_col_gids:
      self.torso_col_gids = [gid for gid in self.nonwheel_col_gids if int(self.model.geom_bodyid[gid]) == 1]
    self.torso_col_gid_set = set(self.torso_col_gids)
    self.leg_indices = [i for i, jn in enumerate(self.joint_names) if not jn.endswith("_foot_joint")]
    self.wheel_indices = [i for i, jn in enumerate(self.joint_names) if jn.endswith("_foot_joint")]

  def sym_dict(
      self,
      hip: float,
      f_th: float,
      f_ca: float,
      r_th: float,
      r_ca: float,
      f_wheel: float = 0.0,
      r_wheel: float = 0.0,
  ) -> dict[str, float]:
    return {
        "fr_hip_joint": -hip, "fr_thigh_joint": f_th, "fr_calf_joint": f_ca, "fr_foot_joint": f_wheel,
        "fl_hip_joint": hip, "fl_thigh_joint": -f_th, "fl_calf_joint": -f_ca, "fl_foot_joint": -f_wheel,
        "rr_hip_joint": hip, "rr_thigh_joint": r_th, "rr_calf_joint": r_ca, "rr_foot_joint": r_wheel,
        "rl_hip_joint": -hip, "rl_thigh_joint": -r_th, "rl_calf_joint": -r_ca, "rl_foot_joint": -r_wheel,
    }

  def wheel_rim_drop(self, leg: str) -> float:
    gid = self.wheel_gids[leg]
    u_z = float(self.data.geom_xmat[gid].reshape(3, 3)[2, 2])
    r_cyl, half_len = float(self.model.geom_size[gid, 0]), float(self.model.geom_size[gid, 1])
    return r_cyl * math.sqrt(max(0.0, 1.0 - u_z * u_z)) + half_len * abs(u_z)

  def wheel_bottom_z(self, leg: str) -> float:
    gid = self.wheel_gids[leg]
    return float(self.data.geom_xpos[gid, 2] - self.wheel_rim_drop(leg))

  def wheel_rim_gap(self) -> float:
    d_r = float(np.linalg.norm(self.data.geom_xpos[self.wheel_gids["fr"]] - self.data.geom_xpos[self.wheel_gids["rr"]])) - WHEEL_DIAMETER
    d_l = float(np.linalg.norm(self.data.geom_xpos[self.wheel_gids["fl"]] - self.data.geom_xpos[self.wheel_gids["rl"]])) - WHEEL_DIAMETER
    return min(d_r, d_l)

  def compute_clearances(self) -> tuple[float, float, float]:
    """Return (min_nonwheel_z, min_torso_lidar_z, max_self_penetration) at current data state."""
    m, d = self.model, self.data
    min_nw, min_torso = 99.0, 99.0
    for gid in self.nonwheel_col_gids:
      gp = d.geom_xpos[gid]
      R = d.geom_xmat[gid].reshape(3, 3)
      sz = m.geom_size[gid]
      if m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
        drop = abs(R[2, 0]) * sz[0] + abs(R[2, 1]) * sz[1] + abs(R[2, 2]) * sz[2]
      else:
        u_z = R[2, 2]
        drop = sz[0] * math.sqrt(max(0.0, 1.0 - u_z * u_z)) + sz[1] * abs(u_z)
      bot_z = float(gp[2] - drop)
      min_nw = min(min_nw, bot_z)
      if gid in self.torso_col_gid_set:
        min_torso = min(min_torso, bot_z)
    if min_torso >= 90.0:
      min_torso = min_nw
    max_pen = max((float(-d.contact[ci].dist) for ci in range(d.ncon)), default=0.0)
    return min_nw, min_torso, max(0.0, max_pen)


TAU_C = 0.0050
SOLIMP = [0.90, 0.95, 0.001, 0.5, 2.0]
MU_G = 0.68
KP_HIP = 2000.0
KD_HIP = 45.0
TOTAL_DUR_S = 3.00

FTH_S = POSE["fr_thigh_joint"]
FCA_S = POSE["fr_calf_joint"]
RTH_S = POSE["rr_thigh_joint"]
RCA_S = POSE["rr_calf_joint"]

T_NOM_A = np.linspace(0.22, 1.10, 25)
TAKEOFF_NOM_TBL = np.array([
    [-0.93, 1.96, 0.93, -1.96, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-0.8559, 2.0046, 0.9602, -1.9125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-0.7408, 2.0739, 1.0071, -1.8386, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-0.6689, 2.0135, 0.9453, -1.793, -2.6656, 1.5702, 0.3695, 0.3801, -0.0567, -0.299, 0.0172, 0.0784],
    [-0.515, 1.8879, 0.7809, -1.724, -5.0119, 5.465, 2.7349, 3.9271, -0.5788, -3.2485, 0.3062, 0.4701],
    [-0.346, 1.7089, 0.5691, -1.593, -6.6727, 9.2508, 1.4745, 11.6141, -2.7188, -12.5001, 0.1694, 0.0547],
    [-0.2109, 1.4845, 0.3539, -1.3814, -6.3238, 11.5926, -10.6038, 19.0326, -11.5816, -19.3355, -1.1512, -2.8657],
    [-0.1088, 1.2558, 0.1538, -1.1676, -5.3249, 11.4077, -27.294, 22.3967, -22.3327, -25.1079, -3.6444, -6.232],
    [-0.0259, 1.063, -0.0127, -1.0655, -4.0737, 9.8179, -38.6242, 18.1433, -17.451, -35.6679, -5.3454, -9.4177],
    [0.0396, 0.9223, -0.1161, -1.109, -3.4768, 10.2613, -40.5543, 13.5847, -6.6267, -40.9308, -5.7563, -11.9349],
    [0.0866, 0.839, -0.1684, -1.2859, -3.3175, 7.8334, -38.5099, 10.1957, -7.8505, -19.1486, -5.8496, -7.4219],
    [0.1194, 0.8344, -0.2261, -1.5166, -4.0382, 5.562, -30.9782, 14.7207, 11.9961, -2.7347, -5.119, -4.4699],
    [0.1045, 0.964, -0.2464, -1.7376, -4.8195, 6.0852, -23.0578, 26.4332, 57.9028, 6.4899, -2.2506, -4.694],
    [-0.001, 1.2856, -0.1424, -1.9499, -3.3008, 4.11, -9.3806, 18.8434, 85.2012, 39.5925, 1.19, 3.7235],
    [-0.1433, 1.7248, 0.0521, -2.0639, -0.1369, 2.8506, 18.9157, -7.0124, 99.6337, 51.1739, 1.8031, 9.6641],
    [-0.2217, 2.1118, 0.2223, -1.9792, 3.2598, 0.9918, 13.2277, -11.6854, 108.7119, 48.3079, 0.148, 8.037],
    [-0.2903, 2.3739, 0.3144, -1.738, 6.2937, 1.2612, -0.6371, -10.4687, 113.841, 53.0188, -0.4651, 10.5501],
    [-0.4214, 2.5133, 0.3452, -1.393, 4.459, 1.8179, -11.5381, -10.9061, 113.5495, 52.6265, -1.3086, 11.0313],
    [-0.6875, 2.498, 0.4571, -1.0633, 1.0126, 2.7501, -20.1096, -13.2662, 100.4439, 44.1673, -1.2372, 9.8104],
    [-1.1439, 2.2925, 0.7663, -0.9093, -3.1072, 5.0664, -12.8295, -14.2828, 89.332, 23.9194, -0.9664, 5.9081],
    [-1.6418, 1.9393, 1.2366, -0.9601, -2.5959, 10.0509, 4.4443, -10.8956, 86.7676, 12.7033, 0.3292, 5.1174],
    [-1.862, 1.5662, 1.6312, -1.0408, 0.4882, 12.1481, 56.5903, 3.6973, 16.6666, -3.6504, 0.3768, 0.8737],
    [-1.5842, 1.2568, 1.6259, -0.9113, -4.2026, 1.1752, 88.7644, 16.9524, -67.1297, -16.4167, -0.1956, -4.1457],
    [-0.9737, 1.0834, 1.2136, -0.685, -10.5121, -4.2879, 56.0045, 13.1536, -60.4748, -3.502, 1.4122, -1.193],
    [-0.3288, 1.0697, 0.679, -0.6663, -6.6441, 7.2271, 24.8614, 3.471, -34.2749, 6.7503, 2.0637, -0.3031],
], dtype=np.float64)
SPL_NOM_A = [CubicSpline(T_NOM_A, TAKEOFF_NOM_TBL[:, c], bc_type="clamped") for c in range(12)]

NK_A = 8
KT_A = np.linspace(0.26, 1.06, NK_A)
NF_A = 5
TF_A = np.linspace(0.46, 1.06, NF_A)
NDIM_A = 6 * NK_A + 4 * NF_A + 2

NK_B = 6
S_B = np.linspace(0.0, 1.0, NK_B)
NDIM_B = 4 * NK_B + 3

KT_C = np.array([0.00, 0.07, 0.16, 0.30, 0.50, 0.78, 1.16], dtype=np.float64)
NK_C = len(KT_C)
NDIM_C = 6 * NK_C + 3

WARM_SEED_XA = np.array([
    -0.23743607491967034, -0.21358913360525741, -0.06982406629008298, -0.02496472979015634,
    -0.06687053544686505, -0.04460987989213756, -0.01453527207370415, -0.20959391959129867,
    -0.1869617784401364, 0.045187867365564564, 0.031848667602718705, -0.375667717326255,
    -0.2971572262179707, -0.17967350440218546, 0.1533498743189013, 0.05084995589688555,
    -0.08727959024774525, -0.0028403446883258085, 0.1593694759567662, 0.010337344013118074,
    -0.11053251747437316, 0.11709782015471468, -0.1907365913108178, -0.04987462436323155,
    0.14424296257365724, -0.09783567913202894, -0.4278787719212251, 0.06147681578191896,
    0.09572551342240379, 0.07739986371466141, -0.047423718991876654, 0.034039652225917684,
    -2.809150054126747, 0.6119117562985499, 0.9039208554567357, 6.595456180008796,
    -0.2751845966498574, -0.24471195193788375, -0.6007530399851854, -0.7049607755725097,
    3.0315939108865058, 0.7448401169092822, 0.8788329282524302, 1.4308569699760385,
    0.19339535485018816, -0.45614311312099576, 0.660734751235799, 4.325254114528736,
    -6.309918376587757, 23.730209219206525, -3.8126465329380967, 1.8362089790609324,
    5.040844738830273, 2.1028170155789185, 19.455794268396406, 8.52275180285968,
    18.971914462546017, 1.782917525180198, 0.6176550481207373, 20.277149404726003,
    2.972517252859872, 2.479824951548699, -5.871465813125485, -18.163640546375994,
    -11.349974654783718, 3.0646436583375287, 21.58723789957762, -18.4240345283696,
    0.005948480296464455, 0.0260867150452136,
], dtype=np.float64)

WARM_SEED_XB = np.array([
    -0.024624659754092552, -0.053944479402210005, -0.026215769347194558, 0.08766957463857539,
    0.11960133284811837, 0.34914569134587403, 0.2461507063344673, -0.23397720675658937,
    0.5603522621940961, -0.1508342153648012, -0.0067978553248895165, 0.03173541974256312,
    0.19888639945917036, -0.2610239887890962, -0.07265131644442807, -0.2810300177227599,
    -0.004811985730809674, -0.03088616396329543, -0.01081696146222124, 0.48047707330229017,
    0.5627919406770451, 0.12586473030356832, -0.11104687085820766, 0.28139363277968577,
    0.040673487339738405, 1.40606337635938, 6.907328873726226,
], dtype=np.float64)

WARM_SEED_XC = np.array([
    0.1931845123372538, 0.05170566075220967, -0.3139234757604577, -0.06209171003564763,
    0.368959517007716, 0.4440538827626651, -0.017583166804785527, -0.292147867188584,
    -0.1466466251559883, 0.32295223052163746, 0.11320577879838051, -0.11273574768402626,
    0.16271613758016296, 0.2070858124256927, 0.2915483721145219, -0.13111623085891916,
    -0.009597344564720948, 0.1607723998387846, -0.04838649200799129, 0.042638403791425604,
    -0.0006567132777582528, -0.5350195533700379, 0.14912980763774908, 0.22883384356617686,
    0.02046607830680958, 0.1076840007056647, -0.04475647918585253, -0.12630526227971736,
    1.2587103460956732, 0.2671759240236312, 0.6480480917263706, 3.0560128936122717,
    -0.013939322282961963, 2.606590812816295, 2.8322136094462347, 0.47958612603223405,
    -0.5613534130157389, -0.8704203842196636, -1.202732612189787, -3.4473278875372877,
    2.201240439006912, 3.08344496667874, 15.831942473517381, -6.909090182407434,
    0.07500734498941206,
], dtype=np.float64)


_M: mujoco.MjModel | None = None
_D: mujoco.MjData | None = None
_M_CLR: mujoco.MjModel | None = None
_D_CLR: mujoco.MjData | None = None
_H: ThunderModelHelper | None = None
_JMAP: list[tuple[int, int, str]] = []
_PLANE_GID = -1
_WHEEL_GIDS: dict[str, int] = {}
_GID_TO_LEG: dict[int, str] = {}
_NONWHEEL_GIDS: list[int] = []
_TORSO_GIDS: set[int] = set()
_LEG_J: list[int] = []
_BASE_Z0 = 0.0
_Z_EQ = 0.0

_STATE_LO = None
_STATE_PRE = None
_REC_AB = None
_I_LO = 0
_Q_TD_NOM = None


def make_sym_planar_model() -> mujoco.MjModel:
  """Compile a symmetric planar RK4+Newton generator model from Thunder V5 MJCF."""
  spec = mujoco.MjSpec.from_file(str(XML_PATH))
  spec.option.timestep = 0.002
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_RK4
  spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
  spec.option.tolerance = 1e-11
  spec.option.iterations = 80
  bb = spec.worldbody.bodies[0]
  spec.delete(bb.joints[0])
  bb.ipos = [bb.ipos[0], 0.0, bb.ipos[2]]
  bodies_by_low: dict[str, object] = {}

  def _walk(body_obj) -> None:
    bodies_by_low[body_obj.name.lower()] = body_obj
    for ch in body_obj.bodies:
      _walk(ch)

  _walk(bb)
  for part in ("hip", "thigh", "calf", "foot"):
    for r_leg, l_leg in (("fr", "fl"), ("rr", "rl")):
      br = bodies_by_low.get(f"{r_leg}_{part}_link")
      bl = bodies_by_low.get(f"{l_leg}_{part}_link")
      if br is not None and bl is not None:
        px = 0.5 * (br.pos[0] + bl.pos[0])
        py = 0.5 * (abs(br.pos[1]) + abs(bl.pos[1]))
        pz = 0.5 * (br.pos[2] + bl.pos[2])
        br.pos = [px, -py, pz]
        bl.pos = [px, +py, pz]
        ix = 0.5 * (br.ipos[0] + bl.ipos[0])
        iy = 0.5 * (abs(br.ipos[1]) + abs(bl.ipos[1]))
        iz = 0.5 * (br.ipos[2] + bl.ipos[2])
        br.ipos = [ix, -iy, iz]
        bl.ipos = [ix, +iy, iz]
        br.mass = bl.mass = 0.5 * (br.mass + bl.mass)

  for nm, tp, ax in (
      ("planar_x", mujoco.mjtJoint.mjJNT_SLIDE, [1, 0, 0]),
      ("planar_z", mujoco.mjtJoint.mjJNT_SLIDE, [0, 0, 1]),
      ("planar_pitch", mujoco.mjtJoint.mjJNT_HINGE, [0, 1, 0]),
  ):
    j = bb.add_joint()
    j.name = nm
    j.type = tp
    j.axis = ax

  g = spec.worldbody.add_geom()
  g.name = "ground"
  g.type = mujoco.mjtGeom.mjGEOM_PLANE
  g.size = [20.0, 20.0, 0.1]
  g.friction = [MU_G, 0.005, 0.0001]
  g.condim = 3
  g.priority = 2
  g.contype = 1
  g.conaffinity = 1
  return spec.compile()


def _wheel_rim_gap_planar(d: mujoco.MjData) -> float:
  d_r = float(np.linalg.norm(d.geom_xpos[_WHEEL_GIDS["fr"]] - d.geom_xpos[_WHEEL_GIDS["rr"]])) - WHEEL_DIAMETER
  d_l = float(np.linalg.norm(d.geom_xpos[_WHEEL_GIDS["fl"]] - d.geom_xpos[_WHEEL_GIDS["rl"]])) - WHEEL_DIAMETER
  return min(d_r, d_l)


def _scan_contacts(m: mujoco.MjModel, d: mujoco.MjData) -> tuple[float, bool, bool, bool, float, float, float]:
  grf_z = 0.0
  nonw_hit = False
  pen = 0.0
  wf = {"fr": [0.0, 0.0, 0.0], "fl": [0.0, 0.0, 0.0], "rr": [0.0, 0.0, 0.0], "rl": [0.0, 0.0, 0.0]}
  for ci in range(d.ncon):
    con = d.contact[ci]
    g1, g2 = int(con.geom1), int(con.geom2)
    if g1 == _PLANE_GID or g2 == _PLANE_GID:
      other = g2 if g1 == _PLANE_GID else g1
      cf = np.zeros(6)
      mujoco.mj_contactForce(m, d, ci, cf)
      if cf[0] > 1e-3:
        fw = con.frame.reshape(3, 3).T @ cf[:3]
        if g2 == _PLANE_GID:
          fw = -fw
        grf_z += abs(float(cf[0]))
        leg = _GID_TO_LEG.get(other)
        if leg is not None:
          wf[leg][0] += float(fw[0])
          wf[leg][1] += float(fw[1])
          wf[leg][2] += float(cf[0])
        else:
          nonw_hit = True
    else:
      pen = max(pen, float(-con.dist))
  fr_h = wf["fr"][2] > 1e-3
  fl_h = wf["fl"][2] > 1e-3
  rr_h = wf["rr"][2] > 1e-3
  rl_h = wf["rl"][2] > 1e-3
  max_fx = max(abs(wf[leg][0]) for leg in wf)
  max_fy = max(abs(wf[leg][1]) for leg in wf)
  return grf_z, (fr_h or fl_h), (rr_h or rl_h), nonw_hit, pen, max_fx, max_fy


def _geom_clearances(m: mujoco.MjModel, d: mujoco.MjData) -> tuple[float, float, float, float, float, float]:
  nw_k = tr_k = 99.0
  for gid in _NONWHEEL_GIDS:
    gp = d.geom_xpos[gid]
    R = d.geom_xmat[gid].reshape(3, 3)
    sz = m.geom_size[gid]
    if m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
      drop = abs(R[2, 0]) * sz[0] + abs(R[2, 1]) * sz[1] + abs(R[2, 2]) * sz[2]
    else:
      drop = sz[0] * math.sqrt(max(0.0, 1.0 - R[2, 2] ** 2)) + sz[1] * abs(R[2, 2])
    bz = float(gp[2] - drop)
    if bz < nw_k:
      nw_k = bz
    if gid in _TORSO_GIDS and bz < tr_k:
      tr_k = bz
  wz_min = wz_f = wz_r = 99.0
  for side, gid in _WHEEL_GIDS.items():
    uz = float(d.geom_xmat[gid].reshape(3, 3)[2, 2])
    sz = m.geom_size[gid]
    wz = float(d.geom_xpos[gid, 2] - (sz[0] * math.sqrt(max(0.0, 1.0 - uz * uz)) + sz[1] * abs(uz)))
    if wz < wz_min:
      wz_min = wz
    if side in ("fr", "fl"):
      wz_f = min(wz_f, wz)
    else:
      wz_r = min(wz_r, wz)
  soft_v = 0.0
  assert _H is not None
  for ji in _LEG_J:
    qa, _, jn = _JMAP[ji]
    slo, shi = _H.soft_limits[jn]
    qv = float(d.qpos[qa])
    if qv < slo:
      soft_v = max(soft_v, slo - qv)
    if qv > shi:
      soft_v = max(soft_v, qv - shi)
  return nw_k, tr_k, wz_min, wz_f, wz_r, soft_v


def _min_self_dist(d_src: mujoco.MjData) -> float:
  """Minimum pairwise robot self-clearance distance in meters (capped at 25 mm)."""
  assert _M_CLR is not None and _D_CLR is not None
  _D_CLR.qpos[:] = d_src.qpos
  mujoco.mj_kinematics(_M_CLR, _D_CLR)
  mujoco.mj_collision(_M_CLR, _D_CLR)
  if _D_CLR.ncon == 0:
    return 0.025
  return min(float(_D_CLR.contact[ci].dist) for ci in range(_D_CLR.ncon))


def _max_abs_leg_q(d_src: mujoco.MjData) -> float:
  m_q = 0.0
  for ji in _LEG_J:
    qa, _, _ = _JMAP[ji]
    v = abs(float(d_src.qpos[qa]))
    if v > m_q:
      m_q = v
  return m_q


def _apply_pd(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    hip_d: float,
    dhip_d: float,
    fth_d: float,
    dfth_d: float,
    fca_d: float,
    dfca_d: float,
    rth_d: float,
    drth_d: float,
    rca_d: float,
    drca_d: float,
    fwv_d: float,
    rwv_d: float,
    tff_v: tuple[float, ...] = (0.0,) * 6,
    *,
    kp_l: float,
    kd_l: float,
    dq_soft: float,
    t_cap: float,
    dq_cap: float,
    p_cap: float,
    dq_brake_gain: float = 28.0,
) -> tuple[np.ndarray, float]:
  """Apply DC-motor-bounded PD + optional feedforward control on planar model."""
  assert _H is not None
  qd = _H.sym_dict(hip_d, fth_d, fca_d, rth_d, rca_d, 0.0, 0.0)
  dqd = _H.sym_dict(dhip_d, dfth_d, dfca_d, drth_d, drca_d, fwv_d, rwv_d)
  tff = _H.sym_dict(0.0, *tff_v)
  d.qfrc_applied[:] = 0.0
  tau_step = np.zeros(16, dtype=np.float64)
  max_dq = 0.0
  for ji, (qa, va, jn) in enumerate(_JMAP):
    qv, dqv = float(d.qpos[qa]), float(d.qvel[va])
    if jn.endswith("_foot_joint"):
      tc = float(np.clip(tff[jn] + 2.6 * (dqd[jn] - dqv), -13.2, 13.2))
    elif jn.endswith("_hip_joint"):
      tc = KP_HIP * (qd[jn] - qv) + KD_HIP * (dqd[jn] - dqv)
      sgn = 1.0 if tc >= 0.0 else -1.0
      tlim = min(max(0.0, min(t_cap, t_cap * (1.0 - sgn * dqv / dq_cap))), p_cap / max(abs(dqv), 1.0))
      tc = float(np.clip(tc, -tlim, tlim))
    else:
      tc = tff[jn] + kp_l * (qd[jn] - qv) + kd_l * (dqd[jn] - dqv)
      if abs(dqv) > dq_soft:
        tc -= dq_brake_gain * (dqv - math.copysign(dq_soft, dqv))
      sgn = 1.0 if tc >= 0.0 else -1.0
      dc_lim = max(0.0, min(t_cap, t_cap * (1.0 - sgn * dqv / dq_cap)))
      tlim = min(dc_lim, p_cap / max(abs(dqv), 1.0))
      tc = float(np.clip(tc, -tlim, tlim))
      if abs(dqv) > max_dq:
        max_dq = abs(dqv)
    d.qfrc_applied[va] = tc
    tau_step[ji] = tc
  return tau_step, max_dq


def _new_rec() -> dict[str, list]:
  return {
      k: []
      for k in (
          "times", "root_pos", "root_quat", "rlv", "rav", "rla", "raa",
          "jpos", "jvel", "jacc", "tau_sim", "grf_z", "contact_f", "contact_r", "theta",
      )
  }


def _record_frame(rec: dict[str, list], t: float, d: mujoco.MjData, tau_step: np.ndarray, grf_z: float, cf_hit: bool, cr_hit: bool) -> None:
  pit = float(d.qpos[2])
  rec["times"].append(t)
  rec["root_pos"].append(d.xpos[1].tolist())
  rec["root_quat"].append(pitch_quat_wxyz(pit).tolist())
  rec["rlv"].append([float(d.qvel[0]), 0.0, float(d.qvel[1])])
  rec["rav"].append([0.0, float(d.qvel[2]), 0.0])
  rec["rla"].append([float(d.qacc[0]), 0.0, float(d.qacc[1])])
  rec["raa"].append([0.0, float(d.qacc[2]), 0.0])
  rec["jpos"].append([float(d.qpos[qa]) for qa, _, _ in _JMAP])
  rec["jvel"].append([float(d.qvel[va]) for _, va, _ in _JMAP])
  rec["jacc"].append([float(d.qacc[va]) for _, va, _ in _JMAP])
  rec["tau_sim"].append(tau_step.tolist())
  rec["grf_z"].append(grf_z)
  rec["contact_f"].append(cf_hit)
  rec["contact_r"].append(cr_hit)
  rec["theta"].append(pit)


def _reset_stand(m: mujoco.MjModel, d: mujoco.MjData) -> None:
  d.qpos[:] = 0.0
  d.qvel[:] = 0.0
  d.qpos[1] = _Z_EQ
  for qa, _, jn in _JMAP:
    d.qpos[qa] = POSE[jn]
  mujoco.mj_forward(m, d)


def _init_sim_worker(state_lo=None, state_pre=None, rec_ab=None, i_lo: int = 0, q_td_nom=None) -> None:
  """Initialize per-process MuJoCo planar simulator and unmodified 6-DOF audit helper."""
  global _M, _D, _M_CLR, _D_CLR, _H, _JMAP, _PLANE_GID, _WHEEL_GIDS, _GID_TO_LEG, _NONWHEEL_GIDS, _TORSO_GIDS, _LEG_J, _BASE_Z0, _Z_EQ
  global _STATE_LO, _STATE_PRE, _REC_AB, _I_LO, _Q_TD_NOM
  _M = make_sym_planar_model()
  _D = mujoco.MjData(_M)
  _M_CLR = make_sym_planar_model()
  g_clr = int(_M_CLR.geom("ground").id)
  _M_CLR.geom_contype[g_clr] = 0
  _M_CLR.geom_conaffinity[g_clr] = 0
  _M_CLR.geom_margin[:] = 0.025
  _D_CLR = mujoco.MjData(_M_CLR)
  _H = ThunderModelHelper(XML_PATH)
  _BASE_Z0 = float(_M.body_pos[1, 2])
  _JMAP = [(int(_M.joint(jn).qposadr[0]), int(_M.joint(jn).dofadr[0]), jn) for jn in _H.joint_names]
  _PLANE_GID = int(_M.geom("ground").id)
  _M.geom_solref[_PLANE_GID] = [TAU_C, 1.0]
  _M.geom_solimp[_PLANE_GID] = SOLIMP
  _M.geom_friction[_PLANE_GID] = [MU_G, 0.005, 0.0001]
  _M.geom_priority[_PLANE_GID] = 2
  _M.geom_condim[_PLANE_GID] = 3

  _WHEEL_GIDS = {leg: int(_M.geom(f"{leg}_foot_collision").id) for leg in ("fr", "fl", "rr", "rl")}
  _GID_TO_LEG = {gid: leg for leg, gid in _WHEEL_GIDS.items()}
  wset = set(_WHEEL_GIDS.values()) | {_PLANE_GID}
  _NONWHEEL_GIDS = [gid for gid in range(_M.ngeom) if _M.geom_group[gid] == 3 and gid not in wset]
  _TORSO_GIDS = {
      gid for gid in _NONWHEEL_GIDS
      if not any(
          p in (mujoco.mj_id2name(_M, mujoco.mjtObj.mjOBJ_BODY, int(_M.geom_bodyid[gid])) or "").lower()
          for p in ("calf", "thigh", "foot")
      )
  }
  _LEG_J = [i for i, jn in enumerate(_H.joint_names) if not jn.endswith("_foot_joint")]

  z_nom = 0.46064236667480085 - _BASE_Z0
  bw = float(_M.body_mass.sum()) * GRAVITY
  lo_z, hi_z = z_nom - 0.003, z_nom + 0.001
  for _ in range(25):
    mid_z = 0.5 * (lo_z + hi_z)
    _D.qpos[:] = 0.0
    _D.qvel[:] = 0.0
    _D.qpos[1] = mid_z
    for qa, _, jn in _JMAP:
      _D.qpos[qa] = POSE[jn]
    mujoco.mj_forward(_M, _D)
    if _scan_contacts(_M, _D)[0] > bw:
      lo_z = mid_z
    else:
      hi_z = mid_z
  _Z_EQ = 0.5 * (lo_z + hi_z)
  _STATE_LO = state_lo
  _STATE_PRE = state_pre
  _REC_AB = rec_ab
  _I_LO = i_lo
  _Q_TD_NOM = q_td_nom


def _prep_A(xA: np.ndarray):
  qmat = xA[: 6 * NK_A].reshape(6, NK_A)
  tmat = xA[6 * NK_A : 6 * NK_A + 4 * NF_A].reshape(4, NF_A)
  t_scale = float(np.clip(1.0 + xA[-2], 0.85, 1.28))
  ff_scale = float(np.clip(1.0 + xA[-1], 0.55, 1.50))
  kt = KT_A * t_scale
  tf = TF_A * t_scale
  sp_q = [CubicSpline(kt, qmat[c], bc_type="clamped") for c in range(6)]
  sp_t = [CubicSpline(tf, tmat[c], bc_type="clamped") for c in range(4)]
  return sp_q, sp_t, t_scale, ff_scale, kt, tf


def _takeoff_ctrl(t: float, sp_q, sp_t, t_scale: float, ff_scale: float, kt: np.ndarray, tf: np.ndarray):
  if t < 0.16:
    hip_d, dhip_d = 0.12, 0.0
  elif t < 0.44:
    hh, dhh, _ = quintic((t - 0.16) / 0.28)
    hip_d, dhip_d = 0.12 * (1.0 - hh), -0.12 * dhh / 0.28
  else:
    hip_d, dhip_d = 0.0, 0.0
  if t < 0.22:
    return hip_d, dhip_d, FTH_S, 0.0, FCA_S, 0.0, RTH_S, 0.0, RCA_S, 0.0, 0.0, 0.0, (0.0,) * 6
  t_nom = float(np.clip(t / t_scale, T_NOM_A[0], T_NOM_A[-1]))
  fth_d = float(SPL_NOM_A[0](t_nom))
  fca_d = float(SPL_NOM_A[1](t_nom))
  rth_d = float(SPL_NOM_A[2](t_nom))
  rca_d = float(SPL_NOM_A[3](t_nom))
  dfth_d = float(SPL_NOM_A[0](t_nom, 1)) / t_scale
  dfca_d = float(SPL_NOM_A[1](t_nom, 1)) / t_scale
  drth_d = float(SPL_NOM_A[2](t_nom, 1)) / t_scale
  drca_d = float(SPL_NOM_A[3](t_nom, 1)) / t_scale
  fwv_d = float(SPL_NOM_A[4](t_nom))
  rwv_d = float(SPL_NOM_A[5](t_nom))
  tff = [ff_scale * float(SPL_NOM_A[6 + c](t_nom)) for c in range(6)]
  if t >= kt[0]:
    tc = min(t, float(kt[-1]))
    w_q = quintic(min(1.0, (tc - float(kt[0])) / 0.08))[0]
    fth_d += w_q * float(sp_q[0](tc))
    fca_d += w_q * float(sp_q[1](tc))
    rth_d += w_q * float(sp_q[2](tc))
    rca_d += w_q * float(sp_q[3](tc))
    if t <= kt[-1]:
      dfth_d += w_q * float(sp_q[0](tc, 1))
      dfca_d += w_q * float(sp_q[1](tc, 1))
      drth_d += w_q * float(sp_q[2](tc, 1))
      drca_d += w_q * float(sp_q[3](tc, 1))
    fwv_d += w_q * float(sp_q[4](tc))
    rwv_d += w_q * float(sp_q[5](tc))
  if t >= tf[0]:
    tt = min(t, float(tf[-1]))
    w_t = quintic(min(1.0, (tt - float(tf[0])) / 0.08))[0]
    for ci in range(4):
      tff[ci] += w_t * float(sp_t[ci](tt))
  return hip_d, dhip_d, fth_d, dfth_d, fca_d, dfca_d, rth_d, drth_d, rca_d, drca_d, fwv_d, rwv_d, tuple(tff)


def sim_takeoff(xA: np.ndarray, record: bool = False):
  """Simulate Stage A takeoff until clean ballistic liftoff."""
  m, d = _M, _D
  assert m is not None and d is not None
  sp_q, sp_t, t_scale, ff_scale, kt, tf = _prep_A(xA)
  _reset_stand(m, d)
  dt = m.opt.timestep
  max_steps = int(round(1.24 / dt))
  max_dq = max_dq_cr = max_fx = max_pen = soft_v = max_ql = 0.0
  min_nw = min_wz = min_ww = 99.0
  min_sd = 0.025
  bad = 0
  pre_air = 0
  lo_step = None
  rec = _new_rec() if record else None

  for step in range(max_steps + 1):
    t = step * dt
    pit = float(d.qpos[2])
    ctrl = _takeoff_ctrl(t, sp_q, sp_t, t_scale, ff_scale, kt, tf)
    dq_lim = 9.0 if t < 0.56 else 11.2
    tau_step, dq_k = _apply_pd(
        m, d, *ctrl, kp_l=198.0, kd_l=9.0, dq_soft=dq_lim, t_cap=113.5, dq_cap=16.80, p_cap=880.0, dq_brake_gain=55.0,
    )
    if dq_k > max_dq:
      max_dq = dq_k
    if t < 0.56 and dq_k > max_dq_cr:
      max_dq_cr = dq_k
    for ci in range(d.ncon):
      con = d.contact[ci]
      if int(con.geom1) != _PLANE_GID and int(con.geom2) != _PLANE_GID:
        if -con.dist > max_pen:
          max_pen = float(-con.dist)
    if step % 5 == 0:
      min_sd = min(min_sd, _min_self_dist(d))
      mujoco.mj_kinematics(m, d)
      min_ww = min(min_ww, _wheel_rim_gap_planar(d))
      max_ql = max(max_ql, _max_abs_leg_q(d))

    if step % 10 == 0:
      mujoco.mj_forward(m, d)
      mujoco.mj_subtreeVel(m, d)
      grf_z, cf_hit, cr_hit, nonw_hit, pen_k, fx_k, _ = _scan_contacts(m, d)
      nw_k, tr_k, wz_k, _, _, sv_k = _geom_clearances(m, d)
      max_pen = max(max_pen, pen_k)
      max_fx = max(max_fx, fx_k)
      soft_v = max(soft_v, sv_k)
      min_nw = min(min_nw, nw_k)
      min_wz = min(min_wz, wz_k)
      min_ww = min(min_ww, _wheel_rim_gap_planar(d))
      max_ql = max(max_ql, _max_abs_leg_q(d))
      if nonw_hit:
        bad += 1
      in_air = (not cf_hit) and (not cr_hit) and (not nonw_hit)
      if record and rec is not None:
        _record_frame(rec, t, d, tau_step, grf_z, cf_hit, cr_hit)
      vz_com = float(d.subtree_linvel[1][2])
      if in_air:
        if t >= 0.65 and vz_com > 1.15 and pit < math.radians(-55.0) and wz_k > 0.004:
          lo_step = step
          break
        pre_air += 1
    if step < max_steps:
      mujoco.mj_step(m, d)

  if lo_step is None:
    return 1e6, {"ok": False}, None, None
  mujoco.mj_forward(m, d)
  mujoco.mj_subtreeVel(m, d)
  cx, cz = float(d.subtree_com[1][0]), float(d.subtree_com[1][2])
  vx, vz = float(d.subtree_linvel[1][0]), float(d.subtree_linvel[1][2])
  Ly = float(d.subtree_angmom[1][1])
  _, tr_lo, _, _, _, _ = _geom_clearances(m, d)
  apex = cz + vz * vz / 19.62
  t_air_p = (vz + math.sqrt(max(0.0, vz * vz + 19.62 * (cz - 0.52)))) / GRAVITY
  plo = math.degrees(float(d.qpos[2]))
  ptd_p = plo + math.degrees((Ly / 2.65) * t_air_p)
  cx_p = cx + vx * t_air_p

  c = 0.0
  c += 50000.0 * bad + 40000.0 * pre_air
  c += 260000.0 * max(0.0, 0.715 - apex) + 60000.0 * max(0.0, apex - 0.775)
  c += 6500.0 * max(0.0, Ly - (-30.5))
  c += 2500.0 * max(0.0, ptd_p - (-336.0))
  c += 320000.0 * max(0.0, 0.160 - tr_lo)
  c += 160000.0 * max(0.0, 0.055 - min_nw)
  c += 160000.0 * max(0.0, -0.0035 - min_wz)
  c += (250000.0 + 10000000.0 * max_pen if max_pen > 0.0 else 0.0) + 4000000.0 * max(0.0, 0.018 - min_sd) + 50000.0 * soft_v
  c += 60000.0 * max(0.0, 0.040 - min_ww)
  c += 60000.0 * max(0.0, max_ql - 2.62)
  c += 300.0 * max(0.0, max_fx - 170.0)
  c += 45000.0 * max(0.0, max_dq - 11.4) + 5000.0 * max(0.0, max_dq_cr - 8.5)
  c += 15000.0 * max(0.0, abs(cx_p) - 0.16)
  c += 300.0 * max(0.0, -100.0 - plo)
  state_lo = (d.qpos.copy(), d.qvel.copy(), lo_step)
  inf = dict(
      ok=True, c=round(c, 1), lo=lo_step, apex=round(apex, 3), t_air=round(t_air_p, 3),
      Ly=round(Ly, 2), plo=round(plo, 1), ptd_p=round(ptd_p, 1), tr_lo=round(tr_lo, 3),
      nw=round(min_nw, 3), wz=round(min_wz, 4), ww=round(min_ww * 1000.0, 1), ww_gap_m=min_ww,
      fx=round(max_fx, 1), dq=round(max_dq, 2), ql=round(max_ql, 2),
      cx_p=round(cx_p, 2), bad=bad, pa=pre_air, sd_m=min_sd, sd=round(min_sd * 1000.0, 2),
      subpen_m=max_pen, subpen=round(max_pen * 1000.0, 3),
  )
  return c, inf, state_lo, rec


def eval_A_sim(xA: np.ndarray) -> tuple[float, dict]:
  return sim_takeoff(xA, record=False)[:2]


def eval_A_exact(xA: np.ndarray) -> tuple[float, dict]:
  assert _H is not None
  c_sim, inf, state_lo, recA = sim_takeoff(xA, record=True)
  if state_lo is None or recA is None:
    return 1e7 + c_sim, inf
  if inf["bad"] > 0 or inf["pa"] > 0:
    return 1e7 + 1e5 * (inf["bad"] + inf["pa"]) + c_sim, inf
  i_lo = len(recA["times"]) - 1
  a = audit_rec(_H, recA, i_lo, i_lo, strict=False)
  sc = 0.0
  sc += 80000.0 * max(0.0, a["max_dc_motor_utilization"] - 0.96) + 12000.0 * a["max_dc_torque_excess_Nm"]
  sc += 50000.0 * max(0.0, a["max_stance_base_wrench_residual"] - 0.55)
  sc += 4000.0 * max(0.0, a["max_leg_torque_Nm"] - 114.0)
  sc += 5000.0 * max(0.0, a["max_wheel_torque_Nm"] - 13.8)
  sc += 50000.0 * max(0.0, a["max_leg_joint_vel_rad_s"] - 11.8)
  sc += 120.0 * max(0.0, a["max_leg_mech_power_W"] - 860.0)
  sc += 160000.0 * max(0.0, 0.053 - a["min_nonwheel_z_all_m"])
  sc += 160000.0 * max(0.0, -0.0035 - a["min_wheel_bottom_z_m"])
  sc += 60000.0 * max(0.0, 0.040 - inf["ww_gap_m"])
  sc += 80000.0 * max(0.0, a["max_abs_leg_q_rad"] - 2.65)
  pen_tot = max(a["max_self_penetration_m"], inf["subpen_m"])
  sc += (250000.0 + 10000000.0 * pen_tot if pen_tot > 0.0 else 0.0)
  sc += 4000000.0 * max(0.0, 0.015 - inf["sd_m"]) + 50000.0 * a["soft_joint_limit_violation_rad"]
  sc += 260000.0 * max(0.0, 0.715 - inf["apex"]) + 60000.0 * max(0.0, inf["apex"] - 0.775)
  sc += 6500.0 * max(0.0, inf["Ly"] - (-30.5))
  sc += 300000.0 * max(0.0, 0.160 - inf["tr_lo"])
  sc += 12000.0 * max(0.0, abs(inf["cx_p"]) - 0.15)
  sc += 600.0 * a["max_dc_motor_utilization"] + 250.0 * a["max_stance_base_wrench_residual"] + 150.0 * max(0.0, a["max_leg_joint_vel_rad_s"] - 10.5)
  out = dict(
      lo=inf["lo"], apex=inf["apex"], Ly=inf["Ly"], tr_lo=inf["tr_lo"],
      dq=round(a["max_leg_joint_vel_rad_s"], 2), ww=inf["ww"],
      dc=round(a["max_dc_motor_utilization"], 3), ex=round(a["max_dc_torque_excess_Nm"], 2),
      res=round(a["max_stance_base_wrench_residual"], 3), tL=round(a["max_leg_torque_Nm"], 1),
      sd=inf["sd"], subpen=inf["subpen"], pen=round(a["max_self_penetration_m"] * 1000.0, 3),
  )
  return sc, out


def _prep_B(xB: np.ndarray, qpos0: np.ndarray, qvel0: np.ndarray):
  jn_map = {jn: (qa, va) for qa, va, jn in _JMAP}
  fth0 = float(qpos0[jn_map["fr_thigh_joint"][0]])
  fca0 = float(qpos0[jn_map["fr_calf_joint"][0]])
  rth0 = float(qpos0[jn_map["rr_thigh_joint"][0]])
  rca0 = float(qpos0[jn_map["rr_calf_joint"][0]])
  dfth0 = float(qvel0[jn_map["fr_thigh_joint"][1]])
  dfca0 = float(qvel0[jn_map["fr_calf_joint"][1]])
  drth0 = float(qvel0[jn_map["rr_thigh_joint"][1]])
  drca0 = float(qvel0[jn_map["rr_calf_joint"][1]])
  nom_B = np.array([
      [fth0, +0.35, +0.52, +0.10, -0.85, -1.45],
      [fca0, +1.15, +1.15, +1.30, +1.75, +2.10],
      [rth0, -0.25, -0.52, -0.25, +0.30, +0.65],
      [rca0, -1.10, -1.15, -1.30, -1.60, -1.80],
  ], dtype=np.float64)
  mat = nom_B + xB[: 4 * NK_B].reshape(4, NK_B)
  mat[:, 0] = [fth0, fca0, rth0, rca0]
  mat[0] = np.clip(mat[0], -2.65, 2.65)
  mat[1] = np.clip(mat[1], 0.42, 2.55)
  mat[2] = np.clip(mat[2], -2.65, 2.65)
  mat[3] = np.clip(mat[3], -2.55, -0.42)
  T_span = float(np.clip(0.42 + xB[4 * NK_B], 0.30, 0.58))
  t_b = S_B * T_span
  v0s = [dfth0, dfca0, drth0, drca0]
  sp = [CubicSpline(t_b, mat[c], bc_type=((1, v0s[c]), (1, 0.0))) for c in range(4)]
  fwv_td = float(np.clip(xB[4 * NK_B + 1], -16.0, 16.0))
  rwv_td = float(np.clip(xB[4 * NK_B + 2], -16.0, 16.0))
  return sp, T_span, fwv_td, rwv_td


def _flight_ctrl(t_rel: float, sp_B, T_span: float, fwv_td: float, rwv_td: float):
  tc = min(t_rel, T_span)
  fth_d = float(sp_B[0](tc))
  fca_d = float(sp_B[1](tc))
  rth_d = float(sp_B[2](tc))
  rca_d = float(sp_B[3](tc))
  dfth_d = float(sp_B[0](tc, 1)) if t_rel <= T_span else 0.0
  dfca_d = float(sp_B[1](tc, 1)) if t_rel <= T_span else 0.0
  drth_d = float(sp_B[2](tc, 1)) if t_rel <= T_span else 0.0
  drca_d = float(sp_B[3](tc, 1)) if t_rel <= T_span else 0.0
  s_wh = min(1.0, t_rel / 0.30)
  return 0.0, 0.0, fth_d, dfth_d, fca_d, dfca_d, rth_d, drth_d, rca_d, drca_d, s_wh * fwv_td, s_wh * rwv_td


def sim_flight(xB: np.ndarray, state_lo=None, record: bool = False):
  """Simulate Stage B ballistic flight from liftoff until 60ms before touchdown."""
  m, d = _M, _D
  assert m is not None and d is not None
  qpos0, qvel0, lo_step = state_lo if state_lo is not None else _STATE_LO
  d.qpos[:] = qpos0
  d.qvel[:] = qvel0
  mujoco.mj_forward(m, d)
  dt = m.opt.timestep
  sp, T_span, fwv_td, rwv_td = _prep_B(xB, qpos0, qvel0)
  max_dq = max_pen = soft_v = max_ql = 0.0
  min_nw_all = min_ww = 99.0
  min_sd = 0.025
  tr_list: list[float] = []
  nw_list: list[float] = []
  t_list: list[float] = []
  hist_states = []
  step_hit = None
  bad = 0
  hit_rear_first = False
  early_hit = False
  rec_all = _new_rec() if record else None

  for rel in range(1, int(round(0.64 / dt)) + 1):
    step = lo_step + rel
    t_rel = rel * dt
    t = step * dt
    ctrl = _flight_ctrl(t_rel, sp, T_span, fwv_td, rwv_td)
    tau_step, dq_k = _apply_pd(
        m, d, *ctrl, kp_l=205.0, kd_l=9.5, dq_soft=11.2, t_cap=110.5, dq_cap=16.45, p_cap=880.0, dq_brake_gain=50.0,
    )
    if dq_k > max_dq:
      max_dq = dq_k
    mujoco.mj_step(m, d)
    for ci in range(d.ncon):
      con = d.contact[ci]
      if int(con.geom1) != _PLANE_GID and int(con.geom2) != _PLANE_GID:
        if -con.dist > max_pen:
          max_pen = float(-con.dist)
    if step % 5 == 0:
      min_sd = min(min_sd, _min_self_dist(d))
      mujoco.mj_kinematics(m, d)
      min_ww = min(min_ww, _wheel_rim_gap_planar(d))
      max_ql = max(max_ql, _max_abs_leg_q(d))
    if any(int(d.contact[ci].geom1) == _PLANE_GID or int(d.contact[ci].geom2) == _PLANE_GID for ci in range(d.ncon)):
      if rel <= 40:
        early_hit = True
      mujoco.mj_forward(m, d)
      _, cf_hit, cr_hit, nonw_hit, _, _, _ = _scan_contacts(m, d)
      if nonw_hit:
        bad += 1
      if cr_hit and not cf_hit:
        hit_rear_first = True
      min_ww = min(min_ww, _wheel_rim_gap_planar(d))
      step_hit = step
      break
    if step % 10 == 0:
      mujoco.mj_forward(m, d)
      grf_z, cf_hit, cr_hit, nonw_hit, pen_k, _, _ = _scan_contacts(m, d)
      nw_k, tr_k, _, _, _, sv_k = _geom_clearances(m, d)
      max_pen = max(max_pen, pen_k)
      soft_v = max(soft_v, sv_k)
      min_nw_all = min(min_nw_all, nw_k)
      min_ww = min(min_ww, _wheel_rim_gap_planar(d))
      max_ql = max(max_ql, _max_abs_leg_q(d))
      if nonw_hit:
        bad += 1
      tr_list.append(tr_k)
      nw_list.append(nw_k)
      t_list.append(t_rel)
      hist_states.append((step, d.qpos.copy(), d.qvel.copy()))
      if record and rec_all is not None:
        _record_frame(rec_all, t, d, tau_step, grf_z, cf_hit, cr_hit)

  if step_hit is None or early_hit or len(hist_states) < 10:
    return 1e6, {"ok": False}, None, None, None
  t_air = t_list[-1]
  min_tr_air = min(tr_list)
  mid_nw = [nw_list[i] for i, tr in enumerate(t_list) if 0.15 * t_air <= tr <= 0.85 * t_air]
  min_nw_mid = min(mid_nw) if mid_nw else min(nw_list)
  pit_td_deg = math.degrees(float(d.qpos[2]))
  cz_td = float(d.subtree_com[1][2])
  handoff_idx = max(1, len(hist_states) - 4)
  pre_step, pre_qpos, pre_qvel = hist_states[handoff_idx]
  rec = {k: rec_all[k][: handoff_idx + 1] for k in rec_all} if record and rec_all is not None else None
  t_hit_rel = min(T_span, (step_hit - lo_step) * dt)
  q_td_nom = tuple(float(sp[c](t_hit_rel)) for c in range(4))

  c = 0.0
  c += 50000.0 * bad + (30000.0 if hit_rear_first else 0.0)
  c += 350000.0 * max(0.0, 0.165 - min_tr_air)
  c += 180000.0 * max(0.0, 0.175 - min_nw_mid)
  c += 100000.0 * max(0.0, 0.055 - min_nw_all)
  c += (250000.0 + 10000000.0 * max_pen if max_pen > 0.0 else 0.0) + 3000000.0 * max(0.0, 0.015 - min_sd) + 50000.0 * soft_v
  c += 180000.0 * max(0.0, 0.070 - min_ww)
  c += 60000.0 * max(0.0, max_ql - 2.62)
  c += 15000.0 * max(0.0, max_dq - 11.5)
  c += 800.0 * max(0.0, pit_td_deg - (-326.0)) + 500.0 * max(0.0, (-346.0) - pit_td_deg)
  c += 50000.0 * max(0.0, 0.48 - cz_td)
  state_pre = (pre_qpos, pre_qvel, pre_step)
  inf = dict(
      ok=True, c=round(c, 1), pre=pre_step, hit=step_hit, t_air=round(t_air, 3),
      ptd=round(pit_td_deg, 1), cz_td=round(cz_td, 3), tr=round(min_tr_air, 3),
      mid=round(min_nw_mid, 3), ww=round(min_ww * 1000.0, 1), ql=round(max_ql, 2),
      dq=round(max_dq, 2), bad=bad, r1=hit_rear_first,
      sd_m=min_sd, sd=round(min_sd * 1000.0, 2),
      subpen_m=max_pen, subpen=round(max_pen * 1000.0, 3),
  )
  return c, inf, state_pre, rec, q_td_nom


def eval_B(xB: np.ndarray) -> tuple[float, dict]:
  return sim_flight(xB, record=False)[:2]


def _prep_C(xC: np.ndarray, qpos0: np.ndarray, qvel0: np.ndarray, q_td_nom=None):
  q_td = q_td_nom if q_td_nom is not None else _Q_TD_NOM
  jn_map = {jn: (qa, va) for qa, va, jn in _JMAP}
  fth0 = float(qpos0[jn_map["fr_thigh_joint"][0]])
  fca0 = float(qpos0[jn_map["fr_calf_joint"][0]])
  rth0 = float(qpos0[jn_map["rr_thigh_joint"][0]])
  rca0 = float(qpos0[jn_map["rr_calf_joint"][0]])
  dfth0 = float(qvel0[jn_map["fr_thigh_joint"][1]])
  dfca0 = float(qvel0[jn_map["fr_calf_joint"][1]])
  drth0 = float(qvel0[jn_map["rr_thigh_joint"][1]])
  drca0 = float(qvel0[jn_map["rr_calf_joint"][1]])
  fwv0 = float(qvel0[jn_map["fr_foot_joint"][1]])
  rwv0 = float(qvel0[jn_map["rr_foot_joint"][1]])

  fth_td, fca_td, rth_td, rca_td = q_td
  s_rest = np.linspace(0.0, 1.0, NK_C - 1)
  nom_C = np.zeros((6, NK_C), dtype=np.float64)
  nom_C[:, 0] = [fth0, fca0, rth0, rca0, fwv0, rwv0]
  nom_C[0, 1:] = fth_td + (FTH_S - fth_td) * s_rest
  nom_C[1, 1:] = fca_td + (FCA_S - fca_td) * s_rest
  nom_C[2, 1:] = rth_td + (RTH_S - rth_td) * s_rest
  nom_C[3, 1:] = rca_td + (RCA_S - rca_td) * s_rest
  nom_C[4, 1:] = fwv0 * (1.0 - s_rest)
  nom_C[5, 1:] = rwv0 * (1.0 - s_rest)

  mat = nom_C + xC[: 6 * NK_C].reshape(6, NK_C)
  mat[:, 0] = [fth0, fca0, rth0, rca0, fwv0, rwv0]
  mat[:, -1] = [FTH_S, FCA_S, RTH_S, RCA_S, 0.0, 0.0]
  mat[0] = np.clip(mat[0], -2.65, 2.65)
  mat[1] = np.clip(mat[1], 0.42, 2.58)
  mat[2] = np.clip(mat[2], -2.65, 2.65)
  mat[3] = np.clip(mat[3], -2.58, -0.42)
  v0s = [dfth0, dfca0, drth0, drca0]
  sp = [CubicSpline(KT_C, mat[c], bc_type=((1, v0s[c]), (1, 0.0))) for c in range(4)]
  sp_w = [CubicSpline(KT_C, mat[c], bc_type="clamped") for c in (4, 5)]
  kp_land = float(np.clip(125.0 + xC[6 * NK_C], 55.0, 210.0))
  kd_land = float(np.clip(18.0 + xC[6 * NK_C + 1], 10.0, 36.0))
  blend_t = float(np.clip(0.36 + xC[6 * NK_C + 2], 0.18, 0.65))
  return sp, sp_w, kp_land, kd_land, blend_t


def _landing_ctrl(t_rel: float, sp_C, sp_wC, kp_land: float, kd_land: float, blend_t: float):
  t_rec_start, t_rec_end = 0.60, 1.05
  if t_rel < t_rec_start:
    hip_d, dhip_d = 0.0, 0.0
  elif t_rel <= t_rec_end:
    hh, dhh, _ = quintic((t_rel - t_rec_start) / (t_rec_end - t_rec_start))
    hip_d = 0.12 * hh
    dhip_d = 0.12 * dhh / (t_rec_end - t_rec_start)
  else:
    hip_d, dhip_d = 0.12, 0.0

  if t_rel <= KT_C[-1]:
    fth_d = float(sp_C[0](t_rel))
    fca_d = float(sp_C[1](t_rel))
    rth_d = float(sp_C[2](t_rel))
    rca_d = float(sp_C[3](t_rel))
    dfth_d = float(sp_C[0](t_rel, 1))
    dfca_d = float(sp_C[1](t_rel, 1))
    drth_d = float(sp_C[2](t_rel, 1))
    drca_d = float(sp_C[3](t_rel, 1))
    fwv_d = float(sp_wC[0](t_rel))
    rwv_d = float(sp_wC[1](t_rel))
  else:
    fth_d, fca_d, rth_d, rca_d, fwv_d, rwv_d = FTH_S, FCA_S, RTH_S, RCA_S, 0.0, 0.0
    dfth_d = dfca_d = drth_d = drca_d = 0.0

  s_kp = min(1.0, max(0.0, (t_rel - 0.05) / blend_t))
  h_kp = quintic(s_kp)[0]
  kp_cur = kp_land + (195.0 - kp_land) * h_kp
  kd_cur = kd_land + (10.5 - kd_land) * h_kp
  return (hip_d, dhip_d, fth_d, dfth_d, fca_d, dfca_d, rth_d, drth_d, rca_d, drca_d, fwv_d, rwv_d), kp_cur, kd_cur


def sim_landing(xC: np.ndarray, state_pre=None, q_td_nom=None, record: bool = False):
  """Simulate pre-impact, staggered touchdown, wide-stance 4W cushion, and gentle recovery."""
  m, d = _M, _D
  assert m is not None and d is not None
  qpos0, qvel0, pre_step = state_pre if state_pre is not None else _STATE_PRE
  d.qpos[:] = qpos0
  d.qvel[:] = qvel0
  mujoco.mj_forward(m, d)
  dt = m.opt.timestep
  n_steps = int(round(TOTAL_DUR_S / dt))
  bw = float(m.body_mass.sum()) * GRAVITY
  sp_C, sp_wC, kp_land, kd_land, blend_t = _prep_C(xC, qpos0, qvel0, q_td_nom)

  max_dq = max_fx = max_grf = max_wb = max_pen = soft_v = max_ql = 0.0
  min_nw = min_wz = min_tr_air = min_ww_all = min_ww_land = 99.0
  min_sd = 0.025
  pit_min = 0.0
  bad = 0
  bounce = 0
  sub_graze = 0
  non_4w_late = 0
  touched = False
  sub_hit_before_td = False
  td_step = None
  rear_first = False
  t_pre = pre_step * dt
  rec = _new_rec() if record else None

  for step in range(pre_step + 1, n_steps + 1):
    t = step * dt
    t_rel = t - t_pre
    ctrl, kp_cur, kd_cur = _landing_ctrl(t_rel, sp_C, sp_wC, kp_land, kd_land, blend_t)
    tau_step, dq_k = _apply_pd(
        m, d, *ctrl, kp_l=kp_cur, kd_l=kd_cur, dq_soft=10.5, t_cap=110.5, dq_cap=16.45, p_cap=900.0, dq_brake_gain=48.0,
    )
    if dq_k > max_dq:
      max_dq = dq_k

    mujoco.mj_step(m, d)
    for ci in range(d.ncon):
      con = d.contact[ci]
      if int(con.geom1) != _PLANE_GID and int(con.geom2) != _PLANE_GID:
        if -con.dist > max_pen:
          max_pen = float(-con.dist)
    if step % 5 == 0:
      min_sd = min(min_sd, _min_self_dist(d))
      mujoco.mj_kinematics(m, d)
      ww_k = _wheel_rim_gap_planar(d)
      min_ww_all = min(min_ww_all, ww_k)
      if touched:
        min_ww_land = min(min_ww_land, ww_k)
      max_ql = max(max_ql, _max_abs_leg_q(d))
    if not touched:
      if any(int(d.contact[ci].geom1) == _PLANE_GID or int(d.contact[ci].geom2) == _PLANE_GID for ci in range(d.ncon)):
        sub_hit_before_td = True

    if step % 10 == 0:
      mujoco.mj_forward(m, d)
      grf_z, cf_hit, cr_hit, nonw_hit, pen_k, fx_k, _ = _scan_contacts(m, d)
      nw_k, tr_k, wz_k, _, _, sv_k = _geom_clearances(m, d)
      pit_deg = math.degrees(float(d.qpos[2]))
      if pit_deg < pit_min:
        pit_min = pit_deg
      max_pen = max(max_pen, pen_k)
      max_fx = max(max_fx, fx_k)
      soft_v = max(soft_v, sv_k)
      min_nw = min(min_nw, nw_k)
      min_wz = min(min_wz, wz_k)
      ww_k = _wheel_rim_gap_planar(d)
      min_ww_all = min(min_ww_all, ww_k)
      max_ql = max(max_ql, _max_abs_leg_q(d))
      if grf_z > max_grf:
        max_grf = grf_z
      if nonw_hit:
        bad += 1
      in_air = (not cf_hit) and (not cr_hit) and (not nonw_hit)
      if not touched:
        if not in_air:
          touched = True
          td_step = step
          min_ww_land = min(min_ww_land, ww_k)
          if cr_hit and not cf_hit:
            rear_first = True
        else:
          if sub_hit_before_td:
            sub_graze += 1
          min_tr_air = min(min_tr_air, tr_k)
      else:
        min_ww_land = min(min_ww_land, ww_k)
        if in_air:
          bounce += 1
        if t_rel > 0.36 and not (cf_hit and cr_hit):
          non_4w_late += 1
        wb = abs(float(d.geom_xpos[_WHEEL_GIDS["fr"], 0] - d.geom_xpos[_WHEEL_GIDS["rr"], 0]))
        if wb > max_wb:
          max_wb = wb
      if record and rec is not None:
        _record_frame(rec, t, d, tau_step, grf_z, cf_hit, cr_hit)

  if not touched:
    return 1e6, {"ok": False}, None
  pit_end = math.degrees(float(d.qpos[2]))
  cz_end = float(d.subtree_com[1][2])
  cx_end = float(d.subtree_com[1][0])
  grf_bw = max_grf / bw
  c = 0.0
  c += 28000.0 * abs(pit_end + 360.0) / 57.3
  c += 900.0 * (abs(float(d.qvel[0])) + abs(float(d.qvel[1])) + abs(float(d.qvel[2])))
  c += 4500.0 * abs(cz_end - 0.429)
  c += 100000.0 * bad + 350000.0 * bounce + 350000.0 * sub_graze + (20000.0 if rear_first else 0.0)
  c += 2000.0 * non_4w_late + 2500.0 * max(0.0, -365.5 - pit_min)
  c += 120000.0 * max(0.0, (td_step - 750) / 10.0)
  if min_tr_air < 90.0:
    c += 800000.0 * max(0.0, 0.152 - min_tr_air)
  c += 550000.0 * max(0.0, 0.053 - min_nw)
  c += 300000.0 * max(0.0, -0.0038 - min_wz)
  c += 350000.0 * max(0.0, 0.110 - min_ww_land)
  c += 150000.0 * max(0.0, 0.065 - min_ww_all)
  c += 45000.0 * max(0.0, grf_bw - 2.40)
  c += 4500.0 * max(0.0, max_fx - 140.0)
  c += 160000.0 * max(0.0, max_dq - 10.8)
  c += 90000.0 * max(0.0, max_wb - 0.78)
  c += 80000.0 * max(0.0, max_ql - 2.62)
  c += (250000.0 + 10000000.0 * max_pen if max_pen > 0.0 else 0.0) + 3000000.0 * max(0.0, 0.015 - min_sd) + 60000.0 * soft_v
  c += 18000.0 * max(0.0, abs(cx_end) - 0.28)
  inf = dict(
      ok=True, c=round(c, 1), td=td_step, pit=round(pit_end, 1), pmin=round(pit_min, 1),
      cz=round(cz_end, 3), cx=round(cx_end, 2), grf=round(grf_bw, 2), fx=round(max_fx, 1),
      nw=round(min_nw, 3), wz=round(min_wz, 4), tr_a=round(min_tr_air, 3) if min_tr_air < 90 else -1,
      ww_land=round(min_ww_land * 1000.0, 1), ww_gap_land_m=min_ww_land,
      ww_all=round(min_ww_all * 1000.0, 1), ww_gap_all_m=min_ww_all,
      ql=round(max_ql, 2), dq=round(max_dq, 2), wb=round(max_wb, 3), n4w=non_4w_late,
      bad=bad, bnc=bounce, grz=sub_graze,
      sd_m=min_sd, sd=round(min_sd * 1000.0, 2),
      subpen_m=max_pen, subpen=round(max_pen * 1000.0, 3),
  )
  return c, inf, rec


def eval_C_sim(xC: np.ndarray) -> tuple[float, dict]:
  return sim_landing(xC, _STATE_PRE, _Q_TD_NOM, record=False)[:2]


def eval_C_exact(xC: np.ndarray) -> tuple[float, dict]:
  assert _H is not None and _REC_AB is not None
  c_sim, inf, recC = sim_landing(xC, _STATE_PRE, _Q_TD_NOM, record=True)
  if recC is None or inf["bad"] > 0:
    return 1e7 + c_sim, inf
  if inf["bnc"] > 0 or inf["grz"] > 0:
    return 350000.0 * (inf["bnc"] + inf["grz"]) + 0.5 * c_sim, inf
  rec = {k: _REC_AB[k] + recC[k] for k in _REC_AB}
  i_td = inf["td"] // 10 - 1
  a = audit_rec(_H, rec, _I_LO, i_td, strict=False)
  sc = score_audit(a) + 30.0 * inf["n4w"] + 250.0 * abs(inf["pit"] + 360.0)
  sc += 120000.0 * max(0.0, -0.0040 - a["min_wheel_bottom_z_m"])
  sc += 350000.0 * max(0.0, 0.110 - inf["ww_gap_land_m"])
  pen_tot = max(a["max_self_penetration_m"], inf["subpen_m"])
  if pen_tot > 0.0:
    sc += 250000.0 + 10000000.0 * pen_tot
  sc += 3000000.0 * max(0.0, 0.015 - inf["sd_m"])
  return sc, a


def rollout_continuous(
    xA: np.ndarray,
    xB: np.ndarray,
    xC: np.ndarray,
    lo_step: int,
    pre_step: int,
    q_td_nom: tuple[float, float, float, float],
) -> tuple[dict[str, list], int, int]:
  """Single uninterrupted 0..TOTAL_DUR_S MuJoCo rollout verifying seamless end-to-end replay."""
  _init_sim_worker()
  m, d = _M, _D
  assert m is not None and d is not None
  sp_q, sp_t, t_scale, ff_scale, kt, tf = _prep_A(xA)
  _reset_stand(m, d)
  dt = m.opt.timestep
  n_steps = int(round(TOTAL_DUR_S / dt))
  rec = _new_rec()
  sp_B = T_span = fwv_td = rwv_td = None
  sp_C = sp_wC = kp_land = kd_land = blend_t = None
  t_pre = pre_step * dt
  td_step = None
  max_sub_pen = 0.0
  min_sub_sd = 0.025

  def _track_substep(s_idx: int) -> None:
    nonlocal max_sub_pen, min_sub_sd
    for ci in range(d.ncon):
      con = d.contact[ci]
      if int(con.geom1) != _PLANE_GID and int(con.geom2) != _PLANE_GID:
        if -con.dist > max_sub_pen:
          max_sub_pen = float(-con.dist)
    if s_idx % 5 == 0:
      min_sub_sd = min(min_sub_sd, _min_self_dist(d))

  for step in range(n_steps + 1):
    t = step * dt
    if step <= lo_step:
      ctrl = _takeoff_ctrl(t, sp_q, sp_t, t_scale, ff_scale, kt, tf)
      dq_lim = 9.0 if t < 0.56 else 11.2
      tau_step, _ = _apply_pd(
          m, d, *ctrl, kp_l=198.0, kd_l=9.0, dq_soft=dq_lim, t_cap=113.5, dq_cap=16.80, p_cap=880.0, dq_brake_gain=55.0,
      )
      if step % 10 == 0:
        mujoco.mj_forward(m, d)
        grf_z, cf_hit, cr_hit, _, _, _, _ = _scan_contacts(m, d)
        _record_frame(rec, t, d, tau_step, grf_z, cf_hit, cr_hit)
      _track_substep(step)
      if step == lo_step:
        sp_B, T_span, fwv_td, rwv_td = _prep_B(xB, d.qpos.copy(), d.qvel.copy())
      else:
        mujoco.mj_step(m, d)
    elif step <= pre_step:
      t_rel = (step - lo_step) * dt
      ctrl_b = _flight_ctrl(t_rel, sp_B, T_span, fwv_td, rwv_td)
      tau_step, _ = _apply_pd(
          m, d, *ctrl_b, kp_l=205.0, kd_l=9.5, dq_soft=11.2, t_cap=110.5, dq_cap=16.45, p_cap=880.0, dq_brake_gain=50.0,
      )
      mujoco.mj_step(m, d)
      _track_substep(step)
      if step % 10 == 0:
        mujoco.mj_forward(m, d)
        grf_z, cf_hit, cr_hit, _, _, _, _ = _scan_contacts(m, d)
        _record_frame(rec, t, d, tau_step, grf_z, cf_hit, cr_hit)
      if step == pre_step:
        sp_C, sp_wC, kp_land, kd_land, blend_t = _prep_C(xC, d.qpos.copy(), d.qvel.copy(), q_td_nom)
    else:
      t_rel = t - t_pre
      ctrl_c, kp_cur, kd_cur = _landing_ctrl(t_rel, sp_C, sp_wC, kp_land, kd_land, blend_t)
      tau_step, _ = _apply_pd(
          m, d, *ctrl_c, kp_l=kp_cur, kd_l=kd_cur, dq_soft=10.5, t_cap=110.5, dq_cap=16.45, p_cap=900.0, dq_brake_gain=48.0,
      )
      mujoco.mj_step(m, d)
      _track_substep(step)
      if step % 10 == 0:
        mujoco.mj_forward(m, d)
        grf_z, cf_hit, cr_hit, nonw_hit, _, _, _ = _scan_contacts(m, d)
        if td_step is None and (cf_hit or cr_hit or nonw_hit):
          td_step = step
        _record_frame(rec, t, d, tau_step, grf_z, cf_hit, cr_hit)

  if td_step is None:
    raise RuntimeError("Continuous replay did not detect touchdown contact.")
  print(f"[CONTINUOUS] max_substep_self_pen_mm={max_sub_pen * 1000.0:.3f} min_self_dist_mm={min_sub_sd * 1000.0:.2f}", flush=True)
  return rec, lo_step // 10, td_step // 10 - 1


def audit_rec(h: ThunderModelHelper, rec: dict[str, list], i_lo: int, i_td: int, strict: bool = True) -> dict:
  """Audit recorded 50Hz trajectory against unmodified 6-DOF Thunder V5 model."""
  times = np.array(rec["times"], dtype=np.float64)
  N = len(times)
  rpos = np.array(rec["root_pos"], dtype=np.float64)
  rquat = np.array(rec["root_quat"], dtype=np.float64)
  rlv = np.array(rec["rlv"], dtype=np.float64)
  rav = np.array(rec["rav"], dtype=np.float64)
  rla = np.array(rec["rla"], dtype=np.float64)
  raa = np.array(rec["raa"], dtype=np.float64)
  jpos = np.array(rec["jpos"], dtype=np.float64)
  jvel = np.array(rec["jvel"], dtype=np.float64)
  jacc = np.array(rec["jacc"], dtype=np.float64)
  cf, cr = rec["contact_f"], rec["contact_r"]

  smode = []
  for k in range(N):
    if cf[k] and cr[k]:
      smode.append("4w")
    elif cf[k]:
      smode.append("front")
    elif cr[k]:
      smode.append("rear")
    else:
      smode.append("air")

  t_lo, t_td_f = float(times[i_lo]), float(times[i_td])
  t_td_4w = next((float(times[k]) for k in range(i_td + 1, N) if smode[k] == "4w"), min(t_td_f + 0.12, float(times[-1])))
  hm, hd = h.model, h.data
  hd.qpos[0:3] = rpos[i_lo]
  hd.qpos[3:7] = rquat[i_lo]
  hd.qpos[7:] = jpos[i_lo]
  hd.qvel[0:3] = rlv[i_lo]
  hd.qvel[3:6] = rav[i_lo]
  hd.qvel[6:] = jvel[i_lo]
  mujoco.mj_forward(hm, hd)
  mujoco.mj_subtreeVel(hm, hd)
  x_lo, z_lo = float(hd.subtree_com[1][0]), float(hd.subtree_com[1][2])
  vx_lo, vz_lo = float(hd.subtree_linvel[1][0]), float(hd.subtree_linvel[1][2])
  L_flight = float(hd.subtree_angmom[1][1])

  phases = []
  for k in range(N):
    if k < i_lo:
      if smode[k] == "rear":
        phases.append("Launch-2W")
      elif times[k] < 0.25:
        phases.append("Stand")
      elif times[k] < 0.56:
        phases.append("Crouch")
      else:
        phases.append("Push-4W")
    elif k <= i_td:
      phases.append("Flight")
    else:
      if smode[k] == "front":
        phases.append("Land-2W")
      elif times[k] < t_td_4w + 0.28:
        phases.append("Land-4W")
      elif times[k] < 2.65:
        phases.append("Recover")
      else:
        phases.append("Hold")

  return run_full_audit(
      h, times, rpos, rquat, rlv, rav, rla, raa, jpos, jvel, jacc,
      phases, smode, i_td=i_td, t_lo=t_lo, t_td_f=t_td_f, t_td_4w=t_td_4w,
      x_lo=x_lo, z_lo=z_lo, vx_lo=vx_lo, vz_lo=vz_lo, L_flight=L_flight,
      theta_all=np.array(rec["theta"], dtype=np.float64), strict=strict,
  )


def run_full_audit(
    h: ThunderModelHelper,
    times: np.ndarray,
    root_pos: np.ndarray,
    root_quat: np.ndarray,
    root_lin_vel: np.ndarray,
    root_ang_vel: np.ndarray,
    root_lin_acc: np.ndarray,
    root_ang_acc: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    joint_acc: np.ndarray,
    phases: list[str],
    stance_mode: list[str],
    *,
    i_td: int,
    t_lo: float,
    t_td_f: float,
    t_td_4w: float,
    x_lo: float,
    z_lo: float,
    vx_lo: float,
    vz_lo: float,
    L_flight: float,
    theta_all: np.ndarray,
    strict: bool = False,
) -> dict:
  N = len(times)
  m, d = h.model, h.data
  com_z, com_x, angmom_y, iyy_arr = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
  min_nonwheel_z, min_torso_lidar_z, min_wheel_z, base_wrench_res = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
  grf_z_total, grf_x_total, wb_arr, ww_gap_arr = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
  tau_legs_qp = np.zeros((N, 12))
  tau_wheels_qp = np.zeros((N, 4))
  dc_util = np.zeros((N, 12))
  dc_excess = np.zeros((N, 12))
  parabola_err_m = []
  max_self_pen = 0.0
  leg_indices, wheel_indices = h.leg_indices, h.wheel_indices
  M_mat = np.zeros((m.nv, m.nv))

  for k in range(N):
    d.qpos[0:3] = root_pos[k]
    d.qpos[3:7] = root_quat[k]
    d.qpos[7:] = joint_pos[k]
    d.qvel[0:3] = root_lin_vel[k]
    d.qvel[3:6] = root_ang_vel[k]
    d.qvel[6:] = joint_vel[k]
    mujoco.mj_forward(m, d)
    mujoco.mj_subtreeVel(m, d)
    d.qacc[0:3] = root_lin_acc[k]
    d.qacc[3:6] = root_ang_acc[k]
    d.qacc[6:] = joint_acc[k]
    mujoco.mj_inverse(m, d)

    com = d.subtree_com[1]
    com_x[k], com_z[k] = float(com[0]), float(com[2])
    angmom_y[k] = float(d.subtree_angmom[1][1])
    if hasattr(d, "qM"):
      mujoco.mj_fullM(m, M_mat, d.qM)
    else:
      mujoco.mj_fullM(m, d, M_mat)
    r_c = com - root_pos[k]
    S = np.dot(r_c, r_c) * np.eye(3) - np.outer(r_c, r_c)
    iyy_arr[k] = float((M_mat[3:6, 3:6] - h.total_mass * S)[1, 1])

    if stance_mode[k] == "air":
      tau = times[k] - t_lo
      xp = x_lo + vx_lo * tau
      zp = z_lo + vz_lo * tau - 0.5 * GRAVITY * tau * tau
      parabola_err_m.append(math.hypot(com_x[k] - xp, com_z[k] - zp))

    min_nw, min_torso, pen_k = h.compute_clearances()
    min_nonwheel_z[k] = min_nw
    min_torso_lidar_z[k] = min_torso
    max_self_pen = max(max_self_pen, pen_k)
    min_wheel_z[k] = min(h.wheel_bottom_z(leg) for leg in ("fr", "fl", "rr", "rl"))
    wb_arr[k] = float(d.geom_xpos[h.wheel_gids["fr"]][0] - d.geom_xpos[h.wheel_gids["rr"]][0])
    ww_gap_arr[k] = h.wheel_rim_gap()

    tau_id = d.qfrc_inverse.copy()
    w_base, tau_j_id = tau_id[:6], tau_id[6:]
    mode = stance_mode[k]
    if mode == "air":
      base_wrench_res[k] = float(np.linalg.norm(w_base))
      tau_legs_qp[k] = tau_j_id[leg_indices]
      tau_wheels_qp[k] = tau_j_id[wheel_indices]
    else:
      if mode == "4w":
        active_legs = ("fr", "fl", "rr", "rl")
      elif mode == "front":
        active_legs = ("fr", "fl")
      else:
        active_legs = ("rr", "rl")
      J_list = []
      for leg in active_legs:
        gid = h.wheel_gids[leg]
        p_c = d.geom_xpos[gid].copy()
        p_c[2] -= h.wheel_rim_drop(leg)
        Jp = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, Jp, None, p_c, h.wheel_bids[leg])
        J_list.append(Jp)
      J_c = np.vstack(J_list)
      nc = len(active_legs)
      J_base_T, J_j_T = J_c[:, :6].T, J_c[:, 6:].T
      F_SCALE = 100.0
      Jb_s, Jj_s = J_base_T * F_SCALE, J_j_T * F_SCALE
      W_j = np.ones(16, dtype=np.float64) * 1e-4
      W_j[wheel_indices] = 2e-3
      H_s = 2.0 * ((Jb_s.T @ Jb_s) + (Jj_s.T * W_j) @ Jj_s + 1e-8 * np.eye(3 * nc))
      g_s = -2.0 * ((Jb_s.T @ w_base) + (Jj_s.T * W_j) @ tau_j_id)

      u_ls = np.linalg.solve(H_s + 1e-4 * np.eye(3 * nc), -g_s)
      for ci in range(nc):
        u_ls[3 * ci + 2] = float(np.clip(u_ls[3 * ci + 2], 0.0, 22.0))
        lim_xy = FRICTION_MU * u_ls[3 * ci + 2]
        u_ls[3 * ci + 0] = float(np.clip(u_ls[3 * ci + 0], -min(1.65, lim_xy), min(1.65, lim_xy)))
        u_ls[3 * ci + 1] = float(np.clip(u_ls[3 * ci + 1], -lim_xy, lim_xy))

      rows = []
      for ci in range(nc):
        for sign, ax in ((-1.0, 0), (1.0, 0), (-1.0, 1), (1.0, 1)):
          row = np.zeros(3 * nc)
          row[3 * ci + 2] = FRICTION_MU
          row[3 * ci + ax] = sign
          rows.append(row)
      A_ineq = np.vstack(rows)
      cons = [{"type": "ineq", "fun": lambda u, A=A_ineq: A @ u, "jac": lambda u, A=A_ineq: A}]
      bounds = [(-1.68, 1.68), (-3.0, 3.0), (0.0, 22.0)] * nc
      opts = {"ftol": 1e-12 if strict else 1e-9, "maxiter": 250 if strict else 100}
      res = minimize(
          lambda u: 0.5 * float(u @ H_s @ u) + float(g_s @ u), u_ls,
          jac=lambda u: H_s @ u + g_s, method="SLSQP", bounds=bounds, constraints=cons, options=opts,
      )
      F_opt = res.x * F_SCALE
      res_val = float(np.linalg.norm(J_base_T @ F_opt - w_base))
      if res_val > 0.5:
        u0 = np.zeros(3 * nc)
        u0[2::3] = max(0.1, float(w_base[2]) / (nc * F_SCALE))
        res2 = minimize(
            lambda u: 0.5 * float(u @ H_s @ u) + float(g_s @ u), u0,
            jac=lambda u: H_s @ u + g_s, method="SLSQP", bounds=bounds, constraints=cons, options=opts,
        )
        F2 = res2.x * F_SCALE
        r2 = float(np.linalg.norm(J_base_T @ F2 - w_base))
        if r2 < res_val:
          F_opt, res_val = F2, r2
      base_wrench_res[k] = res_val
      tau_j = tau_j_id - J_j_T @ F_opt
      tau_legs_qp[k] = tau_j[leg_indices]
      tau_wheels_qp[k] = tau_j[wheel_indices]
      grf_x_total[k] = float(np.sum(F_opt[0::3]))
      grf_z_total[k] = float(np.sum(F_opt[2::3]))

    for li, ji in enumerate(leg_indices):
      dq_v, t_v = joint_vel[k, ji], tau_legs_qp[k, li]
      sgn = 1.0 if t_v >= 0.0 else -1.0
      t_avail = min(MAX_LEG_TORQUE, MAX_LEG_TORQUE * (1.0 - sgn * dq_v / MAX_LEG_VEL))
      abs_t = abs(t_v)
      dc_util[k, li] = abs_t / max(t_avail, 1e-3)
      dc_excess[k, li] = max(0.0, abs_t - max(0.0, t_avail))

  soft_viol, hard_viol = 0.0, 0.0
  for ji, jn in enumerate(h.joint_names):
    if jn.endswith("_foot_joint"):
      continue
    slo, shi = h.soft_limits[jn]
    hlo, hhi = h.hard_limits[jn]
    soft_viol = max(soft_viol, float(np.max(slo - joint_pos[:, ji])), float(np.max(joint_pos[:, ji] - shi)))
    hard_viol = max(hard_viol, float(np.max(hlo - joint_pos[:, ji])), float(np.max(joint_pos[:, ji] - hhi)))

  air_mask = np.array([md == "air" for md in stance_mode])
  flight_dur = max(t_td_f - t_lo, 1e-6)
  midair_mask = np.array(
      [(md == "air") and (t_lo + 0.15 * flight_dur <= float(tm) <= t_td_f - 0.15 * flight_dur) for tm, md in zip(times, stance_mode)]
  )
  if not np.any(midair_mask):
    midair_mask = air_mask
  stance_mask = ~air_mask
  land_mask = np.array([ph in ("Land-2W", "Land-4W", "Recover") for ph in phases])
  takeoff_mask = (~air_mask) & (~land_mask)
  L_air = angmom_y[air_mask]
  L_air_drift_pct = 100.0 * float(np.max(np.abs(L_air - L_flight)) / max(abs(L_flight), 1e-6))

  bw_n = h.total_mass * GRAVITY
  leg_pos_arr = joint_pos[:, leg_indices]
  leg_vel_arr = joint_vel[:, leg_indices]
  wheel_vel_arr = joint_vel[:, wheel_indices]
  leg_pwr_each = np.abs(tau_legs_qp * leg_vel_arr)
  total_pwr_step = np.sum(leg_pwr_each, axis=1) + np.sum(np.abs(tau_wheels_qp * wheel_vel_arr), axis=1)
  dt_out = float(times[1] - times[0]) if len(times) > 1 else 0.02

  audit = {
      "duration_s": float(times[-1]), "fps": 50.0, "num_frames": N,
      "t_liftoff_s": float(t_lo), "t_touchdown_s": float(t_td_f), "t_touchdown_4w_s": float(t_td_4w),
      "flight_duration_s": float(t_td_f - t_lo),
      "touchdown_pitch_deg": float(np.degrees(theta_all[i_td])),
      "apex_com_z_m": float(np.max(com_z)),
      "net_x_displacement_m": float(com_x[-1] - com_x[0]),
      "max_landing_wheelbase_m": float(np.max(wb_arr[land_mask])) if np.any(land_mask) else 0.726,
      "min_landing_wheelbase_m": float(np.min(wb_arr[land_mask])) if np.any(land_mask) else 0.726,
      "min_all_ww_gap_m": float(np.min(ww_gap_arr)),
      "min_flight_ww_gap_m": float(np.min(ww_gap_arr[air_mask])) if np.any(air_mask) else float(np.min(ww_gap_arr)),
      "min_landing_ww_gap_m": float(np.min(ww_gap_arr[land_mask])) if np.any(land_mask) else float(np.min(ww_gap_arr)),
      "max_parabola_err_m": float(max(parabola_err_m)) if parabola_err_m else 0.0,
      "flight_angmom_y_target_Nms": float(L_flight), "flight_angmom_y_drift_pct": L_air_drift_pct,
      "min_iyy_kgm2": float(np.min(iyy_arr)), "max_iyy_kgm2": float(np.max(iyy_arr)),
      "min_nonwheel_z_all_m": float(np.min(min_nonwheel_z)),
      "min_nonwheel_z_air_m": float(np.min(min_nonwheel_z[air_mask])),
      "min_nonwheel_z_midair_m": float(np.min(min_nonwheel_z[midair_mask])),
      "min_torso_lidar_z_air_m": float(np.min(min_torso_lidar_z[air_mask])),
      "min_wheel_bottom_z_m": float(np.min(min_wheel_z)),
      "max_self_penetration_m": max_self_pen,
      "soft_joint_limit_violation_rad": soft_viol, "hard_joint_limit_violation_rad": hard_viol,
      "max_abs_leg_q_rad": float(np.max(np.abs(leg_pos_arr))),
      "max_leg_joint_vel_rad_s": float(np.max(np.abs(leg_vel_arr))),
      "max_leg_torque_Nm": float(np.max(np.abs(tau_legs_qp))),
      "max_wheel_torque_Nm": float(np.max(np.abs(tau_wheels_qp))),
      "max_dc_motor_utilization": float(np.max(dc_util)),
      "max_dc_torque_excess_Nm": float(np.max(dc_excess)),
      "peak_landing_grf_bw": float(np.max(grf_z_total[land_mask]) / bw_n) if np.any(land_mask) else 0.0,
      "peak_takeoff_grf_bw": float(np.max(grf_z_total[takeoff_mask]) / bw_n) if np.any(takeoff_mask) else 0.0,
      "max_leg_mech_power_W": float(np.max(leg_pwr_each)),
      "max_total_mech_power_W": float(np.max(total_pwr_step)),
      "leg_copper_loss_Nm2s": float(np.sum(tau_legs_qp**2) * dt_out),
      "max_stance_base_wrench_residual": float(np.max(base_wrench_res[stance_mask])),
      "max_flight_base_wrench_residual": float(np.max(base_wrench_res[air_mask])),
  }
  if strict:
    pb = {}
    for ph in ["Stand", "Crouch", "Push-4W", "Launch-2W", "Flight", "Land-2W", "Land-4W", "Recover", "Hold"]:
      idx_p = [i for i, pp in enumerate(phases) if pp == ph]
      if idx_p:
        pb[ph] = {
            "n": len(idx_p),
            "dq": float(np.max(np.abs(leg_vel_arr[idx_p]))),
            "tau_L": float(np.max(np.abs(tau_legs_qp[idx_p]))),
            "tau_W": float(np.max(np.abs(tau_wheels_qp[idx_p]))),
            "dc": float(np.max(dc_util[idx_p])),
            "ex_Nm": float(np.max(dc_excess[idx_p])),
            "pwr": float(np.max(leg_pwr_each[idx_p])),
            "nw_z": float(np.min(min_nonwheel_z[idx_p])),
            "w_z": float(np.min(min_wheel_z[idx_p])),
            "ww_g": float(np.min(ww_gap_arr[idx_p])),
            "res": float(np.max(base_wrench_res[idx_p])),
        }
    audit["phase_breakdown"] = pb
    audit["series"] = {
        "times": times.tolist(), "phases": phases, "stance_mode": stance_mode,
        "com_x": com_x.tolist(), "com_z": com_z.tolist(), "theta_deg": np.degrees(theta_all).tolist(),
        "iyy": iyy_arr.tolist(), "angmom_y": angmom_y.tolist(),
        "min_nonwheel_z": min_nonwheel_z.tolist(), "min_torso_lidar_z": min_torso_lidar_z.tolist(),
        "min_wheel_z": min_wheel_z.tolist(), "ww_gap": ww_gap_arr.tolist(),
        "tau_legs_max": np.max(np.abs(tau_legs_qp), axis=1).tolist(),
        "tau_wheels_max": np.max(np.abs(tau_wheels_qp), axis=1).tolist(),
        "dc_util_max": np.max(dc_util, axis=1).tolist(),
        "dc_excess_max": np.max(dc_excess, axis=1).tolist(),
        "grf_z_total": grf_z_total.tolist(), "grf_x_total": grf_x_total.tolist(),
        "wheelbase": wb_arr.tolist(),
    }
  return audit


def score_audit(a: dict) -> float:
  if "fail" in a:
    return 1e6
  hard_pen = 0.0
  if a["max_parabola_err_m"] >= 0.002:
    hard_pen += 5000.0 + 50000.0 * (a["max_parabola_err_m"] - 0.002)
  if a["flight_angmom_y_drift_pct"] >= 3.0:
    hard_pen += 5000.0 + 500.0 * (a["flight_angmom_y_drift_pct"] - 3.0)
  if a["min_nonwheel_z_all_m"] < 0.045:
    hard_pen += 5000.0 + 50000.0 * (0.045 - a["min_nonwheel_z_all_m"])
  if a["min_nonwheel_z_midair_m"] < 0.140:
    hard_pen += 5000.0 + 20000.0 * (0.140 - a["min_nonwheel_z_midair_m"])
  if a["min_torso_lidar_z_air_m"] < 0.140:
    hard_pen += 5000.0 + 20000.0 * (0.140 - a["min_torso_lidar_z_air_m"])
  if a["min_wheel_bottom_z_m"] < -0.004:
    hard_pen += 5000.0 + 20000.0 * (-0.004 - a["min_wheel_bottom_z_m"])
  if a["max_self_penetration_m"] > 0.0005:
    hard_pen += 5000.0 + 250000.0 * (a["max_self_penetration_m"] - 0.0005)
  if a["soft_joint_limit_violation_rad"] > 0.0:
    hard_pen += 5000.0 + 50000.0 * a["soft_joint_limit_violation_rad"]
  if a["max_dc_motor_utilization"] > 1.0 or a["max_dc_torque_excess_Nm"] > 0.0:
    hard_pen += 5000.0 + 100.0 * a["max_dc_torque_excess_Nm"]
  if a["max_leg_torque_Nm"] > 118.0:
    hard_pen += 5000.0 + 120.0 * (a["max_leg_torque_Nm"] - 118.0)
  if a["max_leg_joint_vel_rad_s"] > 12.6:
    hard_pen += 5000.0 + 2500.0 * (a["max_leg_joint_vel_rad_s"] - 12.6)
  if a["max_abs_leg_q_rad"] > 2.65:
    hard_pen += 5000.0 + 10000.0 * (a["max_abs_leg_q_rad"] - 2.65)
  if a["apex_com_z_m"] > 0.790:
    hard_pen += 5000.0 + 20000.0 * (a["apex_com_z_m"] - 0.790)
  if a["min_all_ww_gap_m"] < 0.028:
    hard_pen += 5000.0 + 50000.0 * (0.028 - a["min_all_ww_gap_m"])
  if a.get("min_flight_ww_gap_m", a["min_all_ww_gap_m"]) < 0.060:
    hard_pen += 5000.0 + 50000.0 * (0.060 - a.get("min_flight_ww_gap_m", a["min_all_ww_gap_m"]))
  if a["min_landing_ww_gap_m"] < 0.100:
    hard_pen += 5000.0 + 80000.0 * (0.100 - a["min_landing_ww_gap_m"])
  if a["max_wheel_torque_Nm"] > 14.5:
    hard_pen += 5000.0 + 400.0 * (a["max_wheel_torque_Nm"] - 14.5)
  if a["max_leg_mech_power_W"] > 1050.0:
    hard_pen += 3000.0 + 15.0 * (a["max_leg_mech_power_W"] - 1050.0)
  if a["peak_landing_grf_bw"] > 2.75:
    hard_pen += 5000.0 + 2500.0 * (a["peak_landing_grf_bw"] - 2.75)
  if a.get("max_landing_wheelbase_m", 0.726) > 0.80:
    hard_pen += 5000.0 + 20000.0 * (a["max_landing_wheelbase_m"] - 0.80)
  if a["max_stance_base_wrench_residual"] >= 1.0:
    hard_pen += 5000.0 + 1000.0 * (a["max_stance_base_wrench_residual"] - 1.0)
  if abs(a.get("net_x_displacement_m", 0.0)) > 0.35:
    hard_pen += 2000.0 + 500.0 * (abs(a.get("net_x_displacement_m", 0.0)) - 0.35)

  soft_pen = 0.0
  soft_pen += 20.0 * max(0.0, a["max_leg_torque_Nm"] - 102.0)
  soft_pen += 80.0 * max(0.0, a["max_leg_joint_vel_rad_s"] - 10.5)
  soft_pen += 120.0 * max(0.0, min(a["max_dc_motor_utilization"], 2.0) - 0.88)
  soft_pen += 140.0 * max(0.0, a["peak_landing_grf_bw"] - 2.25)
  soft_pen += 600.0 * max(0.0, 0.125 - a["min_landing_ww_gap_m"])
  soft_pen += 30.0 * max(0.0, a["max_wheel_torque_Nm"] - 11.5)
  soft_pen += 0.30 * max(0.0, a["max_leg_mech_power_W"] - 780.0)
  soft_pen += 40.0 * max(0.0, a["max_stance_base_wrench_residual"] - 0.55)
  soft_pen += 1.5 * max(0.0, a["max_flight_base_wrench_residual"] - 3.0)
  if hard_pen == 0.0:
    margin = (
        (115.0 - a["max_leg_torque_Nm"]) * 0.5
        + (12.6 - a["max_leg_joint_vel_rad_s"]) * 12.0
        + (1.0 - a["max_dc_motor_utilization"]) * 50.0
        + (2.75 - a["peak_landing_grf_bw"]) * 45.0
        + (a["min_landing_ww_gap_m"] - 0.100) * 600.0
        + (2.65 - a["max_abs_leg_q_rad"]) * 40.0
        + (14.5 - a["max_wheel_torque_Nm"]) * 4.0
        + max(0.0, a["min_nonwheel_z_all_m"] - 0.045) * 400.0
        - 2.0 * abs(a.get("net_x_displacement_m", 0.0))
    )
    return soft_pen - margin
  return hard_pen + soft_pen


def check_gates(a: dict) -> dict[str, bool]:
  return {
      "max_parabola_err_m < 0.002": a["max_parabola_err_m"] < 0.002,
      "flight_angmom_y_drift_pct < 3.0": a["flight_angmom_y_drift_pct"] < 3.0,
      "min_nonwheel_z_all_m >= 0.045": a["min_nonwheel_z_all_m"] >= 0.045,
      "min_nonwheel_z_midair_m >= 0.14": a["min_nonwheel_z_midair_m"] >= 0.14,
      "min_torso_lidar_z_air_m >= 0.14": a["min_torso_lidar_z_air_m"] >= 0.14,
      "min_wheel_bottom_z_m >= -0.005": a["min_wheel_bottom_z_m"] >= -0.005,
      "max_self_penetration_m <= 0.001": a["max_self_penetration_m"] <= 0.001,
      "soft_joint_limit_violation_rad == 0.0": a["soft_joint_limit_violation_rad"] == 0.0,
      "max_abs_leg_q_rad <= 2.65": a["max_abs_leg_q_rad"] <= 2.65,
      "max_leg_joint_vel_rad_s <= 12.6": a["max_leg_joint_vel_rad_s"] <= 12.6,
      "max_leg_torque_Nm <= 118.0": a["max_leg_torque_Nm"] <= 118.0,
      "max_wheel_torque_Nm <= 14.5": a["max_wheel_torque_Nm"] <= 14.5,
      "max_dc_motor_utilization <= 1.0": a["max_dc_motor_utilization"] <= 1.0,
      "max_leg_mech_power_W <= 1050.0": a["max_leg_mech_power_W"] <= 1050.0,
      "peak_landing_grf_bw <= 2.75": a["peak_landing_grf_bw"] <= 2.75,
      "min_all_ww_gap_m >= 0.028": a["min_all_ww_gap_m"] >= 0.028,
      "min_flight_ww_gap_m >= 0.060": a.get("min_flight_ww_gap_m", a["min_all_ww_gap_m"]) >= 0.060,
      "min_landing_ww_gap_m >= 0.100": a["min_landing_ww_gap_m"] >= 0.100,
      "apex_com_z_m <= 0.790": a["apex_com_z_m"] <= 0.790,
      "max_stance_base_wrench_residual < 1.0": a["max_stance_base_wrench_residual"] < 1.0,
      "max_landing_wheelbase_m <= 0.80": a.get("max_landing_wheelbase_m", 0.726) <= 0.80,
  }


def _es_evolve(
    ex: concurrent.futures.ProcessPoolExecutor,
    eval_fn,
    init_pop: list[np.ndarray],
    scales: np.ndarray,
    n_gens: int,
    sig0: float,
    sig_decay: float,
    seed: int,
    label: str,
    t0: float,
    n_elites: int = 8,
    sparse_prob: float = 0.30,
) -> tuple[np.ndarray, object]:
  """Shared elitist evolutionary strategy with Gaussian, crossover, and sparse mutations."""
  rng = np.random.default_rng(seed)
  pop = list(init_pop)
  n_pop = len(pop)
  ndim = len(scales)
  best_sc = 1e18
  best_x = pop[0].copy()
  best_info = None
  for g in range(1, n_gens + 1):
    res = list(ex.map(eval_fn, pop, chunksize=max(1, n_pop // 48)))
    order = np.argsort([r[0] for r in res])
    elites = [pop[int(i)].copy() for i in order[:n_elites]]
    if res[int(order[0])][0] < best_sc:
      best_sc, best_info = res[int(order[0])]
      best_x = elites[0].copy()
    if g in (1, max(1, n_gens // 2), n_gens):
      if isinstance(best_info, dict) and "max_stance_base_wrench_residual" in best_info:
        ng = sum(check_gates(best_info).values())
        print(
            f"[{label}] G{g:2d}/{n_gens} ({time.time()-t0:5.1f}s) sc={best_sc:8.1f} {ng:2d}/{len(check_gates(best_info))} "
            f"dc={best_info['max_dc_motor_utilization']:.3f} dq={best_info['max_leg_joint_vel_rad_s']:.2f} "
            f"grf={best_info['peak_landing_grf_bw']:.2f} wwL={best_info['min_landing_ww_gap_m']*1e3:.0f}mm "
            f"ql={best_info['max_abs_leg_q_rad']:.2f} apex={best_info['apex_com_z_m']:.3f}",
            flush=True,
        )
      else:
        print(f"[{label}] G{g:2d}/{n_gens} ({time.time()-t0:5.1f}s) sc={best_sc:8.1f} {best_info}", flush=True)
    sig = sig0 * (sig_decay ** (g / max(1, n_gens)))
    nxt = list(elites[:3]) + [np.mean(elites[: min(5, len(elites))], axis=0)]
    while len(nxt) < n_pop:
      r = rng.random()
      if r < sparse_prob:
        cand = elites[int(rng.integers(0, min(4, len(elites))))].copy()
        k_cnt = min(ndim, int(rng.integers(3, max(4, min(11, ndim)))))
        ki = rng.choice(ndim, size=k_cnt, replace=False)
        cand[ki] += rng.normal(0.0, 1.3 * sig * scales[ki])
        nxt.append(cand)
      elif r < sparse_prob + 0.50:
        nxt.append(elites[int(rng.integers(0, len(elites)))] + rng.normal(0.0, sig * scales))
      else:
        i1, i2 = rng.choice(len(elites), size=2, replace=False)
        al = rng.uniform(0.2, 0.8)
        nxt.append(al * elites[int(i1)] + (1.0 - al) * elites[int(i2)] + rng.normal(0.0, 0.4 * sig * scales))
    pop = nxt[:n_pop]
  return best_x, best_info


def _print_report(audit: dict, gates: dict[str, bool]) -> None:
  print("\n=== PER-PHASE BREAKDOWN ===", flush=True)
  for ph, st in audit["phase_breakdown"].items():
    print(
        f"  {ph:10s} (n={st['n']:2d}): dq={st['dq']:5.2f} tau_L={st['tau_L']:5.1f}Nm "
        f"tau_W={st['tau_W']:4.1f}Nm dc={st['dc']:5.2f} pwr={st['pwr']:5.0f}W "
        f"ww_g={st['ww_g']*1e3:5.1f}mm nw_z={st['nw_z']:+.3f}m w_z={st['w_z']:+.3f}m res={st['res']:4.2f}",
        flush=True,
    )
  print("\n=== PHYSICS PASS GATES ===", flush=True)
  for gname, passed in gates.items():
    print(f"  [{'PASS' if passed else 'FAIL'}] {gname}", flush=True)
  print("\n=== SUMMARY METRICS ===", flush=True)
  for k, v in audit.items():
    if k not in ("series", "phase_breakdown"):
      print(f"  {k:34s}: {v}", flush=True)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--smoke", action="store_true", help="Run quick warm-seed check + 3-gen C-polish verification and exit.")
  args = ap.parse_args()

  t0 = time.time()
  n_workers = min(48, os.cpu_count() or 32)
  rng = np.random.default_rng(9940)

  scA = np.ones(NDIM_A)
  scA[: 4 * NK_A] = 0.28
  scA[4 * NK_A : 6 * NK_A] = 2.5
  scA[6 * NK_A : 6 * NK_A + 4 * NF_A] = 20.0
  scA[-2] = 0.04
  scA[-1] = 0.12
  scB = np.ones(NDIM_B)
  scB[: 4 * NK_B] = 0.48
  scB[4 * NK_B] = 0.07
  scB[4 * NK_B + 1 :] = 5.0
  scC = np.ones(NDIM_C)
  scC[: 4 * NK_C] = 0.48
  scC[4 * NK_C : 6 * NK_C] = 5.5
  scC[6 * NK_C] = 35.0
  scC[6 * NK_C + 1] = 6.0
  scC[6 * NK_C + 2] = 0.14

  if args.smoke:
    best_xA = WARM_SEED_XA.copy()
    best_xB = WARM_SEED_XB.copy()
    _init_sim_worker()
    cA, infA, state_lo, recA = sim_takeoff(best_xA, record=True)
    print(f"[SMOKE A] c={cA:.1f} inf={infA}", flush=True)
    assert state_lo is not None and recA is not None, f"Smoke Stage A failed: {infA}"
    cB, infB, state_pre, recB, q_td_nom = sim_flight(best_xB, state_lo=state_lo, record=True)
    print(f"[SMOKE B] c={cB:.1f} inf={infB}", flush=True)
    assert state_pre is not None and recB is not None and q_td_nom is not None, f"Smoke Stage B failed: {infB}"
    recAB = {k: recA[k] + recB[k] for k in recA}
    i_lo_s = len(recA["times"]) - 1
    popC = [WARM_SEED_XC.copy()] + [WARM_SEED_XC + rng.normal(0.0, 0.08 * scC) for _ in range(31)]
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=min(16, n_workers), initializer=_init_sim_worker, initargs=(state_lo, state_pre, recAB, i_lo_s, q_td_nom),
    ) as ex:
      best_xC, _ = _es_evolve(ex, eval_C_exact, popC, scC, n_gens=3, sig0=0.08, sig_decay=0.35, seed=9943, label="SMOKE-C", t0=t0)
  else:
    scA1 = scA.copy()
    scA1[: 4 * NK_A] = 0.36
    scA1[6 * NK_A : 6 * NK_A + 4 * NF_A] = 22.0
    popA1 = [WARM_SEED_XA.copy()]
    for df in (0.0, -0.15, -0.25, -0.35):
      for dc in (0.0, -0.15, -0.25, -0.35):
        cand = WARM_SEED_XA.copy()
        cand[0 * NK_A + 3] += 0.5 * df
        cand[0 * NK_A + 4] += df
        cand[0 * NK_A + 5] += 0.6 * df
        cand[1 * NK_A + 3] += 0.5 * dc
        cand[1 * NK_A + 4] += dc
        cand[1 * NK_A + 5] += 0.6 * dc
        popA1.append(cand)
    while len(popA1) < 128:
      base = popA1[int(rng.integers(0, 17))]
      popA1.append(base + rng.normal(0.0, 0.22 * scA1))
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, initializer=_init_sim_worker) as ex:
      best_xA1, _ = _es_evolve(
          ex, eval_A_sim, popA1, scA1, n_gens=45, sig0=0.22, sig_decay=0.10, seed=991, label="V4-A1-FREE", t0=t0, n_elites=10, sparse_prob=0.30,
      )

    popA2 = [best_xA1.copy()] + [best_xA1 + rng.normal(0.0, 0.045 * scA1) for _ in range(63)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, initializer=_init_sim_worker) as ex:
      best_xA, _ = _es_evolve(
          ex, eval_A_exact, popA2, scA1, n_gens=30, sig0=0.05, sig_decay=0.15, seed=992, label="V4-A2-EXACT", t0=t0, n_elites=8, sparse_prob=0.50,
      )

    _init_sim_worker()
    _, infA, state_lo, recA = sim_takeoff(best_xA, record=True)
    print(f"[BEST A] {infA}", flush=True)
    assert state_lo is not None and recA is not None, f"Stage A failed: {infA}"

    popB = (
        [WARM_SEED_XB.copy()]
        + [WARM_SEED_XB + rng.normal(0.0, 0.18 * scB) for _ in range(95)]
        + [rng.normal(0.0, 0.28 * scB) for _ in range(32)]
    )
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers, initializer=_init_sim_worker, initargs=(state_lo,),
    ) as ex:
      best_xB, _ = _es_evolve(
          ex, eval_B, popB, scB, n_gens=45, sig0=0.20, sig_decay=0.10, seed=993, label="V4-B-POL", t0=t0, n_elites=10, sparse_prob=0.25,
      )

    _init_sim_worker(state_lo=state_lo)
    _, infB, state_pre, recB, q_td_nom = sim_flight(best_xB, state_lo=state_lo, record=True)
    print(f"[BEST B] {infB}", flush=True)
    assert state_pre is not None and recB is not None and q_td_nom is not None, f"Stage B failed: {infB}"
    recAB = {k: recA[k] + recB[k] for k in recA}
    i_lo_ab = len(recA["times"]) - 1

    popC1 = (
        [WARM_SEED_XC.copy()]
        + [WARM_SEED_XC + rng.normal(0.0, 0.20 * scC) for _ in range(95)]
        + [rng.normal(0.0, 0.30 * scC) for _ in range(32)]
    )
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers, initializer=_init_sim_worker, initargs=(state_lo, state_pre, recAB, i_lo_ab, q_td_nom),
    ) as ex:
      best_xC1, _ = _es_evolve(
          ex, eval_C_sim, popC1, scC, n_gens=35, sig0=0.22, sig_decay=0.12, seed=994, label="V4-C1-FREE", t0=t0, n_elites=10, sparse_prob=0.30,
      )

    popC2 = [best_xC1.copy(), WARM_SEED_XC.copy()] + [best_xC1 + rng.normal(0.0, 0.09 * scC) for _ in range(62)]
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers, initializer=_init_sim_worker, initargs=(state_lo, state_pre, recAB, i_lo_ab, q_td_nom),
    ) as ex:
      best_xC, _ = _es_evolve(
          ex, eval_C_exact, popC2, scC, n_gens=40, sig0=0.10, sig_decay=0.12, seed=995, label="V4-C2-EXACT", t0=t0, n_elites=8, sparse_prob=0.35,
      )

  lo_step = int(state_lo[2])
  pre_step = int(state_pre[2])
  rec_cont, i_lo, i_td = rollout_continuous(best_xA, best_xB, best_xC, lo_step, pre_step, q_td_nom)
  times = np.asarray(rec_cont["times"], dtype=np.float64)
  expected_n = int(round(TOTAL_DUR_S / 0.02)) + 1
  assert len(times) == expected_n and np.allclose(times, np.arange(expected_n) * 0.02, atol=1e-9)

  h = ThunderModelHelper(XML_PATH)
  audit = audit_rec(h, rec_cont, i_lo, i_td, strict=True)
  gates = check_gates(audit)
  _print_report(audit, gates)
  assert audit["max_self_penetration_m"] == 0.0, f"Self-collision must be exact 0.0, got {audit['max_self_penetration_m']:.6f} m"
  if not args.smoke:
    assert all(gates.values()), f"Audit gates failed ({sum(gates.values())}/{len(gates)} PASS)"

  if args.smoke:
    print(f"\n[SMOKE DONE] gates={sum(gates.values())}/{len(gates)} in {time.time() - t0:.1f}s", flush=True)
    return

  traj = {
      "root_pos_w": np.asarray(rec_cont["root_pos"], dtype=np.float32),
      "root_quat_w": np.asarray(rec_cont["root_quat"], dtype=np.float32),
      "root_lin_vel_w": np.asarray(rec_cont["rlv"], dtype=np.float32),
      "root_ang_vel_w": np.asarray(rec_cont["rav"], dtype=np.float32),
      "joint_pos": np.asarray(rec_cont["jpos"], dtype=np.float32),
      "joint_vel": np.asarray(rec_cont["jvel"], dtype=np.float32),
      "joint_names": np.array(h.joint_names, dtype="<U32"),
      "fps": np.array(50.0, dtype=np.float32),
  }
  for arr_k in ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w", "joint_pos", "joint_vel"):
    assert np.all(np.isfinite(traj[arr_k])), f"Non-finite values in {arr_k}"
  assert list(traj["joint_names"]) == h.joint_names

  npz_path = OUT_DIR / "thunder_v5_backflip_v4_base_50hz.npz"
  np.savez(
      npz_path,
      root_pos_w=traj["root_pos_w"],
      root_quat_w=traj["root_quat_w"],
      root_lin_vel_w=traj["root_lin_vel_w"],
      root_ang_vel_w=traj["root_ang_vel_w"],
      joint_pos=traj["joint_pos"],
      joint_vel=traj["joint_vel"],
      joint_names=traj["joint_names"],
      fps=traj["fps"],
  )
  quats_xyzw = traj["root_quat_w"][:, [1, 2, 3, 0]]
  csv_mat = np.concatenate([traj["root_pos_w"], quats_xyzw, traj["joint_pos"]], axis=1)
  csv_path = OUT_DIR / "thunder_v5_backflip_v4_base_50hz.csv"
  np.savetxt(csv_path, csv_mat, delimiter=",", fmt="%.7f")

  best_params = {
      "xA": [float(v) for v in best_xA],
      "xB": [float(v) for v in best_xB],
      "xC": [float(v) for v in best_xC],
      "lo_step": lo_step,
      "pre_step": pre_step,
      "q_td_nom": [float(v) for v in q_td_nom],
      "tau_c": TAU_C,
      "mu_g": MU_G,
      "kp_hip": KP_HIP,
      "kd_hip": KD_HIP,
  }
  audit["best_params"] = best_params
  audit["gates"] = gates
  audit["all_pass"] = all(gates.values())
  (OUT_DIR / "thunder_v5_backflip_v4_base_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
  (OUT_DIR / "best_params_v4.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")
  print(f"\nSaved V4 base trajectory files to {OUT_DIR} (all_pass={audit['all_pass']}, elapsed={time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
  main()
