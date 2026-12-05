"""Asset checks, default parallel all-elbow POSE, and historical reference poses."""
import hashlib
import math
import xml.etree.ElementTree as ET
from pathlib import Path

# Front-rear parallel all-elbow stance (>>) for thunder_v5.urdf:
# 0.17 mm 4-wheel coplanarity, front wheel leads nose (+4.16 cm @ R=100mm / +3.66 cm @ R=95mm),
# front/rear thigh inclination -28.76/-28.71 deg (0.05 deg match), knee 105.3 deg, H=0.4300 m.
POSE = {
    "fr_hip_joint": -0.12, "fr_thigh_joint": -0.89, "fr_calf_joint": 1.76,
    "fl_hip_joint": 0.12, "fl_thigh_joint": 0.89, "fl_calf_joint": -1.76,
    "rr_hip_joint": 0.12, "rr_thigh_joint": 1.92, "rr_calf_joint": -4.44,
    "rl_hip_joint": -0.12, "rl_thigh_joint": -1.92, "rl_calf_joint": 4.44,
    "fr_foot_joint": 0.0, "fl_foot_joint": 0.0, "rr_foot_joint": 0.0, "rl_foot_joint": 0.0,
}
POSE_CONTACT_HEIGHT = 0.4299778482135391
POSE_SPAWN_HEIGHT = POSE_CONTACT_HEIGHT + 0.02
WHEEL_VELOCITY_LIMIT = 37.699112
REAR_CALF_ELBOW_MAX_RAD = 5.65

# Previous symmetric X-mirror stance (><) kept for reference.
X_POSE = {
    "fr_hip_joint": -0.12, "fr_thigh_joint": -0.93, "fr_calf_joint": 1.96,
    "fl_hip_joint": 0.12, "fl_thigh_joint": 0.93, "fl_calf_joint": -1.96,
    "rr_hip_joint": 0.12, "rr_thigh_joint": 0.93, "rr_calf_joint": -1.96,
    "rl_hip_joint": -0.12, "rl_thigh_joint": -0.93, "rl_calf_joint": 1.96,
    "fr_foot_joint": 0.0, "fl_foot_joint": 0.0, "rr_foot_joint": 0.0, "rl_foot_joint": 0.0,
}
X_POSE_CONTACT_HEIGHT = 0.46064236667480085


def packaged_urdf() -> Path:
    """Return the absolute path to the packaged thunder_v5.urdf asset."""
    return (Path(__file__).resolve().parent / "thunder" / "urdf" / "thunder_v5.urdf").resolve()

# Historical thunder_v4.urdf poses kept for reference only (their positive rr_calf / negative rl_calf
# values are outside thunder_v5.urdf's rr [-6.28, 0] / rl [0, 6.28] calf limits).
A_POSE = {
    "fr_hip_joint": -0.12, "fr_thigh_joint": -0.68, "fr_calf_joint": 1.65,
    "fl_hip_joint": 0.12, "fl_thigh_joint": 0.68, "fl_calf_joint": -1.65,
    "rr_hip_joint": 0.12, "rr_thigh_joint": 2.53, "rr_calf_joint": 1.53,
    "rl_hip_joint": -0.12, "rl_thigh_joint": -2.53, "rl_calf_joint": -1.53,
    "fr_foot_joint": 0.0, "fl_foot_joint": 0.0, "rr_foot_joint": 0.0, "rl_foot_joint": 0.0,
}
A_POSE_CONTACT_HEIGHT = 0.39141468661229084
A_POSE_SPAWN_HEIGHT = A_POSE_CONTACT_HEIGHT + 0.02

# Match Go2 sagittal thigh inclinations while keeping Thunder hips and four
# collision-cylinder bottoms coplanar. This is not a dynamics-accepted stance.
# The small left/right differences compensate the shipped URDF geometry.
B_POSE = {
    "fr_hip_joint": -0.12, "fr_thigh_joint": -0.6816288926771933, "fr_calf_joint": 1.6077249836155703,
    "fl_hip_joint": 0.12, "fl_thigh_joint": 0.6832323255948514, "fl_calf_joint": -1.6076675490789363,
    "rr_hip_joint": 0.12, "rr_thigh_joint": 2.53173562031454, "rr_calf_joint": 1.5707300895549656,
    "rl_hip_joint": -0.12, "rl_thigh_joint": -2.531735620314802, "rl_calf_joint": -1.5707295539410544,
    "fr_foot_joint": 0.0, "fl_foot_joint": 0.0, "rr_foot_joint": 0.0, "rl_foot_joint": 0.0,
}
B_POSE_CONTACT_HEIGHT = 0.3845110587256438
B_POSE_SPAWN_HEIGHT = B_POSE_CONTACT_HEIGHT + 0.02


def validate_urdf(path, *, pose=None, verify_meshes=True):
    """Validate one complete pose; omission preserves the legacy NEWPOSE check."""
    pose = POSE if pose is None else pose
    if set(pose) != set(POSE):
        raise ValueError("Pose must specify precisely the 16 Thunder joints")
    for name, value in pose.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"Expected finite joint position: {name}={value!r}")
    path = Path(path).resolve(strict=True)
    root = ET.parse(path).getroot()
    moving = [j for j in root.findall("joint") if j.attrib["type"] != "fixed"]
    joints = {j.attrib["name"]: j for j in moving}
    if len(moving) != len(POSE) or set(joints) != set(POSE):
        raise ValueError(f"Expected precisely 16 NEWPOSE joints; got {sorted(joints)}")
    position_limits = {}
    wheel_velocity_limits = {}
    for name, q in pose.items():
        j = joints[name]
        expected_type = "continuous" if name.endswith("_foot_joint") else "revolute"
        if j.attrib["type"] != expected_type:
            raise ValueError(f"Expected {expected_type} joint: {name}")
        lim = j.find("limit")
        if lim is None or any(not math.isfinite(float(lim.attrib[key])) or float(lim.attrib[key]) <= 0
                              for key in ("effort", "velocity")):
            raise ValueError(f"Expected finite positive effort/velocity limits: {name}")
        if expected_type == "revolute":
            lower, upper = float(lim.attrib["lower"]), float(lim.attrib["upper"])
            if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper or not lower <= q <= upper:
                raise ValueError(f"Default pose violates URDF range: {name}={q}")
            position_limits[name] = (lower, upper)
        else:
            wheel_velocity_limits[name] = float(lim.attrib["velocity"])
    links = {v.attrib["name"] for v in root.findall("link")}
    children = {j.find("child").attrib["link"] for j in root.findall("joint")}
    bases = links - children
    if len(bases) != 1:
        raise ValueError(f"Expected one root link, got {bases}")
    meshes = []
    for mesh in root.findall(".//mesh"):
        filename = mesh.attrib["filename"]
        if "://" in filename:
            raise ValueError("Resolve URDF mesh URIs before this standalone import smoke")
        resolved = (path.parent / filename).resolve()
        if verify_meshes and not resolved.is_file():
            raise FileNotFoundError(resolved)
        if resolved not in meshes:
            meshes.append(resolved)
    total_mass = sum(float(m.attrib["value"]) for m in root.findall("./link/inertial/mass"))
    if not math.isfinite(total_mass) or total_mass <= 0:
        raise ValueError("Invalid total URDF mass")
    return {"urdf": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "root_link": next(iter(bases)), "total_urdf_mass_kg": total_mass,
            "joint_names": list(joints), "mesh_count": len(meshes),
            "joint_position_limits": position_limits,
            "wheel_velocity_limits": wheel_velocity_limits,
            "wheel_velocity_limit": min(wheel_velocity_limits.values())}
