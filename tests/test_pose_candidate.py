"""Static geometry checks for the packaged thunder_v5.urdf symmetric X-stance POSE."""
from decimal import Decimal
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from thunder_lab3.assets.contract import (A_POSE, B_POSE, POSE, POSE_CONTACT_HEIGHT, POSE_SPAWN_HEIGHT,
    WHEEL_VELOCITY_LIMIT, packaged_urdf, validate_urdf)
from tools.audits.geometry_audit import URDF_SHA256, rotate, transform, vec


URDF = packaged_urdf()


class PoseCandidateTests(unittest.TestCase):
    @staticmethod
    def geometry(pose):
        root = ET.parse(URDF).getroot()
        bottoms, wheel_x, inclinations, knees = [], [], [], []
        for leg in ("fr", "fl", "rr", "rl"):
            current, anchors = np.eye(4), {}
            for part in ("hip", "thigh", "calf", "foot"):
                joint = root.find(f"joint[@name='{leg}_{part}_joint']")
                current = current @ transform(joint.find("origin"))
                anchors[part] = current[:3, 3].copy()
                motion = np.eye(4)
                motion[:3, :3] = rotate(vec(joint.find("axis")), pose[f"{leg}_{part}_joint"])
                current = current @ motion
            collision = root.find(f"link[@name='{leg}_foot_Link']/collision")
            frame = current @ transform(collision.find("origin"))
            cylinder = collision.find("geometry/cylinder")
            axis_z = frame[2, 2]
            extent = (float(cylinder.get("radius")) * np.sqrt(max(0., 1. - axis_z**2))
                      + float(cylinder.get("length")) * abs(axis_z) / 2)
            bottoms.append(frame[2, 3] - extent)
            wheel_x.append(frame[0, 3])
            thigh = anchors["calf"] - anchors["thigh"]
            inclinations.append(np.degrees(np.arctan2(thigh[0], -thigh[2])))
            upper = thigh[[0, 2]]
            lower = (anchors["foot"] - anchors["calf"])[[0, 2]]
            knees.append(np.degrees(np.arccos(np.clip(
                np.dot(-upper, lower) / np.linalg.norm(upper) / np.linalg.norm(lower), -1, 1))))
        return np.array(bottoms), np.array(wheel_x), np.array(inclinations), np.array(knees)

    def test_default_pose_is_x_mirrored_coplanar_soft_limited_and_packaged(self):
        self.assertEqual(packaged_urdf().name, "thunder_v5.urdf")
        report = validate_urdf(URDF, pose=POSE)
        self.assertEqual(report["sha256"], URDF_SHA256)
        self.assertAlmostEqual(report["total_urdf_mass_kg"], 49.152118914, places=5)
        self.assertAlmostEqual(report["wheel_velocity_limit"], WHEEL_VELOCITY_LIMIT, places=6)
        # Strict left/right mirror and front/rear X-mirror with two-decimal angles.
        for right, left in (("fr", "fl"), ("rr", "rl")):
            for part in ("hip", "thigh", "calf", "foot"):
                q = POSE[f"{right}_{part}_joint"]
                self.assertEqual(q, -POSE[f"{left}_{part}_joint"])
                self.assertEqual(Decimal(str(q)), Decimal(str(q)).quantize(Decimal(".01")))
        for part in ("hip", "thigh", "calf", "foot"):
            self.assertEqual(POSE[f"fr_{part}_joint"], -POSE[f"rr_{part}_joint"])
            self.assertEqual(POSE[f"fl_{part}_joint"], -POSE[f"rl_{part}_joint"])
        for name, (low, high) in report["joint_position_limits"].items():
            center, half = (low + high) / 2, .9 * (high - low) / 2
            self.assertLessEqual(abs(POSE[name] - center), half, name)
        bottoms, wheel_x, inclinations, knees = self.geometry(POSE)
        self.assertAlmostEqual(-bottoms.min(), POSE_CONTACT_HEIGHT, places=10)
        self.assertLess(np.ptp(bottoms), 1e-6)  # sub-micron 4-wheel coplanarity
        self.assertAlmostEqual(POSE_SPAWN_HEIGHT - POSE_CONTACT_HEIGHT, .02, places=10)
        # Front wheel leading edge (+0.10 m collision radius) clears 0.4410 m nose; symmetric wheelbase.
        self.assertGreater(wheel_x[0] + 0.10, 0.46)
        self.assertAlmostEqual(wheel_x[0], -wheel_x[2], places=4)
        self.assertAlmostEqual(wheel_x[0], wheel_x[1], places=6)
        self.assertAlmostEqual(inclinations[0], -inclinations[2], places=4)
        np.testing.assert_allclose(knees, knees[0], atol=1e-4, rtol=0.)

    def test_legacy_v4_positive_rear_calf_poses_are_rejected_by_new_limits(self):
        for legacy_pose in (A_POSE, B_POSE):
            with self.assertRaisesRegex(ValueError, "violates URDF range"):
                validate_urdf(URDF, pose=legacy_pose)


if __name__ == "__main__":
    unittest.main()
