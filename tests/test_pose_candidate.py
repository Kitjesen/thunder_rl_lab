"""Static A/B geometry checks; these do not establish loaded stance stability."""
from pathlib import Path
from decimal import Decimal
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from thunder_lab3.assets.contract import (A_POSE,A_POSE_CONTACT_HEIGHT,A_POSE_SPAWN_HEIGHT,
    B_POSE,B_POSE_CONTACT_HEIGHT,B_POSE_SPAWN_HEIGHT,POSE,POSE_CONTACT_HEIGHT,POSE_SPAWN_HEIGHT,
    packaged_urdf,validate_urdf)
from tools.audits.geometry_audit import URDF_SHA256, rotate, transform, vec


URDF = Path(__file__).resolve().parents[1] / "source/thunder_lab3/assets/thunder/urdf/thunder_v4.urdf"


class PoseCandidateTests(unittest.TestCase):
    def test_candidate_keeps_asset_hips_and_all_soft_limits(self):
        report = validate_urdf(URDF, pose=B_POSE)
        self.assertEqual(report["sha256"], URDF_SHA256)
        self.assertAlmostEqual(report["total_urdf_mass_kg"], 45.8086)
        self.assertEqual(set(B_POSE), set(POSE))
        for name, q in B_POSE.items():
            if name.endswith(("_hip_joint", "_foot_joint")):
                self.assertEqual(q, POSE[name])
            if name in report["joint_position_limits"]:
                low, high = report["joint_position_limits"][name]
                center, half_range = (low + high) / 2, .9 * (high - low) / 2
                self.assertGreaterEqual(q, center - half_range, name)
                self.assertLessEqual(q, center + half_range, name)
        self.assertAlmostEqual(B_POSE_SPAWN_HEIGHT - B_POSE_CONTACT_HEIGHT, .02)

    @staticmethod
    def geometry(pose):
        root = ET.parse(URDF).getroot()
        bottoms, inclinations, knees = [], [], []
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
            thigh = anchors["calf"] - anchors["thigh"]
            inclinations.append(np.degrees(np.arctan2(thigh[0], -thigh[2])))
            upper=thigh[[0,2]];lower=(anchors['foot']-anchors['calf'])[[0,2]]
            knees.append(np.degrees(np.arccos(np.clip(np.dot(-upper,lower)/np.linalg.norm(upper)/np.linalg.norm(lower),-1,1))))
        return np.array(bottoms),np.array(inclinations),np.array(knees)

    def test_two_decimal_a_is_mirrored_bounded_and_geometrically_checked(self):
        report=validate_urdf(URDF,pose=A_POSE)
        self.assertEqual(report['sha256'],URDF_SHA256)
        for right,left in (('fr','fl'),('rr','rl')):
            for part in ('hip','thigh','calf','foot'):
                q=A_POSE[f'{right}_{part}_joint']
                self.assertEqual(q,-A_POSE[f'{left}_{part}_joint'])
                self.assertEqual(Decimal(str(q)),Decimal(str(q)).quantize(Decimal('.01')))
        for name,(low,high) in report['joint_position_limits'].items():
            center,half=(low+high)/2,.9*(high-low)/2
            self.assertLessEqual(abs(A_POSE[name]-center),half,name)
        bottoms,inclinations,knees=self.geometry(A_POSE)
        np.testing.assert_allclose(inclinations,[-45.98003016604069]*2+[-57.42610812106981]*2,atol=.2,rtol=0.)
        np.testing.assert_allclose(knees,[93.77147338813516]*2+[93.80510571610398]*2,atol=.6,rtol=0.)
        self.assertAlmostEqual(-bottoms.min(),A_POSE_CONTACT_HEIGHT)
        self.assertLess(abs(bottoms[0]-bottoms[1]),.00003)
        self.assertLess(abs(bottoms[2]-bottoms[3]),.000001)
        self.assertGreater(np.ptp(bottoms),.011)
        self.assertLess(np.ptp(bottoms),.012)
        self.assertAlmostEqual(A_POSE_SPAWN_HEIGHT-A_POSE_CONTACT_HEIGHT,.02)
        self.assertGreater(bottoms[2],bottoms[0]+.011)

    def test_wheel_collision_bottoms_are_level_at_candidate_contact_height(self):
        bottoms,inclinations,_=self.geometry(B_POSE)
        np.testing.assert_allclose(bottoms, -B_POSE_CONTACT_HEIGHT, atol=1e-10, rtol=0.)
        np.testing.assert_allclose(inclinations, [-45.980, -45.980, -57.426, -57.426], atol=.002, rtol=0.)
        # The 0.4 mm FL calf-origin offset requires unequal raw front angles.
        self.assertGreater(abs(B_POSE["fr_thigh_joint"] + B_POSE["fl_thigh_joint"]), .001)

    def test_default_pose_is_coplanar_mirrored_soft_limited_and_packaged(self):
        self.assertEqual(packaged_urdf().resolve(), URDF.resolve())
        report = validate_urdf(URDF, pose=POSE)
        self.assertEqual(report["sha256"], URDF_SHA256)
        for right, left in (("fr", "fl"), ("rr", "rl")):
            for part in ("hip", "thigh", "calf", "foot"):
                self.assertEqual(POSE[f"{right}_{part}_joint"], -POSE[f"{left}_{part}_joint"])
        for name, (low, high) in report["joint_position_limits"].items():
            center, half = (low + high) / 2, .9 * (high - low) / 2
            self.assertLessEqual(abs(POSE[name] - center), half, name)
        bottoms, _, _ = self.geometry(POSE)
        self.assertAlmostEqual(-bottoms.min(), POSE_CONTACT_HEIGHT, places=10)
        self.assertLess(np.ptp(bottoms), 5e-5)  # < 0.05 mm four-wheel coplanarity
        self.assertAlmostEqual(POSE_SPAWN_HEIGHT - POSE_CONTACT_HEIGHT, .02, places=10)


if __name__ == "__main__":
    unittest.main()
