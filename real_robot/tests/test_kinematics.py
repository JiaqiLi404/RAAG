from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from real_robot.kinematics import URDFKinematics, solve_damped_least_squares_ik


class KinematicsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.kinematics = URDFKinematics(
            "real_robot/assets/so101/so101_new_calib.urdf",
            "gripper_frame_link",
            ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
        )

    def test_numerical_ik_reaches_nearby_reachable_pose(self) -> None:
        initial = np.array([15.0, -55.0, 45.0, 25.0, 10.0])
        known_solution = initial + np.array([2.0, -3.0, 4.0, -2.0, 1.0])
        target = self.kinematics.forward_kinematics(known_solution)
        lower, upper = self.kinematics.joint_limits_deg()
        result = solve_damped_least_squares_ik(
            self.kinematics,
            initial,
            target,
            lower_limits_deg=lower,
            upper_limits_deg=upper,
        )
        self.assertTrue(result.converged)
        self.assertLess(result.position_error_m, 0.0015)
        self.assertLess(result.rotation_error_deg, 3.0)
        self.assertTrue(np.all(result.joints_deg >= lower))
        self.assertTrue(np.all(result.joints_deg <= upper))

    def test_many_poses_at_once_are_the_poses_one_by_one(self) -> None:
        joints = np.random.default_rng(0).uniform(-110.0, 110.0, (2000, 6))   # the gripper's is left out, as in a chunk
        joints[:20, :5] = 0.0
        joints[20:40, 2] = 0.0
        one_by_one = np.stack([self.kinematics.forward_kinematics(row) for row in joints])
        np.testing.assert_allclose(self.kinematics.forward_kinematics_batch(joints), one_by_one, rtol=0.0, atol=1e-13)
        self.assertEqual(self.kinematics.forward_kinematics_batch(np.zeros((0, 6))).shape, (0, 4, 4))
        with self.assertRaisesRegex(ValueError, "joints"):
            self.kinematics.forward_kinematics_batch(np.zeros((3, 4)))
        with self.assertRaisesRegex(ValueError, "joints"):
            self.kinematics.forward_kinematics_batch(np.zeros(5))

    def test_every_kind_of_joint(self) -> None:
        """A chain with a sliding joint and a continuous one, which the SO-101 has not."""
        with tempfile.TemporaryDirectory() as tmp:
            urdf = Path(tmp) / "arm.urdf"
            urdf.write_text("""<robot name="arm">
              <joint name="slide" type="prismatic"><parent link="base"/><child link="a"/><origin xyz="0 0 0.1"/><axis xyz="1 1 0"/></joint>
              <joint name="spin" type="continuous"><parent link="a"/><child link="b"/><origin xyz="0 0.2 0" rpy="0.3 0 0.1"/><axis xyz="0 1 2"/></joint>
              <joint name="weld" type="fixed"><parent link="b"/><child link="tool"/><origin xyz="0.05 0 0" rpy="0 0.2 0"/></joint>
            </robot>""", encoding="utf-8")
            kinematics = URDFKinematics(urdf, "tool", ["slide", "spin"], base_frame_name="base")
            joints = np.random.default_rng(1).uniform(-100.0, 100.0, (200, 2))
            one_by_one = np.stack([kinematics.forward_kinematics(row) for row in joints])
            np.testing.assert_allclose(kinematics.forward_kinematics_batch(joints), one_by_one, rtol=0.0, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
