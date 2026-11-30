from __future__ import annotations

import unittest

import cv2
import numpy as np

from real_robot.calibration.handeye import (
    HAND_EYE_METHODS,
    solve_eye_in_hand,
    solve_eye_to_hand,
)
from real_robot.calibration.transforms import invert_transform, make_transform
from real_robot.perception.annotate import intersect_ray_with_plane


class GeometryTests(unittest.TestCase):
    def _random_transform(self, rng: np.random.Generator) -> np.ndarray:
        rotation, _ = cv2.Rodrigues(rng.normal(0.0, 0.8, 3))
        return make_transform(rotation, rng.uniform(-0.2, 0.2, 3))

    def test_plane_intersection(self) -> None:
        point = intersect_ray_with_plane(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0]), 0.0)
        np.testing.assert_allclose(point, [0.0, 0.0, 0.0], atol=1e-12)

    def test_handeye_conventions_with_exact_synthetic_data(self) -> None:
        rng = np.random.default_rng(123)
        base_camera = self._random_transform(rng)
        tool_board = self._random_transform(rng)
        base_tools = np.asarray([self._random_transform(rng) for _ in range(16)])
        camera_boards = np.asarray(
            [invert_transform(base_camera) @ base_tool @ tool_board for base_tool in base_tools]
        )
        eye_to_hand, _ = solve_eye_to_hand(base_tools, camera_boards, HAND_EYE_METHODS["PARK"])
        np.testing.assert_allclose(eye_to_hand["T_base_camera"], base_camera, atol=1e-9)
        np.testing.assert_allclose(eye_to_hand["T_tool_board"], tool_board, atol=1e-9)

        tool_camera = self._random_transform(rng)
        base_board = self._random_transform(rng)
        camera_boards = np.asarray(
            [invert_transform(tool_camera) @ invert_transform(base_tool) @ base_board for base_tool in base_tools]
        )
        eye_in_hand, _ = solve_eye_in_hand(base_tools, camera_boards, HAND_EYE_METHODS["PARK"])
        np.testing.assert_allclose(eye_in_hand["T_tool_camera"], tool_camera, atol=1e-9)
        np.testing.assert_allclose(eye_in_hand["T_base_board"], base_board, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
