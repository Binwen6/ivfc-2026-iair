"""Check safe local lateral shifts using independent geometry fixtures."""

import unittest

import numpy as np

from longtail_drive.control.controllers import SteeringModel
from longtail_drive.geometry import planar_rotation
from longtail_drive.perception.edge_visibility import GuideObservations
from longtail_drive.planning.reference_path import ReferencePath
from longtail_drive.planning.work_zone_clearance import local_shift


def fixture(side, yaw, mode):
    rotation = planar_rotation(yaw)
    path = ReferencePath(np.array([[0.0, 0.0], [70.0, 0.0]]) @ rotation.T)
    d, s = side * 0.84, 20.0
    position = np.array([s, d]) @ rotation.T
    x = np.arange(-2.0, 11.0, 0.13)
    obstacle = np.column_stack((s + x, np.full(len(x), -0.46 * side)))
    if mode == "opposing":
        obstacle = np.vstack((obstacle, [25.0, 2.03 * side]))
    fused = np.array([[26.0, -0.332 * side], [26.15, -0.30 * side], [26.30, -0.33 * side]])
    if mode == "too-close":
        fused[:, 0] -= 4.0
    xx, yy = np.meshgrid(
        s + np.arange(3.8 if mode == "occluded" else -4.0, 12.0, 0.10), side * np.arange(1.50, 2.4, 0.04)
    )
    ground = np.column_stack((xx.ravel(), yy.ravel())) @ rotation.T
    observed = GuideObservations()
    for t in (0.0, 0.2, 0.4, 0.6):
        observed.see(t, np.empty((0, 2)), ground)
    road = sorted((side * -4.0, side * (2.02 if mode == "road-limit" else 4.0)))
    return local_shift(
        0.6,
        observed,
        fused @ rotation.T,
        path,
        s,
        d,
        d,
        4.0,
        position,
        yaw,
        side,
        obstacle @ rotation.T,
        road,
        4.2,
        0.0,
        0.0,
        0.15,
        SteeringModel(),
    )


class GuideClearanceTests(unittest.TestCase):
    def test_supported_mirrors_increase_oriented_minimum(self):
        for side in (-1, 1):
            for yaw in (-1.9, 0.0, 2.2):
                with self.subTest(side=side, yaw=yaw):
                    shift, status = fixture(side, yaw, "open")
                    self.assertEqual(status, "clearance-shift")
                    self.assertTrue(0.065 <= side * shift.offset <= 0.16)
                    self.assertGreaterEqual(shift.new_margin - shift.ordinary_margin, 0.075)

    def test_missing_new_strip_or_body_obstacle_vetoes_shift(self):
        cases = {
            "occluded": "open-strip-4-of-5",
            "opposing": "planned-clearance-veto",
            "road-limit": "outside-road",
            "too-close": "edge-too-close-or-absent",
        }
        for mode, expected in cases.items():
            with self.subTest(mode=mode):
                self.assertEqual(fixture(1, 0.7, mode), (None, expected))

    def test_half_second_floating_point_jitter_does_not_clear_actual_ground_frames(self):
        observed = GuideObservations()
        ground = np.array([[5.0, 1.2], [5.1, 1.2]])
        for t in (20.0, 20.5000000075, 21.000000015):
            observed.see(t, np.empty((0, 2)), ground)
        self.assertEqual(len(observed.frames), 3)
        observed.see(21.65, np.empty((0, 2)), ground)
        self.assertEqual(len(observed.frames), 1)


if __name__ == "__main__":
    unittest.main()
