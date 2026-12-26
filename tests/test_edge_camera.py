"""Validate camera occupation gates without competition geometry."""

import unittest
from unittest.mock import Mock

import numpy as np

from longtail_drive.perception.edge_camera import EdgeHistory, road_plane
from longtail_drive.perception.edge_visibility import GuideObservations
from longtail_drive.planning.reference_path import ReferencePath


class GuideCameraTests(unittest.TestCase):
    def test_observations_require_view_change_and_associate_in_world(self):
        history = EdgeHistory()
        edge = np.array([[3.2, -0.18]])
        self.assertEqual(len(history.observe(0.00, np.array([0.0, 0.0]), edge)), 0)
        self.assertEqual(len(history.observe(0.40, np.array([0.1, 0.0]), edge)), 0)
        self.assertEqual(len(history.observe(0.80, np.array([0.6, 0.0]), edge)), 1)
        self.assertEqual(len(history.occupied(3.19)), 1)
        self.assertEqual(len(history.occupied(3.21)), 0)

    def test_crossing_and_parallel_moving_edges_do_not_match(self):
        for velocity in ((0.0, 2.0), (1.2, 0.0)):
            history = EdgeHistory()
            for now in (0.0, 0.3, 0.6, 0.9):
                edge = np.array([[5.0, 0.2]]) + now * np.asarray(velocity)
                self.assertEqual(len(history.observe(now, np.array([3.0 * now, 0.0]), edge)), 0)

    def test_nonmatching_sensor_frame_is_not_processed(self):
        history = EdgeHistory()
        request = {
            "frame_id": 6,
            "sensors": {
                "front": dict(frame_id=5, timestamp=0.3, valid=True),
                "lidar": dict(frame_id=6, timestamp=0.3, valid=True),
            },
        }

        class NoProcessing:
            def __getattr__(self, name):
                raise AssertionError(name)

        self.assertEqual(
            len(
                history.collect(
                    request, 0.3, np.zeros(2), 0.0, Mock(), 0.0, dict(free=1), NoProcessing(), {}, np.empty((0, 2))
                )
            ),
            0,
        )

    def test_supported_road_plane_handles_both_mirrors_and_rejects_absence(self):
        x, y = np.meshgrid(np.arange(3.0, 13.0, 0.12), np.arange(0.0, 4.7, 0.12))
        for side in (-1, 1):
            points = np.column_stack((x.ravel(), y.ravel() * side, 0.01 * x.ravel() + side * 0.008 * y.ravel() - 0.22))
            np.testing.assert_allclose(road_plane(points, side), [0.01, 0.008, -0.22], atol=1e-12)
        self.assertIsNone(road_plane(points[:20], 1))

    def test_positive_vision_can_only_strengthen_close_edge_speed_preview(self):
        observations = GuideObservations()
        observations.see(0.60, np.empty((0, 2)), np.empty((0, 2)))
        path = ReferencePath([[0.0, 0.0], [60.0, 0.0]])
        guide = dict(free=1, face=-0.45, s1=40.0)
        common = (0.60, path, 18.0, 0.83, 0.83, 6.0, guide, np.empty((0, 2)), 0.0)
        self.assertIsNone(observations.preview(*common))
        preview = observations.preview(*common, visual_edges=np.array([[22.5, -0.34]]))
        self.assertLess(preview.speed_limit, 4.0)
        self.assertEqual(preview.clearance_offset, 0.0)


if __name__ == "__main__":
    unittest.main()
