"""Early construction observations never override driving safety gates."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import test_edge_visibility as reference

from longtail_drive.perception.edge_camera import EdgeHistory


class EarlyCameraTests(unittest.TestCase):
    def setUp(self):
        context = reference.GuideControlPriorityTests()
        context.setUp()
        self.agent = context.agent
        self.command = context.command
        self.confirmed = np.array([[22.5, -0.25], [22.67, -0.25]])

    def test_camera_still_collects_while_predicted_crossing_brakes(self):
        self.agent.guide_camera.collect = Mock(return_value=self.confirmed)
        self.agent.tracks = [
            dict(
                center=np.array([22.45, -0.45]),
                lo=np.array([22.29, -0.64]),
                hi=np.array([22.61, -0.26]),
                moving=True,
                velocity=np.array([0.0, 2.3]),
            )
        ]
        with patch("longtail_drive.agent.local_shift") as apply_shift:
            control = self.command(2.0)
        self.agent.guide_camera.collect.assert_called_once()
        apply_shift.assert_not_called()
        self.assertEqual(self.agent.why, "yield")
        self.assertEqual(control["throttle"], 0.0)
        self.assertGreater(control["brake"], 0.0)

    def test_mismatched_rgb_does_not_create_evidence_even_while_lidar_guides(self):
        # The last RGB packet is one full tick behind a current LiDAR packet.
        self.agent.request = dict(
            frame_id=200,
            sensors={
                "front": dict(valid=True, frame_id=199, timestamp=9.95, data=None),
                "lidar": dict(valid=True, frame_id=200, timestamp=10.0, data=None),
            },
        )
        with (
            patch("longtail_drive.perception.edge_camera.camera_edges") as edges,
            patch("longtail_drive.agent.local_shift") as apply_shift,
        ):
            self.command(7.0, perception_age=0.05)
        edges.assert_not_called()
        apply_shift.assert_not_called()
        self.assertEqual(self.agent.guide_camera_count, 0)
        self.assertEqual(self.agent.why, "guide-close-preview")

    def test_stale_aggregate_uses_no_camera_even_if_history_contains_an_edge(self):
        self.agent.guide_camera.confirmed.append((9.8, self.confirmed))
        with patch("longtail_drive.agent.local_shift") as apply_shift:
            command = self.command(7.0, perception_age=0.09)
        apply_shift.assert_not_called()
        self.assertEqual(self.agent.guide_camera_count, 0)
        self.assertEqual(command["brake"], 0.0)
        self.assertIsNone(self.agent.guide_visibility)

    def test_interrupted_or_changed_edge_discards_unexpired_old_observations(self):
        for old_reference in [(9.2, 1, -0.46), (9.8, -1, -0.46), (9.8, 1, 0.18)]:
            with self.subTest(old_reference=old_reference):
                history = EdgeHistory()
                history.confirmed.append((9.75, self.confirmed))
                self.agent.guide_camera_reference = old_reference
                self.agent.guide_camera = history
                with patch("longtail_drive.agent.local_shift") as apply_shift:
                    self.command(7.0)
                self.assertIsNot(self.agent.guide_camera, history)
                self.assertFalse(self.agent.guide_camera.confirmed)
                apply_shift.assert_not_called()


if __name__ == "__main__":
    unittest.main()
