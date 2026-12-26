"""Confirm that SDK timestamps cannot make an old acquisition frame look current."""

import unittest
from unittest.mock import Mock

from longtail_drive.agent import Agent


class AcquisitionClockTests(unittest.TestCase):
    def setUp(self):
        self.agent = Agent.__new__(Agent)
        self.agent.specs = {"gps": {}, "front": {}}
        self.agent.trace = Mock()
        self.agent.mrm_frame_dt = 0.05
        self.agent.mrm_stale_source_frames = ()

    def ages(self, gps_frame, camera_frame, timestamp=5.0):
        req = {
            "frame_id": 100,
            "sensors": {
                "gps": {"frame_id": gps_frame, "timestamp": timestamp},
                "front": {"frame_id": camera_frame, "timestamp": timestamp},
            },
        }
        return self.agent._mrm_confirmation_ages(req, 5.0, 5.0 - timestamp, 5.0 - timestamp)

    def test_fresh_timestamp_on_stale_camera_is_retained_as_a_perception_fault(self):
        self.assertEqual(self.ages(100, 90), (0.0, 0.5))
        self.assertEqual(self.agent.mrm_stale_source_frames, ("front",))
        self.assertEqual(self.ages(100, 100), (0.0, 0.0))
        self.assertEqual(self.agent.mrm_stale_source_frames, ())

    def test_gps_source_age_is_independent_of_healthy_perception(self):
        self.assertEqual(self.ages(90, 100), (0.5, 0.0))

    def test_consistent_acquisition_clocks_preserve_the_measured_age(self):
        self.assertEqual(self.ages(90, 90, timestamp=4.5), (0.5, 0.5))
        self.agent.trace.write.assert_not_called()
