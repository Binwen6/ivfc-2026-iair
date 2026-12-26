import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from support import standard_sensors

from longtail_drive.agent import CAMERAS, Agent


class ParkingNoticeTests(unittest.TestCase):
    def setUp(self):
        self.agent = Agent()
        route = dict(
            world=[dict(x=x, y=0) for x in (0, 30, 60)], gps=[dict(lat=0, lon=x / 111319.49) for x in (0, 30, 60)]
        )
        self.task = dict(
            type="park_at_destination",
            task_id="slot",
            active=True,
            destination=dict(id="P0", x=50, y=3),
            unavailable_destination_ids=[],
        )
        self.agent.reset(dict(navigation=dict(routes=dict(dense=route)), sensors=standard_sensors(), task=self.task))

    def test_repeated_packet_or_unrelated_closure_preserves_maneuver(self):
        old = self.agent.behaviour
        self.agent._update_task(dict(self.task, unavailable_destination_ids=["P3"]))
        self.agent._update_task(dict(self.task, instruction="Park in the assigned space"))
        self.assertIs(old, self.agent.behaviour)

    def test_same_target_revoked_reissued_and_deactivated(self):
        self.agent._update_task(dict(self.task, unavailable_destination_ids=["P0"]))
        self.assertIn("P0", self.agent.behaviour.unavailable)
        revoked = self.agent.behaviour
        self.agent._update_task(dict(self.task, unavailable_destination_ids=["P0", "P2"]))
        self.assertIs(revoked, self.agent.behaviour)
        self.agent._update_task(self.task)
        self.assertNotIn("P0", self.agent.behaviour.unavailable)
        self.agent._update_task(dict(self.task, active=False))
        self.assertIsNone(self.agent.behaviour)
        self.agent._update_task(self.task)
        self.assertIsNotNone(self.agent.behaviour)

    def test_withdrawn_target_in_reverse_brakes_until_fresh_stop(self):
        self.agent.behaviour.maneuver = SimpleNamespace(phase="reverse")
        self.agent.last_reverse = True
        self.agent._update_task(dict(self.task, unavailable_destination_ids=["P0"]))
        self.assertTrue(self.agent.parking_change_pending_stop)

        def tick(now, stamp, speed):
            def packet(data):
                return dict(timestamp=now, data=data)

            sensors = dict(
                speed=dict(timestamp=stamp, data=[speed]),
                lidar=packet(np.empty((0, 3))),
                gps=packet([0, 0, 0]),
                imu=packet([0, 0, 9.81, 0, 0, 0, math.pi / 2]),
            )
            sensors.update({camera: packet(None) for camera in CAMERAS})
            return self.agent._run_step(dict(simulation_time=now, sensors=sensors))

        with patch.object(self.agent.behaviour, "step", return_value=None) as resume:
            with patch.object(
                self.agent, "_safe_stop", return_value=dict(steer=0.0, throttle=0.0, brake=1.0, reverse=False)
            ):
                guarded = tick(0.9, 0.9, 0.4)
                self.assertEqual((guarded["reverse"], guarded["brake"]), (True, 1.0))
            with patch.object(self.agent.loc, "update", return_value=False):
                self.assertTrue(tick(0.95, 0.95, 0.3)["reverse"])
            self.assertTrue(tick(0.95, 0.95, 0.3)["reverse"])
            for now, stamp, speed in [(1.0, 1.0, 0.3), (1.2, 0.9, 0.0)]:
                cmd = tick(now, stamp, speed)
                self.assertEqual((cmd["reverse"], cmd["brake"], cmd["throttle"]), (True, 1.0, 0.0))
                resume.assert_not_called()
            tick(1.25, 1.25, 0.0)
            self.assertFalse(self.agent.parking_change_pending_stop)
            resume.assert_called_once()


if __name__ == "__main__":
    unittest.main()
