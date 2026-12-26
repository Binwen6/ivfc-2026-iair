"""Regression on explicit terminal footprint corroboration."""

import math
import unittest
from types import SimpleNamespace

import numpy as np

from longtail_drive.behaviors.parking_maneuver import ParkingManeuver


class TerminalConfirmationTest(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.agent = SimpleNamespace(
            steer=0.0,
            last_reverse=True,
            request={},
            loc=SimpleNamespace(
                gnss_trusted=True,
                accepted_stamp=0.0,
                gps_offset=np.zeros(2),
                geo=SimpleNamespace(position=lambda lat, lon: np.array([lat, lon])),
                _compass_heading=lambda data: data[6] - math.pi / 2,
            ),
            trace=SimpleNamespace(write=self.events.append),
        )
        self.park = ParkingManeuver(self.agent, [0.0, 0.0], 0.0, 2.8, 6.0, "P1", explicit_destination=True)
        self.park.phase = "align"

    def fresh(self, t, raw_y, speed=0.0, *, stamp=None, yaw=0.0):
        stamp = t if stamp is None else stamp
        self.agent.loc.accepted_stamp = stamp
        self.agent.request = {
            "sensors": {
                "speed": {"timestamp": stamp, "data": [speed]},
                "gps": {"timestamp": stamp, "data": [0.0, raw_y, 0.0]},
                "imu": {"timestamp": stamp, "data": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, math.pi / 2 + yaw]},
            }
        }

    def step(self, t, speed=0.0):
        return self.park.step(self.agent, t, speed, np.array([0.0, 0.10]), 0.0, 0.05, 0.0, 0.0)

    def test_fused_inside_and_independent_position_outside_keeps_current_gear_and_brake(self):
        self.fresh(2.0, 0.35)
        c = self.step(2.0)
        self.assertEqual(self.park.phase, "align")
        self.assertEqual(c["brake"], 1.0)
        self.assertTrue(c["reverse"])
        self.assertEqual(self.events[-1]["reason"], "terminal footprint not corroborated")

    def test_only_continuously_new_stationary_samples_close_parking(self):
        self.fresh(0.0, 0.07)
        self.step(0.0)
        for i in range(1, 5):
            self.fresh(i * 0.05, 0.07, stamp=0.0)
            self.step(i * 0.05)
        self.assertEqual(self.park.phase, "align")
        for i in range(7):
            now = 0.30 + i * 0.05
            self.fresh(now, 0.07)
            c = self.step(now)
            self.assertEqual(c["brake"], 1.0)
            self.assertEqual(c["throttle"], 0.0)
        self.assertEqual(self.park.phase, "hold")
        self.assertEqual(self.events[-1]["ev"], "park_terminal_confirmed")

    def test_raw_heading_can_veto_a_nominally_inside_pose(self):
        self.fresh(1.0, 0.10, yaw=math.radians(1.5))
        self.assertEqual(self.step(1.0)["brake"], 1.0)
        self.assertEqual(self.park.phase, "align")
        self.assertEqual(self.events[-1]["reason"], "terminal footprint not corroborated")


if __name__ == "__main__":
    unittest.main()
