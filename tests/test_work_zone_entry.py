"""Targeted real Agent._drive entry checks for guide spacing."""

import math
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from support import standard_sensors

from longtail_drive.agent import Agent
from longtail_drive.geometry import EARTH_RADIUS_M


class RightShiftEntryTests(unittest.TestCase):
    def make(self, mode, ground_edge=3.0):
        agent = Agent()
        world = [dict(x=x, y=0.0, z=0.0, yaw=0.0) for x in (0.0, 50.0, 100.0)]
        gps = [dict(lat=0.0, lon=math.degrees(r["x"] / EARTH_RADIUS_M), z=0.0) for r in world]
        with nullcontext():
            agent.reset(
                dict(sensors=standard_sensors(), navigation=dict(routes=dict(dense=dict(world=world, gps=gps))))
            )
        agent._corridor_window = Mock(return_value=(-2.9, 2.9))
        agent._fusion_bounds = lambda s: (np.full_like(s, -2.9), np.full_like(s, 2.9))
        agent._guide_line = Mock(return_value=dict(face=-0.37, free=1, target=0.84, peak=-0.4, s0=11.0, s1=41.0))
        agent.map = SimpleNamespace(stop_signs=[])
        agent.trace = Mock()
        agent.d_cmd = agent.work_zone_ordinary_cmd = 0.84
        agent.loc.gnss_trusted = True
        agent.loc.position = np.array([18.0, 0.84])
        xs = np.arange(14.0, 35.0, 0.14)
        row = np.column_stack((xs, np.full(len(xs), -0.37)))
        xx, yy = np.meshgrid(np.arange(14.0, 32.0, 0.15), np.arange(-1.0, ground_edge, 0.12))
        return agent, row, np.column_stack((xx.ravel(), yy.ravel()))

    def command(self, agent, row, ground, now, additional=()):
        agent.last_time = agent.obstacle_time = now
        agent.guide_observations.see(now, row, ground)
        agent.obstacles = np.vstack((row, additional)) if len(additional) else row
        return agent._drive(now, 3.1, agent.loc.position, 0.0, 18.0, 0.84, 0.05, 0.0, goal_s=95.0)

    def paired(self, mode, ground_edge=3.0):
        a, row, ground = self.make(mode, ground_edge)
        for t in (9.6, 9.8, 10.0):
            cmd = self.command(a, row, ground, t)
        return a, row, ground, cmd

    def test_missing_outer_ground_keeps_ordinary_target(self):
        a, _, _, _ = self.paired("active", 1.43)
        self.assertAlmostEqual(a.d_target, 0.84)

    def test_no_release_of_existing_dynamic_hold_or_emergency(self):
        for mode in ("off", "active"):
            a, row, ground, _ = self.paired(mode)
            # Cross behind the construction edge and enter both possible corridors.
            a.tracks = [
                dict(
                    center=np.array([21.0, -0.9]),
                    lo=np.array([20.8, -1.1]),
                    hi=np.array([21.2, -0.7]),
                    velocity=np.array([0.0, 2.3]),
                    moving=True,
                    time=10.2,
                    hmax=1.8,
                    points=np.array([[21.0, -0.9]]),
                )
            ]
            p = self.command(a, row, ground, 10.2)
            self.assertEqual(p["throttle"], 0.0)
            self.assertGreater(p["brake"], 0.0)
            a.tracks = []
            p = self.command(a, row, ground, 10.4, [(20.85, 0.84)])
            self.assertEqual((a.why, p["throttle"], p["brake"]), ("emergency", 0.0, 1.0))

    def test_right_obstacle_vetoes_added_width(self):
        a, row, ground, _ = self.paired("active")
        p = self.command(a, row, ground, 10.2, [(19.0, 2.01)])
        self.assertAlmostEqual(a.d_target, 0.84)
        self.assertEqual((a.why, p["throttle"], p["brake"]), ("emergency", 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
