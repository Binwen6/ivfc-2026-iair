"""Public sensor fixtures for the stop, local restart and in-bay correction."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_fault_bay import opendrive, parking_context
from test_fault_restart import trial

from longtail_drive.behaviors.fault_pullover import (
    _mrm_local_motion_ready,
    _mrm_stationary_search_clear,
)


class ObservedStopTests(unittest.TestCase):
    def test_transient_camera_stall_never_commits(self):
        _, log, _ = trial(True, speed=4.0, transient=True)
        self.assertFalse(any(evt.get("ev") == "mrm_confirm" for evt in log))

    def test_old_acquisition_frame_invalidates_local_clock_despite_current_timestamps(self):
        _, _, agent = trial(True)
        for name in ("imu", "lidar", "speed"):
            with self.subTest(name=name):
                state = {"slow_stationary": (5.0, 6.0)}
                with patch.dict(agent.request["sensors"][name], {"frame_id": 5}):
                    self.assertFalse(_mrm_local_motion_ready(agent, state, 6.0))
                    self.assertNotIn("slow_stationary", state)

    def test_gnss_outage_only_permits_limited_odometry_and_clear_corridor(self):
        _, _, agent = trial(True)
        agent.obstacle_time = 10.0
        agent.obstacles = np.empty((0, 2))
        agent.tracks = []
        agent.loc.last_imu_stamp = 10.0
        agent.loc.accepted_stamp = 5.0
        agent.loc.distance_since_fix = 15.0
        args = (agent, 10.0, 5.0, np.array([20.0, 0.0]), 0.0, 20.0, 0.0)
        self.assertFalse(_mrm_stationary_search_clear(*args))
        self.assertTrue(_mrm_stationary_search_clear(*args, allow_odometry=True))
        agent.loc.distance_since_fix = 30.0
        self.assertFalse(_mrm_stationary_search_clear(*args, allow_odometry=True))
        agent.loc.distance_since_fix = 15.0
        agent.obstacles = np.array([[24.0, 0.0]])
        self.assertFalse(_mrm_stationary_search_clear(*args, allow_odometry=True))


class BayRefinementTests(unittest.TestCase):
    def context(self):
        agent, park = parking_context(opendrive(shoulder=3.5))
        xs = np.r_[np.arange(23.0, 26.61, 0.2), np.arange(36.6, 40.21, 0.2)]
        agent.obstacles = np.array([(x, 1.75 + d) for x in xs for d in (2.4, 3.2, 4.1)])
        agent.memory_points = lambda **kwargs: agent.obstacles
        agent.tracks = []
        agent.loc = SimpleNamespace(innovation=0.0, gnss_trusted=True)
        agent.mrm_state["observed_stop"] = True
        return agent, park

    def test_one_sided_or_obstructed_gap_cannot_trigger_longitudinal_refit(self):
        for one_sided in (True, False):
            with self.subTest(one_sided=one_sided):
                agent, park = self.context()
                if one_sided:
                    agent.obstacles = agent.obstacles[agent.obstacles[:, 0] < 30.0]
                else:
                    agent.obstacles = np.vstack((agent.obstacles, [33.8, 5.25]))
                target = park._refit_mrm_target(agent, 0.0, park.centre, 0.0, 30.0)
                self.assertAlmostEqual(target[0], park.centre[0])

    def test_contradictory_heading_and_stale_pose_preserve_target(self):
        agent, park = self.context()
        target = park._refit_mrm_target(agent, 0.0, park.centre, math.radians(12.0), 30.0)
        self.assertIs(target, park.centre)
        park._align_destination(agent, 0.0, 0.0, park.centre, 0.0, 0.05, mrm=True, pose_reliable=False, station=30.0)
        self.assertIs(park.mrm_alignment_origin, park.centre)


if __name__ == "__main__":
    unittest.main()
