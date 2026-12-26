import math
import unittest

import numpy as np
from support import FAULT_INSTRUCTION, standard_sensors

from longtail_drive.agent import CAMERAS, Agent
from longtail_drive.control.path_follower import PARK_SPEED
from longtail_drive.planning.maneuver import find_gaps, scan_row


class FaultResponseTests(unittest.TestCase):
    def setUp(self):
        self.agent = Agent()
        stations = (0, 100, 200)
        route = dict(
            world=[dict(x=x, y=0) for x in stations], gps=[dict(lat=0, lon=x / 111319.490793) for x in stations]
        )
        self.agent.reset(
            dict(
                sensors=standard_sensors(),
                navigation=dict(routes=dict(dense=route)),
                task=dict(type="navigate_to_destination", instruction=FAULT_INSTRUCTION),
            )
        )
        self.position = 10.0
        self.speed = 4.0

    def step(self, frame, missing_lidar=False, camera_stamp=None, parked_cars=False):
        dt = 0.05
        now = frame * dt

        def packet(data):
            return dict(timestamp=now, data=data)

        gps_x = self.position + self.agent.specs["gps"]["x"]
        sensors = dict(
            speed=packet([self.speed]),
            gps=packet([0, gps_x / 111319.490793, 0]),
            imu=packet([0, 0, 9.81, 0, 0, 0, math.pi / 2]),
        )
        sensors.update({key: packet(None) for key in CAMERAS})
        if camera_stamp is not None:
            sensors["front"]["timestamp"] = camera_stamp
        if not missing_lidar:
            points = np.zeros((0, 3))
            if parked_cars:
                # Fixed right-hand row with a clear gap. Provide ground and
                # body returns in the calibrated LiDAR frame at each tick.
                stations = np.r_[np.arange(14, 18.1, 0.35), np.arange(32, 36.1, 0.35)]
                x = np.repeat(stations - self.position, 2)
                xyz = np.column_stack((x, np.full(len(x), 3.0), np.tile([0.0, 1.7], len(stations))))
                lidar = self.agent.lidar
                points = (xyz - lidar.offset) @ lidar.rotation
            sensors["lidar"] = packet(points)
        cmd = self.agent._run_step(dict(simulation_time=now, sensors=sensors))
        # Longitudinal test plant on a clear straight road, including rolling drag.
        acc = 3.0 * cmd["throttle"] - 7.0 * cmd["brake"] - 0.35
        self.speed = max(0.0, self.speed + acc * dt)
        self.position += self.speed * dt
        return cmd

    def test_transient_outage_does_not_commit_to_pull_over(self):
        for frame in range(40):
            self.step(frame, missing_lidar=2 <= frame < 16)
        self.assertEqual(self.agent.mrm_state["phase"], "normal")

    def test_confirmed_outage_brakes_before_search_then_keeps_rolling(self):
        first_response = None
        for frame in range(145):
            cmd = self.step(frame, missing_lidar=frame >= 2)
            if self.agent.mrm_state["phase"] == "slow" and first_response is None:
                first_response = cmd
        self.assertIsNotNone(first_response)
        self.assertGreater(first_response["brake"], 0)
        self.assertEqual(first_response["throttle"], 0)
        self.assertEqual(self.agent.mrm_state["phase"], "search")
        self.assertGreater(self.speed, 0)
        self.assertLess(self.speed, PARK_SPEED + 0.5)

    def test_stale_camera_with_visible_bay_slows_before_parking(self):
        slowed = False
        used_reverse = False
        entered_forward = False
        parked_frame = None
        for frame in range(200):
            cmd = self.step(frame, camera_stamp=0.0, parked_cars=True)
            if cmd["reverse"]:
                used_reverse = True
            phase = self.agent.mrm_state["phase"]
            if phase == "slow" and not slowed:
                s = self.agent.path.progress
                self.assertTrue(find_gaps(scan_row(self.agent, s - 10, s + 40), min_gap=7.0))
                self.assertIsNone(self.agent.mrm_state["maneuver"])
                self.assertGreater(cmd["brake"], 0)
                slowed = True
            if phase == "park" and self.agent.mode == "park-forward":
                entered_forward = True
            if phase == "parked":
                parked_frame = frame
                break
        self.assertTrue(slowed)
        self.assertTrue(entered_forward)
        self.assertFalse(used_reverse)
        self.assertIsNotNone(parked_frame)
        self.assertLessEqual(parked_frame * 0.05, 8.0)

    def test_lidar_jamming_disables_lidar_and_keeps_head_in_parking_alive(self):
        for frame in range(180):
            dt = 0.05
            now = frame * dt
            gps_x = self.position + self.agent.specs["gps"]["x"]
            sensors = dict(
                speed=dict(timestamp=now, data=[self.speed]),
                gps=dict(timestamp=now, data=[0, gps_x / 111319.490793, 0]),
                imu=dict(timestamp=now, data=[0, 0, 9.81, 0, 0, 0, math.pi / 2]),
            )
            sensors.update({key: dict(timestamp=now, data=None) for key in CAMERAS})
            if frame >= 10:
                sensors["front"]["timestamp"] = 0.0
                # Dense jamming shell around ego on all 4 sides.
                ang = np.linspace(0, 2 * math.pi, 48, endpoint=False)
                xyz = np.column_stack((3.1 * np.cos(ang), 1.6 * np.sin(ang), np.full_like(ang, 1.2)))
                gnd = np.column_stack((np.linspace(-5, 15, 20), np.zeros(20), np.zeros(20)))
                pts = (np.vstack((gnd, xyz)) - self.agent.lidar.offset) @ self.agent.lidar.rotation
                sensors["lidar"] = dict(timestamp=now, data=pts)
            else:
                stations = np.r_[np.arange(14, 18.1, 0.35), np.arange(32, 36.1, 0.35)]
                x = np.repeat(stations - self.position, 2)
                xyz = np.column_stack((x, np.full(len(x), 3.0), np.tile([0.0, 1.7], len(stations))))
                pts = (xyz - self.agent.lidar.offset) @ self.agent.lidar.rotation
                sensors["lidar"] = dict(timestamp=now, data=pts)
            cmd = self.agent._run_step(dict(simulation_time=now, sensors=sensors))
            self.assertFalse(cmd["reverse"])
            acc = 3.0 * cmd["throttle"] - 7.0 * cmd["brake"] - 0.35
            self.speed = max(0.0, self.speed + acc * dt)
            self.position += self.speed * dt
            if frame >= 15:
                self.assertTrue(self.agent.lidar_disabled)
            if self.agent.mrm_state["phase"] == "parked":
                self.assertLessEqual((frame - 10) * dt, 8.0)
                return
        self.fail("Vehicle failed to park head-in within 8s under LiDAR jamming")

    def test_confirmation_while_stopped_does_not_apply_throttle(self):
        for frame in range(40):
            self.speed = 0.0
            cmd = self.step(frame, camera_stamp=0.0)
        self.assertEqual(self.agent.mrm_state["phase"], "slow")
        self.assertEqual(cmd["throttle"], 0)
        self.assertGreater(cmd["brake"], 0)


if __name__ == "__main__":
    unittest.main()
