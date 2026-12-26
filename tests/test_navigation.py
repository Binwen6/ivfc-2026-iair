"""Test decisions with unchanged sensors and several opaque episode labels."""

import math
import unittest
from contextlib import nullcontext
from unittest.mock import Mock

import numpy as np
from support import standard_sensors

from longtail_drive.agent import CAMERAS, Agent
from longtail_drive.behaviors.meeting import Meeting
from longtail_drive.behaviors.narrow_passage import find_bay
from longtail_drive.planning.maneuver import _retreat_blocked
from longtail_drive.planning.reference_path import ReferencePath


def setup_agent(label, length=90.0):
    a = Agent()
    route = dict(
        world=[dict(x=x, y=0.0) for x in (0.0, length / 2.0, length)],
        gps=[dict(lat=0.0, lon=x / 111319.490793) for x in (0.0, length / 2.0, length)],
    )
    with nullcontext():
        a.reset(
            dict(
                sensors=standard_sensors(),
                navigation=dict(routes=dict(dense=route)),
                task=dict(type="navigate_to_destination", task_id=label),
            )
        )
    a.trace = Mock()
    return a


def frame(a, index, row=True, speed=2.0):
    time = index * 0.05
    at = 3.0 + speed * time

    def packet(data):
        return dict(frame_id=index, timestamp=time, data=data)

    sensors = dict(
        speed=packet([speed]),
        gps=packet([0, (at + a.specs["gps"]["x"]) / 111319.490793, 0]),
        imu=packet([0, 0, 9.81, 0, 0, 0, math.pi / 2]),
    )
    sensors.update({key: packet(None) for key in CAMERAS})
    xyz = np.empty((0, 3))
    if row:
        x = np.arange(11.0, 32.0, 0.25) - at
        xyz = np.array([(u, -1.6, h) for u in x for h in (0.0, 0.8)])
    sensors["lidar"] = packet((xyz - a.lidar.offset) @ a.lidar.rotation)
    result = a._run_step(dict(simulation_time=time, sensors=sensors, frame_id=index))
    return result, a.v_target, a.why, a.d_target


class NavigationTests(unittest.TestCase):
    labels = ("S3-example", "S4-example", "99146a2a99", None)

    def test_same_control_with_opaque_task_id(self):
        decisions = []
        for label in self.labels:
            agent = setup_agent(label)
            rows = [frame(agent, i) for i in range(1, 9)]
            self.assertTrue(agent._meeting_active())
            self.assertLessEqual(rows[-1][1], 3.5)
            self.assertGreater(rows[-1][3], 0.0)
            self.assertIsNone(agent.guide)
            decisions.append(rows)
        for result in decisions[1:]:
            self.assertEqual(result, decisions[0])

    def test_no_special_speed_for_short_unobstructed_route(self):
        a = setup_agent("S3-example")
        _, speed, why, _ = frame(a, 1, row=False)
        self.assertEqual((speed, why), (8.0, "cruise"))
        self.assertFalse(a._hold_short_of_goal(0.05, 87.0, 90.0))

    def test_lamp_applies_for_all_identifiers_and_cannot_override_a_stop(self):
        for label in self.labels:
            a = setup_agent(label)
            a.map = object()
            a.lights.speed = Mock(return_value=0.0)
            cmd, speed, why, _ = frame(a, 1, row=False)
            self.assertEqual((speed, why), (0.0, "red-light"))
            self.assertGreater(cmd["brake"], 0.0)
            self.assertEqual(cmd["throttle"], 0.0)
            a.lights.speed.assert_called_once()

    def test_long_construction_route_and_parking_excluded(self):
        for length, parking in [(250.0, False), (90.0, True)]:
            a = setup_agent("anonymous", length)
            if parking:
                a.behaviour = object()
            self.assertFalse(a._meeting_eligible())
        a = setup_agent("anonymous")
        a.mrm_enabled = True
        self.assertFalse(a._meeting_eligible())

    def test_stationary_scan_replays_and_short_objects_do_not_arm(self):
        x = np.arange(6.0, 22.0, 0.2)
        for end, stamp, junction, width in [
            (22.0, 1.0, False, 1.5),
            (10.0, None, False, 1.5),
            (22.0, None, True, 1.5),
            (22.0, None, False, 0.48),
        ]:
            meeting = Meeting()
            pts = x[x <= end]
            for t in (1.0, 1.05, 1.10, 1.15):
                meeting.observe(
                    t,
                    t if stamp is None else stamp,
                    0.0,
                    pts,
                    np.full_like(pts, -width),
                    (-1.75, 1.75),
                    np.full(50, junction),
                )
            self.assertFalse(meeting.active(1.15, 0.0))

    def test_near_goal_wait_requires_a_real_meeting_and_traffic(self):
        a = setup_agent("anonymous")
        for i in range(1, 6):
            frame(a, i)
        self.assertFalse(a._hold_short_of_goal(2.0, 86.9, 90.0))
        a.oncoming_t = 1.0
        self.assertTrue(a._hold_short_of_goal(2.0, 86.9, 90.0))
        self.assertFalse(a._hold_short_of_goal(7.0, 86.9, 90.0))
        a._reset_route_state()
        self.assertFalse(a._meeting_recent(7.0))
        self.assertIsNone(a.goal_hold_since)

    def test_change_of_route_projects_before_the_next_control(self):
        a = setup_agent("anonymous")
        next_route = ReferencePath([[2.0, 0.0], [90.0, 0.0]])
        a.detour = Mock(done=False, failed=False, retreating=False)

        def resume(agent, *args):
            agent.path = next_route
            agent._build_corridor(next_route)
            agent.detour.done = True

        a.detour.step.side_effect = resume
        a.squeeze_since = 1.0
        frame(a, 1, row=False)
        self.assertAlmostEqual(next_route.progress, 1.1, delta=0.1)
        self.assertIsNone(a.squeeze_since)

    def test_stop_dwell_restarts_after_creep_and_adjacent_lanes_merge(self):
        a = setup_agent("anonymous")
        a.map = Mock(stop_signs=[(24.0, 1.0, 0.0), (24.05, 3.5, 0.0), (30.0, 2.0, math.pi)])
        for now, speed in ((0.0, 0.0), (0.8, 0.2), (1.0, 0.0), (1.6, 0.0)):
            self.assertEqual(a._stop_sign_speed(now, 21.0, speed), 0.0)
        self.assertEqual(len(a.stop_cache[1]), 1)
        self.assertIsNone(a._stop_sign_speed(2.05, 21.0, 0.0))

    def test_retreat_rechecks_rear_obstacles_traffic_and_freshness(self):
        a = setup_agent("opaque")
        frame(a, 1, row=False, speed=0.0)
        a.loc.gnss_trusted = True
        position = np.array([4.0, 0.0])

        def blocked():
            return _retreat_blocked(a, 0.05, 0.0, position, 0.0)

        self.assertFalse(blocked())
        a.obstacles = np.array([[0.5, 0.0]])
        self.assertTrue(blocked())
        a.obstacles = np.empty((0, 2))
        a.tracks = [
            dict(
                center=np.array([-7.0, 0.5]),
                velocity=np.array([8.0, 0.0]),
                moving=True,
                hi=np.array([-5.0, 1.0]),
                lo=np.array([-9.0, -1.0]),
            )
        ]
        self.assertTrue(blocked())
        a.tracks.clear()
        a.obstacle_time = -0.2
        self.assertTrue(blocked())

    def test_tight_meeting_keeps_room_until_the_lead_moves_away(self):
        narrow = Meeting(confirmed=True, width=2.6)
        self.assertEqual(narrow.stopping_gap(1.0, -2.0, 2.6), 9.0)
        self.assertEqual(narrow.stopping_gap(12.0, 0.0, 2.6), 9.0)
        self.assertEqual(narrow.stopping_gap(12.0, 1.2, 2.0), 2.0)
        self.assertEqual(narrow.stopping_gap(32.0, 0.0, 2.6), 2.6)
        self.assertEqual(Meeting(confirmed=True, width=3.4).stopping_gap(12.0, 0.0, 2.6), 2.6)

    def test_observed_bay_preferred_to_empty_shoulder_on_either_side(self):
        for sign in (1.0, -1.0):
            a = setup_agent("opaque")
            frame(a, 1, row=False, speed=0.0)
            x = np.arange(14.0, 52.0, 0.25)
            wall = np.column_stack((x, np.full_like(x, sign * 1.25)))
            a.memory_points = Mock(return_value=wall)
            a.obstacles = wall
            station, offset = find_bay(a, 40.0)
            self.assertGreater(offset * sign, 2.0)
            self.assertGreater(station, 3.0)
            self.assertLess(station, 11.2)

    def test_long_funnel_looks_back_only_on_a_continuous_trail(self):
        a = setup_agent("opaque", 110.0)
        frame(a, 1, row=False, speed=0.0)
        x = np.arange(13.5, 74.0, 0.25)
        wall = np.column_stack((x, np.full_like(x, -0.85)))
        nose = np.arange(58.0, 62.0, 0.25)
        wall = np.vstack([wall, np.column_stack((nose, np.full_like(nose, 0.9)))])
        a.loc.position[:] = (56.0, 0.44)
        a.memory_points = Mock(return_value=wall)
        a.obstacles = wall
        trail = [(s, 0.44, 0.0) for s in np.arange(0.0, 56.1, 0.5)]
        for incomplete in ([], trail[:25] + trail[60:], trail[:-12]):
            a.crumbs = incomplete
            self.assertGreater(find_bay(a, 56.0)[1], 0.0)
        a.crumbs = trail
        station, offset = find_bay(a, 56.0)
        self.assertLess(offset, -2.0)
        self.assertAlmostEqual(station, 7.5, delta=0.6)
        traffic = np.arange(54.0, 58.0, 0.25)
        a.obstacles = np.vstack((wall, np.column_stack((traffic, np.full_like(traffic, 2.1)))))
        station, offset = find_bay(a, 56.0)
        self.assertLess(offset, -2.0)
        self.assertAlmostEqual(station, 7.5, delta=0.6)
