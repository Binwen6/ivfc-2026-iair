"""Check the construction visibility guard on geometries."""

import math
import unittest
from unittest.mock import Mock

import numpy as np
from support import standard_sensors

from longtail_drive.agent import Agent
from longtail_drive.control.controllers import SteeringModel
from longtail_drive.geometry import EARTH_RADIUS_M, planar_rotation
from longtail_drive.perception.edge_visibility import GuideObservations, checked_offset
from longtail_drive.planning.reference_path import ReferencePath


def fixture(
    yaw,
    side,
    forward=4.5,
    margin=0.18,
    complete_ground=True,
    opposing_object=False,
    moving_low_object=False,
    stale=False,
):
    rot = planar_rotation(yaw)
    path = ReferencePath(np.array([[0.0, 0.0], [65.0, 0.0]]) @ rot.T)
    station = 18.0
    p = np.array([station, 1.0 * side]) @ rot.T
    low_x = station + forward + np.linspace(0.0, 0.17, 12)
    low = np.column_stack((low_x, np.full(len(low_x), side * (1.0 - 1.07 - margin))))
    ground_x = station + np.arange(-3.0 if complete_ground else 0.1, 6.0, 0.08)
    ground = np.column_stack((ground_x, np.full(len(ground_x), 2.12 * side))) @ rot.T
    observations = GuideObservations()
    for index, timestamp in enumerate((0.0, 0.2, 0.4, 0.6)):
        motion = np.array([index * 0.35, 0.0]) if moving_low_object else np.zeros(2)
        observations.see(timestamp, (low + motion) @ rot.T, ground)
    now = 0.83 if stale else 0.60
    high = np.array([[station + 4.2, 2.26 * side]]) @ rot.T if opposing_object else np.empty((0, 2))
    preview = observations.preview(
        now, path, station, side, side, 7.0, dict(free=side, face=-0.46 * side, s1=49.0), high, yaw
    )
    if preview is None:
        return preview, None
    command = checked_offset(
        preview, path, station, 5.25, side, side, 7.0, p, yaw, 0.0, 0.0, 0.15, SteeringModel(), (-3.0, 3.0)
    )
    return preview, command


class GuideVisibilityTests(unittest.TestCase):
    def test_temporal_edge_and_ground_allow_only_a_small_swept_offset(self):
        for yaw in (-2.1, 0.7, 2.9):
            for side in (-1.0, 1.0):
                with self.subTest(yaw=yaw, side=side):
                    preview, command = fixture(yaw, side)
                    self.assertEqual(preview.ground_cells, preview.required_cells)
                    self.assertLessEqual(preview.clearance_offset, 0.10)
                    self.assertTrue(0.005 < side * command < 0.025)

    def test_occluded_ground_keeps_same_steer_and_slows_for_observation(self):
        preview, command = fixture(1.9, 1.0, complete_ground=False)
        self.assertLess(preview.ground_cells, preview.required_cells)
        self.assertEqual(preview.clearance_offset, 0.0)
        self.assertLess(preview.speed_limit, 4.0)
        self.assertIsNone(command)

    def test_opposite_object_blocks_steering_even_with_ground_present(self):
        preview, command = fixture(-1.6, -1.0, opposing_object=True)
        self.assertEqual(preview.ground_cells, preview.required_cells)
        self.assertIsNone(command)

    def test_motion_and_stale_geometry_never_count_as_positive_support(self):
        self.assertEqual(fixture(1.3, 1.0, moving_low_object=True), (None, None))
        self.assertEqual(fixture(1.3, 1.0, stale=True), (None, None))

    def test_clearance_overlap_brakes_without_trying_to_widen_the_sweep(self):
        preview, command = fixture(1.1, 1.0, forward=2.7, margin=0.01)
        self.assertEqual(preview.speed_limit, 0.0)
        self.assertIsNone(command)


class GuideControlPriorityTests(unittest.TestCase):
    def setUp(self):
        self.agent = Agent()
        world = [dict(x=x, y=0.0, z=0.0, yaw=0.0) for x in (0.0, 50.0, 100.0)]
        gps = [dict(lat=0.0, lon=math.degrees(p["x"] / EARTH_RADIUS_M), z=0.0) for p in world]
        self.agent.reset(
            dict(sensors=standard_sensors(), navigation=dict(routes=dict(dense=dict(world=world, gps=gps))))
        )
        self.agent._corridor_window = Mock(return_value=(-3.0, 3.0))
        self.agent._guide_line = Mock(return_value=dict(face=-0.46, free=1, target=1.0, peak=-0.6, s0=12.0, s1=49.0))
        self.agent.last_time = self.agent.obstacle_time = 10.0
        self.agent.d_cmd = 1.0
        self.agent.loc.gnss_trusted = True
        self.position = np.array([18.0, 1.0])
        self.agent.loc.position = self.position
        low = np.column_stack((np.linspace(22.5, 22.67, 12), np.full(12, -0.25)))
        ground = np.column_stack((np.linspace(15.0, 23.95, 120), np.full(120, 2.12)))
        for now in (9.4, 9.6, 9.8, 10.0):
            self.agent.guide_observations.see(now, low, ground)

    def command(self, speed, perception_age=0.0):
        return self.agent._drive(10.0, speed, self.position, 0.0, 18.0, 1.0, 0.05, perception_age, goal_s=90.0)

    def test_navigation_uses_preview_when_unobstructed_and_fresh(self):
        command = self.command(7.0)
        self.assertEqual(self.agent.why, "guide-close-preview")
        self.assertGreater(command["brake"], 0.0)
        self.assertGreater(command["steer"], 0.0)

    def test_public_moving_track_still_yields_in_a_guided_lane(self):
        self.agent.tracks = [
            dict(
                center=np.array([22.45, -0.45]),
                lo=np.array([22.29, -0.64]),
                hi=np.array([22.61, -0.26]),
                moving=True,
                velocity=np.array([0.0, 2.3]),
            )
        ]
        command = self.command(2.0)
        self.assertEqual(self.agent.why, "yield")
        self.assertIsNone(self.agent.guide_visibility)
        self.assertEqual(command["throttle"], 0.0)
        self.assertGreater(command["brake"], 0.0)

    def test_independent_emergency_brakes_fully(self):
        self.agent.obstacles = np.array([[21.1, 1.0]])
        command = self.command(7.0)
        self.assertEqual(self.agent.why, "emergency")
        self.assertIsNone(self.agent.guide_visibility)
        self.assertEqual((command["throttle"], command["brake"]), (0.0, 1.0))

    def test_old_sensor_fusion_does_not_dispatch_the_preview(self):
        self.command(7.0, perception_age=0.09)
        self.assertIsNone(self.agent.guide_visibility)


if __name__ == "__main__":
    unittest.main()
