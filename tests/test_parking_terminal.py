"""Regression tests for a viable final pose in the same specified parking bay."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from longtail_drive.behaviors.parking_maneuver import ParkingManeuver
from longtail_drive.control.controllers import SteeringModel
from longtail_drive.control.path_follower import PathFollower
from longtail_drive.planning.maneuver import REAR_AXLE
from longtail_drive.planning.parking_alignment import (
    correction_path,
    feasible_terminal_shunt,
    footprint_aligned,
    swept_clearance,
)

CURVATURE = 0.85 * SteeringModel().gain


def obstacle(bumper):
    return np.column_stack((np.full(40, bumper), np.linspace(-1.05, 1.05, 40)))


def driving_state(points):
    events = []
    data = SimpleNamespace(
        steer=0.0,
        last_reverse=False,
        steer_model=SteeringModel(),
        obstacle_time=0.0,
        loc=SimpleNamespace(gnss_trusted=True, innovation=0.02),
        obstacles=points,
        tracks=[],
        trace=SimpleNamespace(write=events.append),
        memory_points=lambda **_: np.empty((0, 2)),
    )
    return data, events


def parking(agent, explicit=True):
    obj = ParkingManeuver(agent, np.zeros(2), 0.0, 2.85, 6.0, "target", explicit_destination=explicit)
    obj.phase = "align"
    return obj


class TestTerminalShunt(unittest.TestCase):
    def test_mirrored_nearest_bumper_changes_feasibility_inside_original_envelope(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                start = (-direction * 0.8, -0.2, direction * math.radians(1.35))
                points = obstacle(direction * 2.56)
                self.assertIsNone(correction_path(start, points, CURVATURE, REAR_AXLE))
                shunt = feasible_terminal_shunt(start, points, CURVATURE, REAR_AXLE)
                self.assertIsNotNone(shunt)
                np.testing.assert_allclose(shunt[-1][0][-1], (-direction * 0.14, 0.0, 0.0), atol=1e-10)
                self.assertTrue(footprint_aligned(*shunt[-1][0][-1]))
                self.assertGreater(swept_clearance(np.vstack([s for s, _ in shunt]), points), 0.20)

    def test_terminal_fallback_requires_explicit_trusted_fresh_observed_conflict(self):
        start = (0.8, -0.20, math.radians(-1.35))
        for label in ("admit", "stale_lidar", "untrusted_gnss", "moving_actor", "memory_only", "gap"):
            with self.subTest(label=label):
                agent, events = driving_state(obstacle(-2.56))
                if label == "stale_lidar":
                    agent.obstacle_time = -0.20
                if label == "untrusted_gnss":
                    agent.loc.gnss_trusted = False
                if label == "moving_actor":
                    agent.tracks = [dict(moving=True, center=np.array([5.0, 0.0]))]
                if label == "memory_only":
                    agent.obstacles = np.empty((0, 2))
                    agent.memory_points = lambda **_: obstacle(-2.56)
                obj = parking(agent, explicit=label != "gap")
                result = obj._align_destination(agent, 0.0, 0.0, np.asarray(start[:2]), start[2], 0.05)
                self.assertEqual(bool([ev for ev in events if ev["ev"] == "park_terminal_shunt"]), label == "admit")
                if label != "admit":
                    self.assertEqual(result["brake"], 1.0)
                    self.assertEqual(result["throttle"], 0.0)

    def test_active_shift_releases_plan_if_observation_becomes_stale(self):
        points = obstacle(-2.56)
        agent, events = driving_state(points)
        obj = parking(agent)
        pos = np.array([0.8, -0.20])
        yaw = math.radians(-1.35)
        obj._align_destination(agent, 0.0, 0.0, pos, yaw, 0.05)
        self.assertTrue(obj.shifted_terminal)
        answer = obj._align_destination(agent, 0.17, 0.1, pos, yaw, 0.05)
        self.assertEqual(answer["brake"], 1.0)
        self.assertIsNone(obj.correction)
        self.assertFalse(obj.shifted_terminal)

    def test_shifted_last_leg_closes_shortfall_from_discrete_end(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                poses = np.column_stack((direction * np.linspace(-0.58, -0.14, 7), np.zeros((7, 2))))
                pos = np.array([-direction * 0.245, 0.0])
                self.assertFalse(footprint_aligned(*pos, 0.0))
                agent, _ = driving_state(np.empty((0, 2)))
                ordinary = PathFollower([(poses, direction)], v_max=0.55, lookahead=0.65)
                self.assertEqual(ordinary.step(agent, 0.0, 0.0, pos, 0.0, 0.05)["brake"], 1.0)
                shifted = PathFollower([(poses, direction)], v_max=0.55, lookahead=0.65, close_terminal=True)
                self.assertGreater(shifted.step(agent, 0.0, 0.0, pos, 0.0, 0.05)["throttle"], 0.0)
                self.assertEqual(shifted.step(agent, 0.05, 0.20, pos, 0.0, 0.05)["throttle"], 0.0)
                self.assertEqual(shifted.step(agent, 0.10, 0.0, poses[-1, :2], 0.0, 0.05)["brake"], 1.0)

    def test_existing_valid_shunt_takes_precedence(self):
        points = obstacle(-4.0)
        agent, events = driving_state(points)
        obj = parking(agent)
        with patch(
            "longtail_drive.behaviors.parking_maneuver.feasible_terminal_shunt",
            side_effect=AssertionError("unexpected fallback"),
        ):
            obj._align_destination(agent, 0.0, 0.0, np.array([0.8, -0.2]), math.radians(-1.35), 0.05)
        self.assertIsNotNone(obj.correction)
        self.assertFalse(any(ev["ev"] == "park_terminal_shunt" for ev in events))

    def test_both_endpoints_obstructed_or_no_supported_points(self):
        start = (0.8, -0.2, math.radians(-1.35))
        both = np.vstack((obstacle(-2.56), obstacle(2.56)))
        self.assertIsNone(feasible_terminal_shunt(start, both, CURVATURE, REAR_AXLE))
        self.assertIsNone(feasible_terminal_shunt(start, np.empty((0, 2)), CURVATURE, REAR_AXLE))


if __name__ == "__main__":
    unittest.main()
