"""Parking alignment beside fixed obstacles with unequal bumper clearance."""

import math
import unittest
from types import SimpleNamespace

import numpy as np

from longtail_drive.behaviors.parking_maneuver import ParkingManeuver
from longtail_drive.control.controllers import SteeringModel
from longtail_drive.perception.lidar import EGO_HALF_LENGTH, EGO_HALF_WIDTH
from longtail_drive.planning.maneuver import REAR_AXLE
from longtail_drive.planning.parking_alignment import correction_path, footprint_aligned, path_clear


def bumper_points(left, right):
    return np.array([(x, y) for x in (left, right) for y in np.linspace(-1.1, 1.1, 13)])


def bumper_clearance(poses, left, right):
    x, _, yaw = np.asarray(poses).T
    extent = EGO_HALF_LENGTH * abs(np.cos(yaw)) + EGO_HALF_WIDTH * abs(np.sin(yaw))
    return float(np.min(np.minimum(x - extent - left, right - x - extent)))


class AsymmetricParkingTest(unittest.TestCase):
    def test_alignment_completes_with_unequal_bumper_clearance(self):
        left, right = -3.25, 4.4
        points = bumper_points(left, right)
        for side in (-1, 1):
            with self.subTest(side=side):
                start = (0.35, side * 0.22, side * math.radians(5))
                agent = SimpleNamespace(
                    steer=0.0,
                    steer_model=SteeringModel(),
                    last_reverse=False,
                    obstacles=points,
                    memory_points=lambda **_: np.empty((0, 2)),
                    trace=SimpleNamespace(write=lambda _: None),
                )
                curvature = 0.85 * agent.steer_model.gain
                legs = correction_path(start, points, curvature, REAR_AXLE, allow_partial=False)
                self.assertIsNotNone(legs)
                self.assertEqual(len(legs), 3)
                np.testing.assert_allclose(legs[0][0][0], start, atol=1e-12)
                np.testing.assert_allclose(legs[-1][0][-1], 0, atol=1e-12)
                self.assertGreater(bumper_clearance(np.concatenate([poses for poses, _ in legs]), left, right), 0.20)

                park = ParkingManeuver(agent, np.zeros(2), 0.0, 3.5, right - left, "target")
                park.phase = "align"
                position = np.array(start[:2])
                heading, speed, dt = start[2], 0.0, 0.05
                for tick in range(100):
                    cmd = park.step(agent, tick * dt, speed, position, heading, dt, 0, 0)
                    self.assertGreater(bumper_clearance([[*position, heading]], left, right), 0.20)
                    if park.done:
                        break
                    agent.last_reverse = cmd["reverse"]
                    acceleration = 2 * cmd["throttle"] - 4 * cmd["brake"] - 0.25 * speed
                    speed = max(0.0, speed + acceleration * dt)
                    ds = speed * dt * (-1 if cmd["reverse"] else 1)
                    forward = np.array([math.cos(heading), math.sin(heading)])
                    rear = position + (REAR_AXLE + ds) * forward
                    heading += ds * cmd["steer"] * agent.steer_model.gain
                    position = rear - REAR_AXLE * np.array([math.cos(heading), math.sin(heading)])
                self.assertTrue(park.done)
                self.assertTrue(footprint_aligned(*position, heading))
                self.assertLess(abs(position[1]), 0.10)
                self.assertLessEqual(speed, 0.05)

    def test_alignment_still_refuses_when_neither_bumper_allows_a_shunt(self):
        points = bumper_points(-2.8, 2.8)
        start = (0.0, 0.22, math.radians(5))
        self.assertTrue(path_clear(np.array([start]), points))
        curvature = 0.85 * SteeringModel().gain
        self.assertIsNone(correction_path(start, points, curvature, REAR_AXLE))
