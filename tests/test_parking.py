import math
import unittest
from types import SimpleNamespace

import numpy as np

from longtail_drive.behaviors.parking_maneuver import ParkingManeuver
from longtail_drive.control.controllers import SteeringModel
from longtail_drive.planning.maneuver import REAR_AXLE
from longtail_drive.planning.parking_alignment import correction_path, footprint_aligned


class DestinationParkingTest(unittest.TestCase):
    def setUp(self):
        self.agent = SimpleNamespace(
            steer=0.0,
            steer_model=SteeringModel(),
            last_reverse=False,
            obstacles=np.empty((0, 2)),
            memory_points=lambda **_: np.empty((0, 2)),
            trace=SimpleNamespace(write=lambda record: None),
        )

    def maneuver(self, centre, heading):
        park = ParkingManeuver(self.agent, centre, heading, 3.5, 12, "target")
        park.phase = "align"
        return park

    def test_parallel_but_outside_corrects_in_both_directions(self):
        # A public destination in a rotated world frame, with the vehicle
        # already stopped at its longitudinal coordinate, as in the failed run.
        centre = np.array([21.0, -45.0])
        target_heading = 1.2
        normal = np.array([-math.sin(target_heading), math.cos(target_heading)])
        for offset in (-0.35, 0.35):
            with self.subTest(offset=offset):
                park = self.maneuver(centre, target_heading)
                heading = target_heading + 0.01
                position = centre + offset * normal
                speed, dt = 0.0, 0.05
                for tick in range(600):
                    cmd = park.step(self.agent, tick * dt, speed, position, heading, dt, 0, 0)
                    if park.done:
                        break
                    self.agent.last_reverse = cmd["reverse"]
                    acceleration = 2 * cmd["throttle"] - 4 * cmd["brake"] - 0.25 * speed
                    speed = max(0.0, speed + acceleration * dt)
                    ds = speed * dt * (-1 if cmd["reverse"] else 1)
                    forward = np.array([math.cos(heading), math.sin(heading)])
                    rear = position + (REAR_AXLE + ds) * forward
                    heading += ds * cmd["steer"] * self.agent.steer_model.gain
                    position = rear - REAR_AXLE * np.array([math.cos(heading), math.sin(heading)])
                self.assertTrue(park.done)
                self.assertLess(np.linalg.norm(position - centre), 0.20)
                self.assertLessEqual(speed, 0.05)

    def test_heading_changes_footprint(self):
        self.assertTrue(footprint_aligned(0, 0, 0))
        self.assertFalse(footprint_aligned(0, 0, math.radians(5)))
        self.assertFalse(footprint_aligned(0, 0, math.pi))

    def test_short_gap_shunt_makes_bounded_progress(self):
        points = np.array([(x, y) for x in (-4.0, 4.0) for y in np.linspace(-1.0, 1.0, 11)])
        start = (0.12, 0.45, math.radians(0.47))
        gain = 0.85 * self.agent.steer_model.gain
        self.assertIsNone(correction_path(start, points, gain, REAR_AXLE, allow_partial=False))
        legs = correction_path(start, points, gain, REAR_AXLE)
        self.assertEqual(len(legs), 3)
        self.assertAlmostEqual(legs[-1][0][-1, 1], start[1] / 2)
        for poses, _ in legs:
            # Fore/aft extent, including front-corner swing while steering.
            extent = 2.45 * abs(np.cos(poses[:, 2])) + 1.07 * abs(np.sin(poses[:, 2]))
            self.assertLess(np.max(abs(poses[:, 0]) + extent), 4.0)

    def test_waits_for_clearance_before_attempting_a_shift(self):
        position = np.array([0.0, -0.4])
        park = self.maneuver(np.zeros(2), 0.0)
        self.agent.obstacles = np.array([[2.75, -0.4], [-2.75, -0.4]])
        for t in (0.0, 2.0, 25.0):
            cmd = park.step(self.agent, t, 0.0, position, 0.0, 0.05, 0, 0)
            self.assertEqual(cmd["brake"], 1)
            self.assertFalse(park.done)
            self.assertIsNone(park.correction)
        self.agent.obstacles = np.empty((0, 2))
        park.step(self.agent, 27.0, 0.0, position, 0.0, 0.05, 0, 0)
        self.assertIsNotNone(park.correction)
        # A return appears in the planned sweep while creeping.
        _, direction = park.correction.segments[0]
        self.agent.obstacles = np.array([[direction * 2.9, -0.4]])
        cmd = park.step(self.agent, 27.05, 0.1, position, 0.0, 0.05, 0, 0)
        self.assertEqual(cmd["brake"], 1)
        self.assertIsNone(park.correction)
