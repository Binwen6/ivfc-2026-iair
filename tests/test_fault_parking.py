"""Compare unchanged reverse path tracking under bounded steering perturbations."""

import math
from types import SimpleNamespace as NS
from unittest import TestCase

import numpy as np

from longtail_drive.control.controllers import SteeringModel
from longtail_drive.control.path_follower import PathFollower
from longtail_drive.planning.hybrid_astar import _advance
from longtail_drive.planning.maneuver import REAR_AXLE, two_arc


def rollout(radius, lateral, gain, precise):
    start, path = two_arc(radius, lateral, 0.0)
    car = NS(steer=0.0, steer_model=SteeringModel())
    tracker = PathFollower([(path, -1)], lookahead=0.50 if precise else 1.6, close_terminal=precise)
    pose = np.array([*start, 0.0])
    speed = wheel = 0.0
    for k in range(700):
        ctl = tracker.step(car, k * 0.05, speed, pose[:2], pose[2], 0.05)
        if tracker.done:
            err = pose - path[-1]
            return dict(along=float(err[0]), lateral=float(err[1]), yaw_deg=math.degrees(err[2]), seconds=0.05 * k)
        wheel = 0.25 * wheel + 0.75 * ctl["steer"]
        speed = max(0.0, speed + 0.05 * (3.0 * ctl["throttle"] - 6.8 * ctl["brake"] - 0.32 - 0.32 * speed))
        ds = -speed * 0.05 if ctl["reverse"] else speed * 0.05
        turn = ds * wheel * car.steer_model.gain * gain
        dx, dy = _advance(pose[2], ds, turn, REAR_AXLE)
        pose += np.array([dx, dy, turn])
    raise RuntimeError("controller failed to settle")


class FaultParkingTests(TestCase):
    def test_nominal_kinematic_error_decreases(self):
        for gain in [0.9, 1.0, 1.1]:
            old = rollout(4.74, 3.32, gain, False)
            new = rollout(4.74, 3.32, gain, True)
            for key in ["along", "lateral", "yaw_deg"]:
                self.assertLess(abs(new[key]), abs(old[key]), (gain, key))
