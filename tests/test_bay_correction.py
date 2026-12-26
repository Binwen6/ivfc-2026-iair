"""Interior reverse targets and a bounded correction after a live veto."""

import math
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest import TestCase

import numpy as np

from longtail_drive.behaviors.parking_maneuver import ParkingManeuver
from longtail_drive.control.controllers import SteeringModel
from longtail_drive.planning.maneuver import plan_parallel
from longtail_drive.planning.parking_alignment import path_clear


def scene():
    trace = []
    a = NS(
        review_mode="active",
        trace=NS(write=trace.append),
        loc=NS(gnss_trusted=True, innovation=0.01),
        mrm_state={"observed_stop": True},
        obstacle_time=8.0,
        obstacles=np.array([[6.0, 3.0]]),
        tracks=[],
        last_reverse=False,
        steer=0.0,
        steer_model=SteeringModel(),
        memory_points=lambda **kw: np.empty((0, 2)),
    )
    with nullcontext():
        obj = ParkingManeuver(a, np.zeros(2), 0.0, 3.29, 8.60, "mrm")
    obj.mrm_uses_map = True
    obj.mrm_alignment_origin = obj.centre
    return a, obj, trace


def align(a, park, t, xy=(-1.53, -0.25), yaw=-1.82, fresh=True):
    a.obstacle_time = t
    return park._align_destination(
        a, t, 0.0, np.asarray(xy), math.radians(yaw), 0.05, mrm=True, pose_reliable=fresh, station=70.0
    )


class SlotTests(TestCase):
    def test_no_retry_without_reliable_pose_or_while_traffic_moves(self):
        for missing in ["pose", "traffic", "near", "uncertain", "outside", "disabled"]:
            a, p, _ = scene()
            p.alignment_interrupted = p.mrm_alignment_attempted = True
            if missing == "traffic":
                a.tracks = [dict(moving=True, center=np.zeros(2))]
            if missing == "uncertain":
                a.loc.innovation = 0.38
            if missing == "disabled":
                p.keep_interior = False
            xy = (-0.5, -0.25) if missing == "near" else (-1.5, -0.45) if missing == "outside" else (-1.5, -0.25)
            command = align(a, p, 8.0, xy, fresh=missing != "pose")
            if missing == "pose":
                self.assertEqual((command["throttle"], command["brake"]), (0.0, 1.0))
            else:
                self.assertIsNone(command)
            self.assertIsNone(p.correction)
            self.assertEqual(p.alignment_retries, 0)

    def test_no_interior_choice_without_clearance(self):
        points = np.array([[x, -0.90] for x in np.r_[np.linspace(-8.8, -4.3, 55), np.linspace(4.3, 8.8, 55)]])
        ends = np.array([(sign * 4.3, y) for sign in (-1.0, 1.0) for y in np.arange(-0.9, 0.9, 0.1)])
        points = np.vstack((points, ends))
        raw = plan_parallel(points[::2], 3.29, 1.55, 1.0 / (0.95 * SteeringModel().gain))
        new = plan_parallel(points[::2], 3.29, 1.55, 1.0 / (0.95 * SteeringModel().gain), interior_points=points)
        self.assertGreater(abs(raw[2]), abs(new[2]))
        self.assertTrue(path_clear(new[4], points))
        self.assertGreaterEqual(new[5], 0.24)
        veto = plan_parallel(
            points[::2],
            3.29,
            1.55,
            1.0 / (0.95 * SteeringModel().gain),
            interior_points=np.vstack((points, [[0.0, 0.0]])),
        )
        self.assertEqual(raw[:3], veto[:3])
