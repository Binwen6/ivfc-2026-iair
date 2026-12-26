"""Measured turnout fixtures. No competition data or case name is used."""

import unittest
from types import SimpleNamespace as NS

import numpy as np

from longtail_drive.behaviors.turnout import Turnouts, passing_occupied
from longtail_drive.control.path_follower import PathFollower
from longtail_drive.planning import hybrid_astar as bay_search
from longtail_drive.planning.maneuver import REAR_AXLE
from longtail_drive.planning.parking_alignment import swept_clearance
from longtail_drive.planning.reference_path import ReferencePath


def parked_rows(wing=1, length=4.55, side=1.30):
    pieces = []
    for i in range(-3, 7):
        for sign in (1.0, -1.0):
            if i == 0 and sign == wing:
                continue
            cx = 36.8 + 7.11 * i
            for x in [cx - length / 2, cx + length / 2]:
                pieces += [(x, sign * y) for y in np.arange(side, side + 1.8, 0.12)]
            for y in [side, side + 1.8]:
                pieces += [(x, sign * y) for x in np.arange(cx - length / 2, cx + length / 2, 0.15)]
    return np.array(pieces)


def setup():
    return NS(
        path=ReferencePath(np.array([[x, 0.0] for x in np.arange(0.0, 110.0, 0.5)])),
        tracks=[],
        loc=NS(gnss_trusted=True),
        last_reverse=False,
        meeting=NS(width=2.6),
        corr_junction=np.zeros(120, bool),
    )


class TurnoutEvidence(unittest.TestCase):
    def observe(self, wing=1, stale=False, width=2.6, junction=False, occupied=False):
        agent = setup()
        agent.meeting.width = width
        agent.corr_junction[:] = junction
        pts = parked_rows(wing)
        if occupied:
            pts = np.vstack((pts, [[36.8, wing * 2.85]]))
        t = Turnouts()
        for j in range(6):
            now = 10.0 + 0.2 * j
            agent.obstacle_time = 10.0 if stale else now
            agent.speed_observed_at = now
            t.observe(agent, now, 35.0 + j * 0.4, *pts.T)
        return t

    def test_two_sided_opening(self):
        for sign in [-1, 1]:
            t = self.observe(sign)
            s, d = t.choose(11.0, 46.0, 0.0, lambda x, y: True)
            self.assertAlmostEqual(s, 36.8, delta=0.20)
            self.assertEqual(d, sign * 2.7)

    def test_memory_is_never_clearance(self):
        t = self.observe()
        self.assertIsNone(t.choose(11.0, 46.0, 0.0, lambda x, y: False))
        self.assertIsNone(t.choose(11.0, 46.0, 40.0, lambda x, y: True))
        self.assertIsNone(t.choose(60.0, 46.0, 0.0, lambda x, y: True))
        for case in [dict(stale=True), dict(width=3.0), dict(junction=True), dict(occupied=True)]:
            self.assertIsNone(self.observe(**case).choose(11.0, 46.0, 0.0, lambda x, y: True), case)

    def test_offset_wall_and_opposing_car(self):
        a = setup()
        rows = np.stack((np.arange(12.0, 32.0, 0.5), np.full(40, -0.90)), axis=1)
        for sign in [1, -1]:
            p = rows * [1.0, sign]
            self.assertTrue(passing_occupied(a, 7.0, 0.0, *p.T))
            self.assertFalse(passing_occupied(a, 7.0, 0.44 * sign, *p.T))
            self.assertTrue(passing_occupied(a, 7.0, 0.44 * sign, *np.vstack([p, [19.0, 0.2]]).T))
        self.assertTrue(passing_occupied(a, 7.0, 0.44, *np.empty((0, 2)).T))
        a.tracks = [dict(moving=True, center=np.array([41.0, 0.8]), velocity=np.array([-6.0, 0.0]))]
        self.assertTrue(passing_occupied(a, 7.0, 0.44, *rows.T))


class BaySearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pts = parked_rows()
        cls.start = np.array([43.0, 0.0, 0.0])
        cls.goal = np.array([36.5, 3.35])
        cls.path = bay_search.search(cls.pts, cls.start, cls.goal, 0.0, REAR_AXLE)
        if not cls.path:
            raise AssertionError("failed to find a measured bay trajectory")

    def test_pose_and_rear_axle_kinematics(self):
        np.testing.assert_allclose(self.path[0][0][0], self.start)
        previous = self.start
        for poses, direction in self.path:
            np.testing.assert_allclose(poses[0], previous)
            previous = poses[-1]
            self.assertGreaterEqual(swept_clearance(poses, self.pts), 0.085)
            t = np.column_stack((np.cos(poses[:, 2]), np.sin(poses[:, 2])))
            axle = poses[:, :2] + REAR_AXLE * t
            ds = np.einsum("ij,ij->i", np.diff(axle, axis=0), t[:-1])
            self.assertTrue(np.all(ds * direction > 0.049))
            self.assertLess(np.max(abs(np.diff(poses[:, 2]) / ds)), 0.241)
        self.assertLess(abs(previous[0] - self.goal[0]), 1.1)
        self.assertLess(abs(previous[1] - self.goal[1]), 0.24)
        self.assertLess(abs(previous[2]), 0.105)

    def test_only_retrace_if_still_clear(self):
        final = self.path[-1][0][-1]

        def go(start, cloud, ok=True):
            return bay_search.retrace(self.path, start, cloud, lambda _: ok)

        way = go(final, self.pts)
        self.assertEqual([s for _, s in way], [-s for _, s in reversed(self.path)])
        self.assertIsNone(go(final + 0.5, self.pts))
        self.assertIsNone(go(final, self.pts, False))
        self.assertIsNone(go(final, np.vstack((self.pts, self.start[:2]))))
        self.assertIsNone(go(final, np.empty((0, 2))))

    def test_reverse_guard_rechecks_traffic_and_occupancy(self):
        f = PathFollower(self.path)

        def guard(pts, ok=True):
            return bay_search.live_check(f, self.start[:2], 0.0, 0.4, REAR_AXLE, pts, lambda _: ok)

        self.assertIsNone(guard(self.pts))
        self.assertEqual(guard(self.pts, False), "moving-traffic")
        self.assertEqual(guard(np.empty((0, 2))), "no-observation")
        self.assertEqual(guard(np.vstack((self.pts, [[40.0, 0.1]]))), "occupied-path")

    def test_search_refuses_unsupported_pose(self):
        for pose in [[80.0, 0.0, 0.0], [43.0, 0.0, 0.9], [43.0, 3.35, 0.0]]:
            self.assertIsNone(bay_search.search(self.pts, pose, self.goal, 0.0, REAR_AXLE))
        self.assertIsNone(bay_search.search([], self.start, self.goal, 0.0, REAR_AXLE))
        self.assertIsNone(bay_search.search(self.pts, self.start, self.goal, 0.0, REAR_AXLE, budget=1))
