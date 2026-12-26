"""Regress sustained S5 clearance and independent ground, rear and traffic vetoes."""

import unittest
from types import SimpleNamespace

import numpy as np

from longtail_drive.planning.corner_rollout import _reference_rollout, choose_reference
from longtail_drive.planning.reference_path import ReferencePath


class GuideReferenceTests(unittest.TestCase):
    def scene(
        self,
        side=1,
        outer_ground=2.65,
        road_edge=2.65,
        obstacle=None,
        movers=(),
        age=0.0,
        observed=True,
        d=0.84,
        heading=0.0,
        s1=30.0,
        previous=None,
    ):
        xs = np.arange(-10.0, 30.0, 0.16)
        path = ReferencePath(np.column_stack((xs, np.zeros_like(xs))))
        row = np.column_stack((xs, np.full_like(xs, -0.37 * side)))
        gx, gy = np.meshgrid(np.arange(-3.0, 15.0, 0.14), np.arange(-1.5, outer_ground, 0.10))
        ground = np.column_stack((gx.ravel(), side * gy.ravel()))
        empty = np.empty((0, 2))
        scan = SimpleNamespace(current=(1.0 - age, row, ground), frames=[], _persistent_low=lambda _: empty)
        if side > 0:
            bounds = lambda s: (np.full_like(s, -2.65), np.full_like(s, road_edge))
        else:
            bounds = lambda s: (np.full_like(s, -road_edge), np.full_like(s, 2.65))
        points = row if obstacle is None else np.vstack((row, np.asarray(obstacle, dtype=float)))
        return choose_reference(
            path,
            10.0,
            d * side,
            0.84 * side,
            3.1,
            np.array([0.0, d * side]),
            heading * side,
            dict(face=-0.37 * side, free=side, s1=s1),
            bounds,
            scan,
            points,
            empty,
            row if observed else empty,
            movers,
            1.0,
            0.0,
            0.0,
            0.15,
            0.28,
            previous_target=previous,
        )

    def test_straight_reference_is_maintained_over_multiple_metres_on_both_sides(self):
        distance = np.linspace(0.0, 9.0, 40)
        path = ReferencePath(np.array([[-10.0, 0.0], [35.0, 0.0]]))
        for side in (-1, 1):
            with self.subTest(side=side):
                result, status = self.scene(side=side)
                self.assertEqual(status, "reference-applied")
                self.assertGreater(result.reference_offset * side, 0.99)
                self.assertGreater(result.chosen_robust_gap, result.ordinary_robust_gap + 0.025)
                commands, centres, _ = _reference_rollout(
                    path,
                    10.0,
                    0.84 * side,
                    np.array([0.84 * side, result.reference_offset]),
                    3.1,
                    np.array([0.0, 0.84 * side]),
                    0.0,
                    0.0,
                    0.0,
                    0.15,
                    0.28,
                    distance,
                )
                self.assertGreater(side * commands[1], 0.0)
                self.assertTrue(np.all(centres[1, distance >= 6.0, 1] * side >= 0.99))
                self.assertLessEqual(np.max(centres[1, :, 1] * side), abs(result.reference_offset) + 0.03)

    def test_outer_space_requires_both_mapped_bounds_and_observed_ground(self):
        for key, limit in (("road_edge", 1.97), ("outer_ground", 1.35)):
            with self.subTest(key=key):
                self.assertEqual(self.scene(**{key: limit}), (None, "reference-sweep-veto"))
        self.assertEqual(self.scene(obstacle=([3.0, 2.05], [3.8, 2.05], [4.5, 2.05])), (None, "reference-sweep-veto"))

    def test_raw_object_close_to_rear_corner_is_kept_occupied(self):
        # The obstacle starts outside the stationary body by 3.5 cm but is
        # approached by the inside rear corner as the nose first steers out.
        self.assertEqual(self.scene(obstacle=([-1.80, -0.265],)), (None, "reference-sweep-veto"))

    def test_crossing_traffic_retains_existing_control(self):
        actor = dict(
            moving=True,
            center=np.array([3.0, -1.2]),
            velocity=np.array([0.0, 1.4]),
            lo=np.array([2.8, -1.4]),
            hi=np.array([3.2, -1.0]),
            time=1.0,
            hmax=1.65,
            points=np.array([[3.0, -1.2], [3.1, -1.1]]),
        )
        self.assertEqual(self.scene(movers=(actor,)), (None, "reference-moving-conflict"))

    def test_missing_evidence_or_end_of_row_preserves_baseline(self):
        self.assertEqual(self.scene(age=0.2), (None, "reference-stale-range"))
        self.assertEqual(self.scene(observed=False), (None, "reference-row-support"))
        self.assertEqual(self.scene(s1=13.0), (None, "reference-row-end"))
        self.assertEqual(self.scene(observed=False, previous=1.14), (None, "reference-row-support"))
