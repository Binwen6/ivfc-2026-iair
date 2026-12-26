"""Synthetic lane graph checks for downstream closure planning."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from longtail_drive.planning.detour_replan import alternative
from longtail_drive.planning.reference_path import ReferencePath


class DetourGeometryTests(unittest.TestCase):
    def setUp(self):
        self.start = (1, 0, -1, 3.0)
        self.blocker = (2, 0, -1, 6.0)
        self.goal = (3, 0, -1, 9.0)
        self.nodes = [self.start[:3], (4, 0, -1), self.goal[:3]]
        self.path = ReferencePath([(-25.0, 0.0), (60.0, 0.0)])
        self.path.progress = 25.0
        self.detour = SimpleNamespace(goal_point=np.array([60.0, 0.0]), blocked={(5, 0)})
        # The branch shares the first 10 m and rejoins after the obstruction.
        x = np.arange(61.0)
        y = 5.0 * np.sin(np.pi * np.clip((x - 10.0) / 40.0, 0.0, 1.0)) ** 2
        self.line = np.column_stack((x, y))
        self.map = SimpleNamespace(
            roads={i: SimpleNamespace(junction=-1) for i in range(1, 6)},
            match=Mock(side_effect=[self.start, self.blocker, self.goal]),
            plan=Mock(return_value=self.nodes),
            lane_polyline=Mock(return_value=self.line),
        )

    def plan(self, obstacles=((30.0, 0.0),), heading=0.0):
        return alternative(
            self.map, self.path, self.detour, np.zeros(2), heading, 25.0, 55.0, np.asarray(obstacles, dtype=float)
        )

    def test_new_path_keeps_goal_and_exclusions_without_mutating_live_route(self):
        # A small lane-end approximation must not replace the exact goal.
        self.line[-1, 0] -= 0.3
        result, reason = self.plan()
        self.assertEqual(reason, "planned")
        candidate, excluded = result
        self.assertEqual(excluded, {(5, 0), (2, 0)})
        self.map.plan.assert_called_once_with(self.start, self.goal, excluded)
        self.map.lane_polyline.assert_called_once_with(self.nodes, start_s=3.0, goal_s=9.0)
        self.assertEqual(self.detour.blocked, {(5, 0)})
        self.assertEqual(self.path.progress, 25.0)
        self.assertIsNot(candidate, self.path)
        np.testing.assert_allclose(candidate.points[-1], self.detour.goal_point)
        np.testing.assert_allclose(candidate.sample(candidate.progress), [0.0, 0.0])
        self.assertAlmostEqual(candidate.progress, 3.0)

    def test_blocked_start_or_goal_section_rejected_even_in_other_lane(self):
        for section in (self.start[:2], self.goal[:2]):
            with self.subTest(section=section):
                self.map.match.side_effect = [self.start, section + (-2, 5.0), self.goal]
                self.assertEqual(self.plan(), (None, "same-section"))
        self.map.plan.assert_not_called()

    def test_excluded_section_returned_by_router_is_rejected(self):
        for road in (5, 2):
            with self.subTest(road=road):
                self.map.match.side_effect = [self.start, self.blocker, self.goal]
                self.map.plan.return_value = [self.nodes[0], (road, 0, -2), self.nodes[-1]]
                self.assertEqual(self.plan(), (None, "no-branch"))
        self.map.lane_polyline.assert_not_called()

    def test_start_jump_rejected(self):
        self.map.lane_polyline.return_value = self.line[2:]
        self.assertEqual(self.plan(), (None, "entry-offset"))

    def test_wrong_heading_rejected(self):
        self.assertEqual(self.plan(heading=0.4), (None, "heading"))

    def test_early_sideways_drift_rejected(self):
        self.line[:8, 1] = np.arange(8) * 0.1
        self.line[8:15, 1] = np.linspace(0.7, self.line[14, 1], 7)
        self.assertEqual(self.plan(), (None, "approach"))

    def test_gap_in_new_lane_polyline_rejected(self):
        self.map.lane_polyline.return_value = np.delete(self.line, [19, 20, 21], axis=0)
        self.assertEqual(self.plan(), (None, "disconnected"))

    def test_unconnected_goal_rejected(self):
        self.map.lane_polyline.return_value = self.line[:-2]
        self.assertEqual(self.plan(), (None, "disconnected"))

    def test_branch_returning_through_blocker_is_rejected(self):
        self.line[:, 1] = 0.0
        self.assertEqual(self.plan(), (None, "still-blocked"))

    def test_new_obstacle_on_branch_rejected(self):
        self.assertEqual(self.plan(((30.0, 0.0), (30.0, 5.0))), (None, "occupied"))

    def test_junction_obstacle_is_not_a_closure(self):
        self.map.roads[2].junction = 9
        self.assertEqual(self.plan(), (None, "junction"))
        self.map.plan.assert_not_called()


if __name__ == "__main__":
    unittest.main()
