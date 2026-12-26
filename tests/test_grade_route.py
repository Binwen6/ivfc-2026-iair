import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np

from longtail_drive.mapping.grade_route import gentler


class GradeRoute(unittest.TestCase):
    def setUp(self):
        self.nodes = [(i, 0, -1) for i in range(5)]
        self.flat = [self.nodes[1], (5, 0, -1), (5, 0, -2), self.nodes[-1]]
        self.roads = {i: NS(steep=i == 2, junction=-1) for i in range(6)}
        self.lane = {"marks": [("broken", "both")]}
        self.roads[5].sections = [(0.0, {-1: self.lane})]
        self.map = NS(roads=self.roads, plan=Mock(return_value=self.flat), lane_polyline=self.line)

    @staticmethod
    def line(nodes, **kwargs):
        a, b, y = {(0, -1): (0, 10, 0), (5, -1): (10, 50, 0), (5, -2): (10, 50, 3.5), (4, -1): (50, 65, 3.5)}[
            nodes[0][0], nodes[0][2]
        ]
        return np.column_stack((np.arange(a, b + 1), np.full(b - a + 1, y)))

    def route(self):
        return gentler(self.map, self.nodes, 1, 0.0, self.nodes[-1] + (15.0,), {(9, 0)}, 70.0)

    def test_keeps_exit_and_excludes_barrier_and_grade(self):
        route = self.route()
        self.map.plan.assert_called_once_with(self.nodes[1], self.nodes[-1] + (15.0,), {(9, 0), (2, 0)})
        np.testing.assert_allclose(route[0], [0, 0])
        np.testing.assert_allclose(route[-1], [65, 3.5])
        self.assertLess(np.max(np.abs(np.diff(route[:, 1]))), 0.22)

    def test_no_crossing_solid_or_bad_direction(self):
        for marks in [[], [("solid", "both")], [("broken", "increase")]]:
            self.lane["marks"] = marks
            self.assertIsNone(self.route())

    def test_no_route_change_without_steep_section(self):
        self.roads[2].steep = False
        self.assertIsNone(self.route())
        self.map.plan.assert_not_called()

    def test_no_steep_replacement(self):
        self.roads[5].steep = True
        self.assertIsNone(self.route())

    def test_substantial_reduction_only(self):
        self.roads[2].max_grade = 0.41
        self.roads[5].steep = True
        self.roads[5].max_grade = 0.245
        self.assertIsNotNone(self.route())
        self.roads[2].max_grade = 0.31
        self.assertIsNone(self.route())
