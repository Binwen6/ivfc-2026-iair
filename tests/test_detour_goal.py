"""Terminal connectors must coincide, keep the chosen exit and admit a continuous route."""

import math
import unittest
from types import SimpleNamespace as NS

import numpy as np
from scipy.spatial import cKDTree

from longtail_drive.behaviors.closure_detour import _continuous_detour, _overlapping_goal_lanes


class OverlappingGoals(unittest.TestCase):
    def setUp(self):
        self.goal = np.array([30.0, 0.0])
        self.a = (1, 0, -1, 15.0, 3.5, True)
        self.b = (2, 0, -1, 17.0, 3.5, True)
        xy = np.array([[30.0, 0.0], [30.0, 0.05], [30.0, 0.1], [30.0, 3.5]])
        exit_node = (33, 0, -1)
        self.map = NS(
            tree=cKDTree(xy),
            xy=xy,
            heading=[0.0, 0.0, 0.0, 0.0],
            meta=[self.a, self.b, self.b, (3, 0, -1, 19.0, 3.5, True)],
            _graph={n[:3]: [(exit_node, 0.0)] for n in (self.a, self.b)},
            roads={1: NS(junction=7), 2: NS(junction=7), 3: NS(junction=7)},
        )

    def options(self):
        return list(_overlapping_goal_lanes(self.map, self.goal, self.a))

    def test_overlapping_samples_deduplicate(self):
        self.assertEqual(self.options(), [self.b])
        self.map.heading[1:] = [math.pi, math.pi, 0.0]
        self.assertEqual(self.options(), [])

    def test_different_exit_or_junction_is_not_an_alternative(self):
        self.map.roads[2].junction = 8
        self.assertEqual(self.options(), [])
        self.map.roads[2].junction = 7
        self.map._graph[self.b[:3]] = [((45, 0, -1), 0.0)]
        self.assertEqual(self.options(), [])


class ContinuousLaneChange(unittest.TestCase):
    def setUp(self):
        self.nodes = [(0, 0, -2), (1, 0, -2), (2, 0, -2), (2, 0, -1), (3, 0, -1), (4, 0, -1)]
        self.mark = dict(marks=[("broken", "increase")])
        self.map = NS(
            roads={i: NS(sections=[(0.0, {-1: self.mark})]) for i in (1, 2, 3)},
            _graph={(i, 0, lane): [((i + 1, 0, lane), 0.0)] for i in (1, 2) for lane in (-1, -2)},
            _lengths={(i, 0, lane): 14.0 for i in (1, 2, 3) for lane in (-1, -2)},
        )

        def line(nodes, **kwargs):
            start, end = (0, 2) if nodes[0][0] == 0 else (32, 34) if nodes[0][0] == 4 else (2, 32)
            xs = np.arange(start, end + 1)
            return np.column_stack([xs, np.full(len(xs), 3.5 if nodes[0][2] == -2 else 0.0)])

        self.map.lane_polyline = line

    def test_smooth_and_permitted(self):
        xy = _continuous_detour(self.map, self.nodes, 0.0, 10.0)
        self.assertAlmostEqual(xy[0, 1] - xy[-1, 1], 3.5)
        self.assertLess(np.max(np.abs(np.diff(xy[:, 1]))), 0.2)

    def test_not_permitted_or_no_parallel_continuation(self):
        for marks in ([], [("broken", "decrease")], [("solid", "both")]):
            self.mark["marks"] = marks
            self.assertIsNone(_continuous_detour(self.map, self.nodes, 0.0, 10.0))
        self.mark["marks"] = [("broken", "both")]
        self.map._graph[(2, 0, -1)] = []
        self.assertIsNone(_continuous_detour(self.map, self.nodes, 0.0, 10.0))

    def test_reject_unresolved_gap(self):
        self.map.lane_polyline = lambda *args, **kw: np.array([[0.0, 0.0], [1.0, 0.0], [12.0, 0.0]])
        self.assertIsNone(_continuous_detour(self.map, self.nodes[:2], 0.0, 10.0))
