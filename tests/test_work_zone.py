import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from longtail_drive.agent import GUIDE_GAP, GUIDE_MARGIN, Agent
from longtail_drive.perception.lidar import EGO_HALF_LENGTH, EGO_HALF_WIDTH
from longtail_drive.planning.reference_path import ReferencePath


class GuideClearanceTests(unittest.TestCase):
    def setUp(self):
        self.agent = Agent()
        self.agent.path = ReferencePath([(0.0, 0.0), (60.0, 0.0)])
        self.agent.loc = SimpleNamespace(position=np.array([10.0, 1.0]), heading=0.0)
        self.agent.last_time = 10.0
        self.agent.speed = 3.0
        self.agent.guide = None
        self.agent.guide_faces = []
        self.agent.guide_mem = None
        self.agent.tracks = []
        x = np.arange(5.0, 40.0, 0.3)
        self.row = np.column_stack((x, np.full_like(x, 0.20)))
        self.agent.memory_points = Mock(return_value=self.row)

    def test_flat_row_keeps_nominal_target(self):
        line = self.agent._guide_line(10.0, 1.0)
        self.assertAlmostEqual(line["target"], 0.20 + GUIDE_GAP)

    def test_near_cone_reserves_space_for_yawed_body_on_either_side(self):
        yaw = math.radians(3.0)
        half_span = EGO_HALF_WIDTH * math.cos(yaw) + EGO_HALF_LENGTH * math.sin(yaw)
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                cloud = np.vstack((self.row, (13.0, 0.38)))
                cloud[:, 1] *= sign
                self.agent.memory_points.return_value = cloud
                self.agent.loc.heading = sign * yaw
                line = self.agent._guide_line(10.0, sign * 1.0)
                self.assertGreaterEqual(line["target"] * sign - 0.38 - half_span, GUIDE_MARGIN)
                self.agent.loc.heading = 0.0
                past = self.agent._guide_line(24.0, sign * 1.0)
                self.assertAlmostEqual(past["target"] * sign, GUIDE_GAP + 0.20)

    def test_balances_both_sides_in_a_narrow_corridor(self):
        self.agent.guide = self.agent._guide_line(10.0, 1.0)
        opposite = self.row.copy()
        opposite[:, 1] = 2.73
        self.agent.memory_points.return_value = np.vstack((self.row, opposite, (13.0, 0.40)))
        line = self.agent._guide_line(10.0, 1.0)
        self.assertAlmostEqual(line["target"], (0.40 + 2.73) / 2)

    def test_raw_cone_surface_is_retained_within_a_single_memory_voxel(self):
        self.agent.tracks = [dict(points=np.array([[13.0, 0.29]]), moving=False, hmax=0.7, time=self.agent.last_time)]
        line = self.agent._guide_line(10.0, 1.0)
        self.assertGreaterEqual(line["target"] - 0.29 - EGO_HALF_WIDTH, GUIDE_MARGIN)
        self.agent.tracks[0]["moving"] = True
        self.assertAlmostEqual(self.agent._guide_line(10.0, 1.0)["target"], 0.20 + GUIDE_GAP)

    def test_sparse_exit_keeps_offset_until_rear_clears_or_observation_expires(self):
        self.agent.guide = line = self.agent._guide_line(10.0, 1.0)
        self.agent.memory_points.return_value = np.empty((0, 2))
        self.agent.last_time += 0.5
        self.assertIs(self.agent._guide_line(line["s1"] + 1.0, 1.0), line)
        self.assertIsNone(self.agent._guide_line(line["s1"] + EGO_HALF_LENGTH + 1.0, 1.0))
        self.agent.last_time += 1.0
        self.assertIsNone(self.agent._guide_line(line["s1"], 1.0))
