import unittest

import numpy as np

from longtail_drive.perception.row_history import fused_row
from longtail_drive.planning.reference_path import ReferencePath


class TestRowHistory(unittest.TestCase):
    def replay(self, mode):
        path = ReferencePath(np.array([[0.0, 0.0], [140.0, 0.0]]))
        j = np.zeros(140, bool)
        if mode != "straight":
            j[34:47] = True
        history = []
        for i in range(4):
            station = 12.0 + 1.3 * i
            d = np.linspace(-8.0, 8.0, 12) + i * 0.1
            if mode == "gap":
                d = d[abs(d) > 2.0]
            x = 66.0 - station + (i * 1.0 if mode == "moving" else 0.0)
            xyz = np.column_stack((np.full_like(d, x), d, np.full_like(d, 0.3)))
            if mode == "tall":
                xyz = np.vstack((xyz, xyz + [0, 0, 1.5]))
            hit = fused_row(
                history,
                i * (0.5 if mode == "stale" else 0.2),
                0 if mode == "repeat" else i,
                station,
                np.array([station, 0]),
                0.0,
                xyz,
                path,
                j,
                lambda *_: (-2.0, 2.0),
            )
            if hit is not None:
                return hit

    def test_transverse_row(self):
        self.assertAlmostEqual(self.replay("valid"), 66.0)

    def test_reject_ambiguous(self):
        for mode in ("straight", "gap", "moving", "stale", "repeat", "tall"):
            self.assertIsNone(self.replay(mode), mode)
