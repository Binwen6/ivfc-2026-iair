import unittest

import numpy as np

from longtail_drive.mapping.opendrive import RoadMap, _Road


class JunctionSeam(unittest.TestCase):
    def test_section_offset_jump_compensated_by_width(self):
        r = _Road.__new__(_Road)
        r.junction = 1
        r.length = 20.0
        r.offsets = [(0.0, (0.0, 0.0, 0.0, 0.0)), (10.0, (-3.0, 0.0, 0.0, 0.0))]

        def width(w):
            return {"widths": [(0.0, (w, 0.0, 0.0, 0.0))]}

        r.sections = [(0.0, {1: width(1.0), 2: width(3.5)}), (10.0, {1: width(4.0), 2: width(3.5)})]
        r.reference = lambda s: (s, np.zeros_like(s), np.zeros_like(s))
        rm = RoadMap.__new__(RoadMap)
        rm.roads = {1: r}
        p = rm.lane_polyline([(1, 1, 2), (1, 0, 2)])
        np.testing.assert_allclose(p[:, 1], -2.75)
        self.assertTrue((np.diff(p[:, 0]) < 0.0).all())
