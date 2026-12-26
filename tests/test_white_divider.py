"""Internal divider and positive flat-evidence tests for the isolated S5 overlay."""

import unittest
from unittest.mock import Mock

import numpy as np
import test_work_zone_entry as fixture

from longtail_drive.mapping.opendrive import RoadMap
from longtail_drive.perception.edge_camera import above_ground_edges
from longtail_drive.planning.reference_path import ReferencePath

XML = """<OpenDRIVE><road name="surface" length="100" id="1" junction="-1">
<planView><geometry s="0" x="0" y="0" hdg="0" length="100"><line/></geometry></planView>
<lanes><laneSection s="0">
<left><lane id="1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane></left>
<center><lane id="0" type="none"/></center><right>
<lane id="-1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/>
<roadMark sOffset="0" type="broken" color="white" width=".125" laneChange="both"/></lane>
<lane id="-2" type="{outer}"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane>
</right></laneSection></lanes></road></OpenDRIVE>"""


class WhiteDividerTests(unittest.TestCase):
    def command(self, edge, side, guidance=True):
        ref = fixture.RightShiftEntryTests()
        a, row, ground = ref.make("active")
        a.map = RoadMap(XML.format(outer=edge))
        a.path = a.nominal = ReferencePath(np.array([[0.0, 1.75], [100.0, 1.75]]))
        a._build_corridor(a.path)
        a._corridor_window = a.__class__._corridor_window.__get__(a)
        a._fusion_bounds = a.__class__._fusion_bounds.__get__(a)
        a.loc.position = np.array([18.0, 1.75 + 0.63 * side])
        a.d_cmd = a.work_zone_ordinary_cmd = 0.63 * side
        guide = dict(face=-0.58 * side, free=side, target=0.63 * side, peak=-0.58 * side, s0=12.0, s1=42.0)
        a._guide_line = Mock(return_value=guide if guidance else None)
        row[:, 1] = 1.75 - 0.58 * side
        ground[:, 1] = 1.75 + side * ground[:, 1]
        for t in (9.6, 9.8, 10.0):
            a.last_time = a.obstacle_time = t
            a.guide_observations.see(t, row, ground)
            a.obstacles = row if guidance else np.empty((0, 2))
            a._drive(t, 3.1, a.loc.position, 0.0, 18.0, 0.63 * side, 0.05, 0.0, goal_s=95.0)
        return a

    def test_fresh_ground_never_opens_shoulder_or_oncoming(self):
        self.assertAlmostEqual(self.command("shoulder", 1).d_target, 0.63)
        self.assertAlmostEqual(self.command("driving", -1).d_target, -0.63)

    def test_normal_road_has_no_construction_release(self):
        self.assertAlmostEqual(self.command("driving", 1, guidance=False).d_target, 0.0)


class OpticalPlaneTests(unittest.TestCase):
    def setUp(self):
        self.path = ReferencePath(np.array([[0.0, 0.0], [100.0, 0.0]]))
        xx, yy = np.meshgrid(np.arange(4.7, 5.31, 0.068), np.arange(0.65, 1.36, 0.065))
        self.surface = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))

    def apply(self, data, edge=3.5):
        return above_ground_edges(
            np.array([[5.0, 1.0]]),
            data,
            np.zeros(3),
            np.zeros(2),
            0.0,
            self.path,
            0.0,
            lambda s: (np.full_like(s, -1.75), np.full_like(s, edge)),
        )

    def test_positive_plane_on_both_sides_rejects_only_optical_claim(self):
        self.assertEqual(self.apply(self.surface)[1], 1)

    def test_real_curb_cone_and_missing_ground_are_retained(self):
        for height in (0.06, 0.14, 0.45):
            data = np.vstack((self.surface, [5.0, 1.0, height]))
            self.assertEqual(self.apply(data)[1], 0)
        self.assertEqual(self.apply(self.surface[self.surface[:, 1] < 1.02])[1], 0)

    def test_hard_map_edge_is_retained_despite_flat_looking_returns(self):
        self.assertEqual(self.apply(self.surface, 1.25)[1], 0)


if __name__ == "__main__":
    unittest.main()
