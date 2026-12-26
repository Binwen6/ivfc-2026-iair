import unittest
from types import SimpleNamespace as NS

import numpy as np

from longtail_drive.behaviors.work_zone_motion import GuideMotion
from longtail_drive.planning.reference_path import ReferencePath


class GuideMotionTests(unittest.TestCase):
    def setUp(self):
        self.audit = GuideMotion()
        self.xy = np.array([[20.0, 0.2], [20.0, 0.4], [20.0, 0.6], [20.0, 0.8]])
        self.v = np.array([4.2, 0.0])
        self.t = dict(
            time=1.2,
            points=self.xy.copy(),
            velocity=self.v,
            id=4,
            hits=8,
            history=[(1.2, self.xy.mean(axis=0))],
            hmax=0.9,
        )

    def test_distinguish_return_persistence_from_constant_velocity(self):
        for v in (0.0, 1.0):
            data = GuideMotion()
            for t in np.arange(0.0, 1.21, 0.15):
                data.add(t, self.xy + v * self.v * (t - 1.2), trusted=True)
            fit = data.support(self.t)
            self.assertGreaterEqual(len(fit), 6)
            self.assertTrue(all((s, m) == (1.0 - v, v) for _, s, m in fit))

    def test_repeat_missing_pose_and_gap(self):
        for _ in range(6):
            self.audit.add(0.4, self.xy, trusted=True)
        self.assertEqual(len(self.audit.frames), 1)
        self.audit.add(1.1, self.xy, trusted=True)
        self.assertFalse(self.audit.support(self.t))
        self.audit.add(1.2, self.xy, trusted=False)
        self.assertFalse(self.audit.frames)

    def test_report_does_not_change_decisions(self):
        saved = []
        agent = NS(
            trace=NS(write=saved.append),
            last_time=1.2,
            path=ReferencePath([[0.0, 0.0], [60.0, 0.0]]),
            speed=1.8,
            work_zone_spacing_active=False,
            guide={"face": 0.5},
        )
        self.audit.report(agent, self.t, 10.0, 0.0, 3.0, 0.0)
        self.assertFalse(saved)
        agent.work_zone_spacing_active = True
        for _ in range(3):
            self.audit.report(agent, self.t, 10.0, 0.0, 3.0, 0.0)
        self.assertEqual(len(saved), 1)
        np.testing.assert_array_equal(self.xy, self.t["points"])
        self.assertEqual(saved[0]["lateral"], [0.2, 0.8])
        self.assertEqual(saved[0]["s_range"], [10.0, 10.0])
