import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from longtail_drive.behaviors.parking_maneuver import ParkingManeuver
from longtail_drive.control.controllers import SteeringModel
from longtail_drive.planning.maneuver import REAR_AXLE
from longtail_drive.planning.parking_alignment import correction_path, footprint_aligned, path_clear, swept_clearance


def travel(segments):
    return sum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum() for poses, _ in segments)


class ShortExplicitShuntTests(unittest.TestCase):
    def test_shorter_two_leg_path_keeps_clearance(self):
        start = (0.47, -0.11, math.radians(-4.39))
        obstacles = np.array([[-2.70, y] for y in np.linspace(-0.98, 0.98, 15)])
        options = (start, obstacles, 0.85 * 0.198, REAR_AXLE)
        baseline = correction_path(*options)
        shorter = correction_path(*options, shorten_shunt=True)
        self.assertEqual((len(baseline), len(shorter)), (2, 2))
        self.assertLess(travel(shorter), travel(baseline) - 1.0)
        self.assertAlmostEqual(travel(shorter), 2.90, places=2)
        first = np.vstack([poses for poses, _ in baseline])
        second = np.vstack([poses for poses, _ in shorter])
        np.testing.assert_allclose(second[0], start, atol=1e-12)
        np.testing.assert_allclose(second[-1], np.zeros(3), atol=1e-12)
        self.assertTrue(path_clear(second, obstacles))
        self.assertGreaterEqual(swept_clearance(second, obstacles), swept_clearance(first, obstacles))

    def test_preserves_early_stop_before_a_gear_change(self):
        start = (-0.84, -0.21, math.radians(-6.52))
        obstacles = np.array([[x, y] for x in (-4.6, 4.4) for y in np.linspace(-0.98, 0.98, 15)])
        options = (start, obstacles, 0.85 * SteeringModel().gain, REAR_AXLE)
        original = correction_path(*options)
        self.assertTrue(any(footprint_aligned(*pose) for pose in original[0][0]))
        guarded = correction_path(*options, shorten_shunt=True)
        for (first, a), (second, b) in zip(original, guarded):
            self.assertEqual(a, b)
            np.testing.assert_array_equal(first, second)

    def test_uses_shorter_shunts_only_with_fresh_explicit_parking(self):
        agent = SimpleNamespace(
            steer=0.0,
            steer_model=SteeringModel(),
            last_reverse=False,
            obstacle_time=0.95,
            obstacles=np.empty((0, 2)),
            memory_points=lambda **_: np.empty((0, 2)),
            trace=SimpleNamespace(write=lambda _: None),
        )
        for explicit, now, expected in ((True, 1.0, True), (True, 1.3, False), (False, 1.0, False)):
            park = ParkingManeuver(agent, np.zeros(2), 0.0, 3.0, 9.0, "target", explicit_destination=explicit)
            park.phase = "align"
            with patch("longtail_drive.behaviors.parking_maneuver.correction_path", return_value=None) as planner:
                park.step(agent, now, 0.0, np.array([0.47, -0.11]), -0.08, 0.05, 0.0, 0.0)
                self.assertIs(planner.call_args.kwargs["shorten_shunt"], expected)


if __name__ == "__main__":
    unittest.main()
