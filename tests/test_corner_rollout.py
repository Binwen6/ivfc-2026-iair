"""Analytical safety checks for the local full-body steering rollout."""

import unittest
from types import SimpleNamespace

import numpy as np

from longtail_drive.planning.corner_rollout import choose_sweep, rollout
from longtail_drive.planning.reference_path import ReferencePath


class SweepTests(unittest.TestCase):
    def scene(self):
        x = np.arange(-10.0, 35.0, 0.14)
        row = np.column_stack((x, -0.36 + 0.01 * np.sin(x)))
        gx, gy = np.meshgrid(np.arange(-5.0, 15.0, 0.20), np.arange(-1.6, 2.4, 0.16))
        ground = np.column_stack((gx.ravel(), gy.ravel()))
        path = ReferencePath(np.column_stack((x, np.zeros(len(x)))))
        obs = SimpleNamespace(current=(1.0, row, ground), frames=[], _persistent_low=lambda _: np.empty((0, 2)))
        bounds = lambda s: (np.full_like(s, -1.9), np.full_like(s, 2.65))
        return path, obs, bounds, row

    def decide(self, tracks=(), learned=True, position=np.array([0.0, 0.84])):
        p, obs, bounds, row = self.scene()
        return choose_sweep(
            p,
            10.0,
            0.84,
            0.84,
            3.1,
            position,
            0.0,
            {"face": -0.36, "free": 1},
            bounds,
            obs,
            row,
            np.empty((0, 2)),
            row if learned else np.empty((0, 2)),
            tracks,
            1.0,
            0.0,
            0.0,
            0.15,
            0.28,
        )

    def test_real_side_risk_changes_action_only_if_footprint_clearance_improves(self):
        chosen, outcome = self.decide()
        self.assertEqual(outcome, "applied")
        self.assertGreater(chosen.steer, 0.0)
        self.assertGreater(chosen.chosen_robust_gap, chosen.ordinary_robust_gap)
        self.assertGreaterEqual(chosen.chosen_gap, chosen.ordinary_gap - 0.01)

    def test_crossing_mover_keeps_original_controller(self):
        track = dict(
            moving=True,
            center=np.array([3.1, -1.2]),
            velocity=np.array([0.0, 1.6]),
            lo=np.array([2.88, -1.3]),
            hi=np.array([3.32, -1.1]),
            time=1.0,
            hmax=1.59,
            points=np.array([[3.0, -1.2], [3.2, -1.2]]),
        )
        _, reject = self.decide([track])
        self.assertEqual(reject, "credible-moving-conflict")

    def test_unsynchronized_learning_cannot_move_steering(self):
        self.assertEqual(self.decide(learned=False), (None, "no-calibrated-construction-observation"))

    def test_rollout_uses_road_curvature_and_actual_rear_axle(self):
        gamma = np.linspace(0.0, 0.75, 100)
        route = ReferencePath(np.column_stack((28.0 * np.sin(gamma), 28.0 * (1.0 - np.cos(gamma)))))
        path, yaw = rollout(
            route, 0.0, 0.0, 3.2, np.zeros(2), 0.0, np.array([0.0, 0.08]), 0.27, 0.0, np.linspace(0.0, 8.0, 37)
        )
        np.testing.assert_allclose(path[:, 0], 0.0)
        self.assertGreater(yaw[0, -1], 0.15)
        self.assertGreater(path[1, 7, 1], path[0, 7, 1])


if __name__ == "__main__":
    unittest.main()
