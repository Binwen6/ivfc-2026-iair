"""Verify continuous curvature permissions and preserved straight-lane safety."""

import unittest
from types import SimpleNamespace

import numpy as np

from longtail_drive.planning.corner_rollout import choose_sweep, curvature_authority
from longtail_drive.planning.reference_path import ReferencePath


def reference(radius):
    s = np.linspace(0.0, 38.0, 150)
    coords = (
        np.column_stack((s, np.zeros(len(s))))
        if radius is None
        else np.column_stack((radius * np.sin(s / radius), radius * (1.0 - np.cos(s / radius))))
    )
    return ReferencePath(coords)


class CurveGateTests(unittest.TestCase):
    def decide(self, radius, face, curve_gate=True, free=1, tracks=()):
        path = reference(radius)
        s, d, speed = 10.0, 0.84 * free, 3.1
        row_s = np.arange(0.0, 35.0, 0.14)
        row = path.offset_point(row_s, face * free)
        gs, gy = np.meshgrid(np.arange(4.0, 24.0, 0.22), np.arange(-2.4, 2.5, 0.16))
        ground = path.offset_point(gs.ravel(), gy.ravel())
        empty = np.empty((0, 2))
        obs = SimpleNamespace(current=(1.0, row, ground), frames=[], _persistent_low=lambda _: empty)
        bounds = lambda points: (np.full_like(points, -2.65), np.full_like(points, 2.65))
        return choose_sweep(
            path,
            s,
            d,
            d,
            speed,
            path.offset_point(s, d),
            path.heading(s),
            {"face": face * free, "free": free},
            bounds,
            obs,
            row,
            empty,
            row,
            tracks,
            1.0,
            0.0,
            0.0,
            0.15,
            0.28,
            curve_gate=curve_gate,
        )

    def test_authority_is_continuous_on_gradually_tighter_bends(self):
        values = [curvature_authority(reference(radius), 10.0) for radius in (None, 240, 120, 80, 40)]
        self.assertEqual(values, sorted(values))
        self.assertEqual(values[0], 0.0)
        self.assertTrue(any(0.05 < x < 0.95 for x in values))
        self.assertEqual(values[-1], 1.0)

    def test_straight_path_without_immediate_raw_threat_uses_original(self):
        self.assertEqual(self.decide(None, -0.52), (None, "near-straight-existing-clearance"))

    def test_straight_threat_cannot_expand_either_side(self):
        for side in (-1, 1):
            old, status = self.decide(None, -0.36, curve_gate=False, free=side)
            self.assertEqual(status, "applied")
            self.assertGreater(side * old.steer, 0.0)
            got, _ = self.decide(None, -0.36, free=side)
            self.assertIsNone(got)

    def test_established_bend_preserves_entire_r4_decision(self):
        control, reason = self.decide(32, -0.36, curve_gate=False)
        self.assertEqual(reason, "applied")
        self.assertEqual(self.decide(32, -0.36), (control, reason))


if __name__ == "__main__":
    unittest.main()
