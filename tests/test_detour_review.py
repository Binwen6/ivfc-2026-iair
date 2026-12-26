"""Downstream replanning must use two genuinely different sensor samples."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from longtail_drive.perception.lidar import LidarProcessor
from longtail_drive.planning.detour_replan import DetourReview
from longtail_drive.planning.reference_path import ReferencePath


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.lidar = LidarProcessor(dict(x=0.0, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0))
        self.pos = np.zeros(2)
        self.path = ReferencePath([(-30.0, 0.0), (120.0, 0.0)])
        self.route = ReferencePath([(-3.0, 0.0), (10.0, 0.0), (50.0, 7.0), (120.0, 0.0)])
        self.agent = NS(
            detour=NS(done=True, failed=False),
            path=self.path,
            map=Mock(),
            corr_junction=np.zeros(151, dtype=bool),
            tracks=[],
            last_reverse=False,
            loc=NS(gnss_trusted=True),
            bypass=None,
            yield_hold_until=-1.0,
            _build_corridor=Mock(),
            _reset_route_state=Mock(),
            trace=Mock(),
        )
        self.agent.corr_junction[10] = True
        self.d = DetourReview()
        self.data = np.array([[56.0, y, z] for y in np.linspace(-0.92, 0.92, 17) for z in (0.0, 0.79)])
        create = patch(
            "longtail_drive.planning.detour_replan.alternative", return_value=((self.route, {(5, 0)}), "planned")
        )
        self.plan = create.start()
        self.addCleanup(create.stop)

    def scan(self, t, data=None):
        self.agent.speed_observed_at = self.agent.obstacle_time = t
        self.d.ingest(self.lidar, {"timestamp": t, "data": self.data if data is None else data}, self.pos, 0.0)

    def prepare(self):
        for i in range(31):
            self.scan(i * 0.05)
            self.d.observe(self.agent, i * 0.05, 30.0, self.pos, 0.0, True)
        self.assertIsNotNone(self.d.pending)
        self.assertIs(self.agent.path, self.path)
        self.plan.assert_called_once()

    def confirm(self, permitted=True):
        self.d.observe(self.agent, 1.55, 30.0, self.pos, 0.0, permitted)
        if self.d.pending is not None:
            self.d.apply(self.agent, 1.55, self.pos, 0.0, 30.0, 0.0)
        self.assertEqual(self.d.used, self.agent.path is self.route)
        self.assertEqual(self.agent._reset_route_state.call_count, int(self.d.used))
        return self.d.used

    def test_upcoming_stop_or_braking_blocks_replanning(self):
        self.assertFalse(self.d.stop_clear(0.0, 0.0, 8.0))
        self.assertFalse(self.d.stop_clear(8.25, 5.0, 8.0))
        self.assertFalse(self.d.stop_clear(8.75, 9.0, 8.0))

    def test_nonbinding_distant_stop_does_not_disable_replanning(self):
        self.assertTrue(self.d.stop_clear(None, 8.0, 8.0))
        self.assertTrue(self.d.stop_clear(21.0, 8.0, 8.0))

    def test_sparse_single_height_without_ground_is_inconclusive(self):
        sparse = np.array([[52.0, y, 0.79] for y in np.arange(-0.92, 0.93, 0.61)])
        self.scan(0.0, sparse)
        self.assertIsNone(self.d.obstruction(self.path, 30.0)[0])
        self.plan.assert_not_called()

    def test_long_range_cloud_separate_from_normal_driving(self):
        self.assertEqual(len(self.lidar.obstacle_points(self.data)[0]), 0)
        self.scan(0.0)
        self.assertEqual(len(self.d.cloud), 17)
        self.assertEqual(len(self.lidar.obstacle_points(self.data)[0]), 0)

    def test_commit_after_another_scan(self):
        self.prepare()
        self.scan(1.55)
        self.assertTrue(self.confirm())
        self.assertEqual(self.agent.detour.blocked, {(5, 0)})
        self.assertIs(self.agent.detour.new_path, self.route)
        self.assertIsNone(self.d.pending)

    def test_duplicate_sensor_packet_does_not_confirm(self):
        self.prepare()
        self.scan(1.5)
        self.assertFalse(self.confirm())

    def test_tracker_retaining_a_missing_target_does_not_confirm(self):
        self.prepare()
        self.scan(1.55, np.empty((0, 3)))
        self.assertFalse(self.confirm())

    def test_signal_veto_on_second_scan(self):
        self.prepare()
        self.scan(1.55)
        self.assertFalse(self.confirm(False))
        self.assertIsNone(self.d.pending)

    def test_new_crossing_vehicle(self):
        self.prepare()
        self.scan(1.55)
        self.agent.tracks.append(dict(moving=True, center=np.array([7.0, 5.0])))
        self.assertFalse(self.confirm())

    def test_occupied_new_path(self):
        self.prepare()
        self.scan(1.55)
        self.d.cloud = np.vstack((self.d.cloud, [6.0, 0.5]))
        self.assertFalse(self.confirm())

    def test_no_confirmation_with_stale_wheel_speed(self):
        self.prepare()
        self.scan(1.55)
        self.agent.speed_observed_at = 1.2
        self.assertFalse(self.confirm())

    def test_possible_queue_near_signal(self):
        self.agent.corr_junction[88] = True
        for i in range(31):
            self.scan(i * 0.05, self.data * [1.0, 1.0, 2.0])
            self.d.observe(self.agent, i * 0.05, 30.0, self.pos, 0.0, True)
        self.plan.assert_not_called()
        self.assertEqual(self.agent.trace.write.call_args.args[0]["reason"], "possible-queue")


if __name__ == "__main__":
    unittest.main()
