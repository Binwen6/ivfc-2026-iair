"""Short retrace safety and actual-stop gear handoff regression."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from longtail_drive.agent import Agent
from longtail_drive.behaviors import passage_escape as channel_escape
from longtail_drive.behaviors.narrow_passage import ChannelBay, _channel_traffic_clear
from longtail_drive.control.controllers import SteeringModel
from longtail_drive.control.path_follower import PathFollower
from longtail_drive.geometry import planar_rotation
from longtail_drive.messages import control
from longtail_drive.planning.maneuver import REAR_AXLE
from longtail_drive.planning.reference_path import ReferencePath


def fixture(now):
    path = ReferencePath([[0.0, 0.0], [45.0, 0.0]])
    pose = np.array([15.0, 0.2, -0.12])
    heading = np.array([np.cos(pose[2]), np.sin(pose[2])])
    history = [(now - back / 0.40, np.r_[pose[:2] - back * heading, pose[2]]) for back in np.linspace(1.30, 0.04, 18)]
    rear_ground = np.array([[-5.0, y] for y in np.linspace(-1.25, 1.25, 15)])
    rear_ground = rear_ground @ planar_rotation(pose[2]).T + pose[:2]
    ground = np.vstack((rear_ground, [[x, y] for x in np.linspace(17.0, 22.1, 23) for y in np.linspace(-0.5, 1.0, 8)]))
    events = []
    agent = SimpleNamespace(
        path=path,
        map=object(),
        obstacles=np.empty((0, 2)),
        tracks=[],
        channel_surfaces=(now, np.empty((0, 2)), ground),
        loc=SimpleNamespace(gnss_trusted=True, innovation=0.01, accepted_stamp=now),
        speed_observed_at=now,
        obstacle_time=now,
        last_reverse=False,
        steer=0.0,
        steer_model=SteeringModel(),
        _corridor_window=lambda start, end: (-1.9, 1.9),
        trace=SimpleNamespace(write=events.append),
    )
    return agent, pose, history, events


class TestChannelEscape(unittest.TestCase):
    def test_positive_retrace_uses_only_recent_forward_history(self):
        agent, pose, history, _ = fixture(4.0)
        reverse, status = channel_escape.recovery_plan(agent, 4.0, pose, history, REAR_AXLE, _channel_traffic_clear)
        self.assertEqual(status, "ready")
        self.assertGreater(np.linalg.norm(reverse[-1, :2] - pose[:2]), 0.65)
        self.assertLessEqual(np.linalg.norm(reverse[-1, :2] - pose[:2]), channel_escape.MAX_REVERSE_M)
        self.assertTrue(all(any(np.array_equal(p, recorded) for _, recorded in history) for p in reverse[1:]))

    def test_rear_ground_and_recent_history_are_required(self):
        now = 4.0
        agent, pose, history, _ = fixture(now)
        result, status = channel_escape.recovery_plan(agent, now, pose, [], REAR_AXLE, _channel_traffic_clear)
        self.assertEqual((result, status), (None, "no-traversed-rear-path"))
        agent.channel_surfaces = (now - 0.11, *agent.channel_surfaces[1:])
        result, status = channel_escape.recovery_plan(agent, now, pose, history, REAR_AXLE, _channel_traffic_clear)
        self.assertEqual((result, status), (None, "rear-unobserved"))

    def test_static_and_dynamic_rear_hazards_refuse_retrace(self):
        agent, pose, history, _ = fixture(4.0)
        agent.obstacles = np.column_stack((np.full(30, 11.95), np.linspace(-1.8, 1.8, 30)))
        reverse, status = channel_escape.recovery_plan(agent, 4.0, pose, history, REAR_AXLE, _channel_traffic_clear)
        self.assertIsNone(reverse)
        self.assertEqual(status, "no-safe-reverse-forward-path")
        agent.obstacles = np.empty((0, 2))
        agent.tracks = [
            dict(
                moving=True,
                center=np.array([9.1, 0.2]),
                velocity=np.array([2.0, 0.0]),
                lo=np.array([8.1, -0.55]),
                hi=np.array([10.1, 0.9]),
            )
        ]
        reverse, _ = channel_escape.recovery_plan(agent, 4.0, pose, history, REAR_AXLE, _channel_traffic_clear)
        self.assertIsNone(reverse)

    def test_reverse_hold_keeps_gear_when_rear_ground_goes_stale(self):
        now = 4.0
        agent, pose, history, events = fixture(now)
        bay = ChannelBay.__new__(ChannelBay)
        bay.phase, bay.exit_trail = "handoff", history
        bay._begin_recovery(agent, now, 0.0, pose[:2], pose[2])
        self.assertEqual(bay.phase, "recover-reverse")
        self.assertEqual(events[-1]["ev"], "channel_recovery_reverse")
        agent.last_reverse = True
        old = bay.step(agent, now + 0.15, 0.18, pose[:2], pose[2], 0.05)
        self.assertTrue(old["reverse"])
        self.assertEqual((old["throttle"], old["brake"]), (0.0, 1.0))

    def test_wait_for_actual_stop_before_forward(self):
        now = 4.0
        agent, pose, _, events = fixture(now)
        bay = ChannelBay.__new__(ChannelBay)
        bay.phase, bay.recovery_started = "recover-reverse", now - 1.0
        finished = np.vstack((pose + [0.4, 0.0, 0.0], pose))
        bay.follower = PathFollower([(finished, -1)])
        bay.follower.done = True
        agent.last_reverse = True
        with patch.object(channel_escape, "forward_path", return_value=finished) as search:
            still_reversing = bay.step(agent, now, 0.11, pose[:2], pose[2], 0.05)
            self.assertTrue(still_reversing["reverse"])
            self.assertEqual(bay.phase, "recover-reverse")
            search.assert_not_called()
            at_rest = bay.step(agent, now + 0.05, 0.02, pose[:2], pose[2], 0.05)
        self.assertEqual((at_rest["reverse"], at_rest["brake"]), (True, 1.0))
        self.assertEqual(bay.phase, "rejoin")
        self.assertTrue(bay.recovery_forward)
        self.assertEqual(events[-1]["ev"], "channel_recovery_forward")

    def test_missing_map_or_stale_pose_and_speed_do_not_start_recovery(self):
        now = 4.0
        for loss in ("map", "gps", "speed"):
            with self.subTest(loss=loss):
                agent, pose, history, _ = fixture(now)
                if loss == "map":
                    agent.map = None
                elif loss == "gps":
                    agent.loc.accepted_stamp = now - 0.16
                else:
                    agent.speed_observed_at = now - 0.13
                bay = ChannelBay.__new__(ChannelBay)
                bay.phase, bay.exit_trail = "handoff", history
                bay._begin_recovery(agent, now, 0.0, pose[:2], pose[2])
                self.assertEqual(bay.phase, "handoff")

    def test_full_policy_outage_retains_reverse_gear(self):
        now = 4.0
        agent = Agent()
        simulated, pose, _, _ = fixture(now)
        agent.bay = SimpleNamespace(phase="recover-reverse")
        agent.last_reverse = True
        agent.parking_change_pending_stop = False
        agent.last_time, agent.last_trace, agent.step_count = now - 0.05, now, 0
        agent.loc = SimpleNamespace(update=Mock(return_value=True), position=pose[:2], heading=pose[2])
        agent.path, agent.moved_origin = simulated.path, pose[:2] - [4.0, 0.0]
        agent.specs, agent.steer, agent.speed, agent.mrm_enabled = {"front": {}}, 0.0, 0.14, False
        agent.map, agent.detour, agent.crumbs = None, None, []
        agent._perceive = Mock(return_value=0.38)
        agent._safe_stop = Mock(return_value=control(0.0, 0.0, 0.4, False))
        request = {"simulation_time": now, "sensors": {"speed": {"data": [0.14], "timestamp": now}}}
        result = agent._run_step(request)
        self.assertEqual((result["reverse"], result["throttle"], result["brake"]), (True, 0.0, 1.0))
        duplicate = agent._run_step(request)
        self.assertEqual((duplicate["reverse"], duplicate["throttle"], duplicate["brake"]), (True, 0.0, 1.0))

    def test_latched_sweep_rechecks_same_object_after_ordinary_control_stops(self):
        now = 4.0
        agent, pose, _, _ = fixture(now)
        rotation = planar_rotation(pose[2])
        contact = np.column_stack((np.full(9, 2.8), np.linspace(-0.2, 0.2, 9))) @ rotation.T + pose[:2]
        agent.obstacles = contact
        agent.v_target, agent.hit_xy = 0.0, None
        route_cmd = control(0.0, 0.5, 0.0)
        stopped_cmd = control(0.0, 0.0, 0.72)
        agent._drive = Mock(side_effect=(route_cmd, stopped_cmd, stopped_cmd, stopped_cmd, stopped_cmd))
        bay = ChannelBay.__new__(ChannelBay)
        bay.phase, bay.handoff_start, bay.handoff_block = "handoff", None, None
        with (
            patch.object(bay, "_begin_recovery") as probe,
            patch("longtail_drive.behaviors.narrow_passage._channel_rejoin_path", return_value=None),
        ):
            self.assertEqual(bay.step(agent, now, 0.0, pose[:2], pose[2], 0.05)["brake"], 1.0)
            agent.obstacle_time = now + 0.2
            self.assertEqual(bay.step(agent, now + 0.2, 0.0, pose[:2], pose[2], 0.05)["brake"], 1.0)
            probe.assert_not_called()
            self.assertEqual(bay.step(agent, now + 0.5, 0.0, pose[:2], pose[2], 0.05)["brake"], 1.0)
            probe.assert_not_called()
            agent.obstacle_time = now + 0.55
            self.assertEqual(bay.step(agent, now + 0.55, 0.0, pose[:2], pose[2], 0.05)["brake"], 1.0)
            probe.assert_called_once()
            agent.obstacles = contact + rotation[:, 1] * 1.4
            agent.obstacle_time = now + 0.6
            self.assertIs(bay.step(agent, now + 0.6, 0.0, pose[:2], pose[2], 0.05), stopped_cmd)
            self.assertIsNone(bay.preview_contact)


if __name__ == "__main__":
    unittest.main()
