"""Boundary cases for road evidence. No case identifiers in policy inputs."""

import math
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
from support import standard_sensors

from longtail_drive.agent import Agent
from longtail_drive.behaviors.detour_review import DownstreamReview
from longtail_drive.behaviors.routing import expert, fault_instruction
from longtail_drive.perception.lidar import LidarProcessor
from longtail_drive.perception.road_evidence import CapturePoses, RoadEvidence, camera_projection, radar_support
from longtail_drive.perception.road_segmentation import YolopRoad
from longtail_drive.planning.reference_path import ReferencePath


class ViewTests(unittest.TestCase):
    def setUp(self):
        self.specs = {s["id"]: s for s in standard_sensors()}

    def test_right_front_camera_before_the_turn(self):
        for bearing in (57.0, 65.0, 75.0):
            a = math.radians(bearing)
            best = camera_projection(self.specs, 45 * np.array([math.cos(a), math.sin(a)]), np.zeros(2), 0.0)
            self.assertEqual(best[1], "front_right")

    def test_projection_rotates_with_ego(self):
        self.assertEqual(camera_projection(self.specs, [3.0, 44.0], np.array([3.0, 4.0]), math.pi / 2)[1], "front")

    def test_pose_wrap_and_teleport(self):
        poses = CapturePoses()
        poses.push(1.0, np.array([0.0, 0.0]), math.radians(179))
        poses.push(1.1, np.array([-1.0, 0.0]), math.radians(-179))
        xy, yaw = poses.at(1.05)
        self.assertAlmostEqual(xy[0], -0.5)
        self.assertAlmostEqual(abs(yaw), math.pi)
        self.assertIsNone(poses.at(1.2))
        poses.push(1.15, np.array([18.0, 0.0]), 0.0)
        self.assertIsNone(poses.at(1.1))

    def test_sparse_without_measured_patch_cannot_be_promoted(self):
        proc = LidarProcessor(dict(x=0.0, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0))
        sparse = np.array([[49.0, y, 0.65] for y in [-0.7, -0.1, 0.6]])
        self.assertEqual(len(RoadEvidence.sparse(proc, sparse)[0]), 0)
        left = np.array([[46.0, -2.0 - i * 0.05, 0.0] for i in range(24)])
        self.assertEqual(len(RoadEvidence.sparse(proc, np.vstack((left, sparse)))[0]), 0)
        both = np.vstack((left, left * [1, -1, 1], sparse))
        self.assertEqual(len(RoadEvidence.sparse(proc, both)[0]), 3)

    def test_missing_frame_resets_approval(self):
        proc = LidarProcessor(dict(x=0.0, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0))
        a = NS(
            loc=NS(gnss_trusted=True),
            last_reverse=False,
            speed_observed_at=0.0,
            request={"frame_id": 0},
            path=ReferencePath([(0.0, 0.0), (80.0, 0.0)]),
            lidar=proc,
        )
        v = DownstreamReview("active")
        item = dict(timestamp=0.0, frame_id=0, data=np.array([[42.0, 0.0, 1.0]]))
        v.capture(a, item, 0.0, np.zeros(2), 0.0)
        self.assertEqual(v.accepted_at, 0.0)
        v.pending = object()
        a.request["frame_id"] = 1
        v.capture(a, item, 0.05, np.zeros(2), 0.0)
        self.assertIsNone(v.accepted_at)
        self.assertIsNone(v.pending)
        a.loc.gnss_trusted = False
        v.capture(a, item, 0.10, np.zeros(2), 0.0)
        self.assertFalse(v.view.frames)

    def test_radar_b2d_order_and_independent_motion_veto(self):
        spec = dict(x=0.0, y=0.0, z=0.5, roll=0.0, pitch=0.0, yaw=0.0)
        sample = dict(frame_id=4, timestamp=1.0, valid=True, data=np.array([[35.0, 0.0, 0.0, 4.0]]))
        a = NS(specs={"radar_front": spec}, speed=4.0, request={"frame_id": 4, "sensors": {"radar_front": sample}})
        call = lambda: radar_support(a, np.array([35.0, 0.0]), np.zeros(2), 0.0, 1.0, 1.0)
        self.assertEqual(call(), "consistent")
        sample["data"][0, 3] = 9.0
        self.assertEqual(call(), "moving")
        sample.update(timestamp=0.95, frame_id=3)
        self.assertEqual(call(), "unknown")

    def test_yolop_cropped_box_must_agree_with_projected_position(self):
        model = YolopRoad.__new__(YolopRoad)
        model.session = Mock()
        model.session.get_outputs.return_value = [NS(name="det_out")]
        model.name = "images"
        model.height = model.width = 320
        model.strict_cuda = False
        model.session.run.return_value = [np.array([[[160.0, 160.0, 34.0, 28.0, 0.8, 0.9]]])]
        im = np.zeros((900, 1600, 4), dtype=np.uint8)
        self.assertAlmostEqual(model.vehicle_score(im, 800.0, 450.0, 29.0), 0.72)
        model.session.run.return_value = [np.array([[[35.0, 160.0, 34.0, 28.0, 0.99, 0.99]]])]
        self.assertEqual(model.vehicle_score(im, 800.0, 450.0, 29.0), 0.0)
        self.assertEqual(model.session.run.call_args[0][0], ["det_out"])

    def test_no_unreliable_class_score(self):
        model = YolopRoad.__new__(YolopRoad)
        self.assertIsNone(model.vehicle_score(None, 20, 30, 5))


class RoutingTests(unittest.TestCase):
    def agent(self):
        return NS(
            mrm_state=None, mrm_enabled=False, behaviour=None, bay=None, detour=None, _meeting_active=lambda: False
        )

    def test_id_has_no_strategy_semantics(self):
        a = self.agent()
        for ident in ("S10-pretend-fault", "parking", "S4-closure", "random", None):
            a.task = dict(task_id=ident, type="navigate_to_destination", instruction="Proceed safely.")
            self.assertEqual(expert(a), "navigation")
            self.assertFalse(fault_instruction(a.task))

    def test_only_task_boundary_invalidates_preview(self):
        agent = Agent()
        agent.review_mode = "active"
        agent.task = {"task_id": "first", "type": "navigate_to_destination"}
        agent.behaviour = None
        preview = agent.detour_review
        agent._update_task(dict(agent.task))
        self.assertIs(agent.detour_review, preview)
        agent._update_task(dict(agent.task, task_id="arbitrary"))
        self.assertIsNot(agent.detour_review, preview)
        self.assertFalse(agent.mrm_enabled)

    def test_fault_semantic_update_does_not_disarm_in_progress(self):
        agent = Agent()
        agent.review_mode = "active"
        agent.task = {"task_id": "a", "type": "navigate_to_destination"}
        agent.behaviour = None
        agent._update_task(dict(agent.task, instruction="Please pull over when necessary."))
        self.assertTrue(agent.mrm_enabled)
        agent.mrm_state = {"phase": "slow"}
        agent._update_task(dict(agent.task, instruction="Ordinary route"))
        self.assertTrue(agent.mrm_enabled)
        self.assertEqual(expert(agent), "fault")

    def test_priority_and_normal_return(self):
        a = self.agent()
        a.guide = {}
        self.assertEqual(expert(a), "construction")
        a.bay = object()
        self.assertEqual(expert(a), "meeting")
        a.detour = object()
        self.assertEqual(expert(a), "detour")
        a.behaviour = object()
        self.assertEqual(expert(a), "parking")
        a.mrm_enabled = True
        self.assertEqual(expert(a), "fault-watch")
        a.mrm_state = {"phase": "park"}
        self.assertEqual(expert(a), "fault")


if __name__ == "__main__":
    unittest.main()
