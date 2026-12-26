import math
import unittest
from types import SimpleNamespace

import numpy as np

from longtail_drive.behaviors.parking_maneuver import ExitManeuver
from longtail_drive.planning.reference_path import ReferencePath


class ShoulderExitTest(unittest.TestCase):
    def setUp(self):
        self.now = 20.0
        self.position = np.array([12.0, 3.2])
        self.agent = SimpleNamespace(
            request={"sensors": {"speed": {"timestamp": self.now, "data": [0.0]}}},
            obstacle_time=self.now,
            loc=SimpleNamespace(gnss_trusted=True, accepted_stamp=self.now, last_imu_stamp=self.now),
            path=ReferencePath([[0.0, 0.0], [60.0, 0.0]]),
            map=SimpleNamespace(corridor=self.corridor),
        )

    @staticmethod
    def corridor(position, heading, allow_side=False):
        return -2.1, 5.4 if allow_side else 1.75, 3.5, False

    def obstructed(self, point, *, stationary=True, moving=False, velocity=(0.0, 0.0)):
        points = self.agent.obstacles = np.asarray([point])
        self.agent.tracks = [
            dict(
                lo=points[0],
                hi=points[0],
                points=points,
                moving=moving,
                velocity=np.array(velocity),
                still=0.6 if stationary else 0.0,
            )
        ]
        exit_plan = ExitManeuver(self.agent, {"R": 3.74, "lateral": 3.04}, self.position, 0.0)
        return exit_plan._departure_obstruction(self.agent, self.now, 0.0, self.position, 0.0)

    def test_tracked_shoulder_buffer_is_not_body_contact(self):
        self.assertIsNone(self.obstructed([12.15, 4.334]))

    def test_shoulder_body_contact_still_brakes(self):
        self.assertEqual(self.obstructed([12.15, 4.19]), "departure_static_occupancy")

    def test_unclassified_shoulder_buffer_still_brakes(self):
        self.assertEqual(self.obstructed([12.15, 4.334], stationary=False), "departure_static_occupancy")

    def test_shoulder_buffer_brakes_without_trusted_map(self):
        self.agent.map = None
        self.assertEqual(self.obstructed([12.15, 4.334]), "departure_static_occupancy")

    def test_public_lane_obstacle_keeps_the_full_margin(self):
        self.position = np.array([12.0, 0.0])
        self.assertEqual(self.obstructed([12.15, -1.15]), "departure_static_occupancy")

    def test_predicted_motion_has_full_protection_on_shoulder(self):
        self.assertEqual(
            self.obstructed([12.15, 4.39], moving=True, velocity=(0.0, -0.22)), "departure_moving_occupancy"
        )

    def test_untrusted_observations_remain_a_hard_hold(self):
        self.agent.obstacle_time -= 0.13
        self.assertEqual(self.obstructed([12.15, 4.334]), "departure_observations_unavailable")

    def turning_plan(self, yaw):
        step = np.arange(29) * 0.05
        return np.column_stack(
            (
                self.position[0] + np.cos(yaw) * step,
                self.position[1] + np.sin(yaw) * step,
                np.full_like(step, yaw),
            )
        )

    def test_larger_turn_is_permitted_only_while_following_forward_lane_return(self):
        yaw = math.radians(-24.0)
        plan = self.turning_plan(yaw)
        check = ExitManeuver._following_lane_return
        self.assertTrue(check(self.agent, 12.0, 1, self.position, yaw, yaw, plan))
        self.assertFalse(check(self.agent, 12.0, 1, self.position + [0.0, 0.50], yaw, yaw, plan))
        self.assertFalse(check(self.agent, 12.0, 1, self.position, yaw + math.radians(9), yaw, plan))
        self.assertFalse(check(self.agent, 12.0, 1, self.position, -yaw, -yaw, self.turning_plan(-yaw)))

    def test_larger_turn_keeps_the_full_plan_inside_reliable_corridor(self):
        yaw = math.radians(-27.0)
        plan = self.turning_plan(yaw)
        self.agent.map.corridor = lambda xy, heading, allow_side=False: (-2.1, 4.8 if allow_side else 1.75, 3.5, False)
        self.assertFalse(ExitManeuver._following_lane_return(self.agent, 12.0, 1, self.position, yaw, yaw, plan))

    def test_larger_turn_with_stationary_shoulder_witness_still_requires_tracking(self):
        yaw = math.radians(-24.0)
        plan = self.turning_plan(yaw)
        exit_plan = ExitManeuver(self.agent, {"R": 3.74, "lateral": 3.04}, self.position, yaw)
        point = np.array([14.0, 4.1])
        exit_plan.blocking_points = point[None]
        self.agent.tracks = [dict(lo=point, hi=point, moving=False, velocity=np.zeros(2), still=0.8)]
        self.assertTrue(exit_plan._stationary_shoulder_witnesses(self.agent, self.position, yaw, plan))
        self.agent.tracks[0]["still"] = 0.0
        self.assertFalse(exit_plan._stationary_shoulder_witnesses(self.agent, self.position, yaw, plan))


if __name__ == "__main__":
    unittest.main()
