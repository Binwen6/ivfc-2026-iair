"""S10 map-aware terminal alignment on synthetic public-interface fixtures."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from longtail_drive.behaviors.fault_pullover import mrm_step
from longtail_drive.behaviors.parking_maneuver import ParkingManeuver
from longtail_drive.control.controllers import SteeringModel
from longtail_drive.mapping.opendrive import RoadMap
from longtail_drive.planning.reference_path import ReferencePath


def opendrive(shoulder=2.5, separator=False, junction=False):
    def lane(number, kind, width):
        return (
            f'<lane id="{number}" type="{kind}" level="false"><width sOffset="0" a="{width}" b="0" c="0" d="0"/></lane>'
        )

    left = lane(1, "driving", 3.5)
    right = lane(-1, "driving", 3.5)
    for sign in (-1, 1):
        outer = ""
        first = 2
        if separator:
            outer += lane(sign * first, "border", 0.3)
            first += 1
        if shoulder is not None:
            outer += lane(sign * first, "shoulder", shoulder)
            outer += lane(sign * (first + 1), "shoulder", 0.65)
        if sign < 0:
            right += outer
        else:
            left += outer
    junction_id = 1 if junction else -1
    return RoadMap(
        f'<OpenDRIVE><road id="1" length="80" junction="{junction_id}"><planView>'
        '<geometry s="0" x="0" y="0" hdg="0" length="80"><line/></geometry>'
        '</planView><lanes><laneSection s="0">'
        f"<left>{left}</left><right>{right}</right>"
        "</laneSection></lanes></road></OpenDRIVE>"
    )


def parking_context(road_map):
    path = ReferencePath([[0.0, 1.75], [80.0, 1.75]])
    station = 30.0
    centre = path.offset_point(np.array([station]), np.array([3.17]))[0]
    points = centre + np.array([(x, y) for x in (-4.5, 4.5) for y in np.linspace(-1.1, 1.1, 31)])
    agent = SimpleNamespace(
        map=road_map,
        path=path,
        steer=0.0,
        steer_model=SteeringModel(),
        obstacles=points,
        obstacle_time=0.0,
        last_reverse=False,
        memory_points=lambda **_: np.empty((0, 2)),
        trace=SimpleNamespace(write=lambda _: None),
    )
    park = ParkingManeuver(agent, centre, 0.0, 3.17, 9.0, "mrm")
    park.phase = "align"
    park.plan = dict(R=3.75)
    agent.mrm_state = dict(phase="park", fault_since=None, healthy_since=None, maneuver=park, exit=None, parked_at=None)
    return agent, park


def tick(agent, park, now, *, fresh_gps=True, fresh_imu=True):
    gps_age = 0.0 if fresh_gps else 0.5
    imu_age = 0.0 if fresh_imu else 0.5
    agent.obstacle_time = now
    agent.request = dict(
        sensors=dict(
            gps=dict(valid=True, timestamp=now - gps_age, data=[0.0, 0.0, 0.0]),
            imu=dict(valid=True, timestamp=now - imu_age, data=[0.0, 0.0, 9.81, 0.0, 0.0, 0.0, 0.0]),
        )
    )
    position = park.centre + np.array([0.10, -0.30])
    return mrm_step(agent, now, 0.0, position, math.radians(-2.5), 30.10, 2.87, gps_age, 0.0, 0.05)


class PrimaryShoulderTests(unittest.TestCase):
    def test_first_adjacent_shoulder_in_both_travel_directions(self):
        road_map = opendrive()
        for xy, heading, lane_id in (([30.0, 1.75], 0.0, -2), ([30.0, -1.75], math.pi, 2)):
            with self.subTest(heading=heading):
                key, inner, outer = road_map.primary_shoulder(xy, heading)
                self.assertEqual(key[-1], lane_id)
                np.testing.assert_allclose([inner, outer], [1.75, 4.25], atol=1e-10)
                self.assertAlmostEqual(road_map.corridor(xy, heading, allow_side=True)[1], 4.90)

    def test_no_shoulder_or_barrier_or_junction_gives_no_mapped_target(self):
        for road_map in (opendrive(shoulder=None), opendrive(separator=True), opendrive(junction=True)):
            with self.subTest(road_map=road_map):
                self.assertIsNone(road_map.primary_shoulder([30.0, 1.75], 0.0))
                agent, park = parking_context(road_map)
                self.assertIs(park._mapped_mrm_target(agent, 0.0, 30.1), park.centre)


class MappedMinimumRiskParkingTests(unittest.TestCase):
    def test_narrow_shoulder_projects_laterally_without_changing_station(self):
        agent, park = parking_context(opendrive())
        target = park._mapped_mrm_target(agent, math.radians(-2.5), 30.1)
        np.testing.assert_allclose(target[0], park.centre[0], atol=1e-10)
        self.assertAlmostEqual(target[1] - 1.75, 3.00325, places=4)
        self.assertLess(target[1], park.centre[1])

    def test_wide_shoulder_preserves_safe_lidar_target(self):
        agent, park = parking_context(opendrive(shoulder=3.5))
        self.assertIs(park._mapped_mrm_target(agent, 0.0, 30.1), park.centre)

    def test_absent_unusable_or_outlier_map_leaves_original_target(self):
        class BadMap:
            def primary_shoulder(self, position, heading):
                return ("test", 0, -2), float("nan"), float("inf")

        for road_map, heading in ((None, 0.0), (BadMap(), 0.0), (opendrive(), math.pi / 2.0)):
            with self.subTest(road_map=road_map, heading=heading):
                agent, park = parking_context(road_map)
                self.assertIs(park._mapped_mrm_target(agent, heading, 30.1), park.centre)

    def test_initial_stale_pose_has_same_fallback_as_absent_map(self):
        without, first = parking_context(None)
        with_map, second = parking_context(opendrive())
        baseline = tick(without, first, 0.0)
        self.assertEqual(tick(with_map, second, 0.0, fresh_gps=False), baseline)
        self.assertFalse(second.mrm_uses_map)
        self.assertIs(second.mrm_alignment_origin, second.centre)

    def test_losing_either_localization_sensor_pauses_active_mapped_correction(self):
        losses = ((False, True), (True, False))
        for fresh_gps, fresh_imu in losses:
            with self.subTest(fresh_gps=fresh_gps, fresh_imu=fresh_imu):
                agent, park = parking_context(opendrive())
                tick(agent, park, 0.0)
                self.assertTrue(park.mrm_uses_map)
                self.assertIsNotNone(park.correction)
                follower = park.correction
                with patch.object(follower, "step", wraps=follower.step) as follow:
                    hold = tick(agent, park, 0.05, fresh_gps=fresh_gps, fresh_imu=fresh_imu)
                    self.assertEqual((hold["throttle"], hold["brake"]), (0.0, 1.0))
                    follow.assert_not_called()
                    tick(agent, park, 0.10)
                    follow.assert_called_once()
                self.assertIs(park.correction, follower)


if __name__ == "__main__":
    unittest.main()
