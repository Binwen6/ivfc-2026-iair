"""Exercise entry, passing clearance, and return with a synthetic S5 corridor."""

import math
import unittest

import numpy as np
from support import MAP, standard_sensors

from longtail_drive.agent import Agent
from longtail_drive.geometry import EARTH_RADIUS_M, planar_rotation
from longtail_drive.perception.lidar import EGO_HALF_LENGTH, EGO_HALF_WIDTH

STEP_S = 0.05
LANE_Y = 1.75
BARRIER_Y = LANE_Y - 0.55
BARRIER_START = 26.0
BARRIER_END = 66.0
CONE_RADIUS = 0.18
CAMERAS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")


def barrier_surface(spacing):
    x = np.arange(BARRIER_START, BARRIER_END + 0.5 * spacing, spacing)
    y = np.linspace(BARRIER_Y - 0.16, BARRIER_Y, max(2, int(0.16 / spacing) + 1))
    return np.vstack(
        (
            np.column_stack((x, np.full_like(x, BARRIER_Y))),
            np.column_stack((x, np.full_like(x, BARRIER_Y - 0.16))),
            np.column_stack((np.full_like(y, BARRIER_START), y)),
            np.column_stack((np.full_like(y, BARRIER_END), y)),
        )
    )


def body_clearance(points, body, rotation):
    outside = np.maximum(
        np.abs((points - body) @ rotation) - [EGO_HALF_LENGTH, EGO_HALF_WIDTH],
        0.0,
    )
    return float(np.linalg.norm(outside, axis=1).min())


def corridor_replay(cone_x, protrusion):
    road = MAP.replace(
        "</right>",
        '<lane id="-2" type="driving" level="false"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane></right>',
    )
    world = [dict(x=float(x), y=LANE_Y, z=0, yaw=0, command="LANEFOLLOW") for x in (0, 50, 100)]
    gps = [dict(lat=0.0, lon=math.degrees(p["x"] / EARTH_RADIUS_M), z=0.0, command="LANEFOLLOW") for p in world]
    agent = Agent()
    agent.reset(
        dict(
            sensors=standard_sensors(),
            map=dict(content=road),
            navigation=dict(routes=dict(dense=dict(world=world, gps=gps))),
            task=dict(type="navigate_to_destination", instruction="Proceed safely and legally."),
        )
    )
    barrier = barrier_surface(0.01)
    cone = np.array([cone_x, BARRIER_Y + protrusion - CONE_RADIUS])
    angles = np.linspace(0.0, 2.0 * math.pi, 28, endpoint=False)
    cone_samples = cone + CONE_RADIUS * np.column_stack((np.cos(angles), np.sin(angles)))
    cloud = np.vstack((barrier_surface(0.16), cone_samples))
    gps_offset = np.array([agent.specs["gps"][axis] for axis in ("x", "y")])
    cameras = {name: np.zeros((2, 2, 4), dtype=np.uint8) for name in CAMERAS}
    body = np.array([0.0, LANE_Y])
    heading = speed = yaw_rate = 0.0
    minimum_clearance = math.inf
    frames_in_zone = frames_in_band = 0

    for frame in range(950):
        timestamp = frame * STEP_S
        rotation = planar_rotation(heading)
        local_cloud = (cloud - body) @ rotation
        nearby = local_cloud[np.sum(local_cloud**2, axis=1) < 35.0**2]
        # Paired returns represent the ground and the top of each obstacle.
        lidar = np.column_stack((np.vstack((nearby, nearby)), np.repeat([0.0, 0.7], len(nearby))))
        lidar = (lidar - agent.lidar.offset) @ agent.lidar.rotation
        gps_xy = body + gps_offset @ rotation.T
        lat = math.degrees(math.atan(math.sinh((gps_xy[1] - LANE_Y) / EARTH_RADIUS_M)))
        observations = dict(
            speed=[speed],
            gps=[lat, math.degrees(gps_xy[0] / EARTH_RADIUS_M), 0.0],
            imu=[0.0, 0.0, 9.81, 0.0, 0.0, yaw_rate, heading + math.pi / 2.0],
            lidar=np.column_stack((lidar, np.ones(len(lidar)))).astype(np.float32),
            **cameras,
        )
        command = agent.run_step(
            dict(
                frame_id=frame,
                simulation_time=timestamp,
                sensors={key: dict(valid=True, timestamp=timestamp, data=data) for key, data in observations.items()},
            )
        )
        clearance_to_cone = body_clearance(cone[None, :], body, rotation) - CONE_RADIUS
        minimum_clearance = min(minimum_clearance, body_clearance(barrier, body, rotation), clearance_to_cone)
        if BARRIER_START + 2.0 < body[0] < BARRIER_END - 2.0:
            frames_in_zone += 1
            frames_in_band += abs(body[1] - (BARRIER_Y + 1.30)) <= 0.30
        if body[0] > 85.0:
            break

        # Integrate a bicycle model about the rear axle. Observations are at the body centre.
        acceleration = 4.0 * command["throttle"] - 7.0 * command["brake"] - 0.16 - 0.018 * speed**2
        next_speed = max(0.0, speed + STEP_S * acceleration)
        signed_speed = 0.5 * (speed + next_speed) * (-1 if command["reverse"] else 1)
        yaw_rate = signed_speed * math.tan(0.70 * command["steer"]) / 2.85
        next_heading = heading + STEP_S * yaw_rate
        midpoint_heading = 0.5 * (heading + next_heading)
        rear = body - 1.4 * np.array([math.cos(heading), math.sin(heading)])
        rear += STEP_S * signed_speed * np.array([math.cos(midpoint_heading), math.sin(midpoint_heading)])
        body = rear + 1.4 * np.array([math.cos(next_heading), math.sin(next_heading)])
        heading, speed = next_heading, next_speed

    band_fraction = frames_in_band / frames_in_zone if frames_in_zone else 0.0
    return body, minimum_clearance, band_fraction


class ConstructionCorridorReplayTests(unittest.TestCase):
    def test_clean_row_enters_the_centre_band_and_returns_to_nominal_lane(self):
        final, clearance, band = corridor_replay(cone_x=48.0, protrusion=0.0)
        self.assertGreater(final[0], 85.0)
        self.assertLess(abs(final[1] - LANE_Y), 0.25)
        self.assertGreaterEqual(clearance, 0.15)
        self.assertGreaterEqual(band, 0.95)

    def test_late_protrusion_clears_the_body_before_returning(self):
        final, clearance, band = corridor_replay(cone_x=63.0, protrusion=0.42)
        self.assertGreater(final[0], 85.0)
        self.assertLess(abs(final[1] - LANE_Y), 0.25)
        self.assertGreaterEqual(clearance, 0.15)
        self.assertGreaterEqual(band, 0.75)
