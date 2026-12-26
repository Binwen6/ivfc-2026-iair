"""Coordinate transforms and the map georeference."""

from __future__ import annotations

import math

import numpy as np

EARTH_RADIUS_M = 6_378_137.0


def rotation_from_spec(spec):
    """Return CARLA's sensor-to-actor rotation for X forward, Y right, Z up."""
    pitch, yaw, roll = (math.radians(float(spec[key])) for key in ("pitch", "yaw", "roll"))
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    return np.array(
        [
            [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
            [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
            [sp, -cp * sr, cp * cr],
        ]
    )


def angle_difference(target, current):
    return (target - current + math.pi) % (2 * math.pi) - math.pi


def planar_rotation(heading):
    cosine, sine = math.cos(heading), math.sin(heading)
    return np.array([[cosine, -sine], [sine, cosine]])


class RouteGeoreference:
    """Recover metric CARLA map coordinates from public paired GNSS/XYZ points."""

    def __init__(self, route):
        self.origin_lat = math.radians(float(route["gps"][0]["lat"]))
        self.origin_lon = math.radians(float(route["gps"][0]["lon"]))
        self.world = np.array([[p["x"], p["y"]] for p in route["world"]], dtype=float)
        raw = self.project([p["lat"] for p in route["gps"]], [p["lon"] for p in route["gps"]])
        projected_center = raw - raw.mean(axis=0)
        world_center = self.world - self.world.mean(axis=0)
        # The public GNSS/world pairs determine the sign of each map axis.
        self.scale = np.ones(2)
        for axis in range(2):
            projected_axis = projected_center[:, axis]
            variation = np.dot(projected_axis, projected_axis)
            if np.ptp(projected_axis) > 0.02:
                scale = np.dot(projected_axis, world_center[:, axis]) / variation
                if 0.5 <= abs(scale) <= 2.0:
                    self.scale[axis] = scale
        self.offset = np.median(self.world - raw * self.scale, axis=0)

    def project(self, latitude, longitude):
        latitude = np.deg2rad(latitude)
        longitude = np.deg2rad(longitude)
        lon_delta = (longitude - self.origin_lon + math.pi) % (2 * math.pi) - math.pi
        mercator = np.arcsinh(np.tan(latitude)) - math.asinh(math.tan(self.origin_lat))
        return EARTH_RADIUS_M * math.cos(self.origin_lat) * np.stack((lon_delta, mercator), axis=-1)

    def position(self, latitude, longitude):
        return self.project(latitude, longitude) * self.scale + self.offset
