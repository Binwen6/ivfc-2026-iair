"""Dead-reckoning-first ego localisation with gated GNSS and compass aiding.

CARLA's speedometer and gyroscope are noise free, so wheel-speed and
yaw-rate integration is accurate over tens of metres.  GNSS is used to bound
long-term drift, but only while it agrees with dead reckoning; slowly drifting
or frozen fixes (S7 drift, S10 localisation fault) are rejected instead of
being followed into the next lane.
"""

from __future__ import annotations

import math

import numpy as np

from longtail_drive.geometry import angle_difference, planar_rotation

GNSS_TAU_S = 4.0  # correction time constant while GNSS is trusted
GNSS_GATE_M = 0.30  # base innovation gate
GNSS_GATE_PER_M = 0.012  # gate growth per metre driven without accepted fix
COMPASS_GAIN = 0.02  # per-update compass blend while consistent
COMPASS_GATE = math.radians(2.5)
REAR_AXLE_TO_CENTRE = 1.40  # m; the rear axle has no kinematic side slip
STEADY_WINDOW_S = 4.0  # a constant GNSS/DR disagreement this long is DR error
STEADY_RANGE_M = 0.15


class Localizer:
    def __init__(self, georeference, gps_spec, route_heading=None):
        self.geo = georeference
        self.gps_offset = np.array([gps_spec["x"], gps_spec["y"]], dtype=float)
        self.position = None
        self.heading = None
        self.route_heading = route_heading
        self.last_time = None
        self.last_gps_stamp = -math.inf
        self.last_imu_stamp = -math.inf
        self.accepted_stamp = -math.inf
        self.distance_since_fix = 0.0
        self.innovation = 0.0
        self.gnss_rejects = 0
        self.gnss_trusted = True
        self.gyro_sign = 1.0
        self._sign_votes = 0.0
        self._last_compass = None
        self.odometer = 0.0
        self._reject_log = []  # (time, odometer, offset) while GNSS is rejected

    @staticmethod
    def _compass_heading(imu_values):
        return float(imu_values[6]) - math.pi / 2

    def update(self, now, speed, gps, imu):
        """Advance the estimate. ``gps``/``imu`` are fresh-or-None samples."""
        dt = 0.0 if self.last_time is None else max(0.0, min(now - self.last_time, 1.0))
        self.last_time = now
        yaw_rate = 0.0
        compass = None
        if imu is not None and float(imu["timestamp"]) > self.last_imu_stamp:
            values = np.asarray(imu["data"], dtype=float).reshape(-1)
            if values.size >= 7 and np.isfinite(values[[5, 6]]).all():
                yaw_rate = float(np.clip(values[5], -3.0, 3.0))
                compass = self._compass_heading(values)
                self.last_imu_stamp = float(imu["timestamp"])
        if self.heading is None:
            if compass is None:
                return False
            self.heading = compass
            self._last_compass = compass
        else:
            # Learn the gyro sign once from consistent compass motion.
            if compass is not None and self._last_compass is not None and abs(yaw_rate) > 0.08 and dt > 0:
                delta = angle_difference(compass, self._last_compass)
                self._sign_votes += math.copysign(1.0, delta * yaw_rate)
                if abs(self._sign_votes) > 15:
                    self.gyro_sign = math.copysign(1.0, self._sign_votes)
            old = self.heading
            self.heading = old + self.gyro_sign * yaw_rate * dt
            if compass is not None:
                error = angle_difference(compass, self.heading)
                if abs(error) < COMPASS_GATE:
                    self.heading += COMPASS_GAIN * error
                self._last_compass = compass
            mid = old + 0.5 * angle_difference(self.heading, old)
            if self.position is not None and dt > 0:
                # Centre velocity = rear-axle velocity + heading rate x lever arm.
                # ``speed`` is signed: negative while reversing.
                magnitude = abs(speed)
                heading_rate = angle_difference(self.heading, old) / dt
                lateral = REAR_AXLE_TO_CENTRE * heading_rate
                lateral = float(np.clip(lateral, -0.6 * magnitude, 0.6 * magnitude))
                longitudinal = math.copysign(math.sqrt(max(magnitude * magnitude - lateral * lateral, 0.0)), speed)
                tangent = np.array([math.cos(mid), math.sin(mid)])
                normal = np.array([-math.sin(mid), math.cos(mid)])
                step = magnitude * dt
                self.position = self.position + dt * (longitudinal * tangent + lateral * normal)
                self.distance_since_fix += step
                self.odometer += step
        self.heading = (self.heading + math.pi) % (2 * math.pi) - math.pi

        if gps is not None and float(gps["timestamp"]) > self.last_gps_stamp:
            values = np.asarray(gps["data"], dtype=float).reshape(-1)
            stamp = float(gps["timestamp"])
            self.last_gps_stamp = stamp
            if values.size >= 2 and np.isfinite(values[:2]).all() and abs(values[0]) < 89.9:
                fix = self.geo.position(values[0], values[1]) - planar_rotation(self.heading) @ self.gps_offset
                fix = fix + speed * max(0.0, now - stamp) * np.array([math.cos(self.heading), math.sin(self.heading)])
                if self.position is None:
                    self.position = fix
                    self.accepted_stamp = stamp
                    self.distance_since_fix = 0.0
                else:
                    offset = fix - self.position
                    self.innovation = float(np.linalg.norm(offset))
                    gate = GNSS_GATE_M + GNSS_GATE_PER_M * self.distance_since_fix
                    if self.innovation <= gate:
                        gain = min(1.0, max(dt, 0.05) / GNSS_TAU_S)
                        self.position = self.position + gain * offset
                        self.accepted_stamp = stamp
                        self.distance_since_fix = 0.0
                        self.gnss_trusted = True
                        self.gnss_rejects = 0
                        self._reject_log.clear()
                    else:
                        self.gnss_rejects += 1
                        self.gnss_trusted = False
                        log = self._reject_log
                        log.append((now, self.odometer, offset.copy()))
                        while log and now - log[0][0] > STEADY_WINDOW_S:
                            log.pop(0)
                        if (
                            len(log) > 20
                            and now - log[0][0] > STEADY_WINDOW_S - 0.3
                            and self.odometer - log[0][1] > 10.0
                        ):
                            offsets = np.array([entry[2] for entry in log])
                            spread = float(np.linalg.norm(offsets.max(axis=0) - offsets.min(axis=0)))
                            # GNSS drift faults saturate into constant offsets of metres;
                            # only small steady offsets are attributed to dead reckoning.
                            if spread < STEADY_RANGE_M and float(np.linalg.norm(offsets.mean(axis=0))) < 1.2:
                                # Constant disagreement while driving: our dead reckoning is off.
                                self.position = self.position + offsets.mean(axis=0)
                                self.distance_since_fix = 0.0
                                self.gnss_trusted = True
                                self.gnss_rejects = 0
                                log.clear()
                        # A long outage while parked (no motion) with a large,
                        # steady disagreement is most likely our own error.
                        if self.gnss_rejects > 400 and self.distance_since_fix > 150.0:
                            self.position = fix
                            self.distance_since_fix = 0.0
        return self.position is not None

    def gps_age(self, now):
        return now - self.last_gps_stamp
