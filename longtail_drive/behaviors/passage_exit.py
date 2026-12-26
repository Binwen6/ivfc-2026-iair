"""Turn out of a parked-row aisle in front of a car that waits at its mouth.

A fixed release station and a fixed gap to the waiting car can exclude each
other although the measured space is enough.  This decides on the space itself:
every pose of a short low-speed path is checked against the current scan.
"""

from __future__ import annotations

import math

import numpy as np

from longtail_drive.planning.parking_alignment import swept_clearance

GOOD_M, LEAST_M, KEEP_M = 0.20, 0.12, 0.07
STEP = 0.1


def _arc(pose, length, curvature, axle):
    """Poses of the body centre while the rear axle follows an arc."""
    x, y, yaw = pose
    n = max(1, int(round(abs(length) / STEP)))
    ds = length / n
    rx, ry = x + axle * math.cos(yaw), y + axle * math.sin(yaw)
    out = np.empty((n, 3))
    for i in range(n):
        middle = yaw + 0.5 * ds * curvature
        rx += ds * math.cos(middle)
        ry += ds * math.sin(middle)
        yaw += ds * curvature
        out[i] = rx - axle * math.cos(yaw), ry - axle * math.sin(yaw), yaw
    return out


def plan(points, yaw, room_right, room_left, axle, curvatures=(0.11, 0.18), side=1.0, straight=6.4):
    """points: obstacles in the frame of the car, x along the route, y to the right.

    Returns (clearance, reverse poses or None, forward poses) or None."""
    keep = (np.abs(points[:, 0]) < 16.0) & (np.abs(points[:, 1]) < 6.0)
    points = points[keep]
    best = None
    for back in (0.0, 0.6, 1.2, 1.8):
        start, reverse = np.array([0.0, 0.0, yaw]), None
        if back:
            reverse = np.vstack((start[None], _arc(start, -back, 0.0, axle)))
            if swept_clearance(reverse, points, limit=0.3) < LEAST_M:
                break
            start = reverse[-1]
        lead = start[None]
        for go in np.arange(0.0, straight + back + 0.01, 0.4):
            if go:
                more = _arc(lead[-1], 0.4, 0.0, axle)
                if swept_clearance(more, points, limit=0.3) < LEAST_M:
                    break
                lead = np.vstack((lead, more))
            for curvature in curvatures:
                for lean in (12.0, 20.0):
                    turn = side * math.radians(lean) - yaw
                    if turn * side <= 0.05:
                        continue
                    out = _arc(lead[-1], abs(turn) / curvature, side * curvature, axle)
                    first = swept_clearance(out, points, limit=0.3)
                    if first < LEAST_M:
                        continue
                    for between in (0.0, 1.5):
                        part = out if not between else np.vstack((out, _arc(out[-1], between, 0.0, axle)))
                        rest = _arc(part[-1], math.radians(lean) / curvature, -side * curvature, axle)
                        ahead = _arc(rest[-1], 1.0, 0.0, axle)
                        forward = np.vstack((lead, part, rest, ahead))
                        shift = side * forward[-1, 1]
                        if shift < 0.35 or np.max(forward[:, 1]) > room_right or np.min(forward[:, 1]) < -room_left:
                            continue
                        space = swept_clearance(forward, points, limit=0.3)
                        if space < LEAST_M:
                            continue
                        score = min(space, GOOD_M) - 0.02 * back - 0.002 * len(forward) * STEP
                        if best is None or score > best[0]:
                            best = (score, space, reverse, forward)
        if best is not None and best[1] >= GOOD_M:
            break
    return None if best is None else best[1:]


class MouthExit:
    """Drive the planned path, holding whenever the space changes."""

    def __init__(self, result, follower, traffic_clear, now):
        self.clearance, reverse, forward = result
        self.segments = ([(reverse, -1)] if reverse is not None else []) + [(forward, 1)]
        self.follower = follower(self.segments)
        self.traffic_clear = traffic_clear
        self.started = now
        self.held = None
        self.done = self.failed = False

    def step(self, agent, now, speed, position, heading, dt, control):
        index = min(self.follower.index, len(self.segments) - 1)
        poses, direction = self.segments[index]
        near = int(np.argmin(np.linalg.norm(poses[:, :2] - position, axis=1)))
        ahead = np.vstack(([position[0], position[1], heading], poses[near : near + 25]))
        fresh = 0.0 <= now - agent.obstacle_time <= 0.15
        if (
            not fresh
            or swept_clearance(ahead, agent.obstacles, limit=0.3) < KEEP_M
            or not self.traffic_clear(ahead, agent.tracks)
        ):
            self.held = self.held if self.held is not None else now
            if now - self.held > 3.0 or now - self.started > 45.0:
                self.done = self.failed = True
            agent.why = "mouth-exit-hold"
            return control(agent.steer, 0.0, 1.0, agent.last_reverse)
        self.held = None
        cmd = self.follower.step(agent, now, speed, position, heading, dt)
        agent.why = "mouth-exit"
        if now - self.started > 45.0:
            self.failed = self.done = True
        self.done = self.done or self.follower.done
        return cmd


def to_world(poses, position, route_heading):
    c, s = math.cos(route_heading), math.sin(route_heading)
    return np.column_stack(
        (
            position[0] + poses[:, 0] * c - poses[:, 1] * s,
            position[1] + poses[:, 0] * s + poses[:, 1] * c,
            poses[:, 2] + route_heading,
        )
    )
