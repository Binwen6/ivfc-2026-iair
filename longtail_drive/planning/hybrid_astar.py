"""Bounded low-speed Hybrid A* in a measured passing bay.

The search uses an orientation-indexed occupancy raster in each local body
frame. Only an exact, dense swept-body recheck can release a trajectory.
All states refer to the body centre. Curvatures refer to the rear axle.
"""

import heapq
import math

import cv2
import numpy as np

from longtail_drive.perception.lidar import EGO_HALF_LENGTH, EGO_HALF_WIDTH
from longtail_drive.planning.parking_alignment import swept_clearance


def _rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def _advance(yaw, distance, turn, axle):
    mid = turn / 2.0
    length = distance * (math.sin(mid) / mid if mid else 1.0)
    return (
        length * math.cos(yaw + mid) - axle * (math.cos(yaw + turn) - math.cos(yaw)),
        length * math.sin(yaw + mid) - axle * (math.sin(yaw + turn) - math.sin(yaw)),
    )


def search(points, start, goal, angle, axle, *, margin=0.11, budget=18000, leaving=False):
    """Return signed segments or None. Search only a short local parking maneuver."""
    rotation = _rotation(angle)
    goal = np.asarray(goal, float)
    start = np.asarray(start, float)
    points = np.asarray(points, float).reshape(-1, 2)
    cloud = (points - goal) @ rotation
    x0, y0 = map(float, (start[:2] - goal) @ rotation)
    h0 = float((start[2] - angle + math.pi) % (2 * math.pi) - math.pi)
    if (
        not len(cloud)
        or not np.isfinite(cloud).all()
        or not np.isfinite([x0, y0, h0]).all()
        or abs(h0) > 0.35
        or abs(x0) > 10.0
        or not 1.6 < abs(y0) < 5.0
    ):
        return None
    # 4 cm pixels, separate projections for mid-arc and endpoint. These
    # projections prune candidates. The verification below uses raw points.
    scale, radius = 25, 425
    hx, hy = (int(math.ceil((v + margin) * scale)) for v in (EGO_HALF_LENGTH, EGO_HALF_WIDTH))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * hx + 1, 2 * hy + 1))
    cache, primitive = {}, {}

    def mask(i):
        if i not in cache:
            yaw = h0 + i * 0.02
            v = np.rint((cloud @ _rotation(yaw)) * scale).astype(np.int32)
            v = v[(np.abs(v) < radius).all(axis=1)] + radius
            image = np.zeros((2 * radius, 2 * radius), np.uint8)
            image[v[:, 1], v[:, 0]] = 1
            cache[i] = (math.cos(yaw) * scale, math.sin(yaw) * scale, cv2.dilate(image, kernel))
        return cache[i]

    def free(x, y, i):
        c, s, field = mask(i)
        return not field[radius + round(y * c - x * s), radius + round(x * c + y * s)]

    def options(i):
        if i not in primitive:
            moves = []
            for sign in (-1, 1):
                for steer in (0, -1, 1, -2, 2, -3, 3):
                    delta = sign * steer
                    if abs(i + 2 * delta) > 48:
                        continue
                    hx1, hy1 = _advance(h0 + i * 0.02, 0.25 * sign, 0.02 * delta, axle)
                    dx, dy = _advance(h0 + i * 0.02, 0.5 * sign, 0.04 * delta, axle)
                    moves.append((sign, steer, i + delta, i + 2 * delta, hx1, hy1, dx, dy))
            primitive[i] = moves
        return primitive[i]

    def trace(node):
        chain = []
        while node[-1] is not None:
            chain.append(node)
            node = node[-1]
        position = start.copy()
        segments = []
        for x, y, i, direction, steer, prev in reversed(chain):
            if not segments or segments[-1][1] != direction:
                segments.append(([position.copy()], direction))
            for k in range(1, 11):
                yaw = h0 + prev[2] * 0.02
                turn = direction * steer * 0.004 * k
                dx, dy = _advance(yaw, direction * 0.05 * k, turn, axle)
                position[:2] = goal + rotation @ np.array([prev[0] + dx, prev[1] + dy])
                position[2] = angle + yaw + turn
                segments[-1][0].append(position.copy())
        return [(np.array(poses), direction) for poses, direction in segments]

    def key(x, y, i, direction):
        return (round(x * 5), round(y * 8), i, direction)

    def estimate(x, y, i):
        return 1.22 * math.hypot(x, 2.2 * y) + 2.1 * abs(h0 + i * 0.02)

    first = (x0, y0, 0, 1 if leaving else -1, 0, None)
    queue = [(estimate(*first[:3]), 0.0, 0, first)]
    seen = set()
    costs = {}
    serial = 0
    while queue and len(seen) < budget:
        _, cost, _, state = heapq.heappop(queue)
        x, y, i, last, last_k, prev = state
        k = key(x, y, i, last)
        if k in seen:
            continue
        seen.add(k)
        if (
            abs(x) < 1.1
            and abs(y) < (0.12 if leaving else 0.24)
            and abs(h0 + i * 0.02) < (0.065 if leaving else 0.105)
            and (not leaving or last == 1)
        ):
            plan = trace(state)
            if plan and len(plan) <= 5 and all(swept_clearance(p, points) >= margin - 0.025 for p, _ in plan):
                return plan
            continue
        for sign, steer, mid, j, hx1, hy1, dx, dy in options(i):
            nx, ny = x + dx, y + dy
            if abs(nx) > max(7.5, abs(x0) + 1.0) or abs(ny) > abs(y0) + 1.3 or y0 * ny < -abs(y0) * 0.55:
                continue
            dist = cost + 0.5 + 0.04 * abs(steer) + 0.08 * abs(steer - last_k)
            if sign != last and prev is not None:
                dist += 2.0
            kid = key(nx, ny, j, sign)
            if kid in seen or dist >= costs.get(kid, math.inf):
                continue
            if not free(nx, ny, j) or not free(x + hx1, y + hy1, mid):
                continue
            costs[kid] = dist
            serial += 1
            heapq.heappush(queue, (dist + estimate(nx, ny, j), dist, serial, (nx, ny, j, sign, steer, state)))
    return None


def retrace(approach, start, points, traffic_ok):
    """Use the reciprocal path only after the current scene has cleared."""
    if not approach or not len(points):
        return None
    last = approach[-1][0][-1]
    if (
        np.linalg.norm(start[:2] - last[:2]) > 0.33
        or abs((start[2] - last[2] + math.pi) % (2.0 * math.pi) - math.pi) > 0.14
    ):
        return None
    # A heading error is especially important near the first reversal.
    path = [(p[::-1].copy(), -d) for p, d in approach[::-1]]
    for poses, _ in path:
        if swept_clearance(poses, points) < 0.075 or not traffic_ok(poses):
            return None
    return path


def live_check(follower, position, heading, speed, axle, obstacles, traffic_ok):
    """Short, current swept corridor. Never clear an old trajectory from its history alone."""
    if follower.index >= len(follower.segments):
        return None
    poses, direction = follower.segments[follower.index]
    rear = position + axle * np.array([math.cos(heading), math.sin(heading)])
    axle_xy = poses[:, :2] + axle * np.column_stack((np.cos(poses[:, 2]), np.sin(poses[:, 2])))
    k = int(np.argmin(np.linalg.norm(axle_xy - rear, axis=1)))
    if np.linalg.norm(axle_xy[k] - rear) > 0.48:
        return "tracking-distance"
    if abs((heading - poses[k, 2] + math.pi) % (2 * math.pi) - math.pi) > 0.25:
        return "tracking-angle"
    distances = np.cumsum(np.linalg.norm(np.diff(axle_xy[k:], axis=0), axis=1))
    sweep = poses[k : k + 2 + int(np.searchsorted(distances, 0.55 + 0.4 * speed + speed * speed * 0.25))]
    if not traffic_ok(sweep[::3]):
        return "moving-traffic"
    if not len(obstacles):
        return "no-observation"
    if swept_clearance(sweep, obstacles, 0.2) < 0.045:
        return "occupied-path"
    # Also project a short continuation at the executed pose to catch a
    # tracking offset even if all nominal path samples are still clear.
    i = min(k + 4, len(poses) - 1)
    travel = float(np.sum(np.linalg.norm(np.diff(axle_xy[k : i + 1], axis=0), axis=1)))
    curvature = (poses[i, 2] - poses[k, 2]) * direction / travel if travel > 1.0e-5 else 0.0
    actual = []
    for t in np.arange(0.0, 0.18 + 0.2 * speed + 0.25 * speed * speed, 0.06):
        turn = t * direction * curvature
        dx, dy = _advance(heading, t * direction, turn, axle)
        actual.append((position[0] + dx, position[1] + dy, heading + turn))
    if swept_clearance(np.array(actual), obstacles, 0.2) < 0.035:
        return "body-sweep"
    return None
