"""One short retrace of a recently traversed channel before a verified forward exit."""

import math

import numpy as np

from longtail_drive.geometry import planar_rotation
from longtail_drive.perception.lidar import EGO_HALF_LENGTH, EGO_HALF_WIDTH
from longtail_drive.planning.parking_alignment import _leg, swept_clearance

MAX_REVERSE_M = 1.25
MIN_CLEARANCE_M = 0.12


def surfaces(agent, now):
    frame = getattr(agent, "channel_surfaces", None)
    if frame is None or not 0.0 <= now - frame[0] <= 0.10:
        return None
    return np.vstack((agent.obstacles, frame[1])), frame[2]


def rear_visible(ground, position, heading):
    """Require fresh ground beyond the whole proposed retrace in several rear sectors."""
    local = (ground - position) @ planar_rotation(heading)
    rear = local[(local[:, 0] < -EGO_HALF_LENGTH - MAX_REVERSE_M - 0.15) & (local[:, 0] > -7.5)]
    if len(rear) < 6:
        return False
    counts, _ = np.histogram(rear[:, 1], [-1.35, -0.45, 0.45, 1.35])
    return bool(np.all(counts >= 2))


def within_road(agent, poses, start, end):
    yaw = poses[:, 2]
    forward = np.column_stack((np.cos(yaw), np.sin(yaw)))
    across = np.column_stack((-np.sin(yaw), np.cos(yaw)))
    corners = np.vstack(
        [poses[:, :2] + x * EGO_HALF_LENGTH * forward + y * EGO_HALF_WIDTH * across for x in (-1, 1) for y in (-1, 1)]
    )
    low, high = agent._corridor_window(start - EGO_HALF_LENGTH, end + EGO_HALF_LENGTH)
    _, offsets = agent.path.project(corners, start - 4.0, end + 4.0)
    return bool(np.all((offsets >= low) & (offsets <= high)))


def forward_path(agent, pose, points, ground, axle, traffic_clear):
    """Evaluate short, early lateral transitions in the already observed driving corridor."""
    position, heading = pose[:2], pose[2]
    s, d = (float(a[0]) for a in agent.path.project(position))
    path = agent.path
    end = s + 7.0
    if end + EGO_HALF_LENGTH > path.length:
        return None
    gs, gd = path.project(ground, s - 3.0, end + 1.0)
    if not len(gs):
        return None
    low, high = agent._corridor_window(s, end)
    if low + EGO_HALF_WIDTH >= high - EGO_HALF_WIDTH:
        return None
    side = math.copysign(1.0, d)
    targets = np.clip(d + side * np.array([0.15, 0.32, 0.48, 0.60]), low + EGO_HALF_WIDTH, high - EGO_HALF_WIDTH)
    rotation = planar_rotation(heading)
    start = (axle, 0.0, 0.0)

    def target(station, offset):
        xy = (path.offset_point(station, offset) - position) @ rotation
        angle = (float(path.heading(station)) - heading + math.pi) % (2.0 * math.pi) - math.pi
        return xy[0] + axle * math.cos(angle), xy[1] + axle * math.sin(angle), angle

    for offset in dict.fromkeys(targets):
        open_strip = (abs(gd - offset) <= 0.8) & (gs >= s + 3.7) & (gs <= end)
        if (np.histogram(gs[open_strip], [s + 3.7, s + 5.2, end])[0] < 2).any():
            continue
        finish = target(end, offset)
        for distance in (4.0, 5.1, 7.0):
            if distance == 7.0:
                legs = (_leg(start, finish, 0.85 * agent.steer_model.gain, axle),)
            else:
                middle = target(s + distance, offset)
                legs = (
                    _leg(start, middle, 0.85 * agent.steer_model.gain, axle),
                    _leg(middle, finish, 0.85 * agent.steer_model.gain, axle),
                )
            if any(leg is None or leg[1] != 1 for leg in legs):
                continue
            local = np.vstack([leg[0] if i == 0 else leg[0][1:] for i, leg in enumerate(legs)])
            poses = np.column_stack((local[:, :2] @ rotation.T + position, local[:, 2] + heading))
            if (
                within_road(agent, poses, s, end)
                and swept_clearance(poses, points) >= MIN_CLEARANCE_M
                and traffic_clear(poses, agent.tracks)
            ):
                return poses
    return None


def recovery_plan(agent, now, pose, history, axle, traffic_clear):
    if getattr(agent, "map", None) is None:
        return None, "map-unavailable"
    data = surfaces(agent, now)
    if data is None or not rear_visible(data[1], pose[:2], pose[2]):
        return None, "rear-unobserved"
    points, ground = data
    recent = np.asarray([sample for timestamp, sample in reversed(history) if now - timestamp <= 4.0])
    if len(recent) < 4 or np.linalg.norm(recent[0, :2] - pose[:2]) > 0.17:
        return None, "no-traversed-rear-path"
    trail = np.vstack([pose, recent])
    motion = np.diff(trail[:, :2], axis=0)
    lengths = np.linalg.norm(motion, axis=1)
    direction = np.column_stack((np.cos(trail[:-1, 2]), np.sin(trail[:-1, 2])))
    connected = (lengths <= 0.24) & (np.einsum("ij,ij->i", motion, direction) <= 0.035)
    if not connected.all():
        trail = trail[: 1 + int(np.flatnonzero(~connected)[0])]
        lengths = lengths[: len(trail) - 1]
    distances = np.r_[0.0, lengths.cumsum()]
    s = float(agent.path.project(pose[:2])[0][0])
    for back in (0.65, 0.90, 1.15):
        count = int(np.searchsorted(distances, back))
        if count >= len(trail) or distances[count] > MAX_REVERSE_M:
            continue
        reverse = trail[: count + 1]
        end_s = float(agent.path.project(reverse[-1, :2])[0][0])
        if (
            end_s >= s
            or not within_road(agent, reverse, end_s, s)
            or swept_clearance(reverse, points) < MIN_CLEARANCE_M
            or not traffic_clear(reverse, agent.tracks)
        ):
            continue
        if forward_path(agent, reverse[-1], points, ground, axle, traffic_clear) is not None:
            return reverse, "ready"
    return None, "no-safe-reverse-forward-path"
