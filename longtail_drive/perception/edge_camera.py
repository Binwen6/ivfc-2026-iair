"""Track camera-supported low obstacle edges for conservative speed planning."""

import math
from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from longtail_drive.geometry import planar_rotation, rotation_from_spec

PROBE = np.array((-0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09, 0.14, 0.24, 0.34, 0.44))


def road_plane(body, free_side):
    """Use spatially spread low returns on the physical road apron."""
    x, y = body[:, :2].T
    open_y = y * free_side
    region = (x >= 3.0) & (x <= 13.0) & (open_y >= -0.3) & (open_y <= 4.5) & np.isfinite(body).all(axis=1)
    samples = body[region]
    cell = np.floor(samples[:, :2]).astype(int)
    floor = []
    for key in np.unique(cell, axis=0):
        local = samples[(cell == key).all(axis=1)]
        if len(local) >= 4:
            z0 = np.percentile(local[:, 2], 15)
            keep = np.abs(local[:, 2] - z0) < 0.06
            if keep.sum() >= 3:
                floor.append(np.median(local[keep], axis=0))
    if len(floor) < 16:
        return None
    floor = np.asarray(floor)
    design = np.column_stack((floor[:, :2], np.ones(len(floor))))
    keep = np.ones(len(floor), dtype=bool)
    for _ in range(3):
        coef = np.linalg.lstsq(design[keep], floor[keep, 2], rcond=None)[0]
        error = floor[:, 2] - design @ coef
        keep = np.abs(error) < 0.06
        if keep.sum() < 16:
            return None
    if np.ptp(floor[keep, 0]) < 4.0 or np.ptp(floor[keep, 1]) < 2.0 or np.std(error[keep]) > 0.025:
        return None
    return coef


def sample_light(image, pixel):
    result = np.full(len(pixel), np.nan)
    h, w = image.shape[:2]
    x, y = pixel.T
    valid = (x >= 2) & (x < w - 3) & (y >= 2) & (y < h - 3)
    at = pixel[valid]
    nearest = np.floor(at).astype(int)
    fraction = at - nearest
    sums = np.zeros(len(at))
    for dy in (0, 1):
        for dx in (0, 1):
            ix, iy = nearest.T
            rgb = image[iy + dy, ix + dx, :3]
            weight = (fraction[:, 0] if dx else 1.0 - fraction[:, 0]) * (fraction[:, 1] if dy else 1.0 - fraction[:, 1])
            sums += (rgb @ [0.114, 0.587, 0.299]) * weight
    result[valid] = sums
    return result


def camera_edges(image, spec, plane, position, heading, path, s, guide, high):
    """Propose edge points only beside a physically observed guide row."""
    if not len(high) or image.ndim != 3 or image.shape[2] < 3:
        return np.empty((0, 2))
    relative_stations = np.arange(4.1, 12.01, 0.11)
    station = s + relative_stations
    side = guide["free"]
    ps, pd = path.project(high, s + 0.5, s + 15.0)
    row = (np.abs(pd - guide["face"]) < 0.43) & (ps >= s + 3.0) & (ps <= s + 13.0)
    if row.sum() < 18:
        return np.empty((0, 2))
    ps, pd = ps[row], pd[row] * side
    anchors = []
    supported = []
    for k, ss in enumerate(station):
        local = pd[np.abs(ps - ss) < 0.42]
        if len(local) >= 5:
            anchors.append(float(np.percentile(local, 90)))
            supported.append(k)
    if len(supported) < 4:
        return np.empty((0, 2))
    ss = station[supported]
    lateral = np.asarray(anchors)[:, None] + np.arange(0.050, 0.265, 0.025)
    probe = lateral[..., None] + PROBE
    world = path.offset_point(np.broadcast_to(ss[:, None, None], probe.shape).ravel(), side * probe.ravel())
    ego = (world - position) @ planar_rotation(heading)
    model_z = np.column_stack((ego, np.ones(len(ego)))) @ plane
    body = np.column_stack((ego, model_z))
    camera = (body - np.array([spec[key] for key in ("x", "y", "z")])) @ rotation_from_spec(spec)
    x, y, z = camera.T
    out = np.full((len(probe.ravel()), 2), np.nan)
    valid = x >= 2.0
    optical = np.column_stack((y[valid], -z[valid], x[valid])) @ np.asarray(spec["intrinsic"]).T
    out[valid] = optical[:, :2] / optical[:, 2, None]
    response = sample_light(image, out).reshape(probe.shape)
    inside = np.mean(response[..., :4], axis=2)
    outside = np.mean(response[..., 5:8], axis=2)
    asphalt = np.mean(response[..., -3:], axis=2)
    edge = (inside - outside >= 10.0) & (inside - asphalt >= 6.0) & (np.abs(outside - asphalt) < 16.0)
    edge_idx, candidates = np.where(edge)
    if not len(edge_idx):
        return np.empty((0, 2))
    result = []
    # Neighbouring stations must support the same contour. Isolated painted
    # pixels or camera-ground intersections have no role in control.
    for number in np.unique(edge_idx):
        checks = np.where(edge_idx == number)[0]
        for j in checks[::-1]:
            d = lateral[number, candidates[j]]
            near = (np.abs(ss[edge_idx] - ss[number]) <= 0.29) & (np.abs(lateral[edge_idx, candidates] - d) < 0.075)
            nearby_stations = ss[np.unique(edge_idx[near])]
            if len(nearby_stations) >= 3 and np.ptp(nearby_stations) >= 0.20:
                result.append((ss[number], d * side))
                break
    if not result:
        return np.empty((0, 2))
    result = np.asarray(result)
    return path.offset_point(result[:, 0], result[:, 1])


def above_ground_edges(points, body, plane, position, heading, path, s, bounds):
    """Discard an optical-only line only if current LiDAR sees pavement across it."""
    if not len(points):
        return points, 0
    station, offset = path.project(points, s, s + 15.0)
    lo, hi = bounds(station)
    inside = (offset > lo + 0.42) & (offset < hi - 0.42)
    if not np.any(inside):
        return points, 0
    body = body[np.isfinite(body).all(axis=1)]
    if len(body) < 6:
        return points, 0
    local = (points - position) @ planar_rotation(heading)
    residual = body[:, 2] - (body[:, :2] @ plane[:2] + plane[2])
    tree = cKDTree(body[:, :2])
    road_heading = path.heading(station) - heading
    kept = np.ones(len(points), dtype=bool)
    for i in np.flatnonzero(inside):
        neighbours = tree.query_ball_point(local[i], 0.37)
        if len(neighbours) < 6:
            continue
        z = residual[neighbours]
        if np.any(np.abs(z) > 0.05):
            continue
        error = body[neighbours, :2] - local[i]
        cosine, sine = math.cos(road_heading[i]), math.sin(road_heading[i])
        along = error[:, 0] * cosine + error[:, 1] * sine
        across = -error[:, 0] * sine + error[:, 1] * cosine
        # Samples on both sides and over the mark distinguish painted asphalt
        # from an unobserved edge, kerb, or top of a raised object.
        flat = np.abs(z) <= 0.032
        left = flat & (across < -0.06)
        right = flat & (across > 0.06)
        centre = flat & (np.abs(across) <= 0.08) & (np.abs(along) <= 0.22)
        if (
            np.count_nonzero(left) >= 2
            and np.count_nonzero(right) >= 2
            and np.any(centre)
            and np.ptp(along[flat]) >= 0.20
        ):
            kept[i] = False
    return points[kept], int(np.count_nonzero(~kept))


class EdgeHistory:
    def __init__(self):
        self.views = deque(maxlen=16)
        self.confirmed = deque(maxlen=16)
        self.next_view = -math.inf
        self.flat_marks_removed = 0

    def collect(self, request, now, position, heading, path, s, guide, lidar, camera_spec, high, planar_bounds=None):
        self.flat_marks_removed = 0
        if now + 1e-7 < self.next_view:
            return self.occupied(now)
        self.next_view = now + 0.20
        samples = request.get("sensors") or {}
        frame = request.get("frame_id")
        front, scan = samples.get("front"), samples.get("lidar")
        if any(
            not packet
            or not packet.get("valid", False)
            or packet.get("frame_id") != frame
            or packet.get("timestamp") is None
            or abs(float(packet["timestamp"]) - now) > 0.025
            for packet in (front, scan)
        ):
            return self.occupied(now)
        img = np.asarray(front["data"])
        raw = np.asarray(scan["data"], dtype=np.float32)
        if (
            img.shape != (camera_spec["height"], camera_spec["width"], 4)
            or img.dtype != np.uint8
            or raw.ndim != 2
            or raw.shape[1] < 3
            or not len(raw)
        ):
            return self.occupied(now)
        body = raw[:, :3] @ lidar.rotation.T + lidar.offset
        plane = road_plane(body, guide["free"])
        if plane is None:
            return self.occupied(now)
        points = camera_edges(img, camera_spec, plane, position, heading, path, s, guide, high)
        if planar_bounds is not None:
            points, self.flat_marks_removed = above_ground_edges(
                points, body, plane, position, heading, path, s, planar_bounds
            )
        return self.observe(now, position, points)

    def observe(self, now, position, points):
        if len(points):
            agreement = np.zeros(len(points), dtype=bool)
            for t, xy, old in self.views:
                if 0.30 <= now - t < 2.15 and np.linalg.norm(position - xy) > 0.45:
                    agreement |= np.isfinite(cKDTree(old).query(points, distance_upper_bound=0.14)[0])
            if agreement.any():
                self.confirmed.append((now, points[agreement]))
            self.views.append((now, position.copy(), points))
        return self.occupied(now)

    def occupied(self, now):
        visible = [p for t, p in self.confirmed if 0.0 <= now - t <= 2.4]
        return np.concatenate(visible) if visible else np.empty((0, 2))
