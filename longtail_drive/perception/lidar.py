"""LiDAR obstacle extraction, clustering and short-horizon tracking."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from longtail_drive.geometry import planar_rotation, rotation_from_spec

EGO_HALF_LENGTH = 2.45
EGO_HALF_WIDTH = 1.07
GRID = 0.4  # clustering cell size (m)
RANGE = 45.0  # perception radius used for planning (m)


def distant_closure_row(xyz, position, heading, path, station, corridor):
    """Find a straight, low, full-width row in one calibrated forward scan.

    Sparse beams beyond the ordinary obstacle grid can miss the ground beside
    a barrier. Demand a continuous transverse return, no high wall in the
    lane, and near-constant station. The caller verifies it in later scans.
    """
    if station + 37.0 >= path.length or not len(xyz):
        return None
    x, y, z = xyz.T
    forward = (x > 30.0) & (x < 69.0) & (np.abs(y) < 22.0)
    low = forward & (z > 0.12) & (z < 1.20)
    if np.count_nonzero(low) < 18:
        return None
    world = to_world(xyz[low, :2], position, heading)
    ps, pd = path.project(world, station + 27.0, station + 70.0)
    keep = (ps > station + 34.0) & (ps < min(station + 68.0, path.length - 3.0)) & (np.abs(pd) < 17.0)
    if np.count_nonzero(keep) < 18:
        return None
    ps, pd, pz = ps[keep], pd[keep], z[low][keep]
    # Overlapping bins avoid losing a thin row at a bucket boundary.
    centres = np.unique(np.round(ps * 2.0) * 0.5)
    for centre in centres:
        sel = np.abs(ps - centre) < 0.72
        if np.count_nonzero(sel) < 18:
            continue
        c = float(np.median(ps[sel]))
        lo, hi = corridor(c - 1.0, c + 1.0)
        if hi - lo < 2.5:
            continue
        row = np.sort(pd[sel])
        runs = np.split(row, np.flatnonzero(np.diff(row) >= 1.90) + 1)
        if not any(
            len(run) >= 18
            and run[-1] - run[0] >= 13.0
            and run[0] <= min(-4.0, lo + 0.2)
            and run[-1] >= max(4.0, hi - 0.2)
            for run in runs
        ):
            continue
        centreline = sel & (np.abs(pd) <= 4.0)
        if np.count_nonzero(centreline) < 6 or np.ptp(pz[centreline]) > 0.45 or np.ptp(ps[centreline]) > 1.15:
            continue
        tangent = float(path.heading(np.array([c]))[0])
        if abs(math.remainder(tangent - heading, 2.0 * math.pi)) > 0.26:
            continue
        # Reject vertical facades and queued vehicles across the driving lane.
        tall = forward & (z > 1.35) & (z < 3.4)
        if np.any(tall):
            dx, dy = (to_world(xyz[tall, :2], position, heading) - path.sample(np.array([c]))[0]).T
            ct, st = math.cos(tangent), math.sin(tangent)
            if np.count_nonzero((np.abs(dx * ct + dy * st) < 1.25) & (np.abs(-dx * st + dy * ct) < 4.0)) >= 4:
                continue
        return c
    return None


class LidarProcessor:
    def __init__(self, spec):
        self.rotation = rotation_from_spec(spec)
        self.offset = np.array([spec["x"], spec["y"], spec["z"]], dtype=float)

    def vehicle_points(self, data):
        data = np.asarray(data, dtype=np.float32)
        if data.ndim != 2 or data.shape[1] < 3 or not len(data):
            return np.empty((0, 3), dtype=np.float32)
        return data[:, :3] @ self.rotation.T.astype(np.float32) + self.offset.astype(np.float32)

    def obstacle_points(self, data, *, guide_surfaces=False, surface_rear_range=4.0, radius=RANGE):
        """Return obstacle XY/heights and, on request, low and ground ROI XY."""
        pts = self.vehicle_points(data)
        if not len(pts):
            return self._empty_obstacles(guide_surfaces)
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        keep = (np.abs(x) < radius) & (np.abs(y) < radius) & (z < 4.0)
        keep &= ~((np.abs(x) < EGO_HALF_LENGTH + 0.15) & (np.abs(y) < EGO_HALF_WIDTH + 0.15))
        x, y, z = x[keep], y[keep], z[keep]
        if not len(x):
            return self._empty_obstacles(guide_surfaces)
        # Local ground: minimum height in 1 m cells, spread over neighbours.
        n = int(2 * radius)
        ix = np.clip((x + radius).astype(np.int32), 0, n - 1)
        iy = np.clip((y + radius).astype(np.int32), 0, n - 1)
        ground = np.full((n, n), np.inf, dtype=np.float32)
        np.minimum.at(ground, (ix, iy), z)
        wide = ndimage.minimum_filter(ground, size=5, mode="nearest")
        ground = ndimage.minimum_filter(ground, size=3, mode="nearest")
        # Cells with no return nearby: assume flat ground at the ego level.
        local = ground[ix, iy]
        local = np.where(np.isfinite(local), np.minimum(local, z), 0.0)
        local = np.minimum(local, 0.6 + 0.08 * np.hypot(x, y))  # slopes but not roofs
        height = z - local
        obstacle = (height > 0.30) & (height < 2.8)
        # Object height (for the low-object / guidance class) against a wider
        # ground estimate: under a car the 3 m window only sees its sills.
        floor = wide[ix, iy]
        floor = np.where(np.isfinite(floor), np.minimum(floor, local), local)
        tall = z - np.maximum(floor, local - 0.6)
        result = np.column_stack((x[obstacle], y[obstacle])).astype(float), tall[obstacle].astype(float)
        if guide_surfaces:
            roi = (x > -surface_rear_range) & (x < 13.0) & (np.abs(y) < 6.0)
            low = roi & (height >= 0.12) & (height <= 0.30)
            ground_roi = roi & (height <= 0.08) & (height >= -0.04)
            return (
                *result,
                np.column_stack((x[low], y[low])).astype(float),
                np.column_stack((x[ground_roi], y[ground_roi])).astype(float),
            )
        return result

    @staticmethod
    def _empty_obstacles(guide_surfaces):
        result = np.zeros((0, 2)), np.zeros(0)
        return (*result, np.zeros((0, 2)), np.zeros((0, 2))) if guide_surfaces else result


def cluster_points(points_world, cell=GRID, min_points=3, heights=None, *, indices=False):
    """Connected-component clusters on a sparse grid. Returns list of dicts.

    With ``heights`` each cluster also carries ``hmax`` (tallest return above
    local ground), which separates cones / barriers from vehicles."""
    if len(points_world) == 0:
        return []
    keys = np.floor(points_world / cell).astype(np.int64)
    origin = keys.min(axis=0)
    keys -= origin
    shape = keys.max(axis=0) + 1
    if shape[0] * shape[1] > 6_000_000:
        return []
    grid = np.zeros(tuple(shape), dtype=bool)
    grid[keys[:, 0], keys[:, 1]] = True
    labels, count = ndimage.label(grid, structure=np.ones((3, 3), dtype=bool))
    point_labels = labels[keys[:, 0], keys[:, 1]]
    clusters = []
    order = np.argsort(point_labels, kind="stable")
    sorted_labels = point_labels[order]
    bounds = np.searchsorted(sorted_labels, np.arange(1, count + 2))
    for label in range(count):
        members = order[bounds[label] : bounds[label + 1]]
        if len(members) < min_points:
            continue
        pts = points_world[members]
        item = dict(points=pts, center=pts.mean(axis=0), lo=pts.min(axis=0), hi=pts.max(axis=0))
        if heights is not None:
            item["hmax"] = float(heights[members].max())
        if indices:
            item["indices"] = members
        clusters.append(item)
    return clusters


class Tracker:
    """Nearest-neighbour cluster tracking in the world frame.

    Velocity comes from a least-squares fit over ~1 s of centroid history so
    that centroid jitter of static objects (cluster split/merge, sparse
    32-beam sampling) does not look like motion.  ``moving`` is only set
    after consistent displacement."""

    WINDOW = 1.0

    def __init__(self):
        self.tracks = []
        self.next_id = 0

    @staticmethod
    def _fit(history):
        times = np.array([h[0] for h in history])
        centres = np.array([h[1] for h in history])
        if times[-1] - times[0] < 0.3:
            return np.zeros(2), 0.0
        tc = times - times.mean()
        denom = float((tc * tc).sum())
        velocity = (tc[:, None] * (centres - centres.mean(axis=0))).sum(axis=0) / max(denom, 1e-6)
        displacement = float(np.linalg.norm(centres[-1] - centres[0]))
        return velocity, displacement

    def update(self, clusters, now):
        assigned = set()
        for track in self.tracks:
            dt = max(1e-3, now - track["time"])
            predicted = track["center"] + track["velocity"] * dt
            best, best_d = None, 2.0 + 1.0 * dt
            for i, cluster in enumerate(clusters):
                if i in assigned:
                    continue
                d = float(np.linalg.norm(cluster["center"] - predicted))
                if d < best_d:
                    best, best_d = i, d
            if best is None:
                continue
            assigned.add(best)
            cluster = clusters[best]
            history = track["history"]
            history.append((now, cluster["center"]))
            while len(history) > 2 and now - history[0][0] > self.WINDOW:
                history.pop(0)
            velocity, displacement = self._fit(history)
            speed = float(np.linalg.norm(velocity))
            if speed > 25.0:
                velocity *= 25.0 / speed
                speed = 25.0
            extent = cluster["hi"] - cluster["lo"]
            large = float(np.hypot(*extent)) > 9.0
            candidate = (not large) and speed > 1.0 and displacement > 0.8
            track["moving_for"] = track.get("moving_for", 0.0) + dt if candidate else 0.0
            if not candidate:
                # Damp the published velocity of objects that are not confirmed movers.
                velocity = velocity * (0.0 if speed < 0.6 or large else 0.5)
            track.update(
                center=cluster["center"],
                velocity=velocity,
                time=now,
                hits=track["hits"] + 1,
                points=cluster["points"],
                lo=cluster["lo"],
                hi=cluster["hi"],
                hmax=cluster.get("hmax"),
                moving=track["moving_for"] >= 0.4,
            )
            track["still"] = track["still"] + dt if speed < 0.4 else 0.0
        for i, cluster in enumerate(clusters):
            if i not in assigned:
                self.tracks.append(
                    dict(
                        id=self.next_id,
                        center=cluster["center"],
                        velocity=np.zeros(2),
                        time=now,
                        hits=1,
                        points=cluster["points"],
                        lo=cluster["lo"],
                        hi=cluster["hi"],
                        hmax=cluster.get("hmax"),
                        still=0.0,
                        born=now,
                        history=[(now, cluster["center"])],
                        moving=False,
                        moving_for=0.0,
                    )
                )
                self.next_id += 1
        self.tracks = [t for t in self.tracks if now - t["time"] < 0.6]
        return [t for t in self.tracks if t["time"] == now]


def to_world(points_vehicle, position, heading):
    if not len(points_vehicle):
        return np.zeros((0, 2))
    return points_vehicle @ planar_rotation(heading).T + position
