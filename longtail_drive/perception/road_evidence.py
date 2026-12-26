"""long-range *planning* evidence. Never edits the driving cloud or the controller."""

import math
from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from longtail_drive.geometry import planar_rotation, rotation_from_spec
from longtail_drive.perception.lidar import cluster_points, to_world

EMPTY = np.empty((0, 2))
WINDOW_S = 0.4
MAX_GAP_S = 0.115


class CapturePoses:
    """Interpolate only between trusted positions, including across the yaw wrap."""

    def __init__(self):
        self.rows = deque(maxlen=6)

    def push(self, now, xy, yaw):
        if self.rows:
            t, p, _ = self.rows[-1]
            if not 0.0 < now - t <= MAX_GAP_S or np.linalg.norm(xy - p) > 0.55 + 19.0 * (now - t):
                self.rows.clear()
        self.rows.append((now, np.array(xy, dtype=float), float(yaw)))

    def at(self, stamp):
        if not self.rows:
            return None
        t, p, a = self.rows[-1]
        if abs(t - stamp) < 1e-5:
            return p, a
        for u, q, b in reversed(list(self.rows)[:-1]):
            if u <= stamp <= t and 0.0 < t - u <= MAX_GAP_S:
                r = (stamp - u) / (t - u)
                delta = math.atan2(math.sin(a - b), math.cos(a - b))
                return q + r * (p - q), b + r * delta
            t, p, a = u, q, b
        return None


class RoadEvidence:
    """Fuse sparse returns in a common world frame. Old returns cannot confirm a new scan."""

    def __init__(self):
        self.frames = deque(maxlen=10)
        self.poses = CapturePoses()
        self.key = None
        self.last = -math.inf
        self.current_count = self.recovered_count = 0

    @staticmethod
    def sparse(lidar, raw):
        """Recover isolated high beams only on *observably* locally flat surfaces.

        A sparse beam may itself be the minimum in its cell. Require neighbouring
        road returns on both sides and a measured flat patch. On slopes or when
        the road cannot be seen, defer to the local ground filter.
        """
        a = np.asarray(raw, dtype=np.float32)
        if a.ndim != 2 or a.shape[1] < 3 or not len(a):
            return EMPTY, np.empty(0)
        xyz = a[:, :3] @ lidar.rotation.T.astype(np.float32) + lidar.offset.astype(np.float32)
        r2 = xyz[:, 0] ** 2 + xyz[:, 1] ** 2
        keep = np.isfinite(xyz).all(axis=1) & (r2 < 70.0**2) & (r2 > 8.0**2)
        floor = xyz[keep & (np.abs(xyz[:, 2]) < 0.115)]
        high = xyz[keep & (r2 > 16.0**2) & (xyz[:, 2] > 0.30) & (xyz[:, 2] < 2.75)]
        if len(floor) < 16 or not len(high):
            return EMPTY, np.empty(0)
        # Do not extrapolate a plane across a missing road or excessive clutter.
        if len(high) > 7000:
            return EMPTY, np.empty(0)
        # The closest ring can have many samples on the same side. Measure
        # flatness on the nearest 16 and search a bounded wider set for
        # lateral support, still limited to 10 m and the same floor height.
        dist, nn = cKDTree(floor[:, :2]).query(high[:, :2], k=min(48, len(floor)))
        close = dist[:, 15] <= 10.0
        if not close.any():
            return EMPTY, np.empty(0)
        high, patch = high[close], floor[nn[close]]
        z0 = np.median(patch[:, :16, 2], axis=1)
        flat = np.ptp(patch[:, :16, 2], axis=1) <= 0.12
        lateral = patch[:, :, 0] * high[:, None, 1] - patch[:, :, 1] * high[:, None, 0]
        lateral[(dist[close] > 10.0) | (np.abs(patch[:, :, 2] - z0[:, None]) > 0.08)] = 0.0
        length = np.linalg.norm(high[:, :2], axis=1)
        support = (lateral.min(1) < -length * 0.55) & (lateral.max(1) > length * 0.55)
        ok = flat & support & (high[:, 2] - z0 > 0.30)
        return high[ok, :2].astype(float), (high[ok, 2] - z0[ok]).astype(float)

    def ingest(self, lidar, raw, stamp, origin, heading, path, progress, dense, heights):
        if self.key is not path or not 0.0 < stamp - self.last <= MAX_GAP_S:
            self.frames.clear()
            self.key = path
        self.last = stamp
        extra, z = self.sparse(lidar, raw)
        extra = to_world(extra, origin, heading)
        self.recovered_count = len(extra)
        view = np.vstack((dense, extra)) if len(extra) else dense
        values = np.r_[heights, z] if len(extra) else heights
        # The full fresh scan is retained for clearance checks on alternative
        # paths. Limit only the temporal index to the current route corridor.
        if len(view):
            axis = path.sample(np.arange(progress + 3.0, min(path.length, progress + 72.0), 0.65))
            if not len(axis):
                self.frames.clear()
                return view, []
            near = cKDTree(axis).query(view)[0] < 3.1
            p, h = view[near], values[near]
            if len(p):
                # A duplicated return in the two extraction methods is one point.
                order = np.argsort(-h)
                _, keep = np.unique(np.floor(p[order] / 0.085).astype(np.int64), axis=0, return_index=True)
                p, h = p[order[keep]], h[order[keep]]
        else:
            p, h = EMPTY, np.empty(0)
        self.current_count = len(p)
        self.frames.append((stamp, p, h))
        while stamp - self.frames[0][0] > WINDOW_S + 1e-6:
            self.frames.popleft()
        if len(p) < 2 or len(self.frames) < 3:
            return view, []
        points = np.vstack([x[1] for x in self.frames])
        tall = np.concatenate([x[2] for x in self.frames])
        if len(points) > 7000:
            return view, []
        # Preserve source-scan membership during clustering, including repeated
        # beams from a stationary ego. Do not count timestamps as point density.
        times = np.repeat(np.arange(len(self.frames)), [len(x[1]) for x in self.frames])
        merged = cluster_points(points, cell=0.72, min_points=6, heights=tall, indices=True)
        out = []
        for group in merged:
            indices = group.pop("indices")
            ids = times[indices]
            source = np.unique(ids)
            latest = group["points"][ids == len(self.frames) - 1]
            if len(source) < 3 or len(latest) < 2 or np.ptp(latest, axis=0).max() < 0.20:
                continue
            if self.frames[-1][0] - self.frames[int(source[-2])][0] > MAX_GAP_S:
                continue
            samples = np.asarray([group["points"][ids == k].mean(0) for k in source])
            # On a wide face successive rings illuminate different lateral
            # slices. Its centroid can move several metres although the actual
            # crossing of the centreline is fixed. Anchor only an observed,
            # transverse, thin face. A moving longitudinal face still fails.
            anchor = np.median(samples, axis=0)
            transverse = False
            if np.linalg.norm(group["hi"] - group["lo"]) >= 3.20:
                ss, dd = path.project(group["points"], progress, progress + 73.0)
                here = ids == len(self.frames) - 1
                transverse = (
                    np.ptp(ss) <= 0.42
                    and dd.min() < -1.20
                    and dd.max() > 1.20
                    and np.ptp(dd) >= 3.20
                    and np.abs(dd[here]).min() < 0.73
                    and np.ptp(dd[here]) >= 1.6
                )
                if transverse:
                    anchor = path.sample(np.array([np.median(ss)]))[0]
            if not transverse and np.linalg.norm(samples[-1] - samples[0]) > 0.70:
                continue
            group.update(
                center=anchor,
                current=latest,
                transverse=transverse,
                frames=len(source),
                span_s=stamp - self.frames[int(source[0])][0],
            )
            out.append(group)
        return view, out


def current_sample(req, name, now, stamp):
    sample = (req.get("sensors") or {}).get(name)
    if not sample or not sample.get("valid", True):
        return None
    ts = float(sample.get("timestamp", -math.inf))
    if not 0 <= now - ts <= 0.101 or abs(ts - stamp) > 0.055:
        return None
    if "frame_id" in sample and "frame_id" in req and not 0 <= req["frame_id"] - sample["frame_id"] <= 1:
        return None
    return sample


def radar_support(agent, target, position, heading, now, stamp):
    """SDK columns are depth, altitude, azimuth, radial velocity (B2D order)."""
    hits = 0
    for name, spec in agent.specs.items():
        if not name.startswith("radar_"):
            continue
        sample = current_sample(agent.request, name, now, stamp)
        if sample is None or abs(float(sample["timestamp"]) - stamp) > 0.015:
            continue
        data = np.asarray(sample["data"], dtype=float)
        if data.ndim != 2 or data.shape[1] != 4:
            continue
        data = data[np.isfinite(data).all(axis=1) & (data[:, 0] > 1.0) & (data[:, 0] < 76.0)]
        if not len(data):
            continue
        depth, alt, az, speed = data.T
        dirs = np.column_stack((np.cos(alt) * np.cos(az), np.cos(alt) * np.sin(az), np.sin(alt)))
        dirs = dirs @ rotation_from_spec(spec).T
        local = np.array([spec["x"], spec["y"], spec["z"]]) + dirs * depth[:, None]
        at = position - agent.speed * (now - float(sample["timestamp"])) * np.array(
            [math.cos(heading), math.sin(heading)]
        )
        near = np.linalg.norm(to_world(local[:, :2], at, heading) - target, axis=1) < 1.7
        near &= (local[:, 2] > 0.20) & (local[:, 2] < 3.0)
        if not np.any(near):
            continue
        residual = np.abs(np.abs(speed[near]) - np.abs(agent.speed * dirs[near, 0]))
        if np.any(residual > 1.5):
            return "moving"
        hits += int((residual < 0.75).sum())
    return "consistent" if hits else "unknown"


def camera_projection(specs, target, position, heading):
    """Pick the camera with the largest horizontal image margin at the projected target."""
    local = (np.asarray(target) - position) @ planar_rotation(heading)
    best = None
    for name, spec in specs.items():
        if spec.get("type") != "sensor.camera.rgb" or "intrinsic" not in spec:
            continue
        rel = np.array([local[0] - spec["x"], local[1] - spec["y"], 0.85 - spec["z"]])
        x, y, z = rel @ rotation_from_spec(spec)
        if x < 5.0:
            continue
        k = spec["intrinsic"]
        u, v = k[0][0] * y / x + k[0][2], k[1][2] - k[1][1] * z / x
        margin = min(u, spec["width"] - u, v, spec["height"] - v)
        if margin >= 52.0 and (best is None or margin > best[0]):
            best = (margin, name, float(u), float(v), float(k[0][0] / x))
    return best


def camera_vehicle(agent, target, position, heading, now, stamp):
    """Only corroborates/vetoes a candidate. Reuses the road network's vehicle output."""
    proj = camera_projection(agent.specs, target, position, heading)
    if proj is None:
        return None, None
    _, name, u, v, scale = proj
    sample = current_sample(agent.request, name, now, stamp)
    model = getattr(agent, "_edge_detector", None)
    if sample is None or model is None or not hasattr(model, "vehicle_score"):
        return name, None
    return name, model.vehicle_score(sample["data"], u, v, scale)
