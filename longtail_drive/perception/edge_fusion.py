"""Learned RGB/LiDAR construction evidence in calibrated local ground patches."""

import json
import math
from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from longtail_drive.geometry import rotation_from_spec
from longtail_drive.perception.edge_camera import road_plane
from longtail_drive.perception.lidar import to_world
from longtail_drive.perception.road_segmentation import YolopCudaError

FEATURES = (
    "mean_height",
    "bottom_height",
    "top_height",
    "width_x",
    "width_y",
    "intensity",
    "log_returns",
    "red",
    "green",
    "blue",
    "saturation",
    "red_excess",
    "vertical_luma_change",
    "local_luma_variation",
    "yolop_road_score",
    "yolop_local_spread",
    "yolop_vertical_difference",
)
RGB_LIDAR_FEATURES = 14
EMPTY = np.empty((0, 2), dtype=float)


def _pixels(body, image, spec):
    relative = (body - np.array([spec[k] for k in ("x", "y", "z")])) @ rotation_from_spec(spec)
    forward, lateral, height = relative.T
    optical = np.column_stack((lateral, -height, forward)) @ np.asarray(spec["intrinsic"]).T
    pix = np.divide(optical[:, :2], forward[:, None], out=np.zeros_like(optical[:, :2]), where=forward[:, None] > 1.0)
    u, v = np.rint(pix).astype(int).T
    h, w = image.shape[:2]
    margin = max(2, w // 320)
    valid = (forward > 1.0) & (u >= margin) & (u < w - margin) & (v >= margin) & (v < h - margin)
    coords = u.clip(margin, w - margin - 1), v.clip(margin, h - margin - 1)
    return coords, valid, margin


def patch_features(raw, image, camera, lidar, side, road=None):
    """Aggregate current non-ground returns and sample independently calibrated RGB."""
    if raw.ndim != 2 or raw.shape[1] < 4 or image.ndim != 3 or image.shape[2] < 3:
        return np.empty((0, 2)), np.empty((0, len(FEATURES)))
    body = raw[:, :3] @ lidar.rotation.T + lidar.offset
    plane = road_plane(body, side)
    if plane is None:
        return np.empty((0, 2)), np.empty((0, len(FEATURES)))
    x, y, z = body.T
    elevation = z - (plane[0] * x + plane[1] * y + plane[2])
    roi = (
        (x >= 3.0)
        & (x <= 18.0)
        & (abs(y) <= 5.8)
        & (elevation > -0.07)
        & (elevation < 1.60)
        & np.isfinite(raw[:, :4]).all(axis=1)
    )
    body, elevation = body[roi], elevation[roi]
    intensity = np.clip(raw[roi, 3], 0.0, 1.0)
    if not len(body):
        return np.empty((0, 2)), np.empty((0, len(FEATURES)))
    cells = np.floor(body[:, :2] / 0.28).astype(int)
    key = cells[:, 0] * 257 + cells[:, 1]
    order = np.argsort(key, kind="stable")
    _, starts, counts = np.unique(key[order], return_index=True, return_counts=True)
    enough = counts >= 3
    starts, counts = starts[enough], counts[enough]
    if not len(starts):
        return np.empty((0, 2)), np.empty((0, len(FEATURES)))
    aggregates, centres = [], []
    for start, count in zip(starts, counts):
        selected = order[start : start + count]
        h = elevation[selected]
        physical = body[selected]
        centres.append(np.mean(physical, axis=0))
        aggregates.append(
            (
                h.mean(),
                h.min(),
                h.max(),
                *np.ptp(physical[:, :2], axis=0),
                float(intensity[selected].mean()),
                math.log1p(count),
            )
        )
    centres = np.asarray(centres)
    centre_px, valid, radius = _pixels(centres, image, camera)
    top = centres + [0.0, 0.0, 0.14]
    top_px, top_valid, _ = _pixels(top, image, camera)
    low = centres - [0.0, 0.0, 0.14]
    low_px, low_valid, _ = _pixels(low, image, camera)
    u, v = centre_px
    # BGR SDK pixels and JPEG replay share the same channel ordering.
    sample = image[v, u, :3][:, ::-1].astype(float) / 255.0
    red, green, blue = sample.T
    values = [
        image[v + dy, u + dx, :3].astype(float).mean(axis=1) / 255.0
        for dy, dx in ((0, 0), (radius, 0), (-radius, 0), (0, radius), (0, -radius))
    ]
    chroma = sample.max(axis=1) - sample.min(axis=1)
    tu, tv = top_px
    lu, lv = low_px
    contrast = (image[tv, tu, :3].mean(axis=1) - image[lv, lu, :3].mean(axis=1)) / 255.0
    optical = np.column_stack((red, green, blue, chroma, red - 0.5 * (green + blue), contrast, np.ptp(values, axis=0)))
    if road is not None:
        road_features = np.column_stack(
            (
                road[v, u],
                np.ptp(
                    [road[v, u], road[v, u - radius], road[v, u + radius], road[v - radius, u], road[v + radius, u]],
                    axis=0,
                ),
                road[lv, lu] - road[tv, tu],
            )
        )
    else:
        road_features = np.zeros((len(centres), len(FEATURES) - RGB_LIDAR_FEATURES))
    valid &= top_valid & low_valid
    return centres[valid, :2], np.column_stack((aggregates, optical, road_features))[valid]


class FusionWeights:
    def __init__(self, path):
        config = json.loads(Path(path).read_text(encoding="utf8"))
        if config["features"] != list(FEATURES):
            raise ValueError("S5 fusion weight feature contract differs")
        self.full = self._load(config["full"], len(FEATURES))
        self.fallback = self._load(config["rgb_lidar"], RGB_LIDAR_FEATURES)
        self.threshold = float(config["threshold"])
        if not 0.55 <= self.threshold <= 0.99:
            raise ValueError("Invalid S5 confidence threshold")

    @staticmethod
    def _load(config, features):
        mean, scale, coefficient = (np.asarray(config[key], dtype=float) for key in ("mean", "scale", "coefficient"))
        bias = float(config["bias"])
        if (
            any(x.shape != (features,) or not np.isfinite(x).all() for x in (mean, scale, coefficient))
            or (scale <= 0.0).any()
            or not math.isfinite(bias)
        ):
            raise ValueError("Malformed S5 fusion weight arrays")
        return mean, scale, coefficient, bias

    def scores(self, features, semantics=False):
        mean, scale, coefficient, bias = self.full if semantics else self.fallback
        val = np.clip((features[:, : len(mean)] - mean) / scale, -6.0, 6.0) @ coefficient + bias
        return 1.0 / (1.0 + np.exp(-np.clip(val, -45.0, 45.0)))


class FusionEvidence:
    def __init__(self, weights, road=None):
        self.weights = weights
        self.road = road
        self.reset()

    def reset(self):
        self.views = deque(maxlen=9)
        self.next = -math.inf
        self.last = -math.inf
        self.support = EMPTY
        self.fresh = -math.inf
        self.side = None

    def update(self, request, now, position, heading, path, s, guide, camera, lidar):
        if self.side != guide["free"] or not 0.0 <= now - self.last <= 0.45:
            self.reset()
        self.last, self.side = now, guide["free"]
        sensors = request.get("sensors", {})
        front, scan = sensors.get("front"), sensors.get("lidar")
        frame = request.get("frame_id")
        if frame is None or any(
            not (p and p.get("valid"))
            or p.get("frame_id") != frame
            or p.get("timestamp") is None
            or abs(float(p["timestamp"]) - now) > 0.025
            for p in (front, scan)
        ):
            self.support = EMPTY
            return EMPTY, "unsynchronized", 0
        if now + 1e-8 < self.next:
            return self.support, "cached", 0
        self.next = now + 0.20
        raw, image = np.asarray(scan["data"]), np.asarray(front["data"])
        if image.shape[:2] != (camera["height"], camera["width"]):
            self.support = EMPTY
            return EMPTY, "malformed-camera", 0
        semantics = None
        status = "rgb-lidar"
        if self.road is not None:
            try:
                semantics = self.road.road(image)
                status = "yolop-rgb-lidar"
            except YolopCudaError:
                raise
            except Exception:
                self.road = None
                status = "yolop-disabled"
        local, features = patch_features(raw, image, camera, lidar, guide["free"], semantics)
        vote = local[
            (features[:, 2] >= 0.14) & (self.weights.scores(features, semantics is not None) >= self.weights.threshold)
        ]
        world = to_world(vote, position, heading)
        if len(world):
            sx, dx = path.project(world, s + 1.0, s + 22.0)
            world = world[(sx >= s + 2.0) & (sx <= s + 18.0) & (abs(dx - guide["face"]) <= 0.48)]
        agrees = np.zeros(len(world), dtype=int)
        for t, origin, old in self.views:
            if len(old) and 0.22 <= now - t <= 1.75 and np.linalg.norm(position - origin) >= 0.28:
                agrees += np.isfinite(cKDTree(old).query(world, distance_upper_bound=0.19)[0])
        self.views.append((now, position.copy(), world))
        self.support = world[agrees >= 2]
        self.fresh = now
        return self.support, status, len(world)


def certified_static(track, current, observed, now):
    """A tracking veto may be ignored only for independently stationary low objects."""
    top = track.get("hmax")
    if (
        top is None
        or not 0.0 <= top <= 0.83
        or not 0.0 <= now - track["time"] <= 0.075
        or np.linalg.norm(track["hi"] - track["lo"]) > 3.0
        or len(track["points"]) < 8
        or len(current) < 3
    ):
        return False
    p = np.asarray(track["points"])
    # Keep the current direction's forward edge and reject mixed clusters
    # containing new returns that could belong to a crossing road user.
    near = cKDTree(current).query(p, distance_upper_bound=0.42)[0]
    if np.mean(np.isfinite(near)) < 0.90:
        return False
    age = []
    for t, old, _ in observed.frames:
        if 0.18 <= now - t <= 1.3 and len(old):
            match = cKDTree(old).query(p, distance_upper_bound=0.105)[0]
            if np.mean(np.isfinite(match)) >= 0.90:
                age.append(now - t)
    return len(age) >= 3 and max(age) >= 0.58
