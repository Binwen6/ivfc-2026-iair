"""Short-lived LiDAR evidence for close passes along a temporary guide."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from longtail_drive.control.controllers import pure_pursuit
from longtail_drive.perception.lidar import EGO_HALF_LENGTH, EGO_HALF_WIDTH
from longtail_drive.planning.maneuver import REAR_AXLE


@dataclass(frozen=True)
class GuidePreview:
    speed_limit: float
    edge_margin: float
    ground_cells: int
    required_cells: int
    clearance_offset: float
    obstacles: np.ndarray


class GuideObservations:
    def __init__(self):
        self.frames = deque(maxlen=24)
        self.current = None

    def see(self, now, low, ground):
        if self.current is not None and now - self.current[0] > 0.5 + 1e-7:
            self.frames.clear()
        self.current = now, low, ground
        if not self.frames or now - self.frames[-1][0] >= 0.15:
            self.frames.append(self.current)

    def _persistent_low(self, now):
        # A side edge can briefly disappear at close range. Require world
        # support in three independently acquired scans, including one from
        # the last 0.55 s. Nobody is classified as safe to drive through.
        old = [(t, points) for t, points, _ in self.frames if now - t <= 1.3 and len(points)]
        current = self.current[1]
        observed = [current, *(points for t, points in old if 0.10 < now - t <= 0.55)]
        candidates = np.concatenate(observed)
        if not len(candidates) or len(old) < 3:
            return np.empty((0, 2))
        support = np.zeros(len(candidates), dtype=np.int16)
        for _, cloud in old:
            support += np.isfinite(cKDTree(cloud).query(candidates, distance_upper_bound=0.12)[0])
        return candidates[support >= 3]

    def preview(self, now, path, s, d, target, speed, guide, high, heading, visual_edges=None):
        """Bound speed when a persistent near edge cannot safely be buffered."""
        if self.current is None or not 0.0 <= now - self.current[0] <= 0.075:
            return None
        low = self._persistent_low(now)
        if visual_edges is not None:
            low = np.vstack((low, visual_edges))
        if not len(low):
            return None
        side = guide["free"]
        ground = np.concatenate([self.current[2], *(g for t, _, g in self.frames if 0.10 < now - t < 3.2)])
        # Use the car's current route offset if it is already closer to the
        # row than the planner target. Do not use a more optimistic centre.
        centre = min(d * side, target * side) * side
        horizon = float(np.clip(2.0 + speed * speed / 4.0, 5.0, 10.0))
        ps, pd = path.project(low, s - 5.0, s + horizon + 2.0)
        edge = (pd - guide["face"]) * side
        tangent_delta = heading - float(path.heading(s))
        vehicle_span = EGO_HALF_WIDTH * abs(math.cos(tangent_delta)) + EGO_HALF_LENGTH * abs(math.sin(tangent_delta))
        edge_margin = (centre - pd) * side - vehicle_span
        relevant = (
            (ps >= s + 0.25)
            & (ps <= min(s + horizon, guide["s1"] + 0.5))
            & (edge > -0.15)
            & (edge < 0.40)
            & (edge_margin < 0.24)
        )
        if not relevant.any():
            return None
        minimum = float(edge_margin[relevant].min())
        distance = max(0.0, float(ps[relevant].min() - s - EGO_HALF_LENGTH - 0.55))
        passing_speed = 0.0 if minimum < 0.06 else 2.25
        speed_limit = math.sqrt(passing_speed**2 + 2.0 * 1.35 * distance)
        # Only the additional ribbon swept by an offset needs the additional
        # evidence. Require positive ground samples throughout that ribbon.
        # An empty cell or a ray that only saw the row does not count.
        request = float(np.clip(0.24 - minimum, 0.0, 0.10))
        gs, gd = path.project(ground, s - 4.0, s + 10.0) if len(ground) else (np.empty(0), np.empty(0))
        across = (gd - max(d * side, target * side) * side) * side - vehicle_span
        ribbon = (across >= 0.0) & (across <= request + 0.08)
        edges = np.arange(-3.0, 6.01, 1.0)
        support = np.histogram(gs[ribbon] - s, bins=edges)[0]
        good = int(np.count_nonzero(support >= 2))
        extra = request if good == len(support) else 0.0
        return GuidePreview(speed_limit, minimum, good, len(support), extra, np.vstack((high, self.current[1], low)))


def _clearance(steer, points, pos, heading, stations, gain):
    delta = gain * steer * stations
    yaw = heading + delta
    dirs = np.column_stack((np.cos(yaw), np.sin(yaw)))
    rear = pos + REAR_AXLE * dirs[0]
    mid = heading + 0.5 * delta
    arc = stations * np.sinc(delta / (2.0 * math.pi))
    centres = rear + arc[:, None] * np.column_stack((np.cos(mid), np.sin(mid))) - REAR_AXLE * dirs
    rel = points[None, :, :] - centres[:, None, :]
    dx = np.abs(np.einsum("ijk,ik->ij", rel, dirs)) - EGO_HALF_LENGTH
    dy = np.abs(np.einsum("ijk,ik->ij", rel, np.column_stack((-dirs[:, 1], dirs[:, 0])))) - EGO_HALF_WIDTH
    separation = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0)) + np.minimum(np.maximum(dx, dy), 0.0)
    return float(np.min(separation)), centres


def checked_offset(
    preview, path, s, look, target, side, speed, position, heading, steer, previous, slew, model, corridor
):
    """Accept a local outward steer only with a visible, wider physical sweep."""
    if preview.clearance_offset < 0.035 or s + look > path.length:
        return None
    point = path.offset_point([s + look], [target + side * preview.clearance_offset])[0]
    proposed = model.steer_for(pure_pursuit(position, heading, point))
    proposed = float(np.clip(proposed, steer - 0.055, steer + 0.055))
    base, proposed = np.clip([steer, proposed], previous - slew, previous + slew)
    if abs(proposed - base) < 0.005:
        return None
    nearby = preview.obstacles - position
    pts = preview.obstacles[np.einsum("ij,ij->i", nearby, nearby) < 9.0**2]
    if not len(pts):
        return None
    distances = np.linspace(0.0, np.clip(0.65 * speed, 2.0, 3.5), 12)
    for gain_factor in (0.85, 1.0, 1.15):
        gain = model.gain * gain_factor
        baseline, _ = _clearance(base, pts, position, heading, distances, gain)
        corrected, centres = _clearance(proposed, pts, position, heading, distances, gain)
        if corrected < 0.20 or corrected < baseline + 0.01:
            return None
        _, offset = path.project(centres, s - 3.0, s + 8.0)
        body_span = EGO_HALF_WIDTH + 0.25
        if offset.min() - body_span < corridor[0] or offset.max() + body_span > corridor[1]:
            return None
        if ((offset - target) * side).max() > 0.14:
            return None
    return float(proposed)
