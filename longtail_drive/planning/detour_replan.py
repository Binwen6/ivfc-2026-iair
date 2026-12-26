"""Reconsider an obstructed downstream road while a forward branch still exists.

This module consumes online observations only. It cannot command the vehicle,
release a stop, reverse, or relax any corridor limits.
"""

import math

import numpy as np

from longtail_drive.perception.lidar import EGO_HALF_WIDTH, Tracker
from longtail_drive.planning.reference_path import ReferencePath


def alternative(roadmap, path, detour, position, heading, s, hit_s, obstacles):
    """Return a continuous, aligned path or a rejection reason. No mutations."""
    from longtail_drive.behaviors.closure_detour import _continuous_detour

    aim = path.sample(np.array([hit_s]))[0]
    start = roadmap.match(position, heading, radius=2.0)
    obstacle = roadmap.match(aim, float(path.heading(hit_s)), radius=2.0)
    goal = np.asarray(detour.goal_point, dtype=float)
    terminal = roadmap.match(goal, float(path.heading(path.length - 2.5)), radius=3.0)
    if start is None or obstacle is None or terminal is None:
        return None, "unmatched"
    if roadmap.roads[obstacle[0]].junction != -1 or roadmap.roads[start[0]].junction != -1:
        return None, "junction"
    excluded = set(detour.blocked) | {obstacle[:2]}
    if start[:2] in excluded or terminal[:2] in excluded:
        return None, "same-section"
    nodes = roadmap.plan(start, terminal, excluded)
    if not nodes or any(n[:2] in excluded for n in nodes):
        return None, "no-branch"
    line = _continuous_detour(roadmap, nodes, start[3], terminal[3])
    if line is None or np.linalg.norm(line[-1] - goal) > 0.75:
        return None, "disconnected"
    if np.linalg.norm(line[0] - position) > 1.0:
        return None, "entry-offset"
    # Keep the goal exact while avoiding a short transverse final segment.
    while len(line) > 3 and np.linalg.norm(line[-1] - goal) < 2.5:
        line = line[:-1]
    tangent = line[1] - line[0]
    tangent = tangent / max(np.linalg.norm(tangent), 1.0e-6)
    if tangent @ np.array([math.cos(heading), math.sin(heading)]) < 0.97:
        return None, "heading"
    candidate = ReferencePath(np.vstack((line[0] - 3.0 * tangent, line, goal)))
    if candidate.length - 3.0 > path.length - s + 400.0:
        return None, "excess-distance"
    # A new branch must share the current approach. Reject a lateral jump,
    # a return through the blocking point or a newly occupied approach.
    check = np.arange(0.0, 9.0)
    here = candidate.sample(check + 3.0)
    if np.max(np.linalg.norm(here - path.sample(s + check), axis=1)) > 0.65:
        return None, "approach"
    if np.min(np.linalg.norm(candidate.points - aim, axis=1)) < EGO_HALF_WIDTH + 1.0:
        return None, "still-blocked"
    ahead = candidate.sample(np.arange(3.0, min(candidate.length, 58.0), 0.5))
    if len(obstacles):
        from scipy.spatial import cKDTree

        distances = cKDTree(obstacles).query(ahead)[0]
        if np.any(distances < EGO_HALF_WIDTH + 0.45):
            return None, "occupied"
    candidate.progress = 3.0
    return (candidate, excluded), "planned"


class DetourReview:
    """A single diversion per episode, with fresh and persistent evidence."""

    minimum_still = 1.5

    def __init__(self):
        self.used = False
        self.tracker = Tracker()
        self.cloud = np.empty((0, 2))
        self.tracks = []
        self.scan_time = self.last_scan = self.approved_at = -math.inf
        self.key = self.anchor = None
        self.first = self.last = self.retry = self.logged = -math.inf
        self.pending = None

    def ingest(self, lidar, sample, origin, heading):
        """Build a separate, longer-range planning view from an existing scan.

        Do not change obstacle points, tracker IDs or limits for driving.
        """
        from longtail_drive.perception.lidar import cluster_points, to_world

        stamp = float(sample["timestamp"])
        if stamp <= self.scan_time:
            return
        points, heights = lidar.obstacle_points(sample["data"], radius=68.0)
        self.cloud = to_world(points, origin, heading)
        self.tracks = self.tracker.update(cluster_points(self.cloud, heights=heights), stamp)
        self.scan_time = stamp

    def obstruction(self, path, s):
        # Track the first cluster intersecting the route. A point near a kerb,
        # or the centre of a sparse cluster spanning two lanes, is insufficient.
        if not self.tracks:
            return None, math.inf
        pts = np.asarray([track["center"] for track in self.tracks])
        ss, dd = path.project(pts, s - 3.0, s + 71.0)
        for i in np.argsort(ss):
            if not 2.5 < ss[i] - s < 67.0 or abs(dd[i]) > 2.8:
                continue
            track = self.tracks[i]
            q = track["points"]
            if len(q) < 5:
                continue
            cross_s, cross_d = path.project(q, s - 3.0, s + 71.0)
            inside = (np.abs(cross_d) < EGO_HALF_WIDTH) & (cross_s > s + 2.5)
            if inside.sum() < 4 or np.ptp(cross_d[inside]) < 0.65:
                continue
            if np.min(np.abs(cross_d[inside])) > 0.45:
                continue
            return track, float(cross_s[inside].min())
        return None, math.inf

    def clear(self):
        self.key = self.anchor = self.pending = None
        self.first = self.last = self.last_scan = self.approved_at = -math.inf

    def observe(self, agent, now, s, position, heading, permitted):
        self.approved_at = -math.inf
        if self.used or not permitted or not 0.0 <= now - self.scan_time <= 0.10:
            self.clear()
            return
        if self.pending is not None:
            self.approved_at = now
            return
        if self.scan_time <= self.last_scan:
            return
        lead, hit_s = self.obstruction(agent.path, s)
        if not self.valid(agent, now, lead) or lead["time"] != self.scan_time:
            self.clear()
            return
        ahead = hit_s - s
        if not 0.0 < ahead < 67.0 or hit_s >= agent.path.length - 8.0:
            self.clear()
            return
        center = np.asarray(lead["center"])
        if (
            self.key != lead["id"]
            or now - self.last > 0.15
            or now <= self.last
            or np.linalg.norm(center - self.anchor) > 0.65
        ):
            self.first, self.anchor, self.key = now, center.copy(), lead["id"]
        self.last, self.last_scan = now, self.scan_time
        if now - self.first < 1.0 or lead["still"] < 1.5 or now < self.retry:
            return
        self.retry = now + 2.0
        reason = "too-late"
        plan = None
        j = agent.corr_junction
        # Never infer a closure from a traffic queue at a junction or signal.
        near_junction = j[max(0, int(hit_s) - 2) : int(hit_s) + 15].any()
        if near_junction and (lead.get("hmax") or 9.0) >= 1.0:
            reason = "possible-queue"
        elif ahead >= 13.0 and s > 20.0 and j[: max(0, int(s) - 3)].any() and not j[int(s)]:
            plan, reason = alternative(agent.map, agent.path, agent.detour, position, heading, s, hit_s, self.cloud)
        if plan is not None:
            self.pending = (agent.path, plan)
        if plan is not None or now - self.logged >= 8.0:
            self.logged = now
            agent.trace.write(
                dict(
                    ev="detour_review",
                    t=round(now, 2),
                    s=round(s, 2),
                    track=int(self.key),
                    still=round(lead["still"], 2),
                    ahead=round(ahead, 2),
                    age=round(now - lead["time"], 3),
                    reason=reason,
                )
            )

    @staticmethod
    def stop_clear(stop_cap, speed, cruise):
        # The controller reports even signs hundreds of metres away. Block
        # diversion before their braking caps can affect the present approach.
        return stop_cap is None or stop_cap > max(speed, cruise) + 0.5

    @staticmethod
    def valid(agent, now, lead):
        return (
            lead is not None
            and lead.get("id") is not None
            and not lead.get("moving")
            and np.linalg.norm(lead["velocity"]) < 0.35
            and 0.0 <= now - lead["time"] <= 0.10
            and 0.0 <= now - agent.obstacle_time <= 0.10
            and 0.0 <= now - agent.speed_observed_at <= 0.10
            and agent.loc.gnss_trusted
            and not agent.last_reverse
            and agent.bypass is None
            and agent.detour is not None
            and agent.detour.done
            and not agent.detour.failed
        )

    def apply(self, agent, now, position, heading, s, d):
        old, (path, excluded) = self.pending
        self.pending = None
        track = next((t for t in self.tracks if t["id"] == self.key), None)
        nearest, _ = self.obstruction(old, s)
        if (
            self.approved_at != now
            or nearest is not track
            or agent.path is not old
            or not 0.0 < now - self.last <= 0.10
            or not 0.0 < self.scan_time - self.last_scan <= 0.11
            or track is None
            or track["time"] != self.scan_time
            or not self.valid(agent, now, track)
            or track["still"] < self.minimum_still
            or np.linalg.norm(track["center"] - self.anchor) > 0.65
            or now < agent.yield_hold_until
            or any(t.get("moving") and np.linalg.norm(t["center"] - position) < 20.0 for t in agent.tracks)
        ):
            return s, d
        ns, nd = path.localize(position, heading)
        if not (1.0 <= ns <= 6.0 and abs(nd) <= 0.85):
            return s, d
        if len(self.cloud):
            from scipy.spatial import cKDTree

            samples = path.sample(np.arange(ns, min(path.length, ns + 55.0), 0.5))
            if np.min(cKDTree(self.cloud).query(samples)[0]) < EGO_HALF_WIDTH + 0.45:
                return s, d
        agent._build_corridor(path)
        agent.path = agent.detour.new_path = path
        agent.detour.blocked = excluded
        agent.bypass = agent.blocked_since = agent.closure_since = None
        agent.detour_wait = None
        agent.detour_wait_report = -math.inf
        agent._reset_route_state()
        self.used = True
        agent.trace.write(
            dict(ev="detour_replan", t=round(now, 2), previous_s=round(s, 2), remaining=round(path.length - ns, 2))
        )
        return ns, nd
