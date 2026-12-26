"""early review of the remaining route, with an independent, fresh approval scan."""

import math

import numpy as np

from longtail_drive.perception.lidar import Tracker, to_world
from longtail_drive.perception.road_evidence import RoadEvidence, camera_vehicle, radar_support
from longtail_drive.planning.detour_replan import DetourReview, alternative


class DownstreamReview(DetourReview):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.view = RoadEvidence()
        self.faces = Tracker()
        self.previewed = None
        self.last_reason = None
        self.trace_time = -math.inf
        self.minimum_still = 1.5
        self.last_sample_id = None
        self.accepted_at = None
        self.suppressed = set()

    def invalidate(self):
        self.clear()
        self.previewed = None
        self.tracker = Tracker()
        self.faces = Tracker()
        self.tracks = []
        self.view = RoadEvidence()
        self.suppressed.clear()
        self.last_sample_id = None
        self.accepted_at = None
        self.scan_time = -math.inf

    def capture(self, agent, sample, now, position, heading):
        self.accepted_at = None
        if self.mode == "off" or self.used:
            return
        if not agent.loc.gnss_trusted or agent.last_reverse or not 0.0 <= now - agent.speed_observed_at <= 0.10:
            self.invalidate()
            return
        self.view.poses.push(now, position, heading)
        if not sample or not sample.get("valid", True):
            self.invalidate()
            return
        stamp = float(sample["timestamp"])
        fid = sample.get("frame_id")
        current = agent.request.get("frame_id")
        if (
            not 0.0 <= now - stamp <= 0.10
            or stamp <= self.scan_time
            or (fid is not None and self.last_sample_id is not None and fid <= self.last_sample_id)
            or (fid is not None and current is not None and not 0 <= current - fid <= 2)
        ):
            self.clear()
            return
        pose = self.view.poses.at(stamp)
        if pose is None:
            self.clear()
            return
        if stamp - self.scan_time > 0.115:
            self.tracker = Tracker()
            self.faces = Tracker()
            self.suppressed.clear()
            self.clear()
        self.last_sample_id = fid
        origin, yaw = pose
        lidar = agent.lidar
        pts, heights = lidar.obstacle_points(sample["data"], radius=68.0)
        self.cloud, groups = self.view.ingest(
            lidar,
            sample["data"],
            stamp,
            origin,
            yaw,
            agent.path,
            agent.path.progress or 0.0,
            to_world(pts, origin, yaw),
            heights,
        )
        # The tracker retains each group's point array by identity.
        source = {id(g["points"]): g for g in groups}
        # The centre of an object and the lane intersection of a panel are
        # distinct measurements. Never fit a velocity across a change of anchor.
        self.tracks = []
        for kind, tracker in enumerate((self.tracker, self.faces)):
            tracker.tracks = [t for t in tracker.tracks if stamp - t["time"] <= 0.115]
            group = [g for g in groups if bool(g["transverse"]) == bool(kind)]
            for row in tracker.update(group, stamp):
                self.tracks.append(dict(row, id=2 * row["id"] + kind))
        for tr in self.tracks:
            g = source[id(tr["points"])]
            tr.update(current=g["current"], frames=g["frames"], span_s=g["span_s"], transverse=g["transverse"])
            if tr["moving"] or np.linalg.norm(tr["velocity"]) > 0.75:
                self.suppressed.add(tr["id"])
        self.scan_time = stamp
        self.accepted_at = now

    def obstruction(self, path, s):
        lead, hit_s = super().obstruction(path, s)
        if lead is None:
            return None, math.inf
        # A fused track is a proposal. The newest scan must still measure
        # the actual road obstruction, not just the edge of the same cluster.
        ss, dd = path.project(lead["current"], s - 2.0, s + 71.0)
        lane = (np.abs(dd) < 1.08) & (np.abs(ss - hit_s) < 1.75)
        if not lane.any() or np.min(np.abs(dd[lane])) > 0.73:
            return None, math.inf
        return lead, hit_s

    def emit(self, agent, now, reason, lead=None, ahead=None, **extra):
        if reason == self.last_reason and now - self.trace_time < 1.0:
            return
        self.last_reason, self.trace_time = reason, now
        agent.trace.write(
            dict(
                ev="review",
                t=round(now, 3),
                reason=reason,
                sensor_t=round(self.scan_time, 3) if math.isfinite(self.scan_time) else None,
                recovered=self.view.recovered_count,
                corridor_returns=self.view.current_count,
                visible_tracks=len(self.tracks),
                track=lead["id"] if lead else None,
                ahead=round(ahead, 3) if ahead is not None else None,
                still=round(lead["still"], 3) if lead else None,
                **extra,
            )
        )

    def observe(self, agent, now, s, position, heading, permitted):
        self.approved_at = -math.inf
        if self.used or self.mode == "off":
            return
        if (
            not permitted
            or self.accepted_at != now
            or not 0.0 <= now - self.scan_time <= 0.10
            or self.scan_time <= self.last_scan
        ):
            self.clear()
            self.emit(agent, now, "controller-veto" if not permitted else "stale")
            return
        lead, hit_s = self.obstruction(agent.path, s)
        if (
            not self.valid(agent, now, lead)
            or lead["time"] != self.scan_time
            or lead["id"] in self.suppressed
            or hit_s >= agent.path.length - 8.0
        ):
            self.clear()
            self.emit(agent, now, "no-stable-obstacle")
            return
        ahead = hit_s - s
        center = np.asarray(lead["center"])
        if (
            self.key != lead["id"]
            or now - self.last > 0.115
            or now <= self.last
            or np.linalg.norm(center - self.anchor) > 0.65
        ):
            self.clear()
            self.first, self.anchor, self.key = now, center.copy(), lead["id"]
            self.previewed = None
            self.retry = -math.inf
        verifying = self.pending is not None
        if not verifying:
            self.last, self.last_scan = now, self.scan_time
        j = agent.corr_junction
        if (
            ahead < 13.0
            or ahead > 67.0
            or s <= 20.0
            or int(s) >= len(j)
            or j[int(s)]
            or not j[: max(0, int(s) - 3)].any()
        ):
            self.clear()
            self.emit(agent, now, "branch-not-available", lead, ahead)
            return
        if not verifying and (now - self.first < 0.20 - 1e-6 or now < self.retry):
            return
        if not verifying:
            # A preview is advisory. Recompute from the vehicle's current
            # position before committing, never reuse an expired branch.
            plan, reason = alternative(agent.map, agent.path, agent.detour, position, heading, s, hit_s, self.cloud)
            if plan is None:
                self.retry = now + 0.25
                self.emit(agent, now, reason, lead, ahead)
                return
            if self.previewed != self.key:
                self.previewed = self.key
                self.emit(agent, now, "legal-preview", lead, ahead)
            self.retry = now + 0.20
        _, offsets = agent.path.project(lead["points"], s - 3.0, s + 71.0)
        width = float(np.ptp(offsets))
        near_signal = j[max(0, int(hit_s) - 2) : int(hit_s) + 15].any()
        aim = agent.path.sample(np.array([hit_s]))[0]
        radar = radar_support(agent, aim, position, heading, now, self.scan_time)
        camera, score = camera_vehicle(agent, aim, position, heading, now, self.scan_time)
        car = score is not None and score >= 0.35
        # A vehicle beside the next junction is indistinguishable from a
        # red-light queue. A missing camera detection never clears this veto.
        wide = lead["transverse"] and width >= 3.20 and (lead.get("hmax") or 9.0) < 1.0
        self.minimum_still = 0.50 if wide else 1.50
        details = dict(
            radar=radar,
            camera=camera,
            score=None if score is None else round(score, 3),
            width=round(width, 2),
            support_scans=lead["frames"],
        )
        veto = None
        if radar == "moving":
            self.suppressed.add(lead["id"])
            veto = "radar-motion"
        elif near_signal and (not wide or car):
            veto = "possible-queue"
        elif any(t["moving"] and np.linalg.norm(t["center"] - position) < 20.0 for t in agent.tracks):
            veto = "crossing"
        elif (
            now - self.first + 1e-6 < self.minimum_still
            or lead["still"] + 1e-6 < self.minimum_still
            or lead["span_s"] < 0.24
        ):
            veto = "confirming"
        elif radar != "consistent":
            veto = "no-radar-support"
        elif self.mode != "active":
            veto = "shadow-only"
        if veto is not None:
            self.pending = None
            self.emit(agent, now, veto, lead, ahead, **details)
            return
        if verifying:
            self.approved_at = now
            self.emit(agent, now, "two-scans", lead, ahead, **details)
        else:
            self.pending = (agent.path, plan)
            self.emit(agent, now, "pending", lead, ahead, **details)
