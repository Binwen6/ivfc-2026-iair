"""Read-only construction yield audit. No permission to suppress a stop."""

import math
from collections import deque

import numpy as np
from scipy.spatial import cKDTree


class GuideMotion:
    """Compare measured LiDAR points with static and translating hypotheses.

    A jump in a cluster centroid alone does not establish motion. Changing
    visibility of parts of a fence may explain it. Do not decide on a single
    sample or a single hypothesis; retain the underlying stop for this study.
    """

    def __init__(self):
        self.frames = deque(maxlen=9)
        self.sent = {}

    def add(self, stamp, xy, *, trusted):
        if not trusted:
            self.frames.clear()
            self.sent.clear()
            return
        if self.frames and stamp - self.frames[-1][0] < 0.145:
            return
        if self.frames and stamp - self.frames[-1][0] > 0.27:
            self.frames.clear()
        if not len(xy):
            return
        xy = xy[np.isfinite(xy).all(axis=1)]
        if not len(xy):
            return
        self.frames.append((stamp, cKDTree(xy.copy())))
        self.sent = {k: v for k, v in self.sent.items() if stamp - v < 0.7}

    def support(self, track):
        stamp = track["time"]
        points = track["points"]
        if not len(points) or not np.isfinite(points).all():
            return []
        if len(points) > 128:
            points = points[np.linspace(0, len(points) - 1, 128).astype(int)]
        result = []
        for t, tree in self.frames:
            age = stamp - t
            if not 0.29 <= age <= 1.25:
                continue
            predicted = points - age * track["velocity"]

            def ratio(p):
                d = tree.query(p, distance_upper_bound=0.145)[0]
                return round(float(np.isfinite(d).mean()), 3)

            result.append([round(age, 3), ratio(points), ratio(predicted)])
        return result

    def report(self, agent, track, s, velocity_cap, time_to_cross, stop_dist):
        if (
            not getattr(agent, "work_zone_spacing_active", False)
            or velocity_cap > 2.3
            or not {"id", "points", "time", "velocity", "hits", "history", "hmax"} <= track.keys()
            or not len(track["points"])
            or not np.isfinite(track["points"]).all()
        ):
            return
        now = agent.last_time
        if now - self.sent.get(track["id"], -math.inf) < 0.145:
            return
        self.sent[track["id"]] = now
        ss, dd = agent.path.project(track["points"], s - 8.0, s + 54.0)
        if not len(ss):
            return

        def floats(seq):
            return [round(float(v), 3) for v in seq]

        guide = agent.guide
        agent.trace.write(
            dict(
                ev="yield_track",
                t=round(now, 3),
                s=round(s, 3),
                v=round(agent.speed, 2),
                id=track["id"],
                stamp=round(track["time"], 3),
                hits=track["hits"],
                n=len(ss),
                s_range=floats([ss.min() - s, ss.max() - s]),
                lateral=floats([dd.min(), dd.max()]),
                guide_face=round(guide["face"], 3) if guide else None,
                height=round(float(track["hmax"]), 3) if track["hmax"] is not None else None,
                velocity=floats(track["velocity"]),
                ttc=round(time_to_cross, 3),
                stop_dist=round(stop_dist, 3),
                cap=round(velocity_cap, 3),
                support=self.support(track),
                history=[[round(t, 3), *floats(p)] for t, p in track["history"][-12:]],
            )
        )
