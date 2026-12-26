"""Observe measured openings in an already confirmed, single-vehicle passage.

World geometry is never taken from scenario identifiers or an evaluation file.
A stored proposal cannot make an occupied or unobserved reverse path free.
"""

import math

import numpy as np

from longtail_drive.perception.lidar import EGO_HALF_LENGTH, EGO_HALF_WIDTH


class Turnouts:
    def __init__(self):
        self.slots = []
        self.stamp = -math.inf
        self.tight = 0
        self.tight_at = -math.inf
        self.last_trace = -math.inf
        self.phase = None

    def observe(self, agent, now, s, ps, pd):
        stamp = agent.obstacle_time
        if (
            not agent.loc.gnss_trusted
            or agent.last_reverse
            or not 0 <= now - stamp <= 0.12
            or stamp - self.stamp < 0.14
            or not 0 <= now - agent.speed_observed_at <= 0.12
        ):
            return
        self.stamp = stamp
        self.slots = [u for u in self.slots if stamp - u["last"] < 35.0 and s - u["s"] < 60.0]
        if agent.meeting.width <= 2 * EGO_HALF_WIDTH + 0.64:
            self.tight = self.tight + 1 if stamp - self.tight_at < 0.55 else 1
            self.tight_at = stamp
        elif stamp - self.tight_at > 0.5:
            self.tight = 0
        if self.tight < 2 or len(ps) < 8:
            return
        for sign in (-1, 1):
            lateral = pd * sign
            # Two occupied rows flanking a long visible opening. A space before a
            # continuous funnel is left to the original measured-wall search.
            ok = (lateral > 0.70) & (lateral < 2.5) & (ps > s - 11.0) & (ps < s + 24.0)
            row = np.sort(ps[ok])
            for i in np.flatnonzero((np.diff(row) > 6.4) & (np.diff(row) < 15.5)):
                left, right = row[i], row[i + 1]
                station = float((left + right) * 0.5)
                if abs(station - s) > 8.0 or station < 4.0 or station > agent.path.length - 4.0:
                    continue
                if agent.corr_junction[max(0, int(left)) : int(right) + 1].any():
                    continue
                before = row[(row >= left - 6.0) & (row <= left)]
                after = row[(row >= right) & (row <= right + 6.0)]
                if not all(len(q) >= 3 and np.ptp(q) >= 1.75 for q in (before, after)):
                    continue
                # Reject a vehicle crossing the sightline and internal returns.
                inner = (np.abs(ps - station) < EGO_HALF_LENGTH + 0.50) & (lateral > -0.6) & (lateral < 4.6)
                if inner.any():
                    continue
                self.record(stamp, station, sign)

    def record(self, stamp, station, sign):
        for u in self.slots:
            if sign != u["side"] or abs(u["s"] - station) > 0.85:
                continue
            if stamp - u["last"] < 0.12:
                return
            if stamp - u["last"] > 0.60 and u["count"] < 3:
                u.update(count=0, s=station, first=stamp)
            u.update(s=0.75 * u["s"] + 0.25 * station, count=u["count"] + 1, last=stamp)
            return
        self.slots.append(dict(s=station, side=sign, count=1, first=stamp, last=stamp))

    def usable(self, now):
        return self.tight >= 3 and 0.0 <= now - self.tight_at <= 1.0

    def choose(self, now, s, rear_limit, free):
        valid = []
        if self.usable(now):
            for slot in self.slots:
                sc = slot["s"]
                if not (
                    slot["count"] >= 3
                    and slot["last"] - slot["first"] >= 0.25
                    and 0.0 <= now - slot["last"] < 25.0
                    and max(3.0, rear_limit) <= sc <= s - 3.0
                ):
                    continue
                dd = 2.7 * slot["side"]
                if free(sc, dd) and free(sc - 0.25, dd) and free(sc + 0.25, dd):
                    valid.append((sc, dd))
        return max(valid) if valid else None

    def status(self, agent, now, s, d, speed, cmd):
        bay = agent.bay
        stage = (
            bay.phase,
            getattr(bay.follower, "index", None),
            cmd.get("reverse", False),
            getattr(bay, "guard", None),
        )
        if self.phase == stage and now - self.last_trace < 1.0:
            return
        self.phase, self.last_trace = stage, now
        agent.trace.write(
            dict(
                ev="bay",
                t=round(now, 2),
                phase=stage[0],
                segment=stage[1],
                reverse=stage[2],
                reason=stage[3],
                speed=round(speed, 2),
                s=round(s, 2),
                d=round(d, 2),
                back=round(bay.s_ego - s, 2),
                goal_s=round(bay.s_bay, 2),
                goal_d=round(bay.d_bay, 2),
                why=getattr(agent, "why", None),
                fresh=bay._fresh_recovery_inputs(agent, now),
                busy=getattr(bay, "busy", None),
                confirmed_slots=sum(u["count"] >= 3 for u in self.slots),
            )
        )


def passing_occupied(agent, station, offset, ps, pd):
    """Keep static and moving obstacles in the measured passage, not row edges.

    In an asymmetric funnel a flanking wall may be less than one metre from
    the nominal route yet outside the swept width of the measured lane.
    The actual merge across that wall is checked separately by the planner.
    """
    max_off = 2.50 if getattr(agent, "_is_long_route", lambda: False)() else 0.70
    if len(ps) < 3 or not np.isfinite(offset) or abs(offset) > max_off:
        return True
    if not np.isfinite(ps).all() or not np.isfinite(pd).all():
        return True
    lane = np.abs(pd - offset) < EGO_HALF_WIDTH + 0.065
    if ((ps > station - 6.0) & (ps < station + 26.0) & lane).any():
        return True
    for track in agent.tracks:
        if not track.get("moving"):
            continue
        centre = np.asarray(track["center"])
        future = centre + np.arange(0.0, 3.1, 0.3)[:, None] * np.asarray(track["velocity"])
        ss, dd = agent.path.project(future, station - 16.0, station + 48.0)
        if ((ss > station - 7.0) & (ss < station + 29.0) & (np.abs(dd - offset) < 2.35)).any():
            return True
    return False
