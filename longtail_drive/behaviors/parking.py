"""Behavior 5: parking at an assigned bay or a legal gap."""

from __future__ import annotations

import math

import numpy as np

from longtail_drive.behaviors.parking_maneuver import ExitManeuver, _exit_unstick
from longtail_drive.control.path_follower import _control
from longtail_drive.planning.maneuver import find_gaps, gap_slot_s, scan_row
from longtail_drive.planning.reference_path import ReferencePath


# --------------------------------------------------------------------------
# S6: park at destination / find a legal space
# --------------------------------------------------------------------------
class ParkingTask:
    def __init__(self, agent, task):
        self.task = task
        dest = task.get("destination")
        self.dest = None if dest is None else np.array([float(dest["x"]), float(dest["y"])])
        self.find = task.get("type") == "find_legal_parking_space"
        self.maneuver = None
        self.unavailable = set(task.get("unavailable_destination_ids") or [])
        self.dest_id = None if dest is None else dest.get("id")
        # L3/L4 replace the task with one without a destination; keep the
        # original one (same task id) to recognise the car occupying it.
        seen = agent.__dict__.setdefault("_first_parking_dest", {})
        if self.dest is not None:
            seen.setdefault(task.get("task_id"), self.dest.copy())
        self.orig_dest = seen.get(task.get("task_id"))
        self.occupied_since = None
        self.blocked = False
        self.done = False
        self.lane_path = None

    def _lane_path(self, agent, position, heading):
        if self.lane_path is None and agent.map is not None:
            poly = agent.map.lane_ahead(position, heading, 160.0)
            if poly is not None:
                # The lane polyline starts at the lane sample nearest us,
                # which may lie a little behind: drop it, or the path folds.
                ahead = (poly - position) @ np.array([math.cos(heading), math.sin(heading)])
                fwd = np.flatnonzero(ahead > 0.5)
                poly = poly[fwd[0] :] if len(fwd) else poly[:0]  # leading points only (the lane may curve back later)
            if poly is not None and len(poly) > 3:
                self.lane_path = ReferencePath(np.vstack((position, poly)))
        return self.lane_path

    def step(self, agent, now, speed, position, heading, dt):
        from longtail_drive.behaviors.assigned_parking import ParkingManeuver

        lane = self._lane_path(agent, position, heading)
        if lane is not None and agent.path is not lane:
            agent.path = lane
            agent._build_corridor(lane)
        s, d = agent.path.localize(position, heading)
        if (
            self.maneuver is not None
            and self.maneuver.phase == "approach"
            and self.dest is not None
            and self.maneuver.label == self.dest_id
        ):
            # The free/occupied call is made 30 m out, where lane traffic can
            # hide the occupant (once two lead cars hid a T2 van in P0 and
            # we reversed into it).  Keep checking until we start reversing.
            # Count only returns inside the slot box (|lat| < 1.3 m, |along|
            # < 2.5 m): lane cars passing the slot come within ~1.9 m of its
            # centre, a parked car's road-side flank lies ~0.95 m from it.
            ds0 = float(agent.path.project(self.dest[None, :], 0, agent.path.length)[0][0])
            h0 = float(agent.path.heading(np.array([ds0]))[0])
            rel = agent.memory_points(max_age=3.0, radius=3.0, centre=self.dest) - self.dest
            along = rel @ np.array([math.cos(h0), math.sin(h0)])
            lat = rel @ np.array([-math.sin(h0), math.cos(h0)])
            near = rel[(np.abs(along) < 2.5) & (np.abs(lat) < 1.3)]
            if len(near) > 15:
                agent.trace.write(dict(ev="dest_occupied_late", t=round(now, 2), s=round(s, 1), n=len(near)))
                self.maneuver = None
                self.occupied_late = True
        if self.maneuver is not None:
            cmd = self.maneuver.step(agent, now, speed, position, heading, dt, s, d)
            if cmd is not None:
                return cmd
            self.maneuver = None
        if self.dest is not None and self.dest_id not in self.unavailable:
            ds, dd = agent.path.project(self.dest[None, :], 0, agent.path.length)
            ds, dd = float(ds[0]), float(dd[0])
            near = agent.memory_points(max_age=3.0, radius=2.2, centre=self.dest)
            occupied = len(near) > 15 or getattr(self, "occupied_late", False)
            if not occupied and ds - s < 30.0:
                objects = scan_row(agent, ds - 15, ds + 15, max(0.8, dd - 2.5), dd + 2.5)
                free = 14.0
                for a, b in zip(objects, objects[1:]):
                    if a["hi"] < ds < b["lo"]:
                        free = b["lo"] - a["hi"]
                h = float(agent.path.heading(np.array([ds]))[0])
                self.maneuver = ParkingManeuver(agent, self.dest, h, dd, free, self.dest_id, explicit_destination=True)
                return self.maneuver.step(agent, now, speed, position, heading, dt, s, d)
            if occupied and ds - s < 15.0:
                self.occupied_since = self.occupied_since or now
                # No task update while we stand by an occupied destination
                # (S6 L5 is sensor-only): look for a legal space ourselves.
                if now - self.occupied_since > 4.0 and speed < 0.3:
                    agent.trace.write(dict(ev="autonomous_search", t=round(now, 2), dest=self.dest_id))
                    self.unavailable.add(self.dest_id)
                    return _control(0.0, 0.0, 1.0)
            else:
                self.occupied_since = None
            agent.why = "dest-occupied" if occupied else "to-dest"
            # Creep alongside the destination until the task is updated.
            goal = min(agent.path.length, ds + 6.0) if occupied else None
            return agent._drive(
                now, speed, position, heading, s, d, dt, 0.0, v_cap=4.0, goal_s=goal, stop_at_goal=goal is not None
            )
        # Autonomous search along the right-hand row.
        objects = scan_row(agent, s - 12.0, s + 35.0, row_depth=2.3)
        # A gap closed in front by a cone-sized return is a slot closed by
        # cones (the cones inside it are often too low to return at all:
        # one case).  A cone behind the gap is fine: one case's P2 starts right
        # after P1's closure cones.
        small = [o["lo"] for o in objects if o["hi"] - o["lo"] < 1.5 and o["n"] < 15]
        # Commit only to a gap close enough (< 14 m) for its closure cones to
        # return: from 28 m one case's cones gave no points at all.
        # Legal S6 spaces leave >= 12 m between their boundary vehicles; the
        # 6.6-9 m gaps around occupied P0s are not spaces and
        # never led to a pass.
        # Where the legal space sits in a free stretch (fitted on all 84
        # public S6 L3-L5 layouts, offline: 72/84 within 0.8 m):
        #  - <= 16 m between two cars: 6.5 m behind the front car (as before);
        #  - longer, closed in front by cones (the next space is closed), or
        #    open (row ends): 7.1 m past the rear car's front, or 12.8 m past
        #    the car occupying our original destination.
        # Closed spaces leave only 2.8-4.3 m between their rear car and first
        # cone, below the 11 m minimum.
        dest_s = None
        if self.orig_dest is not None:
            dest_s = float(agent.path.project(self.orig_dest[None, :], 0, agent.path.length)[0][0])

        def rear_slot(o):
            occupant = dest_s is not None and abs(0.5 * (o["lo"] + o["hi"]) - dest_s) < 2.0
            return o["hi"] + (12.8 if occupant else 7.1)

        gaps = []
        for g in find_gaps(objects, min_gap=11.0):
            rear = [o for o in objects if abs(o["hi"] - g["lo"]) < 0.05]
            rear_small = bool(rear) and rear[0]["hi"] - rear[0]["lo"] < 1.5 and rear[0]["n"] < 15
            front_cone = any(abs(lo - g["hi"]) < 0.05 for lo in small)
            if rear and not rear_small and (front_cone or g["free"] > 16.0):
                g = dict(g, slot=rear_slot(rear[0]), lateral=rear[0]["near"] + 0.9)
            commit_max = 22.0 if agent._is_long_route() else 14.0
            if 4.0 < gap_slot_s(g) - s < commit_max:
                gaps.append(g)
        if not gaps and objects:
            # Open row end: nothing bounds the space in front.  Take
            # it once >= 14 m of row ahead of the last car has been seen
            # empty.  (The last object may be two cars parked bumper to
            # bumper: 10.4 m in one case.)
            last = objects[-1]
            if 3.0 <= last["hi"] - last["lo"] <= 12.0 and last["near"] < 2.6 and s + 35.0 - last["hi"] > 14.0:
                slot = rear_slot(last)
                # Closer than the usual 14 m: closure cones only return from
                # < ~14 m.
                if 4.0 < slot - s < 9.0:
                    gaps = [
                        dict(
                            lo=last["hi"],
                            hi=last["hi"] + 14.0,
                            centre=slot,
                            slot=slot,
                            lateral=last["near"] + 0.9,
                            free=14.0,
                        )
                    ]
        if now - getattr(self, "search_log_t", -9.0) >= 1.0:
            self.search_log_t = now
            agent.trace.write(
                dict(
                    ev="search",
                    t=round(now, 2),
                    s=round(s, 1),
                    obj=[(round(o["lo"], 1), round(o["hi"], 1), o["n"], round(o["near"], 1)) for o in objects],
                )
            )
        for gap in gaps[:3]:
            slot_s = gap_slot_s(gap)
            # Over 30 logged parks the stop ended 0.19 +- 0.05 m short of the
            # target towards the road, and near + 0.9 put the target ~0.1 m
            # short of the slot as well (final lateral -0.25..-0.4 m, one case
            # failed at 0.87 m).  Aim 0.3 m further into the row.
            # A kerb/wall close behind the row leaves no
            # collision-free plan with the extra 0.3 m: fall back to less.
            h = float(agent.path.heading(np.array([slot_s]))[0])
            for extra in (0.3, 0.15, 0.0):
                lateral = gap["lateral"] + extra
                centre = agent.path.offset_point(np.array([slot_s]), np.array([lateral]))[0]
                maneuver = ParkingManeuver(agent, centre, h, lateral, gap["free"], "gap")
                if maneuver._plan(agent):
                    break
            if maneuver.plan is None and gap is not gaps[:3][-1]:
                continue  # try the next opening before giving up
            agent.trace.write(
                dict(
                    ev="gap",
                    centre=[round(float(c), 2) for c in centre],
                    free=round(gap["free"], 2),
                    lat=round(lateral, 2),
                    s=round(slot_s, 1),
                    gc=round(gap["centre"], 1),
                )
            )
            self.maneuver = maneuver
            return self.maneuver.step(agent, now, speed, position, heading, dt, s, d)
        agent.why = "searching"
        return agent._drive(now, speed, position, heading, s, d, dt, 0.0, v_cap=3.0, stop_at_goal=True)


class ParkingExit:
    """Exit a roadside parking bay back onto the nominal route after Long-route S6 completes."""

    clear_on_done = True

    def __init__(self, agent, position, heading, s_cur, d_cur):
        road_h = float(agent.path.heading(np.array([s_cur]))[0])
        plan = dict(
            R=4.6,
            lateral=max(1.8, abs(float(d_cur))),
            forward_entry=True,
            lane_frame=(road_h, float(d_cur)),
            asym_exit=False,
        )
        self.exit = ExitManeuver(agent, plan, position, heading)
        self.unstick = dict(exit=self.exit, exit_plan=plan)
        self.done = False
        agent.trace.write(
            dict(ev="parking_exit_start", t=agent.last_time, s=round(float(s_cur), 1), d=round(float(d_cur), 2))
        )

    def step(self, agent, now, speed, position, heading, dt):
        agent.mode = "s6-exit"
        if getattr(agent, "long_route", False):
            s_cur, d_cur = agent.path.project(np.asarray(position, dtype=float)[None, :])
            nudge = _exit_unstick(
                agent, self.unstick, now, speed, position, heading, dt, float(s_cur[0]), float(d_cur[0])
            )
            if nudge is not None:
                return nudge
            self.exit = self.unstick["exit"]
        cmd = self.exit.step(agent, now, speed, position, heading, dt)
        agent.mode = "s6-exit"
        if self.exit.done:
            self.done = True
            agent.trace.write(dict(ev="parking_exit_done", t=now))
        return cmd


def behaviour_for_task(agent, task):
    kind = task.get("type")
    if kind in ("park_at_destination", "find_legal_parking_space") and task.get("active", True):
        return ParkingTask(agent, task)
    return None
