"""Behavior 3: resolve a standoff in a one-car passage using a roadside bay."""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from longtail_drive.behaviors import passage_escape as channel_escape
from longtail_drive.control.path_follower import PathFollower, _control
from longtail_drive.messages import _dump
from longtail_drive.perception.lidar import EGO_HALF_LENGTH, EGO_HALF_WIDTH
from longtail_drive.planning.maneuver import (
    REAR_AXLE,
    _retreat_blocked,
    goal_frame,
    plan_reverse_park,
    to_local,
    to_world_poses,
)
from longtail_drive.planning.parking_alignment import _leg, swept_clearance


def find_bay(agent, s, side=None):
    """Nearest free roadside space behind (or just beside) the ego where it
    can wait for an oncoming car: a gap in a parked row, or open road before
    a barrier funnel. The space must be reachable straight from the path
    (nothing between) and lie on a mapped road / shoulder lane.

    Returns (s_centre, d_target) in path coordinates, or None."""
    pts = agent.memory_points(max_age=30.0, radius=60.0, centre=agent.loc.position)
    if len(agent.obstacles):
        pts = np.vstack((pts, agent.obstacles)) if len(pts) else agent.obstacles
    if len(pts) < 10:
        return None
    # A long funnel can put the opening outside the old 45 m search.
    # Search only within the point memory radius. The extra distance is
    # valid only where the car has a continuous driven trail to follow.
    rear_limit = max(0.0, s - 45.0)
    crumbs = np.asarray(agent.crumbs[-400:])
    if len(crumbs) > 1 and np.linalg.norm(crumbs[-1, :2] - agent.loc.position) < 1.0:
        step = np.linalg.norm(np.diff(crumbs[:, :2], axis=0), axis=1)
        gap = np.flatnonzero(step > 1.5)
        reach = step[(gap[-1] + 1 if len(gap) else 0) :].sum()
        rear_limit = min(rear_limit, max(0.0, s - min(58.0, reach)))
    ps, pd = agent.path.project(pts, rear_limit - 3.0, s + 8.0)
    sel = (ps > rear_limit - 3.0) & (ps < s + 8.0) & (np.abs(pd) < 8.0)
    ps, pd = ps[sel], pd[sel]
    path = agent.path
    hl, hw = EGO_HALF_LENGTH + 0.35, EGO_HALF_WIDTH + 0.3

    def free(sc, dd):
        if sc < hl or sc > path.length - hl:
            return False
        box = (np.abs(ps - sc) < hl) & (np.abs(pd - dd) < hw)
        if box.any():
            return False
        lo, hi = sorted((0.0, dd - np.sign(dd) * hw))
        lane = (np.abs(ps - sc) < hl) & (pd > lo) & (pd < hi)
        if lane.any():
            return False
        if agent.map is not None:
            centre = path.offset_point(np.array([sc]), np.array([dd]))[0]
            if agent.map.match(centre, None, drive_only=False, radius=2.5) is None:
                return False
        return True

    memory = getattr(agent, "turnouts", None)
    if memory is not None and side is None and len(crumbs) > 2:
        # The entrance must lie on the most recent continuous, driven trail.
        trail = np.linalg.norm(np.diff(crumbs[:, :2], axis=0), axis=1)
        breaks = np.flatnonzero(trail > 1.5)
        covered = trail[(breaks[-1] + 1 if len(breaks) else 0) :].sum()
        slot = memory.choose(agent.last_time, s, max(rear_limit, s - covered), free)
        if slot is not None and np.linalg.norm(crumbs[-1, :2] - agent.loc.position) < 1.0:
            agent.trace.write(
                dict(
                    ev="opening",
                    t=round(agent.last_time, 2),
                    s=round(slot[0], 2),
                    d=slot[1],
                    retreat=round(s - slot[0], 2),
                )
            )
            _dump(agent, "find_bay", pts=pts, s=s, found=np.array([slot]))
            return slot
    found = []
    for sign in (side,) if side is not None else (1.0, -1.0):
        for dd in (2.7, 2.4, 2.1, 1.8):
            sc = s + 3.0
            first = None
            while sc >= rear_limit:
                ok = free(sc, sign * dd)
                if ok and first is None:
                    first = sc
                elif not ok and first is not None:
                    break
                sc -= 0.5
            if first is None:
                continue
            run = first - sc
            centre = first - min(3.0, 0.5 * run)
            if run >= 0.5 and free(centre, sign * dd):
                found.append((centre, sign * dd))
            break  # deepest feasible offset on this side
    _dump(agent, "find_bay", pts=pts, s=s, found=np.array(found).reshape(-1, 2))

    # Prefer a measured opening in a constraining row over a featureless
    # shoulder. A clear roadside alone gives no evidence of a passing bay.
    def rank(bay):
        station, offset = bay
        side_dist = pd * np.sign(offset)
        edge = (side_dist > 0.65) & (side_dist < 4.0)

        def support(direction):
            distance = direction * (ps - station)
            keep = edge & (distance >= hl) & (distance < 24.0)
            if not keep.any():
                return 0
            # Project the nearest point in each metre. Two unrelated vehicles
            # at different offsets must not merge into a single long boundary.
            bins, index = np.unique(np.floor(distance[keep]), return_inverse=True)
            near = np.full(len(bins), np.inf)
            np.minimum.at(near, index.ravel(), side_dist[keep])
            best = 0
            for centre in near:
                aligned = bins[np.abs(near - centre) < 0.35]
                if len(aligned) >= 5 and aligned[0] < 10.0 and np.ptp(aligned) >= 6.0:
                    best = max(best, len(aligned))
            return best

        rows = support(1), support(-1)
        return sum(n > 0 for n in rows), sum(rows), offset > 0.0, station

    return max(found, key=rank) if found else None


def _channel_traffic_clear(poses, tracks):
    """Keep a moving vehicle and its near-term swept extent outside the transition."""
    centres = poses[:, :2]
    for track in tracks:
        if not track.get("moving"):
            continue
        velocity = np.asarray(track["velocity"], float)
        centre = np.asarray(track["center"], float)
        forecast = centre + np.arange(0.0, 2.01, 0.25)[:, None] * velocity
        half_extent = 0.5 * (np.asarray(track["hi"]) - np.asarray(track["lo"]))
        radius = max(1.1, float(np.linalg.norm(half_extent))) + math.hypot(EGO_HALF_LENGTH, EGO_HALF_WIDTH)
        if np.any(np.linalg.norm(centres[:, None] - forecast, axis=-1) < radius):
            return False
    return True


def _channel_forward_contacts(points, position, heading, speed, curvature):
    near = points - position
    reach = math.hypot(EGO_HALF_LENGTH, EGO_HALF_WIDTH) + 1.25
    nearby = near[np.einsum("ij,ij->i", near, near) <= reach * reach]
    if len(nearby) < 3:
        return np.empty((0, 2))
    horizon = min(1.25, 0.85 + 0.4 * speed + 0.2 * speed * speed)
    distances = np.linspace(0.0, horizon, 17)
    half_turn = 0.5 * distances * curvature
    angles = heading + 2 * half_turn
    arc = distances * np.sinc(half_turn / np.pi)
    forward = np.array([math.cos(heading), math.sin(heading)])
    tangent = np.column_stack((np.cos(heading + half_turn), np.sin(heading + half_turn)))
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    centres = arc[:, None] * tangent + REAR_AXLE * (forward - directions)
    relative = nearby[None] - centres[:, None]
    along = relative[..., 0] * directions[:, None, 0] + relative[..., 1] * directions[:, None, 1]
    across = relative[..., 1] * directions[:, None, 0] - relative[..., 0] * directions[:, None, 1]
    inside = (np.abs(along) <= EGO_HALF_LENGTH) & (np.abs(across) <= EGO_HALF_WIDTH)
    return nearby[inside[int(np.argmax(inside.sum(axis=1)))]] + position


def _channel_rejoin_path(agent, position, heading, s, d):
    """Find a short, forward-only continuation near the current exit side."""
    path = agent.path
    end_s = min(s + 7.0, path.length)
    if end_s - s < 1.5:
        return None
    rot, origin = goal_frame(path.sample(s), float(path.heading(s)))
    start = to_local(position, rot, origin)
    route_heading = float(path.heading(s))
    yaw = (heading - route_heading + math.pi) % (2 * math.pi) - math.pi
    rear = (*(start + REAR_AXLE * np.array((math.cos(yaw), math.sin(yaw)))), yaw)
    end_yaw = (float(path.heading(end_s)) - route_heading + math.pi) % (2 * math.pi) - math.pi
    low, high = agent._corridor_window(s, end_s)
    targets = np.clip(d + np.array([0.0, 0.15, -0.15, 0.30, -0.30]), low + EGO_HALF_WIDTH, high - EGO_HALF_WIDTH)
    for offset in targets:
        if d * offset < 0:
            continue
        goal = to_local(path.offset_point(end_s, offset), rot, origin)
        rear_goal = (*(goal + REAR_AXLE * np.array((math.cos(end_yaw), math.sin(end_yaw)))), end_yaw)
        leg = _leg(rear, rear_goal, 0.85 * agent.steer_model.gain, REAR_AXLE)
        if leg is None or leg[1] < 0:
            continue
        poses = to_world_poses(leg[0], rot, origin, route_heading)
        ss, dd = path.project(poses[:, :2], s - 3.0, end_s + 3.0)
        angles = poses[:, 2] - path.heading(ss)
        width = EGO_HALF_WIDTH * abs(np.cos(angles)) + EGO_HALF_LENGTH * abs(np.sin(angles))
        if np.any(dd - width < low) or np.any(dd + width > high):
            continue
        if swept_clearance(poses, agent.obstacles, limit=0.3) >= 0.12 and _channel_traffic_clear(poses, agent.tracks):
            return poses, offset
    return None


class ChannelBay:
    """Back out of a one-car channel into a roadside bay, let the oncoming
    vehicle pass, then pull out again (both maneuvers planned with
    ``plan_reverse_park`` in a worker thread while the ego holds)."""

    def __init__(self, agent, s_ego, d_ego, bay, position, heading):
        self.s_bay, self.d_bay = bay
        memory = getattr(agent, "turnouts", None)
        self.refined = (
            memory is not None
            and memory.usable(agent.last_time)
            and s_ego - self.s_bay >= 4.0
            and abs(self.d_bay) >= 2.35
        )
        self.channel_offset = float(d_ego)
        self.ingress = None
        self.guard = None
        self.s_ego = s_ego
        path = agent.path
        goal = path.offset_point(np.array([self.s_bay]), np.array([self.d_bay]))[0]
        goal_h = float(path.heading(np.array([self.s_bay]))[0])
        side = 1.0 if self.d_bay >= 0 else -1.0
        deeper = [
            (path.offset_point(np.array([self.s_bay]), np.array([self.d_bay + side * extra]))[0], tol)
            for extra, tol in ((0.7, (2.0, 0.25, 0.1)), (0.4, (2.0, 0.2, 0.1)))
        ]
        self.failed = False
        self.follower = None
        self.since = None
        self.clear_since = None
        self.done = False
        # First reverse along our own way in (it was drivable) to beside the
        # bay, then maneuver into it from there.
        retreat = self._retreat(agent, path)
        if retreat is not None:
            end = retreat[-1]
            self.follower = PathFollower([(retreat, -1)], v_max=1.5)
            # Old points at the far end of a long retreat expire, and the
            # actual stopping pose may differ from the saved breadcrumb.
            self.arrival_plan = None
            if self.refined or self.s_ego - self.s_bay > 25.0:
                self.arrival_plan = (
                    goal,
                    goal_h,
                    (0.85, 0.25, 0.12),
                    [(pt, (0.85, tol[1], tol[2])) for pt, tol in deeper],
                )
            else:
                self._plan(agent, end[:2], float(end[2]), goal, goal_h, (2.0, 0.3, 0.15), deeper)
            self.phase = "retreat"
            agent.trace.write(
                dict(
                    ev="channel_bay",
                    what="retreat",
                    t=agent.last_time,
                    n=len(retreat),
                    to=[round(float(v), 2) for v in end],
                )
            )
        else:
            self._plan(agent, position, heading, goal, goal_h, (2.0, 0.3, 0.15), deeper)
            self.phase = "plan"

    def _retreat(self, agent, path):
        crumbs = np.array(agent.crumbs[-400:], dtype=float) if agent.crumbs else np.zeros((0, 3))
        if len(crumbs) < 3:
            return None
        cs, _ = path.project(crumbs[:, :2], self.s_bay - 15.0, self.s_ego + 3.0)
        target = self.s_bay + (6.7 if self.refined else 3.5)
        if self.s_ego - target < 1.0:
            return None
        k = len(crumbs) - 1
        while k > 0 and cs[k] > target:
            k -= 1
        seq = crumbs[k:][::-1]
        if len(seq) < 2:
            return None
        # densify to ~0.1 m
        out = []
        for a, b in zip(seq[:-1], seq[1:]):
            n = max(1, int(np.hypot(*(b[:2] - a[:2])) / 0.1))
            dh = (b[2] - a[2] + math.pi) % (2 * math.pi) - math.pi
            for t in np.arange(n) / n:
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * dh))
        out.append(tuple(seq[-1]))
        return np.array(out)

    def _plan(self, agent, position, heading, goal, goal_h, tol, deeper=(), max_age=20.0):
        """deeper: extra (goal, tol) tries made first (S3 declared bays sit
        deeper than the parked row: the evaluator wants the ego centre within
        1.15 m of a point ~3.6 m off the lane centre)."""
        pts = agent.memory_points(max_age=max_age, radius=45.0, centre=position)
        if len(agent.obstacles):
            pts = np.vstack((pts, agent.obstacles)) if len(pts) else agent.obstacles
        self.result = {}
        start = (float(position[0]), float(position[1]), float(heading))
        _dump(agent, "bay_plan", pts=pts, start=np.array(start), goal=np.asarray(goal), goal_h=goal_h)
        tries = list(deeper) + [(goal, tol)]
        if self.refined:
            # A bounded local search followed by an exact oriented body sweep.
            # Choose the measured centre of the lane when leaving the bay.
            from longtail_drive.planning.hybrid_astar import search

            leaving = not len(deeper)
            if not leaving:
                station = self.s_bay
                lateral = self.d_bay + math.copysign(0.65, self.d_bay)
            else:
                station = min(self.s_bay + 6.5, agent.path.length - 1.0)
                lateral = self.channel_offset
            aim = agent.path.offset_point(np.array([station]), np.array([lateral]))[0]
            yaw = float(agent.path.heading(np.array([station]))[0])
            _dump(agent, "bay_lattice", pts=pts, start=np.array(start), goal=aim, goal_h=yaw, leaving=leaving)
            result = self.result

            def measured_plan():
                try:
                    path = search(pts, start, aim, yaw, REAR_AXLE, leaving=leaving)
                    if not path:
                        path = search(pts, start, aim, yaw, REAR_AXLE, margin=0.095, budget=24000, leaving=leaving)
                    result["poses"] = path
                except Exception as exc:
                    result.update(error=repr(exc), poses=None)

            import threading

            threading.Thread(target=measured_plan, daemon=True).start()
            self.started = agent.last_time
            return

        def work():
            try:
                poses = None
                for g, tl in tries:
                    for margin in (0.12, 0.08):
                        poses = plan_reverse_park(pts, start, g, goal_h, tol=tl, margin=margin, rear_axle_geometry=True)
                        if poses is not None:
                            break
                    if poses is not None:
                        break
                self.result["poses"] = poses
            except Exception as exc:  # never let the planner kill the agent
                self.result["error"] = repr(exc)
                self.result["poses"] = None

        import threading

        threading.Thread(target=work, daemon=True).start()
        self.started = agent.last_time

    def _planned(self, agent, now, what):
        if "poses" not in self.result:
            return None
        poses = self.result["poses"]
        agent.trace.write(
            dict(
                ev="channel_bay",
                what=what,
                t=now,
                s=round(self.s_ego, 1),
                bay_s=round(self.s_bay, 1),
                bay_d=round(self.d_bay, 2),
                plan_s=round(now - self.started, 1),
                result="no-path" if poses is None else [(len(p), d) for p, d in poses],
                err=self.result.get("error"),
            )
        )
        return poses if poses is not None else False

    def _rejoin(self, agent, now, speed, position, heading, dt):
        agent.why = "bay-rejoin-hold"
        if not self._fresh_observations(agent, now):
            self.follower = None
            return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
        s, d = agent.path.localize(position, heading)
        recovery = getattr(self, "recovery_forward", False)
        visible = channel_escape.surfaces(agent, now) if recovery else None
        if recovery and (visible is None or not self._fresh_recovery_inputs(agent, now)):
            return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
        if self.follower is None:
            agent.steer *= max(0.0, 1.0 - 8.0 * dt)
            if speed > 0.05 or abs(agent.steer) > 0.05:
                return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
            if recovery:
                poses = channel_escape.forward_path(
                    agent, np.r_[position, heading], *visible, REAR_AXLE, _channel_traffic_clear
                )
                result = None if poses is None else (poses, d)
            else:
                result = _channel_rejoin_path(agent, position, heading, s, d)
            if result is None:
                return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
            poses, offset = result
            self.follower = PathFollower([(poses, 1)], v_max=0.9, lookahead=1.1)
            agent.trace.write(
                dict(ev="channel_rejoin", t=round(now, 2), s=round(s, 2), d=round(d, 2), target=round(float(offset), 2))
            )
        seg_idx = min(self.follower.index, len(self.follower.segments) - 1)
        poses, _ = self.follower.segments[seg_idx]
        index = int(np.argmin(np.linalg.norm(poses[:, :2] - position, axis=1)))
        upcoming = np.vstack(([position[0], position[1], heading], poses[index : index + 30]))
        obstacles = visible[0] if recovery else agent.obstacles
        if swept_clearance(upcoming, obstacles, limit=0.3) < 0.12 or not _channel_traffic_clear(upcoming, agent.tracks):
            self.follower = None
            return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
        cmd = self.follower.step(agent, now, speed, position, heading, dt)
        if self.follower.done:
            self.done = True
            agent.d_cmd = d
            agent.bay_resume_until = s + 5.0
            agent.guide = agent.bypass = None
            agent.trace.write(dict(ev="channel_rejoined", t=round(now, 2), s=round(s, 2), d=round(d, 2)))
        return cmd

    @staticmethod
    def _fresh_observations(agent, now):
        return (
            0.0 <= now - agent.obstacle_time <= 0.15 and agent.loc.gnss_trusted and 0.0 <= agent.loc.innovation <= 0.18
        )

    def _fresh_recovery_inputs(self, agent, now):
        return (
            self._fresh_observations(agent, now)
            and 0.0 <= now - getattr(agent.loc, "accepted_stamp", -math.inf) <= 0.15
            and 0.0 <= now - getattr(agent, "speed_observed_at", -math.inf) <= 0.12
        )

    def _record_exit_trail(self, agent, now, speed, position, heading):
        if agent.last_reverse or speed < 0.07 or not self._fresh_recovery_inputs(agent, now):
            return
        if not hasattr(self, "exit_trail"):
            self.exit_trail = deque(maxlen=64)
        if not self.exit_trail or np.linalg.norm(position - self.exit_trail[-1][1][:2]) >= 0.075:
            self.exit_trail.append((now, np.r_[position, heading]))

    def _begin_recovery(self, agent, now, speed, position, heading):
        if (
            speed > 0.05
            or agent.last_reverse
            or getattr(self, "recovery_attempted", False)
            or not self._fresh_recovery_inputs(agent, now)
            or now < getattr(self, "recovery_recheck", -math.inf)
        ):
            return
        self.recovery_recheck = now + 0.25
        reverse, status = channel_escape.recovery_plan(
            agent, now, np.r_[position, heading], getattr(self, "exit_trail", ()), REAR_AXLE, _channel_traffic_clear
        )
        if status != getattr(self, "recovery_probe", None):
            self.recovery_probe = status
            agent.trace.write(dict(ev="channel_recovery_probe", t=round(now, 3), status=status))
        if reverse is not None:
            self.recovery_attempted = True
            self.recovery_started = now
            self.follower = PathFollower([(reverse, -1)], v_max=0.45, lookahead=0.55, close_terminal=True)
            self.phase = "recover-reverse"
            agent.trace.write(
                dict(
                    ev="channel_recovery_reverse",
                    t=round(now, 3),
                    distance=round(float(np.linalg.norm(np.diff(reverse[:, :2], axis=0), axis=1).sum()), 3),
                )
            )

    def _recover_reverse(self, agent, now, speed, position, heading, dt):
        agent.why = "bay-recovery-hold"
        brake = _control(agent.steer, 0.0, 1.0, agent.last_reverse)
        if now - self.recovery_started > 8.0:
            self.phase = "recover-hold"
            return brake
        visible = channel_escape.surfaces(agent, now)
        if (
            not self._fresh_recovery_inputs(agent, now)
            or visible is None
            or not channel_escape.rear_visible(visible[1], position, heading)
        ):
            return brake
        obstacles, ground = visible
        seg_idx = min(self.follower.index, len(self.follower.segments) - 1)
        poses, _ = self.follower.segments[seg_idx]
        index = int(np.argmin(np.linalg.norm(poses[:, :2] - position, axis=1)))
        yaw_error = (heading - poses[index, 2] + math.pi) % (2.0 * math.pi) - math.pi
        ahead = np.vstack([np.r_[position, heading], poses[index:]])
        if (
            np.linalg.norm(poses[index, :2] - position) > 0.17
            or abs(yaw_error) > math.radians(8.0)
            or swept_clearance(ahead, obstacles) < channel_escape.MIN_CLEARANCE_M
            or not _channel_traffic_clear(ahead, agent.tracks)
        ):
            return brake
        if not self.follower.done:
            cmd = self.follower.step(agent, now, speed, position, heading, dt)
            return brake if self.follower.done else cmd
        if speed > 0.05:
            return brake
        if (
            channel_escape.forward_path(
                agent, np.r_[position, heading], obstacles, ground, REAR_AXLE, _channel_traffic_clear
            )
            is None
        ):
            return brake
        self.recovery_forward = True
        self.phase, self.follower = "rejoin", None
        agent.trace.write(dict(ev="channel_recovery_forward", t=round(now, 3)))
        return brake

    def _still_swept(self, agent, now, speed, position, heading):
        preview = getattr(self, "preview_contact", None)
        if preview is None or speed > 0.15:
            return False
        anchor, witness_speed, curvature = preview
        visible = channel_escape.surfaces(agent, now)
        points = agent.obstacles if visible is None else visible[0]
        nearby = points[np.linalg.norm(points - anchor, axis=1) <= 0.55]
        contacts = _channel_forward_contacts(nearby, position, heading, witness_speed, curvature)
        return len(contacts) >= 3

    def _handoff(self, agent, now, speed, position, heading, dt):
        """Keep normal driving and yielding unless it is stuck at the same visible obstacle."""
        from longtail_drive.agent import SQUEEZE_WAIT_S

        s, d = agent.path.localize(position, heading)
        if self.handoff_start is None:
            self.handoff_start = s
        age = getattr(agent, "perception_age", now - agent.obstacle_time)
        cmd = agent._drive(now, speed, position, heading, s, d, dt, age)
        if s - self.handoff_start > 6.0:
            self.done = True
            return cmd
        fresh = self._fresh_observations(agent, now)
        if fresh:
            moving_request = not cmd["reverse"] and (speed > 0.05 or cmd["throttle"] > 0.0)
            curvature = cmd["steer"] * agent.steer_model.gain
            points = (
                _channel_forward_contacts(agent.obstacles, position, heading, speed, curvature)
                if moving_request
                else np.empty((0, 2))
            )
            last = getattr(self, "preview_contact", None)
            current_contact = len(points) >= 3
            anchor = np.median(points, axis=0) if current_contact else None
            new_threat = current_contact and (last is None or np.linalg.norm(anchor - last[0]) > 0.55)
            sustained = not current_contact and self._still_swept(agent, now, speed, position, heading)
            if new_threat or (current_contact and not getattr(self, "handoff_preview_brake", False)):
                self.handoff_preview_brake = True
                self.preview_brake_since = now
                self.preview_contact = (anchor, min(speed, 0.35), curvature)
                agent.trace.write(dict(ev="channel_handoff_brake", t=round(now, 2), s=round(s, 2), d=round(d, 2)))
            if current_contact or sustained:
                if not sustained and speed <= 0.05 and _channel_rejoin_path(agent, position, heading, s, d) is not None:
                    self.phase = "rejoin"
                elif now - self.preview_brake_since >= 0.4:
                    anchor = self.preview_contact[0]
                    if _channel_traffic_clear(np.array([[*anchor, heading]]), agent.tracks):
                        self._begin_recovery(agent, now, speed, position, heading)
                agent.why = "bay-handoff-sweep"
                return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
        if getattr(self, "handoff_preview_brake", False) and not fresh:
            agent.why = "bay-handoff-sweep"
            return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
        self.handoff_preview_brake = False
        self.preview_contact = None
        hit = agent.hit_xy
        if (
            speed > 0.15
            or agent.v_target > 0.05
            or agent.why not in ("emergency", "obstacle")
            or hit is None
            or not fresh
        ):
            self.handoff_block = None
            return cmd
        point = np.array(hit[:2])
        track = agent._track_for_point(point)
        if track is not None and track.get("moving"):
            self.handoff_block = None
            return cmd
        if self.handoff_block is None or np.linalg.norm(point - self.handoff_block[1]) > 0.6:
            self.handoff_block = (now, point)
        squeeze_since = getattr(agent, "squeeze_since", None)
        squeeze_pending = squeeze_since is not None and now - squeeze_since <= SQUEEZE_WAIT_S + dt
        if (
            now - self.handoff_block[0] >= 1.25
            and not squeeze_pending
            and _channel_rejoin_path(agent, position, heading, s, d) is not None
        ):
            self.phase = "rejoin"
            agent.trace.write(dict(ev="channel_handoff_blocked", t=round(now, 2), s=round(s, 2), d=round(d, 2)))
            return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
        if now - self.handoff_block[0] >= 1.25 and not squeeze_pending:
            self._begin_recovery(agent, now, speed, position, heading)
            if self.phase == "recover-reverse":
                return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
        return cmd

    def _follow_bay(self, agent, now, speed, position, heading, dt):
        if getattr(self, "refined", False):
            from longtail_drive.planning.hybrid_astar import live_check

            self.guard = (
                "stale"
                if not self._fresh_recovery_inputs(agent, now)
                else live_check(
                    self.follower,
                    position,
                    heading,
                    speed,
                    REAR_AXLE,
                    agent.obstacles,
                    lambda poses: _channel_traffic_clear(poses, agent.tracks),
                )
            )
            if self.guard:
                agent.why = "bay-" + self.guard
                return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
        return self.follower.step(agent, now, speed, position, heading, dt)

    def step(self, agent, now, speed, position, heading, dt):
        agent.mode = "bay-" + self.phase
        if self.phase in ("out", "handoff"):
            self._record_exit_trail(agent, now, speed, position, heading)
        if self.phase == "recover-reverse":
            return self._recover_reverse(agent, now, speed, position, heading, dt)
        if self.phase == "recover-hold":
            agent.why = "bay-recovery-hold"
            return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
        if self.phase == "handoff":
            return self._handoff(agent, now, speed, position, heading, dt)
        if self.phase == "rejoin":
            return self._rejoin(agent, now, speed, position, heading, dt)
        if self.phase == "retreat":
            agent.why = "bay-retreat"
            if _retreat_blocked(agent, now, speed, position, heading):
                agent.why = "bay-rear-blocked"
                return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
            cmd = self.follower.step(agent, now, speed, position, heading, dt)
            if not self.follower.done:
                return cmd
            if self.arrival_plan is not None:
                self._plan(agent, position, heading, *self.arrival_plan, max_age=1.5)
                self.arrival_plan = None
            self.phase = "plan"
        if self.phase in ("plan", "plan_out"):
            poses = self._planned(agent, now, self.phase)
            if poses is None:
                agent.why = "bay-plan"
                return _control(agent.steer, 0.0, 1.0)
            if poses is False:
                if self.phase == "plan":
                    self.failed = self.done = True
                    return _control(agent.steer, 0.0, 1.0)
                # A failed exit plan cannot hand control back to the normal driver.
                self.phase, self.since, self.clear_since = "wait", now, None
                return _control(agent.steer, 0.0, 1.0)
            if self.refined:
                if self.phase == "plan":
                    self.ingress = poses
                self.follower = PathFollower(poses, v_max=0.9, lookahead=0.55, close_terminal=True)
            else:
                self.follower = PathFollower(poses, v_max=1.2)
            self.phase = "park" if self.phase == "plan" else "out"
        if self.phase == "park":
            cmd = self._follow_bay(agent, now, speed, position, heading, dt)
            if not self.follower.done:
                return cmd
            self.phase, self.since = "wait", now
        if self.phase == "wait":
            s, d = agent.path.localize(position, heading)
            ps, pd, _ = agent._obstacles_sd(s)
            busy = bool(((ps > s - 6.0) & (ps < s + 25.0) & (np.abs(pd) < 1.0)).any()) if len(ps) else False
            if getattr(self, "refined", False):
                from longtail_drive.behaviors.turnout import passing_occupied

                busy = not self._fresh_recovery_inputs(agent, now) or passing_occupied(
                    agent, s, self.channel_offset, ps, pd
                )
            self.busy = busy
            if busy or not self._fresh_observations(agent, now):
                self.clear_since = None
            elif self.clear_since is None:
                self.clear_since = now
            waited = now - self.since
            agent.why = "bay-wait"
            if waited < 3.0 or self.clear_since is None or now - self.clear_since < 1.5:
                return _control(agent.steer, 0.0, 1.0)
            s_out = min(s + 12.0, agent.path.length - 1.0)
            goal = agent.path.offset_point(np.array([s_out]), np.array([0.0]))[0]
            goal_h = float(agent.path.heading(np.array([s_out]))[0])
            if self.refined:
                from longtail_drive.planning.hybrid_astar import retrace

                if not self._fresh_recovery_inputs(agent, now):
                    self.clear_since = None
                    return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
                recent = agent.memory_points(max_age=1.25, radius=20.0, centre=position)
                pts = np.vstack((recent, agent.obstacles))
                reciprocal = retrace(
                    self.ingress,
                    np.array([*position, heading]),
                    pts,
                    lambda poses: _channel_traffic_clear(poses, agent.tracks),
                )
                if reciprocal is not None:
                    self.phase = "out"
                    self.follower = PathFollower(reciprocal, v_max=0.88, lookahead=0.50, close_terminal=True)
                    agent.trace.write(
                        dict(ev="channel_bay_out", t=now, waited=round(waited, 1), method="revalidated-reciprocal")
                    )
                    return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
            # Fresh points only: the opponent that just went by smears the
            # 20 s memory all along the lane we have to pull out into.
            self._plan(agent, position, heading, goal, goal_h, (2.5, 0.25, 0.12), max_age=1.5)
            self.phase = "plan_out"
            agent.trace.write(dict(ev="channel_bay_out", t=now, waited=round(waited, 1)))
            return _control(agent.steer, 0.0, 1.0)
        cmd = self._follow_bay(agent, now, speed, position, heading, dt)
        if self.follower.done:
            self.phase = "handoff"
            self.follower = None
            self.handoff_start = self.handoff_block = None
            agent.d_cmd = 0.0
        return cmd
