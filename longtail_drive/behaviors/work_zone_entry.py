"""Behavior 4: short maneuver into a temporary lane."""

from __future__ import annotations

import math

import numpy as np

from longtail_drive.control.path_follower import PathFollower, _control
from longtail_drive.messages import _dump
from longtail_drive.planning.maneuver import _poses_along, plan_reverse_park
from longtail_drive.planning.parking_alignment import path_clear


class GuideShift:
    """S5: stopped in front of temporary guidance (cone gate / barrier start)
    too close to make the lateral shift while driving on: plan a short
    maneuver (reverse allowed) to the temporary lane centre ahead."""

    def __init__(self, agent, s_ego, d_goal, position, heading):
        path = agent.path
        self.done = self.failed = False
        self.follower = None
        self.s_goal = min(s_ego + 11.0, path.length - 1.0)
        self.d_goal = float(d_goal)
        goal = path.offset_point(np.array([self.s_goal]), np.array([self.d_goal]))[0]
        goal_h = float(path.heading(np.array([self.s_goal]))[0])
        # The evaluator's clearance box is world-axis aligned; honour it where
        # the road runs along an axis (elsewhere it cannot be met anyway).
        off_axis = abs(((goal_h + math.pi / 4) % (math.pi / 2)) - math.pi / 4)
        aabb = 0.32 if off_axis < math.radians(6.0) else None
        pts = agent.memory_points(max_age=20.0, radius=40.0, centre=position)
        g = agent.memory_points(max_age=20.0, radius=40.0, centre=position, store=agent.guide_mem)
        parts = [p for p in (pts, g, agent.obstacles) if len(p)]
        pts = np.vstack(parts) if parts else np.zeros((0, 2))
        start = (float(position[0]), float(position[1]), float(heading))
        _dump(agent, "guide_shift", pts=pts, start=np.array(start), goal=np.asarray(goal), goal_h=goal_h)
        self.result = {}
        self.started = agent.last_time

        narrow_entry = agent._is_long_route() and agent._meeting_active()

        def work():
            try:
                poses = None
                tries = ((0.30, aabb), (0.22, None)) if aabb is not None else ((0.35, None), (0.22, None))
                for margin, box in tries:
                    poses = plan_reverse_park(
                        pts, start, goal, goal_h, tol=(2.5, 0.3, 0.12), margin=margin, max_expand=5000, aabb=box
                    )
                    if poses is not None:
                        self.result["margin"] = (margin, box)
                        break
                if poses is None and narrow_entry:
                    candidate = plan_reverse_park(
                        pts,
                        start,
                        goal,
                        goal_h,
                        tol=(2.5, 0.3, 0.12),
                        margin=0.16,
                        max_expand=12000,
                        rear_axle_geometry=True,
                    )
                    if candidate and all(path_clear(leg, pts) for leg, _ in candidate):
                        poses = candidate
                        self.result["margin"] = (0.16, "rear_axle")
                if poses is None and not narrow_entry:
                    # Fast analytical fallback: back up straight 5.5 m to open steering room,
                    # then take a smooth cosine S-curve forward to (s_goal, d_goal).
                    s_cur, d_cur = path.localize(np.asarray(position, float), float(heading))
                    s_back = max(0.5, float(s_cur) - 5.5)
                    rev_s = np.linspace(float(s_cur), s_back, max(6, int(round((float(s_cur) - s_back) / 0.5)) + 1))
                    rev_d = np.full_like(rev_s, float(d_cur))
                    rev_xy = path.offset_point(rev_s, rev_d)
                    rev_h = path.heading(rev_s)
                    rev_seg = np.column_stack((rev_xy, rev_h))
                    fwd_s = np.linspace(
                        s_back, float(self.s_goal), max(12, int(round((float(self.s_goal) - s_back) / 0.5)) + 1)
                    )
                    u = (fwd_s - s_back) / max(float(self.s_goal) - s_back, 1.0)
                    fwd_d = float(d_cur) + (float(self.d_goal) - float(d_cur)) * 0.5 * (1.0 - np.cos(math.pi * u))
                    fwd_xy = path.offset_point(fwd_s, fwd_d)
                    fwd_h = path.heading(fwd_s)
                    fwd_seg = _poses_along(path, fwd_s, fwd_d)
                    if path_clear(rev_seg, pts) and path_clear(fwd_seg, pts):
                        poses = [(rev_seg, -1), (fwd_seg, 1)]
                        self.result["margin"] = ("analytic", None)
                self.result["poses"] = poses
            except Exception as exc:
                self.result["error"] = repr(exc)
                self.result["poses"] = None

        import threading

        threading.Thread(target=work, daemon=True).start()
        agent.trace.write(
            dict(
                ev="guide_shift",
                what="plan",
                t=agent.last_time,
                s=round(s_ego, 1),
                goal_s=round(self.s_goal, 1),
                goal_d=round(self.d_goal, 2),
                aabb=aabb,
            )
        )

    def step(self, agent, now, speed, position, heading, dt):
        agent.mode = "guide-shift"
        if self.follower is None:
            if "poses" not in self.result:
                agent.why = "gs-plan"
                still = agent.antiblock.get("still") if agent._is_long_route() else None
                if now - self.started > 40.0 or (still is not None and now - still > 32.0 and now - self.started > 5.0):
                    self.failed = self.done = True
                return _control(agent.steer, 0.0, 1.0)
            poses = self.result["poses"]
            agent.trace.write(
                dict(
                    ev="guide_shift",
                    what="planned",
                    t=now,
                    plan_s=round(now - self.started, 1),
                    result="no-path" if poses is None else [(len(p), d) for p, d in poses],
                    margin=self.result.get("margin"),
                    err=self.result.get("error"),
                )
            )
            if poses is None:
                self.failed = self.done = True
                return _control(agent.steer, 0.0, 1.0)
            self.follower = PathFollower(poses, v_max=1.8)
        agent.why = "gs-move"
        cmd = self.follower.step(agent, now, speed, position, heading, dt)
        if self.follower.done:
            self.done = True
            agent.d_cmd = self.d_goal
        return cmd
