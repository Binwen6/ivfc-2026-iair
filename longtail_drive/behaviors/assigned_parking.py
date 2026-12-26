"""Reverse parking into an assigned bay."""

from __future__ import annotations

import math

import numpy as np

from longtail_drive.behaviors.parking_maneuver import _align_step
from longtail_drive.control.path_follower import PathFollower, _control
from longtail_drive.geometry import planar_rotation
from longtail_drive.perception.lidar import EGO_HALF_LENGTH, EGO_HALF_WIDTH
from longtail_drive.planning.maneuver import (
    REAR_AXLE,
    _footprint,
    goal_frame,
    scan_row,
    to_local,
    to_world_poses,
    two_arc,
)
from longtail_drive.planning.parking_alignment import (
    correction_path,
    feasible_terminal_shunt,
    footprint_aligned,
    path_clear,
    swept_clearance,
)


def plan_parallel(obstacles_local, D, slack, r_min):
    """Pick a collision-free (R, xf) for reverse parking. Obstacles in goal frame."""
    best = None
    for R in np.arange(max(r_min * 1.05, 2.8), 7.01, 0.25):
        for xf in np.linspace(-slack, slack, 9):
            start, poses = two_arc(R, D, xf)
            clearance = math.inf
            if len(obstacles_local):
                for cx, cy, th in poses[::3]:
                    fp = _footprint(cx, cy, th)
                    diff = obstacles_local[None, :, :] - fp[:, None, :]
                    clearance = min(clearance, float(np.sqrt((diff**2).sum(-1)).min()))
                    if clearance < 0.12:
                        break
            if clearance < 0.12:
                continue
            score = min(clearance, 0.6) * 10 - abs(xf) - 0.3 * R
            if best is None or score > best[0]:
                best = (score, R, xf, start, poses, clearance)
    return best


class ParkingManeuver:
    """Drive to the start pose ahead of a slot, then reverse in."""

    def __init__(self, agent, slot_centre_world, lane_heading, lateral, slot_free, label, explicit_destination=False):
        self.explicit_destination = explicit_destination
        self.label = label
        self.centre = np.asarray(slot_centre_world, float)
        self.heading = lane_heading
        self.lateral = lateral
        self.slack = max(0.0, 0.5 * slot_free - EGO_HALF_LENGTH - 0.3)
        self.phase = "approach"
        self.follower = None
        self.done = False
        self.parked_since = None
        self.plan = None
        self.start_s = None
        self.replans = 0
        self.align_t0 = None
        self.correction = None
        self.next_correction_t = 0.0
        self.partial_attempts = 0
        self.last_partial_error = math.inf
        self.partial_start_error = None
        self.mrm_alignment_attempted = False
        self.mrm_alignment_guard = np.empty((0, 2))
        self.mrm_alignment_origin = None
        self.mrm_uses_map = False
        self.shifted_terminal = False
        self.terminal_stop_samples = None
        self.terminal_wait_reason = None

    def _mapped_mrm_target(self, agent, heading, s, *, balance=False):
        """Fit the sensed gap target into one continuous, mapped shoulder."""
        road_map = getattr(agent, "map", None)
        if road_map is None or not math.isfinite(heading) or not math.isfinite(s):
            return self.centre
        try:
            station, lateral = agent.path.project(self.centre[None], s - 12.0, s + 12.0)
            s0, d0 = float(station[0]), float(lateral[0])
            if not math.isfinite(s0) or not math.isfinite(d0):
                return self.centre
            half_length = EGO_HALF_LENGTH + 0.25
            checks = s0 + np.array([-half_length, 0.0, half_length])
            if checks[0] < 0 or checks[-1] > agent.path.length:
                return self.centre
            headings = agent.path.heading(checks)
            positions = agent.path.sample(checks)
            heading_error = (heading - headings[1] + math.pi) % (2 * math.pi) - math.pi
            if abs(heading_error) > math.radians(15.0):
                return self.centre
            spans = [road_map.primary_shoulder(point, angle) for point, angle in zip(positions, headings)]
            if any(span is None for span in spans) or len({span[0] for span in spans}) != 1:
                return self.centre
            bounds = np.array([(inner, outer) for _, inner, outer in spans])
            if not np.isfinite(bounds).all() or (np.ptp(bounds, axis=0) > 0.15).any():
                return self.centre
            # Allow for small terminal yaw and localization error in the footprint.
            yaw = math.radians(3.0)
            half_span = EGO_HALF_WIDTH * math.cos(yaw) + EGO_HALF_LENGTH * math.sin(yaw) + 0.05
            lower, upper = bounds[:, 0].max() + half_span, bounds[:, 1].min() - half_span
            if lower > upper or (not balance and lower <= d0 <= upper):
                return self.centre
            # Prefer balanced wheel/body clearance only if the primary mapped
            # shoulder and the observed parking row agree within a small shift.
            corrected = float(np.clip(d0, lower, upper))
            middle = 0.5 * (lower + upper)
            if balance and abs(middle - d0) <= 0.35:
                corrected = float(middle)
            if abs(corrected - d0) < 0.03 and lower <= d0 <= upper:
                return self.centre
            if abs(corrected - d0) > 0.5 * EGO_HALF_WIDTH:
                return self.centre
            return agent.path.offset_point(np.array([s0]), np.array([corrected]))[0]
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return self.centre

    def _refit_mrm_target(self, agent, now, position, heading, station):
        """Refine the same bay from a stopped, nearby view of both parked cars."""
        if not callable(getattr(getattr(agent, "map", None), "primary_shoulder", None)):
            return self.centre
        target = self._mapped_mrm_target(agent, heading, station, balance=True)
        # Re-measure the two flanking faces. A distant, partially observed
        # separator can bias the earlier gap estimate in the longitudinal axis.
        s0, d0 = agent.path.project(target[None], station - 8.0, station + 8.0)
        s0, d0 = float(s0[0]), float(d0[0])
        if abs(math.atan2(math.sin(heading - self.heading), math.cos(heading - self.heading))) > math.radians(6.0):
            return self.centre
        row = scan_row(agent, s0 - 13.0, s0 + 13.0, d_min=max(1.2, d0 - 1.6), d_max=d0 + 1.25, row_depth=1.8)
        for a, b in zip(row, row[1:]):
            gap = b["lo"] - a["hi"]
            if not (6.6 <= gap <= 13.0 and a["hi"] < station < b["lo"]):
                continue
            if any(
                obj["n"] < 8 or not 2.0 <= obj["hi"] - obj["lo"] <= 6.5 or abs(obj["near"] + 0.9 - d0) > 0.55
                for obj in (a, b)
            ):
                continue
            centre = 0.5 * (a["hi"] + b["lo"])
            if not 0.08 < abs(centre - s0) <= 1.9:
                continue
            fitted = agent.path.offset_point(np.array([centre]), np.array([d0]))[0]
            yaw = float(agent.path.heading(centre)) - self.heading
            if abs(math.atan2(math.sin(yaw), math.cos(yaw))) > math.radians(2.0):
                continue
            checks = centre + np.array([-EGO_HALF_LENGTH, 0.0, EGO_HALF_LENGTH])
            if checks[0] < 0.0 or checks[-1] > agent.path.length:
                continue
            spans = [
                agent.map.primary_shoulder(p, h) for p, h in zip(agent.path.sample(checks), agent.path.heading(checks))
            ]
            if (
                any(
                    span is None or not span[1] + EGO_HALF_WIDTH + 0.10 <= d0 <= span[2] - EGO_HALF_WIDTH - 0.10
                    for span in spans
                )
                or len({span[0] for span in spans}) != 1
            ):
                continue
            # Only a target correction. The original curvature, swept-body
            # clearance and lane-side guard checks remain mandatory.
            pose = np.array([[*fitted, self.heading]])
            if not path_clear(pose, agent.obstacles):
                continue
            target = fitted
            break
        if target is not self.centre:
            rot, origin = goal_frame(self.centre, self.heading)
            shift_x, shift_y = to_local(target, rot, origin)
            reach = float(np.linalg.norm(position - target))
            agent.trace.write(
                dict(
                    ev="mrm_bay_refit",
                    t=round(now, 3),
                    reach_m=round(reach, 3),
                    dx=round(float(shift_x), 3),
                    dy=round(float(shift_y), 3),
                )
            )
        return target

    @staticmethod
    def _usable_terminal_observations(agent, now, position):
        return (
            0.0 <= now - agent.obstacle_time <= 0.15
            and agent.loc.gnss_trusted
            and 0.0 <= agent.loc.innovation <= 0.18
            and not any(
                track.get("moving") and np.linalg.norm(track["center"] - position) < 8.0 for track in agent.tracks
            )
        )

    def _cancel_shifted_terminal(self, now):
        self.shifted_terminal = False
        self.correction = None
        self.next_correction_t = now + 0.5

    def _align_destination(
        self, agent, now, speed, position, heading, dt, *, mrm=False, pose_reliable=False, station=None
    ):
        if self.shifted_terminal and not self._usable_terminal_observations(agent, now, position):
            self._cancel_shifted_terminal(now)
            return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
        if mrm and now - agent.obstacle_time > 0.20:
            if self.correction is None and speed <= 0.05:
                return None
            return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
        target = self.centre
        if mrm:
            if self.mrm_alignment_origin is None and speed <= 0.05:
                if pose_reliable and station is not None:
                    if (getattr(agent, "mrm_state", None) or {}).get(
                        "observed_stop"
                    ) and self._usable_terminal_observations(agent, now, position):
                        target = self._refit_mrm_target(agent, now, position, heading, station)
                    else:
                        target = self._mapped_mrm_target(agent, heading, station)
                self.mrm_alignment_origin = target
                self.mrm_uses_map = target is not self.centre
                if self.mrm_uses_map:
                    agent.trace.write(
                        dict(
                            ev="mrm_map_align",
                            t=round(now, 2),
                            shift_m=round(float(np.linalg.norm(target - self.centre)), 3),
                        )
                    )
            if self.mrm_uses_map and not pose_reliable:
                return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
            if self.mrm_alignment_origin is not None:
                target = self.mrm_alignment_origin
        rot, origin = goal_frame(target, self.heading)
        x, y = to_local(position, rot, origin)
        yaw = (heading - self.heading + math.pi) % (2 * math.pi) - math.pi
        if footprint_aligned(x, y, yaw):
            if speed <= 0.05:
                return None
            return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
        agent.mode = "park-align"
        agent.why = "destination offset %.2f %.2f" % (x, y)
        if self.correction is None:
            if speed > 0.05 or now < self.next_correction_t:
                return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
            if mrm and self.mrm_alignment_attempted:
                return None
            self.next_correction_t = now + (0.0 if mrm else 1.0)
            points = agent.memory_points(max_age=3.0, radius=14.0, centre=position)
            points = to_local(np.vstack((points, agent.obstacles)), rot, origin)
            allow_partial = not mrm and self.partial_attempts < 3 and abs(y) < self.last_partial_error - 0.06
            if mrm:
                self.mrm_alignment_attempted = True
                # Bound the additional sweep toward traffic relative to our current footprint.
                extent = EGO_HALF_LENGTH * abs(math.sin(yaw)) + EGO_HALF_WIDTH * abs(math.cos(yaw))
                guard_s = np.arange(x - 8.0, x + 8.0, 0.1)
                guard = np.column_stack((guard_s, np.full(len(guard_s), y - extent - 0.26)))
                self.mrm_alignment_guard = guard @ rot.T + origin
                points = np.vstack((points, guard))
            shorten_shunt = self.explicit_destination and not mrm and now - agent.obstacle_time <= 0.20
            curvature = 0.85 * agent.steer_model.gain
            legs = None
            if not legs:
                legs = correction_path(
                    (x, y, yaw), points, curvature, REAR_AXLE, allow_partial, shorten_shunt=shorten_shunt
                )
            if (
                not legs
                and self.explicit_destination
                and not mrm
                and not path_clear(np.zeros((1, 3)), to_local(agent.obstacles, rot, origin))
                and self._usable_terminal_observations(agent, now, position)
            ):
                legs = feasible_terminal_shunt((x, y, yaw), points, 0.85 * agent.steer_model.gain, REAR_AXLE)
                if legs:
                    self.shifted_terminal = True
                    agent.trace.write(
                        dict(ev="park_terminal_shunt", t=round(now, 3), shift_m=round(float(legs[-1][0][-1, 0]), 3))
                    )
            if not legs:
                return None if mrm else _control(agent.steer, 0.0, 1.0)
            segments = [(to_world_poses(poses, rot, origin, self.heading), direction) for poses, direction in legs]
            self.partial_start_error = abs(y) if abs(legs[-1][0][-1, 1]) > 0.01 else None
            self.correction = PathFollower(segments, v_max=0.55, lookahead=0.65, close_terminal=self.shifted_terminal)
            agent.trace.write(
                dict(
                    ev="park_correct", x=round(x, 2), y=round(y, 2), yaw=round(math.degrees(yaw), 2), legs=len(segments)
                )
            )
        follower = self.correction
        if follower.index < len(follower.segments):
            poses, _ = follower.segments[follower.index]
            k = int(np.argmin(np.linalg.norm(poses[:, :2] - position, axis=1)))
            ahead = np.vstack(([position[0], position[1], heading], poses[k : k + 15]))
            obstacles = np.vstack((agent.obstacles, self.mrm_alignment_guard)) if mrm else agent.obstacles
            if not path_clear(ahead, obstacles):
                self._cancel_shifted_terminal(now)
                return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
        cmd = follower.step(agent, now, speed, position, heading, dt)
        if follower.done:
            if self.partial_start_error is not None:
                self.partial_attempts += 1
                self.last_partial_error = self.partial_start_error
            self.correction = None
            self.shifted_terminal = False
        return cmd

    def _confirm_terminal_footprint(self, agent, now, speed, heading):
        """Require stationary, coherent raw fixes before treating a fitted endpoint as parked."""
        from longtail_drive.messages import newest

        samples = [newest(agent.request, name) for name in ("speed", "gps", "imu")]
        if (
            any(sample is None or not 0.0 <= now - float(sample["timestamp"]) <= 0.15 for sample in samples)
            or not agent.loc.gnss_trusted
        ):
            self.terminal_stop_samples = None
            return "pending fresh terminal sensors"
        speed_data, gps, imu = (np.asarray(sample["data"], dtype=float).reshape(-1) for sample in samples)
        if (
            not speed_data.size
            or not 0.0 <= speed_data[0] <= 0.05
            or speed > 0.05
            or gps.size < 2
            or imu.size < 7
            or not np.isfinite(gps[:2]).all()
            or not np.isfinite(imu[6])
            or not 0.0 <= now - agent.loc.accepted_stamp <= 0.15
        ):
            self.terminal_stop_samples = None
            return "pending stationary terminal fix"
        raw_heading = agent.loc._compass_heading(imu)
        delta = (raw_heading - heading + math.pi) % (2 * math.pi) - math.pi
        raw_origin = agent.loc.geo.position(*gps[:2]) - planar_rotation(raw_heading) @ agent.loc.gps_offset
        rot, origin = goal_frame(self.centre, self.heading)
        raw_x, raw_y = to_local(raw_origin, rot, origin)
        raw_yaw = (raw_heading - self.heading + math.pi) % (2 * math.pi) - math.pi
        if abs(delta) > math.radians(2.5) or not footprint_aligned(raw_x, raw_y, raw_yaw):
            self.terminal_stop_samples = None
            return "terminal footprint not corroborated"
        stamp = min(float(sample["timestamp"]) for sample in samples)
        if self.terminal_stop_samples is None or not 0.0 <= stamp - self.terminal_stop_samples[1] <= 0.15:
            self.terminal_stop_samples = (stamp, stamp)
        start, _ = self.terminal_stop_samples
        self.terminal_stop_samples = (start, stamp)
        return None if stamp - start >= 0.30 - 1e-8 else "confirming terminal standstill"

    def _plan(self, agent):
        rot, origin = goal_frame(self.centre, self.heading)
        r_min = 1.0 / max(agent.steer_model.gain * 0.95, 1e-3)
        # 10 s of memory keeps parked cars seen earlier, but also the smear
        # of a vehicle that just drove past through the slot area (one case:
        # no plan at all, ego drove on to the route end).  If nothing fits,
        # retry with only what was seen in the last 2 s.
        for max_age in (10.0, 2.0):
            obstacles = to_local(agent.memory_points(max_age=max_age, radius=25.0, centre=self.centre), rot, origin)
            near = (np.abs(obstacles[:, 0]) < 16) & (obstacles[:, 1] > -self.lateral - 3.0) & (obstacles[:, 1] < 3.0)
            obstacles = obstacles[near]
            best = plan_parallel(obstacles[::2], self.lateral, self.slack, r_min)
            if best is not None:
                break
        if best is None:
            return False
        _, R, xf, start, poses, clearance = best
        self.plan = dict(
            R=R, xf=xf, start_local=start, poses=to_world_poses(poses, rot, origin, self.heading), clearance=clearance
        )
        start_world = np.asarray(start) @ rot.T + origin
        s0, _ = agent.path.project(start_world[None, :], 0, agent.path.length)
        self.start_s = float(s0[0])
        agent.trace.write(
            dict(
                ev="park_plan",
                label=self.label,
                R=round(R, 2),
                xf=round(xf, 2),
                clr=round(clearance, 2),
                start_s=round(self.start_s, 1),
                D=round(self.lateral, 2),
            )
        )
        return True

    def _space_taken(self, agent, now):
        """Is something standing where the car is going to end up?

        The space was judged from many metres away and other traffic keeps
        moving: it may have been taken since."""
        if self.plan is None or not 0.0 <= now - agent.obstacle_time <= 0.25 or not len(agent.obstacles):
            return False
        x, y, h = np.asarray(self.plan["poses"], dtype=float)[-1][:3]
        rel = agent.obstacles - np.array([x, y])
        along = rel @ np.array([math.cos(h), math.sin(h)])
        lat = rel @ np.array([-math.sin(h), math.cos(h)])
        return (
            int(np.count_nonzero((np.abs(along) < EGO_HALF_LENGTH - 0.30) & (np.abs(lat) < EGO_HALF_WIDTH - 0.30))) >= 6
        )

    def _way_blocked(self, agent, now, position, s):
        """Does anything stand on the next metre of the path being driven?

        Parked neighbours may be as near as planned; other traffic in the lane
        gets more room."""
        if not 0.0 <= now - agent.obstacle_time <= 0.25 or not len(agent.obstacles):
            return False
        index = self.follower.index
        if index >= len(self.follower.segments):
            return False
        near = agent.obstacles[np.linalg.norm(agent.obstacles - position, axis=1) < 7.0]
        if len(near) < 3:
            return False
        poses = self.follower.segments[index][0]
        k = int(np.argmin(np.linalg.norm(poses[:, :2] - position, axis=1)))
        ahead = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(poses[k:, :2], axis=0), axis=1))]
        upcoming = poses[k:][ahead <= 1.1][::3]
        if not len(upcoming):
            return False
        in_lane = agent.path.project(near, s - 9.0, s + 9.0)[1] < 1.2
        for points, room in ((near[in_lane], 0.20), (near[~in_lane], 0.04)):
            if len(points) < 3:
                continue
            gap = swept_clearance(upcoming, points, limit=0.25)
            # Moving away from something that is already close is fine.
            if gap < room and gap < swept_clearance(poses[k : k + 1], points, limit=0.25) - 0.01:
                return True
        return False

    def step(self, agent, now, speed, position, heading, dt, s, d, *, mrm_pose_reliable=False, mrm_approach_cap=None):
        watch = getattr(agent, "long_route", False) and self.label != "mrm"
        if self.phase == "approach":
            if watch and self._space_taken(agent, now):
                if getattr(self, "taken_since", None) is None:
                    self.taken_since = now
                if now - self.taken_since > 1.0:
                    agent.trace.write(
                        dict(ev="park_taken", t=round(now, 2), s=round(float(s), 1), label=str(self.label))
                    )
                    return None
            else:
                self.taken_since = None
            if self.plan is None and not self._plan(agent):
                agent.why = "no-park-plan"
                return None
            remaining = self.start_s - s
            if remaining > 0.25 or speed > 0.05:
                agent.mode = "park-approach"
                v_cap = 3.0 if mrm_approach_cap is None else min(3.0, mrm_approach_cap)
                return agent._drive(
                    now,
                    speed,
                    position,
                    heading,
                    s,
                    d,
                    dt,
                    0.0,
                    v_cap=v_cap,
                    goal_s=self.start_s + 0.05,
                    stop_at_goal=True,
                )
            if getattr(self, "taken_since", None) is not None:
                agent.mode, agent.why = "park-approach", "park-taken"
                return _control(agent.steer, 0.0, 1.0, False)
            # Replan once from the actual stop pose.
            self.follower = PathFollower([(self.plan["poses"], -1)])
            self.phase = "reverse"
        if self.phase == "return":
            # Back to the lane the way we came, then look for the next space.
            agent.mode, agent.why = "park-forward", "park-return"
            if self._way_blocked(agent, now, position, s):
                return _control(agent.steer, 0.0, 1.0, False)
            cmd = self.follower.step(agent, now, speed, position, heading, dt)
            if not self.follower.done:
                return cmd
            agent.trace.write(dict(ev="park_returned", t=round(now, 2), s=round(float(s), 1)))
            return None
        if self.phase == "reverse":
            agent.mode = "park-reverse"
            if watch:
                if self._space_taken(agent, now) or self._way_blocked(agent, now, position, s):
                    self.blocked_at = now
                if now - getattr(self, "blocked_at", -math.inf) < 0.5:
                    if getattr(self, "held_since", None) is None:
                        self.held_since = now
                        agent.trace.write(
                            dict(ev="park_hold", t=round(now, 2), s=round(float(s), 1), d=round(float(d), 2))
                        )
                    if now - self.held_since > 3.0 and speed < 0.05:
                        driven = self.follower.segments[0][0]
                        k = int(np.argmin(np.linalg.norm(driven[:, :2] - position, axis=1)))
                        if k < 4:
                            agent.trace.write(
                                dict(ev="park_taken", t=round(now, 2), s=round(float(s), 1), label=str(self.label))
                            )
                            return None
                        else:
                            agent.trace.write(dict(ev="park_return", t=round(now, 2), s=round(float(s), 1), k=k))
                            self.follower = PathFollower([(driven[: k + 1][::-1], 1)], lookahead=1.05)
                            self.phase = "return"
                    agent.why = "park-hold"
                    return _control(agent.steer, 0.0, 1.0, True)
                self.held_since = None
            cmd = self.follower.step(agent, now, speed, position, heading, dt)
            if self.follower.done:
                self.phase = "align"
                self.align_t0 = now
            else:
                return cmd
        if self.phase == "align":
            if self.label == "gap":
                cmd = self._align(agent, now, speed, position, heading, dt, s)
            else:
                cmd = self._align_destination(
                    agent,
                    now,
                    speed,
                    position,
                    heading,
                    dt,
                    mrm=self.label == "mrm",
                    pose_reliable=mrm_pose_reliable,
                    station=s,
                )
            if cmd is not None:
                self.terminal_stop_samples = None
                self.terminal_wait_reason = None
                return cmd
            if self.explicit_destination and self.label != "mrm":
                reason = self._confirm_terminal_footprint(agent, now, speed, heading)
                if reason is not None:
                    if reason != self.terminal_wait_reason:
                        agent.trace.write(dict(ev="park_terminal_confirm_wait", t=round(now, 3), reason=reason))
                    self.terminal_wait_reason = reason
                    agent.mode, agent.why = "park-align", reason
                    return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
                self.terminal_wait_reason = None
                agent.trace.write(dict(ev="park_terminal_confirmed", t=round(now, 3), label=self.label))
            self.phase = "hold"
        agent.mode = "parked"
        agent.why = "parked"
        self.done = True
        if self.parked_since is None and speed < 0.1:
            self.parked_since = now
        return _control(0.0, 0.0, 1.0)


ParkingManeuver._align = _align_step
ParkingManeuver.align_target = None
