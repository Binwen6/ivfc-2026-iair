"""Bay entry and exit maneuvers shared by parking and fault pull-over."""

from __future__ import annotations

import math

import numpy as np

from longtail_drive.control.path_follower import FaultReverseFollower, ForwardParkFollower, PathFollower, _control
from longtail_drive.geometry import planar_rotation
from longtail_drive.perception.lidar import EGO_HALF_LENGTH, EGO_HALF_WIDTH
from longtail_drive.planning.maneuver import (
    REAR_AXLE,
    find_gaps,
    gap_slot_s,
    goal_frame,
    plan_forward_parallel,
    plan_parallel,
    scan_row,
    to_local,
    to_world_poses,
    two_arc_forward,
)
from longtail_drive.planning.parking_alignment import (
    bay_correction,
    correction_path,
    feasible_terminal_shunt,
    footprint_aligned,
    path_clear,
    swept_clearance,
)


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
        self.d_start = 0.0
        self.replans = 0
        self.align_t0 = None
        self.correction = None
        self.next_correction_t = 0.0
        self.partial_attempts = 0
        self.last_partial_error = math.inf
        self.partial_start_error = None
        self.mrm_alignment_attempted = False
        self.alignment_interrupted = False
        self.alignment_retries = 0
        self.mrm_alignment_guard = np.empty((0, 2))
        self.mrm_alignment_origin = None
        self.mrm_uses_map = False
        self.shifted_terminal = False
        self.terminal_stop_samples = None
        self.terminal_wait_reason = None

    def _bay_lane_target(self, agent):
        """The sensed bay centre moved onto the centre line of the mapped outer lane.

        The bays fill that lane. The sensed centre comes from the near faces
        of the parked cars and lies up to 0.3 m too far out."""
        try:
            station, lateral = agent.path.project(self.centre[None])
            checks = float(station[0]) + np.array([-3.0, 0.0, 3.0])
            if checks[0] < 0.0 or checks[-1] > agent.path.length:
                return self.centre
            spans = [
                agent.map.corridor(point, float(angle))
                for point, angle in zip(agent.path.sample(checks), agent.path.heading(checks))
            ]
            if any(span is None or span[3] for span in spans):
                return self.centre
            middles = np.array([span[1] - 0.5 * span[2] for span in spans])
            middle = float(np.median(middles))
            if np.ptp(middles) > 0.15 or middle < 2.6 or abs(middle - float(lateral[0])) > 0.45:
                return self.centre
            return agent.path.offset_point(station[:1], np.array([middle]))[0]
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return self.centre

    def live_bay(self, agent, now, position, heading, pose_ok=True):
        """Offset to the bay centre, measured from the parked cars around us.

        The end faces of the cars before and behind are seen square-on, so the
        middle of a face is the centre line of the row whatever the position
        estimate has drifted to while the satellite fix is frozen. With a
        sound fix the mapped lane centre stays the lateral reference."""
        self.live_note = dict(
            age=round(now - agent.obstacle_time, 2),
            off=bool(getattr(agent, "lidar_disabled", False)),
            why=getattr(agent, "lidar_interference_reason", None),
        )
        if not 0.0 <= now - agent.obstacle_time <= 0.15 or getattr(agent, "lidar_disabled", False):
            return None
        rot, origin = goal_frame(position, self.heading)
        faces = {}
        if len(agent.obstacles):
            rel = to_local(agent.obstacles, rot, origin)
            for sign in (1, -1):
                along = rel[:, 0] * sign
                keep = (along > EGO_HALF_LENGTH - 0.1) & (along < EGO_HALF_LENGTH + 6.0) & (np.abs(rel[:, 1]) < 1.9)
                self.live_note[sign] = int(np.count_nonzero(keep))
                if np.count_nonzero(keep) < 12:
                    continue
                # The end face crosses our own line; a fence beside the bay
                # does not, and is separated from the face by a gap.
                front = np.sort(along[keep & (np.abs(rel[:, 1]) < 0.7)])
                if len(front) < 8:
                    continue
                near = float(front[4])
                side = np.sort(rel[keep & (along < near + 0.6) & (along > near - 0.3), 1])
                core = int(np.argmin(np.abs(side)))
                cuts = np.flatnonzero(np.diff(side) > 0.25)
                left, right = cuts[cuts < core], cuts[cuts >= core]
                side = side[(left[-1] + 1 if len(left) else 0) : (right[0] + 1 if len(right) else len(side))]
                lo, hi = (float(v) for v in np.percentile(side, (2, 98)))
                self.live_note[sign] = [self.live_note[sign], len(side), round(near, 2), round(lo, 2), round(hi, 2)]
                if len(side) >= 8 and 1.3 <= hi - lo <= 2.2:
                    faces[sign] = near, 0.5 * (lo + hi), hi - lo
        if not faces:
            return None
        mids = [face[1] for face in faces.values()]
        if max(mids) - min(mids) > 0.3:
            return None
        x, y = 0.0, float(np.mean(mids))
        if len(faces) == 2:
            if not 6.6 <= faces[1][0] + faces[-1][0] <= 13.0:
                return None
            x = 0.5 * (faces[1][0] - faces[-1][0])
        sensed = y
        if pose_ok:
            if getattr(self, "lane_target", None) is None:
                self.lane_target = self._bay_lane_target(agent)
            mapped = float(to_local(self.lane_target, rot, origin)[1])
            if self.lane_target is not self.centre and abs(mapped - y) <= 0.45:
                y = mapped
        if abs(y) > 0.8:
            return None
        yaw = math.remainder(heading - self.heading, 2.0 * math.pi)
        return dict(
            x=x,
            y=y,
            sensed=sensed,
            yaw=yaw,
            faces={k: [round(v, 2) for v in f] for k, f in faces.items()},
            over=abs(y) + EGO_HALF_LENGTH * abs(math.sin(yaw)),
            aim=np.asarray(position, float)[:2] + rot @ np.array([x, y]),
        )

    def realign(self, agent, now, position, heading, live=None):
        """Correct the pose in the bay once more when the fault does not clear."""
        if self.phase != "hold" or not self.plan or self.mrm_uses_map:
            return False
        self.live_target = None
        if live is not None and (live["over"] > 0.07 or abs(live["x"]) > 1.2):
            self.live_target = live["aim"]
        if getattr(self, "lane_target", None) is None:
            self.lane_target = self._bay_lane_target(agent)
        aim = self.centre if getattr(self, "prefer_sensed", False) else getattr(self, "lane_target", None)
        if aim is not None and self.live_target is None:
            x, y = to_local(position, *goal_frame(aim, self.heading))
            yaw = math.remainder(heading - self.heading, 2.0 * math.pi)
            if abs(x) <= 1.2 and abs(y) + EGO_HALF_LENGTH * abs(math.sin(yaw)) <= 0.07:
                # That aim was reached and is not the bay: use the other one.
                self.prefer_sensed = not getattr(self, "prefer_sensed", False)
        self.phase, self.align_t0, self.done = "align", now, False
        self.correction, self.next_correction_t = None, now
        self.mrm_alignment_attempted = False
        self.realigning = True
        return True

    def _mapped_mrm_target(self, agent, heading, s, *, balance=False, max_balance=0.35):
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
            if balance and abs(middle - d0) <= max_balance:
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
            if getattr(agent, "long_route", False) and not self.mrm_uses_map:
                if getattr(self, "lane_target", None) is None:
                    self.lane_target = self._bay_lane_target(agent)
                if not getattr(self, "prefer_sensed", False):
                    target = self.lane_target
                if getattr(self, "realigning", False) and getattr(self, "live_target", None) is not None:
                    target = self.live_target
        rot, origin = goal_frame(target, self.heading)
        x, y = to_local(position, rot, origin)
        yaw = (heading - self.heading + math.pi) % (2 * math.pi) - math.pi
        again = mrm and getattr(self, "realigning", False)
        if again and self.correction is None and not self.mrm_alignment_attempted:
            if speed <= 0.05 and abs(x) <= 1.2 and abs(y) + EGO_HALF_LENGTH * abs(math.sin(yaw)) <= 0.05:
                return None
        elif footprint_aligned(x, y, yaw):
            if speed <= 0.05:
                return None
            return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
        if (
            mrm
            and getattr(agent, "long_route", False)
            and self.correction is None
            and not self.mrm_alignment_attempted
            and speed <= 0.05
            and not again
            and abs(x) <= 1.2
            and abs(y) + EGO_HALF_LENGTH * abs(math.sin(yaw)) <= 0.13
        ):
            # The city bays leave 1.5 m of length: shunting for a smaller
            # bumper imbalance costs more accuracy and time than it gains.
            return None
        agent.mode = "park-align"
        agent.why = "destination offset %.2f %.2f" % (x, y)
        if self.correction is None:
            if speed > 0.05 or now < self.next_correction_t:
                return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
            if mrm and self.mrm_alignment_attempted:
                # A veto on the first planned correction is not evidence that
                # the car reached the bay center. Only retry from a fresh,
                # stopped position with room for a new, single forward leg.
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
                live = again and getattr(self, "live_target", None) is not None
                # Between the parked cars the row itself bounds the move.
                left = min(y - extent - 0.26, -EGO_HALF_WIDTH - 0.33) if live else y - extent - 0.26
                guard = np.column_stack((guard_s, np.full(len(guard_s), left)))
                if self.alignment_retries and len(self.mrm_alignment_guard):
                    # Reusing the initial traffic boundary prevents incremental
                    # creep toward the travel lane over successive attempts.
                    guard = to_local(self.mrm_alignment_guard, rot, origin)
                else:
                    self.mrm_alignment_guard = guard @ rot.T + origin
                points = np.vstack((points, guard))
            shorten_shunt = self.explicit_destination and not mrm and now - agent.obstacle_time <= 0.20
            curvature = 0.85 * agent.steer_model.gain
            legs = None
            if not legs and again and getattr(self, "live_target", None) is not None:
                legs = bay_correction((x, y, yaw), points, curvature, REAR_AXLE)
            if not legs and not (mrm and self.alignment_retries):
                legs = correction_path(
                    (x, y, yaw), points, curvature, REAR_AXLE, allow_partial, shorten_shunt=shorten_shunt
                )
            if not legs and again:
                # The exact pose is out of reach: come as close as possible.
                for part in (0.3, 0.6, 1.0):
                    shift = np.array([0.0, part * y])
                    legs = correction_path((x, y - shift[1], yaw), points - shift, curvature, REAR_AXLE, False)
                    if legs:
                        legs = [(poses + np.array([0.0, shift[1], 0.0]), direction) for poses, direction in legs]
                        break
                if not legs:
                    near = points[np.abs(points[:, 1] - y) < 2.5]
                    near = near[np.abs(near[:, 0] - x) < 5.0]
                    agent.trace.write(
                        dict(
                            ev="mrm_realign_blocked",
                            t=round(now, 2),
                            x=round(float(x), 2),
                            y=round(float(y), 2),
                            yaw=round(math.degrees(yaw), 2),
                            near=np.unique(np.round(near * 2.0) / 2.0, axis=0)[:40].tolist(),
                        )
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

    def _plan(self, agent, position=None, d_cur=0.0, forward_only=False):
        rot, origin = goal_frame(self.centre, self.heading)
        r_min = 1.0 / max(agent.steer_model.gain * 0.95, 1e-3)
        head_in_mrm = self.label == "mrm"
        right_vec = np.array([-math.sin(self.heading), math.cos(self.heading)])
        best = None
        chosen_origin, chosen_lat, chosen_d_start = origin, self.lateral, 0.0
        chosen_fwd = False
        chosen_r2 = None
        last_obs = np.zeros((0, 2))

        if head_in_mrm:
            # Always pull head-in in ONE shot on ANY fault (never reverse-parallel park).
            ego_pos = position
            if ego_pos is None:
                ego_pos = getattr(getattr(agent, "loc", None), "position", None)
            x_ego_local = float(to_local(ego_pos, rot, origin)[0]) if ego_pos is not None else -12.0
            lidar_off = bool(getattr(agent, "lidar_disabled", False))
            # Even when live LiDAR is disabled or frozen during an MRM fault (age ~1.3 s at
            # confirm), pre-fault memory holds clean static parked cars; never drop below 2.5 s
            # during MRM (0.25 s would return empty points and plan blindly into parked cars).
            ages = (10.0, 0.0) if lidar_off else ((10.0, 2.5) if self.label == "mrm" else (10.0, 2.0, 0.25))
            lat_cands = []
            # On Long-route 3.5 m driving-lane bays (e.g. road 179 B03 at d=3.50 m, self.lateral=3.65),
            # cap at 3.50 instead of 3.22 so narrow 2.425 m bays are hit dead-centre.
            lat_cap = 3.50 if self.lateral >= 3.45 else 3.22
            lat_pref = min(self.lateral, lat_cap) if self.lateral > lat_cap else self.lateral
            bay_narrow = False
            if getattr(agent, "path", None) is not None and hasattr(agent, "_corridor_window"):
                s_bay = float(agent.path.project(self.centre[None, :])[0][0])
                _, road_hi = agent._corridor_window(s_bay - 2.0, s_bay + 2.0, side=False)
                _, sh_hi = agent._corridor_window(s_bay - 2.0, s_bay + 2.0, side=True)
                if sh_hi > road_hi + 2.0:
                    bay_w = sh_hi - road_hi
                    bay_mid = 0.5 * (road_hi + sh_hi)
                    if bay_w <= 2.75:
                        bay_narrow = True
                        lat_cands = [round(bay_mid, 3), round(bay_mid - 0.05, 3), round(bay_mid + 0.05, 3)]
                    else:
                        lo_ok = road_hi + EGO_HALF_WIDTH + 0.14
                        hi_ok = sh_hi - EGO_HALF_WIDTH - 0.14
                        # Center in Long-route 3.5 m shoulders (e.g. B03 width 2.425 m centred at 3.50 m)
                        target_lat = min(bay_mid, self.lateral) if bay_mid > 3.22 and self.lateral > 3.22 else lat_pref
                        lat_pref = float(np.clip(target_lat, lo_ok, hi_ok))
            if not lat_cands:
                if self.lateral >= 3.45:
                    base_list = [3.42, 3.40, 3.45, 3.48, 3.50, 3.52, 3.55]
                else:
                    base_list = (
                        [min(self.lateral, 3.04), 3.12, 3.20]
                        if self.lateral <= 3.30
                        else [lat_pref, 3.12, 3.02, self.lateral]
                    )
                for v in base_list:
                    if 2.30 <= v <= 4.0 and all(abs(v - u) > 0.025 for u in lat_cands):
                        lat_cands.append(v)
            d0 = float(np.clip(d_cur, 0.0, 0.85))
            d_start_cands = []
            for ds_v in (d0, 0.0, 0.50):
                if all(abs(ds_v - u) > 0.08 for u in d_start_cands):
                    d_start_cands.append(ds_v)
            fwd_diag = {}
            for max_age in ages:
                pts = (
                    np.zeros((0, 2))
                    if max_age <= 0.0
                    else agent.memory_points(max_age=max_age, radius=25.0, centre=self.centre)
                )
                if len(pts) and max_age <= 0.3:
                    moving = [tr["center"] for tr in getattr(agent, "tracks", []) if tr.get("moving")]
                    if moving:
                        mc = np.asarray(moving, float)
                        dmin = np.linalg.norm(pts[:, None, :] - mc[None, :, :], axis=-1).min(axis=1)
                        pts = pts[dmin > 3.2]
                for lat_try in lat_cands:
                    dy_shift = lat_try - self.lateral
                    origin_try = origin + dy_shift * right_vec
                    obstacles = to_local(pts, rot, origin_try) if len(pts) else np.zeros((0, 2))
                    if len(obstacles):
                        near = (
                            (np.abs(obstacles[:, 0]) < 16)
                            & (obstacles[:, 1] > -lat_try - 3.0)
                            & (obstacles[:, 1] < 3.0)
                        )
                        obstacles = obstacles[near]
                    if dy_shift == 0.0 or not len(last_obs):
                        last_obs = obstacles
                    obs_eval = obstacles
                    if len(obs_eval):
                        # Filter kerb/verge returns beyond the outer side of the bay so
                        # forward LiDAR curb clutter never blocks a 1-shot head-in entry.
                        curb_y = max(4.05, lat_try + EGO_HALF_WIDTH + 0.05)
                        curb_side = (np.abs(obs_eval[:, 0]) <= EGO_HALF_LENGTH + max(0.35, self.slack + 0.4)) & (
                            lat_try + obs_eval[:, 1] >= curb_y
                        )
                        obs_eval = obs_eval[~curb_side]
                    max_outer_y = (
                        max(EGO_HALF_WIDTH + 0.40, 4.45 - lat_try)
                        if (lat_try >= 3.35 and self.slack < 1.35)
                        else max(EGO_HALF_WIDTH + 0.60, 4.45 - lat_try)
                    )
                    for ds_try in d_start_cands:
                        D_plan = lat_try - ds_try
                        if D_plan < 1.3:
                            continue
                        cand = plan_forward_parallel(
                            obs_eval[::2] if len(obs_eval) > 80 else obs_eval,
                            D_plan,
                            min(self.slack, 1.05),
                            r_min,
                            x_ego_local=x_ego_local,
                            max_outer_y=max_outer_y,
                            interior_points=None,
                            diag=fwd_diag,
                            allow_geom_fallback=(
                                not forward_only
                                and (getattr(agent, "lidar_disabled", False) or not len(obs_eval))
                                and max_age == ages[-1]
                                and lat_try == lat_cands[-1]
                                and ds_try == d_start_cands[-1]
                            ),
                        )
                        if cand is not None:
                            score, R1, R2, xf, start, poses, clr = cand
                            best = (score, min(R1, R2), xf, start, poses, clr)
                            chosen_origin, chosen_lat, chosen_d_start = origin_try, lat_try, ds_try
                            chosen_fwd = True
                            chosen_r2 = R2
                            break
                    if best is not None:
                        break
                if best is not None:
                    break
            if best is None and not forward_only and (getattr(agent, "lidar_disabled", False) or not len(last_obs)):
                # Geometric 1-shot head-in guarantee when LiDAR is disabled / occluded.
                D_plan = max(1.4, self.lateral - d0)
                for R1, R2 in ((4.6, 5.4), (5.2, 6.2), (6.0, 7.2)):
                    res = two_arc_forward(max(r_min * 1.15, R1), max(r_min * 1.15, R2), D_plan, 0.0, 0.0)
                    if res is not None:
                        start, poses = res
                        best = (0.0, min(R1, R2), 0.0, start, poses, 0.25)
                        chosen_origin, chosen_lat, chosen_d_start = origin, self.lateral, d0
                        chosen_fwd = True
                        chosen_r2 = R2
                        break
        if best is None and forward_only:
            return False
        if best is None:
            # S6 destination/gap parking (or tight Long-route MRM bay where 1-shot head-in
            # cannot clear separator cars at bay centre): proven reverse parallel parking.
            if self.label == "mrm":
                ages = (10.0, 2.5, 2.0)
                is_long_route = (
                    bool(getattr(agent, "long_route", False))
                    or getattr(getattr(agent, "nominal", None), "length", 0.0) >= 1000.0
                )
                # Reverse parallel S-curves under-track by ~0.25 m toward the road (same as S6);
                # on Long-route 3.5 m bays aim +0.26 m deeper so narrow 2.425 m bays land dead-centre.
                lat_cands = (
                    [3.76, 3.72, 3.68, 3.62, 3.55, 3.50]
                    if (is_long_route and self.lateral >= 3.45)
                    else [self.lateral, 3.12, 3.04]
                )
                d_start_cands = (0.0, 0.43)
            else:
                ages = (10.0, 2.0)
                lat_cands = [self.lateral]
                d_start_cands = (0.0,)
            for max_age in ages:
                pts = agent.memory_points(max_age=max_age, radius=25.0, centre=self.centre)
                for lat_try in lat_cands:
                    dy_shift = lat_try - self.lateral
                    origin_try = origin + dy_shift * right_vec
                    obstacles = to_local(pts, rot, origin_try)
                    near = (np.abs(obstacles[:, 0]) < 16) & (obstacles[:, 1] > -lat_try - 3.0) & (obstacles[:, 1] < 3.0)
                    obstacles = obstacles[near]
                    if dy_shift == 0.0 or not len(last_obs):
                        last_obs = obstacles
                    obs_eval = obstacles
                    for ds_try in d_start_cands:
                        D_plan = lat_try - ds_try
                        if D_plan < 1.5:
                            continue
                        cand = plan_parallel(
                            obs_eval[::2],
                            D_plan,
                            self.slack,
                            r_min,
                            interior_points=None,
                            prefer_clearance=False,
                            fast_entry=False,
                        )
                        if cand is not None:
                            best = cand
                            chosen_origin, chosen_lat, chosen_d_start = origin_try, lat_try, ds_try
                            break
                    if best is not None:
                        break
                if best is not None:
                    break
        if best is None:
            return False
        self.centre = chosen_origin
        self.lateral = chosen_lat
        self.d_start = chosen_d_start
        _, R, xf, start, poses, clearance = best
        self.plan = dict(
            R=R,
            xf=xf,
            start_local=start,
            poses=to_world_poses(poses, rot, chosen_origin, self.heading),
            clearance=clearance,
            direction=1 if chosen_fwd else -1,
            forward_entry=chosen_fwd,
        )
        if chosen_r2 is not None:
            self.plan["R2"] = chosen_r2
        start_world = np.asarray(start) @ rot.T + chosen_origin
        s0, _ = agent.path.project(start_world[None, :], 0, agent.path.length)
        self.start_s = float(s0[0])
        agent.trace.write(
            dict(
                ev="park_plan",
                label=self.label,
                R=round(R, 2),
                **({"R2": round(chosen_r2, 2), "forward": True} if chosen_fwd else {}),
                xf=round(xf, 2),
                clr=round(clearance, 2),
                start_s=round(self.start_s, 1),
                D=round(self.lateral, 2),
                d_start=round(self.d_start, 2),
                interior=False,
                slack=round(self.slack, 3),
            )
        )
        return True

    def step(self, agent, now, speed, position, heading, dt, s, d, *, mrm_pose_reliable=False, mrm_approach_cap=None):
        if self.phase == "approach":
            if self.plan is None and not self._plan(agent, position=position, d_cur=d):
                agent.why = "no-park-plan"
                return None
            remaining = self.start_s - s
            fwd_entry = bool(self.plan.get("forward_entry"))
            if fwd_entry:
                # Seamless rolling handoff into 1-shot forward head-in S-curve: never stop before bay!
                tight_bay = self.lateral >= 3.35
                handoff_dist = max(0.55, 0.18 * max(speed, 0.0))
                if remaining > handoff_dist:
                    agent.mode = "park-approach"
                    if tight_bay:
                        v_cap = min(3.2, max(2.0, 1.8 + 0.50 * remaining))
                    else:
                        v_cap = min(6.2, max(3.6, 2.9 + 0.75 * remaining))
                    if mrm_approach_cap is not None:
                        v_cap = min(v_cap, max(2.6 if tight_bay else 4.2, mrm_approach_cap))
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
                        goal_s=self.start_s + 1.0,
                        stop_at_goal=False,
                        d_pref=self.d_start,
                    )
                self.follower = ForwardParkFollower(
                    [(self.plan["poses"], 1)],
                    v_max=2.1 if tight_bay else 4.1,
                    lookahead=0.65 if tight_bay else 0.75,
                )
                self.phase = "reverse"
            elif remaining > 0.25 or speed > 0.05:
                agent.mode = "park-approach"
                cap_hi = 4.5 if (self.label == "mrm" and getattr(agent, "long_route", False)) else 3.0
                v_cap = cap_hi if mrm_approach_cap is None else min(cap_hi, mrm_approach_cap)
                pref = 0.0
                cmd = agent._drive(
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
                    d_pref=pref,
                )
                return cmd
            if self.phase == "approach":
                tight = (
                    self.label == "mrm"
                    and _fault_feature(agent, "INNER_SLOT")
                    and self.slack < 0.45 * EGO_HALF_LENGTH
                    and self.plan.get("clearance", 0.0) >= 0.24
                    and 0.0 <= now - agent.obstacle_time <= 0.15
                )
                lookahead = 0.65 if tight else 1.6
                tracking = (
                    FaultReverseFollower
                    if self.label == "mrm" and _fault_feature(agent, "SMOOTH_REVERSE")
                    else PathFollower
                )
                kw = {}
                if not kw and tracking is FaultReverseFollower and getattr(agent, "long_route", False):
                    # The response to a fault is timed until the car is inside
                    # the bay: sweep in briskly, finish at the usual speed.
                    kw = dict(v_max=1.5, taper_park=True, v_sweep=1.7)
                self.follower = tracking([(self.plan["poses"], -1)], lookahead=lookahead, close_terminal=tight, **kw)
                if tight:
                    agent.trace.write(
                        dict(
                            ev="mrm_tight_tracking",
                            t=now,
                            lookahead=lookahead,
                            inner=bool(getattr(self, "inner_sweep", False)),
                        )
                    )
                self.phase = "reverse"
        if self.phase == "reverse":
            agent.mode = "park-forward" if self.plan.get("forward_entry") else "park-reverse"
            cmd = self.follower.step(agent, now, speed, position, heading, dt)
            if self.follower.done:
                self.phase = "align"
                self.align_t0 = now
            else:
                return cmd
        if self.phase == "align":
            if (
                self.label == "mrm"
                and (self.plan or {}).get("forward_entry")
                and not getattr(self, "realigning", False)
            ):
                # 1-shot head-in entry: once stopped in the bay, finish immediately without
                # multi-point reverse alignment shunts or LiDAR-staleness holds.
                if speed > 0.05:
                    agent.mode, agent.why = "park-align", "head-in-stop"
                    return _control(agent.steer, 0.0, 1.0, False)
                cmd = None
            elif self.label == "gap":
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


def _align_step(self, agent, now, speed, position, heading, dt, s):
    """After reversing in, creep straight along the slot onto its target.

    S6 scores the stop within 0.8 m of the slot point; the reverse plan may
    end off it (a shifted xf for clearance, or a gap centre estimated from a
    partly seen neighbour), so re-measure the gap from inside it and close
    the along-slot error with the wheels straight."""
    if self.label == "mrm" or now - self.align_t0 > 20.0:  # S10 pull-over: stay put
        return None
    hv = np.array([math.cos(self.heading), math.sin(self.heading)])
    if self.align_target is None:
        target = self.centre
        if self.label == "gap":
            objects = scan_row(agent, s - 14.0, s + 14.0, 1.6, 6.5)
            for gap in find_gaps(objects, min_gap=EGO_HALF_LENGTH * 2 + 0.6):
                if gap["lo"] < s < gap["hi"]:
                    new = agent.path.offset_point(np.array([gap_slot_s(gap)]), np.array([0.0]))[0]
                    # The slot is now located from the front vehicle's rear
                    # before reversing in; from inside the slot the re-measure
                    # moved it < 0.45 m in 13 of 14 logged parks and 1.23 m
                    # (wrongly), so only trust small moves.
                    if abs(float((new - self.centre) @ hv)) < 0.6:
                        target = self.centre + float((new - self.centre) @ hv) * hv
                    break
        self.align_target = np.asarray(target, float)
        err0 = float((self.align_target - position) @ hv)
        agent.trace.write(dict(ev="park_align", t=round(now, 2), err=round(err0, 2), label=self.label))
    err = float((self.align_target - position) @ hv)
    if abs(err) < 0.15:
        if speed > 0.05:
            return _control(0.0, 0.0, 1.0)
        return None
    direction = 1 if err > 0 else -1
    c, s_ = math.cos(heading), math.sin(heading)
    pts = agent.memory_points(max_age=3.0, radius=12.0, centre=position)
    if len(pts):
        rel = pts - position
        along = (rel @ np.array([c, s_])) * direction
        side = rel @ np.array([-s_, c])
        if np.any(
            (np.abs(side) < EGO_HALF_WIDTH + 0.15)
            & (along > EGO_HALF_LENGTH - 0.2)
            & (along < EGO_HALF_LENGTH + abs(err) + 0.45)
        ):
            agent.trace.write(dict(ev="park_align_blocked", t=round(now, 2), err=round(err, 2)))
            return None
    v_target = min(0.6, math.sqrt(2 * 0.4 * max(abs(err) - 0.1, 0.0)) + 0.1)
    e = v_target - speed
    if e > 0:
        throttle, brake = float(np.clip(0.25 + 0.4 * e, 0.0, 0.45)), 0.0
    else:
        throttle, brake = 0.0, float(np.clip(-0.6 * e, 0.0, 0.6))
    agent.steer += float(np.clip(0.0 - agent.steer, -2.5 * dt, 2.5 * dt))
    agent.mode = "park-align"
    agent.why = "park-align %.2f" % err
    return _control(agent.steer, throttle, brake, direction < 0)


ParkingManeuver._align = _align_step
ParkingManeuver.align_target = None


def _lane_exit_poses(position, heading, lane_heading, lateral, radius, asym=False):
    """Two tangent arcs from the measured parked pose to the approach lane.

    Integrate the rear axle, including the initial parking yaw. Mirroring the
    ideal entry relative to a misaligned parked car rotates the entire exit.
    When asym=True, keep R1=radius to clear the front parked car and widen
    R2=max(radius, 8.2) targeting d=0.25 m so the front-left bumper never
    crosses the left lane line (OutsideRouteLanesTest).
    """
    yaw = math.remainder(heading - lane_heading, 2 * math.pi)
    if not (abs(yaw) <= math.radians(12.0) and 2.0 <= lateral <= 5.5 and 3.0 <= radius <= 9.0):
        return None
    rear_y = lateral + REAR_AXLE * math.sin(yaw)
    if asym:
        r1, r2, d_end = radius, max(radius, 8.2), 0.25
        cosine = (r1 * math.cos(yaw) + r2 - max(1.5, rear_y - d_end)) / (r1 + r2)
    else:
        r1 = r2 = radius
        cosine = 0.5 * (1.0 + math.cos(yaw) - rear_y / radius)
    if not 0.0 < cosine < 1.0:
        return None
    phi = math.acos(cosine)
    if phi + yaw <= 0.0:
        return None
    rear = REAR_AXLE * np.array([math.cos(yaw), math.sin(yaw)])
    chunks = []
    for end, r_arc, sgn in ((-phi, r1, -1.0), (0.0, r2, 1.0)):
        kappa = sgn / r_arc
        steps = int(math.ceil(r_arc * abs(end - yaw) / 0.05))
        angles = np.linspace(yaw, end, steps + 1)[1:]
        axle = rear + np.column_stack((np.sin(angles) - math.sin(yaw), math.cos(yaw) - np.cos(angles))) / kappa
        centres = axle - REAR_AXLE * np.column_stack((np.cos(angles), np.sin(angles)))
        chunks.append(np.column_stack((centres, angles)))
        rear, yaw = axle[-1], end
    runout = np.tile(chunks[-1][-1], (70, 1))
    runout[:, 0] += 0.05 * np.arange(1, 71)
    rot, origin = goal_frame(position, lane_heading)
    return to_world_poses(np.vstack([*chunks, runout]), rot, origin, lane_heading)


def _half_way_exit_poses(position, heading, lane_heading, lateral, obstacles, radius=4.45):
    """From a pose already turned out of the bay back to the lane direction.

    Turn out a little further if the car ahead asks for it, go straight, then
    turn back so that the car ends along the lane, close to its centre."""
    yaw = math.remainder(heading - lane_heading, 2 * math.pi)
    if not (-math.radians(70.0) <= yaw <= 0.0 and -0.5 <= lateral <= 5.5):
        return None
    rear_y = lateral + REAR_AXLE * math.sin(yaw)
    rot, origin = goal_frame(position, lane_heading)
    best = None
    for out in np.radians(np.arange(0.0, 41.0, 4.0)):
        top = yaw - out
        if top < -math.radians(70.0):
            break
        for back_radius in (8.2, 6.5, 5.2, radius):
            after = rear_y - radius * (math.cos(yaw) - math.cos(top)) * 1.0
            drop = back_radius * (1.0 - math.cos(top))
            end = after - drop
            straight = 0.0
            if end > 0.25 and math.sin(-top) > 0.05:
                straight = min((end - 0.25) / math.sin(-top), 8.0)
                end -= straight * math.sin(-top)
            if not -0.45 <= end <= 0.7:
                continue
            axle, angle = REAR_AXLE * np.array([math.cos(yaw), math.sin(yaw)]), yaw
            chunks = []
            for kind, amount, r_arc in (("out", top, radius), ("line", straight, 0.0), ("back", 0.0, back_radius)):
                if kind == "line":
                    n = int(math.ceil(amount / 0.05))
                    if not n:
                        continue
                    u = np.linspace(0.0, amount, n + 1)[1:]
                    pts = axle + u[:, None] * np.array([math.cos(angle), math.sin(angle)])
                    angles = np.full(n, angle)
                else:
                    n = int(math.ceil(r_arc * abs(amount - angle) / 0.05))
                    if not n:
                        continue
                    kappa = (-1.0 if kind == "out" else 1.0) / r_arc
                    angles = np.linspace(angle, amount, n + 1)[1:]
                    pts = (
                        axle
                        + np.column_stack((np.sin(angles) - math.sin(angle), math.cos(angle) - np.cos(angles))) / kappa
                    )
                    angle = amount
                chunks.append(
                    np.column_stack((pts - REAR_AXLE * np.column_stack((np.cos(angles), np.sin(angles))), angles))
                )
                axle = pts[-1]
            if not chunks:
                continue
            runout = np.tile(chunks[-1][-1], (70, 1))
            runout[:, 0] += 0.05 * np.arange(1, 71)
            poses = to_world_poses(np.vstack([*chunks, runout]), rot, origin, lane_heading)
            clear = (
                swept_clearance(poses[4::2], obstacles, limit=0.35)
                if obstacles is not None and len(obstacles)
                else 0.35
            )
            cost = clear - 0.12 * out - 0.05 * abs(end) - 0.004 * straight
            if best is None or cost > best[0]:
                best = cost, poses, clear
    return None if best is None else best[1:]


class ExitManeuver:
    """Leave a parallel slot forward, mirroring the entry arcs."""

    def __init__(self, agent, plan, position, heading):
        R = plan["R"]
        D = plan["lateral"]
        asym = bool(plan.get("asym_exit"))
        if asym:
            r1, r2 = R, max(R, 8.2)
            phi = math.acos(max(-1.0, min(1.0, (r1 + r2 - max(1.5, D - 0.25)) / (r1 + r2))))
        else:
            r1 = r2 = R
            phi = math.acos(max(-1.0, min(1.0, 1 - D / (2 * R))))
        x, y, t = 0.0, 0.0, 0.0
        poses = []
        ds = 0.05
        rx = REAR_AXLE
        x = rx
        for r_arc, sgn in ((r1, -1.0), (r2, 1.0)):
            kappa = sgn / r_arc
            n = int(r_arc * phi / ds) + 1
            for _ in range(n):
                t += kappa * ds
                x += ds * math.cos(t)
                y += ds * math.sin(t)
                poses.append((x - REAR_AXLE * math.cos(t), y - REAR_AXLE * math.sin(t), t))
        # Straight run-out to build speed.
        for _ in range(60):
            x += ds
            poses.append((x - REAR_AXLE, y, 0.0))
        rot, origin = goal_frame(position, heading)
        self.follower = PathFollower([(to_world_poses(np.array(poses), rot, origin, heading), 1)])
        lane_frame = plan.get("lane_frame")
        if lane_frame is None and plan.get("forward_entry") and getattr(agent, "path", None) is not None:
            s_cur, d_cur = agent.path.project(np.asarray(position, dtype=float)[None, :])
            if abs(float(d_cur[0])) >= 1.4:
                lane_frame = (float(agent.path.heading(s_cur)[0]), float(d_cur[0]))
        if lane_frame is not None:
            tangent, offset = lane_frame
            exit_pos = np.asarray(position, dtype=float)
            rev_seg = None
            if plan.get("forward_entry"):
                # Forward-parked cars often stop close to the front separator.
                # If front clearance is tight or the pull-out arc grazes an obstacle,
                # back up straight inside the bay before pulling left into the lane.
                obs = getattr(agent, "obstacles", None)
                front_gap, rear_gap = math.inf, math.inf
                if obs is not None and len(obs):
                    dx = obs[:, 0] - exit_pos[0]
                    dy = obs[:, 1] - exit_pos[1]
                    c_t, s_t = math.cos(tangent), math.sin(tangent)
                    lx = dx * c_t + dy * s_t
                    ly = -dx * s_t + dy * c_t
                    band = np.abs(ly) <= EGO_HALF_WIDTH + 0.25
                    ahead_pts = lx[band & (lx > EGO_HALF_LENGTH - 0.1)]
                    behind_pts = lx[band & (lx < -EGO_HALF_LENGTH + 0.1)]
                    if len(ahead_pts):
                        front_gap = float(ahead_pts.min() - EGO_HALF_LENGTH)
                    if len(behind_pts):
                        rear_gap = float(-behind_pts.max() - EGO_HALF_LENGTH)
                need_backup = front_gap < 4.2
                measured0 = _lane_exit_poses(exit_pos, heading, tangent, offset, R, asym=asym)
                if not need_backup and measured0 is not None and obs is not None and len(obs):
                    if swept_clearance(measured0[4::2], obs, limit=0.16) < 0.16:
                        need_backup = True
                if need_backup and rear_gap > 0.70:
                    max_back = min(3.6, max(0.0, rear_gap - 0.42))
                    best_back = None
                    c_t, s_t = math.cos(tangent), math.sin(tangent)
                    for cand_back in np.linspace(min(0.8, max_back), max_back, 6):
                        if cand_back < 0.45:
                            continue
                        p_cand = exit_pos - cand_back * np.array([c_t, s_t])
                        m_cand = _lane_exit_poses(p_cand, heading, tangent, offset, R, asym=asym)
                        if m_cand is None:
                            continue
                        clr_cand = (
                            swept_clearance(m_cand[4::2], obs, limit=0.35) if (obs is not None and len(obs)) else 0.35
                        )
                        if best_back is None or clr_cand > best_back[0] + 0.02:
                            best_back = (clr_cand, float(cand_back), m_cand)
                        if clr_cand >= 0.22 and front_gap + cand_back >= 4.0:
                            break
                    back_dist = best_back[1] if best_back is not None else min(max_back, max(0.0, 4.0 - front_gap))
                    if back_dist >= 0.45:
                        n_b = max(4, int(math.ceil(back_dist / 0.05)))
                        u = np.linspace(0.0, back_dist, n_b + 1)[1:]
                        rev_poses = np.column_stack(
                            (
                                exit_pos[0] - u * c_t,
                                exit_pos[1] - u * s_t,
                                np.full_like(u, heading),
                            )
                        )
                        exit_pos = rev_poses[-1, :2].copy()
                        rev_seg = (rev_poses, -1)
                        agent.trace.write(
                            dict(
                                ev="mrm_forward_exit_backup",
                                t=agent.last_time,
                                back_dist=round(back_dist, 2),
                                front_gap=round(front_gap, 2),
                                rear_gap=round(rear_gap, 2),
                            )
                        )
            measured = _lane_exit_poses(exit_pos, heading, tangent, offset, R, asym=asym)
            if measured is not None:
                segs = [rev_seg, (measured, 1)] if rev_seg is not None else [(measured, 1)]
                self.follower = PathFollower(segs, lookahead=1.05)
                agent.trace.write(
                    dict(
                        ev="mrm_lane_exit",
                        t=agent.last_time,
                        asym=asym,
                        offset=round(offset, 3),
                        yaw_error_deg=round(math.degrees(math.remainder(heading - tangent, 2 * math.pi)), 3),
                    )
                )
        self.done = False
        self.clear_since = None
        self.last_clear_scan = None
        self.hold_reason = None
        self.blocking_points = np.empty((0, 2))
        self.shoulder_buffer_only = False

    def step(self, agent, now, speed, position, heading, dt):
        reason = self._departure_obstruction(agent, now, speed, position, heading)
        if reason is not None:
            self.clear_since = self.last_clear_scan = None
            if self.hold_reason != reason:
                agent.trace.write(dict(ev="mrm_exit_hold", t=now, reason=reason))
            self.hold_reason = reason
        elif self.hold_reason is not None:
            scan = agent.obstacle_time
            if self.last_clear_scan is None or scan - self.last_clear_scan > 0.12:
                self.clear_since = scan
            self.last_clear_scan = scan
            if scan - self.clear_since >= 0.15 - 1e-9:
                self.hold_reason = None
                agent.trace.write(dict(ev="mrm_exit_clear", t=now))
        if self.hold_reason is not None:
            agent.mode = "mrm-exit-hold"
            agent.why = self.hold_reason
            return _control(agent.steer, 0.0, 1.0, agent.last_reverse)
        cmd = self.follower.step(agent, now, speed, position, heading, dt)
        self.done = self.follower.done
        return cmd

    def _departure_obstruction(self, agent, now, speed, position, heading):
        """Use fresh vehicle observations to protect the next part of the pull-out."""
        from longtail_drive.messages import newest

        self.blocking_points = np.empty((0, 2))
        self.shoulder_buffer_only = False
        if not self.follower.segments:
            return None
        speed_sample = newest(agent.request, "speed")
        gps_fresh_after_freeze = (
            not agent.loc.gnss_trusted and 0.0 <= now - agent.loc.last_gps_stamp <= 0.15 and agent.loc.innovation < 1.5
        )
        gnss_ok = (agent.loc.gnss_trusted and 0.0 <= now - agent.loc.accepted_stamp <= 0.15) or gps_fresh_after_freeze
        if (
            not 0.0 <= now - agent.obstacle_time <= 0.12
            or not gnss_ok
            or not 0.0 <= now - agent.loc.last_imu_stamp <= 0.12
            or speed_sample is None
            or not 0.0 <= now - float(speed_sample["timestamp"]) <= 0.12
        ):
            return "departure_observations_unavailable"
        raw_speed = np.asarray(speed_sample["data"], dtype=float).reshape(-1)
        if not raw_speed.size or not np.isfinite(raw_speed[0]) or raw_speed[0] < 0.0:
            return "departure_observations_unavailable"
        seg_idx = min(self.follower.index, len(self.follower.segments) - 1)
        poses, _ = self.follower.segments[seg_idx]
        index = int(np.argmin(np.linalg.norm(poses[:, :2] - position, axis=1)))
        horizon_m = 1.40 + speed + 0.40 * speed * speed
        remaining = poses[index:]
        distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(remaining[:, :2], axis=0), axis=1))]
        end = int(np.searchsorted(distances, horizon_m, side="right"))
        upcoming = remaining[:end]
        swept = np.vstack((np.r_[position, heading], upcoming))
        moving = [track for track in agent.tracks if track["moving"] or track.get("moving_for", 0.0) > 0.0]
        if moving:
            predictions = np.vstack(
                [track["points"] + t * track["velocity"] for track in moving for t in (0.0, 0.35, 0.70, 1.05, 1.40)]
            )
            if swept_clearance(swept, predictions, limit=0.18) < 0.18:
                return "departure_moving_occupancy"
        points = agent.obstacles
        long_route = (
            bool(getattr(agent, "long_route", False))
            or getattr(getattr(agent, "nominal", None), "length", 0.0) >= 1000.0
        )
        # Ignore curb/shoulder points beside/behind our right flank while steering left out of a right bay.
        seg_dir = self.follower.segments[seg_idx][1]
        if long_route and seg_dir > 0 and len(points):
            rel_ego = points - position
            c_h, s_h = math.cos(heading), math.sin(heading)
            ex = rel_ego[:, 0] * c_h + rel_ego[:, 1] * s_h
            ey = -rel_ego[:, 0] * s_h + rel_ego[:, 1] * c_h
            curb_beside = (ey > EGO_HALF_WIDTH - 0.08) & (ex < EGO_HALF_LENGTH - 0.15) & (ex > -EGO_HALF_LENGTH - 0.4)
            points = points[~curb_beside]
        static_swept = (
            upcoming[min(4, len(upcoming) - 1) :] if (long_route and seg_dir > 0 and len(upcoming) > 4) else swept
        )
        if swept_clearance(static_swept, points, limit=0.12) >= 0.12:
            return None
        # The body below is already inflated relative to the production MKZ.
        # Keep a sampling allowance outside it even for known stationary objects.
        if swept_clearance(static_swept, points, limit=0.05) < 0.05:
            return "departure_static_occupancy"
        near = points[
            ((points >= swept[:, :2].min(axis=0) - 2.9) & (points <= swept[:, :2].max(axis=0) + 2.9)).all(axis=1)
        ]
        relative = near[None, :, :] - swept[:, None, :2]
        yaw = swept[:, 2, None]
        longitudinal = relative[..., 0] * np.cos(yaw) + relative[..., 1] * np.sin(yaw)
        lateral = -relative[..., 0] * np.sin(yaw) + relative[..., 1] * np.cos(yaw)
        distance = np.hypot(
            np.maximum(abs(longitudinal) - EGO_HALF_LENGTH, 0.0), np.maximum(abs(lateral) - EGO_HALF_WIDTH, 0.0)
        )
        self.blocking_points = near[(distance < 0.12).any(axis=0)]
        if not self._stationary_shoulder_witnesses(agent, position, heading, upcoming):
            return "departure_static_occupancy"
        self.shoulder_buffer_only = True
        return None

    def _stationary_shoulder_witnesses(self, agent, position, heading, upcoming):
        if agent.map is None or not len(self.blocking_points):
            return False
        path = agent.path
        station, offset = (float(item[0]) for item in path.project(position))
        road_heading = float(path.heading(station))
        road = agent.map.corridor(path.sample(station), road_heading)
        shoulder = agent.map.corridor(path.sample(station), road_heading, allow_side=True)
        if road is None or shoulder is None or road[-1] or shoulder[-1]:
            return False
        side = (
            1 if offset > road[1] and offset < shoulder[1] else (-1 if offset < road[0] and offset > shoulder[0] else 0)
        )
        if not side:
            return False
        angle = (heading - road_heading + math.pi) % (2 * math.pi) - math.pi
        if abs(angle) > math.radians(20.0) and not self._following_lane_return(
            agent, station, side, position, heading, angle, upcoming
        ):
            return False
        stations, offsets = path.project(self.blocking_points, station - 4.0, station + 9.0)
        for station, offset in zip(stations, offsets):
            pose, yaw = path.sample(station), float(path.heading(station))
            road = agent.map.corridor(pose, yaw)
            shoulder = agent.map.corridor(pose, yaw, allow_side=True)
            if road is None or shoulder is None or road[-1] or shoulder[-1]:
                return False
            if side > 0 and not road[1] + 0.08 < offset < shoulder[1]:
                return False
            if side < 0 and not shoulder[0] < offset < road[0] - 0.08:
                return False
        stationary = [
            track
            for track in agent.tracks
            if not track["moving"]
            and track.get("still", 0.0) >= 0.35
            and track.get("moving_for", 0.0) == 0.0
            and float(np.linalg.norm(track["velocity"])) < 0.20
        ]
        covered = np.zeros(len(self.blocking_points), dtype=bool)
        for track in stationary:
            covered |= (
                (self.blocking_points >= track["lo"] - 0.12) & (self.blocking_points <= track["hi"] + 0.12)
            ).all(axis=1)
        return covered.all()

    @staticmethod
    def _following_lane_return(agent, station, side, position, heading, road_angle, upcoming):
        """A turning ego can still localize the same shoulder from the road reference."""
        if len(upcoming) < 9 or not 0.0 < -side * road_angle <= math.radians(60.0):
            return False
        pose = upcoming[0]
        tracking_yaw = (heading - pose[2] + math.pi) % (2 * math.pi) - math.pi
        if np.linalg.norm(position - pose[:2]) > 0.25 or abs(tracking_yaw) > math.radians(8.0):
            return False
        path = agent.path
        stations, offsets = path.project(upcoming[[0, 8], :2], station - 2.0, station + 4.0)
        if stations[1] - stations[0] < 0.10 or side * (offsets[0] - offsets[1]) < 0.06:
            return False
        swept = np.vstack((np.r_[position, heading], upcoming[::3], upcoming[-1:]))
        stations, offsets = path.project(swept[:, :2], station - 2.0, station + 6.0)
        road_yaws = path.heading(stations)
        deltas = swept[:, 2] - road_yaws
        extents = EGO_HALF_WIDTH * abs(np.cos(deltas)) + EGO_HALF_LENGTH * abs(np.sin(deltas))
        for station, offset, yaw, extent in zip(stations, offsets, road_yaws, extents):
            interval = agent.map.corridor(path.sample(station), float(yaw), allow_side=True)
            if (
                interval is None
                or interval[-1]
                or offset - extent < interval[0] + 0.03
                or offset + extent > interval[1] - 0.03
            ):
                return False
        return True


def _fault_feature(agent, name):
    return getattr(agent, "mrm_enabled", False)


def _exit_unstick(agent, state, now, speed, position, heading, dt, s, d):
    """A static object keeps a pull-out closed: back off for room, then plan it
    again from there. Nothing is left to plan once the car is in its lane."""
    held = getattr(state["exit"], "hold_reason", None) == "departure_static_occupancy" and speed < 0.05
    if held or state.get("nudge") is not None:
        lane = float(agent.path.heading(s))
        turned = math.remainder(heading - lane, 2 * math.pi)
        follower = state["exit"].follower
    if (
        held
        and state.get("nudge") is None
        and abs(d) < 0.5
        and abs(turned) < math.radians(8.0)
        and follower.segments
        and follower.index >= len(follower.segments) - 1
        and follower.segments[-1][1] > 0
    ):
        agent.trace.write(
            dict(
                ev="exit_in_lane",
                t=round(now, 2),
                s=round(float(s), 1),
                d=round(float(d), 2),
                yaw=round(math.degrees(turned), 1),
            )
        )
        state["exit"].follower = PathFollower([])
        state["exit"].hold_reason = None
        return _control(agent.steer, 0.0, 1.0)
    if held and (
        state.get("exit_held_at") is None or np.linalg.norm(np.asarray(position) - state["exit_held_xy"]) > 0.25
    ):
        state["exit_held_at"], state["exit_held_xy"] = now, np.array(position, dtype=float)
    elif not held and state.get("exit_held_at") is not None and now - state.get("exit_held_last", now) > 1.5:
        state["exit_held_at"] = None
    if held:
        state["exit_held_last"] = now
    was = state.get("nudge")
    nudge = _mrm_nudge(
        agent,
        state,
        now,
        speed,
        position,
        heading,
        dt,
        wanted=held and now - state["exit_held_at"] >= 5.0,
        reverse=True,
    )
    if nudge is not None:
        return nudge
    if was is not None:
        plan = dict(state["exit_plan"])
        if "lane_frame" in plan:
            plan["lane_frame"] = lane, float(d)
        state["exit"] = ExitManeuver(agent, plan, position, heading)
        if abs(turned) > math.radians(10.0):
            # The usual pull-out starts from a car standing along the bay.
            again = _half_way_exit_poses(position, heading, lane, float(d), agent.obstacles)
            # Nothing to plan: hand over to the normal driving.
            state["exit"].follower = PathFollower([] if again is None else [(again[0], 1)], lookahead=1.05)
            agent.trace.write(
                dict(
                    ev="mrm_exit_again",
                    t=round(now, 2),
                    d=round(float(d), 2),
                    yaw=round(math.degrees(turned), 1),
                    clear=None if again is None else round(again[1], 2),
                )
            )
    return None


MRM_LIVE_AFTER_S = 3.9  # accepted poses clear the fault before this
MRM_NUDGE_AFTER_S = 6.0  # the fault normally clears about 3 s after parking
MRM_NUDGE_M = 0.5
MRM_NUDGES = 4


def _mrm_nudge(agent, state, now, speed, position, heading, dt, wanted, reverse):
    """Straight, slow shift along the bay, measured with the wheel speed.

    Used when the car stands in its bay but the task does not go on: it is
    then a little too far along the bay, in the direction it arrived from.
    """
    nudge = state.get("nudge")
    if nudge is None:
        count = state.get("nudges", 0)
        if not wanted:
            return None
        if count >= MRM_NUDGES:  # nothing helped: start over, never just stand there
            state["nudges"] = state["realigns"] = 0
            return None
        if count == 0:
            state["nudge_reverse"] = bool(reverse)
        back = state["nudge_reverse"] if count < 2 else not state["nudge_reverse"]
        length = MRM_NUDGE_M if count < 2 else 2.0 * MRM_NUDGE_M
        state["nudges"] = count + 1
        if not _nudge_clear(agent, now, position, heading, back, length + 0.25):
            back, length = not back, MRM_NUDGE_M
        if not _nudge_clear(agent, now, position, heading, back, length + 0.25):
            state.pop("parked_stationary", None)  # look again after another wait
            state["exit_held_at"] = now if state.get("exit_held_at") else None
            return None
        nudge = state["nudge"] = dict(back=back, length=length, moved=0.0, t=now)
        agent.trace.write(dict(ev="mrm_nudge", t=round(now, 2), back=back, length=length, count=count + 1))
    nudge["moved"] += speed * max(0.0, dt)
    left = nudge["length"] - nudge["moved"]
    if (
        left <= 0.03
        or now - nudge["t"] > 6.0
        or not _nudge_clear(agent, now, position, heading, nudge["back"], max(0.0, left) + 0.15)
    ):
        if speed > 0.05:
            return _control(0.0, 0.0, 1.0, nudge["back"])
        agent.trace.write(dict(ev="mrm_nudge_end", t=round(now, 2), moved=round(nudge["moved"], 2)))
        state["nudge"] = None
        return None
    throttle = float(np.clip(0.24 + 0.5 * (0.30 - speed), 0.0, 0.38))
    return _control(0.0, throttle, 0.0, nudge["back"])


def _nudge_clear(agent, now, position, heading, back, distance):
    if not 0.0 <= now - agent.obstacle_time <= 0.25:
        return False
    points = agent.obstacles
    if points is None or not len(points):
        return True
    rel = points - np.asarray(position, dtype=float)[:2]
    c, sn = math.cos(heading), math.sin(heading)
    along = rel[:, 0] * c + rel[:, 1] * sn
    across = -rel[:, 0] * sn + rel[:, 1] * c
    along = -along if back else along
    return not bool(
        np.any(
            (along > EGO_HALF_LENGTH - 0.3)
            & (along < EGO_HALF_LENGTH + distance)
            & (np.abs(across) < EGO_HALF_WIDTH + 0.05)
        )
    )
